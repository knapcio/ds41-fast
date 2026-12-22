# ds41-fast ⚡

**Run [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on four NVIDIA DGX Sparks: original weights, lossless, one tensor-parallel rank per Spark.**

There is no framework underneath. A custom C++/CUDA engine runs the model, the Sparks talk to each other over 200G RoCE, and a small Rust server speaks the OpenAI and Anthropic APIs.

Version **v0.15.0** · [Changelog](CHANGELOG.md) · [Quick start](#-quick-start) · [Docs](#-docs)

## ✨ What you get

- **Fast single stream:** **136.8&nbsp;tok/s** Code / **84.3&nbsp;tok/s** Prose / **187.1&nbsp;tok/s** JSON on RigMark (`10/12` Quality, `24/24` 2-hop needles in `49.1 s`); **103.1&nbsp;tok/s** geomean (`113.7 ms` median TTFT) on `speedbench` with thinking on
- **Many users at once:** up to **1,063&nbsp;tok/s** Code and **730&nbsp;tok/s** Prose across 64 concurrent streams, **547.5–563.9&nbsp;tok/s** on `sparkDash` with 64 streams (**409.2&nbsp;tok/s** at 32 streams), **301.0&nbsp;tok/s** median on RigMark `C=8`, **208.7&nbsp;tok/s** on `C=4`, and **13.54&nbsp;s** median staggered `C=4`. In 54 of 54 checks at 8 to 64 streams, the output was byte-identical to the same request running alone
- **Fast prompt reading:** **16,851&nbsp;tok/s** at 16K, **18,339&nbsp;tok/s** at 64K and **18,398&nbsp;tok/s** at 128K (**17,849&nbsp;tok/s** at 256K; synthetic text, see [sparkDash](#sparkdash); up to **17,986&nbsp;tok/s** on RigMark real-prose 128K). Agents that start together on the same long prompt compute it once (3.0× faster), and short prompts go first (40% lower median time to first token at 100K)
- **Prefix caching:** follow-up turns of any length and edited long prompts reuse earlier work. A short new turn on a 64K conversation gets its first token in 628&nbsp;ms instead of 4,229&nbsp;ms
- **Lossless:** original weights, no lossy quantization, and the same output alone or under load
- **Long context:** up to 1M tokens per request, up to 128K (`131,072`) completion tokens per response, 64 request slots
- **Native Vision:** PNG and JPEG input on by default, with nothing extra to download. Text-only requests give the same output bit for bit. Turn it off with `--no-vision`
- **Three APIs:** OpenAI `/v1/chat/completions` and [`/v1/responses`](docs/running.md#responses-api), Anthropic `/v1/messages` (works with Claude Code), with live streaming of thinking, text and tool calls

Everything above is **on by default** — nothing to tune first. **Use the CUDA 13.5.79 build (`cuda135.so`, recommended)** for full GB10 speed; the CUDA 13.0 compatibility build (`cuda130.so`) runs slower on prefill and decode (see [Performance](#-performance)), and the full setting list lives in [Tuning](docs/tuning.md).

| Optional | How | What it does |
| :--- | :--- | :--- |
| [Vision off](docs/vision.md) | `--no-vision` (or `DS41_VISION=0` in `cluster.conf`) | Disables native PNG/JPEG vision to save the 211.3&nbsp;MiB encoder workspace |
| [GLP steering / abliteration](docs/glp.md) | `--glp FILE`, `--glp-alpha A` | Runtime activation steering (abliteration): removes or dampens a direction in the model's activations, read from a GGUF vector file you supply. No weight edits. Off by default, and it changes the output by design |
| [Switchless ring](docs/switchless-ring.md) | Build with `SPARKNET_DIR=...` | Runs four Sparks without a switch. The default build needs a 200G RoCE switch |
| Fast build | [CUDA 13.5.79 build](docs/running.md#optional-side-by-side-cuda-13579-build-ptx-9192) | PTX 9.1/9.2 quantization and reduction kernels |
| Cache off | `DS41_PREFIX_PARK=0` inside `DS41_ENV` in `cluster.conf` | Use it for multi-tenant serving, because cached state is shared across requests, and for cold-prefill benchmarks |

All other settings are in the [tuning reference](docs/tuning.md).

## 📊 Performance

Measured on four DGX Sparks with the [example configuration](scripts/cluster.conf.example) and no GLP vector. Prefix caching is off, so every prompt is cold, except in the prefix caching table. The [changelog](CHANGELOG.md#documentation) lists the build behind each table.

The `sparkDash` cold prefill and C=8..64 concurrent tables were measured on **v0.15.0** with the recommended CUDA 13.5.79 build, runtime `libcublasLt` 13.11.0.59, GPU clock capped at 2,200&nbsp;MHz, and zero manual overrides (pure built-in v0.15.0 defaults); the 90-run `speedbench` quick table is from v0.14.0 (v0.15.0 30-run quick measured `101.0 tok/s` geomean, `115.7 ms` median TTFT), `sparkDash` C=1/C=4 are from v0.13.0, and the `BINV=1` saturation table is from v0.12.0.

### speedbench

Single stream, [`speedbench`](https://github.com/knapcio/speedbench) quick mode: 30 prompts × 3 seeds, `T=1.0`, thinking on.

| Category | Decode |
| :--- | ---: |
| **All (geomean)** | **103.1&nbsp;tok/s** |
| Agentic | 122.4&nbsp;tok/s |
| Structured | 118.1&nbsp;tok/s |
| Code | 113.1&nbsp;tok/s |
| Long context | 101.8&nbsp;tok/s |
| Prose | 89.7&nbsp;tok/s |
| Multilingual | 88.5&nbsp;tok/s |

Median decode 103.4&nbsp;tok/s, median time to first token **113.7&nbsp;ms** (down from 135.9&nbsp;ms in v0.13.0). 90 of 90 runs valid, 2 of 2 sentinels identical.

Long prompts, `speedbench longctx`, geometric mean of 3 documents per size:

| Context | Decode | TTFT | Tokens |
| :--- | ---: | ---: | ---: |
| 16K | 85.4&nbsp;tok/s | 1.50&nbsp;s | 18,670 |
| 64K | 92.9&nbsp;tok/s | 5.15&nbsp;s | 74,654 |

### sparkDash

Concurrent decode, [`sparkDash`](https://github.com/MiaAI-Lab/sparkDash): distinct prompts, 400 tokens per request.

| Streams | Total | Per stream | TTFT |
| ---: | ---: | ---: | ---: |
| 1 | 84.0&nbsp;tok/s | 86.7&nbsp;tok/s | 157&nbsp;ms |
| 4 | 157.2&nbsp;tok/s | 43.3&nbsp;tok/s | 244&nbsp;ms |
| 8 | 213.7&nbsp;tok/s | 28.3&nbsp;tok/s | 340&nbsp;ms |
| 16 | 295.0&nbsp;tok/s | 19.2&nbsp;tok/s | 331&nbsp;ms |
| 32 | **409.2&nbsp;tok/s** | 13.4&nbsp;tok/s | 642&nbsp;ms |
| 64 | **547.5&nbsp;tok/s** | 8.9&nbsp;tok/s | 911&nbsp;ms |

High-concurrency `BINV=1` throughput (`256` output tokens, `T=0`, `54/54` exact `Solo == Batch` parity across `C=8..64`):

| Streams | Code total | Prose total | `Solo == Batch` |
| ---: | ---: | ---: | :---: |
| 16 | 616.9&nbsp;tok/s | 381.3&nbsp;tok/s | 6/6 |
| 32 | 849.1&nbsp;tok/s | 521.3&nbsp;tok/s | 10/10 |
| 48 | 970.6&nbsp;tok/s | 630.8&nbsp;tok/s | 14/14 |
| 64 | **1,063.3&nbsp;tok/s** | **730.0&nbsp;tok/s** | 16/16 |

Cold prefill of `sparkDash`'s synthetic, unique prompts. Real text uses the model's experts differently, so its rate can differ. The rate leaves out about 0.1&nbsp;s of fixed overhead; TTFT is the full measured time. With a GLP vector loaded, prefill rates differ.

| Context | Prefill | TTFT |
| :--- | ---: | ---: |
| 4K | 12,262&nbsp;tok/s | 436&nbsp;ms |
| 8K | 15,422&nbsp;tok/s | 633&nbsp;ms |
| 16K | **16,851&nbsp;tok/s** | 1.07&nbsp;s |
| 32K | **17,887&nbsp;tok/s** | 1.93&nbsp;s |
| 64K | **18,339&nbsp;tok/s** | 3.68&nbsp;s |
| 128K | **18,398&nbsp;tok/s** | 7.23&nbsp;s |
| 256K | **17,849&nbsp;tok/s** | 14.79&nbsp;s |

### Multi-turn prefix caching

Time to first token, against a cold prefill of the same prompt. The first two rows are the median of 3 runs, the others one run.

| Prompt | Cold | Cached |
| :--- | ---: | ---: |
| 57.5K, same prompt again | 3,824&nbsp;ms | 18.7&nbsp;ms |
| 64K + 286 new tokens | 4,229&nbsp;ms | 628&nbsp;ms |
| 128K document, last 200 tokens edited | 8.79&nbsp;s | 0.64&nbsp;s |
| 128K document, edit at 64.5K | 5.77&nbsp;s | 2.13&nbsp;s |
| 40K document, new question | 2.78&nbsp;s | 0.58&nbsp;s |

A cached prefix is only reused where the result equals a cold prefill, so a short follow-up still recomputes at least about 5.1K tokens. Details: [prefix caching](docs/running.md#multi-turn-prefix-caching).

### Quality

| Check | Result |
| :--- | :--- |
| [RealMark](https://github.com/kindlingai/realmark) quick | 1,806.3 · 98.5% (Grade A) |
| `qeval`, 75 tasks | 72/75 |
| Same output alone and under load (`C=8..64`) | Pass, `54/54` byte-identical at `T=0` (`BINV=1`) |
| Needle retrieval at 118,752 and 459,951 tokens | Pass |

Honest limits:

- Lossless means original weights and no lossy quantization. It does not mean bit-identical to DeepSeek's reference code. [Quality](docs/quality.md) explains what was checked and the one known difference.
- Prompts that are prefilled together can round differently from a single cold prefill. Both results are valid. See the [exactness rule](docs/running.md#exactness-rule).

## 🧱 Verified stack

| Component | Version |
| :--- | :--- |
| Hardware | 4 × NVIDIA DGX Spark, 200G RoCE switch |
| OS | NVIDIA DGX OS 7.5.0 (Ubuntu 24.04.3 LTS, ARM64) |
| Kernel | `6.17.0-1032-nvidia` |
| GPU driver | 595.91.07 |
| CUDA Toolkit | 13.0.88 (default); 13.5.79 as an [optional build](docs/running.md#optional-side-by-side-cuda-13579-build-ptx-9192) |
| cuBLASLt runtime | 13.1.1.3 (CUDA 13.0) or 13.11.0.59 (CUDA 13.5), detected at startup |
| RDMA | rdma-core 50.0, ConnectX-7 200G RoCEv2 |
| Compilers and Python | g++ 13.3.0, rustc 1.100.0, Python 3.12.3 |

## 🚀 Quick start

Four steps, all run from **rank 0**. The [operations guide](docs/running.md#from-hugging-face-to-the-first-request) has the commands for steps 1–3, ready to copy.

Before you start:

- Use the same software stack on all four Sparks.
- Set up passwordless SSH from rank 0 to all four Sparks, including itself. The examples use `spark-01` to `spark-04` in rank order.
- Free disk space: 510&nbsp;GB for the download and 600&nbsp;GB for the packs on rank 0, and 150&nbsp;GB on each other Spark.
- [Upgrading from an earlier version?](docs/running.md#upgrading-from-an-earlier-version) Keep your packs.

1. **[Build](docs/running.md#1-build-on-gb10)** the engine and the server. For the README numbers, also make the optional [CUDA 13.5.79 build](docs/running.md#optional-side-by-side-cuda-13579-build-ptx-9192) (switchless ring: append `SPARKNET_DIR=...` to its `make` line).
2. **[Download and pack](docs/running.md#2-pin-the-checkpoint-and-pack-all-four-ranks)** the model for all four Sparks.
3. **[Copy](docs/running.md#3-distribute-and-verify-each-rank)** each Spark its share, checked by SHA-256.
4. **Configure and launch**, as below.

Copy the example configuration and set three things in it:

- `DS41_HOSTS`: your SSH aliases, in rank order
- `DS41_PEERS`: your RoCE addresses, in place of `198.51.100.11` to `.14` ([switchless ring](docs/switchless-ring.md#configure-and-launch): management-LAN addresses)
- `DS41_VERBS`: your RDMA device names and GID index (`ibv_devinfo` lists them)

```bash
cp -n scripts/cluster.conf.example cluster.conf   # then edit it
scripts/cluster_4x_start.sh --config cluster.conf --dry-run
scripts/cluster_4x_start.sh --config cluster.conf
curl -fsS http://127.0.0.1:8199/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Say hello."}],"temperature":0,"max_tokens":64}'
```

**Fast profile (CUDA 13.5.79 build).** All fast decode, prefill, elastic KV VMM, concurrent decode, adaptive prefill slicing and Vision settings are enabled by default in `scripts/cluster_4x_start.sh` (override any of them with `=0` in `DS41_ENV`). To use the optional CUDA 13.5.79 build, add these two lines to `cluster.conf`:

```bash
# Same paths on all four Sparks. DS41_CUDA_LIB_DIR holds libcublasLt 13.11.0.59 (or 13.1.1.3).
DS41_CUDA_LIB_DIR=/path/to/cuda-13.5/lib64
DS41_LIB=/path/to/ds41-fast/build-135/libds41_fast.so
# Benchmarks only: add DS41_PREFIX_PARK=0 inside DS41_ENV=(...) so every prompt is cold.
```

The server listens on `127.0.0.1:8199` on rank 0 only. To stop it, run `scripts/cluster_4x_stop.sh --config cluster.conf`. Native Vision is enabled by default (pass `--no-vision` to disable it). `--glp FILE` adds [runtime activation steering / abliteration](docs/glp.md) from a GGUF vector file. It edits no weights, is off by default and changes the output by design.

The [Responses API](docs/running.md#responses-api) keeps the conversation on the server, so a follow-up sends only the new input and the previous response's `id`:

```bash
id=$(curl -fsS http://127.0.0.1:8199/v1/responses -H 'Content-Type: application/json' \
  -d '{"input":"Pick a number from 1 to 10."}' | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
curl -fsS http://127.0.0.1:8199/v1/responses -H 'Content-Type: application/json' \
  -d "{\"previous_response_id\":\"$id\",\"input\":\"Double it.\"}"
```

Stored conversations live in rank 0's memory for an hour after last use, and any client that has an ID can read them: the server has no authentication. Send `"store":false` or set `DS41_RESPONSES_STORE_MAX=0` to keep nothing.

To check your install and run the benchmarks yourself, see [Qualify and measure](docs/running.md#qualify-and-measure).

## 📚 Docs

- [Operations](docs/running.md): upgrading, prefix caching, configuration, benchmarks
- [Tuning](docs/tuning.md): every `DS41_*` setting and its default
- [Quality](docs/quality.md): what "lossless" covers and how it is checked
- [Vision](docs/vision.md) · [GLP steering](docs/glp.md) · [Switchless ring](docs/switchless-ring.md)
- [Architecture](docs/architecture.md) · [Design notes](docs/design-notes.md) · [Kernel benchmarks](docs/benchmarks.md) · [Reference tools](tools/README.md)

## 🙏 Credits and license

ds41-fast builds on the work of others: DeepSeek AI (model), NVIDIA (DGX Spark), Andy Shu (`dsgb10`), Patrick Moorhead (`pico-dgx-ds4`), MiaAI-Lab (recipes and `sparkDash`), Christopher Owen (`dgx-spark-networking`, switchless ring), `@nickharris808` (`certhead`), Matt Suiche (GLP and Weightless) and Kindling AI (RealMark). [Credits](CREDITS.md) has the full list with links.

The code uses the [MIT License](LICENSE). Model weights are a separate download under their upstream terms.
