# ds41-fast ⚡

**Run [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on four NVIDIA DGX Sparks: original weights, lossless, one tensor-parallel rank per Spark.**

There is no framework underneath. A custom C++/CUDA engine runs the model, the Sparks talk to each other over 200G RoCE, and a small Rust server speaks the OpenAI and Anthropic APIs.

Version **v0.10.1** · [Changelog](CHANGELOG.md) · [Quick start](#-quick-start) · [Docs](#-docs)

## ✨ What you get

- **Fast single stream:** 100.8&nbsp;tok/s on `speedbench` with thinking on, 120&nbsp;ms to the first token
- **Many users at once:** 291.5&nbsp;tok/s in total across 16 streams, 492.5&nbsp;tok/s across 64
- **Fast prompt reading:** 17,575&nbsp;tok/s on a cold 64K prompt (synthetic text, see [sparkDash](#sparkdash))
- **Prefix caching:** follow-up turns and edited long prompts reuse earlier work. A short new turn on a 64K conversation gets its first token in 628&nbsp;ms instead of 4,229&nbsp;ms
- **Lossless:** original weights, no lossy quantization, and the same output alone or under load
- **Long context:** up to 1M tokens per request, 64 request slots
- **Native Vision:** PNG and JPEG input on by default (zero-copy weights from `rank0.ds41`, 0-ULP match on text-only requests; pass `--no-vision`, or `DS41_VISION=0` in `cluster.conf`, to disable)
- **Three APIs:** OpenAI `/v1/chat/completions` and [`/v1/responses`](docs/running.md#responses-api), Anthropic `/v1/messages` (works with Claude Code), with live streaming of thinking, text and tool calls

Every feature above is on by default, including the fast decode and prefill kernels. There is nothing to tune first. The benchmark figures use the optional CUDA 13.5.79 build and a few opt-in settings; see [Performance](#-performance).

| Optional | How | What it does |
| :--- | :--- | :--- |
| [Vision off](docs/vision.md) | `--no-vision` (or `DS41_VISION=0` in `cluster.conf`) | Disables native PNG/JPEG vision to save the 211.3&nbsp;MiB encoder workspace |
| [GLP steering](docs/glp.md) | `--glp FILE`, `--glp-alpha A` | Steers the model with a vector file you supply. This changes the output by design |
| [Switchless ring](docs/switchless-ring.md) | Build with `SPARKNET_DIR=...` | Runs four Sparks without a switch. The default build needs a 200G RoCE switch |
| Fast build | [CUDA 13.5.79 build](docs/running.md#optional-side-by-side-cuda-13579-build-ptx-9192) | PTX 9.1/9.2 quantization and reduction kernels |
| Elastic KV memory | `DS41_KV_VMM=1` | Maps KV memory on demand: about 18&nbsp;GiB more free RAM per node at boot |
| Concurrent decode | `DS41_CONC_UNIFY=1` | Tuned scheduling for 2 to 64 streams |
| Mixed prefill and decode | `DS41_PREFILL_SLICE_ADAPTIVE=1` | Running streams keep decoding while a long prompt prefills |
| Cache off | `DS41_PREFIX_PARK=0` inside `DS41_ENV` in `cluster.conf` | Use it for multi-tenant serving, because cached state is shared across requests, and for cold-prefill benchmarks |

All other settings are in the [tuning reference](docs/tuning.md).

## 📊 Performance

Measured on four DGX Sparks with the [example configuration](scripts/cluster.conf.example) and no GLP vector. Prefix caching is off, so every prompt is cold, except in the prefix caching table. The [changelog](CHANGELOG.md#documentation) lists the build behind each table.

The `speedbench` quick and `sparkDash` tables were measured with the optional CUDA 13.5.79 build, runtime `libcublasLt` 13.11.0.59, `--vision` loaded, and the [fast profile](#-quick-start): the default flags plus `DS41_KV_VMM=1 DS41_CONC_UNIFY=1 DS41_C1_TREE_COST_V2=1 DS41_C1_DUAL_CONF_CUTOFF=1 DS41_GRAPH_NODE_PRIO=0`.

### speedbench

Single stream, [`speedbench`](https://github.com/knapcio/speedbench) quick mode: 30 prompts × 3 seeds, `T=1.0`, thinking on.

| Category | Decode |
| :--- | ---: |
| **All (geomean)** | **100.8&nbsp;tok/s** |
| Agentic | 121.8&nbsp;tok/s |
| Code | 113.2&nbsp;tok/s |
| Structured | 111.1&nbsp;tok/s |
| Long context | 98.3&nbsp;tok/s |
| Prose | 87.7&nbsp;tok/s |
| Multilingual | 86.0&nbsp;tok/s |

Median decode 100.7&nbsp;tok/s, median time to first token 119.9&nbsp;ms. 90 of 90 runs valid, 2 of 2 sentinels identical.

Long prompts, `speedbench longctx`, geometric mean of 3 documents per size:

| Context | Decode | TTFT | Tokens |
| :--- | ---: | ---: | ---: |
| 16K | 85.4&nbsp;tok/s | 1.50&nbsp;s | 18,670 |
| 64K | 92.9&nbsp;tok/s | 5.15&nbsp;s | 74,654 |

### sparkDash

Concurrent decode, [`sparkDash`](https://github.com/MiaAI-Lab/sparkDash): distinct prompts, 400 tokens per request.

| Streams | Total | Per stream | TTFT |
| ---: | ---: | ---: | ---: |
| 1 | 86.5&nbsp;tok/s | 89.0&nbsp;tok/s | 139&nbsp;ms |
| 4 | 156.2&nbsp;tok/s | 41.3&nbsp;tok/s | 267&nbsp;ms |
| 8 | 211.6&nbsp;tok/s | 28.1&nbsp;tok/s | 399&nbsp;ms |
| 16 | 291.5&nbsp;tok/s | 19.0&nbsp;tok/s | 372&nbsp;ms |
| 32 | 402.1&nbsp;tok/s | 13.3&nbsp;tok/s | 721&nbsp;ms |
| 64 | 492.5&nbsp;tok/s | 7.8&nbsp;tok/s | 878&nbsp;ms |

Cold prefill of `sparkDash`'s synthetic, unique prompts. Real text uses the model's experts differently, so its rate can differ. The rate leaves out about 0.1&nbsp;s of fixed overhead; TTFT is the full measured time. With a GLP vector loaded, prefill rates differ.

| Context | Prefill | TTFT |
| :--- | ---: | ---: |
| 4K | 12,578&nbsp;tok/s | 427&nbsp;ms |
| 8K | 15,554&nbsp;tok/s | 628&nbsp;ms |
| 16K | 16,162&nbsp;tok/s | 1.11&nbsp;s |
| 32K | 17,252&nbsp;tok/s | 2.00&nbsp;s |
| 64K | 17,575&nbsp;tok/s | 3.83&nbsp;s |
| 128K | 17,611&nbsp;tok/s | 7.54&nbsp;s |
| 256K | 17,104&nbsp;tok/s | 15.43&nbsp;s |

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
| [RealMark](https://github.com/kindlingai/realmark) quick | 1,756.2 · 98.5% (Grade A) |
| `qeval`, 75 tasks | 72/75 |
| Same output alone and with 8 concurrent requests | Pass, byte-identical at `T=0` and `T=1.0` |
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

**Fast profile** (the README numbers). The fast decode and prefill flags are on by default; each can be turned off with `=0` in `DS41_ENV`. In `cluster.conf`:

```bash
# Keep the array on one line. The last five settings are the opt-in part of the fast profile.
DS41_ENV=(DS41_SPEC_K=5 DS41_ENGRAM_CACHE_MIB=8192 DS41_DRIVER_BURST_CAP_US=12000 DS41_KV_VMM=1 DS41_CONC_UNIFY=1 DS41_C1_TREE_COST_V2=1 DS41_C1_DUAL_CONF_CUTOFF=1 DS41_GRAPH_NODE_PRIO=0)
# With the CUDA 13.5.79 build, also set these two (same paths on all four Sparks).
# DS41_CUDA_LIB_DIR holds libcublasLt 13.11.0.59 or 13.1.1.3 (/usr/local/cuda-13.0/lib64).
DS41_CUDA_LIB_DIR=/path/to/cuda-13.5/lib64
DS41_LIB=/path/to/ds41-fast/build-135/libds41_fast.so
# Optional: add DS41_PREFILL_SLICE_ADAPTIVE=1 so streams keep decoding during long prefills.
# Benchmarks only: add DS41_PREFIX_PARK=0 so every prompt is cold.
```

The server listens on `127.0.0.1:8199` on rank 0 only. To stop it, run `scripts/cluster_4x_stop.sh --config cluster.conf`. Native Vision is enabled by default (pass `--no-vision` to disable it); add `--glp` if you need steering.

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
