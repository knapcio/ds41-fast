# ds41-fast ⚡

**Run [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) across four NVIDIA DGX Sparks — 100% lossless, original weights, one tensor-parallel rank per node.**

There is no framework underneath: a custom C++/CUDA engine for GB10 (`sm_121a`), raw ConnectX-7 200G RoCE RDMA, lossless speculative decoding (`BINV=1`), and a small Rust server speaking both OpenAI and Anthropic APIs.

**Current version · v0.7.9** (2026-12-18) ·
[Run it](#-from-hugging-face-to-the-first-request) · [Operations](docs/running.md) · [Tuning](docs/tuning.md) · [Architecture](docs/architecture.md) · [Design notes](docs/design-notes.md) · [Quality](docs/quality.md) · [Vision](docs/vision.md) · [GLP](docs/glp.md) · [Switchless guide](docs/switchless-ring.md) · [Changelog](CHANGELOG.md)

## ✨ What you get

- **Single-stream decode:** **94.4&nbsp;tok/s** geomean on `speedbench` with thinking on, **117.0&nbsp;ms** median TTFT
- **Concurrent decode:** TODO(final build) across 16 streams, TODO(final build) across 64
- **Cold prefill:** **13,910&nbsp;tok/s** at 8K, **15,733&nbsp;tok/s** at 64K, **15,473&nbsp;tok/s** at 256K (no GLP vector, about 0.1&nbsp;s of fixed overhead subtracted)
- **Lossless:** original weights, and speculative decoding that gives the same output alone or under load (`BINV=1`). Scores **1,898.1 (98.7%, Grade&nbsp;A)** on RealMark quick and **72/75** on `qeval`
- **Context:** **1M tokens** per request, with a shared 20,971,520-token KV pool, 64 slots and an 8&nbsp;GiB/rank Engram cache
- **APIs:** OpenAI `/v1/chat/completions` and [`/v1/responses`](docs/running.md#responses-api), Anthropic `/v1/messages` (including Claude Code), with live SSE streaming of thinking, prose and tool-call arguments

**On by default** (since v0.7.6 unless noted). Set the variable to `0` to turn one off. The shipped defaults are [the values we run in production](docs/tuning.md#2-built-in-production-defaults-no-longer-needed-in-clusterconf), so there is nothing to tune first:

| Feature | Variable | What it does |
| :--- | :--- | :--- |
| [Prefix caching](docs/running.md#multi-turn-prefix-caching) | `DS41_PREFIX_PARK` | TODO(final build): TTFT of a repeated 57.5K prompt and of a 64K follow-up |
| [Prefix resume](#prefix-resume) | `DS41_PREFIX_RESUME` (level `2`) | Edited or re-asked long prompts reuse the cached prefix: a 128K tail edit takes TODO(final build) instead of a full prefill |
| [Fused GLP path](docs/glp.md) | `DS41_GLP_FUSED` | 1–2% faster decode while a GLP vector is loaded; no effect without one |
| [Decode mHC side stream](docs/tuning.md#decode-kernel--pipeline-defaults) | `DS41_MHC_SIDE_STREAM` | Overlaps the deferred mHC projection with attention during decode (since v0.7.8) |
| [Decode wait-window L2 prefetch](docs/tuning.md#decode-kernel--pipeline-defaults) | `DS41_L2PF_WINDOWS` (mask `31`), `DS41_ATTN_WINDOW_L2PF` | Prefetches the next weights into L2 while decode waits on collectives and while the attention core runs (since v0.7.9; bit `16` since v0.8.0) |
| [Equal drafting for concurrent requests](docs/tuning.md#decode-kernel--pipeline-defaults) | `DS41_B18_LEAD_CUTOFF` (`0`), `DS41_B18_STRAGGLER_FLOOR` (`1`) | +13–18% aggregate at 2–16 requests that do not start together (since v0.7.9). `16` and `0.02` restore the old limit |

Set `DS41_PREFIX_PARK=0` for cold-prefill benchmarks and for multi-tenant serving, since cached state is shared across requests.

**Opt-in features**, off by default. None needs repacking from v0.6.0:

| Feature | Enable with | What it does |
| :--- | :--- | :--- |
| [Native Vision](docs/vision.md) | `--vision` | PNG and JPEG input |
| [GLP steering](docs/glp.md) | `--glp FILE` | Activation steering from a GGUF vector file |
| [Switchless ring](docs/switchless-ring.md) | Build with `SPARKNET_DIR=...` | Runs four Sparks without a switch through `dgx-spark-networking` |

The default build needs a 200G RoCE switch.

## 📊 Performance

Measured on rank 0 (`127.0.0.1:8199`) across four DGX Sparks with the [example configuration](scripts/cluster.conf.example), no GLP vector and profiling off, on 2026-12-18. The concurrency, long-context, prefix-caching and prefix-resume tables are from the final v0.7.9 build. All other figures are from the v0.7.9 release candidate, which lacks the Engram fix, the prefix-cache changes and the two concurrency defaults. `speedbench`, `sparkDash` and cold long-context figures use `DS41_PREFIX_PARK=0`, so every prompt is a cold prefill.

### speedbench

**Single-stream decode:** `speedbench run --mode quick`, 30 prompts × 3 seeds, `T=1.0`, `top_p=1.0`, thinking on

| Category | Prompts | Geomean | tok/step |
| :--- | ---: | ---: | ---: |
| **ALL** | **30** | **94.4&nbsp;tok/s** | **2.89** |
| Agentic | 4 | 113.3&nbsp;tok/s | 3.84 |
| Structured | 4 | 103.9&nbsp;tok/s | 3.46 |
| Code | 6 | 104.3&nbsp;tok/s | 3.57 |
| Long context | 4 | 92.0&nbsp;tok/s | 2.89 |
| Multilingual | 4 | 83.0&nbsp;tok/s | 2.39 |
| Prose | 8 | 82.4&nbsp;tok/s | 2.41 |

All 90 requests gave a valid decode measurement (`0` failed, `0` buffered tool-call spikes). Median is **92.2&nbsp;tok/s**, aggregate **92.6&nbsp;tok/s** and median TTFT **117.0&nbsp;ms**. Both sentinels were byte-identical, with -0.436% drift. Tool calls stream live: `agentic-01` runs at 136–189&nbsp;tok/s with about 500&nbsp;ms TTFT.

**Cold long context:** `speedbench longctx`, geometric mean of 3 documents per size

| Context | Decode | TTFT | Tokens |
| :--- | ---: | ---: | ---: |
| 16K | TODO(final build) | TODO | TODO |
| 64K | TODO(final build) | TODO | TODO |

### Multi-turn prefix caching

Median of 3, compared with a cold prefill of the same prompt (`DS41_PREFIX_PARK=0`)

| Prompt | Cold TTFT | Cached TTFT | Speedup |
| :--- | ---: | ---: | ---: |
| 18K, same prompt again | TODO(final build) | TODO | TODO |
| 57.5K, same prompt again | TODO(final build) | TODO | TODO |
| 20K + 300 new tokens | TODO(final build) | TODO | TODO |
| 64K + 300 new tokens | TODO(final build) | TODO | TODO |
| 64K + 6,000 new tokens | TODO(final build) | TODO | TODO |

- **Same prompt again:** nothing is recomputed.
- **Short follow-up:** at least about 5.1K rows are recomputed through [prefix resume](#prefix-resume), so that they run in the same kernels as a cold prefill. Before v0.7.9 only the new rows were computed, which was faster but could change the output.
- **Follow-up of 4,096 or more rows:** only the new rows are computed, if the chunk layout allows it.

<!-- TODO(release decision): drop the next sentence if the layer-20 input-norm fix goes in -->
Without a GLP vector, a cached reply can still differ from a cold one by rounding ([known limitation](docs/running.md#known-limitation-without-a-glp-vector)). See the [exactness rule](docs/running.md#exactness-rule) for details. Caching is on by default since v0.7.6; set `DS41_PREFIX_PARK=0` to [measure cold prefill](docs/running.md#multi-turn-prefix-caching).

### Prefix resume

On by default since v0.7.6 (`DS41_PREFIX_RESUME=2` with prefix caching). A prompt that diverges from a cached one before its checkpoints, such as an edited tail of a long document or a new question after a shared document, recomputes only the rows whose state depends on the change.

| Case | Cold TTFT | Resumed TTFT |
| :--- | ---: | ---: |
| 128K document, last 200 tokens edited | TODO(final build) | TODO |
| 128K document, edit at 64.5K | TODO(final build) | TODO |
| 40K document, new question | TODO(final build) | TODO |
| 17K document, new question | TODO(final build) | TODO |

`DS41_PREFIX_RESUME=1` is the conservative variant: it replays whole prefill chunks, so it is slower (about TODO(final build) for the 128K tail edit).

### Quality and qualification

| Check | Result | Scope |
| :--- | :--- | :--- |
| RealMark (quick) | **1,898.1&nbsp;·&nbsp;98.7%&nbsp;(A)** | 1 lane, 3 tool-calling tasks, 21K ctx, thinking off, 33.4&nbsp;s, 0% leak |
| qeval (75 tasks) | **72/75&nbsp;(96.0%)** | code&nbsp;24/25 · format&nbsp;7/7 · json&nbsp;6/8 · math&nbsp;14/14 · prose&nbsp;5/5 · reason&nbsp;16/16 |
| Determinism | **PASS&nbsp;(8/8&nbsp;+&nbsp;solo=C8)** | T=0 and T=1.0 thinking on, BINV=1, byte-identical |
| RDMA counters | **PASS&nbsp;(delta=0)** | 16/16 ConnectX-7 `packet_seq_err` counters across 4 nodes |
| Needle retrieval | **PASS&nbsp;(2/2)** | 118,752&nbsp;tokens (14.7K&nbsp;tok/s) and 459,951&nbsp;tokens (14.4K&nbsp;tok/s) |
| C64 isolation | **PASS&nbsp;(0&nbsp;leaks)** | 64 concurrent slots, 4.81–5.78&nbsp;GiB free RAM post-peak |
| SSE & disconnect | **PASS** | `[DONE]` + usage, mid-stream abort reaps slot to 0 |

**v0.7.9 live checks** on four Sparks, with RDMA `delta=0` on 16/16 counters in every mode:

| Mode | Result | Free RAM per node |
| :--- | :--- | ---: |
| Default (Vision and GLP off) | **PASS&nbsp;(6/6)** `qualify`, 0&nbsp;B extra VRAM, 0 extra kernels | 5.33–6.13&nbsp;GiB |
| `--vision` | **PASS** OpenAI PNG OCR and shapes · Anthropic JPEG in 0.69&nbsp;s · 9.5K-token context with a late PNG in 2.02&nbsp;s | 5.07–6.06&nbsp;GiB |
| `--vision`, text-only requests | **0-ULP** match vs stock | — |
| `--glp` | **PASS** alpha 0.0 is a 0-ULP no-op · alpha 1.0 steering active, alone and with `--vision` | 4.99–6.16&nbsp;GiB |

Vision adds 0.00&nbsp;MiB of weight RAM and a 211.30&nbsp;MiB workspace.

**Two separate claims:**

- **Internal determinism** means the engine agrees with itself. With `BINV=1`, results are `0-ULP` identical at any batch size or concurrency.
- **Reference parity** means the engine agrees with DeepSeek's official `inference/model.py`. The evidence is an [operator test on real checkpoint tensors](tests/test_real_1214_golden_layer.cu), a [40-layer PyTorch reference](tools/golden_teacher_1214.py), and the RealMark and qeval task scores above.

[Quality](docs/quality.md) explains what each one proves.

### sparkDash

**Decode:** prose, `temperature=1.0`, thinking on, `max_tokens=400`

| Concurrency | Aggregate | Per stream | TTFT |
| :--- | ---: | ---: | ---: |
| ×1<sup>1</sup> | **82.2&nbsp;tok/s** | 82.2&nbsp;tok/s | 146&nbsp;ms |
| ×2 | TODO(final build) | TODO | TODO |
| ×4 | TODO(final build) | TODO | TODO |
| ×8 | TODO(final build) | TODO | TODO |
| ×16 | TODO(final build) | TODO | TODO |
| ×32 | TODO(final build) | TODO | TODO |
| ×64 | TODO(final build) | TODO | TODO |

<sup>1</sup> 10-run `×1` stability check (`T=1.0`, thinking on): **87.3&nbsp;tok/s** median (**87.3&nbsp;tok/s** mean, range `81.9–93.3`), **126&nbsp;ms** median TTFT.

**Prefill:** cold, unique prompts, no GLP vector (`sparkDash` 16-token overhead calibration, 100.9&nbsp;ms)

The rate is tokens / (TTFT − overhead): `sparkDash` subtracts the time to first token of a 16-token prompt, about 0.1&nbsp;s. The TTFT column is the full measured time. With a GLP vector, prefill usually takes another path and the rates differ.

| Context | Prefill | TTFT | Tokens |
| :--- | ---: | ---: | ---: |
| 4K | **9,913.3&nbsp;tok/s** | 516&nbsp;ms | 4,117 |
| 8K | **13,910.2&nbsp;tok/s** | 691&nbsp;ms | 8,212 |
| 16K | **14,912.5&nbsp;tok/s** | 1.20&nbsp;s | 16,406 |
| 32K | **15,370.2&nbsp;tok/s** | 2.23&nbsp;s | 32,787 |
| 64K | **15,732.8&nbsp;tok/s** | 4.27&nbsp;s | 65,552 |
| 128K | **15,724.9&nbsp;tok/s** | 8.44&nbsp;s | 131,092 |
| 256K | **15,473.3&nbsp;tok/s** | 17.04&nbsp;s | 262,163 |

See [quality checks](docs/quality.md) for the method and [historical benchmarks](docs/benchmarks.md) for individual GPU kernels and simulator calibration.

## 🧱 Verified stack

| Component | Version or configuration |
| :--- | :--- |
| Hardware | 4&nbsp;×&nbsp;NVIDIA DGX Spark GB10, one TP4 rank per node |
| OS | NVIDIA DGX&nbsp;OS&nbsp;7.5.0 (Ubuntu&nbsp;24.04.3&nbsp;LTS, ARM64) |
| Kernel | `6.17.0-1032-nvidia` |
| GPU driver | 595.91.07 |
| CUDA Toolkit | 13.0.88 (`sm_121a`) |
| RDMA / RoCE | rdma-core&nbsp;50.0, ConnectX-7 200G RoCEv2 |
| Compilers and Python | g++&nbsp;13.3.0, rustc&nbsp;1.100.0, Python&nbsp;3.12.3 |

## 🚀 From Hugging Face to the first request

Run every block in order, in one Bash session, at the repository root on **rank 0**.

**Upgrading from v0.6.0 or v0.7.x?** Keep your packs. [Rebuild and deploy the binary and library](docs/running.md#upgrading-from-v060-or-v07x) together on all four nodes, then relaunch.

**Before you start:**

- Use the same software stack on all four nodes.
- Set up noninteractive SSH from rank 0 to all four aliases, including itself. The examples use `spark-01` to `spark-04` in rank order.
- Start with empty model and pack directories for a new revision.
- Check free disk space against these planning allowances:

| Data | Node | Allow |
| :--- | :--- | ---: |
| 48 source shards | Rank 0 | 510&nbsp;GB |
| Four packs and tables | Rank 0 | 600&nbsp;GB |
| One rank's share | Each worker | 150&nbsp;GB |

### 1. Build on GB10

Install the CUDA and Rust toolchains from the table above first. Every node also needs `rsync`, `curl`, `util-linux`, `rdma-core` and `ibverbs-utils`. The host tests use Clang by default.

```bash
set -euo pipefail
umask 077
sudo apt-get update
sudo apt-get install -y build-essential clang libibverbs-dev python3-venv \
  rsync curl util-linux rdma-core ibverbs-utils
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install huggingface_hub numpy torch safetensors tokenizers
mkdir -p receipts "$HOME/ds41-run"
python3 -m pip freeze > receipts/python.txt
if [[ -e .git ]]; then git rev-parse HEAD > receipts/source-revision.txt; fi
make test-all
python3 -B scripts/test_cluster_4x.py
make cuda-check
make -B lib-cuda
cargo build --locked --release --manifest-path front/Cargo.toml
install -m 755 front/target/release/ds41-serve "$HOME/ds41-run/"
install -m 644 build/libds41_fast.so "$HOME/ds41-run/"
(cd "$HOME/ds41-run" && sha256sum ds41-serve libds41_fast.so) > receipts/runtime.sha256
```

### 2. Pin the checkpoint and pack all four ranks

The first run records the resolved Hugging Face commit, and later runs reuse it. To choose a snapshot, set `HF_REVISION` to its full commit hash first. Keep embedding weights replicated.

```bash
REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214
MODEL="$HOME/models/${REPO##*/}"
PACK="$HOME/models/ds41-pack-tp4"
if [[ -z ${HF_REVISION:-} && -s receipts/hf-revision.txt ]]; then
  HF_REVISION=$(cat receipts/hf-revision.txt)
fi
if [[ -z ${HF_REVISION:-} ]]; then
  HF_REVISION=$(python3 -c 'from huggingface_hub import model_info; import sys; print(model_info(sys.argv[1]).sha)' "$REPO")
fi
[[ $HF_REVISION =~ ^[0-9a-f]{40}$ ]] || exit 1
printf '%s\n' "$HF_REVISION" > receipts/hf-revision.txt
hf download "$REPO" --revision "$HF_REVISION" --local-dir "$MODEL"
test "$(find "$MODEL" -maxdepth 1 -name 'model-*-of-00048.safetensors' | wc -l)" -eq 48
python3 pack/pack_model_1214.py --model-dir "$MODEL" \
  --all-ranks --world-size 4 --out-dir "$PACK"
python3 pack/export_aux_tables_1214.py --model-dir "$MODEL" \
  --world-size 4 --out-dir "$PACK" --split-engram --cert-int8
cp "$MODEL/tokenizer.json" "$PACK/tokenizer.json"
python3 -B pack/export_engram_hash_1214.py --tokenizer "$PACK/tokenizer.json" --out-dir "$PACK"
du -sh "$MODEL" "$PACK"
```

### 3. Distribute and verify each rank

Rank 0 keeps the full pack. Each worker gets the shared runtime files plus its own weights, Engram tables and INT8 head. Use a fresh destination for each release.

```bash
hosts=(spark-01 spark-02 spark-03 spark-04)
for r in 0 1 2 3; do
  host=${hosts[r]}
  files=(pack_manifest.json tokenizer.json engram_manifest.json cert_int8_manifest.json
         engram_hash_meta_1214.bin "rank$r.ds41" "engram_L1_rank$r.bin" "engram_L14_rank$r.bin"
         "ds41_cert_int8_head_rank$r.bin")
  (cd "$PACK" && sha256sum "${files[@]}") > "receipts/rank$r.sha256"
  if (( r > 0 )); then
    ssh "$host" 'mkdir -p ds41-run models/ds41-pack-tp4'
    rsync -a "$HOME/ds41-run/"{ds41-serve,libds41_fast.so} "$host:ds41-run/"
    (cd "$PACK" && rsync -a "${files[@]}" "$host:models/ds41-pack-tp4/")
  fi
  ssh "$host" 'cd models/ds41-pack-tp4 && sha256sum -c -' < "receipts/rank$r.sha256"
done
```

### 4. Configure RoCE and launch

Edit `cluster.conf` when the block opens it:

| Setting | Set it to |
| :--- | :--- |
| `DS41_HOSTS` | Your SSH aliases, in rank order |
| `DS41_PEERS` | Your RoCE addresses, replacing `198.51.100.11` to `.14` |
| `DS41_VERBS` | Your RDMA device names and GID index |

The engine uses the first GID index for both devices. The memory settings, including `DS41_MIN_FREE_MIB=3072`, are already in the template.

```bash
if [[ ! -e cluster.conf ]]; then cp scripts/cluster.conf.example cluster.conf; fi
"${EDITOR:-vi}" cluster.conf
scripts/cluster_4x_start.sh --config cluster.conf --dry-run
scripts/cluster_4x_start.sh --config cluster.conf
curl -fsS http://127.0.0.1:8199/health_generate
curl -fsS http://127.0.0.1:8199/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Say hello."}],"temperature":0,"max_tokens":64}'
```

The [Responses API](docs/running.md#responses-api) keeps the conversation on the server, so a follow-up sends only the new input and the previous response's `id`:

```bash
id=$(curl -fsS http://127.0.0.1:8199/v1/responses -H 'Content-Type: application/json' \
  -d '{"input":"Pick a number from 1 to 10."}' | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
curl -fsS http://127.0.0.1:8199/v1/responses -H 'Content-Type: application/json' \
  -d "{\"previous_response_id\":\"$id\",\"input\":\"Double it.\"}"
```

Stored conversations live in rank 0's memory for an hour after last use, and any client that has an ID can read them: the server has no authentication. Send `"store":false` or set `DS41_RESPONSES_STORE_MAX=0` to keep nothing.

Rank 0 serves HTTP on `127.0.0.1:8199` only. Workers have no HTTP listener. Before benchmarking, [check the Engram attachments and effective settings](docs/running.md#what-to-check-before-measuring) on every rank.

To turn on the opt-in features, stop the cluster and add flags to the launch command:

| Flag | Enables |
| :--- | :--- |
| `--vision` | [PNG and JPEG input](docs/vision.md) |
| `--glp FILE` | [Steering](docs/glp.md) from a GGUF vector file you supply |
| `--glp-alpha A` | Steering strength, `0.0` to `8.0` |

The switchless ring has no launch flag. [Rebuild with `SPARKNET_DIR` and add a topology map](docs/switchless-ring.md).

## ✅ Qualify and measure

Run on rank 0 with profiling off and no other clients. Keep the four SSH targets so the suite can check RDMA counters, and keep raw receipts private.

```bash
rdma_hosts=$(IFS=,; echo "${hosts[*]}")
python3 tools/bench_full_suite.py --mode qualify --check-rdma-hosts "$rdma_hosts" \
  --output-json receipts/qualify.json
python3 tools/bench_c1_fixed_seed.py --out receipts/c1.json
python3 tools/bench_full_suite.py --mode full --check-rdma-hosts "$rdma_hosts" \
  --output-json receipts/full.json
```

The full suite covers C2–C64 decode, cold prefill and long-context decode. Add `--concurrencies 32,64` to limit the concurrent decode sweep to those levels.

Stop the cluster from rank 0 when finished, including after a failed benchmark:

```bash
scripts/cluster_4x_stop.sh --config cluster.conf
```

## 📚 Further reading

| Topic | Document |
| :--- | :--- |
| Operations | [docs/running.md](docs/running.md) |
| Configuration and tuning | [docs/tuning.md](docs/tuning.md) |
| Architecture | [docs/architecture.md](docs/architecture.md) |
| Quality and verification | [docs/quality.md](docs/quality.md) |
| Native Vision | [docs/vision.md](docs/vision.md) |
| Weightless GLP steering | [docs/glp.md](docs/glp.md) |
| Switchless four-Spark ring | [docs/switchless-ring.md](docs/switchless-ring.md) |
| Golden teacher and routing traces | [tools/README.md](tools/README.md) |

## 🙏 Credits and license

See [Credits](CREDITS.md) for contributors and upstream work. The code uses the [MIT License](LICENSE). Model weights are a separate download under their upstream terms.
