# Two Sparks (TP=2 Native Lossless + NVMe Offload)

**100% native lossless (`0-ULP`, `BINV=1`, `TVD=0`, unchanged weights) DeepSeek-V4.1-Flash-1214 on two NVIDIA DGX Sparks (256 GiB combined unified memory).** Each Spark holds half of the dense weights, half of the attention heads (32 per rank), half of the vocabulary (64,640 rows per rank), a non-uniform RAM-resident working set of routed experts (`DS41_TP2_AVG_CAP=252`, ~65.6% of all 384 experts per layer in GPU-accessible VMM memory), and streams cold routed experts on demand from its local NVMe (`rank<r>.experts.bin`, `DS41EXPB` role-major format) over lockstep `io_uring` alongside the 4-way NVMe Engram cache.

This page covers what is specific to two Sparks. Common build, packing, and operational steps are in [Running ds41-fast](running.md).

- Four Sparks with a switch? [TP=4](tp4.md)
- Four Sparks without a switch? [Four Sparks in a cable ring](switchless-ring.md)
- Three Sparks? [TP=3](tp3.md)

## Hardware & Cables

- **2 × NVIDIA DGX Spark** (128 GiB unified memory each, PCIe Gen4 NVMe with ≥ 260 GiB free per node for `ds41-pack-tp2`)
- **1 × 200G QSFP DAC cable** connecting port 0 of Spark 0 directly to port 0 of Spark 1 (dual-rail 200G: `rocep1s0f0:3,roceP2p1s0f0:3`)
  - Optional 400G quad-rail upgrade: add a second 200G QSFP DAC between port 1 ↔ port 1 and list all four devices (`rocep1s0f0:3,roceP2p1s0f0:3,rocep1s0f1:3,roceP2p1s0f1:3`).
- **Management network** (RJ-45 Ethernet or Wi-Fi) for SSH and out-of-band startup control.

Example direct-cable addressing using RFC 5737 documentation placeholders (replace with your own point-to-point `/24` or `/30` subnets, MTU 9000 recommended):

| Cable | Rail 0 (`rocep1s0f0`) | Rail 1 (`roceP2p1s0f0`) |
| :--- | :--- | :--- |
| Rank 0 ↔ Rank 1 (Port 0) | `198.51.100.11` ↔ `198.51.100.12` | `192.0.2.1` ↔ `192.0.2.2` |

The 2-node direct RoCE transport is built into `ds41-fast` (no switch and no `sparknet` required).

## How TP=2 Native Lossless Works

DeepSeek-V4.1-Flash-1214 has 510 GB of native weights (296 GB FP4 routed experts, 203 GB FP8 Engram tables, 11 GB dense/attention/vision/drafter). Fitting all unchanged weights into two 128 GiB Sparks without lossy requantization requires dedicated memory, I/O, and scheduling architecture:

- **Non-uniform per-layer expert residency:** 40 MoE layers × 384 experts (`1,152` intermediate columns per rank, `9.000 MiB` per routed expert per rank) are allocated across an entropy-weighted residency budget (`DS41_TP2_AVG_CAP=252`, minimum 228 resident experts on early layers and up to 384/384 on layer 0), leaving ~6.2–6.7 GiB `MemAvailable` on 128 GiB GB10 nodes (and ≥ 4.5 GiB even with all 41/41 KV slabs mapped during repeated 262K prefills) with Vision ON and 384 MiB 4-way Engram cache (`hard_clamped=0`).
- **Role-major `DS41EXPB` NVMe offload (`rank<r>.experts.bin`, `144.96 GB` per rank):** W1/W3 (`6.000 MiB`) and W2 (`3.000 MiB`) are laid out contiguously in role-major order so `io_uring` `O_DIRECT` reads stream W1/W3 and W2 at full PCIe Gen4 line rate (~5.4 GB/s per Spark, ~10.8 GB/s aggregate) with 4-priority arbitration against Engram reads and active-only 7 ms APST keepalive.
- **Lockstep deterministic cache + exact `0-ULP` math:** Both ranks execute identical lockstep LRU/residency transitions driven strictly by routed expert IDs (verified by `residency_digest`), and every split hot+cold MoE pass combines partials in exact canonical FP32 order (`__fadd_rn(r0, r1)`), matching TP=4 greedy output bit-for-bit (`BINV=1`, `0-ULP`, `TVD=0`).
- **Wide `M_TILE=32` 1-sweep prefill:** Reuses the idle prefill scratch arena (`~1.39 GiB`, zero extra RAM) to hold up to `11,760` token rows per NVMe sweep (1 sweep for 8K–10K prompts instead of 5) and computes `W1+W3` in `M_TILE=32` MMA tiles (4× fewer expert weight DRAM reads, `0-ULP` exact vs `M_TILE=8`).
- **Calibrated Dynamic-K & Knapsack speculative decoding:** Adapts DSpark draft length (`K=0..5`, floor `DS41_TP2_DK_MIN_K=4` at low concurrency) to live cold-expert miss rates so single-stream decode stays fast while C4/C8 concurrency avoids NVMe thrashing.
- **CUDA Graph decode + instant prefix continuation:** Captures TP=2 decode passes in CUDA Graphs (`DS41_TP2_CUDA_GRAPH=1`) and keeps sequence-parallel prefill + `DS41_PREFIX_MICRO_CONT=1` active for sub-20 ms warm prompt replay.

## Pack, Copy, and Launch

1. **Pack for `WORLD=2`:** Follow [From Hugging Face to the first request](running.md#from-hugging-face-to-the-first-request) with `WORLD=2`. Each rank receives `rank<r>.ds41` (`13.56 GB`), `rank<r>.experts.bin` (`144.96 GB`), `engram_L{1,14}_rank<r>.bin` (`49 GB`), `ds41_cert_int8_head_rank<r>.bin`, `ds41_dspark_svd256.bin`, `engram_hash_meta_1214.bin`, `tokenizer.json`, and manifests in `~/models/ds41-pack-tp2/`.
2. **Configure `cluster.conf`:** Copy [`scripts/cluster2.conf.example`](../scripts/cluster2.conf.example) to `cluster.conf` and replace the RFC 5737 placeholders (`DS41_HOSTS`, `DS41_PEERS`, and `DS41_VERBS`).
3. **Launch:**

```bash
scripts/cluster_start.sh --config cluster.conf
```

Healthy startup logs `READY engine='ds41-fast-sm121a-v0.6-tp2'`, `DS41_PREFIX_MICRO_CONT=1`, and `TP2 NVMe offload ACTIVE (min_layer_cap=228, dynamic_k=1, knapsack_k=1, ...)`.

## Settings & Tuning

`scripts/cluster_start.sh` automatically applies all live-verified TP=2 defaults when two hosts are configured:

| Setting | TP=2 Default | Purpose |
| :--- | :--- | :--- |
| `DS41_MAX_SLOTS` | `16` | Supports full C=8 concurrency without queueing while keeping fixed slot buffers compact |
| `DS41_KV_TOKENS` | `2097152` | Elastic VMM KV virtual address space (only ~223 MiB mapped at 262K via 288 B packed FP4 KV) |
| `DS41_MAX_MODEL_LEN` | `327680` | Per-request context limit (`>= 256K` + output reserve) |
| `DS41_ENGRAM_CACHE_MIB` | `384` | Full 4-way Engram row cache (`rc4=1`, `hard_clamped=0` on 128 GiB GB10) |
| `DS41_ENGRAM_SAFETY_FLOOR_MIB` | `3072` | Post-runtime RAM reserve floor (`~6.2–6.7 GiB` `MemAvailable` after boot with Vision ON) |
| `DS41_TP2_AVG_CAP` | `252` | Average RAM-resident experts per layer (safe through repeated 262K prefills; lower if your host runs extra desktop services) |
| `DS41_TP2_CUDA_GRAPH` | `1` | Enables CUDA Graph capture for TP=2 decode steps |
| `DS41_TP2_DEAD_ROWS_TAU` | `0` | Keeps exact unpruned router rows (`0-ULP` / `TVD=0`) |
| `DS41_TP2_DK_MIN_K` | `4` | Minimum DSpark draft length at low concurrency (Dynamic-K governor) |
| `DS41_PREFIX_MICRO_CONT` | `1` | Enables instant (`~0.01 s` TTFT) warm prefix continuation |
| `DS41_VISION` | `1` | Native 1214 Vision ON (zero-copy from `rank0.ds41`; set `0` to save 211 MiB workspace) |
| `DS41_Z2B_MXFP8` | `0` | Disables duplicate Z2B GPU copy to save RAM for resident experts |

## Benchmarks

### Capped 2,200 MHz (6-lane SparkModelBench, 2026-12-24)

Measured on two NVIDIA DGX Sparks (1 × 200G QSFP DAC, MTU 9000, CUDA 13.5.79, `2,200 MHz` GPU clock cap, Vision ON, GLP OFF, `0` IB errors, 100% native lossless unchanged weights):

| Lane | Result (`2,200 MHz` capped) |
| :--- | :--- |
| Decode, one stream | **27.2** code · **20.2** prose · **36.1** structured tok/s (`15/15` gates) |
| Concurrency, 1 / 2 / 4 / 8 requests | `19.0` / `24.3` / `34.7` / **`49.3`** tok/s (`49.6` peak) |
| Staggered C4, median | `120.46 s` (`1.58–2.20 s` max visible gap, `4/4` complete) |
| 2-hop needles, 16K to 128K | **`24/24`** (100%) in `425.63 s` |
| Prompt NLL, lower is better | **`1.29569`** short (`+0.00019` vs ref) · `0.55837` at 32K · `0` non-finite |
| Cold prefill (`8K` / `32K` / `64K` / `128K` / `262K`) | `1,196` / `1,542` / `1,626` / `1,676` / **`1,707`** tok/s (262K 2-pair mean) |
| Warm replay (`8K` / `32K` / `64K` / `128K` / `262K`) | **`0.006 s`** / **`0.007 s`** / **`0.009 s`** / **`0.012 s`** / **`0.018 s`** |

<!-- UNCAPPED_BENCHMARKS_PENDING: filled immediately after official uncapped 7/7 SparkModelBench completes -->

## Credits & Attribution

Our TP=2 NVMe-offload architecture builds on ideas and public benchmarks from across the DGX Spark open-source community — including `@christopherowen` (`spark-ds41f`), `@metaspartan` (`RAD`), `MiaAI-Lab` & contributors, `@ashhart` (`TensorFold`), NVIDIA (`Flare`), and Robert Hattala. See [CREDITS.md](../CREDITS.md) for the complete attribution ledger.
