# Benchmarks & Calibration

We strictly separate **live hardware measurements** (executed on real Blackwell GB10 silicon) from **calibrated offline simulator projections**.

---

## Release measurements: method and details

These are the details behind the [README tables](../README.md#-performance). The numbered sections below are older kernel and simulator results.

Measured on rank 0 (`127.0.0.1:8199`) across four DGX Sparks with the [example configuration](../scripts/cluster.conf.example), no GLP vector and profiling off, on 2026-12-18. The [changelog](../CHANGELOG.md#documentation) lists the build behind each table. `speedbench`, `sparkDash` and cold long-context figures use `DS41_PREFIX_PARK=0`, so every prompt is a cold prefill.

**speedbench quick** (`speedbench run --mode quick`, 30 prompts × 3 seeds, `T=1.0`, `top_p=1.0`, thinking on):

| Category | Prompts | Geomean | tok/step |
| :--- | ---: | ---: | ---: |
| **ALL** | **30** | **94.4&nbsp;tok/s** | **2.89** |
| Agentic | 4 | 113.3&nbsp;tok/s | 3.84 |
| Structured | 4 | 103.9&nbsp;tok/s | 3.46 |
| Code | 6 | 104.3&nbsp;tok/s | 3.57 |
| Long context | 4 | 92.0&nbsp;tok/s | 2.89 |
| Multilingual | 4 | 83.0&nbsp;tok/s | 2.39 |
| Prose | 8 | 82.4&nbsp;tok/s | 2.41 |

All 90 requests gave a valid decode measurement (`0` failed, `0` buffered tool-call spikes). Median is 92.2&nbsp;tok/s, aggregate 92.6&nbsp;tok/s and median TTFT 117.0&nbsp;ms. Both sentinels were byte-identical, with -0.436% drift. Tool calls stream live: `agentic-01` runs at 136–189&nbsp;tok/s with about 500&nbsp;ms TTFT.

**sparkDash decode** uses prose, `temperature=1.0`, thinking on and `max_tokens=400`. A 10-run `×1` stability check with the same settings gave 89.3&nbsp;tok/s median (89.8&nbsp;tok/s mean, range `85.6–95.2`) and 126&nbsp;ms median TTFT.

**sparkDash prefill** uses cold, unique prompts and no GLP vector. The prompts are synthetic: real text uses the model's experts differently, so its rate can differ. The rate is tokens / (TTFT − overhead): `sparkDash` subtracts the time to first token of a 16-token prompt (100.9&nbsp;ms in this run). The TTFT column is the full measured time. With a GLP vector, prefill usually takes another path and the rates differ. The README rounds these rates to whole tok/s.

| Context | Prefill | TTFT | Tokens |
| :--- | ---: | ---: | ---: |
| 4K | 9,913.3&nbsp;tok/s | 516&nbsp;ms | 4,117 |
| 8K | 13,910.2&nbsp;tok/s | 691&nbsp;ms | 8,212 |
| 16K | 14,912.5&nbsp;tok/s | 1.20&nbsp;s | 16,406 |
| 32K | 15,370.2&nbsp;tok/s | 2.23&nbsp;s | 32,787 |
| 64K | 15,732.8&nbsp;tok/s | 4.27&nbsp;s | 65,552 |
| 128K | 15,724.9&nbsp;tok/s | 8.44&nbsp;s | 131,092 |
| 256K | 15,473.3&nbsp;tok/s | 17.04&nbsp;s | 262,163 |

---

## 1. Live Blackwell GB10 Measurements (`spark-01`, 2026-12-14)

- **Host:** `spark-01` (NVIDIA GB10 `sm_121a`, driver `595.91.07`, CUDA `13.0.88`, 121 GiB LPDDR5X, idle system)
- **Historical microbenchmarks:** archived standalone GB10 kernel harnesses

### MXFP4 MoE Decode & Hybrid 1b/2b Scale LUT (`H=5120, I/rank=576`, 24 experts, 100 iters)

| Kernel / Variant | Time (ms) | Effective DRAM BW | Parity vs Raw / Narrow | Register Spills |
|---|---:|---:|---|---:|
| Prototype scalar-LUT byte loads | `1.191 ms` | `63.1 GB/s` | `0 ULP` | — |
| Native `<cuda_fp4.h>` + `uint4` (Raw UE8M0) | `0.324 ms` | `231.8 GB/s` | `0 ULP` | `0 B` (`52 regs`) |
| **Native `<cuda_fp4.h>` + `uint4` (Hybrid 1b/2b UE8M0)** | **`0.298 ms`** | **`240.2 GB/s` (`+8.20%`)** | **`0 ULP` bit-exact** | **`0 B` (`52 regs`)** |

- `Wide (M=6) == Narrow (M=1)` across 6 experts: **`0` mismatched bits (`0 ULP`)**.
- Single-pass `mHC Sinkhorn-20` (`M=6`, 100 iters): **`0.0496 ms/layer`** (`1.98 ms` × 40 layers), `max_diff = 0.00e+00` vs CPU reference.

### GB10 24 MB L2 Bubble-Prefetch Retention (`16 MB` expert set, `133 µs` compute bubble, 40 trials)

| Read Path | Time (ms) | Effective BW | Speedup vs Cold DRAM |
|---|---:|---:|---:|
| Cold DRAM read (after 96 MB L2 thrash) | `0.0710 ms` | `236.3 GB/s` | `1.00×` |
| **L2-prefetched read (after `133 µs` compute bubble)** | **`0.0122 ms`** | **`1,374.6 GB/s`** | **`5.82×` (PASS ≥ 3.0×)** |

### Wide `M=64` Grouped MoE Progression (`95` active experts, `384` Zipf pairs, `W1+W3 = 282.6 MB`)

| Variant | `W1+W3` Time | Eff. DRAM BW | Est. 1-Layer (`W1+W3+W2`) | Status |
|---|---:|---:|---:|---|
| Scalar `ds41_moe_union_up_swiglu_kernel<16>` (193 regs) | `3.176 ms` | `89.0 GB/s` | `4.76 ms` (`190.6 ms` × 40L) | Baseline diagnostic |
| Naive BF16 WMMA prototype (160 barriers) | `4.524 ms` | `65.8 GB/s` | `6.79 ms` (`271.4 ms` × 40L) | Superseded |
| Coalesced `K=128` BF16 WMMA | `2.754 ms` | `108.1 GB/s` | `4.13 ms` (`165.3 ms` × 40L) | Superseded |
| Vectorized FP16-TC (`__nv_cvt_fp4x2_to_halfraw2` + `__hmul2`) | `2.526 ms` | `117.9 GB/s` | `3.79 ms` (`151.5 ms` × 40L) | Superseded |
| 3-Bucket Hybrid (`union<1>` + `union<4>` + FP16-TC) | `1.838 ms` | `153.7 GB/s` | `2.76 ms` (`110.3 ms` × 40L) | Superseded |
| 2-Bucket Hybrid (`smB` reuse + software pipeline) | `1.517 ms` | `186.3 GB/s` | `2.28 ms` (`91.0 ms` × 40L) | Superseded |
| **2-Bucket Hybrid (`sm_x` cached `m=1` @ `236.1 GB/s` + pipelined FP16-TC @ `180.8 GB/s`)** | **`1.323 ms`** | **`213.6 GB/s`** | **`1.984 ms` (`79.4 ms` × 40L)** | **PASS (`≤ 2.0 ms/L`)** |

### Real `DeepSeek-V4.1-Flash-1214` Rank-256 Int8 SVD Drafter LM Head (`pack/build_svd_head.cu`)

Built directly from real `1214` `model-00002-of-00048.safetensors` (`embed.weight [129280, 5120]` BF16, `1,323.8 MB`) via cuBLAS + cuSOLVER randomized SVD (`q=2` power iters) in **`802.3 ms`** on `spark-01`:

- **Accuracy (64 queries, full `V = 129,280`):** Top-1 argmax agreement after top-512 rescore = **`64/64 (100.00%)`**; Exact Top-5 recall inside top-512 shortlist = **`99.06%`**.
- **Cold-L2 Latency (after 96 MB L2 thrash, TP4 `V/rank = 32,320`, `12.2 MB` Int8 SVD + Top-128 BF16 rescore):**
  - `M=1` (Causal EAGLE-3 step): **`0.063 ms`** vs `1.383 ms` full BF16 (**`22.0×` speedup, saves `1.320 ms/step`!**)
  - `M=5` (DSpark 5-token block): **`0.083 ms`** vs `~1.45 ms` tiled full BF16 (**`17.5×` speedup!**)

### Live GB10 Higham-Certified CSA2 Pruning (`N = 65,536`, Top-512)

- **Exactness:** **`0/512`** exact top-k differences vs brute-force FP32; unfinalized open sub-page never pruned.
- **Pruning & Speed:** Pruned **`1,011 / 1,023`** finalized sub-pages (**`98.8%`**); GPU time dropped **`0.0905 ms → 0.0123 ms` (`7.36×` speedup!)**.

### Pass 33D decode indexer verification

For full scans with up to eight decode rows, `DS41_LONGCTX_SHARED_IDX=1` (default)
shares packed pages across matching physical page IDs. Set it to `0` for a
one-query baseline. Earlier same-slot launches already shared reads. The
incremental opportunity is in forks with a common physical prefix.

`DS41_LONGCTX_CERT_PRUNE=1` (default `1`) seeds each row with 2,048 exact
scores per rank. Each remaining full page costs 256 scale bytes to screen.
Skipping the 4,096 value bytes requires a strict certificate for every row
using that page. Partial pages and nonpositive thresholds fall back to scoring.
No extra per-page storage is allocated.

- `make -j8 test-host` includes the packed host model. Its byte counts describe
  logical page traffic. L2 hits, partial loads and other traffic affect measured DRAM bytes.
- `make test-p33d-gpu` on GB10 checks graph replays against independent MXFP4
  scores and a CPU sort, exercises all four rank offsets locally, and times
  six-row graph replays at 16K and 64K compressed keys. The test covers both
  the production top-512 and a top-2,048 specialization. Production uses
  2,048 for candidate-block capacity.
- For end-to-end comparisons, keep `DS41_BATCH_INVARIANT_EXACT=1`, prompts, output lengths and
  sampling seeds fixed across ranks. Compare decode-only tokens/s separately
  from prefill and check the emitted tokens and speculative acceptance counts.

### Live 200G ConnectX-7 RoCE Direct-4 (`spark-01 ↔ spark-02`, `rocep1s0f0`, GID 3, MTU 1024)

Measured with `tests/bench_rdma_direct4.cpp` (`RDMA_WRITE_WITH_IMM`, full-duplex simultaneous exchange, 500 iters, single rail):

| TP4 AllReduce Payload | Latency / Hop | Unidirectional BW | × 80 Calls / Step (1-Rail) |
|---|---:|---:|---:|
| `M=1` (`10 KiB`) | **`6.83 µs`** | `12.0 Gbps` | **`0.55 ms/step`** |
| `M=6` (`60 KiB`) | **`11.17 µs`** | `44.0 Gbps` | **`0.89 ms/step`** |
| `M=16` (`160 KiB`) | **`18.25 µs`** | `71.8 Gbps` | **`1.46 ms/step`** |
| `M=64` (`640 KiB`) | **`55.62 µs`** | `94.3 Gbps` | **`4.45 ms/step`** *(~2.5 ms dual-rail)* |

### Real `1214` Layer-2 End-to-End MoE Parity & Speed (`tests/test_real_layer_1214.cu`, `model-00005-of-00048.safetensors`)

Loaded REAL `DeepSeek-V4.1-Flash-1214` Layer-2 weights (`ffn_norm.weight`, `gate.weight/bias`, and top-6 routed MXFP4 experts `[35, 151, 173, 181, 191, 234]` TP4 rank-0 slice) on `spark-01`:

- **RMSNorm + Canonical Top-6 Router (GPU vs CPU):** `norm_err = 0.00e+00`, `rw_err = 0.00e+00`, exact 6/6 expert IDs.
- **Full Routed MoE (`W1+W3+SwiGLU + W2 + Canonical Combine`):** `max_abs = 1.30e-08`, `rel_err = 3.79e-07`, hybrid scales `1b = 36,607`, `2b = 1,025`, `raw = 0`.
- **Live GB10 `M=1` 6-Expert Latency:** **`0.1168 ms`** (`230 GB/s`, **`4.67 ms` × 40 layers**).

### Real `1214` `O_DIRECT` VMM Loader & Production `libds41_fast.so` Verification (`tests/test_so_gpu_e2e.cpp`)

- **`PackVmmLoader` (`64 KiB O_DIRECT`):** `148.05 MB` real `1214` shard `01` streamed at **`2.15 GB/s`** (**`4.3×`** faster than Linux `mmap` page-fault trap).
- **Live GB10 `dlopen("./build/libds41_fast.so")`:** passed `health_generate`, concurrent submit/cancel, and live `sm_121a` CUDA step execution (`engine='ds41-fast-sm121a-v0.1'`, `caps=0xff`).
- **Dual-Rail RoCE Empirical Finding (`bench_rdma_dualrail.cpp`, `spark-01 ↔ spark-02`):** Single-buffer striping across both rails on a shared ConnectX-7 NIC adds ~12 µs CQ/doorbell overhead (`67.65 µs` vs `55.62 µs` at 640 KiB); therefore TP4 uses **1-rail per peer** (peer-sharded across the two rails) rather than sub-splitting a single buffer.

### Real `1214` Shard `01` & `05` `64 KiB O_DIRECT` Pack & C++ SHA-256 Verification

- `model-00001-of-00048.safetensors` (`148.11 MB` packed in `0.18 s`): `7/7` tensors verified bit-exact SHA-256.
- `model-00005-of-00048.safetensors` (`7.0 GB` MoE layer + 8 co-sharded `vision.blocks.*` tensors): 60 real expert scale tensors (`194,560` rows) encoded as `1b=178,696 (91.85%)`, `2b=15,863 (8.15%)`, `raw=1 (0.0005%)` → **`22.12 MB → 3.42 MB` (`15.44%`, `6.48×` smaller)**, with **`64/64` tensors verified bit-exact SHA-256** by C++ `pack_reader.cpp`.

### Round-2 Blackwell GB10 (`sm_121a`) Hardware Physics Gates & Native `MXFP8 × MXFP4` MMA (`spark-01`, 2026-12-14)

#### Gate 1 — True GB10 `sm_121a` Register-Resident Peak TFLOPS

| Tensor Core Instruction (`sm_121a`, 48 SMs) | Measured Peak (1× GB10) | 4× GB10 Aggregate | FLOP/clk/SM @ 2.2 GHz |
|---|---:|---:|---:|
| `mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32` | **`107.06 TFLOPS`** | **`428.2 TFLOPS`** | `1014` (full `1024` ratio!) |
| **`mma.sync...kind::mxf8f6f4.m16n8k32.f32.e4m3.e2m1.ue8m0`** | **`214.00 TFLOPS`** | **`856.0 TFLOPS`** | **`2027`** (native `1214` MoE!) |
| **`mma.sync...kind::mxf8f6f4.m16n8k32.f32.e4m3.e4m3.ue8m0`** | **`213.68 TFLOPS`** | **`854.7 TFLOPS`** | **`2023`** (native `1214` Dense!) |

#### Gate 2 & Gate 3 — Tegra/GB10 `cudaHostRegister` L2 Gate & `L2::evict_first/last` Hardware Retention

- **Gate 2 (`cudaHostRegister` vs `cudaMalloc`):** `cudaMalloc` 128 MB cold DRAM = `248.0 GB/s`, `cudaMalloc` 12 MB L2-hot = **`1,524.4 GB/s`**, whereas `cudaHostRegister` 12 MB = **`438.6 GB/s`** (**`3.5×` slower — partially uncached on Tegra/GB10!**). Hard rule enforced: keep ALL model weights and KV caches in `cudaMalloc`; reserve `cudaHostRegister` strictly for `O_DIRECT` Engram / RDMA staging.
- **Gate 3 (`L2::evict_first` + `L2::evict_last`):** Re-reading `12.8 MB` (exact size of Shared Expert `8.85 MB` + Router Gate `3.93 MB`) after streaming `64 MB` of routed MoE weights: default caching = `0.0397 ms` (`330.5 GB/s`) vs **`createpolicy.fractional.L2::evict_first/last` = `0.0135 ms` (`969.5 GB/s`, `2.93×` faster!)**.
- **Gate 4 (80× Segmented CUDA Graphs):** 320-kernel 40-layer eager launch = `0.536 ms` vs 80× segmented graphs = `0.491 ms` (plus eliminates all 40 router→MoE CPU sync bubbles without GPU-polling reset risk).

#### Native `sm_121a` `MXFP8 × MXFP4` Grouped MoE

Verified **`max_abs = 4.77e-7, max_rel = 2.18e-7`** against official `1214` `act_quant(32, ue8m0) + fp4_gemm` CPU reference (`kernels/ds41_mxfp4_blackwell_mma.cu`):

| Workload (LIVE Cold L2, FULL `W1+W3+SwiGLU + act_quant + REAL Grouped W2`) | `W1+W3+SwiGLU` | `REAL W2 (+Gather)` | **TOTAL 1-Layer MoE** | vs Baseline |
|---|---:|---:|---:|---|
| **Wide `M=64` C16 3-Bucket Blackwell Hybrid (`95` exp, `384` pairs)** | `1.419 ms` (`199.2 GB/s`) | `0.921 ms` (`154.7 GB/s`) | **`2.340 ms/L` (`93.6 ms` × 40L)** | — |
| **Cold Prefill `M=2048` (`384 × 32`, `M_SUB=2`, Lock-Free Gather)** | **`5.703 ms` (`200.3 GB/s`)** | `4.588 + 0.718 ms` | **`11.150 ms/L` (`154.1 GB/s`)** | **`1.88×` vs `20.94 ms` cuBLAS BF16** |
| **Cold Prefill `M=4096` (`384 × 64`, `M_SUB=4`, Lock-Free Gather)** | `7.503 ms` (`152.2 GB/s`) | `5.464 + 1.408 ms` | **`14.664 ms/L` (`29.7 TFLOPS`)** | **`1.43×` vs `20.94 ms` cuBLAS BF16** |

#### Full-Layer, CUDA-Graphed DSpark+SVD, & Live NVMe Engram Receipts (`spark-01`)

- **Real `1214` Layer-2 Shared Expert FP8 (`tests/test_full_layer_1214.cu`, `shard 05`):** `max_abs = 3.73e-8`, `rel_err = 4.07e-7`, **`0.0314 ms`** (`1.26 ms` × 40L, **`282.0 GB/s`**).
- **Real `1214` `attn_sink` + Split-K=8 Shared-Latent FP4-KV FlashDecoding (`M=6, 16H, D=512`):** `attn_err = 3.17e-8`, **`0.3489 ms → 0.0522 ms` (`13.95 ms → 2.09 ms` × 40L, `6.68×` speedup!)**.
- **CUDA-Graphed 3-Layer DSpark (`mtp.0/1/2`, `block=5`, cold L2):** Full BF16 head = `2.202 ms` vs **Rank-256 Int8 SVD head = `0.842 ms` (`2.61×` faster, saves `1.360 ms/step`)**.
- **Live `spark-01` NVMe Engram `QD=12` Draft-Time Prefetch (`tests/bench_engram_nvme.cpp`, `12 × 16 KiB O_DIRECT`):** Sync `QD=1` = `3.408 ms`, parallel `QD=12` = **`0.416 ms` (`8.19×`)**, overlapped behind `0.85 ms` DSpark = **`0.011 ms` exposed stall (`99.7%` hidden!)**.
- **R5c Kill-Gate (real `1214` `embed.weight` `[129280, 5120]`):** Rank-256 SVD leaves `75.3%` residual L2 norm (`||r_v|| = 6.24` vs `||W_v|| = 8.29`) → Cauchy-Schwarz certifies only **`18.8%` peaked / `0.0%` mixed** → **SVD Target Cert KILLED!** (Rank-256 SVD stays **KEPT** for the drafter head.)
- **FP8-Coarse Certified Target LM Head (`kernels/ds41_cert_lmhead.cu` on real `1214` TP4 slice `[32320, 5120]`):** Switching from SVD to an 8-bit FP8 E4M3 coarse copy drops relative row residual from `75.3% → 2.85%` (`avg B_v = 0.194` vs `avg ||W_v|| = 6.818`) → **`0/64` mismatches (`0 ULP` exact)**, **`99.997%` pruned at median (`median = 1`, `p95 = 2`, `max = 3` survivors out of `32,320`)**, and **Cold-L2 latency drops `1.6189 ms → 0.8022 ms` (`2.02×` faster, saving `0.8167 ms/step`!)**.

---

## 2. Offline Simulator Calibration (`±5%` tolerance)

Run via `python3 -B -m sim.ds41sim calibrate` — **12/12 PASS**:

| Anchor | Measured reference | Predicted (`ds41-sim`) | Abs Error |
|---|---:|---:|---:|
| `gpu_step_m1` | `18.65 ms` | `18.64 ms` | `0.03%` |
| `gpu_step_m6` | `32.85 ms` | `34.33 ms` | `4.50%` |
| `wide_step_m16` | `61.80 ms` | `60.85 ms` | `1.54%` |
| `wide_step_m32` | `98.30 ms` | `96.16 ms` | `2.18%` |
| `wide_step_m48` | `119.60 ms` | `118.81 ms` | `0.66%` |
| `wide_step_m64` | `139.10 ms` | `138.08 ms` | `0.73%` |
| `c1_chat_tps` | `79.50 tok/s` | `76.57 tok/s` | `3.69%` |
| `c1_code_tps` | `144.40 tok/s` | `138.53 tok/s` | `4.06%` |
| `c1_speedbench` | `99.20 tok/s` | `95.59 tok/s` | `3.64%` |
| `c8_distinct_tps` | `262.30 tok/s` | `267.04 tok/s` | `1.81%` |
| `c16_distinct_tps` | `318.00 tok/s` | `319.50 tok/s` | `0.47%` |
| `c16_copies_tps` | `351.60 tok/s` | `352.50 tok/s` | `0.25%` |

## 3. Feature Kill-Gate Verdicts (`python3 -B -m sim.ds41sim study`)

| Feature | Verdict | Delta | Notes |
|---|---|---:|---|
| `chained_dspark_skeleton_sam_superblock` | **KEEP** | `+34.75%` | Breaks `block=5` ceiling on 1214 code/parallel-tools |
| `certified_csa2_subpage_pruning_512k` | **KEEP** | `+16.57%` | Higham-certified `0/512` diffs at 512K context |
| `confidence_row_auction_c16` | **KEEP** | `+16.18%` | Fixed `B=64` budget across 16 streams |
| `interleaved_short_prefill_c16` | **KEEP** | `-79.90%` | C16 short-prompt p50 TTFT (`3092 → 622 ms`) |
| `sam_prose_2nd_branch_zero_dspark_cost` | **KEEP** | `+4.58%` | Gated 1-token SAM fork at `0 ms` DSpark cost |
| `engram_draft_time_prefetch` | **KEEP** | `+3.35%` | Hides `1.25 ms` Layer-1 NVMe stall |
| `prefill_shared_replica_ram_vote` | **KEEP** | `23.37 GiB` free | Hard worst-rank floor `≥ 8.0 GiB` |
| `spectree_2branch_prose_bidirectional` | **KILL** | `-5.00%` | Full 2nd bidirectional DSpark forward costs more than it gains |
| `z2b_mxfp8_dense_gb10_2200mhz` | **KILL** | `-1.64%` | Unpack penalty exceeds DRAM savings at 2200 MHz |
