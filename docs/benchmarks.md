# Benchmarks & Calibration

This page keeps **measurements on real hardware** (Blackwell GB10) apart from **projections of an offline simulator**.

---

## Where the numbers are

| Topology | Results |
| :--- | :--- |
| TP=4 Switched, v0.15.0 | [SparkModelBench and `sparkDash`](tp4.md#results). Everything below that names no other topology was measured on this one too |
| TP=4 Switchless Ring, v0.18.0 | [SparkModelBench, `sparkDash`, `speedbench`, `RealMark` and Vision](switchless-ring.md#benchmarks) |
| TP=3 Switchless Ring, v0.16.0 | [SparkModelBench, `sparkDash`, `speedbench` and `RealMark`](tp3.md#benchmarks) |
| TP=2, v0.19.0 | [`speedbench`, `sparkDash` and the quality part of SparkModelBench](tp2.md#results) |
| TP=1, v0.19.0 | [`speedbench`, `sparkDash` and the quality part of SparkModelBench](tp1.md#results) |

TP=2 and TP=1: the full SparkModelBench with the SparkIndex follows after the release.

The tables on this page were not measured again for v0.15.0, so each one names its release. They use the [example configuration](../scripts/cluster.conf.example) with no GLP vector, and prefix caching is off (`DS41_PREFIX_PARK=0`) except in the prefix caching table.

To run them yourself, see [Qualify and measure](running.md#qualify-and-measure).

## speedbench (v0.14.0)

Single stream, [`speedbench`](https://github.com/knapcio/speedbench) quick mode: 30 prompts × 3 seeds, `T=1.0`, thinking on. A shorter run on v0.15.0 (30 runs) gave 101.0&nbsp;tok/s geomean and 115.7&nbsp;ms median TTFT.

| Category | Decode |
| :--- | ---: |
| **All (geomean)** | **103.1&nbsp;tok/s** |
| Agentic | 122.4&nbsp;tok/s |
| Structured | 118.1&nbsp;tok/s |
| Code | 113.1&nbsp;tok/s |
| Long context | 101.8&nbsp;tok/s |
| Prose | 89.7&nbsp;tok/s |
| Multilingual | 88.5&nbsp;tok/s |

Median decode 103.4&nbsp;tok/s, median time to first token **113.7&nbsp;ms**. 90 of 90 runs valid, 2 of 2 sentinels identical.

`python3 scripts/ttft_probe.py --base-url http://127.0.0.1:8199` measures the time to first token of short cold prompts (15 runs per length) and of fully cached ones (30 replays per length) and prints median, p90 and maximum, which shows jitter that three runs miss.

Long prompts (`speedbench longctx`, v0.8.0), geometric mean of 3 documents per size:

| Context | Decode | TTFT | Tokens |
| :--- | ---: | ---: | ---: |
| 16K | 85.4&nbsp;tok/s | 1.50&nbsp;s | 18,670 |
| 64K | 92.9&nbsp;tok/s | 5.15&nbsp;s | 74,654 |

## Many streams

`sparkDash` with 1 and 4 streams (v0.13.0); 8 to 64 streams are [measured on v0.15.0](tp4.md#sparkdash):

| Streams | Total | Per stream | TTFT |
| ---: | ---: | ---: | ---: |
| 1 | 84.0&nbsp;tok/s | 86.7&nbsp;tok/s | 157&nbsp;ms |
| 4 | 157.2&nbsp;tok/s | 43.3&nbsp;tok/s | 244&nbsp;ms |

Short prompts, 256 output tokens each, `T=0` (v0.12.0). The last column compares each answer with the same request running alone, byte by byte. With 8 streams, 8 of 8 matched, so 54 of 54 in total.

| Streams | Code total | Prose total | Same as alone |
| ---: | ---: | ---: | :---: |
| 16 | 616.9&nbsp;tok/s | 381.3&nbsp;tok/s | 6/6 |
| 32 | 849.1&nbsp;tok/s | 521.3&nbsp;tok/s | 10/10 |
| 48 | 970.6&nbsp;tok/s | 630.8&nbsp;tok/s | 14/14 |
| 64 | **1,063.3&nbsp;tok/s** | **730.0&nbsp;tok/s** | 16/16 |

## Prefix caching

Time to first token, against a cold prefill of the same prompt. The document rows are one run, the others the median of 3.

| Prompt | Cold | Cached | Release |
| :--- | ---: | ---: | :--- |
| 18K, same prompt again | 1,442&nbsp;ms | 10.2&nbsp;ms | v0.7.9 |
| 57.5K, same prompt again | 3,824&nbsp;ms | 18.7&nbsp;ms | v0.8.0 |
| 20K + 282 new tokens | 1,631&nbsp;ms | 997&nbsp;ms | v0.7.9 |
| 64K + 286 new tokens | 4,229&nbsp;ms | 628&nbsp;ms | v0.8.0 |
| 64K + 6,021 new tokens | 4,733&nbsp;ms | 651&nbsp;ms | v0.7.9 |
| 17K document, new question | 1.40&nbsp;s | 0.77&nbsp;s | v0.7.9 |
| 40K document, new question | 2.78&nbsp;s | 0.58&nbsp;s | v0.8.0 |
| 128K document, last 200 tokens edited | 8.79&nbsp;s | 0.64&nbsp;s | v0.8.0 |
| 128K document, edit at 64.5K | 5.77&nbsp;s | 2.13&nbsp;s | v0.8.0 |

How it works, and when a prefix is reused: [prefix caching](running.md#multi-turn-prefix-caching). Quality results (RealMark, `qeval`, needles) are in [Quality](quality.md).

## How `sparkDash` measures

- **Decode** uses prose, `temperature=1.0`, thinking on and `max_tokens=400`.
- **Prefill** uses cold, unique, synthetic prompts. The rate is tokens / (TTFT − overhead), where the overhead is the median time to first token of three very short prompts: about 0.1&nbsp;s on three and four Sparks, but {{tp2.sparkdash.overhead_s}}&nbsp;s on two and {{tp1.sparkdash.overhead_s}}&nbsp;s on one, which read experts from the SSD even for a short prompt. So on one and two Sparks this net rate is clearly higher than tokens / TTFT; the pages for [one](tp1.md) and [two](tp2.md) Sparks give both. The TTFT column is the full measured time.

---

## Historical Microbenchmarks & Simulator Calibration

Archived single-node Blackwell GB10 (`sm_121a`, driver `595.91.07`, CUDA `13.0.88`, 121 GiB LPDDR5X) kernel measurements and offline simulator calibration used to gate architectural choices during engine bringup.

### GB10 Compute & Memory Hierarchy Microbenchmarks

| Tensor Core Instruction (`sm_121a`, 48 SMs) | Measured Peak (1× GB10) | 4× GB10 Aggregate | FLOP/clk/SM @ 2.2 GHz |
| :--- | ---: | ---: | ---: |
| `mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32` | `107.06 TFLOPS` | `428.2 TFLOPS` | `1014` |
| `mma.sync...kind::mxf8f6f4.m16n8k32.f32.e4m3.e2m1.ue8m0` | `214.00 TFLOPS` | `856.0 TFLOPS` | `2027` |
| `mma.sync...kind::mxf8f6f4.m16n8k32.f32.e4m3.e4m3.ue8m0` | `213.68 TFLOPS` | `854.7 TFLOPS` | `2023` |

- **`cudaMalloc` vs `cudaHostRegister` L2 retention:** `cudaMalloc` reached `248.0 GB/s` cold DRAM and `1,524.4 GB/s` L2-hot (`12 MB`), whereas `cudaHostRegister` reached `438.6 GB/s` (`3.5×` slower on GB10). Model weights and KV caches therefore stay strictly in `cudaMalloc`; `cudaHostRegister` is limited to `O_DIRECT` Engram and RDMA staging.
- **L2 eviction hints (`L2::evict_first` / `L2::evict_last`):** Re-reading `12.8 MB` (Shared Expert + Router Gate) after streaming `64 MB` of routed MoE weights improved from `0.0397 ms` (`330.5 GB/s`) to `0.0135 ms` (`969.5 GB/s`, `2.93×`).
- **L2 bubble-prefetch retention (`16 MB` set, `133 µs` compute bubble):** Cold DRAM read `0.0710 ms` (`236.3 GB/s`) vs L2-prefetched `0.0122 ms` (`1,374.6 GB/s`, `5.82×`).
- **Segmented CUDA Graphs:** 80-segment 40-layer graph replay measured `0.491 ms` vs `0.536 ms` eager launch while removing host-side router-to-MoE sync bubbles without GPU-polling RDMA hazards.

### MoE, Attention, LM Head & Engram Kernel Microbenchmarks

- **C1 MXFP4 MoE decode (`H=5120, I/rank=576`, 24 experts):** Native `<cuda_fp4.h>` + `uint4` with hybrid 1b/2b UE8M0 scales measured `0.298 ms` (`240.2 GB/s`, `+8.20%` vs `0.324 ms` / `231.8 GB/s` raw scales; `0 ULP`, `0 B` spills, 52 regs). Single-pass `mHC Sinkhorn-20` (`M=6`) measured `0.0496 ms/layer` (`max_diff = 0.00e+00`).
- **Layer-2 real-checkpoint MoE parity (`model-00005`):** RMSNorm + Top-6 router `0.00e+00` error; routed MoE `rel_err = 3.79e-07`, `0.1168 ms` at `M=1` (`230 GB/s`, `4.67 ms` × 40L); FP8 shared expert `0.0314 ms` (`282.0 GB/s`, `rel_err = 4.07e-7`).
- **Native `sm_121a` `MXFP8 × MXFP4` grouped MoE (`kernels/ds41_mxfp4_blackwell_mma.cu`, `max_rel = 2.18e-7` vs CPU ref):**

| Workload (Cold L2, Full `W1+W3+SwiGLU + act_quant + Grouped W2`) | `W1+W3+SwiGLU` | `W2 (+Gather)` | Total 1-Layer MoE | Reference |
| :--- | ---: | ---: | ---: | :--- |
| Wide `M=64` 3-bucket hybrid (`95` exp, `384` pairs) | `1.419 ms` (`199.2 GB/s`) | `0.921 ms` (`154.7 GB/s`) | `2.340 ms/L` (`93.6 ms` × 40L) | — |
| Cold prefill `M=2048` (`384 × 32`, lock-free gather) | `5.703 ms` (`200.3 GB/s`) | `4.588 + 0.718 ms` | `11.150 ms/L` (`154.1 GB/s`) | `1.88×` vs `20.94 ms` cuBLAS BF16 |
| Cold prefill `M=4096` (`384 × 64`, lock-free gather) | `7.503 ms` (`152.2 GB/s`) | `5.464 + 1.408 ms` | `14.664 ms/L` (`29.7 TFLOPS`) | `1.43×` vs `20.94 ms` cuBLAS BF16 |

- **Drafter and target LM heads (real `1214` weights):**
  - Rank-256 Int8 SVD drafter head (`DS41_DSPARK_SVD_HEAD=1`, off by default; `pack/build_svd_head.cu`, built in `802.3 ms`). For 64 artificial inputs, each a mix of two rows of the head with some noise, the top 512 of this head always had the best token (`64/64`) and `99.06%` of the best five. That does not hold for real text: of 4,890 drafts that the model accepted in recorded answers to 16 requests, only 30% were in the top 512 (calculated without quantization and before the Markov table; 88% are in the top 128 of the exact head). The draft model does not use this head by default. Its scan and rescore, without the step that picks the 512 tokens, took `0.063 ms` cold-L2 at `M=1` (`22.0×` vs `1.383 ms` BF16) and `0.083 ms` at `M=5` (`17.5×`). The full CUDA-graphed 3-layer DSpark (`block=5`) took `0.842 ms` with it instead of `2.202 ms` (`2.61×`).
  - Rank-256 SVD failed target-head certification (`75.3%` residual L2 norm, `18.8%` peaked / `0%` mixed certified) and was rejected for the target head.
  - FP8-coarse certified target head (`kernels/ds41_cert_lmhead.cu`): `2.85%` row residual, `0/64` mismatches (`0 ULP`), `99.997%` pruned (median `1`, max `3` survivors of `32,320`), reducing cold-L2 latency from `1.6189 ms` to `0.8022 ms` (`2.02×`).
- **Attention & pruning:** Split-K=8 shared-latent FP4-KV FlashDecoding (`M=6, 16H, D=512`, `attn_err = 3.17e-8`) reduced latency from `0.3489 ms` to `0.0522 ms/layer` (`6.68×`). Higham-certified CSA2 pruning (`N = 65,536`, Top-512) pruned `1,011 / 1,023` finalized sub-pages (`98.8%`) with `0/512` exact diffs (`0.0905 ms -> 0.0123 ms`, `7.36×`).
- **NVMe Engram & VMM loader:** `QD=12` `O_DIRECT` Engram reads (`12 × 16 KiB`) dropped from `3.408 ms` (`QD=1`) to `0.416 ms` (`8.19×`), leaving `0.011 ms` exposed stall behind `0.85 ms` DSpark. `PackVmmLoader` (`64 KiB O_DIRECT`) streamed `148.05 MB` at `2.15 GB/s` (`4.3×` over `mmap`), and real Layer-2 expert scales (`194,560` rows) compressed `6.48×` (`22.12 MB -> 3.42 MB`, `91.85%` 1-bit, `8.15%` 2-bit, `0.0005%` raw, `64/64` SHA-256 verified).

### Long-Context Decode Indexer Verification

For full scans with up to eight decode rows, `DS41_LONGCTX_SHARED_IDX=1` (default) shares packed pages across matching physical page IDs; setting it to `0` provides a single-query baseline.

`DS41_LONGCTX_CERT_PRUNE=1` (default `1`) seeds each row with 2,048 exact scores per rank and screens remaining full pages via their 256 scale bytes. Skipping the 4,096 value bytes requires a strict certificate for every row using that page; partial pages and nonpositive thresholds fall back to exact scoring with no extra per-page storage.

- `make -j8 test-host` exercises the packed host model and reports logical page traffic.
- `make test-p33d-gpu` on GB10 verifies graph replays against independent MXFP4 scores and a CPU sort across all four rank offsets, timing six-row replays at 16K and 64K compressed keys for both top-512 and production top-2,048 candidate-block capacity.
- For end-to-end A/B comparisons, keep `DS41_BATCH_INVARIANT_EXACT=1`, prompts, output lengths, and sampling seeds fixed across ranks, and compare decode throughput separately from prefill alongside emitted tokens and speculative acceptance counts.

### 200G ConnectX-7 RoCE Direct-4 Microbenchmarks

Measured between two Sparks (`rocep1s0f0`, GID 3, MTU 1024, `tests/bench_rdma_direct4.cpp`, `RDMA_WRITE_WITH_IMM`, full-duplex, 500 iterations, single rail):

| TP4 AllReduce Payload | Latency / Hop | Unidirectional BW | × 80 Calls / Step (1-Rail) |
| :--- | ---: | ---: | ---: |
| `M=1` (`10 KiB`) | `6.83 µs` | `12.0 Gbps` | `0.55 ms/step` |
| `M=6` (`60 KiB`) | `11.17 µs` | `44.0 Gbps` | `0.89 ms/step` |
| `M=16` (`160 KiB`) | `18.25 µs` | `71.8 Gbps` | `1.46 ms/step` |
| `M=64` (`640 KiB`) | `55.62 µs` | `94.3 Gbps` | `4.45 ms/step` (~2.5 ms dual-rail) |

Single-buffer striping across both rails on a shared ConnectX-7 NIC added ~12 µs CQ/doorbell overhead (`67.65 µs` vs `55.62 µs` at `640 KiB`), so TP4 uses one rail per peer (peer-sharded across the two rails) rather than sub-splitting a single buffer.

### Offline Simulator Calibration (`±5%` Tolerance)

Run via `python3 -B -m sim.ds41sim calibrate` (12/12 pass):

| Anchor | Measured Reference | Predicted (`ds41-sim`) | Abs Error |
| :--- | ---: | ---: | ---: |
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

### Simulator Feature Kill-Gate Summary (`python3 -B -m sim.ds41sim study`)

| Feature | Verdict | Delta | Notes |
| :--- | :--- | ---: | :--- |
| `chained_dspark_skeleton_sam_superblock` | **KEEP** | `+34.75%` | Breaks `block=5` ceiling on 1214 code and parallel tools |
| `certified_csa2_subpage_pruning_512k` | **KEEP** | `+16.57%` | Higham-certified `0/512` diffs at 512K context |
| `confidence_row_auction_c16` | **KEEP** | `+16.18%` | Fixed `B=64` budget across 16 streams |
| `interleaved_short_prefill_c16` | **KEEP** | `-79.90%` | C16 short-prompt p50 TTFT (`3092 -> 622 ms`) |
| `sam_prose_2nd_branch_zero_dspark_cost` | **KEEP** | `+4.58%` | Gated 1-token SAM fork at `0 ms` DSpark cost |
| `engram_draft_time_prefetch` | **KEEP** | `+3.35%` | Hides `1.25 ms` Layer-1 NVMe stall |
| `prefill_shared_replica_ram_vote` | **KEEP** | `23.37 GiB` free | Worst-rank floor `>= 8.0 GiB` |
| `spectree_2branch_prose_bidirectional` | **KILL** | `-5.00%` | Second bidirectional DSpark forward costs more than it gains |
| `z2b_mxfp8_dense_gb10_2200mhz` | **KILL** | `-1.64%` | Unpack penalty exceeds DRAM savings at 2200 MHz |
