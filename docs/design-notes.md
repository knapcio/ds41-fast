# ds41-fast Design Notes

Hardware constraints, empirical weight entropy measurements on `DeepSeek-V4.1-Flash-1214`, active lossless optimization mechanisms, and empirically rejected designs. All active mechanisms in the engine are lossless with respect to the exact target distribution (via exact arithmetic or lossless rejection sampling) with `DS41_BATCH_INVARIANT_EXACT=1` determinism.

---

## 1. GB10 Roofline & Bandwidth Constraints

- **Sustained LPDDR5X bandwidth:** ~235 GB/s per GB10 at the 2200 MHz clock cap.
- **Per-expert decode cost:** 1 unique routed expert across 40 layers is `40 × 4.48 MB / 235 GB/s` ≈ `0.763 ms`.
- **Marginal verification cost at C1 (`M=2..8`):** adding 1 speculative verification row activates ~3.2–4.5 additional unique experts (~2.8–3.6 ms), compared to ~12.2 ms/tok average step time (`λ ≈ 0.082–0.10 tok/ms`).
- **Dinkelbach marginal-utility rule:** add speculative verification row `j` only when `P(n ≥ j | conf) > c_j · λ` (calibrated around `0.27–0.35`).

---

## 2. Empirical Entropy of `DeepSeek-V4.1-Flash-1214` Weights

Measured directly on real `DeepSeek-V4.1-Flash-1214` tensors:

| Tensor | Format | Shannon Entropy | Engineering Consequence |
|---|---|---:|---|
| `experts.0.w1.weight` (L00/19/20/39) | MXFP4 E2M1 | `3.890–3.896 / 4.000 b` (97.4%) | No lossless entropy coding (≤2.65% ceiling; variable-length decode cannot sustain 235 GB/s). |
| `experts.0.w1.scale` (L00/19/20/39) | UE8M0 | `0.828–0.992 / 8.000 b` (10.4–12.4%) | Captured by hybrid 1-bit/2-bit scale LUT (`100.00%` of audited rows have `span ≤ 3`, reducing scale storage to 16.8–17.5%). |
| `attn.wq_a.weight` (L00/19/20/39) | FP8 E4M3 | `6.476–6.485 / 8.000 b` (81.0%) | No entropy coding (≤1.10 ms gross gain outweighed by 2200 MHz unpack cost). |
| `head.weight` & `ffn.gate.weight` | BF16 | `H(hi)=2.75, H(lo)=7.97` (67.0%) | Kept exact for target head (accelerated via per-row INT8 certified screening); Rank-256 INT8 SVD screen used inside the drafter head only. |

---

## 3. Active Engine Mechanisms

- **Dinkelbach Adaptive-K & Routing-Aware Speculation Tree (`F ≤ 4`, default `1`):** Uses calibrated `mtp_2_confidence_head` and routing-aware marginal cost (`DS41_C1_ROUTING_TREE=1`, `DS41_C1_TREE_MAX_FORKS=1`, `DS41_DSPARK_INGRAPH_YCONT=1`), with `K=0` skip on high-entropy roots and SAM super-block drafting on structured/code workloads.
- **Native Blackwell `sm_121a` Block-Scaled MMA:** Uses warp-level `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` for exact `MXFP8 × MXFP4` MoE and `MXFP8 × MXFP8` dense projections, matching official `DeepSeek-V4.1-Flash-1214` `act_quant(32, ue8m0) + fp4_gemm`.
- **Per-Row INT8 Certified Target LM Head & Rank-256 SVD Drafter Head:** Exact Cauchy-Schwarz certified pruning over BF16 target vocabulary rows (`0-ULP` exact at both `T=0` and `T>0` Philox4x32 Gumbel-Max), paired with a compact Rank-256 INT8 SVD + top-K rescore screen inside the DSpark drafter.
- **Hardware L2 Eviction Hints (`L2::evict_first` / `L2::evict_last`):** Streams routed MoE weights with `evict_first` while retaining the shared expert and router gate with `evict_last` inside GB10's 24 MB L2 cache (`0-ULP` cache hint).
- **Split-K Shared-Latent FP4-KV Attention & Certified Long-Context Pruning:** Exploits `1214` shared KV-source layers (`kv_source=[2,8,14,20]`), exact `attn_sink` and FP4-KV dequantization, and exact L20 certified indexer pruning (`DS41_LONGCTX_CERT_PRUNE=1`).
- **Draft-Time `io_uring READ_FIXED` NVMe Engram Prefetch + `bg-APST` Keepalive:** Overlaps `O_DIRECT` Engram lookups with DSpark drafting behind a 2-tier deterministic RAM hot cache and background APST keepalive.
- **Strictly-Causal CED Layer-20 Suffix Pruning:** Prunes draft rows at the layer-20 boundary using only causal prefix states `H_20(x_0..x_{j-1})`, preserving exact target distribution without replay.
- **Segmented CUDA Graphs & Dual-Rail 200G RoCE Direct-4:** Captures compute segments between RoCE boundaries without GPU-side RoCE polling, using peer-sharded 1-rail-per-peer transfers and 2-hop Direct-4 collectives.

For live end-to-end 4× DGX Spark measurements, see [README.md](../README.md) and [docs/benchmarks.md](benchmarks.md).

---

## 4. Empirically Rejected Designs (Kill-Gates)

The following approaches were evaluated via GB10 hardware benchmarks, real `1214` weight measurements, or calibrated roofline modeling and explicitly excluded:

- **Rank-256 SVD Certified Target LM Head (`T=0`):** On real `1214` `embed.weight` (`[129280, 5120]`), Rank-256 leaves `75.3%` residual L2 norm (`||r_v|| = 6.24`), certifying only `18.8%` peaked / `0.0%` mixed queries. Replaced by per-row INT8 certification for the target head; Rank-256 SVD is used only in the drafter.
- **`tcgen05` / TMEM on `sm_121a`:** Datacenter `sm_100a`/`sm_103a` only; GB10 (`sm_121a`) uses warp-level `mma.sync.aligned.*`.
- **`cudaHostRegister` for Model Weights or KV Cache:** GB10 silicon measurements showed `438.6 GB/s` vs `1,524.4 GB/s` L2-hot for `cudaMalloc` (3.5× Tegra uncached penalty). All weights and KV pools use `cudaMalloc`; `cudaHostRegister` is restricted to `O_DIRECT` / RDMA staging.
- **GPU-Polling RoCE Inside CUDA Graphs:** Known hard-reset hazard on GB10; the runtime uses segmented CUDA Graphs separated by host-coordinated RoCE boundaries.
- **Single-Buffer Dual-Rail RoCE Striping:** Adds ~12 µs CQ/doorbell overhead on a shared ConnectX-7 NIC (`67.65 µs` vs `55.62 µs` at 640 KiB); TP4 uses peer-sharded 1-rail-per-peer instead.
- **Target Weight Entropy Compression:** MXFP4 entropy is 97.4%, leaving no viable decode margin at 235 GB/s.
- **EP4 / PP4 / DP2×TP2 Topologies:** EP4 binomial straggling costs 1.36× DRAM at C1 and 1.18× at C16 plus 4.6× RDMA traffic; DP2×TP2 exceeds per-rank memory at 144.8 GB/rank; PP4 is 2.27× slower at C16.
- **Unconditional Top-2 Fork Leaves, Static `M=16` Prose, Grace-CPU Neural Drafter, Non-Causal L20 Pruning at `T>0`:** Rejected by marginal-utility cost model, shared LPDDR5X bus contention, or distribution-exactness requirements.
