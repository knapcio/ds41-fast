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
| `head.weight` & `ffn.gate.weight` | BF16 | `H(hi)=2.75, H(lo)=7.97` (67.0%) | Kept exact for target head (accelerated via per-row INT8 certified screening). A Rank-256 INT8 SVD screen exists for the drafter head only and is off by default. |

---

## 3. Active Engine Mechanisms

- **Dinkelbach Adaptive-K & Routing-Aware Speculation Tree (`F ≤ 4`, default `1`):** Uses calibrated `mtp_2_confidence_head` and routing-aware marginal cost (`DS41_C1_ROUTING_TREE=1`, `DS41_C1_TREE_MAX_FORKS=1`, `DS41_DSPARK_INGRAPH_YCONT=1`), with `K=0` skip on high-entropy roots and SAM super-block drafting on structured/code workloads.
- **Native Blackwell `sm_121a` Block-Scaled MMA:** Uses warp-level `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` for exact `MXFP8 × MXFP4` MoE and `MXFP8 × MXFP8` dense projections, matching official `DeepSeek-V4.1-Flash-1214` `act_quant(32, ue8m0) + fp4_gemm`.
- **Per-Row INT8 Certified Target LM Head:** Exact Cauchy-Schwarz certified pruning over BF16 target vocabulary rows (`0-ULP` exact at both `T=0` and `T>0` Philox4x32 Gumbel-Max). The Rank-256 INT8 SVD screen for the drafter (`DS41_DSPARK_SVD_HEAD=1`) is off by default. On recorded answers it misses most of the drafts that the model accepts ([benchmarks.md](benchmarks.md)).
- **Hardware L2 Eviction Hints (`L2::evict_first` / `L2::evict_last`):** Streams routed MoE weights with `evict_first` while retaining the shared expert and router gate with `evict_last` inside GB10's 24 MB L2 cache (`0-ULP` cache hint).
- **Split-K Shared-Latent FP4-KV Attention & Certified Long-Context Pruning:** Exploits `1214` shared KV-source layers (`kv_source=[2,8,14,20]`), exact `attn_sink` and FP4-KV dequantization, and exact L20 certified indexer pruning (`DS41_LONGCTX_CERT_PRUNE=1`).
- **Draft-Time `io_uring READ_FIXED` NVMe Engram Prefetch + `bg-APST` Keepalive:** Overlaps `O_DIRECT` Engram lookups with DSpark drafting behind a 2-tier deterministic RAM hot cache and background APST keepalive.
- **Strictly-Causal CED Layer-20 Suffix Pruning:** Prunes draft rows at the layer-20 boundary using only causal prefix states `H_20(x_0..x_{j-1})`, preserving exact target distribution without replay.
- **Segmented CUDA Graphs & Dual-Rail 200G RoCE Direct-4:** Captures compute segments between RoCE boundaries without GPU-side RoCE polling, using peer-sharded 1-rail-per-peer transfers and 2-hop Direct-4 collectives.

For live end-to-end 4× DGX Spark measurements, see [tp4.md](tp4.md#results) and [benchmarks.md](benchmarks.md).

---

## 4. Empirically Rejected Designs (Kill-Gates)

The following approaches were evaluated via GB10 hardware benchmarks, real `1214` weight measurements, or calibrated roofline modeling and explicitly excluded:

- **Rank-256 SVD Certified Target LM Head (`T=0`):** On real `1214` `embed.weight` (`[129280, 5120]`), Rank-256 leaves `75.3%` residual L2 norm (`||r_v|| = 6.24`), certifying only `18.8%` peaked / `0.0%` mixed queries. Replaced by per-row INT8 certification for the target head; in the drafter it is an option that is off by default (`DS41_DSPARK_SVD_HEAD=1`).
- **`tcgen05` / TMEM on `sm_121a`:** Datacenter `sm_100a`/`sm_103a` only; GB10 (`sm_121a`) uses warp-level `mma.sync.aligned.*`.
- **`cudaHostRegister` for Model Weights or KV Cache:** GB10 silicon measurements showed `438.6 GB/s` vs `1,524.4 GB/s` L2-hot for `cudaMalloc` (3.5× Tegra uncached penalty). All weights and KV pools use `cudaMalloc`; `cudaHostRegister` is restricted to `O_DIRECT` / RDMA staging.
- **GPU-Polling RoCE Inside CUDA Graphs:** Known hard-reset hazard on GB10; the runtime uses segmented CUDA Graphs separated by host-coordinated RoCE boundaries.
- **Single-Buffer Dual-Rail RoCE Striping:** Adds ~12 µs CQ/doorbell overhead on a shared ConnectX-7 NIC (`67.65 µs` vs `55.62 µs` at 640 KiB); TP4 uses peer-sharded 1-rail-per-peer instead.
- **Target Weight Entropy Compression:** MXFP4 entropy is 97.4%, leaving no viable decode margin at 235 GB/s.
- **EP4 / PP4 / DP2×TP2 Topologies:** EP4 binomial straggling costs 1.36× DRAM at C1 and 1.18× at C16 plus 4.6× RDMA traffic; DP2×TP2 exceeds per-rank memory at 144.8 GB/rank; PP4 is 2.27× slower at C16.
- **Unconditional Top-2 Fork Leaves, Static `M=16` Prose, Grace-CPU Neural Drafter, Non-Causal L20 Pruning at `T>0`:** Rejected by marginal-utility cost model, shared LPDDR5X bus contention, or distribution-exactness requirements.

---

## 5. Evaluated, Not Built: Checkpoints at `cache_control` Markers

Anthropic clients mark cache breakpoints with `cache_control: {"type": "ephemeral"}`. The server finds shared prefixes by comparing tokens and ignores the markers. The question was whether `ds41-serve` could pass their token offsets to the engine as an optional hint, so that a conversation branching at a marker continues from a checkpoint there instead of replaying about 5,100 rows (`DS41_PREFIX_RESUME`).

**The C API is not the obstacle.** A new optional symbol, resolved with `dlsym` like `ds41_engine_set_request_grammar`, keeps ABI 3. The `reserved` bytes of `ds41_submit_opts_t` cannot carry the hint: released libraries refuse a non-zero value.

**The engine is.** A hint alone would change nothing, because no usable state exists at a marker inside a prompt:

- **Decoder layers:** a prefill chunk that is not the last one stops after the layer-20 KV when at least 2,541 rows follow. The SWA rings of the decoder layers, the last hidden state and the DSpark taps are never computed there. Computing them costs about 26,700 more layer-rows per marker, on every cold prompt that has markers.
- **Chunk boundaries:** a checkpoint holds the state at the end of a chunk, so the prefill has to stop at the marker. That splits a 16K chunk or a 32K pair, and both parts need at least 1,025 rows to stay in the kernel class of a cold prefill.
- **Rank protocol:** a slot has two checkpoints, prompt end and finish end. Workers fail a `CMD_CHECKPOINT_SLOT` with any other ID, so a third one needs a new `kResumeProtoVersion` and an update of all four nodes together.
- **Memory:** a snapshot takes about 5.4 MB per rank from the 256 MiB of `DS41_PREFIX_CKPT_HOST_MIB`. Up to four more per request would evict parked conversations earlier.

**Expected gain.** From the resume planner and its cost model (`include/ds41_prefix_resume.hpp`), for a branch exactly at a marker 20K to 60K tokens into the prompt:

| New tokens after the marker | Saved against prefix resume | Condition |
|---|---:|---|
| up to 1,024 | none | refused by the checkpoint gate (needs `DS41_PREFIX_MICRO_CONT`) |
| 1,025 to 2,540 | 52,000 to 133,000 layer-rows | needs the decoder layers at the marker |
| 2,541 and more | about 52,000 layer-rows | encoder state is enough |

52,000 layer-rows are 2,600 encoder rows, or about 0.15 s at 17,500 tok/s. This is an estimate, not a measurement. It applies to the first token of a branched request only. A marker on the last message gains nothing, because the prompt-end checkpoint is already there.

**For a later version,** the offsets have to be taken at control-token boundaries. Text blocks are joined with a blank line and BPE may merge across it, so the end of a block is not always the end of a token. Tools are written after the system text, so a marker on the last system block and one on the last tool both mean the end of the leading system message.

Build it only if a log of real traffic shows that more than 5% of requests branch at a marker inside an earlier prompt.
