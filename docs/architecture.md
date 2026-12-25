# ds41-fast Architecture

`ds41-fast` (v0.15.0) is a standalone C++/CUDA inference engine (`libds41_fast.so`) and Rust HTTP frontend (`ds41-serve`) for **DeepSeek-V4.1-Flash-1214** on **four NVIDIA DGX Sparks (GB10, `sm_121a`, 2200 MHz clock cap)**, or experimentally on [three](tp3.md).

- **Transport:** 4-rank tensor parallelism (TP4) over 200G ConnectX-7 RoCEv2: switched full-mesh Direct-4 by default ([tp4.md](tp4.md)), or an opt-in switchless 4-Spark cable ring via `dgx-spark-networking` ([switchless-ring.md](switchless-ring.md)). Three ranks (TP3) use a built-in switchless ring or a switch ([tp3.md](tp3.md)).
- **APIs:** OpenAI `/v1/chat/completions`, OpenAI `/v1/responses`, and Anthropic `/v1/messages` (including `/v1/messages/count_tokens`), with official checkpoint prompt encoding and live streaming of thinking, text, and tool calls.
- **Shipped features:** Native Vision (on by default since v0.10.1; `--no-vision` to disable, [vision.md](vision.md)), weightless GLP steering (`--glp`, [glp.md](glp.md)), multi-turn prefix caching (`DS41_PREFIX_PARK`, on by default), and optional CUDA 13.5.79 / PTX 9.1+ fast-profile builds ([running.md](running.md), [tuning.md](tuning.md)).

## 1. Hardware & Model Invariants

| Parameter | Value | Impact on Engine Design |
| :--- | ---: | :--- |
| Nodes / TP | `4` (TP4), `3` experimental | Default: single-hop full-mesh 200G RoCE Direct-4 over a switch. Opt-in: switchless 4-node ring with 3-tier cut-through relay to opposite rank `r^2` ([switchless-ring.md](switchless-ring.md)). |
| Sustained / Peak DRAM BW | `235` / `273 GB/s` per rank | Single-stream decode is memory-bandwidth bound (~6.2–7.4 GB/rank at 6 rows). |
| GPU Clock Cap | `2200 MHz` | All roofline models and simulator anchors are calibrated at 2200 MHz. |
| Layers | `40` (`20` CED enc + `20` dec) | Prefill activates 8B; decode activates 16B. |
| Routed Experts | `384` (top-6, `I/rank = 576`) | Native MXFP4 `e2m1` + `ue8m0` per-32 scales (`4.70 MB` / expert / rank), executed via warp-level `sm_121a` `mma.sync.aligned.kind::mxf8f6f4` instructions. |
| KV Sources / Compression | Layers `[2, 8, 14, 20]`, ratios `[2, 2, 2, 1]` | `890 B/tok/rank`; 20M-token shared packed-FP4 KV pool across 64 request slots (up to 1M context). 2:1 compression requires pending odd-token carry on rollback. |
| SWA Window | `128` tokens | Bounded sliding-window replay on partial accept and prefix reuse. |
| Engram | Layers `[1, 14]`, `~203 GB` FP8 | Raw Linux `io_uring READ_FIXED` draft-time prefetch + background NVMe APST keepalive + deterministic 2-tier RAM hot cache (default `8 GiB/rank`, up to `24 GiB/rank`). |
| DSpark (`mtp.0/1/2`) | `3` layers, `128` experts (top-3), `block=5` | Bidirectional intra-block attention; drafts through the LM head of the main model (INT8, or 4-bit on one and two Sparks), Dinkelbach Adaptive-K, routing-aware renewal tree, and Grace-CPU O(1) Skeleton SAM. |
| Vision (`--vision`) | `32`-layer BF16 ViT + `3×3` aligner | Zero-copy binding of all 266 BF16 vision tensors from `rank0.ds41` (`0 MiB` extra weight RAM, `211.3 MiB` workspace), learned span delimiters, Engram image-boundary masking, and `bias_vl` MoE routing ([vision.md](vision.md)). |

### Four ranks and three ranks

The table above describes TP4. One code base serves both. What changes with the number of ranks:

| Per rank | TP4 | TP3 (experimental) |
| :--- | :--- | :--- |
| Attention heads | 16 on every rank | 24, 24 and 16 |
| Vocabulary rows | 32,320 on every rank | 43,104, 43,104 and 43,072 |
| Expert width `I/rank` | 576 | 768 |
| Order of partial sums (FP32) | `(r0 + r1) + (r2 + r3)` | `(r0 + r1) + r2` |
| Peers | One switched port for all three, or the four-node ring | One direct cable per peer, or one switched port for both |

[`ds41_tp_layout.hpp`](../include/ds41_tp_layout.hpp) computes these shares in the engine. The packer cuts the weights the same way, and a pack for another number of ranks is refused.

## 2. Zero-ULP Determinism & Safety Contract

1. **Canonical Top-K:** Both the MoE router (`sqrt(softplus)`, `routed_scaling=1.5`, top-6) and CSA2 sparse indexer break equal-value ties strictly by ascending index.
2. **Row- & Rank-Independent Reduction:** MoE expert combine sums routed experts in ascending expert-ID order (never atomic race order), and TP4 collectives sum partials in a fixed rank order, `(r0 + r1) + (r2 + r3)` in FP32, using CUDA-graph-safe segmented steps with host-coordinated RDMA boundaries. Wide (`M > 1`) and narrow (`M = 1`) decode paths execute identical per-row reduction trees.
3. **Rank-Invariant Scheduler & Startup Agreement:** Every batch plan, row allocation, fixed even long-prompt prefill chunking, KV page reclaim, and LRU eviction is computed identically across all 4 ranks using deterministic `(request_id, slot_id, node_id)` tie-breakers. At launch, all ranks exchange a protocol digest (revision 22) covering runtime, transport, vision, and opt-in kernel flags and refuse to start on mismatch.
4. **Exact FP64 Philox4x32 Gumbel-Max Sampler:** Uses 52-bit `u in [2^-53, 1 - 2^-53]` clamped strictly away from `0` and `1` so `-log(-log(u))` never overflows at `top_p = 1.0`, with deterministic `O(V)` `top_k` selection across ARM64 and x86_64.
5. **KV 2:1 Compression Pending-Carry Rollback & Prefix Reuse:**
   - Layers `2, 8, 14` emit one compressed KV slot per 2 committed tokens (`ratio = 2`).
   - A speculative verify step accepting an odd number of tokens retains `pending_carry = 1` (exact uncompressed residual hidden/KV state).
   - Every rollback enforces `lineage_gen_id` matching and restores `(committed_pos, compressed_len, pending_carry, swa_ring_head)`. Cached prefix reuse (`DS41_PREFIX_PARK`, including cross-modal image conversations under `DS41_PREFIX_XMODAL`) replays odd-boundary transitions through the identical path.
6. **Exact UE8M0 Scales & Higham-Certified Pruning:**
   - UE8M0 `exp_byte == 0` decodes to `2^-127` (`0x00400000`, never `0.0`); `exp_byte == 255` is the NaN sentinel (`0.0`).
   - Hybrid 1-bit (`22 B`) / 2-bit (`42 B`) / raw (`161 B`) scale encoding covers 100% of audited `1214` routed expert rows at `span <= 3`, reducing scale storage to ~15–17.5% with zero precision loss.
   - Certified CSA2 sub-page pruning uses Higham's FP32 dot cancellation bound $\gamma_D \sum |q_d| \max |k_d|$, outward rounding of `radius`/`q_norm`, GPU-matched dot order, and a `finalized` guard so open streaming sub-pages are never pruned.
7. **Numerical Quarantine:** Requests whose hidden state, KV cache, or logits encounter NaN or Inf terminate with a typed `numerical_fault` error, reset their slot on all ranks without parking or sharing state, and leave all other concurrent requests unaffected.

## 3. Simulator-Gated Design Decisions

Optimizations enter the GPU critical path only when `sim/ds41sim` (calibrated within `±5%` across 12 measured anchors) and GB10 hardware verification confirm a net win without violating lossless output or determinism. See [design-notes.md](design-notes.md) for the full technical rationale.

| Feature / Candidate | Verdict | Summary |
| :--- | :--- | :--- |
| **Hybrid 1b/2b UE8M0 Expert Scale Codes** | **KEEP** | `100%` of audited rows have `span <= 3`; cuts scale footprint to ~15–17.5% at `0 ULP`. |
| **Grace-CPU O(1) Skeleton SAM + Gated Prose Fork** | **KEEP** | Accelerates structured/code superblocks and gated prose forks at zero extra DSpark cost. |
| **Certified CSA2 Sub-Page Pruning (Higham)** | **KEEP** | Exact `0/512` diffs with L20 long-context indexer pruning (`DS41_LONGCTX_CERT_PRUNE=1`). |
| **Confidence-Scored Row Alloc & Interleaved Short Prefill** | **KEEP** | Raises concurrent aggregate decode and cuts short-prompt TTFT under load. |
| **Draft-Time `io_uring` Engram Prefetch + APST Keepalive** | **KEEP** | Hides Layer-1 NVMe stall behind DSpark drafting and prevents NVMe idle-power spikes. |
| **Bidirectional 2-Branch DSpark SpecTree** | **REJECTED** | Second full bidirectional DSpark pass (~3.1 ms) outweighs prose acceptance gain. |
| **Z2B-MXFP8 Dense Bit-Plane Compression** | **REJECTED** | Unpack cost exceeds DRAM savings at GB10's 2200 MHz clock cap. |
| **Lossy `--turbo` Modes / W6A8 Drafter Layers** | **EXCLUDED** | Violates lossless weight fidelity or degrades speculative acceptance. |
| **GPU-Initiated RDMA Doorbell / Polling in Graphs** | **EXCLUDED** | Known GB10 hard-reset hazard; runtime uses segmented CUDA Graphs with host-coordinated RDMA. |
