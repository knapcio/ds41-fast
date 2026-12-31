# Precision & Verification Contract

`ds41-fast` serves the original target weights losslessly: no lossy weight quantization, no expert dropping (`OEA`) and no approximate attention kernels. "Lossless" does not mean bit-identical to the official code; [section 2](#2-reference-parity) lists a known difference. The one exception is deliberate: GLP steering with a non-zero alpha changes the output by design.

This page keeps two claims apart:

| Claim | Question it answers | Evidence |
| :--- | :--- | :--- |
| [Internal determinism](#1-internal-determinism) | Does the engine agree with itself at any batch size, concurrency or rank? | `BINV=1`, `0-ULP` invariance, `qualify` |
| [Reference parity](#2-reference-parity) | Does the engine agree with DeepSeek's official `inference/model.py`? | Golden-layer test, golden teacher, task scores |

Passing one does not imply the other. A deterministic engine can still be consistently wrong.

## 1. Internal Determinism

With `DS41_BATCH_INVARIANT_EXACT=1` (`BINV=1`), a request produces the same bits alone or in a batch. Live check: eight equal answers of eight at once at `T=0`, and at `T=1.0` with thinking on also the same answer alone.

Prefill uses one kernel class for this. A text chunk of up to 2,048 rows, whether one prompt or a batch of short prompts, runs the prefill kernels at every row count: on every rank below 640 rows (`DS41_SP_MIN_M`, 256 with `DS41_FORCE_PREFILL_FAST=31` or with three nodes), sharded over the ranks from there on (two and more Sparks). It never enters `cuBLASLt`, which picks its algorithm from the row count (`DS41_PREFILL_CUBLASLT` still applies to larger chunks).

`make test-prefill-multislot-binv-gpu` compares prompts of 1 to 512 tokens alone and in batches of up to 2,048 rows, and single prompts of 639 to 1,024 tokens sharded, unsharded and in a batch, byte for byte: KV rings of all 40 layers, compressed KV and logits (on v0.15.0, the synthetic unsharded comparison at 1,025 tokens diverges from layer 21; production TP=4 always shards above 640 rows).

1. **Canonical Top-K ordering.** The `sqrt(softplus)` MoE router (384 experts, top-6, `routed_scaling_factor = 1.5`) and the CSA2 sparse indexer (top-512) break ties by **ascending index**.
2. **Batch- and rank-independent reductions.**
   - Routed experts are combined in **ascending expert ID order** with explicit IEEE `__fmul_rn` / `__fadd_rn`. There are no atomic accumulation races and no `__expf` approximations.
   - TP4 collectives sum rank partials in the fixed FP32 order **`(r0 + r1) + (r2 + r3)`** through a CUDA-graph-safe two-kernel sequence (`publish_and_wait<<<1,1>>>` + `reduce_fp32`).
   - On live GB10 (single node), `Wide (M=6)` and `Narrow (M=1)` differ in `0` bits across all active experts.
3. **Exact hybrid UE8M0 scale coding.**
   - Each row of `H/32 = 160` block scales is stored in mode `1` (`span ≤ 1`, 22 B), mode `2` (`span ≤ 3`, 42 B) or mode `0` (raw fallback, 161 B).
   - `exp_byte == 0` decodes to exactly `2^-127` (`0x00400000`, never `0.0`). `exp_byte == 255` is the NaN sentinel (`0.0`).
   - Bit-exact against raw UE8M0 on CPU and GB10. All 2,304 sampled `1214` expert rows (`L00/L19/L20/L39`) were coded with `0` raw fallbacks.
4. **Exact FP64 `Philox4x32` Gumbel-Max sampler.**
   - Maps 52 counter-RNG bits to `u ∈ [2^-53, 1 - 2^-53]`, so `-log(-log(u))` never overflows at `T > 0, top_p = 1.0`.
   - Regression-tested over 50,000 draws with `0` corruptions and identical results on ARM64 and x86_64.
5. **Higham-certified CSA2 sub-page pruning.**
   - Uses Higham's FP32 dot-product bound $\gamma_D \sum |q_d| \max |k_d|$ ($\gamma_D = (D+2)u / (1-(D+2)u), u = 2^{-24}$).
   - Rounds `radius` and `q_norm` upward with `std::nextafter` and matches the GPU's FP32 dot order.
   - A `finalized` guard keeps open streaming sub-pages from being pruned.
6. **KV 2:1 pending-carry rollback and `REUSE_EXACT`.**
   - Layers `[2, 8, 14]` compress KV 2:1. Odd committed lengths carry exact uncompressed pending state.
   - Rollback checks `lineage_gen_id`, which rejects stale sibling-branch snapshots even at equal token length. It restores `(committed_len, compressed_lens, has_pending, swa_tail)`.

## 2. Reference Parity

The reference is DeepSeek's official `inference/model.py` and `inference/kernel.py` for `1214`.

**Operator parity** — `tests/test_real_1214_golden_layer.cu` runs the GPU kernels on real checkpoint tensors and compares them with the official math (v0.4.0 receipts, single GB10):

| Operator | Result |
| :--- | :--- |
| Sinkhorn-20 | `max_err = 5.96e-08` |
| mHC post-residual | `max_err = 4.47e-08` |
| `embed.weight` → layer 2 RMSNorm | `max_err = 5.96e-08` |
| Layer 2 top-6 router and CSR packer | `0/48` ID differences, `rw_err = 0` |
| `norm.weight` → certified INT8 LM head, vs the full BF16 head | `0/8` token differences at `T=0` and `T=1.0` |

**Position angles** — `make test-prefill-inv-rope-gpu` compares the inverse RoPE of the FlashAttention output with FP64 on one GB10. The sine and cosine are at most `8.7e-08` rad off at every position below 1,048,576. Up to v0.14.0 this step used a fast approximation that was up to `0.018` rad off at 128K and `0.14` rad at 1M. The angle itself is the FP32 product of position and frequency, as in `model.py`; both rotations use the same one.

**Known difference: index scores are ranked in FP32, not BF16.** Sparse attention picks the 512 best keys per query (and, in layer 20, the best blocks) by index score. The checkpoint's `inference/model.py` computes and ranks these scores in BF16, which turns close scores into ties whose order `torch.topk` does not define. We rank the same scores in FP32 and break ties by the lower index, as Hugging Face Transformers does for DeepSeek V3.2 and V4 (which compute them in FP32 too).

- On one 8K-token prompt with the real weights, 63–98% of the queries selected a different set, but only 0.2–1% of their 512 keys differed.
- Changing only the tie order in the official BF16 arithmetic replaces a similar number of keys, so there is no single official selection to match.
- The effect on the logits has not been measured.
- The golden teacher below also ranks in FP32, so agreement with it does not cover this step.

**Whole-model reference** — `tools/golden_teacher_1214.py` runs an independent 40-layer forward pass of the official math in plain PyTorch on one Spark. It supplies reference logits and routing traces. It follows the official math, except that it ranks index scores in FP32 (see above). See [tools/README.md](../tools/README.md).

**Upstream checkpoint short-prefix collapse** — The base `DeepSeek-V4.1-Flash-1214` checkpoint can enter a short-prefix collapse mode on very short prompts without a system prompt when `thinking` is off (for example, around opening boundaries such as `How can`, `What can I`, or `I don`). See [karminski/deepseek-v4.1-flash-1214-issue-pov](https://github.com/karminski/deepseek-v4.1-flash-1214-issue-pov) for an independent write-up and reproduction. `ds41-fast` runs the original checkpoint weights losslessly (`K=5` speculative decoding and `K=0` plain decoding agree bit-for-bit on the same seed in the default `gumbel` verify mode) and does not alter activations by default; in that write-up's tests, a short one-line system prompt was not enough, while a sufficiently long prompt (around 270 tokens or more) avoided the collapse. On four Sparks, [`DS41_NON_BOS_GUARD=1`](tuning.md#ds41_non_bos_guard) (off by default) prevents it in the router, without a longer prompt. It changes the output.

**End-to-end task scores** — RealMark and `qeval` ([below](#release-qualification)) catch quality regressions, but they do not prove numerical parity.

The operator results are small floating-point errors, not a `0-ULP` claim against `model.py`. `0-ULP` on this page refers to internal determinism, or to comparison with stock `ds41-fast` output.

## Release Qualification

These checks ran on four Sparks: RealMark with v0.11.0, `qeval` with v0.8.0, the others with these or earlier versions ([changelog](../CHANGELOG.md)).

| Check | Result | Scope |
| :--- | :--- | :--- |
| RealMark (quick) | **1,806.3&nbsp;·&nbsp;98.5%&nbsp;(A)** | 1 lane, 3 tool-calling tasks, 21K ctx, thinking off, 36.29&nbsp;s, 96.2&nbsp;tok/s, 0% leak |
| qeval (75 tasks) | **72/75&nbsp;(96.0%)** | code&nbsp;24/25 · format&nbsp;7/7 · json&nbsp;6/8 · math&nbsp;14/14 · prose&nbsp;5/5 · reason&nbsp;16/16 |
| Determinism | **PASS&nbsp;(8/8&nbsp;+&nbsp;solo=C8)** | 8 at once: T=0 and T=1.0; alone against 8: T=1.0. Thinking on, BINV=1, byte-identical |
| RDMA counters | **PASS&nbsp;(delta=0)** | 16/16 ConnectX-7 `packet_seq_err` counters across 4 nodes |
| Needle retrieval | **PASS&nbsp;(2/2)** | 118,752&nbsp;tokens (14.7K&nbsp;tok/s) and 459,951&nbsp;tokens (14.4K&nbsp;tok/s) |
| C64 isolation | **PASS&nbsp;(0&nbsp;leaks)** | 64 concurrent slots, 4.81–5.78&nbsp;GiB free RAM post-peak |
| SSE & disconnect | **PASS** | `[DONE]` + usage, mid-stream abort reaps slot to 0 |

Live checks on four Sparks (originally qualified on v0.7.0; RDMA `delta=0` on 16/16 counters in every mode):

| Mode | Result | Free RAM per node |
| :--- | :--- | ---: |
| Vision and GLP off (`--no-vision`) | **PASS&nbsp;(6/6)** `qualify`, 0&nbsp;B extra VRAM, 0 extra kernels | 5.33–6.13&nbsp;GiB |
| Vision on (default since v0.10.1) | **PASS** OpenAI PNG OCR and shapes · Anthropic JPEG in 0.69&nbsp;s · 9.5K-token context with a late PNG in 2.02&nbsp;s | 5.07–6.06&nbsp;GiB |
| Vision on, text-only requests | **0-ULP** match vs stock | — |
| `--glp` | **PASS** alpha 0.0 is a 0-ULP no-op · alpha 1.0 steering active, alone and with Vision | 4.99–6.16&nbsp;GiB |

## 3. Vision and GLP Contracts (`v0.7.0+`)

With `--no-vision` passed and `--glp` unset, the engine adds `0 B` of VRAM and `0` kernels. `qualify` passes 6/6 with `delta=0` on 16/16 RDMA counters. Since v0.10.1, Vision is enabled by default (`--no-vision` disables it).

### Vision (`--vision`)

- **Text-only invariance.** Text-only requests on a `--vision` server match stock output at `0-ULP`.
- **Image resize.** The PIL-exact antialiased bicubic algorithm stays within 1 LSB of PIL output (`91.69 dB` PSNR).
- **Encoder.** At each of 66 stages it is about as close to DeepSeek's own `vision.py` in FP32 as their BF16 code is: 0.96 to 1.19 times their distance in the median (v0.20.4, one Spark, four pictures of 900×900). Over all 32 layers small rounding differences grow, in their code as in ours, so single picture rows are not equal number by number.
- **MoE routing.** Image rows use `bias_vl` and text rows keep the stock bias. Row mapping is tested across L20–L39.
- **Engram masking.** N-gram lookups do not cross image boundaries.
- **Startup check.** All ranks must agree on `(vision_enabled, has_bias_vl)`.

Details: [vision.md](vision.md).

### Weightless GLP (`--glp`)

- **Identity control.** `--glp-alpha 0.0` is a `0-ULP` no-op against stock.
- **Cache isolation.** `cache_namespace_id` separates prefix and speculative caches per `(file_sha256, alpha)`.
- **Startup check.** `StartupAgreement` fails closed if any rank differs in enabled state, vector file or effective alpha.
- **Non-zero alpha.** Output changes by design. Speculative decoding stays exact with respect to the steered model.

Details: [glp.md](glp.md).

## 4. Exact-Distribution Speculative Invariants (`T ≥ 0`)

- **Dinkelbach Adaptive-K.** DSpark is masked bidirectional (`[root, MASK×5]`), so `mtp_2_confidence_head` scores depend only on the committed prefix, never on sampled draft tokens. Choosing `K(conf)` before target verification is therefore unbiased at all `T ≥ 0`, with no replay.
- **Strictly causal CED layer-20 pruning.** The decision to prune `x_j` before layers `20..39` uses **only `H_20(x_0..x_{j-1})`** and never looks at `x_j`. This preserves Leviathan rejection sampling at all `T ≥ 0`, with no replay.
- **Drafter-side accelerations** (SVD LM-head screen, token recycling, EAGLE-3) change only the proposal distribution. Full target verification preserves the output distribution.

## 5. Prompt & Tool-Call Parity (`1214`)

- `special_spans` tracking blocks control-token injection in user messages and `tool_result` blocks. The 8 grounding tokens are preserved only in assistant turns.
- The streaming and full DSML parsers both ignore fake `<｜DSML｜ invoke>` tags inside `<think>` and unclosed trailing invokes, so their results match.
