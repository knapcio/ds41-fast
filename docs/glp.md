# Weightless GLP Steering (`--glp`)

`ds41-fast` v0.7.0 adds opt-in activation steering from **GLP (GGUF Layer Projection)** vector files. It removes or dampens a chosen direction in the model's activations at inference time.

- **Off by default.** Without `--glp`, no GLP code runs, no extra VRAM is allocated and every fusion path is unchanged.
- **Weights stay untouched.** This covers the `rank{0..3}.ds41` packs, Engram shards and DSpark drafter. Upgrading from v0.6.0 needs no repacking.
- **No vectors ship.** You supply, validate and evaluate any vector you use.
- **No refusal or quality claims.** Results depend on the vector, the checkpoint and the dose (`--glp-alpha`). Measure them on your own prompts.

GLP is the steering format from Matt Suiche's [Weightless](https://github.com/msuiche/weightless) project, based on directional ablation ([Arditi et al.](https://arxiv.org/abs/2406.11717)). The reader (`include/ds41_glp.hpp`, `src/ds41_glp.cpp`) and kernels (`kernels/ds41_glp.cu`) are clean-room implementations, with no vendored code. See [CREDITS.md](../CREDITS.md).

## Recommended Vectors and Versions

**Use an `L1-30` vector with `ds41-fast >= v0.7.3`**, for example `glp.dsv41-flash-1214-GLP-40-L1-30.gguf`.

| Choice | Why |
| :--- | :--- |
| `L1-30` vector | Stops before the DSpark tap layers (`37..39`) |
| Older full-depth `L1-39` vector | Not recommended: can leak Chinese tokens in thinking mode and perturb the tap layers |
| `ds41-fast >= v0.7.3` | Aligns the `hc_fold_pre_engram` fold site with the vector's layer index |
| `ds41-fast >= v0.7.4` | Adds register-cached GLP kernels that lower small-batch decode overhead |

## Live 4-Spark Verification

Measured on v0.7.0:

| Check | Result |
| :--- | :--- |
| `--glp-alpha 0.0` | **0-ULP** no-op vs stock, 0&nbsp;B extra VRAM, 0 extra kernels |
| `--glp-alpha 1.0` | **PASS**, steering active |
| `--glp-alpha 1.0` with `--vision` | **PASS**, steering active |
| Cache isolation | `cache_namespace_id` is unique per `(file_sha256, alpha)` |
| ConnectX-7 `packet_seq_err` | **16/16** counters at `delta=0` |
| Free RAM per node | **5.2–6.3&nbsp;GiB** |

## 4-Stream mHC Hook Points

DeepSeek-V4.1-Flash-1214 has no single residual stream. It carries a **4-stream Manifold-Constrained Hyper-Connections (mHC)** tensor $h_4 \in \mathbb{R}^{M \times 4 \times 5120}$ (BF16) through its 40 layers (`0..39`):

- Per-layer Sinkhorn-20 doubly-stochastic matrices $H_{\text{comb}} \in \mathbb{R}^{4 \times 4}$ mix the streams.
- $H_{\text{pre}} \in \mathbb{R}^4$ collapses them before each Attention/FFN RMSNorm and before the LM head.
- Engram memory is injected before Attention on layers `1` and `14`.
- DSpark taps read the 4-stream mean $\frac{1}{4}\sum_{s=0}^{3} h^{(s)}$ before layers `{37, 38, 39}`.

Both GLP hook points work in prefill (non-SP, Block-SP, Cyclic-4 SP, CED exact-trim), eager decode, and 1-segment and 3-segment **CUDA Graph** decode.

### 1. `residual_stream_post_layer` (GLP `spec_version` 1, 2, or 3)

- **Site:** Immediately after Layer $L$'s FFN mHC post-update (`rt_mhc_post_update*`), before Layer $L+1$'s Engram/Attention/DSpark taps (and before final RMSNorm + LM head after Layer `39`).
- **Operation:** Applies the rank-1 projection independently to **all 4 mHC streams** $s \in \{0, 1, 2, 3\}$ (`4 * M` BF16 rows of width `5120` in `kernels/ds41_glp.cu`):
  $$h^{(s)} \leftarrow \operatorname{bf16\_rn}\!\left(h^{(s)} - \alpha \,(h^{(s)} \cdot \hat{d}_L)\,\hat{d}_L\right)$$
- **Why all 4 streams:** The projection is linear, so steering each stream also steers every downstream mix of them: $\sum_s w_s P_{\hat{d}_L,\alpha}(h^{(s)}) = P_{\hat{d}_L,\alpha}(\sum_s w_s h^{(s)})$. The direction cannot bypass the projection through an unsteered skip stream.

### 2. `hc_fold_pre_engram` (GLP `spec_version` 3 — mHC fold + companion `o_proj` writer)

- **Site A (mHC fold, pre-Engram):** Direction $\hat{d}_L$ steers the fold that consumes Layer $L$'s FFN write. Since v0.7.3 it runs on entry to Layer $L+1$, **before** Engram injection (layers `1` and `14`), Layer `20` CED KV writes and the Attention mHC pre-mix. It computes the 4-stream mean and subtracts its projection from all 4 streams (`launch_ds41_glp_project_mhc4_mean_bf16`):
  $$h_{\text{mean}} = \frac{1}{4}\sum_{s=0}^{3} h^{(s)}, \qquad h^{(s)} \leftarrow \operatorname{bf16\_rn}\!\left(h^{(s)} - \alpha \,(h_{\text{mean}} \cdot \hat{d}_L)\,\hat{d}_L\right) \quad \forall s \in \{0,1,2,3\}$$
  This projects the 4-stream mean along $\hat{d}_L$ while preserving inter-stream differences $(h^{(s)} - h^{(s')})$.
- **Site B (companion Attention `o_proj` / `wo_b` writer):** Inside Layer $L$, after the Attention AllReduce or ReduceScatter and before the Attention mHC post-update. It uses the same $\hat{d}_L$ and $\alpha$. Steered layers use the full FP32 Attention AllReduce by default. With `DS41_GLP_FUSED=1` they may use the FP32-ReduceScatter + BF16-AllGather path instead, which is still bit-exact because this hook rounds every input element to BF16 before use (FP32 sum `S` and BF16-AG `bf16_rn(S)` give the same input). Both keep all batch sizes, SP modes and ranks bit-exact under `DS41_BATCH_INVARIANT_EXACT=1`:
  $$\text{attn\_out} \leftarrow \operatorname{bf16\_rn}\!\left(\operatorname{bf16\_rn}(\text{attn\_out}) - \alpha \,(\operatorname{bf16\_rn}(\text{attn\_out}) \cdot \hat{d}_L)\,\hat{d}_L\right)$$

### Note on DSpark Tap Layers (`37..39`)

The DSpark drafter reads its taps before layers `{37, 38, 39}`, so steering late layers can change draft acceptance. GLP files can cover any subset of layers. The recommended `L1-30` range stops before the taps.

GLP never modifies DSpark's own 3 MTP layers. Speculative verification stays distribution-exact with respect to the steered model.

## Overhead

| Mode | Extra VRAM | Extra kernels | Output vs stock |
| :--- | ---: | :--- | :--- |
| GLP off (default) | 0&nbsp;B | 0 | `0-ULP` |
| `--glp-alpha 0` | 0&nbsp;B | 0 | `0-ULP` |
| `--glp` with alpha > 0 | 800&nbsp;KiB | 1 per steered layer (`residual_stream_post_layer`) or 2 (`hc_fold_pre_engram`) | Steered as configured |

With alpha > 0, some optimizations are switched off around steered layers:

- Cross-layer mHC and PDL fusions stop only at steered layer boundaries.
- Prefill ping-pong keeps running with `hc_fold_pre_engram` vectors. Both hooks project single rows that each microbatch already holds, so they add no communication and no event. The FFN post-update and the fold run as one kernel at steered boundaries. With CED active, direction `19` folds while the last ping-pong layer closes, before the Layer `20` KV write.
- `residual_stream_post_layer` vectors still disable ping-pong for its whole range if any steered layer falls inside it.
- Both steered and unsteered chunks run ping-pong from 7,168 rows; smaller chunks keep single-batch prefill, which is faster there (3.9K rows: 8,148 against 7,436 tok/s on 4 nodes). `DS41_PREFILL_PINGPONG_MIN_M` overrides this floor. The prefix cache class does not depend on this floor: it starts at 1,025 rows (`DS41_PREFIX_CLASS_MIN_M`), because both paths give the same bits. Startup prints both bounds.
- `DS41_PP_GLP=0` restores the single-batch prefill of v0.7.9 and earlier for every GLP vector.

**Numerics.** The GLP arithmetic per row is the same in ping-pong and single-batch prefill, and both paths give identical bits for chunks of 4,096 rows or more (`test_glp_pingpong_runtime_gpu`). Alpha `0` stays bit-identical to a run without GLP. `DS41_PP_GLP` is part of the startup agreement, so ranks with different values refuse to start.

## Accepted GGUF v3 Profile (Fail-Closed)

`ds41::load_glp_gguf` treats the file as untrusted input, opens it non-blocking (`O_NONBLOCK`), requires a regular file (`S_ISREG`, <= 256 MiB), and refuses the entire file on any violation:

- **Container:** GGUF magic `"GGUF"`, version `3`, power-of-2 `general.alignment` in `[1..65536]`, bounds-checked strings/metadata/tensor ranges, zero overlapping tensor payloads.
- **Version:** `glp.spec_version` (or `glp.version`) in `{1, 2, 3}`.
- **Mode & rank:** `glp.mode = "project"`, optional `glp.rank = 1` (rank-1 only).
- **Hook point:** `glp.hook_point` must be `"residual_stream_post_layer"` (v1/v2/v3, default if omitted in v1/v2) or `"hc_fold_pre_engram"` (requires `spec_version = 3`). Version 3 files must declare `glp.hook_point` explicitly.
- **Alpha:** `glp.alpha_default` (or `glp.alpha`) and optional `--glp-alpha` override must be finite and in `[0.0, 8.0]` (a warning is logged above `4.0`; `-0.0` canonicalizes to `+0.0`).
- **Tensors:** 1 to 40 finite FP32 (`GGML_TYPE_F32`) vectors of width `5120`, with unique layer indices in `0..39`.
  - Shape: 1-D, `[5120,1]` or `[1,5120]`.
  - Norm: `|‖d‖₂ - 1| <= 1e-3`.
  - Name: `direction.<L>`, `glp.layer.<L>.direction`, `glp.layers.<L>.direction`, `blk.<L>.glp.direction` or `layer.<L>.direction`.
- **Integrity metadata (verified when present):** `glp.content_sha256` (64-hex SHA-256 over raw FP32 tensor bytes in ascending layer order) and `glp.layer_ids_zero_based` (comma-separated zero-based layer set matching tensors exactly).

## Server & Cluster Usage

GLP is fixed at startup on all ranks. The vector file must exist at the same path on every node. Preview with `--dry-run`, then start with alpha `0` as an identity control:

```bash
scripts/cluster_start.sh --config cluster.conf \
  --glp /path/to/vector.gguf --glp-alpha 0 --dry-run
```

`DS41_GLP_FILE` and `DS41_GLP_ALPHA` in `cluster.conf` do the same. GLP and `--vision` can be used together.

Or pass flags directly to `ds41-serve` on each rank:

```bash
ds41-serve --lib /path/to/libds41_fast.so \
  --rank 0 --world-size 4 \
  --pack /path/to/rank0.ds41 --tokenizer /path/to/tokenizer.json \
  --peers ... --verbs ... \
  --glp /path/to/vector.gguf \
  --glp-alpha 0.65
```

## Serving Stock and Weightless GLP Simultaneously (`--glp-dual-model`)

You can serve both the unsteered stock model and the Weightless GLP-steered model from a single engine instance at the same time — zero extra model weights, zero repacking, and `0-ULP` bit-exact stock outputs on normal requests.

Pass `--glp-dual-model` (and optionally `--glp-model-name NAME`, which implies `--glp-dual-model`) together with `--glp`:

```bash
# Cluster launcher (also configurable via DS41_GLP_DUAL_MODEL=1 / DS41_GLP_MODEL_NAME in cluster.conf)
scripts/cluster_start.sh --config cluster.conf \
  --glp /path/to/vector.gguf --glp-alpha 1.0 --glp-dual-model

# Direct ds41-serve on rank 0 (workers only need --glp / --glp-alpha)
ds41-serve --lib /path/to/libds41_fast.so \
  --rank 0 --world-size 4 \
  --pack /path/to/rank0.ds41 --tokenizer /path/to/tokenizer.json \
  --peers ... --verbs ... \
  --glp /path/to/vector.gguf \
  --glp-alpha 1.0 \
  --glp-dual-model
```

- **`/v1/models` lists both models:**
  1. `<model-name>` (default `deepseek-v4.1-flash-1214`) — runs with GLP **OFF** (`0-ULP` bit-identical to running without `--glp`, zero GLP kernels executed).
  2. `<glp-model-name>` (default `<model-name>-weightless`, e.g. `deepseek-v4.1-flash-1214-weightless`) — runs with GLP **ON** (`0-ULP` bit-identical to single-model `--glp`).
- **Routing:** Select the model via the `"model"` field on `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages`. Unknown model IDs return HTTP `404` (`model_not_found`, on `/v1/messages` `not_found_error`).
- **Strict isolation & full speed:**
  - Stock requests use `cache_namespace_id = 0` and steered requests use the GLP namespace ID, so prefix caches, prefix resume, in-flight prefix sharing, and NVMe KV L2 entries never mix between the two models.
  - Decode CUDA Graphs are keyed by the step's GLP state (`glp_active`), keeping separate cached graphs for stock and steered steps with zero re-capture when alternating.
  - When both stock and steered requests are active concurrently, the scheduler partitions steps by GLP class with fair round-robin alternation so every step is homogeneous across all ranks.
- **Backwards compatibility:** Omitting `--glp-dual-model` and `--glp-model-name` preserves the single-model `--glp` behavior where `<model-name>` is steered.

### Safety checks

- **Same vector everywhere.** The launcher compares the file's SHA-256 across all four hosts. At startup the ranks exchange `StartupAgreement`, which covers the enabled state, vector file and effective alpha. Any mismatch aborts before a request is admitted.
- **Separate caches.** Stock runs use `cache_namespace_id = 0`. Every `--glp` run, including alpha `0`, gets a non-zero ID derived from the file's SHA-256 and the alpha. Prefix and speculative caches never mix between stock and GLP runs, or between two vectors or alphas.

To return to stock serving, restart all participating ranks without `--glp`, `--glp-alpha`, `--glp-dual-model`, or `--glp-model-name`. Also clear `DS41_GLP_FILE`, `DS41_GLP_ALPHA`, `DS41_GLP_DUAL_MODEL`, and `DS41_GLP_MODEL_NAME` in `cluster.conf` (or your environment) if you set them.

## Run the Tests

```bash
# Host (macOS or Linux): parser, CPU reference, cache isolation, startup agreement
make test-all

# Rust frontend: CLI, FFI and fail-closed loading with a synthetic GGUF v3 file
cargo test --manifest-path front/Cargo.toml

# GB10: compile all kernels, then test GPU projection and CUDA Graph replay
make cuda-check
make test-glp-gpu
```
