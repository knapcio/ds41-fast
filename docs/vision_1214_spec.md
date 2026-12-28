# DeepSeek-V4.1-Flash-1214 Native Vision Architecture Spec (v0.7)

Verified directly against `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`config.json`,
`model.safetensors.index.json`, `inference/vision.py`, `inference/image_processor.py`,
`inference/model.py`, `inference/engram.py`).

## 1. Model Dimensions & Constants

| Parameter | Value | Source |
|---|---:|---|
| `vision_n_layers` | 32 | `vision_config.num_hidden_layers` |
| `vision_dim` | 1024 | `vision_config.hidden_size` |
| `vision_n_heads` | 16 | `vision_config.num_attention_heads` |
| `vision_head_dim` | 64 | `1024 / 16` |
| `vision_rope_dim` | 32 | `head_dim / 2` (16 h-freqs + 16 w-freqs) |
| `vision_rope_theta` | 10000.0 | `vision_config.rope_theta` |
| `vision_inter_dim` | 2816 | `vision_config.intermediate_size` (SwiGLU `w1` is `5632 x 1024`) |
| `vision_patch_size` | 14 | `vision_config.patch_size` (`3 * 14 * 14 = 588`) |
| `vision_downsample_ratio` | 3 | `vision_config.downsample_ratio` (`3x3` unfold -> `9216`) |
| `vision_max_n_token` | 1024 | `vision_config.max_image_tokens` |
| `vision_min_pixels` | 295936 | `vision_config.min_pixels` (`544 * 544`) |
| `vision_max_wh_ratio` | `null` | `vision_config.max_wh_ratio` |
| `text_hidden_size` | 5120 | `text_config.hidden_size` |
| `image_token_id` | 129264 | `config.json` (`<｜deepseek_image｜>`) |
| `vit_rms_norm_eps` | `1e-6` | `inference/vision.py:RMSNorm` |

## 2. Exact Tensor Inventory (266 BF16 Tensors, ~925.58 MiB)

All 266 tensors are stored in BF16 in `vision_1214.ds41` (`DS41PACK` v1, 64 KiB O_DIRECT aligned,
256 B per-tensor aligned, per-tensor SHA-256 verified, resident on rank 0 only):

1. **Patch embedding (2 tensors, shard #01)**:
   - `vision.patch_embed.proj.weight`: `BF16 [1024, 588]`
   - `vision.patch_embed.proj.bias`: `BF16 [1024]`
2. **32 ViT blocks (256 tensors, co-sharded in shards #03..#34 alongside `layers.0..31`)**:
   - `vision.blocks.{i}.norm1.weight`: `BF16 [1024]`
   - `vision.blocks.{i}.attn.wqkv.weight`: `BF16 [3072, 1024]`
   - `vision.blocks.{i}.attn.wqkv.bias`: `BF16 [3072]`
   - `vision.blocks.{i}.attn.wo.weight`: `BF16 [1024, 1024]`
   - `vision.blocks.{i}.attn.wo.bias`: `BF16 [1024]`
   - `vision.blocks.{i}.norm2.weight`: `BF16 [1024]`
   - `vision.blocks.{i}.mlp.w1.weight`: `BF16 [5632, 1024]` (no bias; `gate || up`)
   - `vision.blocks.{i}.mlp.w2.weight`: `BF16 [1024, 2816]` (no bias)
3. **Final ViT norm (1 tensor, shard #01)**:
   - `vision.norm.weight`: `BF16 [1024]`
4. **3x3 Aligner projector (4 tensors, shard #01)**:
   - `aligner.w1.weight`: `BF16 [5120, 9216]`
   - `aligner.w1.bias`: `BF16 [5120]`
   - `aligner.w2.weight`: `BF16 [5120, 5120]`
   - `aligner.w2.bias`: `BF16 [5120]`
5. **Learned span delimiter embeddings (3 tensors, shard #02)**:
   - `image_start`: `BF16 [5120]`
   - `image_newline`: `BF16 [5120]`
   - `image_end`: `BF16 [5120]`

Total parameter count: `485,268,480` BF16 elements = `970,536,960` bytes (`~925.58 MiB`, `< 1 GiB` VRAM on rank 0).

Under TP4 sharding (`DS41_VISION_TP=1`, or packed with `pack/pack_model_1214.py --shard-vision`), every sharded dimension divides evenly by `4` with zero padding:

| Tensor | Policy | Replicated Shape | TP4 Per-Rank Shape |
| :--- | :--- | :--- | :--- |
| `vision.blocks.{i}.attn.wqkv.{weight,bias}` | `row3` (Q/K/V) | `[3072, 1024]` / `[3072]` | `[768, 1024]` / `[768]` (4 heads/rank) |
| `vision.blocks.{i}.attn.wo.weight` | `col` | `[1024, 1024]` | `[1024, 256]` |
| `vision.blocks.{i}.mlp.w1.weight` | `row2` (gate/up) | `[5632, 1024]` | `[1408, 1024]` (704 inter/rank) |
| `vision.blocks.{i}.mlp.w2.weight` | `col` | `[1024, 2816]` | `[1024, 704]` |
| `aligner.w1.{weight,bias}` | `row` | `[5120, 9216]` / `[5120]` | `[1280, 9216]` / `[1280]` |
| `aligner.w2.weight` | `col` | `[5120, 5120]` | `[5120, 1280]` |
| `patch_embed`, `norm*`, `wo.bias`, `aligner.w2.bias`, `image_*` | `rep` | unchanged | unchanged (`1.38 MiB`) |

Sharded per-rank weight size: `243,718,656` bytes (`~232.43 MiB`, saving `693.15 MiB`/rank = `2.71 GiB` cluster-wide). On existing replicated packs, `DS41_VISION_TP=1` binds each rank's slice zero-copy via strided leading dimensions (`0.00 MiB` extra weight RAM).

### Three ranks

None of these dimensions divides by `3`:

| Dimension | Size | mod 3 | mod 4 | Best uneven split |
| :--- | ---: | ---: | ---: | :--- |
| Attention heads (Q/K/V channels) | `16` (`1024`) | `1` | `0` | `6/5/5` heads (`384/320/320`) |
| MLP intermediate | `2816` | `2` | `0` | `960/960/896` (blocks of 64) |
| Aligner intermediate | `5120` | `2` | `0` | `1728/1728/1664` (blocks of 64) |

An uneven split would be possible, but it is not worth it. Rank 0 would keep 6 of 16 heads, so the attention gets at most `2.67x` faster. Each image also needs 65 FP32 AllReduces (two per layer and one in the aligner). For a `54x54` grid that is about `735 MiB` per image, and with three ranks this sum runs on the host. So `DS41_VISION_TP=1` and `--shard-vision` need four ranks. Three ranks share work by whole images instead: [`DS41_VISION_DP=1`](vision.md#several-images-at-once-on-three-or-four-nodes-ds41_vision_dp1), which exchanges nothing while the ranks encode.

## 3. Exact Forward Math

1. **Image preprocessing** (Rust frontend, `front/src/vision.rs`):
   - Decode base64 PNG/JPEG via bounded-memory `stb_image.h` (`STBI_ONLY_PNG`, `STBI_ONLY_JPEG`), and WebP via a vendored single-file libwebp 1.6.0 amalgamation (`front/img/vendor/webpdec.h`, decode + demux only, threads/SIMD/file I/O disabled) behind the same bounded-memory allocator. Animated files decode their first composited frame; alpha is dropped, as in `convert('RGB')`.
   - Compute `(n_llm_h, n_llm_w, best_h, best_w) = plan_image_grid(width, height)`:
     - Upscale proportionally if `0 < w * h < 295936`.
     - Ceil to multiples of `p = 14`; shrink via `solve_resize_ratio` if `n_llm_h * (n_llm_w + 1) + 2 > 1024`.
   - Aspect-preserving resize + center pad with RGB `(127, 127, 127)` to `(best_w, best_h)`.
   - Normalize `x = (rgb / 255.0 - 0.5) / 0.5` into `[-1, 1]`, pack patches `[n_vit_h * n_vit_w, 3, 14, 14]`.
2. **ViT Encoder** (CUDA rank 0, `vision/ds41_vision_kernels.cu`):
   - `x = cast_bf16(patches) @ proj.weight^T + proj.bias` -> `[L, 1024]`, `L = n_vit_h * n_vit_w`.
   - **Split-half 2D RoPE** (`rope_dim = 32`, `theta = 10000`):
     - `inv_freq[k] = 1 / 10000^(2k/32)` for `k in 0..15`.
     - `freqs[p, 0..15] = r * inv_freq`, `freqs[p, 16..31] = c * inv_freq`.
     - `apply_rotary(x)`: `x1 = x[..., 0..31]`, `x2 = x[..., 32..63]`,
       `out = [x1*cos - x2*sin, x2*cos + x1*sin]` in FP32, cast back to BF16.
   - **32 pre-norm blocks**:
     - `q, k, v = split3(RMSNorm(x, norm1, 1e-6) @ wqkv^T + wqkv.bias)` -> `[16, L, 64]`.
     - Bidirectional non-causal FlashAttention-2 (`scale = 1/sqrt(64) = 0.125`, FP32 softmax).
     - `x += attn_out @ wo^T + wo.bias`.
     - `gate, up = split2(RMSNorm(x, norm2, 1e-6) @ w1^T)`; `x += (silu(gate) * up) @ w2^T`.
   - `x = RMSNorm(x, vision.norm, 1e-6)`.
3. **3x3 Aligner + Span Assembly**:
   - Right/bottom zero-pad `[n_vit_h, n_vit_w, 1024]` to multiples of `r = 3`.
   - `F.unfold(kernel=3, stride=3)` -> `[n_llm_h * n_llm_w, 9216]` with feature order `(c, dr, dc)`.
   - `embeds = GELU_erf(unfolded @ w1^T + w1.bias) @ w2^T + w2.bias` -> `[n_llm_h * n_llm_w, 5120]` BF16.
   - Assemble full span of length `S = n_llm_h * (n_llm_w + 1) + 2`:
     `[image_start] + ([embed_row] * n_llm_w + [image_newline]) * n_llm_h + [image_end]`.
4. **LLM Prefill Injection & 0-ULP Text-Only Invariant**:
   - Each image placeholder in the prompt expands to `S` copies of token id `129264` (`<｜deepseek_image｜>`).
   - After `rt_embed_mhc_init_kernel`, ONLY when `vision_inject && vision_inject->num_embeds > 0`,
     `rt_vision_inject_mhc_kernel` overwrites matched image-span rows in `d_h4_a_` across all 4 mHC streams.
   - Optional `layers.{L}.ffn.gate.bias_vl` is bound when present in `rank{r}.ds41` and selected for
     image-span rows during VL prefill.
   - Text-only requests (`num_images == 0`) bypass all vision paths (`ds41_engine_submit`, zero extra kernels,
     zero extra bytes on `CmdForward`, bit-identical 0-ULP parity with v0.6.0).
