#pragma once
// ============================================================================
// include/ds41_vision_inject.hpp — Engine-side Vision Embedding Injection
//                                   Descriptor, Span Validator & Grid Planner
//
// Zero-CUDA header (host-testable on macOS and Linux).
// Guarantees 0-ULP text-only invariance: when `num_embeds == 0`, every planner
// call returns immediately with an empty plan so text-only prefill executes
// zero extra kernels and zero extra collective bytes.
// ============================================================================

#include "ds41_config.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#ifdef __CUDACC__
#define DS41_VIS_HD __host__ __device__
#else
#define DS41_VIS_HD
#endif

namespace ds41::vision {

// Exact DeepSeek-V4.1-Flash-1214 config.json vision constants
inline constexpr uint32_t kVisionLayers          = 32u;
inline constexpr uint32_t kVisionHidden          = 1024u;
inline constexpr uint32_t kVisionNumHeads        = 16u;
inline constexpr uint32_t kVisionHeadDim         = 64u;
inline constexpr uint32_t kVisionRopeDim         = 32u;
inline constexpr float    kVisionRopeTheta       = 10000.0f;
inline constexpr uint32_t kVisionMlpInter        = 2816u;
inline constexpr uint32_t kVisionPatchSize       = 14u;
inline constexpr uint32_t kVisionPatchDim        = 3u * kVisionPatchSize * kVisionPatchSize; // 588
inline constexpr uint32_t kVisionDownsampleRatio = 3u;
inline constexpr uint32_t kVisionAlignerInDim    = kVisionHidden * kVisionDownsampleRatio * kVisionDownsampleRatio; // 9216
inline constexpr uint32_t kVisionMaxTokens       = 1024u;
inline constexpr uint32_t kVisionMaxVitDim       = kVisionMaxTokens * kVisionDownsampleRatio; // 3072 (covers 1x16384..16384x1)
inline constexpr uint32_t kVisionMaxPatches      = 16384u; // actual max over all span<=1024 grids is 9189 (3x3063)
inline constexpr uint32_t kVisionMaxImagesPerReq = 32u;
inline constexpr uint32_t kVisionMaxTokensPerReq = 16384u; // matches kVisionRoceMaxRows (160 MiB BF16 <= 256 MiB slab cap)
inline constexpr uint64_t kVisionMaxOutstandingSlabBytes = 256ULL * 1024ULL * 1024ULL; // 256 MiB aggregate VL slab cap
inline constexpr uint32_t kVisionMinPixels       = 295936u; // 544 * 544
inline constexpr uint32_t kVisionTextHidden      = static_cast<uint32_t>(ds41::kHiddenSize); // 5120
inline constexpr uint32_t kVisionPlaceholderId   = static_cast<uint32_t>(ds41::kImageTokenId); // 129264
inline constexpr uint32_t kVisionExpectedTensors = 266u;
inline constexpr uint64_t kVisionExpectedBytes   = 970536960ULL; // exact 266 BF16 tensors (~925.58 MiB)

enum class ImageTokenType : int8_t {
    Text         = -1,
    ImageStart   = 0,
    Image        = 1,
    ImageNewline = 2,
    ImageEnd     = 3,
};

inline constexpr uint32_t num_image_tokens(uint32_t n_llm_h, uint32_t n_llm_w) noexcept {
    return n_llm_h * (n_llm_w + 1u) + 2u;
}

inline constexpr uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

struct ImageGridPlan {
    uint32_t n_vit_h     = 0u;
    uint32_t n_vit_w     = 0u;
    uint32_t n_llm_h     = 0u;
    uint32_t n_llm_w     = 0u;
    uint32_t best_height = 0u;
    uint32_t best_width  = 0u;
    uint32_t span_tokens = 0u;
};

// Exact clean-room port of DeepSeek-V4.1-Flash-1214 `plan_image_grid` + `safe_resize`.
inline bool plan_image_grid_1214(
    uint32_t orig_width,
    uint32_t orig_height,
    ImageGridPlan& out,
    uint32_t patch_size = kVisionPatchSize,
    uint32_t downsample_ratio = kVisionDownsampleRatio,
    uint32_t max_n_token = kVisionMaxTokens,
    uint32_t min_pixels = kVisionMinPixels
) noexcept {
    if (orig_width == 0u || orig_height == 0u || patch_size == 0u || downsample_ratio == 0u || max_n_token < 4u) {
        return false;
    }
    uint64_t w = orig_width;
    uint64_t h = orig_height;
    const uint64_t area = w * h;
    if (area > 0ULL && area < static_cast<uint64_t>(min_pixels)) {
        const double ratio = std::sqrt(static_cast<double>(min_pixels) / static_cast<double>(area));
        w = static_cast<uint64_t>(static_cast<double>(w) * ratio);
        h = static_cast<uint64_t>(static_cast<double>(h) * ratio);
        if (w == 0ULL) w = 1ULL;
        if (h == 0ULL) h = 1ULL;
    }

    uint32_t best_w = static_cast<uint32_t>(ceil_div_u32(static_cast<uint32_t>(w), patch_size) * patch_size);
    uint32_t best_h = static_cast<uint32_t>(ceil_div_u32(static_cast<uint32_t>(h), patch_size) * patch_size);

    auto llm_h_of = [&](uint32_t bh) noexcept { return ceil_div_u32(bh / patch_size, downsample_ratio); };
    auto llm_w_of = [&](uint32_t bw) noexcept { return ceil_div_u32(bw / patch_size, downsample_ratio); };

    uint32_t n_llm_h = llm_h_of(best_h);
    uint32_t n_llm_w = llm_w_of(best_w);
    if (num_image_tokens(n_llm_h, n_llm_w) > max_n_token) {
        const double r = static_cast<double>(h) / static_cast<double>(w);
        const double max_w_float = std::sqrt(static_cast<double>(max_n_token - 2u) / r + 0.25) - 0.5;
        const double max_h_float = max_w_float * r;
        const uint32_t cell = patch_size * downsample_ratio;
        if (max_w_float < 1.0) {
            best_h = ((max_n_token - 2u) / 2u) * cell;
            best_w = cell;
        } else if (max_h_float < 1.0) {
            best_h = cell;
            best_w = (max_n_token - 3u) * cell;
        } else {
            const double bw_scale = (std::floor(max_w_float) * static_cast<double>(cell)) / static_cast<double>(w);
            const double bh_scale = (std::floor(max_h_float) * static_cast<double>(cell)) / static_cast<double>(h);
            const double beta = std::min(bw_scale, bh_scale);
            const uint32_t vh = std::max<uint32_t>(1u, static_cast<uint32_t>(std::floor(static_cast<double>(h) * beta / static_cast<double>(patch_size))));
            const uint32_t vw = std::max<uint32_t>(1u, static_cast<uint32_t>(std::floor(static_cast<double>(w) * beta / static_cast<double>(patch_size))));
            best_h = vh * patch_size;
            best_w = vw * patch_size;
        }
        n_llm_h = llm_h_of(best_h);
        n_llm_w = llm_w_of(best_w);
        if (num_image_tokens(n_llm_h, n_llm_w) > max_n_token) return false;
    }

    out.best_height = best_h;
    out.best_width  = best_w;
    out.n_vit_h     = best_h / patch_size;
    out.n_vit_w     = best_w / patch_size;
    out.n_llm_h     = n_llm_h;
    out.n_llm_w     = n_llm_w;
    out.span_tokens = num_image_tokens(n_llm_h, n_llm_w);
    return out.n_vit_h > 0u && out.n_vit_w > 0u;
}

inline std::vector<ImageTokenType> build_image_token_types(uint32_t n_llm_h, uint32_t n_llm_w) {
    std::vector<ImageTokenType> out;
    out.reserve(num_image_tokens(n_llm_h, n_llm_w));
    out.push_back(ImageTokenType::ImageStart);
    for (uint32_t r = 0u; r < n_llm_h; ++r) {
        for (uint32_t c = 0u; c < n_llm_w; ++c) {
            out.push_back(ImageTokenType::Image);
        }
        out.push_back(ImageTokenType::ImageNewline);
    }
    out.push_back(ImageTokenType::ImageEnd);
    return out;
}

// Per-image span metadata submitted by frontend or caller.
struct ImageSpanMeta {
    uint32_t n_vit_h    = 0u;
    uint32_t n_vit_w    = 0u;
    uint32_t n_llm_h    = 0u;
    uint32_t n_llm_w    = 0u;
    uint32_t span_start = 0u;
    uint32_t span_len   = 0u;
};

// Fail-closed validation of all image spans against prompt_tokens.
inline bool validate_vl_image_spans(
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const ImageSpanMeta* spans,
    size_t num_spans,
    std::string* err_out = nullptr
) {
    if (num_spans == 0u) return true;
    if (!prompt_tokens || !spans) {
        if (err_out) *err_out = "null prompt_tokens or spans";
        return false;
    }
    uint64_t prev_end = 0ULL;
    uint64_t total_span_tokens = 0ULL;
    if (num_spans > kVisionMaxImagesPerReq) {
        if (err_out) *err_out = "too many image spans in request";
        return false;
    }
    for (size_t i = 0u; i < num_spans; ++i) {
        const ImageSpanMeta& s = spans[i];
        if (s.n_vit_h == 0u || s.n_vit_w == 0u ||
            s.n_vit_h > kVisionMaxVitDim || s.n_vit_w > kVisionMaxVitDim ||
            static_cast<uint64_t>(s.n_vit_h) * static_cast<uint64_t>(s.n_vit_w) > kVisionMaxPatches) {
            if (err_out) *err_out = "invalid ViT grid dimensions";
            return false;
        }
        const uint32_t exp_llm_h = ceil_div_u32(s.n_vit_h, kVisionDownsampleRatio);
        const uint32_t exp_llm_w = ceil_div_u32(s.n_vit_w, kVisionDownsampleRatio);
        if (s.n_llm_h != exp_llm_h || s.n_llm_w != exp_llm_w) {
            if (err_out) *err_out = "n_llm grid does not match ceil(n_vit / 3)";
            return false;
        }
        const uint32_t exp_len = num_image_tokens(s.n_llm_h, s.n_llm_w);
        if (exp_len > kVisionMaxTokens || s.span_len != exp_len) {
            if (err_out) *err_out = "image span_len mismatch or exceeds max_image_tokens";
            return false;
        }
        total_span_tokens += static_cast<uint64_t>(exp_len);
        if (total_span_tokens > kVisionMaxTokensPerReq) {
            if (err_out) *err_out = "total image span tokens exceeds per-request limit (16384)";
            return false;
        }
        const uint64_t st = static_cast<uint64_t>(s.span_start);
        const uint64_t en = st + static_cast<uint64_t>(s.span_len);
        if (i > 0u && st < prev_end) {
            if (err_out) *err_out = "overlapping or unsorted image spans";
            return false;
        }
        if (en > static_cast<uint64_t>(prompt_len)) {
            if (err_out) *err_out = "image span exceeds prompt_len";
            return false;
        }
        for (uint64_t pos = st; pos < en; ++pos) {
            if (prompt_tokens[pos] != static_cast<int32_t>(kVisionPlaceholderId)) {
                if (err_out) *err_out = "prompt token inside image span is not kImageTokenId (129264)";
                return false;
            }
        }
        prev_end = en;
    }
    return true;
}

// Worker-local device completion record for asynchronous RoCE Vision BF16 receives
// (separate from the registered Direct-MR ring layout). Invalidated on the runtime stream
// before chunk 0 and committed after the final chunk ONLY when the ring remains healthy;
// rt_vision_inject_mhc_kernel suppresses all reads if status != kVisionRxOk or seq mismatches.
enum VisionRxCompletionStatus : uint32_t {
    kVisionRxPending = 0u,
    kVisionRxOk      = 1u,
    kVisionRxFault   = 2u,
};

struct alignas(16) VisionRxCompletion {
    uint32_t expected_seq  = 0u;
    uint32_t completed_seq = 0u;
    uint32_t status        = kVisionRxPending;
    uint32_t reserved      = 0u;
};
static_assert(sizeof(VisionRxCompletion) == 16u, "VisionRxCompletion must be 16 bytes");
static_assert(std::is_trivially_copyable<VisionRxCompletion>::value,
              "VisionRxCompletion must be trivially copyable");

DS41_VIS_HD inline constexpr bool vision_rx_completion_valid(
    const VisionRxCompletion& rec, uint32_t expected_seq
) noexcept {
    return expected_seq != 0u &&
           rec.expected_seq == expected_seq &&
           rec.completed_seq == expected_seq &&
           rec.status == kVisionRxOk;
}

// Passed into Ds41Tp4Runtime::forward_tokens for VL prefill chunks.
// `d_embeds_bf16` is [num_embeds, 5120] BF16 on this rank's GPU.
// `h_positions` is [num_embeds] strictly ascending absolute prompt token positions.
struct VisionInjectDesc {
    const void*               d_embeds_bf16   = nullptr; // const __nv_bfloat16* [num_embeds, 5120]
    const uint32_t*           h_positions     = nullptr; // [num_embeds] strictly ascending
    uint32_t                  num_embeds      = 0u;
    uint32_t                  placeholder_id  = kVisionPlaceholderId;
    const VisionRxCompletion* d_rx_completion = nullptr; // non-null ONLY for worker RoCE receive
    uint32_t                  rx_expected_seq = 0u;      // matching vision_chunk_seq when d_rx_completion != nullptr
};

struct ChunkVisionPlan {
    std::vector<uint32_t> chunk_rows;     // batch row index m in [0, M)
    std::vector<uint32_t> embed_indices;  // index into d_embeds_bf16
    std::vector<uint8_t>  row_image_mask; // [M] 1 if image-span row, else 0 (empty if no vision rows)

    bool empty() const noexcept { return chunk_rows.empty(); }
};

inline bool chunk_needs_vision_injection(
    const VisionInjectDesc& desc,
    const int32_t* positions,
    int M
) noexcept {
    if (desc.num_embeds == 0u || M <= 0 || !positions || !desc.h_positions) return false;
    const uint32_t* end = desc.h_positions + desc.num_embeds;
    for (int m = 0; m < M; ++m) {
        if (positions[m] < 0) continue;
        const uint32_t pos = static_cast<uint32_t>(positions[m]);
        const uint32_t* it = std::lower_bound(desc.h_positions, end, pos);
        if (it != end && *it == pos) return true;
    }
    return false;
}

// Deterministic planner matching a prefill batch (token_ids[0..M), positions[0..M)) against `desc`.
// Text-only calls (`desc.num_embeds == 0`) return true immediately with an empty plan.
// Returns false on unsorted h_positions, missing d_embeds_bf16, or placeholder token mismatch.
inline bool plan_chunk_vision_injection(
    const int32_t* token_ids,
    const int32_t* positions,
    int M,
    const VisionInjectDesc& desc,
    bool require_device_ptr,
    ChunkVisionPlan& out,
    std::string* err_out = nullptr
) {
    out.chunk_rows.clear();
    out.embed_indices.clear();
    out.row_image_mask.clear();
    if (desc.num_embeds == 0u || M <= 0) return true;
    if (!token_ids || !positions || !desc.h_positions) {
        if (err_out) *err_out = "vision injection missing token_ids/positions/h_positions";
        return false;
    }
    if (require_device_ptr && !desc.d_embeds_bf16) {
        if (err_out) *err_out = "vision injection missing device embedding buffer";
        return false;
    }
    // Verify strictly ascending h_positions (fail-closed)
    for (uint32_t i = 1u; i < desc.num_embeds; ++i) {
        if (desc.h_positions[i] <= desc.h_positions[i - 1u]) {
            if (err_out) *err_out = "vision h_positions not strictly ascending";
            return false;
        }
    }

    const uint32_t* begin = desc.h_positions;
    const uint32_t* end   = desc.h_positions + desc.num_embeds;
    for (int m = 0; m < M; ++m) {
        if (positions[m] < 0) continue;
        const uint32_t pos = static_cast<uint32_t>(positions[m]);
        const uint32_t* it = std::lower_bound(begin, end, pos);
        if (it != end && *it == pos) {
            if (token_ids[m] != static_cast<int32_t>(desc.placeholder_id)) {
                if (err_out) *err_out = "token at vision position does not equal placeholder_id";
                return false;
            }
            if (out.row_image_mask.empty()) {
                out.row_image_mask.assign(static_cast<size_t>(M), 0u);
            }
            out.chunk_rows.push_back(static_cast<uint32_t>(m));
            out.embed_indices.push_back(static_cast<uint32_t>(it - begin));
            out.row_image_mask[static_cast<size_t>(m)] = 1u;
        }
    }
    return true;
}

// ============================================================================
// Exact Engram 4-gram Image Boundary Masking (DeepSeek-V4.1-Flash-1214)
// ============================================================================
// Stops n-gram lookback immediately upon encountering `kImageTokenId` (129264),
// padding that slot and ALL older lookback slots with `kEngramPadTokenId`.
// When `t0 == kImageTokenId`, all 3 lookback slots remain padded (and the GPU
// Engram gate kernel additionally masks image rows to 0 residual at L1 & L14).
template <typename PrevTokenFn>
inline void build_engram_toks4_with_image_boundary(
    int64_t t0,
    PrevTokenFn&& prev_tok_fn, // callable (int sh in 1..3) -> int64_t (or kEngramPadTokenId)
    int64_t out_t4[4],
    bool mask_vision_boundary = true
) noexcept {
    out_t4[0] = t0;
    out_t4[1] = ds41::kEngramPadTokenId;
    out_t4[2] = ds41::kEngramPadTokenId;
    out_t4[3] = ds41::kEngramPadTokenId;
    if (mask_vision_boundary && t0 == static_cast<int64_t>(ds41::kImageTokenId)) {
        return;
    }
    for (int sh = 1; sh < 4; ++sh) {
        const int64_t tv = prev_tok_fn(sh);
        if (mask_vision_boundary && tv == static_cast<int64_t>(ds41::kImageTokenId)) {
            break; // Never cross an image boundary; sh..3 remain padded!
        }
        out_t4[sh] = tv;
    }
}

// ============================================================================
// Exact `bias_vl` Router Row -> Original Chunk Mask Index Mapping (L20..L39)
// ============================================================================
// Maps router row `m in [0, M_router)` back to its exact index in the full-chunk
// `row_image_mask[0..M_orig)` across ALL prefill modes:
//   - Cyclic-4 SP (`sp_active && sp_cyclic4`):
//       orig_row = 4 * (c4_l_start(c4_trim_off, rank) + m) + rank   (3 * ... with three ranks)
//   - Contiguous / Block-SP / CED-trimmed / Terminal-MoE:
//       orig_row = c4_trim_off + activation_row + sp_ro + m
struct VisionRouterMaskMap {
    int base   = 0;
    int stride = 1;

    constexpr int orig_row(int m) const noexcept { return base + m * stride; }
};

inline constexpr int vision_c4_l_start(int trim_off, int rank, int world = 4) noexcept {
    if (world == 3) return (trim_off <= rank) ? 0 : (trim_off - rank + 2) / 3;
    return (trim_off <= rank) ? 0 : ((trim_off - rank + 3) >> 2);
}

inline constexpr VisionRouterMaskMap compute_vision_router_mask_map(
    bool sp_active,
    bool sp_cyclic4,
    int c4_trim_off,
    int activation_row,
    int sp_ro,
    int rank,
    int world = 4 // 3 or 4: ranks of the cyclic rows
) noexcept {
    if (sp_active && sp_cyclic4) {
        const int ranks = (world == 3) ? 3 : 4;
        return {ranks * vision_c4_l_start(c4_trim_off, rank, world) + rank, ranks};
    }
    return {c4_trim_off + activation_row + sp_ro, 1};
}

} // namespace ds41::vision
