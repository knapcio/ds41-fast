#pragma once
// ============================================================================
// vision/ds41_vision.hpp — Clean-Room DeepSeek-V4.1-Flash-1214 Native Vision
//                          Encoder (32-Layer ViT + 3x3 Aligner + Span Builder)
//
// Resident on rank 0 (~925.6 MiB BF16 weights in a single 256B-aligned GPU slab).
// Host-safe verification API (`verify_vision_pack_host`) compiles without CUDA.
// ============================================================================

#include "../include/ds41_vision_inject.hpp"
#include "../include/ds41_vmm_loader.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

#if defined(__CUDACC__) || defined(DS41_USE_CUDART)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace ds41::vision {

struct VisionConfig1214 {
    static constexpr uint32_t kNumLayers       = kVisionLayers;          // 32
    static constexpr uint32_t kHidden          = kVisionHidden;          // 1024
    static constexpr uint32_t kNumHeads        = kVisionNumHeads;        // 16
    static constexpr uint32_t kHeadDim         = kVisionHeadDim;         // 64
    static constexpr uint32_t kRopeDim         = kVisionRopeDim;         // 32
    static constexpr float    kRopeTheta       = kVisionRopeTheta;       // 10000.0f
    static constexpr uint32_t kMlpInter        = kVisionMlpInter;        // 2816
    static constexpr uint32_t kPatchSize       = kVisionPatchSize;       // 14
    static constexpr uint32_t kPatchDim        = kVisionPatchDim;        // 588
    static constexpr uint32_t kDownsampleRatio = kVisionDownsampleRatio; // 3
    static constexpr uint32_t kAlignerInDim    = kVisionAlignerInDim;    // 9216
    static constexpr uint32_t kTextHidden      = kVisionTextHidden;      // 5120
    static constexpr uint32_t kExpectedTensors = kVisionExpectedTensors; // 266
    static constexpr uint64_t kExpectedBytes   = kVisionExpectedBytes;   // 970,536,960

    float rms_norm_eps = 1e-6f;
};

struct VisionGrid1214 {
    uint32_t n_vit_h = 0u;
    uint32_t n_vit_w = 0u;

    constexpr uint32_t num_patches() const noexcept { return n_vit_h * n_vit_w; }
    constexpr uint32_t n_llm_h() const noexcept { return ceil_div_u32(n_vit_h, VisionConfig1214::kDownsampleRatio); }
    constexpr uint32_t n_llm_w() const noexcept { return ceil_div_u32(n_vit_w, VisionConfig1214::kDownsampleRatio); }
    constexpr uint32_t num_aligner_tokens() const noexcept { return n_llm_h() * n_llm_w(); }
    constexpr uint32_t num_span_tokens() const noexcept { return num_image_tokens(n_llm_h(), n_llm_w()); }

    constexpr bool valid() const noexcept {
        return n_vit_h >= 1u && n_vit_w >= 1u &&
               n_vit_h <= kVisionMaxVitDim && n_vit_w <= kVisionMaxVitDim &&
               static_cast<uint64_t>(n_vit_h) * static_cast<uint64_t>(n_vit_w) <= kVisionMaxPatches &&
               num_span_tokens() <= kVisionMaxTokens;
    }
};

struct VisionPackSummary {
    uint32_t num_tensors       = 0u;
    uint64_t logical_bytes     = 0ULL;
    uint64_t file_bytes        = 0ULL;
    bool     cosharded_vit     = false;
    uint8_t  checkpoint_sha256[32]{};
};

// Host-side fail-closed verifier for vision_1214.ds41 (checks DS41PACK header, all 266 tensor
// names/shapes/BF16/alignment, and every per-tensor SHA-256 digest). Works without CUDA.
bool verify_vision_pack_host(
    const char* pack_path,
    VisionPackSummary* out_summary = nullptr,
    std::string* err_out = nullptr
);

// Verify that a PackVmmLoader (e.g. rank0.ds41) contains all 266 BF16 vision tensors
// with exact shapes and byte counts (host-safe, works without CUDA).
bool pack_has_all_vision_tensors(
    const ds41::pack::PackVmmLoader& loader,
    std::string* err_out = nullptr
);

// Compare a vision pack's checkpoint_sha256 against an LM pack's checkpoint_sha256.
// Synthetic test packs are rejected unless `allow_synthetic` is explicitly true.
bool verify_vision_checkpoint_match(
    const uint8_t vision_ckpt_sha256[32],
    const uint8_t lm_ckpt_sha256[32],
    bool allow_synthetic,
    std::string* err_out = nullptr
);

#if defined(__CUDACC__) || defined(DS41_USE_CUDART)

struct VisionBlockWeights1214 {
    const __nv_bfloat16* norm1_w = nullptr; // [1024]
    const __nv_bfloat16* wqkv_w  = nullptr; // [3072, 1024]
    const __nv_bfloat16* wqkv_b  = nullptr; // [3072]
    const __nv_bfloat16* wo_w    = nullptr; // [1024, 1024]
    const __nv_bfloat16* wo_b    = nullptr; // [1024]
    const __nv_bfloat16* norm2_w = nullptr; // [1024]
    const __nv_bfloat16* mlp_w1  = nullptr; // [5632, 1024]
    const __nv_bfloat16* mlp_w2  = nullptr; // [1024, 2816]
};

struct VisionWeights1214 {
    void*    d_slab        = nullptr; // non-null only when owned by standalone vision pack
    size_t   slab_bytes    = 0u;      // 0 when zero-copy bound from PackVmmLoader
    bool     zero_copy     = false;

    const __nv_bfloat16* patch_proj_w  = nullptr; // [1024, 588]
    const __nv_bfloat16* patch_proj_b  = nullptr; // [1024]
    VisionBlockWeights1214 blocks[VisionConfig1214::kNumLayers]{};
    const __nv_bfloat16* final_norm_w  = nullptr; // [1024]
    const __nv_bfloat16* aligner_w1_w  = nullptr; // [5120, 9216]
    const __nv_bfloat16* aligner_w1_b  = nullptr; // [5120]
    const __nv_bfloat16* aligner_w2_w  = nullptr; // [5120, 5120]
    const __nv_bfloat16* aligner_w2_b  = nullptr; // [5120]
    const __nv_bfloat16* image_start   = nullptr; // [5120]
    const __nv_bfloat16* image_newline = nullptr; // [5120]
    const __nv_bfloat16* image_end     = nullptr; // [5120]

    bool valid() const noexcept {
        if (!patch_proj_w || !patch_proj_b || !final_norm_w ||
            !aligner_w1_w || !aligner_w1_b || !aligner_w2_w || !aligner_w2_b ||
            !image_start || !image_newline || !image_end) {
            return false;
        }
        for (uint32_t i = 0u; i < VisionConfig1214::kNumLayers; ++i) {
            const auto& b = blocks[i];
            if (!b.norm1_w || !b.wqkv_w || !b.wqkv_b || !b.wo_w || !b.wo_b ||
                !b.norm2_w || !b.mlp_w1 || !b.mlp_w2) {
                return false;
            }
        }
        return true;
    }
};

// Zero-copy bind all 266 BF16 vision tensors directly from PackVmmLoader's resident slab (0 extra MiB!).
bool bind_vision_weights_from_pack(
    const ds41::pack::PackVmmLoader& loader,
    VisionWeights1214& out,
    std::string* err_out = nullptr
);

bool load_vision_pack_cuda(
    const char* pack_path,
    VisionWeights1214& out,
    cudaStream_t stream = nullptr,
    std::string* err_out = nullptr,
    const uint8_t* expected_checkpoint_sha256 = nullptr,
    bool allow_synthetic = false
);

void free_vision_weights(VisionWeights1214& w) noexcept;

class VisionEncoder1214 {
public:
    VisionEncoder1214();
    ~VisionEncoder1214();
    VisionEncoder1214(const VisionEncoder1214&) = delete;
    VisionEncoder1214& operator=(const VisionEncoder1214&) = delete;

    bool init(
        const char* pack_path,
        cudaStream_t stream = nullptr,
        std::string* err_out = nullptr,
        const uint8_t* expected_checkpoint_sha256 = nullptr,
        bool allow_synthetic = false
    );
    bool init_from_pack(const ds41::pack::PackVmmLoader& loader, std::string* err_out = nullptr);
    bool init_with_weights(const VisionWeights1214& w, std::string* err_out = nullptr);
    // Pre-allocate worst-case encoder workspace + FP32 patch stage (~211.3 MiB) BEFORE Engram sizing!
    bool reserve_max_workspace(std::string* err_out = nullptr);
    size_t reserved_workspace_bytes() const noexcept;
    void release() noexcept;

    bool is_ready() const noexcept { return weights_.valid(); }
    bool last_alloc_oom() const noexcept { return last_alloc_oom_; }
    const VisionWeights1214& weights() const noexcept { return weights_; }
    static size_t workspace_bytes(VisionGrid1214 grid) noexcept;
    static size_t max_workspace_bytes() noexcept;
    static size_t max_patch_stage_bytes() noexcept;

    // Encode normalized FP32 patches [n_vit_h * n_vit_w, 588] -> aligner features [n_llm_h * n_llm_w, 5120] BF16.
    bool encode_image(
        const float* d_patches_f32,
        VisionGrid1214 grid,
        __nv_bfloat16* d_aligner_out_bf16,
        cudaStream_t stream = nullptr,
        const VisionConfig1214& cfg = VisionConfig1214{},
        std::string* err_out = nullptr
    );

    // Encode patches and assemble the full LLM image span [n_llm_h * (n_llm_w + 1) + 2, 5120] BF16:
    //   [image_start] + ([aligner_row] * n_llm_w + [image_newline]) * n_llm_h + [image_end]
    bool encode_and_assemble_span(
        const float* d_patches_f32,
        VisionGrid1214 grid,
        __nv_bfloat16* d_span_out_bf16,
        cudaStream_t stream = nullptr,
        const VisionConfig1214& cfg = VisionConfig1214{},
        std::string* err_out = nullptr
    );

    // Host convenience wrapper: H2D patches -> encode_and_assemble_span -> optional D2H or device output.
    bool encode_span_from_host_patches(
        const float* h_patches_f32,
        VisionGrid1214 grid,
        __nv_bfloat16* d_span_out_bf16,
        cudaStream_t stream = nullptr,
        const VisionConfig1214& cfg = VisionConfig1214{},
        std::string* err_out = nullptr
    );

private:
    struct Impl;
    bool ensure_impl(std::string* err_out);
    bool ensure_workspace(VisionGrid1214 grid, std::string* err_out);

    Impl*             impl_           = nullptr;
    VisionWeights1214 weights_{};
    bool              owns_weights_   = false;
    bool              last_alloc_oom_ = false;
};

namespace kernels {

void launch_cast_f32_to_bf16(const float* src, __nv_bfloat16* dst, uint64_t n, cudaStream_t stream);
void launch_add_bias_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias, uint32_t rows, uint32_t cols, cudaStream_t stream);
void launch_add_bias_residual_bf16(__nv_bfloat16* dst, const __nv_bfloat16* x, const __nv_bfloat16* bias, uint32_t rows, uint32_t cols, cudaStream_t stream);
void launch_rope_cos_sin_2d_1214(float* cos_out, float* sin_out, uint32_t n_h, uint32_t n_w, float theta, cudaStream_t stream);
void launch_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, uint32_t rows, uint32_t width, float eps, cudaStream_t stream);
void launch_qkv_bias_split_rope_1214(
    const __nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
    const float* cos_tbl, const float* sin_tbl,
    __nv_bfloat16* q_h, __nv_bfloat16* k_h, __nv_bfloat16* v_h,
    uint32_t L, cudaStream_t stream);
void launch_flash_attn_noncausal_d64(
    const __nv_bfloat16* q_h, const __nv_bfloat16* k_h, const __nv_bfloat16* v_h,
    __nv_bfloat16* out_row_major, uint32_t L, cudaStream_t stream);
void launch_swiglu_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, uint32_t rows, uint32_t inter_dim, cudaStream_t stream);
void launch_aligner_unfold_3x3(const __nv_bfloat16* x, __nv_bfloat16* out, uint32_t n_h, uint32_t n_w, cudaStream_t stream);
void launch_gelu_erf_bias_inplace(__nv_bfloat16* x, const __nv_bfloat16* bias, uint32_t rows, uint32_t cols, cudaStream_t stream);
void launch_assemble_image_span(
    const __nv_bfloat16* aligner_rows,
    const __nv_bfloat16* image_start,
    const __nv_bfloat16* image_newline,
    const __nv_bfloat16* image_end,
    __nv_bfloat16* span_out,
    uint32_t n_llm_h, uint32_t n_llm_w, cudaStream_t stream);

} // namespace kernels

#endif // defined(__CUDACC__) || defined(DS41_USE_CUDART)

} // namespace ds41::vision
