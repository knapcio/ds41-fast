#pragma once
// ============================================================================
// vision/ds41_vision.hpp — Clean-Room DeepSeek-V4.1-Flash-1214 Native Vision
//                          Encoder (32-Layer ViT + 3x3 Aligner + Span Builder)
//
// Runs on rank 0, or on every rank with DS41_VISION_TP=1 (sliced weights) or
// DS41_VISION_DP=1 (whole images). Full weights: ~925.6 MiB BF16.
// Host-safe verification API (`verify_vision_pack_host`) compiles without CUDA.
// ============================================================================

#include "../include/ds41_vision_dp.hpp"
#include "../include/ds41_vision_inject.hpp"
#include "../include/ds41_vision_job.hpp"
#include "../include/ds41_vision_tp.hpp"
#include "../include/ds41_vision_vit_mma.hpp"
#include "../include/ds41_vmm_loader.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(DS41_USE_CUDART)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
namespace ds41::vision_offload {
class VisionNvmeOffloadManager;
}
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

// Detect whether a PackVmmLoader holds full replicated (925.58 MiB) or TP4-sharded
// (232.43 MiB) vision tensors. Fails closed (`None`) on partial or mixed layouts.
ds41::vision_tp::VisionWeightLayout detect_pack_vision_layout(
    const ds41::pack::PackVmmLoader& loader,
    std::string* err_out = nullptr
);

// Metadata-only variant that does NOT require `loader.tensor_data(e) != nullptr`
// (used when `SEC_VISION_VIT` is skipped for lazy NVMe offload at boot).
ds41::vision_tp::VisionWeightLayout detect_pack_vision_layout_metadata(
    const ds41::pack::PackVmmLoader& loader,
    std::string* err_out = nullptr
);

// Candidate paths for lazy dlopen of libcublas (used by VisionEncoder1214).
// When cuda_lib_dir (DS41_CUDA_LIB_DIR) is non-empty, strictly pin to that directory
// so vision never silently mixes a system libcublas.so with a pinned libcublasLt.so.
inline std::vector<std::string> cublas_library_candidates(const char* cuda_lib_dir) {
    if (cuda_lib_dir && cuda_lib_dir[0] != '\0') {
        std::string dir(cuda_lib_dir);
        while (!dir.empty() && dir.back() == '/') dir.pop_back();
        return {
            dir + "/libcublas.so.13",
            dir + "/libcublas.so.12",
            dir + "/libcublas.so",
        };
    }
    return {
        "libcublas.so.13",
        "libcublas.so.12",
        "libcublas.so",
        "/usr/local/cuda/lib64/libcublas.so.13",
        "/usr/local/cuda/lib64/libcublas.so.12",
        "/usr/local/cuda/lib64/libcublas.so",
    };
}

// Compare a vision pack's checkpoint_sha256 against an LM pack's checkpoint_sha256.
// Synthetic test packs are rejected unless `allow_synthetic` is explicitly true.
bool verify_vision_checkpoint_match(
    const uint8_t vision_ckpt_sha256[32],
    const uint8_t lm_ckpt_sha256[32],
    bool allow_synthetic,
    std::string* err_out = nullptr
);

#if defined(__CUDACC__) || defined(DS41_USE_CUDART)

using VisionAllReduceF32Fn = std::function<bool(float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq)>;

struct VisionBlockWeights1214 {
    const __nv_bfloat16* norm1_w = nullptr; // [1024]
    const __nv_bfloat16* wqkv_w  = nullptr; // [3 * local_qkv_dim, 1024] when contiguous
    const __nv_bfloat16* wqkv_b  = nullptr; // [3 * local_qkv_dim] when contiguous
    // Zero-copy Q/K/V part views (equal to contiguous slices when wqkv_contiguous == true;
    // point directly into rank's Q/K/V slices when bound zero-copy from a replicated pack).
    const __nv_bfloat16* wqkv_q_w = nullptr; // [local_qkv_dim, 1024]
    const __nv_bfloat16* wqkv_k_w = nullptr; // [local_qkv_dim, 1024]
    const __nv_bfloat16* wqkv_v_w = nullptr; // [local_qkv_dim, 1024]
    const __nv_bfloat16* wqkv_q_b = nullptr; // [local_qkv_dim]
    const __nv_bfloat16* wqkv_k_b = nullptr; // [local_qkv_dim]
    const __nv_bfloat16* wqkv_v_b = nullptr; // [local_qkv_dim]
    bool                 wqkv_contiguous = true;

    const __nv_bfloat16* wo_w    = nullptr; // [1024, local_qkv_dim], row stride wo_ld
    uint32_t             wo_ld   = VisionConfig1214::kHidden;
    const __nv_bfloat16* wo_b    = nullptr; // [1024]
    const __nv_bfloat16* norm2_w = nullptr; // [1024]

    const __nv_bfloat16* mlp_w1      = nullptr; // [2 * local_inter, 1024] when contiguous
    const __nv_bfloat16* mlp_w1_gate = nullptr; // [local_inter, 1024]
    const __nv_bfloat16* mlp_w1_up   = nullptr; // [local_inter, 1024]
    bool                 mlp_w1_contiguous = true;

    const __nv_bfloat16* mlp_w2    = nullptr; // [1024, local_inter], row stride mlp_w2_ld
    uint32_t             mlp_w2_ld = VisionConfig1214::kMlpInter;
};

struct VisionWeights1214 {
    void*    d_slab        = nullptr; // non-null only when owned by standalone vision pack
    size_t   slab_bytes    = 0u;      // 0 when zero-copy bound from PackVmmLoader
    bool     zero_copy     = false;
    uint32_t tp_rank       = 0u;
    uint32_t tp_size       = 1u;
    bool     pack_sharded  = false;   // true when loaded from --shard-vision pack

    const __nv_bfloat16* patch_proj_w  = nullptr; // [1024, 588]
    const __nv_bfloat16* patch_proj_b  = nullptr; // [1024]
    VisionBlockWeights1214 blocks[VisionConfig1214::kNumLayers]{};
    const __nv_bfloat16* final_norm_w  = nullptr; // [1024]
    const __nv_bfloat16* aligner_w1_w  = nullptr; // [local_aligner_dim, 9216]
    const __nv_bfloat16* aligner_w1_b  = nullptr; // [local_aligner_dim]
    const __nv_bfloat16* aligner_w2_w  = nullptr; // [5120, local_aligner_dim], row stride aligner_w2_ld
    uint32_t             aligner_w2_ld = VisionConfig1214::kTextHidden;
    const __nv_bfloat16* aligner_w2_b  = nullptr; // [5120]
    const __nv_bfloat16* image_start   = nullptr; // [5120]
    const __nv_bfloat16* image_newline = nullptr; // [5120]
    const __nv_bfloat16* image_end     = nullptr; // [5120]

    void populate_part_views() noexcept {
        ds41::vision_tp::VisionTpGeometry g{};
        if (!ds41::vision_tp::make_vision_tp_geometry(tp_rank, tp_size, g)) return;
        for (uint32_t i = 0u; i < VisionConfig1214::kNumLayers; ++i) {
            auto& b = blocks[i];
            if (b.wqkv_contiguous && b.wqkv_w && !b.wqkv_q_w) {
                const size_t qkv_step = static_cast<size_t>(g.local_qkv_dim) * VisionConfig1214::kHidden;
                b.wqkv_q_w = b.wqkv_w;
                b.wqkv_k_w = b.wqkv_w + qkv_step;
                b.wqkv_v_w = b.wqkv_w + 2u * qkv_step;
            }
            if (b.wqkv_contiguous && b.wqkv_b && !b.wqkv_q_b) {
                b.wqkv_q_b = b.wqkv_b;
                b.wqkv_k_b = b.wqkv_b + g.local_qkv_dim;
                b.wqkv_v_b = b.wqkv_b + 2u * g.local_qkv_dim;
            }
            if (b.mlp_w1_contiguous && b.mlp_w1 && !b.mlp_w1_gate) {
                const size_t mlp_step = static_cast<size_t>(g.local_mlp_inter) * VisionConfig1214::kHidden;
                b.mlp_w1_gate = b.mlp_w1;
                b.mlp_w1_up   = b.mlp_w1 + mlp_step;
            }
        }
    }

    bool valid() const noexcept {
        ds41::vision_tp::VisionTpGeometry g{};
        if (!ds41::vision_tp::make_vision_tp_geometry(tp_rank, tp_size, g)) return false;
        if (!patch_proj_w || !patch_proj_b || !final_norm_w ||
            !aligner_w1_w || !aligner_w1_b || !aligner_w2_w || !aligner_w2_b ||
            aligner_w2_ld < g.local_aligner_dim ||
            !image_start || !image_newline || !image_end) {
            return false;
        }
        for (uint32_t i = 0u; i < VisionConfig1214::kNumLayers; ++i) {
            const auto& b = blocks[i];
            const bool qkv_ok = b.wqkv_contiguous
                ? (b.wqkv_w != nullptr && b.wqkv_b != nullptr)
                : (b.wqkv_q_w && b.wqkv_k_w && b.wqkv_v_w && b.wqkv_q_b && b.wqkv_k_b && b.wqkv_v_b);
            const bool mlp_ok = b.mlp_w1_contiguous
                ? (b.mlp_w1 != nullptr)
                : (b.mlp_w1_gate != nullptr && b.mlp_w1_up != nullptr);
            if (!b.norm1_w || !qkv_ok || !b.wo_w || b.wo_ld < g.local_qkv_dim || !b.wo_b ||
                !b.norm2_w || !mlp_ok || !b.mlp_w2 || b.mlp_w2_ld < g.local_mlp_inter) {
                return false;
            }
        }
        return true;
    }
};

// Zero-copy bind all 266 BF16 vision tensors directly from PackVmmLoader's resident slab (0 extra MiB!).
// Supports both TP1 (tp_size=1) and TP4 (tp_size=4) on either replicated or --shard-vision packs.
bool bind_vision_weights_from_pack(
    const ds41::pack::PackVmmLoader& loader,
    VisionWeights1214& out,
    std::string* err_out = nullptr,
    uint32_t tp_rank = 0u,
    uint32_t tp_size = 1u
);

bool load_vision_pack_cuda(
    const char* pack_path,
    VisionWeights1214& out,
    cudaStream_t stream = nullptr,
    std::string* err_out = nullptr,
    const uint8_t* expected_checkpoint_sha256 = nullptr,
    bool allow_synthetic = false,
    uint32_t tp_rank = 0u,
    uint32_t tp_size = 1u
);

// Stream verified vision weights from a `VisionNvmeOffloadManager` straight into a
// single `cudaMalloc` slab via a bounded 16 MiB O_DIRECT bounce buffer (zero 2x spike).
bool load_vision_weights_from_offload_manager(
    ds41::vision_offload::VisionNvmeOffloadManager& mgr,
    VisionWeights1214& out,
    cudaStream_t stream = nullptr,
    std::string* err_out = nullptr,
    uint32_t tp_rank = 0u,
    uint32_t tp_size = 1u,
    bool* out_oom = nullptr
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
        bool allow_synthetic = false,
        uint32_t tp_rank = 0u,
        uint32_t tp_size = 1u
    );
    bool init_from_pack(
        const ds41::pack::PackVmmLoader& loader,
        std::string* err_out = nullptr,
        uint32_t tp_rank = 0u,
        uint32_t tp_size = 1u
    );
    bool init_from_offload_manager(
        ds41::vision_offload::VisionNvmeOffloadManager& mgr,
        cudaStream_t stream = nullptr,
        std::string* err_out = nullptr,
        uint32_t tp_rank = 0u,
        uint32_t tp_size = 1u
    );
    bool init_with_weights(const VisionWeights1214& w, std::string* err_out = nullptr);
    // Pre-allocate worst-case encoder workspace + patch stage BEFORE Engram sizing:
    //   - TP1: ~211.30 MiB (190.69 MiB ws + 20.61 MiB FP32 patch stage)
    //   - TP4: ~86.58 MiB/rank (76.28 MiB lifetime-aliased ws + 10.30 MiB BF16 patch stage)
    bool reserve_max_workspace(std::string* err_out = nullptr);
    size_t reserved_workspace_bytes() const noexcept;
    // By how much the buffers have to grow for a workspace and a patch stage of these sizes.
    size_t growth_bytes(size_t workspace, size_t patch_stage) const noexcept;
    void release() noexcept;

    bool is_ready() const noexcept { return weights_.valid(); }
    bool is_tp_sharded() const noexcept { return weights_.tp_size > 1u; }
    uint32_t tp_rank() const noexcept { return weights_.tp_rank; }
    uint32_t tp_size() const noexcept { return weights_.tp_size; }
    bool last_alloc_oom() const noexcept { return last_alloc_oom_; }
    const VisionWeights1214& weights() const noexcept { return weights_; }
    // Tensor-core ViT attention (DS41_VISION_VIT_MMA) in all encode functions, single-rank and TP. Needs no
    // workspace of its own, so it can be set before or after init. Output differs from the scalar kernel by rounding.
    void set_vit_mma(bool on) noexcept { vit_mma_ = on; }
    bool vit_mma() const noexcept { return vit_mma_; }
    static size_t workspace_bytes(VisionGrid1214 grid) noexcept;
    static size_t workspace_bytes_tp(VisionGrid1214 grid, uint32_t tp_size) noexcept;
    static size_t max_workspace_bytes() noexcept;
    static size_t max_workspace_bytes_tp(uint32_t tp_size) noexcept;
    static size_t max_patch_stage_bytes() noexcept;
    static size_t max_patch_stage_bf16_bytes() noexcept;

    // Access pre-reserved BF16 patch stage buffer on GPU (sized for max_patch_stage_bf16_bytes()
    // after reserve_max_workspace(), or dynamically grown for grid).
    __nv_bfloat16* ensure_bf16_patch_stage(VisionGrid1214 grid, std::string* err_out = nullptr);

    // BF16 patches of one image and the span they encode to, side by side in the patch stage (DS41_VISION_DP
    // workers). After reserve_max_workspace() on full weights this allocates nothing for any valid grid.
    bool ensure_bf16_patch_and_span_stage(
        VisionGrid1214 grid,
        __nv_bfloat16*& d_patches,
        __nv_bfloat16*& d_span,
        std::string* err_out = nullptr
    );

    // Encode normalized FP32 patches [n_vit_h * n_vit_w, 588] -> aligner features [n_llm_h * n_llm_w, 5120] BF16.
    bool encode_image(
        const float* d_patches_f32,
        VisionGrid1214 grid,
        __nv_bfloat16* d_aligner_out_bf16,
        cudaStream_t stream = nullptr,
        const VisionConfig1214& cfg = VisionConfig1214{},
        std::string* err_out = nullptr
    );

    // TP-sharded forward over BF16 patches [L, 588] -> aligner features [N, 5120] BF16.
    // Runs column-parallel wqkv/mlp.w1/aligner.w1 and row-parallel wo/mlp.w2/aligner.w2
    // with canonical 4-rank FP32 AllReduce (`allreduce_f32`, 65 collectives per image).
    // All `*_tp` encode functions need TP4 weights (tp_size == 4) and return false for TP1 weights.
    bool encode_image_tp(
        const __nv_bfloat16* d_patches_bf16,
        VisionGrid1214 grid,
        __nv_bfloat16* d_aligner_out_bf16,
        const VisionAllReduceF32Fn& allreduce_f32,
        uint32_t seq_base,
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

    // Same from BF16 patches. encode_and_assemble_span rounds its FP32 patches to BF16 first and then runs
    // this code, so both give the same bytes.
    bool encode_and_assemble_span_bf16(
        const __nv_bfloat16* d_patches_bf16,
        VisionGrid1214 grid,
        __nv_bfloat16* d_span_out_bf16,
        cudaStream_t stream = nullptr,
        const VisionConfig1214& cfg = VisionConfig1214{},
        std::string* err_out = nullptr
    );

    // TP-sharded span encoder from BF16 patches on GPU.
    // `d_span_out_bf16` may be nullptr on workers that only participate in TP4 collectives.
    bool encode_and_assemble_span_tp(
        const __nv_bfloat16* d_patches_bf16,
        VisionGrid1214 grid,
        __nv_bfloat16* d_span_out_bf16,
        const VisionAllReduceF32Fn& allreduce_f32,
        uint32_t seq_base,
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

    // Host convenience wrapper for TP4: H2D BF16 patches -> encode_and_assemble_span_tp.
    bool encode_span_from_host_bf16_patches_tp(
        const uint16_t* h_patches_bf16,
        VisionGrid1214 grid,
        __nv_bfloat16* d_span_out_bf16,
        const VisionAllReduceF32Fn& allreduce_f32,
        uint32_t seq_base,
        cudaStream_t stream = nullptr,
        const VisionConfig1214& cfg = VisionConfig1214{},
        std::string* err_out = nullptr
    );

    // DS41_VISION_ASYNC: the encode of encode_and_assemble_span_bf16 in resumable units, with the same bytes.
    //   begin_units; run_unit for every unit of the plan, in order; finish_units; drop_units
    // begin_units allocates only if reserve_max_workspace() did not. The other calls only queue work, and the host
    // buffers have to live until the caller has synced the stream. Between two units the caller may sync and do
    // anything else on the GPU: the state stays in the workspace, and every other encode fails until drop_units().
    // run_unit refuses a ticket that is not exactly the next unit of the open job.
    bool begin_units(uint64_t job, const ds41::vision_job::UnitPlan& plan, std::string* err_out = nullptr);
    bool run_unit(
        const ds41::vision_job::Ticket& ticket,
        const uint16_t* h_patches_bf16, // read by the first unit
        cudaStream_t stream = nullptr,
        const VisionConfig1214& cfg = VisionConfig1214{},
        std::string* err_out = nullptr
    );
    bool finish_units(uint64_t job, uint16_t* h_span_out, cudaStream_t stream = nullptr, std::string* err_out = nullptr);
    void drop_units() noexcept;
    uint64_t open_job() const noexcept; // 0 = none

private:
    struct Impl;
    bool ensure_impl(std::string* err_out);
    bool ensure_workspace(VisionGrid1214 grid, std::string* err_out);
    bool grow_patch_stage(size_t nbytes, std::string* err_out);
    // Single-rank encoder bodies. The patches are FP32 or, if d_patches_bf16 is set, BF16.
    bool encode_image_any(
        const float* d_patches_f32, const __nv_bfloat16* d_patches_bf16, VisionGrid1214 grid,
        __nv_bfloat16* d_aligner_out_bf16, cudaStream_t stream, const VisionConfig1214& cfg, std::string* err_out);
    bool encode_and_assemble_span_any(
        const float* d_patches_f32, const __nv_bfloat16* d_patches_bf16, VisionGrid1214 grid,
        __nv_bfloat16* d_span_out_bf16, cudaStream_t stream, const VisionConfig1214& cfg, std::string* err_out);

    bool encode_unit(
        const ds41::vision_job::Unit& unit, const float* d_patches_f32, const __nv_bfloat16* d_patches_bf16,
        VisionGrid1214 grid, __nv_bfloat16* d_aligner_out_bf16, cudaStream_t stream, const VisionConfig1214& cfg,
        std::string* err_out);
    __nv_bfloat16* unit_rows() const noexcept;

    Impl*             impl_           = nullptr;
    VisionWeights1214 weights_{};
    bool              owns_weights_   = false;
    bool              last_alloc_oom_ = false;
    bool              vit_mma_        = false;
};

namespace kernels {

void launch_cast_f32_to_bf16(const float* src, __nv_bfloat16* dst, uint64_t n, cudaStream_t stream);
void launch_add_bias_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias, uint32_t rows, uint32_t cols, cudaStream_t stream);
void launch_add_bias_residual_bf16(__nv_bfloat16* dst, const __nv_bfloat16* x, const __nv_bfloat16* bias, uint32_t rows, uint32_t cols, cudaStream_t stream);
void launch_add_f32_bias_residual_rmsnorm_bf16(
    __nv_bfloat16* x_inout, const float* branch_f32, const __nv_bfloat16* bias,
    const __nv_bfloat16* norm_w, __nv_bfloat16* norm_out,
    uint32_t rows, uint32_t width, float eps, cudaStream_t stream);
void launch_cast_f32_add_bias_bf16(
    const float* src_f32, const __nv_bfloat16* bias, __nv_bfloat16* dst,
    uint32_t rows, uint32_t cols, cudaStream_t stream);
void launch_rope_cos_sin_2d_1214(float* cos_out, float* sin_out, uint32_t n_h, uint32_t n_w, float theta, cudaStream_t stream);
void launch_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, uint32_t rows, uint32_t width, float eps, cudaStream_t stream);
void launch_qkv_bias_split_rope_1214(
    const __nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
    const float* cos_tbl, const float* sin_tbl,
    __nv_bfloat16* q_h, __nv_bfloat16* k_h, __nv_bfloat16* v_h,
    uint32_t L, cudaStream_t stream);
void launch_qkv_bias_split_rope_sharded(
    const __nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
    const float* cos_tbl, const float* sin_tbl,
    __nv_bfloat16* q_h, __nv_bfloat16* k_h, __nv_bfloat16* v_h,
    uint32_t L, uint32_t local_heads, cudaStream_t stream);
void launch_qkv_bias_split_rope_parts_sharded(
    const __nv_bfloat16* q_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_bias, const __nv_bfloat16* k_bias, const __nv_bfloat16* v_bias,
    const float* cos_tbl, const float* sin_tbl,
    __nv_bfloat16* q_h, __nv_bfloat16* k_h, __nv_bfloat16* v_h,
    uint32_t L, uint32_t local_heads, cudaStream_t stream);
// Writes the output rows [q_begin, q_end) only. Every row attends to all L keys, so the cuts do not change bits.
void launch_flash_attn_noncausal_d64(
    const __nv_bfloat16* q_h, const __nv_bfloat16* k_h, const __nv_bfloat16* v_h,
    __nv_bfloat16* out_row_major, uint32_t L, uint32_t q_begin, uint32_t q_end, cudaStream_t stream);
inline void launch_flash_attn_noncausal_d64(
    const __nv_bfloat16* q_h, const __nv_bfloat16* k_h, const __nv_bfloat16* v_h,
    __nv_bfloat16* out_row_major, uint32_t L, cudaStream_t stream) {
    launch_flash_attn_noncausal_d64(q_h, k_h, v_h, out_row_major, L, 0u, L, stream);
}
void launch_flash_attn_noncausal_d64_sharded(
    const __nv_bfloat16* q_h, const __nv_bfloat16* k_h, const __nv_bfloat16* v_h,
    __nv_bfloat16* out_row_major, uint32_t L, uint32_t local_heads, cudaStream_t stream);
// Tensor-core attention for 64-dim heads. Q/K/V and `out_row_major` as in launch_flash_attn_noncausal_d64_sharded
// (local_heads = 16 for the full ViT). Writes the rows `queries` of `out_row_major` [L, local_heads * 64] and no
// other; the buffers are always those of the whole sequence. Several ranges give the bytes of one launch over
// [0, L). Q, K and V must be 16-byte aligned. Returns false and launches nothing for an empty or invalid range.
[[nodiscard]] bool launch_vit_attn_mma_d64(
    const __nv_bfloat16* q_h, const __nv_bfloat16* k_h, const __nv_bfloat16* v_h,
    __nv_bfloat16* out_row_major, uint32_t L, uint32_t local_heads,
    ds41::vision_vit_mma::QueryRange queries, cudaStream_t stream);
void launch_swiglu_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, uint32_t rows, uint32_t inter_dim, cudaStream_t stream);
void launch_swiglu_split_bf16(
    const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
    uint32_t rows, uint32_t inter_dim, cudaStream_t stream);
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
