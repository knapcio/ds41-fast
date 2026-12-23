#pragma once
// ============================================================================
// include/ds41_vision_tp.hpp — Tensor-Parallel (TP4) Native Vision Geometry,
//                              Sharded Weight Layout, Wire Header & Agreement
//
// Zero-CUDA header (host-testable on macOS and Linux).
//
// Splits DeepSeek-V4.1-Flash-1214's 32-layer ViT + 3x3 Aligner across all 4
// TP ranks (column-parallel wqkv/mlp.w1/aligner.w1, row-parallel wo/mlp.w2/
// aligner.w2 with canonical 4-rank FP32 AllReduce):
//   - Works ZERO-COPY on existing v0.6.0+ replicated rank{r}.ds41 packs
//     (0.00 MiB extra weight RAM, no repacking required) via `DS41_VISION_TP=1`.
//   - Auto-activates on `--shard-vision` packed rank{r}.ds41 packs, cutting
//     per-rank vision weights from 925.58 MiB -> 232.43 MiB (-693.15 MiB/rank,
//     -2.71 GiB cluster-wide).
//   - Shrinks worst-case encoder workspace + patch stage from 211.30 MiB on
//     rank 0 to 86.58 MiB per rank via lifetime-aliased scratch.
//   - Text-only requests execute zero extra kernels and zero extra collectives;
//     `DS41_VISION_TP=0` on replicated packs leaves startup agreement unchanged.
// ============================================================================

#include "ds41_config.h"
#include "ds41_tp_policy.hpp"
#include "ds41_vision_inject.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>

namespace ds41::vision_tp {

inline constexpr bool     kDefaultVisionTp          = false;
inline constexpr uint32_t kVisionTpWorldSize        = 4u;
inline constexpr uint32_t kVisionTpEncodeMagic      = 0x56545031u; // "VTP1"
inline constexpr uint32_t kVisionEncodeFlagNone     = 0u;
inline constexpr uint32_t kVisionEncodeFlagRoce     = 1u << 0; // BF16 patches travel via ring_bcast_root0_bytes
inline constexpr uint32_t kVisionEncodeValidFlags   = kVisionEncodeFlagRoce;

// Exact TP4 sharding divisibility invariants for DeepSeek-V4.1-Flash-1214 Vision.
static_assert(ds41::vision::kVisionNumHeads % kVisionTpWorldSize == 0u,
              "ViT num_heads (16) must divide evenly by TP4");
static_assert(ds41::vision::kVisionMlpInter % kVisionTpWorldSize == 0u,
              "ViT mlp_inter (2816) must divide evenly by TP4");
static_assert(ds41::vision::kVisionTextHidden % kVisionTpWorldSize == 0u,
              "Aligner text_hidden (5120) must divide evenly by TP4");
static_assert(((ds41::vision::kVisionNumHeads / kVisionTpWorldSize) * ds41::vision::kVisionHeadDim) % 64u == 0u,
              "TP4 local QKV dim (256) must be 64-element aligned");
static_assert((ds41::vision::kVisionMlpInter / kVisionTpWorldSize) % 64u == 0u,
              "TP4 local MLP inter (704) must be 64-element aligned");
static_assert((ds41::vision::kVisionTextHidden / kVisionTpWorldSize) % 64u == 0u,
              "TP4 local aligner dim (1280) must be 64-element aligned");

// Exact BF16 byte totals for all 266 vision tensors in replicated vs TP4-sharded packs.
inline constexpr uint64_t kVisionReplicatedBytes = ds41::vision::kVisionExpectedBytes; // 970,536,960 B (925.58 MiB)
inline constexpr uint64_t kVisionShardedTp4Bytes = 243718656ULL;                       // 243,718,656 B (232.43 MiB)
static_assert(kVisionReplicatedBytes - kVisionShardedTp4Bytes == 726818304ULL,
              "TP4 vision sharding saves exactly 726,818,304 B (~693.15 MiB) per rank");

// Strict opt-in parser matching ds41-fast convention: only literal "1" enables.
inline bool vision_tp_enabled_from_str(const char* val) noexcept {
    if (!val || val[0] == '\0') return kDefaultVisionTp;
    return std::strcmp(val, "1") == 0;
}

inline bool env_vision_tp() noexcept {
    return vision_tp_enabled_from_str(std::getenv("DS41_VISION_TP"));
}

// Effective TP4 vision activation:
//   - four ranks && (env_requested || pack_is_sharded) -> active (true)
//   - pack_is_sharded at another world size            -> invalid (caller must fail closed)
//   - otherwise                                        -> legacy rank-0 vision (false)
inline constexpr bool effective_vision_tp(
    bool env_requested,
    bool pack_is_sharded,
    uint32_t world_size
) noexcept {
    return ds41::tp::tp_feature_policy(static_cast<int>(world_size)).vision_tp && (env_requested || pack_is_sharded);
}

// An explicit DS41_VISION_TP=1 at world_size 3 stops the start. One and two ranks keep rank-0 vision.
inline constexpr bool vision_tp_request_rejected(bool env_requested, uint32_t world_size) noexcept {
    return ds41::tp::request_rejected(env_requested, &ds41::tp::TpFeaturePolicy::vision_tp, static_cast<int>(world_size));
}

enum class VisionWeightLayout : uint32_t {
    None       = 0u, // Vision tensors missing or invalid
    Replicated = 1u, // Full 266 BF16 tensors (925.58 MiB; existing v0.6.0+ packs)
    ShardedTp4 = 2u, // TP4-sharded 266 BF16 tensors (232.43 MiB/rank; --shard-vision packs)
};

// Sharding rule for each of the 266 vision tensors.
enum class VisionTensorShardKind : uint8_t {
    Replicated = 0u, // Unsharded on every rank
    Row        = 1u, // Column-parallel shard along dim 0 (1 part): aligner.w1.{weight,bias}
    Row2       = 2u, // Column-parallel 2-part shard along dim 0 (gate || up): mlp.w1.weight
    Row3       = 3u, // Column-parallel 3-part shard along dim 0 (Q || K || V): attn.wqkv.{weight,bias}
    Col        = 4u, // Row-parallel shard along dim 1: attn.wo.weight, mlp.w2.weight, aligner.w2.weight
};

struct VisionTpGeometry {
    uint32_t tp_rank           = 0u;
    uint32_t tp_size           = 1u;
    uint32_t local_heads       = ds41::vision::kVisionNumHeads;
    uint32_t local_qkv_dim     = ds41::vision::kVisionHidden;
    uint32_t local_mlp_inter   = ds41::vision::kVisionMlpInter;
    uint32_t local_aligner_dim = ds41::vision::kVisionTextHidden;

    constexpr bool is_sharded() const noexcept { return tp_size > 1u; }
    constexpr bool valid() const noexcept {
        return (tp_size == 1u || tp_size == kVisionTpWorldSize) &&
               tp_rank < tp_size &&
               local_heads == ds41::vision::kVisionNumHeads / tp_size &&
               local_qkv_dim == local_heads * ds41::vision::kVisionHeadDim &&
               local_mlp_inter == ds41::vision::kVisionMlpInter / tp_size &&
               local_aligner_dim == ds41::vision::kVisionTextHidden / tp_size;
    }
};

inline constexpr bool make_vision_tp_geometry(
    uint32_t tp_rank,
    uint32_t tp_size,
    VisionTpGeometry& out
) noexcept {
    if ((tp_size != 1u && tp_size != kVisionTpWorldSize) || tp_rank >= tp_size) {
        out = VisionTpGeometry{};
        return false;
    }
    out.tp_rank           = tp_rank;
    out.tp_size           = tp_size;
    out.local_heads       = ds41::vision::kVisionNumHeads / tp_size;
    out.local_qkv_dim     = out.local_heads * ds41::vision::kVisionHeadDim;
    out.local_mlp_inter   = ds41::vision::kVisionMlpInter / tp_size;
    out.local_aligner_dim = ds41::vision::kVisionTextHidden / tp_size;
    return true;
}

// Geometry for the TP encoder entry points, which accept TP4 weights only. Full TP1 weights are valid for
// VisionWeights1214, but the TP scratch layout is sized for quarter-width activations: at 6x6 a TP1 SwiGLU
// would write 36 * 2816 values into an h_buf of 36 * 1024.
inline bool make_vision_tp4_encode_geometry(
    uint32_t tp_rank,
    uint32_t tp_size,
    VisionTpGeometry& out,
    std::string* err_out = nullptr
) {
    if (tp_size == kVisionTpWorldSize && make_vision_tp_geometry(tp_rank, tp_size, out)) return true;
    out = VisionTpGeometry{};
    if (err_out) {
        *err_out = "TP vision encoder needs TP4 weights (tp_rank=" + std::to_string(tp_rank) +
                   " tp_size=" + std::to_string(tp_size) + ")";
    }
    return false;
}

inline constexpr size_t align256_sz(size_t v) noexcept {
    return (v + 255u) & ~size_t(255u);
}

// Host-testable exact TP workspace sizing (matches VisionEncoder1214::encode_image_tp4).
// Uses disjoint lifetime aliasing: `ar_f32` aliases `big_buf + aux_buf` because
// QKV/MLP-W1/Aligner-W1 activations are dead during every row-parallel GEMM + AllReduce.
struct VisionTpWorkspaceLayout {
    size_t x_bytes       = 0u;
    size_t h_bytes       = 0u;
    size_t big_bytes     = 0u;
    size_t qkv_one_bytes = 0u;
    size_t aux_bytes     = 0u;
    size_t ar_f32_bytes  = 0u;
    size_t scratch_bytes = 0u; // max(big_bytes + aux_bytes, ar_f32_bytes)
    size_t rope_bytes    = 0u; // per table (cos and sin each take rope_bytes)
    size_t total_bytes   = 0u;
};

inline VisionTpWorkspaceLayout compute_tp_workspace_layout(
    uint32_t n_vit_h,
    uint32_t n_vit_w,
    const VisionTpGeometry& geom
) noexcept {
    VisionTpWorkspaceLayout lo{};
    const size_t L = static_cast<size_t>(n_vit_h) * static_cast<size_t>(n_vit_w);
    const size_t N = static_cast<size_t>(ds41::vision::ceil_div_u32(n_vit_h, ds41::vision::kVisionDownsampleRatio)) *
                     static_cast<size_t>(ds41::vision::ceil_div_u32(n_vit_w, ds41::vision::kVisionDownsampleRatio));
    lo.x_bytes = align256_sz(L * static_cast<size_t>(ds41::vision::kVisionHidden) * 2u);
    lo.h_bytes = align256_sz(std::max<size_t>({
        L * static_cast<size_t>(ds41::vision::kVisionHidden) * 2u,
        L * static_cast<size_t>(ds41::vision::kVisionPatchDim) * 2u,
        N * static_cast<size_t>(ds41::vision::kVisionTextHidden) * 2u,
    }));
    const size_t big_elems = std::max<size_t>({
        L * (2u * static_cast<size_t>(geom.local_mlp_inter)),
        L * (3u * static_cast<size_t>(geom.local_qkv_dim)),
        N * static_cast<size_t>(ds41::vision::kVisionAlignerInDim),
    });
    lo.big_bytes     = align256_sz(big_elems * 2u);
    lo.qkv_one_bytes = align256_sz(L * static_cast<size_t>(geom.local_qkv_dim) * 2u);
    lo.aux_bytes     = align256_sz(std::max<size_t>({
        3u * lo.qkv_one_bytes,
        L * static_cast<size_t>(geom.local_mlp_inter) * 2u,
        N * static_cast<size_t>(geom.local_aligner_dim) * 2u,
    }));
    lo.ar_f32_bytes  = align256_sz(std::max<size_t>(
        L * static_cast<size_t>(ds41::vision::kVisionHidden),
        N * static_cast<size_t>(ds41::vision::kVisionTextHidden)) * sizeof(float));
    lo.scratch_bytes = std::max<size_t>(lo.big_bytes + lo.aux_bytes, lo.ar_f32_bytes);
    lo.rope_bytes    = align256_sz(L * static_cast<size_t>(ds41::vision::kVisionRopeDim) * sizeof(float));
    lo.total_bytes   = lo.x_bytes + lo.h_bytes + lo.scratch_bytes + 2u * lo.rope_bytes;
    return lo;
}

inline constexpr size_t max_patch_stage_bf16_bytes() noexcept {
    // Worst-case valid grid over all num_span_tokens <= 1024: (3, 3063) -> L = 9189 patches
    return static_cast<size_t>(3u) * static_cast<size_t>(3063u) *
           static_cast<size_t>(ds41::vision::kVisionPatchDim) * sizeof(uint16_t);
}

// 24-byte POD header carried inside StepCmdOp::CMD_VISION_ENCODE.
// Rank 0 converts FP32 patches -> BF16 (exact RNE) once before broadcasting,
// halving patch transfer volume relative to FP32.
struct WireVisionEncodeHeader {
    uint32_t magic       = kVisionTpEncodeMagic;
    uint32_t encode_seq  = 0u;
    uint32_t n_vit_h     = 0u;
    uint32_t n_vit_w     = 0u;
    uint32_t patch_bytes = 0u;
    uint32_t flags       = kVisionEncodeFlagNone;
};
static_assert(sizeof(WireVisionEncodeHeader) == 24u, "WireVisionEncodeHeader must be 24 bytes");
static_assert(std::is_trivially_copyable<WireVisionEncodeHeader>::value,
              "WireVisionEncodeHeader must be trivially copyable");

inline bool validate_wire_vision_encode_header(
    const WireVisionEncodeHeader& h,
    std::string* err_out = nullptr
) noexcept {
    if (h.magic != kVisionTpEncodeMagic) {
        if (err_out) *err_out = "bad WireVisionEncodeHeader magic";
        return false;
    }
    if (h.encode_seq == 0u) {
        if (err_out) *err_out = "encode_seq must be non-zero";
        return false;
    }
    if ((h.flags & ~kVisionEncodeValidFlags) != 0u) {
        if (err_out) *err_out = "unknown reserved WireVisionEncodeHeader flags";
        return false;
    }
    if (h.n_vit_h == 0u || h.n_vit_w == 0u ||
        h.n_vit_h > ds41::vision::kVisionMaxVitDim || h.n_vit_w > ds41::vision::kVisionMaxVitDim) {
        if (err_out) *err_out = "invalid ViT grid dimensions in CMD_VISION_ENCODE";
        return false;
    }
    const uint64_t patches = static_cast<uint64_t>(h.n_vit_h) * static_cast<uint64_t>(h.n_vit_w);
    if (patches == 0ULL || patches > ds41::vision::kVisionMaxPatches) {
        if (err_out) *err_out = "patch count exceeds kVisionMaxPatches in CMD_VISION_ENCODE";
        return false;
    }
    const uint32_t n_llm_h = ds41::vision::ceil_div_u32(h.n_vit_h, ds41::vision::kVisionDownsampleRatio);
    const uint32_t n_llm_w = ds41::vision::ceil_div_u32(h.n_vit_w, ds41::vision::kVisionDownsampleRatio);
    if (ds41::vision::num_image_tokens(n_llm_h, n_llm_w) > ds41::vision::kVisionMaxTokens) {
        if (err_out) *err_out = "span token count exceeds kVisionMaxTokens in CMD_VISION_ENCODE";
        return false;
    }
    const uint64_t expected_bytes = patches * static_cast<uint64_t>(ds41::vision::kVisionPatchDim) * sizeof(uint16_t);
    if (static_cast<uint64_t>(h.patch_bytes) != expected_bytes) {
        if (err_out) *err_out = "patch_bytes mismatch in CMD_VISION_ENCODE";
        return false;
    }
    return true;
}

// 24-byte POD completion report, worker -> rank 0 over the TCP ctrl socket, once per CMD_VISION_ENCODE.
// `ok == 1` means that the worker's stream has synchronized and its ring shows no fault. A worker can fail
// after its last AllReduce contribution, when rank 0 already has everything it needs to finish, so rank 0
// publishes no image before it holds this from every worker.
inline constexpr uint32_t kVisionTpAckMagic = 0x56544131u; // "VTA1"
struct WireVisionEncodeAck {
    uint32_t magic      = kVisionTpAckMagic;
    uint32_t rank       = 0u;
    uint32_t encode_seq = 0u;
    uint32_t n_vit_h    = 0u;
    uint32_t n_vit_w    = 0u;
    uint32_t ok         = 0u;
};
static_assert(sizeof(WireVisionEncodeAck) == 24u, "WireVisionEncodeAck must be 24 bytes");
static_assert(std::is_trivially_copyable<WireVisionEncodeAck>::value,
              "WireVisionEncodeAck must be trivially copyable");

inline WireVisionEncodeAck make_wire_vision_encode_ack(
    const WireVisionEncodeHeader& h,
    uint32_t rank,
    bool ok
) noexcept {
    WireVisionEncodeAck a{};
    a.rank       = rank;
    a.encode_seq = h.encode_seq;
    a.n_vit_h    = h.n_vit_h;
    a.n_vit_w    = h.n_vit_w;
    a.ok         = ok ? 1u : 0u;
    return a;
}

inline bool validate_wire_vision_encode_ack(
    const WireVisionEncodeAck& a,
    uint32_t expected_rank,
    uint32_t encode_seq,
    uint32_t n_vit_h,
    uint32_t n_vit_w,
    std::string* err_out = nullptr
) {
    const char* why = nullptr;
    if (a.magic != kVisionTpAckMagic)                        why = "bad acknowledgment magic";
    else if (a.rank != expected_rank)                        why = "acknowledgment from another rank";
    else if (encode_seq == 0u || a.encode_seq != encode_seq) why = "acknowledgment for another encode_seq";
    else if (a.n_vit_h != n_vit_h || a.n_vit_w != n_vit_w)   why = "acknowledgment for another grid";
    else if (a.ok != 1u)                                     why = "worker reported a failed encode";
    if (!why) return true;
    if (err_out) *err_out = "rank " + std::to_string(expected_rank) + ": " + why;
    return false;
}

// Rank 0: true only when all three workers acknowledged this image. `recv_ack(rank, ack)` receives one report
// and returns false on timeout or disconnect. Stops at the first failure; the caller must abort the mesh then,
// because later reports may still be on the wire.
template <typename RecvAckFn>
bool collect_vision_encode_acks(
    uint32_t world_size,
    uint32_t encode_seq,
    uint32_t n_vit_h,
    uint32_t n_vit_w,
    RecvAckFn&& recv_ack,
    std::string* err_out = nullptr
) {
    if (world_size != kVisionTpWorldSize) {
        if (err_out) *err_out = "world_size=" + std::to_string(world_size) + " is not TP4";
        return false;
    }
    for (uint32_t r = 1u; r < world_size; ++r) {
        WireVisionEncodeAck ack{};
        if (!recv_ack(r, ack)) {
            if (err_out) *err_out = "rank " + std::to_string(r) + ": no acknowledgment (timeout or disconnect)";
            return false;
        }
        if (!validate_wire_vision_encode_ack(ack, r, encode_seq, n_vit_h, n_vit_w, err_out)) return false;
    }
    return true;
}

// Startup agreement digest fold for TP4 vision.
// Leaving DS41_VISION_TP=0 on a replicated pack returns `binary_digest_u64`
// completely unchanged so existing deployments stay bit-compatible.
// The tag digit is the revision of the TP encode exchange (2: workers send WireVisionEncodeAck), so builds
// that disagree about it cannot run TP vision together.
inline uint64_t fold_vision_tp_startup_agreement(
    uint64_t binary_digest_u64,
    bool vision_tp_active,
    uint8_t tp_size,
    bool pack_sharded
) noexcept {
    if (!vision_tp_active && !pack_sharded) return binary_digest_u64;
    const uint8_t tag[7] = {
        'V', 'T', 'P', '2',
        static_cast<uint8_t>(vision_tp_active ? 1u : 0u),
        tp_size,
        static_cast<uint8_t>(pack_sharded ? 1u : 0u),
    };
    uint64_t h = binary_digest_u64;
    for (size_t i = 0u; i < sizeof(tag); ++i) {
        h ^= static_cast<uint64_t>(tag[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace ds41::vision_tp
