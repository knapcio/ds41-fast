#pragma once

#include "ds41_config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace ds41::glp {

// ============================================================================
// Opt-in Weightless GLP (GGUF Layer Projection) Reader, Writer & CPU Reference
//
// Clean-room implementation for DeepSeek-V4.1-Flash-1214 (40 layers, H=5120).
// - Off by default (`enabled == false`, `cache_namespace_id == 0`).
// - `alpha == 0.0f` is a bit-exact 0-ULP no-op on every row.
// - Non-zero steering uses full-file SHA-256 + canonical IEEE-754 alpha bits
//   to compute a strictly non-zero prefix-cache namespace ID so GLP runs NEVER
//   collide with the stock lossless prefix cache (or with a different alpha).
// ============================================================================

inline constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF" LE
inline constexpr uint32_t kGgufVersion = 3u;
inline constexpr uint32_t kGlpMinVersion = 1u;
inline constexpr uint32_t kGlpMaxVersion = 3u;
inline constexpr uint32_t kGgmlTypeF32 = 0u;
inline constexpr int kExpectedHiddenSize = ds41::kHiddenSize; // 5120
inline constexpr int kMaxLayers = ds41::kNumLayers;           // 40
inline constexpr int kMhcStreams = 4;                         // DeepSeek-V4.1-Flash 4-stream mHC
inline constexpr double kUnitNormTolerance = 1e-3;
inline constexpr float kGlpAlphaMax = 8.0f;
inline constexpr float kGlpAlphaWarn = 4.0f;
inline constexpr uint64_t kStockCacheNamespaceId = 0ULL;
inline constexpr const char* kGlpHookPostLayer = "residual_stream_post_layer";
inline constexpr const char* kGlpHookHcFoldPreEngram = "hc_fold_pre_engram";

enum class GlpHookPoint : uint8_t {
    PostLayerResidual = 0, // "residual_stream_post_layer" (GLP v1/v2/v3): per-stream rank-1 projection on all 4 mHC streams post-FFN
    HcFoldPreEngram   = 1, // "hc_fold_pre_engram" (GLP v3): 4-stream mean-broadcast pre-Engram fold + companion Attention o_proj writer
};

struct GlpLayerDirection {
    int layer_index = -1;
    std::string tensor_name;
    double l2_norm = 0.0;
    std::vector<float> direction; // length == kExpectedHiddenSize (5120)
};

struct GlpFile {
    bool enabled = false;
    uint32_t gguf_version = 0;
    uint32_t glp_version = 0;
    std::string mode;
    std::string hook_point_str;
    GlpHookPoint hook_point = GlpHookPoint::PostLayerResidual;
    std::string base_model;
    float file_alpha = 0.0f;
    float effective_alpha = 0.0f;
    std::array<uint8_t, 32> file_sha256{};
    std::string file_sha256_hex;
    std::array<uint8_t, 32> content_sha256{};
    std::string content_sha256_hex;
    std::array<uint8_t, 32> effective_digest{};
    std::string effective_digest_hex;
    uint64_t cache_namespace_id = kStockCacheNamespaceId;
    std::string cache_namespace_tag = "stock";
    std::vector<GlpLayerDirection> layers; // sorted ascending by layer_index

    const GlpLayerDirection* find_layer(int layer_idx) const noexcept {
        for (const auto& entry : layers) {
            if (entry.layer_index == layer_idx) return &entry;
        }
        return nullptr;
    }

    bool is_noop() const noexcept {
        return !enabled || effective_alpha == 0.0f;
    }

    // True when the `hc_fold_pre_engram` fold and companion o_proj hook run (the only GLP
    // mode that DS41_GLP_FUSED changes).
    bool hc_fold_active() const noexcept {
        return enabled && effective_alpha != 0.0f && hook_point == GlpHookPoint::HcFoldPreEngram && !layers.empty();
    }
};

// Bit-exact GLP fusions (default ON; DS41_GLP_FUSED=0 turns them off). They act only on
// hc_fold_pre_engram vectors with a nonzero alpha;
// DS41_GLP_FUSED_FFN=0 or DS41_GLP_FUSED_AG=0 switches one part off again.
// Shared by the runtime and the startup agreement so both read the same values.
struct GlpFusedSwitches {
    bool ffn = false; // fused FFN->next boundary kernel + multi-CTA deferred rsqrt
    bool ag  = false; // BF16-AG attention AllReduce on hc_fold_pre_engram layers
};

inline bool glp_fused_env_on(const char* name, bool unset_value) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return unset_value;
    return std::atoi(v) != 0;
}

inline GlpFusedSwitches glp_fused_switches_from_env() noexcept {
    GlpFusedSwitches s{};
    if (!glp_fused_env_on("DS41_GLP_FUSED", true)) return s;
    s.ffn = glp_fused_env_on("DS41_GLP_FUSED_FFN", true);
    s.ag  = glp_fused_env_on("DS41_GLP_FUSED_AG", true);
    return s;
}

// Immutable process-wide snapshot, read once from the environment on first use. The runtime
// (kernel selection, AllReduce op) and the startup agreement digest both read THIS snapshot,
// so they always agree, even if the environment changes or an engine is re-created later.
// (Inline function: one static instance per shared library, i.e. one per libds41_fast.so.)
inline const GlpFusedSwitches& glp_fused_switches_snapshot() noexcept {
    static const GlpFusedSwitches snap = glp_fused_switches_from_env();
    return snap;
}

// Switches that actually change execution: both parts act only on hc_fold_pre_engram layers.
inline GlpFusedSwitches effective_glp_fused_switches(const GlpFile& glp, GlpFusedSwitches env) noexcept {
    if (!glp.hc_fold_active()) return GlpFusedSwitches{};
    return env;
}

// Dual-microbatch ping-pong prefill with an active GLP vector (DS41_PP_GLP, default OFF).
// Only `hc_fold_pre_engram` has a ping-pong implementation: both of its hooks act on single rows
// that the microbatch already owns, so they need no communication and no extra event.
// 0 restores the v0.7.9 behaviour: any steered layer in the range selects the single-batch path.
// The two paths round differently (as they do without GLP), so this switch is part of the
// startup agreement and must not change while cached prefixes are reused.
// Off until a difference between single-batch and ping-pong prefill in the four-rank test rig is
// explained. To ship it on: change this constant, the row in tests/test_shipped_defaults_host.cpp
// and docs/{tuning,glp,vision}.md.
inline constexpr bool kGlpPingpongDefault = false;
inline const bool& glp_pingpong_switch_snapshot() noexcept {
    static const bool on = glp_fused_env_on("DS41_PP_GLP", kGlpPingpongDefault);
    return on;
}

// Does a steered layer inside the ping-pong range force the single-batch prefill path?
// `layer_steered` is already false for alpha == 0, so alpha 0 always takes the stock path.
inline constexpr bool glp_layer_blocks_pingpong(
    bool layer_steered, GlpHookPoint hook, bool pingpong_switch) noexcept {
    return layer_steered && !(pingpong_switch && hook == GlpHookPoint::HcFoldPreEngram);
}

struct SyntheticGlpSpec {
    uint32_t gguf_version = kGgufVersion;
    uint32_t glp_version = 2;
    std::string mode = "project";
    std::string hook_point; // empty = omit in v1/v2, or explicit e.g. "residual_stream_post_layer" / "hc_fold_pre_engram"
    std::string base_model = "deepseek-ai/DeepSeek-V4.1-Flash-1214";
    float alpha = 1.0f;
    uint32_t alignment = 32;
    bool write_hidden_size_meta = true;
    uint32_t hidden_size_meta = static_cast<uint32_t>(kExpectedHiddenSize);
    bool auto_normalize = false;
    bool use_weightless_keys = false; // true => glp.spec_version, glp.alpha_default, direction.<L>
    bool write_content_sha256 = false;
    std::string content_sha256_override;
    bool write_layer_ids = false;
    std::string layer_ids_override;
    std::vector<std::pair<int, std::vector<float>>> layer_dirs;
};

// Self-contained FIPS 180-4 SHA-256 helpers (zero external crypto dependencies)
std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len);
std::string sha256_to_hex(const std::array<uint8_t, 32>& digest);

// Computes the effective prefix-cache namespace ID from (file_sha256_hex, effective_alpha).
// Guaranteed strictly non-zero (!= kStockCacheNamespaceId) so GLP never collides with stock.
uint64_t compute_glp_cache_namespace(
    const std::string& file_sha256_hex,
    float effective_alpha,
    std::array<uint8_t, 32>* out_effective_digest = nullptr,
    std::string* out_effective_hex = nullptr,
    std::string* out_namespace_tag = nullptr
);

// Fail-closed binary reader for GGUF v3 GLP v1/v2 steering files.
// On any validation error, resets `out` to disabled stock state and returns false.
bool load_glp_gguf(
    const std::string& path,
    GlpFile& out,
    std::string* err = nullptr,
    bool has_alpha_override = false,
    float alpha_override = 0.0f
);

// Clean synthetic GGUF v3 GLP writer for offline unit & parity testing.
bool write_synthetic_glp_gguf(
    const std::string& path,
    const SyntheticGlpSpec& spec,
    std::string* err = nullptr
);

// CPU reference rank-1 projection:
//   - If alpha == 0.0f: exact no-op (zero memory reads/writes, 0-ULP bit-exact identity).
//   - Otherwise: FP64 dot = sum(row[h] * dir[h]), then row[h] -= alpha * dot * dir[h].
void apply_glp_row_cpu(float* row, const float* dir, int H, float alpha);

// Applies `apply_glp_row_cpu` to rows [0, active_m); rows >= active_m are untouched.
void apply_glp_rows_cpu(float* x, const float* dir, int active_m, int H, float alpha);

// Exact IEEE-754 BF16 <-> FP32 round-to-nearest-even CPU reference helpers
float bf16_to_f32_cpu(uint16_t b) noexcept;
uint16_t f32_to_bf16_rn_cpu(float v) noexcept;

// BF16 CPU reference rank-1 projection (matches kernels/ds41_glp.cu BF16 kernels):
//   - alpha == 0.0f: exact 0-ULP no-op (zero memory reads/writes).
//   - residual_stream_post_layer: per-row projection (on 4-stream mHC, call on 4*M rows).
void apply_glp_row_bf16_cpu(uint16_t* row, const float* dir, int H, float alpha);
void apply_glp_rows_bf16_cpu(uint16_t* x, const float* dir, int active_m, int H, float alpha);

// BF16 CPU reference for GLP v3 `hc_fold_pre_engram` 4-stream mHC mean-broadcast projection:
//   h_mean = 0.25 * sum_{s=0..3} h4[t, s, :]
//   h4[t, s, :] <- bf16_rn(h4[t, s, :] - alpha * (h_mean . dir) * dir) for s = 0..3
//   alpha == 0.0f: exact 0-ULP no-op.
void apply_glp_mhc4_mean_bf16_cpu(uint16_t* h4, const float* dir, int active_tokens, int H, float alpha);

} // namespace ds41::glp

namespace ds41 {
using glp::GlpFile;
using glp::GlpFusedSwitches;
using glp::GlpHookPoint;
using glp::GlpLayerDirection;
using glp::SyntheticGlpSpec;
using glp::apply_glp_mhc4_mean_bf16_cpu;
using glp::apply_glp_row_bf16_cpu;
using glp::apply_glp_row_cpu;
using glp::apply_glp_rows_bf16_cpu;
using glp::apply_glp_rows_cpu;
using glp::bf16_to_f32_cpu;
using glp::f32_to_bf16_rn_cpu;
using glp::load_glp_gguf;
using glp::write_synthetic_glp_gguf;
} // namespace ds41
