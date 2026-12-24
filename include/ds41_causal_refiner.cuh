#pragma once

// ============================================================================
// Pass 15M/15Q: L2-Resident CausalDsparkRefiner (K = 1..8)
// ============================================================================
// Drops directly into ds41-fast's `launch_dspark_markov_argmax_batched`
// (D_mk = 320) with ZERO extra LM-head GEMM and ZERO extra vocab tables:
//   - Pre-loop (ONCE per DSpark block on x_norm[0..4]):
//       ctx[b, 0..4, 512] = x_norm[b, 0..4, 5120] @ w_x.T
//   - Inner causal loop (j = 0..K-1, K <= 8):
//       c_j = sum_{t=0..4} slot_mix[j, t] * ctx[b, t, :]
//       u_j = rms_norm(c_j + pos_emb[j] + e_mk @ w_mk_in.T
//                      + (e_tok @ w_tok_down.T) @ w_tok_up.T, in_norm, 1e-6)
//       [z, r] = sigmoid([u_j, h] @ gru_zr.T + gru_zr.bias)
//       n      = tanh([u_j, r * h] @ gru_n.T + gru_n.bias)
//       h      = (1 - z) * h + z * n
//       y = h
//       for l in {0, 1}:
//           yn = rms_norm(y, ff_blocks[l].norm, 1e-6)
//           y  = y + (silu(yn @ w_gate.T) * (yn @ w_up.T)) @ w_down.T
//       q_j    = bf16(gamma_mk[j] * e_mk + rms_norm(y, out_norm, 1e-6) @ w_out.T + w_out.bias)
//       bs_j   = clamp(base_scale[j] + 0.5 * tanh(y @ w_bs_gate.T + w_bs_gate.bias), 0.0, 1.5)
//       conf_j = sigmoid([y, e_mk] @ conf_proj.T + conf_proj.bias)
//
// Supports BOTH exact BF16 weights (18.24 MB total / 13.00 MB inner loop)
// and load-time per-row symmetric INT8 weights (9.15 MB total / 6.50 MB inner
// loop, L2-resident on GB10 24 MiB L2 with <= 0.0002 acc/step delta vs BF16).
// ============================================================================

#include "ds41_pack.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace ds41 {
namespace causal_refiner {

inline constexpr int   kDIn             = 5120;
inline constexpr int   kDMk             = 320;
inline constexpr int   kDState          = 512;
inline constexpr int   kDFf             = 1024;
inline constexpr int   kDTokBn          = 256;
inline constexpr int   kNFfLayers       = 2;
inline constexpr int   kNSlots          = 5;
inline constexpr int   kKMax            = 8;
inline constexpr float kRmsEps          = 1e-6f;
inline constexpr int   kNumTensors      = 29;
inline constexpr int   kNumLinearMats   = 13;

// Dtype tags directly from ds41_pack.h (DTYPE_F32 = 0, DTYPE_BF16 = 1)
inline constexpr uint32_t kDtypeF32  = ds41::pack::DTYPE_F32;
inline constexpr uint32_t kDtypeBF16 = ds41::pack::DTYPE_BF16;

enum TensorId : int {
    TID_W_X = 0,          // [512, 5120]  (linear 0)
    TID_W_MK_IN,          // [512, 320]   (linear 1)
    TID_W_TOK_DOWN,       // [256, 5120]  (linear 2)
    TID_W_TOK_UP,         // [512, 256]   (linear 3)
    TID_GRU_ZR_W,         // [1024, 1024] (linear 4)
    TID_GRU_N_W,          // [512, 1024]  (linear 5)
    TID_FF0_W_GATE,       // [1024, 512]  (linear 6)
    TID_FF0_W_UP,         // [1024, 512]  (linear 7)
    TID_FF0_W_DOWN,       // [512, 1024]  (linear 8)
    TID_FF1_W_GATE,       // [1024, 512]  (linear 9)
    TID_FF1_W_UP,         // [1024, 512]  (linear 10)
    TID_FF1_W_DOWN,       // [512, 1024]  (linear 11)
    TID_W_OUT_W,          // [320, 512]   (linear 12)
    // --- 16 small metadata / norm / bias tensors ---
    TID_SLOT_MIX,         // [8, 5]
    TID_POS_EMB,          // [8, 512]
    TID_BASE_SCALE,       // [8]
    TID_GAMMA_MK,         // [8]
    TID_LOGIT_SCALE,      // [8]
    TID_IN_NORM,          // [512]
    TID_GRU_ZR_B,         // [1024]
    TID_GRU_N_B,          // [512]
    TID_FF0_NORM,         // [512]
    TID_FF1_NORM,         // [512]
    TID_OUT_NORM,         // [512]
    TID_W_OUT_B,          // [320]
    TID_W_BS_GATE_W,      // [1, 512]
    TID_W_BS_GATE_B,      // [1]
    TID_CONF_PROJ_W,      // [1, 832]
    TID_CONF_PROJ_B,      // [1]
};

struct TensorSpec {
    TensorId    id;
    const char* suffix; // appended to "mtp.<last>.causal_refiner." or "mtp.2.causal_refiner."
    int         ndim;
    int         d0;
    int         d1;     // 1 when ndim == 1
    bool        is_quantizable_2d;
};

inline constexpr std::array<TensorSpec, kNumTensors> kTensorManifest = {{
    {TID_W_X,         "w_x.weight",              2, kDState,     kDIn,          true},
    {TID_W_MK_IN,     "w_mk_in.weight",          2, kDState,     kDMk,          true},
    {TID_W_TOK_DOWN,  "w_tok_down.weight",       2, kDTokBn,     kDIn,          true},
    {TID_W_TOK_UP,    "w_tok_up.weight",         2, kDState,     kDTokBn,       true},
    {TID_GRU_ZR_W,    "gru_zr.weight",           2, 2 * kDState, 2 * kDState,   true},
    {TID_GRU_N_W,     "gru_n.weight",            2, kDState,     2 * kDState,   true},
    {TID_FF0_W_GATE,  "ff_blocks.0.w_gate.weight", 2, kDFf,      kDState,       true},
    {TID_FF0_W_UP,    "ff_blocks.0.w_up.weight",   2, kDFf,      kDState,       true},
    {TID_FF0_W_DOWN,  "ff_blocks.0.w_down.weight", 2, kDState,   kDFf,          true},
    {TID_FF1_W_GATE,  "ff_blocks.1.w_gate.weight", 2, kDFf,      kDState,       true},
    {TID_FF1_W_UP,    "ff_blocks.1.w_up.weight",   2, kDFf,      kDState,       true},
    {TID_FF1_W_DOWN,  "ff_blocks.1.w_down.weight", 2, kDState,   kDFf,          true},
    {TID_W_OUT_W,     "w_out.weight",            2, kDMk,        kDState,       true},
    {TID_SLOT_MIX,    "slot_mix",                2, kKMax,       kNSlots,       false},
    {TID_POS_EMB,     "pos_emb",                 2, kKMax,       kDState,       false},
    {TID_BASE_SCALE,  "base_scale",              1, kKMax,       1,             false},
    {TID_GAMMA_MK,    "gamma_mk",                1, kKMax,       1,             false},
    {TID_LOGIT_SCALE, "logit_scale",             1, kKMax,       1,             false},
    {TID_IN_NORM,     "in_norm.weight",          1, kDState,     1,             false},
    {TID_GRU_ZR_B,    "gru_zr.bias",             1, 2 * kDState, 1,             false},
    {TID_GRU_N_B,     "gru_n.bias",              1, kDState,     1,             false},
    {TID_FF0_NORM,    "ff_blocks.0.norm.weight", 1, kDState,     1,             false},
    {TID_FF1_NORM,    "ff_blocks.1.norm.weight", 1, kDState,     1,             false},
    {TID_OUT_NORM,    "out_norm.weight",         1, kDState,     1,             false},
    {TID_W_OUT_B,     "w_out.bias",              1, kDMk,        1,             false},
    {TID_W_BS_GATE_W, "w_bs_gate.weight",        2, 1,           kDState,       false},
    {TID_W_BS_GATE_B, "w_bs_gate.bias",          1, 1,           1,             false},
    {TID_CONF_PROJ_W, "conf_proj.weight",        2, 1,           kDState + kDMk, false},
    {TID_CONF_PROJ_B, "conf_proj.bias",          1, 1,           1,             false},
}};

inline constexpr size_t tensor_numel(const TensorSpec& s) noexcept {
    return static_cast<size_t>(s.d0) * static_cast<size_t>(s.d1);
}

inline size_t total_param_count() noexcept {
    size_t tot = 0;
    for (const auto& s : kTensorManifest) tot += tensor_numel(s);
    return tot;
}

inline size_t inner_loop_int8_bytes() noexcept {
    size_t tot = 0;
    for (int i = 1; i < kNumLinearMats; ++i) tot += tensor_numel(kTensorManifest[static_cast<size_t>(i)]);
    return tot;
}

// ============================================================================
// Environment helpers
// ============================================================================

inline bool env_causal_refiner_enabled() noexcept {
    const char* v = std::getenv("DS41_CAUSAL_REFINER");
    if (!v || !*v) return true; // default ON when tensors are present in override pack
    return std::atoi(v) != 0;
}

// The refiner's tensors come only from an override pack (load_dspark_overrides_from_env). Whether the pack really
// has them is known after it was read.
inline bool env_may_load_refiner() noexcept {
    const auto set = [](const char* name) noexcept { const char* v = std::getenv(name); return v && *v; };
    return env_causal_refiner_enabled() && (set("DS41_DSPARK_OVERRIDE_PACK") || set("DS41_DSPARK_MARKOV_OVERRIDE"));
}

inline bool env_causal_refiner_int8() noexcept {
    const char* v = std::getenv("DS41_CAUSAL_REFINER_INT8");
    if (!v || !*v) return true; // default ON (2x less L2/DRAM traffic, <= 0.0002 acc diff)
    return std::atoi(v) != 0;
}

// Returns > 0 if DS41_CAUSAL_REFINER_LOGIT_SCALE is explicitly set to a valid finite positive float,
// else returns 0.0f (meaning: use the per-step `logit_scale[j]` stored in the pack).
inline float env_causal_refiner_logit_scale_override() noexcept {
    const char* v = std::getenv("DS41_CAUSAL_REFINER_LOGIT_SCALE");
    if (!v || !*v) return 0.0f;
    char* end = nullptr;
    const float f = std::strtof(v, &end);
    if (end == v || !std::isfinite(f) || f <= 0.0f) return 0.0f;
    return f;
}

// ============================================================================
// Exact IEEE BF16 <-> FP32 & Per-Row Symmetric INT8 Quantization (Host)
// ============================================================================

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline void raw_to_f32(const void* src, uint32_t dtype, size_t n, float* dst) noexcept {
    if (dtype == kDtypeF32) {
        std::memcpy(dst, src, n * sizeof(float));
    } else {
        const auto* b = static_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) {
            dst[i] = bf16_to_f32(b[i]);
        }
    }
}

inline void raw_to_bf16(const void* src, uint32_t dtype, size_t n, uint16_t* dst) noexcept {
    if (dtype == kDtypeBF16) {
        std::memcpy(dst, src, n * sizeof(uint16_t));
    } else {
        const auto* f = static_cast<const float*>(src);
        for (size_t i = 0; i < n; ++i) {
            dst[i] = f32_to_bf16(f[i]);
        }
    }
}

// Exact match to `quantize_refiner_int8_sim` in train_champion_135k.py:
//   amax  = max(1e-8, max_c |w[r, c]|)
//   scale = amax / 127.0
//   q     = clamp(round_to_nearest_even(w[r, c] / scale), -127, 127)
inline void quantize_row_sym_int8_from_raw(
    const void* src,
    uint32_t dtype,
    int rows,
    int cols,
    int8_t* out_q,
    float* out_scale
) noexcept {
    const bool is_f32 = (dtype == kDtypeF32);
    const auto* f_ptr = static_cast<const float*>(src);
    const auto* b_ptr = static_cast<const uint16_t*>(src);

    for (int r = 0; r < rows; ++r) {
        const size_t base = static_cast<size_t>(r) * static_cast<size_t>(cols);
        float amax = 1e-8f;
        if (is_f32) {
            for (int c = 0; c < cols; ++c) {
                const float v = std::fabs(f_ptr[base + static_cast<size_t>(c)]);
                if (v > amax) amax = v;
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                const float v = std::fabs(bf16_to_f32(b_ptr[base + static_cast<size_t>(c)]));
                if (v > amax) amax = v;
            }
        }
        const float scale = amax / 127.0f;
        out_scale[r] = scale;
        int8_t* q_row = out_q + base;
        if (is_f32) {
            for (int c = 0; c < cols; ++c) {
                const long q = std::lrintf(f_ptr[base + static_cast<size_t>(c)] / scale);
                q_row[c] = static_cast<int8_t>(std::max(-127L, std::min(127L, q)));
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                const float v = bf16_to_f32(b_ptr[base + static_cast<size_t>(c)]);
                const long q = std::lrintf(v / scale);
                q_row[c] = static_cast<int8_t>(std::max(-127L, std::min(127L, q)));
            }
        }
    }
}

inline void dequantize_row_sym_int8(
    const int8_t* q,
    const float* scale,
    int rows,
    int cols,
    float* out_f32
) noexcept {
    for (int r = 0; r < rows; ++r) {
        const float sc = scale[r];
        const size_t base = static_cast<size_t>(r) * static_cast<size_t>(cols);
        for (int c = 0; c < cols; ++c) {
            out_f32[base + static_cast<size_t>(c)] = static_cast<float>(q[base + static_cast<size_t>(c)]) * sc;
        }
    }
}

// Raw host container populated from a `.ds41` pack (or synthetic test data)
struct HostRawRefinerPack {
    std::array<std::vector<uint8_t>, kNumTensors>            raw{};
    std::array<uint32_t, kNumTensors>                        dtype{};
    std::array<std::array<uint8_t, 32>, kNumTensors>         sha256{};

    bool validate(std::string* err_out = nullptr) const {
        for (int i = 0; i < kNumTensors; ++i) {
            const auto& sp = kTensorManifest[static_cast<size_t>(i)];
            const uint32_t dt = dtype[static_cast<size_t>(i)];
            if (dt != kDtypeBF16 && dt != kDtypeF32) {
                if (err_out) *err_out = std::string("causal_refiner: invalid dtype for ") + sp.suffix;
                return false;
            }
            const size_t eb = (dt == kDtypeF32) ? 4u : 2u;
            const size_t need = tensor_numel(sp) * eb;
            if (raw[static_cast<size_t>(i)].size() != need) {
                if (err_out) *err_out = std::string("causal_refiner: byte size mismatch for ") + sp.suffix;
                return false;
            }
        }
        return true;
    }
};

// ============================================================================
// Exact Host CPU Reference Forward (FP32 / Simulated INT8) for Unit Tests
// ============================================================================

struct HostRefinerWeights {
    std::array<std::vector<float>, kNumTensors> f32{};
    std::array<std::vector<int8_t>, kNumLinearMats> i8{};
    std::array<std::vector<float>, kNumLinearMats> i8_scale{};
    bool use_int8 = false;

    bool init_from_raw(const HostRawRefinerPack& pack, bool quantize_int8, std::string* err_out = nullptr) {
        if (!pack.validate(err_out)) return false;
        use_int8 = quantize_int8;
        for (int i = 0; i < kNumTensors; ++i) {
            const auto& sp = kTensorManifest[static_cast<size_t>(i)];
            const size_t n = tensor_numel(sp);
            f32[static_cast<size_t>(i)].resize(n);
            if (quantize_int8 && sp.is_quantizable_2d) {
                i8[static_cast<size_t>(i)].resize(n);
                i8_scale[static_cast<size_t>(i)].resize(static_cast<size_t>(sp.d0));
                quantize_row_sym_int8_from_raw(
                    pack.raw[static_cast<size_t>(i)].data(), pack.dtype[static_cast<size_t>(i)],
                    sp.d0, sp.d1,
                    i8[static_cast<size_t>(i)].data(), i8_scale[static_cast<size_t>(i)].data());
                dequantize_row_sym_int8(
                    i8[static_cast<size_t>(i)].data(), i8_scale[static_cast<size_t>(i)].data(),
                    sp.d0, sp.d1, f32[static_cast<size_t>(i)].data());
            } else {
                raw_to_f32(pack.raw[static_cast<size_t>(i)].data(), pack.dtype[static_cast<size_t>(i)],
                           n, f32[static_cast<size_t>(i)].data());
            }
        }
        return true;
    }
};

namespace cpu_detail {

inline void linear_f32(
    const float* x, const float* w, const float* bias,
    float* y, int N, int K, bool add_to_y = false
) noexcept {
    for (int r = 0; r < N; ++r) {
        const float* wr = w + static_cast<size_t>(r) * static_cast<size_t>(K);
        float acc = bias ? bias[r] : 0.0f;
        for (int c = 0; c < K; ++c) {
            acc += x[c] * wr[c];
        }
        y[r] = add_to_y ? (y[r] + acc) : acc;
    }
}

inline void rms_norm_f32(const float* x, const float* w, float* y, int D) noexcept {
    float sq = 0.0f;
    for (int i = 0; i < D; ++i) sq += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(sq / static_cast<float>(D) + kRmsEps);
    for (int i = 0; i < D; ++i) y[i] = x[i] * inv * w[i];
}

inline float sigmoid_f32(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

} // namespace cpu_detail

// x_norm: [bc, 5, 5120] FP32 -> ctx: [bc, 5, 512] FP32
inline void cpu_precompute_ctx(
    const HostRefinerWeights& w,
    const float* x_norm,
    int bc,
    float* ctx_out
) noexcept {
    for (int b = 0; b < bc; ++b) {
        for (int t = 0; t < kNSlots; ++t) {
            const float* xr = x_norm + static_cast<size_t>(b * kNSlots + t) * kDIn;
            float* cr = ctx_out + static_cast<size_t>(b * kNSlots + t) * kDState;
            cpu_detail::linear_f32(xr, w.f32[TID_W_X].data(), nullptr, cr, kDState, kDIn);
        }
    }
}

// Single step j in [0..7] for batch bc:
//   ctx:     [bc, 5, 512]
//   h:       [bc, 512] (in/out; treated as 0 if j == 0)
//   e_mk:    [bc, 320] FP32
//   e_tok:   [bc, 5120] FP32
//   q_bf16:  [bc, 320] uint16_t BF16 output
//   q_f32:   [bc, 320] FP32 output (optional, nullable)
//   bs_out:  [bc] FP32 raw bs_j (NOT multiplied by logit_scale)
//   conf_out:[bc] FP32 sigmoid(conf_logit)
inline void cpu_step(
    const HostRefinerWeights& w,
    int j,
    int bc,
    const float* ctx,
    float* h_inout,
    const float* e_mk,
    const float* e_tok,
    uint16_t* q_bf16_out,
    float* q_f32_out,
    float* bs_out,
    float* conf_out
) noexcept {
    std::array<float, kDTokBn> tok_bn{};
    std::array<float, kDState> tok_up{}, mk_in{}, u_raw{}, u{}, h_prev{}, y{}, yn{};
    std::array<float, 2 * kDState> uh{}, zr{}, urh{};
    std::array<float, kDState> n_vec{};
    std::array<float, kDFf> g_vec{}, up_vec{}, ff_mid{};
    std::array<float, kDMk> dq{};

    const float* smix = w.f32[TID_SLOT_MIX].data() + j * kNSlots;
    const float* pemb = w.f32[TID_POS_EMB].data() + j * kDState;
    const float  gmk  = w.f32[TID_GAMMA_MK][static_cast<size_t>(j)];
    const float  bs0  = w.f32[TID_BASE_SCALE][static_cast<size_t>(j)];

    for (int b = 0; b < bc; ++b) {
        const float* emk = e_mk + static_cast<size_t>(b) * kDMk;
        const float* etok = e_tok + static_cast<size_t>(b) * kDIn;
        float* h_ptr = h_inout + static_cast<size_t>(b) * kDState;
        if (j == 0) {
            h_prev.fill(0.0f);
        } else {
            std::memcpy(h_prev.data(), h_ptr, kDState * sizeof(float));
        }

        // c_j + pos_emb + w_mk_in(e_mk) + w_tok_up(w_tok_down(e_tok))
        cpu_detail::linear_f32(emk, w.f32[TID_W_MK_IN].data(), nullptr, mk_in.data(), kDState, kDMk);
        cpu_detail::linear_f32(etok, w.f32[TID_W_TOK_DOWN].data(), nullptr, tok_bn.data(), kDTokBn, kDIn);
        cpu_detail::linear_f32(tok_bn.data(), w.f32[TID_W_TOK_UP].data(), nullptr, tok_up.data(), kDState, kDTokBn);

        for (int d = 0; d < kDState; ++d) {
            float c = 0.0f;
            for (int t = 0; t < kNSlots; ++t) {
                c += smix[t] * ctx[static_cast<size_t>(b * kNSlots + t) * kDState + static_cast<size_t>(d)];
            }
            u_raw[static_cast<size_t>(d)] = c + pemb[d] + mk_in[static_cast<size_t>(d)] + tok_up[static_cast<size_t>(d)];
        }
        cpu_detail::rms_norm_f32(u_raw.data(), w.f32[TID_IN_NORM].data(), u.data(), kDState);

        // GRUCell
        std::memcpy(uh.data(), u.data(), kDState * sizeof(float));
        std::memcpy(uh.data() + kDState, h_prev.data(), kDState * sizeof(float));
        cpu_detail::linear_f32(uh.data(), w.f32[TID_GRU_ZR_W].data(), w.f32[TID_GRU_ZR_B].data(),
                               zr.data(), 2 * kDState, 2 * kDState);
        std::memcpy(urh.data(), u.data(), kDState * sizeof(float));
        for (int d = 0; d < kDState; ++d) {
            const float r = cpu_detail::sigmoid_f32(zr[static_cast<size_t>(kDState + d)]);
            urh[static_cast<size_t>(kDState + d)] = r * h_prev[static_cast<size_t>(d)];
        }
        cpu_detail::linear_f32(urh.data(), w.f32[TID_GRU_N_W].data(), w.f32[TID_GRU_N_B].data(),
                               n_vec.data(), kDState, 2 * kDState);
        for (int d = 0; d < kDState; ++d) {
            const float z = cpu_detail::sigmoid_f32(zr[static_cast<size_t>(d)]);
            const float nv = std::tanh(n_vec[static_cast<size_t>(d)]);
            const float hn = (1.0f - z) * h_prev[static_cast<size_t>(d)] + z * nv;
            h_ptr[d] = hn;
            y[static_cast<size_t>(d)] = hn;
        }

        // 2x SwiGLU blocks
        const int ff_norm_id[2] = {TID_FF0_NORM, TID_FF1_NORM};
        const int ff_gate_id[2] = {TID_FF0_W_GATE, TID_FF1_W_GATE};
        const int ff_up_id[2]   = {TID_FF0_W_UP, TID_FF1_W_UP};
        const int ff_down_id[2] = {TID_FF0_W_DOWN, TID_FF1_W_DOWN};
        for (int l = 0; l < kNFfLayers; ++l) {
            cpu_detail::rms_norm_f32(y.data(), w.f32[static_cast<size_t>(ff_norm_id[l])].data(), yn.data(), kDState);
            cpu_detail::linear_f32(yn.data(), w.f32[static_cast<size_t>(ff_gate_id[l])].data(), nullptr, g_vec.data(), kDFf, kDState);
            cpu_detail::linear_f32(yn.data(), w.f32[static_cast<size_t>(ff_up_id[l])].data(), nullptr, up_vec.data(), kDFf, kDState);
            for (int i = 0; i < kDFf; ++i) {
                ff_mid[static_cast<size_t>(i)] = cpu_detail::silu_f32(g_vec[static_cast<size_t>(i)]) * up_vec[static_cast<size_t>(i)];
            }
            cpu_detail::linear_f32(ff_mid.data(), w.f32[static_cast<size_t>(ff_down_id[l])].data(), nullptr, y.data(), kDState, kDFf, true);
        }

        // Output query q_j
        cpu_detail::rms_norm_f32(y.data(), w.f32[TID_OUT_NORM].data(), yn.data(), kDState);
        cpu_detail::linear_f32(yn.data(), w.f32[TID_W_OUT_W].data(), w.f32[TID_W_OUT_B].data(), dq.data(), kDMk, kDState);
        for (int i = 0; i < kDMk; ++i) {
            const float qv = gmk * emk[i] + dq[static_cast<size_t>(i)];
            if (q_f32_out) q_f32_out[static_cast<size_t>(b) * kDMk + static_cast<size_t>(i)] = qv;
            if (q_bf16_out) q_bf16_out[static_cast<size_t>(b) * kDMk + static_cast<size_t>(i)] = f32_to_bf16(qv);
        }

        // Dynamic base_scale
        float bs_dot = w.f32[TID_W_BS_GATE_B][0];
        for (int d = 0; d < kDState; ++d) bs_dot += y[static_cast<size_t>(d)] * w.f32[TID_W_BS_GATE_W][static_cast<size_t>(d)];
        const float bs_j = std::max(0.0f, std::min(1.5f, bs0 + 0.5f * std::tanh(bs_dot)));
        if (bs_out) bs_out[b] = bs_j;

        // Confidence
        float c_dot = w.f32[TID_CONF_PROJ_B][0];
        const float* cpw = w.f32[TID_CONF_PROJ_W].data();
        for (int d = 0; d < kDState; ++d) c_dot += y[static_cast<size_t>(d)] * cpw[d];
        for (int i = 0; i < kDMk; ++i) c_dot += emk[i] * cpw[kDState + i];
        if (conf_out) conf_out[b] = cpu_detail::sigmoid_f32(c_dot);
    }
}

// ============================================================================
// GPU Device Structures, Load/Upload/Quantize & Ultra-Fast GB10 CUDA Kernels
// ============================================================================

#ifdef __CUDACC__

struct LinearMatView {
    const void*  data  = nullptr; // int8_t* when use_int8, __nv_bfloat16* when !use_int8
    const float* scale = nullptr; // [rows] FP32 when use_int8, nullptr otherwise
    int          rows  = 0;
    int          cols  = 0;
};

struct DeviceRefinerWeights {
    bool   valid     = false;
    bool   use_int8  = true;
    int    k_max     = kKMax;
    void*  d_mat_slab  = nullptr; // single contiguous 256B-aligned GPU slab for all 13 weight matrices + INT8 scales
    float* d_meta_slab = nullptr; // single contiguous GPU slab for all 16 FP32 metadata/norm/bias tensors
    size_t mat_slab_bytes  = 0;
    size_t meta_slab_bytes = 0;

    LinearMatView mats[kNumLinearMats]{};

    // Pointers into d_meta_slab
    const float* d_slot_mix    = nullptr; // [8, 5]
    const float* d_pos_emb     = nullptr; // [8, 512]
    const float* d_base_scale  = nullptr; // [8]
    const float* d_gamma_mk    = nullptr; // [8]
    const float* d_logit_scale = nullptr; // [8]
    const float* d_in_norm     = nullptr; // [512]
    const float* d_gru_zr_b    = nullptr; // [1024]
    const float* d_gru_n_b     = nullptr; // [512]
    const float* d_ff_norm[2]  = {nullptr, nullptr}; // [512] each
    const float* d_out_norm    = nullptr; // [512]
    const float* d_w_out_b     = nullptr; // [320]
    const float* d_bs_gate_w   = nullptr; // [512]
    const float* d_bs_gate_b   = nullptr; // [1]
    const float* d_conf_proj_w = nullptr; // [832]
    const float* d_conf_proj_b = nullptr; // [1]

    // Host copy of effective per-step logit_scale[0..7] (pack value or env override)
    float h_logit_scale[kKMax]{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float logit_scale_override = 0.0f;
};

struct DeviceRefinerScratch {
    int            max_slots     = 0;
    void*          d_slab        = nullptr;
    size_t         slab_bytes    = 0;

    float*         d_ctx         = nullptr; // [max_slots, 5, 512]
    float*         d_h           = nullptr; // [max_slots, 512]
    float*         d_y           = nullptr; // [max_slots, 512]
    float*         d_tok_bn      = nullptr; // [max_slots, 256]
    float*         d_u_raw       = nullptr; // [max_slots, 512]
    float*         d_u           = nullptr; // [max_slots, 512]
    float*         d_z           = nullptr; // [max_slots, 512]
    float*         d_rh          = nullptr; // [max_slots, 512]
    float*         d_ff_mid      = nullptr; // [max_slots, 1024]
    __nv_bfloat16* d_q_bf16      = nullptr; // [max_slots, 320] (256B aligned -> 16B aligned!)
    float*         d_bs_scaled   = nullptr; // [max_slots] (bs_j * logit_scale[j])
    int32_t*       d_trivial_idx = nullptr; // [max_slots] = {0, 1, ..., max_slots - 1}
};

inline size_t align_up_256(size_t n) noexcept {
    return (n + 255u) & ~size_t(255u);
}

inline void free_refiner_weights(DeviceRefinerWeights& w) noexcept {
    if (w.d_mat_slab)  { cudaFree(w.d_mat_slab);  w.d_mat_slab  = nullptr; }
    if (w.d_meta_slab) { cudaFree(w.d_meta_slab); w.d_meta_slab = nullptr; }
    w = DeviceRefinerWeights{};
}

inline void free_refiner_scratch(DeviceRefinerScratch& s) noexcept {
    if (s.d_slab) { cudaFree(s.d_slab); s.d_slab = nullptr; }
    s = DeviceRefinerScratch{};
}

inline bool alloc_refiner_scratch(DeviceRefinerScratch& s, int max_slots, std::string* err_out = nullptr) {
    free_refiner_scratch(s);
    if (max_slots <= 0) return true;
    const size_t S = static_cast<size_t>(max_slots);
    size_t off = 0;
    const size_t off_ctx     = off; off += align_up_256(S * kNSlots * kDState * sizeof(float));
    const size_t off_h       = off; off += align_up_256(S * kDState * sizeof(float));
    const size_t off_y       = off; off += align_up_256(S * kDState * sizeof(float));
    const size_t off_tok_bn  = off; off += align_up_256(S * kDTokBn * sizeof(float));
    const size_t off_u_raw   = off; off += align_up_256(S * kDState * sizeof(float));
    const size_t off_u       = off; off += align_up_256(S * kDState * sizeof(float));
    const size_t off_z       = off; off += align_up_256(S * kDState * sizeof(float));
    const size_t off_rh      = off; off += align_up_256(S * kDState * sizeof(float));
    const size_t off_ff_mid  = off; off += align_up_256(S * kDFf * sizeof(float));
    const size_t off_q_bf16  = off; off += align_up_256(S * kDMk * sizeof(__nv_bfloat16));
    const size_t off_bs      = off; off += align_up_256(S * sizeof(float));
    const size_t off_idx     = off; off += align_up_256(S * sizeof(int32_t));

    void* ptr = nullptr;
    cudaError_t ce = cudaMalloc(&ptr, off);
    if (ce != cudaSuccess) {
        if (err_out) *err_out = std::string("cudaMalloc causal_refiner scratch failed: ") + cudaGetErrorString(ce);
        return false;
    }
    ce = cudaMemset(ptr, 0, off);
    if (ce != cudaSuccess) {
        cudaFree(ptr);
        if (err_out) *err_out = std::string("cudaMemset causal_refiner scratch failed: ") + cudaGetErrorString(ce);
        return false;
    }

    auto* base = static_cast<uint8_t*>(ptr);
    s.max_slots     = max_slots;
    s.d_slab        = ptr;
    s.slab_bytes    = off;
    s.d_ctx         = reinterpret_cast<float*>(base + off_ctx);
    s.d_h           = reinterpret_cast<float*>(base + off_h);
    s.d_y           = reinterpret_cast<float*>(base + off_y);
    s.d_tok_bn      = reinterpret_cast<float*>(base + off_tok_bn);
    s.d_u_raw       = reinterpret_cast<float*>(base + off_u_raw);
    s.d_u           = reinterpret_cast<float*>(base + off_u);
    s.d_z           = reinterpret_cast<float*>(base + off_z);
    s.d_rh          = reinterpret_cast<float*>(base + off_rh);
    s.d_ff_mid      = reinterpret_cast<float*>(base + off_ff_mid);
    s.d_q_bf16      = reinterpret_cast<__nv_bfloat16*>(base + off_q_bf16);
    s.d_bs_scaled   = reinterpret_cast<float*>(base + off_bs);
    s.d_trivial_idx = reinterpret_cast<int32_t*>(base + off_idx);

    std::vector<int32_t> h_idx(S);
    for (size_t i = 0; i < S; ++i) h_idx[i] = static_cast<int32_t>(i);
    ce = cudaMemcpy(s.d_trivial_idx, h_idx.data(), S * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
        free_refiner_scratch(s);
        if (err_out) *err_out = std::string("H2D causal_refiner trivial_idx failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

// Fast GPU load-time per-row symmetric INT8 quantizer (exact match to quantize_refiner_int8_sim:
// amax = max(1e-8, max_c |w[r,c]|), scale = amax / 127.0f, q = clamp(rint(w / scale), -127, 127)).
template <int = 0>
__global__ void k_quant_row_sym_int8_bf16(
    const __nv_bfloat16* __restrict__ src,
    int8_t* __restrict__ dst_q,
    float* __restrict__ dst_scale,
    int rows,
    int cols
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* row_in = src + static_cast<size_t>(r) * cols;
    int8_t* row_out = dst_q + static_cast<size_t>(r) * cols;

    float local_max = 1e-8f;
    for (int c = tid; c < cols; c += blockDim.x) {
        const float v = fabsf(__bfloat162float(row_in[c]));
        if (v > local_max) local_max = v;
    }
    __shared__ float sm_max[256];
    sm_max[tid] = local_max;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st && sm_max[tid + st] > sm_max[tid]) sm_max[tid] = sm_max[tid + st];
        __syncthreads();
    }
    const float scale = sm_max[0] / 127.0f;
    if (tid == 0) dst_scale[r] = scale;
    for (int c = tid; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(row_in[c]);
        int qi = __float2int_rn(v / scale);
        if (qi < -127) qi = -127;
        if (qi > 127)  qi = 127;
        row_out[c] = static_cast<int8_t>(qi);
    }
}

template <int = 0>
__global__ void k_quant_row_sym_int8_f32(
    const float* __restrict__ src,
    int8_t* __restrict__ dst_q,
    float* __restrict__ dst_scale,
    int rows,
    int cols
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* row_in = src + static_cast<size_t>(r) * cols;
    int8_t* row_out = dst_q + static_cast<size_t>(r) * cols;

    float local_max = 1e-8f;
    for (int c = tid; c < cols; c += blockDim.x) {
        const float v = fabsf(row_in[c]);
        if (v > local_max) local_max = v;
    }
    __shared__ float sm_max[256];
    sm_max[tid] = local_max;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st && sm_max[tid + st] > sm_max[tid]) sm_max[tid] = sm_max[tid + st];
        __syncthreads();
    }
    const float scale = sm_max[0] / 127.0f;
    if (tid == 0) dst_scale[r] = scale;
    for (int c = tid; c < cols; c += blockDim.x) {
        const float v = row_in[c];
        int qi = __float2int_rn(v / scale);
        if (qi < -127) qi = -127;
        if (qi > 127)  qi = 127;
        row_out[c] = static_cast<int8_t>(qi);
    }
}

inline bool upload_refiner_weights(
    const HostRawRefinerPack& pack,
    bool use_int8,
    float logit_scale_override,
    DeviceRefinerWeights& out,
    std::string* err_out = nullptr
) {
    free_refiner_weights(out);
    if (!pack.validate(err_out)) return false;

    // 1. Lay out all 13 linear weight matrices (INT8 + FP32 row scales OR BF16) in ONE contiguous 256B-aligned slab
    size_t mat_off = 0;
    size_t max_raw_bytes = 0;
    std::array<size_t, kNumLinearMats> w_offs{};
    std::array<size_t, kNumLinearMats> s_offs{};
    for (int i = 0; i < kNumLinearMats; ++i) {
        const auto& sp = kTensorManifest[static_cast<size_t>(i)];
        const size_t n = tensor_numel(sp);
        w_offs[static_cast<size_t>(i)] = mat_off;
        mat_off += align_up_256(use_int8 ? n : (n * sizeof(uint16_t)));
        if (use_int8) {
            s_offs[static_cast<size_t>(i)] = mat_off;
            mat_off += align_up_256(static_cast<size_t>(sp.d0) * sizeof(float));
        }
        max_raw_bytes = std::max(max_raw_bytes, pack.raw[static_cast<size_t>(i)].size());
    }

    // 2. Lay out all 16 FP32 metadata/norm/bias tensors in ONE contiguous FP32 slab
    size_t meta_floats = 0;
    std::array<size_t, kNumTensors> m_offs{};
    for (int i = kNumLinearMats; i < kNumTensors; ++i) {
        m_offs[static_cast<size_t>(i)] = meta_floats;
        const size_t n = tensor_numel(kTensorManifest[static_cast<size_t>(i)]);
        meta_floats += ((n + 63u) & ~size_t(63u)); // 256B aligned
    }
    std::vector<float> h_meta_slab(meta_floats, 0.0f);
    for (int i = kNumLinearMats; i < kNumTensors; ++i) {
        const size_t n = tensor_numel(kTensorManifest[static_cast<size_t>(i)]);
        raw_to_f32(pack.raw[static_cast<size_t>(i)].data(), pack.dtype[static_cast<size_t>(i)],
                   n, h_meta_slab.data() + m_offs[static_cast<size_t>(i)]);
    }

    // Resolve per-step logit_scale[0..7]
    for (int j = 0; j < kKMax; ++j) {
        const float pack_ls = h_meta_slab[m_offs[TID_LOGIT_SCALE] + static_cast<size_t>(j)];
        out.h_logit_scale[j] = (logit_scale_override > 0.0f) ? logit_scale_override
                             : ((std::isfinite(pack_ls) && pack_ls > 0.0f) ? pack_ls : 1.0f);
    }

    // 3. Allocate slabs on GPU and upload (with ultra-fast GPU-side INT8 quantization < 0.2 ms!)
    void* d_mat = nullptr;
    float* d_meta = nullptr;
    cudaError_t ce = cudaMalloc(&d_mat, mat_off);
    if (ce != cudaSuccess) {
        if (err_out) *err_out = std::string("cudaMalloc causal_refiner mats failed: ") + cudaGetErrorString(ce);
        return false;
    }
    ce = cudaMalloc(&d_meta, meta_floats * sizeof(float));
    if (ce != cudaSuccess) {
        cudaFree(d_mat);
        if (err_out) *err_out = std::string("cudaMalloc causal_refiner meta failed: ") + cudaGetErrorString(ce);
        return false;
    }
    ce = cudaMemcpy(d_meta, h_meta_slab.data(), meta_floats * sizeof(float), cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
        cudaFree(d_mat);
        cudaFree(d_meta);
        if (err_out) *err_out = std::string("H2D causal_refiner meta failed: ") + cudaGetErrorString(ce);
        return false;
    }

    auto* mbase = static_cast<uint8_t*>(d_mat);
    if (use_int8) {
        void* d_stage = nullptr;
        ce = cudaMalloc(&d_stage, max_raw_bytes);
        if (ce != cudaSuccess) {
            cudaFree(d_mat);
            cudaFree(d_meta);
            if (err_out) *err_out = std::string("cudaMalloc causal_refiner quant stage failed: ") + cudaGetErrorString(ce);
            return false;
        }
        for (int i = 0; i < kNumLinearMats; ++i) {
            const auto& sp = kTensorManifest[static_cast<size_t>(i)];
            const auto& raw = pack.raw[static_cast<size_t>(i)];
            const uint32_t dt = pack.dtype[static_cast<size_t>(i)];
            ce = cudaMemcpy(d_stage, raw.data(), raw.size(), cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) break;
            int8_t* dst_q = reinterpret_cast<int8_t*>(mbase + w_offs[static_cast<size_t>(i)]);
            float* dst_sc = reinterpret_cast<float*>(mbase + s_offs[static_cast<size_t>(i)]);
            if (dt == kDtypeF32) {
                k_quant_row_sym_int8_f32<><<<sp.d0, 256>>>(static_cast<const float*>(d_stage), dst_q, dst_sc, sp.d0, sp.d1);
            } else {
                k_quant_row_sym_int8_bf16<><<<sp.d0, 256>>>(static_cast<const __nv_bfloat16*>(d_stage), dst_q, dst_sc, sp.d0, sp.d1);
            }
        }
        if (ce == cudaSuccess) ce = cudaDeviceSynchronize();
        cudaFree(d_stage);
        if (ce != cudaSuccess) {
            cudaFree(d_mat);
            cudaFree(d_meta);
            if (err_out) *err_out = std::string("GPU causal_refiner INT8 quantization failed: ") + cudaGetErrorString(ce);
            return false;
        }
    } else {
        std::vector<uint16_t> tmp_bf16;
        for (int i = 0; i < kNumLinearMats; ++i) {
            const auto& sp = kTensorManifest[static_cast<size_t>(i)];
            const auto& raw = pack.raw[static_cast<size_t>(i)];
            const uint32_t dt = pack.dtype[static_cast<size_t>(i)];
            if (dt == kDtypeBF16) {
                ce = cudaMemcpy(mbase + w_offs[static_cast<size_t>(i)], raw.data(), raw.size(), cudaMemcpyHostToDevice);
            } else {
                const size_t n = tensor_numel(sp);
                tmp_bf16.resize(n);
                raw_to_bf16(raw.data(), dt, n, tmp_bf16.data());
                ce = cudaMemcpy(mbase + w_offs[static_cast<size_t>(i)], tmp_bf16.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice);
            }
            if (ce != cudaSuccess) break;
        }
        if (ce != cudaSuccess) {
            cudaFree(d_mat);
            cudaFree(d_meta);
            if (err_out) *err_out = std::string("H2D causal_refiner BF16 mats failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    out.valid                = true;
    out.use_int8             = use_int8;
    out.k_max                = kKMax;
    out.d_mat_slab           = d_mat;
    out.d_meta_slab          = d_meta;
    out.mat_slab_bytes       = mat_off;
    out.meta_slab_bytes      = meta_floats * sizeof(float);
    out.logit_scale_override = logit_scale_override;

    for (int i = 0; i < kNumLinearMats; ++i) {
        const auto& sp = kTensorManifest[static_cast<size_t>(i)];
        out.mats[static_cast<size_t>(i)].data  = mbase + w_offs[static_cast<size_t>(i)];
        out.mats[static_cast<size_t>(i)].scale = use_int8
            ? reinterpret_cast<const float*>(mbase + s_offs[static_cast<size_t>(i)])
            : nullptr;
        out.mats[static_cast<size_t>(i)].rows  = sp.d0;
        out.mats[static_cast<size_t>(i)].cols  = sp.d1;
    }

    out.d_slot_mix    = d_meta + m_offs[TID_SLOT_MIX];
    out.d_pos_emb     = d_meta + m_offs[TID_POS_EMB];
    out.d_base_scale  = d_meta + m_offs[TID_BASE_SCALE];
    out.d_gamma_mk    = d_meta + m_offs[TID_GAMMA_MK];
    out.d_logit_scale = d_meta + m_offs[TID_LOGIT_SCALE];
    out.d_in_norm     = d_meta + m_offs[TID_IN_NORM];
    out.d_gru_zr_b    = d_meta + m_offs[TID_GRU_ZR_B];
    out.d_gru_n_b     = d_meta + m_offs[TID_GRU_N_B];
    out.d_ff_norm[0]  = d_meta + m_offs[TID_FF0_NORM];
    out.d_ff_norm[1]  = d_meta + m_offs[TID_FF1_NORM];
    out.d_out_norm    = d_meta + m_offs[TID_OUT_NORM];
    out.d_w_out_b     = d_meta + m_offs[TID_W_OUT_B];
    out.d_bs_gate_w   = d_meta + m_offs[TID_W_BS_GATE_W];
    out.d_bs_gate_b   = d_meta + m_offs[TID_W_BS_GATE_B];
    out.d_conf_proj_w = d_meta + m_offs[TID_CONF_PROJ_W];
    out.d_conf_proj_b = d_meta + m_offs[TID_CONF_PROJ_B];
    return true;
}

// ============================================================================
// Device Math & Vectorized INT8 / BF16 Warp Dot-Product Primitives
// ============================================================================

namespace dev {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + __expf(-x));
}

// Bit-exact Marlin/CUTLASS FP16-magic-bias INT8x4 -> float4 unpack:
//   q in [-127, 127] -> u = q ^ 0x80 in [1, 255] -> FP16(1024 + u) - 1152.0h == float(q) EXACTLY!
// Cuts unpack ALU instructions in half vs 4x (prmt + I2F)!
__device__ __forceinline__ float4 unpack_i8x4(int32_t w4) {
    const unsigned u = static_cast<unsigned>(w4) ^ 0x80808080u;
    const unsigned h01_u = __byte_perm(u, 0x64006400u, 0x5150u);
    const unsigned h23_u = __byte_perm(u, 0x64006400u, 0x5352u);
    const __half2 bias = __halves2half2(__float2half(1152.0f), __float2half(1152.0f));
    const __half2 h01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
    const __half2 h23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
    const float2 f01 = __half22float2(h01);
    const float2 f23 = __half22float2(h23);
    return make_float4(f01.x, f01.y, f23.x, f23.y);
}

__device__ __forceinline__ float fma_f4_f4(float4 a, float4 b, float acc) {
    acc = fmaf(a.x, b.x, acc);
    acc = fmaf(a.y, b.y, acc);
    acc = fmaf(a.z, b.z, acc);
    acc = fmaf(a.w, b.w, acc);
    return acc;
}

// Accumulate 16 elements of dot(w_row_i8, sm_x_f32) per lane (512 elements per warp step)
template <int BC_TILE>
__device__ __forceinline__ void dot_512_i8_f32(
    const int8_t* __restrict__ w_row,
    const float sm_x[BC_TILE][512],
    int bc_cur,
    int lane,
    float acc[BC_TILE]
) {
    const int4 qv = __ldg(reinterpret_cast<const int4*>(w_row) + lane);
    const float4 wf0 = unpack_i8x4(qv.x);
    const float4 wf1 = unpack_i8x4(qv.y);
    const float4 wf2 = unpack_i8x4(qv.z);
    const float4 wf3 = unpack_i8x4(qv.w);
    const int k_base = lane << 4;
    #pragma unroll
    for (int bi = 0; bi < BC_TILE; ++bi) {
        if (bi < bc_cur) {
            const float4* x4 = reinterpret_cast<const float4*>(&sm_x[bi][k_base]);
            float a = acc[bi];
            a = fma_f4_f4(wf0, x4[0], a);
            a = fma_f4_f4(wf1, x4[1], a);
            a = fma_f4_f4(wf2, x4[2], a);
            a = fma_f4_f4(wf3, x4[3], a);
            acc[bi] = a;
        }
    }
}

// Accumulate 512 elements of dot(w_row_bf16, sm_x_f32) across a warp (2 x 256 elements)
template <int BC_TILE>
__device__ __forceinline__ void dot_512_bf16_f32(
    const __nv_bfloat16* __restrict__ w_row,
    const float sm_x[BC_TILE][512],
    int bc_cur,
    int lane,
    float acc[BC_TILE]
) {
    const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint4 bv = __ldg(w4 + half * 32 + lane);
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
        const int k_base = half * 256 + (lane << 3);
        #pragma unroll
        for (int bi = 0; bi < BC_TILE; ++bi) {
            if (bi < bc_cur) {
                const float4* x4 = reinterpret_cast<const float4*>(&sm_x[bi][k_base]);
                const float4 x0 = x4[0];
                const float4 x1 = x4[1];
                float a = acc[bi];
                a = fmaf(p0.x, x0.x, a);
                a = fmaf(p0.y, x0.y, a);
                a = fmaf(p1.x, x0.z, a);
                a = fmaf(p1.y, x0.w, a);
                a = fmaf(p2.x, x1.x, a);
                a = fmaf(p2.y, x1.y, a);
                a = fmaf(p3.x, x1.z, a);
                a = fmaf(p3.y, x1.w, a);
                acc[bi] = a;
            }
        }
    }
}

template <bool IS_INT8, int BC_TILE>
__device__ __forceinline__ void dot_512_dispatch(
    const void* __restrict__ w_row_base,
    int k_elem_off,
    const float sm_x[BC_TILE][512],
    int bc_cur,
    int lane,
    float acc[BC_TILE]
) {
    if constexpr (IS_INT8) {
        dot_512_i8_f32<BC_TILE>(static_cast<const int8_t*>(w_row_base) + k_elem_off, sm_x, bc_cur, lane, acc);
    } else {
        dot_512_bf16_f32<BC_TILE>(static_cast<const __nv_bfloat16*>(w_row_base) + k_elem_off, sm_x, bc_cur, lane, acc);
    }
}

// Inline CTA RMSNorm for [BC_TILE][512] FP32 in shared memory (256 threads = 8 warps)
template <int BC_TILE>
__device__ __forceinline__ void cta_load_and_rmsnorm_512(
    const float* __restrict__ src,
    const float* __restrict__ norm_w,
    float sm_x[BC_TILE][512],
    float sm_red[BC_TILE][8],
    float sm_inv_rms[BC_TILE],
    int b_tile,
    int bc_cur,
    int tid,
    int wid,
    int lane
) {
    #pragma unroll
    for (int bi = 0; bi < BC_TILE; ++bi) {
        float sq = 0.0f;
        if (bi < bc_cur) {
            const float* row = src + static_cast<size_t>(b_tile + bi) * 512;
            const float v0 = __ldg(row + tid);
            const float v1 = __ldg(row + tid + 256);
            sm_x[bi][tid]       = v0;
            sm_x[bi][tid + 256] = v1;
            sq = v0 * v0 + v1 * v1;
        }
        sq = warp_sum(sq);
        if (lane == 0) sm_red[bi][wid] = sq;
    }
    __syncthreads();
    if (tid < bc_cur) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sm_red[tid][w];
        sm_inv_rms[tid] = rsqrtf(s * (1.0f / 512.0f) + kRmsEps);
    }
    __syncthreads();
    const float nw0 = __ldg(norm_w + tid);
    const float nw1 = __ldg(norm_w + tid + 256);
    #pragma unroll
    for (int bi = 0; bi < BC_TILE; ++bi) {
        if (bi < bc_cur) {
            const float ir = sm_inv_rms[bi];
            sm_x[bi][tid]       *= (ir * nw0);
            sm_x[bi][tid + 256] *= (ir * nw1);
        }
    }
    __syncthreads();
}

// Fast zero-barrier L1-cached bc=1 GEMV for K=5120 (w_tok_down: 64 CTAs x 4 warps = 256 rows!)
template <bool IS_INT8>
__global__ __launch_bounds__(128, 4)
void k_bf16_in_k5120_gemv_m1(
    const __nv_bfloat16* __restrict__ x_table,
    const int32_t* __restrict__ row_indices,
    int table_rows,
    const void* __restrict__ w_data,
    const float* __restrict__ w_scale,
    float* __restrict__ out,
    int N
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + wid;
    if (row >= N) return;

    const int src_row = row_indices[0];
    if (src_row < 0 || src_row >= table_rows) {
        if (lane == 0) out[row] = 0.0f;
        return;
    }

    const __nv_bfloat16* x_row = x_table + static_cast<size_t>(src_row) * kDIn;
    float acc = 0.0f;

    if constexpr (IS_INT8) {
        const int4* w4 = reinterpret_cast<const int4*>(
            static_cast<const int8_t*>(w_data) + static_cast<size_t>(row) * kDIn);
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        // 10 iterations of 512 elements (16 int8 per lane) — zero barriers, 10 KB x_row hits L1!
        #pragma unroll 2
        for (int it = 0; it < 10; ++it) {
            const int4 qv = __ldg(w4 + it * 32 + lane);
            const float4 wf0 = unpack_i8x4(qv.x);
            const float4 wf1 = unpack_i8x4(qv.y);
            const float4 wf2 = unpack_i8x4(qv.z);
            const float4 wf3 = unpack_i8x4(qv.w);
            const int x_off = (it * 32 + lane) << 1;
            const uint4 x0 = __ldg(x4 + x_off);
            const uint4 x1 = __ldg(x4 + x_off + 1);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.w));
            const float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.x));
            const float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.y));
            const float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.z));
            const float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.w));
            acc = fma_f4_f4(wf0, make_float4(f0.x, f0.y, f1.x, f1.y), acc);
            acc = fma_f4_f4(wf1, make_float4(f2.x, f2.y, f3.x, f3.y), acc);
            acc = fma_f4_f4(wf2, make_float4(f4.x, f4.y, f5.x, f5.y), acc);
            acc = fma_f4_f4(wf3, make_float4(f6.x, f6.y, f7.x, f7.y), acc);
        }
    } else {
        const uint4* w4 = reinterpret_cast<const uint4*>(
            static_cast<const __nv_bfloat16*>(w_data) + static_cast<size_t>(row) * kDIn);
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        #pragma unroll 4
        for (int it = 0; it < 20; ++it) {
            const uint4 bv = __ldg(w4 + it * 32 + lane);
            const uint4 xv = __ldg(x4 + it * 32 + lane);
            const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
            const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
            const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
            const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            acc = fmaf(p0.x, f0.x, acc); acc = fmaf(p0.y, f0.y, acc);
            acc = fmaf(p1.x, f1.x, acc); acc = fmaf(p1.y, f1.y, acc);
            acc = fmaf(p2.x, f2.x, acc); acc = fmaf(p2.y, f2.y, acc);
            acc = fmaf(p3.x, f3.x, acc); acc = fmaf(p3.y, f3.y, acc);
        }
    }

    const float s = warp_sum(acc) * (IS_INT8 ? __ldg(w_scale + row) : 1.0f);
    if (lane == 0) out[row] = s;
}

// ============================================================================
// Kernel 0 (Pre-Loop): ctx[m, 512] = x_norm[m, 5120] @ w_x.T  (m = 0..bc*5-1)
// Also used for Kernel 1 (Inner Loop): tok_bn[b, 256] = embed[prev_tok[b], 5120] @ w_tok_down.T
// Uses K_CHUNK = 1024 BF16 shared-memory staging (<= 16 KB smem for M_TILE <= 8!)
// ============================================================================

template <bool IS_INT8, int M_TILE, bool INDEXED_ROWS>
__global__ __launch_bounds__(256, 2)
void k_bf16_in_k5120_gemv(
    const __nv_bfloat16* __restrict__ x_table,
    const int32_t* __restrict__ row_indices, // nullptr if !INDEXED_ROWS
    int table_rows,
    const void* __restrict__ w_data,         // [N, 5120] int8 or bf16
    const float* __restrict__ w_scale,       // [N] FP32 (nullptr if !IS_INT8)
    float* __restrict__ out,                 // [M_total, N] FP32
    int M_total,
    int N
) {
    const int m_tile = static_cast<int>(blockIdx.y) * M_TILE;
    if (m_tile >= M_total) return;
    const int m_cur = min(M_TILE, M_total - m_tile);

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;
    const bool row_ok = (row < N);

    // 1024 BF16 per row = 2 KB per row -> <= 16 KB for M_TILE = 8
    alignas(16) __shared__ __nv_bfloat16 sm_x[M_TILE][1024];
    __shared__ int32_t sm_idx[M_TILE];

    if (tid < M_TILE) {
        if (tid < m_cur) {
            if constexpr (INDEXED_ROWS) {
                const int idx = row_indices[m_tile + tid];
                sm_idx[tid] = (idx >= 0 && idx < table_rows) ? idx : -1;
            } else {
                sm_idx[tid] = m_tile + tid;
            }
        } else {
            sm_idx[tid] = -1;
        }
    }
    __syncthreads();

    float acc[M_TILE];
    #pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;

    // 5 chunks of K = 1024 (total 5120)
    #pragma unroll 1
    for (int ch = 0; ch < 5; ++ch) {
        const int k_chunk_base = ch * 1024;
        // Cooperative load of m_cur * 1024 BF16 via uint4 (128 uint4 per row; 256 threads -> 1 load / 2 rows)
        for (int u = tid; u < m_cur * 128; u += 256) {
            const int mi = u >> 7;
            const int g8 = u & 127;
            const int src_row = sm_idx[mi];
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (src_row >= 0) {
                const uint4* x4 = reinterpret_cast<const uint4*>(
                    x_table + static_cast<size_t>(src_row) * kDIn + k_chunk_base);
                v = __ldg(x4 + g8);
            }
            reinterpret_cast<uint4*>(sm_x[mi])[g8] = v;
        }
        __syncthreads();

        if (row_ok) {
            if constexpr (IS_INT8) {
                const int4* w4 = reinterpret_cast<const int4*>(
                    static_cast<const int8_t*>(w_data) + static_cast<size_t>(row) * kDIn + k_chunk_base);
                // 2 sub-steps of 512 elements (16 int8 per lane, unpacked ONCE across M_TILE!)
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int4 qv = __ldg(w4 + sub * 32 + lane);
                    const float4 wf0 = unpack_i8x4(qv.x);
                    const float4 wf1 = unpack_i8x4(qv.y);
                    const float4 wf2 = unpack_i8x4(qv.z);
                    const float4 wf3 = unpack_i8x4(qv.w);
                    const int k_loc = sub * 512 + (lane << 4);
                    #pragma unroll
                    for (int mi = 0; mi < M_TILE; ++mi) {
                        if (mi < m_cur) {
                            const uint4* xv = reinterpret_cast<const uint4*>(&sm_x[mi][k_loc]);
                            const uint4 x0 = xv[0];
                            const uint4 x1 = xv[1];
                            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.x));
                            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.y));
                            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.z));
                            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.w));
                            const float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.x));
                            const float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.y));
                            const float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.z));
                            const float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.w));
                            float a = acc[mi];
                            a = fma_f4_f4(wf0, make_float4(f0.x, f0.y, f1.x, f1.y), a);
                            a = fma_f4_f4(wf1, make_float4(f2.x, f2.y, f3.x, f3.y), a);
                            a = fma_f4_f4(wf2, make_float4(f4.x, f4.y, f5.x, f5.y), a);
                            a = fma_f4_f4(wf3, make_float4(f6.x, f6.y, f7.x, f7.y), a);
                            acc[mi] = a;
                        }
                    }
                }
            } else {
                const uint4* w4 = reinterpret_cast<const uint4*>(
                    static_cast<const __nv_bfloat16*>(w_data) + static_cast<size_t>(row) * kDIn + k_chunk_base);
                // 4 sub-steps of 256 elements (8 bf16 per lane)
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const uint4 bv = __ldg(w4 + sub * 32 + lane);
                    const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
                    const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
                    const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
                    const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
                    const int k_loc = sub * 256 + (lane << 3);
                    #pragma unroll
                    for (int mi = 0; mi < M_TILE; ++mi) {
                        if (mi < m_cur) {
                            const uint4 x0 = *reinterpret_cast<const uint4*>(&sm_x[mi][k_loc]);
                            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.x));
                            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.y));
                            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.z));
                            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.w));
                            float a = acc[mi];
                            a = fmaf(p0.x, f0.x, a); a = fmaf(p0.y, f0.y, a);
                            a = fmaf(p1.x, f1.x, a); a = fmaf(p1.y, f1.y, a);
                            a = fmaf(p2.x, f2.x, a); a = fmaf(p2.y, f2.y, a);
                            a = fmaf(p3.x, f3.x, a); a = fmaf(p3.y, f3.y, a);
                            acc[mi] = a;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float sc = IS_INT8 ? __ldg(w_scale + row) : 1.0f;
        #pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            if (mi < m_cur) {
                const float s = warp_sum(acc[mi]) * sc;
                if (lane == 0) {
                    out[static_cast<size_t>(m_tile + mi) * N + row] = s;
                }
            }
        }
    }
}

// ============================================================================
// Kernel 2: Fused Input Projection + Slot Mix + Pos Emb
//   u_raw[b, d] = sum_{t=0..4} slot_mix[j,t] * ctx[b,t,d] + pos_emb[j,d]
//               + e_mk[b] @ w_mk_in[d] + tok_bn[b] @ w_tok_up[d]
// Grid: dim3(64, y_tiles), Block: 256 (8 warps = 8 rows/CTA -> 512 rows)
// ============================================================================

template <bool IS_INT8, int BC_TILE>
__global__ __launch_bounds__(256, 2)
void k_input_fuse(
    const float* __restrict__ ctx,           // [bc, 5, 512]
    const float* __restrict__ slot_mix,      // [8, 5]
    const float* __restrict__ pos_emb,       // [8, 512]
    const int32_t* __restrict__ prev_toks,   // [bc]
    const __nv_bfloat16* __restrict__ mk_embed, // [V_emb, 320]
    int mk_embed_rows,
    const float* __restrict__ tok_bn,        // [bc, 256]
    const void* __restrict__ w_mk_in_data,   // [512, 320]
    const float* __restrict__ w_mk_in_scale, // [512]
    const void* __restrict__ w_tok_up_data,  // [512, 256]
    const float* __restrict__ w_tok_up_scale,// [512]
    float* __restrict__ u_raw,               // [bc, 512]
    int bc,
    int j
) {
    const int b_tile = static_cast<int>(blockIdx.y) * BC_TILE;
    if (b_tile >= bc) return;
    const int bc_cur = min(BC_TILE, bc - b_tile);

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;

    alignas(16) __shared__ float sm_emk[BC_TILE][320];
    alignas(16) __shared__ float sm_tbn[BC_TILE][256];
    __shared__ float sm_smix[5];

    if (tid < 5) sm_smix[tid] = __ldg(slot_mix + j * 5 + tid);

    // Load e_mk[bc_cur, 320] via uint4 (40 uint4 per batch item)
    for (int u = tid; u < bc_cur * 40; u += 256) {
        const int bi = u / 40;
        const int g8 = u - bi * 40;
        const int ptok = prev_toks[b_tile + bi];
        uint4 ev = make_uint4(0u, 0u, 0u, 0u);
        if (ptok >= 0 && ptok < mk_embed_rows) {
            ev = __ldg(reinterpret_cast<const uint4*>(mk_embed + static_cast<size_t>(ptok) * kDMk) + g8);
        }
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.y));
        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.z));
        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.w));
        const int k = g8 << 3;
        sm_emk[bi][k + 0] = p0.x; sm_emk[bi][k + 1] = p0.y;
        sm_emk[bi][k + 2] = p1.x; sm_emk[bi][k + 3] = p1.y;
        sm_emk[bi][k + 4] = p2.x; sm_emk[bi][k + 5] = p2.y;
        sm_emk[bi][k + 6] = p3.x; sm_emk[bi][k + 7] = p3.y;
    }
    // Load tok_bn[bc_cur, 256]
    for (int u = tid; u < bc_cur * 256; u += 256) {
        const int bi = u >> 8;
        const int k  = u & 255;
        sm_tbn[bi][k] = __ldg(tok_bn + static_cast<size_t>(b_tile + bi) * kDTokBn + k);
    }
    __syncthreads();

    if (row >= kDState) return;

    float acc_mk[BC_TILE];
    float acc_up[BC_TILE];
    #pragma unroll
    for (int bi = 0; bi < BC_TILE; ++bi) {
        acc_mk[bi] = 0.0f;
        acc_up[bi] = 0.0f;
    }

    // 1. e_mk @ w_mk_in[row, 0..319]
    if constexpr (IS_INT8) {
        const int32_t* w4 = reinterpret_cast<const int32_t*>(
            static_cast<const int8_t*>(w_mk_in_data) + static_cast<size_t>(row) * kDMk);
        for (int g = lane; g < 80; g += 32) {
            const float4 wf = unpack_i8x4(__ldg(w4 + g));
            const int k = g << 2;
            #pragma unroll
            for (int bi = 0; bi < BC_TILE; ++bi) {
                if (bi < bc_cur) {
                    const float4 x4 = *reinterpret_cast<const float4*>(&sm_emk[bi][k]);
                    acc_mk[bi] = fma_f4_f4(wf, x4, acc_mk[bi]);
                }
            }
        }
    } else {
        const uint4* w4 = reinterpret_cast<const uint4*>(
            static_cast<const __nv_bfloat16*>(w_mk_in_data) + static_cast<size_t>(row) * kDMk);
        for (int g = lane; g < 40; g += 32) {
            const uint4 bv = __ldg(w4 + g);
            const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
            const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
            const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
            const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
            const int k = g << 3;
            #pragma unroll
            for (int bi = 0; bi < BC_TILE; ++bi) {
                if (bi < bc_cur) {
                    const float4 x0 = *reinterpret_cast<const float4*>(&sm_emk[bi][k]);
                    const float4 x1 = *reinterpret_cast<const float4*>(&sm_emk[bi][k + 4]);
                    float a = acc_mk[bi];
                    a = fmaf(p0.x, x0.x, a); a = fmaf(p0.y, x0.y, a);
                    a = fmaf(p1.x, x0.z, a); a = fmaf(p1.y, x0.w, a);
                    a = fmaf(p2.x, x1.x, a); a = fmaf(p2.y, x1.y, a);
                    a = fmaf(p3.x, x1.z, a); a = fmaf(p3.y, x1.w, a);
                    acc_mk[bi] = a;
                }
            }
        }
    }

    // 2. tok_bn @ w_tok_up[row, 0..255]
    if constexpr (IS_INT8) {
        const int2 q2 = __ldg(reinterpret_cast<const int2*>(
            static_cast<const int8_t*>(w_tok_up_data) + static_cast<size_t>(row) * kDTokBn) + lane);
        const float4 wf0 = unpack_i8x4(q2.x);
        const float4 wf1 = unpack_i8x4(q2.y);
        const int k = lane << 3;
        #pragma unroll
        for (int bi = 0; bi < BC_TILE; ++bi) {
            if (bi < bc_cur) {
                const float4 x0 = *reinterpret_cast<const float4*>(&sm_tbn[bi][k]);
                const float4 x1 = *reinterpret_cast<const float4*>(&sm_tbn[bi][k + 4]);
                float a = acc_up[bi];
                a = fma_f4_f4(wf0, x0, a);
                a = fma_f4_f4(wf1, x1, a);
                acc_up[bi] = a;
            }
        }
    } else {
        const uint4 bv = __ldg(reinterpret_cast<const uint4*>(
            static_cast<const __nv_bfloat16*>(w_tok_up_data) + static_cast<size_t>(row) * kDTokBn) + lane);
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
        const int k = lane << 3;
        #pragma unroll
        for (int bi = 0; bi < BC_TILE; ++bi) {
            if (bi < bc_cur) {
                const float4 x0 = *reinterpret_cast<const float4*>(&sm_tbn[bi][k]);
                const float4 x1 = *reinterpret_cast<const float4*>(&sm_tbn[bi][k + 4]);
                float a = acc_up[bi];
                a = fmaf(p0.x, x0.x, a); a = fmaf(p0.y, x0.y, a);
                a = fmaf(p1.x, x0.z, a); a = fmaf(p1.y, x0.w, a);
                a = fmaf(p2.x, x1.x, a); a = fmaf(p2.y, x1.y, a);
                a = fmaf(p3.x, x1.z, a); a = fmaf(p3.y, x1.w, a);
                acc_up[bi] = a;
            }
        }
    }

    const float sc_mk = IS_INT8 ? __ldg(w_mk_in_scale + row) : 1.0f;
    const float sc_up = IS_INT8 ? __ldg(w_tok_up_scale + row) : 1.0f;
    const float pe    = __ldg(pos_emb + j * kDState + row);

    #pragma unroll
    for (int bi = 0; bi < BC_TILE; ++bi) {
        if (bi < bc_cur) {
            const float s_mk = warp_sum(acc_mk[bi]) * sc_mk;
            const float s_up = warp_sum(acc_up[bi]) * sc_up;
            if (lane == 0) {
                const int gbi = b_tile + bi;
                const float* cb = ctx + static_cast<size_t>(gbi * kNSlots) * kDState + row;
                float c = sm_smix[0] * __ldg(cb + 0 * kDState);
                c = fmaf(sm_smix[1], __ldg(cb + 1 * kDState), c);
                c = fmaf(sm_smix[2], __ldg(cb + 2 * kDState), c);
                c = fmaf(sm_smix[3], __ldg(cb + 3 * kDState), c);
                c = fmaf(sm_smix[4], __ldg(cb + 4 * kDState), c);
                u_raw[static_cast<size_t>(gbi) * kDState + row] = c + pe + s_mk + s_up;
            }
        }
    }
}

// ============================================================================
// Kernel 3: Inline RMSNorm(u_raw, in_norm) + GRU [z, r] Projection
//   Grid: dim3(64, y_tiles), Block: 256 (8 warps, 2 rows/warp = 16 rows/CTA -> 1024 rows)
//   CTA 0 also writes normalized u[bc, 512] to global memory for Kernel 4.
// ============================================================================

template <bool IS_INT8, int BC_TILE>
__global__ __launch_bounds__(256, 2)
void k_gru_zr(
    const float* __restrict__ u_raw,     // [bc, 512]
    const float* __restrict__ in_norm,   // [512]
    const float* __restrict__ h_prev,    // [bc, 512] (ignored when h_is_zero)
    const void* __restrict__ w_data,     // [1024, 1024]
    const float* __restrict__ w_scale,   // [1024]
    const float* __restrict__ bias,      // [1024]
    float* __restrict__ u_out,           // [bc, 512]
    float* __restrict__ z_out,           // [bc, 512]
    float* __restrict__ rh_out,          // [bc, 512]
    int bc,
    int h_is_zero
) {
    const int b_tile = static_cast<int>(blockIdx.y) * BC_TILE;
    if (b_tile >= bc) return;
    const int bc_cur = min(BC_TILE, bc - b_tile);

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    alignas(16) __shared__ float sm_u[BC_TILE][512];
    alignas(16) __shared__ float sm_h[BC_TILE][512];
    __shared__ float sm_red[BC_TILE][8];
    __shared__ float sm_inv_rms[BC_TILE];

    cta_load_and_rmsnorm_512<BC_TILE>(
        u_raw, in_norm, sm_u, sm_red, sm_inv_rms, b_tile, bc_cur, tid, wid, lane);

    if (blockIdx.x == 0) {
        #pragma unroll
        for (int bi = 0; bi < BC_TILE; ++bi) {
            if (bi < bc_cur) {
                float* ur = u_out + static_cast<size_t>(b_tile + bi) * 512;
                ur[tid]       = sm_u[bi][tid];
                ur[tid + 256] = sm_u[bi][tid + 256];
            }
        }
    }

    if (!h_is_zero) {
        #pragma unroll
        for (int bi = 0; bi < BC_TILE; ++bi) {
            if (bi < bc_cur) {
                const float* hr = h_prev + static_cast<size_t>(b_tile + bi) * 512;
                sm_h[bi][tid]       = __ldg(hr + tid);
                sm_h[bi][tid + 256] = __ldg(hr + tid + 256);
            }
        }
        __syncthreads();
    }

    const int row = static_cast<int>(blockIdx.x) * 8 + wid;
    if (row < 2 * kDState) {
        const void* w_row = IS_INT8
            ? static_cast<const void*>(static_cast<const int8_t*>(w_data) + static_cast<size_t>(row) * (2 * kDState))
            : static_cast<const void*>(static_cast<const __nv_bfloat16*>(w_data) + static_cast<size_t>(row) * (2 * kDState));

        float acc[BC_TILE];
        #pragma unroll
        for (int bi = 0; bi < BC_TILE; ++bi) acc[bi] = 0.0f;

        dot_512_dispatch<IS_INT8, BC_TILE>(w_row, 0, sm_u, bc_cur, lane, acc);
        if (!h_is_zero) {
            dot_512_dispatch<IS_INT8, BC_TILE>(w_row, kDState, sm_h, bc_cur, lane, acc);
        }

        const float sc = IS_INT8 ? __ldg(w_scale + row) : 1.0f;
        const float b_val = __ldg(bias + row);

        #pragma unroll
        for (int bi = 0; bi < BC_TILE; ++bi) {
            if (bi < bc_cur) {
                const float s = warp_sum(acc[bi]) * sc + b_val;
                if (lane == 0) {
                    const float g = sigmoid_dev(s);
                    const int gbi = b_tile + bi;
                    if (row < kDState) {
                        z_out[static_cast<size_t>(gbi) * kDState + row] = g;
                    } else {
                        const int r_idx = row - kDState;
                        const float hv = h_is_zero ? 0.0f : sm_h[bi][r_idx];
                        rh_out[static_cast<size_t>(gbi) * kDState + r_idx] = g * hv;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Kernel 4: GRU Candidate n + State Update h_new = (1-z)*h + z*tanh(n) -> h, y
//   Grid: dim3(64, y_tiles), Block: 256 (8 warps, 1 row/warp -> 512 rows)
// ============================================================================

template <bool IS_INT8, int BC_TILE>
__global__ __launch_bounds__(256, 2)
void k_gru_n_update(
    const float* __restrict__ u_in,      // [bc, 512]
    const float* __restrict__ rh_in,     // [bc, 512] (ignored when h_is_zero)
    const float* __restrict__ z_in,      // [bc, 512]
    const void* __restrict__ w_data,     // [512, 1024]
    const float* __restrict__ w_scale,   // [512]
    const float* __restrict__ bias,      // [512]
    float* __restrict__ h_inout,         // [bc, 512]
    float* __restrict__ y_out,           // [bc, 512]
    int bc,
    int h_is_zero
) {
    const int b_tile = static_cast<int>(blockIdx.y) * BC_TILE;
    if (b_tile >= bc) return;
    const int bc_cur = min(BC_TILE, bc - b_tile);

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;

    alignas(16) __shared__ float sm_u[BC_TILE][512];
    alignas(16) __shared__ float sm_rh[BC_TILE][512];

    #pragma unroll
    for (int bi = 0; bi < BC_TILE; ++bi) {
        if (bi < bc_cur) {
            const size_t off = static_cast<size_t>(b_tile + bi) * 512;
            sm_u[bi][tid]       = __ldg(u_in + off + tid);
            sm_u[bi][tid + 256] = __ldg(u_in + off + tid + 256);
            if (!h_is_zero) {
                sm_rh[bi][tid]       = __ldg(rh_in + off + tid);
                sm_rh[bi][tid + 256] = __ldg(rh_in + off + tid + 256);
            }
        }
    }
    __syncthreads();

    if (row >= kDState) return;

    const void* w_row = IS_INT8
        ? static_cast<const void*>(static_cast<const int8_t*>(w_data) + static_cast<size_t>(row) * (2 * kDState))
        : static_cast<const void*>(static_cast<const __nv_bfloat16*>(w_data) + static_cast<size_t>(row) * (2 * kDState));

    float acc[BC_TILE];
    #pragma unroll
    for (int bi = 0; bi < BC_TILE; ++bi) acc[bi] = 0.0f;

    dot_512_dispatch<IS_INT8, BC_TILE>(w_row, 0, sm_u, bc_cur, lane, acc);
    if (!h_is_zero) {
        dot_512_dispatch<IS_INT8, BC_TILE>(w_row, kDState, sm_rh, bc_cur, lane, acc);
    }

    const float sc = IS_INT8 ? __ldg(w_scale + row) : 1.0f;
    const float b_val = __ldg(bias + row);

    #pragma unroll
    for (int bi = 0; bi < BC_TILE; ++bi) {
        if (bi < bc_cur) {
            const float s = warp_sum(acc[bi]) * sc + b_val;
            if (lane == 0) {
                const size_t idx = static_cast<size_t>(b_tile + bi) * kDState + row;
                const float z = __ldg(z_in + idx);
                const float n = tanhf(s);
                const float h_old = h_is_zero ? 0.0f : h_inout[idx];
                const float h_new = fmaf(1.0f - z, h_old, z * n);
                h_inout[idx] = h_new;
                y_out[idx]   = h_new;
            }
        }
    }
}

// ============================================================================
// Kernel 5: Inline RMSNorm(y, ff.norm) + Fused SwiGLU Gate*Up
//   ff_mid[b, row] = silu(yn @ w_gate[row]) * (yn @ w_up[row])
//   Grid: dim3(64, y_tiles), Block: 256 (8 warps, 2 rows/warp -> 1024 rows)
// ============================================================================

template <bool IS_INT8, int BC_TILE>
__global__ __launch_bounds__(256, 2)
void k_swiglu_gate_up(
    const float* __restrict__ y_in,        // [bc, 512]
    const float* __restrict__ norm_w,      // [512]
    const void* __restrict__ w_gate_data,  // [1024, 512]
    const float* __restrict__ w_gate_scale,// [1024]
    const void* __restrict__ w_up_data,    // [1024, 512]
    const float* __restrict__ w_up_scale,  // [1024]
    float* __restrict__ ff_mid,            // [bc, 1024]
    int bc
) {
    const int b_tile = static_cast<int>(blockIdx.y) * BC_TILE;
    if (b_tile >= bc) return;
    const int bc_cur = min(BC_TILE, bc - b_tile);

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_yn[BC_TILE][512];
    __shared__ float sm_red[BC_TILE][8];
    __shared__ float sm_inv_rms[BC_TILE];

    cta_load_and_rmsnorm_512<BC_TILE>(
        y_in, norm_w, sm_yn, sm_red, sm_inv_rms, b_tile, bc_cur, tid, wid, lane);

    const int row = static_cast<int>(blockIdx.x) * 8 + wid;
    if (row < kDFf) {
        const void* wg_row = IS_INT8
            ? static_cast<const void*>(static_cast<const int8_t*>(w_gate_data) + static_cast<size_t>(row) * kDState)
            : static_cast<const void*>(static_cast<const __nv_bfloat16*>(w_gate_data) + static_cast<size_t>(row) * kDState);
        const void* wu_row = IS_INT8
            ? static_cast<const void*>(static_cast<const int8_t*>(w_up_data) + static_cast<size_t>(row) * kDState)
            : static_cast<const void*>(static_cast<const __nv_bfloat16*>(w_up_data) + static_cast<size_t>(row) * kDState);

        float acc_g[BC_TILE];
        float acc_u[BC_TILE];
        #pragma unroll
        for (int bi = 0; bi < BC_TILE; ++bi) { acc_g[bi] = 0.0f; acc_u[bi] = 0.0f; }

        dot_512_dispatch<IS_INT8, BC_TILE>(wg_row, 0, sm_yn, bc_cur, lane, acc_g);
        dot_512_dispatch<IS_INT8, BC_TILE>(wu_row, 0, sm_yn, bc_cur, lane, acc_u);

        const float sc_g = IS_INT8 ? __ldg(w_gate_scale + row) : 1.0f;
        const float sc_u = IS_INT8 ? __ldg(w_up_scale + row) : 1.0f;

        #pragma unroll
        for (int bi = 0; bi < BC_TILE; ++bi) {
            if (bi < bc_cur) {
                const float g = warp_sum(acc_g[bi]) * sc_g;
                const float u = warp_sum(acc_u[bi]) * sc_u;
                if (lane == 0) {
                    ff_mid[static_cast<size_t>(b_tile + bi) * kDFf + row] = silu_dev(g) * u;
                }
            }
        }
    }
}

// ============================================================================
// Kernel 6: SwiGLU Down Projection + Residual Add: y += ff_mid @ w_down.T
//   Grid: dim3(64, y_tiles), Block: 256 (8 warps, 1 row/warp -> 512 rows)
// ============================================================================

template <bool IS_INT8, int BC_TILE>
__global__ __launch_bounds__(256, 2)
void k_ff_down_res(
    const float* __restrict__ ff_mid,   // [bc, 1024]
    const void* __restrict__ w_data,    // [512, 1024]
    const float* __restrict__ w_scale,  // [512]
    float* __restrict__ y_inout,        // [bc, 512]
    int bc
) {
    const int b_tile = static_cast<int>(blockIdx.y) * BC_TILE;
    if (b_tile >= bc) return;
    const int bc_cur = min(BC_TILE, bc - b_tile);

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;

    __shared__ float sm_m0[BC_TILE][512];
    __shared__ float sm_m1[BC_TILE][512];

    #pragma unroll
    for (int bi = 0; bi < BC_TILE; ++bi) {
        if (bi < bc_cur) {
            const float* mr = ff_mid + static_cast<size_t>(b_tile + bi) * kDFf;
            sm_m0[bi][tid]       = __ldg(mr + tid);
            sm_m0[bi][tid + 256] = __ldg(mr + tid + 256);
            sm_m1[bi][tid]       = __ldg(mr + 512 + tid);
            sm_m1[bi][tid + 256] = __ldg(mr + 512 + tid + 256);
        }
    }
    __syncthreads();

    if (row >= kDState) return;

    const void* w_row = IS_INT8
        ? static_cast<const void*>(static_cast<const int8_t*>(w_data) + static_cast<size_t>(row) * kDFf)
        : static_cast<const void*>(static_cast<const __nv_bfloat16*>(w_data) + static_cast<size_t>(row) * kDFf);

    float acc[BC_TILE];
    #pragma unroll
    for (int bi = 0; bi < BC_TILE; ++bi) acc[bi] = 0.0f;

    dot_512_dispatch<IS_INT8, BC_TILE>(w_row, 0, sm_m0, bc_cur, lane, acc);
    dot_512_dispatch<IS_INT8, BC_TILE>(w_row, 512, sm_m1, bc_cur, lane, acc);

    const float sc = IS_INT8 ? __ldg(w_scale + row) : 1.0f;

    #pragma unroll
    for (int bi = 0; bi < BC_TILE; ++bi) {
        if (bi < bc_cur) {
            const float d = warp_sum(acc[bi]) * sc;
            if (lane == 0) {
                y_inout[static_cast<size_t>(b_tile + bi) * kDState + row] += d;
            }
        }
    }
}

// ============================================================================
// Kernel 7: Fused Output Query q_j [bc, 320] BF16 + Dynamic base_scale + ConfHead
//   Grid: dim3(41, y_tiles), Block: 256 (8 warps)
//     - CTAs 0..39: 40 * 8 = 320 warps -> 1 warp per output dim of q_j[b, 0..319]
//     - CTA  40:    1 warp per batch item bi in [0..bc_cur-1] -> bs_j * logit_scale + conf_j
// ============================================================================

template <bool IS_INT8, int BC_TILE>
__global__ __launch_bounds__(256, 2)
void k_w_out_bs_conf(
    const float* __restrict__ y_in,             // [bc, 512]
    const float* __restrict__ out_norm,         // [512]
    const void* __restrict__ w_out_data,        // [320, 512]
    const float* __restrict__ w_out_scale,      // [320]
    const float* __restrict__ w_out_bias,       // [320]
    const float* __restrict__ gamma_mk,         // [8]
    const float* __restrict__ base_scale,       // [8]
    const float* __restrict__ bs_gate_w,        // [512]
    const float* __restrict__ bs_gate_b,        // [1]
    const float* __restrict__ conf_proj_w,      // [832]
    const float* __restrict__ conf_proj_b,      // [1]
    const int32_t* __restrict__ prev_toks,      // [bc]
    const __nv_bfloat16* __restrict__ mk_embed, // [V_emb, 320]
    int mk_embed_rows,
    __nv_bfloat16* __restrict__ q_bf16_out,     // [bc, 320]
    float* __restrict__ bs_scaled_out,          // [bc]
    float* __restrict__ conf_out,               // [bc] (nullable)
    int bc,
    int j,
    float eff_logit_scale
) {
    const int b_tile = static_cast<int>(blockIdx.y) * BC_TILE;
    if (b_tile >= bc) return;
    const int bc_cur = min(BC_TILE, bc - b_tile);

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    // CTA 40: compute bs_j * eff_logit_scale AND conf_j in parallel (1 warp per bi!)
    if (blockIdx.x == 40) {
        if (wid < bc_cur) {
            const int gbi = b_tile + wid;
            const float* yr = y_in + static_cast<size_t>(gbi) * kDState;
            float bs_dot = 0.0f;
            float cf_dot = 0.0f;
            #pragma unroll
            for (int k = lane; k < kDState; k += 32) {
                const float yv = __ldg(yr + k);
                bs_dot = fmaf(yv, __ldg(bs_gate_w + k), bs_dot);
                cf_dot = fmaf(yv, __ldg(conf_proj_w + k), cf_dot);
            }
            const int ptok = prev_toks[gbi];
            if (conf_out != nullptr && ptok >= 0 && ptok < mk_embed_rows) {
                const __nv_bfloat16* emk = mk_embed + static_cast<size_t>(ptok) * kDMk;
                #pragma unroll
                for (int k = lane; k < kDMk; k += 32) {
                    const float ev = __bfloat162float(__ldg(emk + k));
                    cf_dot = fmaf(ev, __ldg(conf_proj_w + kDState + k), cf_dot);
                }
            }
            bs_dot = warp_sum(bs_dot);
            cf_dot = warp_sum(cf_dot);
            if (lane == 0) {
                const float bs0 = __ldg(base_scale + j);
                const float bs_raw = bs0 + 0.5f * tanhf(bs_dot + __ldg(bs_gate_b));
                const float bs_clamped = fminf(1.5f, fmaxf(0.0f, bs_raw));
                bs_scaled_out[gbi] = bs_clamped * eff_logit_scale;
                if (conf_out != nullptr) {
                    conf_out[gbi] = sigmoid_dev(cf_dot + __ldg(conf_proj_b));
                }
            }
        }
        return;
    }

    // CTAs 0..39: q_j[gbi, row] = bf16(gamma_mk[j] * e_mk[gbi, row] + dot(yn_out, w_out[row]) + w_out_bias[row])
    __shared__ float sm_yn[BC_TILE][512];
    __shared__ float sm_red[BC_TILE][8];
    __shared__ float sm_inv_rms[BC_TILE];

    cta_load_and_rmsnorm_512<BC_TILE>(
        y_in, out_norm, sm_yn, sm_red, sm_inv_rms, b_tile, bc_cur, tid, wid, lane);

    const int row = static_cast<int>(blockIdx.x) * 8 + wid;
    if (row >= kDMk) return;

    const void* w_row = IS_INT8
        ? static_cast<const void*>(static_cast<const int8_t*>(w_out_data) + static_cast<size_t>(row) * kDState)
        : static_cast<const void*>(static_cast<const __nv_bfloat16*>(w_out_data) + static_cast<size_t>(row) * kDState);

    float acc[BC_TILE];
    #pragma unroll
    for (int bi = 0; bi < BC_TILE; ++bi) acc[bi] = 0.0f;

    dot_512_dispatch<IS_INT8, BC_TILE>(w_row, 0, sm_yn, bc_cur, lane, acc);

    const float sc    = IS_INT8 ? __ldg(w_out_scale + row) : 1.0f;
    const float b_val = __ldg(w_out_bias + row);
    const float gmk   = __ldg(gamma_mk + j);

    #pragma unroll
    for (int bi = 0; bi < BC_TILE; ++bi) {
        if (bi < bc_cur) {
            const float dq = warp_sum(acc[bi]) * sc + b_val;
            if (lane == 0) {
                const int gbi = b_tile + bi;
                const int ptok = prev_toks[gbi];
                float ev = 0.0f;
                if (ptok >= 0 && ptok < mk_embed_rows) {
                    ev = __bfloat162float(__ldg(mk_embed + static_cast<size_t>(ptok) * kDMk + row));
                }
                q_bf16_out[static_cast<size_t>(gbi) * kDMk + row] = __float2bfloat16(fmaf(gmk, ev, dq));
            }
        }
    }
}

} // namespace dev

// ============================================================================
// Launchers (100% CUDA-Graph Capturable, Zero Sync, Zero Dynamic Alloc)
// ============================================================================

inline void launch_precompute_ctx(
    const DeviceRefinerWeights& w,
    DeviceRefinerScratch& s,
    const __nv_bfloat16* d_x_norm_chunk, // [bc * 5, 5120] BF16
    int bc,
    cudaStream_t stream
) {
    const int M_tot = bc * kNSlots;
    const auto& wx = w.mats[TID_W_X];
    if (w.use_int8) {
        if (M_tot <= 5) {
            dev::k_bf16_in_k5120_gemv<true, 5, false><<<dim3(64, 1), 256, 0, stream>>>(
                d_x_norm_chunk, nullptr, M_tot, wx.data, wx.scale, s.d_ctx, M_tot, kDState);
        } else {
            const int yt = (M_tot + 7) / 8;
            dev::k_bf16_in_k5120_gemv<true, 8, false><<<dim3(64, yt), 256, 0, stream>>>(
                d_x_norm_chunk, nullptr, M_tot, wx.data, wx.scale, s.d_ctx, M_tot, kDState);
        }
    } else {
        if (M_tot <= 5) {
            dev::k_bf16_in_k5120_gemv<false, 5, false><<<dim3(64, 1), 256, 0, stream>>>(
                d_x_norm_chunk, nullptr, M_tot, wx.data, nullptr, s.d_ctx, M_tot, kDState);
        } else {
            const int yt = (M_tot + 7) / 8;
            dev::k_bf16_in_k5120_gemv<false, 8, false><<<dim3(64, yt), 256, 0, stream>>>(
                d_x_norm_chunk, nullptr, M_tot, wx.data, nullptr, s.d_ctx, M_tot, kDState);
        }
    }
}

namespace detail_launch {

template <bool IS_INT8, int BC_TILE>
inline void launch_step_impl(
    const DeviceRefinerWeights& w,
    DeviceRefinerScratch& s,
    const int32_t* d_prev_toks,
    const __nv_bfloat16* d_mk_embed,
    int mk_embed_rows,
    const __nv_bfloat16* d_embed_weight,
    int embed_rows,
    float* d_conf_out,
    int bc,
    int j,
    cudaStream_t stream
) {
    const int yt = (bc + BC_TILE - 1) / BC_TILE;
    const int h_is_zero = (j == 0) ? 1 : 0;
    const float eff_ls = w.h_logit_scale[j];

    // 1. tok_bn[bc, 256] = embed[prev_tok] @ w_tok_down.T
    const auto& wtd = w.mats[TID_W_TOK_DOWN];
    if constexpr (BC_TILE == 1) {
        dev::k_bf16_in_k5120_gemv_m1<IS_INT8><<<64, 128, 0, stream>>>(
            d_embed_weight, d_prev_toks, embed_rows, wtd.data, wtd.scale, s.d_tok_bn, kDTokBn);
    } else {
        dev::k_bf16_in_k5120_gemv<IS_INT8, BC_TILE, true><<<dim3(32, yt), 256, 0, stream>>>(
            d_embed_weight, d_prev_toks, embed_rows, wtd.data, wtd.scale, s.d_tok_bn, bc, kDTokBn);
    }

    // 2. u_raw[bc, 512] = slot_mix*ctx + pos_emb + e_mk@w_mk_in.T + tok_bn@w_tok_up.T
    const auto& wmk = w.mats[TID_W_MK_IN];
    const auto& wtu = w.mats[TID_W_TOK_UP];
    dev::k_input_fuse<IS_INT8, BC_TILE><<<dim3(64, yt), 256, 0, stream>>>(
        s.d_ctx, w.d_slot_mix, w.d_pos_emb, d_prev_toks, d_mk_embed, mk_embed_rows,
        s.d_tok_bn, wmk.data, wmk.scale, wtu.data, wtu.scale, s.d_u_raw, bc, j);

    // 3. Inline RMSNorm(u_raw, in_norm) + GRU [z, r] (128 CTAs x 8 warps = 1024 rows -> 1 row/warp)
    const auto& wzr = w.mats[TID_GRU_ZR_W];
    dev::k_gru_zr<IS_INT8, BC_TILE><<<dim3(128, yt), 256, 0, stream>>>(
        s.d_u_raw, w.d_in_norm, s.d_h, wzr.data, wzr.scale, w.d_gru_zr_b,
        s.d_u, s.d_z, s.d_rh, bc, h_is_zero);

    // 4. GRU n + h_new -> d_h, d_y
    const auto& wn = w.mats[TID_GRU_N_W];
    dev::k_gru_n_update<IS_INT8, BC_TILE><<<dim3(64, yt), 256, 0, stream>>>(
        s.d_u, s.d_rh, s.d_z, wn.data, wn.scale, w.d_gru_n_b, s.d_h, s.d_y, bc, h_is_zero);

    // 5-8. 2x SwiGLU blocks (512 -> 1024 -> 512) with inline RMSNorm (128 CTAs -> 1 row/warp)
    const int gate_ids[2] = {TID_FF0_W_GATE, TID_FF1_W_GATE};
    const int up_ids[2]   = {TID_FF0_W_UP,   TID_FF1_W_UP};
    const int down_ids[2] = {TID_FF0_W_DOWN, TID_FF1_W_DOWN};
    for (int l = 0; l < kNFfLayers; ++l) {
        const auto& wg = w.mats[static_cast<size_t>(gate_ids[l])];
        const auto& wu = w.mats[static_cast<size_t>(up_ids[l])];
        const auto& wd = w.mats[static_cast<size_t>(down_ids[l])];
        dev::k_swiglu_gate_up<IS_INT8, BC_TILE><<<dim3(128, yt), 256, 0, stream>>>(
            s.d_y, w.d_ff_norm[l], wg.data, wg.scale, wu.data, wu.scale, s.d_ff_mid, bc);
        dev::k_ff_down_res<IS_INT8, BC_TILE><<<dim3(64, yt), 256, 0, stream>>>(
            s.d_ff_mid, wd.data, wd.scale, s.d_y, bc);
    }

    // 9. Fused q_j [bc, 320] BF16 + bs_j * logit_scale[j] + conf_j
    const auto& wo = w.mats[TID_W_OUT_W];
    dev::k_w_out_bs_conf<IS_INT8, BC_TILE><<<dim3(41, yt), 256, 0, stream>>>(
        s.d_y, w.d_out_norm, wo.data, wo.scale, w.d_w_out_b,
        w.d_gamma_mk, w.d_base_scale, w.d_bs_gate_w, w.d_bs_gate_b,
        w.d_conf_proj_w, w.d_conf_proj_b,
        d_prev_toks, d_mk_embed, mk_embed_rows,
        s.d_q_bf16, s.d_bs_scaled, d_conf_out, bc, j, eff_ls);
}

} // namespace detail_launch

inline void launch_step(
    const DeviceRefinerWeights& w,
    DeviceRefinerScratch& s,
    const int32_t* d_prev_toks,
    const __nv_bfloat16* d_mk_embed,
    int mk_embed_rows,
    const __nv_bfloat16* d_embed_weight,
    int embed_rows,
    float* d_conf_out, // nullable (e.g. d_dspark_conf_)
    int bc,
    int j,
    cudaStream_t stream
) {
    if (w.use_int8) {
        if (bc == 1) {
            detail_launch::launch_step_impl<true, 1>(
                w, s, d_prev_toks, d_mk_embed, mk_embed_rows, d_embed_weight, embed_rows, d_conf_out, bc, j, stream);
        } else if (bc <= 4) {
            detail_launch::launch_step_impl<true, 4>(
                w, s, d_prev_toks, d_mk_embed, mk_embed_rows, d_embed_weight, embed_rows, d_conf_out, bc, j, stream);
        } else {
            detail_launch::launch_step_impl<true, 8>(
                w, s, d_prev_toks, d_mk_embed, mk_embed_rows, d_embed_weight, embed_rows, d_conf_out, bc, j, stream);
        }
    } else {
        if (bc == 1) {
            detail_launch::launch_step_impl<false, 1>(
                w, s, d_prev_toks, d_mk_embed, mk_embed_rows, d_embed_weight, embed_rows, d_conf_out, bc, j, stream);
        } else if (bc <= 4) {
            detail_launch::launch_step_impl<false, 4>(
                w, s, d_prev_toks, d_mk_embed, mk_embed_rows, d_embed_weight, embed_rows, d_conf_out, bc, j, stream);
        } else {
            detail_launch::launch_step_impl<false, 8>(
                w, s, d_prev_toks, d_mk_embed, mk_embed_rows, d_embed_weight, embed_rows, d_conf_out, bc, j, stream);
        }
    }
}

#endif // __CUDACC__

} // namespace causal_refiner
} // namespace ds41
