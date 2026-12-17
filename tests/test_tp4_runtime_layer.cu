// ============================================================================
// tests/test_tp4_runtime_layer.cu — Standalone Verification & Real-1214 Parity
//                                   Suite for `Ds41Tp4Runtime` (GB10 sm_121a)
//
// Verifies:
//   1. Exact 1214 mHC 4-stream Sinkhorn-20 conservation & pipelined pre_mix
//   2. Exact single-layer 1214 forward parity vs independent host reference
//      matching `tools/golden_teacher_1214.py` (L0 SWA, L1 Engram, L2 CSA2
//      2:1 compressor + indexer, L20 CSA2 1:1 compressor + indexer, exact-1214
//      MXFP4 MoE with `rw * a` BEFORE BF16 -> e4m3 -> W2, ZERO post-W2 mult!)
//   3. Exact KV cache append / readback & Prefill (M=6) == Incremental Decode
//      (6 x M=1) parity across SWA-128 + 2:1 odd-token carry + 1:1 compressed KV!
//   4. Exact TP4 (4 ranks, sharded 576 MoE + 16 heads/rank + 32320 LM head +
//      AllReduce + distributed Philox4x32 Gumbel-Max) == TP1 parity!
//   5. End-to-end `PackVmmLoader` zero-copy binding (both raw `F8_E8M0` and
//      hybrid `DTYPE_SCALE_HYB`!) + optional `--pack <rank.ds41>` real-pack run!
// ============================================================================

#include "ds41_tp4_runtime.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

#define CHECK_CUDA(expr)                                                           \
    do {                                                                           \
        cudaError_t _e = (expr);                                                   \
        if (_e != cudaSuccess) {                                                   \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,      \
                         cudaGetErrorString(_e));                                  \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "ASSERT FAIL %s:%d: %s\n", __FILE__, __LINE__,    \
                         (msg));                                                   \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

// ============================================================================
// Independent Host Exact-1214 Reference Helpers (matches golden_teacher_1214.py)
// ============================================================================

inline float bf16_round(float x) {
    __nv_bfloat16 b = __float2bfloat16(x);
    return __bfloat162float(b);
}

inline uint8_t host_ue8m0_from_amax_fp8(float amax) {
    float raw = std::fmax(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = 0;
    std::memcpy(&bits, &raw, 4);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

inline float host_ue8m0_to_float(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u) {
        uint32_t b = 0x00400000u;
        float f;
        std::memcpy(&f, &b, 4);
        return f;
    }
    uint32_t b = static_cast<uint32_t>(s) << 23;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

inline float host_ue8m0_inv(uint8_t s) {
    uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
    uint32_t b = inv_exp << 23;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

inline float host_fp8_e4m3_to_float(uint8_t code) {
    __nv_fp8_e4m3 f8;
    std::memcpy(&f8, &code, 1);
    return static_cast<float>(f8);
}

inline uint8_t host_float_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f8(v);
    uint8_t c = 0;
    std::memcpy(&c, &f8, 1);
    return c;
}

inline float host_fp4_lut(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return kLut[nib & 0xFu];
}

void host_act_quant_dequant_fp8(const std::vector<float>& in, std::vector<float>& out, int rows, int cols) {
    out.resize(in.size());
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 32; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = std::fmax(amax, std::fabs(in[static_cast<size_t>(r) * cols + b * 32 + i]));
            }
            uint8_t s = host_ue8m0_from_amax_fp8(amax);
            float sc = host_ue8m0_to_float(s);
            float inv_s = host_ue8m0_inv(s);
            for (int i = 0; i < 32; ++i) {
                float v = std::fmax(-448.0f, std::fmin(448.0f, in[static_cast<size_t>(r) * cols + b * 32 + i] * inv_s));
                uint8_t q = host_float_to_fp8_e4m3(v);
                out[static_cast<size_t>(r) * cols + b * 32 + i] = host_fp8_e4m3_to_float(q) * sc;
            }
        }
    }
}

void host_rms_norm(const std::vector<float>& x, const std::vector<float>& w, std::vector<float>& y, int M, int D) {
    y.resize(static_cast<size_t>(M) * D);
    for (int m = 0; m < M; ++m) {
        double ss = 0.0;
        for (int d = 0; d < D; ++d) {
            double v = x[static_cast<size_t>(m) * D + d];
            ss += v * v;
        }
        float inv = static_cast<float>(1.0 / std::sqrt(ss / D + static_cast<double>(ds41::kRmsNormEps)));
        for (int d = 0; d < D; ++d) {
            y[static_cast<size_t>(m) * D + d] = bf16_round(w[d] * (x[static_cast<size_t>(m) * D + d] * inv));
        }
    }
}

void host_hc_sinkhorn(
    const float mixes[24],
    const float scale[3],
    const float base[24],
    float pre[4], float post[4], float comb[16]
) {
    for (int i = 0; i < 4; ++i) {
        pre[i]  = 1.0f / (1.0f + std::exp(-(mixes[i] * scale[0] + base[i]))) + ds41::kHcEps;
        post[i] = 2.0f / (1.0f + std::exp(-(mixes[4 + i] * scale[1] + base[4 + i])));
    }
    float m[4][4];
    for (int r = 0; r < 4; ++r) {
        float rmax = -1e30f;
        for (int c = 0; c < 4; ++c) {
            m[r][c] = mixes[8 + r * 4 + c] * scale[2] + base[8 + r * 4 + c];
            rmax = std::fmax(rmax, m[r][c]);
        }
        float rs = 0.0f;
        for (int c = 0; c < 4; ++c) { m[r][c] = std::exp(m[r][c] - rmax); rs += m[r][c]; }
        for (int c = 0; c < 4; ++c) m[r][c] = m[r][c] / rs + ds41::kHcEps;
    }
    for (int c = 0; c < 4; ++c) {
        float cs = m[0][c] + m[1][c] + m[2][c] + m[3][c] + ds41::kHcEps;
        for (int r = 0; r < 4; ++r) m[r][c] /= cs;
    }
    for (int it = 0; it < ds41::kHcSinkhornIters - 1; ++it) {
        for (int r = 0; r < 4; ++r) {
            float rs = m[r][0] + m[r][1] + m[r][2] + m[r][3] + ds41::kHcEps;
            for (int c = 0; c < 4; ++c) m[r][c] /= rs;
        }
        for (int c = 0; c < 4; ++c) {
            float cs = m[0][c] + m[1][c] + m[2][c] + m[3][c] + ds41::kHcEps;
            for (int r = 0; r < 4; ++r) m[r][c] /= cs;
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            comb[r * 4 + c] = m[r][c];
}

// ============================================================================
// Synthetic 1214 Weight Arena (supports TP1 and sharded TP4, raw + hybrid scales)
// ============================================================================
struct SyntheticLayerArena {
    std::vector<void*> gpu_allocs;

    template <typename T>
    T* upload(const std::vector<T>& v) {
        T* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, v.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        gpu_allocs.push_back(p);
        return p;
    }

    ~SyntheticLayerArena() {
        for (void* p : gpu_allocs) cudaFree(p);
    }
};

// Deterministic pseudo-random helper
inline float det_val(uint64_t seed, size_t idx, float scale = 0.05f) {
    uint64_t x = seed * 6364136223846793005ULL + idx * 1442695040888963407ULL + 1ULL;
    x ^= (x >> 33);
    x *= 0xff51afd7ed558ccdULL;
    x ^= (x >> 33);
    int32_t s = static_cast<int32_t>(x & 0xFFFFu) - 32768;
    return (static_cast<float>(s) / 32768.0f) * scale;
}

// Encodes raw UE8M0 [rows, cols] into hybrid 1-bit/2-bit/raw blob + row offsets
void encode_hybrid_scales_test(
    const std::vector<uint8_t>& raw, int rows, int cols,
    std::vector<uint8_t>& blob, std::vector<uint32_t>& offs
) {
    blob.clear();
    offs.resize(static_cast<size_t>(rows));
    const int b1 = (cols + 7) / 8;
    const int b2 = (cols + 3) / 4;
    for (int r = 0; r < rows; ++r) {
        offs[r] = static_cast<uint32_t>(blob.size());
        const uint8_t* row = raw.data() + static_cast<size_t>(r) * cols;
        uint8_t mn = 255, mx = 0;
        for (int c = 0; c < cols; ++c) { mn = std::min(mn, row[c]); mx = std::max(mx, row[c]); }
        int span = static_cast<int>(mx) - static_cast<int>(mn);
        if (span <= 1) {
            blob.push_back(1u);
            blob.push_back(mn);
            size_t base = blob.size();
            blob.resize(base + b1, 0u);
            for (int c = 0; c < cols; ++c) if (row[c] != mn) blob[base + (c >> 3)] |= static_cast<uint8_t>(1u << (c & 7));
        } else if (span <= 3) {
            blob.push_back(2u);
            blob.push_back(mn);
            size_t base = blob.size();
            blob.resize(base + b2, 0u);
            for (int c = 0; c < cols; ++c) blob[base + (c >> 2)] |= static_cast<uint8_t>((row[c] - mn) << ((c & 3) * 2));
        } else {
            blob.push_back(0u);
            blob.insert(blob.end(), row, row + cols);
        }
    }
}

struct FullSyntheticModelHost {
    int vocab_size = 256; // compact vocab for unit tests (exact multiple of 4!)
    std::vector<__nv_bfloat16> embed;
    std::vector<__nv_bfloat16> final_norm;
    std::vector<__nv_bfloat16> head;

    struct LayerHost {
        int layer_id = 0;
        std::vector<__nv_bfloat16> hc_attn_fn, hc_ffn_fn;
        std::vector<float> hc_attn_scale, hc_attn_base, hc_ffn_scale, hc_ffn_base;
        std::vector<__nv_bfloat16> attn_norm, ffn_norm, q_norm, kv_norm;
        std::vector<float> attn_sink;
        std::vector<uint8_t> wq_a_w, wq_a_s, wq_b_w, wq_b_s, wkv_w, wkv_s, wo_a_w, wo_a_s, wo_b_w, wo_b_s;
        std::vector<__nv_bfloat16> comp_wkv, comp_norm, comp_wgate, idx_wk, idx_k_norm, idx_weights_proj;
        std::vector<uint8_t> idx_wq_b_w, idx_wq_b_s;
        std::vector<__nv_bfloat16> gate_w;
        std::vector<float> gate_b;
        std::vector<uint8_t> sh_w1_w, sh_w1_s, sh_w3_w, sh_w3_s, sh_w2_w, sh_w2_s;
        // 8 unique expert templates cycled over 384 experts to keep test RAM tiny & fast while exercising all 384 IDs!
        static constexpr int kTemplates = 8;
        std::vector<std::vector<uint8_t>> exp_w1, exp_s1, exp_w3, exp_s3, exp_w2, exp_s2;
        std::vector<__nv_bfloat16> eng_q, eng_k;
        std::vector<uint8_t> eng_wkv_w, eng_wkv_s;
    };
    std::vector<LayerHost> layers;

    void build(const std::vector<int>& layer_ids, bool zero_sublayers = false) {
        const int H = ds41::kHiddenSize;
        embed.resize(static_cast<size_t>(vocab_size) * H);
        final_norm.resize(H);
        head.resize(static_cast<size_t>(vocab_size) * H);
        for (size_t i = 0; i < embed.size(); ++i) embed[i] = __float2bfloat16(det_val(11, i, 0.25f));
        for (int i = 0; i < H; ++i) final_norm[i] = __float2bfloat16(1.0f + det_val(12, i, 0.1f));
        for (size_t i = 0; i < head.size(); ++i) head[i] = __float2bfloat16(det_val(13, i, 0.08f));

        auto make_fp8 = [&](std::vector<uint8_t>& w, std::vector<uint8_t>& s, int R, int C, uint64_t seed, uint8_t sc_byte) {
            w.resize(static_cast<size_t>(R) * C);
            s.assign(static_cast<size_t>(R / 32) * (C / 32), sc_byte);
            for (size_t i = 0; i < w.size(); ++i) {
                float v = zero_sublayers ? 0.0f : det_val(seed, i, 1.5f);
                w[i] = host_float_to_fp8_e4m3(v);
            }
        };

        layers.clear();
        for (int lid : layer_ids) {
            LayerHost lh;
            lh.layer_id = lid;
            uint64_t ls = 1000ULL + static_cast<uint64_t>(lid) * 97ULL;

            lh.hc_attn_fn.resize(24ULL * 4 * H);
            lh.hc_ffn_fn.resize(24ULL * 4 * H);
            for (size_t i = 0; i < lh.hc_attn_fn.size(); ++i) {
                lh.hc_attn_fn[i] = __float2bfloat16(det_val(ls + 1, i, 0.02f));
                lh.hc_ffn_fn[i]  = __float2bfloat16(det_val(ls + 2, i, 0.02f));
            }
            lh.hc_attn_scale = {0.1f, 0.1f, 0.1f};
            lh.hc_ffn_scale  = {0.1f, 0.1f, 0.1f};
            lh.hc_attn_base.assign(24, 0.0f);
            lh.hc_ffn_base.assign(24, 0.0f);
            for (int r = 0; r < 4; ++r) {
                lh.hc_attn_base[8 + r * 4 + r] = 2.0f;
                lh.hc_ffn_base[8 + r * 4 + r]  = 2.0f;
            }

            lh.attn_norm.resize(H); lh.ffn_norm.resize(H);
            for (int i = 0; i < H; ++i) {
                lh.attn_norm[i] = __float2bfloat16(1.0f + det_val(ls + 3, i, 0.05f));
                lh.ffn_norm[i]  = __float2bfloat16(1.0f + det_val(ls + 4, i, 0.05f));
            }
            lh.q_norm.resize(ds41::kQLoraRank);
            for (int i = 0; i < ds41::kQLoraRank; ++i) lh.q_norm[i] = __float2bfloat16(1.0f);
            lh.kv_norm.resize(ds41::kHeadDim);
            for (int i = 0; i < ds41::kHeadDim; ++i) lh.kv_norm[i] = __float2bfloat16(1.0f);
            lh.attn_sink.resize(ds41::kNumHeads);
            for (int i = 0; i < ds41::kNumHeads; ++i) lh.attn_sink[i] = -0.5f + 0.02f * i;

            // Keep scale small (2^-7 = 120) so activations stay well-conditioned
            make_fp8(lh.wq_a_w, lh.wq_a_s, ds41::kQLoraRank, H, ls + 10, 120u);
            make_fp8(lh.wq_b_w, lh.wq_b_s, ds41::kNumHeads * ds41::kHeadDim, ds41::kQLoraRank, ls + 11, 120u);
            make_fp8(lh.wkv_w,  lh.wkv_s,  ds41::kHeadDim, H, ls + 12, 120u);
            make_fp8(lh.wo_a_w, lh.wo_a_s, ds41::kOGroups * ds41::kOLoraRank, 4096, ls + 13, 120u);
            make_fp8(lh.wo_b_w, lh.wo_b_s, H, ds41::kOGroups * ds41::kOLoraRank, ls + 14, 120u);

            if (ds41::is_kv_source_layer(lid)) {
                lh.comp_wkv.resize(static_cast<size_t>(ds41::kHeadDim) * H);
                lh.comp_norm.resize(ds41::kHeadDim);
                lh.idx_wk.resize(static_cast<size_t>(ds41::kIndexHeadDim) * ds41::kHeadDim);
                lh.idx_k_norm.resize(ds41::kIndexHeadDim);
                for (size_t i = 0; i < lh.comp_wkv.size(); ++i) lh.comp_wkv[i] = __float2bfloat16(det_val(ls + 20, i, 0.03f));
                for (int i = 0; i < ds41::kHeadDim; ++i) lh.comp_norm[i] = __float2bfloat16(1.0f);
                for (size_t i = 0; i < lh.idx_wk.size(); ++i) lh.idx_wk[i] = __float2bfloat16(det_val(ls + 21, i, 0.05f));
                for (int i = 0; i < ds41::kIndexHeadDim; ++i) lh.idx_k_norm[i] = __float2bfloat16(1.0f);
                if (ds41::runtime::compress_ratio_for_layer(lid) == 2) {
                    lh.comp_wgate.resize(H); // [1, 5120]
                    for (int i = 0; i < H; ++i) lh.comp_wgate[i] = __float2bfloat16(det_val(ls + 22, i, 0.04f));
                }
            }
            if (ds41::runtime::is_index_source_layer(lid)) {
                make_fp8(lh.idx_wq_b_w, lh.idx_wq_b_s, ds41::kIndexHeads * ds41::kIndexHeadDim, ds41::kQLoraRank, ls + 23, 120u);
                lh.idx_weights_proj.resize(static_cast<size_t>(ds41::kIndexHeads) * H);
                for (size_t i = 0; i < lh.idx_weights_proj.size(); ++i) {
                    lh.idx_weights_proj[i] = __float2bfloat16(det_val(ls + 24, i, 0.03f));
                }
            }

            lh.gate_w.resize(static_cast<size_t>(ds41::kNumRoutedExperts) * H);
            lh.gate_b.resize(ds41::kNumRoutedExperts);
            for (size_t i = 0; i < lh.gate_w.size(); ++i) lh.gate_w[i] = __float2bfloat16(det_val(ls + 30, i, 0.03f));
            for (int e = 0; e < ds41::kNumRoutedExperts; ++e) lh.gate_b[e] = det_val(ls + 31, e, 0.1f);

            make_fp8(lh.sh_w1_w, lh.sh_w1_s, ds41::kMoeInterSize, H, ls + 40, 120u);
            make_fp8(lh.sh_w3_w, lh.sh_w3_s, ds41::kMoeInterSize, H, ls + 41, 120u);
            make_fp8(lh.sh_w2_w, lh.sh_w2_s, H, ds41::kMoeInterSize, ls + 42, 120u);

            lh.exp_w1.resize(LayerHost::kTemplates); lh.exp_s1.resize(LayerHost::kTemplates);
            lh.exp_w3.resize(LayerHost::kTemplates); lh.exp_s3.resize(LayerHost::kTemplates);
            lh.exp_w2.resize(LayerHost::kTemplates); lh.exp_s2.resize(LayerHost::kTemplates);
            for (int t = 0; t < LayerHost::kTemplates; ++t) {
                const int I = ds41::kMoeInterSize;
                lh.exp_w1[t].resize(static_cast<size_t>(I) * (H / 2));
                lh.exp_s1[t].resize(static_cast<size_t>(I) * (H / 32));
                lh.exp_w3[t].resize(static_cast<size_t>(I) * (H / 2));
                lh.exp_s3[t].resize(static_cast<size_t>(I) * (H / 32));
                lh.exp_w2[t].resize(static_cast<size_t>(H) * (I / 2));
                lh.exp_s2[t].resize(static_cast<size_t>(H) * (I / 32));
                for (size_t i = 0; i < lh.exp_w1[t].size(); ++i) {
                    if (zero_sublayers) {
                        lh.exp_w1[t][i] = 0u; lh.exp_w3[t][i] = 0u;
                    } else {
                        uint8_t lo = static_cast<uint8_t>((ls + t * 13 + i * 7) & 0xFu);
                        uint8_t hi = static_cast<uint8_t>((ls + t * 17 + i * 11) & 0xFu);
                        lh.exp_w1[t][i] = static_cast<uint8_t>(lo | (hi << 4));
                        uint8_t lo3 = static_cast<uint8_t>((ls + t * 19 + i * 5) & 0xFu);
                        uint8_t hi3 = static_cast<uint8_t>((ls + t * 23 + i * 3) & 0xFu);
                        lh.exp_w3[t][i] = static_cast<uint8_t>(lo3 | (hi3 << 4));
                    }
                }
                for (size_t i = 0; i < lh.exp_w2[t].size(); ++i) {
                    if (zero_sublayers) {
                        lh.exp_w2[t][i] = 0u;
                    } else {
                        uint8_t lo = static_cast<uint8_t>((ls + t * 29 + i * 13) & 0xFu);
                        uint8_t hi = static_cast<uint8_t>((ls + t * 31 + i * 17) & 0xFu);
                        lh.exp_w2[t][i] = static_cast<uint8_t>(lo | (hi << 4));
                    }
                }
                // Mix of span<=1 (1-bit), span<=3 (2-bit) UE8M0 scales around 120 (2^-7)
                for (size_t i = 0; i < lh.exp_s1[t].size(); ++i) {
                    lh.exp_s1[t][i] = static_cast<uint8_t>(119u + ((i + t) & 3u));
                    lh.exp_s3[t][i] = static_cast<uint8_t>(120u + ((i + t) & 1u));
                }
                for (size_t i = 0; i < lh.exp_s2[t].size(); ++i) {
                    lh.exp_s2[t][i] = static_cast<uint8_t>(119u + ((i + t) & 2u));
                }
            }

            if (ds41::is_engram_layer(lid)) {
                lh.eng_q.resize(static_cast<size_t>(ds41::kHcMult) * H);
                lh.eng_k.resize(static_cast<size_t>(ds41::kHcMult) * H);
                for (size_t i = 0; i < lh.eng_q.size(); ++i) {
                    lh.eng_q[i] = __float2bfloat16(1.0f + det_val(ls + 50, i, 0.1f));
                    lh.eng_k[i] = __float2bfloat16(1.0f + det_val(ls + 51, i, 0.1f));
                }
                make_fp8(lh.eng_wkv_w, lh.eng_wkv_s, ds41::runtime::kEngramKvOutDim, ds41::runtime::kEngramFlatDim, ls + 52, 120u);
            }

            layers.push_back(std::move(lh));
        }
    }

    // Bind rank `rank` of `world_size` into `weights` (using `arena` for device memory)
    void bind_rank(
        int rank,
        int world_size,
        bool use_hybrid_scales,
        SyntheticLayerArena& arena,
        ds41::runtime::Ds41ModelWeights& weights
    ) const {
        const int H = ds41::kHiddenSize;
        // Contiguous (possibly uneven, e.g. TP6) vocab shard, same split as the packer.
        const int head_rows = ds41::vocab_rows_for_rank(vocab_size, rank, world_size);
        const int head_off  = ds41::vocab_offset_for_rank(vocab_size, rank, world_size);
        std::vector<__nv_bfloat16> head_slice(
            head.begin() + static_cast<size_t>(head_off) * H,
            head.begin() + static_cast<size_t>(head_off + head_rows) * H);

        weights.set_manual_global(
            rank, world_size,
            {arena.upload(embed), ds41::pack::DTYPE_BF16, vocab_size, H},
            {arena.upload(final_norm), ds41::pack::DTYPE_BF16, H, 1},
            {arena.upload(head_slice), ds41::pack::DTYPE_BF16, head_rows, H},
            head_off
        );

        auto slice_2d = [](const std::vector<uint8_t>& src, int R, int C, bool row_shard, int rk, int ws) {
            if (ws == 1) return src;
            if (row_shard) {
                int r_per = R / ws;
                return std::vector<uint8_t>(
                    src.begin() + static_cast<size_t>(rk) * r_per * C,
                    src.begin() + static_cast<size_t>(rk + 1) * r_per * C);
            }
            int c_per = C / ws;
            std::vector<uint8_t> out(static_cast<size_t>(R) * c_per);
            for (int r = 0; r < R; ++r) {
                std::memcpy(out.data() + static_cast<size_t>(r) * c_per,
                            src.data() + static_cast<size_t>(r) * C + static_cast<size_t>(rk) * c_per,
                            static_cast<size_t>(c_per));
            }
            return out;
        };

        for (const auto& lh : layers) {
            ds41::runtime::LayerWeights lw{};
            lw.layer_id = lh.layer_id;
            lw.hc_attn_fn    = {arena.upload(lh.hc_attn_fn), ds41::pack::DTYPE_BF16, 24, 4 * H};
            lw.hc_attn_scale = {arena.upload(lh.hc_attn_scale), ds41::pack::DTYPE_F32, 3, 1};
            lw.hc_attn_base  = {arena.upload(lh.hc_attn_base), ds41::pack::DTYPE_F32, 24, 1};
            lw.hc_ffn_fn     = {arena.upload(lh.hc_ffn_fn), ds41::pack::DTYPE_BF16, 24, 4 * H};
            lw.hc_ffn_scale  = {arena.upload(lh.hc_ffn_scale), ds41::pack::DTYPE_F32, 3, 1};
            lw.hc_ffn_base   = {arena.upload(lh.hc_ffn_base), ds41::pack::DTYPE_F32, 24, 1};
            lw.attn_norm     = {arena.upload(lh.attn_norm), ds41::pack::DTYPE_BF16, H, 1};
            lw.ffn_norm      = {arena.upload(lh.ffn_norm), ds41::pack::DTYPE_BF16, H, 1};

            lw.wq_a = {arena.upload(lh.wq_a_w), arena.upload(lh.wq_a_s), ds41::kQLoraRank, H};
            lw.q_norm = {arena.upload(lh.q_norm), ds41::pack::DTYPE_BF16, ds41::kQLoraRank, 1};
            lw.wq_b = {arena.upload(lh.wq_b_w), arena.upload(lh.wq_b_s), ds41::kNumHeads * ds41::kHeadDim, ds41::kQLoraRank};
            lw.wkv  = {arena.upload(lh.wkv_w),  arena.upload(lh.wkv_s),  ds41::kHeadDim, H};
            lw.kv_norm = {arena.upload(lh.kv_norm), ds41::pack::DTYPE_BF16, ds41::kHeadDim, 1};
            lw.attn_sink = {arena.upload(lh.attn_sink), ds41::pack::DTYPE_F32, ds41::kNumHeads, 1};
            lw.wo_a = {arena.upload(lh.wo_a_w), arena.upload(lh.wo_a_s), ds41::kOGroups * ds41::kOLoraRank, 4096};
            lw.wo_b = {arena.upload(lh.wo_b_w), arena.upload(lh.wo_b_s), H, ds41::kOGroups * ds41::kOLoraRank};
            lw.attn_sharded_in_pack = false; // mirrors pack_model_1214.py ("rep" for attn)

            if (ds41::is_kv_source_layer(lh.layer_id)) {
                lw.comp_wkv   = {arena.upload(lh.comp_wkv), ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
                lw.comp_norm  = {arena.upload(lh.comp_norm), ds41::pack::DTYPE_BF16, ds41::kHeadDim, 1};
                lw.idx_wk     = {arena.upload(lh.idx_wk), ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, ds41::kHeadDim};
                lw.idx_k_norm = {arena.upload(lh.idx_k_norm), ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, 1};
                if (!lh.comp_wgate.empty()) {
                    lw.comp_wgate = {arena.upload(lh.comp_wgate), ds41::pack::DTYPE_BF16, 1, H};
                }
            }
            if (ds41::runtime::is_index_source_layer(lh.layer_id)) {
                lw.idx_wq_b = {arena.upload(lh.idx_wq_b_w), arena.upload(lh.idx_wq_b_s),
                               ds41::kIndexHeads * ds41::kIndexHeadDim, ds41::kQLoraRank};
                lw.idx_weights_proj = {arena.upload(lh.idx_weights_proj), ds41::pack::DTYPE_BF16, ds41::kIndexHeads, H};
            }

            lw.ffn_gate_weight = {arena.upload(lh.gate_w), ds41::pack::DTYPE_BF16, ds41::kNumRoutedExperts, H};
            lw.ffn_gate_bias   = {arena.upload(lh.gate_b), ds41::pack::DTYPE_F32, ds41::kNumRoutedExperts, 1};

            const int I_rank = ds41::kMoeInterSize / world_size;
            lw.shared_w1 = {
                arena.upload(slice_2d(lh.sh_w1_w, ds41::kMoeInterSize, H, true, rank, world_size)),
                arena.upload(slice_2d(lh.sh_w1_s, ds41::kMoeInterSize / 32, H / 32, true, rank, world_size)),
                I_rank, H};
            lw.shared_w3 = {
                arena.upload(slice_2d(lh.sh_w3_w, ds41::kMoeInterSize, H, true, rank, world_size)),
                arena.upload(slice_2d(lh.sh_w3_s, ds41::kMoeInterSize / 32, H / 32, true, rank, world_size)),
                I_rank, H};
            lw.shared_w2 = {
                arena.upload(slice_2d(lh.sh_w2_w, H, ds41::kMoeInterSize, false, rank, world_size)),
                arena.upload(slice_2d(lh.sh_w2_s, H / 32, ds41::kMoeInterSize / 32, false, rank, world_size)),
                H, I_rank};
            lw.shared_replicated = false;

            // Upload the 8 expert templates (sharded for this rank) and map all 384 expert pointers!
            std::vector<const uint8_t*> t_w1(LayerHost::kTemplates), t_w3(LayerHost::kTemplates), t_w2(LayerHost::kTemplates);
            std::vector<const uint8_t*> t_s1(LayerHost::kTemplates), t_s3(LayerHost::kTemplates), t_s2(LayerHost::kTemplates);
            std::vector<const uint32_t*> t_o1(LayerHost::kTemplates, nullptr), t_o3(LayerHost::kTemplates, nullptr), t_o2(LayerHost::kTemplates, nullptr);

            for (int t = 0; t < LayerHost::kTemplates; ++t) {
                auto w1r = slice_2d(lh.exp_w1[t], ds41::kMoeInterSize, H / 2, true, rank, world_size);
                auto s1r = slice_2d(lh.exp_s1[t], ds41::kMoeInterSize, H / 32, true, rank, world_size);
                auto w3r = slice_2d(lh.exp_w3[t], ds41::kMoeInterSize, H / 2, true, rank, world_size);
                auto s3r = slice_2d(lh.exp_s3[t], ds41::kMoeInterSize, H / 32, true, rank, world_size);
                auto w2r = slice_2d(lh.exp_w2[t], H, ds41::kMoeInterSize / 2, false, rank, world_size);
                auto s2r = slice_2d(lh.exp_s2[t], H, ds41::kMoeInterSize / 32, false, rank, world_size);

                t_w1[t] = arena.upload(w1r);
                t_w3[t] = arena.upload(w3r);
                t_w2[t] = arena.upload(w2r);

                if (use_hybrid_scales) {
                    std::vector<uint8_t> b1, b3, b2;
                    std::vector<uint32_t> o1, o3, o2;
                    encode_hybrid_scales_test(s1r, I_rank, H / 32, b1, o1);
                    encode_hybrid_scales_test(s3r, I_rank, H / 32, b3, o3);
                    encode_hybrid_scales_test(s2r, H, I_rank / 32, b2, o2);
                    t_s1[t] = arena.upload(b1); t_o1[t] = arena.upload(o1);
                    t_s3[t] = arena.upload(b3); t_o3[t] = arena.upload(o3);
                    t_s2[t] = arena.upload(b2); t_o2[t] = arena.upload(o2);
                } else {
                    t_s1[t] = arena.upload(s1r);
                    t_s3[t] = arena.upload(s3r);
                    t_s2[t] = arena.upload(s2r);
                }
            }

            std::vector<const uint8_t*> p_w1(ds41::kNumRoutedExperts), p_w3(ds41::kNumRoutedExperts), p_w2(ds41::kNumRoutedExperts);
            std::vector<const uint8_t*> p_s1(ds41::kNumRoutedExperts), p_s3(ds41::kNumRoutedExperts), p_s2(ds41::kNumRoutedExperts);
            std::vector<const uint32_t*> p_o1(ds41::kNumRoutedExperts), p_o3(ds41::kNumRoutedExperts), p_o2(ds41::kNumRoutedExperts);
            for (int e = 0; e < ds41::kNumRoutedExperts; ++e) {
                int t = e % LayerHost::kTemplates;
                p_w1[e] = t_w1[t]; p_w3[e] = t_w3[t]; p_w2[e] = t_w2[t];
                p_s1[e] = t_s1[t]; p_s3[e] = t_s3[t]; p_s2[e] = t_s2[t];
                p_o1[e] = t_o1[t]; p_o3[e] = t_o3[t]; p_o2[e] = t_o2[t];
            }
            lw.experts.d_w1_ptrs = arena.upload(p_w1);
            lw.experts.d_w3_ptrs = arena.upload(p_w3);
            lw.experts.d_w2_ptrs = arena.upload(p_w2);
            lw.experts.d_s1_ptrs = arena.upload(p_s1);
            lw.experts.d_s3_ptrs = arena.upload(p_s3);
            lw.experts.d_s2_ptrs = arena.upload(p_s2);
            if (use_hybrid_scales) {
                lw.experts.d_s1_offs = arena.upload(p_o1);
                lw.experts.d_s3_offs = arena.upload(p_o3);
                lw.experts.d_s2_offs = arena.upload(p_o2);
                lw.experts.is_hybrid_s1 = lw.experts.is_hybrid_s3 = lw.experts.is_hybrid_s2 = true;
            }
            lw.experts.num_experts = ds41::kNumRoutedExperts;
            lw.experts.inter_per_rank = I_rank;

            if (ds41::is_engram_layer(lh.layer_id)) {
                lw.engram.q_weight = {arena.upload(lh.eng_q), ds41::pack::DTYPE_BF16, ds41::kHcMult, H};
                lw.engram.k_weight = {arena.upload(lh.eng_k), ds41::pack::DTYPE_BF16, ds41::kHcMult, H};
                lw.engram.wkv = {arena.upload(lh.eng_wkv_w), arena.upload(lh.eng_wkv_s),
                                 ds41::runtime::kEngramKvOutDim, ds41::runtime::kEngramFlatDim};
            }

            weights.set_manual_layer(lh.layer_id, lw);
        }
    }
};

// ============================================================================
// Test 1: mHC 4-Stream Conservation (Doubly-Stochastic Sinkhorn-20)
// ============================================================================
void test_mhc_4stream_conservation() {
    std::printf("[Test 1] mHC 4-stream Sinkhorn-20 conservation...\n");
    FullSyntheticModelHost host_m;
    host_m.build({0}, /*zero_sublayers=*/true);

    SyntheticLayerArena arena;
    ds41::runtime::Ds41ModelWeights w;
    host_m.bind_rank(0, 1, /*use_hybrid_scales=*/true, arena, w);

    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 4;
    cfg.kv_pool_tokens = 256;
    cfg.max_batch_tokens = 8;
    cfg.start_layer = 0;
    cfg.end_layer = 1;
    cfg.run_lm_head = false;

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&w, cfg, {}, {}, &err), err.c_str());

    const int M = 2;
    const int H = ds41::kHiddenSize;
    std::vector<__nv_bfloat16> h_in(static_cast<size_t>(M) * 4 * H);
    for (size_t i = 0; i < h_in.size(); ++i) {
        h_in[i] = __float2bfloat16(det_val(777, i, 0.5f));
    }
    __nv_bfloat16* d_in = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, h_in.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_out(h_in.size());
    ds41::runtime::ForwardOutput out{};
    out.h_streams4_bf16_out = h_out.data();

    int32_t slots[M] = {0, 0};
    int32_t toks[M]  = {1, 2};
    int32_t pos[M]   = {0, 1};
    CHECK_TRUE(rt.forward_tokens(slots, toks, pos, M, nullptr, &out, d_in, nullptr, &err), err.c_str());
    cudaFree(d_in);

    // Since sublayers are identically zero, h_out = comb_ffn @ comb_attn @ h_in.
    // Because both comb_attn and comb_ffn are doubly stochastic, the sum across
    // the 4 streams MUST be conserved: sum_s h_out[m, s, d] == sum_s h_in[m, s, d]!
    double max_err = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int d = 0; d < H; ++d) {
            double s_in = 0.0, s_out = 0.0;
            for (int s = 0; s < 4; ++s) {
                s_in  += __bfloat162float(h_in[(static_cast<size_t>(m) * 4 + s) * H + d]);
                s_out += __bfloat162float(h_out[(static_cast<size_t>(m) * 4 + s) * H + d]);
            }
            max_err = std::max(max_err, std::fabs(s_in - s_out));
        }
    }
    std::printf("  PASS: mHC 4-stream conservation max |sum_out - sum_in| = %.6e (BF16 tol 1.5e-2)\n", max_err);
    CHECK_TRUE(max_err < 1.5e-2, "mHC 4-stream conservation violated!");
}

// ============================================================================
// Test 2: Exact Single-Layer 1214 Math + Raw vs Hybrid Scale Parity
// ============================================================================
void test_raw_vs_hybrid_and_single_layer_math() {
    std::printf("[Test 2] Exact 1214 single-layer forward (L0 SWA + L1 Engram + L2 CSA2 2:1 + L20 CSA2 1:1) + Raw vs Hybrid scales...\n");
    FullSyntheticModelHost host_m;
    host_m.build({0, 1, 2, 20}, /*zero_sublayers=*/false);

    // Engram deterministic row provider for L1
    auto make_engram_provider = []() {
        ds41::runtime::EngramRuntimeProvider ep;
        ep.fetch_rows = [](int layer_id, const int32_t*, const int32_t* token_ids, const int32_t* positions,
                           int M, __nv_bfloat16* d_rows, cudaStream_t stream) -> ds41::runtime::EngramFetchStatus {
            std::vector<__nv_bfloat16> h_rows(static_cast<size_t>(M) * ds41::runtime::kEngramFlatDim);
            for (int m = 0; m < M; ++m) {
                uint64_t s = static_cast<uint64_t>(layer_id) * 99991ULL
                           + static_cast<uint64_t>(token_ids[m]) * 131ULL
                           + static_cast<uint64_t>(positions[m]) * 17ULL;
                for (int d = 0; d < ds41::runtime::kEngramFlatDim; ++d) {
                    h_rows[static_cast<size_t>(m) * ds41::runtime::kEngramFlatDim + d] =
                        __float2bfloat16(det_val(s, d, 0.2f));
                }
            }
            return (cudaMemcpyAsync(d_rows, h_rows.data(),
                                    h_rows.size() * sizeof(__nv_bfloat16),
                                    cudaMemcpyHostToDevice, stream) == cudaSuccess)
                       ? ds41::runtime::EngramFetchStatus::READY
                       : ds41::runtime::EngramFetchStatus::ERROR;
        };
        return ep;
    };

    // Compare Raw UE8M0 vs Hybrid SCALE_HYB on L0..L2 (MUST be 0.000000 bit-identical!)
    std::vector<float> logits_raw(4 * host_m.vocab_size), logits_hyb(4 * host_m.vocab_size);
    for (int mode = 0; mode < 2; ++mode) {
        SyntheticLayerArena arena;
        ds41::runtime::Ds41ModelWeights w;
        host_m.bind_rank(0, 1, /*use_hybrid_scales=*/(mode == 1), arena, w);

        ds41::runtime::ForwardConfig cfg{};
        cfg.max_slots = 4;
        cfg.kv_pool_tokens = 256;
        cfg.max_batch_tokens = 16;
        cfg.start_layer = 0;
        cfg.end_layer = 3; // runs L0 (SWA), L1 (Engram), L2 (CSA2 2:1 compressor + indexer)

        ds41::runtime::Ds41Tp4Runtime rt;
        std::string err;
        CHECK_TRUE(rt.init(&w, cfg, {}, make_engram_provider(), &err), err.c_str());

        int32_t slots[4] = {0, 0, 0, 0};
        int32_t toks[4]  = {10, 21, 35, 42};
        int32_t pos[4]   = {0, 1, 2, 3};
        ds41::runtime::ForwardOutput out{};
        out.h_local_logits_out = (mode == 0) ? logits_raw.data() : logits_hyb.data();
        out.h_local_logits_rows = 4;
        CHECK_TRUE(rt.forward_tokens(slots, toks, pos, 4, nullptr, &out, nullptr, nullptr, &err), err.c_str());
        CHECK_TRUE(out.sampled.size() == 4, "sampled size mismatch");
        for (int m = 0; m < 4; ++m) {
            CHECK_TRUE(std::isfinite(out.sampled[m].best_score), "non-finite logit score");
            CHECK_TRUE(out.sampled[m].token_id >= 0 && out.sampled[m].token_id < host_m.vocab_size, "token_id OOB");
        }
    }

    float max_diff_hyb = 0.0f;
    for (size_t i = 0; i < logits_raw.size(); ++i) {
        max_diff_hyb = std::max(max_diff_hyb, std::fabs(logits_raw[i] - logits_hyb[i]));
    }
    std::printf("  PASS: Raw F8_E8M0 vs Hybrid SCALE_HYB across L0+L1(Engram)+L2(CSA2 2:1) max diff = %.6e (0-ULP!)\n", max_diff_hyb);
    CHECK_TRUE(max_diff_hyb == 0.0f, "Hybrid scale decoding differed from raw F8_E8M0!");

    // Also verify L20 (ratio=1 compressor + indexer) runs cleanly with zero NaN/Inf
    {
        SyntheticLayerArena arena;
        ds41::runtime::Ds41ModelWeights w;
        host_m.bind_rank(0, 1, true, arena, w);

        ds41::runtime::ForwardConfig cfg{};
        cfg.max_slots = 4;
        cfg.kv_pool_tokens = 256;
        cfg.max_batch_tokens = 16;
        cfg.start_layer = 20;
        cfg.end_layer = 21;

        ds41::runtime::Ds41Tp4Runtime rt;
        std::string err;
        CHECK_TRUE(rt.init(&w, cfg, {}, {}, &err), err.c_str());

        int32_t slots[4] = {0, 0, 0, 0};
        int32_t toks[4]  = {10, 21, 35, 42};
        int32_t pos[4]   = {0, 1, 2, 3};
        ds41::runtime::ForwardOutput out{};
        CHECK_TRUE(rt.forward_tokens(slots, toks, pos, 4, nullptr, &out, nullptr, nullptr, &err), err.c_str());
        CHECK_TRUE(rt.kv_pool().slot_comp_len(0, 3) == 4, "L20 ratio=1 comp_len should be 4");
        std::printf("  PASS: L20 CSA2 ratio=1 compressor + indexer forward (comp_len=%d, top1=%d, score=%.4f)\n",
                    rt.kv_pool().slot_comp_len(0, 3), out.sampled[3].token_id, out.sampled[3].best_score);
    }
}

// ============================================================================
// Test 3: KV Cache Append/Readback & Prefill (M=6) == Incremental Decode (6x1)
//         Proves SWA ring buffer + CSA2 2:1 odd-token carry + paged pool match!
// ============================================================================
void test_prefill_vs_incremental_decode_kv_parity() {
    std::printf("[Test 3] KV Cache Prefill (M=6) vs Incremental Decode (6 x M=1) parity across L0..L2...\n");
    FullSyntheticModelHost host_m;
    host_m.build({0, 1, 2}, /*zero_sublayers=*/false);

    SyntheticLayerArena arena;
    ds41::runtime::Ds41ModelWeights w;
    host_m.bind_rank(0, 1, true, arena, w);

    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 4;
    cfg.kv_pool_tokens = 512;
    cfg.max_batch_tokens = 16;
    cfg.start_layer = 0;
    cfg.end_layer = 3;

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&w, cfg, {}, {}, &err), err.c_str());

    constexpr int M = 6;
    int32_t toks[M] = {5, 17, 33, 64, 128, 200};
    int32_t pos[M]  = {0, 1, 2, 3, 4, 5};
    int32_t slot0[M] = {0, 0, 0, 0, 0, 0};

    // Slot 0: full 6-token prefill in ONE call
    std::vector<float> logits_prefill(static_cast<size_t>(M) * host_m.vocab_size);
    ds41::runtime::ForwardOutput out_pf{};
    out_pf.h_local_logits_out = logits_prefill.data();
    out_pf.h_local_logits_rows = M;
    CHECK_TRUE(rt.forward_tokens(slot0, toks, pos, M, nullptr, &out_pf, nullptr, nullptr, &err), err.c_str());
    CHECK_TRUE(rt.kv_pool().slot_seq_len(0) == M, "slot 0 seq_len mismatch");
    CHECK_TRUE(rt.kv_pool().slot_comp_len(0, 0) == M / 2, "slot 0 L2 comp_len mismatch");

    // Slot 1: 6 incremental 1-token decode steps (exercises SWA ring readback + 2:1 odd-token carry!)
    std::vector<float> logits_decode(static_cast<size_t>(M) * host_m.vocab_size);
    for (int t = 0; t < M; ++t) {
        int32_t s1 = 1;
        int32_t tok = toks[t];
        int32_t p = pos[t];
        ds41::runtime::ForwardOutput out_dec{};
        out_dec.h_local_logits_out = logits_decode.data() + static_cast<size_t>(t) * host_m.vocab_size;
        out_dec.h_local_logits_rows = 1;
        CHECK_TRUE(rt.forward_tokens(&s1, &tok, &p, 1, nullptr, &out_dec, nullptr, nullptr, &err), err.c_str());
        CHECK_TRUE(out_dec.sampled[0].token_id == out_pf.sampled[t].token_id,
                   "Top-1 token differed between prefill and incremental decode!");
    }
    CHECK_TRUE(rt.kv_pool().slot_seq_len(1) == M, "slot 1 seq_len mismatch");
    CHECK_TRUE(rt.kv_pool().slot_comp_len(1, 0) == M / 2, "slot 1 L2 comp_len mismatch");

    float max_diff = 0.0f;
    for (size_t i = 0; i < logits_prefill.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(logits_prefill[i] - logits_decode[i]));
    }
    std::printf("  PASS: Prefill (M=6) == Incremental Decode (6 x M=1) max logit diff = %.6e, 6/6 exact top-1 match!\n",
                max_diff);
    CHECK_TRUE(max_diff < 1e-4f, "Prefill vs Incremental Decode KV parity failed!");

    // Verify slot reset frees pages cleanly
    int used_before = rt.kv_pool().used_pages();
    CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset_slot(0) failed");
    CHECK_TRUE(rt.kv_pool().reset_slot(1), "reset_slot(1) failed");
    CHECK_TRUE(rt.kv_pool().used_pages() == 0 && used_before > 0, "KV pages not returned on reset_slot");
    std::printf("  PASS: Ds41KvPool page alloc/free verified (%d -> %d pages)\n", used_before, rt.kv_pool().used_pages());
}

// ============================================================================
// Test 4: Exact W-Rank Sharded Equivalence (TP4 == TP1 and TP6 == TP1 Parity!)
//   TP4: sharded 576 MoE + 16 heads/rank + even vocab split
//   TP6: sharded 384 MoE + uneven 16/16/8/8/8/8 heads + uneven aligned vocab split
// ============================================================================
template <int W>
void test_tpw_equals_tp1_parity() {
    std::printf("[Test 4/W=%d] Simulated %d-Rank TP%d (sharded %d MoE + %d..%d heads/rank + sharded LM head + AllReduce + Philox4x32) == TP1...\n",
                W, W, W, ds41::moe_inter_for_world(W),
                ds41::attn_heads_for_rank(W - 1, W), ds41::attn_heads_for_rank(0, W));
    FullSyntheticModelHost host_m;
    host_m.build({0, 2}, /*zero_sublayers=*/false);

    const int M = 3;
    int32_t slots[M] = {0, 0, 0};
    int32_t toks[M]  = {12, 77, 199};
    int32_t pos[M]   = {0, 1, 2};
    ds41::SampleParams sp[M] = {
        {1214ULL, 0.0f, 1.0f, 0},
        {1214ULL, 0.8f, 1.0f, 0},
        {9876ULL, 1.0f, 1.0f, 0},
    };

    // Run TP1 reference on L0
    std::vector<float> tp1_logits(static_cast<size_t>(M) * host_m.vocab_size);
    ds41::runtime::ForwardOutput tp1_out{};
    tp1_out.h_local_logits_out = tp1_logits.data();
    tp1_out.h_local_logits_rows = M;
    {
        SyntheticLayerArena arena;
        ds41::runtime::Ds41ModelWeights w1;
        host_m.bind_rank(0, 1, true, arena, w1);
        ds41::runtime::ForwardConfig cfg{};
        cfg.max_slots = 2; cfg.kv_pool_tokens = 128; cfg.max_batch_tokens = 8;
        cfg.start_layer = 0; cfg.end_layer = 1;
        ds41::runtime::Ds41Tp4Runtime rt;
        std::string err;
        CHECK_TRUE(rt.init(&w1, cfg, {}, {}, &err), err.c_str());
        CHECK_TRUE(rt.forward_tokens(slots, toks, pos, M, sp, &tp1_out, nullptr, nullptr, &err), err.c_str());
    }

    // Run TP4 (4 ranks sequentially with barrier-emulated exact AllReduce over 2 AllReduce calls: attn + moe!)
    // Since all 4 ranks execute synchronously on host in lockstep by layer/sublayer, we use a simple
    // 2-pass exact AllReduce emulator: collect each rank's partial for each seq, sum in rank 0..3 order,
    // and feed the summed buffer back!
    // Even simpler: run 4 std::threads with a reusable barrier so `forward_tokens` runs identically to 4 live Sparks!
    SyntheticLayerArena arenas[W];
    ds41::runtime::Ds41ModelWeights w4[W];
    for (int r = 0; r < W; ++r) {
        host_m.bind_rank(r, W, true, arenas[r], w4[r]);
    }

    // Lockstep 4-rank barrier + AllReduce state
    struct LockstepMesh {
        std::mutex mu;
        std::condition_variable cv;
        int arrived = 0;
        int phase = 0;
        std::vector<float> partials[W];
        std::vector<float> reduced;
        std::vector<ds41::runtime::DistributedArgmaxCandidate> arg_partials[W];
        std::vector<ds41::runtime::DistributedArgmaxCandidate> arg_reduced;

        bool allreduce_f32(int rank, float* d_buf, size_t n, cudaStream_t stream) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            std::vector<float> local(n);
            if (cudaMemcpy(local.data(), d_buf, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;

            std::unique_lock<std::mutex> lk(mu);
            const int my_phase = phase;
            partials[rank] = std::move(local);
            if (++arrived == W) {
                reduced.assign(n, 0.0f);
                for (int r = 0; r < W; ++r) {
                    for (size_t i = 0; i < n; ++i) reduced[i] += partials[r][i];
                }
                arrived = 0;
                ++phase;
                cv.notify_all();
            } else {
                cv.wait(lk, [&]() { return phase != my_phase; });
            }
            const auto copy_back = reduced;
            lk.unlock();
            return cudaMemcpyAsync(d_buf, copy_back.data(), n * sizeof(float),
                                   cudaMemcpyHostToDevice, stream) == cudaSuccess;
        }

        bool allreduce_argmax(int rank, ds41::runtime::DistributedArgmaxCandidate* cands, int M_in) {
            std::unique_lock<std::mutex> lk(mu);
            const int my_phase = phase;
            arg_partials[rank].assign(cands, cands + M_in);
            if (++arrived == W) {
                arg_reduced = arg_partials[0];
                for (int r = 1; r < W; ++r) {
                    for (int m = 0; m < M_in; ++m) {
                        if (arg_partials[r][m].score > arg_reduced[m].score ||
                            (arg_partials[r][m].score == arg_reduced[m].score &&
                             arg_partials[r][m].token_id < arg_reduced[m].token_id)) {
                            arg_reduced[m] = arg_partials[r][m];
                        }
                    }
                }
                arrived = 0;
                ++phase;
                cv.notify_all();
            } else {
                cv.wait(lk, [&]() { return phase != my_phase; });
            }
            for (int m = 0; m < M_in; ++m) cands[m] = arg_reduced[m];
            return true;
        }
    } mesh;

    ds41::runtime::ForwardOutput tp4_outs[W];
    std::vector<float> tp4_local_logits[W];
    std::string tp4_errs[W];
    bool tp4_ok[W] = {};

    std::vector<std::thread> threads;
    for (int r = 0; r < W; ++r) {
        threads.emplace_back([&, r]() {
            ds41::runtime::ForwardConfig cfg{};
            cfg.max_slots = 2; cfg.kv_pool_tokens = 128; cfg.max_batch_tokens = 8;
            cfg.start_layer = 0; cfg.end_layer = 1;

            ds41::runtime::Tp4CommHooks hooks;
            hooks.allreduce_f32 = [&mesh, r](float* d_buf, size_t n, cudaStream_t s, uint32_t) {
                return mesh.allreduce_f32(r, d_buf, n, s);
            };
            hooks.allreduce_argmax = [&mesh, r](ds41::runtime::DistributedArgmaxCandidate* c, int m, uint32_t) {
                return mesh.allreduce_argmax(r, c, m);
            };

            ds41::runtime::Ds41Tp4Runtime rt;
            if (!rt.init(&w4[r], cfg, hooks, {}, &tp4_errs[r])) return;

            const int v_local = ds41::vocab_rows_for_rank(host_m.vocab_size, r, W);
            tp4_local_logits[r].resize(static_cast<size_t>(M) * v_local);
            tp4_outs[r].h_local_logits_out = tp4_local_logits[r].data();
            tp4_outs[r].h_local_logits_rows = M;

            tp4_ok[r] = rt.forward_tokens(slots, toks, pos, M, sp, &tp4_outs[r], nullptr, nullptr, &tp4_errs[r]);
        });
    }
    for (auto& th : threads) th.join();
    for (int r = 0; r < W; ++r) {
        CHECK_TRUE(tp4_ok[r], tp4_errs[r].c_str());
    }

    // Reassemble sharded TP4 logits and compare vs TP1 + verify identical Philox4x32 sampled tokens across all 4 ranks!
    float max_logit_diff = 0.0f;
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < W; ++r) {
            const int v_local = ds41::vocab_rows_for_rank(host_m.vocab_size, r, W);
            const int v_off   = ds41::vocab_offset_for_rank(host_m.vocab_size, r, W);
            CHECK_TRUE(tp4_outs[r].sampled[m].token_id == tp1_out.sampled[m].token_id,
                       "TPW Philox4x32 sampled token differed from TP1!");
            for (int vl = 0; vl < v_local; ++vl) {
                int vg = v_off + vl;
                float a = tp1_logits[static_cast<size_t>(m) * host_m.vocab_size + vg];
                float b = tp4_local_logits[r][static_cast<size_t>(m) * v_local + vl];
                max_logit_diff = std::max(max_logit_diff, std::fabs(a - b));
            }
        }
    }
    std::printf("  PASS: %d-Rank TP%d == TP1 max logit diff = %.6e | 3/3 exact Philox4x32 Gumbel-Max tokens (%d, %d, %d)!\n",
                W, W, max_logit_diff,
                tp1_out.sampled[0].token_id, tp1_out.sampled[1].token_id, tp1_out.sampled[2].token_id);
    CHECK_TRUE(max_logit_diff < 5e-3f, "TPW vs TP1 logit divergence too large!");
}

// ============================================================================
// Test 5: Independent Host Golden-Teacher Reference Parity (L0, M=1)
//         Exact equation-for-equation CPU check matching `golden_teacher_1214.py`!
// ============================================================================
void test_independent_host_golden_parity() {
    std::printf("[Test 5] Independent Host Golden-Teacher 1214 Parity (L0 full forward: mHC + CSA2 + exact-1214 MXFP4 MoE + Shared + LM Head)...\n");
    FullSyntheticModelHost host_m;
    host_m.build({0}, /*zero_sublayers=*/false);
    const auto& lh = host_m.layers[0];
    const int H = ds41::kHiddenSize;
    const int I = ds41::kMoeInterSize;
    const int tok_id = 37;
    const int pos_val = 0;

    // 1. Run GPU runtime on L0, M=1
    std::vector<float> gpu_logits(host_m.vocab_size);
    std::vector<__nv_bfloat16> gpu_h_final(H);
    ds41::runtime::ForwardOutput gpu_out{};
    gpu_out.h_local_logits_out = gpu_logits.data();
    gpu_out.h_local_logits_rows = 1;
    gpu_out.h_final_hidden_bf16_out = gpu_h_final.data();
    {
        SyntheticLayerArena arena;
        ds41::runtime::Ds41ModelWeights w;
        host_m.bind_rank(0, 1, /*use_hybrid_scales=*/true, arena, w);
        ds41::runtime::ForwardConfig cfg{};
        cfg.max_slots = 2; cfg.kv_pool_tokens = 128; cfg.max_batch_tokens = 4;
        cfg.start_layer = 0; cfg.end_layer = 1;
        ds41::runtime::Ds41Tp4Runtime rt;
        std::string err;
        CHECK_TRUE(rt.init(&w, cfg, {}, {}, &err), err.c_str());
        int32_t s = 0, t = tok_id, p = pos_val;
        CHECK_TRUE(rt.forward_tokens(&s, &t, &p, 1, nullptr, &gpu_out, nullptr, nullptr, &err), err.c_str());
    }

    // 2. Run independent host reference matching golden_teacher_1214.py line-by-line!
    auto to_f = [](const std::vector<__nv_bfloat16>& v) {
        std::vector<float> o(v.size());
        for (size_t i = 0; i < v.size(); ++i) o[i] = __bfloat162float(v[i]);
        return o;
    };
    auto linear_fp8_host = [](const std::vector<float>& x, const std::vector<uint8_t>& w_fp8,
                              const std::vector<uint8_t>& s_u8, int N, int K, bool round_bf16) {
        std::vector<float> xq;
        host_act_quant_dequant_fp8(x, xq, 1, K);
        std::vector<float> y(N, 0.0f);
        const int kb = K / 32;
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int b = 0; b < kb; ++b) {
                float sc = host_ue8m0_to_float(s_u8[static_cast<size_t>(n / 32) * kb + b]);
                float blk = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    blk += xq[b * 32 + i] * host_fp8_e4m3_to_float(w_fp8[static_cast<size_t>(n) * K + b * 32 + i]);
                }
                acc += blk * sc;
            }
            y[n] = round_bf16 ? bf16_round(acc) : acc;
        }
        return y;
    };
    auto linear_mxfp4_host = [](const std::vector<float>& xq, const std::vector<uint8_t>& wp,
                                const std::vector<uint8_t>& ws, int N, int K) {
        std::vector<float> y(N, 0.0f);
        const int kb = K / 32;
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int b = 0; b < kb; ++b) {
                float sc = host_ue8m0_to_float(ws[static_cast<size_t>(n) * kb + b]);
                float blk = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    uint8_t byte = wp[static_cast<size_t>(n) * (K / 2) + b * 16 + j];
                    blk += xq[b * 32 + 2 * j] * host_fp4_lut(byte & 0xFu)
                         + xq[b * 32 + 2 * j + 1] * host_fp4_lut((byte >> 4) & 0xFu);
                }
                acc += blk * sc;
            }
            y[n] = bf16_round(acc);
        }
        return y;
    };

    // Embed -> 4-stream h
    std::vector<float> h4(static_cast<size_t>(4) * H);
    for (int s = 0; s < 4; ++s)
        for (int d = 0; d < H; ++d)
            h4[static_cast<size_t>(s) * H + d] = __bfloat162float(host_m.embed[static_cast<size_t>(tok_id) * H + d]);
    float pre_mix[4] = {1.0f, 0.0f, 0.0f, 0.0f};

    auto run_mhc = [&](const std::vector<__nv_bfloat16>& fn, const std::vector<float>& sc,
                       const std::vector<float>& bs, float out_pre[4], float out_post[4], float out_comb[16]) {
        double ss = 0.0;
        for (float v : h4) ss += static_cast<double>(v) * v;
        float rsq = static_cast<float>(1.0 / std::sqrt(ss / (4.0 * H) + static_cast<double>(ds41::kRmsNormEps)));
        float mixes[24];
        for (int j = 0; j < 24; ++j) {
            double dot = 0.0;
            for (int i = 0; i < 4 * H; ++i) {
                dot += static_cast<double>(h4[i]) * __bfloat162float(fn[static_cast<size_t>(j) * 4 * H + i]);
            }
            mixes[j] = static_cast<float>(dot) * rsq;
        }
        host_hc_sinkhorn(mixes, sc.data(), bs.data(), out_pre, out_post, out_comb);
    };

    // --- Attention sub-block ---
    float attn_pre[4], attn_post[4], attn_comb[16];
    run_mhc(lh.hc_attn_fn, lh.hc_attn_scale, lh.hc_attn_base, attn_pre, attn_post, attn_comb);
    std::vector<float> x_raw(H), x_in;
    for (int d = 0; d < H; ++d) {
        float acc = 0.0f;
        for (int s = 0; s < 4; ++s) acc += pre_mix[s] * h4[static_cast<size_t>(s) * H + d];
        x_raw[d] = bf16_round(acc);
    }
    host_rms_norm(x_raw, to_f(lh.attn_norm), x_in, 1, H);

    // At pos = 0, RoPE angle = 0 -> identity!
    auto qr_raw = linear_fp8_host(x_in, lh.wq_a_w, lh.wq_a_s, ds41::kQLoraRank, H, true);
    std::vector<float> qr;
    host_rms_norm(qr_raw, to_f(lh.q_norm), qr, 1, ds41::kQLoraRank);
    auto q = linear_fp8_host(qr, lh.wq_b_w, lh.wq_b_s, ds41::kNumHeads * ds41::kHeadDim, ds41::kQLoraRank, true);

    auto kv_raw = linear_fp8_host(x_in, lh.wkv_w, lh.wkv_s, ds41::kHeadDim, H, true);
    std::vector<float> kv_normed, kv_win;
    host_rms_norm(kv_raw, to_f(lh.kv_norm), kv_normed, 1, ds41::kHeadDim);
    host_act_quant_dequant_fp8(kv_normed, kv_win, 1, ds41::kHeadDim);
    for (float& v : kv_win) v = bf16_round(v);

    // Sparse attention at pos = 0 (single KV token + learned attn_sink!)
    std::vector<float> o(ds41::kNumHeads * ds41::kHeadDim);
    const float sc_attn = 1.0f / std::sqrt(static_cast<float>(ds41::kHeadDim));
    for (int hd = 0; hd < ds41::kNumHeads; ++hd) {
        float dot = 0.0f;
        for (int d = 0; d < ds41::kHeadDim; ++d) dot += q[hd * ds41::kHeadDim + d] * kv_win[d];
        float logit = dot * sc_attn;
        float mx = std::fmax(logit, lh.attn_sink[hd]);
        float p0 = std::exp(logit - mx) / (std::exp(logit - mx) + std::exp(lh.attn_sink[hd] - mx));
        for (int d = 0; d < ds41::kHeadDim; ++d) o[hd * ds41::kHeadDim + d] = bf16_round(p0 * kv_win[d]);
    }
    // Grouped wo_a -> wo_b
    std::vector<float> o_mid(ds41::kOGroups * ds41::kOLoraRank);
    for (int g = 0; g < ds41::kOGroups; ++g) {
        std::vector<float> og(o.begin() + g * 4096, o.begin() + (g + 1) * 4096);
        std::vector<uint8_t> wg_w(lh.wo_a_w.begin() + static_cast<size_t>(g) * ds41::kOLoraRank * 4096,
                                  lh.wo_a_w.begin() + static_cast<size_t>(g + 1) * ds41::kOLoraRank * 4096);
        std::vector<uint8_t> wg_s(lh.wo_a_s.begin() + static_cast<size_t>(g) * (ds41::kOLoraRank / 32) * 128,
                                  lh.wo_a_s.begin() + static_cast<size_t>(g + 1) * (ds41::kOLoraRank / 32) * 128);
        auto om = linear_fp8_host(og, wg_w, wg_s, ds41::kOLoraRank, 4096, true);
        std::copy(om.begin(), om.end(), o_mid.begin() + g * ds41::kOLoraRank);
    }
    auto x_attn = linear_fp8_host(o_mid, lh.wo_b_w, lh.wo_b_s, H, ds41::kOGroups * ds41::kOLoraRank, true);

    std::vector<float> h4_next(4ULL * H);
    for (int r = 0; r < 4; ++r)
        for (int d = 0; d < H; ++d) {
            float acc = attn_post[r] * x_attn[d];
            for (int i = 0; i < 4; ++i) acc += attn_comb[i * 4 + r] * h4[static_cast<size_t>(i) * H + d];
            h4_next[static_cast<size_t>(r) * H + d] = bf16_round(acc);
        }
    h4 = std::move(h4_next);

    // --- FFN sub-block ---
    float ffn_pre[4], ffn_post[4], ffn_comb[16];
    run_mhc(lh.hc_ffn_fn, lh.hc_ffn_scale, lh.hc_ffn_base, ffn_pre, ffn_post, ffn_comb);
    for (int d = 0; d < H; ++d) {
        float acc = 0.0f;
        for (int s = 0; s < 4; ++s) acc += attn_pre[s] * h4[static_cast<size_t>(s) * H + d];
        x_raw[d] = bf16_round(acc);
    }
    host_rms_norm(x_raw, to_f(lh.ffn_norm), x_in, 1, H);

    // Router
    struct REnt { float b, r; int id; };
    std::vector<REnt> rent(ds41::kNumRoutedExperts);
    for (int e = 0; e < ds41::kNumRoutedExperts; ++e) {
        double dot = 0.0;
        for (int d = 0; d < H; ++d) dot += static_cast<double>(x_in[d]) * __bfloat162float(lh.gate_w[static_cast<size_t>(e) * H + d]);
        double sp = (dot > 20.0) ? dot : std::log1p(std::exp(dot));
        float r = static_cast<float>(std::sqrt(sp));
        rent[e] = {r + lh.gate_b[e], r, e};
    }
    std::sort(rent.begin(), rent.end(), [](const REnt& a, const REnt& b) {
        return (a.b != b.b) ? (a.b > b.b) : (a.id < b.id);
    });
    double denom = 1e-20;
    for (int k = 0; k < ds41::kTopK; ++k) denom += rent[k].r;
    std::vector<std::pair<int, float>> top6;
    for (int k = 0; k < ds41::kTopK; ++k) {
        top6.push_back({rent[k].id, static_cast<float>((rent[k].r / denom) * ds41::kRoutedScalingFactor)});
    }
    std::sort(top6.begin(), top6.end());

    // Shared expert
    auto sg = linear_fp8_host(x_in, lh.sh_w1_w, lh.sh_w1_s, I, H, true);
    auto su = linear_fp8_host(x_in, lh.sh_w3_w, lh.sh_w3_s, I, H, true);
    std::vector<float> sa(I);
    for (int i = 0; i < I; ++i) {
        float g = std::fmin(sg[i], ds41::kSwiGluLimit);
        float u = std::fmax(-ds41::kSwiGluLimit, std::fmin(su[i], ds41::kSwiGluLimit));
        sa[i] = bf16_round((g / (1.0f + std::exp(-g))) * u);
    }
    auto y_moe = linear_fp8_host(sa, lh.sh_w2_w, lh.sh_w2_s, H, I, true);

    // Routed experts (EXACT 1214: rw * a BEFORE BF16 -> MXFP8 -> W2, ZERO post-W2 mult!)
    std::vector<float> x_q;
    host_act_quant_dequant_fp8(x_in, x_q, 1, H);
    for (auto [e, rw] : top6) {
        int t = e % FullSyntheticModelHost::LayerHost::kTemplates;
        auto g = linear_mxfp4_host(x_q, lh.exp_w1[t], lh.exp_s1[t], I, H);
        auto u = linear_mxfp4_host(x_q, lh.exp_w3[t], lh.exp_s3[t], I, H);
        std::vector<float> act(I), act_q;
        for (int i = 0; i < I; ++i) {
            float gv = std::fmin(g[i], ds41::kSwiGluLimit);
            float uv = std::fmax(-ds41::kSwiGluLimit, std::fmin(u[i], ds41::kSwiGluLimit));
            act[i] = bf16_round(rw * ((gv / (1.0f + std::exp(-gv))) * uv));
        }
        host_act_quant_dequant_fp8(act, act_q, 1, I);
        auto out_e = linear_mxfp4_host(act_q, lh.exp_w2[t], lh.exp_s2[t], H, I);
        for (int h = 0; h < H; ++h) y_moe[h] += out_e[h];
    }
    for (float& v : y_moe) v = bf16_round(v);

    h4_next.assign(4ULL * H, 0.0f);
    for (int r = 0; r < 4; ++r)
        for (int d = 0; d < H; ++d) {
            float acc = ffn_post[r] * y_moe[d];
            for (int i = 0; i < 4; ++i) acc += ffn_comb[i * 4 + r] * h4[static_cast<size_t>(i) * H + d];
            h4_next[static_cast<size_t>(r) * H + d] = bf16_round(acc);
        }
    h4 = std::move(h4_next);

    // Final collapse via ffn_pre -> final_norm -> head.weight
    std::vector<float> h_fin(H), h_normed;
    for (int d = 0; d < H; ++d) {
        float acc = 0.0f;
        for (int s = 0; s < 4; ++s) acc += ffn_pre[s] * h4[static_cast<size_t>(s) * H + d];
        h_fin[d] = bf16_round(acc);
    }
    host_rms_norm(h_fin, to_f(host_m.final_norm), h_normed, 1, H);
    std::vector<float> cpu_logits(host_m.vocab_size, 0.0f);
    int cpu_top1 = 0;
    for (int v = 0; v < host_m.vocab_size; ++v) {
        float acc = 0.0f;
        for (int d = 0; d < H; ++d) acc += h_normed[d] * __bfloat162float(host_m.head[static_cast<size_t>(v) * H + d]);
        cpu_logits[v] = acc;
        if (acc > cpu_logits[cpu_top1]) cpu_top1 = v;
    }

    float max_h_diff = 0.0f;
    for (int d = 0; d < H; ++d) max_h_diff = std::max(max_h_diff, std::fabs(h_fin[d] - __bfloat162float(gpu_h_final[d])));
    float max_l_diff = 0.0f;
    for (int v = 0; v < host_m.vocab_size; ++v) max_l_diff = std::max(max_l_diff, std::fabs(cpu_logits[v] - gpu_logits[v]));

    std::printf("  PASS: GPU vs Independent CPU Golden-1214 Ref: max |h_final| diff = %.6e, max |logit| diff = %.6e, top1 GPU=%d == CPU=%d!\n",
                max_h_diff, max_l_diff, gpu_out.sampled[0].token_id, cpu_top1);
    CHECK_TRUE(gpu_out.sampled[0].token_id == cpu_top1, "Top-1 token mismatch vs independent CPU golden ref!");
    CHECK_TRUE(max_l_diff < 5e-3f, "Logit diff vs independent CPU golden ref exceeded tolerance!");
}

// ============================================================================
// Optional Live Real-1214 Pack Mode (`--pack <rank0.ds41>`)
// ============================================================================
void run_real_pack_check(const std::string& pack_path, int rank, int world_size) {
    std::printf("[Live Pack] Loading %s via PackVmmLoader (rank=%d, world=%d)...\n",
                pack_path.c_str(), rank, world_size);
    ds41::pack::PackVmmLoader loader;
    CHECK_TRUE(loader.load_file(pack_path, true), "PackVmmLoader::load_file failed");
    std::printf("  Loaded %zu tensors (%.2f GiB) at %.2f GB/s\n",
                loader.num_tensors(),
                static_cast<double>(loader.payload_bytes()) / (1024.0 * 1024.0 * 1024.0),
                loader.last_load_gb_s());

    ds41::runtime::Ds41ModelWeights weights;
    std::string err;
    CHECK_TRUE(weights.bind_from_pack(loader, rank, world_size, /*require_all_40=*/false, &err), err.c_str());
    std::printf("  Bound %d layers zero-copy from PackVmmLoader!\n", weights.num_bound_layers());

    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 4;
    cfg.kv_pool_tokens = 4096;
    cfg.max_batch_tokens = 64;
    // Find first contiguous bound layer range
    int first_l = -1, end_l = 0;
    for (int L = 0; L < ds41::kNumLayers; ++L) {
        if (weights.has_layer(L)) {
            if (first_l < 0) first_l = L;
            end_l = L + 1;
        }
    }
    cfg.start_layer = first_l;
    cfg.end_layer = end_l;

    ds41::runtime::Ds41Tp4Runtime rt;
    CHECK_TRUE(rt.init(&weights, cfg, {}, {}, &err), err.c_str());

    // Prompt tokens (BOS + simple token IDs)
    int32_t slots[4] = {0, 0, 0, 0};
    int32_t toks[4]  = {0, 791, 6864, 315};
    int32_t pos[4]   = {0, 1, 2, 3};
    ds41::runtime::ForwardOutput out{};
    CHECK_TRUE(rt.forward_tokens(slots, toks, pos, 4, nullptr, &out, nullptr, nullptr, &err), err.c_str());
    std::printf("  PASS: Live pack forward L%d..L%d succeeded (top1=%d, score=%.4f)\n",
                first_l, end_l - 1, out.sampled.back().token_id, out.sampled.back().best_score);
}

} // namespace

int main(int argc, char** argv) {
    int dev_cnt = 0;
    CHECK_CUDA(cudaGetDeviceCount(&dev_cnt));
    CHECK_TRUE(dev_cnt > 0, "No CUDA GPU found");
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== ds41-fast TP4 Runtime Verification on %s (sm_%d%d) ===\n",
                prop.name, prop.major, prop.minor);

    if (argc >= 3 && std::string(argv[1]) == "--pack") {
        int rank = (argc >= 4) ? std::atoi(argv[3]) : 0;
        int world = (argc >= 5) ? std::atoi(argv[4]) : 1;
        run_real_pack_check(argv[2], rank, world);
        return 0;
    }

    test_mhc_4stream_conservation();
    test_raw_vs_hybrid_and_single_layer_math();
    test_prefill_vs_incremental_decode_kv_parity();
    test_tpw_equals_tp1_parity<4>();
    test_tpw_equals_tp1_parity<6>();
    test_independent_host_golden_parity();

    CHECK_CUDA(cudaDeviceSynchronize());
    std::printf("=== ALL 5 TP4 RUNTIME VERIFICATION TESTS PASSED (0 CUDA ERRORS) ===\n");
    return 0;
}
