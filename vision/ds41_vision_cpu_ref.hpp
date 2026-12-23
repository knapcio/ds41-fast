#pragma once
// ============================================================================
// vision/ds41_vision_cpu_ref.hpp — Exact Clean-Room Host CPU Reference for
//                                  DeepSeek-V4.1-Flash-1214 ViT + 3x3 Aligner
//
// Used for macOS/Linux host unit tests and GPU-vs-CPU parity verification.
// Zero CUDA dependencies.
// ============================================================================

#include "../include/ds41_vision_inject.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ds41::vision::cpu_ref {

inline uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, 4);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float r_bf16(float f) noexcept {
    return bf16_to_f32(f32_to_bf16_rn(f));
}

// 2D RoPE cos/sin table [n_h * n_w, rope_dim] matching inference/vision.py:get_vision_cos_sin
inline void rope_cos_sin_2d(
    uint32_t n_h,
    uint32_t n_w,
    uint32_t rope_dim,
    float theta,
    std::vector<float>& cos_out,
    std::vector<float>& sin_out
) {
    const uint32_t half = rope_dim / 2u; // 16 when rope_dim == 32
    std::vector<float> inv_freq(half);
    for (uint32_t k = 0u; k < half; ++k) {
        inv_freq[k] = static_cast<float>(1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2u * k) / static_cast<double>(rope_dim)));
    }
    const size_t L = static_cast<size_t>(n_h) * n_w;
    cos_out.resize(L * rope_dim);
    sin_out.resize(L * rope_dim);
    for (uint32_t r = 0u; r < n_h; ++r) {
        for (uint32_t c = 0u; c < n_w; ++c) {
            const size_t base = (static_cast<size_t>(r) * n_w + c) * rope_dim;
            for (uint32_t k = 0u; k < half; ++k) {
                const float fh = static_cast<float>(r) * inv_freq[k];
                const float fw = static_cast<float>(c) * inv_freq[k];
                cos_out[base + k]        = std::cos(fh);
                sin_out[base + k]        = std::sin(fh);
                cos_out[base + half + k] = std::cos(fw);
                sin_out[base + half + k] = std::sin(fw);
            }
        }
    }
}

// Split-half rotary matching inference/vision.py:apply_rotary
// x is [L, n_heads, head_dim]; cos/sin are [L, head_dim/2]
inline void apply_rotary_split_half(
    std::vector<float>& x,
    uint32_t L,
    uint32_t n_heads,
    uint32_t head_dim,
    const std::vector<float>& cos_tbl,
    const std::vector<float>& sin_tbl
) {
    const uint32_t half = head_dim / 2u;
    for (uint32_t p = 0u; p < L; ++p) {
        const float* cp = cos_tbl.data() + static_cast<size_t>(p) * half;
        const float* sp = sin_tbl.data() + static_cast<size_t>(p) * half;
        for (uint32_t h = 0u; h < n_heads; ++h) {
            float* row = x.data() + (static_cast<size_t>(p) * n_heads + h) * head_dim;
            for (uint32_t j = 0u; j < half; ++j) {
                const float x1 = row[j];
                const float x2 = row[j + half];
                const float c  = cp[j];
                const float s  = sp[j];
                row[j]        = r_bf16(x1 * c - x2 * s);
                row[j + half] = r_bf16(x2 * c + x1 * s);
            }
        }
    }
}

inline void rmsnorm(
    const std::vector<float>& x,
    const std::vector<float>& w,
    std::vector<float>& out,
    uint32_t rows,
    uint32_t width,
    float eps = 1e-6f
) {
    out.resize(static_cast<size_t>(rows) * width);
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* xr = x.data() + static_cast<size_t>(r) * width;
        float* yr = out.data() + static_cast<size_t>(r) * width;
        double sq = 0.0;
        for (uint32_t c = 0u; c < width; ++c) sq += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(width)) + eps);
        for (uint32_t c = 0u; c < width; ++c) {
            yr[c] = r_bf16((xr[c] * inv) * w[c]);
        }
    }
}

inline void linear_bf16(
    const std::vector<float>& x, // [M, K]
    const std::vector<float>& w, // [N, K]
    const std::vector<float>* b, // optional [N]
    std::vector<float>& out,     // [M, N]
    uint32_t M, uint32_t N, uint32_t K
) {
    out.resize(static_cast<size_t>(M) * N);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xm = x.data() + static_cast<size_t>(m) * K;
        float* ym = out.data() + static_cast<size_t>(m) * N;
        for (uint32_t n = 0u; n < N; ++n) {
            const float* wn = w.data() + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) acc += xm[k] * wn[k];
            if (b) acc += (*b)[n];
            ym[n] = r_bf16(acc);
        }
    }
}

// Query rows [q_begin, q_end) only; the other rows of `out` stay as they are.
inline void sdpa_noncausal(
    const std::vector<float>& q, // [L, H, D]
    const std::vector<float>& k, // [L, H, D]
    const std::vector<float>& v, // [L, H, D]
    std::vector<float>& out,     // [L, H * D]
    uint32_t L, uint32_t H, uint32_t D,
    uint32_t q_begin, uint32_t q_end
) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> scores(L);
    for (uint32_t h = 0u; h < H; ++h) {
        for (uint32_t qi = q_begin; qi < q_end; ++qi) {
            const float* qv = q.data() + (static_cast<size_t>(qi) * H + h) * D;
            float max_s = -1e30f;
            for (uint32_t ki = 0u; ki < L; ++ki) {
                const float* kv = k.data() + (static_cast<size_t>(ki) * H + h) * D;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < D; ++d) dot += qv[d] * kv[d];
                scores[ki] = dot * scale;
                if (scores[ki] > max_s) max_s = scores[ki];
            }
            float sum_e = 0.0f;
            for (uint32_t ki = 0u; ki < L; ++ki) {
                scores[ki] = std::exp(scores[ki] - max_s);
                sum_e += scores[ki];
            }
            const float inv_sum = 1.0f / sum_e;
            float* ov = out.data() + (static_cast<size_t>(qi) * H + h) * D;
            for (uint32_t d = 0u; d < D; ++d) {
                float acc = 0.0f;
                for (uint32_t ki = 0u; ki < L; ++ki) {
                    const float* vv = v.data() + (static_cast<size_t>(ki) * H + h) * D;
                    acc += (scores[ki] * inv_sum) * vv[d];
                }
                ov[d] = r_bf16(acc);
            }
        }
    }
}

inline void sdpa_noncausal(
    const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
    std::vector<float>& out, uint32_t L, uint32_t H, uint32_t D
) {
    out.assign(static_cast<size_t>(L) * H * D, 0.0f);
    sdpa_noncausal(q, k, v, out, L, H, D, 0u, L);
}

inline void swiglu(
    const std::vector<float>& gu, // [L, 2 * inter]
    std::vector<float>& out,      // [L, inter]
    uint32_t L, uint32_t inter
) {
    out.resize(static_cast<size_t>(L) * inter);
    for (uint32_t r = 0u; r < L; ++r) {
        const float* gr = gu.data() + static_cast<size_t>(r) * (2u * inter);
        const float* ur = gr + inter;
        float* yr = out.data() + static_cast<size_t>(r) * inter;
        for (uint32_t c = 0u; c < inter; ++c) {
            const float g = gr[c];
            const float silu = g / (1.0f + std::exp(-g));
            yr[c] = r_bf16(silu * ur[c]);
        }
    }
}

// Exact match to inference/vision.py:Aligner.forward unfold:
// x: [n_h, n_w, C] -> right/bottom zero-pad to multiple of r -> [n_llm_h * n_llm_w, C * r * r]
// with feature index (c * r * r + dr * r + dc).
inline void aligner_unfold(
    const std::vector<float>& x,
    std::vector<float>& out,
    uint32_t n_h, uint32_t n_w, uint32_t C, uint32_t r = 3u
) {
    const uint32_t n_llm_h = ceil_div_u32(n_h, r);
    const uint32_t n_llm_w = ceil_div_u32(n_w, r);
    const uint32_t r2 = r * r;
    const uint32_t out_cols = C * r2;
    out.assign(static_cast<size_t>(n_llm_h) * n_llm_w * out_cols, 0.0f);
    for (uint32_t tr = 0u; tr < n_llm_h; ++tr) {
        for (uint32_t tc = 0u; tc < n_llm_w; ++tc) {
            float* dst = out.data() + (static_cast<size_t>(tr) * n_llm_w + tc) * out_cols;
            for (uint32_t dr = 0u; dr < r; ++dr) {
                const uint32_t sr = tr * r + dr;
                if (sr >= n_h) continue;
                for (uint32_t dc = 0u; dc < r; ++dc) {
                    const uint32_t sc = tc * r + dc;
                    if (sc >= n_w) continue;
                    const float* src = x.data() + (static_cast<size_t>(sr) * n_w + sc) * C;
                    for (uint32_t c = 0u; c < C; ++c) {
                        dst[static_cast<size_t>(c) * r2 + dr * r + dc] = src[c];
                    }
                }
            }
        }
    }
}

inline void gelu_erf_inplace(std::vector<float>& x) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    for (float& v : x) {
        v = r_bf16(0.5f * v * (1.0f + std::erff(v * kInvSqrt2)));
    }
}

inline void assemble_image_span(
    const std::vector<float>& aligner_rows, // [n_llm_h * n_llm_w, text_dim]
    const std::vector<float>& img_start,    // [text_dim]
    const std::vector<float>& img_newline,  // [text_dim]
    const std::vector<float>& img_end,      // [text_dim]
    std::vector<float>& span_out,           // [S, text_dim]
    uint32_t n_llm_h, uint32_t n_llm_w, uint32_t text_dim
) {
    const uint32_t S = num_image_tokens(n_llm_h, n_llm_w);
    span_out.resize(static_cast<size_t>(S) * text_dim);
    auto put = [&](uint32_t row_idx, const float* src) {
        std::memcpy(span_out.data() + static_cast<size_t>(row_idx) * text_dim, src, static_cast<size_t>(text_dim) * sizeof(float));
    };
    uint32_t out_row = 0u;
    put(out_row++, img_start.data());
    for (uint32_t r = 0u; r < n_llm_h; ++r) {
        for (uint32_t c = 0u; c < n_llm_w; ++c) {
            put(out_row++, aligner_rows.data() + (static_cast<size_t>(r) * n_llm_w + c) * text_dim);
        }
        put(out_row++, img_newline.data());
    }
    put(out_row++, img_end.data());
}

// Raw FP32-accumulating matmul without BF16 output rounding (used to model row-parallel
// TP4 partial GEMMs before canonical ((r0 + r1) + (r2 + r3)) FP32 AllReduce).
inline void linear_f32_accum(
    const std::vector<float>& x, // [M, K]
    const std::vector<float>& w, // [N, K]
    std::vector<float>& out_f32, // [M, N]
    uint32_t M, uint32_t N, uint32_t K
) {
    out_f32.resize(static_cast<size_t>(M) * N);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xm = x.data() + static_cast<size_t>(m) * K;
        float* ym = out_f32.data() + static_cast<size_t>(m) * N;
        for (uint32_t n = 0u; n < N; ++n) {
            const float* wn = w.data() + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) acc += xm[k] * wn[k];
            ym[n] = acc;
        }
    }
}

// Canonical 4-rank pairwise FP32 AllReduce matching ClusterMesh::hypercube_allreduce_f32:
// ((r0 + r1) + (r2 + r3)) in FP32, then exact RNE BF16 round + optional bias.
inline void canonical_tp4_reduce_bf16(
    const std::vector<float> partials[4],
    const std::vector<float>* bias,
    std::vector<float>& out,
    uint32_t rows, uint32_t cols
) {
    out.resize(static_cast<size_t>(rows) * cols);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            const size_t idx = static_cast<size_t>(r) * cols + c;
            const float s01 = partials[0][idx] + partials[1][idx];
            const float s23 = partials[2][idx] + partials[3][idx];
            float v = r_bf16(s01 + s23);
            if (bias) v = r_bf16(v + (*bias)[c]);
            out[idx] = v;
        }
    }
}

} // namespace ds41::vision::cpu_ref
