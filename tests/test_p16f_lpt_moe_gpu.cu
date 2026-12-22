// ============================================================================
// tests/test_p16f_lpt_moe_gpu.cu — Pass 16F GB10 (sm_121a) Verification &
//   40-Layer Cold-L2 Silicon Benchmark for Persistent LPT Hybrid Decode MoE
//
// Verifies:
//   1. GPU 4-bucket LPT order kernel parity vs host reference (exact bijection,
//      descending buckets >=8, 4..7, 2..3, 1, ascending canonical ei within).
//   2. 0-ULP bit-exact parity (0 bit diffs in act_fp8, act_sc, moe_out) vs
//      ds41_decode_moe_opt.cuh across M = 1, 6, 8, 12, 16, 26, 48, 50, 64, 96
//      for LPT-2K (W1W3_LPT + W2_LPT) AND LPT-1K (Single Persistent Fused),
//      plus raw F8_E8M0 scales (offs==nullptr) and I_rank=512.
//   3. 0-ULP strict batch-invariance (M=1 == M=6 == M=16 == M=50 on token 0).
//   4. 5x consecutive CUDA-Graph replay determinism (self-resetting state proof).
//   5. Real cold-L2 GB10 40-layer silicon benchmark (CUDA-Graph & Eager) at
//      M = 6 (C1), 12 (C2), 16 (C4), 26 (C8), 50 (C16) under realistic
//      Random-ID Zipf, Tail-Heavy Zipf, and Uniform routing!
//
// -DDS41_TEST_INTER=768 runs 1 to 4 at the expert width of three ranks. That width has only the split
// kernels of modes 0 and 1, so every other mode asked for runs one of these.
// ============================================================================

#include "ds41_config.h"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_decode_moe_lpt.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace ds41;

#define CHECK_CUDA(expr)                                                            \
    do {                                                                            \
        cudaError_t _e = (expr);                                                    \
        if (_e != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s (%d)\n", __FILE__, __LINE__, \
                         cudaGetErrorString(_e), static_cast<int>(_e));             \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#ifndef DS41_TEST_INTER
#define DS41_TEST_INTER 576
#endif

namespace {

constexpr int kSMs = 48;
constexpr double kGb10CeilGBs = 239.0;

__global__ void fill_bytes_pattern_kernel(uint8_t* dst, size_t n, uint32_t seed, bool fp8_safe) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ seed;
        h ^= h >> 13;
        h *= 1274126177u;
        uint8_t v = static_cast<uint8_t>(h >> 24);
        if (fp8_safe) {
            if ((v & 0x7Fu) >= 0x78u) v = static_cast<uint8_t>((v & 0x80u) | 0x38u);
        }
        dst[i] = v;
    }
}

__global__ void gpu_clock_burn_kernel(uint4* buf, size_t n_u4, int iters) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (int it = 0; it < iters; ++it) {
        for (size_t i = tid; i < n_u4; i += stride) {
            uint4 v = buf[i];
            acc ^= v.x + v.y + v.z + v.w;
        }
    }
    if (tid == 0 && acc == 0xDEADBEEFu) buf[0].x = acc;
}

__global__ void zero_u32_kernel(uint32_t* p, int n) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) p[i] = 0u;
}

struct PackedHybridScales {
    std::vector<uint8_t>  blob;
    std::vector<uint32_t> offs;
};

static PackedHybridScales pack_hybrid_scales(int rows, int k_blks, uint32_t seed) {
    std::mt19937 rng(seed);
    PackedHybridScales out;
    out.offs.resize(static_cast<size_t>(rows));
    out.blob.reserve(static_cast<size_t>(rows) * (2u + static_cast<size_t>((k_blks + 3) / 4)));
    for (int r = 0; r < rows; ++r) {
        out.offs[static_cast<size_t>(r)] = static_cast<uint32_t>(out.blob.size());
        uint32_t roll = rng() % 100u;
        uint8_t base = static_cast<uint8_t>(122u + (rng() % 8u));
        if (roll < 80u) {
            out.blob.push_back(1u);
            out.blob.push_back(base);
            int nbytes = (k_blks + 7) / 8;
            for (int b = 0; b < nbytes; ++b) out.blob.push_back(static_cast<uint8_t>(rng() & 0xFFu));
        } else if (roll < 99u) {
            out.blob.push_back(2u);
            out.blob.push_back(base);
            int nbytes = (k_blks + 3) / 4;
            for (int b = 0; b < nbytes; ++b) out.blob.push_back(static_cast<uint8_t>(rng() & 0xFFu));
        } else {
            out.blob.push_back(0u);
            for (int kb = 0; kb < k_blks; ++kb) {
                out.blob.push_back(static_cast<uint8_t>(120u + (rng() % 12u)));
            }
        }
    }
    return out;
}

struct CsrRouting {
    int M = 0;
    int E_act = 0;
    int max_m_cnt = 0;
    int tail_heavy_m = 0;
    std::vector<int32_t> active_exp;
    std::vector<int32_t> expert_offs;
    std::vector<int32_t> expert_rows;
    std::vector<float>   pair_rw;
    std::vector<int32_t> tok_to_pairs;
    std::vector<uint8_t> pair_slot;
};

static CsrRouting build_routing_from_tok_eids(
    int M,
    const std::vector<std::vector<int>>& tok_eids,
    const std::vector<std::vector<float>>& tok_rws
) {
    const int E = kNumRoutedExperts;
    std::vector<int> cnt(static_cast<size_t>(E), 0);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < kTopK; ++k) ++cnt[static_cast<size_t>(tok_eids[static_cast<size_t>(m)][static_cast<size_t>(k)])];
    }
    CsrRouting r;
    r.M = M;
    std::vector<int> e_to_ei(static_cast<size_t>(E), -1);
    r.expert_offs.push_back(0);
    for (int e = 0; e < E; ++e) {
        if (cnt[static_cast<size_t>(e)] > 0) {
            e_to_ei[static_cast<size_t>(e)] = static_cast<int>(r.active_exp.size());
            r.active_exp.push_back(e);
            r.expert_offs.push_back(r.expert_offs.back() + cnt[static_cast<size_t>(e)]);
            if (cnt[static_cast<size_t>(e)] > r.max_m_cnt) r.max_m_cnt = cnt[static_cast<size_t>(e)];
        }
    }
    r.E_act = static_cast<int>(r.active_exp.size());
    if (r.E_act > 0) {
        int q_start = (r.E_act * 3) / 4;
        for (int ei = q_start; ei < r.E_act; ++ei) {
            int mc = r.expert_offs[static_cast<size_t>(ei + 1)] - r.expert_offs[static_cast<size_t>(ei)];
            if (mc > r.tail_heavy_m) r.tail_heavy_m = mc;
        }
    }
    r.expert_rows.resize(static_cast<size_t>(M * kTopK));
    r.pair_rw.resize(static_cast<size_t>(M * kTopK));
    r.tok_to_pairs.resize(static_cast<size_t>(M * kTopK));
    r.pair_slot.resize(static_cast<size_t>(M * kTopK));
    std::vector<int> cursor(static_cast<size_t>(r.E_act));
    for (int ei = 0; ei < r.E_act; ++ei) cursor[static_cast<size_t>(ei)] = r.expert_offs[static_cast<size_t>(ei)];
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < kTopK; ++k) {
            int ei = e_to_ei[static_cast<size_t>(tok_eids[static_cast<size_t>(m)][static_cast<size_t>(k)])];
            int p = cursor[static_cast<size_t>(ei)]++;
            r.expert_rows[static_cast<size_t>(p)] = m;
            r.pair_rw[static_cast<size_t>(p)] = tok_rws[static_cast<size_t>(m)][static_cast<size_t>(k)];
            r.pair_slot[static_cast<size_t>(p)] = static_cast<uint8_t>(k);
            r.tok_to_pairs[static_cast<size_t>(m * kTopK + k)] = p;
        }
    }
    return r;
}

enum class RoutingPattern {
    RandomZipf,    // Realistic DeepSeek Zipf: heavy experts at RANDOM expert IDs in 0..383!
    TailHeavyZipf, // Worst-case straggler: heavy Zipf experts at HIGHEST expert IDs (end of active_exp)!
    Uniform        // Uniform across active pool
};

static CsrRouting build_routing(
    int M, int target_e_act, RoutingPattern pat, uint32_t seed, int exp_offset, double zipf_alpha = 1.05
) {
    std::mt19937 rng(seed);
    const int E = kNumRoutedExperts;
    target_e_act = std::max(kTopK, std::min(target_e_act, std::min(M * kTopK, E)));
    std::vector<int> pool(static_cast<size_t>(target_e_act));
    for (int i = 0; i < target_e_act; ++i) pool[static_cast<size_t>(i)] = (exp_offset + i) % E;
    std::sort(pool.begin(), pool.end());

    // Order the pool by popularity rank!
    std::vector<int> ranked_pool = pool;
    if (pat == RoutingPattern::RandomZipf) {
        std::shuffle(ranked_pool.begin(), ranked_pool.end(), rng);
    } else if (pat == RoutingPattern::TailHeavyZipf) {
        std::reverse(ranked_pool.begin(), ranked_pool.end()); // heaviest at highest expert IDs!
    }

    std::vector<double> cdf(static_cast<size_t>(target_e_act));
    double sum = 0.0;
    for (int i = 0; i < target_e_act; ++i) {
        double w = (pat == RoutingPattern::Uniform) ? 1.0
                 : (1.0 / std::pow(static_cast<double>(i + 1), zipf_alpha));
        sum += w;
        cdf[static_cast<size_t>(i)] = sum;
    }
    for (double& v : cdf) v /= sum;

    std::vector<std::vector<int>> tok_eids(static_cast<size_t>(M));
    std::vector<std::vector<float>> tok_rws(static_cast<size_t>(M), std::vector<float>(kTopK));
    // Ensure target_e_act experts are hit at least once while keeping heavy Zipf head strong!
    // Force rare tail experts first, then sample Zipf for the rest.
    int forced_tail_idx = target_e_act - 1;
    int remaining_forced = std::min(target_e_act, std::max(0, target_e_act - std::min(target_e_act, M * kTopK / 3)));
    for (int m = 0; m < M; ++m) {
        auto& v = tok_eids[static_cast<size_t>(m)];
        while (static_cast<int>(v.size()) < kTopK) {
            int cand;
            if (remaining_forced > 0 && forced_tail_idx >= 0 && (static_cast<int>(v.size()) >= 3 || M * kTopK - m * kTopK <= remaining_forced + 6)) {
                cand = ranked_pool[static_cast<size_t>(forced_tail_idx--)];
                --remaining_forced;
            } else {
                double u = static_cast<double>(rng()) / static_cast<double>(rng.max());
                int idx = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                if (idx >= target_e_act) idx = target_e_act - 1;
                cand = ranked_pool[static_cast<size_t>(idx)];
            }
            if (std::find(v.begin(), v.end(), cand) == v.end()) v.push_back(cand);
        }
        std::sort(v.begin(), v.end());
        float rw_sum = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
            tok_rws[static_cast<size_t>(m)][static_cast<size_t>(k)] = 0.05f + 0.35f * (static_cast<float>(rng() & 0xFFFFu) / 65535.0f);
            rw_sum += tok_rws[static_cast<size_t>(m)][static_cast<size_t>(k)];
        }
        for (int k = 0; k < kTopK; ++k) {
            tok_rws[static_cast<size_t>(m)][static_cast<size_t>(k)] =
                (tok_rws[static_cast<size_t>(m)][static_cast<size_t>(k)] / rw_sum) * kRoutedScalingFactor;
        }
    }
    return build_routing_from_tok_eids(M, tok_eids, tok_rws);
}

struct DeviceRoutingSlot {
    int32_t* d_active_exp = nullptr;
    int32_t* d_expert_offs = nullptr;
    int32_t* d_expert_rows = nullptr;
    float*   d_pair_rw = nullptr;
    int32_t* d_tok_to_pairs = nullptr;
    uint8_t* d_pair_slot = nullptr;
    int32_t* d_num_active = nullptr;
    int E_act = 0;
    int max_m_cnt = 0;
    int tail_heavy_m = 0;

    void upload(const CsrRouting& r) {
        E_act = r.E_act;
        max_m_cnt = r.max_m_cnt;
        tail_heavy_m = r.tail_heavy_m;
        CHECK_CUDA(cudaMalloc(&d_active_exp, kNumRoutedExperts * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_expert_offs, (kNumRoutedExperts + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_expert_rows, r.expert_rows.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pair_rw, r.pair_rw.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_tok_to_pairs, r.tok_to_pairs.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pair_slot, r.pair_slot.size() * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&d_num_active, sizeof(int32_t)));

        CHECK_CUDA(cudaMemset(d_active_exp, 0, kNumRoutedExperts * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_active_exp, r.active_exp.data(), r.active_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_expert_offs, r.expert_offs.data(), r.expert_offs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_expert_rows, r.expert_rows.data(), r.expert_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pair_rw, r.pair_rw.data(), r.pair_rw.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tok_to_pairs, r.tok_to_pairs.data(), r.tok_to_pairs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pair_slot, r.pair_slot.data(), r.pair_slot.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        int32_t na = r.E_act;
        CHECK_CUDA(cudaMemcpy(d_num_active, &na, sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    void free_all() {
        if (d_active_exp) cudaFree(d_active_exp);
        if (d_expert_offs) cudaFree(d_expert_offs);
        if (d_expert_rows) cudaFree(d_expert_rows);
        if (d_pair_rw) cudaFree(d_pair_rw);
        if (d_tok_to_pairs) cudaFree(d_tok_to_pairs);
        if (d_pair_slot) cudaFree(d_pair_slot);
        if (d_num_active) cudaFree(d_num_active);
        *this = DeviceRoutingSlot{};
    }
};

} // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s (sm_%d%d, %d SMs, L2=%.1f MiB, SMEM/SM=%zu KiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                prop.sharedMemPerMultiprocessor / 1024u);

    constexpr int H = kHiddenSize;           // 5120
    constexpr int I_rank = DS41_TEST_INTER;  // 576, or 768 for three ranks
    constexpr int E = kNumRoutedExperts;     // 384
    constexpr int K_blks_H = H / 32;         // 160
    constexpr int K_blks_I = I_rank / 32;    // 18 or 24

    // ------------------------------------------------------------------------
    // 0. Occupancy report for ALL Pass 16F kernels vs P15I baseline
    // ------------------------------------------------------------------------
    {
        auto show_occ = [](const char* name, auto fn, bool three_cta_lpt = false) {
            int b = 0;
            CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, fn, 128, 0));
            if (three_cta_lpt) {
                cudaFuncAttributes attr{};
                CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
                std::printf("  %s: %d regs, %zu shared, %zu local bytes\n",
                            name, attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes);
                if (attr.sharedSizeBytes > 32768u) {
                    std::fprintf(stderr, "%s exceeds LPT shared memory budget (%zu B)\n", name, attr.sharedSizeBytes);
                    std::exit(1);
                }
            }
            std::printf("OCC %-34s: %d CTAs/SM (%d total)\n", name, b, b * kSMs);
        };
        show_occ("P15I W1W3 K32Seq<8,PDL>",   ds41::decode_moe_opt::rt_moe_decode_w1w3_p13c_k32pp_kernel<8, true>);
        show_occ("P15I W1W3 K32Seq<16,PDL>",  ds41::decode_moe_opt::rt_moe_decode_w1w3_p13c_k32pp_kernel<16, true>);
        show_occ("P15I W2-576<1,2,PDL>",      ds41::decode_moe_opt::rt_moe_decode_w2_fast_p13c_kernel<576, 1, 2, true, true, false>);
        show_occ("P16F W1W3-LPT<Compact,0>",   ds41::decode_moe_lpt::rt_moe_decode_w1w3_lpt_kernel<false, false>);
        show_occ("P16F W1W3-LPT<Heavy,0>",     ds41::decode_moe_lpt::rt_moe_decode_w1w3_lpt_kernel<true, false>);
        show_occ("P16F W2-LPT-576<M16,0>",     ds41::decode_moe_lpt::rt_moe_decode_w2_lpt_lockfree_kernel<576, false, false>);
        show_occ("P16F W2-LPT-576<M32,0>",     ds41::decode_moe_lpt::rt_moe_decode_w2_lpt_lockfree_kernel<576, true, false>);
        show_occ("P30A W1W3-Compact DMR2", ds41::decode_moe_lpt::rt_moe_decode_w1w3_lpt_kernel<false, false, 2>, true);
        show_occ("P30A W2-576 M16 LF", ds41::decode_moe_lpt::rt_moe_decode_w2_lpt_kernel<576, false, false, false, 0>, true);
        show_occ("P30A W2-768 M16 LF", ds41::decode_moe_lpt::rt_moe_decode_w2_lpt_kernel<768, false, false, false, 0>, true);
        show_occ("P30A W2-768 M16 TK DMR1", ds41::decode_moe_lpt::rt_moe_decode_w2_lpt_kernel<768, false, false, true, 1>, true);
        show_occ("P30A W2-576 M32 TK DMR1", ds41::decode_moe_lpt::rt_moe_decode_w2_lpt_kernel<576, false, true, true, 1>, true);
        show_occ("P30A W2-576 M32 LF DMR2", ds41::decode_moe_lpt::rt_moe_decode_w2_lpt_kernel<576, false, true, false, 2>, true);
        show_occ("P30A W2-512 M32 LF DMR2", ds41::decode_moe_lpt::rt_moe_decode_w2_lpt_kernel<512, false, true, false, 2>, true);
        show_occ("P16F FUSED-576<C3-LF,0>",     ds41::decode_moe_lpt::rt_moe_decode_lpt_fused_kernel<576, false, false, false, false>, true);
        show_occ("P16F FUSED-576<C3-TK,0>",     ds41::decode_moe_lpt::rt_moe_decode_lpt_fused_kernel<576, false, false, false, true>, true);
        show_occ("P16F FUSED-576<H2-LF,0>",     ds41::decode_moe_lpt::rt_moe_decode_lpt_fused_kernel<576, true, true, false, false>);
        show_occ("P16F FUSED-576<H2-TK,0>",     ds41::decode_moe_lpt::rt_moe_decode_lpt_fused_kernel<576, true, true, false, true>);
        show_occ("P27B FUSED-576<M32_3C-TK,0>", ds41::decode_moe_lpt::rt_moe_decode_lpt_fused_kernel<576, false, true, false, true>, true);
        show_occ("P27B FUSED-576<M32_3C-LF,0>", ds41::decode_moe_lpt::rt_moe_decode_lpt_fused_kernel<576, false, true, false, false>, true);
        show_occ("P27B FUSED-576<M32_3C-LF,2>", ds41::decode_moe_lpt::rt_moe_decode_lpt_fused_kernel<576, false, true, false, false, 2>, true);
        show_occ("P16F FUSED-512<H2-TK,0>",     ds41::decode_moe_lpt::rt_moe_decode_lpt_fused_kernel<512, true, true, false, true>);
        show_occ("P27B FUSED-512<M32_3C-LF,0>", ds41::decode_moe_lpt::rt_moe_decode_lpt_fused_kernel<512, false, true, false, false>, true);
    }

    // Allocate 384-expert MXFP4 pool
    const size_t w1_exp_bytes = static_cast<size_t>(I_rank) * (H / 2);
    const size_t w2_exp_bytes = static_cast<size_t>(H) * (I_rank / 2);
    uint8_t *d_w1_pool = nullptr, *d_w3_pool = nullptr, *d_w2_pool = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w1_pool, static_cast<size_t>(E) * w1_exp_bytes));
    CHECK_CUDA(cudaMalloc(&d_w3_pool, static_cast<size_t>(E) * w1_exp_bytes));
    CHECK_CUDA(cudaMalloc(&d_w2_pool, static_cast<size_t>(E) * w2_exp_bytes));
    fill_bytes_pattern_kernel<<<256, 256>>>(d_w1_pool, static_cast<size_t>(E) * w1_exp_bytes, 0x1111u, false);
    fill_bytes_pattern_kernel<<<256, 256>>>(d_w3_pool, static_cast<size_t>(E) * w1_exp_bytes, 0x3333u, false);
    fill_bytes_pattern_kernel<<<256, 256>>>(d_w2_pool, static_cast<size_t>(E) * w2_exp_bytes, 0x2222u, false);

    std::vector<uint8_t> h_s1_all, h_s3_all, h_s2_all;
    std::vector<uint32_t> h_o1_all, h_o3_all, h_o2_all;
    std::vector<size_t> s1_exp_off(E), s3_exp_off(E), s2_exp_off(E);
    std::vector<size_t> o1_exp_off(E), o3_exp_off(E), o2_exp_off(E);
    for (int e = 0; e < E; ++e) {
        auto p1 = pack_hybrid_scales(I_rank, K_blks_H, 1000u + static_cast<uint32_t>(e));
        auto p3 = pack_hybrid_scales(I_rank, K_blks_H, 2000u + static_cast<uint32_t>(e));
        auto p2 = pack_hybrid_scales(H,      K_blks_I, 3000u + static_cast<uint32_t>(e));
        s1_exp_off[e] = h_s1_all.size(); h_s1_all.insert(h_s1_all.end(), p1.blob.begin(), p1.blob.end());
        s3_exp_off[e] = h_s3_all.size(); h_s3_all.insert(h_s3_all.end(), p3.blob.begin(), p3.blob.end());
        s2_exp_off[e] = h_s2_all.size(); h_s2_all.insert(h_s2_all.end(), p2.blob.begin(), p2.blob.end());
        o1_exp_off[e] = h_o1_all.size(); h_o1_all.insert(h_o1_all.end(), p1.offs.begin(), p1.offs.end());
        o3_exp_off[e] = h_o3_all.size(); h_o3_all.insert(h_o3_all.end(), p3.offs.begin(), p3.offs.end());
        o2_exp_off[e] = h_o2_all.size(); h_o2_all.insert(h_o2_all.end(), p2.offs.begin(), p2.offs.end());
    }
    uint8_t *d_s1_pool = nullptr, *d_s3_pool = nullptr, *d_s2_pool = nullptr;
    uint32_t *d_o1_pool = nullptr, *d_o3_pool = nullptr, *d_o2_pool = nullptr;
    CHECK_CUDA(cudaMalloc(&d_s1_pool, h_s1_all.size()));
    CHECK_CUDA(cudaMalloc(&d_s3_pool, h_s3_all.size()));
    CHECK_CUDA(cudaMalloc(&d_s2_pool, h_s2_all.size()));
    CHECK_CUDA(cudaMalloc(&d_o1_pool, h_o1_all.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_o3_pool, h_o3_all.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_o2_pool, h_o2_all.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemcpy(d_s1_pool, h_s1_all.data(), h_s1_all.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s3_pool, h_s3_all.data(), h_s3_all.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s2_pool, h_s2_all.data(), h_s2_all.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_o1_pool, h_o1_all.data(), h_o1_all.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_o3_pool, h_o3_all.data(), h_o3_all.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_o2_pool, h_o2_all.data(), h_o2_all.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> h_w1_ptrs(E), h_w3_ptrs(E), h_w2_ptrs(E);
    std::vector<const uint8_t*> h_s1_ptrs(E), h_s3_ptrs(E), h_s2_ptrs(E);
    std::vector<const uint32_t*> h_o1_ptrs(E), h_o3_ptrs(E), h_o2_ptrs(E);
    for (int e = 0; e < E; ++e) {
        h_w1_ptrs[e] = d_w1_pool + static_cast<size_t>(e) * w1_exp_bytes;
        h_w3_ptrs[e] = d_w3_pool + static_cast<size_t>(e) * w1_exp_bytes;
        h_w2_ptrs[e] = d_w2_pool + static_cast<size_t>(e) * w2_exp_bytes;
        h_s1_ptrs[e] = d_s1_pool + s1_exp_off[e];
        h_s3_ptrs[e] = d_s3_pool + s3_exp_off[e];
        h_s2_ptrs[e] = d_s2_pool + s2_exp_off[e];
        h_o1_ptrs[e] = d_o1_pool + o1_exp_off[e];
        h_o3_ptrs[e] = d_o3_pool + o3_exp_off[e];
        h_o2_ptrs[e] = d_o2_pool + o2_exp_off[e];
    }
    const uint8_t **d_w1_ptrs, **d_w3_ptrs, **d_w2_ptrs, **d_s1_ptrs, **d_s3_ptrs, **d_s2_ptrs;
    const uint32_t **d_o1_ptrs, **d_o3_ptrs, **d_o2_ptrs;
    CHECK_CUDA(cudaMalloc(&d_w1_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_w3_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_w2_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_s1_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_s3_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_s2_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_o1_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_o3_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_o2_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMemcpy(d_w1_ptrs, h_w1_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w3_ptrs, h_w3_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_ptrs, h_w2_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s1_ptrs, h_s1_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s3_ptrs, h_s3_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s2_ptrs, h_s2_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_o1_ptrs, h_o1_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_o3_ptrs, h_o3_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_o2_ptrs, h_o2_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

    const double avg_s1_exp = static_cast<double>(h_s1_all.size() + h_o1_all.size() * 4) / E;
    const double avg_s3_exp = static_cast<double>(h_s3_all.size() + h_o3_all.size() * 4) / E;
    const double avg_s2_exp = static_cast<double>(h_s2_all.size() + h_o2_all.size() * 4) / E;
    const double tot_bytes_per_exp = 2.0 * w1_exp_bytes + avg_s1_exp + avg_s3_exp + w2_exp_bytes + avg_s2_exp;

    constexpr int MAX_M = 96;
    uint8_t *d_x_fp8, *d_x_sc, *d_act_fp8, *d_act_sc, *d_ref_act_fp8, *d_ref_act_sc;
    float *d_pair_out, *d_shared_out, *d_moe_out, *d_ref_moe_out;
    uint32_t *d_work_ctr, *d_ticket, *d_lpt_state;
    int32_t *d_lpt_ei, *d_bucket_offs;
    CHECK_CUDA(cudaMalloc(&d_x_fp8, MAX_M * H));
    CHECK_CUDA(cudaMalloc(&d_x_sc, MAX_M * K_blks_H));
    CHECK_CUDA(cudaMalloc(&d_act_fp8, MAX_M * kTopK * I_rank));
    CHECK_CUDA(cudaMalloc(&d_act_sc, MAX_M * kTopK * K_blks_I));
    CHECK_CUDA(cudaMalloc(&d_ref_act_fp8, MAX_M * kTopK * I_rank));
    CHECK_CUDA(cudaMalloc(&d_ref_act_sc, MAX_M * kTopK * K_blks_I));
    CHECK_CUDA(cudaMalloc(&d_pair_out, static_cast<size_t>(MAX_M) * kTopK * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_shared_out, static_cast<size_t>(MAX_M) * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_moe_out, static_cast<size_t>(MAX_M) * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ref_moe_out, static_cast<size_t>(MAX_M) * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_work_ctr, 32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_ticket, static_cast<size_t>(MAX_M) * ((H + 63) / 64) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_ticket, 0, static_cast<size_t>(MAX_M) * ((H + 63) / 64) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_lpt_state, ds41::decode_moe_lpt::kLptStateU32Count * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_lpt_state, 0, ds41::decode_moe_lpt::kLptStateU32Count * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_lpt_ei, E * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_bucket_offs, 5 * sizeof(int32_t)));

    fill_bytes_pattern_kernel<<<64, 256>>>(d_x_fp8, MAX_M * H, 0xAAAAu, true);
    {
        std::vector<uint8_t> hsc(MAX_M * K_blks_H);
        for (size_t i = 0; i < hsc.size(); ++i) hsc[i] = static_cast<uint8_t>(122 + (i * 7u) % 7u);
        CHECK_CUDA(cudaMemcpy(d_x_sc, hsc.data(), hsc.size(), cudaMemcpyHostToDevice));
        std::vector<float> hsh(MAX_M * H);
        for (size_t i = 0; i < hsh.size(); ++i) hsh[i] = static_cast<float>(static_cast<int>(i % 251) - 125) * 0.01f;
        CHECK_CUDA(cudaMemcpy(d_shared_out, hsh.data(), hsh.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Warm up GB10 clock
    uint4* d_burn = nullptr;
    CHECK_CUDA(cudaMalloc(&d_burn, 32ULL * 1024 * 1024));
    gpu_clock_burn_kernel<<<96, 256>>>(d_burn, (32ULL * 1024 * 1024) / 16, 40);
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    // ========================================================================
    // 1. GPU LPT Bucket Sort Parity Check vs Host Reference
    // ========================================================================
    {
        for (int M : {1, 6, 8, 12, 16, 26, 48, 50, 64, 96}) {
            auto r = build_routing(M, std::min(M * 4, 300), RoutingPattern::RandomZipf, 100u + static_cast<uint32_t>(M), 17);
            DeviceRoutingSlot sl;
            sl.upload(r);
            ds41::decode_moe_lpt::launch_build_lpt_order(sl.d_expert_offs, sl.d_num_active, d_lpt_ei, d_bucket_offs, d_work_ctr, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<int32_t> gpu_ord(static_cast<size_t>(r.E_act));
            int32_t gpu_bo[5] = {};
            CHECK_CUDA(cudaMemcpy(gpu_ord.data(), d_lpt_ei, gpu_ord.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gpu_bo, d_bucket_offs, sizeof(gpu_bo), cudaMemcpyDeviceToHost));

            std::vector<int32_t> ref_ord;
            int ref_bo[5] = {};
            ds41::decode_moe_lpt::build_lpt_order_host(r.expert_offs.data(), r.E_act, ref_ord, ref_bo);
            if (gpu_ord != ref_ord || std::memcmp(gpu_bo, ref_bo, sizeof(ref_bo)) != 0) {
                std::fprintf(stderr, "LPT SORT PARITY FAIL at M=%d (E_act=%d)!\n", M, r.E_act);
                return 1;
            }
            sl.free_all();
        }
        std::printf("\n[PASS] 1. GPU 4-Bucket LPT Order Parity (M=1,6,8,12,16,26,48,50,64,96): 100%% EXACT\n");
    }

    // ========================================================================
    // 2. 0-ULP Bit-Exact Parity vs ds41_decode_moe_opt.cuh + 5x Graph Replay
    // ========================================================================
    {
        cudaStream_t aux;
        cudaEvent_t fork, done;
        float* shared_copy = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&aux, cudaStreamNonBlocking));
        CHECK_CUDA(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
        CHECK_CUDA(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        CHECK_CUDA(cudaMalloc(&shared_copy, static_cast<size_t>(MAX_M) * H * sizeof(float)));
        std::vector<CsrRouting> routes;
        for (int M : {1, 6, 8, 12, 16, 17, 20, 24, 26, 28, 29, 31, 32, 48, 50, 64, 96}) {
            routes.push_back(build_routing(M, std::min(M * 4, 280), RoutingPattern::TailHeavyZipf,
                                           500u + static_cast<uint32_t>(M), 33));
        }
        // P0-B: three singleton experts are last in LPT order but first in
        // ticket order. Oversubscribe the grid so some CTAs must stay pending.
        std::vector<std::vector<int>> eids(32, {3, 4, 5, 6, 7, 8});
        eids[0] = {0, 1, 2, 3, 4, 5};
        routes.push_back(build_routing_from_tok_eids(32, eids,
            std::vector<std::vector<float>>(32, std::vector<float>(kTopK, 0.25f))));
        for (const auto& r : routes) {
            const int M = r.M;
            const int grid_sms = (&r == &routes.back()) ? 2 * kSMs : kSMs;
            DeviceRoutingSlot sl;
            sl.upload(r);

            // Reference: existing ds41_decode_moe_opt.cuh
            CHECK_CUDA(cudaMemsetAsync(d_ref_act_fp8, 0xAA, static_cast<size_t>(M) * kTopK * I_rank, stream));
            CHECK_CUDA(cudaMemsetAsync(d_ref_act_sc,  0xAA, static_cast<size_t>(M) * kTopK * K_blks_I, stream));
            CHECK_CUDA(cudaMemsetAsync(d_ref_moe_out, 0xAB, static_cast<size_t>(M) * H * sizeof(float), stream));
            zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
            ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                d_ref_act_fp8, d_ref_act_sc, M, H, I_rank, kSMs, sl.d_num_active, d_work_ctr + 0, stream, 0);
            ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                d_ref_act_fp8, d_ref_act_sc, sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                sl.d_expert_rows, sl.d_pair_slot, d_shared_out, d_ref_moe_out, d_ticket, d_work_ctr + 1,
                M, I_rank, H, kSMs, stream, 0);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<uint8_t>  a0(static_cast<size_t>(M) * kTopK * I_rank), a1(static_cast<size_t>(M) * kTopK * I_rank);
            std::vector<uint8_t>  s0(static_cast<size_t>(M) * kTopK * K_blks_I), s1(static_cast<size_t>(M) * kTopK * K_blks_I);
            std::vector<uint32_t> o0(static_cast<size_t>(M) * H), o1(static_cast<size_t>(M) * H);
            CHECK_CUDA(cudaMemcpy(a0.data(), d_ref_act_fp8, a0.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(s0.data(), d_ref_act_sc, s0.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(o0.data(), d_ref_moe_out, o0.size() * 4, cudaMemcpyDeviceToHost));

            auto verify_outputs = [&](const char* tag) {
                CHECK_CUDA(cudaMemcpy(a1.data(), d_act_fp8, a1.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(s1.data(), d_act_sc, s1.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(o1.data(), d_moe_out, o1.size() * 4, cudaMemcpyDeviceToHost));
                size_t da = 0, ds = 0, do_ = 0;
                for (size_t i = 0; i < a0.size(); ++i) if (a0[i] != a1[i]) ++da;
                for (size_t i = 0; i < s0.size(); ++i) if (s0[i] != s1[i]) ++ds;
                for (size_t i = 0; i < o0.size(); ++i) if (o0[i] != o1[i]) ++do_;
                if (da != 0 || ds != 0 || do_ != 0) {
                    std::fprintf(stderr, "0-ULP FAIL [%s] M=%d (E=%d, max_m=%d): act_fp8=%zu act_sc=%zu moe_out=%zu\n",
                                 tag, M, r.E_act, r.max_m_cnt, da, ds, do_);
                    std::exit(1);
                }
            };

            // (a) 2-Kernel LPT (W1W3_LPT + W2_LPT_LOCKFREE)
            CHECK_CUDA(cudaMemsetAsync(d_act_fp8, 0xCC, a1.size(), stream));
            CHECK_CUDA(cudaMemsetAsync(d_act_sc,  0xCC, s1.size(), stream));
            CHECK_CUDA(cudaMemsetAsync(d_moe_out, 0xCD, o1.size() * 4, stream));
            zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
            ds41::decode_moe_lpt::launch_decode_w1w3_lpt(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                d_act_fp8, d_act_sc, M, H, I_rank, kSMs, sl.d_num_active, d_work_ctr + 0, stream, -1);
            ds41::decode_moe_lpt::launch_decode_w2_lpt_lockfree(
                d_act_fp8, d_act_sc, sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                sl.d_expert_rows, sl.d_pair_slot, d_shared_out, d_pair_out, d_moe_out,
                d_ticket, d_work_ctr + 1, M, I_rank, H, kSMs, stream, -1);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            verify_outputs("LPT-2K");

            // Capture a real fork/join. Poison the destination before each replay
            // so reading it without the shared producer cannot pass by reuse.
            for (int mode_chk : {-1, 0, 1, 2, 3, 4, 5}) {
              for (bool split : {false, true}) {
                cudaGraph_t g_rep; cudaGraphExec_t e_rep;
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                CHECK_CUDA(cudaEventRecord(fork, stream));
                CHECK_CUDA(cudaStreamWaitEvent(aux, fork, 0));
                CHECK_CUDA(cudaMemcpyAsync(shared_copy, d_shared_out, o1.size() * sizeof(float),
                                           cudaMemcpyDeviceToDevice, aux));
                CHECK_CUDA(cudaEventRecord(done, aux));
                auto join = [&]() {
                    CHECK_CUDA(cudaStreamWaitEvent(stream, done, 0));
                    return true;
                };
                if (!ds41::decode_moe_lpt::launch_decode_moe_lpt_ordered(split, join,
                    d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_pair_slot,
                    sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                    d_w1_ptrs, d_s1_ptrs, d_o1_ptrs,
                    d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                    d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                    d_act_fp8, d_act_sc, shared_copy, d_pair_out, d_moe_out,
                    d_ticket, d_lpt_state, M, H, I_rank, grid_sms, stream, -1, nullptr, mode_chk)) return 1;
                CHECK_CUDA(cudaStreamEndCapture(stream, &g_rep));
                CHECK_CUDA(cudaGraphInstantiate(&e_rep, g_rep, nullptr, nullptr, 0));
                cudaGraphDestroy(g_rep);
                const int n_reps = (mode_chk == -1) ? 5 : 2;
                const char* mtag = (mode_chk == -1) ? "LPT-1K-Auto-5x"
                                 : (mode_chk == 0)  ? "LPT-1K-M0(C3-LF)"
                                 : (mode_chk == 1)  ? "LPT-1K-M1(C3-TK)"
                                 : (mode_chk == 2)  ? "LPT-1K-M2(H2-LF)"
                                 : (mode_chk == 3)  ? "LPT-1K-M3(H2-TK)"
                                 : (mode_chk == 4)  ? "LPT-1K-M4(M32_3C-TK)"
                                                    : "LPT-1K-M5(M32_3C-LF)";
                for (int rep = 0; rep < n_reps; ++rep) {
                    CHECK_CUDA(cudaMemsetAsync(d_act_fp8, 0xCE, a1.size(), stream));
                    CHECK_CUDA(cudaMemsetAsync(d_act_sc,  0xCE, s1.size(), stream));
                    CHECK_CUDA(cudaMemsetAsync(d_moe_out, 0xCF, o1.size() * 4, stream));
                    CHECK_CUDA(cudaMemsetAsync(shared_copy, 0xFF, o1.size() * sizeof(float), stream));
                    CHECK_CUDA(cudaGraphLaunch(e_rep, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    verify_outputs(split ? "P30A-split" : mtag);
                }
                cudaGraphExecDestroy(e_rep);
              }
            }
            sl.free_all();
        }
        CHECK_CUDA(cudaFree(shared_copy));
        CHECK_CUDA(cudaEventDestroy(done));
        CHECK_CUDA(cudaEventDestroy(fork));
        CHECK_CUDA(cudaStreamDestroy(aux));
        std::printf("[PASS] 2. 0-ULP Bit-Exact Parity vs P15I (M=1..96 | LPT-2K + fused/split modes 0..5 + 5x Graph Replay): 0 BIT DIFFS\n");
    }

    // ========================================================================
    // 3. Strict 0-ULP Batch-Invariance (M=1 == M=6 == M=16 == M=50 on token 0)
    // ========================================================================
    {
        std::vector<int> tok0_eids = {7, 42, 103, 199, 256, 371};
        std::vector<float> tok0_rws = {0.31f, 0.28f, 0.26f, 0.24f, 0.22f, 0.19f};
        auto run_for_M = [&](int M) -> std::vector<uint32_t> {
            std::mt19937 rng(999u + static_cast<uint32_t>(M));
            std::vector<std::vector<int>> eids(static_cast<size_t>(M));
            std::vector<std::vector<float>> rws(static_cast<size_t>(M), std::vector<float>(kTopK));
            eids[0] = tok0_eids; rws[0] = tok0_rws;
            for (int m = 1; m < M; ++m) {
                // Deliberately put heavy contention on token 0's experts too (m_cnt >= 16)!
                if (m <= 18) eids[static_cast<size_t>(m)].push_back(371);
                if (m <= 9)  eids[static_cast<size_t>(m)].push_back(199);
                while (static_cast<int>(eids[static_cast<size_t>(m)].size()) < kTopK) {
                    int c = static_cast<int>(rng() % E);
                    if (std::find(eids[static_cast<size_t>(m)].begin(), eids[static_cast<size_t>(m)].end(), c) == eids[static_cast<size_t>(m)].end()) {
                        eids[static_cast<size_t>(m)].push_back(c);
                    }
                }
                std::sort(eids[static_cast<size_t>(m)].begin(), eids[static_cast<size_t>(m)].end());
                for (int k = 0; k < kTopK; ++k) rws[static_cast<size_t>(m)][static_cast<size_t>(k)] = 0.25f;
            }
            DeviceRoutingSlot sl;
            sl.upload(build_routing_from_tok_eids(M, eids, rws));
            CHECK_CUDA(cudaMemsetAsync(d_moe_out, 0xEE, static_cast<size_t>(M) * H * sizeof(float), stream));
            ds41::decode_moe_lpt::launch_decode_moe_lpt_fused(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_pair_slot,
                sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs,
                d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                d_act_fp8, d_act_sc, d_shared_out, d_pair_out, d_moe_out,
                d_ticket, d_lpt_state, M, H, I_rank, kSMs, stream, -1);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint32_t> out0(H);
            CHECK_CUDA(cudaMemcpy(out0.data(), d_moe_out, H * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            sl.free_all();
            return out0;
        };
        auto t0_m1 = run_for_M(1);
        for (int M : {6, 8, 12, 16, 26, 48, 50, 64}) {
            auto t0_m = run_for_M(M);
            size_t diffs = 0;
            for (int i = 0; i < H; ++i) if (t0_m1[i] != t0_m[i]) ++diffs;
            if (diffs != 0) {
                std::fprintf(stderr, "BATCH-INVARIANCE FAIL: M=1 vs M=%d -> %zu diffs\n", M, diffs);
                return 1;
            }
        }
        std::printf("[PASS] 3. 0-ULP Batch-Invariance (M=1 == 6 == 8 == 12 == 16 == 26 == 48 == 50 == 64): 0 BIT DIFFS\n");
    }

    // ========================================================================
    // 3b. Extra 0-ULP Parity Checks: Raw F8_E8M0 scales (offs==nullptr) & I_rank=512
    // ========================================================================
    {
        const size_t raw_s1_bytes = static_cast<size_t>(I_rank) * K_blks_H;
        const size_t raw_s2_bytes = static_cast<size_t>(H) * K_blks_I;
        uint8_t *d_rs1, *d_rs3, *d_rs2;
        CHECK_CUDA(cudaMalloc(&d_rs1, 32 * raw_s1_bytes));
        CHECK_CUDA(cudaMalloc(&d_rs3, 32 * raw_s1_bytes));
        CHECK_CUDA(cudaMalloc(&d_rs2, 32 * raw_s2_bytes));
        std::vector<uint8_t> h1(32 * raw_s1_bytes), h3(32 * raw_s1_bytes), h2(32 * raw_s2_bytes);
        for (size_t i = 0; i < h1.size(); ++i) h1[i] = static_cast<uint8_t>(123 + (i * 13u) % 6u);
        for (size_t i = 0; i < h3.size(); ++i) h3[i] = static_cast<uint8_t>(124 + (i * 17u) % 6u);
        for (size_t i = 0; i < h2.size(); ++i) h2[i] = static_cast<uint8_t>(122 + (i * 19u) % 6u);
        CHECK_CUDA(cudaMemcpy(d_rs1, h1.data(), h1.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rs3, h3.data(), h3.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rs2, h2.data(), h2.size(), cudaMemcpyHostToDevice));
        std::vector<const uint8_t*> hrs1(E), hrs3(E), hrs2(E);
        for (int e = 0; e < E; ++e) {
            hrs1[e] = d_rs1 + static_cast<size_t>(e % 32) * raw_s1_bytes;
            hrs3[e] = d_rs3 + static_cast<size_t>(e % 32) * raw_s1_bytes;
            hrs2[e] = d_rs2 + static_cast<size_t>(e % 32) * raw_s2_bytes;
        }
        const uint8_t **d_rs1_p, **d_rs3_p, **d_rs2_p;
        CHECK_CUDA(cudaMalloc(&d_rs1_p, E * sizeof(void*)));
        CHECK_CUDA(cudaMalloc(&d_rs3_p, E * sizeof(void*)));
        CHECK_CUDA(cudaMalloc(&d_rs2_p, E * sizeof(void*)));
        CHECK_CUDA(cudaMemcpy(d_rs1_p, hrs1.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rs3_p, hrs3.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rs2_p, hrs2.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

        for (int M : {6, 12, 16, 26, 50}) {
            DeviceRoutingSlot sl;
            sl.upload(build_routing(M, std::min(M * 4, 160), RoutingPattern::TailHeavyZipf, 777u + static_cast<uint32_t>(M), 11));
            zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
            ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                d_w1_ptrs, d_rs1_p, nullptr, d_w3_ptrs, d_rs3_p, nullptr,
                d_ref_act_fp8, d_ref_act_sc, M, H, I_rank, kSMs, sl.d_num_active, d_work_ctr + 0, stream, 0);
            ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                d_ref_act_fp8, d_ref_act_sc, sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w2_ptrs, d_rs2_p, nullptr,
                sl.d_expert_rows, sl.d_pair_slot, d_shared_out, d_ref_moe_out, d_ticket, d_work_ctr + 1,
                M, I_rank, H, kSMs, stream, 0);

            zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
            ds41::decode_moe_lpt::launch_decode_moe_lpt_auto(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_pair_slot,
                sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w1_ptrs, d_rs1_p, nullptr, d_w3_ptrs, d_rs3_p, nullptr, d_w2_ptrs, d_rs2_p, nullptr,
                d_act_fp8, d_act_sc, d_shared_out, d_pair_out, d_moe_out,
                d_ticket, d_lpt_state, d_work_ctr, M, H, I_rank, kSMs, stream, -1);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint32_t> o0(static_cast<size_t>(M) * H), o1(static_cast<size_t>(M) * H);
            CHECK_CUDA(cudaMemcpy(o0.data(), d_ref_moe_out, o0.size() * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(o1.data(), d_moe_out, o1.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < o0.size(); ++i) {
                if (o0[i] != o1[i]) { std::fprintf(stderr, "RAW-SCALE 0-ULP FAIL M=%d\n", M); return 1; }
            }
            sl.free_all();
        }
        cudaFree(d_rs1); cudaFree(d_rs3); cudaFree(d_rs2);
        cudaFree(d_rs1_p); cudaFree(d_rs3_p); cudaFree(d_rs2_p);

        // I_rank = 512 hybrid scale 0-ULP check on M = 6, 16, 50
        constexpr int I512 = 512;
        constexpr int K512_BLKS = I512 / 32;
        std::vector<uint8_t> h512_s2; std::vector<uint32_t> h512_o2;
        std::vector<size_t> s512_off(32), o512_off(32);
        for (int e = 0; e < 32; ++e) {
            auto p2 = pack_hybrid_scales(H, K512_BLKS, 51200u + static_cast<uint32_t>(e));
            s512_off[e] = h512_s2.size(); h512_s2.insert(h512_s2.end(), p2.blob.begin(), p2.blob.end());
            o512_off[e] = h512_o2.size(); h512_o2.insert(h512_o2.end(), p2.offs.begin(), p2.offs.end());
        }
        uint8_t* d_s512; uint32_t* d_o512;
        CHECK_CUDA(cudaMalloc(&d_s512, h512_s2.size()));
        CHECK_CUDA(cudaMalloc(&d_o512, h512_o2.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemcpy(d_s512, h512_s2.data(), h512_s2.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_o512, h512_o2.data(), h512_o2.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        std::vector<const uint8_t*> hs512(E); std::vector<const uint32_t*> ho512(E);
        for (int e = 0; e < E; ++e) { hs512[e] = d_s512 + s512_off[e % 32]; ho512[e] = d_o512 + o512_off[e % 32]; }
        const uint8_t** d_s512_p; const uint32_t** d_o512_p;
        CHECK_CUDA(cudaMalloc(&d_s512_p, E * sizeof(void*)));
        CHECK_CUDA(cudaMalloc(&d_o512_p, E * sizeof(void*)));
        CHECK_CUDA(cudaMemcpy(d_s512_p, hs512.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_o512_p, ho512.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

        for (int M : {6, 16, 50}) {
            DeviceRoutingSlot sl;
            sl.upload(build_routing(M, std::min(M * 4, 140), RoutingPattern::TailHeavyZipf, 888u + static_cast<uint32_t>(M), 5));
            zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
            ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                d_ref_act_fp8, d_ref_act_sc, M, H, I512, kSMs, sl.d_num_active, d_work_ctr + 0, stream, 0);
            ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                d_ref_act_fp8, d_ref_act_sc, sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w2_ptrs, d_s512_p, d_o512_p,
                sl.d_expert_rows, sl.d_pair_slot, d_shared_out, d_ref_moe_out, d_ticket, d_work_ctr + 1,
                M, I512, H, kSMs, stream, 0);

            zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
            ds41::decode_moe_lpt::launch_decode_moe_lpt_auto(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_pair_slot,
                sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs, d_w2_ptrs, d_s512_p, d_o512_p,
                d_act_fp8, d_act_sc, d_shared_out, d_pair_out, d_moe_out,
                d_ticket, d_lpt_state, d_work_ctr, M, H, I512, kSMs, stream, -1);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint32_t> o0(static_cast<size_t>(M) * H), o1(static_cast<size_t>(M) * H);
            CHECK_CUDA(cudaMemcpy(o0.data(), d_ref_moe_out, o0.size() * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(o1.data(), d_moe_out, o1.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < o0.size(); ++i) {
                if (o0[i] != o1[i]) { std::fprintf(stderr, "I512 0-ULP FAIL M=%d\n", M); return 1; }
            }
            sl.free_all();
        }
        cudaFree(d_s512); cudaFree(d_o512); cudaFree(d_s512_p); cudaFree(d_o512_p);
        std::printf("[PASS] 4. Raw F8_E8M0 Scales & I_rank=512 0-ULP Parity (M=6,12,16,26,50): 0 BIT DIFFS\n");
    }
    if (I_rank != kMoeInterPerRank) {
        std::printf("\nALL PARITY CHECKS PASSED AT EXPERT WIDTH %d (the benchmarks run at %d)\n", I_rank, kMoeInterPerRank);
        return 0;
    }

    // ========================================================================
    // 4. Real Cold-L2 GB10 40-Layer Silicon Benchmark (C1/C2/C4/C8/C16!)
    //    Compares BEFORE (P15I) vs LPT-W1W3+P15I-W2 vs LPT-2K vs LPT-1K-Fused!
    // ========================================================================
    struct BenchCase {
        int M;
        int E_act;
        RoutingPattern pat;
        const char* label;
    };
    const BenchCase cases[] = {
        {6,  22,  RoutingPattern::RandomZipf,    "M=6  C1  RandZipf"},
        {12, 46,  RoutingPattern::RandomZipf,    "M=12 C2  RandZipf"},
        {16, 58,  RoutingPattern::RandomZipf,    "M=16 C4  RandZipf"},
        {26, 92,  RoutingPattern::RandomZipf,    "M=26 C8  RandZipf"},
        {50, 160, RoutingPattern::RandomZipf,    "M=50 C16 RandZipf"},
        {12, 46,  RoutingPattern::TailHeavyZipf, "M=12 C2  TailZipf"},
        {16, 58,  RoutingPattern::TailHeavyZipf, "M=16 C4  TailZipf"},
        {26, 92,  RoutingPattern::TailHeavyZipf, "M=26 C8  TailZipf"},
        {50, 160, RoutingPattern::TailHeavyZipf, "M=50 C16 TailZipf"},
        {6,  30,  RoutingPattern::Uniform,       "M=6  C1  Uniform "},
        {50, 210, RoutingPattern::Uniform,       "M=50 C16 Uniform "},
    };

    std::printf("\n=== 40-LAYER COLD-L2 GB10 SILICON BENCHMARK (CUDA Graph, ms/40L & GB/s) ===\n");
    std::printf("%-18s | E/maxM | %-10s | %-10s | %-10s | %-10s | %-10s | Auto Delta\n",
                "Case", "P15I Base", "P16F Auto", "LPT-1K(LF)", "LPT-1K(CT)", "LPT-W1+P2");
    std::printf("-------------------+--------+------------+------------+------------+------------+------------+------------\n");

    for (const auto& bc : cases) {
        const int n_slots = 16;
        const int layers_per_graph = (bc.E_act < 60) ? 16 : 8;
        std::vector<DeviceRoutingSlot> slots(static_cast<size_t>(n_slots));
        int actual_e_sum = 0, max_m_seen = 0;
        for (int s = 0; s < n_slots; ++s) {
            auto r = build_routing(bc.M, bc.E_act, bc.pat, 42u + static_cast<uint32_t>(s) * 131u, (s * bc.E_act) % E);
            actual_e_sum += r.E_act;
            if (r.max_m_cnt > max_m_seen) max_m_seen = r.max_m_cnt;
            slots[static_cast<size_t>(s)].upload(r);
        }
        const double avg_e = static_cast<double>(actual_e_sum) / n_slots;
        const int reps = (bc.E_act <= 60) ? 10 : 5;

        auto capture_exec = [&](auto launch_fn) -> cudaGraphExec_t {
            cudaGraph_t graph; cudaGraphExec_t exec;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int l = 0; l < layers_per_graph; ++l) launch_fn(slots[static_cast<size_t>(l % n_slots)]);
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            return exec;
        };
        auto time_exec_us = [&](cudaGraphExec_t exec) -> double {
            cudaEvent_t e0, e1;
            CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
            CHECK_CUDA(cudaEventRecord(e0, stream));
            for (int r = 0; r < reps; ++r) CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaEventRecord(e1, stream));
            CHECK_CUDA(cudaEventSynchronize(e1));
            float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            return (static_cast<double>(ms) * 1000.0) / (reps * layers_per_graph);
        };

        auto run_p15i = [&](const DeviceRoutingSlot& sl) {
            zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
            ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                d_act_fp8, d_act_sc, bc.M, H, I_rank, kSMs, sl.d_num_active, d_work_ctr + 0, stream, -1);
            ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                d_act_fp8, d_act_sc, sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                sl.d_expert_rows, sl.d_pair_slot, d_shared_out, d_moe_out, d_ticket, d_work_ctr + 1,
                bc.M, I_rank, H, kSMs, stream, -1);
        };
        auto run_lpt_w1_p2 = [&](const DeviceRoutingSlot& sl) {
            zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
            ds41::decode_moe_lpt::launch_decode_w1w3_lpt(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                d_act_fp8, d_act_sc, bc.M, H, I_rank, kSMs, sl.d_num_active, d_work_ctr + 0, stream, -1);
            ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                d_act_fp8, d_act_sc, sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                sl.d_expert_rows, sl.d_pair_slot, d_shared_out, d_moe_out, d_ticket, d_work_ctr + 1,
                bc.M, I_rank, H, kSMs, stream, -1);
        };
        auto run_lpt_1k = [&](const DeviceRoutingSlot& sl, int heavy_ov) {
            ds41::decode_moe_lpt::launch_decode_moe_lpt_fused(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_pair_slot,
                sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs,
                d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                d_act_fp8, d_act_sc, d_shared_out, d_pair_out, d_moe_out,
                d_ticket, d_lpt_state, bc.M, H, I_rank, kSMs, stream, -1, nullptr, heavy_ov);
        };

        auto run_auto = [&](const DeviceRoutingSlot& sl) {
            if (bc.M > 32) zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
            ds41::decode_moe_lpt::launch_decode_moe_lpt_auto(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_pair_slot,
                sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs,
                d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                d_act_fp8, d_act_sc, d_shared_out, d_pair_out, d_moe_out,
                d_ticket, d_lpt_state, d_work_ctr, bc.M, H, I_rank, kSMs, stream, -1);
        };

        cudaGraphExec_t ex_base = capture_exec(run_p15i);
        cudaGraphExec_t ex_auto = capture_exec(run_auto);
        cudaGraphExec_t ex_lf   = capture_exec([&](const DeviceRoutingSlot& sl) { run_lpt_1k(sl, 0); });
        cudaGraphExec_t ex_ct   = capture_exec([&](const DeviceRoutingSlot& sl) { run_lpt_1k(sl, 1); });
        cudaGraphExec_t ex_w1p2 = capture_exec(run_lpt_w1_p2);

        // Warmup all 5 graphs + interleaved median of 3
        CHECK_CUDA(cudaGraphLaunch(ex_base, stream));
        CHECK_CUDA(cudaGraphLaunch(ex_auto, stream));
        CHECK_CUDA(cudaGraphLaunch(ex_lf,   stream));
        CHECK_CUDA(cudaGraphLaunch(ex_ct,   stream));
        CHECK_CUDA(cudaGraphLaunch(ex_w1p2, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        double t_base[3], t_auto[3], t_lf[3], t_ct[3], t_w1p2[3];
        for (int k = 0; k < 3; ++k) {
            t_base[k] = time_exec_us(ex_base);
            t_auto[k] = time_exec_us(ex_auto);
            t_lf[k]   = time_exec_us(ex_lf);
            t_ct[k]   = time_exec_us(ex_ct);
            t_w1p2[k] = time_exec_us(ex_w1p2);
        }
        std::sort(t_base, t_base + 3);
        std::sort(t_auto, t_auto + 3);
        std::sort(t_lf,   t_lf   + 3);
        std::sort(t_ct,   t_ct   + 3);
        std::sort(t_w1p2, t_w1p2 + 3);

        const double m_base = t_base[1] * 40.0 / 1000.0;
        const double m_auto = t_auto[1] * 40.0 / 1000.0;
        const double m_lf   = t_lf[1]   * 40.0 / 1000.0;
        const double m_ct   = t_ct[1]   * 40.0 / 1000.0;
        const double m_w1p2 = t_w1p2[1] * 40.0 / 1000.0;
        const double auto_us = m_auto * 1000.0 / 40.0;
        const double auto_gbs = (avg_e * tot_bytes_per_exp) / (auto_us * 1e3);

        std::printf("%-18s | %3.0f/%2d | %7.2f ms | %7.2f ms | %7.2f ms | %7.2f ms | %7.2f ms | %+6.2f ms (%.0f GB/s)\n",
                    bc.label, avg_e, max_m_seen, m_base, m_auto, m_lf, m_ct, m_w1p2,
                    m_auto - m_base, auto_gbs);

        cudaGraphExecDestroy(ex_base);
        cudaGraphExecDestroy(ex_auto);
        cudaGraphExecDestroy(ex_lf);
        cudaGraphExecDestroy(ex_ct);
        cudaGraphExecDestroy(ex_w1p2);
        for (auto& sl : slots) sl.free_all();
    }

    // ========================================================================
    // 5. Pass 27B GB10 Silicon A/B: Mode 0 vs 1 vs 4 (M32_3C-TK) vs 5 (M32_3C-LF)
    //    vs 3 (H2-TK) across M = 6, 8, 12, 16, 20, 24, 32 (40L extrapolated ms)
    // ========================================================================
    {
        struct P27bCase {
            int M;
            int E_act;
            RoutingPattern pat;
            double alpha;
            const char* label;
        };
        const P27bCase p27_cases[] = {
            // Real 6-of-128 active-pool routing (Zipf alpha=1.05 & TailHeavy)
            {6,  24,  RoutingPattern::RandomZipf,    1.05, "M=6  6/128 RandZ"},
            {8,  32,  RoutingPattern::RandomZipf,    1.05, "M=8  6/128 RandZ"},
            {12, 46,  RoutingPattern::RandomZipf,    1.05, "M=12 6/128 RandZ"},
            {16, 58,  RoutingPattern::RandomZipf,    1.05, "M=16 6/128 RandZ"},
            {20, 72,  RoutingPattern::RandomZipf,    1.05, "M=20 6/128 RandZ"},
            {24, 84,  RoutingPattern::RandomZipf,    1.05, "M=24 6/128 RandZ"},
            {32, 108, RoutingPattern::RandomZipf,    1.05, "M=32 6/128 RandZ"},
            // Heavy Zipf concentration (alpha=1.25 -> m_cnt=17..32 heavy experts!)
            {16, 42,  RoutingPattern::RandomZipf,    1.25, "M=16 6/128 HvyZ "},
            {20, 52,  RoutingPattern::RandomZipf,    1.25, "M=20 6/128 HvyZ "},
            {24, 62,  RoutingPattern::RandomZipf,    1.25, "M=24 6/128 HvyZ "},
            {32, 80,  RoutingPattern::RandomZipf,    1.25, "M=32 6/128 HvyZ "},
            // Tail-heavy Zipf straggler test
            {16, 58,  RoutingPattern::TailHeavyZipf, 1.05, "M=16 6/128 TailZ"},
            {24, 84,  RoutingPattern::TailHeavyZipf, 1.05, "M=24 6/128 TailZ"},
            {32, 108, RoutingPattern::TailHeavyZipf, 1.05, "M=32 6/128 TailZ"},
            // Uniform 6-of-128 routing
            {16, 68,  RoutingPattern::Uniform,       1.00, "M=16 6/128 Unif "},
            {24, 92,  RoutingPattern::Uniform,       1.00, "M=24 6/128 Unif "},
            {32, 112, RoutingPattern::Uniform,       1.00, "M=32 6/128 Unif "},
        };

        std::printf("\n=== PASS 27B GB10 SILICON A/B (40L COLD-L2 CUDA GRAPH, ms/40L) ===\n");
        std::printf("%-17s | E/maxM | %-8s | %-8s | %-8s | %-8s | %-8s | Best vs CurDef\n",
                    "Case", "M0(C-LF)", "M1(C-TK)", "M4(3C-T)", "M5(3C-L)", "M3(H-TK)");
        std::printf("------------------+--------+----------+----------+----------+----------+----------+---------------------\n");

        for (const auto& bc : p27_cases) {
            const int n_slots = 16;
            const int layers_per_graph = (bc.E_act < 64) ? 16 : 8;
            std::vector<DeviceRoutingSlot> slots(static_cast<size_t>(n_slots));
            int actual_e_sum = 0, max_m_seen = 0;
            for (int s = 0; s < n_slots; ++s) {
                auto r = build_routing(bc.M, bc.E_act, bc.pat, 2700u + static_cast<uint32_t>(s) * 137u, (s * bc.E_act) % E, bc.alpha);
                actual_e_sum += r.E_act;
                if (r.max_m_cnt > max_m_seen) max_m_seen = r.max_m_cnt;
                slots[static_cast<size_t>(s)].upload(r);
            }
            const double avg_e = static_cast<double>(actual_e_sum) / n_slots;
            const int reps = (bc.E_act <= 64) ? 10 : 6;

            auto capture_mode = [&](int m_ov) -> cudaGraphExec_t {
                cudaGraph_t graph; cudaGraphExec_t exec;
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                for (int l = 0; l < layers_per_graph; ++l) {
                    const auto& sl = slots[static_cast<size_t>(l % n_slots)];
                    ds41::decode_moe_lpt::launch_decode_moe_lpt_fused(
                        d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_pair_slot,
                        sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                        d_w1_ptrs, d_s1_ptrs, d_o1_ptrs,
                        d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                        d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                        d_act_fp8, d_act_sc, d_shared_out, d_pair_out, d_moe_out,
                        d_ticket, d_lpt_state, bc.M, H, I_rank, kSMs, stream, -1, nullptr, m_ov);
                }
                CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
                CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                cudaGraphDestroy(graph);
                return exec;
            };
            auto time_us = [&](cudaGraphExec_t exec) -> double {
                cudaEvent_t e0, e1;
                CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
                CHECK_CUDA(cudaEventRecord(e0, stream));
                for (int r = 0; r < reps; ++r) CHECK_CUDA(cudaGraphLaunch(exec, stream));
                CHECK_CUDA(cudaEventRecord(e1, stream));
                CHECK_CUDA(cudaEventSynchronize(e1));
                float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
                cudaEventDestroy(e0); cudaEventDestroy(e1);
                return (static_cast<double>(ms) * 1000.0) / (reps * layers_per_graph);
            };

            const int modes[5] = {0, 1, 4, 5, 3};
            const char* mnames[5] = {"M0", "M1", "M4", "M5", "M3"};
            cudaGraphExec_t ex[5];
            for (int i = 0; i < 5; ++i) {
                ex[i] = capture_mode(modes[i]);
                CHECK_CUDA(cudaGraphLaunch(ex[i], stream));
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));

            double tm[5][3];
            for (int k = 0; k < 3; ++k) {
                for (int i = 0; i < 5; ++i) tm[i][k] = time_us(ex[i]);
            }
            double ms40[5];
            int best_i = 0;
            for (int i = 0; i < 5; ++i) {
                std::sort(tm[i], tm[i] + 3);
                ms40[i] = tm[i][1] * 40.0 / 1000.0;
                if (ms40[i] < ms40[best_i]) best_i = i;
            }
            const double cur_def = (bc.M <= 12) ? ms40[0] : ms40[1];
            const double best_gbs = (avg_e * tot_bytes_per_exp) / ((ms40[best_i] * 1000.0 / 40.0) * 1e3);
            std::printf("%-17s | %3.0f/%2d | %6.2fms | %6.2fms | %6.2fms | %6.2fms | %6.2fms | %s %+6.2fms (%.0f GB/s)\n",
                        bc.label, avg_e, max_m_seen, ms40[0], ms40[1], ms40[2], ms40[3], ms40[4],
                        mnames[best_i], ms40[best_i] - cur_def, best_gbs);

            for (int i = 0; i < 5; ++i) cudaGraphExecDestroy(ex[i]);
            for (auto& sl : slots) sl.free_all();
        }
    }

    // ========================================================================
    // 6. Pass 27B Asymmetric Wormhole (`4096+1024`) A/B & 0-ULP Parity at M=6,7,8
    // ========================================================================
    {
        ds41::comm::GpuDirectRingControl* d_ctrl = nullptr;
        ds41::comm::GpuRingDevState* d_ds = nullptr;
        ds41::wormhole::WormholeSharedWaveSync* d_wsync = nullptr;
        float* d_tx_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ctrl, sizeof(ds41::comm::GpuDirectRingControl)));
        CHECK_CUDA(cudaMalloc(&d_ds, sizeof(ds41::comm::GpuRingDevState)));
        CHECK_CUDA(cudaMalloc(&d_wsync, sizeof(ds41::wormhole::WormholeSharedWaveSync)));
        CHECK_CUDA(cudaMalloc(&d_tx_buf, static_cast<size_t>(16) * H * sizeof(float)));

        auto reset_mock_ring = [&]() {
            ds41::comm::GpuDirectRingControl h_ctrl{};
            h_ctrl.direct_mr_enabled = 1u;
            for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) {
                h_ctrl.slots[s].send_done_seq = 1000000000ull; // infinite send credit for standalone kernel bench
            }
            ds41::comm::GpuRingDevState h_ds{};
            h_ds.self_rank = 0u;
            h_ds.initial_seq = 0ull;
            h_ds.gpu_seq_counter = 0ull;
            h_ds.direct_mr_enabled = 1u;
            for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) {
                h_ds.tx_buf[s] = reinterpret_cast<uint8_t*>(d_tx_buf);
            }
            CHECK_CUDA(cudaMemcpy(d_ctrl, &h_ctrl, sizeof(h_ctrl), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ds, &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemset(d_wsync, 0, sizeof(ds41::wormhole::WormholeSharedWaveSync)));
        };

        std::printf("\n=== PASS 27B ASYMMETRIC WORMHOLE (4096+1024) A/B AT M=6,7,8 (40L ms) ===\n");
        std::printf("%-10s | %-10s | %-10s | %-10s | Asym-Std   | Asym-1Wave | 0-ULP\n",
                    "M (6/128)", "DMR=0(Std)", "DMR=1(1W)", "DMR=2(4K+1K)");
        std::printf("-----------+------------+------------+------------+------------+------------+------\n");

        for (int M : {6, 7, 8}) {
            const int n_slots = 16;
            const int E_act = M * 4;
            std::vector<DeviceRoutingSlot> slots(static_cast<size_t>(n_slots));
            for (int s = 0; s < n_slots; ++s) {
                auto r = build_routing(M, E_act, RoutingPattern::RandomZipf, 3700u + static_cast<uint32_t>(M * 19 + s * 131), (s * E_act) % E, 1.05);
                slots[static_cast<size_t>(s)].upload(r);
            }

            // 0-ULP parity check: DMR=0 (d_moe_out) vs DMR=2 (d_tx_buf untangled via ring_wormhole_2wave_tx_index)
            reset_mock_ring();
            CHECK_CUDA(cudaMemsetAsync(d_moe_out, 0xAA, static_cast<size_t>(M) * H * sizeof(float), stream));
            CHECK_CUDA(cudaMemsetAsync(d_tx_buf,  0xBB, static_cast<size_t>(M) * H * sizeof(float), stream));
            ds41::decode_moe_lpt::LptDirectMrSink sink0{};
            ds41::decode_moe_lpt::LptDirectMrSink sink1{};
            sink1.mode = ds41::decode_moe_lpt::LptDirectMrMode::DIRECT_MR_1WAVE;
            sink1.ring_ctrl = d_ctrl; sink1.ring_ds = d_ds;
            sink1.op = ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND;
            sink1.M = M;
            ds41::decode_moe_lpt::LptDirectMrSink sink2{};
            sink2.mode = ds41::decode_moe_lpt::LptDirectMrMode::WORMHOLE_2WAVE;
            sink2.ring_ctrl = d_ctrl; sink2.ring_ds = d_ds; sink2.wave_sync = d_wsync;
            sink2.op = ds41::comm::GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16;
            sink2.M = M; sink2.w0_cols = 4096;

            ds41::decode_moe_lpt::launch_decode_moe_lpt_fused(
                d_x_fp8, d_x_sc, slots[0].d_expert_rows, slots[0].d_pair_rw, slots[0].d_pair_slot,
                slots[0].d_expert_offs, slots[0].d_active_exp, slots[0].d_num_active,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs, d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                d_act_fp8, d_act_sc, d_shared_out, d_pair_out, d_moe_out,
                d_ticket, d_lpt_state, M, H, I_rank, kSMs, stream, -1, nullptr, 0, sink0);
            ds41::decode_moe_lpt::launch_decode_moe_lpt_fused(
                d_x_fp8, d_x_sc, slots[0].d_expert_rows, slots[0].d_pair_rw, slots[0].d_pair_slot,
                slots[0].d_expert_offs, slots[0].d_active_exp, slots[0].d_num_active,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs, d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                d_act_fp8, d_act_sc, d_shared_out, d_pair_out, d_moe_out,
                d_ticket, d_lpt_state, M, H, I_rank, kSMs, stream, -1, nullptr, 0, sink2);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint32_t> h_std(static_cast<size_t>(M) * H), h_tx(static_cast<size_t>(M) * H);
            CHECK_CUDA(cudaMemcpy(h_std.data(), d_moe_out, h_std.size() * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_tx.data(),  d_tx_buf,  h_tx.size()  * 4, cudaMemcpyDeviceToHost));
            size_t wh_diffs = 0;
            for (int tok = 0; tok < M; ++tok) {
                for (int col = 0; col < H; ++col) {
                    const size_t tx_idx = ds41::comm::ring_wormhole_2wave_tx_index(M, tok, col, 4096);
                    if (h_std[static_cast<size_t>(tok) * H + col] != h_tx[tx_idx]) ++wh_diffs;
                }
            }
            if (wh_diffs != 0) {
                std::fprintf(stderr, "WORMHOLE ASYM 0-ULP FAIL at M=%d: %zu diffs!\n", M, wh_diffs);
                return 1;
            }

            // Timing A/B (16 layers per graph x 10 reps, median of 3)
            const int layers_per_graph = 16;
            const int reps = 10;
            auto bench_sink = [&](ds41::decode_moe_lpt::LptDirectMrSink sk) -> double {
                reset_mock_ring();
                cudaGraph_t g; cudaGraphExec_t ex;
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                for (int l = 0; l < layers_per_graph; ++l) {
                    const auto& sl = slots[static_cast<size_t>(l % n_slots)];
                    ds41::decode_moe_lpt::launch_decode_moe_lpt_fused(
                        d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_pair_slot,
                        sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                        d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs, d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                        d_act_fp8, d_act_sc, d_shared_out, d_pair_out, d_moe_out,
                        d_ticket, d_lpt_state, M, H, I_rank, kSMs, stream, -1, nullptr, 0, sk);
                }
                CHECK_CUDA(cudaStreamEndCapture(stream, &g));
                CHECK_CUDA(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
                cudaGraphDestroy(g);
                CHECK_CUDA(cudaGraphLaunch(ex, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                double t[3];
                for (int k = 0; k < 3; ++k) {
                    cudaEvent_t e0, e1;
                    CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
                    CHECK_CUDA(cudaEventRecord(e0, stream));
                    for (int r = 0; r < reps; ++r) CHECK_CUDA(cudaGraphLaunch(ex, stream));
                    CHECK_CUDA(cudaEventRecord(e1, stream));
                    CHECK_CUDA(cudaEventSynchronize(e1));
                    float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
                    cudaEventDestroy(e0); cudaEventDestroy(e1);
                    t[k] = (static_cast<double>(ms) * 1000.0) / (reps * layers_per_graph);
                }
                std::sort(t, t + 3);
                cudaGraphExecDestroy(ex);
                return t[1] * 40.0 / 1000.0;
            };

            const double ms0 = bench_sink(sink0);
            const double ms1 = bench_sink(sink1);
            const double ms2 = bench_sink(sink2);
            std::printf("M=%-8d | %8.2f ms | %8.2f ms | %8.2f ms | %+8.2f ms | %+8.2f ms | PASS\n",
                        M, ms0, ms1, ms2, ms2 - ms0, ms2 - ms1);

            for (auto& sl : slots) sl.free_all();
        }

        // Also A/B Mode 0, 1, 4, 5 under production 2-Wave Wormhole (DMR=2, 2560+2560) at M=16,20,24,32!
        std::printf("\n=== PASS 27B 2-WAVE WORMHOLE (DMR=2, 2560+2560) MODE A/B AT M=16,20,24,32 (40L ms) ===\n");
        std::printf("%-10s | %-8s | %-8s | %-8s | %-8s | Best vs M1 | 0-ULP\n",
                    "M (6/128)", "M0(C-LF)", "M1(C-TK)", "M4(3C-T)", "M5(3C-L)");
        std::printf("-----------+----------+----------+----------+----------+------------+------\n");
        for (int M : {16, 20, 24, 32}) {
            const int n_slots = 16;
            const int E_act = (M == 16) ? 58 : (M == 20 ? 72 : (M == 24 ? 84 : 108));
            std::vector<DeviceRoutingSlot> slots(static_cast<size_t>(n_slots));
            for (int s = 0; s < n_slots; ++s) {
                auto r = build_routing(M, E_act, RoutingPattern::RandomZipf, 4700u + static_cast<uint32_t>(M * 23 + s * 131), (s * E_act) % E, 1.15);
                slots[static_cast<size_t>(s)].upload(r);
            }
            float* d_tx_m = nullptr;
            CHECK_CUDA(cudaMalloc(&d_tx_m, static_cast<size_t>(M) * H * sizeof(float)));
            auto reset_ring_m = [&]() {
                ds41::comm::GpuDirectRingControl h_ctrl{};
                h_ctrl.direct_mr_enabled = 1u;
                for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) {
                    h_ctrl.slots[s].send_done_seq = 1000000000ull;
                }
                ds41::comm::GpuRingDevState h_ds{};
                h_ds.self_rank = 0u;
                h_ds.initial_seq = 0ull;
                h_ds.gpu_seq_counter = 0ull;
                h_ds.direct_mr_enabled = 1u;
                for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) {
                    h_ds.tx_buf[s] = reinterpret_cast<uint8_t*>(d_tx_m);
                }
                CHECK_CUDA(cudaMemcpy(d_ctrl, &h_ctrl, sizeof(h_ctrl), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_ds, &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemset(d_wsync, 0, sizeof(ds41::wormhole::WormholeSharedWaveSync)));
            };
            ds41::decode_moe_lpt::LptDirectMrSink sink0{};
            ds41::decode_moe_lpt::LptDirectMrSink sink2{};
            sink2.mode = ds41::decode_moe_lpt::LptDirectMrMode::WORMHOLE_2WAVE;
            sink2.ring_ctrl = d_ctrl; sink2.ring_ds = d_ds; sink2.wave_sync = d_wsync;
            sink2.op = ds41::comm::GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16;
            sink2.M = M; sink2.w0_cols = 2560;

            // 0-ULP parity check for M4 & M5 under DMR=2!
            ds41::decode_moe_lpt::launch_decode_moe_lpt_fused(
                d_x_fp8, d_x_sc, slots[0].d_expert_rows, slots[0].d_pair_rw, slots[0].d_pair_slot,
                slots[0].d_expert_offs, slots[0].d_active_exp, slots[0].d_num_active,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs, d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                d_act_fp8, d_act_sc, d_shared_out, d_pair_out, d_moe_out,
                d_ticket, d_lpt_state, M, H, I_rank, kSMs, stream, -1, nullptr, 0, sink0);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint32_t> h_std(static_cast<size_t>(M) * H), h_tx(static_cast<size_t>(M) * H);
            CHECK_CUDA(cudaMemcpy(h_std.data(), d_moe_out, h_std.size() * 4, cudaMemcpyDeviceToHost));
            for (int m_chk : {4, 5}) {
                reset_ring_m();
                CHECK_CUDA(cudaMemsetAsync(d_tx_m, 0xCC, static_cast<size_t>(M) * H * sizeof(float), stream));
                ds41::decode_moe_lpt::launch_decode_moe_lpt_fused(
                    d_x_fp8, d_x_sc, slots[0].d_expert_rows, slots[0].d_pair_rw, slots[0].d_pair_slot,
                    slots[0].d_expert_offs, slots[0].d_active_exp, slots[0].d_num_active,
                    d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs, d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                    d_act_fp8, d_act_sc, d_shared_out, d_pair_out, d_moe_out,
                    d_ticket, d_lpt_state, M, H, I_rank, kSMs, stream, -1, nullptr, m_chk, sink2);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                CHECK_CUDA(cudaMemcpy(h_tx.data(), d_tx_m, h_tx.size() * 4, cudaMemcpyDeviceToHost));
                for (int tok = 0; tok < M; ++tok) {
                    for (int col = 0; col < H; ++col) {
                        const size_t tx_idx = ds41::comm::ring_wormhole_2wave_tx_index(M, tok, col, 2560);
                        if (h_std[static_cast<size_t>(tok) * H + col] != h_tx[tx_idx]) {
                            std::fprintf(stderr, "DMR=2 M%d 0-ULP FAIL at M=%d!\n", m_chk, M);
                            return 1;
                        }
                    }
                }
            }

            const int layers_per_graph = (E_act < 64) ? 16 : 8;
            const int reps = (E_act <= 64) ? 10 : 6;
            const int modes[4] = {0, 1, 4, 5};
            const char* mnames[4] = {"M0", "M1", "M4", "M5"};
            double ms40[4];
            int best_i = 0;
            for (int i = 0; i < 4; ++i) {
                reset_ring_m();
                cudaGraph_t g; cudaGraphExec_t ex;
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                for (int l = 0; l < layers_per_graph; ++l) {
                    const auto& sl = slots[static_cast<size_t>(l % n_slots)];
                    ds41::decode_moe_lpt::launch_decode_moe_lpt_fused(
                        d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_pair_slot,
                        sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                        d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs, d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                        d_act_fp8, d_act_sc, d_shared_out, d_pair_out, d_moe_out,
                        d_ticket, d_lpt_state, M, H, I_rank, kSMs, stream, -1, nullptr, modes[i], sink2);
                }
                CHECK_CUDA(cudaStreamEndCapture(stream, &g));
                CHECK_CUDA(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
                cudaGraphDestroy(g);
                CHECK_CUDA(cudaGraphLaunch(ex, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                double t[3];
                for (int k = 0; k < 3; ++k) {
                    cudaEvent_t e0, e1;
                    CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
                    CHECK_CUDA(cudaEventRecord(e0, stream));
                    for (int r = 0; r < reps; ++r) CHECK_CUDA(cudaGraphLaunch(ex, stream));
                    CHECK_CUDA(cudaEventRecord(e1, stream));
                    CHECK_CUDA(cudaEventSynchronize(e1));
                    float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
                    cudaEventDestroy(e0); cudaEventDestroy(e1);
                    t[k] = (static_cast<double>(ms) * 1000.0) / (reps * layers_per_graph);
                }
                std::sort(t, t + 3);
                ms40[i] = t[1] * 40.0 / 1000.0;
                if (ms40[i] < ms40[best_i]) best_i = i;
                cudaGraphExecDestroy(ex);
            }
            std::printf("M=%-8d | %6.2fms | %6.2fms | %6.2fms | %6.2fms | %s %+6.2fms | PASS\n",
                        M, ms40[0], ms40[1], ms40[2], ms40[3], mnames[best_i], ms40[best_i] - ms40[1]);
            cudaFree(d_tx_m);
            for (auto& sl : slots) sl.free_all();
        }
        cudaFree(d_ctrl); cudaFree(d_ds); cudaFree(d_wsync); cudaFree(d_tx_buf);
    }

    (void)kGb10CeilGBs;
    cudaStreamDestroy(stream);
    cudaFree(d_burn);
    cudaFree(d_w1_pool); cudaFree(d_w3_pool); cudaFree(d_w2_pool);
    cudaFree(d_s1_pool); cudaFree(d_s3_pool); cudaFree(d_s2_pool);
    cudaFree(d_o1_pool); cudaFree(d_o3_pool); cudaFree(d_o2_pool);
    cudaFree(d_w1_ptrs); cudaFree(d_w3_ptrs); cudaFree(d_w2_ptrs);
    cudaFree(d_s1_ptrs); cudaFree(d_s3_ptrs); cudaFree(d_s2_ptrs);
    cudaFree(d_o1_ptrs); cudaFree(d_o3_ptrs); cudaFree(d_o2_ptrs);
    cudaFree(d_x_fp8); cudaFree(d_x_sc);
    cudaFree(d_act_fp8); cudaFree(d_act_sc);
    cudaFree(d_ref_act_fp8); cudaFree(d_ref_act_sc);
    cudaFree(d_pair_out); cudaFree(d_shared_out); cudaFree(d_moe_out); cudaFree(d_ref_moe_out);
    cudaFree(d_work_ctr); cudaFree(d_ticket); cudaFree(d_lpt_state);
    cudaFree(d_lpt_ei); cudaFree(d_bucket_offs);

    std::printf("\nALL PASS 16F GPU VERIFICATION & BENCHMARK CHECKS PASSED!\n");
    return 0;
}
