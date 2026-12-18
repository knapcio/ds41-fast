// ============================================================================
// tests/test_tp6_dspark_reduce_gpu.cu — TP6 DSpark asymmetric Top-16 reducers
//                                       on GB10 (sm_121a)
//
// TP6 drafts gather {10, 2, 1, 1, 1, 1} candidates (16 total) plus a residual
// LSE from each of 6 ranks. This test checks, for W in {1, 4, 6}, that
//   * the warp-parallel P17F reducer (TP6 16-lane fast path),
//   * the warp-parallel P16G reducer (generic path), and
//   * a serial lane-0 `pick_top16_lse` reference
// produce bit-identical DsparkTop8Out records and next-token ids, for greedy
// and stochastic temperatures, Bayes Top-16 on and off, and for gathers that
// break the quota (out-of-quota candidates, duplicate ids, -inf slots) and so
// must take the slow path.
//
// Build:
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude \
//        tests/test_tp6_dspark_reduce_gpu.cu -o build/test_tp6_dspark_reduce_gpu
// ============================================================================
#include "ds41_dspark_int8_head.cuh"
#include "ds41_dspark_fast_body.cuh"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_spec.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace ds41;
using namespace ds41::gumbel_top8;

static int g_failures = 0;

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t _e = (call);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s (%s)\n",                       \
                         __FILE__, __LINE__, #call, cudaGetErrorString(_e));           \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define CHECK(cond, msg, ...)                                                          \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__,        \
                         ##__VA_ARGS__);                                               \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

// Serial lane-0 reference: copies up to kMaxTopRanks rank records and calls pick_top16_lse.
__global__ void serial_reduce_ref_kernel(
    const RankTop12LseCand* __restrict__ gathered_wxbc, int world_size,
    const uint64_t* __restrict__ seeds, const uint64_t* __restrict__ seq_pos_base,
    const float* __restrict__ temps, const float* __restrict__ top_ps,
    const float* __restrict__ conf_step, Top8SwitchConfig cfg, int j,
    DsparkTop8Out* __restrict__ out_all, int32_t* __restrict__ out_prev, int bc) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc || threadIdx.x != 0) return;
    const int w = (world_size > kMaxTopRanks) ? kMaxTopRanks : ((world_size > 0) ? world_size : 1);
    RankTop12LseCand ranks[kMaxTopRanks];
    for (int r = 0; r < w; ++r) ranks[r] = gathered_wxbc[static_cast<size_t>(r) * bc + bi];
    SampleParams sp{};
    sp.seed        = seeds[bi];
    sp.temperature = temps[bi];
    sp.top_p       = top_ps[bi];
    sp.top_k       = 0;
    const uint64_t seq_pos = seq_pos_base[bi] + static_cast<uint64_t>(j);
    const float conf_j = conf_step[bi];
    const Top16PickResult pick = pick_top16_lse(
        ranks, w, sp.seed, seq_pos, sp, cfg, bverify::SpecVerifyMode::Gumbel, conf_j, j);
    DsparkTop8Out o{};
    o.primary_id   = pick.primary_id;
    o.fork_alt_id  = pick.fork_alt_id;
    o.conf         = conf_j;
    o.p_top1       = static_cast<float>(pick.pi_primary);
    o.p_top2       = static_cast<float>(pick.pi_alt);
    o.gap_12       = pick.gap_12;
    o.switched     = pick.switched;
    o.n_cands      = pick.n_cands;
    o.pad          = 0u;
    o.set_gumbel_posterior(pick.is_gumbel_posterior != 0u);
    o.set_bayes_top16(pick.used_bayes != 0u);
    o.set_alt_score_gap_f32(static_cast<float>(pick.alt_score_gap));
    o.fork2_alt_id = pick.fork2_alt_id;
    o.p_top3       = static_cast<float>(pick.pi_alt2);
    o.pad2         = 0u;
    out_all[j * bc + bi] = o;
    if (out_prev) out_prev[bi] = pick.primary_id;
}

namespace {

constexpr int kVocab = 129280;
constexpr int kMaxB  = 16;
constexpr int kSteps = 5;

enum class Shape { Quota, OverQuota, DupIds, Sparse };

const char* shape_name(Shape s) {
    switch (s) {
        case Shape::Quota:     return "quota";
        case Shape::OverQuota: return "over-quota";
        case Shape::DupIds:    return "dup-ids";
        case Shape::Sparse:    return "sparse";
    }
    return "?";
}

// Per-rank records from a full random logit row, split with the production vocab layout.
void build_gather(int W, int B, Shape shape, float temp_for_lse, std::mt19937& rng,
                  std::vector<RankTop12LseCand>& out) {
    out.assign(static_cast<size_t>(W) * B, RankTop12LseCand{});
    std::normal_distribution<float> nd(0.0f, 2.5f);
    std::vector<float> row(kVocab);
    for (int b = 0; b < B; ++b) {
        for (float& v : row) v = nd(rng);
        // A few peaked tokens so the top candidates are well separated at times.
        const int peaks = static_cast<int>(rng() % 4u);
        for (int p = 0; p < peaks; ++p) row[rng() % kVocab] += 8.0f + static_cast<float>(p);
        for (int r = 0; r < W; ++r) {
            const int v_local = (W == 1) ? kVocab : vocab_rows_for_rank(kVocab, r, W);
            const int v_off   = (W == 1) ? 0 : vocab_offset_for_rank(kVocab, r, W);
            RankTop12LseCand rc = extract_local_asym_lse(
                row.data() + v_off, v_local, v_off, r, W, temp_for_lse);
            if (shape == Shape::OverQuota && r == W - 1 && W > 1) {
                // A valid candidate beyond rank W-1's quota of 1 forces the slow path.
                rc.v[1]  = rc.v[0] - 0.25f;
                rc.id[1] = (rc.id[0] + 1 < v_off + v_local) ? rc.id[0] + 1 : rc.id[0] - 1;
            } else if (shape == Shape::DupIds && r == 1 && W > 1) {
                // Rank 1 repeats rank 0's best id: the duplicate must be merged, not double counted.
                const RankTop12LseCand& r0 = out[static_cast<size_t>(0) * B + b];
                rc.id[1] = r0.id[0];
                rc.v[1]  = r0.v[0] - 0.5f;
            } else if (shape == Shape::Sparse && r >= 2) {
                rc.v[0]  = -INFINITY;
                rc.id[0] = -1;
            }
            out[static_cast<size_t>(r) * B + b] = rc;
        }
    }
}

struct DeviceBufs {
    RankTop12LseCand* gather = nullptr;
    uint64_t *seeds = nullptr, *spos = nullptr;
    float *temps = nullptr, *top_ps = nullptr, *conf = nullptr;
    DsparkTop8Out *o_p17f = nullptr, *o_p16g = nullptr, *o_ref = nullptr;
    int32_t *n_p17f = nullptr, *n_p16g = nullptr, *n_ref = nullptr;
};

void run_case(DeviceBufs& d, int W, int B, Shape shape, float temp, bool bayes, std::mt19937& rng) {
    std::vector<RankTop12LseCand> g;
    build_gather(W, B, shape, temp, rng, g);
    CUDA_CHECK(cudaMemcpy(d.gather, g.data(), g.size() * sizeof(g[0]), cudaMemcpyHostToDevice));
    std::vector<float> temps(kMaxB, temp), top_ps(kMaxB, 1.0f), conf(kMaxB);
    std::vector<uint64_t> seeds(kMaxB), spos(kMaxB);
    for (int b = 0; b < kMaxB; ++b) {
        seeds[b] = 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(b + 1) ^ rng();
        spos[b]  = 1000ULL + rng() % 5000u;
        conf[b]  = (b % 3 == 0) ? -1.0f : 0.1f * static_cast<float>(b % 10);
    }
    CUDA_CHECK(cudaMemcpy(d.temps, temps.data(), kMaxB * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d.top_ps, top_ps.data(), kMaxB * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d.conf, conf.data(), kMaxB * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d.seeds, seeds.data(), kMaxB * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d.spos, spos.data(), kMaxB * sizeof(uint64_t), cudaMemcpyHostToDevice));

    Top8SwitchConfig cfg{};
    cfg.enabled = true;
    cfg.bayes_top16 = bayes;
    const size_t out_bytes = static_cast<size_t>(kSteps) * kMaxB * sizeof(DsparkTop8Out);
    CUDA_CHECK(cudaMemset(d.o_p17f, 0xA5, out_bytes));
    CUDA_CHECK(cudaMemset(d.o_p16g, 0xA5, out_bytes));
    CUDA_CHECK(cudaMemset(d.o_ref, 0xA5, out_bytes));
    for (int j = 0; j < kSteps; ++j) {
        ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<B, 32>>>(
            d.gather, W, d.seeds, d.spos, d.temps, d.top_ps, d.conf, cfg, j, d.o_p17f, d.n_p17f, B, j * B);
        ds41::runtime::dspark_int8::dspark_reduce_asym_top16_lse_pack_kernel<><<<B, 32>>>(
            d.gather, W, d.seeds, d.spos, d.temps, d.top_ps, d.conf, cfg, j, d.o_p16g, d.n_p16g, B, j * B);
        serial_reduce_ref_kernel<<<B, 32>>>(
            d.gather, W, d.seeds, d.spos, d.temps, d.top_ps, d.conf, cfg, j, d.o_ref, d.n_ref, B);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<DsparkTop8Out> a(static_cast<size_t>(kSteps) * B), b(a.size()), r(a.size());
    CUDA_CHECK(cudaMemcpy(a.data(), d.o_p17f, a.size() * sizeof(a[0]), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), d.o_p16g, b.size() * sizeof(b[0]), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r.data(), d.o_ref, r.size() * sizeof(r[0]), cudaMemcpyDeviceToHost));
    std::vector<int32_t> na(B), nb(B), nr(B);
    CUDA_CHECK(cudaMemcpy(na.data(), d.n_p17f, B * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(nb.data(), d.n_p16g, B * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(nr.data(), d.n_ref, B * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int diff_p17f = 0, diff_p16g = 0, diff_next = 0, n_cands_16 = 0, bad_ids = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        diff_p17f += std::memcmp(&a[i], &r[i], sizeof(r[i])) != 0;
        diff_p16g += std::memcmp(&b[i], &r[i], sizeof(r[i])) != 0;
        n_cands_16 += (r[i].n_cands == 16u);
        bad_ids += (r[i].primary_id < 0 || r[i].primary_id >= kVocab);
    }
    for (int i = 0; i < B; ++i) diff_next += (na[i] != nr[i]) + (nb[i] != nr[i]);
    CHECK(diff_p17f == 0 && diff_p16g == 0 && diff_next == 0 && bad_ids == 0,
          "W=%d B=%d %s T=%.1f bayes=%d: p17f!=ref %d, p16g!=ref %d, next diffs %d, bad ids %d",
          W, B, shape_name(shape), temp, bayes ? 1 : 0, diff_p17f, diff_p16g, diff_next, bad_ids);
    // In the quota shape every TP4/TP6 rank contributes its full quota: 16 candidates.
    if (shape == Shape::Quota && W > 1) {
        CHECK(n_cands_16 == static_cast<int>(r.size()),
              "W=%d B=%d T=%.1f: only %d/%zu records saw 16 candidates", W, B, temp, n_cands_16, r.size());
    }
}

// GPU per-rank extraction (strided pack, K_LOCAL = 10/2/1 at TP6) vs the CPU extractor.
void check_gpu_extract(int W, std::mt19937& rng) {
    constexpr int B = 8;
    std::normal_distribution<float> nd(0.0f, 2.5f);
    std::vector<float> rows(static_cast<size_t>(B) * kVocab);
    for (float& v : rows) v = nd(rng);
    float *d_logits = nullptr, *d_temps = nullptr;
    RankTop12LseCand* d_out = nullptr;
    const int v_max = vocab_rows_for_rank(kVocab, 0, W);
    CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(B) * v_max * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_temps, B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(W) * B * sizeof(RankTop12LseCand)));
    int id_diffs = 0, n_full_quota = 0;
    float max_lse = 0.0f;
    for (float temp : {0.0f, 0.6f, 1.0f}) {
        std::vector<float> temps(B, temp);
        CUDA_CHECK(cudaMemcpy(d_temps, temps.data(), B * sizeof(float), cudaMemcpyHostToDevice));
        for (int r = 0; r < W; ++r) {
            const int v_local = vocab_rows_for_rank(kVocab, r, W);
            const int v_off = vocab_offset_for_rank(kVocab, r, W);
            std::vector<float> local(static_cast<size_t>(B) * v_local);
            for (int b = 0; b < B; ++b)
                std::memcpy(local.data() + static_cast<size_t>(b) * v_local,
                            rows.data() + static_cast<size_t>(b) * kVocab + v_off, v_local * sizeof(float));
            CUDA_CHECK(cudaMemcpy(d_logits, local.data(), local.size() * sizeof(float), cudaMemcpyHostToDevice));
            ds41::runtime::dspark_int8::launch_dspark_local_asym_lse_strided_pack(
                d_logits, d_temps, d_out, B, /*K=*/1, /*j=*/0, v_local, v_off, r * B,
                asym_rank_k_local(r, W), nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<RankTop12LseCand> g(static_cast<size_t>(W) * B);
        CUDA_CHECK(cudaMemcpy(g.data(), d_out, g.size() * sizeof(g[0]), cudaMemcpyDeviceToHost));
        for (int r = 0; r < W; ++r) {
            const int v_local = vocab_rows_for_rank(kVocab, r, W);
            const int v_off = vocab_offset_for_rank(kVocab, r, W);
            for (int b = 0; b < B; ++b) {
                const RankTop12LseCand c = extract_local_asym_lse(
                    rows.data() + static_cast<size_t>(b) * kVocab + v_off, v_local, v_off, r, W, temp);
                const RankTop12LseCand& gg = g[static_cast<size_t>(r) * B + b];
                int valid = 0;
                for (int k = 0; k < kAsymMaxRankCands; ++k) {
                    id_diffs += (gg.id[k] != c.id[k]) || std::memcmp(&gg.v[k], &c.v[k], sizeof(float)) != 0;
                    valid += gg.id[k] >= 0;
                }
                n_full_quota += (valid == asym_rank_k_local(r, W));
                max_lse = std::max(max_lse, std::fabs(gg.res_lse - c.res_lse));
            }
        }
    }
    const int expected = 3 * W * B;
    CHECK(id_diffs == 0 && n_full_quota == expected && max_lse < 1e-4f,
          "W=%d GPU extract: %d candidate diffs, %d/%d records at full quota, max |dLSE| %.2e",
          W, id_diffs, n_full_quota, expected, max_lse);
    std::printf("  W=%d GPU extract (quota %d,%d,1...): candidates bit-identical to CPU, max |dLSE| %.2e\n",
                W, asym_rank_k_local(0, W), asym_rank_k_local(1, W), max_lse);
    cudaFree(d_logits); cudaFree(d_temps); cudaFree(d_out);
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== TP6 DSpark asymmetric Top-16 reducer exactness on %s (sm_%d%d) ===\n",
                prop.name, prop.major, prop.minor);
    static_assert(kMaxTopRanks == 6, "TP6 needs 6 gathered ranks");
    {
        int sum4 = 0, sum6 = 0;
        for (int r = 0; r < 4; ++r) sum4 += asym_rank_k_local(r, 4);
        for (int r = 0; r < 6; ++r) sum6 += asym_rank_k_local(r, 6);
        CHECK(sum4 == kTop16MaxCands && sum6 == kTop16MaxCands, "quota sums %d/%d != 16", sum4, sum6);
    }

    DeviceBufs d;
    CUDA_CHECK(cudaMalloc(&d.gather, static_cast<size_t>(kMaxTopRanks) * kMaxB * sizeof(RankTop12LseCand)));
    CUDA_CHECK(cudaMalloc(&d.seeds, kMaxB * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d.spos, kMaxB * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d.temps, kMaxB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d.top_ps, kMaxB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d.conf, kMaxB * sizeof(float)));
    for (DsparkTop8Out** p : {&d.o_p17f, &d.o_p16g, &d.o_ref})
        CUDA_CHECK(cudaMalloc(p, static_cast<size_t>(kSteps) * kMaxB * sizeof(DsparkTop8Out)));
    for (int32_t** p : {&d.n_p17f, &d.n_p16g, &d.n_ref})
        CUDA_CHECK(cudaMalloc(p, kMaxB * sizeof(int32_t)));

    std::mt19937 rng(0x7096u);
    check_gpu_extract(6, rng);
    check_gpu_extract(4, rng);
    int cases = 0;
    for (int W : {6, 4, 1}) {
        for (Shape shape : {Shape::Quota, Shape::OverQuota, Shape::DupIds, Shape::Sparse}) {
            if (W == 1 && shape != Shape::Quota) continue;
            for (float temp : {0.0f, 0.6f, 1.0f}) {
                for (bool bayes : {true, false}) {
                    for (int B : {1, 3, 8, 16}) {
                        for (int rep = 0; rep < 3; ++rep) {
                            run_case(d, W, B, shape, temp, bayes, rng);
                            ++cases;
                        }
                    }
                }
            }
        }
        std::printf("  W=%d: %s\n", W, g_failures == 0 ? "bit-identical (p17f == p16g == serial ref)" : "FAILURES");
    }

    if (g_failures == 0) {
        std::printf("=== ALL %d TP6 DSPARK REDUCER CASES PASSED ===\n", cases);
        return 0;
    }
    std::printf("=== %d FAILURES ===\n", g_failures);
    return 1;
}
