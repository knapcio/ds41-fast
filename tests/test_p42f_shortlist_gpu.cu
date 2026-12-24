// Standalone CUDA graph replay. Four simulated shards share a device.
#include "ds41_dspark_fast_body.cuh"
#include "ds41_dspark_gumbel_1ag.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace sl = ds41::gumbel_1ag;
namespace gt = ds41::gumbel_top8;

static void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::abort();
}

template<class T> static T* allocate(size_t n) {
    T* p = nullptr;
    check(cudaMallocManaged(&p, sizeof(T)*n));
    return p;
}

int main() {
    constexpr int V = ds41::kVocabSize / 4, K = 5;
    auto* logits = allocate<float>(4*K*V);
    auto* weights = allocate<int8_t>(V*256);
    auto* scales = allocate<float>(V);
    auto* emb = allocate<__nv_bfloat16>(4*V*256);
    auto* prev = allocate<int32_t>(1);
    auto* temp = allocate<float>(1);
    auto* seed = allocate<uint64_t>(1);
    auto* pos = allocate<uint64_t>(1);
    auto* scratch = allocate<uint64_t>(sl::kTiles*K*sl::kLocal);
    auto* gathered = allocate<sl::ShortlistCandI8>(4*K*sl::kLocal);
    auto* packets = allocate<gt::RankTop12LseCand>(4*K);
    auto* out = allocate<gt::DsparkTop8Out>(K);
    // Concentrate all winners in one stripe. Use exactly representable sums.
    for (int v = 0; v < V; ++v) {
        scales[v] = 1.f / 256;
        for (int d = 0; d < 256; ++d)
            weights[v*256+d] = (d == 0 ? (v/256)%31 - 15 : 0);
    }
    for (int v = 0; v < 4*V; ++v)
        for (int d = 0; d < 256; ++d) emb[v*256+d] = __float2bfloat16(d == 0 ? float(v%7)-3 : 0.f);
    for (int row = 0; row < 4*K; ++row) {
        std::fill_n(logits+row*V, V, -100.f);
        for (int c = 0; c < 65; ++c)
            logits[row*V + V-1-256*c] = float((row+1)%5);
    }
    *pos = 317;
    *seed = 19;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int r = 0; r < 4; ++r) {
        sl::launch_shortlist(logits+r*K*V, scratch, weights, scales, gathered+r*K*sl::kLocal, V, r*V, K, stream);
    }
    for (int j = 0; j < K; ++j) {
        sl::score_rows<<<32,256,0,stream>>>(gathered, prev, emb, 4*V, K, j, 1.f, 1.f, scratch);
        sl::pack_top16<<<1,256,0,stream>>>(scratch,temp,packets+4*j);
        ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<1,32,0,stream>>>(
            packets+4*j,4,seed,pos,temp,nullptr,nullptr,gt::Top8SwitchConfig{},j,out,prev,1,j);
    }
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    for (int replay = 0; replay < 2; ++replay) {
        *temp = float(replay);
        int p = *prev = 1 + 4*replay;
        check(cudaGraphLaunch(exec,stream));
        check(cudaStreamSynchronize(stream));
        for (int j = 0; j < K; ++j) {
            std::vector<uint64_t> expected;
            for (int r = 0; r < 4; ++r) {
                const int row = r*K+j;
                for (int i = 0; i < sl::kLocal; ++i) {
                    const int v = V-1-256*(64-i);
                    assert(gathered[row*sl::kLocal+i].tok_id == r*V+v);
                    const float score = logits[row*V+v]+(p%7-3)*weights[v*256]*scales[v];
                    expected.push_back(sl::key(score,r*V+v));
                }
            }
            std::sort(expected.rbegin(), expected.rend());
            gt::Top8Cand merged[16];
            double tail;
            assert(gt::gather_top16_lse_from_asym_ranks(packets+4*j,4,merged,tail,1.) == 16);
            for (int i = 0; i < 16; ++i) assert(sl::key(merged[i].logit, merged[i].id) == expected[i]);
            double mass = 0.;
            for (size_t i = 16; i < expected.size(); ++i) mass += std::exp(double(sl::value(expected[i])));
            assert(std::abs(std::log(mass) - tail) < 1e-5);
            p = out[j].primary_id;
            assert(p >= 0 && p < 4*V && (replay || p == merged[0].id));
        }
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));

    // Two ranks with half of the vocabulary each gather the bytes of four ranks. Both shards of a rank have their own
    // logits, weights and scales, and one row has fewer finite logits than the shortlist is long.
    {
        static_assert(sl::kShardVocab == V);
        auto* rows2    = allocate<float>(2*K*2*V);
        auto* weights2 = allocate<int8_t>(2*V*256);
        auto* scales2  = allocate<float>(2*V);
        auto* scratch2 = allocate<uint64_t>(2*sl::kTiles*K*sl::kLocal);
        auto* two      = allocate<sl::ShortlistCandI8>(4*K*sl::kLocal);
        auto hash = [](unsigned x) { x ^= x >> 16; x *= 0x45d9f3bu; x ^= x >> 13; return x * 0x9e3779b1u; };
        for (int v = 0; v < 2*V; ++v) {
            scales2[v] = float(hash(v) % 1000 + 1) / 4096;
            for (int d = 0; d < 256; ++d) weights2[v*256+d] = int8_t(hash(v*256u+d) >> 24);
        }
        for (int q = 0; q < 4; ++q)
            for (int j = 0; j < K; ++j)
                for (int v = 0; v < V; ++v) {
                    float x = float(int(hash((q*K+j)*unsigned(V)+v) % 4001) - 2000) / 64;
                    if (q == 3 && j == 2 && v >= 10) x = -INFINITY;
                    logits[(q*K+j)*V + v] = x;
                    rows2[((q/2*K+j)*2 + q%2)*V + v] = x;
                }
        for (int q = 0; q < 4; ++q)
            sl::launch_shortlist(logits+q*K*V, scratch, weights2+q%2*V*256, scales2+q%2*V, gathered+q*K*sl::kLocal, V, q*V, K, stream);
        for (int r = 0; r < 2; ++r)
            sl::launch_shortlist(rows2+r*K*2*V, scratch2, weights2, scales2,
                                 two + r*sl::rank_bytes(K, 2*V)/sizeof(*two), 2*V, r*2*V, K, stream);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < 4*K*sl::kLocal; ++i) {
            const int q = i/sl::kLocal/K, j = i/sl::kLocal%K, c = i%sl::kLocal, id = two[i].tok_id;
            assert(std::memcmp(two+i, gathered+i, sizeof(*two)) == 0);
            if (q == 3 && j == 2 && c >= 10) { assert(id == -1); continue; }
            assert(id/V == q && two[i].base_logit == logits[(q*K+j)*V + id%V] && two[i].mk_scale == scales2[id%(2*V)]);
            assert(std::memcmp(two[i].mk_w, weights2 + size_t(id%(2*V))*256, 256) == 0);
        }
        for (void* p : std::vector<void*>{rows2, weights2, scales2, scratch2, two}) check(cudaFree(p));
    }

    // P17F 0-stack refactor: 0-ULP GPU-vs-CPU parity across fast asym, hybrid 48->16,
    // general fallback (duplicates, w=2/3, non-asym >16), analytical Top-16, conditional_top2,
    // greedy, empty/single-cand, and tiny-temp overflow guard!
    {
        auto* pkt = allocate<gt::RankTop12LseCand>(4);
        auto* gpu_out = allocate<gt::DsparkTop8Out>(1);
        auto* prev_out = allocate<int32_t>(1);
        auto* t_buf = allocate<float>(1);
        auto* s_buf = allocate<uint64_t>(1);
        auto* p_buf = allocate<uint64_t>(1);

        auto verify_vs_cpu = [&](int world_size, float temperature, gt::Top8SwitchConfig cfg,
                                 uint64_t sd, uint64_t ps, int depth_j) {
            *t_buf = temperature;
            *s_buf = sd;
            *p_buf = ps;
            *prev_out = -999;
            std::memset(gpu_out, 0, sizeof(gt::DsparkTop8Out));
            ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<1, 32, 0, stream>>>(
                pkt, world_size, s_buf, p_buf, t_buf, nullptr, nullptr, cfg, depth_j,
                gpu_out, prev_out, 1, 0);
            check(cudaStreamSynchronize(stream));

            ds41::SampleParams sp{};
            sp.seed = sd;
            sp.temperature = temperature;
            sp.top_p = 1.0f;
            sp.top_k = 0;
            const gt::Top16PickResult ref = gt::pick_top16_lse(
                pkt, world_size, sd, ps + static_cast<uint64_t>(depth_j), sp, cfg,
                ds41::bverify::SpecVerifyMode::Gumbel, -1.0f, depth_j);
            gt::DsparkTop8Out exp{};
            exp.primary_id   = ref.primary_id;
            exp.fork_alt_id  = ref.fork_alt_id;
            exp.conf         = -1.0f;
            exp.p_top1       = static_cast<float>(ref.pi_primary);
            exp.p_top2       = static_cast<float>(ref.pi_alt);
            exp.gap_12       = ref.gap_12;
            exp.switched     = ref.switched;
            exp.n_cands      = ref.n_cands;
            exp.pad          = 0u;
            exp.set_gumbel_posterior(ref.is_gumbel_posterior != 0u);
            exp.set_bayes_top16(ref.used_bayes != 0u);
            exp.set_alt_score_gap_f32(static_cast<float>(ref.alt_score_gap));
            exp.fork2_alt_id = ref.fork2_alt_id;
            exp.p_top3       = static_cast<float>(ref.pi_alt2);
            exp.pad2         = 0u;
            assert(*prev_out == exp.primary_id);
            if (!exp.is_bayes_top16()) {
                assert(std::memcmp(gpu_out, &exp, sizeof(gt::DsparkTop8Out)) == 0);
            } else {
                // Bayes Top-16 uses FP32 expf/logf/fmaf on GPU vs host libm across the hidden MLP
                // and softmax, so probabilities can differ by a few ULP while all discrete decisions,
                // gaps, flags, and GPU Fast=true vs Fast=false specializations remain 0-ULP bit-exact.
                auto f32_to_ordered = [](float x) {
                    uint32_t u = 0u;
                    std::memcpy(&u, &x, sizeof(u));
                    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                };
                auto f32_bits_eq = [](float a, float b) {
                    uint32_t ua = 0u, ub = 0u;
                    std::memcpy(&ua, &a, sizeof(ua));
                    std::memcpy(&ub, &b, sizeof(ub));
                    return ua == ub;
                };
                auto f32_ulp_le = [&](float a, float b, uint32_t max_ulps) {
                    if (!std::isfinite(a) || !std::isfinite(b)) return false;
                    const uint32_t oa = f32_to_ordered(a);
                    const uint32_t ob = f32_to_ordered(b);
                    return (oa >= ob ? (oa - ob) : (ob - oa)) <= max_ulps;
                };
                assert(gpu_out->primary_id == exp.primary_id);
                assert(gpu_out->fork_alt_id == exp.fork_alt_id);
                assert(gpu_out->fork2_alt_id == exp.fork2_alt_id);
                assert(f32_bits_eq(gpu_out->conf, exp.conf));
                assert(f32_bits_eq(gpu_out->gap_12, exp.gap_12));
                assert(gpu_out->switched == exp.switched);
                assert(gpu_out->n_cands == exp.n_cands);
                assert(gpu_out->pad == exp.pad);
                assert(gpu_out->pad2 == exp.pad2);
                assert(gpu_out->is_gumbel_posterior() == exp.is_gumbel_posterior());
                assert(gpu_out->is_bayes_top16() == exp.is_bayes_top16());
                assert(f32_bits_eq(gpu_out->alt_score_gap_f32(), exp.alt_score_gap_f32()));
                assert(f32_ulp_le(gpu_out->p_top1, exp.p_top1, 32u));
                assert(f32_ulp_le(gpu_out->p_top2, exp.p_top2, 32u));
                assert(f32_ulp_le(gpu_out->p_top3, exp.p_top3, 32u));

                const gt::DsparkTop8Out fast_true_out = *gpu_out;
                *prev_out = -999;
                std::memset(gpu_out, 0, sizeof(gt::DsparkTop8Out));
                ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<false, false><<<1, 32, 0, stream>>>(
                    pkt, world_size, s_buf, p_buf, t_buf, nullptr, nullptr, cfg, depth_j,
                    gpu_out, prev_out, 1, 0);
                check(cudaStreamSynchronize(stream));
                assert(*prev_out == exp.primary_id);
                assert(std::memcmp(gpu_out, &fast_true_out, sizeof(gt::DsparkTop8Out)) == 0);
            }
        };

        auto reset_pkts = [&]() {
            const float ninf = -static_cast<float>(INFINITY);
            for (int r = 0; r < 4; ++r) {
                for (int k = 0; k < gt::kAsymMaxRankCands; ++k) {
                    pkt[r].v[k] = ninf;
                    pkt[r].id[k] = -1;
                }
                pkt[r].res_lse = -12.5f - float(r);
                pkt[r].res_max = -13.0f - float(r);
                pkt[r].res_sum = 1.0f;
                pkt[r].inv_t_used = 1.0f / 0.7f;
            }
        };

        // Case 1: Non-asym full 48-cand pool across 4 ranks (both Bayes + Analytical + CondTop2 + Hybrid + Greedy)
        reset_pkts();
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 12; ++k) {
                pkt[r].v[k] = 10.0f - 0.15f * float(k) - 0.04f * float(r);
                pkt[r].id[k] = r * 1000 + k * 7 + 3;
            }
        }
        for (int mode = 0; mode < 5; ++mode) {
            gt::Top8SwitchConfig cfg{};
            cfg.enabled = (mode != 4);
            cfg.bayes_top16 = (mode == 0 || mode == 3);
            cfg.conditional_top2 = (mode == 2);
            cfg.hybrid_toprace = (mode == 3);
            verify_vs_cpu(4, (mode == 4) ? 0.0f : 0.7f, cfg, 12345ULL + mode, 900ULL, mode % 4);
        }

        // Case 2: Duplicate IDs across ranks + world_size=2 and world_size=3 (exercises 0-stack general gather)
        reset_pkts();
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < 8; ++k) {
                pkt[r].v[k] = 5.0f - 0.2f * float(k) + 0.05f * float(r);
                pkt[r].id[k] = (k < 3) ? (100 + k) : (r * 100 + k);
            }
        }
        for (int w_sz : {2, 3}) {
            gt::Top8SwitchConfig cfg{};
            cfg.enabled = true;
            cfg.bayes_top16 = true;
            cfg.hybrid_toprace = true;
            verify_vs_cpu(w_sz, 0.8f, cfg, 777ULL, 42ULL, 1);
            cfg.bayes_top16 = false;
            cfg.hybrid_toprace = false;
            verify_vs_cpu(w_sz, 0.8f, cfg, 778ULL, 43ULL, 2);
        }

        // Case 3: Empty (n_valid == 0) and single candidate (n_valid == 1)
        reset_pkts();
        verify_vs_cpu(4, 0.7f, gt::Top8SwitchConfig{}, 19ULL, 5ULL, 0);
        pkt[0].v[0] = 3.25f;
        pkt[0].id[0] = 42;
        verify_vs_cpu(4, 0.7f, gt::Top8SwitchConfig{}, 19ULL, 5ULL, 0);

        // Case 4: Tiny-temp overflow guard (both negative & positive overflow stay finite AND match CPU 0-ULP!)
        for (float base : {-1e4f, 1e4f}) {
            reset_pkts();
            for (int k = 0; k < 12; ++k) {
                pkt[0].v[k] = base - float(k);
                pkt[0].id[k] = k + 1;
            }
            for (int r = 0; r < 4; ++r) pkt[r].res_lse = -static_cast<float>(INFINITY);
            verify_vs_cpu(4, 1e-38f, gt::Top8SwitchConfig{}, 19ULL, 317ULL, 0);
            assert(gpu_out[0].primary_id >= 0 && std::isfinite(gpu_out[0].p_top1) &&
                   std::isfinite(gpu_out[0].p_top2) && std::isfinite(gpu_out[0].gap_12));
        }

        // Case 5: Subnormal temperature (1e-39f) with all-zero logits + analytical hybrid (NaN race score parity)
        {
            reset_pkts();
            for (int r = 0; r < 4; ++r) {
                for (int k = 0; k < 12; ++k) {
                    pkt[r].v[k] = 0.0f;
                    pkt[r].id[k] = r * 12 + k;
                }
                pkt[r].res_lse = -static_cast<float>(INFINITY);
            }
            gt::Top8SwitchConfig cfg{};
            cfg.enabled = true;
            cfg.bayes_top16 = false;
            cfg.hybrid_toprace = true;
            verify_vs_cpu(4, 1e-39f, cfg, 0ULL, 0ULL, 0);
            // Also verify explicit Fast=false specialization matches CPU 0-ULP!
            *t_buf = 1e-39f;
            *s_buf = 0ULL;
            *p_buf = 0ULL;
            gt::DsparkTop8Out fast_true_out = *gpu_out;
            *prev_out = -999;
            std::memset(gpu_out, 0, sizeof(gt::DsparkTop8Out));
            ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<false, false><<<1, 32, 0, stream>>>(
                pkt, 4, s_buf, p_buf, t_buf, nullptr, nullptr, cfg, 0, gpu_out, prev_out, 1, 0);
            check(cudaStreamSynchronize(stream));
            assert(*prev_out == fast_true_out.primary_id);
            assert(std::memcmp(gpu_out, &fast_true_out, sizeof(gt::DsparkTop8Out)) == 0);
        }

        for (void* p : std::vector<void*>{pkt, gpu_out, prev_out, t_buf, s_buf, p_buf}) check(cudaFree(p));
    }

    check(cudaStreamDestroy(stream));
    for (void* p : std::vector<void*>{logits,weights,scales,emb,prev,temp,seed,pos,scratch,gathered,packets,out})
        check(cudaFree(p));
    std::puts("PASS P42F four-shard shortlist and P17F graph replay");
}
