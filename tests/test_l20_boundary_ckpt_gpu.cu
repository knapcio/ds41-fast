// tests/test_l20_boundary_ckpt_gpu.cu — 4-rank GPU 0-ULP parity & speedup verification for
// L20 Encoder/Decoder Boundary Checkpoint (`ds41_l20_boundary_ckpt.hpp`).
//
// Captures the exact L20 frontier on a full 16,384-token chunk (slot 0), then compares:
//   - COLD prefill of `P_ckpt + N` (`[0, 16384) + [16384, 16384 + N)`)
//   - L20-BOUNDARY RESUME on slot 1 (shares compressed KV `[0, 16384)`, calls
//     `resume_from_l20_boundary(1, snap, 16384 + N)` + Chunk 2 `[16384, 16384 + N)`)
// across `N in {1, 64, 200, 512, 1024, 1025, 1645, 2540, 2541, 3000}` (or CLI args),
// verifying 0 diffs on all 40 SWA rings, all 4 compressed KV/index sources, and sampled token/score.

#define MINV_RIG_ONLY
#include "test_prefill_m_invariance_gpu.cu"
#undef MINV_RIG_ONLY

#include <chrono>

namespace {

EndState read_end_state(Rig& rig, int slot, int P, const std::array<double, 4>& score, const std::array<int32_t, 4>& tok) {
    EndState es;
    es.score = score;
    es.tok   = tok;
    const size_t ring_elems = size_t(ds41::kNumLayers) * ds41::kSwaWindow * ds41::kHeadDim;
    for (int r = 0; r < 4; ++r) {
        CHECK_TRUE(!rig.rts[r].slot_state_faulted(slot), "healthy prefill marked as a numerical fault");
        auto& kv = rig.rts[r].kv_pool();
        es.ring[r].resize(ring_elems);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(es.ring[r].data(),
                              kv.d_win_ring() + static_cast<size_t>(slot) * ring_elems,
                              ring_elems * 2, cudaMemcpyDeviceToHost));
        std::vector<int32_t> pt(static_cast<size_t>(ds41::kNumKvSources) * kv.max_pages_per_slot());
        CHECK_CUDA(cudaMemcpy(pt.data(),
                              kv.d_page_tables() + static_cast<size_t>(slot) * pt.size(),
                              pt.size() * 4, cudaMemcpyDeviceToHost));
        for (int src = 0; src < ds41::kNumKvSources; ++src) {
            constexpr size_t page = 64u * 288u;
            const int comp_len = kv.slot_comp_len(slot, src);
            CHECK_TRUE(comp_len == P / ds41::kKvCompressRatios[src], "comp_len");
            const int pages = (comp_len + 63) / 64;
            auto& c = es.comp[r][src];
            c.assign(static_cast<size_t>(pages) * page, 0);
            for (int p = 0; p < pages; ++p) {
                const size_t at_page = static_cast<size_t>(pt[static_cast<size_t>(src) * kv.max_pages_per_slot() + p]);
                CHECK_CUDA(cudaMemcpy(
                    c.data() + static_cast<size_t>(p) * page,
                    kv.d_comp_kv_fp4_pool() + at_page * page,
                    std::min<size_t>(64, static_cast<size_t>(comp_len - p * 64)) * 288u,
                    cudaMemcpyDeviceToHost));
            }
        }
    }
    return es;
}

void run_chunk(Rig& rig, int slot, int start, int M, int total_P, bool do_head,
               std::array<double, 4>* out_score, std::array<int32_t, 4>* out_tok) {
    std::vector<int32_t> sids(static_cast<size_t>(M), slot);
    std::vector<int32_t> toks(static_cast<size_t>(M), 0);
    std::vector<int32_t> pos(static_cast<size_t>(M), 0);
    for (int i = 0; i < M; ++i) {
        pos[static_cast<size_t>(i)]  = start + i;
        toks[static_cast<size_t>(i)] = token_at(start + i);
    }
    std::vector<ds41::SampleParams> sp(static_cast<size_t>(M));
    for (int i = 0; i < M; ++i) {
        sp[static_cast<size_t>(i)].temperature = 0.0f;
        sp[static_cast<size_t>(i)].seed        = 1u;
    }
    rig.chunk_start = start;
    rig.chunk_rows  = M;
    std::array<ds41::runtime::ForwardOutput, 4> outs{};
    std::array<std::string, 4> errs{};
    std::array<bool, 4> oks{};
    std::array<std::thread, 4> th{};
    for (int r = 0; r < 4; ++r) {
        outs[r].skip_lm_head         = !do_head;
        outs[r].lm_head_last_row_only = do_head;
        th[r] = std::thread([&, r]() {
            oks[r] = rig.rts[r].forward_tokens(
                sids.data(), toks.data(), pos.data(), M,
                do_head ? sp.data() : nullptr, &outs[r],
                nullptr, nullptr, &errs[r], uint32_t(total_P));
        });
    }
    for (auto& t : th) t.join();
    for (int r = 0; r < 4; ++r) CHECK_TRUE(oks[r], errs[r].c_str());
    if (do_head && out_score && out_tok) {
        for (int r = 0; r < 4; ++r) {
            (*out_score)[r] = outs[r].sampled[size_t(M - 1)].best_score;
            (*out_tok)[r]   = outs[r].sampled[size_t(M - 1)].token_id;
        }
    }
}

bool compare_states(const EndState& cold, const EndState& res, int N, double cold_ms, double res_ms) {
    std::string layers;
    for (int L = 0; L < ds41::kNumLayers; ++L) {
        int n = 0;
        const size_t off = size_t(L) * ds41::kSwaWindow * ds41::kHeadDim;
        for (int r = 0; r < 4; ++r)
            for (size_t i = 0; i < size_t(ds41::kSwaWindow) * ds41::kHeadDim; ++i)
                n += (cold.ring[r][off + i] != res.ring[r][off + i]);
        if (n) layers += " L" + std::to_string(L) + ":" + std::to_string(n);
    }
    for (int src = 0; src < ds41::kNumKvSources; ++src) {
        int n = 0;
        for (int r = 0; r < 4; ++r) {
            const auto &a = cold.comp[r][src], &b = res.comp[r][src];
            CHECK_TRUE(a.size() == b.size(), "comp size");
            for (size_t e = 0; e * 288u < a.size(); ++e) {
                bool bytes = true;
                if (!same_entry(&a[e * 288u], &b[e * 288u], &bytes)) ++n;
            }
        }
        if (n) layers += " comp" + std::to_string(src) + ":" + std::to_string(n);
    }
    const bool head = (cold.tok == res.tok && cold.score == res.score);
    const bool same = layers.empty() && head;
    std::printf("N=%-4d %s token %d/%d score %.17g/%.17g cold=%.1fms l20_resume=%.1fms (save=%.1fms) diffs%s\n",
                N, same ? "SAME" : "DIFF",
                cold.tok[0], res.tok[0], cold.score[0], res.score[0],
                cold_ms, res_ms, cold_ms - res_ms,
                layers.empty() ? " none" : layers.c_str());
    std::fflush(stdout);
    return same;
}

} // namespace

int main(int argc, char** argv) {
    setenv("DS41_BATCH_INVARIANT_EXACT", "1", 0);
    setenv("DS41_SKIP_BOOT_SHA256", "1", 0);
    setenv("DS41_L20_BOUNDARY_CKPT", "1", 0);
    if (const char* f = std::getenv("MINV_TOKENS")) {
        std::ifstream in(f, std::ios::binary | std::ios::ate);
        CHECK_TRUE(in.good(), "MINV_TOKENS");
        g_tokens.resize(size_t(in.tellg()) / 4);
        in.seekg(0);
        in.read(reinterpret_cast<char*>(g_tokens.data()), std::streamsize(g_tokens.size() * 4));
    }

    std::vector<int> ns;
    if (argc > 1) {
        for (int a = 1; a < argc; ++a) ns.push_back(std::atoi(argv[a]));
    } else {
        ns = {1, 64, 200, 512, 1024, 1025, 1645, 2540, 2541, 3000};
    }

    constexpr int kPckpt = 16384;
    uint64_t prefix_hash = 14695981039346656037ULL;
    for (int i = 0; i < kPckpt; ++i) {
        prefix_hash ^= static_cast<uint64_t>(static_cast<uint32_t>(token_at(i)));
        prefix_hash *= 1099511628211ULL;
    }
    if (prefix_hash == 0ULL) prefix_hash = 1ULL;

    Rig rig(65536);

    // Capture L20 frontier on donor slot 0 for P_ckpt = 16384
    for (auto& rt : rig.rts) CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset donor slot 0");
    rig.comm.reset_counters();
    std::array<ds41::runtime::L20FrontierCheckpoint, 4> snaps{};
    for (int r = 0; r < 4; ++r) {
        rig.rts[r].arm_l20_boundary_capture(&snaps[r], prefix_hash, /*prompt_has_vision=*/false, /*target_slot=*/0);
    }
    std::array<double, 4> d_sc{};
    std::array<int32_t, 4> d_tk{};
    run_chunk(rig, 0, 0, kPckpt, kPckpt, true, &d_sc, &d_tk);

    size_t total_snap_bytes = 0u;
    for (int r = 0; r < 4; ++r) {
        CHECK_TRUE(snaps[r].valid(), "captured L20 snapshot valid");
        total_snap_bytes += snaps[r].byte_size();
        std::printf("Captured L20 frontier rank=%d: rows=%d (a=%d b=%d) bytes=%.2f MiB glp_l20=%d\n",
                    r, snaps[r].slice.total_rows(), snaps[r].slice.a_cnt, snaps[r].slice.b_cnt,
                    double(snaps[r].byte_size()) / (1024.0 * 1024.0), int(snaps[r].prov.glp_l20_folded));
    }
    std::printf("Total 4-rank L20 snapshot bytes: %.2f MiB (mean %.2f MiB/rank)\n",
                double(total_snap_bytes) / (1024.0 * 1024.0),
                double(total_snap_bytes) / (4.0 * 1024.0 * 1024.0));

    int bad = 0;
    for (int N : ns) {
        const int P = kPckpt + N;

        // 1. L20-boundary resume on slot 1 (sharing slot 0's compressed KV [0, 16384))
        for (auto& rt : rig.rts) {
            CHECK_TRUE(rt.kv_pool().reset_slot(1), "reset slot 1");
            CHECK_TRUE(rt.kv_pool().share_prefix_pages(1, 0, kPckpt), "share prefix pages");
        }
        rig.comm.reset_counters();
        const auto t_r0 = std::chrono::steady_clock::now();
        {
            std::array<std::string, 4> errs{};
            std::array<bool, 4> oks{};
            std::array<std::thread, 4> th{};
            for (int r = 0; r < 4; ++r) {
                th[r] = std::thread([&, r]() {
                    oks[r] = rig.rts[r].resume_from_l20_boundary(
                        1, snaps[r], P, prefix_hash, /*prompt_has_vision=*/false, &errs[r]);
                });
            }
            for (auto& t : th) t.join();
            for (int r = 0; r < 4; ++r) CHECK_TRUE(oks[r], errs[r].c_str());
        }
        std::array<double, 4> r_sc{};
        std::array<int32_t, 4> r_tk{};
        run_chunk(rig, 1, kPckpt, N, P, true, &r_sc, &r_tk);
        const double res_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_r0).count();
        const EndState res_state = read_end_state(rig, 1, P, r_sc, r_tk);

        // 2. Cold prefill on slot 1 (completely from scratch, preserving donor slot 0!)
        for (auto& rt : rig.rts) CHECK_TRUE(rt.kv_pool().reset_slot(1), "reset slot 1 for cold");
        rig.comm.reset_counters();
        const auto t_c0 = std::chrono::steady_clock::now();
        run_chunk(rig, 1, 0, kPckpt, P, false, nullptr, nullptr);
        run_chunk(rig, 1, kPckpt, N, P, true, &d_sc, &d_tk);
        const double cold_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_c0).count();
        const EndState cold_state = read_end_state(rig, 1, P, d_sc, d_tk);

        if (!compare_states(cold_state, res_state, N, cold_ms, res_ms)) ++bad;
    }

    std::printf("%s\n", bad ? "FAILED: L20 boundary resume diverged from cold prefill" : "ALL L20 BOUNDARY CHECKPOINT GPU TESTS PASSED!");
    return bad ? 1 : 0;
}
