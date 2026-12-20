// tests/test_host_seam_opt_host.cpp — Host + ASan unit tests for strictly lossless
// C1 host-seam optimizations (include/ds41_host_seam_opt.hpp):
//   1. Multi-depth InGraphYSchedule stateful GPU rollout simulation (K=2..8, y_count=1..2, depths=1..3)
//   2. GraphYContinuation + Top8SwitchConfig digest + routing::Planner::preflight + check_ytree_cont_trigger
//   3. Zero-copy ForkHistoryOverlay bit-exact 4-gram parity vs full-vector copy (incl. image boundaries)
//   4. DeferredPostQueue bit-exact equivalence vs eager SAM/Tetris/RouteHistory + batched CopyDrafter
//   5. HostSyncSpinConfig + sync_spin_or_block (off / pure spin / error / bounded timeout)
//   6. HostSeamProfiler defaults and counters

#include "ds41_c1_routing_tree.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_host_seam_opt.hpp"
#include "ds41_spec.hpp"
#include "ds41_vision_inject.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

namespace {

using namespace ds41;
using namespace ds41::host_seam;

void test_ingraph_y_schedule() {
    // Verify stock y_depths=1 matches exact legacy paired_rollout schedule for all K=2..8, yc=1..2.
    for (int K = 2; K <= 8; ++K) {
        for (int yc = 1; yc <= 2; ++yc) {
            const auto s = InGraphYSchedule::build(K, yc, 1);
            const int expect_y = std::min(K - 1, yc);
            assert(s.y_depths == 1);
            assert(s.total_y_rows == expect_y);
            assert(s.depth_count[0] == expect_y);
            assert(s.depth_offset[0] == 0);
            for (int j = 0; j < K; ++j) {
                const bool paired = (j > 0 && j <= expect_y);
                assert(s.steps[j].histories == (paired ? 2 : 1));
                assert(s.steps[j].continuation_row == (paired ? K + j - 1 : -1));
                assert(!s.steps[j].shift_prev2_to_1);
                if (j == 1 && paired) {
                    assert(s.steps[j].seed_bi == 1 && s.steps[j].seed_root_j == 0);
                } else {
                    assert(s.steps[j].seed_bi == -1);
                }
            }
        }
    }

    // Exhaustive stateful simulation across all (K in 2..8, yc in 1..2, yd in 1..3):
    // verifies that every continuation cell (d, c) is seeded from exact root fork_alt_id[d]
    // (for c=0) or prior continuation primary_id (for c=1), never collides, and writes to
    // exact contiguous slot `K + depth_offset[d] + c`.
    auto step_fn = [](int prev_tok, int j) -> int32_t {
        return ((prev_tok * 31 + j * 97 + 13) % 50000) + 100;
    };
    auto alt_fn = [](int j) -> int32_t {
        return 60000 + j * 111;
    };

    for (int K = 2; K <= 8; ++K) {
        for (int yc = 1; yc <= 2; ++yc) {
            for (int yd = 1; yd <= kMaxInGraphYDepths; ++yd) {
                const auto s = InGraphYSchedule::build(K, yc, yd);
                assert(s.total_y_rows <= kMaxInGraphYRows);
                assert(K + s.total_y_rows <= 14);
                std::vector<gumbel_top8::DsparkTop8Out> out(static_cast<size_t>(K + s.total_y_rows));
                std::vector<int> written(static_cast<size_t>(K + s.total_y_rows), 0);

                int32_t prev[3] = {42, -1, -1};
                for (int j = 0; j < K; ++j) {
                    const auto& st = s.steps[j];
                    assert(st.histories >= 1 && st.histories <= 3);
                    if (st.shift_prev2_to_1) {
                        prev[1] = prev[2];
                    }
                    if (st.seed_bi >= 1) {
                        assert(st.seed_bi <= 2);
                        assert(st.seed_root_j >= 0 && st.seed_root_j < j);
                        prev[st.seed_bi] = out[static_cast<size_t>(st.seed_root_j)].fork_alt_id;
                    }
                    int32_t next_prev[3] = {prev[0], prev[1], prev[2]};
                    for (int bi = 0; bi < st.histories; ++bi) {
                        assert(prev[bi] >= 0);
                        gumbel_top8::DsparkTop8Out o{};
                        o.primary_id = step_fn(prev[bi], j);
                        o.fork_alt_id = (bi == 0) ? alt_fn(j) : -1;
                        o.p_top1 = 0.5f + 0.05f * static_cast<float>(j);
                        const int dst = (bi == 0) ? j : ((bi == 1) ? st.continuation_row : st.continuation_row_bi2);
                        if (bi == 2) {
                            assert(st.continuation_row_bi2 >= K);
                        }
                        assert(dst >= 0 && dst < K + s.total_y_rows);
                        assert(written[static_cast<size_t>(dst)] == 0);
                        written[static_cast<size_t>(dst)] = 1;
                        out[static_cast<size_t>(dst)] = o;
                        next_prev[bi] = o.primary_id;
                    }
                    for (int bi = 0; bi < st.histories; ++bi) prev[bi] = next_prev[bi];
                }

                // Every output slot must have been written exactly once.
                for (int i = 0; i < K + s.total_y_rows; ++i) {
                    assert(written[static_cast<size_t>(i)] == 1);
                }
                // Populate GraphYContinuation and verify exact reference tokens for every (d, c).
                gumbel_top8::GraphYContinuation gy{};
                for (int d = 0; d < s.y_depths; ++d) {
                    const int cnt = s.depth_count[d];
                    gy.set_depth(d, out[static_cast<size_t>(d)].fork_alt_id, cnt,
                                 out.data() + K + s.depth_offset[d]);
                    assert(gy.count_for(d, alt_fn(d)) == cnt);
                    assert(gy.count_for(d, alt_fn(d) + 1) == 0); // WPR mismatch rejected
                    int32_t got_toks[2]{};
                    double got_probs[2]{};
                    assert(gy.get(d, alt_fn(d), cnt, got_toks, got_probs));
                    int32_t ref_prev = alt_fn(d);
                    for (int c = 0; c < cnt; ++c) {
                        const int32_t ref_tok = step_fn(ref_prev, d + 1 + c);
                        assert(got_toks[c] == ref_tok);
                        ref_prev = ref_tok;
                    }
                }
            }
        }
    }
    std::printf("  [PASS] InGraphYSchedule exhaustive stateful simulation (K=2..8, yc=1..2, yd=1..3)\n");
}

void test_multidepth_config_and_preflight() {
    unsetenv("DS41_DSPARK_INGRAPH_YCONT");
    unsetenv("DS41_DSPARK_INGRAPH_YCONT_DEPTHS");
    unsetenv("DS41_YTREE_FORK_CONT");
    unsetenv("DS41_YTREE_FORK_MAX_LEN");
    const auto cfg_default = gumbel_top8::parse_top8_switch_config_env();
    assert(cfg_default.ingraph_ycont == 2);
    assert(cfg_default.ingraph_ycont_depths == 1);

    setenv("DS41_DSPARK_INGRAPH_YCONT_DEPTHS", "1", 1);
    const auto cfg_d1 = gumbel_top8::parse_top8_switch_config_env();
    assert(gumbel_top8::top8_switch_config_digest_u64(cfg_d1) ==
           gumbel_top8::top8_switch_config_digest_u64(cfg_default));

    setenv("DS41_DSPARK_INGRAPH_YCONT_DEPTHS", "2", 1);
    const auto cfg_d2 = gumbel_top8::parse_top8_switch_config_env();
    assert(cfg_d2.ingraph_ycont_depths == 2);
    assert(gumbel_top8::top8_switch_config_digest_u64(cfg_d2) !=
           gumbel_top8::top8_switch_config_digest_u64(cfg_default));

    setenv("DS41_DSPARK_INGRAPH_YCONT_DEPTHS", "3", 1);
    const auto cfg_d3 = gumbel_top8::parse_top8_switch_config_env();
    assert(cfg_d3.ingraph_ycont_depths == 3);
    assert(gumbel_top8::top8_switch_config_digest_u64(cfg_d3) !=
           gumbel_top8::top8_switch_config_digest_u64(cfg_d2));

    // Clamp >3 to 3, <=1 to 1.
    setenv("DS41_DSPARK_INGRAPH_YCONT_DEPTHS", "9", 1);
    assert(parse_ingraph_ycont_depths_env() == 3);
    setenv("DS41_DSPARK_INGRAPH_YCONT_DEPTHS", "0", 1);
    assert(parse_ingraph_ycont_depths_env() == 1);
    unsetenv("DS41_DSPARK_INGRAPH_YCONT_DEPTHS");

    // Verify routing::Planner::preflight and check_ytree_cont_trigger honor depth-1 in-graph cache.
    ytree_p28a::YTreeForkContConfig ycfg{};
    ycfg.enabled = true;
    ycfg.max_fork_len = 3;
    ycfg.cont_overhead_ms = 0.80f; // artificially high setup cost to distinguish setup=0 vs paid!
    ycfg.min_trigger_ev = 0.05f;

    // Depth 0 is confident (p1=0.95, p2=0.02), depth 1 has strong sibling (p1=0.60, p2=0.25).
    const double p1[5] = {0.95, 0.60, 0.70, 0.70, 0.70};
    const double p2[5] = {0.02, 0.25, 0.05, 0.05, 0.05};
    const double p3[5] = {0.01, 0.05, 0.01, 0.01, 0.01};
    const int32_t prim[5] = {10, 20, 30, 40, 50};
    const int32_t sib[5]  = {11, 21, 31, 41, 51};
    uint8_t pure[5] = {1, 1, 1, 1, 1};

    routing::Planner rp{};
    joint_survival::Model joint{};
    rp.prepare(5, p1, p2, p3, joint);
    rp.budget = {8, 4, 1};
    rp.prices = c1_dink::ProseCost::prices(1200);
    rp.hurdle = top16_bayes::RenewalRate::from(110.f, 1000000);

    const int cached_none[kMaxInGraphYDepths] = {2, 0, 0};
    const int cached_d1[kMaxInGraphYDepths]   = {2, 2, 0};
    const auto t_paid = rp.preflight(5, pure, sib, ycfg, 2, cached_none);
    const auto t_free = rp.preflight(5, pure, sib, ycfg, 2, cached_d1);
    assert(t_free.should_run && t_free.fork_depth == 1 && t_free.alt_tok == 21);
    // With high setup cost, cached depth 1 should trigger at least as eagerly as uncached.
    assert(!t_paid.should_run || t_paid.fork_depth == 1);

    // check_ytree_cont_trigger with baseline where setup=800us fails but setup=0 passes!
    const auto base_rate = top16_bayes::RenewalRate::from(0.20f, 1200); // 166.7 tok/s hurdle
    const auto ct_paid = ytree_p28a::check_ytree_cont_trigger(
        5, p1, p2, prim, sib, 0.0f, 1.20f, 8, ycfg, pure, base_rate, 1200, 2, cached_none);
    const auto ct_free = ytree_p28a::check_ytree_cont_trigger(
        5, p1, p2, prim, sib, 0.0f, 1.20f, 8, ycfg, pure, base_rate, 1200, 2, cached_d1);
    assert(!ct_paid.should_run);
    assert(ct_free.should_run && ct_free.fork_depth == 1 && ct_free.alt_tok == 21 && ct_free.num_cont == 2);
    std::printf("  [PASS] Multi-depth config digest + routing/ytree preflight\n");
}

void test_fork_history_overlay_exact_parity() {
    std::mt19937 rng(20261220u);
    const int kMaxSlots = 8;

    for (int base_pos : {0, 1, 2, 3, 5, 127, 4096}) {
        for (int nf = 1; nf <= 4; ++nf) {
            for (int flen0 = 1; flen0 <= 3; ++flen0) {
                std::vector<std::vector<int32_t>> hist_ref(kMaxSlots);
                std::vector<std::vector<int32_t>> hist_opt(kMaxSlots);
                const int src_slot = 0;
                hist_ref[src_slot].resize(static_cast<size_t>(base_pos));
                for (int p = 0; p < base_pos; ++p) {
                    // Inject occasional image boundary tokens to exercise vision boundary masking too!
                    const int32_t tok = (p % 17 == 5)
                        ? ds41::kImageTokenId
                        : static_cast<int32_t>((rng() % 100000u) + 1u);
                    hist_ref[src_slot][static_cast<size_t>(p)] = tok;
                }
                hist_opt[src_slot] = hist_ref[src_slot];

                ctrl::WireForkCmd fc{};
                fc.src_slot = src_slot;
                fc.base_pos = base_pos;
                fc.num_forks = nf;
                for (int f = 0; f < nf; ++f) {
                    fc.fork_slot[f] = f + 1;
                    fc.j_star[f] = f % 3;
                    fc.alt_tok[f] = (f == 1 && base_pos == 5) ? ds41::kImageTokenId : (70000 + f);
                    fc.fork_len[f] = (f == 0) ? flen0 : 1;
                }
                fc.cont_tok[0] = 80001;
                fc.cont_tok[1] = 80002;

                // Build primary verify rows + fork verify rows
                std::vector<int32_t> v_slots, v_tokens, v_positions;
                const int k_prim = 4;
                for (int j = 0; j <= k_prim; ++j) {
                    v_slots.push_back(src_slot);
                    v_tokens.push_back(50000 + j);
                    v_positions.push_back(base_pos + j);
                }
                for (int f = 0; f < nf; ++f) {
                    const int fl = fc.fork_len[f];
                    const int pos_s = base_pos + fc.j_star[f] + 1;
                    for (int fj = 0; fj < fl; ++fj) {
                        v_slots.push_back(fc.fork_slot[f]);
                        v_tokens.push_back(fj == 0 ? fc.alt_tok[f] : fc.cont_tok[fj - 1]);
                        v_positions.push_back(pos_s + fj);
                    }
                }

                // Reference path: full O(seq_len) vector copy + mirror
                for (int f = 0; f < nf; ++f) {
                    const int fl = fc.fork_len[f];
                    const int pos_s = base_pos + fc.j_star[f] + 1;
                    const auto& sh = hist_ref[src_slot];
                    auto& fh = hist_ref[static_cast<size_t>(fc.fork_slot[f])];
                    const size_t copy_n = std::min<size_t>(sh.size(), static_cast<size_t>(pos_s));
                    fh.assign(sh.begin(), sh.begin() + static_cast<ptrdiff_t>(copy_n));
                    if (static_cast<int>(fh.size()) < pos_s + fl) fh.resize(static_cast<size_t>(pos_s + fl), 0);
                    fh[static_cast<size_t>(pos_s)] = fc.alt_tok[f];
                    if (f == 0) {
                        for (int fj = 1; fj < fl; ++fj) fh[static_cast<size_t>(pos_s + fj)] = fc.cont_tok[fj - 1];
                    }
                }
                for (size_t m = 0; m < v_slots.size(); ++m) {
                    auto& h = hist_ref[static_cast<size_t>(v_slots[m])];
                    if (static_cast<size_t>(v_positions[m]) >= h.size()) {
                        h.resize(static_cast<size_t>(v_positions[m]) + 1u, ds41::kEngramPadTokenId);
                    }
                    h[static_cast<size_t>(v_positions[m])] = v_tokens[m];
                }
                for (int f = 0; f < nf; ++f) {
                    const auto& sh = hist_ref[src_slot];
                    auto& fh = hist_ref[static_cast<size_t>(fc.fork_slot[f])];
                    const int end_p = base_pos + fc.j_star[f];
                    for (int p = base_pos; p <= end_p && static_cast<size_t>(p) < sh.size(); ++p) {
                        fh[static_cast<size_t>(p)] = sh[static_cast<size_t>(p)];
                    }
                }

                // Optimized path: zero-copy ForkHistoryOverlay (fork slots stay empty!)
                ForkHistoryOverlay ov{};
                ov.set_from_cmd(fc);
                for (size_t m = 0; m < v_slots.size(); ++m) {
                    if (ov.find(v_slots[m]) != nullptr) continue;
                    auto& h = hist_opt[static_cast<size_t>(v_slots[m])];
                    if (static_cast<size_t>(v_positions[m]) >= h.size()) {
                        h.resize(static_cast<size_t>(v_positions[m]) + 1u, ds41::kEngramPadTokenId);
                    }
                    h[static_cast<size_t>(v_positions[m])] = v_tokens[m];
                }
                for (int f = 0; f < nf; ++f) {
                    assert(hist_opt[static_cast<size_t>(fc.fork_slot[f])].empty());
                }

                // Compare exact 4-gram tokens on EVERY batch row (both vision=true and vision=false)
                for (bool vis : {false, true}) {
                    for (size_t m = 0; m < v_slots.size(); ++m) {
                        int64_t ref_t4[4]{}, opt_t4[4]{};
                        const int32_t s = v_slots[m];
                        const int32_t pos = v_positions[m];
                        const int64_t t0 = static_cast<int64_t>(v_tokens[m]);
                        vision::build_engram_toks4_with_image_boundary(
                            t0,
                            [&](int sh) noexcept -> int64_t {
                                const int p = pos - sh;
                                const auto& h = hist_ref[static_cast<size_t>(s)];
                                return (p >= 0 && static_cast<size_t>(p) < h.size())
                                    ? static_cast<int64_t>(h[static_cast<size_t>(p)])
                                    : ds41::kEngramPadTokenId;
                            },
                            ref_t4, vis);
                        vision::build_engram_toks4_with_image_boundary(
                            t0,
                            [&](int sh) noexcept -> int64_t {
                                return ov.lookup_token(s, pos - sh, &hist_opt);
                            },
                            opt_t4, vis);
                        for (int k = 0; k < 4; ++k) {
                            assert(ref_t4[k] == opt_t4[k]);
                        }
                    }
                }
                ov.invalidate_slot(fc.src_slot);
                assert(ov.find(fc.fork_slot[0]) == nullptr);
                ov.set_from_cmd(fc);
                assert(ov.find(fc.fork_slot[0]) != nullptr);
                ov.invalidate_slot(fc.fork_slot[0]);
                assert(ov.find(fc.fork_slot[0]) == nullptr);
                ov.set_from_cmd(fc);
                ov.invalidate_slot(99);
                assert(ov.find(fc.fork_slot[0]) != nullptr);
                ov.clear();
                assert(ov.find(fc.fork_slot[0]) == nullptr);
            }
        }
    }
    std::printf("  [PASS] ForkHistoryOverlay 0-ULP 4-gram parity vs full-vector copy\n");
}

void test_deferred_post_and_batched_copy_drafter() {
    struct ReqMock {
        uint64_t instance_id = 0u;
        bool faulted = false;
        ds41::SkeletonSamIndex sam;
        ds41::CopyPredictionDrafter copy;
        ds41::moe_tetris::RequestExpertAffinity affinity;
        ds41::routing::History route_hist;
    };

    std::unordered_map<uint64_t, ReqMock> eager_reqs, defer_reqs;
    uint64_t next_inst = 1u;
    for (uint64_t id : {1ULL, 2ULL}) {
        const uint64_t inst = next_inst++;
        eager_reqs.try_emplace(id).first->second.instance_id = inst;
        defer_reqs.try_emplace(id).first->second.instance_id = inst;
    }

    DeferredPostQueue q{};
    std::mt19937 rng(4242u);

    auto flush_q = [&]() {
        q.drain([&](const DeferredPostEntry& e) {
            auto it = defer_reqs.find(e.req_id);
            if (it == defer_reqs.end()) return;
            auto& r = it->second;
            if (r.instance_id != e.req_instance_id || r.faulted) return;
            if (e.num_sam_tokens > 0) {
                r.sam.append_tokens(e.sam_tokens, static_cast<size_t>(e.num_sam_tokens));
            }
            for (int32_t ti = 0; ti < e.num_tetris_rows; ++ti) {
                const auto& row = e.tetris_rows[ti];
                r.affinity.observe_committed_token(row.eids, row.tap_mask);
                r.route_hist.commit(row.token_id, row.eids, row.tap_mask);
            }
        });
    };

    std::vector<int32_t> stream_hist[2];
    for (int step = 0; step < 60; ++step) {
        // Simulate drain during step t+1 DSpark draft
        flush_q();

        for (uint64_t id : {1ULL, 2ULL}) {
            if (!eager_reqs.count(id)) continue;
            auto& er = eager_reqs.at(id);
            auto& dr = defer_reqs.at(id);

            // Verify SAM & CopyDrafter & Affinity & RouteHistory match BEFORE this step's post!
            const auto& sh = stream_hist[id - 1];
            if (sh.size() >= 8) {
                const auto e_sam = er.sam.extend_chain(sh, 4);
                const auto d_sam = dr.sam.extend_chain(sh, 4);
                assert(e_sam == d_sam);
                const auto e_cp = er.copy.propose_copy(sh, 4);
                const auto d_cp = dr.copy.propose_copy(sh, 4);
                assert(e_cp == d_cp);
            }
            assert(std::memcmp(&er.affinity, &dr.affinity, sizeof(er.affinity)) == 0);
            for (int t = 0; t < 64; ++t) {
                const auto* ef = er.route_hist.find(t);
                const auto* df = dr.route_hist.find(t);
                assert((ef == nullptr) == (df == nullptr));
                if (ef && df) assert(std::memcmp(ef, df, sizeof(*ef)) == 0);
            }

            const int emitted = 1 + static_cast<int>(rng() % 5u);
            int32_t toks[kMaxDeferredTokens]{};
            DeferredPostEntry de{};
            de.req_id = id;
            de.req_instance_id = dr.instance_id;
            de.num_sam_tokens = emitted;
            for (int j = 0; j < emitted; ++j) {
                // Repeat patterns periodically so SAM & CopyDrafter actually index and hit!
                const int32_t tok = (step % 7 == 0 && sh.size() > 6)
                    ? sh[sh.size() - 6 + (j % 4)]
                    : static_cast<int32_t>(rng() % 40u);
                toks[j] = tok;
                de.sam_tokens[j] = tok;
                stream_hist[id - 1].push_back(tok);

                // Eager per-token calls
                er.sam.append_tokens(&tok, 1);
                er.copy.add_source_tokens(&tok, 1);

                // Build valid 6-distinct-expert tap row
                uint16_t eids[moe_tetris::kNumTapLayers][moe_tetris::kTopK]{};
                for (int l = 0; l < moe_tetris::kNumTapLayers; ++l) {
                    for (int k = 0; k < moe_tetris::kTopK; ++k) {
                        eids[l][k] = static_cast<uint16_t>((tok * 7 + l * 19 + k * 3 + 1) % kNumRoutedExperts);
                    }
                }
                const uint8_t mask = (1u << moe_tetris::kNumTapLayers) - 1u;
                er.affinity.observe_committed_token(eids, mask);
                er.route_hist.commit(tok, eids, mask);

                auto& tr = de.tetris_rows[de.num_tetris_rows++];
                tr.token_id = tok;
                tr.tap_mask = mask;
                std::memcpy(tr.eids, eids, sizeof(tr.eids));
            }
            // Deferred path: batch CopyDrafter immediately, defer SAM + Tetris + RouteHistory
            dr.copy.add_source_tokens(toks, static_cast<size_t>(emitted));
            q.push_entry(de);
        }
        // Test P1.1: req 2 cancelled, erased, and caller reuses the SAME request_id=2 before next drain!
        if (step == 34) {
            const uint64_t old_inst = defer_reqs.at(2ULL).instance_id;
            q.erase_req(2ULL, old_inst);
            eager_reqs.erase(2ULL);
            defer_reqs.erase(2ULL);
            // Re-submit with same caller request_id=2 but fresh instance_id, plus stale entry with old_inst.
            const uint64_t new_inst = next_inst++;
            auto& er2 = eager_reqs.try_emplace(2ULL).first->second;
            auto& dr2 = defer_reqs.try_emplace(2ULL).first->second;
            er2.instance_id = new_inst;
            dr2.instance_id = new_inst;
            stream_hist[1].clear();
            DeferredPostEntry stale{};
            stale.req_id = 2ULL;
            stale.req_instance_id = old_inst;
            stale.num_sam_tokens = 2;
            stale.sam_tokens[0] = 999;
            stale.sam_tokens[1] = 998;
            q.push_entry(stale);
        }
    }
    flush_q();
    assert(q.empty());
    assert(std::memcmp(&eager_reqs.at(1ULL).affinity, &defer_reqs.at(1ULL).affinity,
                       sizeof(eager_reqs.at(1ULL).affinity)) == 0);
    assert(std::memcmp(&eager_reqs.at(2ULL).affinity, &defer_reqs.at(2ULL).affinity,
                       sizeof(eager_reqs.at(2ULL).affinity)) == 0);

    // Test move-pop throw safety: exception in callback must not leave already-applied entries queued.
    DeferredPostEntry e_throw{};
    e_throw.req_id = 77ULL;
    e_throw.req_instance_id = 777ULL;
    e_throw.num_sam_tokens = 1;
    e_throw.sam_tokens[0] = 5;
    q.push_entry(e_throw);
    bool caught = false;
    try {
        q.drain([](const DeferredPostEntry&) { throw 1; });
    } catch (int) {
        caught = true;
    }
    assert(caught && q.empty());
    std::printf("  [PASS] DeferredPostQueue + batched CopyDrafter bit-exact parity\n");
}

void test_spin_sync_and_profiler() {
    unsetenv("DS41_HOST_SYNC_SPIN");
    unsetenv("DS41_HOST_SYNC_SPIN_US");
    const auto off = HostSyncSpinConfig::from_env();
    assert(!off.enabled && off.max_spin_us == 0);

    int q_calls = 0, b_calls = 0;
    const int r0 = sync_spin_or_block(
        off, 0, 600,
        [&]() { ++q_calls; return 0; },
        [&]() { ++b_calls; return 0; });
    assert(r0 == 0 && q_calls == 0 && b_calls == 1);

    // Default cap when DS41_HOST_SYNC_SPIN=1 and DS41_HOST_SYNC_SPIN_US is unset (prevents infinite stall spin)
    setenv("DS41_HOST_SYNC_SPIN", "1", 1);
    const auto on = HostSyncSpinConfig::from_env();
    assert(on.enabled && on.max_spin_us == kDefaultHostSyncSpinCapUs);
    q_calls = 0; b_calls = 0;
    const int r1 = sync_spin_or_block(
        on, 0, 600,
        [&]() { return (++q_calls < 5) ? 600 : 0; },
        [&]() { ++b_calls; return 0; });
    assert(r1 == 0 && q_calls == 5 && b_calls == 0);

    // Error propagation during spin
    q_calls = 0; b_calls = 0;
    const int r_err = sync_spin_or_block(
        on, 0, 600,
        [&]() { return (++q_calls < 3) ? 600 : 77; },
        [&]() { ++b_calls; return 0; });
    assert(r_err == 77 && q_calls == 3 && b_calls == 0);

    // Explicit DS41_HOST_SYNC_SPIN_US enables bounded spin even when DS41_HOST_SYNC_SPIN is unset
    unsetenv("DS41_HOST_SYNC_SPIN");
    setenv("DS41_HOST_SYNC_SPIN_US", "50", 1);
    const auto bnd = HostSyncSpinConfig::from_env();
    assert(bnd.enabled && bnd.max_spin_us == 50);
    q_calls = 0; b_calls = 0;
    const int r_bnd = sync_spin_or_block(
        bnd, 0, 600,
        [&]() { ++q_calls; return 600; },
        [&]() { ++b_calls; return 0; });
    assert(r_bnd == 0 && q_calls >= 64 && b_calls == 1);
    unsetenv("DS41_HOST_SYNC_SPIN");
    unsetenv("DS41_HOST_SYNC_SPIN_US");

    // Profiler default off
    unsetenv("DS41_HOST_SEAM_PROF");
    assert(!env_host_seam_prof_enabled());
    HostSeamProfiler p{};
    p.maybe_flush(0);
    assert(p.steps == 0u);
    std::printf("  [PASS] HostSyncSpinConfig + sync_spin_or_block + HostSeamProfiler\n");
}

} // namespace

int main() {
    std::printf("=== test_host_seam_opt_host ===\n");
    test_ingraph_y_schedule();
    test_multidepth_config_and_preflight();
    test_fork_history_overlay_exact_parity();
    test_deferred_post_and_batched_copy_drafter();
    test_spin_sync_and_profiler();
    std::printf("PASS: test_host_seam_opt_host\n");
    return 0;
}
