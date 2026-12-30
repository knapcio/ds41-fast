// Host unit tests for multi-slot decode sync fixes (A1 + A3):
//   1. Flag parsing defaults (OFF), master switch, and per-feature ABBA overrides.
//   2. A1 pending-seed vs deferred batch window commit entry decision table (all 16 states)
//      plus simulated runtime lifecycle (prologue folding, miss flush, non-prologue flush,
//      outside-draft flush on forward/checkpoint/restore/resume/slice, reset/truncate
//      invalidation, C1 queueing guard, and exact counter conservation).
//   3. A1 startup agreement digest folding (unchanged when OFF; fail-closed when ON).
//   4. A3 batched KV snapshot metadata packing, deduplication, fail-closed validation,
//      chunking (> 64 slots), and bit-exact equivalence against the legacy per-slot loop
//      across ring wraparound, carry vectors (including -0.0f / NaN bit patterns),
//      slot_snap_base, and spec_even_pos.

#include "ds41_decode_graph.hpp"
#include "ds41_dspark_fast_body.cuh"
#include "ds41_multislot_sync.hpp"
#include "ds41_prefix_resume.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace ds41;
using namespace ds41::multislot_sync;

void clear_sync_env() {
    unsetenv("DS41_MULTISLOT_SYNC_OPT");
    unsetenv("DS41_DSPARK_PROLOGUE_COMMIT_FIX");
    unsetenv("DS41_KV_BATCH_SNAPSHOT");
    unsetenv("DS41_MULTISLOT_SYNC_STATS");
}

void test_flag_defaults_and_overrides() {
    clear_sync_env();
    // v0.11.0 defaults: A3 (DS41_KV_BATCH_SNAPSHOT) is ON; A1 and master switch remain OFF.
    assert(!env_multislot_sync_opt());
    assert(!env_dspark_prologue_commit_fix());
    assert(env_kv_batch_snapshot());
    assert(!env_multislot_sync_stats());

    // Strict default-ON parsing for A3: unset/empty/"1" -> true; "0" or malformed -> false.
    setenv("DS41_KV_BATCH_SNAPSHOT", "", 1);
    assert(env_kv_batch_snapshot());
    setenv("DS41_KV_BATCH_SNAPSHOT", "1", 1);
    assert(env_kv_batch_snapshot());
    setenv("DS41_KV_BATCH_SNAPSHOT", "0", 1);
    assert(!env_kv_batch_snapshot());
    setenv("DS41_KV_BATCH_SNAPSHOT", "2", 1);
    assert(!env_kv_batch_snapshot());
    setenv("DS41_KV_BATCH_SNAPSHOT", "true", 1);
    assert(!env_kv_batch_snapshot());

    // Master switch enables A1 alongside default-ON A3 when specific flags are unset or empty.
    clear_sync_env();
    setenv("DS41_MULTISLOT_SYNC_OPT", "1", 1);
    assert(env_multislot_sync_opt());
    assert(env_dspark_prologue_commit_fix());
    assert(env_kv_batch_snapshot());
    assert(!env_multislot_sync_stats());

    setenv("DS41_DSPARK_PROLOGUE_COMMIT_FIX", "", 1);
    setenv("DS41_KV_BATCH_SNAPSHOT", "", 1);
    assert(env_dspark_prologue_commit_fix());
    assert(env_kv_batch_snapshot());

    // Explicit 0 overrides master = 1 for isolated ABBA runs (including A3 off!).
    setenv("DS41_DSPARK_PROLOGUE_COMMIT_FIX", "0", 1);
    assert(!env_dspark_prologue_commit_fix());
    assert(env_kv_batch_snapshot());

    setenv("DS41_DSPARK_PROLOGUE_COMMIT_FIX", "1", 1);
    setenv("DS41_KV_BATCH_SNAPSHOT", "0", 1);
    assert(env_dspark_prologue_commit_fix());
    assert(!env_kv_batch_snapshot());

    // Master = 0 leaves A1 off and keeps A3 at default ON unless DS41_KV_BATCH_SNAPSHOT=0.
    clear_sync_env();
    setenv("DS41_MULTISLOT_SYNC_OPT", "0", 1);
    assert(!env_multislot_sync_opt());
    assert(!env_dspark_prologue_commit_fix());
    assert(env_kv_batch_snapshot());

    // Explicit per-feature overrides under master = 0 for isolated ABBA runs & legacy =0 parity.
    setenv("DS41_DSPARK_PROLOGUE_COMMIT_FIX", "1", 1);
    setenv("DS41_KV_BATCH_SNAPSHOT", "0", 1);
    assert(!env_multislot_sync_opt());
    assert(env_dspark_prologue_commit_fix());
    assert(!env_kv_batch_snapshot());

    setenv("DS41_DSPARK_PROLOGUE_COMMIT_FIX", "0", 1);
    setenv("DS41_KV_BATCH_SNAPSHOT", "1", 1);
    assert(!env_dspark_prologue_commit_fix());
    assert(env_kv_batch_snapshot());

    setenv("DS41_KV_BATCH_SNAPSHOT", "0", 1);
    assert(!env_dspark_prologue_commit_fix());
    assert(!env_kv_batch_snapshot());

    setenv("DS41_MULTISLOT_SYNC_STATS", "1", 1);
    assert(env_multislot_sync_stats());

    // Immutable startup snapshot: RuntimeConfig::from_env() captures A1 + A3 at init
    // and stays immune to later process env mutations.
    clear_sync_env();
    const RuntimeConfig snap_default = RuntimeConfig::from_env();
    assert(!snap_default.prologue_commit_fix);
    assert(snap_default.kv_batch_snapshot);
    setenv("DS41_KV_BATCH_SNAPSHOT", "0", 1);
    setenv("DS41_DSPARK_PROLOGUE_COMMIT_FIX", "1", 1);
    assert(!snap_default.prologue_commit_fix);
    assert(snap_default.kv_batch_snapshot);

    clear_sync_env();
    setenv("DS41_KV_BATCH_SNAPSHOT", "0", 1);
    const RuntimeConfig snap_legacy_off = RuntimeConfig::from_env();
    assert(!snap_legacy_off.prologue_commit_fix);
    assert(!snap_legacy_off.kv_batch_snapshot);

    setenv("DS41_MULTISLOT_SYNC_OPT", "1", 1);
    unsetenv("DS41_DSPARK_PROLOGUE_COMMIT_FIX");
    unsetenv("DS41_KV_BATCH_SNAPSHOT");
    const RuntimeConfig snap_both = RuntimeConfig::from_env();
    assert(snap_both.prologue_commit_fix);
    assert(snap_both.kv_batch_snapshot);

    clear_sync_env();
}

void test_a1_entry_truth_table() {
    for (int ps = 0; ps <= 1; ++ps) {
        for (int bps = 0; bps <= 1; ++bps) {
            for (int bwc = 0; bwc <= 1; ++bwc) {
                const DsparkPendingState st{ps != 0, bps != 0, bwc != 0};
                const bool any = st.has_any();
                const bool prefill = st.has_prefill_seed();

                // Fix OFF (legacy): always flush at entry whenever anything is pending.
                const auto off = decide_dspark_draft_entry(st, false);
                assert(off.flush_all_at_entry == any);
                assert(!off.keep_win_commit_for_prologue);
                assert(off.reject_c1_queueing == any);

                // Fix ON: keep batch_win_commit armed iff NO prefill seed is pending.
                const auto on = decide_dspark_draft_entry(st, true);
                assert(on.reject_c1_queueing == any);
                if (!any) {
                    assert(!on.flush_all_at_entry);
                    assert(!on.keep_win_commit_for_prologue);
                } else if (prefill) {
                    assert(on.flush_all_at_entry);
                    assert(!on.keep_win_commit_for_prologue);
                } else {
                    assert(!on.flush_all_at_entry);
                    assert(on.keep_win_commit_for_prologue);
                }
            }
        }
    }
}

struct MockA1Runtime {
    bool pending_dspark_seed = false;
    bool pending_batch_seed = false;
    bool pending_batch_win_commit = false;
    int pending_batch_win_count = 0;
    std::array<int32_t, kSwaWindow> slots{};
    std::array<int32_t, kSwaWindow> rows{};
    std::array<int32_t, kSwaWindow> pos{};
    std::array<int32_t, kMaxSlots> win_last_pos{};
    std::array<int32_t, kMaxSlots> win_valid_count{};
    std::array<uint64_t, 2> inflight_mask{};
    bool win_kv_enabled = true;
    std::vector<int> flush_order; // 1=prefill_seed, 2=batch_prefill_seed, 3=batch_win_commit
    MultislotSyncStats stats{};
    int last_c_pad = 0;
    dspark_p17f::DsparkCoalescedMetaSlab slab{};

    MockA1Runtime() {
        win_last_pos.fill(-1);
        win_valid_count.fill(0);
    }

    bool has_pending_prefill_seed() const noexcept {
        return pending_dspark_seed || pending_batch_seed;
    }
    bool has_pending_dspark_seed() const noexcept {
        return has_pending_prefill_seed() || pending_batch_win_commit;
    }

    void invalidate_slots(const int32_t* s, int cnt) {
        for (int i = 0; i < cnt; ++i) {
            if (s[i] >= 0 && s[i] < kMaxSlots) {
                win_last_pos[static_cast<size_t>(s[i])] = -1;
                win_valid_count[static_cast<size_t>(s[i])] = 0;
                inflight_mask[static_cast<size_t>(s[i] >> 6)] &= ~(1ULL << (s[i] & 63));
            }
        }
    }

    void mark_inflight(const int32_t* s, int cnt) {
        for (int i = 0; i < cnt; ++i) {
            if (s[i] >= 0 && s[i] < kMaxSlots) {
                inflight_mask[static_cast<size_t>(s[i] >> 6)] |= (1ULL << (s[i] & 63));
            }
        }
    }

    void invalidate_inflight() {
        bool any = false;
        for (size_t w = 0u; w < inflight_mask.size(); ++w) {
            uint64_t m = inflight_mask[w];
            inflight_mask[w] = 0ULL;
            while (m) {
                const int s = static_cast<int>(w * 64u) + __builtin_ctzll(m);
                m &= (m - 1ULL);
                win_last_pos[static_cast<size_t>(s)] = -1;
                win_valid_count[static_cast<size_t>(s)] = 0;
                any = true;
            }
        }
        if (any) ++stats.a1_inflight_invalidated_on_err;
    }

    void defer_verify_commit(const std::vector<int32_t>& s,
                             const std::vector<int32_t>& r,
                             const std::vector<int32_t>& p) {
        if (has_pending_dspark_seed()) flush_all(BatchWinFlushReason::OutsideDraft);
        assert(s.size() == r.size() && s.size() == p.size());
        assert(!s.empty() && static_cast<int>(s.size()) <= kSwaWindow);
        for (size_t i = 0; i < s.size(); ++i) {
            slots[i] = s[i];
            rows[i] = r[i];
            pos[i] = p[i];
            if (s[i] >= 0 && s[i] < kMaxSlots) {
                win_last_pos[static_cast<size_t>(s[i])] = p[i];
                win_valid_count[static_cast<size_t>(s[i])] = std::min(kSwaWindow, win_valid_count[static_cast<size_t>(s[i])] + 1);
            }
        }
        pending_batch_win_commit = true;
        pending_batch_win_count = static_cast<int>(s.size());
        ++stats.a1_deferred_commits_requested;
    }

    void reset_slot(int slot_id) {
        if (slot_id >= 0 && slot_id < kMaxSlots) {
            inflight_mask[static_cast<size_t>(slot_id >> 6)] &= ~(1ULL << (slot_id & 63));
        }
        if (pending_batch_win_commit && pending_batch_win_count > 0) {
            int remaining = 0;
            for (int i = 0; i < pending_batch_win_count; ++i) {
                if (slots[static_cast<size_t>(i)] == slot_id) {
                    slots[static_cast<size_t>(i)] = -1;
                } else if (slots[static_cast<size_t>(i)] >= 0) {
                    ++remaining;
                }
            }
            if (remaining == 0) {
                pending_batch_win_commit = false;
                pending_batch_win_count = 0;
                ++stats.a1_invalidated_before_flush;
            }
        }
        if (slot_id >= 0 && slot_id < kMaxSlots) {
            win_last_pos[static_cast<size_t>(slot_id)] = -1;
            win_valid_count[static_cast<size_t>(slot_id)] = 0;
        }
    }

    void truncate_slot(int slot_id, int new_len) {
        if (slot_id < 0 || slot_id >= kMaxSlots) return;
        if (new_len <= 0) {
            reset_slot(slot_id);
            return;
        }
        if (pending_batch_win_commit && pending_batch_win_count > 0) {
            int remaining = 0;
            for (int i = 0; i < pending_batch_win_count; ++i) {
                if (slots[static_cast<size_t>(i)] == slot_id && pos[static_cast<size_t>(i)] >= new_len) {
                    slots[static_cast<size_t>(i)] = -1;
                } else if (slots[static_cast<size_t>(i)] >= 0) {
                    ++remaining;
                }
            }
            if (remaining == 0) {
                pending_batch_win_commit = false;
                pending_batch_win_count = 0;
                ++stats.a1_invalidated_before_flush;
            }
        }
        const size_t si = static_cast<size_t>(slot_id);
        if (win_last_pos[si] >= new_len) {
            const int dropped = win_last_pos[si] - (new_len - 1);
            win_last_pos[si] = new_len - 1;
            win_valid_count[si] = std::max(0, win_valid_count[si] - dropped);
        }
    }

    bool flush_batch_win_commit(BatchWinFlushReason reason, bool fail_commit = false) {
        if (!pending_batch_win_commit) return true;
        const int raw_cnt = pending_batch_win_count;
        pending_batch_win_commit = false;
        pending_batch_win_count = 0;
        if (raw_cnt <= 0 || !win_kv_enabled) {
            if (raw_cnt > 0) invalidate_slots(slots.data(), raw_cnt);
            ++stats.a1_invalidated_before_flush;
            return true;
        }
        int32_t s_arr[kSwaWindow];
        int n_valid = 0;
        for (int i = 0; i < raw_cnt && i < kSwaWindow; ++i) {
            if (slots[static_cast<size_t>(i)] >= 0) {
                s_arr[n_valid++] = slots[static_cast<size_t>(i)];
            }
        }
        if (n_valid <= 0) {
            ++stats.a1_invalidated_before_flush;
            return true;
        }
        if (fail_commit) {
            invalidate_slots(s_arr, n_valid);
            ++stats.a1_invalidated_before_flush;
            return false;
        }
        mark_inflight(s_arr, n_valid);
        flush_order.push_back(3);
        stats.record_batch_win_flush(reason);
        return true;
    }

    bool flush_all(BatchWinFlushReason reason, bool fail_batch_seed = false) {
        // Mirrors P1-2 drain-all-before-commit ordering: prefill -> batch_prefill -> batch_win_commit.
        const bool had_b = pending_batch_seed;
        pending_batch_seed = false;
        const bool had_w = pending_batch_win_commit;
        int32_t w_s[kSwaWindow];
        int w_valid = 0;
        if (had_w) {
            const int raw_cnt = pending_batch_win_count;
            pending_batch_win_commit = false;
            pending_batch_win_count = 0;
            if (raw_cnt > 0 && win_kv_enabled) {
                for (int i = 0; i < raw_cnt && i < kSwaWindow; ++i) {
                    if (slots[static_cast<size_t>(i)] >= 0) w_s[w_valid++] = slots[static_cast<size_t>(i)];
                }
            } else if (raw_cnt > 0) {
                invalidate_slots(slots.data(), raw_cnt);
            }
            if (w_valid <= 0) ++stats.a1_invalidated_before_flush;
        }
        auto abort_w = [&]() {
            if (w_valid > 0) {
                invalidate_slots(w_s, w_valid);
                ++stats.a1_invalidated_before_flush;
                w_valid = 0;
            }
        };
        if (pending_dspark_seed) {
            pending_dspark_seed = false;
            flush_order.push_back(1);
        }
        if (had_b) {
            assert(!has_pending_dspark_seed()); // zero recursion possible
            if (fail_batch_seed) {
                abort_w();
                return false;
            }
            flush_order.push_back(2);
        }
        if (w_valid > 0) {
            assert(!has_pending_dspark_seed()); // zero recursion possible
            mark_inflight(w_s, w_valid);
            flush_order.push_back(3);
            stats.record_batch_win_flush(reason);
        }
        return true;
    }

    void outside_draft_barrier() {
        // Mirrors forward_tokens / checkpoint_slot_state / restore_slot_state /
        // arm_prefix_resume / prefill_slice_point.
        if (has_pending_dspark_seed()) {
            flush_all(BatchWinFlushReason::OutsideDraft);
        }
    }

    bool draft_step(bool fix_on, bool queueing, bool has_miss,
                    bool full_graph_path, bool p17f_coalesced_meta,
                    bool fail_launch_or_sync = false) {
        last_c_pad = 0;
        struct InflightGuard {
            MockA1Runtime* rt = nullptr;
            bool active = true;
            void retire() {
                if (active && rt) rt->inflight_mask.fill(0ULL);
                active = false;
            }
            ~InflightGuard() {
                if (active && rt) rt->invalidate_inflight();
            }
        } inflight_guard{this, true};
        const DsparkPendingState st{pending_dspark_seed, pending_batch_seed, pending_batch_win_commit};
        const auto act = decide_dspark_draft_entry(st, fix_on);
        if (act.flush_all_at_entry && !flush_all(BatchWinFlushReason::DraftEntry)) return false;
        if (has_miss && pending_batch_win_commit) {
            if (!flush_batch_win_commit(BatchWinFlushReason::DraftMiss)) return false;
        }
        if (queueing && (act.reject_c1_queueing || has_miss)) return false;
        if (full_graph_path) {
            struct Guard {
                MockA1Runtime* rt = nullptr;
                bool armed = false;
                void retire() {
                    if (!armed || !rt) return;
                    rt->pending_batch_win_commit = false;
                    rt->pending_batch_win_count = 0;
                    ++rt->stats.a1_graph_prologue_consumed;
                    armed = false;
                }
                ~Guard() {
                    if (!armed || !rt) return;
                    if (rt->pending_batch_win_commit) {
                        rt->invalidate_slots(rt->slots.data(), rt->pending_batch_win_count);
                        rt->pending_batch_win_commit = false;
                        rt->pending_batch_win_count = 0;
                        ++rt->stats.a1_invalidated_before_flush;
                    }
                }
            } guard{this, false};
            if (p17f_coalesced_meta) {
                if (pending_batch_win_commit) {
                    const int raw_cnt = pending_batch_win_count;
                    int n_valid = 0;
                    for (int i = 0; i < raw_cnt && i < kSwaWindow; ++i) {
                        if (slots[static_cast<size_t>(i)] >= 0) {
                            slab.commit_rows[n_valid] = rows[static_cast<size_t>(i)];
                            slab.commit_slots[n_valid] = slots[static_cast<size_t>(i)];
                            slab.commit_pos[n_valid] = pos[static_cast<size_t>(i)];
                            ++n_valid;
                        }
                    }
                    last_c_pad = dspark_p17f::select_commit_bucket(n_valid);
                    if (last_c_pad > 0) {
                        guard.armed = true;
                        const int32_t pad_row = slab.commit_rows[0];
                        for (int i = n_valid; i < last_c_pad; ++i) {
                            slab.commit_rows[i] = pad_row;
                            slab.commit_slots[i] = -1;
                            slab.commit_pos[i] = 0;
                        }
                    } else {
                        pending_batch_win_commit = false;
                        pending_batch_win_count = 0;
                        ++stats.a1_invalidated_before_flush;
                    }
                }
            } else if (pending_batch_win_commit) {
                if (!flush_batch_win_commit(BatchWinFlushReason::DraftNonPrologue)) return false;
            }
            if (fail_launch_or_sync) return false;
            guard.retire();
        } else {
            if (pending_batch_win_commit) {
                if (!flush_batch_win_commit(BatchWinFlushReason::DraftNonPrologue)) return false;
            }
            if (fail_launch_or_sync) return false;
        }
        inflight_guard.retire();
        assert(!pending_batch_win_commit);
        return true;
    }
};

void test_a1_lifecycle_and_conservation() {
    MockA1Runtime rt{};

    // 1. Legacy OFF: deferred C4 verify (20 rows) is prematurely flushed at draft entry.
    std::vector<int32_t> s20(20), r20(20), p20(20);
    for (int i = 0; i < 20; ++i) {
        s20[static_cast<size_t>(i)] = i / 5;
        r20[static_cast<size_t>(i)] = i;
        p20[static_cast<size_t>(i)] = 100 + (i % 5);
    }
    rt.defer_verify_commit(s20, r20, p20);
    assert(rt.draft_step(/*fix_on=*/false, false, false, true, true));
    assert(rt.last_c_pad == 0);
    assert(rt.stats.a1_eager_flushed_at_entry == 1);
    assert(rt.stats.a1_graph_prologue_consumed == 0);

    // 2. Fix ON: deferred C4 verify (20 rows) folds into P17F prologue with C_pad = 32.
    rt.defer_verify_commit(s20, r20, p20);
    assert(rt.draft_step(/*fix_on=*/true, false, false, true, true));
    assert(rt.last_c_pad == 32);
    assert(rt.stats.a1_graph_prologue_consumed == 1);
    for (int i = 0; i < 20; ++i) {
        assert(rt.slab.commit_slots[i] == s20[static_cast<size_t>(i)]);
        assert(rt.slab.commit_rows[i] == r20[static_cast<size_t>(i)]);
        assert(rt.slab.commit_pos[i] == p20[static_cast<size_t>(i)]);
    }
    for (int i = 20; i < 32; ++i) {
        assert(rt.slab.commit_slots[i] == -1);
        assert(rt.slab.commit_rows[i] == r20[0]);
        assert(rt.slab.commit_pos[i] == 0);
    }

    // 3. Partial slot reset before draft: compacts valid rows and selects smaller bucket (16).
    rt.defer_verify_commit(s20, r20, p20);
    rt.reset_slot(0); // removes 5 rows (rows 0..4), leaving 15 valid rows starting at row 5
    assert(rt.pending_batch_win_commit);
    assert(rt.draft_step(/*fix_on=*/true, false, false, true, true));
    assert(rt.last_c_pad == 16);
    assert(rt.slab.commit_rows[0] == 5);
    assert(rt.slab.commit_rows[15] == 5); // padded row uses first valid row (5), never stale row 0
    assert(rt.slab.commit_slots[15] == -1);
    assert(rt.stats.a1_graph_prologue_consumed == 2);

    // 4. Full invalidation via slot resets clears pending_batch_win_commit cleanly.
    rt.defer_verify_commit({2, 2}, {7, 8}, {50, 51});
    rt.reset_slot(2);
    assert(!rt.pending_batch_win_commit);
    assert(rt.stats.a1_invalidated_before_flush == 1);

    // 5. Cache miss during draft flushes safely before miss repair.
    rt.defer_verify_commit(s20, r20, p20);
    assert(rt.draft_step(/*fix_on=*/true, false, /*has_miss=*/true, true, true));
    assert(rt.last_c_pad == 0);
    assert(rt.stats.a1_flushed_on_miss == 1);

    // 6. Non-P17F / M_d > 128 and fallback non-graph draft flush safely.
    rt.defer_verify_commit(s20, r20, p20);
    assert(rt.draft_step(/*fix_on=*/true, false, false, true, /*p17f_coalesced_meta=*/false));
    assert(rt.stats.a1_flushed_non_prologue == 1);

    rt.defer_verify_commit(s20, r20, p20);
    assert(rt.draft_step(/*fix_on=*/true, false, false, /*full_graph_path=*/false, false));
    assert(rt.stats.a1_flushed_non_prologue == 2);

    // 7. Intervening forward/checkpoint/restore/resume/slice MUST still flush via has_pending_dspark_seed().
    rt.defer_verify_commit(s20, r20, p20);
    assert(rt.has_pending_dspark_seed());
    rt.outside_draft_barrier();
    assert(!rt.has_pending_dspark_seed());
    assert(rt.stats.a1_flushed_outside_draft == 1);

    // 8. C1 queueing rejects pending_batch_win_commit even with fix ON.
    rt.defer_verify_commit({0}, {0}, {10});
    assert(!rt.draft_step(/*fix_on=*/true, /*queueing=*/true, false, true, true));
    rt.outside_draft_barrier();
    assert(rt.stats.a1_flushed_outside_draft == 2);

    // 9. P0-3: Failed graph launch / sync invalidates affected slot windows and does not count consumed.
    const uint64_t consumed_before = rt.stats.a1_graph_prologue_consumed;
    rt.defer_verify_commit({1, 3}, {2, 4}, {77, 88});
    assert(rt.win_last_pos[1] == 77 && rt.win_last_pos[3] == 88);
    assert(!rt.draft_step(/*fix_on=*/true, false, false, true, true, /*fail_launch_or_sync=*/true));
    assert(!rt.pending_batch_win_commit);
    assert(rt.win_last_pos[1] == -1 && rt.win_valid_count[1] == 0);
    assert(rt.win_last_pos[3] == -1 && rt.win_valid_count[3] == 0);
    assert(rt.stats.a1_graph_prologue_consumed == consumed_before);

    // 10. P0-A: Eager flush (miss or non-prologue) followed by async sync/fault failure invalidates inflight slots.
    rt.defer_verify_commit({4, 5}, {1, 2}, {120, 121});
    assert(rt.win_last_pos[4] == 120 && rt.win_last_pos[5] == 121);
    assert(!rt.draft_step(/*fix_on=*/true, false, /*has_miss=*/true, true, true, /*fail_launch_or_sync=*/true));
    assert(rt.win_last_pos[4] == -1 && rt.win_valid_count[4] == 0);
    assert(rt.win_last_pos[5] == -1 && rt.win_valid_count[5] == 0);
    assert(rt.stats.a1_inflight_invalidated_on_err >= 1);

    // 11. P1-B: Disabling win_kv before flush invalidates previously advertised positions.
    rt.defer_verify_commit({6}, {3}, {200});
    assert(rt.win_last_pos[6] == 200);
    rt.win_kv_enabled = false;
    rt.outside_draft_barrier();
    assert(!rt.pending_batch_win_commit);
    assert(rt.win_last_pos[6] == -1 && rt.win_valid_count[6] == 0);
    rt.win_kv_enabled = true;

    // 12. P1-2: Mixed prefill + batch_prefill + batch_win_commit drains without recursion in exact order,
    // and failure in batch_prefill invalidates pending batch_win_commit slots.
    rt.flush_order.clear();
    rt.defer_verify_commit({2}, {1}, {99});
    rt.pending_dspark_seed = true;
    rt.pending_batch_seed = true;
    assert(rt.draft_step(/*fix_on=*/true, false, false, true, true));
    assert((rt.flush_order == std::vector<int>{1, 2, 3}));

    rt.defer_verify_commit({7}, {2}, {300});
    rt.pending_batch_seed = true;
    assert(!rt.flush_all(BatchWinFlushReason::OutsideDraft, /*fail_batch_seed=*/true));
    assert(!rt.pending_batch_win_commit);
    assert(rt.win_last_pos[7] == -1 && rt.win_valid_count[7] == 0);

    // 12b. Tail invalidation beyond kSwaWindow (128) entries clears slot beyond index 128.
    {
        std::vector<int32_t> long_slots(kSwaWindow + 5, 0);
        long_slots[kSwaWindow + 3] = 19;
        rt.win_last_pos[19] = 42;
        rt.win_valid_count[19] = 10;
        rt.inflight_mask[0] |= (1ULL << 19);
        rt.invalidate_slots(long_slots.data(), static_cast<int>(long_slots.size()));
        assert(rt.win_last_pos[19] == -1 && rt.win_valid_count[19] == 0);
        assert((rt.inflight_mask[0] & (1ULL << 19)) == 0ULL);
    }

    // 12c. Partial and full truncation of deferred rows + reset clearing inflight bit.
    {
        rt.defer_verify_commit({8, 8, 9}, {0, 1, 2}, {50, 51, 70});
        rt.inflight_mask[0] |= (1ULL << 8);
        rt.truncate_slot(8, 51); // drops pos 51, keeps pos 50 and slot 9 pos 70
        assert(rt.pending_batch_win_commit);
        assert(rt.slots[0] == 8 && rt.slots[1] == -1 && rt.slots[2] == 9);
        assert(rt.win_last_pos[8] == 50);
        assert(rt.draft_step(/*fix_on=*/true, false, false, true, true));
        assert(rt.last_c_pad == 8);
        assert(rt.slab.commit_slots[0] == 8 && rt.slab.commit_slots[1] == 9 && rt.slab.commit_slots[2] == -1);

        // Full truncation of the only pending slot retires deferred commit cleanly.
        rt.defer_verify_commit({10, 10}, {0, 1}, {100, 101});
        rt.inflight_mask[0] |= (1ULL << 10);
        rt.truncate_slot(10, 100); // drops both 100 and 101
        assert(!rt.pending_batch_win_commit);
        rt.reset_slot(10);
        assert((rt.inflight_mask[0] & (1ULL << 10)) == 0ULL);
    }

    // 13. Exact conservation invariant across every deferred commit request.
    assert(!rt.pending_batch_win_commit);
    assert(rt.stats.a1_deferred_commits_requested == rt.stats.a1_total_resolved());
}

void test_a1_startup_agreement_digest() {
    const uint64_t base = 0x123456789ABCDEF0ULL;
    // Admission pre-flush protocol bump: patched binaries fail closed against pre-v7 peers.
    static_assert(ds41::prefix_resume::kResumeProtoVersion >= 7ULL,
                  "admission pre-flush vote requires kResumeProtoVersion >= 7");
    assert(ds41::prefix_resume::startup_proto_tag(0, false, false) == 0ULL);
    assert(ds41::prefix_resume::startup_proto_tag(0, false, true) != 0ULL);
    assert(((ds41::prefix_resume::startup_proto_tag(0, false, true) >> 8) & 0xFFULL) ==
           ds41::prefix_resume::kResumeProtoVersion);

    // Unconditional DS41_DEFER_DSPARK_SEED, DS41_DSPARK_FAST_P17F, and runtime collective agreement:
    assert(fold_defer_dspark_seed_agreement(base, true) == base);
    assert(fold_defer_dspark_seed_agreement(base, false) != base);
    assert(fold_dspark_fast_p17f_agreement(base, true) == base);
    assert(fold_dspark_fast_p17f_agreement(base, false) != base);
    assert(fold_dspark_fast_p17f_agreement(base, false) != fold_defer_dspark_seed_agreement(base, false));

    RuntimeCollectiveAgreeConfig rc_ref{};
    const uint64_t rc_d = fold_runtime_collective_agreement(base, rc_ref);
    auto check_rc_flip = [&](auto mutator) {
        RuntimeCollectiveAgreeConfig c = rc_ref;
        mutator(c);
        assert(fold_runtime_collective_agreement(base, c) != rc_d);
    };
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.defer_dspark_seed_on = false; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.p17f_fast_on = false; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.early_work_effective_mask = 0x1u; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.early_work_effective_mask = 0x2u; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.early_work_effective_mask = 0x10u; }); // DS41_DSPARK_PREP_FAST
    {
        // Local L2 prefetch hints (bits 4 & 8) must NOT break startup agreement!
        RuntimeCollectiveAgreeConfig c_pf = rc_ref;
        c_pf.early_work_effective_mask = 0xCu; // bits 4 | 8 only -> same collective bits (0)
        assert(fold_runtime_collective_agreement(base, c_pf) == rc_d);
        RuntimeCollectiveAgreeConfig c3 = rc_ref;
        RuntimeCollectiveAgreeConfig c7 = rc_ref;
        c3.early_work_effective_mask = 0x3u;
        c7.early_work_effective_mask = 0x7u;
        assert(fold_runtime_collective_agreement(base, c3) == fold_runtime_collective_agreement(base, c7));
    }
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.graph_engram_split_on = true; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.graph_ring_argmax_on = false; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.cuda_graph_on = false; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.dspark_graph_on = false; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.dspark_ring_graph_on = false; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.dspark_mtp2_demand_prune_on = false; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.dspark_mk_int8_tristate = 0; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.dspark_mk_int8_tristate = 1; });
    {
        RuntimeCollectiveAgreeConfig c0 = rc_ref;
        RuntimeCollectiveAgreeConfig c1 = rc_ref;
        c0.dspark_mk_int8_tristate = 0;
        c1.dspark_mk_int8_tristate = 1;
        assert(fold_runtime_collective_agreement(base, c0) != fold_runtime_collective_agreement(base, c1));
    }
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.dspark_mk_int8_ready = true; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.dspark_direct_mr_on = false; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.dspark_dense_fp4_want = true; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.dspark_dense_fp4_ready = true; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.tc_decode_gemv_on = false; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.decode_fused_on = false; });
    check_rc_flip([](RuntimeCollectiveAgreeConfig& c) { c.c16_short_blk = 2; });

    // Default OFF: digest is strictly unchanged regardless of other fields.
    A1StartupAgreementConfig off_cfg{};
    off_cfg.prologue_commit_fix_on = false;
    off_cfg.p17f_fast_on = true;
    off_cfg.dspark_ring_graph_on = true;
    off_cfg.early_work_effective_mask = 0xFu;
    off_cfg.c16_short_blk = 2;
    assert(fold_a1_startup_agreement(base, off_cfg) == base);

    // Enabled ON: EVERY effective policy field mutates the startup digest fail-closed.
    A1StartupAgreementConfig ref{};
    ref.prologue_commit_fix_on = true;
    ref.p17f_fast_on = true;
    ref.dspark_ring_graph_on = true;
    ref.dspark_graph_on = true;
    ref.tc_decode_gemv_on = true;
    ref.dspark_win_kv_on = true;
    ref.shard_main_proj_on = true;
    ref.dspark_dense_fp4_want = false;
    ref.dspark_dense_fp4_ready = false;
    ref.defer_dspark_seed_on = true;
    ref.dspark_mtp2_demand_prune_on = true;
    ref.graph_ring_argmax_on = true;
    ref.early_work_effective_mask = 0x7u;
    ref.c16_short_blk = 0;
    const uint64_t ref_d = fold_a1_startup_agreement(base, ref);
    assert(ref_d != base);

    auto check_flip = [&](auto mutator) {
        A1StartupAgreementConfig c = ref;
        mutator(c);
        assert(fold_a1_startup_agreement(base, c) != ref_d);
    };
    check_flip([](A1StartupAgreementConfig& c) { c.p17f_fast_on = false; });
    check_flip([](A1StartupAgreementConfig& c) { c.dspark_ring_graph_on = false; });
    check_flip([](A1StartupAgreementConfig& c) { c.dspark_graph_on = false; });
    check_flip([](A1StartupAgreementConfig& c) { c.tc_decode_gemv_on = false; });
    check_flip([](A1StartupAgreementConfig& c) { c.dspark_win_kv_on = false; });
    check_flip([](A1StartupAgreementConfig& c) { c.shard_main_proj_on = false; });
    check_flip([](A1StartupAgreementConfig& c) { c.dspark_dense_fp4_want = true; });
    check_flip([](A1StartupAgreementConfig& c) { c.dspark_dense_fp4_ready = true; });
    check_flip([](A1StartupAgreementConfig& c) { c.defer_dspark_seed_on = false; });
    check_flip([](A1StartupAgreementConfig& c) { c.dspark_mtp2_demand_prune_on = false; });
    check_flip([](A1StartupAgreementConfig& c) { c.graph_ring_argmax_on = false; });
    check_flip([](A1StartupAgreementConfig& c) { c.early_work_effective_mask = 0x1u; });
    check_flip([](A1StartupAgreementConfig& c) { c.early_work_effective_mask = 0x2u; });
    check_flip([](A1StartupAgreementConfig& c) { c.early_work_effective_mask = 0x17u; }); // DS41_DSPARK_PREP_FAST
    {
        // Local L2 prefetch hint bits (4 | 8) must NOT break A1 startup agreement!
        A1StartupAgreementConfig c3 = ref;
        A1StartupAgreementConfig c7 = ref;
        c3.early_work_effective_mask = 0x3u;
        c7.early_work_effective_mask = 0x7u;
        assert(fold_a1_startup_agreement(base, c3) == fold_a1_startup_agreement(base, c7));
    }
    check_flip([](A1StartupAgreementConfig& c) { c.c16_short_blk = 2; });
}

void test_p1_graph_key_prologue_shard_main() {
    ds41::runtime::DsparkFullGraphKey k0{};
    k0.B = 16;
    k0.K = 4;
    k0.blk = 5;
    k0.commit_bucket = 64;
    k0.p17f_fast = 1u;
    k0.p20a_flags = 0xFFu;
    k0.prologue_shard_main = 0u;

    ds41::runtime::DsparkFullGraphKey k1 = k0;
    k1.prologue_shard_main = 1u;

    ds41::runtime::DsparkFullGraphKeyHash hasher{};
    assert(!(k0 == k1));
    assert(hasher(k0) != hasher(k1));

    // Multibit fields must occupy disjoint lanes (no overlap between use_int8=2 / use_int4=1
    // or save_logits=2 / has_conf=1).
    ds41::runtime::DsparkFullGraphKey k_int8_2 = k0;
    k_int8_2.use_int8 = 2u;
    ds41::runtime::DsparkFullGraphKey k_int4_1 = k0;
    k_int4_1.use_int4 = 1u;
    assert(!(k_int8_2 == k_int4_1));
    assert(hasher(k_int8_2) != hasher(k_int4_1));

    ds41::runtime::DsparkFullGraphKey k_trace = k0;
    k_trace.save_logits = 2u;
    ds41::runtime::DsparkFullGraphKey k_conf = k0;
    k_conf.has_conf = 1u;
    assert(!(k_trace == k_conf));
    assert(hasher(k_trace) != hasher(k_conf));
}

// Host bit-exact simulator of Ds41KvPool snapshot state (legacy per-slot vs batched A3).
struct SimKvSnapshotBuffers {
    int max_slots = 0;
    int num_layers = 0;
    std::vector<uint16_t> win_ring;          // [max_slots, num_layers, 128, 512]
    std::vector<uint16_t> snap_ring;         // [max_slots, num_layers, 9, 512]
    std::vector<uint32_t> carry_ckv_bits;    // [max_slots, 3, 512]
    std::vector<uint32_t> carry_cscore_bits; // [max_slots, 3, 512]
    std::vector<int32_t> carry_pos;          // [max_slots, 3]
    std::vector<uint32_t> snap_carry_ckv_bits;
    std::vector<uint32_t> snap_carry_cscore_bits;
    std::vector<int32_t> snap_carry_pos;
    std::vector<int32_t> slot_snap_base;     // [max_slots]
    std::vector<int32_t> spec_even_pos;      // [max_slots, 3, kMaxSpecEvenSlots]
    std::vector<int> slot_seq_len;
    std::vector<uint8_t> slot_snap_valid;
    std::vector<int> slot_snap_base_pos;
    std::vector<int> slot_snap_k;
    int active_spec_snapshots = 0;

    void init(int slots, int layers) {
        max_slots = slots;
        num_layers = layers;
        const size_t win_sz = static_cast<size_t>(slots) * layers * kSwaWindow * kHeadDim;
        const size_t snap_sz = static_cast<size_t>(slots) * layers * kv_layout::kMaxSpecSnapRing * kHeadDim;
        const size_t carry_sz = static_cast<size_t>(slots) * 3u * kHeadDim;
        win_ring.resize(win_sz);
        snap_ring.assign(snap_sz, 0xBEEFu);
        carry_ckv_bits.resize(carry_sz);
        carry_cscore_bits.resize(carry_sz);
        carry_pos.resize(static_cast<size_t>(slots) * 3u);
        snap_carry_ckv_bits.assign(carry_sz, 0xCAFEBABEu);
        snap_carry_cscore_bits.assign(carry_sz, 0xDEADBEEFu);
        snap_carry_pos.assign(static_cast<size_t>(slots) * 3u, 777);
        slot_snap_base.assign(static_cast<size_t>(slots), -99);
        spec_even_pos.assign(static_cast<size_t>(slots) * 3u * kv_layout::kMaxSpecEvenSlots, 12345);
        slot_seq_len.resize(static_cast<size_t>(slots));
        slot_snap_valid.assign(static_cast<size_t>(slots), 0u);
        slot_snap_base_pos.assign(static_cast<size_t>(slots), -1);
        slot_snap_k.assign(static_cast<size_t>(slots), 0);
        active_spec_snapshots = 0;

        // Deterministic synthetic pattern including wraparound lengths, -0.0f, and NaN bit payloads.
        for (int s = 0; s < slots; ++s) {
            slot_seq_len[static_cast<size_t>(s)] = (s % 3 == 0) ? (125 + (s % 7)) : (s * 17 + 3);
            for (int src = 0; src < 3; ++src) {
                carry_pos[static_cast<size_t>(s) * 3u + static_cast<size_t>(src)] = s * 10 + src - 1;
            }
        }
        for (size_t i = 0; i < win_sz; ++i) {
            win_ring[i] = static_cast<uint16_t>((i * 2654435761u) >> 16);
        }
        for (size_t i = 0; i < carry_sz; ++i) {
            if ((i & 31u) == 0u) {
                carry_ckv_bits[i] = 0x80000000u; // -0.0f
                carry_cscore_bits[i] = 0x7FC12345u ^ static_cast<uint32_t>(i & 0xFFFFu); // quiet NaN payload
            } else {
                carry_ckv_bits[i] = static_cast<uint32_t>(0x3F800000u + (i * 1315423911u));
                carry_cscore_bits[i] = static_cast<uint32_t>(0xBF800000u + (i * 2654435761u));
            }
        }
    }

    bool run_legacy_loop(const int32_t* slot_ids, const int32_t* ks, int count) {
        for (int b = 0; b < count; ++b) {
            const int slot_id = slot_ids[b];
            const int max_draft_k = ks[b];
            if (slot_id < 0 || slot_id >= max_slots || max_draft_k < 0 || max_draft_k > kv_layout::kMaxCopyK) {
                return false;
            }
            const int base_pos = slot_seq_len[static_cast<size_t>(slot_id)];
            const int snap_cnt = std::min(kv_layout::kMaxSpecSnapRing, max_draft_k + 1);
            for (int layer = 0; layer < num_layers; ++layer) {
                for (int j = 0; j < snap_cnt; ++j) {
                    const int ring_slot = (base_pos + j) & (kSwaWindow - 1);
                    const size_t src = (((static_cast<size_t>(slot_id) * num_layers + layer) * kSwaWindow) +
                                        static_cast<size_t>(ring_slot)) * kHeadDim;
                    const size_t dst = (((static_cast<size_t>(slot_id) * num_layers + layer) *
                                         kv_layout::kMaxSpecSnapRing) + static_cast<size_t>(j)) * kHeadDim;
                    std::memcpy(snap_ring.data() + dst, win_ring.data() + src, kHeadDim * sizeof(uint16_t));
                }
            }
            const size_t carry_off = static_cast<size_t>(slot_id) * 3u * kHeadDim;
            std::memcpy(snap_carry_ckv_bits.data() + carry_off, carry_ckv_bits.data() + carry_off,
                        3u * kHeadDim * sizeof(uint32_t));
            std::memcpy(snap_carry_cscore_bits.data() + carry_off, carry_cscore_bits.data() + carry_off,
                        3u * kHeadDim * sizeof(uint32_t));
            std::memcpy(snap_carry_pos.data() + static_cast<size_t>(slot_id) * 3u,
                        carry_pos.data() + static_cast<size_t>(slot_id) * 3u, 3u * sizeof(int32_t));
            slot_snap_base[static_cast<size_t>(slot_id)] = base_pos;
            std::memset(spec_even_pos.data() + static_cast<size_t>(slot_id) * 3u * kv_layout::kMaxSpecEvenSlots,
                        0xFF, 3u * kv_layout::kMaxSpecEvenSlots * sizeof(int32_t));
            if (!slot_snap_valid[static_cast<size_t>(slot_id)]) {
                slot_snap_valid[static_cast<size_t>(slot_id)] = 1u;
                ++active_spec_snapshots;
            }
            slot_snap_base_pos[static_cast<size_t>(slot_id)] = base_pos;
            slot_snap_k[static_cast<size_t>(slot_id)] = max_draft_k;
        }
        return true;
    }

    bool run_batched_a3(const int32_t* slot_ids, const int32_t* ks, int count, int fail_at_chunk = -1) {
        if (count == 0) return true;
        if (count < 0 || !slot_ids || !ks) return false;
        SpecSnapshotSlotPlan fixed_plan[128];
        std::vector<SpecSnapshotSlotPlan> dyn_plan;
        const SpecSnapshotSlotPlan* plan_ptr = nullptr;
        int plan_count = 0;
        if (max_slots <= 128) {
            if (!pack_spec_snapshot_plan_fixed(slot_ids, ks, count, max_slots, slot_seq_len.data(),
                                               fixed_plan, 128, plan_count)) {
                return false;
            }
            plan_ptr = fixed_plan;
        } else {
            if (!build_spec_snapshot_plan(slot_ids, ks, count, max_slots, slot_seq_len.data(), dyn_plan)) {
                return false;
            }
            plan_ptr = dyn_plan.data();
            plan_count = static_cast<int>(dyn_plan.size());
        }
        int chunk_idx = 0;
        for (int off = 0; off < plan_count; off += kMaxBatchSnapSlots, ++chunk_idx) {
            const SpecSnapshotBatchMeta meta = pack_spec_snapshot_chunk(plan_ptr, off, plan_count);
            if (chunk_idx == fail_at_chunk) return false;
            // Execute exact CTA grid dim3(num_layers + 1, meta.count) x 256 threads
            // mirroring rt_kv_spec_snapshot_batch_kernel (src/runtime/18_dspark_kernels.cuh:203-254)
            // with 16-byte (uint4-equivalent) lane-by-lane indexing.
            for (int blk_y = 0; blk_y < meta.count; ++blk_y) {
                const auto item = meta.items[blk_y];
                for (int blk_x = 0; blk_x <= num_layers; ++blk_x) {
                    if (blk_x < num_layers) {
                        const int layer = blk_x;
                        const size_t src_layer_base =
                            (static_cast<size_t>(item.slot_id) * static_cast<size_t>(num_layers) +
                             static_cast<size_t>(layer)) * static_cast<size_t>(kSwaWindow);
                        const size_t dst_layer_base =
                            (static_cast<size_t>(item.slot_id) * static_cast<size_t>(num_layers) +
                             static_cast<size_t>(layer)) * static_cast<size_t>(kv_layout::kMaxSpecSnapRing);
                        for (int tid = 0; tid < 256; ++tid) {
                            const int grp = tid >> 6;   // 0..3
                            const int lane = tid & 63;  // 0..63 (64 * 16B = 1024B = 512 BF16)
                            for (int j = grp; j < item.snap_cnt; j += 4) {
                                const int ring_slot = (item.base_pos + j) & (kSwaWindow - 1);
                                const size_t src = (src_layer_base + static_cast<size_t>(ring_slot)) * kHeadDim +
                                                   static_cast<size_t>(lane) * 8u;
                                const size_t dst = (dst_layer_base + static_cast<size_t>(j)) * kHeadDim +
                                                   static_cast<size_t>(lane) * 8u;
                                std::memcpy(snap_ring.data() + dst, win_ring.data() + src, 16u);
                            }
                        }
                    } else {
                        constexpr int kCarryVec4 = (3 * kHeadDim) / 4; // 384 x 16B = 6144B
                        const size_t carry_slot_vec4 =
                            static_cast<size_t>(item.slot_id) * static_cast<size_t>(kCarryVec4);
                        constexpr int kEvenPosSlots = 3 * kv_layout::kMaxSpecEvenSlots;
                        for (int tid = 0; tid < 256; ++tid) {
                            for (int i = tid; i < kCarryVec4; i += 256) {
                                const size_t elem_off = (carry_slot_vec4 + static_cast<size_t>(i)) * 4u;
                                std::memcpy(snap_carry_ckv_bits.data() + elem_off,
                                            carry_ckv_bits.data() + elem_off, 16u);
                                std::memcpy(snap_carry_cscore_bits.data() + elem_off,
                                            carry_cscore_bits.data() + elem_off, 16u);
                            }
                            if (tid < 3) {
                                const size_t pos_idx =
                                    static_cast<size_t>(item.slot_id) * 3u + static_cast<size_t>(tid);
                                snap_carry_pos[pos_idx] = carry_pos[pos_idx];
                            }
                            if (tid == 0) {
                                slot_snap_base[static_cast<size_t>(item.slot_id)] = item.base_pos;
                            }
                            if (tid < kEvenPosSlots) {
                                spec_even_pos[static_cast<size_t>(item.slot_id) * static_cast<size_t>(kEvenPosSlots) +
                                              static_cast<size_t>(tid)] = -1;
                            }
                        }
                    }
                }
            }
            // Mirrors P1-3 per-chunk host publication right after each chunk launch succeeds.
            for (int i = 0; i < meta.count; ++i) {
                const auto& p = plan_ptr[off + i];
                if (!slot_snap_valid[static_cast<size_t>(p.slot_id)]) {
                    slot_snap_valid[static_cast<size_t>(p.slot_id)] = 1u;
                    ++active_spec_snapshots;
                }
                slot_snap_base_pos[static_cast<size_t>(p.slot_id)] = p.base_pos;
                slot_snap_k[static_cast<size_t>(p.slot_id)] = p.last_k;
            }
        }
        return true;
    }

    bool equals(const SimKvSnapshotBuffers& o) const {
        return snap_ring == o.snap_ring &&
               snap_carry_ckv_bits == o.snap_carry_ckv_bits &&
               snap_carry_cscore_bits == o.snap_carry_cscore_bits &&
               snap_carry_pos == o.snap_carry_pos &&
               slot_snap_base == o.slot_snap_base &&
               spec_even_pos == o.spec_even_pos &&
               slot_snap_valid == o.slot_snap_valid &&
               slot_snap_base_pos == o.slot_snap_base_pos &&
               slot_snap_k == o.slot_snap_k &&
               active_spec_snapshots == o.active_spec_snapshots;
    }
};

void test_solo_prep() {
    unsetenv("DS41_KV_SOLO_PREP");
    assert(!env_kv_solo_prep());
    for (const char* v : {"", "0", "1", "2", "1x"}) {
        setenv("DS41_KV_SOLO_PREP", v, 1);
        for (size_t n : {0u, 1u, 2u}) for (bool batch : {false, true}) for (int world : {1, 2, 3, 4}) for (bool one : {false, true}) {
            assert(solo_prep(env_kv_solo_prep(), world, batch, n, one) ==
                   (std::strcmp(v, "1") == 0 && world == 4 && batch && n == 1u && one));
        }
    }
    unsetenv("DS41_KV_SOLO_PREP");
    const std::vector<int32_t> rows{5, 5, 5, 9, 7}; // slot 5 with the forks 9 and 7
    const int32_t forks[] = {9, 7};
    assert(rows_of_one_chat(rows.data(), 5, 5, forks, 2) && rows_of_one_chat(rows.data(), 3, 5, forks, 0));
    assert(!rows_of_one_chat(rows.data(), 5, 5, forks, 1)); // slot 7 is another chat
    assert(!rows_of_one_chat(rows.data(), 4, 5, forks, 0) && !rows_of_one_chat(rows.data(), 1, 6, forks, 2));

    const int32_t slot = 1;
    for (int32_t k = 1; k <= kv_layout::kMaxCopyK; ++k) {
        SimKvSnapshotBuffers ref{};
        ref.init(3, 2);
        ref.slot_seq_len[slot] = 262143;
        auto got = ref;
        assert(ref.run_legacy_loop(&slot, &k, 1));
        assert(got.run_batched_a3(&slot, &k, 1));
        assert(ref.equals(got));
        auto& last = got.snap_ring[((slot + 1) * 2 * kv_layout::kMaxSpecSnapRing -
                                   kv_layout::kMaxSpecSnapRing + k + 1) * kHeadDim - 1];
        last ^= 1;
        assert(!ref.equals(got));
        last ^= 1;
        got.spec_even_pos[(slot + 1) * 3 * kv_layout::kMaxSpecEvenSlots - 1] = 0;
        assert(!ref.equals(got));
    }

    int pages = 0;
    for (int ratio : kKvCompressRatios) {
        const auto p = kv_layout::kv_fork_pages(127, 135, ratio, kv_layout::kv_pages_for_entries(127 / ratio));
        assert(p.copy_tail);
        pages += p.needed - p.shared;
    }
    assert(pages == 8);
    for (bool packed : {false, true}) {
        constexpr int n = 2 * kNumKvSources;
        std::vector<uint16_t> kv(n * 64 * kHeadDim), idx(n * 64 * kIndexHeadDim);
        std::vector<uint8_t> fp4(n * 64 * kKvEntryBytes);
        std::vector<longctx::PackedIndexPage> keys(n);
        uint32_t carry[6]{};
        ForkCopies plan;
        auto add = [&](void* dst, const void* src, size_t bytes) { return plan.add(dst, src, bytes); };
        assert(!add(carry, carry + 3, 3));
        for (int i = 0; i < 3; ++i) assert(add(carry + i, carry + 3 + i, 4));
        for (int s = 0; s < kNumKvSources; ++s) {
            assert(kv_layout::kv_copy_page(packed ? nullptr : kv.data(), fp4.data(),
                packed ? nullptr : idx.data(), keys.data(), s + kNumKvSources, s, add));
        }
        assert(plan.count == (packed ? 11 : 19));
        if (!packed) assert(!add(carry, carry + 3, 4));
        auto valid = [&]() {
            size_t bytes = 0;
            for (int i = 3; i < plan.count; ++i) bytes += 4 * plan.spans[i].words;
            return bytes == kNumKvSources * 64u * (288 + 68 + (packed ? 0 : 2 * (512 + 128)));
        };
        assert(valid());
        --plan.spans[plan.count - 1].words;
        assert(!valid());
    }
}

void test_a3_bit_exact_equivalence_and_edge_cases() {
    // 1. Test C = 1, 2, 4, 8, 16, 32, 64 against legacy per-slot loop.
    const int batches[] = {1, 2, 4, 8, 16, 32, 64};
    for (int B : batches) {
        SimKvSnapshotBuffers legacy{};
        SimKvSnapshotBuffers batched{};
        legacy.init(64, 4);
        batched.init(64, 4);
        std::vector<int32_t> slots(static_cast<size_t>(B));
        std::vector<int32_t> ks(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
            slots[static_cast<size_t>(i)] = (i * 7) % 64;
            ks[static_cast<size_t>(i)] = i % (kv_layout::kMaxCopyK + 1); // covers every K
        }
        assert(legacy.run_legacy_loop(slots.data(), ks.data(), B));
        assert(batched.run_batched_a3(slots.data(), ks.data(), B));
        assert(legacy.equals(batched));
    }

    // 2. Test duplicate slot deduplication (keeps max snap_cnt for ring & last_k for host).
    {
        SimKvSnapshotBuffers legacy{};
        SimKvSnapshotBuffers batched{};
        legacy.init(16, 3);
        batched.init(16, 3);
        const std::vector<int32_t> slots = {3, 0, 3, 7, 0};
        const std::vector<int32_t> ks    = {8, 2, 3, 5, 6};
        assert(legacy.run_legacy_loop(slots.data(), ks.data(), static_cast<int>(slots.size())));
        assert(batched.run_batched_a3(slots.data(), ks.data(), static_cast<int>(slots.size())));
        assert(legacy.equals(batched));
        assert(batched.active_spec_snapshots == 3);
        assert(batched.slot_snap_k[3] == 3);
        assert(batched.slot_snap_k[0] == 6);
        assert(batched.slot_snap_k[7] == 5);
    }

    // 3. Test multi-chunk (> kMaxBatchSnapSlots = 64) and dynamic plan path (max_slots > 128).
    {
        SimKvSnapshotBuffers legacy{};
        SimKvSnapshotBuffers batched{};
        legacy.init(140, 2);
        batched.init(140, 2);
        std::vector<int32_t> slots(100);
        std::vector<int32_t> ks(100);
        for (int i = 0; i < 100; ++i) {
            slots[static_cast<size_t>(i)] = i + 20;
            ks[static_cast<size_t>(i)] = (i * 3) % (kv_layout::kMaxCopyK + 1);
        }
        assert(legacy.run_legacy_loop(slots.data(), ks.data(), 100));
        assert(batched.run_batched_a3(slots.data(), ks.data(), 100));
        assert(legacy.equals(batched));
        assert(batched.active_spec_snapshots == 100);
    }

    // 4. Fail-closed atomic validation: invalid entry at end leaves ZERO host/device mutation.
    {
        SimKvSnapshotBuffers before{};
        SimKvSnapshotBuffers attempt{};
        before.init(16, 2);
        attempt.init(16, 2);

        const int32_t bad_slot_ids[3] = {0, 1, 16};
        const int32_t ok_ks[3]        = {4, 4, 4};
        assert(!attempt.run_batched_a3(bad_slot_ids, ok_ks, 3));
        assert(attempt.equals(before));

        const int32_t ok_slot_ids[3] = {0, 1, 2};
        const int32_t bad_ks[3]      = {4, 4, kv_layout::kMaxCopyK + 1};
        assert(!attempt.run_batched_a3(ok_slot_ids, bad_ks, 3));
        assert(attempt.equals(before));

        const int32_t neg_ks[2] = {4, -1};
        assert(!attempt.run_batched_a3(ok_slot_ids, neg_ks, 2));
        assert(attempt.equals(before));

        assert(!attempt.run_batched_a3(nullptr, ok_ks, 1));
        assert(!attempt.run_batched_a3(ok_slot_ids, nullptr, 1));
        assert(!attempt.run_batched_a3(ok_slot_ids, ok_ks, -1));
        assert(attempt.run_batched_a3(nullptr, nullptr, 0));
        assert(attempt.equals(before));

        // Single-chunk launch failure (<= 64 slots) is 100% atomic: 0 host/device mutations.
        assert(!attempt.run_batched_a3(ok_slot_ids, ok_ks, 3, /*fail_at_chunk=*/0));
        assert(attempt.equals(before));
    }

    // 5. P1-3: Per-chunk failure consistency on > 64 slots (chunk 0 commits, chunk 1 stays untouched).
    {
        SimKvSnapshotBuffers legacy_first64{};
        SimKvSnapshotBuffers partial{};
        legacy_first64.init(140, 2);
        partial.init(140, 2);
        std::vector<int32_t> slots(100);
        std::vector<int32_t> ks(100);
        for (int i = 0; i < 100; ++i) {
            slots[static_cast<size_t>(i)] = i + 20;
            ks[static_cast<size_t>(i)] = (i * 3) % (kv_layout::kMaxCopyK + 1);
        }
        assert(legacy_first64.run_legacy_loop(slots.data(), ks.data(), kMaxBatchSnapSlots));
        assert(!partial.run_batched_a3(slots.data(), ks.data(), 100, /*fail_at_chunk=*/1));
        assert(legacy_first64.equals(partial));
        assert(partial.active_spec_snapshots == kMaxBatchSnapSlots);
    }
}

} // namespace

int main() {
    test_flag_defaults_and_overrides();
    test_a1_entry_truth_table();
    test_a1_lifecycle_and_conservation();
    test_a1_startup_agreement_digest();
    test_p1_graph_key_prologue_shard_main();
    test_solo_prep();
    test_a3_bit_exact_equivalence_and_edge_cases();
    std::printf("PASS: test_multislot_sync_a1_a3_host (A1 flags/lifecycle/startup-agree + A3 batch-snapshot 0-ULP)\n");
    return 0;
}
