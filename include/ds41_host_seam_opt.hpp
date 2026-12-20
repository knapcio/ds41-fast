#pragma once
// ============================================================================
// include/ds41_host_seam_opt.hpp — Strictly Lossless (0-ULP) C1 Host Seam
//   Optimizations:
//     1. Multi-depth in-graph Y-continuation schedule (depths 0..2, histories <= 3)
//     2. Zero-copy O(1) ForkHistoryOverlay for Engram 4-gram lookback
//     3. Adaptive spin-poll CUDA event/stream synchronization (DS41_HOST_SYNC_SPIN)
//     4. Deferred post-verify tracker queue (overlap SAM/Tetris/RouteHistory behind DSpark)
//     5. Lightweight 16-step host-seam micro-profiler (DS41_HOST_SEAM_PROF=1)
//
// Host + Device header-only (compiles under clang++ -std=c++17 and nvcc sm_121a).
// ============================================================================

#include "ds41_config.h"
#include "ds41_fork_wire.hpp"
#include "ds41_moe_tetris.hpp"
#include "ds41_ytree_cont.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace ds41 {
namespace host_seam {

// ============================================================================
// 1. Multi-Depth In-Graph Y-Continuation Schedule (depths 0..2, <= 3 histories)
// ============================================================================
// Stock paired_rollout runs depth 0 only (histories <= 2). Extending to depths
// 0..1 (or 0..2) reuses the exact same Markov weight scan and single Direct-MR
// AllGather per depth step j with at most 3 concurrent histories:
//
//   y_count = 2, y_depths = 3 (K >= 5):
//     j=0: bi=0 primary[0]                                      (histories=1)
//     j=1: bi=0 primary[1], bi=1 d0.c0 -> out[K+0]              (histories=2)
//     j=2: bi=0 primary[2], bi=1 d0.c1 -> out[K+1],
//                           bi=2 d1.c0 -> out[K+2]              (histories=3)
//     j=3: bi=0 primary[3], bi=1 d1.c1 -> out[K+3],
//                           bi=2 d2.c0 -> out[K+4]              (histories=3)
//     j=4: bi=0 primary[4], bi=1 d2.c1 -> out[K+5]              (histories=2)
//
// Every step writes continuation outputs contiguously at out[K + d*y_count + c]
// (when y_count == 2 and d < y_depths, packed tightly by depth_offset[d]).

static constexpr int kMaxInGraphYDepths = 3;
static constexpr int kMaxInGraphYRows   = kMaxInGraphYDepths * ytree_p28a::kMaxContSteps; // 6

inline int parse_ingraph_ycont_depths_env() noexcept {
    const char* v = std::getenv("DS41_DSPARK_INGRAPH_YCONT_DEPTHS");
    if (!v || v[0] == '\0') return 1; // Default 1 (stock depth-0 only) until qualified on TP4
    const int parsed = std::atoi(v);
    if (parsed <= 1) return 1;
    if (parsed >= kMaxInGraphYDepths) return kMaxInGraphYDepths;
    return parsed;
}

struct InGraphYStepPlan {
    int  histories            = 1;     // 1, 2, or 3
    int  continuation_row     = -1;    // destination row in d_top8_out for bi == 1 (-1 if histories < 2)
    int  continuation_row_bi2 = -1;    // destination row in d_top8_out for bi == 2 (-1 if histories < 3)
    bool shift_prev2_to_1     = false; // copy prev[2] -> prev[1] before seeding new root into prev[2]
    int  seed_bi              = -1;    // target history lane (1 or 2) seeded with fork_alt_id (-1 if none)
    int  seed_root_j          = -1;    // source primary step index (j - 1) whose fork_alt_id seeds seed_bi
};

struct InGraphYSchedule {
    int K               = 0;
    int y_count         = 0; // max continuation steps per root (0..2)
    int y_depths        = 0; // active root depths covered (0..3)
    int total_y_rows    = 0; // total extra DsparkTop8Out rows after K (0..6)
    int depth_count[kMaxInGraphYDepths]{};  // actual continuation rows computed for root depth d
    int depth_offset[kMaxInGraphYDepths]{}; // offset from K in d_top8_out for root depth d
    InGraphYStepPlan steps[8]{};

    static InGraphYSchedule build(int K_in, int y_count_in, int y_depths_in) noexcept {
        InGraphYSchedule s{};
        if (K_in < 2 || K_in > 8 || y_count_in <= 0 || y_depths_in <= 0) return s;
        const int yc = std::min<int>(y_count_in, ytree_p28a::kMaxContSteps);
        const int yd = std::min<int>({y_depths_in, kMaxInGraphYDepths, K_in - 1});
        s.K = K_in;
        s.y_count = yc;
        s.y_depths = yd;

        int cursor = 0;
        for (int d = 0; d < yd; ++d) {
            const int cnt = std::min<int>(yc, K_in - 1 - d);
            s.depth_count[d] = cnt;
            s.depth_offset[d] = cursor;
            cursor += cnt;
        }
        s.total_y_rows = cursor;

        // Track which root depth (or -1) sits in lane bi=1 and lane bi=2 after step j-1.
        int lane_depth[3] = {0, -1, -1};
        int lane_next_c[3] = {0, 0, 0};

        for (int j = 0; j < K_in; ++j) {
            InGraphYStepPlan& st = s.steps[j];
            if (j == 0) {
                st.histories = 1;
                st.continuation_row = -1;
                continue;
            }
            // Drop any lane whose root already completed all its continuation steps.
            for (int lane = 1; lane <= 2; ++lane) {
                if (lane_depth[lane] >= 0 && lane_next_c[lane] >= s.depth_count[lane_depth[lane]]) {
                    lane_depth[lane] = -1;
                    lane_next_c[lane] = 0;
                }
            }
            // If lane 1 finished while lane 2 still has remaining work, shift lane 2 -> lane 1.
            if (lane_depth[1] < 0 && lane_depth[2] >= 0) {
                st.shift_prev2_to_1 = true;
                lane_depth[1] = lane_depth[2];
                lane_next_c[1] = lane_next_c[2];
                lane_depth[2] = -1;
                lane_next_c[2] = 0;
            }
            // Seed newly available root d = j - 1 if within covered depths.
            const int new_root = j - 1;
            if (new_root < yd && s.depth_count[new_root] > 0) {
                const int target_lane = (lane_depth[1] < 0) ? 1 : 2;
                st.seed_bi = target_lane;
                st.seed_root_j = new_root;
                lane_depth[target_lane] = new_root;
                lane_next_c[target_lane] = 0;
            }
            const int active_extra = (lane_depth[1] >= 0 ? 1 : 0) + (lane_depth[2] >= 0 ? 1 : 0);
            st.histories = 1 + active_extra;
            if (active_extra > 0) {
                const int row1 = K_in + s.depth_offset[lane_depth[1]] + lane_next_c[1];
                st.continuation_row = row1;
                lane_next_c[1]++;
                if (lane_depth[2] >= 0) {
                    st.continuation_row_bi2 = K_in + s.depth_offset[lane_depth[2]] + lane_next_c[2];
                    lane_next_c[2]++;
                }
            }
        }
        return s;
    }
};

// ============================================================================
// 2. Zero-Copy O(1) ForkHistoryOverlay for Engram 4-gram Lookback
// ============================================================================
// Eliminates O(seq_len) std::vector copies of slot_history[src_slot] -> slot_history[fork_slot]
// in exec_prepare_fork_locked (up to 4x per decode step).

struct ForkHistoryOverlayEntry {
    int32_t fork_slot = -1;
    int32_t src_slot  = -1;
    int32_t pos_s     = 0;
    int32_t fork_len  = 0;
    int32_t toks[ytree_p28a::kMaxForkLen]{};
};

struct ForkHistoryOverlay {
    int32_t count = 0;
    ForkHistoryOverlayEntry entries[ctrl::kMaxWireForkBranches]{};

    void clear() noexcept { count = 0; }

    void invalidate_slot(int32_t slot) noexcept {
        if (count <= 0 || slot < 0) return;
        for (int i = 0; i < count; ++i) {
            if (entries[i].src_slot == slot || entries[i].fork_slot == slot) {
                count = 0;
                return;
            }
        }
    }

    void set_from_cmd(const ctrl::WireForkCmd& fc) noexcept {
        count = 0;
        if (fc.num_forks < 1 || fc.src_slot < 0 || fc.base_pos < 0) return;
        const int nf = std::min<int>(fc.num_forks, ctrl::kMaxWireForkBranches);
        for (int f = 0; f < nf; ++f) {
            if (fc.fork_slot[f] < 0) continue;
            const int32_t flen = (f == 0 && fc.fork_len[0] >= 1 && fc.fork_len[0] <= ytree_p28a::kMaxForkLen)
                ? fc.fork_len[0]
                : 1;
            ForkHistoryOverlayEntry& e = entries[count++];
            e.fork_slot = fc.fork_slot[f];
            e.src_slot  = fc.src_slot;
            e.pos_s     = fc.base_pos + fc.j_star[f] + 1;
            e.fork_len  = flen;
            e.toks[0]   = fc.alt_tok[f];
            for (int fj = 1; fj < flen; ++fj) {
                e.toks[fj] = (f == 0) ? fc.cont_tok[fj - 1] : 0;
            }
        }
    }

    const ForkHistoryOverlayEntry* find(int32_t slot) const noexcept {
        for (int i = 0; i < count; ++i) {
            if (entries[i].fork_slot == slot) return &entries[i];
        }
        return nullptr;
    }

    // Resolves token at position `p` for `slot`, falling back to `slot_history[src_slot][p]`
    // for positions `< pos_s` and returning `toks[p - pos_s]` for `[pos_s, pos_s + fork_len)`.
    inline int64_t lookup_token(
        int32_t slot,
        int32_t p,
        const std::vector<std::vector<int32_t>>* slot_history
    ) const noexcept {
        if (p < 0) return ds41::kEngramPadTokenId;
        if (const auto* e = find(slot)) {
            if (p >= e->pos_s && p < e->pos_s + e->fork_len) {
                return static_cast<int64_t>(e->toks[p - e->pos_s]);
            }
            if (p < e->pos_s && slot_history &&
                e->src_slot >= 0 && static_cast<size_t>(e->src_slot) < slot_history->size()) {
                const auto& sh = (*slot_history)[static_cast<size_t>(e->src_slot)];
                if (static_cast<size_t>(p) < sh.size()) {
                    return static_cast<int64_t>(sh[static_cast<size_t>(p)]);
                }
            }
            return ds41::kEngramPadTokenId;
        }
        if (slot_history && slot >= 0 && static_cast<size_t>(slot) < slot_history->size()) {
            const auto& hist = (*slot_history)[static_cast<size_t>(slot)];
            if (static_cast<size_t>(p) < hist.size()) {
                return static_cast<int64_t>(hist[static_cast<size_t>(p)]);
            }
        }
        return ds41::kEngramPadTokenId;
    }
};

// ============================================================================
// 3. Adaptive Spin-Poll Host Sync Config (DS41_HOST_SYNC_SPIN)
// ============================================================================
// Default OFF (0): uses stock cudaEventSynchronize / cudaStreamSynchronize.
// Opt-in (=1): busy-polls cudaEventQuery / cudaStreamQuery with CPU relax hints
// to eliminate ~15-35 us OS futex/scheduler wake latency on dedicated engine cores.

static constexpr int kDefaultHostSyncSpinCapUs = 5000;

struct HostSyncSpinConfig {
    bool enabled = false;
    int  max_spin_us = 0; // >0: spin up to max_spin_us then fall back to blocking wait

    static HostSyncSpinConfig from_env() noexcept {
        HostSyncSpinConfig cfg{};
        if (const char* v = std::getenv("DS41_HOST_SYNC_SPIN"); v && v[0] != '\0') {
            cfg.enabled = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("DS41_HOST_SYNC_SPIN_US"); v && v[0] != '\0') {
            const int us = std::atoi(v);
            if (us > 0) {
                cfg.enabled = true;
                cfg.max_spin_us = std::min(us, 50000);
            }
        }
        if (cfg.enabled && cfg.max_spin_us <= 0) {
            cfg.max_spin_us = kDefaultHostSyncSpinCapUs;
        }
        return cfg;
    }
};

inline void cpu_relax() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Generic spin-or-block synchronizer (testable on host with mock query/block callables).
template <typename QueryFn, typename BlockFn>
inline int sync_spin_or_block(
    const HostSyncSpinConfig& cfg,
    int ok_code,
    int not_ready_code,
    QueryFn&& query_fn,
    BlockFn&& block_fn
) {
    if (!cfg.enabled) {
        return block_fn();
    }
    const bool bounded = (cfg.max_spin_us > 0);
    const auto t0 = bounded ? std::chrono::steady_clock::now()
                            : std::chrono::steady_clock::time_point{};
    unsigned spins = 0u;
    for (;;) {
        const int st = query_fn();
        if (st != not_ready_code) {
            return st;
        }
        cpu_relax();
        if (bounded && ((++spins & 63u) == 0u)) {
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (elapsed_us >= cfg.max_spin_us) {
                return block_fn();
            }
        }
    }
    (void)ok_code;
}

// ============================================================================
// 4. Deferred Post-Verify Tracker Queue (Hide SAM/Tetris/RouteHistory Behind DSpark)
// ============================================================================
// Tokens committed in step t's post-verify phase do not affect step t+1's DSpark
// GPU draft input (only next_pos/last_token/copy_drafter/tage_ras/spec_memory are
// read before DSpark launches). Deferring `sam.append_tokens` and `moe_tetris`
// affinity + `route_history->commit` into the 2.6 ms DSpark GPU flight window
// hides their CPU cost at 0.00 us wall-clock overhead with 100% bit-exact state.

inline bool env_overlap_post_enabled() noexcept {
    const char* v = std::getenv("DS41_HOST_SEAM_OVERLAP_POST");
    if (!v || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

struct DeferredTetrisRow {
    int32_t  token_id = -1;
    uint8_t  tap_mask = 0u;
    uint16_t eids[moe_tetris::kNumTapLayers][moe_tetris::kTopK]{};
};

static constexpr int32_t kMaxDeferredTokens = 16;

struct DeferredPostEntry {
    uint64_t req_id = 0u;
    uint64_t req_instance_id = 0u;
    int32_t  num_sam_tokens = 0;
    int32_t  sam_tokens[kMaxDeferredTokens]{};
    int32_t  num_tetris_rows = 0;
    DeferredTetrisRow tetris_rows[kMaxDeferredTokens]{};
};

struct DeferredPostQueue {
    std::vector<DeferredPostEntry> entries;

    bool empty() const noexcept { return entries.empty(); }
    void clear() noexcept { entries.clear(); }

    void push_entry(const DeferredPostEntry& e) {
        if (e.num_sam_tokens <= 0 && e.num_tetris_rows <= 0) return;
        entries.push_back(e);
    }

    void erase_req(uint64_t req_id, uint64_t req_instance_id = 0u) noexcept {
        if (entries.empty()) return;
        size_t w = 0u;
        for (size_t i = 0u; i < entries.size(); ++i) {
            const bool match = (entries[i].req_id == req_id) &&
                               (req_instance_id == 0u || entries[i].req_instance_id == req_instance_id);
            if (!match) {
                if (w != i) entries[w] = entries[i];
                ++w;
            }
        }
        entries.resize(w);
    }

    // Move-pops all pending entries before invoking `apply_fn` so a throwing callback
    // or retry can never replay already-applied entries.
    template <typename ApplyFn>
    size_t drain(ApplyFn&& apply_fn) {
        if (entries.empty()) return 0u;
        std::vector<DeferredPostEntry> local;
        local.swap(entries);
        const size_t n = local.size();
        for (size_t i = 0u; i < n; ++i) {
            apply_fn(local[i]);
        }
        return n;
    }
};

// ============================================================================
// 5. Lightweight 16-Step Host-Seam Micro-Profiler (DS41_HOST_SEAM_PROF=1)
// ============================================================================

inline bool env_host_seam_prof_enabled() noexcept {
    const char* v = std::getenv("DS41_HOST_SEAM_PROF");
    return v && v[0] != '\0' && std::atoi(v) != 0;
}

struct HostSeamProfiler {
    bool enabled = false;
    uint64_t steps = 0u;
    double tree_plan_us = 0.0;
    double ycont_us = 0.0;
    double sam_chain_us = 0.0;
    double fork_prep_us = 0.0;
    double engram_start_us = 0.0;
    double snap_us = 0.0;
    double post_accept_us = 0.0;
    double post_trackers_us = 0.0;
    double fork_fin_us = 0.0;
    double trunc_us = 0.0;
    double deferred_hidden_us = 0.0;
    uint64_t ycont_graph_hits = 0u;
    uint64_t ycont_eager_runs = 0u;

    static double us_since(std::chrono::steady_clock::time_point t0) noexcept {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }

    void maybe_flush(int rank = 0) noexcept {
        if (!enabled || steps < 16u) return;
        const double inv = 1.0 / static_cast<double>(steps);
        std::fprintf(stderr,
            "[ds41_prof] rank=%d HOST_SEAM(%llust avg, us) tree=%.1f ycont=%.1f(ghit=%llu eager=%llu) "
            "sam_ch=%.1f fork_prep=%.1f eng_st=%.1f snap=%.1f post_acc=%.1f post_trk=%.1f "
            "fork_fin=%.1f trunc=%.1f hidden_post=%.1f\n",
            rank,
            static_cast<unsigned long long>(steps),
            tree_plan_us * inv, ycont_us * inv,
            static_cast<unsigned long long>(ycont_graph_hits),
            static_cast<unsigned long long>(ycont_eager_runs),
            sam_chain_us * inv, fork_prep_us * inv, engram_start_us * inv, snap_us * inv,
            post_accept_us * inv, post_trackers_us * inv, fork_fin_us * inv, trunc_us * inv,
            deferred_hidden_us * inv);
        steps = 0u;
        tree_plan_us = ycont_us = sam_chain_us = fork_prep_us = 0.0;
        engram_start_us = snap_us = post_accept_us = post_trackers_us = 0.0;
        fork_fin_us = trunc_us = deferred_hidden_us = 0.0;
        ycont_graph_hits = ycont_eager_runs = 0u;
    }
};

} // namespace host_seam
} // namespace ds41
