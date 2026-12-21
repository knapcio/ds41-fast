#pragma once
// ============================================================================
// include/ds41_pp_profile.cuh — Pass 16M Zero-Perturbation Async cudaEvent
//   X-Ray Profiler for `forward_prefill_pingpong_range` (`DS41_PP_PROFILE=1`)
//
// Design:
//   - 0.00 ms overhead when `DS41_PP_PROFILE` is unset or `0` (not even a
//     single cudaEvent is allocated or recorded).
//   - `3` adds one timeline line per layer: every span as stage@start+duration, in us from
//     the first span, with `c:` marking comm-stream spans. Gaps between spans are the
//     unaccounted time.
//   - When `DS41_PP_PROFILE=1` (summary) or `2` (summary + per-layer):
//     records non-blocking `cudaEventRecord` pairs on `stream_` and
//     `comm_stream_` with ZERO mid-loop `cudaStreamSynchronize`, preserving
//     exact dual-stream overlap and measuring every compute op, collective,
//     and exposed `cudaStreamWaitEvent` stall to microsecond precision.
// ============================================================================

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace ds41::pp_prof {

enum class Stage : int {
    kLayerWall = 0,
    kEngram,
    kWaitPrevW2,
    kMhcPre,
    kQkvPack,
    kWaitKvAg,
    kWqb,
    kCompKv,
    kIndexer,
    kFlash,
    kWoa,
    kWob,
    kMhcRouter,
    kWaitMoeAgA,
    kUnpackShA,
    kWaitMoeAgB,
    kUnpackShCsrB,
    kLocalB,
    kW1W3,
    kW2WaitTx0,
    kW2WaitTxN,
    kW2Shared,
    kW2Routed,
    kW2Staged,
    kW2Codec,
    kFinalPost,
    // Comm-stream durations (measured on comm_stream_, overlapped with compute!)
    kCommKvAg,
    kCommWoA2a,
    kCommMoeAg,
    kCommW2Rs,
    kCount
};

inline constexpr int kNumStages = static_cast<int>(Stage::kCount);

inline const char* stage_name(Stage s) noexcept {
    switch (s) {
        case Stage::kLayerWall:    return "layer_wall";
        case Stage::kEngram:       return "engram";
        case Stage::kWaitPrevW2:   return "WAIT_prev_w2rs";
        case Stage::kMhcPre:       return "mhc_pre";
        case Stage::kQkvPack:      return "qkv_pack";
        case Stage::kWaitKvAg:     return "WAIT_kv_ag";
        case Stage::kWqb:          return "wq_b_rope";
        case Stage::kCompKv:       return "comp_kv";
        case Stage::kIndexer:      return "indexer";
        case Stage::kFlash:        return "flash_attn";
        case Stage::kWoa:          return "wo_a";
        case Stage::kWob:          return "wo_b_c4";
        case Stage::kMhcRouter:    return "mhc_router";
        case Stage::kWaitMoeAgA:   return "WAIT_moe_ag_A";
        case Stage::kUnpackShA:    return "unpack_sh_A";
        case Stage::kWaitMoeAgB:   return "WAIT_moe_ag_B";
        case Stage::kUnpackShCsrB: return "unpack_csr_B";
        case Stage::kLocalB:       return "shared_w1w3_Bloc";
        case Stage::kW1W3:         return "routed_w1w3";
        case Stage::kW2WaitTx0:    return "WAIT_w2_tx0";
        case Stage::kW2WaitTxN:    return "WAIT_w2_txN";
        case Stage::kW2Shared:     return "shared_w2";
        case Stage::kW2Routed:     return "routed_w2";
        case Stage::kW2Staged:     return "staged_w2";
        case Stage::kW2Codec:      return "cdfp16_w2";
        case Stage::kFinalPost:    return "final_post";
        case Stage::kCommKvAg:     return "COMM_kv_ag";
        case Stage::kCommWoA2a:    return "COMM_wo_a2a";
        case Stage::kCommMoeAg:    return "COMM_moe_ag";
        case Stage::kCommW2Rs:     return "COMM_w2_rs";
        case Stage::kCount:        return "count";
    }
    return "unknown";
}

inline int env_pp_profile_level() noexcept {
    const char* v = std::getenv("DS41_PP_PROFILE");
    if (!v || v[0] == '\0') return 0;
    return std::atoi(v);
}

struct GateTelemetry {
    int  rank               = 0;
    int  start_layer        = 0;
    int  end_layer          = 0;
    int  M                  = 0;
    int  Ma                 = 0;
    int  Mb                 = 0;
    int  mode_id            = 0;
    bool is_mode2           = false;
    bool is_hybrid_16k      = false;
    bool use_mhc_p13e       = false;
    bool use_skip_h4b       = false;
    bool use_direct_moe_ag  = false;
    bool use_w2_p13e        = false;
    bool w2_dmr_enabled     = false;
    bool w2_dmr_used        = false;
    int  w2_dmr_bands       = 0;
    int  w2_dmr_sub_nt      = 0;
    int  w2_dmr_sm_res      = 0;
    bool w2_dmr_discard     = false;
    const char* m1_direct = "unused";
    size_t m1_cap = 0;
    int p24d_sized_layers = 0;
    int split_scan_layers = 0;
    int p24d_scan_layers = 0;
    int p24d_ws_layers = 0;
    int p24d_stack_layers = 0;
    int packed_layers = 0;
    int staged_p24a_layers = 0;
    int resw2_layers = 0;
    int w2_one_fence_bands = 0; // split W2 launches on one-fence P24A
    int  p24d_layers         = 0;
    int  p24a_layers         = 0;
    int  p24a_fused_layers   = 0;
    int  m1_p16b_layers      = 0;
    bool p16a_w1w3_used     = false;
    bool cqsp64_phys_cache  = false;
    bool wob_c4_used        = false;
    int  wob_p2_mode        = -1;
    int  cqsp64_layers      = 0;
    int  swa_boundary_ag_calls = 0;
    int  strided_idx_calls  = 0;
    int  fallback_w2_calls  = 0;
};

class RangeProfiler {
public:
    struct Span {
        int         layer;
        Stage       stage;
        cudaEvent_t ev0;
        cudaEvent_t ev1;
    };

    explicit RangeProfiler(int level) : level_(level) {
        if (level_ > 0) {
            spans_.reserve(2048);
            pool_.reserve(4096);
        }
    }

    ~RangeProfiler() {
        for (cudaEvent_t ev : pool_) {
            if (ev != nullptr) (void)cudaEventDestroy(ev);
        }
    }

    RangeProfiler(const RangeProfiler&) = delete;
    RangeProfiler& operator=(const RangeProfiler&) = delete;

    bool active() const noexcept { return level_ > 0; }
    int  level()  const noexcept { return level_; }

    GateTelemetry& gates() noexcept { return gates_; }

    int begin(int layer, Stage stage, cudaStream_t stream) {
        if (level_ <= 0) return -1;
        cudaEvent_t e0 = alloc_event();
        cudaEvent_t e1 = alloc_event();
        if (!e0 || !e1) return -1;
        (void)cudaEventRecord(e0, stream);
        const int id = static_cast<int>(spans_.size());
        spans_.push_back(Span{layer, stage, e0, e1});
        return id;
    }

    void end(int span_id, cudaStream_t stream) {
        if (level_ <= 0 || span_id < 0 || span_id >= static_cast<int>(spans_.size())) return;
        (void)cudaEventRecord(spans_[static_cast<size_t>(span_id)].ev1, stream);
    }

    void finalize_and_report(cudaStream_t compute_stream, cudaStream_t comm_stream) {
        if (level_ <= 0 || spans_.empty()) return;
        (void)cudaStreamSynchronize(compute_stream);
        if (comm_stream && comm_stream != compute_stream) {
            (void)cudaStreamSynchronize(comm_stream);
        }

        const int n_layers = std::max(1, gates_.end_layer - gates_.start_layer);
        std::array<double, kNumStages> tot_ms{};
        std::array<int, kNumStages>    cnt{};
        std::vector<std::array<double, kNumStages>> per_layer(static_cast<size_t>(n_layers));

        for (const Span& sp : spans_) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, sp.ev0, sp.ev1) == cudaSuccess) {
                const int si = static_cast<int>(sp.stage);
                tot_ms[static_cast<size_t>(si)] += static_cast<double>(ms);
                cnt[static_cast<size_t>(si)] += 1;
                const int li = sp.layer - gates_.start_layer;
                if (li >= 0 && li < n_layers) {
                    per_layer[static_cast<size_t>(li)][static_cast<size_t>(si)] += static_cast<double>(ms);
                }
            }
        }

        const auto g = gates_;
        const double inv_l = 1.0 / static_cast<double>(n_layers);
        const double wall_tot = tot_ms[static_cast<size_t>(Stage::kLayerWall)];
        const double wall_per_l = wall_tot * inv_l;

        double compute_sum = 0.0;
        double wait_sum = 0.0;
        for (int si = 1; si < static_cast<int>(Stage::kCommKvAg); ++si) {
            const Stage st = static_cast<Stage>(si);
            const double v = tot_ms[static_cast<size_t>(si)];
            if (st == Stage::kWaitPrevW2 || st == Stage::kWaitKvAg ||
                st == Stage::kWaitMoeAgA || st == Stage::kWaitMoeAgB ||
                st == Stage::kW2WaitTx0  || st == Stage::kW2WaitTxN) {
                wait_sum += v;
            } else {
                compute_sum += v;
            }
        }

        std::fprintf(stderr,
            "\n[ds41_pp_xray] rank=%d L=%d..%d (%dL) M=%d (Ma=%d Mb=%d) mode=%d (m2=%d h16=%d) | "
            "cqsp64=%d/%d p16a_w1w3=%d dmr_en=%d dmr_used=%d (bands=%d sub=%d smres=%d disc=%d fb=%d) "
            "p24d_layers=%d p24a_layers=%d p24a_fused=%d m1_p16b=%d "
            "m1_direct=%s cap_bytes=%zu staged_p24a=%d packed=%d p24d_scan=%d p24d_ws=%d p24d_stack=%d "
            "skip_h4b=%d dir_ag=%d phys_cache=%d wob_c4=%d(p2=%d) sidx=%d swa_bnd=%d p24d_sized=%d split_scan=%d resw2_layers=%d w2_one_fence_bands=%d\n",
            g.rank, g.start_layer, g.end_layer - 1, n_layers, g.M, g.Ma, g.Mb,
            g.mode_id, int(g.is_mode2), int(g.is_hybrid_16k),
            g.cqsp64_layers, n_layers, int(g.p16a_w1w3_used),
            int(g.w2_dmr_enabled), int(g.w2_dmr_used), g.w2_dmr_bands, g.w2_dmr_sub_nt,
            g.w2_dmr_sm_res, int(g.w2_dmr_discard), g.fallback_w2_calls,
            g.p24d_layers, g.p24a_layers, g.p24a_fused_layers, g.m1_p16b_layers,
            g.m1_direct, g.m1_cap, g.staged_p24a_layers, g.packed_layers, g.p24d_scan_layers,
            g.p24d_ws_layers, g.p24d_stack_layers,
            int(g.use_skip_h4b), int(g.use_direct_moe_ag), int(g.cqsp64_phys_cache),
            int(g.wob_c4_used), g.wob_p2_mode, g.strided_idx_calls, g.swa_boundary_ag_calls,
            g.p24d_sized_layers, g.split_scan_layers, g.resw2_layers,
            g.w2_one_fence_bands);
        std::fprintf(stderr,
            "[ds41_pp_xray] TOTAL wall=%.2f ms (%.3f ms/L, %.0f tok/s) | "
            "compute_sum=%.2f ms (%.3f ms/L) | exposed_wait=%.2f ms (%.3f ms/L) | unaccounted=%.2f ms (%.3f ms/L)\n",
            wall_tot, wall_per_l,
            (wall_tot > 0.0) ? (static_cast<double>(g.M) * 1000.0 / wall_tot) : 0.0,
            compute_sum, compute_sum * inv_l,
            wait_sum, wait_sum * inv_l,
            wall_tot - compute_sum - wait_sum, (wall_tot - compute_sum - wait_sum) * inv_l);
        std::fprintf(stderr, "  %-16s | %9s | %8s | %6s | %6s\n", "Stage", "Total(ms)", "ms/L", "%Wall", "Calls");
        std::fprintf(stderr, "  -----------------+-----------+----------+--------+-------\n");
        for (int si = 1; si < kNumStages; ++si) {
            if (cnt[static_cast<size_t>(si)] == 0) continue;
            const double v = tot_ms[static_cast<size_t>(si)];
            const double pct = (wall_tot > 0.0) ? (100.0 * v / wall_tot) : 0.0;
            std::fprintf(stderr, "  %-16s | %9.2f | %8.3f | %5.1f%% | %6d\n",
                stage_name(static_cast<Stage>(si)), v, v * inv_l, pct, cnt[static_cast<size_t>(si)]);
        }

        if (level_ >= 2) {
            std::fprintf(stderr,
                "  Per-layer (ms): L  |  wall  |  mhc   |  qkv  | wqb+fa | woa+b | comp+idx | w1w3  | shW2  | rW2   | WAIT  | C_w2rs\n");
            for (int li = 0; li < n_layers; ++li) {
                const auto& a = per_layer[static_cast<size_t>(li)];
                const double mhc = a[static_cast<size_t>(Stage::kMhcPre)] + a[static_cast<size_t>(Stage::kMhcRouter)];
                const double wfa = a[static_cast<size_t>(Stage::kWqb)] + a[static_cast<size_t>(Stage::kFlash)];
                const double wob = a[static_cast<size_t>(Stage::kWoa)] + a[static_cast<size_t>(Stage::kWob)];
                const double cix = a[static_cast<size_t>(Stage::kCompKv)] + a[static_cast<size_t>(Stage::kIndexer)];
                const double wt  = a[static_cast<size_t>(Stage::kWaitPrevW2)] + a[static_cast<size_t>(Stage::kWaitKvAg)] +
                                   a[static_cast<size_t>(Stage::kWaitMoeAgA)] + a[static_cast<size_t>(Stage::kWaitMoeAgB)] +
                                   a[static_cast<size_t>(Stage::kW2WaitTx0)] + a[static_cast<size_t>(Stage::kW2WaitTxN)];
                std::fprintf(stderr,
                    "                 L%02d | %6.2f | %6.2f | %5.2f | %6.2f | %5.2f | %8.2f | %5.2f | %5.2f | %5.2f | %5.2f | %6.2f\n",
                    g.start_layer + li,
                    a[static_cast<size_t>(Stage::kLayerWall)],
                    mhc, a[static_cast<size_t>(Stage::kQkvPack)], wfa, wob, cix,
                    a[static_cast<size_t>(Stage::kW1W3)],
                    a[static_cast<size_t>(Stage::kW2Shared)],
                    a[static_cast<size_t>(Stage::kW2Routed)] +
                        a[static_cast<size_t>(Stage::kW2Staged)] + a[static_cast<size_t>(Stage::kW2Codec)],
                    wt,
                    a[static_cast<size_t>(Stage::kCommW2Rs)]);
            }
        }
        if (level_ >= 3) {
            for (int li = 0; li < n_layers; ++li) {
                std::fprintf(stderr, "[ds41_pp_tl] rank=%d M=%d L=%d", g.rank, g.M, g.start_layer + li);
                for (const Span& sp : spans_) {
                    if (sp.layer != g.start_layer + li) continue;
                    float at = 0.0f, dur = 0.0f;
                    if (cudaEventElapsedTime(&at, spans_[0].ev0, sp.ev0) != cudaSuccess ||
                        cudaEventElapsedTime(&dur, sp.ev0, sp.ev1) != cudaSuccess) continue;
                    std::fprintf(stderr, " %s%s@%.0f+%.0f", sp.stage >= Stage::kCommKvAg ? "c:" : "",
                                 stage_name(sp.stage), at * 1000.0f, dur * 1000.0f);
                }
                std::fprintf(stderr, "\n");
            }
        }
        std::fflush(stderr);
    }

private:
    cudaEvent_t alloc_event() {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreate(&ev) != cudaSuccess) return nullptr;
        pool_.push_back(ev);
        return ev;
    }

    int               level_ = 0;
    GateTelemetry     gates_{};
    std::vector<Span> spans_;
    std::vector<cudaEvent_t> pool_;
};

struct ScopeGuard {
    RangeProfiler* prof = nullptr;
    cudaStream_t   stream = nullptr;
    int            id = -1;

    ScopeGuard(RangeProfiler& p, int layer, Stage st, cudaStream_t s) noexcept
        : prof(p.active() ? &p : nullptr), stream(s) {
        if (prof) id = prof->begin(layer, st, s);
    }
    ~ScopeGuard() noexcept {
        if (prof && id >= 0) prof->end(id, stream);
    }
    void stop() noexcept {
        if (prof && id >= 0) {
            prof->end(id, stream);
            id = -1;
        }
    }
};

} // namespace ds41::pp_prof
