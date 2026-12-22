#pragma once
// Host-only half of the prefill X-ray profiler (ds41_pp_profile.cuh): the environment switch, the
// stage list and the wait/comm classification, kept free of CUDA so host tests can check them.

#include <algorithm>
#include <cstdlib>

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
    kWinCommit,
    kWoa,
    kWob,
    kMhcRouter,
    kWaitMoeAgA,
    kUnpackShA,
    kWaitMoeAgB,
    kUnpackShCsrB,
    kLocalB,
    kSharedW1W3,
    kHoistSharedW2,
    kCsrHist,
    kCsrScan,
    kCsrScatter,
    kW1W3,
    kW2Tiles,
    kW2WaitPrevRs,
    kW2WaitTx0,
    kW2WaitTxN,
    kW2WaitCredit,
    kW2Shared,
    kW2Routed,
    kW2Signal,
    kW2Staged,
    kW2Codec,
    kDiscard,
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
        case Stage::kLayerWall:       return "layer_wall";
        case Stage::kEngram:          return "engram";
        case Stage::kWaitPrevW2:      return "WAIT_prev_w2rs";
        case Stage::kMhcPre:          return "mhc_pre";
        case Stage::kQkvPack:         return "qkv_pack";
        case Stage::kWaitKvAg:        return "WAIT_kv_ag";
        case Stage::kWqb:             return "wq_b_rope";
        case Stage::kCompKv:          return "comp_kv";
        case Stage::kIndexer:         return "indexer";
        case Stage::kFlash:           return "flash_attn";
        case Stage::kWinCommit:       return "win_commit";
        case Stage::kWoa:             return "wo_a";
        case Stage::kWob:             return "wo_b_c4";
        case Stage::kMhcRouter:       return "mhc_router";
        case Stage::kWaitMoeAgA:      return "WAIT_moe_ag_A";
        case Stage::kUnpackShA:       return "unpack_sh_A";
        case Stage::kWaitMoeAgB:      return "WAIT_moe_ag_B";
        case Stage::kUnpackShCsrB:    return "unpack_csr_B";
        case Stage::kLocalB:          return "shared_w1w3_Bloc";
        case Stage::kSharedW1W3:      return "shared_w1w3";
        case Stage::kHoistSharedW2:   return "hoist_shared_w2";
        case Stage::kCsrHist:         return "csr_hist";
        case Stage::kCsrScan:         return "csr_scan";
        case Stage::kCsrScatter:      return "csr_scatter";
        case Stage::kW1W3:            return "routed_w1w3";
        case Stage::kW2Tiles:         return "w2_tiles";
        case Stage::kW2WaitPrevRs:    return "WAIT_w2_prev_rs";
        case Stage::kW2WaitTx0:       return "WAIT_w2_tx0";
        case Stage::kW2WaitTxN:       return "WAIT_w2_txN";
        case Stage::kW2WaitCredit:    return "WAIT_w2_credit";
        case Stage::kW2Shared:        return "shared_w2";
        case Stage::kW2Routed:        return "routed_w2";
        case Stage::kW2Signal:        return "w2_signal_tx";
        case Stage::kW2Staged:        return "staged_w2";
        case Stage::kW2Codec:         return "cdfp16_w2";
        case Stage::kDiscard:         return "discard_l2";
        case Stage::kFinalPost:       return "final_post";
        case Stage::kCommKvAg:        return "COMM_kv_ag";
        case Stage::kCommWoA2a:       return "COMM_wo_a2a";
        case Stage::kCommMoeAg:       return "COMM_moe_ag";
        case Stage::kCommW2Rs:        return "COMM_w2_rs";
        case Stage::kCount:           return "count";
    }
    return "unknown";
}

// Compute-stream time spent blocked on another stream or on a ring credit.
inline constexpr bool is_wait_stage(Stage s) noexcept {
    switch (s) {
        case Stage::kWaitPrevW2:
        case Stage::kWaitKvAg:
        case Stage::kWaitMoeAgA:
        case Stage::kWaitMoeAgB:
        case Stage::kW2WaitPrevRs:
        case Stage::kW2WaitTx0:
        case Stage::kW2WaitTxN:
        case Stage::kW2WaitCredit:
            return true;
        default:
            return false;
    }
}

// Comm-stream spans overlap the compute stream, so they are never added to the layer wall.
inline constexpr bool is_comm_stage(Stage s) noexcept {
    return static_cast<int>(s) >= static_cast<int>(Stage::kCommKvAg) && s != Stage::kCount;
}

// Microbatch a span belongs to on the paired-32K path (0=A1, 1=B1, 2=A2, 3=B2), or -1 when it
// covers the whole pair.
inline constexpr int kNumMicrobatches = 4;

inline int profile_level_from_str(const char* v) noexcept {
    if (!v || v[0] == '\0') return 0;
    return std::max(0, std::atoi(v));
}

// `DS41_PROFILE_PREFILL` and `DS41_PP_PROFILE` are the same switch; the higher level wins.
inline int env_pp_profile_level() noexcept {
    return std::max(profile_level_from_str(std::getenv("DS41_PP_PROFILE")),
                    profile_level_from_str(std::getenv("DS41_PROFILE_PREFILL")));
}

} // namespace ds41::pp_prof
