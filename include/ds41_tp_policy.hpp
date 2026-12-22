#pragma once

// ============================================================================
// ds41_tp_policy.hpp: which features run at which world_size.
//
// DS41_TP_FEATURES is the only table. The runtime gates, the collective hooks, the
// start-up refusals and the three-rank boot log all read it, so the log cannot
// claim something the gates do not do. To port a feature to three ranks, change
// its `runs` column. tests/test_tp3_offsets_host.py rejects new comparisons of the
// world size with a number outside this table.
//
// The table answers "does code for this world size exist". Environment switches,
// buffer sizes and the transport still decide whether the feature is used.
// Four-rank algorithms keep their own `world_size != 4` precondition.
// Host only, no CUDA dependency.
// ============================================================================

#include "ds41_config.h"
#include "ds41_moe_w2_geom.hpp"

#include <string>

namespace ds41::tp {

struct TpCapabilities {
    int world_size     = 1;
    int inter_per_rank = 0; // routed-expert width of the loaded pack. 0: an even split of the 2304 columns
};

// X(field, runs, name in the boot log, no commas). `runs` may use `four` (four ranks) and `width` (expert columns per rank).
#define DS41_TP_FEATURES(X)                                                                                       \
    X(sp_prefill,          four, "sequence-parallel and ping-pong prefill with its Engram grid")                  \
    X(w1w3_pipe,           moe_w2::w1w3_pipe_width(width), "W1W3 pipe")                                           \
    X(gpu_ring,            four, "GPU ring collectives and graph capture")                                        \
    X(direct_mr,           four, "wormhole and Direct-MR decode")                                                 \
    X(fused_mhc_epilogue,  four, "AllReduce fused with the mHC epilogue")                                         \
    X(mhc_behind_ar,       four, "mHC projection behind the AllReduce")                                           \
    X(sharded_mhc,         four, "sharded attention mHC")                                                         \
    X(gpu_merge,           four, "candidate merge on the GPU")                                                     \
    X(shortlist_1ag,       four, "one-round draft head exchange")                                                 \
    X(lpt_moe,             moe_w2::lpt_width(width), "LPT MoE")                                                   \
    X(dspark_fast_moe,     moe_w2::dspark_fast_width(width), "fast DSpark MoE")                                   \
    X(sharded_qkv,         four, "sharded QKV projection")                                                        \
    X(sharded_engram,      four, "sharded Engram projection")                                                     \
    X(sharded_main_proj,   four, "sharded DSpark projection")                                                     \
    X(sharded_indexer,     four, "sharded CSA2 indexer")                                                          \
    X(compact_engram,      four, "compact and background Engram gather")                                           \
    X(lmhead_g16,          four, "4-bit LM head")                                                                 \
    X(sampled_tree,        four, "sampled-tree routing and prose trees")                                          \
    X(l20_ckpt,            four, "layer 20 checkpoints")                                                          \
    X(rdma_ctrl,           four, "RDMA control messages")                                                         \
    X(vision_tp,           four, "TP4 vision")

struct TpFeaturePolicy {
#define DS41_TP_FIELD(field, runs, name) bool field = false;
    DS41_TP_FEATURES(DS41_TP_FIELD)
#undef DS41_TP_FIELD

    // Any projection that reads only this rank's rows and gathers the rest.
    constexpr bool sharded_reads() const noexcept { return sharded_qkv || sharded_engram || sharded_main_proj; }
};

constexpr TpFeaturePolicy tp_feature_policy(TpCapabilities c) noexcept {
    [[maybe_unused]] const bool four  = c.world_size == 4;
    [[maybe_unused]] const int  width = c.inter_per_rank > 0 ? c.inter_per_rank
                                                             : kMoeInterSize / (c.world_size > 0 ? c.world_size : 1);
    TpFeaturePolicy p{};
#define DS41_TP_SET(field, runs, name) p.field = (runs);
    DS41_TP_FEATURES(DS41_TP_SET)
#undef DS41_TP_SET
    return p;
}
constexpr TpFeaturePolicy tp_feature_policy(int world_size) noexcept { return tp_feature_policy(TpCapabilities{world_size, 0}); }

constexpr int num_features_off(const TpFeaturePolicy& p) noexcept {
    int n = 0;
#define DS41_TP_COUNT(field, runs, name) n += p.field ? 0 : 1;
    DS41_TP_FEATURES(DS41_TP_COUNT)
#undef DS41_TP_COUNT
    return n;
}
// Four ranks are the reference: nothing may be off there.
static_assert(num_features_off(tp_feature_policy(4)) == 0);

// Comma-separated names of everything that is off, for the boot log.
inline std::string features_off(const TpFeaturePolicy& p) {
    std::string out;
    auto add = [&out](bool runs, const char* name) {
        if (runs) return;
        if (!out.empty()) out += ", ";
        out += name;
    };
#define DS41_TP_NAME(field, runs, name) add(p.field, name);
    DS41_TP_FEATURES(DS41_TP_NAME)
#undef DS41_TP_NAME
    return out;
}

// An explicit request for a feature that three ranks do not have stops the start. One and two ranks
// ignore the request, as they always did.
constexpr bool request_rejected(bool requested, bool TpFeaturePolicy::* field, int world_size) noexcept {
    return requested && world_size == 3 && !(tp_feature_policy(world_size).*field);
}

} // namespace ds41::tp
