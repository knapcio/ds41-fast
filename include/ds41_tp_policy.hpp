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
#include "ds41_tp_layout.hpp"

#include <string>

namespace ds41::tp {

struct TpCapabilities {
    int world_size     = 1;
    int inter_per_rank = 0; // routed-expert width of the loaded pack. 0: an even split of the 2304 columns
};

// X(field, runs, name in the boot log, no commas). `runs` may use `four` (four ranks), `two` (two ranks),
// `even` (two or four ranks), `ring` (two, three or four) and `width` (expert columns per rank).
// Three ranks use sharded_mhc only with DS41_TP3_RANK2_BALANCE=1.
#define DS41_TP_FEATURES(X)                                                                                          \
    /* four ranks, three and two */                                                                                  \
    X(sp_prefill,         ring,                                         "sequence-parallel prefill")                 \
    X(split_prefill,      ring && prefill_moe::has_tile_kernels(width), "ping-pong and paired 32K prefill")          \
    X(sparse_engram,      ring,                                         "sparse Engram exchange")                    \
    X(w1w3_pipe,          prefill_moe::has_tile_kernels(width),         "W1W3 pipe")                                 \
    X(gpu_ring,           ring,                                         "GPU ring collectives and graph capture")    \
    X(direct_mr,          ring,                                         "Direct-MR decode")                          \
    X(fused_mhc_epilogue, ring,                                         "AllReduce fused with the mHC epilogue")     \
    X(mhc_behind_ar,      ring,                                         "mHC projection behind the AllReduce")       \
    X(sharded_mhc,        ring,                                         "sharded attention mHC")                     \
    X(gpu_merge,          ring,                                         "candidate merge on the GPU")                \
    X(lpt_moe,            moe_w2::lpt_width(width),                     "LPT MoE")                                   \
    X(dspark_fast_moe,    moe_w2::dspark_width(width),                  "fast DSpark MoE")                           \
    X(sharded_qkv,        ring,                                         "sharded QKV projection")                    \
    X(sharded_engram,     ring,                                         "sharded Engram projection")                 \
    X(sharded_main_proj,  ring,                                         "sharded DSpark projection")                 \
    X(sharded_indexer,    ring,                                         "sharded CSA2 indexer")                      \
    X(lmhead_g16,         ring,                                         "4-bit LM head")                             \
    X(sampled_tree,       ring,                                         "routing-aware draft trees")                 \
    X(rdma_ctrl,          ring,                                         "RDMA control messages")                     \
    X(l20_ckpt,           ring,                                         "layer 20 checkpoints")                      \
    X(vision_roce_bcast,  ring,                                         "RDMA vision broadcast")                     \
    /* even world sizes (four and two): equal head and group shares */                                               \
    X(even_sp_a2a,        even,                                         "prefill all-to-all with equal shares")      \
    X(c1_t1,              even,                                         "tree policies of one stream at T=1")             \
    /* four ranks only: the boot log of three/two ranks lists these */                                               \
    X(wormhole,           four,                                         "wormhole waves")                            \
    X(shortlist_1ag,      four,                                         "one-round draft head exchange")             \
    X(compact_engram,     four,                                         "compact Engram gather in decode")           \
    X(cyclic4_tail,       four,                                         "Cyclic-4 prefill tail")                     \
    X(prefill_indexer,    four,                                         "sharded CSA2 indexer in prefill")           \
    X(cqsp64_gather,      four,                                         "CQSP-64 from packs with sharded attention") \
    X(joint_w2,           four,                                         "one W2 for both halves and CDFP16")         \
    X(vision_tp,          four,                                         "TP4 vision")

struct TpFeaturePolicy {
#define DS41_TP_FIELD(field, runs, name) bool field = false;
    DS41_TP_FEATURES(DS41_TP_FIELD)
#undef DS41_TP_FIELD

    // Any projection that reads only this rank's rows and gathers the rest.
    constexpr bool sharded_reads() const noexcept { return sharded_qkv || sharded_engram || sharded_main_proj; }
};

constexpr TpFeaturePolicy tp_feature_policy(TpCapabilities c) noexcept {
    [[maybe_unused]] const bool four  = c.world_size == 4;
    [[maybe_unused]] const bool two   = c.world_size == 2;
    [[maybe_unused]] const bool even  = four || two;
    [[maybe_unused]] const bool ring  = ds41::tp::ring_world(c.world_size);
    [[maybe_unused]] const int  width = c.inter_per_rank > 0 ? c.inter_per_rank
                                                             : kMoeInterSize / (c.world_size > 0 ? c.world_size : 1);
    TpFeaturePolicy p{};
#define DS41_TP_SET(field, runs, name) p.field = (runs);
    DS41_TP_FEATURES(DS41_TP_SET)
#undef DS41_TP_SET
    return p;
}
constexpr TpFeaturePolicy tp_feature_policy(int world_size) noexcept { return tp_feature_policy(TpCapabilities{world_size, 0}); }

// Most rows of an attention output whose wo_b kernel writes its partial sums straight into the ring's send slot.
// Above, a separate kernel copies them. Four ranks send larger outputs in wormhole waves and keep the old limit.
constexpr int wo_b_direct_mr_max_rows(int world_size) noexcept { return (world_size == 3 || world_size == 2) ? 64 : 32; }

constexpr int num_features_off(const TpFeaturePolicy& p) noexcept {
    int n = 0;
#define DS41_TP_COUNT(field, runs, name) n += p.field ? 0 : 1;
    DS41_TP_FEATURES(DS41_TP_COUNT)
#undef DS41_TP_COUNT
    return n;
}
// Four ranks are the reference: nothing may be off there.
static_assert(num_features_off(tp_feature_policy(4)) == 0);
// Two ranks (width 1152) enable split_prefill, w1w3_pipe, lpt_moe, dspark_fast_moe, even_sp_a2a,
// and c1_t1; only the 8 four-rank-only features remain off.
static_assert(tp_feature_policy(2).split_prefill && tp_feature_policy(2).w1w3_pipe &&
              tp_feature_policy(2).lpt_moe && tp_feature_policy(2).dspark_fast_moe &&
              tp_feature_policy(2).c1_t1 && num_features_off(tp_feature_policy(2)) == 8);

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
