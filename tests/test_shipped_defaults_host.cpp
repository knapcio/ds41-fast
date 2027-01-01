// tests/test_shipped_defaults_host.cpp: the table of shipped defaults.
//
// Every row of kTable says what a production server does when the variable is unset:
//   kOn      a performance or cache feature that ships on
//   kValue   a tuning value that ships with this number
//   kOptIn   a feature that ships off: not qualified on TP4, or a choice with a cost
//   kTest    a test, debug or profiling switch; must be off
//
// Three checks:
//   1. The default itself. Where a parser is visible to a host build, it is called with the
//      variable unset. Where it sits in a CUDA translation unit or in Rust, the source text that
//      sets the default is pinned instead, so that changing it fails here.
//   2. The table in docs/tuning.md ("Shipped defaults") lists the same rows with the same values, and every table row in
//      docs/ has as many cells as its header.
//   3. Every DS41_* variable whose name looks like a test switch is in the table, and
//      scripts/cluster.conf.example sets none of them and switches no kOn feature off.
//
// Run from the repository root.
#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700 // ucontext, for ds41_prefill_slice.hpp
#define _DARWIN_C_SOURCE 1
#endif
#include "ds41_arm64_wfet.hpp"
#include "ds41_block_verify.hpp"
#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_c1_opt_tree.hpp"
#include "ds41_c1_routing_tree.hpp"
#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_ced_tail_rows.hpp"
#include "ds41_conc_unify.hpp"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_decode_ar_overlap.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_decode_fused.cuh"
#include "ds41_decode_evict_first.hpp"
#include "ds41_dspark_head_g16.hpp"
#include "ds41_draft_vocab.hpp"
#include "ds41_dspark_moe_m3_pdl.hpp"
#include "ds41_early_publish.hpp"
#include "ds41_attn_shard_load.hpp"
#include "ds41_dense_one_copy.hpp"
#include "ds41_edit_copy.hpp"
#include "ds41_wide_decode.hpp"
#include "ds41_wide_verify.hpp"
#include "ds41_copy_compete.hpp"
#include "ds41_embed_nvme_cache.hpp"
#include "ds41_first_token.hpp"
#include "ds41_followup_pass.hpp"
#include "ds41_packed_short_prefill.hpp"
#include "ds41_early_work.hpp"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_engram_hot_cache.hpp"
#include "ds41_engram_p32k_double_buf.hpp"
#include "ds41_engram_read_rings.hpp"
#include "ds41_glp.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_hfd_fastweights.hpp"
#include "ds41_hybrid_toprace.hpp"
#include "ds41_kv_layout.hpp"
#include "ds41_kv_vmm.hpp"
#include "ds41_pinned_mlock.hpp"
#include "ds41_l20_ckpt.hpp"
#include "ds41_pre_think_ckpt.hpp"
#include "ds41_l2pf_windows.hpp"
#include "ds41_dspark_wait_l2pf.hpp"
#include "ds41_lmhead_g16_rt.hpp"
#include "ds41_mhc_behind_ar.hpp"
#include "ds41_longctx_decode.hpp"
#include "ds41_page_kinds.hpp"
#include "ds41_offload_step_price.hpp"
#include "ds41_shared_prefill.hpp"
#include "ds41_decode_share.hpp"
#include "ds41_decode_turns.hpp"
#include "ds41_tp1_layer_major.hpp"
#include "ds41_mhc_sharded.hpp"
#include "ds41_wide_csr.cuh"
#include "ds41_multislot_sync.hpp"
#include "ds41_nvme_kv_tier.hpp"
#include "ds41_nvme_router_pred.hpp"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_pp_profile_stages.hpp"
#include "ds41_prefill_ctrl.hpp"
#include "ds41_prefill_pair_run.hpp"
#include "ds41_prefill_dense_persist.hpp"
#include "ds41_ring4_opt.hpp"
#include "ds41_prefill_paired_32k.hpp"
#include "ds41_prefill_w1w3_pipe.cuh"
#include "ds41_prefill_slice.hpp"
#include "ds41_prefill_swa_boundary.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_prefill_w2_reuse_policy.hpp"
#include "ds41_prefix_cancel_park.hpp"
#include "ds41_prefix_image.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_reuse_cost.hpp"
#include "ds41_predraft_compact.hpp"
#include "ds41_profiled_budget.hpp"
#include "ds41_plan_before_draft.hpp"
#include "ds41_ring4_paired_rs.hpp"
#include "ds41_rdma_relaxed_ordering.hpp"
#include "ds41_roce_td_verbs.hpp"
#include "ds41_router_l2_prefetch.hpp"
#include "ds41_scratch_arena.hpp"
#include "ds41_sched.hpp"
#include "ds41_grammar_mask.hpp"
#include "ds41_engram_queue_lookahead.hpp"
#include "ds41_spec.hpp"
#include "ds41_sync_opt.hpp"
#include "ds41_tp2_cold_shield.hpp"
#include "ds41_tp2_cross_layer_lookahead.hpp"
#include "ds41_tp2_dynamic_k.hpp"
#include "ds41_tp2_expert_cache.hpp"
#include "ds41_tp1_drive_cells.hpp"
#include "ds41_tp2_one_w2.hpp"
#include "ds41_prefill_w2_group.hpp"
#include "ds41_tp_policy.hpp"
#include "ds41_tp2_prefill_tma.hpp"
#include "ds41_tp2_idle_load.hpp"
#include "ds41_tp2_ws_loan.hpp"
#include "ds41_tp2_prefill_wave_lm.cuh"
#include "ds41_tp3_moe_2wave.hpp"
#include "ds41_tp3_rank2.hpp"
#include "ds41_vision_roce_bcast.hpp"
#include "ds41_vision_tp.hpp"
#include "ds41_vision_dp.hpp"
#include "ds41_vision_vit_mma.hpp"
#include "ds41_vision_job.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

enum Kind { kOn, kValue, kOptIn, kTest };
const char* const kKindName[] = {"on", "value", "opt-in", "test only"};

struct Row {
    const char* name;
    const char* value; // as written in docs/tuning.md
    Kind kind;
    std::function<std::string()> read; // the real parser, or empty
    const char* file = nullptr;        // else: `text` must occur in `file`
    const char* text = nullptr;
};

std::string b(bool v) { return v ? "1" : "0"; }
std::string n(long long v) { return std::to_string(v); }
template <typename F> std::string only_at_two_nodes(F on) { return on(1) || on(3) || on(4) ? "other" : b(on(2)); }
template <typename F> std::string up_to_two_nodes(F on) { return on(1) != on(2) || on(3) || on(4) ? "other" : b(on(1)); }

// On a switchless four-rank ring; everywhere else all three are ignored.
ds41::comm::Ring4AgConfig ring4_ag() {
    return ds41::comm::ring4_ag_config(true, std::getenv("DS41_RING4_AG_MIN_BYTES"), std::getenv("DS41_RING4_AG_WAVE_KB"),
                                       std::getenv("DS41_RING4_AG_ARRIVAL_UNPACK"));
}

std::vector<Row> table() {
    using Budget = ds41::GlobalScoredPrefixBudget;
    const char* const flags = "src/runtime/02_env_flags.cuh";
    const char* const state = "src/engine/09_engine_state.cuh";
    const char* const api = "src/engine/14_c_api.cuh";
    const char* const step = "src/engine/10_step_common.cuh";
    const char* const mesh = "src/engine/06_cluster_mesh.cuh";
    return {
        // Prefix cache
        {"DS41_PREFIX_PARK", "1", kOn, {}, state, "prefix_park_enabled = ds41::default_on_unless_zero(\"DS41_PREFIX_PARK\")"},
        {"DS41_PREFIX_RESUME", "2", kOn, [] { return n(ds41::prefix_resume::level_from_env()); }},
        {"DS41_PREFIX_SHARE", "1", kOn, [] { return b(ds41::prefix_resume::share_enabled_from_env()); }},
        {"DS41_PREFIX_INFLIGHT_SHARE", "1", kOn, [] { return b(ds41::prefix_resume::inflight_share_enabled_from_env()); }},
        {"DS41_PREFIX_MICRO_CONT", "1", kOn, [] { return b(ds41::prefix_resume::micro_cont_enabled_from_env()); }},
        {"DS41_PREFIX_PASS_COST", "1", kOn, [] { return b(ds41::reuse_cost::enabled_from_env()); }},
        {"DS41_PREFIX_SCAN_SKIP", "0", kOptIn, [] { return b(ds41::prefix_resume::scan_skip_from_env()); }},
        {"DS41_PRE_THINK_CKPT", "1", kOn, [] {
            using ds41::pre_think_ckpt::enabled_from_env;
            return b(enabled_from_env(1) && enabled_from_env(2) && enabled_from_env(3) && enabled_from_env(4)); }},
        {"DS41_FOLLOWUP_SHARED", "1", kOn, [] {
            using ds41::followup_pass::enabled_from_env;
            // Default on for resident multi-rank (3 and 4 nodes), opt-in for 1..2 nodes.
            return (enabled_from_env(1) || enabled_from_env(2))
                ? std::string("other")
                : b(enabled_from_env(3) && enabled_from_env(4));
        }},
        {"DS41_FOLLOWUP_SHARED_ROWS", "4096", kValue, [] { return n(ds41::followup_pass::max_rows_from_env()); }},
        {"DS41_PACKED_SHORT_PREFILL", "1", kOn, [] {
            using ds41::packed_prefill::PackedShortPrefillConfig;
            // Default on for resident multi-rank (3 and 4 nodes) and 1-2 node NVMe offload, opt-in for 1-2 nodes without offload.
            const bool off_without_nvme =
                !PackedShortPrefillConfig::from_env(1, false).enabled &&
                !PackedShortPrefillConfig::from_env(2, false).enabled;
            const bool on_resident =
                PackedShortPrefillConfig::from_env(3, false).enabled &&
                PackedShortPrefillConfig::from_env(4, false).enabled;
            return off_without_nvme ? b(on_resident) : std::string("other");
        }},
        {"DS41_L20_CKPT", "1", kOn, [] {
            return b(ds41::l20_ckpt::enabled_from_env(1) && ds41::l20_ckpt::enabled_from_env(2) &&
                     ds41::l20_ckpt::enabled_from_env(3) && ds41::l20_ckpt::enabled_from_env(4)); }},
        {"DS41_L20_CKPT_STEP", "0", kValue, [] { return n(ds41::l20_ckpt::step_from_env()); }},
        {"DS41_L20_CKPT_MIB", "512", kValue, [] {
            return (ds41::l20_ckpt::budget_from_env(2) >> 20) == 256u
                ? n(static_cast<long long>(ds41::l20_ckpt::budget_from_env(4) >> 20)) : std::string("other"); }},
        {"DS41_PREFIX_CANCEL_PARK", "1", kOn, [] { return b(ds41::prefix_cancel_park::enabled_from_env()); }},
        {"DS41_PREFIX_XMODAL", "1", kOn, [] { return b(ds41::prefix_image::enabled_from_env()); }},
        {"DS41_PREFIX_CLASS_MIN_M", "1025", kValue, [] { return n(ds41::prefix_resume::class_min_override_from_env()); }},
        {"DS41_VISION_CACHE_MIB", "256", kOn, {}, "front/src/vision_cache.rs", "env_mib(\"DS41_VISION_CACHE_MIB\", 256)"},
        {"DS41_TOK_CACHE_MIB", "64", kOn, {}, "front/src/tokenizer1214.rs", "pub const TOK_CACHE_DEFAULT_MIB: usize = 64;"},
        // Serving
        {"DS41_USAGE_LOG", "0", kOptIn, {}, "front/src/usage.rs", R"(value == Some("1"))"},
        {"DS41_EARLY_PUBLISH", "1", kOn, [] { return b(ds41::early_publish::parse_env(std::getenv("DS41_EARLY_PUBLISH"))); }},
        {"DS41_FIRST_TOKEN_FIRST", "1", kOn, [] { return b(ds41::first_token::parse_env(std::getenv("DS41_FIRST_TOKEN_FIRST"))); }},
        {"DS41_END_EARLY", "1", kOn, [] { return b(ds41::parse_end_early_env()); }},
        {"DS41_BATCH_PREFILL", "1", kOn, {}, state, "bool batch_prefill_enabled = true;"},
        {"DS41_PREFILL_BATCH_CAP", "0", kOptIn, [] { return n(ds41::prefill_batch_cap::from_env()); }},
        {"DS41_CTRL_COALESCE_TRUNC", "1", kOn, [] { return b(ds41::ctrl::ctrl_coalesce_trunc_enabled_from_env()); }},
        {"DS41_ROCE_PREFILL_CTRL", "1", kOn, [] { return b(ds41::prefill_ctrl::enabled_from_env()); }},
        {"DS41_ROCE_TD_VERBS", "0", kOptIn, [] {
             return b(ds41::comm::roce_verbs_policy(std::getenv("DS41_ROCE_TD_VERBS"), ds41::kWorldSize).thread_domains);
         }},
        {"DS41_RDMA_RELAXED_ORDERING", "3", kOn, [] {
            using ds41::comm::rdma_relaxed_ordering_mask_from_env;
            return rdma_relaxed_ordering_mask_from_env(1) == 0u &&
                   rdma_relaxed_ordering_mask_from_env(2) == 3u &&
                   rdma_relaxed_ordering_mask_from_env(3) == rdma_relaxed_ordering_mask_from_env(4)
                ? n(rdma_relaxed_ordering_mask_from_env(4)) : std::string("other"); }},
        {"DS41_RING_1CTA_MAX_BYTES", "0", kOptIn, [] {
             const auto p = ds41::comm::ring_1cta_policy_from_env();
             return p.override_active ? std::string("override") : std::string("0");
         }},
        {"DS41_PREFILL_MULTI_PAIR_CMD", "1", kOn, [] { return b(ds41::prefill_run::enabled_from_env()); }},
        {"DS41_RESPONSES_STORE_MAX", "512", kValue, {}, "front/src/response_store.rs", "env_u32(\"DS41_RESPONSES_STORE_MAX\", 512)"},
        // Decode
        {"DS41_BATCH_INVARIANT_EXACT", "1", kOn, {}, flags, "if (!v || !*v) return 1; // default ON"},
        {"DS41_MHC_BEHIND_AR", "1", kOn, [] { return b(ds41::mhc_behind_ar::env_mhc_behind_ar()); }},
        {"DS41_MHC_SIDE_STREAM", "1", kOn, [] { return n(static_cast<int>(ds41::mhc_behind_ar::env_mhc_side_stream())); }},
        {"DS41_TP1_MHC_SIDE", "0", kOptIn, [] { return b(ds41::mhc_behind_ar::env_tp1_mhc_side()); }},
        {"DS41_KV_WRITE_SIDE_STREAM", "1", kOn, {}, flags, "return env_flag_default_on(\"DS41_KV_WRITE_SIDE_STREAM\")"},
        {"DS41_GRAPH_NODE_PRIO", "0", kOptIn, [] { return b(ds41::mhc_behind_ar::env_graph_node_prio()); }},
        {"DS41_GRAPH_FOLD_SHORT", "0", kOptIn, {}, "include/ds41_decode_graph.hpp", "const char* v = std::getenv(\"DS41_GRAPH_FOLD_SHORT\");\n    return v && v[0] == '1' && !v[1];"},
        {"DS41_MHC_SHARDED", "1", kOn, [] { return b(ds41::mhc_sharded::env_mhc_sharded()); }},
        {"DS41_MHC_SHARDED_M9", "1", kOn, [] {
            return b(!ds41::mhc_sharded::env_mhc_sharded_m9(1) && ds41::mhc_sharded::env_mhc_sharded_m9(2) &&
                     !ds41::mhc_sharded::env_mhc_sharded_m9(3) && ds41::mhc_sharded::env_mhc_sharded_m9(4)); }},
        {"DS41_L2PF_WINDOWS", "31", kOn, [] { return n(ds41::l2pf_windows::parse(std::getenv("DS41_L2PF_WINDOWS"))); }},
        {"DS41_EARLY_WORK", "15", kOn, [] { return std::to_string(ds41::early_work::mask() & ds41::early_work::kAll); }},
        {"DS41_TP3_RANK2_BALANCE", "0", kOptIn, [] { return b(ds41::tp3_rank2::enabled(3)); }},
        {"DS41_TP3_MOE_2WAVE_AR", "0", kOptIn, [] { return b(ds41::tp3_moe_2wave::enabled(3)); }},
        {"DS41_TP3_ROUTER_RANK2", "2", kOn, [] {
            if (ds41::tp3_rank2::router_requested(4)) return std::string("on at four nodes");
            const int rows = ds41::tp3_rank2::router_requested_rows(3);
            return rows == 32 ? std::string("2") : n(rows) + " rows"; }},
        {"DS41_TP3_CYCLIC3_CED", "1", kOn, [] { return b(ds41::cyclic4_ced::cyclic_tail_on(3, 16384)); }},
        {"DS41_TP3_QTAIL_HEADS", "auto", kOn, [] {
            const auto p = ds41::tp3_rank2::qtail_from_env(3);
            return (!ds41::tp3_rank2::qtail_from_env(4).on() && p.narrow == 6 && p.wide == 4) ? std::string("auto") : std::string("other"); }},
        {"DS41_DSPARK_PREP_FAST", "1", kOn, [] { return b((ds41::early_work::mask() & ds41::early_work::kSeedWide) != 0u); }},
        {"DS41_ATTN_WINDOW_L2PF", "1", kOn, [] { return b(ds41::p20bd::env_attn_window_l2pf()); }},
        {"DS41_ATTN_L2PF_LATE_JOIN", "1", kOn, [] { return b(ds41::p20bd::env_attn_l2pf_late_join()); }},
        {"DS41_ROUTER_SORT4", "1", kOn, [] { return b(ds41::decode_fused::router_sort4_enabled()); }},
        {"DS41_WIDE_CSR", "0", kOptIn, [] { return b(ds41::wide_csr::env_enabled()); }},
        {"DS41_TP3_ROUTER_ONE_WAVE", "3", kOn, [] { return n(ds41::decode_fused::router_one_wave_mask()); }},
        {"DS41_DECODE_M32_FAST", "14", kOn, [] { return n(ds41::m32_fast::mask() & ds41::m32_fast::kAll); }},
        {"DS41_ROUTER_SHARED_M32_PDL", "0", kOptIn, [] { return n(static_cast<int>(ds41::m32_fast::router_pdl_mask())); }},
        {"DS41_MOE_REDASYNC_FAST_M8", "3", kOn, [] { return n(static_cast<int>(ds41::m32_fast::moe_redasync_fast_m8_mask())); }},
        {"DS41_DECODE_M64_FAST", "14", kOn, [] { return n(ds41::m32_fast::mask() >> ds41::m32_fast::kM64Shift); }},
        {"DS41_DECODE_M192_FAST", "94", kOn, [] { return n(static_cast<int>(ds41::m192_fast::mask())); }},
        {"DS41_SHORT_PREFILL", "0", kOptIn, [] { return n(ds41::cyclic4_ced::short_mask(4)); }},
        {"DS41_FORCE_PREFILL_FAST", "15", kOn, [] { return n(static_cast<int>(ds41::force_prefill_fast::mask())); }},
        {"DS41_PREFILL_MHC_ROWS", "0", kOptIn, [] { return n(ds41::force_prefill_fast::mhc_rows_from_env()); }},
        {"DS41_DECODE_EVICT_FIRST", "0", kOptIn, [] { return n(int(ds41::decode_evict_first::mask())); }},
        {"DS41_ENGRAM_GATE_FAST", "1", kOn, {}, flags, "return env_flag_default_on(\"DS41_ENGRAM_GATE_FAST\")"},
        {"DS41_ENGRAM_KEEPALIVE_ROTATE", "0", kOptIn, {}, "src/engine/07_engram_store.cuh", "explicit_opt_in(\"DS41_ENGRAM_KEEPALIVE_ROTATE\")"},
        {"DS41_ENGRAM_LOOKAHEAD", "1", kOn, [] { return b(ds41::engram::engram_lookahead_enabled_from_env()); }},
        {"DS41_ENGRAM_QUEUE_LOOKAHEAD", "1", kOn, [] { return b(ds41::engram_queue_lookahead::enabled(std::getenv("DS41_ENGRAM_QUEUE_LOOKAHEAD"), 4)); }},
        {"DS41_ENGRAM_DRAFT_PF_INFLIGHT", "0", kOptIn, [] { return n(ds41::engram_dpf::parse_draft_pf_inflight(std::getenv("DS41_ENGRAM_DRAFT_PF_INFLIGHT"))); }},
        {"DS41_ENGRAM_DRAFT_PF_DEPTH", "0", kOptIn, [] { return n(ds41::engram_dpf::parse_draft_pf_depth(std::getenv("DS41_ENGRAM_DRAFT_PF_DEPTH"))); }},
        {"DS41_ENGRAM_READ_RINGS", "4", kOn, [] { return n(ds41::engram::read_rings_from_env()); }},
        {"DS41_ENGRAM_PRESSURE_TRIM", "0", kOptIn, [] { return b(ds41::engram::engram_pressure_trim_enabled_from_env()); }},
        {"DS41_ENGRAM_SP_GRID", "1", kOn, [] { return b(ds41::runtime::env_engram_sp_grid()); }},
        {"DS41_KV_PACKED_ONLY", "1", kOn, [] { return b(ds41::kv_layout::kv_packed_only_from_env()); }},
        {"DS41_CSA2_SHARED_BIGM", "1", kOn, [] { return b(ds41::runtime::csa2_shared_bigm_enabled()); }},
        {"DS41_IDX_SPLIT", "1", kOn, [] {
            return b(!ds41::runtime::idx_split_enabled(1) && !ds41::runtime::idx_split_enabled(2) &&
                     ds41::runtime::idx_split_enabled(3) && ds41::runtime::idx_split_enabled(4)); }},
        {"DS41_LONGCTX_CERT_PRUNE", "1", kOn, {}, flags, "parse_env_tristate(\"DS41_LONGCTX_CERT_PRUNE\") != 0"},
        {"DS41_KV_SEARCH_ASIDE", "3", kOn, [] { // at three and four nodes
            const auto mode = [](int w) { return static_cast<int>(ds41::longctx::kv_search_mode(std::getenv("DS41_KV_SEARCH_ASIDE"), w)); };
            return mode(1) || mode(2) || mode(3) != mode(4) ? std::string("other") : n(mode(4)); }},
        // Speculation
        {"DS41_SPEC_VERIFY_MODE", "gumbel", kValue, [] {
            return std::string(ds41::bverify::parse_spec_verify_policy_env() == ds41::bverify::SpecVerifyPolicy::Gumbel ? "gumbel" : "other"); }},
        {"DS41_GSAMPLE_TOP8", "1", kOn, [] { return b(ds41::gumbel_top8::parse_top8_switch_config_env().enabled); }},
        {"DS41_BAYES_TOP16", "1", kOn, [] { return b(ds41::gumbel_top8::parse_top8_switch_config_env().bayes_top16); }},
        {"DS41_CLAIRVOYANT_B18", "1", kOn, [] { return b(ds41::gumbel_top8::env_clairvoyant_b18_enabled()); }},
        {"DS41_C1_TREE_MAX_FORKS", "2", kValue, [] {
            using namespace ds41::gumbel_top8;
            return env_c1_tree_max_forks(true, kC1TreeMaxForksCap, 1) == 1 &&
                   env_c1_tree_max_forks(true, kC1TreeMaxForksCap, 2) == 1 &&
                   env_c1_tree_max_forks(true, kC1TreeMaxForksCap, 3) == 2
                ? n(env_c1_tree_max_forks(true, kC1TreeMaxForksCap, 4)) : std::string("other"); }},
        {"DS41_WPR_NO_STALE_PROMO", "1", kOn, [] { return b(ds41::p23b::env_wpr_no_stale_promo()); }},
        {"DS41_B18_LEAD_CUTOFF", "0", kValue, [] {
            // Two parsers read it: the verify budget and the pre-draft compaction. They must agree.
            const int a = Budget::parse_env_straggler_config().lead_cutoff;
            return a == ds41::predraft_p27d::StragglerLeadParams::from_env().lead_cutoff ? n(a) : std::string("split"); }},
        {"DS41_B18_STRAGGLER_FLOOR", "1", kValue, [] {
            return Budget::parse_env_straggler_config().floor == 1.0f ? std::string("1") : std::string("other"); }},
        // Prefill and GLP
        {"DS41_PREFILL_CHUNK", "16384", kValue, {}, api, "int env_chunk = 16384;"},
        {"DS41_PP_FUSE_P43B", "1", kOn, {}, flags, "env_flag_with_alias(\"DS41_PP_FUSE_P43B\", nullptr, true)"},
        {"DS41_W2_ONE_FENCE", "1", kOn, [] { return b(ds41::prefill_p24a::env_w2_one_fence()); }},
        {"DS41_PREFILL_MHC_PIPE", "1", kOn, {}, "include/ds41_prefill_mhc_direct_ag.cuh", "parse_p21b_flag(std::getenv(\"DS41_PREFILL_MHC_PIPE\"), true)"},
        {"DS41_PREFILL_MHC_W1", "15", kOn, {}, "include/ds41_prefill_mhc_direct_ag.cuh",
            "kMhcW1Default = kMhcW1P21b | kMhcW1Frame | kMhcW1OnePass | kMhcW1AttnBf16;"}, // the sum of all bits, one node
        {"DS41_PREFILL_DENSE_PERSIST", "60", kOn, [] {
            // On at one node only.
            const auto stages = [](int world) { return ds41::prefill_dense_p::parse_stages(std::getenv("DS41_PREFILL_DENSE_PERSIST"), world); };
            return (stages(2) | stages(3) | stages(4)) == 0 ? n(stages(1)) : std::string("other"); }},
        {"DS41_PREFILL_DENSE_PERSIST_RESERVE_SMS", "2", kOn, [] {
            // 0 at one node.
            const auto reserve = [](int world) { return ds41::prefill_dense_p::parse_reserve_sms(std::getenv("DS41_PREFILL_DENSE_PERSIST_RESERVE_SMS"), world); };
            return reserve(1) == 0 && reserve(2) == 2 && reserve(3) == 2 ? n(reserve(4)) : std::string("other"); }},
        {"DS41_PP_P39E_ROUTER", "1", kOn, {}, "src/runtime/28_prefill_pingpong.cuh", "env_flag_with_alias(\"DS41_PP_P39E_ROUTER\", nullptr, true)"},
        {"DS41_ENGRAM_GATE_PREFILL", "1", kOn, {}, "src/runtime/09_engram_csa2_kv.cuh", "std::getenv(\"DS41_ENGRAM_GATE_PREFILL\")"},
        {"DS41_RING_WIDE_COPY", "2", kOn, {}, "include/ds41_gpu_direct_ring.hpp", "std::getenv(\"DS41_RING_WIDE_COPY\")"},
        {"DS41_RING_RSAG_HELPER_SPIN_MS", "50", kValue, [] {
            return n(static_cast<long long>(ds41::comm::parse_rsag_helper_spin_ns_env() / 1000000ull)); }},
        {"DS41_PREFILL_CQSP64_ALL_CHUNKS", "1", kOn, [] { return b(ds41::prefill_cqsp64::env_cqsp64_all_chunks()); }},
        {"DS41_ENC_CQSP64", "1", kOn, {}, "src/runtime/23_cqsp_comm.cuh", "const bool enc_want = env_enc_cqsp64();"},
        {"DS41_GLP_FUSED", "1", kOn, [] { const auto s = ds41::glp::glp_fused_switches_from_env(); return b(s.ffn && s.ag); }},

        // Off until qualified, or a choice with a cost
        {"DS41_PP_GLP", "1", kOn, [] { return b(ds41::glp::glp_pingpong_switch_snapshot()); }},
        {"DS41_NVME_KV", "0", kOptIn, [] { return b(ds41::nvme_kv::TierConfig::from_env().enabled); }},
        {"DS41_KV_VMM", "1", kOn, [] { return b(ds41::kv_vmm::Config::from_env().enabled); }},
        {"DS41_PINNED_MLOCK", "0", kOptIn, [] { return b(ds41::pinned_mlock::pinned_mlock_enabled_from_env()); }},
        {"DS41_PREFILL_SRTF", "1", kOn, [] { return b(ds41::PrefillOrder::from_env().srtf); }},
        {"DS41_PREFILL_EVEN_ROWS", "10240", kValue, [] { return n(ds41::prefill_even_rows(std::getenv("DS41_PREFILL_EVEN_ROWS"), 2)); }},
        {"DS41_PREFILL_LONG_ROWS", "18432", kValue, [] { return n(ds41::prefill_long_rows(std::getenv("DS41_PREFILL_LONG_ROWS"), 2, 16384)); }},
        {"DS41_PREFILL_SRTF_TIE_ROWS", "0", kOptIn, [] { return n(ds41::PrefillOrder::from_env().tie_rows); }},
        {"DS41_SP_MIN_M", "640", kValue, [] { return n(ds41::prefix_resume::sp_min_rows_from_env(/*binv=*/true, 4)); }},
        {"DS41_TP3_AG_CHUNK_KB", "4096", kValue, [] {
            return n(static_cast<long long>(ds41::comm::tp3_ag_chunk_bytes(3, std::getenv("DS41_TP3_AG_CHUNK_KB")) / 1024u)); }},
        {"DS41_PREFILL_SLICE", "1", kOn, [] { return b(ds41::prefill_slice::Config::from_env().enabled); }},
        {"DS41_PREFILL_SLICE_ADAPTIVE", "1", kOn, [] { return b(ds41::prefill_slice::Config::from_env().adaptive); }},
        {"DS41_PREFILL_SLICE_MAX_GAP_MS", "0", kOptIn, [] { return n(ds41::prefill_slice::Config::from_env().max_gap_ms); }},
        {"DS41_STREAM_PACE", "1", kOn, {}, "front/src/pace.rs", "true // default enabled (DS41_PREFILL_SLICE_ADAPTIVE defaults to 1)"},
        {"DS41_PROFILED_BUDGET", "1", kOn, [] { return b(ds41::profiled_budget::Config::from_env().enabled); }},
        {"DS41_C64_K0_MIN_SLOTS", "0", kValue, [] { return n(ds41::conc_unify::env_c64_k0_min_slots()); }},
        {"DS41_DECODE_MAX_M", "192", kValue, [] {
            return n(ds41::conc_unify::decode_max_m(std::getenv("DS41_DECODE_MAX_M"))); }},
        {"DS41_MAX_ACTIVE_REQUESTS", "0", kOptIn, [] {
            return n(ds41::ctrl::env_max_active_requests_override()); }},
        {"DS41_ACTIVE128_GRAPH", "1", kOn, [] {
            return b(!ds41::wide_decode::env_active128_graph(1) && !ds41::wide_decode::env_active128_graph(2) &&
                     !ds41::wide_decode::env_active128_graph(3) && ds41::wide_decode::env_active128_graph(4)); }},
        {"DS41_CONC_UNIFY", "1", kOn, [] { return b(ds41::conc_unify::env_conc_unify()); }},
        {"DS41_MID_CONC_DRAFT", "0", kOptIn, [] { return b(ds41::conc_unify::DraftPolicy{}.mid_conc); }},
        {"DS41_PLAN_BEFORE_DRAFT", "0", kOptIn, [] { return b(ds41::plan_before_draft::enabled_from_env()); }},
        {"DS41_C64_COPY_ONLY", "1", kOn, [] { return b(ds41::conc_unify::parse_c64_copy_only_env(std::getenv("DS41_C64_COPY_ONLY"))); }},
        {"DS41_SPEC_MEM", "0", kOptIn, [] { return b(ds41::explicit_opt_in("DS41_SPEC_MEM")); }},
        {"DS41_PB_CERT_BV", "0", kOptIn, {}, flags, "env_flag_with_alias(\"DS41_PB_CERT_BV\", nullptr, false)"},
        {"DS41_PREFILL_INDEXER_Q8", "1", kOn, [] { return b(ds41::csa2_prune::env_prefill_indexer_q8()); }},
        {"DS41_HYBRID_TOPRACE", "0", kOptIn, [] { return b(ds41::gumbel_top8::parse_top8_switch_config_env().hybrid_toprace); }},
        {"DS41_C1_RDMA_STRIPE", "0", kOptIn, [] { return b(ds41::wormhole::c1_rdma_stripe_env()); }},
        {"DS41_L2PF_W1_WQB_TAIL", "1", kOn, [] { return b(ds41::l2pf_windows::w1_tail_enabled()); }},
        {"DS41_L2PF_W1_TAIL_MIN_M", "4", kValue, [] { return n(ds41::l2pf_windows::w1_tail_min_m()); }},
        {"DS41_TP3_WQB_FULL_L2PF", "1", kOn, [] { return b(ds41::l2pf_windows::wqb_full(3, 9)); }},
        {"DS41_DSPARK_WAIT_L2PF", "0", kOptIn, [] { return b(ds41::dspark_wait_l2pf::enabled(std::getenv("DS41_DSPARK_WAIT_L2PF"), 4)); }},
        {"DS41_GAP_L2PF", "3", kOn, [] { // one node 1, three and four 0
             using ds41::l2pf_windows::gap_mask;
             return n(gap_mask(1) == 1u && gap_mask(3) == 0u && gap_mask(4) == 0u ? static_cast<int>(gap_mask(2)) : -1); }},
        {"DS41_RING_WAIT_L2PF_AFTER_R1", "0", kOptIn, [] { return b(ds41::comm::ring_wait_l2pf_after_r1(3, std::getenv("DS41_RING_WAIT_L2PF_AFTER_R1"))); }},
        {"DS41_RING4_AG_MIN_BYTES", "131072", kOn, [] { return n(static_cast<long long>(ring4_ag().min_bytes)); }},
        {"DS41_RING4_AG_ARRIVAL_UNPACK", "1", kOn, [] { return b(ring4_ag().arrival_unpack); }},
        {"DS41_RING4_AG_WAVE_KB", "0", kOptIn, [] { return n(static_cast<long long>(ring4_ag().wave_bytes / 1024u)); }},
        {"DS41_RING4_BF16_AG_MIN_BYTES", "65536", kOn, [] { return n(ds41::ring4_opt::from_env(true).bf16_ag_min_bytes); }},
        {"DS41_RING4_SPARSE_SWA", "1", kOn, [] { return b(ds41::ring4_opt::from_env(true).sparse_swa); }},
        {"DS41_RING4_WORMHOLE_PAIRED_RS", "675840", kOn, [] {
            return n(ds41::ring4_opt::from_env(true).wormhole_paired_rs_min_bytes); }},
        {"DS41_CDFP16_RS", "0", kOptIn, {}, mesh, "cdfp16_rs_enabled_ = false; // Opt-in"},
        {"DS41_W2_DIRECT_MR_CDFP16", "0", kOptIn, [] { return b(ds41::prefill_p16l::env_w2_direct_mr_cdfp16()); }},
        {"DS41_W2_DECOUPLED_TX", "2", kOn, [] { return n(ds41::prefill_p24a::env_w2_decoupled_tx_mode()); }},
        {"DS41_W2_DECOUPLED_TX_UNIFIED", "1", kOn, [] { return b(ds41::prefill_p24a::env_w2_decoupled_tx_unified()); }},
        {"DS41_ENGRAM_P32K_DOUBLE_BUF", "1", kOn, [] { return b(ds41::engram_p32k_dbuf::env_enabled()); }},
        {"DS41_RING4_PAIRED_RS", "1", kOn, [] { return b(ds41::comm::ring4_paired_rs_requested(std::getenv(ds41::comm::kRing4PairedRsEnv))); }},
        {"DS41_VISION_ROCE_BCAST", "0", kOptIn, [] { return b(ds41::vision_roce::env_vision_roce_bcast()); }},
        {"DS41_RING4_VISION_ROCE", "1", kOn, [] { return b(ds41::vision_roce::env_ring4_vision_roce()); }},
        {"DS41_TP3_VISION_ROCE", "1", kOn, [] { return b(ds41::vision_roce::env_tp3_vision_roce()); }},
        {"DS41_TP2_VISION_ROCE", "1", kOn, [] { return b(ds41::vision_roce::env_tp2_vision_roce()); }},
        {"DS41_OFFLOAD_EMBED", "1", kOn, [] {
             return b(ds41::embed_offload::decide(2, std::getenv("DS41_OFFLOAD_EMBED"), false).offload);
         }},
        {"DS41_DENSE_ONE_COPY", "1", kOn, [] {
            // On at one and two nodes.
            const auto on = [](int w) { return ds41::dense_one::decide(w, true, std::getenv("DS41_DENSE_ONE_COPY")).on; };
            return on(3) || on(4) || on(1) != on(2) ? "other" : b(on(1)); }},
        {"DS41_STARTUP_PACK_WAIT_SEC", "180", kValue, [] {
            return n(ds41::dense_one::startup_pack_wait_sec_from_env()); }},
        {"DS41_PAGE_KINDS_POSTLOAD", "0", kOptIn, [] { return n(ds41::page_kinds::postload_mode(std::getenv("DS41_PAGE_KINDS_POSTLOAD"))); }},
        {"DS41_PACK_AHEAD", "1", kOn, {}, "src/engine/14_c_api.cuh", "load_opts.read_ahead = !(pack_ahead && std::strcmp(pack_ahead, \"0\") == 0);"},
        {"DS41_LINK_GUARD", "1", kOn, [] { return b(ds41::ctrl::link_guard_enabled_from_env()); }},
        {"DS41_PAGE_KINDS", "1", kOn, [] {
            const auto value = [](int w) { return ds41::page_kinds::switch_from_env(w).value; };
            return value(1) != value(2) || value(3) != value(2) || value(4) != value(2) ? "other" : n(value(2)); }},
        {"DS41_SHARD_ATTN_DECODER", "1", kOn, [] {
             return b(ds41::attn_shard_load::decide(2, std::getenv("DS41_SHARD_ATTN_DECODER"), false).on);
         }},
        {"DS41_VISION_TP", "0", kOptIn, [] { return b(ds41::vision_tp::env_vision_tp()); }},
        {"DS41_VISION_DP", "auto", kOn, [] {
            return ds41::vision_dp::env_setting() == ds41::vision_dp::Setting::Auto ? std::string("auto") : std::string("other");
        }},
        {"DS41_VISION_VIT_MMA", "1", kOn, [] { return b(ds41::vision_vit_mma::env_enabled()); }},
        {"DS41_VISION_ASYNC", "1", kOn, [] {
            // On at two and four nodes.
            const auto on = [](int w) { return ds41::vision_job::effective(ds41::vision_job::env_setting(), ds41::tp::tp_feature_policy(w).picture_defaults, true, false, false); };
            return on(1) || on(3) || on(4) != on(2) ? "other" : b(on(2)); }},
        {"DS41_VISION_ASYNC_QUANTUM_MS", "40", kValue, [] { return n(ds41::vision_job::env_quantum_ms()); }},
        {"DS41_VISION_STEP", "0", kOptIn, {}, "front/src/main.rs", "std::env::var(\"DS41_VISION_STEP\").as_deref() == Ok(\"1\")"},
        {"DS41_SYNC_OVERLAP_AUTOSEED", "0", kOptIn, [] { return b(ds41::sync_opt::env_sync_overlap_autoseed()); }},
        {"DS41_SYNC_ASYNC_CKPT", "0", kOptIn, [] { return b(ds41::sync_opt::env_sync_async_ckpt()); }},
        {"DS41_SYNC_BATCH_PREFIX_SAMPLE", "0", kOptIn, [] { return b(ds41::sync_opt::env_sync_batch_prefix_sample()); }},
        {"DS41_DECODE_BLOCKING_SYNC", "0", kOptIn, [] { return b(ds41::sync_opt::env_decode_blocking_sync()); }},
        {"DS41_JSON_SCHEMA", "0", kOptIn, {}, "front/src/json_schema.rs", "std::env::var(\"DS41_JSON_SCHEMA\").ok().as_deref() == Some(\"1\")"},
        {"DS41_FILTER_SHORTLIST", "1", kOn, [] {
             using ds41::grammar::env_filter_short_list;
             return b(env_filter_short_list(1) && env_filter_short_list(2) && env_filter_short_list(3) && env_filter_short_list(4)); }},
        {"DS41_FILTER_PASS_LIST", "1", kOn, [] {
             using ds41::token_list::env_enabled;
             // Resident multi-rank (three and four nodes).
             return env_enabled(1) || env_enabled(2) ? std::string("other") : b(env_enabled(3) && env_enabled(4)); }},
        {"DS41_C1_TREE_COST_V2", "1", kOn, [] { return b(ds41::c1::TreeCostV2Config::from_env().enabled); }},
        {"DS41_C1_DUAL_CONF_CUTOFF", "1", kOn, [] { return b(ds41::routing::DualConfCutoffConfig::from_env().enabled); }},
        {"DS41_C1_DUAL_CONF_MAX_TEMP", "0.70", kValue, [] {
            return std::fabs(ds41::routing::DualConfCutoffConfig::from_env().max_temp - 0.70) < 1e-9 ? std::string("0.70") : std::string("other"); }},
        {"DS41_C1_C2T_CALIB", "0", kOptIn, [] { return b(ds41::routing::C2TCalibratorConfig::from_env().enabled); }},
        {"DS41_C1_OPT_TREE", "1", kOn, [] { return b(ds41::c1::OptTreeConfig::from_env().enabled); }},
        {"DS41_GREEDY_TREE_V2", "1", kOn, [] {
            using ds41::c1::OptTreeConfig;
            return b(!OptTreeConfig::from_env(1).greedy_tree_v2 && OptTreeConfig::from_env(2).greedy_tree_v2 &&
                     OptTreeConfig::from_env(3).greedy_tree_v2 && OptTreeConfig::from_env(4).greedy_tree_v2); }},
        {"DS41_GREEDY_LONG_DRAFTS", "1", kOn, [] {
            const auto on = [](int world) { return ds41::c1::OptTreeConfig::from_env(world).long_drafts; };
            return on(3) || on(4) ? std::string("on with three or four nodes") : b(on(1) && on(2)); }},
        {"DS41_C1_C2T_MAX_TEMP", "0.70", kValue, [] {
            return std::fabs(ds41::routing::C2TCalibratorConfig::from_env().max_temp - 0.70) < 1e-9 ? std::string("0.70") : std::string("other"); }},
        {"DS41_PREFILL_SWA_BOUNDARY_AG", "1", kOn, [] {
            return b(ds41::prefill_swa_boundary::env_enabled()); }},
        {"DS41_PP_M1_P24B", "0", kOptIn, {}, "include/ds41_ced_w2_tiled.cuh", "return p42d_switch(\"DS41_PP_M1_P24B\", false);"},
        {"DS41_C1_MOE_PDL_REDASYNC", "1", kOn, {}, "include/ds41_decode_moe_lpt.cuh", "inline constexpr bool kDefaultC1MoePdlRedasync = true;"},
        {"DS41_DSPARK_MOE_M3_PDL", "1", kOn, [] { return b(ds41::dspark_moe_m3::env_dspark_moe_m3_pdl()); }},
        {"DS41_LMHEAD_PDL", "1", kOn, [] { return b(ds41::pdl_epilogue::env_lmhead_pdl_enabled()); }},
        {"DS41_LMHEAD_G16", "1", kOn, [] { return b(ds41::lmhead_g16::env_enabled()); }},
        {"DS41_LMHEAD_G16_MAX_M", "64", kOn, [] { return n(ds41::lmhead_g16::env_max_rows()); }},
        {"DS41_LMHEAD_G16_WARPS", "auto", kValue, [] {
            const int w = ds41::lmhead_g16::env_scan_warps();
            return (w == 0 && ds41::lmhead_g16::lmhead_g16_scan_warps(9, w) == 8 &&
                    ds41::lmhead_g16::lmhead_g16_scan_warps(10, w) == 16)
                ? std::string("auto")
                : n(w);
        }},
        {"DS41_DSPARK_HEAD_G16", "0", kOptIn, [] { return b(ds41::dspark_g16::env_enabled(ds41::kWorldSize)); }},
        {"DS41_HFD_FASTWEIGHTS", "1", kOn, [] { return b(ds41::hfd::env_hfd_fastweights_enabled(ds41::kWorldSize)); }},
        {"DS41_KV_BATCH_SNAPSHOT", "1", kOn, [] { return b(ds41::multislot_sync::env_kv_batch_snapshot()); }},
        {"DS41_KV_SOLO_PREP", "0", kOptIn, [] { return b(ds41::multislot_sync::env_kv_solo_prep()); }},
        {"DS41_MULTISLOT_SYNC_OPT", "0", kOptIn, [] { return b(ds41::multislot_sync::env_multislot_sync_opt()); }},
        {"DS41_DSPARK_PROLOGUE_COMMIT_FIX", "0", kOptIn, [] { return b(ds41::multislot_sync::env_dspark_prologue_commit_fix()); }},
        {"DS41_DSPARK_C8_ADAPT_BLK", "1", kOn, [] { return b(ds41::conc_unify::EffectiveConfig::from_env().dspark_c8_adapt_blk); }},
        {"DS41_DSPARK_C2_ADAPT_K7", "1", kOn, [] { return b(ds41::conc_unify::EffectiveConfig::from_env().dspark_c2_adapt_k7); }},
        {"DS41_DSPARK_K7_PROTECT_MASK", "1", kOn, [] { return b(ds41::predraft_p27d::env_dspark_k7_protect_mask()); }},
        {"DS41_DSPARK_BLK_BY_CHATS", "0", kOptIn, [] { return b(ds41::predraft_p27d::env_dspark_blk_by_chats(2)); }},
        {"DS41_C1_ADAPT_DEPTH", "1", kOn, [] { return b(ds41::c1::C1AdaptConfig::from_env().adapt_depth); }},
        {"DS41_C1_ADAPT_MAX_K", "8", kValue, [] { return n(ds41::c1::C1AdaptConfig::from_env().adapt_max_k); }},
        {"DS41_LONGCTX_M9_CAP", "1", kOn, [] { return b(ds41::c1::C1AdaptConfig::from_env().longctx_m9_cap); }},
        {"DS41_C1_PLD", "1", kOn, [] { return b(ds41::c1::C1AdaptConfig::from_env().pld_enabled); }},
        {"DS41_EDIT_COPY", "1", kOn, [] {
             using ds41::edit_copy::Config;
             constexpr int k = ds41::kv_layout::kMaxCopyK;
             constexpr int kl = Config::kDefaultLongCopyK;
             return b(Config::from_env(1).max_k == k && Config::from_env(2).max_k == k &&
                      Config::from_env(3).max_k == kl && Config::from_env(4).max_k == kl); }},
        {"DS41_EDIT_COPY_CHATS", "0", kOptIn, [] { return n(ds41::edit_copy::Config::from_env(4).max_chats); }},
        {"DS41_EDIT_COPY_GUTTER", "1", kOn, [] {
             using ds41::edit_copy::Config;
             return b(!Config::from_env(1).gutter && !Config::from_env(2).gutter &&
                      Config::from_env(3).gutter && Config::from_env(4).gutter); }},
        {"DS41_EDIT_COPY_JSON", "1", kOn, [] {
             using ds41::edit_copy::Config;
             return b(!Config::from_env(1).json_escape && !Config::from_env(2).json_escape &&
                      Config::from_env(3).json_escape && Config::from_env(4).json_escape); }},
        {"DS41_EDIT_COPY_LONG", "127", kValue, [] {
             using ds41::edit_copy::Config;
             return Config::from_env(1).long_max_k == 0 && Config::from_env(2).long_max_k == 0 &&
                    Config::from_env(3).long_max_k == Config::from_env(4).long_max_k
                 ? n(Config::from_env(4).long_max_k) : std::string("other"); }},
        {"DS41_WIDE_VERIFY_MAX_M", "2048", kValue, [] {
             using ds41::wide_verify::WideVerifyConfig;
             return WideVerifyConfig::from_env(false, 1).max_m == 0 &&
                    WideVerifyConfig::from_env(false, 2).max_m == 0 &&
                    WideVerifyConfig::from_env(false, 3).max_m == 1024
                 ? n(WideVerifyConfig::from_env(false, 4).max_m) : std::string("other"); }},
        {"DS41_COPY_COMPETE", "0", kOptIn, [] { return b(ds41::copy_compete::enabled_from_env()); }},
        {"DS41_COPY_DRAFT_CHATS", "0", kOptIn, {}, "src/engine/09_engine_state.cuh", "int copy_draft_max_chats = 0;"},
        {"DS41_C1_PLD_MAX_K", "8", kValue, [] {
             using ds41::c1::C1AdaptConfig; // at two nodes only; one, three and four keep the depth of the drafter
             return C1AdaptConfig::from_env(1).pld_max_k == 0 && C1AdaptConfig::from_env(3).pld_max_k == 0 &&
                     C1AdaptConfig::from_env(4).pld_max_k == 0
                 ? n(C1AdaptConfig::from_env(2).pld_max_k) : std::string("other"); }},
        {"DS41_C1_PLD_STOCHASTIC", "1", kOn, [] { return b(ds41::c1::C1AdaptConfig::from_env().pld_stochastic); }},
        {"DS41_PREFILL_PAIRED_32K_W1W3", "1", kOn, [] { return b(ds41::paired_32k::env_paired_32k_enabled()); }},
        {"DS41_PREFILL_W1W3_PIPE", "1", kOn, [] { return b(ds41::prefill_w1w3_p24d::env_w1w3_pipe()); }},
        {"DS41_PREFILL_W1W3_PIPE_SINGLE", "1", kOn, [] { return b(ds41::prefill_w1w3_p24d::env_w1w3_pipe_single()); }},
        {"DS41_PREFILL_FA_FAST_START", "3", kOn, [] { return n(ds41::prefill_cqsp64::env_prefill_fa_fast_start()); }},
        {"DS41_PREFILL_28B_UNBLOCKED_C1", "1", kOn, [] { return b(ds41::paired_32k::env_paired_32k_unblocked_c1()); }},
        {"DS41_PF_SCRATCH", "1", kOn, [] { return b(ds41::scratch_arena::env_pf_scratch()); }},
        {"DS41_SCRATCH_FIT", "1", kOn, [] { return b(ds41::scratch_arena::env_scratch_fit()); }},
        {"DS41_HOST_WFET", "0", kOptIn, [] { return b(ds41::arm64_wfet::parse_enable_str(std::getenv("DS41_HOST_WFET"))); }},
        {"DS41_HOST_WFET_INFLIGHT_NS", "0", kOptIn,
         [] { return n(ds41::arm64_wfet::parse_inflight_ns_str(std::getenv("DS41_HOST_WFET_INFLIGHT_NS"))); }},

        // Test, debug and profiling switches
        {"DS41_TEST_FAULT_SEED", "0", kTest, {}, "src/engine/12_step_tp4.cuh", "inject = inject_env != nullptr && inject_env[0] != '\\0'"},
        {"DS41_PREFIX_RESUME_UNSAFE_SHIFT", "0", kTest, {}, api, "#if defined(DS41_PREFIX_RESUME_VALIDATION)"},
        {"DS41_PREFIX_DIGEST", "0", kTest, {}, step, "const char* e = std::getenv(\"DS41_PREFIX_DIGEST\");\n        return e && std::atoi(e) != 0;"},
        {"DS41_PREFILL_DIGEST", "0", kTest, {}, state, "env_int(\"DS41_PREFILL_DIGEST\", 0, 0, 2)"},
        {"DS41_PREFILL_PAIR_TIMES", "0", kTest, [] { return b(ds41::prefill_run::pair_times_from_env()); }},
        {"DS41_PREFILL_SLICE_TEST", "0", kTest, {}, "src/runtime/22_init_lifecycle.cuh", "env_int(\"DS41_PREFILL_SLICE_TEST\", 0, 0, 3)"},
        {"DS41_PREFILL_SLICE_FORCE", "0", kTest, [] { return n(ds41::prefill_slice::Config::from_env().force_mask); }},
        {"DS41_PREFILL_SLICE_LOG", "0", kTest, [] { return b(ds41::prefill_slice::Config::from_env().log); }},
        {"DS41_PROFILED_BUDGET_SWEEP", "0", kTest, [] { return b(ds41::profiled_budget::Config::from_env().sweep); }},
        {"DS41_TP3_COST_SCALE", "0", kOptIn, [] { return b(ds41::tp3_cost::from_env(3).on()); }},
        {"DS41_BUDGET_FINISH_WEIGHT", "0", kOptIn, [] {
            const auto beta = [](int world) { return ds41::profiled_budget::Config::from_env(0u, {}, world).finish_weight; };
            return beta(3) == 1.5f ? n(static_cast<long long>(beta(4))) : std::string("not 1.5 on three nodes"); }},
        {"DS41_C1_K8_UNLOCK_TP3", "1", kOn, [] {
            const auto on = [](int world) { return ds41::c1::TreeCostV2Config::from_env({}, world).k8_unlocked; };
            return b(!on(1) && on(2) && on(3) && on(4)); }},
        {"DS41_W4_K8_UNLOCK", "1", kOn, [] {
            return b(!ds41::tp3_cost::w4_k8_unlock_from_env(1) && !ds41::tp3_cost::w4_k8_unlock_from_env(2) &&
                     !ds41::tp3_cost::w4_k8_unlock_from_env(3) && ds41::tp3_cost::w4_k8_unlock_from_env(4)); }},
        {"DS41_OFFLOAD_ROUTER_PRED", "1", kOn, [] {
            // 2 at two nodes.
            using ds41::router_pred::config_from_env;
            return config_from_env(1).enabled && !config_from_env(1).by_misses && config_from_env(2).by_misses ? std::string("1") : std::string("other"); }},
        {"DS41_OFFLOAD_ROUTER_PRED_K", "5", kValue, [] {
            // One node; 3 at two.
            using ds41::router_pred::config_from_env;
            return config_from_env(2).max_candidates == 3u ? n(int(config_from_env(1).max_candidates)) : std::string("other"); }},
        {"DS41_OFFLOAD_ROUTER_PRED_SKIP", "none", kValue, [] {
            const auto c = ds41::router_pred::config_from_env(1);
            std::string skipped;
            for (int l = 0; l <= ds41::router_pred::kLastLayer; ++l) if (!c.predicts(l, 1)) skipped += n(l) + " ";
            return skipped.empty() ? std::string("none") : skipped; }},
        {"DS41_OFFLOAD_ROUTER_PRED_REACH", "1", kValue, [] {
            return n(ds41::router_pred::config_from_env(1).two_layers ? 2 : 1); }},
        {"DS41_OFFLOAD_ROUTER_PRED_W2", "1", kOn, [] {
             // On at one node only.
             return b(ds41::router_pred::config_from_env(1).whole && !ds41::router_pred::config_from_env(2).whole); }},
        {"DS41_OFFLOAD_ROUTER_PRED_FIRST", "2", kOn, [] {
            // On at one and two nodes.
            const auto start = [](int w) { return static_cast<int>(ds41::router_pred::config_from_env(w).start); };
            return start(2) == start(1) && start(3) == 0 && start(4) == 0 ? n(start(1)) : std::string("other"); }},
        {"DS41_OFFLOAD_ROUTER_PRED_GATE4", "0", kOptIn, [] {
            // On at two nodes.
            const auto on = [](int w) { return ds41::router_pred::config_from_env(w).gate4; };
            return on(2) ? b(on(1)) : std::string("off at two nodes"); }},
        {"DS41_OFFLOAD_ROUTER_PRED_LEARN", "1", kOn, [] {
            // On at one node only.
            const auto on = [](int w) { return ds41::router_pred::config_from_env(w).learn; };
            return on(2) || on(3) || on(4) ? "other" : b(on(1)); }},
        {"DS41_OFFLOAD_ROUTER_PRED_TILE", "0", kOptIn, [] {
            return b(ds41::router_pred::config_from_env(1).tile || ds41::router_pred::config_from_env(2).tile); }},
        {"DS41_OFFLOAD_ROUTER_PRED_MIX", "0", kOptIn, [] {
            return b(ds41::router_pred::config_from_env(1).mix || ds41::router_pred::config_from_env(2).mix); }},
        {"DS41_OFFLOAD_DOORBELL_FIRST", "1", kOn, [] {
            // On at one node only.
            const auto on = [](int w) { return ds41::router_pred::doorbell_first_from(w, std::getenv("DS41_OFFLOAD_DOORBELL_FIRST")); };
            return on(2) || on(3) || on(4) ? "other" : b(on(1)); }},
        {"DS41_OFFLOAD_READ_AHEAD_TAIL", "1", kOn, [] {
            // On at one node only.
            const auto on = [](int w) { return ds41::tp2::resolve_read_ahead_tail(std::getenv("DS41_OFFLOAD_READ_AHEAD_TAIL"), ds41::tp::tp_feature_policy(w).read_ahead_tail); };
            return on(2) || on(3) || on(4) ? "other" : b(on(1)); }},
        {"DS41_OFFLOAD_READ_WINDOW", "1", kOn, [] { return b(ds41::tp2::resolve_read_window(std::getenv("DS41_OFFLOAD_READ_WINDOW"))); }},
        {"DS41_OFFLOAD_ALIGNED_READS", "1", kOn, [] {
            // On at one and two nodes, and only on a drive like the measured one.
            ds41::tp2::DriveCommandMap spark{};
            spark.one_nvme = spark.known = spark.blocks_fit = true;
            const auto on = [](int w, const ds41::tp2::DriveCommandMap& d) {
                return ds41::tp2::resolve_aligned_reads(w, std::getenv("DS41_OFFLOAD_ALIGNED_READS"), d) > 0u; };
            return on(1, spark) != on(2, spark) || on(3, spark) || on(4, spark) || on(1, {}) || on(2, {}) ? std::string("other") : b(on(1, spark)); }},
        {"DS41_TP2_COLD_SHIELD", "0", kOptIn, [] {
            using ds41::cold_shield::config_from_env;
            return b(config_from_env(1).enabled || config_from_env(2).enabled); }},
        {"DS41_TP2_COLD_SHIELD_TAU", "0.32", kValue, [] {
            return ds41::cold_shield::config_from_env(1).tau == 0.32f ? std::string("0.32") : std::string("other"); }},
        {"DS41_NVME_KV_VERIFY", "0", kTest, [] { return b(ds41::nvme_kv::TierConfig::from_env().verify_device); }},
        {"DS41_VERIFY_EXPERTS_SHA256", "0", kTest, {}, "src/runtime/22_init_lifecycle.cuh", "std::getenv(\"DS41_VERIFY_EXPERTS_SHA256\"); vsha && std::atoi(vsha) != 0"},
        {"DS41_VISION_CACHE_VERIFY", "0", kTest, {}, "front/src/vision_cache.rs", "env_mib(\"DS41_VISION_CACHE_VERIFY\", 0) != 0"},
        {"DS41_ENGRAM_STALL_LOG", "0", kTest, {}, "src/engine/07_engram_store.cuh", "stall_log_ = ds41::explicit_opt_in(\"DS41_ENGRAM_STALL_LOG\")"},
        {"DS41_ALLOW_NO_ENGRAM", "0", kTest, [] { return b(ds41::explicit_opt_in("DS41_ALLOW_NO_ENGRAM")); }},
        {"DS41_ALLOW_SYNTHETIC_VISION_PACK", "0", kTest, {}, api, "std::getenv(\"DS41_ALLOW_SYNTHETIC_VISION_PACK\")"},
        {"DS41_PROFILE_STEP", "0", kTest, {}, "front/src/main.rs", "env_u32(\"DS41_PROFILE_STEP\", 0) != 0"},
        {"DS41_PROFILE_RANK", "0", kTest, [] { return n(ds41::p36a::profile_rank(std::getenv("DS41_PROFILE_RANK"))); }},
        {"DS41_PROFILE_OPS", "0", kTest, {}, api, "const char* ops_env = std::getenv(\"DS41_PROFILE_OPS\")"},
        {"DS41_PROFILE_SKEW", "0", kTest, {}, mesh, "if (const char* ep = std::getenv(\"DS41_PROFILE_SKEW\"))"},
        {"DS41_PROFILE_EXPERTS", "0", kTest, {}, "src/runtime/22_init_lifecycle.cuh", "std::getenv(\"DS41_PROFILE_EXPERTS\")"},
        {"DS41_DSPARK_HEAD_BF16_REFINE", "1", kOn, [] {
            // On at one and two nodes only.
            using ds41::dspark_g16::env_refine_from_bf16;
            return env_refine_from_bf16(3) || env_refine_from_bf16(4) ? std::string("other") : b(env_refine_from_bf16(1) && env_refine_from_bf16(2)); }},
        {"DS41_TP1_DSPARK_FAST_MOE", "1", kOn, [] { return b(ds41::dspark_moe_m3::env_tp1_dspark_fast_moe()); }},
        {"DS41_TP1_DSPARK_EXPERT_CACHE", "50", kOn, {}, "include/ds41_dspark_expert_store.hpp", "inline constexpr int kDefaultPercent = 50;"},
        {"DS41_DSPARK_MK_L2_KEEP_MIB", "20", kOn, {}, "include/ds41_dspark_fast_body.cuh", "inline constexpr int kDefaultMkL2KeepMib = 20;"},
        {"DS41_DRAFT_VOCAB", "1", kOn, [] {
            using ds41::draft_vocab::env_mode; using ds41::draft_vocab::Mode;
            return b(env_mode(1) == Mode::On && env_mode(2) == Mode::On && env_mode(3) == Mode::On && env_mode(4) == Mode::On); }},
        {"DS41_TP2_COMPACT_SLOTS", "1", kOn, {}, "src/runtime/22_init_lifecycle.cuh", "!env_flag_default_on(\"DS41_TP2_COMPACT_SLOTS\")"},
        {"DS41_TP2_PREFILL_TMA", "1", kOn, [] {
             return b(ds41::tp2_prefill_tma::enabled_for(1152) && ds41::tp2_prefill_tma::enabled_for(2304));
         }},
        {"DS41_TP2_PREFILL_PIPE", "1", kOn, [] {
             // On at two nodes only.
             const char* const raw = std::getenv("DS41_TP2_PREFILL_PIPE");
             return ds41::tp2_prefill_tma::parse_pipe(raw, 2304) ? std::string("other") : b(ds41::tp2_prefill_tma::parse_pipe(raw, 1152)); }},
        {"DS41_TP2_PREFILL_TMA_ROWS", "768", kValue, [] { return n(ds41::tp2_prefill_tma::parse_min_rows(std::getenv("DS41_TP2_PREFILL_TMA_ROWS"), 1152)); }},
        {"DS41_TP2_WAVE_RESET", "0", kOptIn, [] { return b(ds41::tp2_prefill_tma::env_wave_reset()); }},
        {"DS41_TP2_WS_LOAN", "1", kOn, [] {
             ds41::tp2_ws::Mode mode{};
             return ds41::tp2_ws::parse_mode(std::getenv("DS41_TP2_WS_LOAN"), mode) ? n(static_cast<int>(mode)) : std::string("refused");
         }},
        {"DS41_TP2_WS_LOAN_ROWS", "640", kValue, [] {
             int rows = 0;
             return ds41::tp2_ws::parse_head_rows(std::getenv("DS41_TP2_WS_LOAN_ROWS"), rows) ? n(rows) : std::string("refused");
         }},
        {"DS41_TP2_SP_SCRATCH", "0", kOptIn, [] { return n(static_cast<int>(ds41::tp2_ws::sp_vote(std::getenv("DS41_TP2_SP_SCRATCH"), false, {}) >> 48)); }},
        {"DS41_TP2_PREFILL_SEED_ROWS", "1", kValue, [] {
             return n(ds41::tp2_wave_lm::parse_tp2_prefill_seed_rows_env(std::getenv("DS41_TP2_PREFILL_SEED_ROWS"), 1)); }},
        {"DS41_TP2_NEW_CHAT", "1", kOn, [] {
             const auto on = [](int w) { return ds41::tp2::parse_tp2_new_chat_env(std::getenv("DS41_TP2_NEW_CHAT"), w); };
             return on(2) || on(3) || on(4) ? "other" : b(on(1)); }},
        {"DS41_TP2_IDLE_LOAD", "1", kOn, [] {
             return n(ds41::tp2_idle::parse_per_layer(std::getenv("DS41_TP2_IDLE_LOAD"), 1) == ds41::tp2_idle::kPerLayer ? 1 : 0); }},
        {"DS41_TP2_HOLD_MIB", "1024", kValue, {}, "include/ds41_tp4_runtime.hpp", "inline constexpr uint32_t kDefaultHoldMiB               = 1024u;"},
        {"DS41_TP2_PREFILL_BANK_SLOTS", "48", kValue, {}, "include/ds41_tp4_runtime.hpp", // two nodes; one node: 20
         "inline constexpr uint32_t kTwoNodePrefillBankSlots      = 48u;"},
        {"DS41_TP2_DECODE_STREAM", "1", kOn, {}, "include/ds41_tp2_split_moe.cuh", "inline constexpr bool kTp2DecodeStreamDefault = true;"},
        {"DS41_TP2_STREAM_L2PF", "1", kOn, {}, "include/ds41_tp2_split_moe.cuh", "inline constexpr bool kTp2StreamL2pfDefault = true;"},
        {"DS41_TP2_PREFILL_LAYER_MAJOR", "0", kOptIn, {}, "include/ds41_tp2_prefill_wave_lm.cuh",
         "std::getenv(\"DS41_TP2_PREFILL_LAYER_MAJOR\"), false)"},
        {"DS41_STREAM_PRICES", "1", kOn, {}, "include/ds41_c1_tree_cost_v2.hpp",
         "parse_bool(\"DS41_STREAM_PRICES\", true)"},
        {"DS41_SAMPLED_STREAM_PLAN", "1", kOn, {}, "include/ds41_c1_tree_cost_v2.hpp",
         "parse_bool(\"DS41_SAMPLED_STREAM_PLAN\", world != 4)"},
        {"DS41_SAMPLED_SIBLING", "1", kOn, {}, "include/ds41_c1_tree_cost_v2.hpp",
         "parse_bool(\"DS41_SAMPLED_SIBLING\", true)"},
        {"DS41_TP2_C1_PLANNER_DEPTH", "1", kOn, [] {
             // On at two nodes only.
             using ds41::tp2::PlannerDepth;
             return b(ds41::tp2::c1_planner_depth_from_env(2) == PlannerDepth::Always &&
                      ds41::tp2::c1_planner_depth_from_env(1) == PlannerDepth::Never); }},
        {"DS41_OFFLOAD_ROW_PLAN", "11", kValue, [] {
             // One node: kGroupPrices(1) | kBudgetPrices(2) | kNarrowMany(8) = 11.
             // Two nodes: kBudgetPrices(2). Three and four have no experts on NVMe (0).
             using ds41::offload_price::row_plan_from_env;
             return row_plan_from_env(2) == 2u && row_plan_from_env(3) == 0u && row_plan_from_env(4) == 0u
                 ? n(static_cast<int>(row_plan_from_env(1))) : std::string("other");
         }},
        {"DS41_OFFLOAD_TAIL_PRICE", "0", kOptIn, [] { return b(ds41::tp2::DynamicKConfig::for_world(1).tail_price); }},
        {"DS41_TP2_EVICTION", "corouted-next", kValue, [] {
             // The same on two nodes.
             ds41::tp2::EvictionPolicy p{}, p2{};
             const bool ok = ds41::tp2::parse_eviction_policy(nullptr, 1, p) && ds41::tp2::parse_eviction_policy(nullptr, 2, p2) &&
                             p2 == p;
             return std::string(ok ? ds41::tp2::eviction_policy_name(p) : "other");
         }},
        {"DS41_TP2_CAP_PROFILE", "routed", kValue, [] {
             // The same on two nodes.
             using ds41::tp2_budget::default_cap_profile;
             const bool ok = default_cap_profile(2) == default_cap_profile(1);
             return std::string(ok ? ds41::tp2_budget::cap_profile_name(default_cap_profile(1)) : "other");
         }},
        {"DS41_TP2_EARLY_PROMOTE", "1", kOn, {}, "include/ds41_tp2_split_moe.cuh", ": world_size == 1;"}, // off at two nodes
        {"DS41_TP2_PROMO_STREAM", "1", kOn, [] { return up_to_two_nodes([](int w) { return ds41::tp2_split_moe::promo_stream_on(true, w, std::getenv("DS41_TP2_PROMO_STREAM")); }); }},
        {"DS41_TP2_COLD_BESIDE", "1", kOn, [] { return up_to_two_nodes([](int w) { return ds41::tp2_split_moe::cold_beside_on(true, w, std::getenv("DS41_TP2_COLD_BESIDE")); }); }},
        {"DS41_OFFLOAD_KEEP_GUESSES", "0", kOptIn, [] { return b(ds41::tp2::keep_guesses_from_env(1, std::getenv("DS41_OFFLOAD_KEEP_GUESSES"))); }},
        {"DS41_TP1_ROTATE_SLOTS", "8", kOn, [] {
             // At one node only.
             const auto slots = [](int w) { return ds41::tp2::rotate_slots_from_env(w, std::getenv("DS41_TP1_ROTATE_SLOTS")); };
             return slots(2) != 0u || slots(4) != 0u ? std::string("other") : n(slots(1));
         }},
        {"DS41_TP1_ROTATE_BEHIND_MIB", "0", kOptIn, [] { return n(ds41::tp2::rotate_behind_from_env(std::getenv("DS41_TP1_ROTATE_BEHIND_MIB")) >> 20); }},
        {"DS41_TP1_ROTATE_IDLE", "0", kOptIn, {}, "src/runtime/22_init_lifecycle.cuh", "idle && std::strcmp(idle, \"1\") == 0 &&"},
        {"DS41_TP2_ENGRAM_IN_WAIT", "2", kOn, [] {
             // On at one node only.
             const auto level = [](int w) { return ds41::early_work::engram_in_wait_level(w, ds41::early_work::kAll, std::getenv("DS41_TP2_ENGRAM_IN_WAIT")); };
             return level(2) == 0 && level(3) == 0 && level(4) == 0 ? n(level(1)) : std::string("on at more than one node"); }},
        {"DS41_TP2_COMBINE_TX", "1", kOn, [] { return only_at_two_nodes([](int w) { return ds41::tp2_split_moe::combine_tx_on(w, std::getenv("DS41_TP2_COMBINE_TX")); }); }},
        {"DS41_TP2_LOOKAHEAD_MAX", "4", kValue, [] { return n(ds41::tp2::resolve_lookahead_max(std::getenv("DS41_TP2_LOOKAHEAD_MAX"), /*is_mode_a=*/true, /*world_size=*/2)); }},
        {"DS41_TP1_LAYER_MAJOR", "1", kOn, [] {
             // On at one node only.
             using ds41::tp1_lm::max_subchunks_from_env;
             return b(max_subchunks_from_env(1) > 0 && max_subchunks_from_env(2) == 0 && max_subchunks_from_env(4) == 0);
         }},
        {"DS41_TP2_LAYER_MAJOR", "0", kOptIn, [] { return b(ds41::tp1_lm::max_subchunks_from_env(2) > 0); }},
        {"DS41_TP1_LAYER_MAJOR_MAX_SUBCHUNKS", "4", kValue, [] { return n(ds41::tp1_lm::max_subchunks_from_env(1)); }},
        {"DS41_PREFILL_JOIN_CHUNKS", "1", kOn, [] {
             // On at one node only.
             using ds41::tp2_prefill_tma::join_from_env;
             return b(join_from_env(1) && !join_from_env(2));
         }},
        {"DS41_TP1_BLOCK_W2", "0", kOptIn, [] {
            return b(ds41::tp2_prefill_tma::parse_block_w2(std::getenv("DS41_TP1_BLOCK_W2"), 1, true)); }},
        {"DS41_PREFILL_COPY_COLD", "1", kOn, [] {
             // On at one node only.
             using namespace ds41::tp1_lm;
             return b(copy_slots_from_env(1) == kCopySlots && copy_slots_from_env(2) == 0);
         }},
        {"DS41_PREFILL_SHARED_COPY", "0", kOptIn, [] { return b(ds41::tp2_prefill_tma::shared_copy_range(1, std::getenv("DS41_PREFILL_SHARED_COPY"), 4096u, 1u, 8192u).begin != 0u); }},
        {"DS41_TP1_LAYER_MAJOR_TAIL", "1", kOn, [] {
             // On at one node only.
             using ds41::tp1_lm::short_tail_from_env;
             return b(short_tail_from_env(1) && !short_tail_from_env(2) && !short_tail_from_env(4));
         }},
        {"DS41_TP1_ENGRAM_AHEAD", "0", kOptIn, [] { return n(ds41::tp1_lm::engram_ahead_from_env()); }},
        {"DS41_ENGRAM_COMMIT_POOL", "0", kOptIn, {}, "src/engine/07_engram_store.cuh", "explicit_opt_in(\"DS41_ENGRAM_COMMIT_POOL\")"},
        {"DS41_TP1_ENGRAM_IDLE", "4", kOn, [] { return n(ds41::engram::idle_readers_from_env()); }},
        {"DS41_PREFILL_SHARED", "4", kValue, [] {
            // One node; 0 at two.
            using ds41::shared_prefill::max_parts_from_env;
            return max_parts_from_env(2) == 0 ? n(max_parts_from_env(1)) : std::string("other"); }},
        {"DS41_DECODE_SHARE", "33", kValue, [] {
            // One node; 0 with more.
            using ds41::decode_share::percent_from_env;
            return percent_from_env(2) == 0 && percent_from_env(4) == 0 ? n(percent_from_env(1)) : std::string("other"); }},
        {"DS41_DECODE_TURNS", "0", kOptIn, [] { return n(ds41::decode_turns::chats(1, std::getenv("DS41_DECODE_TURNS"))); }},
        {"DS41_DECODE_TURN_MS", "0", kValue, [] { return n(ds41::decode_turns::turn_ms(std::getenv("DS41_DECODE_TURN_MS"))); }},
        {"DS41_TP2_PROFILE_NVME", "0", kTest, {}, "include/ds41_tp2_nvme_proxy.hpp", "std::getenv(\"DS41_TP2_PROFILE_NVME\")"},
        {"DS41_PREFILL_WAVE_TRACE", "0", kTest, {}, "src/runtime/26b_tp2_prefill_waves.cuh", "std::getenv(\"DS41_PREFILL_WAVE_TRACE\")"},
        {"DS41_TEST_ONE_W2_ROOM", "0", kTest, {}, "include/ds41_tp2_one_w2.hpp", "std::getenv(\"DS41_TEST_ONE_W2_ROOM\")"},
        {"DS41_TEST_PREFILL_READ_FAULT", "0", kTest, {}, "include/ds41_tp2_prefill_wave_lm.cuh", "std::getenv(\"DS41_TEST_PREFILL_READ_FAULT\")"},
        {"DS41_TEST_IDLE_LOAD_FAULT", "0", kTest, {}, "src/runtime/26d_tp2_idle_load.cuh", "std::getenv(\"DS41_TEST_IDLE_LOAD_FAULT\")"},
        {"DS41_PREFILL_STREAM", "1", kOn, [] { return b(ds41::tp2_wave_lm::env_prefill_stream()); }},
        {"DS41_PREFILL_EARLY_W13", "0", kOptIn, [] {
             return n(static_cast<int>(ds41::tp2_wave_lm::early_w13_vote(std::getenv("DS41_PREFILL_EARLY_W13")) >> 3)); }},
        {"DS41_PREFILL_FEW_GUESSES", "0", kOptIn, {}, "src/runtime/22_init_lifecycle.cuh",
         "resolve_clamped_u32_env(std::getenv(\"DS41_PREFILL_FEW_GUESSES\"), 0u, 0u, 16384u)"},
        {"DS41_PREFILL_SEED_BESIDE", "0", kOptIn, {}, "src/runtime/22_init_lifecycle.cuh",
         "resolve_clamped_u32_env(std::getenv(\"DS41_PREFILL_SEED_BESIDE\"), 0u, 0u, 16384u)"},
        {"DS41_TP2_PREFILL_ONE_W2", "1", kOn, [] {
             // On at two nodes only.
             using namespace ds41::tp2_one_w2;
             const auto at = [](int world) { return ds41::tp::tp_feature_policy(world).one_w2; };
             if (at(1) || !at(2) || at(3) || at(4)) return std::string("other");
             return b(env_min_rows() == kMinRowsDefault); }},
        {"DS41_PREFILL_SHARED_BEHIND_AG", "0", kOptIn, [] { return b(ds41::tp2_wave_lm::env_prefill_shared_behind_ag()); }},
        {"DS41_PREFILL_W2_GROUP", "1", kOn, [] {
             // On at two and four nodes; off at one and three.
             const auto at = [](int world) { return ds41::w2_group::env_switch(ds41::tp::tp_feature_policy(world).w2_groups); };
             return at(1) || at(3) || !at(4) ? std::string("other") : b(at(2)); }},
        {"DS41_TP2_PREFILL_W2_HINTS", "1", kOn, [] { return b(ds41::tp2_one_w2::env_hints()); }},
        {"DS41_CED_TAIL_ROWS", "0", kValue, [] {
             // On at two nodes only.
             using ds41::ced_tail::mask_from_env;
             return mask_from_env(2) == 7 && mask_from_env(3) == 0 && mask_from_env(4) == 0
                        ? n(mask_from_env(1)) : std::string("other"); }},
        {"DS41_PP_PROFILE", "0", kTest, [] { return n(ds41::pp_prof::env_pp_profile_level()); }},
        {"DS41_PROFILE_PREFILL", "0", kTest, [] { return n(ds41::pp_prof::env_pp_profile_level()); }},
        {"DS41_DECODE_STAGE_PROF", "0", kTest, {}, "src/runtime/22_init_lifecycle.cuh", "p36a::profile_enabled(std::getenv(\"DS41_DECODE_STAGE_PROF\")"},
        {"DS41_P38A_PROF", "0", kTest, [] { return b(ds41::p38a::detail()); }},
        {"DS41_PREFILL_ROW_SPLIT_FORCE", "0", kTest, {}, "include/ds41_prefill_superbatch.cuh", "if (e[0] != '\\0' && std::atoi(e) != 0) cfg.policy = RowSplitPolicy::kForceMinK;"},
        {"DS41_FORCE_HOST_SLAB", "0", kTest, {}, "src/pack_vmm_loader.cpp", "!(force_host_env && std::strcmp(force_host_env, \"1\") == 0)"},
        {"DS41_TRACE_DUMP_PATH", "0", kTest, {}, "include/ds41_res16_adapter.hpp", "std::getenv(\"DS41_TRACE_DUMP_PATH\")"},
        {"DS41_SPEC_TRACE", "0", kTest, {}, "include/ds41_spec_trace.hpp", "std::getenv(\"DS41_SPEC_TRACE\")"},
        {"DS41_SPEC_TRACE_ROOT", "0", kTest, {}, "include/ds41_spec_trace.hpp", "std::getenv(\"DS41_SPEC_TRACE_ROOT\")"},
        {"DS41_REDRAW_TEST", "0", kTest, [] { return b(ds41::grammar::env_redraw_test()); }},
        {"DS41_W4_PRUNE_STATS", "0", kTest, [] { return b(ds41::routing::env_w4_prune_stats_enabled()); }},
        {"DS41_C1_SPEC_STATS", "0", kTest, [] { return b(ds41::c1::C1AdaptConfig::from_env().spec_stats); }},
    };
}

int g_fail = 0;
void fail(const std::string& what) { std::printf("FAIL: %s\n", what.c_str()); ++g_fail; }

std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fail("cannot read " + path + " (run from the repository root)"); return {}; }
    return {std::istreambuf_iterator<char>(f), {}};
}

void check_defaults(const std::vector<Row>& rows) {
    for (const auto& r : rows) ::unsetenv(r.name);
    std::set<std::string> seen;
    for (const auto& r : rows) {
        if (!seen.insert(r.name).second) fail(std::string("duplicate row ") + r.name);
        if (r.kind == kTest && std::string(r.value) != "0") fail(std::string(r.name) + " is test only but not off");
        if (r.kind == kOptIn && std::string(r.value) != "0") fail(std::string(r.name) + " is opt-in but not off");
        if (r.kind == kOn && std::string(r.value) == "0") fail(std::string(r.name) + " must ship on");
        if (r.read) {
            const std::string got = r.read();
            if (got != r.value) fail(std::string(r.name) + ": built-in default is " + got + ", the table says " + r.value);
        } else if (slurp(r.file).find(r.text) == std::string::npos) {
            fail(std::string(r.name) + ": " + r.file + " no longer contains: " + r.text);
        }
    }
}

// Rows `| `NAME` | `value` | kind | ...` between the two markers of docs/tuning.md.
void check_docs(const std::vector<Row>& rows) {
    const std::string doc = slurp("docs/tuning.md");
    const size_t a = doc.find("<!-- shipped-defaults:begin -->"), z = doc.find("<!-- shipped-defaults:end -->");
    if (a == std::string::npos || z == std::string::npos || z < a) return fail("docs/tuning.md has no shipped-defaults table");
    std::istringstream in(doc.substr(a, z - a));
    const std::regex row(R"(^\| `(DS41_[A-Z0-9_]+)` \| `([^`]+)` \| ([a-z-]+(?: only)?) \|.*)");
    std::set<std::string> docs, code;
    std::string line;
    std::smatch m;
    while (std::getline(in, line)) {
        const bool other = line.empty() || line.rfind("<!--", 0) == 0 || line.rfind("| Variable |", 0) == 0 || line.rfind("| :--", 0) == 0;
        if (std::regex_match(line, m, row)) docs.insert(m[1].str() + " = " + m[2].str() + " (" + m[3].str() + ")");
        else if (!other) fail("docs/tuning.md, not a row of the shipped defaults: " + line.substr(0, 80));
    }
    for (const auto& r : rows) code.insert(std::string(r.name) + " = " + r.value + " (" + kKindName[r.kind] + ")");
    for (const auto& s : code) if (!docs.count(s)) fail("docs/tuning.md misses: " + s);
    for (const auto& s : docs) if (!code.count(s)) fail("only in docs/tuning.md: " + s);
}

// Every row of a table needs as many cells as the header, or GitHub shows it in the wrong columns. The tables here have a
// bar at both ends.
void check_doc_tables() {
    const auto cells = [](const std::string& s) { // -1: no bar at one of the ends
        long bars = 0;
        bool last = false;
        for (size_t i = 0; i < s.size(); ++i) {
            last = s[i] == '|' && (i == 0 || s[i - 1] != '\\');
            if (last) ++bars;
        }
        return !s.empty() && s[0] == '|' && last ? bars - 1 : -1L;
    };
    const std::regex separator(R"(^\|?[ :|-]*-[ :|-]*\|[ :|-]*$)");
    for (const auto& e : std::filesystem::directory_iterator("docs")) {
        if (e.path().extension() != ".md") continue;
        std::istringstream in(slurp(e.path().string()));
        std::string line, before;
        long header = 0; // cells of this table, 0 outside of one
        bool code = false;
        for (int n = 1; std::getline(in, line); ++n) {
            line.erase(0, line.find_first_not_of(" \t"));
            line.erase(line.find_last_not_of(" \t\r") + 1);
            if (line.rfind("```", 0) == 0) code = !code;
            if (code || line.empty() || line[0] == '<') header = 0;
            else if (header == 0 && std::regex_match(line, separator)) header = cells(before);
            if (header != 0 && (header < 0 || cells(line) != header)) {
                fail(e.path().string() + ":" + std::to_string(n) + " has other cells than the header: " + line.substr(0, 60));
                header = std::max(header, 0L);
            }
            before = line;
        }
    }
}

void check_unlisted_test_switches(const std::vector<Row>& rows) {
    // Names that match the pattern but configure a production feature or are read by tests only.
    const std::set<std::string> not_switches = {
        "DS41_SPEC_VERIFY_MODE", "DS41_PROFILED_BUDGET", "DS41_PROFILED_BUDGET_MAX_C",
        "DS41_PROFILED_BUDGET_MAX_M", "DS41_PROFILED_BUDGET_TABLE",
        "DS41_BENCH_TOKENIZER"};
    std::set<std::string> listed;
    for (const auto& r : rows) listed.insert(r.name);
    const std::regex var("\"(DS41_[A-Z0-9_]+)\"");
    const std::regex suspicious("(^|_)(TEST|DEBUG|UNSAFE|FAULT|DIGEST|SWEEP|VERIFY|SYNTHETIC|ALLOW|PROF|PROFILE|PROFILED|TRACE|DUMP|INJECT|BENCH|LOG|FORCE)(_|$)");
    namespace fs = std::filesystem;
    for (const char* dir : {"include", "src", "front/src"}) {
        for (const auto& e : fs::recursive_directory_iterator(dir)) {
            if (!e.is_regular_file()) continue;
            const std::string text = slurp(e.path().string());
            for (std::sregex_iterator it(text.begin(), text.end(), var), end; it != end; ++it) {
                const std::string name = (*it)[1].str();
                if (std::regex_search(name, suspicious) && !listed.count(name) && !not_switches.count(name)) {
                    fail(name + " (" + e.path().string() + ") looks like a test switch: add it to the table");
                    listed.insert(name);
                }
            }
        }
    }
}

void check_recipe(const std::vector<Row>& rows) {
    const std::string conf = slurp("scripts/cluster.conf.example");
    for (const auto& r : rows) {
        const size_t at = conf.find(std::string(r.name) + "=");
        if (at == std::string::npos) continue;
        const std::string v = conf.substr(at + std::string(r.name).size() + 1u, 1u);
        if (r.kind == kTest) fail(std::string("cluster.conf.example sets ") + r.name);
        if (r.kind == kOn && v == "0") fail(std::string("cluster.conf.example switches off ") + r.name);
    }
}

} // namespace

// Longer chunks are off with another value than the shipped one, so the two lists must not drift apart. The table has the
// value of DS41_PREFILL_SHARED for one node.
void check_long_chunk_settings(const std::vector<Row>& rows) {
    for (const auto& s : ds41::kLongChunkSettings) {
        for (const Row& r : rows) {
            if (std::string(r.name) != s.name || std::string(s.name) == "DS41_PREFILL_SHARED") continue;
            if (std::string(r.value) != s.shipped) fail(std::string(s.name) + ": kLongChunkSettings has " + s.shipped);
        }
    }
    if (ds41::shared_prefill::max_parts(2, nullptr) != 0) fail("DS41_PREFILL_SHARED: kLongChunkSettings has 0 for two nodes");
}

extern char** environ;

// Step times that the draft planner of one stream starts with. A change at one number of nodes must not reach the others.
static void check_step_times() {
    namespace price = ds41::tp3_cost;
    using Tree = ds41::c1::TreeCostV2Config;
    std::vector<std::string> names;
    for (char** e = environ; *e; ++e) {
        const std::string s = *e;
        if (s.rfind("DS41_", 0) == 0) names.push_back(s.substr(0, s.find('=')));
    }
    for (const auto& name : names) ::unsetenv(name.c_str());
    const auto digest = [](int world) {
        return Tree::from_env(world <= 2 ? price::offload_scale_from_env(world) : price::from_env(world), world).digest_u64();
    };
    const uint64_t want[] = {0xd285745671d13800ULL, 0xb6393dee96f676c0ULL, 0x6db4e0e01c3631aaULL, 0x8e1b992492841cc7ULL};
    for (int world = 1; world <= 4; ++world) {
        if (digest(world) != want[world - 1]) fail("other step times of one stream at " + std::to_string(world) + " nodes");
    }
}

int main() {
    const auto rows = table();
    check_long_chunk_settings(rows);
    check_defaults(rows); // clears the environment
    check_step_times();
    check_docs(rows);
    check_doc_tables();
    check_unlisted_test_switches(rows);
    check_recipe(rows);
    if (g_fail) return 1;
    std::printf("PASS: test_shipped_defaults_host (%zu defaults)\n", rows.size());
    return 0;
}
