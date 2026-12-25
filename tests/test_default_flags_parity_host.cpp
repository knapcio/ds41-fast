// Verifies the header-exposed C++ production defaults (when DS41_* env vars
// are unset) against the release recipe, plus strict override handling. The
// recipe matches the legacy 48-flag profile except DS41_C1_GPU_PIPELINE, which
// is now opt-in.
// (Runtime-TU-only flags such as DS41_BATCH_INVARIANT_EXACT, DS41_CDFP16_RS,
// DS41_PP_FUSE_P43B, DS41_LONGCTX_CERT_PRUNE, DS41_PB_CERT_BV,
// DS41_PREFILL_CHUNK, and DS41_PROFILE_* are compiled in src/runtime/ and
// src/engine/.)

#include "ds41_block_verify.hpp"
#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_c1_decode.hpp"
#include "ds41_c1_gpu_pipeline.cuh"
#include "ds41_c1_opt_tree.hpp"
#include "ds41_c1_routing_tree.hpp"
#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_ced_w2_tiled.cuh"
#include "ds41_conc_unify.hpp"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_decode_graph.hpp"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_dspark_head_g16.hpp"
#include "ds41_dspark_packed_head.hpp"
#include "ds41_early_work.hpp"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_engram_hot_cache.hpp"
#include "ds41_engram_p32k_double_buf.hpp"
#include "ds41_engram_queue_lookahead.hpp"
#include "ds41_force_prefill_fast.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_hybrid_toprace.hpp"
#include "ds41_kv_layout.hpp"
#include "ds41_l2pf_windows.hpp"
#include "ds41_lmhead_g16_rt.hpp"
#include "ds41_mhc_behind_ar.hpp"
#include "ds41_mhc_sharded.hpp"
#include "ds41_moe_tetris.hpp"
#include "ds41_multislot_sync.hpp"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_predraft_compact.hpp"
#include "ds41_prefill_pair_run.hpp"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w1w3_pipe.cuh"
#include "ds41_prefill_w2_cdfp16_plan.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_prefill_w2_reuse_policy.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_profiled_budget.hpp"
#include "ds41_ring4_opt.hpp"
#include "ds41_router_l2_prefetch.hpp"
#include "ds41_sched.hpp"
#include "ds41_spec.hpp"
#include "ds41_wormhole_roce.hpp"
#include "ds41_ytree_cont.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <tuple>
#include <utility>

int main() {
    // Clear every promoted/default env var from the legacy 48-flag cluster.conf.example.
    const char* cleared[] = {
        "DS41_BATCH_INVARIANT_EXACT",
        "DS41_KV_PACKED_ONLY",
        "DS41_CDFP16_RS",
        "DS41_W2_DIRECT_MR_CDFP16",
        "DS41_SPEC_MEM",
        "DS41_PREFIX_PARK",
        "DS41_PREFIX_CLASS_MIN_M",
        "DS41_C64_K0_MIN_SLOTS",
        "DS41_P41B_DENSE",
        "DS41_DSPARK_HEAD_PACKED5",
        "DS41_INLINE_W2_SCALES",
        "DS41_C1_GPU_PIPELINE",
        "DS41_C1_ROUTING_TREE",
        "DS41_C1_TREE_COST_V2",
        "DS41_C1_TREE_MAX_FORKS",
        "DS41_C1_ROUTING_HURDLE_TPS",
        "DS41_C1_TREE_GLOBAL_TPS",
        "DS41_YTREE_FORK_CONT",
        "DS41_YTREE_FORK_MAX_LEN",
        "DS41_DSPARK_INGRAPH_YCONT",
        "DS41_C1_P43D",
        "DS41_CED_P42D",
        "DS41_CED_P42D_FUSE_SHARED",
        "DS41_CED_W2_P24B_MIN_M",
        "DS41_PP_M1_P24B",
        "DS41_PP_W1W3_P43A",
        "DS41_PP_FUSE_P43B",
        "DS41_W2_P24A_WEIGHT_REUSE",
        "DS41_LONGCTX_CERT_PRUNE",
        "DS41_ENGRAM_DRAFT_PREFETCH_FORKS",
        "DS41_PROFILED_BUDGET",
        "DS41_CONC_UNIFY",
        "DS41_KV_VMM",
        "DS41_PREFILL_SLICE",
        "DS41_PREFILL_SLICE_ADAPTIVE",
        "DS41_B18_BUDGET_C4",
        "DS41_B18_BUDGET_C8",
        "DS41_B18_CUTOFF_C4",
        "DS41_B18_CUTOFF_C8",
        "DS41_B18_CUTOFF_C16",
        "DS41_B18_LEAD_CUTOFF",
        "DS41_B18_STRAGGLER_FLOOR",
        "DS41_MOE_TETRIS_BASE_MS",
        "DS41_ENGRAM_DRAFT_PF_INFLIGHT",
        "DS41_ENGRAM_DRAFT_PF_DEPTH",
        "DS41_DECODE_EVICT_FIRST",
        "DS41_ENGRAM_PRIO_L1",
        "DS41_SPEC_VERIFY_MODE",
        "DS41_PB_CERT_BV",
        "DS41_GSAMPLE_TOP8",
        "DS41_BAYES_TOP16",
        "DS41_HYBRID_TOPRACE",
        "DS41_PREFILL_HYBRID_16K_W1W3",
        "DS41_C1_W1W3",
        "DS41_C1_W2",
        "DS41_ROUTER_SHARED_LDG256",
        "DS41_ROUTER_SORT4",
        "DS41_TP3_ROUTER_ONE_WAVE",
        "DS41_ROUTER_SHARED_M32_PDL",
        "DS41_MOE_REDASYNC_FAST_M8",
        "DS41_RING4_WORMHOLE_PAIRED_RS",
        "DS41_BUDGET_FINISH_WEIGHT",
        "DS41_C1_K8_UNLOCK_TP3",
        "DS41_TP3_ROUTER_RANK2",
        "DS41_TP3_CYCLIC3_CED",
        "DS41_TP3_QTAIL_HEADS",
        "DS41_PREFILL_CSA2_PRUNE",
        "DS41_PF_CSA2_PRUNE",
        "DS41_DECODE_M32_FAST",
        "DS41_FORCE_PREFILL_FAST",
        "DS41_PREFILL_W1W3_PIPE",
        "DS41_PREFILL_W1W3_PIPE_SINGLE",
        "DS41_PREFILL_FA_FAST_START",
        "DS41_PREFILL_INDEXER_Q8",
        "DS41_H16_HOIST_SHARED_W2_A",
        "DS41_MHC_BEHIND_AR",
        "DS41_MHC_SIDE_STREAM",
        "DS41_MHC_SIDE_STREAM_PREFILL",
        "DS41_GRAPH_NODE_PRIO",
        "DS41_MHC_SHARDED",
        "DS41_L2PF_WINDOWS",
        "DS41_L2PF_W1_WQB_TAIL",
        "DS41_L2PF_W1_TAIL_MIN_M",
        "DS41_TP3_WQB_FULL_L2PF",
        "DS41_DSPARK_WAIT_L2PF",
        "DS41_ENGRAM_QUEUE_LOOKAHEAD",
        "DS41_ENGRAM_P32K_DOUBLE_BUF",
        "DS41_W2_DECOUPLED_TX_UNIFIED",
        "DS41_PREFILL_MULTI_PAIR_CMD",
        "DS41_ATTN_WINDOW_L2PF",
        "DS41_ATTN_L2PF_MB",
        "DS41_ATTN_L2PF_CTAS",
        "DS41_ATTN_L2PF_PACE_NS",
        "DS41_ATTN_L2PF_LATE_JOIN",
        "DS41_ATTN_L2PF_MAX_M",
        "DS41_Z2B_BULK_L2_PREFETCH",
        "DS41_WPR_NO_STALE_PROMO",
        "DS41_C1_DUAL_CONF_CUTOFF",
        "DS41_C1_DUAL_CONF_C",
        "DS41_C1_DUAL_CONF_P",
        "DS41_C1_DUAL_CONF_MAX_TEMP",
        "DS41_C1_C2T_CALIB",
        "DS41_C1_OPT_TREE",
        "DS41_W4_PRUNE_STATS",
        "DS41_C1_ADAPT_DEPTH",
        "DS41_C1_ADAPT_MAX_K",
        "DS41_C1_PLD",
        "DS41_C1_PLD_STOCHASTIC",
        "DS41_C1_PLD_MIN_MATCH",
        "DS41_C1_PLD_MIN_TOKENS",
        "DS41_C1_SPEC_STATS",
        "DS41_LMHEAD_PDL",
        "DS41_KV_BATCH_SNAPSHOT",
        "DS41_DSPARK_PROLOGUE_COMMIT_FIX",
        "DS41_DSPARK_K7_PROTECT_MASK",
        "DS41_DSPARK_C8_ADAPT_BLK",
        "DS41_DSPARK_C2_ADAPT_K7",
        "DS41_CONC_UNIFY",
        "DS41_C1_RDMA_STRIPE",
        "DS41_LMHEAD_G16",
        "DS41_LMHEAD_G16_MAX_M",
        "DS41_DECODE_M64_FAST",
        "DS41_DECODE_M192_FAST",
        "DS41_DSPARK_HEAD_G16",
        "DS41_DSPARK_PREP_FAST",
        "DS41_EARLY_WORK",
        "DS41_MULTISLOT_SYNC_OPT",
        "DS41_PREFILL_SRTF",
        "DS41_C64_COPY_ONLY",
        "DS41_DECODE_MAX_M",
        "DS41_CSA2_SHARED_BIGM",
        "DS41_PREFIX_INFLIGHT_SHARE",
        "DS41_PREFIX_MICRO_CONT",
    };
    for (const char* k : cleared) unsetenv(k);

    // 1. Verify exact parity with the legacy 48-flag release profile when unset.
    assert(ds41::kv_layout::kv_packed_only_from_env() == true);
    assert(ds41::prefill_p16l::env_w2_direct_mr_cdfp16() == false);
    assert(ds41::explicit_opt_in("DS41_SPEC_MEM") == false);
    assert(ds41::default_on_unless_zero("DS41_PREFIX_PARK") == true);
    assert(ds41::prefix_resume::class_min_override_from_env() == 1025);
    assert(ds41::GlobalScoredPrefixBudget::c64_k0_min_slots() == 0);
    assert(ds41::decode_fused::dense_load_mode() == ds41::decode_fused::DenseLoad::Wide);
    assert(ds41::p37d::env_dspark_head_packed5() == true);
    assert(ds41::decode_moe_lpt::inline_w2_enabled() == true);
    assert(ds41::c1_pipe::enabled() == false);
    assert(ds41::c1::default_on(std::getenv("DS41_C1_ROUTING_TREE")) == true);
    assert(ds41::c1::TreeCostV2Config::from_env().enabled == true);
    assert(ds41::c1::TreeCostV2Config::from_env().digest_u64() != 0ULL);
    assert(ds41::c1::TreeCostV2Config::from_env().plant_id == false);
    assert(ds41::gumbel_top8::env_c1_tree_max_forks(true) == 1);
    assert(ds41::routing::env_hurdle({}).emit_q24 ==
           ds41::top16_bayes::RenewalRate::from(90.f, 1000000).emit_q24);
    assert(ds41::ytree_p28a::YTreeForkContConfig::from_env().enabled == true);
    const auto top8 = ds41::gumbel_top8::parse_top8_switch_config_env();
    assert(top8.enabled == true);
    assert(top8.bayes_top16 == true);
    assert(top8.hybrid_toprace == false);
    assert(top8.ingraph_ycont == 2);
    assert(ds41::c1::default_on(std::getenv("DS41_C1_P43D")) == true);
    assert(ds41::ced_w2_p24b::env_p42d_fuse_shared() == true);
    assert(ds41::ced_w2_p24b::env_ced_w2_p24b_min_m() == 320);
    assert(ds41::ced_w2_p24b::env_m1_p24b() == false);
    assert(ds41::prefill_w1w3_p24d::env_w1w3_p43a() == true);
    assert(ds41::p37b::reuse_w2_weights() == true);
    assert(ds41::engram_dpf::draft_forks_enabled(std::getenv("DS41_ENGRAM_DRAFT_PREFETCH_FORKS")) == true);
    assert(ds41::GlobalScoredPrefixBudget::row_budget(4, 3) == 20);
    assert(ds41::GlobalScoredPrefixBudget::row_budget(8, 3) == 24);
    // v0.7.9: no draft limit for a request ahead of its peers. The cap lives in two places (verify
    // budget and pre-draft pass); both must be off, or drafts are still withheld before drafting.
    const auto lead = ds41::GlobalScoredPrefixBudget::parse_env_straggler_config();
    assert(lead.lead_cutoff == 0 && lead.floor == 1.0f);
    assert(ds41::predraft_p27d::StragglerLeadParams::from_env().lead_cutoff == 0);
    assert(ds41::predraft_p27d::StragglerLeadParams{}.lead_cutoff == ds41::GlobalScoredPrefixBudget::kDefaultLeadCutoff);
    setenv("DS41_B18_LEAD_CUTOFF", "16", 1);
    setenv("DS41_B18_STRAGGLER_FLOOR", "0.02", 1);
    assert(ds41::GlobalScoredPrefixBudget::parse_env_straggler_config().lead_cutoff == 16);
    assert(ds41::GlobalScoredPrefixBudget::parse_env_straggler_config().floor == 0.02f);
    assert(ds41::predraft_p27d::StragglerLeadParams::from_env().lead_cutoff == 16);
    unsetenv("DS41_B18_LEAD_CUTOFF");
    unsetenv("DS41_B18_STRAGGLER_FLOOR");
    const auto tetris = ds41::moe_tetris::TetrisConfig::from_env();
    assert(std::fabs(tetris.base_ms - 13.5f) < 1e-6f);
    assert(std::fabs(tetris.cutoff_c4 - 0.55f) < 1e-6f);
    assert(std::fabs(tetris.cutoff_c8 - 0.60f) < 1e-6f);
    assert(std::fabs(tetris.cutoff_c16 - 0.62f) < 1e-6f);
    assert(ds41::engram::engram_prio_l1_mode_from_env() == 2);
    assert(ds41::bverify::parse_spec_verify_policy_env() == ds41::bverify::SpecVerifyPolicy::Gumbel);
    assert(ds41::pingpong::PingPongConfig::from_env().hybrid_16k_w1w3 == true);
    const auto c1_opts = ds41::c1::options();
    assert(c1_opts.w1w3 == true && c1_opts.w2 == true && c1_opts.redasync_fast_m8 == ds41::m32_fast::kFastM8All);
    assert(ds41::m32_fast::moe_redasync_fast_m8_mask() == ds41::m32_fast::kFastM8All);
    assert(ds41::prefill_p24a::env_w2_decoupled_tx_unified() == true);
    assert(ds41::engram_p32k_dbuf::env_enabled() == true);
    assert(ds41::engram_queue_lookahead::enabled(std::getenv("DS41_ENGRAM_QUEUE_LOOKAHEAD"), 4) == true);
    assert(ds41::engram_queue_lookahead::enabled(std::getenv("DS41_ENGRAM_QUEUE_LOOKAHEAD"), 3) == true);
    assert(ds41::engram_queue_lookahead::enabled(std::getenv("DS41_ENGRAM_QUEUE_LOOKAHEAD"), 2) == false);
    assert(ds41::prefill_run::enabled_from_env() == true);
    assert(ds41::ring4_opt::from_env(true).wormhole_paired_rs == false);
    assert(ds41::p20bd::router_ldg256_enabled() == true);
    assert(ds41::decode_fused::router_sort4_enabled() == true);
    assert(ds41::decode_fused::parse_router_sort4("") == true);
    assert(ds41::decode_fused::parse_router_sort4("0") == false);
    assert(ds41::mhc_behind_ar::env_mhc_behind_ar() == true);
    assert(ds41::mhc_behind_ar::env_mhc_side_stream() == ds41::mhc_behind_ar::MhcSideStreamMode::kCoreAndFfn);
    assert(ds41::mhc_behind_ar::parse_mhc_side_stream_prefill(std::getenv("DS41_MHC_SIDE_STREAM_PREFILL")) == false);
    assert(ds41::mhc_behind_ar::env_graph_node_prio() == false);
    assert(ds41::mhc_sharded::env_mhc_sharded() == true);
    // v0.7.9: L2 prefetch in all four decode wait windows (four-node A/B). v0.8.0: bit 16, post-arrival.
    assert(ds41::l2pf_windows::parse(std::getenv("DS41_L2PF_WINDOWS")) == 31u);
    assert(ds41::p20bd::env_attn_window_l2pf() == true);
    assert(ds41::p20bd::env_attn_l2pf_cap_bytes() == 2ull * 1024 * 1024);
    assert(ds41::p20bd::env_attn_l2pf_ctas() == 1);
    assert(ds41::p20bd::env_attn_l2pf_pace_ns() == 128u);
    assert(ds41::p20bd::env_attn_l2pf_max_m() == 12);
    assert(ds41::p20bd::env_attn_l2pf_cap_bytes(/*long_core=*/true) == 12ull * 1024 * 1024);
    assert(ds41::p20bd::env_attn_l2pf_ctas(/*long_core=*/true) == 4);
    assert(ds41::p20bd::env_attn_l2pf_late_join() == false);
    assert(ds41::p20bd::env_attn_l2pf_late_join(/*long_core=*/true) == true);
    assert(ds41::mhc_behind_ar::env_tp1_mhc_side() == false);
    assert(ds41::p20bd::env_z2b_bulk_l2_prefetch() == false);
    assert(ds41::p23b::env_wpr_no_stale_promo() == true);
    {
        const auto dcc = ds41::routing::DualConfCutoffConfig::from_env();
        assert(dcc.enabled == true);
        assert(std::fabs(dcc.c_thresh - 0.20) < 1e-9);
        assert(std::fabs(dcc.p_thresh - 0.75) < 1e-9);
        assert(std::fabs(dcc.max_temp - 0.70) < 1e-9);
        assert(ds41::routing::C2TCalibratorConfig::from_env().enabled == false);
        assert(ds41::routing::env_w4_prune_stats_enabled() == false);
    }
    // v0.11.0 promoted defaults: C1 adaptive depth/PLD, Target LM Head PDL, and A3 KV batch snapshot.
    {
        const auto c1a = ds41::c1::C1AdaptConfig::from_env();
        assert(c1a.adapt_depth == true);
        assert(c1a.adapt_max_k == 8);
        assert(c1a.pld_enabled == true);
        assert(c1a.pld_stochastic == true);
        assert(c1a.pld_min_match == 6);
        assert(c1a.pld_min_tokens == 3);
        assert(c1a.spec_stats == false);
        assert(c1a.digest_u64() != 0ULL);
        assert(ds41::pdl_epilogue::env_lmhead_pdl_enabled() == true);
        assert(ds41::multislot_sync::env_kv_batch_snapshot() == true);
        assert(ds41::multislot_sync::env_dspark_prologue_commit_fix() == false);
        assert(ds41::multislot_sync::env_multislot_sync_opt() == false);
    }
    // v0.12.0 defaults (the 1,025-row class and K0 = 0 are checked above). The engine reads the same parsers.
    const auto srtf         = [] { return ds41::PrefillOrder::from_env().srtf; };
    const auto copy_only    = [] { return ds41::conc_unify::parse_c64_copy_only_env(std::getenv("DS41_C64_COPY_ONLY")); };
    const auto decode_max_m = [] { return ds41::conc_unify::decode_max_m(std::getenv("DS41_DECODE_MAX_M")); };
    assert(srtf() == true);
    assert(copy_only() == true);
    assert(decode_max_m() == 192);
    assert(ds41::runtime::csa2_shared_bigm_enabled() == true); // since v0.13.0
    assert(ds41::prefix_resume::inflight_share_enabled_from_env() == true);
    assert(ds41::prefix_resume::micro_cont_enabled_from_env() == true); // since v0.13.0
    // v0.13.0: decode fast paths for 9..32 rows without the per-expert MoE tile (bit 1), the eight-query
    // prefill indexer, no early shared W2 of half A, and the calibrated verify cost table.
    assert(ds41::m32_fast::parse(std::getenv("DS41_DECODE_M32_FAST")) == 14u);
    assert(!ds41::m32_fast::moe_tile8_on(ds41::m32_fast::kDefaultMask, 16));
    assert(ds41::m32_fast::dense_wide_on(ds41::m32_fast::kDefaultMask, 9));
    assert(ds41::m32_fast::attn_pdl_on(ds41::m32_fast::kDefaultMask, 17));
    assert(ds41::m32_fast::moe_redasync_on(ds41::m32_fast::kDefaultMask, 9));
    // v0.14.0: the same for 33..64 rows. Its two-wave AllReduce is part of the startup digest.
    assert(ds41::m32_fast::parse64(std::getenv("DS41_DECODE_M64_FAST")) == 14u);
    assert(ds41::m32_fast::startup_tag(ds41::m32_fast::kDefaultMask) == 0ULL);
    assert(ds41::m32_fast::startup_tag(ds41::m32_fast::mask()) != 0ULL);
    // v0.15.0: 65..192 rows, without the slower single W1/W3 kernel (32) and the planner prices (128).
    // Sharded reads and head parts change collectives, so the mask is part of the startup digest.
    assert(ds41::m192_fast::mask() == 94u && ds41::m192_fast::kDefaultMask == 94u);
    assert(ds41::m192_fast::startup_tag(ds41::m192_fast::mask()) != 0ULL);
    assert(!ds41::profiled_budget::Config::from_env().cost.wide);
    // "0" is the way back: no kernel bit, and the startup digest of v0.14.0.
    setenv("DS41_DECODE_M192_FAST", "0", 1);
    assert(ds41::m192_fast::from_env() == 0u && ds41::m192_fast::startup_tag(ds41::m192_fast::from_env()) == 0ULL);
    unsetenv("DS41_DECODE_M192_FAST");
    assert(ds41::force_prefill_fast::mask() == 15u); // without the opt-in bit 16: BINV=1 would then shard from 256 rows
    assert(ds41::l2pf_windows::w1_tail_enabled() == true);
    assert(ds41::l2pf_windows::w1_tail_min_m() == 4);
    assert(ds41::prefill_w1w3_p24d::env_w1w3_pipe() == true);
    assert(ds41::prefill_w1w3_p24d::env_w1w3_pipe_single() == true); // since v0.15.0
    assert(ds41::csa2_prune::env_prefill_indexer_q8() == true);
    assert(ds41::prefill_p16b::env_h16_hoist_shared_w2_a() == false);
    {
        const ds41::profiled_budget::CostTable cost;
        assert(cost.forward_ms(1, 4) == 21.2f && cost.forward_ms(64, 4) == 122.5f);
        assert(cost.forward_ms(1, 8) == 28.6f && cost.forward_ms(64, 8) == 132.3f);
        assert(cost.tail_ms_per_row == 0.8f);
    }
    // Two planner changes and prefill CSA2 prune default on three nodes. Four nodes keep their plans and startup digest.
    assert(ds41::profiled_budget::Config::from_env(0u, {}, 4).finish_weight == 0.0f);
    assert(ds41::profiled_budget::Config::from_env(0u, {}, 3).finish_weight == 1.5f);
    assert(ds41::csa2_prune::env_prefill_csa2_prune_mode(4) == -1);
    assert(ds41::csa2_prune::env_prefill_csa2_prune_mode(3) == 0);
    assert(!ds41::c1::TreeCostV2Config::from_env({}, 4).k8_unlocked);
    assert(ds41::c1::TreeCostV2Config::from_env({}, 4).digest_u64() == 0xa7e8257f75ec951fULL);
    assert(ds41::c1::TreeCostV2Config::from_env({}, 3).k8_unlocked);
    // v0.13.0: joint C=1 depth and sibling plan, and draft depth from recent acceptance at C=2..16 with
    // protected slots in blocks above five, and the 4-bit LM head. The striped C=1 AllReduce stays opt-in.
    assert(ds41::c1::OptTreeConfig::from_env().enabled == true);
    assert(ds41::c1::OptTreeConfig{}.enabled == true);
    assert(ds41::c1::OptTreeConfig::from_env().digest_u64() != 0ULL);
    assert(ds41::conc_unify::env_dspark_c8_adapt_blk() == true);
    assert(ds41::conc_unify::env_dspark_c2_adapt_k7() == true);
    assert(ds41::predraft_p27d::env_dspark_k7_protect_mask() == true);
    assert(ds41::wormhole::c1_rdma_stripe_env() == false);
    assert(ds41::lmhead_g16::env_enabled() == true);
    assert(ds41::lmhead_g16::env_max_rows() == 64);
    assert(ds41::dspark_g16::env_enabled(2) == true && ds41::dspark_g16::env_enabled(4) == false);
    assert(ds41::early_work::mask() == (ds41::early_work::kDefaultMask | ds41::early_work::kSeedWide)); // DS41_DSPARK_PREP_FAST=1
    // Sequence-parallel prefill starts at 640 rows. BINV=1 can raise that, but not lower it.
    for (const auto& [text, binv0, binv1] : {std::tuple<const char*, int, int>{nullptr, 640, 640}, {"", 640, 640},
                                             {"1025", 1025, 1025}, {"300", 300, 640}, {"0", 256, 640}, {"8192", 8192, 8192}}) {
        if (text) setenv("DS41_SP_MIN_M", text, 1);
        else      unsetenv("DS41_SP_MIN_M");
        assert(ds41::prefix_resume::sp_min_rows_from_env(false, 4) == binv0);
        assert(ds41::prefix_resume::sp_min_rows_from_env(true, 4) == binv1);
    }
    unsetenv("DS41_SP_MIN_M");
    assert(ds41::prefix_resume::DispatchThresholds{}.sp_min_m == ds41::prefix_resume::sp_min_rows_from_env(true, 4));
    assert(ds41::prefix_resume::sp_min_rows_from_env(true, 3) == 256 && ds41::prefix_resume::sp_min_rows_from_env(false, 3) == 640);

    // 2. Verify explicit env overrides disable or adjust promoted defaults cleanly.
    for (const auto& [text, want] : {std::pair<const char*, int>{"", 1025}, {"1025", 1025}, {"1", 1025}, {"1024", 1025},
                                     {"2048", 2048}, {"4096", 4096}, {"7168", 7168}, {"0", 0}, {"-1", 0}, {"off", 0}}) {
        setenv("DS41_PREFIX_CLASS_MIN_M", text, 1);
        assert(ds41::prefix_resume::class_min_override_from_env() == want);
    }
    unsetenv("DS41_PREFIX_CLASS_MIN_M");
    setenv("DS41_C64_K0_MIN_SLOTS", "32", 1);
    assert(ds41::GlobalScoredPrefixBudget::c64_k0_min_slots() == 32);
    assert(ds41::decode_fused::parse_dense_load("0") == ds41::decode_fused::DenseLoad::P12);
    assert(ds41::decode_fused::parse_dense_load("1") == ds41::decode_fused::DenseLoad::Async);
    setenv("DS41_DSPARK_HEAD_PACKED5", "0", 1);
    assert(ds41::p37d::env_dspark_head_packed5() == false);
    setenv("DS41_INLINE_W2_SCALES", "0", 1);
    assert(ds41::decode_moe_lpt::inline_w2_enabled() == false);
    setenv("DS41_C1_GPU_PIPELINE", "1", 1);
    assert(ds41::c1_pipe::enabled() == true);
    setenv("DS41_C1_TREE_MAX_FORKS", "2", 1);
    assert(ds41::gumbel_top8::env_c1_tree_max_forks(true) == 2);
    setenv("DS41_CED_P42D_FUSE_SHARED", "0", 1);
    assert(ds41::ced_w2_p24b::env_p42d_fuse_shared() == false);
    setenv("DS41_CED_W2_P24B_MIN_M", "577", 1);
    assert(ds41::ced_w2_p24b::env_ced_w2_p24b_min_m() == 577);
    setenv("DS41_PP_M1_P24B", "1", 1);
    assert(ds41::ced_w2_p24b::env_m1_p24b() == true);
    setenv("DS41_ENGRAM_PRIO_L1", "1", 1);
    assert(ds41::engram::engram_prio_l1_mode_from_env() == 1);
    setenv("DS41_PREFILL_HYBRID_16K_W1W3", "0", 1);
    assert(ds41::pingpong::PingPongConfig::from_env().hybrid_16k_w1w3 == false);
    assert(ds41::c1::default_on("0") == false);
    setenv("DS41_MHC_SIDE_STREAM", "", 1);
    assert(ds41::mhc_behind_ar::env_mhc_side_stream() == ds41::mhc_behind_ar::MhcSideStreamMode::kCoreAndFfn);
    setenv("DS41_MHC_SIDE_STREAM", "0", 1);
    assert(ds41::mhc_behind_ar::env_mhc_side_stream() == ds41::mhc_behind_ar::MhcSideStreamMode::kOff);
    setenv("DS41_MHC_SIDE_STREAM", "2", 1);
    assert(ds41::mhc_behind_ar::env_mhc_side_stream() == ds41::mhc_behind_ar::MhcSideStreamMode::kCoreOnly);
    setenv("DS41_MHC_SIDE_STREAM", "on", 1);
    assert(ds41::mhc_behind_ar::env_mhc_side_stream() == ds41::mhc_behind_ar::MhcSideStreamMode::kOff);
    setenv("DS41_GRAPH_NODE_PRIO", "1", 1);
    assert(ds41::mhc_behind_ar::env_graph_node_prio() == true);
    setenv("DS41_GRAPH_NODE_PRIO", "0", 1);
    assert(ds41::mhc_behind_ar::env_graph_node_prio() == false);
    setenv("DS41_GRAPH_NODE_PRIO", "", 1);
    assert(ds41::mhc_behind_ar::env_graph_node_prio() == false);
    setenv("DS41_MHC_SHARDED", "0", 1);
    assert(ds41::mhc_sharded::env_mhc_sharded() == false);
    setenv("DS41_MHC_SHARDED", "2", 1);
    assert(ds41::mhc_sharded::env_mhc_sharded() == false);
    setenv("DS41_MHC_SHARDED", "", 1);
    assert(ds41::mhc_sharded::env_mhc_sharded() == true);
    assert(ds41::engram_dpf::draft_forks_enabled("0") == false);
    // v0.7.9 off switches: DS41_L2PF_WINDOWS=0 and DS41_ATTN_WINDOW_L2PF=0 restore v0.7.8.
    setenv("DS41_L2PF_WINDOWS", "", 1);
    assert(ds41::l2pf_windows::parse(std::getenv("DS41_L2PF_WINDOWS")) == 31u);
    setenv("DS41_L2PF_WINDOWS", "0", 1);
    assert(ds41::l2pf_windows::parse(std::getenv("DS41_L2PF_WINDOWS")) == 0u);
    setenv("DS41_L2PF_WINDOWS", "9", 1);
    assert(ds41::l2pf_windows::parse(std::getenv("DS41_L2PF_WINDOWS")) == 9u);
    setenv("DS41_L2PF_WINDOWS", "on", 1);
    assert(ds41::l2pf_windows::parse(std::getenv("DS41_L2PF_WINDOWS")) == 0u);
    // DS41_L2PF_W1_WQB_TAIL: for 4..8 rows, and needs mask bits 1 and 8.
    for (int M = 1; M <= 16; ++M) {
        assert(!ds41::l2pf_windows::w1_tail_on(false, 31u, M));
        assert(ds41::l2pf_windows::w1_tail_on(true, 31u, M) == (M >= 4 && M <= 8));
        assert(!ds41::l2pf_windows::w1_tail_on(true, 31u & ~1u, M) && !ds41::l2pf_windows::w1_tail_on(true, 31u & ~8u, M));
    }
    // DS41_DECODE_M32_FAST: bit mask, default 14 since v0.13.0. 0 restores v0.12.0.
    setenv("DS41_DECODE_M32_FAST", "", 1);
    assert(ds41::m32_fast::parse(std::getenv("DS41_DECODE_M32_FAST")) == 14u);
    setenv("DS41_DECODE_M32_FAST", "0", 1);
    assert(ds41::m32_fast::parse(std::getenv("DS41_DECODE_M32_FAST")) == 0u);
    setenv("DS41_DECODE_M32_FAST", "7", 1);
    assert(ds41::m32_fast::parse(std::getenv("DS41_DECODE_M32_FAST")) == 7u);
    setenv("DS41_DECODE_M32_FAST", "on", 1);
    assert(ds41::m32_fast::parse(std::getenv("DS41_DECODE_M32_FAST")) == 0u);
    // DS41_DECODE_M64_FAST: 1 = every bit it has, otherwise an even mask.
    for (const auto& [value, bits] : {std::pair{"", 14u}, {"0", 0u}, {"1", 14u}, {"6", 6u}, {"3", 0u}, {"on", 0u}}) {
        setenv("DS41_DECODE_M64_FAST", value, 1);
        assert(ds41::m32_fast::parse64(std::getenv("DS41_DECODE_M64_FAST")) == bits);
    }
    setenv("DS41_ATTN_WINDOW_L2PF", "0", 1);
    assert(ds41::p20bd::env_attn_window_l2pf() == false);
    setenv("DS41_WPR_NO_STALE_PROMO", "0", 1);
    assert(ds41::p23b::env_wpr_no_stale_promo() == false);
    setenv("DS41_WPR_NO_STALE_PROMO", "", 1);
    assert(ds41::p23b::env_wpr_no_stale_promo() == true);
    setenv("DS41_C1_TREE_COST_V2", "0", 1);
    assert(ds41::c1::TreeCostV2Config::from_env().enabled == false);
    assert(ds41::c1::TreeCostV2Config::from_env().digest_u64() == 0ULL);
    unsetenv("DS41_C1_TREE_COST_V2");
    setenv("DS41_C1_DUAL_CONF_CUTOFF", "0", 1);
    assert(ds41::routing::DualConfCutoffConfig::from_env().enabled == false);
    setenv("DS41_C1_DUAL_CONF_CUTOFF", "1", 1);
    setenv("DS41_C1_DUAL_CONF_MAX_TEMP", "0", 1);
    {
        const auto dcc = ds41::routing::DualConfCutoffConfig::from_env();
        assert(dcc.enabled == true);
        assert(dcc.max_temp == 0.0);
    }
    setenv("DS41_C1_C2T_CALIB", "1", 1);
    assert(ds41::routing::C2TCalibratorConfig::from_env().enabled == true);
    setenv("DS41_C1_C2T_CALIB", "0", 1);
    assert(ds41::routing::C2TCalibratorConfig::from_env().enabled == false);
    // Strict boolean parsing for DS41_PP_W1W3_P43A: unset/empty/"1" -> true, malformed -> false.
    assert(ds41::prefill_w1w3_p24d::parse_w1w3_p43a(nullptr) == true);
    assert(ds41::prefill_w1w3_p24d::parse_w1w3_p43a("") == true);
    assert(ds41::prefill_w1w3_p24d::parse_w1w3_p43a("1") == true);
    assert(ds41::prefill_w1w3_p24d::parse_w1w3_p43a("0") == false);
    assert(ds41::prefill_w1w3_p24d::parse_w1w3_p43a("2") == false);
    assert(ds41::prefill_w1w3_p24d::parse_w1w3_p43a("-1") == false);
    assert(ds41::prefill_w1w3_p24d::parse_w1w3_p43a("1junk") == false);
    // v0.11.0 explicit =0 rollback overrides:
    setenv("DS41_C1_ADAPT_DEPTH", "0", 1);
    setenv("DS41_C1_PLD", "0", 1);
    setenv("DS41_C1_PLD_STOCHASTIC", "0", 1);
    setenv("DS41_LMHEAD_PDL", "0", 1);
    setenv("DS41_KV_BATCH_SNAPSHOT", "0", 1);
    {
        const auto c1a_off = ds41::c1::C1AdaptConfig::from_env();
        assert(c1a_off.adapt_depth == false);
        assert(c1a_off.pld_enabled == false);
        assert(c1a_off.pld_stochastic == false);
        assert(c1a_off.digest_u64() == 0ULL);
        assert(ds41::pdl_epilogue::env_lmhead_pdl_enabled() == false);
        assert(ds41::multislot_sync::env_kv_batch_snapshot() == false);
    }
    unsetenv("DS41_C1_ADAPT_DEPTH");
    unsetenv("DS41_C1_PLD");
    unsetenv("DS41_C1_PLD_STOCHASTIC");
    unsetenv("DS41_LMHEAD_PDL");
    unsetenv("DS41_KV_BATCH_SNAPSHOT");
    // v0.12.0 rollback overrides. K0 = 48 brings the crossover back and leaves copy-only drafts on.
    setenv("DS41_C64_K0_MIN_SLOTS", "48", 1);
    assert(ds41::GlobalScoredPrefixBudget::c64_k0_min_slots() == 48 && copy_only() == true);
    setenv("DS41_C64_COPY_ONLY", "0", 1);
    assert(copy_only() == false);
    setenv("DS41_PREFILL_SRTF", "0", 1);
    assert(srtf() == false);
    setenv("DS41_DECODE_MAX_M", "96", 1);
    assert(decode_max_m() == 96);
    for (const auto& [text, want] : {std::pair<const char*, bool>{"1", true}, {"0", false}, {"", true}}) {
        setenv("DS41_CSA2_SHARED_BIGM", text, 1);
        assert(ds41::runtime::csa2_shared_bigm_enabled() == want);
    }
    // v0.13.0 rollback overrides.
    for (const auto& [text, want] : {std::pair<const char*, bool>{"1", true}, {"0", false}, {"", true}}) {
        setenv("DS41_PREFILL_INDEXER_Q8", text, 1);
        assert(ds41::csa2_prune::env_prefill_indexer_q8() == want);
    }
    for (const auto& [text, want] : {std::pair<const char*, bool>{"1", true}, {"0", false}, {"", false}}) {
        setenv("DS41_H16_HOIST_SHARED_W2_A", text, 1);
        assert(ds41::prefill_p16b::env_h16_hoist_shared_w2_a() == want);
    }
    for (const auto& [text, want] : {std::pair<const char*, bool>{"1", true}, {"0", false}, {"2", false}, {"", true}}) {
        setenv("DS41_C1_OPT_TREE", text, 1);
        assert(ds41::c1::OptTreeConfig::from_env().enabled == want);
        assert((ds41::c1::OptTreeConfig::from_env().digest_u64() != 0ULL) == want);
        setenv("DS41_DSPARK_K7_PROTECT_MASK", text, 1);
        assert(ds41::predraft_p27d::env_dspark_k7_protect_mask() == want);
        setenv("DS41_DSPARK_C8_ADAPT_BLK", text, 1);
        assert(ds41::conc_unify::env_dspark_c8_adapt_blk() == want);
        setenv("DS41_DSPARK_C2_ADAPT_K7", text, 1);
        assert(ds41::conc_unify::env_dspark_c2_adapt_k7() == want);
    }
    setenv("DS41_PREFIX_INFLIGHT_SHARE", "0", 1);
    assert(ds41::prefix_resume::inflight_share_enabled_from_env() == false);
    for (const auto& [text, want] : {std::pair<const char*, bool>{"1", true}, {"0", false}, {"", true}}) {
        setenv("DS41_PREFIX_MICRO_CONT", text, 1);
        assert(ds41::prefix_resume::micro_cont_enabled_from_env() == want);
    }
    // v0.18.0 promoted Wave-9 defaults and explicit =0 rollback overrides:
    for (const auto& [text, want] : {std::pair<const char*, bool>{"1", true}, {"0", false}, {"", true}}) {
        setenv("DS41_W2_DECOUPLED_TX_UNIFIED", text, 1);
        assert(ds41::prefill_p24a::env_w2_decoupled_tx_unified() == want);
        setenv("DS41_ENGRAM_P32K_DOUBLE_BUF", text, 1);
        assert(ds41::engram_p32k_dbuf::env_enabled() == want);
        setenv("DS41_ENGRAM_QUEUE_LOOKAHEAD", text, 1);
        assert(ds41::engram_queue_lookahead::enabled(std::getenv("DS41_ENGRAM_QUEUE_LOOKAHEAD"), 4) == want);
        setenv("DS41_PREFILL_MULTI_PAIR_CMD", text, 1);
        assert(ds41::prefill_run::enabled_from_env() == want);
    }
    {
        unsigned fm8 = 99u;
        assert(ds41::m32_fast::parse_moe_redasync_fast_m8_into(nullptr, fm8) && fm8 == 3u);
        assert(ds41::m32_fast::parse_moe_redasync_fast_m8_into("", fm8) && fm8 == 3u);
        assert(ds41::m32_fast::parse_moe_redasync_fast_m8_into("0", fm8) && fm8 == 0u);
        assert(ds41::m32_fast::parse_moe_redasync_fast_m8_into("1", fm8) && fm8 == 1u);
        assert(ds41::m32_fast::parse_moe_redasync_fast_m8_into("2", fm8) && fm8 == 2u);
        assert(ds41::m32_fast::parse_moe_redasync_fast_m8_into("3", fm8) && fm8 == 3u);
    }

    std::printf("PASS: test_default_flags_parity_host (header-exposed built-in defaults and overrides verified)\n");
    return 0;
}
