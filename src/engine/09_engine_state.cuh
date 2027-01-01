// src/engine/09_engine_state.cuh — ds41_engine_t top-level state definition
#ifndef DS41_ENGINE_TU
#error "src/engine/09_engine_state.cuh must only be included from src/ds41_engine.cu"
#endif
#include "ds41_req_timing_table.hpp"
#include "ds41_tp2_dynamic_k.hpp"
// ============================================================================
// Engine State
// ============================================================================
// DS41_PREFILL_SLICE: the single prefill chunk that may be suspended between encoder layers, or the chunks of a pass
// that can stop at any layer: several prompts that share the expert reads (DS41_PREFILL_SHARED), or one prompt on one rank
// next to a running answer (DS41_DECODE_SHARE). Used on every rank; scheduling fields are rank 0 only. The vectors are the
// forward's inputs and stay put until the pass completes.
struct PrefillSliceRun {
    struct Part { // one chunk of a prompt
        uint64_t request_id = 0u; // rank 0
        int first = 0;            // its rows in the vectors below
        int rows = 0;
        uint32_t prompt_total_len = 0u;
        bool final_chunk = false;
        bool cold_chunk = false;  // rank 0
        ds41::runtime::ForwardOutput fout{};
    };

    ds41::prefill_slice::Config cfg{}; // ds41_engine_create() reads it from the environment for its world size
    ds41::prefill_slice::CostModel cost{};
    ds41::decode_share::Meter share{};           // rank 0: DS41_DECODE_SHARE
    ds41::decode_share::LayerClock layer_clock{}; // rank 0: what the layers of a pass on one rank take
    int  digest = ds41::prefill_slice::env_int("DS41_PREFILL_DIGEST", 0, 0, 2);

    uint32_t generation = 0u;
    uint32_t cuts = 0u;
    bool glp_active = false; // per-chunk GLP state preserved across suspend/resume
    bool has_vision_roce_tx = false; // A4: active published vision chunk across slice suspend/resume
    bool vision_tx_is_roce = false;  // A4: true when suspended vision chunk used RoCE Direct-MR (5s timer vs 60s legacy TCP)
    std::chrono::steady_clock::time_point vision_tx_tp{}; // A4: deadline anchor for suspended vision slice
    int layer = 0; // next layer of the suspended chunk, an encoder layer unless several prompts share the pass
    std::vector<Part> parts;
    bool shared = false;     // forward_tokens_shared() runs the parts, also a single one
    bool collecting = false; // a worker has got some of the parts
    std::vector<int32_t> slot_ids, token_ids, positions;
    std::vector<ds41::SampleParams> sample_params;
    std::string err;

    // Rank 0
    int next_rows = 0;  // prompt rows after this chunk
    int prefill_burst_passes = 0; // consecutive decode-deferred burst prefill passes (bounded by kBurstMaxPasses)
    int held = 0;       // consecutive decode-only steps while prefill work waits
    int slices = 0;
    int decode_steps = 0;
    double park_ms = 0.0;
    double pending_save_ms = 0.0;  // save overhead of the currently suspended cut, paired on resume
    double engram_save_ms = 0.0;   // Engram park_batch() wait at the end of a suspended slice
    double engram_resume_ms = 0.0; // Engram unpark_batch() wait at the start of a resumed slice
    // ds41_engine_set_stream_slack(): valid for one step. Without it the engine assumes that every
    // committed token was sent at once.
    bool slack_set = false;
    std::chrono::steady_clock::time_point deadline{};
    std::chrono::steady_clock::time_point last_decode{};
    uint64_t prompt_id = 0u; // prompt whose prefill started last, and when
    std::chrono::steady_clock::time_point prompt_t0{};
    ds41::prefill_slice::GraceHold grace{}; // DS41_PREFILL_SLICE_MAX_GAP_MS
    double max_slice_ms = 0.0;
    double sum_slice_ms = 0.0;

    // Last member: destroyed first, so an abandoned chunk unwinds while its inputs still exist.
    ds41::prefill_slice::Coroutine co;

    bool active() const noexcept { return co.suspended(); }
    int rows() const noexcept { return static_cast<int>(slot_ids.size()); }
    int final_parts() const noexcept {
        return static_cast<int>(std::count_if(parts.begin(), parts.end(), [](const Part& p) { return p.final_chunk; }));
    }
    // `window`: prefill_slice::decoder_window()
    ds41::decode_share::PassRows pass_rows(int window) const noexcept {
        ds41::decode_share::PassRows r;
        for (const Part& p : parts) {
            r.add(p.rows, static_cast<int>(p.prompt_total_len) - positions[static_cast<size_t>(p.first)] - p.rows, window);
        }
        return r;
    }
    // The first part of request `id` in the suspended pass, null if there is none. Rank 0.
    const Part* suspended_part(uint64_t id) const noexcept {
        if (!active()) return nullptr;
        const auto it = std::find_if(parts.begin(), parts.end(), [id](const Part& p) { return p.request_id == id; });
        return it != parts.end() ? &*it : nullptr;
    }
    // A pass of forward_tokens_shared(): clear, then one call per chunk.
    void begin_pass() noexcept {
        shared = true;
        parts.clear();
        for (auto* v : {&slot_ids, &token_ids, &positions}) v->clear();
        sample_params.clear();
    }
    void add_part(Part p, const int32_t* slots, const int32_t* tokens, const int32_t* pos, const ds41::SampleParams* sps) {
        p.first = rows();
        p.fout.lm_head_last_row_only = p.final_chunk;
        p.fout.skip_lm_head = !p.final_chunk;
        slot_ids.insert(slot_ids.end(), slots, slots + p.rows);
        token_ids.insert(token_ids.end(), tokens, tokens + p.rows);
        positions.insert(positions.end(), pos, pos + p.rows);
        sample_params.insert(sample_params.end(), sps, sps + p.rows);
        parts.push_back(std::move(p));
    }
    void reset_counters() noexcept {
        slices = decode_steps = 0;
        max_slice_ms = sum_slice_ms = park_ms = pending_save_ms = 0.0;
        engram_save_ms = engram_resume_ms = 0.0;
    }
    void reserve_for_max_batch() {
        const size_t r = static_cast<size_t>(ds41::runtime::kMaxPrefillBatch);
        slot_ids.reserve(r);
        token_ids.reserve(r);
        positions.reserve(r);
        sample_params.reserve(r);
    }
};

struct ds41_engine_t {
    ds41::phase_stats::Counters phase_stats{};
    ds41_init_cfg_t cfg{};
    uint32_t max_active_reqs = static_cast<uint32_t>(ds41::kMaxActiveRequests); // opt-in DS41_MAX_ACTIVE_REQUESTS (default 64, <= cfg.max_slots)
    std::mutex mu;
    std::unordered_map<uint64_t, ActiveReq> reqs;
    std::unordered_map<uint64_t, std::vector<ds41_step_token_t>> pending_out;
    // Lock-free fixed table of admission-to-read-start times for the optional timing getter.
    ds41::ReqTimingTable req_timing;
    // DS41_EARLY_PUBLISH: sink of the ds41_engine_step_early call in progress (null otherwise).
    bool early_publish_enabled = true;
    ds41_early_tokens_fn early_fn = nullptr;
    void* early_user = nullptr;
    std::vector<ds41_step_token_t> early_buf;
    size_t early_step_tokens = 0u;                         // published early by the current step
    std::chrono::steady_clock::time_point early_step_t0{}; // when the first of them was published
    bool first_token_first = true;                         // DS41_FIRST_TOKEN_FIRST (rank 0, host order only)
    std::chrono::steady_clock::time_point maint_deferred_since{}; // first step that skipped a due tick (zero: none)
    std::chrono::steady_clock::time_point idle_upkeep_due{};      // next KV work of idle ticks that also load experts
    std::optional<uint64_t> work_ended_ns;                        // end of the last step or scoring: the pause begins there
    bool batch_prefix_sample = false;                      // DS41_SYNC_BATCH_PREFIX_SAMPLE, read once at startup
    ds41::TargetLogitRecycler recycler{4096};

    // Real 40-layer TP4 runtime path
    bool use_tp4_runtime = false;
    bool fatal_faulted = false; // Latched on fatal distributed teardown so direct C ABI callers fail closed.
    int num_bound_layers = 0;
    int max_prefill_chunk = 4096;
    ds41::PrefillFairness prefill_fairness{};
    ds41::ultralong::DecodeCadence ultralong_cadence{};
    ds41::ChunkRule prefill_chunks{}; // DS41_PREFILL_EVEN_ROWS, DS41_PREFILL_LONG_ROWS. Rank 0 cuts the chunks for all
    ds41::PrefillOrder prefill_order = ds41::PrefillOrder::from_env(); // DS41_PREFILL_SRTF (default 1), agreed at startup
    bool engram_queue_lookahead = false; // DS41_ENGRAM_QUEUE_LOOKAHEAD: rank 0 decides, the header tells the workers
    int c64_k0_min_slots = ds41::GlobalScoredPrefixBudget::c64_k0_min_slots();
    ds41::conc_unify::DraftPolicy draft_policy{};
    bool c64_copy_only = ds41::conc_unify::parse_c64_copy_only_env(std::getenv("DS41_C64_COPY_ONLY")); // default 1, agreed at startup
    int spec_k = 0;            // Controlled by DS41_SPEC_K=0|3|5|6|8 (default 0 => target-only)
    bool draft_dyn_enabled = true; // DS41_DRAFT_DYN (default 1 when spec_k>=5 && has_dspark())
    int draft_max_k = 7;           // DS41_DRAFT_MAX (default 7, clamped [spec_k, kMaxSpecK])
    double spec_gcouple = 1.0; // Controlled by DS41_SPEC_GCOUPLE (default 1.0 => exact shared Gumbel)
    ds41::bverify::SpecVerifyMode spec_verify_mode = ds41::bverify::SpecVerifyMode::Gumbel; // DS41_SPEC_VERIFY_MODE=gumbel|token|block|c1_block
    ds41::bverify::SpecVerifyPolicy spec_verify_policy = ds41::bverify::SpecVerifyPolicy::Gumbel; // supports c1_block
    bool batch_invariant_exact = true; // mirrors DS41_BATCH_INVARIANT_EXACT (default 1)
    bool spec_fork_in_binv = false;    // opt-in DS41_SPEC_FORK_IN_BINV=1 for B==1 fork in BlockVerify+BINV=1
    ds41::bverify::ProposalCalibratorConfig prop_cal_cfg{}; // template for per-request RequestSpecState
    ds41::tage_ras::TageRasConfig tage_ras_cfg{};           // template for per-request local_tage_ras in BINV=1
    ds41::gumbel_top8::Top8SwitchConfig gumbel_top8_cfg{}; // DS41_GSAMPLE_TOP8 (Top-16+LSE, hard-guarded to Gumbel mode)
    bool clairvoyant_b18_enabled = true; // Wave 1: DS41_CLAIRVOYANT_B18 (default 1) — Gumbel-realized C2..C16 survival
    float clairvoyant_b18_weight = 0.80f; // Wave 1: DS41_CLAIRVOYANT_B18_WEIGHT (default 0.80; 1.0 when Bayes Top-16 active & unset)
    bool clairvoyant_b18_weight_explicit = false;
    bool wrong_path_reuse_enabled = true; // Wave 1: DS41_WRONG_PATH_REUSE (default 1) — stale-row target recycling (TVD=0)
    bool wpr_v2_enabled = true;           // Action 4: DS41_WPR_V2 (default 1) — multi-depth stale target recycling (<=4 depths, BINV=1, TVD=0)
    bool wpr_no_stale_promo = true;       // Wave 4: DS41_WPR_NO_STALE_PROMO (default 1; =0 rollback) — suppress WPR Case 4/5 synthetic stale insertions (TVD=0)
    bool w4_prune_stats = false;          // Diagnostic-only opt-in: DS41_W4_PRUNE_STATS (default 0) — rank-0 Wave-4 provenance counters & summary log
    uint64_t wpr_agree_primary = 0;       // WPR provenance: Case 1 primary agreement boosts (candidate-level)
    uint64_t wpr_agree_fork = 0;          // WPR provenance: Case 2/3 genuine DSpark fork agreement boosts (candidate-level)
    uint64_t wpr_promo_inserted = 0;      // WPR provenance: Case 4/5 synthetic stale-candidate insertions (candidate-level)
    uint64_t wpr_promo_suppressed = 0;    // WPR provenance: Case 4/5 synthetic insertions suppressed by DS41_WPR_NO_STALE_PROMO=1
    uint64_t w4_exec_forks = 0;           // Materialized C1 fork branches executed on rank 0 (after cap/SAM/row/KV filtering)
    uint64_t w4_exec_promo_forks = 0;     // Materialized C1 fork branches originating from WPR Case 4/5 synthetic promotions
    uint64_t w4_sib_hits = 0;             // Materialized C1 fork branches that won verification on rank 0
    uint64_t w4_promo_sib_hits = 0;       // Materialized WPR Case 4/5 synthetic-promo fork branches that won verification
    uint64_t dual_conf_eligible = 0;      // DualConf steps passing enable + temperature gate + k_neural >= 2
    uint64_t dual_conf_cut = 0;           // DualConf steps that shortened k_neural
    uint64_t dual_conf_invalid = 0;       // DualConf eligible steps skipped due to missing/sentinel/non-finite conf or p1
    uint64_t dual_conf_cut_depth[8]{};    // Histogram of DualConf cut depths [1..7]
    uint64_t w4_stats_steps = 0;          // C1 Bayes-tree steps observed while DS41_W4_PRUNE_STATS=1

    void log_w4_prune_stats(const char* tag) const noexcept {
        if (!w4_prune_stats || cfg.rank != 0) return;
        std::fprintf(stderr,
            "[ds41_w4_stats] rank=0 tag=%s steps=%llu wpr_agree_primary=%llu wpr_agree_fork=%llu "
            "wpr_promo_inserted=%llu wpr_promo_suppressed=%llu exec_forks=%llu exec_promo_forks=%llu "
            "sib_hits=%llu promo_sib_hits=%llu "
            "dual_conf_eligible=%llu dual_conf_cut=%llu dual_conf_invalid=%llu "
            "dual_conf_cut_depth=[d1=%llu,d2=%llu,d3=%llu,d4=%llu,d5=%llu,d6=%llu,d7=%llu]\n",
            tag ? tag : "summary",
            static_cast<unsigned long long>(w4_stats_steps),
            static_cast<unsigned long long>(wpr_agree_primary),
            static_cast<unsigned long long>(wpr_agree_fork),
            static_cast<unsigned long long>(wpr_promo_inserted),
            static_cast<unsigned long long>(wpr_promo_suppressed),
            static_cast<unsigned long long>(w4_exec_forks),
            static_cast<unsigned long long>(w4_exec_promo_forks),
            static_cast<unsigned long long>(w4_sib_hits),
            static_cast<unsigned long long>(w4_promo_sib_hits),
            static_cast<unsigned long long>(dual_conf_eligible),
            static_cast<unsigned long long>(dual_conf_cut),
            static_cast<unsigned long long>(dual_conf_invalid),
            static_cast<unsigned long long>(dual_conf_cut_depth[1]),
            static_cast<unsigned long long>(dual_conf_cut_depth[2]),
            static_cast<unsigned long long>(dual_conf_cut_depth[3]),
            static_cast<unsigned long long>(dual_conf_cut_depth[4]),
            static_cast<unsigned long long>(dual_conf_cut_depth[5]),
            static_cast<unsigned long long>(dual_conf_cut_depth[6]),
            static_cast<unsigned long long>(dual_conf_cut_depth[7]));
    }

    bool c1_bayes_dynamic_tree_enabled = true; // DS41_C1_BAYES_DYNAMIC_TREE (default 1) — C1 exact renewal tree K=0..7, F=0..2
    int32_t c1_tree_max_forks = 1;             // DS41_C1_TREE_MAX_FORKS (default 1; =2..4 wider; =0 off)
    int32_t c1_tree_min_k = 1;                 // DS41_C1_TREE_MIN_K (default 1, supports 0..7)
    bool c1_tree_ratio_plan = true;
    bool c1_routing_tree = true;
    ds41::tp3_cost::Scale tp3_cost{};           // DS41_TP3_COST_SCALE (default 0): planner prices at three ranks
    ds41::c1::TreeCostV2Config c1_tree_cost_v2{};
    ds41::c1::TreePlantIdTable c1_tree_plant_id{};
    ds41::c1::C1AdaptConfig c1_adapt_cfg{}; // v0.11.0 C=1 adaptive depth (K5..8) + indexed PLD (default ON) + spec stats
    ds41::c1::C1SpecStats   c1_spec_stats{};
    ds41::edit_copy::Config edit_copy_cfg{}; // DS41_EDIT_COPY, rank 0
    size_t step_edit_copy_prompt_budget = ds41::edit_copy::Config::kOrdinaryPreviewStepPromptWork; // per-step prompt-indexing cap (rank 0)
    ds41::wide_verify::WideVerifyConfig wide_verify_cfg{}; // DS41_WIDE_VERIFY_MAX_M (default 0 = off)
    uint64_t wide_verify_seq = 0u;                         // monotonic CMD_WIDE_FORWARD/FINISH seq
    bool copy_compete_enabled = false;       // DS41_COPY_COMPETE (opt-in, default 0), rank 0
    ds41_tokenizer_t        tokenizer{};     // set by the server
    ds41::spec_trace::Tracer spec_trace; // DS41_SPEC_TRACE, rank 0, test only
    bool redraw_test = false;            // DS41_REDRAW_TEST, rank 0, test only
    bool pass_lists  = false;            // DS41_FILTER_PASS_LIST, rank 0: it asks for the lists of a row, the others follow
    void log_c1_spec_stats(const char* tag) const noexcept {
        if (!c1_adapt_cfg.spec_stats || cfg.rank != 0) return;
        c1_spec_stats.log_summary(tag);
    }
    ds41::cold_shield::Stats cold_shield_stats{};           // DS41_TP2_COLD_SHIELD
    void log_small_switches(bool at_end) const {
        if (!use_tp4_runtime) return;
        auto all = tp4_runtime.small_switches();
        all.push_back({"prefix_scan_skip", prefix_scan_skip && cfg.rank == 0 ? 1u : 0u, true, prefix_scan_skips});
        // Each node's own setting, never agreed on: look at the line of every node.
        all.push_back({"kv_solo_prep", ds41::multislot_sync::solo_prep(kv_solo_prep, static_cast<int>(cfg.world_size),
                       tp4_runtime.kv_batch_snapshot_enabled(), 1u, true) ? 1u : 0u, true, kv_solo_preps});
        std::fputs(ds41::small_switches_line(cfg.rank, all, at_end).c_str(), stderr);
    }
    void log_cold_shield_stats() const noexcept {
        const auto& s = cold_shield_stats;
        if (s.passes == 0u) return;
        std::fprintf(stderr, "[ds41_tp2] rank=%u cold shield: cut %llu of %llu passes, %llu of %llu rows\n", cfg.rank,
                     static_cast<unsigned long long>(s.cut_passes), static_cast<unsigned long long>(s.passes),
                     static_cast<unsigned long long>(s.cut_rows), static_cast<unsigned long long>(s.rows));
    }
    ds41::routing::DualConfCutoffConfig c1_dual_conf_cfg{}; // Wave 4 opt-in: DS41_C1_DUAL_CONF_CUTOFF (default 0, TVD=0)
    ds41::routing::C2TCalibratorConfig c1_c2t_calib_cfg{};  // Opt-in: DS41_C1_C2T_CALIB (default 0, 30-param logistic, TVD=0, BINV=1)
    ds41::c1::OptTreeConfig c1_opt_tree_cfg{};              // DS41_C1_OPT_TREE (default 1 since v0.13.0, joint T=0 depth + sibling plan)
    ds41::p36c::TreePolicy tree_policy{};
    ds41::StaticSpecCostTable static_spec_cost{}; // Calibrated GB10 deterministic latency table (env-overridable, BINV=1 exact)
    ds41::gumbel_top8::C1BayesRenewalTreeController c1_bayes_tree_ctrl{}; // causal EMA lambda_ema + online-calibrated latency curve
    ds41::ytree_p28a::YTreeForkContConfig ytree_fork_cont_cfg{}; // DS41_YTREE_FORK_CONT (default 1 = ON; L_fork = 1..3)
    bool copy_draft_enabled = true;  // Task C1: DS41_COPY_DRAFT (default 1)
    int copy_draft_max_chats = 0;    // DS41_COPY_DRAFT_CHATS (default 0: with any number)
    int copy_draft_min_len = 2;      // Task C1: DS41_COPY_DRAFT_MIN_LEN (default 2)
    bool sam_chain_enabled = true;   // DS41_SAM_CHAIN (default 1) — DSpark->SAM greedy chaining
    int sam_chain_max = 4;           // DS41_SAM_CHAIN_MAX (default 4)
    int sam_chain_max_b = 2;         // DS41_SAM_CHAIN_MAX_B (default 2: enable SAM_CHAIN only for B <= 2!)
    bool adaptive_k_enabled = true;  // DS41_ADAPTIVE_K (default 1) — Expert-Union E[w_j] auction
    int decode_max_m = ds41::conc_unify::decode_max_m(std::getenv("DS41_DECODE_MAX_M"));
    int adaptive_max_rows = decode_max_m;
    bool active128_graph_requested = false;
    int active_graph_max_m = ds41::kMaxVerifyRows;
    ds41::MeasuredStepCurve step_curve = ds41::MeasuredStepCurve::gb10_default();
    ds41::spec_fork::OnlineProposalScaleController proposal_scale_ctrl; // (audit P1-4): device-staged online proposal scale ctrl
    uint64_t proposal_step_id = 0u;
    bool proposal_calibrate_enabled = false; // DS41_PROPOSAL_CALIBRATE (default 0 / OFF unless =1)
    bool spec_fork_enabled = true;           // DS41_SPEC_FORK (default 1, selective 1-row fork-verify for B==1)
    bool kv_solo_prep = ds41::multislot_sync::env_kv_solo_prep();
    uint64_t kv_solo_preps = 0;      // snapshots made that way
    uint64_t prefix_scan_skips = 0;  // searches left out by DS41_PREFIX_SCAN_SKIP
    ds41::spec_fork::SelectiveForkConfig spec_fork_cfg{}; // DS41_SPEC_FORK_P1_MAX / P2_MIN
    ds41::ot_fork::SparseOtForkConfig sparse_ot_fork_cfg{}; // DS41_BV_SPARSE_OT_FORK=1, DS41_BV_FORK_MAX_F=1/2
    ds41::c1_dink::C1DinkelbachController c1_dink_ctrl{}; // DS41_C1_DINKELBACH causal C1 Dynamic-K + Joint Fork
    ds41::stoch_sam::StochasticSamConfig stoch_sam_cfg{}; // DS41_STOCHASTIC_SAM config
    ds41::propcal_p19c::PropCalP19cConfig propcal_p19c_cfg{}; // DS41_PROPCAL_5X4 / ONLINE / QMIX_ALL_DEPTHS
    ds41::p25b::OcoGumbelConfig oco_gumbel_cfg{};             // DS41_OCO_GUMBEL_CAL / DS41_OCO_LOGIT_TEMP
    ds41::p25b::SamSoftPriorConfig sam_soft_prior_cfg{};      // DS41_SAM_SOFT_PRIOR
    ds41::p25b::HfdThinkGuardConfig hfd_think_guard_cfg{};    // DS41_HFD_THINK_GUARD
    int b18_policy = ds41::GlobalScoredPrefixBudget::kPolicyScored; // DS41_B18_POLICY (default 3)
    bool b18_snap_canonical_m = true; // DS41_B18_SNAP_CANONICAL_M (default 1) — causal M snap to canonical CUDA-Graph buckets
    ds41::moe_tetris::TetrisConfig moe_tetris_cfg{}; // DS41_MOE_TETRIS (default 1) + DS41_B18_RENEWAL_STOP (default 1)
    ds41::conc_unify::EffectiveConfig conc_unify_cfg{}; // Opt-in DS41_CONC_UNIFY=1 (default off)
    ds41::profiled_budget::Config   profiled_budget_cfg{}; // DS41_PROFILED_BUDGET (default 0): 2..16 (2..64 under DS41_CONC_UNIFY=1)
    ds41::profiled_budget::SweepLog budget_sweep{};
    bool plan_before_draft_enabled = false; // DS41_PLAN_BEFORE_DRAFT (opt-in, default 0), rank 0
    ds41::plan_before_draft::PooledPrior pbd_pooled_prior{};
    ds41::plan_before_draft::HysteresisState pbd_hyst{};
    bool dspark_slot_compact_enabled = true;  // DS41_DSPARK_SLOT_COMPACT (default 1) — Level-1 whole-slot DSpark compaction
    bool dspark_blk_by_chats = false;         // DS41_DSPARK_BLK_BY_CHATS (one and two nodes)
    int  dspark_c16_blk = 0;                  // DS41_DSPARK_C16_BLK (default 0=5, opt-in 2|3 for B>=8 A/B)
    bool ctrl_coalesce_trunc_enabled = true;  // DS41_CTRL_COALESCE_TRUNC (default 1) — piggyback truncate onto next draft/fwd
    ds41::predraft_p27d::StragglerLeadParams predraft_straggler_params{};
    ds41::BatchConfidenceSchedule conf_sched = ds41::BatchConfidenceSchedule::default_schedule(); // DS41_CONF_SCHED
    uint64_t b18_epoch = 0u;
    uint64_t exact_bv_rr_cursor[2] = {}; // Rotation of the BINV exact-BV microbatches, [1] for steps with steering: with one
                                         // cursor for both, steps that alternate could pass over the same requests forever
    bool glp_rr_prefer_steered = false; // Fair round-robin class alternation for concurrent stock + GLP decode steps
    bool spec_mem_enabled = ds41::explicit_opt_in("DS41_SPEC_MEM");
    std::string spec_mem_path;
    ds41::spec_mem::PersistentSpecMemory spec_memory;
    ds41::corpus_suffix::CorpusSuffixConfig corpus_suffix_cfg{};        // DS41_CORPUS_SUFFIX / PATH
    ds41::corpus_suffix::ReadOnlyCorpusSuffixTree corpus_suffix_tree{}; // Immutable Read-Only Corpus Suffix Tree (< 2 MiB, 100% BINV=1)
    std::unique_ptr<ds41::tage_ras::TageRasPredictor> tage_ras; // Grace L3 TAGE + Structural-RAS (3.36 MiB, DS41_TAGE_RAS=1)
    bool smdp_rls_enabled = false;                              // DS41_SMDP_RLS=0 default opt-in for clean A/B
    ds41::smdp_ctrl::C1SmdpController c1_smdp_ctrl{};           // C1 SMDP-RLS controller
    ds41::smdp_ctrl::BatchSmdpController batch_smdp_ctrl =
        ds41::smdp_ctrl::BatchSmdpController::for_concurrency(4, 64); // C2..C16 Polymatroid + HJB controller
    int32_t batch_smdp_last_b = 0;                              // last concurrency B seen by batch_smdp_ctrl
    // Note: `beta_sam_cal`, `proposal_scale_ctrl` (Rank 0), and BINV=1 `local_tage_ras`
    // now live exclusively inside per-request `ActiveReq::spec_state` (`ds41::RequestSpecState`).
    // Default on: reuses KV across requests of the same cache namespace. Cross-request state
    // is meant for single-tenant deployments; set DS41_PREFIX_PARK=0 for multi-tenant serving.
    bool prefix_park_enabled = ds41::default_on_unless_zero("DS41_PREFIX_PARK");
    bool terminal_fault = false;     // latched on fatal cluster teardown to block subsequent graph/step execution
    bool step_committed_mutation = false; // set once a step irreversibly mutates request/output state or starts to draft
    bool end_early_enabled = true;   // DS41_END_EARLY (default 1) — immediate DONE flush & slot release!
    // Opt-in live W=128 <think> trace collector (`DS41_TRACE_DUMP_PATH`, strictly OFF by default!)
    bool trace_dump_enabled = false;
    std::ofstream trace_dump_file;
    uint64_t trace_dump_step = 0u;
    bool batch_prefill_enabled = true; // DS41_BATCH_PREFILL (default 1) — pack multi-request short prefill!
    int  prefill_batch_cap = ds41::prefill_batch_cap::from_env(); // DS41_PREFILL_BATCH_CAP (default 0 = legacy 2048)
    bool paired_32k_ready = false;     // Opt-in DS41_PREFILL_PAIRED_32K_W1W3=1 cluster-agreed 32K W1/W3 scratch ready.
    uint64_t end_early_releases = 0;
    ds41::ParkedSlotPrefixManager parked_mgr{ds41::ParkedSlotPrefixManager::kDefaultMinPrefixTokens};
    // DS41_PREFIX_RESUME (0 off by default, 1 strict, 2 cone): cone resume from parked slots.
    // Requires DS41_PREFIX_PARK=1. Decisions on rank 0; provenance is rank-0 bookkeeping only.
    int32_t prefix_resume_level = 0;
    std::vector<ds41::prefix_resume::Provenance> slot_resume_prov;
    // DS41_PREFIX_XMODAL (default 1, rank 0): image spans of the prompt each slot holds, next to
    // slot_history (include/ds41_prefix_image.hpp). Empty for text prompts.
    bool prefix_xmodal_enabled = ds41::prefix_image::enabled_from_env();
    std::vector<ds41::prefix_image::Marks> slot_images;
    uint64_t prefix_resume_hits = 0;
    uint64_t prefix_resume_saved_tokens = 0;
    // DS41_PREFIX_CANCEL_PARK (default 1): a cancelled request parks whatever exact state its
    // slot still holds (include/ds41_prefix_cancel_park.hpp) instead of resetting the slot.
    bool prefix_cancel_park_enabled = ds41::prefix_cancel_park::enabled_from_env();
    // DS41_PREFIX_SHARE (default 1): a checkpoint hit on a parked slot runs in a new slot that
    // shares the donor's pages (copy of the partial tail page + the checkpoint snapshot); the
    // donor stays parked for other requests (concurrent turns, side requests, retries).
    bool prefix_share_enabled = ds41::prefix_resume::share_enabled_from_env();
    // DS41_PREFIX_INFLIGHT_SHARE (default 1, needs DS41_PREFIX_RESUME): running requests are resume
    // donors too, and a request waits for a prefix another one is prefilling right now. Set at init.
    bool prefix_inflight_share_enabled = false;
    uint64_t admit_serial_clock = 0ULL;
    // DS41_PREFIX_MICRO_CONT (default 1): checkpoint continuations of <= 1024 rows.
    // ds41_engine_create clears it if this configuration cannot run them exactly.
    bool prefix_micro_cont_enabled = ds41::prefix_resume::micro_cont_enabled_from_env();
    // DS41_PREFIX_SCAN_SKIP (default 0, rank 0): see prefix_resume::skip_parked_scan.
    bool prefix_scan_skip = ds41::prefix_resume::scan_skip_from_env();
    // DS41_PREFIX_PASS_COST (default 1, rank 0): no reuse that takes longer than a cold prefill
    // (include/ds41_reuse_cost.hpp).
    bool prefix_pass_cost_enabled = ds41::reuse_cost::enabled_from_env();
    // DS41_PREFIX_SPLIT (default 0, one or two ranks, rank 0): internal requests that put a checkpoint behind the
    // shared beginning of new conversations. Set at init.
    bool prefix_split_enabled = false;
    ds41::prefix_split::Ledger split_ledger;
    ds41::prefix_split::HoldWatch split_hold_watch;
    uint64_t split_id_clock = 0ULL;
    // DS41_FOLLOWUP_SHARED (default 0): follow-ups of several chats in one pass. Set at init, the same on every rank.
    bool followup_shared = false;
    int  followup_max_rows = ds41::followup_pass::kMaxRows;
    // DS41_L20_CKPT: resume from Layer-20 checkpoints below a prompt end (default on for W in {2, 4}). Set at init.
    bool l20_ckpt_enabled = false;
    // TP4 prompt-end SWA tail checkpoints (window_0..39): resume directly before prompt end. Set at init.
    bool kept_end_enabled = false;
    // DS41_PRE_THINK_CKPT: continuation-only checkpoint at (P - 1) before trailing <think>.
    bool pre_think_ckpt_enabled = false;
    // Bounds on parked state (include/ds41_prefix_limits.hpp): parked slots per lineage and host
    // bytes of checkpoint snapshots (same env on every rank; evictions are rank-0 decisions).
    int32_t prefix_chain_max = ds41::prefix_limits::chain_max_from_env();
    uint64_t prefix_ckpt_host_budget = ds41::prefix_limits::ckpt_host_budget_from_env();
    ds41_prefix_stats_t prefix_stats{};
    // DS41_NVME_KV (default off): parked slots also kept in a private file on the local NVMe.
    std::unique_ptr<NvmeKvState> nvme_kv;
    // TP=2 Stage A NVMe expert offload control-loop state (strictly inactive on world_size != 2).
    ds41::tp2::DynamicKGovernor tp2_dynamic_k{};
    bool     tp2_dynamic_k_active = false;
    bool     tp2_decode_active = false;
    bool     nvme_kv_tp2_decode_paused = false;
    uint64_t nvme_offload_step_seq = 0ULL;
    uint64_t tp2_subpass_rr_cursor[2] = {}; // stock and GLP steered requests take turns, each kind with its own
    ds41::decode_turns::Turns decode_turns[2] = {}; // DS41_DECODE_TURNS, one rank only: also one for each kind
    // DS41_KV_VMM (default off): elastic CUDA VMM KV pool grow/shrink timing & terminal fault latch.
    bool startup_complete = false;
    bool kv_vmm_enabled = false;
    bool kv_vmm_faulted = false;
    bool kv_vmm_worker_pressure = false;
    uint32_t kv_vmm_next_tx_id = 1u;
    std::chrono::steady_clock::time_point kv_vmm_last_grow{};
    ds41::kv_vmm::GrowPace                kv_vmm_grow_pace{};
    std::chrono::steady_clock::time_point kv_vmm_last_shrink_tick{};
    std::chrono::steady_clock::time_point kv_vmm_last_probe{};
    std::vector<int32_t> kv_vmm_scratch_slabs;
    uint32_t alloc_kv_vmm_tx_id() noexcept {
        uint32_t id = kv_vmm_next_tx_id++;
        if (id == 0u) id = kv_vmm_next_tx_id++;
        return id;
    }
    // TEST ONLY (negative control): move the replay start later by this many rows (multiple of
    // 128) so the replay is deliberately too short; outputs are then EXPECTED to diverge.
    int32_t prefix_resume_unsafe_shift = 0;
    ds41::GlpFile glp_file{};
    uint16_t glp_steered_layers = 0u;
    uint64_t cache_namespace_id = ds41::glp::kStockCacheNamespaceId;
    ds41::pack::PackVmmLoader vmm_loader;
    ds41::embed_offload::EmbedNvmeCache embed_cache; // DS41_OFFLOAD_EMBED; tp4_weights points to it
    ds41::dspark_expert_cache::DsparkExpertStore draft_experts; // DS41_TP1_DSPARK_EXPERT_CACHE; tp4_weights points to it
    ds41::dense_one::HostStore dense_store; // DS41_DENSE_ONE_COPY; tp4_weights points to it
    ds41::runtime::Ds41ModelWeights tp4_weights;
    ds41::runtime::Ds41Tp4Runtime tp4_runtime;
    ClusterMesh cluster;
    ExternalEngramStore engram_store;
    StepProfileStats prefill_prof;
    StepProfileStats decode_prof;
    ds41::runtime::RuntimeOpProfile runtime_op_prof;
    bool profile_ops_enabled = false;
    std::vector<uint8_t> slot_in_use;
    std::vector<std::vector<int32_t>> slot_history;
    std::vector<std::array<ds41::runtime::SlotStateCheckpoint,
                           ds41::ParkedSlotPrefixManager::kMaxStoredCheckpoints>> slot_checkpoints;

    // Preallocated per-step host scratch vectors (eliminates decode/worker heap allocs & jitter)
    struct DecodeHostScratch {
        std::vector<uint64_t> req_ids;
        std::vector<uint64_t> finished_ids;
        std::vector<uint64_t> elig_ids;
        std::vector<int> slot_k_caps;
        std::vector<int> target_ks;
        std::vector<ds41::predraft_p27d::PreDraftSlotInput> predraft_in;
        ds41::predraft_p27d::PreDraftCompactionPlan predraft_plan;
        std::vector<int32_t> neural_slot_ids;
        std::vector<int32_t> neural_in_tokens;
        std::vector<int32_t> neural_anchor_pos;
        std::vector<ds41::SampleParams> neural_sps;
        std::vector<int32_t> snap_slot_ids;
        std::vector<int32_t> snap_ks;
        std::vector<int32_t> draft_toks;
        std::vector<float> draft_confs;
        std::vector<int32_t> v_slots;
        std::vector<int32_t> v_tokens;
        std::vector<int32_t> v_positions;
        std::vector<ds41::SampleParams> v_sps;
        std::vector<WireTruncateItem> trunc_items;
        std::vector<int32_t> win_slots;
        std::vector<int32_t> win_rows;
        std::vector<int32_t> win_pos;
        std::vector<int32_t> wide_prop_toks;
        std::vector<float>   wide_prop_probs;
        std::vector<int8_t>  wide_prop_whys;
        std::vector<int32_t> wide_draws;
        std::vector<uint8_t> wide_faults;
        std::vector<ds41_step_token_t> step_produced;
        std::vector<ds41::grammar::SampledPath<ds41::runtime::TokenSampleOutput>> grammar_paths; // requests with a JSON schema only
        std::vector<ds41::grammar::SampledPath<ds41::runtime::TokenSampleOutput>> filter_paths;  // with top_p, top_k or min_p
        ds41::grammar::MaskedRedraw<ds41::runtime::TokenSampleOutput> grammar_redraw;
        ds41::grammar::FilteredRedraw<ds41::runtime::TokenSampleOutput> filter_redraw;
        int    redrawn   = 0;   // of the last check_tokens_locked(): rows, and the time for their masks and draws
        double redraw_ms = 0.0;
        std::vector<ds41::grammar::MaskedRow> test_rows; // DS41_REDRAW_TEST: rows of the pass
        std::vector<const ds41::runtime::TokenSampleOutput*> test_want; // and what it drew, nullptr where another way verifies
        uint64_t test_equal = 0u, test_apart = 0u; // rows equal to those of the pass, and rows for which the pass draws no token (every request in exact block verify)
        uint64_t test_lists = 0u, test_pass[std::size(ds41::grammar::kRedrawTestFilters)]{}; // rows with lists of the pass, and those that they settle
        uint64_t test_filtered = 0u, test_short[std::size(ds41::grammar::kRedrawTestFilters)]{}; // rows at T > 0, and those of them that the short list settles, for each filter of the test

        void reserve_for(const ds41_engine_t& engine) {
            // Up to 16 chats can fill the whole pass even with a smaller adaptive limit.
            const size_t slots = engine.cfg.max_slots;
            const size_t rows = std::max(slots, static_cast<size_t>(std::max(engine.decode_max_m, 0)));
            const size_t s = std::max<size_t>(slots, 32u);
            const size_t r = std::max<size_t>(rows, 128u);
            req_ids.reserve(s);
            finished_ids.reserve(s);
            elig_ids.reserve(s);
            slot_k_caps.reserve(s);
            target_ks.reserve(s);
            predraft_in.reserve(s);
            neural_slot_ids.reserve(s);
            neural_in_tokens.reserve(s);
            neural_anchor_pos.reserve(s);
            neural_sps.reserve(s);
            snap_slot_ids.reserve(s);
            snap_ks.reserve(s);
            draft_toks.reserve(s * static_cast<size_t>(ds41::runtime::kMaxSpecK));
            draft_confs.reserve(s * static_cast<size_t>(ds41::runtime::kMaxSpecK));
            v_slots.reserve(r);
            v_tokens.reserve(r);
            v_positions.reserve(r);
            v_sps.reserve(r);
            trunc_items.reserve(s);
            win_slots.reserve(r);
            win_rows.reserve(r);
            win_pos.reserve(r);
            step_produced.reserve(r + s);
            grammar_paths.reserve(s);
            filter_paths.reserve(s);
            if (engine.cfg.rank == 0u) {
                grammar_redraw.reserve(ds41::kVocabSize, slots, rows);
                filter_redraw.reserve(ds41::kVocabSize, rows);
                test_rows.reserve(rows);
                test_want.reserve(rows);
            }
        }
        void reserve_wide(size_t wide_m) {
            if (wide_m == 0u) return;
            wide_prop_toks.reserve(wide_m);
            wide_prop_probs.reserve(wide_m);
            wide_prop_whys.reserve(wide_m);
            wide_draws.reserve(wide_m);
            wide_faults.reserve(wide_m);
            step_produced.reserve(wide_m + 32u);
        }
    };
    DecodeHostScratch decode_scratch;
    // v0.7 Native Vision: opt-in (default OFF -> zero overhead, zero cuBLAS, zero scratch).
    // Rank-0 binds 266 BF16 weights zero-copy from vmm_loader (0 extra MiB!) and pre-reserves
    // encoder scratch (~211.3 MiB) BEFORE Engram cache sizing.
    bool                            vision_enabled = false;
    bool                            vision_tp_enabled = false;
    bool                            vision_dp_enabled = false;
    ds41::vision_dp::Mode           vision_dp_mode = ds41::vision_dp::Mode::Off;
    bool                            vision_vit_mma = false; // DS41_VISION_VIT_MMA
    bool                            vision_pack_sharded = false;
    bool                            has_all_bias_vl = false;
    bool                            vision_offload_lazy = false;
    bool                            vision_rank1_owner = false;  // W2-1 Phase 2 (L5-Rebal): TP2 lazy Vision runs on Rank 1
    uint64_t                        vision_rank1_open_job = 0u;  // rank 0: active remote job ID on Rank 1
    uint64_t                        next_vis_sync_job_id = (1ULL << 62); // rank 0: distinct job IDs for sync whole-image calls
    ds41::vision_rank1::RemoteWorkerState vision_rank1_worker;   // rank 1: active remote sliced Vision job state
    uint64_t                        vision_row_limit_bytes = ds41::vision::kVisionMinRowLimitBytes;
    ds41::vision_job::WaitingPrefixes vision_waiting_prefixes; // rank 0: room for an image is made without them
    uint32_t                        vision_idle_unload_sec = ds41::vision_offload::kDefaultIdleUnloadSec;
    std::chrono::steady_clock::time_point vision_last_used_tp{};
    bool                            vision_has_last_used = false;
    std::atomic<bool>               vision_resident_flag{false}; // lock-free check for step & idle watcher
    uint32_t                        vision_active_pins = 0u;     // protected by engine->mu
    std::thread                     vision_idle_thread;
    std::mutex                      vision_idle_mu;
    std::condition_variable         vision_idle_cv;
    bool                            vision_idle_stop = false;
    ds41::vision::VisionEncoder1214 vision_encoder;
    // DS41_VISION_ASYNC (include/ds41_vision_job.hpp). Every rank knows the switch; only rank 0 has jobs.
    bool                            vision_async_enabled = false;
    int                             vision_async_quantum_ms = ds41::vision_job::kQuantumDefaultMs;
    ds41::vision_job::JobTable      vision_jobs;
    ds41::vision_job::CostModel     vision_job_cost;
    ds41::vision_job::Turn          vision_turn;
    DeviceVisionSlab                worker_vis_slab;
    DeviceVisionRxCompletion        worker_vis_rx_comp;
    std::vector<uint32_t>           worker_vis_positions;
    std::vector<uint16_t>           rank0_vis_bcast_host;
    std::vector<uint16_t>           rank0_vis_patch_bf16_host;
    uint32_t                        next_vis_chunk_seq = 1u;
    uint32_t                        worker_staged_vis_seq = 0u;
    bool                            worker_staged_vis_is_roce = false;
    std::chrono::steady_clock::time_point worker_staged_vis_tp{};
    // For the log of a fault: when this rank last looked for a command, and how it got the last picture command.
    std::chrono::steady_clock::time_point worker_poll_tp{};
    int64_t worker_vis_away_ms = 0, worker_vis_poll_ms = 0;
    bool    worker_vis_tcp = false;

    PrefillSliceRun slice;

    uint32_t alloc_vision_chunk_seq() noexcept {
        uint32_t seq = next_vis_chunk_seq++;
        if (seq == 0u) seq = next_vis_chunk_seq++;
        return seq;
    }

    struct WorkerHostScratch {
        std::vector<int32_t> slot_ids;
        std::vector<int32_t> token_ids;
        std::vector<int32_t> positions;
        std::vector<ds41::SampleParams> sample_params;
        std::vector<WireTruncateItem> trunc_items;
        std::vector<ds41::runtime::Ds41Tp4Runtime::BlockVerifySlotReq> bv_reqs;
        std::vector<int32_t> inline_snap_slots;
        std::vector<int32_t> inline_snap_ks;
        std::vector<int32_t> inline_la_tokens;
        std::vector<ds41::propcal_p19c::DevicePropCalTable5x4> p19c_tables;
        std::vector<ds41::propcal_p19c::DeviceSlotSuffixTable> p19c_suffix_tbls;
        std::vector<float> p25b_oco_inv_tau;
        std::vector<ds41::p25b::DeviceSamSoftPriorTable> p25b_sp_tbls;
        std::vector<int32_t> p25b_hfd_masked_slots;
        std::vector<int32_t> draft_out;
        std::vector<float> draft_conf;
        std::vector<int32_t> win_slots;
        std::vector<int32_t> win_rows;
        std::vector<int32_t> win_pos;

        void reserve_for(size_t max_slots, size_t max_rows) {
            const size_t s = std::max<size_t>(max_slots, 32u);
            const size_t r = std::max<size_t>(
                max_rows, static_cast<size_t>(ds41::runtime::kMaxPrefillBatch));
            slot_ids.reserve(r);
            token_ids.reserve(r);
            positions.reserve(r);
            sample_params.reserve(r);
            trunc_items.reserve(s);
            bv_reqs.reserve(s);
            inline_snap_slots.reserve(s);
            inline_snap_ks.reserve(s);
            p19c_tables.reserve(s);
            p19c_suffix_tbls.reserve(s);
            p25b_oco_inv_tau.reserve(s);
            p25b_sp_tbls.reserve(s);
            p25b_hfd_masked_slots.reserve(s);
            draft_out.reserve(s * static_cast<size_t>(ds41::runtime::kMaxSpecK));
            draft_conf.reserve(s * static_cast<size_t>(ds41::runtime::kMaxSpecK));
            win_slots.reserve(r);
            win_rows.reserve(r);
            win_pos.reserve(r);
        }
    };
    WorkerHostScratch worker_scratch;

    // No-pack bringup fallback
    GpuWorkspace gpu;

    ds41_metrics_t metrics{};
    uint64_t startup_digest = 0xD541121400000100ULL;
    std::string engine_name = "ds41-fast-sm121a-v0.5-bringup";
    int pin_cpu_core = -1;
    std::atomic<bool> step_thread_pinned{false};
};

inline void mark_req_read_started(ds41_engine_t* engine, uint64_t id, ActiveReq& r) noexcept {
    if (r.read_start_tp.time_since_epoch().count() != 0) return;
    const auto now = std::chrono::steady_clock::now();
    r.read_start_tp = now;
    if (r.admitted_tp.time_since_epoch().count() == 0) return;
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(now - r.admitted_tp).count();
    if (r.split_key == 0ULL) // internal DS41_PREFIX_SPLIT helpers must not evict client slots
        engine->req_timing.publish(id, us > 0 ? static_cast<uint64_t>(us) : 0ULL);
}

