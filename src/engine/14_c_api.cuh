// src/engine/14_c_api.cuh — Exported ds41_fast.h C ABI implementation
#ifndef DS41_ENGINE_TU
#error "src/engine/14_c_api.cuh must only be included from src/ds41_engine.cu"
#endif

// ============================================================================
// Exported C ABI (`ds41_fast.h`)
// ============================================================================
extern "C" {

ds41_status_t ds41_engine_create(const ds41_init_cfg_t* cfg, ds41_engine_t** out_engine) {
    if (out_engine) *out_engine = nullptr;
    if (!cfg || !out_engine) return DS41_ERR_INVALID_ARG;
    if (cfg->abi_version != DS41_ABI_VERSION) {
        std::fprintf(stderr, "[ds41_engine] this library has ABI %u, the server ABI %u: "
                             "deploy ds41-serve and libds41_fast.so from the same release\n",
                     DS41_ABI_VERSION, cfg->abi_version);
        return DS41_ERR_ABI_MISMATCH;
    }
    if (!ds41::kv_layout::kv_valid_capacity(cfg->max_slots,
            cfg->kv_pool_tokens ? cfg->kv_pool_tokens : 524288u,
            cfg->max_model_len ? cfg->max_model_len : ds41::kMaxCtx)) {
        return DS41_ERR_INVALID_ARG;
    }
    if (cfg->world_size == 0 || cfg->world_size > static_cast<uint32_t>(ds41::kWorldSize) ||
        cfg->rank >= cfg->world_size) {
        return DS41_ERR_INVALID_ARG;
    }
    const bool tp3_opt_in = ds41::tp::parse_enable_tp3(std::getenv(ds41::tp::kEnableTp3Env));
    if (!ds41::tp::runtime_supports_world(static_cast<int>(cfg->world_size), tp3_opt_in)) {
        std::fprintf(stderr,
                     "[ds41_engine] rank=%u world_size=%u is experimental and off by default. Set %s=1 on every rank to use it "
                     "(scripts/cluster_start.sh does that for three hosts)\n",
                     cfg->rank, cfg->world_size, ds41::tp::kEnableTp3Env);
        return DS41_ERR_INVALID_ARG;
    }
    const auto tp_topo = ds41::tp::TpTopologySpec::for_world(static_cast<int>(cfg->world_size));
    const auto& tp_policy = tp_topo.features;
    if (cfg->world_size == 3u) {
        std::fprintf(stderr, "[ds41_engine] rank=%u EXPERIMENTAL world_size=3 enabled by %s=1\n",
                     cfg->rank, ds41::tp::kEnableTp3Env);
    }
    if (ds41::vision_tp::vision_tp_request_rejected(ds41::vision_tp::env_vision_tp(), cfg->world_size)) {
        std::fprintf(stderr,
                     "[ds41_engine] rank=%u FATAL: DS41_VISION_TP=1 needs four ranks and does not work at world_size=%u "
                     "(TP%u). Unset it on every rank: vision then runs on rank 0. DS41_VISION_DP=1 spreads the images "
                     "of a request over all %u ranks\n",
                     cfg->rank, cfg->world_size, cfg->world_size, cfg->world_size);
        return DS41_ERR_INVALID_ARG;
    }
    if (cfg->enable_vision != 0u &&
        ds41::vision_job::conflicts_with_tp(ds41::vision_job::env_setting(), ds41::vision_tp::env_vision_tp())) {
        std::fprintf(stderr,
                     "[ds41_engine] rank=%u FATAL: DS41_VISION_ASYNC=1 slices the encoder of rank 0 and cannot be combined "
                     "with DS41_VISION_TP=1, which needs every rank for each image. Use one of the two\n",
                     cfg->rank);
        return DS41_ERR_INVALID_ARG;
    }
    if (cfg->reserved_flags[0] != 0u || cfg->reserved_flags[1] != 0u) {
        std::fprintf(stderr, "[ds41_engine] rank=%u invalid non-zero reserved_flags bytes\n", cfg->rank);
        return DS41_ERR_INVALID_ARG;
    }
    const bool has_glp = (cfg->glp_path != nullptr && cfg->glp_path[0] != '\0');
    if (cfg->glp_has_alpha != 0u && !has_glp) {
        std::fprintf(stderr, "[ds41_engine] rank=%u --glp-alpha requires --glp\n", cfg->rank);
        return DS41_ERR_INVALID_ARG;
    }
    const bool has_vision_pack = (cfg->vision_pack_path != nullptr && cfg->vision_pack_path[0] != '\0');
    if (has_vision_pack && cfg->enable_vision == 0u) {
        std::fprintf(stderr, "[ds41_engine] rank=%u --vision-pack requires --vision\n", cfg->rank);
        return DS41_ERR_INVALID_ARG;
    }

    try {
        // Route ALL failed startup returns and exception exits through ds41_engine_destroy()
        // so teardown quarantine preserves GPU-accessible buffers on any unresolved GPU sync!
        struct EngineCreateGuard {
            ds41_engine_t* ptr = nullptr;
            ~EngineCreateGuard() {
                if (ptr) ds41_engine_destroy(ptr);
            }
            ds41_engine_t* get() const noexcept { return ptr; }
            ds41_engine_t* operator->() const noexcept { return ptr; }
            ds41_engine_t* release() noexcept {
                ds41_engine_t* p = ptr;
                ptr = nullptr;
                return p;
            }
        } eng{new ds41_engine_t()};
        eng->cfg = *cfg;
        eng->active128_graph_requested = ds41::wide_decode::env_active128_graph(static_cast<int>(cfg->world_size));
        eng->max_active_reqs = ds41::ctrl::resolve_max_active_requests(
            cfg->max_slots, ds41::ctrl::env_max_active_requests_override(), static_cast<int>(cfg->world_size));
        eng->decode_max_m = ds41::conc_unify::resolve_decode_max_m(
            std::getenv("DS41_DECODE_MAX_M"), eng->max_active_reqs);
        eng->adaptive_max_rows = eng->decode_max_m;
        eng->cluster.set_max_active_requests(eng->max_active_reqs);
        if (cfg->rank == 0u && eng->max_active_reqs > static_cast<uint32_t>(ds41::kMaxActiveRequests)) {
            std::fprintf(stderr,
                         "[ds41_engine] rank=0 active-wide mode: max_active=%u decode_max_m=%d (max_slots=%u)\n",
                         eng->max_active_reqs, eng->decode_max_m, cfg->max_slots);
        } else if (cfg->rank == 0u && eng->max_active_reqs < cfg->max_slots) {
            std::fprintf(stderr,
                         "[ds41_engine] rank=0 active concurrency cap: max_active=%u (max_slots=%u, %u reserved for parked prefixes)\n",
                         eng->max_active_reqs, cfg->max_slots, cfg->max_slots - eng->max_active_reqs);
        }
        eng->slice.cfg = ds41::prefill_slice::Config::from_env(static_cast<int>(cfg->world_size));
        eng->slice.share = ds41::decode_share::Meter(ds41::decode_share::percent_from_env(static_cast<int>(cfg->world_size)));

        if (has_glp) {
            std::string glp_err;
            if (!ds41::load_glp_gguf(
                    cfg->glp_path, eng->glp_file, &glp_err,
                    cfg->glp_has_alpha != 0u, cfg->glp_alpha)) {
                std::fprintf(stderr, "[ds41_engine] rank=%u FATAL: failed to load GLP '%s': %s\n",
                             cfg->rank, cfg->glp_path, glp_err.c_str());
                return DS41_ERR_INVALID_ARG;
            }
            eng->glp_steered_layers = static_cast<uint16_t>(eng->glp_file.layers.size());
            eng->cache_namespace_id = eng->glp_file.cache_namespace_id;
            if (eng->glp_file.effective_alpha > ds41::glp::kGlpAlphaWarn) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%u WARNING: GLP effective_alpha=%.4f exceeds recommended ceiling %.1f\n",
                    cfg->rank, eng->glp_file.effective_alpha, ds41::glp::kGlpAlphaWarn);
            }
            std::fprintf(stderr,
                "[ds41_engine] rank=%u loaded Weightless GLP '%s' (spec=v%u, mode=%s, hook=%s, layers=%zu, "
                "file_alpha=%.6g, eff_alpha=%.6g, sha256=%.16s, ns=%s/0x%016llx%s)\n",
                cfg->rank, cfg->glp_path, eng->glp_file.glp_version,
                eng->glp_file.mode.c_str(), eng->glp_file.hook_point_str.c_str(),
                eng->glp_file.layers.size(),
                eng->glp_file.file_alpha, eng->glp_file.effective_alpha,
                eng->glp_file.file_sha256_hex.c_str(),
                eng->glp_file.cache_namespace_tag.c_str(),
                static_cast<unsigned long long>(eng->cache_namespace_id),
                eng->glp_file.is_noop() ? ", NO-OP" : "");
        }
        eng->pin_cpu_core = parse_pin_cpu_env();
        eng->slot_in_use.assign(cfg->max_slots, 0u);
        eng->slot_history.resize(cfg->max_slots);
        eng->slot_checkpoints.resize(cfg->max_slots);
        eng->slot_resume_prov.assign(cfg->max_slots, ds41::prefix_resume::Provenance{});
        eng->slot_images.resize(cfg->max_slots);

        if (const char* cd = std::getenv("DS41_COPY_DRAFT")) {
            eng->copy_draft_enabled = (std::atoi(cd) != 0);
        }
        eng->copy_draft_max_chats = ds41::edit_copy::chats_from_env("DS41_COPY_DRAFT_CHATS");
        if (const char* cdm = std::getenv("DS41_COPY_DRAFT_MIN_LEN")) {
            int parsed = std::atoi(cdm);
            if (parsed >= 1 && parsed <= ds41::runtime::kMaxSpecK) eng->copy_draft_min_len = parsed;
        }
        if (const char* sc = std::getenv("DS41_SAM_CHAIN")) {
            eng->sam_chain_enabled = (std::atoi(sc) != 0);
        }
        if (const char* scm = std::getenv("DS41_SAM_CHAIN_MAX")) {
            int parsed = std::atoi(scm);
            if (parsed >= 0 && parsed <= ds41::runtime::kMaxSpecK) eng->sam_chain_max = parsed;
        }
        eng->sam_chain_max_b = ds41::GlobalScoredPrefixBudget::parse_env_sam_chain_max_b(2);
        if (const char* ak = std::getenv("DS41_ADAPTIVE_K")) {
            eng->adaptive_k_enabled = (std::atoi(ak) != 0);
        }
        if (const char* amr = std::getenv("DS41_ADAPTIVE_MAX_ROWS")) {
            int parsed = std::atoi(amr);
            if (parsed >= 8 && parsed <= ds41::runtime::kMaxPrefillChunk) eng->adaptive_max_rows = std::min(parsed, eng->decode_max_m);
        }
        eng->prop_cal_cfg = parse_proposal_calibrator_config_from_env();
        eng->proposal_scale_ctrl = ds41::spec_fork::OnlineProposalScaleController(eng->prop_cal_cfg);
        if (const char* bie = std::getenv("DS41_BATCH_INVARIANT_EXACT"); bie && *bie) {
            eng->batch_invariant_exact = (std::atoi(bie) != 0);
        } else {
            eng->batch_invariant_exact = true;
        }
        if (const char* sfb = std::getenv("DS41_SPEC_FORK_IN_BINV"); sfb && *sfb) {
            eng->spec_fork_in_binv = (std::atoi(sfb) != 0);
        }
        eng->b18_policy = ds41::GlobalScoredPrefixBudget::parse_env_policy(
            ds41::GlobalScoredPrefixBudget::kPolicyScored);
        eng->b18_snap_canonical_m = ds41::GlobalScoredPrefixBudget::parse_env_snap_canonical_m(true);
        eng->moe_tetris_cfg = ds41::moe_tetris::TetrisConfig::from_env();
        eng->conc_unify_cfg = ds41::conc_unify::EffectiveConfig::from_env();
        eng->c64_k0_min_slots = eng->conc_unify_cfg.c64_k0_min_slots;
        eng->tp3_cost = ds41::tp3_cost::from_env(static_cast<int>(cfg->world_size));
        if (eng->tp3_cost.on() && cfg->rank == 0) {
            std::fprintf(stderr, "[ds41_engine] DS41_TP3_COST_SCALE=1: draft planners use step times estimated for "
                         "three ranks where no measured value is set\n");
        }
        eng->profiled_budget_cfg = ds41::profiled_budget::Config::from_env(
            ds41::m192_fast::mask(), eng->tp3_cost, static_cast<int>(cfg->world_size));
        eng->profiled_budget_cfg.widen_for_active_reqs(eng->max_active_reqs, eng->decode_max_m);
        if (eng->profiled_budget_cfg.table_rejected) {
            std::fprintf(stderr, "[ds41_engine] DS41_PROFILED_BUDGET_TABLE is malformed; using the built-in table\n");
        }
        eng->dspark_slot_compact_enabled = ds41::predraft_p27d::env_dspark_slot_compact();
        eng->dspark_c16_blk              = eng->conc_unify_cfg.dspark_c16_blk;
        eng->dspark_blk_by_chats         = ds41::predraft_p27d::env_dspark_blk_by_chats(static_cast<int>(cfg->world_size));
        eng->ctrl_coalesce_trunc_enabled = ds41::ctrl::ctrl_coalesce_trunc_enabled_from_env();
        eng->predraft_straggler_params   = ds41::predraft_p27d::StragglerLeadParams::from_env();
        eng->wide_verify_cfg             = ds41::wide_verify::WideVerifyConfig::from_env(true, static_cast<int>(cfg->world_size));
        eng->decode_scratch.reserve_for(*eng.get());
        if (eng->wide_verify_cfg.enabled()) {
            eng->decode_scratch.reserve_wide(static_cast<size_t>(eng->wide_verify_cfg.max_m));
        }
        eng->worker_scratch.reserve_for(eng->cfg.max_slots, static_cast<size_t>(eng->decode_max_m));
        if (cfg->world_size > 1u) eng->cluster.reserve_masked_rows(cfg->rank == 0u);
        eng->slice.reserve_for_max_batch();
        eng->conf_sched = ds41::BatchConfidenceSchedule::from_env();
        if (const char* sf = std::getenv("DS41_SPEC_FORK")) {
            eng->spec_fork_enabled = (std::atoi(sf) != 0);
        }
        eng->spec_fork_cfg = ds41::spec_fork::SelectiveForkConfig::from_env();
        eng->sparse_ot_fork_cfg = ds41::ot_fork::SparseOtForkConfig::from_env();
        eng->clairvoyant_b18_enabled  = ds41::gumbel_top8::env_clairvoyant_b18_enabled();
        eng->clairvoyant_b18_weight   = ds41::gumbel_top8::env_clairvoyant_b18_weight();
        {
            const char* w_env = std::getenv("DS41_CLAIRVOYANT_B18_WEIGHT");
            eng->clairvoyant_b18_weight_explicit = (w_env != nullptr && w_env[0] != '\0');
        }
        eng->wrong_path_reuse_enabled = ds41::gumbel_top8::env_wrong_path_reuse_enabled();
        eng->wpr_v2_enabled           = ds41::p23b::env_wpr_v2_enabled();
        eng->wpr_no_stale_promo       = ds41::p23b::env_wpr_no_stale_promo();
        eng->w4_prune_stats           = ds41::routing::env_w4_prune_stats_enabled();
        eng->c1_bayes_dynamic_tree_enabled = ds41::gumbel_top8::env_c1_bayes_dynamic_tree_enabled();
        eng->c1_tree_max_forks = ds41::gumbel_top8::env_c1_tree_max_forks(
            eng->c1_bayes_dynamic_tree_enabled,
            ds41::gumbel_top8::kC1TreeMaxForksCap,
            static_cast<int>(cfg->world_size));
        eng->c1_tree_min_k     = ds41::gumbel_top8::env_c1_tree_min_k();
        eng->c1_tree_ratio_plan = ds41::gumbel_top8::env_c1_tree_ratio_plan(eng->batch_invariant_exact);
        eng->c1_routing_tree = ds41::c1::default_on(std::getenv("DS41_C1_ROUTING_TREE"));
        eng->c1_tree_cost_v2 = ds41::c1::TreeCostV2Config::from_env(eng->tp3_cost, static_cast<int>(cfg->world_size));
        if (cfg->rank == 0 && (eng->profiled_budget_cfg.finish_weight > 0.0f || eng->c1_tree_cost_v2.k8_unlocked)) {
            std::fprintf(stderr, "[ds41_engine] draft planners: DS41_BUDGET_FINISH_WEIGHT=%g, %s=%d "
                         "(M=8 %.2f ms, M=9 %.2f ms)\n",
                         static_cast<double>(eng->profiled_budget_cfg.finish_weight),
                         ds41::tp3_cost::k8_unlock_env_name(static_cast<int>(cfg->world_size)),
                         eng->c1_tree_cost_v2.k8_unlocked ? 1 : 0,
                         eng->c1_tree_cost_v2.step_ms[8], eng->c1_tree_cost_v2.step_ms[9]);
        }
        eng->c1_tree_plant_id.seed(eng->c1_tree_cost_v2);
        eng->c1_adapt_cfg = ds41::c1::C1AdaptConfig::from_env(static_cast<int>(cfg->world_size));
        if (cfg->rank == 0) eng->edit_copy_cfg = ds41::edit_copy::Config::from_env(static_cast<int>(cfg->world_size));
        if (cfg->rank == 0) {
            eng->copy_compete_enabled = ds41::copy_compete::enabled_from_env();
            if (eng->copy_compete_enabled) {
                std::fprintf(stderr, "[ds41_engine] DS41_COPY_COMPETE=1 (pure front-of-step and post-neural copy candidate competition)\n");
            }
            eng->plan_before_draft_enabled = ds41::plan_before_draft::enabled_from_env();
            if (eng->plan_before_draft_enabled) {
                std::fprintf(stderr, "[ds41_engine] DS41_PLAN_BEFORE_DRAFT=1 (pre-draft subset and block planner)\n");
            }
        }
        const double conf_max_temp = ds41::tp3_cost::draft_conf_max_temp(
            static_cast<int>(cfg->world_size), ds41::routing::DualConfCutoffConfig::kDefaultMaxTemp);
        eng->c1_dual_conf_cfg = ds41::routing::DualConfCutoffConfig::from_env(conf_max_temp);
        eng->c1_c2t_calib_cfg = ds41::routing::C2TCalibratorConfig::from_env(conf_max_temp);
        eng->c1_opt_tree_cfg = ds41::c1::OptTreeConfig::from_env(static_cast<int>(cfg->world_size));
        eng->tree_policy = ds41::p36c::TreePolicy::from_env(eng->tp3_cost);
        eng->static_spec_cost  = ds41::StaticSpecCostTable::from_env(eng->tp3_cost);
        eng->c1_bayes_tree_ctrl.configure_priors(
            static_cast<float>(eng->static_spec_cost.base_step_ms),
            static_cast<float>(eng->static_spec_cost.per_row_ms),
            static_cast<float>(eng->static_spec_cost.fork_row_ms));
        eng->ytree_fork_cont_cfg = ds41::ytree_p28a::YTreeForkContConfig::from_env();
        eng->c1_dink_ctrl = ds41::c1_dink::C1DinkelbachController::from_env(
            tp_policy.c1_t1 && eng->tree_policy.prose);
        eng->stoch_sam_cfg = ds41::stoch_sam::StochasticSamConfig::from_env();
        eng->propcal_p19c_cfg = ds41::propcal_p19c::PropCalP19cConfig::from_env();
        const auto verify_policy = ds41::bverify::parse_spec_verify_policy_env();
        if (eng->propcal_p19c_cfg.settle_online(verify_policy, static_cast<int>(cfg->world_size)) && cfg->rank == 0u) {
            std::fprintf(stderr, "[ds41_engine] DS41_SPEC_VERIFY_MODE=%s on %u Sparks: DS41_PROPCAL_ONLINE is off\n",
                         ds41::bverify::spec_verify_policy_name(verify_policy), cfg->world_size);
        }
        if (const char* why = ds41::bverify::refused_verify_settings(verify_policy,
                {static_cast<int>(cfg->world_size), eng->batch_invariant_exact, eng->propcal_p19c_cfg.enabled_5x4,
                 eng->propcal_p19c_cfg.online_enabled, eng->propcal_p19c_cfg.qmix_all_depths, eng->prop_cal_cfg.enable_online,
                 eng->copy_draft_max_chats, eng->copy_draft_enabled})) {
            std::fprintf(stderr, "[ds41_engine] rank=%u FATAL: %s\n", cfg->rank, why);
            return DS41_ERR_INVALID_ARG;
        }
        eng->oco_gumbel_cfg = ds41::p25b::OcoGumbelConfig::from_env();
        eng->sam_soft_prior_cfg = ds41::p25b::SamSoftPriorConfig::from_env();
        eng->hfd_think_guard_cfg = ds41::p25b::HfdThinkGuardConfig::from_env();
        eng->corpus_suffix_cfg = ds41::corpus_suffix::CorpusSuffixConfig::from_env();
        if (const char* sr = std::getenv("DS41_SMDP_RLS")) {
            eng->smdp_rls_enabled = (std::atoi(sr) != 0);
        }
        if (cfg->rank == 0) {
            eng->tage_ras_cfg = ds41::tage_ras::TageRasConfig::from_env();
            if (eng->tage_ras_cfg.enabled && !eng->batch_invariant_exact) {
                eng->tage_ras = std::make_unique<ds41::tage_ras::TageRasPredictor>(eng->tage_ras_cfg);
            }
        }
        if (const char* ppm = std::getenv("DS41_PREFIX_PARK_MIN_LEN")) {
            int parsed = std::atoi(ppm);
            if (parsed >= 1) eng->parked_mgr = ds41::ParkedSlotPrefixManager(parsed);
        }
        eng->parked_mgr.set_cache_namespace_id(eng->cache_namespace_id);
        // DS41_PREFIX_RESUME needs DS41_PREFIX_PARK=1 and the CED prefill (its cone and
        // chunk signatures assume the L20 trapezoid); any other setting keeps it off.
        eng->prefix_resume_level = eng->prefix_park_enabled ? ds41::prefix_resume::level_from_env() : 0;
        if (eng->prefix_resume_level > 0) {
            const char* ced = std::getenv("DS41_CED_PREFILL");
            if (ced && ced[0] != '\0' && std::atoi(ced) == 0) eng->prefix_resume_level = 0;
#if defined(DS41_PREFIX_RESUME_VALIDATION)
            // Validation builds only (make ... PREFIX_RESUME_VALIDATION=1): negative control.
            if (const char* us = std::getenv("DS41_PREFIX_RESUME_UNSAFE_SHIFT"); us && us[0] != '\0') {
                eng->prefix_resume_unsafe_shift = std::max(0, std::atoi(us)) / 128 * 128;
            }
#endif
            std::fprintf(stderr, "[ds41_engine] rank=%u DS41_PREFIX_RESUME level=%d%s%s\n",
                         cfg->rank, eng->prefix_resume_level,
                         eng->prefix_resume_level == 0 ? " (disabled: DS41_CED_PREFILL=0)" : "",
                         eng->prefix_resume_unsafe_shift > 0 ? " UNSAFE_SHIFT set: outputs WILL diverge (test only)" : "");
        }
        eng->parked_mgr.set_replay(eng->prefix_resume_level > 0 && eng->batch_invariant_exact);
        if (ds41::prefix_limits::branches_from_env()) {
            const char* const why = ds41::prefix_limits::branches_refusal(tp_policy.prefix_branches, cfg->max_slots);
            eng->parked_mgr.set_branches(why == nullptr);
            if (cfg->rank == 0) std::fprintf(stderr, "[ds41_engine] DS41_PREFIX_BRANCHES=1%s%s\n", why ? " stays off: " : "", why ? why : "");
        }
        // Same env on every rank (startup agreement); only rank 0 acts on it.
        eng->prefix_inflight_share_enabled =
            eng->prefix_resume_level > 0 && ds41::prefix_resume::inflight_share_enabled_from_env();
        if (const int32_t m = ds41::prefix_resume::class_min_override_from_env();
            m != ds41::prefix_resume::kDefaultClassMinRows) {
            std::fprintf(stderr, "[ds41_engine] rank=%u DS41_PREFIX_CLASS_MIN_M: cached prefixes need chunks of %d rows "
                                 "(default %d); more rows are recomputed\n", cfg->rank,
                         m > 0 ? m : ds41::prefix_resume::kKernelClassMinRows, ds41::prefix_resume::kDefaultClassMinRows);
        }
        if (cfg->rank == 0 && eng->prefix_park_enabled) {
            std::fprintf(stderr, "[ds41_engine] rank=0 DS41_PREFIX_CANCEL_PARK=%d DS41_PREFIX_SHARE=%d DS41_PREFIX_INFLIGHT_SHARE=%d\n",
                         eng->prefix_cancel_park_enabled ? 1 : 0, eng->prefix_share_enabled ? 1 : 0,
                         eng->prefix_inflight_share_enabled ? 1 : 0);
            if (cfg->enable_vision != 0u) {
                std::fprintf(stderr, "[ds41_engine] rank=0 DS41_PREFIX_XMODAL=%d\n", eng->prefix_xmodal_enabled ? 1 : 0);
            }
        }
        if (cfg->rank == 0) {
            std::fprintf(stderr, "[ds41_engine] rank=0 DS41_PREFILL_SRTF=%d\n", eng->prefill_order.srtf ? 1 : 0);
            const int32_t even_rows = ds41::prefill_even_rows(std::getenv("DS41_PREFILL_EVEN_ROWS"), static_cast<int>(cfg->world_size),
                                                              eng->prefix_resume_level == ds41::prefix_resume::kLevelStrict);
            eng->prefill_chunks.even_rows = even_rows;
            if (even_rows > 0) {
                std::fprintf(stderr, "[ds41_engine] rank=0 DS41_PREFILL_EVEN_ROWS=%d\n", even_rows);
            }
            if (eng->prefill_order.tie_rows > 0) {
                std::fprintf(stderr, "[ds41_engine] rank=0 DS41_PREFILL_SRTF_TIE_ROWS=%d%s\n", eng->prefill_order.tie_rows,
                             eng->prefill_order.srtf ? "" : " (INACTIVE: DS41_PREFILL_SRTF=0)");
            }
            if (const auto& sc = eng->slice.cfg; sc.max_gap_ms > 0) {
                std::fprintf(stderr, "[ds41_engine] rank=0 DS41_PREFILL_SLICE_MAX_GAP_MS=%d%s\n", sc.max_gap_ms,
                             !sc.enabled ? " (INACTIVE: DS41_PREFILL_SLICE=0)"
                             : sc.grace_ms == 0 ? " (INACTIVE: DS41_PREFILL_SLICE_GRACE_MS=0)" : "");
            }
            if (eng->slice.share.on()) {
                std::fprintf(stderr, "[ds41_engine] rank=0 DS41_DECODE_SHARE=%d\n",
                             ds41::decode_share::percent_from_env(static_cast<int>(cfg->world_size)));
            }
            // DS41_ENGRAM_QUEUE_LOOKAHEAD (default 1 with three or four ranks, 0 with fewer): silent when off by default.
            const char* qla_env = std::getenv("DS41_ENGRAM_QUEUE_LOOKAHEAD");
            eng->engram_queue_lookahead =
                ds41::engram_queue_lookahead::enabled(qla_env, static_cast<int>(cfg->world_size));
            if (eng->engram_queue_lookahead || ds41::env_is_explicitly_set(qla_env)) {
                std::fprintf(stderr, "[ds41_engine] rank=0 DS41_ENGRAM_QUEUE_LOOKAHEAD=%d%s%s\n",
                             eng->engram_queue_lookahead ? 1 : 0,
                             eng->engram_queue_lookahead && !ds41::engram::engram_lookahead_enabled_from_env()
                                 ? " (INACTIVE: DS41_ENGRAM_LOOKAHEAD=0)" : "",
                             ds41::bool_value_recognised(qla_env) ? "" : " WARNING: value must be 0 or 1");
            }
        }
        eng->end_early_enabled = ds41::parse_end_early_env();
        eng->early_publish_enabled = ds41::early_publish::parse_env(std::getenv("DS41_EARLY_PUBLISH"));
        if (cfg->rank == 0) {
            std::fprintf(stderr, "[ds41_engine] rank=0 DS41_EARLY_PUBLISH=%d\n", eng->early_publish_enabled ? 1 : 0);
        }
        eng->first_token_first = ds41::first_token::parse_env(std::getenv("DS41_FIRST_TOKEN_FIRST"));
        if (cfg->rank == 0) {
            std::fprintf(stderr, "[ds41_engine] rank=0 DS41_FIRST_TOKEN_FIRST=%d\n", eng->first_token_first ? 1 : 0);
        }
        eng->batch_prefix_sample = ds41::sync_opt::env_sync_batch_prefix_sample();
        if (const char* bp = std::getenv("DS41_BATCH_PREFILL")) {
            eng->batch_prefill_enabled = (std::atoi(bp) != 0);
        }
        if (eng->prefill_batch_cap > 0) {
            std::fprintf(stderr, "[ds41_engine] rank=%u DS41_PREFILL_BATCH_CAP=%d\n",
                         cfg->rank, eng->prefill_batch_cap);
        }

        const char* prof_env = std::getenv("DS41_PROFILE_STEP");
        const bool prof_on = (prof_env && std::atoi(prof_env) != 0);
        const char* ops_env = std::getenv("DS41_PROFILE_OPS");
        eng->profile_ops_enabled = (ops_env && std::atoi(ops_env) != 0);
        eng->prefill_prof.enabled = prof_on;
        eng->prefill_prof.rank = cfg->rank;
        eng->decode_prof.enabled = prof_on;
        eng->decode_prof.rank = cfg->rank;
        if (prof_on) {
            eng->cluster.set_profiler(&eng->decode_prof);
            eng->engram_store.set_profiler(&eng->decode_prof);
        }

        eng->vision_enabled = (cfg->enable_vision != 0u);
        const bool has_pack = (cfg->pack_path && cfg->pack_path[0] != '\0');
        const bool has_peers = (cfg->peers && cfg->peers[0] != '\0');

        if (has_pack) {
            // DS41_OFFLOAD_EMBED: keep embed.weight on NVMe behind a host row cache (W <= 2).
            const auto embed_plan = ds41::embed_offload::decide(
                static_cast<int>(cfg->world_size), std::getenv("DS41_OFFLOAD_EMBED"),
                ds41::causal_refiner::env_may_load_refiner());
            if (embed_plan.note) {
                std::fprintf(stderr, "[ds41_engine] rank=%u %s: embed.weight %s\n", cfg->rank, embed_plan.note,
                             embed_plan.fatal ? "cannot be offloaded, set DS41_OFFLOAD_EMBED=0" : "stays resident");
            }
            if (embed_plan.fatal) return DS41_ERR_INVALID_ARG;
            // Keep only a part of the draft model's experts in memory (one node).
            const auto draft_plan = ds41::dspark_expert_cache::decide(
                static_cast<int>(cfg->world_size), tp_policy.nvme_offload, std::getenv("DS41_TP1_DSPARK_EXPERT_CACHE"));
            if (draft_plan.note) {
                std::fprintf(stderr, "[ds41_engine] rank=%u DS41_TP1_DSPARK_EXPERT_CACHE %s\n", cfg->rank, draft_plan.note);
            }
            if (draft_plan.fatal) return DS41_ERR_INVALID_ARG;

            // Fail-closed: load O_DIRECT VMM pack & validate rank/world_size
            ds41::pack::PackLoadOptions load_opts{};
            // DS41_PACK_AHEAD=1 (default) reads the next part of the pack while this one is checked.
            // Setting 0 turns it off; setting 0 or 1 explicitly also prints the load times.
            const char* const pack_ahead = std::getenv("DS41_PACK_AHEAD");
            ds41::pack::PackLoadTimes pack_times{};
            load_opts.read_ahead = !(pack_ahead && std::strcmp(pack_ahead, "0") == 0);
            if (pack_ahead && (std::strcmp(pack_ahead, "0") == 0 || std::strcmp(pack_ahead, "1") == 0)) {
                load_opts.times = &pack_times;
            }
            ds41::pack::ExternalTensorSinks sinks;
            if (embed_plan.offload) sinks.add(&eng->embed_cache);
            const bool draft_cache = draft_plan.slots > 0 && eng->draft_experts.configure(cfg->pack_path, draft_plan.slots);
            if (draft_cache) {
                sinks.add(&eng->draft_experts);
            } else if (draft_plan.slots > 0) {
                std::fprintf(stderr, "[ds41_engine] rank=%u DS41_TP1_DSPARK_EXPERT_CACHE needs io_uring to read '%s', all draft "
                             "experts stay in memory\n", cfg->rank, cfg->pack_path);
            }
            // DS41_DENSE_ONE_COPY: the raw weights of the large dense matrices go to host memory, the runtime packs them.
            const auto dense_plan = ds41::dense_one::decide(
                static_cast<int>(cfg->world_size), tp_policy.nvme_offload, std::getenv("DS41_DENSE_ONE_COPY"));
            if (dense_plan.note) {
                std::fprintf(stderr, "[ds41_engine] rank=%u DS41_DENSE_ONE_COPY %s\n", cfg->rank, dense_plan.note);
            }
            if (dense_plan.on) sinks.add(&eng->dense_store);
            if (!sinks.empty()) load_opts.external_sink = &sinks;
            // DS41_SHARD_ATTN_DECODER: two nodes leave the other node's heads of the decoder layers in the file.
            const auto attn_plan = ds41::attn_shard_load::decide(
                static_cast<int>(cfg->world_size), std::getenv("DS41_SHARD_ATTN_DECODER"),
                ds41::attn_shard_load::dec_cqsp64_requested());
            if (attn_plan.note) {
                std::fprintf(stderr, "[ds41_engine] rank=%u %s: the attention stays whole\n", cfg->rank, attn_plan.note);
            }
            if (attn_plan.on) load_opts.block_of = &ds41::attn_shard_load::block_of;
            eng->dense_store.configure(load_opts.block_of, static_cast<int>(cfg->rank), static_cast<int>(cfg->world_size));
            const auto page_kinds = ds41::page_kinds::switch_from_env(static_cast<int>(cfg->world_size));
            if (page_kinds.weights()) {
                // The loader also fills the host memory of the draft experts while the sorted pages wait.
                const uint64_t draft_mib = draft_cache ? (eng->draft_experts.pool_bytes() >> 20) + 1u : 0u;
                load_opts.slab_memory = {&ds41::page_kinds::alloc, &ds41::page_kinds::release, ds41::resolve_min_free_ram_mib(cfg->min_free_ram_mib) + draft_mib,
                                         page_kinds.experts() && cfg->world_size > 2}; // else they are slots
            }
            const auto pack_start = std::chrono::steady_clock::now();
            if (!eng->vmm_loader.load_file(cfg->pack_path, load_opts)) {
                std::fprintf(stderr, "[ds41_engine] rank=%u failed to load pack '%s'\n",
                             cfg->rank, cfg->pack_path);
                return DS41_ERR_INVALID_ARG;
            }
            if (load_opts.times) {
                std::fprintf(stderr, "[ds41_engine] rank=%u pack loaded in %.3f s: setup=%.3f read=%.3f wait=%.3f verify=%.3f "
                             "ahead=%zu fallback=%zu\n", cfg->rank,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - pack_start).count(),
                             pack_times.setup, pack_times.read, pack_times.wait, pack_times.verify, pack_times.ahead, pack_times.fallback);
            }
            eng->dense_store.loaded();
#if defined(DS41_CUDA_MALLOC_SLAB)
            if (page_kinds.weights() && eng->vmm_loader.slab_is_device() &&
                !ds41::page_kinds::log_speed(eng->vmm_loader.slab_data(), eng->vmm_loader.payload_bytes(), static_cast<int>(cfg->rank), "weights")) {
                eng->tp4_runtime.mark_teardown_quarantined(); // the GPU may still read the slab, nothing is given back
                return DS41_ERR_INVALID_ARG;
            }
#endif
            const auto& hdr = eng->vmm_loader.header();
            if (hdr.rank != cfg->rank || hdr.world_size != cfg->world_size) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%u pack header mismatch (pack rank=%u world=%u, cfg rank=%u world=%u)\n",
                    cfg->rank, hdr.rank, hdr.world_size, cfg->rank, cfg->world_size);
                return DS41_ERR_INVALID_ARG;
            }
            if (eng->vmm_loader.cut_payload_bytes() != 0u) {
                std::fprintf(stderr, "[ds41_engine] rank=%u decoder attention: only the heads of this node, %.1f MiB less\n",
                             cfg->rank, static_cast<double>(eng->vmm_loader.cut_payload_bytes()) / 1048576.0);
            }
            // When lazy Vision NVMe offload skipped SEC_VISION_VIT at boot (W <= 2),
            // attach an on-demand VisionNvmeOffloadManager to `eng` (0 MiB resident while idle).
            if (tp_policy.lazy_vision &&
                (eng->vmm_loader.skip_section_mask() &
                 (1u << static_cast<uint32_t>(ds41::pack::SEC_VISION_VIT))) != 0u) {
                if (const auto* vhooks = ::ds41::vision_offload::get_engine_hooks();
                    vhooks && vhooks->attach_pack_slices_for_owner) {
                    std::string voff_err;
                    const bool voff_ok = vhooks->attach_pack_slices_for_owner(
                        eng.get(), cfg->pack_path, hdr.checkpoint_sha256,
                        ::ds41::vision_offload::env_vision_idle_unload_sec(), &voff_err);
                    if (voff_ok) {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u attached VisionNvmeOffloadManager for skipped SEC_VISION_VIT "
                            "(0 MiB resident while idle)\n", cfg->rank);
                    } else if (!voff_err.empty()) {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u vision offload manager not attached: %s\n",
                            cfg->rank, voff_err.c_str());
                    }
                }
            }

            uint64_t h = 14695981039346656037ULL;
            const uint64_t num_tensors = static_cast<uint64_t>(eng->vmm_loader.num_tensors());
            // What the loader leaves in the file or on the drive counts too, so no setting invalidates the KV files on disk.
            const uint64_t payload_bytes = static_cast<uint64_t>(eng->vmm_loader.payload_bytes()) +
                                           eng->vmm_loader.external_payload_bytes() + eng->vmm_loader.cut_payload_bytes();
            h = fnv1a_update(h, hdr.checkpoint_sha256, sizeof(hdr.checkpoint_sha256));
            h = fnv1a_update(h, &num_tensors, sizeof(num_tensors));
            h = fnv1a_update(h, &payload_bytes, sizeof(payload_bytes));
            eng->startup_digest = h;

            // Bind zero-copy weights (accept full 40-layer packs AND partial packs for testing!)
            std::string tp2_expb_arg;
            if (tp_policy.nvme_offload) {
                const char* env_expb = std::getenv("DS41_TP2_EXPERTS_BIN");
                const std::string cand = ds41::runtime::tp2_stage_a::resolve_tp2_experts_bin_path(
                    cfg->pack_path ? std::string(cfg->pack_path) : std::string{}, env_expb);
                // A pack with experts of its own comes without the file: one next to it is from an earlier pack.
                const bool named = env_expb != nullptr && env_expb[0] != '\0';
                if (named || !ds41::runtime::tp2_stage_a::pack_has_routed_experts(eng->vmm_loader.entries())) {
                    tp2_expb_arg = cand;
                } else if (!cand.empty() && ::access(cand.c_str(), F_OK) == 0) {
                    std::fprintf(stderr, "[ds41_engine] rank=%u uses the experts in %s, not %s\n",
                                 cfg->rank, cfg->pack_path, cand.c_str());
                }
            }
            std::string bind_err;
            ds41::dspark_expert_cache::DsparkExpertStore* const draft_experts =
                draft_cache && !eng->draft_experts.empty() ? &eng->draft_experts : nullptr;
            if (draft_experts && !draft_experts->open(&bind_err)) {
                std::fprintf(stderr, "[ds41_engine] rank=%u FATAL: %s\n", cfg->rank, bind_err.c_str());
                return DS41_ERR_INVALID_ARG;
            }
            if (draft_experts) {
                std::fprintf(stderr, "[ds41_engine] rank=%u draft experts: %d of %d in memory (%.1f MiB), the others stay in '%s'\n",
                             cfg->rank, draft_experts->slots(), ds41::dspark_expert_cache::kAllExperts,
                             static_cast<double>(draft_experts->pool_bytes()) / 1048576.0, cfg->pack_path);
            }
            if (!eng->tp4_weights.bind_from_pack(
                    eng->vmm_loader,
                    static_cast<int>(cfg->rank),
                    static_cast<int>(cfg->world_size),
                    /*require_all_40=*/false,
                    &bind_err,
                    tp2_expb_arg,
                    draft_experts,
                    dense_plan.on ? &eng->dense_store : nullptr)) {
                std::fprintf(stderr, "[ds41_engine] rank=%u bind_from_pack failed: %s\n",
                             cfg->rank, bind_err.c_str());
                return DS41_ERR_INVALID_ARG;
            }
            const auto* const embed_e = eng->vmm_loader.find(ds41::embed_offload::kTensorName);
            if (embed_plan.offload && embed_e && eng->vmm_loader.is_tensor_skipped(embed_e)) {
                std::string embed_err;
                if (!eng->embed_cache.open(cfg->pack_path, *embed_e, &embed_err) ||
                    !eng->tp4_weights.attach_embed_cache(&eng->embed_cache, &embed_err)) {
                    std::fprintf(stderr, "[ds41_engine] rank=%u FATAL: %s\n", cfg->rank, embed_err.c_str());
                    return DS41_ERR_INVALID_ARG;
                }
                const auto& src = eng->embed_cache.source();
                std::fprintf(stderr,
                    "[ds41_engine] rank=%u embed.weight offloaded: %.1f MiB at offset %llu of '%s', "
                    "%u rows cached, %.1f MiB host RAM\n",
                    cfg->rank, static_cast<double>(src.nbytes) / 1048576.0,
                    static_cast<unsigned long long>(src.offset), src.path.c_str(),
                    eng->embed_cache.geometry().hot_rows,
                    static_cast<double>(eng->embed_cache.host_bytes()) / 1048576.0);
            }
            eng->num_bound_layers = eng->tp4_weights.num_bound_layers();
            eng->use_tp4_runtime = true;

            // Find contiguous layer range [start_layer, end_layer)
            int start_layer = -1;
            int end_layer = 0;
            for (int L = 0; L < ds41::kNumLayers; ++L) {
                if (eng->tp4_weights.has_layer(L)) {
                    if (start_layer < 0) start_layer = L;
                    end_layer = L + 1;
                } else if (start_layer >= 0) {
                    break;
                }
            }
            if (start_layer < 0 || end_layer <= start_layer) {
                return DS41_ERR_INVALID_ARG;
            }

            // Connect Dual-Rail RoCE mesh + Rank-0 TCP control channel when world_size > 1
            if (cfg->world_size > 1) {
                if (!has_peers) {
                    std::fprintf(stderr, "[ds41_engine] rank=%u world_size=%u requires --peers\n",
                                 cfg->rank, cfg->world_size);
                    return DS41_ERR_INVALID_ARG;
                }
                if (!eng->cluster.init(
                        static_cast<int>(cfg->rank),
                        static_cast<int>(cfg->world_size),
                        eng->num_bound_layers,
                        cfg->peers,
                        cfg->verbs)) {
                    return DS41_ERR_INTERNAL;
                }
            }

            // Attach both external NVMe Engram layers (RawUringEngramReader; defers
            // hot RAM-cache allocation until right after `tp4_runtime.init()` so auto-sizing reads
            // exact post-runtime live `MemAvailable` instead of a conservative pre-runtime estimate!).
            const std::string pack_dir = dirname_of(std::string(cfg->pack_path));
            std::string hash_error;
            const bool engram_ready = eng->engram_store.init(
                pack_dir, hash_error,
                static_cast<int>(cfg->rank),
                static_cast<int>(cfg->world_size),
                &eng->cluster,
                &eng->slot_history,
                /*kv_budget_mib=*/0u,
                /*defer_hot_cache=*/true);
            // The weight binder treats projections as optional. Without these
            // the runtime would silently skip a layer even with both shards.
            bool projections_ready = true;
            for (int lid : ds41::kEngramLayers) {
                if (lid < start_layer || lid >= end_layer || !eng->tp4_weights.layer(lid).engram.valid()) {
                    projections_ready = false;
                }
            }
            if (!engram_ready || !projections_ready) {
                if (!hash_error.empty() || !ds41::explicit_opt_in("DS41_ALLOW_NO_ENGRAM")) {
                    std::fprintf(stderr, "[ds41_engine] rank=%u FATAL: Engram L1/L14 initialization failed: %s\n",
                        cfg->rank, hash_error.empty() ? "missing or invalid shard or projection" : hash_error.c_str());
                    return DS41_ERR_INTERNAL;
                }
                (void)eng->engram_store.close();
                std::fprintf(stderr, "[ds41_engine] rank=%u WARNING: DS41_ALLOW_NO_ENGRAM=1, Engram disabled\n",
                             cfg->rank);
            }

            // Bind tokenizer/checkpoint SHA-256 & load PersistentSpecMemory on rank 0
            // When Weightless GLP is enabled, isolate both the SHA-256 key and file path by namespace tag!
            if (cfg->rank == 0 && eng->spec_mem_enabled) {
                std::array<uint8_t, 32> tok_sha{};
                std::memcpy(tok_sha.data(), hdr.checkpoint_sha256, 32u);
                eng->spec_mem_path = ds41::spec_mem::resolve_spec_mem_path_from_env();
                if (eng->glp_file.enabled) {
                    uint8_t mix[64]{};
                    std::memcpy(mix, tok_sha.data(), 32u);
                    std::memcpy(mix + 32u, eng->glp_file.effective_digest.data(), 32u);
                    tok_sha = ds41::glp::sha256_bytes(mix, sizeof(mix));
                    if (!eng->spec_mem_path.empty()) {
                        eng->spec_mem_path += "." + eng->glp_file.cache_namespace_tag;
                    }
                }
                eng->spec_memory.set_tokenizer_sha256(tok_sha);
                if (!eng->spec_mem_path.empty() && file_exists_regular(eng->spec_mem_path)) {
                    if (eng->spec_memory.load_from_file(eng->spec_mem_path, tok_sha)) {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=0 loaded PersistentSpecMemory '%s' (occupied=%zu/%zu slots)\n",
                            eng->spec_mem_path.c_str(), eng->spec_memory.occupied_slots(),
                            eng->spec_memory.total_slots());
                    }
                }
            }

            // Load strictly immutable Read-Only Corpus Suffix Tree (`DS41CSUF` < 2 MiB, 100% BINV=1)
            if (cfg->rank == 0 && eng->corpus_suffix_cfg.enabled &&
                !eng->corpus_suffix_cfg.corpus_path.empty()) {
                std::array<uint8_t, 32> tok_sha{};
                std::memcpy(tok_sha.data(), hdr.checkpoint_sha256, 32u);
                if (file_exists_regular(eng->corpus_suffix_cfg.corpus_path) &&
                    eng->corpus_suffix_tree.load_from_file(eng->corpus_suffix_cfg.corpus_path, &tok_sha)) {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=0 loaded Pass 28B ReadOnlyCorpusSuffixTree '%s' "
                        "(nodes=%zu, %.1f KiB, max_depth=%u, docs=%u, tokens=%llu)\n",
                        eng->corpus_suffix_cfg.corpus_path.c_str(),
                        eng->corpus_suffix_tree.num_nodes(),
                        static_cast<double>(eng->corpus_suffix_tree.memory_bytes()) / 1024.0,
                        eng->corpus_suffix_tree.max_depth(),
                        eng->corpus_suffix_tree.source_docs(),
                        static_cast<unsigned long long>(eng->corpus_suffix_tree.source_tokens()));
                } else {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=0 Pass 28B ReadOnlyCorpusSuffixTree fail-closed on '%s' (continuing with empty tree)\n",
                        eng->corpus_suffix_cfg.corpus_path.c_str());
                }
            }

            const uint64_t eff_min_free_mib = ds41::resolve_min_free_ram_mib(cfg->min_free_ram_mib);
            // Auto-attach 0-ULP Certified Per-Row INT8 LM Head (`ds41_cert_int8_head_rank{r}.bin`) if present
            // DS41_LMHEAD_G16 (default 1) builds its two 4-bit planes instead. No fallback if that fails: the
            // planes decide whether this rank takes part in the threshold exchange, so a rank without them
            // must not start. The startup agreement compares the choice between the ranks.
            if (ds41::lmhead_g16::wants_planes(std::getenv("DS41_LMHEAD_G16"), eng->tp4_weights.fits_lmhead_g16())) {
                std::string g16_err;
                if (!eng->tp4_weights.build_lmhead_g16_from_bf16(&g16_err)) {
                    std::fprintf(stderr, "[ds41_engine] rank=%u FATAL: DS41_LMHEAD_G16=1: %s\n", cfg->rank, g16_err.c_str());
                    return DS41_ERR_INTERNAL;
                }
                const int head_rows = eng->tp4_weights.lmhead_g16().vocab_local;
                std::fprintf(stderr, "[ds41_engine] rank=%u built 0-ULP two-stage 4-bit LM head on GPU: %.1f MB, INT8 table (%.1f MB) not loaded\n",
                             cfg->rank, 1e-6 * static_cast<double>(ds41::lmhead_g16::table_bytes(head_rows)),
                             1e-6 * static_cast<double>(ds41::lmhead_g16::int8_table_bytes(head_rows)));
            } else {
                const std::string cert_path =
                    pack_dir + "/ds41_cert_int8_head_rank" + std::to_string(cfg->rank) + ".bin";
                std::string cert_err;
                if (eng->tp4_weights.load_cert_int8_head(cert_path, &cert_err, eff_min_free_mib)) {
                    std::fprintf(stderr, "[ds41_engine] rank=%u attached 0-ULP cert-int8 LM head: %s\n",
                                 cfg->rank, cert_path.c_str());
                } else if (const char* cb = std::getenv("DS41_CERT_INT8_BUILD"); cb && std::atoi(cb) != 0) {
                    if (eng->tp4_weights.build_cert_int8_head_from_bf16(&cert_err, eff_min_free_mib)) {
                        std::fprintf(stderr, "[ds41_engine] rank=%u built 0-ULP cert-int8 LM head on GPU\n",
                                     cfg->rank);
                    }
                }
            }

            // Auto-attach L2-resident Rank-256 INT8 SVD Drafter Head (`ds41_dspark_svd256.bin`)
            // when `DS41_DSPARK_SVD_HEAD=1` or `DS41_DSPARK_SVD_PATH` is explicitly configured.
            {
                const char* svd_path_env = std::getenv("DS41_DSPARK_SVD_PATH");
                const bool explicit_svd_path = (svd_path_env && svd_path_env[0] != '\0');
                const bool svd_head_req = ds41::runtime::dspark_svd::env_dspark_svd_head_enabled();
                if (svd_head_req || explicit_svd_path) {
                    const std::string svd_path = explicit_svd_path
                        ? std::string(svd_path_env)
                        : (pack_dir + "/ds41_dspark_svd256.bin");
                    std::string svd_err;
                    if (eng->tp4_weights.load_dspark_svd_head(svd_path, &svd_err)) {
                        const auto& sh = eng->tp4_weights.dspark_svd_head();
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u attached L2-resident Rank-%d INT8 SVD drafter head: %s (rescore_k=%d, 11.0 MB/rank)\n",
                            cfg->rank, sh.rank_svd, svd_path.c_str(),
                            ds41::runtime::dspark_svd::env_dspark_svd_rescore_k());
                    } else if (explicit_svd_path) {
                        std::fprintf(stderr, "[ds41_engine] rank=%u FATAL: failed to load DS41_DSPARK_SVD_PATH '%s': %s\n",
                                     cfg->rank, svd_path.c_str(), svd_err.c_str());
                        return DS41_ERR_INTERNAL;
                    } else {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u WARNING: DS41_DSPARK_SVD_HEAD=1 requested but '%s' unavailable (%s); falling back to INT4/INT8 head\n",
                            cfg->rank, svd_path.c_str(), svd_err.c_str());
                    }
                }
            }

            ds41::runtime::ForwardConfig fcfg{};
            fcfg.max_slots = static_cast<int>(cfg->max_slots);
            fcfg.kv_pool_tokens = cfg->kv_pool_tokens ? static_cast<int>(cfg->kv_pool_tokens) : 524288;
            fcfg.max_model_len = cfg->max_model_len ? static_cast<int>(cfg->max_model_len) : ds41::kMaxCtx;
            int env_chunk = 16384; // Default 16K Layer-Major MoE Superbatch, clamped below if MemAvailable is tight.
            if (!tp_topo.uses_rdma) {
                env_chunk = tp_topo.default_prefill_chunk;
            }
            if (const char* ec = std::getenv("DS41_PREFILL_CHUNK"); ec && ec[0] != '\0') {
                int parsed = std::atoi(ec);
                if (parsed >= 64 && parsed <= ds41::runtime::kMaxPrefillChunk) env_chunk = parsed;
            }
            // The scratch buffers get room for the chunks of the long rule, on all ranks or on none.
            int32_t long_rows = ds41::prefill_long_rows(std::getenv("DS41_PREFILL_LONG_ROWS"), static_cast<int>(cfg->world_size), env_chunk);
            const bool long_asked = long_rows > 0;
            if (long_rows > fcfg.max_model_len || eng->tp4_weights.tp2_experts_bin_path().empty() ||
                start_layer != 0 || end_layer != ds41::kNumLayers || !eng->cluster.sp_prefill_enabled() ||
                ds41::long_chunk_blocker() != nullptr) {
                long_rows = 0;
            }
            // Enforce configured free-RAM floor when > 8192 superbatch is requested
            size_t avail_mib = 0u;
            const bool avail_known = read_proc_memavailable_mib(avail_mib);
            if (env_chunk > 8192) {
                if (avail_known) {
                    // Measured on two nodes: 3,756 MiB of buffers with 16,384 rows, 4,182 MiB with 18,432, and 0.23 MiB for each
                    // row more with all that comes on top. This asks for 4,672 MiB.
                    if (long_rows > 0 && avail_mib < eff_min_free_mib + static_cast<size_t>(long_rows * 0.25 + 64.0)) long_rows = 0;
                    const size_t need_mib = ds41::chunk_start_mib(static_cast<int>(cfg->world_size), env_chunk);
                    if (avail_mib < eff_min_free_mib + need_mib) {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u WARNING: MemAvailable=%zu MiB < hard_floor(%zu)+buffers(%zu) MiB for DS41_PREFILL_CHUNK=%d; clamping to 8192\n",
                            cfg->rank, avail_mib, static_cast<size_t>(eff_min_free_mib), need_mib, env_chunk);
                        env_chunk = 8192;
                        long_rows = 0;
                    }
                } else {
                    long_rows = 0; // nobody knows whether they fit
                }
            }
            // On TP4 with paired-32K active and ample free RAM, size physical buffers for up to
            // +256 absorbed final-chunk tail rows (16,640) while keeping logical max_prefill_chunk = 16,384.
            const size_t tail_need_mib = ds41::chunk_start_mib(
                static_cast<int>(cfg->world_size), ds41::paired_32k::kMaxChunk1Tokens);
            int32_t tail_rows = ds41::paired_32k::tail_absorb_boot_rows(
                static_cast<int>(cfg->world_size),
                env_chunk,
                long_rows,
                fcfg.max_model_len,
                start_layer == 0 && end_layer == ds41::kNumLayers,
                eng->cluster.sp_prefill_enabled(),
                ds41::paired_32k::env_paired_32k_enabled(),
                avail_known,
                avail_mib,
                eff_min_free_mib,
                tail_need_mib);
            const bool tail_asked = tail_rows > 0;
            // Each rank looked at its own memory. A chunk needs the same rows on every rank.
            int32_t agreed_chunk = std::max(env_chunk, std::max(long_rows, tail_rows));
            int chunk_rank = 0;
            const bool want_guard = ds41::ctrl::link_guard_enabled_from_env();
            if (!eng->cluster.agree_on_smallest(agreed_chunk, chunk_rank, "prefill chunk", want_guard)) {
                return DS41_ERR_INTERNAL;
            }
            if (long_rows > 0) {
                long_rows = agreed_chunk > ds41::runtime::kMaxPrefillChunk ? agreed_chunk : 0;
                tail_rows = 0;
            } else if (tail_asked) {
                tail_rows = agreed_chunk > ds41::runtime::kMaxPrefillChunk
                    ? ds41::paired_32k::max_chunk1_tokens(agreed_chunk, static_cast<int>(cfg->world_size))
                    : 0;
                if (tail_rows <= ds41::runtime::kMaxPrefillChunk) tail_rows = 0;
            } else {
                long_rows = 0;
                tail_rows = 0;
            }
            agreed_chunk = std::min(agreed_chunk, ds41::runtime::kMaxPrefillChunk);
            if (agreed_chunk != env_chunk) {
                std::fprintf(stderr, "[ds41_engine] rank=%u NOTICE: prefill chunk %d instead of %d, as on rank %d\n",
                             cfg->rank, agreed_chunk, env_chunk, chunk_rank);
                env_chunk = agreed_chunk;
            }
            fcfg.min_free_ram_mib = eff_min_free_mib;
            fcfg.decode_max_m = eng->decode_max_m;
            fcfg.max_active_reqs = static_cast<int>(eng->max_active_reqs);
            fcfg.active128_graph = eng->active128_graph_requested;
            fcfg.idx_split = ds41::runtime::idx_split_enabled(static_cast<int>(cfg->world_size));
            fcfg.max_batch_tokens = std::max(std::min(env_chunk, fcfg.max_model_len), std::max(long_rows, tail_rows));
            eng->cluster.set_max_paired_chunk1(
                ds41::paired_32k::max_chunk1_tokens(fcfg.max_batch_tokens, static_cast<int>(cfg->world_size)));
            const bool wide_nvme_offload =
                ds41::tp::uses_nvme_offload(static_cast<int>(cfg->world_size)) &&
                !eng->tp4_weights.tp2_experts_bin_path().empty();
            if (eng->wide_verify_cfg.enabled() && !wide_nvme_offload) {
                const int wide_m = std::min(eng->wide_verify_cfg.max_m, fcfg.max_model_len);
                fcfg.max_batch_tokens   = std::max(fcfg.max_batch_tokens, wide_m);
                fcfg.wide_verify_max_m  = wide_m;
                fcfg.wide_verify_max_runs = std::min(fcfg.max_slots, ds41::wide_verify::kWideMaxRuns);
                eng->cluster.set_wide_verify_limits(
                    fcfg.wide_verify_max_m, fcfg.wide_verify_max_runs, fcfg.max_slots, fcfg.max_model_len);
            } else if (eng->wide_verify_cfg.enabled() && wide_nvme_offload && cfg->rank == 0) {
                std::fprintf(stderr,
                             "[ds41_engine] DS41_WIDE_VERIFY_MAX_M=%d skipped under NVMe expert offload (0 B allocated)\n",
                             eng->wide_verify_cfg.max_m);
            }
            if (fcfg.max_batch_tokens < static_cast<int>(eng->max_active_reqs)) {
                fcfg.max_batch_tokens = static_cast<int>(eng->max_active_reqs);
            }
            if (fcfg.max_batch_tokens < ds41::runtime::kMaxDecodeBatch) {
                fcfg.max_batch_tokens = ds41::runtime::kMaxDecodeBatch;
            }
            eng->max_prefill_chunk = (long_rows > 0 || tail_rows > 0) ? env_chunk : fcfg.max_batch_tokens;
            std::fprintf(stderr,
                         "[ds41_engine] rank=%u max_prefill_chunk=%d (DS41_PREFILL_CHUNK max=%d, scratch ~%.0f MiB, MemAvailable=%zu MiB)\n",
                         cfg->rank, eng->max_prefill_chunk, ds41::runtime::kMaxPrefillChunk,
                         static_cast<double>(fcfg.max_batch_tokens) * 0.205 + 42.0, avail_mib);
            fcfg.start_layer = start_layer;
            fcfg.end_layer = end_layer;
            fcfg.run_embed = eng->tp4_weights.embed_bound();
            fcfg.run_lm_head = eng->tp4_weights.final_norm().valid() && eng->tp4_weights.head_weight().valid();
            fcfg.vision_enabled = eng->vision_enabled;
            // W2-1 Phase 2 (L5-Rebal, W=2 only): agree on Rank-1 primary lazy Vision ownership BEFORE
            // `tp4_runtime.init` so `auto_headroom_mib` safely reclaims 9,728 -> 8,704 MiB (+118 experts/rank)
            // when DS41_VISION=1 and lazy replicated offload is active. W=1, W=3, W=4 execute zero extra RPCs.
            if (tp_policy.vision_rank1_owner) {
                bool pre_has_ext_pack = (cfg->vision_pack_path && cfg->vision_pack_path[0] != '\0');
                if (!pre_has_ext_pack) {
                    if (const char* vp_env = std::getenv("DS41_VISION_PACK"); vp_env && vp_env[0] != '\0') {
                        pre_has_ext_pack = true;
                    }
                }
                const bool pre_vis_sec_skipped =
                    (eng->vmm_loader.skip_section_mask() &
                     (1u << static_cast<uint32_t>(ds41::pack::SEC_VISION_VIT))) != 0u;
                std::string pre_layout_err;
                const ds41::vision_tp::VisionWeightLayout pre_layout =
                    (eng->vision_enabled && !pre_has_ext_pack)
                        ? (pre_vis_sec_skipped
                               ? ds41::vision::detect_pack_vision_layout_metadata(eng->vmm_loader, &pre_layout_err)
                               : ds41::vision::detect_pack_vision_layout(eng->vmm_loader, &pre_layout_err))
                        : ds41::vision_tp::VisionWeightLayout::None;
                const bool pre_replicated = (pre_layout == ds41::vision_tp::VisionWeightLayout::Replicated);
                const bool pre_vis_tp = ds41::vision_tp::effective_vision_tp(
                    ds41::vision_tp::env_vision_tp(),
                    pre_layout == ds41::vision_tp::VisionWeightLayout::ShardedTp4,
                    cfg->world_size);
                bool pre_mgr_ready = false;
                if (cfg->rank == ds41::vision_rank1::kOwnerRank) {
                    const auto* vhooks = ::ds41::vision_offload::get_engine_hooks();
                    auto* vmgr = (vhooks && vhooks->get_manager_for_owner)
                        ? vhooks->get_manager_for_owner(eng.get())
                        : nullptr;
                    pre_mgr_ready = (vmgr != nullptr &&
                                     vmgr->num_tensors() == ds41::vision::VisionConfig1214::kExpectedTensors);
                }
                int32_t agreed_vis_r1 = ds41::vision_rank1::rank_eligible(
                    cfg->world_size, cfg->rank, eng->vision_enabled, pre_vis_tp,
                    pre_vis_sec_skipped, pre_replicated, pre_has_ext_pack,
                    tp_policy.lazy_vision, pre_mgr_ready) ? 1 : 0;
                int vis_r1_rank = static_cast<int>(cfg->rank);
                if (!eng->cluster.agree_on_smallest(agreed_vis_r1, vis_r1_rank, "vision rank1 owner", want_guard)) {
                    return DS41_ERR_INTERNAL;
                }
                eng->vision_rank1_owner = ds41::vision_rank1::effective(cfg->world_size, agreed_vis_r1 != 0);
            }
            fcfg.vision_rank1_owner = eng->vision_rank1_owner;
            fcfg.tp2_experts_bin_path = eng->tp4_weights.tp2_experts_bin_path();

            ds41::runtime::Tp4CommHooks comm_hooks = eng->cluster.make_comm_hooks();
            ds41::runtime::EngramRuntimeProvider engram_prov = eng->engram_store.make_provider();

            std::string rt_err;
            // Nodes that pack their matrices at different speeds have not lost each other (5 s otherwise).
            const bool packs = eng->tp4_weights.dense_store() != nullptr;
            bool pack_wait_changed = false;
            const int64_t pack_wait_ms = packs
                ? ds41::dense_one::startup_pack_wait_ms_from_env(&pack_wait_changed)
                : 0;
            if (packs && pack_wait_changed) {
                std::fprintf(stderr,
                             "[ds41_engine] rank=%u NOTICE: %s=%lld s (clamped/defaulted to %d..%d s)\n",
                             cfg->rank, ds41::dense_one::kStartupPackWaitEnv,
                             static_cast<long long>(pack_wait_ms / 1000LL),
                             ds41::dense_one::kStartupPackWaitMinSec,
                             ds41::dense_one::kStartupPackWaitMaxSec);
            }
            bool rt_ok = false;
            {
                ds41::dense_one::ScopedHostWait pack_wait_guard(eng->cluster, packs, pack_wait_ms);
                rt_ok = eng->tp4_runtime.init(&eng->tp4_weights, fcfg, comm_hooks, engram_prov, &rt_err);
            }
            if (!rt_ok) {
                std::fprintf(stderr, "[ds41_engine] rank=%u Ds41Tp4Runtime::init failed: %s\n",
                             cfg->rank, rt_err.c_str());
                return DS41_ERR_INTERNAL;
            }
            // One long chunk instead of a full and a shorter one: only if a row gets the same bits in both, as a reused prefix needs too.
            if (long_asked) {
                const bool same_bits = eng->tp4_runtime.micro_cont_runtime_ready() && ds41::prefix_resume::one_class(prefix_dispatch_thresholds(eng.get()));
                eng->prefill_chunks.long_rows = same_bits ? long_rows : 0;
                const char* const blocker = ds41::long_chunk_blocker();
                std::fprintf(stderr, "[ds41_engine] rank=%u DS41_PREFILL_LONG_ROWS=%d%s%s\n", cfg->rank, eng->prefill_chunks.long_rows,
                             eng->prefill_chunks.long_rows > 0 ? "" : blocker ? ", needs the shipped value of "
                             : " (off on one of the ranks: another setting than shipped, too little free memory or no expert file)",
                             eng->prefill_chunks.long_rows > 0 || !blocker ? "" : blocker);
            }
            if (eng->glp_file.enabled) {
                std::string glp_rt_err;
                if (!eng->tp4_runtime.set_glp(eng->glp_file, &glp_rt_err)) {
                    std::fprintf(stderr, "[ds41_engine] rank=%u Ds41Tp4Runtime::set_glp failed: %s\n",
                                 cfg->rank, glp_rt_err.c_str());
                    return DS41_ERR_INTERNAL;
                }
                if (eng->glp_file.is_noop()) {
                    // Release host direction payload when alpha == 0.0f so zero persistent host direction RAM is kept.
                    std::vector<ds41::GlpLayerDirection>().swap(eng->glp_file.layers);
                }
            }
            {
                // Both bounds that decide which prefill a row gets and which rows a cached turn may reuse.
                const int32_t pp_rows = eng->tp4_runtime.pingpong_min_rows();
                const std::string pp = pp_rows > eng->max_prefill_chunk ? "off" : "from " + std::to_string(pp_rows) + " rows";
                std::fprintf(stderr, "[ds41_engine] rank=%u prefill path: ping-pong %s (GLP %s), prefix cache class from %d rows\n",
                             cfg->rank, pp.c_str(), eng->tp4_runtime.glp_active() ? "active" : "off",
                             ds41::prefix_resume::class_min_rows(eng->max_prefill_chunk, prefix_dispatch_thresholds(eng.get())));
            }
            eng->cluster.set_main_stream(eng->tp4_runtime.stream());

            // Native Vision (default ON; --no-vision to disable):
            //   - Legacy rank-0 mode (DS41_VISION_TP=0 on replicated packs): rank 0 binds 266 BF16
            //     weights zero-copy from rank0.ds41 (0 extra MiB) and reserves ~211.3 MiB scratch.
            //   - TP4-shared mode (DS41_VISION_TP=1, or auto-active on --shard-vision packs): all 4
            //     ranks bind their TP4 slice zero-copy from rank{r}.ds41 (0 extra MiB on replicated
            //     packs; 232.43 MiB/rank on --shard-vision packs, saving 693.15 MiB/rank) and reserve
            //     only ~86.58 MiB/rank scratch BEFORE Engram cache auto-sizing.
            //   - Data-parallel mode (DS41_VISION_DP=1, 2 to 4 ranks, replicated packs): every rank binds
            //     the full weights zero-copy (0 extra MiB) and reserves the same ~211.3 MiB as rank 0.
            eng->vision_enabled = (cfg->enable_vision != 0u);
            eng->has_all_bias_vl = eng->tp4_runtime.has_all_bias_vl();
            eng->tp4_runtime.set_vision_enabled(eng->vision_enabled);
            if (prefix_digest_enabled()) eng->tp4_runtime.record_index_query_spread();
            eng->engram_store.set_vision_enabled(eng->vision_enabled);
            std::string explicit_vpath;
            bool vis_sec_skipped = false;
            ds41::vision_tp::VisionWeightLayout pack_vis_layout = ds41::vision_tp::VisionWeightLayout::None;
            bool pack_is_sharded = false;
            ds41::vision_dp::Setting vis_dp_req = ds41::vision_dp::Setting::Off;
            int32_t agreed_auto_dp = 0;
            int auto_dp_rank = static_cast<int>(cfg->rank);
            if (eng->vision_enabled) {
                if (!eng->has_all_bias_vl) {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=%u FATAL: --vision enabled but pack '%s' is missing layers.*.ffn.gate.bias_vl\n",
                        cfg->rank, cfg->pack_path);
                    return DS41_ERR_INVALID_ARG;
                }
                if (cfg->vision_pack_path && cfg->vision_pack_path[0] != '\0') {
                    explicit_vpath = cfg->vision_pack_path;
                } else if (const char* vp_env = std::getenv("DS41_VISION_PACK"); vp_env && vp_env[0] != '\0') {
                    explicit_vpath = vp_env;
                }
                const bool vis_tp_req = ds41::vision_tp::env_vision_tp();
                vis_sec_skipped =
                    (eng->vmm_loader.skip_section_mask() &
                     (1u << static_cast<uint32_t>(ds41::pack::SEC_VISION_VIT))) != 0u;
                std::string layout_err;
                pack_vis_layout =
                    explicit_vpath.empty()
                        ? (vis_sec_skipped
                               ? ds41::vision::detect_pack_vision_layout_metadata(eng->vmm_loader, &layout_err)
                               : ds41::vision::detect_pack_vision_layout(eng->vmm_loader, &layout_err))
                        : ds41::vision_tp::VisionWeightLayout::None;
                pack_is_sharded =
                    (pack_vis_layout == ds41::vision_tp::VisionWeightLayout::ShardedTp4);
                if (pack_is_sharded && cfg->world_size != ds41::vision_tp::kVisionTpWorldSize) {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=%u FATAL: pack '%s' has TP4-sharded vision weights but world_size=%u != 4\n",
                        cfg->rank, cfg->pack_path, cfg->world_size);
                    return DS41_ERR_INVALID_ARG;
                }
                eng->vision_pack_sharded = pack_is_sharded;
                eng->vision_tp_enabled = ds41::vision_tp::effective_vision_tp(
                    vis_tp_req, pack_is_sharded, cfg->world_size);
                vis_dp_req = ds41::vision_dp::env_setting();
                if (ds41::vision_dp::conflicts_with_tp(vis_dp_req, eng->vision_tp_enabled)) {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=%u FATAL: DS41_VISION_DP=1 needs the full vision weights on every rank, but "
                        "%s gives each rank a slice. Use one of the two\n",
                        cfg->rank, pack_is_sharded ? "a --shard-vision pack" : "DS41_VISION_TP=1");
                    return DS41_ERR_INVALID_ARG;
                }
                const bool pack_is_replicated =
                    (pack_vis_layout == ds41::vision_tp::VisionWeightLayout::Replicated);
                size_t vis_avail_mib = 0u;
                const bool vis_avail_known = read_proc_memavailable_mib(vis_avail_mib);
                const bool vis_headroom_ok = ds41::vision_dp::auto_headroom_ok(
                    cfg->rank, vis_avail_known, vis_avail_mib, static_cast<size_t>(eff_min_free_mib));
                agreed_auto_dp = ds41::vision_dp::auto_rank_eligible(
                    eng->vision_enabled, eng->vision_tp_enabled, vis_sec_skipped,
                    pack_is_replicated, !explicit_vpath.empty(), vis_headroom_ok,
                    cfg->world_size, eng->cluster.sparknet_ring4(),
                    eng->cluster.ring4_peers_wired_fabric()) ? 1 : 0;
            }
            // All ranks agree unconditionally on automatic Vision DP eligibility BEFORE workers
            // reserve the 211.30 MiB encoder workspace (handling rank-0-only `--vision-pack` and
            // tight worker headroom cleanly). Pass `want_guard` so `DS41_LINK_GUARD` is preserved.
            if (!eng->cluster.agree_on_smallest(agreed_auto_dp, auto_dp_rank, "vision dp auto", want_guard)) {
                return DS41_ERR_INTERNAL;
            }
            if (eng->vision_enabled) {
                eng->vision_dp_mode = ds41::vision_dp::effective_mode(
                    vis_dp_req, eng->vision_tp_enabled, vis_sec_skipped,
                    agreed_auto_dp != 0, cfg->world_size);
                eng->vision_dp_enabled = ds41::vision_dp::mode_active(eng->vision_dp_mode);
                if (vis_dp_req == ds41::vision_dp::Setting::On && vis_sec_skipped && cfg->rank == 0) {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=0 DS41_VISION_DP=1 ignored: the vision weights are loaded on demand, so rank 0 "
                        "encodes every image. DS41_TP2_VISION_OFFLOAD=0 keeps them in memory on every rank\n");
                }
                if (eng->vision_dp_enabled && cfg->rank == 0) {
                    if (eng->vision_dp_mode == ds41::vision_dp::Mode::AutoIdle) {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=0 data-parallel vision AUTO: %u ranks share >=2 uncached images when idle "
                            "(sliced async vision active when busy)\n", cfg->world_size);
                    } else {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=0 data-parallel vision ON: %u ranks share the images of a request with "
                            "2 or more images to encode\n", cfg->world_size);
                    }
                } else if (vis_dp_req == ds41::vision_dp::Setting::Auto && cfg->rank == 0 &&
                           ds41::vision_dp::auto_world_supported(cfg->world_size) &&
                           !eng->vision_tp_enabled && !vis_sec_skipped) {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=0 data-parallel vision AUTO off (rank %d ineligible: %s)\n",
                        auto_dp_rank,
                        eng->cluster.sparknet_ring4()
                            ? (eng->cluster.ring4_peers_wired_fabric()
                                ? "external pack or low free RAM"
                                : "unverified ring4 wired DS41_PEERS routes (use DS41_VISION_DP=1 to opt in)")
                            : "external pack or low free RAM");
                }
                // Same kernel on any number of ranks: rank-0 vision, DS41_VISION_DP, DS41_VISION_TP, and DS41_VISION_ASYNC.
                eng->vision_vit_mma = ds41::vision_vit_mma::env_enabled();
                eng->vision_encoder.set_vit_mma(eng->vision_vit_mma);
                using VisionCost = ds41::vision_job::CostModel;
                eng->vision_job_cost = VisionCost(eng->vision_vit_mma ? VisionCost::kAttnTensor : VisionCost::kAttnScalar);
                if (eng->vision_vit_mma && cfg->rank == 0) {
                    std::fprintf(stderr, "[ds41_engine] rank=0 tensor-core ViT attention ON (DS41_VISION_VIT_MMA=1)\n");
                }
                const auto vis_async_req = ds41::vision_job::env_setting();
                if (ds41::vision_job::conflicts_with_tp(vis_async_req, eng->vision_tp_enabled)) {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=%u FATAL: DS41_VISION_ASYNC=1 needs the full vision weights on rank 0, but %s "
                        "gives each rank a slice. Use one of the two\n",
                        cfg->rank, pack_is_sharded ? "a --shard-vision pack" : "DS41_VISION_TP=1");
                    return DS41_ERR_INVALID_ARG;
                }
                const bool vis_dp_exclusive = ds41::vision_dp::mode_suppresses_async(eng->vision_dp_mode);
                eng->vision_async_enabled = ds41::vision_job::effective(
                    vis_async_req, ds41::tp::tp_feature_policy(static_cast<int>(cfg->world_size)).picture_defaults,
                    eng->vision_enabled, eng->vision_tp_enabled, vis_dp_exclusive);
                eng->vision_async_quantum_ms = ds41::vision_job::env_quantum_ms();
                if (cfg->rank == 0 && !ds41::vision_job::recognised(std::getenv(ds41::vision_job::kEnv))) {
                    std::fprintf(stderr, "[ds41_engine] rank=0 WARNING: %s='%s' not recognised (expected 0 or 1), off\n",
                                 ds41::vision_job::kEnv, std::getenv(ds41::vision_job::kEnv));
                }
                if (cfg->rank == 0 && eng->vision_async_enabled) {
                    bool changed = false;
                    (void)ds41::vision_job::quantum_ms_from_str(std::getenv(ds41::vision_job::kQuantumEnv), &changed);
                    std::fprintf(stderr,
                        "[ds41_engine] rank=0 sliced vision ON: images are encoded between decode steps, up to %d ms per step%s\n",
                        eng->vision_async_quantum_ms, changed ? " (DS41_VISION_ASYNC_QUANTUM_MS was out of range 8..100)" : "");
                }
                const uint32_t vis_tp_size = eng->vision_tp_enabled ? cfg->world_size : 1u;
                const uint32_t vis_tp_rank = eng->vision_tp_enabled ? cfg->rank : 0u;

                if (eng->vision_rank1_owner && cfg->rank == 0u) {
                    if (const auto* vhooks = ::ds41::vision_offload::get_engine_hooks();
                        vhooks && vhooks->detach_owner) {
                        vhooks->detach_owner(eng.get());
                    }
                    std::fprintf(stderr,
                        "[ds41_engine] rank=0 L5-Rebal active: lazy native 1214 vision owned by rank 1 "
                        "(0.00 MiB vision RAM on rank 0; TP2 auto headroom 9728->8704 MiB)\n");
                }
                if (ds41::vision_rank1::rank_owns_encoder(eng->vision_rank1_owner, cfg->rank) ||
                    eng->vision_tp_enabled || eng->vision_dp_enabled) {
                    const char* synth_env = std::getenv("DS41_ALLOW_SYNTHETIC_VISION_PACK");
                    const bool allow_synth = (synth_env && std::strcmp(synth_env, "1") == 0);
                    std::string verr;
                    bool vis_ok = false;
                    if (!explicit_vpath.empty()) {
                        vis_ok = eng->vision_encoder.init(
                            explicit_vpath.c_str(), eng->tp4_runtime.stream(), &verr,
                            hdr.checkpoint_sha256, allow_synth, vis_tp_rank, vis_tp_size);
                        if (vis_ok) {
                            std::fprintf(stderr,
                                "[ds41_engine] rank=%u loaded external native 1214 vision pack '%s' (tp=%u/%u, %.2f MiB VRAM)\n",
                                cfg->rank, explicit_vpath.c_str(), vis_tp_rank, vis_tp_size,
                                static_cast<double>(eng->vision_encoder.weights().slab_bytes) / (1024.0 * 1024.0));
                        }
                    } else if (vis_sec_skipped &&
                               pack_vis_layout == ds41::vision_tp::VisionWeightLayout::Replicated &&
                               !eng->vision_tp_enabled) {
                        const auto* vhooks = ::ds41::vision_offload::get_engine_hooks();
                        auto* vmgr = (vhooks && vhooks->get_manager_for_owner)
                            ? vhooks->get_manager_for_owner(eng.get())
                            : nullptr;
                        if (!vmgr || vmgr->num_tensors() != ds41::vision::VisionConfig1214::kExpectedTensors ||
                            !tp_policy.lazy_vision) {
                            std::fprintf(stderr,
                                "[ds41_engine] rank=%u FATAL: SEC_VISION_VIT skipped for lazy offload but manager unavailable/invalid "
                                "(mgr=%p tensors=%zu world=%u)\n",
                                cfg->rank, static_cast<const void*>(vmgr),
                                vmgr ? vmgr->num_tensors() : 0u, cfg->world_size);
                            return DS41_ERR_INTERNAL;
                        }
                        eng->vision_offload_lazy = true;
                        eng->vision_idle_unload_sec = ::ds41::vision_offload::env_vision_idle_unload_sec();
                        eng->vision_resident_flag.store(false, std::memory_order_release);
                        if (eng->vision_idle_unload_sec > 0u) {
                            eng->vision_idle_stop = false;
                            ds41_engine_t* raw_eng = eng.get();
                            eng->vision_idle_thread = std::thread([raw_eng]() {
                                std::unique_lock<std::mutex> ilk(raw_eng->vision_idle_mu);
                                while (!raw_eng->vision_idle_stop) {
                                    raw_eng->vision_idle_cv.wait_for(
                                        ilk, std::chrono::seconds(1),
                                        [raw_eng]() { return raw_eng->vision_idle_stop; });
                                    if (raw_eng->vision_idle_stop) break;
                                    if (!raw_eng->vision_resident_flag.load(std::memory_order_relaxed)) continue;
                                    ilk.unlock();
                                    {
                                        std::unique_lock<std::mutex> elk(raw_eng->mu, std::try_to_lock);
                                        if (elk.owns_lock()) {
                                            (void)maybe_service_vision_offload_idle_locked(raw_eng);
                                        }
                                    }
                                    ilk.lock();
                                }
                            });
                        }
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u lazy native 1214 vision offload ARMED from '%s' "
                            "(0.00 MiB weights + 0.00 MiB workspace at boot; SHA-256 on-demand reload, idle_unload=%us)\n",
                            cfg->rank, cfg->pack_path, eng->vision_idle_unload_sec);
                    } else if (eng->vision_encoder.init_from_pack(eng->vmm_loader, &verr, vis_tp_rank, vis_tp_size)) {
                        vis_ok = true;
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u bound 266 native 1214 vision tensors ZERO-COPY from '%s' (tp=%u/%u, layout=%s, 0.00 MiB extra weights)\n",
                            cfg->rank, cfg->pack_path, vis_tp_rank, vis_tp_size,
                            eng->vision_encoder.weights().pack_sharded ? "sharded-tp4" : "replicated");
                    } else {
                        const std::string fallback = pack_dir + "/vision_1214.ds41";
                        struct stat st{};
                        if (::stat(fallback.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                            std::string ferr;
                            vis_ok = eng->vision_encoder.init(
                                fallback.c_str(), eng->tp4_runtime.stream(), &ferr,
                                hdr.checkpoint_sha256, allow_synth, vis_tp_rank, vis_tp_size);
                            if (vis_ok) {
                                std::fprintf(stderr,
                                    "[ds41_engine] rank=%u loaded fallback native 1214 vision pack '%s' (tp=%u/%u, %.2f MiB VRAM)\n",
                                    cfg->rank, fallback.c_str(), vis_tp_rank, vis_tp_size,
                                    static_cast<double>(eng->vision_encoder.weights().slab_bytes) / (1024.0 * 1024.0));
                            } else {
                                verr = verr + "; fallback '" + fallback + "' failed: " + ferr;
                            }
                        }
                    }
                    if (!eng->vision_offload_lazy) {
                        if (!vis_ok || !eng->vision_encoder.reserve_max_workspace(&verr)) {
                            std::fprintf(stderr,
                                "[ds41_engine] rank=%u FATAL: --vision requested but vision tower init/reserve failed: %s\n",
                                cfg->rank, verr.c_str());
                            return DS41_ERR_INTERNAL;
                        }
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u reserved vision encoder workspace+stage (tp=%u/%u, %.2f MiB VRAM) before Engram sizing\n",
                            cfg->rank, vis_tp_rank, vis_tp_size,
                            static_cast<double>(eng->vision_encoder.reserved_workspace_bytes()) / (1024.0 * 1024.0));
                    }
                }
            }

            // Now that KV pool, CUDA scratch, cert-int8/SVD heads, HFD, and (if --vision)
            // vision weights + reserved encoder scratch are allocated, auto-size Engram hot RAM cache
            // against exact live post-runtime `MemAvailable` with a default target of 9,216 MiB free
            // (3,072 MiB with one or two ranks, NvmeOffloadSpec::engram_floor_mib).
            const auto& kv_pool = eng->tp4_runtime.kv_pool();
            eng->kv_vmm_enabled = kv_pool.vmm_enabled();
            const size_t kv_mib = (kv_pool.allocated_bytes() + 1048575u) / 1048576u;
            size_t kv_pending_reserve_mib = 0u;
            size_t engram_floor_mib = ds41::engram_pw::resolve_engram_safety_floor_mib_from_env(
                ds41::engram_pw::default_post_runtime_floor_mib(static_cast<int>(cfg->world_size)));
            size_t engram_hard_cap_mib = std::numeric_limits<size_t>::max();
            if (eng->kv_vmm_enabled) {
                eng->cluster.preallocate_kv_vmm_buffers();
                eng->kv_vmm_scratch_slabs.reserve(static_cast<size_t>(kv_pool.vmm_state().num_slabs()));
                const size_t va_bytes = kv_pool.reserved_va_bytes();
                const size_t phys_bytes = kv_pool.allocated_bytes();
                const size_t unmapped_mib = (va_bytes > phys_bytes)
                    ? ((va_bytes - phys_bytes + 1048575u) / 1048576u) : 0u;
                const auto& vcfg = kv_pool.vmm_config();
                const auto& vst = kv_pool.vmm_state();
                kv_pending_reserve_mib = std::min<size_t>(unmapped_mib, vcfg.engram_reserve_mib);
                size_t boot_avail_mib = 0u;
                const bool has_boot_avail = read_proc_memavailable_mib(boot_avail_mib);
                engram_floor_mib = std::max<size_t>(engram_floor_mib, static_cast<size_t>(eff_min_free_mib));
                engram_hard_cap_mib = ds41::kv_vmm::compute_vmm_engram_hard_cap_mib(
                    boot_avail_mib, has_boot_avail, eff_min_free_mib, kv_pending_reserve_mib);
                std::fprintf(stderr,
                    "[ds41_kv_vmm] rank=%u ENABLED va_mib=%.1f init_mapped_mib=%.1f slabs=%d/%d slab_pages=%d headroom=%d min_slabs=%d floor_mib=%llu engram_cap_mib=%zu MemAvailable=%zu MiB\n",
                    cfg->rank,
                    static_cast<double>(vst.reserved_va_bytes()) / 1048576.0,
                    static_cast<double>(vst.physical_mapped_bytes()) / 1048576.0,
                    vst.mapped_slabs(), vst.num_slabs(), vcfg.slab_pages,
                    vcfg.headroom_slabs, vcfg.min_slabs,
                    static_cast<unsigned long long>(eff_min_free_mib), engram_hard_cap_mib, boot_avail_mib);
            } else {
                // Static KV maps nothing later, but the pre-touch still takes its Engram buffers behind the cache.
                kv_pending_reserve_mib = (eng->engram_store.startup_bytes(
                    std::max({eng->max_prefill_chunk, eng->prefill_chunks.long_rows, fcfg.max_batch_tokens})) + 1048575u) / 1048576u;
            }
            if (eng->engram_store.any_active()) {
                (void)eng->engram_store.init_hot_cache(
                    /*kv_budget_mib=*/kv_pending_reserve_mib,
                    engram_floor_mib,
                    kv_mib,
                    static_cast<size_t>(eff_min_free_mib),
                    engram_hard_cap_mib,
                    /*vmm_enforce_floor=*/true,
                    /*vmm_hard_floor_mib=*/eff_min_free_mib);
            }

            if (eng->num_bound_layers == ds41::kNumLayers) {
                eng->engine_name = tp_topo.engine_name;
            } else {
                eng->engine_name = "ds41-fast-sm121a-v0.6-bringup";
            }

            // Optional L2-Resident EAGLE-3 Drafter (`DS41_EAGLE3_PATH`, runs 100% locally on Rank 0 with 0.00 ms RoCE!)
            if (cfg->rank == 0) {
                if (const char* e3_env = std::getenv("DS41_EAGLE3_PATH"); e3_env && e3_env[0] != '\0') {
                    std::string e3_err;
                    if (eng->tp4_runtime.load_eagle3(std::string(e3_env), &e3_err)) {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=0 loaded L2-resident EAGLE-3 drafter '%s' (%.2f MB, passes=%d, V=%d, R=%d)\n",
                            e3_env,
                            eng->tp4_runtime.eagle3_weights().payload_bytes / 1e6,
                            eng->tp4_runtime.eagle3_weights().num_passes,
                            eng->tp4_runtime.eagle3_weights().vocab_size,
                            eng->tp4_runtime.eagle3_weights().vocab_rank);
                    } else {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=0 WARNING: failed to load DS41_EAGLE3_PATH='%s': %s (falling back)\n",
                            e3_env, e3_err.c_str());
                    }
                }
            }

            // Optional Speculative Decoding (`DS41_SPEC_K=0|3|5|6|8`, default 0 => target-only)
            int req_spec_k = 0;
            if (const char* sk_env = std::getenv("DS41_SPEC_K")) {
                int parsed = std::atoi(sk_env);
                if (parsed > 0) {
                    req_spec_k = std::min(parsed, ds41::runtime::kMaxSpecK);
                }
            } else if (cfg->rank == 0 && eng->tp4_runtime.has_eagle3()) {
                // Default to K=6 when DS41_EAGLE3_PATH is explicitly supplied without DS41_SPEC_K
                req_spec_k = 6;
            }
            if (const char* gc_env = std::getenv("DS41_SPEC_GCOUPLE")) {
                double parsed = std::atof(gc_env);
                if (std::isfinite(parsed)) {
                    eng->spec_gcouple = std::max(0.0, std::min(1.0, parsed));
                }
            }
            eng->spec_verify_policy = ds41::bverify::parse_spec_verify_policy_env();
            eng->spec_verify_mode = (eng->spec_verify_policy == ds41::bverify::SpecVerifyPolicy::C1Block)
                ? ds41::bverify::SpecVerifyMode::Gumbel
                : ds41::bverify::resolve_step_verify_mode(eng->spec_verify_policy, 1);
            eng->gumbel_top8_cfg  = ds41::gumbel_top8::parse_top8_switch_config_env();
            eng->tp4_runtime.set_gumbel_top8_config(eng->gumbel_top8_cfg, eng->spec_verify_mode);
            if (const char* pc_env = std::getenv("DS41_PROPOSAL_CALIBRATE"); pc_env && *pc_env) {
                eng->proposal_calibrate_enabled = (std::atoi(pc_env) != 0);
            } else {
                // OFF by default unless explicitly opted in via DS41_PROPOSAL_CALIBRATE=1!
                eng->proposal_calibrate_enabled = false;
            }
            if (req_spec_k > 0) {
                if (eng->tp4_runtime.has_eagle3() || eng->tp4_runtime.has_dspark() || eng->copy_draft_enabled) {
                    eng->spec_k = req_spec_k;
                } else {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=%u DS41_SPEC_K=%d requested but no drafter enabled; falling back to target-only\n",
                        cfg->rank, req_spec_k);
                    eng->spec_k = 0;
                }
            }
            if (const char* dd_env = std::getenv("DS41_DRAFT_DYN")) {
                eng->draft_dyn_enabled = (std::atoi(dd_env) != 0);
            }
            int parsed_draft_max = eng->tp4_runtime.has_causal_refiner() ? 8 : 7;
            if (const char* dm_env = std::getenv("DS41_DRAFT_MAX")) {
                parsed_draft_max = std::atoi(dm_env);
            }
            const int min_draft_max = std::max(1, eng->spec_k);
            eng->draft_max_k = std::max(
                min_draft_max, std::min(parsed_draft_max, ds41::runtime::kMaxSpecK));

            // Initialize NVMe-aware Dynamic-K governor + Knapsack K, Pre-L0 dead_rows_tau,
            // and NVMe-aware TreeCostV2 pricing when NVMe offload is active (`W <= 2`).
            if (tp_policy.nvme_offload && eng->tp4_runtime.is_nvme_offload()) {
                eng->engram_store.attach_tp2_nvme_arbiter(eng->tp4_runtime.tp2_nvme_arbiter());
                // The defaults of this rank count, with explicit env overrides.
                auto dk_cfg = ds41::tp2::DynamicKConfig::for_world(static_cast<int>(cfg->world_size));
                dk_cfg.base_max_k = static_cast<uint32_t>(
                    std::max(0, std::min(eng->spec_k, ds41::runtime::kMaxSpecK)));
                if (const char* bw_e = std::getenv("DS41_TP2_DK_NVME_BW"); bw_e && *bw_e) {
                    const double v = std::strtod(bw_e, nullptr);
                    if (std::isfinite(v) && v >= 0.5 && v <= 50.0) dk_cfg.nvme_bw_gbs = v;
                }
                if (const char* mk_e = std::getenv("DS41_TP2_DK_MIN_K"); mk_e && *mk_e) {
                    const long v = std::strtol(mk_e, nullptr, 10);
                    dk_cfg.min_k_low_c = static_cast<uint32_t>(std::clamp<long>(v, 0, ds41::runtime::kMaxSpecK));
                }
                const uint32_t rt_avg_cap = eng->tp4_runtime.tp2_resolved_avg_cap();
                const uint32_t rt_min_cap = eng->tp4_runtime.tp2_min_layer_cap();
                if (rt_avg_cap > 0u) {
                    dk_cfg.avg_resident_cap = rt_avg_cap;
                }
                if (rt_min_cap >= ds41::tp2::kTopK) {
                    dk_cfg.min_layer_cap = rt_min_cap;
                }
                dk_cfg.split_row_limit = eng->tp4_runtime.tp2_split_decode_row_limit();
                dk_cfg.c1_planner_depth = ds41::tp2::c1_planner_depth_from_env(static_cast<int>(cfg->world_size));
                eng->tp2_dynamic_k.reset(dk_cfg);
                if (rt_avg_cap > 0u && rt_min_cap >= ds41::tp2::kTopK) {
                    eng->tp2_dynamic_k.update_resident_caps(rt_avg_cap, rt_min_cap);
                }
                eng->tp2_dynamic_k.set_knapsack_enabled(
                    ds41::tp2::knapsack_k_enabled_from_env(static_cast<int>(cfg->world_size), true));
                {
                    auto dr_cfg = ds41::tp2::DeadRowsTauConfig::from_env(
                        static_cast<int>(cfg->world_size), true);
                    const char* dr_env = std::getenv("DS41_TP2_DEAD_ROWS_TAU");
                    if (!dr_env || !*dr_env) {
                        // Adaptive NVMe-aware dead-row survival threshold: gentler at warm
                        // p_cold=0.01 (0.215) and tighter under cold misses (p_cold=0.10 -> 0.35).
                        dr_cfg.tau              = 0.20;
                        dr_cfg.nvme_slope_boost = 1.50;
                        dr_cfg.enabled          = true;
                    }
                    eng->tp2_dynamic_k.set_dead_rows_cfg(dr_cfg);
                }
                // Re-price the draft planners for one or two ranks with NVMe offload, BEFORE StartupAgreement,
                // so that the ranks agree on the prices.
                const auto offload_scale = ds41::tp3_cost::offload_scale_from_env(static_cast<int>(cfg->world_size));
                if (offload_scale.on()) {
                    eng->tp3_cost = offload_scale;
                    eng->c1_tree_cost_v2 = ds41::c1::TreeCostV2Config::from_env(
                        eng->tp3_cost, static_cast<int>(cfg->world_size));
                    eng->c1_tree_plant_id.seed(eng->c1_tree_cost_v2);
                    eng->static_spec_cost = ds41::StaticSpecCostTable::from_env(eng->tp3_cost);
                    eng->tree_policy = ds41::p36c::TreePolicy::from_env(eng->tp3_cost); // the prices at T=1
                    eng->c1_bayes_tree_ctrl.configure_priors(
                        static_cast<float>(eng->static_spec_cost.base_step_ms),
                        static_cast<float>(eng->static_spec_cost.per_row_ms),
                        static_cast<float>(eng->static_spec_cost.fork_row_ms));
                    eng->profiled_budget_cfg = ds41::profiled_budget::Config::from_env(
                        ds41::m192_fast::mask(), eng->tp3_cost, static_cast<int>(cfg->world_size));
                    eng->profiled_budget_cfg.widen_for_active_reqs(eng->max_active_reqs, eng->decode_max_m);
                }
                bool dk_on = true;
                if (const char* dk_e = std::getenv("DS41_TP2_DYNAMIC_K"); dk_e && *dk_e) {
                    dk_on = (std::atoi(dk_e) != 0);
                }
                eng->tp2_dynamic_k_active = dk_on;
                if (const int turns = ds41::decode_turns::chats(static_cast<int>(cfg->world_size), std::getenv("DS41_DECODE_TURNS"));
                    turns > 0 && !dk_on) {
                    std::fprintf(stderr, "[ds41_engine] rank=0 DS41_DECODE_TURNS is off: it needs DS41_TP2_DYNAMIC_K=1\n");
                } else if (turns > 0) {
                    const int turn_ms = ds41::decode_turns::turn_ms(std::getenv("DS41_DECODE_TURN_MS"));
                    for (auto& t : eng->decode_turns) t = ds41::decode_turns::Turns(turns, turn_ms);
                    std::fprintf(stderr, "[ds41_engine] rank=0 DS41_DECODE_TURNS=%d DS41_DECODE_TURN_MS=%d (with more than %u answers)\n",
                                 turns, turn_ms, eng->tp4_runtime.tp2_split_decode_row_limit());
                }
            } else {
                eng->tp2_dynamic_k.set_dead_rows_cfg(
                    ds41::tp2::DeadRowsTauConfig::from_env(static_cast<int>(cfg->world_size), false));
            }

            // Calibrate MeasuredStepCurve BEFORE StartupAgreement, NVMe startup vote, and the
            // final VMM boot barrier so a rank-local vector allocation failure can NEVER diverge
            // after collective startup agreement succeeds!
            float default_draft_ms = eng->tp4_runtime.has_eagle3()
                ? ds41::MeasuredStepCurve::kEagle3DraftMs
                : (eng->tp4_runtime.has_dspark()
                       ? ds41::draft_ms_for_batch(1, std::max(1, eng->spec_k))
                       : 0.0f);
            if (const char* dm_env = std::getenv("DS41_DRAFT_MS")) {
                float parsed = std::strtof(dm_env, nullptr);
                if (std::isfinite(parsed) && parsed >= 0.0f) default_draft_ms = parsed;
            }
            eng->step_curve = ds41::MeasuredStepCurve::from_spec_string(
                std::getenv("DS41_STEP_MS_TABLE"), default_draft_ms);

            // Opt-in Rank-0 global 4-rank `DS41TRC2` live trace collector (`DS41_TRACE_DUMP_PATH`, strictly OFF by default!)
            // Opened BEFORE StartupAgreement so optional trace I/O never runs between collective startup phases.
            if (cfg->rank == 0u) eng->spec_trace.open_from_env();
            eng->redraw_test = cfg->rank == 0u && ds41::grammar::env_redraw_test();
            eng->pass_lists  = cfg->rank == 0u && ds41::token_list::env_enabled(static_cast<int>(cfg->world_size));
            if (ds41::grammar::env_redraw_test() && !eng->tp4_runtime.row_logits_ready()) {
                std::fprintf(stderr, "[ds41_engine] rank=%u DS41_REDRAW_TEST=1 does not go with DS41_RING_DIRECT=0, DS41_RING_PREFILL_AG=0 or "
                                     "DS41_SP_PREFILL=0, nor with both DS41_BATCH_INVARIANT_EXACT=0 and DS41_TC_DECODE_GEMV=0\n", cfg->rank);
                return DS41_ERR_INVALID_ARG;
            }
            eng->decode_scratch.filter_redraw.short_list = ds41::grammar::env_filter_short_list(static_cast<int>(cfg->world_size));
            if (cfg->rank == 0u && !eng->tp4_runtime.row_logits_ready()) {
                std::fprintf(stderr, "[ds41_engine] requests with top_p, top_k or min_p and a temperature above 0 are refused: DS41_RING_DIRECT, "
                                     "DS41_RING_PREFILL_AG or DS41_SP_PREFILL is 0 on a Spark, or both DS41_BATCH_INVARIANT_EXACT and DS41_TC_DECODE_GEMV\n");
            }
            if (cfg->rank == 0u) {
                try {
                    const std::string tpath = ds41::res16::env_trace_dump_path();
                    if (!tpath.empty()) {
                        eng->trace_dump_file.open(tpath, std::ios::binary | std::ios::trunc);
                        if (eng->trace_dump_file.is_open()) {
                            ds41::res16::TraceFileHeaderV2 thdr{};
                            std::memcpy(thdr.magic, ds41::res16::kTraceMagicV2, 8);
                            thdr.version     = ds41::res16::kTraceVersionV2;
                            thdr.hidden_size = static_cast<uint32_t>(ds41::kHiddenSize);
                            thdr.topk        = static_cast<uint32_t>(ds41::res16::kTraceTopK);
                            thdr.vocab_size  = static_cast<uint32_t>(ds41::kVocabSize);
                            thdr.world_size  = static_cast<uint32_t>(std::max<uint32_t>(1u, cfg->world_size));
                            thdr.flags       = ds41::res16::kTraceFlagHiddenFp16;
                            eng->trace_dump_file.write(reinterpret_cast<const char*>(&thdr), sizeof(thdr));
                            eng->trace_dump_enabled = true;
                            std::fprintf(stderr,
                                "[ds41_engine] Pass 23A global DS41TRC2 live trace collector ENABLED on rank 0 -> %s (W=%u, H=%u, FP16=%u, GSAMPLE_TOP8 preserved!)\n",
                                tpath.c_str(), thdr.world_size, thdr.hidden_size,
                                (thdr.flags & ds41::res16::kTraceFlagHiddenFp16) ? 1u : 0u);
                        }
                    }
                } catch (...) {
                    eng->trace_dump_enabled = false;
                    std::fprintf(stderr,
                        "[ds41_engine] rank=0 WARNING: failed to initialize DS41_TRACE_DUMP_PATH (continuing without trace dump)\n");
                }
            }

            const bool prewarm_cqsp64 = tp_policy.sp_prefill &&
                ds41::sharded::env_shard_flag("DS41_PREWARM_CQSP64", true);
            // Fail-closed cross-rank StartupAgreement verification (audit P1):
            // ensures DS41_SHARD_ENGRAM_WKV, DS41_SHARD_QKV, DS41_SHARD_MAIN_PROJ,
            // DS41_SHARD_QKV_MAX_M, DS41_SPEC_GCOUPLE, pack, and Engram config match
            // bit-for-bit across all TP4 ranks before admitting any request!
            {
                const bool ring_dec_ag_def = comm_hooks.ring_decode_ag_enabled;
                const bool shard_engram_wkv =
                    ds41::sharded::env_shard_flag("DS41_SHARD_ENGRAM_WKV", ring_dec_ag_def);
                const bool shard_qkv =
                    ds41::sharded::env_shard_flag("DS41_SHARD_QKV", ring_dec_ag_def);
                const bool shard_main_proj =
                    ds41::sharded::env_shard_flag("DS41_SHARD_MAIN_PROJ", ring_dec_ag_def);
                const int shard_qkv_max_m = ds41::sharded::env_shard_qkv_max_m();

                if (eng->prefix_micro_cont_enabled &&
                    !(eng->prefix_park_enabled && eng->tp4_runtime.micro_cont_runtime_ready())) {
                    eng->prefix_micro_cont_enabled = false;
                    if (ds41::prefix_resume::micro_cont_requested_in_env()) {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u WARNING: DS41_PREFIX_MICRO_CONT=1 is ignored: it needs DS41_PREFIX_PARK=1, "
                            "DS41_BATCH_INVARIANT_EXACT=1 and the default CED/SP prefill\n", cfg->rank);
                    }
                }
                if (cfg->rank == 0 && eng->prefix_micro_cont_enabled) {
                    std::fprintf(stderr, "[ds41_engine] rank=0 DS41_PREFIX_MICRO_CONT=1\n");
                }
                // DS41_PREFIX_SPLIT rests on what is checked here: short continuations, shared and cancelled slots.
                eng->prefix_split_enabled = ds41::prefix_split::enabled_from_env(static_cast<int>(cfg->world_size)) &&
                    eng->prefix_micro_cont_enabled && eng->prefix_share_enabled && eng->prefix_cancel_park_enabled &&
                    eng->batch_invariant_exact;
                if (cfg->rank == 0 && eng->prefix_split_enabled) {
                    std::fprintf(stderr, "[ds41_engine] rank=0 DS41_PREFIX_SPLIT=1 (shared beginnings from %d tokens)\n",
                                 ds41::prefix_split::kCheckpointMinTokens);
                }
                eng->l20_ckpt_enabled = eng->prefix_micro_cont_enabled && eng->tp4_runtime.l20_ckpt_active();
                if (cfg->rank == 0 && eng->l20_ckpt_enabled) {
                    const auto& st = eng->tp4_runtime.l20_ckpt_store();
                    if (st.step() == ds41::l20_ckpt::kGeometricStep) {
                        std::fprintf(stderr, "[ds41_engine] rank=0 DS41_L20_CKPT=1 (geometric, %llu MiB per rank)\n",
                                     static_cast<unsigned long long>(st.capacity() >> 20));
                    } else {
                        std::fprintf(stderr, "[ds41_engine] rank=0 DS41_L20_CKPT=1 (step %d, %llu MiB per rank)\n", st.step(),
                                     static_cast<unsigned long long>(st.capacity() >> 20));
                    }
                }
                // TP4 kept_end enablement is finalized after cluster agreement below (agree_kept_end_cluster).
                eng->kept_end_enabled = false;
                // Packed multi-slot passes skip new Layer-20 capture while preserving inherited checkpoints.
                const bool followup_requested = ds41::followup_pass::enabled_from_env(static_cast<int>(cfg->world_size));
                const char* followup_env_raw = std::getenv("DS41_FOLLOWUP_SHARED");
                const bool followup_explicit_on = (followup_env_raw != nullptr && std::strcmp(followup_env_raw, "1") == 0);
                eng->followup_shared = followup_requested && eng->prefix_micro_cont_enabled &&
                    eng->batch_prefill_enabled && eng->batch_invariant_exact;
                eng->followup_max_rows = ds41::followup_pass::max_rows_from_env();
                eng->tp4_runtime.set_followup_shared(eng->followup_shared);
                if (cfg->rank == 0 && eng->followup_shared) {
                    std::fprintf(stderr, "[ds41_engine] rank=0 DS41_FOLLOWUP_SHARED=1 (up to %d chats and %d rows per pass)\n",
                                 ds41::followup_pass::kMaxChats, eng->followup_max_rows);
                } else if (!eng->followup_shared && followup_explicit_on) {
                    std::fprintf(stderr, "[ds41_engine] rank=%u WARNING: DS41_FOLLOWUP_SHARED=1 is ignored: it needs DS41_PREFIX_MICRO_CONT=1 "
                                 "and what that needs, and batches of short prompts\n", cfg->rank);
                }
                // Most follow-ups of a chat are short continuations: without them the capture would cost and not pay.
                // A warning only if somebody asked for it, else one plain line.
                if (!eng->prefix_micro_cont_enabled && ds41::pre_think_ckpt::enabled_from_env(static_cast<int>(cfg->world_size))) {
                    if (const char* set = std::getenv("DS41_PRE_THINK_CKPT"); set && set[0]) {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u WARNING: DS41_PRE_THINK_CKPT=1 is ignored: it needs DS41_PREFIX_MICRO_CONT=1 "
                            "and what that needs\n", cfg->rank);
                    } else if (cfg->rank == 0) {
                        std::fprintf(stderr, "[ds41_engine] rank=0 DS41_PRE_THINK_CKPT: off, because DS41_PREFIX_MICRO_CONT is off\n");
                    }
                    eng->tp4_runtime.set_pre_think_ckpt_enabled(false);
                }
                eng->pre_think_ckpt_enabled = eng->tp4_runtime.pre_think_ckpt_enabled();
                if (cfg->rank == 0 && eng->pre_think_ckpt_enabled) {
                    std::fprintf(stderr, "[ds41_engine] rank=0 DS41_PRE_THINK_CKPT=1 (continuation checkpoint at P-1, +12 KiB/even prompt)\n");
                }

                uint64_t pack_agree_h = 14695981039346656037ULL;
                pack_agree_h = fnv1a_update(pack_agree_h, hdr.checkpoint_sha256, sizeof(hdr.checkpoint_sha256));
                pack_agree_h = fnv1a_update(pack_agree_h, &num_tensors, sizeof(num_tensors));
                const uint64_t pack_weights = eng->vmm_loader.replicated_weights_digest();
                pack_agree_h = fnv1a_update(pack_agree_h, &pack_weights, sizeof(pack_weights));

                ds41::StartupAgreement local_agree{};
                local_agree.abi_version    = cfg->abi_version;
                local_agree.world_size     = cfg->world_size;
                local_agree.max_slots      = cfg->max_slots;
                local_agree.kv_pool_tokens = static_cast<uint32_t>(fcfg.kv_pool_tokens);
                eng->active_graph_max_m = ds41::wide_decode::resolve_active_graph_max_m(
                    eng->active128_graph_requested, eng->decode_max_m,
                    static_cast<int>(eng->max_active_reqs), static_cast<int>(cfg->world_size),
                    eng->batch_invariant_exact > 0, eng->tp4_weights.nvme_offload_active());
                if (eng->active_graph_max_m > fcfg.max_batch_tokens) {
                    eng->active_graph_max_m = std::max(ds41::kMaxVerifyRows, fcfg.max_batch_tokens);
                }
                local_agree.max_graph_m    = static_cast<uint16_t>(
                    (eng->active_graph_max_m > ds41::kMaxVerifyRows)
                        ? eng->active_graph_max_m
                        : std::min(eng->decode_max_m, ds41::kMaxVerifyRows));
                local_agree.max_model_len = static_cast<uint32_t>(fcfg.max_model_len);
                local_agree.engram_meta_digest = eng->engram_store.hash_digest();
                local_agree.flags          = ds41::STARTUP_FLAG_NONE;
                const auto& embed = eng->tp4_weights.embed_weight();
                if (eng->tp4_weights.embed_bound() && ds41::embed_replicated(embed.rows, embed.cols)) {
                    local_agree.flags |= ds41::STARTUP_FLAG_EMBED_REPLICATED;
                }
                if (kv_pool.packed_only())         local_agree.flags |= ds41::STARTUP_FLAG_KV_PACKED_ONLY;
                if (eng->prefix_park_enabled)      local_agree.flags |= ds41::STARTUP_FLAG_REUSE_EXACT;
                if (eng->adaptive_k_enabled)       local_agree.flags |= ds41::STARTUP_FLAG_CONF_ALLOC;
                if (cfg->enable_prefill_repl != 0) local_agree.flags |= ds41::STARTUP_FLAG_PREFILL_REPL;
                if (shard_engram_wkv)              local_agree.flags |= ds41::STARTUP_FLAG_SHARD_ENGRAM_WKV;
                if (shard_qkv)                     local_agree.flags |= ds41::STARTUP_FLAG_SHARD_QKV;
                if (shard_main_proj)               local_agree.flags |= ds41::STARTUP_FLAG_SHARD_MAIN_PROJ;
                if (eng->spec_gcouple > 0.0)       local_agree.flags |= ds41::STARTUP_FLAG_SPEC_GCOUPLE;
                local_agree.pack_digest_u64   = pack_agree_h;
                if (eng->glp_file.enabled) {
                    local_agree.flags          |= ds41::STARTUP_FLAG_GLP_ENABLED;
                    local_agree.glp_digest_u64  = eng->glp_file.cache_namespace_id;
                } else {
                    local_agree.glp_digest_u64  = 0ULL;
                }
                auto env_def_on = [](const char* name) noexcept -> bool {
                    const char* v = std::getenv(name);
                    if (!v || !*v) return true;
                    return std::atoi(v) != 0;
                };
                const bool ced_prefill    = env_def_on("DS41_CED_PREFILL");
                const bool ced_exact_trim = env_def_on("DS41_CED_EXACT_TRIM");
                const bool dspark_win_kv  = env_def_on("DS41_DSPARK_WIN_KV");
                const bool can_comm_gpu_merge =
                    ds41::runtime::gpu_merge_comm_ready(
                        static_cast<int>(cfg->world_size), static_cast<bool>(comm_hooks.allgather_decode_bytes),
                        comm_hooks.allgather_decode_bytes_graph_capturable);
                const bool bv_gpu_merge_eff = env_def_on("DS41_BV_GPU_MERGE") && can_comm_gpu_merge;
                int32_t w2_l2_budget_mib = 0; // live A/B default: 0 (4 bands; set =16 for 16 MiB bands)
                if (const char* w2b = std::getenv("DS41_W2_L2_BUDGET_MIB"); w2b && *w2b) {
                    int mb = std::atoi(w2b);
                    if (mb < 0) mb = 0;
                    w2_l2_budget_mib = static_cast<int32_t>(mb);
                }
                const bool engram_prio_l1 = ExternalEngramStore::parse_prio_l1_enabled();
                const bool engram_sparse_a2a = ExternalEngramStore::parse_sparse_a2a_enabled();
                const int32_t batch_invariant_exact =
                    static_cast<int32_t>(eng->tp4_runtime.effective_batch_invariant_exact());
                eng->batch_invariant_exact = (batch_invariant_exact != 0);
                const bool sp_wo_a2a = env_def_on("DS41_SP_WO_A2A");
                const int32_t sp_min_m = static_cast<int32_t>(ExternalEngramStore::parse_sp_min_m(static_cast<int>(cfg->world_size)));
                const ds41::comm::DecodeRsagMinBytes decode_rsag_min = eng->cluster.decode_rsag_min_bytes();
                const bool pdl_fused_epilogue = env_def_on("DS41_PDL_FUSED_EPILOGUE");
                const bool dspark_body_opt    = eng->tp4_runtime.dspark_body_opt_enabled();
                const bool prefill_superbatch = eng->tp4_runtime.prefill_superbatch_enabled();

                if (bv_gpu_merge_eff)              local_agree.flags |= ds41::STARTUP_FLAG_BV_GPU_MERGE;
                if (engram_prio_l1)                local_agree.flags |= ds41::STARTUP_FLAG_ENGRAM_PRIO_L1;
                if (eng->draft_dyn_enabled)        local_agree.flags |= ds41::STARTUP_FLAG_DRAFT_DYN;
                if (batch_invariant_exact != 0)    local_agree.flags |= ds41::STARTUP_FLAG_BATCH_INVARIANT;
                if (sp_wo_a2a)                     local_agree.flags |= ds41::STARTUP_FLAG_SP_WO_A2A;
                if (pdl_fused_epilogue)            local_agree.flags |= ds41::STARTUP_FLAG_PDL_EPILOGUE;
                if (dspark_body_opt)               local_agree.flags |= ds41::STARTUP_FLAG_DSPARK_BODY_OPT;
                if (prefill_superbatch)            local_agree.flags |= ds41::STARTUP_FLAG_PREFILL_SUPERBATCH;
                const bool gsample_top8_eff =
                    (eng->spec_verify_mode == ds41::bverify::SpecVerifyMode::Gumbel) &&
                    eng->gumbel_top8_cfg.enabled;
                const bool bayes_top16_eff =
                    gsample_top8_eff && eng->gumbel_top8_cfg.bayes_top16;
                const bool c1_bayes_tree_eff = eng->c1_bayes_dynamic_tree_enabled;
                const uint64_t gsample_top8_cfg_digest =
                    ds41::gumbel_top8::top8_switch_config_digest_u64(eng->gumbel_top8_cfg);
                const bool dspark_int4_head_eff = [&]() noexcept -> bool {
                    const char* v = std::getenv("DS41_DSPARK_INT4_HEAD");
                    return (v && *v && std::atoi(v) != 0);
                }();
                const bool dspark_svd_head_eff =
                    ds41::runtime::dspark_svd::env_dspark_svd_head_enabled() &&
                    eng->tp4_weights.has_dspark_svd_head();
                const int dspark_svd_rk_eff = dspark_svd_head_eff
                    ? ds41::runtime::dspark_svd::env_dspark_svd_rescore_k()
                    : 0;
                const uint64_t dspark_fast_head_digest =
                    ds41::runtime::dspark_svd::dspark_fast_head_config_digest_u64(
                        dspark_int4_head_eff,
                        dspark_svd_head_eff,
                        dspark_svd_rk_eff,
                        dspark_svd_head_eff ? eng->tp4_weights.dspark_svd_head().digest_u64 : 0ULL);
                if (eng->spec_fork_enabled)        local_agree.flags |= ds41::STARTUP_FLAG_SPEC_FORK;
                if (eng->proposal_calibrate_enabled) local_agree.flags |= ds41::STARTUP_FLAG_PROPOSAL_CAL;
                if (eng->spec_mem_enabled)         local_agree.flags |= ds41::STARTUP_FLAG_SPEC_MEM;
                if (gsample_top8_eff)              local_agree.flags |= ds41::STARTUP_FLAG_GSAMPLE_TOP8;
                if (dspark_int4_head_eff)          local_agree.flags |= ds41::STARTUP_FLAG_DSPARK_INT4_HEAD;
                if (dspark_svd_head_eff)           local_agree.flags |= ds41::STARTUP_FLAG_DSPARK_SVD_HEAD;
                const bool decode_direct_mr_eff =
                    ds41::wormhole::wormhole_roce_default_on_from_str(std::getenv("DS41_DECODE_DIRECT_MR"));
                const bool lpt_wormhole_eff =
                    ds41::wormhole::wormhole_roce_default_on_from_str(std::getenv("DS41_LPT_WORMHOLE"));
                const bool lpt_wormhole_asym_eff = ds41::wormhole::lpt_wormhole_asym_env();
                if (bayes_top16_eff)               local_agree.flags |= ds41::STARTUP_FLAG_BAYES_TOP16;
                if (c1_bayes_tree_eff)             local_agree.flags |= ds41::STARTUP_FLAG_C1_BAYES_TREE;
                if (decode_direct_mr_eff)          local_agree.flags |= ds41::STARTUP_FLAG_DECODE_DIRECT_MR;
                if (lpt_wormhole_eff)              local_agree.flags |= ds41::STARTUP_FLAG_LPT_WORMHOLE;
                if (lpt_wormhole_asym_eff)         local_agree.flags |= ds41::STARTUP_FLAG_LPT_WORMHOLE_ASYM;

                // Mix each startup protocol & feature tag independently (never XOR) so distinct
                // feature combinations cannot cancel each other in binary_digest_u64.
                const uint64_t proto_rev = ds41::kStartupProtocolRev;
                const uint64_t proto_fields[] = {
                    static_cast<uint64_t>(sizeof(WireForkCmd)),
                    0ULL, // reserved
                    prewarm_cqsp64 ? 1ULL : 0ULL,
                    engram_sparse_a2a ? 1ULL : 0ULL,
                    eng->tp4_runtime.pb_cert_ready() ? 1ULL : 0ULL,
                    eng->tp4_runtime.hfd_enabled() ? 1ULL : 0ULL,
                    static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(eng->spec_verify_policy))),
                    ds41::early_work::startup_tag(ds41::early_work::mask()),
                    ds41::prefix_resume::startup_proto_tag(
                        eng->prefix_resume_level, eng->prefix_park_enabled && eng->prefix_share_enabled,
                        eng->prefix_park_enabled, eng->prefix_inflight_share_enabled,
                        eng->prefix_micro_cont_enabled),
                    // Allocation-free env check so OOM never bypasses startup agreement or nvme_kv_open().
                    (((std::getenv("DS41_NVME_KV") != nullptr) && (std::strcmp(std::getenv("DS41_NVME_KV"), "1") == 0))
                        ? 1ULL : 0ULL),
                    ds41::c1::pdl_redasync_startup_tag(
                        eng->tp4_runtime.c1_moe_pdl_redasync_enabled(),
                        eng->tp4_runtime.c1_moe_pdl_redasync_control_flags()),
                    ds41::dspark_moe_m3_pdl_startup_tag(
                        eng->tp4_runtime.dspark_moe_m3_pdl_requested(),
                        eng->tp4_runtime.dspark_moe_m3_pdl_control_flags(),
                        eng->tp4_runtime.dspark_moe_m3_pdl_eligible_layer_mask(),
                        eng->tp4_runtime.dspark_moe_m3_pdl_layer_geometry_digest()),
                    // CMD_GRAMMAR_MASK = 24 + BlockVerifySlotReq layout check (independent FNV field).
                    static_cast<uint64_t>(sizeof(ds41::runtime::Ds41Tp4Runtime::BlockVerifySlotReq)),
                    // Every rank takes part when rows are drawn again or their logits go to rank 0. 4: it also knows the token lists.
                    (eng->tp4_runtime.masked_draws_ready() ? 1ULL : 0ULL) | (eng->tp4_runtime.row_logits_ready() ? 2ULL : 0ULL) | 4ULL,
                    // Compact live-row packed-SP AllGather wire sequence tag (prevents mixed old/new rank pairing).
                    ds41::packed_sp::kStartupCompactSpTag,
                };
                if (eng->tp4_runtime.dspark_moe_m3_pdl_requested() && cfg->rank == 0u) {
                    const uint32_t elig_mask = eng->tp4_runtime.dspark_moe_m3_pdl_eligible_layer_mask();
                    if (elig_mask != 0u) {
                        std::fprintf(stderr,
                                     "[ds41_dspark_m3] rank=0 ACTIVE (DS41_DSPARK_MOE_M3_PDL=1, pdl=%d, ctrl=0x%x, eligible_layers=0x%x, geom=0x%llx)\n",
                                     eng->tp4_runtime.dspark_moe_m3_pdl_pdl_enabled() ? 1 : 0,
                                     eng->tp4_runtime.dspark_moe_m3_pdl_control_flags(),
                                     elig_mask,
                                     static_cast<unsigned long long>(eng->tp4_runtime.dspark_moe_m3_pdl_layer_geometry_digest()));
                    } else {
                        std::fprintf(stderr,
                                     "[ds41_dspark_m3] rank=0 REQUESTED_INACTIVE (DS41_DSPARK_MOE_M3_PDL=1, pdl=%d, ctrl=0x%x, eligible_layers=0x0, reason=%s, geom=0x%llx)\n",
                                     eng->tp4_runtime.dspark_moe_m3_pdl_pdl_enabled() ? 1 : 0,
                                     eng->tp4_runtime.dspark_moe_m3_pdl_control_flags(),
                                     eng->tp4_runtime.dspark_moe_m3_pdl_ineligible_reason(),
                                     static_cast<unsigned long long>(eng->tp4_runtime.dspark_moe_m3_pdl_layer_geometry_digest()));
                    }
                }
                local_agree.binary_digest_u64 = ds41::startup_runtime_config_digest_u64(
                    shard_engram_wkv,
                    shard_qkv,
                    shard_main_proj,
                    shard_qkv_max_m,
                    eng->spec_gcouple,
                    ced_prefill,
                    ced_exact_trim,
                    dspark_win_kv,
                    fcfg.max_batch_tokens,
                    bv_gpu_merge_eff,
                    w2_l2_budget_mib,
                    engram_prio_l1,
                    eng->draft_dyn_enabled,
                    static_cast<int32_t>(eng->draft_max_k),
                    batch_invariant_exact,
                    proto_rev,
                    sp_wo_a2a,
                    sp_min_m,
                    decode_rsag_min.shared,
                    pdl_fused_epilogue,
                    dspark_body_opt,
                    prefill_superbatch,
                    eng->spec_fork_enabled,
                    eng->proposal_calibrate_enabled,
                    eng->spec_mem_enabled,
                    static_cast<int32_t>(eng->b18_policy),
                    eng->tp4_runtime.dspark_override_digest_u64(),
                    gsample_top8_eff,
                    gsample_top8_cfg_digest,
                    dspark_fast_head_digest,
                    bayes_top16_eff,
                    c1_bayes_tree_eff,
                    eng->c1_tree_max_forks,
                    eng->c1_tree_min_k,
                    decode_direct_mr_eff,
                    lpt_wormhole_eff,
                    lpt_wormhole_asym_eff,
                    eng->tree_policy.digest(
                        eng->static_spec_cost.tree_cost_digest(eng->c1_tree_ratio_plan,
                            eng->ytree_fork_cont_cfg.effective_cont_row_ms(
                                static_cast<float>(eng->static_spec_cost.fork_row_ms))),
                        eng->ytree_fork_cont_cfg.effective_cont_row_ms(
                            static_cast<float>(eng->tree_policy.cost.fork_row_ms))),
                    decode_rsag_min.attn);
                local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                    proto_fields, sizeof(proto_fields));
                if (const uint64_t kv_vmm_tag = ds41::kv_vmm::startup_proto_tag(kv_pool.vmm_config());
                    kv_vmm_tag != 0ULL) {
                    const uint64_t kv_vmm_tagged[2] = {0x4B56564D4D303031ULL, kv_vmm_tag};
                    local_agree.binary_digest_u64 = fnv1a_update(
                        local_agree.binary_digest_u64, kv_vmm_tagged, sizeof(kv_vmm_tagged));
                }
                if (const uint64_t stripe_tag = ds41::wormhole::c1_rdma_stripe_startup_tag(
                        ds41::wormhole::c1_rdma_stripe_env()); stripe_tag != 0ULL) {
                    local_agree.binary_digest_u64 = fnv1a_update(
                        local_agree.binary_digest_u64, &stripe_tag, sizeof(stripe_tag));
                }
                // DS41_L20_CKPT: all ranks keep the same checkpoints and know kAdoptFlagL20.
                if (const uint64_t l20_tag = eng->tp4_runtime.l20_ckpt_startup_tag(); l20_tag != 0ULL) {
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64, &l20_tag, sizeof(l20_tag));
                }
                // TP4 kept_end: all ranks reserve the same LRU strip pool and know kAdoptFlagKeptEnd.
                if (const uint64_t ke_tag = eng->tp4_runtime.kept_end_startup_tag(); ke_tag != 0ULL) {
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64, &ke_tag, sizeof(ke_tag));
                }
                // DS41_PRE_THINK_CKPT: all ranks must capture and restore the P-1 carry delta identically.
                if (const uint64_t pt_tag = eng->tp4_runtime.pre_think_ckpt_startup_tag(); pt_tag != 0ULL) {
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64, &pt_tag, sizeof(pt_tag));
                }
                // DS41_FOLLOWUP_SHARED: all ranks must run the same search over the cached keys in a split pass.
                if (const uint64_t fp_tag = ds41::followup_pass::startup_tag(eng->followup_shared); fp_tag != 0ULL) {
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64, &fp_tag, sizeof(fp_tag));
                }
                // DS41_TP2_PREFILL_SEED: both ranks must keep the same experts after a prefill. DS41_PREFILL_FEW_GUESSES and
                // DS41_PREFILL_SEED_BESIDE are in it too.
                if (const uint64_t seed_tag = eng->tp4_runtime.tp2_prefill_seed_startup_tag(); seed_tag != 0ULL) {
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64, &seed_tag, sizeof(seed_tag));
                }
                // DS41_TP2_COLD_SHIELD: both ranks must cut the same rows, or their expert caches drift apart.
                if (const uint64_t cs_tag = eng->tp4_runtime.cold_shield_startup_tag(); cs_tag != 0ULL) {
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64, &cs_tag, sizeof(cs_tag));
                }
                // DS41_DSPARK_HEAD_BF16_REFINE: smaller draft chunks, so more exchanges for the same draft.
                if (const uint64_t dc_tag = eng->tp4_runtime.dspark_draft_chunk_startup_tag(); dc_tag != 0ULL) {
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64, &dc_tag, sizeof(dc_tag));
                }
                // DS41_TP3_RANK2_BALANCE: the ranks split two projections unevenly and must agree on the split.
                if (const uint64_t r2_tag = eng->tp4_runtime.tp3_rank2_startup_tag(); r2_tag != 0ULL) {
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64, &r2_tag, sizeof(r2_tag));
                }
                // DS41_TP3_ROUTER_RANK2: one more exchange in every MoE layer of a decode pass.
                if (const uint64_t rr_tag = eng->tp4_runtime.tp3_router_rank2_startup_tag(); rr_tag != 0ULL) {
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64, &rr_tag, sizeof(rr_tag));
                }
                // DS41_TP3_MOE_2WAVE_AR: another ring op and another payload order for the MoE all-reduce of 17..64 rows.
                if (const uint64_t w2_tag = eng->tp4_runtime.tp3_moe_2wave_startup_tag(); w2_tag != 0ULL) {
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64, &w2_tag, sizeof(w2_tag));
                }
                // DS41_TP3_QTAIL_HEADS: one more ring op per layer, with a size that all ranks must agree on.
                if (const uint64_t qt_tag = eng->tp4_runtime.tp3_qtail_startup_tag(); qt_tag != 0ULL) {
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64, &qt_tag, sizeof(qt_tag));
                }
                // DS41_RING4_PAIRED_RS: the ranks exchange pair sums instead of raw operands in a prefill reduce-scatter.
                local_agree.binary_digest_u64 = ds41::comm::ring4_paired_rs_fold_startup_agreement(
                    local_agree.binary_digest_u64, eng->cluster.ring4_paired_rs_enabled());
                // DS41_DECODE_M64_FAST bit 8: two waves instead of four for the MoE AllReduce of 33..64 rows.
                local_agree.binary_digest_u64 = ds41::m32_fast::fold_startup_agreement(
                    local_agree.binary_digest_u64, ds41::m32_fast::mask());
                // DS41_DECODE_M192_FAST: more sharded reads, larger shard buffers, one LM head exchange per part.
                local_agree.binary_digest_u64 = ds41::m192_fast::fold_startup_agreement(
                    local_agree.binary_digest_u64, eng->tp4_runtime.decode_m192_mask());
                // DS41_MAX_ACTIVE_REQUESTS (> 64): opt-in active cap + CMD_DRAFT_PART_V2 wire + wide decode_max_m agreement
                // (no-op / bit-identical digest at default <= 64).
                local_agree.binary_digest_u64 = ds41::fold_max_active_requests_startup_agreement(
                    local_agree.binary_digest_u64, eng->max_active_reqs);
                local_agree.binary_digest_u64 = ds41::wide_decode::fold_wide_decode_startup_agreement(
                    local_agree.binary_digest_u64, eng->max_active_reqs, eng->decode_max_m);
                local_agree.binary_digest_u64 = ds41::wide_decode::fold_active128_graph_startup_agreement(
                    local_agree.binary_digest_u64, eng->active_graph_max_m);
                // DS41_WIDE_VERIFY_MAX_M: unchanged when off (0), folded when enabled so all ranks agree on wide cap.
                local_agree.binary_digest_u64 = eng->wide_verify_cfg.fold_startup_agreement(
                    local_agree.binary_digest_u64);
                if (prefix_digest_enabled()) {
                    const uint64_t pfx_dig_tag = 0x5044475300000007ULL;
                    local_agree.binary_digest_u64 = fnv1a_update(
                        local_agree.binary_digest_u64, &pfx_dig_tag, sizeof(pfx_dig_tag));
                }
                local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                    &eff_min_free_mib, sizeof(eff_min_free_mib));
                local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                    &eng->c64_k0_min_slots, sizeof(eng->c64_k0_min_slots));
                local_agree.binary_digest_u64 = ds41::fold_scheduler_startup_agreement(
                    local_agree.binary_digest_u64, eng->prefill_order.srtf, eng->c64_copy_only);
                const int agree_prefill_batch_cap = (eng->prefill_batch_cap > 0)
                    ? eng->prefill_batch_cap
                    : ((eng->use_tp4_runtime &&
                        ds41::tp::tp_feature_policy(static_cast<int>(cfg->world_size)).default_packed_short &&
                        eng->tp4_runtime.prefill_batch_max_tokens() > ds41::followup_pass::kMaxRows)
                           ? eng->tp4_runtime.prefill_batch_max_tokens()
                           : 0);
                local_agree.binary_digest_u64 = ds41::fold_prefill_batch_cap_startup_agreement(
                    local_agree.binary_digest_u64, agree_prefill_batch_cap);
                constexpr uint64_t ctrl_stride = ds41::ctrl::kRdmaCtrlSlotBytes;
                local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                    &ctrl_stride, sizeof(ctrl_stride));
                // DS41_ROCE_PREFILL_CTRL: compact CMD_FORWARD rows and RDMA control bursts.
                local_agree.binary_digest_u64 = ds41::prefill_ctrl::fold_startup_agreement(
                    local_agree.binary_digest_u64, eng->cluster.roce_prefill_ctrl_enabled());
                // DS41_PREFILL_MULTI_PAIR_CMD: 32K pairs without the token ids that the workers have.
                local_agree.binary_digest_u64 = ds41::prefill_run::fold_startup_agreement(
                    local_agree.binary_digest_u64, eng->cluster.multi_pair_cmd_enabled());
                if (cfg->world_size == 3u) {
                    constexpr uint64_t ring3_rev = ds41::comm::kRing3WireRev;
                    local_agree.binary_digest_u64 = fnv1a_update(
                        local_agree.binary_digest_u64, &ring3_rev, sizeof(ring3_rev));
                    // The number of rounds of a prefill all-gather.
                    const uint64_t ag_chunk = eng->cluster.tp3_ag_chunk_bytes();
                    local_agree.binary_digest_u64 = fnv1a_update(
                        local_agree.binary_digest_u64, &ag_chunk, sizeof(ag_chunk));
                }
                if (cfg->world_size == 2u) {
                    constexpr uint64_t ring2_rev = ds41::comm::kRing2WireRev;
                    local_agree.binary_digest_u64 = fnv1a_update(
                        local_agree.binary_digest_u64, &ring2_rev, sizeof(ring2_rev));
                    const uint8_t quad_rail = eng->cluster.quad_rail_active() ? 1u : 0u;
                    local_agree.binary_digest_u64 = fnv1a_update(
                        local_agree.binary_digest_u64, &quad_rail, sizeof(quad_rail));
                    const uint64_t tp2_res_digest = eng->tp4_runtime.tp2_residency_digest_u64();
                    ds41::apply_tp2_residency_startup_agreement(local_agree, tp2_res_digest);
                }
                // DS41_RING4_AG_MIN_BYTES, DS41_RING4_AG_WAVE_KB: path and wave count of a byte all-gather. Off adds nothing.
                local_agree.binary_digest_u64 = ds41::comm::ring4_ag_fold_startup_agreement(
                    local_agree.binary_digest_u64, eng->cluster.ring4_ag());
                {
                    // Fold effective concurrent-unification settings (0ULL when off -> frozen v0.9.0 digest).
                    auto eff_cu = eng->conc_unify_cfg;
                    eff_cu.cert_int8_max_m              = eng->tp4_runtime.cert_int8_max_m();
                    eff_cu.cert_int8_wide_fused         = eng->tp4_runtime.cert_int8_wide_fused();
                    eff_cu.dspark_m3_allow_m16          = eng->tp4_runtime.dspark_m3_allow_m16();
                    eff_cu.dspark_c16_blk               = eng->tp4_runtime.dspark_c16_blk();
                    eff_cu.profiled_budget_enabled      = eng->profiled_budget_cfg.enabled;
                    eff_cu.profiled_budget_sweep        = eng->profiled_budget_cfg.sweep;
                    eff_cu.profiled_budget_max_c        = eng->profiled_budget_cfg.max_batch;
                    eff_cu.profiled_budget_max_m        = eng->profiled_budget_cfg.max_rows;
                    eff_cu.profiled_budget_table_digest = eng->profiled_budget_cfg.table_digest();
                    const uint64_t cu_tag = ds41::conc_unify::startup_tag(eff_cu);
                    local_agree.binary_digest_u64 = ds41::conc_unify::fold_startup_agreement(
                        local_agree.binary_digest_u64, cu_tag);
                    if (cu_tag != 0ULL && cfg->rank == 0u) {
                        std::fprintf(stderr,
                                     "[ds41_conc_unify] rank=0 ACTIVE (unify=%d, cert_max_m=%d, cert_wide_fused=%d, "
                                     "k0_min_slots=%d, c16_blk=%d, pb=%d[C<=%d,M<=%d], m3_m16=%d, c8_adapt_blk=%d, "
                                     "c2_adapt_k7=%d, tag=0x%llx)\n",
                                     eff_cu.conc_unify ? 1 : 0,
                                     eff_cu.cert_int8_max_m,
                                     eff_cu.cert_int8_wide_fused ? 1 : 0,
                                     eff_cu.c64_k0_min_slots,
                                     eff_cu.dspark_c16_blk,
                                     eff_cu.profiled_budget_enabled ? 1 : 0,
                                     eff_cu.profiled_budget_max_c,
                                     eff_cu.profiled_budget_max_m,
                                     eff_cu.dspark_m3_allow_m16 ? 1 : 0,
                                     eff_cu.dspark_c8_adapt_blk ? 1 : 0,
                                     eff_cu.dspark_c2_adapt_k7 ? 1 : 0,
                                     static_cast<unsigned long long>(cu_tag));
                    }
                }
                local_agree.binary_digest_u64 = eng->tp4_runtime.prefill_w2_startup_digest(
                    local_agree.binary_digest_u64);
                const uint64_t pf_tr_hw_digest = eng->tp4_runtime.prefill_transport_hw_digest();
                local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                    &pf_tr_hw_digest, sizeof(pf_tr_hw_digest));
                local_agree.binary_digest_u64 = ds41::prefill_cqsp64::fold_cqsp64_all_chunks_startup_digest(
                    local_agree.binary_digest_u64, ds41::prefill_cqsp64::env_cqsp64_all_chunks());
                local_agree.binary_digest_u64 = ds41::mhc_sharded::fold_startup_agreement(
                    local_agree.binary_digest_u64, ds41::mhc_sharded::env_shard_agreement(eng->cfg.world_size));
                local_agree.binary_digest_u64 = ds41::prefill_swa_boundary::fold_startup_agreement(
                    local_agree.binary_digest_u64, eng->tp4_runtime.swa_boundary_ag_enabled());
                local_agree.binary_digest_u64 = ds41::ring4_opt::fold_startup_agreement(
                    local_agree.binary_digest_u64, eng->cluster.ring4_options());
                local_agree.binary_digest_u64 = ds41::pdl_epilogue::fold_lmhead_pdl_startup_agreement(
                    local_agree.binary_digest_u64, eng->tp4_runtime.lmhead_pdl_enabled());
                local_agree.binary_digest_u64 = ds41::lmhead_g16::fold_startup_agreement(
                    local_agree.binary_digest_u64, eng->tp4_runtime.lmhead_g16_enabled(),
                    eng->tp4_runtime.lm_head_caps().certified, eng->tp4_runtime.lmhead_g16_max_rows());
                local_agree.binary_digest_u64 = ds41::draft_vocab::fold_startup_agreement(
                    local_agree.binary_digest_u64, ds41::draft_vocab::env_mode(static_cast<int>(cfg->world_size)));
                const uint64_t clt_startup_tag = eng->tp4_runtime.cublaslt_startup_tag();
                local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                    &clt_startup_tag, sizeof(clt_startup_tag));
                if (const int32_t m = ds41::prefix_resume::class_min_override_from_env(); m > 0) {
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64, &m, sizeof(m));
                }
                ds41::prefill_slice::ExecCapabilities slice_caps = eng->tp4_runtime.prefill_slice_exec_caps();
                slice_caps.profile_step   = eng->prefill_prof.enabled;
                slice_caps.profile_ops    = eng->profile_ops_enabled;
                slice_caps.dspark_c16_blk = eng->dspark_c16_blk;
                // Named in the message when the ranks differ. DS41_OFFLOAD_EMBED is not among them: a rank reads its rows
                // from the SSD without the others, and all agree on the smallest expert cache.
                local_agree.settings = ds41::attn_shard_load::startup_settings(
                    static_cast<int>(cfg->world_size), std::getenv("DS41_SHARD_ATTN_DECODER"), !slice_caps.dec_cqsp64,
                    ds41::attn_shard_load::dec_cqsp64_requested()) |
                    ds41::dense_one::startup_settings(static_cast<int>(cfg->world_size), eng->tp4_weights.dense_store() != nullptr) |
                    ds41::draft_vocab::startup_settings(static_cast<int>(cfg->world_size), ds41::draft_vocab::env_mode(static_cast<int>(cfg->world_size))) |
                    ds41::pre_think_ckpt::startup_settings(static_cast<int>(cfg->world_size), ds41::pre_think_ckpt::enabled_from_env(static_cast<int>(cfg->world_size))) |
                    ds41::grammar::startup_settings(eng->tp4_runtime.row_logits_ready());
                local_agree.binary_digest_u64 = ds41::prefill_slice::fold_startup_digest(
                    local_agree.binary_digest_u64, slice_caps);
                if (eng->tp4_runtime.paired_32k_enabled()) {
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                        &ds41::paired_32k::kStartupProtoTag, sizeof(ds41::paired_32k::kStartupProtoTag));
                }
                if (eng->c1_routing_tree) {
                    constexpr uint32_t routing_version = 0x41324701u;
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                        &routing_version, sizeof(routing_version));
                    const auto hurdle = ds41::routing::routing_hurdle();
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                        &hurdle, sizeof(hurdle));
                }
                if (eng->tp3_cost.on()) {
                    constexpr uint32_t tp3_cost_tag = 0x54503343u; // "TP3C"
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                        &tp3_cost_tag, sizeof(tp3_cost_tag));
                }
                if (const float finish_weight = eng->profiled_budget_cfg.finish_weight; finish_weight > 0.0f) {
                    constexpr uint32_t finish_tag = 0x46575431u; // "FWT1"
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                        &finish_tag, sizeof(finish_tag));
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                        &finish_weight, sizeof(finish_weight));
                }
                if (eng->c1_tree_cost_v2.enabled) {
                    const uint64_t tv2_digest = eng->c1_tree_cost_v2.digest_u64();
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                        &tv2_digest, sizeof(tv2_digest));
                } else if (eng->c1_tree_cost_v2.k8_unlocked) {
                    constexpr uint64_t k8_tag = 0x4B38554E4C4F434BULL; // "K8UNLOCK"
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                        &k8_tag, sizeof(k8_tag));
                }
                if (const uint64_t c1_adapt_tag = eng->c1_adapt_cfg.digest_u64(); c1_adapt_tag != 0ULL) {
                    local_agree.binary_digest_u64 = ds41::fold_c1_adapt_startup_agreement(
                        local_agree.binary_digest_u64, c1_adapt_tag);
                }
                if (eng->wpr_no_stale_promo) {
                    constexpr uint32_t wpr_nsp_tag = 0x57505230u; // "WPR0"
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                        &wpr_nsp_tag, sizeof(wpr_nsp_tag));
                }
                if (eng->c1_dual_conf_cfg.enabled) {
                    const uint64_t dcc_tag = eng->c1_dual_conf_cfg.digest_u64();
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                        &dcc_tag, sizeof(dcc_tag));
                    if (eng->c1_dual_conf_cfg.max_temp > 0.0) {
                        const uint64_t mt_tag = eng->c1_dual_conf_cfg.max_temp_digest_u64();
                        local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                            &mt_tag, sizeof(mt_tag));
                    }
                }
                if (eng->c1_c2t_calib_cfg.enabled) {
                    const uint64_t c2t_tag = eng->c1_c2t_calib_cfg.digest_u64();
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                        &c2t_tag, sizeof(c2t_tag));
                }
                if (const uint64_t opt_tree_tag = eng->c1_opt_tree_cfg.digest_u64(); opt_tree_tag != 0ULL) {
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                        &opt_tree_tag, sizeof(opt_tree_tag));
                }
                local_agree.binary_digest_u64 = ds41::predraft_p27d::fold_dspark_k7_protect_agreement(
                    local_agree.binary_digest_u64, eng->tp4_runtime.dspark_k7_protect_mask_enabled());
                local_agree.binary_digest_u64 = ds41::predraft_p27d::fold_dspark_blk_by_chats_agreement(
                    local_agree.binary_digest_u64, eng->dspark_blk_by_chats);
                local_agree.binary_digest_u64 = ds41::predraft_p27d::fold_dspark_body_blk2_agreement(
                    local_agree.binary_digest_u64,
                    tp_policy.dspark_wide_phys_blk && eng->tp4_runtime.has_dspark());
                if (eng->gumbel_top8_cfg.ingraph_ycont) {
                    const uint32_t mode = 0x34324200u | // "42B" + "42A" draft command semantics
                        (eng->tp4_runtime.cuda_graph_enabled() ? 1u : 0u) |
                        (env_def_on("DS41_DSPARK_GRAPH") ? 2u : 0u) |
                        (env_def_on("DS41_GRAPH_RING_ARGMAX") ? 4u : 0u) |
                        (eng->tp4_runtime.dspark_fast_p17f_enabled() ? 8u : 0u) |
                        (env_def_on("DS41_DSPARK_RING_GRAPH") ? 16u : 0u);
                    local_agree.binary_digest_u64 = fnv1a_update(
                        local_agree.binary_digest_u64, &mode, sizeof(mode));
                }
                // Unconditional startup agreement on collective-schedule flags (independent of A1):
                // defer_dspark_seed, P17F fast mode, effective early-work mask, graph_engram_split,
                // graph_ring_argmax, and cuda_graph_enabled.
                {
                    ds41::multislot_sync::RuntimeCollectiveAgreeConfig rc_agree{};
                    rc_agree.defer_dspark_seed_on = eng->tp4_runtime.defer_dspark_seed_enabled();
                    rc_agree.p17f_fast_on = eng->tp4_runtime.effective_dspark_fast_p17f();
                    rc_agree.early_work_effective_mask = static_cast<uint32_t>(eng->tp4_runtime.early_work_effective_mask());
                    rc_agree.graph_engram_split_on = eng->tp4_runtime.graph_engram_split_enabled();
                    rc_agree.graph_ring_argmax_on = eng->tp4_runtime.graph_ring_argmax_enabled();
                    rc_agree.cuda_graph_on = eng->tp4_runtime.cuda_graph_enabled();
                    rc_agree.dspark_graph_on = eng->tp4_runtime.effective_dspark_graph();
                    rc_agree.dspark_ring_graph_on = eng->tp4_runtime.effective_dspark_ring_graph();
                    rc_agree.dspark_mtp2_demand_prune_on = eng->tp4_runtime.dspark_mtp2_demand_prune_enabled();
                    rc_agree.dspark_mk_int8_tristate = eng->tp4_runtime.effective_dspark_mk_int8_tristate();
                    rc_agree.dspark_mk_int8_ready = eng->tp4_runtime.dspark_mk_int8_ready();
                    rc_agree.dspark_direct_mr_on = eng->tp4_runtime.effective_dspark_direct_mr();
                    rc_agree.tc_decode_gemv_on = eng->tp4_runtime.effective_tc_decode_gemv();
                    rc_agree.decode_fused_on = eng->tp4_runtime.effective_decode_fused();
                    rc_agree.c16_short_blk = eng->tp4_runtime.effective_dspark_c16_blk();
                    local_agree.binary_digest_u64 = ds41::multislot_sync::fold_runtime_collective_agreement(
                        local_agree.binary_digest_u64, rc_agree);
                }
                // A1 (`DS41_DSPARK_PROLOGUE_COMMIT_FIX`): fail closed if TP4 ranks disagree on
                // prologue-vs-entry commit folding or any effective policy that controls early
                // staging, P17F coalesced metadata (`M_d <= 128`), or sharded main_proj.
                {
                    ds41::multislot_sync::A1StartupAgreementConfig a1_agree{};
                    a1_agree.prologue_commit_fix_on = eng->tp4_runtime.dspark_prologue_commit_fix_enabled();
                    a1_agree.p17f_fast_on = eng->tp4_runtime.effective_dspark_fast_p17f();
                    a1_agree.dspark_ring_graph_on = eng->tp4_runtime.effective_dspark_ring_graph();
                    a1_agree.dspark_graph_on = eng->tp4_runtime.effective_dspark_graph();
                    a1_agree.tc_decode_gemv_on = eng->tp4_runtime.effective_tc_decode_gemv();
                    a1_agree.dspark_win_kv_on = eng->tp4_runtime.effective_dspark_win_kv();
                    a1_agree.shard_main_proj_on = eng->tp4_runtime.dspark_shard_main_proj_enabled();
                    a1_agree.defer_dspark_seed_on = eng->tp4_runtime.defer_dspark_seed_enabled();
                    a1_agree.dspark_mtp2_demand_prune_on = eng->tp4_runtime.dspark_mtp2_demand_prune_enabled();
                    a1_agree.graph_ring_argmax_on = eng->tp4_runtime.graph_ring_argmax_enabled();
                    a1_agree.early_work_effective_mask =
                        static_cast<uint32_t>(eng->tp4_runtime.early_work_effective_mask());
                    a1_agree.c16_short_blk = eng->tp4_runtime.effective_dspark_c16_blk();
                    local_agree.binary_digest_u64 = ds41::multislot_sync::fold_a1_startup_agreement(
                        local_agree.binary_digest_u64, a1_agree);
                }
                if (eng->glp_file.enabled) {
                    // Fold full 256-bit effective GLP digest (file SHA-256 + canonical alpha) across all 4 ranks.
                    local_agree.binary_digest_u64 = fnv1a_update(
                        local_agree.binary_digest_u64,
                        eng->glp_file.effective_digest.data(),
                        eng->glp_file.effective_digest.size());
                    // DS41_GLP_FUSED changes the attention AllReduce op on GLP layers: fail
                    // closed if ranks run different effective fusion switches.
                    const ds41::glp::GlpFusedSwitches glp_fused = ds41::glp::effective_glp_fused_switches(
                        eng->glp_file, ds41::glp::glp_fused_switches_snapshot());
                    local_agree.binary_digest_u64 = ds41::fold_glp_fused_startup_agreement(
                        local_agree.binary_digest_u64, glp_fused.ffn, glp_fused.ag);
                    local_agree.binary_digest_u64 = ds41::fold_glp_pingpong_startup_agreement(
                        local_agree.binary_digest_u64,
                        eng->glp_file.hc_fold_active() && ds41::glp::glp_pingpong_switch_snapshot());
                }
                local_agree.binary_digest_u64 = ds41::fold_vision_startup_agreement(
                    local_agree.binary_digest_u64, eng->vision_enabled, eng->has_all_bias_vl);
                local_agree.binary_digest_u64 = ds41::fold_vision_roce_bcast_startup_agreement(
                    local_agree.binary_digest_u64,
                    eng->vision_enabled && eng->cluster.vision_roce_bcast_active());
                local_agree.binary_digest_u64 = ds41::fold_ring4_vision_roce_startup_agreement(
                    local_agree.binary_digest_u64,
                    eng->vision_enabled && eng->cluster.sparknet_ring4() && eng->cluster.vision_roce_bcast_active());
                local_agree.binary_digest_u64 = ds41::fold_tp3_vision_roce_startup_agreement(
                    local_agree.binary_digest_u64,
                    eng->vision_enabled && ds41::vision_roce::tp3_vision_roce_applies(static_cast<int>(cfg->world_size)) &&
                        eng->cluster.vision_roce_bcast_active());
                local_agree.binary_digest_u64 = ds41::vision_tp::fold_vision_tp_startup_agreement(
                    local_agree.binary_digest_u64,
                    eng->vision_enabled && eng->vision_tp_enabled,
                    static_cast<uint8_t>(eng->vision_tp_enabled ? cfg->world_size : 1u),
                    eng->vision_enabled && eng->vision_pack_sharded);
                local_agree.binary_digest_u64 = ds41::vision_dp::fold_startup_agreement(
                    local_agree.binary_digest_u64,
                    eng->vision_enabled ? eng->vision_dp_mode : ds41::vision_dp::Mode::Off,
                    cfg->world_size);
                local_agree.binary_digest_u64 = ds41::vision_vit_mma::fold_startup_agreement(
                    local_agree.binary_digest_u64, eng->vision_enabled && eng->vision_vit_mma);
                local_agree.binary_digest_u64 = ds41::vision_job::fold_startup_agreement(
                    local_agree.binary_digest_u64, eng->vision_async_enabled, eng->vision_async_quantum_ms);
                local_agree.binary_digest_u64 = ds41::vision_rank1::fold_startup_agreement(
                    local_agree.binary_digest_u64, eng->vision_rank1_owner);
                local_agree.binary_digest_u64 = ds41::sync_opt::fold_batch_prefix_sample_startup_agreement(
                    local_agree.binary_digest_u64, eng->batch_prefix_sample);
                local_agree.binary_digest_u64 = ds41::sync_opt::fold_async_ckpt_startup_agreement(
                    local_agree.binary_digest_u64,
                    eng->tp4_runtime.a7_async_ckpt_enabled());
                local_agree.binary_digest_u64 = ds41::sync_opt::fold_overlap_autoseed_startup_agreement(
                    local_agree.binary_digest_u64,
                    eng->tp4_runtime.a6_overlap_autoseed_enabled());
                local_agree.engram_digest_u64 = eng->engram_store.config_digest_u64();

                std::string agree_err;
                if (!eng->cluster.exchange_and_verify_startup_agreement(local_agree, &agree_err)) {
                    std::fprintf(stderr, "[ds41_engine] rank=%u FATAL: %s\n",
                                 cfg->rank, agree_err.c_str());
                    return DS41_ERR_INTERNAL;
                }
                const bool guarded = eng->cluster.enable_link_guard();
                eng->tp4_runtime.set_link_guard(guarded);
                eng->cluster.set_ring_op_timeout_for_link_guard(guarded);
                std::fprintf(stderr, "[ds41_engine] rank=%u DS41_LINK_GUARD=%d (all ranks)\n", cfg->rank, int(guarded));
                const uint64_t agree_digest = ds41::startup_agreement_digest_u64(local_agree);
                eng->startup_digest = fnv1a_update(eng->startup_digest, &agree_digest, sizeof(agree_digest));
                if (eng->tp4_runtime.paired_32k_enabled() &&
                    eng->max_prefill_chunk == ds41::paired_32k::kFullChunkTokens &&
                    tp_policy.sp_prefill) {
                    std::string p32k_err;
                    bool p32k_fatal = false;
                    eng->paired_32k_ready = eng->tp4_runtime.init_paired_32k_cluster_agreed(&p32k_err, &p32k_fatal);
                    if (p32k_fatal) {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u FATAL: paired_32k post-admission commit failed: %s\n",
                            cfg->rank, p32k_err.c_str());
                        eng->engram_store.close();
                        eng->tp4_runtime.release_tp2_ring_borrows(eng->tp4_runtime.teardown_quarantined());
                        eng->cluster.shutdown_and_close(cfg->rank == 0);
                        return DS41_ERR_INTERNAL;
                    }
                    if (cfg->rank == 0u) {
                        std::fprintf(stderr,
                            "[ds41_engine] DS41_PREFILL_PAIRED_32K_W1W3=1 cluster_agreed=%d%s%s\n",
                            eng->paired_32k_ready ? 1 : 0,
                            p32k_err.empty() ? "" : " reason=",
                            p32k_err.c_str());
                    }
                }
                // Reconcile rank-local VRAM headroom for TP4 kept_end across all ranks: if any rank
                // lacked headroom, every rank frees its pool cleanly and boot continues without it.
                if (eng->tp4_runtime.kept_end_eligible()) {
                    std::string ke_err;
                    bool ke_fatal = false;
                    const bool ke_agreed = eng->tp4_runtime.agree_kept_end_cluster(&ke_err, &ke_fatal);
                    if (ke_fatal) {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u FATAL: kept_end cluster agreement failed: %s\n",
                            cfg->rank, ke_err.c_str());
                        eng->engram_store.close();
                        eng->tp4_runtime.release_tp2_ring_borrows(eng->tp4_runtime.teardown_quarantined());
                        eng->cluster.shutdown_and_close(cfg->rank == 0);
                        return DS41_ERR_INTERNAL;
                    }
                    eng->kept_end_enabled = ke_agreed && eng->prefix_park_enabled &&
                                            eng->prefix_micro_cont_enabled && eng->batch_invariant_exact;
                    if (cfg->rank == 0u) {
                        if (eng->kept_end_enabled) {
                            std::fprintf(stderr,
                                "[ds41_engine] rank=0 kept_end=1 (W=%u, depth=%d, strips=%d, %llu MiB/rank)\n",
                                cfg->world_size,
                                eng->tp4_runtime.kept_end_depth(),
                                eng->tp4_runtime.kept_end_strips(),
                                static_cast<unsigned long long>(eng->tp4_runtime.kept_end_reserve_bytes() >> 20));
                        } else {
                            std::fprintf(stderr,
                                "[ds41_engine] rank=0 kept_end=0 (W=%u) cluster_agreed=0%s%s\n",
                                cfg->world_size,
                                ke_err.empty() ? "" : " reason=",
                                ke_err.c_str());
                        }
                    }
                }
            }

            // Startup Scratch, Pinned Engram Host Buffers & KV-Pool Pre-Touch
            // (`DS41_STARTUP_PRETOUCH=1`, default ON): eliminates +140 ms cold first-prompt
            // Linux/CUDA page-fault & cudaHostAlloc latency before reporting READY!
            // Establish explicit all-rank collective agreement AFTER pre-touch BEFORE entering
            // CQSP-64 prewarm, NVMe open, or VMM boot barrier so a rank-local failure NEVER
            // breaks collective phase ordering!
            bool pretouch_ok = true;
            if (ds41::engram::startup_pretouch_enabled_from_env()) {
                try {
                    const auto t_pt = std::chrono::steady_clock::now();
                    const int32_t pretouch_rows = std::max({
                        eng->max_prefill_chunk, eng->prefill_chunks.long_rows, fcfg.max_batch_tokens});
                    const size_t engram_touched_bytes =
                        eng->engram_store.pretouch_for_max_batch(pretouch_rows);
                    eng->cluster.pretouch_host_buffers();

                    int kv_touched_pages = 0;
                    auto& kvp = eng->tp4_runtime.kv_pool();
                    cudaStream_t st = eng->tp4_runtime.stream();
                    if (kvp.total_pages() > 0 && st != nullptr) {
                        const int est_entries = (pretouch_rows * 5 + 1) / 2;
                        kv_touched_pages = std::min(
                            kvp.mapped_contiguous_prefix_pages(),
                            ((est_entries + ds41::runtime::kKvPageTokens - 1) / ds41::runtime::kKvPageTokens) + 8);
                        if (kv_touched_pages > 0) {
                            const size_t p_toks = static_cast<size_t>(kv_touched_pages) * ds41::runtime::kKvPageTokens;
                            if (kvp.d_comp_kv_pool() &&
                                cudaMemsetAsync(kvp.d_comp_kv_pool(), 0,
                                                p_toks * ds41::kHeadDim * sizeof(__nv_bfloat16), st) != cudaSuccess) {
                                pretouch_ok = false;
                            }
                            if (pretouch_ok && kvp.d_comp_kv_fp4_pool() &&
                                cudaMemsetAsync(kvp.d_comp_kv_fp4_pool(), 0,
                                                p_toks * ds41::kKvEntryBytes, st) != cudaSuccess) {
                                pretouch_ok = false;
                            }
                            if (pretouch_ok && kvp.d_idx_k_pool() &&
                                cudaMemsetAsync(kvp.d_idx_k_pool(), 0,
                                                p_toks * ds41::kIndexHeadDim * sizeof(__nv_bfloat16), st) != cudaSuccess) {
                                pretouch_ok = false;
                            }
                            if (pretouch_ok && kvp.d_idx_k_packed_pool() &&
                                cudaMemsetAsync(kvp.d_idx_k_packed_pool(), 0,
                                                p_toks * ds41::kIndexKeyBytes, st) != cudaSuccess) {
                                pretouch_ok = false;
                            }
                        }
                        if (pretouch_ok && kvp.d_win_ring() && kvp.max_slots() > 0 && kvp.num_layers() > 0) {
                            const size_t win_slot0_bytes =
                                static_cast<size_t>(kvp.num_layers()) * ds41::kSwaWindow *
                                ds41::kHeadDim * sizeof(__nv_bfloat16);
                            if (cudaMemsetAsync(kvp.d_win_ring(), 0, win_slot0_bytes, st) != cudaSuccess) {
                                pretouch_ok = false;
                            }
                        }
                        if (cudaStreamSynchronize(st) != cudaSuccess) {
                            pretouch_ok = false;
                            eng->tp4_runtime.mark_teardown_quarantined();
                            std::fprintf(stderr,
                                "[ds41_engine] rank=%u FATAL: startup pre-touch cudaStreamSynchronize failed\n",
                                cfg->rank);
                        }
                    }
                    if (pretouch_ok) {
                        const double pt_ms =
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pt).count();
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u startup pre-touch complete (%.2f ms, engram_pf=%.1f MiB, kv_pages=%d)\n",
                            cfg->rank, pt_ms, static_cast<double>(engram_touched_bytes) / (1024.0 * 1024.0),
                            kv_touched_pages);
                    }
                } catch (...) {
                    pretouch_ok = false;
                    std::fprintf(stderr,
                        "[ds41_engine] rank=%u FATAL: startup pre-touch threw exception\n", cfg->rank);
                }
            }
            if (eng->kv_vmm_enabled) {
                // DS41_KV_VMM=1 folds a non-zero startup_proto_tag (mixed v0.8.0 ranks rejected
                // at StartupAgreement), so all 4 ranks execute these collective gates in lockstep!
                bool all_pretouch_ok = false;
                if (!eng->tp4_runtime.vote_all_ranks(pretouch_ok, &all_pretouch_ok) || !all_pretouch_ok) {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=%u FATAL: collective startup pre-touch check failed (local=%d)\n",
                        cfg->rank, pretouch_ok ? 1 : 0);
                    return DS41_ERR_INTERNAL;
                }
            } else if (!pretouch_ok) {
                // DS41_KV_VMM=0 adds no VMM-specific startup tag or extra startup collectives.
                return DS41_ERR_INTERNAL;
            }

            // All TP4 ranks agreed on `prewarm_cqsp64` in StartupAgreement and passed pre-touch together.
            if (prewarm_cqsp64) {
                bool prewarm_ok = true;
                try {
                    std::string prewarm_err;
                    if (!ds41::runtime::prewarm_prefill_resources ||
                        !ds41::runtime::prewarm_prefill_resources(eng->tp4_runtime, &prewarm_err)) {
                        prewarm_ok = false;
                        std::fprintf(stderr, "[ds41_engine] rank=%u CQSP-64 prewarm failed: %s\n",
                                     cfg->rank, prewarm_err.c_str());
                    }
                } catch (...) {
                    prewarm_ok = false;
                    std::fprintf(stderr, "[ds41_engine] rank=%u CQSP-64 prewarm threw exception\n",
                                 cfg->rank);
                }
                if (eng->kv_vmm_enabled) {
                    bool all_prewarm_ok = false;
                    if (!eng->tp4_runtime.vote_all_ranks(prewarm_ok, &all_prewarm_ok) || !all_prewarm_ok) {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u FATAL: collective CQSP-64 prewarm check failed (local=%d)\n",
                            cfg->rank, prewarm_ok ? 1 : 0);
                        return DS41_ERR_INTERNAL;
                    }
                } else if (!prewarm_ok) {
                    return DS41_ERR_INTERNAL;
                }
            }
            // On every rank, also when the ranks never agreed on the parts: a measurement must not compare off with off.
            if (const char* v = std::getenv("DS41_SHORT_PREFILL"); v && *v) {
                std::fprintf(stderr, "[ds41_tp4] rank=%u DS41_SHORT_PREFILL=%s: parts in use %d (1 split from %d rows, "
                             "2 decoder attention, 4 experts)%s\n", cfg->rank, v, eng->tp4_runtime.short_prefill_parts(),
                             ds41::force_prefill_fast::kSp256MinRows,
                             eng->tp4_runtime.short_prefill_parts() ? "" :
                                 ", none: needs a value from 1 to 7, four nodes, DS41_SP_PREFILL and DS41_PREWARM_CQSP64");
            }

            // Open optional NVMe KV tier BEFORE final VMM boot floor verification and READY log
            // so NVMe reader/writer staging buffers and index allocations are included in the floor check!
            // Check DS41_NVME_KV without heap allocation so OOM never bypasses nvme_kv_open()'s vote.
            const char* nvme_kv_env = std::getenv("DS41_NVME_KV");
            if (!nvme_kv_env || std::strcmp(nvme_kv_env, "1") != 0) {
                try {
                    nvme_kv_note_leftover(eng.get());
                } catch (...) {
                    // Advisory notice only; never abort startup or bypass VMM boot barrier.
                }
            } else {
                bool nvme_ok = false;
                try {
                    nvme_ok = nvme_kv_open(eng.get());
                } catch (...) {
                    nvme_ok = false;
                }
                if (!nvme_ok) {
                    return DS41_ERR_INTERNAL;
                }
            }

            // Final all-rank MemAvailable floor verification, with elastic and with static KV, after EVERY boot
            // allocation (KV init slabs, runtime scratch, Engram cache, vision, pre-touch, CQSP-64 prewarm,
            // NVMe KV staging) using the fail-stop Rank-0 coordinated TCP barrier before emitting READY!
            {
                size_t ready_avail_mib = 0u;
                const bool has_ready_avail = read_proc_memavailable_mib(ready_avail_mib);
                const bool local_floor_ok = has_ready_avail &&
                    (static_cast<uint64_t>(ready_avail_mib) >= eff_min_free_mib);
                const uint8_t local_press = kv_vmm_local_pressure_flag(eng.get(), eff_min_free_mib);
                const uint32_t boot_tx_id = 0xB0070001u;
                // With static KV no vote brought the ranks together just before, so a slow one gets more time.
                const auto boot_dl = std::chrono::steady_clock::now() +
                                     (eng->kv_vmm_enabled ? std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs)
                                                          : std::chrono::milliseconds(kStartupExchangeSec * 1000));
                bool worker_press = false;
                bool all_floor_ok = false;
                if (cfg->rank == 0) {
                    all_floor_ok = ds41::kv_vmm::run_coord_ack_barrier(
                        boot_tx_id,
                        eng->cluster.num_workers(),
                        local_floor_ok,
                        local_press,
                        [&](int w, const ds41::kv_vmm::WireVmmMsg& m) noexcept {
                            return eng->cluster.vmm_send_worker(w, m, boot_dl);
                        },
                        [&](int w, ds41::kv_vmm::WireVmmMsg& m) noexcept {
                            return eng->cluster.vmm_recv_worker(w, m, boot_dl);
                        },
                        &worker_press);
                    if (all_floor_ok) {
                        eng->cluster.note_collective_sync();
                        eng->kv_vmm_worker_pressure = worker_press;
                    }
                } else {
                    all_floor_ok = ds41::kv_vmm::run_worker_ack_barrier(
                        boot_tx_id,
                        local_floor_ok,
                        local_press,
                        [&](const ds41::kv_vmm::WireVmmMsg& m) noexcept {
                            return eng->cluster.vmm_send_coord(m, boot_dl);
                        },
                        [&](ds41::kv_vmm::WireVmmMsg& m) noexcept {
                            return eng->cluster.vmm_recv_coord(m, boot_dl);
                        });
                }
                if (!all_floor_ok) {
                    std::fprintf(stderr,
                        "[ds41_kv_vmm] rank=%u FATAL: post-boot MemAvailable floor check failed (avail=%zu MiB, readable=%d, floor=%llu MiB)\n",
                        cfg->rank, ready_avail_mib, has_ready_avail ? 1 : 0,
                        static_cast<unsigned long long>(eff_min_free_mib));
                    return DS41_ERR_OOM_FLOOR;
                }
                // The headers of DS41_VISION_DP know the smallest limit only; in AutoIdle mode,
                // DP skips batches exceeding kVisionMaxTokensPerReq while async vision keeps the larger cap.
                if (cfg->rank == 0 && eng->vision_enabled &&
                    !ds41::vision_dp::mode_suppresses_async(eng->vision_dp_mode) &&
                    ds41::tp::tp_feature_policy(static_cast<int>(cfg->world_size)).picture_defaults) {
                    eng->vision_row_limit_bytes = ds41::vision::vision_row_limit(ready_avail_mib - eff_min_free_mib);
                }
            }

            const char* spec_mode_str = "target-only";
            if (eng->spec_k > 0) {
                spec_mode_str = eng->tp4_runtime.has_eagle3()
                    ? "eagle3-l2-lossless"
                    : (eng->tp4_runtime.has_dspark() ? "dspark-lossless" : "copy-only-lossless");
            }
            const char* dspark_head_str = "int8";
            if (ds41::runtime::dspark_svd::env_dspark_svd_head_enabled() &&
                eng->tp4_weights.has_dspark_svd_head()) {
                dspark_head_str = "svd256";
            } else if (const char* i4 = std::getenv("DS41_DSPARK_INT4_HEAD"); i4 && *i4 && std::atoi(i4) != 0) {
                dspark_head_str = "int4";
            } else if (const char* i8 = std::getenv("DS41_DSPARK_INT8_HEAD"); i8 && *i8 && std::atoi(i8) == 0) {
                dspark_head_str = "bf16";
            }
            std::fprintf(stderr,
                "[ds41_engine] rank=%u/%u READY engine='%s' layers=[%d..%d) (%d bound) kv_tokens=%d slots=%u kv_mib=%zu kv_packed_only=%d engram=%s cert_int8=%s dspark_head=%s spec=%s(K=%d,verify=%s,gsample_top8=%d,bayes16=%d,b2_adapter=%s,b2_cal=%d,b2_budget=%d,prose_cost=%d,c1_tree=%d,c1_routing=%d,c1_maxf=%d,c1_mink=%d,mtp=%d,copy=%d,sam_chain=%d(max=%d,max_b=%d),adaptK=%d,draft=%.2fms,park=%d) cuda_graph=%d end_early=%d batch_pf=%d pin=%d agree=0x%016llx\n",
                cfg->rank, cfg->world_size, eng->engine_name.c_str(),
                start_layer, end_layer, eng->num_bound_layers,
                fcfg.kv_pool_tokens, cfg->max_slots, kv_mib, kv_pool.packed_only() ? 1 : 0,
                eng->engram_store.any_active() ? "nvme-uring-7ms" : "skipped",
                eng->tp4_runtime.lmhead_g16_enabled() ? "0ulp-g16" : eng->tp4_weights.has_cert_int8_head() ? "0ulp-on" : "bf16",
                dspark_head_str,
                spec_mode_str,
                eng->spec_k,
                ds41::bverify::spec_verify_mode_name(eng->spec_verify_mode),
                eng->tp4_runtime.gumbel_top8_active() ? 1 : 0,
                (eng->tp4_runtime.gumbel_top8_active() && eng->gumbel_top8_cfg.bayes_top16) ? 1 : 0,
                eng->tp4_runtime.b2_adapter_active() ? "ON" : "OFF",
                eng->tree_policy.calibrate, eng->tree_policy.budget, eng->tree_policy.prose,
                eng->c1_bayes_dynamic_tree_enabled ? 1 : 0, eng->c1_routing_tree ? 1 : 0,
                eng->c1_tree_max_forks,
                eng->c1_tree_min_k,
                eng->tp4_weights.dspark().num_layers,
                eng->copy_draft_enabled ? 1 : 0,
                eng->sam_chain_enabled ? 1 : 0,
                eng->sam_chain_max,
                eng->sam_chain_max_b,
                eng->adaptive_k_enabled ? 1 : 0,
                eng->step_curve.draft_ms,
                eng->prefix_park_enabled ? 1 : 0,
                eng->tp4_runtime.cuda_graph_enabled() ? 1 : 0,
                eng->end_early_enabled ? 1 : 0,
                eng->batch_prefill_enabled ? 1 : 0,
                eng->pin_cpu_core,
                static_cast<unsigned long long>(eng->startup_digest));
            eng->log_small_switches(false);
            if (tp_policy.nvme_offload && eng->tp4_runtime.is_nvme_offload()) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%u/%u NVMe offload ACTIVE (avg_cap=%u, min_layer_cap=%u, split_rows=%u, dynamic_k=%d, c1_planner_depth=%d, knapsack_k=%d, dead_rows_tau=%.2f+%.2f*pc, dual_regime=%d, packed_short=%d, suffix_replay=%d, tree_v2_m1=%.1fms, base_k=%d, residency_digest=0x%016llx)\n",
                    cfg->rank, cfg->world_size,
                    eng->tp2_dynamic_k.avg_resident_cap(),
                    eng->tp4_runtime.tp2_min_layer_cap(),
                    eng->tp4_runtime.tp2_split_decode_row_limit(),
                    eng->tp2_dynamic_k_active ? 1 : 0,
                    static_cast<int>(eng->tp2_dynamic_k.c1_planner_depth()),
                    eng->tp2_dynamic_k.knapsack_enabled() ? 1 : 0,
                    eng->tp2_dynamic_k.dead_rows_cfg().tau,
                    eng->tp2_dynamic_k.dead_rows_cfg().nvme_slope_boost,
                    eng->slice.cfg.dual_regime.enabled ? 1 : 0,
                    eng->slice.cfg.packed_short.enabled ? 1 : 0,
                    eng->slice.cfg.suffix_replay.enabled ? 1 : 0,
                    eng->c1_tree_cost_v2.step_ms[1],
                    eng->spec_k,
                    static_cast<unsigned long long>(eng->tp4_runtime.tp2_residency_digest_u64()));
            }
            if (eng->wpr_no_stale_promo || eng->c1_dual_conf_cfg.enabled ||
                eng->c1_c2t_calib_cfg.enabled || eng->w4_prune_stats) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%u/%u wave4_tree_prune wpr_no_stale_promo=%d dual_conf_cutoff=%d(c=%.4f,p=%.4f,max_temp=%.4f) c2t_calib=%d(max_temp=%.4f) stats=%d\n",
                    cfg->rank, cfg->world_size,
                    eng->wpr_no_stale_promo ? 1 : 0,
                    eng->c1_dual_conf_cfg.enabled ? 1 : 0,
                    eng->c1_dual_conf_cfg.c_thresh,
                    eng->c1_dual_conf_cfg.p_thresh,
                    eng->c1_dual_conf_cfg.max_temp,
                    eng->c1_c2t_calib_cfg.enabled ? 1 : 0,
                    eng->c1_c2t_calib_cfg.max_temp,
                    eng->w4_prune_stats ? 1 : 0);
            }
            if (eng->c1_opt_tree_cfg.enabled) {
                std::fprintf(stderr, "[ds41_engine] rank=%u/%u c1_opt_tree=1 (T=0 joint depth + sibling plan) greedy_long_drafts=%d greedy_tree_v2=%d\n",
                    cfg->rank, cfg->world_size, eng->c1_opt_tree_cfg.long_drafts ? 1 : 0,
                    eng->c1_opt_tree_cfg.greedy_tree_v2 ? 1 : 0);
            }
            if (eng->c1_tree_cost_v2.enabled && eng->c1_tree_cost_v2.sampled_stream &&
                ds41::routing::eligible(eng->c1_routing_tree, eng->batch_invariant_exact, // as step_locked_tp4 decides for one chat
                                        ds41::bverify::resolve_step_verify_mode(eng->spec_verify_policy, 1))) {
                using Plan = ds41::c1::TreeCostV2Config;
                char where[80] = "temperature above 0";
                if (tp_policy.plan_in_range) {
                    std::snprintf(where, sizeof where, "without thinking, temperature %.2f to %.2f", Plan::kFourPlanFrom, Plan::kFourPlanTo);
                }
                std::fprintf(stderr, "[ds41_engine] rank=%u/%u sampled_stream_plan=1 (one chat, %s, least depth 0) second_candidate=%d\n",
                    cfg->rank, cfg->world_size, where, eng->c1_tree_cost_v2.sampled_sibling ? 1 : 0);
            }
            if (eng->tp4_runtime.dspark_k7_protect_mask_enabled()) {
                std::fprintf(stderr, "[ds41_engine] rank=%u/%u dspark_draft k7_protect_mask=1\n",
                    cfg->rank, cfg->world_size);
            }
        } else {
            // No-pack bringup fallback (keeps test_so_gpu_e2e 100% compatible!)
            if (cfg->world_size > 1 && has_peers) {
                if (!eng->cluster.init(
                        static_cast<int>(cfg->rank),
                        static_cast<int>(cfg->world_size),
                        0,
                        cfg->peers,
                        cfg->verbs)) {
                    return DS41_ERR_INTERNAL;
                }
            }
            if (!eng->gpu.init(nullptr)) {
                return DS41_ERR_INTERNAL;
            }
            if (eng->glp_file.enabled) {
                eng->startup_digest = fnv1a_update(
                    eng->startup_digest,
                    eng->glp_file.effective_digest.data(),
                    eng->glp_file.effective_digest.size());
                if (eng->glp_file.is_noop()) {
                    // Release host direction payload when alpha == 0.0f in bringup fallback too.
                    std::vector<ds41::GlpLayerDirection>().swap(eng->glp_file.layers);
                }
            }
            eng->engine_name = "ds41-fast-sm121a-v0.5-bringup";
        }

        eng->startup_complete = true;
        *out_engine = eng.release();
        return DS41_OK;
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

void ds41_engine_destroy(ds41_engine_t* engine) {
    if (!engine) return;
    ds41::DownLine down(engine->cfg.rank);
    // Stop and join lazy vision idle-unload watcher FIRST (before any teardown or quarantine return).
    try {
        {
            std::lock_guard<std::mutex> ilk(engine->vision_idle_mu);
            engine->vision_idle_stop = true;
        }
        engine->vision_idle_cv.notify_all();
        if (engine->vision_idle_thread.joinable()) {
            engine->vision_idle_thread.join();
        }
    } catch (...) {
    }
    engine->log_w4_prune_stats("shutdown");
    if (engine->redraw_test && engine->cfg.rank == 0) log_redraw_test(engine);
    engine->log_c1_spec_stats("shutdown");
    engine->log_cold_shield_stats();
    try {
        if (engine->startup_complete) engine->log_small_switches(true);
    } catch (...) {
    }
    // Best-effort atomic SpecMemory persistence on rank 0; exceptions MUST NEVER
    // escape the C ABI or bypass mandatory worker shutdown and GPU quarantine logic!
    if (engine->startup_complete && engine->cfg.rank == 0 && engine->spec_mem_enabled &&
        !engine->spec_mem_path.empty() && engine->spec_memory.stats().total_ingested_tokens > 0u) {
        try {
            const std::string pdir = dirname_of(engine->spec_mem_path);
            if (!pdir.empty() && pdir != ".") {
                (void)::mkdir(pdir.c_str(), 0755);
            }
            (void)engine->spec_memory.save_atomic(engine->spec_mem_path);
        } catch (...) {
        }
    }
    try {
        abandon_prefill_slice_locked(engine);
    } catch (...) {
    }
    // Evaluate prior GPU fence loss BEFORE closing Engram, ClusterMesh, NVMe, or Runtime!
    // Derive gpu_quarantined from real fence-loss flags only (VMM fault counts only when VMM is on).
    bool gpu_quarantined =
        (engine->kv_vmm_enabled && (engine->kv_vmm_faulted ||
            (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized() &&
             engine->tp4_runtime.kv_pool().vmm_faulted()))) ||
        nvme_kv_gpu_sync_lost(engine->nvme_kv) ||
        engine->tp4_runtime.teardown_quarantined() ||
        engine->tp4_runtime.async_ckpt_faulted() ||
        engine->tp4_runtime.kv_pool().gpu_sync_lost();
    if (!gpu_quarantined) {
        try {
            nvme_kv_close(engine); // before CMD_SHUTDOWN: rank 0 may still send spills
        } catch (...) {
            gpu_quarantined = true;
        }
    }
    const auto nvme_gpu_sync_flag = engine->nvme_kv ? engine->nvme_kv->gpu_sync_lost : nullptr;
    if (gpu_quarantined && engine->nvme_kv && engine->nvme_kv->gpu_sync_lost) {
        engine->nvme_kv->gpu_sync_lost->store(true, std::memory_order_release);
        engine->nvme_kv->writer.mark_gpu_faulted();
    }
    try {
        engine->nvme_kv.reset(); // its thread reads KV pages: stop it before runtime/buffers go away
    } catch (...) {
        gpu_quarantined = true;
    }
    if (nvme_gpu_sync_flag && nvme_gpu_sync_flag->load(std::memory_order_acquire)) {
        gpu_quarantined = true;
    }
    // Stop Engram & ClusterMesh background activity/sockets while preserving GPU buffers if
    // prior OR teardown-time GPU synchronization fails!
    try {
        if (!engine->engram_store.close(gpu_quarantined)) {
            gpu_quarantined = true;
        }
    } catch (...) {
        gpu_quarantined = true;
    }
    engine->engram_store.attach_tp2_nvme_arbiter(nullptr);
    if (ExternalEngramStore::global_tp2_nvme_arbiter() == engine->tp4_runtime.tp2_nvme_arbiter()) {
        ExternalEngramStore::set_global_tp2_nvme_arbiter(nullptr);
    }
    // The NVMe proxy thread reports faults into the ring slab, which the cluster frees next.
    engine->tp4_runtime.release_tp2_ring_borrows(gpu_quarantined);
    try {
        if (!engine->cluster.shutdown_and_close(engine->cfg.rank == 0 && !gpu_quarantined, gpu_quarantined)) {
            gpu_quarantined = true;
        }
    } catch (...) {
        gpu_quarantined = true;
    }
    if (gpu_quarantined) {
        engine->tp4_runtime.mark_teardown_quarantined();
    }
    // Establish runtime teardown stream synchronization BEFORE releasing any engine-owned GPU resource!
    try {
        engine->tp4_runtime.destroy();
    } catch (...) {
        engine->tp4_runtime.mark_teardown_quarantined();
        gpu_quarantined = true;
    }
    if (engine->tp4_runtime.teardown_quarantined() || engine->tp4_runtime.kv_pool().gpu_sync_lost()) {
        gpu_quarantined = true;
    }
    if (gpu_quarantined) {
        // Pin libds41_fast.so permanently resident so dlclose() in ds41-serve NEVER unmaps
        // .text while quarantined Sparknet/CUDA/proxy threads or callbacks may still run!
        (void)pin_self_shared_library_for_quarantine();
        // Release synchronous host grammar callback contexts exactly once per public C API
        // ownership contract before retaining GPU-dependent engine resources in quarantine.
        try {
            for (auto& [_, req] : engine->reqs) {
                req.grammar.reset();
            }
        } catch (...) {
        }
        // Terminal unresolved GPU fence loss: retain the entire engine in process-lifetime
        // quarantine so no destructor (reqs, vision_encoder, worker_vis_slab, tp4_weights,
        // decode_graphs, gpu, PinnedHostBuf, RoCE peer links) ever frees unresolved GPU memory!
        static std::mutex s_quarantine_eng_mu;
        static std::vector<ds41_engine_t*> s_quarantined_engines;
        try {
            std::lock_guard<std::mutex> qlk(s_quarantine_eng_mu);
            s_quarantined_engines.push_back(engine);
        } catch (...) {
            // Even on host OOM, deliberately leak `engine` rather than freeing unresolved GPU memory.
        }
        return;
    }
    try {
        engine->reqs.clear();
        engine->vision_jobs.clear();
        engine->vision_rank1_worker.clear();
        engine->vision_encoder.release();
        if (const auto* vhooks = ::ds41::vision_offload::get_engine_hooks();
            vhooks && vhooks->detach_owner) {
            vhooks->detach_owner(engine);
        }
        engine->worker_vis_slab.reset();
        engine->worker_vis_rx_comp.reset();
        engine->tp4_weights.release();
        engine->gpu.destroy();
        delete engine;
        down.engine_deleted();
    } catch (...) {
        // Never allow an exception to escape the extern "C" destructor ABI.
    }
}

// top_p, top_k and min_p at T > 0: rank 0 has to get all logits of a row (check_tokens_locked).
static bool serves_token_filters(const ds41_engine_t* engine) noexcept {
    return !engine->use_tp4_runtime || engine->tp4_runtime.row_logits_ready();
}

ds41_status_t ds41_engine_info(const ds41_engine_t* engine, ds41_engine_info_t* out_info) {
    if (!engine || !out_info) return DS41_ERR_INVALID_ARG;
    std::memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = DS41_ABI_VERSION;
    // Lazy first: the idle thread may be unloading that encoder just now, and this function has no lock.
    const bool vis_ready_or_lazy =
        engine->vision_rank1_owner || engine->vision_offload_lazy || engine->vision_encoder.is_ready();
    const bool vis_cap = engine->vision_enabled &&
                         (!engine->use_tp4_runtime ||
                          (engine->cfg.rank != 0 && !engine->vision_tp_enabled) ||
                          vis_ready_or_lazy);
    out_info->capabilities = DS41_CAP_LOSSLESS_0ULP | DS41_CAP_REUSE_EXACT |
                             DS41_CAP_DSPARK_NATIVE |
                             DS41_CAP_CONF_ROW_ALLOC | DS41_CAP_SHORT_PF_INTERLV |
                             DS41_CAP_ENGRAM_DRAFT_PF | DS41_CAP_WEIGHTLESS_GLP |
                             DS41_CAP_PER_REQ_GLP |
                             (engine->use_tp4_runtime && engine->tp4_runtime.masked_draws_ready() ? DS41_CAP_GRAMMAR_MASK : 0ULL) |
                             (serves_token_filters(engine) ? DS41_CAP_TOKEN_FILTER : 0ULL) |
                             (vis_cap ? DS41_CAP_VISION_PACK_1214 : 0ULL) |
                             (vis_cap && engine->vision_async_enabled && engine->cfg.rank == 0 ? DS41_CAP_VISION_ASYNC : 0ULL) |
                             (vis_cap && engine->vision_dp_mode == ds41::vision_dp::Mode::AutoIdle && engine->cfg.rank == 0
                                  ? DS41_CAP_VISION_DP_AUTO : 0ULL);
    out_info->startup_digest = engine->startup_digest;
    out_info->cache_namespace_id = engine->cache_namespace_id;
    out_info->max_model_len = engine->cfg.max_model_len ? engine->cfg.max_model_len : ds41::kMaxCtx;
    out_info->kv_pool_tokens = engine->cfg.kv_pool_tokens ? engine->cfg.kv_pool_tokens : 524288u;
    out_info->max_slots = engine->cfg.max_slots;
    out_info->prefill_shared_replicated = engine->cfg.enable_prefill_repl ? 1u : 0u;
    out_info->glp_alpha = engine->glp_file.enabled ? engine->glp_file.effective_alpha : 0.0f;
    out_info->glp_steered_layers = engine->glp_steered_layers;
    out_info->glp_enabled = engine->glp_file.enabled ? 1u : 0u;
    out_info->glp_active =
        (engine->glp_file.enabled && !engine->glp_file.is_noop() && engine->glp_steered_layers > 0u) ? 1u : 0u;
    out_info->glp_hook_point = !engine->glp_file.enabled
        ? DS41_GLP_HOOK_NONE
        : (engine->glp_file.hook_point == ds41::GlpHookPoint::HcFoldPreEngram
               ? DS41_GLP_HOOK_HC_FOLD_PRE_ENGRAM
               : DS41_GLP_HOOK_POST_LAYER_RESIDUAL);
    out_info->vision_active = vis_cap ? 1u : 0u;
    out_info->vision_weights_zero_copy =
        (vis_cap && engine->use_tp4_runtime && !engine->vision_offload_lazy && !engine->vision_rank1_owner &&
         (engine->cfg.rank == 0 || engine->vision_tp_enabled || engine->vision_dp_enabled) &&
         engine->vision_encoder.weights().zero_copy)
            ? 1u
            : 0u;
    out_info->vision_row_limit_units = vis_cap
        ? static_cast<uint8_t>(engine->vision_row_limit_bytes / ds41::vision::kVisionRowLimitUnitBytes) : 0u;
    std::snprintf(out_info->engine_name, sizeof(out_info->engine_name), "%s", engine->engine_name.c_str());
    return DS41_OK;
}

// Sampling settings and lengths that this engine can serve.
static bool request_in_bounds(const ds41_engine_t* engine, const ds41_req_params_t* params, const ds41_submit_opts_t* opts,
                              size_t prompt_len, bool log) {
    // Step 0 Fix A: Enforce exact TP4 lossless sampling contract (fail-closed on unsupported top_p/top_k/min_p at T>0)
    const char* sample_err = nullptr;
    const float min_p = opts ? opts->min_p : 0.0f;
    if (!ds41::validate_tp4_sampling_contract(params->temperature, params->top_p, params->top_k, &sample_err, min_p,
                                              serves_token_filters(engine))) {
        if (log) std::fprintf(stderr,
            "[ds41_engine] submit rejected req=%llu: %s (temp=%.4f top_p=%.4f top_k=%d min_p=%.4f)\n",
            static_cast<unsigned long long>(params->request_id),
            sample_err ? sample_err : "invalid sampling params",
            params->temperature, params->top_p, params->top_k, min_p);
        return false;
    }
    if (params->max_tokens <= 0) {
        if (log) std::fprintf(stderr,
            "[ds41_engine] submit rejected req=%llu: max_tokens=%d must be > 0\n",
            static_cast<unsigned long long>(params->request_id), params->max_tokens);
        return false;
    }

    const uint64_t max_model_len = engine->cfg.max_model_len
        ? static_cast<uint64_t>(engine->cfg.max_model_len)
        : static_cast<uint64_t>(ds41::kMaxCtx);
    // Empty TP4 prompts acquire a BOS token below.
    const uint64_t req_prompt = (engine->use_tp4_runtime && !prompt_len) ? 1u : prompt_len;
    const uint64_t req_max_tok = static_cast<uint64_t>(params->max_tokens);
    if (req_prompt > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        req_prompt >= max_model_len ||
        req_max_tok > (max_model_len - req_prompt)) {
        if (log) std::fprintf(stderr,
            "[ds41_engine] submit rejected req=%llu: prompt_len=%llu + max_tokens=%llu exceeds max_model_len=%llu\n",
            static_cast<unsigned long long>(params->request_id),
            static_cast<unsigned long long>(req_prompt),
            static_cast<unsigned long long>(req_max_tok),
            static_cast<unsigned long long>(max_model_len));
        return false;
    }
    return true;
}

static ds41_status_t ds41_engine_submit_internal(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    ds41_image_ref_t* images,
    size_t num_images,
    const ds41_submit_opts_t* opts = nullptr,
    uint32_t* out_cached_tokens = nullptr,
    uint64_t* out_vision_refused_need_mib = nullptr,
    bool* out_vision_refused_remote_rank1 = nullptr
) {
    if (out_cached_tokens) *out_cached_tokens = 0u;
    if (out_vision_refused_need_mib) *out_vision_refused_need_mib = 0u;
    if (out_vision_refused_remote_rank1) *out_vision_refused_remote_rank1 = false;
    const bool has_vision = (num_images > 0u);
    if (!engine || !params || (!prompt_tokens && prompt_len > 0)) {
        std::fprintf(stderr, "[ds41_engine] submit rejected: null engine/params/prompt_tokens (prompt_len=%zu)\n", prompt_len);
        return DS41_ERR_INVALID_ARG;
    }
    if (opts) {
        if (opts->ignore_eos > 1u) return DS41_ERR_INVALID_ARG;
        if (opts->vision_host_mib > 1024u) return DS41_ERR_INVALID_ARG;
    }
    const bool engine_glp_active =
        engine->glp_file.enabled && !engine->glp_file.is_noop() && engine->glp_steered_layers > 0u;
    const ds41::dual_glp::ResolvedRequestGlp req_glp = ds41::dual_glp::resolve_request_glp(
        opts ? opts->flags : 0u, engine->glp_file.enabled, engine_glp_active, engine->cache_namespace_id);
    if (!req_glp.valid) {
        std::fprintf(stderr,
            "[ds41_engine] submit rejected req=%llu: invalid per-request GLP flags=0x%02x (engine glp_enabled=%d)\n",
            static_cast<unsigned long long>(params->request_id),
            opts ? static_cast<unsigned>(opts->flags) : 0u,
            engine->glp_file.enabled ? 1 : 0);
        return DS41_ERR_INVALID_ARG;
    }
    const bool req_glp_active = req_glp.glp_active;
    const uint64_t req_ns_id = req_glp.cache_namespace_id;
    if (has_vision && (!prompt_tokens || !images || prompt_len == 0u)) {
        return DS41_ERR_INVALID_ARG;
    }
    if (engine->cfg.rank != 0 && engine->cluster.is_active()) {
        std::fprintf(stderr, "[ds41_engine] submit rejected: non-zero rank=%u cannot accept requests\n", engine->cfg.rank);
        return DS41_ERR_INVALID_ARG;
    }
    if (has_vision) {
        if (!engine->vision_enabled || // no lock yet, so the flag before the encoder (see ds41_engine_info)
            (engine->use_tp4_runtime && !engine->vision_rank1_owner &&
             !engine->vision_offload_lazy && !engine->vision_encoder.is_ready())) {
            std::fprintf(stderr, "[ds41_engine] submit_vl rejected req=%llu: vision is disabled or not ready (start with --vision)\n",
                         static_cast<unsigned long long>(params->request_id));
            return DS41_ERR_INVALID_ARG;
        }
    }

    if (!request_in_bounds(engine, params, opts, prompt_len, /*log=*/true)) return DS41_ERR_INVALID_ARG;
    const uint64_t kv_pool_tokens = (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized())
        ? static_cast<uint64_t>(engine->tp4_runtime.kv_pool().kv_pool_tokens())
        : (engine->cfg.kv_pool_tokens ? static_cast<uint64_t>(engine->cfg.kv_pool_tokens) : 524288ULL);
    // Empty TP4 prompts acquire a BOS token below.
    const uint64_t req_prompt = (engine->use_tp4_runtime && !prompt_len) ? 1u : prompt_len;
    const uint64_t req_max_tok = static_cast<uint64_t>(params->max_tokens);

    try {
        std::vector<uint32_t> vis_positions;
        ds41::prefix_image::Marks img_marks;
        if (has_vision) {
            std::vector<ds41::vision::ImageSpanMeta> spans(num_images);
            for (size_t i = 0u; i < num_images; ++i) {
                images[i].result = 0u;
                spans[i] = {
                    images[i].n_vit_h,
                    images[i].n_vit_w,
                    images[i].n_llm_h,
                    images[i].n_llm_w,
                    images[i].span_start,
                    images[i].span_len,
                };
            }
            std::string verr;
            if (!ds41::vision::validate_vl_image_spans(prompt_tokens, prompt_len, spans.data(), spans.size(), &verr)) {
                std::fprintf(stderr, "[ds41_engine] submit_vl rejected req=%llu: %s\n",
                             static_cast<unsigned long long>(params->request_id), verr.c_str());
                return DS41_ERR_INVALID_ARG;
            }
            img_marks.resize(num_images);
            for (size_t i = 0u; i < num_images; ++i) {
                auto& m = img_marks[i];
                m.start   = static_cast<int32_t>(images[i].span_start);
                m.len     = static_cast<int32_t>(images[i].span_len);
                m.n_vit_h = images[i].n_vit_h;
                m.n_vit_w = images[i].n_vit_w;
                std::memcpy(m.id.data(), images[i].source_id, m.id.size());
            }
        }
        if (!ds41::first_token::validate_prompt_tokens(prompt_tokens, prompt_len, ds41::kVocabSize)) {
            return DS41_ERR_INVALID_ARG;
        }
        // Pre-copy caller prompt tokens outside engine->mu so 128K submits do not serialize 512 KiB
        // copies under the engine mutex (skipped if the request already exceeds kv_pool_tokens).
        std::vector<int32_t> prompt_buf;
        if (prompt_len > 0u && req_prompt + req_max_tok <= kv_pool_tokens) {
            prompt_buf.assign(prompt_tokens, prompt_tokens + prompt_len);
        }
        // DS41_PREFIX_XMODAL=0: image requests prefill cold and leave nothing behind, as before.
        const bool prefix_ok = !has_vision || engine->prefix_xmodal_enabled;

        std::lock_guard<std::mutex> lk(engine->mu);
        const bool reuse_ok = prefix_ok && !fault_cleanup_pending_locked(engine);
        const uint64_t bcast_epoch_start = engine->cluster.ctrl_broadcast_epoch();
        bool vis_sync_lost = false;
        try {
        if (engine->fatal_faulted || engine->terminal_fault || kv_vmm_is_faulted(engine) ||
            (engine->kv_vmm_enabled && engine->cluster.is_active() && !engine->cluster.is_healthy())) {
            if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "submit on faulted engine/mesh");
            return DS41_ERR_INTERNAL;
        }
        const uint32_t max_active = max_active_requests(engine);
        if (engine->reqs.size() >= max_active) {
            std::fprintf(stderr,
                "[ds41_engine] submit rejected req=%llu: active_slots=%zu >= max_active=%u (max_slots=%u)\n",
                static_cast<unsigned long long>(params->request_id),
                engine->reqs.size(), max_active, engine->cfg.max_slots);
            return DS41_ERR_ADMISSION;
        }
        if (engine->reqs.count(params->request_id) || engine->pending_out.count(params->request_id)) {
            std::fprintf(stderr,
                "[ds41_engine] submit rejected req=%llu: duplicate request_id\n",
                static_cast<unsigned long long>(params->request_id));
            return DS41_ERR_INVALID_ARG;
        }

        if (req_prompt + req_max_tok > kv_pool_tokens) return DS41_ERR_ADMISSION;

        // Images that still need rows when prefill starts at `start` (DS41_PREFIX_XMODAL: an image
        // entirely inside the reused prefix is neither encoded nor sent).
        auto image_needed = [&](size_t i, int32_t start) { return img_marks[i].end() > start; };
        auto vis_bytes_if = [&](auto&& counts) {
            size_t rows = 0u;
            for (size_t i = 0u; i < num_images; ++i) {
                if (counts(i)) rows += static_cast<size_t>(images[i].span_len);
            }
            return rows * static_cast<size_t>(ds41::kHiddenSize) * sizeof(uint16_t);
        };
        auto needed_vis_bytes = [&](int32_t start) { return vis_bytes_if([&](size_t i) { return image_needed(i, start); }); };
        auto missing_vis_bytes = [&](int32_t start) { return vis_bytes_if([&](size_t i) { return image_needed(i, start) && !images[i].features_bf16; }); };
        // Rows of the images of running requests.
        auto outstanding_vis_bytes = [&]() {
            uint64_t bytes = 0ULL;
            for (const auto& [_, existing] : engine->reqs) bytes += static_cast<uint64_t>(existing.vis_embeds.nbytes);
            return bytes;
        };
        // With DS41_VISION_ASYNC the pixels of one image after another are there, so they do not add up.
        auto new_images = [&](int32_t start) {
            ds41::vision::NewImages n{};
            for (size_t i = 0u; i < num_images; ++i) {
                const auto& im = images[i];
                if (!image_needed(i, start)) continue;
                ++n.images;
                n.rows += im.span_len;
                if (!im.patches_f32 && !im.features_bf16) ++n.missing;
                if (ds41::vision::image_counts_toward_host_pixels(
                        im.patches_f32 != nullptr, im.features_bf16 != nullptr,
                        engine->vision_async_enabled, (im.flags & DS41_IMAGE_FLAG_VERIFY) != 0u)) {
                    n.patches += static_cast<uint64_t>(im.n_vit_h) * im.n_vit_w;
                }
            }
            return n;
        };
        const uint32_t max_new_rows = ds41::vision::vision_tokens_in(engine->vision_row_limit_bytes);
        const auto images_fit_from = [&](int32_t start) { return new_images(start).fit_at_once(opts ? opts->vision_host_mib : 0u, max_new_rows); };
        // Watchdog-safe aggregate vision slab & live MemAvailable admission plus a check that every
        // needed image has pixel data. Runs before any slot mutation or ViT encoding, and again if
        // a planned reuse fell back to an earlier start.
        auto admit_images = [&](int32_t start, int32_t prefix_slot) -> ds41_status_t {
            // The request comes back with its images and needs the prefix then.
            const auto wait_with_prefix = [&] {
                engine->vision_waiting_prefixes.put(params->request_id, prefix_slot, !images_fit_from(0), std::chrono::steady_clock::now());
                engine->parked_mgr.expect_use(prefix_slot);
            };
            bool have_data = true;
            for (size_t i = 0u; i < num_images; ++i) {
                images[i].result = image_needed(i, start) ? 0u : DS41_IMAGE_SKIPPED;
                if (image_needed(i, start) && !images[i].patches_f32 && !images[i].features_bf16) {
                    images[i].result = DS41_IMAGE_NEEDED;
                    have_data = false;
                }
            }
            const auto n = new_images(start);
            const auto pre = ds41::vision::precheck_new_images(n, opts ? opts->vision_host_mib : 0u, max_new_rows);
            if (pre != ds41::vision::AdmitPrecheck::kOk) {
                if (pre == ds41::vision::AdmitPrecheck::kTooManyOrRows) {
                    std::fprintf(stderr, "[ds41_engine] submit_vl rejected req=%llu: %llu images with %llu tokens behind the reused %d tokens, "
                                 "at most %u with %u\n", static_cast<unsigned long long>(params->request_id),
                                 static_cast<unsigned long long>(n.images), static_cast<unsigned long long>(n.rows), start,
                                 ds41::vision::kVisionMaxNewImages, max_new_rows);
                } else {
                    const uint32_t host_mib = (opts && opts->vision_host_mib != 0u) ? opts->vision_host_mib : 256u;
                    const uint64_t need_mib = (n.patches * ds41::vision::kVisionPatchDim * sizeof(float) + 1048575ULL) >> 20;
                    std::fprintf(stderr, "[ds41_engine] submit_vl rejected req=%llu: needed pixels %llu MiB behind the reused %d tokens exceed %u MiB cap\n",
                                 static_cast<unsigned long long>(params->request_id),
                                 static_cast<unsigned long long>(need_mib), start, host_mib);
                }
                return DS41_ERR_IMAGE_DATA;
            }
            // The images are asked for once their rows have room. A refusal after all of them were encoded would waste that time.
            const auto admitted = [&]() -> ds41_status_t {
                if (have_data) return DS41_OK;
                // An encoder job for an image may have to make room, but not with the prefix of this request.
                wait_with_prefix();
                return DS41_ERR_IMAGE_DATA;
            };
            // DS41_VISION_ASYNC: the encoder workspace holds a half-encoded image that this one would overwrite.
            const uint64_t active_vis_job = vision_open_job_id_locked(engine);
            if (have_data && active_vis_job != 0u) {
                for (size_t i = 0u; i < num_images; ++i) {
                    const auto& im = images[i];
                    if (image_needed(i, start) && im.patches_f32 && (!im.features_bf16 || (im.flags & DS41_IMAGE_FLAG_VERIFY))) {
                        std::fprintf(stderr, "[ds41_engine] submit_vl rejected req=%llu: image[%zu] needs the encoder, which "
                                     "is busy with vision job %llu\n", static_cast<unsigned long long>(params->request_id), i,
                                     static_cast<unsigned long long>(active_vis_job));
                        return DS41_ERR_ADMISSION;
                    }
                }
            }
            const size_t vis_slab_bytes = needed_vis_bytes(start);
            if (vis_slab_bytes == 0u || !engine->use_tp4_runtime) return admitted();
            const uint64_t outstanding = outstanding_vis_bytes();
            // At the ask only the RAM counts: while the images are encoded, the rows of running requests go away.
            if (have_data && outstanding + static_cast<uint64_t>(vis_slab_bytes) > engine->vision_row_limit_bytes) {
                std::fprintf(stderr,
                    "[ds41_engine] submit_vl rejected req=%llu: outstanding vision slabs %llu + %zu > %llu cap\n",
                    static_cast<unsigned long long>(params->request_id),
                    static_cast<unsigned long long>(outstanding),
                    vis_slab_bytes,
                    static_cast<unsigned long long>(engine->vision_row_limit_bytes));
                return DS41_ERR_OOM_FLOOR;
            }
            size_t avail_mib = 0u;
            if (read_proc_memavailable_mib(avail_mib)) {
                const uint64_t floor_mib = ds41::resolve_min_free_ram_mib(engine->cfg.min_free_ram_mib);
                // Each encoder job checks what the encoder needs.
                size_t need_mib = ds41::vision_job::rows_need_mib(vis_slab_bytes, have_data ? 0u : missing_vis_bytes(start), engine->vision_async_enabled);
                if (have_data && engine->vision_offload_lazy) {
                    bool needs_encode = false;
                    ds41::vision::VisionGrid1214 max_enc_grid{};
                    uint64_t max_enc_patches = 0u;
                    for (size_t i = 0u; i < num_images; ++i) {
                        const auto& im = images[i];
                        const bool verify = im.features_bf16 && im.patches_f32 && (im.flags & DS41_IMAGE_FLAG_VERIFY);
                        if (image_needed(i, start) && (!im.features_bf16 || verify)) {
                            needs_encode = true;
                            const ds41::vision::VisionGrid1214 g{im.n_vit_h, im.n_vit_w};
                            if (g.valid() && g.num_patches() > max_enc_patches) {
                                max_enc_patches = g.num_patches();
                                max_enc_grid = g;
                            }
                        }
                    }
                    if (needs_encode) {
                        need_mib += vision_encoder_need_mib(engine, max_enc_grid);
                    }
                }
                if (avail_mib < floor_mib + need_mib) {
                    if (out_vision_refused_need_mib) *out_vision_refused_need_mib = floor_mib + need_mib;
                    wait_with_prefix();
                    std::fprintf(stderr,
                        "[ds41_engine] submit_vl rejected req=%llu: MemAvailable=%zu MiB < floor(%llu)+need(%zu) MiB\n",
                        static_cast<unsigned long long>(params->request_id),
                        avail_mib, static_cast<unsigned long long>(floor_mib), need_mib);
                    return DS41_ERR_OOM_FLOOR;
                }
            }
            return admitted();
        };

        const uint64_t req_salt_id = opts ? opts->cache_salt_hash : 0ULL;

        // DS41_NVME_KV: bring a stored conversation back as a parked slot if that beats everything
        // in memory. Salted namespaces never restore unsalted persistent NVMe records.
        if (engine->nvme_kv && reuse_ok && !has_vision && prompt_len > 0 &&
            req_salt_id == 0ULL &&
            !nvme_kv_maybe_restore_locked(
                engine, prompt_tokens, prompt_len, req_ns_id, req_glp_active, req_prompt, req_max_tok, kv_pool_tokens)) {
            if (engine->cluster.is_active()) abort_cluster_fatal_locked(engine);
            return DS41_ERR_INTERNAL;
        }

        // Task D: Check for exact parked-slot prefix match BEFORE any LRU eviction!
        // DS41_PREFIX_XMODAL: text and image prompts may reuse each other's prefix, up to the first
        // differing image or vision-chunk boundary (include/ds41_prefix_image.hpp reuse_cap).
        const bool vis_class_matters =
            engine->use_tp4_runtime && engine->vision_enabled &&
            engine->tp4_runtime.vision_chunk_changes_dispatch_for_glp(req_glp_active);
        const int32_t cold_chunk = ds41::prefix_resume::long_lane_chunk(engine->max_prefill_chunk);
        ds41::prefix_image::ReuseCap image_cap{};  // strictest cap met by the search, for the log
        int32_t image_cap_lcp = 0;
        auto image_reuse_cap = [&](int32_t donor_slot, int32_t common) {
            static const ds41::prefix_image::Marks kNoImages;
            const auto& dm = (donor_slot >= 0 && static_cast<size_t>(donor_slot) < engine->slot_images.size())
                ? engine->slot_images[static_cast<size_t>(donor_slot)] : kNoImages;
            const auto c = ds41::prefix_image::reuse_cap(dm, img_marks, common, cold_chunk, vis_class_matters);
            if (c.reason != ds41::prefix_image::Cap::kNone && common > image_cap_lcp) {
                image_cap = c;
                image_cap_lcp = common;
            }
            return c;
        };
        // Checkpoint exactness gate (include/ds41_prefix_resume.hpp checkpoint_gate): a checkpoint
        // is used only where its continuation computes every row in the same kernel class as a
        // cold prefill would; otherwise the request takes a resume plan or prefills cold.
        ds41::ParkedSlotPrefixManager::MatchResult park_match{};
        ds41::prefix_resume::CkptGateResult park_gate{};
        if (reuse_ok && engine->use_tp4_runtime && engine->prefix_park_enabled && prompt_len > 0 &&
            prompt_len <= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            const ds41::prefix_resume::DispatchThresholds gate_disp =
                prefix_dispatch_thresholds(engine, req_glp_active);
            ds41::ParkedSlotPrefixManager::MatchResult gated{};
            ds41::prefix_resume::CkptGate gated_reason = ds41::prefix_resume::CkptGate::kAllow;
            park_match = engine->parked_mgr.find_longest_match_if_in_namespace(
                prompt_tokens, prompt_len, req_ns_id, req_salt_id,
                [&](const ds41::ParkedSlotPrefixManager::MatchResult& m) {
                    const auto cap = image_reuse_cap(m.slot_id, m.hit_len);
                    if (cap.cap < m.hit_len) {
                        if (!gated.found) {
                            gated_reason = (cap.reason == ds41::prefix_image::Cap::kImage)
                                ? ds41::prefix_resume::CkptGate::kImage
                                : ds41::prefix_resume::CkptGate::kVisionClass;
                        }
                        return false;
                    }
                    const ds41::prefix_resume::Provenance prov =
                        (static_cast<size_t>(m.slot_id) < engine->slot_resume_prov.size())
                            ? engine->slot_resume_prov[static_cast<size_t>(m.slot_id)]
                            : ds41::prefix_resume::Provenance{};
                    const auto g = ds41::prefix_image::checkpoint_gate(
                        m.ckpt_id, m.hit_len, static_cast<int32_t>(prompt_len), engine->max_prefill_chunk,
                        prov, gate_disp, img_marks, engine->prefix_micro_cont_enabled,
                        parked_ckpt1_is_prompt_end_locked(engine, m.slot_id, m.ckpt_id, m.hit_len));
                    if (g.allowed()) {
                        park_gate = g;
                        return true;
                    }
                    if (!gated.found) gated_reason = g.verdict;
                    return false;
                },
                &gated);
            if (gated.found) {
                // The longest checkpoint was redirected (to a shorter checkpoint, a resume or cold).
                engine->prefix_stats.gate_redirects++;
                switch (gated_reason) {
                    case ds41::prefix_resume::CkptGate::kNotPromptEnd: engine->prefix_stats.gate_not_prompt_end++; break;
                    case ds41::prefix_resume::CkptGate::kProvenance: engine->prefix_stats.gate_provenance++; break;
                    case ds41::prefix_resume::CkptGate::kContinuationClass: engine->prefix_stats.gate_small_continuation++; break;
                    case ds41::prefix_resume::CkptGate::kColdFinalClass: engine->prefix_stats.gate_cold_final_chunk++; break;
                    default: break;
                }
                std::fprintf(stderr,
                    "[ds41_engine] prefix_gate req=%llu slot=%d ckpt=%d hit=%d P=%zu reason=%s next=%s\n",
                    static_cast<unsigned long long>(params->request_id), gated.slot_id, gated.ckpt_id,
                    gated.hit_len, prompt_len, ds41::prefix_resume::ckpt_gate_reason(gated_reason),
                    park_match.found ? "shorter_checkpoint" : "resume_or_cold");
            }
        }

        // DS41_PREFIX_PASS_COST: a cached part that saves rows but costs another pass over the experts is left alone.
        const bool internal = ds41::prefix_split::is_internal(params->request_id);
        const auto passes = prompt_len > 0 && !has_vision && img_marks.empty()
            ? expert_passes_locked(engine)
            : ds41::reuse_cost::Passes{};
        const auto pays = [&](const char* what, int32_t start, int32_t first_chunk, int64_t margin = ds41::reuse_cost::kMargin) {
            return reuse_pays(params->request_id, static_cast<int32_t>(prompt_len), what, start, first_chunk, passes, margin);
        };
        if (park_match.found && !park_match.exact_full_prompt && !park_gate.micro &&
            !pays("checkpoint", park_match.hit_len, park_gate.first_chunk, /*margin=*/0)) {
            park_match = ds41::ParkedSlotPrefixManager::MatchResult{};
        }

        // DS41_PREFIX_RESUME: if the prompt diverges from a parked slot before its checkpoints,
        // plan an exact cone resume into a FRESH slot that shares the donor's compressed pages
        // (rank 0 decides; the plan travels inside CMD_ADOPT_PARKED). The donor stays parked, so
        // later exact hits on it survive. Used only when strictly cheaper than the checkpoint
        // match (never against an exact full-prompt hit); otherwise the existing path is untouched.
        const ds41::ParkedSlotPrefixManager::MatchResult park_match_ckpt = park_match;
        ds41::prefix_resume::Plan resume_plan{};
        int32_t resume_donor = -1;
        bool resume_unsafe = false;
        if (reuse_ok && engine->use_tp4_runtime && engine->prefix_park_enabled &&
            engine->prefix_resume_level > 0 && engine->batch_invariant_exact && prompt_len > 0 &&
            prompt_len <= static_cast<size_t>(std::numeric_limits<int32_t>::max()) &&
            !(park_match.found && (park_match.exact_full_prompt ||
              (engine->prefix_scan_skip && ds41::prefix_resume::skip_parked_scan(static_cast<int32_t>(prompt_len), park_match.hit_len,
                                                     img_marks, engine->slot_images) && ++engine->prefix_scan_skips != 0u)))) {
            namespace pr = ds41::prefix_resume;
            const auto cands = engine->parked_mgr.lcp_candidates_in_namespace(
                prompt_tokens, prompt_len, pr::kEncoderCone + pr::kGranule,
                req_ns_id, req_salt_id);
            uint64_t best_lru = 0u;
            const pr::DispatchThresholds disp = prefix_dispatch_thresholds(engine, req_glp_active);
            for (const auto& c : cands) {
                if (c.slot_id < 0 || static_cast<size_t>(c.slot_id) >= engine->slot_resume_prov.size()) continue;
                pr::Inputs in{};
                in.lcp = image_reuse_cap(c.slot_id, c.lcp).cap;
                in.prompt_len = static_cast<int32_t>(prompt_len);
                in.donor_len = std::min<int32_t>(c.kv_tokens,
                    engine->tp4_runtime.kv_pool().slot_seq_len(c.slot_id));
                in.chunk = engine->max_prefill_chunk;
                in.disp = disp;
                in.prov = engine->slot_resume_prov[static_cast<size_t>(c.slot_id)];
                const pr::Plan p = pr::plan_best(engine->prefix_resume_level, in);
                if (!pr::resume_beats_checkpoint(p, park_match.found, park_match.hit_len,
                                                 park_match.exact_full_prompt)) {
                    continue;
                }
                const bool better = !resume_plan.found ||
                    p.replay_start > resume_plan.replay_start ||
                    (p.replay_start == resume_plan.replay_start && c.lru_tick > best_lru);
                if (better) {
                    resume_plan = p;
                    resume_donor = c.slot_id;
                    best_lru = c.lru_tick;
                }
            }
#if defined(DS41_PREFIX_RESUME_VALIDATION)
            if (resume_plan.found && engine->prefix_resume_unsafe_shift > 0) {
                const int32_t s2 = resume_plan.replay_start + engine->prefix_resume_unsafe_shift;
                if (s2 < resume_plan.keep_len &&
                    resume_plan.first_chunk - (s2 - resume_plan.replay_start) > pr::kBinvSmallMaxM) {
                    std::fprintf(stderr, "[ds41_engine] prefix_resume UNSAFE negative control: replay_from %d -> %d\n",
                                 resume_plan.replay_start, s2);
                    resume_plan.first_chunk -= (s2 - resume_plan.replay_start);
                    resume_plan.replay_start = s2;
                    resume_unsafe = true;
                }
            }
#endif
            if (resume_plan.found && !pays("resume", resume_plan.replay_start, resume_plan.first_chunk)) {
                resume_plan = pr::Plan{};
                resume_donor = -1;
                resume_unsafe = false;
            }
            if (resume_plan.found) park_match = ds41::ParkedSlotPrefixManager::MatchResult{};
        }
        // DS41_L20_CKPT: a prompt that leaves a cached one shortly before its end. From here on the plan
        // is an ordinary resume: same child slot, donor pin, KV budget and vote. If it is given up, the
        // replay plan it displaced is next.
        ds41::prefix_resume::ResumeFallbacks resume_fallbacks;
        if (reuse_ok && img_marks.empty() && engine->l20_ckpt_enabled && prompt_len > 0 &&
            prompt_len <= static_cast<size_t>(std::numeric_limits<int32_t>::max()) &&
            !(park_match.found && park_match.exact_full_prompt)) {
            const int32_t P = static_cast<int32_t>(prompt_len);
            int32_t donor = -1;
            const auto p = plan_l20_resume_locked(
                engine, prompt_tokens, prompt_len, req_ns_id, req_glp_active, req_salt_id,
                resume_plan.found ? resume_plan.replay_rows() : (park_match.found ? P - park_match.hit_len : P), &donor);
            if (p.found) {
                resume_fallbacks.displace({resume_plan, resume_donor, resume_unsafe});
                resume_plan = p;
                resume_donor = donor;
                resume_unsafe = false;
                park_match = ds41::ParkedSlotPrefixManager::MatchResult{};
            }
        }
        // TP4 kept_end: direct window_0..39 tail restore with ZERO L20..L39 frontier replay.
        // Beats L20_CKPT even on an exact 128-boundary tie (saving ~2,400 frontier rows); if a rank
        // votes down, ResumeFallbacks transparently falls back to L20_CKPT / PREFIX_RESUME.
        if (reuse_ok && img_marks.empty() && engine->kept_end_enabled && prompt_len > 0 &&
            prompt_len <= static_cast<size_t>(std::numeric_limits<int32_t>::max()) &&
            !(park_match.found && park_match.exact_full_prompt)) {
            int32_t donor = -1;
            bool flush_fatal = false;
            const int32_t other_start = resume_plan.found
                ? ((resume_plan.level == ds41::prefix_resume::kLevelL20)
                       ? std::max(0, resume_plan.replay_start - 1)
                       : resume_plan.replay_start)
                : (park_match.found ? park_match.hit_len : 0);
            const auto p = plan_kept_end_locked(
                engine, prompt_tokens, prompt_len, req_ns_id, req_glp_active, req_salt_id,
                other_start, &donor, &flush_fatal);
            if (flush_fatal) return DS41_ERR_INTERNAL;
            if (p.found && (p.micro || pays("kept end", p.replay_start, p.first_chunk, /*margin=*/0))) {
                resume_fallbacks.displace({resume_plan, resume_donor, resume_unsafe});
                resume_plan = p;
                resume_donor = donor;
                resume_unsafe = false;
                park_match = ds41::ParkedSlotPrefixManager::MatchResult{};
            }
        }
        // DS41_PREFIX_INFLIGHT_SHARE: running requests are donors too (choose_live_donor). One that
        // already holds the shared prefix is resumed from right below, like a parked slot. One that
        // still prefills it makes this request wait: it is admitted with a slot and a full cold KV
        // budget, but resolve_inflight_holds_locked keeps it out of the prefill queue. Either choice
        // first displaces the parked plan and gives it back if it cannot be admitted.
        ds41::prefix_resume::InflightChoice inflight{};
        if (reuse_ok && prefix_inflight_active(engine) && !engine->reqs.empty() && prompt_len > 0 &&
            prompt_len <= static_cast<size_t>(std::numeric_limits<int32_t>::max()) &&
            !(park_match.found && park_match.exact_full_prompt)) {
            namespace pr = ds41::prefix_resume;
            pr::InflightRequest rq{};
            rq.prompt = prompt_tokens;
            rq.prompt_len = static_cast<int32_t>(prompt_len);
            rq.namespace_id = req_ns_id;
            rq.salt_id = req_salt_id;
            rq.level = engine->prefix_resume_level;
            rq.chunk = engine->max_prefill_chunk;
            rq.disp = prefix_dispatch_thresholds(engine, req_glp_active);
            rq.parked_tokens = resume_plan.found ? resume_plan.keep_len : (park_match.found ? park_match.hit_len : 0);
            rq.parked_start = resume_plan.found ? resume_plan.replay_start : (park_match.found ? park_match.hit_len : 0);
            // A request that waits for another one brings all its images, in case the other one fails. If they do not fit, it
            // starts now from what is cached.
            rq.may_hold = !has_vision || (images_fit_from(0) &&
                outstanding_vis_bytes() + needed_vis_bytes(0) <= engine->vision_row_limit_bytes);
            inflight = pr::choose_live_donor(rq, live_prefix_donors_locked(engine, internal),
                [&](const pr::LiveDonor& d, int32_t common) { return image_reuse_cap(d.slot_id, common).cap; });
            if (inflight.action == pr::InflightAction::kAttach &&
                !donor_history_matches_locked(engine, inflight.slot_id, prompt_tokens, inflight.plan.keep_len)) {
                inflight = pr::InflightChoice{};
            }
            if (inflight.action != pr::InflightAction::kNone &&
                !pays("running prefix", inflight.plan.replay_start, inflight.plan.first_chunk)) {
                inflight = pr::InflightChoice{};
            }
        }
        // DS41_PREFIX_SPLIT: an internal request prefills a beginning of this prompt. Its checkpoint is better than any
        // replay, so this request waits for it. No image: short continuations are for text.
        if (engine->prefix_split_enabled && !has_vision && prompt_len > 0 && !internal &&
            !(park_match.found && park_match.exact_full_prompt)) {
            const int32_t P = static_cast<int32_t>(prompt_len);
            const auto leaders = split_leaders_locked(engine, req_ns_id, req_salt_id);
            const int best = ds41::prefix_split::pick_leader(
                leaders, prompt_tokens, P, resume_plan.found ? resume_plan.replay_start : (park_match.found ? park_match.hit_len : 0),
                ds41::prefix_split::kCheckpointMinTokens, split_short_only_locked(engine));
            if (best >= 0) inflight = split_hold_choice(leaders[static_cast<size_t>(best)]);
        }
        bool resume_live = inflight.action == ds41::prefix_resume::InflightAction::kAttach;
        bool inflight_hold = inflight.action == ds41::prefix_resume::InflightAction::kHold;
        if (resume_live || inflight_hold) {
            resume_fallbacks.displace({resume_plan, resume_donor, resume_unsafe});
            resume_plan = resume_live ? inflight.plan : ds41::prefix_resume::Plan{};
            resume_donor = resume_live ? inflight.slot_id : -1;
            resume_unsafe = false;
            park_match = ds41::ParkedSlotPrefixManager::MatchResult{};
        }
        // A7: Ensure any deferred prompt-end async checkpoint is finalized before reading slot_checkpoints.
        if (!flush_pending_async_checkpoint_locked(engine)) return DS41_ERR_INTERNAL;
        // DS41_PREFIX_SHARE: serve a checkpoint hit in a fresh child slot that shares the donor's
        // pages and copies its snapshot, so the parked donor survives for other requests
        // (concurrent turns, side requests, retries). Falls back to the consuming adoption.
        bool share_plan = false;
        auto compute_share_plan = [&]() {
            bool snap_ok = false, hist_ok = false;
            if (park_match.found && static_cast<size_t>(park_match.slot_id) < engine->slot_checkpoints.size() &&
                park_match.ckpt_id >= 0 && park_match.ckpt_id < ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot) {
                const int32_t store_id = ds41::pre_think_ckpt::storage_ckpt_id(park_match.ckpt_id);
                if (store_id >= 0 && store_id < ds41::ParkedSlotPrefixManager::kMaxStoredCheckpoints) {
                    const auto& snap = engine->slot_checkpoints[static_cast<size_t>(park_match.slot_id)]
                                                               [static_cast<size_t>(store_id)];
                    snap_ok = ds41::pre_think_ckpt::share_snapshot_eligible(
                        snap.valid(), snap.resident_in_place, snap.seq_len, park_match.ckpt_id, park_match.hit_len,
                        engine->pre_think_ckpt_enabled, snap.pre_think_valid_for(park_match.hit_len));
                    hist_ok = engine->slot_history[static_cast<size_t>(park_match.slot_id)].size() >=
                              static_cast<size_t>(park_match.hit_len);
                }
            }
            share_plan = ds41::prefix_resume::share_plan_wanted(
                resume_plan.found, park_match.found, !prefix_ok, engine->prefix_share_enabled, snap_ok, hist_ok);
        };
        // A consuming adoption truncates the parked slot to hit_len: refuse it (cold prefill
        // instead) when a page it would release or append into is shared with another slot.
        auto drop_unsafe_consuming = [&]() {
            if (park_match.found && !share_plan && engine->use_tp4_runtime &&
                engine->tp4_runtime.kv_pool().pages_shared_from(park_match.slot_id, park_match.hit_len)) {
                std::fprintf(stderr, "[ds41_engine] prefix_park_hit req=%llu slot=%d hit=%d refused: shared pages above hit\n",
                             static_cast<unsigned long long>(params->request_id), park_match.slot_id, park_match.hit_len);
                park_match = ds41::ParkedSlotPrefixManager::MatchResult{};
            }
        };
        compute_share_plan();
        drop_unsafe_consuming();
        // Drop the resume. A live donor, a hold or a Layer-20 plan gives way to the parked resume plan it
        // displaced, if that donor is still parked. Otherwise restore the checkpoint match (if its slot is
        // still parked); it is served by a share when possible, else by a safe consuming adoption.
        auto abandon_resume = [&]() {
            resume_live = false;
            inflight_hold = false;
            const auto next = resume_fallbacks.take([&](int32_t s) { return engine->parked_mgr.is_parked(s); });
            resume_plan = next.plan;
            resume_donor = next.donor;
            resume_unsafe = next.unsafe;
            if (resume_plan.found) return;
            park_match = (park_match_ckpt.found && engine->parked_mgr.is_parked(park_match_ckpt.slot_id))
                ? park_match_ckpt : ds41::ParkedSlotPrefixManager::MatchResult{};
            compute_share_plan();
            drop_unsafe_consuming();
        };
        auto planned_start = [&]() -> int32_t {
            return resume_plan.found ? resume_plan.replay_start : (park_match.found ? park_match.hit_len : 0);
        };
        if (has_vision) {
            if (reuse_ok && engine->use_tp4_runtime && engine->prefix_park_enabled && !images_fit_from(planned_start())) {
                // They may fit once a running request with the same beginning has ended. Until then the client can try again.
                ds41::prefix_resume::InflightRequest rq{};
                rq.prompt = prompt_tokens;
                rq.prompt_len = static_cast<int32_t>(prompt_len);
                rq.namespace_id = req_ns_id;
                rq.salt_id = req_salt_id;
                const int32_t shared = ds41::prefix_resume::shared_with_running(rq, live_prefix_donors_locked(engine, internal),
                    [&](const ds41::prefix_resume::LiveDonor& d, int32_t common) { return image_reuse_cap(d.slot_id, common).cap; });
                if (images_fit_from(shared)) return DS41_ERR_OOM_FLOOR;
            }
            const ds41_status_t st = admit_images(
                planned_start(), resume_plan.found ? resume_donor : (park_match.found ? park_match.slot_id : -1));
            if (st != DS41_OK) return st;
        }

        // Logical capacity (`budget.tokens`, `budget.pages`) reserves the entire declared lifetime
        // so VA space is never overcommitted. Under DS41_KV_VMM=1, physical slab mapping
        // (`budget.vmm_pages`) reserves the full prompt + bounded decode cushion (`4,096` tokens)
        // up front and grows slabs lockstep during decode if output exceeds the cushion.
        // A resume child gets a fresh slot whose first keep_len positions are the donor's
        // physical pages: those pages and tokens are not charged twice (no sink page: the
        // write redirect uses the -1 page sentinel).
        const auto* pool = engine->use_tp4_runtime ? &engine->tp4_runtime.kv_pool() : nullptr;
        auto make_budget = [&]() {
            ds41::KvAdmissionBudget b;
            reserve_active_kv_budget_locked(engine, pool, b);
            if (resume_plan.found) {
                b.reserve(pool, -1, req_prompt, req_max_tok, /*track_slot_progress=*/false);
                const int shared = ds41::prefix_resume::shared_pages_for(resume_plan.keep_len);
                b.pages -= shared;
                b.vmm_pages -= shared;
            } else if (share_plan) {
                b.reserve(pool, -1, req_prompt, req_max_tok, /*track_slot_progress=*/false);
                const int shared = ds41::prefix_resume::shared_pages_for(park_match.hit_len);
                b.pages -= shared;
                b.vmm_pages -= shared;
            } else {
                b.reserve(pool, park_match.found ? park_match.slot_id : -1, req_prompt, req_max_tok,
                          /*track_slot_progress=*/false);
            }
            return b;
        };
        ds41::KvAdmissionBudget budget = make_budget();
        if (budget.tokens > kv_pool_tokens) return DS41_ERR_ADMISSION;

        auto other_parked_kv = [&]() -> uint64_t {
            uint64_t total = engine->parked_mgr.total_parked_kv_tokens();
            uint64_t m_kv = 0ULL;
            if (park_match.found && share_plan) {
                m_kv = static_cast<uint64_t>(std::max(0, std::min(
                    engine->parked_mgr.parked_slot_kv_tokens(park_match.slot_id), park_match.hit_len)));
            } else if (park_match.found) {
                // Consuming adoption: the slot leaves the parked pool, and links to it stop
                // discounting the prefix its children share with it.
                return engine->parked_mgr.total_parked_kv_tokens_without(park_match.slot_id);
            } else if (resume_plan.found) {
                m_kv = static_cast<uint64_t>(std::max(0, std::min(
                    engine->parked_mgr.parked_slot_kv_tokens(resume_donor), resume_plan.keep_len)));
            }
            return (total > m_kv) ? (total - m_kv) : 0ULL;
        };

        // Unified admission state machine: satisfies logical token capacity (`budget.fits`),
        // mapped physical VMM capacity, AND free-slot availability in ONE outer loop so EVERY
        // eviction (budget, VMM, OR slot-pressure) re-evaluates `other_parked_kv()`, `budget.fits()`,
        // and donor eligibility, and every fallback transition recomputes the donor pin cleanly.
        auto current_keep_slot = [&]() -> int32_t {
            // A live donor is not in the parked pool, and a hold has none yet: neither may cost the
            // parked slot that abandon_resume() falls back to.
            if (resume_live || inflight_hold) {
                if (resume_fallbacks.donor() >= 0) return resume_fallbacks.donor();
                return park_match_ckpt.found ? park_match_ckpt.slot_id : -1;
            }
            if (resume_plan.found) return resume_donor;
            if (park_match.found) return park_match.slot_id;
            return -1;
        };

        auto ensure_admission_budget = [&]() -> ds41_status_t {
            budget = make_budget();
            if (budget.tokens > kv_pool_tokens) return DS41_ERR_ADMISSION;
            bool no_place = false; // no slot or context memory for the reuse, whatever is evicted
            for (;;) {
                // The reuse fell back to less than the images allow. Give up before the cached conversation is evicted for a
                // cold prefill that cannot start. The client can try again, but not if it lacks a place that nobody else has.
                if (has_vision && !images_fit_from(planned_start())) {
                    return no_place && engine->reqs.empty() ? admit_images(planned_start(), -1) : DS41_ERR_OOM_FLOOR;
                }
                const int32_t keep = current_keep_slot();
                if (!budget.fits(pool, kv_pool_tokens, other_parked_kv())) {
                    const int32_t victim = engine->parked_mgr.select_lru_evict_slot(keep);
                    if (victim < 0) {
                        no_place = true;
                        if (resume_plan.found || inflight_hold) {
                            abandon_resume();
                            budget = make_budget();
                            continue;
                        }
                        if (share_plan) {
                            share_plan = false; // consuming adoption needs fewer pages
                            drop_unsafe_consuming();
                            budget = make_budget();
                            continue;
                        }
                        std::fprintf(stderr, "[ds41_engine] submit rejected req=%llu: insufficient KV capacity\n",
                            static_cast<unsigned long long>(params->request_id));
                        return DS41_ERR_ADMISSION;
                    }
                    if (!evict_parked_slot_lockstep_locked(engine, victim)) return DS41_ERR_INTERNAL;
                    continue;
                }
                if (engine->kv_vmm_enabled) {
                    bool vmm_fatal = false;
                    if (!ensure_kv_vmm_pages_lockstep_locked(
                            engine, budget.vmm_pages, ds41::kv_vmm::kForkReservePages,
                            keep, /*allow_evict=*/false, &vmm_fatal)) {
                        if (vmm_fatal) return DS41_ERR_INTERNAL;
                        const int32_t victim = engine->parked_mgr.select_lru_evict_slot(keep);
                        if (victim >= 0) {
                            if (!evict_parked_slot_lockstep_locked(engine, victim)) return DS41_ERR_INTERNAL;
                            // Re-enter outer loop so logical budget.fits() is ALWAYS re-verified!
                            continue;
                        }
                        if (resume_plan.found || inflight_hold) {
                            abandon_resume();
                            budget = make_budget();
                            continue;
                        }
                        if (share_plan) {
                            share_plan = false; // consuming adoption reuses donor's mapped pages
                            drop_unsafe_consuming();
                            budget = make_budget();
                            continue;
                        }
                        if (park_match.found) {
                            // Release donor pin so cold prefill can evict the donor's mapped pages.
                            park_match = ds41::ParkedSlotPrefixManager::MatchResult{};
                            budget = make_budget();
                            continue;
                        }
                        std::fprintf(stderr,
                            "[ds41_engine] submit rejected req=%llu: KV VMM cannot map %d pages (full_budget=%d) above MemAvailable floor\n",
                            static_cast<unsigned long long>(params->request_id), budget.vmm_pages, budget.pages);
                        return DS41_ERR_OOM_FLOOR;
                    }
                }
                // Resume, share, and cold all require a fresh free slot (consuming adoption reuses donor).
                // Handle slot-pressure eviction INSIDE the unified loop so evicting a shared donor
                // ALWAYS re-verifies logical budget.fits() and VMM mapped capacity!
                const bool need_free_slot = resume_plan.found || share_plan || !park_match.found;
                if (need_free_slot && !has_free_slot_locked(engine)) {
                    const int32_t victim = engine->parked_mgr.select_lru_evict_slot(keep);
                    if (victim >= 0) {
                        if (!evict_parked_slot_lockstep_locked(engine, victim)) return DS41_ERR_INTERNAL;
                        continue;
                    }
                    no_place = true;
                    if (resume_plan.found || inflight_hold) {
                        abandon_resume();
                        budget = make_budget();
                        continue;
                    }
                    if (share_plan) {
                        share_plan = false; // consuming adoption needs 0 free slots!
                        drop_unsafe_consuming();
                        budget = make_budget();
                        continue;
                    }
                    if (park_match.found) {
                        park_match = ds41::ParkedSlotPrefixManager::MatchResult{};
                        budget = make_budget();
                        continue;
                    }
                    std::fprintf(stderr,
                        "[ds41_engine] submit rejected req=%llu: no free slot available (active=%zu, parked=%zu, max_slots=%u)\n",
                        static_cast<unsigned long long>(params->request_id),
                        engine->reqs.size(), engine->parked_mgr.parked_count(), engine->cfg.max_slots);
                    return DS41_ERR_ADMISSION;
                }
                return DS41_OK;
            }
        };

        {
            const ds41_status_t bst = ensure_admission_budget();
            if (bst != DS41_OK) return bst;
        }

        int32_t slot_id = -1;
        bool adopted_parked = false;
        bool resumed_parked = false;
        // DS41_PREFIX_RESUME child rollback guard, armed the moment the child slot is reserved:
        // any early return or exception before the request owns the slot resets the child on
        // every rank (lockstep reset broadcast + local), which drops its shared-page references.
        struct ResumeChildGuard {
            ds41_engine_t* eng = nullptr;
            int32_t slot = -1;
            ~ResumeChildGuard() noexcept {
                if (!eng || slot < 0) return;
                bool ok = false;
                try { ok = reset_slot_vmm_ack_or_lockstep_locked(eng, slot); } catch (...) { ok = false; }
                if (!ok) {
                    // Do not release slot_in_use when rollback fails; KV/shared pages may remain dirty.
                    latch_kv_vmm_fatal_locked(eng, "resume child guard reset failed");
                    abort_cluster_fatal_locked(eng);
                }
            }
            void release() noexcept { slot = -1; }
        } resume_child_guard{engine, -1};
        // Runs again only for the replay plan behind a Layer-20 plan that was voted down.
        while (resume_plan.found && !resumed_parked) {
            const int32_t child = alloc_slot_locked(engine);
            bool committed = false;
            if (child >= 0) {
                resume_child_guard.slot = child;
                if (!resume_child_from_parked_lockstep_locked(engine, child, resume_donor, resume_plan, &committed, req_glp_active)) {
                    // Fatal on every rank (vote transport or a rollback failed somewhere): no lockstep
                    // broadcast into a failed mesh; drop the child locally and abort.
                    resume_child_guard.release();
                    if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "prefix_resume fatal");
                    try { (void)reset_slot_local_locked(engine, child); } catch (...) {}
                    return DS41_ERR_INTERNAL;
                }
                // A failed vote already reset the child on every rank (slot_in_use cleared).
                if (!committed) resume_child_guard.release();
            }
            if (committed) {
                slot_id = child;
                adopted_parked = true; // a failed submit must reset the child on all ranks
                resumed_parked = true;
                engine->metrics.prefix_cache_hits++;
                engine->prefix_resume_hits++;
                engine->prefix_resume_saved_tokens += static_cast<uint64_t>(resume_plan.replay_start);
                (void)resume_unsafe;
#if defined(DS41_PREFIX_RESUME_VALIDATION)
                if (resume_unsafe) engine->slot_resume_prov[static_cast<size_t>(child)].reset();
#endif
                std::fprintf(stderr,
                    "[ds41_engine] prefix_resume req=%llu slot=%d donor=%d level=%d P=%d lcp=%d keep=%d "
                    "replay_from=%d rows=%d first_chunk=%d live=%d\n",
                    static_cast<unsigned long long>(params->request_id), child, resume_donor, resume_plan.level,
                    resume_plan.prompt_len, resume_plan.lcp, resume_plan.keep_len, resume_plan.replay_start,
                    resume_plan.replay_rows(), resume_plan.first_chunk, resume_live ? 1 : 0);
            } else {
                // Fallback through the unified state machine (share -> consuming adoption -> cold), after
                // a Layer-20 plan through the replay it displaced. Otherwise one resume is tried per
                // submit: a voted-down live donor (which is not asked again) must not bring the displaced
                // parked plan back, only its checkpoint match.
                if (resume_live) {
                    const auto donor = engine->reqs.find(inflight.request_id);
                    if (donor != engine->reqs.end() && donor->second.admit_serial == inflight.serial) {
                        donor->second.live_donor_refused = true;
                    }
                    resume_live = false;
                }
                resume_fallbacks.voted_down(resume_plan);
                abandon_resume();
                const ds41_status_t bst = ensure_admission_budget();
                if (bst != DS41_OK) return bst;
            }
        }
        bool shared_parked = false;
        if (!resumed_parked && share_plan && park_match.found && engine->parked_mgr.is_parked(park_match.slot_id)) {
            const int32_t donor = park_match.slot_id;
            const int32_t child = alloc_slot_locked(engine);
            bool committed = false;
            if (child >= 0) {
                resume_child_guard.slot = child;
                if (!share_child_from_parked_lockstep_locked(engine, child, donor, park_match.ckpt_id,
                                                             park_match.hit_len, &committed)) {
                    resume_child_guard.release();
                    if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "prefix_share fatal");
                    try { (void)reset_slot_local_locked(engine, child); } catch (...) {}
                    return DS41_ERR_INTERNAL;
                }
                if (!committed) resume_child_guard.release();
            }
            if (committed) {
                slot_id = child;
                adopted_parked = true; // a failed submit must reset the child on all ranks
                shared_parked = true;
                engine->metrics.prefix_cache_hits++;
                engine->prefix_stats.shared_adoptions++;
                const int32_t resume_end = engine->slot_resume_prov[static_cast<size_t>(child)].relaxed_end;
                std::fprintf(stderr, "[ds41_engine] prefix_park_hit req=%llu slot=%d ckpt=%d hit=%d exact=%d resume_end=%d share_donor=%d\n",
                             static_cast<unsigned long long>(params->request_id), child, park_match.ckpt_id,
                             park_match.hit_len, park_match.exact_full_prompt ? 1 : 0, resume_end, donor);
            } else {
                // Fall back to consuming adoption or cold prefill via unified state machine!
                share_plan = false;
                drop_unsafe_consuming();
                const ds41_status_t bst = ensure_admission_budget();
                if (bst != DS41_OK) return bst;
            }
        }
        if (!resumed_parked && !shared_parked && park_match.found) {
            // Pages may have been unshared by evictions above: re-check right before adopting.
            drop_unsafe_consuming();
            if (!park_match.found) {
                const ds41_status_t st = ensure_admission_budget();
                if (st != DS41_OK) return st;
            }
        }
        if (!resumed_parked && !shared_parked && park_match.found) {
            bool adopt_committed = false;
            if (!adopt_parked_slot_lockstep_locked(
                    engine, park_match.slot_id, park_match.ckpt_id, park_match.hit_len, &adopt_committed)) {
                if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "consuming adopt fatal");
                return DS41_ERR_INTERNAL; // fatal on every rank (vote transport or rollback failed)
            }
            if (adopt_committed) {
                slot_id = park_match.slot_id;
                adopted_parked = true;
                engine->metrics.prefix_cache_hits++;
                if (engine->prefix_resume_level > 0) {
                    // Lets validation tell a checkpoint hit from a cold prefill (resume enabled only).
                    // resume_end: the lineage's level-2 provenance after the adoption (how far a
                    // later resume from this conversation can reuse donor KV; see docs/tuning.md).
                    const int32_t resume_end =
                        (static_cast<size_t>(park_match.slot_id) < engine->slot_resume_prov.size())
                            ? engine->slot_resume_prov[static_cast<size_t>(park_match.slot_id)].relaxed_end : 0;
                    std::fprintf(stderr, "[ds41_engine] prefix_park_hit req=%llu slot=%d ckpt=%d hit=%d exact=%d resume_end=%d\n",
                                 static_cast<unsigned long long>(params->request_id), park_match.slot_id,
                                 park_match.ckpt_id, park_match.hit_len, park_match.exact_full_prompt ? 1 : 0,
                                 resume_end);
                }
            } else {
                // Every rank voted and reset the slot (it is no longer parked): prefill cold.
                park_match = ds41::ParkedSlotPrefixManager::MatchResult{};
                const ds41_status_t st = ensure_admission_budget();
                if (st != DS41_OK) return st;
            }
        }
        if (!adopted_parked) {
            slot_id = alloc_slot_locked(engine);
            if (slot_id < 0 && engine->parked_mgr.parked_count() > 0u) {
                const int32_t victim = engine->parked_mgr.select_lru_evict_slot();
                if (victim >= 0) {
                    if (!evict_parked_slot_lockstep_locked(engine, victim)) return DS41_ERR_INTERNAL;
                    slot_id = alloc_slot_locked(engine);
                }
            }
        }
        if (slot_id < 0) {
            std::fprintf(stderr,
                "[ds41_engine] submit rejected req=%llu: no free slot available (active=%zu, parked=%zu, max_slots=%u)\n",
                static_cast<unsigned long long>(params->request_id),
                engine->reqs.size(), engine->parked_mgr.parked_count(), engine->cfg.max_slots);
            return DS41_ERR_ADMISSION;
        }
        struct SlotRollbackGuard {
            ds41_engine_t* eng = nullptr;
            int32_t slot = -1;
            bool need_lockstep_reset = false;
            bool rollback() noexcept {
                if (!eng || slot < 0) return true;
                const int32_t s = slot;
                slot = -1;
                if (need_lockstep_reset) {
                    bool ok = false;
                    try {
                        ok = reset_slot_vmm_ack_or_lockstep_locked(eng, s);
                    } catch (...) { ok = false; }
                    if (!ok) {
                        // Do not release slot_in_use when rollback fails; KV/shared pages may remain dirty.
                        latch_kv_vmm_fatal_locked(eng, "slot rollback guard reset failed");
                        abort_cluster_fatal_locked(eng);
                        return false;
                    }
                } else if (static_cast<size_t>(s) < eng->slot_in_use.size()) {
                    eng->slot_in_use[static_cast<size_t>(s)] = 0u;
                }
                return true;
            }
            ~SlotRollbackGuard() noexcept { (void)rollback(); }
            void disarm() noexcept { slot = -1; }
        } slot_guard{engine, slot_id, adopted_parked};
        auto fail_with_rollback = [&](ds41_status_t st) noexcept -> ds41_status_t {
            return slot_guard.rollback() ? st : DS41_ERR_INTERNAL;
        };
        resume_child_guard.release(); // slot_guard owns the resumed child from here on
        // Arm slot_guard BEFORE nvme_kv_note_hit_locked (which may allocate) so host OOM cannot orphan slot_id!
        if (engine->nvme_kv && adopted_parked && !resume_live && req_salt_id == 0ULL) {
            try {
                nvme_kv_note_hit_locked(engine, resumed_parked ? resume_donor : park_match.slot_id, req_ns_id);
            } catch (...) {
                // Telemetry touch must never abort or leak an already-adopted slot.
            }
        }

        // Only encode vision spans AFTER all parameter, span, slot, KV, and RAM-floor checks succeed,
        // and only those that prefill still has to read.
        DeviceVisionSlab vis_slab;
        if (has_vision) {
            const int32_t start = resumed_parked ? resume_plan.replay_start
                                                 : (adopted_parked ? park_match.hit_len : 0);
            const ds41_status_t ast = admit_images(start, resumed_parked ? resume_donor : (shared_parked ? park_match.slot_id : -1));
            if (ast != DS41_OK) return fail_with_rollback(ast);
            const size_t vis_slab_bytes = needed_vis_bytes(start);
            vis_positions.reserve(vis_slab_bytes / (static_cast<size_t>(ds41::kHiddenSize) * sizeof(uint16_t)));
            for (size_t i = 0u; i < num_images; ++i) {
                if (!image_needed(i, start)) {
                    images[i].result = DS41_IMAGE_SKIPPED;
                    continue;
                }
                for (uint32_t k = 0u; k < images[i].span_len; ++k) vis_positions.push_back(images[i].span_start + k);
            }
            if (engine->use_tp4_runtime && vis_slab_bytes > 0u) {
                bool vis_oom = false;
                if (!vis_slab.alloc(vis_slab_bytes, &vis_oom)) {
                    return fail_with_rollback(vis_oom ? DS41_ERR_OOM_FLOOR : DS41_ERR_INTERNAL);
                }
                cudaStream_t vs = engine->tp4_runtime.stream();
                const bool async_vis_admit = ds41::vision_roce::effective_local_vision_staging(
                    ds41::vision_roce::env_vision_local_staging(static_cast<int>(engine->cfg.world_size)),
                    engine->cluster.is_active(),
                    engine->cluster.vision_roce_bcast_active(),
                    engine->cluster.sparknet_ring4());
                const size_t row_elems = static_cast<size_t>(ds41::kHiddenSize);
                // Stage ALL host buffers participating in asynchronous GPU DMA (H2D cached features,
                // H2D FP32 patches, and D2H output/verify features) in engine-owned allocations
                // pre-allocated BEFORE queuing any GPU work. Caller-owned buffers (e.g. Rust
                // FeatureBuf mmap regions) are NEVER passed to cudaMemcpyAsync and are copied ONLY
                // after cudaStreamSynchronize(vs) succeeds, so lost GPU fences quarantine native
                // buffers without risking UAF on caller munmap/drop!
                struct VisD2hJob {
                    size_t image_idx = 0u;
                    uint32_t span_len = 0u;
                    size_t nbytes = 0u;
                    bool verify = false;
                    const uint16_t* expected = nullptr;
                    uint16_t* caller_out = nullptr;
                    std::unique_ptr<uint16_t[]> d2h_stage;
                };
                struct VisH2dStage {
                    std::unique_ptr<uint16_t[]> cached_bf16;
                    std::unique_ptr<float[]> patches_f32;
                };
                // DS41_VISION_DP: rank k % world encodes image k of `dp_images`. Rank 0 encodes its own
                // images in the loop below and collects the others after it.
                auto log_vis_verify = [&](size_t i, bool same) {
                    std::fprintf(stderr, "[ds41_engine] vision_feature_verify req=%llu image=%zu rows=%u %s\n",
                                 static_cast<unsigned long long>(params->request_id), i, images[i].span_len,
                                 same ? "match" : "MISMATCH");
                };
                std::vector<size_t> dp_images;
                uint64_t dp_tokens = 0ULL;
                if (engine->vision_dp_enabled && engine->cluster.is_active()) {
                    for (size_t i = 0u; i < num_images; ++i) {
                        const auto& im = images[i];
                        const bool verify = im.patches_f32 && (im.flags & DS41_IMAGE_FLAG_VERIFY);
                        if (image_needed(i, start) && (!im.features_bf16 || verify)) {
                            dp_images.push_back(i);
                            dp_tokens += im.span_len;
                        }
                    }
                    if (!ds41::vision_dp::should_use_dp_for_request(
                            engine->vision_dp_mode, engine->cfg.world_size,
                            dp_images.size(), dp_tokens, engine->reqs.size())) {
                        dp_images.clear();
                    }
                }
                const ds41::vision_dp::Plan dp_plan{engine->cfg.world_size, static_cast<uint32_t>(dp_images.size())};
                std::vector<uint8_t> dp_remote(num_images, 0u);
                std::vector<__nv_bfloat16*> dp_dst(num_images, nullptr);
                for (uint32_t k = 0u; k < dp_plan.count; ++k) dp_remote[dp_images[k]] = dp_plan.owner(k) != 0u;
                std::vector<VisH2dStage> h2d_stages(num_images);
                std::vector<VisD2hJob> d2h_jobs;
                std::vector<size_t> d2h_slot_for_image(num_images, static_cast<size_t>(-1));
                d2h_jobs.reserve(num_images);
                for (size_t i = 0u; i < num_images; ++i) {
                    if (!image_needed(i, start) || dp_remote[i]) continue;
                    const auto& im = images[i];
                    const size_t nbytes = static_cast<size_t>(im.span_len) * row_elems * sizeof(uint16_t);
                    const bool verify = im.features_bf16 && im.patches_f32 && (im.flags & DS41_IMAGE_FLAG_VERIFY);
                    if (im.features_bf16 && !verify) {
                        if (async_vis_admit) {
                            auto buf = std::make_unique<uint16_t[]>(nbytes / sizeof(uint16_t));
                            std::memcpy(buf.get(), im.features_bf16, nbytes);
                            h2d_stages[i].cached_bf16 = std::move(buf);
                        }
                        continue;
                    }
                    // VisionEncoder1214::encode_span_from_host_patches uses cudaMemcpyAsync on vs
                    // in both sync and async modes, so always stage caller patches in native memory!
                    const ds41::vision::VisionGrid1214 grid{im.n_vit_h, im.n_vit_w};
                    if (im.patches_f32 && grid.valid()) {
                        const size_t patch_elems =
                            static_cast<size_t>(grid.num_patches()) * ds41::vision::VisionConfig1214::kPatchDim;
                        auto pbuf = std::make_unique<float[]>(patch_elems);
                        std::memcpy(pbuf.get(), im.patches_f32, patch_elems * sizeof(float));
                        h2d_stages[i].patches_f32 = std::move(pbuf);
                    }
                    if (im.features_out || verify) {
                        VisD2hJob dj{};
                        dj.image_idx = i;
                        dj.span_len = im.span_len;
                        dj.nbytes = nbytes;
                        dj.verify = verify;
                        dj.expected = im.features_bf16;
                        dj.caller_out = im.features_out;
                        if (async_vis_admit || !im.features_out) {
                            dj.d2h_stage = std::make_unique<uint16_t[]>(nbytes / sizeof(uint16_t));
                        }
                        d2h_slot_for_image[i] = d2h_jobs.size();
                        d2h_jobs.push_back(std::move(dj));
                    }
                }
                VisionOffloadPinGuard vis_offload_pin;
                auto quarantine_vis_sync_loss = [&]() noexcept {
                    vis_sync_lost = true;
                    vis_offload_pin.disarm_for_quarantine();
                    engine->fatal_faulted = true;
                    engine->terminal_fault = true;
                    engine->tp4_runtime.mark_teardown_quarantined();
                    latch_kv_vmm_fatal_locked(engine, "vision admission stream synchronization failed");
                    // Retain unresolved device slab and ALL native H2D/D2H DMA staging buffers in
                    // process quarantine rather than freeing memory while GPU DMA may still run.
                    vis_slab.leak_for_quarantine();
                    for (auto& stg : h2d_stages) {
                        if (stg.cached_bf16) (void)stg.cached_bf16.release();
                        if (stg.patches_f32) (void)stg.patches_f32.release();
                    }
                    for (auto& dj : d2h_jobs) {
                        if (dj.d2h_stage) (void)dj.d2h_stage.release();
                    }
                    // Keep slot_in_use quarantined rather than releasing a slot whose GPU fence was lost.
                    slot_guard.disarm();
                };
                struct VisStreamSyncGuard {
                    cudaStream_t s = nullptr;
                    bool armed = false;
                    decltype(quarantine_vis_sync_loss)* on_sync_loss = nullptr;
                    ~VisStreamSyncGuard() noexcept {
                        if (armed && s != nullptr && cudaStreamSynchronize(s) != cudaSuccess) {
                            if (on_sync_loss) (*on_sync_loss)();
                        }
                    }
                } vs_guard{vs, false, &quarantine_vis_sync_loss};
                // Set while workers still owe features or, after a shared encode, their word that it worked. Leaving then
                // must close the control sockets before any rollback command goes out, also when an exception unwinds: the
                // vote behind a rollback would count as an answer to everything sent, and the next image read an old reply.
                struct VisRepliesPending {
                    ClusterMesh* mesh = nullptr;
                    void abort() noexcept {
                        if (mesh) mesh->abort_after_vision_fault();
                        mesh = nullptr;
                    }
                    ~VisRepliesPending() noexcept { abort(); }
                } replies_pending;
                auto sync_vis_before_fail = [&](ds41_status_t st) noexcept -> ds41_status_t {
                    replies_pending.abort();
                    if (vs_guard.armed) {
                        vs_guard.armed = false;
                        if (cudaStreamSynchronize(vs) != cudaSuccess) {
                            quarantine_vis_sync_loss();
                            return DS41_ERR_INTERNAL;
                        }
                    }
                    return fail_with_rollback(st);
                };
                const auto dp_t0 = std::chrono::steady_clock::now();
                std::vector<ds41::vision_dp::WireVisionEncodeHeader> dp_batch;
                if (dp_plan.active()) {
                    for (const size_t i : dp_images) {
                        dp_batch.push_back(ds41::vision_dp::make_header(
                            images[i].n_vit_h, images[i].n_vit_w, engine->alloc_vision_chunk_seq()));
                    }
                    engine->cluster.reserve_answered_command(dp_batch.size() * sizeof(dp_batch[0]));
                    replies_pending.mesh = &engine->cluster;
                    if (!engine->cluster.scatter_vision_dp(dp_batch, [&](uint32_t k) -> const void* {
                            auto& host = engine->rank0_vis_patch_bf16_host;
                            const float* src = images[dp_images[k]].patches_f32;
                            host.resize(dp_batch[k].patch_bytes / sizeof(uint16_t));
                            for (size_t pi = 0u; pi < host.size(); ++pi) host[pi] = ds41::vision::cpu_ref::f32_to_bf16_rn(src[pi]);
                            return host.data();
                        })) {
                        std::fprintf(stderr, "[ds41_engine] submit_vl data-parallel patch scatter failed\n");
                        return sync_vis_before_fail(DS41_ERR_INTERNAL);
                    }
                }
                size_t row_off = 0u;
                for (size_t i = 0u; i < num_images; ++i) {
                    if (!image_needed(i, start)) continue;
                    auto& im = images[i];
                    auto* dst = static_cast<__nv_bfloat16*>(vis_slab.ptr) + row_off * row_elems;
                    const size_t nbytes = static_cast<size_t>(im.span_len) * row_elems * sizeof(uint16_t);
                    row_off += im.span_len;
                    if (dp_remote[i]) {
                        dp_dst[i] = dst;
                        continue;
                    }
                    const bool verify = im.features_bf16 && im.patches_f32 && (im.flags & DS41_IMAGE_FLAG_VERIFY);
                    if (im.features_bf16 && !verify) {
                        if (async_vis_admit) vs_guard.armed = true;
                        const void* src_bf16 = async_vis_admit
                            ? static_cast<const void*>(h2d_stages[i].cached_bf16.get())
                            : static_cast<const void*>(im.features_bf16);
                        const cudaError_t cerr = async_vis_admit
                            ? cudaMemcpyAsync(dst, src_bf16, nbytes, cudaMemcpyHostToDevice, vs)
                            : cudaMemcpy(dst, src_bf16, nbytes, cudaMemcpyHostToDevice);
                        if (cerr != cudaSuccess) {
                            return sync_vis_before_fail(DS41_ERR_INTERNAL);
                        }
                        im.result = DS41_IMAGE_CACHED;
                        continue;
                    }
                    ds41::vision::VisionGrid1214 grid{im.n_vit_h, im.n_vit_w};
                    std::string enc_err;
                    vs_guard.armed = true;
                    const float* staged_patches = h2d_stages[i].patches_f32
                        ? h2d_stages[i].patches_f32.get() : im.patches_f32;
                    if (engine->vision_tp_enabled) {
                        // The bound weights are this rank's TP4 slice, so there is no single-rank fallback.
                        if (!engine->cluster.is_active()) {
                            std::fprintf(stderr,
                                "[ds41_engine] submit_vl TP4 encode image[%zu] failed: cluster is not connected\n", i);
                            return sync_vis_before_fail(DS41_ERR_INTERNAL);
                        }
                        const size_t patch_elems =
                            static_cast<size_t>(grid.num_patches()) * ds41::vision::VisionConfig1214::kPatchDim;
                        const uint32_t patch_bytes = static_cast<uint32_t>(patch_elems * sizeof(uint16_t));
                        engine->rank0_vis_patch_bf16_host.resize(patch_elems);
                        for (size_t pi = 0u; pi < patch_elems; ++pi) {
                            engine->rank0_vis_patch_bf16_host[pi] =
                                ds41::vision::cpu_ref::f32_to_bf16_rn(staged_patches[pi]);
                        }
                        __nv_bfloat16* d_patches = engine->vision_encoder.ensure_bf16_patch_stage(grid, &enc_err);
                        if (!d_patches) {
                            std::fprintf(stderr, "[ds41_engine] submit_vl TP4 patch stage image[%zu] failed: %s\n",
                                         i, enc_err.c_str());
                            const ds41_status_t vst = engine->vision_encoder.last_alloc_oom()
                                ? DS41_ERR_OOM_FLOOR : DS41_ERR_INTERNAL;
                            return sync_vis_before_fail(vst);
                        }
                        const ds41::vision_roce::VisionBcastPlan vplan =
                            ds41::vision_roce::plan_vision_roce_bcast_bytes_state(
                                patch_bytes,
                                engine->cluster.vision_roce_chunk_cap_bytes(),
                                engine->cluster.vision_roce_transport_state());
                        if (vplan.is_fatal()) {
                            std::fprintf(stderr, "[ds41_engine] submit_vl TP4 vision transport faulted\n");
                            engine->cluster.abort_after_vision_fault();
                            return sync_vis_before_fail(DS41_ERR_INTERNAL);
                        }
                        if (cudaMemcpyAsync(d_patches, engine->rank0_vis_patch_bf16_host.data(),
                                            patch_bytes, cudaMemcpyHostToDevice, vs) != cudaSuccess) {
                            return sync_vis_before_fail(DS41_ERR_INTERNAL);
                        }
                        const uint32_t enc_seq = engine->alloc_vision_chunk_seq();
                        engine->cluster.reserve_answered_command(vplan.use_roce() ? 0u : patch_bytes);
                        replies_pending.mesh = &engine->cluster;
                        bool tx_ok = false;
                        if (vplan.use_roce()) {
                            tx_ok = engine->cluster.broadcast_vision_encode_roce_meta(
                                        grid.n_vit_h, grid.n_vit_w, enc_seq, patch_bytes, vplan) &&
                                    late_command_vote_locked(engine) &&
                                    engine->cluster.ring_bcast_root0_bytes(
                                        d_patches, nullptr, vplan.total_bytes, vplan.chunk_cap_bytes,
                                        vs, enc_seq, nullptr);
                        } else {
                            tx_ok = engine->cluster.broadcast_vision_encode(
                                grid.n_vit_h, grid.n_vit_w, enc_seq,
                                engine->rank0_vis_patch_bf16_host.data(), patch_bytes) &&
                                    late_command_vote_locked(engine, /*tcp_picture=*/true);
                        }
                        if (!tx_ok) {
                            std::fprintf(stderr, "[ds41_engine] submit_vl TP4 broadcast_vision_encode image[%zu] failed\n", i);
                            engine->cluster.abort_after_vision_fault();
                            return sync_vis_before_fail(DS41_ERR_INTERNAL);
                        }
                        const ds41::vision::VisionAllReduceF32Fn ar_cb =
                            [engine](float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq) -> bool {
                                return engine->cluster.vision_allreduce_f32(d_buf, num_elems, stream, seq);
                            };
                        const uint32_t seq_base = enc_seq * 128u;
                        if (!engine->vision_encoder.encode_and_assemble_span_tp(
                                d_patches, grid, dst, ar_cb, seq_base, vs,
                                ds41::vision::VisionConfig1214{}, &enc_err)) {
                            std::fprintf(stderr, "[ds41_engine] submit_vl TP4 encode image[%zu] failed: %s\n",
                                         i, enc_err.c_str());
                            engine->cluster.abort_after_vision_fault();
                            return sync_vis_before_fail(DS41_ERR_INTERNAL);
                        }
                        if (cudaStreamSynchronize(vs) != cudaSuccess) {
                            vs_guard.armed = false;
                            engine->cluster.abort_after_vision_fault();
                            quarantine_vis_sync_loss();
                            return DS41_ERR_INTERNAL;
                        }
                        vs_guard.armed = false;
                        // Ring collectives run on the stream: a GPU wait that times out sets the ring fault
                        // and lets the stream finish, so a clean sync alone does not prove the features.
                        if (!engine->cluster.probe_ring_pending_nonpoisoning()) {
                            std::fprintf(stderr,
                                "[ds41_engine] submit_vl TP4 encode image[%zu] failed: ring fault during encode\n", i);
                            engine->cluster.abort_after_vision_fault();
                            return sync_vis_before_fail(DS41_ERR_INTERNAL);
                        }
                        // Both checks above are local. A worker can still fail after its last AllReduce send.
                        if (!engine->cluster.wait_vision_encode_acks(
                                grid.n_vit_h, grid.n_vit_w, enc_seq, &enc_err)) {
                            std::fprintf(stderr,
                                "[ds41_engine] submit_vl TP4 encode image[%zu] failed: %s\n", i, enc_err.c_str());
                            engine->cluster.abort_after_vision_fault();
                            return sync_vis_before_fail(DS41_ERR_INTERNAL);
                        }
                        replies_pending.mesh = nullptr;
                        engine->cluster.note_collective_sync();
                    } else if (engine->vision_rank1_owner) {
                        // W2-1 Phase 2 (L5-Rebal): Rank 1 owns lazy Vision on TP2; NEVER fall back to Rank 0.
                        if (!engine->cluster.is_active()) {
                            std::fprintf(stderr,
                                "[ds41_engine] submit_vl rank-1 vision image[%zu] failed: cluster is not connected\n", i);
                            return sync_vis_before_fail(DS41_ERR_INTERNAL);
                        }
                        const size_t patch_elems =
                            static_cast<size_t>(grid.num_patches()) * ds41::vision::VisionConfig1214::kPatchDim;
                        const uint32_t patch_bytes = static_cast<uint32_t>(patch_elems * sizeof(uint16_t));
                        // Allocate host feature buffer BEFORE reserving/arming replies_pending so bad_alloc
                        // never aborts a healthy cluster before anything was transmitted.
                        std::vector<uint16_t> span(nbytes / sizeof(uint16_t));
                        engine->rank0_vis_patch_bf16_host.resize(patch_elems);
                        for (size_t pi = 0u; pi < patch_elems; ++pi) {
                            engine->rank0_vis_patch_bf16_host[pi] =
                                ds41::vision::cpu_ref::f32_to_bf16_rn(staged_patches[pi]);
                        }
                        engine->cluster.reserve_answered_command(
                            sizeof(ds41::vision_rank1::WireVisionQuantumCmd) + static_cast<size_t>(patch_bytes));
                        replies_pending.mesh = &engine->cluster;
                        ds41_status_t vst = DS41_OK;
                        bool rank1_fatal = true;
                        uint32_t rank1_deficit_mib = 0u;
                        if (!encode_image_on_rank1_whole_locked(
                                engine, grid, engine->rank0_vis_patch_bf16_host.data(), patch_bytes,
                                span.data(), nbytes, &vst, &rank1_fatal, &rank1_deficit_mib, &enc_err)) {
                            std::fprintf(stderr, "[ds41_engine] submit_vl rank-1 vision image[%zu] failed: %s\n",
                                         i, enc_err.c_str());
                            if (!rank1_fatal) {
                                replies_pending.mesh = nullptr;
                                engine->cluster.note_collective_sync();
                                if (vst == DS41_ERR_OOM_FLOOR && rank1_deficit_mib > 0u && out_vision_refused_need_mib) {
                                    size_t r0_avail = 0u;
                                    if (read_proc_memavailable_mib(r0_avail)) {
                                        *out_vision_refused_need_mib = static_cast<uint64_t>(r0_avail) + rank1_deficit_mib;
                                        if (out_vision_refused_remote_rank1) *out_vision_refused_remote_rank1 = true;
                                    }
                                }
                            }
                            return sync_vis_before_fail(vst);
                        }
                        replies_pending.mesh = nullptr;
                        engine->cluster.note_collective_sync();
                        // Copy on the runtime stream and synchronize before `span` leaves scope so
                        // non-blocking streams/RDMA reads strictly observe completed device writes.
                        if (cudaMemcpyAsync(dst, span.data(), nbytes, cudaMemcpyHostToDevice, vs) != cudaSuccess) {
                            return sync_vis_before_fail(DS41_ERR_INTERNAL);
                        }
                        if (cudaStreamSynchronize(vs) != cudaSuccess) {
                            vs_guard.armed = false;
                            quarantine_vis_sync_loss();
                            return DS41_ERR_INTERNAL;
                        }
                    } else {
                        ds41_status_t vst = DS41_OK;
                        if (!acquire_vision_offload_locked(
                                engine, vis_offload_pin, vision_grid_extra_need_mib(grid), &vst, &enc_err)) {
                            std::fprintf(stderr, "[ds41_engine] submit_vl lazy vision reload image[%zu] failed: %s\n",
                                         i, enc_err.c_str());
                            return sync_vis_before_fail(vst);
                        }
                        if (!engine->vision_encoder.encode_span_from_host_patches(
                                staged_patches, grid, dst, vs, ds41::vision::VisionConfig1214{}, &enc_err)) {
                            std::fprintf(stderr, "[ds41_engine] submit_vl encode image[%zu] failed: %s\n", i, enc_err.c_str());
                            const ds41_status_t est = engine->vision_encoder.last_alloc_oom()
                                ? DS41_ERR_OOM_FLOOR : DS41_ERR_INTERNAL;
                            return sync_vis_before_fail(est);
                        }
                    }
                    im.result = DS41_IMAGE_ENCODED;
                    if (im.features_out || verify) {
                        const size_t didx = d2h_slot_for_image[i];
                        if (async_vis_admit) {
                            vs_guard.armed = true;
                            if (cudaMemcpyAsync(d2h_jobs[didx].d2h_stage.get(), dst, nbytes, cudaMemcpyDeviceToHost, vs) != cudaSuccess) {
                                return sync_vis_before_fail(DS41_ERR_INTERNAL);
                            }
                        } else {
                            uint16_t* host = im.features_out ? im.features_out : d2h_jobs[didx].d2h_stage.get();
                            if (cudaStreamSynchronize(vs) != cudaSuccess) {
                                vs_guard.armed = false;
                                quarantine_vis_sync_loss();
                                return DS41_ERR_INTERNAL;
                            }
                            vs_guard.armed = false;
                            if (cudaMemcpy(host, dst, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                                return sync_vis_before_fail(DS41_ERR_INTERNAL);
                            }
                            if (verify) log_vis_verify(i, std::memcmp(host, im.features_bf16, nbytes) == 0);
                        }
                    }
                }
                if (dp_plan.active()) {
                    // The workers started before rank 0 did, so what is left to wait for is mostly transfer time.
                    const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(ds41::vision_roce::kVisionLegacyStagedForwardDeadlineMs);
                    std::vector<uint16_t> span;
                    for (uint32_t k = 0u; k < dp_plan.count; ++k) {
                        if (dp_plan.owner(k) == 0u) continue;
                        const size_t i = dp_images[k];
                        auto& im = images[i];
                        const size_t nbytes = static_cast<size_t>(im.span_len) * row_elems * sizeof(uint16_t);
                        span.resize(nbytes / sizeof(uint16_t));
                        std::string rx_err;
                        if (!engine->cluster.recv_vision_dp_report(dp_batch[k], dp_plan.owner(k), span.data(), deadline, &rx_err)) {
                            std::fprintf(stderr, "[ds41_engine] submit_vl data-parallel image[%zu] failed: %s\n", i, rx_err.c_str());
                            return sync_vis_before_fail(DS41_ERR_INTERNAL);
                        }
                        if (cudaMemcpy(dp_dst[i], span.data(), nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                            return sync_vis_before_fail(DS41_ERR_INTERNAL);
                        }
                        im.result = DS41_IMAGE_ENCODED;
                        if (im.features_out) std::memcpy(im.features_out, span.data(), nbytes);
                        if (im.features_bf16) log_vis_verify(i, std::memcmp(span.data(), im.features_bf16, nbytes) == 0);
                    }
                    replies_pending.mesh = nullptr;
                    if (dp_plan.all_workers_report()) engine->cluster.note_collective_sync();
                    std::fprintf(stderr, "[ds41_engine] data-parallel vision req=%llu: %u images on %u ranks in %.1f ms\n",
                                 static_cast<unsigned long long>(params->request_id), dp_plan.count,
                                 std::min(dp_plan.count, dp_plan.world),
                                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dp_t0).count());
                }
                if (cudaStreamSynchronize(vs) != cudaSuccess) {
                    vs_guard.armed = false;
                    quarantine_vis_sync_loss();
                    return DS41_ERR_INTERNAL;
                }
                vs_guard.armed = false;
                vis_offload_pin.release();
                if (async_vis_admit) {
                    for (const auto& dj : d2h_jobs) {
                        const uint16_t* actual = dj.d2h_stage.get();
                        if (dj.caller_out) {
                            std::memcpy(dj.caller_out, actual, dj.nbytes);
                        }
                        if (dj.verify) log_vis_verify(dj.image_idx, std::memcmp(actual, dj.expected, dj.nbytes) == 0);
                    }
                }
            }
        }

        ActiveReq r;
        r.params = *params;
        {
            ds41::SampleParams sp{params->seed, params->temperature, params->top_p, params->top_k, opts ? opts->min_p : 0.0f};
            r.filter = ds41::take_filter(sp, ds41::kVocabSize);
            r.params.temperature = sp.temperature;
            r.params.top_p = sp.top_p;
            r.params.top_k = sp.top_k;
        }
        r.ignore_eos = (opts != nullptr && opts->ignore_eos != 0u);
        r.cache_salt_id = req_salt_id;
        r.cache_ns_id = req_ns_id;
        r.glp_active = req_glp_active;
        r.admit_serial = ++engine->admit_serial_clock;
        r.begun_serial = engine->parked_mgr.last_serial();
        if (engine->prefix_split_enabled && ds41::prefix_split::is_internal(params->request_id)) {
            r.split_key = ds41::prefix_split::key_of(prompt_tokens, static_cast<int32_t>(prompt_len), req_ns_id, req_salt_id);
        }
        if (engine->c1_routing_tree && engine->moe_tetris_cfg.enabled)
            r.route_history = std::make_unique<ds41::routing::History>();
        r.slot_id = slot_id;
        if (prompt_len > 0) {
            if (!prompt_buf.empty()) {
                r.prompt = std::move(prompt_buf);
            } else {
                r.prompt.assign(prompt_tokens, prompt_tokens + prompt_len);
            }
        } else if (engine->use_tp4_runtime) {
            r.prompt.push_back(ds41::kBosTokenId);
        }
        if (!r.prompt.empty()) {
            if (engine->c1_adapt_cfg.pld_enabled) {
                r.pld_enabled = true;
                // Defer 640 KiB allocation + 65,536-token 4-gram indexing off the TTFT critical path!
                r.pld_prompt.armed = true;
                if (!engine->first_token_first) r.pld_prompt.flush(r.pld_index, r.prompt);
            } else {
                r.pld_enabled = false;
                r.copy_prompt.armed = true;
                if (!engine->first_token_first) r.copy_prompt.flush(r.copy_drafter, r.prompt);
            }
        }
        if (engine->use_tp4_runtime && ds41::tp::tp_feature_policy(static_cast<int>(engine->cfg.world_size)).renamed_copies) {
            r.sam = std::make_unique<ds41::SkeletonSamIndex>();
            // Up to three hash-map inserts per token: with the first token, not before it.
            r.sam_prompt.armed = true;
            if (!engine->first_token_first) r.sam_prompt.flush(*r.sam, r.prompt);
        }
        if (engine->edit_copy_cfg.max_k > 0 && engine->tokenizer.encode != nullptr) {
            ds41::edit_copy::Params copies;
            copies.gutter = engine->edit_copy_cfg.gutter;
            copies.json_escape = engine->edit_copy_cfg.json_escape;
            r.edit_copy = std::make_unique<ds41::edit_copy::EditCopy>(ds41::edit_copy::Tokenizer{
                &engine->tokenizer,
                [](void* t, int32_t id) {
                    const auto* tk = static_cast<const ds41_tokenizer_t*>(t);
                    const uint8_t* text = nullptr;
                    const size_t n = tk->token_text(tk->ctx, id, &text);
                    return std::string_view(reinterpret_cast<const char*>(text), n);
                },
                [](void* t, const uint8_t* text, int len, int32_t* out, int cap) {
                    const auto* tk = static_cast<const ds41_tokenizer_t*>(t);
                    return static_cast<int>(tk->encode(tk->ctx, text, static_cast<size_t>(len), out, static_cast<size_t>(cap)));
                }}, copies);
        }
        r.c1_adapt_state.reset(engine->spec_k > 0 ? engine->spec_k : 5);
        r.margin_irls.reset(static_cast<uint32_t>(r.prompt.size()), /*warm_start=*/true);
        r.spec_state.reset(
            engine->prop_cal_cfg,
            engine->batch_invariant_exact && engine->tage_ras_cfg.enabled,
            engine->tage_ras_cfg,
            engine->oco_gumbel_cfg,
            engine->hfd_think_guard_cfg,
            engine->static_spec_cost,
            engine->c1_tree_cost_v2.for_step(-1.0, 1, 1, r.params.temperature <= 0.0f));
        r.propcal_p19c.reset(engine->propcal_p19c_cfg);
        r.sam_cal_p19c.reset();
        if (resumed_parked) {
            r.prefill_done = resume_plan.replay_start;
            r.next_pos = resume_plan.replay_start;
            r.resume_first_chunk = resume_plan.first_chunk;
            r.resume_force_class = resume_plan.force_prefill_class;
            r.micro_cont = resume_plan.micro;
            r.resume_no_park = resume_unsafe;
            r.exact_prefix_hit_pending_sample = false;
            r.prompt_ckpt_len = 0;
            r.prefix_kind = DS41_PREFIX_KIND_RESUME;
            r.prefix_reused = resume_plan.replay_start;
            if (resume_live) {
                // No share link: concurrent requests are not one conversation, and as one lineage
                // DS41_PREFIX_CHAIN_MAX would evict them once they park.
                r.live_donor_serial = inflight.serial;
            } else {
                r.share_link = {resume_donor, engine->parked_mgr.parked_serial(resume_donor),
                                ds41::prefix_resume::shared_prefix_tokens(resume_plan.keep_len)};
            }
        } else if (adopted_parked) {
            r.prefill_done = park_match.hit_len;
            r.next_pos = park_match.hit_len;
            r.exact_prefix_hit_pending_sample = park_match.exact_full_prompt;
            // Gate-approved continuation: the first chunk is sized so every chunk stays in the
            // full-chunk dispatch class (same mechanism as a resume's lead-in chunk).
            if (!park_match.exact_full_prompt && park_gate.allowed() && park_gate.first_chunk > 0) {
                r.resume_first_chunk = park_gate.first_chunk;
                r.resume_force_class = park_gate.force_prefill_class;
                r.micro_cont = park_gate.micro;
            }
            // A shared child holds no snapshot of its own: the donor keeps the checkpoint.
            r.prompt_ckpt_len = (!shared_parked && park_match.ckpt_id == 0) ? park_match.hit_len : 0;
            // Consuming exact hit on a certified resident prompt-end ckpt 1: keep zero-copy park if
            // this request also finishes on token #1, or promote to durable copied ckpt 0 before
            // decode step 1 mutates the slot (off the TTFT critical path).
            if (!shared_parked && park_match.exact_full_prompt && park_match.ckpt_id == 1 &&
                prefix_ok && (engine->prefix_park_enabled || prefix_digest_enabled()) &&
                ds41::runtime::ResidentSlotCheckpointMeta::should_copy_prompt_ckpt0(
                    static_cast<int32_t>(prompt_len), engine->parked_mgr.min_prefix_tokens())) {
                r.pending_prompt_ckpt = true;
            }
            if (shared_parked) {
                r.share_link = share_link_of_locked(engine, park_match.slot_id, park_match.hit_len);
                r.share_link.whole = engine->parked_mgr.branches() && park_match.exact_full_prompt;
            }
            r.prefix_kind = park_match.exact_full_prompt ? DS41_PREFIX_KIND_EXACT : DS41_PREFIX_KIND_CKPT;
            r.prefix_reused = park_match.hit_len;
            // DS41_PREFIX_CANCEL_PARK: copied snapshots the adoption kept (status quo before this
            // request). adopt_parked_slot_lockstep_locked already dropped resident ones and any
            // beyond hit_len, so these hold exactly [0, seq_len) of untouched state.
            if (static_cast<size_t>(slot_id) < engine->slot_checkpoints.size()) {
                for (int c = 0; c < 2 && c < ds41::ParkedSlotPrefixManager::kMaxStoredCheckpoints; ++c) {
                    const auto& ck = engine->slot_checkpoints[static_cast<size_t>(slot_id)][static_cast<size_t>(c)];
                    r.adopted_ckpt_len[c] = (ck.valid() && !ck.resident_in_place) ? ck.seq_len : 0;
                }
            }
            if (!engine->use_tp4_runtime) {
                for (int32_t i = 0; i < park_match.hit_len && static_cast<size_t>(i) < r.prompt.size(); ++i) {
                    const int32_t tok = r.prompt[static_cast<size_t>(i)];
                    r.kv.append_token(tok, static_cast<uint64_t>(tok) * 2654435761ULL);
                }
            }
        }
        if (has_vision) {
            r.has_vision = true;
            r.vis_embeds = std::move(vis_slab);
            r.vis_positions = std::move(vis_positions);
            r.images = img_marks;
            r.vision_no_park = !prefix_ok;
        }
        if (static_cast<size_t>(slot_id) < engine->slot_images.size()) {
            engine->slot_images[static_cast<size_t>(slot_id)] = std::move(img_marks);
        }
        if (has_vision || image_cap.reason != ds41::prefix_image::Cap::kNone) {
            size_t n_skip = 0u, n_cached = 0u, n_enc = 0u;
            for (size_t i = 0u; i < num_images; ++i) {
                n_skip += images[i].result == DS41_IMAGE_SKIPPED;
                n_cached += images[i].result == DS41_IMAGE_CACHED;
                n_enc += images[i].result == DS41_IMAGE_ENCODED;
            }
            std::fprintf(stderr,
                "[ds41_engine] prefix_images req=%llu images=%zu skipped=%zu cached=%zu encoded=%zu P=%zu reused=%d "
                "cap=%s lcp=%d cap_at=%d class_rule=%d\n",
                static_cast<unsigned long long>(params->request_id), num_images, n_skip, n_cached, n_enc,
                r.prompt.size(), r.prefix_reused, ds41::prefix_image::cap_name(image_cap.reason),
                image_cap_lcp, image_cap.reason != ds41::prefix_image::Cap::kNone ? image_cap.cap : 0,
                vis_class_matters ? 1 : 0);
        }
        // A held request is counted when it leaves the hold: only then is its reuse known.
        if (inflight_hold) hold_for_leader_locked(r, params->request_id, inflight);
        else if (!engine->prefix_split_enabled || r.prefix_kind != DS41_PREFIX_KIND_MISS) note_prefix_outcome_locked(engine, r);
        if (out_cached_tokens) {
            *out_cached_tokens = static_cast<uint32_t>(std::max(0, r.prefix_reused));
        }
        r.admitted_tp = std::chrono::steady_clock::now();
        if (r.split_key == 0ULL) engine->req_timing.invalidate(params->request_id);
        engine->reqs.emplace(params->request_id, std::move(r));
        engine->tp4_runtime.tp2_end_new_chat(); // an earlier prompt that is not finished has company now
        slot_guard.disarm();
        engine->metrics.active_slots = static_cast<uint32_t>(engine->reqs.size());
        return DS41_OK;
        } catch (const std::bad_alloc&) {
            // Only escalate to terminal fatal if rollback/sync itself faulted OR an unresolved
            // distributed broadcast from this submit has NOT completed collective sync!
            if (vis_sync_lost || engine->fatal_faulted || engine->terminal_fault || kv_vmm_is_faulted(engine)) {
                return DS41_ERR_INTERNAL;
            }
            if (engine->cluster.is_active() &&
                engine->cluster.ctrl_broadcast_epoch() != bcast_epoch_start &&
                engine->cluster.has_unsynced_broadcast()) {
                latch_kv_vmm_fatal_locked(engine, "submit threw std::bad_alloc during unsynced broadcast");
                abort_cluster_fatal_locked(engine);
                return DS41_ERR_INTERNAL;
            }
            return DS41_ERR_OOM_FLOOR;
        } catch (...) {
            if (vis_sync_lost || engine->fatal_faulted || engine->terminal_fault || kv_vmm_is_faulted(engine)) {
                return DS41_ERR_INTERNAL;
            }
            if (engine->cluster.is_active() &&
                engine->cluster.ctrl_broadcast_epoch() != bcast_epoch_start &&
                engine->cluster.has_unsynced_broadcast()) {
                latch_kv_vmm_fatal_locked(engine, "submit threw exception during unsynced broadcast");
                abort_cluster_fatal_locked(engine);
            }
            return DS41_ERR_INTERNAL;
        }
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

// ============================================================================
// DS41_PREFIX_SPLIT at admission (include/ds41_prefix_split.hpp)
// ============================================================================
// Before a text prompt is submitted: submit its shared beginning as an internal request if that is worth it. The real
// request then finds it as a running leader and holds. Whatever fails here leaves the real request as it is without the
// switch. Returns the id of the internal request, 0 if there is none.
static bool withdraw_shared_beginning(ds41_engine_t* engine, uint64_t id, bool idle);
static uint64_t submit_shared_beginning(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt,
    size_t prompt_len,
    const ds41_submit_opts_t* opts
) {
    namespace ps = ds41::prefix_split;
    if (!params || !prompt || prompt_len > static_cast<size_t>(ds41::kMaxCtx) ||
        !request_in_bounds(engine, params, opts, prompt_len, /*log=*/false)) { // the submit of the client reports it
        return 0u;
    }
    const int32_t P = static_cast<int32_t>(prompt_len);
    const int32_t min_len = ps::kCheckpointMinTokens;
    if (P <= min_len) return 0u;
    const bool engine_glp = engine->glp_file.enabled && !engine->glp_file.is_noop() && engine->glp_steered_layers > 0u;
    const auto glp = ds41::dual_glp::resolve_request_glp(opts ? opts->flags : 0u, engine->glp_file.enabled, engine_glp,
                                                          engine->cache_namespace_id);
    if (!glp.valid) return 0u;
    const uint64_t ns = glp.cache_namespace_id, salt = opts ? opts->cache_salt_hash : 0ULL;
    int32_t cut = 0;
    std::vector<uint64_t> drop; // internal requests that this prompt makes a loss
    ds41_req_params_t p = *params;
    {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine_has_terminal_fault(engine) || engine->cfg.rank != 0) return 0u;
        if (engine->reqs.count(params->request_id) != 0u || engine->pending_out.count(params->request_id) != 0u) return 0u;
        // The longest beginning shared with a cached or running prompt, and what this request can reuse without us.
        int32_t common = 0, reuse = 0;
        const auto disp = prefix_dispatch_thresholds(engine, glp.glp_active);
        for (const auto& c : engine->parked_mgr.lcp_candidates_in_namespace(prompt, prompt_len, min_len, ns, salt)) {
            const size_t s = static_cast<size_t>(c.slot_id);
            if (c.slot_id < 0 || s >= engine->slot_resume_prov.size()) continue;
            common = std::max(common, c.lcp);
            const auto& prov = engine->slot_resume_prov[s];
            for (const auto& e : engine->parked_mgr.parked(c.slot_id)->checkpoints) {
                if (e.seq_len <= c.lcp &&
                    ds41::prefix_resume::checkpoint_gate(
                        e.ckpt_id, e.seq_len, P, engine->max_prefill_chunk, prov, disp,
                        engine->prefix_micro_cont_enabled,
                        parked_ckpt1_is_prompt_end_locked(engine, c.slot_id, e.ckpt_id, e.seq_len)).allowed()) {
                    reuse = std::max(reuse, e.seq_len);
                }
            }
            ds41::prefix_resume::Inputs in{};
            in.lcp = c.lcp;
            in.prompt_len = P;
            in.donor_len = std::min<int32_t>(c.kv_tokens, engine->tp4_runtime.kv_pool().slot_seq_len(c.slot_id));
            in.chunk = engine->max_prefill_chunk;
            in.disp = disp;
            in.prov = prov;
            const auto plan = ds41::prefix_resume::plan_best(engine->prefix_resume_level, in);
            if (plan.found) reuse = std::max(reuse, plan.replay_start);
        }
        std::vector<uint64_t> donors; // prompts in prefill whose rows this one will be able to use
        for (const auto& [id, q] : engine->reqs) {
            if (q.cache_ns_id != ns || q.cache_salt_id != salt || q.cancelled || q.faulted()) continue;
            const int32_t n = ds41::prefix_resume::common_prefix_len(q.prompt.data(), q.prompt.size(), prompt, prompt_len);
            common = std::max(common, n);
            if (q.split_key == 0ULL && q.prefill_done < static_cast<int32_t>(q.prompt.size()) && ps::shares_running(n)) donors.push_back(id);
        }
        cut = ps::cut_point(prompt, P, common, min_len);
        const bool short_only = split_short_only_locked(engine);
        const auto leaders = split_leaders_locked(engine, ns, salt);
        const int lead = ps::pick_leader(leaders, prompt, P, reuse, min_len, short_only);
        // With this prompt in the queue the internal requests that have not begun may cost more than they save.
        ps::Line line = split_line_locked(engine, drop);
        ps::Line::Prompt mine;
        mine.cold.item = {params->request_id, P - reuse, P, 0, 0, UINT64_MAX, text_chunks(engine, 1u)};
        mine.cold.alone = reuse > 0;
        if (lead >= 0) {
            const auto& l = leaders[static_cast<size_t>(lead)];
            const auto at = std::find(drop.begin(), drop.end(), l.request_id);
            if (at != drop.end()) mine.beginning = static_cast<int>(at - drop.begin());
            else mine.cold.item.remaining_tokens = P - l.len;
        }
        line.prompts.push_back(mine);
        size_t keep = drop.size();
        for (; keep > 0u && !split_pays_locked(engine, line); --keep) line.drop_last_beginning();
        drop.erase(drop.begin(), drop.begin() + static_cast<std::ptrdiff_t>(keep));
        if (drop.empty()) {
            // With a leader, another internal request prefills such a beginning already: this one holds for it. A new one needs a
            // second slot, and other requests arrive while it runs.
            if (lead >= 0 || line.others_share || 2u * engine->reqs.size() + 2u > max_active_requests(engine) || !ps::worth(cut, P, reuse, min_len, short_only) ||
                !ps::continuation_allowed(cut, P, engine->max_prefill_chunk, disp)) {
                return 0u;
            }
            const auto waits = [&](uint64_t id) {
                if (id == params->request_id) return true;
                const ActiveReq& q = engine->reqs.at(id);
                return q.cache_ns_id == ns && q.cache_salt_id == salt && q.prompt.size() > static_cast<size_t>(cut) &&
                       std::equal(prompt, prompt + cut, q.prompt.begin()) && may_wait_for_beginning_locked(engine, id, q, cut);
            };
            if (prefix_inflight_active(engine) && !std::all_of(donors.begin(), donors.end(), waits)) return 0u;
            line.add_beginning(cut, reuse, waits);
            if (!split_pays_locked(engine, line)) return 0u;
            ds41::KvAdmissionBudget b;
            const auto* pool = &engine->tp4_runtime.kv_pool();
            reserve_active_kv_budget_locked(engine, pool, b);
            b.reserve(pool, -1, static_cast<uint64_t>(P), static_cast<uint64_t>(params->max_tokens));
            b.reserve(pool, -1, static_cast<uint64_t>(cut), 1ULL);
            if (b.tokens > static_cast<uint64_t>(pool->kv_pool_tokens())) return 0u;
            const uint64_t key = ps::key_of(prompt, cut, ns, salt);
            if (!engine->split_ledger.ask(key)) return 0u;
            engine->split_ledger.created(key);
            p.request_id = ps::kInternalIdBase | (++engine->split_id_clock & 0xFFFFFFFFFFFFULL);
        }
    }
    if (!drop.empty()) { // the prompts that wait for them run cold, and together where they can
        for (const uint64_t id : drop) withdraw_shared_beginning(engine, id, /*idle=*/false);
        std::fprintf(stderr, "[ds41_engine] prefix_split req=%llu P=%d: %zu shared beginnings given up, cold is faster\n",
                     static_cast<unsigned long long>(params->request_id), P, drop.size());
        return 0u;
    }
    p.max_tokens = 1;
    p.temperature = 0.0f;
    p.top_p = 1.0f;
    p.top_k = 0;
    ds41_submit_opts_t o{};
    o.cache_salt_hash = salt;
    o.flags = opts ? opts->flags : 0u;
    const ds41_status_t st = ds41_engine_submit_internal(engine, &p, prompt, static_cast<size_t>(cut), nullptr, 0u, &o, nullptr);
    std::fprintf(stderr, "[ds41_engine] prefix_split req=%llu P=%d: shared beginning of %d tokens, rc=%d\n",
                 static_cast<unsigned long long>(params->request_id), P, cut, static_cast<int>(st));
    if (st != DS41_OK) return 0u;
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        hold_queued_prompts_locked(engine, p.request_id);
    } catch (...) {} // they run cold, as they would have
    return p.request_id;
}

// An internal request must not cost a client its place. Takes one out of the engine, like a cancel does; requests that waited
// for it prefill cold. `idle`: only if nobody waits for it. Returns true if a second submit can have another result.
static bool withdraw_shared_beginning(ds41_engine_t* engine, uint64_t id, bool idle) {
    std::lock_guard<std::mutex> lk(engine->mu);
    if (engine_has_terminal_fault(engine)) return false;
    const auto it = engine->reqs.find(id);
    if (it == engine->reqs.end() || it->second.split_key == 0ULL || engine->slice.suspended_part(id) != nullptr) return false;
    if (idle && split_awaited_locked(engine, it->second.admit_serial)) return false;
    const uint64_t serial = it->second.admit_serial;
    engine->split_ledger.forget(it->second.split_key);
    it->second.cancelled = true;
    bool ok = false; // an exception may leave the ranks apart, so it ends like any other failure
    try {
        ok = (!engine->cluster.has_pending_truncate() || engine->cluster.flush_pending_truncate()) &&
             finish_request_tp4_locked(engine, id) == DS41_OK;
        if (ok) release_split_holds_locked(engine, serial);
    } catch (...) {}
    if (!ok) {
        if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "prefix_split withdraw failed");
        abort_cluster_fatal_locked(engine);
        return true; // the second submit reports it
    }
    refresh_slot_metrics_locked(engine);
    return true;
}

// The internal request that a refused client can do without first: one that nobody waits for, then the newest. 0 if there is
// none, or if the client would not fit without them either. A suspended chunk still owns its slot, so that one stays.
static uint64_t shared_beginning_to_withdraw(ds41_engine_t* engine, const ds41_req_params_t* params, size_t prompt_len, bool images) {
    std::lock_guard<std::mutex> lk(engine->mu);
    if (engine_has_terminal_fault(engine) || !params) return 0u;
    if (prompt_len + static_cast<uint64_t>(std::max(0, params->max_tokens)) >
        static_cast<uint64_t>(engine->tp4_runtime.kv_pool().kv_pool_tokens())) return 0u;
    // It is the image encoder that is busy.
    if (images && engine->reqs.size() < max_active_requests(engine) && vision_open_job_id_locked(engine) != 0u) return 0u;
    uint64_t best = 0u, best_serial = 0u;
    bool best_awaited = false;
    for (const auto& [id, q] : engine->reqs) {
        if (q.split_key == 0ULL || engine->slice.suspended_part(id) != nullptr) continue;
        const bool awaited = split_awaited_locked(engine, q.admit_serial);
        if (best == 0u || (best_awaited && !awaited) || (best_awaited == awaited && q.admit_serial > best_serial)) {
            best = id;
            best_serial = q.admit_serial;
            best_awaited = awaited;
        }
    }
    return best;
}

// Every submit of a client goes through here. With the switch off it is the plain call. `make_helper` submits the internal
// request that the client asks for, if any, and returns its id or 0. Nothing happens to it outside of submit_beside().
static ds41_status_t submit_for_client(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    size_t prompt_len,
    bool images,
    const std::function<uint64_t()>& make_helper,
    const std::function<ds41_status_t()>& submit
) {
    if (!engine || !engine->prefix_split_enabled) return submit();
    if (params && ds41::prefix_split::is_internal(params->request_id)) return DS41_ERR_INVALID_ARG;
    return ds41::prefix_split::submit_beside(
        make_helper, DS41_OK, DS41_ERR_ADMISSION, DS41_ERR_OOM_FLOOR, submit,
        [&](uint64_t id, bool idle) { return withdraw_shared_beginning(engine, id, idle); },
        [&] { return shared_beginning_to_withdraw(engine, params, prompt_len, images); });
}

static ds41_status_t submit_text(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const ds41_submit_opts_t* opts,
    uint32_t* out_cached_tokens
) {
    const auto make_helper = [&] { return submit_shared_beginning(engine, params, prompt_tokens, prompt_len, opts); };
    return submit_for_client(engine, params, prompt_len, /*images=*/false, make_helper, [&] {
        return ds41_engine_submit_internal(engine, params, prompt_tokens, prompt_len, nullptr, 0u, opts, out_cached_tokens);
    });
}

ds41_status_t ds41_engine_submit(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len
) {
    try {
        return submit_text(engine, params, prompt_tokens, prompt_len, nullptr, nullptr);
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_submit_ex(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const ds41_submit_opts_t* opts,
    uint32_t* out_cached_tokens
) {
    try {
        return submit_text(engine, params, prompt_tokens, prompt_len, opts, out_cached_tokens);
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

// Non-blocking fatal distributed transport notification under `engine->mu`:
// immediately latches terminal flags, poisons the GPU ring, and closes TCP control sockets so
// peers observe immediate EOF/reset and the caller (e.g. ds41-serve) can publish `/health -> 503`
// and wake all queued waiters BEFORE potentially blocking Engram thread joins or CUDA stream syncs
// run inside ds41_engine_abort_all() / ds41_engine_destroy()!
// Notes when the engine had nothing more to do. Made and destroyed under engine->mu. A call without `work` changes nothing.
struct WorkEnded {
    ds41_engine_t* engine;
    bool           work = true;
    ~WorkEnded() { if (work) engine->work_ended_ns = ds41::tp2::steady_now_ns(); }
};

static void abort_cluster_transport_locked(ds41_engine_t* engine) noexcept {
    if (!engine) return;
    engine->fatal_faulted = true;
    engine->terminal_fault = true;
    engine->engram_store.request_cancel_nonblocking();
    if (engine->kv_vmm_enabled) {
        latch_kv_vmm_fatal_locked(engine, "abort_cluster_transport");
    }
    if (engine->cluster.is_active()) {
        engine->cluster.abort_after_vision_fault();
    }
    if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized() &&
        (engine->tp4_runtime.async_ckpt_faulted() ||
         engine->tp4_runtime.kv_pool().gpu_sync_lost() ||
         nvme_kv_gpu_sync_lost(engine->nvme_kv))) {
        engine->tp4_runtime.mark_teardown_quarantined();
    }
}

ds41_status_t ds41_engine_prompt_logprobs(
    ds41_engine_t* engine,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    float* out_logprobs,
    int32_t* out_next_token_id,
    float* out_next_logprob
) {
    return ds41_engine_prompt_logprobs_ex(
        engine, prompt_tokens, prompt_len, nullptr, out_logprobs,
        out_next_token_id, out_next_logprob, nullptr, nullptr);
}

ds41_status_t ds41_engine_prompt_logprobs_cancellable(
    ds41_engine_t* engine,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    float* out_logprobs,
    int32_t* out_next_token_id,
    float* out_next_logprob,
    ds41_cancel_check_fn should_cancel,
    void* cancel_user
) {
    return ds41_engine_prompt_logprobs_ex(
        engine, prompt_tokens, prompt_len, nullptr, out_logprobs,
        out_next_token_id, out_next_logprob, should_cancel, cancel_user);
}

ds41_status_t ds41_engine_prompt_logprobs_ex(
    ds41_engine_t* engine,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const ds41_submit_opts_t* opts,
    float* out_logprobs,
    int32_t* out_next_token_id,
    float* out_next_logprob,
    ds41_cancel_check_fn should_cancel,
    void* cancel_user
) {
    if (!engine || !prompt_tokens || prompt_len == 0u || !out_logprobs) {
        return DS41_ERR_INVALID_ARG;
    }
    if (opts) {
        if (opts->ignore_eos > 1u) return DS41_ERR_INVALID_ARG;
        if (opts->vision_host_mib > 1024u) return DS41_ERR_INVALID_ARG;
    }
    const bool engine_glp_active =
        engine->glp_file.enabled && !engine->glp_file.is_noop() && engine->glp_steered_layers > 0u;
    const ds41::dual_glp::ResolvedRequestGlp req_glp = ds41::dual_glp::resolve_request_glp(
        opts ? opts->flags : 0u, engine->glp_file.enabled, engine_glp_active, engine->cache_namespace_id);
    if (!req_glp.valid) {
        return DS41_ERR_INVALID_ARG;
    }
    const bool lp_glp_active = req_glp.glp_active;
    if (engine->cfg.rank != 0 && engine->cluster.is_active()) {
        return DS41_ERR_INVALID_ARG;
    }
    const bool want_next = (out_next_token_id != nullptr || out_next_logprob != nullptr);
    const uint64_t max_model_len = engine->cfg.max_model_len
        ? static_cast<uint64_t>(engine->cfg.max_model_len)
        : static_cast<uint64_t>(ds41::kMaxCtx);
    const uint64_t limit_len = want_next ? (max_model_len > 0u ? max_model_len - 1u : 0u) : max_model_len;
    if (prompt_len > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        static_cast<uint64_t>(prompt_len) > limit_len) {
        return DS41_ERR_INVALID_ARG;
    }
    if (!ds41::first_token::validate_prompt_tokens(prompt_tokens, prompt_len, ds41::kVocabSize)) {
        return DS41_ERR_INVALID_ARG;
    }
    // Outer exception boundary protects against std::mutex::lock() throwing across C ABI;
    // inner try/catch keeps engine->mu continuously held through fatal transport teardown.
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        const WorkEnded work_ended{engine};
        bool distributed_started = false;
        try {
            if (engine->fatal_faulted || engine->terminal_fault || kv_vmm_is_faulted(engine) ||
                (engine->kv_vmm_enabled && engine->cluster.is_active() && !engine->cluster.is_healthy())) {
                if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "prompt_logprobs on faulted engine/mesh");
                return DS41_ERR_INTERNAL;
            }
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized() ||
                !engine->engram_store.is_exact_ready() ||
                !engine->tp4_runtime.has_full_model_for_exact_logprobs()) {
                // Never return synthetic, partial-model, or legacy-Engram logprobs from production.
                return DS41_ERR_NOT_FOUND;
            }
            // Do not starve active generation streams or clobber a suspended prefill slice.
            if (!engine->reqs.empty() || engine->slice.active()) {
                return DS41_ERR_ADMISSION;
            }
            if (should_cancel && should_cancel(cancel_user) != 0) {
                return DS41_ERR_CANCELLED;
            }

            // All-rank exact-model + exact-Engram readiness vote BEFORE any 1-token shortcut,
            // cache eviction, or slot mutation so an ineligible worker rejects cleanly with
            // DS41_ERR_NOT_FOUND and zero cache side effects.
            {
                bool all_exact_model = false;
                if (!verify_exact_model_lockstep_locked(engine, &all_exact_model)) {
                    abort_cluster_transport_locked(engine);
                    return DS41_ERR_INTERNAL;
                }
                if (!all_exact_model) {
                    return DS41_ERR_NOT_FOUND;
                }
            }

            if (prompt_len == 1u && !want_next) {
                out_logprobs[0] = std::numeric_limits<float>::quiet_NaN();
                return DS41_OK;
            }

            const auto* pool = &engine->tp4_runtime.kv_pool();
            const uint64_t kv_pool_tokens = static_cast<uint64_t>(pool->kv_pool_tokens());
            ds41::KvAdmissionBudget budget;
            budget.reserve(pool, -1, static_cast<uint64_t>(prompt_len), want_next ? 1ULL : 0ULL);
            if (budget.tokens > kv_pool_tokens) return DS41_ERR_ADMISSION;

            // Match plan_interleaved_prefill() short/long chunk geometry (0-ULP alignment).
            const int32_t raw_chunk = std::clamp<int32_t>(engine->max_prefill_chunk, 1, ds41::runtime::kMaxPrefillChunk);
            const bool prompt_is_short =
                (prompt_len <= static_cast<size_t>(ds41::prefill_short_prompt_threshold(engine->batch_prefill_enabled)));
            const int32_t max_chunk = ds41::effective_prefill_chunk_cap(raw_chunk, prompt_is_short);

            // Preallocate all host scratch BEFORE any distributed broadcast or eviction so an OOM
            // here returns DS41_ERR_OOM_FLOOR cleanly with zero cluster side effects.
            std::vector<int32_t> slot_ids;
            std::vector<int32_t> token_ids;
            std::vector<int32_t> positions;
            std::vector<int32_t> target_ids;
            std::vector<float> chunk_lps;
            slot_ids.reserve(static_cast<size_t>(max_chunk));
            token_ids.reserve(static_cast<size_t>(max_chunk));
            positions.reserve(static_cast<size_t>(max_chunk));
            target_ids.reserve(static_cast<size_t>(max_chunk));
            chunk_lps.reserve(static_cast<size_t>(max_chunk));

            // From this point on, distributed state may be mutated; any fatal error or std::bad_alloc
            // latches fatal_faulted, stops Engram prefetch threads, and tears down cluster transport
            // under engine->mu so workers unblock immediately without racing active transport users.
            distributed_started = true;
            auto fail_fatal = [&]() noexcept -> ds41_status_t {
                if (distributed_started) {
                    abort_cluster_transport_locked(engine);
                }
                return DS41_ERR_INTERNAL;
            };

            if (engine->nvme_kv) engine->nvme_kv->writer.note_activity();
            if (!flush_pending_async_checkpoint_locked(engine)) return fail_fatal();
            if (engine->cluster.is_active() && engine->cluster.has_pending_truncate()) {
                if (!engine->cluster.flush_pending_truncate()) return fail_fatal();
            }

            // Logical KV token budget + explicit VMM mapped-page admission before forwarding.
            for (;;) {
                if (!budget.fits(pool, kv_pool_tokens, engine->parked_mgr.total_parked_kv_tokens())) {
                    const int32_t victim = engine->parked_mgr.select_lru_evict_slot(-1);
                    if (victim < 0) return DS41_ERR_ADMISSION;
                    if (!evict_parked_slot_verified_lockstep_locked(engine, victim)) return fail_fatal();
                    continue;
                }
                if (engine->kv_vmm_enabled) {
                    bool vmm_fatal = false;
                    if (!ensure_kv_vmm_pages_lockstep_locked(
                            engine, budget.pages, ds41::kv_vmm::kForkReservePages,
                            /*keep_slot=*/-1, /*allow_evict=*/false, &vmm_fatal)) {
                        if (vmm_fatal) return fail_fatal();
                        const int32_t victim = engine->parked_mgr.select_lru_evict_slot(-1);
                        if (victim >= 0) {
                            if (!evict_parked_slot_verified_lockstep_locked(engine, victim)) return fail_fatal();
                            continue;
                        }
                        return DS41_ERR_OOM_FLOOR;
                    }
                }
                break;
            }

            int32_t slot_id = alloc_slot_locked(engine);
            if (slot_id < 0 && engine->parked_mgr.parked_count() > 0u) {
                const int32_t victim = engine->parked_mgr.select_lru_evict_slot(-1);
                if (victim >= 0) {
                    if (!evict_parked_slot_verified_lockstep_locked(engine, victim)) return fail_fatal();
                    slot_id = alloc_slot_locked(engine);
                }
            }
            if (slot_id < 0) return DS41_ERR_ADMISSION;

            if (!reset_slot_verified_lockstep_locked(engine, slot_id)) {
                return fail_fatal();
            }
            if (static_cast<size_t>(slot_id) < engine->slot_in_use.size()) {
                engine->slot_in_use[static_cast<size_t>(slot_id)] = 1u;
            }
            if (static_cast<size_t>(slot_id) < engine->slot_history.size()) {
                engine->slot_history[static_cast<size_t>(slot_id)].reserve(prompt_len);
            }

            out_logprobs[0] = std::numeric_limits<float>::quiet_NaN();
            int32_t last_tok = 0;
            float last_lp = std::numeric_limits<float>::quiet_NaN();
            bool numerical_fault = false;
            bool cancelled = false;

            ds41::runtime::Ds41Tp4Runtime::StepGlpGuard lp_glp_guard(&engine->tp4_runtime, lp_glp_active);
            const uint32_t lp_glp_fwd_flag =
                (engine->tp4_runtime.glp_loaded_active() && !lp_glp_active) ? kFwdFlagGlpDisable : 0u;
            for (size_t pos = 0u; pos < prompt_len; ) {
                if (should_cancel && should_cancel(cancel_user) != 0) {
                    cancelled = true;
                    break;
                }
                const int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_chunk), prompt_len - pos));
                const bool is_last_chunk = (pos + static_cast<size_t>(chunk) == prompt_len);
                const bool sample_last = is_last_chunk && want_next;
                const bool score_last_row = !is_last_chunk || sample_last;
                slot_ids.assign(static_cast<size_t>(chunk), slot_id);
                token_ids.assign(prompt_tokens + pos, prompt_tokens + pos + static_cast<size_t>(chunk));
                positions.resize(static_cast<size_t>(chunk));
                for (int i = 0; i < chunk; ++i) {
                    positions[static_cast<size_t>(i)] = static_cast<int32_t>(pos) + i;
                }

                record_slot_history_locked(engine, slot_ids.data(), token_ids.data(), positions.data(), chunk);
                const int pf_pp_ma = (engine->tp4_runtime.split_prefill_ok() && engine->cluster.is_active() &&
                    engine->cluster.sp_prefill_enabled() && chunk >= 64)
                    ? ExternalEngramStore::prefetch_split(
                        chunk, chunk < engine->tp4_runtime.pingpong_min_rows_noced(),
                        static_cast<int>(engine->cfg.world_size)) : 0;
                if (!engine->engram_store.resume_parked_lookahead(slot_ids[0], positions[0], chunk)) {
                    return fail_fatal();
                }

                // Inner scope signals non-blocking cancellation on fatal forward/exception exits so
                // fail_fatal() immediately poisons transport and returns DS41_ERR_INTERNAL to Rust
                // BEFORE any background Engram thread drain (deferred to ordered destroy()).
                bool forward_ok = true;
                bool workers_entered_forward = false;
                {
                    engine->engram_store.start_prefetch_for_batch(
                        slot_ids.data(), token_ids.data(), positions.data(), chunk, pf_pp_ma > 0, pf_pp_ma);
                    ExternalEngramStore::PrefetchScopeGuard pf_guard{&engine->engram_store};
                    pf_guard.enable_nonblocking_abort();

                    // flags = 4u (skip_lm_head), prompt_total_len = 0u (disable CED so ALL chunk rows reach final layer intact!).
                    // Passing sample_params = nullptr omits wire_sp transfer & decode because LM head/sampling are skipped.
                    if (engine->cluster.is_active()) {
                        if (!engine->cluster.broadcast_forward(
                                slot_ids.data(), token_ids.data(), positions.data(), nullptr, chunk,
                                /*flags=*/4u | lp_glp_fwd_flag, /*prompt_total_len=*/0u)) {
                            forward_ok = false;
                        } else {
                            workers_entered_forward = true;
                        }
                    }
                    if (forward_ok) {
                        nvme_kv_sync_offload_decode_pause_locked(engine, /*in_decode_step=*/false);
                        ds41::runtime::ForwardOutput fout{};
                        fout.skip_lm_head = true;
                        std::string ferr;
                        engine->tp4_runtime.tp2_set_lone_request(false, 0u); // it is no conversation
                        if (!engine->tp4_runtime.forward_tokens(
                                slot_ids.data(), token_ids.data(), positions.data(), chunk,
                                nullptr, &fout, nullptr, nullptr, &ferr, /*prompt_total_len=*/0u)) {
                            std::fprintf(stderr, "[ds41_engine] prompt_logprobs forward_tokens failed: %s\n", ferr.c_str());
                            forward_ok = false;
                        }
                    }
                    if (!engine->cluster.is_active() || workers_entered_forward) {
                        const bool tp2_vote_ok = nvme_offload_fault_vote_locked(engine, forward_ok);
                        forward_ok = forward_ok && tp2_vote_ok;
                    }
                    if (forward_ok) {
                        pf_guard.mark_success_preserve_lookahead();
                    }
                }
                if (!forward_ok) {
                    return fail_fatal();
                }
                engine->cluster.note_collective_sync();

                target_ids.resize(static_cast<size_t>(chunk));
                for (int i = 0; i < chunk; ++i) {
                    const size_t next_idx = pos + static_cast<size_t>(i) + 1u;
                    target_ids[static_cast<size_t>(i)] = (next_idx < prompt_len) ? prompt_tokens[next_idx] : 0;
                }
                chunk_lps.resize(static_cast<size_t>(chunk));
                if (engine->cluster.is_active()) {
                    if (!engine->cluster.broadcast_prompt_logprobs(
                            slot_id, target_ids.data(), chunk, sample_last, score_last_row) ||
                        !late_command_vote_locked(engine)) {
                        return fail_fatal();
                    }
                }
                bool chunk_fault = false;
                std::string lperr;
                if (!engine->tp4_runtime.compute_chunk_prompt_logprobs(
                        slot_id, target_ids.data(), chunk, chunk_lps.data(), sample_last, score_last_row,
                        sample_last ? &last_tok : nullptr,
                        sample_last ? &last_lp : nullptr,
                        &chunk_fault, &lperr)) {
                    std::fprintf(stderr, "[ds41_engine] compute_chunk_prompt_logprobs failed: %s\n", lperr.c_str());
                    return fail_fatal();
                }
                engine->cluster.note_collective_sync();
                if (chunk_fault) {
                    std::fprintf(stderr, "[ds41_engine] prompt_logprobs rank-agreed numerical fault on slot=%d\n", slot_id);
                    numerical_fault = true;
                    break;
                }

                for (int i = 0; i < chunk; ++i) {
                    const size_t next_idx = pos + static_cast<size_t>(i) + 1u;
                    if (next_idx < prompt_len) {
                        out_logprobs[next_idx] = chunk_lps[static_cast<size_t>(i)];
                    }
                }
                pos += static_cast<size_t>(chunk);
            }

            // Explicit all-rank verified lockstep cleanup before reporting any non-fatal status.
            // If any rank fails to reset the slot, slot_in_use[slot_id] stays quarantined (1u) and
            // we tear down transport + return DS41_ERR_INTERNAL so the caller faults and quiesces.
            if (!reset_slot_verified_lockstep_locked(engine, slot_id)) {
                return fail_fatal();
            }
            if (cancelled) {
                return DS41_ERR_CANCELLED;
            }
            if (numerical_fault) {
                return DS41_ERR_NUMERICAL_FAULT;
            }
            if (out_next_token_id) *out_next_token_id = last_tok;
            if (out_next_token_id) ++engine->metrics.emitted_tokens_total;
            if (out_next_logprob) *out_next_logprob = last_lp;
            return DS41_OK;
        } catch (const std::bad_alloc&) {
            if (distributed_started) {
                abort_cluster_transport_locked(engine);
                return DS41_ERR_INTERNAL;
            }
            return DS41_ERR_OOM_FLOOR;
        } catch (...) {
            if (distributed_started) {
                abort_cluster_transport_locked(engine);
            }
            return DS41_ERR_INTERNAL;
        }
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_submit_vl(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const ds41_image_input_t* images,
    size_t num_images
) {
    try {
        if (num_images == 0u) {
            return ds41_engine_submit(engine, params, prompt_tokens, prompt_len);
        }
        if (!images) return DS41_ERR_INVALID_ARG;
        // No source identity on this entry point: the images never match a cached prefix.
        std::vector<ds41_image_ref_t> refs(num_images);
        for (size_t i = 0u; i < num_images; ++i) {
            if (!images[i].patches_f32) return DS41_ERR_INVALID_ARG;
            refs[i] = ds41_image_ref_t{};
            refs[i].patches_f32 = images[i].patches_f32;
            refs[i].n_vit_h = images[i].n_vit_h;
            refs[i].n_vit_w = images[i].n_vit_w;
            refs[i].n_llm_h = images[i].n_llm_h;
            refs[i].n_llm_w = images[i].n_llm_w;
            refs[i].span_start = images[i].span_start;
            refs[i].span_len = images[i].span_len;
        }
        return submit_for_client(engine, params, prompt_len, /*images=*/true, [] { return uint64_t{0}; }, [&] {
            return ds41_engine_submit_internal(engine, params, prompt_tokens, prompt_len, refs.data(), num_images);
        });
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_submit_images(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    ds41_image_ref_t* images,
    size_t num_images
) {
    return ds41_engine_submit_images_ex(
        engine, params, prompt_tokens, prompt_len, images, num_images, nullptr, nullptr);
}

// If an image (on one and two ranks with the vision encoder, which is loaded on demand) did not fit next to parked prompts
// and nothing is running, drop as many of them as it takes and try again. A long request maps so much context memory itself
// that the image does not fit after that. Then room for both is made.
static ds41_status_t submit_images_make_room(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    ds41_image_ref_t* images,
    size_t num_images,
    const ds41_submit_opts_t* opts,
    uint32_t* out_cached_tokens
) {
    uint64_t refused_need_mib = 0u;
    bool refused_remote_rank1 = false;
    const auto submit = [&] {
        refused_need_mib = 0u;
        refused_remote_rank1 = false;
        return ds41_engine_submit_internal(
            engine, params, prompt_tokens, prompt_len, images, num_images, opts,
            out_cached_tokens, &refused_need_mib, &refused_remote_rank1);
    };
    if (!engine || !params) return submit();
    // A submit that asks for images puts its prefix on the list.
    const auto no_longer_waiting = [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->vision_waiting_prefixes.drop(params->request_id);
    };
    const auto make_room = [&](uint64_t own_tokens) {
        std::lock_guard<std::mutex> lk(engine->mu);
        const uint64_t need_mib = std::exchange(refused_need_mib, 0u);
        const bool allow_local_trim = !std::exchange(refused_remote_rank1, false);
        if (need_mib == 0u || engine_has_terminal_fault(engine)) return DS41_ERR_OOM_FLOOR;
        const auto room = make_room_for_vision_locked(engine, need_mib, own_tokens, allow_local_trim);
        if (room == ds41::kv_vmm::MakeRoom::kFatal) {
            if (engine->cluster.is_active()) abort_cluster_fatal_locked(engine);
            return DS41_ERR_INTERNAL;
        }
        return room == ds41::kv_vmm::MakeRoom::kEnough ? DS41_OK : DS41_ERR_OOM_FLOOR;
    };
    no_longer_waiting();
    ds41_status_t st = submit();
    for (int round = 0; st == DS41_ERR_OOM_FLOOR && round < 2; ++round) {
        st = make_room(round == 0 ? 0u : ds41::kv_vmm::vmm_physical_target_end(
            prompt_len, static_cast<uint64_t>(std::max(params->max_tokens, 0))));
        if (st != DS41_OK) break;
        st = submit();
    }
    if (st != DS41_ERR_IMAGE_DATA) no_longer_waiting();
    return st;
}

ds41_status_t ds41_engine_submit_images_ex(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    ds41_image_ref_t* images,
    size_t num_images,
    const ds41_submit_opts_t* opts,
    uint32_t* out_cached_tokens
) {
    try {
        if (num_images == 0u) {
            return ds41_engine_submit_ex(engine, params, prompt_tokens, prompt_len, opts, out_cached_tokens);
        }
        if (!images) return DS41_ERR_INVALID_ARG;
        return submit_for_client(engine, params, prompt_len, /*images=*/true, [] { return uint64_t{0}; }, [&] {
            return submit_images_make_room(
                engine, params, prompt_tokens, prompt_len, images, num_images, opts, out_cached_tokens);
        });
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_vision_begin(ds41_engine_t* engine, const ds41_vision_job_req_t* req, uint64_t* out_job) {
    if (!engine || !req || !out_job) return DS41_ERR_INVALID_ARG;
    *out_job = 0u;
    if (!req->patches_f32 || req->reserved != 0u) return DS41_ERR_INVALID_ARG;
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine_has_terminal_fault(engine)) return DS41_ERR_INTERNAL;
        if (!engine->vision_async_enabled || engine->cfg.rank != 0 ||
            (!engine->vision_rank1_owner && !engine->vision_encoder.is_ready() && !engine->vision_offload_lazy)) {
            return DS41_ERR_INVALID_ARG;
        }
        ds41::vision_job::Request q{};
        std::memcpy(q.source.data(), req->source_id, q.source.size());
        q.n_vit_h = req->n_vit_h;
        q.n_vit_w = req->n_vit_w;
        q.deadline_ms = req->deadline_ms;
        ds41::vision_job::MemoryView mem = vision_memory_view(engine);
        const ds41::vision::VisionGrid1214 vgrid{q.n_vit_h, q.n_vit_w};
        const size_t encoder_mib = vgrid.valid() ? vision_encoder_need_mib(engine, vgrid) : 0u;
        auto room = ds41::kv_vmm::MakeRoom::kShort;
        const ds41_status_t st = engine->vision_jobs.begin(
            q, mem, ds41::vision_job::Clock::now(),
            [&](uint16_t* dst, size_t n) { // as the first step of the encoder, see DS41_VISION_DP
                for (size_t i = 0u; i < n; ++i) dst[i] = ds41::vision::cpu_ref::f32_to_bf16_rn(req->patches_f32[i]);
            },
            *out_job, encoder_mib,
            [&](uint64_t need_mib) { // drops parked prompts, as submit_images_make_room does
                room = make_room_for_vision_locked(engine, need_mib, 0u);
                if (room == ds41::kv_vmm::MakeRoom::kFatal) return ds41::vision_job::MemoryView{}; // no job on a lost engine
                return mem = vision_memory_view(engine);
            });
        if (room == ds41::kv_vmm::MakeRoom::kFatal) {
            if (engine->cluster.is_active()) abort_cluster_fatal_locked(engine);
            return DS41_ERR_INTERNAL;
        }
        if (st == DS41_ERR_OOM_FLOOR) {
            std::fprintf(stderr, "[ds41_engine] vision job rejected: grid=%ux%u needs %zu MiB and %zu MiB for the encoder, "
                         "MemAvailable=%llu MiB, floor=%llu MiB\n",
                         q.n_vit_h, q.n_vit_w, (ds41::vision_job::job_bytes(q.n_vit_h, q.n_vit_w) + 1048575u) >> 20, encoder_mib,
                         static_cast<unsigned long long>(mem.avail_mib), static_cast<unsigned long long>(mem.floor_mib));
        }
        return st;
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_vision_poll(
    ds41_engine_t* engine,
    uint64_t job,
    uint16_t* features_out,
    size_t features_elems,
    ds41_vision_job_status_t* out_status
) {
    if (!engine || !out_status) return DS41_ERR_INVALID_ARG;
    *out_status = ds41_vision_job_status_t{};
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine_has_terminal_fault(engine)) return DS41_ERR_INTERNAL;
        const ds41::vision_job::Job* j = engine->vision_jobs.find(job);
        if (!j) return DS41_ERR_NOT_FOUND;
        return ds41::vision_job::read_job(*j, features_out, features_elems, *out_status);
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_vision_cancel(ds41_engine_t* engine, uint64_t job) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine_has_terminal_fault(engine)) return DS41_ERR_INTERNAL;
        ds41::vision_job::Job* j = engine->vision_jobs.find(job);
        if (!j) return DS41_ERR_NOT_FOUND;
        // Every slice ends with a stream sync, so nothing of the job runs between two engine calls. If that ever
        // changes, wait here: the buffers go away below.
        if (j->gpu_busy) {
            if (cudaStreamSynchronize(engine->tp4_runtime.stream()) != cudaSuccess) {
                quarantine_vision_jobs_locked(engine, "vision_cancel stream synchronization failed");
                abort_cluster_fatal_locked(engine);
                return DS41_ERR_INTERNAL;
            }
            j->gpu_busy = false;
        }
        (void)engine->vision_jobs.release(job);
        if (!engine->vision_jobs.find(job)) {
            if (engine->vision_rank1_owner) {
                if (engine->vision_rank1_open_job == job && !cancel_rank1_vision_job_locked(engine, job)) {
                    quarantine_vision_jobs_locked(engine, "vision_cancel remote rank-1 cancel failed");
                    abort_cluster_fatal_locked(engine);
                    return DS41_ERR_INTERNAL;
                }
            } else if (engine->vision_encoder.open_job() == job) {
                engine->vision_encoder.drop_units();
            }
        }
        return DS41_OK;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_cancel(ds41_engine_t* engine, uint64_t request_id) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->terminal_fault || kv_vmm_is_faulted(engine) ||
            (engine->cluster.is_active() && !engine->cluster.is_healthy())) {
            latch_kv_vmm_fatal_locked(engine, "cancel on faulted engine/mesh");
            return DS41_ERR_INTERNAL;
        }
        auto it = engine->reqs.find(request_id);
        if (it == engine->reqs.end()) return DS41_ERR_NOT_FOUND;
        it->second.cancelled = true;
        it->second.sam_prompt.armed = false;
        it->second.pld_prompt.armed = false;
        it->second.copy_prompt.armed = false;
        it->second.pld_index.reset();
        it->second.edit_copy.reset();
        // Fail-closed explicit flush of any pending coalesced truncate on cancel!
        if (engine->cluster.is_active() && engine->cfg.rank == 0 && engine->cluster.has_pending_truncate()) {
            if (!engine->cluster.flush_pending_truncate()) {
                if (engine->kv_vmm_enabled) {
                    latch_kv_vmm_fatal_locked(engine, "cancel flush_pending_truncate failed");
                }
                abort_cluster_fatal_locked(engine);
                return DS41_ERR_INTERNAL;
            }
        }
        return DS41_OK;
    } catch (const std::bad_alloc&) {
        if (engine->kv_vmm_enabled && engine->cluster.is_active()) {
            std::lock_guard<std::mutex> lk(engine->mu);
            latch_kv_vmm_fatal_locked(engine, "cancel threw std::bad_alloc");
            return DS41_ERR_INTERNAL;
        }
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        if (engine->kv_vmm_enabled && engine->cluster.is_active()) {
            std::lock_guard<std::mutex> lk(engine->mu);
            latch_kv_vmm_fatal_locked(engine, "cancel threw exception");
        }
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_set_request_grammar(
    ds41_engine_t* engine,
    uint64_t request_id,
    const ds41_grammar_hooks_t* hooks
) {
    return ds41_engine_set_request_grammar_v2(engine, request_id, hooks, 0u, -1);
}

ds41_status_t ds41_engine_set_request_grammar_v2(
    ds41_engine_t* engine,
    uint64_t request_id,
    const ds41_grammar_hooks_t* hooks,
    uint32_t first_checked,
    int32_t last_token
) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (hooks != nullptr && (!engine->use_tp4_runtime || !engine->tp4_runtime.masked_draws_ready())) {
            std::fprintf(stderr, "[ds41_engine] JSON schema refused: does not go with DS41_BATCH_INVARIANT_EXACT=0 and "
                                 "DS41_TC_DECODE_GEMV=0\n");
            return DS41_ERR_INVALID_ARG;
        }
        auto it = engine->reqs.find(request_id);
        if (it == engine->reqs.end()) return DS41_ERR_NOT_FOUND;
        if (it->second.stepped || it->second.cancelled || it->second.faulted()) {
            return DS41_ERR_INVALID_ARG;
        }
        if (!it->second.grammar.install(hooks, first_checked, last_token)) {
            return DS41_ERR_INVALID_ARG;
        }
        return DS41_OK;
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_abort_all(ds41_engine_t* engine) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        // Unconsumed staged CMD_VISION_CHUNK (or orphaned vision tx flag without a parked slice)
        // must poison transport immediately. An already-parked, synchronized suspended vision
        // slice is retired cleanly by abandon_prefill_slice_locked() with checked GPU fences.
        if (engine->worker_staged_vis_seq != 0u ||
            (engine->slice.has_vision_roce_tx && !engine->slice.active())) {
            engine->cluster.abort_after_vision_fault();
            engine->slice.has_vision_roce_tx = false;
            engine->slice.vision_tx_is_roce = false;
            engine->worker_staged_vis_seq = 0u;
            engine->worker_staged_vis_is_roce = false;
        }
        bool ckpt_cancel_ok = true;
        if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized() &&
            engine->tp4_runtime.has_pending_async_checkpoint()) {
            ckpt_cancel_ok = engine->tp4_runtime.cancel_pending_async_checkpoint(-1);
        }
        abandon_prefill_slice_locked(engine);
        // First: a running spill reads the slots and their fault words.
        nvme_kv_cancel_slot(engine->nvme_kv, -1);
        bool sync_ok = ckpt_cancel_ok &&
                       !nvme_kv_gpu_sync_lost(engine->nvme_kv) &&
                       !engine->tp4_runtime.teardown_quarantined() &&
                       !engine->tp4_runtime.kv_pool().gpu_sync_lost() &&
                       !engine->tp4_runtime.async_ckpt_faulted();
        if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
            if (sync_ok && cudaDeviceSynchronize() != cudaSuccess) {
                sync_ok = false;
            }
            if (!sync_ok) {
                engine->tp4_runtime.mark_teardown_quarantined();
                latch_kv_vmm_fatal_locked(engine, "abort_all unresolved GPU synchronization");
                if (engine->nvme_kv && engine->nvme_kv->gpu_sync_lost) {
                    engine->nvme_kv->gpu_sync_lost->store(true, std::memory_order_release);
                    engine->nvme_kv->writer.mark_gpu_faulted();
                }
            }
            engine->tp4_runtime.set_next_vision_inject(nullptr);
            if (sync_ok) {
                // Slots are freed below without a reset, which would clear these.
                for (int s = 0; s < static_cast<int>(engine->cfg.max_slots); ++s) engine->tp4_runtime.clear_slot_state_fault(s);
                engine->tp4_runtime.set_next_vision_class(false);
            }
        }
        if (!sync_ok) {
            // Quarantine vision and request GPU resources whenever GPU completion is unresolved,
            // independently of DS41_KV_VMM, while still releasing synchronous host grammar contexts
            // per the exactly-once destroy_ctx C API contract!
            for (auto& [_, req] : engine->reqs) {
                req.grammar.reset();
            }
            engine->vision_jobs.mark_gpu_lost(); // so that clear() keeps what the GPU may still use
            engine->vision_jobs.clear();
            engine->tp4_runtime.mark_teardown_quarantined();
            latch_kv_vmm_fatal_locked(engine, "abort_all quarantined unresolved GPU fence");
            return DS41_ERR_INTERNAL;
        }
        engine->worker_staged_vis_seq = 0u;
        engine->worker_staged_vis_is_roce = false;
        engine->reqs.clear();
        engine->pending_out.clear();
        engine->vision_jobs.clear();
        if (engine->vision_rank1_owner && engine->cfg.rank == 0u && engine->vision_rank1_open_job != 0u) {
            if (!cancel_rank1_vision_job_locked(engine, 0u)) {
                abort_cluster_fatal_locked(engine);
                return DS41_ERR_INTERNAL;
            }
        }
        engine->vision_rank1_worker.clear();
        engine->vision_encoder.drop_units();
        engine->worker_vis_slab.reset();
        engine->worker_vis_rx_comp.reset();
        engine->worker_vis_positions.clear();
        engine->rank0_vis_bcast_host.clear();
        engine->rank0_vis_patch_bf16_host.clear();
        std::fill(engine->slot_in_use.begin(), engine->slot_in_use.end(), 0u);
        engine->metrics.active_slots = 0u;
        engine->metrics.kv_used_tokens = 0u;
        return DS41_OK;
    } catch (const std::bad_alloc&) {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->fatal_faulted || engine->terminal_fault || kv_vmm_is_faulted(engine) ||
            (engine->kv_vmm_enabled && engine->cluster.is_active())) {
            if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "reset threw std::bad_alloc");
            return DS41_ERR_INTERNAL;
        }
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        if (engine->kv_vmm_enabled && engine->cluster.is_active()) {
            std::lock_guard<std::mutex> lk(engine->mu);
            latch_kv_vmm_fatal_locked(engine, "reset threw exception");
        }
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_step(
    ds41_engine_t* engine,
    ds41_step_token_t* out_tokens,
    size_t max_out_tokens,
    size_t* out_count
) {
    return ds41_engine_step_early(engine, out_tokens, max_out_tokens, out_count, nullptr, nullptr);
}

ds41_status_t ds41_engine_step_early(
    ds41_engine_t* engine,
    ds41_step_token_t* out_tokens,
    size_t max_out_tokens,
    size_t* out_count,
    ds41_early_tokens_fn on_early,
    void* user
) {
    if (!engine || !out_tokens || !out_count) return DS41_ERR_INVALID_ARG;
    bool invocation_committed = false;
    try {
        if (engine->pin_cpu_core >= 0 && !engine->step_thread_pinned.load(std::memory_order_relaxed)) {
            if (!engine->step_thread_pinned.exchange(true, std::memory_order_acq_rel)) {
                (void)pin_current_thread_to_cpu(engine->pin_cpu_core, engine->cfg.rank);
            }
        }
        std::lock_guard<std::mutex> lk(engine->mu);
        *out_count = 0;
        if (engine->fatal_faulted || engine->terminal_fault || kv_vmm_is_faulted(engine) ||
            (engine->kv_vmm_enabled && engine->cluster.is_active() && !engine->cluster.is_healthy())) {
            latch_kv_vmm_fatal_locked(engine, "step on faulted engine/mesh");
            return DS41_ERR_INTERNAL;
        }
        if (nvme_offload_active_locked(engine) && engine->tp4_runtime.nvme_offload_is_faulted()) {
            engine->fatal_faulted = true;
            engine->terminal_fault = true;
            abort_cluster_fatal_locked(engine);
            return DS41_ERR_INTERNAL;
        }
        UnwindClusterAbortGuard unwind_abort_guard(engine);
        WorkEnded work_ended{engine};

        // Workers (Ranks 1..3) execute lockstep commands received from Rank 0.
        // Centralize terminal VMM fault latching across every worker dispatch error or exception!
        if (engine->cfg.rank != 0 && engine->cluster.is_active()) {
            ds41_status_t wst = DS41_ERR_INTERNAL;
            try {
                wst = step_worker_locked(engine);
            } catch (...) {
                if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "worker step threw exception");
                abort_cluster_fatal_locked(engine);
                return DS41_ERR_INTERNAL;
            }
            const bool clean_shutdown =
                (wst == DS41_ERR_NOT_FOUND && engine->cluster.is_clean_worker_shutdown());
            if (wst != DS41_OK && !clean_shutdown) {
                if (engine->kv_vmm_enabled) {
                    latch_kv_vmm_fatal_locked(engine, "worker step returned internal error");
                }
                abort_cluster_fatal_locked(engine);
                return (wst == DS41_ERR_NOT_FOUND) ? DS41_ERR_INTERNAL : wst;
            }
            return wst;
        }

        // Public step-boundary RAII guard: constructed BEFORE drain_pending_locked() so any
        // error or exception (including output-drain, flush_pending_truncate, step_locked,
        // NVMe/VMM maintenance, or pending_out insertion) cleans up pending grammar/vision/
        // checkpoint state AND latches terminal fault under engine->mu BEFORE the lock releases.
        struct PublicStepFailGuard {
            ds41_engine_t* eng = nullptr;
            bool* committed_out = nullptr;
            bool ok = false;
            ~PublicStepFailGuard() noexcept {
                if (!ok && eng) {
                    if (eng->use_tp4_runtime) {
                        if (eng->tp4_runtime.has_pending_async_checkpoint()) {
                            (void)eng->tp4_runtime.cancel_pending_async_checkpoint(-1);
                        }
                    }
                    if (eng->slice.has_vision_roce_tx || eng->worker_staged_vis_seq != 0u) {
                        eng->cluster.abort_after_vision_fault();
                        eng->slice.has_vision_roce_tx = false;
                        eng->slice.vision_tx_is_roce = false;
                        eng->worker_staged_vis_seq = 0u;
                        eng->worker_staged_vis_is_roce = false;
                        if (eng->use_tp4_runtime) eng->tp4_runtime.set_next_vision_inject(nullptr);
                    }
                    const bool committed =
                        eng->step_committed_mutation ||
                        !eng->decode_scratch.step_produced.empty();
                    if (committed_out) *committed_out |= committed;
                    if (committed || eng->cluster.is_active()) {
                        eng->fatal_faulted = true;
                        eng->terminal_fault = true;
                        if (eng->kv_vmm_enabled) {
                            latch_kv_vmm_fatal_locked(eng, "step unwind after irreversible mutation");
                        }
                        if (eng->cluster.is_active()) {
                            abort_cluster_transport_locked(eng);
                        }
                    }
                }
            }
        } pub_fail_guard{engine, &invocation_committed, false};

        // Clear invocation scratch & reset transaction tracking BEFORE drain_pending_locked()
        // so stale prior-step output cannot falsely latch terminal failure if drain_pending_locked()
        // throws before removing any pending tokens!
        auto& produced = engine->decode_scratch.step_produced;
        produced.clear();
        engine->step_committed_mutation = false;
        drain_pending_locked(engine, out_tokens, max_out_tokens, out_count);
        if (*out_count > 0) {
            engine->step_committed_mutation = true;
            invocation_committed = true;
        }
        if (engine->reqs.empty()) {
            work_ended.work = *out_count > 0u || engine->vision_jobs.waits();
            if (nvme_offload_active_locked(engine)) {
                engine->tp2_decode_active = false;
                engine->tp4_runtime.tp2_set_decode_active(false);
                nvme_kv_sync_offload_decode_pause_locked(engine, /*in_decode_step=*/false);
            }
            // Fail-closed explicit flush before returning idle!
            if (engine->cluster.is_active() && engine->cfg.rank == 0 && engine->cluster.has_pending_truncate()) {
                if (!engine->cluster.flush_pending_truncate()) {
                    if (engine->kv_vmm_enabled || kv_vmm_is_faulted(engine)) {
                        latch_kv_vmm_fatal_locked(engine, "idle step flush_pending_truncate failed");
                    }
                    abort_cluster_fatal_locked(engine);
                    return DS41_ERR_INTERNAL;
                }
            }
            if (engine->kv_vmm_enabled && !kv_vmm_shrink_tick_locked(engine, /*force_now=*/false)) {
                latch_kv_vmm_fatal_locked(engine, "idle step kv_vmm_shrink_tick failed");
                abort_cluster_fatal_locked(engine);
                return DS41_ERR_INTERNAL;
            }
            // DS41_VISION_ASYNC without a stream to protect: slice after slice, so that a submit still gets in.
            if (engine->vision_jobs.waits() && !run_vision_quantum_locked(engine)) {
                abort_cluster_fatal_locked(engine);
                return DS41_ERR_INTERNAL;
            }
            (void)maybe_service_vision_offload_idle_locked(engine);
            if (engine_has_terminal_fault(engine)) { // its wait for the GPU failed
                abort_cluster_fatal_locked(engine);
                return DS41_ERR_INTERNAL;
            }
            engine->step_committed_mutation = false;
            pub_fail_guard.ok = true;
            return DS41_OK;
        }
        if (*out_count >= max_out_tokens) {
            engine->step_committed_mutation = false;
            pub_fail_guard.ok = true;
            return DS41_OK;
        }
        struct EarlySinkScope {
            ds41_engine_t* e;
            ~EarlySinkScope() { e->early_fn = nullptr; e->early_user = nullptr; }
        } early_scope{engine};
        engine->early_fn = engine->early_publish_enabled ? on_early : nullptr;
        engine->early_user = user;
        engine->early_step_tokens = 0u;
        if (engine->nvme_kv) engine->nvme_kv->writer.note_activity();
        ds41_status_t st = DS41_ERR_INTERNAL;
        try {
            st = step_locked(engine, produced);
        } catch (const std::bad_alloc&) {
            if (engine_has_terminal_fault(engine) || engine->cluster.is_active() ||
                engine->step_committed_mutation || !produced.empty()) {
                // Any exception after terminal fault, distributed dispatch, or irreversible
                // request/output mutation must return DS41_ERR_INTERNAL and latch terminal fault.
                if (engine->kv_vmm_enabled) {
                    latch_kv_vmm_fatal_locked(engine, "rank0 step threw std::bad_alloc");
                }
                if (engine->cluster.is_active()) abort_cluster_fatal_locked(engine);
                else {
                    engine->fatal_faulted = true;
                    engine->terminal_fault = true;
                }
                return DS41_ERR_INTERNAL;
            }
            return DS41_ERR_OOM_FLOOR;
        } catch (...) {
            if (engine_has_terminal_fault(engine) || engine->cluster.is_active() ||
                engine->step_committed_mutation || !produced.empty()) {
                if (engine->kv_vmm_enabled) {
                    latch_kv_vmm_fatal_locked(engine, "rank0 step threw exception");
                }
                if (engine->cluster.is_active()) abort_cluster_fatal_locked(engine);
                else {
                    engine->fatal_faulted = true;
                    engine->terminal_fault = true;
                }
            }
            return DS41_ERR_INTERNAL;
        }
        if (engine->early_step_tokens > 0u && engine->decode_prof.enabled) {
            std::fprintf(stderr, "[ds41_prof] EARLY_PUBLISH tokens=%zu ahead_ms=%.2f\n", engine->early_step_tokens,
                         StepProfileStats::ms_since(engine->early_step_t0));
        }
        if (st != DS41_OK) {
            if (engine->step_committed_mutation || !produced.empty()) {
                engine->fatal_faulted = true;
                engine->terminal_fault = true;
            }
            if (st == DS41_ERR_INTERNAL && engine->kv_vmm_enabled && engine->cluster.is_active()) {
                latch_kv_vmm_fatal_locked(engine, "rank0 step returned internal error");
            }
            if (engine->cluster.is_active()) abort_cluster_fatal_locked(engine);
            return (engine->terminal_fault) ? DS41_ERR_INTERNAL : st;
        }
        const bool defer_maint = defer_step_maintenance_locked(engine, produced);
        if (!defer_maint && engine->nvme_kv && !nvme_kv_tick_locked(engine)) {
            if (engine->step_committed_mutation || !produced.empty()) {
                engine->fatal_faulted = true;
                engine->terminal_fault = true;
            }
            if (engine->kv_vmm_enabled && engine->cluster.is_active()) {
                latch_kv_vmm_fatal_locked(engine, "rank0 nvme_kv_tick failed");
            }
            if (engine->cluster.is_active()) abort_cluster_fatal_locked(engine);
            return DS41_ERR_INTERNAL;
        }
        if (!defer_maint && engine->kv_vmm_enabled && !kv_vmm_shrink_tick_locked(engine, /*force_now=*/false)) {
            if (engine->step_committed_mutation || !produced.empty()) {
                engine->fatal_faulted = true;
                engine->terminal_fault = true;
            }
            if (engine->cluster.is_active()) {
                latch_kv_vmm_fatal_locked(engine, "rank0 kv_vmm_shrink_tick failed");
                abort_cluster_fatal_locked(engine);
            }
            return DS41_ERR_INTERNAL;
        }

        if (engine->end_early_enabled) {
            // DS41_END_EARLY=1: Flush finished streams' final token + DONE FIRST!
            (void)ds41::prioritize_finished_step_tokens(produced);
        }

        for (const auto& tok : produced) {
            if (*out_count < max_out_tokens) {
                out_tokens[(*out_count)++] = tok;
            } else {
                engine->pending_out[tok.request_id].push_back(tok);
            }
        }
        (void)maybe_service_vision_offload_idle_locked(engine);
        if (engine_has_terminal_fault(engine)) {
            abort_cluster_fatal_locked(engine);
            return DS41_ERR_INTERNAL;
        }
        engine->step_committed_mutation = false;
        pub_fail_guard.ok = true;
        return DS41_OK;
    } catch (const std::bad_alloc&) {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (invocation_committed || engine_has_terminal_fault(engine) || engine->cluster.is_active()) {
            engine->fatal_faulted = true;
            engine->terminal_fault = true;
            if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "step outer catch std::bad_alloc");
            abort_cluster_transport_locked(engine);
            return DS41_ERR_INTERNAL;
        }
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (invocation_committed || engine_has_terminal_fault(engine) || engine->cluster.is_active()) {
            engine->fatal_faulted = true;
            engine->terminal_fault = true;
            if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "step outer catch exception");
            abort_cluster_transport_locked(engine);
        }
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_idle_tick(ds41_engine_t* engine, uint32_t* next_ms) {
    if (!engine || !next_ms) return DS41_ERR_INVALID_ARG;
    *next_ms = 0u;
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->fatal_faulted || engine->terminal_fault || kv_vmm_is_faulted(engine) ||
            (engine->kv_vmm_enabled && engine->cluster.is_active() && !engine->cluster.is_healthy())) {
            latch_kv_vmm_fatal_locked(engine, "idle_tick on faulted engine/mesh");
            return DS41_ERR_INTERNAL;
        }
        if (nvme_offload_active_locked(engine) && engine->tp4_runtime.nvme_offload_is_faulted()) {
            engine->fatal_faulted = true;
            engine->terminal_fault = true;
            abort_cluster_fatal_locked(engine);
            return DS41_ERR_INTERNAL;
        }
        UnwindClusterAbortGuard unwind_abort_guard(engine);
        if (nvme_offload_active_locked(engine) && engine->reqs.empty()) {
            engine->tp2_decode_active = false;
            engine->tp4_runtime.tp2_set_decode_active(false);
            nvme_kv_sync_offload_decode_pause_locked(engine, /*in_decode_step=*/false);
        }
        if (engine->cfg.rank != 0) return DS41_OK;
        uint32_t load_ms = 0u;
        if (engine->reqs.empty() && nvme_offload_active_locked(engine)) {
            std::string err;
            if (!engine->tp4_runtime.tp2_idle_load(engine->work_ended_ns, &load_ms, &err)) {
                std::fprintf(stderr, "[ds41_engine] idle_tick: %s\n", err.c_str());
                engine->fatal_faulted = true;
                engine->terminal_fault = true;
                abort_cluster_fatal_locked(engine);
                return DS41_ERR_INTERNAL;
            }
        }
        // While experts come in piece by piece, the work below keeps its own pace.
        const auto now = std::chrono::steady_clock::now();
        if (load_ms == 1u && now < engine->idle_upkeep_due) {
            *next_ms = load_ms;
            return DS41_OK;
        }
        engine->idle_upkeep_due = now + std::chrono::milliseconds(500);
        if (!engine->cluster.idle_control_ok(next_ms)) {
            latch_kv_vmm_fatal_locked(engine, "idle control connection lost");
            return DS41_ERR_INTERNAL;
        }
        engine->maint_deferred_since = {};
        bool ok = true;
        if (engine->nvme_kv) {
            *next_ms = 500u;
            ok = nvme_kv_tick_locked(engine);
            if (!ok) {
                if ((engine->kv_vmm_enabled || kv_vmm_is_faulted(engine)) && engine->cluster.is_active()) {
                    latch_kv_vmm_fatal_locked(engine, "idle_tick nvme_kv_tick failed");
                }
                if (engine->cluster.is_active()) abort_cluster_fatal_locked(engine);
            }
        }
        if (ok && engine->kv_vmm_enabled) {
            if (*next_ms == 0u || *next_ms > 1000u) *next_ms = 1000u;
            ok = kv_vmm_shrink_tick_locked(engine, /*force_now=*/false);
            if (!ok) {
                latch_kv_vmm_fatal_locked(engine, "idle_tick kv_vmm_shrink_tick failed");
                if (engine->cluster.is_active()) abort_cluster_fatal_locked(engine);
            }
        }
        if (load_ms > 0u && (*next_ms == 0u || *next_ms > load_ms)) *next_ms = load_ms;
        return ok ? DS41_OK : DS41_ERR_INTERNAL;
    } catch (const std::bad_alloc&) {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->fatal_faulted || engine->terminal_fault || kv_vmm_is_faulted(engine) ||
            (engine->kv_vmm_enabled && engine->cluster.is_active())) {
            if (engine->kv_vmm_enabled) {
                latch_kv_vmm_fatal_locked(engine, "idle_tick threw std::bad_alloc");
            }
            return DS41_ERR_INTERNAL;
        }
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->kv_vmm_enabled && engine->cluster.is_active()) {
            latch_kv_vmm_fatal_locked(engine, "idle_tick threw exception");
        }
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_health_generate(ds41_engine_t* engine, uint32_t timeout_ms) {
    if (!engine) return DS41_ERR_INVALID_ARG;

    // Production TP4 runtime mode: check runtime initialized + all peers healthy immediately
    // without touching or corrupting active requests!
    if (engine->use_tp4_runtime) {
        if (timeout_ms == 0) return DS41_ERR_INTERNAL;
        try {
            std::lock_guard<std::mutex> lk(engine->mu);
            if (engine_has_terminal_fault(engine)) return DS41_ERR_INTERNAL;
            if (!engine->tp4_runtime.is_initialized()) return DS41_ERR_INTERNAL;
            if (nvme_offload_active_locked(engine) && engine->tp4_runtime.nvme_offload_is_faulted()) return DS41_ERR_INTERNAL;
            if (engine->cfg.world_size > 1 && !engine->cluster.is_healthy()) return DS41_ERR_INTERNAL;
            return DS41_OK;
        } catch (...) {
            return DS41_ERR_INTERNAL;
        }
    }

    // Bringup fallback mode (keeps test_so_gpu_e2e mid-flight probe & timeout_ms=0 checks intact!)
    using clock = std::chrono::steady_clock;
    const auto deadline = clock::now() + std::chrono::milliseconds(timeout_ms);

    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->fatal_faulted || engine->terminal_fault) return DS41_ERR_INTERNAL;
        if (engine->reqs.size() >= max_active_requests(engine)) return DS41_ERR_ADMISSION;

        uint64_t probe_id = 0xFFFFFFFF00000001ULL;
        while (engine->reqs.count(probe_id) || engine->pending_out.count(probe_id)) {
            ++probe_id;
        }

        int32_t probe_slot = alloc_slot_locked(engine);
        if (probe_slot < 0) return DS41_ERR_ADMISSION;

        auto cleanup_probe_locked = [&]() noexcept {
            auto it = engine->reqs.find(probe_id);
            if (it != engine->reqs.end()) {
                int32_t sid = it->second.slot_id;
                engine->reqs.erase(it);
                if (sid >= 0 && static_cast<size_t>(sid) < engine->slot_in_use.size()) {
                    engine->slot_in_use[static_cast<size_t>(sid)] = 0u;
                }
            } else if (probe_slot >= 0 && static_cast<size_t>(probe_slot) < engine->slot_in_use.size()) {
                engine->slot_in_use[static_cast<size_t>(probe_slot)] = 0u;
            }
            engine->pending_out.erase(probe_id);
            refresh_slot_metrics_locked(engine);
        };

        ActiveReq r;
        r.params.request_id = probe_id;
        r.params.max_tokens = 1;
        r.params.temperature = 0.0f;
        r.params.top_p = 1.0f;
        r.slot_id = probe_slot;
        const int32_t prompt[2] = {ds41::kBosTokenId, 42};
        r.prompt.assign(prompt, prompt + 2);
        engine->reqs.emplace(probe_id, std::move(r));
        engine->metrics.active_slots = static_cast<uint32_t>(engine->reqs.size());

        std::vector<ds41_step_token_t> produced;
        try {
            for (int iter = 0; iter < 64; ++iter) {
                if (clock::now() >= deadline) {
                    cleanup_probe_locked();
                    return DS41_ERR_INTERNAL;
                }
                bool probe_done = false;
                ds41_status_t st = step_locked(engine, produced);
                if (st != DS41_OK) {
                    cleanup_probe_locked();
                    return st;
                }
                for (const auto& tok : produced) {
                    if (tok.request_id == probe_id) {
                        if (tok.is_finished) probe_done = true;
                    } else {
                        engine->pending_out[tok.request_id].push_back(tok);
                    }
                }
                if (probe_done) {
                    cleanup_probe_locked();
                    return DS41_OK;
                }
            }
        } catch (...) {
            cleanup_probe_locked();
            throw;
        }
        cleanup_probe_locked();
        return DS41_ERR_INTERNAL;
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_prefix_info(const ds41_engine_t* engine, uint64_t request_id,
                                      ds41_prefix_info_t* out_info) {
    if (!engine || !out_info) return DS41_ERR_INVALID_ARG;
    try {
        std::lock_guard<std::mutex> lk(const_cast<ds41_engine_t*>(engine)->mu);
        auto it = engine->reqs.find(request_id);
        if (it == engine->reqs.end()) return DS41_ERR_NOT_FOUND;
        ds41_prefix_info_t info{};
        info.kind = it->second.prefix_kind;
        info.reused_tokens = static_cast<uint32_t>(std::max(0, it->second.prefix_reused));
        info.prompt_tokens = static_cast<uint32_t>(it->second.prompt.size());
        *out_info = info;
        return DS41_OK;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_set_stream_slack(ds41_engine_t* engine, int64_t slack_us) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->slice.slack_set = slack_us >= 0;
        engine->slice.deadline = std::chrono::steady_clock::now() +
            std::chrono::microseconds(std::clamp<int64_t>(slack_us, 0, 60000000));
        return DS41_OK;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_set_tokenizer(ds41_engine_t* engine, const ds41_tokenizer_t* tokenizer) {
    if (!engine || !tokenizer || !tokenizer->token_text || !tokenizer->encode) return DS41_ERR_INVALID_ARG;
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        const uint8_t* text = nullptr; // the first call builds the table of the texts: now, not in the middle of an answer
        if (engine->edit_copy_cfg.max_k > 0) (void)tokenizer->token_text(tokenizer->ctx, 0, &text);
        engine->tokenizer = *tokenizer; // only if that worked
        return DS41_OK;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_request_timing(const ds41_engine_t* engine, uint64_t request_id,
                                         ds41_req_timing_t* out_timing) {
    if (!engine || !out_timing) return DS41_ERR_INVALID_ARG;
    uint64_t admitted_to_read_us = 0u;
    if (!engine->req_timing.lookup(request_id, &admitted_to_read_us)) return DS41_ERR_NOT_FOUND;
    ds41_req_timing_t timing{};
    timing.read_started = 1u;
    timing.admitted_to_read_us = admitted_to_read_us;
    *out_timing = timing;
    return DS41_OK;
}

ds41_status_t ds41_engine_prefix_stats(const ds41_engine_t* engine, ds41_prefix_stats_t* out_stats) {
    if (!engine || !out_stats) return DS41_ERR_INVALID_ARG;
    try {
        std::lock_guard<std::mutex> lk(const_cast<ds41_engine_t*>(engine)->mu);
        *out_stats = engine->prefix_stats;
        return DS41_OK;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_metrics(const ds41_engine_t* engine, ds41_metrics_t* out_metrics) {
    if (!engine || !out_metrics) return DS41_ERR_INVALID_ARG;
    try {
        std::lock_guard<std::mutex> lk(const_cast<ds41_engine_t*>(engine)->mu);
        *out_metrics = engine->metrics;
        return DS41_OK;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

// Stage B W3: Set TCP_NODELAY on HTTP SSE / control sockets to eliminate Nagle latency
// spikes on streaming token delivery (Credit: MiaAI-Lab patch 0078, Apache-2.0).
ds41_status_t ds41_socket_set_tcp_nodelay(int fd) {
    if (fd < 0) return DS41_ERR_INVALID_ARG;
    const int one = 1;
    if (::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) != 0) {
        return DS41_ERR_INTERNAL;
    }
    return DS41_OK;
}

} // extern "C"
