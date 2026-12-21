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
        auto eng = std::make_unique<ds41_engine_t>();
        eng->cfg = *cfg;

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
            if (parsed >= 8 && parsed <= ds41::runtime::kMaxPrefillBatch) eng->adaptive_max_rows = parsed;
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
        eng->profiled_budget_cfg = ds41::profiled_budget::Config::from_env();
        if (eng->profiled_budget_cfg.table_rejected) {
            std::fprintf(stderr, "[ds41_engine] DS41_PROFILED_BUDGET_TABLE is malformed; using the built-in table\n");
        }
        eng->dspark_slot_compact_enabled = ds41::predraft_p27d::env_dspark_slot_compact();
        eng->dspark_c16_blk              = ds41::predraft_p27d::env_dspark_c16_blk();
        eng->ctrl_coalesce_trunc_enabled = ds41::ctrl::ctrl_coalesce_trunc_enabled_from_env();
        eng->predraft_straggler_params   = ds41::predraft_p27d::StragglerLeadParams::from_env();
        eng->decode_scratch.reserve_for(eng->cfg.max_slots, static_cast<size_t>(eng->adaptive_max_rows));
        eng->worker_scratch.reserve_for(eng->cfg.max_slots, static_cast<size_t>(eng->adaptive_max_rows));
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
        eng->c1_tree_max_forks = ds41::gumbel_top8::env_c1_tree_max_forks(eng->c1_bayes_dynamic_tree_enabled);
        eng->c1_tree_min_k     = ds41::gumbel_top8::env_c1_tree_min_k();
        eng->c1_tree_ratio_plan = ds41::gumbel_top8::env_c1_tree_ratio_plan(eng->batch_invariant_exact);
        eng->c1_routing_tree = ds41::c1::default_on(std::getenv("DS41_C1_ROUTING_TREE"));
        eng->c1_tree_cost_v2 = ds41::c1::TreeCostV2Config::from_env();
        eng->c1_tree_plant_id.seed(eng->c1_tree_cost_v2);
        eng->c1_dual_conf_cfg = ds41::routing::DualConfCutoffConfig::from_env();
        eng->c1_c2t_calib_cfg = ds41::routing::C2TCalibratorConfig::from_env();
        eng->tree_policy = ds41::p36c::TreePolicy::from_env();
        eng->static_spec_cost  = ds41::StaticSpecCostTable::from_env();
        eng->c1_bayes_tree_ctrl.configure_priors(
            static_cast<float>(eng->static_spec_cost.base_step_ms),
            static_cast<float>(eng->static_spec_cost.per_row_ms),
            static_cast<float>(eng->static_spec_cost.fork_row_ms));
        eng->ytree_fork_cont_cfg = ds41::ytree_p28a::YTreeForkContConfig::from_env();
        eng->c1_dink_ctrl = ds41::c1_dink::C1DinkelbachController::from_env(
            cfg->world_size == 4u && eng->tree_policy.prose);
        eng->stoch_sam_cfg = ds41::stoch_sam::StochasticSamConfig::from_env();
        eng->propcal_p19c_cfg = ds41::propcal_p19c::PropCalP19cConfig::from_env();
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
        if (const int32_t m = ds41::prefix_resume::class_min_override_from_env(); m > 0) {
            std::fprintf(stderr, "[ds41_engine] rank=%u WARNING: DS41_PREFIX_CLASS_MIN_M=%d replaces the %d-row minimum "
                                 "for cached prefixes. Debug only: %s\n", cfg->rank, m, ds41::prefix_resume::kKernelClassMinRows,
                         m < ds41::prefix_resume::kKernelClassMinRows ? "outputs may differ from a cold prefill" : "more rows are recomputed");
        }
        if (cfg->rank == 0 && eng->prefix_park_enabled) {
            std::fprintf(stderr, "[ds41_engine] rank=0 DS41_PREFIX_CANCEL_PARK=%d DS41_PREFIX_SHARE=%d\n",
                         eng->prefix_cancel_park_enabled ? 1 : 0, eng->prefix_share_enabled ? 1 : 0);
            if (cfg->enable_vision != 0u) {
                std::fprintf(stderr, "[ds41_engine] rank=0 DS41_PREFIX_XMODAL=%d\n", eng->prefix_xmodal_enabled ? 1 : 0);
            }
        }
        eng->end_early_enabled = ds41::parse_end_early_env();
        eng->early_publish_enabled = ds41::early_publish::parse_env(std::getenv("DS41_EARLY_PUBLISH"));
        if (cfg->rank == 0) {
            std::fprintf(stderr, "[ds41_engine] rank=0 DS41_EARLY_PUBLISH=%d\n", eng->early_publish_enabled ? 1 : 0);
        }
        if (const char* bp = std::getenv("DS41_BATCH_PREFILL")) {
            eng->batch_prefill_enabled = (std::atoi(bp) != 0);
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
            // Fail-closed: load O_DIRECT VMM pack & validate rank/world_size
            if (!eng->vmm_loader.load_file(cfg->pack_path, true)) {
                std::fprintf(stderr, "[ds41_engine] rank=%u failed to load pack '%s'\n",
                             cfg->rank, cfg->pack_path);
                return DS41_ERR_INVALID_ARG;
            }
            const auto& hdr = eng->vmm_loader.header();
            if (hdr.rank != cfg->rank || hdr.world_size != cfg->world_size) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%u pack header mismatch (pack rank=%u world=%u, cfg rank=%u world=%u)\n",
                    cfg->rank, hdr.rank, hdr.world_size, cfg->rank, cfg->world_size);
                return DS41_ERR_INVALID_ARG;
            }

            uint64_t h = 14695981039346656037ULL;
            const uint64_t num_tensors = static_cast<uint64_t>(eng->vmm_loader.num_tensors());
            const uint64_t payload_bytes = static_cast<uint64_t>(eng->vmm_loader.payload_bytes());
            h = fnv1a_update(h, hdr.checkpoint_sha256, sizeof(hdr.checkpoint_sha256));
            h = fnv1a_update(h, &num_tensors, sizeof(num_tensors));
            h = fnv1a_update(h, &payload_bytes, sizeof(payload_bytes));
            eng->startup_digest = h;

            // Bind zero-copy weights (accept full 40-layer packs AND partial packs for testing!)
            std::string bind_err;
            if (!eng->tp4_weights.bind_from_pack(
                    eng->vmm_loader,
                    static_cast<int>(cfg->rank),
                    static_cast<int>(cfg->world_size),
                    /*require_all_40=*/false,
                    &bind_err)) {
                std::fprintf(stderr, "[ds41_engine] rank=%u bind_from_pack failed: %s\n",
                             cfg->rank, bind_err.c_str());
                return DS41_ERR_INVALID_ARG;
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

            // Attach both external NVMe Engram layers (RawUringEngramReader; Pass 26D defers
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
                eng->engram_store.close();
                if (!hash_error.empty() || !ds41::explicit_opt_in("DS41_ALLOW_NO_ENGRAM")) {
                    std::fprintf(stderr, "[ds41_engine] rank=%u FATAL: Engram L1/L14 initialization failed: %s\n",
                        cfg->rank, hash_error.empty() ? "missing or invalid shard or projection" : hash_error.c_str());
                    eng->cluster.shutdown_and_close(false);
                    return DS41_ERR_INTERNAL;
                }
                std::fprintf(stderr, "[ds41_engine] rank=%u WARNING: DS41_ALLOW_NO_ENGRAM=1, Engram disabled\n",
                             cfg->rank);
            }

            // Pass 16B: Bind tokenizer/checkpoint SHA-256 & load PersistentSpecMemory on rank 0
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

            // Pass 28B: Load strictly immutable Read-Only Corpus Suffix Tree (`DS41CSUF` < 2 MiB, 100% BINV=1)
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
            {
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

            // Pass 15S: Auto-attach L2-resident Rank-256 INT8 SVD Drafter Head (`ds41_dspark_svd256.bin`)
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
                        eng->engram_store.close();
                        eng->cluster.shutdown_and_close(cfg->rank == 0);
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
            int env_chunk = 16384; // Default 16K Layer-Major MoE Superbatch (clamped to 8192 below if MemAvailable is tight).
            if (const char* ec = std::getenv("DS41_PREFILL_CHUNK"); ec && ec[0] != '\0') {
                int parsed = std::atoi(ec);
                if (parsed >= 64 && parsed <= ds41::runtime::kMaxPrefillBatch) env_chunk = parsed;
            }
            // Enforce configured free-RAM floor when > 8192 superbatch is requested
            if (env_chunk > 8192) {
                size_t avail_mib = 0u;
                if (read_proc_memavailable_mib(avail_mib)) {
                    const size_t est_16k_mib = static_cast<size_t>(static_cast<double>(env_chunk) * 0.215 + 64.0);
                    if (avail_mib < eff_min_free_mib + est_16k_mib) {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u WARNING: MemAvailable=%zu MiB < hard_floor(%zu)+scratch(%zu) MiB for DS41_PREFILL_CHUNK=%d; clamping to 8192\n",
                            cfg->rank, avail_mib, static_cast<size_t>(eff_min_free_mib), est_16k_mib, env_chunk);
                        env_chunk = 8192;
                    }
                }
            }
            fcfg.min_free_ram_mib = eff_min_free_mib;
            fcfg.max_batch_tokens = std::min(env_chunk, fcfg.max_model_len);
            if (fcfg.max_batch_tokens < ds41::runtime::kMaxDecodeBatch) {
                fcfg.max_batch_tokens = ds41::runtime::kMaxDecodeBatch;
            }
            eng->max_prefill_chunk = fcfg.max_batch_tokens;
            std::fprintf(stderr,
                         "[ds41_engine] rank=%u max_prefill_chunk=%d (DS41_PREFILL_CHUNK max=%d, scratch ~%.0f MiB)\n",
                         cfg->rank, eng->max_prefill_chunk, ds41::runtime::kMaxPrefillBatch,
                         static_cast<double>(eng->max_prefill_chunk) * 0.205 + 42.0);
            fcfg.start_layer = start_layer;
            fcfg.end_layer = end_layer;
            fcfg.run_embed = eng->tp4_weights.embed_weight().valid();
            fcfg.run_lm_head = eng->tp4_weights.final_norm().valid() && eng->tp4_weights.head_weight().valid();

            ds41::runtime::Tp4CommHooks comm_hooks = eng->cluster.make_comm_hooks();
            ds41::runtime::EngramRuntimeProvider engram_prov = eng->engram_store.make_provider();

            std::string rt_err;
            if (!eng->tp4_runtime.init(&eng->tp4_weights, fcfg, comm_hooks, engram_prov, &rt_err)) {
                std::fprintf(stderr, "[ds41_engine] rank=%u Ds41Tp4Runtime::init failed: %s\n",
                             cfg->rank, rt_err.c_str());
                eng->engram_store.close();
                eng->cluster.shutdown_and_close(cfg->rank == 0);
                return DS41_ERR_INTERNAL;
            }
            if (eng->glp_file.enabled) {
                std::string glp_rt_err;
                if (!eng->tp4_runtime.set_glp(eng->glp_file, &glp_rt_err)) {
                    std::fprintf(stderr, "[ds41_engine] rank=%u Ds41Tp4Runtime::set_glp failed: %s\n",
                                 cfg->rank, glp_rt_err.c_str());
                    eng->engram_store.close();
                    eng->cluster.shutdown_and_close(cfg->rank == 0);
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

            // v0.7 Native Vision: opt-in (--vision / cfg->enable_vision != 0), default OFF.
            // Bind weights zero-copy from rank0.ds41 (0 extra MiB!) and pre-reserve encoder scratch
            // (~211.3 MiB) BEFORE Engram cache sizing so Engram budgets accurately!
            eng->vision_enabled = (cfg->enable_vision != 0u);
            eng->has_all_bias_vl = eng->tp4_runtime.has_all_bias_vl();
            eng->tp4_runtime.set_vision_enabled(eng->vision_enabled);
            eng->engram_store.set_vision_enabled(eng->vision_enabled);
            if (eng->vision_enabled) {
                if (!eng->has_all_bias_vl) {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=%u FATAL: --vision enabled but pack '%s' is missing layers.*.ffn.gate.bias_vl\n",
                        cfg->rank, cfg->pack_path);
                    eng->engram_store.close();
                    eng->cluster.shutdown_and_close(cfg->rank == 0);
                    return DS41_ERR_INVALID_ARG;
                }
                if (cfg->rank == 0) {
                    std::string explicit_vpath;
                    if (cfg->vision_pack_path && cfg->vision_pack_path[0] != '\0') {
                        explicit_vpath = cfg->vision_pack_path;
                    } else if (const char* vp_env = std::getenv("DS41_VISION_PACK"); vp_env && vp_env[0] != '\0') {
                        explicit_vpath = vp_env;
                    }
                    const char* synth_env = std::getenv("DS41_ALLOW_SYNTHETIC_VISION_PACK");
                    const bool allow_synth = (synth_env && std::strcmp(synth_env, "1") == 0);
                    std::string verr;
                    bool vis_ok = false;
                    if (!explicit_vpath.empty()) {
                        vis_ok = eng->vision_encoder.init(
                            explicit_vpath.c_str(), eng->tp4_runtime.stream(), &verr,
                            hdr.checkpoint_sha256, allow_synth);
                        if (vis_ok) {
                            std::fprintf(stderr,
                                "[ds41_engine] rank=0 loaded external native 1214 vision pack '%s' (%.2f MiB VRAM)\n",
                                explicit_vpath.c_str(),
                                static_cast<double>(eng->vision_encoder.weights().slab_bytes) / (1024.0 * 1024.0));
                        }
                    } else if (eng->vision_encoder.init_from_pack(eng->vmm_loader, &verr)) {
                        vis_ok = true;
                        std::fprintf(stderr,
                            "[ds41_engine] rank=0 bound 266 native 1214 vision tensors ZERO-COPY from '%s' (0.00 MiB extra weights)\n",
                            cfg->pack_path);
                    } else {
                        const std::string fallback = pack_dir + "/vision_1214.ds41";
                        struct stat st{};
                        if (::stat(fallback.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                            std::string ferr;
                            vis_ok = eng->vision_encoder.init(
                                fallback.c_str(), eng->tp4_runtime.stream(), &ferr,
                                hdr.checkpoint_sha256, allow_synth);
                            if (vis_ok) {
                                std::fprintf(stderr,
                                    "[ds41_engine] rank=0 loaded fallback native 1214 vision pack '%s' (%.2f MiB VRAM)\n",
                                    fallback.c_str(),
                                    static_cast<double>(eng->vision_encoder.weights().slab_bytes) / (1024.0 * 1024.0));
                            } else {
                                verr = verr + "; fallback '" + fallback + "' failed: " + ferr;
                            }
                        }
                    }
                    if (!vis_ok || !eng->vision_encoder.reserve_max_workspace(&verr)) {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=0 FATAL: --vision requested but vision tower init/reserve failed: %s\n",
                            verr.c_str());
                        eng->vision_encoder.release();
                        eng->engram_store.close();
                        eng->cluster.shutdown_and_close(true);
                        return DS41_ERR_INTERNAL;
                    }
                    std::fprintf(stderr,
                        "[ds41_engine] rank=0 reserved vision encoder workspace+stage (%.2f MiB VRAM) before Engram sizing\n",
                        static_cast<double>(eng->vision_encoder.reserved_workspace_bytes()) / (1024.0 * 1024.0));
                }
            }

            // Pass 26D: Now that KV pool, CUDA scratch, cert-int8/SVD heads, HFD, and (if --vision)
            // vision weights + reserved encoder scratch are allocated, auto-size Engram hot RAM cache
            // against exact live post-runtime `MemAvailable` with a default target of 9,216 MiB free.
            const auto& kv_pool = eng->tp4_runtime.kv_pool();
            const size_t kv_mib = (kv_pool.allocated_bytes() + 1048575u) / 1048576u;
            if (eng->engram_store.any_active()) {
                (void)eng->engram_store.init_hot_cache(
                    /*kv_budget_mib=*/0u,
                    ds41::engram_pw::resolve_engram_safety_floor_mib_from_env(),
                    kv_mib,
                    static_cast<size_t>(eff_min_free_mib));
            }

            if (eng->num_bound_layers == ds41::kNumLayers) {
                eng->engine_name = "ds41-fast-sm121a-v0.6-tp4";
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
                // Pass 15J: OFF by default unless explicitly opted in via DS41_PROPOSAL_CALIBRATE=1!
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

            const bool prewarm_cqsp64 = cfg->world_size == ds41::kWorldSize &&
                ds41::sharded::env_shard_flag("DS41_PREWARM_CQSP64", true);
            // Fail-closed cross-rank StartupAgreement verification (audit Pass 7A+8B P1):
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

                uint64_t pack_agree_h = 14695981039346656037ULL;
                pack_agree_h = fnv1a_update(pack_agree_h, hdr.checkpoint_sha256, sizeof(hdr.checkpoint_sha256));
                pack_agree_h = fnv1a_update(pack_agree_h, &num_tensors, sizeof(num_tensors));

                ds41::StartupAgreement local_agree{};
                local_agree.abi_version    = cfg->abi_version;
                local_agree.world_size     = cfg->world_size;
                local_agree.max_slots      = cfg->max_slots;
                local_agree.kv_pool_tokens = static_cast<uint32_t>(fcfg.kv_pool_tokens);
                local_agree.max_graph_m    = static_cast<uint32_t>(std::max(1, ds41::runtime::kDecodeGraphMaxM));
                local_agree.max_model_len = static_cast<uint32_t>(fcfg.max_model_len);
                local_agree.engram_meta_digest = eng->engram_store.hash_digest();
                local_agree.flags          = ds41::STARTUP_FLAG_NONE;
                const auto& embed = eng->tp4_weights.embed_weight();
                if (embed.valid() && ds41::embed_replicated(embed.rows, embed.cols)) {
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
                local_agree.reserved          = 0ULL;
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
                    (cfg->world_size == 1u) ||
                    (cfg->world_size == 4u &&
                     static_cast<bool>(comm_hooks.allgather_decode_bytes) &&
                     comm_hooks.allgather_decode_bytes_graph_capturable);
                const bool bv_gpu_merge_eff = env_def_on("DS41_BV_GPU_MERGE") && can_comm_gpu_merge;
                int32_t w2_l2_budget_mib = 0; // Pass 13 live A/B default: 0 (4 bands; set =16 for 16 MiB bands)
                if (const char* w2b = std::getenv("DS41_W2_L2_BUDGET_MIB"); w2b && *w2b) {
                    int mb = std::atoi(w2b);
                    if (mb < 0) mb = 0;
                    w2_l2_budget_mib = static_cast<int32_t>(mb);
                }
                const bool engram_prio_l1 = ExternalEngramStore::parse_prio_l1_enabled();
                const bool engram_sparse_a2a = ExternalEngramStore::parse_sparse_a2a_enabled();
                int32_t batch_invariant_exact = 1;
                if (const char* bie = std::getenv("DS41_BATCH_INVARIANT_EXACT"); bie && *bie) {
                    batch_invariant_exact = static_cast<int32_t>(std::atoi(bie));
                }
                const bool sp_wo_a2a = env_def_on("DS41_SP_WO_A2A");
                const int32_t sp_min_m = static_cast<int32_t>(ExternalEngramStore::parse_sp_min_m());
                const uint64_t decode_rsag_min_bytes =
                    static_cast<uint64_t>(eng->cluster.decode_rsag_min_bytes());
                const bool pdl_fused_epilogue = env_def_on("DS41_PDL_FUSED_EPILOGUE");
                const bool dspark_body_opt    = env_def_on("DS41_DSPARK_BODY_OPT");
                const bool prefill_superbatch = env_def_on("DS41_PREFILL_SUPERBATCH");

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

                // Pass 14B/14D/15/15J/15P/15S: Fold all collective/wire/spec knobs + DSpark override digest +
                // HFD/PB-Cert readiness + fast drafter head mode into startup digest so any mixed env fails closed!
                // Reject ranks using the old two-branch inline wire layout or mismatched 1-AG mode.
                const uint64_t proto_rev = ds41::kStartupProtocolRev ^ sizeof(WireForkCmd) ^
                    (eng->tp4_runtime.gumbel_1ag_ready() ? 0x5034324600010000ULL : 0ULL) ^
                    (prewarm_cqsp64 ? 0x5033394600010000ULL : 0x5033394600000000ULL) ^
                    (engram_sparse_a2a ? 0x5031344200000001ULL : 0x5031344200000000ULL) ^
                    0x5031354A00000000ULL ^
                    (eng->tp4_runtime.pb_cert_ready() ? 0x5031355000000001ULL : 0ULL) ^
                    (eng->tp4_runtime.hfd_enabled()   ? 0x5031355000000002ULL : 0ULL) ^
                    (static_cast<uint64_t>(static_cast<int32_t>(eng->spec_verify_policy)) << 40) ^
                    ds41::early_work::startup_tag(ds41::early_work::mask()) ^
                    // DS41_PREFIX_RESUME: resume-capable protocol + level (0 when off -> unchanged digest).
                    ds41::prefix_resume::startup_proto_tag(
                        eng->prefix_resume_level, eng->prefix_park_enabled && eng->prefix_share_enabled,
                        eng->prefix_park_enabled) ^
                    // DS41_NVME_KV adds a boot vote and a command: every rank must have it, or none.
                    (ds41::nvme_kv::TierConfig::from_env().enabled ? 0x4E564B5600000001ULL : 0ULL) ^
                    // DS41_C1_MOE_PDL_REDASYNC: mid-K2 PDL + red.async C1 MoE overlap (0 when off -> unchanged digest).
                    ds41::c1::pdl_redasync_startup_tag(eng->tp4_runtime.c1_moe_pdl_redasync_enabled()) ^
                    // DS41_DSPARK_MOE_M3_PDL=1: opt-in 1-stream Dual-PDL DSpark MoE (0 when off -> v0.8.0 digest unchanged).
                    ds41::dspark_moe_m3_pdl_startup_tag(
                        eng->tp4_runtime.dspark_moe_m3_pdl_requested(),
                        eng->tp4_runtime.dspark_moe_m3_pdl_control_flags(),
                        eng->tp4_runtime.dspark_moe_m3_pdl_eligible_layer_mask(),
                        eng->tp4_runtime.dspark_moe_m3_pdl_layer_geometry_digest());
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
                    decode_rsag_min_bytes,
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
                            static_cast<float>(eng->tree_policy.cost.fork_row_ms))));
                local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                    &eff_min_free_mib, sizeof(eff_min_free_mib));
                local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                    &eng->c64_k0_min_slots, sizeof(eng->c64_k0_min_slots));
                local_agree.binary_digest_u64 = ds41::runtime::prefill_w2_startup_digest(
                    local_agree.binary_digest_u64);
                const uint64_t pf_tr_hw_digest = eng->tp4_runtime.prefill_transport_hw_digest();
                local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                    &pf_tr_hw_digest, sizeof(pf_tr_hw_digest));
                local_agree.binary_digest_u64 = ds41::prefill_cqsp64::fold_cqsp64_all_chunks_startup_digest(
                    local_agree.binary_digest_u64, ds41::prefill_cqsp64::env_cqsp64_all_chunks());
                local_agree.binary_digest_u64 = ds41::mhc_sharded::fold_startup_agreement(
                    local_agree.binary_digest_u64, ds41::mhc_sharded::env_shard_agreement());
                local_agree.binary_digest_u64 = ds41::prefill_swa_boundary::fold_startup_agreement(
                    local_agree.binary_digest_u64, eng->tp4_runtime.swa_boundary_ag_enabled());
                if (const int32_t m = ds41::prefix_resume::class_min_override_from_env(); m > 0) {
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64, &m, sizeof(m));
                }
                local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                    &ds41::prefill_slice::kProtocolTag, sizeof(ds41::prefill_slice::kProtocolTag));
                if (ds41::paired_32k::env_paired_32k_enabled()) {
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
                if (eng->c1_tree_cost_v2.enabled) {
                    const uint64_t tv2_digest = eng->c1_tree_cost_v2.digest_u64();
                    local_agree.binary_digest_u64 = fnv1a_update(local_agree.binary_digest_u64,
                        &tv2_digest, sizeof(tv2_digest));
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
                // A queued draft adds collectives to CMD_FORWARD. Reject mixed
                // binaries or incompatible graph modes before any request runs.
                if (eng->tp4_runtime.c1_pipeline() || eng->gumbel_top8_cfg.ingraph_ycont) {
                    const uint32_t mode = 0x34324200u | // "42B" + "42A" draft command semantics
                        (eng->tp4_runtime.c1_pipeline() ? 32u : 0u) |
                        (eng->tp4_runtime.cuda_graph_enabled() ? 1u : 0u) |
                        (env_def_on("DS41_DSPARK_GRAPH") ? 2u : 0u) |
                        (env_def_on("DS41_GRAPH_RING_ARGMAX") ? 4u : 0u) |
                        (ds41::dspark_p17f::env_dspark_fast_p17f() ? 8u : 0u) |
                        (env_def_on("DS41_DSPARK_RING_GRAPH") ? 16u : 0u);
                    local_agree.binary_digest_u64 = fnv1a_update(
                        local_agree.binary_digest_u64, &mode, sizeof(mode));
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
                local_agree.engram_digest_u64 = eng->engram_store.config_digest_u64();

                std::string agree_err;
                if (!eng->cluster.exchange_and_verify_startup_agreement(local_agree, &agree_err)) {
                    std::fprintf(stderr, "[ds41_engine] rank=%u FATAL: %s\n",
                                 cfg->rank, agree_err.c_str());
                    eng->engram_store.close();
                    eng->cluster.shutdown_and_close(cfg->rank == 0);
                    return DS41_ERR_INTERNAL;
                }
                const uint64_t agree_digest = ds41::startup_agreement_digest_u64(local_agree);
                eng->startup_digest = fnv1a_update(eng->startup_digest, &agree_digest, sizeof(agree_digest));
                if (ds41::paired_32k::env_paired_32k_enabled() &&
                    eng->max_prefill_chunk == ds41::paired_32k::kFullChunkTokens &&
                    cfg->world_size == ds41::kWorldSize) {
                    std::string p32k_err;
                    bool p32k_fatal = false;
                    eng->paired_32k_ready = eng->tp4_runtime.init_paired_32k_cluster_agreed(&p32k_err, &p32k_fatal);
                    if (p32k_fatal) {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%u FATAL: paired_32k post-admission commit failed: %s\n",
                            cfg->rank, p32k_err.c_str());
                        eng->engram_store.close();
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
            }

            // Pass 23A: Opt-in Rank-0 global 4-rank `DS41TRC2` live trace collector (`DS41_TRACE_DUMP_PATH`, strictly OFF by default!)
            if (cfg->rank == 0u) {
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
            }

            // Pass 14B: Startup Scratch, Pinned Engram Host Buffers & KV-Pool Pre-Touch
            // (`DS41_STARTUP_PRETOUCH=1`, default ON): eliminates +140 ms cold first-prompt
            // Linux/CUDA page-fault & cudaHostAlloc latency before reporting READY!
            if (ds41::engram::startup_pretouch_enabled_from_env()) {
                const auto t_pt = std::chrono::steady_clock::now();
                const size_t engram_touched_bytes =
                    eng->engram_store.pretouch_for_max_batch(eng->max_prefill_chunk);
                eng->cluster.pretouch_host_buffers();

                int kv_touched_pages = 0;
                auto& kvp = eng->tp4_runtime.kv_pool();
                cudaStream_t st = eng->tp4_runtime.stream();
                if (kvp.total_pages() > 0 && st != nullptr) {
                    const int est_entries = (eng->max_prefill_chunk * 5 + 1) / 2;
                    kv_touched_pages = std::min(
                        kvp.total_pages(),
                        ((est_entries + ds41::runtime::kKvPageTokens - 1) / ds41::runtime::kKvPageTokens) + 8);
                    if (kv_touched_pages > 0) {
                        const size_t p_toks = static_cast<size_t>(kv_touched_pages) * ds41::runtime::kKvPageTokens;
                        if (kvp.d_comp_kv_pool()) {
                            (void)cudaMemsetAsync(
                                kvp.d_comp_kv_pool(), 0,
                                p_toks * ds41::kHeadDim * sizeof(__nv_bfloat16), st);
                        }
                        if (kvp.d_comp_kv_fp4_pool()) {
                            (void)cudaMemsetAsync(
                                kvp.d_comp_kv_fp4_pool(), 0,
                                p_toks * ds41::kKvEntryBytes, st);
                        }
                        if (kvp.d_idx_k_pool()) {
                            (void)cudaMemsetAsync(
                                kvp.d_idx_k_pool(), 0,
                                p_toks * ds41::kIndexHeadDim * sizeof(__nv_bfloat16), st);
                        }
                        if (kvp.d_idx_k_packed_pool()) {
                            (void)cudaMemsetAsync(kvp.d_idx_k_packed_pool(), 0,
                                                  p_toks * ds41::kIndexKeyBytes, st);
                        }
                    }
                    if (kvp.d_win_ring() && kvp.max_slots() > 0 && kvp.num_layers() > 0) {
                        const size_t win_slot0_bytes =
                            static_cast<size_t>(kvp.num_layers()) * ds41::kSwaWindow *
                            ds41::kHeadDim * sizeof(__nv_bfloat16);
                        (void)cudaMemsetAsync(kvp.d_win_ring(), 0, win_slot0_bytes, st);
                    }
                    (void)cudaStreamSynchronize(st);
                }
                const double pt_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pt).count();
                std::fprintf(stderr,
                    "[ds41_engine] rank=%u startup pre-touch complete (%.2f ms, engram_pf=%.1f MiB, kv_pages=%d)\n",
                    cfg->rank, pt_ms, static_cast<double>(engram_touched_bytes) / (1024.0 * 1024.0),
                    kv_touched_pages);
            }

            // All TP4 ranks agreed on the opt-out before reaching this point.
            if (prewarm_cqsp64) {
                std::string prewarm_err;
                if (!ds41::runtime::prewarm_prefill_resources ||
                    !ds41::runtime::prewarm_prefill_resources(eng->tp4_runtime, &prewarm_err)) {
                    std::fprintf(stderr, "[ds41_engine] rank=%u CQSP-64 prewarm failed: %s\n",
                                 cfg->rank, prewarm_err.c_str());
                    eng->engram_store.close();
                    eng->cluster.shutdown_and_close(cfg->rank == 0);
                    return DS41_ERR_INTERNAL;
                }
            }

            // Calibrate MeasuredStepCurve with real GB10 M=1..96 curve + active drafter latency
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
                eng->tp4_weights.has_cert_int8_head() ? "0ulp-on" : "bf16",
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
            if (eng->wpr_no_stale_promo || eng->c1_dual_conf_cfg.enabled ||
                eng->c1_c2t_calib_cfg.enabled || eng->w4_prune_stats) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%u/%u wave4_tree_prune wpr_no_stale_promo=%d dual_conf_cutoff=%d(c=%.4f,p=%.4f,max_temp=%.4f) c2t_calib=%d stats=%d\n",
                    cfg->rank, cfg->world_size,
                    eng->wpr_no_stale_promo ? 1 : 0,
                    eng->c1_dual_conf_cfg.enabled ? 1 : 0,
                    eng->c1_dual_conf_cfg.c_thresh,
                    eng->c1_dual_conf_cfg.p_thresh,
                    eng->c1_dual_conf_cfg.max_temp,
                    eng->c1_c2t_calib_cfg.enabled ? 1 : 0,
                    eng->w4_prune_stats ? 1 : 0);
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
                eng->cluster.shutdown_and_close(cfg->rank == 0);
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

        if (eng->use_tp4_runtime) {
            if (!ds41::nvme_kv::TierConfig::from_env().enabled) {
                nvme_kv_note_leftover(eng.get());
            } else if (!nvme_kv_open(eng.get())) {
                eng->engram_store.close();
                eng->cluster.shutdown_and_close(cfg->rank == 0);
                return DS41_ERR_INTERNAL;
            }
        }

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
    engine->log_w4_prune_stats("shutdown");
    // Pass 16B: Atomically persist cross-session SpecMemory on rank 0 before teardown
    if (engine->cfg.rank == 0 && engine->spec_mem_enabled &&
        !engine->spec_mem_path.empty() && engine->spec_memory.stats().total_ingested_tokens > 0u) {
        const std::string pdir = dirname_of(engine->spec_mem_path);
        if (!pdir.empty() && pdir != ".") {
            (void)::mkdir(pdir.c_str(), 0755);
        }
        (void)engine->spec_memory.save_atomic(engine->spec_mem_path);
    }
    abandon_prefill_slice_locked(engine);
    nvme_kv_close(engine); // before CMD_SHUTDOWN: rank 0 may still send spills
    // Stop Engram background prefetch threads BEFORE tearing down RoCE / Sparknet transport!
    engine->engram_store.close();
    // Rank 0 notifies workers with CMD_SHUTDOWN before tearing down RoCE / CUDA state!
    engine->cluster.shutdown_and_close(engine->cfg.rank == 0);
    engine->nvme_kv.reset(); // its thread reads KV pages: stop it before the runtime goes away
    engine->reqs.clear();
    engine->vision_encoder.release();
    engine->worker_vis_slab.reset();
    engine->tp4_runtime.destroy();
    engine->tp4_weights.release();
    engine->gpu.destroy();
    delete engine;
}

ds41_status_t ds41_engine_info(const ds41_engine_t* engine, ds41_engine_info_t* out_info) {
    if (!engine || !out_info) return DS41_ERR_INVALID_ARG;
    std::memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = DS41_ABI_VERSION;
    const bool vis_cap = engine->vision_enabled &&
                         (!engine->use_tp4_runtime || engine->cfg.rank != 0 || engine->vision_encoder.is_ready());
    out_info->capabilities = DS41_CAP_LOSSLESS_0ULP | DS41_CAP_REUSE_EXACT |
                             DS41_CAP_DSPARK_NATIVE | DS41_CAP_SKELETON_SAM |
                             DS41_CAP_CONF_ROW_ALLOC | DS41_CAP_SHORT_PF_INTERLV |
                             DS41_CAP_ENGRAM_DRAFT_PF | DS41_CAP_WEIGHTLESS_GLP |
                             (vis_cap ? DS41_CAP_VISION_PACK_1214 : 0ULL);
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
        (vis_cap && engine->use_tp4_runtime && engine->cfg.rank == 0 && engine->vision_encoder.weights().zero_copy)
            ? 1u
            : 0u;
    std::snprintf(out_info->engine_name, sizeof(out_info->engine_name), "%s", engine->engine_name.c_str());
    return DS41_OK;
}

static ds41_status_t ds41_engine_submit_internal(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    ds41_image_ref_t* images,
    size_t num_images
) {
    const bool has_vision = (num_images > 0u);
    if (!engine || !params || (!prompt_tokens && prompt_len > 0)) {
        std::fprintf(stderr, "[ds41_engine] submit rejected: null engine/params/prompt_tokens (prompt_len=%zu)\n", prompt_len);
        return DS41_ERR_INVALID_ARG;
    }
    if (has_vision && (!prompt_tokens || !images || prompt_len == 0u)) {
        return DS41_ERR_INVALID_ARG;
    }
    if (engine->cfg.rank != 0 && engine->cluster.is_active()) {
        std::fprintf(stderr, "[ds41_engine] submit rejected: non-zero rank=%u cannot accept requests\n", engine->cfg.rank);
        return DS41_ERR_INVALID_ARG;
    }
    if (has_vision) {
        if (!engine->vision_enabled || (engine->use_tp4_runtime && !engine->vision_encoder.is_ready())) {
            std::fprintf(stderr, "[ds41_engine] submit_vl rejected req=%llu: vision is disabled or not ready (start with --vision)\n",
                         static_cast<unsigned long long>(params->request_id));
            return DS41_ERR_INVALID_ARG;
        }
    }

    // Step 0 Fix A: Enforce exact TP4 lossless sampling contract (fail-closed on unsupported top_p/top_k at T>0)
    const char* sample_err = nullptr;
    if (!ds41::validate_tp4_sampling_contract(params->temperature, params->top_p, params->top_k, &sample_err)) {
        std::fprintf(stderr,
            "[ds41_engine] submit rejected req=%llu: %s (temp=%.4f top_p=%.4f top_k=%d)\n",
            static_cast<unsigned long long>(params->request_id),
            sample_err ? sample_err : "invalid sampling params",
            params->temperature, params->top_p, params->top_k);
        return DS41_ERR_INVALID_ARG;
    }
    if (params->max_tokens <= 0) {
        std::fprintf(stderr,
            "[ds41_engine] submit rejected req=%llu: max_tokens=%d must be > 0\n",
            static_cast<unsigned long long>(params->request_id), params->max_tokens);
        return DS41_ERR_INVALID_ARG;
    }

    const uint64_t max_model_len = engine->cfg.max_model_len
        ? static_cast<uint64_t>(engine->cfg.max_model_len)
        : static_cast<uint64_t>(ds41::kMaxCtx);
    const uint64_t kv_pool_tokens = (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized())
        ? static_cast<uint64_t>(engine->tp4_runtime.kv_pool().kv_pool_tokens())
        : (engine->cfg.kv_pool_tokens ? static_cast<uint64_t>(engine->cfg.kv_pool_tokens) : 524288ULL);
    // Empty TP4 prompts acquire a BOS token below.
    const uint64_t req_prompt = (engine->use_tp4_runtime && !prompt_len) ? 1u : prompt_len;
    const uint64_t req_max_tok = static_cast<uint64_t>(params->max_tokens);

    if (req_prompt > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        req_prompt >= max_model_len ||
        req_max_tok > (max_model_len - req_prompt)) {
        std::fprintf(stderr,
            "[ds41_engine] submit rejected req=%llu: prompt_len=%llu + max_tokens=%llu exceeds max_model_len=%llu\n",
            static_cast<unsigned long long>(params->request_id),
            static_cast<unsigned long long>(req_prompt),
            static_cast<unsigned long long>(req_max_tok),
            static_cast<unsigned long long>(max_model_len));
        return DS41_ERR_INVALID_ARG;
    }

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
        // DS41_PREFIX_XMODAL=0: image requests prefill cold and leave nothing behind, as before.
        const bool prefix_ok = !has_vision || engine->prefix_xmodal_enabled;

        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->reqs.size() >= engine->cfg.max_slots) {
            std::fprintf(stderr,
                "[ds41_engine] submit rejected req=%llu: active_slots=%zu >= max_slots=%u\n",
                static_cast<unsigned long long>(params->request_id),
                engine->reqs.size(), engine->cfg.max_slots);
            return DS41_ERR_ADMISSION;
        }
        if (engine->reqs.count(params->request_id) || engine->pending_out.count(params->request_id)) {
            std::fprintf(stderr,
                "[ds41_engine] submit rejected req=%llu: duplicate request_id\n",
                static_cast<unsigned long long>(params->request_id));
            return DS41_ERR_INVALID_ARG;
        }

        if (req_prompt + req_max_tok > kv_pool_tokens) return DS41_ERR_ADMISSION;
        if (engine->use_tp4_runtime) {
            for (size_t i = 0; i < prompt_len; ++i) {
                if (prompt_tokens[i] < 0 || prompt_tokens[i] >= ds41::kVocabSize) return DS41_ERR_INVALID_ARG;
            }
        }

        // Images that still need rows when prefill starts at `start` (DS41_PREFIX_XMODAL: an image
        // entirely inside the reused prefix is neither encoded nor sent).
        auto image_needed = [&](size_t i, int32_t start) { return img_marks[i].end() > start; };
        auto needed_vis_bytes = [&](int32_t start) {
            size_t rows = 0u;
            for (size_t i = 0u; i < num_images; ++i) {
                if (image_needed(i, start)) rows += static_cast<size_t>(images[i].span_len);
            }
            return rows * static_cast<size_t>(ds41::kHiddenSize) * sizeof(uint16_t);
        };
        // Watchdog-safe aggregate vision slab & live MemAvailable admission plus a check that every
        // needed image has pixel data. Runs before any slot mutation or ViT encoding, and again if
        // a planned reuse fell back to an earlier start.
        auto admit_images = [&](int32_t start) -> ds41_status_t {
            bool have_data = true;
            for (size_t i = 0u; i < num_images; ++i) {
                images[i].result = 0u;
                if (image_needed(i, start) && !images[i].patches_f32 && !images[i].features_bf16) {
                    images[i].result = DS41_IMAGE_NEEDED;
                    have_data = false;
                }
            }
            if (!have_data) return DS41_ERR_IMAGE_DATA;
            const size_t vis_slab_bytes = needed_vis_bytes(start);
            if (vis_slab_bytes == 0u || !engine->use_tp4_runtime) return DS41_OK;
            uint64_t outstanding_vis_bytes = 0ULL;
            for (const auto& [_, existing] : engine->reqs) {
                outstanding_vis_bytes += static_cast<uint64_t>(existing.vis_embeds.nbytes);
            }
            if (outstanding_vis_bytes + static_cast<uint64_t>(vis_slab_bytes) >
                ds41::vision::kVisionMaxOutstandingSlabBytes) {
                std::fprintf(stderr,
                    "[ds41_engine] submit_vl rejected req=%llu: outstanding vision slabs %llu + %zu > %llu cap\n",
                    static_cast<unsigned long long>(params->request_id),
                    static_cast<unsigned long long>(outstanding_vis_bytes),
                    vis_slab_bytes,
                    static_cast<unsigned long long>(ds41::vision::kVisionMaxOutstandingSlabBytes));
                return DS41_ERR_OOM_FLOOR;
            }
            size_t avail_mib = 0u;
            if (read_proc_memavailable_mib(avail_mib)) {
                const uint64_t floor_mib = ds41::resolve_min_free_ram_mib(engine->cfg.min_free_ram_mib);
                // Budget GPU slab + 2x host staging + TCP sync buffer + 64 MiB headroom
                const size_t total_staging_bytes = vis_slab_bytes * 4u;
                const size_t need_mib = (total_staging_bytes + 1048575u) / 1048576u + 64u;
                if (avail_mib < floor_mib + need_mib) {
                    std::fprintf(stderr,
                        "[ds41_engine] submit_vl rejected req=%llu: MemAvailable=%zu MiB < floor(%llu)+need(%zu) MiB\n",
                        static_cast<unsigned long long>(params->request_id),
                        avail_mib, static_cast<unsigned long long>(floor_mib), need_mib);
                    return DS41_ERR_OOM_FLOOR;
                }
            }
            return DS41_OK;
        };

        // DS41_NVME_KV: bring a stored conversation back as a parked slot if that beats everything
        // in memory. The lookup below then treats it like any other parked slot.
        if (engine->nvme_kv && !has_vision && prompt_len > 0 &&
            !nvme_kv_maybe_restore_locked(engine, prompt_tokens, prompt_len, req_prompt, req_max_tok, kv_pool_tokens)) {
            return DS41_ERR_INTERNAL;
        }

        // Task D: Check for exact parked-slot prefix match BEFORE any LRU eviction!
        // DS41_PREFIX_XMODAL: text and image prompts may reuse each other's prefix, up to the first
        // differing image or vision-chunk boundary (include/ds41_prefix_image.hpp reuse_cap).
        const bool vis_class_matters =
            engine->use_tp4_runtime && engine->vision_enabled && engine->tp4_runtime.vision_chunk_changes_dispatch();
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
        if (prefix_ok && engine->use_tp4_runtime && engine->prefix_park_enabled && prompt_len > 0 &&
            prompt_len <= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            const ds41::prefix_resume::DispatchThresholds gate_disp =
                prefix_dispatch_thresholds(engine);
            ds41::ParkedSlotPrefixManager::MatchResult gated{};
            ds41::prefix_resume::CkptGate gated_reason = ds41::prefix_resume::CkptGate::kAllow;
            park_match = engine->parked_mgr.find_longest_match_if(
                prompt_tokens, prompt_len,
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
                        prov, gate_disp, img_marks);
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

        // DS41_PREFIX_RESUME: if the prompt diverges from a parked slot before its checkpoints,
        // plan an exact cone resume into a FRESH slot that shares the donor's compressed pages
        // (rank 0 decides; the plan travels inside CMD_ADOPT_PARKED). The donor stays parked, so
        // later exact hits on it survive. Used only when strictly cheaper than the checkpoint
        // match (never against an exact full-prompt hit); otherwise the existing path is untouched.
        const ds41::ParkedSlotPrefixManager::MatchResult park_match_ckpt = park_match;
        ds41::prefix_resume::Plan resume_plan{};
        int32_t resume_donor = -1;
        bool resume_unsafe = false;
        if (prefix_ok && engine->use_tp4_runtime && engine->prefix_park_enabled &&
            engine->prefix_resume_level > 0 && engine->batch_invariant_exact && prompt_len > 0 &&
            prompt_len <= static_cast<size_t>(std::numeric_limits<int32_t>::max()) &&
            !(park_match.found && park_match.exact_full_prompt)) {
            namespace pr = ds41::prefix_resume;
            const auto cands = engine->parked_mgr.lcp_candidates(
                prompt_tokens, prompt_len, pr::kEncoderCone + pr::kGranule);
            uint64_t best_lru = 0u;
            const pr::DispatchThresholds disp = prefix_dispatch_thresholds(engine);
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
            if (resume_plan.found) park_match = ds41::ParkedSlotPrefixManager::MatchResult{};
        }
        // DS41_PREFIX_SHARE: serve a checkpoint hit in a fresh child slot that shares the donor's
        // pages and copies its snapshot, so the parked donor survives for other requests
        // (concurrent turns, side requests, retries). Falls back to the consuming adoption.
        bool share_plan = false;
        auto compute_share_plan = [&]() {
            bool snap_ok = false, hist_ok = false;
            if (park_match.found && static_cast<size_t>(park_match.slot_id) < engine->slot_checkpoints.size() &&
                park_match.ckpt_id >= 0 && park_match.ckpt_id < ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot) {
                const auto& snap = engine->slot_checkpoints[static_cast<size_t>(park_match.slot_id)]
                                                           [static_cast<size_t>(park_match.ckpt_id)];
                snap_ok = ds41::prefix_resume::share_snapshot_eligible(
                    snap.valid(), snap.resident_in_place, snap.seq_len, park_match.hit_len);
                hist_ok = engine->slot_history[static_cast<size_t>(park_match.slot_id)].size() >=
                          static_cast<size_t>(park_match.hit_len);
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
        // Drop the resume and restore the checkpoint match (if its slot is still parked); the
        // restored match is served by a share when possible, else by a safe consuming adoption.
        auto abandon_resume = [&]() {
            resume_plan = ds41::prefix_resume::Plan{};
            resume_donor = -1;
            park_match = (park_match_ckpt.found && engine->parked_mgr.is_parked(park_match_ckpt.slot_id))
                ? park_match_ckpt : ds41::ParkedSlotPrefixManager::MatchResult{};
            compute_share_plan();
            drop_unsafe_consuming();
        };
        if (has_vision) {
            const ds41_status_t st = admit_images(
                resume_plan.found ? resume_plan.replay_start : (park_match.found ? park_match.hit_len : 0));
            if (st != DS41_OK) return st;
        }

        // Reserve the entire declared lifetime. Primary verification is bounded
        // by remaining_tokens (root included), so rejected drafts fit inside
        // this reservation. Optional private fork tails are checked at dispatch.
        // A resume child gets a fresh slot whose first keep_len positions are the donor's
        // physical pages: those pages and tokens are not charged twice (no sink page: the
        // write redirect uses the -1 page sentinel).
        const auto* pool = engine->use_tp4_runtime ? &engine->tp4_runtime.kv_pool() : nullptr;
        auto make_budget = [&]() {
            ds41::KvAdmissionBudget b;
            for (const auto& [_, existing] : engine->reqs) {
                if (existing.cancelled) continue; // still charged in pool->used_pages()
                b.reserve(pool, existing.slot_id, existing.prompt.size(), existing.params.max_tokens);
            }
            if (resume_plan.found) {
                b.reserve(pool, -1, req_prompt, req_max_tok);
                b.pages -= ds41::prefix_resume::shared_pages_for(resume_plan.keep_len);
            } else if (share_plan) {
                b.reserve(pool, -1, req_prompt, req_max_tok);
                b.pages -= ds41::prefix_resume::shared_pages_for(park_match.hit_len);
            } else {
                b.reserve(pool, park_match.found ? park_match.slot_id : -1, req_prompt, req_max_tok);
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

        // A matched slot already owns its pages. Restoring a shorter checkpoint
        // returns any trailing pages before the first append. A resume donor is never evicted
        // to make room for its own child: if nothing else can go, the resume is abandoned.
        while (!budget.fits(pool, kv_pool_tokens, other_parked_kv())) {
            const int32_t keep = park_match.found ? park_match.slot_id : resume_donor;
            const int32_t victim = engine->parked_mgr.select_lru_evict_slot(keep);
            if (victim < 0) {
                if (resume_plan.found) {
                    abandon_resume();
                    budget = make_budget();
                    continue;
                }
                if (share_plan) {
                    share_plan = false; // the consuming adoption needs fewer pages
                    drop_unsafe_consuming();
                    budget = make_budget();
                    continue;
                }
                std::fprintf(stderr, "[ds41_engine] submit rejected req=%llu: insufficient KV capacity\n",
                    static_cast<unsigned long long>(params->request_id));
                return DS41_ERR_ADMISSION;
            }
            if (!evict_parked_slot_lockstep_locked(engine, victim)) return DS41_ERR_INTERNAL;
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
                try {
                    if (!reset_slot_lockstep_locked(eng, slot) &&
                        static_cast<size_t>(slot) < eng->slot_in_use.size()) {
                        eng->slot_in_use[static_cast<size_t>(slot)] = 0u;
                    }
                } catch (...) {
                    if (static_cast<size_t>(slot) < eng->slot_in_use.size()) {
                        eng->slot_in_use[static_cast<size_t>(slot)] = 0u;
                    }
                }
            }
            void release() noexcept { slot = -1; }
        } resume_child_guard{engine, -1};
        if (resume_plan.found) {
            int32_t child = alloc_slot_locked(engine);
            if (child < 0) {
                const int32_t victim = engine->parked_mgr.select_lru_evict_slot(resume_donor);
                if (victim >= 0) {
                    if (!evict_parked_slot_lockstep_locked(engine, victim)) return DS41_ERR_INTERNAL;
                    child = alloc_slot_locked(engine);
                }
            }
            bool committed = false;
            if (child >= 0) {
                resume_child_guard.slot = child;
                if (!resume_child_from_parked_lockstep_locked(engine, child, resume_donor, resume_plan, &committed)) {
                    // Fatal on every rank (vote transport or a rollback failed somewhere): no lockstep
                    // broadcast into a failed mesh; drop the child locally and abort.
                    resume_child_guard.release();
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
                    "replay_from=%d rows=%d first_chunk=%d\n",
                    static_cast<unsigned long long>(params->request_id), child, resume_donor, resume_plan.level,
                    resume_plan.prompt_len, resume_plan.lcp, resume_plan.keep_len, resume_plan.replay_start,
                    resume_plan.replay_rows(), resume_plan.first_chunk);
            } else {
                // Fallback to the RESUME=0 path (the donor was never modified).
                abandon_resume();
                // The checkpoint path below may need more pages than the resume did.
                budget = make_budget();
                while (!budget.fits(pool, kv_pool_tokens, other_parked_kv())) {
                    const int32_t victim = engine->parked_mgr.select_lru_evict_slot(
                        park_match.found ? park_match.slot_id : -1);
                    if (victim < 0) {
                        std::fprintf(stderr, "[ds41_engine] submit rejected req=%llu: insufficient KV capacity\n",
                            static_cast<unsigned long long>(params->request_id));
                        return DS41_ERR_ADMISSION;
                    }
                    if (!evict_parked_slot_lockstep_locked(engine, victim)) return DS41_ERR_INTERNAL;
                }
            }
        }
        bool shared_parked = false;
        if (!resumed_parked && share_plan && park_match.found && engine->parked_mgr.is_parked(park_match.slot_id)) {
            const int32_t donor = park_match.slot_id;
            int32_t child = alloc_slot_locked(engine);
            if (child < 0) {
                const int32_t victim = engine->parked_mgr.select_lru_evict_slot(donor);
                if (victim >= 0) {
                    if (!evict_parked_slot_lockstep_locked(engine, victim)) return DS41_ERR_INTERNAL;
                    child = alloc_slot_locked(engine);
                }
            }
            bool committed = false;
            if (child >= 0) {
                resume_child_guard.slot = child;
                if (!share_child_from_parked_lockstep_locked(engine, child, donor, park_match.ckpt_id,
                                                             park_match.hit_len, &committed)) {
                    resume_child_guard.release();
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
                // Fall back to the consuming adoption (the donor was never modified).
                share_plan = false;
                drop_unsafe_consuming();
                budget = make_budget();
                while (!budget.fits(pool, kv_pool_tokens, other_parked_kv())) {
                    const int32_t victim = engine->parked_mgr.select_lru_evict_slot(donor);
                    if (victim < 0) {
                        std::fprintf(stderr, "[ds41_engine] submit rejected req=%llu: insufficient KV capacity\n",
                            static_cast<unsigned long long>(params->request_id));
                        return DS41_ERR_ADMISSION;
                    }
                    if (!evict_parked_slot_lockstep_locked(engine, victim)) return DS41_ERR_INTERNAL;
                }
            }
        }
        // A cold prefill needs more pages than the checkpoint continuation it replaces: re-run
        // the admission budget for it (evicting LRU parked slots) before allocating.
        auto ensure_cold_budget = [&]() -> ds41_status_t {
            budget = make_budget();
            while (!budget.fits(pool, kv_pool_tokens, other_parked_kv())) {
                const int32_t victim = engine->parked_mgr.select_lru_evict_slot();
                if (victim < 0) {
                    std::fprintf(stderr, "[ds41_engine] submit rejected req=%llu: insufficient KV capacity\n",
                        static_cast<unsigned long long>(params->request_id));
                    return DS41_ERR_ADMISSION;
                }
                if (!evict_parked_slot_lockstep_locked(engine, victim)) return DS41_ERR_INTERNAL;
            }
            return DS41_OK;
        };
        if (!resumed_parked && !shared_parked && park_match.found) {
            // Pages may have been unshared by evictions above: re-check right before adopting.
            drop_unsafe_consuming();
            if (!park_match.found) {
                const ds41_status_t st = ensure_cold_budget();
                if (st != DS41_OK) return st;
            }
        }
        if (!resumed_parked && !shared_parked && park_match.found) {
            bool adopt_committed = false;
            if (!adopt_parked_slot_lockstep_locked(
                    engine, park_match.slot_id, park_match.ckpt_id, park_match.hit_len, &adopt_committed)) {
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
                const ds41_status_t st = ensure_cold_budget();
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
        if (engine->nvme_kv && adopted_parked) {
            nvme_kv_note_hit_locked(engine, resumed_parked ? resume_donor : park_match.slot_id);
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
            ~SlotRollbackGuard() noexcept {
                if (!eng || slot < 0) return;
                if (need_lockstep_reset) {
                    try {
                        if (!reset_slot_lockstep_locked(eng, slot) &&
                            static_cast<size_t>(slot) < eng->slot_in_use.size()) {
                            eng->slot_in_use[static_cast<size_t>(slot)] = 0u;
                        }
                    } catch (...) {
                        if (static_cast<size_t>(slot) < eng->slot_in_use.size()) {
                            eng->slot_in_use[static_cast<size_t>(slot)] = 0u;
                        }
                    }
                } else if (static_cast<size_t>(slot) < eng->slot_in_use.size()) {
                    eng->slot_in_use[static_cast<size_t>(slot)] = 0u;
                }
            }
            void disarm() noexcept { slot = -1; }
        } slot_guard{engine, slot_id, adopted_parked};
        resume_child_guard.release(); // slot_guard owns the resumed child from here on

        // Only encode vision spans AFTER all parameter, span, slot, KV, and RAM-floor checks succeed,
        // and only those that prefill still has to read.
        DeviceVisionSlab vis_slab;
        if (has_vision) {
            const int32_t start = resumed_parked ? resume_plan.replay_start
                                                 : (adopted_parked ? park_match.hit_len : 0);
            const ds41_status_t ast = admit_images(start);
            if (ast != DS41_OK) return ast;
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
                if (!vis_slab.alloc(vis_slab_bytes)) return DS41_ERR_OOM_FLOOR;
                cudaStream_t vs = engine->tp4_runtime.stream();
                const size_t row_elems = static_cast<size_t>(ds41::kHiddenSize);
                size_t row_off = 0u;
                for (size_t i = 0u; i < num_images; ++i) {
                    if (!image_needed(i, start)) continue;
                    auto& im = images[i];
                    auto* dst = static_cast<__nv_bfloat16*>(vis_slab.ptr) + row_off * row_elems;
                    const size_t nbytes = static_cast<size_t>(im.span_len) * row_elems * sizeof(uint16_t);
                    row_off += im.span_len;
                    const bool verify = im.features_bf16 && im.patches_f32 && (im.flags & DS41_IMAGE_FLAG_VERIFY);
                    if (im.features_bf16 && !verify) {
                        if (cudaMemcpy(dst, im.features_bf16, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                            return DS41_ERR_INTERNAL;
                        }
                        im.result = DS41_IMAGE_CACHED;
                        continue;
                    }
                    ds41::vision::VisionGrid1214 grid{im.n_vit_h, im.n_vit_w};
                    std::string enc_err;
                    if (!engine->vision_encoder.encode_span_from_host_patches(
                            im.patches_f32, grid, dst, vs, ds41::vision::VisionConfig1214{}, &enc_err)) {
                        std::fprintf(stderr, "[ds41_engine] submit_vl encode image[%zu] failed: %s\n", i, enc_err.c_str());
                        return DS41_ERR_INTERNAL;
                    }
                    im.result = DS41_IMAGE_ENCODED;
                    if (im.features_out || verify) {
                        std::vector<uint16_t> tmp;
                        if (!im.features_out) tmp.resize(nbytes / sizeof(uint16_t));
                        uint16_t* host = im.features_out ? im.features_out : tmp.data();
                        if (cudaStreamSynchronize(vs) != cudaSuccess ||
                            cudaMemcpy(host, dst, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                            return DS41_ERR_INTERNAL;
                        }
                        if (verify) {
                            const bool same = std::memcmp(host, im.features_bf16, nbytes) == 0;
                            std::fprintf(stderr, "[ds41_engine] vision_feature_verify req=%llu image=%zu rows=%u %s\n",
                                         static_cast<unsigned long long>(params->request_id), i, im.span_len,
                                         same ? "match" : "MISMATCH");
                        }
                    }
                }
                if (cudaStreamSynchronize(vs) != cudaSuccess) {
                    return DS41_ERR_INTERNAL;
                }
            }
        }

        ActiveReq r;
        r.params = *params;
        if (engine->c1_routing_tree && engine->moe_tetris_cfg.enabled)
            r.route_history = std::make_unique<ds41::routing::History>();
        if (r.params.top_k < 0) r.params.top_k = 0;
        r.slot_id = slot_id;
        if (prompt_len > 0) {
            r.prompt.assign(prompt_tokens, prompt_tokens + prompt_len);
            const size_t tail_len = std::min<size_t>(prompt_len, 65536u);
            const int32_t* tail_ptr = prompt_tokens + (prompt_len - tail_len);
            r.sam.append_tokens(tail_ptr, tail_len);
            r.copy_drafter.add_source_tokens(tail_ptr, tail_len);
        } else if (engine->use_tp4_runtime) {
            r.prompt.push_back(ds41::kBosTokenId);
            const int32_t bos = ds41::kBosTokenId;
            r.sam.append_tokens(&bos, 1);
            r.copy_drafter.add_source_tokens(&bos, 1);
        }
        r.margin_irls.reset(static_cast<uint32_t>(r.prompt.size()), /*warm_start=*/true);
        r.spec_state.reset(
            engine->prop_cal_cfg,
            engine->batch_invariant_exact && engine->tage_ras_cfg.enabled,
            engine->tage_ras_cfg,
            engine->oco_gumbel_cfg,
            engine->hfd_think_guard_cfg,
            engine->static_spec_cost,
            engine->c1_tree_cost_v2);
        r.propcal_p19c.reset(engine->propcal_p19c_cfg);
        r.sam_cal_p19c.reset();
        if (resumed_parked) {
            r.prefill_done = resume_plan.replay_start;
            r.next_pos = resume_plan.replay_start;
            r.resume_first_chunk = resume_plan.first_chunk;
            r.resume_no_park = resume_unsafe;
            r.exact_prefix_hit_pending_sample = false;
            r.prompt_ckpt_len = 0;
            r.prefix_kind = DS41_PREFIX_KIND_RESUME;
            r.prefix_reused = resume_plan.replay_start;
            r.share_link = {resume_donor, engine->parked_mgr.parked_serial(resume_donor),
                            ds41::prefix_resume::shared_prefix_tokens(resume_plan.keep_len)};
        } else if (adopted_parked) {
            r.prefill_done = park_match.hit_len;
            r.next_pos = park_match.hit_len;
            r.exact_prefix_hit_pending_sample = park_match.exact_full_prompt;
            // Gate-approved continuation: the first chunk is sized so every chunk stays in the
            // full-chunk dispatch class (same mechanism as a resume's lead-in chunk).
            if (!park_match.exact_full_prompt && park_gate.allowed() && park_gate.first_chunk > 0) {
                r.resume_first_chunk = park_gate.first_chunk;
            }
            // A shared child holds no snapshot of its own: the donor keeps the checkpoint.
            r.prompt_ckpt_len = (!shared_parked && park_match.ckpt_id == 0) ? park_match.hit_len : 0;
            if (shared_parked) {
                r.share_link = {park_match.slot_id, engine->parked_mgr.parked_serial(park_match.slot_id),
                                ds41::prefix_resume::shared_prefix_tokens(park_match.hit_len)};
            }
            r.prefix_kind = park_match.exact_full_prompt ? DS41_PREFIX_KIND_EXACT : DS41_PREFIX_KIND_CKPT;
            r.prefix_reused = park_match.hit_len;
            // DS41_PREFIX_CANCEL_PARK: copied snapshots the adoption kept (status quo before this
            // request). adopt_parked_slot_lockstep_locked already dropped resident ones and any
            // beyond hit_len, so these hold exactly [0, seq_len) of untouched state.
            if (static_cast<size_t>(slot_id) < engine->slot_checkpoints.size()) {
                for (int c = 0; c < 2 && c < ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot; ++c) {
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
        {
            auto& ps = engine->prefix_stats;
            switch (r.prefix_kind) {
                case DS41_PREFIX_KIND_EXACT:  ps.exact_hits++; break;
                case DS41_PREFIX_KIND_CKPT:   ps.ckpt_hits++; break;
                case DS41_PREFIX_KIND_RESUME: ps.resume_hits++; break;
                default:                      ps.misses++; break;
            }
            const uint64_t reused = static_cast<uint64_t>(std::max(0, r.prefix_reused));
            const uint64_t total = static_cast<uint64_t>(r.prompt.size());
            ps.reused_tokens_total += reused;
            ps.prefilled_tokens_total += (total > reused) ? (total - reused) : 0u;
        }
        engine->reqs.emplace(params->request_id, std::move(r));
        slot_guard.disarm();
        engine->metrics.active_slots = static_cast<uint32_t>(engine->reqs.size());
        return DS41_OK;
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_submit(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len
) {
    try {
        return ds41_engine_submit_internal(engine, params, prompt_tokens, prompt_len, nullptr, 0u);
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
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
        return ds41_engine_submit_internal(engine, params, prompt_tokens, prompt_len, refs.data(), num_images);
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
    try {
        if (num_images == 0u) return ds41_engine_submit(engine, params, prompt_tokens, prompt_len);
        if (!images) return DS41_ERR_INVALID_ARG;
        return ds41_engine_submit_internal(engine, params, prompt_tokens, prompt_len, images, num_images);
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_cancel(ds41_engine_t* engine, uint64_t request_id) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        auto it = engine->reqs.find(request_id);
        if (it == engine->reqs.end()) return DS41_ERR_NOT_FOUND;
        it->second.cancelled = true;
        // Pass 27D: Fail-closed explicit flush of any pending coalesced truncate on cancel!
        if (engine->cluster.is_active() && engine->cfg.rank == 0 && engine->cluster.has_pending_truncate()) {
            if (!engine->cluster.flush_pending_truncate()) return DS41_ERR_INTERNAL;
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
        abandon_prefill_slice_locked(engine);
        // First: a running spill reads the slots and their fault words.
        nvme_kv_cancel_slot(engine->nvme_kv, -1);
        if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
            (void)cudaDeviceSynchronize();
            engine->tp4_runtime.set_next_vision_inject(nullptr);
            // Slots are freed below without a reset, which would clear these.
            for (int s = 0; s < ds41::kMaxSlots; ++s) engine->tp4_runtime.clear_slot_state_fault(s);
            engine->tp4_runtime.set_next_vision_class(false);
        }
        engine->worker_staged_vis_seq = 0u;
        engine->reqs.clear();
        engine->pending_out.clear();
        engine->worker_vis_slab.reset();
        engine->worker_vis_positions.clear();
        engine->rank0_vis_bcast_host.clear();
        std::fill(engine->slot_in_use.begin(), engine->slot_in_use.end(), 0u);
        engine->metrics.active_slots = 0u;
        engine->metrics.kv_used_tokens = 0u;
        return DS41_OK;
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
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
    try {
        if (engine->pin_cpu_core >= 0 && !engine->step_thread_pinned.load(std::memory_order_relaxed)) {
            if (!engine->step_thread_pinned.exchange(true, std::memory_order_acq_rel)) {
                (void)pin_current_thread_to_cpu(engine->pin_cpu_core, engine->cfg.rank);
            }
        }
        std::lock_guard<std::mutex> lk(engine->mu);
        *out_count = 0;

        // Workers (Ranks 1..3) execute lockstep commands received from Rank 0
        if (engine->cfg.rank != 0 && engine->cluster.is_active()) {
            return step_worker_locked(engine);
        }

        drain_pending_locked(engine, out_tokens, max_out_tokens, out_count);
        if (engine->reqs.empty()) {
            // Pass 27D: Fail-closed explicit flush before returning idle!
            if (engine->cluster.is_active() && engine->cfg.rank == 0 && engine->cluster.has_pending_truncate()) {
                if (!engine->cluster.flush_pending_truncate()) return DS41_ERR_INTERNAL;
            }
            return DS41_OK;
        }
        if (*out_count >= max_out_tokens) return DS41_OK;

        auto& produced = engine->decode_scratch.step_produced;
        produced.clear();
        struct EarlySinkScope {
            ds41_engine_t* e;
            ~EarlySinkScope() { e->early_fn = nullptr; e->early_user = nullptr; }
        } early_scope{engine};
        engine->early_fn = engine->early_publish_enabled ? on_early : nullptr;
        engine->early_user = user;
        engine->early_step_tokens = 0u;
        if (engine->nvme_kv) engine->nvme_kv->writer.note_activity();
        ds41_status_t st = step_locked(engine, produced);
        if (engine->early_step_tokens > 0u && engine->decode_prof.enabled) {
            std::fprintf(stderr, "[ds41_prof] EARLY_PUBLISH tokens=%zu ahead_ms=%.2f\n", engine->early_step_tokens,
                         StepProfileStats::ms_since(engine->early_step_t0));
        }
        if (st != DS41_OK) return st;
        if (engine->nvme_kv && !nvme_kv_tick_locked(engine)) return DS41_ERR_INTERNAL;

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
        return DS41_OK;
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_idle_tick(ds41_engine_t* engine, uint32_t* next_ms) {
    if (!engine || !next_ms) return DS41_ERR_INVALID_ARG;
    *next_ms = 0u;
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (!engine->nvme_kv || engine->cfg.rank != 0) return DS41_OK;
        *next_ms = 500u;
        return nvme_kv_tick_locked(engine) ? DS41_OK : DS41_ERR_INTERNAL;
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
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
            if (!engine->tp4_runtime.is_initialized()) return DS41_ERR_INTERNAL;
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
        if (engine->reqs.size() >= engine->cfg.max_slots) return DS41_ERR_ADMISSION;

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
        r.sam.append_tokens(prompt, 2);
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

} // extern "C"
