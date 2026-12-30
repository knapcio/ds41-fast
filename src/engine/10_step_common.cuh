// src/engine/10_step_common.cuh — Shared step helpers, prefill tap seeding, and batch scheduling
#ifndef DS41_ENGINE_TU
#error "src/engine/10_step_common.cuh must only be included from src/ds41_engine.cu"
#endif

template <typename ReqT, typename = void>
struct HasProposalTemperature : std::false_type {};

template <typename ReqT>
struct HasProposalTemperature<
    ReqT,
    std::void_t<decltype(std::declval<ReqT&>().proposal_temperature)>> : std::true_type {};

// (audit C1): Avoid premature `static_cast<float>` truncation when setting
// `BlockVerifySlotReq` proposal temperature; preserves full FP64 precision matching
// `draft_dspark_block`'s exact FP64 `gcouple` math whenever the struct field is `double`.
template <typename ReqT>
inline void set_block_verify_slot_temps(
    ReqT& req,
    float target_temp_f,
    double spec_gcouple
) noexcept {
    const double target_t_d = static_cast<double>(target_temp_f);
    const double draft_t_d  = target_t_d * spec_gcouple;
    req.target_temp = static_cast<decltype(req.target_temp)>(target_t_d);
    req.draft_temp  = static_cast<decltype(req.draft_temp)>(draft_t_d);
    if constexpr (HasProposalTemperature<ReqT>::value) {
        req.proposal_temperature = static_cast<decltype(req.proposal_temperature)>(draft_t_d);
    }
}

template <typename OutT, typename = void>
struct HasBvWeights : std::false_type {};

template <typename OutT>
struct HasBvWeights<
    OutT,
    std::void_t<decltype(std::declval<const OutT&>().w[0])>> : std::true_type {};

template <typename OutT, typename = void>
struct HasBvResidualMass : std::false_type {};

template <typename OutT>
struct HasBvResidualMass<
    OutT,
    std::void_t<decltype(std::declval<const OutT&>().residual_mass[0])>> : std::true_type {};

template <typename OutT>
inline void observe_block_verify_survival(
    ds41::BlockVerifySurvivalEstimator& est,
    const OutT& out,
    int32_t proposed,
    int32_t accepted
) noexcept {
    if constexpr (HasBvWeights<OutT>::value) {
        if (out.w[0] > 0.0) {
            (void)est.observe_weights(out.w, proposed, accepted);
            return;
        }
    } else {
        (void)out;
    }
    (void)est.observe_accepted(proposed, accepted);
}

template <typename OutT>
inline ds41::bverify::BlockAcceptanceTelemetry build_block_verify_telemetry(
    const OutT* out,
    int32_t proposed,
    int32_t accepted,
    const float* step_confs,
    int32_t conf_count
) noexcept {
    ds41::bverify::BlockAcceptanceTelemetry tel{};
    const int32_t K = std::max<int32_t>(0, std::min<int32_t>(proposed, ds41::bverify::kBvMaxK));
    const int32_t acc = std::max<int32_t>(0, std::min<int32_t>(accepted, K));
    tel.proposed = K;
    tel.accepted = acc;
    tel.w[0] = 1.0;

    bool used_exact_w = false;
    if constexpr (HasBvWeights<OutT>::value) {
        if (out != nullptr && out->w[0] > 0.0) {
            for (int32_t j = 1; j <= K; ++j) {
                tel.w[j] = ds41::bverify::bv_clamp01(out->w[j]);
            }
            used_exact_w = true;
        }
    }
    if (!used_exact_w) {
        for (int32_t j = 1; j <= K; ++j) {
            tel.w[j] = (acc >= j) ? 1.0 : 0.0;
        }
    }
    if constexpr (HasBvResidualMass<OutT>::value) {
        if (out != nullptr) {
            for (int32_t j = 0; j < K; ++j) {
                const double rm = out->residual_mass[j];
                tel.residual_mass[j] = (std::isfinite(rm) && rm > 0.0) ? rm : 0.0;
            }
        }
    } else {
        (void)out;
    }
    if (step_confs != nullptr && conf_count > 0) {
        const int32_t nc = std::min<int32_t>(K, conf_count);
        for (int32_t j = 0; j < nc; ++j) {
            const float c = step_confs[j];
            tel.confidence[j] = std::isfinite(c) ? std::max(0.0f, std::min(1.0f, c)) : 0.0f;
        }
    }
    return tel;
}

inline ds41::bverify::ProposalCalibratorConfig parse_proposal_calibrator_config_from_env() noexcept {
    ds41::bverify::ProposalCalibratorConfig cfg{};
    auto parse_f = [](const char* name, float def_v) noexcept -> float {
        const char* v = std::getenv(name);
        if (!v || !*v) return def_v;
        char* end = nullptr;
        const float f = std::strtof(v, &end);
        return (end != v && std::isfinite(f)) ? f : def_v;
    };
    cfg.init_base_scale = parse_f("DS41_DSPARK_BASE_SCALE", 1.0f);
    cfg.init_mk_scale   = parse_f("DS41_DSPARK_MK_SCALE", 1.0f);
    const char* on_env  = std::getenv("DS41_PROPOSAL_CALIBRATE");
    cfg.enable_online   = (on_env && *on_env && std::atoi(on_env) != 0);
    return cfg;
}

inline void latch_kv_vmm_fatal_locked(ds41_engine_t* engine, const char* why) noexcept;
inline void nvme_kv_sync_offload_decode_pause_locked(ds41_engine_t* engine, bool in_decode_step = false) noexcept;

// ============================================================================
// NVMe Offload Engine Helpers for W <= 2 (Dynamic-K Governor, Sub-Pass Slicing &
// Rank-Symmetric Post-Step NVMe Fault Vote — Strictly No-Op on WORLD=3/4!)
// ============================================================================

inline bool nvme_offload_active_locked(const ds41_engine_t* engine) noexcept {
    return engine != nullptr &&
           ds41::tp::uses_nvme_offload(static_cast<int>(engine->cfg.world_size)) &&
           engine->use_tp4_runtime &&
           engine->tp4_runtime.is_initialized() &&
           engine->tp4_runtime.is_nvme_offload();
}

// Refresh DynamicKGovernor with deterministic lockstep runtime EWMA cold-miss rate
// and binding min_layer_cap before selecting lossless speculative depth K (Rank 0).
// `rt_split_row_limit`: larger batches leave the split decode path, so both planners price them higher.
inline ds41::tp2::DynamicKDecision plan_nvme_offload_dynamic_k_step(
    ds41::tp2::DynamicKGovernor& gov,
    uint32_t active_reqs,
    uint32_t req_max_k,
    float rt_ewma_cold_miss_rate,
    uint32_t rt_min_layer_cap,
    uint32_t rt_split_row_limit
) noexcept {
    gov.update_split_row_limit(rt_split_row_limit);
    if (rt_min_layer_cap >= ds41::tp2::kTopK) {
        gov.update_min_layer_cap(rt_min_layer_cap);
    }
    if (std::isfinite(rt_ewma_cold_miss_rate) && rt_ewma_cold_miss_rate >= 0.0f) {
        gov.set_observed_p_cold(static_cast<double>(rt_ewma_cold_miss_rate));
    }
    return gov.choose_k(active_reqs, req_max_k);
}

// Fair round-robin sub-pass slicing when active_reqs > max_reqs_per_pass (min_layer_cap / 6),
// ensuring single-pass cache capacity M * 6 <= min_layer_cap is never breached.
inline void slice_nvme_offload_subpass_batch(
    std::vector<uint64_t>& elig_ids,
    uint32_t max_reqs_per_pass,
    uint64_t& rr_cursor
) noexcept {
    if (max_reqs_per_pass == 0u || elig_ids.size() <= static_cast<size_t>(max_reqs_per_pass)) {
        return;
    }
    const size_t n = elig_ids.size();
    const size_t cap = static_cast<size_t>(max_reqs_per_pass);
    const size_t start = static_cast<size_t>(rr_cursor % static_cast<uint64_t>(n));
    std::rotate(elig_ids.begin(), elig_ids.begin() + static_cast<std::ptrdiff_t>(start), elig_ids.end());
    elig_ids.resize(cap);
    rr_cursor += static_cast<uint64_t>(cap);
}

// Mandatory rank-symmetric post-step NVMe fault vote. At W=1 only the local fault state counts.
// At W=2 it runs after every forward step on BOTH Rank 0 and Rank 1 using the fast host collective
// (`vote_all_ranks`, which tolerates a poisoned GPU ring via allow_ring_fault=true) so if EITHER
// rank hits an NVMe io_uring EIO, short read, or doorbell watchdog timeout, BOTH ranks latch
// terminal fault cleanly without hanging and never emit corrupt tokens (0-ULP fail-closed!).
// `decode_step`: the forward pass has returned its tokens and may have queued the DSpark seed or the next draft behind
// them. The vote must not wait for that work, or the host could not accept while it runs.
inline bool nvme_offload_fault_vote_locked(
    ds41_engine_t* engine,
    bool fwd_ok,
    bool advance_step_counter = true,
    bool decode_step = false
) noexcept {
    if (!nvme_offload_active_locked(engine)) {
        return true;
    }
    const bool local_offload_fault = engine->tp4_runtime.nvme_offload_is_faulted();
    const uint32_t local_fault = (!fwd_ok || local_offload_fault) ? 1u : 0u;
    bool all_ok = (local_fault == 0u);
    bool vote_ok = true;
    if (engine->cluster.is_active()) {
        vote_ok = engine->tp4_runtime.vote_all_ranks(local_fault == 0u, &all_ok, /*work_queued=*/decode_step);
        if (vote_ok && all_ok && engine->cfg.rank == 0u) {
            engine->cluster.note_collective_sync();
        }
    }
    if (!vote_ok || !all_ok || local_fault != 0u) {
        std::fprintf(stderr,
            "[ds41_engine] rank=%u FATAL: NVMe offload post-step fault vote failed "
            "(fwd_ok=%d, local_offload_fault=%d, vote_ok=%d, all_ok=%d); latching terminal fault\n",
            engine->cfg.rank, fwd_ok ? 1 : 0, local_offload_fault ? 1 : 0,
            vote_ok ? 1 : 0, all_ok ? 1 : 0);
        char why[512];
        engine->tp4_runtime.nvme_fault_report(why, sizeof(why));
        if (why[0] != '\0') std::fprintf(stderr, "[ds41_engine] rank=%u %s\n", engine->cfg.rank, why);
        engine->fatal_faulted = true;
        engine->terminal_fault = true;
        if (engine->cluster.is_active()) {
            engine->cluster.mark_poisoned();
        }
        return false;
    }
    if (advance_step_counter) {
        engine->tp4_runtime.nvme_offload_on_step_complete(++engine->nvme_offload_step_seq);
    }
    return true;
}

// Centralized spill cancellation + post-cancellation GPU fence verification: EVERY slot mutation
// path (rank-0 eviction, worker reset/eviction, consuming adoption, rollback) calls this BEFORE
// touching slot ownership so unresolved GPU spill/restore DMA can NEVER recycle live pages!
inline bool nvme_kv_cancel_and_check_fence_locked(ds41_engine_t* engine, int32_t slot_id) noexcept {
    nvme_kv_cancel_slot(engine->nvme_kv, slot_id);
    if (nvme_kv_gpu_sync_lost(engine->nvme_kv)) {
        // Unconditional across both VMM and legacy KV backends: unresolved spill/restore DMA
        // must quarantine the runtime and terminate distributed execution before slot mutation!
        if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
            engine->tp4_runtime.mark_teardown_quarantined();
        }
        latch_kv_vmm_fatal_locked(engine, "nvme_kv GPU fence lost during spill cancellation");
        return false;
    }
    return true;
}

inline uint32_t max_active_requests(const ds41_engine_t* engine) noexcept {
    if (!engine) return 0u;
    return std::min<uint32_t>(engine->cfg.max_slots, static_cast<uint32_t>(ds41::kMaxActiveRequests));
}

inline bool has_free_slot_locked(const ds41_engine_t* engine) noexcept {
    if (!engine) return false;
    for (uint8_t used : engine->slot_in_use) {
        if (!used) return true;
    }
    return false;
}

inline int32_t alloc_slot_locked(ds41_engine_t* engine) noexcept {
    for (size_t i = 0; i < engine->slot_in_use.size(); ++i) {
        if (!engine->slot_in_use[i]) {
            engine->slot_in_use[i] = 1u;
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

inline void record_slot_history_locked(
    ds41_engine_t* engine,
    const int32_t* slot_ids,
    const int32_t* token_ids,
    const int32_t* positions,
    int M
) {
    for (int m = 0; m < M; ++m) {
        const int32_t s = slot_ids[m];
        const int32_t p = positions[m];
        if (s < 0 || static_cast<size_t>(s) >= engine->slot_history.size() || p < 0) continue;
        auto& hist = engine->slot_history[static_cast<size_t>(s)];
        if (static_cast<size_t>(p) >= hist.size()) {
            hist.resize(static_cast<size_t>(p) + 1u, ds41::kEngramPadTokenId);
        }
        hist[static_cast<size_t>(p)] = token_ids[m];
    }
    if (engine->use_tp4_runtime) engine->tp4_runtime.note_draft_vocab(slot_ids, token_ids, positions, M);
    // When F <= 4 forks are active, mirror the in-batch primary prefix
    // `[base_pos .. base_pos + j_star[f]]` into `slot_history[fork_slot[f]]` so Engram
    // 3-gram hashing at `pos_s` sees the exact committed + primary-prefix context on ALL ranks!
    if (engine->use_tp4_runtime && engine->tp4_runtime.kv_pool().has_active_fork()) {
        const int nf = engine->tp4_runtime.kv_pool().num_active_forks();
        for (int f = 0; f < nf; ++f) {
            const int32_t f_src  = engine->tp4_runtime.kv_pool().fork_src_slot(f);
            const int32_t f_dst  = engine->tp4_runtime.kv_pool().fork_dst_slot(f);
            const int32_t f_base = engine->tp4_runtime.kv_pool().fork_base_pos(f);
            const int32_t f_j    = engine->tp4_runtime.kv_pool().fork_j_star(f);
            if (f_src >= 0 && f_dst >= 0 && f_base >= 0 && f_j >= 0 &&
                static_cast<size_t>(f_src) < engine->slot_history.size() &&
                static_cast<size_t>(f_dst) < engine->slot_history.size()) {
                const auto& sh = engine->slot_history[static_cast<size_t>(f_src)];
                auto& fh       = engine->slot_history[static_cast<size_t>(f_dst)];
                const int32_t end_p = f_base + f_j;
                if (static_cast<int32_t>(fh.size()) <= end_p) {
                    fh.resize(static_cast<size_t>(end_p) + 1u, ds41::kEngramPadTokenId);
                }
                for (int32_t p = f_base; p <= end_p && static_cast<size_t>(p) < sh.size(); ++p) {
                    fh[static_cast<size_t>(p)] = sh[static_cast<size_t>(p)];
                }
            }
        }
    }
}

// Lockstep slot-history truncation executed identically on Rank 0 and Workers.
// Also rewinds `DS41_DRAFT_VOCAB` history when a rejected speculative tail contained
// an excluded token so rejected drafts never poison small-vocab drafting for 256 tokens.
inline void truncate_slot_history_locked(
    ds41_engine_t* engine,
    int32_t slot_id,
    int32_t new_len
) noexcept {
    if (!engine || slot_id < 0 ||
        static_cast<size_t>(slot_id) >= engine->slot_history.size() ||
        new_len < 0) {
        return;
    }
    auto& sh = engine->slot_history[static_cast<size_t>(slot_id)];
    if (sh.size() > static_cast<size_t>(new_len)) {
        sh.resize(static_cast<size_t>(new_len));
    }
    if (engine->use_tp4_runtime) {
        engine->tp4_runtime.rewind_draft_vocab(slot_id, sh);
    }
}

// Shared lockstep prepare/finish fork helpers executed identically on Rank 0 & Ranks 1..3!
inline bool exec_prepare_fork_locked(ds41_engine_t* engine, const WireForkCmd& fc, bool solo_prep = false) {
    if (!engine || fc.num_forks < 1 || fc.num_forks > kMaxWireForkBranches) return false;
    int32_t fork_lens[kMaxWireForkBranches] = {1, 1, 1, 1};
    for (int f = 0; f < fc.num_forks; ++f) {
        const int32_t flen = (f == 0 && fc.fork_len[0] >= 1 && fc.fork_len[0] <= ds41::ytree_p28a::kMaxForkLen)
            ? fc.fork_len[0] : 1;
        fork_lens[f] = flen;
        const int32_t pos_s = fc.base_pos + fc.j_star[f] + 1;
        if (fc.src_slot >= 0 && static_cast<size_t>(fc.src_slot) < engine->slot_history.size() &&
            fc.fork_slot[f] >= 0 && static_cast<size_t>(fc.fork_slot[f]) < engine->slot_history.size()) {
            const auto& sh = engine->slot_history[static_cast<size_t>(fc.src_slot)];
            auto& fh       = engine->slot_history[static_cast<size_t>(fc.fork_slot[f])];
            const size_t copy_n = std::min<size_t>(sh.size(), static_cast<size_t>(std::max(0, pos_s)));
            fh.assign(sh.begin(), sh.begin() + static_cast<ptrdiff_t>(copy_n));
            if (static_cast<int32_t>(fh.size()) < pos_s + flen) {
                fh.resize(static_cast<size_t>(pos_s + flen), 0);
            }
            fh[static_cast<size_t>(pos_s)] = fc.alt_tok[f];
            if (f == 0) {
                for (int fj = 1; fj < flen; ++fj) {
                    fh[static_cast<size_t>(pos_s + fj)] = fc.cont_tok[fj - 1];
                }
            }
        }
    }
    if (!engine->tp4_runtime.kv_pool().prepare_fork_slots(
            fc.src_slot, fc.num_forks, fc.fork_slot, fc.base_pos, fc.j_star,
            engine->tp4_runtime.stream(), fork_lens, solo_prep)) {
        for (int f = 0; f < fc.num_forks; ++f) {
            if (fc.fork_slot[f] >= 0 && static_cast<size_t>(fc.fork_slot[f]) < engine->slot_history.size()) {
                engine->slot_history[static_cast<size_t>(fc.fork_slot[f])].clear();
            }
        }
        const auto& pool = engine->tp4_runtime.kv_pool();
        if (pool.gpu_sync_lost() || pool.has_active_fork() ||
            (engine->kv_vmm_enabled && pool.vmm_faulted())) {
            latch_kv_vmm_fatal_locked(engine, "prepare_fork_slots post-mutation failure");
        }
        return false;
    }
    return true;
}

inline bool exec_finish_fork_locked(ds41_engine_t* engine, const WireForkCmd& fc, const char* role_tag) {
    if (!engine || fc.num_forks < 1 || fc.num_forks > kMaxWireForkBranches) return false;
    if (engine->use_tp4_runtime &&
        (engine->tp4_runtime.has_pending_async_checkpoint() || engine->tp4_runtime.async_ckpt_faulted())) {
        std::string cerr;
        if (!engine->tp4_runtime.finish_pending_async_checkpoint(&cerr)) {
            std::fprintf(stderr, "[ds41_engine] %s rank=%u finish_pending_async_checkpoint failed: %s\n",
                         role_tag, engine->cfg.rank, cerr.c_str());
            return false;
        }
    }
    const int32_t win_idx = (fc.winner_idx >= 0 && fc.winner_idx < fc.num_forks) ? fc.winner_idx : -1;
    const int32_t win_kv_len = (win_idx >= 0)
        ? ((fc.win_fork_kv_len >= 1 && fc.win_fork_kv_len <= ds41::ytree_p28a::kMaxForkLen)
               ? fc.win_fork_kv_len : 1)
        : 0;
    auto* pipe = engine->tp4_runtime.c1_pipeline();
    const bool committed = pipe && pipe->awaiting_commit && pipe->plan.slot == fc.src_slot &&
        pipe->plan.base == fc.base_pos;
    if (committed) {
        const auto& packet = pipe->current().packet;
        if (packet.committed_fork() != win_idx || packet.committed_rows() != win_kv_len) return false;
    }
    if (!engine->tp4_runtime.kv_pool().finish_fork_slots(
            fc.src_slot, win_idx, engine->tp4_runtime.stream(), win_kv_len, committed)) {
        std::fprintf(stderr, "[ds41_engine] %s rank=%u finish_fork_slots failed\n",
                     role_tag, engine->cfg.rank);
        return false;
    }
    if (win_idx >= 0) {
        const int32_t w_j   = fc.j_star[win_idx];
        const int32_t w_row = fc.sib_batch_row[win_idx];
        const int32_t w_alt = fc.alt_tok[win_idx];
        const int32_t pos_s = fc.base_pos + w_j + 1;
        // Clear any discarded primary-suffix KV fault (>= pos_s) while preserving sticky faults
        // in the retained prefix (< pos_s)!
        engine->tp4_runtime.clear_rolled_back_slot_fault(fc.src_slot, pos_s);
        if (w_row >= 0) {
            std::string terr;
            if (!engine->tp4_runtime.commit_slot_tap_from_batch(
                    fc.src_slot, w_row + win_kv_len - 1, &terr)) {
                std::fprintf(stderr, "[ds41_engine] %s rank=%u fork commit_slot_tap failed: %s\n",
                             role_tag, engine->cfg.rank, terr.c_str());
                return false;
            }
        }
        if (engine->tp4_runtime.has_dspark()) {
            engine->tp4_runtime.truncate_dspark_window_slot(fc.src_slot, pos_s);
            std::vector<int32_t> w_slots;
            std::vector<int32_t> w_rows;
            std::vector<int32_t> w_pos;
            for (int rr = 0; rr <= w_j; ++rr) {
                w_slots.push_back(fc.src_slot);
                w_rows.push_back(rr);
                w_pos.push_back(fc.base_pos + rr);
            }
            if (w_row >= 0) {
                for (int fj = 0; fj < win_kv_len; ++fj) {
                    w_slots.push_back(fc.src_slot);
                    w_rows.push_back(w_row + fj);
                    w_pos.push_back(pos_s + fj);
                }
            }
            std::string werr;
            if (!engine->tp4_runtime.commit_dspark_window_from_batch(
                    w_slots.data(), w_rows.data(), w_pos.data(),
                    static_cast<int>(w_slots.size()), &werr,
                    engine->tp4_runtime.dspark_fast_p17f_enabled())) {
                std::fprintf(stderr, "[ds41_engine] %s rank=%u fork commit_dspark_window failed: %s\n",
                             role_tag, engine->cfg.rank, werr.c_str());
                return false;
            }
        }
        if (fc.src_slot >= 0 && static_cast<size_t>(fc.src_slot) < engine->slot_history.size()) {
            auto& sh = engine->slot_history[static_cast<size_t>(fc.src_slot)];
            sh.resize(static_cast<size_t>(pos_s + win_kv_len), 0);
            sh[static_cast<size_t>(pos_s)] = w_alt;
            if (win_idx == 0) {
                for (int fj = 1; fj < win_kv_len; ++fj) {
                    sh[static_cast<size_t>(pos_s + fj)] = fc.cont_tok[fj - 1];
                }
            }
            engine->tp4_runtime.follow_draft_vocab(fc.src_slot, sh); // these tokens were fed in the slot of the fork
        }
    }
    for (int f = 0; f < fc.num_forks; ++f) {
        if (fc.fork_slot[f] >= 0) {
            // Always clear released fork-slot fault state on every rank so a discarded sibling
            // fault can never poison a future healthy fork reusing this physical slot.
            engine->tp4_runtime.clear_slot_state_fault(fc.fork_slot[f]);
            if (static_cast<size_t>(fc.fork_slot[f]) < engine->slot_history.size()) {
                engine->tp4_runtime.reset_dspark_window_slot(fc.fork_slot[f]);
                engine->slot_history[static_cast<size_t>(fc.fork_slot[f])].clear();
            }
        }
    }
    return true;
}

// kFwdFlagSeedPrefillDsparkWin, kFwdFlagLmHeadSliceTails, kFwdFlagDisablePbCert live in 05_ctrl_protocol.cuh.

// Zero-RoCE lockstep HFD-1214 SWR priming after prefill completion (Rank 0 & Workers!).
inline void prime_hfd_after_prefill_forward_locked(
    ds41_engine_t* engine,
    const int32_t* slot_ids,
    const int32_t* positions,
    int M,
    uint32_t prompt_total_len,
    const ds41::runtime::ForwardOutput& fout
) {
    if (!engine->use_tp4_runtime || !engine->tp4_runtime.hfd_enabled() ||
        M <= 0 || !slot_ids || !positions || fout.skip_lm_head) {
        return;
    }
    const bool is_single_pf_done = fout.lm_head_last_row_only;
    const bool is_batch_pf_done  = fout.lm_head_slice_tails_only || (prompt_total_len > 0u && !is_single_pf_done);
    if (!is_single_pf_done && !is_batch_pf_done) return;

    auto prime_one = [&](int32_t sid, int32_t end_pos) {
        if (sid < 0 || static_cast<size_t>(sid) >= engine->slot_history.size() || end_pos < 0) return;
        const auto& hist = engine->slot_history[static_cast<size_t>(sid)];
        const int32_t plen = static_cast<int32_t>(
            std::min<size_t>(hist.size(), static_cast<size_t>(end_pos) + 1u));
        if (plen >= 2) {
            (void)engine->tp4_runtime.prime_hfd_slot(sid, hist.data(), plen);
            for (auto& kv : engine->reqs) {
                if (kv.second.slot_id == sid) {
                    kv.second.spec_state.hfd_guard.prime_prompt_tokens(hist.data(), plen);
                    break;
                }
            }
        }
    };

    if (is_single_pf_done) {
        prime_one(slot_ids[M - 1], positions[M - 1]);
    } else {
        for (int m = 0; m < M; ++m) {
            if (m + 1 == M || slot_ids[m + 1] != slot_ids[m]) {
                prime_one(slot_ids[m], positions[m]);
            }
        }
    }
}

inline int dspark_batch_tap_row_cap(const ds41_engine_t* engine) noexcept {
    const int rt_cap = engine->tp4_runtime.batch_tap_capacity();
    const int cap = (rt_cap > 0)
        ? rt_cap
        : (ds41::runtime::kMaxDecodeBatch * (ds41::runtime::kMaxSpecK + 1));
    return std::min(engine->max_prefill_chunk, cap);
}

// audit P1-5: Computes the starting row `[auto_seed_begin .. M)` that
// `Ds41Tp4Runtime::forward_tokens()` already auto-seeded into DSpark's SWA-128 window
// (returns `M` when nothing was auto-seeded). Matches `forward_tokens()` deterministically
// across all ranks so batched prefill NEVER double-seeds taps or repeats sharded AllGathers!
inline int compute_forward_auto_seeded_start_row(
    bool has_dspark,
    bool lm_head_last_row_only,
    bool skip_lm_head,
    uint32_t prompt_total_len,
    const int32_t* slot_ids,
    const int32_t* positions,
    int M,
    bool win_kv_on,
    bool has_spec_snapshot = false
) {
    if (!has_dspark || !win_kv_on || has_spec_snapshot || M <= 0 || !slot_ids || !positions) return M;

    bool contiguous_single_slot = (M > 1);
    for (int m = 1; m < M; ++m) {
        if (slot_ids[m] != slot_ids[0] || positions[m] != positions[m - 1] + 1) {
            contiguous_single_slot = false;
            break;
        }
    }
    bool all_slots_unique = !contiguous_single_slot;
    if (M > 1 && all_slots_unique) {
        uint64_t seen_lo[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        std::unordered_set<int32_t> seen_hi;
        for (int m = 0; m < M; ++m) {
            const int32_t s = slot_ids[m];
            if (s >= 0 && s < 256) {
                const uint64_t bit = 1ULL << (static_cast<unsigned>(s) & 63u);
                uint64_t& word = seen_lo[static_cast<unsigned>(s) >> 6u];
                if ((word & bit) != 0ULL) {
                    all_slots_unique = false;
                    break;
                }
                word |= bit;
            } else if (!seen_hi.insert(s).second) {
                all_slots_unique = false;
                break;
            }
        }
    }
    const bool do_head = !skip_lm_head;
    const bool is_prefill_chunk =
        (M > 1) && (lm_head_last_row_only || !do_head || (prompt_total_len > 0u) ||
                    (contiguous_single_slot && (positions[0] == 0 || M > ds41::runtime::kMaxSpecK + 1)));
    if (!(is_prefill_chunk || all_slots_unique)) return M;
    return M - std::min(M, ds41::kSwaWindow);
}

// Pass 12J + audit P1-5: Commit each distinct slot's trailing `<= 128` rows
// captured in `d_batch_taps_` into the official DSpark SWA-128 KV window in exact
// cross-rank lockstep (rank 0 + workers), skipping any slot whose entire trailing window
// was ALREADY auto-seeded by `forward_tokens()` (`row >= auto_seeded_start_row`).
inline bool commit_batched_prefill_dspark_window_locked(
    ds41_engine_t* engine,
    const int32_t* slot_ids,
    const int32_t* positions,
    int M,
    int auto_seeded_start_row,
    std::string* err_out,
    bool allow_defer = false
) {
    if (!engine->tp4_runtime.has_dspark() || M <= 0 || !slot_ids || !positions) {
        return true;
    }
    if (auto_seeded_start_row <= 0) {
        return true; // Every row [0..M) was already auto-seeded inside forward_tokens!
    }
    const int tap_cap = std::min(M, dspark_batch_tap_row_cap(engine));
    if (tap_cap <= 0) return true;

    struct SlotRows {
        int32_t slot_id = -1;
        std::vector<int32_t> rows;
    };
    std::vector<SlotRows> per_slot;
    per_slot.reserve(16u);
    std::unordered_map<int32_t, size_t> slot_to_idx;
    slot_to_idx.reserve(16u);

    for (int row = 0; row < tap_cap; ++row) {
        const int32_t s = slot_ids[row];
        const int32_t p = positions[row];
        if (s < 0 || p < 0) continue;
        auto it = slot_to_idx.find(s);
        if (it == slot_to_idx.end()) {
            const size_t idx = per_slot.size();
            slot_to_idx.emplace(s, idx);
            per_slot.push_back({s, {}});
            per_slot.back().rows.push_back(row);
        } else {
            per_slot[it->second].rows.push_back(row);
        }
    }

    std::vector<int32_t> win_slots;
    std::vector<int32_t> win_rows;
    std::vector<int32_t> win_pos;
    win_slots.reserve(static_cast<size_t>(tap_cap));
    win_rows.reserve(static_cast<size_t>(tap_cap));
    win_pos.reserve(static_cast<size_t>(tap_cap));

    for (const auto& sr : per_slot) {
        const size_t n = sr.rows.size();
        const size_t start = (n > static_cast<size_t>(ds41::kSwaWindow))
            ? (n - static_cast<size_t>(ds41::kSwaWindow))
            : 0u;
        // Skip this slot completely if forward_tokens() already auto-seeded ALL of its
        // trailing `<= 128` rows in exact ascending order!
        if (n == 0u || sr.rows[start] >= auto_seeded_start_row) {
            continue;
        }
        for (size_t i = start; i < n; ++i) {
            const int32_t row = sr.rows[i];
            win_slots.push_back(sr.slot_id);
            win_rows.push_back(row);
            win_pos.push_back(positions[row]);
        }
    }
    if (win_slots.empty()) return true;

    // Defer batched-prefill DSpark SWA seed off the TTFT critical path into decode step 1!
    if (allow_defer && engine->tp4_runtime.defer_dspark_seed_enabled()) {
        return engine->tp4_runtime.defer_dspark_window_from_batch(
            win_slots.data(), win_rows.data(), win_pos.data(),
            static_cast<int>(win_slots.size()), err_out);
    }

    return engine->tp4_runtime.commit_dspark_window_from_batch(
        win_slots.data(), win_rows.data(), win_pos.data(),
        static_cast<int>(win_slots.size()), err_out);
}

// ----------------------------------------------------------------------------
// DS41_PREFILL_SLICE: shared by rank 0 and the workers
// ----------------------------------------------------------------------------
enum class SliceStep { Failed, Suspended, Done };

// Runs the chunk described by engine->slice up to its next cut or its end. The forward lives on its
// own stack; this function returns to the step loop while it is suspended.
inline SliceStep drive_prefill_slice_locked(ds41_engine_t* engine, bool start) {
    using State = ds41::prefill_slice::Coroutine::State;
    auto& s = engine->slice;
    // Preserve non-blocking outer prefetch ownership across sliced vision forward execution
    // (including coroutine exception unwinding) so transport poisoning ALWAYS precedes any
    // background Engram drain and replacement layouts cannot arm a nested blocking guard!
    struct SliceVisionOuterOwnerGuard {
        ds41_engine_t* eng = nullptr;
        bool active = false;
        bool completed_normally = false;
        SliceVisionOuterOwnerGuard(ds41_engine_t* e, bool arm) noexcept : eng(e), active(arm) {
            if (active && eng) eng->engram_store.set_outer_prefetch_owner(true);
        }
        ~SliceVisionOuterOwnerGuard() noexcept {
            if (!eng) return;
            if (active) {
                eng->engram_store.set_outer_prefetch_owner(false);
                if (!completed_normally) {
                    eng->cluster.abort_after_vision_fault();
                    eng->slice.has_vision_roce_tx = false;
                    eng->slice.vision_tx_is_roce = false;
                    eng->tp4_runtime.set_prefill_slice(nullptr, nullptr);
                    eng->tp4_runtime.set_next_vision_inject(nullptr);
                    eng->tp4_runtime.set_next_vision_class(false);
                    eng->engram_store.drop_parked_batch();
                    eng->engram_store.request_cancel_nonblocking();
                }
            }
        }
    } slice_vis_owner(engine, s.has_vision_roce_tx || engine->cluster.is_active());
    ds41::runtime::Ds41Tp4Runtime::StepGlpGuard glp_guard(&engine->tp4_runtime, s.glp_active);
    State st;
    if (start) {
        s.err.clear();
        s.layer = 0;
        s.engram_save_ms = 0.0;
        s.engram_resume_ms = 0.0;
        engine->tp4_runtime.set_prefill_slice(&s.cuts, [engine](int layer) -> bool {
            auto& run = engine->slice;
            run.layer = layer;
            const auto t_park0 = std::chrono::steady_clock::now();
            const bool parked = engine->engram_store.park_batch();
            run.engram_save_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_park0).count();
            if (!parked) return false;
            if (!run.co.yield()) return false;
            const auto t_unpark0 = std::chrono::steady_clock::now();
            const bool unparked = engine->engram_store.unpark_batch();
            run.engram_resume_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_unpark0).count();
            return unparked;
        });
        st = s.co.start([engine]() -> bool {
            auto& run = engine->slice;
            ExternalEngramStore::InferenceActiveGuard engram_apst_guard{&engine->engram_store};
            std::vector<ds41::runtime::Ds41Tp4Runtime::SharedPrefillPart> in;
            for (auto& p : run.parts) {
                in.push_back({run.slot_ids.data() + p.first, run.token_ids.data() + p.first, run.positions.data() + p.first,
                              p.rows, run.sample_params.empty() ? nullptr : run.sample_params.data() + p.first, &p.fout,
                              p.prompt_total_len});
            }
            if (run.shared) return engine->tp4_runtime.forward_tokens_shared(in, &run.err);
            return engine->tp4_runtime.forward_tokens(
                in[0].slot_ids, in[0].token_ids, in[0].positions, in[0].M, in[0].sample_params, in[0].out,
                nullptr, nullptr, &run.err, in[0].prompt_total_len);
        });
    } else {
        ExternalEngramStore::InferenceActiveGuard engram_apst_guard{&engine->engram_store};
        st = s.co.resume();
    }
    if (st == State::Suspended) {
        if (!nvme_offload_fault_vote_locked(engine, /*fwd_ok=*/true, /*advance_step_counter=*/false)) {
            engine->tp4_runtime.set_prefill_slice_abandoning(true);
            s.co.abort();
            engine->tp4_runtime.set_prefill_slice_abandoning(false);
            engine->tp4_runtime.set_prefill_slice(nullptr, nullptr);
            if (s.has_vision_roce_tx || engine->cluster.is_active()) {
                engine->cluster.abort_after_vision_fault();
                s.has_vision_roce_tx = false;
                s.vision_tx_is_roce = false;
                engine->tp4_runtime.set_next_vision_inject(nullptr);
                engine->tp4_runtime.set_next_vision_class(false);
                engine->engram_store.drop_parked_batch();
                engine->engram_store.request_cancel_nonblocking();
                slice_vis_owner.completed_normally = true;
            }
            return SliceStep::Failed;
        }
        slice_vis_owner.completed_normally = true;
        return SliceStep::Suspended;
    }
    engine->tp4_runtime.set_prefill_slice(nullptr, nullptr);
    const bool slice_done_ok = (st == State::Done && s.co.result());
    const bool tp2_slice_ok = nvme_offload_fault_vote_locked(
        engine, slice_done_ok, /*advance_step_counter=*/true);
    if (slice_done_ok && tp2_slice_ok) {
        slice_vis_owner.completed_normally = true;
        return SliceStep::Done;
    }
    // Retire transferred Engram batch/lookahead ownership and any unconsumed one-shot vision
    // state on every rank (e.g. if event preflight failed before forward_tokens() consumed them).
    // For any distributed or vision-bearing slice, poison transport FIRST and cancel Engram
    // non-blockingly so a stalled background exchange never delays ring fault / socket abort!
    if (s.has_vision_roce_tx || engine->cluster.is_active()) {
        engine->cluster.abort_after_vision_fault();
        s.has_vision_roce_tx = false;
        s.vision_tx_is_roce = false;
        engine->tp4_runtime.set_next_vision_inject(nullptr);
        engine->tp4_runtime.set_next_vision_class(false);
        engine->engram_store.drop_parked_batch();
        engine->engram_store.request_cancel_nonblocking();
        slice_vis_owner.completed_normally = true;
    } else {
        engine->tp4_runtime.set_next_vision_inject(nullptr);
        engine->tp4_runtime.set_next_vision_class(false);
        engine->engram_store.drop_parked_batch();
        engine->engram_store.finish_batch(/*preserve_launched_lookahead=*/false);
    }
    std::fprintf(stderr, "[ds41_engine] rank=%u sliced prefill forward failed before layer %d: %s\n",
                 engine->cfg.rank, s.layer, s.err.c_str());
    return SliceStep::Failed;
}

// Shutdown or fault: unwind a suspended chunk locally. It issues no collective.
// Mark intentional abandonment of the already-parked, synchronized slice so enclosing
// failure-path guards keep checked CUDA fences without falsely poisoning a healthy mesh!
inline void abandon_prefill_slice_locked(ds41_engine_t* engine) noexcept {
    auto& s = engine->slice;
    if (!s.active()) return;
    engine->tp4_runtime.set_prefill_slice_abandoning(true);
    s.co.abort();
    engine->tp4_runtime.set_prefill_slice_abandoning(false);
    s.has_vision_roce_tx = false;
    s.vision_tx_is_roce = false;
    engine->tp4_runtime.set_prefill_slice(nullptr, nullptr);
    engine->engram_store.drop_parked_batch();
}

// A sliced chunk finished: retire its Engram batch. The next chunk's lookahead is parked so that the
// decode steps before that chunk do not throw it away. A pass of forward_tokens_shared() has none.
inline bool finish_sliced_engram_locked(ds41_engine_t* engine) noexcept {
    const auto& s = engine->slice;
    engine->engram_store.finish_batch(/*preserve_launched_lookahead=*/true);
    return s.shared || s.parts[0].final_chunk || engine->engram_store.park_batch();
}

// DS41_PREFILL_DIGEST: state that a prefill chunk leaves behind in one slot, for exactness tests. 2 also keeps the chunks
// of DS41_TP1_LAYER_MAJOR together, so that only the line behind the last chunk of a prompt compares.
inline void log_prefill_digest_locked(
    ds41_engine_t* engine, int32_t slot, int32_t pos0, int rows, uint32_t prompt_total_len
) {
    if (!engine->slice.digest || slot < 0) return;
    uint64_t d[3] = {0u, 0u, 0u};
    std::string err;
    const bool final_chunk = static_cast<uint32_t>(pos0 + rows) >= prompt_total_len;
    if (!engine->tp4_runtime.slot_state_digest(slot, final_chunk, d, &err)) {
        std::fprintf(stderr, "[ds41_digest] rank=%u FAILED: %s\n", engine->cfg.rank, err.c_str());
        return;
    }
    std::fprintf(stderr, "[ds41_digest] rank=%u prompt=%u pos=%d rows=%d kv=%016llx ring=%016llx hidden=%016llx\n",
                 engine->cfg.rank, prompt_total_len, pos0, rows, static_cast<unsigned long long>(d[0]),
                 static_cast<unsigned long long>(d[1]), static_cast<unsigned long long>(d[2]));
}

// Host bytes of all checkpoint snapshot buffers on this rank (valid or retained).
inline uint64_t ckpt_host_bytes_total(const ds41_engine_t* engine) noexcept {
    uint64_t sum = 0u;
    for (const auto& per_slot : engine->slot_checkpoints) {
        for (const auto& ck : per_slot) sum += ds41::prefix_limits::snapshot_host_bytes(ck);
    }
    return sum;
}

// A7: Join any in-flight async prompt-end checkpoint before reading slot_checkpoints or mutating state.
inline bool flush_pending_async_checkpoint_locked(ds41_engine_t* engine) {
    if (!engine || !engine->use_tp4_runtime ||
        (!engine->tp4_runtime.has_pending_async_checkpoint() && !engine->tp4_runtime.async_ckpt_faulted())) {
        return true;
    }
    std::string cerr;
    if (!engine->tp4_runtime.finish_pending_async_checkpoint(&cerr)) {
        std::fprintf(stderr, "[ds41_engine] rank=%u finish_pending_async_checkpoint failed: %s\n",
                     engine->cfg.rank, cerr.c_str());
        return false;
    }
    return true;
}

// Over DS41_PREFIX_CKPT_HOST_MIB: release the buffers of every snapshot that is not valid
// (capacity kept from an earlier checkpoint). Rank-local memory only; runs on every rank.
inline void trim_idle_ckpt_buffers_locked(ds41_engine_t* engine) {
    (void)flush_pending_async_checkpoint_locked(engine);
    if (ckpt_host_bytes_total(engine) <= engine->prefix_ckpt_host_budget) return;
    for (auto& per_slot : engine->slot_checkpoints) {
        for (auto& ck : per_slot) {
            if (!ck.valid()) ds41::prefix_limits::release_snapshot_buffers(ck);
        }
    }
}

inline void clear_slot_checkpoints_locked(ds41_engine_t* engine, int32_t slot_id) {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= engine->slot_checkpoints.size()) return;
    if (engine->use_tp4_runtime) {
        (void)engine->tp4_runtime.cancel_pending_async_checkpoint(slot_id);
    }
    for (auto& ck : engine->slot_checkpoints[static_cast<size_t>(slot_id)]) {
        // Pass 16J/17H.2: Invalidate checkpoint metadata (including resident_in_place) while
        // retaining backing vector capacity to avoid repeated mmap/munmap page faults, unless the
        // snapshots on this rank exceed DS41_PREFIX_CKPT_HOST_MIB.
        ck.invalidate();
    }
    if (ckpt_host_bytes_total(engine) > engine->prefix_ckpt_host_budget) {
        for (auto& ck : engine->slot_checkpoints[static_cast<size_t>(slot_id)]) {
            ds41::prefix_limits::release_snapshot_buffers(ck);
        }
    }
}

// Rank-local part of a slot reset (no broadcast). Every rank runs it identically.
inline bool reset_slot_local_locked(ds41_engine_t* engine, int32_t slot_id) {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= engine->slot_in_use.size()) return true;
    if (!nvme_kv_cancel_and_check_fence_locked(engine, slot_id)) return false;
    if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
        if (!engine->tp4_runtime.cancel_pending_async_checkpoint(slot_id)) return false;
        if (!ds41::reset_runtime_slot(engine->tp4_runtime, slot_id)) return false;
    }
    if (engine->tage_ras) {
        engine->tage_ras->reset_slot(slot_id);
    }
    clear_slot_checkpoints_locked(engine, slot_id);
    (void)engine->parked_mgr.evict_slot(slot_id);
    engine->slot_history[static_cast<size_t>(slot_id)].clear();
    if (static_cast<size_t>(slot_id) < engine->slot_resume_prov.size()) {
        engine->slot_resume_prov[static_cast<size_t>(slot_id)].reset();
    }
    if (static_cast<size_t>(slot_id) < engine->slot_images.size()) {
        engine->slot_images[static_cast<size_t>(slot_id)].clear();
    }
    engine->slot_in_use[static_cast<size_t>(slot_id)] = 0u;
    return true;
}

inline bool reset_slot_lockstep_locked(ds41_engine_t* engine, int32_t slot_id) {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= engine->slot_in_use.size()) return true;
    if (engine->cluster.is_active() && engine->cfg.rank == 0) {
        if (!engine->cluster.broadcast_reset_slot(slot_id)) return false;
    }
    return reset_slot_local_locked(engine, slot_id);
}

// All-rank exact-model + exact-Engram readiness vote (CMD_RESET_SLOT flags=2u, zero slot mutation).
// Runs BEFORE any cache eviction, slot allocation, or 1-token shortcut so a worker lacking exact
// weights or exact Engram hashing rejects cleanly with DS41_ERR_NOT_FOUND without mutating cache state.
inline bool verify_exact_model_lockstep_locked(ds41_engine_t* engine, bool* out_all_exact_ok) {
    if (out_all_exact_ok) *out_all_exact_ok = false;
    if (engine->cluster.is_active() && engine->cfg.rank == 0) {
        if (!engine->cluster.broadcast_reset_slot(0, /*flags=*/2u)) {
            return false;
        }
    }
    const bool local_model_ok =
        engine->use_tp4_runtime &&
        engine->tp4_runtime.is_initialized() &&
        engine->engram_store.is_exact_ready() &&
        engine->tp4_runtime.has_full_model_for_exact_logprobs();
    bool all_model_ok = local_model_ok;
    if (engine->cluster.is_active() && engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
        if (!engine->tp4_runtime.vote_all_ranks(local_model_ok, &all_model_ok)) {
            return false;
        }
        engine->cluster.note_collective_sync();
    }
    if (out_all_exact_ok) *out_all_exact_ok = all_model_ok;
    return true;
}

// Verified all-rank lockstep slot reset: every rank resets `slot_id` locally, synchronizes the
// runtime stream so deferred GPU reset faults cannot escape, and votes via `vote_all_ranks`.
// On any reset failure or vote failure, `slot_in_use[slot_id]` stays quarantined (1u) so a dirty
// slot can never be reused on a subset of ranks.
inline bool reset_slot_verified_lockstep_locked(ds41_engine_t* engine, int32_t slot_id) {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= engine->slot_in_use.size()) return false;
    if (engine->cluster.is_active() && engine->cfg.rank == 0) {
        if (!engine->cluster.broadcast_reset_slot(slot_id, /*flags=*/1u)) {
            engine->slot_in_use[static_cast<size_t>(slot_id)] = 1u;
            return false;
        }
    }
    bool local_ok = reset_slot_local_locked(engine, slot_id);
    if (local_ok && engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
        if (cudaStreamSynchronize(engine->tp4_runtime.stream()) != cudaSuccess) {
            engine->tp4_runtime.mark_teardown_quarantined();
            local_ok = false;
        }
    }
    bool all_ok = local_ok;
    if (engine->cluster.is_active() && engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
        if (!engine->tp4_runtime.vote_all_ranks(local_ok, &all_ok)) {
            engine->slot_in_use[static_cast<size_t>(slot_id)] = 1u;
            return false;
        }
        engine->cluster.note_collective_sync();
    }
    if (!all_ok) {
        engine->slot_in_use[static_cast<size_t>(slot_id)] = 1u;
    }
    return all_ok;
}

// Chunk-class thresholds for the gate, the planner and the provenance, with DS41_PREFIX_CLASS_MIN_M
// (default 1025) applied. Read on rank 0; workers execute its decisions.
inline ds41::prefix_resume::DispatchThresholds prefix_dispatch_thresholds(
    const ds41_engine_t* engine,
    bool step_glp
) noexcept {
    return ds41::prefix_resume::with_class_min(
        engine->tp4_runtime.prefix_resume_dispatch_thresholds_for_glp(step_glp),
        ds41::prefix_resume::class_min_override_from_env());
}
inline ds41::prefix_resume::DispatchThresholds prefix_dispatch_thresholds(const ds41_engine_t* engine) noexcept {
    return prefix_dispatch_thresholds(engine, engine->tp4_runtime.glp_active());
}

// Provenance also drives the checkpoint exactness gate: track it whenever parking is on. Called on rank 0 behind the forward,
// before prefill_done moves on. With DS41_PREFIX_MICRO_CONT (which needs BINV=1) a text chunk of <= 1024 rows counts: it ran
// the prefill kernels, forced or not. A vision chunk that small did not.
inline void note_chunk_provenance_locked(ds41_engine_t* engine, const ActiveReq& r, int chunk, int32_t prompt_total_len,
                                         bool forced_prefill_class = false) {
    if ((engine->prefix_resume_level <= 0 && !engine->prefix_park_enabled) || r.vision_no_park || r.slot_id < 0 ||
        static_cast<size_t>(r.slot_id) >= engine->slot_resume_prov.size()) return;
    engine->slot_resume_prov[static_cast<size_t>(r.slot_id)].observe_prefill_chunk(
        r.prefill_done, chunk, prompt_total_len, engine->max_prefill_chunk, prefix_dispatch_thresholds(engine, r.glp_active),
        forced_prefill_class || (engine->prefix_micro_cont_enabled && !r.has_vision && r.images.empty()));
}

// True iff parked slot's resident finish checkpoint (`ckpt 1`) is certified as an untouched
// prompt-end state (zero decode rows mutated the slot, e.g., `max_tokens=1` or immediate EOS).
inline bool parked_ckpt1_is_prompt_end_locked(const ds41_engine_t* engine, int32_t slot_id,
                                              int32_t ckpt_id, int32_t hit_len) noexcept {
    if (!engine || ckpt_id != 1 || slot_id < 0 || hit_len <= 0) return false;
    if (static_cast<size_t>(slot_id) >= engine->slot_checkpoints.size()) return false;
    const auto& snap1 = engine->slot_checkpoints[static_cast<size_t>(slot_id)][1];
    return snap1.valid() && snap1.resident_in_place && snap1.seq_len == hit_len &&
           snap1.resident_meta.can_adopt_prompt_end(hit_len);
}

// DS41_PREFIX_DIGEST=1 (debug, default off): print hashes of the slot state at every prompt end, on
// every rank, with prefix parking on or off. Two boots that print equal lines for a prompt entered
// decode in the same state; otherwise the first unequal ring names the layer. The line index_spread has the largest
// spread of the block scales inside one index key and inside one query since the start, in powers of two.
inline bool prefix_digest_enabled() noexcept {
    static const bool on = []() noexcept {
        const char* e = std::getenv("DS41_PREFIX_DIGEST");
        return e && std::atoi(e) != 0;
    }();
    return on;
}

inline void log_prefix_digest(ds41_engine_t* engine, int32_t slot, const ds41::runtime::SlotStateCheckpoint& c) {
    auto mix = [](const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
        return h;
    };
    auto add = [](std::string& s, uint64_t h) {
        char b[12];
        std::snprintf(b, sizeof(b), "%s%08x", s.empty() ? "" : ",", static_cast<uint32_t>(h ^ (h >> 32)));
        s += b;
    };
    std::string rings, comp, idx;
    const size_t per = static_cast<size_t>(ds41::kSwaWindow) * ds41::kHeadDim * sizeof(uint16_t);
    const auto* ring = reinterpret_cast<const uint8_t*>(c.win_ring_bf16.data());
    for (int L = 0; L < c.num_layers; ++L) add(rings, mix(ring + static_cast<size_t>(L) * per, per));
    auto& kv = engine->tp4_runtime.kv_pool();
    const int max_pages = kv.max_pages_per_slot();
    std::vector<int32_t> pages(static_cast<size_t>(ds41::kNumKvSources) * max_pages);
    bool ok = cudaMemcpy(pages.data(), kv.d_page_tables() + static_cast<size_t>(slot) * pages.size(),
                         pages.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
    constexpr size_t kEntry = 288, kPage = 64 * kEntry;
    std::vector<uint8_t> buf(kPage), ibuf(sizeof(ds41::longctx::PackedIndexPage));
    static int key_spread = 0; // the largest one inside a key so far
    for (int src = 0; ok && src < ds41::kNumKvSources; ++src) {
        uint64_t h = mix(nullptr, 0), hi = h;
        for (int p = 0; ok && p * 64 < c.comp_len[src]; ++p) {
            const size_t phys = static_cast<size_t>(pages[static_cast<size_t>(src) * max_pages + p]);
            const size_t n = static_cast<size_t>(std::min(64, c.comp_len[src] - p * 64));
            ok = cudaMemcpy(buf.data(), kv.d_comp_kv_fp4_pool() + phys * kPage, n * kEntry, cudaMemcpyDeviceToHost) == cudaSuccess;
            for (size_t e = 0; e < n; ++e)
                for (size_t i = 0; i < 256; ++i) { // FP4 -0 and +0 have the same value
                    uint8_t& v = buf[e * kEntry + i];
                    if ((v & 0x0Fu) == 0x08u) v &= 0xF0u;
                    if ((v & 0xF0u) == 0x80u) v &= 0x0Fu;
                }
            h = mix(buf.data(), n * kEntry, h);
            if (kv.d_idx_k_packed_pool()) {
                ok = ok && cudaMemcpy(ibuf.data(), kv.d_idx_k_packed_pool() + phys, ibuf.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
                // Values, not bytes: large local chunks encode a key a second time, with another block scale.
                const auto* pg = reinterpret_cast<const ds41::longctx::PackedIndexPage*>(ibuf.data());
                for (size_t e = 0; e < n; ++e)
                    key_spread = std::max(key_spread, ds41::kv_layout::index_scale_spread(*pg, static_cast<int>(e)));
                float key[128];
                for (int e = 0; n == 64 && e < 64; ++e) { // the hash leaves out partial pages
                    for (int d = 0; d < 128; ++d) {
                        // + 0.0f: -0 and +0 have the same value.
                        key[d] = ds41::kv_layout::unpack_fp4(pg->values[e], d,
                                                            std::ldexp(1.0f, int(pg->scales[e][d >> 5]) - 127)) + 0.0f;
                    }
                    hi = mix(key, sizeof(key), hi);
                }
            }
            if (p % 32 == 31) { add(comp, h); add(idx, hi); } // running hash every 2,048 entries
        }
        add(comp, h);
        add(idx, hi);
        comp += ";";
        idx += ";";
    }
    std::string tail;
    add(tail, mix(c.last_hidden_bf16.data(), c.last_hidden_bf16.size() * 2));
    add(tail, mix(c.taps_bf16.data(), c.taps_bf16.size() * 2));
    add(tail, mix(c.dspark_win_kv_bf16.data(), c.dspark_win_kv_bf16.size() * 2));
    std::fprintf(stderr, "[ds41_engine] prefix_digest rank=%u seq=%d ok=%d last,taps,dspark=%s dwin=%d/%d carry_pos=%d,%d,%d rings=%s comp=%s idx=%s\n",
                 engine->cfg.rank, c.seq_len, ok ? 1 : 0, tail.c_str(), c.dspark_win_last_pos, c.dspark_win_valid_count,
                 c.carry_pos[0], c.carry_pos[1], c.carry_pos[2], rings.c_str(), comp.c_str(), idx.c_str());
    std::fprintf(stderr, "[ds41_engine] index_spread rank=%u keys=%d queries=%d\n",
                 engine->cfg.rank, key_spread, engine->tp4_runtime.index_query_spread());
}

inline void abort_cluster_fatal_locked(ds41_engine_t* engine) noexcept {
    engine->terminal_fault = true;
    engine->fatal_faulted = true;
    if (engine->cluster.is_active()) {
        // Poison the GPU ring and close TCP control sockets BEFORE blocking Engram thread join
        // so peers observe immediate EOF/fault rather than stalling behind transport timeouts.
        engine->cluster.abort_after_vision_fault();
    }
    // Drain/join background Engram prefetch threads before tearing down RoCE/SparkNet!
    engine->engram_store.finish_batch(false);
    engine->engram_store.finish_draft_prefetch();
    if (engine->cluster.is_active()) {
        const bool preserve_gpu =
            (engine->use_tp4_runtime && engine->tp4_runtime.teardown_quarantined()) ||
            nvme_kv_gpu_sync_lost(engine->nvme_kv);
        engine->tp4_runtime.release_tp2_ring_borrows(preserve_gpu); // before the ring slab goes away
        if (!engine->cluster.shutdown_and_close(false, preserve_gpu)) {
            if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
                engine->tp4_runtime.mark_teardown_quarantined();
            }
        }
    }
}

// Constructed strictly AFTER acquiring engine->mu so any exception unwinding
// latches terminal_fault and closes the cluster BEFORE engine->mu is released.
struct UnwindClusterAbortGuard {
    ds41_engine_t* engine = nullptr;
    int uncaught_before = 0;
    explicit UnwindClusterAbortGuard(ds41_engine_t* e) noexcept
        : engine(e), uncaught_before(std::uncaught_exceptions()) {}
    ~UnwindClusterAbortGuard() noexcept {
        if (engine && engine->cluster.is_active() && std::uncaught_exceptions() > uncaught_before) {
            abort_cluster_fatal_locked(engine);
        }
    }
};

inline bool checkpoint_slot_apply_and_vote_locked(
    ds41_engine_t* engine,
    int32_t slot_id,
    int32_t ckpt_id
) {
    if (!flush_pending_async_checkpoint_locked(engine)) {
        engine->terminal_fault = true;
        if (engine->cluster.is_active()) engine->cluster.mark_poisoned();
        return false;
    }
    trim_idle_ckpt_buffers_locked(engine);
    std::string cerr;
    auto& snap = engine->slot_checkpoints[static_cast<size_t>(slot_id)][static_cast<size_t>(ckpt_id)];
    const bool use_resident =
        (ckpt_id == 1) && ds41::runtime::ResidentSlotCheckpointMeta::env_enabled();
    const bool use_async_a7 =
        (ckpt_id == 0) && !use_resident && engine->tp4_runtime.a7_async_ckpt_enabled();
    bool local_ok = false;
    try {
        if (use_async_a7) {
            std::function<void()> on_done;
            if (prefix_digest_enabled()) {
                on_done = [engine, slot_id]() {
                    log_prefix_digest(engine, slot_id, engine->slot_checkpoints[static_cast<size_t>(slot_id)][0]);
                };
            }
            local_ok = engine->tp4_runtime.begin_async_checkpoint_slot_state(
                slot_id, snap, std::move(on_done), &cerr);
        } else {
            local_ok = engine->tp4_runtime.checkpoint_slot_state(
                slot_id, snap, &cerr, use_resident, /*defer_fault_poison=*/engine->cluster.is_active());
        }
    } catch (const std::exception& e) {
        local_ok = false;
        cerr = e.what();
    } catch (...) {
        local_ok = false;
        cerr = "unknown exception";
    }
    if (!local_ok) {
        std::fprintf(stderr, "[ds41_engine] rank=%u %s(slot=%d, ckpt=%d) failed: %s\n",
                     engine->cfg.rank,
                     use_async_a7 ? "begin_async_checkpoint_slot_state" : "checkpoint_slot_state",
                     slot_id, ckpt_id, cerr.c_str());
    } else if (engine->cluster.is_active() && !engine->cluster.probe_ring_pending_nonpoisoning()) {
        local_ok = false;
        std::fprintf(stderr, "[ds41_engine] rank=%u checkpoint_slot_state(slot=%d, ckpt=%d) detected ring fault\n",
                     engine->cfg.rank, slot_id, ckpt_id);
    }
    bool all_ok = false;
    const bool vote_ok = engine->tp4_runtime.vote_all_ranks(local_ok, &all_ok);
    if (engine->cluster.is_active() && engine->cfg.rank == 0) engine->cluster.note_collective_sync();
    if (!vote_ok || !all_ok) {
        if (use_async_a7) {
            (void)engine->tp4_runtime.cancel_pending_async_checkpoint(slot_id);
        }
        snap.invalidate();
        engine->terminal_fault = true;
        std::fprintf(stderr,
                     "[ds41_engine] rank=%u checkpoint_slot_state(slot=%d, ckpt=%d) FATAL (local_ok=%d vote_ok=%d all_ok=%d): poisoning mesh\n",
                     engine->cfg.rank, slot_id, ckpt_id, local_ok ? 1 : 0, vote_ok ? 1 : 0, all_ok ? 1 : 0);
        if (engine->cluster.is_active()) engine->cluster.mark_poisoned();
        return false;
    }
    if (!use_async_a7 && ckpt_id == 0 && prefix_digest_enabled()) {
        try {
            log_prefix_digest(engine, slot_id, engine->slot_checkpoints[static_cast<size_t>(slot_id)][0]);
        } catch (...) {
            std::fprintf(stderr, "[ds41_engine] rank=%u checkpoint_slot_state(slot=%d) diagnostic digest skipped\n",
                         engine->cfg.rank, slot_id);
        }
    }
    return true;
}

inline bool need_ckpt0_for_pre_think_locked(const ds41_engine_t* engine, const ActiveReq& r) noexcept {
    return engine->pre_think_ckpt_enabled &&
           ds41::pre_think_ckpt::eligible_prompt(
               r.prompt.data(), r.prompt.size(), engine->parked_mgr.min_prefix_tokens());
}

// Register continuation-only pre-<think> checkpoint {2, P - 1} alongside {0, P} when ckpt 0
// carries a valid PreThinkCarryDelta and (P - 1) reaches min_prefix_tokens.
inline void maybe_append_pre_think_ckpt_locked(
    const ds41_engine_t* engine,
    int32_t slot,
    int32_t cur_seq,
    std::vector<ds41::ParkedSlotPrefixManager::CheckpointEntry>& ckpts
) {
    if (!engine->pre_think_ckpt_enabled || slot < 0 ||
        static_cast<size_t>(slot) >= engine->slot_checkpoints.size()) {
        return;
    }
    const auto& ck0 = engine->slot_checkpoints[static_cast<size_t>(slot)][0];
    const int32_t pre_len = ck0.seq_len - 1;
    if (pre_len < engine->parked_mgr.min_prefix_tokens() || pre_len > cur_seq) return;
    if (!ck0.pre_think_valid_for(pre_len)) return;
    bool has_ckpt0 = false;
    for (const auto& e : ckpts) {
        if (e.ckpt_id == ds41::ParkedSlotPrefixManager::kCkptPreThink) return;
        if (e.ckpt_id == 0 && e.seq_len == ck0.seq_len) has_ckpt0 = true;
    }
    if (!has_ckpt0) return;
    ckpts.push_back({ds41::ParkedSlotPrefixManager::kCkptPreThink, pre_len});
    if (engine->cfg.rank == 0) std::fprintf(stderr, "[ds41_engine] pre_think_ckpt slot=%d stored at %d\n", slot, pre_len);
}

inline bool checkpoint_slot_lockstep_locked(
    ds41_engine_t* engine,
    int32_t slot_id,
    int32_t ckpt_id,
    bool* fatal_out = nullptr
) {
    if (fatal_out) *fatal_out = false;
    if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) return false;
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= engine->slot_checkpoints.size()) return false;
    if (ckpt_id < 0 || ckpt_id >= ds41::ParkedSlotPrefixManager::kMaxStoredCheckpoints) return false;
    if (!flush_pending_async_checkpoint_locked(engine)) {
        abort_cluster_fatal_locked(engine);
        if (fatal_out) *fatal_out = true;
        return false;
    }
    // Reject empty slots before broadcasting CMD_CHECKPOINT_SLOT so workers never enter a failing RPC.
    if (engine->tp4_runtime.kv_pool().slot_seq_len(slot_id) <= 0 ||
        engine->tp4_runtime.kv_pool().num_layers() <= 0) {
        return false;
    }
    if (engine->cluster.is_active() && engine->cfg.rank == 0) {
        if (!engine->cluster.broadcast_checkpoint_slot(slot_id, ckpt_id)) {
            abort_cluster_fatal_locked(engine);
            if (fatal_out) *fatal_out = true;
            return false;
        }
    }
    if (!checkpoint_slot_apply_and_vote_locked(engine, slot_id, ckpt_id)) {
        if (fatal_out) *fatal_out = true;
        return false;
    }
    return true;
}

// Rank-local part of a consuming checkpoint adoption, identical on every rank: restore the
// snapshot into the parked slot itself (truncating its pages to new_len), trim the token
// history, re-prime HFD and drop checkpoints the continuation will overwrite. Rank 0 refuses the
// adoption before broadcasting when the truncation would touch a page another slot holds
// (Ds41KvPool::pages_shared_from), so the pages it releases and appends into are its own.
inline bool apply_consuming_adopt_locked(
    ds41_engine_t* engine,
    int32_t slot_id,
    int32_t ckpt_id,
    int32_t new_len
) {
    if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) return false;
    if (!flush_pending_async_checkpoint_locked(engine)) return false;
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= engine->slot_checkpoints.size()) return false;
    if (ckpt_id < 0 || ckpt_id >= ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot) return false;
    if (engine->tp4_runtime.slot_state_faulted(slot_id)) return false; // votes "no" (quarantine)
    if (engine->tp4_runtime.kv_pool().pages_shared_from(slot_id, new_len)) {
        std::fprintf(stderr, "[ds41_engine] rank=%u consuming adopt(slot=%d, len=%d) refused: shared pages above len\n",
                     engine->cfg.rank, slot_id, new_len);
        return false;
    }
    const bool is_pre_think = ds41::pre_think_ckpt::is_pre_think_ckpt(ckpt_id);
    const int32_t store_id = ds41::pre_think_ckpt::storage_ckpt_id(ckpt_id);
    if (store_id < 0 || store_id >= ds41::ParkedSlotPrefixManager::kMaxStoredCheckpoints) return false;
    if (!nvme_kv_cancel_and_check_fence_locked(engine, slot_id)) return false;
    const auto& snap = engine->slot_checkpoints[static_cast<size_t>(slot_id)][static_cast<size_t>(store_id)];
    if (is_pre_think && (!engine->pre_think_ckpt_enabled || !snap.pre_think_valid_for(new_len))) {
        std::fprintf(stderr, "[ds41_engine] rank=%u consuming adopt(slot=%d, ckpt=%d, len=%d) refused: invalid pre-think snapshot\n",
                     engine->cfg.rank, slot_id, ckpt_id, new_len);
        return false;
    }
    std::string rerr;
    if (!engine->tp4_runtime.restore_slot_state(slot_id, snap, &rerr, is_pre_think ? new_len : 0)) {
        std::fprintf(stderr, "[ds41_engine] rank=%u restore_slot_state(slot=%d, ckpt=%d) failed: %s\n",
                     engine->cfg.rank, slot_id, ckpt_id, rerr.c_str());
        return false;
    }
    auto& hist = engine->slot_history[static_cast<size_t>(slot_id)];
    if (new_len >= 0 && hist.size() > static_cast<size_t>(new_len)) {
        hist.resize(static_cast<size_t>(new_len));
    }
    engine->tp4_runtime.follow_draft_vocab(slot_id, hist);
    if (engine->tp4_runtime.hfd_enabled()) {
        (void)engine->tp4_runtime.reset_hfd_slot(slot_id);
        if (hist.size() >= 2u) {
            (void)engine->tp4_runtime.prime_hfd_slot(slot_id, hist.data(), static_cast<int32_t>(hist.size()));
        }
    }
    // Drop any checkpoint beyond `new_len` AND immediately invalidate any `resident_in_place`
    // checkpoint on this slot since subsequent decode steps will mutate GPU buffers in-place!
    for (int c = 0; c < ds41::ParkedSlotPrefixManager::kMaxStoredCheckpoints; ++c) {
        auto& ck = engine->slot_checkpoints[static_cast<size_t>(slot_id)][static_cast<size_t>(c)];
        if (ck.seq_len > new_len || ck.resident_in_place) {
            ck.invalidate();
        }
    }
    return true;
}

inline bool kv_vmm_is_faulted(const ds41_engine_t* engine) noexcept {
    if (!engine) return true;
    if (engine->kv_vmm_faulted) return true;
    // Unresolved NVMe spill/restore GPU DMA or sticky async-checkpoint failure is terminal
    // regardless of KV allocation backend!
    if (nvme_kv_gpu_sync_lost(engine->nvme_kv)) return true;
    if (engine->tp4_runtime.teardown_quarantined() ||
        engine->tp4_runtime.async_ckpt_faulted() ||
        engine->tp4_runtime.kv_pool().gpu_sync_lost()) {
        return true;
    }
    if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized() &&
        engine->tp4_runtime.kv_pool().vmm_faulted()) {
        return true;
    }
    return false;
}

inline bool engine_has_terminal_fault(const ds41_engine_t* engine) noexcept {
    if (!engine) return true;
    return engine->fatal_faulted || engine->terminal_fault || kv_vmm_is_faulted(engine);
}

inline void latch_kv_vmm_fatal_locked(ds41_engine_t* engine, const char* why) noexcept {
    if (!engine) return;
    engine->terminal_fault = true;
    engine->fatal_faulted = true;
    if (engine->kv_vmm_enabled) {
        engine->kv_vmm_faulted = true;
        if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
            engine->tp4_runtime.kv_pool().set_vmm_faulted();
        }
    }
    engine->cluster.poison_and_abort_ctrl();
    std::fprintf(stderr, "[%s] rank=%u FATAL (%s): engine and mesh latched faulted\n",
                 engine->kv_vmm_enabled ? "ds41_kv_vmm" : "ds41_engine",
                 engine->cfg.rank, why ? why : "unknown");
}

inline uint8_t kv_vmm_local_pressure_flag(const ds41_engine_t* engine, uint64_t floor_mib) noexcept {
    if (!engine || !engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) return 0u;
    const auto& vcfg = engine->tp4_runtime.kv_pool().vmm_config();
    uint64_t avail_mib = 0ULL;
    const bool has_avail = ds41::kv_vmm::read_proc_memavailable_mib_noalloc(avail_mib);
    if (!has_avail) return 1u;
    return (avail_mib < floor_mib + vcfg.pressure_margin_mib) ? uint8_t{1} : uint8_t{0};
}

inline bool reset_slot_local_fenced_locked(ds41_engine_t* engine, int32_t slot_id) {
    if (!reset_slot_local_locked(engine, slot_id)) return false;
    if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
        if (cudaStreamSynchronize(engine->tp4_runtime.stream()) != cudaSuccess) {
            engine->tp4_runtime.mark_teardown_quarantined();
            return false;
        }
    }
    return true;
}

// All-rank admission of a consuming adoption (same two-vote protocol as a resume): every rank
// applies, then votes; on any "no" every rank resets the slot locally (the parked state is gone
// everywhere, no rank continues alone). Returns false only when fatal on every rank.
// Uniform cross-rank pre-flush boundary before recoverable admission votes.
// Coordinates any rank-local flush/sync failure via vote_all_ranks so peers never
// block on mismatched collective participation, and poisons the mesh on failure.
inline bool admission_preflush_all_ranks_locked(ds41_engine_t* engine, const char* tag) {
    if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) return true;
    bool local_ok = true;
    if (engine->tp4_runtime.has_pending_dspark_seed() ||
        engine->tp4_runtime.has_inflight_dspark_win_slots()) {
        std::string ferr;
        try {
            local_ok = engine->tp4_runtime.flush_and_sync_pending_dspark_window(
                &ferr, /*defer_fault_poison=*/engine->cluster.is_active());
        } catch (const std::exception& e) {
            local_ok = false;
            ferr = e.what();
        } catch (...) {
            local_ok = false;
            ferr = "unknown exception";
        }
        if (!local_ok) {
            std::fprintf(stderr, "[ds41_engine] rank=%u %s pre-flush failed: %s\n",
                         engine->cfg.rank, tag, ferr.c_str());
        }
    } else if (engine->cluster.is_active() && !engine->cluster.probe_ring_pending_nonpoisoning()) {
        local_ok = false;
        std::fprintf(stderr, "[ds41_engine] rank=%u %s pre-flush detected ring/transport fault\n",
                     engine->cfg.rank, tag);
    }
    bool all_ok = false;
    const bool vote_ok = engine->tp4_runtime.vote_all_ranks(local_ok, &all_ok);
    if (engine->cluster.is_active() && engine->cfg.rank == 0) engine->cluster.note_collective_sync();
    if (!vote_ok || !all_ok) {
        std::fprintf(stderr,
                     "[ds41_engine] rank=%u %s pre-flush FATAL (local_ok=%d vote_ok=%d all_ok=%d): aborting cluster\n",
                     engine->cfg.rank, tag, local_ok ? 1 : 0, vote_ok ? 1 : 0, all_ok ? 1 : 0);
        abort_cluster_fatal_locked(engine);
        return false;
    }
    return true;
}

inline bool consuming_adopt_apply_and_vote_locked(
    ds41_engine_t* engine,
    int32_t slot_id,
    int32_t ckpt_id,
    int32_t new_len,
    bool* committed
) {
    if (committed) *committed = false;
    if (!admission_preflush_all_ranks_locked(engine, "consuming adopt")) return false;
    bool local_ok = false;
    const bool ok = ds41::kv_vmm::run_vmm_guarded_admission(
        engine->kv_vmm_enabled,
        [&]() noexcept { return kv_vmm_is_faulted(engine); },
        [&]() {
            local_ok = apply_consuming_adopt_locked(engine, slot_id, ckpt_id, new_len);
            return local_ok;
        },
        [&](bool mine, bool* all_ok) {
            const bool t = engine->tp4_runtime.vote_all_ranks(mine, all_ok);
            if (t && engine->cluster.is_active() && engine->cfg.rank == 0) engine->cluster.note_collective_sync();
            return t;
        },
        [&]() {
            std::fprintf(stderr, "[ds41_engine] rank=%u consuming adopt vote failed (local_ok=%d): resetting slot %d\n",
                         engine->cfg.rank, local_ok ? 1 : 0, slot_id);
            return reset_slot_local_fenced_locked(engine, slot_id);
        },
        [&]() noexcept {
            latch_kv_vmm_fatal_locked(engine, "consuming adopt admission FATAL");
            abort_cluster_fatal_locked(engine);
        },
        committed);
    if (!ok) {
        std::fprintf(stderr, "[ds41_engine] rank=%u consuming adopt admission FATAL\n", engine->cfg.rank);
        abort_cluster_fatal_locked(engine);
    }
    return ok;
}

// Rank 0: consuming adoption of a parked slot's checkpoint. Returns false only on a fatal error
// (every rank fails together); *committed tells whether the slot now holds the request. When it
// did not commit, every rank has reset the slot (it is no longer parked).
inline bool adopt_parked_slot_lockstep_locked(
    ds41_engine_t* engine,
    int32_t slot_id,
    int32_t ckpt_id,
    int32_t new_len,
    bool* committed
) {
    if (committed) *committed = false;
    if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) return true;
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= engine->slot_checkpoints.size()) return true;
    if (ckpt_id < 0 || ckpt_id >= ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot) return true;
    if (engine->cluster.is_active() && engine->cfg.rank == 0) {
        if (!engine->cluster.broadcast_adopt_parked(slot_id, ckpt_id, new_len)) {
            abort_cluster_fatal_locked(engine);
            return false;
        }
    }
    bool ok = false;
    if (!consuming_adopt_apply_and_vote_locked(engine, slot_id, ckpt_id, new_len, &ok)) return false;
    if (!ok) return true;
    auto& hist = engine->slot_history[static_cast<size_t>(slot_id)];
    if (engine->tage_ras) {
        const uint32_t cur_tlen = engine->tage_ras->slot_length(slot_id);
        const uint32_t tgt_tlen = static_cast<uint32_t>(std::max<int32_t>(0, new_len));
        if (cur_tlen >= tgt_tlen) {
            engine->tage_ras->rollback_slot(slot_id, cur_tlen - tgt_tlen);
        } else {
            engine->tage_ras->reset_slot(slot_id);
            if (!hist.empty()) {
                engine->tage_ras->on_tokens_committed(
                    slot_id, hist.data(), std::min<size_t>(hist.size(), static_cast<size_t>(tgt_tlen)));
            }
        }
    }
    if (static_cast<size_t>(slot_id) < engine->slot_resume_prov.size()) {
        engine->slot_resume_prov[static_cast<size_t>(slot_id)].adopt_checkpoint(new_len);
    }
    (void)engine->parked_mgr.adopt_slot(slot_id);
    engine->slot_in_use[static_cast<size_t>(slot_id)] = 1u;
    if (committed) *committed = true;
    return true;
}

// DS41_PREFIX_RESUME: rank-local part of a resume, identical on every rank (rank 0 via
// resume_child_from_parked_lockstep_locked, workers via CMD_ADOPT_PARKED with
// ds41::prefix_resume::kAdoptFlagResume). The donor (parked, or running with
// DS41_PREFIX_INFLIGHT_SHARE) stays as it is: the empty child slot gets reference-counted
// read-only copies of the donor's page-table entries for [0, keep_len), its own zeroed
// rings/carries, and the donor's Engram token history [0, replay_start).
// On failure the caller resets the child (which drops the page references).
// DS41_L20_CKPT (kAdoptFlagL20): l20_prompt_len > 0 is the length of the new prompt, and replay_start ==
// keep_len is the boundary. The child then takes the donor's Layer-20 checkpoint instead of a write redirect.
inline bool apply_prefix_resume_locked(
    ds41_engine_t* engine,
    int32_t child_slot,
    int32_t donor_slot,
    int32_t replay_start,
    int32_t keep_len,
    int32_t l20_prompt_len = 0
) {
    if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) return false;
    const size_t n_slots = engine->slot_checkpoints.size();
    if (child_slot < 0 || donor_slot < 0 || child_slot == donor_slot ||
        static_cast<size_t>(child_slot) >= n_slots || static_cast<size_t>(donor_slot) >= n_slots) {
        return false;
    }
    if (engine->tp4_runtime.slot_state_faulted(donor_slot)) return false; // votes "no" (quarantine)
    const auto& dhist = engine->slot_history[static_cast<size_t>(donor_slot)];
    if (replay_start <= 0 || (l20_prompt_len > 0 ? keep_len != replay_start : keep_len <= replay_start) ||
        dhist.size() < static_cast<size_t>(keep_len)) {
        return false;
    }
    if (!engine->tp4_runtime.kv_pool().share_prefix_pages(child_slot, donor_slot, keep_len)) {
        std::fprintf(stderr, "[ds41_engine] rank=%u share_prefix_pages(child=%d, donor=%d, w=%d) failed\n",
                     engine->cfg.rank, child_slot, donor_slot, keep_len);
        return false;
    }
    // share_prefix_pages synchronized the stream: a running donor's chunk has reported by now.
    if (engine->tp4_runtime.slot_state_faulted(donor_slot)) return false;
    std::string rerr;
    if (l20_prompt_len > 0) {
        if (!engine->tp4_runtime.prepare_l20_resume(child_slot, donor_slot, keep_len, l20_prompt_len, &rerr)) {
            std::fprintf(stderr, "[ds41_engine] rank=%u prepare_l20_resume(slot=%d, donor=%d, c=%d, P=%d) failed: %s\n",
                         engine->cfg.rank, child_slot, donor_slot, keep_len, l20_prompt_len, rerr.c_str());
            return false;
        }
    } else if (!engine->tp4_runtime.arm_prefix_resume(child_slot, replay_start, keep_len, &rerr)) {
        std::fprintf(stderr, "[ds41_engine] rank=%u arm_prefix_resume(slot=%d, s=%d, w=%d) failed: %s\n",
                     engine->cfg.rank, child_slot, replay_start, keep_len, rerr.c_str());
        return false;
    }
    auto& hist = engine->slot_history[static_cast<size_t>(child_slot)];
    hist.assign(dhist.begin(), dhist.begin() + replay_start);
    engine->tp4_runtime.follow_draft_vocab(child_slot, hist);
    if (engine->tp4_runtime.hfd_enabled()) {
        (void)engine->tp4_runtime.reset_hfd_slot(child_slot);
        if (hist.size() >= 2u) {
            (void)engine->tp4_runtime.prime_hfd_slot(child_slot, hist.data(), static_cast<int32_t>(hist.size()));
        }
    }
    clear_slot_checkpoints_locked(engine, child_slot);
    return true;
}

// DS41_PREFIX_RESUME admission, run identically on EVERY rank right after CMD_ADOPT_PARKED
// (ds41::prefix_resume::run_resume_admission): apply + vote; on a "no" vote every rank resets the
// child locally and a second vote acknowledges the rollback. Returns false (fatal on every rank)
// if a vote transport failed or any rank could not reset; *committed tells whether it resumed.
// With l20_prompt_len > 0 the ranks that agreed then run layers 20..39 below the boundary together; a
// failure there is fatal like that of any forward.
inline bool prefix_resume_apply_and_vote_locked(
    ds41_engine_t* engine,
    int32_t child_slot,
    int32_t donor_slot,
    int32_t replay_start,
    int32_t keep_len,
    bool* committed,
    int32_t l20_prompt_len = 0
) {
    if (committed) *committed = false;
    if (!admission_preflush_all_ranks_locked(engine, "prefix_resume")) return false;
    bool local_ok = false, resumed = false;
    const bool ok = ds41::kv_vmm::run_vmm_guarded_admission(
        engine->kv_vmm_enabled,
        [&]() noexcept { return kv_vmm_is_faulted(engine); },
        [&]() {
            local_ok = apply_prefix_resume_locked(engine, child_slot, donor_slot, replay_start, keep_len, l20_prompt_len);
            return local_ok;
        },
        [&](bool mine, bool* all_ok) {
            const bool t = engine->tp4_runtime.vote_all_ranks(mine, all_ok);
            if (t && engine->cluster.is_active() && engine->cfg.rank == 0) engine->cluster.note_collective_sync();
            return t;
        },
        [&]() {
            std::fprintf(stderr, "[ds41_engine] rank=%u prefix_resume vote failed (local_ok=%d): rolling back child %d\n",
                         engine->cfg.rank, local_ok ? 1 : 0, child_slot);
            // On every rank, also on those that voted yes: the stores must stay equal.
            if (l20_prompt_len > 0) engine->tp4_runtime.rollback_l20_resume();
            return reset_slot_local_fenced_locked(engine, child_slot);
        },
        [&]() noexcept {
            latch_kv_vmm_fatal_locked(engine, "prefix_resume admission FATAL");
            abort_cluster_fatal_locked(engine);
        },
        &resumed);
    if (!ok) {
        std::fprintf(stderr, "[ds41_engine] rank=%u prefix_resume admission FATAL (vote transport or rollback failed)\n",
                     engine->cfg.rank);
        abort_cluster_fatal_locked(engine);
        return false;
    }
    if (resumed && l20_prompt_len > 0) {
        std::string rerr;
        bool ran = false; // an exception on one rank must not leave the others waiting in a collective
        try { ran = engine->tp4_runtime.run_l20_resume(child_slot, &rerr); } catch (...) {}
        if (!ran) {
            std::fprintf(stderr, "[ds41_engine] rank=%u run_l20_resume(slot=%d, c=%d, P=%d) FATAL: %s\n",
                         engine->cfg.rank, child_slot, keep_len, l20_prompt_len, rerr.c_str());
            abort_cluster_fatal_locked(engine);
            return false;
        }
        if (engine->cluster.is_active() && engine->cfg.rank == 0) engine->cluster.note_collective_sync();
    }
    if (committed) *committed = resumed;
    return true;
}

// Rank 0: broadcast + local resume of the freshly allocated `child_slot` from `donor_slot`, a parked
// slot or (DS41_PREFIX_INFLIGHT_SHARE) the slot of a running request.
// The donor is NOT consumed (stays parked or running, keeps its checkpoints, LRU tick unchanged).
// Returns false only on a fatal (transport) error; *committed tells whether the child resumed.
// On a recoverable failure every rank has already reset the child.
inline bool resume_child_from_parked_lockstep_locked(
    ds41_engine_t* engine,
    int32_t child_slot,
    int32_t donor_slot,
    const ds41::prefix_resume::Plan& plan,
    bool* committed
) {
    if (committed) *committed = false;
    if (!plan.found) return true;
    const bool l20 = plan.level == ds41::prefix_resume::kLevelL20;
    if (engine->cluster.is_active() && engine->cfg.rank == 0) {
        if (!engine->cluster.broadcast_adopt_parked(
                child_slot, static_cast<int32_t>(l20 ? ds41::prefix_resume::kAdoptFlagL20 : ds41::prefix_resume::kAdoptFlagResume),
                plan.replay_start, l20 ? plan.prompt_len : plan.keep_len, donor_slot)) {
            abort_cluster_fatal_locked(engine);
            return false;
        }
    }
    bool ok = false;
    if (!prefix_resume_apply_and_vote_locked(engine, child_slot, donor_slot, plan.replay_start, plan.keep_len, &ok,
                                             l20 ? plan.prompt_len : 0)) {
        return false;
    }
    if (!ok) return true;
    if (engine->tage_ras) {
        auto& hist = engine->slot_history[static_cast<size_t>(child_slot)];
        engine->tage_ras->reset_slot(child_slot);
        if (!hist.empty()) engine->tage_ras->on_tokens_committed(child_slot, hist.data(), hist.size());
    }
    // Child provenance (see include/ds41_prefix_resume.hpp), derived from the donor's:
    //   strict: level 1 replays the cold chunk [s, s+C) with donor entries [0, w) and exact
    //           rows writing [w, s+C), so [0, s+C) is strict; level 2 keeps only the donor's
    //           strict prefix below s and freezes.
    //   relaxed: donor entries [0, w); the replay chunks extend it from there.
    //   DS41_L20_CKPT leaves the state of a checkpoint at the boundary.
    if (static_cast<size_t>(child_slot) < engine->slot_resume_prov.size() &&
        static_cast<size_t>(donor_slot) < engine->slot_resume_prov.size()) {
        auto pv = engine->slot_resume_prov[static_cast<size_t>(donor_slot)];
        const int32_t C = engine->max_prefill_chunk;
        if (l20) {
            pv.adopt_checkpoint(plan.keep_len);
        } else if (plan.level == ds41::prefix_resume::kLevelStrict) {
            pv.strict_end = plan.replay_start + C;
            pv.strict_chunk = C;
            pv.strict_frozen = false;
        } else {
            pv.strict_end = std::min(pv.strict_end, ds41::prefix_resume::floor_to(plan.replay_start, std::max(1, C)));
            pv.strict_frozen = true;
        }
        pv.relaxed_end = std::min(pv.relaxed_end, plan.keep_len);
        engine->slot_resume_prov[static_cast<size_t>(child_slot)] = pv;
    }
    if (committed) *committed = true;
    return true;
}

// DS41_L20_CKPT (rank 0): the parked donor whose Layer-20 checkpoint leaves the least work, if that is less
// than prefilling `other_rows` rows on what the parked slots offer otherwise. Text only.
inline ds41::prefix_resume::Plan plan_l20_resume_locked(
    const ds41_engine_t* engine, const int32_t* prompt, size_t prompt_len,
    uint64_t req_ns_id, bool req_glp_active, uint64_t salt_id, int32_t other_rows, int32_t* donor_slot
) {
    namespace l20 = ds41::l20_ckpt;
    ds41::prefix_resume::Plan best{};
    // No other wide forward may run while a prefill chunk is suspended (DS41_PREFILL_SLICE).
    if (!engine->l20_ckpt_enabled || engine->slice.active()) return best;
    const auto th = prefix_dispatch_thresholds(engine, req_glp_active);
    uint64_t best_lru = 0u;
    for (const auto& c : engine->parked_mgr.lcp_candidates_in_namespace(prompt, prompt_len, l20::kGranule,
                                                                        req_ns_id, salt_id)) {
        const size_t s = static_cast<size_t>(c.slot_id);
        if (c.slot_id < 0 || s >= engine->slot_resume_prov.size()) continue;
        if (s < engine->slot_images.size() && !engine->slot_images[s].empty()) continue;
        const int32_t lcp = std::min({c.lcp, c.kv_tokens, engine->tp4_runtime.kv_pool().slot_seq_len(c.slot_id)});
        const l20::Plan p = l20::plan(engine->tp4_runtime.l20_ckpt_meta(c.slot_id), lcp, static_cast<int32_t>(prompt_len),
                                      engine->max_prefill_chunk, engine->slot_resume_prov[s], th);
        if (!l20::beats(p, other_rows)) continue;
        if (!best.found || p.boundary > best.keep_len || (p.boundary == best.keep_len && c.lru_tick > best_lru)) {
            best = l20::as_resume_plan(p, lcp);
            *donor_slot = c.slot_id;
            best_lru = c.lru_tick;
        }
    }
    return best;
}

// Prefix-cache outcome counters of one request, once its reuse is final: at admission, or for a
// held request (DS41_PREFIX_INFLIGHT_SHARE) when it leaves the hold. With DS41_PREFIX_SPLIT a queued prompt may still begin to
// wait, so a miss counts at its first chunk.
inline void note_prefix_outcome_locked(ds41_engine_t* engine, ActiveReq& r) noexcept {
    if (r.prefix_outcome_noted || r.split_key != 0ULL) return;
    r.prefix_outcome_noted = true;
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

// ============================================================================
// DS41_PREFIX_INFLIGHT_SHARE: running requests as resume donors (rank 0; planner and safety
// argument in include/ds41_prefix_resume.hpp). Workers only ever see CMD_ADOPT_PARKED + resume.
// ============================================================================
inline bool prefix_inflight_active(const ds41_engine_t* engine) noexcept {
    return engine->prefix_inflight_share_enabled && engine->use_tp4_runtime && engine->tp4_runtime.is_initialized() &&
           engine->prefix_park_enabled && engine->prefix_resume_level > 0 && engine->batch_invariant_exact;
}

// DS41_DECODE_SHARE on one rank: next to an answer the chunks of a prompt run as passes that stop between layers.
inline bool passes_beside_answers(const ds41_engine_t* engine) {
    return engine->slice.share.on() && engine->slice.cfg.force_mask == 0u && !engine->cluster.is_active() && engine->use_tp4_runtime &&
           !engine->prefill_prof.enabled && !engine->profile_ops_enabled && !engine->tp4_runtime.glp_loaded_active();
}

// Does a step count the running answers before it picks prefill? If not, no rule for prefill depends on them. One rank
// counts them only for DS41_DECODE_SHARE.
inline bool step_counts_answers(const ds41_engine_t* engine) {
    const auto& slice = engine->slice;
    return (slice.cfg.enabled && engine->cluster.is_active()) || slice.cfg.force_mask != 0u || slice.active() ||
           (slice.share.on() && slice.cfg.force_mask == 0u) ||
           (engine->paired_32k_ready && engine->tp4_runtime.paired_32k_enabled());
}

// Prompts up to 2,048 tokens go together in one batch if the experts are on the drive (DS41_PACKED_SHORT_PREFILL).
inline bool packed_short_prefill(const ds41_engine_t* engine) {
    return engine->slice.cfg.packed_short.enabled &&
           (nvme_offload_active_locked(engine) || std::getenv("DS41_PACKED_SHORT_PREFILL") != nullptr);
}
inline int32_t short_prompt_rows(const ds41_engine_t* engine) {
    const int32_t rows = ds41::prefill_short_prompt_threshold(engine->batch_prefill_enabled);
    return packed_short_prefill(engine) ? std::max<int32_t>(rows, engine->slice.cfg.packed_short.max_prompt_tokens) : rows;
}
// Rows of one batch of short prompts, and how many of them a step takes.
inline int short_batch_rows(const ds41_engine_t* engine) {
    const bool dspark = engine->tp4_runtime.has_dspark();
    const int cap = dspark ? std::min(ds41::kPrefillBatchMaxRows, dspark_batch_tap_row_cap(engine)) : ds41::kPrefillBatchMaxRows;
    if (!packed_short_prefill(engine)) return cap;
    const bool clamp = engine->batch_invariant_exact || dspark;
    const int rows = ds41::packed_prefill::PackedShortPrefillPlanner(engine->slice.cfg.packed_short)
                         .effective_batch_cap(cap, engine->max_prefill_chunk, clamp);
    return clamp ? std::min(rows, cap) : rows;
}
inline int32_t max_short_prompts(const ds41_engine_t* engine) noexcept {
    return engine->batch_prefill_enabled ? static_cast<int32_t>(std::max<uint32_t>(16u, max_active_requests(engine))) : 4;
}
inline ds41::PrefillOrder prefill_order_of(const ds41_engine_t* engine) {
    ds41::PrefillOrder order = engine->prefill_order;
    order.one_group = (engine->slice.share.on() && engine->slice.cfg.force_mask == 0u) || nvme_offload_active_locked(engine);
    return order;
}

// The chunks of a prompt without images. Longer ones than usual only while no other request is here: a pass that is
// shared or cut beside an answer keeps to the usual size. `arriving` = 1 for a forecast before a new request is in reqs.
inline ds41::ChunkRule text_chunks(const ds41_engine_t* engine, size_t arriving = 0u) {
    if (!nvme_offload_active_locked(engine)) return {};
    ds41::ChunkRule rule = engine->prefill_chunks;
    if (engine->reqs.size() + arriving > 1u) rule.long_rows = 0;
    return rule;
}

// Do the rows [lo, hi) of this prompt run as a vision chunk? After a reused prefix (DS41_PREFIX_XMODAL) also if the cold
// chunk of these rows holds an image that is already in the prefix.
inline bool is_vision_chunk(const ds41_engine_t* engine, const ActiveReq& q, int32_t lo, int32_t hi) noexcept {
    if (!engine->vision_enabled) return false;
    if (q.has_vision && !q.vis_positions.empty()) {
        const auto it = std::lower_bound(q.vis_positions.begin(), q.vis_positions.end(), static_cast<uint32_t>(lo));
        if (it != q.vis_positions.end() && *it < static_cast<uint32_t>(hi)) return true;
    }
    return engine->prefix_xmodal_enabled &&
           ds41::prefix_image::chunk_vision_class(q.images, lo, hi, engine->max_prefill_chunk, q.prefix_reused > 0);
}

// DS41_PREFILL_SHARED: do prompts share passes, is this one in the prefill queue, and can its next chunk take part?
inline bool prompts_share_passes(const ds41_engine_t* engine) {
    return engine->use_tp4_runtime && engine->tp4_runtime.shared_prefill_max_parts() >= 2 && engine->slice.cfg.force_mask == 0u &&
           !engine->prefill_prof.enabled && !engine->profile_ops_enabled && !engine->tp4_runtime.glp_loaded_active();
}
inline bool waits_for_prefill(const ActiveReq& q) noexcept {
    return !q.cancelled && !q.faulted() && !q.exact_prefix_hit_pending_sample && !q.inflight_hold.active() &&
           q.prefill_done < static_cast<int32_t>(q.prompt.size());
}
// DS41_FOLLOWUP_SHARED: rows that this request may put into a pass with other follow-ups, 0 = it runs alone.
inline int followup_rows_to_share(const ActiveReq& q) noexcept {
    return !waits_for_prefill(q) ? 0 : ds41::followup_pass::rows_to_share(
        q.micro_cont, !q.has_vision && q.images.empty(), q.split_key != 0ULL,
        static_cast<int>(q.prompt.size()) - q.prefill_done, q.resume_first_chunk);
}
// `cap`: the most rows that a chunk has in this step (DS41_TP2_INTERLEAVE_CHUNK).
inline bool can_share_pass(const ds41_engine_t* engine, const ActiveReq& q, size_t arriving = 0u, int32_t cap = INT32_MAX) noexcept {
    const int32_t left = static_cast<int32_t>(q.prompt.size()) - q.prefill_done;
    const int32_t end = q.prefill_done + std::min(left, engine->max_prefill_chunk);
    const ds41::ChunkRule rule = q.has_vision ? ds41::ChunkRule{} : text_chunks(engine, arriving);
    return waits_for_prefill(q) && !q.micro_cont && q.resume_first_chunk == 0 &&
           ds41::next_chunk_is_usual(left, engine->max_prefill_chunk, rule, cap) &&
           !is_vision_chunk(engine, q, q.prefill_done, end);
}

// Which prefill chunks a new request could share a pass over the experts with right now. A chunk behind a reused prefix
// shares with nothing, so such requests do not count. `arriving` = 0 if the request that asks is in reqs already.
inline ds41::reuse_cost::Passes prefill_passes_locked(const ds41_engine_t* engine, size_t arriving = 1u) {
    ds41::reuse_cost::Passes p{};
    if (!engine->use_tp4_runtime || engine->tp4_runtime.glp_loaded_active()) return p;
    p.chunk = engine->max_prefill_chunk;
    p.prompts = prompts_share_passes(engine) ? engine->tp4_runtime.shared_prefill_max_parts() : 0;
    p.short_rows = short_prompt_rows(engine);
    p.chunks = text_chunks(engine, arriving);
    p.own_tail = engine->tp4_runtime.tp1_layer_major_tail();
    const bool groups = engine->slice.digest != 1 && !engine->profile_ops_enabled;
    p.own = groups ? engine->tp4_runtime.tp1_layer_major_subchunks(p.chunk) : 0;
    const bool beside_answers = !step_counts_answers(engine) || passes_beside_answers(engine);
    for (const auto& [id, q] : engine->reqs) {
        if (q.cancelled || q.faulted()) continue;
        const int32_t left = static_cast<int32_t>(q.prompt.size()) - q.prefill_done;
        if (left <= 0 && !beside_answers) p.own = 0; // then the chunks of one prompt go one by one
        if (waits_for_prefill(q) && engine->slice.suspended_part(id) == nullptr) {
            p.note_waiting(static_cast<int>(q.prompt.size()), left, can_share_pass(engine, q, arriving));
        }
    }
    return p;
}

// The same for the rule of DS41_PREFIX_PASS_COST. Without it every reuse pays.
inline ds41::reuse_cost::Passes expert_passes_locked(const ds41_engine_t* engine, size_t arriving = 1u) {
    return engine->prefix_pass_cost_enabled ? prefill_passes_locked(engine, arriving) : ds41::reuse_cost::Passes{};
}

// Is a prompt of P tokens faster if it starts at the cached token `start` than cold?
inline bool reuse_pays(uint64_t request_id, int32_t P, const char* what, int32_t start, int32_t first_chunk,
                       const ds41::reuse_cost::Passes& passes, int64_t margin = ds41::reuse_cost::kMargin) {
    if (ds41::reuse_cost::pays(P, start, first_chunk, passes, margin)) return true;
    std::fprintf(stderr, "[ds41_engine] prefix_pass_cost req=%llu P=%d: %s of %d tokens not used, cold is faster (waiting=%d)\n",
                 static_cast<unsigned long long>(request_id), P, what, start, passes.waiting);
    return false;
}

// Every running request as a donor candidate, oldest admission first. `internal`: for an internal request (DS41_PREFIX_SPLIT).
inline std::vector<ds41::prefix_resume::LiveDonor> live_prefix_donors_locked(const ds41_engine_t* engine, bool internal) {
    std::vector<ds41::prefix_resume::LiveDonor> out;
    out.reserve(engine->reqs.size());
    const auto& pool = engine->tp4_runtime.kv_pool();
    for (const auto& [id, q] : engine->reqs) {
        if (q.slot_id < 0 || static_cast<size_t>(q.slot_id) >= engine->slot_resume_prov.size()) continue;
        ds41::prefix_resume::LiveDonor d{};
        d.slot_id = q.slot_id;
        d.request_id = id;
        d.serial = q.admit_serial;
        d.namespace_id = q.cache_ns_id;
        d.salt_id = q.cache_salt_id;
        d.tokens = q.prompt.data();
        d.prompt_len = static_cast<int32_t>(q.prompt.size());
        d.prefill_done = q.prefill_done;
        // A suspended chunk (DS41_PREFILL_SLICE) is already cut and has cleared resume_first_chunk.
        // A chunk with forced prefill kernels (DS41_PREFIX_MICRO_CONT) is never sliced.
        const auto* suspended = engine->slice.suspended_part(id);
        d.first_chunk = suspended ? suspended->rows : q.resume_first_chunk;
        d.first_forced = !suspended && q.resume_force_class;
        d.seq_len = pool.slot_seq_len(q.slot_id);
        d.redirect_armed = pool.resume_redirect_armed(q.slot_id);
        d.cancelled = q.cancelled;
        d.faulted = q.faulted() || engine->tp4_runtime.slot_state_faulted(q.slot_id);
        d.waiting = q.inflight_hold.active();
        d.no_reuse = q.vision_no_park || q.resume_no_park || q.live_donor_refused ||
                     (internal && !ds41::prefix_split::may_lead_internal(q.prefill_done, suspended != nullptr));
        d.prov = engine->slot_resume_prov[static_cast<size_t>(q.slot_id)];
        out.push_back(d);
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.serial < b.serial; });
    return out;
}

// The donor slot's own token history must repeat the prompt over everything the plan keeps.
inline bool donor_history_matches_locked(
    const ds41_engine_t* engine, int32_t donor_slot, const int32_t* prompt, int32_t keep_len
) noexcept {
    if (donor_slot < 0 || static_cast<size_t>(donor_slot) >= engine->slot_history.size() || !prompt || keep_len <= 0) {
        return false;
    }
    const auto& h = engine->slot_history[static_cast<size_t>(donor_slot)];
    return h.size() >= static_cast<size_t>(keep_len) && std::equal(prompt, prompt + keep_len, h.begin());
}

// For ds41::prefix_split::closes_circle(): replaces `id` by the request that it waits for.
inline bool next_leader_locked(const ds41_engine_t* engine, uint64_t& id) noexcept {
    const auto it = engine->reqs.find(id);
    if (it == engine->reqs.end() || !it->second.inflight_hold.active()) return false;
    const auto& h = it->second.inflight_hold;
    const auto lead = engine->reqs.find(h.leader_id);
    if (lead == engine->reqs.end() || lead->second.admit_serial != h.leader_serial) return false;
    id = h.leader_id;
    return true;
}

// Plan a held request again: against the running requests and, since its leader may have parked
// (finished, or cancelled with DS41_PREFIX_CANCEL_PARK), the parked slots.
inline ds41::prefix_resume::InflightChoice plan_held_request_locked(const ds41_engine_t* engine, const ActiveReq& r) {
    namespace pr = ds41::prefix_resume;
    std::vector<pr::LiveDonor> donors = live_prefix_donors_locked(engine, r.split_key != 0ULL);
    auto parked = engine->parked_mgr.lcp_candidates_in_namespace(
        r.prompt.data(), r.prompt.size(), pr::kMinInflightShareTokens, r.cache_ns_id, r.cache_salt_id);
    std::sort(parked.begin(), parked.end(), [](const auto& a, const auto& b) {
        return a.lru_tick != b.lru_tick ? a.lru_tick > b.lru_tick : a.slot_id < b.slot_id;
    });
    for (const auto& c : parked) {
        const auto* ps = engine->parked_mgr.parked(c.slot_id);
        if (!ps || c.slot_id < 0 || static_cast<size_t>(c.slot_id) >= engine->slot_resume_prov.size()) continue;
        pr::LiveDonor d{};
        d.slot_id = c.slot_id;
        d.namespace_id = r.cache_ns_id;
        d.salt_id = r.cache_salt_id;
        d.tokens = ps->tokens.data();
        d.prompt_len = d.prefill_done =
            std::min<int32_t>(c.kv_tokens, static_cast<int32_t>(std::min<size_t>(ps->tokens.size(), INT32_MAX)));
        d.seq_len = engine->tp4_runtime.kv_pool().slot_seq_len(c.slot_id);
        d.redirect_armed = engine->tp4_runtime.kv_pool().resume_redirect_armed(c.slot_id);
        d.prov = engine->slot_resume_prov[static_cast<size_t>(c.slot_id)];
        donors.push_back(d);
    }
    pr::InflightRequest rq{};
    rq.prompt = r.prompt.data();
    rq.prompt_len = static_cast<int32_t>(r.prompt.size());
    rq.namespace_id = r.cache_ns_id;
    rq.salt_id = r.cache_salt_id;
    rq.level = engine->prefix_resume_level;
    rq.chunk = engine->max_prefill_chunk;
    rq.disp = prefix_dispatch_thresholds(engine, r.glp_active);
    const bool vis_class_matters = engine->vision_enabled && engine->tp4_runtime.vision_chunk_changes_dispatch_for_glp(r.glp_active);
    pr::InflightChoice c = pr::choose_live_donor(rq, donors, [&](const pr::LiveDonor& d, int32_t common) {
        static const ds41::prefix_image::Marks kNoImages;
        const auto& marks = static_cast<size_t>(d.slot_id) < engine->slot_images.size()
            ? engine->slot_images[static_cast<size_t>(d.slot_id)] : kNoImages;
        return ds41::prefix_image::reuse_cap(marks, r.images, common, pr::long_lane_chunk(engine->max_prefill_chunk),
                                             vis_class_matters).cap;
    });
    if (c.action == pr::InflightAction::kAttach &&
        !donor_history_matches_locked(engine, c.slot_id, r.prompt.data(), c.plan.keep_len)) {
        c = pr::InflightChoice{};
    }
    // The leader may have left without the prefix that made the wait worth it.
    if (c.action != pr::InflightAction::kNone && !r.has_vision && r.images.empty() &&
        !reuse_pays(r.params.request_id, rq.prompt_len, "held prefix", c.plan.replay_start, c.plan.first_chunk,
                    expert_passes_locked(engine, 0u))) {
        c = pr::InflightChoice{};
    }
    if (engine->prefix_split_enabled && c.action == pr::InflightAction::kHold &&
        ds41::prefix_split::closes_circle(r.params.request_id, c.request_id, [&](uint64_t& x) { return next_leader_locked(engine, x); })) {
        c = pr::InflightChoice{};
    }
    return c;
}

inline void hold_for_leader_locked(ActiveReq& r, uint64_t id, const ds41::prefix_resume::InflightChoice& c) {
    if (!r.inflight_hold.active()) r.inflight_hold_t0 = std::chrono::steady_clock::now();
    const bool new_leader = r.inflight_hold.leader_serial != c.serial;
    r.inflight_hold = {c.request_id, c.serial, c.donor_done, c.plan.keep_len, c.split};
    if (new_leader) {
        std::fprintf(stderr,
            "[ds41_engine] prefix_inflight hold req=%llu slot=%d leader=%llu donor=%d P=%zu lcp=%d keep=%d "
            "replay_from=%d leader_done=%d\n",
            static_cast<unsigned long long>(id), r.slot_id, static_cast<unsigned long long>(c.request_id), c.slot_id,
            r.prompt.size(), c.plan.lcp, c.plan.keep_len, c.plan.replay_start, c.donor_done);
    }
}

// ============================================================================
// DS41_PREFIX_SPLIT (rank 0, include/ds41_prefix_split.hpp)
// ============================================================================
// Internal requests as leaders for a request of this namespace and salt.
inline std::vector<ds41::prefix_split::Leader> split_leaders_locked(const ds41_engine_t* engine, uint64_t ns_id, uint64_t salt_id) {
    std::vector<ds41::prefix_split::Leader> out;
    for (const auto& [id, q] : engine->reqs) {
        if (q.split_key == 0ULL) continue;
        const int32_t len = static_cast<int32_t>(q.prompt.size());
        // Cancelled behind its prompt end: it parks in the next step.
        const bool usable = q.cache_ns_id == ns_id && q.cache_salt_id == salt_id && !q.faulted() &&
                            (!q.cancelled || (q.prefill_done >= len && !q.exact_prefix_hit_pending_sample));
        out.push_back({id, q.admit_serial, q.prompt.data(), len, q.prefill_done, q.slot_id, usable});
    }
    return out;
}

inline ds41::prefix_split::Party split_party(const ds41_engine_t* engine, uint64_t id, const ActiveReq& q) noexcept {
    return {q.admit_serial, q.inflight_hold.active() && q.inflight_hold.split ? q.inflight_hold.leader_serial : 0u,
            q.split_key != 0ULL, q.cancelled, q.faulted(), engine->slice.suspended_part(id) != nullptr};
}

inline ds41::prefix_resume::InflightChoice split_hold_choice(const ds41::prefix_split::Leader& l) noexcept {
    ds41::prefix_resume::InflightChoice c{ds41::prefix_resume::InflightAction::kHold, {}, l.slot_id, l.request_id, l.serial, l.prefill_done, true};
    c.plan.keep_len = c.plan.replay_start = c.plan.lcp = l.len;
    return c;
}

// Is only a short chunk behind a shared beginning sure to be faster than a cold prompt (ds41::prefix_split::max_rest)?
inline bool split_short_only_locked(const ds41_engine_t* engine) {
    return prefill_passes_locked(engine).shared();
}

// Can this queued prompt wait for the prefill of its first `cut` tokens?
inline bool may_wait_for_beginning_locked(const ds41_engine_t* engine, uint64_t id, const ActiveReq& q, int32_t cut) {
    namespace ps = ds41::prefix_split;
    const int32_t P = static_cast<int32_t>(q.prompt.size());
    return waits_for_prefill(q) && !q.has_vision && q.images.empty() &&
           ps::may_start_waiting(split_party(engine, id, q), q.prefill_done) &&
           ps::worth(cut, P, 0, ps::kCheckpointMinTokens, split_short_only_locked(engine)) &&
           ps::continuation_allowed(cut, P, engine->max_prefill_chunk, prefix_dispatch_thresholds(engine, q.glp_active));
}

// Prompts that were queued before anybody shared their beginning wait for the new internal request too, if they have not
// computed a row yet. Several conversations often start at once, and the first one would compute the beginning a second time.
inline void hold_queued_prompts_locked(ds41_engine_t* engine, uint64_t leader_id) {
    namespace ps = ds41::prefix_split;
    for (auto& [id, q] : engine->reqs) {
        const auto leaders = split_leaders_locked(engine, q.cache_ns_id, q.cache_salt_id);
        const int best = ps::pick_leader(leaders, q.prompt.data(), static_cast<int32_t>(q.prompt.size()), 0, ps::kCheckpointMinTokens,
                                         split_short_only_locked(engine));
        if (best < 0 || leaders[static_cast<size_t>(best)].request_id != leader_id) continue;
        const auto& l = leaders[static_cast<size_t>(best)];
        if (!may_wait_for_beginning_locked(engine, id, q, l.len)) continue;
        if (ps::closes_circle(id, leader_id, [&](uint64_t& x) { return next_leader_locked(engine, x); })) continue;
        hold_for_leader_locked(q, id, split_hold_choice(l));
    }
}

// The prefill queue as ds41::prefix_split::forecast() sees it. `not_begun`: the ids of its internal requests, oldest first.
inline ds41::prefix_split::Line split_line_locked(const ds41_engine_t* engine, std::vector<uint64_t>& not_begun) {
    ds41::prefix_split::Line line;
    std::vector<uint64_t> serials;
    for (const auto& [id, q] : engine->reqs) { // these ids grow
        if (q.split_key == 0ULL || q.cancelled || q.faulted() || q.prefill_done > 0 || engine->slice.suspended_part(id) != nullptr) continue;
        not_begun.push_back(id);
        serials.push_back(q.admit_serial);
        line.beginnings.push_back({static_cast<int32_t>(q.prompt.size()), 0});
    }
    for (const auto& [id, q] : engine->reqs) {
        line.others_share |= q.inflight_hold.active() && !q.inflight_hold.split && !q.cancelled && !q.faulted();
        const uint64_t leader = split_party(engine, id, q).leader;
        const bool holds = leader != 0u && !q.cancelled && !q.faulted();
        if (q.split_key != 0ULL || (!holds && (!waits_for_prefill(q) || engine->slice.suspended_part(id) != nullptr))) continue;
        const int32_t P = static_cast<int32_t>(q.prompt.size());
        ds41::prefix_split::Line::Prompt p;
        p.cold.item = {id, P - q.prefill_done, P, q.prefill_wait_turns, 0, q.admit_serial, q.has_vision ? ds41::ChunkRule{} : text_chunks(engine, 1u)};
        p.cold.alone = !holds && !can_share_pass(engine, q, 1u);
        if (holds) {
            const auto at = std::find(serials.begin(), serials.end(), leader);
            if (at != serials.end()) {
                p.beginning = static_cast<int>(at - serials.begin());
            } else if (uint64_t x = id; next_leader_locked(engine, x)) { // the beginning is on the way: the chunk behind it is left
                p.cold.item.remaining_tokens = P - q.inflight_hold.keep_len;
                p.cold.alone = true;
            } else {
                line.others_share = true;
            }
        }
        line.prompts.push_back(p);
    }
    return line;
}

inline bool split_pays_locked(const ds41_engine_t* engine, const ds41::prefix_split::Line& line) {
    const auto passes = prefill_passes_locked(engine);
    ds41::prefill_forecast::Shape shape;
    shape.chunk = engine->max_prefill_chunk;
    shape.prompts = passes.prompts;
    shape.own = passes.own;
    shape.own_tail = passes.own_tail;
    shape.short_rows = short_prompt_rows(engine);
    shape.batch_rows = engine->batch_prefill_enabled ? short_batch_rows(engine) : 1;
    shape.max_short = max_short_prompts(engine);
    shape.order = prefill_order_of(engine);
    shape.fairness = engine->prefill_fairness;
    const int32_t level = prefix_inflight_active(engine) ? engine->prefix_resume_level : 0;
    return ds41::prefix_split::waiting_pays(shape, line, level, prefix_dispatch_thresholds(engine));
}

// Does a live request still wait for the internal request with this serial?
inline bool split_awaited_locked(const ds41_engine_t* engine, uint64_t serial) noexcept {
    return std::any_of(engine->reqs.begin(), engine->reqs.end(), [&](const auto& kv) {
        return ds41::prefix_split::waits_for(split_party(engine, kv.first, kv.second), serial);
    });
}

// What a request that starts from the parked checkpoint `donor` records about it. A shared beginning is no part of the
// conversation: without tokens the link joins no lineage (DS41_PREFIX_CHAIN_MAX) and gives no discount. Who holds its
// pages is a question for the page tables (Ds41KvPool::slots_share_pages), as after a numerical fault.
inline ds41::ParkedSlotPrefixManager::ShareLink share_link_of_locked(ds41_engine_t* engine, int32_t donor, int32_t hit_len) {
    const uint64_t key = engine->parked_mgr.split_key(donor);
    if (key != 0ULL) engine->split_ledger.used(key);
    return {donor, engine->parked_mgr.parked_serial(donor), key != 0ULL ? 0 : ds41::prefix_resume::shared_prefix_tokens(hit_len)};
}

inline bool share_child_from_parked_lockstep_locked(ds41_engine_t* engine, int32_t child_slot, int32_t donor_slot,
                                                    int32_t ckpt_id, int32_t hit_len, bool* committed);

// The leader of a split hold has left. If its checkpoint is there, `r` continues from it exactly as a request does that
// finds it at admission. Otherwise it is as without the switch: it prefills cold, or the caller plans it again, as an ordinary
// hold whose leader has left (DS41_PREFIX_INFLIGHT_SHARE). Returns false only on a fatal error.
inline bool finish_split_hold_locked(ds41_engine_t* engine, uint64_t id, ActiveReq& r) {
    namespace pr = ds41::prefix_resume;
    const double held_ms = StepProfileStats::ms_since(r.inflight_hold_t0);
    const int32_t P = static_cast<int32_t>(r.prompt.size());
    pr::InflightHold ordinary = r.inflight_hold;
    ordinary.split = false;
    r.inflight_hold = pr::InflightHold{};
    pr::CkptGateResult gate{};
    const auto m = engine->parked_mgr.find_longest_match_if_in_namespace(
        r.prompt.data(), r.prompt.size(), r.cache_ns_id, r.cache_salt_id,
        [&](const ds41::ParkedSlotPrefixManager::MatchResult& c) {
            const size_t s = static_cast<size_t>(c.slot_id);
            if (engine->parked_mgr.split_key(c.slot_id) == 0ULL || c.ckpt_id != 0 || c.exact_full_prompt) return false;
            const auto& snap = engine->slot_checkpoints[s][0];
            if (!pr::share_snapshot_eligible(snap.valid(), snap.resident_in_place, snap.seq_len, c.hit_len)) return false;
            gate = pr::checkpoint_gate(0, c.hit_len, P, engine->max_prefill_chunk, engine->slot_resume_prov[s],
                                       prefix_dispatch_thresholds(engine, r.glp_active), engine->prefix_micro_cont_enabled);
            return gate.allowed();
        });
    bool committed = false;
    if (m.found) {
        if (!flush_pending_async_checkpoint_locked(engine)) return false;
        engine->step_committed_mutation = true; // as in resolve_inflight_holds_locked
        if (!share_child_from_parked_lockstep_locked(engine, r.slot_id, m.slot_id, 0, m.hit_len, &committed)) {
            if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "prefix_split attach fatal");
            return false;
        }
        if (!committed) engine->slot_in_use[static_cast<size_t>(r.slot_id)] = 1u; // every rank reset it, `r` still owns it
    }
    if (committed) {
        r.prefill_done = r.next_pos = m.hit_len;
        r.resume_first_chunk = gate.first_chunk;
        r.resume_force_class = gate.force_prefill_class;
        r.micro_cont = gate.micro;
        r.prompt_ckpt_len = 0;
        r.prefix_kind = DS41_PREFIX_KIND_CKPT;
        r.prefix_reused = m.hit_len;
        r.share_link = share_link_of_locked(engine, m.slot_id, m.hit_len);
        engine->metrics.prefix_cache_hits++;
        engine->prefix_stats.shared_adoptions++;
    }
    // It keeps the hold until it is planned: a waiting request is no donor, so it does not find itself.
    if (!committed && prefix_inflight_active(engine)) r.inflight_hold = ordinary;
    else note_prefix_outcome_locked(engine, r);
    std::fprintf(stderr, "[ds41_engine] prefix_split %s req=%llu slot=%d hit=%d P=%d donor=%d held_ms=%.1f\n",
                 committed ? "attach" : "release", static_cast<unsigned long long>(id), r.slot_id,
                 committed ? m.hit_len : 0, P, committed ? m.slot_id : -1, held_ms);
    return true;
}

// The internal request with this serial has been withdrawn. Those that waited for it are what they would have been without it, before
// the next prompt is planned: in the queue, or behind a running prompt. If one can use cached rows at once, the next step does that.
inline void release_split_holds_locked(ds41_engine_t* engine, uint64_t serial) {
    namespace pr = ds41::prefix_resume;
    std::vector<std::pair<uint64_t, uint64_t>> held; // (admission, request id)
    for (const auto& [id, q] : engine->reqs) {
        if (ds41::prefix_split::waits_for(split_party(engine, id, q), serial)) held.emplace_back(q.admit_serial, id);
    }
    std::sort(held.begin(), held.end());
    for (const auto& [_, id] : held) {
        ActiveReq& r = engine->reqs.at(id);
        r.inflight_hold.split = false;
        const auto c = prefix_inflight_active(engine) ? plan_held_request_locked(engine, r) : pr::InflightChoice{};
        if (c.action == pr::InflightAction::kHold) hold_for_leader_locked(r, id, c);
        else if (c.action == pr::InflightAction::kNone) r.inflight_hold = pr::InflightHold{};
    }
}

// DS41_PREFIX_SPLIT: a request that waits in a circle, or for something that does not move, prefills cold (HoldWatch).
inline void drop_stuck_holds_locked(ds41_engine_t* engine, const std::vector<std::pair<uint64_t, uint64_t>>& held) {
    uint64_t state = (static_cast<uint64_t>(engine->slice.generation) << 32) + static_cast<uint64_t>(engine->slice.layer);
    for (const auto& [_, q] : engine->reqs) state += static_cast<uint64_t>(q.prefill_done) + static_cast<uint64_t>(q.next_pos) + 1u;
    const bool waiting = !engine->vision_jobs.waits() && std::any_of(held.begin(), held.end(), [&](const auto& h) {
        return engine->reqs.at(h.second).inflight_hold.active();
    });
    const double now_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    const bool stuck = engine->split_hold_watch.stuck(waiting, state, now_ms);
    for (const auto& serial_id : held) {
        const uint64_t id = serial_id.second;
        ActiveReq& r = engine->reqs.at(id);
        if (!r.inflight_hold.active()) continue;
        const bool circle = ds41::prefix_split::closes_circle(id, r.inflight_hold.leader_id,
                                                              [&](uint64_t& x) { return next_leader_locked(engine, x); });
        if (!circle && !stuck) continue;
        std::fprintf(stderr, "[ds41_engine] prefix_split req=%llu gives up waiting for req=%llu (%s): cold prefill\n",
                     static_cast<unsigned long long>(id), static_cast<unsigned long long>(r.inflight_hold.leader_id),
                     circle ? "a circle" : "no progress");
        r.inflight_hold = ds41::prefix_resume::InflightHold{};
    }
}

// Did this request see a value that may come from cached KV state? A callback error or dead end of a grammar does not.
inline bool has_numerical_fault(const ActiveReq& r) noexcept {
    return r.faulted() && r.fault != ds41::numeric_guard::Fault::kGrammar;
}
// The step after a fault takes the suspect state out of the cache (finish_request_tp4_locked). Before that no
// request may start from the cache or from a running one: a new one starts cold, a held one waits.
inline bool fault_cleanup_pending_locked(const ds41_engine_t* engine) noexcept {
    return std::any_of(engine->reqs.begin(), engine->reqs.end(), [](const auto& r) { return has_numerical_fault(r.second); });
}

// Rank 0, at the end of a step that began with a suspended pass: which of its owners were cancelled and can end now? None if the
// pass goes on or somebody has a fault, and nobody whom another request waits for: the next step looks after these. Three nodes
// leave all of them to the next step: this has not run there.
inline std::vector<uint64_t> cancelled_owners_to_end_locked(const ds41_engine_t* engine) {
    std::vector<uint64_t> ids;
    if (!ds41::tp::tp_feature_policy(static_cast<int>(engine->cfg.world_size)).cancel_ends_now || engine->slice.active() || fault_cleanup_pending_locked(engine)) return ids;
    for (const auto& p : engine->slice.parts) { // several parts may be of one prompt
        const uint64_t id = p.request_id;
        const auto owner = engine->reqs.find(id);
        if (owner == engine->reqs.end() || !owner->second.cancelled || owner->second.split_key != 0ULL) continue;
        const bool awaited = std::any_of(engine->reqs.begin(), engine->reqs.end(), [&](const auto& r) {
            return r.second.inflight_hold.active() && r.second.inflight_hold.leader_id == id;
        });
        if (!awaited && std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
    }
    return ids;
}

// Rank 0, between two commands of a step: every held request whose leader completed a chunk or left
// either attaches, waits on, or joins the prefill queue. Returns false only on a fatal error.
inline bool resolve_inflight_holds_locked(ds41_engine_t* engine, const std::vector<uint64_t>& req_ids) {
    namespace pr = ds41::prefix_resume;
    if (!engine->prefix_inflight_share_enabled && !engine->prefix_split_enabled) return true; // nothing is ever held
    if (fault_cleanup_pending_locked(engine)) return true; // an exact cache hit can fault right before this
    std::vector<std::pair<uint64_t, uint64_t>> held;         // admission order: (serial, request id)
    for (uint64_t id : req_ids) {
        const auto it = engine->reqs.find(id);
        if (it != engine->reqs.end() && it->second.inflight_hold.active() && !it->second.cancelled &&
            !it->second.faulted()) {
            held.emplace_back(it->second.admit_serial, id);
        }
    }
    std::sort(held.begin(), held.end());
    for (const auto& serial_id : held) {
        const uint64_t id = serial_id.second;
        ActiveReq& r = engine->reqs.at(id);
        const auto lead = engine->reqs.find(r.inflight_hold.leader_id);
        const bool found = lead != engine->reqs.end();
        if (r.inflight_hold.split) {
            // Until the leader has left. It leaves in step 1, also after a fault or a cancel.
            if (found && lead->second.admit_serial == r.inflight_hold.leader_serial) continue;
            if (!finish_split_hold_locked(engine, id, r)) return false;
            if (!r.inflight_hold.active()) continue;
        }
        const bool needs_plan = pr::hold_needs_plan(
            r.inflight_hold, found, found ? lead->second.admit_serial : 0ULL,
            found && (lead->second.cancelled || lead->second.faulted()),
            found && engine->slice.suspended_part(r.inflight_hold.leader_id) != nullptr,
            found ? lead->second.prefill_done : 0);
        auto held_ms = [&]() { return StepProfileStats::ms_since(r.inflight_hold_t0); };
        const pr::HoldOutcome out = pr::resolve_hold(
            needs_plan,
            [&]() { return plan_held_request_locked(engine, r); },
            [&](const pr::InflightChoice& c) { hold_for_leader_locked(r, id, c); },
            [&](const pr::InflightChoice& c, bool* committed) {
                if (!flush_pending_async_checkpoint_locked(engine)) return false;
                // From the broadcast on, an exception must end in the terminal path: the ranks agree
                // on the child's state and this request does not record it yet.
                engine->step_committed_mutation = true;
                if (!resume_child_from_parked_lockstep_locked(engine, r.slot_id, c.slot_id, c.plan, committed)) {
                    if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "prefix_inflight attach fatal");
                    return false;
                }
                if (!*committed) {
                    // Every rank reset the child and released the slot. This request still owns it.
                    engine->slot_in_use[static_cast<size_t>(r.slot_id)] = 1u;
                    if (static_cast<size_t>(r.slot_id) < engine->slot_images.size()) {
                        engine->slot_images[static_cast<size_t>(r.slot_id)] = r.images;
                    }
                    const auto donor = engine->reqs.find(c.request_id);
                    if (c.serial != 0u && donor != engine->reqs.end() && donor->second.admit_serial == c.serial) {
                        donor->second.live_donor_refused = true;
                    }
                    return true;
                }
                r.inflight_hold = pr::InflightHold{};
                r.prefill_done = c.plan.replay_start;
                r.next_pos = c.plan.replay_start;
                r.resume_first_chunk = c.plan.first_chunk;
                r.prompt_ckpt_len = 0;
                r.prefix_kind = DS41_PREFIX_KIND_RESUME;
                r.prefix_reused = c.plan.replay_start;
                r.live_donor_serial = c.serial;
                if (c.serial == 0u) { // a parked donor
                    r.share_link = {c.slot_id, engine->parked_mgr.parked_serial(c.slot_id),
                                    pr::shared_prefix_tokens(c.plan.keep_len)};
                }
                if (r.has_vision && !r.vis_positions.empty() &&
                    static_cast<uint32_t>(r.prefill_done) > r.vis_positions.back()) {
                    r.vis_embeds.reset();
                    r.vis_positions.clear();
                }
                engine->metrics.prefix_cache_hits++;
                engine->prefix_resume_hits++;
                engine->prefix_resume_saved_tokens += static_cast<uint64_t>(c.plan.replay_start);
                note_prefix_outcome_locked(engine, r);
                std::fprintf(stderr,
                    "[ds41_engine] prefix_resume req=%llu slot=%d donor=%d level=%d P=%d lcp=%d keep=%d "
                    "replay_from=%d rows=%d first_chunk=%d live=%d held_ms=%.1f\n",
                    static_cast<unsigned long long>(id), r.slot_id, c.slot_id, c.plan.level, c.plan.prompt_len,
                    c.plan.lcp, c.plan.keep_len, c.plan.replay_start, c.plan.replay_rows(), c.plan.first_chunk,
                    c.serial != 0u ? 1 : 0, held_ms());
                return true;
            },
            [&]() {
                r.inflight_hold = pr::InflightHold{};
                note_prefix_outcome_locked(engine, r);
                std::fprintf(stderr, "[ds41_engine] prefix_inflight release req=%llu slot=%d held_ms=%.1f: cold prefill\n",
                             static_cast<unsigned long long>(id), r.slot_id, held_ms());
            });
        if (out == pr::HoldOutcome::kFatal) return false;
    }
    if (engine->prefix_split_enabled) drop_stuck_holds_locked(engine, held);
    return true;
}

// DS41_PREFIX_SHARE: rank-local part of a non-consuming checkpoint adoption, identical on every
// rank (rank 0 via share_child_from_parked_lockstep_locked, workers via CMD_ADOPT_PARKED with
// kAdoptFlagShare). The empty child gets the donor's whole pages below hit_len (shared,
// read-only), a private copy of the partially filled tail page, the donor's copied checkpoint
// snapshot (rings, carries, taps, last hidden, DSpark window) and the donor's token history
// [0, hit_len). This is byte for byte the state a consuming adoption leaves in the donor slot
// (restore_slot_state of the same snapshot over the same entries); the donor is not modified.
inline bool apply_prefix_share_locked(
    ds41_engine_t* engine,
    int32_t child_slot,
    int32_t donor_slot,
    int32_t ckpt_id,
    int32_t hit_len
) {
    if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) return false;
    if (!flush_pending_async_checkpoint_locked(engine)) return false;
    const size_t n_slots = engine->slot_checkpoints.size();
    if (child_slot < 0 || donor_slot < 0 || child_slot == donor_slot ||
        static_cast<size_t>(child_slot) >= n_slots || static_cast<size_t>(donor_slot) >= n_slots ||
        ckpt_id < 0 || ckpt_id >= ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot) {
        return false;
    }
    const bool is_pre_think = ds41::pre_think_ckpt::is_pre_think_ckpt(ckpt_id);
    const int32_t store_id = ds41::pre_think_ckpt::storage_ckpt_id(ckpt_id);
    if (store_id < 0 || store_id >= ds41::ParkedSlotPrefixManager::kMaxStoredCheckpoints) return false;
    if (engine->tp4_runtime.slot_state_faulted(donor_slot)) return false; // votes "no" (quarantine)
    const auto& snap = engine->slot_checkpoints[static_cast<size_t>(donor_slot)][static_cast<size_t>(store_id)];
    if (!ds41::pre_think_ckpt::share_snapshot_eligible(
            snap.valid(), snap.resident_in_place, snap.seq_len, ckpt_id, hit_len,
            engine->pre_think_ckpt_enabled, snap.pre_think_valid_for(hit_len))) {
        return false;
    }
    const auto& dhist = engine->slot_history[static_cast<size_t>(donor_slot)];
    if (dhist.size() < static_cast<size_t>(hit_len)) return false;
    const auto target_comp = is_pre_think
        ? ds41::pre_think_ckpt::comp_lens_for_seq_len(hit_len)
        : snap.comp_len;
    // Keep page-table H2D and tail-page D2D async on stream_; restore_slot_state
    // immediately follows on the same stream and performs the single final sync.
    // On any early failure before that sync, reset_slot drains slot_h2d_pending_.
    if (!engine->tp4_runtime.kv_pool().clone_prefix_pages(
            child_slot, donor_slot, hit_len, target_comp.data(), /*sync_stream=*/false)) {
        std::fprintf(stderr, "[ds41_engine] rank=%u clone_prefix_pages(child=%d, donor=%d, len=%d) failed\n",
                     engine->cfg.rank, child_slot, donor_slot, hit_len);
        return false;
    }
    std::string rerr;
    if (!engine->tp4_runtime.restore_slot_state(child_slot, snap, &rerr, is_pre_think ? hit_len : 0)) {
        std::fprintf(stderr, "[ds41_engine] rank=%u share restore_slot_state(child=%d, donor=%d, ckpt=%d) failed: %s\n",
                     engine->cfg.rank, child_slot, donor_slot, ckpt_id, rerr.c_str());
        return false;
    }
    auto& hist = engine->slot_history[static_cast<size_t>(child_slot)];
    hist.assign(dhist.begin(), dhist.begin() + hit_len);
    engine->tp4_runtime.follow_draft_vocab(child_slot, hist);
    if (engine->tp4_runtime.hfd_enabled()) {
        (void)engine->tp4_runtime.reset_hfd_slot(child_slot);
        if (hist.size() >= 2u) {
            (void)engine->tp4_runtime.prime_hfd_slot(child_slot, hist.data(), static_cast<int32_t>(hist.size()));
        }
    }
    clear_slot_checkpoints_locked(engine, child_slot);
    engine->tp4_runtime.l20_ckpt_inherit(child_slot, donor_slot, hit_len);
    return true;
}

// All-rank admission of a share (same two-vote protocol as a resume). Returns false only when
// fatal on every rank; *committed tells whether the child holds the shared state.
inline bool prefix_share_apply_and_vote_locked(
    ds41_engine_t* engine,
    int32_t child_slot,
    int32_t donor_slot,
    int32_t ckpt_id,
    int32_t hit_len,
    bool* committed
) {
    if (committed) *committed = false;
    if (!admission_preflush_all_ranks_locked(engine, "prefix_share")) return false;
    bool local_ok = false;
    const bool ok = ds41::kv_vmm::run_vmm_guarded_admission(
        engine->kv_vmm_enabled,
        [&]() noexcept { return kv_vmm_is_faulted(engine); },
        [&]() {
            local_ok = apply_prefix_share_locked(engine, child_slot, donor_slot, ckpt_id, hit_len);
            return local_ok;
        },
        [&](bool mine, bool* all_ok) {
            const bool t = engine->tp4_runtime.vote_all_ranks(mine, all_ok);
            if (t && engine->cluster.is_active() && engine->cfg.rank == 0) engine->cluster.note_collective_sync();
            return t;
        },
        [&]() {
            std::fprintf(stderr, "[ds41_engine] rank=%u prefix_share vote failed (local_ok=%d): rolling back child %d\n",
                         engine->cfg.rank, local_ok ? 1 : 0, child_slot);
            return reset_slot_local_fenced_locked(engine, child_slot);
        },
        [&]() noexcept {
            latch_kv_vmm_fatal_locked(engine, "prefix_share admission FATAL");
            abort_cluster_fatal_locked(engine);
        },
        committed);
    if (!ok) {
        std::fprintf(stderr, "[ds41_engine] rank=%u prefix_share admission FATAL (vote transport or rollback failed)\n",
                     engine->cfg.rank);
        abort_cluster_fatal_locked(engine);
    }
    return ok;
}

// Rank 0: broadcast + local share of parked `donor_slot`'s checkpoint into the fresh `child_slot`.
inline bool share_child_from_parked_lockstep_locked(
    ds41_engine_t* engine,
    int32_t child_slot,
    int32_t donor_slot,
    int32_t ckpt_id,
    int32_t hit_len,
    bool* committed
) {
    if (committed) *committed = false;
    if (engine->cluster.is_active() && engine->cfg.rank == 0) {
        if (!engine->cluster.broadcast_adopt_parked(
                child_slot, static_cast<int32_t>(ds41::prefix_resume::kAdoptFlagShare | static_cast<uint32_t>(ckpt_id)),
                hit_len, hit_len, donor_slot)) {
            abort_cluster_fatal_locked(engine);
            return false;
        }
    }
    bool ok = false;
    if (!prefix_share_apply_and_vote_locked(engine, child_slot, donor_slot, ckpt_id, hit_len, &ok)) return false;
    if (!ok) return true;
    if (engine->tage_ras) {
        auto& hist = engine->slot_history[static_cast<size_t>(child_slot)];
        engine->tage_ras->reset_slot(child_slot);
        if (!hist.empty()) engine->tage_ras->on_tokens_committed(child_slot, hist.data(), hist.size());
    }
    // Provenance: what the donor would have after a consuming adoption at hit_len.
    if (static_cast<size_t>(child_slot) < engine->slot_resume_prov.size() &&
        static_cast<size_t>(donor_slot) < engine->slot_resume_prov.size()) {
        auto pv = engine->slot_resume_prov[static_cast<size_t>(donor_slot)];
        pv.adopt_checkpoint(hit_len);
        engine->slot_resume_prov[static_cast<size_t>(child_slot)] = pv;
    }
    engine->parked_mgr.touch(donor_slot);
    if (committed) *committed = true;
    return true;
}

// The votes behind a pool command, for the transactions in ds41_kv_vmm.hpp. They do not wait for a draft that is already queued.
struct KvVmmRing {
    ds41_engine_t* engine;
    bool vote(bool yes, bool* all_yes) noexcept { return engine->tp4_runtime.vote_all_ranks(yes, all_yes, /*work_queued=*/true); }
    void set_wait_ms(int64_t ms) noexcept { engine->cluster.set_host_wait_ms(ms); }
};

// Every rank has a command that may go over TCP: a picture, the forward behind it, a shared encode or the log
// probabilities of a prompt. On a Wi-Fi network TCP can stop for seconds, while the ring gives up after 5 s. So all ranks
// meet here, over the cables, before anything waits on the ring. `tcp_picture`: rank 0
// sends the picture itself over TCP, to one worker after another, and the first one waits here for the others.
// A rank that comes after the limit still finds the votes of the others and goes on alone, one ring operation ahead.
inline bool late_command_vote_locked(ds41_engine_t* engine, bool tcp_picture = false) noexcept {
    if (!engine->cluster.is_active()) return true;
    bool all = false;
    const auto t0 = std::chrono::steady_clock::now();
    engine->cluster.set_host_wait_ms(tcp_picture ? ds41::vision_roce::kVisionLegacyStagedForwardDeadlineMs
                                                 : ds41::vision_roce::kVisionStagedForwardDeadlineMs);
    const bool ok = engine->tp4_runtime.vote_all_ranks(true, &all, /*work_queued=*/true) && all;
    engine->cluster.set_host_wait_ms(0);
    const auto waited = static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count());
    if (!ok) {
        std::fprintf(stderr, "[ds41_engine] rank=%u: not every rank has the command of rank 0 (waited %lld ms)\n", engine->cfg.rank, waited);
        return false;
    }
    if (waited >= 1000) { // the late rank is the one without this line
        std::fprintf(stderr, "[ds41_engine] rank=%u: waited %lld ms until every rank had the command of rank 0\n", engine->cfg.rank, waited);
    }
    if (engine->cfg.rank == 0) engine->cluster.note_commands_read(); // not a finished command: a shared encode still owes its replies
    return true;
}

// Every rank, behind its own part of an eviction with a tx_id: the GPU has finished the reset, then all ranks vote on the ring
// whether it worked and whether a worker is short of memory. DS41_PEERS may be a Wi-Fi network: with 64 slots in use each
// new prompt evicts a parked one, and waited there for a round trip, 0.05 to 0.4 s, or for a lost packet.
inline bool kv_vmm_evict_vote_locked(ds41_engine_t* engine, bool local_ok) noexcept {
    if (kv_vmm_is_faulted(engine)) local_ok = false;
    if (nvme_kv_gpu_sync_lost(engine->nvme_kv)) {
        if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) engine->tp4_runtime.mark_teardown_quarantined();
        local_ok = false;
    }
    if (local_ok && engine->use_tp4_runtime && engine->tp4_runtime.is_initialized() &&
        cudaStreamSynchronize(engine->tp4_runtime.stream()) != cudaSuccess) {
        engine->tp4_runtime.mark_teardown_quarantined();
        local_ok = false;
    }
    const bool is_coord = engine->cfg.rank == 0;
    const auto pressed = [&]() noexcept {
        return !is_coord &&
            kv_vmm_local_pressure_flag(engine, ds41::resolve_min_free_ram_mib(engine->cfg.min_free_ram_mib)) != 0u;
    };
    bool worker_press = false;
    if (!ds41::kv_vmm::run_ring_probe(local_ok, pressed, KvVmmRing{engine}, &worker_press)) {
        latch_kv_vmm_fatal_locked(engine, "evict vote or local reset failed");
        return false;
    }
    if (is_coord) {
        engine->cluster.note_collective_sync();
        if (worker_press) engine->kv_vmm_worker_pressure = true;
    }
    return true;
}

// `more_follow`: the caller evicts another slot right behind this one, and the ranks vote once, behind the last. For callers that
// know it beforehand (free slots for forks). An admission looks after each eviction whether the prompt fits now, and votes each time.
inline bool evict_parked_slot_lockstep_locked(ds41_engine_t* engine, int32_t slot_id, bool more_follow = false) {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= engine->slot_in_use.size()) return true;
    const bool vmm_ack = !more_follow && engine->kv_vmm_enabled && engine->cluster.is_active() && engine->cfg.rank == 0;
    uint32_t tx_id = 0u;
    std::chrono::steady_clock::time_point deadline{};
    if (vmm_ack) {
        if (kv_vmm_is_faulted(engine) || !engine->cluster.is_healthy()) {
            latch_kv_vmm_fatal_locked(engine, "evict called on faulted engine/mesh");
            abort_cluster_fatal_locked(engine);
            return false;
        }
        tx_id = engine->alloc_kv_vmm_tx_id();
        deadline = std::chrono::steady_clock::now() +
                   std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs);
        if (!engine->cluster.broadcast_evict_parked(slot_id, tx_id, &deadline)) {
            latch_kv_vmm_fatal_locked(engine, "evict broadcast failed");
            abort_cluster_fatal_locked(engine);
            return false;
        }
    } else if (engine->cluster.is_active() && engine->cfg.rank == 0) {
        if (!engine->cluster.broadcast_evict_parked(slot_id)) {
            abort_cluster_fatal_locked(engine);
            return false;
        }
    }
    auto run_local_evict = [&]() -> bool {
        if (!nvme_kv_cancel_and_check_fence_locked(engine, slot_id)) return false;
        if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
            if (!engine->tp4_runtime.cancel_pending_async_checkpoint(slot_id)) return false;
            if (!ds41::reset_runtime_slot(engine->tp4_runtime, slot_id)) return false;
        }
        if (engine->tage_ras) {
            engine->tage_ras->reset_slot(slot_id);
        }
        clear_slot_checkpoints_locked(engine, slot_id);
        (void)engine->parked_mgr.evict_slot(slot_id);
        engine->slot_history[static_cast<size_t>(slot_id)].clear();
        if (static_cast<size_t>(slot_id) < engine->slot_resume_prov.size()) {
            engine->slot_resume_prov[static_cast<size_t>(slot_id)].reset();
        }
        if (static_cast<size_t>(slot_id) < engine->slot_images.size()) {
            engine->slot_images[static_cast<size_t>(slot_id)].clear();
        }
        engine->slot_in_use[static_cast<size_t>(slot_id)] = 0u;
        return true;
    };

    if (!vmm_ack) {
        const bool ok = run_local_evict();
        if (!ok) {
            if (engine->kv_vmm_enabled) {
                latch_kv_vmm_fatal_locked(engine, "local eviction failed");
            }
            abort_cluster_fatal_locked(engine);
        }
        return ok;
    }

    bool local_ok = false;
    try {
        local_ok = run_local_evict();
    } catch (...) {
        local_ok = false;
    }
    return kv_vmm_evict_vote_locked(engine, local_ok);
}

// Reset `slot_id` in lockstep across all ranks, using the worker-acknowledged VMM eviction
// protocol on rank 0 when DS41_KV_VMM=1 so worker reset failures are observed AND collective
// sync epoch advances cleanly (allowing request-local OOM recovery without faulting the cluster!).
// DS41_KV_VMM=0: the reset with a vote, for the same reason.
inline bool reset_slot_vmm_ack_or_lockstep_locked(ds41_engine_t* engine, int32_t slot_id) {
    if (engine->cluster.is_active() && engine->cfg.rank == 0) {
        return engine->kv_vmm_enabled ? evict_parked_slot_lockstep_locked(engine, slot_id)
                                      : reset_slot_verified_lockstep_locked(engine, slot_id);
    }
    return reset_slot_lockstep_locked(engine, slot_id);
}

// Verified all-rank parked-slot eviction (broadcasts CMD_EVICT_PARKED with kEvictFlagVerifiedVote,
// resets locally, synchronizes the runtime stream, and votes via vote_all_ranks).
inline bool evict_parked_slot_verified_lockstep_locked(ds41_engine_t* engine, int32_t slot_id) {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= engine->slot_in_use.size()) return false;
    if (engine->cluster.is_active() && engine->cfg.rank == 0) {
        if (!engine->cluster.broadcast_evict_parked_verified(slot_id)) {
            engine->slot_in_use[static_cast<size_t>(slot_id)] = 1u;
            return false;
        }
    }
    bool local_ok = reset_slot_local_locked(engine, slot_id);
    if (local_ok && engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
        if (cudaStreamSynchronize(engine->tp4_runtime.stream()) != cudaSuccess) {
            engine->tp4_runtime.mark_teardown_quarantined();
            local_ok = false;
        }
    }
    bool all_ok = local_ok;
    if (engine->cluster.is_active() && engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
        if (!engine->tp4_runtime.vote_all_ranks(local_ok, &all_ok)) {
            engine->slot_in_use[static_cast<size_t>(slot_id)] = 1u;
            return false;
        }
        engine->cluster.note_collective_sync();
    }
    if (!all_ok) {
        engine->slot_in_use[static_cast<size_t>(slot_id)] = 1u;
    }
    return all_ok;
}

// Rank 0, after `keep_slot` parked: apply DS41_PREFIX_CHAIN_MAX to its lineage, then evict
// least recently used lineages while the checkpoint snapshots exceed DS41_PREFIX_CKPT_HOST_MIB.
// Returns false only if an eviction broadcast failed.
inline bool enforce_parked_limits_locked(ds41_engine_t* engine, int32_t keep_slot) {
    if (engine->parked_mgr.branches()) {
        engine->parked_mgr.set_tree_max(ds41::prefix_limits::tree_max(engine->cfg.max_slots, engine->prefix_ckpt_host_budget));
    }
    if (engine->prefix_chain_max > 0) {
        for (int32_t v : engine->parked_mgr.lineage_cap_victims(keep_slot, engine->prefix_chain_max)) {
            if (!evict_parked_slot_lockstep_locked(engine, v)) return false;
        }
    }
    trim_idle_ckpt_buffers_locked(engine);
    return ds41::prefix_limits::evict_while(
        [&]() { return ckpt_host_bytes_total(engine) > engine->prefix_ckpt_host_budget; },
        [&](int32_t keep) { return engine->parked_mgr.select_lru_evict_slot(keep); },
        [&](int32_t v) { return evict_parked_slot_lockstep_locked(engine, v); },
        keep_slot);
}

// ============================================================================
// DS41_KV_VMM: Fail-Stop Coordinated Grow / Shrink / Probe + Active Budget
// ============================================================================

// Reserve remaining declared lifetime for every active request, and for a cancelled one that owns a suspended prefill slice
// the rows up to its last chunk there: that chunk still writes its KV, and the slot may be parked afterwards. Three and four
// nodes count the cancelled one only with DS41_KV_VMM=1, as they always did.
inline void reserve_active_kv_budget_locked(
    const ds41_engine_t* engine,
    const ds41::runtime::Ds41KvPool* pool,
    ds41::KvAdmissionBudget& b
) noexcept {
    for (const auto& [_, q] : engine->reqs) {
        if (!q.cancelled) b.reserve(pool, q.slot_id, q.prompt.size(), q.params.max_tokens);
    }
    const auto& s = engine->slice;
    if (!s.active() || (!engine->kv_vmm_enabled && engine->cfg.world_size > 2u)) return;
    for (const auto& p : s.parts) {
        const size_t first = static_cast<size_t>(p.first), behind = first + static_cast<size_t>(p.rows);
        const int32_t slot = s.slot_ids[first];
        if (std::any_of(engine->reqs.begin(), engine->reqs.end(), // no list of slots: this function must not allocate
                        [slot](const auto& kv) { return !kv.second.cancelled && kv.second.slot_id == slot; })) continue;
        if (behind < s.slot_ids.size() && s.slot_ids[behind] == slot) continue; // the last chunk of a prompt counts for all
        b.reserve(pool, slot, static_cast<uint64_t>(s.positions[first] + p.rows), 0ULL);
    }
}

// Every rank, behind a CMD_KV_VMM_SYNC: its part of the growth, shrink or probe, and the votes about it on the ring.
// Returns false ONLY on a fatal error (which permanently latches engine, pool, and mesh).
inline bool kv_vmm_apply_sync_locked(
    ds41_engine_t* engine,
    const WireKvVmmCmd& cmd,
    const std::vector<int32_t>& slabs,
    bool* committed_out = nullptr
) {
    using ds41::kv_vmm::MapResult;
    using ds41::kv_vmm::ShrinkValResult;
    using ds41::kv_vmm::TxOutcome;
    if (committed_out) *committed_out = false;
    if (!engine) return false;

    const bool is_coord = (engine->cfg.rank == 0) || !engine->cluster.is_active();
    // A rank with a fault still votes, with a no, so that the others stop now and not after the longest wait.
    const bool already_faulted = kv_vmm_is_faulted(engine) ||
                                 !engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized() ||
                                 !engine->tp4_runtime.kv_pool().vmm_enabled() ||
                                 cmd.n_slabs != slabs.size();
    auto* pool = (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized())
        ? &engine->tp4_runtime.kv_pool() : nullptr;
    const cudaStream_t st = pool ? engine->tp4_runtime.stream() : nullptr;
    // Enforce the stricter of coordinator and rank-local MemAvailable floor so no worker can
    // approve growth or suppress pressure below its own configured RAM floor!
    const uint64_t local_floor_mib = ds41::resolve_min_free_ram_mib(engine->cfg.min_free_ram_mib);
    const uint64_t eff_floor_mib = std::max(cmd.floor_mib, local_floor_mib);
    // Rank 0 asks about the workers only.
    const auto pressed = [&]() noexcept { return !is_coord && kv_vmm_local_pressure_flag(engine, eff_floor_mib) != 0u; };
    bool worker_press = false;
    KvVmmRing ring{engine};
    const auto confirmed = [&] {
        if (!is_coord) return;
        engine->cluster.note_collective_sync();
        engine->kv_vmm_worker_pressure = worker_press;
    };
    const auto do_unmap = [&]() noexcept -> bool {
        if (!pool) return false;
        if (nvme_kv_gpu_sync_lost(engine->nvme_kv)) {
            engine->tp4_runtime.mark_teardown_quarantined();
            return false;
        }
        if (!engine->tp4_runtime.sync_all_streams_for_vmm_unmap()) return false;
        try {
            return pool->vmm_unmap_slabs(slabs, st);
        } catch (...) {
            return false;
        }
    };

    if (cmd.op == kKvVmmOpProbe) {
        // No growth is under way here, so pages that were kept for its next try are in the way.
        const size_t kept = already_faulted ? 0u : pool->vmm_held_pages();
        const bool ready = !already_faulted && (kept == 0u || pool->vmm_drop_held_pages());
        if (kept != 0u) {
            size_t avail_mib = 0u;
            (void)read_proc_memavailable_mib(avail_mib);
            std::fprintf(stderr, "[ds41_kv_vmm] rank=%u tx=%u gave back %zu pages kept for a growth that was given up (MemAvailable=%zu MiB)\n",
                         engine->cfg.rank, cmd.tx_id, kept, avail_mib);
        }
        if (!ds41::kv_vmm::run_ring_probe(ready, pressed, ring, &worker_press)) {
            latch_kv_vmm_fatal_locked(engine, "pressure probe failed");
            return false;
        }
        confirmed();
        if (committed_out) *committed_out = true;
        return true;
    }

    if (cmd.op == kKvVmmOpGrow) {
        const auto grow_t0 = std::chrono::steady_clock::now();
        auto do_map = [&]() noexcept -> MapResult {
            if (already_faulted) return MapResult::kFatal;
            try {
                return pool->vmm_map_slabs(slabs, eff_floor_mib, st,
                                           grow_t0 + std::chrono::milliseconds(ds41::kv_vmm::kGrowMapMs));
            } catch (...) {
                return MapResult::kFatal;
            }
        };
        const TxOutcome outcome = ds41::kv_vmm::run_ring_grow(pressed, do_map, do_unmap, ring, &worker_press);
        if (outcome == TxOutcome::kFatal) {
            latch_kv_vmm_fatal_locked(engine, "grow transaction failed");
            return false;
        }
        confirmed();
        const double grow_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - grow_t0).count();
        size_t post_avail = 0u;
        (void)read_proc_memavailable_mib(post_avail);
        if (outcome == TxOutcome::kCommitted) {
            if (committed_out) *committed_out = true;
            std::fprintf(stderr,
                "[ds41_kv_vmm] rank=%u tx=%u grow +%zu slabs -> mapped=%d/%d slabs (%.1f/%.1f MiB, MemAvailable=%zu MiB, %.0f ms)\n",
                engine->cfg.rank, cmd.tx_id, slabs.size(),
                pool->vmm_state().mapped_slabs(), pool->vmm_state().num_slabs(),
                static_cast<double>(pool->vmm_state().physical_mapped_bytes()) / 1048576.0,
                static_cast<double>(pool->vmm_state().reserved_va_bytes()) / 1048576.0,
                post_avail, grow_ms);
        } else {
            const ds41::kv_vmm::MapDiag diag = pool ? pool->vmm_last_map_diag() : ds41::kv_vmm::MapDiag{};
            char pre_buf[32];
            if (diag.has_before) {
                std::snprintf(pre_buf, sizeof(pre_buf), "%llu MiB", static_cast<unsigned long long>(diag.avail_before_mib));
            } else {
                std::snprintf(pre_buf, sizeof(pre_buf), "unknown");
            }
            char after_buf[48];
            if (diag.has_after) {
                std::snprintf(after_buf, sizeof(after_buf), ", mapped_avail=%llu MiB", static_cast<unsigned long long>(diag.avail_after_mib));
            } else {
                after_buf[0] = '\0';
            }
            std::fprintf(stderr,
                "[ds41_kv_vmm] rank=%u tx=%u grow +%zu slabs REJECTED (local=%s, pre_avail=%s, need=%llu MiB%s, post_rollback_avail=%zu MiB, floor=%llu MiB, %.0f ms; all ranks rolled back)\n",
                engine->cfg.rank, cmd.tx_id, slabs.size(),
                ds41::kv_vmm::map_reject_reason_str(diag.reason),
                pre_buf,
                static_cast<unsigned long long>(diag.need_mib),
                after_buf,
                post_avail,
                static_cast<unsigned long long>(eff_floor_mib), grow_ms);
        }
        return true;
    }

    if (cmd.op == kKvVmmOpShrink) {
        const size_t before_bytes = pool ? pool->vmm_state().physical_mapped_bytes() : 0u;
        auto do_val = [&]() noexcept -> ShrinkValResult {
            if (already_faulted || kv_vmm_is_faulted(engine)) {
                if (pool && nvme_kv_gpu_sync_lost(engine->nvme_kv)) pool->set_vmm_gpu_sync_lost();
                return ShrinkValResult::kFatal;
            }
            return pool->vmm_validate_shrink_slabs(slabs)
                ? ShrinkValResult::kValid
                : ShrinkValResult::kRejectClean;
        };
        const TxOutcome outcome = ds41::kv_vmm::run_ring_shrink(pressed, do_val, do_unmap, ring, &worker_press);
        if (outcome == TxOutcome::kFatal) {
            latch_kv_vmm_fatal_locked(engine, "shrink transaction failed");
            return false;
        }
        confirmed();
        if (outcome == TxOutcome::kCommitted) {
            const size_t after_bytes = pool->vmm_state().physical_mapped_bytes();
            const double freed_mib = static_cast<double>(before_bytes > after_bytes ? (before_bytes - after_bytes) : 0u) / 1048576.0;
            size_t post_avail = 0u;
            (void)read_proc_memavailable_mib(post_avail);
            std::fprintf(stderr,
                "[ds41_kv_vmm] rank=%u tx=%u shrink -%zu slabs (freed %.1f MiB -> mapped=%d/%d slabs = %.1f MiB, MemAvailable=%zu MiB)\n",
                engine->cfg.rank, cmd.tx_id, slabs.size(), freed_mib,
                pool->vmm_state().mapped_slabs(), pool->vmm_state().num_slabs(),
                static_cast<double>(after_bytes) / 1048576.0, post_avail);
            if (committed_out) *committed_out = true;
        } else {
            std::fprintf(stderr,
                "[ds41_kv_vmm] rank=%u tx=%u shrink -%zu slabs REJECTED pre-mutation (no rank unmapped)\n",
                engine->cfg.rank, cmd.tx_id, slabs.size());
        }
        return true;
    }

    latch_kv_vmm_fatal_locked(engine, "unknown CMD_KV_VMM_SYNC op");
    return false;
}

// Rank 0: guarantee at least `hard_need_free` mapped free pages (plus opportunistic `extra_reserve`
// and warm headroom slabs) across all TP4 ranks before admitting a request or NVMe restore.
// Returns true if `hard_need_free` is satisfied; returns false on capacity/floor rejection
// (`*fatal_out == false`) or transport/rollback failure (`*fatal_out == true`).
inline bool ensure_kv_vmm_pages_lockstep_locked(
    ds41_engine_t* engine,
    int hard_need_free,
    int extra_reserve,
    int32_t keep_slot,
    bool allow_evict,
    bool* fatal_out = nullptr
) {
    if (fatal_out) *fatal_out = false;
    if (kv_vmm_is_faulted(engine) || (engine->cluster.is_active() && !engine->cluster.is_healthy())) {
        latch_kv_vmm_fatal_locked(engine, "ensure_kv_vmm_pages on faulted engine/mesh");
        if (fatal_out) *fatal_out = true;
        return false;
    }
    if (!engine->kv_vmm_enabled || !engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) {
        return true;
    }
    auto& pool = engine->tp4_runtime.kv_pool();
    if (!pool.vmm_enabled() || hard_need_free <= 0) return true;

    struct Ops {
        ds41_engine_t* engine;
        ds41::runtime::Ds41KvPool& pool;
        int32_t keep_slot;
        bool allow_evict;
        uint64_t floor_mib;
        uint32_t last_tx = 0u;

        int free_mapped() const { return pool.free_mapped_pages(); }
        int free_total() const { return pool.total_pages() - pool.used_pages(); }
        static ds41::kv_vmm::GrowPace::TimePoint now() { return std::chrono::steady_clock::now(); }

        bool transact(uint32_t op, const std::vector<int32_t>& slabs, bool* committed) {
            WireKvVmmCmd cmd{};
            cmd.op = op;
            cmd.n_slabs = static_cast<uint32_t>(slabs.size());
            cmd.tx_id = last_tx = engine->alloc_kv_vmm_tx_id();
            cmd.flags = 0u;
            cmd.floor_mib = floor_mib;
            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs);
            if (engine->cluster.is_active() && engine->cfg.rank == 0 &&
                !engine->cluster.broadcast_kv_vmm_sync(cmd, slabs, deadline)) {
                latch_kv_vmm_fatal_locked(engine, op == kKvVmmOpGrow ? "grow broadcast failed" : "release broadcast failed");
                return false;
            }
            return kv_vmm_apply_sync_locked(engine, cmd, slabs, committed);
        }
        ds41::kv_vmm::GrowTry grow(int pages, int headroom) {
            using ds41::kv_vmm::GrowTry;
            auto& slabs = engine->kv_vmm_scratch_slabs;
            pool.vmm_state().select_slabs_to_map(pages, headroom, slabs);
            if (slabs.empty()) return GrowTry::kNothing;
            bool committed = false;
            if (!transact(kKvVmmOpGrow, slabs, &committed)) return GrowTry::kFatal;
            if (!committed) return GrowTry::kRefused;
            engine->kv_vmm_last_grow = now();
            return GrowTry::kCommitted;
        }
        void slow_refusal(ds41::kv_vmm::GrowPace::TimePoint t0) const {
            std::fprintf(stderr, "[ds41_kv_vmm] tx=%u was refused after %lld ms, free memory may be in small pieces: no extra pages for %lld s\n",
                         last_tx, static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(now() - t0).count()),
                         static_cast<long long>(ds41::kv_vmm::kGrowPauseMs / 1000));
        }
        // Every rank drops its kept pages before it answers a probe.
        bool release() {
            engine->kv_vmm_scratch_slabs.clear();
            return transact(kKvVmmOpProbe, engine->kv_vmm_scratch_slabs, nullptr);
        }
        int evict() {
            const int32_t victim = allow_evict ? engine->parked_mgr.select_lru_evict_slot(keep_slot) : -1;
            if (victim < 0) return 0;
            return evict_parked_slot_lockstep_locked(engine, victim) ? 1 : -1;
        }
    } ops{engine, pool, keep_slot, allow_evict, ds41::resolve_min_free_ram_mib(engine->cfg.min_free_ram_mib)};

    const auto r = ds41::kv_vmm::ensure_free_pages(
        ops, engine->kv_vmm_grow_pace, hard_need_free, std::max(0, extra_reserve), pool.vmm_config().headroom_slabs);
    if (fatal_out) *fatal_out = r == ds41::kv_vmm::Ensure::kFatal;
    return r == ds41::kv_vmm::Ensure::kOk;
}

// False: the next kv_vmm_shrink_tick_locked would only read the clock.
inline bool kv_vmm_shrink_tick_due(const ds41_engine_t* engine, std::chrono::steady_clock::time_point now) noexcept {
    return engine->kv_vmm_enabled &&
        (engine->kv_vmm_last_shrink_tick.time_since_epoch().count() == 0 ||
         now - engine->kv_vmm_last_shrink_tick >= std::chrono::milliseconds(500));
}

// Rank 0: periodically (or immediately under local OR worker MemAvailable pressure) unmap cold
// empty slabs back to Linux across all TP4 ranks while preserving live, parked, and active pages.
// `want_avail_mib`: less free RAM than this also counts as pressure on rank 0.
inline bool kv_vmm_shrink_tick_locked(ds41_engine_t* engine, bool force_now = false, uint64_t want_avail_mib = 0u) {
    if (kv_vmm_is_faulted(engine)) {
        latch_kv_vmm_fatal_locked(engine, "shrink_tick on faulted engine");
        return false;
    }
    if (!engine->kv_vmm_enabled || engine->cfg.rank != 0 ||
        !engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) {
        return true;
    }
    if (engine->cluster.is_active() && !engine->cluster.is_healthy()) {
        latch_kv_vmm_fatal_locked(engine, "shrink_tick on unhealthy mesh");
        return false;
    }
    auto& pool = engine->tp4_runtime.kv_pool();
    if (!pool.vmm_enabled() || pool.has_active_fork() || engine->slice.active()) return true;

    const auto now = std::chrono::steady_clock::now();
    if (!force_now && !kv_vmm_shrink_tick_due(engine, now)) return true;
    engine->kv_vmm_last_shrink_tick = now;

    const auto& vcfg = pool.vmm_config();
    const uint64_t floor_mib = ds41::resolve_min_free_ram_mib(engine->cfg.min_free_ram_mib);
    size_t avail_mib = 0u;
    const bool has_avail = read_proc_memavailable_mib(avail_mib);
    const bool local_pressure = !has_avail ||
        static_cast<uint64_t>(avail_mib) < std::max<uint64_t>(floor_mib + vcfg.pressure_margin_mib, want_avail_mib);

    const bool idle = engine->reqs.empty();
    int reserved_free_pages = 0;
    if (!idle) {
        ds41::KvAdmissionBudget active_b;
        reserve_active_kv_budget_locked(engine, &pool, active_b);
        reserved_free_pages = active_b.pages + ds41::kv_vmm::kForkReservePages;
    }

    const uint64_t elapsed_ms = (engine->kv_vmm_last_grow.time_since_epoch().count() == 0)
        ? static_cast<uint64_t>(vcfg.shrink_cooldown_ms)
        : static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
              now - engine->kv_vmm_last_grow).count());

    auto& slabs = engine->kv_vmm_scratch_slabs;
    bool probe_has_reclaimable = idle;
    if (!probe_has_reclaimable && engine->cluster.is_active() && !local_pressure &&
        pool.vmm_state().mapped_slabs() > 1) {
        pool.vmm_state().plan_shrink_slabs(
            vcfg, /*under_pressure=*/true, /*idle=*/false,
            force_now ? static_cast<uint64_t>(vcfg.shrink_cooldown_ms) : elapsed_ms,
            slabs, reserved_free_pages);
        probe_has_reclaimable = !slabs.empty();
        slabs.clear();
    }

    // Periodically poll workers' MemAvailable pressure (every 2s when idle, 10s when active)
    // so a worker experiencing memory pressure triggers emergency shrink.
    const int64_t probe_interval_ms = idle ? 2000 : 10000;
    if (engine->cluster.is_active() && !local_pressure &&
        pool.vmm_state().mapped_slabs() > 1 && probe_has_reclaimable &&
        (force_now || engine->kv_vmm_last_probe.time_since_epoch().count() == 0 ||
         now - engine->kv_vmm_last_probe >= std::chrono::milliseconds(probe_interval_ms))) {
        engine->kv_vmm_last_probe = now;
        auto& empty_slabs = engine->kv_vmm_scratch_slabs;
        empty_slabs.clear();
        WireKvVmmCmd pcmd{};
        pcmd.op = kKvVmmOpProbe;
        pcmd.n_slabs = 0u;
        pcmd.tx_id = engine->alloc_kv_vmm_tx_id();
        pcmd.flags = 0u;
        pcmd.floor_mib = floor_mib;
        const auto p_deadline = std::chrono::steady_clock::now() +
                                std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs);
        if (!engine->cluster.broadcast_kv_vmm_sync(pcmd, empty_slabs, p_deadline)) {
            latch_kv_vmm_fatal_locked(engine, "pressure probe broadcast failed");
            return false;
        }
        if (!kv_vmm_apply_sync_locked(engine, pcmd, empty_slabs)) {
            return false;
        }
    }

    const bool under_pressure = local_pressure || engine->kv_vmm_worker_pressure;
    // Never run non-pressure cuMemUnmap/cuMemRelease synchronously during active decode/prefill;
    // idle_tick reclaims non-pressure empty slabs cleanly between bursts, while under_pressure
    // always shrinks immediately.
    if (!under_pressure && !idle && !force_now) return true;
    pool.vmm_state().plan_shrink_slabs(
        vcfg, under_pressure, idle, force_now ? static_cast<uint64_t>(vcfg.shrink_cooldown_ms) : elapsed_ms,
        slabs, reserved_free_pages);
    if (slabs.empty()) return true;

    WireKvVmmCmd cmd{};
    cmd.op = kKvVmmOpShrink;
    cmd.n_slabs = static_cast<uint32_t>(slabs.size());
    cmd.tx_id = engine->alloc_kv_vmm_tx_id();
    cmd.flags = 0u;
    cmd.floor_mib = floor_mib;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs);
    if (engine->cluster.is_active()) {
        if (!engine->cluster.broadcast_kv_vmm_sync(cmd, slabs, deadline)) {
            latch_kv_vmm_fatal_locked(engine, "shrink broadcast failed");
            return false;
        }
    }
    return kv_vmm_apply_sync_locked(engine, cmd, slabs);
}

// Rank 0, after an image was refused for lack of RAM: on an idle server parked prompts must not keep out images, nor on
// one and two ranks the vision weights. Every rank drops the same prompts and unmaps the same slabs, and confirms it.
// kEnough: the same request can be tried again. The prefixes of waiting requests go last, and those they need never.
// `own_tokens`: context that the request maps itself.
inline ds41::kv_vmm::MakeRoom make_room_for_vision_locked(ds41_engine_t* engine, uint64_t need_avail_mib, uint64_t own_tokens) {
    using ds41::kv_vmm::MakeRoom;
    if (!engine->kv_vmm_enabled || engine->cfg.rank != 0 || !engine->use_tp4_runtime ||
        !engine->tp4_runtime.is_initialized() || !engine->reqs.empty() || engine->slice.active()) {
        return MakeRoom::kShort;
    }
    auto& pool = engine->tp4_runtime.kv_pool();
    const auto& vmm = pool.vmm_state();
    if (!pool.vmm_enabled() || pool.has_active_fork() || vmm.mapped_slabs() <= 1) return MakeRoom::kShort;
    // One slab always stays mapped. The request itself may map one more and the headroom.
    const uint64_t slab_mib = (vmm.physical_mapped_bytes() / static_cast<size_t>(vmm.mapped_slabs())) >> 20;
    const int own_pages = ds41::kv_growth_pages(pool, -1, static_cast<int>(std::min<uint64_t>(own_tokens, ds41::kMaxCtx)));
    const uint64_t spare_mib = slab_mib * ds41::kv_vmm::spare_slabs(pool.vmm_config().headroom_slabs, own_pages, vmm.slab_pages()) + 32u;
    int dropped = 0;
    const MakeRoom r = ds41::vision_job::make_room_beside(
        engine->vision_waiting_prefixes, std::chrono::steady_clock::now(), need_avail_mib, spare_mib,
        [&](const std::vector<int32_t>& keep) -> uint64_t {
            // Of the prefixes to keep, the largest one stays mapped for sure. The others may share its pages.
            int pages = 1;
            for (const int32_t slot : keep) pages = std::max(pages, ds41::kv_growth_pages(pool, -1, engine->parked_mgr.parked_slot_kv_tokens(slot)));
            const int slabs = (pages + vmm.slab_pages() - 1) / vmm.slab_pages();
            return slab_mib * static_cast<uint64_t>(std::max(0, vmm.mapped_slabs() - slabs));
        },
        [](uint64_t& mib) {
            size_t v = 0u;
            const bool known = read_proc_memavailable_mib(v);
            mib = v;
            return known;
        },
        [&] { return kv_vmm_shrink_tick_locked(engine, /*force_now=*/true, need_avail_mib + spare_mib); },
        [&](const std::vector<int32_t>& keep) -> int {
            if (vmm.mapped_slabs() <= 1) return 0; // nothing left to unmap: dropping more prompts frees no RAM
            const int32_t victim = engine->parked_mgr.select_lru_evict_slot_if(
                [&](int32_t slot) { return std::find(keep.begin(), keep.end(), slot) == keep.end(); });
            if (victim < 0) return 0;
            if (!evict_parked_slot_lockstep_locked(engine, victim)) return -1;
            ++dropped;
            return 1;
        });
    std::fprintf(stderr, "[ds41_engine] vision encoder: dropped %d parked prompts to free RAM, %s\n", dropped,
                 r == MakeRoom::kEnough ? "trying the image again" : "still not enough");
    return r;
}

inline void refresh_slot_metrics_locked(ds41_engine_t* engine) noexcept {
    engine->metrics.active_slots = static_cast<uint32_t>(engine->reqs.size());
    uint32_t kv_sum = 0;
    if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
        for (const auto& [_, r] : engine->reqs) {
            if (r.slot_id >= 0) {
                kv_sum += static_cast<uint32_t>(engine->tp4_runtime.kv_pool().slot_seq_len(r.slot_id));
            }
        }
    } else {
        for (const auto& [_, r] : engine->reqs) {
            kv_sum += static_cast<uint32_t>(r.kv.committed_len());
        }
    }
    engine->metrics.kv_used_tokens = kv_sum;
}

// Hands the publishable tokens of `produced` to the ds41_engine_step_early caller now. Call only
// where more work of the same step follows; otherwise returning from the step is just as fast.
inline void publish_early_locked(ds41_engine_t* engine, std::vector<ds41_step_token_t>& produced) {
    if (!engine->early_fn || produced.empty()) return;
    if (ds41::early_publish::take_publishable(produced, engine->early_buf) == 0u) return;
    if (engine->early_step_tokens == 0u) engine->early_step_t0 = std::chrono::steady_clock::now();
    engine->early_step_tokens += engine->early_buf.size();
    engine->early_fn(engine->early_user, engine->early_buf.data(), engine->early_buf.size());
}

inline void drain_pending_locked(
    ds41_engine_t* engine,
    ds41_step_token_t* out_tokens,
    size_t max_out_tokens,
    size_t* out_count
) {
    if (engine->pending_out.empty() || *out_count >= max_out_tokens) return;
    std::vector<uint64_t> ids;
    ids.reserve(engine->pending_out.size());
    for (const auto& kv : engine->pending_out) {
        if (!kv.second.empty()) ids.push_back(kv.first);
    }
    std::sort(ids.begin(), ids.end());
    if (engine->end_early_enabled) {
        // DS41_END_EARLY=1: Flush any request carrying a finished/DONE token FIRST!
        std::stable_partition(ids.begin(), ids.end(), [&](uint64_t id) {
            const auto& q = engine->pending_out.at(id);
            for (const auto& tok : q) {
                if (tok.is_finished != 0u) return true;
            }
            return false;
        });
    }
    for (uint64_t id : ids) {
        if (*out_count >= max_out_tokens) break;
        auto it = engine->pending_out.find(id);
        if (it == engine->pending_out.end()) continue;
        auto& q = it->second;
        size_t take = std::min(q.size(), max_out_tokens - *out_count);
        for (size_t i = 0; i < take; ++i) {
            out_tokens[(*out_count)++] = q[i];
        }
        if (take == q.size()) {
            engine->pending_out.erase(it);
        } else {
            q.erase(q.begin(), q.begin() + static_cast<std::ptrdiff_t>(take));
        }
    }
}

