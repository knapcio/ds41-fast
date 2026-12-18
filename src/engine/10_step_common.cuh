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

// Pass 12G (audit C1): Avoid premature `static_cast<float>` truncation when setting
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
    // Pass 15G / Pass 16N: When F <= 4 forks are active, mirror the in-batch primary prefix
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

// Pass 16N / Pass 28A: Shared lockstep prepare/finish fork helpers executed identically on Rank 0 & Ranks 1..3!
inline bool exec_prepare_fork_locked(ds41_engine_t* engine, const WireForkCmd& fc) {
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
            engine->tp4_runtime.stream(), fork_lens)) {
        for (int f = 0; f < fc.num_forks; ++f) {
            if (fc.fork_slot[f] >= 0 && static_cast<size_t>(fc.fork_slot[f]) < engine->slot_history.size()) {
                engine->slot_history[static_cast<size_t>(fc.fork_slot[f])].clear();
            }
        }
        return false;
    }
    return true;
}

inline bool exec_finish_fork_locked(ds41_engine_t* engine, const WireForkCmd& fc, const char* role_tag) {
    if (!engine || fc.num_forks < 1 || fc.num_forks > kMaxWireForkBranches) return false;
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
                    ds41::dspark_p17f::env_dspark_fast_p17f())) {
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
        }
    }
    for (int f = 0; f < fc.num_forks; ++f) {
        if (fc.fork_slot[f] >= 0 && static_cast<size_t>(fc.fork_slot[f]) < engine->slot_history.size()) {
            engine->tp4_runtime.reset_dspark_window_slot(fc.fork_slot[f]);
            engine->slot_history[static_cast<size_t>(fc.fork_slot[f])].clear();
        }
    }
    return true;
}

// Pass 12J: Lockstep CmdForward flag for batched multi-request prefill DSpark SWA-128 seeding.
constexpr uint32_t kFwdFlagSeedPrefillDsparkWin = 32u;
// Pass 15L: Lockstep CmdForward flag for batched prefill tail-row-only LM head gather.
constexpr uint32_t kFwdFlagLmHeadSliceTails     = 64u;
// Pass 15P: Lockstep CmdForward flag disabling PB-Cert-BV Stage 1 on SAM/Fork/Token steps.
constexpr uint32_t kFwdFlagDisablePbCert        = 256u;

// Pass 15P: Zero-RoCE lockstep HFD-1214 SWR priming after prefill completion (Rank 0 & Workers!).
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

// Pass 13 audit P1-5: Computes the starting row `[auto_seed_begin .. M)` that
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
    int M
) noexcept {
    if (!has_dspark || M <= 0 || !slot_ids || !positions) return M;
    const char* wk = std::getenv("DS41_DSPARK_WIN_KV");
    const bool win_kv_on = (!wk || !*wk) ? true : (std::atoi(wk) != 0);
    if (!win_kv_on) return M;

    bool contiguous_single_slot = (M > 1);
    for (int m = 1; m < M; ++m) {
        if (slot_ids[m] != slot_ids[0] || positions[m] != positions[m - 1] + 1) {
            contiguous_single_slot = false;
            break;
        }
    }
    bool all_slots_unique = !contiguous_single_slot;
    if (M > 1 && all_slots_unique) {
        std::unordered_set<int32_t> seen;
        seen.reserve(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
            if (!seen.insert(slot_ids[m]).second) {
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

// Pass 12J + Pass 13 audit P1-5: Commit each distinct slot's trailing `<= 128` rows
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

    // Pass 17H.5: Defer batched-prefill DSpark SWA seed off the TTFT critical path into decode step 1!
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
    State st;
    if (start) {
        s.err.clear();
        s.layer = 0;
        engine->tp4_runtime.set_prefill_slice(&s.cuts, [engine](int layer) -> bool {
            auto& run = engine->slice;
            run.layer = layer;
            return engine->engram_store.park_batch() && run.co.yield() && engine->engram_store.unpark_batch();
        });
        st = s.co.start([engine]() -> bool {
            auto& run = engine->slice;
            return engine->tp4_runtime.forward_tokens(
                run.slot_ids.data(), run.token_ids.data(), run.positions.data(), run.rows(),
                run.sample_params.empty() ? nullptr : run.sample_params.data(),
                &run.fout, nullptr, nullptr, &run.err, run.prompt_total_len);
        });
    } else {
        st = s.co.resume();
    }
    if (st == State::Suspended) return SliceStep::Suspended;
    engine->tp4_runtime.set_prefill_slice(nullptr, nullptr);
    if (st == State::Done && s.co.result()) return SliceStep::Done;
    engine->engram_store.drop_parked_batch();
    std::fprintf(stderr, "[ds41_engine] rank=%u sliced prefill forward failed before layer %d: %s\n",
                 engine->cfg.rank, s.layer, s.err.c_str());
    return SliceStep::Failed;
}

// Shutdown or fault: unwind a suspended chunk locally. It issues no collective.
inline void abandon_prefill_slice_locked(ds41_engine_t* engine) noexcept {
    auto& s = engine->slice;
    if (!s.active()) return;
    s.co.abort();
    engine->tp4_runtime.set_prefill_slice(nullptr, nullptr);
    engine->engram_store.drop_parked_batch();
}

// A sliced chunk finished: retire its Engram batch. The next chunk's lookahead is parked so that the
// decode steps before that chunk do not throw it away.
inline bool finish_sliced_engram_locked(ds41_engine_t* engine, bool final_chunk) noexcept {
    engine->engram_store.finish_batch(/*preserve_launched_lookahead=*/true);
    return final_chunk || engine->engram_store.park_batch();
}

// DS41_PREFILL_DIGEST=1: state left behind by a single-slot prefill chunk, for exactness tests.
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

// Over DS41_PREFIX_CKPT_HOST_MIB: release the buffers of every snapshot that is not valid
// (capacity kept from an earlier checkpoint). Rank-local memory only; runs on every rank.
inline void trim_idle_ckpt_buffers_locked(ds41_engine_t* engine) {
    if (ckpt_host_bytes_total(engine) <= engine->prefix_ckpt_host_budget) return;
    for (auto& per_slot : engine->slot_checkpoints) {
        for (auto& ck : per_slot) {
            if (!ck.valid()) ds41::prefix_limits::release_snapshot_buffers(ck);
        }
    }
}

inline void clear_slot_checkpoints_locked(ds41_engine_t* engine, int32_t slot_id) {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= engine->slot_checkpoints.size()) return;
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
    nvme_kv_cancel_slot(engine->nvme_kv, slot_id);
    if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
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

// Chunk-class thresholds for the gate, the planner and the provenance. DS41_PREFIX_CLASS_MIN_M
// (debug, default unset) replaces the 4,096-row minimum to reproduce a mismatch on purpose: a
// lower value gives up exactness. Read on rank 0; workers execute its decisions.
inline ds41::prefix_resume::DispatchThresholds prefix_dispatch_thresholds(const ds41_engine_t* engine) noexcept {
    ds41::prefix_resume::DispatchThresholds th = engine->tp4_runtime.prefix_resume_dispatch_thresholds();
    if (const char* e = std::getenv("DS41_PREFIX_CLASS_MIN_M"); e && e[0] != '\0') {
        th.kernel_min_m = std::max(1025, std::atoi(e));
        th.pp_min_m = std::min(th.pp_min_m, th.kernel_min_m); // a value below 3,584 must take effect too
    }
    return th;
}

// DS41_PREFIX_DIGEST=1 (debug, default off): print hashes of the slot state at every prompt end, on
// every rank, with prefix parking on or off. Two boots that print equal lines for a prompt entered
// decode in the same state; otherwise the first unequal ring names the layer.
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
            if (n == 64 && kv.d_idx_k_packed_pool()) { // a partial page has undefined tail bytes
                ok = ok && cudaMemcpy(ibuf.data(), kv.d_idx_k_packed_pool() + phys, ibuf.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
                hi = mix(ibuf.data(), ibuf.size(), hi);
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
}

inline bool checkpoint_slot_lockstep_locked(ds41_engine_t* engine, int32_t slot_id, int32_t ckpt_id) {
    if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) return false;
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= engine->slot_checkpoints.size()) return false;
    if (ckpt_id < 0 || ckpt_id >= ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot) return false;
    if (engine->cluster.is_active() && engine->cfg.rank == 0) {
        if (!engine->cluster.broadcast_checkpoint_slot(slot_id, ckpt_id)) return false;
    }
    trim_idle_ckpt_buffers_locked(engine);
    std::string cerr;
    const bool use_resident =
        (ckpt_id == 1) && ds41::runtime::ResidentSlotCheckpointMeta::env_enabled();
    if (!engine->tp4_runtime.checkpoint_slot_state(
            slot_id,
            engine->slot_checkpoints[static_cast<size_t>(slot_id)][static_cast<size_t>(ckpt_id)],
            &cerr,
            use_resident)) {
        std::fprintf(stderr, "[ds41_engine] rank=%u checkpoint_slot_state(slot=%d, ckpt=%d) failed: %s\n",
                     engine->cfg.rank, slot_id, ckpt_id, cerr.c_str());
        return false;
    }
    if (ckpt_id == 0 && prefix_digest_enabled()) {
        log_prefix_digest(engine, slot_id, engine->slot_checkpoints[static_cast<size_t>(slot_id)][0]);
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
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= engine->slot_checkpoints.size()) return false;
    if (ckpt_id < 0 || ckpt_id >= ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot) return false;
    if (engine->tp4_runtime.slot_state_faulted(slot_id)) return false; // votes "no" (quarantine)
    if (engine->tp4_runtime.kv_pool().pages_shared_from(slot_id, new_len)) {
        std::fprintf(stderr, "[ds41_engine] rank=%u consuming adopt(slot=%d, len=%d) refused: shared pages above len\n",
                     engine->cfg.rank, slot_id, new_len);
        return false;
    }
    nvme_kv_cancel_slot(engine->nvme_kv, slot_id);
    const auto& snap = engine->slot_checkpoints[static_cast<size_t>(slot_id)][static_cast<size_t>(ckpt_id)];
    std::string rerr;
    if (!engine->tp4_runtime.restore_slot_state(slot_id, snap, &rerr)) {
        std::fprintf(stderr, "[ds41_engine] rank=%u restore_slot_state(slot=%d, ckpt=%d) failed: %s\n",
                     engine->cfg.rank, slot_id, ckpt_id, rerr.c_str());
        return false;
    }
    auto& hist = engine->slot_history[static_cast<size_t>(slot_id)];
    if (new_len >= 0 && hist.size() > static_cast<size_t>(new_len)) {
        hist.resize(static_cast<size_t>(new_len));
    }
    if (engine->tp4_runtime.hfd_enabled()) {
        (void)engine->tp4_runtime.reset_hfd_slot(slot_id);
        if (hist.size() >= 2u) {
            (void)engine->tp4_runtime.prime_hfd_slot(slot_id, hist.data(), static_cast<int32_t>(hist.size()));
        }
    }
    // Drop any checkpoint beyond `new_len` AND immediately invalidate any `resident_in_place`
    // checkpoint on this slot since subsequent decode steps will mutate GPU buffers in-place!
    for (int c = 0; c < ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot; ++c) {
        auto& ck = engine->slot_checkpoints[static_cast<size_t>(slot_id)][static_cast<size_t>(c)];
        if (ck.seq_len > new_len || ck.resident_in_place) {
            ck.invalidate();
        }
    }
    return true;
}

// All-rank admission of a consuming adoption (same two-vote protocol as a resume): every rank
// applies, then votes; on any "no" every rank resets the slot locally (the parked state is gone
// everywhere, no rank continues alone). Returns false only when fatal on every rank.
inline bool consuming_adopt_apply_and_vote_locked(
    ds41_engine_t* engine,
    int32_t slot_id,
    int32_t ckpt_id,
    int32_t new_len,
    bool* committed
) {
    if (committed) *committed = false;
    bool local_ok = false;
    const auto outcome = ds41::prefix_resume::run_resume_admission(
        [&]() {
            local_ok = apply_consuming_adopt_locked(engine, slot_id, ckpt_id, new_len);
            return local_ok;
        },
        [&](bool mine, bool* all_ok) {
            const bool t = engine->tp4_runtime.vote_all_ranks(mine, all_ok);
            if (engine->cluster.is_active() && engine->cfg.rank == 0) engine->cluster.note_collective_sync();
            return t;
        },
        [&]() {
            std::fprintf(stderr, "[ds41_engine] rank=%u consuming adopt vote failed (local_ok=%d): resetting slot %d\n",
                         engine->cfg.rank, local_ok ? 1 : 0, slot_id);
            return reset_slot_local_locked(engine, slot_id);
        });
    switch (outcome) {
        case ds41::prefix_resume::ResumeAdmission::kCommitted:
            if (committed) *committed = true;
            return true;
        case ds41::prefix_resume::ResumeAdmission::kRolledBack:
            return true;
        case ds41::prefix_resume::ResumeAdmission::kFatal:
        default:
            std::fprintf(stderr, "[ds41_engine] rank=%u consuming adopt admission FATAL\n", engine->cfg.rank);
            return false;
    }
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
        if (!engine->cluster.broadcast_adopt_parked(slot_id, ckpt_id, new_len)) return false;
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
// ds41::prefix_resume::kAdoptFlagResume). The donor stays parked and untouched: the empty child
// slot gets reference-counted read-only copies of the donor's page-table entries for
// [0, keep_len), its own zeroed rings/carries, and the donor's Engram token history [0, replay_start).
// On failure the caller resets the child (which drops the page references).
inline bool apply_prefix_resume_locked(
    ds41_engine_t* engine,
    int32_t child_slot,
    int32_t donor_slot,
    int32_t replay_start,
    int32_t keep_len
) {
    if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) return false;
    const size_t n_slots = engine->slot_checkpoints.size();
    if (child_slot < 0 || donor_slot < 0 || child_slot == donor_slot ||
        static_cast<size_t>(child_slot) >= n_slots || static_cast<size_t>(donor_slot) >= n_slots) {
        return false;
    }
    if (engine->tp4_runtime.slot_state_faulted(donor_slot)) return false; // votes "no" (quarantine)
    const auto& dhist = engine->slot_history[static_cast<size_t>(donor_slot)];
    if (replay_start <= 0 || keep_len <= replay_start || dhist.size() < static_cast<size_t>(keep_len)) return false;
    if (!engine->tp4_runtime.kv_pool().share_prefix_pages(child_slot, donor_slot, keep_len)) {
        std::fprintf(stderr, "[ds41_engine] rank=%u share_prefix_pages(child=%d, donor=%d, w=%d) failed\n",
                     engine->cfg.rank, child_slot, donor_slot, keep_len);
        return false;
    }
    std::string rerr;
    if (!engine->tp4_runtime.arm_prefix_resume(child_slot, replay_start, keep_len, &rerr)) {
        std::fprintf(stderr, "[ds41_engine] rank=%u arm_prefix_resume(slot=%d, s=%d, w=%d) failed: %s\n",
                     engine->cfg.rank, child_slot, replay_start, keep_len, rerr.c_str());
        return false;
    }
    auto& hist = engine->slot_history[static_cast<size_t>(child_slot)];
    hist.assign(dhist.begin(), dhist.begin() + replay_start);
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
inline bool prefix_resume_apply_and_vote_locked(
    ds41_engine_t* engine,
    int32_t child_slot,
    int32_t donor_slot,
    int32_t replay_start,
    int32_t keep_len,
    bool* committed
) {
    if (committed) *committed = false;
    bool local_ok = false;
    const auto outcome = ds41::prefix_resume::run_resume_admission(
        [&]() {
            local_ok = apply_prefix_resume_locked(engine, child_slot, donor_slot, replay_start, keep_len);
            return local_ok;
        },
        [&](bool mine, bool* all_ok) {
            const bool t = engine->tp4_runtime.vote_all_ranks(mine, all_ok);
            if (engine->cluster.is_active() && engine->cfg.rank == 0) engine->cluster.note_collective_sync();
            return t;
        },
        [&]() {
            std::fprintf(stderr, "[ds41_engine] rank=%u prefix_resume vote failed (local_ok=%d): rolling back child %d\n",
                         engine->cfg.rank, local_ok ? 1 : 0, child_slot);
            return reset_slot_local_locked(engine, child_slot);
        });
    switch (outcome) {
        case ds41::prefix_resume::ResumeAdmission::kCommitted:
            if (committed) *committed = true;
            return true;
        case ds41::prefix_resume::ResumeAdmission::kRolledBack:
            return true;
        case ds41::prefix_resume::ResumeAdmission::kFatal:
        default:
            std::fprintf(stderr, "[ds41_engine] rank=%u prefix_resume admission FATAL (vote transport or rollback failed)\n",
                         engine->cfg.rank);
            return false;
    }
}

// Rank 0: broadcast + local resume of the freshly allocated `child_slot` from parked `donor_slot`.
// The donor is NOT consumed (stays parked, keeps its checkpoints, LRU tick unchanged).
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
    if (engine->cluster.is_active() && engine->cfg.rank == 0) {
        if (!engine->cluster.broadcast_adopt_parked(
                child_slot, static_cast<int32_t>(ds41::prefix_resume::kAdoptFlagResume),
                plan.replay_start, plan.keep_len, donor_slot)) {
            return false;
        }
    }
    bool ok = false;
    if (!prefix_resume_apply_and_vote_locked(engine, child_slot, donor_slot, plan.replay_start, plan.keep_len, &ok)) {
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
    if (static_cast<size_t>(child_slot) < engine->slot_resume_prov.size() &&
        static_cast<size_t>(donor_slot) < engine->slot_resume_prov.size()) {
        auto pv = engine->slot_resume_prov[static_cast<size_t>(donor_slot)];
        const int32_t C = engine->max_prefill_chunk;
        if (plan.level == ds41::prefix_resume::kLevelStrict) {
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
    const size_t n_slots = engine->slot_checkpoints.size();
    if (child_slot < 0 || donor_slot < 0 || child_slot == donor_slot ||
        static_cast<size_t>(child_slot) >= n_slots || static_cast<size_t>(donor_slot) >= n_slots ||
        ckpt_id < 0 || ckpt_id >= ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot) {
        return false;
    }
    if (engine->tp4_runtime.slot_state_faulted(donor_slot)) return false; // votes "no" (quarantine)
    const auto& snap = engine->slot_checkpoints[static_cast<size_t>(donor_slot)][static_cast<size_t>(ckpt_id)];
    if (!ds41::prefix_resume::share_snapshot_eligible(snap.valid(), snap.resident_in_place, snap.seq_len, hit_len)) {
        return false;
    }
    const auto& dhist = engine->slot_history[static_cast<size_t>(donor_slot)];
    if (dhist.size() < static_cast<size_t>(hit_len)) return false;
    if (!engine->tp4_runtime.kv_pool().clone_prefix_pages(child_slot, donor_slot, hit_len, snap.comp_len.data())) {
        std::fprintf(stderr, "[ds41_engine] rank=%u clone_prefix_pages(child=%d, donor=%d, len=%d) failed\n",
                     engine->cfg.rank, child_slot, donor_slot, hit_len);
        return false;
    }
    std::string rerr;
    if (!engine->tp4_runtime.restore_slot_state(child_slot, snap, &rerr)) {
        std::fprintf(stderr, "[ds41_engine] rank=%u share restore_slot_state(child=%d, donor=%d, ckpt=%d) failed: %s\n",
                     engine->cfg.rank, child_slot, donor_slot, ckpt_id, rerr.c_str());
        return false;
    }
    auto& hist = engine->slot_history[static_cast<size_t>(child_slot)];
    hist.assign(dhist.begin(), dhist.begin() + hit_len);
    if (engine->tp4_runtime.hfd_enabled()) {
        (void)engine->tp4_runtime.reset_hfd_slot(child_slot);
        if (hist.size() >= 2u) {
            (void)engine->tp4_runtime.prime_hfd_slot(child_slot, hist.data(), static_cast<int32_t>(hist.size()));
        }
    }
    clear_slot_checkpoints_locked(engine, child_slot);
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
    bool local_ok = false;
    const auto outcome = ds41::prefix_resume::run_resume_admission(
        [&]() {
            local_ok = apply_prefix_share_locked(engine, child_slot, donor_slot, ckpt_id, hit_len);
            return local_ok;
        },
        [&](bool mine, bool* all_ok) {
            const bool t = engine->tp4_runtime.vote_all_ranks(mine, all_ok);
            if (engine->cluster.is_active() && engine->cfg.rank == 0) engine->cluster.note_collective_sync();
            return t;
        },
        [&]() {
            std::fprintf(stderr, "[ds41_engine] rank=%u prefix_share vote failed (local_ok=%d): rolling back child %d\n",
                         engine->cfg.rank, local_ok ? 1 : 0, child_slot);
            return reset_slot_local_locked(engine, child_slot);
        });
    switch (outcome) {
        case ds41::prefix_resume::ResumeAdmission::kCommitted:
            if (committed) *committed = true;
            return true;
        case ds41::prefix_resume::ResumeAdmission::kRolledBack:
            return true;
        case ds41::prefix_resume::ResumeAdmission::kFatal:
        default:
            std::fprintf(stderr, "[ds41_engine] rank=%u prefix_share admission FATAL (vote transport or rollback failed)\n",
                         engine->cfg.rank);
            return false;
    }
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

inline bool evict_parked_slot_lockstep_locked(ds41_engine_t* engine, int32_t slot_id) {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= engine->slot_in_use.size()) return true;
    if (engine->cluster.is_active() && engine->cfg.rank == 0) {
        if (!engine->cluster.broadcast_evict_parked(slot_id)) return false;
    }
    nvme_kv_cancel_slot(engine->nvme_kv, slot_id);
    if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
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

// Rank 0, after `keep_slot` parked: apply DS41_PREFIX_CHAIN_MAX to its lineage, then evict
// least recently used lineages while the checkpoint snapshots exceed DS41_PREFIX_CKPT_HOST_MIB.
// Returns false only if an eviction broadcast failed.
inline bool enforce_parked_limits_locked(ds41_engine_t* engine, int32_t keep_slot) {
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

