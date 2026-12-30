// src/runtime/32_dspark_draft.cuh — DSpark block drafting, top-k unpacking, and Y-tree fork continuation
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/32_dspark_draft.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// The ranks work in step, so a rank without a graph slows all of them down. Its text stays the same.
static void log_draft_capture_failure(int rank, const char* what, int B, const std::string& err) {
    static int lines = 0;
    if (++lines > 16) return;
    std::fprintf(stderr, "[ds41_tp4] rank=%d WARNING: no CUDA graph of the %s for %d requests (%s), launched kernel by kernel: slower on every rank\n",
                 rank, what, B, err.empty() ? "the capture failed" : err.c_str());
}

void Ds41Tp4Runtime::unpack_top8_draft(const gumbel_top8::DsparkTop8Out* h_top8_out, int B, int K,
                                        int32_t* out_draft_tokens, float* out_conf) {
    last_draft_top8_valid_ = true;
    last_draft_top8_K_     = K;
    last_draft_top8_B_     = B;
    last_draft_top8_is_pi_ = false;
    last_draft_top16_pi1_.assign(static_cast<size_t>(B) * static_cast<size_t>(K), 0.0f);
    last_draft_top16_is_pi_.assign(static_cast<size_t>(B), 0u);
    for (int j = 0; j < K; ++j) {
        for (int bi = 0; bi < B; ++bi) {
            const auto& o = h_top8_out[j * B + bi];
            out_draft_tokens[static_cast<size_t>(bi) * K + j] = o.primary_id;
            if (out_conf) {
                out_conf[static_cast<size_t>(bi) * K + j] = o.conf;
            }
            last_draft_top16_pi1_[static_cast<size_t>(bi) * K + j] = o.p_top1;
            if (j == 0) {
                last_draft_top16_is_pi_[static_cast<size_t>(bi)] = o.is_gumbel_posterior() ? 1u : 0u;
            }
            if (bi == 0) {
                last_draft_top8_prim_[j] = o.primary_id;
                last_draft_top8_alt_[j]  = o.fork_alt_id;
                last_draft_top8_alt2_[j] = o.fork2_alt_id;
                last_draft_top8_p1_[j]   = static_cast<double>(o.p_top1);
                last_draft_top8_p2_[j]   = static_cast<double>(o.p_top2);
                last_draft_top8_p3_[j]   = static_cast<double>(o.p_top3);
                if (j == 0) last_draft_top8_is_pi_ = o.is_gumbel_posterior();
            }
        }
    }
}

bool Ds41Tp4Runtime::try_reuse_c1_draft(int slot, int token, int anchor, int k, const SampleParams& sp,
                                         double coupling, int32_t* tokens, float* conf, bool& reused,
                                         std::string* err_out) {
    reused = false;
    auto* pipe = h_c1_;
    if (!pipe || !pipe->reusable || slot != pipe->plan.slot || has_pending_dspark_seed() ||
        dspark_win_last_pos_[slot] != anchor || kv_pool_.slot_seq_len(slot) != anchor + 1 ||
        !pipe->matches_draft(slot, token, anchor, k, kv_pool_.slot_reset_epoch(slot),
                             sp, coupling, dspark_win_valid_count_[slot])) return true;
    // Queued before the token was known: a new draft if the small vocabulary turns out to be the wrong one.
    if (draft_vocab_.rows > 0 && last_draft_vocab_rows_ == draft_vocab_.rows && !draft_vocab_fits(slot, token, anchor)) return true;

    // This path is strictly local. No graph launch, collective, or eager fallback.
    InflightDsparkWinGuard inflight_win_guard{this, true};
    const auto& result = pipe->current();
    if (!check_cuda(c1_pipe::poll(result.drafted, pipe->sequence, stream_),
                    "C1 queued proposals", err_out)) return false;
    if (result.published_depth(pipe->sequence) != k) {
        if (err_out) *err_out = "C1 queued draft did not publish every depth";
        return false;
    }
    if (comm_.check_queued_fault && !comm_.check_queued_fault()) {
        if (err_out) *err_out = "TP4 comm/ring fault after queued DSpark draft";
        return false;
    }
    clear_inflight_dspark_win_slot(slot);
    inflight_win_guard.disarm();
    unpack_top8_draft(result.proposals, 1, k, tokens, conf);
    if (last_dspark_cont_ctx_.valid && last_dspark_cont_ctx_.graph_y.count > 0 && last_dspark_cont_ctx_.K == k) {
        last_dspark_cont_ctx_.graph_y.root = result.proposals[0].fork_alt_id;
        std::copy_n(result.proposals + k, last_dspark_cont_ctx_.graph_y.count, last_dspark_cont_ctx_.graph_y.rows);
    }
    pipe->discard();
    pipe->reused = reused = true;
    return draft_experts_ok(err_out);
}

int Ds41Tp4Runtime::dspark_draft_chunk(int rows) const noexcept {
    const int streams = std::max(1, logits_buf_rows_ / rows);
    return dspark_head_bf16_refine_ ? ds41::dspark_g16::streams_without_int8_copy(streams, rows) : streams;
}

bool Ds41Tp4Runtime::draft_dspark_block(
    const int32_t* slot_ids,
    const int32_t* input_tokens,
    const int32_t* anchor_positions,
    int B,
    int K,
    const ds41::SampleParams* sample_params,
    double gcouple,
    int32_t* out_draft_tokens,
    std::string* err_out,
    float* out_conf,
    bool save_draft_logits,
    bool capture_trace_draft_logits,
    const int32_t* exact_slot_k,
    bool wide_step
) {
    if (!has_dspark()) {
        if (err_out) *err_out = "DSpark mtp.0/1/2 weights not bound in runtime";
        return false;
    }
    if (!draft_experts_ok(err_out)) return false;
    if (B <= 0 || B > cfg_.max_slots || K <= 0 || K > kMaxSpecK ||
        !slot_ids || !input_tokens || !anchor_positions || !out_draft_tokens) {
        if (err_out) *err_out = "Invalid draft_dspark_block arguments";
        return false;
    }
    // When every active slot in `exact_slot_k` is already satisfied by a zero-GPU-cost copy/suffix
    // draft (`exact_slot_k[b] == 0` for all b), skip the entire GPU DSpark forward + RoCE argmax!
    if (exact_slot_k != nullptr) {
        bool any_neural_k = false;
        for (int b = 0; b < B; ++b) {
            if (exact_slot_k[b] > 0) {
                any_neural_k = true;
                break;
            }
        }
        if (!any_neural_k) {
            last_draft_top8_valid_ = false;
            last_draft_sparse_valid_ = false;
            if (out_conf != nullptr) {
                std::fill(out_conf, out_conf + static_cast<size_t>(B) * static_cast<size_t>(K), -1.0f);
            }
            return true;
        }
    }
    auto_seed_overlapped_pending_ = false;
    if (comm_.wake_proxy) comm_.wake_proxy();
    auto* pipe = h_c1_;
    const bool queueing = pipe && pipe->queueing;
    TcDecodeGemvScopeGuard tc_gemv_guard(freeze_tc_decode_gemv(), tc_decode_gemv_, batch_invariant_exact_);
    InflightDsparkWinGuard inflight_win_guard{this, true};
    const auto stamp = [&](int index) {
        if (d_dspark_stamps_) p36a::stamp_kernel<<<1, 1, 0, stream_>>>(d_dspark_stamps_ + index);
    };
    const bool prep_detail = d_stage_stamps_ && d_dspark_stamps_ && p38a::detail();
    const auto prep_mark = [&](p38a::Prep mark) {
        if (prep_detail) stamp(DsparkStepProfile::kStamps + mark);
    };
    const ds41::multislot_sync::DsparkPendingState pending_state{
        pending_dspark_seed_,
        !pending_batch_seed_slots_.empty(),
        pending_batch_win_commit_,
    };
    const auto entry_action = ds41::multislot_sync::decide_dspark_draft_entry(
        pending_state, a1_prologue_commit_fix_);
    const bool had_seed = entry_action.reject_c1_queueing;
    if (h_dspark_stamps_) {
        if (prep_detail) std::fill_n(h_dspark_stamps_ + DsparkStepProfile::kStamps, p38a::PrepCount, 0ull);
        dspark_profile_ = {};
        draft_profile_pending_ = d_stage_stamps_ != nullptr;
        stamp(0);
    }
    // Pass 16J/17H.5: Flush any deferred post-prefill DSpark SWA seed right before first draft.
    // A1 (`DS41_DSPARK_PROLOGUE_COMMIT_FIX`): Keep `pending_batch_win_commit_` armed so P17F
    // folds it into the coalesced metadata slab and captured DSpark graph prologue.
    if (entry_action.flush_all_at_entry) {
        if (!flush_pending_dspark_seed_with_reason(
                err_out, ds41::multislot_sync::BatchWinFlushReason::DraftEntry)) {
            return false;
        }
    }

    prep_mark(p38a::SeedDone);
    const bool had_hfd = hfd_upd_pending_ && ev_hfd_upd_done_ != nullptr;
    if (had_hfd) {
        if (!check_cuda(cudaStreamWaitEvent(stream_, ev_hfd_upd_done_, 0),
                        "wait HFD before draft_dspark", err_out)) {
            return false;
        }
        hfd_upd_pending_ = false;
    }
    prep_mark(p38a::HfdDone);
    pb_cert_zhat_active_   = false;
    pb_cert_zhat_M_        = 0;
    last_draft_top8_valid_   = false;
    last_draft_top8_is_pi_   = false;
    last_draft_top8_K_       = 0;
    last_draft_top8_B_       = 0;
    last_draft_sparse_valid_ = false;
    last_draft_sparse_K_     = 0;
    last_dspark_cont_ctx_.valid = false;

    const auto& dsp = weights_->dspark();
    const auto& ew  = weights_->embed_weight();
    const auto& hw  = weights_->head_weight();
    if (!weights_->embed_bound() || !hw.valid()) {
        if (err_out) *err_out = "embed.weight and head.weight required for DSpark drafting";
        return false;
    }

    const DenseTensorView& eff_conf_proj =
        override_conf_proj_.valid() ? override_conf_proj_ : dsp.confidence_proj;
    const DenseTensorView& eff_mk_embed =
        override_markov_embed_.valid() ? override_markov_embed_ : dsp.markov_embed;
    const DenseTensorView& eff_mk_head =
        override_markov_head_.valid() ? override_markov_head_ : dsp.markov_head;
    const bool has_markov = eff_mk_embed.valid() && eff_mk_head.valid() &&
                            eff_mk_embed.cols == eff_mk_head.cols && eff_mk_embed.cols > 0;
    const int D_mk = has_markov ? eff_mk_embed.cols : 0;
    const bool use_fused_markov_argmax =
        has_markov &&
        eff_mk_embed.dtype == ds41::pack::DTYPE_BF16 &&
        eff_mk_head.dtype == ds41::pack::DTYPE_BF16 &&
        ((D_mk & 7) == 0) && D_mk <= 512 &&
        (d_dspark_part_s_ != nullptr) && (d_dspark_part_id_ != nullptr) &&
        ((reinterpret_cast<uintptr_t>(eff_mk_embed.data) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(eff_mk_head.data) & 15u) == 0u);

    // L2-resident CausalDsparkRefiner (K = 1..8) runs DSpark body & LM head on ONLY
    // `blk = kDsparkBlockSize (5)` slots regardless of K <= 8 (zero extra LM-head GEMM!).
    const bool use_causal_refiner =
        causal_refiner_w_.valid &&
        (causal_refiner_scratch_.max_slots >= B) &&
        use_fused_markov_argmax &&
        (D_mk == ds41::causal_refiner::kDMk) &&
        (ew.dtype == ds41::pack::DTYPE_BF16) &&
        (ew.cols == ds41::causal_refiner::kDIn) &&
        (B * kDsparkBlockSize <= cfg_.max_batch_tokens) &&
        (K <= causal_refiner_w_.k_max);

    // Match on every rank before staging metadata or building graph keys.
    // A small K alone does not imply short-block eligibility. Exact Block/Token
    // verification must see the same bidirectional draft context as a solo slot.
    static_assert(kDsparkBlockSize == ds41::predraft_p27d::kStandardDsparkBlk);
    // C1Block uses Gumbel for all batches large enough for a short block.
    const bool binv_exact_bv_step = spec_verify_mode_ != ds41::bverify::SpecVerifyMode::Gumbel &&
        dspark_cfg_.binv_exact;
    ScopedLinearCfgOverride dspark_lin_cfg(
        dspark_cfg_.tc_decode_gemv, dspark_cfg_.binv_exact_val, dspark_cfg_.prefill_attn_opt);
    const int step_chats = wide_step ? std::max(B, ds41::predraft_p27d::kC16ShortBlkMinBatch) : B;
    const int short_blk = ds41::predraft_p27d::resolve_c16_short_blk(
        step_chats, dspark_cfg_.c16_blk, binv_exact_bv_step);
    const int blk = ds41::predraft_p27d::resolve_dspark_body_blk(
        B, K, use_causal_refiner, short_blk, cfg_.max_batch_tokens, wide_step);
    last_dspark_body_blk_ = blk;
    const int n_base = use_causal_refiner ? kDsparkBlockSize : K;
    const int M_d = B * blk;
    if (!prefill_slice_rows_ok(M_d, err_out)) return false;
    // The drafter does not take the lent workspace back. At most 64 slots x 9 rows fit into the part that is never lent.
    if (tp2_ws_owner_.lent && M_d > ds41::tp2_ws::kHeadRows) {
        if (err_out) *err_out = "draft batch too wide while the workspace is lent";
        return false;
    }
    if (h_dspark_stamps_) {
        dspark_profile_.batch = B;
        dspark_profile_.blk = blk;
        dspark_profile_.depth = K;
    }
    if (M_d > cfg_.max_batch_tokens) {
        if (err_out) *err_out = "draft_dspark_block M_d exceeds max_batch_tokens";
        return false;
    }

    const int H = kHiddenSize;
    const int tap_dim = dsp.num_taps * H;
    const int32_t noise_tok = (kDsparkNoiseTokenId < ew.rows) ? kDsparkNoiseTokenId : std::max(0, ew.rows - 1);

    // 1. Official 128-token DSpark SWA KV cache check (zero per-call heap allocations):
    const bool use_win_kv = effective_dspark_win_kv();
    // P1-3: If DSpark window KV was disabled while a deferred verify commit was armed,
    // invalidate its advertised positions BEFORE computing cache misses so anchor rows are reseeded.
    if (!use_win_kv && pending_batch_win_commit_) {
        if (pending_batch_win_commit_count_ > 0) {
            invalidate_dspark_win_slots(pending_batch_win_slots_.data(), pending_batch_win_commit_count_);
        }
        pending_batch_win_commit_ = false;
        pending_batch_win_commit_count_ = 0;
        ++multislot_sync_stats_.a1_invalidated_before_flush;
    }
    h_dspark_miss_slots_.clear();
    h_dspark_miss_pos_.clear();
    for (int b = 0; b < B; ++b) {
        const int sid = slot_ids[b];
        const int apos = anchor_positions[b];
        if (sid < 0 || sid >= cfg_.max_slots || apos < 0) {
            if (err_out) *err_out = "Out-of-range slot_id or anchor_pos in draft_dspark_block";
            return false;
        }
        sync_dspark_slot_state(sid);
        if (dspark_win_last_pos_[static_cast<size_t>(sid)] != apos ||
            dspark_win_valid_count_[static_cast<size_t>(sid)] <= 0) {
            h_dspark_miss_slots_.push_back(sid);
            h_dspark_miss_pos_.push_back(apos);
        }
    }
    if (!h_dspark_miss_slots_.empty()) {
        if (pending_batch_win_commit_) {
            if (!flush_pending_batch_win_commit(
                    err_out, ds41::multislot_sync::BatchWinFlushReason::DraftMiss)) {
                return false;
            }
        }
        const int n_miss = static_cast<int>(h_dspark_miss_slots_.size());
        const int gather_blocks = ((tap_dim & 7) == 0) ? (((tap_dim >> 3) + 255) / 256) : ((tap_dim + 255) / 256);
        for (int c0 = 0; c0 < n_miss; c0 += kSwaWindow) {
            const int nc = std::min(kSwaWindow, n_miss - c0);
            if (!check_cuda(cudaMemcpyAsync(d_dspark_seed_slot_, h_dspark_miss_slots_.data() + c0,
                                            static_cast<size_t>(nc) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream_), "H2D dspark miss_slot", err_out)) {
                return false;
            }
            rt_gather_slot_taps_kernel<<<dim3(gather_blocks, nc), 256, 0, stream_>>>(
                d_slot_taps_, d_dspark_seed_slot_, d_dspark_seed_taps_, nc, tap_dim);
            if (!seed_dspark_window_from_taps_dev(
                    d_dspark_seed_taps_, h_dspark_miss_slots_.data() + c0, h_dspark_miss_pos_.data() + c0, nc, err_out)) {
                return false;
            }
        }
    }

    prep_mark(p38a::MissDone);
    // Stage window metadata + parallel draft block into persistent pinned host buffers.
    // defers the actual H2D into ONE single `DsparkCoalescedMetaSlab` transfer on the single-graph path!
    for (int b = 0; b < B; ++b) {
        const int sid = slot_ids[b];
        const int apos = anchor_positions[b];
        h_dspark_slot_ids_[b] = sid;
        if (!use_win_kv) {
            h_dspark_win_count_[b] = 1;
            h_dspark_win_start_[b] = apos & (kSwaWindow - 1);
        } else {
            const int full_cnt = std::min(kSwaWindow, apos + 1);
            const int vc = std::min(full_cnt, std::max(1, dspark_win_valid_count_[static_cast<size_t>(sid)]));
            h_dspark_win_count_[b] = vc;
            h_dspark_win_start_[b] =
                (vc == full_cnt) ? 0 : ((apos - vc + 1) & (kSwaWindow - 1));
        }
        h_dspark_win_count_[b] = ds41::predraft_p27d::pack_dspark_window(
            h_dspark_win_count_[b], blk, exact_slot_k ? exact_slot_k[b] : 0, dspark_cfg_.k7_protect_mask);
        const size_t base = static_cast<size_t>(b) * blk;
        h_dspark_draft_ids_[base] = input_tokens[b];
        h_dspark_draft_pos_[base] = apos + 1;
        if (h_dspark_dedup_ids_) h_dspark_dedup_ids_[b] = input_tokens[b];
        for (int j = 1; j < blk; ++j) {
            h_dspark_draft_ids_[base + j] = noise_tok;
            h_dspark_draft_pos_[base + j] = apos + 1 + j;
        }
    }
    if (h_dspark_dedup_ids_) h_dspark_dedup_ids_[B] = noise_tok;
    const bool p17f_on = dspark_cfg_.fast_p17f;

    // 2. Resolve DSpark head/rollout config & preallocate ALL scratch BEFORE any CUDA Graph capture!
    const int conf_proj_len = eff_conf_proj.valid()
        ? std::max(eff_conf_proj.rows, eff_conf_proj.cols)
        : 0;
    const bool has_legacy_conf = (out_conf != nullptr) && eff_conf_proj.valid() &&
                                 (conf_proj_len >= H) && (d_dspark_conf_ != nullptr);
    const bool has_conf = use_causal_refiner
        ? ((out_conf != nullptr) && (d_dspark_conf_ != nullptr))
        : has_legacy_conf;
    const bool body_needs_conf = (!use_causal_refiner) && has_legacy_conf;
    const int V_local = hw.rows;
    const int vocab_off = weights_->head_vocab_offset();
    if (out_conf != nullptr && !has_conf) {
        std::fill(out_conf, out_conf + static_cast<size_t>(B) * K, -1.0f);
    }

    auto* head_state = static_cast<ds41::dspark_p17f::DsparkHostState*>(h_dspark_meta_slab_);
    const CertInt8HeadView* int8_head = nullptr;
    if (env_dspark_int8_head() && hw.dtype == ds41::pack::DTYPE_BF16 && hw.cols == H) {
        int8_head = active_dspark_int8_head();
        if (!int8_head && (dspark_head_bf16_refine_ ||
                           (head_state && head_state->packed7.tiles &&
                            head_state->packed_scale == owned_dspark_int8_head_.row_scale))) {
            int8_head = &owned_dspark_int8_head_; // without its raw table
        }
        if (!int8_head) {
            std::string cert_err;
            if (ensure_cert_int8_head(&cert_err)) {
                int8_head = active_dspark_int8_head();
                invalidate_dspark_full_graphs();
            } else if (!dspark_int8_head_missing_) {
                dspark_int8_head_missing_ = true; // each draft tries again, one line is enough
                std::fprintf(stderr, "[ds41_tp4] rank=%d WARNING: no INT8 head for the drafter (%s), it uses the BF16 head: drafts are slower on every rank\n",
                             weights_->rank(), cert_err.c_str());
            }
        }
        if (int8_head && (int8_head->vocab_local != V_local || int8_head->hidden_size != H)) {
            int8_head = nullptr;
        }
    }

    const int B_chunk = dspark_draft_chunk(n_base);
    // (P0-A fix): Split `capture_trace_draft_logits` from `save_draft_logits` so
    // `DS41_TRACE_DUMP_PATH` allocates/writes `d_draft_logits_local_` WITHOUT disabling `use_gumbel_top8`!
    const bool need_draft_logits_buf = save_draft_logits || capture_trace_draft_logits;
    if (need_draft_logits_buf) {
        if (!ensure_block_verify_scratch(B * K, std::max(B * (K + 1), 2 * B * K), V_local, err_out)) {
            return false;
        }
    }
    const bool single_rank = (weights_->world_size() <= 1);
    const bool use_tp4_ring_graph =
        (!single_rank) &&
        gpu_merge_comm_ready(weights_->world_size(), static_cast<bool>(comm_.allgather_decode_bytes),
                             comm_.allgather_decode_bytes_graph_capturable) &&
        comm_.dspark_ring_graph_enabled &&
        effective_dspark_ring_graph() &&
        (d_dspark_gather_pack_ != nullptr) &&
        (d_dspark_out_all_ != nullptr);
    auto* d_pack    = static_cast<dspark_int8::DsparkStepOut*>(d_dspark_step_pack_);
    auto* d_gather  = static_cast<dspark_int8::DsparkStepOut*>(d_dspark_gather_pack_);
    auto* d_out_all = static_cast<dspark_int8::DsparkStepOut*>(d_dspark_out_all_);
    auto* h_pack    = static_cast<dspark_int8::DsparkStepOut*>(h_dspark_step_pack_);
    static_assert(sizeof(ds41::gumbel_top8::RankTop12LseCand) == 112,
                  "RankTop12LseCand must be 112 bytes (4 ranks = 448 B 1-hop Direct-MR RDMA)");
    const bool use_gumbel_top8 =
        gumbel_top8_active() &&
        !save_draft_logits &&
        (d_dspark_part_top2_ != nullptr) &&
        (d_dspark_top8_out_ != nullptr) &&
        (h_dspark_top8_out_ != nullptr) &&
        (d_sample_top_ps_ != nullptr) &&
        (h_dspark_top_ps_ != nullptr) &&
        (single_rank || use_tp4_ring_graph || static_cast<bool>(comm_.allgather_host_small));
    // Zero-extra-sync Top-16/32 sparse support extraction for BlockVerify B == 1!
    // Piggybacks onto the EXISTING single DSpark sync -> ZERO `extract_dspark_top2_for_fork` host syncs!
    const bool extract_sparse_support =
        save_draft_logits &&
        (B == 1) &&
        !use_gumbel_top8 &&
        (d_dspark_sparse_local_ != nullptr) &&
        (d_dspark_sparse_gather_ != nullptr) &&
        (h_dspark_sparse_gather_ != nullptr) &&
        (single_rank || use_tp4_ring_graph);
    auto finalize_last_draft_sparse_support = [&](int k_eff, int w_eff) {
        if (!extract_sparse_support || k_eff <= 0 || k_eff > kMaxSpecK) return;
        const auto* gathered =
            static_cast<const ds41::gumbel_top8::RankTop12LseCand*>(h_dspark_sparse_gather_);
        const double t_raw = sample_params ? static_cast<double>(sample_params[0].temperature) : 1.0;
        const double eff_t = (std::isfinite(t_raw) && t_raw > 0.0)
            ? (t_raw * ((std::isfinite(gcouple) && gcouple > 0.0) ? gcouple : 1.0))
            : 1.0;
        const double inv_tq = 1.0 / eff_t;
        for (int j = 0; j < k_eff; ++j) {
            DraftSparseSupportRow row{};
            struct Cand { float v; int32_t id; };
            Cand pool[kWorldSize * ds41::gumbel_top8::kAsymMaxRankCands];
            int n_pool = 0;
            double r_lse[kWorldSize + 1];
            double max_r_lse = -1e300;
            int n_rlse = 0;

            for (int r = 0; r < w_eff; ++r) {
                const auto& rec = gathered[static_cast<size_t>(r) * static_cast<size_t>(k_eff) + j];
                for (int c = 0; c < ds41::gumbel_top8::kAsymMaxRankCands; ++c) {
                    const int32_t cid = rec.id[c];
                    const float cv = rec.v[c];
                    if (cid < 0 || !std::isfinite(cv)) continue;
                    bool dup = false;
                    for (int u = 0; u < n_pool; ++u) {
                        if (pool[u].id == cid) {
                            if (cv > pool[u].v) pool[u].v = cv;
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) pool[n_pool++] = {cv, cid};
                }
                if (std::isfinite(rec.res_lse) && rec.res_lse > -1e30f) {
                    double rl = static_cast<double>(rec.res_lse);
                    const double src_it = (std::isfinite(rec.inv_t_used) && rec.inv_t_used > 0.0f)
                        ? static_cast<double>(rec.inv_t_used) : 1.0;
                    if (src_it != inv_tq && std::isfinite(rec.res_max) && rec.res_max > -1e30f) {
                        const double rm = static_cast<double>(rec.res_max);
                        rl = rm * (inv_tq - src_it) + rl;
                    }
                    r_lse[n_rlse++] = rl;
                    if (rl > max_r_lse) max_r_lse = rl;
                }
            }
            std::sort(pool, pool + n_pool, [](const Cand& a, const Cand& b) noexcept {
                if (a.v != b.v) return a.v > b.v;
                return a.id < b.id;
            });
            const int take = std::min<int>(n_pool, ds41::ot_fork::kSparseMaxL);
            row.num_cands = take;
            for (int i = 0; i < take; ++i) {
                row.tok_id[i] = pool[i].id;
                row.logit[i]  = pool[i].v;
            }
            // Fold any overflow candidates beyond kSparseMaxL into tail_lse
            double extra_max = -1e300;
            double extra_sum = 0.0;
            for (int i = take; i < n_pool; ++i) {
                const double x = static_cast<double>(pool[i].v) * inv_tq;
                if (extra_sum <= 0.0 || x > extra_max) {
                    const double d = extra_max - x;
                    extra_sum = (extra_sum > 0.0 && d > -745.0 ? extra_sum * std::exp(d) : 0.0) + 1.0;
                    extra_max = x;
                } else {
                    const double d = x - extra_max;
                    if (d > -745.0) extra_sum += std::exp(d);
                }
            }
            if (extra_sum > 0.0) {
                const double ex_lse = extra_max + std::log(extra_sum);
                r_lse[n_rlse++] = ex_lse;
                if (ex_lse > max_r_lse) max_r_lse = ex_lse;
            }
            double tail_lse = -1e300;
            if (n_rlse > 0 && max_r_lse > -1e290) {
                double tsum = 0.0;
                for (int i = 0; i < n_rlse; ++i) {
                    const double d = r_lse[i] - max_r_lse;
                    if (d > -745.0) tsum += std::exp(d);
                }
                if (tsum > 0.0) tail_lse = max_r_lse + std::log(tsum);
            }
            if (take > 0) {
                double m_full = static_cast<double>(row.logit[0]) * inv_tq;
                if (tail_lse > m_full) m_full = tail_lse;
                double z_sum = 0.0;
                for (int i = 0; i < take; ++i) {
                    const double dx = static_cast<double>(row.logit[i]) * inv_tq - m_full;
                    if (dx > -745.0) z_sum += std::exp(dx);
                }
                if (tail_lse > -1e290) {
                    const double dt = tail_lse - m_full;
                    if (dt > -745.0) z_sum += std::exp(dt);
                }
                const double full_lse = (z_sum > 0.0) ? (m_full + std::log(z_sum)) : m_full;
                double p_sum = 0.0;
                double ent = 0.0;
                for (int i = 0; i < take; ++i) {
                    const double lp = static_cast<double>(row.logit[i]) * inv_tq - full_lse;
                    const double pi = (lp > -745.0) ? std::exp(lp) : 0.0;
                    if (i == 0) row.p_top1 = pi;
                    else if (i == 1) row.p_top2 = pi;
                    else if (i == 2) row.p_top3 = pi;
                    p_sum += pi;
                    if (pi > 1e-15) ent -= pi * lp;
                }
                const double p_tail = std::max(0.0, 1.0 - p_sum);
                if (p_tail > 1e-12) ent -= p_tail * std::log(p_tail);
                row.entropy_q = std::max(0.0, ent);
            }
            last_draft_sparse_rows_[j] = row;
        }
        last_draft_sparse_K_     = k_eff;
        last_draft_sparse_valid_ = true;
    };
    const int asym_k_local = ds41::gumbel_top8::asym_rank_k_local(weights_->rank(), weights_->world_size());
    const int hybrid_k_race = gumbel_top8_cfg_.hybrid_toprace
        ? ds41::p23b::hybrid_rank_k_race(weights_->rank(), weights_->world_size())
        : 0;
    auto* d_part_top12   = static_cast<ds41::gumbel_top8::RankTop12LseCand*>(d_dspark_part_top2_);
    auto* d_top12_local  = static_cast<ds41::gumbel_top8::RankTop12LseCand*>(d_dspark_step_pack_);
    auto* d_top12_gather = static_cast<ds41::gumbel_top8::RankTop12LseCand*>(d_dspark_gather_pack_);
    auto* d_top8_out     = static_cast<ds41::gumbel_top8::DsparkTop8Out*>(d_dspark_top8_out_);
    auto* h_top8_out     = static_cast<ds41::gumbel_top8::DsparkTop8Out*>(h_dspark_top8_out_);
    auto* h_top12_local  = static_cast<ds41::gumbel_top8::RankTop12LseCand*>(h_dspark_step_pack_);
    const int n_ctas = (V_local >= 4096) ? std::min(64, std::max(1, sm_count_)) : std::max(1, (V_local + 255) / 256);

    // Restore once for a raw-only consumer, before any capture. Retire graphs
    // referring to the old allocation before freeing it. Behind the g16 target head both forms stay,
    // as they do next to the INT8 table of the pack.
    auto ensure_raw_proposal = [&]() {
        if (int8_head->w_int8) return true;
        if (!ensure_cert_int8_head(err_out)) return false;
        if (lmhead_g16_enabled_) return true;
        // With DS41_DSPARK_WAIT_L2PF the body graphs refer to it too.
        if (dspark_wait_l2pf_) invalidate_dspark_body_graphs();
        else invalidate_dspark_full_graphs();
        head_state->release_packed7();
        return true;
    };

    // Optional per-group-32 symmetric INT4 proposal head across ALL M >= 1 (`C1–C16`)!
    dspark_int8::DsparkInt4HeadView int4_head{};
    if (int8_head && env_dspark_int4_head()) {
        if (!ensure_raw_proposal()) return false;
        std::string i4_err;
        if (ensure_dspark_int4_head(&i4_err) &&
            dspark_int4_v_local_ == V_local && dspark_int4_hidden_ == H) {
            int4_head.w_int4      = d_dspark_int4_w_;
            int4_head.group_amax  = d_dspark_int4_amax_;
            int4_head.row_scale   = d_dspark_int4_rscale_;
            int4_head.vocab_local = dspark_int4_v_local_;
            int4_head.hidden_size = dspark_int4_hidden_;
        }
    }

    // Optional L2-resident Rank-256 INT8 SVD proposal head (`DS41_DSPARK_SVD_HEAD=1`)
    const dspark_svd::DsparkSvdHeadView* svd_head = nullptr;
    int svd_rescore_k = 0;
    if (dspark_svd::env_dspark_svd_head_enabled() && weights_->has_dspark_svd_head()) {
        const auto& sh = weights_->dspark_svd_head();
        if (sh.vocab_local == V_local && sh.hidden_size == H) {
            const int req_rk = dspark_svd::env_dspark_svd_rescore_k();
            std::string svd_err;
            const int need_rows = std::max(std::min(B, B_chunk) * n_base, logits_buf_rows_);
            if (ensure_dspark_svd_scratch(need_rows, sh.rank_svd, req_rk, &svd_err)) {
                svd_head = &sh;
                svd_rescore_k = req_rk;
            }
        }
    }

    const bool p19c_path_ok = (B <= B_chunk) && (single_rank || use_tp4_ring_graph);
    const bool p19c_5x4_eff =
        p19c_path_ok && (!use_causal_refiner) && (!use_gumbel_top8) && has_markov &&
        p19c_5x4_active_ && (d_p19c_tables_ != nullptr) && (B <= p19c_slots_cap_);
    const bool p19c_online_eff = p19c_5x4_eff && p19c_online_moments_ && save_draft_logits;
    const bool p19c_qmix_eff =
        p19c_path_ok && (!use_causal_refiner) && (!use_gumbel_top8) && has_markov && save_draft_logits &&
        p19c_qmix_all_depths_ && (d_p19c_suffix_tbls_ != nullptr) && (B <= p19c_slots_cap_);
    if (p19c_5x4_eff || p19c_qmix_eff) {
        if (!ensure_p19c_draft_scratch(B, B * K, V_local, p19c_online_eff, err_out)) {
            return false;
        }
    }
    p19c_last_step_valid_ = false;

    const bool use_dev_scales = (!use_causal_refiner) && (!p19c_5x4_eff) && proposal_scales_dynamic_ && (d_proposal_scales_ != nullptr);
    const float dspark_base_scale = use_dev_scales ? proposal_base_scale_ : env_dspark_base_scale();
    const float dspark_mk_scale   = use_dev_scales ? proposal_mk_scale_   : env_dspark_mk_scale();
    const bool use_fused_markov_argmax_eff = use_fused_markov_argmax && !use_dev_scales;
    const bool will_use_p15d_body = dspark_body_dedups_embed(B, blk);
    dspark_conf_x_pre_ptr_ = (will_use_p15d_body && body_needs_conf) ? d_o_local_ : d_h4_b_;
    // Note: Disable in-place d_logits_local_ HFD add when CausalRefiner K<=8 shares base_logits[0..4]!
    const bool p25b_hfd_masked =
        p25b_hfd_gate_active_ && p25b_hfd_any_allowed_ && !p25b_hfd_all_allowed_ &&
        (d_p25b_hfd_slot_ids_ != nullptr) && (B <= p25b_slots_cap_);
    const bool p25b_hfd_allowed_batch =
        (!p25b_hfd_gate_active_) || p25b_hfd_any_allowed_;
    const bool hfd_active =
        !c1_pipe::bypass_hfd(pipe != nullptr, B, save_draft_logits, use_gumbel_top8) &&
        (!use_causal_refiner) &&
        p25b_hfd_allowed_batch &&
        hfd_enabled() &&
        (d_hfd_keys_ != nullptr) &&
        (d_hfd_keys_step_ != nullptr) &&
        (B * K <= hfd_keys_rows_cap_) &&
        (V_local == hfd_bank_->view().V_local);
    const bool p25b_oco_scale_eff =
        (!use_causal_refiner) && (!p19c_5x4_eff) && (!use_dev_scales) &&
        p25b_oco_scale_active_ && (d_p25b_oco_inv_tau_ != nullptr) &&
        (d_p25b_eff_cB_ != nullptr) && (d_p25b_eff_cM_ != nullptr) &&
        (B <= p25b_slots_cap_);
    const bool p25b_sp_eff =
        (!use_causal_refiner) && (!p19c_qmix_eff) &&
        p25b_sp_active_ && (d_p25b_sp_tbls_ != nullptr) &&
        (d_p25b_sp_ctx_ != nullptr) && (d_p25b_sp_ctx_len_ != nullptr) &&
        (B <= p25b_slots_cap_);
    const bool b2_active = use_gumbel_top8 && !use_causal_refiner && b2_adapter_active();
    // In multi-rank TP4, collective-affecting adapter eligibility must use the rank-independent
    // global identity check (ignoring rank-local U zeros) so paired rollout & 1-AG never diverge.
    const bool res16_noop_eff = (weights_->world_size() > 1)
        ? res16_adapter_.is_global_identity_noop()
        : res16_adapter_.is_identity_noop();
    const bool res16_active =
        (!use_causal_refiner) &&
        res16_adapter_.valid() &&
        (!res16_noop_eff) &&
        (res16_adapter_.vocab_local == V_local) &&
        (res16_adapter_.hidden_size == H) &&
        res16_scratch_.valid_for(std::max(std::min(B, B_chunk) * n_base, 1));
    const bool res16_v2_scales = res16_active && res16_adapter_.is_v2 && res16_adapter_.has_nonunit_scales;
    const bool res16_fuse_in_head =
        res16_active &&
        (!res16_adapter_.is_v2) &&
        (!res16_adapter_.has_post_head_cond) &&
        (svd_head == nullptr) &&
        (!int4_head.valid()) &&
        (int8_head != nullptr && !int8_head->split_nibble) &&
        (!use_dev_scales) &&
        (dspark_base_scale == 1.0f);
    const bool packed7_ready = int8_head && head_state && head_state->packed7.tiles &&
        head_state->packed_scale == int8_head->row_scale && !svd_head && !int4_head.valid() &&
        ds41::p37d::env_dspark_head_packed7();
    const bool bf16_refine = dspark_head_bf16_refine_ && int8_head == &owned_dspark_int8_head_ && !svd_head &&
        !int4_head.valid();
    // DS41_DSPARK_HEAD_G16: 4-bit scan plus exact refinement from head.weight or Packed7, for batches of up to 56 rows.
    // Never for exact Token/Block verification (save_draft_logits), whose acceptance reads the proposal logits.
    const bool use_g16_head = dspark_head_g16_ && (bf16_refine || packed7_ready) && !int8_head->split_nibble && !res16_fuse_in_head &&
        ds41::dspark_g16::use_for_draft(std::min(B, B_chunk) * n_base, V_local, H, save_draft_logits);
    const bool use_packed7 = !use_g16_head && packed7_ready &&
        ds41::p37d::can_launch_packed7(std::min(B, B_chunk) * n_base, V_local, H,
                                        int8_head->split_nibble, res16_fuse_in_head);
    if (int8_head && !use_packed7 && !use_g16_head && !ensure_raw_proposal()) return false;
    const bool res16_fuse_in_markov = res16_active && !res16_fuse_in_head;
    const bool res16_rank16_fused_ok = (!res16_fuse_in_markov) || (res16_adapter_.rank == ds41::res16::kRank);
    const bool use_fused_markov_argmax_eff_r16 = use_fused_markov_argmax_eff && res16_rank16_fused_ok;
    const __nv_bfloat16* res16_mk_embed_ptr =
        (has_markov && eff_mk_embed.dtype == ds41::pack::DTYPE_BF16)
            ? static_cast<const __nv_bfloat16*>(eff_mk_embed.data)
            : nullptr;
    const int res16_mk_embed_rows = res16_mk_embed_ptr ? eff_mk_embed.rows : 0;
    const uint16_t* hfd_mk_u16 =
        (has_markov && eff_mk_embed.dtype == ds41::pack::DTYPE_BF16)
            ? reinterpret_cast<const uint16_t*>(eff_mk_embed.data)
            : nullptr;
    const int32_t hfd_mk_rows = hfd_mk_u16 ? eff_mk_embed.rows : 0;
    const int32_t hfd_mk_dim  = hfd_mk_u16 ? D_mk : 0;

    auto launch_hfd_step = [&](const __nv_bfloat16* d_head_in, int b0, int bc, int j) {
        if (!hfd_active) return;
        const auto& hview = hfd_bank_->view();
        const auto* hx_u16 = reinterpret_cast<const uint16_t*>(d_head_in);
        if (hview.rank <= ds41::hfd::kRankLow) {
            rt_hfd_compute_keys_strided_kernel<ds41::hfd::kRankLow><<<bc, 32, 0, stream_>>>(
                d_dspark_prev_toks_, hfd_mk_u16, hfd_mk_rows, hfd_mk_dim,
                hx_u16, H, d_hfd_keys_step_, d_hfd_keys_, hfd_keys_rows_cap_, b0, bc, K, j);
        } else {
            rt_hfd_compute_keys_strided_kernel<ds41::hfd::kRankHigh><<<bc, 32, 0, stream_>>>(
                d_dspark_prev_toks_, hfd_mk_u16, hfd_mk_rows, hfd_mk_dim,
                hx_u16, H, d_hfd_keys_step_, d_hfd_keys_, hfd_keys_rows_cap_, b0, bc, K, j);
        }
        const int32_t* hfd_sids = p25b_hfd_masked
            ? (d_p25b_hfd_slot_ids_ + b0)
            : (d_dspark_slot_ids_ + b0);
        (void)ds41::hfd::launch_hfd_add_logits_batched(
            hview, hfd_sids, d_hfd_keys_step_, d_logits_local_,
            bc, K, j, hfd_cfg_, stream_);
    };

    auto launch_p25b_sp_step = [&](int b0, int bc, int j, const float* eff_bscale_vec, float eff_bscale_scalar) {
        if (!p25b_sp_eff) return;
        const int tpb = std::min(256, std::max(1, bc));
        const int g   = (bc + tpb - 1) / tpb;
        rt_p25b_sam_soft_prior_apply_kernel<<<g, tpb, 0, stream_>>>(
            d_p25b_sp_tbls_ + b0, d_p25b_sp_ctx_, d_p25b_sp_ctx_len_,
            d_dspark_prev_toks_, d_logits_local_, eff_bscale_vec, eff_bscale_scalar,
            bc, K, j, V_local, vocab_off);
    };

    auto resolve_p25b_step_scales = [&](
        int b0, int bc, const float* r16_cB_in, const float* r16_cM_in,
        const float*& out_cB, const float*& out_cM, float& out_bs_scalar, float& out_ms_scalar
    ) {
        if (p25b_oco_scale_eff) {
            if (r16_cB_in != nullptr || r16_cM_in != nullptr ||
                dspark_base_scale != 1.0f || dspark_mk_scale != 1.0f) {
                const int tpb = std::min(256, std::max(1, bc));
                const int g   = (bc + tpb - 1) / tpb;
                rt_p25b_combine_scales_kernel<<<g, tpb, 0, stream_>>>(
                    r16_cB_in, r16_cM_in, d_p25b_oco_inv_tau_ + b0,
                    dspark_base_scale, dspark_mk_scale,
                    d_p25b_eff_cB_, d_p25b_eff_cM_, bc);
                out_cB        = d_p25b_eff_cB_;
                out_cM        = d_p25b_eff_cM_;
            } else {
                out_cB        = d_p25b_oco_inv_tau_ + b0;
                out_cM        = d_p25b_oco_inv_tau_ + b0;
            }
            out_bs_scalar = 1.0f;
            out_ms_scalar = 1.0f;
        } else {
            out_cB        = r16_cB_in;
            out_cM        = r16_cM_in;
            out_bs_scalar = (r16_cB_in != nullptr) ? 1.0f : dspark_base_scale;
            out_ms_scalar = (r16_cM_in != nullptr) ? 1.0f : dspark_mk_scale;
        }
    };

    // Queued graphs publish to their sequence-tagged slot. Only the CPU
    // prefetch thread may write the next mailbox after verification.
    const auto* queued_publication = queueing
        ? &static_cast<c1_pipe::Device*>(d_dspark_meta_slab_)->publication : nullptr;
    const bool stream_mb_publish = !queueing &&
        (d_dspark_stream_mb_ != nullptr) &&
        ds41::engram_dpf::engram_draft_prefetch_enabled_from_env() &&
        (B <= ds41::engram_dpf::kMaxDraftBatch) && (B <= B_chunk) &&
        (K <= ds41::engram_dpf::kMaxDraftDepth);

    // Ensure MXFP4 DSpark dense weights, L2-resident INT8 Markov-256 head, and optional
    // 1-AllGather shortlist scratch are ready before CUDA Graph capture.
    const bool p20a_dense_fp4_want = dspark_cfg_.dense_fp4;
    // Multi-rank TP4 (and A1/M3 PDL) freeze dense-FP4 readiness at StartupAgreement so a post-boot
    // lazy allocation retry cannot diverge FP4 vs FP8 fallback across ranks.
    if (p20a_dense_fp4_want && !dspark_dense_fp4_ready_ && !dspark_moe_m3_pdl_requested() &&
        !a1_prologue_commit_fix_ && weights_->world_size() == 1) {
        std::string p20a_err;
        (void)ensure_dspark_dense_fp4(&p20a_err);
    }
    const bool p20a_dense_fp4_eff = p20a_dense_fp4_want && dspark_dense_fp4_ready_;
    const bool p20a_direct_mr_eff = dspark_cfg_.direct_mr;

    const int8_t* mk_i8_w  = nullptr;
    const float*  mk_i8_sc = nullptr;
    const bool want_mk_i8 = ds41::dspark_diet_p20a::should_use_dspark_mk_int8(
        save_draft_logits, p19c_online_eff, effective_dspark_mk_int8_tristate());
    if (use_fused_markov_argmax && want_mk_i8) {
        if (d_dspark_mk_i8_w_ != nullptr && d_dspark_mk_i8_sc_ != nullptr &&
            dspark_mk_i8_v_local_ == V_local && dspark_mk_i8_d_mk_ == D_mk) {
            mk_i8_w  = d_dspark_mk_i8_w_;
            mk_i8_sc = d_dspark_mk_i8_sc_;
        } else if (weights_->world_size() == 1) {
            std::string mk_i8_err;
            if (ensure_dspark_mk_int8_head(eff_mk_head, V_local, vocab_off, &mk_i8_err) &&
                dspark_mk_i8_v_local_ == V_local && dspark_mk_i8_d_mk_ == D_mk) {
                mk_i8_w  = d_dspark_mk_i8_w_;
                mk_i8_sc = d_dspark_mk_i8_sc_;
            }
        }
    }
    const bool use_mk_shortlist_1ag =
        dspark_mk_shortlist_1ag_ready_ && (dspark_sl_cap_k_ >= K) &&
        (mk_i8_w != nullptr) && (!has_conf) && (!res16_active) && (!capture_trace_draft_logits) &&
        (!p25b_oco_scale_eff) && (!p25b_sp_eff) &&
        ds41::dspark_diet_p20a::can_use_dspark_mk_shortlist_1ag(
            true,
            save_draft_logits, use_gumbel_top8, use_causal_refiner,
            (p19c_5x4_eff || p19c_qmix_eff), hfd_active,
            use_fused_markov_argmax_eff_r16, use_tp4_ring_graph,
            gcouple, B, K, D_mk, V_local);
    const bool use_gumbel_1ag = ds41::gumbel_1ag::eligible(
        gumbel_1ag_ready_ && mk_i8_w && mk_i8_sc && dspark_sl_cap_k_ >= K,
        use_gumbel_top8, need_draft_logits_buf, use_tp4_ring_graph, use_fused_markov_argmax_eff_r16,
        use_causal_refiner, hfd_active || p25b_oco_scale_eff || p25b_sp_eff,
        res16_active, gumbel_top8_cfg_.hybrid_toprace, B, K, D_mk, V_local);
    // Single-Graph 0-Sync Full DSpark Draft (`3L body + proposal head + ALL K Markov/argmax
    // + TP4 1-CTA ring allgather_decode_bytes + reduce4_argmax` captured in ONE single CUDA Graph!).
    // Active for single-chunk (`B <= B_chunk`) whenever `single_rank` (with `DS41_DSPARK_RING_GRAPH=1`)
    // OR TP4 Direct-MR Ring (`use_tp4_ring_graph == true`).
    const bool use_full_single_graph_path =
        (B <= B_chunk) &&
        (use_tp4_ring_graph || (single_rank && effective_dspark_ring_graph()));
    // DS41_DRAFT_VOCAB: head and Markov scan over the kept rows only. Their scores and candidates count these rows; the
    // final pack writes token ids again, so everything behind it is the same.
    const bool small_packed = draft_vocab_packed_.valid(); // else the kept rows are the first ones of the 4-bit plane
    const bool small_head = small_packed ? packed7_ready && !use_g16_head && !int8_head->split_nibble : use_g16_head && bf16_refine;
    const bool small_vocab = use_full_single_graph_path && small_head && use_gumbel_top8 && p17f_on &&
        use_fused_markov_argmax_eff_r16 && mk_i8_w != nullptr && mk_i8_w == d_dspark_mk_i8_w_ && hybrid_k_race == 0 &&
        !need_draft_logits_buf && !use_causal_refiner && !use_mk_shortlist_1ag && !use_gumbel_1ag &&
        !res16_active && !hfd_active && !p25b_sp_eff &&
        draft_vocab_small(slot_ids, input_tokens, anchor_positions, sample_params, B);
    if (small_vocab) {
        mk_i8_w  = draft_vocab_.mk_w;
        mk_i8_sc = draft_vocab_.mk_sc;
    }
    const int V_draft   = small_vocab ? draft_vocab_.rows : V_local;
    last_draft_vocab_rows_ = V_draft;
    count_draft_vocab(small_vocab);
    const int draft_off = small_vocab ? 0 : vocab_off; // the partial records count from 0, see RowMap
    const ds41::dspark_p17f::RowMap draft_rows{draft_vocab_row_ids(), vocab_off};
    const bool mtp2_prune_active =
        will_use_p15d_body && dspark_cfg_.mtp2_demand_prune &&
        (dsp.num_layers >= 2) && (n_base > 0 && n_base < blk) &&
        (d_dspark_seed_pos_ != nullptr);
    const int conf_stride_blk = mtp2_prune_active ? n_base : blk;
    dspark_x_stride_ = conf_stride_blk;
    DsparkMtp2DemandGuard mtp2_demand_guard(mtp2_prune_active ? n_base : 0);
    const uint8_t p20a_flags = static_cast<uint8_t>(
        ((mk_i8_w != nullptr) ? 1u : 0u) |
        ((use_mk_shortlist_1ag || use_gumbel_1ag) ? 2u : 0u) |
        (p20a_dense_fp4_eff ? 4u : 0u) |
        (p20a_direct_mr_eff ? 8u : 0u) |
        (p25b_oco_scale_eff ? 16u : 0u) |
        (p25b_sp_eff ? 32u : 0u) |
        (p25b_hfd_masked ? 64u : 0u) |
        (mtp2_prune_active ? 128u : 0u));

    const uint8_t kflags = static_cast<uint8_t>(
        (dspark_cfg_.tc_decode_gemv ? 1u : 0u) |
        (wide_sh_enabled_ ? 2u : 0u) |
        (will_use_p15d_body ? 4u : 0u) |
        (use_dev_scales ? 8u : 0u) |
        (hfd_active ? 16u : 0u) |
        (use_causal_refiner ? 32u : 0u) |
        ((use_causal_refiner && causal_refiner_w_.use_int8) ? 64u : 0u) |
        (stream_mb_publish ? 128u : 0u));
    const bool dspark_graph_allowed =
        cuda_graph_enabled_ &&
        effective_dspark_graph() &&
        ((weights_->world_size() == 1) ||
         (comm_.is_graph_capturable &&
          (comm_.graph_max_allreduce_elems == 0u ||
           static_cast<size_t>(M_d) * H <= comm_.graph_max_allreduce_elems)));

    // Two histories share one projection, one Markov weight scan and one
    // (wider) gather per position. Keep the collective shape independent
    // of graph cache hits, local INT8/INT4 head layouts, and RES16 fusion paths.
    // Only sampled B=1 (temperature > 0) produces Gumbel posteriors that can
    // consume Y-tree continuation rows; greedy B=1 skips the unused second history
    // (sample_params[0].temperature is broadcast identically across all ranks, and
    // DsparkFullGraphKey::p17f_fast bit 2 separates y_count == 0 vs y_count > 0).
    const bool has_sampled = (sample_params != nullptr) &&
        ds41::ytree_p28a::ingraph_ycont_needed_for_temp(sample_params[0].temperature);
    const bool paired_rollout = has_sampled && gumbel_top8_cfg_.ingraph_ycont && B == 1 && K >= 2 &&
        cfg_.max_slots >= 2 && p17f_on && dspark_graph_allowed && use_gumbel_top8 &&
        (use_tp4_ring_graph || (single_rank && effective_dspark_ring_graph())) &&
        has_markov && D_mk == 256 && use_fused_markov_argmax_eff_r16 && !use_causal_refiner &&
        !need_draft_logits_buf && !res16_active && !use_mk_shortlist_1ag && !use_gumbel_1ag &&
        !hfd_active && !p25b_sp_eff;
    const int y_count = paired_rollout ? std::min<int>(K - 1, gumbel_top8_cfg_.ingraph_ycont) : 0;

    auto launch_proposal_int8 = [&](const __nv_bfloat16* input, int rows) {
        if (small_vocab && small_packed) return dvoc::launch_head(draft_vocab_, draft_vocab_packed_, input, d_logits_local_, rows, H, stream_);
        if (use_g16_head) {
            g16d::Head h;
            const auto& plane = weights_->lmhead_g16();
            h.coarse    = plane.coarse;
            h.packed    = head_state->packed7;
            h.bf16      = bf16_refine ? static_cast<const __nv_bfloat16*>(hw.data) : nullptr;
            h.vocab_local = V_draft;
            (small_vocab ? h.row_ids : h.plane_order) = plane.row_ids;
            h.row_scale = small_vocab ? draft_vocab_.row_scale : int8_head->row_scale;
            h.cand      = d_dspark_g16_cand_;
            h.sms       = sm_count_;
            return g16d::launch(h, input, d_logits_local_, rows, stream_) == cudaSuccess;
        }
        if (use_packed7) {
            return dspark_int8::launch_head_5120<7>(input, nullptr, int8_head->row_scale,
                d_logits_local_, rows, V_local, stream_, head_state->packed7);
        }
        return dspark_int8::launch_dspark_int8_head(
            input, int8_head->w_int8, int8_head->row_scale, d_logits_local_, rows, V_local, H, stream_,
            res16_fuse_in_head ? res16_adapter_.d_u_rank : nullptr,
            res16_fuse_in_head ? res16_scratch_.d_h      : nullptr,
            res16_fuse_in_head ? res16_scratch_.d_lam    : nullptr);
    };

    // Helper executing proposal head + K-step zero-sync GPU rollout for one chunk [b0, b0 + bc)
    // (100% CUDA-Graph-capturable for BOTH single-rank AND TP4 Direct-MR Ring!).
    auto run_chunk_head_and_rollout = [&](int b0, int bc, bool tp4_ring_mode, std::string* step_err) -> bool {
        const int rows_head = bc * n_base;
        float* d_draft_out_chunk = need_draft_logits_buf
            ? (d_draft_logits_local_ + static_cast<size_t>(b0 * K) * static_cast<size_t>(V_local))
            : nullptr;

        stamp(2);
        // Gather `bc * n_base` hidden rows (zero-copy when `blk == n_base` or `mtp2_prune_active`!) and compute base_logits in ONE pass!
        const __nv_bfloat16* d_head_in = nullptr;
        if (blk == n_base || mtp2_prune_active || B == 1) {
            d_head_in = d_x_norm_ + static_cast<size_t>(b0 * n_base) * H;
        } else {
            rt_dspark_gather_bk_hidden_kernel<<<dim3((H + 255) / 256, rows_head), 256, 0, stream_>>>(
                d_x_norm_, d_dspark_head_x_, b0, bc, blk, n_base, H);
            d_head_in = d_dspark_head_x_;
        }
        if (b2_active) {
            ds41::b2::project<><<<dim3(ds41::b2::C, rows_head), 256, 0, stream_>>>(
                d_b2_weights_, d_head_in, d_b2_ctx_);
        }
        if (res16_active) {
            ds41::res16::launch_res16_project_ctx(
                res16_adapter_, res16_scratch_, d_head_in, rows_head, stream_);
            if (res16_fuse_in_head) {
                ds41::res16::launch_res16_mlp_all_rows(
                    res16_adapter_, res16_scratch_, rows_head, n_base, stream_);
            }
        }
        bool used_fast_head = false;
        if (svd_head) {
            used_fast_head = dspark_svd::launch_dspark_svd_head(
                d_head_in, *svd_head, dspark_svd_scratch_, d_logits_local_,
                rows_head, V_local, H, svd_rescore_k,
                int8_head ? int8_head->w_int8 : nullptr,
                int8_head ? int8_head->row_scale : nullptr,
                (hw.dtype == ds41::pack::DTYPE_BF16) ? static_cast<const __nv_bfloat16*>(hw.data) : nullptr,
                stream_,
                (int8_head && int8_head->split_nibble));
        }
        if (!used_fast_head && int4_head.valid()) {
            used_fast_head = dspark_int8::launch_dspark_int4_head(
                d_head_in, int4_head, d_logits_local_, rows_head, V_local, H, stream_);
        }
        if (!used_fast_head && int8_head) {
            if (int8_head->split_nibble) {
                ds41::cert_p17c::cuda::p17c_cert_split_wide_yhat_kernel<<<dim3((V_local + 63) / 64, (rows_head + 15) / 16), 256, 0, stream_>>>(
                    d_head_in, int8_head->hi4_plane(), int8_head->lo4_plane(),
                    int8_head->row_scale, d_logits_local_, rows_head, V_local, H);
                used_fast_head = true;
            } else {
                used_fast_head = launch_proposal_int8(d_head_in, rows_head);
                if ((use_packed7 || use_g16_head) && !used_fast_head) {
                    if (step_err) *step_err = use_g16_head ? "Invalid DSpark g16 head launch" : "Invalid DSpark packed7 launch";
                    return false;
                }
            }
        }
        if (!used_fast_head) {
            launch_linear_dense<false, 0>(
                d_head_in, hw.data, hw.dtype, d_logits_local_, rows_head, V_local, H, 1.0f, nullptr, stream_);
        }
        if (!has_markov) {
            const size_t total_l = static_cast<size_t>(rows_head) * static_cast<size_t>(V_local);
            const unsigned int g = static_cast<unsigned int>(std::min<size_t>(256u, (total_l + 255u) / 256u));
            if (use_dev_scales) {
                rt_scale_f32_inplace_devscale_kernel<<<g, 256, 0, stream_>>>(
                    d_logits_local_, total_l,
                    static_cast<const ds41::spec_fork::DeviceProposalScales*>(d_proposal_scales_));
            } else if (dspark_base_scale != 1.0f) {
                rt_scale_f32_inplace_kernel<<<g, 256, 0, stream_>>>(d_logits_local_, total_l, dspark_base_scale);
            }
        }

        if (use_causal_refiner) {
            ds41::causal_refiner::launch_precompute_ctx(
                causal_refiner_w_, causal_refiner_scratch_, d_head_in, bc, stream_);
        }

        stamp(3);
        // Batched causal raw-entropy H(B_v) -> 5x4 (c_B, c_M)[j][H] + BF16 B_v snapshot
        // (1 single batched pass + 1 tiny 120 B AllGather BEFORE the j = 0..K-1 loop!)
        __nv_bfloat16* d_p19c_base_b_chunk = p19c_online_eff
            ? (d_p19c_base_b_ + static_cast<size_t>(b0 * K) * static_cast<size_t>(V_local))
            : nullptr;
        __nv_bfloat16* d_p19c_mk_m_chunk = p19c_online_eff
            ? (d_p19c_mk_m_ + static_cast<size_t>(b0 * K) * static_cast<size_t>(V_local))
            : nullptr;
        if (p19c_5x4_eff) {
            dspark_int8::dspark_p19c_base_entropy_kernel<><<<bc * K, 256, 0, stream_>>>(
                d_logits_local_, d_sample_temps_, gcouple,
                d_p19c_ent_local_, d_p19c_base_b_chunk, bc, K, V_local);
            const auto* d_ent_src = d_p19c_ent_local_;
            if (tp4_ring_mode) {
                const size_t ent_bytes = static_cast<size_t>(bc * K) * sizeof(ds41::propcal_p19c::ShardEntropyStats);
                if (!comm_.allgather_decode_bytes(d_p19c_ent_local_, d_p19c_ent_all_, ent_bytes, stream_)) {
                    if (step_err) *step_err = "TP4 allgather_decode_bytes failed during Pass 19C base entropy";
                    return false;
                }
                d_ent_src = d_p19c_ent_all_;
            }
            dspark_int8::dspark_p19c_entropy_merge_and_scales_kernel<><<<bc * K, 1, 0, stream_>>>(
                d_ent_src, d_p19c_tables_ + b0, d_sample_temps_,
                d_p19c_h_buckets_, d_p19c_row_cB_, d_p19c_row_cM_,
                bc, K, tp4_ring_mode ? weights_->world_size() : 1);
        }
        if (p19c_qmix_eff) {
            dspark_int8::dspark_p19c_init_ctx_kernel<><<<1, bc, 0, stream_>>>(
                d_p19c_suffix_tbls_ + b0, d_p19c_ctx_, d_p19c_ctx_len_, bc);
        }
        if (p25b_sp_eff) {
            const int tpb = std::min(256, std::max(1, bc));
            const int g   = (bc + tpb - 1) / tpb;
            rt_p25b_sam_soft_prior_init_ctx_kernel<<<g, tpb, 0, stream_>>>(
                d_p25b_sp_tbls_ + b0, d_p25b_sp_ctx_, d_p25b_sp_ctx_len_, bc);
        }

        const size_t step_bytes       = static_cast<size_t>(bc) * sizeof(dspark_int8::DsparkStepOut);
        const size_t p19c_pkt_bytes   = static_cast<size_t>(bc) * sizeof(ds41::propcal_p19c::DsparkP19cGatherPkt);
        auto* d_p19c_pkt_local        = dspark_int8::p19c_local_packets(tp4_ring_mode, d_dspark_step_pack_, d_dspark_gather_pack_);
        auto* d_p19c_pkt_gather       = static_cast<ds41::propcal_p19c::DsparkP19cGatherPkt*>(d_dspark_gather_pack_);
        static_assert(sizeof(ds41::propcal_p19c::DsparkP19cGatherPkt) <= sizeof(ds41::gumbel_top8::RankTop12LseCand),
                      "DsparkP19cGatherPkt must fit inside existing step_pack/gather_pack buffers");

        if (use_gumbel_1ag) {
            namespace sl = ds41::gumbel_1ag;
            sl::launch_shortlist(d_logits_local_, static_cast<uint64_t*>(d_dspark_sl_gather_), mk_i8_w, mk_i8_sc,
                                 static_cast<sl::ShortlistCandI8*>(d_dspark_sl_local_), V_local, vocab_off, K, stream_);
            if (!comm_.allgather_decode_bytes(d_dspark_sl_local_, d_dspark_sl_gather_, sl::rank_bytes(K, V_local), stream_)) {
                if (step_err) *step_err = "Shared-Gumbel shortlist AllGather failed";
                return false;
            }
        }

        // 1-AllGather Top-128 Shortlist Rollout (GCOUPLE=0, B=1, TP4 Ring).
        // Replaces K=5 serial RoCE barriers with 1x Top-128 AllGather + 1x 0-barrier GPU rollout!
        if (use_mk_shortlist_1ag && b0 == 0 && bc == 1 && tp4_ring_mode) {
            auto* d_sl_loc = static_cast<ds41::dspark_diet_p20a::ShortlistCandI8*>(d_dspark_sl_local_);
            auto* d_sl_gat = static_cast<ds41::dspark_diet_p20a::ShortlistCandI8*>(d_dspark_sl_gather_);
            ds41::dspark_diet_p20a::cuda::launch_dspark_shortlist_extract_top128_i8(
                d_logits_local_, mk_i8_w, mk_i8_sc, d_sl_loc, K, V_local, vocab_off, stream_);
            const size_t sl_rank_bytes = static_cast<size_t>(K) *
                                         static_cast<size_t>(ds41::dspark_diet_p20a::kShortlistTopS) *
                                         sizeof(ds41::dspark_diet_p20a::ShortlistCandI8);
            if (!comm_.allgather_decode_bytes(d_sl_loc, d_sl_gat, sl_rank_bytes, stream_)) {
                if (step_err) *step_err = "TP4 allgather_decode_bytes failed during Pass 20A 1-AG shortlist";
                return false;
            }
            ds41::dspark_diet_p20a::cuda::launch_dspark_shortlist_1ag_rollout(
                d_sl_gat, d_dspark_prev_toks_,
                static_cast<const __nv_bfloat16*>(eff_mk_embed.data), eff_mk_embed.rows,
                d_out_all, weights_->world_size(), K, ds41::dspark_diet_p20a::kShortlistTopS,
                dspark_base_scale, dspark_mk_scale, stream_,
                stream_mb_publish ? d_dspark_stream_mb_ : nullptr);
            return check_cuda(cudaGetLastError(), "run_chunk_head_and_rollout_sl1ag", step_err);
        }

        // The shortlist path packs its Top-16 as four packets with any number of ranks.
        const int gathered_packets = use_gumbel_1ag ? ds41::kWorldSize : weights_->world_size();
        for (int j = 0; j < K; ++j) {
            const bool paired = j > 0 && j <= y_count;
            const int histories = paired ? 2 : bc;
            const int y_row = paired ? K + j - 1 : -1;
            if (j == 1 && paired) {
                rt_dspark_seed_y_kernel<<<1, 1, 0, stream_>>>(
                    d_top8_out, d_dspark_prev_toks_, d_sample_seeds_, d_sample_pos_,
                    d_sample_temps_, d_sample_top_ps_);
            }
            int32_t* dev_next_prev = (j + 1 < K && (has_markov || has_conf || hfd_active || p25b_sp_eff)) ? d_dspark_prev_toks_ : nullptr;
            const float* conf_ptr = has_conf ? d_dspark_conf_ : nullptr;
            const int local_pack_off = tp4_ring_mode ? 0 : (j * bc);
            int32_t* local_next_prev = tp4_ring_mode ? nullptr : dev_next_prev;

            if (use_gumbel_top8) {
                if (use_causal_refiner) {
                    ds41::causal_refiner::launch_step(
                        causal_refiner_w_, causal_refiner_scratch_, d_dspark_prev_toks_,
                        static_cast<const __nv_bfloat16*>(eff_mk_embed.data), eff_mk_embed.rows,
                        static_cast<const __nv_bfloat16*>(ew.data), ew.rows,
                        has_conf ? d_dspark_conf_ : nullptr,
                        bc, j, stream_);
                    const int j_base = (j < kDsparkBlockSize) ? j : (kDsparkBlockSize - 1);
                    if (p17f_on) {
                        ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                            d_logits_local_, causal_refiner_scratch_.d_trivial_idx,
                            causal_refiner_scratch_.d_q_bf16, bc,
                            static_cast<const __nv_bfloat16*>(eff_mk_head.data), eff_mk_head.rows,
                            d_sample_temps_, d_part_top12,
                            bc, K, j, V_local, vocab_off, D_mk, n_ctas, asym_k_local, stream_,
                            d_draft_out_chunk, 1.0f, causal_refiner_w_.h_logit_scale[j],
                            n_base, j_base, causal_refiner_scratch_.d_bs_scaled, nullptr, nullptr, nullptr, mk_i8_w, mk_i8_sc,
                            nullptr, d_sample_seeds_, d_sample_pos_, hybrid_k_race);
                        ds41::dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(
                            d_part_top12, d_top12_local, bc, n_ctas, 0, asym_k_local, stream_,
                            d_sample_seeds_, d_sample_pos_, d_sample_temps_, j, hybrid_k_race);
                    } else {
                        dspark_int8::launch_dspark_markov_asym_lse_clean_batched(
                            d_logits_local_, causal_refiner_scratch_.d_trivial_idx,
                            causal_refiner_scratch_.d_q_bf16, bc,
                            static_cast<const __nv_bfloat16*>(eff_mk_head.data), eff_mk_head.rows,
                            d_sample_temps_, d_part_top12,
                            bc, K, j, V_local, vocab_off, D_mk, n_ctas, asym_k_local, stream_,
                            d_draft_out_chunk, 1.0f, causal_refiner_w_.h_logit_scale[j],
                            n_base, j_base, causal_refiner_scratch_.d_bs_scaled, nullptr, nullptr, nullptr, mk_i8_w, mk_i8_sc);
                        dspark_int8::launch_dspark_asym_lse_final_pack(
                            d_part_top12, d_top12_local, bc, n_ctas, 0, asym_k_local, stream_);
                    }
                } else {
                    if (has_conf) {
                        const __nv_bfloat16* conf_x_pre = dspark_conf_x_pre_ptr_ ? dspark_conf_x_pre_ptr_ : d_h4_b_;
                        rt_dspark_confidence_step_kernel<<<histories, 256, 0, stream_>>>(
                            conf_x_pre + static_cast<size_t>(b0 * conf_stride_blk) * H, d_dspark_prev_toks_,
                            has_markov ? eff_mk_embed.data : nullptr,
                            eff_mk_embed.dtype, eff_mk_embed.rows, D_mk,
                            eff_conf_proj.data, eff_conf_proj.dtype, conf_proj_len,
                            d_dspark_conf_, histories, paired ? 0 : conf_stride_blk, j, H);
                    }
                    if (res16_fuse_in_markov) {
                        const int j_r16 = (j < n_base) ? j : (n_base - 1);
                        ds41::res16::launch_res16_mlp_step(
                            res16_adapter_, res16_scratch_,
                            has_conf ? d_dspark_conf_ : nullptr, nullptr, nullptr,
                            bc, n_base, j, j_r16, stream_,
                            d_dspark_prev_toks_, res16_mk_embed_ptr, res16_mk_embed_rows);
                    }
                    if (use_gumbel_1ag) {
                        namespace sl = ds41::gumbel_1ag;
                        // The TX scratch is free after the gather. Leave the base
                        // logits intact for optional fork continuation.
                        auto* scores = static_cast<uint64_t*>(d_dspark_sl_local_);
                        sl::score_rows<<<sl::kUnion / 8, 256, 0, stream_>>>(
                            static_cast<const sl::ShortlistCandI8*>(d_dspark_sl_gather_),
                            d_dspark_prev_toks_, res16_mk_embed_ptr, res16_mk_embed_rows,
                            K, j, dspark_base_scale, dspark_mk_scale, scores);
                        sl::pack_top16<<<1, sl::kUnion, 0, stream_>>>(scores, d_sample_temps_, d_top12_gather);
                    } else if (use_fused_markov_argmax_eff_r16) {
                        launch_hfd_step(d_head_in, b0, bc, j);
                        const bool use_r16_u = res16_fuse_in_markov && !res16_adapter_.all_lambdas_zero;
                        const float* step_cB = nullptr;
                        const float* step_cM = nullptr;
                        float step_bs = 1.0f;
                        float step_ms = 1.0f;
                        resolve_p25b_step_scales(
                            b0, bc,
                            res16_v2_scales ? res16_scratch_.d_cB : nullptr,
                            res16_v2_scales ? res16_scratch_.d_cM : nullptr,
                            step_cB, step_cM, step_bs, step_ms);
                        launch_p25b_sp_step(b0, bc, j, step_cB, step_bs);
                        if (p17f_on) {
                            ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                                d_logits_local_, d_dspark_prev_toks_,
                                static_cast<const __nv_bfloat16*>(eff_mk_embed.data), eff_mk_embed.rows,
                                static_cast<const __nv_bfloat16*>(eff_mk_head.data), eff_mk_head.rows,
                                d_sample_temps_, d_part_top12,
                                histories, K, j, V_draft, draft_off, D_mk, n_ctas, asym_k_local, stream_,
                                d_draft_out_chunk,
                                step_bs, step_ms,
                                paired ? 0 : -1, -1, step_cB,
                                use_r16_u ? res16_adapter_.d_u_rank : nullptr,
                                use_r16_u ? res16_scratch_.d_h      : nullptr,
                                use_r16_u ? res16_scratch_.d_lam    : nullptr,
                                mk_i8_w, mk_i8_sc, step_cM,
                                d_sample_seeds_, d_sample_pos_, hybrid_k_race,
                                ds41::dspark_p17f::mk_keep_rows(V_draft, D_mk, n_ctas, dspark_cfg_.mk_l2_keep_mib));
                            ds41::dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(
                                d_part_top12, d_top12_local, histories, n_ctas, 0, asym_k_local, stream_,
                                d_sample_seeds_, d_sample_pos_, d_sample_temps_, j, hybrid_k_race, small_vocab ? &draft_rows : nullptr);
                        } else {
                            dspark_int8::launch_dspark_markov_asym_lse_clean_batched(
                                d_logits_local_, d_dspark_prev_toks_,
                                static_cast<const __nv_bfloat16*>(eff_mk_embed.data), eff_mk_embed.rows,
                                static_cast<const __nv_bfloat16*>(eff_mk_head.data), eff_mk_head.rows,
                                d_sample_temps_, d_part_top12,
                                bc, K, j, V_local, vocab_off, D_mk, n_ctas, asym_k_local, stream_,
                                d_draft_out_chunk,
                                step_bs, step_ms,
                                -1, -1, step_cB,
                                use_r16_u ? res16_adapter_.d_u_rank : nullptr,
                                use_r16_u ? res16_scratch_.d_h      : nullptr,
                                use_r16_u ? res16_scratch_.d_lam    : nullptr,
                                mk_i8_w, mk_i8_sc, step_cM);
                            dspark_int8::launch_dspark_asym_lse_final_pack(
                                d_part_top12, d_top12_local, bc, n_ctas, 0, asym_k_local, stream_);
                        }
                    } else {
                        if (has_markov) {
                            if (use_dev_scales) {
                                rt_dspark_markov_add_devscale_kernel<<<dim3((V_local + 3) / 4, bc), dim3(32, 4), 0, stream_>>>(
                                    d_logits_local_, d_dspark_prev_toks_,
                                    eff_mk_embed.data, eff_mk_embed.dtype, eff_mk_embed.rows,
                                    eff_mk_head.data, eff_mk_head.dtype, eff_mk_head.rows,
                                    bc, K, j, V_local, vocab_off, D_mk,
                                    static_cast<const ds41::spec_fork::DeviceProposalScales*>(d_proposal_scales_));
                            } else {
                                rt_dspark_markov_add_kernel<<<dim3((V_local + 3) / 4, bc), dim3(32, 4), 0, stream_>>>(
                                    d_logits_local_, d_dspark_prev_toks_,
                                    eff_mk_embed.data, eff_mk_embed.dtype, eff_mk_embed.rows,
                                    eff_mk_head.data, eff_mk_head.dtype, eff_mk_head.rows,
                                    bc, K, j, V_local, vocab_off, D_mk, dspark_base_scale, dspark_mk_scale);
                            }
                        }
                        launch_hfd_step(d_head_in, b0, bc, j);
                        launch_p25b_sp_step(b0, bc, j, nullptr, 1.0f);
                        if (res16_fuse_in_markov) {
                            ds41::res16::launch_res16_add_logits_fallback(
                                res16_adapter_, res16_scratch_, d_logits_local_, bc, K, j, V_local, stream_);
                        }
                        dspark_int8::launch_dspark_local_asym_lse_strided_pack(
                            d_logits_local_, d_sample_temps_, d_top12_local, bc, K, j, V_local, vocab_off, 0,
                            asym_k_local, stream_, d_sample_seeds_, d_sample_pos_, hybrid_k_race);
                    }
                }
                if (tp4_ring_mode && !use_gumbel_1ag) {
                    if (!comm_.allgather_decode_bytes(d_top12_local, d_top12_gather, histories * sizeof(*d_top12_local), stream_)) {
                        if (step_err) *step_err = "TP4 allgather_decode_bytes failed during DSpark Asym12+2+1+1 Top-16+LSE draft";
                        return false;
                    }
                }
                if (b2_active) {
                    ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<true><<<histories, 32, 0, stream_>>>(
                        d_top12_gather, gathered_packets, d_sample_seeds_, d_sample_pos_, d_sample_temps_,
                        d_sample_top_ps_, conf_ptr, gumbel_top8_cfg_, j, d_top8_out, dev_next_prev,
                        histories, j * bc, (stream_mb_publish && b0 == 0 && bc == 1) ? d_dspark_stream_mb_ : nullptr,
                        d_b2_weights_, d_b2_ctx_, paired ? 0 : n_base, queued_publication, y_row);
                    if (stream_mb_publish && b0 == 0 && bc != 1) {
                        rt_dspark_publish_step_toks_host_kernel<<<1, 32, 0, stream_>>>(
                            d_top8_out, true, j * bc, bc, j, d_dspark_stream_mb_);
                    }
                } else if (p17f_on) {
                    const bool fuse_mb = stream_mb_publish && (b0 == 0) && (bc == 1);
                    ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<histories, 32, 0, stream_>>>(
                        tp4_ring_mode ? d_top12_gather : d_top12_local,
                        tp4_ring_mode ? gathered_packets : 1,
                        d_sample_seeds_, d_sample_pos_, d_sample_temps_, d_sample_top_ps_,
                        conf_ptr, gumbel_top8_cfg_, j, d_top8_out, dev_next_prev, histories, j * bc,
                        fuse_mb ? d_dspark_stream_mb_ : nullptr, nullptr, nullptr, 0, queued_publication, y_row);
                    if (stream_mb_publish && b0 == 0 && !fuse_mb) {
                        rt_dspark_publish_step_toks_host_kernel<<<1, 32, 0, stream_>>>(
                            d_top8_out, /*is_top8=*/true, j * bc, bc, j, d_dspark_stream_mb_);
                    }
                } else {
                    dspark_int8::dspark_reduce_asym_top16_lse_pack_kernel<><<<bc, 32, 0, stream_>>>(
                        tp4_ring_mode ? d_top12_gather : d_top12_local,
                        tp4_ring_mode ? gathered_packets : 1,
                        d_sample_seeds_, d_sample_pos_, d_sample_temps_, d_sample_top_ps_,
                        conf_ptr, gumbel_top8_cfg_, j, d_top8_out, dev_next_prev, bc, j * bc);
                    if (stream_mb_publish && b0 == 0) {
                        rt_dspark_publish_step_toks_host_kernel<<<1, 32, 0, stream_>>>(
                            d_top8_out, /*is_top8=*/true, j * bc, bc, j, d_dspark_stream_mb_);
                    }
                }
                continue;
            }

            if (use_causal_refiner) {
                ds41::causal_refiner::launch_step(
                    causal_refiner_w_, causal_refiner_scratch_, d_dspark_prev_toks_,
                    static_cast<const __nv_bfloat16*>(eff_mk_embed.data), eff_mk_embed.rows,
                    static_cast<const __nv_bfloat16*>(ew.data), ew.rows,
                    has_conf ? d_dspark_conf_ : nullptr,
                    bc, j, stream_);
                const int j_base = (j < kDsparkBlockSize) ? j : (kDsparkBlockSize - 1);
                dspark_int8::launch_dspark_markov_argmax_batched(
                    d_logits_local_, causal_refiner_scratch_.d_trivial_idx,
                    causal_refiner_scratch_.d_q_bf16, bc,
                    static_cast<const __nv_bfloat16*>(eff_mk_head.data), eff_mk_head.rows,
                    d_sample_seeds_, d_sample_pos_, d_sample_temps_, gcouple,
                    d_dspark_part_s_, d_dspark_part_id_,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream_,
                    d_draft_out_chunk, 1.0f, causal_refiner_w_.h_logit_scale[j],
                    n_base, j_base, causal_refiner_scratch_.d_bs_scaled,
                    nullptr, nullptr, nullptr, nullptr, nullptr, mk_i8_w, mk_i8_sc);
                dspark_int8::dspark_argmax_final_pack_kernel<><<<bc, 64, 0, stream_>>>(
                    d_dspark_part_s_, d_dspark_part_id_, conf_ptr, d_pack, local_next_prev,
                    bc, n_ctas, local_pack_off);
            } else {
                if (has_conf) {
                    const __nv_bfloat16* conf_x_pre = dspark_conf_x_pre_ptr_ ? dspark_conf_x_pre_ptr_ : d_h4_b_;
                    rt_dspark_confidence_step_kernel<<<bc, 256, 0, stream_>>>(
                        conf_x_pre + static_cast<size_t>(b0 * conf_stride_blk) * H, d_dspark_prev_toks_,
                        has_markov ? eff_mk_embed.data : nullptr,
                        eff_mk_embed.dtype, eff_mk_embed.rows, D_mk,
                        eff_conf_proj.data, eff_conf_proj.dtype, conf_proj_len,
                        d_dspark_conf_, bc, conf_stride_blk, j, H);
                }

                if (res16_fuse_in_markov) {
                    const int j_r16 = (j < n_base) ? j : (n_base - 1);
                    ds41::res16::launch_res16_mlp_step(
                        res16_adapter_, res16_scratch_,
                        has_conf ? d_dspark_conf_ : nullptr, nullptr, nullptr,
                        bc, n_base, j, j_r16, stream_,
                        d_dspark_prev_toks_, res16_mk_embed_ptr, res16_mk_embed_rows);
                }
                if (use_fused_markov_argmax_eff_r16) {
                    if (p19c_qmix_eff) {
                        dspark_int8::dspark_p19c_lookup_suffix_kernel<><<<1, bc, 0, stream_>>>(
                            d_p19c_suffix_tbls_ + b0, d_p19c_ctx_, d_p19c_ctx_len_,
                            d_p19c_sam_tok_, d_p19c_sam_phat_, d_p19c_sam_order_, bc, j);
                    }
                    const float* step_cB_vec = nullptr;
                    const float* step_cM_vec = nullptr;
                    if (p19c_5x4_eff) {
                        step_cM_vec = d_p19c_row_cM_ + j * bc;
                        if (hfd_active) {
                            // Apply c_B[j][h] to B_v BEFORE HFD adds unscaled F_v => z_v = c_B*B_v + c_M*M_v + F_v!
                            const int gx = std::min(128, (V_local + 255) / 256);
                            dspark_int8::dspark_p19c_scale_base_row_inplace_kernel<><<<dim3(gx, bc), 256, 0, stream_>>>(
                                d_logits_local_, d_p19c_row_cB_ + j * bc, bc, K, j, V_local);
                            step_cB_vec = nullptr;
                        } else {
                            step_cB_vec = d_p19c_row_cB_ + j * bc;
                        }
                    } else if (res16_v2_scales || p25b_oco_scale_eff) {
                        const float* tmp_cB = nullptr;
                        const float* tmp_cM = nullptr;
                        float tmp_bs = 1.0f;
                        float tmp_ms = 1.0f;
                        resolve_p25b_step_scales(
                            b0, bc,
                            res16_v2_scales ? res16_scratch_.d_cB : nullptr,
                            res16_v2_scales ? res16_scratch_.d_cM : nullptr,
                            tmp_cB, tmp_cM, tmp_bs, tmp_ms);
                        step_cM_vec = tmp_cM;
                        if (hfd_active && tmp_cB != nullptr) {
                            const int gx = std::min(128, (V_local + 255) / 256);
                            dspark_int8::dspark_p19c_scale_base_row_inplace_kernel<><<<dim3(gx, bc), 256, 0, stream_>>>(
                                d_logits_local_, tmp_cB, bc, K, j, V_local);
                            step_cB_vec = nullptr;
                        } else {
                            step_cB_vec = tmp_cB;
                        }
                    }
                    launch_hfd_step(d_head_in, b0, bc, j);
                    const float eff_bs_sp = (p19c_5x4_eff || res16_v2_scales || p25b_oco_scale_eff) ? 1.0f : dspark_base_scale;
                    launch_p25b_sp_step(b0, bc, j, step_cB_vec, eff_bs_sp);
                    const bool use_r16_u = res16_fuse_in_markov && !res16_adapter_.all_lambdas_zero;
                    dspark_int8::launch_dspark_markov_argmax_batched(
                        d_logits_local_, d_dspark_prev_toks_,
                        static_cast<const __nv_bfloat16*>(eff_mk_embed.data), eff_mk_embed.rows,
                        static_cast<const __nv_bfloat16*>(eff_mk_head.data), eff_mk_head.rows,
                        d_sample_seeds_, d_sample_pos_, d_sample_temps_, gcouple,
                        d_dspark_part_s_, d_dspark_part_id_,
                        bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream_,
                        d_draft_out_chunk,
                        (p19c_5x4_eff || res16_v2_scales || p25b_oco_scale_eff) ? 1.0f : dspark_base_scale,
                        (p19c_5x4_eff || res16_v2_scales || p25b_oco_scale_eff) ? 1.0f : dspark_mk_scale,
                        -1, -1, step_cB_vec, step_cM_vec, d_p19c_mk_m_chunk,
                        use_r16_u ? res16_adapter_.d_u_rank : nullptr,
                        use_r16_u ? res16_scratch_.d_h      : nullptr,
                        use_r16_u ? res16_scratch_.d_lam    : nullptr,
                        mk_i8_w, mk_i8_sc);
                    if (p19c_qmix_eff) {
                        dspark_int8::dspark_p19c_pack_qmix_kernel<><<<bc, 256, 0, stream_>>>(
                            d_dspark_part_s_, d_dspark_part_id_, conf_ptr,
                            d_draft_out_chunk, d_sample_temps_, gcouple,
                            d_p19c_sam_tok_, d_p19c_sam_phat_, d_p19c_sam_order_,
                            d_p19c_pkt_local, bc, K, j, V_local, vocab_off, n_ctas, 0);
                        const auto* d_pkt_src = d_p19c_pkt_local;
                        if (tp4_ring_mode) {
                            if (!comm_.allgather_decode_bytes(d_p19c_pkt_local, d_p19c_pkt_gather, p19c_pkt_bytes, stream_)) {
                                if (step_err) *step_err = "TP4 allgather_decode_bytes failed during Pass 19C q_mix draft";
                                return false;
                            }
                            d_pkt_src = d_p19c_pkt_gather;
                        }
                        dspark_int8::dspark_p19c_reduce_qmix_kernel<><<<bc, 1, 0, stream_>>>(
                            d_pkt_src, d_p19c_suffix_tbls_ + b0,
                            d_sample_seeds_, d_sample_pos_, d_sample_temps_, gcouple,
                            p19c_5x4_eff ? (d_p19c_h_buckets_ + j * bc) : nullptr,
                            tp4_ring_mode ? d_out_all : d_pack,
                            d_p19c_step_out_,
                            dev_next_prev, d_p19c_ctx_, d_p19c_ctx_len_,
                            bc, j, tp4_ring_mode ? weights_->world_size() : 1, weights_->rank(), j * bc,
                            stream_mb_publish && b0 == 0 && bc == 1 ? d_dspark_stream_mb_ : nullptr);
                        if (stream_mb_publish && b0 == 0 && bc != 1) {
                            rt_dspark_publish_step_toks_host_kernel<<<1, 32, 0, stream_>>>(
                                tp4_ring_mode ? d_out_all : d_pack, /*is_top8=*/false, j * bc, bc, j, d_dspark_stream_mb_);
                        }
                        continue;
                    }
                    dspark_int8::dspark_argmax_final_pack_kernel<><<<bc, 64, 0, stream_>>>(
                        d_dspark_part_s_, d_dspark_part_id_, conf_ptr, d_pack, local_next_prev,
                        bc, n_ctas, local_pack_off);
                } else {
                    if (has_markov) {
                        if (use_dev_scales) {
                            rt_dspark_markov_add_devscale_kernel<<<dim3((V_local + 3) / 4, bc), dim3(32, 4), 0, stream_>>>(
                                d_logits_local_, d_dspark_prev_toks_,
                                eff_mk_embed.data, eff_mk_embed.dtype, eff_mk_embed.rows,
                                eff_mk_head.data, eff_mk_head.dtype, eff_mk_head.rows,
                                bc, K, j, V_local, vocab_off, D_mk,
                                static_cast<const ds41::spec_fork::DeviceProposalScales*>(d_proposal_scales_));
                        } else {
                            rt_dspark_markov_add_kernel<<<dim3((V_local + 3) / 4, bc), dim3(32, 4), 0, stream_>>>(
                                d_logits_local_, d_dspark_prev_toks_,
                                eff_mk_embed.data, eff_mk_embed.dtype, eff_mk_embed.rows,
                                eff_mk_head.data, eff_mk_head.dtype, eff_mk_head.rows,
                                bc, K, j, V_local, vocab_off, D_mk, dspark_base_scale, dspark_mk_scale);
                        }
                    }
                    launch_hfd_step(d_head_in, b0, bc, j);
                    launch_p25b_sp_step(b0, bc, j, nullptr, 1.0f);
                    if (res16_fuse_in_markov) {
                        ds41::res16::launch_res16_add_logits_fallback(
                            res16_adapter_, res16_scratch_, d_logits_local_, bc, K, j, V_local, stream_);
                    }
                    dspark_int8::dspark_local_argmax_strided_pack_kernel<><<<bc, 256, 0, stream_>>>(
                        d_logits_local_, d_sample_seeds_, d_sample_pos_, d_sample_temps_, gcouple,
                        conf_ptr, d_pack, local_next_prev, bc, K, j, V_local, vocab_off, local_pack_off);
                }
            }

            if (tp4_ring_mode) {
                if (!comm_.allgather_decode_bytes(d_pack, d_gather, step_bytes, stream_)) {
                    if (step_err) *step_err = "TP4 allgather_decode_bytes failed during DSpark draft";
                    return false;
                }
                const int32_t arg_vocab = has_canonical_vocab_shards() ? kVocabSize : 0;
                ds41::comm::ring_dispatch_world(weights_->world_size(), [&](auto w) {
                    dspark_int8::dspark_reduce4_argmax_pack_kernel<decltype(w)::value><<<bc, 32, 0, stream_>>>(
                        d_gather, d_out_all, dev_next_prev, bc, weights_->rank(), j * bc,
                        stream_mb_publish && b0 == 0 && bc == 1 ? d_dspark_stream_mb_ : nullptr,
                        arg_vocab);
                });
                if (stream_mb_publish && b0 == 0 && bc != 1) {
                    rt_dspark_publish_step_toks_host_kernel<<<1, 32, 0, stream_>>>(
                        d_out_all, /*is_top8=*/false, j * bc, bc, j, d_dspark_stream_mb_);
                }
            } else if (stream_mb_publish && b0 == 0) {
                rt_dspark_publish_step_toks_host_kernel<<<1, 32, 0, stream_>>>(
                    d_pack, /*is_top8=*/false, local_pack_off, bc, j, d_dspark_stream_mb_);
            }
        }

        if (need_draft_logits_buf && !use_causal_refiner && !use_fused_markov_argmax_eff_r16) {
            const size_t dst_off = static_cast<size_t>(b0 * K) * static_cast<size_t>(V_local);
            const size_t copy_bytes = static_cast<size_t>(rows_head) * static_cast<size_t>(V_local) * sizeof(float);
            if (!check_cuda(cudaMemcpyAsync(d_draft_logits_local_ + dst_off, d_logits_local_, copy_bytes,
                                            cudaMemcpyDeviceToDevice, stream_),
                            "D2D save_draft_logits", step_err)) {
                return false;
            }
        }
        // Extract Top-12/rank sparse support L (up to 32 global tokens) right inside
        // the DSpark draft graph while `d_draft_logits_local_` is L2-hot (ZERO extra host sync!).
        if (extract_sparse_support && b0 == 0 && bc == 1) {
            auto* d_sp_loc = static_cast<ds41::gumbel_top8::RankTop12LseCand*>(d_dspark_sparse_local_);
            auto* d_sp_gat = static_cast<ds41::gumbel_top8::RankTop12LseCand*>(d_dspark_sparse_gather_);
            // All K logits are final here. Keep the dependent Markov loop
            // serial, but scan the K independent support rows concurrently.
            dspark_int8::launch_c1_sparse_support(
                d_draft_logits_local_, d_sample_temps_, d_sp_loc, K, V_local, vocab_off, stream_);
            if (tp4_ring_mode) {
                const size_t sp_bytes = static_cast<size_t>(K) * sizeof(ds41::gumbel_top8::RankTop12LseCand);
                if (!comm_.allgather_decode_bytes(d_sp_loc, d_sp_gat, sp_bytes, stream_)) {
                    if (step_err) *step_err = "TP4 allgather_decode_bytes failed during DSpark sparse support";
                    return false;
                }
            }
        }
        return check_cuda(cudaGetLastError(), "run_chunk_head_and_rollout", step_err);
    };

    const bool use_p17f_coalesced_meta =
        p17f_on &&
        use_full_single_graph_path &&
        (d_dspark_meta_slab_ != nullptr) &&
        (h_dspark_meta_slab_ != nullptr) &&
        (B <= ds41::dspark_p17f::kMaxMetaBatch) &&
        (M_d <= ds41::dspark_p17f::kMaxMetaDraftM);

    // Eligibility depends on the agreed draft mode, never a graph-cache hit.
    // History-dependent proposal biases must be recomputed after host feedback.
    const bool static_c1 = pipe && B == 1 && sample_params && out_conf && !exact_slot_k &&
        use_gumbel_top8 && use_p17f_coalesced_meta && dspark_graph_allowed && use_win_kv &&
        !need_draft_logits_buf && !hfd_active && !p25b_oco_scale_eff && !p25b_sp_eff && !use_dev_scales;
    if (queueing && (!static_c1 || had_seed || !h_dspark_miss_slots_.empty())) {
        if (err_out) *err_out = "C1 queued draft mode changed during verification";
        return false;
    }
    // CMD_DRAFT_DSPARK always runs a real draft on all ranks. Never make
    // collective participation depend on an individual worker's cache.
    if (pipe && !queueing) pipe->begin_fresh_draft(static_c1 ? K : 0);

    auto upload_legacy_draft_meta = [&]() -> bool {
        return check_cuda(cudaMemcpyAsync(d_dspark_slot_ids_, h_dspark_slot_ids_, static_cast<size_t>(B) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_), "H2D dspark slot_ids", err_out) &&
               check_cuda(cudaMemcpyAsync(d_dspark_win_start_, h_dspark_win_start_, static_cast<size_t>(B) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_), "H2D dspark win_start", err_out) &&
               check_cuda(cudaMemcpyAsync(d_dspark_win_count_, h_dspark_win_count_, static_cast<size_t>(B) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_), "H2D dspark win_count", err_out) &&
               check_cuda(cudaMemcpyAsync(d_token_ids_, h_dspark_draft_ids_, static_cast<size_t>(M_d) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_), "H2D dspark draft_ids", err_out) &&
               check_cuda(cudaMemcpyAsync(d_positions_, h_dspark_draft_pos_, static_cast<size_t>(M_d) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_), "H2D dspark draft_pos", err_out) &&
               (!d_dspark_dedup_ids_ || !h_dspark_dedup_ids_ ||
                check_cuda(cudaMemcpyAsync(d_dspark_dedup_ids_, h_dspark_dedup_ids_, static_cast<size_t>(B + 1) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_), "H2D dspark dedup_ids", err_out));
    };

    auto record_p28a_cont_ctx = [&]() {
        // Both eager and graph drafts can add primary-history biases in place.
        // Leave the context invalid because subtracting rounded deltas is lossy.
        if (!ds41::ytree_p28a::can_reuse_base_logits(p25b_sp_eff, hfd_active)) return;
        // Continuation requires rank-uniform fused-Markov eligibility across all 4 ranks; a loaded
        // non-kRank Res16 adapter (e.g. rank-32) can be active on some shards and zero-shard no-op
        // on rank 0, so disable continuation uniformly whenever a loaded adapter has rank != kRank.
        const bool res16_cont_rank_ok = !res16_adapter_.valid() || (res16_adapter_.rank == ds41::res16::kRank);
        if (B == 1 && has_markov && !save_draft_logits && use_gumbel_top8 &&
            use_fused_markov_argmax_eff_r16 && res16_cont_rank_ok &&
            !use_causal_refiner && !use_mk_shortlist_1ag) {
            DsparkForkContCtx ctx{};
            ctx.valid                = true;
            if (y_count) {
                ctx.graph_y.count = y_count;
                if (!queueing) {
                    ctx.graph_y.root = h_top8_out[0].fork_alt_id;
                    std::copy_n(h_top8_out + K, y_count, ctx.graph_y.rows);
                } else {
                    ctx.graph_y.root = -1;
                }
            }
            ctx.K                    = K;
            ctx.blk                  = blk;
            ctx.n_base               = n_base;
            ctx.n_ctas               = n_ctas;
            ctx.asym_k_local         = asym_k_local;
            ctx.hybrid_k_race        = hybrid_k_race;
            ctx.has_conf             = has_conf;
            ctx.use_tp4_ring_graph   = use_tp4_ring_graph;
            ctx.p17f_on              = p17f_on;
            ctx.p25b_oco_scale_eff   = p25b_oco_scale_eff;
            ctx.res16_fuse_in_markov = res16_fuse_in_markov;
            ctx.res16_v2_scales      = res16_v2_scales;
            ctx.use_r16_u            = res16_fuse_in_markov && !res16_adapter_.all_lambdas_zero;
            ctx.dspark_base_scale    = dspark_base_scale;
            ctx.dspark_mk_scale      = dspark_mk_scale;
            ctx.mk_i8_w              = mk_i8_w;
            ctx.mk_i8_sc             = mk_i8_sc;
            ctx.small_vocab          = small_vocab;
            last_dspark_cont_ctx_    = ctx;
        }
    };

    // Before any graph capture or launch of the body below.
    if (!stage_embed_rows(will_use_p15d_body ? h_dspark_dedup_ids_ : h_dspark_draft_ids_,
                          will_use_p15d_body ? B + 1 : M_d, err_out)) {
        return false;
    }

    if (use_full_single_graph_path) {
        if (stream_mb_publish && !dspark_stream_mb_armed_) {
            prepare_dspark_stream_mailbox(B, K);
        }
        dspark_stream_mb_armed_ = false;
        for (int bi = 0; bi < B; ++bi) {
            h_dspark_seeds_[bi] = sample_params ? sample_params[bi].seed : 0ULL;
            h_dspark_temps_[bi] = sample_params ? sample_params[bi].temperature : 0.0f;
            h_dspark_spos_[bi]  = static_cast<uint64_t>(anchor_positions[bi] + 1);
            h_dspark_prev_[bi]  = input_tokens[bi];
            if (use_gumbel_top8) {
                h_dspark_top_ps_[bi] = sample_params ? sample_params[bi].top_p : 1.0f;
            }
        }

        int C_pad = 0;
        // Keep pending_batch_win_commit_ armed until graph/eager submission, sync, and comm
        // fault checks succeed. On any failure, invalidate affected slot windows so stale KV
        // is never advertised as valid to a later draft.
        struct PrologueCommitGuard {
            Ds41Tp4Runtime* rt = nullptr;
            bool armed = false;
            void retire_success() noexcept {
                if (!armed || !rt) return;
                rt->pending_batch_win_commit_ = false;
                rt->pending_batch_win_commit_count_ = 0;
                ++rt->multislot_sync_stats_.a1_graph_prologue_consumed;
                armed = false;
            }
            ~PrologueCommitGuard() {
                if (!armed || !rt) return;
                if (rt->pending_batch_win_commit_) {
                    rt->invalidate_dspark_win_slots(
                        rt->pending_batch_win_slots_.data(), rt->pending_batch_win_commit_count_);
                    rt->pending_batch_win_commit_ = false;
                    rt->pending_batch_win_commit_count_ = 0;
                    ++rt->multislot_sync_stats_.a1_invalidated_before_flush;
                }
            }
        } prologue_commit_guard{this, false};
        if (queueing) {
            C_pad = c1_pipe::kTile;
            auto* dev = static_cast<c1_pipe::Device*>(d_dspark_meta_slab_);
            auto* mapped = &d_c1_->ring[pipe->sequence & 1];
            c1_pipe::verify_and_seed<<<1, 1, 0, stream_>>>(
                pipe->plan, d_lm_arg_local_, blk, noise_tok, dspark_cfg_.k7_protect_mask, dev);
            if (!check_cuda(cudaGetLastError(), "C1 verify and seed", err_out)) return false;
            if (!kv_pool_.queue_c1_rollback(pipe->plan, dev, stream_)) {
                if (err_out) *err_out = "C1 invalid KV snapshot or rollback launch";
                return false;
            }
            c1_pipe::publish_verified<><<<1, 1, 0, stream_>>>(dev, mapped, pipe->sequence);
            if (!check_cuda(cudaGetLastError(), "C1 publish accepted tokens", err_out)) return false;
        } else if (use_p17f_coalesced_meta) {
            auto* h_slab = &head_state->slab;
            for (int bi = 0; bi < B; ++bi) {
                h_slab->slot_ids[bi]  = h_dspark_slot_ids_[bi];
                h_slab->win_start[bi] = h_dspark_win_start_[bi];
                h_slab->win_count[bi] = h_dspark_win_count_[bi];
                h_slab->prev_toks[bi] = h_dspark_prev_[bi];
                h_slab->temps[bi]     = h_dspark_temps_[bi];
                h_slab->top_ps[bi]    = use_gumbel_top8 ? h_dspark_top_ps_[bi] : 1.0f;
                h_slab->seeds[bi]     = h_dspark_seeds_[bi];
                h_slab->spos[bi]      = h_dspark_spos_[bi];
                if (h_dspark_dedup_ids_) h_slab->dedup_ids[bi] = h_dspark_dedup_ids_[bi];
            }
            if (h_dspark_dedup_ids_) h_slab->dedup_ids[B] = h_dspark_dedup_ids_[B];
            for (int m = 0; m < M_d; ++m) {
                h_slab->draft_ids[m] = h_dspark_draft_ids_[m];
                h_slab->draft_pos[m] = h_dspark_draft_pos_[m];
            }
            if (pending_batch_win_commit_) {
                const int raw_cnt = pending_batch_win_commit_count_;
                int n_valid = 0;
                for (int i = 0; i < raw_cnt && i < kSwaWindow; ++i) {
                    if (pending_batch_win_slots_[static_cast<size_t>(i)] >= 0) {
                        h_slab->commit_rows[n_valid]  = pending_batch_win_rows_[static_cast<size_t>(i)];
                        h_slab->commit_slots[n_valid] = pending_batch_win_slots_[static_cast<size_t>(i)];
                        h_slab->commit_pos[n_valid]   = pending_batch_win_pos_[static_cast<size_t>(i)];
                        ++n_valid;
                    }
                }
                C_pad = ds41::dspark_p17f::select_commit_bucket(n_valid);
                if (C_pad > 0) {
                    prologue_commit_guard.armed = true;
                    const int32_t pad_row = h_slab->commit_rows[0];
                    for (int i = n_valid; i < C_pad; ++i) {
                        h_slab->commit_rows[i]  = pad_row; // guaranteed valid in-bounds tap row
                        h_slab->commit_slots[i] = -1;      // predicated skip in scatter!
                        h_slab->commit_pos[i]   = 0;
                    }
                } else {
                    pending_batch_win_commit_ = false;
                    pending_batch_win_commit_count_ = 0;
                    ++multislot_sync_stats_.a1_invalidated_before_flush;
                }
            }
        } else {
            if (pending_batch_win_commit_) {
                if (!flush_pending_batch_win_commit(
                        err_out, ds41::multislot_sync::BatchWinFlushReason::DraftNonPrologue)) {
                    return false;
                }
            }
            if (!upload_legacy_draft_meta()) return false;
            if (!check_cuda(cudaMemcpyAsync(d_sample_seeds_, h_dspark_seeds_, static_cast<size_t>(B) * sizeof(uint64_t),
                                            cudaMemcpyHostToDevice, stream_), "H2D dspark seeds", err_out) ||
                !check_cuda(cudaMemcpyAsync(d_sample_temps_, h_dspark_temps_, static_cast<size_t>(B) * sizeof(float),
                                            cudaMemcpyHostToDevice, stream_), "H2D dspark temps", err_out) ||
                !check_cuda(cudaMemcpyAsync(d_sample_pos_, h_dspark_spos_, static_cast<size_t>(B) * sizeof(uint64_t),
                                            cudaMemcpyHostToDevice, stream_), "H2D dspark pos", err_out) ||
                (use_gumbel_top8 &&
                 !check_cuda(cudaMemcpyAsync(d_sample_top_ps_, h_dspark_top_ps_, static_cast<size_t>(B) * sizeof(float),
                                             cudaMemcpyHostToDevice, stream_), "H2D dspark top_ps", err_out))) {
                return false;
            }
            if (has_markov || has_conf || hfd_active || p25b_sp_eff) {
                if (!check_cuda(cudaMemcpyAsync(d_dspark_prev_toks_, h_dspark_prev_, static_cast<size_t>(B) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, stream_), "H2D dspark prev0", err_out)) {
                    return false;
                }
            }
        }

        auto run_full_eager = [&](std::string* body_err) -> bool {
            prep_mark(p38a::GraphStart);
            if (use_p17f_coalesced_meta) {
                // Both pointers live for the runtime. Capture the copy as the first
                // graph operation so replay needs no separate host submission.
                // The draft output sync precedes the next host slab rewrite.
                if (!queueing && !check_cuda(cudaMemcpyAsync(d_dspark_meta_slab_, h_dspark_meta_slab_,
                                                sizeof(ds41::dspark_p17f::DsparkCoalescedMetaSlab),
                                                cudaMemcpyHostToDevice, stream_), "H2D dspark meta_slab", body_err)) {
                    return false;
                }
                ds41::dspark_p17f::dspark_unpack_meta_slab_kernel<><<<1, 256, 0, stream_>>>(
                    static_cast<const ds41::dspark_p17f::DsparkCoalescedMetaSlab*>(d_dspark_meta_slab_),
                    d_dspark_slot_ids_, d_dspark_win_start_, d_dspark_win_count_,
                    d_token_ids_, d_positions_, d_dspark_dedup_ids_,
                    d_sample_seeds_, d_sample_temps_, d_sample_pos_,
                    use_gumbel_top8 ? d_sample_top_ps_ : nullptr,
                    (has_markov || has_conf || hfd_active || p25b_sp_eff) ? d_dspark_prev_toks_ : nullptr,
                    (C_pad > 0) ? d_dspark_seed_row_ : nullptr,
                    (C_pad > 0) ? d_dspark_seed_slot_ : nullptr,
                    (C_pad > 0) ? d_dspark_seed_pos_ : nullptr,
                    B, M_d, C_pad);
                if (C_pad > 0) {
                    if (!seed_dspark_window_prologue_graphed(C_pad, body_err)) return false;
                }
            }
            stamp(1);
            if (!run_dspark_body_eager(B, blk, body_needs_conf, body_err)) return false;
            return run_chunk_head_and_rollout(0, B, use_tp4_ring_graph, body_err);
        };

        bool launched_full_graph = false;
        const uint32_t saved_comm_seq = comm_seq_;
        if (dspark_graph_allowed) {
            DsparkFullGraphKey fkey{};
            fkey.B            = B;
            fkey.K            = K;
            fkey.blk          = blk;
            fkey.use_int8      = small_vocab ? 4u : use_g16_head ? 3u : (use_packed7 ? 2u : (int8_head ? 1u : 0u));
            fkey.use_int4      = int4_head.valid() ? 1u : 0u;
            fkey.use_svd       = (svd_head != nullptr) ? 1u : 0u;
            fkey.svd_rescore_k = (svd_head != nullptr) ? static_cast<uint16_t>(svd_rescore_k) : 0u;
            fkey.save_logits  = static_cast<uint8_t>(
                (save_draft_logits ? 1u : 0u) | (capture_trace_draft_logits ? 2u : 0u));
            fkey.has_conf     = has_conf ? 1u : 0u;
            fkey.has_markov   = has_markov ? 1u : 0u;
            fkey.use_fused_mk = (use_causal_refiner || use_fused_markov_argmax_eff_r16) ? 1u : 0u;
            fkey.kflags          = kflags;
            fkey.ring_mode       = use_tp4_ring_graph ? 1u : 0u;
            fkey.use_gumbel_top8 = use_gumbel_top8 ? 1u : 0u;
            fkey.commit_bucket       = static_cast<uint8_t>(C_pad);
            fkey.prologue_shard_main = (C_pad > 0 && should_shard_dspark_main_proj(C_pad)) ? 1u : 0u;
            // A device-seeded graph must never replay a captured host slab upload.
            fkey.p17f_fast       = (queueing ? 2u : (p17f_on ? 1u : 0u)) | (y_count ? 4u : 0u);
            fkey.p20a_flags      = p20a_flags;
            std::memcpy(&fkey.gcouple_bits, &gcouple, sizeof(uint64_t));
            if (use_causal_refiner) {
                fkey.base_scale_bits = 0xCA5A1000u | (causal_refiner_w_.use_int8 ? 1u : 0u);
                std::memcpy(&fkey.mk_scale_bits, &causal_refiner_w_.h_logit_scale[0], sizeof(uint32_t));
            } else if (p19c_5x4_eff || p19c_qmix_eff) {
                // 5x4 tables & suffix tables live in device PODs -> 0 extra CUDA graph variants!
                const uint32_t p19c_tag = 0x19C00000u |
                    (p19c_5x4_eff ? 1u : 0u) |
                    (p19c_online_eff ? 2u : 0u) |
                    (p19c_qmix_eff ? 4u : 0u);
                fkey.base_scale_bits = p19c_tag;
                fkey.mk_scale_bits   = p19c_tag;
            } else if (use_dev_scales) {
                // Audit P1-4: scales live in 8-byte device POD (0 extra CUDA graph variants).
                fkey.base_scale_bits = 0xFFFFFFFFu;
                fkey.mk_scale_bits   = 0xFFFFFFFFu;
            } else {
                std::memcpy(&fkey.base_scale_bits, &dspark_base_scale, sizeof(uint32_t));
                std::memcpy(&fkey.mk_scale_bits, &dspark_mk_scale, sizeof(uint32_t));
            }
            fkey.scratch_gen     = dspark_scratch_gen_;
            fkey.top8_cfg_digest = (use_gumbel_top8
                ? ds41::gumbel_top8::top8_switch_config_digest_u64(gumbel_top8_cfg_)
                : 0ULL) ^ (res16_active ? res16_adapter_.digest_u64 : 0ULL)
                        ^ (b2_active ? b2_adapter_.digest : 0ULL);

            dspark_full_graphs_.advance_capture_step();
            cudaGraphExec_t cached_exec = nullptr;
            if (dspark_full_graphs_.find(fkey, cached_exec) && cached_exec != nullptr) {
                if (!check_cuda(cudaGraphLaunch(cached_exec, stream_), "cudaGraphLaunch dspark full", err_out)) {
                    return false;
                }
                launched_full_graph = true;
                if (h_dspark_stamps_) ++dspark_profile_.hits;
            } else if (dspark_full_graphs_.should_capture_on_miss(fkey, B)) {
                cudaError_t cap_begin = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
                std::string cap_err;
                if (cap_begin == cudaSuccess) {
                    const bool full_ok = run_full_eager(&cap_err);
                    // Ring-graph capture uses GPU ring ops that do not advance comm_seq_ on replay;
                    // restore comm_seq_ so capture, replay, and fallback stay in exact parity across ranks.
                    comm_seq_ = saved_comm_seq;
                    cudaGraph_t graph = nullptr;
                    cudaError_t cap_end = cudaStreamEndCapture(stream_, &graph);
                    if (full_ok && cap_end == cudaSuccess && graph != nullptr) {
                        cudaGraphExec_t new_exec = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                        cudaError_t inst_err = cudaGraphInstantiate(&new_exec, graph, graph_instantiate_flags());
#else
                        cudaError_t inst_err = cudaGraphInstantiate(&new_exec, graph, nullptr, nullptr, 0);
#endif
                        (void)cudaGraphDestroy(graph);
                        if (inst_err == cudaSuccess && new_exec != nullptr) {
                            dspark_full_graphs_.insert(fkey, B, new_exec);
                            if (!check_cuda(cudaGraphLaunch(new_exec, stream_), "cudaGraphLaunch new dspark full", err_out)) {
                                return false;
                            }
                            launched_full_graph = true;
                            if (h_dspark_stamps_) ++dspark_profile_.captures;
                        } else {
                            (void)cudaGetLastError();
                        }
                    } else {
                        if (graph != nullptr) (void)cudaGraphDestroy(graph);
                        (void)cudaGetLastError();
                        aux_stream_used_ = false;
                    }
                } else {
                    (void)cudaGetLastError();
                }
                if (!launched_full_graph) {
                    dspark_full_graphs_.record_capture_failure(fkey);
                    log_draft_capture_failure(weights_->rank(), "draft", B, cap_err);
                    if (h_dspark_stamps_) ++dspark_profile_.failures;
                }
            }
        }
        if (!launched_full_graph) {
            if (h_dspark_stamps_) ++dspark_profile_.eager;
            if (!run_full_eager(err_out)) {
                if (dspark_graph_allowed) comm_seq_ = saved_comm_seq;
                return false;
            }
            if (dspark_graph_allowed) comm_seq_ = saved_comm_seq;
        }

        const auto finish_profile = [&] {
            if (!h_dspark_stamps_) return;
            dspark_profile_.add_chunk(h_dspark_stamps_, true, dsp.num_layers);
            if (prep_detail) {
                const auto* marks = h_dspark_stamps_ + DsparkStepProfile::kStamps;
                const auto prep = p38a::prep_times(h_dspark_stamps_[0], h_dspark_stamps_[1], marks);
                std::fprintf(stderr, "[ds41_prof] rank=%d P38A prep B=%d K=%d bucket=%d seed=%d hfd=%d "
                    "miss=%zu hit=%u capture=%u eager=%u failed=%u valid=%d unit=us seed_flush=%.2f "
                    "hfd_wait=%.2f window_check=%.2f submit=%.2f meta=%.2f main=%.2f ag=%.2f tail=%.2f\n",
                    weights_->rank(), B, K, C_pad, int(had_seed), int(had_hfd), h_dspark_miss_slots_.size(),
                    dspark_profile_.hits, dspark_profile_.captures, dspark_profile_.eager,
                    dspark_profile_.failures, int(prep.valid), prep.us[0], prep.us[1], prep.us[2],
                    prep.us[3], prep.us[4], prep.us[5], prep.us[6], prep.us[7]);
            }
        };
        stamp(4);
        // ONE contiguous pinned D2H + ONE host sync for the ENTIRE DSpark draft!
        if (use_gumbel_top8) {
            if (queueing) {
                auto* mapped = &d_c1_->ring[pipe->sequence & 1];
                // Workers may receive a continuation directly, without a draft RPC.
                record_p28a_cont_ctx();
                c1_pipe::publish_draft<><<<1, 1, 0, stream_>>>(d_top8_out, K, K + y_count, mapped, pipe->sequence);
                if (!check_cuda(cudaGetLastError(), "C1 publish proposals", err_out)) return false;
                inflight_win_guard.disarm();
                return true;
            }
            if (!check_cuda(cudaMemcpyAsync(h_top8_out, d_top8_out,
                                            (static_cast<size_t>(B) * K + y_count) * sizeof(*h_top8_out),
                                            cudaMemcpyDeviceToHost, stream_), "D2H dspark top8 full", err_out) ||
                !start_seam_prefetch(err_out) || // layer 0 weights, while the host plans the verify batch
                !sync_decode_output_stream("sync dspark top8 full block", err_out)) {
                return false;
            }
            const auto& check = comm_.check_fault;
            if (check && !check()) {
                if (err_out) *err_out = "TP4 comm/ring fault detected after DSpark Top-8 draft sync";
                return false;
            }
            prologue_commit_guard.retire_success();
            inflight_win_guard.retire_synced();
            finish_profile();
            unpack_top8_draft(h_top8_out, B, K, out_draft_tokens, has_conf ? out_conf : nullptr);
            record_p28a_cont_ctx();
            return draft_experts_ok(err_out);
        }
        const auto* d_final_pack = use_tp4_ring_graph ? d_out_all : d_pack;
        if (!check_cuda(cudaMemcpyAsync(h_pack, d_final_pack,
                                        static_cast<size_t>(B) * K * sizeof(dspark_int8::DsparkStepOut),
                                        cudaMemcpyDeviceToHost, stream_), "D2H dspark full pack", err_out)) {
            return false;
        }
        if (extract_sparse_support) {
            const int sp_w = use_tp4_ring_graph ? weights_->world_size() : 1;
            const void* d_sp_src = use_tp4_ring_graph ? d_dspark_sparse_gather_ : d_dspark_sparse_local_;
            const size_t sp_copy_bytes =
                static_cast<size_t>(sp_w * K) * sizeof(ds41::gumbel_top8::RankTop12LseCand);
            if (!check_cuda(cudaMemcpyAsync(h_dspark_sparse_gather_, d_sp_src, sp_copy_bytes,
                                            cudaMemcpyDeviceToHost, stream_),
                            "D2H dspark sparse support full", err_out)) {
                return false;
            }
        }
        if ((p19c_qmix_eff &&
             !check_cuda(cudaMemcpyAsync(h_p19c_step_out_, d_p19c_step_out_,
                                         static_cast<size_t>(B) * K * sizeof(ds41::propcal_p19c::DsparkP19cStepOut),
                                         cudaMemcpyDeviceToHost, stream_), "D2H p19c step_out", err_out)) ||
            (p19c_5x4_eff && !p19c_qmix_eff &&
             !check_cuda(cudaMemcpyAsync(h_p19c_h_buckets_, d_p19c_h_buckets_,
                                         static_cast<size_t>(B) * K * sizeof(uint8_t),
                                         cudaMemcpyDeviceToHost, stream_), "D2H p19c h_buckets", err_out)) ||
            !sync_decode_output_stream("sync dspark full block", err_out)) {
            return false;
        }
        if (comm_.check_fault && !comm_.check_fault()) {
            if (err_out) *err_out = "TP4 comm/ring fault detected after DSpark draft sync";
            return false;
        }
        prologue_commit_guard.retire_success();
        inflight_win_guard.retire_synced();
        finish_profile();
        if (extract_sparse_support) {
            finalize_last_draft_sparse_support(K, use_tp4_ring_graph ? weights_->world_size() : 1);
        }
        for (int j = 0; j < K; ++j) {
            for (int bi = 0; bi < B; ++bi) {
                const auto& o = h_pack[j * B + bi];
                out_draft_tokens[static_cast<size_t>(bi) * K + j] = o.token_id;
                if (has_conf) {
                    out_conf[static_cast<size_t>(bi) * K + j] = o.conf;
                }
            }
        }
        if (p19c_qmix_eff) {
            p19c_last_step_valid_ = true;
            p19c_last_B_ = B;
            p19c_last_K_ = K;
        } else if (p19c_5x4_eff && h_p19c_step_out_ && h_p19c_h_buckets_) {
            for (int j = 0; j < K; ++j) {
                for (int bi = 0; bi < B; ++bi) {
                    ds41::propcal_p19c::DsparkP19cStepOut po{};
                    const auto& o = h_pack[j * B + bi];
                    po.token_id   = o.token_id;
                    po.dspark_tok = o.token_id;
                    po.sam_tok    = -1;
                    po.sam_kind   = 0u;
                    po.h_bucket   = h_p19c_h_buckets_[j * B + bi];
                    po.conf       = o.conf;
                    h_p19c_step_out_[j * B + bi] = po;
                }
            }
            p19c_last_step_valid_ = true;
            p19c_last_B_ = B;
            p19c_last_K_ = K;
        }
        return draft_experts_ok(err_out);
    }

    // 3-4. Fallback path (`DS41_RING_DIRECT=0`, `DS41_DSPARK_RING_GRAPH=0`, or `B > B_chunk`):
    //      Flush any deferred batch window commit + upload draft metadata, then run body + rollout.
    if (pending_batch_win_commit_) {
        if (!flush_pending_batch_win_commit(
                err_out, ds41::multislot_sync::BatchWinFlushReason::DraftNonPrologue)) {
            return false;
        }
    }
    if (!upload_legacy_draft_meta()) return false;
    stamp(1);
    bool launched_body_graph = false;
    const uint32_t saved_body_comm_seq = comm_seq_;
    if (dspark_graph_allowed) {
        dspark_body_graphs_.advance_capture_step();
        const uint64_t gkey =
            (static_cast<uint64_t>(B) & 0xFFFFu) |
            ((static_cast<uint64_t>(blk) & 0xFFFFu) << 16) |
            ((static_cast<uint64_t>(body_needs_conf ? 1u : 0u)) << 32) |
            ((static_cast<uint64_t>(mtp2_prune_active ? n_base : 0) & 0x3Fu) << 33) |
            ((static_cast<uint64_t>(kflags) & 0xFFu) << 40) |
            ((static_cast<uint64_t>(p17f_on ? 1u : 0u)) << 48) |
            ((static_cast<uint64_t>(p20a_flags) & 0xFFu) << 49);
        cudaGraphExec_t cached_body = nullptr;
        if (dspark_body_graphs_.find(gkey, cached_body)) {
            if (!check_cuda(cudaGraphLaunch(cached_body, stream_), "cudaGraphLaunch dspark body", err_out)) {
                return false;
            }
            launched_body_graph = true;
        } else if (dspark_body_graphs_.should_capture_on_miss(gkey, B)) {
            cudaError_t cap_begin = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
            std::string cap_err;
            if (cap_begin == cudaSuccess) {
                const bool body_ok = run_dspark_body_eager(B, blk, body_needs_conf, &cap_err);
                comm_seq_ = saved_body_comm_seq;
                cudaGraph_t graph = nullptr;
                cudaError_t cap_end = cudaStreamEndCapture(stream_, &graph);
                if (body_ok && cap_end == cudaSuccess && graph != nullptr) {
                    cudaGraphExec_t new_exec = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                    cudaError_t inst_err = cudaGraphInstantiate(&new_exec, graph, graph_instantiate_flags());
#else
                    cudaError_t inst_err = cudaGraphInstantiate(&new_exec, graph, nullptr, nullptr, 0);
#endif
                    (void)cudaGraphDestroy(graph);
                    if (inst_err == cudaSuccess && new_exec != nullptr) {
                        dspark_body_graphs_.insert(gkey, B, new_exec);
                        if (!check_cuda(cudaGraphLaunch(new_exec, stream_), "cudaGraphLaunch new dspark body", err_out)) {
                            return false;
                        }
                        launched_body_graph = true;
                    } else {
                        (void)cudaGetLastError();
                    }
                } else {
                    if (graph != nullptr) (void)cudaGraphDestroy(graph);
                    (void)cudaGetLastError();
                }
            } else {
                (void)cudaGetLastError();
            }
            if (!launched_body_graph) {
                dspark_body_graphs_.record_capture_failure(gkey);
                log_draft_capture_failure(weights_->rank(), "drafter body", B, cap_err);
                if (h_dspark_stamps_) ++dspark_profile_.failures;
            }
        }
    }
    if (h_dspark_stamps_) ++dspark_profile_.eager;
    if (!launched_body_graph) {
        const bool body_ok = run_dspark_body_eager(B, blk, body_needs_conf, err_out);
        if (dspark_graph_allowed) comm_seq_ = saved_body_comm_seq;
        if (!body_ok) {
            return false;
        }
    }

    for (int b0 = 0; b0 < B; b0 += B_chunk) {
        const int bc = std::min(B_chunk, B - b0);
        const int rows_head = bc * n_base;
        float* d_draft_out_chunk = need_draft_logits_buf
            ? (d_draft_logits_local_ + static_cast<size_t>(b0 * K) * static_cast<size_t>(V_local))
            : nullptr;

        // Upload seeds, temps, top_ps, base positions (`anchor_pos + 1`), and initial `prev_tok` ONCE per chunk (pinned H2D!)
        for (int bi = 0; bi < bc; ++bi) {
            h_dspark_seeds_[bi] = sample_params ? sample_params[b0 + bi].seed : 0ULL;
            h_dspark_temps_[bi] = sample_params ? sample_params[b0 + bi].temperature : 0.0f;
            h_dspark_spos_[bi]  = static_cast<uint64_t>(anchor_positions[b0 + bi] + 1);
            h_dspark_prev_[bi]  = input_tokens[b0 + bi];
            if (use_gumbel_top8) {
                h_dspark_top_ps_[bi] = sample_params ? sample_params[b0 + bi].top_p : 1.0f;
            }
        }
        if (!check_cuda(cudaMemcpyAsync(d_sample_seeds_, h_dspark_seeds_, static_cast<size_t>(bc) * sizeof(uint64_t),
                                        cudaMemcpyHostToDevice, stream_), "H2D dspark seeds", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_sample_temps_, h_dspark_temps_, static_cast<size_t>(bc) * sizeof(float),
                                        cudaMemcpyHostToDevice, stream_), "H2D dspark temps", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_sample_pos_, h_dspark_spos_, static_cast<size_t>(bc) * sizeof(uint64_t),
                                        cudaMemcpyHostToDevice, stream_), "H2D dspark pos", err_out) ||
            (use_gumbel_top8 &&
             !check_cuda(cudaMemcpyAsync(d_sample_top_ps_, h_dspark_top_ps_, static_cast<size_t>(bc) * sizeof(float),
                                         cudaMemcpyHostToDevice, stream_), "H2D dspark top_ps", err_out))) {
            return false;
        }
        if (has_markov || has_conf || hfd_active || p25b_sp_eff) {
            if (!check_cuda(cudaMemcpyAsync(d_dspark_prev_toks_, h_dspark_prev_, static_cast<size_t>(bc) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream_), "H2D dspark prev0", err_out)) {
                return false;
            }
        }

        if (single_rank || use_tp4_ring_graph) {
            if (!run_chunk_head_and_rollout(b0, bc, use_tp4_ring_graph, err_out)) {
                return false;
            }
            stamp(4);
            if (use_gumbel_top8) {
                if (!check_cuda(cudaMemcpyAsync(h_top8_out, d_top8_out,
                                                static_cast<size_t>(bc) * K * sizeof(ds41::gumbel_top8::DsparkTop8Out),
                                                cudaMemcpyDeviceToHost, stream_), "D2H dspark top8 all", err_out) ||
                    !check_cuda(cudaStreamSynchronize(stream_), "sync dspark top8 block", err_out)) {
                    return false;
                }
                if (comm_.check_fault && !comm_.check_fault()) {
                    if (err_out) *err_out = "TP4 comm/ring fault detected after DSpark Top-8 draft sync";
                    return false;
                }
                if (b0 == 0) {
                    last_draft_top8_valid_ = true;
                    last_draft_top8_K_     = K;
                    last_draft_top8_B_     = B;
                    last_draft_top8_is_pi_ = false;
                    last_draft_top16_pi1_.assign(static_cast<size_t>(B) * static_cast<size_t>(K), 0.0f);
                    last_draft_top16_is_pi_.assign(static_cast<size_t>(B), 0u);
                }
                for (int j = 0; j < K; ++j) {
                    for (int bi = 0; bi < bc; ++bi) {
                        const auto& o = h_top8_out[j * bc + bi];
                        out_draft_tokens[static_cast<size_t>(b0 + bi) * K + j] = o.primary_id;
                        if (has_conf) {
                            out_conf[static_cast<size_t>(b0 + bi) * K + j] = o.conf;
                        }
                        last_draft_top16_pi1_[static_cast<size_t>(b0 + bi) * K + j] = o.p_top1;
                        if (j == 0) {
                            last_draft_top16_is_pi_[static_cast<size_t>(b0 + bi)] = o.is_gumbel_posterior() ? 1u : 0u;
                        }
                        if (b0 == 0 && bi == 0) {
                            last_draft_top8_prim_[j] = o.primary_id;
                            last_draft_top8_alt_[j]  = o.fork_alt_id;
                            last_draft_top8_alt2_[j] = o.fork2_alt_id;
                            last_draft_top8_p1_[j]   = static_cast<double>(o.p_top1);
                            last_draft_top8_p2_[j]   = static_cast<double>(o.p_top2);
                            last_draft_top8_p3_[j]   = static_cast<double>(o.p_top3);
                            if (j == 0) last_draft_top8_is_pi_ = o.is_gumbel_posterior();
                        }
                    }
                }
            } else {
                const auto* d_final_pack = use_tp4_ring_graph ? d_out_all : d_pack;
                if (!check_cuda(cudaMemcpyAsync(h_pack, d_final_pack,
                                                static_cast<size_t>(bc) * K * sizeof(dspark_int8::DsparkStepOut),
                                                cudaMemcpyDeviceToHost, stream_), "D2H dspark pack all", err_out)) {
                    return false;
                }
                if (extract_sparse_support && b0 == 0) {
                    const int sp_w = use_tp4_ring_graph ? weights_->world_size() : 1;
                    const void* d_sp_src = use_tp4_ring_graph ? d_dspark_sparse_gather_ : d_dspark_sparse_local_;
                    const size_t sp_copy_bytes =
                        static_cast<size_t>(sp_w * K) * sizeof(ds41::gumbel_top8::RankTop12LseCand);
                    if (!check_cuda(cudaMemcpyAsync(h_dspark_sparse_gather_, d_sp_src, sp_copy_bytes,
                                                    cudaMemcpyDeviceToHost, stream_),
                                    "D2H dspark sparse support chunk", err_out)) {
                        return false;
                    }
                }
                if ((p19c_qmix_eff && b0 == 0 &&
                     !check_cuda(cudaMemcpyAsync(h_p19c_step_out_, d_p19c_step_out_,
                                                 static_cast<size_t>(bc) * K * sizeof(ds41::propcal_p19c::DsparkP19cStepOut),
                                                 cudaMemcpyDeviceToHost, stream_), "D2H p19c step_out chunk", err_out)) ||
                    (p19c_5x4_eff && !p19c_qmix_eff && b0 == 0 &&
                     !check_cuda(cudaMemcpyAsync(h_p19c_h_buckets_, d_p19c_h_buckets_,
                                                 static_cast<size_t>(bc) * K * sizeof(uint8_t),
                                                 cudaMemcpyDeviceToHost, stream_), "D2H p19c h_buckets chunk", err_out)) ||
                    !check_cuda(cudaStreamSynchronize(stream_), "sync dspark block", err_out)) {
                    return false;
                }
                if (comm_.check_fault && !comm_.check_fault()) {
                    if (err_out) *err_out = "TP4 comm/ring fault detected after DSpark draft sync";
                    return false;
                }
                if (extract_sparse_support && b0 == 0) {
                    finalize_last_draft_sparse_support(K, use_tp4_ring_graph ? weights_->world_size() : 1);
                }
                for (int j = 0; j < K; ++j) {
                    for (int bi = 0; bi < bc; ++bi) {
                        const auto& o = h_pack[j * bc + bi];
                        out_draft_tokens[static_cast<size_t>(b0 + bi) * K + j] = o.token_id;
                        if (has_conf) {
                            out_conf[static_cast<size_t>(b0 + bi) * K + j] = o.conf;
                        }
                    }
                }
                if (b0 == 0 && bc == B) {
                    if (p19c_qmix_eff) {
                        p19c_last_step_valid_ = true;
                        p19c_last_B_ = B;
                        p19c_last_K_ = K;
                    } else if (p19c_5x4_eff && h_p19c_step_out_ && h_p19c_h_buckets_) {
                        for (int j = 0; j < K; ++j) {
                            for (int bi = 0; bi < B; ++bi) {
                                ds41::propcal_p19c::DsparkP19cStepOut po{};
                                const auto& o = h_pack[j * B + bi];
                                po.token_id   = o.token_id;
                                po.dspark_tok = o.token_id;
                                po.sam_tok    = -1;
                                po.sam_kind   = 0u;
                                po.h_bucket   = h_p19c_h_buckets_[j * B + bi];
                                po.conf       = o.conf;
                                h_p19c_step_out_[j * B + bi] = po;
                            }
                        }
                        p19c_last_step_valid_ = true;
                        p19c_last_B_ = B;
                        p19c_last_K_ = K;
                    }
                }
            }
        } else {
            stamp(2);
            if (h_dspark_stamps_) dspark_profile_.host_steps += K;
            // Host-sync TP4 fallback (`DS41_RING_DIRECT=0` or `DS41_DSPARK_RING_GRAPH=0`):
            const __nv_bfloat16* d_head_in = nullptr;
            if (blk == n_base || mtp2_prune_active || B == 1) {
                d_head_in = d_x_norm_ + static_cast<size_t>(b0 * n_base) * H;
            } else {
                rt_dspark_gather_bk_hidden_kernel<<<dim3((H + 255) / 256, rows_head), 256, 0, stream_>>>(
                    d_x_norm_, d_dspark_head_x_, b0, bc, blk, n_base, H);
                d_head_in = d_dspark_head_x_;
            }
            if (b2_active) {
                ds41::b2::project<><<<dim3(ds41::b2::C, rows_head), 256, 0, stream_>>>(
                    d_b2_weights_, d_head_in, d_b2_ctx_);
                // Host-collective fallback only. Piggyback on its existing stream sync.
                if (!check_cuda(cudaMemcpyAsync(h_b2_ctx_, d_b2_ctx_,
                        static_cast<size_t>(rows_head) * ds41::b2::C * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_), "B2 host context", err_out)) return false;
            }
            if (res16_active) {
                ds41::res16::launch_res16_project_ctx(
                    res16_adapter_, res16_scratch_, d_head_in, rows_head, stream_);
                if (res16_fuse_in_head) {
                    ds41::res16::launch_res16_mlp_all_rows(
                        res16_adapter_, res16_scratch_, rows_head, n_base, stream_);
                }
            }
            bool used_fast_head = false;
            if (svd_head) {
                used_fast_head = dspark_svd::launch_dspark_svd_head(
                    d_head_in, *svd_head, dspark_svd_scratch_, d_logits_local_,
                    rows_head, V_local, H, svd_rescore_k,
                    int8_head ? int8_head->w_int8 : nullptr,
                    int8_head ? int8_head->row_scale : nullptr,
                    (hw.dtype == ds41::pack::DTYPE_BF16) ? static_cast<const __nv_bfloat16*>(hw.data) : nullptr,
                    stream_,
                    (int8_head && int8_head->split_nibble));
            }
            if (!used_fast_head && int4_head.valid()) {
                used_fast_head = dspark_int8::launch_dspark_int4_head(
                    d_head_in, int4_head, d_logits_local_, rows_head, V_local, H, stream_);
            }
            if (!used_fast_head && int8_head) {
                if (int8_head->split_nibble) {
                    ds41::cert_p17c::cuda::p17c_cert_split_wide_yhat_kernel<<<dim3((V_local + 63) / 64, (rows_head + 15) / 16), 256, 0, stream_>>>(
                        d_head_in, int8_head->hi4_plane(), int8_head->lo4_plane(),
                        int8_head->row_scale, d_logits_local_, rows_head, V_local, H);
                    used_fast_head = true;
                } else {
                    used_fast_head = launch_proposal_int8(d_head_in, rows_head);
                    if ((use_packed7 || use_g16_head) && !used_fast_head) {
                        if (err_out) *err_out = "Invalid DSpark packed7 launch";
                        return false;
                    }
                }
            }
            if (!used_fast_head) {
                launch_linear_dense<false, 0>(
                    d_head_in, hw.data, hw.dtype, d_logits_local_, rows_head, V_local, H, 1.0f, nullptr, stream_);
            }
            if (!has_markov) {
                const size_t total_l = static_cast<size_t>(rows_head) * static_cast<size_t>(V_local);
                const unsigned int g = static_cast<unsigned int>(std::min<size_t>(256u, (total_l + 255u) / 256u));
                if (use_dev_scales) {
                    rt_scale_f32_inplace_devscale_kernel<<<g, 256, 0, stream_>>>(
                        d_logits_local_, total_l,
                        static_cast<const ds41::spec_fork::DeviceProposalScales*>(d_proposal_scales_));
                } else if (dspark_base_scale != 1.0f) {
                    rt_scale_f32_inplace_kernel<<<g, 256, 0, stream_>>>(d_logits_local_, total_l, dspark_base_scale);
                }
            }

            if (use_causal_refiner) {
                ds41::causal_refiner::launch_precompute_ctx(
                    causal_refiner_w_, causal_refiner_scratch_, d_head_in, bc, stream_);
            }
            stamp(3);
            if (p25b_sp_eff) {
                const int tpb = std::min(256, std::max(1, bc));
                const int g   = (bc + tpb - 1) / tpb;
                rt_p25b_sam_soft_prior_init_ctx_kernel<<<g, tpb, 0, stream_>>>(
                    d_p25b_sp_tbls_ + b0, d_p25b_sp_ctx_, d_p25b_sp_ctx_len_, bc);
            }

            for (int j = 0; j < K; ++j) {
                if (j > 0 && (has_markov || has_conf || hfd_active || p25b_sp_eff)) {
                    if (!check_cuda(cudaMemcpyAsync(d_dspark_prev_toks_, h_dspark_prev_,
                                                    static_cast<size_t>(bc) * sizeof(int32_t),
                                                    cudaMemcpyHostToDevice, stream_), "H2D dspark prev", err_out)) {
                        return false;
                    }
                }
                const float* conf_ptr = has_conf ? d_dspark_conf_ : nullptr;
                if (use_gumbel_top8) {
                    if (use_causal_refiner) {
                        ds41::causal_refiner::launch_step(
                            causal_refiner_w_, causal_refiner_scratch_, d_dspark_prev_toks_,
                            static_cast<const __nv_bfloat16*>(eff_mk_embed.data), eff_mk_embed.rows,
                            static_cast<const __nv_bfloat16*>(ew.data), ew.rows,
                            has_conf ? d_dspark_conf_ : nullptr,
                            bc, j, stream_);
                        const int j_base = (j < kDsparkBlockSize) ? j : (kDsparkBlockSize - 1);
                        if (p17f_on) {
                            ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                                d_logits_local_, causal_refiner_scratch_.d_trivial_idx,
                                causal_refiner_scratch_.d_q_bf16, bc,
                                static_cast<const __nv_bfloat16*>(eff_mk_head.data), eff_mk_head.rows,
                                d_sample_temps_, d_part_top12,
                                bc, K, j, V_local, vocab_off, D_mk, n_ctas, asym_k_local, stream_,
                                d_draft_out_chunk, 1.0f, causal_refiner_w_.h_logit_scale[j],
                                n_base, j_base, causal_refiner_scratch_.d_bs_scaled,
                                nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, d_sample_seeds_, d_sample_pos_, hybrid_k_race);
                            ds41::dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(
                                d_part_top12, d_top12_local, bc, n_ctas, 0, asym_k_local, stream_,
                                d_sample_seeds_, d_sample_pos_, d_sample_temps_, j, hybrid_k_race);
                        } else {
                            dspark_int8::launch_dspark_markov_asym_lse_clean_batched(
                                d_logits_local_, causal_refiner_scratch_.d_trivial_idx,
                                causal_refiner_scratch_.d_q_bf16, bc,
                                static_cast<const __nv_bfloat16*>(eff_mk_head.data), eff_mk_head.rows,
                                d_sample_temps_, d_part_top12,
                                bc, K, j, V_local, vocab_off, D_mk, n_ctas, asym_k_local, stream_,
                                d_draft_out_chunk, 1.0f, causal_refiner_w_.h_logit_scale[j],
                                n_base, j_base, causal_refiner_scratch_.d_bs_scaled);
                            dspark_int8::launch_dspark_asym_lse_final_pack(
                                d_part_top12, d_top12_local, bc, n_ctas, 0, asym_k_local, stream_);
                        }
                    } else {
                        if (has_conf) {
                            const __nv_bfloat16* conf_x_pre = dspark_conf_x_pre_ptr_ ? dspark_conf_x_pre_ptr_ : d_h4_b_;
                            rt_dspark_confidence_step_kernel<<<bc, 256, 0, stream_>>>(
                                conf_x_pre + static_cast<size_t>(b0 * conf_stride_blk) * H, d_dspark_prev_toks_,
                                has_markov ? eff_mk_embed.data : nullptr,
                                eff_mk_embed.dtype, eff_mk_embed.rows, D_mk,
                                eff_conf_proj.data, eff_conf_proj.dtype, conf_proj_len,
                                d_dspark_conf_, bc, conf_stride_blk, j, H);
                        }
                        if (res16_fuse_in_markov) {
                            const int j_r16 = (j < n_base) ? j : (n_base - 1);
                            ds41::res16::launch_res16_mlp_step(
                                res16_adapter_, res16_scratch_,
                                has_conf ? d_dspark_conf_ : nullptr, nullptr, nullptr,
                                bc, n_base, j, j_r16, stream_,
                                d_dspark_prev_toks_, res16_mk_embed_ptr, res16_mk_embed_rows);
                        }
                        if (use_fused_markov_argmax_eff_r16) {
                            launch_hfd_step(d_head_in, b0, bc, j);
                            const bool use_r16_u = res16_fuse_in_markov && !res16_adapter_.all_lambdas_zero;
                            const float* step_cB = nullptr;
                            const float* step_cM = nullptr;
                            float step_bs = 1.0f;
                            float step_ms = 1.0f;
                            resolve_p25b_step_scales(
                                b0, bc,
                                res16_v2_scales ? res16_scratch_.d_cB : nullptr,
                                res16_v2_scales ? res16_scratch_.d_cM : nullptr,
                                step_cB, step_cM, step_bs, step_ms);
                            launch_p25b_sp_step(b0, bc, j, step_cB, step_bs);
                            if (p17f_on) {
                                ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                                    d_logits_local_, d_dspark_prev_toks_,
                                    static_cast<const __nv_bfloat16*>(eff_mk_embed.data), eff_mk_embed.rows,
                                    static_cast<const __nv_bfloat16*>(eff_mk_head.data), eff_mk_head.rows,
                                    d_sample_temps_, d_part_top12,
                                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, asym_k_local, stream_,
                                    d_draft_out_chunk,
                                    step_bs, step_ms,
                                    -1, -1, step_cB,
                                    use_r16_u ? res16_adapter_.d_u_rank : nullptr,
                                    use_r16_u ? res16_scratch_.d_h      : nullptr,
                                    use_r16_u ? res16_scratch_.d_lam    : nullptr,
                                    mk_i8_w, mk_i8_sc, step_cM,
                                    d_sample_seeds_, d_sample_pos_, hybrid_k_race);
                                ds41::dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(
                                    d_part_top12, d_top12_local, bc, n_ctas, 0, asym_k_local, stream_,
                                    d_sample_seeds_, d_sample_pos_, d_sample_temps_, j, hybrid_k_race);
                            } else {
                                dspark_int8::launch_dspark_markov_asym_lse_clean_batched(
                                    d_logits_local_, d_dspark_prev_toks_,
                                    static_cast<const __nv_bfloat16*>(eff_mk_embed.data), eff_mk_embed.rows,
                                    static_cast<const __nv_bfloat16*>(eff_mk_head.data), eff_mk_head.rows,
                                    d_sample_temps_, d_part_top12,
                                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, asym_k_local, stream_,
                                    d_draft_out_chunk,
                                    step_bs, step_ms,
                                    -1, -1, step_cB,
                                    use_r16_u ? res16_adapter_.d_u_rank : nullptr,
                                    use_r16_u ? res16_scratch_.d_h      : nullptr,
                                    use_r16_u ? res16_scratch_.d_lam    : nullptr,
                                    mk_i8_w, mk_i8_sc, step_cM);
                                dspark_int8::launch_dspark_asym_lse_final_pack(
                                    d_part_top12, d_top12_local, bc, n_ctas, 0, asym_k_local, stream_);
                            }
                        } else {
                            if (has_markov) {
                                if (use_dev_scales) {
                                    rt_dspark_markov_add_devscale_kernel<<<dim3((V_local + 3) / 4, bc), dim3(32, 4), 0, stream_>>>(
                                        d_logits_local_, d_dspark_prev_toks_,
                                        eff_mk_embed.data, eff_mk_embed.dtype, eff_mk_embed.rows,
                                        eff_mk_head.data, eff_mk_head.dtype, eff_mk_head.rows,
                                        bc, K, j, V_local, vocab_off, D_mk,
                                        static_cast<const ds41::spec_fork::DeviceProposalScales*>(d_proposal_scales_));
                                } else {
                                    rt_dspark_markov_add_kernel<<<dim3((V_local + 3) / 4, bc), dim3(32, 4), 0, stream_>>>(
                                        d_logits_local_, d_dspark_prev_toks_,
                                        eff_mk_embed.data, eff_mk_embed.dtype, eff_mk_embed.rows,
                                        eff_mk_head.data, eff_mk_head.dtype, eff_mk_head.rows,
                                        bc, K, j, V_local, vocab_off, D_mk, dspark_base_scale, dspark_mk_scale);
                                }
                            }
                            launch_hfd_step(d_head_in, b0, bc, j);
                            launch_p25b_sp_step(b0, bc, j, nullptr, 1.0f);
                            if (res16_fuse_in_markov) {
                                ds41::res16::launch_res16_add_logits_fallback(
                                    res16_adapter_, res16_scratch_, d_logits_local_, bc, K, j, V_local, stream_);
                            }
                            dspark_int8::launch_dspark_local_asym_lse_strided_pack(
                                d_logits_local_, d_sample_temps_, d_top12_local, bc, K, j, V_local, vocab_off, 0,
                                asym_k_local, stream_, d_sample_seeds_, d_sample_pos_, hybrid_k_race);
                        }
                    }

                    if (j + 1 == K) stamp(4);
                    const size_t top12_bytes = static_cast<size_t>(bc) * sizeof(ds41::gumbel_top8::RankTop12LseCand);
                    if (!check_cuda(cudaMemcpyAsync(h_top12_local, d_top12_local, top12_bytes,
                                                    cudaMemcpyDeviceToHost, stream_), "D2H dspark top12", err_out) ||
                        (has_conf && h_dspark_conf_ &&
                         !check_cuda(cudaMemcpyAsync(h_dspark_conf_, d_dspark_conf_, static_cast<size_t>(bc) * sizeof(float),
                                                     cudaMemcpyDeviceToHost, stream_), "D2H dspark conf", err_out)) ||
                        !check_cuda(cudaStreamSynchronize(stream_), "sync dspark top12 step", err_out)) {
                        return false;
                    }
                    if (comm_.check_fault && !comm_.check_fault()) {
                        if (err_out) *err_out = "TP4 comm/ring fault detected after DSpark Asym12+2+1+1 step sync";
                        return false;
                    }
                    const int W = weights_->world_size();
                    if (static_cast<size_t>(W) * static_cast<size_t>(bc) > h_dspark_top4_all_.size()) {
                        h_dspark_top4_all_.resize(static_cast<size_t>(W) * static_cast<size_t>(bc));
                    }
                    const uint32_t seq = comm_seq_++;
                    if (!comm_.allgather_host_small ||
                        !comm_.allgather_host_small(h_top12_local, h_dspark_top4_all_.data(), top12_bytes, seq)) {
                        if (err_out) *err_out = "TP4 allgather_host_small failed during DSpark Asym12+2+1+1 Top-16+LSE draft";
                        return false;
                    }
                    if (b0 == 0 && j == 0) {
                        last_draft_top8_valid_ = true;
                        last_draft_top8_K_     = K;
                        last_draft_top8_B_     = B;
                        last_draft_top8_is_pi_ = false;
                        last_draft_top16_pi1_.assign(static_cast<size_t>(B) * static_cast<size_t>(K), 0.0f);
                        last_draft_top16_is_pi_.assign(static_cast<size_t>(B), 0u);
                    }
                    for (int bi = 0; bi < bc; ++bi) {
                        ds41::gumbel_top8::RankTop12LseCand ranks[ds41::gumbel_top8::kTop8Ranks];
                        const int w_eff = std::min(W, ds41::gumbel_top8::kTop8Ranks);
                        for (int r = 0; r < w_eff; ++r) {
                            ranks[r] = h_dspark_top4_all_[static_cast<size_t>(r) * bc + bi];
                        }
                        ds41::SampleParams sp{};
                        sp.seed        = h_dspark_seeds_[bi];
                        sp.temperature = h_dspark_temps_[bi];
                        sp.top_p       = h_dspark_top_ps_[bi];
                        sp.top_k       = 0;
                        const uint64_t seq_pos = h_dspark_spos_[bi] + static_cast<uint64_t>(j);
                        const float conf_j = (has_conf && h_dspark_conf_) ? h_dspark_conf_[bi] : -1.0f;
                        const auto pick = (b2_active && sp.temperature == 1.f)
                            ? ds41::b2::pick(b2_adapter_, h_b2_ctx_ + (bi * n_base + j) * ds41::b2::C,
                                             ranks, w_eff, sp.seed, seq_pos, j)
                            : ds41::gumbel_top8::pick_top16_lse(
                                ranks, w_eff, sp.seed, seq_pos, sp, gumbel_top8_cfg_,
                                ds41::bverify::SpecVerifyMode::Gumbel, conf_j, j);
                        out_draft_tokens[static_cast<size_t>(b0 + bi) * K + j] = pick.primary_id;
                        if (has_conf) {
                            out_conf[static_cast<size_t>(b0 + bi) * K + j] = conf_j;
                        }
                        h_dspark_prev_[bi] = pick.primary_id;
                        last_draft_top16_pi1_[static_cast<size_t>(b0 + bi) * K + j] = static_cast<float>(pick.pi_primary);
                        if (j == 0) {
                            last_draft_top16_is_pi_[static_cast<size_t>(b0 + bi)] = pick.is_gumbel_posterior;
                        }
                        if (b0 == 0 && bi == 0) {
                            last_draft_top8_prim_[j] = pick.primary_id;
                            last_draft_top8_alt_[j]  = pick.fork_alt_id;
                            last_draft_top8_alt2_[j] = pick.fork2_alt_id;
                            last_draft_top8_p1_[j]   = pick.pi_primary;
                            last_draft_top8_p2_[j]   = pick.pi_alt;
                            last_draft_top8_p3_[j]   = pick.pi_alt2;
                            if (j == 0) last_draft_top8_is_pi_ = (pick.is_gumbel_posterior != 0u);
                        }
                    }
                    continue;
                }
                if (use_causal_refiner) {
                    ds41::causal_refiner::launch_step(
                        causal_refiner_w_, causal_refiner_scratch_, d_dspark_prev_toks_,
                        static_cast<const __nv_bfloat16*>(eff_mk_embed.data), eff_mk_embed.rows,
                        static_cast<const __nv_bfloat16*>(ew.data), ew.rows,
                        has_conf ? d_dspark_conf_ : nullptr,
                        bc, j, stream_);
                    const int j_base = (j < kDsparkBlockSize) ? j : (kDsparkBlockSize - 1);
                    dspark_int8::launch_dspark_markov_argmax_batched(
                        d_logits_local_, causal_refiner_scratch_.d_trivial_idx,
                        causal_refiner_scratch_.d_q_bf16, bc,
                        static_cast<const __nv_bfloat16*>(eff_mk_head.data), eff_mk_head.rows,
                        d_sample_seeds_, d_sample_pos_, d_sample_temps_, gcouple,
                        d_dspark_part_s_, d_dspark_part_id_,
                        bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream_,
                        d_draft_out_chunk, 1.0f, causal_refiner_w_.h_logit_scale[j],
                        n_base, j_base, causal_refiner_scratch_.d_bs_scaled);
                    dspark_int8::dspark_argmax_final_pack_kernel<><<<bc, 64, 0, stream_>>>(
                        d_dspark_part_s_, d_dspark_part_id_, conf_ptr, d_pack, nullptr,
                        bc, n_ctas, 0);
                } else {
                    if (has_conf) {
                        const __nv_bfloat16* conf_x_pre = dspark_conf_x_pre_ptr_ ? dspark_conf_x_pre_ptr_ : d_h4_b_;
                        rt_dspark_confidence_step_kernel<<<bc, 256, 0, stream_>>>(
                            conf_x_pre + static_cast<size_t>(b0 * conf_stride_blk) * H, d_dspark_prev_toks_,
                            has_markov ? eff_mk_embed.data : nullptr,
                            eff_mk_embed.dtype, eff_mk_embed.rows, D_mk,
                            eff_conf_proj.data, eff_conf_proj.dtype, conf_proj_len,
                            d_dspark_conf_, bc, conf_stride_blk, j, H);
                    }
                    if (res16_fuse_in_markov) {
                        const int j_r16 = (j < n_base) ? j : (n_base - 1);
                        ds41::res16::launch_res16_mlp_step(
                            res16_adapter_, res16_scratch_,
                            has_conf ? d_dspark_conf_ : nullptr, nullptr, nullptr,
                            bc, n_base, j, j_r16, stream_,
                            d_dspark_prev_toks_, res16_mk_embed_ptr, res16_mk_embed_rows);
                    }
                    if (use_fused_markov_argmax_eff_r16) {
                        launch_hfd_step(d_head_in, b0, bc, j);
                        const bool use_r16_u = res16_fuse_in_markov && !res16_adapter_.all_lambdas_zero;
                        const float* step_cB = nullptr;
                        const float* step_cM = nullptr;
                        float step_bs = 1.0f;
                        float step_ms = 1.0f;
                        resolve_p25b_step_scales(
                            b0, bc,
                            res16_v2_scales ? res16_scratch_.d_cB : nullptr,
                            res16_v2_scales ? res16_scratch_.d_cM : nullptr,
                            step_cB, step_cM, step_bs, step_ms);
                        launch_p25b_sp_step(b0, bc, j, step_cB, step_bs);
                        dspark_int8::launch_dspark_markov_argmax_batched(
                            d_logits_local_, d_dspark_prev_toks_,
                            static_cast<const __nv_bfloat16*>(eff_mk_embed.data), eff_mk_embed.rows,
                            static_cast<const __nv_bfloat16*>(eff_mk_head.data), eff_mk_head.rows,
                            d_sample_seeds_, d_sample_pos_, d_sample_temps_, gcouple,
                            d_dspark_part_s_, d_dspark_part_id_,
                            bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream_,
                            d_draft_out_chunk,
                            step_bs, step_ms,
                            -1, -1, step_cB, step_cM, nullptr,
                            use_r16_u ? res16_adapter_.d_u_rank : nullptr,
                            use_r16_u ? res16_scratch_.d_h      : nullptr,
                            use_r16_u ? res16_scratch_.d_lam    : nullptr,
                            mk_i8_w, mk_i8_sc);
                        dspark_int8::dspark_argmax_final_pack_kernel<><<<bc, 64, 0, stream_>>>(
                            d_dspark_part_s_, d_dspark_part_id_, conf_ptr, d_pack, nullptr,
                            bc, n_ctas, 0);
                    } else {
                        if (has_markov) {
                            if (use_dev_scales) {
                                rt_dspark_markov_add_devscale_kernel<<<dim3((V_local + 3) / 4, bc), dim3(32, 4), 0, stream_>>>(
                                    d_logits_local_, d_dspark_prev_toks_,
                                    eff_mk_embed.data, eff_mk_embed.dtype, eff_mk_embed.rows,
                                    eff_mk_head.data, eff_mk_head.dtype, eff_mk_head.rows,
                                    bc, K, j, V_local, vocab_off, D_mk,
                                    static_cast<const ds41::spec_fork::DeviceProposalScales*>(d_proposal_scales_));
                            } else {
                                rt_dspark_markov_add_kernel<<<dim3((V_local + 3) / 4, bc), dim3(32, 4), 0, stream_>>>(
                                    d_logits_local_, d_dspark_prev_toks_,
                                    eff_mk_embed.data, eff_mk_embed.dtype, eff_mk_embed.rows,
                                    eff_mk_head.data, eff_mk_head.dtype, eff_mk_head.rows,
                                    bc, K, j, V_local, vocab_off, D_mk, dspark_base_scale, dspark_mk_scale);
                            }
                        }
                        launch_hfd_step(d_head_in, b0, bc, j);
                        launch_p25b_sp_step(b0, bc, j, nullptr, 1.0f);
                        if (res16_fuse_in_markov) {
                            ds41::res16::launch_res16_add_logits_fallback(
                                res16_adapter_, res16_scratch_, d_logits_local_, bc, K, j, V_local, stream_);
                        }
                        dspark_int8::dspark_local_argmax_strided_pack_kernel<><<<bc, 256, 0, stream_>>>(
                            d_logits_local_, d_sample_seeds_, d_sample_pos_, d_sample_temps_, gcouple,
                            conf_ptr, d_pack, nullptr, bc, K, j, V_local, vocab_off, 0);
                    }
                }

                if (j + 1 == K) stamp(4);
                if (!check_cuda(cudaMemcpyAsync(h_pack, d_pack,
                                                static_cast<size_t>(bc) * sizeof(dspark_int8::DsparkStepOut),
                                                cudaMemcpyDeviceToHost, stream_), "D2H dspark pack", err_out) ||
                    !check_cuda(cudaStreamSynchronize(stream_), "sync dspark step", err_out)) {
                    return false;
                }
                if (comm_.check_fault && !comm_.check_fault()) {
                    if (err_out) *err_out = "TP4 comm/ring fault detected after DSpark draft sync";
                    return false;
                }
                for (int bi = 0; bi < bc; ++bi) {
                    h_dspark_cands_[bi].score = h_pack[bi].score;
                    h_dspark_cands_[bi].token_id = h_pack[bi].token_id;
                }
                const uint32_t seq = comm_seq_++;
                if (!reduce_lm_head_argmax(h_dspark_cands_.data(), bc, seq)) {
                    if (err_out) *err_out = "TP4 allreduce_argmax failed during DSpark draft";
                    return false;
                }
                for (int bi = 0; bi < bc; ++bi) {
                    const int32_t tok = h_dspark_cands_[bi].token_id;
                    out_draft_tokens[static_cast<size_t>(b0 + bi) * K + j] = tok;
                    if (has_conf) {
                        out_conf[static_cast<size_t>(b0 + bi) * K + j] = h_pack[bi].conf;
                    }
                    h_dspark_prev_[bi] = tok;
                }
            }
            if (need_draft_logits_buf && !use_causal_refiner && !use_fused_markov_argmax_eff_r16) {
                const size_t dst_off = static_cast<size_t>(b0 * K) * static_cast<size_t>(V_local);
                const size_t copy_bytes = static_cast<size_t>(rows_head) * static_cast<size_t>(V_local) * sizeof(float);
                if (!check_cuda(cudaMemcpyAsync(d_draft_logits_local_ + dst_off, d_logits_local_, copy_bytes,
                                                cudaMemcpyDeviceToDevice, stream_),
                                "D2D save_draft_logits", err_out)) {
                    return false;
                }
            }
        }
        if (h_dspark_stamps_) dspark_profile_.add_chunk(h_dspark_stamps_, b0 == 0, dsp.num_layers);
    }

    inflight_win_guard.retire_synced();
    record_p28a_cont_ctx();
    return draft_experts_ok(err_out);
}

// ============================================================================
// Zero-Extra-Layer Multi-Token Y-Tree Fork Continuation (`B == 1`)
//   Reuses ALREADY-COMPUTED `d_logits_local_` (`base_logits[jd+1 .. jd+L_cont]`)
//   from the immediately preceding `draft_dspark_block` call, running ONLY 1..2
//   Markov-head + Asym12+2+1+1 Top-16 Bayes steps starting from `prev_tok = alt_0`
//   at exact Philox4x32 positions `base_pos + jd + 1` and `base_pos + jd + 2`!
//   - ZERO extra `mtp.0..2` transformer layers
//   - ZERO extra LM-head GEMM
//   - ZERO extra CUDA graph variants
//   - 100% lockstep TP4 Rank 0..3 sync
// ============================================================================

bool Ds41Tp4Runtime::draft_dspark_fork_continuation(
    int32_t fork_depth,
    int32_t alt_tok,
    int32_t num_cont,
    int32_t base_pos,
    const ds41::SampleParams& sample_params,
    double gcouple,
    int32_t* out_cont_toks,
    double* out_cont_probs,
    std::string* err_out
) {
    (void)gcouple;
    if (!has_dspark() || !last_dspark_cont_ctx_.valid) {
        if (err_out) *err_out = "draft_dspark_fork_continuation requires valid preceding B=1 Shared-Gumbel draft_dspark_block";
        return false;
    }
    const auto& ctx = last_dspark_cont_ctx_;
    if (num_cont < 1 || num_cont > ds41::ytree_p28a::kMaxContSteps ||
        fork_depth < 0 || fork_depth + num_cont >= ctx.K ||
        alt_tok < 0 || base_pos < 0 || !out_cont_toks || !out_cont_probs) {
        if (err_out) *err_out = "Invalid draft_dspark_fork_continuation arguments";
        return false;
    }

    const auto& dsp = weights_->dspark();
    const auto& hw  = weights_->head_weight();
    const DenseTensorView& eff_conf_proj =
        override_conf_proj_.valid() ? override_conf_proj_ : dsp.confidence_proj;
    const DenseTensorView& eff_mk_embed =
        override_markov_embed_.valid() ? override_markov_embed_ : dsp.markov_embed;
    const DenseTensorView& eff_mk_head =
        override_markov_head_.valid() ? override_markov_head_ : dsp.markov_head;
    if (!hw.valid() || !eff_mk_embed.valid() || !eff_mk_head.valid() ||
        !d_dspark_part_top2_ || !d_dspark_step_pack_ || !d_dspark_gather_pack_ ||
        !d_dspark_top8_out_ || !h_dspark_top8_out_) {
        if (err_out) *err_out = "Missing DSpark Markov or Top-16 buffers in draft_dspark_fork_continuation";
        return false;
    }

    const int V_local   = ctx.small_vocab ? draft_vocab_.rows : hw.rows;
    const int vocab_off = ctx.small_vocab ? 0 : weights_->head_vocab_offset();
    const ds41::dspark_p17f::RowMap draft_rows{draft_vocab_row_ids(), weights_->head_vocab_offset()};
    const int D_mk      = eff_mk_embed.cols;
    const int H         = kHiddenSize;
    const int conf_proj_len = eff_conf_proj.valid()
        ? std::max(eff_conf_proj.rows, eff_conf_proj.cols)
        : 0;
    const bool run_conf = ctx.has_conf && eff_conf_proj.valid() &&
                          (conf_proj_len >= H) && (d_dspark_conf_ != nullptr);
    const bool single_rank = (weights_->world_size() <= 1);
    const bool use_gpu_reduce = single_rank || ctx.use_tp4_ring_graph;
    if (!use_gpu_reduce && !comm_.allgather_host_small) {
        if (err_out) *err_out = "Missing TP4 collective for draft_dspark_fork_continuation";
        return false;
    }

    auto* d_part_top12   = static_cast<ds41::gumbel_top8::RankTop12LseCand*>(d_dspark_part_top2_);
    auto* d_top12_local  = static_cast<ds41::gumbel_top8::RankTop12LseCand*>(d_dspark_step_pack_);
    auto* d_top12_gather = static_cast<ds41::gumbel_top8::RankTop12LseCand*>(d_dspark_gather_pack_);
    auto* d_top8_out     = static_cast<ds41::gumbel_top8::DsparkTop8Out*>(d_dspark_top8_out_);
    auto* h_top8_out     = static_cast<ds41::gumbel_top8::DsparkTop8Out*>(h_dspark_top8_out_);
    auto* h_top12_local  = static_cast<ds41::gumbel_top8::RankTop12LseCand*>(h_dspark_step_pack_);
    const __nv_bfloat16* res16_mk_embed_ptr =
        (eff_mk_embed.dtype == ds41::pack::DTYPE_BF16)
            ? static_cast<const __nv_bfloat16*>(eff_mk_embed.data)
            : nullptr;
    const int res16_mk_embed_rows = res16_mk_embed_ptr ? eff_mk_embed.rows : 0;

    // Upload 1-element pinned sampling state + initial prev_tok = alt_0 (exact seq_pos_base = base_pos!)
    h_dspark_seeds_[0]  = sample_params.seed;
    h_dspark_temps_[0]  = sample_params.temperature;
    h_dspark_spos_[0]   = static_cast<uint64_t>(base_pos);
    h_dspark_top_ps_[0] = sample_params.top_p;
    h_dspark_prev_[0]   = alt_tok;
    if (!check_cuda(cudaMemcpyAsync(d_sample_seeds_, h_dspark_seeds_, sizeof(uint64_t),
                                    cudaMemcpyHostToDevice, stream_), "H2D cont seed", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_sample_temps_, h_dspark_temps_, sizeof(float),
                                    cudaMemcpyHostToDevice, stream_), "H2D cont temp", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_sample_pos_, h_dspark_spos_, sizeof(uint64_t),
                                    cudaMemcpyHostToDevice, stream_), "H2D cont pos", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_sample_top_ps_, h_dspark_top_ps_, sizeof(float),
                                    cudaMemcpyHostToDevice, stream_), "H2D cont top_p", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_dspark_prev_toks_, h_dspark_prev_, sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_), "H2D cont prev0", err_out)) {
        return false;
    }

    for (int c = 0; c < num_cont; ++c) {
        const int j_blk = fork_depth + 1 + c;
        int32_t* dev_next_prev = (use_gpu_reduce && (c + 1 < num_cont)) ? d_dspark_prev_toks_ : nullptr;
        const float* conf_ptr = run_conf ? d_dspark_conf_ : nullptr;

        if (run_conf) {
            const __nv_bfloat16* conf_x_pre = dspark_conf_x_pre_ptr_ ? dspark_conf_x_pre_ptr_ : d_h4_b_;
            rt_dspark_confidence_step_kernel<<<1, 256, 0, stream_>>>(
                conf_x_pre, d_dspark_prev_toks_,
                eff_mk_embed.data, eff_mk_embed.dtype, eff_mk_embed.rows, D_mk,
                eff_conf_proj.data, eff_conf_proj.dtype, conf_proj_len,
                d_dspark_conf_, 1, ctx.blk, j_blk, H);
        }
        if (ctx.res16_fuse_in_markov) {
            const int j_r16 = (j_blk < ctx.n_base) ? j_blk : (ctx.n_base - 1);
            ds41::res16::launch_res16_mlp_step(
                res16_adapter_, res16_scratch_,
                conf_ptr, nullptr, nullptr,
                1, ctx.n_base, j_blk, j_r16, stream_,
                d_dspark_prev_toks_, res16_mk_embed_ptr, res16_mk_embed_rows);
        }

        const float* step_cB = nullptr;
        const float* step_cM = nullptr;
        float step_bs = 1.0f;
        float step_ms = 1.0f;
        const float* r16_cB = ctx.res16_v2_scales ? res16_scratch_.d_cB : nullptr;
        const float* r16_cM = ctx.res16_v2_scales ? res16_scratch_.d_cM : nullptr;
        if (ctx.p25b_oco_scale_eff && d_p25b_oco_inv_tau_ != nullptr) {
            if (r16_cB != nullptr || r16_cM != nullptr ||
                ctx.dspark_base_scale != 1.0f || ctx.dspark_mk_scale != 1.0f) {
                rt_p25b_combine_scales_kernel<<<1, 1, 0, stream_>>>(
                    r16_cB, r16_cM, d_p25b_oco_inv_tau_,
                    ctx.dspark_base_scale, ctx.dspark_mk_scale,
                    d_p25b_eff_cB_, d_p25b_eff_cM_, 1);
                step_cB = d_p25b_eff_cB_;
                step_cM = d_p25b_eff_cM_;
            } else {
                step_cB = d_p25b_oco_inv_tau_;
                step_cM = d_p25b_oco_inv_tau_;
            }
            step_bs = 1.0f;
            step_ms = 1.0f;
        } else {
            step_cB = r16_cB;
            step_cM = r16_cM;
            step_bs = (r16_cB != nullptr) ? 1.0f : ctx.dspark_base_scale;
            step_ms = (r16_cM != nullptr) ? 1.0f : ctx.dspark_mk_scale;
        }

        if (ctx.p17f_on) {
            ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                d_logits_local_, d_dspark_prev_toks_,
                static_cast<const __nv_bfloat16*>(eff_mk_embed.data), eff_mk_embed.rows,
                static_cast<const __nv_bfloat16*>(eff_mk_head.data), eff_mk_head.rows,
                d_sample_temps_, d_part_top12,
                1, ctx.K, j_blk, V_local, vocab_off, D_mk, ctx.n_ctas, ctx.asym_k_local, stream_,
                nullptr, step_bs, step_ms, -1, -1, step_cB,
                ctx.use_r16_u ? res16_adapter_.d_u_rank : nullptr,
                ctx.use_r16_u ? res16_scratch_.d_h      : nullptr,
                ctx.use_r16_u ? res16_scratch_.d_lam    : nullptr,
                ctx.mk_i8_w, ctx.mk_i8_sc, step_cM,
                d_sample_seeds_, d_sample_pos_, ctx.hybrid_k_race);
            ds41::dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(
                d_part_top12, d_top12_local, 1, ctx.n_ctas, 0, ctx.asym_k_local, stream_,
                d_sample_seeds_, d_sample_pos_, d_sample_temps_, j_blk, ctx.hybrid_k_race, ctx.small_vocab ? &draft_rows : nullptr);
        } else {
            dspark_int8::launch_dspark_markov_asym_lse_clean_batched(
                d_logits_local_, d_dspark_prev_toks_,
                static_cast<const __nv_bfloat16*>(eff_mk_embed.data), eff_mk_embed.rows,
                static_cast<const __nv_bfloat16*>(eff_mk_head.data), eff_mk_head.rows,
                d_sample_temps_, d_part_top12,
                1, ctx.K, j_blk, V_local, vocab_off, D_mk, ctx.n_ctas, ctx.asym_k_local, stream_,
                nullptr, step_bs, step_ms, -1, -1, step_cB,
                ctx.use_r16_u ? res16_adapter_.d_u_rank : nullptr,
                ctx.use_r16_u ? res16_scratch_.d_h      : nullptr,
                ctx.use_r16_u ? res16_scratch_.d_lam    : nullptr,
                ctx.mk_i8_w, ctx.mk_i8_sc, step_cM);
            dspark_int8::launch_dspark_asym_lse_final_pack(
                d_part_top12, d_top12_local, 1, ctx.n_ctas, 0, ctx.asym_k_local, stream_);
        }

        if (use_gpu_reduce) {
            if (ctx.use_tp4_ring_graph) {
                if (!comm_.allgather_decode_bytes(
                        d_top12_local, d_top12_gather,
                        sizeof(ds41::gumbel_top8::RankTop12LseCand), stream_)) {
                    if (err_out) *err_out = "TP4 allgather_decode_bytes failed during Pass 28A Y-tree fork continuation";
                    return false;
                }
            }
            if (b2_adapter_active()) {
                ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<true><<<1, 32, 0, stream_>>>(
                    d_top12_gather, weights_->world_size(), d_sample_seeds_, d_sample_pos_, d_sample_temps_, d_sample_top_ps_,
                    conf_ptr, gumbel_top8_cfg_, j_blk, d_top8_out, dev_next_prev, 1, c, nullptr,
                    d_b2_weights_, d_b2_ctx_, ctx.n_base);
            } else if (ctx.p17f_on) {
                ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<1, 32, 0, stream_>>>(
                    ctx.use_tp4_ring_graph ? d_top12_gather : d_top12_local,
                    ctx.use_tp4_ring_graph ? weights_->world_size() : 1,
                    d_sample_seeds_, d_sample_pos_, d_sample_temps_, d_sample_top_ps_,
                    conf_ptr, gumbel_top8_cfg_, j_blk, d_top8_out, dev_next_prev, 1, c, nullptr);
            } else {
                dspark_int8::dspark_reduce_asym_top16_lse_pack_kernel<><<<1, 32, 0, stream_>>>(
                    ctx.use_tp4_ring_graph ? d_top12_gather : d_top12_local,
                    ctx.use_tp4_ring_graph ? weights_->world_size() : 1,
                    d_sample_seeds_, d_sample_pos_, d_sample_temps_, d_sample_top_ps_,
                    conf_ptr, gumbel_top8_cfg_, j_blk, d_top8_out, dev_next_prev, 1, c);
            }
        } else {
            const size_t top12_bytes = sizeof(ds41::gumbel_top8::RankTop12LseCand);
            if (!check_cuda(cudaMemcpyAsync(h_top12_local, d_top12_local, top12_bytes,
                                            cudaMemcpyDeviceToHost, stream_), "D2H cont top12", err_out) ||
                (run_conf && h_dspark_conf_ &&
                 !check_cuda(cudaMemcpyAsync(h_dspark_conf_, d_dspark_conf_, sizeof(float),
                                             cudaMemcpyDeviceToHost, stream_), "D2H cont conf", err_out)) ||
                !check_cuda(cudaStreamSynchronize(stream_), "sync cont top12 step", err_out)) {
                return false;
            }
            if (comm_.check_fault && !comm_.check_fault()) {
                if (err_out) *err_out = "TP4 comm/ring fault detected during Pass 28A Y-tree fork continuation";
                return false;
            }
            const int W = weights_->world_size();
            if (static_cast<size_t>(W) > h_dspark_top4_all_.size()) {
                h_dspark_top4_all_.resize(static_cast<size_t>(W));
            }
            const uint32_t seq = comm_seq_++;
            if (!comm_.allgather_host_small(h_top12_local, h_dspark_top4_all_.data(), top12_bytes, seq)) {
                if (err_out) *err_out = "TP4 allgather_host_small failed during Pass 28A Y-tree fork continuation";
                return false;
            }
            ds41::gumbel_top8::RankTop12LseCand ranks[ds41::gumbel_top8::kTop8Ranks];
            const int w_eff = std::min(W, ds41::gumbel_top8::kTop8Ranks);
            for (int r = 0; r < w_eff; ++r) ranks[r] = h_dspark_top4_all_[static_cast<size_t>(r)];
            const uint64_t seq_pos = static_cast<uint64_t>(base_pos) + static_cast<uint64_t>(j_blk);
            const float conf_j = (run_conf && h_dspark_conf_) ? h_dspark_conf_[0] : -1.0f;
            const auto pick = (b2_adapter_active() && sample_params.temperature == 1.f)
                ? ds41::b2::pick(b2_adapter_, h_b2_ctx_ + j_blk * ds41::b2::C,
                                 ranks, w_eff, sample_params.seed, seq_pos, j_blk)
                : ds41::gumbel_top8::pick_top16_lse(
                    ranks, w_eff, sample_params.seed, seq_pos, sample_params, gumbel_top8_cfg_,
                    ds41::bverify::SpecVerifyMode::Gumbel, conf_j, j_blk);
            out_cont_toks[c]  = pick.primary_id;
            out_cont_probs[c] = pick.pi_primary;
            if (c + 1 < num_cont) {
                h_dspark_prev_[0] = pick.primary_id;
                if (!check_cuda(cudaMemcpyAsync(d_dspark_prev_toks_, h_dspark_prev_, sizeof(int32_t),
                                                cudaMemcpyHostToDevice, stream_), "H2D cont next prev", err_out)) {
                    return false;
                }
            }
        }
    }

    if (use_gpu_reduce) {
        if (!check_cuda(cudaMemcpyAsync(h_top8_out, d_top8_out,
                                        static_cast<size_t>(num_cont) * sizeof(ds41::gumbel_top8::DsparkTop8Out),
                                        cudaMemcpyDeviceToHost, stream_), "D2H cont top8 out", err_out) ||
            !check_cuda(cudaStreamSynchronize(stream_), "sync cont top8 out", err_out)) {
            return false;
        }
        if (comm_.check_fault && !comm_.check_fault()) {
            if (err_out) *err_out = "TP4 comm/ring fault detected after Pass 28A Y-tree fork continuation sync";
            return false;
        }
        for (int c = 0; c < num_cont; ++c) {
            out_cont_toks[c]  = h_top8_out[c].primary_id;
            out_cont_probs[c] = static_cast<double>(h_top8_out[c].p_top1);
        }
    }
    return true;
}

