// src/runtime/29_decode_forward.cuh — Decode graph segment execution and forward_tokens orchestration
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/29_decode_forward.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
bool Ds41Tp4Runtime::run_decode_graph_segment(
    const int32_t* slot_ids,
    const int32_t* token_ids,
    const int32_t* positions,
    int M,
    uint8_t segment,
    bool do_head,
    std::string* err_out,
    bool keep_full_logits,
    bool skip_target_sample,
    bool use_pb_cert_stage1,
    bool use_ring_argmax
) {
    const int l1_lid  = ds41::kEngramLayers[0];
    const int l14_lid = ds41::kEngramLayers[1];

    bool run_embed_init = false;
    int  seg_start      = cfg_.start_layer;
    int  seg_end        = cfg_.end_layer;
    bool run_epilogue   = false;

    switch (segment) {
        case kDecodeGraphSegmentFull:
            run_embed_init = true;
            seg_start      = cfg_.start_layer;
            seg_end        = cfg_.end_layer;
            run_epilogue   = true;
            break;
        case kDecodeGraphSegmentA:
            run_embed_init = true;
            seg_start      = cfg_.start_layer;
            seg_end        = l1_lid;
            run_epilogue   = false;
            break;
        case kDecodeGraphSegmentB:
            run_embed_init = false;
            seg_start      = l1_lid;
            seg_end        = l14_lid;
            run_epilogue   = false;
            break;
        case kDecodeGraphSegmentC:
            run_embed_init = false;
            seg_start      = l14_lid;
            seg_end        = cfg_.end_layer;
            run_epilogue   = true;
            break;
        default:
            if (err_out) *err_out = "Invalid decode graph segment: " + std::to_string(segment);
            return false;
    }

    // DS41_MHC_SIDE_STREAM is decode-only: mark the layer loop below as decode.
    struct MhcSideDecodeScope {
        bool& flag;
        explicit MhcSideDecodeScope(bool& f) : flag(f) { flag = true; }
        ~MhcSideDecodeScope() { flag = false; }
    } mhc_side_decode_scope{mhc_side_decode_scope_};

    auto rejoin_aux_stream = [&]() noexcept {
        if (aux_stream_used_ && s_aux_ != nullptr) {
            cudaEventRecord(ev_aux_idle_, s_aux_);
            cudaStreamWaitEvent(stream_, ev_aux_idle_, 0);
            aux_stream_used_ = false;
        }
        if (comm_.join_l2_post) comm_.join_l2_post(stream_);
    };

    if (run_embed_init) {
        topk_phys_resolved_src_ = -1;
        cqsp64_phys_resolved_src_ = -1;
        const auto& ew = weights_->embed_weight();
        if (!ew.valid()) {
            if (err_out) *err_out = "embed.weight not bound";
            return false;
        }
        rt_embed_mhc_init_kernel<<<dim3((kHiddenSize + 255) / 256, M), 256, 0, stream_>>>(
            d_token_ids_, ew.data, ew.dtype, d_h4_a_, d_pre_mix_a_, M, kHiddenSize, ew.rows,
            d_comp_topk_n_, d_cand_count_);
    }

    // Note: At L=0->1 and L=13->14, `is_engram_layer(L + 1)` is true so `next_lw` is ALWAYS
    // nullptr and `attn_carry` is guaranteed `{false, false}` at every segment entry (L0, L1, L14)!
    ds41::mhc_behind_ar::MhcLayerCarryState attn_carry = ds41::mhc_behind_ar::MhcLayerCarryState::none();
    // DS41_GLP_FUSED: set when Layer L-1 already applied its GLP fold and wrote Layer L's
    // Attention pre-mix/RMSNorm/MXFP8 input (always false when the flag is off or GLP inactive).
    bool glp_fused_prev = false;
    for (int L = seg_start; L < seg_end; ++L) {
        stamp_decode(p36a::offset(L, p36a::AttnMhc));
        for (int ti = 0; ti < dspark_num_taps_; ++ti) {
            if (dspark_tap_layers_[ti] == L) {
                rt_capture_mhc_mean_tap_kernel<<<dim3((kHiddenSize + 255) / 256, M), 256, 0, stream_>>>(
                    d_h4_a_, d_tap_slot_dst_,
                    d_batch_taps_, d_slot_taps_,
                    M, dspark_max_tap_rows_, dspark_num_taps_, ti, kHiddenSize);
            }
        }
        const bool glp_breaks_fusion =
            glp_post_layer_active(L) ||
            (L + 1 < seg_end && glp_hc_fold_layer_active(L));
        const LayerWeights* next_lw =
            (!glp_breaks_fusion && L + 1 < seg_end && weights_->has_layer(L + 1) && !is_engram_layer(L + 1))
                ? &weights_->layer(L + 1)
                : nullptr;
        ds41::mhc_behind_ar::MhcLayerCarryState next_carry{};
        const LayerWeights* glp_fuse_next_lw = nullptr;
        if (env_glp_fused_ffn() && glp_active() && glp_hc_fold_layer_active(L) && !glp_post_layer_active(L) &&
            L + 1 < seg_end && weights_->has_layer(L + 1) && !is_engram_layer(L + 1)) {
            // The fold must stay after any DSpark tap read of Layer L+1's input.
            bool next_is_tap = false;
            for (int ti = 0; ti < dspark_num_taps_; ++ti) next_is_tap |= (dspark_tap_layers_[ti] == L + 1);
            if (!next_is_tap) glp_fuse_next_lw = &weights_->layer(L + 1);
        }
        bool glp_fused_next = false;
        bool layer_ok;
        if (glp_fused_prev || glp_fuse_next_lw != nullptr) {
            layer_ok = forward_single_layer_impl(L, slot_ids, token_ids, positions, M, d_h4_a_, d_pre_mix_a_,
                                                 attn_carry, next_lw, &next_carry, err_out, false,
                                                 /*sp_active=*/false, /*M_q=*/-1, /*force_prefill_kernels=*/false,
                                                 /*sp_cyclic4=*/false, /*c4_trim_off=*/0, /*last_moe_only=*/false,
                                                 /*moe_stamps=*/nullptr, /*short_prompt_lpt=*/false,
                                                 /*glp_pre_applied=*/glp_fused_prev,
                                                 /*glp_attn_x_ready=*/glp_fused_prev,
                                                 glp_fuse_next_lw, &glp_fused_next);
        } else {
            layer_ok = forward_single_layer_impl(L, slot_ids, token_ids, positions, M, d_h4_a_, d_pre_mix_a_,
                                                 attn_carry, next_lw, &next_carry, err_out, false);
        }
        if (!layer_ok) {
            rejoin_aux_stream();
            return false;
        }
        stamp_decode(p36a::offset(L, p36a::LayerEnd));
        attn_carry = next_carry;
        glp_fused_prev = glp_fused_next;
    }

    if (run_epilogue) {
        stamp_decode(p36a::Head);
        rt_capture_last_hidden_kernel<<<dim3((kHiddenSize + 255) / 256, M), 256, 0, stream_>>>(
            d_h4_a_, d_pre_mix_a_, d_tap_slot_dst_,
            d_batch_last_hidden_, d_slot_last_hidden_,
            M, dspark_max_tap_rows_, kHiddenSize);

        if (do_head) {
            const auto& fnw = weights_->final_norm();
            const auto& hw  = weights_->head_weight();
            rt_mhc_pre_mix_rmsnorm_kernel<<<M, 256, 0, stream_>>>(
                d_h4_a_, d_pre_mix_a_, fnw.data, fnw.dtype, d_x_norm_, M, kHiddenSize, kRmsNormEps);

            const int V_local = hw.rows;
            const int vocab_off = weights_->head_vocab_offset();
            const bool use_cert_int8 =
                !keep_full_logits &&
                (env_batch_invariant_exact() == 0 || env_cert_int8_in_binv()) &&
                weights_->has_cert_int8_head() &&
                hw.dtype == ds41::pack::DTYPE_BF16 &&
                weights_->cert_int8_head().vocab_local == V_local &&
                V_local <= cert_head_rows_ &&
                M <= 64;

            if (use_cert_int8) {
                const auto& ch = weights_->cert_int8_head();
                const bool use_lo4_ref = env_cert_split_nibble_lo4_refine();
                launch_rt_cert_int8_lmhead_pass1(
                    d_x_norm_, ch, d_cert_x_norms_,
                    d_sample_seeds_, d_sample_pos_, d_sample_temps_,
                    d_cert_coarse_, d_cert_best_lb_, d_cert_seed_v_, d_cert_n_surv_,
                    M, V_local, kHiddenSize, vocab_off, stream_, false, use_lo4_ref);
                launch_rt_cert_int8_lmhead_rescore(
                    d_x_norm_, static_cast<const __nv_bfloat16*>(hw.data), ch, d_cert_x_norms_,
                    d_cert_seed_v_, d_sample_seeds_, d_sample_pos_, d_sample_temps_,
                    d_cert_coarse_, d_cert_best_lb_, d_cert_surv_ids_, d_cert_n_surv_,
                    d_arg_scores_, d_arg_ids_, M, V_local, kHiddenSize, vocab_off, stream_,
                    false, use_lo4_ref);
            } else if (use_pb_cert_stage1 && pb_cert_ready_ &&
                       hw.dtype == ds41::pack::DTYPE_BF16 &&
                       V_local == pb_cert_head_.layout.V_local &&
                       M <= ds41::pb_cert::kMaxSupportedM) {
                // Pass 15P: PB-Cert-BV Stage 1 (100% CUDA-Graph capturable! 165 MiB Block-32 INT8 + Outlier-64 BF16)
                ds41::pb_cert::cuda::launch_pb_cert_prepare_x(
                    d_x_norm_, pb_cert_head_,
                    d_pbc_x_out_, d_pbc_x_rem_,
                    d_pbc_x_rem_norm_, d_pbc_x_full_norm_,
                    d_pbc_max_ub_ord_, d_pbc_n_active_, d_pbc_row_tie_taken_, d_pbc_exact_bitmap_,
                    M, stream_);
                ds41::pb_cert::cuda::launch_pb_cert_int8_o64_gemv(
                    d_pbc_x_out_, d_pbc_x_rem_, pb_cert_head_,
                    d_pbc_x_rem_norm_, d_pbc_x_full_norm_,
                    d_logits_local_, d_pbc_max_ub_ord_,
                    M, stream_, (env_batch_invariant_exact() > 0) && hfd_enabled());
            } else {
                const bool do_local_argmax = !(keep_full_logits && skip_target_sample);
                for (int m0 = 0; m0 < M; m0 += logits_buf_rows_) {
                    const int mc = std::min(logits_buf_rows_, M - m0);
                    launch_linear_dense<false, 0>(
                        d_x_norm_ + static_cast<size_t>(m0) * kHiddenSize,
                        hw.data, hw.dtype, d_logits_local_, mc, V_local, kHiddenSize, 1.0f, nullptr, stream_);
                    if (do_local_argmax) {
                        rt_lm_head_local_argmax_kernel<<<mc, 256, 0, stream_>>>(
                            d_logits_local_, d_sample_seeds_ + m0, d_sample_pos_ + m0, d_sample_temps_ + m0,
                            d_arg_scores_ + m0, d_arg_ids_ + m0, mc, V_local, vocab_off);
                    }
                }
            }
            // Pass 16J Target 2: In-graph TP4 Direct-MR Ring Argmax (eliminates host 2-hop legacy-QP
            // hypercube_allreduce_argmax + 2 pageable D2H copies on every decode step, 0-ULP exact!)
            const bool did_local_argmax =
                use_cert_int8 ||
                (!(use_pb_cert_stage1 && pb_cert_ready_ && hw.dtype == ds41::pack::DTYPE_BF16 &&
                   V_local == pb_cert_head_.layout.V_local && M <= ds41::pb_cert::kMaxSupportedM) &&
                 !(keep_full_logits && skip_target_sample));
            if (use_ring_argmax && did_local_argmax &&
                d_lm_arg_local_ != nullptr && d_lm_arg_gather_ != nullptr &&
                comm_.allgather_decode_bytes) {
                const int blk_m = (M + 31) / 32;
                rt_lm_head_pack_arg_cands_kernel<<<blk_m, 32, 0, stream_>>>(
                    d_arg_scores_, d_arg_ids_, d_lm_arg_local_, M);
                if (!comm_.allgather_decode_bytes(
                        d_lm_arg_local_, d_lm_arg_gather_,
                        static_cast<size_t>(M) * sizeof(DistributedArgmaxCandidate), stream_)) {
                    if (err_out) *err_out = "TP4 allgather_decode_bytes failed during Segment-C argmax";
                    rejoin_aux_stream();
                    return false;
                }
                rt_lm_head_reduce4_argmax_kernel<<<blk_m, 32, 0, stream_>>>(
                    d_lm_arg_gather_, d_lm_arg_local_, M);
            } else if (did_local_argmax && d_lm_arg_local_ != nullptr && M <= kDecodeGraphMaxM) {
                const int blk_m = (M + 31) / 32;
                rt_lm_head_pack_arg_cands_kernel<<<blk_m, 32, 0, stream_>>>(
                    d_arg_scores_, d_arg_ids_, d_lm_arg_local_, M);
            }
        }
        stamp_decode(p36a::Head + 1);
    }

    rejoin_aux_stream();
    return check_cuda(cudaGetLastError(), "run_decode_graph_segment", err_out);
}

bool Ds41Tp4Runtime::run_decode_graph_body(
    const int32_t* slot_ids,
    const int32_t* token_ids,
    const int32_t* positions,
    int M,
    bool do_head,
    std::string* err_out,
    bool keep_full_logits,
    bool skip_target_sample,
    bool use_pb_cert_stage1
) {
    return run_decode_graph_segment(
        slot_ids, token_ids, positions, M, kDecodeGraphSegmentFull, do_head, err_out,
        keep_full_logits, skip_target_sample, use_pb_cert_stage1);
}

// One line per new report, on every rank. The kernels only ever add reports, so this may run while
// a forward is in flight: what it misses now is printed by the next call.
void Ds41Tp4Runtime::log_new_faults() noexcept {
    if (h_fault_sink_ == nullptr) return;
    auto& s = *h_fault_sink_;
    const int rank = weights_ != nullptr ? weights_->rank() : -1;
    for (int i = 0; i < kMaxSlots; ++i) {
        const uint32_t seq = __atomic_load_n(s.slot_fault + i, __ATOMIC_ACQUIRE);
        if (seq == slot_logged_seq_[i]) continue;
        slot_logged_seq_[i] = seq;
        std::fprintf(stderr, "[ds41_tp4] numerical fault rank=%d slot=%d check=kv-latent forward=%u: NaN/Inf in a stored KV latent\n",
                     rank, i, seq);
    }
#ifdef DS41_TEST_POISON
    test_poison.head_reports += s.head_row != 0u;
    test_poison.router_reports += s.router_row != 0u;
#endif
    if (const uint32_t row = __atomic_exchange_n(&s.head_row, 0u, __ATOMIC_ACQ_REL))
        std::fprintf(stderr, "[ds41_tp4] numerical fault rank=%d row=%u check=head: NaN/Inf in a sampled row\n", rank, row - 1u);
    if (const uint32_t row = __atomic_exchange_n(&s.router_row, 0u, __ATOMIC_ACQ_REL))
        std::fprintf(stderr, "[ds41_tp4] numerical fault rank=%d row=%u check=router log-only: fewer than six eligible experts\n",
                     rank, row - 1u);
}

#ifdef DS41_TEST_POISON
void Ds41Tp4Runtime::poison_checked_buffers(bool latents_only) noexcept {
    const size_t m = static_cast<size_t>(cfg_.max_batch_tokens);
    auto nan_fill = [&](void* p, size_t bytes) { if (p) (void)cudaMemsetAsync(p, 0xFF, bytes, stream_); };
    nan_fill(d_comp_latent_, m * kHeadDim * sizeof(__nv_bfloat16));
    nan_fill(d_comp_ckv_, m * kHeadDim * sizeof(float));
    nan_fill(d_comp_cscore_, m * kHeadDim * sizeof(float));
    if (latents_only) return;
    nan_fill(d_router_raw_, m * kNumRoutedExperts * sizeof(float));
    nan_fill(d_x_norm_, m * kHiddenSize * sizeof(__nv_bfloat16));
    nan_fill(d_cert_x_norms_, 64u * sizeof(float));
    nan_fill(d_logits_local_, static_cast<size_t>(logits_buf_rows_) * weights_->head_weight().rows * sizeof(float));
    nan_fill(d_arg_scores_, m * sizeof(double));
}
#endif

void Ds41Tp4Runtime::clear_slot_state_fault(int slot_id) noexcept {
    if (slot_id < 0 || slot_id >= kMaxSlots) return;
    log_new_faults();
    __atomic_store_n(slot_cleared_seq_ + slot_id, fault_seq_, __ATOMIC_RELEASE);
}

bool Ds41Tp4Runtime::forward_tokens(
    const int32_t* slot_ids,
    const int32_t* token_ids,
    const int32_t* positions,
    int M,
    const ds41::SampleParams* sample_params,
    ForwardOutput* out,
    const __nv_bfloat16* d_init_streams4,
    const float* d_init_pre_mix,
    std::string* err_out,
    uint32_t prompt_total_len
) {
    if (!initialized_) {
        if (err_out) *err_out = "Ds41Tp4Runtime not initialized";
        return false;
    }
    if (M <= 0 || M > cfg_.max_batch_tokens || !slot_ids || !positions || (!token_ids && !d_init_streams4)) {
        if (err_out) *err_out = "Invalid forward_tokens arguments";
        return false;
    }
    if (!prefill_slice_rows_ok(M, err_out)) return false;
    pb_cert_zhat_active_ = false;
    pb_cert_zhat_M_ = 0;

    // v0.7 Native Vision: zero-overhead fast path when --vision is OFF!
    ds41::vision::VisionInjectDesc active_vis{};
    ds41::vision::ChunkVisionPlan vis_plan{};
    struct VisionChunkScopeGuard {
        Ds41Tp4Runtime* rt = nullptr;
        ~VisionChunkScopeGuard() noexcept {
            if (rt) rt->vis_chunk_active_ = false;
        }
    };
    VisionChunkScopeGuard vis_scope_guard{nullptr};
    if (vision_enabled_) {
        active_vis = pending_vision_inject_;
        pending_vision_inject_ = ds41::vision::VisionInjectDesc{};
        const bool force_class = pending_vision_class_;
        pending_vision_class_ = false;
        if (active_vis.num_embeds > 0u) {
            if (!ds41::vision::plan_chunk_vision_injection(
                    token_ids, positions, M, active_vis, /*require_device_ptr=*/true, vis_plan, err_out)) {
                return false;
            }
            vis_chunk_active_ = !vis_plan.empty();
            vis_scope_guard.rt = this;
        }
        if (force_class && !vis_chunk_active_) {
            // DS41_PREFIX_XMODAL: the cold chunk of these rows holds an image that is already in
            // the reused prefix. Same dispatch as that chunk, no image row in this one.
            vis_plan.row_image_mask.assign(static_cast<size_t>(M), 0u);
            vis_chunk_active_ = true;
            vis_scope_guard.rt = this;
        }
    }
    for (int m = 0; m < M; ++m) {
        if (slot_ids[m] < 0 || slot_ids[m] >= cfg_.max_slots || positions[m] < 0 || positions[m] >= cfg_.max_model_len) {
            if (err_out) *err_out = "Out-of-range slot_id or position in forward_tokens";
            return false;
        }
    }

    auto* pipe = h_c1_;
    const uint32_t pipe_cmd = pipe ? pipe->command : 0u;
    const bool reused_draft = pipe && pipe->begin_forward();

    // Pass 16J/17H.5/17F.2: Flush any deferred post-prefill or verify DSpark SWA seed/commit before overwriting taps!
    if (has_pending_dspark_seed()) {
        if (!flush_pending_dspark_seed(err_out)) return false;
    }

    const auto h_meta_t0 = std::chrono::steady_clock::now();

    const auto& fnw = weights_->final_norm();
    const auto& hw  = weights_->head_weight();
    const bool skip_head = (out && out->skip_lm_head);
    const bool do_head = cfg_.run_lm_head && !skip_head && fnw.valid() && hw.valid();
    const bool last_only_head =
        (out && out->lm_head_last_row_only && M > 1 &&
         (out->h_local_logits_out == nullptr || out->h_local_logits_rows == 1));
    const bool slice_tails_head =
        (out && out->lm_head_slice_tails_only && !last_only_head && M > 1 &&
         !(out->h_local_logits_out != nullptr || out->keep_full_logits));

    // Pass 15M (#5B): Zero-host inline `win_prev` for contiguous single-slot non-graph batches.
    // Keeps CUDA-graph decode fast-path (M <= 96, non-prefill) on `d_batch_win_prev_` so captured graphs
    // stay position-independent across steps.
    bool contiguous_single_slot = (M > 1);
    for (int m = 1; m < M && contiguous_single_slot; ++m) {
        if (slot_ids[m] != slot_ids[0] || positions[m] != positions[0] + m) {
            contiguous_single_slot = false;
        }
    }
    const bool is_prefill_for_win =
        (prompt_total_len > 0u) || last_only_head || slice_tails_head || (M > kDecodeGraphMaxM);
    log_new_faults();
    ++fault_seq_;
#ifdef DS41_TEST_POISON
    if (test_poison.on) poison_checked_buffers(/*latents_only=*/false);
#endif
    const bool cqsp64_might_run =
        (weights_->world_size() == 4) && enc_cqsp64_enabled_ && env_enc_cqsp64() &&
        (cfg_.start_layer < kNumEncoderLayers);
    const bool use_inline_win_prev =
        contiguous_single_slot && !kv_pool_.has_active_fork() && is_prefill_for_win &&
        // The explicit win_prev table would force both halves back to baseline.
        (!cqsp64_might_run || (M > 1024 && positions[0] >= 0 &&
            ds41::prefill_cqsp64::env_cqsp64_all_chunks() &&
            ds41::prefill_cqsp64::env_prefill_cqsp64_qtiled_mode() > 0)) &&
        ds41::cyclic4_ced::env_inline_win_prev();

    struct InlineWinPrevGuard {
        Ds41Tp4Runtime* rt;
        ~InlineWinPrevGuard() noexcept { rt->inline_win_p0_ = -1; }
    };
    inline_win_p0_ = use_inline_win_prev ? positions[0] : -1;
    InlineWinPrevGuard inline_win_guard{this};

    // Pass 17G Part 3: Pre-evaluate DecodeGraphGateInput so M <= kDecodeGraphMaxM decode steps
    // can pack ALL small H2D metadata arrays (slot_ids, positions, token_ids, tap_slot_dst,
    // comp_pair_even, comp_save_even, fork_meta, sample_seeds/pos/temps, batch_win_prev) into
    // ONE single pinned->device `cudaMemcpyAsync` on fixed CUDA-Graph-invariant addresses!
    DecodeGraphGateInput gin{};
    gin.is_prefill            = (prompt_total_len > 0u) || last_only_head || slice_tails_head;
    gin.M                     = M;
    gin.cuda_graph_enabled    = cuda_graph_enabled_;
    gin.world_size            = weights_->world_size();
    gin.ring_direct_active    = comm_.is_graph_capturable;
    gin.ring_max_elems        = comm_.graph_max_allreduce_elems;
    gin.hidden_size           = static_cast<size_t>(kHiddenSize);
    gin.profile_step          = (op_prof_ != nullptr);
    gin.has_custom_init_state = (d_init_streams4 != nullptr) || vis_chunk_active_;
    gin.run_embed             = cfg_.run_embed;
    const bool want_keep_full_logits = (out != nullptr && out->keep_full_logits);
    const bool keep_full_logits_graph_ok = want_keep_full_logits && (M <= logits_buf_rows_);
    const bool skip_target_sample_eff = keep_full_logits_graph_ok && (out != nullptr && out->skip_target_sample);
    const bool use_pb_cert_stage1_graph =
        do_head && keep_full_logits_graph_ok && skip_target_sample_eff &&
        !(out != nullptr && out->disable_pb_cert) &&
        !(out != nullptr && out->h_local_logits_out != nullptr) &&
        pb_cert_ready_ &&
        (M <= ds41::pb_cert::kMaxSupportedM) &&
        (hw.dtype == ds41::pack::DTYPE_BF16) &&
        (hw.rows == pb_cert_head_.layout.V_local);
    gin.has_host_diag_outputs = (out != nullptr) &&
        (out->h_streams4_bf16_out != nullptr ||
         out->h_final_hidden_bf16_out != nullptr ||
         out->h_local_logits_out != nullptr ||
         (want_keep_full_logits && !keep_full_logits_graph_ok));
    gin.keep_full_logits      = keep_full_logits_graph_ok;
    gin.skip_target_sample    = skip_target_sample_eff;
    gin.graph_disabled_fault  = decode_graphs_.is_disabled_by_error();
    const bool want_prestage_decode = DecodeGraphGate::should_prestage_decode(gin);

    const bool use_dec_meta_slab =
        (M <= kDecodeGraphMaxM) && !use_inline_win_prev &&
        (d_dec_meta_slab_ != nullptr) && (h_dec_meta_slab_ != nullptr);

    struct DecodeMetaSlabScopeGuard {
        Ds41Tp4Runtime* rt = nullptr;
        bool active = false;
        int32_t*  s_slot_ids       = nullptr;
        int32_t*  s_positions      = nullptr;
        int32_t*  s_token_ids      = nullptr;
        int32_t*  s_tap_slot_dst   = nullptr;
        int32_t*  s_comp_pair_even = nullptr;
        int32_t*  s_comp_save_even = nullptr;
        void*     s_fork_meta      = nullptr;
        uint64_t* s_sample_seeds   = nullptr;
        uint64_t* s_sample_pos     = nullptr;
        float*    s_sample_temps   = nullptr;
        int32_t*  s_batch_win_prev = nullptr;
        DecodeMetaSlabScopeGuard(Ds41Tp4Runtime* r, bool enable) noexcept : rt(r), active(enable) {
            if (active && rt && rt->d_dec_meta_slab_) {
                s_slot_ids       = rt->d_slot_ids_;
                s_positions      = rt->d_positions_;
                s_token_ids      = rt->d_token_ids_;
                s_tap_slot_dst   = rt->d_tap_slot_dst_;
                s_comp_pair_even = rt->d_comp_pair_even_;
                s_comp_save_even = rt->d_comp_save_even_;
                s_fork_meta      = rt->d_fork_meta_;
                s_sample_seeds   = rt->d_sample_seeds_;
                s_sample_pos     = rt->d_sample_pos_;
                s_sample_temps   = rt->d_sample_temps_;
                s_batch_win_prev = rt->d_batch_win_prev_;
                auto* slab = rt->d_dec_meta_slab_;
                rt->d_slot_ids_       = slab->slot_ids;
                rt->d_positions_      = slab->positions;
                rt->d_token_ids_      = slab->token_ids;
                rt->d_tap_slot_dst_   = slab->tap_slot_dst;
                rt->d_comp_pair_even_ = slab->comp_pair_even;
                rt->d_comp_save_even_ = slab->comp_save_even;
                rt->d_fork_meta_      = reinterpret_cast<void*>(&slab->fork_meta);
                rt->d_sample_seeds_   = slab->sample_seeds;
                rt->d_sample_pos_     = slab->sample_pos;
                rt->d_sample_temps_   = slab->sample_temps;
                rt->d_batch_win_prev_ = slab->batch_win_prev;
            }
        }
        ~DecodeMetaSlabScopeGuard() noexcept { restore(); }
        void restore() noexcept {
            if (active && rt) {
                rt->d_slot_ids_       = s_slot_ids;
                rt->d_positions_      = s_positions;
                rt->d_token_ids_      = s_token_ids;
                rt->d_tap_slot_dst_   = s_tap_slot_dst;
                rt->d_comp_pair_even_ = s_comp_pair_even;
                rt->d_comp_save_even_ = s_comp_save_even;
                rt->d_fork_meta_      = s_fork_meta;
                rt->d_sample_seeds_   = s_sample_seeds;
                rt->d_sample_pos_     = s_sample_pos;
                rt->d_sample_temps_   = s_sample_temps;
                rt->d_batch_win_prev_ = s_batch_win_prev;
                active = false;
            }
        }
    };
    DecodeMetaSlabScopeGuard dec_meta_slab_guard{this, use_dec_meta_slab};

    // Pass 15Q: Ensure decode never inherits a persisting L2 reservation from a prior prefill,
    // pre-arm persisting L2 ONCE before the layer loop for qualifying prefill (never inside per-layer W2!),
    // and cleanly release any persisting L2 reservation after prefill finishes & syncs!
    if (M <= kDecodeGraphMaxM && l2_persist_cur_bytes_ > 0u) {
        reset_w2_l2_pin_limit();
    } else if (M > 128 && l2_persist_max_bytes_ > 0u) {
        size_t want_pin = 0u;
        if (env_prefill_w2_l2pin() &&
            (env_batch_invariant_exact() == 0 || M > 1024 || M >= 16384)) {
            const size_t p15q_pin = (M >= 16384) ? std::min<size_t>(16u * 1024u * 1024u, l2_persist_max_bytes_)
                                                 : l2_persist_max_bytes_;
            const char* sp_e = std::getenv("DS41_SP_PREFILL");
            const bool sp_on = (!sp_e || sp_e[0] == '\0' || std::atoi(sp_e) != 0);
            // Pre-arm only when hardware L2 pinning will actually be used (M >= 16384 or SP banded overlap!)
            if (M >= 16384 || (weights_->world_size() == kWorldSize && sp_on)) {
                want_pin = p15q_pin;
            }
        }
        // Pass 24A: Pre-arm Direct-MR-compatible 13 MiB persisting L2 cap once per prefill
        // (reset to 0 by W2L2PinResetGuard after prefill sync so decode is 100% untouched!).
        const size_t p24a_pin = ds41::prefill_p24a::prearm_p24a_l2_pin_bytes(
            M, l2_persist_max_bytes_, l2_policy_max_win_bytes_,
            ds41::prefill_p24a::env_w2_p24a_enabled(),
            ds41::prefill_p24a::env_w2_p24a_l2pin_mb());
        if (p24a_pin > want_pin) want_pin = p24a_pin;
        if (want_pin > 0u) {
            ensure_w2_l2_pin_limit(want_pin);
        }
    }
    struct W2L2PinResetGuard {
        Ds41Tp4Runtime* rt;
        ~W2L2PinResetGuard() noexcept { rt->reset_w2_l2_pin_limit(); }
    };
    W2L2PinResetGuard w2_l2_pin_reset_guard{this};
    tetris_last_m_ = 0;
    tetris_last_tap_mask_ = 0u;
    const uint8_t tetris_step_tap_mask =
        (moe_tetris_capture_enabled_ && M >= 1 && M <= ds41::moe_tetris::kMaxTetrisM &&
         weights_->rank() == 0 && d_tetris_eids_ != nullptr && h_tetris_eids_ != nullptr)
            ? ds41::moe_tetris::compute_tap_mask(cfg_.start_layer, cfg_.end_layer)
            : 0u;
    const bool short_prompt_lpt = p36a::prompt_lpt(M, env_batch_invariant_exact() > 0,
        contiguous_single_slot, last_only_head && do_head, prompt_total_len, positions[M - 1]) &&
        env_flag_default_on("DS41_TTFT_LPT");
    const bool short_prompt = profile_experts_ && M > 1 && M <= kDecodeGraphMaxM &&
        last_only_head && prompt_total_len > 0 && contiguous_single_slot &&
        static_cast<uint32_t>(positions[M - 1] + 1) == prompt_total_len && M < env_sp_min_m();
    uint64_t* const prompt_stamps = short_prompt ? reinterpret_cast<uint64_t*>(
        reinterpret_cast<uint8_t*>(d_tetris_eids_) + ds41::moe_tetris::kTetrisBufBytes +
        ds41::c1::kCountBytes) : nullptr;
    int graph_segments = 0;
    const bool with_draft = d_stage_stamps_ && draft_profile_pending_;
    if (with_draft) draft_profile_pending_ = false;
    staged_seed_.clear();
    auto sync_forward = [&](bool decode, const char* tag, bool copy_taps = true, bool queue_c1 = false,
                            bool stage_seed = false,
                            const std::function<bool()>& pre_retire_check = nullptr) -> bool {
        const bool counts = (decode || short_prompt) && profile_experts_ && M <= kDecodeGraphMaxM;
        const auto dma = ds41::c1::transfer(ds41::moe_tetris::kTetrisBufBytes,
            decode && copy_taps && tetris_step_tap_mask != 0u, counts);
        if (dma.bytes && !check_cuda(cudaMemcpyAsync(
                reinterpret_cast<uint8_t*>(h_tetris_eids_) + dma.offset,
                reinterpret_cast<uint8_t*>(d_tetris_eids_) + dma.offset,
                dma.bytes + (short_prompt ? ds41::p35a::kStampBytes : 0u),
                cudaMemcpyDeviceToHost, stream_), "D2H router telemetry", err_out)) return false;
        const bool stages = d_stage_stamps_ && (prestaged_engram_mask_ & 0x80u);
        if (stages && !check_cuda(cudaMemcpyAsync(
                h_stage_stamps_, d_stage_stamps_, p38a::bytes(), cudaMemcpyDeviceToHost, stream_),
                "D2H decode stages", err_out)) return false;
        if (queue_c1) {
            // The input arrays only describe the graph shape and previous anchor.
            // Device winners supply the actual token, position and commit rows.
            // The target launches have captured their slab addresses. DSpark
            // and its optional continuation use the original scratch pointers.
            dec_meta_slab_guard.restore();
            const auto& plan = pipe->plan;
            const int32_t anchor = plan.base - 1;
            int32_t unused[c1_pipe::kMaxDraft];
            float conf[c1_pipe::kMaxDraft];
            ++pipe->sequence;
            pipe->epoch = kv_pool_.slot_reset_epoch(plan.slot);
            pipe->queueing = true;
            const bool ok = draft_dspark_block(slot_ids, token_ids, &anchor, 1, plan.draft_k,
                sample_params, pipe->gcouple, unused, err_out, conf);
            pipe->queueing = false;
            if (!ok || !check_cuda(c1_pipe::poll(pipe->current().verified, pipe->sequence, stream_),
                                   "C1 verification", err_out)) return false;
            // P0.2: Validate in-graph Engram telemetry + cross-rank fault agreement BEFORE
            // `finish_prefetch()` clears `pf_ingraph_seq_` or starts the next C1 draft prefetch!
            if (pre_retire_check && !pre_retire_check()) {
                (void)cudaStreamSynchronize(stream_);
                return false;
            }
            const auto& slot = pipe->current();
            if (!slot.fault && !slot.packet.reason && engram_.start_c1_prefetch &&
                h_dspark_stream_mb_ && engram_dpf::engram_draft_prefetch_enabled_from_env()) {
                // Retire the batch before rearming its mailbox or recycling caches.
                if (engram_.finish_prefetch) engram_.finish_prefetch();
                h_dspark_stream_mb_->arm_host(++dspark_stream_gen_, 1, plan.draft_k);
                pipe->prefetch_started = engram_.start_c1_prefetch(*pipe, h_dspark_stream_mb_);
            }
        } else if (stage_seed) {
            // Every output copy is queued: wait for those only, and let the GPU seed the DSpark window
            // of all rows behind them while the host accepts.
            if (!check_cuda(cudaEventRecord(ev_fwd_out_, stream_), tag, err_out) ||
                !stage_dspark_seed(positions, M, err_out) ||
                !check_cuda(cudaEventSynchronize(ev_fwd_out_), tag, err_out)) return false;
        } else if (!check_cuda(cudaStreamSynchronize(stream_), tag, err_out)) return false;
        if (stages) {
            const auto t = p36a::summarize(h_stage_stamps_, cfg_.start_layer, cfg_.end_layer);
            if (t.valid && cfg_.start_layer == 0 && cfg_.end_layer == kNumLayers) {
                auto gap_us = [&](int l) {
                    return (h_stage_stamps_[p36a::offset(l, p36a::AttnMhc)] -
                            h_stage_stamps_[p36a::offset(l - 1, p36a::LayerEnd)]) * 0.001;
                };
                const double g1 = gap_us(1), g14 = gap_us(14);
                std::fprintf(stderr, "[ds41_prof] DECODE_GAPS M=%d segments=%d "
                             "L1_us=%.3f L14_us=%.3f total_us=%.3f\n",
                             M, graph_segments, g1, g14, g1 + g14);
            }
            const auto& d = dspark_profile_;
            const bool draft = with_draft && d.chunks;
            std::fprintf(stderr,
                "[ds41_prof] rank=0 DECODE_STAGE M=%d graph_segments=%d valid=%d unit=us "
                "attn_mhc=%.2f attn_qkv=%.2f attn_kv_idx_flash=%.2f attn_wo_ar=%.2f "
                "ffn_mhc=%.2f router_shared=%.2f routed_moe=%.2f moe_ar=%.2f lm_head=%.2f "
                "dspark_body=%.2f dspark_head=%.2f dspark_prep=%.2f dspark_rollout=%.2f "
                "dspark_attn=%.2f dspark_moe=%.2f dspark_ar=%.2f dspark_host_steps=%u\n",
                M, graph_segments, int(t.valid), t.us(p36a::AttnMhc), t.us(p36a::AttnQkv),
                t.us(p36a::AttnKvIdxFlash), t.us(p36a::AttnWoAr), t.us(p36a::FfnMhc),
                t.us(p36a::RouterShared), t.us(p36a::RoutedMoe), t.us(p36a::MoeAr),
                t.head_ns * 0.001, draft ? d.body_ms * 1000 : 0, draft ? d.head_ms * 1000 : 0,
                draft ? d.prep_ms * 1000 : 0, draft ? d.roll_ms * 1000 : 0,
                draft ? d.attn_ms * 1000 : 0, draft ? d.moe_ms * 1000 : 0,
                draft ? d.ar_ms * 1000 : 0, draft ? d.host_steps : 0u);
            if (p38a::detail() && t.valid) {
                p38a::Trace trace;
                for (int l = cfg_.start_layer; l < cfg_.end_layer; ++l) trace.add(h_stage_stamps_, l);
                trace.print(M);
            }
        }
        if (counts) {
            const auto* values = reinterpret_cast<const int32_t*>(
                h_tetris_eids_ + ds41::moe_tetris::kTetrisBufElems);
            const auto stats = ds41::c1::summarize(values, cfg_.start_layer, cfg_.end_layer, M);
            if (short_prompt) {
                const auto* stamps = reinterpret_cast<const uint64_t*>(values + kNumLayers);
                std::fprintf(stderr, "[ds41_prof] rank=0 PROMPT M=%d moe_region_ms=%.3f\n",
                             M, ds41::p35a::moe_region_ms(stamps, cfg_.start_layer, cfg_.end_layer));
            }
            std::string layers;
            for (int i = 0; i < stats.layers; ++i) {
                if (i) layers += ',';
                layers += std::to_string(values[cfg_.start_layer + i]);
            }
            std::fprintf(stderr, "[ds41_prof] rank=0 EXPERTS M=%d first=%d layers=%d "
                "mean_active=%.3f weight_ms_245=%.3f active=[%s]\n",
                M, cfg_.start_layer, stats.layers, stats.mean(), stats.weight_ms_245(), layers.c_str());
        }
        return true;
    };

    // 1. Upload batch metadata via pinned staging:
    //    - M <= kDecodeGraphMaxM (!use_inline_win_prev): ONE single batched pinned->device DMA (Pass 17G Part 3!)
    //    - M > kDecodeGraphMaxM or use_inline_win_prev: individual H2D path for large prefill buffers
    const size_t meta_i32_bytes = static_cast<size_t>(M) * sizeof(int32_t);
    auto fill_win_prev_small = [&](int32_t* h_win_prev_ptr) {
        const size_t win_elems = static_cast<size_t>(M) * kSwaWindow;
        std::memset(h_win_prev_ptr, 0xFF, win_elems * sizeof(int32_t));
        if (contiguous_single_slot) {
            const int p0 = positions[0];
            for (int m = 0; m < M; ++m) {
                const int pm = p0 + m;
                const int win_start = std::max(0, pm - kSwaWindow + 1);
                const int win_len = pm - win_start + 1;
                int32_t* dst_row = h_win_prev_ptr + static_cast<size_t>(m) * kSwaWindow;
                const int first_in_batch = std::max(0, p0 - win_start);
                for (int w = first_in_batch; w < win_len; ++w) {
                    dst_row[w] = (win_start + w) - p0;
                }
            }
        } else {
            // Fast O(M^2) zero-alloc flat lookup (for decode M=1..96, typically 6..32 -> < 1 us, 0 heap allocs!)
            for (int m = 0; m < M; ++m) {
                const int32_t sm = slot_ids[m];
                const int32_t pm = positions[m];
                const int32_t win_start = std::max(0, pm - kSwaWindow + 1);
                int32_t* dst_row = h_win_prev_ptr + static_cast<size_t>(m) * kSwaWindow;
                for (int j = 0; j < M; ++j) {
                    if (slot_ids[j] == sm) {
                        const int32_t pj = positions[j];
                        if (pj >= win_start && pj <= pm) {
                            dst_row[pj - win_start] = j;
                        }
                    }
                }
            }
            if (kv_pool_.has_active_fork()) {
                const int nf = kv_pool_.num_active_forks();
                for (int f = 0; f < nf; ++f) {
                    const int f_src  = kv_pool_.fork_src_slot(f);
                    const int f_dst  = kv_pool_.fork_dst_slot(f);
                    const int f_base = kv_pool_.fork_base_pos(f);
                    const int f_j    = kv_pool_.fork_j_star(f);
                    for (int m = 0; m < M; ++m) {
                        if (slot_ids[m] != f_dst) continue;
                        const int win_start = std::max(0, positions[m] - kSwaWindow + 1);
                        const int p_lo = std::max(win_start, f_base);
                        const int p_hi = std::min(positions[m] - 1, f_base + f_j);
                        int32_t* dst_row = h_win_prev_ptr + static_cast<size_t>(m) * kSwaWindow;
                        for (int j = 0; j < M; ++j) {
                            if (slot_ids[j] == f_src) {
                                const int pj = positions[j];
                                if (pj >= p_lo && pj <= p_hi) {
                                    dst_row[pj - win_start] = j;
                                }
                            }
                        }
                    }
                }
            }
        }
    };
    auto fill_tap_dst = [&](int32_t* dst_tap) {
        int32_t slot_max_pos[ds41::kMaxSlots];
        int32_t slot_max_row[ds41::kMaxSlots];
        for (int s = 0; s < cfg_.max_slots; ++s) {
            slot_max_pos[s] = -1;
            slot_max_row[s] = -1;
        }
        std::memset(dst_tap, 0xFF, meta_i32_bytes);
        for (int m = 0; m < M; ++m) {
            const int32_t s = slot_ids[m];
            if (positions[m] >= slot_max_pos[s]) {
                slot_max_pos[s] = positions[m];
                slot_max_row[s] = m;
            }
        }
        for (int s = 0; s < cfg_.max_slots; ++s) {
            if (slot_max_row[s] >= 0) {
                dst_tap[slot_max_row[s]] = s;
            }
        }
    };
    auto fill_comp_pairs = [&](int32_t* pair_even, int32_t* save_even) {
        for (int m = 0; m < M; ++m) {
            pair_even[m] = -1;
            save_even[m] = ((positions[m] & 1) == 0) ? 1 : 0;
        }
        for (int m = 0; m < M; ++m) {
            if ((positions[m] & 1) == 1) {
                const int32_t ts = slot_ids[m];
                const int32_t tp = positions[m] - 1;
                bool found = false;
                for (int j = 0; j < M; ++j) {
                    if (slot_ids[j] == ts && positions[j] == tp) {
                        pair_even[m] = j;
                        save_even[j] = 0;
                        found = true;
                        break;
                    }
                }
                if (!found && kv_pool_.has_active_fork()) {
                    const int fi = kv_pool_.find_fork_index_by_dst(ts);
                    if (fi >= 0 &&
                        positions[m] == kv_pool_.fork_base_pos(fi) + kv_pool_.fork_j_star(fi) + 1) {
                        const int32_t f_src = kv_pool_.fork_src_slot(fi);
                        for (int j = 0; j < M; ++j) {
                            if (slot_ids[j] == f_src && positions[j] == tp) {
                                pair_even[m] = j;
                                break;
                            }
                        }
                    }
                }
            }
        }
    };

    if (use_dec_meta_slab) {
        auto* h_slab = h_dec_meta_slab_;
        std::memcpy(h_slab->slot_ids, slot_ids, meta_i32_bytes);
        std::memcpy(h_slab->positions, positions, meta_i32_bytes);
        if (token_ids) {
            std::memcpy(h_slab->token_ids, token_ids, meta_i32_bytes);
        }
        fill_tap_dst(h_slab->tap_slot_dst);
        if (want_prestage_decode) {
            fill_comp_pairs(h_slab->comp_pair_even, h_slab->comp_save_even);
            if (do_head && !skip_target_sample_eff) {
                for (int m = 0; m < M; ++m) {
                    h_slab->sample_pos[m]   = static_cast<uint64_t>(positions[m]);
                    h_slab->sample_seeds[m] = sample_params ? sample_params[m].seed : 0ULL;
                    h_slab->sample_temps[m] = sample_params ? sample_params[m].temperature : 0.0f;
                }
            }
        }
        if (kv_pool_.has_active_fork()) {
            const int nf = std::min(kv_pool_.num_active_forks(), Ds41KvPool::kMaxForkBranches);
            h_slab->fork_meta.num_forks = nf;
            h_slab->fork_meta.src_slot  = kv_pool_.fork_src_slot(0);
            h_slab->fork_meta.base_pos  = kv_pool_.fork_base_pos(0);
            for (int f = 0; f < Ds41KvPool::kMaxForkBranches; ++f) {
                h_slab->fork_meta.fork_slot[f] = (f < nf) ? kv_pool_.fork_dst_slot(f) : -1;
                h_slab->fork_meta.j_star[f]    = (f < nf) ? kv_pool_.fork_j_star(f)   : -1;
            }
        } else {
            h_slab->fork_meta.num_forks = 0;
        }
        fill_win_prev_small(h_slab->batch_win_prev);
        const size_t slab_copy_bytes = ds41::p17g::decode_meta_slab_copy_bytes(M, /*include_win_prev=*/true);
        if (!check_cuda(cudaMemcpyAsync(d_dec_meta_slab_, h_slab, slab_copy_bytes,
                                        cudaMemcpyHostToDevice, stream_),
                        "H2D decode_meta_slab", err_out)) {
            return false;
        }
    } else {
        std::memcpy(h_fwd_slot_ids_, slot_ids, meta_i32_bytes);
        std::memcpy(h_fwd_positions_, positions, meta_i32_bytes);
        if (!check_cuda(cudaMemcpyAsync(d_slot_ids_, h_fwd_slot_ids_, meta_i32_bytes,
                                        cudaMemcpyHostToDevice, stream_), "H2D slot_ids", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_positions_, h_fwd_positions_, meta_i32_bytes,
                                        cudaMemcpyHostToDevice, stream_), "H2D positions", err_out)) {
            return false;
        }
        if (token_ids) {
            std::memcpy(h_fwd_token_ids_, token_ids, meta_i32_bytes);
            if (!check_cuda(cudaMemcpyAsync(d_token_ids_, h_fwd_token_ids_, meta_i32_bytes,
                                            cudaMemcpyHostToDevice, stream_), "H2D token_ids", err_out)) {
                return false;
            }
        }
        if (!use_inline_win_prev) {
            const size_t win_elems = static_cast<size_t>(M) * kSwaWindow;
            std::vector<int32_t> h_win_prev_vec;
            int32_t* h_win_prev_ptr = nullptr;
            if (M <= kDecodeGraphMaxM && h_fwd_win_prev_ != nullptr) {
                h_win_prev_ptr = h_fwd_win_prev_;
                fill_win_prev_small(h_win_prev_ptr);
            } else {
                h_win_prev_vec.assign(win_elems, -1);
                h_win_prev_ptr = h_win_prev_vec.data();
                if (contiguous_single_slot) {
                    const int p0 = positions[0];
                    for (int m = 0; m < M; ++m) {
                        const int pm = p0 + m;
                        const int win_start = std::max(0, pm - kSwaWindow + 1);
                        const int win_len = pm - win_start + 1;
                        int32_t* dst_row = h_win_prev_ptr + static_cast<size_t>(m) * kSwaWindow;
                        const int first_in_batch = std::max(0, p0 - win_start);
                        for (int w = first_in_batch; w < win_len; ++w) {
                            dst_row[w] = (win_start + w) - p0;
                        }
                    }
                } else {
                    // Pass 17H.5: Flat slot-indexed CSR + O(1) LUT builder (replaces M > 96 std::unordered_map, -5 ms C16 TTFT!)
                    SwaWinPrevForkSpec fork_specs[4]{};
                    int n_fork_specs = 0;
                    if (kv_pool_.has_active_fork()) {
                        const int nf = std::min(kv_pool_.num_active_forks(), 4);
                        for (int f = 0; f < nf; ++f) {
                            fork_specs[n_fork_specs++] = {
                                kv_pool_.fork_src_slot(f),
                                kv_pool_.fork_dst_slot(f),
                                kv_pool_.fork_base_pos(f),
                                kv_pool_.fork_j_star(f),
                            };
                        }
                    }
                    fill_swa_win_prev_flat(
                        h_win_prev_ptr, slot_ids, positions, M, cfg_.max_slots, kSwaWindow,
                        h_win_prev_scratch_, (n_fork_specs > 0) ? fork_specs : nullptr, n_fork_specs);
                }
            }
            if (!check_cuda(cudaMemcpyAsync(d_batch_win_prev_, h_win_prev_ptr,
                                            win_elems * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream_), "H2D batch_win_prev", err_out)) {
                return false;
            }
        }
        if (kv_pool_.has_active_fork() && d_fork_meta_ != nullptr) {
            ForkMetaDev fm{};
            const int nf = std::min(kv_pool_.num_active_forks(), Ds41KvPool::kMaxForkBranches);
            fm.num_forks = nf;
            fm.src_slot  = kv_pool_.fork_src_slot(0);
            fm.base_pos  = kv_pool_.fork_base_pos(0);
            for (int f = 0; f < Ds41KvPool::kMaxForkBranches; ++f) {
                fm.fork_slot[f] = (f < nf) ? kv_pool_.fork_dst_slot(f) : -1;
                fm.j_star[f]    = (f < nf) ? kv_pool_.fork_j_star(f)   : -1;
            }
            if (!check_cuda(cudaMemcpyAsync(d_fork_meta_, &fm, sizeof(ForkMetaDev),
                                            cudaMemcpyHostToDevice, stream_), "H2D fork_meta", err_out)) {
                return false;
            }
        }
        fill_tap_dst(h_fwd_tap_dst_);
        if (!check_cuda(cudaMemcpyAsync(d_tap_slot_dst_, h_fwd_tap_dst_,
                                        meta_i32_bytes,
                                        cudaMemcpyHostToDevice, stream_), "H2D tap_slot_dst", err_out)) {
            return false;
        }
    }

    if (hfd_upd_pending_ && ev_hfd_upd_done_ != nullptr) {
        (void)cudaStreamWaitEvent(stream_, ev_hfd_upd_done_, 0);
        hfd_upd_pending_ = false;
    }
    pb_cert_zhat_active_   = false;
    pb_cert_zhat_M_        = 0;
    last_draft_top8_valid_   = false;
    last_draft_top8_is_pi_   = false;
    last_draft_top8_K_       = 0;
    last_draft_top8_B_       = 0;
    last_draft_sparse_valid_ = false;
    last_draft_sparse_K_     = 0;
    last_dspark_cont_ctx_.valid = false;
    // Classify batch for official 128-token DSpark SWA KV cache auto-seeding:
    //   - `is_prefill_chunk`: prefill chunk (never speculative verify where rejected rows must not write!)
    //   - `all_slots_unique`: single-row decode or multi-slot non-spec decode (every row is committed!)
    bool all_slots_unique = true;
    if (M > 1) {
        if (contiguous_single_slot) {
            all_slots_unique = false;
        } else {
            std::vector<uint8_t> seen(static_cast<size_t>(cfg_.max_slots), 0u);
            for (int m = 0; m < M; ++m) {
                const int s = slot_ids[m];
                if (seen[static_cast<size_t>(s)]) {
                    all_slots_unique = false;
                    break;
                }
                seen[static_cast<size_t>(s)] = 1u;
            }
        }
    }
    const bool is_prefill_chunk =
        (M > 1) && (last_only_head || !do_head || (prompt_total_len > 0u) ||
                    (contiguous_single_slot && (positions[0] == 0 || M > kMaxSpecK + 1)));
    const bool auto_seed_dspark_win =
        has_dspark() && env_dspark_win_kv() && (is_prefill_chunk || all_slots_unique);

    // =========================================================================
    // Pass 6A: Single-Graph 40-Layer TP4 Decode Fast-Path (`DS41_CUDA_GRAPH=1`)
    //   Captures embed + all 40 layers (incl. GPU-polled Direct-4 RoCE ring!) +
    //   taps + last_hidden + LM head + local argmax in ONE cudaGraphExec_t!
    // =========================================================================
    {
        // Pass 6A P0-2: Decide Engram/KV prestaging purely from deterministic batch & cluster-agreed
        // properties (`should_prestage_decode`), NEVER conditioned on rank-local graph-cache health!
        if (want_prestage_decode) {
            const auto& precheck = pipe_cmd && reused_draft && comm_.check_queued_fault
                ? comm_.check_queued_fault : comm_.check_fault;
            if (precheck && !precheck()) {
                if (err_out) *err_out = "TP4 comm/ring already faulted before decode forward";
                return false;
            }
            // 1. Pre-upload 2:1 compressed KV pair/save metadata ONCE per step via pinned staging
            //    (already uploaded inside the single `decode_meta_slab` DMA when `use_dec_meta_slab == true`!)
            if (!use_dec_meta_slab) {
                fill_comp_pairs(h_fwd_pair_even_, h_fwd_save_even_);
                if (!check_cuda(cudaMemcpyAsync(d_comp_pair_even_, h_fwd_pair_even_,
                                                meta_i32_bytes,
                                                cudaMemcpyHostToDevice, stream_), "H2D comp_pair_even", err_out) ||
                    !check_cuda(cudaMemcpyAsync(d_comp_save_even_, h_fwd_save_even_,
                                                meta_i32_bytes,
                                                cudaMemcpyHostToDevice, stream_), "H2D comp_save_even", err_out)) {
                    return false;
                }
            }

            // 2. Pre-ensure compressed KV page table capacity for all KV source layers BEFORE graph launch!
            static constexpr int kKvSrcLayers[4] = {2, 8, 14, 20};
            for (int lid : kKvSrcLayers) {
                if (lid < cfg_.start_layer || lid >= cfg_.end_layer || !weights_->has_layer(lid)) continue;
                const int ratio = compress_ratio_for_layer(lid);
                const int src_idx = kv_source_index_for_layer(lid);
                if (ratio <= 0 || src_idx < 0) continue;
                for (int m = 0; m < M; ++m) {
                    const int c_need = (positions[m] + 1) / ratio;
                    if (c_need > 0) {
                        if (!kv_pool_.ensure_compressed_capacity(slot_ids[m], src_idx, c_need, stream_)) {
                            if (err_out) *err_out = "Ds41KvPool compressed page pool exhausted";
                            return false;
                        }
                        if (c_need > kv_pool_.slot_comp_len(slot_ids[m], src_idx)) {
                            kv_pool_.set_slot_comp_len(slot_ids[m], src_idx, c_need);
                        }
                    }
                }
            }

            // 3. Upload per-step sampling params via pinned staging BEFORE Segment A / graph launch
            //    (already uploaded inside the single `decode_meta_slab` DMA when `use_dec_meta_slab == true`!)
            if (!use_dec_meta_slab && do_head && !skip_target_sample_eff) {
                for (int m = 0; m < M; ++m) {
                    h_fwd_spos_[m]  = static_cast<uint64_t>(positions[m]);
                    h_fwd_seeds_[m] = sample_params ? sample_params[m].seed : 0ULL;
                    h_fwd_temps_[m] = sample_params ? sample_params[m].temperature : 0.0f;
                }
                if (!check_cuda(cudaMemcpyAsync(d_sample_seeds_, h_fwd_seeds_, static_cast<size_t>(M) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D seeds", err_out) ||
                    !check_cuda(cudaMemcpyAsync(d_sample_pos_, h_fwd_spos_, static_cast<size_t>(M) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D spos", err_out) ||
                    !check_cuda(cudaMemcpyAsync(d_sample_temps_, h_fwd_temps_, static_cast<size_t>(M) * sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D temps", err_out)) {
                    return false;
                }
            }

            // 4. Build exact 0-ULP base DecodeGraphKey covering every host branch inside M <= kDecodeGraphMaxM (96)
            int max_pos_batch = 0;
            int min_pos_batch = (M > 0) ? positions[0] : 0;
            bool all_same_slot = true;
            for (int m = 0; m < M; ++m) {
                if (positions[m] > max_pos_batch) max_pos_batch = positions[m];
                if (positions[m] < min_pos_batch) min_pos_batch = positions[m];
                if (m > 0 && slot_ids[m] != slot_ids[0]) all_same_slot = false;
            }
            const bool lctx_on = env_longctx_opt();
            DecodeGraphKey gkey_base{};
            gkey_base.M                  = M;
            gkey_base.short_ctx          = (max_pos_batch < 32) ? 1u : 0u;
            gkey_base.all_same_slot      = (M >= 64 && all_same_slot) ? 1u : 0u;
            gkey_base.has_spec_snapshot  = kv_pool_.has_active_fork() ? 2u : (kv_pool_.has_any_spec_snapshot() ? 1u : 0u);
            gkey_base.do_head            = do_head ? 1u : 0u;
            gkey_base.engram_mask        = 0u;
            gkey_base.kernel_flags       = static_cast<uint8_t>(
                (env_tc_decode_gemv() ? 1u : 0u) |
                (env_wide_sh() ? 2u : 0u) |
                (env_l2pf() ? 4u : 0u) |
                (env_decode_fused() ? 8u : 0u) |
                (lctx_on ? 16u : 0u) |
                ((env_batch_invariant_exact() > 0) ? 32u : 0u) |
                ((max_pos_batch >= 16384) ? 64u : 0u) |
                ((lctx_on && min_pos_batch >= 16384) ? 128u : 0u));
            gkey_base.keep_full_logits   = keep_full_logits_graph_ok ? 1u : 0u;
            gkey_base.skip_target_sample = skip_target_sample_eff ? 1u : 0u;
            gkey_base.segment            = kDecodeGraphSegmentFull;
            const bool use_graph_ring_argmax =
                do_head && !skip_target_sample_eff &&
                (weights_->world_size() == kWorldSize) &&
                static_cast<bool>(comm_.allgather_decode_bytes) &&
                comm_.allgather_decode_bytes_graph_capturable &&
                (d_lm_arg_local_ != nullptr) && (d_lm_arg_gather_ != nullptr) &&
                env_graph_ring_argmax();
            gkey_base.short_idx_skip     = static_cast<uint8_t>(
                decode_short_idx_skip_mask(max_pos_batch, env_decode_short_idx_skip()) |
                (use_pb_cert_stage1_graph ? 0x04u : 0x00u) |
                (use_graph_ring_argmax ? 0x08u : 0x00u) |
                (static_cast<uint8_t>(ds41::p17g::parse_head_split_env()) << 4));
            gkey_base.longctx_flags = lctx_on ? (env_longctx_shared_idx() ? 1u : 0u) |
                                                (env_longctx_cert_prune() ? 2u : 0u) : 0u;
            gkey_base.lctx_runs = lctx_decode_graph_mask(lctx_on, all_same_slot, gkey_base.short_idx_skip);
            gkey_base.generation         = decode_graphs_.generation();

            struct PreloadScopeGuard {
                Ds41Tp4Runtime* rt;
                ~PreloadScopeGuard() noexcept {
                    rt->comp_pair_preloaded_ = false;
                    rt->kv_cap_prechecked_ = false;
                    rt->prestaged_engram_mask_ = 0u;
                }
            };
            comp_pair_preloaded_ = true;
            kv_cap_prechecked_ = true;
            prestaged_engram_mask_ = 0x80u;
            PreloadScopeGuard preload_guard{this};

            // Pass 6A P0-2 / Pass 12A: Only consult graph cache when locally healthy & enabled;
            // when disabled or capture fails, still execute the exact same prestaged segment
            // `run_decode_graph_segment(...)` eagerly so all 4 ranks stay in lockstep!
            const bool allow_graph_cache = DecodeGraphGate::should_attempt(gin);
            auto exec_decode_segment = [&](uint8_t segment, uint8_t cur_engram_bits) -> bool {
                const DecodeGraphKey skey = make_decode_graph_segment_key(gkey_base, segment, cur_engram_bits);
                cudaGraphExec_t exec = nullptr;
                bool launched_graph = false;
                if (allow_graph_cache && !decode_graphs_.is_disabled_by_error()) {
                    if (decode_graphs_.find(skey, exec)) {
                        if (!check_cuda(cudaGraphLaunch(exec, stream_), "cudaGraphLaunch decode", err_out)) {
                            return false;
                        }
                        launched_graph = true;
                    } else if (decode_graphs_.should_capture_on_miss(skey)) {
                        cudaError_t cap_begin = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
                        if (cap_begin == cudaSuccess) {
                            std::string cap_err;
                            const bool body_ok = run_decode_graph_segment(
                                slot_ids, token_ids, positions, M, segment, do_head, &cap_err,
                                keep_full_logits_graph_ok, skip_target_sample_eff, use_pb_cert_stage1_graph,
                                use_graph_ring_argmax);
                            cudaGraph_t graph = nullptr;
                            cudaError_t cap_end = cudaStreamEndCapture(stream_, &graph);
                            if (body_ok && cap_end == cudaSuccess && graph != nullptr) {
                                cudaGraphExec_t new_exec = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                                cudaError_t inst_err = cudaGraphInstantiate(&new_exec, graph, 0);
#else
                                cudaError_t inst_err = cudaGraphInstantiate(&new_exec, graph, nullptr, nullptr, 0);
#endif
                                (void)cudaGraphDestroy(graph);
                                if (inst_err == cudaSuccess && new_exec != nullptr) {
                                    decode_graphs_.insert(skey, new_exec);
                                    if (!check_cuda(cudaGraphLaunch(new_exec, stream_), "cudaGraphLaunch new decode", err_out)) {
                                        return false;
                                    }
                                    launched_graph = true;
                                } else {
                                    (void)cudaGetLastError();
                                    decode_graphs_.record_capture_failure();
                                    std::fprintf(stderr,
                                        "[ds41_tp4] rank=%d CUDA Graph instantiate failed for M=%d seg=%u (%s); falling back to prestaged eager\n",
                                        weights_->rank(), M, static_cast<unsigned>(segment), cudaGetErrorString(inst_err));
                                }
                            } else {
                                if (graph != nullptr) (void)cudaGraphDestroy(graph);
                                (void)cudaGetLastError();
                                aux_stream_used_ = false;
                                decode_graphs_.record_capture_failure();
                                std::fprintf(stderr,
                                    "[ds41_tp4] rank=%d CUDA Graph capture failed for M=%d seg=%u (end=%s, body=%s); falling back to prestaged eager\n",
                                    weights_->rank(), M, static_cast<unsigned>(segment), cudaGetErrorString(cap_end), cap_err.c_str());
                            }
                        } else {
                            (void)cudaGetLastError();
                            decode_graphs_.record_capture_failure();
                        }
                    }
                }
                if (d_stage_stamps_ && launched_graph) ++graph_segments;
                if (!launched_graph) {
                    decode_graphs_.record_eager_fallback();
                    if (!run_decode_graph_segment(
                            slot_ids, token_ids, positions, M, segment, do_head, err_out,
                            keep_full_logits_graph_ok, skip_target_sample_eff, use_pb_cert_stage1_graph,
                            use_graph_ring_argmax)) {
                        return false;
                    }
                }
                return true;
            };

            // 5. Pass 12A: 3-Segment Overlapped Engram Decode CUDA Graph (`DS41_GRAPH_ENGRAM_SPLIT=1`)
            //    Decouples L1 & L14 NVMe/legacy-QP RoCE from GPU Direct-MR Ring execution:
            //      - Seg A (`embed + L0`): launches IMMEDIATELY (0.00 ms wait for Engram!)
            //      - Host fetches L1 Engram & queues async H2D on `stream_` while GPU executes L0
            //      - Seg B (`L1..L13`): launches FIFO after L1 H2D
            //      - Host fetches L14 Engram & queues async H2D while GPU executes L1..L13 (~9.5 ms hidden!)
            //      - Seg C (`L14..L39 + last_hidden + optional head`): launches FIFO after L14 H2D
            const int l1_lid  = ds41::kEngramLayers[0];
            const int l14_lid = ds41::kEngramLayers[1];
            const bool has_l1_engram =
                (l1_lid >= cfg_.start_layer && l1_lid < cfg_.end_layer &&
                 weights_->has_layer(l1_lid) && weights_->layer(l1_lid).engram.valid());
            const bool has_l14_engram =
                (l14_lid >= cfg_.start_layer && l14_lid < cfg_.end_layer &&
                 weights_->has_layer(l14_lid) && weights_->layer(l14_lid).engram.valid());
            const bool use_engram_split = DecodeGraphGate::should_split_engram_graph(
                graph_engram_split_enabled_,
                static_cast<bool>(engram_.fetch_rows),
                cfg_.start_layer,
                cfg_.end_layer,
                has_l1_engram,
                has_l14_engram,
                l1_lid,
                l14_lid);

            ds41::engram_ingraph::EngramInGraphStepDesc ig_desc{};
            bool use_engram_ingraph = false;
            bool ig_l14_early = false;
            bool ig_l14_early_ok = true;
            std::string ig_l14_early_err;
            if (DecodeGraphGate::should_use_engram_ingraph(
                    graph_engram_ingraph_enabled_,
                    use_engram_split,
                    static_cast<bool>(engram_.query_ingraph_step),
                    /*has_dispatch_buf=*/true,
                    M)) {
                const bool ig_expected =
                    !engram_.is_ingraph_batch_expected || engram_.is_ingraph_batch_expected(M);
                if (ig_expected) {
                    const bool local_ready =
                        !engram_ig_stream_quarantined_ &&
                        h_engram_ig_dispatch_ != nullptr && d_engram_ig_dispatch_ != nullptr &&
                        engram_.query_ingraph_step(slot_ids, token_ids, positions, M, &ig_desc) &&
                        ig_desc.seq != 0ULL &&
                        ig_desc.d_ctrl[0] != nullptr && ig_desc.d_ctrl[1] != nullptr &&
                        ig_desc.d_raw[0] != nullptr && ig_desc.d_raw[1] != nullptr &&
                        ig_desc.d_telem[0] != nullptr && ig_desc.d_telem[1] != nullptr;
                    if (local_ready) {
                        use_engram_ingraph = true;
                    } else if (weights_->world_size() > 1) {
                        // P0.4: Deterministic cluster gate expected an in-graph batch; never silently
                        // fall back on one rank while peers run in-graph. Poison transport & fail closed.
                        if (comm_.poison_transport) comm_.poison_transport();
                        if (err_out) {
                            *err_out = "Engram in-graph batch expected by cluster config but unavailable/quarantined on rank";
                        }
                        return false;
                    }
                }
            }

            struct InGraphScopeGuard {
                Ds41Tp4Runtime* rt = nullptr;
                uint64_t seq = 0ULL;
                bool l14_early = false;
                bool finalized = false;
                ~InGraphScopeGuard() noexcept {
                    if (rt) {
                        if (!finalized && seq != 0ULL) {
                            // P1.1: On any early/error exit, publish terminal kError sentinels FIRST
                            // and drain GPU streams so no kernel can still read mapped slots/dispatch.
                            if (l14_early && rt->h_l14_early_kv_ctrl_ != nullptr) {
                                const uint32_t sidx = ds41::engram_ingraph::slot_index_for_seq(seq);
                                (void)ds41::engram_ingraph::cas_publish_state_host(
                                    &rt->h_l14_early_kv_ctrl_[sidx].state_seq,
                                    seq,
                                    ds41::engram_ingraph::SlotStatus::kError);
                            }
                            if (rt->engram_.cancel_ingraph_step) {
                                rt->engram_.cancel_ingraph_step(seq);
                            }
                            if (rt->comm_.poison_transport) {
                                rt->comm_.poison_transport();
                            }
                            if (!rt->engram_ig_stream_quarantined_) {
                                (void)rt->drain_streams(); // sets engram_ig_stream_quarantined_ on CUDA error
                            }
                        }
                        rt->ingraph_engram_active_ = false;
                        rt->ingraph_engram_desc_ = {};
                    }
                }
            };
            InGraphScopeGuard ig_scope_guard{use_engram_ingraph ? this : nullptr, ig_desc.seq, false, false};

            bool ig_finalized = false;
            bool ig_final_ok = true;
            auto finalize_ingraph_engram = [&]() -> bool {
                if (!use_engram_ingraph) return true;
                if (ig_finalized) return ig_final_ok;
                ig_finalized = true;

                // P0.3: Check device fault telemetry FIRST so a GPU timeout never waits unboundedly
                // on a stalled host producer.
                const uint32_t f_l1 = (ig_desc.h_telem[0] != nullptr)
                    ? __atomic_load_n(&ig_desc.h_telem[0]->fault, __ATOMIC_ACQUIRE)
                    : ds41::engram_ingraph::kFaultNone;
                const uint32_t f_l14 = ig_l14_early
                    ? __atomic_load_n(&h_l14_early_telem_->fault, __ATOMIC_ACQUIRE)
                    : ((ig_desc.h_telem[1] != nullptr)
                           ? __atomic_load_n(&ig_desc.h_telem[1]->fault, __ATOMIC_ACQUIRE)
                           : ds41::engram_ingraph::kFaultNone);
                const bool dev_faulted =
                    (f_l1 != ds41::engram_ingraph::kFaultNone) ||
                    (f_l14 != ds41::engram_ingraph::kFaultNone) ||
                    !ig_l14_early_ok;

                bool l1_ok = true;
                bool l14_ok = true;
                bool worker_timed_out = false;
                bool finish_ok = true;
                if (engram_.finish_ingraph_step) {
                    const uint64_t wait_budget_ns = dev_faulted ? 5000000ULL : engram_ingraph_timeout_ns_;
                    finish_ok = engram_.finish_ingraph_step(
                        ig_desc.seq, wait_budget_ns, &l1_ok, &l14_ok, &worker_timed_out);
                }

                const bool local_ok = finish_ok && l1_ok && l14_ok && !worker_timed_out && !dev_faulted;
                // P0.4: Step-wide cross-rank fault agreement BEFORE committing KV or accepting outputs!
                // Safe on `peer_links_` because both L1/L14 workers have finished (or cluster is already
                // poisoned on `worker_timed_out`, making `cluster_all_ranks_ok` return false immediately).
                const bool all_ok = cluster_all_ranks_ok(
                    local_ok, ds41::engram_ingraph::kFaultAgreeTag ^ ig_desc.seq);
                if (!all_ok) {
                    if (comm_.poison_transport) comm_.poison_transport();
                    if (ig_l14_early && s_early_ != nullptr && !engram_ig_stream_quarantined_) {
                        // P0.3: Deadline-bounded drain on `s_early_` (never unbounded cudaStreamSynchronize).
                        bool early_drained = false;
                        if (ev_early_join_ != nullptr &&
                            cudaEventRecord(ev_early_join_, s_early_) == cudaSuccess) {
                            const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
                            uint32_t spins = 0u;
                            for (;;) {
                                const cudaError_t q = cudaEventQuery(ev_early_join_);
                                if (q == cudaSuccess) { early_drained = true; break; }
                                if (q != cudaErrorNotReady) break;
                                if (std::chrono::steady_clock::now() >= dl) break;
                                if (++spins > 64u) std::this_thread::yield();
                            }
                        }
                        if (!early_drained) engram_ig_stream_quarantined_ = true;
                    }
                    ig_final_ok = false;
                    if (err_out) {
                        *err_out = "Engram in-graph wait failed/disagreed across ranks (seq=" +
                                   std::to_string(ig_desc.seq) +
                                   " local_ok=" + std::to_string(local_ok ? 1 : 0) +
                                   " l1_ok=" + std::to_string(l1_ok ? 1 : 0) +
                                   " l14_ok=" + std::to_string(l14_ok ? 1 : 0) +
                                   " l14_early_ok=" + std::to_string(ig_l14_early_ok ? 1 : 0) +
                                   " worker_to=" + std::to_string(worker_timed_out ? 1 : 0) +
                                   " f_l1=" + std::to_string(f_l1) +
                                   " f_l14=" + std::to_string(f_l14) +
                                   (ig_l14_early_err.empty() ? "" : (" err=" + ig_l14_early_err)) + ")";
                    }
                    return false;
                }
                ig_scope_guard.finalized = true;
                ig_final_ok = true;
                return true;
            };

            uint8_t engram_bits = 0u;
            if (use_engram_ingraph) {
                // Idea #2: Unify Seg A + Seg B + Seg C into ONE single cached verify CUDA graph!
                // Device-side `rt_engram_wait_seq_kernel` acquires readiness directly from
                // double-buffered mapped 264B slots right before L1 and L14 dequant.
                ig_l14_early =
                    early_l14_active(M, /*split_graph=*/true) &&
                    h_l14_early_kv_ctrl_ != nullptr && d_l14_early_kv_ctrl_ != nullptr &&
                    h_l14_early_telem_ != nullptr && d_l14_early_telem_ != nullptr &&
                    static_cast<bool>(engram_.wait_ingraph_layer);
                ig_scope_guard.l14_early = ig_l14_early;
                const uint32_t slot_idx = ds41::engram_ingraph::slot_index_for_seq(ig_desc.seq);
                if (ig_l14_early) {
                    __atomic_store_n(
                        &h_l14_early_kv_ctrl_[slot_idx].state_seq,
                        ds41::engram_ingraph::pack_state(ig_desc.seq, ds41::engram_ingraph::SlotStatus::kPending),
                        __ATOMIC_RELEASE);
                    __atomic_store_n(&h_l14_early_telem_->fault, ds41::engram_ingraph::kFaultNone, __ATOMIC_RELEASE);
                }
                h_engram_ig_dispatch_->wait_seq[0]  = ig_desc.seq;
                h_engram_ig_dispatch_->wait_seq[1]  = ig_desc.seq;
                h_engram_ig_dispatch_->timeout_ns   = engram_ingraph_timeout_ns_;
                h_engram_ig_dispatch_->l14_early_kv = ig_l14_early ? 1u : 0u;
                h_engram_ig_dispatch_->M            = static_cast<uint32_t>(M);
                __atomic_thread_fence(__ATOMIC_RELEASE);

                ingraph_engram_desc_   = ig_desc;
                ingraph_engram_active_ = true;
                engram_bits = static_cast<uint8_t>(0x03u | 0x20u | (ig_l14_early ? 0x40u : 0u));
                prestaged_engram_mask_ = static_cast<uint8_t>(0x80u | engram_bits);

                stop_early_prefetch(); // draft -> verify seam: layer 0 starts now
                if (!exec_decode_segment(kDecodeGraphSegmentFull, engram_bits)) {
                    return false; // ig_scope_guard publishes kError sentinels and drains streams
                }
                if (ig_l14_early) {
                    // Kick main-stream pushbuffer immediately before waiting on CPU for L14.
                    (void)cudaStreamQuery(stream_);
                    // Main stream is now executing L0..L13 inside ONE single cached graph.
                    // Bounded wait for L14 raw rows on CPU, project + host-AG onto `d_engram_kv_l14_`
                    // on `s_early_`, and publish host release readiness (or explicit kError sentinel!).
                    const bool l14_raw_ok = engram_.wait_ingraph_layer(1, ig_desc.seq, engram_ingraph_timeout_ns_);
                    if (l14_raw_ok) {
                        ig_l14_early_ok = run_engram_l14_early_ingraph(
                            M, ig_desc.d_raw[1], ig_desc.seq, engram_ingraph_timeout_ns_, &ig_l14_early_err);
                    } else {
                        ig_l14_early_ok = false;
                        ig_l14_early_err = "L14 raw engram fetch failed/timed out before early hoist";
                    }
                    if (!ig_l14_early_ok) {
                        (void)ds41::engram_ingraph::cas_publish_state_host(
                            &h_l14_early_kv_ctrl_[slot_idx].state_seq,
                            ig_desc.seq,
                            ds41::engram_ingraph::SlotStatus::kError);
                        // P0.4: Do not silently skip host all-gather while peers enter it;
                        // poison cluster transport immediately and fail closed before touching host KV.
                        if (comm_.poison_transport) comm_.poison_transport();
                        if (err_out) {
                            *err_out = "Engram in-graph early L14 failed (seq=" +
                                       std::to_string(ig_desc.seq) +
                                       (ig_l14_early_err.empty() ? "" : (": " + ig_l14_early_err)) + ")";
                        }
                        return false;
                    }
                }
            } else if (use_engram_split) {
                prestaged_engram_mask_ = 0x80u;
                stop_early_prefetch(); // draft -> verify seam: layer 0 starts now
                if (!exec_decode_segment(kDecodeGraphSegmentA, /*cur_engram_bits=*/0u)) {
                    return false;
                }
                // Runs from the end of layer 0 until the layer 1 rows are here.
                if (!start_l1_gap_prefetch(err_out)) return false;

                // Fetch L1 Engram on CPU while GPU runs Segment A (`embed + L0`)!
                // Pass 6A P1-2: Only ABSENT leaves bit 0 clear; ERROR immediately aborts fail-closed!
                const EngramFetchStatus est1 =
                    engram_.fetch_rows(l1_lid, slot_ids, token_ids, positions, M, d_engram_rows_, stream_);
                if (!apply_engram_prestage_status(engram_bits, 0, est1)) {
                    (void)cudaStreamSynchronize(stream_);
                    if (err_out) {
                        *err_out = "Engram fetch failed during decode split-graph staging on layer " +
                                   std::to_string(l1_lid);
                    }
                    return false;
                }
                stop_early_prefetch();
                // The rows' H2D and dequantisation use one staging buffer for both layers, so the side
                // stream may only start layer 14's after layer 1's, queued on `stream_` just now.
                const bool l14_early = early_l14_active(M, use_engram_split);
                if (l14_early && (!check_cuda(cudaEventRecord(ev_early_fork_, stream_), "early L14 fork", err_out) ||
                                  !check_cuda(cudaStreamWaitEvent(s_early_, ev_early_fork_, 0), "early L14 wait", err_out))) {
                    return false;
                }
                prestaged_engram_mask_ = static_cast<uint8_t>(0x80u | engram_bits);
                if (!exec_decode_segment(kDecodeGraphSegmentB, engram_bits)) {
                    return false;
                }

                // Fetch L14 Engram on CPU while GPU runs Segment B (`L1..L13`, ~9.5 ms on GB10)!
                const EngramFetchStatus est14 =
                    engram_.fetch_rows(l14_lid, slot_ids, token_ids, positions, M, d_engram_rows_l14_,
                                       l14_early ? s_early_ : stream_);
                if (!apply_engram_prestage_status(engram_bits, 1, est14)) {
                    (void)cudaStreamSynchronize(stream_);
                    if (err_out) {
                        *err_out = "Engram fetch failed during decode split-graph staging on layer " +
                                   std::to_string(l14_lid);
                    }
                    return false;
                }
                if (l14_early && (engram_bits & 2u)) {
                    if (!run_engram_l14_early(M, err_out)) {
                        (void)cudaStreamSynchronize(stream_);
                        return false;
                    }
                    engram_bits |= 0x40u;
                }
                prestaged_engram_mask_ = static_cast<uint8_t>(0x80u | engram_bits);
                if (!exec_decode_segment(kDecodeGraphSegmentC, engram_bits)) {
                    return false;
                }
            } else {
                // Legacy 1-Segment Pre-Staged Decode CUDA Graph (`DS41_GRAPH_ENGRAM_SPLIT=0` or Engram absent/partial)
                if (engram_.fetch_rows) {
                    for (int li = 0; li < 2; ++li) {
                        const int lid = ds41::kEngramLayers[li];
                        if (lid >= cfg_.start_layer && lid < cfg_.end_layer &&
                            weights_->has_layer(lid) && weights_->layer(lid).engram.valid()) {
                            __nv_bfloat16* d_dst = (li == 0) ? d_engram_rows_ : d_engram_rows_l14_;
                            const EngramFetchStatus est =
                                engram_.fetch_rows(lid, slot_ids, token_ids, positions, M, d_dst, stream_);
                            if (!apply_engram_prestage_status(engram_bits, li, est)) {
                                if (err_out) {
                                    *err_out = "Engram fetch failed during decode prestaging on layer " +
                                               std::to_string(lid);
                                }
                                return false;
                            }
                        }
                    }
                }
                prestaged_engram_mask_ = static_cast<uint8_t>(0x80u | engram_bits);
                if (!exec_decode_segment(kDecodeGraphSegmentFull, engram_bits)) {
                    return false;
                }
            }

            dspark_last_batch_m_ = M;
            for (int m = 0; m < M; ++m) {
                sync_dspark_slot_state(slot_ids[m]);
                if (positions[m] + 1 > kv_pool_.slot_seq_len(slot_ids[m])) {
                    kv_pool_.set_slot_seq_len(slot_ids[m], positions[m] + 1);
                }
            }
            kv_pool_.disarm_completed_resume_redirects(); // DS41_PREFIX_RESUME (no-op unless armed)
            if (auto_seed_dspark_win && M <= std::min(dspark_max_tap_rows_, kSwaWindow)) {
                if (!seed_dspark_window_from_taps_dev(d_batch_taps_, slot_ids, positions, M, err_out)) {
                    return false;
                }
            }

            if (do_head && !skip_target_sample_eff) {
                // Pass 16J Target 2: ONE single pinned D2H of packed 16B DistributedArgmaxCandidate!
                // When use_graph_ring_argmax==true, 4-rank argmax reduction ALREADY ran inside Segment C
                // via Direct-MR GPU Ring -> ZERO host hypercube_allreduce_argmax round-trip!
                // Pass 27A: Piggyback 3 KiB MoE-TETRIS router top-6 D2H BEFORE the existing stream sync!
                const bool queue_c1 = pipe_cmd && pipe && sample_params && out && !auto_seed_dspark_win &&
                    (use_graph_ring_argmax || weights_->world_size() == 1) &&
                    (!comm_.check_fault || comm_.check_queued_fault) &&
                    cfg_.start_layer == 0 && cfg_.end_layer == kNumLayers &&
                    !want_keep_full_logits && M <= dspark_max_tap_rows_ &&
                    positions[0] <= cfg_.max_model_len - c1_pipe::kTile - c1_pipe::kMaxDraft &&
                    dspark_win_last_pos_[slot_ids[0]] == positions[0] - 1 &&
                    pipe->plan.build(pipe_cmd, slot_ids, token_ids, positions, M,
                        dspark_win_valid_count_[slot_ids[0]], sample_params[0]) &&
                    pipe->eligible_k == pipe->plan.draft_k;
                if (!queue_c1 && !check_cuda(cudaMemcpyAsync(h_lm_arg_out_, d_lm_arg_local_,
                        static_cast<size_t>(M) * sizeof(DistributedArgmaxCandidate),
                        cudaMemcpyDeviceToHost, stream_), "D2H lm_arg_out", err_out)) return false;
                const bool stage_seed = ds41::early_work::seed_on(
                    early_mask_, M, has_dspark() && env_dspark_win_kv() && cfg_.end_layer == kNumLayers,
                    auto_seed_dspark_win, queue_c1, dspark_max_tap_rows_);
                if (!sync_forward(true, "sync forward_tokens graph", true, queue_c1, stage_seed,
                                  use_engram_ingraph ? std::function<bool()>(finalize_ingraph_engram) : nullptr)) {
                    return false;
                }
                // Pass 6A P0-4: Mandatory host ring/comm fault check AFTER forward sync
                // (including CUDA Graph replay!) BEFORE issuing host argmax or accepting outputs!
                const auto& check = queue_c1 ? comm_.check_queued_fault : comm_.check_fault;
                if (check && !check()) {
                    if (err_out) *err_out = "TP4 comm/ring fault detected after forward_tokens graph sync";
                    return false;
                }
                if (!finalize_ingraph_engram()) {
                    return false;
                }
                if (tetris_step_tap_mask != 0u) {
                    tetris_last_m_ = M;
                    tetris_last_tap_mask_ = tetris_step_tap_mask;
                }

                if (queue_c1) {
                    if (pipe->current().fault) {
                        if (err_out) *err_out = "C1 missing KV carry or private fork page";
                        return false;
                    }
                    const auto& packet = pipe->current().packet;
                    // Reconcile from the reserved span so truncate_slot also
                    // releases unused continuation pages on a miss.
                    const auto& plan = pipe->plan;
                    if (plan.span > plan.primary) {
                        kv_pool_.set_slot_seq_len(plan.slot, plan.base + plan.span);
                        for (int src = 0; src < kNumKvSources; ++src)
                            kv_pool_.set_slot_comp_len(plan.slot, src, (plan.base + plan.span) / kKvCompressRatios[src]);
                    }
                    if (!kv_pool_.truncate_slot(pipe->plan.slot, packet.kv_len, stream_, true)) {
                        if (err_out) *err_out = "C1 host KV length reconciliation failed";
                        return false;
                    }
                    pipe->verified = pipe->awaiting_commit = true;
                    out->sampled.resize(M);
                    for (int i = 0; i < M; ++i) {
                        out->sampled[i].token_id = packet.winners[i];
                        out->sampled[i].best_score = packet.scores[i];
                    }
                    return true;
                }
                if (weights_->world_size() > 1 && !use_graph_ring_argmax) {
                    const uint32_t seq = comm_seq_++;
                    if (!comm_.allreduce_argmax) {
                        if (err_out) *err_out = "TP4 world_size > 1 requires comm_.allreduce_argmax (use make_roce_comm_hooks)";
                        return false;
                    }
                    if (!comm_.allreduce_argmax(h_lm_arg_out_, M, seq)) {
                        if (err_out) *err_out = "TP4 allreduce_argmax callback failed";
                        return false;
                    }
                }
                if (out) {
                    out->sampled.resize(static_cast<size_t>(M));
                    for (int i = 0; i < M; ++i) {
                        out->sampled[i].token_id   = h_lm_arg_out_[i].token_id;
                        out->sampled[i].best_score = h_lm_arg_out_[i].score;
                    }
                }
                return true;
            }
            if (!sync_forward(true, "sync forward_tokens graph")) {
                return false;
            }
            if (comm_.check_fault && !comm_.check_fault()) {
                if (err_out) *err_out = "TP4 comm/ring fault detected after forward_tokens graph no-head sync";
                return false;
            }
            if (!finalize_ingraph_engram()) {
                return false;
            }
            if (tetris_step_tap_mask != 0u) {
                tetris_last_m_ = M;
                tetris_last_tap_mask_ = tetris_step_tap_mask;
            }
            if (do_head && skip_target_sample_eff) {
                pb_cert_zhat_active_ = use_pb_cert_stage1_graph;
                pb_cert_zhat_M_ = use_pb_cert_stage1_graph ? M : 0;
                if (out) out->sampled.clear();
            }
            return true;
        }
    }

    // Pre-compute CED / SP / Ping-Pong decisions BEFORE embed so Pass 15M t=0 Grace-CPU
    // Engram L1/L14 prefetch starts immediately before L0 with exact Ping-Pong A/B rank layout!
    const bool ced_env_on = []() noexcept -> bool {
        const char* e = std::getenv("DS41_CED_PREFILL");
        if (!e || e[0] == '\0') return true;
        return std::atoi(e) != 0;
    }();
    const bool ced_exact_trim = []() noexcept -> bool {
        const char* e = std::getenv("DS41_CED_EXACT_TRIM");
        if (!e || e[0] == '\0') return true;
        return std::atoi(e) != 0;
    }();
    const bool ced_cyclic4_env = ds41::cyclic4_ced::env_ced_cyclic4_sp();
    const bool single_slot_contig = (M == 1) || contiguous_single_slot;
    const bool ced_active =
        ced_env_on &&
        (prompt_total_len > 0u) &&
        single_slot_contig &&
        (cfg_.start_layer <= 20) &&
        (cfg_.end_layer == kNumLayers) &&
        (!do_head || last_only_head) &&
        (positions[M - 1] < static_cast<int32_t>(prompt_total_len));
    // Pass 14D (live task-5588 fix): Under BINV=1, M=1..1024 shares one 0-ULP batch-invariant kernel regime
    // (fixed_splits=3 on global FlashAttention + ascending-K MMA). Only force prefill kernels when M > 1024
    // (under BINV=1) or M > 128 (under BINV=0), matching lctx_flash_binv's exact boundary!
    const int ced_prefill_floor = (env_batch_invariant_exact() > 0) ? 1024 : 128;
    const bool ced_force_prefill = ced_active && ced_exact_trim && (M > ced_prefill_floor);

    // Pass 6B/7A/14D: Sequence-Parallel Residual Prefill (DS41_SP_PREFILL=1 default for W=4, M >= DS41_SP_MIN_M [default 640]!)
    const bool sp_env_on = []() noexcept -> bool {
        const char* e = std::getenv("DS41_SP_PREFILL");
        if (!e || e[0] == '\0') return true;
        return std::atoi(e) != 0;
    }();
    // Pass 15Q: Under BINV=1, keep M=1..1024 on the unified 0-ULP non-SP regime so solo (M=60)
    // and concurrent batched prefill (M=420) never diverge across SP vs non-SP (8/8 determinism!),
    // with zero impact on M>=4K prefill throughput!
    const int sp_min_m = (env_batch_invariant_exact() > 0)
        ? std::max(1025, env_sp_min_m())
        : env_sp_min_m();
    const int sp_ced_cont_min_m = ced_cyclic4_env
        ? std::min(env_sp_min_m(), ds41::cyclic4_ced::env_ced_c4_cont_min_m())
        : env_sp_min_m();
    const int ced_c4_exit_layer = ced_cyclic4_env ? ds41::cyclic4_ced::env_ced_c4_exit_layer() : 36;
    auto sp_eligible = [&](int m_cur) noexcept -> bool {
        return sp_env_on &&
               comm_.sp_prefill_enabled &&
               (weights_->world_size() == 4) &&
               static_cast<bool>(comm_.reducescatter_f32_to_bf16) &&
               static_cast<bool>(comm_.allgather_bytes) &&
               (m_cur >= sp_min_m);
    };
    // Pass 16H: Once M_initial > 1024 has ALREADY entered SP/Cyclic-4, keep SP active down to
    // `env_sp_min_m()` (default 640 -> L32..L34 stay in Cyclic-4 SP!) without affecting M<=1024 BINV=1!
    auto sp_ced_continue_eligible = [&](int m_cur) noexcept -> bool {
        return sp_env_on &&
               comm_.sp_prefill_enabled &&
               (weights_->world_size() == 4) &&
               static_cast<bool>(comm_.reducescatter_f32_to_bf16) &&
               static_cast<bool>(comm_.allgather_bytes) &&
               (m_cur >= sp_ced_cont_min_m);
    };
    bool sp_active = sp_eligible(M);
    bool sp_cyclic4 = false;

    // Pass 15H/15J: Pre-select Dual-Microbatch A/B Prefill Ping-Pong BEFORE t=0 Engram prefetch
    ds41::pingpong::ModeSelectionResult pp_sel{};
    ds41::prefill_dual_mb::Plan pp_reuse{};
    ds41::prefill_p16l::W2DirectMrCdfp16Plan pp_cdf{};
    int pp_end_layer = cfg_.start_layer;
    bool pp_will_run = false;
    if (sp_active && single_slot_contig && (weights_->world_size() == 4) &&
        (comm_stream_ != nullptr) && env_sp_wo_a2a() &&
        static_cast<bool>(comm_.alltoall_bytes) &&
        static_cast<bool>(comm_.allgather_bytes) &&
        static_cast<bool>(comm_.reducescatter_f32_to_bf16)) {
        ds41::pingpong::PingPongConfig pp_cfg = ds41::pingpong::PingPongConfig::from_env();
        pp_cfg.total_tokens = M;
        pp_cfg.world_size = weights_->world_size();
        pp_cfg.sp_active = true;
        // Pass 16C / 44A: Cluster-wide min(MemAvailable, preallocated_pp_mb) agreement across all 4 ranks
        // so ranks NEVER diverge on Mode 4/2/1 vs SingleBatch selection and pre-allocated scratch isn't double-charged!
        uint64_t agreed_min_free_mib = 0ULL;
        int32_t  agreed_pp_scratch_mb = 0;
        cluster_min_free_and_pp_scratch(agreed_min_free_mib, agreed_pp_scratch_mb);
        pp_cfg.worst_rank_free_mib = agreed_min_free_mib;
        pp_cfg.hard_ram_floor_mib = min_free_ram_mib_;
        pp_cfg.preallocated_scratch_mb = agreed_pp_scratch_mb;
        if (const char* e_min = std::getenv("DS41_PREFILL_PINGPONG_MIN_M")) {
            if (e_min[0] != '\0') {
                const int v = std::max(64, std::atoi(e_min));
                pp_cfg.min_pingpong_tokens = v;
                pp_cfg.auto_min_pingpong_tokens = v;
            }
        } else if (pp_cfg.requested_mode == ds41::pingpong::PingPongMode::kAuto) {
            pp_cfg.min_pingpong_tokens = ds41::pingpong::kMinPingPongChunkTokens;
            pp_cfg.auto_min_pingpong_tokens = ds41::pingpong::kAutoPingPongMinTokens;
        }
        pp_sel = ds41::pingpong::select_pingpong_mode(pp_cfg);
        pp_end_layer = ced_active
            ? std::min(cfg_.end_layer, 20)
            : std::min(cfg_.end_layer, (dspark_num_taps_ > 0 && dspark_tap_layers_[0] > cfg_.start_layer)
                                           ? dspark_tap_layers_[0]
                                           : cfg_.end_layer);
        bool pp_layers_ok = !vis_chunk_active_ && M >= pingpong_min_rows() &&
                            (pp_sel.selected_mode != ds41::pingpong::PingPongMode::kSingleBatch) &&
                            pp_sel.split.valid && (pp_end_layer > cfg_.start_layer);
        for (int L = cfg_.start_layer; pp_layers_ok && L < pp_end_layer; ++L) {
            if (!weights_->has_layer(L)) { pp_layers_ok = false; break; }
            const LayerWeights& lw = weights_->layer(L);
            if (lw.wo_b.cols != 8192 || lw.experts.inter_per_rank != 576 ||
                lw.hc_attn_fn.dtype != ds41::pack::DTYPE_F32 ||
                lw.hc_ffn_fn.dtype != ds41::pack::DTYPE_F32 ||
                lw.attn_norm.dtype != ds41::pack::DTYPE_BF16 ||
                lw.ffn_norm.dtype != ds41::pack::DTYPE_BF16 ||
                (!mhc_onthefly_fp32_ && (d_hc_attn_hilo_[L] == nullptr || d_hc_ffn_hilo_[L] == nullptr))) {
                pp_layers_ok = false;
            }
        }
        if (pp_layers_ok) {
            const bool local_alloc_ok = ensure_pingpong_scratch(
                std::max(pp_sel.split.a_tokens, pp_sel.split.b_tokens), err_out, agreed_min_free_mib);
            // Decide once, before background Engram starts using the host links.
            // Unified and split can have the same number of signals but DIFFERENT
            // quarter sizes. Agree on the geometry as well as scratch availability.
            const int ma = pp_sel.split.a_tokens, mb = pp_sel.split.b_tokens;
            const bool dual = ds41::prefill_dual_mb::enabled();
            const bool unified = ds41::prefill_p16b::env_h16_unified_w2();
            // Reuse the two-credit plan and its cluster agreement. Without
            // ahead reservations the ordinary split producer stays eligible.
            const bool joint_resw2 = resw2_ready_ && !dual && !unified && !comm_.w2_direct_mr_cdfp16_enabled &&
                prefill_moe_tma::env_moe_tma_w2_mode() <= 0 &&
                prefill_p42a::eligible(resw2_ready_, static_cast<int>(pp_sel.selected_mode),
                    env_batch_invariant_exact(), M, kHiddenSize, 576,
                    reinterpret_cast<uintptr_t>(d_moe_act_fp8_), reinterpret_cast<uintptr_t>(d_moe_act_sc_));
            const bool native = ds41::prefill_dual_mb::p24a_enabled() || joint_resw2;
            if ((native || dual || unified) &&
                pp_sel.selected_mode == ds41::pingpong::PingPongMode::kHybrid16kW1W3 &&
                ma >= 128 && mb >= 128 && d_expert_mid_ && d_moe_out_band_ && d_shared_out_ &&
                env_prefill_opt_enabled() && env_prefill_w2_p13e() && !env_prefill_w2_l2pin() &&
                ds41::prefill_p16b::env_w2_direct_mr_tx() && comm_.allgather_host_small &&
                comm_.w2_direct_mr_enabled && comm_.w2_direct_mr_ring_ds &&
                comm_.w2_direct_mr_reserve_tx && comm_.w2_direct_mr_signal_tx &&
                comm_.w2_direct_mr_wait_reduce) {
                const int pref = ds41::prefill_p16b::resolve_h16_preferred_bands(
                    ds41::prefill_p16b::env_h16_w2_bands(),
                    ds41::prefill_p16b::env_w2_direct_mr_bands(), !dual && !native);
                if (native) {
                    if (comm_.w2_direct_mr_reserve_tx_ahead && (joint_resw2 || ds41::prefill_p24a::env_w2_p24a_enabled()) &&
                        d_moe_ticket_ && d_moe_work_ctr_) {
                        pp_reuse = ds41::prefill_dual_mb::plan_p24a(ma, mb, comm_.w2_direct_mr_max_q_bytes, pref);
                    }
                } else {
                    pp_reuse = ds41::prefill_dual_mb::plan(ma, mb, comm_.w2_direct_mr_max_q_bytes, dual, pref);
                }
            }
            // Explicit dual-MB overrides retain precedence. Never suppress
            // FP32 Direct-MR on a short chunk, even in a forced PP mode.
            if (ds41::p35a::cdfp16_eligible(pp_sel.selected_mode, M) &&
                !pp_reuse.valid && ma >= 128 && mb >= 128 && d_expert_mid_ && d_moe_out_band_ && d_shared_out_ &&
                env_prefill_opt_enabled() && env_prefill_w2_p13e() && !env_prefill_w2_l2pin() &&
                ds41::prefill_p16b::env_w2_direct_mr_tx() && comm_.allgather_host_small &&
                comm_.w2_direct_mr_enabled && comm_.w2_direct_mr_cdfp16_enabled &&
                comm_.w2_direct_mr_ring_ds && comm_.w2_direct_mr_cdfp16_reserve_tx &&
                comm_.w2_direct_mr_cdfp16_signal_tx && comm_.w2_direct_mr_cdfp16_wait_process) {
                pp_cdf = ds41::prefill_p16l::plan_w2_direct_mr_cdfp16(
                    M, kHiddenSize, comm_.w2_direct_mr_max_q_bytes, comm_.w2_direct_mr_cdfp16_cap_q_elems,
                    ma, mb, ds41::prefill_p16b::env_w2_direct_mr_bands());
            }
            const uint64_t wire = pp_cdf.valid ? ds41::p35a::cdfp16_agreement(pp_cdf) : pp_reuse.agreement(ma, mb);
            if (cluster_all_ranks_ok(local_alloc_ok, wire)) {
                pp_will_run = true;
            }
        }
    }
    last_prefill_diag_.reset();
    if (!pp_will_run) {
        last_prefill_diag_.pp_mode  = 0;
        last_prefill_diag_.ma       = M;
        last_prefill_diag_.mb       = 0;
        last_prefill_diag_.pad_rows = ((M + 3) / 4) * 4 - M;
    }

    // Pass 22A: Perform one-time lazy CQSP-64 encoder weight gather BEFORE arming background
    // async prefill Engram RoCE (since lazy gather calls `cluster_min_host_mem_available_mib()`
    // on `peer_links_`). Once complete, `peer_links_::qp` is 100% idle across L0..L19!
    if (sp_active && enc_cqsp64_needs_lazy_gather_ && cfg_.start_layer < kNumEncoderLayers && env_enc_cqsp64()) {
        (void)ensure_enc_cqsp64_sharded_gathered(err_out);
    }
    if (sp_active && dec_cqsp64_needs_lazy_gather_ && cfg_.end_layer > kNumEncoderLayers &&
        ds41::prefill_cqsp64::env_dec_cqsp64_enabled()) {
        (void)ensure_dec_cqsp64_sharded_gathered(err_out);
    }
    c4_local_topk_ptr_          = nullptr;
    c4_local_topk_n_ptr_        = nullptr;
    c4_local_topk_l0_           = 0;
    c4_local_topk_m_sp_         = 0;
    c4_local_topk_src_layer_    = -1;
    c4_local_cand_blk_ptr_      = nullptr;
    c4_local_cand_cnt_ptr_      = nullptr;
    c4_local_cand_l0_           = 0;
    c4_local_cand_m_sp_         = 0;
    c4_local_cand_valid_        = false;
    c4_phys_l0_                 = 0;
    c4_phys_m_sp_               = 0;
    c4_phys_src_layer_          = -1;
    c4_dec_cqsp64_local_idx_mask_ = 0u;
    c4_dec_cqsp64_local_cand_ok_  = false;

    // Pass 15M (#5C) + Pass 22A: Launch async Grace-CPU Engram L1 & L14 prefetch at t=0
    // (before embed/L0) and arm two-phase async background prefill sparse-A2A RoCE so BOTH L1 & L14
    // NVMe + RoCE hide behind L0 and L1..L13 with zero `peer_links_` collision!
    struct EngramPrefetchGuard {
        const EngramRuntimeProvider* prov = nullptr;
        bool active = false;
        ~EngramPrefetchGuard() noexcept {
            if (active && prov && prov->finish_prefetch) {
                prov->finish_prefetch();
            }
        }
    };
    EngramPrefetchGuard engram_pf_guard{&engram_, false};
    if (engram_.start_prefetch && token_ids != nullptr && cfg_.start_layer <= ds41::kEngramLayers[1]) {
        const int pp_ma = pp_will_run ? pp_sel.split.a_tokens : 0;
        engram_pf_guard.active = engram_.start_prefetch(slot_ids, token_ids, positions, M, pp_will_run, pp_ma);
        if (engram_.arm_async_prefill_roce) {
            const bool l1_needed =
                (cfg_.start_layer <= ds41::kEngramLayers[0]) &&
                (cfg_.end_layer > ds41::kEngramLayers[0]) &&
                weights_->has_layer(ds41::kEngramLayers[0]) &&
                weights_->layer(ds41::kEngramLayers[0]).engram.valid();
            const bool l14_needed =
                (cfg_.start_layer <= ds41::kEngramLayers[1]) &&
                (cfg_.end_layer > ds41::kEngramLayers[1]) &&
                weights_->has_layer(ds41::kEngramLayers[1]) &&
                weights_->layer(ds41::kEngramLayers[1]).engram.valid();
            const bool allow_bg_roce =
                sp_active && !enc_cqsp64_needs_lazy_gather_ && (l1_needed || l14_needed);
            engram_.arm_async_prefill_roce(allow_bg_roce, l1_needed, l14_needed);
        }
    }

    // 2. Initialize 4-stream mHC state & pre_mix (eager / prefill path)
    if (d_init_streams4 != nullptr) {
        if (!check_cuda(cudaMemcpyAsync(d_h4_a_, d_init_streams4,
                                        static_cast<size_t>(M) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16),
                                        cudaMemcpyDeviceToDevice, stream_), "D2D init_streams4", err_out)) {
            return false;
        }
        if (d_init_pre_mix != nullptr) {
            if (!check_cuda(cudaMemcpyAsync(d_pre_mix_a_, d_init_pre_mix,
                                            static_cast<size_t>(M) * kHcMult * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream_), "D2D init_pre_mix", err_out)) {
                return false;
            }
        } else {
            std::vector<float> init_pm(static_cast<size_t>(M) * kHcMult, 0.0f);
            for (int m = 0; m < M; ++m) init_pm[static_cast<size_t>(m) * kHcMult] = 1.0f;
            if (!check_cuda(cudaMemcpyAsync(d_pre_mix_a_, init_pm.data(),
                                            init_pm.size() * sizeof(float),
                                            cudaMemcpyHostToDevice, stream_), "H2D default pre_mix", err_out)) {
                return false;
            }
        }
    } else if (cfg_.run_embed) {
        const auto& ew = weights_->embed_weight();
        if (!ew.valid()) {
            if (err_out) *err_out = "embed.weight not bound";
            return false;
        }
        rt_embed_mhc_init_kernel<<<dim3((kHiddenSize + 255) / 256, M), 256, 0, stream_>>>(
            d_token_ids_, ew.data, ew.dtype, d_h4_a_, d_pre_mix_a_, M, kHiddenSize, ew.rows,
            d_comp_topk_n_, d_cand_count_);
        if (vis_chunk_active_) {
            const int K_vis = static_cast<int>(vis_plan.chunk_rows.size());
            if (vis_buf_cap_ < M) {
                if (d_vis_chunk_rows_) { cudaFree(d_vis_chunk_rows_); d_vis_chunk_rows_ = nullptr; }
                if (d_vis_embed_idx_)  { cudaFree(d_vis_embed_idx_);  d_vis_embed_idx_  = nullptr; }
                if (d_vis_row_mask_)   { cudaFree(d_vis_row_mask_);   d_vis_row_mask_   = nullptr; }
                vis_buf_cap_ = 0;
                const int new_cap = std::max(M, 256);
                if (!check_cuda(cudaMalloc(&d_vis_chunk_rows_, static_cast<size_t>(new_cap) * sizeof(uint32_t)), "malloc d_vis_chunk_rows", err_out) ||
                    !check_cuda(cudaMalloc(&d_vis_embed_idx_,  static_cast<size_t>(new_cap) * sizeof(uint32_t)), "malloc d_vis_embed_idx",  err_out) ||
                    !check_cuda(cudaMalloc(&d_vis_row_mask_,   static_cast<size_t>(new_cap) * sizeof(uint8_t)),  "malloc d_vis_row_mask",   err_out)) {
                    return false;
                }
                vis_buf_cap_ = new_cap;
            }
            if ((K_vis > 0 &&
                 (!check_cuda(cudaMemcpyAsync(d_vis_chunk_rows_, vis_plan.chunk_rows.data(),
                                              static_cast<size_t>(K_vis) * sizeof(uint32_t),
                                              cudaMemcpyHostToDevice, stream_), "H2D vis_chunk_rows", err_out) ||
                  !check_cuda(cudaMemcpyAsync(d_vis_embed_idx_, vis_plan.embed_indices.data(),
                                              static_cast<size_t>(K_vis) * sizeof(uint32_t),
                                              cudaMemcpyHostToDevice, stream_), "H2D vis_embed_idx", err_out))) ||
                !check_cuda(cudaMemcpyAsync(d_vis_row_mask_, vis_plan.row_image_mask.data(),
                                            static_cast<size_t>(M) * sizeof(uint8_t),
                                            cudaMemcpyHostToDevice, stream_), "H2D vis_row_mask", err_out)) {
                return false;
            }
            if (K_vis > 0) {
                rt_vision_inject_mhc_kernel<<<dim3((kHiddenSize + 255) / 256, K_vis), 256, 0, stream_>>>(
                    static_cast<const __nv_bfloat16*>(active_vis.d_embeds_bf16),
                    d_vis_chunk_rows_, d_vis_embed_idx_, d_h4_a_, K_vis, kHiddenSize);
            }
        }
    }

    if (d_init_streams4 || !cfg_.run_embed) {
        (void)cudaMemsetAsync(d_comp_topk_n_, 0, static_cast<size_t>(M) * sizeof(int32_t), stream_);
        (void)cudaMemsetAsync(d_cand_count_, 0, static_cast<size_t>(M) * sizeof(int32_t), stream_);
    }

    if (op_prof_) {
        const auto h_meta_t1 = std::chrono::steady_clock::now();
        op_prof_->host_meta_ms += std::chrono::duration<double, std::milli>(h_meta_t1 - h_meta_t0).count();
        op_prof_->calls_profiled += 1;
    }

    // 3. Execute all configured transformer layers (default L = 0..39)
    //    Capture exact 4-stream mHC mean taps RIGHT BEFORE DSpark target tap layers ({37, 38, 39})!
    //    Exact 0-ULP CED Prefill Trapezoid (DS41_CED_PREFILL=1 default, DS41_CED_CYCLIC4_SP=1 default):
    //      - L0..L19 run on ALL M rows.
    //      - L20 writes compressed KV + index K for ALL M rows FIRST, then enters Cyclic-4 SP
    //        (owner(m) = m & 3, local slot = m >> 2) for 0-byte per-layer 127-row lightcone trim!
    //      - If M_active == 0 after L20 KV/index write (or any boundary), STOP IMMEDIATELY!

    auto compute_ced_off = [&](int layer_id, int cur_off_in) -> int {
        if (!ced_active) return cur_off_in;
        const int R = ced_keep_tail_for_layer(layer_id);
        if (R <= 0) return cur_off_in;
        const int P = static_cast<int>(prompt_total_len);
        const int min_pos = std::max(0, P - R);
        const int raw_off = min_pos - positions[0];
        if (raw_off <= cur_off_in) return cur_off_in;
        if (raw_off >= M) return M; // M_active == 0 -> immediate stop!
        // Keep exact 0-ULP kernel-dispatch parity with uncropped M:
        // never partially crop a <=128 chunk across small-M dispatch boundaries, and never
        // shrink a >ced_prefill_floor prefill chunk below ced_prefill_floor+1 rows!
        if (M <= 128) return cur_off_in;
        if (M > ced_prefill_floor && M - raw_off <= ced_prefill_floor) {
            return std::max(cur_off_in, M - (ced_prefill_floor + 1));
        }
        return raw_off;
    };

    auto compute_ced_exact_off = [&](int R, int cur_off_in) -> int {
        if (!ced_active || R <= 0) return cur_off_in;
        const int P = static_cast<int>(prompt_total_len);
        const int min_pos = std::max(0, P - R);
        const int raw_off = min_pos - positions[0];
        if (raw_off <= cur_off_in) return cur_off_in;
        if (raw_off >= M) return M; // 0 surviving rows -> immediate stop!
        // Never partially crop a <=128 chunk across small-M decode dispatch boundaries!
        if (M <= 128) return cur_off_in;
        return raw_off;
    };

    auto compute_ced_win_off = [&](int layer_id, int cur_off_in) -> int {
        if (!ced_exact_trim) return compute_ced_off(layer_id, cur_off_in);
        return compute_ced_exact_off(ced_exact_win_tail_for_layer(layer_id), cur_off_in);
    };

    auto compute_ced_compute_off = [&](int layer_id, int cur_off_in) -> int {
        if (!ced_exact_trim) return compute_ced_off(layer_id, cur_off_in);
        return compute_ced_exact_off(ced_exact_compute_tail_for_layer(layer_id), cur_off_in);
    };

    struct CedRowView {
        Ds41Tp4Runtime* rt = nullptr;
        int32_t*       base_slot_ids       = nullptr;
        int32_t*       base_token_ids      = nullptr;
        int32_t*       base_positions      = nullptr;
        int32_t*       base_batch_win_prev = nullptr;
        __nv_bfloat16* base_h4_a           = nullptr;
        float*         base_pre_mix_a      = nullptr;
        float*         base_hc_mixes       = nullptr;
        __nv_bfloat16* base_x_norm         = nullptr;
        uint8_t*       base_act_fp8        = nullptr;
        uint8_t*       base_act_scale      = nullptr;
        int32_t*       base_cand_blocks    = nullptr;
        int32_t*       base_cand_count     = nullptr;
        int32_t*       base_comp_topk      = nullptr;
        int32_t*       base_comp_topk_n    = nullptr;
        int32_t*       base_tap_slot_dst   = nullptr;
        int            cur_off             = 0;
        bool           restored            = false;

        explicit CedRowView(Ds41Tp4Runtime* r) noexcept
            : rt(r),
              base_slot_ids(r->d_slot_ids_),
              base_token_ids(r->d_token_ids_),
              base_positions(r->d_positions_),
              base_batch_win_prev(r->d_batch_win_prev_),
              base_h4_a(r->d_h4_a_),
              base_pre_mix_a(r->d_pre_mix_a_),
              base_hc_mixes(r->d_hc_mixes_),
              base_x_norm(r->d_x_norm_),
              base_act_fp8(r->d_act_fp8_),
              base_act_scale(r->d_act_scale_),
              base_cand_blocks(r->d_cand_blocks_),
              base_cand_count(r->d_cand_count_),
              base_comp_topk(r->d_comp_topk_),
              base_comp_topk_n(r->d_comp_topk_n_),
              base_tap_slot_dst(r->d_tap_slot_dst_) {}

        void advance_meta_and_win(int new_off, int M_total, cudaStream_t s) noexcept {
            const int delta = new_off - cur_off;
            if (delta <= 0) return;
            rt->topk_phys_resolved_src_ = -1; // Pass 14D: invalidate pre-resolved phys rows when CED shifts row origin!
            rt->cqsp64_phys_resolved_src_ = -1;
            const int new_M = M_total - new_off;
            const size_t off_sz = static_cast<size_t>(new_off);
            rt->d_slot_ids_       = base_slot_ids + off_sz;
            rt->d_token_ids_      = base_token_ids + off_sz;
            rt->d_positions_      = base_positions + off_sz;
            rt->d_batch_win_prev_ = base_batch_win_prev + off_sz * kSwaWindow;
            rt->d_cand_blocks_    = base_cand_blocks + off_sz * kCandidateTopKBlocks;
            rt->d_cand_count_     = base_cand_count + off_sz;
            rt->d_comp_topk_      = base_comp_topk + off_sz * kIndexTopK;
            rt->d_comp_topk_n_    = base_comp_topk_n + off_sz;
            rt->d_tap_slot_dst_   = base_tap_slot_dst + off_sz;
            if (rt->inline_win_p0_ >= 0) {
                rt->inline_win_p0_ += delta;
            } else if (new_M > 0) {
                const size_t win_cnt = static_cast<size_t>(new_M) * kSwaWindow;
                rt_rebase_batch_win_prev_kernel<<<static_cast<unsigned int>((win_cnt + 255u) / 256u), 256, 0, s>>>(
                    rt->d_batch_win_prev_, win_cnt, delta);
            }
            cur_off = new_off;
        }

        void advance_common(int new_off, int M_total, cudaStream_t s) noexcept {
            const int delta = new_off - cur_off;
            if (delta <= 0) return;
            const size_t off_sz = static_cast<size_t>(new_off);
            advance_meta_and_win(new_off, M_total, s);
            rt->d_h4_a_      = base_h4_a + off_sz * kHcMult * kHiddenSize;
            rt->d_pre_mix_a_ = base_pre_mix_a + off_sz * kHcMult;
        }

        void advance_to(int new_off, int M_total, bool keep_precomputed_act, cudaStream_t s) noexcept {
            const int delta = new_off - cur_off;
            if (delta <= 0) return;
            const size_t off_sz = static_cast<size_t>(new_off);
            advance_common(new_off, M_total, s);
            if (keep_precomputed_act) {
                rt->d_hc_mixes_  = base_hc_mixes + off_sz * 24;
                rt->d_x_norm_    = base_x_norm + off_sz * kHiddenSize;
                rt->d_act_fp8_   = base_act_fp8 + off_sz * kHiddenSize;
                rt->d_act_scale_ = base_act_scale + off_sz * (kHiddenSize / 32);
            } else {
                rt->d_hc_mixes_  = base_hc_mixes;
                rt->d_x_norm_    = base_x_norm;
                rt->d_act_fp8_   = base_act_fp8;
                rt->d_act_scale_ = base_act_scale;
            }
        }

        // After a split window-KV/compute layer L, L's FFN post-update already wrote L+1's
        // precomputed (hc_mixes, x_norm, act_fp8, act_scale) starting at the CURRENT pointers,
        // so advance row-indexed buffers to off_q while leaving those scratch pointers untouched!
        void advance_after_split_layer(int off_q, int M_total, cudaStream_t s) noexcept {
            advance_common(off_q, M_total, s);
        }

        // Pass 15M: Cyclic-4 SP pointer views (`owner(m) = m & 3`, local slot `l = m >> 2`).
        // Global metadata arrays advance by `new_off`; local `(h4_a, pre_mix_a)` advance by `l_start(new_off, rank)`.
        void enter_cyclic4_at(int new_off, int M_total, int rank, cudaStream_t s) noexcept {
            if (new_off > cur_off) {
                advance_meta_and_win(new_off, M_total, s);
            }
            const size_t l0 = static_cast<size_t>(ds41::cyclic4_ced::c4_l_start(cur_off, rank));
            rt->d_h4_a_      = base_h4_a + l0 * kHcMult * kHiddenSize;
            rt->d_pre_mix_a_ = base_pre_mix_a + l0 * kHcMult;
            rt->d_hc_mixes_  = base_hc_mixes;
            rt->d_x_norm_    = base_x_norm;
            rt->d_act_fp8_   = base_act_fp8;
            rt->d_act_scale_ = base_act_scale;
        }

        void advance_after_split_layer_cyclic4(int off_q, int M_total, int rank, cudaStream_t s) noexcept {
            if (off_q <= cur_off) return;
            advance_meta_and_win(off_q, M_total, s);
            const size_t l0 = static_cast<size_t>(ds41::cyclic4_ced::c4_l_start(cur_off, rank));
            rt->d_h4_a_      = base_h4_a + l0 * kHcMult * kHiddenSize;
            rt->d_pre_mix_a_ = base_pre_mix_a + l0 * kHcMult;
            // Scratch pointers stay at base (offset 0) where Step 3 FFN->Next mHC wrote L+1's precomputed rows!
        }

        void advance_cyclic4_to(int new_off, int M_total, int rank, cudaStream_t s) noexcept {
            if (new_off <= cur_off) return;
            advance_meta_and_win(new_off, M_total, s);
            const size_t l0 = static_cast<size_t>(ds41::cyclic4_ced::c4_l_start(cur_off, rank));
            rt->d_h4_a_      = base_h4_a + l0 * kHcMult * kHiddenSize;
            rt->d_pre_mix_a_ = base_pre_mix_a + l0 * kHcMult;
            rt->d_hc_mixes_  = base_hc_mixes;
            rt->d_x_norm_    = base_x_norm;
            rt->d_act_fp8_   = base_act_fp8;
            rt->d_act_scale_ = base_act_scale;
        }

        void exit_cyclic4_at(int trim_off) noexcept {
            const size_t off_sz = static_cast<size_t>(trim_off);
            rt->d_h4_a_      = base_h4_a + off_sz * kHcMult * kHiddenSize;
            rt->d_pre_mix_a_ = base_pre_mix_a + off_sz * kHcMult;
            rt->d_hc_mixes_  = base_hc_mixes;
            rt->d_x_norm_    = base_x_norm;
            rt->d_act_fp8_   = base_act_fp8;
            rt->d_act_scale_ = base_act_scale;
        }

        void restore() noexcept {
            if (restored) return;
            rt->d_slot_ids_       = base_slot_ids;
            rt->d_token_ids_      = base_token_ids;
            rt->d_positions_      = base_positions;
            rt->d_batch_win_prev_ = base_batch_win_prev;
            rt->d_h4_a_           = base_h4_a;
            rt->d_pre_mix_a_      = base_pre_mix_a;
            rt->d_hc_mixes_       = base_hc_mixes;
            rt->d_x_norm_         = base_x_norm;
            rt->d_act_fp8_        = base_act_fp8;
            rt->d_act_scale_      = base_act_scale;
            rt->d_cand_blocks_    = base_cand_blocks;
            rt->d_cand_count_     = base_cand_count;
            rt->d_comp_topk_      = base_comp_topk;
            rt->d_comp_topk_n_    = base_comp_topk_n;
            rt->d_tap_slot_dst_   = base_tap_slot_dst;
            restored = true;
        }

        ~CedRowView() noexcept { restore(); }
    };

    CedRowView ced_view(this);
    auto exit_sp_gather_h4 = [&](int m_cur, int drop_rows = 0) -> bool {
        if (!sp_active) return true;
        const int R = weights_->rank();
        const int m_sp_stride = (m_cur + 3) / 4;
        if (drop_rows > 0 && drop_rows < m_cur) {
            // Pass 14D: Surviving-row CED AllGather — skip gathering dead rows `< drop_rows`!
            SpCedRange4 surv{};
            int max_surv = 0;
            for (int r = 0; r < 4; ++r) {
                const int lo = std::min(m_cur, std::max(drop_rows, r * m_sp_stride));
                const int hi = std::min(m_cur, (r + 1) * m_sp_stride);
                surv.lo[r]  = lo;
                surv.cnt[r] = std::max(0, hi - lo);
                if (surv.cnt[r] > max_surv) max_surv = surv.cnt[r];
            }
            if (max_surv == 0) {
                sp_active = false;
                return true;
            }
            const size_t h4_b_cap =
                static_cast<size_t>(cfg_.max_batch_tokens) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16);
            const size_t q_bytes = static_cast<size_t>(max_surv) * kSpH4PackRowBytes;
            if (max_surv < m_sp_stride && (4u * q_bytes <= h4_b_cap)) {
                uint8_t* packed_all = reinterpret_cast<uint8_t*>(d_h4_b_);
                uint8_t* packed_q   = packed_all + static_cast<size_t>(R) * q_bytes;
                SpCedRange4 self_only{};
                self_only.lo[R]  = surv.lo[R];
                self_only.cnt[R] = surv.cnt[R];
                if (surv.cnt[R] > 0) {
                    const unsigned int pb = static_cast<unsigned int>(
                        std::min<size_t>(96u, (static_cast<size_t>(surv.cnt[R]) * kSpH4PackRowU4 + 255u) / 256u));
                    rt_sp_ced_pack_h4_ranges_kernel<<<dim3(pb, 4), 256, 0, stream_>>>(
                        d_h4_a_, d_pre_mix_a_, packed_all, self_only, max_surv);
                }
                if (!run_sp_allgather_bytes(packed_q, packed_all, q_bytes, stream_, err_out)) {
                    return false;
                }
                const unsigned int ub = static_cast<unsigned int>(
                    std::min<size_t>(96u, (static_cast<size_t>(max_surv) * kSpH4PackRowU4 + 255u) / 256u));
                rt_sp_ced_unpack_h4_ranges_kernel<<<dim3(ub, 4), 256, 0, stream_>>>(
                    packed_all, d_h4_a_, d_pre_mix_a_, surv, max_surv, /*dst_row_base=*/0, /*skip_src=*/R);
                sp_active = false;
                return true;
            }
        }
        const size_t ro = static_cast<size_t>(R) * static_cast<size_t>(m_sp_stride);
        if (!run_sp_allgather_bytes(
                d_h4_a_ + ro * kHcMult * kHiddenSize,
                d_h4_a_,
                static_cast<size_t>(m_sp_stride) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16),
                stream_, err_out) ||
            !run_sp_allgather_bytes(
                d_pre_mix_a_ + ro * kHcMult,
                d_pre_mix_a_,
                static_cast<size_t>(m_sp_stride) * kHcMult * sizeof(float),
                stream_, err_out)) {
            return false;
        }
        sp_active = false;
        return true;
    };

    // Pass 15M (#4A): Exit Cyclic-4 SP via 1-shot fused packed AllGather -> replicated [trim_off..M).
    auto exit_cyclic4_sp_gather_h4 = [&](int trim_off) -> bool {
        if (!sp_active || !sp_cyclic4) return true;
        const int R = weights_->rank();
        const int cur_M = M - trim_off;
        if (cur_M <= 0) {
            sp_active = false;
            sp_cyclic4 = false;
            return true;
        }
        const int m_sp_stride = ds41::cyclic4_ced::c4_stride(cur_M);
        const int m_sp_valid  = ds41::cyclic4_ced::c4_count(trim_off, M, R);
        const size_t q_bytes  = static_cast<size_t>(m_sp_stride) * ds41::cyclic4_ced::kC4H4PackRowBytes;
        const int max_m_alloc = ((cfg_.max_batch_tokens + 3) & ~3) + 4;
        const int max_m_pad4  = ((max_m_alloc + 3) / 4) * 4;
        const size_t h4_b_cap = static_cast<size_t>(max_m_pad4 + 8) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16);
        __nv_bfloat16* dst_h4 = ced_view.base_h4_a + static_cast<size_t>(trim_off) * kHcMult * kHiddenSize;
        float*         dst_pm = ced_view.base_pre_mix_a + static_cast<size_t>(trim_off) * kHcMult;
        if (4u * q_bytes <= h4_b_cap) {
            uint8_t* packed_all = reinterpret_cast<uint8_t*>(d_h4_b_);
            uint8_t* packed_q   = packed_all + static_cast<size_t>(R) * q_bytes;
            if (m_sp_valid > 0) {
                const unsigned int pb = static_cast<unsigned int>(
                    std::min<size_t>(96u, (static_cast<size_t>(m_sp_valid) * ds41::cyclic4_ced::kC4H4PackRowU4 + 255u) / 256u));
                ds41::cyclic4_ced::rt_cyclic4_pack_h4_pm_kernel<<<pb, 256, 0, stream_>>>(
                    d_h4_a_, d_pre_mix_a_, packed_q, m_sp_valid);
            }
            if (!run_sp_allgather_bytes(packed_q, packed_all, q_bytes, stream_, err_out)) {
                return false;
            }
            const unsigned int ub = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(cur_M) * ds41::cyclic4_ced::kC4H4PackRowU4 + 255u) / 256u));
            ds41::cyclic4_ced::rt_cyclic4_unpack_h4_pm_kernel<<<ub, 256, 0, stream_>>>(
                packed_all, dst_h4, dst_pm, trim_off, cur_M, m_sp_stride);
        } else {
            // Large-M fallback: separate H4 + pre_mix AllGathers
            const size_t h4_q_bytes = static_cast<size_t>(m_sp_stride) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16);
            const size_t pm_q_bytes = static_cast<size_t>(m_sp_stride) * kHcMult * sizeof(float);
            if (m_sp_valid > 0) {
                if (!check_cuda(cudaMemcpyAsync(
                        d_h4_b_ + static_cast<size_t>(R) * static_cast<size_t>(m_sp_stride) * kHcMult * kHiddenSize,
                        d_h4_a_, static_cast<size_t>(m_sp_valid) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream_), "c4 exit h4 d2d", err_out) ||
                    !check_cuda(cudaMemcpyAsync(
                        d_pre_mix_b_ + static_cast<size_t>(R) * static_cast<size_t>(m_sp_stride) * kHcMult,
                        d_pre_mix_a_, static_cast<size_t>(m_sp_valid) * kHcMult * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_), "c4 exit pm d2d", err_out)) {
                    return false;
                }
            }
            if (!run_sp_allgather_bytes(
                    d_h4_b_ + static_cast<size_t>(R) * static_cast<size_t>(m_sp_stride) * kHcMult * kHiddenSize,
                    d_h4_b_, h4_q_bytes, stream_, err_out) ||
                !run_sp_allgather_bytes(
                    d_pre_mix_b_ + static_cast<size_t>(R) * static_cast<size_t>(m_sp_stride) * kHcMult,
                    d_pre_mix_b_, pm_q_bytes, stream_, err_out)) {
                return false;
            }
            const unsigned int ub_h4 = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(cur_M) * (kHcMult * kHiddenSize / 8) + 255u) / 256u));
            ds41::cyclic4_ced::rt_cyclic4_unpack_bf16_rows_kernel<<<ub_h4, 256, 0, stream_>>>(
                d_h4_b_, dst_h4, trim_off, cur_M, m_sp_stride, kHcMult * kHiddenSize);
            const unsigned int ub_pm = static_cast<unsigned int>(
                std::min<size_t>(64u, (static_cast<size_t>(cur_M) * kHcMult + 255u) / 256u));
            ds41::cyclic4_ced::rt_cyclic4_unpack_i32_rows_kernel<<<ub_pm, 256, 0, stream_>>>(
                reinterpret_cast<const int32_t*>(d_pre_mix_b_),
                reinterpret_cast<int32_t*>(dst_pm),
                trim_off, cur_M, m_sp_stride, kHcMult);
        }
        ced_view.exit_cyclic4_at(trim_off);
        sp_active = false;
        sp_cyclic4 = false;
        return true;
    };

    // Pass 15M (#4A): 1-shot transition into Cyclic-4 SP (`owner(m) = m & 3`, `l = m >> 2`)
    // from either Block-SP (1-shot All-to-All on surviving rows only!) or replicated state (0-RoCE local gather!).
    auto ced_enter_cyclic4_sp_h4 = [&](int cur_m_before, int new_off, bool want_next_sp, bool from_replicated) -> bool {
        const int R = weights_->rank();
        const int keep_m = M - new_off;
        if (keep_m <= 0) {
            sp_active = false;
            sp_cyclic4 = false;
            return true;
        }
        if (!want_next_sp) {
            if (!from_replicated && sp_active) {
                const int drop_rows = new_off - ced_view.cur_off;
                if (!exit_sp_gather_h4(cur_m_before, std::max(0, drop_rows))) return false;
            }
            if (new_off > ced_view.cur_off) {
                ced_view.advance_to(new_off, M, false, stream_);
            }
            sp_active = false;
            sp_cyclic4 = false;
            return true;
        }
        if (from_replicated) {
            const int n_loc = ds41::cyclic4_ced::c4_count(new_off, M, R);
            if (n_loc > 0) {
                const __nv_bfloat16* src_h4 = ced_view.base_h4_a + static_cast<size_t>(new_off) * kHcMult * kHiddenSize;
                const float*         src_pm = ced_view.base_pre_mix_a + static_cast<size_t>(new_off) * kHcMult;
                const unsigned int gb = static_cast<unsigned int>(
                    std::min<size_t>(96u, (static_cast<size_t>(n_loc) * ds41::cyclic4_ced::kC4H4PackRowU4 + 255u) / 256u));
                ds41::cyclic4_ced::rt_cyclic4_gather_local_h4_pm_kernel<<<gb, 256, 0, stream_>>>(
                    src_h4, src_pm, d_h4_b_, d_pre_mix_b_, new_off, R, n_loc);
            }
            ced_view.enter_cyclic4_at(new_off, M, R, stream_);
            if (n_loc > 0) {
                if (!check_cuda(cudaMemcpyAsync(
                        d_h4_a_, d_h4_b_,
                        static_cast<size_t>(n_loc) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream_), "c4_from_rep h4", err_out) ||
                    !check_cuda(cudaMemcpyAsync(
                        d_pre_mix_a_, d_pre_mix_b_,
                        static_cast<size_t>(n_loc) * kHcMult * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_), "c4_from_rep pm", err_out)) {
                    return false;
                }
            }
            sp_active = true;
            sp_cyclic4 = true;
            return true;
        }
        // Block-SP -> Cyclic-4 SP via 1-shot All-to-All on surviving rows only!
        const auto plan = ds41::cyclic4_ced::BlockToCyclic4Plan::build(ced_view.cur_off, new_off, M, R);
        const int max_m_alloc = ((cfg_.max_batch_tokens + 3) & ~3) + 4;
        const int max_m_pad4  = ((max_m_alloc + 3) / 4) * 4;
        const size_t buf_cap  = static_cast<size_t>(max_m_pad4 + 8) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16);
        const size_t q_bytes  = static_cast<size_t>(plan.pair_cap) * ds41::cyclic4_ced::kC4H4PackRowBytes;
        if (static_cast<bool>(comm_.alltoall_bytes) && plan.pair_cap > 0 && (4u * q_bytes <= buf_cap)) {
            uint8_t* a2a_tx = reinterpret_cast<uint8_t*>(d_h4_b_);
            uint8_t* a2a_rx = reinterpret_cast<uint8_t*>(ced_view.base_h4_a);
            const unsigned int pb = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(plan.pair_cap) * ds41::cyclic4_ced::kC4H4PackRowU4 + 255u) / 256u));
            ds41::cyclic4_ced::rt_cyclic4_pack_block_to_c4_h4_kernel<<<dim3(pb, 4), 256, 0, stream_>>>(
                d_h4_a_, d_pre_mix_a_, a2a_tx, plan.send_r, ced_view.cur_off, plan.pair_cap);
            if (!run_sp_alltoall_bytes(a2a_tx, a2a_rx, q_bytes, stream_, err_out)) {
                return false;
            }
            if (plan.new_local_cnt > 0) {
                ds41::cyclic4_ced::rt_cyclic4_unpack_block_to_c4_h4_kernel<<<dim3(pb, 4), 256, 0, stream_>>>(
                    a2a_rx, d_h4_b_, d_pre_mix_b_, plan.recv_r, plan.new_l_start, plan.pair_cap);
            }
            ced_view.enter_cyclic4_at(new_off, M, R, stream_);
            if (plan.new_local_cnt > 0) {
                if (!check_cuda(cudaMemcpyAsync(
                        d_h4_a_, d_h4_b_,
                        static_cast<size_t>(plan.new_local_cnt) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream_), "c4_enter h4", err_out) ||
                    !check_cuda(cudaMemcpyAsync(
                        d_pre_mix_a_, d_pre_mix_b_,
                        static_cast<size_t>(plan.new_local_cnt) * kHcMult * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_), "c4_enter pm", err_out)) {
                    return false;
                }
            }
            sp_active = true;
            sp_cyclic4 = true;
            return true;
        }
        // Fallback when comm_.alltoall_bytes is unavailable: surviving-row gather then local cyclic-4 gather
        const int drop_rows = new_off - ced_view.cur_off;
        if (!exit_sp_gather_h4(cur_m_before, std::max(0, drop_rows))) return false;
        const int n_loc = ds41::cyclic4_ced::c4_count(new_off, M, R);
        if (n_loc > 0) {
            const __nv_bfloat16* src_h4 = ced_view.base_h4_a + static_cast<size_t>(new_off) * kHcMult * kHiddenSize;
            const float*         src_pm = ced_view.base_pre_mix_a + static_cast<size_t>(new_off) * kHcMult;
            const unsigned int gb = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(n_loc) * ds41::cyclic4_ced::kC4H4PackRowU4 + 255u) / 256u));
            ds41::cyclic4_ced::rt_cyclic4_gather_local_h4_pm_kernel<<<gb, 256, 0, stream_>>>(
                src_h4, src_pm, d_h4_b_, d_pre_mix_b_, new_off, R, n_loc);
        }
        ced_view.enter_cyclic4_at(new_off, M, R, stream_);
        if (n_loc > 0) {
            if (!check_cuda(cudaMemcpyAsync(
                    d_h4_a_, d_h4_b_,
                    static_cast<size_t>(n_loc) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream_), "c4_fb h4", err_out) ||
                !check_cuda(cudaMemcpyAsync(
                    d_pre_mix_a_, d_pre_mix_b_,
                    static_cast<size_t>(n_loc) * kHcMult * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream_), "c4_fb pm", err_out)) {
                return false;
            }
        }
        sp_active = true;
        sp_cyclic4 = true;
        return true;
    };

    // Pass 14D: Direct CED SP Re-Shard via All-to-All when staying in Block-SP across L20/L24/L28/L32
    // (used when DS41_CED_CYCLIC4_SP=0 or !ced_exact_trim).
    auto ced_crop_sp_h4 = [&](int cur_m_before, int new_off, bool want_next_sp) -> bool {
        const int drop_rows = new_off - ced_view.cur_off;
        const int keep_m    = M - new_off;
        if (drop_rows <= 0) {
            if (!want_next_sp) {
                return exit_sp_gather_h4(cur_m_before, 0);
            }
            return true;
        }
        if (want_next_sp && static_cast<bool>(comm_.alltoall_bytes) && keep_m > 0) {
            const int R = weights_->rank();
            const int old_stride = (cur_m_before + 3) / 4;
            const int new_stride = (keep_m + 3) / 4;
            SpCedRange4 send_r{}, recv_r{};
            int pair_cap = 0;
            for (int src = 0; src < 4; ++src) {
                const int s_lo = src * old_stride;
                const int s_hi = std::min(cur_m_before, (src + 1) * old_stride);
                for (int dst = 0; dst < 4; ++dst) {
                    const int d_lo = drop_rows + dst * new_stride;
                    const int d_hi = std::min(cur_m_before, drop_rows + (dst + 1) * new_stride);
                    const int lo   = std::max(s_lo, d_lo);
                    const int hi   = std::min(s_hi, d_hi);
                    const int cnt  = std::max(0, hi - lo);
                    if (cnt > pair_cap) pair_cap = cnt;
                    if (src == R) { send_r.lo[dst] = lo; send_r.cnt[dst] = cnt; }
                    if (dst == R) { recv_r.lo[src] = lo; recv_r.cnt[src] = cnt; }
                }
            }
            const size_t buf_cap =
                static_cast<size_t>(cfg_.max_batch_tokens) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16);
            const size_t q_bytes = static_cast<size_t>(pair_cap) * kSpH4PackRowBytes;
            if (pair_cap > 0 && pair_cap < old_stride && (4u * q_bytes <= buf_cap)) {
                uint8_t* a2a_tx = reinterpret_cast<uint8_t*>(d_h4_b_);
                uint8_t* a2a_rx = reinterpret_cast<uint8_t*>(ced_view.base_h4_a);
                const unsigned int pb = static_cast<unsigned int>(
                    std::min<size_t>(96u, (static_cast<size_t>(pair_cap) * kSpH4PackRowU4 + 255u) / 256u));
                rt_sp_ced_pack_h4_ranges_kernel<<<dim3(pb, 4), 256, 0, stream_>>>(
                    d_h4_a_, d_pre_mix_a_, a2a_tx, send_r, pair_cap);
                if (!run_sp_alltoall_bytes(a2a_tx, a2a_rx, q_bytes, stream_, err_out)) {
                    return false;
                }
                const int new_m_sp = std::max(0, std::min(new_stride, keep_m - R * new_stride));
                const int dst_row_base = drop_rows + R * new_stride;
                if (new_m_sp > 0) {
                    rt_sp_ced_unpack_h4_ranges_kernel<<<dim3(pb, 4), 256, 0, stream_>>>(
                        a2a_rx, d_h4_b_, d_pre_mix_b_, recv_r, pair_cap, dst_row_base, /*skip_src=*/-1);
                }
                ced_view.advance_to(new_off, M, false, stream_);
                if (new_m_sp > 0) {
                    const size_t new_ro = static_cast<size_t>(R) * static_cast<size_t>(new_stride);
                    if (!check_cuda(cudaMemcpyAsync(
                            d_h4_a_ + new_ro * kHcMult * kHiddenSize,
                            d_h4_b_,
                            static_cast<size_t>(new_m_sp) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream_), "ced_reshard h4", err_out) ||
                        !check_cuda(cudaMemcpyAsync(
                            d_pre_mix_a_ + new_ro * kHcMult,
                            d_pre_mix_b_,
                            static_cast<size_t>(new_m_sp) * kHcMult * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream_), "ced_reshard pm", err_out)) {
                        return false;
                    }
                }
                sp_active = true;
                return true;
            }
        }
        if (!exit_sp_gather_h4(cur_m_before, drop_rows)) return false;
        ced_view.advance_to(new_off, M, false, stream_);
        sp_active = want_next_sp;
        return true;
    };

    const int dspark_tail_target = (ced_active && ced_exact_trim)
        ? std::max(0, std::min(M - compute_ced_win_off(kNumLayers - 1, 0), kSwaWindow))
        : kSwaWindow;
    int dspark_seed_M = 0;

    ds41::mhc_behind_ar::MhcLayerCarryState attn_carry = ds41::mhc_behind_ar::MhcLayerCarryState::none();
    bool ced_stopped_early = false;
    bool l20_kv_prewritten = false;
    int  loop_start_layer  = cfg_.start_layer;
    topk_phys_resolved_src_ = -1;
    cqsp64_phys_resolved_src_ = -1;
    p15k_phys_topk_ptr_ = nullptr;
    p15k_phys_resolved_src_ = -1;

    // Pass 15H/15J: Execute Dual-Microbatch A/B Prefill Ping-Pong (selection already done before t=0 Engram prefetch!)
    // GLP `hc_fold_pre_engram`: direction[19] folds on entry to Layer 20, before its KV write. With
    // CED that write happens right after the ping-pong range, so the range applies the fold itself.
    // Without CED the next layer's own entry hook applies it (after any DSpark tap capture).
    const bool pp_glp_l20_folded =
        pp_will_run && ced_active && pp_end_layer == 20 && cfg_.end_layer > 20 && glp_hc_fold_layer_active(19);
    if (pp_will_run) {
        if (!forward_prefill_pingpong_range(
                cfg_.start_layer, pp_end_layer, slot_ids, token_ids, positions, M,
                pp_sel.selected_mode, pp_sel.split, pp_reuse, pp_cdf, pp_glp_l20_folded, err_out)) {
            return false;
        }
        const int Ma = pp_sel.split.a_tokens;
        const int Mb = pp_sel.split.b_tokens;
        const int Ma_sp_stride = (Ma + 3) / 4;
        const int Mb_sp_stride = (Mb + 3) / 4;
        const int R = weights_->rank();
        const int Ma_sp = std::max(0, std::min(Ma_sp_stride, Ma - R * Ma_sp_stride));
        const int Mb_sp = std::max(0, std::min(Mb_sp_stride, Mb - R * Mb_sp_stride));
        if (pp_end_layer == 20 && cfg_.end_layer > 20 && prefill_slice_due(20)) {
            // DS41_PREFILL_SLICE: both halves are closed; only their residual shards are live.
            const size_t ro_a = static_cast<size_t>(R) * static_cast<size_t>(Ma_sp_stride);
            const size_t ro_b = static_cast<size_t>(Ma) + static_cast<size_t>(R) * static_cast<size_t>(Mb_sp_stride);
            std::vector<PrefillLiveRegion> live{
                {d_h4_a_ + ro_a * kHcMult * kHiddenSize, static_cast<size_t>(Ma_sp) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16), d_h4_a_, ds41::prefill_slice::kH4RowBytes},
                {d_h4_a_ + ro_b * kHcMult * kHiddenSize, static_cast<size_t>(Mb_sp) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16), d_h4_a_, ds41::prefill_slice::kH4RowBytes},
                {d_pre_mix_a_, static_cast<size_t>(M) * kHcMult * sizeof(float), d_pre_mix_a_, kHcMult * sizeof(float)}};
            append_prefill_common_live(M, live);
            if (!prefill_slice_point(20, M, live, err_out)) return false;
        }
        auto gather_ab_h4_replicated = [&]() -> bool {
            const size_t ro_a = static_cast<size_t>(R) * static_cast<size_t>(Ma_sp_stride);
            const size_t ro_b = static_cast<size_t>(Ma) + static_cast<size_t>(R) * static_cast<size_t>(Mb_sp_stride);
            return run_sp_allgather_bytes(
                       d_h4_a_ + ro_a * kHcMult * kHiddenSize, d_h4_a_,
                       static_cast<size_t>(Ma_sp_stride) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16), stream_, err_out) &&
                   run_sp_allgather_bytes(
                       d_pre_mix_a_ + ro_a * kHcMult, d_pre_mix_a_,
                       static_cast<size_t>(Ma_sp_stride) * kHcMult * sizeof(float), stream_, err_out) &&
                   run_sp_allgather_bytes(
                       d_h4_a_ + ro_b * kHcMult * kHiddenSize, d_h4_a_ + static_cast<size_t>(Ma) * kHcMult * kHiddenSize,
                       static_cast<size_t>(Mb_sp_stride) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16), stream_, err_out) &&
                   run_sp_allgather_bytes(
                       d_pre_mix_a_ + ro_b * kHcMult, d_pre_mix_a_ + static_cast<size_t>(Ma) * kHcMult,
                       static_cast<size_t>(Mb_sp_stride) * kHcMult * sizeof(float), stream_, err_out);
        };

        if (ced_active && pp_end_layer == 20 && cfg_.end_layer > 20) {
            // Write Layer 20 compressed KV + index K for ALL M rows (A then B) BEFORE cropping!
            const LayerWeights& lw20 = weights_->layer(20);
            const size_t ro_a = static_cast<size_t>(R) * static_cast<size_t>(Ma_sp_stride);
            const size_t ro_b = static_cast<size_t>(Ma) + static_cast<size_t>(R) * static_cast<size_t>(Mb_sp_stride);
            if (Ma_sp > 0) {
                // Pass 16H: L20 KV source write only needs d_x_norm_ (d_hc_mixes_/d_act_fp8_ are discarded
                // immediately by Cyclic-4/CED transition!) -> avoid wasted full-M 40-split hilo GEMM!
                rt_mhc_pre_mix_rmsnorm_kernel<<<Ma_sp, 256, 0, stream_>>>(
                    d_h4_a_ + ro_a * kHcMult * kHiddenSize, d_pre_mix_a_ + ro_a * kHcMult,
                    lw20.attn_norm.data, lw20.attn_norm.dtype,
                    d_x_norm_ + ro_a * kHiddenSize, Ma_sp, kHiddenSize, kRmsNormEps);
            }
            if (!run_kv_source_write(20, slot_ids, positions, Ma, d_x_norm_, err_out, /*sp_active=*/true)) {
                return false;
            }
            if (Mb_sp > 0) {
                rt_mhc_pre_mix_rmsnorm_kernel<<<Mb_sp, 256, 0, stream_>>>(
                    d_h4_a_ + ro_b * kHcMult * kHiddenSize, d_pre_mix_a_ + ro_b * kHcMult,
                    lw20.attn_norm.data, lw20.attn_norm.dtype,
                    d_x_norm_ + ro_b * kHiddenSize, Mb_sp, kHiddenSize, kRmsNormEps);
            }
            {
                int32_t* saved_slots = d_slot_ids_;
                int32_t* saved_pos   = d_positions_;
                d_slot_ids_  = saved_slots + Ma;
                d_positions_ = saved_pos + Ma;
                const bool kv_b_ok = run_kv_source_write(
                    20, slot_ids + Ma, positions + Ma, Mb, d_x_norm_ + static_cast<size_t>(Ma) * kHiddenSize,
                    err_out, /*sp_active=*/true);
                d_slot_ids_  = saved_slots;
                d_positions_ = saved_pos;
                if (!kv_b_ok) return false;
            }
            l20_kv_prewritten = true;

            const int new_off = compute_ced_win_off(20, 0);
            if (new_off >= M) {
                ced_stopped_early = true;
                loop_start_layer = cfg_.end_layer;
            } else if (new_off >= Ma) {
                // All surviving rows live strictly inside Half B -> zero transfer of Half A!
                ced_view.advance_to(Ma, M, false, stream_);
                const bool want_next_sp = sp_eligible(M - new_off);
                if (ced_exact_trim && ced_cyclic4_env && want_next_sp) {
                    if (!ced_enter_cyclic4_sp_h4(Mb, new_off, true, /*from_replicated=*/false)) return false;
                } else if (new_off > Ma) {
                    if (!ced_crop_sp_h4(Mb, new_off, want_next_sp)) return false;
                } else {
                    sp_active = want_next_sp;
                    if (!sp_active) {
                        if (!exit_sp_gather_h4(Mb, 0)) return false;
                    }
                }
                loop_start_layer = 20;
            } else {
                const bool want_next_sp = sp_eligible(M - new_off);
                bool entered_direct_c4 = false;
                if (ced_exact_trim && ced_cyclic4_env && want_next_sp && static_cast<bool>(comm_.alltoall_bytes) &&
                    (new_off > 0 || compute_ced_compute_off(20, new_off) > new_off)) {
                    // Pass 15R: Direct AB-SP -> Cyclic-4 SP A2A on surviving rows [new_off..M) only!
                    // Eliminates full-M gather_ab_h4_replicated() (saves ~8.3 ms on PF_4K, ~17 ms on PF_8K, 0-ULP!).
                    const auto plan_a = ds41::cyclic4_ced::BlockToCyclic4Plan::build(0, new_off, Ma, R);
                    const auto plan_b = ds41::cyclic4_ced::BlockToCyclic4Plan::build(Ma, Ma, M, R);
                    const int new_l_start   = ds41::cyclic4_ced::c4_l_start(new_off, R);
                    const int new_local_cnt = ds41::cyclic4_ced::c4_count(new_off, M, R);
                    const int max_m_alloc = ((cfg_.max_batch_tokens + 3) & ~3) + 4;
                    const int max_m_pad4  = ((max_m_alloc + 3) / 4) * 4;
                    const size_t h4b_cap  = static_cast<size_t>(max_m_pad4 + 8) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16);
                    const size_t out_bytes =
                        ((static_cast<size_t>(new_local_cnt) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16) + 255u) & ~size_t(255u));
                    const int max_pc = std::max(plan_a.pair_cap, plan_b.pair_cap);
                    const size_t a2a_bytes =
                        ((4u * static_cast<size_t>(max_pc) * ds41::cyclic4_ced::kC4H4PackRowBytes + 255u) & ~size_t(255u));
                    if (max_pc > 0 && (out_bytes + 2u * a2a_bytes <= h4b_cap)) {
                        uint8_t* h4b_u8 = reinterpret_cast<uint8_t*>(d_h4_b_);
                        uint8_t* a2a_tx = h4b_u8 + out_bytes;
                        uint8_t* a2a_rx = a2a_tx + a2a_bytes;
                        if (plan_a.pair_cap > 0) {
                            const size_t qa = static_cast<size_t>(plan_a.pair_cap) * ds41::cyclic4_ced::kC4H4PackRowBytes;
                            const unsigned int pba = static_cast<unsigned int>(
                                std::min<size_t>(96u, (static_cast<size_t>(plan_a.pair_cap) * ds41::cyclic4_ced::kC4H4PackRowU4 + 255u) / 256u));
                            ds41::cyclic4_ced::rt_cyclic4_pack_block_to_c4_h4_kernel<<<dim3(pba, 4), 256, 0, stream_>>>(
                                d_h4_a_, d_pre_mix_a_, a2a_tx, plan_a.send_r, 0, plan_a.pair_cap);
                            if (!run_sp_alltoall_bytes(a2a_tx, a2a_rx, qa, stream_, err_out)) return false;
                            if (new_local_cnt > 0) {
                                ds41::cyclic4_ced::rt_cyclic4_unpack_block_to_c4_h4_kernel<<<dim3(pba, 4), 256, 0, stream_>>>(
                                    a2a_rx, d_h4_b_, d_pre_mix_b_, plan_a.recv_r, new_l_start, plan_a.pair_cap);
                            }
                        }
                        if (plan_b.pair_cap > 0) {
                            const size_t qb = static_cast<size_t>(plan_b.pair_cap) * ds41::cyclic4_ced::kC4H4PackRowBytes;
                            const unsigned int pbb = static_cast<unsigned int>(
                                std::min<size_t>(96u, (static_cast<size_t>(plan_b.pair_cap) * ds41::cyclic4_ced::kC4H4PackRowU4 + 255u) / 256u));
                            ds41::cyclic4_ced::rt_cyclic4_pack_block_to_c4_h4_kernel<<<dim3(pbb, 4), 256, 0, stream_>>>(
                                d_h4_a_ + static_cast<size_t>(Ma) * kHcMult * kHiddenSize,
                                d_pre_mix_a_ + static_cast<size_t>(Ma) * kHcMult,
                                a2a_tx, plan_b.send_r, Ma, plan_b.pair_cap);
                            if (!run_sp_alltoall_bytes(a2a_tx, a2a_rx, qb, stream_, err_out)) return false;
                            if (new_local_cnt > 0) {
                                ds41::cyclic4_ced::rt_cyclic4_unpack_block_to_c4_h4_kernel<<<dim3(pbb, 4), 256, 0, stream_>>>(
                                    a2a_rx, d_h4_b_, d_pre_mix_b_, plan_b.recv_r, new_l_start, plan_b.pair_cap);
                            }
                        }
                        ced_view.enter_cyclic4_at(new_off, M, R, stream_);
                        if (new_local_cnt > 0) {
                            if (!check_cuda(cudaMemcpyAsync(
                                    d_h4_a_, d_h4_b_,
                                    static_cast<size_t>(new_local_cnt) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, stream_), "pp_c4 h4", err_out) ||
                                !check_cuda(cudaMemcpyAsync(
                                    d_pre_mix_a_, d_pre_mix_b_,
                                    static_cast<size_t>(new_local_cnt) * kHcMult * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream_), "pp_c4 pm", err_out)) {
                                return false;
                            }
                        }
                        sp_active = true;
                        sp_cyclic4 = true;
                        entered_direct_c4 = true;
                    }
                }
                if (!entered_direct_c4) {
                    if (!gather_ab_h4_replicated()) return false;
                    sp_active = false;
                    if (ced_exact_trim && ced_cyclic4_env && want_next_sp &&
                        (new_off > 0 || compute_ced_compute_off(20, new_off) > new_off)) {
                        if (!ced_enter_cyclic4_sp_h4(M, new_off, true, /*from_replicated=*/true)) return false;
                    } else {
                        if (new_off > 0) ced_view.advance_to(new_off, M, false, stream_);
                        sp_active = want_next_sp;
                    }
                }
                loop_start_layer = 20;
            }
        } else {
            if (!gather_ab_h4_replicated()) return false;
            if (pp_end_layer == cfg_.end_layer) {
                sp_active = false;
            }
            loop_start_layer = pp_end_layer;
        }
    }

    for (int L = loop_start_layer; L < cfg_.end_layer; ++L) {
        // DS41_PREFILL_SLICE: the uncropped Block-SP encoder owns one contiguous residual shard. When
        // layer L-1 fused layer L's attention preamble, its outputs are live as well.
        if (!pp_will_run && L > cfg_.start_layer && sp_active && !sp_cyclic4 && ced_view.cur_off == 0 &&
            prefill_slice_due(L)) {
            const size_t stride = static_cast<size_t>((M + 3) / 4);
            const size_t ro = static_cast<size_t>(weights_->rank()) * stride;
            const size_t n = static_cast<size_t>(std::max<int>(0, std::min<int>(int(stride), M - int(ro))));
            std::vector<PrefillLiveRegion> live{
                {d_h4_a_ + ro * kHcMult * kHiddenSize, n * kHcMult * kHiddenSize * sizeof(__nv_bfloat16), d_h4_a_, ds41::prefill_slice::kH4RowBytes},
                {d_pre_mix_a_ + ro * kHcMult, n * kHcMult * sizeof(float), d_pre_mix_a_, kHcMult * sizeof(float)}};
            if (attn_carry.attn_input_ready || attn_carry.attn_mhc_coeff_ready || attn_carry.attn_mhc_sinkhorn_done) {
                // The FP8 buffers hold up to 8,192 columns per decode row.
                live.push_back({d_x_norm_ + ro * kHiddenSize, n * kHiddenSize * sizeof(__nv_bfloat16), d_x_norm_, kHiddenSize * sizeof(__nv_bfloat16)});
                live.push_back({d_act_fp8_ + ro * kHiddenSize, n * kHiddenSize, d_act_fp8_, 8192u});
                live.push_back({d_act_scale_ + ro * (kHiddenSize / 32), n * (kHiddenSize / 32), d_act_scale_, 256u});
                live.push_back({d_hc_mixes_ + ro * 24u, n * 24u * sizeof(float), d_hc_mixes_, 24u * sizeof(float)});
                live.push_back({d_pre_mix_b_ + ro * kHcMult, n * kHcMult * sizeof(float), d_pre_mix_b_, kHcMult * sizeof(float)});
                live.push_back({d_hc_post_ + ro * kHcMult, n * kHcMult * sizeof(float), d_hc_post_, kHcMult * sizeof(float)});
                live.push_back({d_hc_comb_ + ro * 16u, n * 16u * sizeof(float), d_hc_comb_, 16u * sizeof(float)});
                live.push_back({d_mhc_rsqrt_ + ro, n * sizeof(float), d_mhc_rsqrt_, sizeof(float)});
            }
            append_prefill_common_live(M, live);
            if (!prefill_slice_point(L, M, live, err_out)) return false;
        }
        bool kv_src_written = (L == 20 && l20_kv_prewritten);
        bool glp_pre_applied_l = (L == 20 && pp_glp_l20_folded);
        if (ced_active && L == 20 && !l20_kv_prewritten) {
            // Layer 20 MUST write compressed KV + index K for ALL M rows BEFORE cropping!
            const int cur_M = M - ced_view.cur_off;
            const int32_t* cur_slots = slot_ids + ced_view.cur_off;
            const int32_t* cur_pos   = positions + ced_view.cur_off;
            if (glp_hc_fold_layer_active(19)) {
                attn_carry.reset();
                if (sp_active) {
                    const int m_sp_stride = (cur_M + 3) / 4;
                    const int m_sp_valid = std::max(0, std::min(m_sp_stride, cur_M - weights_->rank() * m_sp_stride));
                    const size_t ro = static_cast<size_t>(weights_->rank()) * static_cast<size_t>(m_sp_stride);
                    if (m_sp_valid > 0) {
                        if (!check_cuda(
                                ds41::cuda::launch_ds41_glp_project_mhc4_mean_bf16(
                                    d_h4_a_ + ro * kHcMult * kHiddenSize, glp_layer_dir(19),
                                    m_sp_valid, kHiddenSize, glp_alpha_, stream_),
                                "glp_hc_fold_l20_kv_sp", err_out)) {
                            return false;
                        }
                    }
                } else if (cur_M > 0) {
                    if (!check_cuda(
                            ds41::cuda::launch_ds41_glp_project_mhc4_mean_bf16(
                                d_h4_a_, glp_layer_dir(19), cur_M, kHiddenSize, glp_alpha_, stream_),
                            "glp_hc_fold_l20_kv", err_out)) {
                        return false;
                    }
                }
                glp_pre_applied_l = true;
            }
            if (sp_active) {
                const int m_sp_stride = (cur_M + 3) / 4;
                const int m_sp_valid = std::max(0, std::min(m_sp_stride, cur_M - weights_->rank() * m_sp_stride));
                const size_t ro = static_cast<size_t>(weights_->rank()) * static_cast<size_t>(m_sp_stride);
                if (!attn_carry.attn_input_ready && m_sp_valid > 0) {
                    const LayerWeights& lw20 = weights_->layer(20);
                    rt_mhc_pre_mix_rmsnorm_kernel<<<m_sp_valid, 256, 0, stream_>>>(
                        d_h4_a_ + ro * kHcMult * kHiddenSize,
                        d_pre_mix_a_ + ro * kHcMult,
                        lw20.attn_norm.data, lw20.attn_norm.dtype,
                        d_x_norm_ + ro * kHiddenSize, m_sp_valid, kHiddenSize, kRmsNormEps);
                }
            } else if (!attn_carry.attn_input_ready) {
                const LayerWeights& lw20 = weights_->layer(20);
                rt_mhc_pre_mix_rmsnorm_kernel<<<cur_M, 256, 0, stream_>>>(
                    d_h4_a_, d_pre_mix_a_, lw20.attn_norm.data, lw20.attn_norm.dtype,
                    d_x_norm_, cur_M, kHiddenSize, kRmsNormEps);
            }
            if (!run_kv_source_write(20, cur_slots, cur_pos, cur_M, d_x_norm_, err_out, sp_active)) {
                return false;
            }
            kv_src_written = true;

            const int new_off = compute_ced_win_off(20, ced_view.cur_off);
            if (new_off >= M) {
                ced_stopped_early = true;
                break; // M_active == 0: ZERO compute, ZERO h4 gather, & ZERO RoCE for layers 20..39!
            }
            if (ced_exact_trim) {
                const bool want_next_sp = sp_eligible(M - new_off);
                const bool enter_c4 =
                    ced_cyclic4_env && sp_active && !sp_cyclic4 &&
                    (new_off > ced_view.cur_off || compute_ced_compute_off(20, new_off) > new_off);
                if (enter_c4) {
                    attn_carry.reset();
                    if (!ced_enter_cyclic4_sp_h4(cur_M, new_off, want_next_sp, /*from_replicated=*/false)) {
                        return false;
                    }
                } else if (new_off > ced_view.cur_off) {
                    if (sp_active) {
                        attn_carry.reset();
                        if (!ced_crop_sp_h4(cur_M, new_off, want_next_sp)) return false;
                    } else {
                        if (!attn_carry.attn_mhc_coeff_ready) attn_carry.reset();
                        ced_view.advance_to(new_off, M, attn_carry.attn_input_ready, stream_);
                    }
                }
            } else if (new_off > ced_view.cur_off) {
                if (sp_active) {
                    attn_carry.reset();
                    if (!ced_crop_sp_h4(cur_M, new_off, sp_eligible(M - new_off))) return false;
                } else {
                    if (!attn_carry.attn_mhc_coeff_ready) attn_carry.reset();
                    ced_view.advance_to(new_off, M, attn_carry.attn_input_ready, stream_);
                }
            }
        } else if (ced_active && ced_exact_trim && L > 20) {
            if (sp_cyclic4) {
                // Pass 15M: Cyclic-4 SP exact 0-byte per-layer trim!
                // Zero RoCE collectives across L20..L35; single clean exit at L36 or when M_active < sp_min_m.
                const int new_off = compute_ced_win_off(L, ced_view.cur_off);
                if (new_off >= M) {
                    ced_stopped_early = true;
                    break;
                }
                if (new_off > ced_view.cur_off) {
                    attn_carry.reset();
                    ced_view.advance_cyclic4_to(new_off, M, weights_->rank(), stream_);
                }
                const int cur_M_now = M - ced_view.cur_off;
                if (L >= ced_c4_exit_layer || !sp_ced_continue_eligible(cur_M_now)) {
                    attn_carry.reset();
                    if (!exit_cyclic4_sp_gather_h4(ced_view.cur_off)) return false;
                }
            } else if (sp_active) {
                if (ced_cyclic4_env) {
                    // Still in Block-SP (because M <= W_in(L) on earlier layers): check if trimming starts at L!
                    const int cur_M_before = M - ced_view.cur_off;
                    const int new_off = compute_ced_win_off(L, ced_view.cur_off);
                    if (new_off >= M) {
                        ced_stopped_early = true;
                        break;
                    }
                    const bool trim_starts =
                        (L >= ced_c4_exit_layer) || (new_off > ced_view.cur_off) || (compute_ced_compute_off(L, new_off) > new_off);
                    if (trim_starts) {
                        attn_carry.reset();
                        const bool next_sp = (L < ced_c4_exit_layer) ? sp_eligible(M - new_off) : false;
                        if (!ced_enter_cyclic4_sp_h4(cur_M_before, new_off, next_sp, /*from_replicated=*/false)) {
                            return false;
                        }
                    }
                } else if (L == 24 || L == 28 || L == 32 || L == 36) {
                    const int cur_M_before = M - ced_view.cur_off;
                    const int new_off = compute_ced_win_off(L, ced_view.cur_off);
                    if (new_off >= M) {
                        ced_stopped_early = true;
                        break;
                    }
                    if (L == 36 || new_off > ced_view.cur_off) {
                        attn_carry.reset();
                        const bool next_sp = (L < 36) ? sp_eligible(M - new_off) : false;
                        if (!ced_crop_sp_h4(cur_M_before, new_off, next_sp)) return false;
                    }
                }
            } else {
                const int new_off = compute_ced_win_off(L, ced_view.cur_off);
                if (new_off >= M) {
                    ced_stopped_early = true;
                    break;
                }
                if (new_off > ced_view.cur_off) {
                    if (!attn_carry.attn_mhc_coeff_ready) attn_carry.reset();
                    ced_view.advance_to(new_off, M, attn_carry.attn_input_ready, stream_);
                }
            }
        } else if (ced_active && !ced_exact_trim && (L == 24 || L == 28 || L == 32 || L == 36)) {
            const int cur_M_before = M - ced_view.cur_off;
            const int new_off = compute_ced_off(L, ced_view.cur_off);
            if (new_off >= M) {
                ced_stopped_early = true;
                break;
            }
            if (new_off > ced_view.cur_off) {
                const int new_M = M - new_off;
                const bool next_sp = (L < 36 || new_M > 512) ? sp_eligible(new_M) : false;
                if (sp_active) {
                    attn_carry.reset();
                    if (!ced_crop_sp_h4(cur_M_before, new_off, next_sp)) return false;
                } else {
                    if (!attn_carry.attn_mhc_coeff_ready) attn_carry.reset();
                    ced_view.advance_to(new_off, M, attn_carry.attn_input_ready, stream_);
                    sp_active = next_sp;
                }
            }
        }

        const int cur_M = M - ced_view.cur_off;
        // Pass 16J Target 3: Even for short prompts (M = 2..128), Layer 39 Q-attn + MoE only
        // feeds LM head on row M-1 (`last_only_head`). SWA KV still writes ALL M rows, and
        // DSpark taps {37,38,39} are already captured BEFORE L39! Trim L39 compute to M_q=1
        // when BINV=0 and no diagnostic full-batch outputs are requested (-2.5..-4.0 ms TTFT!).
        const bool l39_smallm_tail_trim =
            (L == kNumLayers - 1) && ced_active && ced_exact_trim && (!sp_active) &&
            last_only_head && (M > 1 && M <= 128) && (ced_view.cur_off == 0) &&
            (env_batch_invariant_exact() == 0) && env_l39_prefill_tail_trim() &&
            (!out || (out->h_streams4_bf16_out == nullptr &&
                      out->h_final_hidden_bf16_out == nullptr &&
                      out->h_local_logits_out == nullptr));
        const int off_q_layer = l39_smallm_tail_trim
            ? (M - 1)
            : ((ced_active && ced_exact_trim && (!sp_active || sp_cyclic4) && L >= 20)
                   ? compute_ced_compute_off(L, ced_view.cur_off)
                   : ced_view.cur_off);
        const int cur_M_q = M - off_q_layer;
        const int32_t* cur_slots = slot_ids + ced_view.cur_off;
        const int32_t* cur_toks  = token_ids ? (token_ids + ced_view.cur_off) : nullptr;
        const int32_t* cur_pos   = positions + ced_view.cur_off;

        for (int ti = 0; ti < dspark_num_taps_; ++ti) {
            if (dspark_tap_layers_[ti] == L) {
                const int n_tail = (d_dspark_seed_taps_ != nullptr) ? std::min(cur_M, dspark_tail_target) : 0;
                const int tail_off = cur_M - n_tail;
                if (L == kNumLayers - 1) {
                    dspark_seed_M = n_tail;
                }
                if (sp_active && sp_cyclic4) {
                    const int R = weights_->rank();
                    const int m_sp_stride = ds41::cyclic4_ced::c4_stride(cur_M);
                    const int m_sp_valid  = ds41::cyclic4_ced::c4_count(ced_view.cur_off, M, R);
                    const size_t ro = static_cast<size_t>(R) * static_cast<size_t>(m_sp_stride);
                    if (m_sp_valid > 0) {
                        rt_sp_mhc_mean_tap_local_kernel<<<dim3((kHiddenSize + 255) / 256, m_sp_valid), 256, 0, stream_>>>(
                            d_h4_a_, d_o_local_ + ro * kHiddenSize, m_sp_valid, kHiddenSize);
                    }
                    if (!run_sp_allgather_bytes(
                            d_o_local_ + ro * kHiddenSize,
                            d_o_local_,
                            static_cast<size_t>(m_sp_stride) * kHiddenSize * sizeof(__nv_bfloat16),
                            stream_, err_out)) {
                        return false;
                    }
                    const unsigned int ub = static_cast<unsigned int>(
                        std::min<size_t>(96u, (static_cast<size_t>(cur_M) * (kHiddenSize / 8) + 255u) / 256u));
                    ds41::cyclic4_ced::rt_cyclic4_unpack_bf16_rows_kernel<<<ub, 256, 0, stream_>>>(
                        d_o_local_, d_h4_b_, ced_view.cur_off, cur_M, m_sp_stride, kHiddenSize);
                    rt_sp_scatter_taps_kernel<<<dim3((kHiddenSize + 255) / 256, cur_M), 256, 0, stream_>>>(
                        d_h4_b_, d_tap_slot_dst_,
                        (ced_view.cur_off == 0) ? d_batch_taps_ : nullptr,
                        d_slot_taps_,
                        cur_M, dspark_max_tap_rows_, dspark_num_taps_, ti, kHiddenSize,
                        d_dspark_seed_taps_, tail_off);
                } else if (sp_active) {
                    const int m_sp_stride = (cur_M + 3) / 4;
                    const int m_sp_valid = std::max(0, std::min(m_sp_stride, cur_M - weights_->rank() * m_sp_stride));
                    const size_t ro = static_cast<size_t>(weights_->rank()) * static_cast<size_t>(m_sp_stride);
                    if (m_sp_valid > 0) {
                        rt_sp_mhc_mean_tap_local_kernel<<<dim3((kHiddenSize + 255) / 256, m_sp_valid), 256, 0, stream_>>>(
                            d_h4_a_ + ro * kHcMult * kHiddenSize,
                            d_o_local_ + ro * kHiddenSize,
                            m_sp_valid, kHiddenSize);
                    }
                    if (!run_sp_allgather_bytes(
                            d_o_local_ + ro * kHiddenSize,
                            d_o_local_,
                            static_cast<size_t>(m_sp_stride) * kHiddenSize * sizeof(__nv_bfloat16),
                            stream_, err_out)) {
                        return false;
                    }
                    rt_sp_scatter_taps_kernel<<<dim3((kHiddenSize + 255) / 256, cur_M), 256, 0, stream_>>>(
                        d_o_local_, d_tap_slot_dst_,
                        (ced_view.cur_off == 0) ? d_batch_taps_ : nullptr,
                        d_slot_taps_,
                        cur_M, dspark_max_tap_rows_, dspark_num_taps_, ti, kHiddenSize,
                        d_dspark_seed_taps_, tail_off);
                } else {
                    rt_capture_mhc_mean_tap_kernel<<<dim3((kHiddenSize + 255) / 256, cur_M), 256, 0, stream_>>>(
                        d_h4_a_, d_tap_slot_dst_,
                        (ced_view.cur_off == 0) ? d_batch_taps_ : nullptr,
                        d_slot_taps_,
                        cur_M, dspark_max_tap_rows_, dspark_num_taps_, ti, kHiddenSize,
                        d_dspark_seed_taps_, tail_off);
                }
            }
        }

        bool suppress_next_fusion =
            glp_post_layer_active(L) ||
            (L + 1 < cfg_.end_layer && glp_hc_fold_layer_active(L)) ||
            // Ping-pong prefill ends after layer 19 and computes the input of layer 20 with
            // rt_mhc_pre_mix_rmsnorm_kernel. The fused layer 19 -> 20 kernel rounds a few elements
            // differently, so single-batch chunks must not use it there: a conversation mixes both.
            (ced_active && sp_active && L == 19);
        if (ced_active && ced_exact_trim) {
            if (cur_M_q == 0) {
                suppress_next_fusion = true;
            } else if (sp_cyclic4) {
                const int next_win_off = compute_ced_win_off(L + 1, off_q_layer);
                if ((L + 1 >= ced_c4_exit_layer) || (next_win_off >= M) || !sp_ced_continue_eligible(M - next_win_off) ||
                    (next_win_off > off_q_layer)) {
                    suppress_next_fusion = true;
                }
            } else if (sp_active) {
                if (ced_cyclic4_env && L >= 20) {
                    const int next_win_off = compute_ced_win_off(L + 1, ced_view.cur_off);
                    if ((L + 1 >= ced_c4_exit_layer) || (next_win_off > ced_view.cur_off) ||
                        (compute_ced_compute_off(L + 1, next_win_off) > next_win_off)) {
                        suppress_next_fusion = true;
                    }
                } else if ((L == 23 || L == 27 || L == 31 || L == 35) &&
                           (L == 35 || compute_ced_win_off(L + 1, ced_view.cur_off) > ced_view.cur_off)) {
                    suppress_next_fusion = true;
                }
            } else {
                // Audit P1 #3 + Pass 16H: Non-SP exact CED only needs to suppress small-M FFN->next fusion
                // when delta_q_next > 0 (Sinkhorn rows shift) or when mHC regime changes (prefill <-> small-M).
                // Prefill p13e Step 1 already offsets `mix_sp + delta_q * 24`, so L35..L38 fuse cleanly!
                const int next_win_off = compute_ced_win_off(L + 1, off_q_layer);
                const int next_m_win   = M - next_win_off;
                const int next_m_q     = M - compute_ced_compute_off(L + 1, next_win_off);
                const bool cur_prefill_mhc =
                    (ced_force_prefill && (L >= 20) && (env_batch_invariant_exact() > 0 || cur_M_q > 96)) ||
                    (cur_M_q > 128 && !(env_batch_invariant_exact() > 0 && cur_M_q <= 1024));
                const bool next_prefill_mhc =
                    (ced_force_prefill && (L + 1 >= 20) && (env_batch_invariant_exact() > 0 || next_m_q > 96)) ||
                    (next_m_win > 128 && !(env_batch_invariant_exact() > 0 && next_m_win <= 1024));
                if ((next_win_off > off_q_layer) ||
                    (!cur_prefill_mhc && (compute_ced_compute_off(L + 1, next_win_off) > next_win_off)) ||
                    (cur_prefill_mhc != next_prefill_mhc)) {
                    suppress_next_fusion = true;
                }
            }
        } else if (ced_active && (L == 23 || L == 27 || L == 31 || L == 35)) {
            if (compute_ced_off(L + 1, ced_view.cur_off) > ced_view.cur_off) {
                suppress_next_fusion = true;
            }
        }
        const LayerWeights* next_lw =
            (!suppress_next_fusion && L + 1 < cfg_.end_layer && weights_->has_layer(L + 1) && !is_engram_layer(L + 1))
                ? &weights_->layer(L + 1)
                : nullptr;
        ds41::mhc_behind_ar::MhcLayerCarryState next_carry{};
        // Pass 15J: When BINV=0 and CED tail shrinks to M_q <= 96 (e.g. L39 M_q=1), allow fast decode
        // kernels in Attention + mHC too (MoE already uses 0-ULP exact p13c for all M <= DS41_PREFILL_MOE_P13C_MAX_M!).
        const bool layer_force_prefill =
            ced_force_prefill && (L >= 20) &&
            (env_batch_invariant_exact() > 0 || cur_M_q > 96);
        if (sp_active && sp_cyclic4 && is_index_source_layer(L) &&
            ds41::prefill_cqsp64::is_decoder_cqsp64_layer(L)) {
            // Pass 24B: Exact lookahead schedule check — skip idx_ag on L20/L24/L28/L32 iff ALL consumers
            // in [L..min(L+3, end_layer-1)] stay in Cyclic-4 CQSP-64!
            auto layer_stays_c4_cqsp64 = [&](int cl) noexcept -> bool {
                if (cl >= ced_c4_exit_layer || !dec_cqsp64_layer_ready(cl)) return false;
                if (!ds41::prefill_cqsp64::env_dec_cqsp64_enabled()) return false;
                const int w_off = compute_ced_win_off(cl, ced_view.cur_off);
                if (w_off >= M) return true; // early stop -> no consumer
                const int w_m = M - w_off;
                if (!sp_ced_continue_eligible(w_m)) return false;
                const int q_off = compute_ced_compute_off(cl, w_off);
                const int q_m   = M - q_off;
                if (q_m <= 0) return true;
                const int max_m_a = ((cfg_.max_batch_tokens + 3) & ~3) + 4;
                return ds41::prefill_cqsp64::dec_cqsp64_scratch_fits(
                    w_m, ds41::cyclic4_ced::c4_stride(w_m),
                    ds41::cyclic4_ced::c4_stride(q_m), max_m_a, weights_->world_size());
            };
            const int end_grp = std::min(cfg_.end_layer - 1, ds41::prefill_cqsp64::decoder_index_consumer_end(L));
            bool grp_ok = (end_grp >= L);
            for (int cl = L; cl <= end_grp && grp_ok; ++cl) {
                if (!layer_stays_c4_cqsp64(cl)) grp_ok = false;
            }
            if (grp_ok) c4_dec_cqsp64_local_idx_mask_ |= (1ULL << L);
            else        c4_dec_cqsp64_local_idx_mask_ &= ~(1ULL << L);
            if (L == kCandidateSourceLayer) {
                bool cand_ok = true;
                for (int cs = 24; cs <= 36 && cs < cfg_.end_layer; cs += 4) {
                    if (!layer_stays_c4_cqsp64(cs)) { cand_ok = false; break; }
                }
                c4_dec_cqsp64_local_cand_ok_ = cand_ok;
            }
        }
        const bool last_moe_only = L == kNumLayers - 1 && ds41::p35a::trim_final_moe(
            L, M, env_batch_invariant_exact() > 0,
            ced_active && ced_exact_trim && do_head && last_only_head && cur_M_q == M &&
                positions[M - 1] + 1 == static_cast<int32_t>(prompt_total_len) && env_l39_prefill_tail_trim(),
            sp_active, !out || out->keep_full_logits || out->h_streams4_bf16_out ||
                out->h_final_hidden_bf16_out || out->h_local_logits_out);
        if (!forward_single_layer_impl(L, cur_slots, cur_toks, cur_pos, cur_M, d_h4_a_, d_pre_mix_a_,
                                       attn_carry, next_lw, &next_carry, err_out, kv_src_written, sp_active,
                                       cur_M_q, layer_force_prefill, sp_cyclic4, ced_view.cur_off, last_moe_only,
                                       prompt_stamps ? prompt_stamps + 2 * L : nullptr, short_prompt_lpt,
                                       glp_pre_applied_l)) {
            return false;
        }
        attn_carry = next_carry;
        if (cur_M_q == 0) {
            ced_stopped_early = true;
            break;
        }
        if (last_moe_only) {
            ced_view.advance_after_split_layer(M - 1, M, stream_);
        } else if (off_q_layer > ced_view.cur_off) {
            if (sp_cyclic4) {
                ced_view.advance_after_split_layer_cyclic4(off_q_layer, M, weights_->rank(), stream_);
            } else {
                ced_view.advance_after_split_layer(off_q_layer, M, stream_);
            }
        }
    }

    const int final_off = ced_view.cur_off;
    const int final_M   = ced_stopped_early ? 0 : (M - final_off);
    dspark_last_batch_m_ = ced_stopped_early ? 0 : M;

    // Exit SP cleanly before post-loop hidden/streams4 capture & LM head (only if still SP and not CED early-stopped!)
    if (!ced_stopped_early && final_M > 0 && sp_active) {
        if (sp_cyclic4) {
            if (!exit_cyclic4_sp_gather_h4(final_off)) return false;
        } else {
            if (!exit_sp_gather_h4(final_M)) return false;
        }
    }

    // Persist collapsed post-L39 hidden state `[5120]` BF16 per batch row & per slot
    if (!ced_stopped_early && final_M > 0) {
        // A terminal CED row keeps its original batch index for slot commits.
        const int remaining = std::max(0, dspark_max_tap_rows_ - final_off);
        rt_capture_last_hidden_kernel<<<dim3((kHiddenSize + 255) / 256, final_M), 256, 0, stream_>>>(
            d_h4_a_, d_pre_mix_a_, d_tap_slot_dst_,
            remaining ? d_batch_last_hidden_ + static_cast<size_t>(final_off) * kHiddenSize : nullptr,
            d_slot_last_hidden_, final_M, remaining, kHiddenSize);
    }

    // Restore base device pointers before post-loop host copies / LM head!
    ced_view.restore();

    // Update committed slot sequence lengths for ALL M rows (even when CED stopped early!)
    for (int m = 0; m < M; ++m) {
        sync_dspark_slot_state(slot_ids[m]);
        if (positions[m] + 1 > kv_pool_.slot_seq_len(slot_ids[m])) {
            kv_pool_.set_slot_seq_len(slot_ids[m], positions[m] + 1);
        }
    }
    kv_pool_.disarm_completed_resume_redirects(); // DS41_PREFIX_RESUME: disarm once the replay chunk committed

    // Seed official 128-token DSpark SWA KV cache from the captured tail taps on prefill chunks
    // and non-speculative decode batches (never on speculative verify where rejected rows exist!).
    // Pass 16J Target 3: On single-slot final prefill chunks (`last_only_head`, no diagnostic
    // outputs), defer `seed_dspark_window_from_taps_dev` until the start of the first decode
    // step (`draft_dspark_block`) so token #1 emits to the client immediately (-1.5..-4 ms TTFT,
    // 100% 0-ULP bit-exact!).
    const int n_dspark_seed = (ced_active && ced_exact_trim)
        ? dspark_seed_M
        : ((!ced_stopped_early && final_M > 0) ? std::min(final_M, kSwaWindow) : 0);
    if (n_dspark_seed > 0 && auto_seed_dspark_win && d_dspark_seed_taps_ != nullptr) {
        const int seed_base = M - n_dspark_seed;
        const bool can_defer_seed =
            env_defer_dspark_seed() && do_head && (last_only_head || slice_tails_head) && !ced_stopped_early &&
            (out != nullptr && out->h_streams4_bf16_out == nullptr &&
             out->h_final_hidden_bf16_out == nullptr && out->h_local_logits_out == nullptr) &&
            (n_dspark_seed <= kSwaWindow);
        if (can_defer_seed) {
            pending_dspark_seed_ = true;
            pending_dspark_seed_count_ = n_dspark_seed;
            for (int i = 0; i < n_dspark_seed; ++i) {
                pending_dspark_seed_slots_[static_cast<size_t>(i)] = slot_ids[seed_base + i];
                pending_dspark_seed_pos_[static_cast<size_t>(i)]   = positions[seed_base + i];
            }
        } else {
            if (!seed_dspark_window_from_taps_dev(
                    d_dspark_seed_taps_, slot_ids + seed_base, positions + seed_base, n_dspark_seed, err_out)) {
                return false;
            }
        }
    }

    if (ced_stopped_early) {
        if (aux_stream_used_ && s_aux_ != nullptr) {
            cudaEventRecord(ev_aux_idle_, s_aux_);
            cudaStreamWaitEvent(stream_, ev_aux_idle_, 0);
            aux_stream_used_ = false;
        }
        if (!check_cuda(cudaStreamSynchronize(stream_), "sync forward_tokens", err_out)) return false;
        if (comm_.check_fault && !comm_.check_fault()) {
            if (err_out) *err_out = "TP4 comm/ring fault detected after forward_tokens CED sync";
            return false;
        }
        return true;
    }

    // Optional 4-stream output capture (for single-layer parity tests; copies surviving rows [final_off..M))
    if (out && out->h_streams4_bf16_out != nullptr && final_M > 0) {
        if (!check_cuda(cudaMemcpyAsync(
                out->h_streams4_bf16_out + static_cast<size_t>(final_off) * kHcMult * kHiddenSize,
                d_h4_a_ + static_cast<size_t>(final_off) * kHcMult * kHiddenSize,
                static_cast<size_t>(final_M) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToHost, stream_), "D2H streams4", err_out)) {
            return false;
        }
    }

    // 4. Final collapse via carried `pre_mix` (L39's ffn_pre!) -> optional copy -> final norm -> row-sharded LM head
    if (out && out->h_final_hidden_bf16_out != nullptr && final_M > 0) {
        rt_mhc_pre_mix_rmsnorm_kernel<<<final_M, 256, 0, stream_>>>(
            d_h4_a_ + static_cast<size_t>(final_off) * kHcMult * kHiddenSize,
            d_pre_mix_a_ + static_cast<size_t>(final_off) * kHcMult,
            nullptr, ds41::pack::DTYPE_BF16, d_x_norm_, final_M, kHiddenSize, kRmsNormEps);
        if (!check_cuda(cudaMemcpyAsync(
                out->h_final_hidden_bf16_out + static_cast<size_t>(final_off) * kHiddenSize,
                d_x_norm_,
                static_cast<size_t>(final_M) * kHiddenSize * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToHost, stream_), "D2H final_hidden", err_out)) {
            return false;
        }
    }

    if (do_head) {
        const bool last_only = last_only_head;
        std::vector<int> head_rows;
        if (slice_tails_head) {
            head_rows.reserve(64u);
            for (int m = 0; m < M; ++m) {
                if (m == M - 1 || slot_ids[m + 1] != slot_ids[m]) {
                    head_rows.push_back(m);
                }
            }
        }
        const bool use_slice_tails =
            slice_tails_head && !head_rows.empty() && static_cast<int>(head_rows.size()) < M;
        const int m_head_start = last_only ? (M - 1) : 0;
        const int M_head = last_only ? 1 : (use_slice_tails ? static_cast<int>(head_rows.size()) : M);

        if (use_slice_tails) {
            for (int i = 0; i < M_head; ++i) {
                const int src_m = head_rows[static_cast<size_t>(i)];
                rt_mhc_pre_mix_rmsnorm_kernel<<<1, 256, 0, stream_>>>(
                    d_h4_a_ + static_cast<size_t>(src_m) * kHcMult * kHiddenSize,
                    d_pre_mix_a_ + static_cast<size_t>(src_m) * kHcMult,
                    fnw.data, fnw.dtype,
                    d_x_norm_ + static_cast<size_t>(i) * kHiddenSize,
                    1, kHiddenSize, kRmsNormEps);
            }
        } else {
            rt_mhc_pre_mix_rmsnorm_kernel<<<M_head, 256, 0, stream_>>>(
                d_h4_a_ + static_cast<size_t>(m_head_start) * kHcMult * kHiddenSize,
                d_pre_mix_a_ + static_cast<size_t>(m_head_start) * kHcMult,
                fnw.data, fnw.dtype, d_x_norm_, M_head, kHiddenSize, kRmsNormEps);
        }

        const int V_local = hw.rows;
        const int vocab_off = weights_->head_vocab_offset();
        const bool skip_target_sample_eager =
            (out != nullptr && out->keep_full_logits && out->skip_target_sample);

        // Prepare sampling parameters per row in [m_head_start, m_head_start + M_head) or head_rows[]
        if (!skip_target_sample_eager) {
            for (int i = 0; i < M_head; ++i) {
                const int m = use_slice_tails ? head_rows[static_cast<size_t>(i)] : (m_head_start + i);
                h_fwd_spos_[i] = static_cast<uint64_t>(positions[m]);
                h_fwd_seeds_[i] = sample_params ? sample_params[m].seed : 0ULL;
                h_fwd_temps_[i] = sample_params ? sample_params[m].temperature : 0.0f;
            }
            if (!check_cuda(cudaMemcpyAsync(d_sample_seeds_, h_fwd_seeds_, static_cast<size_t>(M_head) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D seeds", err_out) ||
                !check_cuda(cudaMemcpyAsync(d_sample_pos_, h_fwd_spos_, static_cast<size_t>(M_head) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D spos", err_out) ||
                !check_cuda(cudaMemcpyAsync(d_sample_temps_, h_fwd_temps_, static_cast<size_t>(M_head) * sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D temps", err_out)) {
                return false;
            }
        }

        const bool use_cert_int8 =
            (env_batch_invariant_exact() == 0 || env_cert_int8_in_binv()) &&
            weights_->has_cert_int8_head() &&
            hw.dtype == ds41::pack::DTYPE_BF16 &&
            weights_->cert_int8_head().vocab_local == V_local &&
            V_local <= cert_head_rows_ &&
            M_head <= 64 &&
            !(out && (out->h_local_logits_out != nullptr || out->keep_full_logits));

        const bool use_pb_cert_eager =
            pb_cert_ready_ &&
            (out != nullptr && out->keep_full_logits && out->skip_target_sample &&
             !out->disable_pb_cert && out->h_local_logits_out == nullptr) &&
            !last_only_head && !slice_tails_head &&
            (M_head <= ds41::pb_cert::kMaxSupportedM) &&
            (M_head <= logits_buf_rows_) &&
            (hw.dtype == ds41::pack::DTYPE_BF16) &&
            (V_local == pb_cert_head_.layout.V_local);

        if (use_cert_int8) {
            const auto& ch = weights_->cert_int8_head();
            const bool use_lo4_ref = env_cert_split_nibble_lo4_refine();
            if (op_prof_) cudaEventRecord(prof_ev0_, stream_);
            launch_rt_cert_int8_lmhead_pass1(
                d_x_norm_, ch, d_cert_x_norms_,
                d_sample_seeds_, d_sample_pos_, d_sample_temps_,
                d_cert_coarse_, d_cert_best_lb_, d_cert_seed_v_, d_cert_n_surv_,
                M_head, V_local, kHiddenSize, vocab_off, stream_, false, use_lo4_ref);
            if (op_prof_) {
                cudaEventRecord(prof_ev1_, stream_);
                cudaEventSynchronize(prof_ev1_);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, prof_ev0_, prof_ev1_);
                op_prof_->lm_head_gemm_ms += static_cast<double>(ms);
                cudaEventRecord(prof_ev0_, stream_);
            }
            launch_rt_cert_int8_lmhead_rescore(
                d_x_norm_, static_cast<const __nv_bfloat16*>(hw.data), ch, d_cert_x_norms_,
                d_cert_seed_v_, d_sample_seeds_, d_sample_pos_, d_sample_temps_,
                d_cert_coarse_, d_cert_best_lb_, d_cert_surv_ids_, d_cert_n_surv_,
                d_arg_scores_, d_arg_ids_, M_head, V_local, kHiddenSize, vocab_off, stream_,
                false, use_lo4_ref);
            if (op_prof_) {
                cudaEventRecord(prof_ev1_, stream_);
                cudaEventSynchronize(prof_ev1_);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, prof_ev0_, prof_ev1_);
                op_prof_->lm_head_argmax_ms += static_cast<double>(ms);
            }
        } else if (use_pb_cert_eager) {
            if (op_prof_) cudaEventRecord(prof_ev0_, stream_);
            ds41::pb_cert::cuda::launch_pb_cert_prepare_x(
                d_x_norm_, pb_cert_head_,
                d_pbc_x_out_, d_pbc_x_rem_,
                d_pbc_x_rem_norm_, d_pbc_x_full_norm_,
                d_pbc_max_ub_ord_, d_pbc_n_active_, d_pbc_row_tie_taken_, d_pbc_exact_bitmap_,
                M_head, stream_);
            ds41::pb_cert::cuda::launch_pb_cert_int8_o64_gemv(
                d_pbc_x_out_, d_pbc_x_rem_, pb_cert_head_,
                d_pbc_x_rem_norm_, d_pbc_x_full_norm_,
                d_logits_local_, d_pbc_max_ub_ord_,
                M_head, stream_, (env_batch_invariant_exact() > 0) && hfd_enabled());
            pb_cert_zhat_active_ = true;
            pb_cert_zhat_M_ = M_head;
            if (op_prof_) {
                cudaEventRecord(prof_ev1_, stream_);
                cudaEventSynchronize(prof_ev1_);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, prof_ev0_, prof_ev1_);
                op_prof_->lm_head_gemm_ms += static_cast<double>(ms);
            }
        } else {
            for (int m0 = 0; m0 < M_head; m0 += logits_buf_rows_) {
                const int mc = std::min(logits_buf_rows_, M_head - m0);
                if (op_prof_) cudaEventRecord(prof_ev0_, stream_);
                launch_linear_dense<false, 0>(
                    d_x_norm_ + static_cast<size_t>(m0) * kHiddenSize,
                    hw.data, hw.dtype, d_logits_local_, mc, V_local, kHiddenSize, 1.0f, nullptr, stream_);
                if (op_prof_) {
                    cudaEventRecord(prof_ev1_, stream_);
                    cudaEventSynchronize(prof_ev1_);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, prof_ev0_, prof_ev1_);
                    op_prof_->lm_head_gemm_ms += static_cast<double>(ms);
                    cudaEventRecord(prof_ev0_, stream_);
                }

                if (!skip_target_sample_eager) {
                    rt_lm_head_local_argmax_kernel<<<mc, 256, 0, stream_>>>(
                        d_logits_local_, d_sample_seeds_ + m0, d_sample_pos_ + m0, d_sample_temps_ + m0,
                        d_arg_scores_ + m0, d_arg_ids_ + m0, mc, V_local, vocab_off);
                    if (op_prof_) {
                        cudaEventRecord(prof_ev1_, stream_);
                        cudaEventSynchronize(prof_ev1_);
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, prof_ev0_, prof_ev1_);
                        op_prof_->lm_head_argmax_ms += static_cast<double>(ms);
                    }
                }

                if (out && out->h_local_logits_out != nullptr && m0 < out->h_local_logits_rows) {
                    const int copy_r = std::min(mc, out->h_local_logits_rows - m0);
                    if (!check_cuda(cudaMemcpyAsync(
                            out->h_local_logits_out + static_cast<size_t>(m0) * V_local,
                            d_logits_local_,
                            static_cast<size_t>(copy_r) * V_local * sizeof(float),
                            cudaMemcpyDeviceToHost, stream_), "D2H local logits", err_out)) {
                        return false;
                    }
                }
            }
        }

        if (aux_stream_used_ && s_aux_ != nullptr) {
            cudaEventRecord(ev_aux_idle_, s_aux_);
            cudaStreamWaitEvent(stream_, ev_aux_idle_, 0);
            aux_stream_used_ = false;
        }
        const bool tetris_eager_decode_ok = (!sp_active && !ced_force_prefill && !ced_active);
        if (skip_target_sample_eager) {
            if (!sync_forward(tetris_eager_decode_ok, "sync forward_tokens")) {
                return false;
            }
            if (tetris_eager_decode_ok && tetris_step_tap_mask != 0u) {
                tetris_last_m_ = M;
                tetris_last_tap_mask_ = tetris_step_tap_mask;
            }
            if (comm_.check_fault && !comm_.check_fault()) {
                if (err_out) *err_out = "TP4 comm/ring fault detected after forward_tokens sync";
                return false;
            }
            if (out) out->sampled.clear();
            return true;
        }
        // A terminal prompt needs just one candidate. Use the same
        // rank-ordered byte gather as decode, then reproduce both host
        // hypercube comparisons after the existing sync. M>=16 ensures
        // room for four candidates in the pinned max_M staging buffer.
        const bool ring_prompt = last_only && M >= 16 && M <= 128 && prompt_total_len &&
            weights_->world_size() == kWorldSize && comm_.allgather_decode_bytes &&
            comm_.allgather_decode_bytes_graph_capturable && env_graph_ring_argmax();
        const bool packed = M_head <= kDecodeGraphMaxM;
        std::vector<double> h_scores;
        std::vector<int32_t> h_ids;
        if (packed) {
            // ring_prompt reduces before the host sees the candidate, so fold the slot's state
            // fault in here. The other paths fold it in on the host after the sync below.
            rt_lm_head_pack_arg_cands_kernel<<<(M_head + 31) / 32, 32, 0, stream_>>>(
                d_arg_scores_, d_arg_ids_, d_lm_arg_local_, M_head,
                ring_prompt ? h_fault_sink_->slot_fault + slot_ids[M - 1] : nullptr,
                ring_prompt ? slot_cleared_seq_[slot_ids[M - 1]] : 0u);
            if (ring_prompt && !comm_.allgather_decode_bytes(
                    d_lm_arg_local_, d_lm_arg_gather_, sizeof(DistributedArgmaxCandidate), stream_)) {
                if (err_out) *err_out = "TP4 prompt argmax gather failed";
                return false;
            }
            if (!check_cuda(cudaMemcpyAsync(h_lm_arg_out_, ring_prompt ? d_lm_arg_gather_ : d_lm_arg_local_,
                    (ring_prompt ? kWorldSize : M_head) * sizeof(DistributedArgmaxCandidate),
                    cudaMemcpyDeviceToHost, stream_), "D2H eager candidates", err_out)) return false;
        } else {
            h_scores.resize(M_head);
            h_ids.resize(M_head);
            if (!check_cuda(cudaMemcpyAsync(h_scores.data(), d_arg_scores_, M_head * sizeof(double),
                    cudaMemcpyDeviceToHost, stream_), "D2H arg_scores", err_out) ||
                !check_cuda(cudaMemcpyAsync(h_ids.data(), d_arg_ids_, M_head * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream_), "D2H arg_ids", err_out)) return false;
        }
        if (!sync_forward(tetris_eager_decode_ok, "sync forward_tokens")) return false;
        if (tetris_eager_decode_ok && tetris_step_tap_mask != 0u) {
            tetris_last_m_ = M;
            tetris_last_tap_mask_ = tetris_step_tap_mask;
        }
        if (comm_.check_fault && !comm_.check_fault()) {
            if (err_out) *err_out = "TP4 comm/ring fault detected after forward_tokens sync";
            return false;
        }

        auto* cands = h_lm_arg_out_;
        if (ring_prompt) {
            cands[0] = p36a::prompt_winner(cands, weights_->rank());
        } else if (!packed) {
            for (int i = 0; i < M_head; ++i) cands[i] = {h_scores[i], h_ids[i], 0};
        }
        if (!ring_prompt) {
            for (int i = 0; i < M_head; ++i) {
                const int m = use_slice_tails ? head_rows[static_cast<size_t>(i)] : (m_head_start + i);
                if (slot_state_faulted(slot_ids[m])) cands[i].score = ds41::numeric_guard::fault_score();
            }
        }

        // Distributed Top-1 / Philox4x32 Gumbel-Max argmax reduction across 4 ranks (16 B/token!)
        if (weights_->world_size() > 1 && !ring_prompt) {
            const uint32_t seq = comm_seq_++;
            if (!comm_.allreduce_argmax) {
                if (err_out) *err_out = "TP4 world_size > 1 requires comm_.allreduce_argmax (use make_roce_comm_hooks)";
                return false;
            }
            if (!comm_.allreduce_argmax(cands, M_head, seq)) {
                if (err_out) *err_out = "TP4 allreduce_argmax callback failed";
                return false;
            }
        }

        if (out) {
            if (last_only) {
                out->sampled.clear();
                out->sampled.resize(static_cast<size_t>(M));
                out->sampled[static_cast<size_t>(M - 1)].token_id = cands[0].token_id;
                out->sampled[static_cast<size_t>(M - 1)].best_score = cands[0].score;
            } else if (use_slice_tails) {
                out->sampled.clear();
                out->sampled.resize(static_cast<size_t>(M));
                for (int i = 0; i < M_head; ++i) {
                    const size_t dst = static_cast<size_t>(head_rows[static_cast<size_t>(i)]);
                    out->sampled[dst].token_id = cands[static_cast<size_t>(i)].token_id;
                    out->sampled[dst].best_score = cands[static_cast<size_t>(i)].score;
                }
            } else {
                out->sampled.resize(static_cast<size_t>(M_head));
                for (int i = 0; i < M_head; ++i) {
                    out->sampled[i].token_id = cands[i].token_id;
                    out->sampled[i].best_score = cands[i].score;
                }
            }
        }
        return true;
    }

    if (aux_stream_used_ && s_aux_ != nullptr) {
        cudaEventRecord(ev_aux_idle_, s_aux_);
        cudaStreamWaitEvent(stream_, ev_aux_idle_, 0);
        aux_stream_used_ = false;
    }
    if (!sync_forward(!sp_active && !ced_force_prefill && !ced_active, "sync forward_tokens", false)) {
        return false;
    }
    if (comm_.check_fault && !comm_.check_fault()) {
        if (err_out) *err_out = "TP4 comm/ring fault detected after forward_tokens no-head sync";
        return false;
    }
    return true;
}

