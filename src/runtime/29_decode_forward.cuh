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
    if (c1_moe_pdl_redasync_fatal_) {
        if (err_out) *err_out = "C1 MoE PDL red.async runtime poisoned after unrecoverable dispatch failure";
        return false;
    }
    if (nvme_offload_active_ && nvme_offload_is_faulted()) {
        if (err_out) *err_out = "NVMe offload runtime faulted (fail-closed)";
        return false;
    }
    if (mhc_recovery_fatal_) {
        if (err_out) *err_out = "Fatal mHC side-stream/wave recovery state: runtime must be re-initialized";
        return false;
    }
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
    l2pf_head_span_ = run_epilogue && do_head ? lm_head_first_span(M, keep_full_logits) : l2pf_windows::Span{};

    auto rejoin_aux_stream = [&](const char* ctx) noexcept -> bool {
        const bool ok = rejoin_aux_stream_checked(err_out, ctx);
        if (comm_.join_l2_post) comm_.join_l2_post(stream_);
        return ok;
    };

    if (run_embed_init) {
        topk_phys_resolved_src_ = -1;
        cqsp64_phys_resolved_src_ = -1;
        EmbedSource src{}; // forward_tokens staged the rows if embed.weight is offloaded
        if (!embed_source(d_token_ids_, M, src, err_out)) return false;
        rt_embed_mhc_init_kernel<<<dim3((kHiddenSize + 255) / 256, M), 256, 0, stream_>>>(
            src.ids, src.data, src.dtype, d_h4_a_, d_pre_mix_a_, M, kHiddenSize, src.rows,
            d_comp_topk_n_, d_cand_count_);
    }

    // Note: At L=0->1 and L=13->14, `is_engram_layer(L + 1)` is true so `next_lw` is ALWAYS
    // nullptr and `attn_carry` is guaranteed `{false, false}` at every segment entry (L0, L1, L14)!
    ds41::mhc_behind_ar::MhcLayerCarryState attn_carry = ds41::mhc_behind_ar::MhcLayerCarryState::none();
    // DS41_GLP_FUSED: set when Layer L-1 already applied its GLP fold and wrote Layer L's
    // Attention pre-mix/RMSNorm/MXFP8 input (always false when the flag is off or GLP inactive).
    bool glp_fused_prev = false;
    bool prev_tap_captured = false;
    for (int L = seg_start; L < seg_end; ++L) {
        stamp_decode(p36a::offset(L, p36a::AttnMhc));
        if (!prev_tap_captured) {
            for (int ti = 0; ti < dspark_num_taps_; ++ti) {
                if (dspark_tap_layers_[ti] == L) {
                    rt_capture_mhc_mean_tap_kernel<<<dim3((kHiddenSize + 255) / 256, M), 256, 0, stream_>>>(
                        d_h4_a_, d_tap_slot_dst_,
                        d_batch_taps_, d_slot_taps_,
                        M, dspark_max_tap_rows_, dspark_num_taps_, ti, kHiddenSize);
                }
            }
        }
        prev_tap_captured = false;
        const bool glp_breaks_fusion =
            glp_post_layer_active(L) ||
            (L + 1 < seg_end && glp_hc_fold_layer_active(L));
        const LayerWeights* next_lw =
            (!glp_breaks_fusion && L + 1 < seg_end && weights_->has_layer(L + 1) && !is_engram_layer(L + 1))
                ? &weights_->layer(L + 1)
                : nullptr;
        bool next_tap_captured = false;
        int next_tap_idx = -1;
        int next_tap_count = 0;
        if (next_lw != nullptr && (d_batch_taps_ != nullptr || d_slot_taps_ != nullptr)) {
            for (int ti = 0; ti < dspark_num_taps_; ++ti) {
                if (dspark_tap_layers_[ti] == L + 1) {
                    next_tap_idx = ti;
                    ++next_tap_count;
                }
            }
        }
        struct NextLayerTapScope {
            ds41::mhc_behind_ar::FusedMhcTapTarget& slot;
            ~NextLayerTapScope() noexcept { slot = {}; }
        } next_layer_tap_scope{next_layer_tap_target_};
        if (next_tap_count == 1 && next_tap_idx >= 0) {
            next_layer_tap_target_ = {
                d_tap_slot_dst_, d_batch_taps_, d_slot_taps_,
                dspark_max_tap_rows_, dspark_num_taps_, next_tap_idx, &next_tap_captured
            };
        }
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
            (void)rejoin_aux_stream("run_decode_graph_segment layer error aux join");
            return false;
        }
        stamp_decode(p36a::offset(L, p36a::LayerEnd));
        attn_carry = next_carry;
        glp_fused_prev = glp_fused_next;
        prev_tap_captured = next_tap_captured;
    }

    if (run_epilogue) {
        stamp_decode(p36a::Head);
        const bool lmhead_pdl = ds41::pdl_epilogue::lmhead_pdl_enabled_for_m(M, lmhead_pdl_enabled_);
        if (lmhead_pdl) {
            const cudaError_t st = ds41::pdl_epilogue::launch_pdl_kernel<true>(
                dim3((kHiddenSize + 255) / 256, M), dim3(256), 0, stream_,
                rt_capture_last_hidden_kernel<true>,
                d_h4_a_, d_pre_mix_a_, d_tap_slot_dst_,
                d_batch_last_hidden_, d_slot_last_hidden_,
                M, dspark_max_tap_rows_, kHiddenSize);
            if (!check_cuda(st, "rt_capture_last_hidden_kernel (PDL)", err_out)) {
                (void)rejoin_aux_stream("run_decode_graph_segment capture_hidden error aux join");
                return false;
            }
        } else {
            rt_capture_last_hidden_kernel<false><<<dim3((kHiddenSize + 255) / 256, M), 256, 0, stream_>>>(
                d_h4_a_, d_pre_mix_a_, d_tap_slot_dst_,
                d_batch_last_hidden_, d_slot_last_hidden_,
                M, dspark_max_tap_rows_, kHiddenSize);
        }

        if (do_head) {
            const auto& fnw = weights_->final_norm();
            const auto& hw  = weights_->head_weight();
            if (lmhead_pdl) {
                const cudaError_t st = ds41::pdl_epilogue::launch_pdl_kernel<true>(
                    dim3(M), dim3(256), 0, stream_,
                    rt_mhc_pre_mix_rmsnorm_kernel<true>,
                    d_h4_a_, d_pre_mix_a_, fnw.data, fnw.dtype, d_x_norm_, M, kHiddenSize, kRmsNormEps,
                    static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr),
                    static_cast<__nv_bfloat16*>(nullptr));
                if (!check_cuda(st, "rt_mhc_pre_mix_rmsnorm_kernel (PDL)", err_out)) {
                    (void)rejoin_aux_stream("run_decode_graph_segment final_norm error aux join");
                    return false;
                }
            } else {
                rt_mhc_pre_mix_rmsnorm_kernel<false><<<M, 256, 0, stream_>>>(
                    d_h4_a_, d_pre_mix_a_, fnw.data, fnw.dtype, d_x_norm_, M, kHiddenSize, kRmsNormEps);
            }

            const int V_local = hw.rows;
            const int vocab_off = weights_->head_vocab_offset();
            const auto head_path = lm_head_path(M, keep_full_logits);
            const bool use_g16 = head_path == ds41::lmhead_g16::HeadPath::kG16;
            const bool use_cert_int8 = head_path == ds41::lmhead_g16::HeadPath::kInt8;

            if (use_g16) {
                // The ring argmax below runs for the same rows on all ranks, so the threshold exchange may too.
                const bool exchange = use_ring_argmax && static_cast<bool>(comm_.allgather_decode_bytes);
                if (!run_lmhead_g16(M, exchange, err_out)) {
                    (void)rejoin_aux_stream("run_decode_graph_segment g16 head error aux join");
                    return false;
                }
            } else if (use_cert_int8) {
                const auto& ch = *target_int8_head();
                const bool use_lo4_ref = env_cert_split_nibble_lo4_refine();
                if (!check_cuda(launch_rt_cert_int8_lmhead_pass1(
                        d_x_norm_, ch, d_cert_x_norms_,
                        d_sample_seeds_, d_sample_pos_, d_sample_temps_,
                        d_cert_coarse_, d_cert_best_lb_, d_cert_seed_v_, d_cert_n_surv_,
                        M, V_local, kHiddenSize, vocab_off, stream_, false, use_lo4_ref,
                        cert_int8_wide_fused_, nullptr, lmhead_pdl_enabled_),
                        "launch_rt_cert_int8_lmhead_pass1", err_out)) {
                    (void)rejoin_aux_stream("run_decode_graph_segment cert_pass1 error aux join");
                    return false;
                }
                if (!check_cuda(launch_rt_cert_int8_lmhead_rescore(
                        d_x_norm_, static_cast<const __nv_bfloat16*>(hw.data), ch, d_cert_x_norms_,
                        d_cert_seed_v_, d_sample_seeds_, d_sample_pos_, d_sample_temps_,
                        d_cert_coarse_, d_cert_best_lb_, d_cert_surv_ids_, d_cert_n_surv_,
                        d_arg_scores_, d_arg_ids_, M, V_local, kHiddenSize, vocab_off, stream_,
                        false, use_lo4_ref, 0, cert_int8_wide_fused_, lmhead_pdl_enabled_),
                        "launch_rt_cert_int8_lmhead_rescore", err_out)) {
                    (void)rejoin_aux_stream("run_decode_graph_segment cert_rescore error aux join");
                    return false;
                }
            } else if (use_pb_cert_stage1 && pb_cert_ready_ &&
                       hw.dtype == ds41::pack::DTYPE_BF16 &&
                       V_local == pb_cert_head_.layout.V_local &&
                       M <= ds41::pb_cert::kMaxSupportedM) {
                // PB-Cert-BV Stage 1 (100% CUDA-Graph capturable! 165 MiB Block-32 INT8 + Outlier-64 BF16)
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
                    if (!check_cuda(launch_linear_dense<false, 0>(
                                        d_x_norm_ + static_cast<size_t>(m0) * kHiddenSize,
                                        hw.data, hw.dtype, d_logits_local_, mc, V_local, kHiddenSize, 1.0f, nullptr, stream_),
                                    "run_decode_graph_segment lm_head dense linear", err_out)) {
                        (void)rejoin_aux_stream("run_decode_graph_segment lm_head error aux join");
                        return false;
                    }
                    if (do_local_argmax) {
                        rt_lm_head_local_argmax_kernel<<<mc, 256, 0, stream_>>>(
                            d_logits_local_, d_sample_seeds_ + m0, d_sample_pos_ + m0, d_sample_temps_ + m0,
                            d_arg_scores_ + m0, d_arg_ids_ + m0, mc, V_local, vocab_off, d_x_norm_ + static_cast<size_t>(m0) * kHiddenSize);
                        if (!check_cuda(cudaPeekAtLastError(), "run_decode_graph_segment lm_head argmax", err_out)) {
                            (void)rejoin_aux_stream("run_decode_graph_segment argmax error aux join");
                            return false;
                        }
                    }
                }
            }
            // Target 2: In-graph TP4 Direct-MR Ring Argmax (eliminates host 2-hop legacy-QP
            // hypercube_allreduce_argmax + 2 pageable D2H copies on every decode step, 0-ULP exact!)
            const bool did_local_argmax =
                use_g16 || use_cert_int8 ||
                (!(use_pb_cert_stage1 && pb_cert_ready_ && hw.dtype == ds41::pack::DTYPE_BF16 &&
                   V_local == pb_cert_head_.layout.V_local && M <= ds41::pb_cert::kMaxSupportedM) &&
                 !(keep_full_logits && skip_target_sample));
            if (use_ring_argmax && did_local_argmax &&
                d_lm_arg_local_ != nullptr && d_lm_arg_gather_ != nullptr &&
                comm_.allgather_decode_bytes) {
                const int blk_m = (M + 31) / 32;
                const uint32_t* const f_slot = fault_slot_arr();
                const uint32_t* const f_pos  = fault_slot_pos_arr();
                const uint32_t* const f_clr  = fault_slot_cleared_arr();
                const bool wide_fault        = (h_fault_sink_ext_ != nullptr);
                if (lmhead_pdl) {
                    const cudaError_t st = wide_fault
                        ? ds41::pdl_epilogue::launch_pdl_kernel<true>(
                              dim3(blk_m), dim3(32), 0, stream_,
                              rt_lm_head_pack_arg_cands_kernel<true, kMaxSlots>,
                              d_arg_scores_, d_arg_ids_, d_lm_arg_local_, M,
                              static_cast<const uint32_t*>(nullptr), 0u,
                              f_slot, f_pos, f_clr,
                              static_cast<const int32_t*>(d_slot_ids_),
                              static_cast<const int32_t*>(d_positions_))
                        : ds41::pdl_epilogue::launch_pdl_kernel<true>(
                              dim3(blk_m), dim3(32), 0, stream_,
                              rt_lm_head_pack_arg_cands_kernel<true>,
                              d_arg_scores_, d_arg_ids_, d_lm_arg_local_, M,
                              static_cast<const uint32_t*>(nullptr), 0u,
                              f_slot, f_pos, f_clr,
                              static_cast<const int32_t*>(d_slot_ids_),
                              static_cast<const int32_t*>(d_positions_));
                    if (!check_cuda(st, "rt_lm_head_pack_arg_cands_kernel (PDL)", err_out)) {
                        (void)rejoin_aux_stream("run_decode_graph_segment pack_cands error aux join");
                        return false;
                    }
                } else {
                    if (wide_fault) {
                        rt_lm_head_pack_arg_cands_kernel<false, kMaxSlots><<<blk_m, 32, 0, stream_>>>(
                            d_arg_scores_, d_arg_ids_, d_lm_arg_local_, M,
                            nullptr, 0u, f_slot, f_pos, f_clr, d_slot_ids_, d_positions_);
                    } else {
                        rt_lm_head_pack_arg_cands_kernel<false><<<blk_m, 32, 0, stream_>>>(
                            d_arg_scores_, d_arg_ids_, d_lm_arg_local_, M,
                            nullptr, 0u, f_slot, f_pos, f_clr, d_slot_ids_, d_positions_);
                    }
                    if (!check_cuda(cudaPeekAtLastError(), "rt_lm_head_pack_arg_cands_kernel", err_out)) {
                        (void)rejoin_aux_stream("run_decode_graph_segment pack_cands error aux join");
                        return false;
                    }
                }
                if (!comm_.allgather_decode_bytes(
                        d_lm_arg_local_, d_lm_arg_gather_,
                        static_cast<size_t>(M) * sizeof(DistributedArgmaxCandidate), stream_)) {
                    if (err_out) *err_out = "TP4 allgather_decode_bytes failed during Segment-C argmax";
                    (void)rejoin_aux_stream("run_decode_graph_segment argmax error aux join");
                    return false;
                }
                ds41::comm::ring_dispatch_world(weights_->world_size(), [&](auto w) {
                    rt_lm_head_reduce4_argmax_kernel<decltype(w)::value><<<blk_m, 32, 0, stream_>>>(
                        d_lm_arg_gather_, d_lm_arg_local_, M);
                });
            } else if (did_local_argmax && d_lm_arg_local_ != nullptr && M <= kDecodeGraphMaxM) {
                const int blk_m = (M + 31) / 32;
                const uint32_t* const f_slot = fault_slot_arr();
                const uint32_t* const f_pos  = fault_slot_pos_arr();
                const uint32_t* const f_clr  = fault_slot_cleared_arr();
                if (h_fault_sink_ext_ != nullptr) {
                    rt_lm_head_pack_arg_cands_kernel<false, kMaxSlots><<<blk_m, 32, 0, stream_>>>(
                        d_arg_scores_, d_arg_ids_, d_lm_arg_local_, M,
                        nullptr, 0u, f_slot, f_pos, f_clr, d_slot_ids_, d_positions_);
                } else {
                    rt_lm_head_pack_arg_cands_kernel<<<blk_m, 32, 0, stream_>>>(
                        d_arg_scores_, d_arg_ids_, d_lm_arg_local_, M,
                        nullptr, 0u, f_slot, f_pos, f_clr, d_slot_ids_, d_positions_);
                }
            }
        }
        stamp_decode(p36a::Head + 1);
    }

    if (!rejoin_aux_stream("run_decode_graph_segment aux join")) {
        return false;
    }
    if (run_epilogue && tp2_rotate_idle_ && M <= 5 && !tp2_drain_idle(err_out)) return false;
    return check_cuda(cudaGetLastError(), "run_decode_graph_segment", err_out);
}

l2pf_windows::Span Ds41Tp4Runtime::lm_head_first_span(int M, bool needs_all_logits) const {
    if (!l2pf_windows::w1_tail(M) && !l2pf_windows::gap_on(gap_l2pf_, l2pf_windows::kGapExperts, M)) return {};
    using ds41::lmhead_g16::HeadPath;
    const int V_local = weights_->head_weight().rows;
    switch (lm_head_path(M, needs_all_logits)) {
        case HeadPath::kG16: {
            constexpr size_t tile = ds41::lmhead_g16::kTileBytes;
            const auto& planes = weights_->lmhead_g16();
            return l2pf_windows::span_head({planes.coarse, static_cast<size_t>(planes.vocab_local / 8) * tile},
                                           tile, l2pf_windows::kHeadHintBytes);
        }
        case HeadPath::kInt8: {
            size_t row = 0u;
            const void* plane = rt_cert_int8_pass1_plane(*target_int8_head(), M, V_local, kHiddenSize, row);
            return l2pf_windows::span_head({plane, static_cast<size_t>(V_local) * row}, row, l2pf_windows::kHeadHintBytes);
        }
        default: return {};
    }
}

// The pass of the 4-bit head for the rows m0 to m0 + rows - 1.
template <class Pass>
void Ds41Tp4Runtime::bind_lmhead_g16(Pass& p, int m0, int rows) const {
    p.head       = static_cast<const __nv_bfloat16*>(weights_->head_weight().data);
    p.planes     = weights_->lmhead_g16();
    p.ranks      = weights_->world_size(); // the exchange fills one row of thresholds per rank, the merge reads as many
    p.x_norms    = d_cert_x_norms_;
    p.best_lb    = d_cert_best_lb_;
    p.seed_v     = d_cert_seed_v_;
    p.n_surv     = d_cert_n_surv_;
    p.sms        = sm_count_;
    p.scan_warps = lmhead_g16_warps_;
    p.wire       = d_g16_thresholds_;
    p.gathered   = d_g16_thresholds_ + lmhead_g16_max_rows_;
    p.stream     = stream_;
    p.x          = d_x_norm_ + static_cast<size_t>(m0) * kHiddenSize;
    p.seeds      = d_sample_seeds_ + m0;
    p.pos        = d_sample_pos_ + m0;
    p.temps      = d_sample_temps_ + m0;
    p.out_s      = d_arg_scores_ + m0;
    p.out_id     = d_arg_ids_ + m0;
    p.bind_scratch(d_cert_coarse_, d_cert_surv_ids_, rows);
}

bool Ds41Tp4Runtime::run_lmhead_g16(int M, bool exchange, std::string* err_out) {
    // One part up to DS41_LMHEAD_G16_MAX_M rows. More only with DS41_DECODE_M192_FAST bit 64: the parts run
    // one after another in the stream and share the scratch, and every rank exchanges once per part.
    const int part = ds41::m192_fast::head_part_rows(M, lmhead_g16_max_rows_);
    for (int m0 = 0; m0 < M; m0 += part) {
        const int rows = std::min(part, M - m0);
        g16rt::Pass p;
        bind_lmhead_g16(p, m0, rows);
        bool ring_ok = true;
        const cudaError_t st = exchange
            ? g16rt::launch(p, rows, 1, [&](const float* own, float* gathered, size_t bytes) {
                  ring_ok = comm_.allgather_decode_bytes(own, gathered, bytes, stream_);
                  return ring_ok;
              })
            : g16rt::launch(p, rows, 1, nullptr);
        if (!ring_ok) {
            if (err_out) *err_out = "allgather_decode_bytes failed during g16 LM head threshold exchange";
            return false;
        }
        if (!check_cuda(st, "g16 LM head", err_out)) return false;
    }
    return true;
}

// Behind the pass, outside of its graph: the best tokens of the rows that rank 0 asked for (DS41_FILTER_PASS_LIST), on rank 0. The
// question travels with the rows and the head path is the same everywhere, so every rank takes part or none.
bool Ds41Tp4Runtime::queue_token_lists(const ds41::SampleParams* sample_params, int M, std::string* err_out) {
    using namespace ds41::token_list;
    static_assert(kMaxRows == ds41::lmhead_g16::kMaxWideRows && sizeof(uint64_t) * 8u == kMaxRows);
    uint64_t wanted_rows = 0u;
    for (int m = 0; m < std::min(M, kMaxRows); ++m) wanted_rows |= static_cast<uint64_t>(wanted(sample_params[m])) << m;
    if (wanted_rows == 0u) return true;
    const int W = weights_->world_size(), n = __builtin_popcountll(wanted_rows);
    const size_t bytes = static_cast<size_t>(n) * sizeof(List);
    g16rt::Pass p;
    bind_lmhead_g16(p, 0, M);
    List* own = d_masked_->lists, *all = W > 1 ? own + kMaxRows : own;
    if (!check_cuda(g16rt::launch_lists(p, wanted_rows, d_lm_arg_local_, own), "token lists", err_out)) return false;
    if (W > 1 && !comm_.allgather_decode_bytes(own, all, bytes, stream_)) {
        if (err_out) *err_out = "allgather_decode_bytes failed for the token lists";
        return false;
    }
    if (weights_->rank() == 0 && !check_cuda(cudaMemcpyAsync(h_masked_->lists, all, static_cast<size_t>(W) * bytes,
                                                             cudaMemcpyDeviceToHost, stream_), "D2H token lists", err_out)) return false;
    lists_wanted_ = wanted_rows;
    return true;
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
    const uint32_t* const f_arr = fault_slot_arr();
    uint32_t* const logged_arr  = slot_logged_seq_ptr();
    const int cap               = fault_slot_cap();
    for (int i = 0; i < cap; ++i) {
        const uint32_t seq = __atomic_load_n(f_arr + i, __ATOMIC_ACQUIRE);
        if (seq == logged_arr[i]) continue;
        logged_arr[i] = seq;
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
    const size_t m = static_cast<size_t>(tp2_ws_owner_.lent ? std::min(tp2_ws_owner_.head_rows, cfg_.max_batch_tokens) : cfg_.max_batch_tokens);
    auto nan_fill = [&](void* p, size_t bytes) { if (p) (void)cudaMemsetAsync(p, 0xFF, bytes, stream_); };
    nan_fill(d_comp_latent_, m * kHeadDim * sizeof(__nv_bfloat16));
    nan_fill(d_comp_ckv_, m * kHeadDim * sizeof(float));
    nan_fill(d_comp_cscore_, m * kHeadDim * sizeof(float));
    if (latents_only) return;
    nan_fill(d_router_raw_, m * kNumRoutedExperts * sizeof(float));
    nan_fill(d_x_norm_, m * kHiddenSize * sizeof(__nv_bfloat16));
    nan_fill(d_cert_x_norms_, static_cast<size_t>(cert_int8_max_m_) * sizeof(float));
    nan_fill(d_logits_local_, static_cast<size_t>(logits_buf_rows_) * weights_->head_weight().rows * sizeof(float));
    nan_fill(d_arg_scores_, m * sizeof(double));
}
#endif

void Ds41Tp4Runtime::clear_slot_state_fault(int slot_id) noexcept {
    if (slot_id < 0 || slot_id >= fault_slot_cap()) return;
    tp2_run_key_.slot_changes_owner(slot_id);
    log_new_faults();
    router_guard::clear_slot_fault(h_fault_sink_, h_fault_sink_ext_, slot_cleared_seq_ptr(), slot_id, fault_seq_);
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
    const bool p32k_l20_handoff = p32k_handoff_l20_active_;
    p32k_handoff_l20_active_ = false;
    const bool tp2_lm_l20_handoff = tp2_lm_handoff_l20_active_;
    tp2_lm_handoff_l20_active_ = false;
    // DS41_L20_CKPT resume: replicated rows on entry to layer 20 are in d_h4_a_, their KV is written.
    const bool l20_frontier = l20_frontier_active_;
    l20_frontier_active_ = false;
    const bool from_l20 = p32k_l20_handoff || tp2_lm_l20_handoff || l20_frontier;
    L20CaptureScope l20_capture(this, /*keep_outer=*/(p32k_l20_handoff || tp2_lm_l20_handoff));
    // DS41_PREFIX_MICRO_CONT one-shot, consumed before any early error return so that it never reaches the next pass.
    const bool micro_forced_class = pending_force_prefill_class_;
    pending_force_prefill_class_ = false;
    lists_wanted_ = 0u; // those of the last pass
    struct ForcePrefillClassScope {
        bool& active;
        ~ForcePrefillClassScope() noexcept { active = false; }
    } force_prefill_class_scope{force_prefill_class_active_};
    force_prefill_class_active_ = micro_forced_class;
    if (!initialized_) {
        if (err_out) *err_out = "Ds41Tp4Runtime not initialized";
        return false;
    }
    if (comm_.wake_proxy) comm_.wake_proxy();
    if (c1_moe_pdl_redasync_fatal_) {
        if (err_out) *err_out = "C1 MoE PDL red.async runtime poisoned after unrecoverable dispatch failure";
        return false;
    }
    if (nvme_offload_active_ && nvme_offload_is_faulted()) {
        if (err_out) *err_out = "NVMe offload runtime faulted (fail-closed)";
        return false;
    }
    if (mhc_recovery_fatal_) {
        if (err_out) *err_out = "Fatal mHC side-stream/wave recovery state: runtime must be re-initialized";
        return false;
    }
    if (M <= 0 || M > cfg_.max_batch_tokens || !slot_ids || !positions || (!token_ids && !d_init_streams4)) {
        if (err_out) *err_out = "Invalid forward_tokens arguments";
        return false;
    }
    if (!prefill_slice_rows_ok(M, err_out)) return false;
    if (aux_stream_drain_failed_) {
        if (!rejoin_aux_stream_checked(err_out, "forward_tokens entry")) return false;
    }
    // A7: Join any in-flight async prompt-end checkpoint before target forward mutates
    // d_win_ring_ / d_carry_* / d_slot_taps_ / d_slot_last_hidden_.
    if (async_ckpt_faulted_ || async_ckpt_fsm_.active) {
        if (!finish_pending_async_checkpoint(err_out)) return false;
    }
    // Preflight lazy slice CUDA events before submitting any prefill GPU work or collective when
    // a nonzero slice plan is admitted. Zero allocations and zero host collectives on solo C=1.
    if (prefill_slice_cuts_ != nullptr && *prefill_slice_cuts_ != 0u && prefill_slice_yield_ &&
        !prefill_slice_events_ready()) {
        const bool ev_ok = ensure_prefill_slice_events(err_out);
        if (!cluster_all_ranks_ok(ev_ok, 1ULL)) {
            destroy_prefill_slice_events();
            if (err_out && err_out->empty()) {
                *err_out = "peer failed to allocate prefill slice CUDA events";
            }
            return false;
        }
    }
    if (teardown_quarantined()) {
        if (err_out) *err_out = "Runtime quarantined after lost GPU fence in forward_tokens";
        return false;
    }
    if (!tp2_finish_broken_pass(err_out)) return false;
    const int ws_rows = ds41::tp2_ws::claim_rows(M, sp_prefill_eligible_for_rows(M),
                                                 prefill_slice_cuts_ != nullptr && *prefill_slice_cuts_ != 0u);
    if (!tp2_ws_claim(ws_rows, err_out)) return false;
    const Tp2WsPass ws_pass(*this, ws_rows);
    // Slots that a group of prefills has given back are empty and can lower the limit of the split path. They fill up
    // again, and all ranks count them here, in the same state.
    if (tp2_split_decode_row_limit() < tp2_split_rows_with(ds41::tp2::kNumExperts)) {
        if (!tp2_quiesce_decode(err_out)) return false;
        tp2_proxy_.count_residents();
    }
    pb_cert_zhat_active_ = false;
    pb_cert_zhat_M_ = 0;

    // v0.7 Native Vision: zero-overhead fast path when --vision is OFF!
    ds41::vision::VisionInjectDesc active_vis{};
    ds41::vision::ChunkVisionPlan vis_plan{};
    struct VisionChunkScopeGuard {
        Ds41Tp4Runtime* rt = nullptr;
        bool drain_vis_plan = false;
        std::unique_ptr<uint32_t[]> fallback_rows;
        std::unique_ptr<uint32_t[]> fallback_eidx;
        std::unique_ptr<uint8_t[]>  fallback_mask;
        ~VisionChunkScopeGuard() noexcept {
            if (rt) {
                if (drain_vis_plan && rt->stream_) {
                    // Publish ring fault and close control sockets BEFORE blocking CUDA drain on
                    // genuine failures so any queued Direct-MR/ring GPU wait kernel exits immediately.
                    if (!rt->prefill_slice_abandoning_) {
                        if (rt->comm_.abort_transport) rt->comm_.abort_transport();
                        else if (rt->comm_.poison_ring) rt->comm_.poison_ring();
                    }
                    if (cudaStreamSynchronize(rt->stream_) != cudaSuccess) {
                        rt->mark_teardown_quarantined();
                        (void)fallback_rows.release();
                        (void)fallback_eidx.release();
                        (void)fallback_mask.release();
                    }
                }
                rt->vis_chunk_active_ = false;
            }
        }
    };
    struct ForwardStreamDrainGuard {
        Ds41Tp4Runtime* rt = nullptr;
        bool armed = false;
        ~ForwardStreamDrainGuard() noexcept {
            if (armed && rt) {
                if (!rt->prefill_slice_abandoning_) {
                    if (rt->comm_.abort_transport) rt->comm_.abort_transport();
                    else if (rt->comm_.poison_ring) rt->comm_.poison_ring();
                }
                for (cudaStream_t s : {rt->s_early_, rt->s_aux_, rt->s_promo_, rt->s_w2_, rt->comm_stream_, rt->s_mhc_, rt->stream_}) {
                    if (s != nullptr && cudaStreamSynchronize(s) != cudaSuccess) {
                        rt->mark_teardown_quarantined();
                    }
                }
            }
        }
    } fwd_dma_guard{this, false};
    VisionChunkScopeGuard vis_scope_guard{nullptr, false, {}, {}, {}};
    const bool pin_vis_plan = ds41::vision_roce::effective_local_vision_staging(
        ds41::vision_roce::env_vision_local_staging(weights_->world_size()),
        comm_.cluster_active, comm_.vision_roce_bcast_enabled, comm_.vision_roce_is_ring4);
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
        // Pre-allocate non-pinned fallback H2D staging BEFORE any forward metadata DMA is
        // submitted so std::bad_alloc cannot unwind past unguarded pinned forward transfers!
        if (vis_chunk_active_ && !vis_plan.row_image_mask.empty() && !pin_vis_plan) {
            const int K_vis_pre = static_cast<int>(vis_plan.chunk_rows.size());
            if (K_vis_pre > 0) {
                vis_scope_guard.fallback_rows = std::make_unique<uint32_t[]>(static_cast<size_t>(K_vis_pre));
                vis_scope_guard.fallback_eidx = std::make_unique<uint32_t[]>(static_cast<size_t>(K_vis_pre));
                std::memcpy(vis_scope_guard.fallback_rows.get(), vis_plan.chunk_rows.data(),
                            static_cast<size_t>(K_vis_pre) * sizeof(uint32_t));
                std::memcpy(vis_scope_guard.fallback_eidx.get(), vis_plan.embed_indices.data(),
                            static_cast<size_t>(K_vis_pre) * sizeof(uint32_t));
            }
            vis_scope_guard.fallback_mask = std::make_unique<uint8_t[]>(static_cast<size_t>(M));
            std::memcpy(vis_scope_guard.fallback_mask.get(), vis_plan.row_image_mask.data(),
                        static_cast<size_t>(M) * sizeof(uint8_t));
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
    TcDecodeGemvScopeGuard tc_gemv_guard(freeze_tc_decode_gemv(), tc_decode_gemv_, batch_invariant_exact_);
    InflightDsparkWinGuard inflight_win_guard{this, true};

    // Pass 16J/17H.5/17F.2: Flush any deferred post-prefill or verify DSpark SWA seed/commit before overwriting taps!
    if (has_pending_dspark_seed()) {
        if (!flush_pending_dspark_seed(err_out)) return false;
    }
    // Fail-closed: invalidate previously published batch row state before starting this pass;
    // publish the new pass's validity atomically alongside `dspark_last_batch_m_` only on success.
    invalidate_batch_row_state();

    const auto h_meta_t0 = std::chrono::steady_clock::now();

    const auto& fnw = weights_->final_norm();
    const auto& hw  = weights_->head_weight();
    const bool skip_head = (out && out->skip_lm_head);
    const bool do_head = cfg_.run_lm_head && !skip_head && fnw.valid() && hw.valid();
    const bool last_only_head =
        (out && out->lm_head_last_row_only && M > 1 &&
         (out->h_local_logits_out == nullptr || out->h_local_logits_rows == 1));
    const bool slice_tails_head =
        (out && out->lm_head_slice_tails_only && !last_only_head && M > 1 && !out->keep_full_logits &&
         (out->h_local_logits_out == nullptr || out->h_local_logits_slice_tails));
    const bool allow_compact_sp_gather = (out != nullptr) && out->allow_compact_sp_gather;
    const bool capture_seed_rows = (out != nullptr) && out->capture_dspark_seed_rows;
    const bool engine_owns_packed_dspark_seed = (out != nullptr) && out->engine_owns_packed_dspark_seed;
    if (allow_compact_sp_gather &&
        (out->h_streams4_bf16_out != nullptr ||
         out->h_final_hidden_bf16_out != nullptr ||
         (out->h_local_logits_out != nullptr && !out->h_local_logits_slice_tails))) {
        if (err_out) *err_out = "allow_compact_sp_gather is incompatible with dense diagnostic captures";
        return false;
    }
    ds41::packed_sp::BatchRowValidity pass_validity{};
    pass_validity.reset_dense(M);

    // (#5B): Zero-host inline `win_prev` for contiguous single-slot non-graph batches.
    // Keeps CUDA-graph decode fast-path (M <= 96, non-prefill) on `d_batch_win_prev_` so captured graphs
    // stay position-independent across steps.
    bool contiguous_single_slot = (M > 1);
    for (int m = 1; m < M && contiguous_single_slot; ++m) {
        if (slot_ids[m] != slot_ids[0] || positions[m] != positions[0] + m) {
            contiguous_single_slot = false;
        }
    }
    if (micro_forced_class &&
        !(ds41::prefix_resume::force_prefill_rows_ok(M, positions[0], prompt_total_len) &&
          (M == 1 || contiguous_single_slot) && !d_init_streams4 && !vis_chunk_active_ &&
          (!do_head || M == 1 || last_only_head) && micro_cont_runtime_ready())) {
        if (err_out) *err_out = "forced prefill class: chunk or configuration does not qualify";
        return false;
    }
    // Prompt scoring (ds41_engine_prompt_logprobs) has no LM head and no prompt length. Up to
    // kDecodeGraphMaxM rows nothing else tells it from a decode pass, but its rows are a prompt: they
    // run the prefill kernels at every row count, like a scored prompt of more rows.
    const bool short_scoring =
        skip_head && prompt_total_len == 0u && M <= kDecodeGraphMaxM && (M == 1 || contiguous_single_slot);
    const bool is_prefill_for_win =
        (prompt_total_len > 0u) || last_only_head || slice_tails_head || short_scoring || (M > kDecodeGraphMaxM);
    // One kernel class for BINV=1 prefill, so a short prompt gets the same bits alone and in a batch:
    //   - up to 1,024 rows run the prefill kernels at every row count (`force_prefill_class`), for one
    //     slot or many. Decode-style kernels would switch with the row count of the batch;
    //   - from 640 rows on (sp_min_rows_from_env: 256 with three ranks or DS41_FORCE_PREFILL_FAST
    //     bit 16) the same kernels run sharded over the ranks (SP);
    //   - up to 2,048 rows, the largest batch of short prompts, KV is written in the sharded chunk's
    //     bytes and no projection reaches cuBLASLt.
    // Every input is in the forward command, so all ranks decide alike. Decode never qualifies: it has
    // no prompt length, an LM head for every row and at most kDecodeGraphMaxM rows. Vision
    // chunks and handed-over layer states always belong to one slot and keep their path, with one
    // exception: the Engram store decides on SP by the row count alone, so a vision chunk from that
    // limit to 1,024 rows runs SP too, on the prefill kernels like a larger vision chunk.
    const bool binv_prefill = is_prefill_for_win && env_batch_invariant_exact() > 0;
    const bool binv_batch_sized = binv_prefill && M <= ds41::kPrefillBatchMaxRows;
    const bool class_chunk = binv_batch_sized && !d_init_streams4 && !vis_chunk_active_;
    const bool vision_sp = binv_prefill && vis_chunk_active_ && sp_prefill_eligible_for_rows(M);
    const bool force_prefill_class = micro_forced_class || ((class_chunk || vision_sp) && M <= 1024);
    force_prefill_class_active_ = micro_forced_class || class_chunk;
    if (!from_l20 && pre_think_ckpt_enabled_ && token_ids != nullptr) {
        arm_pre_think_capture(slot_ids, token_ids, positions, M, prompt_total_len, out);
    }
    PrefillCublasLtBlockGuard cublaslt_block_guard(binv_batch_sized);
    log_new_faults();
    ++fault_seq_;
    if (h_fault_sink_ != nullptr) {
        __atomic_store_n(&h_fault_sink_->current_fault_seq, fault_seq_, __ATOMIC_RELEASE);
        ds41::arm64_dsb_sy();
    }
#ifdef DS41_TEST_POISON
    if (test_poison.on && !from_l20) poison_checked_buffers(/*latents_only=*/false);
#endif
    const bool cqsp64_might_run =
        sp_world_ok() && enc_cqsp64_enabled_ && env_enc_cqsp64() &&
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

    // Part 3: Pre-evaluate DecodeGraphGateInput so M <= kDecodeGraphMaxM decode steps
    // can pack ALL small H2D metadata arrays (slot_ids, positions, token_ids, tap_slot_dst,
    // comp_pair_even, comp_save_even, fork_meta, sample_seeds/pos/temps, batch_win_prev) into
    // ONE single pinned->device `cudaMemcpyAsync` on fixed CUDA-Graph-invariant addresses!
    DecodeGraphGateInput gin{};
    gin.max_m = cfg_.decode_max_m;
    gin.is_prefill            = (prompt_total_len > 0u) || last_only_head || slice_tails_head || short_scoring;
    struct ForwardPrefillScopeGuard {
        Ds41Tp4Runtime* rt;
        bool prev;
        ForwardPrefillScopeGuard(Ds41Tp4Runtime* r, bool is_prefill) noexcept
            : rt(r), prev(r->forward_is_prefill_) {
            rt->forward_is_prefill_ = is_prefill;
        }
        ~ForwardPrefillScopeGuard() noexcept {
            rt->forward_is_prefill_ = prev;
        }
    } forward_prefill_scope_guard{this, gin.is_prefill};
    if (engram_.stall_pass) engram_.stall_pass(slot_ids, M, gin.is_prefill);
    gin.M                     = M;
    gin.cuda_graph_enabled    = cuda_graph_enabled_; // init has applied DS41_TP2_CUDA_GRAPH
    if (nvme_offload_active_ && !gin.is_prefill) {
        ++tp2_step_id_;
        tp2_new_chat_.end();
        if (tp2_engram_in_wait_ && tp_policy_.sharded_engram && !tp2_router_pred_.by_misses && !is_prefill_for_win)
            tp2_step_decoded_ |= tp2_decode_split_eligible(M);
        if (tp2_router_pred_.by_misses && !is_prefill_for_win) { // the scoring of a long prompt is no decode pass
            const bool router = tp2_guess_switch_.next(tp2_ewma_.missing, tp2_ewma_.named, tp2_ewma_.missing_known);
            const bool split = tp2_decode_split_eligible(M); // else nobody guesses
            tp2_step_decoded_ |= split;
            const bool fits = split && M <= ds41::router_pred::kMaxRows; // its kernel takes no more rows
            tp2_router_guesses_ = router && fits;
            tp2_proxy_.use_history(!tp2_router_guesses_);
            tp2_guess_switch_.count(tp2_router_guesses_);
        }
    }
    // The second half of a 32K pair was counted with the pair.
    if (!tp2_lm_l20_handoff) {
        const bool last = (tp2_early_w13_rows_ || tp2_few_guesses_rows_ || tp2_seed_beside_rows_) && contiguous_single_slot &&
                          !from_l20 && !vis_chunk_active_ && !share_part_ && !prefill_slice_cuts_ && forward_is_prefill_ &&
                          static_cast<uint32_t>(positions[M - 1]) + 1u == prompt_total_len;
        tp2_begin_seed_chunk(slot_ids, positions, M, last);
    } else tp2_early_w13_chunk_ = tp2_few_guesses_chunk_ = tp2_seed_beside_chunk_ = false;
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

    // A part of a shared pass has its own buffers: a decode step between two of its layers writes the slab.
    const bool use_dec_meta_slab =
        (M <= kDecodeGraphMaxM) && !use_inline_win_prev && share_part_ == nullptr &&
        (d_dec_meta_slab_ != nullptr) && (h_dec_meta_slab_ != nullptr);
    // DS41_CSA2_SHARED_BIGM: the indexers of this step take their row groups from the slab.
    const int csa2_tiles = lctx_group_tiles(M, lctx_ws_max_m_);
    const bool csa2_grouped =
        use_dec_meta_slab && csa2_shared_decode(cfg_.csa2_shared_bigm, gin.is_prefill, M) &&
        env_longctx_opt() && env_longctx_shared_idx() &&
        (kv_pool_.d_idx_k_packed_pool() != nullptr) && (d_iq_packed_ != nullptr) &&
        csa2_tiles > 0 && csa2_tiles <= kLctxMaxTiles;
    // DS41_TP2_COLD_SHIELD. Which kernels get the pointer depends on M and the configuration alone, so a captured graph
    // fits every step. A pass that must not be cut finds zero rows behind it.
    const bool may_cut_rows =
        use_dec_meta_slab && cold_shield_cfg_.enabled && !gin.is_prefill && M > 1 &&
        M <= ds41::cold_shield::kMaxPassRows && tp2_decode_split_eligible(M);
    const ds41::cold_shield::Rows shield =
        may_cut_rows && out && out->cold_shield.valid(M) ? out->cold_shield : ds41::cold_shield::Rows{};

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
        DecodeMetaSlabScopeGuard(Ds41Tp4Runtime* r, bool enable, bool csa2_groups, bool may_cut) noexcept
            : rt(r), active(enable) {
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
                rt->d_csa2_groups_    = csa2_groups ? slab->csa2_groups : nullptr;
                rt->d_cold_shield_    = may_cut ? &slab->cold_shield : nullptr;
                rt->d_run_key_        = &slab->run_key;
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
                rt->d_csa2_groups_    = nullptr;
                rt->d_cold_shield_    = nullptr;
                rt->d_run_key_        = nullptr;
                active = false;
            }
        }
    };
    DecodeMetaSlabScopeGuard dec_meta_slab_guard{this, use_dec_meta_slab, csa2_grouped, may_cut_rows};

    // Ensure decode never inherits a persisting L2 reservation from a prior prefill,
    // pre-arm persisting L2 ONCE before the layer loop for qualifying prefill (never on decode,
    // including M = 129..192, and never inside per-layer W2!),
    // and cleanly release any persisting L2 reservation after prefill finishes & syncs!
    if ((!gin.is_prefill || M <= kDecodeGraphMaxM) && l2_persist_cur_bytes_ > 0u) {
        reset_w2_l2_pin_limit();
    }
    if (gin.is_prefill && M > 128 && l2_persist_max_bytes_ > 0u) {
        const char* sp_e = std::getenv("DS41_SP_PREFILL");
        const bool sp_on = (!sp_e || sp_e[0] == '\0' || std::atoi(sp_e) != 0);
        // Pre-arm once per qualifying prefill (reset to 0 by W2L2PinResetGuard after prefill sync
        // so decode is 100% untouched!).
        const auto pin_plan = ds41::prefill_p24a::plan_forward_w2_l2_pin(
            gin.is_prefill, M, kDecodeGraphMaxM, /*cur_pin_bytes=*/0u,
            l2_persist_max_bytes_, l2_policy_max_win_bytes_,
            env_prefill_w2_l2pin(), env_batch_invariant_exact() != 0,
            sp_world_ok() && sp_on,
            ds41::prefill_p24a::env_w2_p24a_enabled(),
            ds41::prefill_p24a::env_w2_p24a_l2pin_mb());
        if (pin_plan.prearm_bytes > 0u) {
            ensure_w2_l2_pin_limit(pin_plan.prearm_bytes);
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
        (moe_tetris_capture_enabled_ && !force_prefill_class && M >= 1 && M <= ds41::moe_tetris::kMaxTetrisM &&
         weights_->rank() == 0 && d_tetris_eids_ != nullptr && h_tetris_eids_ != nullptr)
            ? ds41::moe_tetris::compute_tap_mask(cfg_.start_layer, cfg_.end_layer)
            : 0u;
    const bool short_prompt_lpt = !force_prefill_class && p36a::prompt_lpt(M, env_batch_invariant_exact() > 0,
        contiguous_single_slot, last_only_head && do_head, prompt_total_len, positions[M - 1]) &&
        env_flag_default_on("DS41_TTFT_LPT");
    const bool short_prompt = !force_prefill_class && profile_experts_ && M > 1 && M <= kDecodeGraphMaxM &&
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
                            bool stage_seed = false, bool overlap_auto_seed = false) -> bool {
        // Back into the word it came from: the upload is ahead of it on this stream.
        if (shield.armed() && !check_cuda(cudaMemcpyAsync(
                &h_dec_meta_slab_->cold_shield.live, &d_dec_meta_slab_->cold_shield.live, sizeof(int32_t),
                cudaMemcpyDeviceToHost, stream_), "D2H live rows", err_out)) return false;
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
        } else if (overlap_auto_seed) {
            // A6 (DS41_SYNC_OVERLAP_AUTOSEED=1): Every output copy is queued; record ev_auto_seed_out_
            // BEFORE launching seed_dspark_window_from_taps_dev (using pinned slot/pos H2D) and wait
            // only on ev_auto_seed_out_ so sample return does not stall behind 64-row DSpark seeding.
            if (!check_cuda(cudaEventRecord(ev_auto_seed_out_, stream_), tag, err_out) ||
                !seed_dspark_window_from_taps_dev(d_batch_taps_, slot_ids, positions, M, err_out) ||
                !check_cuda(cudaEventSynchronize(ev_auto_seed_out_), tag, err_out)) return false;
        } else if (!sync_decode_output_stream(tag, err_out)) return false;
        if (nvme_offload_active_ && nvme_offload_is_faulted()) {
            if (comm_.ring_fault_host != nullptr) {
                ds41::tp2::latch_ring_fault(comm_.ring_fault_host);
            }
            if (comm_.poison_ring) comm_.poison_ring();
            if (err_out) *err_out = "NVMe offload fault latched during forward_tokens (fail-closed)";
            return false;
        }
        if (shield.armed()) {
            const int32_t live = h_dec_meta_slab_->cold_shield.live;
            if (live < 1 || live > shield.rows) {
                if (err_out) *err_out = "cold shield returned " + std::to_string(live) + " live rows";
                return false;
            }
            out->cold_shield.live = live;
        }
        if (stages) {
            const auto t = p36a::summarize(h_stage_stamps_, cfg_.start_layer, cfg_.end_layer);
            if (t.valid && cfg_.start_layer == 0 && cfg_.end_layer == kNumLayers) {
                auto gap_us = [&](int l) {
                    return (h_stage_stamps_[p36a::offset(l, p36a::AttnMhc)] -
                            h_stage_stamps_[p36a::offset(l - 1, p36a::LayerEnd)]) * 0.001;
                };
                const double g1 = gap_us(1), g14 = gap_us(14);
                std::fprintf(stderr, "[ds41_prof] rank=%d DECODE_GAPS M=%d segments=%d "
                             "L1_us=%.3f L14_us=%.3f total_us=%.3f\n",
                             weights_->rank(), M, graph_segments, g1, g14, g1 + g14);
            }
            const auto& d = dspark_profile_;
            const bool draft = with_draft && d.chunks;
            std::fprintf(stderr,
                "[ds41_prof] rank=%d DECODE_STAGE M=%d graph_segments=%d valid=%d unit=us "
                "attn_mhc=%.2f attn_qkv=%.2f attn_kv_idx_flash=%.2f attn_wo_ar=%.2f "
                "ffn_mhc=%.2f router_shared=%.2f routed_moe=%.2f moe_ar=%.2f lm_head=%.2f "
                "dspark_body=%.2f dspark_head=%.2f dspark_prep=%.2f dspark_rollout=%.2f "
                "dspark_attn=%.2f dspark_moe=%.2f dspark_ar=%.2f dspark_host_steps=%u dspark_vocab=%d\n",
                weights_->rank(), M, graph_segments, int(t.valid), t.us(p36a::AttnMhc), t.us(p36a::AttnQkv),
                t.us(p36a::AttnKvIdxFlash), t.us(p36a::AttnWoAr), t.us(p36a::FfnMhc),
                t.us(p36a::RouterShared), t.us(p36a::RoutedMoe), t.us(p36a::MoeAr),
                t.head_ns * 0.001, draft ? d.body_ms * 1000 : 0, draft ? d.head_ms * 1000 : 0,
                draft ? d.prep_ms * 1000 : 0, draft ? d.roll_ms * 1000 : 0,
                draft ? d.attn_ms * 1000 : 0, draft ? d.moe_ms * 1000 : 0,
                draft ? d.ar_ms * 1000 : 0, draft ? d.host_steps : 0u, draft ? last_draft_vocab_rows_ : 0);
            if (p38a::detail() && t.valid) {
                p38a::Trace trace;
                for (int l = cfg_.start_layer; l < cfg_.end_layer; ++l) trace.add(h_stage_stamps_, l);
                trace.print(weights_->rank(), M);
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
    //    - M <= kDecodeGraphMaxM (!use_inline_win_prev): ONE single batched pinned->device DMA (Part 3!)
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
        h_slab->cold_shield = shield;
        h_slab->run_key = tp2_router_pred_.learn
            ? tp2_run_key_.pass([&](int m) {
                  const int f = kv_pool_.find_fork_index_by_dst(slot_ids[m]);
                  return f >= 0 ? kv_pool_.fork_src_slot(f) : static_cast<int>(slot_ids[m]);
              }, positions, M, gin.is_prefill) : 0ULL;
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
        if (csa2_grouped &&
            pack_lctx_query_groups(slot_ids, M, lctx_ws_max_m_, h_slab->csa2_groups, kLctxMaxTiles, positions) != csa2_tiles) {
            if (err_out) *err_out = "CSA2 row groups do not match the indexer tiles";
            return false;
        }
        fill_win_prev_small(h_slab->batch_win_prev);
        const size_t slab_copy_bytes = ds41::p17g::decode_meta_slab_copy_bytes(M, /*include_win_prev=*/true);
        fwd_dma_guard.armed = true;
        if (!check_cuda(cudaMemcpyAsync(d_dec_meta_slab_, h_slab, slab_copy_bytes,
                                        cudaMemcpyHostToDevice, stream_),
                        "H2D decode_meta_slab", err_out)) {
            return false;
        }
    } else {
        std::memcpy(h_fwd_slot_ids_, slot_ids, meta_i32_bytes);
        std::memcpy(h_fwd_positions_, positions, meta_i32_bytes);
        fwd_dma_guard.armed = true;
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
                    // Flat slot-indexed CSR + O(1) LUT builder (replaces M > 96 std::unordered_map, -5 ms C16 TTFT!)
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
        if (!check_cuda(cudaStreamWaitEvent(stream_, ev_hfd_upd_done_, 0),
                        "wait HFD before forward_tokens", err_out)) {
            return false;
        }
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
    // Classify batch for official 128-token DSpark SWA KV cache auto-seeding (shared with
    // engine's compute_forward_auto_seeded_start_row so rank 0, workers, and runtime stay
    // in exact lockstep; suppresses cross-slot trailing-128 auto-seed when M > kSwaWindow).
    const int auto_seed_start_row = ds41::packed_sp::compute_auto_seed_start_row(
        has_dspark(), last_only_head, !do_head, prompt_total_len,
        slot_ids, positions, M, effective_dspark_win_kv(),
        kv_pool_.has_any_spec_snapshot(), kMaxSpecK, engine_owns_packed_dspark_seed);
    const bool auto_seed_dspark_win = (auto_seed_start_row < M);

    // =========================================================================
    // Single-Graph 40-Layer TP4 Decode Fast-Path (`DS41_CUDA_GRAPH=1`)
    //   Captures embed + all 40 layers (incl. GPU-polled Direct-4 RoCE ring!) +
    //   taps + last_hidden + LM head + local argmax in ONE cudaGraphExec_t!
    // =========================================================================
    {
        // P0-2: Decide Engram/KV prestaging purely from deterministic batch & cluster-agreed
        // properties (`should_prestage_decode`), NEVER conditioned on rank-local graph-cache health!
        if (want_prestage_decode) {
            const bool skip_drain_precheck =
                ((pipe_cmd && reused_draft) || auto_seed_overlapped_pending_) &&
                static_cast<bool>(comm_.check_queued_fault);
            const auto& precheck = skip_drain_precheck ? comm_.check_queued_fault : comm_.check_fault;
            auto_seed_overlapped_pending_ = false;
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
            //    Commit `slot_comp_len` only after every slot+source succeeds; roll back earlier allocations on OOM.
            static constexpr int kKvSrcLayers[4] = {2, 8, 14, 20};
            struct KvCapUndo { int slot; int src; int old_pages; int old_comp_len; int new_comp_len; };
            std::vector<KvCapUndo> kv_undos;
            kv_undos.reserve(static_cast<size_t>(M) * 4u);
            for (int lid : kKvSrcLayers) {
                if (lid < cfg_.start_layer || lid >= cfg_.end_layer || !weights_->has_layer(lid)) continue;
                const int ratio = compress_ratio_for_layer(lid);
                const int src_idx = kv_source_index_for_layer(lid);
                if (ratio <= 0 || src_idx < 0) continue;
                for (int m = 0; m < M; ++m) {
                    const int slot = slot_ids[m];
                    const int c_need = (positions[m] + 1) / ratio;
                    kv_pool_.csa2_certs().note_write(slot, src_idx, positions[m] / ratio);
                    if (c_need > 0) {
                        const int old_pages = kv_pool_.slot_page_count(slot, src_idx);
                        const int old_comp  = kv_pool_.slot_comp_len(slot, src_idx);
                        if (!kv_pool_.ensure_compressed_capacity(slot, src_idx, c_need, stream_)) {
                            for (auto it = kv_undos.rbegin(); it != kv_undos.rend(); ++it) {
                                kv_pool_.rollback_compressed_capacity(it->slot, it->src, it->old_pages, it->old_comp_len, stream_);
                            }
                            if (err_out) *err_out = "Ds41KvPool compressed page pool exhausted";
                            return false;
                        }
                        if (kv_pool_.slot_page_count(slot, src_idx) != old_pages || c_need > old_comp) {
                            kv_undos.push_back(KvCapUndo{slot, src_idx, old_pages, old_comp, c_need});
                        }
                    }
                }
            }
            for (const auto& u : kv_undos) {
                if (u.new_comp_len > kv_pool_.slot_comp_len(u.slot, u.src)) {
                    kv_pool_.set_slot_comp_len(u.slot, u.src, u.new_comp_len);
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

            if (!stage_embed_rows(token_ids, M, err_out)) return false; // before Segment A / graph launch

            // 4. Build exact 0-ULP base DecodeGraphKey covering every host branch inside M <= kDecodeGraphMaxM (192)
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
            const bool skip_idx = env_decode_short_idx_skip();
            const bool invariant = env_batch_invariant_exact() > 0;
            gkey_base.short_ctx = decode_graph_short_ctx(max_pos_batch, M, comm_.graph_fold_short, invariant,
                                                         lctx_on, kv_pool_.d_comp_kv_fp4_pool() != nullptr, skip_idx);
            if (comm_.graph_fold_short && max_pos_batch < 32 && !gkey_base.short_ctx) ++graph_folds_;
            gkey_base.has_spec_snapshot  = kv_pool_.staged_spec_active()
                ? 3u
                : (kv_pool_.has_active_fork() ? 2u : (kv_pool_.has_any_spec_snapshot() ? 1u : 0u));
            gkey_base.do_head            = do_head ? 1u : 0u;
            gkey_base.engram_mask        = 0u;
            gkey_base.kernel_flags       = static_cast<uint8_t>(
                (env_tc_decode_gemv() ? 1u : 0u) |
                (wide_sh_enabled_ ? 2u : 0u) |
                (env_l2pf() ? 4u : 0u) |
                (env_decode_fused() ? 8u : 0u) |
                (lctx_on ? 16u : 0u) |
                (invariant ? 32u : 0u) |
                ((max_pos_batch >= 16384) ? 64u : 0u) |
                ((lctx_on && min_pos_batch >= 16384) ? 128u : 0u));
            gkey_base.keep_full_logits   = keep_full_logits_graph_ok ? 1u : 0u;
            gkey_base.skip_target_sample = skip_target_sample_eff ? 1u : 0u;
            gkey_base.segment            = kDecodeGraphSegmentFull;
            const bool use_graph_ring_argmax =
                do_head && !skip_target_sample_eff &&
                (weights_->world_size() > 1) &&
                gpu_merge_comm_ready(weights_->world_size(), static_cast<bool>(comm_.allgather_decode_bytes),
                                     comm_.allgather_decode_bytes_graph_capturable) &&
                (d_lm_arg_local_ != nullptr) && (d_lm_arg_gather_ != nullptr) &&
                graph_ring_argmax_;
            gkey_base.short_idx_skip     = static_cast<uint8_t>(
                decode_short_idx_skip_mask(max_pos_batch, skip_idx) |
                (use_pb_cert_stage1_graph ? 0x04u : 0x00u) |
                (use_graph_ring_argmax ? 0x08u : 0x00u) |
                (static_cast<uint8_t>(ds41::p17g::parse_head_split_env()) << 4) |
                (lmhead_pdl_enabled_ ? 0x40u : 0x00u) |
                ((do_head && lm_head_path(M, keep_full_logits_graph_ok) == ds41::lmhead_g16::HeadPath::kG16) ? 0x80u : 0x00u));
            gkey_base.longctx_flags = lctx_on ? (env_longctx_shared_idx() ? 1u : 0u) |
                                                (env_longctx_cert_prune() ? 2u : 0u) : 0u;
            // Grouped tiles read the row layout from the slab: one graph per M for every split between slots.
            if (csa2_grouped) gkey_base.longctx_flags |= 4u;
            // Ratio-2 kv_search::launch_back eligibility bit (0 while (max_pos_batch + 1) / 2 <= 16384, i.e. pos <= 32768).
            if (lctx_on && !ds41::longctx::kv_search_back_fits(max_pos_batch, 2)) gkey_base.longctx_flags |= 8u;
            const DecodeSlotLayout slot_layout =
                decode_slot_layout(M, all_same_slot, lctx_on, csa2_grouped, gkey_base.short_idx_skip);
            gkey_base.all_same_slot      = slot_layout.one_slot;
            gkey_base.mixed_slots        = slot_layout.mixed_slots;
            gkey_base.glp_active         = glp_active() ? 1u : 0u;
            gkey_base.router_guesses     = tp2_router_guesses_ ? 1u : 0u;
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

            // P0-2 / Only consult graph cache when locally healthy & enabled;
            // when disabled or capture fails, still execute the exact same prestaged segment
            // `run_decode_graph_segment(...)` eagerly so all 4 ranks stay in lockstep!
            // On TP=2 NVMe offload, only decode-split-eligible M values are CUDA-Graph safe
            // (larger M falls back to the eager host-sync prefill cold-bank sweep).
            const bool allow_graph_cache =
                DecodeGraphGate::should_attempt(gin) &&
                (!nvme_offload_active_ || tp2_decode_split_eligible(M));
            // A graph replay skips the host code of the MoE sublayer and a capture must not wait on host events, so the
            // staging slabs have to be idle before either.
            if (!drain_tp2_pf_prestream(err_out)) return false;
            decode_graphs_.advance_capture_step();
            if (do_head) prepare_lm_head(M, keep_full_logits_graph_ok); // may allocate: not inside a capture
            auto exec_decode_segment = [&](uint8_t segment, uint8_t cur_engram_bits) -> bool {
                const DecodeGraphKey skey = make_decode_graph_segment_key(gkey_base, segment, cur_engram_bits);
                cudaGraphExec_t exec = nullptr;
                bool launched_graph = false;
                const uint32_t saved_seg_comm_seq = comm_seq_;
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
                            comm_seq_ = saved_seg_comm_seq;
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
                                    decode_graphs_.insert(skey, new_exec);
                                    if (!check_cuda(cudaGraphLaunch(new_exec, stream_), "cudaGraphLaunch new decode", err_out)) {
                                        return false;
                                    }
                                    launched_graph = true;
                                } else {
                                    (void)cudaGetLastError();
                                    decode_graphs_.record_capture_failure(skey);
                                    std::fprintf(stderr,
                                        "[ds41_tp4] rank=%d CUDA Graph instantiate failed for M=%d seg=%u (%s); falling back to prestaged eager\n",
                                        weights_->rank(), M, static_cast<unsigned>(segment), cudaGetErrorString(inst_err));
                                }
                            } else {
                                if (graph != nullptr) (void)cudaGraphDestroy(graph);
                                (void)cudaGetLastError();
                                decode_graphs_.record_capture_failure(skey);
                                cudaStreamCaptureStatus main_cap = cudaStreamCaptureStatusNone;
                                cudaStreamCaptureStatus aux_cap  = cudaStreamCaptureStatusNone;
                                cudaStreamCaptureStatus mhc_cap  = cudaStreamCaptureStatusNone;
                                cudaStreamCaptureStatus w2_cap   = cudaStreamCaptureStatusNone;
                                cudaStreamCaptureStatus promo_cap = cudaStreamCaptureStatusNone;
                                const cudaError_t main_cap_err = cudaStreamIsCapturing(stream_, &main_cap);
                                const cudaError_t aux_cap_err  = (s_aux_ != nullptr)
                                    ? cudaStreamIsCapturing(s_aux_, &aux_cap)
                                    : cudaSuccess;
                                const cudaError_t mhc_cap_err  = (s_mhc_ != nullptr)
                                    ? cudaStreamIsCapturing(s_mhc_, &mhc_cap)
                                    : cudaSuccess;
                                const cudaError_t w2_cap_err   = (s_w2_ != nullptr)
                                    ? cudaStreamIsCapturing(s_w2_, &w2_cap)
                                    : cudaSuccess;
                                const cudaError_t promo_cap_err = (s_promo_ != nullptr)
                                    ? cudaStreamIsCapturing(s_promo_, &promo_cap)
                                    : cudaSuccess;
                                if (main_cap_err != cudaSuccess || main_cap != cudaStreamCaptureStatusNone ||
                                    aux_cap_err  != cudaSuccess || aux_cap  != cudaStreamCaptureStatusNone ||
                                    mhc_cap_err  != cudaSuccess || mhc_cap  != cudaStreamCaptureStatusNone ||
                                    w2_cap_err   != cudaSuccess || w2_cap   != cudaStreamCaptureStatusNone ||
                                    promo_cap_err != cudaSuccess || promo_cap != cudaStreamCaptureStatusNone) {
                                    // Fail closed: do not clear aux_stream_used_ or retry eagerly if
                                    // any stream is still capturing (or capture query failed).
                                    std::string msg = "CUDA Graph capture teardown left stream in capture state";
                                    if (!cap_err.empty()) { msg += " (body="; msg += cap_err; msg += ")"; }
                                    if (err_out) *err_out = msg;
                                    std::fprintf(stderr,
                                        "[ds41_tp4] rank=%d %s (end=%s, main_cap=%d/%s, aux_cap=%d/%s, mhc_cap=%d/%s, w2_cap=%d/%s, promo_cap=%d/%s)\n",
                                        weights_->rank(), msg.c_str(), cudaGetErrorString(cap_end),
                                        static_cast<int>(main_cap), cudaGetErrorString(main_cap_err),
                                        static_cast<int>(aux_cap), cudaGetErrorString(aux_cap_err),
                                        static_cast<int>(mhc_cap), cudaGetErrorString(mhc_cap_err),
                                        static_cast<int>(w2_cap), cudaGetErrorString(w2_cap_err),
                                        static_cast<int>(promo_cap), cudaGetErrorString(promo_cap_err));
                                    return false;
                                }
                                if (c1_moe_pdl_redasync_fatal_ || mhc_recovery_fatal_) {
                                    decode_graphs_.invalidate_all();
                                    std::fprintf(stderr,
                                        "[ds41_tp4] rank=%d fatal capture recovery failure for M=%d seg=%u (end=%s, body=%s)\n",
                                        weights_->rank(), M, static_cast<unsigned>(segment),
                                        cudaGetErrorString(cap_end), cap_err.c_str());
                                    if (err_out) {
                                        *err_out = c1_moe_pdl_redasync_fatal_
                                            ? "C1 MoE PDL red.async runtime poisoned during graph capture"
                                            : "Fatal mHC side-stream/wave recovery state during graph capture";
                                    }
                                    return false;
                                }
                                if (aux_stream_used_ || aux_stream_drain_failed_ || tp2_promo_open_) {
                                    // All streams exited capture; join/drain s_aux_ and s_promo_ before clearing
                                    // the flag and retrying eagerly.
                                    if (!rejoin_aux_stream_checked(err_out, "capture fallback aux join")) {
                                        return false;
                                    }
                                }
                                std::fprintf(stderr,
                                    "[ds41_tp4] rank=%d CUDA Graph capture failed for M=%d seg=%u (end=%s, body=%s); falling back to prestaged eager\n",
                                    weights_->rank(), M, static_cast<unsigned>(segment), cudaGetErrorString(cap_end), cap_err.c_str());
                            }
                        } else {
                            (void)cudaGetLastError();
                            decode_graphs_.record_capture_failure(skey);
                        }
                    }
                }
                if (d_stage_stamps_ && launched_graph) ++graph_segments;
                dense_graph_ran(); // also after a capture that failed
                if (!launched_graph) {
                    decode_graphs_.record_eager_fallback();
                    const bool seg_ok = run_decode_graph_segment(
                        slot_ids, token_ids, positions, M, segment, do_head, err_out,
                        keep_full_logits_graph_ok, skip_target_sample_eff, use_pb_cert_stage1_graph,
                        use_graph_ring_argmax);
                    comm_seq_ = saved_seg_comm_seq;
                    if (!seg_ok) {
                        return false;
                    }
                }
                return true;
            };

            // 5. 3-Segment Overlapped Engram Decode CUDA Graph (`DS41_GRAPH_ENGRAM_SPLIT=1`)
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

            uint8_t engram_bits = 0u;
            tp2_pass_open_ = tp2_promo_in_wait_ != 0 || (tp2_rotate_idle_ && M <= 5); // closed behind the last segment, a return before that leaves it open
            if (use_engram_split) {
                prestaged_engram_mask_ = 0x80u;
                stop_early_prefetch(); // draft -> verify seam: layer 0 starts now
                // DS41_TP2_ENGRAM_IN_WAIT: the projections start when a layer waits for the drive. A step with too many rows for
                // that path never does.
                const bool l14_early = early_l14_active(M, use_engram_split);
                const int  in_wait   = l14_early && nvme_offload_takes_decode_split(M, /*sp_active=*/false, force_prefill_class_active_)
                                       && tp2_engram_in_wait_ && ds41::early_work::wait_for_l14(
                                           weights_->world_size(), out != nullptr && out->lone_request && all_same_slot, tp2_ewma_.missing)
                                           ? tp2_engram_in_wait_ : 0;
                const uint32_t before = in_wait ? static_cast<uint32_t>(tp2_doorbell_host_->load_req_seq_acquire()) : 0u; // the last pass is over
                // Both layers' rows then come on the side stream, behind all that is queued so far.
                const bool l1_early = in_wait == 2 && d_engram_kv_l1_ != nullptr && cfg_.start_layer == 0; // layer 0 is the one that waits
                const auto fork_early = [&] {
                    return check_cuda(cudaEventRecord(ev_early_fork_, stream_), "early Engram fork", err_out) &&
                           check_cuda(cudaStreamWaitEvent(s_early_, ev_early_fork_, 0), "early Engram wait", err_out);
                };
                if (l1_early && !fork_early()) return false;
                if (!exec_decode_segment(kDecodeGraphSegmentA, /*cur_engram_bits=*/0u)) {
                    return false;
                }
                // Runs from the end of layer 0 until the layer 1 rows are here.
                if (!l1_early && !start_l1_gap_prefetch(err_out)) return false;

                // Fetch L1 Engram on CPU while GPU runs Segment A (`embed + L0`)!
                // P1-2: Only ABSENT leaves bit 0 clear; ERROR immediately aborts fail-closed!
                const EngramFetchStatus est1 =
                    engram_.fetch_rows(l1_lid, slot_ids, token_ids, positions, M, d_engram_rows_,
                                       l1_early ? s_early_ : stream_);
                if (!apply_engram_prestage_status(engram_bits, 0, est1)) {
                    if (err_out) {
                        *err_out = "Engram fetch failed during decode split-graph staging on layer " +
                                   std::to_string(l1_lid);
                    }
                    return false;
                }
                stop_early_prefetch();
                // The rows' H2D and dequantisation use one staging buffer for both layers, so the side
                // stream may only start layer 14's after layer 1's, queued on `stream_` just now.
                if (l14_early && !l1_early && !fork_early()) return false;
                if (l1_early && (engram_bits & 1u)) {
                    wait_for_opened_layer(before, [](uint32_t, uint32_t) { return true; });
                    if (!run_engram_l1_early(M, err_out)) return false;
                    engram_bits |= 0x20u;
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
                    if (err_out) {
                        *err_out = "Engram fetch failed during decode split-graph staging on layer " +
                                   std::to_string(l14_lid);
                    }
                    return false;
                }
                if (l14_early && (engram_bits & 2u)) {
                    if (!run_engram_l14_early(M, in_wait != 0, before, err_out)) {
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
            tp2_pass_open_ = false; // its last layer has finished the copies
            // A batch with more rows than the split path takes ran as a prefill sweep, so its reads end here as they do in the
            // forward below. No read is open after any other batch.
            if (!finish_tp2_prefill_reads(err_out)) return false;
            if (do_head && !skip_target_sample_eff && sample_params && M <= lmhead_g16_max_rows_ &&
                (weights_->world_size() <= 1 || use_graph_ring_argmax) && // then the winners on the GPU are those of all ranks
                lm_head_path(M, keep_full_logits_graph_ok) == ds41::lmhead_g16::HeadPath::kG16 &&
                !queue_token_lists(sample_params, M, err_out)) return false;

            for (int m = 0; m < M; ++m) {
                sync_dspark_slot_state(slot_ids[m]);
                if (positions[m] + 1 > kv_pool_.slot_seq_len(slot_ids[m])) {
                    kv_pool_.set_slot_seq_len(slot_ids[m], positions[m] + 1);
                }
            }
            kv_pool_.disarm_completed_resume_redirects(); // DS41_PREFIX_RESUME (no-op unless armed)
            const bool will_auto_seed =
                auto_seed_dspark_win && M <= std::min(dspark_max_tap_rows_, kSwaWindow);
            const bool overlap_auto_seed =
                do_head && !skip_target_sample_eff &&
                ds41::sync_opt::should_overlap_auto_seed(
                    a6_overlap_autoseed_enabled_,
                    will_auto_seed,
                    M,
                    std::min(dspark_max_tap_rows_, kSwaWindow),
                    do_head,
                    skip_target_sample_eff,
                    /*queue_c1=*/false,
                    /*stage_seed=*/false,
                    (ev_auto_seed_out_ != nullptr && h_dspark_seed_slot_ != nullptr &&
                     h_dspark_seed_pos_ != nullptr && ev_dspark_seed_h2d_done_ != nullptr),
                    weights_->world_size(),
                    comm_.ring_decode_ag_enabled,
                    comm_.decode_direct_mr_enabled,
                    static_cast<bool>(comm_.check_queued_fault));
            if (will_auto_seed && !overlap_auto_seed) {
                if (!seed_dspark_window_from_taps_dev(d_batch_taps_, slot_ids, positions, M, err_out)) {
                    return false;
                }
            }

            if (do_head && !skip_target_sample_eff) {
                // Target 2: ONE single pinned D2H of packed 16B DistributedArgmaxCandidate!
                // When use_graph_ring_argmax==true, 4-rank argmax reduction ALREADY ran inside Segment C
                // via Direct-MR GPU Ring -> ZERO host hypercube_allreduce_argmax round-trip!
                // Piggyback 3 KiB MoE-TETRIS router top-6 D2H BEFORE the existing stream sync!
                const bool queue_c1 = pipe_cmd && pipe && sample_params && out && !auto_seed_dspark_win &&
                    (use_graph_ring_argmax || !tp_policy_.uses_rdma) &&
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
                    early_mask_, M, has_dspark() && effective_dspark_win_kv() && cfg_.end_layer == kNumLayers,
                    auto_seed_dspark_win, queue_c1, dspark_max_tap_rows_);
                if (!sync_forward(true, "sync forward_tokens graph", true, queue_c1, stage_seed, overlap_auto_seed)) return false;
                if (overlap_auto_seed) {
                    auto_seed_overlapped_pending_ = true;
                }
                if (tetris_step_tap_mask != 0u) {
                    tetris_last_m_ = M;
                    tetris_last_tap_mask_ = tetris_step_tap_mask;
                }
                // P0-4: Mandatory host ring/comm fault check AFTER forward sync
                // (including CUDA Graph replay!) BEFORE issuing host argmax or accepting outputs!
                // Decode of the NVMe offload that runs without a captured graph records its ring operations every
                // step, so check_fault would wait here for the seed behind the outputs. The next forward drains it.
                // The exchange of the token lists behind a graph is recorded, too.
                const bool seed_behind = stage_seed && (nvme_offload_active_ || lists_wanted_ != 0u) && static_cast<bool>(comm_.check_queued_fault);
                const auto& check = (queue_c1 || overlap_auto_seed || seed_behind) ? comm_.check_queued_fault : comm_.check_fault;
                if (check && !check()) {
                    if (err_out) *err_out = "TP4 comm/ring fault detected after forward_tokens graph sync";
                    return false;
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
                    inflight_win_guard.retire_synced();
                    fwd_dma_guard.armed = false;
                    publish_batch_row_state(M, pass_validity);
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
                if (overlap_auto_seed) {
                    inflight_win_guard.disarm();
                } else {
                    inflight_win_guard.retire_synced();
                }
                fwd_dma_guard.armed = false;
                publish_batch_row_state(M, pass_validity);
                return true;
            }
            if (!sync_forward(true, "sync forward_tokens graph")) {
                return false;
            }
            if (tetris_step_tap_mask != 0u) {
                tetris_last_m_ = M;
                tetris_last_tap_mask_ = tetris_step_tap_mask;
            }
            if (comm_.check_fault && !comm_.check_fault()) {
                if (err_out) *err_out = "TP4 comm/ring fault detected after forward_tokens graph no-head sync";
                return false;
            }
            if (do_head && skip_target_sample_eff) {
                pb_cert_zhat_active_ = use_pb_cert_stage1_graph;
                pb_cert_zhat_M_ = use_pb_cert_stage1_graph ? M : 0;
                if (out) out->sampled.clear();
            }
            inflight_win_guard.retire_synced();
            fwd_dma_guard.armed = false;
            publish_batch_row_state(M, pass_validity);
            return true;
        }
    }

    // Pre-compute CED / SP / Ping-Pong decisions BEFORE embed so t=0 Grace-CPU
    // Engram L1/L14 prefetch starts immediately before L0 with exact Ping-Pong A/B rank layout!
    auto_seed_overlapped_pending_ = false;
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
    const int ced_tail_mask = ds41::ced_tail::mask_from_env(weights_->world_size(), share_part_ != nullptr);
    const bool single_slot_contig = (M == 1) || contiguous_single_slot;
    const bool ced_active =
        ced_env_on &&
        (prompt_total_len > 0u) &&
        single_slot_contig &&
        (cfg_.start_layer <= 20) &&
        (cfg_.end_layer == kNumLayers) &&
        // last_only_head needs M > 1; the head row of a forced one-row chunk is the last row too.
        (!do_head || last_only_head || (force_prefill_class && M == 1)) &&
        (positions[M - 1] < static_cast<int32_t>(prompt_total_len));
    // The prefill class forces the prefill kernels at every row count. Without it (vision chunks and
    // scoring tails under BINV=1, everything under BINV=0) they start above 1,024 rows (BINV=1, the
    // bound of lctx_flash_binv) or 128 rows (BINV=0).
    const int ced_prefill_floor = (env_batch_invariant_exact() > 0) ? 1024 : 128;
    const bool ced_force_prefill = ced_active && ced_exact_trim && (M > ced_prefill_floor || force_prefill_class);

    // Sequence-Parallel Residual Prefill (DS41_SP_PREFILL=1 default, M >= DS41_SP_MIN_M [default 640]!)
    const bool sp_env_on = []() noexcept -> bool {
        const char* e = std::getenv("DS41_SP_PREFILL");
        if (!e || e[0] == '\0') return true;
        return std::atoi(e) != 0;
    }();
    // Under BINV=1, chunks too small for SP run the same prefill kernels on every rank
    // (force_prefill_class), so one prompt (M=60) and a batch (M=420 or M=1,800) get equal bits.
    namespace c4 = ds41::cyclic4_ced;
    // DS41_SHORT_PREFILL: every term is the same on all ranks.
    const int short_mask = short_prefill_mask_ ? c4::short_pass(
        short_prefill_mask_, M, binv_prefill && !vis_chunk_active_ && !d_init_streams4,
        ced_active && ced_exact_trim && positions[M - 1] + 1 == static_cast<int>(prompt_total_len),
        !from_l20 && !share_part_ && !prefill_slice_cuts_ && !kv_pool_.has_active_fork()) : 0;
    // Below this limit the Engram store gives every rank all rows, also to a chunk that is split.
    const int store_min = ds41::prefix_resume::sp_min_rows_from_env(env_batch_invariant_exact() > 0, sp_ranks());
    const int sp_min_m = (short_mask & c4::kSplit256) && store_min == ds41::prefix_resume::kSpMinRows
                             ? ds41::force_prefill_fast::kSp256MinRows : store_min;
    // Three ranks take the cyclic tail only where their block tail runs the same attention: split up to L35, with
    // the forced prefill kernels, and without a fork, whose rows cannot use CQSP-64 there. Every other chunk
    // keeps the block tail, so the switch changes no bit.
    const bool ced_cyclic4_env = ced_cyclic4_on() &&
        (sp_ranks() != 3 ||
         (ced_force_prefill && !kv_pool_.has_active_fork() &&
          ds41::cyclic4_ced::cyclic3_chunk_ok(M, static_cast<int>(prompt_total_len) - positions[M - 1] - 1, sp_min_m)));
    const int sp_ced_cont_min_m = !ced_cyclic4_env ? env_sp_min_m()
        : sp_ranks() == 3 ? ds41::cyclic4_ced::kCyclic3MinRows
                          : std::min(env_sp_min_m(), ds41::cyclic4_ced::env_ced_c4_cont_min_m());
    // First layers at which a chunk that is still in blocks may change to cyclic rows. Three ranks change at an index
    // source only: the layers behind it need its top-k on cyclic rows for CQSP-64.
    const auto cyclic_entry_layer = [&](int L) noexcept { return sp_ranks() != 3 || is_index_source_layer(L); };
    const int ced_c4_exit_layer = ced_cyclic4_env ? ds41::cyclic4_ced::ced_c4_exit_layer(sp_ranks()) : 36;
    auto sp_eligible = [&](int m_cur) noexcept -> bool {
        return sp_env_on &&
               comm_.sp_prefill_enabled &&
               sp_world_ok() &&
               static_cast<bool>(comm_.reducescatter_f32_to_bf16) &&
               static_cast<bool>(comm_.allgather_bytes) &&
               (m_cur >= sp_min_m);
    };
    // a chunk that already runs Cyclic-4 SP stays in it below the entry threshold, down to
    // `sp_ced_cont_min_m` rows.
    auto sp_ced_continue_eligible = [&](int m_cur) noexcept -> bool {
        return sp_env_on &&
               comm_.sp_prefill_enabled &&
               sp_world_ok() &&
               static_cast<bool>(comm_.reducescatter_f32_to_bf16) &&
               static_cast<bool>(comm_.allgather_bytes) &&
               (m_cur >= sp_ced_cont_min_m);
    };
    bool sp_active = sp_eligible(M);
    bool sp_cyclic4 = false;

    // Pre-select Dual-Microbatch A/B Prefill Ping-Pong BEFORE t=0 Engram prefetch
    ds41::pingpong::ModeSelectionResult pp_sel{};
    ds41::prefill_dual_mb::Plan pp_reuse{};
    ds41::prefill_p16l::W2DirectMrCdfp16Plan pp_cdf{};
    int pp_end_layer = cfg_.start_layer;
    bool pp_will_run = false;
    ds41::prefill_swa_boundary::MicrobatchPlan pp_swa_plan_a{};
    ds41::prefill_swa_boundary::MicrobatchPlan pp_swa_plan_b{};
    pp_agreed_w2_plan_ = PrefillAgreedW2Plan{};
    const bool use_w2_p13e_ag = env_prefill_opt_enabled() && env_prefill_w2_p13e();
    const bool l2pin_hw_ok = (l2_persist_max_bytes_ > 0u) && (l2_policy_max_win_bytes_ > 0u);
    const bool sp_w2_overlap_env_ag = []() noexcept -> bool {
        const char* e = std::getenv("DS41_SP_W2_OVERLAP");
        if (!e || e[0] == '\0') return true;
        return std::atoi(e) != 0;
    }();
    auto compute_sb_w2_wire = [&]() noexcept -> uint64_t {
        const bool sb_use_l2pin =
            env_prefill_opt_enabled() && (env_batch_invariant_exact() == 0 || M > 1024) &&
            env_prefill_w2_l2pin() && env_prefill_w2_p13e() && (M >= 1024) && l2pin_hw_ok;
        const bool can_sb_dmr =
            (M >= 129) && sp_w2_overlap_env_ag && comm_.sp_w2_overlap_enabled &&
            (comm_stream_ != nullptr) && use_w2_p13e_ag &&
            !sb_use_l2pin &&
            ds41::prefill_p16b::env_w2_direct_mr_tx() &&
            comm_.w2_direct_mr_enabled && comm_.w2_direct_mr_ring_ds != nullptr &&
            static_cast<bool>(comm_.w2_direct_mr_reserve_tx) &&
            static_cast<bool>(comm_.w2_direct_mr_signal_tx) &&
            static_cast<bool>(comm_.w2_direct_mr_wait_reduce) &&
            d_moe_out_band_ != nullptr;
        auto sb_dmr_plan = can_sb_dmr
            ? ds41::prefill_p16b::plan_w2_direct_mr_bands(
                  M, kHiddenSize, comm_.w2_direct_mr_max_q_bytes, 0, 0,
                  ds41::prefill_p16b::env_w2_direct_mr_bands(), -1, sp_ranks())
            : ds41::prefill_p16b::W2DirectMrBandPlan{};
        // Width 768 uses the band plan only in a tiled pass. p13c has its own reduce-scatter.
        const int inter_sb = static_cast<int>(
            ds41::tp::moe_inter_range(weights_->rank(), weights_->world_size()).size());
        if (ds41::moe_w2::p13c_only(inter_sb, kHiddenSize) &&
            !ds41::moe_w2::tiled_pass(inter_sb, kHiddenSize, M, ds41::cyclic4_ced::env_prefill_moe_p13c_max_m(sp_ranks()),
                                      sb_dmr_plan.valid, tile_moe_ready_)) {
            sb_dmr_plan = {};
        }
        int sb_staged_bands = 4;
        if (const int w2_l2_budget_mib = env_w2_l2_budget_mib(); w2_l2_budget_mib > 0) {
            constexpr int kNTiles256 = kHiddenSize / 256;
            const size_t budget_bytes = static_cast<size_t>(w2_l2_budget_mib) * 1024u * 1024u;
            static constexpr int kCandBands[] = {4, 5, 10};
            sb_staged_bands = 10;
            for (int cb : kCandBands) {
                if ((kNTiles256 % cb) == 0) {
                    const int cols = (kNTiles256 / cb) * 256;
                    if (static_cast<size_t>(M) * static_cast<size_t>(cols) * sizeof(float) <= budget_bytes) {
                        sb_staged_bands = cb;
                        break;
                    }
                }
            }
            if ((kNTiles256 % sb_staged_bands) != 0) sb_staged_bands = 4;
        }
        uint64_t wire = ds41::prefill_swa_boundary::encode_single_batch_w2_wire(
            M, sp_w2_overlap_env_ag && comm_.sp_w2_overlap_enabled && (comm_stream_ != nullptr),
            sb_dmr_plan.valid, sb_dmr_plan.num_bands, static_cast<uint64_t>(sb_dmr_plan.q_elems),
            sb_staged_bands);
        // Width 768 CED layers (L20..L35) can enter tiled_pass() after trimming even when the full-chunk
        // band plan did not fit; mix tile_moe_ready_ unconditionally so asymmetric readiness fails closed.
        if (ds41::moe_w2::p13c_only(inter_sb, kHiddenSize) && tile_moe_ready_) {
            wire ^= 0x54494c4500000000ULL;
        }
        // A rank that sorts its rows and one that does not would add foreign rows, and the ring would not notice.
        if (tp2_one_w2_for(M) && tp2_groups_for(M)) wire ^= ds41::w2_group::agreement_tag();
        if (ds41::prefill_p24a::env_w2_decoupled_tx_unified()) {
            const int sb_dec_mode = ds41::prefill_p24a::env_w2_decoupled_tx_mode();
            const uint32_t sb_rslots = comm_.w2_direct_mr_ring_slots;
            const bool sb_dec_ok = ds41::prefill_p24a::can_use_w2_decoupled_tx_unified(
                true, sb_dec_mode, /*resw2=*/false,
                sb_dmr_plan.valid, sb_dmr_plan.num_bands, sb_dmr_plan.q_elems * sizeof(float),
                comm_.w2_direct_mr_pairwise_min_bytes,
                static_cast<bool>(comm_.w2_direct_mr_signal_tx_decoupled) &&
                    static_cast<bool>(comm_.w2_direct_mr_wait_reduce_band),
                sb_rslots);
            wire ^= (0x55444543ULL << 32) ^ (static_cast<uint64_t>(sb_dec_ok ? 1u : 0u) << 24) ^
                    (static_cast<uint64_t>(sb_dec_mode & 3) << 16) ^ static_cast<uint64_t>(sb_rslots & 0xFFu);
        }
        return wire;
    };
    if (sp_active && nvme_offload_active_ && tp_policy_.one_w2 && !agree_tp2_one_w2(err_out)) return false;
    if (from_l20) {
        if (p32k_l20_handoff) {
            pp_sel = p32k_handoff_pp_sel_;
            pp_end_layer = 20;
            pp_will_run = true;
        }
        if (sp_active && weights_->world_size() > 1) {
            const uint64_t sb_wire = compute_sb_w2_wire();
            const auto sb_agree = cluster_agree_prefill_transport(false, 0ULL, sb_wire, false, false);
            if (sb_agree.collective_failed) {
                if (err_out) *err_out = "Fatal cluster prefill transport agreement collective failure";
                return false;
            }
            if (sb_agree.transport_mismatch) {
                if (err_out) *err_out = "Fatal cluster prefill W2 transport/geometry disagreement across ranks";
                return false;
            }
        }
    } else if (sp_active && (weights_->world_size() > 1)) {
        const uint64_t sb_wire = compute_sb_w2_wire();
        const int inter_pp = static_cast<int>(
            ds41::tp::moe_inter_range(weights_->rank(), weights_->world_size()).size()); // 576, or 768 of three
        bool local_pp_ok = false;
        uint64_t pp_wire = 0ULL;
        const bool pp_entry_ok =
            !nvme_offload_active_ &&
            single_slot_contig && split_prefill_ok() &&
            (comm_stream_ != nullptr) && env_sp_wo_a2a() &&
            static_cast<bool>(comm_.alltoall_bytes) &&
            static_cast<bool>(comm_.allgather_bytes) &&
            static_cast<bool>(comm_.reducescatter_f32_to_bf16);
        if (pp_entry_ok) {
        ds41::pingpong::PingPongConfig pp_cfg = ds41::pingpong::PingPongConfig::from_env();
        pp_cfg.total_tokens = M;
        pp_cfg.world_size = weights_->world_size();
        pp_cfg.sp_active = true;
        pp_cfg.hard_ram_floor_mib = min_free_ram_mib_;
        ds41::pingpong::apply_runtime_min_tokens(pp_cfg, std::getenv("DS41_PREFILL_PINGPONG_MIN_M"));
        pp_end_layer = ced_active ? std::min(cfg_.end_layer, 20) : noced_pingpong_end_layer();
        const int32_t pp_range_min_rows = pingpong_min_rows_for_range(cfg_.start_layer, pp_end_layer);
        // Short-circuit `/proc/meminfo` + cross-rank host gather when rank-identical StartupAgreement
        // + lockstep CMD_FORWARD inputs already guarantee SingleBatch (e.g. 2K/4K/6K cold prefill,
        // vision chunks, GLP-blocked PP ranges, or DS41_PREFILL_PINGPONG=0).
        // Every rank still unconditionally enters cluster_agree_prefill_transport() below.
        uint64_t agreed_min_free_mib = 0ULL;
        int32_t  agreed_pp_scratch_mb = 0;
        bool probed_pp_mem = false;
        pp_sel = ds41::pingpong::select_pingpong_mode_lazy_probe(
            pp_cfg, vis_chunk_active_, cfg_.start_layer, pp_end_layer, pp_range_min_rows,
            [&](uint64_t& out_free_mib, int32_t& out_pp_mb) {
                probed_pp_mem = true;
                // Cluster-wide min(MemAvailable, preallocated_pp_mb) agreement across all ranks
                // so ranks NEVER diverge on Mode 4/2/1 vs SingleBatch selection and pre-allocated scratch isn't double-charged!
                cluster_min_free_and_pp_scratch(agreed_min_free_mib, agreed_pp_scratch_mb);
                out_free_mib = agreed_min_free_mib;
                out_pp_mb = agreed_pp_scratch_mb;
            });
        bool local_alloc_ok =
            probed_pp_mem &&
            !vis_chunk_active_ &&
            M >= pp_range_min_rows &&
            (pp_sel.selected_mode != ds41::pingpong::PingPongMode::kSingleBatch) &&
            pp_sel.split.valid && (pp_end_layer > cfg_.start_layer);
        for (int L = cfg_.start_layer; local_alloc_ok && L < pp_end_layer; ++L) {
            if (!weights_->has_layer(L)) { local_alloc_ok = false; break; }
            const LayerWeights& lw = weights_->layer(L);
            if (lw.wo_b.cols != 8192 || !ds41::prefill_moe::has_tile_kernels(lw.experts.inter_per_rank) ||
                (!tp_policy_.even_sp_a2a &&
                 !pp_layer_uses_cqsp64(L, pp_sel.split.a_tokens, pp_sel.split.b_tokens)) ||
                lw.hc_attn_fn.dtype != ds41::pack::DTYPE_F32 ||
                lw.hc_ffn_fn.dtype != ds41::pack::DTYPE_F32 ||
                lw.attn_norm.dtype != ds41::pack::DTYPE_BF16 ||
                lw.ffn_norm.dtype != ds41::pack::DTYPE_BF16 ||
                (!mhc_onthefly_fp32_ && (d_hc_attn_hilo_[L] == nullptr || d_hc_ffn_hilo_[L] == nullptr))) {
                local_alloc_ok = false;
            }
        }
        if (local_alloc_ok) {
            local_alloc_ok = ensure_pingpong_scratch(
                std::max(pp_sel.split.a_tokens, pp_sel.split.b_tokens), err_out, agreed_min_free_mib);
            // Decide once, before background Engram starts using the host links.
            // Unified and split can have the same number of signals but DIFFERENT
            // quarter sizes. Agree on the geometry as well as per-layer & scratch eligibility.
            const int ma = pp_sel.split.a_tokens, mb = pp_sel.split.b_tokens;
            const bool dual = ds41::prefill_dual_mb::enabled();
            const bool unified = ds41::prefill_p16b::env_h16_unified_w2();
            const bool joint_resw2 = resw2_ready_ && !dual && !unified && !comm_.w2_direct_mr_cdfp16_enabled &&
                prefill_moe_tma::env_moe_tma_w2_mode() <= 0 &&
                prefill_p42a::eligible(resw2_ready_, static_cast<int>(pp_sel.selected_mode),
                    env_batch_invariant_exact(), M, kHiddenSize, inter_pp,
                    reinterpret_cast<uintptr_t>(d_moe_act_fp8_), reinterpret_cast<uintptr_t>(d_moe_act_sc_));
            const bool native = ds41::prefill_dual_mb::p24a_enabled() || joint_resw2;
            // One W2 producer for both microbatches, and CDFP16 on the wire, are four-rank options.
            const bool four_ranks = tp_policy_.joint_w2;
            if (local_alloc_ok && four_ranks && (native || dual || unified) &&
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
            if (local_alloc_ok && four_ranks && ds41::p35a::cdfp16_eligible(pp_sel.selected_mode, M) &&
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
            const bool swa_bnd_en = swa_boundary_ag_enabled_;
            if (swa_bnd_en && local_alloc_ok) {
                const size_t qkv_cap_bytes = static_cast<size_t>(pp_scratch_max_mb_) * kSpQkvAgRowBytes;
                const bool swa_bnd_opt = env_prefill_opt_enabled();
                const bool swa_bnd_contig_a = ds41::prefill_swa_boundary::is_contiguous_single_slot(
                    slot_ids, positions, ma, kv_pool_.has_active_fork());
                const bool swa_bnd_contig_b = ds41::prefill_swa_boundary::is_contiguous_single_slot(
                    slot_ids + ma, positions + ma, mb, kv_pool_.has_active_fork());
                pp_swa_plan_a = ds41::prefill_swa_boundary::plan_microbatch(
                    true, swa_bnd_opt, swa_bnd_contig_a, weights_->world_size(), ma, qkv_cap_bytes);
                pp_swa_plan_b = ds41::prefill_swa_boundary::plan_microbatch(
                    true, swa_bnd_opt, swa_bnd_contig_b, weights_->world_size(), mb, qkv_cap_bytes);
            }
            local_pp_ok = local_alloc_ok;
            pp_wire = pp_cdf.valid ? ds41::p35a::cdfp16_agreement(pp_cdf) : pp_reuse.agreement(ma, mb);
            if (!pp_cdf.valid && !pp_reuse.valid) {
                const bool dmr_hooks_base =
                    use_w2_p13e_ag &&
                    ds41::prefill_p16b::env_w2_direct_mr_tx() &&
                    comm_.w2_direct_mr_enabled && comm_.w2_direct_mr_ring_ds != nullptr &&
                    static_cast<bool>(comm_.w2_direct_mr_reserve_tx) &&
                    static_cast<bool>(comm_.w2_direct_mr_signal_tx) &&
                    static_cast<bool>(comm_.w2_direct_mr_wait_reduce) &&
                    d_moe_out_band_ != nullptr;
                PrefillAgreedW2Plan agreed{};
                agreed.active = true;
                agreed.mode = pp_sel.selected_mode;
                agreed.ring_slots = comm_.w2_direct_mr_ring_slots;
                const bool resw2_eff = resw2_ready_ && use_w2_p13e_ag && !env_prefill_w2_l2pin() &&
                    prefill_moe_tma::env_moe_tma_w2_mode() <= 0 && !pp_cdf.valid &&
                    (!pp_reuse.valid || pp_reuse.native_p24a) &&
                    d_moe_out_band_ && d_moe_ticket_ && d_moe_work_ctr_ &&
                    prefill_p42a::eligible(resw2_ready_, static_cast<int>(pp_sel.selected_mode),
                        env_batch_invariant_exact(), M, kHiddenSize, inter_pp,
                        reinterpret_cast<uintptr_t>(d_moe_act_fp8_), reinterpret_cast<uintptr_t>(d_moe_act_sc_));
                if (pp_sel.selected_mode == ds41::pingpong::PingPongMode::kHybrid16kW1W3) {
                    const bool h16_use_l2pin_eff = env_prefill_opt_enabled() &&
                        (env_batch_invariant_exact() == 0 || ma > 1024) &&
                        env_prefill_w2_l2pin() && use_w2_p13e_ag && l2pin_hw_ok;
                    const int half_pref = ds41::prefill_p16b::resolve_h16_preferred_bands(
                        ds41::prefill_p16b::env_h16_w2_bands(),
                        ds41::prefill_p16b::env_w2_direct_mr_bands(), false);
                    if (dmr_hooks_base && !h16_use_l2pin_eff) {
                        agreed.wire_a = ds41::prefill_p16b::plan_w2_direct_mr_bands(
                            ma, kHiddenSize, comm_.w2_direct_mr_max_q_bytes, 0, 0, half_pref, -1, sp_ranks());
                        agreed.wire_b = ds41::prefill_p16b::plan_w2_direct_mr_bands(
                            mb, kHiddenSize, comm_.w2_direct_mr_max_q_bytes, 0, 0, half_pref, -1, sp_ranks());
                    }
                    agreed.decoupled_mode = ds41::prefill_p24a::env_w2_decoupled_tx_mode();
                    agreed.decoupled_tx = ds41::prefill_p24a::can_use_w2_decoupled_tx_split_ab(
                        agreed.decoupled_mode, resw2_eff,
                        agreed.wire_a.valid, agreed.wire_a.num_bands, agreed.wire_a.q_elems * sizeof(float),
                        agreed.wire_b.valid, agreed.wire_b.num_bands, agreed.wire_b.q_elems * sizeof(float),
                        comm_.w2_direct_mr_pairwise_min_bytes,
                        static_cast<bool>(comm_.w2_direct_mr_signal_tx_decoupled) &&
                            static_cast<bool>(comm_.w2_direct_mr_wait_reduce_band),
                        agreed.ring_slots);
                    agreed.joint_staged = resw2_eff && !agreed.wire_a.valid && !agreed.wire_b.valid;
                } else if (pp_sel.selected_mode == ds41::pingpong::PingPongMode::kAttnPingPongUnifiedMoe) {
                    const bool m1_use_l2pin_eff = env_prefill_opt_enabled() &&
                        (env_batch_invariant_exact() == 0 || M > 1024) && (M >= 1024) &&
                        env_prefill_w2_l2pin() && use_w2_p13e_ag && l2pin_hw_ok;
                    agreed.m1_direct = ds41::prefill_p16b::plan_mode1_direct(
                        ma, mb, comm_.w2_direct_mr_max_q_bytes, ds41::prefill_p16b::env_w2_direct_mr_bands(),
                        /*p16l_valid=*/false, use_w2_p13e_ag, m1_use_l2pin_eff,
                        ds41::prefill_p16b::env_w2_direct_mr_tx(), comm_.w2_direct_mr_enabled,
                        comm_.w2_direct_mr_ring_ds && comm_.w2_direct_mr_reserve_tx &&
                            comm_.w2_direct_mr_signal_tx && comm_.w2_direct_mr_wait_reduce,
                        d_moe_out_band_ != nullptr, sp_ranks());
                    agreed.wire_a = agreed.m1_direct.wire;
                    if (ds41::prefill_p24a::env_w2_decoupled_tx_unified()) {
                        const int m1_dec_mode = ds41::prefill_p24a::env_w2_decoupled_tx_mode();
                        agreed.decoupled_tx = ds41::prefill_p24a::can_use_w2_decoupled_tx_unified(
                            true, m1_dec_mode, resw2_eff,
                            agreed.wire_a.valid, agreed.wire_a.num_bands, agreed.wire_a.q_elems * sizeof(float),
                            comm_.w2_direct_mr_pairwise_min_bytes,
                            static_cast<bool>(comm_.w2_direct_mr_signal_tx_decoupled) &&
                                static_cast<bool>(comm_.w2_direct_mr_wait_reduce_band),
                            agreed.ring_slots);
                        agreed.decoupled_mode = agreed.decoupled_tx ? m1_dec_mode : 0;
                    }
                    const bool m1_staged_cand = M >= 3584 && M <= 8192 && use_w2_p13e_ag &&
                        !env_prefill_w2_l2pin() && ds41::prefill_p24a::env_w2_p24a_enabled() &&
                        env_flag_with_alias("DS41_PP_M1_STAGED_P24A", nullptr, false);
                    agreed.m1_staged_bands = [&]() noexcept -> int {
                        const char* e = std::getenv("DS41_PP_M1_BANDS");
                        const int v = e ? std::atoi(e) : 0;
                        if (v == 2 || v == 4 || v == 5 || v == 10) return v;
                        if (m1_staged_cand) return 20 / ds41::prefill_p16b::w2_accumulator_tiles(M);
                        return (M <= 4608) ? 4 : 5;
                    }();
                } else if (pp_sel.selected_mode == ds41::pingpong::PingPongMode::kFullPingPong) {
                    const bool p13c_common = env_tc_decode_gemv() && env_decode_moe_opt();
                    const int p13c_max_m = ds41::cyclic4_ced::env_prefill_moe_p13c_max_m(sp_ranks());
                    agreed.m2_use_p13c_a = p13c_common && (ma <= p13c_max_m);
                    agreed.m2_use_p13c_b = p13c_common && (mb <= p13c_max_m);
                    const bool m2_use_l2pin_a = (!agreed.m2_use_p13c_a) && env_prefill_opt_enabled() &&
                        (env_batch_invariant_exact() == 0 || ma > 1024) && (ma >= 1024) &&
                        env_prefill_w2_l2pin() && use_w2_p13e_ag && l2pin_hw_ok;
                    const bool m2_use_l2pin_b = (!agreed.m2_use_p13c_b) && env_prefill_opt_enabled() &&
                        (env_batch_invariant_exact() == 0 || mb > 1024) && (mb >= 1024) &&
                        env_prefill_w2_l2pin() && use_w2_p13e_ag && l2pin_hw_ok;
                    if (dmr_hooks_base && !agreed.m2_use_p13c_a && !m2_use_l2pin_a) {
                        agreed.wire_a = ds41::prefill_p16b::plan_w2_direct_mr_bands(
                            ma, kHiddenSize, comm_.w2_direct_mr_max_q_bytes, 0, 0,
                            ds41::prefill_p16b::env_w2_direct_mr_bands(), -1, sp_ranks());
                    }
                    if (dmr_hooks_base && !agreed.m2_use_p13c_b && !m2_use_l2pin_b) {
                        agreed.wire_b = ds41::prefill_p16b::plan_w2_direct_mr_bands(
                            mb, kHiddenSize, comm_.w2_direct_mr_max_q_bytes, 0, 0,
                            ds41::prefill_p16b::env_w2_direct_mr_bands(), -1, sp_ranks());
                    }
                }
                // At width 768 only P24A can run W2, and it needs a ring slot to write to. Without its wire plans
                // this rank votes for SingleBatch. Mode 1 has one plan for the whole chunk, in wire_a, and its
                // W1/W3 must be P24D: no other W1/W3 kernel is tested at this width.
                if (!four_ranks) {
                    const bool mode1 = pp_sel.selected_mode == ds41::pingpong::PingPongMode::kAttnPingPongUnifiedMoe;
                    const bool wires_ok = agreed.wire_a.valid &&
                        (mode1 ? tile_moe_ready_ && M >= ds41::prefill_w1w3_p24d::kW1W3P24dMinMAuto : agreed.wire_b.valid);
                    if (!wires_ok) local_pp_ok = false;
                }
                pp_agreed_w2_plan_ = agreed;
                pp_wire = ds41::prefill_swa_boundary::encode_ordinary_split_w2_wire(
                    ma, mb, static_cast<int>(pp_sel.selected_mode),
                    agreed.wire_a.valid, agreed.wire_a.num_bands, static_cast<uint64_t>(agreed.wire_a.q_elems),
                    agreed.wire_b.valid, agreed.wire_b.num_bands, static_cast<uint64_t>(agreed.wire_b.q_elems),
                    agreed.decoupled_tx, agreed.decoupled_mode, agreed.ring_slots, agreed.joint_staged,
                    agreed.m1_staged_bands, agreed.m2_use_p13c_a, agreed.m2_use_p13c_b);
            }
        }
        }
        // Unconditional cluster transport agreement across all ranks (covers both
        // PingPong ordinary/dual/CDFP16 geometry AND SingleBatch fallback W2 transport).
        const auto pp_agree = cluster_agree_prefill_transport(
            local_pp_ok, local_pp_ok ? pp_wire : 0ULL, sb_wire,
            pp_swa_plan_a.valid, pp_swa_plan_b.valid);
        if (pp_agree.collective_failed) {
            if (err_out) *err_out = "Fatal cluster prefill transport agreement collective failure";
            return false;
        }
        if (pp_agree.transport_mismatch) {
            if (err_out) *err_out = "Fatal cluster prefill W2 transport/geometry disagreement across ranks";
            return false;
        }
        if (pp_agree.pp_ok) {
            pp_will_run = true;
            if (!pp_agree.swa_boundary_a) pp_swa_plan_a.valid = false;
            if (!pp_agree.swa_boundary_b) pp_swa_plan_b.valid = false;
        } else {
            pp_agreed_w2_plan_ = PrefillAgreedW2Plan{};
            pp_swa_plan_a.valid = false;
            pp_swa_plan_b.valid = false;
        }
    }
    last_prefill_diag_.reset();
    struct ShortScope {
        int& mask;
        int saved;
        ~ShortScope() { mask = saved; }
    } short_scope{short_prefill_, short_prefill_};
    short_prefill_ = sp_active && !pp_will_run ? short_mask : 0;
    PrefillCublasLtCountScope cublaslt_count_scope(last_prefill_diag_.cublaslt_gemms);
    if (!pp_will_run) {
        last_prefill_diag_.pp_mode  = 0;
        last_prefill_diag_.ma       = M;
        last_prefill_diag_.mb       = 0;
        last_prefill_diag_.pad_rows = sp_pad(M) - M;
    }

    // Perform one-time lazy CQSP-64 encoder weight gather BEFORE arming background
    // async prefill Engram RoCE (since lazy gather calls `cluster_min_host_mem_available_mib()`
    // on `peer_links_`). Once complete, `peer_links_::qp` is 100% idle across L0..L19!
    if (sp_active && enc_cqsp64_needs_lazy_gather_ && cfg_.start_layer < kNumEncoderLayers && env_enc_cqsp64()) {
        bool cqsp_fatal = false;
        (void)ensure_enc_cqsp64_sharded_gathered(err_out, &cqsp_fatal);
        if (cqsp_fatal) return false;
    }
    if (sp_active && dec_cqsp64_needs_lazy_gather_ && cfg_.end_layer > kNumEncoderLayers &&
        ds41::prefill_cqsp64::env_dec_cqsp64_enabled()) {
        bool cqsp_fatal = false;
        (void)ensure_dec_cqsp64_sharded_gathered(err_out, &cqsp_fatal);
        if (cqsp_fatal) return false;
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

    // (#5C) + Launch async Grace-CPU Engram L1 & L14 prefetch at t=0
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
    // In a shared pass forward_tokens_shared() starts the reads.
    if (!from_l20 && share_part_ == nullptr && engram_.start_prefetch && token_ids != nullptr && cfg_.start_layer <= ds41::kEngramLayers[1]) {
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
                sp_active && M >= store_min && !enc_cqsp64_needs_lazy_gather_ && (l1_needed || l14_needed);
            engram_.arm_async_prefill_roce(allow_bg_roce, l1_needed, l14_needed);
        }
    }

    // 2. Initialize 4-stream mHC state & pre_mix (eager / prefill path)
    if (p32k_l20_handoff || tp2_lm_l20_handoff) {
        // Chunk 1 state already staged at L20 entry by forward_tokens_paired_32k / TP=2 Layer-Major.
    } else if (l20_frontier) {
        // Staged by run_l20_resume.
    } else if (d_init_streams4 != nullptr) {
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
        if (!launch_embed_mhc_init(token_ids, d_token_ids_, d_h4_a_, d_pre_mix_a_, M,
                                   d_comp_topk_n_, d_cand_count_, err_out)) {
            return false;
        }
        if (vis_chunk_active_) {
            const int K_vis = static_cast<int>(vis_plan.chunk_rows.size());
            if (vis_buf_cap_ < M || (pin_vis_plan && (!h_vis_chunk_rows_ || !h_vis_embed_idx_ || !h_vis_row_mask_))) {
                if (d_vis_chunk_rows_) { cudaFree(d_vis_chunk_rows_); d_vis_chunk_rows_ = nullptr; }
                if (d_vis_embed_idx_)  { cudaFree(d_vis_embed_idx_);  d_vis_embed_idx_  = nullptr; }
                if (d_vis_row_mask_)   { cudaFree(d_vis_row_mask_);   d_vis_row_mask_   = nullptr; }
                if (h_vis_chunk_rows_) { cudaFreeHost(h_vis_chunk_rows_); h_vis_chunk_rows_ = nullptr; }
                if (h_vis_embed_idx_)  { cudaFreeHost(h_vis_embed_idx_);  h_vis_embed_idx_  = nullptr; }
                if (h_vis_row_mask_)   { cudaFreeHost(h_vis_row_mask_);   h_vis_row_mask_   = nullptr; }
                vis_buf_cap_ = 0;
                const int new_cap = std::max(M, 256);
                if (!check_cuda(cudaMalloc(&d_vis_chunk_rows_, static_cast<size_t>(new_cap) * sizeof(uint32_t)), "malloc d_vis_chunk_rows", err_out) ||
                    !check_cuda(cudaMalloc(&d_vis_embed_idx_,  static_cast<size_t>(new_cap) * sizeof(uint32_t)), "malloc d_vis_embed_idx",  err_out) ||
                    !check_cuda(cudaMalloc(&d_vis_row_mask_,   static_cast<size_t>(new_cap) * sizeof(uint8_t)),  "malloc d_vis_row_mask",   err_out)) {
                    return false;
                }
                if (pin_vis_plan) {
                    if (!check_cuda(cudaHostAlloc(&h_vis_chunk_rows_, static_cast<size_t>(new_cap) * sizeof(uint32_t), cudaHostAllocDefault), "alloc h_vis_chunk_rows", err_out) ||
                        !check_cuda(cudaHostAlloc(&h_vis_embed_idx_,  static_cast<size_t>(new_cap) * sizeof(uint32_t), cudaHostAllocDefault), "alloc h_vis_embed_idx",  err_out) ||
                        !check_cuda(cudaHostAlloc(&h_vis_row_mask_,   static_cast<size_t>(new_cap) * sizeof(uint8_t),  cudaHostAllocDefault), "alloc h_vis_row_mask",   err_out)) {
                        return false;
                    }
                }
                vis_buf_cap_ = new_cap;
            }
            const uint32_t* src_vis_rows = nullptr;
            const uint32_t* src_vis_eidx = nullptr;
            const uint8_t*  src_vis_mask = nullptr;
            if (pin_vis_plan && h_vis_chunk_rows_ && h_vis_embed_idx_ && h_vis_row_mask_) {
                if (K_vis > 0) {
                    std::memcpy(h_vis_chunk_rows_, vis_plan.chunk_rows.data(), static_cast<size_t>(K_vis) * sizeof(uint32_t));
                    std::memcpy(h_vis_embed_idx_,  vis_plan.embed_indices.data(), static_cast<size_t>(K_vis) * sizeof(uint32_t));
                    src_vis_rows = h_vis_chunk_rows_;
                    src_vis_eidx = h_vis_embed_idx_;
                }
                std::memcpy(h_vis_row_mask_, vis_plan.row_image_mask.data(), static_cast<size_t>(M) * sizeof(uint8_t));
                src_vis_mask = h_vis_row_mask_;
            } else {
                // Non-pinned fallback buffers were pre-allocated before any forward metadata DMA
                // was submitted; never allocate here!
                if ((K_vis > 0 && (!vis_scope_guard.fallback_rows || !vis_scope_guard.fallback_eidx)) ||
                    !vis_scope_guard.fallback_mask) {
                    if (err_out) *err_out = "Vision fallback host staging missing";
                    return false;
                }
                if (K_vis > 0) {
                    src_vis_rows = vis_scope_guard.fallback_rows.get();
                    src_vis_eidx = vis_scope_guard.fallback_eidx.get();
                }
                src_vis_mask = vis_scope_guard.fallback_mask.get();
            }
            vis_scope_guard.rt = this;
            vis_scope_guard.drain_vis_plan = true;
            if ((K_vis > 0 &&
                 (!check_cuda(cudaMemcpyAsync(d_vis_chunk_rows_, src_vis_rows,
                                              static_cast<size_t>(K_vis) * sizeof(uint32_t),
                                              cudaMemcpyHostToDevice, stream_), "H2D vis_chunk_rows", err_out) ||
                  !check_cuda(cudaMemcpyAsync(d_vis_embed_idx_, src_vis_eidx,
                                              static_cast<size_t>(K_vis) * sizeof(uint32_t),
                                              cudaMemcpyHostToDevice, stream_), "H2D vis_embed_idx", err_out))) ||
                !check_cuda(cudaMemcpyAsync(d_vis_row_mask_, src_vis_mask,
                                            static_cast<size_t>(M) * sizeof(uint8_t),
                                            cudaMemcpyHostToDevice, stream_), "H2D vis_row_mask", err_out)) {
                return false;
            }
            if (K_vis > 0) {
                rt_vision_inject_mhc_kernel<<<dim3((kHiddenSize + 255) / 256, K_vis), 256, 0, stream_>>>(
                    static_cast<const __nv_bfloat16*>(active_vis.d_embeds_bf16),
                    d_vis_chunk_rows_, d_vis_embed_idx_, d_h4_a_, K_vis, kHiddenSize,
                    active_vis.d_rx_completion, active_vis.rx_expected_seq);
            }
        }
    }

    if (from_l20 || d_init_streams4 || !cfg_.run_embed) {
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
    //        Three ranks with DS41_TP3_CYCLIC3_CED: m % 3 and m / 3. Without it their tail stays in blocks.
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
        // (A forced chunk has none: it runs the prefill kernels at every row count.)
        if (M <= 128 && !force_prefill_class) return cur_off_in;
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
            rt->topk_phys_resolved_src_ = -1; // invalidate pre-resolved phys rows when CED shifts row origin!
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

        // Cyclic-4 SP pointer views (`owner(m) = m & 3`, local slot `l = m >> 2`).
        // Global metadata arrays advance by `new_off`; local `(h4_a, pre_mix_a)` advance by `l_start(new_off, rank)`.
        void enter_cyclic4_at(int new_off, int M_total, int rank, cudaStream_t s) noexcept {
            if (new_off > cur_off) {
                advance_meta_and_win(new_off, M_total, s);
            }
            const size_t l0 = static_cast<size_t>(ds41::cyclic4_ced::c4_l_start(cur_off, rank, rt->sp_ranks()));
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
            const size_t l0 = static_cast<size_t>(ds41::cyclic4_ced::c4_l_start(cur_off, rank, rt->sp_ranks()));
            rt->d_h4_a_      = base_h4_a + l0 * kHcMult * kHiddenSize;
            rt->d_pre_mix_a_ = base_pre_mix_a + l0 * kHcMult;
            // Scratch pointers stay at base (offset 0) where Step 3 FFN->Next mHC wrote L+1's precomputed rows!
        }

        void advance_cyclic4_to(int new_off, int M_total, int rank, cudaStream_t s) noexcept {
            if (new_off <= cur_off) return;
            advance_meta_and_win(new_off, M_total, s);
            const size_t l0 = static_cast<size_t>(ds41::cyclic4_ced::c4_l_start(cur_off, rank, rt->sp_ranks()));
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
        const int W = sp_ranks();
        const int m_sp_stride = sp_stride(m_cur);
        if (drop_rows > 0 && drop_rows < m_cur) {
            // Surviving-row CED AllGather — skip gathering dead rows `< drop_rows`!
            SpCedRange4 surv{};
            int max_surv = 0;
            for (int r = 0; r < W; ++r) {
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
            if (max_surv < m_sp_stride && (static_cast<size_t>(W) * q_bytes <= h4_b_cap)) {
                uint8_t* packed_all = reinterpret_cast<uint8_t*>(d_h4_b_);
                uint8_t* packed_q   = packed_all + static_cast<size_t>(R) * q_bytes;
                SpCedRange4 self_only{};
                self_only.lo[R]  = surv.lo[R];
                self_only.cnt[R] = surv.cnt[R];
                if (surv.cnt[R] > 0) {
                    const unsigned int pb = static_cast<unsigned int>(
                        std::min<size_t>(96u, (static_cast<size_t>(surv.cnt[R]) * kSpH4PackRowU4 + 255u) / 256u));
                    rt_sp_ced_pack_h4_ranges_kernel<<<dim3(pb, W), 256, 0, stream_>>>(
                        d_h4_a_, d_pre_mix_a_, packed_all, self_only, max_surv);
                }
                if (!run_sp_allgather_bytes(packed_q, packed_all, q_bytes, stream_, err_out)) {
                    return false;
                }
                const unsigned int ub = static_cast<unsigned int>(
                    std::min<size_t>(96u, (static_cast<size_t>(max_surv) * kSpH4PackRowU4 + 255u) / 256u));
                rt_sp_ced_unpack_h4_ranges_kernel<<<dim3(ub, W), 256, 0, stream_>>>(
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

    // (#4A): Exit Cyclic-4 SP via 1-shot fused packed AllGather -> replicated [trim_off..M).
    auto exit_cyclic4_sp_gather_h4 = [&](int trim_off) -> bool {
        if (!sp_active || !sp_cyclic4) return true;
        const int R = weights_->rank();
        const int cur_M = M - trim_off;
        if (cur_M <= 0) {
            sp_active = false;
            sp_cyclic4 = false;
            return true;
        }
        const int m_sp_stride = ds41::cyclic4_ced::c4_stride(cur_M, sp_ranks());
        const int m_sp_valid  = ds41::cyclic4_ced::c4_count(trim_off, M, R, sp_ranks());
        const size_t q_bytes  = static_cast<size_t>(m_sp_stride) * ds41::cyclic4_ced::kC4H4PackRowBytes;
        const int max_m_alloc = ((cfg_.max_batch_tokens + 3) & ~3) + 4;
        const int max_m_pad4  = ((max_m_alloc + 3) / 4) * 4;
        const size_t h4_b_cap = static_cast<size_t>(max_m_pad4 + 8) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16);
        __nv_bfloat16* dst_h4 = ced_view.base_h4_a + static_cast<size_t>(trim_off) * kHcMult * kHiddenSize;
        float*         dst_pm = ced_view.base_pre_mix_a + static_cast<size_t>(trim_off) * kHcMult;
        if (static_cast<size_t>(sp_ranks()) * q_bytes <= h4_b_cap) {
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
            ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                ds41::cyclic4_ced::rt_cyclic4_unpack_h4_pm_kernel<decltype(w)::value><<<ub, 256, 0, stream_>>>(
                    packed_all, dst_h4, dst_pm, trim_off, cur_M, m_sp_stride);
            });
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
            ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                ds41::cyclic4_ced::rt_cyclic4_unpack_bf16_rows_kernel<decltype(w)::value><<<ub_h4, 256, 0, stream_>>>(
                    d_h4_b_, dst_h4, trim_off, cur_M, m_sp_stride, kHcMult * kHiddenSize);
            });
            const unsigned int ub_pm = static_cast<unsigned int>(
                std::min<size_t>(64u, (static_cast<size_t>(cur_M) * kHcMult + 255u) / 256u));
            ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                ds41::cyclic4_ced::rt_cyclic4_unpack_i32_rows_kernel<decltype(w)::value><<<ub_pm, 256, 0, stream_>>>(
                    reinterpret_cast<const int32_t*>(d_pre_mix_b_),
                    reinterpret_cast<int32_t*>(dst_pm),
                    trim_off, cur_M, m_sp_stride, kHcMult);
            });
        }
        ced_view.exit_cyclic4_at(trim_off);
        sp_active = false;
        sp_cyclic4 = false;
        return true;
    };

    // (#4A): 1-shot transition into Cyclic-4 SP (`owner(m) = m & 3`, `l = m >> 2`)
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
            const int n_loc = ds41::cyclic4_ced::c4_count(new_off, M, R, sp_ranks());
            if (n_loc > 0) {
                const __nv_bfloat16* src_h4 = ced_view.base_h4_a + static_cast<size_t>(new_off) * kHcMult * kHiddenSize;
                const float*         src_pm = ced_view.base_pre_mix_a + static_cast<size_t>(new_off) * kHcMult;
                const unsigned int gb = static_cast<unsigned int>(
                    std::min<size_t>(96u, (static_cast<size_t>(n_loc) * ds41::cyclic4_ced::kC4H4PackRowU4 + 255u) / 256u));
                ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                    ds41::cyclic4_ced::rt_cyclic4_gather_local_h4_pm_kernel<decltype(w)::value><<<gb, 256, 0, stream_>>>(
                        src_h4, src_pm, d_h4_b_, d_pre_mix_b_, new_off, R, n_loc);
                });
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
        const auto plan = ds41::cyclic4_ced::BlockToCyclic4Plan::build(ced_view.cur_off, new_off, M, R, sp_ranks());
        const int max_m_alloc = ((cfg_.max_batch_tokens + 3) & ~3) + 4;
        const int max_m_pad4  = ((max_m_alloc + 3) / 4) * 4;
        const size_t buf_cap  = static_cast<size_t>(max_m_pad4 + 8) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16);
        const size_t q_bytes  = static_cast<size_t>(plan.pair_cap) * ds41::cyclic4_ced::kC4H4PackRowBytes;
        if (static_cast<bool>(comm_.alltoall_bytes) && plan.pair_cap > 0 && (static_cast<size_t>(sp_ranks()) * q_bytes <= buf_cap)) {
            uint8_t* a2a_tx = reinterpret_cast<uint8_t*>(d_h4_b_);
            uint8_t* a2a_rx = reinterpret_cast<uint8_t*>(ced_view.base_h4_a);
            const unsigned int pb = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(plan.pair_cap) * ds41::cyclic4_ced::kC4H4PackRowU4 + 255u) / 256u));
            ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                ds41::cyclic4_ced::rt_cyclic4_pack_block_to_c4_h4_kernel<decltype(w)::value><<<dim3(pb, w), 256, 0, stream_>>>(
                    d_h4_a_, d_pre_mix_a_, a2a_tx, plan.send_r, ced_view.cur_off, plan.pair_cap);
            });
            if (!run_sp_alltoall_bytes(a2a_tx, a2a_rx, q_bytes, stream_, err_out)) {
                return false;
            }
            if (plan.new_local_cnt > 0) {
                ds41::cyclic4_ced::rt_cyclic4_unpack_block_to_c4_h4_kernel<<<dim3(pb, sp_ranks()), 256, 0, stream_>>>(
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
        const int n_loc = ds41::cyclic4_ced::c4_count(new_off, M, R, sp_ranks());
        if (n_loc > 0) {
            const __nv_bfloat16* src_h4 = ced_view.base_h4_a + static_cast<size_t>(new_off) * kHcMult * kHiddenSize;
            const float*         src_pm = ced_view.base_pre_mix_a + static_cast<size_t>(new_off) * kHcMult;
            const unsigned int gb = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(n_loc) * ds41::cyclic4_ced::kC4H4PackRowU4 + 255u) / 256u));
            ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                ds41::cyclic4_ced::rt_cyclic4_gather_local_h4_pm_kernel<decltype(w)::value><<<gb, 256, 0, stream_>>>(
                    src_h4, src_pm, d_h4_b_, d_pre_mix_b_, new_off, R, n_loc);
            });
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

    // Direct CED SP Re-Shard via All-to-All when staying in Block-SP across L20/L24/L28/L32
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
            const int W = sp_ranks();
            const int old_stride = sp_stride(cur_m_before);
            const int new_stride = sp_stride(keep_m);
            SpCedRange4 send_r{}, recv_r{};
            const bool moved_only = (ced_tail_mask & ds41::ced_tail::kReshard) != 0;
            const size_t buf_cap =
                static_cast<size_t>(cfg_.max_batch_tokens) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16);
            int pair_cap = 0;
            const auto way = ds41::ced_tail::plan_exchange(W, R, cur_m_before, drop_rows, old_stride, new_stride, moved_only,
                                                           kSpH4PackRowBytes, buf_cap, send_r, recv_r, pair_cap);
            const size_t q_bytes = static_cast<size_t>(pair_cap) * kSpH4PackRowBytes;
            if (way == ds41::ced_tail::Exchange::Moved) {
                // The other rows already lie where the new view looks for them.
                if (pair_cap > 0) {
                    uint8_t* const tx = reinterpret_cast<uint8_t*>(d_h4_b_);
                    uint8_t* const rx = tx + static_cast<size_t>(W) * q_bytes;
                    const unsigned int pb = static_cast<unsigned int>(
                        std::min<size_t>(96u, (static_cast<size_t>(pair_cap) * kSpH4PackRowU4 + 255u) / 256u));
                    rt_sp_ced_pack_h4_ranges_kernel<<<dim3(pb, W), 256, 0, stream_>>>(
                        d_h4_a_, d_pre_mix_a_, tx, send_r, pair_cap);
                    if (!run_sp_alltoall_bytes(tx, rx, q_bytes, stream_, err_out)) return false;
                    rt_sp_ced_unpack_h4_ranges_kernel<<<dim3(pb, W), 256, 0, stream_>>>(
                        rx, d_h4_a_, d_pre_mix_a_, recv_r, pair_cap, /*dst_row_base=*/0, /*skip_src=*/-1);
                    if (!check_cuda(cudaGetLastError(), "ced_reshard moved rows", err_out)) return false;
                }
                ced_view.advance_to(new_off, M, false, stream_);
                sp_active = true;
                return true;
            }
            if (way == ds41::ced_tail::Exchange::All) {
                uint8_t* a2a_tx = reinterpret_cast<uint8_t*>(d_h4_b_);
                uint8_t* a2a_rx = reinterpret_cast<uint8_t*>(ced_view.base_h4_a);
                const unsigned int pb = static_cast<unsigned int>(
                    std::min<size_t>(96u, (static_cast<size_t>(pair_cap) * kSpH4PackRowU4 + 255u) / 256u));
                rt_sp_ced_pack_h4_ranges_kernel<<<dim3(pb, W), 256, 0, stream_>>>(
                    d_h4_a_, d_pre_mix_a_, a2a_tx, send_r, pair_cap);
                if (!run_sp_alltoall_bytes(a2a_tx, a2a_rx, q_bytes, stream_, err_out)) {
                    return false;
                }
                const int new_m_sp = std::max(0, std::min(new_stride, keep_m - R * new_stride));
                const int dst_row_base = drop_rows + R * new_stride;
                if (new_m_sp > 0) {
                    rt_sp_ced_unpack_h4_ranges_kernel<<<dim3(pb, W), 256, 0, stream_>>>(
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

    // Execute Dual-Microbatch A/B Prefill Ping-Pong (selection already done before t=0 Engram prefetch!)
    // GLP `hc_fold_pre_engram`: direction[19] folds on entry to Layer 20, before its KV write. With
    // CED that write happens right after the ping-pong range, so the range applies the fold itself.
    // Without CED the next layer's own entry hook applies it (after any DSpark tap capture).
    const bool pp_glp_l20_folded = p32k_l20_handoff
        ? p32k_handoff_glp_folded_
        : (pp_will_run && ced_active && pp_end_layer == 20 && cfg_.end_layer > 20 && glp_hc_fold_layer_active(19));
    const bool scoring_forward = (prompt_total_len == 0u) && single_slot_contig && skip_head;
    if (!from_l20 && l20_store_.ready() && ced_active && ced_exact_trim && contiguous_single_slot &&
        !vis_chunk_active_ && !d_init_streams4 && env_batch_invariant_exact() > 0) {
        l20_begin_capture(l20_capture.own, slot_ids[0],
                          pp_will_run ? ds41::l20_ckpt::ChunkShape{positions[0], pp_sel.split.a_tokens, pp_sel.split.b_tokens, true}
                                      : ds41::l20_ckpt::ChunkShape{positions[0], M, 0, sp_active},
                          prompt_total_len);
    }
    if (l20_frontier) {
        if (!ced_active || !ced_exact_trim || pp_will_run) {
            if (err_out) *err_out = "Layer-20 resume needs the exact CED prefill";
            return false;
        }
        // The rows are on every rank, as after gather_ab_h4_replicated() below.
        l20_kv_prewritten = true;
        const int new_off = compute_ced_win_off(20, 0);
        if (new_off >= M) {
            ced_stopped_early = true;
            loop_start_layer = cfg_.end_layer;
        } else {
            const bool want_next_sp = sp_eligible(M - new_off);
            sp_active = false;
            if (ced_cyclic4_env && want_next_sp && (new_off > 0 || compute_ced_compute_off(20, new_off) > new_off)) {
                if (!ced_enter_cyclic4_sp_h4(M, new_off, true, /*from_replicated=*/true)) return false;
            } else {
                if (new_off > 0) ced_view.advance_to(new_off, M, false, stream_);
                sp_active = want_next_sp;
            }
            loop_start_layer = 20;
        }
    } else if (tp2_lm_l20_handoff) {
        // Replicated [0..M) rows staged in d_h4_a_/d_pre_mix_a_ by TP=2 S=2 Layer-Major super-chunk;
        // let the standard L20 loop write L20 KV, apply exact CED trim, and run L20..L39!
        l20_kv_prewritten = false;
        loop_start_layer  = 20;
    }
    if (pp_will_run) {
        if (!p32k_l20_handoff && !forward_prefill_pingpong_range(
                cfg_.start_layer, pp_end_layer, slot_ids, token_ids, positions, M,
                pp_sel.selected_mode, pp_sel.split, pp_reuse, pp_cdf, pp_glp_l20_folded, err_out,
                pp_swa_plan_a, pp_swa_plan_b, scoring_forward)) {
            return false;
        }
        const int Ma = pp_sel.split.a_tokens;
        const int Mb = pp_sel.split.b_tokens;
        const int Ma_sp_stride = sp_stride(Ma);
        const int Mb_sp_stride = sp_stride(Mb);
        const int R = weights_->rank();
        const int Ma_sp = sp_count(Ma);
        const int Mb_sp = sp_count(Mb);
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
                // L20 KV source write only needs d_x_norm_ (d_hc_mixes_/d_act_fp8_ are discarded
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
            if (!l20_capture_frontier(err_out)) return false;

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
                    // Direct AB-SP -> Cyclic-4 SP A2A on surviving rows [new_off..M) only!
                    // Eliminates full-M gather_ab_h4_replicated() (saves ~8.3 ms on PF_4K, ~17 ms on PF_8K, 0-ULP!).
                    const auto plan_a = ds41::cyclic4_ced::BlockToCyclic4Plan::build(0, new_off, Ma, R, sp_ranks());
                    const auto plan_b = ds41::cyclic4_ced::BlockToCyclic4Plan::build(Ma, Ma, M, R, sp_ranks());
                    const int new_l_start   = ds41::cyclic4_ced::c4_l_start(new_off, R, sp_ranks());
                    const int new_local_cnt = ds41::cyclic4_ced::c4_count(new_off, M, R, sp_ranks());
                    const int max_m_alloc = ((cfg_.max_batch_tokens + 3) & ~3) + 4;
                    const int max_m_pad4  = ((max_m_alloc + 3) / 4) * 4;
                    const size_t h4b_cap  = static_cast<size_t>(max_m_pad4 + 8) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16);
                    const size_t out_bytes =
                        ((static_cast<size_t>(new_local_cnt) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16) + 255u) & ~size_t(255u));
                    const int max_pc = std::max(plan_a.pair_cap, plan_b.pair_cap);
                    const size_t a2a_bytes =
                        ((static_cast<size_t>(sp_ranks()) * static_cast<size_t>(max_pc) * ds41::cyclic4_ced::kC4H4PackRowBytes + 255u) & ~size_t(255u));
                    if (max_pc > 0 && (out_bytes + 2u * a2a_bytes <= h4b_cap)) {
                        uint8_t* h4b_u8 = reinterpret_cast<uint8_t*>(d_h4_b_);
                        uint8_t* a2a_tx = h4b_u8 + out_bytes;
                        uint8_t* a2a_rx = a2a_tx + a2a_bytes;
                        if (plan_a.pair_cap > 0) {
                            const size_t qa = static_cast<size_t>(plan_a.pair_cap) * ds41::cyclic4_ced::kC4H4PackRowBytes;
                            const unsigned int pba = static_cast<unsigned int>(
                                std::min<size_t>(96u, (static_cast<size_t>(plan_a.pair_cap) * ds41::cyclic4_ced::kC4H4PackRowU4 + 255u) / 256u));
                            ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                                ds41::cyclic4_ced::rt_cyclic4_pack_block_to_c4_h4_kernel<decltype(w)::value><<<dim3(pba, w), 256, 0, stream_>>>(
                                    d_h4_a_, d_pre_mix_a_, a2a_tx, plan_a.send_r, 0, plan_a.pair_cap);
                            });
                            if (!run_sp_alltoall_bytes(a2a_tx, a2a_rx, qa, stream_, err_out)) return false;
                            if (new_local_cnt > 0) {
                                ds41::cyclic4_ced::rt_cyclic4_unpack_block_to_c4_h4_kernel<<<dim3(pba, sp_ranks()), 256, 0, stream_>>>(
                                    a2a_rx, d_h4_b_, d_pre_mix_b_, plan_a.recv_r, new_l_start, plan_a.pair_cap);
                            }
                        }
                        if (plan_b.pair_cap > 0) {
                            const size_t qb = static_cast<size_t>(plan_b.pair_cap) * ds41::cyclic4_ced::kC4H4PackRowBytes;
                            const unsigned int pbb = static_cast<unsigned int>(
                                std::min<size_t>(96u, (static_cast<size_t>(plan_b.pair_cap) * ds41::cyclic4_ced::kC4H4PackRowU4 + 255u) / 256u));
                            ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                                ds41::cyclic4_ced::rt_cyclic4_pack_block_to_c4_h4_kernel<decltype(w)::value><<<dim3(pbb, w), 256, 0, stream_>>>(
                                    d_h4_a_ + static_cast<size_t>(Ma) * kHcMult * kHiddenSize,
                                    d_pre_mix_a_ + static_cast<size_t>(Ma) * kHcMult,
                                    a2a_tx, plan_b.send_r, Ma, plan_b.pair_cap);
                            });
                            if (!run_sp_alltoall_bytes(a2a_tx, a2a_rx, qb, stream_, err_out)) return false;
                            if (new_local_cnt > 0) {
                                ds41::cyclic4_ced::rt_cyclic4_unpack_block_to_c4_h4_kernel<<<dim3(pbb, sp_ranks()), 256, 0, stream_>>>(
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

    if (nvme_offload_active_) {
        // Cold experts are read one layer ahead, but not for a layer that has no rows left.
        tp2_pf_end_layer_ = cfg_.end_layer;
        while (tp2_pf_end_layer_ > kNumEncoderLayers && compute_ced_win_off(tp2_pf_end_layer_ - 1, 0) >= M) --tp2_pf_end_layer_;
    }

    for (int L = loop_start_layer; L < cfg_.end_layer; ++L) {
        // DS41_PREFILL_SLICE: the uncropped Block-SP encoder owns one contiguous residual shard. When
        // layer L-1 fused layer L's attention preamble, its outputs are live as well.
        if (!pp_will_run && L > cfg_.start_layer && sp_active && !sp_cyclic4 && ced_view.cur_off == 0 &&
            share_part_ == nullptr && prefill_slice_due(L)) {
            const size_t ro = static_cast<size_t>(sp_first(M));
            const size_t n = static_cast<size_t>(sp_count(M));
            std::vector<PrefillLiveRegion> live{
                {d_h4_a_ + ro * kHcMult * kHiddenSize, n * kHcMult * kHiddenSize * sizeof(__nv_bfloat16), d_h4_a_, ds41::prefill_slice::kH4RowBytes},
                {d_pre_mix_a_ + ro * kHcMult, n * kHcMult * sizeof(float), d_pre_mix_a_, kHcMult * sizeof(float)}};
            if (attn_carry.attn_input_ready || attn_carry.attn_mhc_coeff_ready || attn_carry.attn_mhc_sinkhorn_done) {
                // The FP8 buffers hold act_row_bytes() columns per decode row.
                live.push_back({d_x_norm_ + ro * kHiddenSize, n * kHiddenSize * sizeof(__nv_bfloat16), d_x_norm_, kHiddenSize * sizeof(__nv_bfloat16)});
                live.push_back({d_act_fp8_ + ro * kHiddenSize, n * kHiddenSize, d_act_fp8_, act_row_bytes()});
                live.push_back({d_act_scale_ + ro * (kHiddenSize / 32), n * (kHiddenSize / 32), d_act_scale_, act_row_bytes() / 32u});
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
        bool glp_pre_applied_l = (L == 20 && (pp_glp_l20_folded || (l20_frontier && glp_hc_fold_layer_active(19))));
        // The compressed KV and index keys of layer 20 come from the norm of rt_mhc_pre_mix_rmsnorm_kernel,
        // as after ping-pong prefill. The fused pre-mix inside the layer adds the four streams in another
        // order and rounds a few BF16 elements differently. A batch of short prompts has no CED, so
        // without this branch it would write other KV bytes here than each prompt alone. The whole prefill
        // class takes it; the CED offsets below stay 0 without CED, so nothing is cropped.
        if (L == 20 && !l20_kv_prewritten && (ced_active || force_prefill_class_active_)) {
            // Layer 20 MUST write compressed KV + index K for ALL M rows BEFORE cropping!
            const int cur_M = M - ced_view.cur_off;
            const int32_t* cur_slots = slot_ids + ced_view.cur_off;
            const int32_t* cur_pos   = positions + ced_view.cur_off;
            if (glp_hc_fold_layer_active(19)) {
                attn_carry.reset();
                if (sp_active) {
                    const int m_sp_stride = sp_stride(cur_M);
                    const int m_sp_valid = sp_count(cur_M);
                    const size_t ro = static_cast<size_t>(sp_first(cur_M));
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
                const int m_sp_stride = sp_stride(cur_M);
                const int m_sp_valid = sp_count(cur_M);
                const size_t ro = static_cast<size_t>(sp_first(cur_M));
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
            if (!l20_capture_frontier(err_out)) return false;

            const int new_off = compute_ced_win_off(20, ced_view.cur_off);
            if (new_off >= M) {
                // Another part of a shared pass may still go on to layer 20.
                if (share_part_ == nullptr && !drain_tp2_pf_prestream(err_out)) return false;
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
                // Cyclic-4 SP exact 0-byte per-layer trim!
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
                    const bool trim_starts = (L >= ced_c4_exit_layer) ||
                        (cyclic_entry_layer(L) &&
                         ((new_off > ced_view.cur_off) || (compute_ced_compute_off(L, new_off) > new_off)));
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
        // Target 3: Even for short prompts (M = 2..128), Layer 39 Q-attn + MoE only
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
                const int agreed_n_tail = (has_dspark() || capture_seed_rows) ? std::min(cur_M, dspark_tail_target) : 0;
                const int local_n_tail  = (d_dspark_seed_taps_ != nullptr) ? std::min(cur_M, dspark_tail_target) : 0;
                const int tail_off      = cur_M - local_n_tail;
                if (L == kNumLayers - 1) {
                    dspark_seed_M = local_n_tail;
                }
                if (sp_active && sp_cyclic4) {
                    const int R = weights_->rank();
                    const int m_sp_stride = ds41::cyclic4_ced::c4_stride(cur_M, sp_ranks());
                    const int m_sp_valid  = ds41::cyclic4_ced::c4_count(ced_view.cur_off, M, R, sp_ranks());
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
                    ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                        ds41::cyclic4_ced::rt_cyclic4_unpack_bf16_rows_kernel<decltype(w)::value><<<ub, 256, 0, stream_>>>(
                            d_o_local_, d_h4_b_, ced_view.cur_off, cur_M, m_sp_stride, kHiddenSize);
                    });
                    rt_sp_scatter_taps_kernel<<<dim3((kHiddenSize + 255) / 256, cur_M), 256, 0, stream_>>>(
                        d_h4_b_, d_tap_slot_dst_,
                        (ced_view.cur_off == 0) ? d_batch_taps_ : nullptr,
                        d_slot_taps_,
                        cur_M, dspark_max_tap_rows_, dspark_num_taps_, ti, kHiddenSize,
                        d_dspark_seed_taps_, tail_off);
                    if (ced_view.cur_off != 0) pass_validity.set_taps_range(0, 0);
                    else pass_validity.set_taps_range(0, cur_M);
                } else if (sp_active) {
                    const int m_sp_stride = sp_stride(cur_M);
                    const int m_sp_valid = sp_count(cur_M);
                    const size_t ro = static_cast<size_t>(sp_first(cur_M));
                    const size_t tap_scratch_cap =
                        static_cast<size_t>(sp_ranks()) * static_cast<size_t>(m_sp_stride) *
                        kHiddenSize * sizeof(__nv_bfloat16);
                    // Collective size depends ONLY on rank-agreed flags (never rank-local d_dspark_seed_taps_!).
                    const auto tap_plan = ds41::packed_sp::plan_tap_gather(
                        slot_ids, positions, cur_M, sp_ranks(), cfg_.max_slots,
                        allow_compact_sp_gather, slice_tails_head, last_only_head, skip_head,
                        /*sp_cyclic4=*/false, ced_view.cur_off,
                        has_dspark(), effective_dspark_win_kv(), capture_seed_rows, dspark_tail_target,
                        dspark_max_tap_rows_, tap_scratch_cap,
                        static_cast<size_t>(kHiddenSize) * sizeof(__nv_bfloat16));
                    if (tap_plan.compact) {
                        const int W = sp_ranks();
                        const int R = weights_->rank();
                        h_compact_tap_rows_ = tap_plan.live_rows;
                        if (!check_cuda(cudaMemcpyAsync(
                                d_tok_to_pairs_, h_compact_tap_rows_.data(),
                                static_cast<size_t>(tap_plan.total_live) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_), "H2D compact_tap_rows", err_out)) {
                            return false;
                        }
                        const size_t tap_q_bytes =
                            static_cast<size_t>(tap_plan.max_live) * kHiddenSize * sizeof(__nv_bfloat16);
                        auto* tap_all_bytes = reinterpret_cast<uint8_t*>(d_o_local_);
                        auto* tap_self = reinterpret_cast<__nv_bfloat16*>(
                            tap_all_bytes + static_cast<size_t>(R) * tap_q_bytes);
                        const int cnt_self = tap_plan.rank_cnt[static_cast<size_t>(R)];
                        if (cnt_self > 0) {
                            rt_sp_compact_mhc_mean_tap_local_kernel<<<dim3((kHiddenSize + 255) / 256, cnt_self), 256, 0, stream_>>>(
                                d_h4_a_,
                                d_tok_to_pairs_ + tap_plan.rank_off[static_cast<size_t>(R)],
                                tap_self,
                                cnt_self, kHiddenSize);
                        }
                        if (!run_sp_allgather_bytes(
                                tap_self,
                                d_o_local_,
                                tap_q_bytes,
                                stream_, err_out)) {
                            return false;
                        }
                        SpCompactRankMeta4 meta{};
                        for (int r = 0; r < 4; ++r) {
                            meta.off[r] = tap_plan.rank_off[static_cast<size_t>(r)];
                            meta.cnt[r] = tap_plan.rank_cnt[static_cast<size_t>(r)];
                        }
                        const int compact_tail_off = cur_M - agreed_n_tail;
                        __nv_bfloat16* compact_seed_dst = (agreed_n_tail > 0) ? d_dspark_seed_taps_ : nullptr;
                        rt_sp_compact_scatter_taps_kernel<<<dim3((kHiddenSize + 255) / 256, tap_plan.max_live, W), 256, 0, stream_>>>(
                            d_o_local_, d_tok_to_pairs_, meta, tap_plan.max_live, d_tap_slot_dst_,
                            (ced_view.cur_off == 0) ? d_batch_taps_ : nullptr,
                            d_slot_taps_,
                            dspark_max_tap_rows_, dspark_num_taps_, ti, kHiddenSize,
                            compact_seed_dst, compact_tail_off);
                        if (ced_view.cur_off == 0) {
                            pass_validity.set_sparse_taps(cur_M, tap_plan.live_rows);
                        } else {
                            pass_validity.set_taps_range(0, 0);
                        }
                    } else {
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
                        if (ced_view.cur_off != 0) pass_validity.set_taps_range(0, 0);
                        else pass_validity.set_taps_range(0, cur_M);
                    }
                } else {
                    rt_capture_mhc_mean_tap_kernel<<<dim3((kHiddenSize + 255) / 256, cur_M), 256, 0, stream_>>>(
                        d_h4_a_, d_tap_slot_dst_,
                        (ced_view.cur_off == 0) ? d_batch_taps_ : nullptr,
                        d_slot_taps_,
                        cur_M, dspark_max_tap_rows_, dspark_num_taps_, ti, kHiddenSize,
                        d_dspark_seed_taps_, tail_off);
                    if (ced_view.cur_off != 0) pass_validity.set_taps_range(0, 0);
                    else pass_validity.set_taps_range(0, cur_M);
                }
            }
        }

        bool suppress_next_fusion =
            glp_post_layer_active(L) ||
            (L + 1 < cfg_.end_layer && glp_hc_fold_layer_active(L)) ||
            // Ping-pong prefill ends after layer 19 and computes the input of layer 20 with
            // unfused BF16 h4_a. The fused layer 19 -> 20 kernel rounds a few elements differently,
            // so no prefill chunk fuses layer 19 -> 20: not a CED chunk, a scoring forward, a batch of
            // short prompts, or a chunk of the prefill class without SP. One rank never has SP: there no text
            // chunk of any size fuses, so that a short continuation (DS41_PREFIX_MICRO_CONT) equals the cold run.
            ((sp_active || force_prefill_class || (binv_prefill && !tp_policy_.sp_prefill)) && L == 19);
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
                    if ((L + 1 >= ced_c4_exit_layer) ||
                        (cyclic_entry_layer(L + 1) &&
                         ((next_win_off > ced_view.cur_off) ||
                          (compute_ced_compute_off(L + 1, next_win_off) > next_win_off)))) {
                        suppress_next_fusion = true;
                    }
                } else if ((L == 23 || L == 27 || L == 31 || L == 35) &&
                           (L == 35 || compute_ced_win_off(L + 1, ced_view.cur_off) > ced_view.cur_off)) {
                    suppress_next_fusion = true;
                }
            } else {
                // Audit P1 #3 + Non-SP exact CED only needs to suppress small-M FFN->next fusion
                // when delta_q_next > 0 (Sinkhorn rows shift) or when mHC regime changes (prefill <-> small-M).
                // Prefill p13e Step 1 already offsets `mix_sp + delta_q * 24`, so L35..L38 fuse cleanly!
                const int next_win_off = compute_ced_win_off(L + 1, off_q_layer);
                const int next_m_win   = M - next_win_off;
                const int next_m_q     = M - compute_ced_compute_off(L + 1, next_win_off);
                const bool cur_prefill_mhc = force_prefill_class ||
                    (ced_force_prefill && (L >= 20) && (env_batch_invariant_exact() > 0 || cur_M_q > 96)) ||
                    (cur_M_q > 128 && !(env_batch_invariant_exact() > 0 && cur_M_q <= 1024));
                const bool next_prefill_mhc = force_prefill_class ||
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
        // When BINV=0 and CED tail shrinks to M_q <= 96 (e.g. L39 M_q=1), allow fast decode
        // kernels in Attention + mHC too (MoE already uses 0-ULP exact p13c for all M <= DS41_PREFILL_MOE_P13C_MAX_M!).
        const bool layer_force_prefill = force_prefill_class ||
            (ced_force_prefill && (L >= 20) &&
             (env_batch_invariant_exact() > 0 || cur_M_q > 96));
        if (sp_active && sp_cyclic4 && is_index_source_layer(L) &&
            ds41::prefill_cqsp64::is_decoder_cqsp64_layer(L)) {
            // Exact lookahead schedule check — skip idx_ag on L20/L24/L28/L32 iff ALL consumers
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
                    w_m, ds41::cyclic4_ced::c4_stride(w_m, sp_ranks()),
                    ds41::cyclic4_ced::c4_stride(q_m, sp_ranks()), max_m_a, weights_->world_size());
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
        const bool last_moe_only = !force_prefill_class && L == kNumLayers - 1 && ds41::p35a::trim_final_moe(
            L, M, env_batch_invariant_exact() > 0,
            ced_active && ced_exact_trim && do_head && last_only_head && cur_M_q == M &&
                positions[M - 1] + 1 == static_cast<int32_t>(prompt_total_len) && env_l39_prefill_tail_trim(),
            sp_active, !out || out->keep_full_logits || out->h_streams4_bf16_out ||
                out->h_final_hidden_bf16_out || out->h_local_logits_out);
        last_prefill_diag_.sp_layers += sp_active ? 1 : 0;
        last_prefill_diag_.c4_layers += (sp_active && sp_cyclic4) ? 1 : 0;
        ds41::ced_tail::Rows tail_rows{};
        if (ced_tail_mask != 0 && ced_active && ced_exact_trim) {
            if ((ced_tail_mask & ds41::ced_tail::kExperts) && sp_active && !sp_cyclic4 && layer_force_prefill) {
                tail_rows.live = M - compute_ced_compute_off(L, ced_view.cur_off);
            }
            if (ced_tail_mask & ds41::ced_tail::kGuess) {
                tail_rows.next = M - compute_ced_compute_off(L + 1, ced_view.cur_off);
            }
        }
        if (!forward_single_layer_impl(L, cur_slots, cur_toks, cur_pos, cur_M, d_h4_a_, d_pre_mix_a_,
                                       attn_carry, next_lw, &next_carry, err_out, kv_src_written, sp_active,
                                       cur_M_q, layer_force_prefill, sp_cyclic4, ced_view.cur_off, last_moe_only,
                                       prompt_stamps ? prompt_stamps + 2 * L : nullptr, short_prompt_lpt,
                                       glp_pre_applied_l, false, nullptr, nullptr, tail_rows)) {
            (void)rejoin_aux_stream_checked(err_out, "forward_tokens layer error aux join");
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

    // Also when the layers ended early: a read ahead that failed fails this forward. A shared pass ends its reads itself,
    // the other prompts still use them.
    if (share_part_ == nullptr && !finish_tp2_prefill_reads(err_out)) return false;
    // Each combination of parts says once on rank 0 what its chunk did, every chunk with DS41_PP_PROFILE=2.
    const bool short_first = short_prefill_ && weights_->rank() == 0 && !(short_prefill_said_ >> short_prefill_ & 1);
    if (short_first) short_prefill_said_ |= 1 << short_prefill_;
    if (short_first || (short_prefill_ && ds41::pp_prof::env_pp_profile_level() >= 2)) {
        const auto& d = last_prefill_diag_;
        std::fprintf(stderr, "[ds41_pp_xray] rank=%d M=%d short=%d sp=%d cyclic=%d block_dec=%d local_idx=%d p24b=%d p24d=%d\n",
                     weights_->rank(), M, short_prefill_, d.sp_layers, d.c4_layers,
                     d.block_decoder, d.block_local_idx, d.block_p24b, d.block_p24d);
    }

    const int final_off = ced_view.cur_off;
    const int final_M   = ced_stopped_early ? 0 : (M - final_off);

    // Exit SP cleanly before post-loop hidden/streams4 capture & LM head (only if still SP and not CED early-stopped!)
    bool compact_final_h4_done = false;
    if (!ced_stopped_early && final_M > 0 && sp_active) {
        if (sp_cyclic4) {
            if (!exit_cyclic4_sp_gather_h4(final_off)) return false;
        } else {
            const size_t h4_b_cap =
                static_cast<size_t>(cfg_.max_batch_tokens) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16);
            const auto h4_plan = ds41::packed_sp::plan_final_h4_gather(
                slot_ids, positions, final_M, sp_ranks(), cfg_.max_slots,
                allow_compact_sp_gather, slice_tails_head, last_only_head, skip_head,
                /*sp_cyclic4=*/false, final_off, h4_b_cap, kSpH4PackRowBytes);
            if (h4_plan.compact) {
                const int W = sp_ranks();
                const int R = weights_->rank();
                h_compact_h4_rows_ = h4_plan.live_rows;
                if (!check_cuda(cudaMemcpyAsync(
                        d_tok_to_pairs_, h_compact_h4_rows_.data(),
                        static_cast<size_t>(h4_plan.total_live) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_), "H2D compact_h4_rows", err_out)) {
                    return false;
                }
                const size_t q_bytes = static_cast<size_t>(h4_plan.max_live) * kSpH4PackRowBytes;
                uint8_t* packed_all = reinterpret_cast<uint8_t*>(d_h4_b_);
                uint8_t* packed_q   = packed_all + static_cast<size_t>(R) * q_bytes;
                const int cnt_self  = h4_plan.rank_cnt[static_cast<size_t>(R)];
                if (cnt_self > 0) {
                    const unsigned int pb = static_cast<unsigned int>(
                        std::min<size_t>(96u, (static_cast<size_t>(cnt_self) * kSpH4PackRowU4 + 255u) / 256u));
                    rt_sp_compact_pack_h4_kernel<<<pb, 256, 0, stream_>>>(
                        d_h4_a_, d_pre_mix_a_,
                        d_tok_to_pairs_ + h4_plan.rank_off[static_cast<size_t>(R)],
                        packed_q, cnt_self);
                }
                if (!run_sp_allgather_bytes(packed_q, packed_all, q_bytes, stream_, err_out)) {
                    return false;
                }
                SpCompactRankMeta4 meta{};
                for (int r = 0; r < 4; ++r) {
                    meta.off[r] = h4_plan.rank_off[static_cast<size_t>(r)];
                    meta.cnt[r] = h4_plan.rank_cnt[static_cast<size_t>(r)];
                }
                const unsigned int ub = static_cast<unsigned int>(
                    std::min<size_t>(96u, (static_cast<size_t>(h4_plan.max_live) * kSpH4PackRowU4 + 255u) / 256u));
                rt_sp_compact_unpack_h4_kernel<<<dim3(ub, W), 256, 0, stream_>>>(
                    packed_all, d_tok_to_pairs_, meta, d_h4_a_, d_pre_mix_a_, h4_plan.max_live, /*skip_src=*/R);
                sp_active = false;
                compact_final_h4_done = true;
                pass_validity.set_sparse_hidden(final_M, h4_plan.live_rows, final_off);
            } else {
                if (!exit_sp_gather_h4(final_M)) return false;
            }
        }
    }

    // Persist collapsed post-L39 hidden state `[5120]` BF16 per batch row & per slot
    if (!ced_stopped_early && final_M > 0) {
        // A terminal CED row keeps its original batch index for slot commits.
        const int remaining = std::max(0, dspark_max_tap_rows_ - final_off);
        if (compact_final_h4_done) {
            const int n_live = static_cast<int>(h_compact_h4_rows_.size());
            rt_capture_last_hidden_indexed_kernel<<<dim3((kHiddenSize + 255) / 256, n_live), 256, 0, stream_>>>(
                d_h4_a_, d_pre_mix_a_, d_tok_to_pairs_, d_tap_slot_dst_,
                remaining ? d_batch_last_hidden_ + static_cast<size_t>(final_off) * kHiddenSize : nullptr,
                d_slot_last_hidden_, n_live, remaining, kHiddenSize);
        } else {
            rt_capture_last_hidden_kernel<<<dim3((kHiddenSize + 255) / 256, final_M), 256, 0, stream_>>>(
                d_h4_a_, d_pre_mix_a_, d_tap_slot_dst_,
                remaining ? d_batch_last_hidden_ + static_cast<size_t>(final_off) * kHiddenSize : nullptr,
                d_slot_last_hidden_, final_M, remaining, kHiddenSize);
            pass_validity.set_hidden_range(final_off, final_off + final_M);
        }
    } else {
        pass_validity.reset_invalid();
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
    // Target 3: On single-slot final prefill chunks (`last_only_head`, no diagnostic
    // outputs), defer `seed_dspark_window_from_taps_dev` until the start of the first decode
    // step (`draft_dspark_block`) so token #1 emits to the client immediately (-1.5..-4 ms TTFT,
    // 100% 0-ULP bit-exact!).
    const int n_dspark_seed = (ced_active && ced_exact_trim)
        ? dspark_seed_M
        : ((!ced_stopped_early && final_M > 0) ? std::min(final_M, kSwaWindow) : 0);
    if (n_dspark_seed > 0 && auto_seed_dspark_win && d_dspark_seed_taps_ != nullptr) {
        const int seed_base = M - n_dspark_seed;
        const bool can_defer_seed =
            defer_dspark_seed_enabled() && do_head && (last_only_head || slice_tails_head) && !ced_stopped_early &&
            share_part_ == nullptr && // one pending seed at most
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

    auto validate_vision_rx_completion = [&]() -> bool {
        vis_scope_guard.drain_vis_plan = false;
        if (active_vis.d_rx_completion == nullptr) return true;
        ds41::vision::VisionRxCompletion h_vcomp{};
        if (cudaMemcpy(&h_vcomp, active_vis.d_rx_completion, sizeof(h_vcomp), cudaMemcpyDeviceToHost) != cudaSuccess ||
            !ds41::vision::vision_rx_completion_valid(h_vcomp, active_vis.rx_expected_seq)) {
            if (err_out) *err_out = "Vision RoCE receive completion mismatch or fault";
            return false;
        }
        return true;
    };

    if (ced_stopped_early) {
        if (!rejoin_aux_stream_checked(err_out, "forward_tokens CED aux join")) return false;
        if (!check_cuda(cudaStreamSynchronize(stream_), "sync forward_tokens", err_out)) return false;
        if (comm_.check_fault && !comm_.check_fault()) {
            if (err_out) *err_out = "TP4 comm/ring fault detected after forward_tokens CED sync";
            return false;
        }
        inflight_win_guard.retire_synced();
        if (!validate_vision_rx_completion()) return false;
        fwd_dma_guard.armed = false;
        l20_publish_capture();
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
        std::vector<int32_t> head_rows;
        if (slice_tails_head) {
            ds41::fork_tail::collect_slice_tail_rows(slot_ids, M, head_rows);
        }
        const bool use_slice_tails =
            slice_tails_head && !head_rows.empty() && static_cast<int>(head_rows.size()) < M;
        const int m_head_start = last_only ? (M - 1) : 0;
        const int M_head = last_only ? 1 : (use_slice_tails ? static_cast<int>(head_rows.size()) : M);

        if (use_slice_tails) {
            for (int base = 0; base < M_head; base += ds41::fork_tail::TailRowMap::kMaxRows) {
                ds41::fork_tail::TailRowMap row_map{};
                const int chunk = ds41::fork_tail::pack_tail_row_chunk(
                    head_rows.data(), M_head, base, row_map);
                rt_mhc_pre_mix_rmsnorm_tail_gather_kernel<<<chunk, 256, 0, stream_>>>(
                    d_h4_a_, d_pre_mix_a_, fnw.data, fnw.dtype,
                    d_x_norm_ + static_cast<size_t>(base) * kHiddenSize,
                    row_map, chunk, kHiddenSize, kRmsNormEps);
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
        std::vector<double> h_scores;
        std::vector<int32_t> h_ids;
        struct EagerHeadDrainGuard {
            Ds41Tp4Runtime* self = nullptr;
            bool armed = true;
            ~EagerHeadDrainGuard() noexcept {
                if (armed && self != nullptr) {
                    if (!self->prefill_slice_abandoning_) {
                        if (self->comm_.abort_transport) self->comm_.abort_transport();
                        else if (self->comm_.poison_ring) self->comm_.poison_ring();
                    }
                    (void)self->rejoin_aux_stream_checked(nullptr, "forward_tokens eager head error aux join");
                    for (cudaStream_t s : {self->s_aux_, self->s_promo_, self->stream_}) {
                        if (s != nullptr && cudaStreamSynchronize(s) != cudaSuccess) {
                            self->mark_teardown_quarantined();
                        }
                    }
                }
            }
        } eager_head_drain_guard{this, true};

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

        const bool needs_all_logits =
            out && (out->h_local_logits_out != nullptr || out->keep_full_logits);
        prepare_lm_head(M_head, needs_all_logits);
        const auto head_path = lm_head_path(M_head, needs_all_logits);

        const bool use_pb_cert_eager =
            pb_cert_ready_ &&
            (out != nullptr && out->keep_full_logits && out->skip_target_sample &&
             !out->disable_pb_cert && out->h_local_logits_out == nullptr) &&
            !last_only_head && !slice_tails_head &&
            (M_head <= ds41::pb_cert::kMaxSupportedM) &&
            (M_head <= logits_buf_rows_) &&
            (hw.dtype == ds41::pack::DTYPE_BF16) &&
            (V_local == pb_cert_head_.layout.V_local);

        if (head_path == ds41::lmhead_g16::HeadPath::kG16) {
            // Own threshold only: the ranks meet later, on the host, so there is no collective to join here.
            if (op_prof_) cudaEventRecord(prof_ev0_, stream_);
            if (!run_lmhead_g16(M_head, /*exchange=*/false, err_out)) return false;
            if (op_prof_) {
                cudaEventRecord(prof_ev1_, stream_);
                cudaEventSynchronize(prof_ev1_);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, prof_ev0_, prof_ev1_);
                op_prof_->lm_head_gemm_ms += static_cast<double>(ms);
            }
        } else if (head_path == ds41::lmhead_g16::HeadPath::kInt8) {
            const auto& ch = *target_int8_head();
            const bool use_lo4_ref = env_cert_split_nibble_lo4_refine();
            if (op_prof_) cudaEventRecord(prof_ev0_, stream_);
            if (!check_cuda(launch_rt_cert_int8_lmhead_pass1(
                    d_x_norm_, ch, d_cert_x_norms_,
                    d_sample_seeds_, d_sample_pos_, d_sample_temps_,
                    d_cert_coarse_, d_cert_best_lb_, d_cert_seed_v_, d_cert_n_surv_,
                    M_head, V_local, kHiddenSize, vocab_off, stream_, false, use_lo4_ref,
                    cert_int8_wide_fused_, nullptr, lmhead_pdl_enabled_),
                    "launch_rt_cert_int8_lmhead_pass1 (eager)", err_out)) {
                return false;
            }
            if (op_prof_) {
                cudaEventRecord(prof_ev1_, stream_);
                cudaEventSynchronize(prof_ev1_);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, prof_ev0_, prof_ev1_);
                op_prof_->lm_head_gemm_ms += static_cast<double>(ms);
                cudaEventRecord(prof_ev0_, stream_);
            }
            if (!check_cuda(launch_rt_cert_int8_lmhead_rescore(
                    d_x_norm_, static_cast<const __nv_bfloat16*>(hw.data), ch, d_cert_x_norms_,
                    d_cert_seed_v_, d_sample_seeds_, d_sample_pos_, d_sample_temps_,
                    d_cert_coarse_, d_cert_best_lb_, d_cert_surv_ids_, d_cert_n_surv_,
                    d_arg_scores_, d_arg_ids_, M_head, V_local, kHiddenSize, vocab_off, stream_,
                    false, use_lo4_ref, 0, cert_int8_wide_fused_, lmhead_pdl_enabled_),
                    "launch_rt_cert_int8_lmhead_rescore (eager)", err_out)) {
                return false;
            }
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
                if (!check_cuda(launch_linear_dense<false, 0>(
                                    d_x_norm_ + static_cast<size_t>(m0) * kHiddenSize,
                                    hw.data, hw.dtype, d_logits_local_, mc, V_local, kHiddenSize, 1.0f, nullptr, stream_),
                                "lm_head dense linear", err_out)) {
                    return false;
                }
                if (op_prof_) {
                    cudaEventRecord(prof_ev1_, stream_);
                    cudaEventSynchronize(prof_ev1_);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, prof_ev0_, prof_ev1_);
                    op_prof_->lm_head_gemm_ms += static_cast<double>(ms);
                    cudaEventRecord(prof_ev0_, stream_);
                }

                if (!skip_target_sample_eager) {
                    rt_lm_head_local_argmax_kernel<false><<<mc, 256, 0, stream_>>>(
                        d_logits_local_, d_sample_seeds_ + m0, d_sample_pos_ + m0, d_sample_temps_ + m0,
                        d_arg_scores_ + m0, d_arg_ids_ + m0, mc, V_local, vocab_off, d_x_norm_ + static_cast<size_t>(m0) * kHiddenSize);
                    if (!check_cuda(cudaPeekAtLastError(), "rt_lm_head_local_argmax_kernel", err_out)) {
                        return false;
                    }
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

        if (!rejoin_aux_stream_checked(err_out, "forward_tokens head aux join")) return false;
        const bool tetris_eager_decode_ok =
            (!sp_active && !ced_force_prefill && !ced_active && !force_prefill_class);
        if (skip_target_sample_eager) {
            if (!sync_forward(tetris_eager_decode_ok, "sync forward_tokens")) {
                return false;
            }
            eager_head_drain_guard.armed = false;
            if (tetris_eager_decode_ok && tetris_step_tap_mask != 0u) {
                tetris_last_m_ = M;
                tetris_last_tap_mask_ = tetris_step_tap_mask;
            }
            if (comm_.check_fault && !comm_.check_fault()) {
                if (err_out) *err_out = "TP4 comm/ring fault detected after forward_tokens sync";
                return false;
            }
            if (!validate_vision_rx_completion()) return false;
            if (out) out->sampled.clear();
            inflight_win_guard.retire_synced();
            fwd_dma_guard.armed = false;
            publish_batch_row_state(M, pass_validity);
            return true;
        }
        // A terminal prompt needs just one candidate. Use the same
        // rank-ordered byte gather as decode, then reproduce both host
        // hypercube comparisons after the existing sync. M>=16 ensures
        // room for four candidates in the pinned max_M staging buffer.
        const bool ring_prompt = last_only && M >= 16 && M <= 128 && prompt_total_len &&
            weights_->world_size() > 1 &&
            gpu_merge_comm_ready(weights_->world_size(), static_cast<bool>(comm_.allgather_decode_bytes),
                                 comm_.allgather_decode_bytes_graph_capturable) &&
            graph_ring_argmax_;
        const bool packed = M_head <= kDecodeGraphMaxM;
        if (packed) {
            // ring_prompt reduces before the host sees the candidate, so fold the slot's state
            // fault in here. The other paths fold it in on the host after the sync below.
            rt_lm_head_pack_arg_cands_kernel<<<(M_head + 31) / 32, 32, 0, stream_>>>(
                d_arg_scores_, d_arg_ids_, d_lm_arg_local_, M_head,
                ring_prompt ? fault_slot_arr() + slot_ids[M - 1] : nullptr,
                ring_prompt ? slot_cleared_seq_at(slot_ids[M - 1]) : 0u);
            if (!check_cuda(cudaPeekAtLastError(), "rt_lm_head_pack_arg_cands_kernel (eager)", err_out)) {
                return false;
            }
            if (ring_prompt && !comm_.allgather_decode_bytes(
                    d_lm_arg_local_, d_lm_arg_gather_, sizeof(DistributedArgmaxCandidate), stream_)) {
                if (err_out) *err_out = "TP4 prompt argmax gather failed";
                return false;
            }
            if (!check_cuda(cudaMemcpyAsync(h_lm_arg_out_, ring_prompt ? d_lm_arg_gather_ : d_lm_arg_local_,
                    (ring_prompt ? weights_->world_size() : M_head) * sizeof(DistributedArgmaxCandidate),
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
        eager_head_drain_guard.armed = false;
        if (tetris_eager_decode_ok && tetris_step_tap_mask != 0u) {
            tetris_last_m_ = M;
            tetris_last_tap_mask_ = tetris_step_tap_mask;
        }
        if (comm_.check_fault && !comm_.check_fault()) {
            if (err_out) *err_out = "TP4 comm/ring fault detected after forward_tokens sync";
            return false;
        }
        if (!validate_vision_rx_completion()) return false;

        auto* cands = h_lm_arg_out_;
        if (ring_prompt) {
            cands[0] = p36a::prompt_winner(cands, weights_->rank(), weights_->world_size());
        } else if (!packed) {
            for (int i = 0; i < M_head; ++i) cands[i] = {h_scores[i], h_ids[i], 0};
        }
        if (!ring_prompt) {
            for (int i = 0; i < M_head; ++i) {
                const int m = use_slice_tails ? head_rows[static_cast<size_t>(i)] : (m_head_start + i);
                if (slot_state_faulted_at(slot_ids[m], positions[m])) {
                    cands[i].score = ds41::numeric_guard::fault_score();
                }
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
        inflight_win_guard.retire_synced();
        fwd_dma_guard.armed = false;
        l20_publish_capture();
        publish_batch_row_state(M, pass_validity);
        return true;
    }

    if (!rejoin_aux_stream_checked(err_out, "forward_tokens no-head aux join")) return false;
    if (!sync_forward(!sp_active && !ced_force_prefill && !ced_active && !force_prefill_class,
                      "sync forward_tokens", false)) {
        return false;
    }
    if (comm_.check_fault && !comm_.check_fault()) {
        if (err_out) *err_out = "TP4 comm/ring fault detected after forward_tokens no-head sync";
        return false;
    }
    inflight_win_guard.retire_synced();
    if (!validate_vision_rx_completion()) return false;
    fwd_dma_guard.armed = false;
    l20_publish_capture();
    publish_batch_row_state(M, pass_validity);
    return true;
}

bool Ds41Tp4Runtime::forward_tokens_paired_32k(
    const int32_t* slot_ids,
    const int32_t* token_ids,
    const int32_t* positions,
    int chunk0_tokens,
    int chunk1_tokens,
    const ds41::SampleParams* sample_params,
    ForwardOutput* out,
    std::string* err_out,
    uint32_t prompt_total_len
) {
    if (!initialized_) {
        if (err_out) *err_out = "Ds41Tp4Runtime not initialized";
        return false;
    }
    if (comm_.wake_proxy) comm_.wake_proxy();
    if (c1_moe_pdl_redasync_fatal_) {
        if (err_out) *err_out = "C1 MoE PDL red.async runtime poisoned after unrecoverable dispatch failure";
        return false;
    }
    if (nvme_offload_active_ && nvme_offload_is_faulted()) {
        if (err_out) *err_out = "NVMe offload runtime faulted (fail-closed)";
        return false;
    }
    if (mhc_recovery_fatal_) {
        if (err_out) *err_out = "Fatal mHC side-stream/wave recovery state: runtime must be re-initialized";
        return false;
    }
    if (aux_stream_drain_failed_) {
        if (!rejoin_aux_stream_checked(err_out, "forward_tokens_paired_32k entry")) return false;
    }
    if (async_ckpt_faulted_ || async_ckpt_fsm_.active) {
        if (!finish_pending_async_checkpoint(err_out)) return false;
    }
    if (pair_times_) pair_clock_.enter(ds41::prefill_run::PairClock::Clock::now());
    struct ForwardPrefillScopeGuard {
        bool& flag;
        bool prev;
        explicit ForwardPrefillScopeGuard(bool& f) noexcept : flag(f), prev(f) { flag = true; }
        ~ForwardPrefillScopeGuard() noexcept { flag = prev; }
    } prefill_scope_guard{forward_is_prefill_};
    const int M1 = chunk0_tokens;
    const int M2 = chunk1_tokens;
    const int M_pair = M1 + M2;
    if (M1 <= 0 || M2 <= 0 || M1 > cfg_.max_batch_tokens || M2 > cfg_.max_batch_tokens ||
        !slot_ids || !token_ids || !positions) {
        if (err_out) *err_out = "Invalid forward_tokens_paired_32k arguments";
        return false;
    }
    if (!tp2_ws_claim(ds41::tp2_ws::kAllRows, err_out)) return false;
    const Tp2WsPass ws_pass(*this, M_pair);
    if (pre_think_ckpt_enabled_) {
        arm_pre_think_capture(slot_ids, token_ids, positions, M_pair, prompt_total_len, out);
    }

    auto quarantine_and_reset_slot = [&]() noexcept {
        if (comm_.abort_transport) comm_.abort_transport();
        else if (comm_.poison_ring) comm_.poison_ring();
        for (cudaStream_t s : {s_mhc_, s_early_, s_aux_, s_promo_, s_w2_, comm_stream_, stream_}) {
            if (s != nullptr && cudaStreamSynchronize(s) != cudaSuccess) {
                mark_teardown_quarantined();
            }
        }
        const int sl = (slot_ids != nullptr && M_pair > 0) ? slot_ids[0] : -1;
        // P1-4: Advance fault_seq_ and write exact fault_seq_ so clear_slot_state_fault(sl)
        // cleanly clears quarantine without leaving stale fault_seq_ + 1 behind!
        record_host_slot_fault(sl);
        if (sl >= 0 && sl < cfg_.max_slots) {
            (void)kv_pool_.reset_slot(sl);
        }
        paired_32k_diag_.last_l20_disp = ds41::paired_32k::L20Disposition::kFaulted;
    };

    auto fallback_sequential = [&]() -> bool {
        if (engram_.finish_prefetch) {
            engram_.finish_prefetch();
        }
        ForwardOutput c0_out{};
        c0_out.skip_lm_head = true;
        if (!forward_tokens(slot_ids, token_ids, positions, M1, nullptr, &c0_out,
                            nullptr, nullptr, err_out, prompt_total_len)) {
            return false;
        }
        if (!forward_tokens(slot_ids + M1, token_ids + M1, positions + M1, M2,
                            sample_params ? (sample_params + M1) : nullptr, out,
                            nullptr, nullptr, err_out, prompt_total_len)) {
            // P1-4: Chunk 0 already mutated KV; clean up & quarantine slot if Chunk 1 fails!
            quarantine_and_reset_slot();
            return false;
        }
        return true;
    };

    const bool has_pending_vis = vision_enabled_ && (pending_vision_inject_.num_embeds > 0u || pending_vision_class_);
    const bool ced_env_on = []() noexcept -> bool {
        const char* e = std::getenv("DS41_CED_PREFILL");
        return (!e || e[0] == '\0' || std::atoi(e) != 0);
    }();
    const bool ced_exact_trim = []() noexcept -> bool {
        const char* e = std::getenv("DS41_CED_EXACT_TRIM");
        return (!e || e[0] == '\0' || std::atoi(e) != 0);
    }();
    const bool sp_env_on = []() noexcept -> bool {
        const char* e = std::getenv("DS41_SP_PREFILL");
        return (!e || e[0] == '\0' || std::atoi(e) != 0);
    }();

    bool contiguous_single_slot = (M_pair > 1);
    for (int m = 1; m < M_pair && contiguous_single_slot; ++m) {
        if (slot_ids[m] != slot_ids[0] || positions[m] != positions[0] + m) {
            contiguous_single_slot = false;
        }
    }
    const auto& fnw = weights_->final_norm();
    const auto& hw  = weights_->head_weight();
    const bool skip_head = (out && out->skip_lm_head);
    const bool do_head = cfg_.run_lm_head && !skip_head && fnw.valid() && hw.valid();
    const bool last_only_head =
        (out && out->lm_head_last_row_only && M2 > 1 &&
         (out->h_local_logits_out == nullptr || out->h_local_logits_rows == 1));
    const bool has_diag_out = (out != nullptr) &&
        (out->h_streams4_bf16_out != nullptr || out->h_final_hidden_bf16_out != nullptr ||
         out->keep_full_logits ||
         (out->h_local_logits_out != nullptr && (!last_only_head || out->h_local_logits_rows != 1)));

    // Pre-gather CQSP-64 encoder weights once across all ranks before checking readiness / arming RoCE.
    if (sp_env_on && comm_.sp_prefill_enabled && tp_policy_.cqsp64_gather &&
        enc_cqsp64_needs_lazy_gather_ && cfg_.start_layer < kNumEncoderLayers && env_enc_cqsp64()) {
        bool cq_fatal = false;
        (void)ensure_enc_cqsp64_sharded_gathered(err_out, &cq_fatal);
        if (cq_fatal) return false;
    }
    if (sp_env_on && comm_.sp_prefill_enabled && tp_policy_.cqsp64_gather &&
        dec_cqsp64_needs_lazy_gather_ && cfg_.end_layer > kNumEncoderLayers &&
        ds41::prefill_cqsp64::env_dec_cqsp64_enabled()) {
        bool cq_fatal = false;
        (void)ensure_dec_cqsp64_sharded_gathered(err_out, &cq_fatal);
        if (cq_fatal) return false;
    }

    const bool ced_active =
        ced_env_on && (prompt_total_len > 0u) && contiguous_single_slot &&
        (cfg_.start_layer == 0) && (cfg_.end_layer == kNumLayers) &&
        (!do_head || last_only_head) &&
        (positions[M_pair - 1] < static_cast<int32_t>(prompt_total_len));
    const int sp_min_m = ds41::prefix_resume::sp_min_rows_from_env(env_batch_invariant_exact() > 0, sp_ranks());
    const bool sp_active =
        sp_env_on && comm_.sp_prefill_enabled && (tp2_lm_ready_ || split_prefill_ok()) &&
        static_cast<bool>(comm_.reducescatter_f32_to_bf16) &&
        static_cast<bool>(comm_.allgather_bytes) &&
        static_cast<bool>(comm_.alltoall_bytes) &&
        (comm_stream_ != nullptr) && env_sp_wo_a2a() &&
        (M2 >= sp_min_m);

    const int inter_pp = static_cast<int>(
        ds41::tp::moe_inter_range(weights_->rank(), weights_->world_size()).size()); // 576, or 768 of three

    const char* local_reject_reason = "none";
    bool local_ok = true;
    auto reject_if = [&](bool bad, const char* reason) {
        if (local_ok && bad) {
            local_ok = false;
            local_reject_reason = reason;
        }
    };
    reject_if(!paired_32k_enabled_, "flag_off");
    if (nvme_offload_active_) {
#ifdef DS41_TP2_PREFILL_WAVE_LM_INCLUDED
        const auto offload_spec = nvme_spec();
        if (tp_policy_.nvme_offload && offload_spec.active &&
            ds41::tp2_wave_lm::env_tp2_prefill_layer_major() &&
            ds41::tp2_wave_lm::env_tp2_prefill_eid_wave()) {
            const int H = kHiddenSize;
            const int H4 = kHcMult * H;
            const int R = weights_->rank();
            const int W_lm = weights_->world_size();
            const int max_m_cfg = cfg_.max_batch_tokens;
            const int max_m_pad4 = ((max_m_cfg + 3) / 4) * 4;
            const int sp_stride_max = sp_stride(max_m_cfg);
            const bool use_enc_cqsp64 = tp2_lm_cqsp64_on();
            const size_t h4_a_b    = static_cast<size_t>(max_m_pad4) * H4 * sizeof(__nv_bfloat16);
            const size_t h4_b_b    = h4_a_b;
            const size_t sub_out_b = static_cast<size_t>(max_m_pad4) * H * sizeof(float);
            const size_t act_fp8_b = static_cast<size_t>(max_m_pad4) * static_cast<size_t>(std::max(8192, ds41::tp::max_attn_shard(W_lm).heads * kHeadDim));
            const auto lm_plan = ds41::tp2_wave_lm::plan_tp2_layer_major_superchunk(
                M_pair, ds41::paired_32k::kFullChunkTokens,
                pf_scratch_arena_bytes_, h4_a_b, h4_b_b, sub_out_b,
                /*resident_decoders=*/(prefill_slice_cuts_ != nullptr) ? 1 : 0,
                use_enc_cqsp64, act_fp8_b);

            const size_t tk_slot_b    = ds41::tp2_wave_lm::align_up_sz(static_cast<size_t>(sp_stride_max) * kIndexTopK * sizeof(int32_t), 256u);
            const size_t tkn_slot_b   = ds41::tp2_wave_lm::align_up_sz(static_cast<size_t>(sp_stride_max) * sizeof(int32_t), 256u);
            const size_t meta_slot_b  = ds41::tp2_wave_lm::align_up_sz(static_cast<size_t>(max_m_pad4) * sizeof(int32_t), 256u);
            const size_t tk_save_tot  = 2u * (tk_slot_b + tkn_slot_b);
            const size_t save_tot     = tk_save_tot + 2u * 3u * meta_slot_b;
            const size_t q_local_b    = ds41::tp2_wave_lm::align_up_sz(
                static_cast<size_t>(max_m_pad4 + 4) * static_cast<size_t>(ds41::tp::max_attn_shard(W_lm).heads) * kHeadDim * sizeof(__nv_bfloat16), 256u);
            const size_t o_local_end  = q_local_b + q_local_b;

            bool tp2_ok = true;
            const char* tp2_reason = "none";
            auto tp2_reject = [&](bool bad, const char* r) {
                if (tp2_ok && bad) {
                    tp2_ok = false;
                    tp2_reason = r;
                }
            };
            tp2_reject(!paired_32k_enabled_, "flag_off");
            tp2_reject(!lm_plan.valid, lm_plan.reject_reason);
            tp2_reject(lm_plan.num_subchunks != 2, "only_s2_enabled");
            tp2_reject(!use_enc_cqsp64, "cqsp64_or_inline_win_prev_off");
            tp2_reject(M1 != ds41::paired_32k::kFullChunkTokens, "chunk0_not_16k");
            tp2_reject(M2 < ds41::paired_32k::kMinSecondChunkTokens || M2 > ds41::paired_32k::kFullChunkTokens, "chunk1_out_of_range");
            tp2_reject(!contiguous_single_slot, "not_contiguous_single_slot");
            tp2_reject((positions[0] % ds41::paired_32k::kFullChunkTokens) != 0, "unaligned_pos0");
            tp2_reject(has_pending_vis, "vision_active");
            tp2_reject(has_diag_out, "diag_output_requested");
            tp2_reject(prefill_slice_cuts_ != nullptr, "slice_active");
            tp2_reject(kv_pool_.has_active_fork(), "fork_active");
            tp2_reject(kv_pool_.resume_redirect_armed(slot_ids[0]), "resume_redirect_armed");
            tp2_reject(!cfg_.run_embed || !ced_active || !sp_active, "ced_or_sp_inactive");
            tp2_reject(glp_steers_range(0, kNumEncoderLayers), "glp_active"); // this pass has none of the GLP hooks
            tp2_reject(!static_cast<bool>(comm_.allgather_host_small), "no_host_allgather");
            tp2_reject(d_pf_scratch_arena_ == nullptr || d_h4_a_ == nullptr || d_h4_b_ == nullptr ||
                       d_sub_out_ == nullptr || d_sub_out_bf16_ == nullptr ||
                       d_pre_mix_a_ == nullptr || d_pre_mix_b_ == nullptr ||
                       d_hc_post_ == nullptr || d_hc_comb_ == nullptr ||
                       d_hc_mixes_ == nullptr || d_x_norm_ == nullptr ||
                       d_act_fp8_ == nullptr || d_act_scale_ == nullptr ||
                       d_router_raw_ == nullptr || d_router_eids_ == nullptr || d_router_rw_ == nullptr ||
                       d_shared_act_fp8_ == nullptr || d_shared_act_sc_ == nullptr ||
                       d_comp_topk_ == nullptr || d_comp_topk_n_ == nullptr ||
                       d_moe_act_fp8_ == nullptr || d_moe_act_sc_ == nullptr ||
                       tp2_slot_table_host_ == nullptr || tp2_doorbell_host_ == nullptr ||
                       d_tp2_work_ctrs_ == nullptr || d_tp2_pf_slot_ptrs_ == nullptr ||
                       d_tp2_pf_num_sub_ == nullptr || d_tp2_hot_active_ptrs_ == nullptr ||
                       h_tp2_pf_num_active_ == nullptr || h_tp2_pf_active_exp_ == nullptr ||
                       h_tp2_pf_num_sub_ == nullptr ||
                       tp2_pf_bank_ev_[0] == nullptr || tp2_pf_bank_ev_[1] == nullptr ||
                       tp2_prefill_bank_slots_ == 0u || tp2_expb_byte_offsets_.empty(),
                       "missing_tp2_lm_scratch");
            tp2_reject(lm_plan.arena_ffn_phase1_end + save_tot >
                       std::min(o_local_end, lm_plan.arena_ffn_phase2_begin),
                       "o_local_tail_no_topk_space");
            tp2_reject(!tp2_lm_layers_ready(), "tp2_lm_layer_not_ready");

            uint64_t tp2_agree = ds41::paired_32k::fold_u64_fnv1a(14695981039346656037ULL, 0x5450324C4D303032ULL);
            tp2_agree = ds41::paired_32k::fold_u64_fnv1a(tp2_agree, static_cast<uint64_t>(M1));
            tp2_agree = ds41::paired_32k::fold_u64_fnv1a(tp2_agree, static_cast<uint64_t>(M2));
            tp2_agree = ds41::paired_32k::fold_u64_fnv1a(tp2_agree, static_cast<uint64_t>(tp2_prefill_bank_slots_));
            tp2_agree = ds41::paired_32k::fold_u64_fnv1a(tp2_agree, use_enc_cqsp64 ? 1ULL : 0ULL);
            tp2_agree = ds41::paired_32k::fold_u64_fnv1a(
                tp2_agree, ds41::tp2_wave_lm::env_tp2_prefill_bank0_prestream() ? 1ULL : 0ULL);
            if (tp2_agree == 0ULL) tp2_agree = 1ULL;

            // Trap 1: Early TP=2 vote & return strictly BEFORE TP=4 p32k_scratch_ready_ checks!
            const auto tp2_vote = cluster_vote_ranks(
                tp2_ok, tp2_ok ? tp2_agree : ds41::paired_32k::kBootAgreeTag);
            if (!tp2_vote.transport_ok) {
                if (err_out) *err_out = "Fatal TP=2 Layer-Major vote transport failure";
                return false;
            }
            if (!tp2_ok || !tp2_vote.accepted) {
                const uint64_t fb_count = ++paired_32k_diag_.fallback_invocations;
                paired_32k_diag_.last_l20_disp        = ds41::paired_32k::L20Disposition::kFallbackSequential;
                paired_32k_diag_.last_fallback_reason = tp2_ok ? "cluster_vote_rejected" : tp2_reason;
                paired_32k_diag_.last_m1              = M1;
                paired_32k_diag_.last_m2              = M2;
                if (R == 0 && (fb_count <= 3ULL || (fb_count & (fb_count - 1ULL)) == 0ULL)) {
                    std::fprintf(stderr,
                        "[ds41_tp2_lm] rank=0 fallback to sequential (M1=%d M2=%d reason=%s count=%llu)\n",
                        M1, M2, paired_32k_diag_.last_fallback_reason, static_cast<unsigned long long>(fb_count));
                }
                return fallback_sequential();
            }

            // Execute S=2 (32K) Layer-Major Super-Chunk Encoder across L0..L19!
            ++paired_32k_diag_.paired_invocations;
            paired_32k_diag_.last_fallback_reason = "none";
            paired_32k_diag_.last_m1              = M1;
            paired_32k_diag_.last_m2              = M2;
            for (int m = 0; m < M_pair; ++m) {
                if (slot_ids[m] < 0 || slot_ids[m] >= cfg_.max_slots || positions[m] < 0 || positions[m] >= cfg_.max_model_len) {
                    if (err_out) *err_out = "Out-of-range slot_id or position in TP=2 Layer-Major";
                    return false;
                }
            }
            if (engram_.finish_prefetch) engram_.finish_prefetch();
            if (has_pending_dspark_seed() && !flush_pending_dspark_seed(err_out)) return false;
            invalidate_batch_row_state();
            if (hfd_upd_pending_ && ev_hfd_upd_done_ != nullptr) {
                if (!check_cuda(cudaStreamWaitEvent(stream_, ev_hfd_upd_done_, 0),
                                "wait HFD before TP=2 LM", err_out)) return false;
                hfd_upd_pending_ = false;
            }
            log_new_faults();
            ++fault_seq_;

            auto fail_tp2_lm = [&]() -> bool {
                (void)drain_tp2_pf_prestream();
                quarantine_and_reset_slot();
                return false;
            };

            // Quiesce any trailing decode doorbell & GPU staging release before touching prefill banks.
            if (!tp2_quiesce_decode(err_out)) return fail_tp2_lm();

            tp2_begin_seed_chunk(slot_ids, positions, M_pair);

            constexpr int kS = 2;
            const int sub_off[kS]       = {0, M1};
            const int sub_m[kS]         = {M1, M2};
            const int sub_sp_stride[kS] = {sp_stride(M1), sp_stride(M2)};
            const int sub_sp[kS]        = {sp_count(M1), sp_count(M2)};
            const size_t sub_sp_ro[kS]  = {
                static_cast<size_t>(R) * static_cast<size_t>(sub_sp_stride[0]),
                static_cast<size_t>(R) * static_cast<size_t>(sub_sp_stride[1])
            };
            if (!weights_->embed_bound()) {
                if (err_out) *err_out = "embed.weight not bound";
                return false;
            }

            // Per-sub-chunk persistent SP slices (0 B extra permanent RAM).
            __nv_bfloat16* sc_h4[kS] = {
                d_h4_a_ + lm_plan.subchunks[0].h4_range.begin / sizeof(__nv_bfloat16),
                d_h4_a_ + lm_plan.subchunks[1].h4_range.begin / sizeof(__nv_bfloat16)
            };
            float* sc_pm_a[kS]    = {d_pre_mix_a_, d_pre_mix_a_ + static_cast<size_t>(sp_stride_max) * kHcMult};
            float* sc_pm_b[kS]    = {d_pre_mix_b_, d_pre_mix_b_ + static_cast<size_t>(sp_stride_max) * kHcMult};
            float* sc_post[kS]    = {d_hc_post_,   d_hc_post_   + static_cast<size_t>(sp_stride_max) * kHcMult};
            float* sc_comb[kS]    = {d_hc_comb_,   d_hc_comb_   + static_cast<size_t>(sp_stride_max) * 16u};
            float* sc_moe_out[kS] = {
                d_sub_out_,
                reinterpret_cast<float*>(d_pf_scratch_arena_ + lm_plan.subchunks[1].moe_out_range.begin)
            };
            uint8_t* sc_p1[kS] = {
                d_pf_scratch_arena_ + lm_plan.subchunks[0].ffn_phase1_range.begin,
                d_pf_scratch_arena_ + lm_plan.subchunks[1].ffn_phase1_range.begin
            };
            uint8_t* sc_p2[kS] = {
                d_pf_scratch_arena_ + lm_plan.subchunks[0].ffn_phase2_range.begin,
                d_pf_scratch_arena_ + lm_plan.subchunks[1].ffn_phase2_range.begin
            };
            const size_t tk_base_off = lm_plan.arena_ffn_phase1_end;
            int32_t* sc_tk_save[kS]  = {
                reinterpret_cast<int32_t*>(d_pf_scratch_arena_ + tk_base_off),
                reinterpret_cast<int32_t*>(d_pf_scratch_arena_ + tk_base_off + tk_slot_b + tkn_slot_b)
            };
            int32_t* sc_tkn_save[kS] = {
                reinterpret_cast<int32_t*>(d_pf_scratch_arena_ + tk_base_off + tk_slot_b),
                reinterpret_cast<int32_t*>(d_pf_scratch_arena_ + tk_base_off + tk_slot_b + tkn_slot_b + tk_slot_b)
            };
            int32_t* const d_csr_blk =
                reinterpret_cast<int32_t*>(d_pf_scratch_arena_ + lm_plan.arena_moe_out_bytes);

            const int c1_win_tail = ced_exact_trim ? ced_exact_win_tail_for_layer(20) : ced_keep_tail_for_layer(20);
            const int c1_min_pos  = (c1_win_tail > 0) ? std::max(0, static_cast<int>(prompt_total_len) - c1_win_tail) : 0;
            const int c1_new_off  = c1_min_pos - positions[M1];
            const bool c1_early_exit = (!do_head && c1_new_off >= M2);

            // Slots, positions and tokens of both chunks stay on the device. The chunks take turns in d_slot_ids_,
            // d_positions_ and d_token_ids_, and refilling one pinned buffer would race with its queued copy.
            int32_t* const d_meta[3]       = {d_slot_ids_, d_positions_, d_token_ids_};
            const int32_t* const h_meta[3] = {slot_ids, positions, token_ids};
            auto sub_meta = [&](int s, int k) {
                return reinterpret_cast<int32_t*>(d_pf_scratch_arena_ + tk_base_off + tk_save_tot +
                                                  static_cast<size_t>(3 * s + k) * meta_slot_b);
            };
            for (int s = 0; s < kS; ++s) {
                for (int k = 0; k < 3; ++k) {
                    if (!check_cuda(cudaMemcpyAsync(sub_meta(s, k), h_meta[k] + sub_off[s],
                                                    static_cast<size_t>(sub_m[s]) * sizeof(int32_t),
                                                    cudaMemcpyHostToDevice, stream_), "tp2_lm meta H2D", err_out)) {
                        return fail_tp2_lm();
                    }
                }
            }
            auto bind_sub_meta = [&](int s) -> bool {
                for (int k = 0; k < 3; ++k) {
                    if (!check_cuda(cudaMemcpyAsync(d_meta[k], sub_meta(s, k),
                                                    static_cast<size_t>(sub_m[s]) * sizeof(int32_t),
                                                    cudaMemcpyDeviceToDevice, stream_), "tp2_lm meta", err_out)) {
                        return false;
                    }
                }
                return true;
            };

            // Trap 2: Embed ONLY rank R's SP slice per sub-chunk, passing nullptr for d_comp_topk_n_!
            if (!check_cuda(cudaMemsetAsync(d_cand_count_, 0, static_cast<size_t>(max_m_pad4) * sizeof(int32_t), stream_),
                            "tp2_lm zero cand_count", err_out)) {
                return fail_tp2_lm();
            }
            for (int s = 0; s < kS; ++s) {
                if (!bind_sub_meta(s)) return fail_tp2_lm();
                if (sub_sp[s] > 0 &&
                    !launch_embed_mhc_init(token_ids + sub_off[s] + sub_sp_ro[s], d_token_ids_ + sub_sp_ro[s],
                                           sc_h4[s], sc_pm_a[s], sub_sp[s], nullptr, nullptr, err_out)) {
                    return fail_tp2_lm();
                }
            }
            if (!check_cuda(cudaGetLastError(), "tp2_lm embed", err_out)) return fail_tp2_lm();

            tp2_pf_end_layer_ = c1_early_exit ? kNumEncoderLayers : cfg_.end_layer;

            auto build_csr_for_buf = [&](const int32_t* eids_dev, const float* rw_dev, int m_rows) -> bool {
                const int n_pairs = m_rows * kTopK;
                rt_moe_pack_csr_hist_kernel<<<kCsrParallelBlocks, 256, 0, stream_>>>(
                    eids_dev, n_pairs, d_csr_blk);
                rt_moe_pack_csr_scan_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                    d_csr_blk, d_active_exp_, d_expert_offs_, d_num_active_,
                    0, nullptr, nullptr, nullptr);
                rt_moe_pack_csr_scatter_kernel<<<kCsrParallelBlocks, 256, 0, stream_>>>(
                    eids_dev, rw_dev, n_pairs, d_csr_blk,
                    d_expert_rows_, d_pair_rw_, d_tok_to_pairs_, d_pair_slot_);
                return check_cuda(cudaGetLastError(), "tp2_lm build_csr", err_out);
            };

            std::array<Tp2PrefillChunk, kS> chunks{};

            // mHC projection and input of one sublayer for the rows of this rank, with the kernels of
            // forward_single_layer_impl: hi, mid and lo have their own accumulators and the sum has the split-40 order.
            // rt_mhc_project_fused_large_f32_kernel adds all three into one accumulator and rounds differently.
            auto project_mhc = [&](int s, const DenseTensorView& fn, const __nv_bfloat16* hilo,
                                   const DenseTensorView& scale, const DenseTensorView& base,
                                   const DenseTensorView& norm, const float* pre_mix, float* next_pre_mix) {
                const int rows       = sub_sp[s];
                const auto* norm_w   = static_cast<const __nv_bfloat16*>(norm.data);
                __nv_bfloat16* x_sp  = d_x_norm_ + sub_sp_ro[s] * H;
                uint8_t* fp8_sp      = d_act_fp8_ + sub_sp_ro[s] * H;
                uint8_t* sc_sp       = d_act_scale_ + sub_sp_ro[s] * (H / 32);
                if (mhc_onthefly_fp32_) {
                    rt_mhc_project_and_pre_mix_fused_hilo_kernel<true><<<(rows + 15) / 16, 128, 0, stream_>>>(
                        sc_h4[s], pre_mix, fn.data, norm_w, d_hc_mixes_, x_sp, fp8_sp, sc_sp,
                        rows, H, kRmsNormEps, /*write_x_norm=*/1);
                } else {
                    rt_mhc_project_and_pre_mix_fused_hilo_kernel<false><<<(rows + 15) / 16, 128, 0, stream_>>>(
                        sc_h4[s], pre_mix, hilo, norm_w, d_hc_mixes_, x_sp, fp8_sp, sc_sp,
                        rows, H, kRmsNormEps, /*write_x_norm=*/1);
                }
                rt_mhc_split_sinkhorn_kernel<<<rows, 16, 0, stream_>>>(
                    d_hc_mixes_, scale.data, scale.dtype, base.data, base.dtype,
                    next_pre_mix, sc_post[s], sc_comb[s], rows);
            };

            // Layer-Major S=2 Encoder Loop (L = 0..19): ONE NVMe wave sweep per layer across 32K tokens!
            for (int L = 0; L < kNumEncoderLayers; ++L) {
                const LayerWeights& lw = weights_->layer(L);
                const int I_shared = lw.shared_w1.rows;
                const bool is_idx_src = is_index_source_layer(L);

                // Phase 1: Per-sub-chunk Engram + Attention + mHC + Router + MoE-AG -> ffn_phase1_range
                for (int s = 0; s < kS; ++s) {
                    const int M_s     = sub_m[s];
                    const int M_sp_s  = sub_sp[s];
                    const int M_sps   = sub_sp_stride[s];
                    const size_t sp_ro = sub_sp_ro[s];
                    const int32_t* s_slots = slot_ids + sub_off[s];
                    const int32_t* s_toks  = token_ids + sub_off[s];
                    const int32_t* s_pos   = positions + sub_off[s];

                    // Trap 5: reset per-sub-chunk inline window & physical top-k caches!
                    topk_phys_resolved_src_   = -1;
                    cqsp64_phys_resolved_src_ = -1;
                    p15k_phys_topk_ptr_       = nullptr;
                    p15k_phys_resolved_src_   = -1;
                    inline_win_p0_            = s_pos[0];
                    struct LmWinResetGuard {
                        int32_t& win_p0;
                        ~LmWinResetGuard() noexcept { win_p0 = -1; }
                    } lm_win_guard{inline_win_p0_};

                    if (!bind_sub_meta(s)) return fail_tp2_lm();

                    // Trap 6: Engram on L=1, L=14 staged through d_h4_b_ + sp_ro so rank R=1 indexing matches.
                    if (is_engram_layer(L) && M_sp_s > 0) {
                        const size_t slice_b = static_cast<size_t>(M_sp_s) * H4 * sizeof(__nv_bfloat16);
                        if (!check_cuda(cudaMemcpyAsync(
                                d_h4_b_ + sp_ro * H4, sc_h4[s], slice_b, cudaMemcpyDeviceToDevice, stream_),
                                "tp2_lm engram in", err_out)) return fail_tp2_lm();
                        if (!run_engram_layer(L, s_slots, s_toks, s_pos, M_s, d_h4_b_, err_out,
                                              /*sp_active=*/true, static_cast<int>(sp_ro), M_sp_s)) {
                            return fail_tp2_lm();
                        }
                        if (!check_cuda(cudaMemcpyAsync(
                                sc_h4[s], d_h4_b_ + sp_ro * H4, slice_b, cudaMemcpyDeviceToDevice, stream_),
                                "tp2_lm engram out", err_out)) return fail_tp2_lm();
                    }

                    // Restore rank-local top-k shard for non-index-source layers (L=3..7, 9..13, 15..19).
                    if (!is_idx_src && compress_ratio_for_layer(L) > 0 && M_sp_s > 0) {
                        if (!check_cuda(cudaMemcpyAsync(
                                d_comp_topk_ + sp_ro * kIndexTopK, sc_tk_save[s],
                                static_cast<size_t>(M_sp_s) * kIndexTopK * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, stream_), "tp2_lm restore topk", err_out) ||
                            !check_cuda(cudaMemcpyAsync(
                                d_comp_topk_n_ + sp_ro, sc_tkn_save[s],
                                static_cast<size_t>(M_sp_s) * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, stream_), "tp2_lm restore topk_n", err_out)) {
                            return fail_tp2_lm();
                        }
                    }

                    // Attention mHC projection -> sc_pm_b[s], sc_post[s], sc_comb[s]; pre-mix -> x_sp/fp8_sp/sc_sp.
                    __nv_bfloat16* x_sp = d_x_norm_ + sp_ro * H;
                    uint8_t* fp8_sp     = d_act_fp8_ + sp_ro * H;
                    uint8_t* sc_sp      = d_act_scale_ + sp_ro * (H / 32);
                    if (M_sp_s > 0) {
                        project_mhc(s, lw.hc_attn_fn, d_hc_attn_hilo_[L], lw.hc_attn_scale, lw.hc_attn_base,
                                    lw.attn_norm, sc_pm_a[s], sc_pm_b[s]);
                    }

                    // Attention sublayer (CQSP-64 writes fused fp8/sc and wo_b -> d_sub_out_bf16_, leaving arena [528..1024 MiB) untouched!).
                    if (!run_attention_sublayer(
                            L, s_slots, s_pos, M_s, d_x_norm_, d_sub_out_, err_out,
                            /*x_act_fp8_ready=*/true, /*kv_source_already_written=*/false,
                            /*sp_active=*/true, M_s, /*force_prefill_kernels=*/true)) {
                        return fail_tp2_lm();
                    }

                    // Save rank-local top-k shard produced by index source layers {2, 8, 14}.
                    if (is_idx_src && compress_ratio_for_layer(L) > 0 && M_sp_s > 0) {
                        if (!check_cuda(cudaMemcpyAsync(
                                sc_tk_save[s], d_comp_topk_ + sp_ro * kIndexTopK,
                                static_cast<size_t>(M_sp_s) * kIndexTopK * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, stream_), "tp2_lm save topk", err_out) ||
                            !check_cuda(cudaMemcpyAsync(
                                sc_tkn_save[s], d_comp_topk_n_ + sp_ro,
                                static_cast<size_t>(M_sp_s) * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, stream_), "tp2_lm save topk_n", err_out)) {
                            return fail_tp2_lm();
                        }
                    }

                    // Attention post-update (writes d_h4_b_ then updates sc_h4[s], keeping d_h4_b_ clean).
                    if (M_sp_s > 0) {
                        rt_mhc_post_update_kernel<true><<<dim3((H / 8 + 255) / 256, M_sp_s), 256, 0, stream_>>>(
                            sc_h4[s], d_sub_out_bf16_, sc_post[s], sc_comb[s], d_h4_b_, M_sp_s, H);
                        if (!check_cuda(cudaMemcpyAsync(
                                sc_h4[s], d_h4_b_,
                                static_cast<size_t>(M_sp_s) * H4 * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, stream_), "tp2_lm attn post copy", err_out)) {
                            return fail_tp2_lm();
                        }

                        // FFN mHC projection -> sc_pm_a[s], sc_post[s] (ffn_post), sc_comb[s] (ffn_comb).
                        project_mhc(s, lw.hc_ffn_fn, d_hc_ffn_hilo_[L], lw.hc_ffn_scale, lw.hc_ffn_base,
                                    lw.ffn_norm, sc_pm_b[s], sc_pm_a[s]);

                        // Router + canonical top-6 (strictly ascending eid).
                        const bool p13d_router_ok =
                            env_prefill_attn_opt() && (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16) &&
                            ((H & 63) == 0) && ((kNumRoutedExperts & 1) == 0) &&
                            (((reinterpret_cast<uintptr_t>(x_sp) | reinterpret_cast<uintptr_t>(lw.ffn_gate_weight.data)) & 15u) == 0u);
                        if (p13d_router_ok) {
                            ds41::prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(
                                x_sp, static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data),
                                d_router_raw_, M_sp_s, kNumRoutedExperts, H, 1.0f, nullptr, stream_);
                        } else if (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16 && ((H & 31) == 0)) {
                            if (!check_cuda(launch_linear_dense<false, 2>(
                                    x_sp, lw.ffn_gate_weight.data, lw.ffn_gate_weight.dtype, d_router_raw_,
                                    M_sp_s, kNumRoutedExperts, H, 1.0f, nullptr, stream_, true),
                                    "tp2_lm router dense", err_out)) return fail_tp2_lm();
                        } else {
                            rt_router_scores_kernel<<<dim3((kNumRoutedExperts + 3) / 4, M_sp_s), dim3(32, 4), 0, stream_>>>(
                                x_sp, lw.ffn_gate_weight.data, lw.ffn_gate_weight.dtype, d_router_raw_,
                                M_sp_s, kNumRoutedExperts, H);
                        }
                        rt_router_topk6_canonical_kernel<<<M_sp_s, 32, 0, stream_>>>(
                            d_router_raw_, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
                            d_router_eids_ + sp_ro * kTopK, d_router_rw_ + sp_ro * kTopK, M_sp_s,
                            nullptr, kSpMoeAgRowBytes, nullptr, 0u, nullptr, 0, 0);
                    }

                    // Pack & AllGather {fp8, sc, eids, rw} across both ranks using dead d_q_local_.
                    const size_t moe_q_bytes = static_cast<size_t>(M_sps) * kSpMoeAgRowBytes;
                    uint8_t* const sp_packed_all = reinterpret_cast<uint8_t*>(d_q_local_);
                    uint8_t* const sp_packed_q   = sp_packed_all + static_cast<size_t>(R) * moe_q_bytes;
                    if (M_sp_s > 0) {
                        const unsigned int pb = static_cast<unsigned int>(
                            std::min<size_t>(96u, (static_cast<size_t>(M_sp_s) * kSpMoeAgRowU4 + 255u) / 256u));
                        rt_sp_pack_moe_ag_kernel<<<pb, 256, 0, stream_>>>(
                            fp8_sp, sc_sp, d_router_eids_ + sp_ro * kTopK, d_router_rw_ + sp_ro * kTopK,
                            sp_packed_q, M_sp_s);
                    }
                    if (!run_sp_allgather_bytes(sp_packed_q, sp_packed_all, moe_q_bytes, stream_, err_out)) {
                        return fail_tp2_lm();
                    }
                    const unsigned int ub = static_cast<unsigned int>(
                        std::min<size_t>(96u, (static_cast<size_t>(M_s) * kSpMoeAgRowU4 + 255u) / 256u));
                    rt_sp_unpack_moe_ag_kernel<<<ub, 256, 0, stream_>>>(
                        sp_packed_all, d_act_fp8_, d_act_scale_, d_router_eids_, d_router_rw_, M_s, M_sps, R);

                    // Stage gathered FFN inputs into Phase 1 staging slot (`sc_p1[s]`, disjoint from CQSP-64!).
                    const auto& sc_l = lm_plan.subchunks[static_cast<size_t>(s)];
                    if (!check_cuda(cudaMemcpyAsync(sc_p1[s] + sc_l.act_fp8_off, d_act_fp8_,
                                                    static_cast<size_t>(M_s) * H, cudaMemcpyDeviceToDevice, stream_),
                                    "tp2_lm stage p1 fp8", err_out) ||
                        !check_cuda(cudaMemcpyAsync(sc_p1[s] + sc_l.act_scale_off, d_act_scale_,
                                                    static_cast<size_t>(M_s) * (H / 32), cudaMemcpyDeviceToDevice, stream_),
                                    "tp2_lm stage p1 sc", err_out) ||
                        !check_cuda(cudaMemcpyAsync(sc_p1[s] + sc_l.routed_eids_off, d_router_eids_,
                                                    static_cast<size_t>(M_s) * kTopK * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_),
                                    "tp2_lm stage p1 eids", err_out) ||
                        !check_cuda(cudaMemcpyAsync(sc_p1[s] + sc_l.routed_rw_off, d_router_rw_,
                                                    static_cast<size_t>(M_s) * kTopK * sizeof(float), cudaMemcpyDeviceToDevice, stream_),
                                    "tp2_lm stage p1 rw", err_out)) {
                        return fail_tp2_lm();
                    }
                }

                // Phase 1 -> Phase 2 staging copy (verified pairwise disjoint by verify_superchunk_ranges_disjoint!).
                for (int s = 0; s < kS; ++s) {
                    const auto& sc_l = lm_plan.subchunks[static_cast<size_t>(s)];
                    if (!check_cuda(cudaMemcpyAsync(sc_p2[s], sc_p1[s], sc_l.ffn_slot_bytes,
                                                    cudaMemcpyDeviceToDevice, stream_),
                                    "tp2_lm p1->p2 copy", err_out)) {
                        return fail_tp2_lm();
                    }
                }

                // Trap 4: Step 2a — Shared expert directly into sc_moe_out[s] using d_shared_act_fp8_/sc_ (outside arena!).
                // The ReduceScatter sums both ranks, so only rank 0 adds a replicated shared expert (as in 26_moe.cuh).
                const bool run_shared = (!lw.shared_replicated || weights_->rank() == 0) &&
                                        lw.shared_w1.valid() && lw.shared_w3.valid() && lw.shared_w2.valid();
                std::optional<DenseRaw> raw(std::in_place, *this, L, ds41::dense_one::kShared, sub_m[0]);
                if (run_shared && !check_cuda(raw->need(stream_), "tp2_lm unpack the shared expert", err_out)) return fail_tp2_lm();
                for (int s = 0; s < kS; ++s) {
                    const int M_s = sub_m[s];
                    const auto& sc_l = lm_plan.subchunks[static_cast<size_t>(s)];
                    if (!run_shared) {
                        if (!check_cuda(cudaMemsetAsync(sc_moe_out[s], 0,
                                                        static_cast<size_t>(M_s) * H * sizeof(float), stream_),
                                        "tp2_lm zero moe_out", err_out)) return fail_tp2_lm();
                        continue;
                    }
                    const uint8_t* p2_fp8 = sc_p2[s] + sc_l.act_fp8_off;
                    const uint8_t* p2_sc  = sc_p2[s] + sc_l.act_scale_off;
                    if ((I_shared & 63) == 0 && (H & 63) == 0 &&
                        ((ds41::dense_one::bits(lw.shared_w1.weight) & 15u) == 0u) &&
                        ((ds41::dense_one::bits(lw.shared_w3.weight) & 15u) == 0u)) {
                        if (env_prefill_attn_opt() &&
                            (((reinterpret_cast<uintptr_t>(p2_sc) | reinterpret_cast<uintptr_t>(lw.shared_w1.scale) |
                               reinterpret_cast<uintptr_t>(lw.shared_w3.scale)) & 1u) == 0u)) {
                            ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
                                p2_fp8, p2_sc, lw.shared_w1.weight, lw.shared_w1.scale,
                                lw.shared_w3.weight, lw.shared_w3.scale,
                                d_shared_act_fp8_, d_shared_act_sc_, M_s, I_shared, H, stream_,
                                /*allow_tma=*/true, 0, 0, d_sh_pair_buf_, d_sh_pair_ctr_);
                        } else {
                            dim3 sgrid((I_shared + 63) / 64, (M_s + 127) / 128);
                            rt_shared_w1w3_swiglu_quant_kernel<<<sgrid, 256, 0, stream_>>>(
                                p2_fp8, p2_sc, lw.shared_w1.weight, lw.shared_w1.scale,
                                lw.shared_w3.weight, lw.shared_w3.scale,
                                d_shared_act_fp8_, d_shared_act_sc_, M_s, I_shared, H);
                        }
                        if (!check_cuda(cudaGetLastError(), "tp2_lm shared w1w3", err_out) ||
                            !check_cuda(launch_linear_fp8_prequant(
                                    d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, sc_moe_out[s], false,
                                    M_s, H, I_shared, 0, 0, stream_,
                                    1, 0, 0, 0, 0, 0, nullptr, nullptr, false, /*force_prefill_kernels=*/true),
                                    "tp2_lm shared w2", err_out)) {
                            return fail_tp2_lm();
                        }
                    } else {
                        return fail_tp2_lm();
                    }
                }

                raw.reset();

                // Step 2b — ONE NVMe wave sweep across both 16K sub-chunks!
                auto bind_csr = [&](int s) -> bool {
                    const auto& sc_l = lm_plan.subchunks[static_cast<size_t>(s)];
                    return build_csr_for_buf(reinterpret_cast<const int32_t*>(sc_p2[s] + sc_l.routed_eids_off),
                                             reinterpret_cast<const float*>(sc_p2[s] + sc_l.routed_rw_off), sub_m[s]);
                };
                for (int s = 0; s < kS; ++s) {
                    const auto& sc_l = lm_plan.subchunks[static_cast<size_t>(s)];
                    Tp2PrefillChunk& c = chunks[static_cast<size_t>(s)];
                    c.act_fp8   = sc_p2[s] + sc_l.act_fp8_off;
                    c.act_scale = sc_p2[s] + sc_l.act_scale_off;
                    c.shared    = run_shared ? sc_moe_out[s] : nullptr;
                    c.out       = sc_moe_out[s];
                    c.M         = sub_m[s];
                    if (!bind_csr(s) || !tp2_read_chunk_csr(d_num_active_, c, err_out)) return fail_tp2_lm();
                }
                if (!run_tp2_prefill_wave_sweep(L, tp2_prestream_after(L, M_pair), tp2_bulk_cold(L, M_pair), chunks.data(), kS,
                                                bind_csr, err_out)) {
                    return fail_tp2_lm();
                }

                // Step 2c — Lockstep SP ReduceScatter + mHC-post across s = 0..S-1!
                for (int s = 0; s < kS; ++s) {
                    const int M_s    = sub_m[s];
                    const int M_sp_s = sub_sp[s];
                    const int M_pad  = sp_pad(M_s);
                    if (M_pad > M_s) {
                        if (!check_cuda(cudaMemsetAsync(
                                sc_moe_out[s] + static_cast<size_t>(M_s) * H, 0,
                                static_cast<size_t>(M_pad - M_s) * H * sizeof(float), stream_),
                                "tp2_lm pad rs", err_out)) return fail_tp2_lm();
                    }
                    if (!run_sp_reducescatter_f32_to_bf16(
                            sc_moe_out[s], d_sub_out_bf16_, static_cast<size_t>(M_pad) * H, stream_, err_out)) {
                        return fail_tp2_lm();
                    }
                    if (M_sp_s > 0) {
                        rt_mhc_post_update_kernel<true><<<dim3((H / 8 + 255) / 256, M_sp_s), 256, 0, stream_>>>(
                            sc_h4[s], d_sub_out_bf16_, sc_post[s], sc_comb[s], d_h4_b_, M_sp_s, H);
                        if (!check_cuda(cudaMemcpyAsync(
                                sc_h4[s], d_h4_b_,
                                static_cast<size_t>(M_sp_s) * H4 * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, stream_), "tp2_lm ffn post copy", err_out)) {
                            return fail_tp2_lm();
                        }
                    }
                }
            } // end L = 0..19

            // Post-L19 exit: always write L20 KV for Chunk 0 (s = 0).
            const LayerWeights& lw20 = weights_->layer(20);
            {
                if (!bind_sub_meta(0)) return fail_tp2_lm();
                if (sub_sp[0] > 0) {
                    rt_mhc_pre_mix_rmsnorm_kernel<<<sub_sp[0], 256, 0, stream_>>>(
                        sc_h4[0], sc_pm_a[0], lw20.attn_norm.data, lw20.attn_norm.dtype,
                        d_x_norm_ + sub_sp_ro[0] * H, sub_sp[0], H, kRmsNormEps);
                }
                if (!run_kv_source_write(20, slot_ids, positions, M1, d_x_norm_, err_out, /*sp_active=*/true)) {
                    return fail_tp2_lm();
                }
            }

            if (c1_early_exit) {
                if (!drain_tp2_pf_prestream(err_out)) return fail_tp2_lm();
                if (!bind_sub_meta(1)) return fail_tp2_lm();
                if (sub_sp[1] > 0) {
                    rt_mhc_pre_mix_rmsnorm_kernel<<<sub_sp[1], 256, 0, stream_>>>(
                        sc_h4[1], sc_pm_a[1], lw20.attn_norm.data, lw20.attn_norm.dtype,
                        d_x_norm_ + sub_sp_ro[1] * H, sub_sp[1], H, kRmsNormEps);
                }
                if (!run_kv_source_write(20, slot_ids + M1, positions + M1, M2, d_x_norm_, err_out, /*sp_active=*/true)) {
                    return fail_tp2_lm();
                }
                if (!rejoin_aux_stream_checked(err_out, "tp2_lm aux join") ||
                    !check_cuda(cudaStreamSynchronize(stream_), "sync tp2_lm", err_out)) {
                    return fail_tp2_lm();
                }
                if (nvme_offload_is_faulted()) {
                    if (comm_.ring_fault_host) ds41::tp2::latch_ring_fault(comm_.ring_fault_host);
                    if (comm_.poison_ring) comm_.poison_ring();
                    if (err_out) *err_out = "TP=2 NVMe fault latched during TP=2 Layer-Major";
                    return fail_tp2_lm();
                }
                if (comm_.check_fault && !comm_.check_fault()) {
                    if (err_out) *err_out = "TP=2 ring fault detected after TP=2 Layer-Major";
                    return fail_tp2_lm();
                }
                invalidate_batch_row_state();
                sync_dspark_slot_state(slot_ids[0]);
                if (positions[M_pair - 1] + 1 > kv_pool_.slot_seq_len(slot_ids[0])) {
                    kv_pool_.set_slot_seq_len(slot_ids[0], positions[M_pair - 1] + 1);
                }
                kv_pool_.disarm_completed_resume_redirects();
                paired_32k_diag_.last_l20_disp = ds41::paired_32k::L20Disposition::kBothEarlyExit;
                return true;
            }

            // Chunk 1 continues to L20..L39 + CED + LM head: stage through d_h4_b_/d_pre_mix_b_ (zero overlap UB!),
            // AllGather into replicated [0..M2), set dedicated tp2_lm_handoff_l20_active_ (Trap 7!), and hand off.
            const size_t c1_h4_slice_b = static_cast<size_t>(sub_sp[1]) * H4 * sizeof(__nv_bfloat16);
            const size_t c1_pm_slice_b = static_cast<size_t>(sub_sp[1]) * kHcMult * sizeof(float);
            if (sub_sp[1] > 0) {
                if (!check_cuda(cudaMemcpyAsync(d_h4_b_, sc_h4[1], c1_h4_slice_b, cudaMemcpyDeviceToDevice, stream_),
                                "tp2_lm handoff h4 stage", err_out) ||
                    !check_cuda(cudaMemcpyAsync(d_pre_mix_b_, sc_pm_a[1], c1_pm_slice_b, cudaMemcpyDeviceToDevice, stream_),
                                "tp2_lm handoff pm stage", err_out) ||
                    !check_cuda(cudaMemcpyAsync(d_h4_a_ + sub_sp_ro[1] * H4, d_h4_b_, c1_h4_slice_b, cudaMemcpyDeviceToDevice, stream_),
                                "tp2_lm handoff h4 dst", err_out) ||
                    !check_cuda(cudaMemcpyAsync(d_pre_mix_a_ + sub_sp_ro[1] * kHcMult, d_pre_mix_b_, c1_pm_slice_b, cudaMemcpyDeviceToDevice, stream_),
                                "tp2_lm handoff pm dst", err_out)) {
                    return fail_tp2_lm();
                }
            }
            if (!run_sp_allgather_bytes(
                    d_h4_a_ + sub_sp_ro[1] * H4, d_h4_a_,
                    static_cast<size_t>(sub_sp_stride[1]) * H4 * sizeof(__nv_bfloat16), stream_, err_out) ||
                !run_sp_allgather_bytes(
                    d_pre_mix_a_ + sub_sp_ro[1] * kHcMult, d_pre_mix_a_,
                    static_cast<size_t>(sub_sp_stride[1]) * kHcMult * sizeof(float), stream_, err_out)) {
                return fail_tp2_lm();
            }
            tp2_lm_handoff_l20_active_ = true;
            if (!forward_tokens(
                    slot_ids + M1, token_ids + M1, positions + M1, M2,
                    sample_params ? (sample_params + M1) : nullptr, out,
                    nullptr, nullptr, err_out, prompt_total_len)) {
                return fail_tp2_lm();
            }
            if (!drain_tp2_pf_prestream(err_out)) return fail_tp2_lm();
            tp2_trace_flush();
            paired_32k_diag_.last_l20_disp = ds41::paired_32k::L20Disposition::kChunk1Handoff;
            return true;
        }
        reject_if(true, "nvme_offload_active");
#else
        reject_if(true, "nvme_offload_active");
#endif
    }
    reject_if(!p32k_scratch_ready_, "scratch_not_ready");
    reject_if(!p32k_w2_smem_ready_, "w2_smem_not_ready");
    reject_if(!static_cast<bool>(comm_.allgather_host_small), "no_host_allgather");
    reject_if(M1 != ds41::paired_32k::kFullChunkTokens, "chunk0_not_16k");
    reject_if(M2 < ds41::paired_32k::kMinSecondChunkTokens || M2 > ds41::paired_32k::kFullChunkTokens, "chunk1_out_of_range");
    reject_if(!contiguous_single_slot, "not_contiguous_single_slot");
    reject_if((positions[0] % ds41::paired_32k::kFullChunkTokens) != 0, "unaligned_pos0");
    reject_if(has_pending_vis, "vision_active");
    reject_if(has_diag_out, "diag_output_requested");
    reject_if(prefill_slice_cuts_, "slice_active");
    reject_if(kv_pool_.has_active_fork(), "fork_active");
    reject_if(kv_pool_.resume_redirect_armed(slot_ids[0]), "resume_redirect_armed");
    reject_if(!cfg_.run_embed || !ced_active || !sp_active, "ced_or_sp_inactive");
    reject_if(!env_prefill_mhc_p13e() || !env_prefill_mhc_skip_h4b() || !env_prefill_opt_enabled(), "mhc_or_opt_off");
    reject_if(ds41::prefill_w1w3_p24d::env_w1w3_p24d_mode() == 0, "p24d_off");
    reject_if(comm_.w2_direct_mr_cdfp16_enabled, "cdfp16_on");
    reject_if(!env_enc_cqsp64() || !ds41::prefill_cqsp64::env_cqsp64_all_chunks() ||
              ds41::prefill_cqsp64::env_prefill_cqsp64_qtiled_mode() <= 0, "cqsp64_off");
    reject_if(!ds41::cyclic4_ced::env_inline_win_prev(), "inline_win_prev_off");
    reject_if(d_p16a_work_items_ == nullptr || d_p16a_num_work_ == nullptr ||
              d_p32k_moe_ag_ == nullptr || d_h4_b_ == nullptr, "missing_device_scratch");
    reject_if(M1 < pingpong_min_rows() || M2 < pingpong_min_rows(), "below_pingpong_min_rows");

    ds41::pingpong::ModeSelectionResult pp_sel1{};
    ds41::pingpong::ModeSelectionResult pp_sel2{};
    ds41::prefill_dual_mb::Plan reuse1{};
    ds41::prefill_dual_mb::Plan reuse2{};
    uint64_t w2_fb1 = 0ULL;
    uint64_t w2_fb2 = 0ULL;
    ds41::paired_32k::Paired32kChunkTransportPlan c0_transport_plan{};
    ds41::paired_32k::Paired32kChunkTransportPlan c1_transport_plan{};
    const int p32k_decoupled_mode = paired_32k_w2_decoupled_tx_allowed_
        ? ds41::prefill_p24a::env_w2_decoupled_tx_mode()
        : 0;
    uint64_t agree_tag = 0ULL;

    ds41::pingpong::PingPongConfig pp_cfg_base = ds41::pingpong::PingPongConfig::from_env();
    pp_cfg_base.world_size = weights_->world_size();
    pp_cfg_base.sp_active = true;
    pp_cfg_base.hard_ram_floor_mib = std::max<uint64_t>(ds41::paired_32k::kHardMinFreeRamMiB, min_free_ram_mib_);
    ds41::pingpong::apply_runtime_min_tokens(pp_cfg_base, std::getenv("DS41_PREFILL_PINGPONG_MIN_M"));
    reject_if(!ds41::pingpong::can_select_hybrid_16k(pp_cfg_base, M1) ||
              !ds41::pingpong::can_select_hybrid_16k(pp_cfg_base, M2), "hybrid_16k_ineligible");

    uint64_t agreed_min_free_mib = 0ULL;
    int32_t  agreed_pp_scratch_mb = 0;
    cluster_min_free_and_pp_scratch(agreed_min_free_mib, agreed_pp_scratch_mb);
    // Treat zero agreed MemAvailable (collective/probe failure) as hard rejection.
    reject_if(agreed_min_free_mib == 0ULL, "mem_probe_failed");

    auto select_chunk_pp = [&](int m_c, ds41::pingpong::ModeSelectionResult& sel_out,
                               ds41::prefill_dual_mb::Plan& reuse_out, uint64_t& fb_geom_out,
                               ds41::paired_32k::Paired32kChunkTransportPlan& plan_out) -> bool {
        plan_out = ds41::paired_32k::Paired32kChunkTransportPlan{};
        ds41::pingpong::PingPongConfig pp_cfg = pp_cfg_base;
        pp_cfg.total_tokens = m_c;
        pp_cfg.worst_rank_free_mib = agreed_min_free_mib;
        pp_cfg.preallocated_scratch_mb = agreed_pp_scratch_mb;
        sel_out = ds41::pingpong::select_pingpong_mode(pp_cfg);
        if (sel_out.selected_mode != ds41::pingpong::PingPongMode::kHybrid16kW1W3 || !sel_out.split.valid) {
            return false;
        }
        const int ma = sel_out.split.a_tokens;
        const int mb = sel_out.split.b_tokens;
        if (ma % ds41::tp::sp_half_align(sp_ranks()) != 0 || ma < 4096 || mb < 1024) return false;
        // Dual-MB W2 (`run_p24a`) is unsafe inside Paired-32K (2-credit/3-slot serialization
        // causes a 108..120 ms/16K regression on 4-node RoCE).
        // Paired 32K always executes production's Split W2 pipeline (`reuse_out` forced empty).
        reuse_out = ds41::prefill_dual_mb::Plan{};
        const bool use_w2_p13e = env_prefill_opt_enabled() && env_prefill_w2_p13e();
        const bool split_resw2 = resw2_ready_ && use_w2_p13e && !env_prefill_w2_l2pin() &&
            !comm_.w2_direct_mr_cdfp16_enabled &&
            prefill_moe_tma::env_moe_tma_w2_mode() <= 0 &&
            d_moe_out_band_ && d_moe_ticket_ && d_moe_work_ctr_ &&
            prefill_p42a::eligible(resw2_ready_, static_cast<int>(sel_out.selected_mode),
                env_batch_invariant_exact(), m_c, kHiddenSize, inter_pp,
                reinterpret_cast<uintptr_t>(d_moe_act_fp8_), reinterpret_cast<uintptr_t>(d_moe_act_sc_));
        auto half_dmr = [&](int rows) {
            const int half_pref = ds41::prefill_p16b::resolve_h16_preferred_bands(
                ds41::prefill_p16b::env_h16_w2_bands(),
                ds41::prefill_p16b::env_w2_direct_mr_bands(), false);
            return (use_w2_p13e && !env_prefill_w2_l2pin() &&
                    ds41::prefill_p16b::env_w2_direct_mr_tx() &&
                    comm_.w2_direct_mr_enabled && comm_.w2_direct_mr_ring_ds != nullptr &&
                    static_cast<bool>(comm_.w2_direct_mr_reserve_tx) &&
                    static_cast<bool>(comm_.w2_direct_mr_signal_tx) &&
                    static_cast<bool>(comm_.w2_direct_mr_wait_reduce) &&
                    d_moe_out_band_ != nullptr)
                ? ds41::prefill_p16b::plan_w2_direct_mr_bands(
                      rows, kHiddenSize, comm_.w2_direct_mr_max_q_bytes, 0, 0, half_pref, -1, sp_ranks())
                : ds41::prefill_p16b::W2DirectMrBandPlan{};
        };
        const auto wa = half_dmr(ma);
        const auto wb = half_dmr(mb);
        if (sp_ranks() != kWorldSize && !(wa.valid && wb.valid)) return false;
        const bool decoupled_tx = ds41::prefill_p24a::can_use_w2_decoupled_tx_split_ab(
            p32k_decoupled_mode, split_resw2,
            wa.valid, wa.num_bands, wa.q_elems * sizeof(float),
            wb.valid, wb.num_bands, wb.q_elems * sizeof(float),
            comm_.w2_direct_mr_pairwise_min_bytes,
            static_cast<bool>(comm_.w2_direct_mr_signal_tx_decoupled) &&
                static_cast<bool>(comm_.w2_direct_mr_wait_reduce_band),
            comm_.w2_direct_mr_ring_slots);
        plan_out.resw2            = split_resw2;
        plan_out.use_decoupled_tx = decoupled_tx;
        plan_out.decoupled_mode   = decoupled_tx ? p32k_decoupled_mode : 0;
        plan_out.ring_slots       = comm_.w2_direct_mr_ring_slots;
        plan_out.wire_a           = wa;
        plan_out.wire_b           = wb;
        const uint64_t ga = ds41::paired_32k::pack_w2_half_transport(
            wa.valid, wa.num_bands, wa.q_rows, wa.pad_rank_mask, split_resw2);
        const uint64_t gb = ds41::paired_32k::pack_w2_half_transport(
            wb.valid, wb.num_bands, wb.q_rows, wb.pad_rank_mask, split_resw2);
        uint64_t fh = ds41::paired_32k::fold_u64_fnv1a(14695981039346656037ULL, ga);
        fh = ds41::paired_32k::fold_u64_fnv1a(fh, gb);
        fh = ds41::paired_32k::fold_u64_fnv1a(fh, static_cast<uint64_t>(wa.q_elems));
        fh = ds41::paired_32k::fold_u64_fnv1a(fh, static_cast<uint64_t>(wb.q_elems));
        fh = ds41::paired_32k::fold_u64_fnv1a(fh, static_cast<uint64_t>(plan_out.decoupled_mode));
        fh = ds41::paired_32k::fold_u64_fnv1a(fh, decoupled_tx ? 1ULL : 0ULL);
        fb_geom_out = fh;
        return true;
    };

    if (local_ok) {
        if (!select_chunk_pp(M1, pp_sel1, reuse1, w2_fb1, c0_transport_plan) ||
            !select_chunk_pp(M2, pp_sel2, reuse2, w2_fb2, c1_transport_plan)) {
            reject_if(true, "mode4_split_rejected");
        }
    }
    if (local_ok) {
        const int max_half = std::max(std::max(pp_sel1.split.a_tokens, pp_sel1.split.b_tokens),
                                      std::max(pp_sel2.split.a_tokens, pp_sel2.split.b_tokens));
        const int c0_phys_need = sp_stride(pp_sel1.split.a_tokens) + sp_stride(pp_sel1.split.b_tokens);
        if (!ensure_pingpong_scratch(max_half, err_out, agreed_min_free_mib) ||
            (d_pp_moe_ag_[0] == nullptr) || (d_pp_moe_ag_[1] == nullptr) ||
            (d_sub_out_band_bf16_ == nullptr)) {
            reject_if(true, "pingpong_scratch_failed");
        }
        // Physical cache is optional (falls back to logical page tables when startup declined it).
        (void)ensure_cqsp64_phys_cache(c0_phys_need, err_out);
        const int ma1 = pp_sel1.split.a_tokens, mb1 = pp_sel1.split.b_tokens;
        const int ma2 = pp_sel2.split.a_tokens, mb2 = pp_sel2.split.b_tokens;
        const int ma1_sp_s = sp_stride(ma1), mb1_sp_s = sp_stride(mb1);
        const int ma2_sp_s = sp_stride(ma2), mb2_sp_s = sp_stride(mb2);
        if (ma1_sp_s <= 0 || mb1_sp_s <= 0 || ma2_sp_s <= 0 || mb2_sp_s <= 0 ||
            2 * ma2_sp_s > M2 || 2 * mb2_sp_s > M2 ||
            (ma2_sp_s + mb2_sp_s) > sp_stride(cfg_.max_batch_tokens) ||
            !ds41::prefill_cqsp64::cqsp64_scratch_fits(ma1_sp_s, ma1_sp_s, cfg_.max_batch_tokens, sp_ranks()) ||
            !ds41::prefill_cqsp64::cqsp64_scratch_fits(mb1_sp_s, mb1_sp_s, cfg_.max_batch_tokens, sp_ranks()) ||
            !ds41::prefill_cqsp64::cqsp64_scratch_fits(ma2_sp_s, ma2_sp_s, cfg_.max_batch_tokens, sp_ranks()) ||
            !ds41::prefill_cqsp64::cqsp64_scratch_fits(mb2_sp_s, mb2_sp_s, cfg_.max_batch_tokens, sp_ranks()) ||
            (env_batch_invariant_exact() > 0 && (ma1 <= 1024 || mb1 <= 1024 || ma2 <= 1024 || mb2 <= 1024))) {
            reject_if(true, "cqsp64_geometry_rejected");
        }
    }
    if (local_ok) {
        const uintptr_t ag_align =
            reinterpret_cast<uintptr_t>(d_pp_moe_ag_[0]) |
            reinterpret_cast<uintptr_t>(d_pp_moe_ag_[1]) |
            reinterpret_cast<uintptr_t>(d_p32k_moe_ag_);
        for (int L = 0; L < kNumEncoderLayers && local_ok; ++L) {
            // P0-4: enc_cqsp64_index_group_ready(L) only accepts index source layers {2, 8, 14}!
            if (!weights_->has_layer(L) || !enc_cqsp64_layer_ready(L) ||
                (is_index_source_layer(L) && !enc_cqsp64_index_group_ready(L))) {
                reject_if(true, "enc_cqsp64_layer_not_ready");
                break;
            }
            if (kv_pool_.d_comp_kv_fp4_pool() == nullptr && compress_ratio_for_layer(L) != 0) {
                reject_if(true, "no_comp_kv_fp4_pool");
                break;
            }
            const LayerWeights& lw = weights_->layer(L);
            if (lw.wo_b.cols != 8192 || !ds41::prefill_moe::has_tile_kernels(lw.experts.inter_per_rank) ||
                lw.shared_w1.rows > p32k_shared_inter_max_ ||
                lw.hc_attn_fn.dtype != ds41::pack::DTYPE_F32 ||
                lw.hc_ffn_fn.dtype != ds41::pack::DTYPE_F32 ||
                lw.attn_norm.dtype != ds41::pack::DTYPE_BF16 ||
                lw.ffn_norm.dtype != ds41::pack::DTYPE_BF16 ||
                (!mhc_onthefly_fp32_ && (d_hc_attn_hilo_[L] == nullptr || d_hc_ffn_hilo_[L] == nullptr)) ||
                !ds41::prefill_w1w3_p24d::can_use_w1w3_p24d(
                    M_pair, kHiddenSize, lw.experts.inter_per_rank,
                    lw.experts.tma_w1w3_valid, /*zipf_interleave=*/false,
                    ds41::prefill_w1w3_p24d::env_w1w3_p24d_mode(),
                    ag_align, ag_align,
                    (d_p16a_work_items_ != nullptr) && (d_p16a_num_work_ != nullptr),
                    p16a_work_cap_)) {
                reject_if(true, "layer_weights_or_p24d_ineligible");
            }
        }
    }
    ds41::prefill_swa_boundary::MicrobatchPlan swa_bnd_a1{};
    ds41::prefill_swa_boundary::MicrobatchPlan swa_bnd_b1{};
    ds41::prefill_swa_boundary::MicrobatchPlan swa_bnd_a2{};
    ds41::prefill_swa_boundary::MicrobatchPlan swa_bnd_b2{};
    if (local_ok) {
        const size_t qkv_cap_bytes = static_cast<size_t>(pp_scratch_max_mb_) * kSpQkvAgRowBytes;
        const bool swa_bnd_en = swa_boundary_ag_enabled_;
        const bool swa_bnd_opt = env_prefill_opt_enabled();
        if (swa_bnd_en) {
            const int ma1 = pp_sel1.split.a_tokens, mb1 = pp_sel1.split.b_tokens;
            const int ma2 = pp_sel2.split.a_tokens, mb2 = pp_sel2.split.b_tokens;
            const bool has_fork = kv_pool_.has_active_fork();
            const bool ca1 = ds41::prefill_swa_boundary::is_contiguous_single_slot(slot_ids, positions, ma1, has_fork);
            const bool cb1 = ds41::prefill_swa_boundary::is_contiguous_single_slot(slot_ids + ma1, positions + ma1, mb1, has_fork);
            const bool ca2 = ds41::prefill_swa_boundary::is_contiguous_single_slot(slot_ids + M1, positions + M1, ma2, has_fork);
            const bool cb2 = ds41::prefill_swa_boundary::is_contiguous_single_slot(slot_ids + M1 + ma2, positions + M1 + ma2, mb2, has_fork);
            swa_bnd_a1 = ds41::prefill_swa_boundary::plan_microbatch(true, swa_bnd_opt, ca1, weights_->world_size(), ma1, qkv_cap_bytes);
            swa_bnd_b1 = ds41::prefill_swa_boundary::plan_microbatch(true, swa_bnd_opt, cb1, weights_->world_size(), mb1, qkv_cap_bytes);
            swa_bnd_a2 = ds41::prefill_swa_boundary::plan_microbatch(true, swa_bnd_opt, ca2, weights_->world_size(), ma2, qkv_cap_bytes);
            swa_bnd_b2 = ds41::prefill_swa_boundary::plan_microbatch(true, swa_bnd_opt, cb2, weights_->world_size(), mb2, qkv_cap_bytes);
        }
        const uint64_t swa_mask =
            (swa_bnd_a1.valid ? 1ULL : 0ULL) |
            (swa_bnd_b1.valid ? 2ULL : 0ULL) |
            (swa_bnd_a2.valid ? 4ULL : 0ULL) |
            (swa_bnd_b2.valid ? 8ULL : 0ULL);
        const uint64_t dec_mode_tag = static_cast<uint64_t>(p32k_decoupled_mode);
        const uint64_t dec_chunk_mask =
            (c0_transport_plan.use_decoupled_tx ? 1ULL : 0ULL) |
            (c1_transport_plan.use_decoupled_tx ? 2ULL : 0ULL);
        const bool strided_idx_caps_ok =
            env_longctx_opt() && (kv_pool_.d_idx_k_packed_pool() != nullptr) && (d_iq_packed_ != nullptr) &&
            (static_cast<bool>(comm_.alltoall_idx_q) || static_cast<bool>(comm_.alltoall_bytes)) &&
            (d_c4_pos_sp_ != nullptr) && (d_c4_slot_sp_ != nullptr);
        const uint64_t strided_idx_tag =
            (static_cast<uint64_t>(static_cast<uint32_t>(env_strided_enc_indexer_mode() + 2)) & 0x7ULL) |
            (comm_.ring_direct_a2a_active ? (1ULL << 3) : 0ULL) |
            (strided_idx_caps_ok ? (1ULL << 4) : 0ULL) |
            ((static_cast<uint64_t>(static_cast<uint32_t>(env_strided_enc_indexer_min_clen())) & 0xFFFFULL) << 5);
        uint64_t extra_agree = ds41::paired_32k::fold_u64_fnv1a(
            14695981039346656037ULL,
            (swa_mask << 4) | (dec_mode_tag & 0x3ULL) | (dec_chunk_mask << 2) |
            ((static_cast<uint64_t>(comm_.w2_direct_mr_ring_slots) & 0xFFULL) << 8) |
            ((comm_.w2_direct_mr_signal_tx_decoupled && comm_.w2_direct_mr_wait_reduce_band) ? (1ULL << 16) : 0ULL) |
            (strided_idx_tag << 17));
        extra_agree = ds41::paired_32k::fold_u64_fnv1a(
            extra_agree, static_cast<uint64_t>(comm_.w2_direct_mr_pairwise_min_bytes));
        const bool c0_dmr_ok = ds41::paired_32k::chunk_dmr_eligible(
            c0_transport_plan.wire_a.valid, c0_transport_plan.wire_b.valid);
        const bool c1_dmr_ok = ds41::paired_32k::chunk_dmr_eligible(
            c1_transport_plan.wire_a.valid, c1_transport_plan.wire_b.valid);
        const bool lq_layout_ok = ds41::paired_32k::plan_disjoint_local_q_layout(
            pp_sel1.split.a_tokens, pp_sel1.split.b_tokens,
            pp_sel2.split.a_tokens, pp_sel2.split.b_tokens,
            cfg_.max_batch_tokens, sp_ranks()).valid;
        const bool disjoint_lq_ok = ds41::paired_32k::can_use_disjoint_local_q(
            paired_32k_unblocked_c1_, lq_layout_ok, c0_dmr_ok, c1_dmr_ok);
        const uint64_t w2_opt_tag =
            (paired_32k_unblocked_c1_ && disjoint_lq_ok ? 1ULL : 0ULL) |
            (disjoint_lq_ok ? 4ULL : 0ULL);
        extra_agree = ds41::paired_32k::fold_u64_fnv1a(extra_agree, w2_opt_tag);
        p32k_group_ = p32k_groups_for(c0_transport_plan, c1_transport_plan,
                                      {pp_sel1.split.a_tokens, pp_sel1.split.b_tokens, pp_sel2.split.a_tokens, pp_sel2.split.b_tokens},
                                      disjoint_lq_ok);
        if (p32k_group_.world != 0) extra_agree = ds41::paired_32k::fold_u64_fnv1a(extra_agree, 1ULL); // without groups the old value
        const uint64_t w2_tag1 = reuse1.agreement(pp_sel1.split.a_tokens, pp_sel1.split.b_tokens);
        const uint64_t w2_tag2 = reuse2.agreement(pp_sel2.split.a_tokens, pp_sel2.split.b_tokens);
        agree_tag = ds41::paired_32k::step_agreement_tag(
            pp_sel1.split.a_tokens, pp_sel1.split.b_tokens,
            pp_sel2.split.a_tokens, pp_sel2.split.b_tokens,
            w2_tag1, w2_tag2, w2_fb1, w2_fb2, extra_agree);
    }

    // Reserve 0ULL exclusively for rejection; every rank participates in the vote before returning.
    // Fail closed on transport failure so ranks never split between paired execution and sequential fallback.
    const auto vote = cluster_vote_ranks(
        local_ok, local_ok ? agree_tag : ds41::paired_32k::kBootAgreeTag);
    if (!vote.transport_ok) {
        if (err_out) *err_out = "Fatal cluster paired-32K vote transport failure";
        return false;
    }
    const bool agreed = vote.accepted;
    if (!local_ok || !agreed) {
        const uint64_t fb_count = ++paired_32k_diag_.fallback_invocations;
        const char* fb_reason = local_ok ? "cluster_vote_rejected" : local_reject_reason;
        paired_32k_diag_.last_l20_disp = ds41::paired_32k::L20Disposition::kFallbackSequential;
        paired_32k_diag_.last_fallback_reason = fb_reason;
        paired_32k_diag_.last_m1 = M1;
        paired_32k_diag_.last_m2 = M2;
        if (weights_->rank() == 0 && (fb_count <= 3ULL || (fb_count & (fb_count - 1ULL)) == 0ULL)) {
            std::fprintf(stderr,
                "[ds41_p32k] rank=0 fallback to sequential (M1=%d M2=%d reason=%s count=%llu)\n",
                M1, M2, fb_reason, static_cast<unsigned long long>(fb_count));
        }
        return fallback_sequential();
    }

    ++paired_32k_diag_.paired_invocations;
    paired_32k_diag_.last_w2_variant_c0   = ds41::paired_32k::W2Variant::kNone;
    paired_32k_diag_.last_w2_variant_c1   = ds41::paired_32k::W2Variant::kNone;
    paired_32k_diag_.last_l20_disp        = ds41::paired_32k::L20Disposition::kNone;
    paired_32k_diag_.last_fallback_reason = "none";
    paired_32k_diag_.last_m1              = M1;
    paired_32k_diag_.last_m2              = M2;

    for (int m = 0; m < M_pair; ++m) {
        if (slot_ids[m] < 0 || slot_ids[m] >= cfg_.max_slots || positions[m] < 0 || positions[m] >= cfg_.max_model_len) {
            if (err_out) *err_out = "Out-of-range slot_id or position in forward_tokens_paired_32k";
            return false;
        }
    }
    if (has_pending_dspark_seed()) {
        if (!flush_pending_dspark_seed(err_out)) return false;
    }
    invalidate_batch_row_state();
    if (hfd_upd_pending_ && ev_hfd_upd_done_ != nullptr) {
        if (!check_cuda(cudaStreamWaitEvent(stream_, ev_hfd_upd_done_, 0),
                        "wait HFD before forward_tokens_paired_32k", err_out)) {
            return false;
        }
        hfd_upd_pending_ = false;
    }
    log_new_faults();
    ++fault_seq_;
#ifdef DS41_TEST_POISON
    if (test_poison.on) poison_checked_buffers(/*latents_only=*/false);
#endif

    // Pre-arm P24A persisting L2 cap once for the paired prefill step.
    if (l2_persist_max_bytes_ > 0u) {
        const size_t p24a_pin = ds41::prefill_p24a::prearm_p24a_l2_pin_bytes(
            M1, l2_persist_max_bytes_, l2_policy_max_win_bytes_,
            ds41::prefill_p24a::env_w2_p24a_enabled(),
            ds41::prefill_p24a::env_w2_p24a_l2pin_mb());
        if (p24a_pin > 0u) ensure_w2_l2_pin_limit(p24a_pin);
    }
    struct W2L2PinResetGuard {
        Ds41Tp4Runtime* rt;
        ~W2L2PinResetGuard() noexcept { rt->reset_w2_l2_pin_limit(); }
    };
    W2L2PinResetGuard w2_l2_pin_reset_guard{this};

    // Upload Chunk 0 metadata -> (d_slot_ids_, d_positions_, d_token_ids_) and Chunk 1 -> d_p32k_*.
    const size_t bytes1 = static_cast<size_t>(M1) * sizeof(int32_t);
    const size_t bytes2 = static_cast<size_t>(M2) * sizeof(int32_t);
    std::memcpy(h_fwd_slot_ids_, slot_ids, bytes1);
    std::memcpy(h_fwd_positions_, positions, bytes1);
    std::memcpy(h_fwd_token_ids_, token_ids, bytes1);
    if (!check_cuda(cudaMemcpyAsync(d_slot_ids_, h_fwd_slot_ids_, bytes1, cudaMemcpyHostToDevice, stream_), "p32k H2D slot0", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_positions_, h_fwd_positions_, bytes1, cudaMemcpyHostToDevice, stream_), "p32k H2D pos0", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_token_ids_, h_fwd_token_ids_, bytes1, cudaMemcpyHostToDevice, stream_), "p32k H2D tok0", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_p32k_slot_ids_, slot_ids + M1, bytes2, cudaMemcpyHostToDevice, stream_), "p32k H2D slot1", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_p32k_positions_, positions + M1, bytes2, cudaMemcpyHostToDevice, stream_), "p32k H2D pos1", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_p32k_token_ids_, token_ids + M1, bytes2, cudaMemcpyHostToDevice, stream_), "p32k H2D tok1", err_out)) {
        return false;
    }

    // Start (idempotent if engine already started) 4-way Engram prefetch + arm async RoCE.
    struct EngramPrefetchGuard {
        const EngramRuntimeProvider* prov = nullptr;
        bool active = false;
        void finish() noexcept {
            if (active && prov && prov->finish_prefetch) {
                prov->finish_prefetch();
                active = false;
            }
        }
        ~EngramPrefetchGuard() noexcept { finish(); }
    };
    EngramPrefetchGuard engram_pf_guard{&engram_, false};
    if (engram_.start_prefetch_paired) {
        engram_pf_guard.active = engram_.start_prefetch_paired(
            slot_ids, token_ids, positions, M1, M2, pp_sel1.split.a_tokens, pp_sel2.split.a_tokens);
        if (engram_.arm_async_prefill_roce) {
            const bool l1_needed = weights_->has_layer(ds41::kEngramLayers[0]) &&
                                   weights_->layer(ds41::kEngramLayers[0]).engram.valid();
            const bool l14_needed = weights_->has_layer(ds41::kEngramLayers[1]) &&
                                    weights_->layer(ds41::kEngramLayers[1]).engram.valid();
            const bool allow_bg_roce = !enc_cqsp64_needs_lazy_gather_ && (l1_needed || l14_needed);
            engram_.arm_async_prefill_roce(allow_bg_roce, l1_needed, l14_needed);
        }
    }

    // Embed Chunk 0 -> (d_h4_a_, d_pre_mix_a_) and Chunk 1 -> (d_h4_b_, d_p32k_pre_mix_a_).
    if (!weights_->embed_bound()) {
        if (err_out) *err_out = "embed.weight not bound";
        return false;
    }
    // P0-2: Chunk 1's d_p32k_comp_topk_n_ holds rank-local counts only (<= sp_stride(16384) int32s).
    // Explicitly memset only n_sp2 entries and pass nullptr to rt_embed_mhc_init_kernel so it NEVER overruns!
    const size_t n_sp2 =
        static_cast<size_t>(sp_stride(pp_sel2.split.a_tokens) + sp_stride(pp_sel2.split.b_tokens));
    if (!check_cuda(cudaMemsetAsync(d_p32k_comp_topk_n_, 0, n_sp2 * sizeof(int32_t), stream_),
                    "p32k clear topk counts", err_out)) {
        return false;
    }
    if (pair_times_) pair_clock_.launch(ds41::prefill_run::PairClock::Clock::now());
    if (!launch_embed_mhc_init(token_ids, d_token_ids_, d_h4_a_, d_pre_mix_a_, M1,
                               d_comp_topk_n_, d_cand_count_, err_out) ||
        !launch_embed_mhc_init(token_ids + M1, d_p32k_token_ids_, d_h4_b_, d_p32k_pre_mix_a_, M2,
                               nullptr, d_cand_count_, err_out)) {
        return false;
    }

    auto log_pair_times = [&]() {
        if (!pair_times_) return;
        const auto pt = pair_clock_.done(ds41::prefill_run::PairClock::Clock::now(), slot_ids[0], positions[0], M_pair);
        std::fprintf(stderr, "[ds41_p32k] rank=%d pair pos=%d rows=%d between_ms=%.2f prepare_ms=%.2f run_ms=%.2f\n",
                     weights_->rank(), positions[0], M_pair, pt.between_ms, pt.prepare_ms, pt.run_ms);
    };

    // P1-4: Once L0..L19 begins mutating KV/index/SWA state, any failure MUST drain streams,
    // quarantine + reset the slot (prohibiting checkpoint parking), and surface clean failure.
    auto fail_after_kv_mutation = [&]() -> bool {
        engram_pf_guard.finish();
        quarantine_and_reset_slot();
        return false;
    };

    // DS41_L20_CKPT: chunk 1 may end a prompt; chunk 0 ends too far below it. If chunk 1 has no decoder
    // rows either, the capture is dropped with this scope: the next chunk has all rows a resume needs.
    L20CaptureScope l20_capture(this, /*keep_outer=*/false);
    if (l20_store_.ready() && ced_exact_trim && env_batch_invariant_exact() > 0) {
        l20_begin_capture(l20_capture.own, slot_ids[0],
                          {positions[M1], pp_sel2.split.a_tokens, pp_sel2.split.b_tokens, true}, prompt_total_len);
    }

    // Execute L0..L19 paired 32K W1/W3 encoder!
    const bool pp_glp_l20_folded = glp_hc_fold_layer_active(19);
    if (!forward_prefill_pingpong_paired_32k_range(
            0, kNumEncoderLayers, slot_ids, token_ids, positions, M1, M2,
            pp_sel1.split, pp_sel2.split, reuse1, reuse2, pp_glp_l20_folded, err_out,
            swa_bnd_a1, swa_bnd_b1, swa_bnd_a2, swa_bnd_b2,
            c0_transport_plan, c1_transport_plan)) {
        return fail_after_kv_mutation();
    }
    engram_pf_guard.finish();

    // Write Layer 20 compressed KV + index K for Chunk 0 (A1 then B1).
    // Because M2 >= 8193 > ced_keep_tail_for_layer(20) (2560), Chunk 0 ALWAYS stops at L20!
    const LayerWeights& lw20 = weights_->layer(20);
    const int R = weights_->rank();
    const int Ma1 = pp_sel1.split.a_tokens;
    const int Mb1 = pp_sel1.split.b_tokens;
    const int Ma1_sp_stride = sp_stride(Ma1);
    const int Mb1_sp_stride = sp_stride(Mb1);
    const int Ma1_sp = std::max(0, std::min(Ma1_sp_stride, Ma1 - R * Ma1_sp_stride));
    const int Mb1_sp = std::max(0, std::min(Mb1_sp_stride, Mb1 - R * Mb1_sp_stride));
    const size_t ro_a1 = static_cast<size_t>(R) * static_cast<size_t>(Ma1_sp_stride);
    const size_t ro_b1 = static_cast<size_t>(Ma1) + static_cast<size_t>(R) * static_cast<size_t>(Mb1_sp_stride);
    if (Ma1_sp > 0) {
        rt_mhc_pre_mix_rmsnorm_kernel<<<Ma1_sp, 256, 0, stream_>>>(
            d_h4_a_ + ro_a1 * kHcMult * kHiddenSize, d_pre_mix_a_ + ro_a1 * kHcMult,
            lw20.attn_norm.data, lw20.attn_norm.dtype,
            d_x_norm_ + ro_a1 * kHiddenSize, Ma1_sp, kHiddenSize, kRmsNormEps);
    }
    if (!run_kv_source_write(20, slot_ids, positions, Ma1, d_x_norm_, err_out, /*sp_active=*/true)) {
        return fail_after_kv_mutation();
    }
    if (Mb1_sp > 0) {
        rt_mhc_pre_mix_rmsnorm_kernel<<<Mb1_sp, 256, 0, stream_>>>(
            d_h4_a_ + ro_b1 * kHcMult * kHiddenSize, d_pre_mix_a_ + ro_b1 * kHcMult,
            lw20.attn_norm.data, lw20.attn_norm.dtype,
            d_x_norm_ + ro_b1 * kHiddenSize, Mb1_sp, kHiddenSize, kRmsNormEps);
    }
    {
        int32_t* saved_slots = d_slot_ids_;
        int32_t* saved_pos   = d_positions_;
        d_slot_ids_  = saved_slots + Ma1;
        d_positions_ = saved_pos + Ma1;
        const bool kv_b1_ok = run_kv_source_write(
            20, slot_ids + Ma1, positions + Ma1, Mb1, d_x_norm_ + static_cast<size_t>(Ma1) * kHiddenSize,
            err_out, /*sp_active=*/true);
        d_slot_ids_  = saved_slots;
        d_positions_ = saved_pos;
        if (!kv_b1_ok) return fail_after_kv_mutation();
    }

    // Check whether Chunk 1 also exits early at L20 (interior pair of 64K/128K -> zero D2D copy!).
    const int c1_win_tail = ced_exact_trim ? ced_exact_win_tail_for_layer(20) : ced_keep_tail_for_layer(20);
    const int c1_min_pos = (c1_win_tail > 0) ? std::max(0, static_cast<int>(prompt_total_len) - c1_win_tail) : 0;
    const int c1_new_off = c1_min_pos - positions[M1];
    const int Ma2 = pp_sel2.split.a_tokens;
    const int Mb2 = pp_sel2.split.b_tokens;
    const int Ma2_sp_stride = sp_stride(Ma2);
    const int Mb2_sp_stride = sp_stride(Mb2);
    const int Ma2_sp = std::max(0, std::min(Ma2_sp_stride, Ma2 - R * Ma2_sp_stride));
    const int Mb2_sp = std::max(0, std::min(Mb2_sp_stride, Mb2 - R * Mb2_sp_stride));
    const size_t ro_a2 = static_cast<size_t>(R) * static_cast<size_t>(Ma2_sp_stride);
    const size_t ro_b2 = static_cast<size_t>(Ma2) + static_cast<size_t>(R) * static_cast<size_t>(Mb2_sp_stride);

    if (!do_head && c1_new_off >= M2) {
        if (Ma2_sp > 0) {
            rt_mhc_pre_mix_rmsnorm_kernel<<<Ma2_sp, 256, 0, stream_>>>(
                d_h4_b_ + ro_a2 * kHcMult * kHiddenSize, d_p32k_pre_mix_a_ + ro_a2 * kHcMult,
                lw20.attn_norm.data, lw20.attn_norm.dtype,
                d_x_norm_ + ro_a2 * kHiddenSize, Ma2_sp, kHiddenSize, kRmsNormEps);
        }
        {
            int32_t* saved_slots = d_slot_ids_;
            int32_t* saved_pos   = d_positions_;
            d_slot_ids_  = d_p32k_slot_ids_;
            d_positions_ = d_p32k_positions_;
            const bool kv_a2_ok = run_kv_source_write(
                20, slot_ids + M1, positions + M1, Ma2, d_x_norm_, err_out, /*sp_active=*/true);
            d_slot_ids_  = saved_slots;
            d_positions_ = saved_pos;
            if (!kv_a2_ok) return fail_after_kv_mutation();
        }
        if (Mb2_sp > 0) {
            rt_mhc_pre_mix_rmsnorm_kernel<<<Mb2_sp, 256, 0, stream_>>>(
                d_h4_b_ + ro_b2 * kHcMult * kHiddenSize, d_p32k_pre_mix_a_ + ro_b2 * kHcMult,
                lw20.attn_norm.data, lw20.attn_norm.dtype,
                d_x_norm_ + ro_b2 * kHiddenSize, Mb2_sp, kHiddenSize, kRmsNormEps);
        }
        {
            int32_t* saved_slots = d_slot_ids_;
            int32_t* saved_pos   = d_positions_;
            d_slot_ids_  = d_p32k_slot_ids_ + Ma2;
            d_positions_ = d_p32k_positions_ + Ma2;
            const bool kv_b2_ok = run_kv_source_write(
                20, slot_ids + M1 + Ma2, positions + M1 + Ma2, Mb2,
                d_x_norm_ + static_cast<size_t>(Ma2) * kHiddenSize, err_out, /*sp_active=*/true);
            d_slot_ids_  = saved_slots;
            d_positions_ = saved_pos;
            if (!kv_b2_ok) return fail_after_kv_mutation();
        }
        if (!rejoin_aux_stream_checked(err_out, "forward_tokens_paired_32k aux join")) {
            return fail_after_kv_mutation();
        }
        if (!check_cuda(cudaStreamSynchronize(stream_), "sync forward_tokens_paired_32k", err_out)) {
            return fail_after_kv_mutation();
        }
        if (nvme_offload_active_ && nvme_offload_is_faulted()) {
            if (comm_.ring_fault_host != nullptr) {
                ds41::tp2::latch_ring_fault(comm_.ring_fault_host);
            }
            if (comm_.poison_ring) comm_.poison_ring();
            if (err_out) *err_out = "NVMe offload fault latched during forward_tokens_paired_32k (fail-closed)";
            return fail_after_kv_mutation();
        }
        log_pair_times();
        if (comm_.check_fault && !comm_.check_fault()) {
            if (err_out) *err_out = "TP4 comm/ring fault detected after forward_tokens_paired_32k sync";
            return fail_after_kv_mutation();
        }
        // Commit seq_len only after full pair completes and syncs cleanly!
        invalidate_batch_row_state();
        sync_dspark_slot_state(slot_ids[0]);
        if (positions[M_pair - 1] + 1 > kv_pool_.slot_seq_len(slot_ids[0])) {
            kv_pool_.set_slot_seq_len(slot_ids[0], positions[M_pair - 1] + 1);
        }
        kv_pool_.disarm_completed_resume_redirects();
        paired_32k_diag_.last_l20_disp = ds41::paired_32k::L20Disposition::kBothEarlyExit;
        return true;
    }

    // Chunk 1 has surviving decoder rows (or LM head): copy rank-local A2 & B2 shards from
    // d_h4_b_ -> d_h4_a_ and d_p32k_pre_mix_a_ -> d_pre_mix_a_, then hand off cleanly to stock
    // forward_tokens at L20 entry (100% shared L20..L39, Cyclic-4 CED, DSpark taps, LM head & sampling)!
    if (Ma2_sp > 0) {
        if (!check_cuda(cudaMemcpyAsync(
                d_h4_a_ + ro_a2 * kHcMult * kHiddenSize,
                d_h4_b_ + ro_a2 * kHcMult * kHiddenSize,
                static_cast<size_t>(Ma2_sp) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_), "p32k handoff h4 A2", err_out) ||
            !check_cuda(cudaMemcpyAsync(
                d_pre_mix_a_ + ro_a2 * kHcMult,
                d_p32k_pre_mix_a_ + ro_a2 * kHcMult,
                static_cast<size_t>(Ma2_sp) * kHcMult * sizeof(float),
                cudaMemcpyDeviceToDevice, stream_), "p32k handoff pm A2", err_out)) {
            return fail_after_kv_mutation();
        }
    }
    if (Mb2_sp > 0) {
        if (!check_cuda(cudaMemcpyAsync(
                d_h4_a_ + ro_b2 * kHcMult * kHiddenSize,
                d_h4_b_ + ro_b2 * kHcMult * kHiddenSize,
                static_cast<size_t>(Mb2_sp) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_), "p32k handoff h4 B2", err_out) ||
            !check_cuda(cudaMemcpyAsync(
                d_pre_mix_a_ + ro_b2 * kHcMult,
                d_p32k_pre_mix_a_ + ro_b2 * kHcMult,
                static_cast<size_t>(Mb2_sp) * kHcMult * sizeof(float),
                cudaMemcpyDeviceToDevice, stream_), "p32k handoff pm B2", err_out)) {
            return fail_after_kv_mutation();
        }
    }
    p32k_handoff_l20_active_ = true;
    p32k_handoff_pp_sel_     = pp_sel2;
    p32k_handoff_glp_folded_ = pp_glp_l20_folded;
    if (!forward_tokens(
            slot_ids + M1, token_ids + M1, positions + M1, M2,
            sample_params ? (sample_params + M1) : nullptr, out,
            nullptr, nullptr, err_out, prompt_total_len)) {
        return fail_after_kv_mutation();
    }
    log_pair_times(); // here run_ms includes the decoder layers and the head
    paired_32k_diag_.last_l20_disp = ds41::paired_32k::L20Disposition::kChunk1Handoff;
    return true;
}

std::vector<ds41::SmallSwitch> Ds41Tp4Runtime::small_switches() const {
    const bool fold = cuda_graph_enabled_ &&
        !decode_graph_short_ctx(0, 1, comm_.graph_fold_short, env_batch_invariant_exact() > 0, env_longctx_opt(),
                                kv_pool_.d_comp_kv_fp4_pool() != nullptr, env_decode_short_idx_skip());
    const bool waves = nvme_offload_active_;
    return {
        {"graph_fold_short", fold ? 1u : 0u, true, graph_folds_},
        {"wave_reset", waves && tp2_pf_tma_ready_ && comm_.tp2_wave_reset ? 1u : 0u, true, tp2_wave_resets_},
        {"sp_scratch", waves ? static_cast<uint64_t>(tp2_sp_scratch_) : 0u},
        {"shared_copy", waves ? tp2_shared_copy_slots_ : 0u, true, tp2_shared_copies_},
        {"early_w13", waves ? static_cast<uint64_t>(tp2_early_w13_rows_) : 0u, true, tp2_early_w13_used_},
        // One node waits by default, and two nodes write their own counts at the end.
        {"engram_in_wait", waves && tp_policy_.sharded_engram ? static_cast<uint64_t>(tp2_engram_in_wait_) : 0u},
    };
}
