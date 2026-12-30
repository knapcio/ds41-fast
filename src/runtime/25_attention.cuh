// src/runtime/25_attention.cuh — Attention sublayer execution across decode and prefill paths
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/25_attention.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// Only emit nodes while constructing prestaged decode segments. Captured
// addresses remain fixed until destroy() invalidates all graph executables.
inline void Ds41Tp4Runtime::stamp_decode(int index) {
    if (d_stage_stamps_ && (prestaged_engram_mask_ & 0x80u)) {
        if (p38a::detail() && index < p36a::Head) {
            const int layer = index / p36a::Stride, edge = index % p36a::Stride;
            if (edge == p36a::FfnMhc || edge == p36a::LayerEnd) {
                const auto mark = edge == p36a::FfnMhc ? p38a::AttnBegin : p38a::MoeBegin;
                p38a::end_kernel<<<1, 1, 0, stream_>>>(d_stage_stamps_ + index,
                    d_stage_stamps_ + p38a::offset(layer, mark),
                    static_cast<const comm::GpuRingDevState*>(comm_.direct_mr_ring_dev_state));
                return;
            }
        }
        p36a::stamp_kernel<<<1, 1, 0, stream_>>>(d_stage_stamps_ + index);
    }
}

const float2* Ds41Tp4Runtime::get_or_build_cqsp64_inv_rope_tab(
    const int32_t* pos_dev, int m_sp, const float* freqs32
) {
    if (d_cqsp64_inv_rope_tab_ == nullptr || pos_dev == nullptr || freqs32 == nullptr || m_sp <= 0) {
        return nullptr;
    }
    const auto lk = cqsp64_inv_rope_cache_.lookup_or_allocate(
        reinterpret_cast<uintptr_t>(pos_dev), m_sp, reinterpret_cast<uintptr_t>(freqs32));
    if (lk.slot < 0) return nullptr;
    const size_t slot_elems =
        static_cast<size_t>(cqsp64_inv_rope_cache_.slot_cap_rows()) *
        static_cast<size_t>(ds41::cold_prefill::kInvRopePairsPerRow);
    float2* tab = d_cqsp64_inv_rope_tab_ + static_cast<size_t>(lk.slot) * slot_elems;
    if (!lk.hit) {
        ds41::prefill_cqsp64::rt_prefill_cqsp64_inv_rope_compact_kernel<<<(m_sp + 7) / 8, 256, 0, stream_>>>(
            pos_dev, freqs32, tab, m_sp);
    }
    return tab;
}

bool Ds41Tp4Runtime::l2pf_w2_will_fire(int layer_id, const LayerWeights& lw, int M) const {
    // Keep in sync with `use_shard_qkv`, `p12_shard_qkv_ok`, `p12_qkv_post_norms_ok`,
    // `use_direct_mr_qkv` and the W2 span choice in run_attention_sublayer below.
    if (!l2pf_windows::ag_wqb(M) || !env_ring_wait_l2pf()) return false;
    const int W = weights_->world_size();
    const bool use_shard_qkv =
        d_sharded_ag_tx_ != nullptr && d_sharded_ag_buf_ != nullptr && M <= sharded_max_m_ &&
        ds41::sharded::should_shard_qkv(
            W, M, kQLoraRank, kHeadDim, static_cast<bool>(comm_.allgather_bf16),
            comm_.ring_decode_ag_enabled, /*sp_active=*/false);
    if (!use_shard_qkv) return false;
    const auto qkv = ds41::sharded::qkv_shard(weights_->rank(), W);
    const int qr_local = qkv.q.rows;
    const int kv_local = qkv.kv.rows;
    const size_t elems_per_rank = static_cast<size_t>(M) * static_cast<size_t>(qkv.slot());
    const bool p12_shard_qkv_ok =
        env_decode_fused() && env_tc_decode_gemv() && (M >= 1 && M <= 128) &&
        ((qr_local & 7) == 0) && ((kv_local & 7) == 0) && ((kHiddenSize & 31) == 0) &&
        (lw.wq_a.cols == kHiddenSize) && (lw.wkv.cols == kHiddenSize) &&
        ((ds41::dense_one::bits(lw.wq_a.weight) & 15u) == 0u) &&
        ((ds41::dense_one::bits(lw.wkv.weight) & 15u) == 0u);
    const bool p12_qkv_post_norms_ok =
        env_decode_fused() && lw.q_norm.dtype == ds41::pack::DTYPE_BF16;
    const bool use_direct_mr_qkv =
        p12_shard_qkv_ok && tp_policy_.direct_mr &&
        comm_.decode_direct_mr_enabled && ds41::decode_moe_lpt::decode_direct_mr_enabled() &&
        (comm_.direct_mr_ring_ctrl_dev != nullptr) &&
        (comm_.direct_mr_ring_dev_state != nullptr) &&
        (d_wormhole_wave_sync_ != nullptr) &&
        static_cast<bool>(comm_.direct_mr_wait_allgather_bf16) &&
        (elems_per_rank * sizeof(uint16_t) <= ds41::comm::kRingSlotRxBytes);
    if (!use_direct_mr_qkv || !p12_qkv_post_norms_ok) return false;
    size_t unit = 0u;
    return wq_b_slice_span(layer_id, lw, M, unit).valid();
}

l2pf_windows::Span Ds41Tp4Runtime::wq_b_slice_span(int layer_id, const LayerWeights& lw, int M, size_t& unit) const {
    const auto tp_shard = ds41::tp::attn_shard(weights_->rank(), weights_->world_size()); // uneven at world_size 3
    const int rows = tp_shard.q_rows;
    const int off  = tp_shard.wq_b_off(lw.attn_sharded_in_pack);
    if (const int x = tp3_qtail_.heads(M); x > 0) {
        const auto r = ds41::tp3_rank2::qtail_reads(weights_->rank(), x).first;
        unit = static_cast<size_t>(kQLoraRank);
        return l2pf_windows::wq_b_raw_span(lw.wq_b.weight, lw.wq_b.rows, lw.wq_b.cols, static_cast<int>(r.begin()),
                                           static_cast<int>(r.size()), SIZE_MAX);
    }
    const void* zp = nullptr;
    size_t      zb = 0u;
    unit = 128u; // the Z2B blob has no byte-addressable rows
    if (z2b_bridge_ && z2b_bridge_->wq_b_prefetch_span(layer_id, M, rows, kQLoraRank, off, zp, zb) &&
        zp != nullptr && zb > 0u) {
        return {zp, zb};
    }
    unit = static_cast<size_t>(kQLoraRank);
    if (!lw.wq_b.valid() || lw.wq_b.packed_only || lw.wq_b.cols != kQLoraRank) return {};
    return l2pf_windows::wq_b_shard_span(lw.wq_b.weight, lw.wq_b.rows, lw.wq_b.cols, weights_->rank(),
                                         weights_->world_size(), lw.attn_sharded_in_pack, SIZE_MAX);
}

l2pf_windows::Span Ds41Tp4Runtime::qtail_rest_span(const LayerWeights& lw, int M) const {
    const int x = tp3_qtail_.heads(M);
    if (x == 0) return {};
    const auto r = ds41::tp3_rank2::qtail_reads(weights_->rank(), x).rest;
    return l2pf_windows::wq_b_raw_span(lw.wq_b.weight, lw.wq_b.rows, lw.wq_b.cols, static_cast<int>(r.begin()),
                                       static_cast<int>(r.size()), SIZE_MAX);
}

// DS41_PREFIX_DIGEST=1 (test only): records the largest spread of the block scales inside one packed query of a prefill
// chunk. No kernel: it waits for the stream and copies the queries to the host, before other phases reuse the buffer.
void Ds41Tp4Runtime::note_index_queries(int rows) {
    if (query_spread_ < 0 || !forward_is_prefill_ || rows <= 0) return;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream_, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone) return;
    std::vector<ds41::longctx::PackedIndexQuery> queries(static_cast<size_t>(rows));
    if (cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(queries.data(), d_iq_packed_, queries.size() * sizeof(queries[0]), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    for (const auto& q : queries)
        for (int h = 0; h < kIndexHeads; ++h) query_spread_ = std::max(query_spread_, kv_layout::index_scale_spread(q, h));
}

bool Ds41Tp4Runtime::run_attention_sublayer(
    int layer_id,
    const int32_t* h_slot_ids,
    const int32_t* h_positions,
    int M,
    const __nv_bfloat16* d_x_in,
    float* d_attn_out,
    std::string* err_out,
    bool x_act_fp8_ready,
    bool kv_source_already_written,
    bool sp_active,
    int M_q_arg,
    bool force_prefill_kernels,
    bool skip_allreduce,
    bool sp_cyclic4,
    int c4_trim_off,
    bool* wormhole_armed_out,
    bool* wormhole_high_m_out,
    const std::function<bool(cudaStream_t)>* ar_overlap_fn,
    bool* direct_mr_armed_out,
    bool* direct_mr_use_rsag_out
) {
    if (wormhole_armed_out) *wormhole_armed_out = false;
    if (wormhole_high_m_out) *wormhole_high_m_out = false;
    if (direct_mr_armed_out) *direct_mr_armed_out = false;
    if (direct_mr_use_rsag_out) *direct_mr_use_rsag_out = false;
    const LayerWeights& lw = weights_->layer(layer_id);
    const int W = weights_->world_size();
    const int R = weights_->rank();
    const auto tp_shard = ds41::tp::attn_shard(R, W); // uneven at world_size 3
    const int H_local = tp_shard.heads;
    const int o_groups_local = tp_shard.groups;
    const int o_mid_local_dim = tp_shard.o_mid;
    const int ratio = compress_ratio_for_layer(layer_id);
    const int src_idx = kv_source_index_for_layer(layer_id);
    const float* freqs32 = d_rope_freqs_ + ((ratio > 0) ? 32 : 0);
    const bool detail = d_stage_stamps_ && (prestaged_engram_mask_ & 0x80u) && p38a::detail();
    unsigned q_path = 0, wo_path = 0;
    DenseRaw raw(*this, layer_id, ds41::dense_one::kAttn, M); // DS41_DENSE_ONE_COPY: in front of each launch that reads raw weights
    auto raw_ready = [&]() { return check_cuda(raw.need(stream_), "unpack the attention weights", err_out); };
    auto mark = [&](p38a::Mark edge) {
        if (detail) stamp_decode(p38a::offset(layer_id, edge));
    };
    const int M_q = (M_q_arg >= 0) ? M_q_arg : M;
    const bool packed_prefill = dense_one_ && z2b_bridge_ && force_prefill_kernels && !sp_active && M_q <= ds41::dense_one::kPackedPrefillRows;
    const int delta_q = M - M_q;
    const int c4_q_off = c4_trim_off + delta_q;
    const int M_sp_stride = sp_active ? sp_stride(M) : M;
    const int M_pad       = sp_active ? sp_pad(M) : M;
    const int M_sp        = sp_active
        ? (sp_cyclic4 ? ds41::cyclic4_ced::c4_count(c4_trim_off, c4_trim_off + M, R, sp_ranks())
                      : std::max(0, std::min(M_sp_stride, M - R * M_sp_stride)))
        : M;
    const int M_sp_q_stride = sp_cyclic4 ? ds41::cyclic4_ced::c4_stride(M_q, sp_ranks()) : M_sp_stride;
    const int M_sp_q      = sp_cyclic4 ? ds41::cyclic4_ced::c4_count(c4_q_off, c4_trim_off + M, R, sp_ranks()) : M_sp;
    const int delta_sp_r  = sp_cyclic4 ? ds41::cyclic4_ced::c4_delta_local(c4_trim_off, c4_q_off, R, sp_ranks()) : 0;
    const size_t sp_ro    = (sp_active && !sp_cyclic4)
        ? (static_cast<size_t>(R) * static_cast<size_t>(M_sp_stride))
        : 0u;
    // DS41_FORCE_PREFILL_FAST: the radix indexer with page pruning instead of the four-query kernel.
    auto small_prefill_indexer = [&](int rows) {
        return ds41::force_prefill_fast::indexer_on(ds41::force_prefill_fast::mask(), force_prefill_kernels, rows);
    };
    const int eff_inline_win_p0 = (inline_win_p0_ >= 0) ? inline_win_p0_ : -1;
    const int32_t* h_slot_q = h_slot_ids + delta_q;
    const int32_t* h_pos_q  = h_positions + delta_q;
    const int32_t* d_slot_q = d_slot_ids_ + delta_q;
    const int32_t* d_pos_q  = d_positions_ + delta_q;
    const int32_t* d_win_prev_q = (eff_inline_win_p0 >= 0)
        ? nullptr
        : (d_batch_win_prev_ + static_cast<size_t>(delta_q) * kSwaWindow);
    int32_t* d_topk_q     = d_comp_topk_ + static_cast<size_t>(delta_q) * kIndexTopK;
    int32_t* d_topk_n_q   = d_comp_topk_n_ + delta_q;
    int32_t* d_cand_blk_q = d_cand_blocks_ + static_cast<size_t>(delta_q) * kCandidateTopKBlocks;
    int32_t* d_cand_cnt_q = d_cand_count_ + delta_q;
    const __nv_bfloat16* d_x_in_q = d_x_in + static_cast<size_t>(delta_q) * kHiddenSize;
    if (sp_active && sp_cyclic4 && M_sp > 0) {
        ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
            ds41::cyclic4_ced::rt_cyclic4_extract_meta_kernel<decltype(w)::value><<<(M_sp + 255) / 256, 256, 0, stream_>>>(
                d_slot_ids_, d_positions_, d_c4_slot_sp_, d_c4_pos_sp_, c4_trim_off, R, M_sp);
        });
    }

    auto prof_start = [&]() {
        if (op_prof_) cudaEventRecord(prof_ev0_, stream_);
    };
    auto prof_end = [&](double& dst) {
        if (op_prof_) {
            cudaEventRecord(prof_ev1_, stream_);
            cudaEventSynchronize(prof_ev1_);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, prof_ev0_, prof_ev1_);
            dst += static_cast<double>(ms);
        }
    };

    // 0. Compressed KV + index K source-write:
    //    - Non-SP decode (L2, L8, L14, L20): fork onto s_aux_ ahead of q_a_kv so its dense
    //      projections + serial pool/norm/write kernels overlap q_ag + q_norms + wq_b (0-ULP!).
    //    - Otherwise: Layer 20 runs ahead of Q/KV on stream_; L2/L8/L14 run after q_b.
    struct KvWriteJoinGuard {
        cudaStream_t main_s;
        cudaStream_t aux_s;
        cudaEvent_t ev_done;
        bool* aux_used;
        bool* aux_drain_failed;
        std::string* err_out;
        bool forked = false;
        bool done_recorded = false;

        void handle_join_failure(cudaError_t fail_err, const char* op, const char* ctx, std::string* err) noexcept {
            forked = false; // Disarm so destructor never retries and discards.
            cudaStreamCaptureStatus main_cap = cudaStreamCaptureStatusNone;
            cudaStreamCaptureStatus aux_cap  = cudaStreamCaptureStatusNone;
            const bool main_cap_ok = (cudaStreamIsCapturing(main_s, &main_cap) == cudaSuccess);
            const bool aux_cap_ok  = (cudaStreamIsCapturing(aux_s, &aux_cap) == cudaSuccess);
            const bool capturing =
                (!main_cap_ok || main_cap != cudaStreamCaptureStatusNone) ||
                (!aux_cap_ok  || aux_cap  != cudaStreamCaptureStatusNone);
            cudaError_t sync_err = cudaSuccess;
            if (!capturing) {
                // Eager path: drain s_aux_ so caller recovery cannot reuse shared scratch/pool
                // while partially enqueued KV work is still in flight.
                sync_err = cudaStreamSynchronize(aux_s);
                if (sync_err == cudaSuccess) {
                    *aux_used = false;
                    *aux_drain_failed = false;
                } else {
                    *aux_drain_failed = true;
                }
            }
            // Capture path: cudaStreamSynchronize is invalid during capture; leave *aux_used
            // set for capture teardown and propagate the explicit error.
            std::string msg = std::string(ctx) + " (" + op + "): " + cudaGetErrorString(fail_err);
            if (!capturing && sync_err != cudaSuccess) {
                msg += std::string("; s_aux_ sync failed: ") + cudaGetErrorString(sync_err);
            }
            if (err != nullptr) {
                if (err->empty()) *err = msg;
                else { *err += "; "; *err += msg; }
            } else {
                std::fprintf(stderr, "[ds41_tp4] %s\n", msg.c_str());
            }
        }

        bool join(std::string* err, const char* ctx) noexcept {
            if (!forked) return true;
            forked = false;
            if (!done_recorded) {
                const cudaError_t rec_err = cudaEventRecord(ev_done, aux_s);
                if (rec_err != cudaSuccess) {
                    handle_join_failure(rec_err, "record", ctx, err);
                    return false;
                }
                done_recorded = true;
            }
            const cudaError_t wait_err = cudaStreamWaitEvent(main_s, ev_done, 0);
            if (wait_err != cudaSuccess) {
                handle_join_failure(wait_err, "wait", ctx, err);
                return false;
            }
            *aux_used = false;
            *aux_drain_failed = false;
            return true;
        }

        ~KvWriteJoinGuard() {
            if (forked) {
                (void)join(err_out, "kv_write side cleanup join");
            }
        }
    } kv_write_join_guard{stream_, s_aux_, ev_aux_idle_, &aux_stream_used_, &aux_stream_drain_failed_, err_out};

    bool kv_poison_active = false;
#ifdef DS41_TEST_POISON
    kv_poison_active = test_poison.on || (test_poison.layer >= 0);
#endif
    const bool can_overlap_kv_write =
        env_kv_write_side_stream() &&
        (!forward_is_prefill_) &&
        (!aux_stream_drain_failed_) &&
        (!kv_poison_active) &&
        is_kv_source_layer(layer_id) && !kv_source_already_written &&
        (!sp_active) && (!force_prefill_kernels) && (M_q == M) &&
        (M >= 1 && M <= kDecodeGraphMaxM) &&
        (s_aux_ != nullptr) && (ev_l2pf_trigger_ != nullptr) && (ev_aux_idle_ != nullptr) &&
        (kv_pool_.resume_redirects_armed() <= 0) && (op_prof_ == nullptr);
    if (can_overlap_kv_write) {
        if (!check_cuda(cudaEventRecord(ev_l2pf_trigger_, stream_), "kv_write side fork record", err_out) ||
            !check_cuda(cudaStreamWaitEvent(s_aux_, ev_l2pf_trigger_, 0), "kv_write side fork wait", err_out)) {
            return false;
        }
        // Arm join guard immediately once the fork succeeds, before any s_aux_ work is queued.
        aux_stream_used_ = true;
        kv_write_join_guard.forked = true;
        if (!run_kv_source_write(layer_id, h_slot_ids, h_positions, M, d_x_in, err_out,
                                 /*sp_active=*/false, /*comm_s=*/nullptr, /*exec_s=*/s_aux_)) {
            (void)kv_write_join_guard.join(err_out, "kv_write side error join");
            return false;
        }
        const cudaError_t rec_err = cudaEventRecord(ev_aux_idle_, s_aux_);
        if (rec_err != cudaSuccess) {
            kv_write_join_guard.handle_join_failure(rec_err, "record", "kv_write side done", err_out);
            return false;
        }
        kv_write_join_guard.done_recorded = true;
        kv_source_already_written = true;
    } else if (layer_id == 20 && !kv_source_already_written) {
        if (!run_kv_source_write(layer_id, h_slot_ids, h_positions, M, sp_active ? d_x_norm_ : d_x_in, err_out, sp_active)) {
            return false;
        }
    }

    // 1. Q & Sliding-Window KV projections (in SP mode: M/4 sharded wq_a + wkv + q_norm + kv_win_norm ->
    //    Encoder L0..L19 CQSP-64: qr_fp8 stays 100% local, AllGather ONLY 528 B/row MXFP8 kv_win (4.45x smaller!);
    //    Otherwise: ONE packed AllGather of compact qr_fp8(1280B) + qr_scale(40B+8B) + kv_win_cur(1024B) = 2352 B/row!)
    const bool p13d_on = env_prefill_attn_opt();
    auto use_p13d_gemm = [&](int m_cur, int m_full) noexcept -> bool {
        if (!p13d_on) return false;
        if (env_batch_invariant_exact() > 0 && !force_prefill_kernels && m_full <= 1024) return false;
        return (m_cur > 128 || force_prefill_kernels);
    };
    if (sp_active && enc_cqsp64_needs_lazy_gather_ && layer_id < kNumEncoderLayers && env_enc_cqsp64()) {
        bool cqsp_fatal = false;
        (void)ensure_enc_cqsp64_sharded_gathered(err_out, &cqsp_fatal);
        if (cqsp_fatal) return false;
    }
    if (sp_active && sp_cyclic4 && dec_cqsp64_needs_lazy_gather_ &&
        ds41::prefill_cqsp64::is_decoder_cqsp64_layer(layer_id) &&
        ds41::prefill_cqsp64::env_dec_cqsp64_enabled()) {
        bool cqsp_fatal = false;
        (void)ensure_dec_cqsp64_sharded_gathered(err_out, &cqsp_fatal);
        if (cqsp_fatal) return false;
    }
    const int cqsp64_max_m_alloc = ((cfg_.max_batch_tokens + 3) & ~3) + 4;
    // Token-owner attention of a block-split chunk. Four ranks: encoder layers only, because Cyclic-4 has its own path
    // for L20..L36 below; with DS41_SHORT_PREFILL bit 2 also the decoder layers in front of the first trimmed row.
    // Three ranks crop the decoder tail in blocks, so they take the block path there as well
    // (with DS41_TP3_CYCLIC3_CED only until the first row is trimmed).
    // The 64-head weights are those of the unsharded pack, already in memory. DS41_DEC_CQSP64=0 turns that part off.
    const bool cq_block_ready =
        (env_enc_cqsp64() && enc_cqsp64_layer_ready(layer_id)) ||
        ((!tp_policy_.cyclic4_tail || (short_prefill_ & cyclic4_ced::kBlockDecoder)) &&
         ds41::prefill_cqsp64::env_dec_cqsp64_enabled() && dec_cqsp64_layer_ready(layer_id));
    const bool use_enc_cqsp64 =
        sp_active && (!sp_cyclic4) && (M_q == M) && sp_world_ok() && cq_block_ready &&
        ds41::prefill_cqsp64::cqsp64_scratch_fits(M_sp_stride, M_sp_stride, cqsp64_max_m_alloc, W) &&
        (kv_pool_.d_comp_kv_fp4_pool() != nullptr || ratio == 0) &&
        !(env_batch_invariant_exact() > 0 && !force_prefill_kernels && M <= 1024);
    const bool c4_local_idx_ready_for_layer =
        (ratio == 0) || is_index_source_layer(layer_id) ||
        (c4_local_topk_src_layer_ == index_source_for_layer(layer_id) &&
         c4_local_topk_ptr_ != nullptr && c4_local_topk_n_ptr_ != nullptr);
    int dec_cq_win_p0 = eff_inline_win_p0;
    if (dec_cq_win_p0 < 0 && sp_active && sp_cyclic4 && !kv_pool_.has_active_fork() && M > 0) {
        bool c_ok = true;
        for (int i = 1; i < M; ++i) {
            if (h_slot_ids[i] != h_slot_ids[0] || h_positions[i] != h_positions[0] + i) {
                c_ok = false;
                break;
            }
        }
        if (c_ok) dec_cq_win_p0 = h_positions[0];
    }
    const bool use_dec_cqsp64 =
        sp_active && sp_cyclic4 && ced_cyclic4_on() &&
        ds41::prefill_cqsp64::env_dec_cqsp64_enabled() &&
        dec_cqsp64_layer_ready(layer_id) &&
        c4_local_idx_ready_for_layer &&
        (dec_cq_win_p0 >= 0) &&
        ds41::prefill_cqsp64::dec_cqsp64_scratch_fits(M, M_sp_stride, M_sp_q, cqsp64_max_m_alloc, W) &&
        (kv_pool_.d_comp_kv_fp4_pool() != nullptr || ratio == 0);
    const bool use_any_cqsp64 = use_enc_cqsp64 || use_dec_cqsp64;
    if (use_enc_cqsp64 && layer_id >= kNumEncoderLayers) ++last_prefill_diag_.block_decoder;
    // The same attention on one rank, without an exchange. Its two extra inputs are in d_o_mid_local_, which nothing else
    // uses before wo_a: [M, 512] pool rows of the top-k, then the [M, 528 B] window keys.
    const bool one_rank_cqsp64 =
        !sp_active && env_enc_cqsp64() && p13d_on && kv_pool_.d_win_ring() != nullptr &&
        ds41::prefill_cqsp64::one_rank_token_owner(H_local, layer_id, M, M_q, eff_inline_win_p0,
                                                   static_cast<size_t>(o_mid_local_dim) * sizeof(__nv_bfloat16)) &&
        (kv_pool_.d_comp_kv_fp4_pool() != nullptr || ratio == 0);
    int32_t* const one_rank_topk = reinterpret_cast<int32_t*>(d_o_mid_local_);
    uint8_t* const one_rank_kv   = reinterpret_cast<uint8_t*>(d_o_mid_local_) +
                                   static_cast<size_t>(M) * ds41::prefill_cqsp64::kOneRankTopkRowBytes;
    bool one_rank_kv_ready = false; // the q path below has written the window keys
    // Persistent projections (DS41_PREFILL_DENSE_PERSIST): split prefill, and with one or two ranks also a chunk that
    // every rank runs whole. Decode has too few rows for them.
    namespace dense_p = ds41::prefill_dense_p;
    const dense_p::Ctx dense = sp_active || dense_p::whole_chunks(W)
        ? dense_p::make_ctx(d_pp_dense_ctr_, sm_count_, W) : dense_p::Ctx{};
    bool rope_in_flash = false;   // q left wq_b without its RoPE
    const size_t kv_contig_aligned_bytes =
        ((static_cast<size_t>(M) * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes) + 15u) & ~size_t(15u);
    uint8_t* const kv_mxfp8_all   = use_any_cqsp64 ? reinterpret_cast<uint8_t*>(d_o_local_) : nullptr;
    uint8_t* const kv_mxfp8_c4_ag = use_dec_cqsp64 ? (kv_mxfp8_all + kv_contig_aligned_bytes) : nullptr;
    prof_start();
    if (sp_active) {
        const __nv_bfloat16* x_sp = d_x_in + sp_ro * kHiddenSize;
        uint8_t* fp8_sp = d_act_fp8_ + sp_ro * kHiddenSize;
        uint8_t* sc_sp  = d_act_scale_ + sp_ro * (kHiddenSize / 32);
        __nv_bfloat16* qr_sp = d_qr_ + sp_ro * kQLoraRank;
        __nv_bfloat16* kv_sp = d_kv_win_cur_ + sp_ro * kHeadDim;
        const bool p13d_qkv_sp_ok =
            use_p13d_gemm(M_sp, M) && (M_sp > 0) &&
            ((kQLoraRank & 127) == 0) && ((kHeadDim & 127) == 0) && ((kHiddenSize & 63) == 0) &&
            (lw.wq_a.cols == kHiddenSize) && (lw.wkv.cols == kHiddenSize) &&
            (((ds41::dense_one::bits(lw.wq_a.weight) | ds41::dense_one::bits(lw.wkv.weight)) & 15u) == 0u) &&
            (((reinterpret_cast<uintptr_t>(sc_sp) | reinterpret_cast<uintptr_t>(lw.wq_a.scale) |
               reinterpret_cast<uintptr_t>(lw.wkv.scale)) & 1u) == 0u);
        if (M_sp > 0) {
            if (!x_act_fp8_ready) {
                launch_act_quant_mxfp8(x_sp, fp8_sp, sc_sp, M_sp, kHiddenSize, stream_);
            }
            if (p13d_qkv_sp_ok &&
                dense_p::try_wq_a_wkv(
                    dense, fp8_sp, sc_sp, lw.wq_a.weight, lw.wq_a.scale, qr_sp, kQLoraRank,
                    lw.wkv.weight, lw.wkv.scale, kv_sp, kHeadDim, M_sp, kHiddenSize, stream_)) {
            } else if (p13d_qkv_sp_ok) {
                if (!check_cuda(ds41::prefill_attn_opt::launch_prefill_wq_a_wkv_fused(
                        fp8_sp, sc_sp,
                        lw.wq_a.weight, lw.wq_a.scale, qr_sp, kQLoraRank,
                        lw.wkv.weight, lw.wkv.scale, kv_sp, kHeadDim,
                        M_sp, kHiddenSize, stream_), "launch_prefill_wq_a_wkv_fused (sp)", err_out)) {
                    return false;
                }
            } else {
                if (!check_cuda(launch_linear_fp8_prequant(fp8_sp, sc_sp, lw.wq_a, qr_sp, true,
                                                           M_sp, kQLoraRank, kHiddenSize, 0, 0, stream_,
                                                           1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels),
                                "run_attention_sublayer sp wq_a", err_out)) return false;
                if (!check_cuda(launch_linear_fp8_prequant(fp8_sp, sc_sp, lw.wkv, kv_sp, true,
                                                           M_sp, kHeadDim, kHiddenSize, 0, 0, stream_,
                                                           1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels),
                                "run_attention_sublayer sp wkv", err_out)) return false;
            }

            uint8_t* qr_fp8_sp_l = d_act_fp8_ + sp_ro * kQLoraRank;
            uint8_t* qr_sc_sp_l  = d_act_scale_ + sp_ro * (kQLoraRank / 32);
            if (dense_p::norms_ok(dense, M_sp, {qr_sp, lw.q_norm.data})) {
                dense_p::launch_q_norm(qr_sp, lw.q_norm.data, lw.q_norm.dtype, qr_fp8_sp_l, qr_sc_sp_l, M_sp, kRmsNormEps, stream_);
            } else {
                rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<false><<<M_sp, 256, 0, stream_>>>(
                    qr_sp, lw.q_norm.data, lw.q_norm.dtype, qr_fp8_sp_l, qr_sc_sp_l, M_sp, kQLoraRank, kRmsNormEps);
            }
            if (!check_cuda(cudaPeekAtLastError(), "run_attention_sublayer sp q_norm_quant", err_out)) return false;
        }
        tp2_trace_stage(PfStage::QkvA, layer_id);
        uint8_t* qr_fp8_sp = d_act_fp8_ + sp_ro * kQLoraRank;
        uint8_t* qr_sc_sp  = d_act_scale_ + sp_ro * (kQLoraRank / 32);
        if (use_any_cqsp64) {
            // Pillar 3 + (Decoder Cyclic-4 CQSP-64):
            //   qr_fp8 stays 100% local; emit & AllGather ONLY 528 B/row MXFP8 kv_win (3.52x..4.45x smaller!)
            //   overlapped on `comm_stream_` behind local 64-head `wq_b + RoPE` on `stream_` (0-ULP exact!).
            const size_t kv_q_bytes = static_cast<size_t>(M_sp_stride) * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes;
            uint8_t* kv_ag_dst = use_dec_cqsp64 ? kv_mxfp8_c4_ag : kv_mxfp8_all;
            uint8_t* kv_q_ptr  = kv_ag_dst + static_cast<size_t>(R) * kv_q_bytes;
            const int32_t* kv_pos_sp = use_dec_cqsp64 ? d_c4_pos_sp_ : (d_positions_ + sp_ro);
            if (M_sp > 0) {
                if (dense_p::norms_ok(dense, M_sp, {kv_sp, lw.kv_norm.data})) {
                    dense_p::launch_kv_norm(kv_sp, lw.kv_norm.data, lw.kv_norm.dtype, kv_pos_sp, freqs32,
                                            kv_q_ptr, M_sp, kRmsNormEps, stream_);
                } else {
                    ds41::prefill_cqsp64::rt_kv_win_norm_rope_mxfp8_emit_kernel<<<M_sp, 256, 0, stream_>>>(
                        kv_sp, lw.kv_norm.data, lw.kv_norm.dtype, kv_pos_sp, freqs32,
                        kv_q_ptr, nullptr, M_sp, kRmsNormEps);
                }
                if (!check_cuda(cudaPeekAtLastError(), "run_attention_sublayer cq kv_win_emit", err_out)) return false;
            }
            const bool overlap_kv_ag =
                (comm_stream_ != nullptr) && (pp_ev_kv_ready_ != nullptr) && (pp_ev_kv_done_ != nullptr);
            struct CommKvJoinGuard {
                Ds41Tp4Runtime* rt = nullptr;
                bool armed = false;
                ~CommKvJoinGuard() noexcept {
                    if (armed && rt != nullptr) {
                        if (!rt->prefill_slice_abandoning_) {
                            if (rt->comm_.abort_transport) rt->comm_.abort_transport();
                            else if (rt->comm_.poison_ring) rt->comm_.poison_ring();
                        }
                        if (rt->comm_stream_ != nullptr &&
                            cudaStreamSynchronize(rt->comm_stream_) != cudaSuccess) {
                            rt->mark_teardown_quarantined();
                        }
                    }
                }
            } comm_kv_guard{this, false};
            if (overlap_kv_ag) {
                if (!check_cuda(cudaEventRecord(pp_ev_kv_ready_, stream_), "sb cq kv_ag ready", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(comm_stream_, pp_ev_kv_ready_, 0), "sb cq kv_ag wait", err_out)) {
                    return false;
                }
                comm_kv_guard.armed = true;
                if (!run_sp_allgather_bytes(kv_q_ptr, kv_ag_dst, kv_q_bytes, comm_stream_, err_out)) {
                    return false;
                }
                if (!check_cuda(cudaEventRecord(pp_ev_kv_done_, comm_stream_), "sb cq kv_ag done", err_out)) {
                    return false;
                }
            } else {
                if (!run_sp_allgather_bytes(kv_q_ptr, kv_ag_dst, kv_q_bytes, stream_, err_out)) {
                    return false;
                }
            }
            // Local wq_b + RoPE on surviving local rows (`M_sp_q` for C4, `M_sp` for Enc) x ALL 64 heads (N = 32768)
            // overlapped behind `kv_win_ag`!
            const int m_wqb_cq = use_dec_cqsp64 ? M_sp_q : M_sp;
            if (M_q > 0 && m_wqb_cq > 0) {
                const uint8_t* qr_fp8_cq = use_dec_cqsp64
                    ? (qr_fp8_sp + static_cast<size_t>(delta_sp_r) * kQLoraRank)
                    : qr_fp8_sp;
                const uint8_t* qr_sc_cq = use_dec_cqsp64
                    ? (qr_sc_sp + static_cast<size_t>(delta_sp_r) * (kQLoraRank / 32))
                    : qr_sc_sp;
                const int32_t* pos_wqb_cq = use_dec_cqsp64
                    ? (d_c4_pos_sp_ + delta_sp_r)
                    : (d_positions_ + sp_ro);
                const Fp8WeightView& cq_wq_b = lw.attn_sharded_in_pack ? enc_cqsp64_layers_[static_cast<size_t>(layer_id)].wq_b : lw.wq_b;
                if (!raw_ready()) return false;
                const int wqb_n = ds41::prefill_cqsp64::kCqsp64OFlatAllDim;
                const bool p13d_wqb_cq_ok =
                    use_p13d_gemm(m_wqb_cq, M) &&
                    ((wqb_n & 127) == 0) && ((kQLoraRank & 63) == 0) && (kHeadDim == 512) &&
                    (cq_wq_b.cols == kQLoraRank) &&
                    ((ds41::dense_one::bits(cq_wq_b.weight) & 15u) == 0u) &&
                    (((reinterpret_cast<uintptr_t>(qr_sc_cq) | reinterpret_cast<uintptr_t>(cq_wq_b.scale)) & 1u) == 0u);
                rope_in_flash = p13d_wqb_cq_ok &&
                    dense_p::try_wq_b_no_rope(dense, qr_fp8_cq, qr_sc_cq, cq_wq_b.weight, cq_wq_b.scale, d_q_local_,
                                              m_wqb_cq, wqb_n, kQLoraRank, 0, stream_);
                if (rope_in_flash) {
                } else if (p13d_wqb_cq_ok) {
                    if (!check_cuda(ds41::prefill_attn_opt::launch_prefill_wq_b_rope_fused(
                            qr_fp8_cq, qr_sc_cq, cq_wq_b.weight, cq_wq_b.scale, d_q_local_,
                            pos_wqb_cq, freqs32, m_wqb_cq, wqb_n, kQLoraRank, 0, stream_),
                            "launch_prefill_wq_b_rope_fused (cq)", err_out)) {
                        return false;
                    }
                } else {
                    if (!check_cuda(launch_linear_fp8_prequant(qr_fp8_cq, qr_sc_cq, cq_wq_b, d_q_local_, true,
                                                               m_wqb_cq, wqb_n, kQLoraRank, 0, 0, stream_,
                                                               1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels),
                                    "run_attention_sublayer cq wq_b", err_out)) return false;
                    if (m_wqb_cq >= 129 && env_prefill_opt_enabled()) {
                        rt_prefill_rope_tail64_bf16_kernel<<<(m_wqb_cq + 7) / 8, dim3(32, 8), 0, stream_>>>(
                            d_q_local_, pos_wqb_cq, freqs32, m_wqb_cq, kNumHeads, kHeadDim, false);
                    } else {
                        rt_rope_tail64_bf16_kernel<<<dim3(kNumHeads / 8, m_wqb_cq), dim3(32, 8), 0, stream_>>>(
                            d_q_local_, pos_wqb_cq, freqs32, m_wqb_cq, kNumHeads, kHeadDim, false);
                    }
                }
            }
            tp2_trace_stage(PfStage::WqB, layer_id); // computing only: the wait for the KV exchange follows
            if (overlap_kv_ag) {
                if (!check_cuda(cudaStreamWaitEvent(stream_, pp_ev_kv_done_, 0), "sb cq kv_ag stream wait", err_out)) {
                    return false;
                }
                comm_kv_guard.armed = false;
            }
            if (use_dec_cqsp64) {
                const unsigned int ub_kv = static_cast<unsigned int>(
                    std::min<size_t>(96u, (static_cast<size_t>(M) * ds41::prefill_cqsp64::kKvWinMxfp8RowU4 + 255u) / 256u));
                ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                    ds41::prefill_cqsp64::rt_cyclic4_unpack_kv_mxfp8_kernel<decltype(w)::value><<<ub_kv, 256, 0, stream_>>>(
                        kv_mxfp8_c4_ag, kv_mxfp8_all, c4_trim_off, M, M_sp_stride);
                });
                if (M_q == 0) {
                    int win_commit_contig = (M > 1) ? 1 : 0;
                    if (win_commit_contig && M > kSwaWindow) {
                        const int s0 = h_slot_ids[0];
                        const int p0 = h_positions[0];
                        for (int i = 1; i < M; ++i) {
                            if (h_slot_ids[i] != s0 || h_positions[i] != p0 + i) {
                                win_commit_contig = 0;
                                break;
                            }
                        }
                    }
                    if (kv_pool_.staged_spec_active()) {
                        ds41::prefill_cqsp64::rt_kv_win_mxfp8_dequant_to_bf16_kernel<<<(M + 7) / 8, 256, 0, stream_>>>(
                            kv_mxfp8_all, d_kv_win_cur_, M);
                        rt_kv_win_stage_write_kernel<<<dim3(1, M), 64, 0, stream_>>>(
                            d_kv_win_cur_, kv_pool_.d_staged_win(), M, layer_id, ds41::staged_swa::kMaxStagedRows);
                    } else if (win_commit_contig && M > kSwaWindow && env_prefill_opt_enabled()) {
                        ds41::prefill_cqsp64::rt_prefill_kv_win_ring_commit_mxfp8_contig_kernel<<<dim3(1, kSwaWindow), 32, 0, stream_>>>(
                            kv_mxfp8_all, d_slot_ids_, d_positions_, kv_pool_.d_win_ring(),
                            M, layer_id, kv_pool_.num_layers());
                    } else {
                        ds41::prefill_cqsp64::rt_kv_win_mxfp8_dequant_to_bf16_kernel<<<(M + 7) / 8, 256, 0, stream_>>>(
                            kv_mxfp8_all, d_kv_win_cur_, M);
                        rt_kv_win_ring_commit_kernel<<<dim3((kHeadDim + 255) / 256, M), 256, 0, stream_>>>(
                            d_kv_win_cur_, d_slot_ids_, d_positions_, kv_pool_.d_win_ring(),
                            M, layer_id, kv_pool_.num_layers(), win_commit_contig);
                    }
                    if (op_prof_) prof_end(op_prof_->attn_qkv_ms);
                    return check_cuda(cudaGetLastError(), "run_attention_sublayer_c4_cqsp64_kv_only", err_out);
                }
            }
        } else {
            const size_t q_local_cap = static_cast<size_t>(cfg_.max_batch_tokens) * H_local * kHeadDim * sizeof(__nv_bfloat16);
            if (sp_cyclic4) {
                const size_t qkv_q_bytes_p15k = static_cast<size_t>(M_sp_stride) * ds41::prefill_p15k::kSpQkvAgMxfp8RowBytes;
                if (kQLoraRank == 1280 && kHeadDim == 512 && (static_cast<size_t>(sp_ranks()) * qkv_q_bytes_p15k <= q_local_cap)) {
                    // Cyclic-4 1,856 B MXFP8 QKV AllGather (-21.1% wire + deletes standalone pack kernel, 0-ULP!)
                    uint8_t* packed_all = reinterpret_cast<uint8_t*>(d_q_local_);
                    uint8_t* packed_q   = packed_all + static_cast<size_t>(R) * qkv_q_bytes_p15k;
                    if (M_sp > 0) {
                        if (!check_cuda(ds41::prefill_p15k::launch_p15k_kv_win_norm_rope_qkv_ag_pack(
                                kv_sp, lw.kv_norm.data, lw.kv_norm.dtype, d_c4_pos_sp_, freqs32,
                                qr_fp8_sp, qr_sc_sp, packed_q, M_sp, kRmsNormEps, stream_),
                                "launch_p15k_kv_win_norm_rope_qkv_ag_pack (c4)", err_out)) {
                            return false;
                        }
                    }
                    if (!run_sp_allgather_bytes(packed_q, packed_all, qkv_q_bytes_p15k, stream_, err_out)) {
                        return false;
                    }
                    if (!check_cuda(ds41::prefill_p15k::launch_p15k_c4_unpack_qkv_ag_mxfp8(
                            packed_all, d_act_fp8_, d_act_scale_, d_kv_win_cur_,
                            c4_trim_off, M, delta_q, M_sp_stride, stream_, sp_ranks()),
                            "launch_p15k_c4_unpack_qkv_ag_mxfp8", err_out)) {
                        return false;
                    }
                } else {
                    if (M_sp > 0) {
                        rt_kv_win_norm_rope_fp8qdq_kernel<<<M_sp, 256, 0, stream_>>>(
                            kv_sp, lw.kv_norm.data, lw.kv_norm.dtype, d_c4_pos_sp_, freqs32, M_sp, kRmsNormEps);
                        if (!check_cuda(cudaPeekAtLastError(), "rt_kv_win_norm_rope_fp8qdq_kernel (c4)", err_out)) {
                            return false;
                        }
                    }
                    if (!run_sp_allgather_bytes(qr_fp8_sp, d_act_fp8_, static_cast<size_t>(M_sp_stride) * kQLoraRank, stream_, err_out) ||
                        !run_sp_allgather_bytes(qr_sc_sp, d_act_scale_, static_cast<size_t>(M_sp_stride) * (kQLoraRank / 32), stream_, err_out) ||
                        !run_sp_allgather_bytes(kv_sp, d_kv_win_cur_, static_cast<size_t>(M_sp_stride) * kHeadDim * sizeof(__nv_bfloat16), stream_, err_out)) {
                        return false;
                    }
                }
            } else {
                const size_t qkv_q_bytes_p15k = static_cast<size_t>(M_sp_stride) * ds41::prefill_p15k::kSpQkvAgMxfp8RowBytes;
                if (kQLoraRank == 1280 && kHeadDim == 512 && (4u * qkv_q_bytes_p15k <= q_local_cap)) {
                    uint8_t* packed_all = reinterpret_cast<uint8_t*>(d_q_local_);
                    uint8_t* packed_q   = packed_all + static_cast<size_t>(R) * qkv_q_bytes_p15k;
                    if (M_sp > 0) {
                        if (!check_cuda(ds41::prefill_p15k::launch_p15k_kv_win_norm_rope_qkv_ag_pack(
                                kv_sp, lw.kv_norm.data, lw.kv_norm.dtype, d_positions_ + sp_ro, freqs32,
                                qr_fp8_sp, qr_sc_sp, packed_q, M_sp, kRmsNormEps, stream_),
                                "launch_p15k_kv_win_norm_rope_qkv_ag_pack (sp)", err_out)) {
                            return false;
                        }
                    }
                    if (!run_sp_allgather_bytes(packed_q, packed_all, qkv_q_bytes_p15k, stream_, err_out)) {
                        return false;
                    }
                    if (!check_cuda(ds41::prefill_p15k::launch_p15k_sp_unpack_qkv_ag_mxfp8(
                            packed_all, d_act_fp8_, d_act_scale_, d_kv_win_cur_, M, M_sp_stride, R, stream_),
                            "launch_p15k_sp_unpack_qkv_ag_mxfp8", err_out)) {
                        return false;
                    }
                } else {
                    if (M_sp > 0) {
                        rt_kv_win_norm_rope_fp8qdq_kernel<<<M_sp, 256, 0, stream_>>>(
                            kv_sp, lw.kv_norm.data, lw.kv_norm.dtype, d_positions_ + sp_ro, freqs32, M_sp, kRmsNormEps);
                        if (!check_cuda(cudaPeekAtLastError(), "rt_kv_win_norm_rope_fp8qdq_kernel (sp)", err_out)) {
                            return false;
                        }
                    }
                    if (!run_sp_allgather_bytes(qr_fp8_sp, d_act_fp8_, static_cast<size_t>(M_sp_stride) * kQLoraRank, stream_, err_out) ||
                        !run_sp_allgather_bytes(qr_sc_sp, d_act_scale_, static_cast<size_t>(M_sp_stride) * (kQLoraRank / 32), stream_, err_out) ||
                        !run_sp_allgather_bytes(kv_sp, d_kv_win_cur_, static_cast<size_t>(M_sp_stride) * kHeadDim * sizeof(__nv_bfloat16), stream_, err_out)) {
                        return false;
                    }
                }
            }

            if (sp_cyclic4 && M_q == 0) {
                int win_commit_contig = (M > 1) ? 1 : 0;
                if (win_commit_contig && M > kSwaWindow) {
                    const int s0 = h_slot_ids[0];
                    const int p0 = h_positions[0];
                    for (int i = 1; i < M; ++i) {
                        if (h_slot_ids[i] != s0 || h_positions[i] != p0 + i) {
                            win_commit_contig = 0;
                            break;
                        }
                    }
                }
                if (kv_pool_.staged_spec_active()) {
                    rt_kv_win_stage_write_kernel<<<dim3(1, M), 64, 0, stream_>>>(
                        d_kv_win_cur_, kv_pool_.d_staged_win(), M, layer_id, ds41::staged_swa::kMaxStagedRows);
                } else if (win_commit_contig && M > kSwaWindow && env_prefill_opt_enabled()) {
                    rt_prefill_kv_win_ring_commit_contig_kernel<<<dim3(1, kSwaWindow), 64, 0, stream_>>>(
                        d_kv_win_cur_, d_slot_ids_, d_positions_, kv_pool_.d_win_ring(),
                        M, layer_id, kv_pool_.num_layers());
                } else {
                    rt_kv_win_ring_commit_kernel<<<dim3((kHeadDim + 255) / 256, M), 256, 0, stream_>>>(
                        d_kv_win_cur_, d_slot_ids_, d_positions_, kv_pool_.d_win_ring(),
                        M, layer_id, kv_pool_.num_layers(), win_commit_contig);
                }
                if (op_prof_) prof_end(op_prof_->attn_qkv_ms);
                return check_cuda(cudaGetLastError(), "run_attention_sublayer_c4_kv_only", err_out);
            }

            const int wqb_m = sp_cyclic4 ? M_q : M;
            const int32_t* wqb_pos = sp_cyclic4 ? d_pos_q : d_positions_;
            const int wqb_row_off = tp_shard.wq_b_off(lw.attn_sharded_in_pack);
            if (!raw_ready()) return false;
            const bool p13d_wqb_sp_ok =
                use_p13d_gemm(wqb_m, M) &&
                (((H_local * kHeadDim) & 127) == 0) && ((kQLoraRank & 63) == 0) && (kHeadDim == 512) &&
                (lw.wq_b.cols == kQLoraRank) && ((wqb_row_off & 31) == 0) &&
                ((ds41::dense_one::bits(lw.wq_b.weight) & 15u) == 0u) &&
                (((reinterpret_cast<uintptr_t>(d_act_scale_) | reinterpret_cast<uintptr_t>(lw.wq_b.scale)) & 1u) == 0u);
            rope_in_flash = p13d_wqb_sp_ok &&
                dense_p::try_wq_b_no_rope(dense, d_act_fp8_, d_act_scale_, lw.wq_b.weight, lw.wq_b.scale, d_q_local_,
                                          wqb_m, H_local * kHeadDim, kQLoraRank, wqb_row_off, stream_);
            if (rope_in_flash) {
            } else if (p13d_wqb_sp_ok) {
                if (!check_cuda(ds41::prefill_attn_opt::launch_prefill_wq_b_rope_fused(
                        d_act_fp8_, d_act_scale_, lw.wq_b.weight, lw.wq_b.scale, d_q_local_,
                        wqb_pos, freqs32, wqb_m, H_local * kHeadDim, kQLoraRank, wqb_row_off, stream_),
                        "launch_prefill_wq_b_rope_fused (sp)", err_out)) {
                    return false;
                }
            } else {
                if (!check_cuda(launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wq_b, d_q_local_, true,
                                                           wqb_m, H_local * kHeadDim, kQLoraRank, wqb_row_off, 0, stream_,
                                                           1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels),
                                "run_attention_sublayer sp wq_b", err_out)) return false;
                if (wqb_m >= 129 && env_prefill_opt_enabled()) {
                    rt_prefill_rope_tail64_bf16_kernel<<<(wqb_m + 7) / 8, dim3(32, 8), 0, stream_>>>(
                        d_q_local_, wqb_pos, freqs32, wqb_m, H_local, kHeadDim, false);
                } else {
                    const int h_per_cta = std::min(8, H_local);
                    rt_rope_tail64_bf16_kernel<<<dim3((H_local + h_per_cta - 1) / h_per_cta, wqb_m), dim3(32, h_per_cta), 0, stream_>>>(
                        d_q_local_, wqb_pos, freqs32, wqb_m, H_local, kHeadDim, false);
                }
            }
        }
    } else {
        if (!x_act_fp8_ready) {
            launch_act_quant_mxfp8(d_x_in, d_act_fp8_, d_act_scale_, M, kHiddenSize, stream_);
        }
        // Every fused kernel below takes any number of 32- or 64-row tiles.
        const bool qkv192 = m192_on(ds41::m192_fast::kQkv, M, force_prefill_kernels, sp_active);
        const int fused_max_m = ds41::m192_fast::max_m(qkv192);
        const bool use_shard_qkv =
            (!force_prefill_kernels) && (M_q == M) &&
            d_sharded_ag_tx_ != nullptr && d_sharded_ag_buf_ != nullptr && M <= sharded_max_m_ &&
            ds41::sharded::should_shard_qkv(
                W, M, kQLoraRank, kHeadDim, static_cast<bool>(comm_.allgather_bf16),
                comm_.ring_decode_ag_enabled, /*sp_active=*/false, qkv192);
        const bool fuse_qkv_a =
            (!use_shard_qkv) && (!force_prefill_kernels) && (M_q == M) && (M >= 1 && M <= fused_max_m) && env_tc_decode_gemv() &&
            ((kQLoraRank & 31) == 0) && ((kHeadDim & 31) == 0) && ((kHiddenSize & 31) == 0) &&
            (lw.wq_a.cols == kHiddenSize) && (lw.wkv.cols == kHiddenSize) &&
            ((ds41::dense_one::bits(lw.wq_a.weight) & 15u) == 0u) &&
            ((ds41::dense_one::bits(lw.wkv.weight) & 15u) == 0u);
        if (use_shard_qkv) {
            q_path |= p38a::Sharded;
            const auto qkv = ds41::sharded::qkv_shard(R, W); // 320 + 128 rows on each of four ranks
            const int qr_local = qkv.q.rows;
            const int kv_local = qkv.kv.rows;
            const size_t elems_per_rank = static_cast<size_t>(M) * static_cast<size_t>(qkv.slot());
            const bool p12_shard_qkv_ok =
                env_decode_fused() && env_tc_decode_gemv() && (M >= 1 && M <= fused_max_m) &&
                ((qr_local & 7) == 0) && ((kv_local & 7) == 0) && ((kHiddenSize & 31) == 0) &&
                (lw.wq_a.cols == kHiddenSize) && (lw.wkv.cols == kHiddenSize) &&
                ((ds41::dense_one::bits(lw.wq_a.weight) & 15u) == 0u) &&
                ((ds41::dense_one::bits(lw.wkv.weight) & 15u) == 0u);
            const bool p12_qkv_post_norms_ok =
                env_decode_fused() && lw.q_norm.dtype == ds41::pack::DTYPE_BF16;
            const bool use_direct_mr_qkv =
                p12_shard_qkv_ok && tp_policy_.direct_mr &&
                comm_.decode_direct_mr_enabled && ds41::decode_moe_lpt::decode_direct_mr_enabled() &&
                (comm_.direct_mr_ring_ctrl_dev != nullptr) &&
                (comm_.direct_mr_ring_dev_state != nullptr) &&
                (d_wormhole_wave_sync_ != nullptr) &&
                (p12_qkv_post_norms_ok ? static_cast<bool>(comm_.direct_mr_wait_allgather_bf16)
                                       : static_cast<bool>(comm_.direct_mr_finish_allgather_bf16)) &&
                (elems_per_rank * sizeof(uint16_t) <= ds41::comm::kRingSlotRxBytes);
            // DS41_TP3_QTAIL_HEADS: rank 2 computes this many of the last heads of ranks 0 and 1.
            const int qtail_heads = use_direct_mr_qkv && p12_qkv_post_norms_ok && !sp_active ? tp3_qtail_.heads(M) : 0;
            if (use_direct_mr_qkv) {
                q_path |= p38a::Direct;
                auto* dmr_ctrl = static_cast<ds41::comm::GpuDirectRingControl*>(comm_.direct_mr_ring_ctrl_dev);
                auto* dmr_ds   = static_cast<ds41::comm::GpuRingDevState*>(comm_.direct_mr_ring_dev_state);
                auto* dmr_sync = static_cast<ds41::wormhole::WormholeSharedWaveSync*>(d_wormhole_wave_sync_);
                namespace msh = ds41::mhc_sharded;
                const size_t shard_total_elems = msh::shard_slot_elems(W, M, elems_per_rank);
                const int shard_ctas = msh::shard_ctas(W, R);
                const bool take_mhc_shard =
                    p12_qkv_post_norms_ok && mhc_shard_req_.armed &&
                    (mhc_shard_req_.layer == layer_id) && (mhc_shard_req_.rows == M) &&
                    (mhc_shard_req_.h4 != nullptr) && (mhc_shard_req_.hc_fn != nullptr) &&
                    (mhc_shard_req_.task != nullptr) &&
                    (s_mhc_ != nullptr) && (ev_mhc_fork_ != nullptr) && (ev_mhc_shard_tx_done_ != nullptr) &&
                    (d_mhc_split_scratch_ != nullptr) && (d_mhc_shard_grp_ctr_ != nullptr) &&
                    (d_mhc_shard_seq_ != nullptr) &&
                    (shard_total_elems * sizeof(uint16_t) <= ds41::comm::kRingSlotRxBytes);
                const size_t ag_elems_per_rank = take_mhc_shard ? shard_total_elems : elems_per_rank;
                const uint32_t qkv_flags = comm_.direct_mr_ring_flags |
                    p38a::preload_hint(M, p12_qkv_post_norms_ok, ds41::decode_fused::decode_pdl_enabled(M));
                ds41::decode_fused::QkvDirectMrSink qkv_dmr_sink{};
                qkv_dmr_sink.ring_ctrl = dmr_ctrl;
                qkv_dmr_sink.ring_ds   = dmr_ds;
                qkv_dmr_sink.wave_sync = dmr_sync;
                qkv_dmr_sink.flags     = qkv_flags;
                if (W != kWorldSize) qkv_dmr_sink.elem_count_override = static_cast<uint64_t>(elems_per_rank);
                if (take_mhc_shard) {
                    if (!check_cuda(cudaEventRecord(ev_mhc_fork_, stream_),
                                    "DS41_MHC_SHARDED attn fork record", err_out) ||
                        !check_cuda(cudaStreamWaitEvent(s_mhc_, ev_mhc_fork_, 0),
                                    "DS41_MHC_SHARDED attn fork wait", err_out)) {
                        return false;
                    }
                    // Fork is live on s_mhc_: arm cleanup before launching shard work
                    // or recording ev_mhc_shard_tx_done_ so any error still joins s_mhc_.
                    mhc_attn_tx_forked_ = true;
                    const uint32_t qkv_ctas = static_cast<uint32_t>((qr_local + kv_local + 7) / 8);
                    const uint32_t total_wave_ctas = qkv_ctas + static_cast<uint32_t>(shard_ctas);
                    const size_t byte_off = mhc_shard_payload_byte_off(M, qr_local + kv_local);
                    qkv_dmr_sink.extra_ctas          = static_cast<uint32_t>(shard_ctas);
                    qkv_dmr_sink.elem_count_override = static_cast<uint64_t>(ag_elems_per_rank);
                    qkv_dmr_sink.seq_out             = d_mhc_shard_seq_;
                    if (!check_cuda(cudaPeekAtLastError(), "DS41_MHC_SHARDED pre-shard pending error", err_out)) {
                        return false;
                    }
                    launch_mhc_shard_tx(
                        W, R, mhc_shard_req_.h4, mhc_shard_req_.hc_fn,
                        d_mhc_split_scratch_, d_mhc_shard_grp_ctr_,
                        M, kHiddenSize,
                        dmr_ctrl, dmr_ds, dmr_sync, byte_off,
                        total_wave_ctas, static_cast<uint64_t>(ag_elems_per_rank), qkv_flags,
                        d_mhc_shard_seq_, s_mhc_);
                    if (!check_cuda(cudaGetLastError(), "launch_mhc_shard_tx", err_out)) {
                        if (comm_.poison_ring) comm_.poison_ring();
                        mhc_recovery_fatal_ = true;
                        return false;
                    }
                    // 30 shard CTAs are now queued against the shared 86-CTA Direct-MR wave
                    // arrival counter (`dmr_sync`). Any failure before the remaining 56 QKV CTAs
                    // are launched leaves the wave incomplete and non-resetting: poison ring and
                    // latch sticky fatal recovery state.
                    if (!check_cuda(cudaEventRecord(ev_mhc_shard_tx_done_, s_mhc_),
                                    "DS41_MHC_SHARDED attn tx done record", err_out)) {
                        if (comm_.poison_ring) comm_.poison_ring();
                        mhc_recovery_fatal_ = true;
                        return false;
                    }
                    mhc_shard_req_.taken = true;
                }
                if (!check_cuda(ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
                        d_act_fp8_, d_act_scale_,
                        lw.wq_a.weight, lw.wq_a.scale, lw.wkv.weight, lw.wkv.scale,
                        d_sharded_ag_tx_, M, qr_local, kv_local, kHiddenSize,
                        qkv.q.first, qkv.kv.first, stream_, -1, qkv_dmr_sink),
                        "launch_fused_qkv_shard_mxfp8_p12", err_out)) {
                    if (take_mhc_shard) {
                        if (comm_.poison_ring) comm_.poison_ring();
                        mhc_recovery_fatal_ = true;
                    }
                    return false;
                }
                if (take_mhc_shard) {
                    // Ensure all 86 wave CTAs (56 QKV + 30 mHC) have finished so
                    // ds->gpu_seq_counter and *d_mhc_shard_seq_ are updated before AG wait.
                    if (!check_cuda(cudaStreamWaitEvent(stream_, ev_mhc_shard_tx_done_, 0),
                                    "DS41_MHC_SHARDED attn tx done wait", err_out)) {
                        return false;
                    }
                    mhc_attn_tx_forked_ = false;
                }
                mark(p38a::QReady);
                if (p12_qkv_post_norms_ok) {
                    // DS41_L2PF_WINDOWS bit 1 (W2): the AG wait kernel's spare warps prefetch this
                    // layer's wq_b slice (Z2B blob if active, else raw FP8) until the gather lands.
                    const void* ag_pf_ptr = nullptr;
                    size_t      ag_pf_bytes = 0u;
                    const bool ag_wqb_pf = l2pf_windows::ag_wqb(M) && env_ring_wait_l2pf();
                    if (ag_wqb_pf) {
                        const int wqb_off_pf = tp_shard.wq_b_off(lw.attn_sharded_in_pack);
                        const void* zp = nullptr;
                        size_t      zb = 0u;
                        if (qtail_heads > 0) {
                            size_t unit = 0u;
                            const auto slice = wq_b_slice_span(layer_id, lw, M, unit);
                            const auto sp = l2pf_windows::span_head(slice, unit, l2pf_windows::kSpanCapBytes);
                            ag_pf_ptr   = sp.ptr;
                            ag_pf_bytes = sp.bytes;
                        } else if (z2b_bridge_ && z2b_bridge_->wq_b_prefetch_span(
                                layer_id, M, H_local * kHeadDim, kQLoraRank, wqb_off_pf, zp, zb)) {
                            ag_pf_ptr   = zp;
                            ag_pf_bytes = std::min<size_t>(zb, l2pf_windows::kSpanCapBytes);
                        } else if (lw.wq_b.valid() && !lw.wq_b.packed_only && lw.wq_b.cols == kQLoraRank) {
                            const auto sp = l2pf_windows::wq_b_raw_span(
                                lw.wq_b.weight, lw.wq_b.rows, lw.wq_b.cols, wqb_off_pf, H_local * kHeadDim);
                            ag_pf_ptr   = sp.ptr;
                            ag_pf_bytes = sp.bytes;
                        }
                    }
                    // A/B: prime only the actual Z2B blob while AG is in flight.
                    // A bounded async hint leaves the wait/credit protocol unchanged.
                    // (Superseded by W2 above when DS41_L2PF_WINDOWS bit 1 is set.)
                    if (!ag_wqb_pf && p38a::split_prefetch(M) && z2b_bridge_ && env_ring_wait_l2pf()) {
                        const void* ptr = nullptr;
                        size_t bytes = 0;
                        const int off = tp_shard.wq_b_off(lw.attn_sharded_in_pack);
                        if (z2b_bridge_->wq_b_prefetch_span(layer_id, M, H_local * kHeadDim,
                                                          kQLoraRank, off, ptr, bytes)) {
                            auto plan = p20bd::plan_attn_window_l2pf_spans(
                                ptr, bytes, true, nullptr, 0, false, 2u << 20);
                            p20bd::cuda::launch_attn_window_l2pf(plan, 1, 0, stream_, true);
                        }
                    }
                    if (!comm_.direct_mr_wait_allgather_bf16(ag_elems_per_rank, stream_, ag_pf_ptr, ag_pf_bytes)) {
                        if (err_out) *err_out = "TP4 Pass 17D-C Direct-MR QKV AG wait failed";
                        return false;
                    }
                    if (take_mhc_shard) {
                        // All 4 ranks' 288 B/row partials are in TX/RX: fork the 1-CTA
                        // RX+Sinkhorn on s_mhc_ so it finishes under q_norms + wq_b,
                        // completely before attn_kv_idx_flash and W3 L2PF begin.
                        const bool forked_rx = mhc_shard_req_.task->fork_now(stream_);
                        mhc_core_fork_task_ = nullptr;
                        if (!check_cuda(mhc_side_err_,
                                        mhc_side_err_what_ ? mhc_side_err_what_ : "DS41_MHC_SHARDED attn rx fork",
                                        err_out)) {
                            return false;
                        }
                        if (!forked_rx) {
                            if (err_out) *err_out = "DS41_MHC_SHARDED attn rx fork failed";
                            return false;
                        }
                    }
                    q_path |= p38a::AgWait;
                    if (!check_cuda(ds41::decode_fused::launch_fused_qkv_post_norms_p12(
                            /*ag_buf=*/nullptr, d_qr_, d_kv_win_cur_,
                            lw.q_norm.data, lw.q_norm.dtype, lw.kv_norm.data, lw.kv_norm.dtype,
                            d_positions_, freqs32, d_act_fp8_, d_act_scale_, M, kRmsNormEps, stream_,
                            -1, dmr_ctrl, dmr_ds, ds41::decode_fused::dense_load_mode(),
                            ds41::m32_fast::mask(), W), "launch_fused_qkv_post_norms_p12 (dmr)", err_out)) {
                        return false;
                    }
                } else {
                    if (!comm_.direct_mr_finish_allgather_bf16(d_sharded_ag_buf_, elems_per_rank, stream_)) {
                        if (err_out) *err_out = "TP4 Pass 17D-C Direct-MR QKV AG finish failed";
                        return false;
                    }
                    mark(p38a::QDone);
                    if (!check_cuda(ds41::sharded::launch_unpack_qkv_shards_bf16(
                            d_sharded_ag_buf_, d_qr_, d_kv_win_cur_, M, kQLoraRank, kHeadDim, W, stream_),
                            "launch_unpack_qkv_shards_bf16", err_out)) return false;
                    rt_kv_win_norm_rope_fp8qdq_kernel<<<M, 256, 0, stream_>>>(
                        d_kv_win_cur_, lw.kv_norm.data, lw.kv_norm.dtype, d_positions_, freqs32, M, kRmsNormEps);
                    rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<M, 256, 0, stream_>>>(
                        d_qr_, lw.q_norm.data, lw.q_norm.dtype, d_act_fp8_, d_act_scale_, M, kQLoraRank, kRmsNormEps);
                }
            } else {
                if (p12_shard_qkv_ok) {
                    if (!check_cuda(ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
                            d_act_fp8_, d_act_scale_,
                            lw.wq_a.weight, lw.wq_a.scale, lw.wkv.weight, lw.wkv.scale,
                            d_sharded_ag_tx_, M, qr_local, kv_local, kHiddenSize,
                            qkv.q.first, qkv.kv.first, stream_), "launch_fused_qkv_shard_mxfp8_p12", err_out)) {
                        return false;
                    }
                } else {
                    const bool fused_ok = env_tc_decode_gemv() &&
                        ds41::sharded::launch_fused_qkv_shard_mxfp8(
                            d_act_fp8_, d_act_scale_,
                            lw.wq_a.weight, lw.wq_a.scale, lw.wkv.weight, lw.wkv.scale,
                            d_sharded_ag_tx_, M, qr_local, kv_local, kHiddenSize,
                            qkv.q.first, qkv.kv.first, stream_);
                    if (!fused_ok) {
                        __nv_bfloat16* d_qr_tx = d_sharded_ag_tx_;
                        __nv_bfloat16* d_kv_tx = d_sharded_ag_tx_ + static_cast<size_t>(M) * static_cast<size_t>(qr_local);
                        if (!check_cuda(launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wq_a, d_qr_tx, true,
                                                   M, qr_local, kHiddenSize, qkv.q.first, 0, stream_),
                                "run_attention_sublayer shard wq_a", err_out)) return false;
                        if (!check_cuda(launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wkv, d_kv_tx, true,
                                                   M, kv_local, kHiddenSize, qkv.kv.first, 0, stream_),
                                "run_attention_sublayer shard wkv", err_out)) return false;
                    }
                }
                if (!check_cuda(cudaPeekAtLastError(), "run_attention_sublayer fused QKV shard", err_out)) return false;
                mark(p38a::QReady);
                if (!run_allgather_bf16(d_sharded_ag_tx_, d_sharded_ag_buf_, elems_per_rank, stream_, err_out)) {
                    return false;
                }
                mark(p38a::QDone);
                if (p12_qkv_post_norms_ok) {
                    if (!check_cuda(ds41::decode_fused::launch_fused_qkv_post_norms_p12(
                            d_sharded_ag_buf_, d_qr_, d_kv_win_cur_,
                            lw.q_norm.data, lw.q_norm.dtype, lw.kv_norm.data, lw.kv_norm.dtype,
                            d_positions_, freqs32, d_act_fp8_, d_act_scale_, M, kRmsNormEps, stream_,
                            -1, nullptr, nullptr, ds41::decode_fused::dense_load_mode(),
                            ds41::m32_fast::mask(), W),
                            "launch_fused_qkv_post_norms_p12 (shard)", err_out)) {
                        return false;
                    }
                } else {
                    if (!check_cuda(ds41::sharded::launch_unpack_qkv_shards_bf16(
                            d_sharded_ag_buf_, d_qr_, d_kv_win_cur_, M, kQLoraRank, kHeadDim, W, stream_),
                            "launch_unpack_qkv_shards_bf16", err_out)) return false;
                    rt_kv_win_norm_rope_fp8qdq_kernel<<<M, 256, 0, stream_>>>(
                        d_kv_win_cur_, lw.kv_norm.data, lw.kv_norm.dtype, d_positions_, freqs32, M, kRmsNormEps);
                    rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<M, 256, 0, stream_>>>(
                        d_qr_, lw.q_norm.data, lw.q_norm.dtype, d_act_fp8_, d_act_scale_, M, kQLoraRank, kRmsNormEps);
                }
            }
            if (detail && (q_path & p38a::AgWait)) {
                p38a::qkv_norm_done_kernel<<<1, 1, 0, stream_>>>(
                    d_stage_stamps_ + p38a::offset(layer_id, p38a::QReady),
                    static_cast<const comm::GpuRingDevState*>(comm_.direct_mr_ring_dev_state));
            } else mark(p38a::QNorm);
            const int wqb_row_off = tp_shard.wq_b_off(lw.attn_sharded_in_pack);
            const bool p12_wqb_ok =
                env_decode_fused() && env_tc_decode_gemv() && (M >= 1 && M <= fused_max_m) &&
                (((H_local * kHeadDim) & 31) == 0) && (lw.wq_b.cols == kQLoraRank) &&
                ((ds41::dense_one::bits(lw.wq_b.weight) & 15u) == 0u);
            if (qtail_heads > 0) {
                // Always the raw weights: a Z2B copy holds only the rows of its own rank.
                if (!check_cuda(ds41::tp3_qtail::launch_wq_b_rope(
                        R, qtail_heads, static_cast<ds41::comm::GpuDirectRingControl*>(comm_.direct_mr_ring_ctrl_dev),
                        static_cast<ds41::comm::GpuRingDevState*>(comm_.direct_mr_ring_dev_state), comm_.direct_mr_ring_flags,
                        d_act_fp8_, d_act_scale_, lw.wq_b.weight, lw.wq_b.scale, d_q_local_, d_qtail_stage_,
                        M, d_positions_, freqs32, stream_), "DS41_TP3_QTAIL_HEADS wq_b", err_out)) {
                    if (comm_.poison_ring) comm_.poison_ring(); // the others may wait for this op
                    return false;
                }
            } else if (p12_wqb_ok) {
                if (!sp_active && !force_prefill_kernels && M <= 48 && z2b_bridge_ &&
                    z2b_bridge_->try_launch_wq_b_rope(
                        layer_id, d_act_fp8_, d_act_scale_, d_q_local_,
                        M, H_local * kHeadDim, kQLoraRank, wqb_row_off,
                        d_positions_, freqs32,
                        ds41::decode_fused::decode_pdl_enabled(M),
                        ds41::decode_fused::decode_tide_enabled(), stream_)) {
                    q_path |= p38a::Z2bQ;
                    // 0-ULP Z2B-MXFP8 + TIDE smA wq_b+RoPE (M = 1..48)
                } else {
                    if (!raw_ready()) return false;
                    if (!check_cuda(ds41::decode_fused::launch_wq_b_rope_p12(
                            d_act_fp8_, d_act_scale_, lw.wq_b.weight, lw.wq_b.scale, d_q_local_,
                            M, H_local * kHeadDim, kQLoraRank, wqb_row_off, d_positions_, freqs32, stream_),
                            "launch_wq_b_rope_p12", err_out)) {
                        return false;
                    }
                }
            } else {
                if (!raw_ready()) return false;
                if (!check_cuda(launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wq_b, d_q_local_, true,
                                                           M, H_local * kHeadDim, kQLoraRank, wqb_row_off, 0, stream_),
                                "run_attention_sublayer decode wq_b", err_out)) return false;
                const int h_per_cta = std::min(8, H_local);
                rt_rope_tail64_bf16_kernel<<<dim3((H_local + h_per_cta - 1) / h_per_cta, M), dim3(32, h_per_cta), 0, stream_>>>(
                    d_q_local_, d_positions_, freqs32, M, H_local, kHeadDim, false);
            }
        } else if (fuse_qkv_a) {
            // Pass 7A-v2: Single fused 2-stage cp.async launch for wq_a (1280) + wkv (512) = 1792 rows!
            if (M <= 16) {
                dim3 grid((kQLoraRank + kHeadDim + 15) / 16, 1, 1);
                rt_linear_mxfp8_tc_decode_kernel<true, 1, 2, 8, 1, false, true><<<grid, 64, 0, stream_>>>(
                    d_act_fp8_, d_act_scale_, lw.wq_a.weight, lw.wq_a.scale, d_qr_,
                    M, kQLoraRank, kHiddenSize, 0, 0, kHiddenSize,
                    kHiddenSize, 0, kQLoraRank, 0, 0,
                    nullptr, nullptr, lw.wkv.weight, lw.wkv.scale, d_kv_win_cur_, kHeadDim);
            } else if (M <= 32) {
                dim3 grid((kQLoraRank + kHeadDim + 15) / 16, 1, 1);
                rt_linear_mxfp8_tc_decode_kernel<true, 2, 2, 8, 1, false, true><<<grid, 128, 0, stream_>>>(
                    d_act_fp8_, d_act_scale_, lw.wq_a.weight, lw.wq_a.scale, d_qr_,
                    M, kQLoraRank, kHiddenSize, 0, 0, kHiddenSize,
                    kHiddenSize, 0, kQLoraRank, 0, 0,
                    nullptr, nullptr, lw.wkv.weight, lw.wkv.scale, d_kv_win_cur_, kHeadDim);
            } else if (M <= 64) {
                dim3 grid((kQLoraRank + kHeadDim + 31) / 32, 1, 1);
                rt_linear_mxfp8_tc_decode_kernel<true, 4, 4, 4, 1, false, true><<<grid, 512, 0, stream_>>>(
                    d_act_fp8_, d_act_scale_, lw.wq_a.weight, lw.wq_a.scale, d_qr_,
                    M, kQLoraRank, kHiddenSize, 0, 0, kHiddenSize,
                    kHiddenSize, 0, kQLoraRank, 0, 0,
                    nullptr, nullptr, lw.wkv.weight, lw.wkv.scale, d_kv_win_cur_, kHeadDim);
            } else if (M <= 96) {
                dim3 grid((kQLoraRank + kHeadDim + 31) / 32, 1, 1);
                rt_linear_mxfp8_tc_decode_kernel<true, 6, 2, 4, 2, false, true><<<grid, 384, 0, stream_>>>(
                    d_act_fp8_, d_act_scale_, lw.wq_a.weight, lw.wq_a.scale, d_qr_,
                    M, kQLoraRank, kHiddenSize, 0, 0, kHiddenSize,
                    kHiddenSize, 0, kQLoraRank, 0, 0,
                    nullptr, nullptr, lw.wkv.weight, lw.wkv.scale, d_kv_win_cur_, kHeadDim);
            } else {
                dim3 grid((kQLoraRank + kHeadDim + 31) / 32, (M + 63) / 64, 1);
                rt_linear_mxfp8_tc_decode_kernel<true, 4, 4, 4, 1, false, true><<<grid, 512, 0, stream_>>>(
                    d_act_fp8_, d_act_scale_, lw.wq_a.weight, lw.wq_a.scale, d_qr_,
                    M, kQLoraRank, kHiddenSize, 0, 0, kHiddenSize,
                    kHiddenSize, 0, kQLoraRank, 0, 0,
                    nullptr, nullptr, lw.wkv.weight, lw.wkv.scale, d_kv_win_cur_, kHeadDim);
            }
            if (!check_cuda(cudaPeekAtLastError(), "run_attention_sublayer fused QKV", err_out)) return false;
            mark(p38a::QReady);
            if (env_decode_fused() && lw.q_norm.dtype == ds41::pack::DTYPE_BF16) {
                if (!check_cuda(ds41::decode_fused::launch_fused_qkv_post_norms_p12(
                        nullptr, d_qr_, d_kv_win_cur_,
                        lw.q_norm.data, lw.q_norm.dtype, lw.kv_norm.data, lw.kv_norm.dtype,
                        d_positions_, freqs32, d_act_fp8_, d_act_scale_, M, kRmsNormEps, stream_),
                        "launch_fused_qkv_post_norms_p12 (unsharded)", err_out)) {
                    return false;
                }
            } else {
                rt_kv_win_norm_rope_fp8qdq_kernel<<<M, 256, 0, stream_>>>(
                    d_kv_win_cur_, lw.kv_norm.data, lw.kv_norm.dtype, d_positions_, freqs32, M, kRmsNormEps);
                rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<M, 256, 0, stream_>>>(
                    d_qr_, lw.q_norm.data, lw.q_norm.dtype, d_act_fp8_, d_act_scale_, M, kQLoraRank, kRmsNormEps);
            }
            mark(p38a::QNorm);
            const int wqb_row_off = tp_shard.wq_b_off(lw.attn_sharded_in_pack);
            const bool p12_wqb_ok =
                env_decode_fused() && env_tc_decode_gemv() && (M >= 1 && M <= fused_max_m) &&
                (((H_local * kHeadDim) & 31) == 0) && (lw.wq_b.cols == kQLoraRank) &&
                ((ds41::dense_one::bits(lw.wq_b.weight) & 15u) == 0u);
            if (p12_wqb_ok) {
                if (!sp_active && !force_prefill_kernels && M <= 48 && z2b_bridge_ &&
                    z2b_bridge_->try_launch_wq_b_rope(
                        layer_id, d_act_fp8_, d_act_scale_, d_q_local_,
                        M, H_local * kHeadDim, kQLoraRank, wqb_row_off,
                        d_positions_, freqs32,
                        ds41::decode_fused::decode_pdl_enabled(M),
                        ds41::decode_fused::decode_tide_enabled(), stream_)) {
                    q_path |= p38a::Z2bQ;
                    // 0-ULP Z2B-MXFP8 + TIDE smA wq_b+RoPE (M = 1..48)
                } else {
                    if (!raw_ready()) return false;
                    if (!check_cuda(ds41::decode_fused::launch_wq_b_rope_p12(
                            d_act_fp8_, d_act_scale_, lw.wq_b.weight, lw.wq_b.scale, d_q_local_,
                            M, H_local * kHeadDim, kQLoraRank, wqb_row_off, d_positions_, freqs32, stream_),
                            "launch_wq_b_rope_p12", err_out)) {
                        return false;
                    }
                }
            } else {
                if (!raw_ready()) return false;
                if (!check_cuda(launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wq_b, d_q_local_, true,
                                                           M, H_local * kHeadDim, kQLoraRank, wqb_row_off, 0, stream_),
                                "run_attention_sublayer decode wq_b", err_out)) return false;
                const int h_per_cta = std::min(8, H_local);
                rt_rope_tail64_bf16_kernel<<<dim3((H_local + h_per_cta - 1) / h_per_cta, M), dim3(32, h_per_cta), 0, stream_>>>(
                    d_q_local_, d_positions_, freqs32, M, H_local, kHeadDim, false);
            }
        } else {
        const bool p13d_qkv_nonsp_ok =
            (M_q == M) && use_p13d_gemm(M, M) &&
            ((kQLoraRank & 127) == 0) && ((kHeadDim & 127) == 0) && ((kHiddenSize & 63) == 0) &&
            (lw.wq_a.cols == kHiddenSize) && (lw.wkv.cols == kHiddenSize) &&
            (((ds41::dense_one::bits(lw.wq_a.weight) | ds41::dense_one::bits(lw.wkv.weight)) & 15u) == 0u) &&
            (((reinterpret_cast<uintptr_t>(d_act_scale_) | reinterpret_cast<uintptr_t>(lw.wq_a.scale) |
               reinterpret_cast<uintptr_t>(lw.wkv.scale)) & 1u) == 0u);
        if (p13d_qkv_nonsp_ok) {
            if (dense_p::try_wq_a_wkv(
                    dense, d_act_fp8_, d_act_scale_, lw.wq_a.weight, lw.wq_a.scale, d_qr_, kQLoraRank,
                    lw.wkv.weight, lw.wkv.scale, d_kv_win_cur_, kHeadDim, M, kHiddenSize, stream_)) {
            } else if (!check_cuda(ds41::prefill_attn_opt::launch_prefill_wq_a_wkv_fused(
                    d_act_fp8_, d_act_scale_,
                    lw.wq_a.weight, lw.wq_a.scale, d_qr_, kQLoraRank,
                    lw.wkv.weight, lw.wkv.scale, d_kv_win_cur_, kHeadDim,
                    M, kHiddenSize, stream_), "launch_prefill_wq_a_wkv_fused", err_out)) {
                return false;
            }
            if (one_rank_cqsp64) {
                // The same norm, RoPE and rounding. d_kv_win_cur_ gets the same bits, for the ring commit.
                ds41::prefill_cqsp64::rt_kv_win_norm_rope_mxfp8_emit_kernel<<<M, 256, 0, stream_>>>(
                    d_kv_win_cur_, lw.kv_norm.data, lw.kv_norm.dtype, d_positions_, freqs32,
                    one_rank_kv, /*out_bf16=*/d_kv_win_cur_, M, kRmsNormEps);
                one_rank_kv_ready = true;
            } else {
                rt_kv_win_norm_rope_fp8qdq_kernel<<<M, 256, 0, stream_>>>(
                    d_kv_win_cur_, lw.kv_norm.data, lw.kv_norm.dtype, d_positions_, freqs32, M, kRmsNormEps);
            }
        } else {
            // Sliding-window KV runs on ALL M = W_in(L) rows (needed by SWA-128 & win_ring commit!)
            if (!check_cuda(launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wkv, d_kv_win_cur_, true,
                                                       M, kHeadDim, kHiddenSize, 0, 0, stream_,
                                                       1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels),
                            "run_attention_sublayer wkv", err_out)) return false;
            rt_kv_win_norm_rope_fp8qdq_kernel<<<M, 256, 0, stream_>>>(
                d_kv_win_cur_, lw.kv_norm.data, lw.kv_norm.dtype, d_positions_, freqs32, M, kRmsNormEps);

            if (M_q == 0) {
                // exact trim: window KV committed for next chunk / decode; ZERO Q/Attn/wo compute!
                int win_commit_contig = (M > 1) ? 1 : 0;
                if (win_commit_contig && M > kSwaWindow) {
                    const int s0 = h_slot_ids[0];
                    const int p0 = h_positions[0];
                    for (int i = 1; i < M; ++i) {
                        if (h_slot_ids[i] != s0 || h_positions[i] != p0 + i) {
                            win_commit_contig = 0;
                            break;
                        }
                    }
                }
                if (kv_pool_.staged_spec_active()) {
                    rt_kv_win_stage_write_kernel<<<dim3(1, M), 64, 0, stream_>>>(
                        d_kv_win_cur_, kv_pool_.d_staged_win(), M, layer_id, ds41::staged_swa::kMaxStagedRows);
                } else {
                    rt_kv_win_ring_commit_kernel<<<dim3((kHeadDim + 255) / 256, M), 256, 0, stream_>>>(
                        d_kv_win_cur_, d_slot_ids_, d_positions_, kv_pool_.d_win_ring(),
                        M, layer_id, kv_pool_.num_layers(), win_commit_contig);
                }
                if (op_prof_) prof_end(op_prof_->attn_qkv_ms);
                return check_cuda(cudaGetLastError(), "run_attention_sublayer_kv_only", err_out);
            }

            // Q projection runs ONLY on the surviving M_q = Q_out(L) tail rows!
            const uint8_t* d_act_fp8_q = d_act_fp8_ + static_cast<size_t>(delta_q) * kHiddenSize;
            const uint8_t* d_act_sc_q  = d_act_scale_ + static_cast<size_t>(delta_q) * (kHiddenSize / 32);
            if (!check_cuda(launch_linear_fp8_prequant(d_act_fp8_q, d_act_sc_q, lw.wq_a, d_qr_, true,
                                                       M_q, kQLoraRank, kHiddenSize, 0, 0, stream_,
                                                       1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels),
                            "run_attention_sublayer wq_a", err_out)) return false;
        }

        // Fused q_norm + block-32 MXFP8 quant on d_qr_ (reused by wq_b & idx_wq_b; 1 launch instead of 2!)
        if (dense_p::norms_ok(dense, M_q, {d_qr_, lw.q_norm.data})) { // writes no BF16, which nobody reads
            dense_p::launch_q_norm(d_qr_, lw.q_norm.data, lw.q_norm.dtype, d_act_fp8_, d_act_scale_, M_q, kRmsNormEps, stream_);
        } else {
            rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<M_q, 256, 0, stream_>>>(
                d_qr_, lw.q_norm.data, lw.q_norm.dtype, d_act_fp8_, d_act_scale_, M_q, kQLoraRank, kRmsNormEps);
        }
        const int wqb_row_off = tp_shard.wq_b_off(lw.attn_sharded_in_pack);
        const bool wqb_done = packed_prefill && z2b_bridge_->try_launch_wq_b_rope(
            layer_id, d_act_fp8_, d_act_scale_, d_q_local_, M_q, H_local * kHeadDim, kQLoraRank, wqb_row_off, d_pos_q, freqs32,
            /*enable_pdl=*/false, ds41::decode_fused::decode_tide_enabled(), stream_);
        if (!wqb_done && !raw_ready()) return false;
        const bool p13d_wqb_ok =
            use_p13d_gemm(M_q, M) &&
            (((H_local * kHeadDim) & 127) == 0) && ((kQLoraRank & 63) == 0) && (kHeadDim == 512) &&
            (lw.wq_b.cols == kQLoraRank) && ((wqb_row_off & 31) == 0) &&
            ((ds41::dense_one::bits(lw.wq_b.weight) & 15u) == 0u) &&
            (((reinterpret_cast<uintptr_t>(d_act_scale_) | reinterpret_cast<uintptr_t>(lw.wq_b.scale)) & 1u) == 0u);
        rope_in_flash = !wqb_done && p13d_wqb_ok &&
            dense_p::try_wq_b_no_rope(dense, d_act_fp8_, d_act_scale_, lw.wq_b.weight, lw.wq_b.scale, d_q_local_,
                                      M_q, H_local * kHeadDim, kQLoraRank, wqb_row_off, stream_);
        if (wqb_done || rope_in_flash) {
        } else if (p13d_wqb_ok) {
            if (!check_cuda(ds41::prefill_attn_opt::launch_prefill_wq_b_rope_fused(
                    d_act_fp8_, d_act_scale_, lw.wq_b.weight, lw.wq_b.scale, d_q_local_,
                    d_pos_q, freqs32, M_q, H_local * kHeadDim, kQLoraRank, wqb_row_off, stream_),
                    "launch_prefill_wq_b_rope_fused", err_out)) {
                return false;
            }
        } else {
            if (!check_cuda(launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wq_b, d_q_local_, true,
                                                       M_q, H_local * kHeadDim, kQLoraRank, wqb_row_off, 0, stream_,
                                                       1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels),
                            "run_attention_sublayer nonsp wq_b", err_out)) return false;
            if (M_q >= 129 && env_prefill_opt_enabled()) {
                rt_prefill_rope_tail64_bf16_kernel<<<(M_q + 7) / 8, dim3(32, 8), 0, stream_>>>(
                    d_q_local_, d_pos_q, freqs32, M_q, H_local, kHeadDim, false);
            } else {
                const int h_per_cta = std::min(8, H_local);
                rt_rope_tail64_bf16_kernel<<<dim3((H_local + h_per_cta - 1) / h_per_cta, M_q), dim3(32, h_per_cta), 0, stream_>>>(
                    d_q_local_, d_pos_q, freqs32, M_q, H_local, kHeadDim, false);
            }
        }
        }
    }
    if (detail) {
        p38a::mark_kernel<<<1, 1, 0, stream_>>>(d_stage_stamps_ + p36a::offset(layer_id, p36a::AttnKvIdxFlash),
            d_stage_stamps_ + p38a::offset(layer_id, p38a::QPath), q_path);
    } else stamp_decode(p36a::offset(layer_id, p36a::AttnKvIdxFlash));
    if (op_prof_) prof_end(op_prof_->attn_qkv_ms);
    tp2_trace_stage(PfStage::QkvPath, layer_id);
    // DS41_MHC_SIDE_STREAM=1/2: the q path is done; fork this layer's deferred
    // attention mHC projection so it overlaps the (DRAM-light) attention core.
    if (mhc_core_fork_task_ != nullptr) {
        const bool forked_core = mhc_core_fork_task_->fork_now(stream_);
        mhc_core_fork_task_ = nullptr;
        if (!check_cuda(mhc_side_err_,
                        mhc_side_err_what_ ? mhc_side_err_what_ : "DS41_MHC_SIDE_STREAM core fork",
                        err_out)) {
            return false;
        }
        if (!forked_core) {
            if (err_out) *err_out = "DS41_MHC_SIDE_STREAM core fork failed";
            return false;
        }
    }

    // 3. CSA2 Compressed KV + Sparse Indexer (L >= 2)
    if (!kv_write_join_guard.join(err_out, "kv_write side join")) {
        return false;
    }
    if (ratio > 0 && src_idx >= 0) {
        const bool is_idx_layer_cur = is_index_source_layer(layer_id);
        int max_pos_idx = 0;
        int max_pos_q   = 0;
        int max_c_len   = 0;
        int max_c_len_q = 0;
        bool short_ctx_skip_q = false;
        bool short_ctx_skip_m = false;
        bool omit_idx_wqb_l2pf = true;
        bool places_done = false; // d_topk_phys_ holds the pool rows of this layer's 512 keys
        if (is_idx_layer_cur) {
            for (int m = 0; m < M; ++m) {
                max_pos_idx = std::max(max_pos_idx, h_positions[m]);
            }
            max_c_len = (max_pos_idx + 1) / ratio;
            max_pos_q = max_pos_idx;
            if ((!sp_active || sp_cyclic4) && M_q != M) {
                max_pos_q = 0;
                for (int m = 0; m < M_q; ++m) {
                    max_pos_q = std::max(max_pos_q, h_pos_q[m]);
                }
            }
            max_c_len_q = (max_pos_q + 1) / ratio;
            // Stage B W4 (MiaAI-Lab 0050/0112, Apache-2.0): exact `n_vis <= kIndexTopK` DSA bypass
            // (`rt_dsv41_iota_vis_kernel`, writing `sel[j] = (j < n_vis) ? j : -1`) and `idx_wq_b` L2PF omission.
            short_ctx_skip_q = dsa_w4::dsa_short_ctx_skip_eligible(max_c_len_q, kIndexTopK);
            short_ctx_skip_m = dsa_w4::dsa_short_ctx_skip_eligible(max_c_len, kIndexTopK);
            omit_idx_wqb_l2pf = dsa_w4::dsa_should_omit_idx_wqb_l2pf(
                /*is_idx_layer=*/true, env_decode_short_idx_skip(), max_c_len_q, kIndexTopK);
        }

        // Stage B W4 (MiaAI-Lab 0112): prefetch `idx_wq_b` during KV source write ONLY when
        // short-context DSA skip is NOT active (`!omit_idx_wqb_l2pf`); omitted completely when skipped!
        // One and two nodes only: its join before the indexer is not timed on three and four.
        SideStreamEventJoinGuard idx_wqb_l2pf_join_guard(
            stream_, s_aux_, ev_l2pf_trigger_, ev_aux_idle_, &aux_stream_used_);
        const bool run_kv_src_write_here =
            is_kv_source_layer(layer_id) && layer_id != 20 && !kv_source_already_written;
        if (tp_policy_.nvme_offload && run_kv_src_write_here && is_idx_layer_cur && !omit_idx_wqb_l2pf &&
            !force_prefill_kernels && !sp_active && M_q > 0 && M_q <= 16 &&
            env_l2pf() && s_aux_ != nullptr && ev_l2pf_trigger_ != nullptr &&
            ev_aux_idle_ != nullptr && lw.idx_wq_b.valid()) {
            const size_t idx_wqb_bytes = std::min<size_t>(
                static_cast<size_t>(lw.idx_wq_b.rows) * lw.idx_wq_b.cols, 2ULL * 1024 * 1024);
            if (idx_wqb_bytes > 0u && idx_wqb_l2pf_join_guard.fork()) {
                rt_l2_prefetch_paced_kernel<<<1, 32, 0, s_aux_>>>(lw.idx_wq_b.weight, idx_wqb_bytes, 16u);
            }
        }

        if (run_kv_src_write_here) {
            if (!run_kv_source_write(layer_id, h_slot_ids, h_positions, M, sp_active ? d_x_norm_ : d_x_in, err_out, sp_active)) {
                return false;
            }
        }
        if (!idx_wqb_l2pf_join_guard.join()) {
            if (err_out) *err_out = "idx_wq_b l2pf side join failed";
            return false;
        }

        if (is_idx_layer_cur) {
            prof_start();
            const bool use_longctx = env_longctx_opt() && (kv_pool_.d_idx_k_packed_pool() != nullptr) && (d_iq_packed_ != nullptr);
            auto make_lctx_ws = [&]() noexcept -> ds41::longctx::LctxDecodeIndexerWorkspace {
                ds41::longctx::LctxDecodeIndexerWorkspace ws{};
                ws.d_ord_scores = d_lctx_ord_scores_;
                ws.d_hist0      = d_lctx_hist0_;
                ws.d_hist1      = d_lctx_hist1_;
                ws.d_piv_ord    = d_lctx_piv_ord_;
                ws.d_piv_idx    = d_lctx_piv_idx_;
                ws.d_out_cnt    = d_lctx_out_cnt_;
                ws.d_piv_cnt    = d_lctx_piv_cnt_;
                ws.d_blk_max    = d_lctx_blk_max_;
                ws.max_M        = lctx_ws_max_m_;
                ws.max_c_len    = lctx_ws_max_c_len_;
                return ws;
            };
            const bool dec_cqsp64_local_idx =
                use_dec_cqsp64 &&
                ((c4_dec_cqsp64_local_idx_mask_ & (1ULL << layer_id)) != 0u) &&
                (layer_id != kCandidateSourceLayer || max_c_len_q <= ds41::longctx::cand::max_keys || c4_dec_cqsp64_local_cand_ok_);
            auto try_launch_idx_q8 = [&](const int32_t* q_slots, const int32_t* q_pos,
                                         int32_t* q_topk, int32_t* q_topk_n,
                                         int32_t* q_cblk, int32_t* q_ccnt, int rows) -> bool {
                if (!idx_q8_smem_ok_ ||
                    !dsa_w4::should_use_indexer_q8(rows, /*all_same_slot=*/true, /*is_full_scan=*/true,
                                                   dsa_w4::env_indexer_q8_enabled())) {
                    return false;
                }
                rt_csa2_indexer_q8_tc_kernel<<<(rows + 7) / 8, 256, kIndexerQ8DynSmemBytes, stream_>>>(
                    d_iq_, d_iw_, q_slots, q_pos,
                    kv_pool_.d_page_tables(), kv_pool_.d_idx_k_pool(), kv_pool_.d_idx_k_packed_pool(),
                    q_topk, q_topk_n, q_cblk, q_ccnt,
                    rows, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot());
                return true;
            };
            if (sp_active && sp_cyclic4 && short_ctx_skip_q) {
                if (use_dec_cqsp64 && dec_cqsp64_local_idx) {
                    if (M_sp_q > 0) {
                        rt_dsv41_iota_vis_kernel<<<M_sp_q, 256, 0, stream_>>>(
                            d_c4_pos_sp_ + delta_sp_r, d_topk_q, d_topk_n_q, d_cand_cnt_q, M_sp_q, layer_id, ratio);
                    }
                    c4_local_topk_ptr_       = d_topk_q;
                    c4_local_topk_n_ptr_     = d_topk_n_q;
                    c4_local_topk_l0_        = ds41::cyclic4_ced::c4_l_start(c4_q_off, R, sp_ranks());
                    c4_local_topk_m_sp_      = M_sp_q;
                    c4_local_topk_src_layer_ = layer_id;
                    if (layer_id == kCandidateSourceLayer) {
                        c4_local_cand_blk_ptr_ = d_cand_blk_q;
                        c4_local_cand_cnt_ptr_ = d_cand_cnt_q;
                        c4_local_cand_l0_      = ds41::cyclic4_ced::c4_l_start(c4_q_off, R, sp_ranks());
                        c4_local_cand_m_sp_    = M_sp_q;
                        c4_local_cand_valid_   = true;
                    }
                } else {
                    rt_dsv41_iota_vis_kernel<<<M_q, 256, 0, stream_>>>(
                        d_pos_q, d_topk_q, d_topk_n_q, d_cand_cnt_q, M_q, layer_id, ratio);
                    if (use_dec_cqsp64) {
                        // Also fill rank R's local M_sp_q topk for downstream CQSP-64 layers.
                        // When DS41_PF_SCRATCH=1, d_o_local_ aliases Phase 4 MoE, so store retained
                        // top-k in dedicated persistent d_c4_local_topk_ / d_c4_local_topk_n_.
                        const bool use_ded_c4_tk =
                            (d_c4_local_topk_ != nullptr && d_c4_local_topk_n_ != nullptr);
                        if (use_ded_c4_tk && M_sp_q > c4_cand_sp_cap_) {
                            if (err_out) *err_out = "c4_local_topk capacity exceeded";
                            return false;
                        }
                        int32_t* l36_tk   = use_ded_c4_tk ? d_c4_local_topk_   : reinterpret_cast<int32_t*>(kv_mxfp8_c4_ag);
                        int32_t* l36_tkn  = use_ded_c4_tk ? d_c4_local_topk_n_ : (l36_tk + static_cast<size_t>(M_sp_q_stride) * kIndexTopK);
                        int32_t* l36_ccnt = use_ded_c4_tk ? reinterpret_cast<int32_t*>(kv_mxfp8_c4_ag) : (l36_tkn + static_cast<size_t>(M_sp_q_stride));
                        if (M_sp_q > 0) {
                            rt_dsv41_iota_vis_kernel<<<M_sp_q, 256, 0, stream_>>>(
                                d_c4_pos_sp_ + delta_sp_r, l36_tk, l36_tkn, l36_ccnt, M_sp_q, layer_id, ratio);
                        }
                        c4_local_topk_ptr_       = l36_tk;
                        c4_local_topk_n_ptr_     = l36_tkn;
                        c4_local_topk_l0_        = ds41::cyclic4_ced::c4_l_start(c4_q_off, R, sp_ranks());
                        c4_local_topk_m_sp_      = M_sp_q;
                        c4_local_topk_src_layer_ = layer_id;
                    }
                }
            } else if (sp_active && !sp_cyclic4 && short_ctx_skip_m) {
                // Fast exact local fill when all rows have c_len <= kIndexTopK (ZERO indexer GEMMs, ZERO RoCE!)
                rt_dsv41_iota_vis_kernel<<<M, 256, 0, stream_>>>(
                    d_positions_, d_comp_topk_, d_comp_topk_n_, d_cand_count_, M, layer_id, ratio);
            } else if (!sp_active && M_q > 0 && env_decode_short_idx_skip() && short_ctx_skip_q) {
                // Pass 12B + Stage B W4 (MiaAI-Lab 0050/0112): 0-ULP exact short-context indexer skip
                // in all decode & short-context paths when every query row has n_vis <= kIndexTopK
                // (skips idx_wq_b, RoPE, FP4 quant, idx_weights_proj, AND omits idx_wq_b from L2PF!).
                rt_dsv41_iota_vis_kernel<<<M_q, 256, 0, stream_>>>(
                    d_pos_q, d_topk_q, d_topk_n_q, d_cand_cnt_q, M_q, layer_id, ratio);
            } else if (sp_active && sp_cyclic4) {
                // Cyclic-4 SP sharded indexer on rank R's `M_sp_q` surviving rows!
                // When `dec_cqsp64_local_idx` (L20, L24, L28, L32): ZERO qr gather, ZERO cand gather, ZERO idx_ag!
                const bool is_full_scan_layer = (layer_id <= kCandidateSourceLayer || max_c_len_q <= ds41::longctx::cand::max_keys);
                bool idx_same_slot = (M_q >= 64) && is_full_scan_layer;
                if (idx_same_slot) {
                    const int s0 = h_slot_q[0];
                    for (int i = 1; i < M_q; ++i) {
                        if (h_slot_q[i] != s0) { idx_same_slot = false; break; }
                    }
                }
                const int32_t* slot_sp_q = d_c4_slot_sp_ + delta_sp_r;
                const int32_t* pos_sp_q  = d_c4_pos_sp_ + delta_sp_r;
                const __nv_bfloat16* x_sp_q = d_x_in + static_cast<size_t>(delta_sp_r) * kHiddenSize;

                // When use_dec_cqsp64, rank R's qr_fp8/qr_sc are ALREADY contiguous at d_act_fp8_+delta_sp_r*1280!
                uint8_t* qr_fp8_sp_q = use_dec_cqsp64
                    ? (d_act_fp8_ + static_cast<size_t>(delta_sp_r) * kQLoraRank)
                    : reinterpret_cast<uint8_t*>(d_o_mid_local_);
                uint8_t* qr_sc_sp_q  = use_dec_cqsp64
                    ? (d_act_scale_ + static_cast<size_t>(delta_sp_r) * (kQLoraRank / 32))
                    : (qr_fp8_sp_q + static_cast<size_t>(M_sp_q) * kQLoraRank);
                const size_t c4_idx_o_base_off = use_dec_cqsp64 ? kv_contig_aligned_bytes : 0u;
                const size_t c4_idx_o_cap_bytes =
                    static_cast<size_t>(((cfg_.max_batch_tokens + 3) & ~3) + 4) *
                    static_cast<size_t>(H_local) * static_cast<size_t>(kHeadDim) * sizeof(__nv_bfloat16) -
                    c4_idx_o_base_off;
                uint8_t* const c4_idx_o_base = reinterpret_cast<uint8_t*>(d_o_local_) + c4_idx_o_base_off;
                const size_t c4_idx_q_bytes =
                    static_cast<size_t>(M_sp_q_stride) * static_cast<size_t>(ds41::cyclic4_ced::kC4IdxTopkRowBytes);
                const bool c4_idx_fused_ag =
                    (!dec_cqsp64_local_idx) &&
                    ds41::cyclic4_ced::env_ced_c4_fused_idx_ag() &&
                    (static_cast<size_t>(sp_ranks() + 1) * c4_idx_q_bytes <= c4_idx_o_cap_bytes);
                uint8_t* c4_idx_packed_all = c4_idx_fused_ag ? c4_idx_o_base : nullptr;
                int32_t* topk_ag_all = c4_idx_fused_ag
                    ? reinterpret_cast<int32_t*>(c4_idx_packed_all + static_cast<size_t>(sp_ranks()) * c4_idx_q_bytes)
                    : reinterpret_cast<int32_t*>(c4_idx_o_base);
                const bool use_ded_c4_tk =
                    use_dec_cqsp64 && (!dec_cqsp64_local_idx) &&
                    (d_c4_local_topk_ != nullptr) && (d_c4_local_topk_n_ != nullptr);
                if (use_ded_c4_tk && M_sp_q > c4_cand_sp_cap_) {
                    if (err_out) *err_out = "c4_local_topk capacity exceeded";
                    return false;
                }
                const bool c4_ded_local_topk_direct = use_ded_c4_tk && c4_idx_fused_ag;
                int32_t* topk_sp_q   = dec_cqsp64_local_idx
                    ? d_topk_q
                    : (c4_ded_local_topk_direct
                           ? d_c4_local_topk_
                           : (c4_idx_fused_ag
                                  ? topk_ag_all
                                  : (topk_ag_all + static_cast<size_t>(R) * static_cast<size_t>(M_sp_q_stride) * kIndexTopK)));
                int32_t* topk_n_all  = c4_idx_fused_ag
                    ? (topk_ag_all + static_cast<size_t>(M_sp_q_stride) * kIndexTopK)
                    : (topk_ag_all + static_cast<size_t>(sp_ranks()) * static_cast<size_t>(M_sp_q_stride) * kIndexTopK);
                int32_t* topk_n_sp_q = dec_cqsp64_local_idx
                    ? d_topk_n_q
                    : (c4_ded_local_topk_direct
                           ? d_c4_local_topk_n_
                           : (c4_idx_fused_ag
                                  ? topk_n_all
                                  : (topk_n_all + static_cast<size_t>(R) * static_cast<size_t>(M_sp_q_stride))));
                const bool reuse_local_cand =
                    use_dec_cqsp64 && c4_local_cand_valid_ &&
                    (c4_local_cand_blk_ptr_ != nullptr) && (c4_local_cand_cnt_ptr_ != nullptr);
                int32_t* cblk_sp_q = d_c4_cblk_sp_;
                int32_t* ccnt_sp_q = d_c4_ccnt_sp_;
                if (reuse_local_cand && !is_full_scan_layer) {
                    const int cand_off = ds41::cyclic4_ced::c4_l_start(c4_q_off, R, sp_ranks()) - c4_local_cand_l0_;
                    cblk_sp_q = c4_local_cand_blk_ptr_ + static_cast<size_t>(cand_off) * kCandidateTopKBlocks;
                    ccnt_sp_q = c4_local_cand_cnt_ptr_ + cand_off;
                } else if (dec_cqsp64_local_idx && layer_id == kCandidateSourceLayer) {
                    cblk_sp_q = d_cand_blk_q;
                    ccnt_sp_q = d_cand_cnt_q;
                }
                if (M_sp_q > 0) {
                    if (!use_dec_cqsp64) {
                        const unsigned int gb = static_cast<unsigned int>(
                            std::min<size_t>(96u, (static_cast<size_t>(M_sp_q) * 85u + 255u) / 256u));
                        ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                            ds41::cyclic4_ced::rt_cyclic4_gather_qr_kernel<decltype(w)::value><<<gb, 256, 0, stream_>>>(
                                d_act_fp8_, d_act_scale_, qr_fp8_sp_q, qr_sc_sp_q, c4_q_off, R, M_sp_q);
                        });
                    }
                    if (!reuse_local_cand && !is_full_scan_layer) {
                        ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                            ds41::cyclic4_ced::rt_cyclic4_gather_cand_kernel<decltype(w)::value>
                                <<<dim3((kCandidateTopKBlocks + 255) / 256, M_sp_q), 256, 0, stream_>>>(
                                d_cand_blk_q, d_cand_cnt_q, cblk_sp_q, ccnt_sp_q, c4_q_off, R, M_sp_q, kCandidateTopKBlocks);
                        });
                    }
                    if (!check_cuda(launch_linear_fp8_prequant(qr_fp8_sp_q, qr_sc_sp_q, lw.idx_wq_b, d_iq_, true,
                                                               M_sp_q, kIndexHeads * kIndexHeadDim, kQLoraRank, 0, 0, stream_,
                                                               1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels),
                                    "run_attention_sublayer c4 idx_wq_b", err_out)) return false;
                    if (M_sp_q >= 129 && env_prefill_opt_enabled()) {
                        rt_prefill_rope_tail64_bf16_kernel<<<(M_sp_q + 7) / 8, dim3(32, 8), 0, stream_>>>(
                            d_iq_, pos_sp_q, freqs32, M_sp_q, kIndexHeads, kIndexHeadDim, false);
                    } else {
                        rt_rope_tail64_bf16_kernel<<<dim3(kIndexHeads, M_sp_q), 32, 0, stream_>>>(
                            d_iq_, pos_sp_q, freqs32, M_sp_q, kIndexHeads, kIndexHeadDim, false);
                    }
                    if (use_longctx) {
                        ds41::longctx::lctx_pack_iq_bf16_to_mxf4_kernel<<<M_sp_q, 128, 0, stream_>>>(
                            d_iq_, d_iq_packed_, nullptr, M_sp_q);
                        note_index_queries(M_sp_q);
                    } else {
                        const int iq_blks = M_sp_q * kIndexHeads * (kIndexHeadDim / 32);
                        rt_fp4_quant_dequant_ue8m0_inplace_kernel<<<(iq_blks + 3) / 4, 128, 0, stream_>>>(
                            d_iq_, M_sp_q * kIndexHeads, kIndexHeadDim);
                    }

                    if (!check_cuda(launch_linear_dense<false, 0>(
                                        x_sp_q, lw.idx_weights_proj.data, lw.idx_weights_proj.dtype, d_iw_,
                                        M_sp_q, kIndexHeads, kHiddenSize, 1.0f, nullptr, stream_, force_prefill_kernels),
                                    "run_attention_sublayer c4 idx_weights_proj", err_out)) return false;
                    ds41::longctx::launch_scale_index_weights(d_iw_, M_sp_q, stream_);

                    if (layer_id == kCandidateSourceLayer || (use_longctx && idx_same_slot)) {
                        launch_prefill_mxf4_full_indexer(
                            use_longctx ? d_iq_packed_ : nullptr, d_iw_, slot_sp_q, pos_sp_q,
                            topk_sp_q, topk_n_sp_q, cblk_sp_q, ccnt_sp_q,
                            M_sp_q, idx_same_slot ? h_slot_q[0] : -1, max_c_len_q, max_c_len_q * ratio,
                            layer_id, src_idx, ratio, stream_, small_prefill_indexer(M_sp_q));
                    } else if (use_longctx && !is_full_scan_layer) {
                        ds41::longctx::launch_cand_indexer_mxf4(
                            d_iq_packed_, d_iw_, slot_sp_q, pos_sp_q,
                            kv_pool_.d_page_tables(), kv_pool_.d_idx_k_packed_pool(),
                            cblk_sp_q, ccnt_sp_q,
                            nullptr, d_idx_split_idx_, nullptr, d_idx_split_idx_ + ds41::longctx::cand::plane_words,
                            topk_sp_q, topk_n_sp_q, M_sp_q, src_idx, ratio, kv_pool_.max_pages_per_slot(), stream_);
                    } else if (idx_same_slot) {
                        if (!try_launch_idx_q8(slot_sp_q, pos_sp_q, topk_sp_q, topk_n_sp_q, cblk_sp_q, ccnt_sp_q, M_sp_q)) {
                            rt_csa2_indexer_q4_tc_kernel<<<(M_sp_q + 3) / 4, 256, 49664, stream_>>>(
                                d_iq_, d_iw_, slot_sp_q, pos_sp_q,
                                kv_pool_.d_page_tables(), kv_pool_.d_idx_k_pool(), kv_pool_.d_idx_k_packed_pool(),
                                topk_sp_q, topk_n_sp_q, cblk_sp_q, ccnt_sp_q,
                                M_sp_q, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot());
                        }
                    } else {
                        if (use_longctx) {
                            const int iq_blks = M_sp_q * kIndexHeads * (kIndexHeadDim / 32);
                            rt_fp4_quant_dequant_ue8m0_inplace_kernel<<<(iq_blks + 3) / 4, 128, 0, stream_>>>(
                                d_iq_, M_sp_q * kIndexHeads, kIndexHeadDim);
                        }
                        rt_csa2_indexer_tc_kernel<<<dim3(1, M_sp_q), 256, 40960, stream_>>>(
                            d_iq_, d_iw_, slot_sp_q, pos_sp_q,
                            kv_pool_.d_page_tables(), kv_pool_.d_idx_k_pool(), kv_pool_.d_idx_k_packed_pool(),
                            topk_sp_q, topk_n_sp_q, cblk_sp_q, ccnt_sp_q,
                            d_idx_split_val_, d_idx_split_idx_, d_idx_split_cnt_,
                            M_sp_q, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(), 1);
                    }
                }
                if (dec_cqsp64_local_idx) {
                    // ZERO idx_ag on L20, L24, L28, L32! Keep local topk & L20 cand_blocks in place!
                    c4_local_topk_ptr_       = topk_sp_q;
                    c4_local_topk_n_ptr_     = topk_n_sp_q;
                    c4_local_topk_l0_        = ds41::cyclic4_ced::c4_l_start(c4_q_off, R, sp_ranks());
                    c4_local_topk_m_sp_      = M_sp_q;
                    c4_local_topk_src_layer_ = layer_id;
                    if (layer_id == kCandidateSourceLayer) {
                        c4_local_cand_blk_ptr_ = cblk_sp_q;
                        c4_local_cand_cnt_ptr_ = ccnt_sp_q;
                        c4_local_cand_l0_      = ds41::cyclic4_ced::c4_l_start(c4_q_off, R, sp_ranks());
                        c4_local_cand_m_sp_    = M_sp_q;
                        c4_local_cand_valid_   = true;
                    }
                } else {
                    if (c4_idx_fused_ag) {
                        uint8_t* c4_idx_packed_local = c4_idx_packed_all + static_cast<size_t>(R) * c4_idx_q_bytes;
                        if (M_sp_q > 0) {
                            const unsigned int pb_tk = static_cast<unsigned int>(
                                std::min<size_t>(96u, (static_cast<size_t>(M_sp_q) * ds41::cyclic4_ced::kC4IdxTopkRowU4 + 255u) / 256u));
                            ds41::cyclic4_ced::rt_cyclic4_pack_idx_topk_kernel<<<pb_tk, 256, 0, stream_>>>(
                                topk_sp_q, topk_n_sp_q, c4_idx_packed_local, M_sp_q);
                            if (!check_cuda(cudaPeekAtLastError(), "rt_cyclic4_pack_idx_topk_kernel", err_out)) {
                                return false;
                            }
                        }
                        if (!run_sp_allgather_bytes(c4_idx_packed_local, c4_idx_packed_all, c4_idx_q_bytes, stream_, err_out)) {
                            return false;
                        }
                        const unsigned int ub_tk = static_cast<unsigned int>(
                            std::min<size_t>(96u, (static_cast<size_t>(M_q) * ds41::cyclic4_ced::kC4IdxTopkRowU4 + 255u) / 256u));
                        ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                            ds41::cyclic4_ced::rt_cyclic4_unpack_idx_topk_kernel<decltype(w)::value><<<ub_tk, 256, 0, stream_>>>(
                                c4_idx_packed_all, d_topk_q, d_topk_n_q, c4_q_off, M_q, M_sp_q_stride);
                        });
                    } else {
                        if (!check_cuda(cudaPeekAtLastError(), "run_attention_sublayer c4 indexer pre-ag", err_out)) {
                            return false;
                        }
                        if (!run_sp_allgather_bytes(topk_sp_q, topk_ag_all, static_cast<size_t>(M_sp_q_stride) * kIndexTopK * sizeof(int32_t), stream_, err_out) ||
                            !run_sp_allgather_bytes(topk_n_sp_q, topk_n_all, static_cast<size_t>(M_sp_q_stride) * sizeof(int32_t), stream_, err_out)) {
                            return false;
                        }
                        const unsigned int ub_tk = static_cast<unsigned int>(
                            std::min<size_t>(96u, (static_cast<size_t>(M_q) * kIndexTopK + 255u) / 256u));
                        ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                            ds41::cyclic4_ced::rt_cyclic4_unpack_i32_rows_kernel<decltype(w)::value><<<ub_tk, 256, 0, stream_>>>(
                                topk_ag_all, d_topk_q, c4_q_off, M_q, M_sp_q_stride, kIndexTopK);
                            ds41::cyclic4_ced::rt_cyclic4_unpack_i32_rows_kernel<decltype(w)::value><<<(M_q + 255) / 256, 256, 0, stream_>>>(
                                topk_n_all, d_topk_n_q, c4_q_off, M_q, M_sp_q_stride, 1);
                        });
                    }
                    if (layer_id == kCandidateSourceLayer && max_c_len_q >= ds41::longctx::cand::max_keys) {
                        // IQ is dead. Its padded row holds exactly one candidate row.
                        static_assert(kIndexHeads * kIndexHeadDim * sizeof(__nv_bfloat16) ==
                                      kCandidateTopKBlocks * sizeof(int32_t));
                        auto* gathered = reinterpret_cast<int32_t*>(d_iq_);
                        auto gather_rows = [&](int32_t* local, int32_t* global, int cols) {
                            const size_t bytes = static_cast<size_t>(M_sp_q_stride) * cols * sizeof(int32_t);
                            if (!run_sp_allgather_bytes(local, gathered, bytes, stream_, err_out)) return false;
                            ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                                ds41::cyclic4_ced::rt_cyclic4_unpack_i32_rows_kernel<decltype(w)::value><<<96, 256, 0, stream_>>>(
                                    gathered, global, c4_q_off, M_q, M_sp_q_stride, cols);
                            });
                            return true;
                        };
                        if (!gather_rows(cblk_sp_q, d_cand_blk_q, kCandidateTopKBlocks) ||
                            !gather_rows(ccnt_sp_q, d_cand_cnt_q, 1)) return false;
                    }
                    if (use_dec_cqsp64) {
                        // L36 (or any boundary source): retain rank R's local top-k across layers.
                        // When DS41_PF_SCRATCH=1, d_o_local_ aliases Phase 4 MoE, so ensure retained
                        // pointers live in dedicated persistent d_c4_local_topk_ / d_c4_local_topk_n_.
                        int32_t* retained_tk  = topk_sp_q;
                        int32_t* retained_tkn = topk_n_sp_q;
                        if (use_ded_c4_tk && (retained_tk != d_c4_local_topk_ || retained_tkn != d_c4_local_topk_n_)) {
                            if (M_sp_q > 0) {
                                if (!check_cuda(cudaMemcpyAsync(
                                        d_c4_local_topk_, topk_sp_q,
                                        static_cast<size_t>(M_sp_q) * kIndexTopK * sizeof(int32_t),
                                        cudaMemcpyDeviceToDevice, stream_), "c4_local_topk copy", err_out) ||
                                    !check_cuda(cudaMemcpyAsync(
                                        d_c4_local_topk_n_, topk_n_sp_q,
                                        static_cast<size_t>(M_sp_q) * sizeof(int32_t),
                                        cudaMemcpyDeviceToDevice, stream_), "c4_local_topk_n copy", err_out)) {
                                    return false;
                                }
                            }
                            retained_tk  = d_c4_local_topk_;
                            retained_tkn = d_c4_local_topk_n_;
                        }
                        c4_local_topk_ptr_       = retained_tk;
                        c4_local_topk_n_ptr_     = retained_tkn;
                        c4_local_topk_l0_        = ds41::cyclic4_ced::c4_l_start(c4_q_off, R, sp_ranks());
                        c4_local_topk_m_sp_      = M_sp_q;
                        c4_local_topk_src_layer_ = layer_id;
                    }
                }
            } else if (sp_active) {
                // M/4 sharded indexer on rank R's owned rows -> AllGather compact topk (+ cand_blocks on L20)!
                const uint8_t* qr_fp8_sp = d_act_fp8_ + sp_ro * kQLoraRank;
                const uint8_t* qr_sc_sp  = d_act_scale_ + sp_ro * (kQLoraRank / 32);
                if (M_sp > 0) {
                    if (!check_cuda(launch_linear_fp8_prequant(qr_fp8_sp, qr_sc_sp, lw.idx_wq_b, d_iq_, true,
                                                               M_sp, kIndexHeads * kIndexHeadDim, kQLoraRank, 0, 0, stream_,
                                                               1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels),
                                    "run_attention_sublayer sp idx_wq_b", err_out)) return false;
                    if (M_sp >= 129 && env_prefill_opt_enabled()) {
                        rt_prefill_rope_tail64_bf16_kernel<<<(M_sp + 7) / 8, dim3(32, 8), 0, stream_>>>(
                            d_iq_, d_positions_ + sp_ro, freqs32, M_sp, kIndexHeads, kIndexHeadDim, false);
                    } else {
                        rt_rope_tail64_bf16_kernel<<<dim3(kIndexHeads, M_sp), 32, 0, stream_>>>(
                            d_iq_, d_positions_ + sp_ro, freqs32, M_sp, kIndexHeads, kIndexHeadDim, false);
                    }
                    if (use_longctx) {
                        ds41::longctx::lctx_pack_iq_bf16_to_mxf4_kernel<<<M_sp, 128, 0, stream_>>>(
                            d_iq_, d_iq_packed_, nullptr, M_sp);
                        note_index_queries(M_sp);
                    } else {
                        const int iq_blks = M_sp * kIndexHeads * (kIndexHeadDim / 32);
                        rt_fp4_quant_dequant_ue8m0_inplace_kernel<<<(iq_blks + 3) / 4, 128, 0, stream_>>>(
                            d_iq_, M_sp * kIndexHeads, kIndexHeadDim);
                    }

                    if (!check_cuda(launch_linear_dense<false, 0>(
                                        d_x_in + sp_ro * kHiddenSize, lw.idx_weights_proj.data, lw.idx_weights_proj.dtype, d_iw_,
                                        M_sp, kIndexHeads, kHiddenSize, 1.0f, nullptr, stream_, force_prefill_kernels),
                                    "run_attention_sublayer sp idx_weights_proj", err_out)) return false;
                    ds41::longctx::launch_scale_index_weights(d_iw_, M_sp, stream_);
                }

                const bool is_full_scan_layer = (layer_id <= kCandidateSourceLayer || max_c_len <= ds41::longctx::cand::max_keys);
                bool idx_same_slot = (M >= 64) && is_full_scan_layer;
                if (idx_same_slot) {
                    const int s0 = h_slot_ids[0];
                    for (int i = 1; i < M; ++i) {
                        if (h_slot_ids[i] != s0) { idx_same_slot = false; break; }
                    }
                }
                const bool cqsp64_local_idx = use_enc_cqsp64 && (enc_cqsp64_index_group_ready(layer_id) ||
                    ((short_prefill_ & cyclic4_ced::kBlockDecoder) &&
                     cyclic4_ced::block_index_local(layer_id, M, [&](int l) { return dec_cqsp64_layer_ready(l); })));
                if (cqsp64_local_idx && layer_id >= kNumEncoderLayers) ++last_prefill_diag_.block_local_idx;
                const bool use_strided_enc_idx =
                    ds41::csa2_prune::should_use_strided_enc_indexer(
                        env_strided_enc_indexer_mode(),
                        comm_.ring_direct_a2a_active,
                        /*is_pingpong=*/false,
                        cqsp64_local_idx,
                        M, max_c_len, env_strided_enc_indexer_min_clen()) &&
                    (env_batch_invariant_exact() == 0 || M > 1024 || force_prefill_kernels) &&
                    tp_policy_.prefill_indexer && tp_policy_.even_sp_a2a && use_longctx && idx_same_slot && is_full_scan_layer &&
                    (layer_id < kCandidateSourceLayer) &&
                    ((M & 15) == 0) && ((M_sp_stride & 3) == 0) && (M_sp_stride >= 4) &&
                    (static_cast<bool>(comm_.alltoall_idx_q) || static_cast<bool>(comm_.alltoall_bytes)) &&
                    (d_c4_pos_sp_ != nullptr) && (d_c4_slot_sp_ != nullptr) &&
                    (d_sub_out_ != nullptr);
                if (use_strided_enc_idx) {
                    // 1.75x Ring-Direct Strided Causal Encoder Indexer (`row = 4 * i + rank`)!
                    // Balances causal triangle work across ranks from 6.99x skew -> 1.001x (strictly 0-ULP!).
                    const int m_local = ds41::prefill_p15o::p15o_strided_local_count(M, R, W);
                    uint8_t* const scr_base = reinterpret_cast<uint8_t*>(d_sub_out_);
                    if (!run_sp_strided_idx_q_a2a(
                            d_iq_packed_, d_iw_, d_iq_packed_, d_iw_, scr_base,
                            M_sp_stride, stream_, stream_, err_out)) {
                        return false;
                    }
                    if (m_local > 0) {
                        ds41::prefill_p15o::launch_p15o_idx_strided_gather_meta(
                            d_positions_, d_slot_ids_, d_c4_pos_sp_, d_c4_slot_sp_, M, R, W, stream_);
                    }
                    int32_t* const topk_str   = reinterpret_cast<int32_t*>(scr_base);
                    int32_t* const topk_n_str = topk_str + static_cast<size_t>(M_sp_stride) * kIndexTopK;
                    uint8_t* const post_scr   = reinterpret_cast<uint8_t*>(
                        (reinterpret_cast<uintptr_t>(topk_n_str + M_sp_stride) + 15u) & ~static_cast<uintptr_t>(15u));
                    int32_t* const cblk_sp    = d_cand_blocks_ + sp_ro * kCandidateTopKBlocks;
                    int32_t* const ccnt_sp    = d_cand_count_ + sp_ro;
                    if (m_local > 0) {
                        launch_prefill_mxf4_full_indexer(
                            d_iq_packed_, d_iw_, d_c4_slot_sp_, d_c4_pos_sp_,
                            topk_str, topk_n_str, cblk_sp, ccnt_sp,
                            m_local, h_slot_ids[0], max_c_len, max_c_len * ratio,
                            layer_id, src_idx, ratio, stream_, small_prefill_indexer(m_local));
                    }
                    if (cqsp64_local_idx) {
                        // Zero-copy Direct-MR reverse 1-hop A2A delivers rank R's own [sp_ro .. sp_ro + M_sp) topk!
                        if (!run_sp_strided_idx_topk_a2a(
                                topk_str, topk_n_str,
                                d_comp_topk_ + sp_ro * kIndexTopK, d_comp_topk_n_ + sp_ro,
                                post_scr, M_sp_stride, stream_, stream_, err_out)) {
                            return false;
                        }
                    } else {
                        // Fused 1-call packed topk+topk_n AllGather (in-place self skip!) + 1-kernel unperm!
                        const size_t ag_q_bytes = static_cast<size_t>(M_sp_stride) * kP15qIdxTopkRowBytes;
                        uint8_t* const tk_ag_all  = post_scr;
                        uint8_t* const tk_ag_self = tk_ag_all + static_cast<size_t>(R) * ag_q_bytes;
                        if (m_local > 0) {
                            const unsigned int pb = static_cast<unsigned int>(
                                std::min<size_t>(96u, (static_cast<size_t>(m_local) * kP15qIdxTopkRowU4 + 255u) / 256u));
                            rt_p15q_idx_a2a_pack_topk_kernel<<<pb, 256, 0, stream_>>>(
                                topk_str, topk_n_str, tk_ag_self, m_local);
                            if (!check_cuda(cudaPeekAtLastError(), "rt_p15q_idx_a2a_pack_topk_kernel", err_out)) {
                                return false;
                            }
                        }
                        if (!run_sp_allgather_bytes(tk_ag_self, tk_ag_all, ag_q_bytes, stream_, err_out)) {
                            return false;
                        }
                        const unsigned int ub = static_cast<unsigned int>(
                            std::min<size_t>(96u, (static_cast<size_t>(M) * kP15qIdxTopkRowU4 + 255u) / 256u));
                        rt_p15q_idx_ag_unperm_packed_topk_kernel<<<ub, 256, 0, stream_>>>(
                            tk_ag_all, d_comp_topk_, d_comp_topk_n_, M, M_sp_stride);
                    }
                } else {
                int32_t* topk_sp   = d_comp_topk_ + sp_ro * kIndexTopK;
                int32_t* topk_n_sp = d_comp_topk_n_ + sp_ro;
                int32_t* cblk_sp   = d_cand_blocks_ + sp_ro * kCandidateTopKBlocks;
                int32_t* ccnt_sp   = d_cand_count_ + sp_ro;
                if (M_sp > 0) {
                    if (followup_shared_ && use_longctx && !idx_same_slot && is_full_scan_layer) {
                        // Each chat runs the search that it runs alone, over its own keys only.
                        compute_lctx_slot_runs(h_slot_ids + sp_ro, M_sp, [&](int first, int rows) {
                            const int m0 = static_cast<int>(sp_ro) + first, slot = h_slot_ids[m0];
                            int last = m0 + rows - 1;
                            while (last + 1 < M && h_slot_ids[last + 1] == slot) ++last; // its rows on the next ranks
                            const int keys = (h_positions[last] + 1) / ratio;
                            launch_prefill_mxf4_full_indexer(
                                d_iq_packed_ + first, d_iw_ + static_cast<size_t>(first) * kIndexHeads,
                                d_slot_ids_ + m0, d_positions_ + m0,
                                topk_sp + static_cast<size_t>(first) * kIndexTopK, topk_n_sp + first,
                                cblk_sp + static_cast<size_t>(first) * kCandidateTopKBlocks, ccnt_sp + first,
                                rows, slot, keys, keys * ratio, layer_id, src_idx, ratio, stream_, small_prefill_indexer(rows));
                        });
                    } else if (layer_id == kCandidateSourceLayer || (use_longctx && idx_same_slot)) {
                        launch_prefill_mxf4_full_indexer(
                            use_longctx ? d_iq_packed_ : nullptr, d_iw_, d_slot_ids_ + sp_ro, d_positions_ + sp_ro,
                            topk_sp, topk_n_sp, cblk_sp, ccnt_sp,
                            M_sp, idx_same_slot ? h_slot_ids[0] : -1, max_c_len, max_c_len * ratio,
                            layer_id, src_idx, ratio, stream_, small_prefill_indexer(M_sp));
                    } else if (use_longctx && !is_full_scan_layer) {
                        ds41::longctx::launch_cand_indexer_mxf4(
                            d_iq_packed_, d_iw_, d_slot_ids_ + sp_ro, d_positions_ + sp_ro,
                            kv_pool_.d_page_tables(), kv_pool_.d_idx_k_packed_pool(),
                            cblk_sp, ccnt_sp,
                            nullptr, d_idx_split_idx_, nullptr, d_idx_split_idx_ + ds41::longctx::cand::plane_words,
                            topk_sp, topk_n_sp, M_sp, src_idx, ratio, kv_pool_.max_pages_per_slot(), stream_);
                    } else if (idx_same_slot) {
                        if (!try_launch_idx_q8(d_slot_ids_ + sp_ro, d_positions_ + sp_ro, topk_sp, topk_n_sp, cblk_sp, ccnt_sp, M_sp)) {
                            rt_csa2_indexer_q4_tc_kernel<<<(M_sp + 3) / 4, 256, 49664, stream_>>>(
                                d_iq_, d_iw_, d_slot_ids_ + sp_ro, d_positions_ + sp_ro,
                                kv_pool_.d_page_tables(), kv_pool_.d_idx_k_pool(), kv_pool_.d_idx_k_packed_pool(),
                                topk_sp, topk_n_sp, cblk_sp, ccnt_sp,
                                M_sp, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot());
                        }
                    } else {
                        if (use_longctx) {
                            // Mixed-length fallback to BF16 TC needs QDQ'd d_iq_
                            const int iq_blks = M_sp * kIndexHeads * (kIndexHeadDim / 32);
                            rt_fp4_quant_dequant_ue8m0_inplace_kernel<<<(iq_blks + 3) / 4, 128, 0, stream_>>>(
                                d_iq_, M_sp * kIndexHeads, kIndexHeadDim);
                        }
                        rt_csa2_indexer_tc_kernel<<<dim3(1, M_sp), 256, 40960, stream_>>>(
                            d_iq_, d_iw_, d_slot_ids_ + sp_ro, d_positions_ + sp_ro,
                            kv_pool_.d_page_tables(), kv_pool_.d_idx_k_pool(), kv_pool_.d_idx_k_packed_pool(),
                            topk_sp, topk_n_sp, cblk_sp, ccnt_sp,
                            d_idx_split_val_, d_idx_split_idx_, d_idx_split_cnt_,
                            M_sp, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(), 1);
                    }
                }
                if (!cqsp64_local_idx) {
                    if (!check_cuda(cudaPeekAtLastError(), "run_attention_sublayer sp indexer pre-ag", err_out)) {
                        return false;
                    }
                    if (!run_sp_allgather_bytes(topk_sp, d_comp_topk_, static_cast<size_t>(M_sp_stride) * kIndexTopK * sizeof(int32_t), stream_, err_out) ||
                        !run_sp_allgather_bytes(topk_n_sp, d_comp_topk_n_, static_cast<size_t>(M_sp_stride) * sizeof(int32_t), stream_, err_out)) {
                        return false;
                    }
                }
                if (layer_id == kCandidateSourceLayer && max_c_len >= ds41::longctx::cand::max_keys) {
                    const size_t bytes = static_cast<size_t>(M_sp_stride) * sizeof(int32_t);
                    if (!run_sp_allgather_bytes(cblk_sp, d_cand_blocks_, bytes * kCandidateTopKBlocks, stream_, err_out) ||
                        !run_sp_allgather_bytes(ccnt_sp, d_cand_count_, bytes, stream_, err_out)) return false;
                }
                }
            } else {
                // iq = fp4_quant(RoPE(linear_fp8(qr, indexer.wq_b))) — reuses quantized d_qr_ in d_act_fp8_!
                const bool p12_idx_wqb_ok =
                    (!force_prefill_kernels) && (M_q >= 1 && M_q <= 32) &&
                    env_decode_fused() && env_tc_decode_gemv() &&
                    (lw.idx_wq_b.cols == kQLoraRank) &&
                    ((ds41::dense_one::bits(lw.idx_wq_b.weight) & 15u) == 0u);

                bool iq_qdq_done = false;
                bool iw_done     = false;
                bool iw_scaled   = false;
                // DS41_KV_SEARCH_ASIDE: include/ds41_kv_search.cuh for 1 to 8 rows, same bits.
                const unsigned new_search =
                    kv_search_mode_ && p12_idx_wqb_ok && use_longctx && !sp_active && M_q == M && M_q <= lctx_ws_max_m_ &&
                    max_c_len_q <= lctx_ws_max_c_len_ && env_batch_invariant_exact() > 0 &&
                    lw.idx_weights_proj.dtype == ds41::pack::DTYPE_BF16 &&
                    ds41::kv_search::front_ok(M_q, d_act_fp8_, d_act_scale_, lw.idx_wq_b.weight, lw.idx_wq_b.scale,
                                              d_x_in_q, lw.idx_weights_proj.data)
                        ? ds41::longctx::kv_search_parts(kv_search_mode_, M_q, max_pos_q, forward_is_prefill_, ratio) : 0u;
                if (new_search & ds41::kv_search::kFront) {
                    if (!check_cuda(ds41::kv_search::launch_front(
                            d_act_fp8_, d_act_scale_, lw.idx_wq_b.weight, lw.idx_wq_b.scale,
                            d_x_in_q, static_cast<const __nv_bfloat16*>(lw.idx_weights_proj.data),
                            d_pos_q, freqs32, d_iq_packed_, d_iw_, M_q, stream_),
                            "kv_search::launch_front", err_out)) return false;
                    iw_done = iw_scaled = true;
                } else if (p12_idx_wqb_ok && !use_longctx) {
                    if (!check_cuda(ds41::decode_fused::launch_idx_wq_b_rope_fp4_p12(
                            d_act_fp8_, d_act_scale_, lw.idx_wq_b.weight, lw.idx_wq_b.scale, d_iq_,
                            M_q, kIndexHeads * kIndexHeadDim, kQLoraRank, d_pos_q, freqs32, stream_),
                            "launch_idx_wq_b_rope_fp4_p12", err_out)) return false;
                    iq_qdq_done = true;
                } else if (p12_idx_wqb_ok && use_longctx) {
                    // Fused idx_wq_b + Tail64-RoPE -> direct PackedIndexQuery (2 launches instead of 3!)
                    const int idx_N = kIndexHeads * kIndexHeadDim;
                    const bool rides_idx_iw_ok =
                        ds41::decode_fused::decode_rides_enabled() &&
                        (env_batch_invariant_exact() == 0) &&
                        !sp_active && (M_q >= 1 && M_q <= 16) &&
                        (lw.idx_weights_proj.dtype == ds41::pack::DTYPE_BF16) &&
                        (kHiddenSize == 5120) && (kIndexHeads == 32) &&
                        (((reinterpret_cast<uintptr_t>(d_x_in_q) |
                           reinterpret_cast<uintptr_t>(lw.idx_weights_proj.data)) & 15u) == 0u);
                    if (rides_idx_iw_ok && z2b_bridge_ &&
                        z2b_bridge_->try_launch_rides_idx_wqb_plus_iw(
                            layer_id, d_act_fp8_, d_act_scale_, d_iq_,
                            d_pos_q, freqs32,
                            d_x_in_q, static_cast<const __nv_bfloat16*>(lw.idx_weights_proj.data),
                            d_iw_, 1.0f, M_q, idx_N, kQLoraRank,
                            ds41::decode_fused::decode_pdl_enabled(M_q), stream_)) {
                        // RIDES: Co-scheduled Z2B idx_wq_b+RoPE (128C) + BF16 idx_weights_proj (32C) = 160C!
                        iw_done = true;
                    } else if (!sp_active && z2b_bridge_ &&
                               z2b_bridge_->try_launch_idx_wq_b_rope(
                                   layer_id, d_act_fp8_, d_act_scale_, d_iq_,
                                   M_q, idx_N, kQLoraRank, d_pos_q, freqs32,
                                   ds41::decode_fused::decode_pdl_enabled(M_q),
                                   ds41::decode_fused::decode_tide_enabled(), stream_)) {
                        // 0-ULP Z2B-MXFP8 + TIDE smA idx_wq_b+RoPE (M_q = 1..32)
                    } else if (M_q <= 16) {
                        ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 8, 2, 1, kIndexHeadDim>
                            <<<dim3(idx_N / 32, 1, 1), 128, 0, stream_>>>(
                                d_act_fp8_, d_act_scale_, lw.idx_wq_b.weight, lw.idx_wq_b.scale, d_iq_,
                                M_q, idx_N, kQLoraRank, 0, 0, kQLoraRank, kQLoraRank, 0, idx_N, 0, 0,
                                d_pos_q, freqs32);
                    } else {
                        const int my = (M_q + 31) / 32;
                        ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<true, 2, 4, 8, 2, 1, kIndexHeadDim>
                            <<<dim3(idx_N / 32, my, 1), 256, 0, stream_>>>(
                                d_act_fp8_, d_act_scale_, lw.idx_wq_b.weight, lw.idx_wq_b.scale, d_iq_,
                                M_q, idx_N, kQLoraRank, 0, 0, kQLoraRank, kQLoraRank, 0, idx_N, 0, 0,
                                d_pos_q, freqs32);
                    }
                    if (!check_cuda(cudaPeekAtLastError(), "run_attention_sublayer idx_wq_b_rope (longctx)", err_out)) {
                        return false;
                    }
                    ds41::longctx::lctx_pack_iq_bf16_to_mxf4_kernel<<<M_q, 128, 0, stream_>>>(
                        d_iq_, d_iq_packed_, nullptr, M_q);
                    if (!check_cuda(cudaPeekAtLastError(), "lctx_pack_iq_bf16_to_mxf4_kernel", err_out)) {
                        return false;
                    }
                } else {
                    const int idx_N = kIndexHeads * kIndexHeadDim;
                    if (!force_prefill_kernels && !sp_active && use_longctx && M_q >= 33 && M_q <= 48 && z2b_bridge_ &&
                        z2b_bridge_->try_launch_idx_wq_b_rope(
                            layer_id, d_act_fp8_, d_act_scale_, d_iq_,
                            M_q, idx_N, kQLoraRank, d_pos_q, freqs32,
                            false, ds41::decode_fused::decode_tide_enabled(), stream_)) {
                        // 0-ULP Z2B-MXFP8 idx_wq_b+RoPE fused (M_q = 33..48; skips separate RoPE!)
                        ds41::longctx::lctx_pack_iq_bf16_to_mxf4_kernel<<<M_q, 128, 0, stream_>>>(
                            d_iq_, d_iq_packed_, nullptr, M_q);
                    } else {
                        if (!force_prefill_kernels && !sp_active && z2b_bridge_ &&
                            z2b_bridge_->try_launch_idx_wq_b(
                                layer_id, d_act_fp8_, d_act_scale_, d_iq_,
                                M_q, idx_N, kQLoraRank, stream_)) {
                            // 0-ULP Z2B-MXFP8 idx_wq_b decode GEMM (M = 33..48)
                        } else {
                            if (!check_cuda(launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.idx_wq_b, d_iq_, true,
                                                                       M_q, idx_N, kQLoraRank, 0, 0, stream_,
                                                                       1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels),
                                            "run_attention_sublayer idx_wq_b", err_out)) return false;
                        }
                        if (M_q >= 129 && env_prefill_opt_enabled()) {
                            rt_prefill_rope_tail64_bf16_kernel<<<(M_q + 7) / 8, dim3(32, 8), 0, stream_>>>(
                                d_iq_, d_pos_q, freqs32, M_q, kIndexHeads, kIndexHeadDim, false);
                        } else {
                            rt_rope_tail64_bf16_kernel<<<dim3(kIndexHeads, M_q), 32, 0, stream_>>>(
                                d_iq_, d_pos_q, freqs32, M_q, kIndexHeads, kIndexHeadDim, false);
                        }
                        if (use_longctx) {
                            ds41::longctx::lctx_pack_iq_bf16_to_mxf4_kernel<<<M_q, 128, 0, stream_>>>(
                                d_iq_, d_iq_packed_, nullptr, M_q);
                        } else {
                            const int iq_blks = M_q * kIndexHeads * (kIndexHeadDim / 32);
                            rt_fp4_quant_dequant_ue8m0_inplace_kernel<<<(iq_blks + 3) / 4, 128, 0, stream_>>>(
                                d_iq_, M_q * kIndexHeads, kIndexHeadDim);
                            iq_qdq_done = true;
                        }
                    }
                }
                if (use_longctx) note_index_queries(M_q);
                if (!iw_done) {
                    if (env_decode_fused() && env_batch_invariant_exact() == 0 && !force_prefill_kernels &&
                        M_q >= 1 && M_q <= 8 && lw.idx_weights_proj.dtype == ds41::pack::DTYPE_BF16 &&
                        ((kHiddenSize & 31) == 0) &&
                        ((reinterpret_cast<uintptr_t>(lw.idx_weights_proj.data) & 15u) == 0u)) {
                        if (!check_cuda(ds41::decode_fused::launch_idx_weights_proj_p12(
                                d_x_in_q, static_cast<const __nv_bfloat16*>(lw.idx_weights_proj.data), d_iw_,
                                M_q, kIndexHeads, kHiddenSize, 1.0f, stream_),
                                "launch_idx_weights_proj_p12", err_out)) return false;
                    } else {
                        if (!check_cuda(launch_linear_dense<false, 0>(
                                            d_x_in_q, lw.idx_weights_proj.data, lw.idx_weights_proj.dtype, d_iw_,
                                            M_q, kIndexHeads, kHiddenSize, 1.0f, nullptr, stream_, force_prefill_kernels),
                                        "run_attention_sublayer idx_weights_proj", err_out)) return false;
                    }
                }

                if (!iw_scaled) ds41::longctx::launch_scale_index_weights(d_iw_, M_q, stream_);
                bool all_same_slot_q = true;
                for (int i = 1; i < M_q; ++i) {
                    if (h_slot_q[i] != h_slot_q[0]) { all_same_slot_q = false; break; }
                }
                const bool is_full_scan_layer = (layer_id <= kCandidateSourceLayer || max_c_len_q <= ds41::longctx::cand::max_keys);
                // DS41_CSA2_SHARED_BIGM: forward_tokens packed the row groups of all M rows for this step.
                const bool grouped_decode =
                    use_longctx && d_csa2_groups_ != nullptr && !force_prefill_kernels && M_q == M;
                const bool is_prefill_idx = !grouped_decode && (M_q >= 64 || force_prefill_kernels);
                bool lctx_dispatched = false;

                if (use_longctx) {
                    if (is_full_scan_layer) {
                        if (is_prefill_idx && all_same_slot_q && !kv_cap_prechecked_) {
                            // Prefill MXFP4 Indexer (<=64K Q4-256T, 64K..128K Chunked Radix, >128K Q1x8, + TP4 4-way!)
                            // (audit #2 P0 #2): Exclude graph-prestaged execution (`!kv_cap_prechecked_`)
                            // from TP4 prefill indexer collectives, matching `use_tp4_dec_idx`, so CUDA Graph
                            // replay can never desynchronize TP4 collective schedules across ranks!
                            const bool use_tp4_prefill_idx =
                                layer_id != kCandidateSourceLayer &&
                                (!kv_cap_prechecked_) && (!sp_active) &&
                                tp_policy_.prefill_indexer && static_cast<bool>(comm_.allgather_bytes) &&
                                (max_c_len_q >= 16384) && (tp4_idx_max_m_ > 0) &&
                                (d_tp4_idx_local_val_ != nullptr) && (d_tp4_idx_gather_val_ != nullptr);
                            if (use_tp4_prefill_idx) {
                                for (int m0 = 0; m0 < M_q; m0 += tp4_idx_max_m_) {
                                    const int cm = std::min(tp4_idx_max_m_, M_q - m0);
                                    if (small_prefill_indexer(M_q) && lctx_ws_max_m_ > 0 && max_c_len_q <= lctx_ws_max_c_len_) {
                                        // Same lists per rank, sorted by score, and the same two exchanges.
                                        const auto ws = make_lctx_ws();
                                        const bool cert_prune = csa2_cert_layer(layer_id) && env_longctx_cert_prune();
                                        for_each_lctx_tile(cm, lctx_ws_max_m_, [&](int t0, int tm, int qgrp) {
                                            const int q0 = m0 + t0;
                                            ds41::longctx::launch_decode_indexer_mxf4_radix(
                                                d_iq_packed_ + q0, d_iw_ + static_cast<size_t>(q0) * kIndexHeads,
                                                d_slot_q + q0, d_pos_q + q0,
                                                kv_pool_.d_page_tables(), kv_pool_.d_idx_k_packed_pool(), ws,
                                                d_topk_q + static_cast<size_t>(q0) * kIndexTopK, d_topk_n_q + q0,
                                                d_cand_blk_q + static_cast<size_t>(q0) * kCandidateTopKBlocks,
                                                d_cand_cnt_q + q0,
                                                tm, max_c_len_q, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(),
                                                R, W,
                                                d_tp4_idx_local_val_ + static_cast<size_t>(t0) * kIndexTopK,
                                                d_tp4_idx_local_idx_ + static_cast<size_t>(t0) * kIndexTopK, stream_,
                                                /*allow_shared_slot=*/qgrp > 1, /*graph_safe=*/false, qgrp,
                                                /*fork_aware=*/false, cert_prune);
                                        });
                                    } else {
                                        ds41::longctx::launch_prefill_indexer_mxf4_q4_256t(
                                            d_iq_packed_ + m0, d_iw_ + static_cast<size_t>(m0) * kIndexHeads,
                                            d_slot_q + m0, d_pos_q + m0,
                                            kv_pool_.d_page_tables(), kv_pool_.d_idx_k_packed_pool(),
                                            nullptr, nullptr, nullptr, nullptr,
                                            cm, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(), stream_,
                                            R, W, d_tp4_idx_local_val_, d_tp4_idx_local_idx_);
                                    }
                                    if (!check_cuda(cudaPeekAtLastError(), "prefill indexer (tp4)", err_out)) {
                                        return false;
                                    }
                                    const size_t q_bytes = static_cast<size_t>(cm) * kIndexTopK * sizeof(float);
                                    if (!run_sp_allgather_bytes(d_tp4_idx_local_val_, d_tp4_idx_gather_val_, q_bytes, stream_, err_out) ||
                                        !run_sp_allgather_bytes(d_tp4_idx_local_idx_, d_tp4_idx_gather_idx_, q_bytes, stream_, err_out)) {
                                        return false;
                                    }
                                    ds41::longctx::lctx_csa2_tp4_merge_top512_kernel<true><<<cm, 256, 0, stream_>>>(
                                        d_tp4_idx_gather_val_, d_tp4_idx_gather_idx_, d_pos_q + m0,
                                        d_topk_q + static_cast<size_t>(m0) * kIndexTopK,
                                        d_topk_n_q + m0,
                                        d_cand_blk_q + static_cast<size_t>(m0) * kCandidateTopKBlocks,
                                        d_cand_cnt_q + m0, cm, layer_id, ratio, W);
                                }
                            } else {
                                launch_prefill_mxf4_full_indexer(
                                    d_iq_packed_, d_iw_, d_slot_q, d_pos_q,
                                    d_topk_q, d_topk_n_q, d_cand_blk_q, d_cand_cnt_q,
                                    M_q, h_slot_q[0], max_c_len_q, max_c_len_q * ratio,
                                    layer_id, src_idx, ratio, stream_, small_prefill_indexer(M_q));
                            }
                            lctx_dispatched = true;
                        } else if (lctx_ws_max_m_ > 0 && max_c_len_q <= lctx_ws_max_c_len_) {
                            // Decode (or multi-slot) Native MXFP4 Radix Indexer (0-ULP exact, 100% CUDA-Graph safe!)
                            const auto ws = make_lctx_ws();
                            const size_t dec_ag_bytes = static_cast<size_t>(M_q) * kIndexTopK * sizeof(float);
                            const bool use_tp4_dec_idx =
                                layer_id != kCandidateSourceLayer &&
                                (!kv_cap_prechecked_) && (!sp_active) && tp_policy_.sharded_indexer &&
                                static_cast<bool>(comm_.allgather_decode_bytes) &&
                                (max_c_len_q >= 16384) && (M_q <= 8) && all_same_slot_q &&
                                (M_q <= lctx_ws_max_m_) && (M_q <= tp4_idx_max_m_) &&
                                (d_tp4_idx_local_val_ != nullptr) && (d_tp4_idx_gather_val_ != nullptr) &&
                                (comm_.graph_max_allreduce_elems == 0u ||
                                 dec_ag_bytes <= comm_.graph_max_allreduce_elems * sizeof(float));
                            const bool small_decode = !is_prefill_idx && M_q <= 8 && M_q <= lctx_ws_max_m_;
                            const bool shared_idx = small_decode && env_longctx_shared_idx();
                            const bool cert_prune = (small_decode || grouped_decode || small_prefill_indexer(M_q)) &&
                                csa2_cert_layer(layer_id) && env_longctx_cert_prune();
                            if (use_tp4_dec_idx) {
                                ds41::longctx::launch_decode_indexer_mxf4_radix(
                                    d_iq_packed_, d_iw_, d_slot_q, d_pos_q,
                                    kv_pool_.d_page_tables(), kv_pool_.d_idx_k_packed_pool(), ws,
                                    d_topk_q, d_topk_n_q, d_cand_blk_q, d_cand_cnt_q,
                                    M_q, max_c_len_q, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(),
                                    R, W, d_tp4_idx_local_val_, d_tp4_idx_local_idx_, stream_,
                                    shared_idx, /*graph_safe=*/false, 0, /*fork_aware=*/false, cert_prune);
                                if (!check_cuda(cudaPeekAtLastError(), "launch_decode_indexer_mxf4_radix (tp4)", err_out)) {
                                    return false;
                                }
                                // Three ranks: waiting for the next ring operation lets the peers write into the slot of
                                // the QKV gather again, and the mHC sums in it are read on the side stream.
                                if (tp3_mhc_balance_ && mhc_shard_req_.taken && !mhc_shard_req_.task->join_if_forked(stream_)) {
                                    if (err_out) *err_out = "DS41_TP3_RANK2_BALANCE: join before the indexer gathers failed";
                                    return false;
                                }
                                if (!comm_.allgather_decode_bytes(d_tp4_idx_local_val_, d_tp4_idx_gather_val_, dec_ag_bytes, stream_) ||
                                    !comm_.allgather_decode_bytes(d_tp4_idx_local_idx_, d_tp4_idx_gather_idx_, dec_ag_bytes, stream_)) {
                                    if (err_out) *err_out = "TP4 allgather_decode_bytes failed in decode indexer";
                                    return false;
                                }
                                ds41::longctx::lctx_csa2_tp4_merge_top512_kernel<true><<<M_q, 256, 0, stream_>>>(
                                    d_tp4_idx_gather_val_, d_tp4_idx_gather_idx_, d_pos_q,
                                    d_topk_q, d_topk_n_q, d_cand_blk_q, d_cand_cnt_q,
                                    M_q, layer_id, ratio, W);
                            } else {
                                auto launch_rows = [&](int m0, int cm, int qg_eff, const LctxQueryGroups* groups = nullptr) {
                                    ds41::longctx::launch_decode_indexer_mxf4_radix(
                                        d_iq_packed_ + m0, d_iw_ + static_cast<size_t>(m0) * kIndexHeads,
                                        d_slot_q + m0, d_pos_q + m0,
                                        kv_pool_.d_page_tables(), kv_pool_.d_idx_k_packed_pool(), ws,
                                        d_topk_q + static_cast<size_t>(m0) * kIndexTopK,
                                        d_topk_n_q + m0,
                                        d_cand_blk_q + static_cast<size_t>(m0) * kCandidateTopKBlocks,
                                        d_cand_cnt_q + m0,
                                        cm, max_c_len_q, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(),
                                        0, 1, nullptr, nullptr, stream_,
                                        /*allow_shared_slot=*/(qg_eff > 1),
                                        /*graph_safe=*/kv_cap_prechecked_,
                                        /*qgrp_override=*/qg_eff, /*fork_aware=*/shared_idx, cert_prune, groups);
                                };
                                if (grouped_decode) {
                                    for_each_lctx_group_tile(M_q, lctx_ws_max_m_, [&](int tile, int first, int count) {
                                        launch_rows(first, count, 0, d_csa2_groups_ + tile);
                                    });
                                } else if (small_decode && (new_search & ds41::kv_search::kBack)) {
                                    places_done = M_q <= topk_phys_cap_ && d_topk_phys_ != nullptr;
                                    if (!check_cuda(ds41::kv_search::launch_back(
                                            d_iq_packed_, d_iw_, d_slot_q, d_pos_q,
                                            kv_pool_.d_page_tables(), kv_pool_.d_idx_k_packed_pool(), ws,
                                            d_topk_q, d_topk_n_q, d_cand_cnt_q, places_done ? d_topk_phys_ : nullptr,
                                            M_q, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(), stream_),
                                            "kv_search::launch_back", err_out)) return false;
                                    ds41::longctx::launch_l20_blocks(
                                        ws, d_pos_q, d_cand_blk_q, d_cand_cnt_q, M_q, layer_id, ratio, stream_);
                                } else if (small_decode) {
                                    // One fixed grid even for interleaved forks. Page identity and
                                    // causal ends come from replay-time slot_ids and positions.
                                    launch_rows(0, M_q, shared_idx ? pick_lctx_decode_target_qgrp(M_q) : 1);
                                } else {
                                    for_each_lctx_decode_launch(h_slot_q, M_q, lctx_ws_max_m_,
                                        use_independent_lctx_queries(kv_cap_prechecked_, all_same_slot_q), launch_rows);
                                }
                            }
                            lctx_dispatched = true;
                        }
                    } else {
                        // Short rows in a mixed batch use the identity mapping.
                        ds41::longctx::launch_cand_indexer_mxf4(
                            d_iq_packed_, d_iw_, d_slot_q, d_pos_q,
                            kv_pool_.d_page_tables(), kv_pool_.d_idx_k_packed_pool(),
                            d_cand_blk_q, d_cand_cnt_q,
                            nullptr, d_idx_split_idx_, nullptr, d_idx_split_idx_ + ds41::longctx::cand::plane_words,
                            d_topk_q, d_topk_n_q, M_q, src_idx, ratio, kv_pool_.max_pages_per_slot(), stream_);
                        lctx_dispatched = true;
                    }
                }

                if (!lctx_dispatched) {
                    if (!iq_qdq_done) {
                        const int iq_blks = M_q * kIndexHeads * (kIndexHeadDim / 32);
                        rt_fp4_quant_dequant_ue8m0_inplace_kernel<<<(iq_blks + 3) / 4, 128, 0, stream_>>>(
                            d_iq_, M_q * kIndexHeads, kIndexHeadDim);
                    }
                    // 4-Query Shared-K Register-Q TC Indexer (4x less idx_k L2 BW!) when M_q >= 64 & single-slot full-scan;
                    // otherwise 2-stage TC (M_q >= 48 or force_prefill_kernels) or Split-K (M_q < 48)!
                    const bool idx_same_slot = is_prefill_idx && is_full_scan_layer && all_same_slot_q;
                    if (layer_id == kCandidateSourceLayer) {
                        launch_prefill_mxf4_full_indexer(
                            nullptr, d_iw_, d_slot_q, d_pos_q, d_topk_q, d_topk_n_q, d_cand_blk_q, d_cand_cnt_q,
                            M_q, -1, kv_cap_prechecked_ ? lctx_ws_max_c_len_ : max_c_len_q,
                            max_c_len_q * ratio, layer_id, src_idx, ratio, stream_);
                    } else if (idx_same_slot) {
                        if (!try_launch_idx_q8(d_slot_q, d_pos_q, d_topk_q, d_topk_n_q, d_cand_blk_q, d_cand_cnt_q, M_q)) {
                            rt_csa2_indexer_q4_tc_kernel<<<(M_q + 3) / 4, 256, 49664, stream_>>>(
                                d_iq_, d_iw_, d_slot_q, d_pos_q,
                                kv_pool_.d_page_tables(), kv_pool_.d_idx_k_pool(), kv_pool_.d_idx_k_packed_pool(),
                                d_topk_q, d_topk_n_q, d_cand_blk_q, d_cand_cnt_q,
                                M_q, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot());
                        }
                    } else {
                        const int idx_splits = (M_q >= 48 || force_prefill_kernels) ? 1 : std::min(48, std::max(1, 48 / M_q));
                        rt_csa2_indexer_tc_kernel<<<dim3(idx_splits, M_q), 256, 40960, stream_>>>(
                            d_iq_, d_iw_, d_slot_q, d_pos_q,
                            kv_pool_.d_page_tables(), kv_pool_.d_idx_k_pool(), kv_pool_.d_idx_k_packed_pool(),
                            d_topk_q, d_topk_n_q, d_cand_blk_q, d_cand_cnt_q,
                            d_idx_split_val_, d_idx_split_idx_, d_idx_split_cnt_,
                            M_q, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(), idx_splits);
                        if (idx_splits > 1) {
                            rt_csa2_indexer_split_merge_kernel<<<M_q, 256, 0, stream_>>>(
                                d_idx_split_val_, d_idx_split_idx_, d_idx_split_cnt_, d_pos_q,
                                d_topk_q, d_topk_n_q, d_cand_blk_q, d_cand_cnt_q,
                                M_q, layer_id, ratio, idx_splits);
                        }
                    }
                }
            }

            // Pre-resolve top-512 physical KV row indices ONCE per index-source layer for decode reuse!
            p15k_phys_topk_ptr_ = nullptr;
            p15k_phys_resolved_src_ = -1;
            if (places_done) {
                topk_phys_resolved_src_ = src_idx;
            } else if (use_longctx && !sp_active && M_q == M && M_q > 0 && M_q <= topk_phys_cap_ && d_topk_phys_ != nullptr) {
                const bool resolve_pdl =
                    (!forward_is_prefill_) && (!force_prefill_kernels) &&
                    ds41::decode_fused::attn_pdl_enabled(M);
                ds41::longctx::launch_resolve_topk_phys_rows(
                    d_topk_q, d_topk_n_q, d_slot_q, kv_pool_.d_page_tables(), d_topk_phys_,
                    M_q, src_idx, kv_pool_.max_pages_per_slot(), stream_,
                    resolve_pdl);
                topk_phys_resolved_src_ = src_idx;
            } else {
                topk_phys_resolved_src_ = -1;
                cqsp64_phys_resolved_src_ = -1;
            }
            if (op_prof_) prof_end(op_prof_->attn_idx_ms);
            tp2_trace_stage(PfStage::Index, layer_id);
        }
    }

    // 4. Exact Sparse Blackwell TC FlashAttention over SWA-128 + CSA2 Top-512 + Learned attn_sink
    const bool ring_wait_l2pf_active = env_ring_wait_l2pf() && static_cast<bool>(comm_.set_next_l2_prefetch);
    prof_start();
    const int head_base = tp_shard.head_off(lw.attn_sharded_in_pack);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    bool o_act_fp8_fused = false;
    bool ring_committed_in_attn = false;
    const bool can_fuse_ring_commit =
        env_attn_fuse_ring_commit() && (!sp_active) && (!use_enc_cqsp64) &&
        (!kv_pool_.staged_spec_active()) &&
        (M_q == M) && (M >= 1 && M <= kSwaWindow);
    const bool allow_serial3_m16 = env_attn_serial3_m16();
    // (live task-5588 fix): Widen BINV FlashAttention from M<=384 -> M<=1024 (sliced @ 384 rows,
    // fixed_splits = (ratio>0 ? 3 : 1)) so 8/16-way batched prefill (M=472, 720, 944) stays 0-ULP identical to M=1!
    const bool lctx_flash_binv =
        (env_batch_invariant_exact() > 0) && (!force_prefill_kernels) &&
        (M >= 1 && M <= 1024) && (M_q >= 1 && M_q <= 1024);
    const bool lctx_flash_fast =
        (env_batch_invariant_exact() == 0) && (!force_prefill_kernels) &&
        (M >= 1 && M <= kDecodeGraphMaxM) && (M_q >= 1 && M_q <= kDecodeGraphMaxM);
    const bool use_lctx_flash_decode =
        (lctx_flash_binv || lctx_flash_fast) &&
        ((H_local & 7) == 0) && env_longctx_opt() &&
        (kv_pool_.d_comp_kv_fp4_pool() != nullptr || ratio == 0);
    const bool use_cqsp_v2 =
        (!use_lctx_flash_decode) && (ds41::tp::num_head16_windows(H_local) > 0) &&
        (M_q >= 24 || force_prefill_kernels ||
         (env_batch_invariant_exact() > 0 && (kv_pool_.d_comp_kv_fp4_pool() != nullptr || ratio == 0)));
    const bool p15k_flash = !use_lctx_flash_decode && use_cqsp_v2 && p13d_on && (M_q > 128 || force_prefill_kernels);
    if (rope_in_flash && !use_any_cqsp64 && !p15k_flash) { // no other flash attention kernel applies it
        rt_prefill_rope_tail64_bf16_kernel<<<(M_q + 7) / 8, dim3(32, 8), 0, stream_>>>(
            d_q_local_, d_pos_q, freqs32, M_q, H_local, kHeadDim, false);
        rope_in_flash = false;
    }

    // The bulk opt-in alone covers only Z2B blobs. Raw FP8 still requires DS41_ATTN_WINDOW_L2PF.
    const bool line_l2pf = ds41::p20bd::env_attn_window_l2pf();
    const bool bulk_l2pf = ds41::p20bd::env_z2b_bulk_l2_prefetch();
    // Bounded so a slow pace or a large budget cannot hold s_aux_ past the window (the shared
    // expert's W2 runs on s_aux_ later in the layer); the defaults are below it.
    const int attn_l2pf_ctas = ds41::p20bd::env_attn_l2pf_ctas(tp_policy_.long_core_l2pf);
    const size_t attn_l2pf_cap = ds41::p20bd::clamp_attn_l2pf_cap_bytes(
        ds41::p20bd::env_attn_l2pf_cap_bytes(tp_policy_.long_core_l2pf), attn_l2pf_ctas,
        ds41::p20bd::env_attn_l2pf_pace_ns());
    const bool run_attn_window_l2pf = ds41::p20bd::should_launch_attn_window_l2pf(
        line_l2pf || bulk_l2pf,
        force_prefill_kernels, sp_active, use_enc_cqsp64, use_lctx_flash_decode,
        M_q, ds41::p20bd::env_attn_l2pf_max_m(),
        (s_aux_ != nullptr && ev_l2pf_trigger_ != nullptr), attn_l2pf_cap);
    // Stage B W4 (`@hackenschere` 0135): RAII side-stream join guard spans the entire
    // FlashAttention window so L2PF stays 100% overlapped during FlashAttention AND
    // always joins back onto `stream_` on ANY early error return!
    SideStreamEventJoinGuard attn_l2pf_join_guard(
        stream_, s_aux_, ev_l2pf_trigger_, ev_aux_idle_, &aux_stream_used_);
    if (run_attn_window_l2pf) {
        const int group_base_pf  = tp_shard.group_off(lw.attn_sharded_in_pack);
        const int wob_col_off_pf = tp_shard.wo_b_col_off(lw.wo_b.cols);
        const void* woa_pf_ptr   = nullptr;
        size_t      woa_pf_bytes = 0u;
        bool        woa_is_z2b   = false;
        if (z2b_bridge_ && z2b_bridge_->wo_a_prefetch_span(
                layer_id, M_q, kOLoraRank, 4096, o_groups_local, group_base_pf * kOLoraRank,
                woa_pf_ptr, woa_pf_bytes)) {
            woa_is_z2b = true;
        } else if (line_l2pf && lw.wo_a.valid() && !lw.wo_a.packed_only && lw.wo_a.cols == 4096) {
            const int woa_row_off_pf = group_base_pf * kOLoraRank;
            if (woa_row_off_pf >= 0 && woa_row_off_pf + o_mid_local_dim <= lw.wo_a.rows) {
                woa_pf_ptr   = lw.wo_a.weight + static_cast<size_t>(woa_row_off_pf) * lw.wo_a.cols;
                woa_pf_bytes = static_cast<size_t>(o_mid_local_dim) * lw.wo_a.cols;
            }
        }
        const void* wob_pf_ptr   = nullptr;
        size_t      wob_pf_bytes = 0u;
        bool        wob_is_z2b   = false;
        if (z2b_bridge_ && z2b_bridge_->wo_b_prefetch_span(
                layer_id, M_q, kHiddenSize, o_mid_local_dim, wob_col_off_pf,
                wob_pf_ptr, wob_pf_bytes)) {
            wob_is_z2b = true;
        } else if (line_l2pf && lw.wo_b.valid() && !lw.wo_b.packed_only && lw.wo_b.rows == kHiddenSize && lw.wo_b.cols == o_mid_local_dim && !lw.wo_b.cut_cols) {
            wob_pf_ptr   = lw.wo_b.weight;
            wob_pf_bytes = static_cast<size_t>(lw.wo_b.rows) * lw.wo_b.cols;
        }
        const auto pf_plan = ds41::p20bd::plan_attn_window_l2pf_spans(
            woa_pf_ptr, woa_pf_bytes, woa_is_z2b,
            wob_pf_ptr, wob_pf_bytes, wob_is_z2b,
            attn_l2pf_cap);
        if (pf_plan.valid()) {
            if (attn_l2pf_join_guard.fork()) {
                ds41::p20bd::cuda::launch_attn_window_l2pf(
                    pf_plan,
                    attn_l2pf_ctas,
                    ds41::p20bd::env_attn_l2pf_pace_ns(),
                    s_aux_, bulk_l2pf, l2pf_windows::w3_evict_normal());
            }
        }
    } else if (!ring_wait_l2pf_active && !force_prefill_kernels && M_q >= 2 && M_q <= 16 && env_l2pf() && s_aux_ != nullptr && weights_->world_size() > 1 && lw.wo_a.valid()) {
        const void* woa_ptr = nullptr;
        size_t woa_bytes = 0u;
        if (!z2b_bridge_ || !z2b_bridge_->wo_a_prefetch_span(layer_id, M_q, kOLoraRank, 4096, o_groups_local,
                                                             tp_shard.group_off(lw.attn_sharded_in_pack) * kOLoraRank, woa_ptr, woa_bytes)) {
            woa_ptr   = lw.wo_a.packed_only ? nullptr : static_cast<const uint8_t*>(lw.wo_a.weight);
            woa_bytes = static_cast<size_t>(lw.wo_a.rows) * lw.wo_a.cols;
        }
        woa_bytes = std::min<size_t>(woa_bytes, 1024ULL * 1024);
        if (woa_ptr && attn_l2pf_join_guard.fork()) {
            rt_l2_prefetch_paced_kernel<<<1, 32, 0, s_aux_>>>(static_cast<const uint8_t*>(woa_ptr), woa_bytes, 16u);
        }
    }
    if (use_any_cqsp64) {
        // Pillar 2 + Phys Cache + Decoder Cyclic-4 CQSP-64:
        // Token-Owner 64-head FlashAttention (4x less CSA2 FP4 + SWA KV reads, 0-ULP exact!)
        const int m_fa_cq = use_dec_cqsp64 ? M_sp_q : M_sp;
        if (m_fa_cq > 0) {
            const int32_t* slot_fa_cq = use_dec_cqsp64 ? (d_c4_slot_sp_ + delta_sp_r) : (d_slot_ids_ + sp_ro);
            const int32_t* pos_fa_cq  = use_dec_cqsp64 ? (d_c4_pos_sp_ + delta_sp_r) : (d_positions_ + sp_ro);
            const int32_t* topk_fa_cq   = d_comp_topk_ + sp_ro * kIndexTopK;
            const int32_t* topk_n_fa_cq = d_comp_topk_n_ + sp_ro;
            const int l_now_c4 = use_dec_cqsp64 ? ds41::cyclic4_ced::c4_l_start(c4_q_off, R, sp_ranks()) : 0;
            if (use_dec_cqsp64 && ratio > 0) {
                const int tk_off = l_now_c4 - c4_local_topk_l0_;
                topk_fa_cq   = c4_local_topk_ptr_ + static_cast<size_t>(tk_off) * kIndexTopK;
                topk_n_fa_cq = c4_local_topk_n_ptr_ + tk_off;
            }
            const int32_t* cq_phys_ptr = nullptr;
            if (env_cqsp64_phys_cache() && ratio > 0 && src_idx >= 0 &&
                kv_pool_.d_comp_kv_fp4_pool() != nullptr &&
                ensure_cqsp64_phys_cache(m_fa_cq, err_out)) {
                if (use_dec_cqsp64) {
                    const int idx_src_l = index_source_for_layer(layer_id);
                    if (is_index_source_layer(layer_id)) {
                        ds41::longctx::lctx_resolve_topk_phys_rows_kernel<<<m_fa_cq, 256, 0, stream_>>>(
                            topk_fa_cq, topk_n_fa_cq, slot_fa_cq, kv_pool_.d_page_tables(),
                            d_cqsp64_topk_phys_, m_fa_cq, src_idx, kv_pool_.max_pages_per_slot());
                        c4_phys_l0_        = l_now_c4;
                        c4_phys_m_sp_      = m_fa_cq;
                        c4_phys_src_layer_ = layer_id;
                        cqsp64_phys_resolved_src_ = -1;
                        p15k_phys_topk_ptr_ = nullptr;
                        p15k_phys_resolved_src_ = -1;
                    }
                    if (c4_phys_src_layer_ == idx_src_l) {
                        const int p_off = l_now_c4 - c4_phys_l0_;
                        if (p_off >= 0 && p_off + m_fa_cq <= c4_phys_m_sp_) {
                            cq_phys_ptr = d_cqsp64_topk_phys_ + static_cast<size_t>(p_off) * kIndexTopK;
                        }
                    }
                } else {
                    if (is_index_source_layer(layer_id)) {
                        ds41::longctx::lctx_resolve_topk_phys_rows_kernel<<<m_fa_cq, 256, 0, stream_>>>(
                            topk_fa_cq, topk_n_fa_cq, slot_fa_cq, kv_pool_.d_page_tables(),
                            d_cqsp64_topk_phys_, m_fa_cq, src_idx, kv_pool_.max_pages_per_slot());
                        cqsp64_phys_resolved_src_ = src_idx;
                        cqsp64_phys_resolved_m_sp_ = m_fa_cq;
                        c4_phys_src_layer_ = -1;
                        p15k_phys_topk_ptr_ = nullptr;
                        p15k_phys_resolved_src_ = -1;
                    }
                    if (cqsp64_phys_resolved_src_ == src_idx && cqsp64_phys_resolved_m_sp_ == m_fa_cq) {
                        cq_phys_ptr = d_cqsp64_topk_phys_;
                    }
                }
            }
            const EncCqsp64LayerWeights& enc_lw = enc_cqsp64_layers_[static_cast<size_t>(layer_id)];
            const int cq_inline_win_p0 = use_dec_cqsp64 ? dec_cq_win_p0 : eff_inline_win_p0;
            // Block SP owns a contiguous query span. Cyclic-4 queries do not.
            const bool reuse_swa = use_enc_cqsp64 && cq_inline_win_p0 >= 0 &&
                ds41::prefill_cqsp64::env_cqsp64_all_chunks() &&
                ds41::prefill_cqsp64::env_cqsp64_swa_bf16_reuse();
            if (reuse_swa) {
                ds41::prefill_cqsp64::prepare_swa_bf16(
                    kv_mxfp8_all, d_kv_win_cur_, int(sp_ro), m_fa_cq, stream_);
            }
            const float2* inv_rope_tab = (!use_dec_cqsp64)
                ? get_or_build_cqsp64_inv_rope_tab(pos_fa_cq, m_fa_cq, freqs32)
                : nullptr;
            if (!check_cuda(ds41::prefill_cqsp64::launch_prefill_csa2_flash_attn_cqsp64(
                d_q_local_, kv_mxfp8_all, nullptr, kv_pool_.d_win_ring(),
                (cq_inline_win_p0 >= 0) ? nullptr : (d_batch_win_prev_ + sp_ro * kSwaWindow),
                kv_pool_.d_comp_kv_fp4_pool(), kv_pool_.d_page_tables(),
                topk_fa_cq, topk_n_fa_cq,
                slot_fa_cq, pos_fa_cq,
                enc_lw.attn_sink.data, enc_lw.attn_sink.dtype, freqs32,
                /*O_sp=*/nullptr, d_act_fp8_, d_act_scale_, attn_scale,
                m_fa_cq, layer_id, kv_pool_.num_layers(), src_idx, ratio,
                kv_pool_.max_pages_per_slot(), stream_, 0, cq_inline_win_p0, cq_phys_ptr,
                -999, reuse_swa ? d_kv_win_cur_ : nullptr, rope_in_flash, -1, inv_rope_tab), "CQSP64 flash", err_out)) return false;
        }
        o_act_fp8_fused = true;
        rope_in_flash = false;
    } else if (ds41::prefill_cqsp64::one_rank_flash_ok({p15k_flash, one_rank_kv_ready, sp_active, rope_in_flash})) {
        const bool csa2 = ratio > 0 && src_idx >= 0;
        if (csa2) {
            ds41::longctx::lctx_resolve_topk_phys_rows_kernel<<<M, 256, 0, stream_>>>(
                d_topk_q, d_topk_n_q, d_slot_q, kv_pool_.d_page_tables(), one_rank_topk, M, src_idx,
                kv_pool_.max_pages_per_slot());
        }
        const float2* inv_rope_tab = get_or_build_cqsp64_inv_rope_tab(d_pos_q, M, freqs32);
        if (!check_cuda(ds41::prefill_cqsp64::launch_prefill_csa2_flash_attn_cqsp64(
                d_q_local_, one_rank_kv, nullptr, kv_pool_.d_win_ring(), /*batch_win_prev_sp=*/nullptr,
                csa2 ? kv_pool_.d_comp_kv_fp4_pool() : nullptr, kv_pool_.d_page_tables(), d_topk_q, d_topk_n_q,
                d_slot_q, d_pos_q, lw.attn_sink.data, lw.attn_sink.dtype, freqs32,
                /*O_sp=*/nullptr, d_act_fp8_, d_act_scale_, attn_scale,
                M, layer_id, kv_pool_.num_layers(), src_idx, ratio, kv_pool_.max_pages_per_slot(), stream_,
                /*q_per_cta_override=*/0, eff_inline_win_p0, csa2 ? one_rank_topk : nullptr,
                /*qtiled_mode_override=*/-999, /*swa_bf16=*/nullptr, rope_in_flash, -1, inv_rope_tab), "CQSP64 flash, one rank", err_out)) {
            return false;
        }
        o_act_fp8_fused = true;
        rope_in_flash = false;
    } else if (use_lctx_flash_decode) {
        // Strictly decode-only: gate on true decode (!forward_is_prefill_), total batch M <= 16
        // (<= 32 with DS41_DECODE_M32_FAST bit 4), and non-prefill/non-SP so small prompts and
        // multi-slice prefill tails stay untouched.
        const bool flash_decode_pdl =
            (!forward_is_prefill_) && (!force_prefill_kernels) && (!sp_active) && (M_q == M) &&
            ds41::decode_fused::attn_pdl_enabled(M);
        if (env_batch_invariant_exact() > 0) {
            // Strict 0-ULP batch-invariant M=1..1024: USE_P_HI_LO=false, fixed num_splits=(ratio>0 ? 3 : 1),
            // sliced in <=384-row chunks (ZERO extra VRAM, 0/5120 & 0/32320 diffs across M=1..1024!).
            const int fixed_splits = (ratio > 0) ? 3 : 1;
            const int slice_cap = std::min(384, std::max(1, topk_phys_cap_));
            int max_pos_batch = 0;
            for (int m = 0; m < M_q; ++m) max_pos_batch = std::max(max_pos_batch, h_pos_q[m]);
            const int eff_max_pos_binv = (max_pos_batch >= 16384) ? 16384 : 64;
            for (int m0 = 0; m0 < M_q; m0 += slice_cap) {
                const int mc = std::min(slice_cap, M_q - m0);
                const int32_t* phys_rows =
                    (ratio > 0 && src_idx >= 0 && topk_phys_resolved_src_ == src_idx &&
                     m0 == 0 && M_q == M && M_q <= topk_phys_cap_)
                        ? d_topk_phys_
                        : nullptr;
                const bool slice_can_commit = can_fuse_ring_commit && (m0 == 0) && (mc == M);
                ds41::longctx::launch_flash_decode_cqsp_splitk<false>(
                    d_q_local_ + static_cast<size_t>(m0) * H_local * kHeadDim,
                    d_kv_win_cur_, kv_pool_.d_win_ring(),
                    d_win_prev_q ? (d_win_prev_q + static_cast<size_t>(m0) * kSwaWindow) : nullptr,
                    kv_pool_.d_comp_kv_fp4_pool(), kv_pool_.d_comp_kv_pool(), kv_pool_.d_page_tables(),
                    d_topk_q + static_cast<size_t>(m0) * kIndexTopK,
                    d_topk_n_q + m0,
                    phys_rows,
                    d_slot_q + m0,
                    d_pos_q + m0,
                    lw.attn_sink.data, lw.attn_sink.dtype, freqs32,
                    /*O_local=*/nullptr,
                    d_act_fp8_ + static_cast<size_t>(m0) * H_local * kHeadDim,
                    d_act_scale_ + static_cast<size_t>(m0) * H_local * (kHeadDim / 32),
                    d_flash_split_o_, d_flash_split_ml_, attn_scale,
                    mc, H_local, head_base, layer_id, kv_pool_.num_layers(), src_idx, ratio,
                    kv_pool_.max_pages_per_slot(), eff_max_pos_binv, /*num_splits_override=*/fixed_splits, stream_,
                    eff_inline_win_p0, kv_pool_.d_slot_swa_src(), 0,
                    allow_serial3_m16,
                    slice_can_commit ? kv_pool_.d_win_ring() : nullptr,
                    slice_can_commit ? &ring_committed_in_attn : nullptr,
                    flash_decode_pdl);
            }
        } else {
            const int32_t* phys_rows =
                (ratio > 0 && src_idx >= 0 && topk_phys_resolved_src_ == src_idx && M_q == M && M_q <= topk_phys_cap_)
                    ? d_topk_phys_
                    : nullptr;
            // Full Split-K CQSP-v2 with P_HI_LO + pre-resolved d_topk_phys_ (aligned to DecodeGraphKey::short_ctx & >=16K!)
            int max_pos_batch = 0;
            for (int m = 0; m < M_q; ++m) max_pos_batch = std::max(max_pos_batch, h_pos_q[m]);
            const int eff_max_pos = (max_pos_batch < 32) ? 0 : ((max_pos_batch >= 16384) ? 16384 : 64);
            ds41::longctx::launch_flash_decode_cqsp_splitk<true>(
                d_q_local_, d_kv_win_cur_, kv_pool_.d_win_ring(), d_win_prev_q,
                kv_pool_.d_comp_kv_fp4_pool(), kv_pool_.d_comp_kv_pool(), kv_pool_.d_page_tables(),
                d_topk_q, d_topk_n_q, phys_rows,
                d_slot_q, d_pos_q,
                lw.attn_sink.data, lw.attn_sink.dtype, freqs32,
                /*O_local=*/nullptr, d_act_fp8_, d_act_scale_,
                d_flash_split_o_, d_flash_split_ml_, attn_scale,
                M_q, H_local, head_base, layer_id, kv_pool_.num_layers(), src_idx, ratio,
                kv_pool_.max_pages_per_slot(), eff_max_pos, /*num_splits_override=*/0, stream_,
                eff_inline_win_p0, kv_pool_.d_slot_swa_src(), 0,
                allow_serial3_m16,
                can_fuse_ring_commit ? kv_pool_.d_win_ring() : nullptr,
                can_fuse_ring_commit ? &ring_committed_in_attn : nullptr,
                flash_decode_pdl);
        }
        o_act_fp8_fused = true;
    } else if (use_cqsp_v2) {
        if (p15k_flash) {
            // HalfQ-in-regs + un-aliased smRed 2-CTA/SM FlashAttention
            // + shared physical page-table cache across 4-layer L20..L39 index groups (0-ULP!)
            const int32_t* p15k_phys_ptr = nullptr;
            if (env_cqsp64_phys_cache() && ratio > 0 && src_idx >= 0 && M_q > 0 &&
                kv_pool_.d_comp_kv_fp4_pool() != nullptr &&
                ensure_cqsp64_phys_cache(M_q, err_out)) {
                if (is_index_source_layer(layer_id)) {
                    ds41::longctx::lctx_resolve_topk_phys_rows_kernel<<<M_q, 256, 0, stream_>>>(
                        d_topk_q, d_topk_n_q, d_slot_q, kv_pool_.d_page_tables(),
                        d_cqsp64_topk_phys_, M_q, src_idx, kv_pool_.max_pages_per_slot());
                    p15k_phys_topk_ptr_     = d_topk_q;
                    p15k_phys_topk_rows_    = M_q;
                    p15k_phys_resolved_src_ = src_idx;
                    cqsp64_phys_resolved_src_ = -1;
                }
                if (p15k_phys_resolved_src_ == src_idx && p15k_phys_topk_ptr_ != nullptr &&
                    d_topk_q >= p15k_phys_topk_ptr_) {
                    const ptrdiff_t elem_diff = d_topk_q - p15k_phys_topk_ptr_;
                    const ptrdiff_t row_diff  = elem_diff / kIndexTopK;
                    if ((elem_diff % kIndexTopK) == 0 && row_diff + M_q <= p15k_phys_topk_rows_) {
                        p15k_phys_ptr = d_cqsp64_topk_phys_ + row_diff * kIndexTopK;
                    }
                }
            }
            if (!check_cuda(ds41::prefill_p15k::launch_p15k_csa2_flash_attn_opt(
                    d_q_local_, d_kv_win_cur_, kv_pool_.d_win_ring(), d_win_prev_q,
                    kv_pool_.d_comp_kv_fp4_pool(), kv_pool_.d_page_tables(),
                    d_topk_q, d_topk_n_q,
                    d_slot_q, d_pos_q,
                    lw.attn_sink.data, lw.attn_sink.dtype,
                    freqs32,
                    /*O_local=*/nullptr, d_act_fp8_, d_act_scale_,
                    attn_scale,
                    M_q, H_local, head_base, layer_id, kv_pool_.num_layers(), src_idx, ratio,
                    kv_pool_.max_pages_per_slot(), stream_,
                    eff_inline_win_p0, p15k_phys_ptr, rope_in_flash),
                    "launch_p15k_csa2_flash_attn_opt", err_out)) {
                return false;
            }
            rope_in_flash = false;
        } else {
            // Stage B W4 (Carsen Klock / RAD `rad_dsv41_mqa_multi.cu`, MIT):
            // Dispatch `HB=4` (HEADS_PER_CTA=4) for low-CTA multi-user MQA when `(H_local/8)*M < sm_count`
            // (at WORLD=2 H_local=32, HB=4 yields 8 CTAs/user -> saturates all 48 GB10 SMs by M=6, 0-ULP!).
            const int hb_choice = dsa_w4::select_mqa_heads_per_cta(
                H_local, M_q, sm_count_, dsa_w4::env_mqa_hb4_enabled());
            if (hb_choice == 4 && (H_local % 4) == 0) {
                rt_csa2_swa_flash_attn_cqsp_v2_kernel<4><<<dim3(H_local / 4, M_q), 128, 50176, stream_>>>(
                    d_q_local_, d_kv_win_cur_, kv_pool_.d_win_ring(), d_win_prev_q,
                    kv_pool_.d_comp_kv_fp4_pool(), kv_pool_.d_page_tables(),
                    d_topk_q, d_topk_n_q,
                    d_slot_q, d_pos_q,
                    lw.attn_sink.data, lw.attn_sink.dtype,
                    freqs32,
                    /*O_local=*/nullptr, d_act_fp8_, d_act_scale_,
                    attn_scale,
                    M_q, H_local, head_base, layer_id, kv_pool_.num_layers(), src_idx, ratio,
                    kv_pool_.max_pages_per_slot(), eff_inline_win_p0, kv_pool_.d_slot_swa_src());
            } else {
                // CQSP-64 v2 Register-Score K_TILE=32 4-Warp TRUE 2-CTA/SM (50,176 B = 49 KiB exact) + Exact 288B FP4 CSA2 KV!
                for (int i = 0; i < ds41::tp::num_head16_windows(H_local); ++i) {
                    const auto hw = ds41::tp::head16_window(H_local, i);
                    const size_t d0 = static_cast<size_t>(hw.first) * kHeadDim;
                    auto kernel = hw.heads == 16 ? rt_csa2_swa_flash_attn_cqsp_v2_kernel<16> : rt_csa2_swa_flash_attn_cqsp_v2_kernel<8>;
                    kernel<<<dim3(hw.tiles, M_q), 128, 50176, stream_>>>(
                        d_q_local_ + d0, d_kv_win_cur_, kv_pool_.d_win_ring(), d_win_prev_q,
                        kv_pool_.d_comp_kv_fp4_pool(), kv_pool_.d_page_tables(),
                        d_topk_q, d_topk_n_q,
                        d_slot_q, d_pos_q,
                        lw.attn_sink.data, lw.attn_sink.dtype,
                        freqs32,
                        /*O_local=*/nullptr, d_act_fp8_ + d0, d_act_scale_ + d0 / 32,
                        attn_scale,
                        M_q, H_local, head_base + hw.first, layer_id, kv_pool_.num_layers(), src_idx, ratio,
                        kv_pool_.max_pages_per_slot(), eff_inline_win_p0, kv_pool_.d_slot_swa_src());
                }
            }
        }
        o_act_fp8_fused = true;
    } else if (static_cast<size_t>(M_q) * H_local * kHeadDim * sizeof(__nv_bfloat16) > o_local_bytes_) {
        // The two kernels below are for a few rows, or for a chunk with every faster one switched off.
        if (err_out) *err_out = "attention output of " + std::to_string(M_q) + " rows does not fit, set DS41_SCRATCH_FIT=0";
        return false;
    } else if ((H_local & 15) == 0) {
        int flash_splits = 1;
        if (M_q <= 2)       flash_splits = 16;
        else if (M_q <= 6)  flash_splits = 8;
        else if (M_q <= 16) flash_splits = 4;
        else if (M_q <= 32) flash_splits = 2;
        // Clamp split count if max_pos is tiny (avoid unnecessary split merge at short ctx <= 32)
        int max_pos_batch = 0;
        for (int m = 0; m < M_q; ++m) max_pos_batch = std::max(max_pos_batch, h_pos_q[m]);
        if (max_pos_batch < 32) flash_splits = 1;

        rt_csa2_swa_flash_attn_tc_kernel<<<dim3(flash_splits, H_local / 16, M_q), 256, 0, stream_>>>(
            d_q_local_, d_kv_win_cur_, kv_pool_.d_win_ring(), d_win_prev_q,
            kv_pool_.d_comp_kv_pool(), kv_pool_.d_page_tables(),
            d_topk_q, d_topk_n_q,
            d_slot_q, d_pos_q,
            lw.attn_sink.data, lw.attn_sink.dtype,
            d_o_local_, d_flash_split_o_, d_flash_split_ml_, attn_scale,
            M_q, H_local, head_base, layer_id, kv_pool_.num_layers(), src_idx, ratio,
            kv_pool_.max_pages_per_slot(), flash_splits, kv_pool_.d_comp_kv_fp4_pool(), eff_inline_win_p0,
            kv_pool_.d_slot_swa_src());
        if (flash_splits > 1) {
            // Pass 7A-v2: ZERO-SMEM fused Split-Merge + Inverse Tail-64 RoPE + Block-32 MXFP8 Quant!
            rt_csa2_flash_split_merge_kernel<<<dim3(H_local, M_q), 256, 0, stream_>>>(
                d_flash_split_o_, d_flash_split_ml_, /*O_local=*/nullptr, M_q, H_local, flash_splits,
                d_pos_q, freqs32, d_act_fp8_, d_act_scale_);
            o_act_fp8_fused = true;
        }
    } else {
        rt_csa2_swa_flash_attn_kernel<<<dim3((H_local + 3) / 4, M_q), dim3(32, 4), 0, stream_>>>(
            d_q_local_, d_kv_win_cur_, kv_pool_.d_win_ring(), d_win_prev_q,
            kv_pool_.d_comp_kv_pool(), kv_pool_.d_comp_kv_fp4_pool(), kv_pool_.d_page_tables(),
            d_topk_q, d_topk_n_q,
            d_slot_q, d_pos_q,
            lw.attn_sink.data, lw.attn_sink.dtype,
            d_o_local_, attn_scale,
            M_q, H_local, head_base, layer_id, kv_pool_.num_layers(), src_idx, ratio, kv_pool_.max_pages_per_slot(),
            eff_inline_win_p0, kv_pool_.d_slot_swa_src());
    }

    if (rope_in_flash) { // cannot happen: a kernel above ran without the RoPE of Q, so its output is wrong
        if (err_out) *err_out = "flash attention without the RoPE of Q in layer " + std::to_string(layer_id);
        return false;
    }

    l20_tap_window(layer_id, h_slot_ids, h_positions, M, kv_mxfp8_all, d_kv_win_cur_);
    // Commit current batch sliding-window KV (all M = W_in(L) rows!) into ring buffer AFTER attention finishes!
    // Skipped when already fused into `lctx_csa2_flash_split_merge_kernel` (`hd == 0`, 0-ULP exact!).
    if (!ring_committed_in_attn) {
        if (kv_pool_.staged_spec_active()) {
            if (use_any_cqsp64) {
                ds41::prefill_cqsp64::rt_kv_win_mxfp8_dequant_to_bf16_kernel<<<(M + 7) / 8, 256, 0, stream_>>>(
                    kv_mxfp8_all, d_kv_win_cur_, M);
            }
            rt_kv_win_stage_write_kernel<<<dim3(1, M), 64, 0, stream_>>>(
                d_kv_win_cur_, kv_pool_.d_staged_win(), M, layer_id, ds41::staged_swa::kMaxStagedRows);
        } else {
            int win_commit_contig = (M > 1) ? 1 : 0;
            if (win_commit_contig && M > kSwaWindow) {
                const int s0 = h_slot_ids[0];
                const int p0 = h_positions[0];
                for (int i = 1; i < M; ++i) {
                    if (h_slot_ids[i] != s0 || h_positions[i] != p0 + i) {
                        win_commit_contig = 0;
                        break;
                    }
                }
            }
            if (use_any_cqsp64) {
                if (win_commit_contig && M > kSwaWindow && env_prefill_opt_enabled()) {
                    ds41::prefill_cqsp64::rt_prefill_kv_win_ring_commit_mxfp8_contig_kernel<<<dim3(1, kSwaWindow), 32, 0, stream_>>>(
                        kv_mxfp8_all, d_slot_ids_, d_positions_, kv_pool_.d_win_ring(),
                        M, layer_id, kv_pool_.num_layers());
                } else {
                    ds41::prefill_cqsp64::rt_kv_win_mxfp8_dequant_to_bf16_kernel<<<(M + 7) / 8, 256, 0, stream_>>>(
                        kv_mxfp8_all, d_kv_win_cur_, M);
                    rt_kv_win_ring_commit_kernel<<<dim3((kHeadDim + 255) / 256, M), 256, 0, stream_>>>(
                        d_kv_win_cur_, d_slot_ids_, d_positions_, kv_pool_.d_win_ring(),
                        M, layer_id, kv_pool_.num_layers(), win_commit_contig);
                }
            } else if (win_commit_contig && M > kSwaWindow && env_prefill_opt_enabled()) {
                rt_prefill_kv_win_ring_commit_contig_kernel<<<dim3(1, kSwaWindow), 64, 0, stream_>>>(
                    d_kv_win_cur_, d_slot_ids_, d_positions_, kv_pool_.d_win_ring(),
                    M, layer_id, kv_pool_.num_layers());
            } else {
                rt_kv_win_ring_commit_kernel<<<dim3((kHeadDim + 255) / 256, M), 256, 0, stream_>>>(
                    d_kv_win_cur_, d_slot_ids_, d_positions_, kv_pool_.d_win_ring(),
                    M, layer_id, kv_pool_.num_layers(), win_commit_contig);
            }
        }
    }

    // 5. Inverse RoPE on o_local[..., -64:] (skipped when fused into CQSP-v2 epilogue!)
    if (!o_act_fp8_fused) {
        rt_rope_tail64_bf16_kernel<<<dim3(H_local, M_q), 32, 0, stream_>>>(
            d_o_local_, d_pos_q, freqs32, M_q, H_local, kHeadDim, true);
    }
    // The side stream of the attention-window L2PF is joined at the end of the segment (rejoin_aux_stream_checked): an event
    // wait here would delay `wo_a` until the prefetch is done and keep it from overlapping the flash attention (PDL).
    // One and two nodes still wait here with DS41_ATTN_L2PF_LATE_JOIN=0.
    if (!attn_l2pf_join_guard.join_or_defer(/*join_now=*/tp_policy_.nvme_offload && !ds41::p20bd::env_attn_l2pf_late_join())) {
        if (err_out) *err_out = "attn_window_l2pf side-stream join failed";
        return false;
    }
    stamp_decode(p36a::offset(layer_id, p36a::AttnWoAr));
    if (op_prof_) prof_end(op_prof_->attn_flash_ms);
    tp2_trace_stage(PfStage::Flash, layer_id);

    // 6. Grouped LoRA output projection: wo_a (3D-batched Blackwell MXFP8 MMA!) -> wo_b (MMA!) -> TP4 AllReduce / A2A
    const bool require_fp32 = glp_hc_fold_layer_active(layer_id);
    // DS41_GLP_FUSED: the GLP `o_proj` kernel rounds every input element to BF16 before use, and
    // the FP32 and BF16-AG AllReduce paths share one canonical FP32 sum, so BF16-AG is exact here.
    const bool glp_ar_fp32 = require_fp32 && !env_glp_fused_ag();
    bool sp_wo_a2a_done = false;
    bool wh_wob_armed = false;
    bool wh_wob_armed_high_m = false;
    bool direct_mr_wob_armed = false;
    bool direct_mr_wob_use_rsag = false;
    prof_start();
    if (use_any_cqsp64) {
        // Pillar 2 + Decoder Cyclic-4 CQSP-64:
        // Local 8-group wo_a -> ZERO wo_a2a -> Local Canonical-4 wo_b (Persist2CTA, 125 TF)!
        const int m_wo_cq = use_dec_cqsp64 ? M_sp_q : M_sp;
        if (m_wo_cq > 0) {
            const Fp8WeightView& cq_wo_a = lw.attn_sharded_in_pack ? enc_cqsp64_layers_[static_cast<size_t>(layer_id)].wo_a : lw.wo_a;
            if (!raw_ready()) return false;
            constexpr int o_groups_all = ds41::prefill_cqsp64::kCqsp64OGroupsAll; // 8
            constexpr int o_mid_all    = ds41::prefill_cqsp64::kCqsp64OMidAllDim; // 8192
            constexpr int o_flat_all   = ds41::prefill_cqsp64::kCqsp64OFlatAllDim;// 32768
            uint8_t* mid_fp8 = reinterpret_cast<uint8_t*>(d_o_mid_local_);
            uint8_t* mid_sc  = mid_fp8 + static_cast<size_t>(m_wo_cq) * o_mid_all;
            const bool p13d_woa_cq_ok =
                use_p13d_gemm(m_wo_cq, M) && ((kOLoraRank & 127) == 0) && (cq_wo_a.cols == 4096) &&
                (((reinterpret_cast<uintptr_t>(d_act_scale_) | reinterpret_cast<uintptr_t>(cq_wo_a.scale)) & 1u) == 0u);
            if (p13d_woa_cq_ok &&
                dense_p::try_wo_a(dense, d_act_fp8_, d_act_scale_, cq_wo_a.weight, cq_wo_a.scale, mid_fp8, mid_sc,
                                  m_wo_cq, kOLoraRank, 4096, o_groups_all, 0, o_mid_all, o_mid_all / 32, stream_)) {
            } else if (p13d_woa_cq_ok) {
                if (!check_cuda(ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
                        d_act_fp8_, d_act_scale_, cq_wo_a.weight, cq_wo_a.scale,
                        mid_fp8, mid_sc, m_wo_cq, kOLoraRank, 4096, o_groups_all,
                        o_flat_all, 4096, o_mid_all, kOLoraRank, 0, kOLoraRank, stream_),
                        "launch_prefill_wo_a_quant (cq)", err_out)) return false;
            } else {
                if (!check_cuda(launch_linear_fp8_prequant(
                                    d_act_fp8_, d_act_scale_, cq_wo_a, nullptr, true,
                                    m_wo_cq, kOLoraRank, 4096, 0, 0, stream_,
                                    o_groups_all, o_flat_all, 4096, o_mid_all, kOLoraRank, kOLoraRank,
                                    mid_fp8, mid_sc, false, force_prefill_kernels),
                                "run_attention_sublayer cq wo_a", err_out)) return false;
            }
            tp2_trace_stage(PfStage::WoA, layer_id);
            const bool wob_c4_ok =
                (m_wo_cq >= 16) && (kHiddenSize == 5120) && (lw.wo_b.cols == 8192) &&
                ((ds41::dense_one::bits(lw.wo_b.weight) & 15u) == 0u) &&
                (env_batch_invariant_exact() == 0 || M > 1024 || force_prefill_kernels);
            if (wob_c4_ok &&
                dense_p::try_wo_b(dense, W, mid_fp8, mid_sc, lw.wo_b.weight, lw.wo_b.scale, d_sub_out_bf16_,
                                  m_wo_cq, kHiddenSize, stream_)) {
            } else if (wob_c4_ok) {
                // Reuse dead d_q_local_ (zero extra VRAM!) as 12 MiB L2 scratch so
                // L2-hinted Persist2CTA runs at m_wo_cq < 2048 (PF_4K, CED L20..L36, 8K PP halves) and
                // zero-workspace Smem2S runs at m_wo_cq >= 2048 (GB10 silicon optimal crossover!).
                const size_t q_local_bytes =
                    static_cast<size_t>(cfg_.max_batch_tokens) * H_local * kHeadDim * sizeof(__nv_bfloat16);
                const int p2_mode = env_prefill_wob_persist2cta_mode();
                const bool scratch_ok = (q_local_bytes >= ds41::prefill_wob_canon4::kPersistScratchBytes);
                float* wob_scratch = (p2_mode != 0 && scratch_ok) ? reinterpret_cast<float*>(d_q_local_) : nullptr;
                const auto wob_var = (p2_mode == 1 && wob_scratch != nullptr)
                    ? ds41::prefill_wob_canon4::TileVariant::T128x128_Persist2CTA
                    : ((p2_mode == 0) ? ds41::prefill_wob_canon4::TileVariant::T128x128_Smem2S
                                      : ds41::prefill_wob_canon4::TileVariant::Auto);
                ds41::prefill_wob_canon4::launch_prefill_wob_contig_for_world(
                    W, mid_fp8, mid_sc, lw.wo_b.weight, lw.wo_b.scale, d_sub_out_bf16_,
                    m_wo_cq, kHiddenSize, wob_scratch, stream_, wob_var);
                if (!check_cuda(cudaPeekAtLastError(), "launch_prefill_wob_canon4_contig", err_out)) return false;
            } else {
                const size_t y_q_elems = static_cast<size_t>(m_wo_cq) * kHiddenSize;
                for (int k = 0; k < W; ++k) { // the columns each rank owns outside CQSP-64
                    const auto cols = ds41::tp::o_mid_range(k, W);
                    if (!check_cuda(launch_linear_fp8_prequant(
                                        mid_fp8 + cols.first, mid_sc + cols.first / 32,
                                        lw.wo_b, d_attn_out + static_cast<size_t>(k) * y_q_elems, false,
                                        m_wo_cq, kHiddenSize, static_cast<int>(cols.size()), 0,
                                        static_cast<int>(cols.first), stream_,
                                        1, /*a_row_stride=*/o_mid_all, 0, 0, 0, 0, nullptr, nullptr, false,
                                        force_prefill_kernels || (m_wo_cq <= 8)),
                                    "run_attention_sublayer cq wo_b", err_out)) return false;
                }
                const unsigned int rb = static_cast<unsigned int>(
                    std::min<size_t>(96u, ((y_q_elems >> 2) + 255u) / 256u));
                launch_sp_wob_reduce(W, rb, d_attn_out, d_sub_out_bf16_, y_q_elems, stream_);
            }
        }
        sp_wo_a2a_done = true;
    } else {
        const int o_flat_k = o_groups_local * 4096;
        if (!o_act_fp8_fused) {
            launch_act_quant_mxfp8(d_o_local_, d_act_fp8_, d_act_scale_, M_q, o_flat_k, stream_);
        }

        const int group_base = tp_shard.group_off(lw.attn_sharded_in_pack);
        const int wob_col_off = tp_shard.wo_b_col_off(lw.wo_b.cols);
        const bool fuse_woa_quant = ((M_q > 128) || force_prefill_kernels ||
                                     (!force_prefill_kernels && M_q >= 1 && M_q <= 128 && env_tc_decode_gemv())) &&
                                    ((kOLoraRank & 31) == 0) && ((o_mid_local_dim & 31) == 0) &&
                                    ((ds41::dense_one::bits(lw.wo_a.weight) & 15u) == 0u);
        const int a2a_stride = sp_cyclic4 ? M_sp_q_stride : M_sp_stride;
        const int a2a_m_sp   = sp_cyclic4 ? M_sp_q : M_sp;
        const int a2a_m_pad  = a2a_stride * 4;
        const bool use_sp_wo_a2a =
            fuse_woa_quant && sp_active && (M_q == M || sp_cyclic4) && tp_policy_.even_sp_a2a && env_sp_wo_a2a() &&
            static_cast<bool>(comm_.alltoall_bytes) &&
            (o_mid_local_dim == 2048) && (lw.wo_b.cols == 8192) &&
            (static_cast<size_t>(a2a_m_pad) * kSpWoA2aRowBytes <=
             static_cast<size_t>(cfg_.max_batch_tokens) * H_local * kHeadDim * sizeof(__nv_bfloat16));
        if (fuse_woa_quant) {
            // Safe zero-alias scratch: d_o_mid_local_ (M*2048*2B) holds FP8 [M_q, 2048] + scales at +M_q*2048!
            uint8_t* mid_fp8 = reinterpret_cast<uint8_t*>(d_o_mid_local_);
            uint8_t* mid_sc  = mid_fp8 + static_cast<size_t>(M_q) * o_mid_local_dim;
            const bool p12_woa_ok =
                (!force_prefill_kernels) &&
                ds41::decode_fused::wo_a_in_p12(M_q, sp_active, ds41::decode_fused::wo_a_load_for(
                    ds41::decode_fused::dense_load_mode(), ds41::m32_fast::mask(), M_q, kOLoraRank, 4096,
                    group_base * kOLoraRank, d_act_fp8_, d_act_scale_,
                    lw.wo_a.packed_only ? nullptr : static_cast<const uint8_t*>(lw.wo_a.weight), lw.wo_a.scale)) && // for its alignment
                env_decode_fused() && env_tc_decode_gemv() &&
                (lw.wo_a.cols == 4096);
            const bool p13d_woa_ok =
                (!p12_woa_ok) && use_p13d_gemm(M_q, M) &&
                ((kOLoraRank & 127) == 0) && (lw.wo_a.cols == 4096) &&
                (((reinterpret_cast<uintptr_t>(d_act_scale_) | reinterpret_cast<uintptr_t>(lw.wo_a.scale)) & 1u) == 0u);
            const bool p12_wob_shape_ok =
                (!force_prefill_kernels) && (!use_sp_wo_a2a) && (M_q >= 1) &&
                env_decode_fused() && env_tc_decode_gemv() &&
                ((kHiddenSize & 15) == 0) &&
                ((ds41::dense_one::bits(lw.wo_b.weight) & 15u) == 0u);
            const bool p15k_sp_wo_ok =
                use_sp_wo_a2a && p13d_woa_ok &&
                (!sp_cyclic4 || use_p13d_gemm(a2a_m_sp, M)) &&
                (kHiddenSize == 5120) && (kOLoraRank == 1024) && (o_groups_local == 2) &&
                (lw.wo_b.cols == 8192) && ((ds41::dense_one::bits(lw.wo_b.weight) & 15u) == 0u);
            const bool woa_done = packed_prefill && z2b_bridge_->try_launch_wo_a_fp8(
                layer_id, d_act_fp8_, d_act_scale_, mid_fp8, mid_sc, M_q, kOLoraRank, 4096, o_groups_local, group_base * kOLoraRank,
                /*enable_pdl=*/false, stream_);
            if (!woa_done && (sp_active || force_prefill_kernels || !p12_woa_ok) && !raw_ready()) return false;
            if (p15k_sp_wo_ok) {
                // Fused wo_a->a2a_tx pack (Block-SP & Cyclic-4!) + direct-from-a2a_rx 4-quarter wo_b
                uint8_t* a2a_tx = reinterpret_cast<uint8_t*>(d_q_local_);
                uint8_t* a2a_rx = reinterpret_cast<uint8_t*>(d_o_local_);
                const size_t q_bytes = static_cast<size_t>(a2a_stride) * ds41::prefill_p15k::kSpWoA2aRowBytes;
                if (!sp_cyclic4 &&   // Cyclic-4 scatters the rows
                    dense_p::try_wo_a_a2a(dense, d_act_fp8_, d_act_scale_, lw.wo_a.weight, lw.wo_a.scale, a2a_tx,
                                          M, a2a_stride, group_base * kOLoraRank, stream_)) {
                } else if (!check_cuda(ds41::prefill_p15k::launch_p15k_wo_a_quant_sp_a2a(
                        d_act_fp8_, d_act_scale_, lw.wo_a.weight, lw.wo_a.scale, a2a_tx,
                        sp_cyclic4 ? M_q : M, a2a_stride, kOLoraRank, 4096, o_groups_local,
                        o_flat_k, 4096, group_base * kOLoraRank, kOLoraRank, stream_,
                        sp_cyclic4 ? c4_q_off : -1),
                        "launch_p15k_wo_a_quant_sp_a2a", err_out)) {
                    return false;
                }
                if (op_prof_) prof_end(op_prof_->attn_wo_ms);
                tp2_trace_stage(PfStage::WoA, layer_id);
                if (!run_sp_alltoall_bytes(a2a_tx, a2a_rx, q_bytes, stream_, err_out)) {
                    return false;
                }
                tp2_trace_stage(PfStage::WoExchange, layer_id);
                prof_start();
                if (a2a_m_sp > 0 &&
                    !dense_p::try_wo_b_a2a(dense, a2a_rx, lw.wo_b.weight, lw.wo_b.scale, d_sub_out_bf16_,
                                           a2a_m_sp, a2a_stride, kHiddenSize, stream_)) {
                    if (!check_cuda(ds41::prefill_p15k::launch_p15k_wo_b_sp_a2a_64x128_k128(
                            a2a_rx, lw.wo_b.weight, lw.wo_b.scale, d_sub_out_bf16_,
                            a2a_m_sp, a2a_stride, kHiddenSize, stream_),
                            "launch_p15k_wo_b_sp_a2a_64x128_k128", err_out)) {
                        return false;
                    }
                }
                sp_wo_a2a_done = true;
            } else {
                const bool wh_wob_high_m = (M_q > ds41::comm::kRingWormholeLowMMaxM);
                // Above 128 rows the P12 wo_b runs only as the Wormhole producer, and only with
                // BINV=1, where launch_linear_fp8_prequant takes the kernel with the same bits.
                const bool wob_wide = (M_q > 128);
                const bool use_wormhole_wob =
                    p12_wob_shape_ok && (!wob_wide || env_batch_invariant_exact() > 0) &&
                    (!use_sp_wo_a2a) && (!sp_active) && (!force_prefill_kernels) &&
                    (kHiddenSize == ds41::comm::kRingWormholeHiddenSize) &&
                    tp_policy_.wormhole &&
                    comm_.wormhole_roce_enabled &&
                    (comm_.wormhole_ring_ctrl_dev != nullptr) &&
                    (comm_.wormhole_ring_dev_state != nullptr) &&
                    static_cast<bool>(comm_.wormhole_begin_op) &&
                    static_cast<bool>(comm_.wormhole_finish_allreduce_f32) &&
                    (!skip_allreduce || static_cast<bool>(comm_.wormhole_finish_fused_mhc_epilogue)) &&
                    (d_wormhole_wave_sync_ != nullptr) &&
                    (M_q >= 1) &&
                    (static_cast<size_t>(M_q) * ds41::comm::kRingWormholeHiddenSize <= comm_.graph_max_allreduce_elems) &&
                    ((!wh_wob_high_m && env_wormhole_low_m()) ||
                     (wh_wob_high_m && !require_fp32 && comm_.wormhole_high_m_rsag_enabled && M_q <= ds41::kMaxVerifyRows));
                const bool p12_wob_ok = p12_wob_shape_ok && (!wob_wide || use_wormhole_wob);
                ds41::wormhole::WormholeEpilogueSink wh_wob_sink{};
                if (use_wormhole_wob) {
                    if (!comm_.wormhole_begin_op(M_q, wh_wob_high_m, /*use_pdl=*/false, stream_)) {
                        if (err_out) *err_out = "TP4 Wormhole wo_b begin_op failed";
                        return false;
                    }
                    wh_wob_armed = true;
                    wh_wob_armed_high_m = wh_wob_high_m;
                    wh_wob_sink.ring_ctrl = static_cast<ds41::comm::GpuDirectRingControl*>(comm_.wormhole_ring_ctrl_dev);
                    wh_wob_sink.ring_ds   = static_cast<ds41::comm::GpuRingDevState*>(comm_.wormhole_ring_dev_state);
                    wh_wob_sink.wave_sync = static_cast<ds41::wormhole::WormholeSharedWaveSync*>(d_wormhole_wave_sync_);
                    wh_wob_sink.tx_layout = wh_wob_high_m
                        ? ds41::wormhole::WormholeTxLayout::WAVE_SUBQ_MAJOR
                        : ds41::wormhole::WormholeTxLayout::WAVE_MAJOR;
                } else if (p12_wob_ok && (!use_sp_wo_a2a) && (!sp_active) && (!force_prefill_kernels) &&
                           (kHiddenSize == ds41::comm::kRingWormholeHiddenSize) && tp_policy_.direct_mr &&
                           comm_.decode_direct_mr_enabled && ds41::decode_moe_lpt::decode_direct_mr_enabled() &&
                           (comm_.direct_mr_ring_ctrl_dev != nullptr) &&
                           (comm_.direct_mr_ring_dev_state != nullptr) &&
                           static_cast<bool>(comm_.direct_mr_select_op) &&
                           static_cast<bool>(comm_.direct_mr_finish_allreduce_f32) &&
                           (!skip_allreduce || static_cast<bool>(comm_.direct_mr_finish_fused_mhc_epilogue)) &&
                           (d_wormhole_wave_sync_ != nullptr) &&
                           (M_q >= 1 && M_q <= ds41::tp::wo_b_direct_mr_max_rows(weights_->world_size()))) {
                    uint32_t dmr_op = 0u, dmr_flags = 0u;
                    if (comm_.direct_mr_select_op(
                            static_cast<size_t>(M_q) * kHiddenSize, /*bf16_ag_exact=*/!glp_ar_fp32,
                            comm::RingArSite::Attention, dmr_op, dmr_flags)) {
                        direct_mr_wob_armed = true;
                        direct_mr_wob_use_rsag =
                            (dmr_op == static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND));
                        wh_wob_sink.ring_ctrl       = static_cast<ds41::comm::GpuDirectRingControl*>(comm_.direct_mr_ring_ctrl_dev);
                        wh_wob_sink.ring_ds         = static_cast<ds41::comm::GpuRingDevState*>(comm_.direct_mr_ring_dev_state);
                        wh_wob_sink.wave_sync       = static_cast<ds41::wormhole::WormholeSharedWaveSync*>(d_wormhole_wave_sync_);
                        wh_wob_sink.tx_layout       = ds41::wormhole::WormholeTxLayout::ROW_MAJOR;
                        wh_wob_sink.direct_mr_op    = static_cast<ds41::comm::GpuDirectRingOp>(dmr_op);
                        wh_wob_sink.direct_mr_flags = dmr_flags |
                            p38a::preload_hint(M_q, skip_allreduce, ds41::pdl_epilogue::pdl_enabled_for_m(M_q));
                        wh_wob_sink.direct_mr_1wave = true;
                    }
                }
                if (woa_done) {
                } else if (p12_woa_ok) {
                    if (!use_sp_wo_a2a && !sp_active &&
                        M_q <= static_cast<int>(ds41::z2b::kZ2bWoaMaxM) && z2b_bridge_ &&
                        z2b_bridge_->try_launch_wo_a_fp8(
                            layer_id, d_act_fp8_, d_act_scale_, mid_fp8, mid_sc,
                            M_q, kOLoraRank, 4096, o_groups_local, group_base * kOLoraRank,
                            ds41::decode_fused::decode_pdl_enabled(M_q), stream_)) {
                        wo_path |= p38a::Z2bA;
                        // 0-ULP 256-CTA Z2B-MXFP8 wo_a + atomic last-CTA Block-32 FP8 quant (M <= 48)
                    } else {
                        if (!raw_ready()) return false;
                        if (!check_cuda(ds41::decode_fused::launch_wo_a_fp8_p12(
                                d_act_fp8_, d_act_scale_, lw.wo_a.weight, lw.wo_a.scale,
                                mid_fp8, mid_sc, M_q, kOLoraRank, 4096, o_groups_local, group_base * kOLoraRank, stream_),
                                "launch_wo_a_fp8_p12", err_out)) return false;
                    }
                } else if (p13d_woa_ok &&
                           dense_p::try_wo_a(dense, d_act_fp8_, d_act_scale_, lw.wo_a.weight, lw.wo_a.scale, mid_fp8, mid_sc,
                                             M_q, kOLoraRank, 4096, o_groups_local, group_base * kOLoraRank,
                                             o_mid_local_dim, o_mid_local_dim / 32, stream_)) {
                } else if (p13d_woa_ok) {
                    if (!check_cuda(ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
                            d_act_fp8_, d_act_scale_, lw.wo_a.weight, lw.wo_a.scale,
                            mid_fp8, mid_sc, M_q, kOLoraRank, 4096, o_groups_local,
                            o_flat_k, 4096, o_mid_local_dim, kOLoraRank,
                            group_base * kOLoraRank, kOLoraRank, stream_),
                            "launch_prefill_wo_a_quant", err_out)) return false;
                } else {
                    if (!check_cuda(launch_linear_fp8_prequant(
                                        d_act_fp8_, d_act_scale_, lw.wo_a, /*d_out=*/nullptr, true,
                                        M_q, kOLoraRank, 4096,
                                        group_base * kOLoraRank, 0, stream_,
                                        /*groups=*/o_groups_local,
                                        /*a_row_stride=*/o_flat_k, /*a_group_off=*/4096,
                                        /*c_row_stride=*/o_mid_local_dim, /*c_group_off=*/kOLoraRank,
                                        /*w_group_row_stride=*/kOLoraRank,
                                        mid_fp8, mid_sc, false, force_prefill_kernels),
                                    "run_attention_sublayer wo_a", err_out)) return false;
                }
                mark(p38a::WoA);
                if (use_sp_wo_a2a) {
                    // 9.70x Token-Owner All-to-All (supports both Block-SP and Cyclic-4 SP!)
                    uint8_t* a2a_tx = reinterpret_cast<uint8_t*>(d_q_local_);
                    uint8_t* a2a_rx = reinterpret_cast<uint8_t*>(d_o_local_);
                    const size_t q_bytes = static_cast<size_t>(a2a_stride) * kSpWoA2aRowBytes;
                    const unsigned int pb = static_cast<unsigned int>(
                        std::min<size_t>(96u, (static_cast<size_t>(a2a_m_pad) * kSpWoA2aRowU4 + 255u) / 256u));
                    if (sp_cyclic4) {
                        ds41::cyclic4_ced::rt_cyclic4_wo_a2a_pack_kernel<<<pb, 256, 0, stream_>>>(
                            mid_fp8, mid_sc, a2a_tx, c4_q_off, M_q, a2a_stride);
                    } else {
                        rt_sp_wo_a2a_pack_kernel<<<pb, 256, 0, stream_>>>(mid_fp8, mid_sc, a2a_tx, M, a2a_stride);
                    }
                    if (!check_cuda(cudaPeekAtLastError(), "run_attention_sublayer wo_a2a_pack", err_out)) {
                        return false;
                    }
                    if (op_prof_) prof_end(op_prof_->attn_wo_ms);
                    tp2_trace_stage(PfStage::WoA, layer_id);
                    if (!run_sp_alltoall_bytes(a2a_tx, a2a_rx, q_bytes, stream_, err_out)) {
                        return false;
                    }
                    tp2_trace_stage(PfStage::WoExchange, layer_id);
                    prof_start();
                    if (a2a_m_sp > 0) {
                        const bool p15k_c4_wob_ok =
                            use_p13d_gemm(a2a_m_sp, M) &&
                            (kHiddenSize == 5120) && (lw.wo_b.cols == 8192) &&
                            ((ds41::dense_one::bits(lw.wo_b.weight) & 15u) == 0u);
                        if (p15k_c4_wob_ok) {
                            if (!check_cuda(ds41::prefill_p15k::launch_p15k_wo_b_sp_a2a_64x128_k128(
                                    a2a_rx, lw.wo_b.weight, lw.wo_b.scale, d_sub_out_bf16_,
                                    a2a_m_sp, a2a_stride, kHiddenSize, stream_),
                                    "launch_p15k_wo_b_sp_a2a_64x128_k128 (c4)", err_out)) return false;
                        } else {
                            uint8_t* unp_fp8 = a2a_tx; // [4, a2a_m_sp, 2048] (16B aligned)
                            uint8_t* unp_sc  = unp_fp8 + static_cast<size_t>(4) * static_cast<size_t>(a2a_m_sp) * 2048u;
                            const unsigned int ub = static_cast<unsigned int>(
                                std::min<size_t>(96u, (4u * static_cast<size_t>(a2a_m_sp) * kSpWoA2aRowU4 + 255u) / 256u));
                            rt_sp_wo_a2a_unpack_kernel<<<ub, 256, 0, stream_>>>(a2a_rx, unp_fp8, unp_sc, a2a_m_sp, a2a_stride);
                            const size_t y_q_elems = static_cast<size_t>(a2a_m_sp) * kHiddenSize;
                            for (int k = 0; k < 4; ++k) {
                                if (!check_cuda(launch_linear_fp8_prequant(
                                                    unp_fp8 + static_cast<size_t>(k) * static_cast<size_t>(a2a_m_sp) * 2048u,
                                                    unp_sc + static_cast<size_t>(k) * static_cast<size_t>(a2a_m_sp) * 64u,
                                                    lw.wo_b, d_attn_out + static_cast<size_t>(k) * y_q_elems, false,
                                                    a2a_m_sp, kHiddenSize, 2048, 0, k * 2048, stream_,
                                                    1, 0, 0, 0, 0, 0, nullptr, nullptr, false,
                                                    force_prefill_kernels || (a2a_m_sp <= 8)),
                                                "run_attention_sublayer sp wo_b", err_out)) return false;
                            }
                            const unsigned int rb = static_cast<unsigned int>(
                                std::min<size_t>(96u, ((y_q_elems >> 2) + 255u) / 256u));
                            launch_sp_wob_reduce(4, rb, d_attn_out, d_sub_out_bf16_, y_q_elems, stream_);
                        }
                    }
                    sp_wo_a2a_done = true;
                } else if ((p12_wob_ok || packed_prefill) && !sp_active && z2b_bridge_ &&
                           z2b_bridge_->try_launch_wo_b(
                               layer_id, mid_fp8, mid_sc, d_attn_out,
                               M_q, kHiddenSize, o_mid_local_dim, wob_col_off,
                               !packed_prefill && ds41::decode_fused::decode_pdl_enabled(M_q), stream_, wh_wob_sink)) {
                    wo_path |= p38a::Z2bB;
                    // 0-ULP Z2B-MXFP8 wo_b decode GEMM (M = 1..48, PDL for M <= 16, Wormhole wave sink)
                } else if (!raw_ready()) {
                    return false;
                } else if (p12_wob_ok) {
                    if (!check_cuda(ds41::decode_fused::launch_wo_b_p12(
                            mid_fp8, mid_sc, lw.wo_b.weight, lw.wo_b.scale, d_attn_out,
                            M_q, kHiddenSize, o_mid_local_dim, wob_col_off, lw.wo_b.cols, stream_, -1, wh_wob_sink),
                            "launch_wo_b_p12", err_out)) return false;
                } else if (p13d_woa_ok &&   // one rank's FP32 partial for the ReduceScatter, or all of wo_b on one rank
                           dense_p::try_wo_b_partial(dense, mid_fp8, mid_sc, lw.wo_b.weight, lw.wo_b.scale, d_attn_out,
                                                     M_q, kHiddenSize, o_mid_local_dim, wob_col_off, lw.wo_b.cols, stream_,
                                                     /*out_bf16=*/attn_out_bf16_ok_)) {
                    attn_out_bf16_ = attn_out_bf16_ok_;
                } else if (attn_out_bf16_ok_ && p13d_woa_ok &&
                           ds41::prefill_tma::try_launch_dense_fp32_tma(
                               mid_fp8, mid_sc, lw.wo_b.weight, lw.wo_b.scale, d_attn_out, M_q, kHiddenSize, o_mid_local_dim,
                               0, wob_col_off, lw.wo_b.cols, o_mid_local_dim, kHiddenSize, /*c_evict_last=*/false, stream_,
                               /*mode_override=*/-999, /*out_bf16=*/true)) {
                    attn_out_bf16_ = true;
                } else {
                    if (!check_cuda(launch_linear_fp8_prequant(mid_fp8, mid_sc, lw.wo_b, d_attn_out, false,
                                                               M_q, kHiddenSize, o_mid_local_dim, 0, wob_col_off, stream_,
                                                               1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels),
                                    "run_attention_sublayer wo_b", err_out)) return false;
                }
            }
        } else {
            if (!raw_ready()) return false;
            if (!check_cuda(launch_linear_fp8_prequant(
                                d_act_fp8_, d_act_scale_, lw.wo_a, d_o_mid_local_, true,
                                M_q, kOLoraRank, 4096,
                                group_base * kOLoraRank, 0, stream_,
                                /*groups=*/o_groups_local,
                                /*a_row_stride=*/o_flat_k, /*a_group_off=*/4096,
                                /*c_row_stride=*/o_mid_local_dim, /*c_group_off=*/kOLoraRank,
                                /*w_group_row_stride=*/kOLoraRank,
                                nullptr, nullptr, false, force_prefill_kernels),
                            "run_attention_sublayer wo_a (unfused)", err_out)) return false;

            if (!check_cuda(launch_linear_fp8(d_o_mid_local_, d_act_fp8_, d_act_scale_, lw.wo_b, d_attn_out, false,
                                              M_q, kHiddenSize, o_mid_local_dim, 0, wob_col_off, stream_, force_prefill_kernels),
                            "run_attention_sublayer wo_b (unfused)", err_out)) return false;
        }
    }
    if (op_prof_) prof_end(op_prof_->attn_wo_ms);
    tp2_trace_stage(PfStage::WoB, layer_id);

    if (detail) {
        if (wh_wob_armed) wo_path |= p38a::Waves;
        if (direct_mr_wob_armed) wo_path |= p38a::Direct;
        p38a::mark_kernel<<<1, 1, 0, stream_>>>(d_stage_stamps_ + p38a::offset(layer_id, p38a::WoB),
            d_stage_stamps_ + p38a::offset(layer_id, p38a::WoPath), wo_path);
    }
    if (!check_cuda(cudaGetLastError(), "run_attention_sublayer", err_out)) return false;
    if (sp_wo_a2a_done) return true;
    if (sp_active) {
        // fallback (DS41_SP_WO_A2A=0 or sharded test pack): FP32 ReduceScatter -> RNE BF16!
        if (sp_cyclic4) {
            const size_t c4_pad = static_cast<size_t>(M_sp_q_stride) * static_cast<size_t>(sp_ranks());
            const unsigned int pb = static_cast<unsigned int>(
                std::min<size_t>(96u, (c4_pad * static_cast<size_t>(kHiddenSize >> 2) + 255u) / 256u));
            ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                ds41::cyclic4_ced::rt_cyclic4_pack_f32_rows_kernel<decltype(w)::value><<<pb, 256, 0, stream_>>>(
                    d_attn_out, d_shared_out_, c4_q_off, M_q, M_sp_q_stride, kHiddenSize);
            });
            if (!check_cuda(cudaPeekAtLastError(), "rt_cyclic4_pack_f32_rows_kernel", err_out)) {
                return false;
            }
            return run_sp_reducescatter_f32_to_bf16(
                d_shared_out_, d_sub_out_bf16_, c4_pad * kHiddenSize, stream_, err_out);
        }
        return run_sp_reducescatter_f32_to_bf16(
            d_attn_out, d_sub_out_bf16_, static_cast<size_t>(M_pad) * kHiddenSize, stream_, err_out);
    }
    // Pass 14A/14D + Archaeology MAX_BS=7 gate (M <= 42): Kimi-Fast wait-warp L2 prefetch of shared_w1 + shared_w3!
    // Disabled for M > 42 (B > 7) so C16 avoids the +2.75 ms/step L2 cache thrash penalty.
    // The skip knob is stale once the side stream runs the attention projection (not in this window).
    const bool skip_ring_l2pf_mhc = l2pf_windows::skip_ring_l2pf_for_deferred_mhc(
        env_ring_wait_l2pf_skip_when_mhc_deferred(), mhc_behind_ar_, comm_.ar_overlap_supported,
        ds41::mhc_behind_ar::side_stream_attn(mhc_side_mode_) && (mhc_side_decode_scope_ || mhc_side_prefill_));
    if (ring_wait_l2pf_active && !skip_ring_l2pf_mhc && !force_prefill_kernels && M_q <= 42 && W > 1 && lw.shared_w1.valid()) {
        const size_t sh1_bytes = std::min<size_t>(
            static_cast<size_t>(lw.shared_w1.rows) * lw.shared_w1.cols, 8ULL * 1024 * 1024);
        const void*  sh3_ptr   = lw.shared_w3.valid() ? lw.shared_w3.weight : nullptr;
        const size_t sh3_bytes = lw.shared_w3.valid()
            ? std::min<size_t>(static_cast<size_t>(lw.shared_w3.rows) * lw.shared_w3.cols, 8ULL * 1024 * 1024)
            : 0u;
        // DS41_L2PF_WINDOWS bit 2 (W4): router gate first (the router CTAs are the co-scheduled grid's
        // long pole), then shared_w1. Without the bit, or without a bf16 gate: shared_w1 + shared_w3.
        namespace rr = ds41::tp3_rank2;
        const bool rank2_routes = rr::router_pass(tp3_router_rank2_rows_, M_q, sp_active, force_prefill_kernels, vis_chunk_active_);
        const auto gate = l2pf_windows::attn_ar_gate(M_q) ? router_gate_span(lw, M_q, rank2_routes) : l2pf_windows::Span{};
        if (rank2_routes) {
            // Only rank 2 reads the gate here, and it has room for all three spans.
            const auto pf = l2pf_windows::attn_ar_router_rank2_plan(
                weights_->rank() == rr::kRouterRank, gate, {lw.shared_w1.weight, sh1_bytes}, {sh3_ptr, sh3_bytes});
            comm_.set_next_l2_prefetch(pf.s0.ptr, pf.s0.bytes, pf.s1.ptr, pf.s1.bytes);
            if (pf.s2.ptr != nullptr && comm_.set_next_l2_prefetch_third) comm_.set_next_l2_prefetch_third(pf.s2);
        } else {
            const auto pf = l2pf_windows::attn_ar_spans(
                gate.valid(), gate.ptr, gate.bytes,
                lw.shared_w1.weight, sh1_bytes, sh3_ptr, sh3_bytes);
            comm_.set_next_l2_prefetch(pf.s0.ptr, pf.s0.bytes, pf.s1.ptr, pf.s1.bytes);
        }
    } else if (!ring_wait_l2pf_active && !force_prefill_kernels && M_q <= 16 && env_l2pf() && s_aux_ != nullptr && W > 1 && lw.shared_w1.valid()) {
        const size_t sh1_bytes = std::min<size_t>(
            static_cast<size_t>(lw.shared_w1.rows) * lw.shared_w1.cols, 2ULL * 1024 * 1024);
        cudaEventRecord(ev_l2pf_trigger_, stream_);
        cudaStreamWaitEvent(s_aux_, ev_l2pf_trigger_, 0);
        rt_l2_prefetch_paced_kernel<<<1, 32, 0, s_aux_>>>(lw.shared_w1.weight, sh1_bytes, 16u);
        aux_stream_used_ = true;
    }
    if (wh_wob_armed) {
        if (skip_allreduce) {
            if (wormhole_armed_out) *wormhole_armed_out = true;
            if (wormhole_high_m_out) *wormhole_high_m_out = wh_wob_armed_high_m;
            return true;
        }
        ds41::mhc_behind_ar::ArOverlapArmGuard<cudaStream_t> ar_guard(
            &comm_.set_next_ar_overlap_fn, ar_overlap_fn ? *ar_overlap_fn : nullptr);
        if (!comm_.wormhole_finish_allreduce_f32(d_attn_out, M_q, wh_wob_armed_high_m, stream_)) {
            if (err_out) *err_out = "TP4 Wormhole wo_b AllReduce failed";
            return false;
        }
        return true;
    }
    if (direct_mr_wob_armed) {
        if (skip_allreduce) {
            if (direct_mr_armed_out) *direct_mr_armed_out = true;
            if (direct_mr_use_rsag_out) *direct_mr_use_rsag_out = direct_mr_wob_use_rsag;
            return true;
        }
        ds41::mhc_behind_ar::ArOverlapArmGuard<cudaStream_t> dmr_ar_guard(
            &comm_.set_next_ar_overlap_fn, ar_overlap_fn ? *ar_overlap_fn : nullptr);
        if (!comm_.direct_mr_finish_allreduce_f32(
                d_attn_out, static_cast<size_t>(M_q) * kHiddenSize, direct_mr_wob_use_rsag,
                comm::RingArSite::Attention, stream_)) {
            if (err_out) *err_out = "TP4 Pass 17D Direct-MR 1-Wave wo_b AllReduce failed";
            return false;
        }
        return true;
    }
    if (skip_allreduce) return true;
    // Consumer (`rt_mhc_post_update*`) immediately rounds `d_attn_out` via `__floats2bfloat162_rn` -> 0-ULP BF16-AG exact.
    // GLP `hc_fold_pre_engram` layers: the companion o_proj kernel reads `d_attn_out` first, but it also rounds every
    // element to BF16 before any use, so BF16-AG stays exact. FP32 is forced there only while DS41_GLP_FUSED_AG is off
    // (`glp_ar_fp32`); the effective switch is part of the startup agreement digest.
    ds41::mhc_behind_ar::ArOverlapArmGuard<cudaStream_t> ar_guard(
        &comm_.set_next_ar_overlap_fn, ar_overlap_fn ? *ar_overlap_fn : nullptr);
    return run_allreduce_f32(d_attn_out, static_cast<size_t>(M_q) * kHiddenSize, err_out,
                             /*bf16_ag_exact=*/!glp_ar_fp32, comm::RingArSite::Attention);
}

