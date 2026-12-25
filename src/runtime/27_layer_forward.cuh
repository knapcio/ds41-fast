// src/runtime/27_layer_forward.cuh — Single-layer device forward orchestration
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/27_layer_forward.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// Puts all later work of stream_ behind the promotions of the last MoE layer. The event is recorded here, not where the
// promotions start: after an aborted capture the eager retry must not wait for an event of the dead graph.
bool Ds41Tp4Runtime::join_tp2_promo(std::string* err_out) noexcept {
    if (!tp2_promo_open_) return true;
    cudaError_t st = cudaEventRecord(tp2_promo_ev_[2], s_promo_);
    if (st == cudaSuccess) st = cudaStreamWaitEvent(stream_, tp2_promo_ev_[2], 0);
    // Without the wait only an idle stream is as good. In a capture that fails too, and the pass with it.
    if (st == cudaSuccess || cudaStreamSynchronize(s_promo_) == cudaSuccess) tp2_promo_open_ = false;
    return check_cuda(st, "tp2 promotion join", err_out);
}

bool Ds41Tp4Runtime::rejoin_aux_stream_checked(std::string* err_out, const char* ctx) noexcept {
    if (!join_tp2_promo(err_out)) return false;
    if ((!aux_stream_used_ && !aux_stream_drain_failed_) || s_aux_ == nullptr) {
        return true;
    }
    auto append_err = [](std::string* err, const std::string& msg) {
        if (err != nullptr) {
            if (err->empty()) *err = msg;
            else { *err += "; "; *err += msg; }
        } else {
            std::fprintf(stderr, "[ds41_tp4] %s\n", msg.c_str());
        }
    };
    auto is_either_capturing = [&]() noexcept -> bool {
        cudaStreamCaptureStatus main_cap = cudaStreamCaptureStatusNone;
        cudaStreamCaptureStatus aux_cap  = cudaStreamCaptureStatusNone;
        const bool main_cap_ok = (cudaStreamIsCapturing(stream_, &main_cap) == cudaSuccess);
        const bool aux_cap_ok  = (cudaStreamIsCapturing(s_aux_, &aux_cap) == cudaSuccess);
        return (!main_cap_ok || main_cap != cudaStreamCaptureStatusNone) ||
               (!aux_cap_ok  || aux_cap  != cudaStreamCaptureStatusNone);
    };
    if (aux_stream_drain_failed_) {
        // A prior eager drain failed on s_aux_; do not retry unchecked event record/wait or clear
        // aux_stream_used_ until a non-capturing stream synchronize succeeds.
        if (is_either_capturing()) {
            append_err(err_out, std::string(ctx) + ": s_aux_ drain previously failed while capturing");
            return false;
        }
        const cudaError_t sync_err = cudaStreamSynchronize(s_aux_);
        if (sync_err == cudaSuccess) {
            aux_stream_used_ = false;
            aux_stream_drain_failed_ = false;
            return true;
        }
        append_err(err_out, std::string(ctx) + ": s_aux_ drain retry failed: " + cudaGetErrorString(sync_err));
        return false;
    }
    if (ev_aux_idle_ == nullptr) {
        append_err(err_out, std::string(ctx) + ": ev_aux_idle_ is null with aux_stream_used_=true");
        return false;
    }
    const cudaError_t rec_err = cudaEventRecord(ev_aux_idle_, s_aux_);
    const cudaError_t wait_err = (rec_err == cudaSuccess)
        ? cudaStreamWaitEvent(stream_, ev_aux_idle_, 0)
        : cudaSuccess;
    if (rec_err == cudaSuccess && wait_err == cudaSuccess) {
        aux_stream_used_ = false;
        return true;
    }
    const cudaError_t fail_err = (rec_err != cudaSuccess) ? rec_err : wait_err;
    const char* op = (rec_err != cudaSuccess) ? "record" : "wait";
    const bool capturing = is_either_capturing();
    cudaError_t sync_err = cudaSuccess;
    if (!capturing) {
        sync_err = cudaStreamSynchronize(s_aux_);
        if (sync_err == cudaSuccess) {
            aux_stream_used_ = false;
            aux_stream_drain_failed_ = false;
        } else {
            aux_stream_drain_failed_ = true;
        }
    }
    // Fail closed: never clear aux_stream_used_ if neither event join nor eager drain succeeded.
    std::string msg = std::string(ctx) + " (" + op + "): " + cudaGetErrorString(fail_err);
    if (!capturing && sync_err != cudaSuccess) {
        msg += std::string("; s_aux_ sync failed: ") + cudaGetErrorString(sync_err);
    }
    append_err(err_out, msg);
    return false;
}

bool Ds41Tp4Runtime::forward_single_layer_device(
    int layer_id,
    const int32_t* h_slot_ids,
    const int32_t* h_token_ids,
    const int32_t* h_positions,
    int M,
    __nv_bfloat16* d_h4,
    float* d_pre_mix,
    std::string* err_out
) {
    if (c1_moe_pdl_redasync_fatal_) {
        if (err_out) *err_out = "C1 MoE PDL red.async runtime poisoned after unrecoverable dispatch failure";
        return false;
    }
    if (mhc_recovery_fatal_) {
        if (err_out) *err_out = "Fatal mHC side-stream/wave recovery state: runtime must be re-initialized";
        return false;
    }
    if (aux_stream_drain_failed_) {
        if (!rejoin_aux_stream_checked(err_out, "forward_single_layer_device entry")) return false;
    }
    if (!tp2_ws_claim(ds41::tp2_ws::kAllRows, err_out)) return false;
    const Tp2WsPass ws_pass(*this, ds41::tp2_ws::kAllRows);
    topk_phys_resolved_src_ = -1;
    cqsp64_phys_resolved_src_ = -1;
    p15k_phys_topk_ptr_ = nullptr;
    p15k_phys_resolved_src_ = -1;
    ds41::mhc_behind_ar::MhcLayerCarryState dummy_next{};
    const bool ok = forward_single_layer_impl(
        layer_id, h_slot_ids, h_token_ids, h_positions, M, d_h4, d_pre_mix,
        ds41::mhc_behind_ar::MhcLayerCarryState::none(), nullptr, &dummy_next, err_out);
    if (!rejoin_aux_stream_checked(err_out, "forward_single_layer_device aux join")) {
        return false;
    }
    return ok;
}

bool Ds41Tp4Runtime::mhc_w1(int mode, int rows) const noexcept {
    namespace p21b = ds41::prefill_p21b;
    return (p21b::env_prefill_mhc_w1() & mode) != 0 && rows >= p21b::kMhcW1MinRows && tp_policy_.whole_mhc &&
           (mode == p21b::kMhcW1Frame ||
            (env_prefill_mhc_p13e() && p21b::env_prefill_mhc_p21b() && !env_prefill_mhc64() && d_hc_fn_hilo_scratch_ != nullptr));
}

const uint4* Ds41Tp4Runtime::p21b_hilo(const DenseTensorView& hc_fn, const __nv_bfloat16* packed) const {
    if (!env_prefill_mhc_p13e() || !ds41::prefill_p21b::env_prefill_mhc_p21b()) return nullptr;
    if (!mhc_onthefly_fp32_ && packed != nullptr) return reinterpret_cast<const uint4*>(packed);
    if (mhc_onthefly_fp32_ && d_hc_fn_hilo_scratch_ != nullptr && hc_fn.valid() && hc_fn.dtype == ds41::pack::DTYPE_F32) {
        rt_mhc_presplit_hc_fn_f32_p21b_kernel<<<kHiddenSize / 64, 256, 0, stream_>>>(
            static_cast<const float*>(hc_fn.data), reinterpret_cast<uint4*>(d_hc_fn_hilo_scratch_), kHiddenSize);
        return reinterpret_cast<const uint4*>(d_hc_fn_hilo_scratch_);
    }
    return nullptr;
}

__nv_bfloat16* Ds41Tp4Runtime::p21b_x_scratch(int grid) const {
    // Without room the kernel works in its x_norm output, with the same bits.
    return ds41::prefill_p21b::mhc_p21b_x_scratch_fits(o_local_bytes_, grid, kHiddenSize) ? d_o_local_ : nullptr;
}

// FFN post-update of `layer_id` in one launch with the attention input of the layer behind it, for the prefill class.
// `v` names the first row of this rank in every buffer. `Sub` is the output of the experts: FP32 with all rows on this
// rank, BF16 behind the reduce-scatter of a sequence-parallel layer.
template <class Sub>
bool Ds41Tp4Runtime::launch_ffn_to_next(int layer_id, const LayerWeights& next_lw, const Sub* d_sub, const FfnToNextRows& v) {
    constexpr bool kSp = std::is_same<Sub, __nv_bfloat16>::value;
    const int H    = kHiddenSize;
    const int next = layer_id + 1;
    const auto* const norm = static_cast<const __nv_bfloat16*>(next_lw.attn_norm.data);
    if (v.rows <= 0) return false;
    if (v.next_pre != nullptr) {
        const int need_x = (is_kv_source_layer(next) || is_index_source_layer(next)) ? 1 : 0;
        const int grid = ds41::prefill_p21b::mhc_p21b_grid(v.rows, sm_count_, need_x);
        if (const uint4* const hilo = p21b_hilo(next_lw.hc_attn_fn, d_hc_attn_hilo_[next])) {
            launch_mhc_p21b<0, false, !kSp>(grid, stream_,
                const_cast<__nv_bfloat16*>(v.h4_b), d_sub, v.post, v.comb, nullptr, nullptr, nullptr, v.pre_mix, hilo,
                next_lw.hc_attn_scale.data, next_lw.hc_attn_scale.dtype, next_lw.hc_attn_base.data, next_lw.hc_attn_base.dtype,
                norm, v.h4_out, v.next_pre, v.next_post, v.next_comb, p21b_x_scratch(grid), v.x_norm, v.act_fp8, v.act_scale,
                nullptr, v.rows, H, kRmsNormEps, need_x, /*x_norm_evict_last=*/false);
            return true;
        }
    }
    if (!mhc_onthefly_fp32_ && (next >= kNumLayers || d_hc_attn_hilo_[next] == nullptr)) {
        rt_mhc_post_update_next_fused_f32_kernel<kSp><<<(v.rows + 31) / 32, 256, 0, stream_>>>(
            v.h4_b, d_sub, v.post, v.comb, v.pre_mix, static_cast<const float*>(next_lw.hc_attn_fn.data),
            v.h4_out, v.mixes, v.x_norm, v.rsqrt, v.rows, H, kRmsNormEps);
        rt_rmsnorm_scale_and_quant_fp8_kernel<<<(v.rows * (H >> 5) + 15) / 16, 128, 0, stream_>>>(
            v.x_norm, v.rsqrt, norm, v.act_fp8, v.act_scale, v.rows, H);
        return false;
    }
    const int need_x_norm = (is_kv_source_layer(next) || is_index_source_layer(next)) ? 1 : 0;
    const auto launch = [&](auto onthefly) {
        constexpr bool kOnthefly = decltype(onthefly)::value;
        const void* const w = kOnthefly ? next_lw.hc_attn_fn.data : static_cast<const void*>(d_hc_attn_hilo_[next]);
        if (!env_prefill_mhc_p13e()) {
            rt_mhc_post_update_next_fused_hilo_kernel<kSp, kOnthefly><<<(v.rows + 15) / 16, 128, 0, stream_>>>(
                v.h4_b, d_sub, v.post, v.comb, v.pre_mix, w, norm,
                v.h4_out, v.mixes, v.x_norm, v.act_fp8, v.act_scale, v.rows, H, kRmsNormEps, need_x_norm);
        } else if (const int rows = v.class_rows; env_prefill_mhc64() && rows >= 1024) {
            const int grid = ds41_mhc64_grid(v.rows, sm_count_, need_x_norm);
            rt_mhc_post_update_next_fused_mhc64_kernel<kSp, kOnthefly><<<grid, 256, kMhc64DynSmemBytes, stream_>>>(
                v.h4_b, d_sub, v.post, v.comb, v.pre_mix, w, norm,
                v.h4_out, v.mixes, v.x_norm, v.act_fp8, v.act_scale, v.rows, H, kRmsNormEps, need_x_norm);
        } else {
            const int grid = ds41_mhc_p13e_grid(v.rows, sm_count_, need_x_norm);
            rt_mhc_post_update_next_fused_p13e_kernel<kSp, kOnthefly><<<grid, 128, 0, stream_>>>(
                v.h4_b, d_sub, v.post, v.comb, v.pre_mix, w, norm,
                v.h4_out, v.mixes, v.x_norm, v.act_fp8, v.act_scale, v.rows, H, kRmsNormEps, need_x_norm);
        }
    };
    if (mhc_onthefly_fp32_) launch(std::true_type{});
    else                    launch(std::false_type{});
    return false;
}

bool Ds41Tp4Runtime::forward_single_layer_impl(
    int layer_id,
    const int32_t* h_slot_ids,
    const int32_t* h_token_ids,
    const int32_t* h_positions,
    int M,
    __nv_bfloat16* d_h4,
    float* d_pre_mix,
    ds41::mhc_behind_ar::MhcLayerCarryState attn_carry,
    const LayerWeights* next_lw_for_fusion,
    ds41::mhc_behind_ar::MhcLayerCarryState* next_attn_carry_out,
    std::string* err_out,
    bool kv_source_already_written,
    bool sp_active,
    int M_q_arg,
    bool force_prefill_kernels,
    bool sp_cyclic4,
    int c4_trim_off,
    bool last_moe_only, uint64_t* moe_stamps, bool short_prompt_lpt,
    bool glp_pre_applied,
    bool glp_attn_x_ready,
    const LayerWeights* glp_fuse_next_lw,
    bool* glp_fused_next_out,
    ds41::ced_tail::Rows tail_rows
) {
    if (c1_moe_pdl_redasync_fatal_) {
        if (err_out) *err_out = "C1 MoE PDL red.async runtime poisoned after unrecoverable dispatch failure";
        return false;
    }
    if (mhc_recovery_fatal_) {
        if (err_out) *err_out = "Fatal mHC side-stream/wave recovery state: runtime must be re-initialized";
        return false;
    }
    if (next_attn_carry_out) next_attn_carry_out->reset();
    if (glp_fused_next_out) *glp_fused_next_out = false;
    // Structural guarantee: never fuse past an active post-layer GLP hook!
    if (glp_post_layer_active(layer_id)) {
        next_lw_for_fusion = nullptr;
    }
    if (!weights_->has_layer(layer_id)) {
        if (err_out) *err_out = "Layer not bound: " + std::to_string(layer_id);
        return false;
    }
    const LayerWeights& lw = weights_->layer(layer_id);
    const int H = kHiddenSize;
    const int H4 = kHcMult * H;
    const int M_q = (M_q_arg >= 0) ? M_q_arg : M;
    const int delta_q = M - M_q;
    const int c4_q_off = c4_trim_off + delta_q;
    const int R = weights_->rank();
    const int M_sp_stride = sp_active ? sp_stride(M) : M;
    const int M_mhc = sp_active
        ? (sp_cyclic4 ? ds41::cyclic4_ced::c4_count(c4_trim_off, c4_trim_off + M, R, sp_ranks())
                      : std::max(0, std::min(M_sp_stride, M - R * M_sp_stride)))
        : M;
    const int M_mhc_q = sp_active
        ? (sp_cyclic4 ? ds41::cyclic4_ced::c4_count(c4_q_off, c4_trim_off + M, R, sp_ranks()) : M_mhc)
        : M_q;
    const int delta_sp_r = sp_cyclic4 ? ds41::cyclic4_ced::c4_delta_local(c4_trim_off, c4_q_off, R, sp_ranks()) : 0;
    const int mix_q_off  = sp_cyclic4 ? delta_sp_r : delta_q;
    const size_t sp_ro = (sp_active && !sp_cyclic4)
        ? (static_cast<size_t>(R) * static_cast<size_t>(M_sp_stride))
        : 0u;

    const size_t c4_hc_bank_stride = sp_cyclic4 ? static_cast<size_t>(cfg_.max_batch_tokens / 3) : 0u;
    const bool c4_hc_3bank_ok =
        sp_cyclic4 && (c4_hc_bank_stride > 0u) && (static_cast<size_t>(M_sp_stride) <= c4_hc_bank_stride) &&
        (3u * c4_hc_bank_stride <= static_cast<size_t>(cfg_.max_batch_tokens));
    const int attn_hc_bank = (attn_carry.attn_mhc_sinkhorn_done && c4_hc_3bank_ok)
        ? (attn_carry.attn_hc_bank & 1) : 0;

    __nv_bfloat16* h4_a_sp   = d_h4 + sp_ro * kHcMult * H;
    __nv_bfloat16* h4_a_sp_q = sp_cyclic4 ? (d_h4 + static_cast<size_t>(delta_sp_r) * kHcMult * H) : h4_a_sp;
    __nv_bfloat16* h4_b_sp   = d_h4_b_ + sp_ro * kHcMult * H;
    float*         pm_a_sp   = d_pre_mix + sp_ro * kHcMult;
    float*         pm_a_sp_q = sp_cyclic4 ? (d_pre_mix + static_cast<size_t>(delta_sp_r) * kHcMult) : pm_a_sp;
    float*         pm_b_sp   = d_pre_mix_b_ + sp_ro * kHcMult;
    float*         mix_sp    = d_hc_mixes_ + sp_ro * 24;
    float*         post_sp   = (sp_cyclic4 && c4_hc_3bank_ok)
        ? (d_hc_post_ + static_cast<size_t>(attn_hc_bank) * c4_hc_bank_stride * kHcMult)
        : (d_hc_post_ + sp_ro * kHcMult);
    float*         comb_sp   = (sp_cyclic4 && c4_hc_3bank_ok)
        ? (d_hc_comb_ + static_cast<size_t>(attn_hc_bank) * c4_hc_bank_stride * 16u)
        : (d_hc_comb_ + sp_ro * 16u);
    float*         rsqrt_sp  = d_mhc_rsqrt_ + sp_ro;
    __nv_bfloat16* x_sp      = d_x_norm_ + sp_ro * H;
    uint8_t*       fp8_sp    = d_act_fp8_ + sp_ro * H;
    uint8_t*       sc_sp     = d_act_scale_ + sp_ro * (H / 32);
    __nv_bfloat16* d_h4_q    = d_h4 + static_cast<size_t>(delta_q) * kHcMult * H;
    float*         d_pm_q    = d_pre_mix + static_cast<size_t>(delta_q) * kHcMult;

    // 0a. Opt-in Weightless GLP v3 (`hc_fold_pre_engram`, pre-Engram 4-stream mean-broadcast fold site).
    // Per GLP spec v3, `direction[N]` steers the fold consuming layer N's FFN write.
    // On entry to `layer_id`, `d_h4` holds the folded post-FFN state of `prev_layer = layer_id - 1`.
    const int glp_prev_layer = layer_id - 1;
    if (glp_prev_layer >= 0 && glp_hc_fold_layer_active(glp_prev_layer) && !glp_pre_applied) {
        attn_carry.reset();
        if (M_mhc > 0) {
            if (!check_cuda(
                    ds41::cuda::launch_ds41_glp_project_mhc4_mean_bf16(
                        h4_a_sp, glp_layer_dir(glp_prev_layer), M_mhc, H, glp_alpha_, stream_),
                    "glp_hc_fold_pre_engram", err_out)) {
                return false;
            }
        }
    }

    // 0. Engram conditional memory injection BEFORE attention on layers 1 & 14
    if (is_engram_layer(layer_id)) {
        attn_carry.invalidate_for_engram();
        if (!run_engram_layer(layer_id, h_slot_ids, h_token_ids, h_positions, M, d_h4, err_out,
                              sp_active, static_cast<int>(sp_ro), M_mhc)) {
            return false;
        }
    }

    tp2_trace_stage(PfStage::Engram, layer_id);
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

    auto launch_mhc_proj_smallm_split = [&](const __nv_bfloat16* h4_src, const DenseTensorView& fn,
                                            const __nv_bfloat16* hilo_ptr,
                                            const float* rsqrt_src,
                                            int m_rows,
                                            cudaStream_t s,
                                            const DenseTensorView* sk_scale = nullptr,
                                            const DenseTensorView* sk_base  = nullptr,
                                            float* sk_out_pre  = nullptr,
                                            float* sk_out_post = nullptr,
                                            float* sk_out_comb = nullptr,
                                            float* split_dst = nullptr) -> int {
        const bool fuse_sk = (sk_scale != nullptr && sk_base != nullptr &&
                              sk_out_pre != nullptr && sk_out_post != nullptr && sk_out_comb != nullptr);
        // Pass 17B Safety Spec #1: dedicated cache-line-aligned arrive counter + 512 KiB split scratch
        // (decoupled from `d_sub_out_` and `d_moe_work_ctr_ + 24`!).
        uint32_t* ctr = fuse_sk ? d_mhc_arrive_ctr_ : nullptr;
        float* split_buf = (fuse_sk && d_mhc_split_scratch_ != nullptr) ? d_mhc_split_scratch_ : d_sub_out_;
        const void* sc_d = fuse_sk ? sk_scale->data : nullptr;
        const uint32_t sc_t = fuse_sk ? sk_scale->dtype : 0u;
        const void* bs_d = fuse_sk ? sk_base->data : nullptr;
        const uint32_t bs_t = fuse_sk ? sk_base->dtype : 0u;
        const bool use_onthefly = mhc_onthefly_fp32_ && (fn.dtype == ds41::pack::DTYPE_F32) && (fn.data != nullptr);
        const bool has_split40_w = (use_onthefly || hilo_ptr != nullptr) && ((H & 63) == 0) && (H >= 2560);
        const bool force_hilo_split40 = (env_batch_invariant_exact() > 0) && has_split40_w;
        if (!force_hilo_split40 && m_rows == 1) {
            rt_mhc_project_smallm_f32_kernel<1, 8, 1, true><<<dim3(24, 1, 8), 128, 0, s>>>(
                h4_src, static_cast<const float*>(fn.data), rsqrt_src, split_buf, m_rows, H4,
                ctr, sc_d, sc_t, bs_d, bs_t, sk_out_pre, sk_out_post, sk_out_comb);
            return fuse_sk ? -8 : 8;
        } else if (!force_hilo_split40 && m_rows == 6) {
            rt_mhc_project_smallm_f32_kernel<6, 8, 1, true><<<dim3(24, 1, 8), 128, 0, s>>>(
                h4_src, static_cast<const float*>(fn.data), rsqrt_src, split_buf, m_rows, H4,
                ctr, sc_d, sc_t, bs_d, bs_t, sk_out_pre, sk_out_post, sk_out_comb);
            return fuse_sk ? -8 : 8;
        } else if (!force_hilo_split40 && m_rows <= 4) {
            rt_mhc_project_smallm_f32_kernel<4, 8, 1, false><<<dim3(24, 1, 8), 128, 0, s>>>(
                h4_src, static_cast<const float*>(fn.data), rsqrt_src, split_buf, m_rows, H4,
                ctr, sc_d, sc_t, bs_d, bs_t, sk_out_pre, sk_out_post, sk_out_comb);
            return fuse_sk ? -8 : 8;
        } else if (!force_hilo_split40 && m_rows <= 8) {
            rt_mhc_project_smallm_f32_kernel<8, 8, 1, false><<<dim3(24, 1, 8), 128, 0, s>>>(
                h4_src, static_cast<const float*>(fn.data), rsqrt_src, split_buf, m_rows, H4,
                ctr, sc_d, sc_t, bs_d, bs_t, sk_out_pre, sk_out_post, sk_out_comb);
            return fuse_sk ? -8 : 8;
        } else if (!force_hilo_split40 && m_rows <= 16) {
            rt_mhc_project_smallm_f32_kernel<16, 8, 1, false><<<dim3(24, 1, 8), 128, 0, s>>>(
                h4_src, static_cast<const float*>(fn.data), rsqrt_src, split_buf, m_rows, H4,
                ctr, sc_d, sc_t, bs_d, bs_t, sk_out_pre, sk_out_post, sk_out_comb);
            return fuse_sk ? -8 : 8;
        } else if (has_split40_w) {
            const void* w_ptr = use_onthefly ? fn.data : static_cast<const void*>(hilo_ptr);
            // One launch per split-scratch-sized chunk. Chunks run in order on `s` and reuse
            // split_buf and ctr, so rows above the chunk size need no extra scratch.
            constexpr int kChunkRows = ds41::mhc_behind_ar::kMhcSplitScratchMaxM;
            static_assert(kChunkRows <= 8 * 16, "the largest split40 kernel below takes 8 x 16 rows");
            for (int m0 = 0; m0 < m_rows; m0 += kChunkRows) {
                const int mc = std::min(kChunkRows, m_rows - m0);
                const __nv_bfloat16* h4_c = h4_src + static_cast<size_t>(m0) * H4;
                float* sub_c = fuse_sk ? split_buf
                                       : ((split_dst ? split_dst : d_sub_out_) + static_cast<size_t>(m0) * 24u * 40u);
                const float* rs_c = rsqrt_src ? (rsqrt_src + m0) : nullptr;
                float* pre_c  = sk_out_pre  ? (sk_out_pre  + static_cast<size_t>(m0) * kHcMult) : nullptr;
                float* post_c = sk_out_post ? (sk_out_post + static_cast<size_t>(m0) * kHcMult) : nullptr;
                float* comb_c = sk_out_comb ? (sk_out_comb + static_cast<size_t>(m0) * 16) : nullptr;
                if (use_onthefly) {
                    const bool pair_mhc = ds41::mhc_sharded::env_c1_mhc_paired();
                    if (m_rows >= 1 && m_rows <= 8 && fuse_sk && pair_mhc) {
                        launch_p41a_or_paired(s, force_hilo_split40,
                            h4_c, w_ptr, sub_c, mc, H,
                            ctr, rs_c, sc_d, sc_t, bs_d, bs_t, pre_c, post_c, comb_c);
                    } else if (mc <= 16) {
                        rt_mhc_project_hilo_tc_split40_kernel<1, true><<<dim3(3, 1, 40), 128, 0, s>>>(
                            h4_c, w_ptr, sub_c, mc, H,
                            ctr, rs_c, sc_d, sc_t, bs_d, bs_t, pre_c, post_c, comb_c);
                    } else if (mc <= 32) {
                        rt_mhc_project_hilo_tc_split40_kernel<2, true><<<dim3(3, 1, 40), 128, 0, s>>>(
                            h4_c, w_ptr, sub_c, mc, H,
                            ctr, rs_c, sc_d, sc_t, bs_d, bs_t, pre_c, post_c, comb_c);
                    } else if (mc <= 64) {
                        rt_mhc_project_hilo_tc_split40_kernel<4, true><<<dim3(3, 1, 40), 128, 0, s>>>(
                            h4_c, w_ptr, sub_c, mc, H,
                            ctr, rs_c, sc_d, sc_t, bs_d, bs_t, pre_c, post_c, comb_c);
                    } else if (mc <= 96) {
                        rt_mhc_project_hilo_tc_split40_kernel<6, true><<<dim3(3, 1, 40), 192, 0, s>>>(
                            h4_c, w_ptr, sub_c, mc, H,
                            ctr, rs_c, sc_d, sc_t, bs_d, bs_t, pre_c, post_c, comb_c);
                    } else {
                        rt_mhc_project_hilo_tc_split40_kernel<8, true><<<dim3(3, 1, 40), 256, 0, s>>>(
                            h4_c, w_ptr, sub_c, mc, H,
                            ctr, rs_c, sc_d, sc_t, bs_d, bs_t, pre_c, post_c, comb_c);
                    }
                } else {
                    if (mc <= 16) {
                        rt_mhc_project_hilo_tc_split40_kernel<1, false><<<dim3(3, 1, 40), 128, 0, s>>>(
                            h4_c, w_ptr, sub_c, mc, H,
                            ctr, rs_c, sc_d, sc_t, bs_d, bs_t, pre_c, post_c, comb_c);
                    } else if (mc <= 32) {
                        rt_mhc_project_hilo_tc_split40_kernel<2, false><<<dim3(3, 1, 40), 128, 0, s>>>(
                            h4_c, w_ptr, sub_c, mc, H,
                            ctr, rs_c, sc_d, sc_t, bs_d, bs_t, pre_c, post_c, comb_c);
                    } else if (mc <= 64) {
                        rt_mhc_project_hilo_tc_split40_kernel<4, false><<<dim3(3, 1, 40), 128, 0, s>>>(
                            h4_c, w_ptr, sub_c, mc, H,
                            ctr, rs_c, sc_d, sc_t, bs_d, bs_t, pre_c, post_c, comb_c);
                    } else if (mc <= 96) {
                        rt_mhc_project_hilo_tc_split40_kernel<6, false><<<dim3(3, 1, 40), 192, 0, s>>>(
                            h4_c, w_ptr, sub_c, mc, H,
                            ctr, rs_c, sc_d, sc_t, bs_d, bs_t, pre_c, post_c, comb_c);
                    } else {
                        rt_mhc_project_hilo_tc_split40_kernel<8, false><<<dim3(3, 1, 40), 256, 0, s>>>(
                            h4_c, w_ptr, sub_c, mc, H,
                            ctr, rs_c, sc_d, sc_t, bs_d, bs_t, pre_c, post_c, comb_c);
                    }
                }
            }
            return fuse_sk ? -40 : 40;
        } else {
            rt_mhc_project_smallm_f32_kernel<8, 8, 4, false><<<dim3(6, (m_rows + 7) / 8, 8), 128, 0, s>>>(
                h4_src, static_cast<const float*>(fn.data), rsqrt_src, split_buf, m_rows, H4,
                ctr, sc_d, sc_t, bs_d, bs_t, sk_out_pre, sk_out_post, sk_out_comb);
            return fuse_sk ? -8 : 8;
        }
    };

    const bool binv_mhc_smallm =
        (env_batch_invariant_exact() > 0) && (!force_prefill_kernels) && (!sp_active) && (M <= 1024);

    auto launch_mhc_proj = [&](const __nv_bfloat16* h4_src, const DenseTensorView& fn,
                               const __nv_bfloat16* hilo_ptr = nullptr, bool rsqrt_ready = false,
                               const DenseTensorView* sk_scale = nullptr,
                               const DenseTensorView* sk_base  = nullptr,
                               float* sk_out_pre  = nullptr,
                               float* sk_out_post = nullptr,
                               float* sk_out_comb = nullptr) -> int {
        // Returns <0 when Sinkhorn was already fused, >0 for split_k needing separate Sinkhorn, 0 for mixes in mix_sp
        if (fn.dtype == ds41::pack::DTYPE_BF16 && ((H4 & 31) == 0)) {
            if (M <= 128 || binv_mhc_smallm) {
                if (!rsqrt_ready) rt_mhc_rsqrt_kernel<<<M_mhc, 256, 0, stream_>>>(h4_src, rsqrt_sp, M_mhc, H4, kRmsNormEps);
                rt_mhc_project_smallm_bf16_kernel<<<dim3(24, (M_mhc + 7) / 8), 256, 0, stream_>>>(
                    h4_src, static_cast<const __nv_bfloat16*>(fn.data), rsqrt_sp, mix_sp, M_mhc, H4);
            } else {
                rt_mhc_project_fused_large_kernel<<<(M_mhc + 31) / 32, 256, 0, stream_>>>(
                    h4_src, static_cast<const __nv_bfloat16*>(fn.data), mix_sp, M_mhc, H4, kRmsNormEps);
            }
            return 0;
        } else if (fn.dtype == ds41::pack::DTYPE_F32 && ((H4 & 31) == 0)) {
            if (M <= 128 || binv_mhc_smallm) {
                if (!rsqrt_ready) rt_mhc_rsqrt_kernel<<<M_mhc, 256, 0, stream_>>>(h4_src, rsqrt_sp, M_mhc, H4, kRmsNormEps);
                if (!sp_active) {
                    return launch_mhc_proj_smallm_split(
                        h4_src, fn, hilo_ptr, rsqrt_sp, M_mhc, stream_,
                        sk_scale, sk_base, sk_out_pre, sk_out_post, sk_out_comb);
                } else {
                    rt_mhc_project_smallm_f32_kernel<8><<<dim3(24, (M_mhc + 7) / 8), 256, 0, stream_>>>(
                        h4_src, static_cast<const float*>(fn.data), rsqrt_sp, mix_sp, M_mhc, H4);
                    return 0;
                }
            } else {
                rt_mhc_project_fused_large_f32_kernel<<<(M_mhc + 31) / 32, 256, 0, stream_>>>(
                    h4_src, static_cast<const float*>(fn.data), mix_sp, M_mhc, H4, kRmsNormEps);
                return 0;
            }
        } else {
            rt_mhc_project_kernel<<<dim3(1, M_mhc), 256, 0, stream_>>>(
                h4_src, fn.data, fn.dtype, mix_sp, M_mhc, H4, kRmsNormEps);
            return 0;
        }
    };

    const bool has_p17b_scratch =
        (d_mhc_split_scratch_ != nullptr) && (d_mhc_arrive_ctr_ != nullptr) &&
        (d_mhc_rsqrt_ != nullptr) && (d_mhc_rsqrt_b_ != nullptr);
    const bool ar_overlap_avail =
        comm_.ar_overlap_supported && static_cast<bool>(comm_.set_next_ar_overlap_fn);
    const auto one_node_side = [&](bool ffn) {
        return ds41::mhc_behind_ar::one_node_side_stream(mhc_one_node_side_, mhc_side_decode_scope_, mhc_side_mode_, ffn);
    };
    const bool defer_attn_mhc = ds41::mhc_behind_ar::can_defer_mhc_behind_ar({
        mhc_behind_ar_,
        force_prefill_kernels,
        sp_active,
        M,
        M_q,
        H,
        weights_->world_size(),
        ar_overlap_avail,
        lw.hc_attn_fn.dtype == ds41::pack::DTYPE_F32,
        lw.attn_norm.dtype == ds41::pack::DTYPE_BF16,
        has_p17b_scratch,
        one_node_side(/*ffn=*/false),
    });
    const bool defer_ffn_mhc = ds41::mhc_behind_ar::can_defer_mhc_behind_ar({
        mhc_behind_ar_,
        force_prefill_kernels,
        sp_active,
        M,
        M_q,
        H,
        weights_->world_size(),
        ar_overlap_avail,
        lw.hc_ffn_fn.dtype == ds41::pack::DTYPE_F32,
        lw.ffn_norm.dtype == ds41::pack::DTYPE_BF16,
        has_p17b_scratch,
        one_node_side(/*ffn=*/true),
    });

    // DS41_FORCE_PREFILL_FAST bit 8: the prefill class splits its fused mHC kernel. The input of the
    // next sublayer is computed at once (rt_mhc_prefill_premix_kernel), the projection behind the next
    // AllReduce, or at the next join when no AllReduce took it. Same bits as the fused kernel.
    const auto split_prefill_mhc = [&](const DenseTensorView& fn, const DenseTensorView& norm,
                                       const __nv_bfloat16* hilo) {
        return ds41::force_prefill_fast::mhc_on(
                   ds41::force_prefill_fast::mask(), force_prefill_kernels, sp_active, M, M_q) &&
               mhc_behind_ar_ && has_p17b_scratch && env_batch_invariant_exact() > 0 && env_prefill_mhc_p13e() &&
               H == kHiddenSize && fn.dtype == ds41::pack::DTYPE_F32 && norm.dtype == ds41::pack::DTYPE_BF16 &&
               (mhc_onthefly_fp32_ || hilo != nullptr);
    };
    const bool split_attn_mhc = split_prefill_mhc(lw.hc_attn_fn, lw.attn_norm, d_hc_attn_hilo_[layer_id]);
    const bool split_ffn_mhc  = split_prefill_mhc(lw.hc_ffn_fn, lw.ffn_norm, d_hc_ffn_hilo_[layer_id]);
    // The Sinkhorn kernel of the prefill class, not the one fused into the split-40 kernel: that one
    // leaves the last multiply-add to the compiler. The partial sums must not go to d_sub_out_, the
    // AllReduce may be using it.
    const auto launch_prefill_mhc_proj = [&](const __nv_bfloat16* h4_src, const DenseTensorView& fn,
                                             const __nv_bfloat16* hilo, const float* rsqrt_src, int rows,
                                             cudaStream_t s, const DenseTensorView& scale, const DenseTensorView& base,
                                             float* out_pre) {
        const int split_k = launch_mhc_proj_smallm_split(h4_src, fn, hilo, nullptr, rows, s, nullptr, nullptr,
                                                         nullptr, nullptr, nullptr, d_mhc_split_scratch_);
        rt_mhc_split_sinkhorn_kernel<<<rows, 16, 0, s>>>(
            d_mhc_split_scratch_, scale.data, scale.dtype, base.data, base.dtype,
            out_pre, d_hc_post_, d_hc_comb_, rows, d_mhc_split_scratch_, rsqrt_src, split_k);
    };

    const auto mark_mhc = [&](cudaStream_t s, p38a::Mark edge) {
        if (d_stage_stamps_ && (prestaged_engram_mask_ & 0x80u) && p38a::detail())
            p36a::stamp_kernel<<<1, 1, 0, s>>>(d_stage_stamps_ + p38a::offset(layer_id, edge));
    };
    ds41::mhc_behind_ar::DeferredMhcTask<cudaStream_t> attn_mhc_task{};
    ds41::mhc_behind_ar::DeferredMhcTask<cudaStream_t> ffn_mhc_task{};
    // DS41_MHC_SIDE_STREAM: issue the deferred projection on `s_mhc_` instead of
    // inside the AR window; the window callback / `ensure_ran` become an event
    // join. Same kernel, inputs and buffers. `at_core` defers the fork to the
    // attention-core hook in `run_attention_sublayer` (inputs stay final: the
    // q path does not write d_h4, rsqrt or the mHC outputs/scratch).
    namespace mbar = ds41::mhc_behind_ar;
    namespace msh  = ds41::mhc_sharded;
    mhc_attn_tx_forked_ = false;
    mhc_side_err_       = cudaSuccess;
    mhc_side_err_what_  = nullptr;
    auto record_mhc_side_err = [this](cudaError_t e, const char* what) {
        if (e != cudaSuccess && mhc_side_err_ == cudaSuccess) {
            mhc_side_err_      = e;
            mhc_side_err_what_ = what;
        }
    };
    auto check_mhc_side_err = [&](const char* fallback_what) -> bool {
        return check_cuda(mhc_side_err_, mhc_side_err_what_ ? mhc_side_err_what_ : fallback_what, err_out);
    };
    auto make_mhc_side_ops = [&](cudaEvent_t ev_join) {
        mbar::SideStreamOps<cudaStream_t> ops{};
        ops.side = s_mhc_;
        ops.fork = [this, record_mhc_side_err](cudaStream_t main_s, cudaStream_t side_s) -> bool {
            cudaError_t e = cudaEventRecord(ev_mhc_fork_, main_s);
            if (e != cudaSuccess) {
                record_mhc_side_err(e, "mHC side fork event record");
                return false;
            }
            e = cudaStreamWaitEvent(side_s, ev_mhc_fork_, 0);
            if (e != cudaSuccess) {
                record_mhc_side_err(e, "mHC side fork event wait");
                return false;
            }
            return true;
        };
        ops.record_join = [ev_join, record_mhc_side_err](cudaStream_t side_s) -> bool {
            const cudaError_t e = cudaEventRecord(ev_join, side_s);
            if (e != cudaSuccess) {
                record_mhc_side_err(e, "mHC side join event record");
                return false;
            }
            return true;
        };
        ops.wait_join = [ev_join, record_mhc_side_err](cudaStream_t consumer) -> bool {
            const cudaError_t e = cudaStreamWaitEvent(consumer, ev_join, 0);
            if (e != cudaSuccess) {
                record_mhc_side_err(e, "mHC side join event wait");
                return false;
            }
            return true;
        };
        return ops;
    };
    auto arm_mhc_task = [&](mbar::DeferredMhcTask<cudaStream_t>& task, cudaEvent_t ev_join, bool side, bool at_core,
                            std::function<void(cudaStream_t)> fn) -> bool {
        if (!side || !(mhc_side_decode_scope_ || mhc_side_prefill_) ||
            s_mhc_ == nullptr || ev_mhc_fork_ == nullptr || ev_join == nullptr) {
            task.arm(std::move(fn));
            return true;
        }
        const auto ops = make_mhc_side_ops(ev_join);
        if (at_core) {
            task.arm_side(std::move(fn), ops);
            mhc_core_fork_task_ = &task;
            return true;
        }
        return task.arm_forked(std::move(fn), stream_, ops);
    };
    const bool side_attn = mbar::side_stream_attn(mhc_side_mode_);
    const bool side_attn_core = mbar::side_stream_attn_at_core(mhc_side_mode_);
    const bool side_ffn = mbar::side_stream_ffn(mhc_side_mode_);
    const bool p41a_terms_env = msh::env_flag_is_one(std::getenv("DS41_P41A_MHC_TERMS"));
    const bool paired_mhc_env = msh::env_c1_mhc_paired();
    const bool shard_comm_ready =
        mhc_side_decode_scope_ && (s_mhc_ != nullptr) && (ev_mhc_fork_ != nullptr) &&
        (ev_mhc_join_attn_ != nullptr) && (ev_mhc_shard_tx_done_ != nullptr) &&
        (d_mhc_shard_seq_ != nullptr) && (d_mhc_shard_grp_ctr_ != nullptr) &&
        comm_.decode_direct_mr_enabled &&
        (comm_.direct_mr_ring_ctrl_dev != nullptr) && (comm_.direct_mr_ring_dev_state != nullptr);
    const bool shard_attn = msh::can_shard({
        mhc_shard_attn_,
        binv_mhc_smallm,
        defer_attn_mhc,
        mhc_onthefly_fp32_,
        p41a_terms_env,
        paired_mhc_env,
        M,
        H,
        weights_->world_size(),
        shard_comm_ready,
        tp3_mhc_balance_,
    });
    auto shard_attn_rx = [&](cudaStream_t s) {
        const auto* dmr_ds = static_cast<const ds41::comm::GpuRingDevState*>(comm_.direct_mr_ring_dev_state);
        launch_mhc_shard_rx(
            weights_->world_size(), dmr_ds, d_mhc_shard_seq_, M, d_mhc_rsqrt_,
            lw.hc_attn_scale.data, lw.hc_attn_scale.dtype,
            lw.hc_attn_base.data, lw.hc_attn_base.dtype,
            d_pre_mix_b_, d_hc_post_, d_hc_comb_, s);
        record_mhc_side_err(cudaGetLastError(), "launch_mhc_shard_rx");
    };
    auto arm_attn_mhc = [&](std::function<void(cudaStream_t)> full_fn,
                            std::function<void(cudaStream_t)> rsqrt_fn) -> bool {
        if (!shard_attn) {
            return arm_mhc_task(attn_mhc_task, ev_mhc_join_attn_, side_attn, side_attn_core, std::move(full_fn));
        }
        const auto ops = make_mhc_side_ops(ev_mhc_join_attn_);
        attn_mhc_task.arm_side(
            [this, full = std::move(full_fn), rsqrt = std::move(rsqrt_fn),
             &shard_attn_rx, &mark_mhc, record_mhc_side_err](cudaStream_t s) {
                if (!mhc_shard_req_.taken) {
                    full(s);
                    return;
                }
                mark_mhc(s, p38a::AttnMhcStart);
                if (rsqrt) {
                    rsqrt(s);
                    const cudaError_t re = cudaGetLastError();
                    if (re != cudaSuccess) {
                        record_mhc_side_err(re, "DS41_MHC_SHARDED attn rsqrt");
                        return;
                    }
                }
                shard_attn_rx(s);
                if (mhc_side_err_ != cudaSuccess) return;
                mark_mhc(s, p38a::AttnMhcEnd);
            },
            ops);
        if (side_attn && side_attn_core && (mhc_side_decode_scope_ || mhc_side_prefill_)) {
            mhc_core_fork_task_ = &attn_mhc_task;
        }
        mhc_shard_req_.armed = true;
        mhc_shard_req_.taken = false;
        mhc_shard_req_.layer = layer_id;
        mhc_shard_req_.rows  = M;
        mhc_shard_req_.h4    = d_h4;
        mhc_shard_req_.hc_fn = static_cast<const float*>(lw.hc_attn_fn.data);
        mhc_shard_req_.task  = &attn_mhc_task;
        return true;
    };
    // Every return joins a pending fork, so stream capture never ends unjoined,
    // and drops all stack task pointers before they leave scope.
    struct MhcForkJoinGuard {
        Ds41Tp4Runtime* rt;
        mbar::DeferredMhcTask<cudaStream_t>& attn;
        mbar::DeferredMhcTask<cudaStream_t>& ffn;
        ~MhcForkJoinGuard() {
            rt->mhc_core_fork_task_ = nullptr;
            rt->mhc_shard_req_      = MhcShardReq{};
            bool cleanup_failed = false;
            if (rt->mhc_attn_tx_forked_ && rt->s_mhc_ != nullptr && rt->ev_mhc_shard_tx_done_ != nullptr) {
                const cudaError_t rec_err = cudaEventRecord(rt->ev_mhc_shard_tx_done_, rt->s_mhc_);
                if (rec_err != cudaSuccess) {
                    cleanup_failed = true;
                    if (rt->mhc_side_err_ == cudaSuccess) {
                        rt->mhc_side_err_      = rec_err;
                        rt->mhc_side_err_what_ = "DS41_MHC_SHARDED attn tx cleanup record";
                    }
                } else {
                    const cudaError_t wait_err = cudaStreamWaitEvent(rt->stream_, rt->ev_mhc_shard_tx_done_, 0);
                    if (wait_err != cudaSuccess) {
                        cleanup_failed = true;
                        if (rt->mhc_side_err_ == cudaSuccess) {
                            rt->mhc_side_err_      = wait_err;
                            rt->mhc_side_err_what_ = "DS41_MHC_SHARDED attn tx cleanup wait";
                        }
                    } else {
                        rt->mhc_attn_tx_forked_ = false;
                    }
                }
            }
            const bool attn_joined = attn.join_if_forked(rt->stream_);
            const bool ffn_joined  = ffn.join_if_forked(rt->stream_);
            if (!attn_joined || !ffn_joined || rt->mhc_attn_tx_forked_) {
                cleanup_failed = true;
            }
            if (cleanup_failed) {
                bool drained_eager = false;
                if (rt->s_mhc_ != nullptr) {
                    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(rt->s_mhc_, &cap_st) == cudaSuccess &&
                        cap_st == cudaStreamCaptureStatusNone) {
                        if (cudaStreamSynchronize(rt->s_mhc_) == cudaSuccess) {
                            drained_eager = true;
                            rt->mhc_attn_tx_forked_ = false;
                        }
                    }
                }
                if (!drained_eager || rt->mhc_recovery_fatal_) {
                    rt->mhc_recovery_fatal_ = true;
                    if (rt->comm_.poison_ring) rt->comm_.poison_ring();
                }
            }
        }
    } mhc_fork_join_guard{this, attn_mhc_task, ffn_mhc_task};

    const int x_q_grid = (M_mhc * (H >> 5) + 15) / 16;
    const int x_q_grid_q = (M_mhc_q * (H >> 5) + 15) / 16;

    // Pass 24B: Wire Pass 21B pre-split hc_fn + 128T 2-CTA/SM fused-Sinkhorn mHC into single-layer prefill
    // (speeds up BOTH CED L20..L36 Cyclic-4 AND Mode-0 Block-SP PF_4K; 0-ULP & BINV=1 exact!).
    const bool p21b_mhc_on =
        env_prefill_mhc_p13e() && ds41::prefill_p21b::env_prefill_mhc_p21b() && (H == kHiddenSize);
    // DS41_PREFILL_MHC_W1: all rows are here and none is cropped inside this layer.
    const bool w1_p21b = !sp_active && M_q == M && mhc_w1(ds41::prefill_p21b::kMhcW1P21b, M);

    // 1. Attention sub-block with pipelined 4-stream mHC (runs on M/4 rows/rank when sp_active!)
    bool attn_x_fp8_ready = false;
    bool attn_sinkhorn_full_m = false;
    prof_start();
    if (attn_carry.attn_input_ready) {
        // Pass 9C / 17B / 24B: `attn_input_ready` means `d_x_norm_`, `d_act_fp8_`, `d_act_scale_` (and
        // `d_mhc_rsqrt_` in small-M) were already produced by Layer L-1 Step 3!
        const bool smallm_split = (!force_prefill_kernels) && (M <= 128 || binv_mhc_smallm) && !sp_active;
        if (attn_carry.attn_mhc_sinkhorn_done) {
            // Pass 24B: Step 3 of Layer L-1 already fused Sinkhorn for all M_mhc rows into pm_b_sp/post_sp/comb_sp!
            attn_sinkhorn_full_m = true;
        } else if (!attn_carry.attn_mhc_coeff_ready && force_prefill_kernels) {
            // Left by the split step 3 of layer L-1. This layer may compute fewer rows than it left.
            const auto project = [&](cudaStream_t s) {
                launch_prefill_mhc_proj(d_h4_q, lw.hc_attn_fn, d_hc_attn_hilo_[layer_id], d_mhc_rsqrt_ + delta_q,
                                        M_q, s, lw.hc_attn_scale, lw.hc_attn_base, d_pre_mix_b_);
            };
            if (M_q == M) attn_mhc_task.arm(project);
            else if (M_q > 0) project(stream_);
        } else if (!attn_carry.attn_mhc_coeff_ready) {
            if (defer_attn_mhc) {
                if (!arm_attn_mhc([&](cudaStream_t s) {
                    mark_mhc(s, p38a::AttnMhcStart);
                    (void)launch_mhc_proj_smallm_split(
                        d_h4, lw.hc_attn_fn, d_hc_attn_hilo_[layer_id], d_mhc_rsqrt_, M, s,
                        &lw.hc_attn_scale, &lw.hc_attn_base, d_pre_mix_b_, d_hc_post_, d_hc_comb_);
                    mark_mhc(s, p38a::AttnMhcEnd);
                }, /*rsqrt_fn=*/nullptr) || !check_mhc_side_err("mHC attention fork")) {
                    return false;
                }
            } else if (M_mhc_q > 0) {
                (void)launch_mhc_proj_smallm_split(
                    d_h4_q, lw.hc_attn_fn, d_hc_attn_hilo_[layer_id], d_mhc_rsqrt_ + delta_q, M_mhc_q, stream_,
                    &lw.hc_attn_scale, &lw.hc_attn_base, d_pre_mix_b_, d_hc_post_, d_hc_comb_);
            }
        } else if (!smallm_split && M_mhc_q > 0) {
            rt_mhc_split_sinkhorn_kernel<<<M_mhc_q, 16, 0, stream_>>>(
                mix_sp + static_cast<size_t>(mix_q_off) * 24,
                lw.hc_attn_scale.data, lw.hc_attn_scale.dtype,
                lw.hc_attn_base.data, lw.hc_attn_base.dtype,
                pm_b_sp, post_sp, comb_sp, M_mhc_q);
        }
        attn_x_fp8_ready = true;
    } else if (split_attn_mhc) {
        const int need_x_norm = (is_kv_source_layer(layer_id) || is_index_source_layer(layer_id)) ? 1 : 0;
        rt_mhc_prefill_premix_kernel<false><<<M, 256, 0, stream_>>>(
            d_h4, nullptr, nullptr, nullptr, d_pre_mix, static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
            nullptr, d_mhc_rsqrt_, d_x_norm_, d_act_fp8_, d_act_scale_, M, kRmsNormEps, need_x_norm);
        attn_mhc_task.arm([&](cudaStream_t s) {
            launch_prefill_mhc_proj(d_h4, lw.hc_attn_fn, d_hc_attn_hilo_[layer_id], d_mhc_rsqrt_, M, s,
                                    lw.hc_attn_scale, lw.hc_attn_base, d_pre_mix_b_);
        });
        attn_x_fp8_ready = true;
    } else if (((M > 128 && !binv_mhc_smallm) || force_prefill_kernels || (M_q < M)) && lw.hc_attn_fn.dtype == ds41::pack::DTYPE_F32 &&
               lw.attn_norm.dtype == ds41::pack::DTYPE_BF16 && ((H & 63) == 0)) {
        if (mhc_onthefly_fp32_ || d_hc_attn_hilo_[layer_id] != nullptr) {
            const int need_x_norm = (is_kv_source_layer(layer_id) || is_index_source_layer(layer_id)) ? 1 : 0;
            const bool p21b_s1_elig = (sp_active || w1_p21b) && (M_mhc > 0) && (!sp_cyclic4 || c4_hc_3bank_ok);
            const uint4* p21b_hilo_s1 = p21b_s1_elig ? p21b_hilo(lw.hc_attn_fn, d_hc_attn_hilo_[layer_id]) : nullptr;
            if (p21b_s1_elig && ds41::prefill_p21b::should_use_mhc_p21b(
                    p21b_mhc_on, M_mhc, H, p21b_hilo_s1 != nullptr,
                    lw.attn_norm.dtype == ds41::pack::DTYPE_BF16)) {
                const int g = ds41::prefill_p21b::mhc_p21b_grid(M_mhc, sm_count_, need_x_norm);
                launch_mhc_p21b<2>(g, stream_,
                    h4_a_sp, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    pm_a_sp, p21b_hilo_s1,
                    lw.hc_attn_scale.data, lw.hc_attn_scale.dtype,
                    lw.hc_attn_base.data, lw.hc_attn_base.dtype,
                    static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                    nullptr, pm_b_sp, post_sp, comb_sp,
                    p21b_x_scratch(g), x_sp, fp8_sp, sc_sp, nullptr,
                    M_mhc, H, kRmsNormEps, need_x_norm, /*x_norm_evict_last=*/false);
                attn_sinkhorn_full_m = true;
            } else {
                if (M_mhc > 0) {
                    if (mhc_onthefly_fp32_) {
                        rt_mhc_project_and_pre_mix_fused_hilo_kernel<true><<<(M_mhc + 15) / 16, 128, 0, stream_>>>(
                            h4_a_sp, pm_a_sp, lw.hc_attn_fn.data,
                            static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                            mix_sp, x_sp, fp8_sp, sc_sp, M_mhc, H, kRmsNormEps, need_x_norm);
                    } else {
                        rt_mhc_project_and_pre_mix_fused_hilo_kernel<false><<<(M_mhc + 15) / 16, 128, 0, stream_>>>(
                            h4_a_sp, pm_a_sp, d_hc_attn_hilo_[layer_id],
                            static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                            mix_sp, x_sp, fp8_sp, sc_sp, M_mhc, H, kRmsNormEps, need_x_norm);
                    }
                }
                if (M_mhc_q > 0) {
                    rt_mhc_split_sinkhorn_kernel<<<M_mhc_q, 16, 0, stream_>>>(
                        mix_sp + static_cast<size_t>(mix_q_off) * 24,
                        lw.hc_attn_scale.data, lw.hc_attn_scale.dtype,
                        lw.hc_attn_base.data, lw.hc_attn_base.dtype,
                        pm_b_sp, post_sp, comb_sp, M_mhc_q);
                }
            }
        } else {
            // Fallback if pre-packed hi/lo unavailable
            if (M_mhc > 0) {
                rt_mhc_project_and_pre_mix_fused_f32_kernel<<<(M_mhc + 31) / 32, 256, 0, stream_>>>(
                    h4_a_sp, pm_a_sp, static_cast<const float*>(lw.hc_attn_fn.data),
                    mix_sp, x_sp, rsqrt_sp, M_mhc, H, kRmsNormEps);
            }
            if (M_mhc_q > 0) {
                rt_mhc_split_sinkhorn_kernel<<<M_mhc_q, 16, 0, stream_>>>(
                    mix_sp + static_cast<size_t>(mix_q_off) * 24,
                    lw.hc_attn_scale.data, lw.hc_attn_scale.dtype,
                    lw.hc_attn_base.data, lw.hc_attn_base.dtype,
                    pm_b_sp, post_sp, comb_sp, M_mhc_q);
            }
            if (M_mhc > 0) {
                rt_rmsnorm_scale_and_quant_fp8_kernel<<<x_q_grid, 128, 0, stream_>>>(
                    x_sp, rsqrt_sp, static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                    fp8_sp, sc_sp, M_mhc, H);
            }
        }
        attn_x_fp8_ready = true;
    } else if (defer_attn_mhc) {
        // Pass 17B: Cold entry (L0, L1 after Engram, L14 after Engram, standalone): compute ONLY
        // Attention input (`x_norm`, `act_fp8`, `act_scale`) now and defer `rsqrt + mhc_proj(d_h4)`
        // strictly behind Attention's RoCE AllReduce (after Engram mutation!).
        // DS41_GLP_FUSED: Layer L-1 already wrote this exact pre-mix/RMSNorm/MXFP8 output.
        if (!glp_attn_x_ready) {
            rt_mhc_pre_mix_rmsnorm_kernel<<<M, 256, 0, stream_>>>(
                d_h4, d_pre_mix, lw.attn_norm.data, lw.attn_norm.dtype, d_x_norm_, M, H, kRmsNormEps,
                d_act_fp8_, d_act_scale_);
        }
        attn_x_fp8_ready = true;
        auto run_cold_rsqrt = [&](cudaStream_t s) {
            if (d_glp_rsqrt_part_ != nullptr && glp_prev_layer >= 0 && glp_hc_fold_layer_active(glp_prev_layer) &&
                M <= ds41::mhc_behind_ar::kMhcSplitScratchMaxM && H4 == kHcMult * kHiddenSize) {
                // DS41_GLP_FUSED: same FP64 chains and tree as rt_mhc_rsqrt_kernel, one warp per CTA.
                rt_glp_rsqrt_part_kernel<<<dim3(8, M), 32, 0, s>>>(d_h4, d_glp_rsqrt_part_, M);
                rt_glp_rsqrt_final_kernel<<<(M + 127) / 128, 128, 0, s>>>(
                    d_glp_rsqrt_part_, d_mhc_rsqrt_, M, kRmsNormEps);
            } else {
                rt_mhc_rsqrt_kernel<<<M, 256, 0, s>>>(d_h4, d_mhc_rsqrt_, M, H4, kRmsNormEps);
            }
        };
        if (!arm_attn_mhc([&, run_cold_rsqrt](cudaStream_t s) {
            mark_mhc(s, p38a::AttnMhcStart);
            run_cold_rsqrt(s);
            (void)launch_mhc_proj_smallm_split(
                d_h4, lw.hc_attn_fn, d_hc_attn_hilo_[layer_id], d_mhc_rsqrt_, M, s,
                &lw.hc_attn_scale, &lw.hc_attn_base, d_pre_mix_b_, d_hc_post_, d_hc_comb_);
            mark_mhc(s, p38a::AttnMhcEnd);
        }, run_cold_rsqrt) || !check_mhc_side_err("mHC attention fork")) {
            return false;
        }
    } else {
        const bool can_fuse_sk1 = (M_mhc_q == M_mhc && M_mhc_q > 0);
        const int sk_used = launch_mhc_proj(
            h4_a_sp, lw.hc_attn_fn, d_hc_attn_hilo_[layer_id], false,
            can_fuse_sk1 ? &lw.hc_attn_scale : nullptr,
            can_fuse_sk1 ? &lw.hc_attn_base : nullptr,
            can_fuse_sk1 ? pm_b_sp : nullptr,
            can_fuse_sk1 ? post_sp : nullptr,
            can_fuse_sk1 ? comb_sp : nullptr);
        if (sk_used >= 0 && M_mhc_q > 0) {
            rt_mhc_split_sinkhorn_kernel<<<M_mhc_q, 16, 0, stream_>>>(
                mix_sp + static_cast<size_t>(delta_q) * 24,
                lw.hc_attn_scale.data, lw.hc_attn_scale.dtype,
                lw.hc_attn_base.data, lw.hc_attn_base.dtype,
                pm_b_sp, post_sp, comb_sp, M_mhc_q,
                sk_used ? (d_sub_out_ + static_cast<size_t>(delta_q) * 24u * static_cast<size_t>(sk_used)) : nullptr,
                sk_used ? (rsqrt_sp + delta_q) : nullptr,
                sk_used ? sk_used : 4);
        }

        const bool fuse_q = (lw.attn_norm.dtype == ds41::pack::DTYPE_BF16) && ((H & 31) == 0);
        // DS41_GLP_FUSED: Layer L-1 already wrote this exact pre-mix/RMSNorm/MXFP8 output.
        if (!(glp_attn_x_ready && fuse_q)) {
            rt_mhc_pre_mix_rmsnorm_kernel<<<M_mhc, 256, 0, stream_>>>(
                h4_a_sp, pm_a_sp, lw.attn_norm.data, lw.attn_norm.dtype, x_sp, M_mhc, H, kRmsNormEps,
                fuse_q ? fp8_sp : nullptr, fuse_q ? sc_sp : nullptr);
        }
        attn_x_fp8_ready = fuse_q;
    }
    stamp_decode(p36a::offset(layer_id, p36a::AttnQkv));
    if (op_prof_) prof_end(op_prof_->mhc_attn_ms);
    tp2_trace_stage(PfStage::MhcAttn, layer_id);

    const bool can_fuse_smallm_attn_to_ffn =
        (!force_prefill_kernels) && (M_q == M) && (M <= 128 || binv_mhc_smallm) && !sp_active && (lw.hc_ffn_fn.dtype == ds41::pack::DTYPE_F32) &&
        (lw.ffn_norm.dtype == ds41::pack::DTYPE_BF16) && ((H & 31) == 0);
    const bool want_pdl_attn_to_ffn =
        can_fuse_smallm_attn_to_ffn && !glp_hc_fold_layer_active(layer_id) &&
        (M_q > 0) && ds41::pdl_epilogue::fused_epilogue_enabled_for_m(M) &&
        (H == kHiddenSize) && tp_policy_.fused_mhc_epilogue &&
        env_pdl_fused_epilogue() && (d_pdl_epilogue_scratch_ != nullptr) &&
        static_cast<bool>(comm_.allreduce_f32_fused_mhc_epilogue);

    bool attn_wh_armed = false;
    bool attn_wh_high_m = false;
    const std::function<bool(cudaStream_t)> attn_ar_cb =
        (!want_pdl_attn_to_ffn && attn_mhc_task.is_armed()) ? attn_mhc_task.make_callback() : nullptr;
    bool attn_dmr_armed = false;
    bool attn_dmr_use_rsag = false;
    attn_out_bf16_    = false;
    attn_out_bf16_ok_ = w1_p21b && mhc_w1(ds41::prefill_p21b::kMhcW1AttnBf16, M) && mhc_onthefly_fp32_ && !split_ffn_mhc &&
                        lw.hc_ffn_fn.valid() && lw.hc_ffn_fn.dtype == ds41::pack::DTYPE_F32 &&
                        lw.ffn_norm.dtype == ds41::pack::DTYPE_BF16 && !glp_hc_fold_layer_active(layer_id);
    const bool attn_ok = run_attention_sublayer(layer_id, h_slot_ids, h_positions, M, d_x_norm_, d_sub_out_, err_out,
        attn_x_fp8_ready, kv_source_already_written, sp_active, M_q, force_prefill_kernels,
        /*skip_allreduce=*/want_pdl_attn_to_ffn, sp_cyclic4, c4_trim_off,
        &attn_wh_armed, &attn_wh_high_m,
        attn_ar_cb ? &attn_ar_cb : nullptr,
        &attn_dmr_armed, &attn_dmr_use_rsag);
    attn_out_bf16_ok_ = false; // decode has its own calls
    if (!attn_ok) return false;
    if (!check_mhc_side_err("mHC attention side-stream op")) {
        return false;
    }
    if (M_q == 0) {
        return check_cuda(cudaGetLastError(), "forward_single_layer_kv_only", err_out);
    }

    // 1b. Opt-in Weightless GLP v3 (`hc_fold_pre_engram` companion Attention `o_proj`/`wo_b` writer hook)
    if (glp_hc_fold_layer_active(layer_id)) {
        if (sp_active) {
            if (M_mhc_q > 0) {
                if (!check_cuda(
                        ds41::cuda::launch_ds41_glp_project_rows_bf16(
                            d_sub_out_bf16_, glp_layer_dir(layer_id), M_mhc_q, H, glp_alpha_, stream_),
                        "glp_hc_fold_oproj_sp", err_out)) {
                    return false;
                }
            }
        } else if (M_q > 0) {
            if (!check_cuda(
                    ds41::cuda::launch_ds41_glp_project_rows_f32_bf16canon(
                        d_sub_out_, glp_layer_dir(layer_id), M_q, H, glp_alpha_, stream_),
                    "glp_hc_fold_oproj", err_out)) {
                return false;
            }
        }
    }

    if (!want_pdl_attn_to_ffn) stamp_decode(p36a::offset(layer_id, p36a::FfnMhc));

    // DS41_PREFILL_MHC_W1: what follows writes the FFN input of a layer-major chunk where the sweep reads it. The
    // attention had more than H bytes per row in these buffers.
    struct ActScope {
        uint8_t *&fp8, *&scale, *own_fp8, *own_scale;
        const bool bound;
        ~ActScope() { if (bound) fp8 = own_fp8, scale = own_scale; }
    } act_scope{d_act_fp8_, d_act_scale_, d_act_fp8_, d_act_scale_,
                tp1_lm_frame_ != nullptr && mhc_w1(ds41::prefill_p21b::kMhcW1Frame, M)};
    if (act_scope.bound) {
        d_act_fp8_   = tp1_lm_frame_->act_fp8;
        d_act_scale_ = tp1_lm_frame_->act_scale;
    }

    // 2. Super-Fused Attention Post-Update + FFN mHC Project + FFN Pre-Mix + RMSNorm+FP8 Quant!
    //    In SP mode: reads exact BF16 `d_sub_out_bf16_` (from FP32-RS->BF16) on ONLY M/4 rows!
    //    Pass 14D: Also take fused 40-split hilo whenever M_q < M (CED exact-trim tail, e.g. M=256, M_q=128)
    //    so it never falls back to unfused FP32 mHC and stays 100% 0-ULP identical to uncropped M!
    bool ffn_x_fp8_ready = false;
    bool router_ready = false;
    bool attn_bf16 = attn_out_bf16_; // only P21B reads it
    bool h4_due = tp1_lm_one_pass_; // d_h4 is stale, the update behind the experts of the last layer comes here
    const bool can_fuse_attn_to_ffn =
        ((M_q > 128 && !binv_mhc_smallm) || force_prefill_kernels || (M_q < M)) && (lw.hc_ffn_fn.dtype == ds41::pack::DTYPE_F32) &&
        (lw.ffn_norm.dtype == ds41::pack::DTYPE_BF16) && ((H & 63) == 0);
    // Pass 16H: Wire Pass 16C direct_moe_ag (zero standalone pack kernel!) & h4_b-skip (zero 40 KiB/row h4_b!)
    // into SP single-layer / Cyclic-4 CED L20..L34 path (100% 0-ULP bit-exact!).
    const int M_sp_q_stride = sp_active ? sp_stride(M_q) : M_q;
    const size_t moe_ag_q_bytes = static_cast<size_t>(M_sp_q_stride) * kSpMoeAgRowBytes;
    const size_t q_local_cap_m =
        static_cast<size_t>(cfg_.max_batch_tokens) * ds41::tp::max_heads(weights_->world_size()) * kHeadDim * sizeof(__nv_bfloat16);
    const bool ffn_hilo_avail = mhc_onthefly_fp32_ || (d_hc_ffn_hilo_[layer_id] != nullptr);
    // Keep MHC64 / skip_h4b eligibility rank-uniform across all SP ranks so no tail rank
    // with M_mhc_q == M_sp_q_stride - 1 diverges on sp_bf16_dst (and W2 staged overlap).
    const int M_mhc_q_uniform = sp_active
        ? (sp_cyclic4 ? ds41::cyclic4_ced::c4_stride(M_q, sp_ranks()) : M_sp_q_stride)
        : M_mhc_q;
    const bool use_mhc_p13e_s2 =
        sp_active && can_fuse_attn_to_ffn && ffn_hilo_avail &&
        env_prefill_mhc_p13e() && !(env_prefill_mhc64() && M_mhc_q_uniform >= 1024);
    const bool use_direct_moe_ag =
        use_mhc_p13e_s2 && env_prefill_mhc_direct_moe_ag() &&
        (H == kHiddenSize) && (kTopK == 6) &&
        (static_cast<size_t>(sp_ranks()) * moe_ag_q_bytes <= q_local_cap_m);
    // Pass 22A / 24B: Pick rank-disjoint peer quarter (Block-SP) or 3-bank Bank 2 (Cyclic-4)
    // so FFN hc_post/hc_comb NEVER alias Attention's Bank 0 or Bank 1!
    const size_t attn_sk_q_off = attn_sinkhorn_full_m ? static_cast<size_t>(mix_q_off) : 0u;
    float* const pm_b_sp_q = pm_b_sp + attn_sk_q_off * kHcMult;
    float* const post_sp_q = post_sp + attn_sk_q_off * kHcMult;
    float* const comb_sp_q = comb_sp + attn_sk_q_off * 16u;
    const size_t alt_hc_ro = (sp_cyclic4 && c4_hc_3bank_ok)
        ? (2u * c4_hc_bank_stride)
        : (sp_cyclic4
               ? static_cast<size_t>(M_mhc)
               : (static_cast<size_t>((R == 0) ? 1 : 0) * static_cast<size_t>(M_sp_stride)));
    const size_t alt_hc_ro_max = (sp_cyclic4 && c4_hc_3bank_ok)
        ? (2u * c4_hc_bank_stride)
        : (sp_cyclic4
               ? static_cast<size_t>(ds41::cyclic4_ced::c4_stride(M, sp_ranks()))
               : static_cast<size_t>(M_sp_stride));
    const bool next_hilo_ok_for_skip =
        (next_lw_for_fusion == nullptr) || mhc_onthefly_fp32_ ||
        ((layer_id + 1 < kNumLayers) && (d_hc_attn_hilo_[layer_id + 1] != nullptr));
    const bool use_skip_h4b =
        tp1_lm_frame_ == nullptr && use_mhc_p13e_s2 && env_prefill_mhc_skip_h4b() && next_hilo_ok_for_skip &&
        (d_sub_out_band_bf16_ != nullptr) && (sp_cyclic4 || comm_.w2_direct_mr_enabled) &&
        (alt_hc_ro_max + static_cast<size_t>(M_mhc_q_uniform) <= static_cast<size_t>(cfg_.max_batch_tokens));
    if (last_prefill_diag_.pp_mode == 0 && sp_active && M_q == last_prefill_diag_.ma) {
        last_prefill_diag_.use_skip_h4b = use_skip_h4b ? 1 : 0;
    }
    float* ffn_post_sp = use_skip_h4b ? (d_hc_post_ + alt_hc_ro * kHcMult) : post_sp_q;
    float* ffn_comb_sp = use_skip_h4b ? (d_hc_comb_ + alt_hc_ro * 16u) : comb_sp_q;
    if (can_fuse_attn_to_ffn) {
        if (!attn_mhc_task.ensure_ran(stream_) || !check_mhc_side_err("mHC attention join")) {
            return false;
        }
        prof_start();
        if (split_ffn_mhc) {
            rt_mhc_prefill_premix_kernel<true><<<M, 256, 0, stream_>>>(
                d_h4, d_sub_out_, d_hc_post_, d_hc_comb_, d_pre_mix_b_,
                static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                d_h4_b_, d_mhc_rsqrt_b_, d_x_norm_, d_act_fp8_, d_act_scale_, M, kRmsNormEps, /*write_x_norm=*/1);
            ffn_mhc_task.arm([&](cudaStream_t s) {
                launch_prefill_mhc_proj(d_h4_b_, lw.hc_ffn_fn, d_hc_ffn_hilo_[layer_id], d_mhc_rsqrt_b_, M, s,
                                        lw.hc_ffn_scale, lw.hc_ffn_base, d_pre_mix);
            });
        } else if (ffn_hilo_avail) {
            bool s2_sinkhorn_done = false;
            const void* ffn_w_ptr = mhc_onthefly_fp32_ ? lw.hc_ffn_fn.data : static_cast<const void*>(d_hc_ffn_hilo_[layer_id]);
            if (env_prefill_mhc_p13e()) {
                if (sp_active) {
                    if (M_mhc_q > 0) {
                        if (env_prefill_mhc64() && M_mhc_q_uniform >= 1024) {
                            const int g = ds41_mhc64_grid(M_mhc_q, sm_count_, /*write_x_norm=*/1);
                            if (mhc_onthefly_fp32_) {
                                rt_mhc_post_update_next_fused_mhc64_kernel<true, true><<<g, 256, kMhc64DynSmemBytes, stream_>>>(
                                    h4_a_sp_q, d_sub_out_bf16_, post_sp_q, comb_sp_q,
                                    pm_b_sp_q, ffn_w_ptr,
                                    static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                                    h4_b_sp, mix_sp, x_sp, fp8_sp, sc_sp,
                                    M_mhc_q, H, kRmsNormEps, /*write_x_norm=*/1);
                            } else {
                                rt_mhc_post_update_next_fused_mhc64_kernel<true, false><<<g, 256, kMhc64DynSmemBytes, stream_>>>(
                                    h4_a_sp_q, d_sub_out_bf16_, post_sp_q, comb_sp_q,
                                    pm_b_sp_q, ffn_w_ptr,
                                    static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                                    h4_b_sp, mix_sp, x_sp, fp8_sp, sc_sp,
                                    M_mhc_q, H, kRmsNormEps, /*write_x_norm=*/1);
                            }
                        } else {
                            uint8_t* direct_packed_q = use_direct_moe_ag
                                ? (reinterpret_cast<uint8_t*>(d_q_local_) + static_cast<size_t>(R) * moe_ag_q_bytes)
                                : nullptr;
                            const bool skip_local_fp8 = use_direct_moe_ag && sp_cyclic4;
                            const uint4* p21b_hilo_s2 = p21b_hilo(lw.hc_ffn_fn, d_hc_ffn_hilo_[layer_id]);
                            if (ds41::prefill_p21b::should_use_mhc_p21b(
                                    p21b_mhc_on, M_mhc_q, H, p21b_hilo_s2 != nullptr,
                                    lw.ffn_norm.dtype == ds41::pack::DTYPE_BF16)) {
                                const int g = ds41::prefill_p21b::mhc_p21b_grid(M_mhc_q, sm_count_, /*write_x_norm=*/1);
                                router_ready = launch_ffn_mhc_p21b(
                                    lw, g, M_mhc_q, h4_a_sp_q, d_sub_out_bf16_, post_sp_q, comb_sp_q,
                                    pm_b_sp_q, p21b_hilo_s2, use_skip_h4b ? nullptr : h4_b_sp,
                                    pm_a_sp_q, ffn_post_sp, ffn_comb_sp, p21b_x_scratch(g), x_sp,
                                    skip_local_fp8 ? nullptr : fp8_sp, skip_local_fp8 ? nullptr : sc_sp,
                                    direct_packed_q, ds41::prefill_p21b::kMoeAgLegacyRowBytes,
                                    rsqrt_sp, d_router_raw_, stream_,
                                    !last_moe_only && (M_q >= 4096 || (sp_cyclic4 && force_prefill_kernels)) &&
                                    (sp_cyclic4 || M == M_q));
                                s2_sinkhorn_done = true;
                            } else {
                                const int g = ds41_mhc_p13e_grid(M_mhc_q, sm_count_, /*write_x_norm=*/1);
                                if (mhc_onthefly_fp32_) {
                                    rt_mhc_post_update_next_fused_p13e_kernel<true, true><<<g, 128, 0, stream_>>>(
                                        h4_a_sp_q, d_sub_out_bf16_, post_sp_q, comb_sp_q,
                                        pm_b_sp_q, ffn_w_ptr,
                                        static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                                        use_skip_h4b ? nullptr : h4_b_sp, mix_sp, x_sp,
                                        skip_local_fp8 ? nullptr : fp8_sp, skip_local_fp8 ? nullptr : sc_sp,
                                        M_mhc_q, H, kRmsNormEps, /*write_x_norm=*/1,
                                        /*sub_band_cols=*/0, direct_packed_q);
                                } else {
                                    rt_mhc_post_update_next_fused_p13e_kernel<true, false><<<g, 128, 0, stream_>>>(
                                        h4_a_sp_q, d_sub_out_bf16_, post_sp_q, comb_sp_q,
                                        pm_b_sp_q, ffn_w_ptr,
                                        static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                                        use_skip_h4b ? nullptr : h4_b_sp, mix_sp, x_sp,
                                        skip_local_fp8 ? nullptr : fp8_sp, skip_local_fp8 ? nullptr : sc_sp,
                                        M_mhc_q, H, kRmsNormEps, /*write_x_norm=*/1,
                                        /*sub_band_cols=*/0, direct_packed_q);
                                }
                            }
                        }
                    }
                } else if (const uint4* const hilo = w1_p21b ? p21b_hilo(lw.hc_ffn_fn, d_hc_ffn_hilo_[layer_id]) : nullptr) {
                    const int g = ds41::prefill_p21b::mhc_p21b_grid(M, sm_count_, /*write_x_norm=*/1);
                    MhcFirstUpdate first{};
                    if (std::exchange(h4_due, false)) {
                        first = {tp1_lm_frame_->moe_out, tp1_lm_frame_->hc_post, tp1_lm_frame_->hc_comb};
                    }
                    const auto step = [&](const auto* sub) {
                        return launch_ffn_mhc_p21b(
                            lw, g, M, first.sub ? d_h4_b_ : d_h4, sub, d_hc_post_, d_hc_comb_, d_pre_mix_b_, hilo,
                            first.sub ? nullptr : d_h4_b_, d_pre_mix, first.sub ? tp1_lm_frame_->hc_post : d_hc_post_,
                            first.sub ? tp1_lm_frame_->hc_comb : d_hc_comb_, p21b_x_scratch(g), d_x_norm_, d_act_fp8_,
                            d_act_scale_, nullptr, 0, d_mhc_rsqrt_, d_router_raw_, stream_,
                            /*eligible=*/!last_moe_only && M >= 4096 && d_mhc_rsqrt_ != nullptr, first);
                    };
                    router_ready = std::exchange(attn_bf16, false) ? step(reinterpret_cast<const __nv_bfloat16*>(d_sub_out_))
                                                                   : step(d_sub_out_);
                    s2_sinkhorn_done = true;
                } else {
                    if (env_prefill_mhc64() && M_q >= 1024) {
                        const int g = ds41_mhc64_grid(M_q, sm_count_, /*write_x_norm=*/1);
                        if (mhc_onthefly_fp32_) {
                            rt_mhc_post_update_next_fused_mhc64_kernel<false, true><<<g, 256, kMhc64DynSmemBytes, stream_>>>(
                                d_h4_q, d_sub_out_, d_hc_post_, d_hc_comb_,
                                d_pre_mix_b_, ffn_w_ptr,
                                static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                                d_h4_b_, d_hc_mixes_, d_x_norm_, d_act_fp8_, d_act_scale_,
                                M_q, H, kRmsNormEps, /*write_x_norm=*/1);
                        } else {
                            rt_mhc_post_update_next_fused_mhc64_kernel<false, false><<<g, 256, kMhc64DynSmemBytes, stream_>>>(
                                d_h4_q, d_sub_out_, d_hc_post_, d_hc_comb_,
                                d_pre_mix_b_, ffn_w_ptr,
                                static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                                d_h4_b_, d_hc_mixes_, d_x_norm_, d_act_fp8_, d_act_scale_,
                                M_q, H, kRmsNormEps, /*write_x_norm=*/1);
                        }
                    } else {
                        const int g = ds41_mhc_p13e_grid(M_q, sm_count_, /*write_x_norm=*/1);
                        if (mhc_onthefly_fp32_) {
                            rt_mhc_post_update_next_fused_p13e_kernel<false, true><<<g, 128, 0, stream_>>>(
                                d_h4_q, d_sub_out_, d_hc_post_, d_hc_comb_,
                                d_pre_mix_b_, ffn_w_ptr,
                                static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                                d_h4_b_, d_hc_mixes_, d_x_norm_, d_act_fp8_, d_act_scale_,
                                M_q, H, kRmsNormEps, /*write_x_norm=*/1);
                        } else {
                            rt_mhc_post_update_next_fused_p13e_kernel<false, false><<<g, 128, 0, stream_>>>(
                                d_h4_q, d_sub_out_, d_hc_post_, d_hc_comb_,
                                d_pre_mix_b_, ffn_w_ptr,
                                static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                                d_h4_b_, d_hc_mixes_, d_x_norm_, d_act_fp8_, d_act_scale_,
                                M_q, H, kRmsNormEps, /*write_x_norm=*/1);
                        }
                    }
                }
            } else if (sp_active) {
                if (M_mhc_q > 0) {
                    if (mhc_onthefly_fp32_) {
                        rt_mhc_post_update_next_fused_hilo_kernel<true, true><<<(M_mhc_q + 15) / 16, 128, 0, stream_>>>(
                            h4_a_sp_q, d_sub_out_bf16_, post_sp_q, comb_sp_q,
                            pm_b_sp_q, ffn_w_ptr,
                            static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                            h4_b_sp, mix_sp, x_sp, fp8_sp, sc_sp,
                            M_mhc_q, H, kRmsNormEps, /*write_x_norm=*/1);
                    } else {
                        rt_mhc_post_update_next_fused_hilo_kernel<true, false><<<(M_mhc_q + 15) / 16, 128, 0, stream_>>>(
                            h4_a_sp_q, d_sub_out_bf16_, post_sp_q, comb_sp_q,
                            pm_b_sp_q, ffn_w_ptr,
                            static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                            h4_b_sp, mix_sp, x_sp, fp8_sp, sc_sp,
                            M_mhc_q, H, kRmsNormEps, /*write_x_norm=*/1);
                    }
                }
            } else {
                if (mhc_onthefly_fp32_) {
                    rt_mhc_post_update_next_fused_hilo_kernel<false, true><<<(M_q + 15) / 16, 128, 0, stream_>>>(
                        d_h4_q, d_sub_out_, d_hc_post_, d_hc_comb_,
                        d_pre_mix_b_, ffn_w_ptr,
                        static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                        d_h4_b_, d_hc_mixes_, d_x_norm_, d_act_fp8_, d_act_scale_,
                        M_q, H, kRmsNormEps, /*write_x_norm=*/1);
                } else {
                    rt_mhc_post_update_next_fused_hilo_kernel<false, false><<<(M_q + 15) / 16, 128, 0, stream_>>>(
                        d_h4_q, d_sub_out_, d_hc_post_, d_hc_comb_,
                        d_pre_mix_b_, ffn_w_ptr,
                        static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                        d_h4_b_, d_hc_mixes_, d_x_norm_, d_act_fp8_, d_act_scale_,
                        M_q, H, kRmsNormEps, /*write_x_norm=*/1);
                }
            }
            if (M_mhc_q > 0 && !s2_sinkhorn_done) {
                rt_mhc_split_sinkhorn_kernel<<<M_mhc_q, 16, 0, stream_>>>(
                    mix_sp,
                    lw.hc_ffn_scale.data, lw.hc_ffn_scale.dtype,
                    lw.hc_ffn_base.data, lw.hc_ffn_base.dtype,
                    sp_active ? pm_a_sp_q : d_pm_q, ffn_post_sp, ffn_comb_sp, M_mhc_q);
            }
        } else {
            if (sp_active) {
                if (M_mhc_q > 0) {
                    rt_mhc_post_update_next_fused_f32_kernel<true><<<(M_mhc_q + 31) / 32, 256, 0, stream_>>>(
                        h4_a_sp_q, d_sub_out_bf16_, post_sp_q, comb_sp_q,
                        pm_b_sp_q, static_cast<const float*>(lw.hc_ffn_fn.data),
                        h4_b_sp, mix_sp, x_sp, rsqrt_sp, M_mhc_q, H, kRmsNormEps);
                }
            } else {
                rt_mhc_post_update_next_fused_f32_kernel<false><<<(M_q + 31) / 32, 256, 0, stream_>>>(
                    d_h4_q, d_sub_out_, d_hc_post_, d_hc_comb_,
                    d_pre_mix_b_, static_cast<const float*>(lw.hc_ffn_fn.data),
                    d_h4_b_, d_hc_mixes_, d_x_norm_, d_mhc_rsqrt_, M_q, H, kRmsNormEps);
            }
            if (M_mhc_q > 0) {
                rt_mhc_split_sinkhorn_kernel<<<M_mhc_q, 16, 0, stream_>>>(
                    mix_sp,
                    lw.hc_ffn_scale.data, lw.hc_ffn_scale.dtype,
                    lw.hc_ffn_base.data, lw.hc_ffn_base.dtype,
                    sp_active ? pm_a_sp_q : d_pm_q, post_sp, comb_sp, M_mhc_q);
                rt_rmsnorm_scale_and_quant_fp8_kernel<<<x_q_grid_q, 128, 0, stream_>>>(
                    x_sp, rsqrt_sp, static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                    fp8_sp, sc_sp, M_mhc_q, H);
            }
        }
        ffn_x_fp8_ready = true;
        if (op_prof_) prof_end(op_prof_->mhc_ffn_ms);
    } else if (can_fuse_smallm_attn_to_ffn) {
        prof_start();
        bool pdl_fused_done = false;
        float* const rsqrt_h4b = (d_mhc_rsqrt_b_ != nullptr) ? d_mhc_rsqrt_b_ : d_mhc_rsqrt_;
        if (want_pdl_attn_to_ffn) {
            ds41::mhc_behind_ar::ArOverlapArmGuard<cudaStream_t> attn_ar_guard(
                &comm_.set_next_ar_overlap_fn, attn_mhc_task.make_callback());
            if (attn_wh_armed) {
                if (!comm_.wormhole_finish_fused_mhc_epilogue(
                        d_h4, d_hc_post_, d_hc_comb_,
                        d_pre_mix_b_, static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                        d_h4_b_, rsqrt_h4b, d_x_norm_, d_act_fp8_, d_act_scale_,
                        d_pdl_epilogue_scratch_, M, H, kRmsNormEps, attn_wh_high_m, stream_)) {
                    if (err_out) *err_out = "TP4 Pass 15Q Wormhole fused mHC epilogue (attn->ffn) failed";
                    return false;
                }
                pdl_fused_done = true;
            } else if (attn_dmr_armed) {
                if (!comm_.direct_mr_finish_fused_mhc_epilogue(
                        d_h4, d_hc_post_, d_hc_comb_,
                        d_pre_mix_b_, static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                        d_h4_b_, rsqrt_h4b, d_x_norm_, d_act_fp8_, d_act_scale_,
                        d_pdl_epilogue_scratch_, M, H, kRmsNormEps, attn_dmr_use_rsag,
                        comm::RingArSite::Attention, stream_)) {
                    if (err_out) *err_out = "TP4 Pass 17D Direct-MR 1-Wave fused mHC epilogue (attn->ffn) failed";
                    return false;
                }
                pdl_fused_done = true;
            } else {
                const uint32_t seq = comm_seq_++;
                if (!comm::ring_p41a_staged_epilogue(comm_, binv_mhc_smallm,
                        d_sub_out_, d_h4, d_hc_post_, d_hc_comb_,
                        d_pre_mix_b_, static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                        d_h4_b_, rsqrt_h4b, d_x_norm_, d_act_fp8_, d_act_scale_,
                        d_pdl_epilogue_scratch_, M, H, kRmsNormEps,
                        comm::RingArSite::Attention, stream_, seq, &pdl_fused_done)) {
                    if (err_out) *err_out = "TP4 Pass 15C fused Ring-mHC epilogue (attn->ffn) failed";
                    return false;
                }
                if (!pdl_fused_done) {
                    if (!run_allreduce_f32(d_sub_out_, static_cast<size_t>(M) * H, err_out,
                                           /*bf16_ag_exact=*/true, comm::RingArSite::Attention)) {
                        return false;
                    }
                }
            }
            // Attribute the inseparable receive/post-update to attn_wo_ar.
            stamp_decode(p36a::offset(layer_id, p36a::FfnMhc));
        }
        // Pass 17B Safety Spec #4: Guarantee deferred Attention mHC ran EXACTLY ONCE before any
        // fallback post-update kernel reads `d_hc_post_`/`d_hc_comb_`/`d_pre_mix_b_`!
        if (!attn_mhc_task.ensure_ran(stream_) || !check_mhc_side_err("mHC attention join")) {
            return false;
        }
        if (!pdl_fused_done) {
            if (env_decode_fused() && H == kHiddenSize && d_mhc_x_raw_tmp_ != nullptr &&
                d_mhc_sq_h4_8_ != nullptr && d_mhc_sq_x_8_ != nullptr) {
                ds41::decode_fused::launch_mhc_post_update_rsqrt_premix_p12<false>(
                    d_h4, d_sub_out_, d_hc_post_, d_hc_comb_,
                    d_pre_mix_b_, static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                    d_h4_b_, rsqrt_h4b, d_x_norm_, d_act_fp8_, d_act_scale_,
                    d_mhc_x_raw_tmp_, d_mhc_sq_h4_8_, d_mhc_sq_x_8_,
                    M, H, kRmsNormEps, stream_);
            } else {
                rt_mhc_post_update_rsqrt_premix_kernel<false><<<M, 256, 0, stream_>>>(
                    d_h4, d_sub_out_, d_hc_post_, d_hc_comb_,
                    d_pre_mix_b_, static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                    d_h4_b_, rsqrt_h4b, d_x_norm_, d_act_fp8_, d_act_scale_,
                    M, H, kRmsNormEps);
            }
        }
        if (defer_ffn_mhc) {
            if (!arm_mhc_task(ffn_mhc_task, ev_mhc_join_ffn_, side_ffn, /*at_core=*/false, [&, rsqrt_h4b](cudaStream_t s) {
                mark_mhc(s, p38a::MoeMhcStart);
                (void)launch_mhc_proj_smallm_split(
                    d_h4_b_, lw.hc_ffn_fn, d_hc_ffn_hilo_[layer_id], rsqrt_h4b, M, s,
                    &lw.hc_ffn_scale, &lw.hc_ffn_base, d_pre_mix, d_hc_post_, d_hc_comb_);
                mark_mhc(s, p38a::MoeMhcEnd);
            }) || !check_mhc_side_err("mHC FFN fork")) {
                return false;
            }
        } else {
            (void)launch_mhc_proj_smallm_split(
                d_h4_b_, lw.hc_ffn_fn, d_hc_ffn_hilo_[layer_id], rsqrt_h4b, M, stream_,
                &lw.hc_ffn_scale, &lw.hc_ffn_base, d_pre_mix, d_hc_post_, d_hc_comb_);
        }
        ffn_x_fp8_ready = true;
        if (op_prof_) prof_end(op_prof_->mhc_ffn_ms);
    } else {
        if (!attn_mhc_task.ensure_ran(stream_) || !check_mhc_side_err("mHC attention join")) {
            return false;
        }
        prof_start();
        if (sp_active) {
            rt_mhc_post_update_kernel<true><<<dim3((H / 8 + 255) / 256, M_mhc_q), 256, 0, stream_>>>(
                h4_a_sp_q, d_sub_out_bf16_, post_sp_q, comb_sp_q, h4_b_sp, M_mhc_q, H);
        } else {
            rt_mhc_post_update_kernel<false><<<dim3((H / 8 + 255) / 256, M_q), 256, 0, stream_>>>(
                d_h4_q, d_sub_out_, d_hc_post_, d_hc_comb_, d_h4_b_, M_q, H);
        }
        if (op_prof_) prof_end(op_prof_->mhc_attn_ms);

        prof_start();
        const int sk_used = launch_mhc_proj(h4_b_sp, lw.hc_ffn_fn, d_hc_ffn_hilo_[layer_id]);
        rt_mhc_split_sinkhorn_kernel<<<M_mhc_q, 16, 0, stream_>>>(
            mix_sp,
            lw.hc_ffn_scale.data, lw.hc_ffn_scale.dtype,
            lw.hc_ffn_base.data, lw.hc_ffn_base.dtype,
            sp_active ? pm_a_sp_q : d_pm_q, ffn_post_sp, ffn_comb_sp, M_mhc_q,
            sk_used ? d_sub_out_ : nullptr,
            sk_used ? rsqrt_sp : nullptr,
            sk_used ? sk_used : 4);

        const bool fuse_q = (lw.ffn_norm.dtype == ds41::pack::DTYPE_BF16) && ((H & 31) == 0);
        rt_mhc_pre_mix_rmsnorm_kernel<<<M_mhc_q, 256, 0, stream_>>>(
            h4_b_sp, pm_b_sp_q, lw.ffn_norm.data, lw.ffn_norm.dtype, x_sp, M_mhc_q, H, kRmsNormEps,
            fuse_q ? fp8_sp : nullptr, fuse_q ? sc_sp : nullptr);
        ffn_x_fp8_ready = fuse_q;
        if (op_prof_) prof_end(op_prof_->mhc_ffn_ms);
    }

    if (h4_due || attn_bf16) {
        if (err_out) *err_out = "prefill mHC: no kernel took what the attention left";
        return false;
    }

    const bool can_fuse_smallm_ffn_to_next =
        (!force_prefill_kernels) && (M_q == M) && (next_lw_for_fusion != nullptr) && (M <= 128 || binv_mhc_smallm) && !sp_active &&
        (next_lw_for_fusion->hc_attn_fn.dtype == ds41::pack::DTYPE_F32) &&
        (next_lw_for_fusion->attn_norm.dtype == ds41::pack::DTYPE_BF16) && ((H & 31) == 0);
    const bool want_pdl_ffn_to_next =
        can_fuse_smallm_ffn_to_next && ds41::pdl_epilogue::fused_epilogue_enabled_for_m(M) &&
        (H == kHiddenSize) && tp_policy_.fused_mhc_epilogue &&
        env_pdl_fused_epilogue() && (d_pdl_epilogue_scratch_ != nullptr) &&
        static_cast<bool>(comm_.allreduce_f32_fused_mhc_epilogue);

    bool moe_wh_armed = false;
    bool moe_wh_high_m = false;
    const std::function<bool(cudaStream_t)> ffn_ar_cb =
        (!want_pdl_ffn_to_next && ffn_mhc_task.is_armed()) ? ffn_mhc_task.make_callback() : nullptr;
    bool moe_dmr_armed = false;
    bool moe_dmr_use_rsag = false;
    bool moe_wh_2w_armed = false;
    // Keep attention, KV writes and both mHC projections on the original
    // BINV path. Only the terminal row has a consumer after L39 routing.
    const int moe_first = last_moe_only ? M_q - 1 : 0;
    const int moe_rows = M_q - moe_first;
    stamp_decode(p36a::offset(layer_id, p36a::RouterShared));
    if (moe_stamps) p36a::stamp_kernel<<<1, 1, 0, stream_>>>(moe_stamps);
    share_h4b_rows_ = use_skip_h4b ? 0 : (sp_active ? -1 : M_q);
    // The FFN post-update of the rows [first, first + rows) of this rank in one launch with the attention input of the
    // layer behind it, for the path without h4_b.
    const auto launch_next_mhc = [&](int first, int rows, const uint4* hilo, float* next_post, float* next_comb) {
        if (rows <= 0) return;
        const int next_lid    = layer_id + 1;
        const int need_x_norm = (is_kv_source_layer(next_lid) || is_index_source_layer(next_lid)) ? 1 : 0;
        const int g = ds41::prefill_p21b::mhc_p21b_grid(rows, sm_count_, need_x_norm);
        const size_t r = static_cast<size_t>(first);
        launch_mhc_p21b<1>(g, stream_,
            h4_a_sp_q + r * H4, d_sub_out_bf16_ + r * H, post_sp_q + r * kHcMult, comb_sp_q + r * 16u,
            d_sub_out_band_bf16_ + r * H, ffn_post_sp + r * kHcMult, ffn_comb_sp + r * 16u,
            pm_a_sp_q + r * kHcMult, hilo,
            next_lw_for_fusion->hc_attn_scale.data, next_lw_for_fusion->hc_attn_scale.dtype,
            next_lw_for_fusion->hc_attn_base.data, next_lw_for_fusion->hc_attn_base.dtype,
            static_cast<const __nv_bfloat16*>(next_lw_for_fusion->attn_norm.data),
            nullptr, pm_b_sp + r * kHcMult, next_post + r * kHcMult, next_comb + r * 16u,
            p21b_x_scratch(g), x_sp + r * H, fp8_sp + r * H, sc_sp + r * (H / 32), nullptr,
            rows, H, kRmsNormEps, need_x_norm, /*x_norm_evict_last=*/false,
            /*ffn_band_cols=*/0, /*ffn_band_row_stride=*/0);
    };
    // DS41_PREFILL_MHC_BEHIND_RS: the same step on the rows whose sum is ready while the reduce-scatter of the experts
    // still moves the others. The transfer reads the output of the experts and writes d_sub_out_band_bf16_ behind these
    // rows. The step writes neither: h4, the mixing weights, the attention input and its scratch in d_o_local_.
    int mhc_rows_done = 0;
    struct OnSummedReset {
        std::function<bool(size_t)>& fn;
        ~OnSummedReset() { fn = nullptr; }
    } on_summed_reset{sp_moe_rs_on_summed_};
    if (comm_.reducescatter_f32_to_bf16_behind && nvme_offload_active_ && sp_active && !sp_cyclic4 && use_skip_h4b &&
        force_prefill_kernels && next_lw_for_fusion != nullptr && M_mhc_q == M_mhc && moe_first == 0 &&
        share_part_ == nullptr && // the parts of a shared pass take turns inside run_moe_sublayer
        ds41::tp2_wave_lm::env_prefill_mhc_behind_rs() && layer_id + 1 < kNumLayers && !split_ffn_mhc &&
        next_lw_for_fusion->hc_attn_fn.dtype == ds41::pack::DTYPE_F32 &&
        !split_prefill_mhc(next_lw_for_fusion->hc_attn_fn, next_lw_for_fusion->attn_norm, d_hc_attn_hilo_[layer_id + 1])) {
        const uint4* const hilo = p21b_hilo(next_lw_for_fusion->hc_attn_fn, d_hc_attn_hilo_[layer_id + 1]);
        if (ds41::prefill_p21b::should_use_mhc_p21b(p21b_mhc_on, M_mhc_q, H, hilo != nullptr,
                                                    next_lw_for_fusion->attn_norm.dtype == ds41::pack::DTYPE_BF16)) {
            sp_moe_rs_on_summed_ = [&, hilo](size_t done) {
                const auto run = ds41::tp2_wave_lm::rows_arrived(done, H, mhc_rows_done, M_mhc_q);
                launch_next_mhc(run.first, run.rows, hilo, post_sp, comb_sp);
                mhc_rows_done += run.rows;
                return check_cuda(cudaPeekAtLastError(), "mHC behind the reduce-scatter", err_out);
            };
        }
    }
    tp2_trace_stage(PfStage::MhcFfn, layer_id);
    if (!run_moe_sublayer(layer_id, moe_rows, d_x_norm_ + moe_first * H, d_sub_out_, err_out,
                          ffn_x_fp8_ready, sp_active, force_prefill_kernels,
                          /*skip_allreduce=*/want_pdl_ffn_to_next, sp_cyclic4, c4_q_off,
                          &moe_wh_armed, &moe_wh_high_m,
                          use_direct_moe_ag, use_skip_h4b ? d_sub_out_band_bf16_ : nullptr,
                          ffn_ar_cb ? &ffn_ar_cb : nullptr,
                          &moe_dmr_armed, &moe_dmr_use_rsag, &moe_wh_2w_armed, moe_first, short_prompt_lpt, router_ready,
                          tail_rows)) {
        return false;
    }

    // The layer-major encoder: the routed experts come with the other chunks (src/runtime/28c_tp1_layer_major.cuh).
    if (tp1_lm_frame_) return check_cuda(cudaGetLastError(), "tp1 layer-major attention", err_out);
    tp2_trace_stage(PfStage::ReduceScatter, layer_id);

    if (moe_stamps) p36a::stamp_kernel<<<1, 1, 0, stream_>>>(moe_stamps + 1);

    // 3. FFN Post-Update — super-fused with Layer L+1 Attention mHC when next_lw_for_fusion provided!
    const bool can_fuse_ffn_to_next =
        (next_lw_for_fusion != nullptr) && ((M_q > 128 && !binv_mhc_smallm) || force_prefill_kernels) &&
        (next_lw_for_fusion->hc_attn_fn.dtype == ds41::pack::DTYPE_F32) &&
        (next_lw_for_fusion->attn_norm.dtype == ds41::pack::DTYPE_BF16) && ((H & 63) == 0);
    prof_start();
    if (can_fuse_ffn_to_next) {
        if (!ffn_mhc_task.ensure_ran(stream_) || !check_mhc_side_err("mHC FFN join")) {
            return false;
        }
        bool s3_sinkhorn_done = false;
        int  s3_next_hc_bank  = 0;
        const int next_lid = layer_id + 1;
        const bool split_next_mhc = split_prefill_mhc(
            next_lw_for_fusion->hc_attn_fn, next_lw_for_fusion->attn_norm,
            (next_lid < kNumLayers) ? d_hc_attn_hilo_[next_lid] : nullptr);
        if (split_next_mhc) {
            const int need_x_norm = (is_kv_source_layer(next_lid) || is_index_source_layer(next_lid)) ? 1 : 0;
            rt_mhc_prefill_premix_kernel<true><<<M, 256, 0, stream_>>>(
                d_h4_b_, d_sub_out_, d_hc_post_, d_hc_comb_, d_pre_mix,
                static_cast<const __nv_bfloat16*>(next_lw_for_fusion->attn_norm.data),
                d_h4, d_mhc_rsqrt_, d_x_norm_, d_act_fp8_, d_act_scale_, M, kRmsNormEps, need_x_norm);
        } else if (use_skip_h4b) {
            if (M_mhc_q > 0) {
                const void* next_w_ptr = mhc_onthefly_fp32_
                    ? next_lw_for_fusion->hc_attn_fn.data
                    : static_cast<const void*>(d_hc_attn_hilo_[next_lid]);
                const int need_x_norm = (is_kv_source_layer(next_lid) || is_index_source_layer(next_lid)) ? 1 : 0;
                const bool p21b_s3_elig = (!sp_cyclic4 || c4_hc_3bank_ok);
                const uint4* p21b_hilo_s3 = p21b_s3_elig
                    ? p21b_hilo(next_lw_for_fusion->hc_attn_fn,
                                    (next_lid < kNumLayers) ? d_hc_attn_hilo_[next_lid] : nullptr)
                    : nullptr;
                if (p21b_s3_elig && ds41::prefill_p21b::should_use_mhc_p21b(
                        p21b_mhc_on, M_mhc_q, H, p21b_hilo_s3 != nullptr,
                        next_lw_for_fusion->attn_norm.dtype == ds41::pack::DTYPE_BF16)) {
                    const int next_bank = sp_cyclic4 ? (1 - attn_hc_bank) : 0;
                    float* const next_post_sp = sp_cyclic4
                        ? (d_hc_post_ + static_cast<size_t>(next_bank) * c4_hc_bank_stride * kHcMult)
                        : post_sp;
                    float* const next_comb_sp = sp_cyclic4
                        ? (d_hc_comb_ + static_cast<size_t>(next_bank) * c4_hc_bank_stride * 16u)
                        : comb_sp;
                    launch_next_mhc(mhc_rows_done, M_mhc_q - mhc_rows_done, p21b_hilo_s3, next_post_sp, next_comb_sp);
                    s3_sinkhorn_done = true;
                    s3_next_hc_bank  = next_bank;
                } else {
                    const int g = ds41_mhc_p13e_grid(M_mhc_q, sm_count_, need_x_norm);
                    if (mhc_onthefly_fp32_) {
                        rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel<true><<<g, 128, 0, stream_>>>(
                            h4_a_sp_q, d_sub_out_bf16_, post_sp_q, comb_sp_q,
                            d_sub_out_band_bf16_, ffn_post_sp, ffn_comb_sp,
                            pm_a_sp_q, next_w_ptr,
                            static_cast<const __nv_bfloat16*>(next_lw_for_fusion->attn_norm.data),
                            mix_sp, x_sp, fp8_sp, sc_sp,
                            M_mhc_q, H, kRmsNormEps, need_x_norm, /*ffn_band_cols=*/0);
                    } else {
                        rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel<false><<<g, 128, 0, stream_>>>(
                            h4_a_sp_q, d_sub_out_bf16_, post_sp_q, comb_sp_q,
                            d_sub_out_band_bf16_, ffn_post_sp, ffn_comb_sp,
                            pm_a_sp_q, next_w_ptr,
                            static_cast<const __nv_bfloat16*>(next_lw_for_fusion->attn_norm.data),
                            mix_sp, x_sp, fp8_sp, sc_sp,
                            M_mhc_q, H, kRmsNormEps, need_x_norm, /*ffn_band_cols=*/0);
                    }
                }
            }
        } else if (sp_active) {
            launch_ffn_to_next(layer_id, *next_lw_for_fusion, d_sub_out_bf16_,
                               {h4_b_sp, ffn_post_sp, ffn_comb_sp, pm_a_sp_q, h4_a_sp_q, mix_sp, x_sp, rsqrt_sp, fp8_sp,
                                sc_sp, M_mhc_q, M_mhc_q_uniform});
        } else {
            // Behind the encoder the next layer may crop its rows, and then it wants the mixes.
            const bool sinkhorn = w1_p21b && next_lid < kNumEncoderLayers;
            s3_sinkhorn_done = launch_ffn_to_next(
                layer_id, *next_lw_for_fusion, d_sub_out_,
                {d_h4_b_, d_hc_post_, d_hc_comb_, d_pm_q, d_h4_q, d_hc_mixes_, d_x_norm_, d_mhc_rsqrt_, d_act_fp8_,
                 d_act_scale_, M_q, M_q, sinkhorn ? d_pre_mix_b_ : nullptr, d_hc_post_, d_hc_comb_});
        }
        if (next_attn_carry_out) {
            *next_attn_carry_out = split_next_mhc
                ? ds41::mhc_behind_ar::MhcLayerCarryState::input_only_deferred_mhc()
                : ds41::mhc_behind_ar::MhcLayerCarryState::fully_precomputed();
            next_attn_carry_out->attn_mhc_sinkhorn_done = s3_sinkhorn_done;
            next_attn_carry_out->attn_hc_bank           = s3_next_hc_bank;
        }
        if (!sp_active && env_prefill_discard_l2() &&
            (env_batch_invariant_exact() == 0 || M_q > 1024 || force_prefill_kernels) && M_q >= 256) {
            ds41::prefill_p15o::launch_p15o_discard_l2_range(
                d_sub_out_, static_cast<size_t>(M_q) * static_cast<size_t>(H) * sizeof(float), stream_);
        }
    } else if (can_fuse_smallm_ffn_to_next) {
        const int next_lid = layer_id + 1;
        const __nv_bfloat16* next_hilo = (next_lid < kNumLayers) ? d_hc_attn_hilo_[next_lid] : nullptr;
        bool pdl_fused_done = false;
        if (want_pdl_ffn_to_next) {
            ds41::mhc_behind_ar::ArOverlapArmGuard<cudaStream_t> ffn_ar_guard(
                &comm_.set_next_ar_overlap_fn, ffn_mhc_task.make_callback());
            if (moe_wh_2w_armed) {
                if (!comm_.wormhole_2wave_finish_fused_mhc_epilogue(
                        d_h4_b_, d_hc_post_, d_hc_comb_,
                        d_pre_mix, static_cast<const __nv_bfloat16*>(next_lw_for_fusion->attn_norm.data),
                        d_h4, d_mhc_rsqrt_, d_x_norm_, d_act_fp8_, d_act_scale_,
                        d_pdl_epilogue_scratch_, M, H, kRmsNormEps, stream_)) {
                    if (err_out) *err_out = "TP4 Pass 17D 2-Wave Wormhole fused mHC epilogue (ffn->next) failed";
                    return false;
                }
                pdl_fused_done = true;
            } else if (moe_dmr_armed) {
                if (!comm_.direct_mr_finish_fused_mhc_epilogue(
                        d_h4_b_, d_hc_post_, d_hc_comb_,
                        d_pre_mix, static_cast<const __nv_bfloat16*>(next_lw_for_fusion->attn_norm.data),
                        d_h4, d_mhc_rsqrt_, d_x_norm_, d_act_fp8_, d_act_scale_,
                        d_pdl_epilogue_scratch_, M, H, kRmsNormEps, moe_dmr_use_rsag,
                        comm::RingArSite::Moe, stream_)) {
                    if (err_out) *err_out = "TP4 Pass 17D Direct-MR 1-Wave fused mHC epilogue (ffn->next) failed";
                    return false;
                }
                pdl_fused_done = true;
            } else if (moe_wh_armed) {
                if (!comm_.wormhole_finish_fused_mhc_epilogue(
                        d_h4_b_, d_hc_post_, d_hc_comb_,
                        d_pre_mix, static_cast<const __nv_bfloat16*>(next_lw_for_fusion->attn_norm.data),
                        d_h4, d_mhc_rsqrt_, d_x_norm_, d_act_fp8_, d_act_scale_,
                        d_pdl_epilogue_scratch_, M, H, kRmsNormEps, moe_wh_high_m, stream_)) {
                    if (err_out) *err_out = "TP4 Pass 15Q Wormhole fused mHC epilogue (ffn->next) failed";
                    return false;
                }
                pdl_fused_done = true;
            } else {
                const uint32_t seq = comm_seq_++;
                if (!comm::ring_p41a_staged_epilogue(comm_, binv_mhc_smallm,
                        d_sub_out_, d_h4_b_, d_hc_post_, d_hc_comb_,
                        d_pre_mix, static_cast<const __nv_bfloat16*>(next_lw_for_fusion->attn_norm.data),
                        d_h4, d_mhc_rsqrt_, d_x_norm_, d_act_fp8_, d_act_scale_,
                        d_pdl_epilogue_scratch_, M, H, kRmsNormEps,
                        comm::RingArSite::Moe, stream_, seq, &pdl_fused_done)) {
                    if (err_out) *err_out = "TP4 Pass 15C fused Ring-mHC epilogue (ffn->next) failed";
                    return false;
                }
                if (!pdl_fused_done) {
                    if (!run_allreduce_f32(d_sub_out_, static_cast<size_t>(M) * H, err_out, /*bf16_ag_exact=*/true, comm::RingArSite::Moe)) {
                        return false;
                    }
                }
            }
        }
        // Pass 17B Safety Spec #4: Guarantee deferred FFN mHC ran EXACTLY ONCE before fallback!
        if (!ffn_mhc_task.ensure_ran(stream_) || !check_mhc_side_err("mHC FFN join")) {
            return false;
        }
        if (!pdl_fused_done) {
            if (env_decode_fused() && H == kHiddenSize && d_mhc_x_raw_tmp_ != nullptr &&
                d_mhc_sq_h4_8_ != nullptr && d_mhc_sq_x_8_ != nullptr) {
                ds41::decode_fused::launch_mhc_post_update_rsqrt_premix_p12<false>(
                    d_h4_b_, d_sub_out_, d_hc_post_, d_hc_comb_,
                    d_pre_mix, static_cast<const __nv_bfloat16*>(next_lw_for_fusion->attn_norm.data),
                    d_h4, d_mhc_rsqrt_, d_x_norm_, d_act_fp8_, d_act_scale_,
                    d_mhc_x_raw_tmp_, d_mhc_sq_h4_8_, d_mhc_sq_x_8_,
                    M, H, kRmsNormEps, stream_);
            } else {
                rt_mhc_post_update_rsqrt_premix_kernel<false><<<M, 256, 0, stream_>>>(
                    d_h4_b_, d_sub_out_, d_hc_post_, d_hc_comb_,
                    d_pre_mix, static_cast<const __nv_bfloat16*>(next_lw_for_fusion->attn_norm.data),
                    d_h4, d_mhc_rsqrt_, d_x_norm_, d_act_fp8_, d_act_scale_,
                    M, H, kRmsNormEps);
            }
        }
        const bool defer_next_attn_mhc = ds41::mhc_behind_ar::can_defer_mhc_behind_ar({
            mhc_behind_ar_,
            force_prefill_kernels,
            sp_active,
            M,
            M_q,
            H,
            weights_->world_size(),
            ar_overlap_avail,
            next_lw_for_fusion->hc_attn_fn.dtype == ds41::pack::DTYPE_F32,
            next_lw_for_fusion->attn_norm.dtype == ds41::pack::DTYPE_BF16,
            has_p17b_scratch,
            one_node_side(/*ffn=*/false),
        });
        if (defer_next_attn_mhc) {
            // Pass 17B: Defer Layer L+1 Attention mHC projection into Layer L+1 Attention's AR window!
            // `d_x_norm_`, `d_act_fp8_`, `d_act_scale_`, and `d_mhc_rsqrt_` (of `d_h4`) are ALREADY READY!
            if (next_attn_carry_out) {
                *next_attn_carry_out = ds41::mhc_behind_ar::MhcLayerCarryState::input_only_deferred_mhc();
            }
        } else {
            (void)launch_mhc_proj_smallm_split(
                d_h4, next_lw_for_fusion->hc_attn_fn, next_hilo, d_mhc_rsqrt_, M, stream_,
                &next_lw_for_fusion->hc_attn_scale, &next_lw_for_fusion->hc_attn_base,
                d_pre_mix_b_, d_hc_post_, d_hc_comb_);
            if (next_attn_carry_out) {
                *next_attn_carry_out = ds41::mhc_behind_ar::MhcLayerCarryState::fully_precomputed();
            }
        }
    } else {
        // Boundary layers (L=0->1, L=13->14, L=39->final) or non-fused Step 3:
        // Guarantee deferred FFN mHC ran EXACTLY ONCE before `rt_mhc_post_update_kernel` reads `d_hc_post_/d_hc_comb_`!
        if (!ffn_mhc_task.ensure_ran(stream_) || !check_mhc_side_err("mHC FFN join")) {
            return false;
        }
        if (sp_active) {
            if (M_mhc_q > 0) {
                if (use_skip_h4b) {
                    rt_mhc_post_update_skip_h4b_kernel<<<dim3((H / 8 + 255) / 256, M_mhc_q), 256, 0, stream_>>>(
                        h4_a_sp_q, d_sub_out_bf16_, post_sp_q, comb_sp_q,
                        d_sub_out_band_bf16_, ffn_post_sp, ffn_comb_sp, M_mhc_q, H, /*ffn_band_cols=*/0);
                } else {
                    rt_mhc_post_update_kernel<true><<<dim3((H / 8 + 255) / 256, M_mhc_q), 256, 0, stream_>>>(
                        h4_b_sp, d_sub_out_bf16_, ffn_post_sp, ffn_comb_sp, h4_a_sp_q, M_mhc_q, H);
                }
            }
        } else {
            // DS41_GLP_FUSED: post-update + GLP fold of this layer's direction + Layer L+1
            // Attention pre-mix/RMSNorm/MXFP8 in one launch, same arithmetic and order.
            const bool glp_fuse_here =
                (glp_fuse_next_lw != nullptr) && (glp_fused_next_out != nullptr) &&
                glp_hc_fold_layer_active(layer_id) && !glp_post_layer_active(layer_id) &&
                !force_prefill_kernels && (M_q == M) && (moe_first == 0) && (M >= 1) && (M <= 128) &&
                (H == kHiddenSize) && (glp_alpha_ != 0.0f) &&
                (glp_fuse_next_lw->attn_norm.dtype == ds41::pack::DTYPE_BF16) &&
                (glp_fuse_next_lw->attn_norm.data != nullptr);
            if (glp_fuse_here) {
                rt_glp_ffn_post_fold_premix_kernel<<<M, 256, 0, stream_>>>(
                    d_h4_b_, d_sub_out_, d_hc_post_, d_hc_comb_, d_h4,
                    glp_layer_dir(layer_id), glp_alpha_, d_pre_mix,
                    static_cast<const __nv_bfloat16*>(glp_fuse_next_lw->attn_norm.data),
                    d_x_norm_, d_act_fp8_, d_act_scale_, M, kRmsNormEps);
                *glp_fused_next_out = true;
            } else {
                rt_mhc_post_update_kernel<false><<<dim3((H / 8 + 255) / 256, moe_rows), 256, 0, stream_>>>(
                    d_h4_b_ + moe_first * H4, d_sub_out_, d_hc_post_ + moe_first * kHcMult,
                    d_hc_comb_ + moe_first * 16, d_h4_q + moe_first * H4, moe_rows, H);
            }
        }
    }

    // 4. Opt-in Weightless GLP (`residual_stream_post_layer`): rank-1 projection across all 4 mHC streams
    if (glp_post_layer_active(layer_id)) {
        if (sp_active) {
            if (M_mhc_q > 0) {
                if (!check_cuda(
                        ds41::cuda::launch_ds41_glp_project_rows_bf16(
                            h4_a_sp_q, glp_layer_dir(layer_id), M_mhc_q * kHcMult, H, glp_alpha_, stream_),
                        "glp_post_layer_sp", err_out)) {
                    return false;
                }
            }
        } else if (moe_rows > 0) {
            if (!check_cuda(
                    ds41::cuda::launch_ds41_glp_project_rows_bf16(
                        d_h4_q + static_cast<size_t>(moe_first) * H4,
                        glp_layer_dir(layer_id), moe_rows * kHcMult, H, glp_alpha_, stream_),
                    "glp_post_layer", err_out)) {
                return false;
            }
        }
    }
    if (op_prof_) {
        prof_end(op_prof_->mhc_ffn_ms);
        op_prof_->layers_profiled += 1;
    }
    tp2_trace_stage(PfStage::MhcNext, layer_id);

    if (!check_mhc_side_err("mHC side-stream join")) {
        return false;
    }
    return check_cuda(cudaGetLastError(), "forward_single_layer_device", err_out);
}

