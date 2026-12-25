// src/runtime/31_dspark_body.cuh — DSpark 3-layer eager/graphed body execution
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/31_dspark_body.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

namespace {
thread_local int g_tl_dspark_mtp2_demand_k = 0;

struct DsparkMtp2DemandGuard {
    int prev;
    explicit DsparkMtp2DemandGuard(int k) noexcept : prev(g_tl_dspark_mtp2_demand_k) {
        g_tl_dspark_mtp2_demand_k = k;
    }
    ~DsparkMtp2DemandGuard() noexcept {
        g_tl_dspark_mtp2_demand_k = prev;
    }
    DsparkMtp2DemandGuard(const DsparkMtp2DemandGuard&) = delete;
    DsparkMtp2DemandGuard& operator=(const DsparkMtp2DemandGuard&) = delete;
};

inline bool dspark_m3_aligned16(const void* ptr) noexcept {
    return ptr != nullptr && ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u);
}

inline bool dspark_m3_aligned4(const void* ptr) noexcept {
    return ptr != nullptr && ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u);
}

// Shared builder used by BOTH StartupAgreement eligibility calculation AND runtime dispatch
// so startup checks and live dispatch validate the exact same tensor/layout contract.
inline ds41::dspark_moe_m3::DsparkMoeM3DispatchParams build_dspark_moe_m3_layer_params(
    const ds41::runtime::DsparkLayerWeights& lw,
    int topk,
    int M_cur,
    int H,
    int sm_count,
    bool run_shared,
    bool env_enabled,
    bool use_dense_fp4_or_requested,
    bool scratch_ptrs_valid,
    bool dmr_armed,
    bool dmr_sink_valid,
    uint32_t dmr_op,
    int dmr_M,
    bool allow_m16 = false
) noexcept {
    const int E_mtp    = lw.experts.num_experts;
    const int I_rank   = lw.experts.inter_per_rank;
    const int I_shared = lw.shared_w1.rows;
    ds41::dspark_moe_m3::DsparkMoeM3DispatchParams p{};
    p.env_enabled                = env_enabled;
    p.M                          = M_cur;
    p.H                          = H;
    p.E_mtp                      = E_mtp;
    p.topk                       = topk;
    p.I_rank                     = I_rank;
    p.I_shared                   = I_shared;
    p.sm_count                   = sm_count;
    p.run_shared                 = run_shared;
    p.shared_replicated          = lw.shared_replicated;
    p.use_dense_fp4              = use_dense_fp4_or_requested;
    p.hybrid_scales_valid        = ((lw.experts.is_hybrid_s1) == (lw.experts.d_s1_offs != nullptr)) &&
                                   ((lw.experts.is_hybrid_s3) == (lw.experts.d_s3_offs != nullptr)) &&
                                   ((lw.experts.is_hybrid_s2) == (lw.experts.d_s2_offs != nullptr));
    p.gate_weight_bf16_valid     = ds41::dspark_moe_m3::gate_weight_tensor_valid(
                                       lw.ffn_gate_weight.data, lw.ffn_gate_weight.dtype,
                                       lw.ffn_gate_weight.ndim, lw.ffn_gate_weight.rows,
                                       lw.ffn_gate_weight.cols, lw.ffn_gate_weight.nbytes,
                                       E_mtp, H);
    p.gate_bias_valid            = ds41::dspark_moe_m3::gate_bias_tensor_valid(
                                       lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
                                       lw.ffn_gate_bias.ndim, lw.ffn_gate_bias.rows,
                                       lw.ffn_gate_bias.cols, lw.ffn_gate_bias.nbytes,
                                       E_mtp);
    p.shared_weights_valid       = lw.shared_w1.valid() && lw.shared_w3.valid() && lw.shared_w2.valid() &&
                                   lw.shared_w1.m3_fp8_layout_valid &&
                                   lw.shared_w3.m3_fp8_layout_valid &&
                                   lw.shared_w2.m3_fp8_layout_valid &&
                                   (lw.shared_w1.rows == I_shared) && (lw.shared_w1.cols == H) &&
                                   (lw.shared_w3.rows == I_shared) && (lw.shared_w3.cols == H) &&
                                   (lw.shared_w2.rows == H) && (lw.shared_w2.cols == I_shared) &&
                                   dspark_m3_aligned16(lw.shared_w1.weight) &&
                                   dspark_m3_aligned16(lw.shared_w3.weight) &&
                                   dspark_m3_aligned16(lw.shared_w2.weight);
    p.experts_ptrs_valid         = lw.experts.m3_raw_layout_valid &&
                                   (lw.experts.d_w1_ptrs != nullptr) && (lw.experts.d_s1_ptrs != nullptr) &&
                                   (lw.experts.d_w3_ptrs != nullptr) && (lw.experts.d_s3_ptrs != nullptr) &&
                                   (lw.experts.d_w2_ptrs != nullptr) && (lw.experts.d_s2_ptrs != nullptr);
    p.scratch_ptrs_valid         = scratch_ptrs_valid;
    p.dmr_armed                  = dmr_armed;
    p.dmr_sink_valid             = dmr_sink_valid;
    p.dmr_op                     = dmr_op;
    p.dmr_M                      = dmr_M;
    p.allow_m16                  = allow_m16;
    return p;
}
} // namespace

// The Pass 15D body embeds the B anchors and the noise token once each instead of all B * blk rows.
bool Ds41Tp4Runtime::dspark_body_dedups_embed(int B, int blk) const noexcept {
    const int M_d = B * blk;
    return dspark_cfg_.body_opt && blk >= 2 && M_d >= 2 && M_d <= kMaxVerifyRows &&
           weights_->dspark().num_layers >= 1 && d_dspark_mhc_split_ != nullptr &&
           d_dspark_mhc_arrive_ != nullptr && d_dspark_dedup_ids_ != nullptr;
}

bool Ds41Tp4Runtime::run_dspark_body_eager(
    int B,
    int blk,
    bool has_conf,
    std::string* err_out
) {
    ScopedLinearCfgOverride dspark_lin_cfg(
        dspark_cfg_.tc_decode_gemv, dspark_cfg_.binv_exact_val, dspark_cfg_.prefill_attn_opt);
    const auto& dsp = weights_->dspark();
    const int M_d = B * blk;
    const int H   = kHiddenSize;
    const int H4  = kHcMult * H;
    EmbedSource embed{}; // draft_dspark_block staged the rows if embed.weight is offloaded

    // Pass 15D: Optimized 3-Layer DSpark Body (Layer-0 Noise-Row Dedup on B+1 rows,
    // 192-CTA Split-8 mHC+Sinkhorn, fused post-update+norm+quant, fused Inv-RoPE+quant,
    // fused Shared + 255 GB/s TOPK=3 ticketed in-place Routed MoE -> 0-ULP, CUDA-Graph safe!).
    if (dspark_body_dedups_embed(B, blk)) {
        const int W = weights_->world_size();
        const int R = weights_->rank();
        const auto tp_shard = ds41::tp::attn_shard(R, W);
        const int H_local = tp_shard.heads;
        const int o_groups_local = tp_shard.groups;
        const int o_mid_local_dim = tp_shard.o_mid;
        const float* freqs32 = d_rope_freqs_;
        const int M_ded = B + 1;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        const int mtp2_demand_k =
            (dspark_cfg_.mtp2_demand_prune && dsp.num_layers >= 2 &&
             g_tl_dspark_mtp2_demand_k > 0 && g_tl_dspark_mtp2_demand_k < blk &&
             d_dspark_seed_pos_ != nullptr)
                ? g_tl_dspark_mtp2_demand_k
                : 0;
        const bool p17f_on = dspark_cfg_.fast_p17f;
        const bool use_p17f_fused_ar_mhc = ds41::dspark_p17f::can_use_p17f_mhc_behind_ar(
            p17f_on, W, (s_aux_ != nullptr),
            (ev_dspark_mhc_start_ != nullptr && ev_dspark_mhc_done_ != nullptr),
            static_cast<bool>(comm_.allreduce_f32_dspark_fused_mhc),
            M_d, H);
        const bool use_p17f_w1_attn_mhc_overlap =
            p17f_on && (W == 1) && (s_aux_ != nullptr) &&
            (ev_dspark_mhc_start_ != nullptr && ev_dspark_mhc_done_ != nullptr);
        const bool use_p20a_dense_fp4 =
            dspark_cfg_.dense_fp4 && dspark_dense_fp4_ready_;
        const bool use_p20a_direct_mr =
            dspark_cfg_.direct_mr && dspark_cfg_.decode_direct_mr;

        auto run_dspark_attn_p15d = [&](int mtp_idx, bool is_layer0_dedup, bool prune_mtp2,
                                        int cur_blk, int M_cur, const int32_t* pos_cur,
                                        bool skip_allreduce,
                                        bool* dmr_armed_out, bool* dmr_use_rsag_out) -> bool {
            if (dmr_armed_out) *dmr_armed_out = false;
            if (dmr_use_rsag_out) *dmr_use_rsag_out = false;
            const DsparkLayerWeights& lw = dsp.layers[mtp_idx];
            const auto& fp4_lw = dspark_layers_fp4_[static_cast<size_t>(mtp_idx)];
            const int M_pre = is_layer0_dedup ? M_ded : M_d;
            __nv_bfloat16* kv_pre_dst = is_layer0_dedup ? d_o_mid_local_ : d_kv_win_cur_;
            __nv_bfloat16* qr_norm_src = d_qr_;
            bool kv_already_normed = false;

            // 1. QKV (`d_act_fp8_/d_act_scale_` is ALREADY quantized by embed/post-update!)
            //    Pass 20A: MXFP4 dense weights + Direct-MR QKV AllGather (0-ULP bit-exact!).
            //    Pass 27C: When `prune_mtp2` is active on final layer (`mtp.2`), keep ALL `blk`
            //    bidirectional draft K/V slots (`M_d` rows), and prune Q/Attn/wo to `M_cur = B * cur_blk`!
            const bool use_shard_qkv = should_shard_dspark_qkv(M_pre);
            if (use_shard_qkv) {
                const auto qkv = ds41::sharded::qkv_shard(R, W); // 320 + 128 rows on each of four ranks
                const int qr_local = qkv.q.rows;
                const int kv_local = qkv.kv.rows;
                const size_t elems_per_rank = static_cast<size_t>(M_pre) * static_cast<size_t>(qkv.slot());
                const bool use_fp4_qkv =
                    use_p20a_dense_fp4 && fp4_lw.wq_a.valid() && fp4_lw.wkv.valid() &&
                    (fp4_lw.wq_a.cols == H) && (fp4_lw.wkv.cols == H);
                const bool p12_qkv_ok =
                    dspark_cfg_.decode_fused && dspark_cfg_.tc_decode_gemv && (M_pre >= 1 && M_pre <= 128) &&
                    ((qr_local & 7) == 0) && ((kv_local & 7) == 0) && ((H & 31) == 0) &&
                    (lw.wq_a.cols == H) && (lw.wkv.cols == H) &&
                    ((reinterpret_cast<uintptr_t>(lw.wq_a.weight) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(lw.wkv.weight) & 15u) == 0u);
                const bool use_dmr_qkv =
                    (use_fp4_qkv || p12_qkv_ok) &&
                    ds41::dspark_diet_p20a::can_use_dspark_direct_mr_qkv(
                        use_p20a_direct_mr, W, comm_.decode_direct_mr_enabled,
                        (comm_.direct_mr_ring_ctrl_dev != nullptr),
                        (comm_.direct_mr_ring_dev_state != nullptr),
                        (d_wormhole_wave_sync_ != nullptr),
                        static_cast<bool>(comm_.direct_mr_finish_allgather_bf16),
                        elems_per_rank, ds41::comm::kRingSlotRxBytes);
                ds41::decode_fused::QkvDirectMrSink qkv_dmr_sink{};
                if (use_dmr_qkv) {
                    qkv_dmr_sink.ring_ctrl = static_cast<ds41::comm::GpuDirectRingControl*>(comm_.direct_mr_ring_ctrl_dev);
                    qkv_dmr_sink.ring_ds   = static_cast<ds41::comm::GpuRingDevState*>(comm_.direct_mr_ring_dev_state);
                    qkv_dmr_sink.wave_sync = static_cast<ds41::wormhole::WormholeSharedWaveSync*>(d_wormhole_wave_sync_);
                    qkv_dmr_sink.flags     = comm_.direct_mr_ring_flags;
                    if (W != kWorldSize) qkv_dmr_sink.elem_count_override = static_cast<uint64_t>(elems_per_rank);
                }
                if (use_fp4_qkv) {
                    ds41::dspark_diet_p20a::cuda::launch_fused_qkv_shard_mxfp4_p20a(
                        d_act_fp8_, d_act_scale_, fp4_lw.wq_a, fp4_lw.wkv,
                        d_sharded_ag_tx_, M_pre, qr_local, kv_local, H,
                        qkv.q.first, qkv.kv.first, stream_, qkv_dmr_sink);
                } else if (use_dmr_qkv || p12_qkv_ok) {
                    ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
                        d_act_fp8_, d_act_scale_,
                        lw.wq_a.weight, lw.wq_a.scale, lw.wkv.weight, lw.wkv.scale,
                        d_sharded_ag_tx_, M_pre, qr_local, kv_local, H,
                        qkv.q.first, qkv.kv.first, stream_, -1, qkv_dmr_sink);
                } else {
                    const bool fused_ok = dspark_cfg_.tc_decode_gemv &&
                        ds41::sharded::launch_fused_qkv_shard_mxfp8(
                            d_act_fp8_, d_act_scale_,
                            lw.wq_a.weight, lw.wq_a.scale, lw.wkv.weight, lw.wkv.scale,
                            d_sharded_ag_tx_, M_pre, qr_local, kv_local, H,
                            qkv.q.first, qkv.kv.first, stream_);
                    if (!fused_ok) {
                        __nv_bfloat16* d_qr_tx = d_sharded_ag_tx_;
                        __nv_bfloat16* d_kv_tx = d_sharded_ag_tx_ + static_cast<size_t>(M_pre) * static_cast<size_t>(qr_local);
                        launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wq_a, d_qr_tx, true,
                                                   M_pre, qr_local, H, qkv.q.first, 0, stream_);
                        launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wkv, d_kv_tx, true,
                                                   M_pre, kv_local, H, qkv.kv.first, 0, stream_);
                    }
                }
                if (use_dmr_qkv) {
                    if (!comm_.direct_mr_finish_allgather_bf16(d_sharded_ag_buf_, elems_per_rank, stream_)) {
                        if (err_out) *err_out = "TP4 Pass 20A DSpark Direct-MR QKV AG finish failed";
                        return false;
                    }
                } else {
                    if (!run_allgather_bf16(d_sharded_ag_tx_, d_sharded_ag_buf_, elems_per_rank, stream_, err_out)) {
                        return false;
                    }
                }
                if (!check_cuda(ds41::sharded::launch_unpack_qkv_shards_bf16(
                        d_sharded_ag_buf_, d_qr_, kv_pre_dst, M_pre, kQLoraRank, kHeadDim, W, stream_),
                        "DSpark QKV unpack", err_out)) return false;
                if (p36a::compact_mtp2(prune_mtp2, B)) {
                    rt_dspark_compact_mtp2_rows_bf16_kernel<<<dim3(1, M_cur), 256, 0, stream_>>>(
                        d_qr_, d_o_mid_local_, B, blk, cur_blk, kQLoraRank);
                    qr_norm_src = d_o_mid_local_;
                }
            } else if (prune_mtp2) {
                // Single-rank / non-sharded pruned `mtp.2`: run `wkv` on ALL `M_d` rows,
                // then compact `d_act_fp8_/d_act_scale_` into `d_o_local_` and run `wq_a` ONLY on `M_cur`!
                if (use_p20a_dense_fp4 && fp4_lw.wkv.valid()) {
                    ds41::dspark_diet_p20a::cuda::launch_linear_mxfp4_bf16_p20a(
                        d_act_fp8_, d_act_scale_, fp4_lw.wkv, d_kv_win_cur_, M_d, kHeadDim, H, 0, 0, stream_);
                } else {
                    launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wkv, d_kv_win_cur_, true,
                                               M_d, kHeadDim, H, 0, 0, stream_);
                }
                rt_dspark_kv_norm_rope_qdq_scatter_kernel<<<M_d, 256, 0, stream_>>>(
                    d_kv_win_cur_, lw.kv_norm.data, lw.kv_norm.dtype,
                    d_positions_, freqs32, nullptr, nullptr, M_d, kRmsNormEps);
                kv_already_normed = true;
                uint8_t* c_fp8 = d_act_fp8_;
                uint8_t* c_sc = d_act_scale_;
                if (p36a::compact_mtp2(prune_mtp2, B)) {
                    c_fp8 = reinterpret_cast<uint8_t*>(d_o_local_);
                    c_sc = c_fp8 + static_cast<size_t>(M_cur) * H;
                    rt_dspark_compact_mtp2_act_fp8_kernel<<<dim3(2, M_cur), 256, 0, stream_>>>(
                        d_act_fp8_, d_act_scale_, c_fp8, c_sc, B, blk, cur_blk, H);
                }
                if (use_p20a_dense_fp4 && fp4_lw.wq_a.valid()) {
                    ds41::dspark_diet_p20a::cuda::launch_linear_mxfp4_bf16_p20a(
                        c_fp8, c_sc, fp4_lw.wq_a, d_qr_, M_cur, kQLoraRank, H, 0, 0, stream_);
                } else {
                    launch_linear_fp8_prequant(c_fp8, c_sc, lw.wq_a, d_qr_, true,
                                               M_cur, kQLoraRank, H, 0, 0, stream_);
                }
            } else {
                if (use_p20a_dense_fp4 && fp4_lw.wq_a.valid() && fp4_lw.wkv.valid()) {
                    ds41::dspark_diet_p20a::cuda::launch_linear_mxfp4_bf16_p20a(
                        d_act_fp8_, d_act_scale_, fp4_lw.wq_a, d_qr_, M_pre, kQLoraRank, H, 0, 0, stream_);
                    ds41::dspark_diet_p20a::cuda::launch_linear_mxfp4_bf16_p20a(
                        d_act_fp8_, d_act_scale_, fp4_lw.wkv, kv_pre_dst, M_pre, kHeadDim, H, 0, 0, stream_);
                } else {
                    launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wq_a, d_qr_, true,
                                               M_pre, kQLoraRank, H, 0, 0, stream_);
                    launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wkv, kv_pre_dst, true,
                                               M_pre, kHeadDim, H, 0, 0, stream_);
                }
            }

            // 2. q_norm + quant -> wq_b + RoPE, and kv_norm + RoPE + QDQ
            const int M_qnorm = is_layer0_dedup ? M_ded : M_cur;
            rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<M_qnorm, 256, 0, stream_>>>(
                qr_norm_src, lw.q_norm.data, lw.q_norm.dtype, d_act_fp8_, d_act_scale_, M_qnorm, kQLoraRank, kRmsNormEps);
            const int wqb_row_off = tp_shard.wq_b_off(lw.attn_sharded_in_pack);
            const bool use_fp4_wqb =
                use_p20a_dense_fp4 && fp4_lw.wq_b.valid() && (fp4_lw.wq_b.cols == kQLoraRank) &&
                (((H_local * kHeadDim) & 31) == 0);
            if (is_layer0_dedup) {
                if (use_fp4_wqb) {
                    ds41::dspark_diet_p20a::cuda::launch_linear_mxfp4_bf16_p20a(
                        d_act_fp8_, d_act_scale_, fp4_lw.wq_b, d_o_local_,
                        M_ded, H_local * kHeadDim, kQLoraRank, wqb_row_off, 0, stream_);
                    ds41::dspark_body_opt::launch_dspark_dedup_scatter_rope_tail64_bf16(
                        d_o_local_, d_positions_, freqs32, d_q_local_, B, blk, H_local, kHeadDim, stream_);
                } else if (M_ded <= 32 && ((H_local * kHeadDim) & 31) == 0 && (kQLoraRank & 255) == 0 &&
                           ((reinterpret_cast<uintptr_t>(lw.wq_b.weight) & 15u) == 0u)) {
                    ds41::dspark_body_opt::launch_dspark_dedup_wq_b_rope(
                        d_act_fp8_, d_act_scale_, lw.wq_b.weight, lw.wq_b.scale,
                        d_positions_, freqs32, d_q_local_, B, blk, H_local * kHeadDim, kQLoraRank, wqb_row_off, stream_);
                } else {
                    launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wq_b, d_o_local_, true,
                                               M_ded, H_local * kHeadDim, kQLoraRank, wqb_row_off, 0, stream_);
                    ds41::dspark_body_opt::launch_dspark_dedup_scatter_rope_tail64_bf16(
                        d_o_local_, d_positions_, freqs32, d_q_local_, B, blk, H_local, kHeadDim, stream_);
                }
                ds41::dspark_body_opt::launch_dspark_dedup_kv_norm_rope_qdq(
                    d_o_mid_local_, lw.kv_norm.data, lw.kv_norm.dtype,
                    d_positions_, freqs32, d_kv_win_cur_, B, blk, kRmsNormEps, stream_);
            } else {
                if (use_fp4_wqb) {
                    ds41::dspark_diet_p20a::cuda::launch_wq_b_rope_mxfp4_p20a(
                        d_act_fp8_, d_act_scale_, fp4_lw.wq_b, d_q_local_,
                        M_cur, H_local * kHeadDim, kQLoraRank, wqb_row_off, pos_cur, freqs32, stream_);
                } else if (z2b_bridge_ &&
                           z2b_bridge_->try_launch_dspark_wq_b_rope(
                               mtp_idx, d_act_fp8_, d_act_scale_, d_q_local_,
                               M_cur, H_local * kHeadDim, kQLoraRank, wqb_row_off,
                               pos_cur, freqs32,
                               dspark_pdl_for_m(M_cur),
                               ds41::decode_fused::decode_tide_enabled(), stream_)) {
                    // Pass 27C: 0-ULP Z2B-MXFP8 DSpark wq_b + RoPE (`M_cur <= 48`, zero acceptance loss!)
                } else {
                    const bool p12_dspark_wqb_ok =
                        dspark_cfg_.decode_fused && dspark_cfg_.tc_decode_gemv && (M_cur >= 1 && M_cur <= 128) &&
                        (((H_local * kHeadDim) & 31) == 0) && (lw.wq_b.cols == kQLoraRank) &&
                        ((reinterpret_cast<uintptr_t>(lw.wq_b.weight) & 15u) == 0u);
                    if (p12_dspark_wqb_ok) {
                        ds41::decode_fused::launch_wq_b_rope_p12(
                            d_act_fp8_, d_act_scale_, lw.wq_b.weight, lw.wq_b.scale, d_q_local_,
                            M_cur, H_local * kHeadDim, kQLoraRank, wqb_row_off, pos_cur, freqs32, stream_);
                    } else {
                        launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wq_b, d_q_local_, true,
                                                   M_cur, H_local * kHeadDim, kQLoraRank, wqb_row_off, 0, stream_);
                        rt_rope_tail64_bf16_kernel<<<dim3(H_local, M_cur), 32, 0, stream_>>>(
                            d_q_local_, pos_cur, freqs32, M_cur, H_local, kHeadDim, false);
                    }
                }
                if (!kv_already_normed) {
                    rt_dspark_kv_norm_rope_qdq_scatter_kernel<<<M_d, 256, 0, stream_>>>(
                        d_kv_win_cur_, lw.kv_norm.data, lw.kv_norm.dtype,
                        d_positions_, freqs32, nullptr, nullptr, M_d, kRmsNormEps);
                }
            }

            // 3. Bidirectional Attention over `[window_kv_cache(<=128), draft_kv(blk)]` + `attn_sink`
            //    When `prune_mtp2`, queries are `M_cur = B * cur_blk` while `draft_kv` retains ALL `blk` slots!
            const int head_base = tp_shard.head_off(lw.attn_sharded_in_pack);
            const int h_warps_cur = (M_cur <= 8) ? 1 : ((M_cur <= 16) ? 2 : 4);
            rt_dspark_bidir_attn_kernel<<<dim3((H_local + h_warps_cur - 1) / h_warps_cur, M_cur), dim3(32, h_warps_cur), 0, stream_>>>(
                d_q_local_, d_dspark_win_kv_[static_cast<size_t>(mtp_idx)],
                d_dspark_slot_ids_, d_dspark_win_start_, d_dspark_win_count_,
                d_kv_win_cur_, lw.attn_sink.data, lw.attn_sink.dtype,
                d_o_local_, attn_scale, B, blk, H_local, head_base, cur_blk);

            // 4. Fused Inverse RoPE + MXFP8 Quant -> wo_a -> wo_b -> (optional Direct-MR 1-Wave) TP4 AllReduce
            const int o_flat_k = o_groups_local * 4096;
            ds41::dspark_body_opt::launch_dspark_inv_rope_tail64_quant_fp8(
                d_o_local_, pos_cur, freqs32, d_act_fp8_, d_act_scale_, M_cur, H_local, stream_);
            const int group_base = tp_shard.group_off(lw.attn_sharded_in_pack);
            const int wob_col_off = tp_shard.wo_b_col_off(lw.wo_b.cols);
            const int p12_wo_max_m = p17f_on ? 128 : 32;
            const bool use_fp4_wo =
                use_p20a_dense_fp4 && fp4_lw.wo_a.valid() && fp4_lw.wo_b.valid() &&
                (fp4_lw.wo_a.cols == 4096) && ((kOLoraRank & 31) == 0) &&
                ((o_mid_local_dim & 31) == 0) && ((H & 15) == 0);
            const bool p12_dspark_wo_ok =
                dspark_cfg_.decode_fused && dspark_cfg_.tc_decode_gemv && (M_cur >= 1 && M_cur <= p12_wo_max_m) &&
                (lw.wo_a.cols == 4096) && ((kOLoraRank & 31) == 0) && ((o_mid_local_dim & 31) == 0) &&
                ((H & 15) == 0) &&
                ((reinterpret_cast<uintptr_t>(lw.wo_a.weight) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(lw.wo_b.weight) & 15u) == 0u);

            bool dmr_wob_armed = false;
            bool dmr_wob_use_rsag = false;
            ds41::wormhole::WormholeEpilogueSink wh_wob_sink{};
            if ((use_fp4_wo || p12_dspark_wo_ok) &&
                ds41::dspark_diet_p20a::can_use_dspark_direct_mr_1wave(
                    use_p20a_direct_mr, W, comm_.decode_direct_mr_enabled,
                    (comm_.direct_mr_ring_ctrl_dev != nullptr),
                    (comm_.direct_mr_ring_dev_state != nullptr),
                    (d_wormhole_wave_sync_ != nullptr),
                    static_cast<bool>(comm_.direct_mr_select_op),
                    static_cast<bool>(comm_.direct_mr_finish_allreduce_f32),
                    M_cur, H)) {
                uint32_t dmr_op = 0u, dmr_flags = 0u;
                if (comm_.direct_mr_select_op(
                        static_cast<size_t>(M_cur) * static_cast<size_t>(H),
                        /*bf16_ag_exact=*/true, comm::RingArSite::Other, dmr_op, dmr_flags)) {
                    dmr_wob_armed = true;
                    dmr_wob_use_rsag =
                        (dmr_op == static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND));
                    wh_wob_sink.ring_ctrl       = static_cast<ds41::comm::GpuDirectRingControl*>(comm_.direct_mr_ring_ctrl_dev);
                    wh_wob_sink.ring_ds         = static_cast<ds41::comm::GpuRingDevState*>(comm_.direct_mr_ring_dev_state);
                    wh_wob_sink.wave_sync       = static_cast<ds41::wormhole::WormholeSharedWaveSync*>(d_wormhole_wave_sync_);
                    wh_wob_sink.tx_layout       = ds41::wormhole::WormholeTxLayout::ROW_MAJOR;
                    wh_wob_sink.direct_mr_op    = static_cast<ds41::comm::GpuDirectRingOp>(dmr_op);
                    wh_wob_sink.direct_mr_flags = dmr_flags;
                    wh_wob_sink.direct_mr_1wave = true;
                }
            }
            if (use_fp4_wo) {
                uint8_t* mid_fp8 = reinterpret_cast<uint8_t*>(d_o_mid_local_);
                uint8_t* mid_sc  = mid_fp8 + static_cast<size_t>(M_cur) * o_mid_local_dim;
                ds41::dspark_diet_p20a::cuda::launch_wo_a_fp8_mxfp4_p20a(
                    d_act_fp8_, d_act_scale_, fp4_lw.wo_a,
                    mid_fp8, mid_sc, M_cur, kOLoraRank, 4096, o_groups_local, group_base * kOLoraRank, stream_);
                ds41::dspark_diet_p20a::cuda::launch_wo_b_mxfp4_p20a(
                    mid_fp8, mid_sc, fp4_lw.wo_b, d_sub_out_,
                    M_cur, H, o_mid_local_dim, wob_col_off, stream_, wh_wob_sink);
            } else if (p12_dspark_wo_ok) {
                uint8_t* mid_fp8 = reinterpret_cast<uint8_t*>(d_o_mid_local_);
                uint8_t* mid_sc  = mid_fp8 + static_cast<size_t>(M_cur) * o_mid_local_dim;
                if (!(z2b_bridge_ && z2b_bridge_->try_launch_dspark_wo_a_fp8(
                        mtp_idx, d_act_fp8_, d_act_scale_, mid_fp8, mid_sc,
                        M_cur, kOLoraRank, 4096, o_groups_local, group_base * kOLoraRank,
                        dspark_pdl_for_m(M_cur), stream_))) {
                    ds41::decode_fused::launch_wo_a_fp8_p12(
                        d_act_fp8_, d_act_scale_, lw.wo_a.weight, lw.wo_a.scale,
                        mid_fp8, mid_sc, M_cur, kOLoraRank, 4096, o_groups_local, group_base * kOLoraRank, stream_);
                }
                if (!(z2b_bridge_ && z2b_bridge_->try_launch_dspark_wo_b(
                        mtp_idx, mid_fp8, mid_sc, d_sub_out_,
                        M_cur, H, o_mid_local_dim, wob_col_off,
                        dspark_pdl_for_m(M_cur), stream_, wh_wob_sink))) {
                    ds41::decode_fused::launch_wo_b_p12(
                        mid_fp8, mid_sc, lw.wo_b.weight, lw.wo_b.scale, d_sub_out_,
                        M_cur, H, o_mid_local_dim, wob_col_off, lw.wo_b.cols, stream_, -1, wh_wob_sink);
                }
            } else {
                launch_linear_fp8_prequant(
                    d_act_fp8_, d_act_scale_, lw.wo_a, d_o_mid_local_, true,
                    M_cur, kOLoraRank, 4096,
                    group_base * kOLoraRank, 0, stream_,
                    /*groups=*/o_groups_local,
                    /*a_row_stride=*/o_flat_k, /*a_group_off=*/4096,
                    /*c_row_stride=*/o_mid_local_dim, /*c_group_off=*/kOLoraRank,
                    /*w_group_row_stride=*/kOLoraRank);
                launch_linear_fp8(d_o_mid_local_, d_act_fp8_, d_act_scale_, lw.wo_b, d_sub_out_, false,
                                  M_cur, H, o_mid_local_dim, 0, wob_col_off, stream_);
            }
            if (!check_cuda(cudaGetLastError(), "run_dspark_attn_p15d", err_out)) return false;
            stamp_dspark_body(mtp_idx, DsparkStepProfile::AttnAr);
            if (skip_allreduce) {
                if (dmr_armed_out) *dmr_armed_out = dmr_wob_armed;
                if (dmr_use_rsag_out) *dmr_use_rsag_out = dmr_wob_use_rsag;
                return true;
            }
            if (dmr_wob_armed) {
                if (!comm_.direct_mr_finish_allreduce_f32(
                        d_sub_out_, static_cast<size_t>(M_cur) * H, dmr_wob_use_rsag, comm::RingArSite::Other, stream_)) {
                    if (err_out) *err_out = "TP4 Pass 20A DSpark Direct-MR 1-Wave wo_b AllReduce failed";
                    return false;
                }
                return true;
            }
            return run_allreduce_f32(d_sub_out_, static_cast<size_t>(M_cur) * H, err_out, /*bf16_ag_exact=*/true, comm::RingArSite::Other);
        };

        auto run_dspark_moe_p15d = [&](int mtp_idx, int M_cur, bool skip_allreduce, bool* out_used_fast_moe,
                                       bool* dmr_armed_out, bool* dmr_use_rsag_out) -> bool {
            if (out_used_fast_moe) *out_used_fast_moe = false;
            if (dmr_armed_out) *dmr_armed_out = false;
            if (dmr_use_rsag_out) *dmr_use_rsag_out = false;
            const DsparkLayerWeights& lw = dsp.layers[mtp_idx];
            const auto& fp4_lw = dspark_layers_fp4_[static_cast<size_t>(mtp_idx)];
            const int E_mtp = lw.experts.num_experts;
            const int I_rank = lw.experts.inter_per_rank;
            const int I_shared = lw.shared_w1.rows;
            const bool run_shared = (!lw.shared_replicated) || (R == 0);
            const bool fast_ok =
                (dsp.topk == kDsparkTopK) &&
                (E_mtp >= dsp.topk && E_mtp <= 128 && (E_mtp & 7) == 0) &&
                ds41::dspark_moe_m3::dspark_fast_moe_allowed(I_rank, dspark_cfg_.tp1_fast_moe) &&
                (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16) &&
                ((I_shared & 31) == 0) &&
                (d_sh_p12_scratch_ != nullptr) && (d_sh_p12_ctr_ != nullptr) &&
                (d_shared_act_fp8_ != nullptr) && (d_shared_act_sc_ != nullptr);
            if (!fast_ok) {
                // Legacy path already runs AllReduce inside `run_dspark_moe_sublayer`
                return run_dspark_moe_sublayer(mtp_idx, M_cur, d_x_norm_, d_sub_out_, err_out);
            }
            if (out_used_fast_moe) *out_used_fast_moe = true;

            bool dmr_moe_armed = false;
            bool dmr_moe_use_rsag = false;
            ds41::dspark_body_opt::DsparkW2DirectMrSink w2_dmr_sink{};
            if (ds41::dspark_diet_p20a::can_use_dspark_direct_mr_1wave(
                    use_p20a_direct_mr, W, comm_.decode_direct_mr_enabled,
                    (comm_.direct_mr_ring_ctrl_dev != nullptr),
                    (comm_.direct_mr_ring_dev_state != nullptr),
                    (d_wormhole_wave_sync_ != nullptr),
                    static_cast<bool>(comm_.direct_mr_select_op),
                    static_cast<bool>(comm_.direct_mr_finish_allreduce_f32),
                    M_cur, H)) {
                uint32_t dmr_op = 0u, dmr_flags = 0u;
                if (comm_.direct_mr_select_op(
                        static_cast<size_t>(M_cur) * static_cast<size_t>(H),
                        /*bf16_ag_exact=*/true, comm::RingArSite::Other, dmr_op, dmr_flags) &&
                    ds41::dspark_moe_m3::dmr_op_supported_for_m3(dmr_op)) {
                    dmr_moe_armed = true;
                    dmr_moe_use_rsag =
                        (dmr_op == static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND));
                    w2_dmr_sink.ring_ctrl = static_cast<ds41::comm::GpuDirectRingControl*>(comm_.direct_mr_ring_ctrl_dev);
                    w2_dmr_sink.ring_ds   = static_cast<ds41::comm::GpuRingDevState*>(comm_.direct_mr_ring_dev_state);
                    w2_dmr_sink.wave_sync = static_cast<ds41::wormhole::WormholeSharedWaveSync*>(d_wormhole_wave_sync_);
                    w2_dmr_sink.op        = static_cast<ds41::comm::GpuDirectRingOp>(dmr_op);
                    w2_dmr_sink.flags     = dmr_flags;
                    w2_dmr_sink.M         = M_cur;
                }
            }
            ds41::dspark_diet_p20a::DsparkMxfp4SharedBundle sh_fp4{};
            // At width 2304 the older path always reads the FP8 shared expert, so this one does too: the switch between the two
            // (DS41_TP1_DSPARK_FAST_MOE) must not change a bit.
            if (use_p20a_dense_fp4 && I_rank != ds41::moe_w2::kTp1InterPerRank) {
                sh_fp4.w1 = fp4_lw.shared_w1;
                sh_fp4.w3 = fp4_lw.shared_w3;
                sh_fp4.w2 = fp4_lw.shared_w2;
            }
            const bool overlap_sh = run_shared && (s_aux_ != nullptr) &&
                                    (ev_moe_in_ready_ != nullptr) && (ev_shared_done_ != nullptr);
            const bool use_z2b_sh2 =
                (!use_p20a_dense_fp4) && run_shared && (z2b_bridge_ != nullptr) &&
                z2b_bridge_->has_dspark_shared_w2(mtp_idx, M_cur, H, I_shared);

            const bool m3_scratch_ok =
                dspark_m3_aligned4(d_x_norm_) &&
                dspark_m3_aligned16(d_act_fp8_) && dspark_m3_aligned16(d_act_scale_) &&
                (d_router_raw_ != nullptr) &&
                (d_active_exp_ != nullptr) && (d_expert_offs_ != nullptr) &&
                (d_expert_rows_ != nullptr) && (d_pair_rw_ != nullptr) &&
                (d_tok_to_pairs_ != nullptr) && (d_pair_slot_ != nullptr) &&
                (d_num_active_ != nullptr) && (d_moe_work_ctr_ != nullptr) &&
                dspark_m3_aligned16(d_shared_act_fp8_) && (d_shared_act_sc_ != nullptr) &&
                dspark_m3_aligned16(d_moe_act_fp8_) && (d_moe_act_sc_ != nullptr) &&
                (d_sub_out_ != nullptr);
            // Freeze M3 off whenever dense FP4 was requested OR became ready so a late
            // ensure_dspark_dense_fp4() retry can never diverge ranks after StartupAgreement.
            const bool m3_dense_fp4_blocked =
                dspark_cfg_.dense_fp4 || dspark_dense_fp4_ready_;
            const auto m3p = build_dspark_moe_m3_layer_params(
                lw, dsp.topk, M_cur, H, sm_count_, run_shared,
                dspark_cfg_.moe_m3_pdl,
                m3_dense_fp4_blocked, m3_scratch_ok,
                dmr_moe_armed, w2_dmr_sink.active(),
                static_cast<uint32_t>(w2_dmr_sink.op), w2_dmr_sink.M,
                dspark_m3_allow_m16_);

            if (ds41::dspark_moe_m3::can_use_dspark_moe_m3_pdl(m3p)) {
                const bool use_pdl = dspark_pdl_for_m(M_cur);
                const cudaError_t m3_err = ds41::dspark_body_opt::launch_dspark_moe_m3_pdl(
                    d_x_norm_, d_act_fp8_, d_act_scale_,
                    static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data),
                    lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
                    lw.shared_w1.weight, lw.shared_w1.scale,
                    lw.shared_w3.weight, lw.shared_w3.scale,
                    lw.shared_w2.weight, lw.shared_w2.scale,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                    d_router_raw_, d_router_eids_, d_router_rw_,
                    d_active_exp_, d_expert_offs_, d_expert_rows_,
                    d_pair_rw_, d_tok_to_pairs_, d_pair_slot_,
                    d_num_active_, d_moe_work_ctr_,
                    d_shared_act_fp8_, d_shared_act_sc_,
                    d_moe_act_fp8_, d_moe_act_sc_,
                    d_sub_out_,
                    M_cur, E_mtp, I_rank, H, sm_count_,
                    use_pdl, stream_, w2_dmr_sink, draft_expert_wait(mtp_idx));
                if (!check_cuda(m3_err, "run_dspark_moe_p15d_m3", err_out)) return false;
            } else if (use_z2b_sh2) {
                // Pass 27C: 0-ULP Z2B-MXFP8 DSpark `shared_w2` (no edits needed to ds41_dspark_body_opt.cuh!)
                auto run_sh_z2b = [&](cudaStream_t st) -> cudaError_t {
                    cudaError_t serr = ds41::dspark_body_opt::launch_dspark_shared_w1w3_swiglu_quant(
                        d_act_fp8_, d_act_scale_,
                        lw.shared_w1.weight, lw.shared_w1.scale,
                        lw.shared_w3.weight, lw.shared_w3.scale,
                        d_sh_p12_scratch_, d_sh_p12_ctr_,
                        d_shared_act_fp8_, d_shared_act_sc_, M_cur, I_shared, H, st);
                    if (serr != cudaSuccess) return serr;
                    if ((serr = cudaGetLastError()) != cudaSuccess) return serr;
                    if (!z2b_bridge_->try_launch_dspark_shared_w2(
                            mtp_idx, d_shared_act_fp8_, d_shared_act_sc_, d_shared_out_,
                            M_cur, H, I_shared, st,
                            dspark_pdl_for_m(M_cur),
                            ds41::decode_fused::decode_tide_enabled())) {
                        serr = ds41::dspark_body_opt::launch_dspark_shared_w2(
                            d_shared_act_fp8_, d_shared_act_sc_,
                            lw.shared_w2.weight, lw.shared_w2.scale,
                            d_shared_out_, M_cur, H, I_shared, st);
                        if (serr != cudaSuccess) return serr;
                    }
                    return cudaGetLastError();
                };
                if (overlap_sh) {
                    if (!check_cuda(cudaEventRecord(ev_moe_in_ready_, stream_), "record dspark z2b moe ready", err_out) ||
                        !check_cuda(cudaStreamWaitEvent(s_aux_, ev_moe_in_ready_, 0), "wait dspark z2b moe ready", err_out)) {
                        return false;
                    }
                    if (!check_cuda(run_sh_z2b(s_aux_), "launch dspark z2b shared", err_out) ||
                        !check_cuda(cudaEventRecord(ev_shared_done_, s_aux_), "record dspark z2b shared done", err_out)) {
                        return false;
                    }
                } else {
                    if (!check_cuda(run_sh_z2b(stream_), "launch dspark z2b shared", err_out)) return false;
                }
                if (!check_cuda(ds41::dspark_body_opt::launch_dspark_router_topk3_csr(
                        d_x_norm_,
                        static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data),
                        lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
                        d_router_raw_, d_router_eids_, d_router_rw_,
                        d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_, d_tok_to_pairs_,
                        d_pair_slot_, d_num_active_, d_moe_work_ctr_, M_cur, E_mtp, H, stream_),
                        "launch dspark z2b router", err_out) ||
                    !check_cuda(ds41::dspark_expert_cache::launch_dspark_expert_wait(
                        draft_expert_wait(mtp_idx), d_active_exp_, d_num_active_, false, stream_),
                        "launch dspark z2b expert wait", err_out)) return false;
                ds41::dspark_body_opt::launch_dspark_moe_w1w3(
                    d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    d_moe_act_fp8_, d_moe_act_sc_, M_cur, E_mtp, kDsparkTopK, H, I_rank, sm_count_,
                    d_num_active_, d_moe_work_ctr_ + 0, stream_);
                if (!check_cuda(cudaGetLastError(), "launch dspark z2b w1w3", err_out)) return false;
                if (overlap_sh) {
                    if (!check_cuda(cudaStreamWaitEvent(stream_, ev_shared_done_, 0), "wait dspark z2b shared done", err_out)) {
                        return false;
                    }
                }
                if (!check_cuda(ds41::dspark_body_opt::launch_dspark_moe_w2_fused_combine(
                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_, d_num_active_,
                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                        d_expert_rows_, d_pair_slot_, d_shared_out_,
                        d_sub_out_, d_moe_ticket_, d_moe_work_ctr_ + 1,
                        M_cur, E_mtp, kDsparkTopK, I_rank, H, sm_count_, stream_, w2_dmr_sink),
                        "launch dspark z2b w2", err_out)) return false;
            } else {
                const cudaError_t moe_err = ds41::dspark_body_opt::launch_dspark_moe_sublayer_fast(
                    d_x_norm_, d_act_fp8_, d_act_scale_,
                    static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data),
                    lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
                    lw.shared_w1.weight, lw.shared_w1.scale,
                    lw.shared_w3.weight, lw.shared_w3.scale,
                    lw.shared_w2.weight, lw.shared_w2.scale,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                    d_router_raw_, d_router_eids_, d_router_rw_,
                    d_active_exp_, d_expert_offs_, d_expert_rows_,
                    d_pair_rw_, d_tok_to_pairs_, d_pair_slot_,
                    d_num_active_, d_moe_work_ctr_, d_moe_ticket_,
                    d_sh_p12_scratch_, d_sh_p12_ctr_,
                    d_shared_act_fp8_, d_shared_act_sc_, d_shared_out_,
                    d_moe_act_fp8_, d_moe_act_sc_,
                    d_sub_out_,
                    run_shared, M_cur, E_mtp, I_rank, I_shared, H, sm_count_,
                    stream_,
                    overlap_sh ? s_aux_ : nullptr,
                    overlap_sh ? ev_moe_in_ready_ : nullptr,
                    overlap_sh ? ev_shared_done_ : nullptr,
                    sh_fp4,
                    w2_dmr_sink, draft_expert_wait(mtp_idx));
                if (!check_cuda(moe_err, "launch_dspark_moe_sublayer_fast", err_out)) return false;
            }
            if (!check_cuda(cudaGetLastError(), "run_dspark_moe_p15d", err_out)) return false;
            stamp_dspark_body(mtp_idx, DsparkStepProfile::MoeAr);
            if (skip_allreduce) {
                if (dmr_armed_out) *dmr_armed_out = dmr_moe_armed;
                if (dmr_use_rsag_out) *dmr_use_rsag_out = dmr_moe_use_rsag;
                return true;
            }
            if (dmr_moe_armed) {
                if (!comm_.direct_mr_finish_allreduce_f32(
                        d_sub_out_, static_cast<size_t>(M_cur) * H, dmr_moe_use_rsag, comm::RingArSite::Other, stream_)) {
                    if (err_out) *err_out = "TP4 Pass 20A DSpark Direct-MR 1-Wave MoE W2 AllReduce failed";
                    return false;
                }
                return true;
            }
            return run_allreduce_f32(d_sub_out_, static_cast<size_t>(M_cur) * H, err_out, /*bf16_ag_exact=*/true, comm::RingArSite::Other);
        };

        auto launch_mhc_proj = [&](
            const __nv_bfloat16* h4_src,
            const float* rsqrt_src,
            const DenseTensorView& hc_fn,
            const DenseTensorView& hc_scale,
            const DenseTensorView& hc_base,
            float* pre_mix_dst,
            int M_mhc,
            cudaStream_t st
        ) -> cudaError_t {
            return ds41::dspark_body_opt::launch_dspark_mhc_project_sinkhorn(
                h4_src, hc_fn.data, hc_fn.dtype,
                rsqrt_src, d_dspark_mhc_split_, d_dspark_mhc_arrive_,
                hc_scale.data, hc_scale.dtype,
                hc_base.data, hc_base.dtype,
                pre_mix_dst, d_hc_post_, d_hc_comb_, M_mhc, H4, st);
        };

        // Layer 0 Dedup Entry (`B + 1` rows -> fused embed + mHC init + norm + MXFP8 quant!)
        const DsparkLayerWeights& lw0 = dsp.layers[0];
        if (!embed_source(d_dspark_dedup_ids_, M_ded, embed, err_out)) return false;
        ds41::dspark_body_opt::launch_dspark_dedup_embed_mhc_init_norm_quant(
            embed.ids, embed.data, embed.dtype,
            lw0.attn_norm.data, lw0.attn_norm.dtype,
            d_h4_a_, d_mhc_rsqrt_, d_x_norm_, d_act_fp8_, d_act_scale_,
            M_ded, H, embed.rows, kRmsNormEps, stream_);

        for (int m = 0; m < dsp.num_layers; ++m) {
            const DsparkLayerWeights& lw = dsp.layers[m];
            const bool is_l0 = (m == 0);
            const bool prune_mtp2 = (m == dsp.num_layers - 1) && (mtp2_demand_k > 0);
            const int cur_blk = prune_mtp2 ? mtp2_demand_k : blk;
            const int M_cur = prune_mtp2 ? (B * mtp2_demand_k) : M_d;
            const int M_mhc_attn = is_l0 ? M_ded : M_cur;
            // src = b*blk+j, dst = b*cur_blk+j. At B=1 use the prefix
            // directly with the ordinary ping-pong buffers. KV stays full.
            const bool compact = p36a::compact_mtp2(prune_mtp2, B);
            const int32_t* pos_cur = compact ? d_dspark_seed_pos_ : d_positions_;

            if (compact) {
                // Zero-VRAM race-free compaction: d_h4_a_ -> d_h4_b_, d_mhc_rsqrt_ -> d_pre_mix_a_, d_positions_ -> d_dspark_seed_pos_
                rt_dspark_compact_mtp2_h4_meta_kernel<<<dim3(4, M_cur), 256, 0, stream_>>>(
                    d_h4_a_, d_mhc_rsqrt_, d_positions_,
                    d_h4_b_, d_pre_mix_a_, d_dspark_seed_pos_,
                    B, blk, cur_blk, H4);
            }
            __nv_bfloat16* h4_attn_in   = compact ? d_h4_b_ : d_h4_a_;
            __nv_bfloat16* h4_attn_out  = compact ? d_h4_a_ : d_h4_b_;
            const float*   rsqrt_attn   = compact ? d_pre_mix_a_ : d_mhc_rsqrt_;
            __nv_bfloat16* h4_moe_in    = h4_attn_out;
            __nv_bfloat16* h4_moe_out   = h4_attn_in;

            // --- Attention sublayer (`h4_attn_in -> h4_attn_out`) ---
            if (use_p17f_fused_ar_mhc) {
                // Pass 17F.1 + 20A: Run Attention (with Direct-MR 1-Wave wo_b when active!) WITHOUT prior
                // serialized mHC and WITHOUT separate AR; hide `mhc_project_sinkhorn` on `s_aux_` behind RoCE AR!
                bool attn_dmr_armed = false, attn_dmr_rsag = false;
                if (!run_dspark_attn_p15d(m, is_l0, prune_mtp2, cur_blk, M_cur, pos_cur,
                                          /*skip_allreduce=*/true, &attn_dmr_armed, &attn_dmr_rsag)) {
                    return false;
                }
                Tp4CommHooks::DsparkFusedRingMhcParams fp{};
                fp.d_self_f32      = d_sub_out_;
                fp.d_h4_in         = h4_attn_in;
                fp.d_hc_post       = d_hc_post_;
                fp.d_hc_comb       = d_hc_comb_;
                fp.d_next_pre_mix  = d_pre_mix_b_;
                fp.d_next_norm_w   = lw.ffn_norm.data;
                fp.next_norm_dtype = lw.ffn_norm.dtype;
                fp.d_h4_out        = h4_attn_out;
                fp.d_out_rsqrt     = d_mhc_rsqrt_;
                fp.d_x_out         = d_x_norm_;
                fp.d_act_fp8_out   = d_act_fp8_;
                fp.d_act_sc_out    = d_act_scale_;
                fp.d_x_pre_out     = nullptr;
                fp.M               = M_cur;
                fp.B               = B;
                fp.blk             = cur_blk;
                fp.H               = H;
                fp.eps             = kRmsNormEps;
                fp.dedup_in        = is_l0;
                fp.write_fp8       = true;
                fp.write_x_pre     = false;
                fp.direct_mr_already_signaled = attn_dmr_armed;
                fp.direct_mr_use_rsag         = attn_dmr_rsag;
                if (dspark_wait_l2pf_) {
                    const auto& gate = lw.ffn_gate_weight;
                    const size_t gate_item = gate.dtype == ds41::pack::DTYPE_F32 ? 4u : 2u;
                    const size_t gate_bytes = gate.nbytes ? static_cast<size_t>(gate.nbytes)
                        : gate_item * static_cast<size_t>(std::max(0, gate.rows)) * static_cast<size_t>(std::max(0, gate.cols));
                    fp.l2pf = ds41::dspark_wait_l2pf::attention_wait(
                        M_cur, {gate.data, gate_bytes},
                        ds41::dspark_wait_l2pf::projection_rows(lw.shared_w1.weight, lw.shared_w1.rows, lw.shared_w1.cols,
                                                                0, R, W, /*sharded_reads=*/false),
                        (!lw.shared_replicated || R == 0) && !use_p20a_dense_fp4);
                }
                fp.after_stage_cb  = [&](cudaStream_t st) -> bool {
                    if (cudaEventRecord(ev_dspark_mhc_start_, st) != cudaSuccess) return false;
                    if (cudaStreamWaitEvent(s_aux_, ev_dspark_mhc_start_, 0) != cudaSuccess) return false;
                    if (launch_mhc_proj(h4_attn_in, rsqrt_attn, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                        d_pre_mix_b_, M_mhc_attn, s_aux_) != cudaSuccess) return false;
                    return cudaEventRecord(ev_dspark_mhc_done_, s_aux_) == cudaSuccess;
                };
                fp.after_wait_cb   = [&](cudaStream_t st) -> bool {
                    return cudaStreamWaitEvent(st, ev_dspark_mhc_done_, 0) == cudaSuccess;
                };
                bool fused_exec = false;
                if (!comm_.allreduce_f32_dspark_fused_mhc(fp, stream_, comm_seq_++, &fused_exec)) {
                    if (err_out) *err_out = "TP4 allreduce_f32_dspark_fused_mhc (attn) failed";
                    return false;
                }
                if (!fused_exec) {
                    if (!check_cuda(launch_mhc_proj(h4_attn_in, rsqrt_attn, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                                    d_pre_mix_b_, M_mhc_attn, stream_),
                                    "DSpark attn mHC projection failed", err_out)) return false;
                    if (attn_dmr_armed) {
                        if (!comm_.direct_mr_finish_allreduce_f32(
                                d_sub_out_, static_cast<size_t>(M_cur) * H, attn_dmr_rsag, comm::RingArSite::Other, stream_)) {
                            if (err_out) *err_out = "TP4 Pass 20A DSpark Direct-MR wo_b fallback finish failed";
                            return false;
                        }
                    } else if (!run_allreduce_f32(d_sub_out_, static_cast<size_t>(M_cur) * H, err_out, /*bf16_ag_exact=*/true, comm::RingArSite::Other)) {
                        return false;
                    }
                    if (is_l0) {
                        ds41::dspark_body_opt::launch_dspark_mhc_post_update_norm_quant<false, true, true, false>(
                            h4_attn_in, d_sub_out_, d_hc_post_, d_hc_comb_, d_pre_mix_b_,
                            lw.ffn_norm.data, lw.ffn_norm.dtype,
                            h4_attn_out, d_mhc_rsqrt_, d_x_norm_, d_act_fp8_, d_act_scale_, nullptr,
                            M_cur, B, cur_blk, H, kRmsNormEps, stream_);
                    } else {
                        ds41::dspark_body_opt::launch_dspark_mhc_post_update_norm_quant<false, false, true, false>(
                            h4_attn_in, d_sub_out_, d_hc_post_, d_hc_comb_, d_pre_mix_b_,
                            lw.ffn_norm.data, lw.ffn_norm.dtype,
                            h4_attn_out, d_mhc_rsqrt_, d_x_norm_, d_act_fp8_, d_act_scale_, nullptr,
                            M_cur, B, cur_blk, H, kRmsNormEps, stream_);
                    }
                }
            } else {
                if (use_p17f_w1_attn_mhc_overlap) {
                    // Single-rank overlap: `s_aux_` is idle during Attention, overlap mHC behind Attention!
                    if (cudaEventRecord(ev_dspark_mhc_start_, stream_) != cudaSuccess ||
                        cudaStreamWaitEvent(s_aux_, ev_dspark_mhc_start_, 0) != cudaSuccess) {
                        if (err_out) *err_out = "DSpark single-rank mHC overlap event start failed";
                        return false;
                    }
                    if (launch_mhc_proj(h4_attn_in, rsqrt_attn, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                        d_pre_mix_b_, M_mhc_attn, s_aux_) != cudaSuccess ||
                        cudaEventRecord(ev_dspark_mhc_done_, s_aux_) != cudaSuccess) {
                        if (err_out) *err_out = "DSpark single-rank mHC overlap launch/event record failed";
                        return false;
                    }
                } else {
                    if (!check_cuda(launch_mhc_proj(h4_attn_in, rsqrt_attn, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                                    d_pre_mix_b_, M_mhc_attn, stream_),
                                    "DSpark attn mHC projection failed", err_out)) return false;
                }
                if (!run_dspark_attn_p15d(m, is_l0, prune_mtp2, cur_blk, M_cur, pos_cur,
                                          /*skip_allreduce=*/false, nullptr, nullptr)) {
                    return false;
                }
                if (use_p17f_w1_attn_mhc_overlap) {
                    if (cudaStreamWaitEvent(stream_, ev_dspark_mhc_done_, 0) != cudaSuccess) {
                        if (err_out) *err_out = "DSpark single-rank mHC overlap event wait failed";
                        return false;
                    }
                }
                if (is_l0) {
                    ds41::dspark_body_opt::launch_dspark_mhc_post_update_norm_quant<false, true, true, false>(
                        h4_attn_in, d_sub_out_, d_hc_post_, d_hc_comb_, d_pre_mix_b_,
                        lw.ffn_norm.data, lw.ffn_norm.dtype,
                        h4_attn_out, d_mhc_rsqrt_, d_x_norm_, d_act_fp8_, d_act_scale_, nullptr,
                        M_cur, B, cur_blk, H, kRmsNormEps, stream_);
                } else {
                    ds41::dspark_body_opt::launch_dspark_mhc_post_update_norm_quant<false, false, true, false>(
                        h4_attn_in, d_sub_out_, d_hc_post_, d_hc_comb_, d_pre_mix_b_,
                        lw.ffn_norm.data, lw.ffn_norm.dtype,
                        h4_attn_out, d_mhc_rsqrt_, d_x_norm_, d_act_fp8_, d_act_scale_, nullptr,
                        M_cur, B, cur_blk, H, kRmsNormEps, stream_);
                }
            }

            stamp_dspark_body(m, DsparkStepProfile::MoeStart);
            // --- MoE sublayer (`h4_moe_in -> h4_moe_out`) ---
            const bool has_next_layer = (m + 1 < dsp.num_layers);
            const DenseTensorView& next_norm = has_next_layer ? dsp.layers[m + 1].attn_norm : dsp.final_norm;
            const bool write_fp8_moe   = has_next_layer;
            const bool write_x_pre_moe = (!has_next_layer) && has_conf;
            __nv_bfloat16* x_pre_dst   = write_x_pre_moe ? d_o_local_ : nullptr;
            if (!has_next_layer) {
                dspark_conf_x_pre_ptr_ = has_conf ? d_o_local_ : h4_moe_in;
            }

            if (use_p17f_fused_ar_mhc) {
                bool used_fast_moe = false;
                bool moe_dmr_armed = false, moe_dmr_rsag = false;
                if (!run_dspark_moe_p15d(m, M_cur, /*skip_allreduce=*/true, &used_fast_moe, &moe_dmr_armed, &moe_dmr_rsag)) {
                    return false;
                }
                bool fused_exec = false;
                if (used_fast_moe) {
                    Tp4CommHooks::DsparkFusedRingMhcParams fp{};
                    fp.d_self_f32      = d_sub_out_;
                    fp.d_h4_in         = h4_moe_in;
                    fp.d_hc_post       = d_hc_post_;
                    fp.d_hc_comb       = d_hc_comb_;
                    fp.d_next_pre_mix  = d_pre_mix_a_;
                    fp.d_next_norm_w   = next_norm.data;
                    fp.next_norm_dtype = next_norm.dtype;
                    // Only the next layer consumes H4 and its reciprocal norm.
                    fp.d_h4_out        = has_next_layer ? h4_moe_out : nullptr;
                    fp.d_out_rsqrt     = has_next_layer ? d_mhc_rsqrt_ : nullptr;
                    fp.d_x_out         = d_x_norm_;
                    fp.d_act_fp8_out   = write_fp8_moe ? d_act_fp8_ : nullptr;
                    fp.d_act_sc_out    = write_fp8_moe ? d_act_scale_ : nullptr;
                    fp.d_x_pre_out     = x_pre_dst;
                    fp.M               = M_cur;
                    fp.B               = B;
                    fp.blk             = cur_blk;
                    fp.H               = H;
                    fp.eps             = kRmsNormEps;
                    fp.dedup_in        = false;
                    fp.write_fp8       = write_fp8_moe;
                    fp.write_x_pre     = write_x_pre_moe;
                    fp.direct_mr_already_signaled = moe_dmr_armed;
                    fp.direct_mr_use_rsag         = moe_dmr_rsag;
                    if (dspark_wait_l2pf_ && has_next_layer) {
                        // Later blocks compute q, k and v for all M_d rows.
                        const DsparkLayerWeights& next = dsp.layers[m + 1];
                        const bool shard = should_shard_dspark_qkv(M_d);
                        if (!use_p20a_dense_fp4) {
                            fp.l2pf = ds41::dspark_wait_l2pf::next_qkv_wait(
                                M_cur,
                                ds41::dspark_wait_l2pf::projection_rows(next.wq_a.weight, next.wq_a.rows, next.wq_a.cols,
                                                                        kQLoraRank, R, W, shard),
                                ds41::dspark_wait_l2pf::projection_rows(next.wkv.weight, next.wkv.rows, next.wkv.cols,
                                                                        kHeadDim, R, W, shard));
                        }
                    } else if (dspark_wait_l2pf_) {
                        fp.l2pf = ds41::dspark_wait_l2pf::draft_head_wait(M_cur, dspark_draft_head_span());
                    }
                    fp.after_stage_cb  = [&](cudaStream_t st) -> bool {
                        if (cudaEventRecord(ev_dspark_mhc_start_, st) != cudaSuccess) return false;
                        if (cudaStreamWaitEvent(s_aux_, ev_dspark_mhc_start_, 0) != cudaSuccess) return false;
                        if (launch_mhc_proj(h4_moe_in, d_mhc_rsqrt_, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                            d_pre_mix_a_, M_cur, s_aux_) != cudaSuccess) return false;
                        return cudaEventRecord(ev_dspark_mhc_done_, s_aux_) == cudaSuccess;
                    };
                    fp.after_wait_cb   = [&](cudaStream_t st) -> bool {
                        return cudaStreamWaitEvent(st, ev_dspark_mhc_done_, 0) == cudaSuccess;
                    };
                    if (!comm_.allreduce_f32_dspark_fused_mhc(fp, stream_, comm_seq_++, &fused_exec)) {
                        if (err_out) *err_out = "TP4 allreduce_f32_dspark_fused_mhc (moe) failed";
                        return false;
                    }
                }
                if (!fused_exec) {
                    if (!check_cuda(launch_mhc_proj(h4_moe_in, d_mhc_rsqrt_, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                                    d_pre_mix_a_, M_cur, stream_),
                                    "DSpark moe mHC projection failed", err_out)) return false;
                    if (used_fast_moe) {
                        if (moe_dmr_armed) {
                            if (!comm_.direct_mr_finish_allreduce_f32(
                                    d_sub_out_, static_cast<size_t>(M_cur) * H, moe_dmr_rsag, comm::RingArSite::Other, stream_)) {
                                if (err_out) *err_out = "TP4 Pass 20A DSpark Direct-MR MoE W2 fallback finish failed";
                                return false;
                            }
                        } else if (!run_allreduce_f32(d_sub_out_, static_cast<size_t>(M_cur) * H, err_out, /*bf16_ag_exact=*/true, comm::RingArSite::Other)) {
                            return false;
                        }
                    }
                    if (write_fp8_moe) {
                        ds41::dspark_body_opt::launch_dspark_mhc_post_update_norm_quant<false, false, true, false>(
                            h4_moe_in, d_sub_out_, d_hc_post_, d_hc_comb_, d_pre_mix_a_,
                            next_norm.data, next_norm.dtype,
                            h4_moe_out, d_mhc_rsqrt_, d_x_norm_, d_act_fp8_, d_act_scale_, nullptr,
                            M_cur, B, cur_blk, H, kRmsNormEps, stream_);
                    } else if (write_x_pre_moe) {
                        ds41::dspark_body_opt::launch_dspark_mhc_post_update_norm_quant<false, false, false, true>(
                            h4_moe_in, d_sub_out_, d_hc_post_, d_hc_comb_, d_pre_mix_a_,
                            next_norm.data, next_norm.dtype,
                            nullptr, nullptr, d_x_norm_, nullptr, nullptr, d_o_local_,
                            M_cur, B, cur_blk, H, kRmsNormEps, stream_);
                    } else {
                        ds41::dspark_body_opt::launch_dspark_mhc_post_update_norm_quant<false, false, false, false>(
                            h4_moe_in, d_sub_out_, d_hc_post_, d_hc_comb_, d_pre_mix_a_,
                            next_norm.data, next_norm.dtype,
                            nullptr, nullptr, d_x_norm_, nullptr, nullptr, nullptr,
                            M_cur, B, cur_blk, H, kRmsNormEps, stream_);
                    }
                }
            } else {
                if (!check_cuda(launch_mhc_proj(h4_moe_in, d_mhc_rsqrt_, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                                d_pre_mix_a_, M_cur, stream_),
                                "DSpark moe mHC projection failed", err_out)) return false;
                bool used_fast_moe = false;
                if (!run_dspark_moe_p15d(m, M_cur, /*skip_allreduce=*/false, &used_fast_moe, nullptr, nullptr)) {
                    return false;
                }
                if (write_fp8_moe) {
                    ds41::dspark_body_opt::launch_dspark_mhc_post_update_norm_quant<false, false, true, false>(
                        h4_moe_in, d_sub_out_, d_hc_post_, d_hc_comb_, d_pre_mix_a_,
                        next_norm.data, next_norm.dtype,
                        h4_moe_out, d_mhc_rsqrt_, d_x_norm_, d_act_fp8_, d_act_scale_, nullptr,
                        M_cur, B, cur_blk, H, kRmsNormEps, stream_);
                } else if (write_x_pre_moe) {
                    ds41::dspark_body_opt::launch_dspark_mhc_post_update_norm_quant<false, false, false, true>(
                        h4_moe_in, d_sub_out_, d_hc_post_, d_hc_comb_, d_pre_mix_a_,
                        next_norm.data, next_norm.dtype,
                        nullptr, nullptr, d_x_norm_, nullptr, nullptr, d_o_local_,
                        M_cur, B, cur_blk, H, kRmsNormEps, stream_);
                } else {
                    ds41::dspark_body_opt::launch_dspark_mhc_post_update_norm_quant<false, false, false, false>(
                        h4_moe_in, d_sub_out_, d_hc_post_, d_hc_comb_, d_pre_mix_a_,
                        next_norm.data, next_norm.dtype,
                        nullptr, nullptr, d_x_norm_, nullptr, nullptr, nullptr,
                        M_cur, B, cur_blk, H, kRmsNormEps, stream_);
                }
            }
            if (has_next_layer) stamp_dspark_body(m, DsparkStepProfile::LayerEnd);
        }

        // Shared W2 and both mHC projections have already joined stream_
        // at their consumers. The legacy MoE fallback still needs its join.
        if (aux_stream_used_ && s_aux_ != nullptr) {
            cudaEventRecord(ev_aux_idle_, s_aux_);
            cudaStreamWaitEvent(stream_, ev_aux_idle_, 0);
            aux_stream_used_ = false;
        }
        return check_cuda(cudaGetLastError(), "run_dspark_body_eager_p15d", err_out);
    }

    dspark_conf_x_pre_ptr_ = d_h4_b_;
    if (!embed_source(d_token_ids_, M_d, embed, err_out)) return false;
    rt_embed_mhc_init_kernel<<<dim3((H + 255) / 256, M_d), 256, 0, stream_>>>(
        embed.ids, embed.data, embed.dtype, d_h4_a_, d_pre_mix_a_, M_d, H, embed.rows);

    auto launch_dspark_mhc = [&](const __nv_bfloat16* h4_src, const DenseTensorView& fn) {
        if (fn.dtype == ds41::pack::DTYPE_BF16 && ((H4 & 31) == 0)) {
            if (M_d <= 16) {
                rt_mhc_rsqrt_kernel<<<M_d, 256, 0, stream_>>>(h4_src, d_mhc_rsqrt_, M_d, H4, kRmsNormEps);
                rt_mhc_project_smallm_bf16_kernel<<<dim3(24, (M_d + 7) / 8), 256, 0, stream_>>>(
                    h4_src, static_cast<const __nv_bfloat16*>(fn.data), d_mhc_rsqrt_, d_hc_mixes_, M_d, H4);
            } else {
                rt_mhc_project_fused_large_kernel<<<(M_d + 31) / 32, 256, 0, stream_>>>(
                    h4_src, static_cast<const __nv_bfloat16*>(fn.data), d_hc_mixes_, M_d, H4, kRmsNormEps);
            }
        } else if (fn.dtype == ds41::pack::DTYPE_F32 && ((H4 & 31) == 0)) {
            if (M_d <= 16) {
                rt_mhc_rsqrt_kernel<<<M_d, 256, 0, stream_>>>(h4_src, d_mhc_rsqrt_, M_d, H4, kRmsNormEps);
                rt_mhc_project_smallm_f32_kernel<8><<<dim3(24, (M_d + 7) / 8), 256, 0, stream_>>>(
                    h4_src, static_cast<const float*>(fn.data), d_mhc_rsqrt_, d_hc_mixes_, M_d, H4);
            } else {
                rt_mhc_project_fused_large_f32_kernel<<<(M_d + 31) / 32, 256, 0, stream_>>>(
                    h4_src, static_cast<const float*>(fn.data), d_hc_mixes_, M_d, H4, kRmsNormEps);
            }
        } else {
            rt_mhc_project_kernel<<<dim3(1, M_d), 256, 0, stream_>>>(
                h4_src, fn.data, fn.dtype, d_hc_mixes_, M_d, H4, kRmsNormEps);
        }
    };

    for (int m = 0; m < dsp.num_layers; ++m) {
        const DsparkLayerWeights& lw = dsp.layers[m];

        // Attention sub-block with exact pipelined 4-stream mHC
        launch_dspark_mhc(d_h4_a_, lw.hc_attn_fn);
        rt_mhc_split_sinkhorn_kernel<<<M_d, 16, 0, stream_>>>(
            d_hc_mixes_,
            lw.hc_attn_scale.data, lw.hc_attn_scale.dtype,
            lw.hc_attn_base.data, lw.hc_attn_base.dtype,
            d_pre_mix_b_, d_hc_post_, d_hc_comb_, M_d);
        rt_mhc_pre_mix_rmsnorm_kernel<<<M_d, 256, 0, stream_>>>(
            d_h4_a_, d_pre_mix_a_, lw.attn_norm.data, lw.attn_norm.dtype, d_x_norm_, M_d, H, kRmsNormEps);

        if (!run_dspark_attention_sublayer(m, B, blk, d_x_norm_, d_sub_out_, err_out)) {
            return false;
        }
        rt_mhc_post_update_kernel<false><<<dim3((H + 8 * 256 - 1) / (8 * 256), M_d), 256, 0, stream_>>>(
            d_h4_a_, d_sub_out_, d_hc_post_, d_hc_comb_, d_h4_b_, M_d, H);

        stamp_dspark_body(m, DsparkStepProfile::MoeStart);
        // MoE FFN sub-block with exact pipelined 4-stream mHC
        launch_dspark_mhc(d_h4_b_, lw.hc_ffn_fn);
        rt_mhc_split_sinkhorn_kernel<<<M_d, 16, 0, stream_>>>(
            d_hc_mixes_,
            lw.hc_ffn_scale.data, lw.hc_ffn_scale.dtype,
            lw.hc_ffn_base.data, lw.hc_ffn_base.dtype,
            d_pre_mix_a_, d_hc_post_, d_hc_comb_, M_d);
        rt_mhc_pre_mix_rmsnorm_kernel<<<M_d, 256, 0, stream_>>>(
            d_h4_b_, d_pre_mix_b_, lw.ffn_norm.data, lw.ffn_norm.dtype, d_x_norm_, M_d, H, kRmsNormEps);

        if (!run_dspark_moe_sublayer(m, M_d, d_x_norm_, d_sub_out_, err_out)) {
            return false;
        }
        rt_mhc_post_update_kernel<false><<<dim3((H + 8 * 256 - 1) / (8 * 256), M_d), 256, 0, stream_>>>(
            d_h4_b_, d_sub_out_, d_hc_post_, d_hc_comb_, d_h4_a_, M_d, H);
        if (m + 1 < dsp.num_layers) stamp_dspark_body(m, DsparkStepProfile::LayerEnd);
    }

    // Final collapse + `mtp.{last}.norm.weight`
    // Also emit un-normed `x_pre = hc_pre(x, pre_mix)` into unused `d_h4_b_` for exact `confidence_head` parity (`model.py:401,412`)!
    rt_mhc_pre_mix_rmsnorm_kernel<<<M_d, 256, 0, stream_>>>(
        d_h4_a_, d_pre_mix_a_, dsp.final_norm.data, dsp.final_norm.dtype, d_x_norm_, M_d, H, kRmsNormEps,
        nullptr, nullptr, has_conf ? d_h4_b_ : nullptr);

    if (aux_stream_used_ && s_aux_ != nullptr) {
        cudaEventRecord(ev_aux_idle_, s_aux_);
        cudaStreamWaitEvent(stream_, ev_aux_idle_, 0);
        aux_stream_used_ = false;
    }
    return check_cuda(cudaGetLastError(), "run_dspark_body_eager", err_out);
}

bool Ds41Tp4Runtime::dspark_moe_m3_pdl_pdl_enabled() const noexcept {
    return dspark_cfg_.decode_pdl;
}

uint32_t Ds41Tp4Runtime::dspark_moe_m3_pdl_control_flags() const noexcept {
    return ds41::dspark_moe_m3::pack_dspark_m3_control_flags(
        dspark_cfg_.decode_pdl,
        dspark_cfg_.mtp2_demand_prune && (d_dspark_seed_pos_ != nullptr),
        dspark_cfg_.direct_mr,
        dspark_cfg_.dense_fp4,
        dspark_dense_fp4_ready_,
        dspark_cfg_.body_opt,
        dspark_cfg_.decode_direct_mr,
        dspark_cfg_.fast_p17f,
        dspark_cfg_.c16_blk,
        dspark_cfg_.tc_decode_gemv,
        dspark_cfg_.prefill_attn_opt,
        dspark_cfg_.binv_exact,
        dspark_cfg_.decode_fused,
        dspark_m3_allow_m16_);
}

uint64_t Ds41Tp4Runtime::dspark_moe_m3_pdl_layer_geometry_digest() const noexcept {
    const uint32_t mask = dspark_moe_m3_pdl_eligible_layer_mask();
    if (!initialized_ || !weights_ || !weights_->has_dspark()) {
        return ds41::dspark_moe_m3::dspark_m3_layer_geometry_digest(0u, mask, nullptr);
    }
    const auto& dsp = weights_->dspark();
    const uint32_t n_layers = (dsp.num_layers > 0)
        ? static_cast<uint32_t>((dsp.num_layers < 32) ? dsp.num_layers : 32)
        : 0u;
    const bool stock_scratch_ok =
        (d_sh_p12_scratch_ != nullptr) && (d_sh_p12_ctr_ != nullptr) &&
        (d_shared_act_fp8_ != nullptr) && (d_shared_act_sc_ != nullptr);
    ds41::dspark_moe_m3::DsparkM3LayerGeom geoms[32]{};
    for (uint32_t m = 0; m < n_layers; ++m) {
        const DsparkLayerWeights& lw = dsp.layers[m];
        if (!lw.bound) continue;
        auto pos32 = [](int v) noexcept -> uint32_t {
            return (v > 0) ? static_cast<uint32_t>(v) : 0u;
        };
        const int E_mtp    = lw.experts.num_experts;
        const int I_rank   = lw.experts.inter_per_rank;
        const int I_shared = lw.shared_w1.rows;
        const bool stock_fast_ok =
            dspark_cfg_.body_opt &&
            (dsp.topk == kDsparkTopK) &&
            (E_mtp >= dsp.topk && E_mtp <= 128 && (E_mtp & 7) == 0) &&
            ds41::dspark_moe_m3::dspark_fast_moe_allowed(I_rank, dspark_cfg_.tp1_fast_moe) &&
            (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16) &&
            ((I_shared & 31) == 0) &&
            stock_scratch_ok;
        const bool has_hyb =
            lw.experts.is_hybrid_s1 || lw.experts.is_hybrid_s3 || lw.experts.is_hybrid_s2 ||
            (lw.experts.d_s1_offs != nullptr) || (lw.experts.d_s3_offs != nullptr) || (lw.experts.d_s2_offs != nullptr);
        geoms[m].num_experts         = pos32(E_mtp);
        geoms[m].gate_rows           = pos32(lw.ffn_gate_weight.rows);
        geoms[m].routed_inter_rank   = pos32(I_rank);
        geoms[m].shared_inter_dim    = pos32(I_shared);
        geoms[m].gate_weight_dtype   = lw.ffn_gate_weight.dtype;
        geoms[m].gate_bias_dtype     = lw.ffn_gate_bias.dtype;
        geoms[m].shared_replicated   = lw.shared_replicated ? 1u : 0u;
        geoms[m].stock_fast_eligible = stock_fast_ok ? 1u : 0u;
        geoms[m].m3_eligible         = ((mask & (1u << m)) != 0u) ? 1u : 0u;
        geoms[m].has_hybrid_scales   = has_hyb ? 1u : 0u;
    }
    return ds41::dspark_moe_m3::dspark_m3_layer_geometry_digest(n_layers, mask, geoms);
}

const char* Ds41Tp4Runtime::dspark_moe_m3_pdl_ineligible_reason() const noexcept {
    if (!initialized_ || !weights_ || !weights_->has_dspark()) return "no_dspark";
    if (!dspark_cfg_.body_opt) return "body_opt_disabled";
    if (dspark_cfg_.dense_fp4 || dspark_dense_fp4_ready_) return "dense_fp4_active";
    const auto& dsp = weights_->dspark();
    if (dsp.num_layers <= 0) return "zero_layers";
    if (dsp.topk != ds41::dspark_moe_m3::kDsparkM3TopK) return "topk_mismatch";
    const int n_layers = (dsp.num_layers < 32) ? dsp.num_layers : 32;
    for (int m = 0; m < n_layers; ++m) {
        const DsparkLayerWeights& lw = dsp.layers[m];
        if (!lw.bound) continue;
        if (!ds41::dspark_moe_m3::dspark_fast_moe_allowed(lw.experts.inter_per_rank, dspark_cfg_.tp1_fast_moe)) return "tp1_fast_moe_off";
        if (lw.shared_replicated) return "shared_replicated";
        if (!ds41::dspark_moe_m3::m3_width(lw.experts.inter_per_rank) ||
            lw.shared_w1.rows != lw.experts.inter_per_rank) return "inter_dim_mismatch";
        if (!ds41::dspark_moe_m3::dspark_fast_moe_allowed(lw.experts.inter_per_rank, dspark_cfg_.tp1_fast_moe)) return "tp1_fast_moe_off";
        if (((lw.experts.is_hybrid_s1) != (lw.experts.d_s1_offs != nullptr)) ||
            ((lw.experts.is_hybrid_s3) != (lw.experts.d_s3_offs != nullptr)) ||
            ((lw.experts.is_hybrid_s2) != (lw.experts.d_s2_offs != nullptr))) {
            return "hybrid_scale_offs_mismatch";
        }
        if (!lw.experts.m3_raw_layout_valid) return "routed_layout_ineligible";
        if (!lw.shared_w1.m3_fp8_layout_valid || !lw.shared_w3.m3_fp8_layout_valid || !lw.shared_w2.m3_fp8_layout_valid) {
            return "shared_fp8_layout_ineligible";
        }
    }
    return "scratch_or_gate_ineligible";
}

uint32_t Ds41Tp4Runtime::dspark_moe_m3_pdl_eligible_layer_mask() const noexcept {
    if (!initialized_ || !weights_ || !weights_->has_dspark() || !dspark_cfg_.body_opt) {
        return 0u;
    }
    const auto& dsp = weights_->dspark();
    const int R = weights_->rank();
    const bool m3_dense_fp4_blocked =
        dspark_cfg_.dense_fp4 || dspark_dense_fp4_ready_;
    const bool scratch_ok =
        (d_dspark_mhc_split_ != nullptr) && (d_dspark_mhc_arrive_ != nullptr) && (d_dspark_dedup_ids_ != nullptr) &&
        (d_sh_p12_scratch_ != nullptr) && (d_sh_p12_ctr_ != nullptr) &&
        dspark_m3_aligned4(d_x_norm_) &&
        dspark_m3_aligned16(d_act_fp8_) && dspark_m3_aligned16(d_act_scale_) &&
        (d_router_raw_ != nullptr) &&
        (d_active_exp_ != nullptr) && (d_expert_offs_ != nullptr) &&
        (d_expert_rows_ != nullptr) && (d_pair_rw_ != nullptr) &&
        (d_tok_to_pairs_ != nullptr) && (d_pair_slot_ != nullptr) &&
        (d_num_active_ != nullptr) && (d_moe_work_ctr_ != nullptr) &&
        dspark_m3_aligned16(d_shared_act_fp8_) && (d_shared_act_sc_ != nullptr) &&
        dspark_m3_aligned16(d_moe_act_fp8_) && (d_moe_act_sc_ != nullptr) &&
        (d_sub_out_ != nullptr);
    uint32_t mask = 0u;
    const int n_layers = (dsp.num_layers < 32) ? dsp.num_layers : 32;
    for (int m = 0; m < n_layers; ++m) {
        const DsparkLayerWeights& lw = dsp.layers[m];
        if (!lw.bound || !ds41::dspark_moe_m3::dspark_fast_moe_allowed(lw.experts.inter_per_rank, dspark_cfg_.tp1_fast_moe)) continue;
        const bool run_shared = (!lw.shared_replicated) || (R == 0);
        const auto p = build_dspark_moe_m3_layer_params(
            lw, dsp.topk, /*M_cur=*/1, kHiddenSize, sm_count_, run_shared,
            /*env_enabled=*/true, m3_dense_fp4_blocked,
            scratch_ok,
            /*dmr_armed=*/false, /*dmr_sink_valid=*/false, /*dmr_op=*/0u, /*dmr_M=*/0);
        if (ds41::dspark_moe_m3::can_use_dspark_moe_m3_pdl(p)) {
            mask |= (1u << static_cast<uint32_t>(m));
        }
    }
    return mask;
}

