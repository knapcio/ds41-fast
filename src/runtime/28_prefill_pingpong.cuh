// src/runtime/28_prefill_pingpong.cuh — Dual-microbatch A/B prefill ping-pong pipeline
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/28_prefill_pingpong.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// Pass 15H/15J: Lossless 0-ULP Dual-Microbatch A/B Prefill Ping-Pong
//   Mode 1 (`kAttnPingPongUnifiedMoe`): A/B Attn Ping-Pong + 1x Unified MoE
//          with 2-band Split-AB RS (4 RS calls/L, optimal @ M=8192).
//   Mode 2 (`kFullPingPong`): Full A/B Attn + MoE + Cross-Layer Ping-Pong
//          with 48-SM uncontested W2 + L2-hot in-band shared_w2 (optimal @ M=16384).
//   ALL RoCE collectives execute strictly sequentially on `comm_stream_` in
//   deterministic lockstep order on all ranks (ZERO concurrent RoCE calls!).
// ============================================================================

static uint64_t read_host_mem_available_mib() noexcept {
    return ds41::z2b::read_mem_available_mib();
}

uint64_t Ds41Tp4Runtime::cluster_min_host_mem_available_mib(bool* transport_ok_out) noexcept {
    if (transport_ok_out) *transport_ok_out = true;
    const uint64_t local_mib = read_host_mem_available_mib();
    const int W = weights_ ? weights_->world_size() : 1;
    if (W <= 1) return local_mib;
    if (comm_.allgather_host_small) {
        uint64_t all_mib[kWorldSize] = {0ULL, 0ULL, 0ULL, 0ULL};
        const uint32_t seq = comm_seq_++;
        if (comm_.allgather_host_small(&local_mib, all_mib, sizeof(uint64_t), seq)) {
            return ds41::pingpong::agree_cluster_min_free_mib(all_mib, W);
        }
        if (transport_ok_out) *transport_ok_out = false;
        return 0ULL; // Fail closed on collective failure so all ranks agree!
    }
    if (comm_.allreduce_argmax) {
        // Exact integer min via max(-local_mib) in FP64 (local_mib << 2^53).
        DistributedArgmaxCandidate cand{};
        cand.score = -static_cast<double>(local_mib);
        cand.token_id = 0;
        const uint32_t seq = comm_seq_++;
        if (comm_.allreduce_argmax(&cand, 1, seq)) {
            const double neg_min = -cand.score;
            return (neg_min > 0.0) ? static_cast<uint64_t>(neg_min + 0.5) : 0ULL;
        }
        if (transport_ok_out) *transport_ok_out = false;
        return 0ULL;
    }
    return std::min<uint64_t>(local_mib, min_free_ram_mib_);
}

void Ds41Tp4Runtime::cluster_min_free_and_pp_scratch(uint64_t& out_min_free_mib, int32_t& out_min_pp_mb) noexcept {
    const uint64_t local_mib = read_host_mem_available_mib();
    const bool local_pp_ready =
        (pp_scratch_max_mb_ > 0) &&
        d_pp_qkv_ag_[0] != nullptr && d_pp_qkv_ag_[1] != nullptr &&
        d_pp_wo_a2a_tx_[0] != nullptr && d_pp_wo_a2a_tx_[1] != nullptr &&
        d_pp_wo_a2a_rx_[0] != nullptr && d_pp_wo_a2a_rx_[1] != nullptr &&
        d_pp_moe_ag_[0] != nullptr && d_pp_moe_ag_[1] != nullptr &&
        d_pp_win_prev_b_ != nullptr;
    const uint64_t local_pp = local_pp_ready ? static_cast<uint64_t>(pp_scratch_max_mb_) : 0ULL;
    const int W = weights_ ? weights_->world_size() : 1;
    if (W <= 1) {
        out_min_free_mib = local_mib;
        out_min_pp_mb = static_cast<int32_t>(local_pp);
        return;
    }
    if (comm_.allgather_host_small) {
        uint64_t local_pair[2] = {local_mib, local_pp};
        uint64_t all_pairs[kWorldSize][2] = {};
        const uint32_t seq = comm_seq_++;
        if (comm_.allgather_host_small(local_pair, all_pairs, sizeof(local_pair), seq)) {
            uint64_t min_free = all_pairs[0][0];
            uint64_t min_pp   = all_pairs[0][1];
            for (int r = 1; r < W; ++r) {
                if (all_pairs[r][0] < min_free) min_free = all_pairs[r][0];
                if (all_pairs[r][1] < min_pp)   min_pp   = all_pairs[r][1];
            }
            out_min_free_mib = min_free;
            out_min_pp_mb    = static_cast<int32_t>(min_pp);
            return;
        }
        out_min_free_mib = 0ULL;
        out_min_pp_mb    = 0;
        return;
    }
    out_min_free_mib = cluster_min_host_mem_available_mib();
    out_min_pp_mb    = 0;
}

ds41::paired_32k::ClusterVoteResult Ds41Tp4Runtime::cluster_vote_ranks(
    bool local_ok, uint64_t agreement
) noexcept {
    const int W = weights_ ? weights_->world_size() : 1;
    if (W <= 1) {
        const bool ok = local_ok && (agreement != 0ULL);
        return {ok, true, ok ? "accepted" : "local_rejected"};
    }
    if (comm_.allgather_host_small) {
        const uint64_t flag = (local_ok && agreement != 0ULL) ? agreement : 0ULL;
        uint64_t all_flags[kWorldSize] = {0ULL, 0ULL, 0ULL, 0ULL};
        const uint32_t seq = comm_seq_++;
        const bool transport_ok = comm_.allgather_host_small(&flag, all_flags, sizeof(uint64_t), seq);
        return ds41::paired_32k::evaluate_cluster_vote(
            all_flags, W, local_ok, agreement, transport_ok);
    }
    return {false, false, "transport_fault"};
}

bool Ds41Tp4Runtime::cluster_all_ranks_ok(bool local_ok, uint64_t agreement) noexcept {
    const int W = weights_ ? weights_->world_size() : 1;
    if (W <= 1) return local_ok && (agreement != 0ULL);
    if (comm_.allgather_host_small) {
        return cluster_vote_ranks(local_ok, agreement).accepted;
    }
    if (comm_.allreduce_argmax && agreement == 1ULL) {
        const bool eff_ok = local_ok && (agreement != 0ULL);
        DistributedArgmaxCandidate cand{};
        cand.score = eff_ok ? 0.0 : 1.0;
        cand.token_id = 0;
        const uint32_t seq = comm_seq_++;
        if (!comm_.allreduce_argmax(&cand, 1, seq)) return false;
        return eff_ok && (cand.score < 0.5);
    }
    return false;
}

ds41::prefill_swa_boundary::ClusterAgreementResult Ds41Tp4Runtime::cluster_agree_pingpong(
    bool local_ok,
    uint64_t base_wire,
    bool want_swa_boundary_a,
    bool want_swa_boundary_b
) noexcept {
    ds41::prefill_swa_boundary::ClusterAgreementResult res{};
    const int W = weights_ ? weights_->world_size() : 1;
    if (W <= 1) {
        res.pp_ok = local_ok;
        return res; // CQSP-64 SWA boundary AG needs a cluster.
    }
    if (comm_.allgather_host_small) {
        const uint64_t word = ds41::prefill_swa_boundary::pack_cluster_agreement_word(
            local_ok, base_wire, want_swa_boundary_a, want_swa_boundary_b);
        uint64_t all_words[kWorldSize] = {0ULL, 0ULL, 0ULL, 0ULL};
        const uint32_t seq = comm_seq_++;
        if (!comm_.allgather_host_small(&word, all_words, sizeof(uint64_t), seq)) {
            return ds41::prefill_swa_boundary::ClusterAgreementResult{};
        }
        return ds41::prefill_swa_boundary::resolve_cluster_agreement(all_words, W, base_wire);
    }
    // Without allgather_host_small, fall back to stock full SWA KV AG (fail closed).
    res.pp_ok = cluster_all_ranks_ok(local_ok, base_wire);
    return res;
}

ds41::prefill_swa_boundary::ClusterAgreementResult Ds41Tp4Runtime::cluster_agree_prefill_transport(
    bool local_pp_ok,
    uint64_t pp_base_wire,
    uint64_t sb_wire,
    bool want_swa_boundary_a,
    bool want_swa_boundary_b
) noexcept {
    ds41::prefill_swa_boundary::ClusterAgreementResult res{};
    const int W = weights_ ? weights_->world_size() : 1;
    if (W <= 1) {
        res.pp_ok = local_pp_ok;
        return res;
    }
    if (comm_.allgather_host_small) {
        const uint64_t pp_word = ds41::prefill_swa_boundary::pack_cluster_agreement_word(
            local_pp_ok, pp_base_wire, want_swa_boundary_a, want_swa_boundary_b);
        const uint64_t local_pair[2] = {pp_word, sb_wire};
        uint64_t all_pairs[kWorldSize * 2] = {};
        const uint32_t seq = comm_seq_++;
        if (!comm_.allgather_host_small(local_pair, all_pairs, sizeof(local_pair), seq)) {
            res.collective_failed = true;
            return res;
        }
        uint64_t all_pp[kWorldSize] = {};
        uint64_t all_sb[kWorldSize] = {};
        for (int r = 0; r < W; ++r) {
            all_pp[r] = all_pairs[r * 2 + 0];
            all_sb[r] = all_pairs[r * 2 + 1];
        }
        return ds41::prefill_swa_boundary::resolve_prefill_transport_agreement(
            all_pp, all_sb, W, local_pp_ok ? pp_base_wire : 0ULL, sb_wire);
    }
    // Multi-rank transport agreement requires exact 64-bit word comparison across all ranks;
    // fail closed if allgather_host_small is unavailable.
    res.collective_failed = true;
    return res;
}

bool Ds41Tp4Runtime::ensure_cqsp64_phys_cache(int need_m_sp, std::string* err_out, bool startup) {
    if (need_m_sp <= 0) return false;
    if (cqsp64_topk_phys_cap_ >= need_m_sp && d_cqsp64_topk_phys_ != nullptr) {
        return true;
    }
    // All-chunk dispatch only consumes prewarmed storage. If startup
    // declined the cache, use the existing logical page-table fallback.
    if (!startup && prefill_cqsp64::env_cqsp64_all_chunks()) return false;
    // The usual 4096 SP rows require 8 MiB at M=16384 (three ranks: 5462 rows, 10.7 MiB).
    const int cap = std::max(need_m_sp, sp_stride(std::min(16384, cfg_.max_batch_tokens)));
    const size_t bytes = static_cast<size_t>(cap) * kIndexTopK * sizeof(int32_t);
    if (d_cqsp64_topk_phys_ != nullptr) {
        cudaFree(d_cqsp64_topk_phys_);
        d_cqsp64_topk_phys_ = nullptr;
        cqsp64_topk_phys_cap_ = 0;
        cqsp64_phys_resolved_src_ = -1;
        cqsp64_phys_resolved_m_sp_ = 0;
    }
    if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_cqsp64_topk_phys_), bytes),
                    "d_cqsp64_topk_phys", err_out)) {
        d_cqsp64_topk_phys_ = nullptr;
        return false;
    }
    cqsp64_topk_phys_cap_ = cap;
    cqsp64_phys_resolved_src_ = -1;
    cqsp64_phys_resolved_m_sp_ = 0;
    return true;
}

bool Ds41Tp4Runtime::ensure_pingpong_scratch(int need_mb, std::string* err_out, uint64_t agreed_min_free_mib) {
    if (need_mb <= 0) return false;
    if (pp_scratch_max_mb_ >= need_mb &&
        d_pp_qkv_ag_[0] != nullptr && d_pp_qkv_ag_[1] != nullptr &&
        d_pp_wo_a2a_tx_[0] != nullptr && d_pp_wo_a2a_tx_[1] != nullptr &&
        d_pp_wo_a2a_rx_[0] != nullptr && d_pp_wo_a2a_rx_[1] != nullptr &&
        d_pp_moe_ag_[0] != nullptr && d_pp_moe_ag_[1] != nullptr &&
        d_pp_win_prev_b_ != nullptr) {
        return true;
    }
    const int mb_pad = sp_pad(need_mb);
    const size_t qkv_b  = static_cast<size_t>(mb_pad) * kSpQkvAgRowBytes;
    const size_t a2a_b  = static_cast<size_t>(mb_pad) * kSpWoA2aRowBytes;
    const size_t moe_b  = static_cast<size_t>(mb_pad) * kPpMoeAgRowBytes;
    const size_t win_b  = static_cast<size_t>(mb_pad) * kSwaWindow * sizeof(int32_t);
    const size_t tot_b  = 2u * qkv_b + 4u * a2a_b + 2u * moe_b + win_b;
    const uint64_t need_mib = (tot_b + (1ULL << 20) - 1ULL) >> 20;
    const uint64_t avail_mib = (agreed_min_free_mib > 0ULL) ? agreed_min_free_mib : read_host_mem_available_mib();
    if (avail_mib < min_free_ram_mib_ + need_mib) {
        return false; // Honor cluster-agreed hard RAM floor -> graceful SingleBatch fallback!
    }
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    for (int i = 0; i < 2; ++i) {
        freep(d_pp_qkv_ag_[i]);
        freep(d_pp_wo_a2a_tx_[i]);
        freep(d_pp_wo_a2a_rx_[i]);
        freep(d_pp_moe_ag_[i]);
    }
    freep(d_pp_win_prev_b_);
    pp_scratch_max_mb_ = 0;

    auto alloc_z = [&](auto** ptr, size_t bytes, const char* tag) -> bool {
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(ptr), bytes), tag, err_out)) return false;
        return check_cuda(cudaMemset(*ptr, 0, bytes), tag, err_out);
    };
    for (int i = 0; i < 2; ++i) {
        if (!alloc_z(&d_pp_qkv_ag_[i], qkv_b, "d_pp_qkv_ag") ||
            !alloc_z(&d_pp_wo_a2a_tx_[i], a2a_b, "d_pp_wo_a2a_tx") ||
            !alloc_z(&d_pp_wo_a2a_rx_[i], a2a_b, "d_pp_wo_a2a_rx") ||
            !alloc_z(&d_pp_moe_ag_[i], moe_b, "d_pp_moe_ag")) {
            return false;
        }
    }
    if (!alloc_z(&d_pp_win_prev_b_, win_b, "d_pp_win_prev_b")) {
        return false;
    }
    pp_scratch_max_mb_ = mb_pad;
    return true;
}

bool Ds41Tp4Runtime::forward_prefill_pingpong_range(
    int start_layer,
    int end_layer,
    const int32_t* slot_ids,
    const int32_t* token_ids,
    const int32_t* positions,
    int M,
    ds41::pingpong::PingPongMode mode,
    const ds41::pingpong::MicrobatchSplit& split,
    const ds41::prefill_dual_mb::Plan& reuse,
    const ds41::prefill_p16l::W2DirectMrCdfp16Plan& cdf,
    bool glp_fold_at_exit,
    std::string* err_out,
    const ds41::prefill_swa_boundary::MicrobatchPlan& swa_bnd_plan_a,
    const ds41::prefill_swa_boundary::MicrobatchPlan& swa_bnd_plan_b,
    bool scoring_forward
) {
    if (nvme_offload_active_) {
        if (err_out) *err_out = "forward_prefill_pingpong_range is disabled under NVMe offload (Stage A uses single-batch cold bank)";
        return false;
    }
    struct PpCommDrainGuard {
        Ds41Tp4Runtime* rt = nullptr;
        bool armed = true;
        ~PpCommDrainGuard() noexcept {
            if (armed && rt != nullptr) {
                if (!rt->prefill_slice_abandoning_) {
                    if (rt->comm_.abort_transport) rt->comm_.abort_transport();
                    else if (rt->comm_.poison_ring) rt->comm_.poison_ring();
                }
                for (cudaStream_t s : {rt->comm_stream_, rt->stream_, rt->s_aux_, rt->s_promo_, rt->s_mhc_}) {
                    if (s != nullptr && cudaStreamSynchronize(s) != cudaSuccess) {
                        rt->mark_teardown_quarantined();
                    }
                }
            }
        }
    } pp_comm_drain_guard{this, true};
    const int W = weights_->world_size();
    const int R = weights_->rank();
    const int H = kHiddenSize;
    const auto tp_shard = ds41::tp::attn_shard(R, W);
    const int H_local = tp_shard.heads;
    const int o_groups_local = tp_shard.groups;
    const int o_mid_local_dim = tp_shard.o_mid;
    const int Ma = split.a_tokens;
    const int Mb = split.b_tokens;
    const int Ma_sp_stride = sp_stride(Ma); // Ma % tp::sp_half_align(W) == 0 => exact Ma / W
    const int Mb_sp_stride = sp_stride(Mb); // Supports ANY remainder of Mb!
    const int Ma_sp = std::max(0, std::min(Ma_sp_stride, Ma - R * Ma_sp_stride));
    const int Mb_sp = std::max(0, std::min(Mb_sp_stride, Mb - R * Mb_sp_stride));
    const int Ma_pad = sp_pad(Ma);
    const int Mb_pad = sp_pad(Mb);
    const int M_pad  = Ma_pad + Mb_pad; // == sp_pad(M) <= max_m_pad4!
    const bool mode1_direct = (mode == ds41::pingpong::PingPongMode::kAttnPingPongUnifiedMoe) &&
                              ds41::prefill_p21b::env_prefill_mode1_zero_unpack();
    const bool is_mode2 = (mode == ds41::pingpong::PingPongMode::kFullPingPong);
    const bool is_hybrid_16k = (mode == ds41::pingpong::PingPongMode::kHybrid16kW1W3) &&
                               (d_expert_mid_ != nullptr) && (Ma >= 128) && (Mb >= 128);
    const bool p39e_encoder = (mode1_direct || is_hybrid_16k) && !reuse.valid && !cdf.valid &&
        end_layer <= kNumEncoderLayers && env_batch_invariant_exact() > 0;
    const bool prime_tma = is_hybrid_16k && env_flag_with_alias("DS41_PP_P41H_PRIME_TMA", nullptr, false);
    const bool fresh_w2 = !is_mode2 && env_flag_with_alias("DS41_PP_P41H_W2_FRESH", nullptr, false);
    // Every prefill W2 kernel but P24A is built for 576.
    auto w2_width_ok = [&](int inter, bool p24a) {
        if (ds41::prefill_p24a::prefill_w2_width_ok(inter, p24a)) return true;
        if (err_out) *err_out = "pp: this routed W2 path has no kernel for expert width " + std::to_string(inter);
        return false;
    };
    const bool w2_one_fence = ds41::prefill_p24a::env_w2_one_fence();
    const bool p39e_overlap = p39e_encoder && env_flag_with_alias("DS41_PP_P39E_OVERLAP", nullptr, false);
    const bool p39e_tx_stage = p39e_encoder && env_flag_with_alias("DS41_PP_P39E_TX_STAGE", nullptr, false);
    const bool p39e_router = p39e_encoder && env_flag_with_alias("DS41_PP_P39E_ROUTER", nullptr, true);
    const bool needs_band_stitch = (!is_mode2 && !is_hybrid_16k);
    const bool p13d_on = env_prefill_attn_opt();
    const bool use_w2_p13e = env_prefill_opt_enabled() && env_prefill_w2_p13e();
    const bool tc_dec = env_tc_decode_gemv();
    const int sm_count = sm_count_;
    const int w2_overlap_sm_reserve = []() noexcept -> int {
        const char* e = std::getenv("DS41_W2_OVERLAP_SM_RESERVE");
        if (!e || e[0] == '\0') return 4;
        int v = std::atoi(e);
        if (v < 0) v = 0;
        if (v > 16) v = 16;
        return v;
    }();
    const int overlap_sm_count = std::max(1, sm_count - w2_overlap_sm_reserve);
    const bool m1_staged_candidate = M >= 3584 && M <= 8192 && use_w2_p13e &&
        !env_prefill_w2_l2pin() && ds41::prefill_p24a::env_w2_p24a_enabled() &&
        env_flag_with_alias("DS41_PP_M1_STAGED_P24A", nullptr, false);
    const int m1_bands =
        (pp_agreed_w2_plan_.active &&
         pp_agreed_w2_plan_.mode == ds41::pingpong::PingPongMode::kAttnPingPongUnifiedMoe &&
         pp_agreed_w2_plan_.m1_staged_bands > 0)
            ? pp_agreed_w2_plan_.m1_staged_bands
            : [&]() noexcept -> int {
                  const char* e = std::getenv("DS41_PP_M1_BANDS");
                  const int v = e ? std::atoi(e) : 0;
                  if (v == 2 || v == 4 || v == 5 || v == 10) return v;
                  if (m1_staged_candidate) return 20 / ds41::prefill_p16b::w2_accumulator_tiles(M);
                  return (M <= 4608) ? 4 : 5;
              }();
    const int m1_tiles_per_band = (H / 256) / m1_bands;
    const int m1_band_cols      = m1_tiles_per_band * 256;
    const bool m1_p24b = mode == ds41::pingpong::PingPongMode::kAttnPingPongUnifiedMoe &&
                         ds41::ced_w2_p24b::env_m1_p24b();
    const bool m1_shw2_ovl = []() noexcept -> bool {
        const char* e = std::getenv("DS41_PP_M1_SHW2_OVL");
        if (!e || e[0] == '\0') return true;
        return std::atoi(e) != 0;
    }();

    // Prepare rebased SWA win_prev for Half B without mutating d_batch_win_prev_
    // (Pass 15M: 100% skipped when inline win_prev is active -> 0 D2D copy, 0 rebase kernel!).
    const bool pp_inline_win = (inline_win_p0_ >= 0);
    if (!pp_inline_win) {
        const size_t win_b_elems = static_cast<size_t>(Mb) * kSwaWindow;
        if (!check_cuda(cudaMemcpyAsync(
                d_pp_win_prev_b_,
                d_batch_win_prev_ + static_cast<size_t>(Ma) * kSwaWindow,
                win_b_elems * sizeof(int32_t),
                cudaMemcpyDeviceToDevice, stream_), "pp copy win_prev_b", err_out)) {
            return false;
        }
        rt_rebase_batch_win_prev_kernel<<<static_cast<unsigned int>((win_b_elems + 255u) / 256u), 256, 0, stream_>>>(
            d_pp_win_prev_b_, win_b_elems, Ma);
    }

    struct MbView {
        int            max_position;
        int            idx;         // 0 = A, 1 = B
        int            off;         // 0 or Ma
        int            m;           // Ma or Mb
        int            m_sp_stride; // sp_stride(Ma) or sp_stride(Mb) (rank-uniform collective stride)
        int            m_sp;        // Valid rows owned by rank R (<= m_sp_stride)
        int            m_pad;       // W * m_sp_stride
        size_t         ro_local;    // R * m_sp_stride
        size_t         ro_global;   // off + R * m_sp_stride
        __nv_bfloat16* h4_a;
        __nv_bfloat16* h4_b;
        float*         pm_a;
        float*         pm_b;
        float*         mix;
        float*         post;
        float*         comb;
        float*         ffn_post;       // Pass 16C: disjoint peer-quarter slot in d_hc_post_ for h4_b-skip
        float*         ffn_comb;       // Pass 16C: disjoint peer-quarter slot in d_hc_comb_ for h4_b-skip
        float*         rsqrt;
        __nv_bfloat16* x_norm_full;
        __nv_bfloat16* x_norm_sp;
        uint8_t*       act_fp8;
        uint8_t*       act_sc;
        __nv_bfloat16* qr_sp;
        __nv_bfloat16* kv_win_cur;
        const int32_t* win_prev;
        int            inline_p0;
        float*         sub_out_f32;
        __nv_bfloat16* sub_out_bf16;
        __nv_bfloat16* ffn_sub_out_bf16; // Pass 16C: d_sub_out_band_bf16_ slice (Mode 1 banded OR Mode 2 h4_b-skip)
        int32_t*       topk;
        int32_t*       topk_n;
        int32_t*       cblk;
        int32_t*       ccnt;
        int32_t*       eids;
        float*         rw;
        uint8_t*       qkv_ag_buf;
        uint8_t*       a2a_tx;
        uint8_t*       a2a_rx;
        uint8_t*       moe_ag_buf;
        cudaEvent_t    ev_ready;
        cudaEvent_t    ev_comm;
        cudaEvent_t    ev_w2_rs;
    };

    auto make_mb = [&](int idx) -> MbView {
        MbView v{};
        v.idx         = idx;
        v.off         = (idx == 0) ? 0 : Ma;
        v.m           = (idx == 0) ? Ma : Mb;
        // Index source layers share this immutable host position span.
        v.max_position = 0;
        for (int i = 0; i < v.m; ++i)
            v.max_position = std::max(v.max_position, positions[v.off + i]);
        v.m_sp_stride = (idx == 0) ? Ma_sp_stride : Mb_sp_stride;
        v.m_sp        = (idx == 0) ? Ma_sp : Mb_sp;
        v.m_pad       = (idx == 0) ? Ma_pad : Mb_pad;
        v.ro_local    = static_cast<size_t>(R) * static_cast<size_t>(v.m_sp_stride);
        v.ro_global   = static_cast<size_t>(v.off) + v.ro_local;
        v.h4_a      = d_h4_a_ + v.ro_global * kHcMult * H;
        v.h4_b      = d_h4_b_ + v.ro_global * kHcMult * H;
        v.pm_a      = d_pre_mix_a_ + v.ro_global * kHcMult;
        v.pm_b      = d_pre_mix_b_ + v.ro_global * kHcMult;
        v.mix       = d_hc_mixes_ + v.ro_global * 24u;
        v.post      = d_hc_post_ + v.ro_global * kHcMult;
        v.comb      = d_hc_comb_ + v.ro_global * 16u;
        // Pass 18A: Pick a rank-disjoint shard inside [v.off, v.off + v.m) that NEVER overflows v.m
        // even when Mb % 4 != 0 on Rank 2 (`(2 ^ 1) * Mb_sp_stride + Mb_sp_stride > Mb`):
        // Rank 0 -> shard 1 ([m_sp_stride, 2*m_sp_stride)); all other ranks -> shard 0 ([0, m_sp)).
        const size_t alt_q = (R == 0) ? 1u : 0u;
        const size_t alt_ro_global = static_cast<size_t>(v.off) + alt_q * static_cast<size_t>(v.m_sp_stride);
        v.ffn_post  = d_hc_post_ + alt_ro_global * kHcMult;
        v.ffn_comb  = d_hc_comb_ + alt_ro_global * 16u;
        v.rsqrt     = d_mhc_rsqrt_ + v.ro_global;
        v.x_norm_full = d_x_norm_ + static_cast<size_t>(v.off) * H;
        v.x_norm_sp   = d_x_norm_ + v.ro_global * H;
        // CQSP-64 attention writes 32768 columns for each of the rank's rows: 8192 bytes per row of A
        // on four ranks, 10923 on three. The buffer has act_row_bytes() per row on every rank.
        v.act_fp8     = d_act_fp8_ + ((idx == 0) ? 0u : static_cast<size_t>(Ma) * act_row_bytes());
        v.act_sc      = d_act_scale_ + ((idx == 0) ? 0u : static_cast<size_t>(Ma) * (act_row_bytes() / 32u));
        v.qr_sp       = d_qr_ + v.ro_global * kQLoraRank;
        v.kv_win_cur  = d_kv_win_cur_ + static_cast<size_t>(v.off) * kHeadDim;
        v.win_prev    = pp_inline_win ? nullptr : ((idx == 0) ? d_batch_win_prev_ : d_pp_win_prev_b_);
        v.inline_p0   = pp_inline_win ? positions[v.off] : -1;
        v.sub_out_f32 = d_sub_out_ + static_cast<size_t>(v.off) * H;
        v.sub_out_bf16 = d_sub_out_bf16_ + ((idx == 0) ? 0u : static_cast<size_t>(Ma_sp_stride) * H);
        v.ffn_sub_out_bf16 = d_sub_out_band_bf16_ + ((idx == 0) ? 0u : static_cast<size_t>(Ma_sp_stride) * H);
        v.topk        = d_comp_topk_ + static_cast<size_t>(v.off) * kIndexTopK;
        v.topk_n      = d_comp_topk_n_ + v.off;
        v.cblk        = d_cand_blocks_ + static_cast<size_t>(v.off) * kCandidateTopKBlocks;
        v.ccnt        = d_cand_count_ + v.off;
        v.eids        = d_router_eids_ + static_cast<size_t>(v.off) * kTopK;
        v.rw          = d_router_rw_ + static_cast<size_t>(v.off) * kTopK;
        v.qkv_ag_buf  = d_pp_qkv_ag_[idx];
        v.a2a_tx      = d_pp_wo_a2a_tx_[idx];
        v.a2a_rx      = d_pp_wo_a2a_rx_[idx];
        v.moe_ag_buf  = d_pp_moe_ag_[idx];
        v.ev_ready    = (idx == 0) ? pp_ev_a_ready_ : pp_ev_b_ready_;
        v.ev_comm     = (idx == 0) ? pp_ev_a_comm_  : pp_ev_b_comm_;
        v.ev_w2_rs    = (idx == 0) ? pp_ev_a_w2_rs_ : pp_ev_b_w2_rs_;
        return v;
    };

    const MbView mbA = make_mb(0);
    const MbView mbB = make_mb(1);
    // Rank-uniform collective stride bounds: all ranks must agree on use_mhc_p13e / use_skip_h4b
    // on every odd chunk width (e.g. 8061..8063 with DS41_PREFILL_MHC64=1) so sliced prefill
    // suspensions never diverge across ranks.
    const bool use_mhc_p13e = ds41::prefill_slice::pp_use_mhc_p13e(
        env_prefill_mhc_p13e(), env_prefill_mhc64(), Ma_sp_stride, Mb_sp_stride);
    const bool use_skip_h4b = ds41::prefill_slice::pp_use_skip_h4b(
        env_prefill_mhc_p13e(), env_prefill_mhc64(), env_prefill_mhc_skip_h4b(),
        d_sub_out_band_bf16_ != nullptr, Ma, Mb, Ma_sp_stride, Mb_sp_stride);
    last_prefill_diag_.pp_mode      = static_cast<int>(mode);
    last_prefill_diag_.m1_dmr_valid = 0;
    last_prefill_diag_.use_skip_h4b = use_skip_h4b ? 1 : 0;
    last_prefill_diag_.ma           = Ma;
    last_prefill_diag_.mb           = Mb;
    last_prefill_diag_.pad_rows     = Mb_pad - Mb;
    last_prefill_diag_.cqsp64_layers = 0;
    last_prefill_diag_.swa_boundary_ag_calls = 0;
    last_prefill_diag_.cqsp64_halfregq_calls = 0;
    last_prefill_diag_.cqsp64_swa_bf16_calls = 0;
    const bool use_direct_moe_ag = use_mhc_p13e && env_prefill_mhc_direct_moe_ag() && (H == kHiddenSize) && (kTopK == 6);
    int cq_phys_resolved_src[2] = {-1, -1};

    ds41::pp_prof::RangeProfiler pp_prof(ds41::pp_prof::env_pp_profile_level());
    ds41::prefill_p16l::cuda::BandProfile cdf_profile(pp_prof);
    if (pp_prof.active()) {
        auto& g = pp_prof.gates();
        g.rank              = R;
        g.start_layer       = start_layer;
        g.end_layer         = end_layer;
        g.M                 = M;
        g.Ma                = Ma;
        g.Mb                = Mb;
        g.mode_id           = static_cast<int>(mode);
        g.is_mode2          = is_mode2;
        // Emit geometry before the layer loop. The profiler's normal
        // summary runs only after both streams synchronize.
        if (is_hybrid_16k && pp_prof.level() >= 2) {
            std::fprintf(stderr,
                         "[ds41_pp_xray] rank=%d first_pos=%d M=%d A=%d B=%d w2=%s "
                         "reuse_bands=%d peer_bytes=%zu,%zu\n",
                         R, positions[0], M, Ma, Mb,
                         !reuse.valid ? "split" : reuse.native_p24a ? "p24a-dual" : (reuse.separate ? "dual" : "unified"),
                         reuse.bands, reuse.a.q_bytes, reuse.b.q_bytes);
        }
        g.is_hybrid_16k     = is_hybrid_16k;
        g.use_mhc_p13e      = use_mhc_p13e;
        g.use_skip_h4b      = use_skip_h4b;
        g.use_direct_moe_ag = use_direct_moe_ag;
        g.use_w2_p13e       = use_w2_p13e;
        g.w2_dmr_enabled    = comm_.w2_direct_mr_enabled && ds41::prefill_p16b::env_w2_direct_mr_tx();
        g.cqsp64_phys_cache = env_cqsp64_phys_cache();
        g.wob_p2_mode       = env_prefill_wob_persist2cta_mode();
    }

    auto use_p13d_gemm = [&](int m_cur, int m_full) noexcept -> bool {
        if (!p13d_on) return false;
        if (env_batch_invariant_exact() > 0 && m_full <= 1024) return false;
        return (m_cur > 128);
    };

    auto launch_shared_w1w3 = [&](const LayerWeights& lw, const uint8_t* x_fp8, const uint8_t* x_sc,
                                  uint8_t* out_fp8, uint8_t* out_sc, int m_cur,
                                  int a_row_stride = 0, int a_sc_row_stride = 0) {
        const int I_sh = lw.shared_w1.rows;
        const bool p13d_sh_ok =
            p13d_on && (m_cur > 128) &&
            (env_batch_invariant_exact() == 0 || m_cur > 1024) &&
            ((H & 63) == 0) && ((I_sh & 63) == 0) &&
            (((reinterpret_cast<uintptr_t>(x_sc) | reinterpret_cast<uintptr_t>(lw.shared_w1.scale) |
               reinterpret_cast<uintptr_t>(lw.shared_w3.scale)) & 1u) == 0u);
        if (p13d_sh_ok) {
            ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
                x_fp8, x_sc,
                lw.shared_w1.weight, lw.shared_w1.scale,
                lw.shared_w3.weight, lw.shared_w3.scale,
                out_fp8, out_sc, m_cur, I_sh, H, stream_,
                /*allow_tma=*/true, a_row_stride, a_sc_row_stride);
        } else if (m_cur >= 129 && env_prefill_opt_enabled() && ((H & 127) == 0) &&
                   (a_row_stride == 0) && (a_sc_row_stride == 0) &&
                   ((reinterpret_cast<uintptr_t>(x_sc) & 3u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(lw.shared_w1.scale) & 3u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(lw.shared_w3.scale) & 3u) == 0u)) {
            dim3 sgrid((I_sh + 63) / 64, (m_cur + 63) / 64);
            rt_prefill_shared_w1w3_64x64_k128_kernel<<<sgrid, 256, 0, stream_>>>(
                x_fp8, x_sc, lw.shared_w1.weight, lw.shared_w1.scale,
                lw.shared_w3.weight, lw.shared_w3.scale, out_fp8, out_sc, m_cur, I_sh, H);
        } else {
            dim3 sgrid((I_sh + 63) / 64, (m_cur + 127) / 128);
            rt_shared_w1w3_swiglu_quant_kernel<<<sgrid, 256, 0, stream_>>>(
                x_fp8, x_sc, lw.shared_w1.weight, lw.shared_w1.scale,
                lw.shared_w3.weight, lw.shared_w3.scale, out_fp8, out_sc, m_cur, I_sh, H);
        }
    };

    // Pass 21B: Once-per-layer L2-hot pre-split hc_fn cache + dead d_q_local_ L2 x_scratch helper!
    const bool p21b_mhc_on = use_mhc_p13e && ds41::prefill_p21b::env_prefill_mhc_p21b() && (H == kHiddenSize);
    const size_t p21b_q_local_bytes =
        static_cast<size_t>(cfg_.max_batch_tokens) * H_local * kHeadDim * sizeof(__nv_bfloat16);
    const void* p21b_hilo_cached_src = nullptr;
    auto get_p21b_hilo = [&](const auto& hc_fn, const __nv_bfloat16* pre_hilo) -> const uint4* {
        if (!p21b_mhc_on) return nullptr;
        if (!mhc_onthefly_fp32_ && pre_hilo != nullptr) {
            return reinterpret_cast<const uint4*>(pre_hilo);
        }
        if (mhc_onthefly_fp32_ && d_hc_fn_hilo_scratch_ != nullptr &&
            hc_fn.valid() && hc_fn.dtype == ds41::pack::DTYPE_F32) {
            if (p21b_hilo_cached_src != hc_fn.data) {
                rt_mhc_presplit_hc_fn_f32_p21b_kernel<<<H / 64, 256, 0, stream_>>>(
                    static_cast<const float*>(hc_fn.data),
                    reinterpret_cast<uint4*>(d_hc_fn_hilo_scratch_), H);
                p21b_hilo_cached_src = hc_fn.data;
            }
            return reinterpret_cast<const uint4*>(d_hc_fn_hilo_scratch_);
        }
        return nullptr;
    };
    auto get_p21b_x_scratch = [&](int grid, bool q_local_dead) -> __nv_bfloat16* {
        if (!q_local_dead || d_q_local_ == nullptr) return nullptr;
        if (p21b_q_local_bytes < ds41::prefill_p21b::mhc_p21b_x_scratch_bytes(grid, H)) return nullptr;
        return d_q_local_;
    };

    auto launch_shared_w2_band = [&](const LayerWeights& lw, const uint8_t* sh_fp8, const uint8_t* sh_sc,
                                     float* dst_f32, int m_cur, int n_cols, int w_row_off, int c_stride) -> bool {
        const int I_sh = lw.shared_w1.rows;
        return check_cuda(launch_linear_fp8_prequant(
                              sh_fp8, sh_sc, lw.shared_w2, dst_f32, false,
                              m_cur, n_cols, I_sh, w_row_off, 0, stream_,
                              1, 0, 0, c_stride, 0, 0, nullptr, nullptr, /*c_evict_last=*/true, false),
                          "pp shared_w2_band", err_out);
    };

    // Pass 16B: Track whether Mode 1 previous layer needs BF16 band stitching (0 when Direct-MR wrote directly to sub_out_bf16!).
    int m1_prev_stitch_bands = 0;

    // GLP `hc_fold_pre_engram` in ping-pong. Both hooks are per-row projections of rows this rank
    // already holds for the microbatch, launched on stream_ between kernels that are already
    // ordered there: no communication, no event, no change to the A/B DAG.
    //   Site A: 4-stream fold of direction L-1 on entry to layer L (before Engram / pre-mix).
    //   Site B: direction L on the BF16 o_proj output, before the Attention mHC post-update.
    auto glp_fold_rows = [&](const MbView& mb, int dir_layer) -> bool {
        return mb.m_sp <= 0 || check_cuda(
            ds41::cuda::launch_ds41_glp_project_mhc4_mean_bf16(
                mb.h4_a, glp_layer_dir(dir_layer), mb.m_sp, H, glp_alpha_, stream_), "pp glp_hc_fold", err_out);
    };
    auto glp_oproj_rows = [&](const MbView& mb, int L) -> bool {
        if (mb.m_sp <= 0 || !glp_hc_fold_layer_active(L)) return true;
        return check_cuda(
            ds41::cuda::launch_ds41_glp_project_rows_bf16(
                mb.sub_out_bf16, glp_layer_dir(L), mb.m_sp, H, glp_alpha_, stream_), "pp glp_oproj", err_out);
    };
    // skip_h4b FFN post-update of layer `dir_layer` + its GLP fold in one pass over the rows.
    auto glp_post_fold_skip_h4b = [&](const MbView& mb, int dir_layer, const __nv_bfloat16* ffn_sub_src, int band_cols) -> bool {
        if (mb.m_sp <= 0) return true;
        rt_glp_pp_post_update_fold_kernel<<<mb.m_sp, 256, 0, stream_>>>(
            mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb, ffn_sub_src, mb.ffn_post, mb.ffn_comb,
            glp_layer_dir(dir_layer), glp_alpha_, mb.m_sp, band_cols, mb.m_sp_stride);
        return check_cuda(cudaGetLastError(), "pp glp_post_fold", err_out);
    };

    // Helper: Finish previous layer FFN post-mHC (fused with layer L attn pre-mHC when not Engram!),
    //         OR run layer L attn pre-mHC standalone!
    auto run_mb_prev_ffn_post_and_attn_pre = [&](const MbView& mb, int L, bool has_prev, bool prev_already_closed,
                                                 bool next_is_engram) -> bool {
        const LayerWeights& lw = weights_->layer(L);
        uint8_t* fp8_sp = mb.act_fp8 + mb.ro_local * H;
        uint8_t* sc_sp  = mb.act_sc + mb.ro_local * (H / 32);
        // A GLP fold between the FFN post-update and the Attention pre-mix splits the fused boundary
        // the same way Engram does; without Engram the standalone pre-mix below then runs directly.
        // Layer 19 -> 20 is also the canonical CED exit boundary, so keep it unfused when non-CED
        // ping-pong (e.g. prompt_logprobs) continues past layer 19 to preserve 0-ULP parity.
        const bool glp_fold_prev = has_prev && glp_hc_fold_layer_active(L - 1);
        const bool split_boundary = next_is_engram || glp_fold_prev || (scoring_forward && has_prev && L == 20);

        if (has_prev && !prev_already_closed) {
            // Only weights may cross the W2 tail. A and B reuse this stream-local
            // split through get_p21b_hilo. Hidden state still waits on its own RS.
            if (p39e_overlap && mb.idx == 0 && use_skip_h4b && !next_is_engram)
                (void)get_p21b_hilo(lw.hc_attn_fn, d_hc_attn_hilo_[L]);
            {
                ds41::pp_prof::ScopeGuard sg_w(pp_prof, L, ds41::pp_prof::Stage::kWaitPrevW2, stream_);
                if (!check_cuda(cudaStreamWaitEvent(stream_, mb.ev_w2_rs, 0), "pp wait prev w2_rs", err_out)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    return false;
                }
            }
            ds41::pp_prof::ScopeGuard sg_mhc(pp_prof, L, ds41::pp_prof::Stage::kMhcPre, stream_);
            const bool m1_has_bands = needs_band_stitch && (m1_prev_stitch_bands > 0);
            // Pass 18A: skip_h4b kernels natively accept `ffn_band_row_stride = mb.m_sp_stride` so they
            // ALWAYS fuse Mode-1 banded reads without overwriting `mb.sub_out_bf16` (saved attn_sub_bf16)!
            const bool fuse_m1_stitch =
                m1_has_bands && (use_skip_h4b || ((mb.m_sp == mb.m_sp_stride) && (split_boundary || use_mhc_p13e)));
            if (m1_has_bands && !fuse_m1_stitch) {
                // Mode 1 fallback: Stitch m1_prev_stitch_bands bands into mb.sub_out_bf16 (MUST use m_sp_stride!)
                rt_sp_stitch_nbands_bf16_kernel<<<dim3((H / 8 + 255) / 256, mb.m_sp_stride), 256, 0, stream_>>>(
                    mb.ffn_sub_out_bf16, mb.sub_out_bf16, mb.m_sp_stride, H / m1_prev_stitch_bands, m1_prev_stitch_bands);
            }
            if (mb.m_sp <= 0) return true;
            const __nv_bfloat16* ffn_sub_src = (fuse_m1_stitch || use_skip_h4b) ? mb.ffn_sub_out_bf16 : mb.sub_out_bf16;
            const int ffn_band_cols = fuse_m1_stitch ? (H / m1_prev_stitch_bands) : 0;
            if (!split_boundary) {
                const int need_x_norm = (is_kv_source_layer(L) || is_index_source_layer(L)) ? 1 : 0;
                const void* attn_w_ptr = mhc_onthefly_fp32_ ? lw.hc_attn_fn.data : static_cast<const void*>(d_hc_attn_hilo_[L]);
                if (use_skip_h4b) {
                    const int g = ds41_mhc_p13e_grid(mb.m_sp, sm_count, need_x_norm);
                    const uint4* p21b_hilo = get_p21b_hilo(lw.hc_attn_fn, d_hc_attn_hilo_[L]);
                    if (ds41::prefill_p21b::should_use_mhc_p21b(
                            p21b_mhc_on, mb.m_sp, H, p21b_hilo != nullptr,
                            lw.attn_norm.dtype == ds41::pack::DTYPE_BF16)) {
                        launch_mhc_p21b<1>(g, stream_,
                            mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                            ffn_sub_src, mb.ffn_post, mb.ffn_comb,
                            mb.pm_a, p21b_hilo,
                            lw.hc_attn_scale.data, lw.hc_attn_scale.dtype,
                            lw.hc_attn_base.data, lw.hc_attn_base.dtype,
                            static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                            nullptr, mb.pm_b, mb.post, mb.comb,
                            get_p21b_x_scratch(g, /*q_local_dead=*/true),
                            mb.x_norm_sp, fp8_sp, sc_sp, nullptr,
                            mb.m_sp, H, kRmsNormEps, need_x_norm, /*x_norm_evict_last=*/false,
                            ffn_band_cols, mb.m_sp_stride);
                        return true;
                    }
                    if (mhc_onthefly_fp32_) {
                        rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel<true><<<g, 128, 0, stream_>>>(
                            mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                            ffn_sub_src, mb.ffn_post, mb.ffn_comb,
                            mb.pm_a, attn_w_ptr,
                            static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                            mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                            mb.m_sp, H, kRmsNormEps, need_x_norm, ffn_band_cols, mb.m_sp_stride);
                    } else {
                        rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel<false><<<g, 128, 0, stream_>>>(
                            mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                            ffn_sub_src, mb.ffn_post, mb.ffn_comb,
                            mb.pm_a, attn_w_ptr,
                            static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                            mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                            mb.m_sp, H, kRmsNormEps, need_x_norm, ffn_band_cols, mb.m_sp_stride);
                    }
                } else if (env_prefill_mhc_p13e()) {
                    if (env_prefill_mhc64() && mb.m_sp >= 1024) {
                        const int g = ds41_mhc64_grid(mb.m_sp, sm_count, need_x_norm);
                        if (mhc_onthefly_fp32_) {
                            rt_mhc_post_update_next_fused_mhc64_kernel<true, true><<<g, 256, kMhc64DynSmemBytes, stream_>>>(
                                mb.h4_b, mb.sub_out_bf16, mb.post, mb.comb,
                                mb.pm_a, attn_w_ptr,
                                static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                                mb.h4_a, mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                                mb.m_sp, H, kRmsNormEps, need_x_norm);
                        } else {
                            rt_mhc_post_update_next_fused_mhc64_kernel<true, false><<<g, 256, kMhc64DynSmemBytes, stream_>>>(
                                mb.h4_b, mb.sub_out_bf16, mb.post, mb.comb,
                                mb.pm_a, attn_w_ptr,
                                static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                                mb.h4_a, mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                                mb.m_sp, H, kRmsNormEps, need_x_norm);
                        }
                    } else {
                        const int g = ds41_mhc_p13e_grid(mb.m_sp, sm_count, need_x_norm);
                        if (mhc_onthefly_fp32_) {
                            rt_mhc_post_update_next_fused_p13e_kernel<true, true><<<g, 128, 0, stream_>>>(
                                mb.h4_b, ffn_sub_src, mb.post, mb.comb,
                                mb.pm_a, attn_w_ptr,
                                static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                                mb.h4_a, mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                                mb.m_sp, H, kRmsNormEps, need_x_norm, ffn_band_cols);
                        } else {
                            rt_mhc_post_update_next_fused_p13e_kernel<true, false><<<g, 128, 0, stream_>>>(
                                mb.h4_b, ffn_sub_src, mb.post, mb.comb,
                                mb.pm_a, attn_w_ptr,
                                static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                                mb.h4_a, mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                                mb.m_sp, H, kRmsNormEps, need_x_norm, ffn_band_cols);
                        }
                    }
                } else {
                    if (mhc_onthefly_fp32_) {
                        rt_mhc_post_update_next_fused_hilo_kernel<true, true><<<(mb.m_sp + 15) / 16, 128, 0, stream_>>>(
                            mb.h4_b, mb.sub_out_bf16, mb.post, mb.comb,
                            mb.pm_a, attn_w_ptr,
                            static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                            mb.h4_a, mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                            mb.m_sp, H, kRmsNormEps, need_x_norm);
                    } else {
                        rt_mhc_post_update_next_fused_hilo_kernel<true, false><<<(mb.m_sp + 15) / 16, 128, 0, stream_>>>(
                            mb.h4_b, mb.sub_out_bf16, mb.post, mb.comb,
                            mb.pm_a, attn_w_ptr,
                            static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                            mb.h4_a, mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                            mb.m_sp, H, kRmsNormEps, need_x_norm);
                    }
                }
                rt_mhc_split_sinkhorn_kernel<<<mb.m_sp, 16, 0, stream_>>>(
                    mb.mix, lw.hc_attn_scale.data, lw.hc_attn_scale.dtype,
                    lw.hc_attn_base.data, lw.hc_attn_base.dtype,
                    mb.pm_b, mb.post, mb.comb, mb.m_sp);
                return true;
            }
            // Previous FFN post-update only (Engram and/or the GLP fold run before Attn pre-mHC)
            if (glp_fold_prev && use_skip_h4b) {
                if (!glp_post_fold_skip_h4b(mb, L - 1, ffn_sub_src, ffn_band_cols)) return false;
            } else if (use_skip_h4b) {
                rt_mhc_post_update_skip_h4b_kernel<<<dim3((H / 8 + 255) / 256, mb.m_sp), 256, 0, stream_>>>(
                    mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                    ffn_sub_src, mb.ffn_post, mb.ffn_comb, mb.m_sp, H, ffn_band_cols, mb.m_sp_stride);
            } else {
                rt_mhc_post_update_kernel<true><<<dim3((H / 8 + 255) / 256, mb.m_sp), 256, 0, stream_>>>(
                    mb.h4_b, ffn_sub_src, mb.post, mb.comb, mb.h4_a, mb.m_sp, H, ffn_band_cols);
                if (glp_fold_prev && !glp_fold_rows(mb, L - 1)) return false;
            }
            if (next_is_engram) return true;
        }
        // Standalone layer L Attn pre-mHC (first layer or right after Engram)
        if (mb.m_sp <= 0) return true;
        ds41::pp_prof::ScopeGuard sg_mhc(pp_prof, L, ds41::pp_prof::Stage::kMhcPre, stream_);
        const int need_x_norm = (is_kv_source_layer(L) || is_index_source_layer(L)) ? 1 : 0;
        const uint4* p21b_hilo_st = get_p21b_hilo(lw.hc_attn_fn, d_hc_attn_hilo_[L]);
        if (ds41::prefill_p21b::should_use_mhc_p21b(
                p21b_mhc_on, mb.m_sp, H, p21b_hilo_st != nullptr,
                lw.attn_norm.dtype == ds41::pack::DTYPE_BF16)) {
            const int g = ds41_mhc_p13e_grid(mb.m_sp, sm_count, need_x_norm);
            launch_mhc_p21b<2>(g, stream_,
                mb.h4_a, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                mb.pm_a, p21b_hilo_st,
                lw.hc_attn_scale.data, lw.hc_attn_scale.dtype,
                lw.hc_attn_base.data, lw.hc_attn_base.dtype,
                static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                nullptr, mb.pm_b, mb.post, mb.comb,
                get_p21b_x_scratch(g, /*q_local_dead=*/true),
                mb.x_norm_sp, fp8_sp, sc_sp, nullptr,
                mb.m_sp, H, kRmsNormEps, need_x_norm, /*x_norm_evict_last=*/false, 0, 0);
            return true;
        }
        if (mhc_onthefly_fp32_) {
            rt_mhc_project_and_pre_mix_fused_hilo_kernel<true><<<(mb.m_sp + 15) / 16, 128, 0, stream_>>>(
                mb.h4_a, mb.pm_a, lw.hc_attn_fn.data,
                static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                mb.mix, mb.x_norm_sp, fp8_sp, sc_sp, mb.m_sp, H, kRmsNormEps, need_x_norm);
        } else {
            rt_mhc_project_and_pre_mix_fused_hilo_kernel<false><<<(mb.m_sp + 15) / 16, 128, 0, stream_>>>(
                mb.h4_a, mb.pm_a, d_hc_attn_hilo_[L],
                static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                mb.mix, mb.x_norm_sp, fp8_sp, sc_sp, mb.m_sp, H, kRmsNormEps, need_x_norm);
        }
        rt_mhc_split_sinkhorn_kernel<<<mb.m_sp, 16, 0, stream_>>>(
            mb.mix, lw.hc_attn_scale.data, lw.hc_attn_scale.dtype,
            lw.hc_attn_base.data, lw.hc_attn_base.dtype,
            mb.pm_b, mb.post, mb.comb, mb.m_sp);
        return true;
    };

    // Persistent projections (DS41_PREFILL_DENSE_PERSIST). stream_ runs one of them at a time, so they
    // share one counter buffer.
    namespace dense_p = ds41::prefill_dense_p;
    const dense_p::Ctx dense = dense_p::make_ctx(d_pp_dense_ctr_, sm_count_, W);
    std::array<bool, 2> rope_pending{};   // 16-head path, per half: q left wq_b without its RoPE

    // Helper: QKV local projections + norms + pack into dedicated qkv_ag_buf (does NOT launch AG!)
    auto run_mb_qkv_pack = [&](const MbView& mb, int L) -> bool {
        if (mb.m_sp <= 0) return true;
        ds41::pp_prof::ScopeGuard sg_qkv(pp_prof, L, ds41::pp_prof::Stage::kQkvPack, stream_);
        const LayerWeights& lw = weights_->layer(L);
        const int ratio = compress_ratio_for_layer(L);
        const float* freqs32 = d_rope_freqs_ + ((ratio > 0) ? 32 : 0);
        uint8_t* fp8_sp = mb.act_fp8 + mb.ro_local * H;
        uint8_t* sc_sp  = mb.act_sc + mb.ro_local * (H / 32);
        __nv_bfloat16* kv_sp = mb.kv_win_cur + mb.ro_local * kHeadDim;
        const bool p13d_qkv_ok =
            use_p13d_gemm(mb.m_sp, mb.m) && (mb.m_sp > 0) &&
            ((kQLoraRank & 127) == 0) && ((kHeadDim & 127) == 0) && ((H & 63) == 0) &&
            (lw.wq_a.cols == H) && (lw.wkv.cols == H) &&
            (((reinterpret_cast<uintptr_t>(lw.wq_a.weight) | reinterpret_cast<uintptr_t>(lw.wkv.weight)) & 15u) == 0u) &&
            (((reinterpret_cast<uintptr_t>(sc_sp) | reinterpret_cast<uintptr_t>(lw.wq_a.scale) |
               reinterpret_cast<uintptr_t>(lw.wkv.scale)) & 1u) == 0u);
        if (p13d_qkv_ok &&
            dense_p::try_wq_a_wkv(
                dense, fp8_sp, sc_sp, lw.wq_a.weight, lw.wq_a.scale, mb.qr_sp, kQLoraRank,
                lw.wkv.weight, lw.wkv.scale, kv_sp, kHeadDim, mb.m_sp, H, stream_)) {
        } else if (p13d_qkv_ok) {
            if (!check_cuda(ds41::prefill_attn_opt::launch_prefill_wq_a_wkv_fused(
                    fp8_sp, sc_sp,
                    lw.wq_a.weight, lw.wq_a.scale, mb.qr_sp, kQLoraRank,
                    lw.wkv.weight, lw.wkv.scale, kv_sp, kHeadDim,
                    mb.m_sp, H, stream_), "pp launch_prefill_wq_a_wkv_fused", err_out)) return false;
        } else {
            if (!check_cuda(launch_linear_fp8_prequant(fp8_sp, sc_sp, lw.wq_a, mb.qr_sp, true,
                                                       mb.m_sp, kQLoraRank, H, 0, 0, stream_),
                            "pp wq_a", err_out)) return false;
            if (!check_cuda(launch_linear_fp8_prequant(fp8_sp, sc_sp, lw.wkv, kv_sp, true,
                                                       mb.m_sp, kHeadDim, H, 0, 0, stream_),
                            "pp wkv", err_out)) return false;
        }
        uint8_t* qr_fp8_sp = mb.act_fp8 + mb.ro_local * kQLoraRank;
        uint8_t* qr_sc_sp  = mb.act_sc + mb.ro_local * (kQLoraRank / 32);
        if (dense_p::norms_ok(dense, mb.m_sp, {mb.qr_sp, lw.q_norm.data})) {
            dense_p::launch_q_norm(mb.qr_sp, lw.q_norm.data, lw.q_norm.dtype, qr_fp8_sp, qr_sc_sp, mb.m_sp, kRmsNormEps, stream_);
        } else {
            rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<false><<<mb.m_sp, 256, 0, stream_>>>(
                mb.qr_sp, lw.q_norm.data, lw.q_norm.dtype, qr_fp8_sp, qr_sc_sp, mb.m_sp, kQLoraRank, kRmsNormEps);
        }
        if (!check_cuda(cudaPeekAtLastError(), "pp q_norm_quant", err_out)) return false;
        const size_t qkv_q_bytes = static_cast<size_t>(mb.m_sp_stride) * ds41::prefill_p15k::kSpQkvAgMxfp8RowBytes;
        uint8_t* packed_q = mb.qkv_ag_buf + static_cast<size_t>(R) * qkv_q_bytes;
        if (!check_cuda(ds41::prefill_p15k::launch_p15k_kv_win_norm_rope_qkv_ag_pack(
                kv_sp, lw.kv_norm.data, lw.kv_norm.dtype, d_positions_ + mb.ro_global, freqs32,
                qr_fp8_sp, qr_sc_sp, packed_q, mb.m_sp, kRmsNormEps, stream_),
                "pp launch_p15k_kv_win_norm_rope_qkv_ag_pack", err_out)) return false;
        return true;
    };

    // Helper: Unpack qkv_ag + wq_b+RoPE into d_q_local_
    auto run_mb_unpack_qkv_wqb = [&](const MbView& mb, int L) -> bool {
        const LayerWeights& lw = weights_->layer(L);
        const int ratio = compress_ratio_for_layer(L);
        const float* freqs32 = d_rope_freqs_ + ((ratio > 0) ? 32 : 0);
        if (!check_cuda(ds41::prefill_p15k::launch_p15k_sp_unpack_qkv_ag_mxfp8(
                mb.qkv_ag_buf, mb.act_fp8, mb.act_sc, mb.kv_win_cur, mb.m, mb.m_sp_stride, R, stream_),
                "pp launch_p15k_sp_unpack_qkv_ag_mxfp8", err_out)) return false;

        const int wqb_row_off = tp_shard.wq_b_off(lw.attn_sharded_in_pack);
        const bool p13d_wqb_ok =
            use_p13d_gemm(mb.m, mb.m) &&
            (((H_local * kHeadDim) & 127) == 0) && ((kQLoraRank & 63) == 0) && (kHeadDim == 512) &&
            (lw.wq_b.cols == kQLoraRank) && ((wqb_row_off & 31) == 0) &&
            ((reinterpret_cast<uintptr_t>(lw.wq_b.weight) & 15u) == 0u) &&
            (((reinterpret_cast<uintptr_t>(mb.act_sc) | reinterpret_cast<uintptr_t>(lw.wq_b.scale)) & 1u) == 0u);
        rope_pending[mb.idx] = p13d_wqb_ok &&
            dense_p::try_wq_b_no_rope(dense, mb.act_fp8, mb.act_sc, lw.wq_b.weight, lw.wq_b.scale, d_q_local_,
                                      mb.m, H_local * kHeadDim, kQLoraRank, wqb_row_off, stream_);
        if (rope_pending[mb.idx]) {
        } else if (p13d_wqb_ok) {
            if (!check_cuda(ds41::prefill_attn_opt::launch_prefill_wq_b_rope_fused(
                    mb.act_fp8, mb.act_sc, lw.wq_b.weight, lw.wq_b.scale, d_q_local_,
                    d_positions_ + mb.off, freqs32, mb.m, H_local * kHeadDim, kQLoraRank, wqb_row_off, stream_),
                    "pp launch_prefill_wq_b_rope_fused", err_out)) return false;
        } else {
            if (!check_cuda(launch_linear_fp8_prequant(mb.act_fp8, mb.act_sc, lw.wq_b, d_q_local_, true,
                                                       mb.m, H_local * kHeadDim, kQLoraRank, wqb_row_off, 0, stream_),
                            "pp wq_b", err_out)) return false;
            if (mb.m >= 129 && env_prefill_opt_enabled()) {
                rt_prefill_rope_tail64_bf16_kernel<<<(mb.m + 7) / 8, dim3(32, 8), 0, stream_>>>(
                    d_q_local_, d_positions_ + mb.off, freqs32, mb.m, H_local, kHeadDim, false);
            } else {
                const int h_per_cta = std::min(8, H_local);
                rt_rope_tail64_bf16_kernel<<<dim3((H_local + h_per_cta - 1) / h_per_cta, mb.m), dim3(32, h_per_cta), 0, stream_>>>(
                    d_q_local_, d_positions_ + mb.off, freqs32, mb.m, H_local, kHeadDim, false);
            }
            if (!check_cuda(cudaPeekAtLastError(), "pp wq_b rope", err_out)) return false;
        }
        return true;
    };

    const bool fuse_index_scale = !is_mode2 && env_flag_with_alias("DS41_PP_P41H_INDEX_SCALE", nullptr, false);
    auto project_index_weights = [&](const MbView& mb, const LayerWeights& lw) -> bool {
        const auto& w = lw.idx_weights_proj;
        // Same M32/N32 ascending-K kernel as launch_linear_dense for N < 64.
        static_assert(kIndexHeads == 32 && kHiddenSize % 32 == 0);
        if (fuse_index_scale && mb.m_sp > 128 && w.dtype == ds41::pack::DTYPE_BF16 &&
            (reinterpret_cast<uintptr_t>(w.data) & 15u) == 0u) {
            rt_linear_bf16_mma_large_kernel<false, 3, 32, 32, 2, 4>
                <<<dim3(1, (mb.m_sp + 31) / 32), 256, 0, stream_>>>(
                    mb.x_norm_sp, static_cast<const __nv_bfloat16*>(w.data), d_iw_,
                    mb.m_sp, kIndexHeads, H, 1.0f, nullptr);
            return check_cuda(cudaPeekAtLastError(), "pp index weights fused", err_out);
        } else {
            if (!check_cuda(launch_linear_dense<false, 0>(mb.x_norm_sp, w.data, w.dtype, d_iw_,
                                mb.m_sp, kIndexHeads, H, 1.0f, nullptr, stream_),
                            "pp index weights dense", err_out)) {
                return false;
            }
            ds41::longctx::launch_scale_index_weights(d_iw_, mb.m_sp, stream_);
            return check_cuda(cudaPeekAtLastError(), "pp scale index weights", err_out);
        }
    };

    // Both ping-pong schedules preserve the same padded block-SP ownership.
    auto run_mb_indexer = [&](const MbView& mb, int L, int src_idx, int ratio,
                              int max_c_len, int max_ctx, bool use_longctx) {
        if (mb.m_sp <= 0) return;
        auto* top = mb.topk + mb.ro_local * kIndexTopK;
        auto* count = mb.topk_n + mb.ro_local;
        auto* blocks = mb.cblk + mb.ro_local * kCandidateTopKBlocks;
        auto* counts = mb.ccnt + mb.ro_local;
        auto* slots = d_slot_ids_ + mb.ro_global;
        auto* pos = d_positions_ + mb.ro_global;
        const bool restricted = L > kCandidateSourceLayer && max_c_len > ds41::longctx::cand::max_keys;
        if (L == kCandidateSourceLayer || (use_longctx && !restricted)) {
            launch_prefill_mxf4_full_indexer(
                use_longctx ? d_iq_packed_ : nullptr, d_iw_, slots, pos, top, count, blocks, counts,
                mb.m_sp, slot_ids[mb.off], max_c_len, max_ctx, L, src_idx, ratio, stream_);
        } else if (use_longctx) {
            ds41::longctx::launch_cand_indexer_mxf4(
                d_iq_packed_, d_iw_, slots, pos, kv_pool_.d_page_tables(), kv_pool_.d_idx_k_packed_pool(),
                blocks, counts, nullptr, d_idx_split_idx_, nullptr, d_idx_split_idx_ + ds41::longctx::cand::plane_words,
                top, count, mb.m_sp, src_idx, ratio, kv_pool_.max_pages_per_slot(), stream_);
        } else if (restricted) {
            rt_csa2_indexer_tc_kernel<<<dim3(1, mb.m_sp), 256, 40960, stream_>>>(
                d_iq_, d_iw_, slots, pos, kv_pool_.d_page_tables(), kv_pool_.d_idx_k_pool(),
                kv_pool_.d_idx_k_packed_pool(), top, count, blocks, counts,
                d_idx_split_val_, d_idx_split_idx_, d_idx_split_cnt_,
                mb.m_sp, L, src_idx, ratio, kv_pool_.max_pages_per_slot(), 1);
        } else {
            rt_csa2_indexer_q4_tc_kernel<<<(mb.m_sp + 3) / 4, 256, 49664, stream_>>>(
                d_iq_, d_iw_, slots, pos, kv_pool_.d_page_tables(), kv_pool_.d_idx_k_pool(),
                kv_pool_.d_idx_k_packed_pool(), top, count, blocks, counts,
                mb.m_sp, L, src_idx, ratio, kv_pool_.max_pages_per_slot());
        }
    };
    auto gather_mb_candidates = [&](const MbView& mb, int L, int max_c_len) {
        if (L != kCandidateSourceLayer || max_c_len < ds41::longctx::cand::max_keys) return true;
        const size_t bytes = static_cast<size_t>(mb.m_sp_stride) * sizeof(int32_t);
        return run_sp_allgather_bytes(mb.cblk + mb.ro_local * kCandidateTopKBlocks, mb.cblk,
                                      bytes * kCandidateTopKBlocks, stream_, err_out) &&
               run_sp_allgather_bytes(mb.ccnt + mb.ro_local, mb.ccnt, bytes, stream_, err_out);
    };

    // Helper: KV-source write + Indexer + FlashAttn + win_ring_commit + wo_a + pack_wo_a2a
    auto run_mb_kv_idx_flash_woa = [&](const MbView& mb, int L) -> bool {
        const LayerWeights& lw = weights_->layer(L);
        const int ratio = compress_ratio_for_layer(L);
        const int src_idx = kv_source_index_for_layer(L);
        const float* freqs32 = d_rope_freqs_ + ((ratio > 0) ? 32 : 0);

        if (ratio > 0 && src_idx >= 0) {
            if (is_kv_source_layer(L)) {
                int32_t* saved_slots = d_slot_ids_;
                int32_t* saved_pos   = d_positions_;
                d_slot_ids_  = saved_slots + mb.off;
                d_positions_ = saved_pos + mb.off;
                const bool kv_ok = run_kv_source_write(
                    L, slot_ids + mb.off, positions + mb.off, mb.m, mb.x_norm_full, err_out,
                    /*sp_active=*/true, /*comm_s=*/comm_stream_);
                d_slot_ids_  = saved_slots;
                d_positions_ = saved_pos;
                if (!kv_ok) return false;
            }
            if (is_index_source_layer(L)) {
                const int max_pos_idx = mb.max_position;
                const int max_c_len = (max_pos_idx + 1) / ratio;
                if (max_c_len <= kIndexTopK) {
                    rt_csa2_indexer_fast_small_ctx_kernel<<<mb.m, 256, 0, stream_>>>(
                        d_positions_ + mb.off, mb.topk, mb.topk_n, mb.ccnt, mb.m, L, ratio);
                } else {
                    const bool use_longctx = env_longctx_opt() && (kv_pool_.d_idx_k_packed_pool() != nullptr) && (d_iq_packed_ != nullptr);
                    const uint8_t* qr_fp8_sp = mb.act_fp8 + mb.ro_local * kQLoraRank;
                    const uint8_t* qr_sc_sp  = mb.act_sc + mb.ro_local * (kQLoraRank / 32);
                    if (mb.m_sp > 0) {
                        if (!check_cuda(launch_linear_fp8_prequant(qr_fp8_sp, qr_sc_sp, lw.idx_wq_b, d_iq_, true,
                                                                   mb.m_sp, kIndexHeads * kIndexHeadDim, kQLoraRank, 0, 0, stream_),
                                        "pp idx_wq_b", err_out)) {
                            return false;
                        }
                        if (mb.m_sp >= 129 && env_prefill_opt_enabled()) {
                            rt_prefill_rope_tail64_bf16_kernel<<<(mb.m_sp + 7) / 8, dim3(32, 8), 0, stream_>>>(
                                d_iq_, d_positions_ + mb.ro_global, freqs32, mb.m_sp, kIndexHeads, kIndexHeadDim, false);
                        } else {
                            rt_rope_tail64_bf16_kernel<<<dim3(kIndexHeads, mb.m_sp), 32, 0, stream_>>>(
                                d_iq_, d_positions_ + mb.ro_global, freqs32, mb.m_sp, kIndexHeads, kIndexHeadDim, false);
                        }
                        if (use_longctx) {
                            ds41::longctx::lctx_pack_iq_bf16_to_mxf4_kernel<<<mb.m_sp, 128, 0, stream_>>>(
                                d_iq_, d_iq_packed_, nullptr, mb.m_sp);
                        } else {
                            const int iq_blks = mb.m_sp * kIndexHeads * (kIndexHeadDim / 32);
                            rt_fp4_quant_dequant_ue8m0_inplace_kernel<<<(iq_blks + 3) / 4, 128, 0, stream_>>>(
                                d_iq_, mb.m_sp * kIndexHeads, kIndexHeadDim);
                        }

                        if (!project_index_weights(mb, lw)) return false;
                    }

                    const bool pp_strided_idx =
                        ds41::csa2_prune::should_use_strided_enc_indexer(
                            env_strided_enc_indexer_mode(),
                            comm_.ring_direct_a2a_active,
                            /*is_pingpong=*/true,
                            /*is_cqsp_local_only=*/false,
                            mb.m, max_c_len, env_strided_enc_indexer_min_clen()) &&
                        (env_batch_invariant_exact() == 0 || mb.m > 1024) &&
                        tp_policy_.prefill_indexer && tp_policy_.even_sp_a2a && use_longctx && (L < kCandidateSourceLayer) &&
                        ((mb.m & 15) == 0) && ((mb.m_sp_stride & 3) == 0) && (mb.m_sp_stride >= 4) &&
                        (static_cast<bool>(comm_.alltoall_idx_q) || static_cast<bool>(comm_.alltoall_bytes)) &&
                        (d_c4_pos_sp_ != nullptr) && (d_c4_slot_sp_ != nullptr);
                    if (pp_strided_idx) {
                        const int m_local = ds41::prefill_p15o::p15o_strided_local_count(mb.m, R, W);
                        uint8_t* const scr_base = reinterpret_cast<uint8_t*>(mb.sub_out_f32);
                        if (!run_sp_strided_idx_q_a2a(
                                d_iq_packed_, d_iw_, d_iq_packed_, d_iw_, scr_base,
                                mb.m_sp, stream_, comm_stream_, err_out)) {
                            return false;
                        }
                        ds41::prefill_p15o::launch_p15o_idx_strided_gather_meta(
                            d_positions_ + mb.off, d_slot_ids_ + mb.off, d_c4_pos_sp_, d_c4_slot_sp_, mb.m, R, W, stream_);
                        int32_t* const topk_str   = reinterpret_cast<int32_t*>(scr_base);
                        int32_t* const topk_n_str = topk_str + static_cast<size_t>(mb.m_sp) * kIndexTopK;
                        uint8_t* const post_scr   = reinterpret_cast<uint8_t*>(
                            (reinterpret_cast<uintptr_t>(topk_n_str + mb.m_sp) + 15u) & ~static_cast<uintptr_t>(15u));
                        int32_t* const cblk_sp    = mb.cblk + mb.ro_local * kCandidateTopKBlocks;
                        int32_t* const ccnt_sp    = mb.ccnt + mb.ro_local;
                        launch_prefill_mxf4_full_indexer(
                            d_iq_packed_, d_iw_, d_c4_slot_sp_, d_c4_pos_sp_,
                            topk_str, topk_n_str, cblk_sp, ccnt_sp,
                            m_local, slot_ids[mb.off], max_c_len, max_pos_idx + 1,
                            L, src_idx, ratio, stream_);
                        const size_t ag_q_bytes = static_cast<size_t>(mb.m_sp) * kP15qIdxTopkRowBytes;
                        uint8_t* const tk_ag_all  = post_scr;
                        uint8_t* const tk_ag_self = tk_ag_all + static_cast<size_t>(R) * ag_q_bytes;
                        const unsigned int pb_tk = static_cast<unsigned int>(
                            std::min<size_t>(96u, (static_cast<size_t>(m_local) * kP15qIdxTopkRowU4 + 255u) / 256u));
                        rt_p15q_idx_a2a_pack_topk_kernel<<<pb_tk, 256, 0, stream_>>>(
                            topk_str, topk_n_str, tk_ag_self, m_local);
                        if (!check_cuda(cudaPeekAtLastError(), "pp rt_p15q_idx_a2a_pack_topk_kernel", err_out)) {
                            return false;
                        }
                        if (!check_cuda(cudaEventRecord(pp_ev_kv_ready_, stream_), "pp sidx tk ready", err_out) ||
                            !check_cuda(cudaStreamWaitEvent(comm_stream_, pp_ev_kv_ready_, 0), "pp sidx tk wait", err_out)) {
                            return false;
                        }
                        if (!run_sp_allgather_bytes(tk_ag_self, tk_ag_all, ag_q_bytes, comm_stream_, err_out)) {
                            return false;
                        }
                        if (!check_cuda(cudaEventRecord(pp_ev_kv_done_, comm_stream_), "pp sidx tk done", err_out) ||
                            !check_cuda(cudaStreamWaitEvent(stream_, pp_ev_kv_done_, 0), "pp sidx tk stream wait", err_out)) {
                            return false;
                        }
                        const unsigned int ub_tk = static_cast<unsigned int>(
                            std::min<size_t>(96u, (static_cast<size_t>(mb.m) * kP15qIdxTopkRowU4 + 255u) / 256u));
                        rt_p15q_idx_ag_unperm_packed_topk_kernel<<<ub_tk, 256, 0, stream_>>>(
                            tk_ag_all, mb.topk, mb.topk_n, mb.m, mb.m_sp);
                    } else {
                    int32_t* topk_sp   = mb.topk + mb.ro_local * kIndexTopK;
                    int32_t* topk_n_sp = mb.topk_n + mb.ro_local;
                    run_mb_indexer(mb, L, src_idx, ratio, max_c_len, max_pos_idx + 1, use_longctx);
                    if (!check_cuda(cudaPeekAtLastError(), "pp run_mb_indexer", err_out)) {
                        return false;
                    }
                    if (!gather_mb_candidates(mb, L, max_c_len)) return false;
                    // Strictly serialize topk AG on comm_stream_!
                    if (!check_cuda(cudaEventRecord(pp_ev_kv_ready_, stream_), "pp idx ready", err_out) ||
                        !check_cuda(cudaStreamWaitEvent(comm_stream_, pp_ev_kv_ready_, 0), "pp idx wait", err_out)) {
                        return false;
                    }
                    if (!run_sp_allgather_bytes(topk_sp, mb.topk, static_cast<size_t>(mb.m_sp_stride) * kIndexTopK * sizeof(int32_t), comm_stream_, err_out) ||
                        !run_sp_allgather_bytes(topk_n_sp, mb.topk_n, static_cast<size_t>(mb.m_sp_stride) * sizeof(int32_t), comm_stream_, err_out)) {
                        return false;
                    }
                    if (!check_cuda(cudaEventRecord(pp_ev_kv_done_, comm_stream_), "pp idx done", err_out) ||
                        !check_cuda(cudaStreamWaitEvent(stream_, pp_ev_kv_done_, 0), "pp idx stream wait", err_out)) {
                        return false;
                    }
                    }
                }
            }
        }

        // FlashAttention (SWA-128 + CSA2 Top-512) -> mb.act_fp8 / mb.act_sc
        const int head_base = tp_shard.head_off(lw.attn_sharded_in_pack);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        // Match the unsplit forward's reduction order. A large request can
        // still have a half small enough to select decode-style split-K.
        const bool lctx_flash_binv =
            (env_batch_invariant_exact() > 0) && (M <= 1024) && env_longctx_opt() &&
            (kv_pool_.d_comp_kv_fp4_pool() != nullptr || ratio == 0);
        const bool p15k_flash = !lctx_flash_binv && p13d_on && mb.m > 128;
        const bool rope_q = rope_pending[mb.idx] && p15k_flash;
        if (rope_pending[mb.idx] && !rope_q) { // no other flash attention kernel applies it
            rt_prefill_rope_tail64_bf16_kernel<<<(mb.m + 7) / 8, dim3(32, 8), 0, stream_>>>(
                d_q_local_, d_positions_ + mb.off, freqs32, mb.m, H_local, kHeadDim, false);
        }
        if (lctx_flash_binv) {
            const int fixed_splits = (ratio > 0) ? 3 : 1;
            const int slice_cap = std::min(384, std::max(1, topk_phys_cap_));
            for (int m0 = 0; m0 < mb.m; m0 += slice_cap) {
                const int mc = std::min(slice_cap, mb.m - m0);
                ds41::longctx::launch_flash_decode_cqsp_splitk<false>(
                    d_q_local_ + static_cast<size_t>(m0) * H_local * kHeadDim,
                    mb.kv_win_cur, kv_pool_.d_win_ring(),
                    mb.win_prev ? (mb.win_prev + static_cast<size_t>(m0) * kSwaWindow) : nullptr,
                    kv_pool_.d_comp_kv_fp4_pool(), kv_pool_.d_comp_kv_pool(), kv_pool_.d_page_tables(),
                    mb.topk + static_cast<size_t>(m0) * kIndexTopK, mb.topk_n + m0,
                    nullptr, d_slot_ids_ + mb.off + m0, d_positions_ + mb.off + m0,
                    lw.attn_sink.data, lw.attn_sink.dtype, freqs32,
                    nullptr,
                    mb.act_fp8 + static_cast<size_t>(m0) * H_local * kHeadDim,
                    mb.act_sc + static_cast<size_t>(m0) * H_local * (kHeadDim / 32),
                    d_flash_split_o_, d_flash_split_ml_, attn_scale,
                    mc, H_local, head_base, L, kv_pool_.num_layers(), src_idx, ratio,
                    kv_pool_.max_pages_per_slot(), 64, fixed_splits, stream_,
                    mb.inline_p0);
            }
        } else if (p15k_flash) {
            if (!check_cuda(ds41::prefill_p15k::launch_p15k_csa2_flash_attn_opt(
                    d_q_local_, mb.kv_win_cur, kv_pool_.d_win_ring(), mb.win_prev,
                    kv_pool_.d_comp_kv_fp4_pool(), kv_pool_.d_page_tables(),
                    mb.topk, mb.topk_n, d_slot_ids_ + mb.off, d_positions_ + mb.off,
                    lw.attn_sink.data, lw.attn_sink.dtype, freqs32,
                    nullptr, mb.act_fp8, mb.act_sc, attn_scale,
                    mb.m, H_local, head_base, L, kv_pool_.num_layers(), src_idx, ratio,
                    kv_pool_.max_pages_per_slot(), stream_, mb.inline_p0, nullptr, rope_q),
                    "pp launch_p15k_csa2_flash_attn_opt", err_out)) return false;
        } else {
            rt_csa2_swa_flash_attn_cqsp_v2_kernel<16><<<dim3(H_local / 16, mb.m), 128, 50176, stream_>>>(
                d_q_local_, mb.kv_win_cur, kv_pool_.d_win_ring(), mb.win_prev,
                kv_pool_.d_comp_kv_fp4_pool(), kv_pool_.d_page_tables(),
                mb.topk, mb.topk_n, d_slot_ids_ + mb.off, d_positions_ + mb.off,
                lw.attn_sink.data, lw.attn_sink.dtype, freqs32,
                nullptr, mb.act_fp8, mb.act_sc, attn_scale,
                mb.m, H_local, head_base, L, kv_pool_.num_layers(), src_idx, ratio,
                kv_pool_.max_pages_per_slot(), mb.inline_p0);
        }

        l20_tap_window(L, slot_ids + mb.off, positions + mb.off, mb.m, nullptr, mb.kv_win_cur);
        // Commit sliding-window KV into ring buffer (MUST precede B's FlashAttn!)
        if (mb.m > kSwaWindow && env_prefill_opt_enabled()) {
            rt_prefill_kv_win_ring_commit_contig_kernel<<<dim3(1, kSwaWindow), 64, 0, stream_>>>(
                mb.kv_win_cur, d_slot_ids_ + mb.off, d_positions_ + mb.off, kv_pool_.d_win_ring(),
                mb.m, L, kv_pool_.num_layers());
        } else {
            rt_kv_win_ring_commit_kernel<<<dim3((kHeadDim + 255) / 256, mb.m), 256, 0, stream_>>>(
                mb.kv_win_cur, d_slot_ids_ + mb.off, d_positions_ + mb.off, kv_pool_.d_win_ring(),
                mb.m, L, kv_pool_.num_layers(), /*win_commit_contig=*/(mb.m > 1) ? 1 : 0);
        }

        // wo_a -> d_o_mid_local_ -> pack into dedicated mb.a2a_tx!
        const int o_flat_k = o_groups_local * 4096;
        const int group_base = tp_shard.group_off(lw.attn_sharded_in_pack);
        uint8_t* mid_fp8 = reinterpret_cast<uint8_t*>(d_o_mid_local_);
        uint8_t* mid_sc  = mid_fp8 + static_cast<size_t>(mb.m) * o_mid_local_dim;
        const bool p13d_woa_ok =
            use_p13d_gemm(mb.m, mb.m) && ((kOLoraRank & 127) == 0) && (lw.wo_a.cols == 4096) &&
            (((reinterpret_cast<uintptr_t>(mb.act_sc) | reinterpret_cast<uintptr_t>(lw.wo_a.scale)) & 1u) == 0u);
        if (p13d_woa_ok && kOLoraRank == 1024 && o_groups_local == 2 &&
            dense_p::try_wo_a_a2a(dense, mb.act_fp8, mb.act_sc, lw.wo_a.weight, lw.wo_a.scale, mb.a2a_tx,
                                  mb.m, mb.m_sp_stride, group_base * kOLoraRank, stream_)) {
        } else if (p13d_woa_ok && kOLoraRank == 1024 && o_groups_local == 2) {
            if (!check_cuda(ds41::prefill_p15k::launch_p15k_wo_a_quant_sp_a2a(
                    mb.act_fp8, mb.act_sc, lw.wo_a.weight, lw.wo_a.scale, mb.a2a_tx,
                    mb.m, mb.m_sp_stride, kOLoraRank, 4096, o_groups_local,
                    o_flat_k, 4096, group_base * kOLoraRank, kOLoraRank, stream_),
                    "pp launch_p15k_wo_a_quant_sp_a2a", err_out)) return false;
        } else {
            if (p13d_woa_ok) {
                if (!check_cuda(ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
                        mb.act_fp8, mb.act_sc, lw.wo_a.weight, lw.wo_a.scale,
                        mid_fp8, mid_sc, mb.m, kOLoraRank, 4096, o_groups_local,
                        o_flat_k, 4096, o_mid_local_dim, kOLoraRank,
                        group_base * kOLoraRank, kOLoraRank, stream_),
                        "pp launch_prefill_wo_a_quant", err_out)) return false;
            } else {
                if (!check_cuda(launch_linear_fp8_prequant(
                                    mb.act_fp8, mb.act_sc, lw.wo_a, nullptr, true,
                                    mb.m, kOLoraRank, 4096, group_base * kOLoraRank, 0, stream_,
                                    o_groups_local, o_flat_k, 4096, o_mid_local_dim, kOLoraRank, kOLoraRank,
                                    mid_fp8, mid_sc, false, false),
                                "pp wo_a", err_out)) return false;
            }
            const unsigned int pb = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(mb.m_pad) * kSpWoA2aRowU4 + 255u) / 256u));
            rt_sp_wo_a2a_pack_kernel<<<pb, 256, 0, stream_>>>(mid_fp8, mid_sc, mb.a2a_tx, mb.m, mb.m_sp_stride);
            if (!check_cuda(cudaPeekAtLastError(), "pp rt_sp_wo_a2a_pack_kernel", err_out)) return false;
        }
        return true;
    };

    // Helper: Unpack wo_a2a + 4x wo_b + reduce4 + Attn->FFN mHC + router + topk6 + pack_moe_ag
    auto run_mb_wob_mhc_router_pack = [&](const MbView& mb, int L, bool skip_act_for_zero_unpack = false) -> bool {
        if (mb.m_sp <= 0) return true;
        const LayerWeights& lw = weights_->layer(L);
        const bool wob_a2a_ok = H == 5120 && lw.wo_b.cols == 8192 &&
            ((reinterpret_cast<uintptr_t>(lw.wo_b.weight) & 15u) == 0u);
        if (wob_a2a_ok &&
            dense_p::try_wo_b_a2a(dense, mb.a2a_rx, lw.wo_b.weight, lw.wo_b.scale, mb.sub_out_bf16,
                                  mb.m_sp, mb.m_sp_stride, H, stream_)) {
        } else if (wob_a2a_ok) {
            if (!check_cuda(ds41::prefill_p15k::launch_p15k_wo_b_sp_a2a_64x128_k128(
                    mb.a2a_rx, lw.wo_b.weight, lw.wo_b.scale, mb.sub_out_bf16,
                    mb.m_sp, mb.m_sp_stride, H, stream_),
                    "pp launch_p15k_wo_b_sp_a2a_64x128_k128", err_out)) return false;
        } else {
            // Fallback: Unpack a2a_rx into a2a_tx + 4x wo_b + reduce4
            uint8_t* unp_fp8 = mb.a2a_tx;
            uint8_t* unp_sc  = unp_fp8 + static_cast<size_t>(4) * static_cast<size_t>(mb.m_sp) * 2048u;
            const unsigned int ub = static_cast<unsigned int>(
                std::min<size_t>(96u, (4u * static_cast<size_t>(mb.m_sp) * kSpWoA2aRowU4 + 255u) / 256u));
            rt_sp_wo_a2a_unpack_kernel<<<ub, 256, 0, stream_>>>(mb.a2a_rx, unp_fp8, unp_sc, mb.m_sp, mb.m_sp_stride);

            const size_t y_q_elems = static_cast<size_t>(mb.m_sp) * H;
            for (int k = 0; k < 4; ++k) {
                if (!check_cuda(launch_linear_fp8_prequant(
                                    unp_fp8 + static_cast<size_t>(k) * static_cast<size_t>(mb.m_sp) * 2048u,
                                    unp_sc + static_cast<size_t>(k) * static_cast<size_t>(mb.m_sp) * 64u,
                                    lw.wo_b, mb.sub_out_f32 + static_cast<size_t>(k) * y_q_elems, false,
                                    mb.m_sp, H, 2048, 0, k * 2048, stream_,
                                    1, 0, 0, 0, 0, 0, nullptr, nullptr, false, (mb.m_sp <= 8)),
                                "pp wo_b", err_out)) return false;
            }
            const unsigned int rb = static_cast<unsigned int>(
                std::min<size_t>(96u, ((y_q_elems >> 2) + 255u) / 256u));
            launch_sp_wob_reduce(W, rb, mb.sub_out_f32, mb.sub_out_bf16, y_q_elems, stream_);
        }

        if (!glp_oproj_rows(mb, L)) return false;

        // Attn Post-Update + FFN mHC Pre-Mix + RMSNorm + FP8 Quant (write_x_norm=1 for BF16 router)
        uint8_t* fp8_sp = mb.act_fp8 + mb.ro_local * H;
        uint8_t* sc_sp  = mb.act_sc + mb.ro_local * (H / 32);
        const size_t moe_q_bytes = static_cast<size_t>(mb.m_sp_stride) * kPpMoeAgRowBytes;
        uint8_t* packed_q = mb.moe_ag_buf + static_cast<size_t>(R) * moe_q_bytes;
        bool direct_ag_emitted = false;
        bool router_ready = false;
        bool sinkhorn_fused = false;
        const void* ffn_w_ptr = mhc_onthefly_fp32_ ? lw.hc_ffn_fn.data : static_cast<const void*>(d_hc_ffn_hilo_[L]);
        if (env_prefill_mhc_p13e()) {
            if (env_prefill_mhc64() && mb.m_sp >= 1024) {
                const int g = ds41_mhc64_grid(mb.m_sp, sm_count, /*write_x_norm=*/1);
                if (mhc_onthefly_fp32_) {
                    rt_mhc_post_update_next_fused_mhc64_kernel<true, true><<<g, 256, kMhc64DynSmemBytes, stream_>>>(
                        mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                        mb.pm_b, ffn_w_ptr,
                        static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                        mb.h4_b, mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                        mb.m_sp, H, kRmsNormEps, /*write_x_norm=*/1);
                } else {
                    rt_mhc_post_update_next_fused_mhc64_kernel<true, false><<<g, 256, kMhc64DynSmemBytes, stream_>>>(
                        mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                        mb.pm_b, ffn_w_ptr,
                        static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                        mb.h4_b, mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                        mb.m_sp, H, kRmsNormEps, /*write_x_norm=*/1);
                }
            } else {
                const int g = ds41_mhc_p13e_grid(mb.m_sp, sm_count, /*write_x_norm=*/1);
                const bool skip_act = use_direct_moe_ag && (skip_act_for_zero_unpack || ((!is_mode2) && (mb.idx == 1)));
                const uint4* p21b_hilo = get_p21b_hilo(lw.hc_ffn_fn, d_hc_ffn_hilo_[L]);
                if (ds41::prefill_p21b::should_use_mhc_p21b(
                        p21b_mhc_on, mb.m_sp, H, p21b_hilo != nullptr,
                        lw.ffn_norm.dtype == ds41::pack::DTYPE_BF16)) {
                    // Non-CQSP64 decoder layers: mbB's d_q_local_ is LIVE during mbA's mhc_router!
                    const bool q_dead = (mb.idx == 1);
                    router_ready = launch_ffn_mhc_p21b(
                        lw, g, mb.m_sp, mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                        mb.pm_b, p21b_hilo, use_skip_h4b ? nullptr : mb.h4_b, mb.pm_a,
                        use_skip_h4b ? mb.ffn_post : mb.post, use_skip_h4b ? mb.ffn_comb : mb.comb,
                        get_p21b_x_scratch(g, q_dead), mb.x_norm_sp,
                        skip_act ? nullptr : fp8_sp, skip_act ? nullptr : sc_sp,
                        use_direct_moe_ag ? packed_q : nullptr, kPpMoeAgRowBytes,
                        mb.rsqrt, d_router_raw_, stream_, M >= 4096 && mb.m > 1024);
                    sinkhorn_fused = true;
                } else if (mhc_onthefly_fp32_) {
                    rt_mhc_post_update_next_fused_p13e_kernel<true, true><<<g, 128, 0, stream_>>>(
                        mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                        mb.pm_b, ffn_w_ptr,
                        static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                        use_skip_h4b ? nullptr : mb.h4_b, mb.mix, mb.x_norm_sp,
                        skip_act ? nullptr : fp8_sp, skip_act ? nullptr : sc_sp,
                        mb.m_sp, H, kRmsNormEps, /*write_x_norm=*/1,
                        /*sub_band_cols=*/0, use_direct_moe_ag ? packed_q : nullptr, kPpMoeAgRowBytes);
                } else {
                    rt_mhc_post_update_next_fused_p13e_kernel<true, false><<<g, 128, 0, stream_>>>(
                        mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                        mb.pm_b, ffn_w_ptr,
                        static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                        use_skip_h4b ? nullptr : mb.h4_b, mb.mix, mb.x_norm_sp,
                        skip_act ? nullptr : fp8_sp, skip_act ? nullptr : sc_sp,
                        mb.m_sp, H, kRmsNormEps, /*write_x_norm=*/1,
                        /*sub_band_cols=*/0, use_direct_moe_ag ? packed_q : nullptr, kPpMoeAgRowBytes);
                }
                direct_ag_emitted = use_direct_moe_ag;
            }
        } else {
            if (mhc_onthefly_fp32_) {
                rt_mhc_post_update_next_fused_hilo_kernel<true, true><<<(mb.m_sp + 15) / 16, 128, 0, stream_>>>(
                    mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                    mb.pm_b, ffn_w_ptr,
                    static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                    mb.h4_b, mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                    mb.m_sp, H, kRmsNormEps, /*write_x_norm=*/1);
            } else {
                rt_mhc_post_update_next_fused_hilo_kernel<true, false><<<(mb.m_sp + 15) / 16, 128, 0, stream_>>>(
                    mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                    mb.pm_b, ffn_w_ptr,
                    static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                    mb.h4_b, mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                    mb.m_sp, H, kRmsNormEps, /*write_x_norm=*/1);
            }
        }
        if (!sinkhorn_fused) {
            rt_mhc_split_sinkhorn_kernel<<<mb.m_sp, 16, 0, stream_>>>(
                mb.mix, lw.hc_ffn_scale.data, lw.hc_ffn_scale.dtype,
                lw.hc_ffn_base.data, lw.hc_ffn_base.dtype,
                mb.pm_a, use_skip_h4b ? mb.ffn_post : mb.post, use_skip_h4b ? mb.ffn_comb : mb.comb, mb.m_sp);
        }

        // Router + Top-6 + Direct 48B tail (or fallback Pack MoE AG) into dedicated mb.moe_ag_buf
        const bool p13d_router_ok =
            p13d_on && (mb.m_sp > 128) &&
            (env_batch_invariant_exact() == 0 || mb.m > 1024) &&
            (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16) &&
            ((H & 63) == 0) && ((kNumRoutedExperts & 1) == 0) &&
            (((reinterpret_cast<uintptr_t>(mb.x_norm_sp) | reinterpret_cast<uintptr_t>(lw.ffn_gate_weight.data)) & 15u) == 0u);
        if (!router_ready && p13d_router_ok) {
            ds41::prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(
                mb.x_norm_sp, static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data),
                d_router_raw_, mb.m_sp, kNumRoutedExperts, H, 1.0f, nullptr, stream_);
        } else if (!router_ready) {
            if (!check_cuda(launch_linear_dense<false, 2>(
                                mb.x_norm_sp, lw.ffn_gate_weight.data, lw.ffn_gate_weight.dtype, d_router_raw_,
                                mb.m_sp, kNumRoutedExperts, H, 1.0f, nullptr, stream_, false),
                            "pp router dense", err_out)) {
                return false;
            }
        }
        int32_t* eids_sp = mb.eids + mb.ro_local * kTopK;
        float*   rw_sp   = mb.rw + mb.ro_local * kTopK;
        rt_router_topk6_canonical_kernel<<<mb.m_sp, 32, 0, stream_>>>(
            d_router_raw_, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype, eids_sp, rw_sp, mb.m_sp,
            direct_ag_emitted ? packed_q : nullptr, kPpMoeAgRowBytes);

        if (!direct_ag_emitted) {
            const unsigned int pb = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(mb.m_sp) * kPpMoeAgRowU4 + 255u) / 256u));
            rt_sp_pack_moe_ag_kernel<<<pb, 256, 0, stream_>>>(
                fp8_sp, sc_sp, eids_sp, rw_sp, packed_q, mb.m_sp, kPpMoeAgRowU4);
        }
        return true;
    };

    // Pass 15M Helpers: Encoder L0..L19 CQSP-64 Ping-Pong (528 B MXFP8 kv_ag, ZERO wo_a2a!)
    auto run_mb_qkv_pack_cqsp64 = [&](const MbView& mb, int L) -> bool {
        if (mb.m_sp <= 0) return true;
        ds41::pp_prof::ScopeGuard sg_qkv(pp_prof, L, ds41::pp_prof::Stage::kQkvPack, stream_);
        const LayerWeights& lw = weights_->layer(L);
        const int ratio = compress_ratio_for_layer(L);
        const float* freqs32 = d_rope_freqs_ + ((ratio > 0) ? 32 : 0);
        uint8_t* fp8_sp = mb.act_fp8 + mb.ro_local * H;
        uint8_t* sc_sp  = mb.act_sc + mb.ro_local * (H / 32);
        __nv_bfloat16* kv_sp = mb.kv_win_cur + mb.ro_local * kHeadDim;
        const bool p13d_qkv_ok =
            use_p13d_gemm(mb.m_sp, mb.m) && (mb.m_sp > 0) &&
            ((kQLoraRank & 127) == 0) && ((kHeadDim & 127) == 0) && ((H & 63) == 0) &&
            (lw.wq_a.cols == H) && (lw.wkv.cols == H) &&
            (((reinterpret_cast<uintptr_t>(lw.wq_a.weight) | reinterpret_cast<uintptr_t>(lw.wkv.weight)) & 15u) == 0u) &&
            (((reinterpret_cast<uintptr_t>(sc_sp) | reinterpret_cast<uintptr_t>(lw.wq_a.scale) |
               reinterpret_cast<uintptr_t>(lw.wkv.scale)) & 1u) == 0u);
        if (p13d_qkv_ok &&
            dense_p::try_wq_a_wkv(
                dense, fp8_sp, sc_sp, lw.wq_a.weight, lw.wq_a.scale, mb.qr_sp, kQLoraRank,
                lw.wkv.weight, lw.wkv.scale, kv_sp, kHeadDim, mb.m_sp, H, stream_)) {
        } else if (p13d_qkv_ok) {
            ds41::prefill_attn_opt::launch_prefill_wq_a_wkv_fused(
                fp8_sp, sc_sp,
                lw.wq_a.weight, lw.wq_a.scale, mb.qr_sp, kQLoraRank,
                lw.wkv.weight, lw.wkv.scale, kv_sp, kHeadDim,
                mb.m_sp, H, stream_);
        } else {
            if (!check_cuda(launch_linear_fp8_prequant(fp8_sp, sc_sp, lw.wq_a, mb.qr_sp, true,
                                                       mb.m_sp, kQLoraRank, H, 0, 0, stream_),
                            "pp cq wq_a", err_out) ||
                !check_cuda(launch_linear_fp8_prequant(fp8_sp, sc_sp, lw.wkv, kv_sp, true,
                                                       mb.m_sp, kHeadDim, H, 0, 0, stream_),
                            "pp cq wkv", err_out)) {
                return false;
            }
        }
        uint8_t* qr_fp8_sp = mb.act_fp8 + mb.ro_local * kQLoraRank;
        uint8_t* qr_sc_sp  = mb.act_sc + mb.ro_local * (kQLoraRank / 32);
        const bool dense_norms = dense_p::norms_ok(dense, mb.m_sp, {mb.qr_sp, kv_sp, lw.q_norm.data, lw.kv_norm.data});
        if (dense_norms) {
            dense_p::launch_q_norm(mb.qr_sp, lw.q_norm.data, lw.q_norm.dtype, qr_fp8_sp, qr_sc_sp, mb.m_sp, kRmsNormEps, stream_);
        } else {
            rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<false><<<mb.m_sp, 256, 0, stream_>>>(
                mb.qr_sp, lw.q_norm.data, lw.q_norm.dtype, qr_fp8_sp, qr_sc_sp, mb.m_sp, kQLoraRank, kRmsNormEps);
        }
        const size_t kv_q_bytes = static_cast<size_t>(mb.m_sp_stride) * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes;
        uint8_t* kv_q_ptr = mb.qkv_ag_buf + static_cast<size_t>(R) * kv_q_bytes;
        if (dense_norms) {
            dense_p::launch_kv_norm(kv_sp, lw.kv_norm.data, lw.kv_norm.dtype, d_positions_ + mb.ro_global, freqs32,
                                    kv_q_ptr, mb.m_sp, kRmsNormEps, stream_);
        } else {
            ds41::prefill_cqsp64::rt_kv_win_norm_rope_mxfp8_emit_kernel<<<mb.m_sp, 256, 0, stream_>>>(
                kv_sp, lw.kv_norm.data, lw.kv_norm.dtype, d_positions_ + mb.ro_global, freqs32,
                kv_q_ptr, nullptr, mb.m_sp, kRmsNormEps);
        }
        return check_cuda(cudaPeekAtLastError(), "pp cq qkv_pack", err_out);
    };

    const bool overlap_kv = !is_mode2 && env_flag_with_alias("DS41_PP_P41H_KV_OVERLAP", nullptr, false);
    auto run_mb_cqsp64_attn_mhc_router_pack = [&](const MbView& mb, int L, bool skip_act_for_zero_unpack = false) -> bool {
        const LayerWeights& lw = weights_->layer(L);
        const EncCqsp64LayerWeights& enc_lw = enc_cqsp64_layers_[static_cast<size_t>(L)];
        const int ratio = compress_ratio_for_layer(L);
        const int src_idx = kv_source_index_for_layer(L);
        const float* freqs32 = d_rope_freqs_ + ((ratio > 0) ? 32 : 0);

        auto wait_for_kv = [&]() {
            ds41::pp_prof::ScopeGuard wait(pp_prof, L, ds41::pp_prof::Stage::kWaitKvAg, stream_);
            return check_cuda(cudaStreamWaitEvent(stream_, mb.ev_comm, 0), "pp cq wait kv", err_out);
        };
        if (!overlap_kv && !wait_for_kv()) return false;
        // 1. Local wq_b + RoPE on mb.m_sp rows x ALL 64 heads (N = 32768, w_row_off = 0)
        const uint8_t* qr_fp8_sp = mb.act_fp8 + mb.ro_local * kQLoraRank;
        const uint8_t* qr_sc_sp  = mb.act_sc + mb.ro_local * (kQLoraRank / 32);
        constexpr int wqb_n = ds41::prefill_cqsp64::kCqsp64OFlatAllDim;
        bool rope_in_flash = false;   // q left wq_b without its RoPE
        if (mb.m_sp > 0) {
            ds41::pp_prof::ScopeGuard sg_wqb(pp_prof, L, ds41::pp_prof::Stage::kWqb, stream_);
            const bool p13d_wqb_ok =
                use_p13d_gemm(mb.m_sp, mb.m) && ((wqb_n & 127) == 0) && ((kQLoraRank & 63) == 0) &&
                (kHeadDim == 512) && (enc_lw.wq_b.cols == kQLoraRank) &&
                ((reinterpret_cast<uintptr_t>(enc_lw.wq_b.weight) & 15u) == 0u) &&
                (((reinterpret_cast<uintptr_t>(qr_sc_sp) | reinterpret_cast<uintptr_t>(enc_lw.wq_b.scale)) & 1u) == 0u);
            rope_in_flash = p13d_wqb_ok &&
                dense_p::try_wq_b_no_rope(dense, qr_fp8_sp, qr_sc_sp, enc_lw.wq_b.weight, enc_lw.wq_b.scale, d_q_local_,
                                          mb.m_sp, wqb_n, kQLoraRank, 0, stream_);
            if (rope_in_flash) {
            } else if (p13d_wqb_ok) {
                ds41::prefill_attn_opt::launch_prefill_wq_b_rope_fused(
                    qr_fp8_sp, qr_sc_sp, enc_lw.wq_b.weight, enc_lw.wq_b.scale, d_q_local_,
                    d_positions_ + mb.ro_global, freqs32, mb.m_sp, wqb_n, kQLoraRank, 0, stream_);
            } else {
                if (!check_cuda(launch_linear_fp8_prequant(qr_fp8_sp, qr_sc_sp, enc_lw.wq_b, d_q_local_, true,
                                                           mb.m_sp, wqb_n, kQLoraRank, 0, 0, stream_),
                                "pp cq wq_b", err_out)) {
                    return false;
                }
                if (mb.m_sp >= 129 && env_prefill_opt_enabled()) {
                    rt_prefill_rope_tail64_bf16_kernel<<<(mb.m_sp + 7) / 8, dim3(32, 8), 0, stream_>>>(
                        d_q_local_, d_positions_ + mb.ro_global, freqs32, mb.m_sp, kNumHeads, kHeadDim, false);
                } else {
                    rt_rope_tail64_bf16_kernel<<<dim3(kNumHeads / 8, mb.m_sp), dim3(32, 8), 0, stream_>>>(
                        d_q_local_, d_positions_ + mb.ro_global, freqs32, mb.m_sp, kNumHeads, kHeadDim, false);
                }
            }
        }

        // The local QR and d_q_local_ are disjoint from both KV AG
        // buffers. Join before any KV source, indexer or flash operation.
        if (overlap_kv && !wait_for_kv()) return false;

        // 2. Local-Pair 356 B comp_kv + Local Indexer (ZERO topk AG when group is all CQSP-64!)
        if (ratio > 0 && src_idx >= 0) {
            if (is_kv_source_layer(L)) {
                ds41::pp_prof::ScopeGuard sg_ckv(pp_prof, L, ds41::pp_prof::Stage::kCompKv, stream_);
                int32_t* saved_slots = d_slot_ids_;
                int32_t* saved_pos   = d_positions_;
                d_slot_ids_  = saved_slots + mb.off;
                d_positions_ = saved_pos + mb.off;
                const bool kv_ok = run_kv_source_write(
                    L, slot_ids + mb.off, positions + mb.off, mb.m, mb.x_norm_full, err_out,
                    /*sp_active=*/true, /*comm_s=*/comm_stream_);
                d_slot_ids_  = saved_slots;
                d_positions_ = saved_pos;
                if (!kv_ok) return false;
            }
            if (is_index_source_layer(L)) {
                ds41::pp_prof::ScopeGuard sg_idx(pp_prof, L, ds41::pp_prof::Stage::kIndexer, stream_);
                const int max_pos_idx = mb.max_position;
                const int max_c_len = (max_pos_idx + 1) / ratio;
                if (max_c_len <= kIndexTopK) {
                    rt_csa2_indexer_fast_small_ctx_kernel<<<mb.m, 256, 0, stream_>>>(
                        d_positions_ + mb.off, mb.topk, mb.topk_n, mb.ccnt, mb.m, L, ratio);
                } else {
                    const bool use_longctx = env_longctx_opt() && (kv_pool_.d_idx_k_packed_pool() != nullptr) && (d_iq_packed_ != nullptr);
                    if (mb.m_sp > 0) {
                        if (!check_cuda(launch_linear_fp8_prequant(qr_fp8_sp, qr_sc_sp, lw.idx_wq_b, d_iq_, true,
                                                                   mb.m_sp, kIndexHeads * kIndexHeadDim, kQLoraRank, 0, 0, stream_),
                                        "pp cq idx_wq_b", err_out)) {
                            return false;
                        }
                        if (mb.m_sp >= 129 && env_prefill_opt_enabled()) {
                            rt_prefill_rope_tail64_bf16_kernel<<<(mb.m_sp + 7) / 8, dim3(32, 8), 0, stream_>>>(
                                d_iq_, d_positions_ + mb.ro_global, freqs32, mb.m_sp, kIndexHeads, kIndexHeadDim, false);
                        } else {
                            rt_rope_tail64_bf16_kernel<<<dim3(kIndexHeads, mb.m_sp), 32, 0, stream_>>>(
                                d_iq_, d_positions_ + mb.ro_global, freqs32, mb.m_sp, kIndexHeads, kIndexHeadDim, false);
                        }
                        if (use_longctx) {
                            ds41::longctx::lctx_pack_iq_bf16_to_mxf4_kernel<<<mb.m_sp, 128, 0, stream_>>>(
                                d_iq_, d_iq_packed_, nullptr, mb.m_sp);
                        } else {
                            const int iq_blks = mb.m_sp * kIndexHeads * (kIndexHeadDim / 32);
                            rt_fp4_quant_dequant_ue8m0_inplace_kernel<<<(iq_blks + 3) / 4, 128, 0, stream_>>>(
                                d_iq_, mb.m_sp * kIndexHeads, kIndexHeadDim);
                        }

                        if (!project_index_weights(mb, lw)) return false;
                    }
                    const bool cq_local_only = enc_cqsp64_index_group_ready(L);
                    const bool pp_cq_strided_idx =
                        ds41::csa2_prune::should_use_strided_enc_indexer(
                            env_strided_enc_indexer_mode(),
                            comm_.ring_direct_a2a_active,
                            /*is_pingpong=*/true,
                            cq_local_only,
                            mb.m, max_c_len, env_strided_enc_indexer_min_clen()) &&
                        (env_batch_invariant_exact() == 0 || mb.m > 1024) &&
                        tp_policy_.prefill_indexer && tp_policy_.even_sp_a2a && use_longctx && (L < kCandidateSourceLayer) &&
                        ((mb.m & 15) == 0) && ((mb.m_sp_stride & 3) == 0) && (mb.m_sp_stride >= 4) &&
                        (static_cast<bool>(comm_.alltoall_idx_q) || static_cast<bool>(comm_.alltoall_bytes)) &&
                        (d_c4_pos_sp_ != nullptr) && (d_c4_slot_sp_ != nullptr);
                    if (pp_cq_strided_idx) {
                        if (pp_prof.active()) pp_prof.gates().strided_idx_calls++;
                        const int m_local = ds41::prefill_p15o::p15o_strided_local_count(mb.m, R, W);
                        uint8_t* const scr_base = reinterpret_cast<uint8_t*>(mb.sub_out_f32);
                        if (!run_sp_strided_idx_q_a2a(
                                d_iq_packed_, d_iw_, d_iq_packed_, d_iw_, scr_base,
                                mb.m_sp, stream_, comm_stream_, err_out)) {
                            return false;
                        }
                        ds41::prefill_p15o::launch_p15o_idx_strided_gather_meta(
                            d_positions_ + mb.off, d_slot_ids_ + mb.off, d_c4_pos_sp_, d_c4_slot_sp_, mb.m, R, W, stream_);
                        int32_t* const topk_str   = reinterpret_cast<int32_t*>(scr_base);
                        int32_t* const topk_n_str = topk_str + static_cast<size_t>(mb.m_sp) * kIndexTopK;
                        uint8_t* const post_scr   = reinterpret_cast<uint8_t*>(
                            (reinterpret_cast<uintptr_t>(topk_n_str + mb.m_sp) + 15u) & ~static_cast<uintptr_t>(15u));
                        int32_t* const cblk_sp    = mb.cblk + mb.ro_local * kCandidateTopKBlocks;
                        int32_t* const ccnt_sp    = mb.ccnt + mb.ro_local;
                        launch_prefill_mxf4_full_indexer(
                            d_iq_packed_, d_iw_, d_c4_slot_sp_, d_c4_pos_sp_,
                            topk_str, topk_n_str, cblk_sp, ccnt_sp,
                            m_local, slot_ids[mb.off], max_c_len, max_pos_idx + 1,
                            L, src_idx, ratio, stream_);
                        if (cq_local_only) {
                            if (!run_sp_strided_idx_topk_a2a(
                                    topk_str, topk_n_str,
                                    mb.topk + mb.ro_local * kIndexTopK, mb.topk_n + mb.ro_local,
                                    post_scr, mb.m_sp, stream_, comm_stream_, err_out)) {
                                return false;
                            }
                        } else {
                            const size_t ag_q_bytes = static_cast<size_t>(mb.m_sp) * kP15qIdxTopkRowBytes;
                            uint8_t* const tk_ag_all  = post_scr;
                            uint8_t* const tk_ag_self = tk_ag_all + static_cast<size_t>(R) * ag_q_bytes;
                            const unsigned int pb_tk = static_cast<unsigned int>(
                                std::min<size_t>(96u, (static_cast<size_t>(m_local) * kP15qIdxTopkRowU4 + 255u) / 256u));
                            rt_p15q_idx_a2a_pack_topk_kernel<<<pb_tk, 256, 0, stream_>>>(
                                topk_str, topk_n_str, tk_ag_self, m_local);
                            if (!check_cuda(cudaEventRecord(pp_ev_kv_ready_, stream_), "pp cq sidx ag ready", err_out) ||
                                !check_cuda(cudaStreamWaitEvent(comm_stream_, pp_ev_kv_ready_, 0), "pp cq sidx ag wait", err_out)) {
                                return false;
                            }
                            if (!run_sp_allgather_bytes(tk_ag_self, tk_ag_all, ag_q_bytes, comm_stream_, err_out)) {
                                return false;
                            }
                            if (!check_cuda(cudaEventRecord(pp_ev_kv_done_, comm_stream_), "pp cq sidx ag done", err_out) ||
                                !check_cuda(cudaStreamWaitEvent(stream_, pp_ev_kv_done_, 0), "pp cq sidx ag stream wait", err_out)) {
                                return false;
                            }
                            const unsigned int ub_tk = static_cast<unsigned int>(
                                std::min<size_t>(96u, (static_cast<size_t>(mb.m) * kP15qIdxTopkRowU4 + 255u) / 256u));
                            rt_p15q_idx_ag_unperm_packed_topk_kernel<<<ub_tk, 256, 0, stream_>>>(
                                tk_ag_all, mb.topk, mb.topk_n, mb.m, mb.m_sp);
                        }
                    } else {
                    int32_t* topk_sp   = mb.topk + mb.ro_local * kIndexTopK;
                    int32_t* topk_n_sp = mb.topk_n + mb.ro_local;
                    run_mb_indexer(mb, L, src_idx, ratio, max_c_len, max_pos_idx + 1, use_longctx);
                    if (!check_cuda(cudaPeekAtLastError(), "pp run_mb_indexer", err_out)) {
                        return false;
                    }
                    if (!gather_mb_candidates(mb, L, max_c_len)) return false;
                    if (!cq_local_only) {
                        if (!check_cuda(cudaEventRecord(pp_ev_kv_ready_, stream_), "pp cq idx ready", err_out) ||
                            !check_cuda(cudaStreamWaitEvent(comm_stream_, pp_ev_kv_ready_, 0), "pp cq idx wait", err_out)) {
                            return false;
                        }
                        if (!run_sp_allgather_bytes(topk_sp, mb.topk, static_cast<size_t>(mb.m_sp_stride) * kIndexTopK * sizeof(int32_t), comm_stream_, err_out) ||
                            !run_sp_allgather_bytes(topk_n_sp, mb.topk_n, static_cast<size_t>(mb.m_sp_stride) * sizeof(int32_t), comm_stream_, err_out)) {
                            return false;
                        }
                        if (!check_cuda(cudaEventRecord(pp_ev_kv_done_, comm_stream_), "pp cq idx done", err_out) ||
                            !check_cuda(cudaStreamWaitEvent(stream_, pp_ev_kv_done_, 0), "pp cq idx stream wait", err_out)) {
                            return false;
                        }
                    }
                    }
                }
            }
        }

        // 3. Token-Owner CQSP-64 FlashAttention (mb.m_sp rows x ALL 64 heads!)
        // 3. Full 64-head local CQSP-64 FlashAttn (directly reads 528 B MXFP8 SWA + FP4 CSA2 -> emits FP8+scale!)
        {
        ds41::pp_prof::ScopeGuard sg_fa(pp_prof, L, ds41::pp_prof::Stage::kFlash, stream_);
        if (mb.m_sp > 0) {
            // Pass 16C: Pre-resolve physical CSA2 page-table rows ONCE per source group (L2, L8, L14) -> 8 MiB scratch!
            const int32_t* cq_phys_ptr = nullptr;
            if (env_cqsp64_phys_cache() && ratio > 0 && src_idx >= 0 &&
                kv_pool_.d_comp_kv_fp4_pool() != nullptr &&
                ensure_cqsp64_phys_cache(Ma_sp_stride + Mb_sp_stride, err_out)) {
                int32_t* mb_phys_dst = d_cqsp64_topk_phys_ +
                    ((mb.idx == 0) ? 0u : static_cast<size_t>(Ma_sp_stride) * kIndexTopK);
                if (is_index_source_layer(L)) {
                    ds41::longctx::lctx_resolve_topk_phys_rows_kernel<<<mb.m_sp, 256, 0, stream_>>>(
                        mb.topk + mb.ro_local * kIndexTopK, mb.topk_n + mb.ro_local,
                        d_slot_ids_ + mb.ro_global, kv_pool_.d_page_tables(),
                        mb_phys_dst, mb.m_sp, src_idx, kv_pool_.max_pages_per_slot());
                    cq_phys_resolved_src[mb.idx] = src_idx;
                }
                if (cq_phys_resolved_src[mb.idx] == src_idx) {
                    cq_phys_ptr = mb_phys_dst;
                }
            }
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
            const bool reuse = ds41::prefill_cqsp64::env_cqsp64_swa_bf16_reuse();
            const bool contiguous = reuse && !is_mode2 && mb.m > kSwaWindow && !mb.win_prev &&
                mb.inline_p0 >= 0 && mb.ro_local + mb.m_sp <= size_t(mb.m);
            if (contiguous) {
                ds41::prefill_cqsp64::prepare_swa_bf16(
                    mb.qkv_ag_buf, mb.kv_win_cur, int(mb.ro_local), mb.m_sp, stream_);
                ++last_prefill_diag_.cqsp64_swa_bf16_calls;
            }
            const bool has_csa2_fa = (ratio > 0) && (src_idx >= 0) && (kv_pool_.d_comp_kv_fp4_pool() != nullptr);
            if (ds41::prefill_cqsp64::select_cqsp64_qtiled_plan(
                    ds41::prefill_cqsp64::env_prefill_cqsp64_qtiled_mode(),
                    mb.m_sp, has_csa2_fa, has_csa2_fa && (cq_phys_ptr != nullptr),
                    mb.qkv_ag_buf != nullptr, mb.inline_p0, mb.win_prev != nullptr,
                    mb.act_fp8 != nullptr && mb.act_sc != nullptr,
                    ds41::prefill_cqsp64::env_cqsp64_all_chunks()) != ds41::prefill_cqsp64::Cqsp64QtiledPlan::Baseline) {
                ++last_prefill_diag_.cqsp64_halfregq_calls;
            }
            if (!check_cuda(ds41::prefill_cqsp64::launch_prefill_csa2_flash_attn_cqsp64(
                d_q_local_, mb.qkv_ag_buf, nullptr, kv_pool_.d_win_ring(),
                mb.win_prev ? (mb.win_prev + mb.ro_local * kSwaWindow) : nullptr,
                kv_pool_.d_comp_kv_fp4_pool(), kv_pool_.d_page_tables(),
                mb.topk + mb.ro_local * kIndexTopK, mb.topk_n + mb.ro_local,
                d_slot_ids_ + mb.ro_global, d_positions_ + mb.ro_global,
                enc_lw.attn_sink.data, enc_lw.attn_sink.dtype, freqs32,
                nullptr, mb.act_fp8, mb.act_sc, attn_scale,
                mb.m_sp, L, kv_pool_.num_layers(), src_idx, ratio,
                kv_pool_.max_pages_per_slot(), stream_, 0, mb.inline_p0, cq_phys_ptr,
                -999, contiguous ? mb.kv_win_cur : nullptr, rope_in_flash), "pp CQSP64 flash", err_out)) return false;
        }

        l20_tap_window(L, slot_ids + mb.off, positions + mb.off, mb.m, mb.qkv_ag_buf, nullptr);
        // 4. Commit sliding-window KV into win_ring (MUST precede B FlashAttn!)
        if (mb.m > kSwaWindow && env_prefill_opt_enabled()) {
            ds41::prefill_cqsp64::rt_prefill_kv_win_ring_commit_mxfp8_contig_kernel<<<dim3(1, kSwaWindow), 32, 0, stream_>>>(
                mb.qkv_ag_buf, d_slot_ids_ + mb.off, d_positions_ + mb.off, kv_pool_.d_win_ring(),
                mb.m, L, kv_pool_.num_layers());
        } else {
            ds41::prefill_cqsp64::rt_kv_win_mxfp8_dequant_to_bf16_kernel<<<(mb.m + 7) / 8, 256, 0, stream_>>>(
                mb.qkv_ag_buf, mb.kv_win_cur, mb.m);
            rt_kv_win_ring_commit_kernel<<<dim3((kHeadDim + 255) / 256, mb.m), 256, 0, stream_>>>(
                mb.kv_win_cur, d_slot_ids_ + mb.off, d_positions_ + mb.off, kv_pool_.d_win_ring(),
                mb.m, L, kv_pool_.num_layers(), /*win_commit_contig=*/(mb.m > 1) ? 1 : 0);
        }
        }

        if (mb.m_sp <= 0) return true;

        // 5. Local 8-group wo_a -> ZERO wo_a2a! -> Local Canonical-4 wo_b -> mb.sub_out_bf16
        constexpr int o_groups_all = ds41::prefill_cqsp64::kCqsp64OGroupsAll; // 8
        constexpr int o_mid_all    = ds41::prefill_cqsp64::kCqsp64OMidAllDim; // 8192
        constexpr int o_flat_all   = ds41::prefill_cqsp64::kCqsp64OFlatAllDim;// 32768
        uint8_t* mid_fp8 = reinterpret_cast<uint8_t*>(d_o_mid_local_);
        uint8_t* mid_sc  = mid_fp8 + static_cast<size_t>(mb.m_sp) * o_mid_all;
        {
        ds41::pp_prof::ScopeGuard sg_woa(pp_prof, L, ds41::pp_prof::Stage::kWoa, stream_);
        const bool p13d_woa_ok =
            use_p13d_gemm(mb.m_sp, mb.m) && ((kOLoraRank & 127) == 0) && (enc_lw.wo_a.cols == 4096) &&
            (((reinterpret_cast<uintptr_t>(mb.act_sc) | reinterpret_cast<uintptr_t>(enc_lw.wo_a.scale)) & 1u) == 0u);
        if (p13d_woa_ok &&
            dense_p::try_wo_a(dense, mb.act_fp8, mb.act_sc, enc_lw.wo_a.weight, enc_lw.wo_a.scale, mid_fp8, mid_sc,
                              mb.m_sp, kOLoraRank, 4096, o_groups_all, 0, o_mid_all, o_mid_all / 32, stream_)) {
        } else if (p13d_woa_ok) {
            ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
                mb.act_fp8, mb.act_sc, enc_lw.wo_a.weight, enc_lw.wo_a.scale,
                mid_fp8, mid_sc, mb.m_sp, kOLoraRank, 4096, o_groups_all,
                o_flat_all, 4096, o_mid_all, kOLoraRank, 0, kOLoraRank, stream_);
        } else {
            if (!check_cuda(launch_linear_fp8_prequant(
                                mb.act_fp8, mb.act_sc, enc_lw.wo_a, nullptr, true,
                                mb.m_sp, kOLoraRank, 4096, 0, 0, stream_,
                                o_groups_all, o_flat_all, 4096, o_mid_all, kOLoraRank, kOLoraRank,
                                mid_fp8, mid_sc, false, false),
                            "pp cq wo_a", err_out)) {
                return false;
            }
        }
        }
        {
        ds41::pp_prof::ScopeGuard sg_wob(pp_prof, L, ds41::pp_prof::Stage::kWob, stream_);
        const bool wob_c4_pp_ok =
            (mb.m_sp >= 16) && (H == 5120) && (lw.wo_b.cols == 8192) &&
            ((reinterpret_cast<uintptr_t>(lw.wo_b.weight) & 15u) == 0u) &&
            (env_batch_invariant_exact() == 0 || mb.m > 1024);
        if (wob_c4_pp_ok && pp_prof.active()) pp_prof.gates().wob_c4_used = true;
        if (wob_c4_pp_ok &&
            dense_p::try_wo_b(dense, W, mid_fp8, mid_sc, lw.wo_b.weight, lw.wo_b.scale, mb.sub_out_bf16,
                              mb.m_sp, H, stream_)) {
        } else if (wob_c4_pp_ok) {
            // Pass 16C: Reuse dead d_q_local_ (zero extra VRAM!) as 12 MiB L2 scratch so
            // L2-hinted Persist2CTA runs at M_sp < 2048 (8K ping-pong halves) and Smem2S at M_sp >= 2048!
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
                W, mid_fp8, mid_sc, lw.wo_b.weight, lw.wo_b.scale, mb.sub_out_bf16,
                mb.m_sp, H, wob_scratch, stream_, wob_var);
        } else {
            const size_t y_q_elems = static_cast<size_t>(mb.m_sp) * H;
            for (int k = 0; k < W; ++k) { // the columns each rank owns outside CQSP-64
                const auto cols = ds41::tp::o_mid_range(k, W);
                if (!check_cuda(launch_linear_fp8_prequant(
                                    mid_fp8 + cols.first, mid_sc + cols.first / 32,
                                    lw.wo_b, mb.sub_out_f32 + static_cast<size_t>(k) * y_q_elems, false,
                                    mb.m_sp, H, static_cast<int>(cols.size()), 0, static_cast<int>(cols.first), stream_,
                                    1, /*a_row_stride=*/o_mid_all, 0, 0, 0, 0, nullptr, nullptr, false, (mb.m_sp <= 8)),
                                "pp cq wo_b", err_out)) {
                    return false;
                }
            }
            const unsigned int rb = static_cast<unsigned int>(
                std::min<size_t>(96u, ((y_q_elems >> 2) + 255u) / 256u));
            launch_sp_wob_reduce(W, rb, mb.sub_out_f32, mb.sub_out_bf16, y_q_elems, stream_);
        }
        }

        if (!glp_oproj_rows(mb, L)) return false;

        // 6. Attn Post-Update + FFN mHC Pre-Mix + RMSNorm + FP8 Quant + Router + Top-6 + Direct MoE AG
        ds41::pp_prof::ScopeGuard sg_mr(pp_prof, L, ds41::pp_prof::Stage::kMhcRouter, stream_);
        uint8_t* fp8_sp = mb.act_fp8 + mb.ro_local * H;
        uint8_t* sc_sp  = mb.act_sc + mb.ro_local * (H / 32);
        const size_t moe_q_bytes = static_cast<size_t>(mb.m_sp_stride) * kPpMoeAgRowBytes;
        uint8_t* packed_q = mb.moe_ag_buf + static_cast<size_t>(R) * moe_q_bytes;
        bool direct_ag_emitted = false;
        bool router_ready = false;
        bool sinkhorn_fused2 = false;
        const void* ffn_w_ptr2 = mhc_onthefly_fp32_ ? lw.hc_ffn_fn.data : static_cast<const void*>(d_hc_ffn_hilo_[L]);
        if (env_prefill_mhc_p13e()) {
            const int g = ds41_mhc_p13e_grid(mb.m_sp, sm_count, /*write_x_norm=*/1);
            const bool skip_act2 = use_direct_moe_ag && (skip_act_for_zero_unpack || ((!is_mode2) && (mb.idx == 1)));
            const uint4* p21b_hilo2 = get_p21b_hilo(lw.hc_ffn_fn, d_hc_ffn_hilo_[L]);
            if (ds41::prefill_p21b::should_use_mhc_p21b(
                    p21b_mhc_on, mb.m_sp, H, p21b_hilo2 != nullptr,
                    lw.ffn_norm.dtype == ds41::pack::DTYPE_BF16)) {
                // CQSP-64 encoder: d_q_local_ is 100% dead after FlashAttn + wo_b_c4!
                router_ready = launch_ffn_mhc_p21b(
                    lw, g, mb.m_sp, mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                    mb.pm_b, p21b_hilo2, use_skip_h4b ? nullptr : mb.h4_b, mb.pm_a,
                    use_skip_h4b ? mb.ffn_post : mb.post, use_skip_h4b ? mb.ffn_comb : mb.comb,
                    get_p21b_x_scratch(g, true), mb.x_norm_sp,
                    skip_act2 ? nullptr : fp8_sp, skip_act2 ? nullptr : sc_sp,
                    use_direct_moe_ag ? packed_q : nullptr, kPpMoeAgRowBytes,
                    mb.rsqrt, d_router_raw_, stream_, M >= 4096 && mb.m > 1024);
                sinkhorn_fused2 = true;
            } else if (mhc_onthefly_fp32_) {
                rt_mhc_post_update_next_fused_p13e_kernel<true, true><<<g, 128, 0, stream_>>>(
                    mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                    mb.pm_b, ffn_w_ptr2,
                    static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                    use_skip_h4b ? nullptr : mb.h4_b, mb.mix, mb.x_norm_sp,
                    skip_act2 ? nullptr : fp8_sp, skip_act2 ? nullptr : sc_sp,
                    mb.m_sp, H, kRmsNormEps, /*write_x_norm=*/1,
                    /*sub_band_cols=*/0, use_direct_moe_ag ? packed_q : nullptr, kPpMoeAgRowBytes);
            } else {
                rt_mhc_post_update_next_fused_p13e_kernel<true, false><<<g, 128, 0, stream_>>>(
                    mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                    mb.pm_b, ffn_w_ptr2,
                    static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                    use_skip_h4b ? nullptr : mb.h4_b, mb.mix, mb.x_norm_sp,
                    skip_act2 ? nullptr : fp8_sp, skip_act2 ? nullptr : sc_sp,
                    mb.m_sp, H, kRmsNormEps, /*write_x_norm=*/1,
                    /*sub_band_cols=*/0, use_direct_moe_ag ? packed_q : nullptr, kPpMoeAgRowBytes);
            }
            direct_ag_emitted = use_direct_moe_ag;
        } else {
            if (mhc_onthefly_fp32_) {
                rt_mhc_post_update_next_fused_hilo_kernel<true, true><<<(mb.m_sp + 15) / 16, 128, 0, stream_>>>(
                    mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                    mb.pm_b, ffn_w_ptr2,
                    static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                    mb.h4_b, mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                    mb.m_sp, H, kRmsNormEps, /*write_x_norm=*/1);
            } else {
                rt_mhc_post_update_next_fused_hilo_kernel<true, false><<<(mb.m_sp + 15) / 16, 128, 0, stream_>>>(
                    mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                    mb.pm_b, ffn_w_ptr2,
                    static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                    mb.h4_b, mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                    mb.m_sp, H, kRmsNormEps, /*write_x_norm=*/1);
            }
        }
        if (!sinkhorn_fused2) {
            rt_mhc_split_sinkhorn_kernel<<<mb.m_sp, 16, 0, stream_>>>(
                mb.mix, lw.hc_ffn_scale.data, lw.hc_ffn_scale.dtype,
                lw.hc_ffn_base.data, lw.hc_ffn_base.dtype,
                mb.pm_a, use_skip_h4b ? mb.ffn_post : mb.post, use_skip_h4b ? mb.ffn_comb : mb.comb, mb.m_sp);
        }

        const bool p13d_router_ok =
            p13d_on && (mb.m_sp > 128) &&
            (env_batch_invariant_exact() == 0 || mb.m > 384) &&
            (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16) &&
            ((H & 63) == 0) && ((kNumRoutedExperts & 1) == 0) &&
            (((reinterpret_cast<uintptr_t>(mb.x_norm_sp) | reinterpret_cast<uintptr_t>(lw.ffn_gate_weight.data)) & 15u) == 0u);
        if (!router_ready && p13d_router_ok) {
            ds41::prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(
                mb.x_norm_sp, static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data),
                d_router_raw_, mb.m_sp, kNumRoutedExperts, H, 1.0f, nullptr, stream_);
        } else if (!router_ready) {
            if (!check_cuda(launch_linear_dense<false, 2>(
                                mb.x_norm_sp, lw.ffn_gate_weight.data, lw.ffn_gate_weight.dtype, d_router_raw_,
                                mb.m_sp, kNumRoutedExperts, H, 1.0f, nullptr, stream_, false),
                            "pp router dense", err_out)) {
                return false;
            }
        }
        int32_t* eids_sp = mb.eids + mb.ro_local * kTopK;
        float*   rw_sp   = mb.rw + mb.ro_local * kTopK;
        if (p39e_router && direct_ag_emitted && skip_act_for_zero_unpack) {
            rt_prefill_p39e_router_packed_kernel<<<(mb.m_sp + 3) / 4, 128, 0, stream_>>>(
                d_router_raw_, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype, eids_sp, rw_sp, mb.m_sp, packed_q);
            return true;
        }
        rt_router_topk6_canonical_kernel<<<mb.m_sp, 32, 0, stream_>>>(
            d_router_raw_, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype, eids_sp, rw_sp, mb.m_sp,
            direct_ag_emitted ? packed_q : nullptr, kPpMoeAgRowBytes);

        if (!direct_ag_emitted) {
            const unsigned int pb = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(mb.m_sp) * kPpMoeAgRowU4 + 255u) / 256u));
            rt_sp_pack_moe_ag_kernel<<<pb, 256, 0, stream_>>>(
                fp8_sp, sc_sp, eids_sp, rw_sp, packed_q, mb.m_sp, kPpMoeAgRowU4);
        }
        return true;
    };

    // Helper: CSR pack for m_cur tokens (uses d_moe_out_band_ for 73 KB block histogram!)
    auto run_csr_pack = [&](const int32_t* eids, const float* rw, int m_cur, int csr_tile_m, int zipf_tile_m = 0) {
        if (m_cur >= 128) {
            int32_t* d_csr_blk = reinterpret_cast<int32_t*>(d_moe_out_band_);
            const int n_pairs = m_cur * kTopK;
            rt_moe_pack_csr_hist_kernel<<<kCsrParallelBlocks, 256, 0, stream_>>>(eids, n_pairs, d_csr_blk);
            rt_moe_pack_csr_scan_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                d_csr_blk, d_active_exp_, d_expert_offs_, d_num_active_,
                (zipf_tile_m > 0) ? 0 : csr_tile_m, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_);
            if (zipf_tile_m > 0) {
                ds41::prefill_p15o::launch_p15o_zipf_interleave_tile_order(
                    d_expert_offs_, d_num_active_, zipf_tile_m,
                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, stream_, 4096);
            }
            rt_moe_pack_csr_scatter_kernel<<<kCsrParallelBlocks, 256, 0, stream_>>>(
                eids, rw, n_pairs, d_csr_blk,
                d_expert_rows_, d_pair_rw_, d_tok_to_pairs_, d_pair_slot_);
        } else {
            const int csr_blk_threads = (m_cur * kTopK <= 768) ? kNumRoutedExperts : 256;
            rt_moe_pack_csr_kernel<<<1, csr_blk_threads, 0, stream_>>>(
                eids, rw, m_cur,
                d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_, d_tok_to_pairs_, d_pair_slot_, d_num_active_,
                csr_tile_m, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, d_moe_work_ctr_);
        }
    };

    auto pp_csr_pack_for = [&](const int32_t* eids, const float* rw, int m_cur, int I_rank, bool use_p13c) {
        if (use_p13c) {
            run_csr_pack(eids, rw, m_cur, 0, 0);
            return;
        }
        const int a4_mt = 128;
        const bool p15q_ok = env_prefill_opt_enabled() && (env_batch_invariant_exact() == 0 || m_cur > 1024);
        const bool use_m96 = p15q_ok && env_prefill_w1w3_m96() && (m_cur >= 1024) && ((I_rank % 192) == 0) && ((H % 128) == 0);
        const bool use_zipf = p15q_ok && env_w2_zipf_interleave() && (m_cur >= 128);
        if (use_zipf) {
            run_csr_pack(eids, rw, m_cur, 0, use_m96 ? 96 : a4_mt);
        } else if (use_m96) {
            run_csr_pack(eids, rw, m_cur, 96, 0);
        } else {
            run_csr_pack(eids, rw, m_cur, a4_mt, 0);
        }
    };

    // Helper: Run Routed W1W3 + Routed W2 (Mode 2 single microbatch, full 48 SMs uncontested + L2-hot in-band shared_w2
    // + Pass 16B Direct-MR Slot-5 TX when active!)
    auto run_mb_moe_compute_mode2 = [&](const MbView& mb, int L, bool already_unpacked_and_csr, bool& out_rs_launched) -> bool {
        out_rs_launched = false;
        const LayerWeights& lw = weights_->layer(L);
        const int I_rank = lw.experts.inter_per_rank;
        const int I_sh = lw.shared_w1.rows;
        const bool run_shared = (!lw.shared_replicated) || (R == 0);
        const bool use_p13c =
            (pp_agreed_w2_plan_.active &&
             pp_agreed_w2_plan_.mode == ds41::pingpong::PingPongMode::kFullPingPong)
                ? ((mb.idx == 0) ? pp_agreed_w2_plan_.m2_use_p13c_a : pp_agreed_w2_plan_.m2_use_p13c_b)
                : ((mb.m <= ds41::cyclic4_ced::env_prefill_moe_p13c_max_m(W)) && tc_dec && env_decode_moe_opt() && (I_rank == 576 || I_rank == 512));
        const int a4_mt = 128;
        const bool p15q_ok = (!use_p13c) && env_prefill_opt_enabled() && (env_batch_invariant_exact() == 0 || mb.m > 1024);
        const bool use_m96 = p15q_ok && env_prefill_w1w3_m96() && (mb.m >= 1024) && ((I_rank % 192) == 0) && ((H % 128) == 0);
        const bool use_zipf = p15q_ok && env_w2_zipf_interleave() && (mb.m >= 128);
        const bool use_l2pin = p15q_ok && env_prefill_w2_l2pin() && use_w2_p13e &&
                               (mb.m >= 1024) && (l2_persist_max_bytes_ > 0u) && (l2_policy_max_win_bytes_ > 0u);
        const bool use_discard = p15q_ok && env_prefill_discard_l2() && (mb.m >= 256);

        if (!already_unpacked_and_csr) {
            ds41::pp_prof::ScopeGuard sg_u(pp_prof, L, ds41::pp_prof::Stage::kUnpackShCsrB, stream_);
            const unsigned int ub = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(mb.m) * kPpMoeAgRowU4 + 255u) / 256u));
            rt_sp_unpack_moe_ag_kernel<<<ub, 256, 0, stream_>>>(
                mb.moe_ag_buf, mb.act_fp8, mb.act_sc, mb.eids, mb.rw, mb.m, mb.m_sp_stride, R, kPpMoeAgRowU4);
            pp_csr_pack_for(mb.eids, mb.rw, mb.m, I_rank, use_p13c);
            if (run_shared) {
                launch_shared_w1w3(lw, mb.act_fp8, mb.act_sc, d_shared_act_fp8_, d_shared_act_sc_, mb.m);
            }
        }

        if (use_p13c) {
            if (mb.m >= 128 &&
                !check_cuda(cudaMemsetAsync(d_moe_work_ctr_, 0, 2 * sizeof(uint32_t), stream_),
                            "pp M2 p13c work_ctr memset", err_out)) {
                return false;
            }
            if (!check_cuda(ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                    mb.act_fp8, mb.act_sc, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    d_moe_act_fp8_, d_moe_act_sc_, mb.m, H, I_rank, sm_count,
                    d_num_active_, d_moe_work_ctr_ + 0, stream_),
                    "pp M2 p13c w1w3", err_out)) {
                return false;
            }
            if (run_shared) {
                if (!check_cuda(launch_linear_fp8_prequant(d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, d_shared_out_, false,
                                                           mb.m, H, I_sh, 0, 0, stream_),
                                "pp M2 p13c shared_w2", err_out)) {
                    return false;
                }
            }
            ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_, d_num_active_,
                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                d_expert_rows_, d_pair_slot_, run_shared ? d_shared_out_ : nullptr,
                mb.sub_out_f32, d_moe_ticket_, d_moe_work_ctr_ + 1,
                mb.m, I_rank, H, sm_count, stream_);
            return true;
        }

        // Routed W1W3 (non-persistent CTAs expand from 40 to 48 SMs as soon as comm finishes!)
        const int max_tiles = std::min(4096, (mb.m * kTopK + a4_mt - 1) / a4_mt + kNumRoutedExperts);
        {
        ds41::pp_prof::ScopeGuard sg_w13(pp_prof, L, ds41::pp_prof::Stage::kW1W3, stream_);
        if (use_m96) {
            const int max_tiles_96 = std::min(4096, (mb.m * kTopK + 95) / 96 + kNumRoutedExperts);
            rt_prefill_moe_w1w3_p15l_ldmat_kernel<96, 192, false>
                <<<dim3(I_rank / 192, max_tiles_96), ds41_w1w3_p15l_threads<96, 192>(),
                   ds41_w1w3_p15l_smem_bytes<96, 192, false>(), stream_>>>(
                mb.act_fp8, mb.act_sc, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
        } else if (mb.m >= 129 && env_prefill_opt_enabled()) {
            const bool use_tma_w1w3_m2 = ds41::prefill_moe_tma::can_use_moe_tma_w1w3(
                mb.m, H, I_rank, lw.experts.tma_w1w3_valid, use_zipf,
                ds41::prefill_moe_tma::env_moe_tma_w1w3_mode(),
                reinterpret_cast<uintptr_t>(mb.act_fp8), reinterpret_cast<uintptr_t>(mb.act_sc),
                a4_mt);
            const bool use_p16a_m2 = !use_tma_w1w3_m2 && env_prefill_w1w3_p16a() && !use_zipf &&
                                     ((H & 127) == 0) && ((I_rank % 96) == 0) &&
                                     (d_p16a_work_items_ != nullptr) && (d_p16a_num_work_ != nullptr);
            if (use_tma_w1w3_m2) {
                if (ds41::prefill_w1w3_p24d::can_use_w1w3_p24d(
                        mb.m, H, I_rank, lw.experts.tma_w1w3_valid, use_zipf,
                        ds41::prefill_w1w3_p24d::env_w1w3_p24d_mode(),
                        reinterpret_cast<uintptr_t>(mb.act_fp8), reinterpret_cast<uintptr_t>(mb.act_sc),
                        (d_p16a_work_items_ != nullptr && d_p16a_num_work_ != nullptr), p16a_work_cap_)) {
                    ds41::prefill_w1w3_p24d::launch_prefill_moe_w1w3_p24d(
                        mb.act_fp8, mb.act_sc, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                        d_num_active_, d_p16a_work_items_, d_p16a_num_work_, p16a_work_cap_, mb.m,
                        lw.experts.d_w1_tmaps, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                        lw.experts.d_w3_tmaps, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                        lw.experts.w1_stack_tmap, lw.experts.w3_stack_tmap, lw.experts.w1w3_stack_valid,
                        d_moe_act_fp8_, d_moe_act_sc_, H, I_rank, stream_);
                } else {
                    ds41::prefill_moe_tma::launch_prefill_moe_w1w3_tma(
                        mb.act_fp8, mb.act_sc, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, max_tiles, a4_mt,
                        lw.experts.d_w1_tmaps, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                        lw.experts.d_w3_tmaps, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                        lw.experts.w1_stack_tmap, lw.experts.w3_stack_tmap, lw.experts.w1w3_stack_valid,
                        d_moe_act_fp8_, d_moe_act_sc_, H, I_rank, stream_);
                }
            } else if (use_p16a_m2) {
                if (pp_prof.active()) pp_prof.gates().p16a_w1w3_used = true;
                const int n_tiles = I_rank / 96;
                const int max_work = std::min(p16a_work_cap_, max_tiles * n_tiles);
                auto* witems = static_cast<Ds41P16aWorkItem*>(d_p16a_work_items_);
                rt_p16a_build_expert_work_kernel<<<1, 1, 0, stream_>>>(
                    d_expert_offs_, d_num_active_, a4_mt, n_tiles, p16a_work_cap_,
                    witems, d_p16a_num_work_);
                if (a4_mt == 64) {
                    rt_prefill_moe_w1w3_p16a_kernel<64, false>
                        <<<max_work, 384, ds41_w1w3_p16a_dyn_smem_bytes<64>(), stream_>>>(
                        mb.act_fp8, mb.act_sc, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                        lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                        d_moe_act_fp8_, d_moe_act_sc_, H, I_rank, witems, d_p16a_num_work_);
                } else {
                    rt_prefill_moe_w1w3_p16a_kernel<128, false>
                        <<<max_work, 384, ds41_w1w3_p16a_dyn_smem_bytes<128>(), stream_>>>(
                        mb.act_fp8, mb.act_sc, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                        lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                        d_moe_act_fp8_, d_moe_act_sc_, H, I_rank, witems, d_p16a_num_work_);
                }
            } else if (a4_mt == 64) {
                rt_prefill_moe_w1w3_a4_opt_kernel<64><<<dim3(I_rank / 96, max_tiles), 384, 40960, stream_>>>(
                    mb.act_fp8, mb.act_sc, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
            } else {
                rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I_rank / 96, max_tiles), 384, 57344, stream_>>>(
                    mb.act_fp8, mb.act_sc, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
            }
        } else {
            rt_moe_prefill_w1w3_a4_kernel<128><<<dim3(I_rank / 96, max_tiles), 384, 57344, stream_>>>(
                mb.act_fp8, mb.act_sc, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
        }
        }

        // Mode 2 launches the 576 instances only.
        if (!w2_width_ok(I_rank, false)) return false;

        // Routed W2 at FULL 48 SMs uncontested + L2-hot in-band shared_w2 (ZERO d_shared_out_ DRAM spill!)
        if (use_m96 || use_zipf) {
            rt_moe_build_tiles_seq_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                d_expert_offs_, d_num_active_, a4_mt, 4096,
                d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_);
        }
        const int n_tiles256 = H / 256; // 20
        const int nt_per_band = (mb.m <= 1024) ? 10 : ((mb.m <= 4096) ? 4 : ((mb.m <= 8192) ? 2 : 1));
        const bool band_sh_inline = run_shared && ((I_sh & 31) == 0) &&
                                    ((reinterpret_cast<uintptr_t>(lw.shared_w2.weight) & 15u) == 0u);

        // Pass 16B: Mode 2 Direct-MR W2 Slot-5 TX (consume cluster-agreed plan when present!)
        const auto m2_dmr_plan =
            (pp_agreed_w2_plan_.active && pp_agreed_w2_plan_.mode == ds41::pingpong::PingPongMode::kFullPingPong)
                ? ((mb.idx == 0) ? pp_agreed_w2_plan_.wire_a : pp_agreed_w2_plan_.wire_b)
                : ((use_w2_p13e && !use_l2pin &&
                    ds41::prefill_p16b::env_w2_direct_mr_tx() &&
                    comm_.w2_direct_mr_enabled && comm_.w2_direct_mr_ring_ds != nullptr &&
                    static_cast<bool>(comm_.w2_direct_mr_reserve_tx) &&
                    static_cast<bool>(comm_.w2_direct_mr_signal_tx) &&
                    static_cast<bool>(comm_.w2_direct_mr_wait_reduce) &&
                    d_moe_out_band_ != nullptr)
                       ? ds41::prefill_p16b::plan_w2_direct_mr_bands(
                             mb.m, H, comm_.w2_direct_mr_max_q_bytes, 0, 0,
                             ds41::prefill_p16b::env_w2_direct_mr_bands(), -1, W)
                       : ds41::prefill_p16b::W2DirectMrBandPlan{});
        if (mb.idx == 1) {
            last_prefill_diag_.m1_dmr_valid = m2_dmr_plan.valid ? 1 : 0;
        }
        if (m2_dmr_plan.valid) {
            const int dmr_bands    = m2_dmr_plan.num_bands;
            const int dmr_tpb      = m2_dmr_plan.tiles_per_band;
            const int dmr_bcols    = m2_dmr_plan.band_cols;
            const int dmr_sub_nt   = m2_dmr_plan.sub_nt;
            const int dmr_q_rows   = m2_dmr_plan.q_rows;
            const size_t dmr_q_el  = m2_dmr_plan.q_elems;
            const int dmr_sm_res   = ds41::prefill_p16b::env_w2_overlap_sm_reserve(true);
            const int dmr_ovl_sm   = std::max(1, sm_count - dmr_sm_res);
            const bool m2_discard  = ds41::prefill_p16b::env_w2_band_discard_l2();
            if (pp_prof.active()) {
                auto& g = pp_prof.gates();
                g.w2_dmr_used    = true;
                g.w2_dmr_bands   = dmr_bands;
                g.w2_dmr_sub_nt  = dmr_sub_nt;
                g.w2_dmr_sm_res  = dmr_sm_res;
                g.w2_dmr_discard = m2_discard;
            }
            const auto* ring_ds    = static_cast<const ds41::comm::GpuRingDevState*>(comm_.w2_direct_mr_ring_ds);
            const float* sh_ptr    = nullptr;
            if (run_shared && !band_sh_inline) {
                ds41::pp_prof::ScopeGuard sg_sh(pp_prof, L, ds41::pp_prof::Stage::kW2Shared, stream_);
                if (!check_cuda(launch_linear_fp8_prequant(d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, d_shared_out_, false,
                                                           mb.m, H, I_sh, 0, 0, stream_),
                                "pp M2 dmr shared_w2", err_out)) {
                    return false;
                }
                sh_ptr = d_shared_out_;
            }
            if (!check_cuda(cudaMemsetAsync(d_moe_work_ctr_, 0, 32 * sizeof(uint32_t), stream_),
                            "pp M2 dmr work_ctr memset", err_out)) {
                return false;
            }
            int ctr_idx = 0;
            const bool dmr_lag1 =
                (dmr_bands >= 2) &&
                (dmr_q_el * sizeof(float) > comm_.w2_direct_mr_pairwise_min_bytes);
            const bool use_tma_w2_m2 = (a4_mt == 128) && ds41::prefill_moe_tma::can_use_moe_tma_w2(
                mb.m, H, I_rank, a4_mt, lw.experts.tma_w2_valid,
                ds41::prefill_moe_tma::env_moe_tma_w2_mode(),
                reinterpret_cast<uintptr_t>(d_moe_act_fp8_));
            const bool use_p24a_m2 = (a4_mt == 128) && ds41::prefill_p24a::env_w2_p24a_enabled() && !use_tma_w2_m2;
            const bool use_p24a_fused_sh = ds41::prefill_p24a::can_use_w2_p24a_fused_shared(
                use_p24a_m2, ds41::prefill_p24a::env_w2_p24a_fused_shared(),
                run_shared, band_sh_inline, (sh_ptr != nullptr), 0,
                mb.m, H, I_sh, lw.shared_w2.rows, lw.shared_w2.cols,
                reinterpret_cast<uintptr_t>(d_shared_act_fp8_), reinterpret_cast<uintptr_t>(d_shared_act_sc_),
                reinterpret_cast<uintptr_t>(lw.shared_w2.weight),
                reinterpret_cast<uintptr_t>(lw.shared_w2.scale));
            const bool use_p24a_early_res = ds41::prefill_p24a::can_use_p24a_early_reserve(
                ds41::prefill_p24a::env_w2_p24a_enabled(),
                ds41::prefill_p24a::env_w2_p24a_early_reserve(),
                static_cast<bool>(comm_.w2_direct_mr_reserve_tx_ahead), dmr_bands);
            const size_t p24a_acc_bytes =
                static_cast<size_t>(mb.m) * static_cast<size_t>(std::min(dmr_tpb, dmr_sub_nt)) * 256u * sizeof(float);
            const auto p24a_l2 = ds41::prefill_p24a::env_w2_p24a_enabled()
                ? ds41::prefill_p24a::plan_p24a_l2_pin(
                      p24a_acc_bytes, l2_persist_cur_bytes_, l2_policy_max_win_bytes_,
                      ds41::prefill_p24a::env_w2_p24a_l2pin_mb())
                : ds41::prefill_p24a::P24aL2PinPlan{};

            struct M2DmrTxPoisonGuard {
                const std::function<void()>& poison;
                bool armed = false;
                ~M2DmrTxPoisonGuard() { if (armed && poison) poison(); }
            } m2_dmr_poison_guard{comm_.poison_ring, false};

            m2_dmr_poison_guard.armed = true;
            if (!comm_.w2_direct_mr_reserve_tx(
                    0u, dmr_q_el, m2_dmr_plan.pad_zero_start_elem, m2_dmr_plan.pad_zero_count,
                    mb.sub_out_f32, comm_stream_, m2_dmr_plan.pad_rank_mask) ||
                !check_cuda(cudaEventRecord(sp_w2_tx_ev_[0], comm_stream_), "pp M2 tx_ev[0]", err_out)) {
                if (err_out && err_out->empty()) *err_out = "pp M2 Direct-MR reserve_tx[0] failed";
                return false;
            }
            if (use_p24a_early_res) {
                float* d_local_q_1 = mb.sub_out_f32 + dmr_q_el;
                if (!comm_.w2_direct_mr_reserve_tx_ahead(
                        1u, dmr_q_el, m2_dmr_plan.pad_zero_start_elem, m2_dmr_plan.pad_zero_count,
                        d_local_q_1, comm_stream_, m2_dmr_plan.pad_rank_mask, 2ull) ||
                    !check_cuda(cudaEventRecord(sp_w2_tx_ev_[1], comm_stream_), "pp M2 tx_ev[1] ahead", err_out)) {
                    if (err_out && err_out->empty()) *err_out = "pp M2 Direct-MR reserve_tx_ahead[1] failed";
                    return false;
                }
            }
            {
            StreamL2PolicyGuard p24a_l2_guard(
                stream_,
                p24a_l2.active ? static_cast<void*>(d_moe_out_band_) : nullptr,
                p24a_l2.win_bytes, p24a_l2.pin_bytes, l2_policy_max_win_bytes_);
            for (int bd = 0; bd < dmr_bands; ++bd) {
                const int band_sm = (bd == 0) ? sm_count : dmr_ovl_sm;
                float* d_local_q_b = mb.sub_out_f32 + static_cast<size_t>(bd) * dmr_q_el;
                const int nt_begin = bd * dmr_tpb;
                const int nt_end   = nt_begin + dmr_tpb;
                const uint32_t desc_idx = static_cast<uint32_t>(bd);
                for (int nt0 = nt_begin; nt0 < nt_end; nt0 += dmr_sub_nt) {
                    const int cur_nt = std::min(dmr_sub_nt, nt_end - nt0);
                    if (band_sh_inline && !use_p24a_fused_sh) {
                        ds41::pp_prof::ScopeGuard sg_sh(pp_prof, L, ds41::pp_prof::Stage::kW2Shared, stream_);
                        if (!launch_shared_w2_band(
                                lw, d_shared_act_fp8_, d_shared_act_sc_, d_moe_out_band_,
                                mb.m, cur_nt * 256, nt0 * 256, cur_nt * 256)) {
                            return false;
                        }
                    }
                    if (nt0 == nt_begin) {
                        ds41::pp_prof::ScopeGuard sg_txw(
                            pp_prof, L,
                            (bd == 0) ? ds41::pp_prof::Stage::kW2WaitTx0 : ds41::pp_prof::Stage::kW2WaitTxN,
                            stream_);
                        if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[bd], 0), "pp M2 wait tx_ev", err_out)) {
                            return false;
                        }
                    }
                    ds41::pp_prof::ScopeGuard sg_rw2(pp_prof, L, ds41::pp_prof::Stage::kW2Routed, stream_);
                    uint32_t* ctr_ptr = d_moe_work_ctr_ + (ctr_idx++);
                    if (a4_mt == 64) {
                        if (m2_discard) {
                            rt_prefill_moe_w2_p16b_kernel<64, false, true, true><<<band_sm, 512, 49152, stream_>>>(
                                d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, band_sh_inline, cur_nt,
                                ring_ds, desc_idx, dmr_q_rows, 0, 0, 0);
                        } else {
                            rt_prefill_moe_w2_p16b_kernel<64, false, true, false><<<band_sm, 512, 49152, stream_>>>(
                                d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, band_sh_inline, cur_nt,
                                ring_ds, desc_idx, dmr_q_rows, 0, 0, 0);
                        }
                    } else if (use_p24a_m2) {
                        if (m2_discard) {
                            if (use_p24a_fused_sh) {
                                rt_prefill_moe_w2_p24a_kernel<true, true><<<band_sm, 512, 65536, stream_>>>(
                                    d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                    d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    nullptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                    H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, false, cur_nt,
                                    ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, nullptr, 0, mb.m, -1, 0,
                                    d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2.weight, lw.shared_w2.scale, mb.m);
                            } else {
                                rt_prefill_moe_w2_p24a_kernel<true, false><<<band_sm, 512, 65536, stream_>>>(
                                    d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                    d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                    H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, band_sh_inline, cur_nt,
                                    ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, nullptr, 0, mb.m);
                            }
                        } else {
                            if (use_p24a_fused_sh) {
                                rt_prefill_moe_w2_p24a_kernel<false, true><<<band_sm, 512, 65536, stream_>>>(
                                    d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                    d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    nullptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                    H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, false, cur_nt,
                                    ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, nullptr, 0, mb.m, -1, 0,
                                    d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2.weight, lw.shared_w2.scale, mb.m);
                            } else {
                                rt_prefill_moe_w2_p24a_kernel<false, false><<<band_sm, 512, 65536, stream_>>>(
                                    d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                    d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                    H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, band_sh_inline, cur_nt,
                                    ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, nullptr, 0, mb.m);
                            }
                        }
                    } else {
                        if (m2_discard) {
                            if (!use_tma_w2_m2 || !ds41::prefill_moe_tma::launch_prefill_moe_w2_tma<false, true, true, 0>(
                                    d_moe_act_fp8_, d_moe_act_sc_, static_cast<size_t>(mb.m) * kTopK,
                                    d_expert_rows_, d_pair_slot_, d_expert_offs_, d_active_exp_,
                                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_tmaps, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    lw.experts.w2_stack_tmap, lw.experts.w2_stack_valid,
                                    sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                    band_sm, H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, band_sh_inline, cur_nt,
                                    ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, -1, stream_)) {
                                rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<band_sm, 512, 65536, stream_>>>(
                                    d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                    d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                    H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, band_sh_inline, cur_nt,
                                    ring_ds, desc_idx, dmr_q_rows, 0, 0, 0);
                            }
                        } else {
                            if (!use_tma_w2_m2 || !ds41::prefill_moe_tma::launch_prefill_moe_w2_tma<false, true, false, 0>(
                                    d_moe_act_fp8_, d_moe_act_sc_, static_cast<size_t>(mb.m) * kTopK,
                                    d_expert_rows_, d_pair_slot_, d_expert_offs_, d_active_exp_,
                                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_tmaps, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    lw.experts.w2_stack_tmap, lw.experts.w2_stack_valid,
                                    sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                    band_sm, H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, band_sh_inline, cur_nt,
                                    ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, -1, stream_)) {
                                rt_prefill_moe_w2_p16b_kernel<128, false, true, false><<<band_sm, 512, 65536, stream_>>>(
                                    d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                    d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                    H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, band_sh_inline, cur_nt,
                                    ring_ds, desc_idx, dmr_q_rows, 0, 0, 0);
                            }
                        }
                    }
                }
                if (!check_cuda(cudaGetLastError(), "pp M2 W2 producer launch", err_out)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    return false;
                }
                if (!check_cuda(cudaEventRecord(sp_w2_ev_[bd], stream_), "pp M2 w2_ev", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(comm_stream_, sp_w2_ev_[bd], 0), "pp M2 comm wait w2_ev", err_out)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    return false;
                }
                ++comm_seq_;
                {
                ds41::pp_prof::ScopeGuard sg_cw2(pp_prof, L, ds41::pp_prof::Stage::kCommW2Rs, comm_stream_);
                if (!comm_.w2_direct_mr_signal_tx(dmr_q_el, comm_stream_, desc_idx)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    if (err_out) *err_out = "pp M2 Direct-MR signal_tx failed";
                    return false;
                }
                if (use_p24a_early_res) {
                    if (bd + 2 < dmr_bands) {
                        float* d_local_q_ahead = mb.sub_out_f32 + static_cast<size_t>(bd + 2) * dmr_q_el;
                        if (!comm_.w2_direct_mr_reserve_tx_ahead(
                                static_cast<uint32_t>(bd + 2), dmr_q_el,
                                m2_dmr_plan.pad_zero_start_elem, m2_dmr_plan.pad_zero_count,
                                d_local_q_ahead, comm_stream_, m2_dmr_plan.pad_rank_mask, 2ull) ||
                            !check_cuda(cudaEventRecord(sp_w2_tx_ev_[bd + 2], comm_stream_), "pp M2 tx_ev ahead", err_out)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            if (err_out && err_out->empty()) *err_out = "pp M2 Direct-MR reserve_tx_ahead failed";
                            return false;
                        }
                    }
                } else if (bd + 1 < dmr_bands) {
                    float* d_local_q_next = mb.sub_out_f32 + static_cast<size_t>(bd + 1) * dmr_q_el;
                    if (!comm_.w2_direct_mr_reserve_tx(
                            static_cast<uint32_t>(bd + 1), dmr_q_el,
                            m2_dmr_plan.pad_zero_start_elem, m2_dmr_plan.pad_zero_count,
                            d_local_q_next, comm_stream_, m2_dmr_plan.pad_rank_mask) ||
                        !check_cuda(cudaEventRecord(sp_w2_tx_ev_[bd + 1], comm_stream_), "pp M2 tx_ev", err_out)) {
                        if (comm_.poison_ring) comm_.poison_ring();
                        if (err_out && err_out->empty()) *err_out = "pp M2 Direct-MR reserve_tx failed";
                        return false;
                    }
                }
                if (!dmr_lag1) {
                    if (!comm_.w2_direct_mr_wait_reduce(
                            d_local_q_b,
                            reinterpret_cast<uint16_t*>(use_skip_h4b ? mb.ffn_sub_out_bf16 : mb.sub_out_bf16),
                            nullptr,
                            dmr_q_el, H, dmr_bcols, bd * dmr_bcols, 0, comm_stream_, 0ull)) {
                        if (comm_.poison_ring) comm_.poison_ring();
                        if (err_out) *err_out = "pp M2 Direct-MR wait_reduce failed";
                        return false;
                    }
                } else if (bd > 0) {
                    float* d_local_q_prev = mb.sub_out_f32 + static_cast<size_t>(bd - 1) * dmr_q_el;
                    if (!comm_.w2_direct_mr_wait_reduce(
                            d_local_q_prev,
                            reinterpret_cast<uint16_t*>(use_skip_h4b ? mb.ffn_sub_out_bf16 : mb.sub_out_bf16),
                            nullptr,
                            dmr_q_el, H, dmr_bcols, (bd - 1) * dmr_bcols, 0, comm_stream_, 1ull)) {
                        if (comm_.poison_ring) comm_.poison_ring();
                        if (err_out) *err_out = "pp M2 Direct-MR wait_reduce(lag1) failed";
                        return false;
                    }
                }
                }
            }
            }
            if (dmr_lag1) {
                ds41::pp_prof::ScopeGuard sg_cw2(pp_prof, L, ds41::pp_prof::Stage::kCommW2Rs, comm_stream_);
                const int last_bd = dmr_bands - 1;
                float* d_local_q_last = mb.sub_out_f32 + static_cast<size_t>(last_bd) * dmr_q_el;
                if (!comm_.w2_direct_mr_wait_reduce(
                        d_local_q_last,
                        reinterpret_cast<uint16_t*>(use_skip_h4b ? mb.ffn_sub_out_bf16 : mb.sub_out_bf16),
                        nullptr,
                        dmr_q_el, H, dmr_bcols, last_bd * dmr_bcols, 0, comm_stream_, 0ull)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    if (err_out) *err_out = "pp M2 Direct-MR wait_reduce(drain) failed";
                    return false;
                }
            }
            if (!check_cuda(cudaEventRecord(mb.ev_w2_rs, comm_stream_), "pp M2 dmr w2_rs done", err_out)) {
                return false;
            }
            m2_dmr_poison_guard.armed = false;
            out_rs_launched = true;
            return true;
        }

        if (pp_prof.active()) pp_prof.gates().fallback_w2_calls++;
        if (!check_cuda(cudaMemsetAsync(d_moe_work_ctr_, 0, 20 * sizeof(uint32_t), stream_),
                        "pp M2 staged work_ctr memset", err_out)) {
            return false;
        }
        int ctr_idx = 0;
        bool used_cyc_band = false;
        size_t cyc_band_bytes = 0u;
        for (int nt0 = 0; nt0 < n_tiles256; nt0 += nt_per_band) {
            const int cur_nt = std::min(nt_per_band, n_tiles256 - nt0);
            if (band_sh_inline) {
                ds41::pp_prof::ScopeGuard sg_sh(pp_prof, L, ds41::pp_prof::Stage::kW2Shared, stream_);
                if (!check_cuda(launch_linear_fp8_prequant(
                                    d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, mb.sub_out_f32 + nt0 * 256, false,
                                    mb.m, cur_nt * 256, I_sh, nt0 * 256, 0, stream_,
                                    1, 0, 0, H, 0, 0, nullptr, nullptr, /*c_evict_last=*/true, false),
                                "pp M2 staged shared_w2", err_out)) {
                    return false;
                }
            }
            ds41::pp_prof::ScopeGuard sg_rw2(pp_prof, L, ds41::pp_prof::Stage::kW2Routed, stream_);
            if (use_l2pin) {
                const int grp = std::min(4, ds41_w2_p15l_nt_group(mb.m, cur_nt, 256, 0));
                const size_t band_pin_bytes = static_cast<size_t>(mb.m) * static_cast<size_t>(grp) * 256u * sizeof(float);
                used_cyc_band = true;
                if (band_pin_bytes > cyc_band_bytes) cyc_band_bytes = band_pin_bytes;
                ensure_w2_l2_pin_limit(band_pin_bytes);
                StreamL2PolicyGuard l2_pin(stream_, d_moe_out_band_, band_pin_bytes,
                                           l2_persist_cur_bytes_, l2_policy_max_win_bytes_);
                if (a4_mt == 64) {
                    rt_prefill_moe_w2_p15l_ldmat_kernel<64, 256, false, false>
                        <<<sm_count, 512, ds41_w2_p15l_smem_bytes<64, 256, false>(), stream_>>>(
                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                        d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                        nullptr, d_moe_out_band_, d_moe_ticket_, mb.sub_out_f32, d_moe_work_ctr_ + (ctr_idx++),
                        H, nt0, cur_nt, H, 0, band_sh_inline, grp);
                } else {
                    rt_prefill_moe_w2_p15l_ldmat_kernel<128, 256, false, false>
                        <<<sm_count, 512, ds41_w2_p15l_smem_bytes<128, 256, false>(), stream_>>>(
                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                        d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                        nullptr, d_moe_out_band_, d_moe_ticket_, mb.sub_out_f32, d_moe_work_ctr_ + (ctr_idx++),
                        H, nt0, cur_nt, H, 0, band_sh_inline, grp);
                }
            } else if (use_w2_p13e) {
                if (a4_mt == 64) {
                    rt_prefill_moe_w2_p13e_kernel<64, true><<<sm_count, 512, 49152, stream_>>>(
                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                        d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                        nullptr, d_moe_out_band_, d_moe_ticket_, mb.sub_out_f32, d_moe_work_ctr_ + (ctr_idx++),
                        H, nt0, cur_nt, H, 0, band_sh_inline);
                } else {
                    rt_prefill_moe_w2_p13e_kernel<128, true><<<sm_count, 512, 65536, stream_>>>(
                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                        d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                        nullptr, d_moe_out_band_, d_moe_ticket_, mb.sub_out_f32, d_moe_work_ctr_ + (ctr_idx++),
                        H, nt0, cur_nt, H, 0, band_sh_inline);
                }
            } else {
                rt_prefill_moe_w2_c4_opt_kernel<128, true><<<sm_count, 512, 65536, stream_>>>(
                    d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                    d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                    nullptr, d_moe_out_band_, d_moe_ticket_, mb.sub_out_f32, d_moe_work_ctr_ + (ctr_idx++),
                    H, nt0, cur_nt, H, 0, band_sh_inline);
            }
        }
        if (use_discard) {
            ds41::prefill_p15o::launch_p15o_discard_dead_moe_buffers(
                used_cyc_band ? d_moe_out_band_ : nullptr,
                used_cyc_band ? cyc_band_bytes : 0u,
                nullptr, 0u,
                d_moe_act_fp8_, static_cast<size_t>(mb.m) * static_cast<size_t>(kTopK) * static_cast<size_t>(I_rank),
                stream_);
        }
        return true;
    };

    // Entry hook of a range that does not start at layer 0 (the single-batch path folds here too).
    if (start_layer > 0 && glp_hc_fold_layer_active(start_layer - 1) &&
        (!glp_fold_rows(mbA, start_layer - 1) || !glp_fold_rows(mbB, start_layer - 1))) {
        return false;
    }

    // Main Ping-Pong Layer Loop [start_layer, end_layer)
    for (int L = start_layer; L < end_layer; ++L) {
        // DS41_PREFILL_SLICE: the open FFN post-update of layer L-1 (attention and FFN outputs, both
        // Sinkhorn banks) is live here for A and B. use_skip_h4b means d_h4_b_ holds nothing.
        if (L > start_layer && use_skip_h4b && prefill_slice_due(L)) {
            const size_t m = static_cast<size_t>(M);
            const size_t sub_bytes = static_cast<size_t>(std::min(Ma_sp_stride + Mb_sp_stride,
                                                                  sp_stride(cfg_.max_batch_tokens))) * H * sizeof(__nv_bfloat16);
            std::vector<PrefillLiveRegion> live;
            for (const MbView* mb : {&mbA, &mbB}) {
                live.push_back({mb->h4_a, static_cast<size_t>(mb->m_sp) * kHcMult * H * sizeof(__nv_bfloat16),
                                d_h4_a_, ds41::prefill_slice::kH4RowBytes});
            }
            live.push_back({d_pre_mix_a_, m * kHcMult * sizeof(float), d_pre_mix_a_, kHcMult * sizeof(float)});
            live.push_back({d_pre_mix_b_, m * kHcMult * sizeof(float), d_pre_mix_b_, kHcMult * sizeof(float)});
            live.push_back({d_hc_mixes_, m * 24u * sizeof(float), d_hc_mixes_, 24u * sizeof(float)});
            live.push_back({d_hc_post_, m * kHcMult * sizeof(float), d_hc_post_, kHcMult * sizeof(float)});
            live.push_back({d_hc_comb_, m * 16u * sizeof(float), d_hc_comb_, 16u * sizeof(float)});
            live.push_back({d_mhc_rsqrt_, m * sizeof(float), d_mhc_rsqrt_, sizeof(float)});
            live.push_back({d_sub_out_bf16_, sub_bytes, d_sub_out_bf16_, 0u});           // SP only
            live.push_back({d_sub_out_band_bf16_, sub_bytes, d_sub_out_band_bf16_, 0u}); // SP only
            append_prefill_common_live(M, live);
            if (!prefill_slice_point(L, M, live, err_out)) return false;
            p21b_hilo_cached_src = nullptr; // shared weight scratch: split the next hc_fn again
        }
        ds41::pp_prof::ScopeGuard sg_layer(pp_prof, L, ds41::pp_prof::Stage::kLayerWall, stream_);
        const LayerWeights& lw = weights_->layer(L);
        const bool has_prev = (L > start_layer);
        const bool is_last  = (L + 1 == end_layer);
        const bool eng_layer = is_engram_layer(L) && lw.engram.valid() && static_cast<bool>(engram_.fetch_rows);

        bool prev_closed = false;
        if (eng_layer) {
            // Close previous layer FFN post-update for BOTH A and B before Engram (zero RoCE overlap with Engram!)
            if (has_prev) {
                if (!run_mb_prev_ffn_post_and_attn_pre(mbA, L, true, false, /*next_is_engram=*/true) ||
                    !run_mb_prev_ffn_post_and_attn_pre(mbB, L, true, false, /*next_is_engram=*/true)) {
                    return false;
                }
                prev_closed = true;
            }
            ds41::pp_prof::ScopeGuard sg_eng(pp_prof, L, ds41::pp_prof::Stage::kEngram, stream_);
            if (!run_engram_layer(L, slot_ids, token_ids, positions, Ma, d_h4_a_, err_out,
                                  true, static_cast<int>(mbA.ro_local), Ma_sp,
                                  static_cast<int>(mbA.off)) ||
                !run_engram_layer(L, slot_ids + Ma, token_ids + Ma, positions + Ma, Mb,
                                  d_h4_a_ + static_cast<size_t>(Ma) * kHcMult * H, err_out,
                                  true, static_cast<int>(mbB.ro_local), Mb_sp,
                                  static_cast<int>(mbB.off))) {
                return false;
            }
        }

        const bool run_shared = (!lw.shared_replicated) || (R == 0);
        if (enc_cqsp64_needs_lazy_gather_ && L < kNumEncoderLayers && env_enc_cqsp64()) {
            bool cqsp_fatal = false;
            (void)ensure_enc_cqsp64_sharded_gathered(err_out, &cqsp_fatal);
            if (cqsp_fatal) return false;
        }
        const bool use_enc_cqsp64_L = pp_layer_uses_cqsp64(L, Ma, Mb);
        if (!tp_policy_.even_sp_a2a && !use_enc_cqsp64_L) {
            // The wo_a all-to-all below has equal shares of 2 groups; three ranks own 3, 3 and 2.
            if (err_out) *err_out = "ping-pong prefill on three ranks needs CQSP-64 in layer " + std::to_string(L);
            return false;
        }

        // Decide before either router can suppress its contiguous activation write.
        // M96 and Zipf require the legacy CSR/activation layout in Mode 1.
        const int I_rank_L = lw.experts.inter_per_rank;
        const int I_sh_L   = lw.shared_w1.rows;
        // Preserve explicit L2-pin/TMA, CDFP16 and legacy pair-plane plans.
        const bool resw2 = resw2_ready_ && use_w2_p13e && !env_prefill_w2_l2pin() &&
            prefill_moe_tma::env_moe_tma_w2_mode() <= 0 && !cdf.valid &&
            (!reuse.valid || reuse.native_p24a) && d_moe_out_band_ && d_moe_ticket_ && d_moe_work_ctr_ &&
            prefill_p42a::eligible(resw2_ready_, static_cast<int>(mode), env_batch_invariant_exact(),
                                   M, H, I_rank_L, reinterpret_cast<uintptr_t>(d_moe_act_fp8_),
                                   reinterpret_cast<uintptr_t>(d_moe_act_sc_));
        if (pp_prof.active()) pp_prof.gates().resw2_layers += resw2;
        auto launch_resw2 = [&](int blocks, prefill_p42a::Band band, prefill_p42a::Output out,
                                const int32_t* starts, const int32_t* ends = nullptr, int token_base = 0) {
            const prefill_p42a::Inputs in{
                d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                starts, ends, d_active_exp_, token_base,
                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs};
            return check_cuda(prefill_p42a::launch(in, out, band, blocks, stream_), "resident W2", err_out);
        };
        const bool m1_p15q_ok = needs_band_stitch && env_prefill_opt_enabled() &&
                                (env_batch_invariant_exact() == 0 || M > 1024);
        const bool m1_use_m96 = m1_p15q_ok && env_prefill_w1w3_m96() && M >= 1024 &&
                                (I_rank_L % 192 == 0) && (H % 128 == 0);
        const bool m1_use_zipf = m1_p15q_ok && env_w2_zipf_interleave() && M >= 128;
        const bool packed_csr_ok = d_expert_mid_ && d_moe_out_band_ && !m1_use_m96 && !m1_use_zipf;
        const bool direct_w1w3_L = (is_hybrid_16k || mode1_direct) && packed_csr_ok &&
            env_prefill_opt_enabled() && ds41::prefill_moe_tma::can_use_moe_tma_w1w3(
                M, H, I_rank_L, lw.experts.tma_w1w3_valid, false,
                ds41::prefill_moe_tma::env_moe_tma_w1w3_mode(),
                reinterpret_cast<uintptr_t>(mbA.moe_ag_buf),
                reinterpret_cast<uintptr_t>(mbA.moe_ag_buf) + ds41::prefill_p21b::kMoeAgScaleOffset,
                128);
        const bool sh_strided_ok_L = (!run_shared) || (
            p13d_on && (Ma > 128) && (Mb > 128) &&
            (env_batch_invariant_exact() == 0 || (Ma > 1024 && Mb > 1024)) &&
            ((H & 63) == 0) && ((I_sh_L & 63) == 0) &&
            (((reinterpret_cast<uintptr_t>(lw.shared_w1.scale) |
               reinterpret_cast<uintptr_t>(lw.shared_w3.scale)) & 1u) == 0u));
        const bool use_zero_unpack_L = ds41::prefill_p21b::should_use_zero_unpack(
            ds41::prefill_p21b::env_prefill_zero_unpack(),
            use_direct_moe_ag, is_hybrid_16k, direct_w1w3_L, sh_strided_ok_L,
            Ma, Mb, H,
            reinterpret_cast<uintptr_t>(mbA.moe_ag_buf),
            reinterpret_cast<uintptr_t>(mbB.moe_ag_buf), mode1_direct, packed_csr_ok);

        const uint8_t* unified_x = use_zero_unpack_L ? mbA.moe_ag_buf : d_act_fp8_;
        const uint8_t* unified_sc = use_zero_unpack_L
            ? mbA.moe_ag_buf + ds41::prefill_p21b::kMoeAgScaleOffset : d_act_scale_;
        namespace p24d = ds41::prefill_w1w3_p24d;
        const bool unified_p24d = !is_mode2 && p24d::can_use_w1w3_p24d(
            M, H, I_rank_L, lw.experts.tma_w1w3_valid, m1_use_zipf, p24d::env_w1w3_p24d_mode(),
            reinterpret_cast<uintptr_t>(unified_x), reinterpret_cast<uintptr_t>(unified_sc),
            d_p16a_work_items_ && d_p16a_num_work_, p16a_work_cap_);
        const bool sized_p24d = unified_p24d && p24d::use_sized_queues(
            M, I_rank_L, p16a_work_cap_, p24d::env_p24d_mtile_reuse(),
            ds41::p41h::request_encoder_sized(M,
                mode == ds41::pingpong::PingPongMode::kAttnPingPongUnifiedMoe));
        const bool scan_p24d = unified_p24d && use_zero_unpack_L &&
            env_flag_with_alias("DS41_PP_P24D_SCAN", nullptr, true);
        const bool p43a = unified_p24d && p24d::env_w1w3_p43a() &&
            p24d::use_p43a(M, H, I_rank_L, p24d::env_p24d_mtile_reuse(), p24d::env_w1w3_p24d_grp(), -1);
        const bool pipe_single = p24d::use_w1w3_pipe_single(
            w1w3_pipe_single_, M, scan_p24d, p43a, sized_p24d, w1w3_pipe_ready_,
            lw.experts.d_w1_pipe_tmaps && lw.experts.d_w3_pipe_tmaps, p16a_work_cap_, sm_count_, I_rank_L);
        // P24D consumes its own queues. Only split W2 can dispense with
        // the joint M128 table. B borrows the idle CED dense table.
        const bool split_scan = ds41::p41h::split_scan(
            M, is_hybrid_16k, scan_p24d, reuse.valid || cdf.valid) &&
            env_flag_with_alias("DS41_PP_P41H_SPLIT_SCAN", nullptr, false);
        if (pp_prof.active()) pp_prof.gates().packed_layers += use_zero_unpack_L;
        const auto local_b = ds41::pingpong::local_b_rows(Mb, R,
            run_shared && use_zero_unpack_L && is_hybrid_16k && comm_.allgather_skips_inplace_self &&
            env_flag_with_alias("DS41_PP_LOCAL_B", nullptr,
                ds41::pingpong::local_b_default(W, reuse.native_p24a, p39e_overlap)), W);
        auto shared_packed_b = [&](int first, int count) {
            if (count <= 0) return;
            const auto* x = mbB.moe_ag_buf + size_t(first) * kPpMoeAgRowBytes;
            launch_shared_w1w3(
                lw, x, x + ds41::prefill_p21b::kMoeAgScaleOffset,
                d_shared_act_fp8_ + size_t(Ma + first) * I_sh_L,
                d_shared_act_sc_ + size_t(Ma + first) * (I_sh_L / 32), count,
                kPpMoeAgRowBytes, kPpMoeAgRowBytes);
        };

        // Called only after both AG completion events. CSR always sees
        // all real rows, even when the local B shard was computed early.
        auto launch_unified_b_and_csr = [&](int a4_mt) {
            int32_t* d_csr_blk_a = reinterpret_cast<int32_t*>(d_moe_out_band_);
            int32_t* d_csr_blk_b = d_csr_blk_a ? d_csr_blk_a + kP16aCsrBlocks * kNumRoutedExperts : nullptr;
            const int n_pairs_a = Ma * kTopK;
            const int n_pairs_b = Mb * kTopK;
            if (use_zero_unpack_L) {
                if (run_shared) {
                    shared_packed_b(0, local_b.first);
                    const int end = local_b.first + local_b.count;
                    shared_packed_b(end, Mb - end);
                }
                rt_moe_pack_csr_hist_ab_packed_kernel<<<kP16aCsrBlocks, 256, 0, stream_>>>(
                    mbA.moe_ag_buf, n_pairs_a, mbB.moe_ag_buf, n_pairs_b,
                    ds41::prefill_p21b::kMoeAgRowBytes, ds41::prefill_p21b::kMoeAgEidsOffset,
                    d_csr_blk_a, d_csr_blk_b);
                auto scan = [&](auto split_tables, auto inter_w) {
                    const p24d::CsrWork96T<decltype(inter_w)::value> work{
                        scan_p24d ? static_cast<p24d::P24dWorkItem*>(d_p16a_work_items_) : nullptr,
                        d_p16a_num_work_, p24d::compute_n_tiles_192(I_rank_L), p16a_work_cap_,
                        scan_p24d && p24d::env_p24d_mtile_reuse(), sized_p24d, -1, p24d::env_w1w3_p24d_grp(), p43a};
                    rt_moe_pack_csr_scan_ab_kernel<decltype(split_tables)::value>
                        <<<1, kNumRoutedExperts, 0, stream_>>>(
                            d_csr_blk_a, d_csr_blk_b, d_active_exp_, d_expert_offs_, d_expert_mid_, d_num_active_,
                            a4_mt, 4096, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, d_moe_work_ctr_, work,
                            d_moe_dense_tile_ei_, d_moe_dense_tile_moff_, d_moe_num_dense_tiles_);
                };
                ds41::prefill_moe::with_tile_width(I_rank_L, [&](auto inter_w) {
                    if (split_scan) scan(std::true_type{}, inter_w);
                    else scan(std::false_type{}, inter_w);
                });
                rt_moe_pack_csr_scatter_ab_packed_kernel<<<kP16aCsrBlocks, 256, 0, stream_>>>(
                    mbA.moe_ag_buf, n_pairs_a, mbB.moe_ag_buf, n_pairs_b, Ma,
                    ds41::prefill_p21b::kMoeAgRowBytes, ds41::prefill_p21b::kMoeAgEidsOffset,
                    ds41::prefill_p21b::kMoeAgRwOffset,
                    d_csr_blk_a, d_csr_blk_b, d_expert_rows_, d_pair_rw_, nullptr, d_pair_slot_);
            } else {
                uint8_t* b_moe_fp8 = d_act_fp8_ + static_cast<size_t>(Ma) * H;
                uint8_t* b_moe_sc  = d_act_scale_ + static_cast<size_t>(Ma) * (H / 32);
                const unsigned int ub = static_cast<unsigned int>(
                    std::min<size_t>(96u, (static_cast<size_t>(Mb) * kPpMoeAgRowU4 + 255u) / 256u));
                rt_sp_unpack_moe_ag_kernel<<<ub, 256, 0, stream_>>>(
                    mbB.moe_ag_buf, b_moe_fp8, b_moe_sc, mbB.eids, mbB.rw, Mb, Mb_sp_stride, /*self_rank=*/-1, kPpMoeAgRowU4);
                if (run_shared) {
                    launch_shared_w1w3(lw, b_moe_fp8, b_moe_sc,
                                       d_shared_act_fp8_ + static_cast<size_t>(Ma) * I_sh_L,
                                       d_shared_act_sc_ + static_cast<size_t>(Ma) * (I_sh_L / 32), Mb);
                }
                if (!is_hybrid_16k) {
                    pp_csr_pack_for(d_router_eids_, d_router_rw_, M, I_rank_L, false);
                    return;
                }
                rt_moe_pack_csr_hist_ab_kernel<<<kP16aCsrBlocks, 256, 0, stream_>>>(
                    mbA.eids, n_pairs_a, mbB.eids, n_pairs_b, d_csr_blk_a, d_csr_blk_b);
                rt_moe_pack_csr_scan_ab_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                    d_csr_blk_a, d_csr_blk_b, d_active_exp_, d_expert_offs_, d_expert_mid_, d_num_active_,
                    a4_mt, 4096, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, d_moe_work_ctr_);
                rt_moe_pack_csr_scatter_ab_kernel<<<kP16aCsrBlocks, 256, 0, stream_>>>(
                    mbA.eids, mbA.rw, n_pairs_a, mbB.eids, mbB.rw, n_pairs_b, Ma,
                    d_csr_blk_a, d_csr_blk_b, d_expert_rows_, d_pair_rw_, nullptr, d_pair_slot_);
            }
        };

        // P24D and its TMA fallback both accept split, strided input.
        // Called after stream_ has waited for mbB.ev_comm, the last entry of comm_stream_ so far.
        auto launch_unified_tma_w1w3 = [&](int max_tiles, int a4_mt) -> bool {
            const uint8_t* x_fp8 = unified_x;
            const uint8_t* x_sc = unified_sc;
            const uint8_t* x_b = use_zero_unpack_L ? mbB.moe_ag_buf : nullptr;
            const int split_m = use_zero_unpack_L ? Ma : 0;
            const int stride = use_zero_unpack_L ? kPpMoeAgRowBytes : 0;
            if (unified_p24d) {
                if (pp_prof.active()) {
                    auto& g = pp_prof.gates();
                    ++g.p24d_layers;
                    g.p24d_scan_layers += scan_p24d;
                    g.p24d_sized_layers += sized_p24d;
                    g.split_scan_layers += split_scan;
                    g.p24d_ws_layers += !pipe_single && p24d::should_use_ws_variant(M, p24d::env_w1w3_p24d_ws_mode());
                    g.w1w3_pipe_layers += pipe_single;
                    g.p24d_stack_layers += lw.experts.w1w3_stack_valid && (I_rank_L % 96 == 0);
                }
                if (pipe_single) {
                    // The kernel holds all SMs until its queue is empty. Every AllGather has finished, and
                    // later work on comm_stream_ (Mode 1 and coupled Mode 4 reserve TX band 0 there at once)
                    // waits for the end of the pass: no high-priority kernel may get stuck behind it.
                    return check_cuda(p24d::launch_prefill_moe_w1w3_pipe(
                               p24d::single_chunk_split(mbA.moe_ag_buf, mbB.moe_ag_buf, Ma, M, kPpMoeAgRowBytes),
                               d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                               d_p16a_work_items_, d_p16a_num_work_, p16a_work_cap_,
                               lw.experts.d_w1_ptrs, lw.experts.d_w3_ptrs,
                               lw.experts.d_s1_ptrs, lw.experts.d_s1_offs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                               lw.experts.d_w1_pipe_tmaps, lw.experts.d_w3_pipe_tmaps,
                               d_moe_act_fp8_, d_moe_act_sc_, I_rank_L, sm_count_, stream_), "pp W1/W3 pipe", err_out) &&
                           check_cuda(cudaEventRecord(mbB.ev_ready, stream_), "pp W1/W3 pipe done", err_out) &&
                           check_cuda(cudaStreamWaitEvent(comm_stream_, mbB.ev_ready, 0), "pp comm wait W1/W3 pipe", err_out);
                }
                ds41::prefill_w1w3_p24d::launch_prefill_moe_w1w3_p24d(
                    x_fp8, x_sc, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    d_num_active_, d_p16a_work_items_, d_p16a_num_work_, p16a_work_cap_, M,
                    lw.experts.d_w1_tmaps, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_tmaps, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    lw.experts.w1_stack_tmap, lw.experts.w3_stack_tmap, lw.experts.w1w3_stack_valid,
                    d_moe_act_fp8_, d_moe_act_sc_, H, I_rank_L, stream_, x_b, split_m, stride, -2, scan_p24d, sized_p24d, -1, prime_tma, p43a);
            } else {
                ds41::prefill_moe_tma::launch_prefill_moe_w1w3_tma(
                    x_fp8, x_sc,
                    d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, max_tiles, a4_mt,
                    lw.experts.d_w1_tmaps, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_tmaps, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    lw.experts.w1_stack_tmap, lw.experts.w3_stack_tmap, lw.experts.w1w3_stack_valid,
                    d_moe_act_fp8_, d_moe_act_sc_, H, I_rank_L, stream_, x_b, split_m, stride);
            }
            return true;
        };

        if (use_enc_cqsp64_L) {
            ++last_prefill_diag_.cqsp64_layers;
            if (pp_prof.active()) pp_prof.gates().cqsp64_layers++;
            // Pass 15M Encoder L0..L19 CQSP-64 Ping-Pong:
            //   - 4.45x smaller kv_ag (528 B/row MXFP8; qr_fp8 stays 100% local!)
            //   - ZERO wo_a2a (COMM3 & COMM5 completely deleted!)
            //   - Local-pair 356 B comp_kv + 0 topk AG on L2, L8, L14!
            if (!run_mb_prev_ffn_post_and_attn_pre(mbA, L, has_prev, prev_closed, false)) return false;
            if (!run_mb_qkv_pack_cqsp64(mbA, L)) return false;
            if (!check_cuda(cudaEventRecord(mbA.ev_ready, stream_), "pp cq A kv ready", err_out) ||
                !check_cuda(cudaStreamWaitEvent(comm_stream_, mbA.ev_ready, 0), "pp comm wait cq A kv", err_out)) {
                return false;
            }
            {
                ds41::pp_prof::ScopeGuard sg_c(pp_prof, L, ds41::pp_prof::Stage::kCommKvAg, comm_stream_);
                if (swa_bnd_plan_a.valid) {
                    const uint8_t* tx_tail = mbA.qkv_ag_buf +
                        static_cast<size_t>(swa_bnd_plan_a.rank_tail0[R]) * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes;
                    uint8_t* rx_bnd = mbA.qkv_ag_buf + swa_bnd_plan_a.scratch_off;
                    if (!run_sp_swa_boundary_exchange(tx_tail, rx_bnd, swa_bnd_plan_a.quarter_bytes, comm_stream_, err_out) ||
                        !check_cuda(ds41::prefill_cqsp64::launch_swa_boundary_scatter_mxfp8(
                                        rx_bnd, mbA.qkv_ag_buf, R, mbA.m, Ma_sp_stride, comm_stream_, W),
                                    "pp cq A swa bnd scatter", err_out)) {
                        return false;
                    }
                    ++last_prefill_diag_.swa_boundary_ag_calls;
                    if (pp_prof.active()) pp_prof.gates().swa_boundary_ag_calls++;
                } else {
                    const size_t kv_q_a = static_cast<size_t>(Ma_sp_stride) * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes;
                    if (!run_sp_allgather_bytes(mbA.qkv_ag_buf + static_cast<size_t>(R) * kv_q_a,
                                                mbA.qkv_ag_buf, kv_q_a, comm_stream_, err_out)) {
                        return false;
                    }
                }
                if (!check_cuda(cudaEventRecord(mbA.ev_comm, comm_stream_), "pp cq A kv done", err_out)) return false;
            }

            if (!run_mb_prev_ffn_post_and_attn_pre(mbB, L, has_prev, prev_closed, false)) return false;
            if (!run_mb_qkv_pack_cqsp64(mbB, L)) return false;
            if (!check_cuda(cudaEventRecord(mbB.ev_ready, stream_), "pp cq B kv ready", err_out) ||
                !check_cuda(cudaStreamWaitEvent(comm_stream_, mbB.ev_ready, 0), "pp comm wait cq B kv", err_out)) {
                return false;
            }
            {
                ds41::pp_prof::ScopeGuard sg_c(pp_prof, L, ds41::pp_prof::Stage::kCommKvAg, comm_stream_);
                if (swa_bnd_plan_b.valid) {
                    const uint8_t* tx_tail = mbB.qkv_ag_buf +
                        static_cast<size_t>(swa_bnd_plan_b.rank_tail0[R]) * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes;
                    uint8_t* rx_bnd = mbB.qkv_ag_buf + swa_bnd_plan_b.scratch_off;
                    if (!run_sp_swa_boundary_exchange(tx_tail, rx_bnd, swa_bnd_plan_b.quarter_bytes, comm_stream_, err_out) ||
                        !check_cuda(ds41::prefill_cqsp64::launch_swa_boundary_scatter_mxfp8(
                                        rx_bnd, mbB.qkv_ag_buf, R, mbB.m, Mb_sp_stride, comm_stream_, W),
                                    "pp cq B swa bnd scatter", err_out)) {
                        return false;
                    }
                    ++last_prefill_diag_.swa_boundary_ag_calls;
                    if (pp_prof.active()) pp_prof.gates().swa_boundary_ag_calls++;
                } else {
                    const size_t kv_q_b = static_cast<size_t>(Mb_sp_stride) * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes;
                    if (!run_sp_allgather_bytes(mbB.qkv_ag_buf + static_cast<size_t>(R) * kv_q_b,
                                                mbB.qkv_ag_buf, kv_q_b, comm_stream_, err_out)) {
                        return false;
                    }
                }
                if (!check_cuda(cudaEventRecord(mbB.ev_comm, comm_stream_), "pp cq B kv done", err_out)) return false;
            }

            // A full local CQSP-64 Attn + wo_a + wo_b + mHC + router + pack_moe_ag -> COMM4 (A sp_moe_ag)
            if (!run_mb_cqsp64_attn_mhc_router_pack(mbA, L, use_zero_unpack_L)) return false;
            if (!check_cuda(cudaEventRecord(mbA.ev_ready, stream_), "pp cq A moe_ag ready", err_out) ||
                !check_cuda(cudaStreamWaitEvent(comm_stream_, mbA.ev_ready, 0), "pp comm wait cq A moe_ag", err_out)) {
                return false;
            }
            {
                ds41::pp_prof::ScopeGuard sg_c(pp_prof, L, ds41::pp_prof::Stage::kCommMoeAg, comm_stream_);
                const size_t moe_q_a = static_cast<size_t>(Ma_sp_stride) * kPpMoeAgRowBytes;
                if (!run_sp_allgather_bytes(mbA.moe_ag_buf + static_cast<size_t>(R) * moe_q_a,
                                            mbA.moe_ag_buf, moe_q_a, comm_stream_, err_out)) {
                    return false;
                }
                if (!check_cuda(cudaEventRecord(mbA.ev_comm, comm_stream_), "pp cq A moe_ag done", err_out)) return false;
            }

            // Overlapped on stream_ with COMM4 (A sp_moe_ag): B full local CQSP-64 Attn + wo_a + wo_b + mHC + router!
            if (!run_mb_cqsp64_attn_mhc_router_pack(mbB, L, use_zero_unpack_L)) return false;
            if (!check_cuda(cudaEventRecord(mbB.ev_ready, stream_), "pp cq B moe_ag ready", err_out) ||
                !check_cuda(cudaStreamWaitEvent(comm_stream_, mbB.ev_ready, 0), "pp comm wait cq B moe_ag", err_out)) {
                return false;
            }
            {
                ds41::pp_prof::ScopeGuard sg_c(pp_prof, L, ds41::pp_prof::Stage::kCommMoeAg, comm_stream_);
                const size_t moe_q_b = static_cast<size_t>(Mb_sp_stride) * kPpMoeAgRowBytes;
                if (!run_sp_allgather_bytes(mbB.moe_ag_buf + static_cast<size_t>(R) * moe_q_b,
                                            mbB.moe_ag_buf, moe_q_b, comm_stream_, err_out)) {
                    return false;
                }
                if (!check_cuda(cudaEventRecord(mbB.ev_comm, comm_stream_), "pp cq B moe_ag done", err_out)) return false;
            }

            // Overlapped on stream_ with COMM6 (B sp_moe_ag): A unpack_moe_ag (+ CSR in Mode 2) + shared_w1w3!
            {
                ds41::pp_prof::ScopeGuard sg_w(pp_prof, L, ds41::pp_prof::Stage::kWaitMoeAgA, stream_);
                if (!check_cuda(cudaStreamWaitEvent(stream_, mbA.ev_comm, 0), "pp cq wait A moe_ag", err_out)) return false;
            }
            {
                ds41::pp_prof::ScopeGuard sg_ua(pp_prof, L, ds41::pp_prof::Stage::kUnpackShA, stream_);
                if (use_zero_unpack_L) {
                    if (run_shared) {
                        launch_shared_w1w3(
                            lw, mbA.moe_ag_buf, mbA.moe_ag_buf + ds41::prefill_p21b::kMoeAgScaleOffset,
                            d_shared_act_fp8_, d_shared_act_sc_, Ma,
                            ds41::prefill_p21b::kMoeAgRowBytes, ds41::prefill_p21b::kMoeAgRowBytes);
                    }
                } else {
                    const unsigned int ub = static_cast<unsigned int>(
                        std::min<size_t>(96u, (static_cast<size_t>(Ma) * kPpMoeAgRowU4 + 255u) / 256u));
                    rt_sp_unpack_moe_ag_kernel<<<ub, 256, 0, stream_>>>(
                        mbA.moe_ag_buf, mbA.act_fp8, mbA.act_sc, mbA.eids, mbA.rw, Ma, Ma_sp_stride, R, kPpMoeAgRowU4);
                    if (is_mode2) {
                        const int I_rank = lw.experts.inter_per_rank;
                        const bool use_p13c_a =
                            (pp_agreed_w2_plan_.active &&
                             pp_agreed_w2_plan_.mode == ds41::pingpong::PingPongMode::kFullPingPong)
                                ? pp_agreed_w2_plan_.m2_use_p13c_a
                                : ((Ma <= ds41::cyclic4_ced::env_prefill_moe_p13c_max_m(W)) && tc_dec && env_decode_moe_opt() && (I_rank == 576 || I_rank == 512));
                        pp_csr_pack_for(mbA.eids, mbA.rw, Ma, I_rank, use_p13c_a);
                    }
                    if (run_shared) {
                        launch_shared_w1w3(lw, mbA.act_fp8, mbA.act_sc, d_shared_act_fp8_, d_shared_act_sc_, Ma);
                    }
                }
            }
        } else {
        // ---- STAGE 1: A (prev FFN post + pre-mHC + QKV pack) -> COMM1 (A qkv_ag) <-> B (prev FFN post + pre-mHC + QKV pack) -> COMM2 (B qkv_ag) ----
        if (!run_mb_prev_ffn_post_and_attn_pre(mbA, L, has_prev, prev_closed, false)) return false;
        if (!run_mb_qkv_pack(mbA, L)) return false;
        if (!check_cuda(cudaEventRecord(mbA.ev_ready, stream_), "pp A qkv ready", err_out) ||
            !check_cuda(cudaStreamWaitEvent(comm_stream_, mbA.ev_ready, 0), "pp comm wait A qkv", err_out)) {
            return false;
        }
        {
            const size_t qkv_q_a = static_cast<size_t>(Ma_sp_stride) * ds41::prefill_p15k::kSpQkvAgMxfp8RowBytes;
            if (!run_sp_allgather_bytes(mbA.qkv_ag_buf + static_cast<size_t>(R) * qkv_q_a,
                                        mbA.qkv_ag_buf, qkv_q_a, comm_stream_, err_out)) {
                return false;
            }
            if (!check_cuda(cudaEventRecord(mbA.ev_comm, comm_stream_), "pp A qkv done", err_out)) return false;
        }

        // Overlapped on stream_ with COMM1 (A qkv_ag) & tail of prev B w2_rs:
        if (!run_mb_prev_ffn_post_and_attn_pre(mbB, L, has_prev, prev_closed, false)) return false;
        if (!run_mb_qkv_pack(mbB, L)) return false;
        if (!check_cuda(cudaEventRecord(mbB.ev_ready, stream_), "pp B qkv ready", err_out) ||
            !check_cuda(cudaStreamWaitEvent(comm_stream_, mbB.ev_ready, 0), "pp comm wait B qkv", err_out)) {
            return false;
        }
        {
            const size_t qkv_q_b = static_cast<size_t>(Mb_sp_stride) * ds41::prefill_p15k::kSpQkvAgMxfp8RowBytes;
            if (!run_sp_allgather_bytes(mbB.qkv_ag_buf + static_cast<size_t>(R) * qkv_q_b,
                                        mbB.qkv_ag_buf, qkv_q_b, comm_stream_, err_out)) {
                return false;
            }
            if (!check_cuda(cudaEventRecord(mbB.ev_comm, comm_stream_), "pp B qkv done", err_out)) return false;
        }

        // Overlapped on stream_ with COMM2 (B qkv_ag): A unpack_qkv + wq_b + KV_write + Idx + FlashAttn + win_commit + wo_a + pack!
        if (!check_cuda(cudaStreamWaitEvent(stream_, mbA.ev_comm, 0), "pp wait A qkv", err_out)) return false;
        if (!run_mb_unpack_qkv_wqb(mbA, L)) return false;
        if (!run_mb_kv_idx_flash_woa(mbA, L)) return false;

        // ---- STAGE 2: COMM3 (A wo_a2a) <-> B unpack_qkv + wq_b, then A wo_b + Attn->FFN mHC + router + pack ----
        if (!check_cuda(cudaEventRecord(mbA.ev_ready, stream_), "pp A woa ready", err_out) ||
            !check_cuda(cudaStreamWaitEvent(comm_stream_, mbA.ev_ready, 0), "pp comm wait A woa", err_out)) {
            return false;
        }
        {
            const size_t a2a_q_a = static_cast<size_t>(Ma_sp_stride) * kSpWoA2aRowBytes;
            if (!run_sp_alltoall_bytes(mbA.a2a_tx, mbA.a2a_rx, a2a_q_a, comm_stream_, err_out)) return false;
            if (!check_cuda(cudaEventRecord(mbA.ev_comm, comm_stream_), "pp A a2a done", err_out)) return false;
        }

        // Overlapped on stream_ with COMM3 (A wo_a2a): B unpack_qkv + wq_b!
        if (!check_cuda(cudaStreamWaitEvent(stream_, mbB.ev_comm, 0), "pp wait B qkv", err_out)) return false;
        if (!run_mb_unpack_qkv_wqb(mbB, L)) return false;

        // Wait COMM3 (A wo_a2a) -> A wo_b + reduce4 + Attn->FFN mHC + router + pack_moe_ag
        if (!check_cuda(cudaStreamWaitEvent(stream_, mbA.ev_comm, 0), "pp wait A a2a", err_out)) return false;
        if (!run_mb_wob_mhc_router_pack(mbA, L, use_zero_unpack_L)) return false;

        // ---- STAGE 3: COMM4 (A sp_moe_ag) <-> B KV_write + Idx + FlashAttn + win_commit + wo_a + pack ----
        if (!check_cuda(cudaEventRecord(mbA.ev_ready, stream_), "pp A moe_ag ready", err_out) ||
            !check_cuda(cudaStreamWaitEvent(comm_stream_, mbA.ev_ready, 0), "pp comm wait A moe_ag", err_out)) {
            return false;
        }
        {
            const size_t moe_q_a = static_cast<size_t>(Ma_sp_stride) * kPpMoeAgRowBytes;
            if (!run_sp_allgather_bytes(mbA.moe_ag_buf + static_cast<size_t>(R) * moe_q_a,
                                        mbA.moe_ag_buf, moe_q_a, comm_stream_, err_out)) {
                return false;
            }
            if (!check_cuda(cudaEventRecord(mbA.ev_comm, comm_stream_), "pp A moe_ag done", err_out)) return false;
        }

        // Overlapped on stream_ with COMM4 (A sp_moe_ag): B KV_write + Idx + FlashAttn + win_commit + wo_a + pack!
        // (Causal invariant guaranteed: A's KV_write and win_ring_commit ALREADY completed in Stage 1 on stream_!)
        if (!run_mb_kv_idx_flash_woa(mbB, L)) return false;

        // ---- STAGE 4: COMM5 (B wo_a2a) <-> A unpack_moe_ag (+ CSR in Mode 2) + shared_w1w3, then B wo_b + mHC + router + pack ----
        if (!check_cuda(cudaEventRecord(mbB.ev_ready, stream_), "pp B woa ready", err_out) ||
            !check_cuda(cudaStreamWaitEvent(comm_stream_, mbB.ev_ready, 0), "pp comm wait B woa", err_out)) {
            return false;
        }
        {
            const size_t a2a_q_b = static_cast<size_t>(Mb_sp_stride) * kSpWoA2aRowBytes;
            if (!run_sp_alltoall_bytes(mbB.a2a_tx, mbB.a2a_rx, a2a_q_b, comm_stream_, err_out)) return false;
            if (!check_cuda(cudaEventRecord(mbB.ev_comm, comm_stream_), "pp B a2a done", err_out)) return false;
        }

        // Overlapped on stream_ with COMM5 (B wo_a2a): A unpack_moe_ag (+ CSR in Mode 2) + shared_w1w3!
        if (!check_cuda(cudaStreamWaitEvent(stream_, mbA.ev_comm, 0), "pp wait A moe_ag", err_out)) return false;
        {
            if (use_zero_unpack_L) {
                if (run_shared) {
                    launch_shared_w1w3(
                        lw, mbA.moe_ag_buf, mbA.moe_ag_buf + ds41::prefill_p21b::kMoeAgScaleOffset,
                        d_shared_act_fp8_, d_shared_act_sc_, Ma,
                        ds41::prefill_p21b::kMoeAgRowBytes, ds41::prefill_p21b::kMoeAgRowBytes);
                }
            } else {
                const unsigned int ub = static_cast<unsigned int>(
                    std::min<size_t>(96u, (static_cast<size_t>(Ma) * kPpMoeAgRowU4 + 255u) / 256u));
                rt_sp_unpack_moe_ag_kernel<<<ub, 256, 0, stream_>>>(
                    mbA.moe_ag_buf, mbA.act_fp8, mbA.act_sc, mbA.eids, mbA.rw, Ma, Ma_sp_stride, R, kPpMoeAgRowU4);
                if (is_mode2) {
                    const int I_rank = lw.experts.inter_per_rank;
                    const bool use_p13c_a =
                        (pp_agreed_w2_plan_.active &&
                         pp_agreed_w2_plan_.mode == ds41::pingpong::PingPongMode::kFullPingPong)
                            ? pp_agreed_w2_plan_.m2_use_p13c_a
                            : ((Ma <= ds41::cyclic4_ced::env_prefill_moe_p13c_max_m(W)) && tc_dec && env_decode_moe_opt() && (I_rank == 576 || I_rank == 512));
                    pp_csr_pack_for(mbA.eids, mbA.rw, Ma, I_rank, use_p13c_a);
                }
                if (run_shared) {
                    launch_shared_w1w3(lw, mbA.act_fp8, mbA.act_sc, d_shared_act_fp8_, d_shared_act_sc_, Ma);
                }
            }
        }

        // Wait COMM5 (B wo_a2a) -> B wo_b + reduce4 + Attn->FFN mHC + router + pack_moe_ag
        if (!check_cuda(cudaStreamWaitEvent(stream_, mbB.ev_comm, 0), "pp wait B a2a", err_out)) return false;
        if (!run_mb_wob_mhc_router_pack(mbB, L, use_zero_unpack_L)) return false;

        // ---- STAGE 5: COMM6 (B sp_moe_ag) ----
        if (!check_cuda(cudaEventRecord(mbB.ev_ready, stream_), "pp B moe_ag ready", err_out) ||
            !check_cuda(cudaStreamWaitEvent(comm_stream_, mbB.ev_ready, 0), "pp comm wait B moe_ag", err_out)) {
            return false;
        }
        {
            const size_t moe_q_b = static_cast<size_t>(Mb_sp_stride) * kPpMoeAgRowBytes;
            if (!run_sp_allgather_bytes(mbB.moe_ag_buf + static_cast<size_t>(R) * moe_q_b,
                                        mbB.moe_ag_buf, moe_q_b, comm_stream_, err_out)) {
                return false;
            }
            if (!check_cuda(cudaEventRecord(mbB.ev_comm, comm_stream_), "pp B moe_ag done", err_out)) return false;
        }
        }

        if (is_mode2) {
            // ---- MODE 2 STAGE 5-7: A MoE -> COMM7 (A w2_rs) <-> B MoE -> COMM8 (B w2_rs) ----
            bool a_rs_done = false;
            if (!run_mb_moe_compute_mode2(mbA, L, /*already_unpacked_and_csr=*/true, a_rs_done)) return false;
            if (!a_rs_done) {
                if (!check_cuda(cudaGetLastError(), "pp M2 A staged W2 producer launch", err_out) ||
                    !check_cuda(cudaEventRecord(mbA.ev_ready, stream_), "pp A w2 done", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(comm_stream_, mbA.ev_ready, 0), "pp comm wait A w2", err_out)) {
                    return false;
                }
                if (!run_sp_reducescatter_f32_to_bf16(
                        mbA.sub_out_f32, use_skip_h4b ? mbA.ffn_sub_out_bf16 : mbA.sub_out_bf16,
                        static_cast<size_t>(Ma) * H, comm_stream_, err_out)) {
                    return false;
                }
                if (env_prefill_discard_l2() && (env_batch_invariant_exact() == 0 || Ma > 1024) && Ma >= 256) {
                    ds41::prefill_p15o::launch_p15o_discard_l2_range(
                        mbA.sub_out_f32, static_cast<size_t>(Ma) * static_cast<size_t>(H) * sizeof(float), comm_stream_);
                }
                if (!check_cuda(cudaEventRecord(mbA.ev_w2_rs, comm_stream_), "pp A w2_rs done", err_out)) return false;
            }
            // Overlapped on stream_ with COMM7 (A w2_rs): B unpack_moe + CSR + shared_w1w3 + routed_w1w3 + routed_w2!
            {
                ds41::pp_prof::ScopeGuard sg_wb(pp_prof, L, ds41::pp_prof::Stage::kWaitMoeAgB, stream_);
                if (!check_cuda(cudaStreamWaitEvent(stream_, mbB.ev_comm, 0), "pp wait B moe_ag", err_out)) return false;
            }
            bool b_rs_done = false;
            if (!run_mb_moe_compute_mode2(mbB, L, /*already_unpacked_and_csr=*/false, b_rs_done)) return false;
            if (!b_rs_done) {
                if (!check_cuda(cudaGetLastError(), "pp M2 B staged W2 producer launch", err_out)) {
                    return false;
                }
                if (Mb_pad > Mb) {
                    if (!check_cuda(cudaMemsetAsync(
                            mbB.sub_out_f32 + static_cast<size_t>(Mb) * H, 0,
                            static_cast<size_t>(Mb_pad - Mb) * H * sizeof(float), stream_),
                            "pp M2 B staged pad memset", err_out)) {
                        return false;
                    }
                }
                if (!check_cuda(cudaEventRecord(mbB.ev_ready, stream_), "pp B w2 done", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(comm_stream_, mbB.ev_ready, 0), "pp comm wait B w2", err_out)) {
                    return false;
                }
                if (!run_sp_reducescatter_f32_to_bf16(
                        mbB.sub_out_f32, use_skip_h4b ? mbB.ffn_sub_out_bf16 : mbB.sub_out_bf16,
                        static_cast<size_t>(Mb_pad) * H, comm_stream_, err_out)) {
                    return false;
                }
                if (env_prefill_discard_l2() && (env_batch_invariant_exact() == 0 || Mb > 1024) && Mb >= 256) {
                    ds41::prefill_p15o::launch_p15o_discard_l2_range(
                        mbB.sub_out_f32, static_cast<size_t>(Mb_pad) * static_cast<size_t>(H) * sizeof(float), comm_stream_);
                }
                if (!check_cuda(cudaEventRecord(mbB.ev_w2_rs, comm_stream_), "pp B w2_rs done", err_out)) return false;
            }
        } else if (is_hybrid_16k) {
            // The ring reads its local B quarter in place. Compute A's
            // shared output and eligible local B work during that gather.
            // Routed W1W3 still uses one joint CSR after the B event.
            const int I_rank = lw.experts.inter_per_rank;
            const int I_sh = lw.shared_w1.rows;
            const bool h16_sh_a_precomputed =
                run_shared && (d_shared_out_ != nullptr) &&
                ds41::prefill_p16b::env_h16_hoist_shared_w2_a();
            auto shared_w2_rows = [&](int first, int count) -> bool {
                if (count <= 0) return true;
                ds41::pp_prof::ScopeGuard sg_sh(pp_prof, L, ds41::pp_prof::Stage::kW2Shared, stream_);
                return check_cuda(launch_linear_fp8_prequant(
                                      d_shared_act_fp8_ + first * I_sh, d_shared_act_sc_ + first * (I_sh / 32),
                                      lw.shared_w2, d_shared_out_ + first * H, false, count, H, I_sh, 0, 0, stream_),
                                  "pp H16 shared_w2_rows", err_out);
            };
            if (h16_sh_a_precomputed && !shared_w2_rows(0, Ma)) return false;
            if (local_b.count) {
                ds41::pp_prof::ScopeGuard sg_local(pp_prof, L, ds41::pp_prof::Stage::kLocalB, stream_);
                shared_packed_b(local_b.first, local_b.count);
                sg_local.stop();
                // Split W2 keeps its fused B prefix. Only dual needs B in shared_out.
                if (reuse.valid && !shared_w2_rows(Ma + local_b.first, local_b.count)) return false;
            }
            {
                ds41::pp_prof::ScopeGuard sg_wb(pp_prof, L, ds41::pp_prof::Stage::kWaitMoeAgB, stream_);
                if (!check_cuda(cudaStreamWaitEvent(stream_, mbB.ev_comm, 0), "pp H16 wait B moe_ag", err_out)) return false;
            }
            const int a4_mt = 128;
            {
            ds41::pp_prof::ScopeGuard sg_ub(pp_prof, L, ds41::pp_prof::Stage::kUnpackShCsrB, stream_);
            launch_unified_b_and_csr(a4_mt);
            }

            // UNIFIED 16K W1W3 (1x cold MXFP4 weight read!)
            const int max_tiles = std::min(4096, (M * kTopK + a4_mt - 1) / a4_mt + kNumRoutedExperts);
            const bool h16_use_tma_w1w3 = use_zero_unpack_L || (env_prefill_opt_enabled() &&
                ds41::prefill_moe_tma::can_use_moe_tma_w1w3(
                    M, H, I_rank, lw.experts.tma_w1w3_valid, false,
                    ds41::prefill_moe_tma::env_moe_tma_w1w3_mode(),
                    reinterpret_cast<uintptr_t>(d_act_fp8_), reinterpret_cast<uintptr_t>(d_act_scale_),
                    a4_mt));
            const bool h16_use_p16a = !h16_use_tma_w1w3 && env_prefill_opt_enabled() && env_prefill_w1w3_p16a() &&
                                      ((H & 127) == 0) && ((I_rank % 96) == 0) &&
                                      (d_p16a_work_items_ != nullptr) && (d_p16a_num_work_ != nullptr);
            {
            ds41::pp_prof::ScopeGuard sg_w13(pp_prof, L, ds41::pp_prof::Stage::kW1W3, stream_);
            if (h16_use_tma_w1w3) {
                if (!launch_unified_tma_w1w3(max_tiles, a4_mt)) return false;
            } else if (h16_use_p16a) {
                if (pp_prof.active()) pp_prof.gates().p16a_w1w3_used = true;
                const int n_tiles = I_rank / 96;
                const int max_work = std::min(p16a_work_cap_, max_tiles * n_tiles);
                auto* witems = static_cast<Ds41P16aWorkItem*>(d_p16a_work_items_);
                rt_p16a_build_expert_work_kernel<<<1, 1, 0, stream_>>>(
                    d_expert_offs_, d_num_active_, a4_mt, n_tiles, p16a_work_cap_,
                    witems, d_p16a_num_work_);
                rt_prefill_moe_w1w3_p16a_kernel<128, false>
                    <<<max_work, 384, ds41_w1w3_p16a_dyn_smem_bytes<128>(), stream_>>>(
                    d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    d_moe_act_fp8_, d_moe_act_sc_, H, I_rank, witems, d_p16a_num_work_);
            } else if (env_prefill_opt_enabled()) {
                rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I_rank / 96, max_tiles), 384, 57344, stream_>>>(
                    d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
            } else {
                rt_moe_prefill_w1w3_a4_kernel<128><<<dim3(I_rank / 96, max_tiles), 384, 57344, stream_>>>(
                    d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
            }
            }

            // Pass 21A: Resolve Mode-4 W2 strategy (Unified 16K Split-AB Direct-MR vs Split W2 A+B)
            const bool h16_p15q_ok = env_prefill_opt_enabled() && (env_batch_invariant_exact() == 0 || Ma > 1024);
            const bool h16_use_l2pin = h16_p15q_ok && env_prefill_w2_l2pin() && use_w2_p13e &&
                                       (l2_persist_max_bytes_ > 0u) && (l2_policy_max_win_bytes_ > 0u);
            const bool h16_use_discard = h16_p15q_ok && env_prefill_discard_l2();
            const bool band_sh_inline = run_shared && ((I_sh & 31) == 0) &&
                                        ((reinterpret_cast<uintptr_t>(lw.shared_w2.weight) & 15u) == 0u);
            if (cdf.valid) {
                last_prefill_diag_.cdfp16_bands = cdf.cdfp16_bands;
                // The joint CSR still has global token IDs here. Consume it
                // before either half rebuilds the tile list or rebases B.
                const bool inband = band_sh_inline && !h16_sh_a_precomputed &&
                    ds41::prefill_p16b::env_prefill_inband_shared_w2();
                if (run_shared && !inband) {
                    ds41::pp_prof::ScopeGuard shared(pp_prof, L, ds41::pp_prof::Stage::kW2Shared, stream_);
                    const int first = h16_sh_a_precomputed ? Ma : 0;
                    if (!check_cuda(launch_linear_fp8_prequant(
                                        d_shared_act_fp8_ + first * I_sh, d_shared_act_sc_ + first * (I_sh / 32),
                                        lw.shared_w2, d_shared_out_ + first * H, false, M - first, H, I_sh, 0, 0, stream_),
                                    "pp H16 cdf shared_w2", err_out)) {
                        return false;
                    }
                }
                const int reserve = ds41::prefill_p16b::env_w2_overlap_sm_reserve(true);
                const bool discard = ds41::prefill_p16b::env_w2_band_discard_l2();
                last_prefill_diag_.m1_dmr_valid = 1;
                if (pp_prof.active()) {
                    auto& g = pp_prof.gates();
                    g.w2_dmr_used = true;
                    g.w2_dmr_bands = cdf.num_bands;
                    g.w2_dmr_sub_nt = cdf.sub_nt;
                    g.w2_dmr_sm_res = reserve;
                    g.w2_dmr_discard = discard;
                }
                ds41::prefill_p16l::cuda::BandProfile::Bind bind(cdf_profile, L);
                if (!run_w2_direct_mr_cdfp16_bands(
                        lw, M, H, I_sh, a4_mt, inband, run_shared && !inband ? d_shared_out_ : nullptr,
                        false, discard, sm_count, std::max(1, sm_count - reserve), d_sub_out_,
                        reinterpret_cast<uint16_t*>(use_skip_h4b ? mbA.ffn_sub_out_bf16 : mbA.sub_out_bf16),
                        reinterpret_cast<uint16_t*>(use_skip_h4b ? mbB.ffn_sub_out_bf16 : mbB.sub_out_bf16),
                        cdf, err_out) ||
                    !check_cuda(cudaEventRecord(mbA.ev_w2_rs, comm_stream_), "pp H16 CDF A done", err_out) ||
                    !check_cuda(cudaEventRecord(mbB.ev_w2_rs, comm_stream_), "pp H16 CDF B done", err_out)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    return false;
                }
            } else if (reuse.valid) {
                const int sm_res = ds41::prefill_p16b::env_w2_overlap_sm_reserve(true);
                const bool discard = reuse.native_p24a && ds41::prefill_p16b::env_w2_band_discard_l2();
                last_prefill_diag_.m1_dmr_valid = 1;
                if (pp_prof.active()) {
                    auto& g = pp_prof.gates();
                    g.w2_dmr_used = true;
                    g.w2_dmr_bands = reuse.bands;
                    g.w2_dmr_sub_nt = (reuse.a_cols + 255) / 256;
                    g.w2_dmr_sm_res = reuse.native_p24a ? sm_res : 0;
                    g.w2_dmr_discard = discard;
                    if (reuse.native_p24a && !resw2) ++g.p24a_layers;
                }
                if (run_shared) {
                    const int first = h16_sh_a_precomputed ? Ma : 0;
                    if (local_b.count) {
                        const int begin = Ma + local_b.first;
                        if (!shared_w2_rows(first, begin - first) ||
                            !shared_w2_rows(begin + local_b.count, M - begin - local_b.count)) {
                            return false;
                        }
                    } else {
                        if (!shared_w2_rows(first, M - first)) return false;
                    }
                }

                const auto* ring = static_cast<const ds41::comm::GpuRingDevState*>(comm_.w2_direct_mr_ring_ds);
                // Re-record only after the previous wait has been enqueued. Event
                // indices stay bounded even with 20 bands x 2 independent sends.
                auto reserve = [&](int i, uint64_t offset = 1) {
                    const auto& w = reuse.wire(i);
                    if (reuse.native_p24a) {
                        if (!comm_.w2_direct_mr_reserve_tx_ahead(
                                i, w.q_elems, w.pad_zero_start_elem, w.pad_zero_count,
                                d_sub_out_ + reuse.local_offset(i), comm_stream_, w.pad_rank_mask, offset))
                            return false;
                        // One event covers both reservations in stream order.
                        return !reuse.is_b(i) ||
                               check_cuda(cudaEventRecord(sp_w2_tx_ev_[0], comm_stream_), "dual P24A credits", err_out);
                    }
                    return comm_.w2_direct_mr_reserve_tx(
                               i, w.q_elems, w.pad_zero_start_elem, w.pad_zero_count,
                               d_sub_out_ + reuse.local_offset(i), comm_stream_, w.pad_rank_mask) &&
                           check_cuda(cudaEventRecord(sp_w2_tx_ev_[i % 2], comm_stream_), "dual W2 reserved", err_out);
                };
                auto produce = [&](int i) {
                    {
                        ds41::pp_prof::ScopeGuard wait(pp_prof, L, i == 0 ? ds41::pp_prof::Stage::kW2WaitTx0
                                                                          : ds41::pp_prof::Stage::kW2WaitTxN,
                                                       stream_);
                        if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[i % 2], 0),
                                        "dual W2 credit", err_out)) return false;
                    }
                    ds41::pp_prof::ScopeGuard sg(pp_prof, L, ds41::pp_prof::Stage::kW2Routed, stream_);
                    if (resw2) {
                        // One joint CSR traversal writes both independent reservations.
                        // Stream order makes each sub-band fresh, even at custom widths.
                        const int first = reuse.band(i) * reuse.a.tiles_per_band;
                        const int group = reuse.a_cols / 256;
                        for (int j = 0; j < reuse.a.tiles_per_band; j += group) {
                            if (!launch_resw2(std::max(1, sm_count - sm_res),
                                    {first + j, group, reuse.a.band_cols, first * 256, false, discard},
                                    {run_shared ? d_shared_out_ : nullptr, d_moe_out_band_, d_moe_ticket_,
                                     d_sub_out_ + reuse.local_offset(i), d_moe_work_ctr_ + first + j,
                                     ring, i, reuse.a.q_rows, Ma, 0, reuse.b.q_rows,
                                     reuse.local_offset(i + 1) - reuse.local_offset(i)}, d_expert_offs_))
                                return false;
                        }
                        return true;
                    }
                    if (reuse.native_p24a) {
                        return check_cuda(launch_p24a_dual_mb(
                            reuse, i, Ma, std::max(1, sm_count - sm_res),
                            {d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_},
                            {lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs},
                            d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                            run_shared ? d_shared_out_ : nullptr, d_moe_out_band_, d_moe_ticket_,
                            d_sub_out_, d_moe_work_ctr_, ring, discard, stream_), "dual P24A produce", err_out);
                    }
                    return check_cuda(launch_dual_mb_w2(
                        reuse, i, Ma, Mb, {d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_},
                        {lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs},
                        d_expert_offs_, d_expert_mid_, d_active_exp_, run_shared ? d_shared_out_ : nullptr,
                        d_moe_out_band_, d_sub_out_, ring, stream_), "dual W2 produce", err_out);
                };
                auto signal = [&](int i) {
                    if (!(reuse.native_p24a && reuse.is_b(i)) &&
                        (!check_cuda(cudaEventRecord(sp_w2_ev_[i % 2], stream_), "dual W2 ready", err_out) ||
                         !check_cuda(cudaStreamWaitEvent(comm_stream_, sp_w2_ev_[i % 2], 0), "dual W2 wait", err_out)))
                        return false;
                    ++comm_seq_;
                    return comm_.w2_direct_mr_signal_tx(reuse.wire(i).q_elems, comm_stream_, i);
                };
                auto reduce = [&](int i, uint64_t lag = 0) {
                    ds41::pp_prof::ScopeGuard sg(pp_prof, L, ds41::pp_prof::Stage::kCommW2Rs, comm_stream_);
                    const auto& w = reuse.wire(i);
                    auto dst = [&](const MbView& mb) {
                        return reinterpret_cast<uint16_t*>(use_skip_h4b ? mb.ffn_sub_out_bf16 : mb.sub_out_bf16);
                    };
                    if (!comm_.w2_direct_mr_wait_reduce(
                            d_sub_out_ + reuse.local_offset(i), dst(reuse.is_b(i) ? mbB : mbA),
                            reuse.separate ? nullptr : dst(mbB), w.q_elems, H, w.band_cols,
                            reuse.band(i) * w.band_cols, w.split_ma_sp, comm_stream_, lag)) return false;
                    if (reuse.band(i) != reuse.bands - 1) return true;
                    if (!reuse.is_b(i) &&
                        !check_cuda(cudaEventRecord(mbA.ev_w2_rs, comm_stream_), "dual W2 A done", err_out)) return false;
                    return (reuse.separate && !reuse.is_b(i)) ||
                           check_cuda(cudaEventRecord(mbB.ev_w2_rs, comm_stream_), "dual W2 B done", err_out);
                };
                const auto pin = ds41::prefill_p24a::plan_p24a_l2_pin(
                    reuse.native_p24a ? size_t(M) * reuse.a_cols * sizeof(float) : 0,
                    l2_persist_cur_bytes_, l2_policy_max_win_bytes_, ds41::prefill_p24a::env_w2_p24a_l2pin_mb());
                StreamL2PolicyGuard guard(stream_, d_moe_out_band_, pin.win_bytes, pin.pin_bytes, l2_policy_max_win_bytes_);
                const bool ok = reuse.native_p24a
                    ? ds41::prefill_dual_mb::run_p24a(
                          reuse, reserve, produce, signal, reduce, comm_.w2_direct_mr_pairwise_min_bytes)
                    : ds41::prefill_dual_mb::run(reuse, reserve, produce, signal, reduce);
                if (!ok) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    if (err_out && err_out->empty()) *err_out = "Mode 4 W2 Direct-MR transaction failed";
                    return false;
                }
                if (h16_use_discard) {
                    ds41::prefill_p15o::launch_p15o_discard_dead_moe_buffers(
                        nullptr, 0u, nullptr, 0u, d_moe_act_fp8_, size_t(M) * kTopK * I_rank, stream_);
                }
            } else {
            // Pass 21A Path 2 (DS41_H16_UNIFIED_W2=0 or Direct-MR fallback): Split W2 A + Split W2 B
            // (Still uses hoisted shared_w2(A) inside WAIT_moe_ag_B + DS41_H16_W2_BANDS!)
            struct PendingH16DmrDrain {
                bool active = false;
                bool lag1_pending = false;
                float* d_local_q_last = nullptr;
                uint16_t* dst_bf16 = nullptr;
                size_t q_el = 0u;
                int bcols = 0;
                int col_base = 0;
                cudaEvent_t ev_w2_rs = nullptr;
            };
            auto drain_h16_pending = [&](PendingH16DmrDrain& pd) -> bool {
                if (!pd.active) return true;
                ds41::pp_prof::ScopeGuard sg_cw2(pp_prof, L, ds41::pp_prof::Stage::kCommW2Rs, comm_stream_);
                // B0 reserves the free third slot without advancing the
                // sequence. Its producer can run during both A reductions.
                if (pd.lag1_pending && !comm_.w2_direct_mr_wait_reduce(
                        pd.d_local_q_last - pd.q_el, pd.dst_bf16, nullptr,
                        pd.q_el, H, pd.bcols, pd.col_base - pd.bcols, 0, comm_stream_, 1ull)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    if (err_out) *err_out = "pp H16 Direct-MR deferred lag1 failed";
                    return false;
                }
                if (!comm_.w2_direct_mr_wait_reduce(
                        pd.d_local_q_last, pd.dst_bf16, nullptr,
                        pd.q_el, H, pd.bcols, pd.col_base, 0, comm_stream_, 0ull)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    if (err_out) *err_out = "pp H16 Direct-MR wait_reduce(drain) failed";
                    return false;
                }
                if (!check_cuda(cudaEventRecord(pd.ev_w2_rs, comm_stream_), "pp H16 dmr w2_rs done", err_out)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    return false;
                }
                pd.active = false;
                return true;
            };
            auto half_wire = [&](int rows) {
                const int half_pref_bands = ds41::prefill_p16b::resolve_h16_preferred_bands(
                    ds41::prefill_p16b::env_h16_w2_bands(),
                    ds41::prefill_p16b::env_w2_direct_mr_bands(),
                    /*unified_w2=*/false);

                // Pass 16A+16B Synergy: Direct-MR Slot-5 TX + In-Band shared_w2 inside Hybrid-16K Split W2!
                return
                    (use_w2_p13e && !h16_use_l2pin &&
                     ds41::prefill_p16b::env_w2_direct_mr_tx() &&
                     comm_.w2_direct_mr_enabled && comm_.w2_direct_mr_ring_ds != nullptr &&
                     static_cast<bool>(comm_.w2_direct_mr_reserve_tx) &&
                     static_cast<bool>(comm_.w2_direct_mr_signal_tx) &&
                     static_cast<bool>(comm_.w2_direct_mr_wait_reduce) &&
                     d_moe_out_band_ != nullptr)
                        ? ds41::prefill_p16b::plan_w2_direct_mr_bands(
                              rows, H, comm_.w2_direct_mr_max_q_bytes, 0, 0, half_pref_bands, -1, W)
                        : ds41::prefill_p16b::W2DirectMrBandPlan{};
            };
            const bool h16_use_agreed = pp_agreed_w2_plan_.active &&
                pp_agreed_w2_plan_.mode == ds41::pingpong::PingPongMode::kHybrid16kW1W3;
            const auto wire_a = h16_use_agreed ? pp_agreed_w2_plan_.wire_a : half_wire(Ma);
            const auto wire_b = h16_use_agreed ? pp_agreed_w2_plan_.wire_b : half_wire(Mb);
            // FlashOverlap Decoupled W2 TX: consume cluster-agreed plan when active!
            const int h16_decoupled_mode = h16_use_agreed
                ? pp_agreed_w2_plan_.decoupled_mode
                : ds41::prefill_p24a::env_w2_decoupled_tx_mode();
            const uint32_t h16_ring_slots = h16_use_agreed
                ? pp_agreed_w2_plan_.ring_slots
                : comm_.w2_direct_mr_ring_slots;
            const bool h16_use_decoupled_tx = h16_use_agreed
                ? pp_agreed_w2_plan_.decoupled_tx
                : ds41::prefill_p24a::can_use_w2_decoupled_tx_split_ab(
                      h16_decoupled_mode, resw2,
                      wire_a.valid, wire_a.num_bands, wire_a.q_elems * sizeof(float),
                      wire_b.valid, wire_b.num_bands, wire_b.q_elems * sizeof(float),
                      comm_.w2_direct_mr_pairwise_min_bytes,
                      static_cast<bool>(comm_.w2_direct_mr_signal_tx_decoupled) &&
                          static_cast<bool>(comm_.w2_direct_mr_wait_reduce_band),
                      h16_ring_slots);
            const bool h16_decoupled_late_rx = h16_use_decoupled_tx && (h16_decoupled_mode >= 2);
            const int h16_decoupled_total_bands = h16_use_decoupled_tx
                ? (wire_a.num_bands + wire_b.num_bands) : 0;
            // Without either Direct-MR plan the two FP32 halves are contiguous.
            // Project once into both, then retain the original RS events and padding.
            const bool joint_staged = (h16_use_agreed ? pp_agreed_w2_plan_.joint_staged
                                                      : (resw2 && !wire_a.valid && !wire_b.valid)) &&
                                      (!run_shared || d_shared_out_);
            if (joint_staged) {
                last_prefill_diag_.m1_dmr_valid = 0;
                if (pp_prof.active()) ++pp_prof.gates().fallback_w2_calls;
                if (run_shared) {
                    const int first = h16_sh_a_precomputed ? Ma : 0;
                    if (!shared_w2_rows(first, M - first)) return false;
                }
                ds41::pp_prof::ScopeGuard sg_rw2(pp_prof, L, ds41::pp_prof::Stage::kW2Routed, stream_);
                const int step = prefill_p16b::w2_accumulator_tiles(M);
                for (int nt = 0; nt < H / 256; nt += step) {
                    if (!launch_resw2(sm_count, {nt, step, H, 0, false, prefill_p16b::env_w2_band_discard_l2()},
                            {run_shared ? d_shared_out_ : nullptr, d_moe_out_band_, d_moe_ticket_,
                             d_sub_out_, d_moe_work_ctr_ + nt}, d_expert_offs_)) return false;
                }
            }
            auto run_hybrid_w2_half = [&](const MbView& mb, const int32_t* starts, const int32_t* ends,
                                          int tok_sub, int sh_tok_off, bool sh_precomputed,
                                          bool& out_rs_launched,
                                          PendingH16DmrDrain* prev_drain,
                                          PendingH16DmrDrain* defer_out,
                                          int* decoupled_global_bd) -> bool {
                out_rs_launched = false;
                if (joint_staged) return true;
                const bool table_b = split_scan && mb.idx == 1;
                auto* tile_ei = table_b ? d_moe_dense_tile_ei_ : d_moe_tile_ei_;
                auto* tile_moff = table_b ? d_moe_dense_tile_moff_ : d_moe_tile_moff_;
                auto* num_tiles = table_b ? d_moe_num_dense_tiles_ : d_moe_num_tiles_;
                auto* counters = d_moe_work_ctr_ + (table_b ? 32 : 0);
                if (!split_scan) {
                    rt_moe_build_tiles_seq_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                        starts, d_num_active_, a4_mt, 4096, tile_ei, tile_moff, num_tiles, counters, ends);
                }
                const uint8_t* sh_fp8 = d_shared_act_fp8_ + static_cast<size_t>(sh_tok_off) * I_sh;
                const uint8_t* sh_sc  = d_shared_act_sc_  + static_cast<size_t>(sh_tok_off) * (I_sh / 32);
                const bool half_sh_inline = band_sh_inline && !sh_precomputed;
                const auto& h16_dmr_plan = mb.idx ? wire_b : wire_a;
                if (!w2_width_ok(I_rank, h16_dmr_plan.valid && !resw2 && ds41::prefill_p24a::env_w2_p24a_enabled())) return false;
                if (mb.idx == 1) {
                    last_prefill_diag_.m1_dmr_valid = h16_dmr_plan.valid ? 1 : 0;
                }
                if (h16_dmr_plan.valid) {
                    const int dmr_bands    = h16_dmr_plan.num_bands;
                    const int dmr_tpb      = h16_dmr_plan.tiles_per_band;
                    const int dmr_bcols    = h16_dmr_plan.band_cols;
                    const int dmr_sub_nt   = h16_dmr_plan.sub_nt;
                    const int dmr_q_rows   = h16_dmr_plan.q_rows;
                    const size_t dmr_q_el  = h16_dmr_plan.q_elems;
                    const int dmr_sm_res   = ds41::prefill_p16b::env_w2_overlap_sm_reserve(true);
                    const int dmr_ovl_sm   = std::max(1, sm_count - dmr_sm_res);
                    const bool h16_discard = ds41::prefill_p16b::env_w2_band_discard_l2();
                    if (pp_prof.active()) {
                        auto& g = pp_prof.gates();
                        g.w2_dmr_used    = true;
                        g.w2_dmr_bands   = dmr_bands;
                        g.w2_dmr_sub_nt  = dmr_sub_nt;
                        g.w2_dmr_sm_res  = dmr_sm_res;
                        g.w2_dmr_discard = h16_discard;
                    }
                    const auto* ring_ds    = static_cast<const ds41::comm::GpuRingDevState*>(comm_.w2_direct_mr_ring_ds);
                    const float* sh_ptr    = nullptr;
                    if (run_shared && sh_precomputed) {
                        sh_ptr = d_shared_out_ + static_cast<size_t>(sh_tok_off) * H;
                    } else if (run_shared && !half_sh_inline) {
                        ds41::pp_prof::ScopeGuard sg_sh(pp_prof, L, ds41::pp_prof::Stage::kW2Shared, stream_);
                        if (!check_cuda(launch_linear_fp8_prequant(sh_fp8, sh_sc, lw.shared_w2, d_shared_out_, false,
                                                                   mb.m, H, I_sh, 0, 0, stream_),
                                        "pp H16 half dmr shared_w2", err_out)) {
                            return false;
                        }
                        sh_ptr = d_shared_out_;
                    }
                    int ctr_idx = 0;
                    const bool dmr_lag1 =
                        (dmr_bands >= 2) &&
                        (dmr_q_el * sizeof(float) > comm_.w2_direct_mr_pairwise_min_bytes);
                    const bool had_prev_drain = (prev_drain != nullptr && prev_drain->active);
                    const bool use_tma_w2_h16 = ds41::prefill_moe_tma::can_use_moe_tma_w2(
                        mb.m, H, I_rank, 128, lw.experts.tma_w2_valid,
                        ds41::prefill_moe_tma::env_moe_tma_w2_mode(),
                        reinterpret_cast<uintptr_t>(d_moe_act_fp8_));
                    const bool use_p24a_h16 = !resw2 && ds41::prefill_p24a::env_w2_p24a_enabled() && !use_tma_w2_h16;
                    const bool use_p24a_fused_sh = ds41::prefill_p24a::can_use_w2_p24a_fused_shared(
                        use_p24a_h16, ds41::prefill_p24a::env_w2_p24a_fused_shared(),
                        run_shared, half_sh_inline, (sh_ptr != nullptr), 0,
                        mb.m, H, I_sh, lw.shared_w2.rows, lw.shared_w2.cols,
                        reinterpret_cast<uintptr_t>(sh_fp8), reinterpret_cast<uintptr_t>(sh_sc),
                        reinterpret_cast<uintptr_t>(lw.shared_w2.weight),
                        reinterpret_cast<uintptr_t>(lw.shared_w2.scale), I_rank);
                    if (pp_prof.active() && mb.idx == 1) {
                        pp_prof.gates().p24a_layers += use_p24a_h16;
                        pp_prof.gates().p24a_fused_layers += use_p24a_fused_sh;
                    }
                    const bool use_p24a_early_res = ds41::prefill_p24a::can_use_p24a_early_reserve(
                        ds41::prefill_p24a::env_w2_p24a_enabled(),
                        ds41::prefill_p24a::env_w2_p24a_early_reserve(),
                        static_cast<bool>(comm_.w2_direct_mr_reserve_tx_ahead), dmr_bands);
                    const uint32_t dmr_ring_slots = h16_ring_slots;
                    const bool use_decoupled_tx =
                        h16_use_decoupled_tx && (decoupled_global_bd != nullptr) && !had_prev_drain;
                    const size_t p24a_acc_bytes =
                        static_cast<size_t>(mb.m) * static_cast<size_t>(std::min(dmr_tpb, dmr_sub_nt)) * 256u * sizeof(float);
                    const auto p24a_l2 = (use_p24a_h16 || resw2)
                        ? ds41::prefill_p24a::plan_p24a_l2_pin(
                              p24a_acc_bytes, l2_persist_cur_bytes_, l2_policy_max_win_bytes_,
                              ds41::prefill_p24a::env_w2_p24a_l2pin_mb())
                        : ds41::prefill_p24a::P24aL2PinPlan{};

                    if (!use_decoupled_tx) {
                        if (!comm_.w2_direct_mr_reserve_tx(
                                0u, dmr_q_el, h16_dmr_plan.pad_zero_start_elem, h16_dmr_plan.pad_zero_count,
                                mb.sub_out_f32, comm_stream_, h16_dmr_plan.pad_rank_mask) ||
                            !check_cuda(cudaEventRecord(sp_w2_tx_ev_[0], comm_stream_), "pp H16 tx_ev[0]", err_out)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            if (err_out && err_out->empty()) *err_out = "pp H16 Direct-MR reserve_tx[0] failed";
                            return false;
                        }
                        if (had_prev_drain) {
                            if (!drain_h16_pending(*prev_drain)) return false;
                        }
                        if (use_p24a_early_res) {
                            float* d_local_q_1 = mb.sub_out_f32 + dmr_q_el;
                            if (!comm_.w2_direct_mr_reserve_tx_ahead(
                                    1u, dmr_q_el, h16_dmr_plan.pad_zero_start_elem, h16_dmr_plan.pad_zero_count,
                                    d_local_q_1, comm_stream_, h16_dmr_plan.pad_rank_mask, 2ull) ||
                                !check_cuda(cudaEventRecord(sp_w2_tx_ev_[1], comm_stream_), "pp H16 tx_ev[1] ahead", err_out)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                if (err_out && err_out->empty()) *err_out = "pp H16 Direct-MR reserve_tx_ahead[1] failed";
                                return false;
                            }
                        }
                    }
                    {
                    StreamL2PolicyGuard p24a_l2_guard(
                        stream_,
                        p24a_l2.active ? static_cast<void*>(d_moe_out_band_) : nullptr,
                        p24a_l2.win_bytes, p24a_l2.pin_bytes, l2_policy_max_win_bytes_);
                    for (int bd = 0; bd < dmr_bands; ++bd) {
                        const int gbd = use_decoupled_tx ? ((*decoupled_global_bd)++) : bd;
                        const uint32_t bslot = use_decoupled_tx
                            ? (static_cast<uint32_t>(gbd) % dmr_ring_slots)
                            : static_cast<uint32_t>(bd);
                        const bool fuse_band = use_decoupled_tx
                            ? use_p24a_fused_sh
                            : (use_p24a_fused_sh && !p39e::stage_before_credit(
                                  p39e_tx_stage, bd, had_prev_drain, dmr_lag1, use_p24a_early_res));
                        const int band_sm = use_decoupled_tx
                            ? ((gbd == 0) ? sm_count : dmr_ovl_sm)
                            : ((bd == 0 && !had_prev_drain) ? sm_count : dmr_ovl_sm);
                        float* d_local_q_b = mb.sub_out_f32 + static_cast<size_t>(bd) * dmr_q_el;
                        const int nt_begin = bd * dmr_tpb;
                        const int nt_end   = nt_begin + dmr_tpb;
                        const uint32_t desc_idx = use_decoupled_tx ? 0u : static_cast<uint32_t>(bd);
                        for (int nt0 = nt_begin; nt0 < nt_end; nt0 += dmr_sub_nt) {
                            const int cur_nt = std::min(dmr_sub_nt, nt_end - nt0);
                            if (half_sh_inline && !fuse_band) {
                                ds41::pp_prof::ScopeGuard sg_sh(pp_prof, L, ds41::pp_prof::Stage::kW2Shared, stream_);
                                if (!launch_shared_w2_band(
                                        lw, sh_fp8, sh_sc, d_moe_out_band_,
                                        mb.m, cur_nt * 256, nt0 * 256, cur_nt * 256)) {
                                    return false;
                                }
                            }
                            if (nt0 == nt_begin) {
                                ds41::pp_prof::ScopeGuard sg_txw(
                                    pp_prof, L,
                                    (bd == 0) ? ds41::pp_prof::Stage::kW2WaitTx0 : ds41::pp_prof::Stage::kW2WaitTxN,
                                    stream_);
                                if (use_decoupled_tx) {
                                    // Mode 1 (Early RX fence): retire `gbd - ring_slots` RX BEFORE reserve_tx.
                                    // Mode 2 (Late RX fence): defer RX retirement until after W2, before signal_tx!
                                    if (!h16_decoupled_late_rx && gbd >= static_cast<int>(dmr_ring_slots)) {
                                        if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[bslot], 0),
                                                        "pp H16 wait rx_reuse_ev", err_out)) {
                                            if (comm_.poison_ring) comm_.poison_ring();
                                            return false;
                                        }
                                    }
                                    if (!comm_.w2_direct_mr_reserve_tx(
                                            0u, dmr_q_el, h16_dmr_plan.pad_zero_start_elem,
                                            h16_dmr_plan.pad_zero_count, d_local_q_b, stream_,
                                            h16_dmr_plan.pad_rank_mask)) {
                                        if (comm_.poison_ring) comm_.poison_ring();
                                        if (err_out && err_out->empty()) *err_out = "pp H16 Decoupled reserve_tx failed";
                                        return false;
                                    }
                                } else {
                                    if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[bd], 0), "pp H16 wait tx_ev", err_out)) {
                                        if (comm_.poison_ring) comm_.poison_ring();
                                        return false;
                                    }
                                }
                            }
                            ds41::pp_prof::ScopeGuard sg_rw2(pp_prof, L, ds41::pp_prof::Stage::kW2Routed, stream_);
                            uint32_t* ctr_ptr = counters + (ctr_idx++);
                            if (resw2) {
                                if (!launch_resw2(band_sm,
                                        {nt0, cur_nt, dmr_bcols, bd * dmr_bcols, half_sh_inline, h16_discard},
                                        {sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                         ring_ds, bd, dmr_q_rows}, starts, ends, tok_sub)) {
                                    if (comm_.poison_ring) comm_.poison_ring();
                                    return false;
                                }
                            } else if (use_p24a_h16) {
                                if (pp_prof.active()) pp_prof.gates().w2_one_fence_bands += w2_one_fence && !fresh_w2;
                                ++w2_fence_launches_[w2_one_fence && !fresh_w2 ? 1 : 0];
                                auto launch_fence = [&](auto discard, auto fused, auto fresh, auto one_fence, auto inter_w) {
                                    rt_prefill_moe_w2_p24a_kernel<decltype(discard)::value, decltype(fused)::value,
                                                                 false, false, P24aRawTx, decltype(fresh)::value,
                                                                 decltype(one_fence)::value, false, decltype(inter_w)::value>
                                        <<<band_sm, 512, 65536, stream_>>>(
                                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                            starts, d_active_exp_, tile_ei, tile_moff, num_tiles,
                                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                            sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                            H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, half_sh_inline && !fused, cur_nt,
                                            ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, ends, tok_sub, mb.m, -1, 0,
                                            sh_fp8, sh_sc, lw.shared_w2.weight, lw.shared_w2.scale, mb.m, 0,
                                            ds41::p37b::reuse_w2_weights());
                                };
                                auto launch = [&](auto discard, auto fused, auto fresh, auto inter_w) {
                                    if constexpr (!decltype(fresh)::value) {
                                        if (w2_one_fence) return launch_fence(discard, fused, fresh, std::true_type{}, inter_w);
                                    }
                                    launch_fence(discard, fused, fresh, std::false_type{}, inter_w);
                                };
                                ds41::prefill_p24a::dispatch_p24a_band(h16_discard, fuse_band, fresh_w2, I_rank, launch);
                            } else if (h16_discard) {
                                if (!use_tma_w2_h16 || !ds41::prefill_moe_tma::launch_prefill_moe_w2_tma<false, true, true, 0>(
                                        d_moe_act_fp8_, d_moe_act_sc_, static_cast<size_t>(M) * kTopK,
                                        d_expert_rows_, d_pair_slot_, starts, d_active_exp_,
                                        tile_ei, tile_moff, num_tiles,
                                        lw.experts.d_w2_tmaps, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                        lw.experts.w2_stack_tmap, lw.experts.w2_stack_valid,
                                        sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                        band_sm, H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, half_sh_inline, cur_nt,
                                        ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, ends, tok_sub, mb.m, -1, stream_)) {
                                    rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<band_sm, 512, 65536, stream_>>>(
                                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                        starts, d_active_exp_, tile_ei, tile_moff, num_tiles,
                                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                        sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                        H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, half_sh_inline, cur_nt,
                                        ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, ends, tok_sub, mb.m);
                                }
                            } else {
                                if (!use_tma_w2_h16 || !ds41::prefill_moe_tma::launch_prefill_moe_w2_tma<false, true, false, 0>(
                                        d_moe_act_fp8_, d_moe_act_sc_, static_cast<size_t>(M) * kTopK,
                                        d_expert_rows_, d_pair_slot_, starts, d_active_exp_,
                                        tile_ei, tile_moff, num_tiles,
                                        lw.experts.d_w2_tmaps, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                        lw.experts.w2_stack_tmap, lw.experts.w2_stack_valid,
                                        sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                        band_sm, H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, half_sh_inline, cur_nt,
                                        ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, ends, tok_sub, mb.m, -1, stream_)) {
                                    rt_prefill_moe_w2_p16b_kernel<128, false, true, false><<<band_sm, 512, 65536, stream_>>>(
                                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                        starts, d_active_exp_, tile_ei, tile_moff, num_tiles,
                                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                        sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                        H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, half_sh_inline, cur_nt,
                                        ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, ends, tok_sub, mb.m);
                                }
                            }
                        }
                        // Verify W2 producer launch succeeded before publishing ANY TX doorbell
                        // (prevents signaling a stale/unpopulated TX buffer on P24A/P16B/TMA launch failure).
                        if (!check_cuda(cudaGetLastError(), "pp H16 W2 producer launch", err_out)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            return false;
                        }
                        if (use_decoupled_tx) {
                            // Mode 2 (Late RX fence): retire `gbd - ring_slots` RX & slot metadata
                            // AFTER W2 and IMMEDIATELY BEFORE signal_tx publishes new metadata/doorbell!
                            if (h16_decoupled_late_rx && gbd >= static_cast<int>(dmr_ring_slots)) {
                                ds41::pp_prof::ScopeGuard sg_lrx(
                                    pp_prof, L, ds41::pp_prof::Stage::kW2WaitTxN, stream_);
                                if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[bslot], 0),
                                                "pp H16 wait late rx_reuse_ev", err_out)) {
                                    if (comm_.poison_ring) comm_.poison_ring();
                                    return false;
                                }
                            }
                            // Tail-transition fence on the final Split-AB band (`gbd == total - 1`):
                            // retire `total - ring_slots` BEFORE signaling `S_last`, guaranteeing that
                            // ANY subsequent collective `S_last + 1` (even non-pairwise!) hits a retired RX slot!
                            if (gbd + 1 == h16_decoupled_total_bands &&
                                h16_decoupled_total_bands >= static_cast<int>(dmr_ring_slots)) {
                                const uint32_t next_bslot = (bslot + 1u) % dmr_ring_slots;
                                if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[next_bslot], 0),
                                                "pp H16 wait tail rx_reuse_ev", err_out)) {
                                    if (comm_.poison_ring) comm_.poison_ring();
                                    return false;
                                }
                            }
                            ++comm_seq_;
                            if (!comm_.w2_direct_mr_signal_tx_decoupled(dmr_q_el, stream_, 0u, bslot)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                if (err_out) *err_out = "pp H16 Decoupled signal_tx failed";
                                return false;
                            }
                            if (!check_cuda(cudaEventRecord(sp_w2_ev_[bslot], stream_), "pp H16 dec w2_ev", err_out) ||
                                !check_cuda(cudaStreamWaitEvent(comm_stream_, sp_w2_ev_[bslot], 0), "pp H16 comm wait dec w2_ev", err_out)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                return false;
                            }
                            {
                            ds41::pp_prof::ScopeGuard sg_cw2(pp_prof, L, ds41::pp_prof::Stage::kCommW2Rs, comm_stream_);
                            if (!comm_.w2_direct_mr_wait_reduce_band(
                                    d_local_q_b,
                                    reinterpret_cast<uint16_t*>(use_skip_h4b ? mb.ffn_sub_out_bf16 : mb.sub_out_bf16),
                                    nullptr,
                                    dmr_q_el, H, dmr_bcols, bd * dmr_bcols, 0, comm_stream_, bslot)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                if (err_out) *err_out = "pp H16 Decoupled wait_reduce_band failed";
                                return false;
                            }
                            }
                            if (!check_cuda(cudaEventRecord(sp_w2_tx_ev_[bslot], comm_stream_), "pp H16 dec rx_reuse_ev", err_out)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                return false;
                            }
                            continue;
                        }
                        if (!check_cuda(cudaEventRecord(sp_w2_ev_[bd], stream_), "pp H16 w2_ev", err_out) ||
                            !check_cuda(cudaStreamWaitEvent(comm_stream_, sp_w2_ev_[bd], 0), "pp H16 comm wait w2_ev", err_out)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            return false;
                        }
                        ++comm_seq_;
                        {
                        ds41::pp_prof::ScopeGuard sg_cw2(pp_prof, L, ds41::pp_prof::Stage::kCommW2Rs, comm_stream_);
                        if (!comm_.w2_direct_mr_signal_tx(dmr_q_el, comm_stream_, desc_idx)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            if (err_out) *err_out = "pp H16 Direct-MR signal_tx failed";
                            return false;
                        }
                        if (use_p24a_early_res) {
                            if (bd + 2 < dmr_bands) {
                                float* d_local_q_ahead = mb.sub_out_f32 + static_cast<size_t>(bd + 2) * dmr_q_el;
                                if (!comm_.w2_direct_mr_reserve_tx_ahead(
                                        static_cast<uint32_t>(bd + 2), dmr_q_el,
                                        h16_dmr_plan.pad_zero_start_elem, h16_dmr_plan.pad_zero_count,
                                        d_local_q_ahead, comm_stream_, h16_dmr_plan.pad_rank_mask, 2ull) ||
                                    !check_cuda(cudaEventRecord(sp_w2_tx_ev_[bd + 2], comm_stream_), "pp H16 tx_ev ahead", err_out)) {
                                    if (comm_.poison_ring) comm_.poison_ring();
                                    if (err_out && err_out->empty()) *err_out = "pp H16 Direct-MR reserve_tx_ahead failed";
                                    return false;
                                }
                            }
                        } else if (bd + 1 < dmr_bands) {
                            float* d_local_q_next = mb.sub_out_f32 + static_cast<size_t>(bd + 1) * dmr_q_el;
                            if (!comm_.w2_direct_mr_reserve_tx(
                                    static_cast<uint32_t>(bd + 1), dmr_q_el,
                                    h16_dmr_plan.pad_zero_start_elem, h16_dmr_plan.pad_zero_count,
                                    d_local_q_next, comm_stream_, h16_dmr_plan.pad_rank_mask) ||
                                !check_cuda(cudaEventRecord(sp_w2_tx_ev_[bd + 1], comm_stream_), "pp H16 tx_ev", err_out)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                if (err_out && err_out->empty()) *err_out = "pp H16 Direct-MR reserve_tx failed";
                                return false;
                            }
                        }
                        if (!dmr_lag1) {
                            if (!comm_.w2_direct_mr_wait_reduce(
                                    d_local_q_b,
                                    reinterpret_cast<uint16_t*>(use_skip_h4b ? mb.ffn_sub_out_bf16 : mb.sub_out_bf16),
                                    nullptr,
                                    dmr_q_el, H, dmr_bcols, bd * dmr_bcols, 0, comm_stream_, 0ull)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                if (err_out) *err_out = "pp H16 Direct-MR wait_reduce failed";
                                return false;
                            }
                        } else if (defer_out && bd + 1 == dmr_bands &&
                                   env_flag_with_alias("DS41_PP_B0_OVERLAP", nullptr, p39e_overlap)) {
                            defer_out->lag1_pending = true;
                        } else if (bd > 0) {
                            float* d_local_q_prev = mb.sub_out_f32 + static_cast<size_t>(bd - 1) * dmr_q_el;
                            if (!comm_.w2_direct_mr_wait_reduce(
                                    d_local_q_prev,
                                    reinterpret_cast<uint16_t*>(use_skip_h4b ? mb.ffn_sub_out_bf16 : mb.sub_out_bf16),
                                    nullptr,
                                    dmr_q_el, H, dmr_bcols, (bd - 1) * dmr_bcols, 0, comm_stream_, 1ull)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                if (err_out) *err_out = "pp H16 Direct-MR wait_reduce(lag1) failed";
                                return false;
                            }
                        }
                        }
                    }
                    }
                    if (use_decoupled_tx) {
                        if (!check_cuda(cudaEventRecord(mb.ev_w2_rs, comm_stream_), "pp H16 dec w2_rs done", err_out)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            return false;
                        }
                        out_rs_launched = true;
                        return true;
                    }
                    if (dmr_lag1) {
                        const int last_bd = dmr_bands - 1;
                        float* d_local_q_last = mb.sub_out_f32 + static_cast<size_t>(last_bd) * dmr_q_el;
                        uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(use_skip_h4b ? mb.ffn_sub_out_bf16 : mb.sub_out_bf16);
                        if (defer_out != nullptr) {
                            defer_out->active         = true;
                            defer_out->d_local_q_last = d_local_q_last;
                            defer_out->dst_bf16       = dst_bf16;
                            defer_out->q_el           = dmr_q_el;
                            defer_out->bcols          = dmr_bcols;
                            defer_out->col_base       = last_bd * dmr_bcols;
                            defer_out->ev_w2_rs       = mb.ev_w2_rs;
                        } else {
                            ds41::pp_prof::ScopeGuard sg_cw2(pp_prof, L, ds41::pp_prof::Stage::kCommW2Rs, comm_stream_);
                            if (!comm_.w2_direct_mr_wait_reduce(
                                    d_local_q_last, dst_bf16, nullptr,
                                    dmr_q_el, H, dmr_bcols, last_bd * dmr_bcols, 0, comm_stream_, 0ull)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                if (err_out) *err_out = "pp H16 Direct-MR wait_reduce(drain) failed";
                                return false;
                            }
                            if (!check_cuda(cudaEventRecord(mb.ev_w2_rs, comm_stream_), "pp H16 dmr w2_rs done", err_out)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                return false;
                            }
                        }
                    } else {
                        if (!check_cuda(cudaEventRecord(mb.ev_w2_rs, comm_stream_), "pp H16 dmr w2_rs done", err_out)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            return false;
                        }
                    }
                    out_rs_launched = true;
                    return true;
                }
                if (prev_drain != nullptr && prev_drain->active) {
                    if (!drain_h16_pending(*prev_drain)) return false;
                }

                if (pp_prof.active()) pp_prof.gates().fallback_w2_calls++;
                const int n_tiles256 = H / 256; // 20
                const int nt_per_band = (mb.m <= 1024) ? 10 : ((mb.m <= 4096) ? 4 : ((mb.m <= 9728) ? 2 : 1));
                int ctr_idx = 0;
                const float* sh_ext = nullptr;
                if (run_shared && sh_precomputed) {
                    sh_ext = d_shared_out_ + static_cast<size_t>(sh_tok_off) * H;
                } else if (run_shared && !half_sh_inline) {
                    ds41::pp_prof::ScopeGuard sg_sh(pp_prof, L, ds41::pp_prof::Stage::kW2Shared, stream_);
                    if (!check_cuda(launch_linear_fp8_prequant(sh_fp8, sh_sc, lw.shared_w2, d_shared_out_, false,
                                                               mb.m, H, I_sh, 0, 0, stream_),
                                    "pp H16 staged shared_w2", err_out)) {
                        return false;
                    }
                    sh_ext = d_shared_out_;
                }
                const int step = resw2 ? prefill_p16b::w2_accumulator_tiles(mb.m) : nt_per_band;
                for (int nt0 = 0; nt0 < n_tiles256; nt0 += step) {
                    const int cur_nt = std::min(step, n_tiles256 - nt0);
                    if (resw2) {
                        if (half_sh_inline) {
                            ds41::pp_prof::ScopeGuard sg_sh(pp_prof, L, ds41::pp_prof::Stage::kW2Shared, stream_);
                            if (!launch_shared_w2_band(lw, sh_fp8, sh_sc, d_moe_out_band_,
                                                       mb.m, cur_nt * 256, nt0 * 256, cur_nt * 256)) {
                                return false;
                            }
                        }
                        ds41::pp_prof::ScopeGuard sg_rw2(pp_prof, L, ds41::pp_prof::Stage::kW2Routed, stream_);
                        if (!launch_resw2(sm_count, {nt0, cur_nt, H, 0, half_sh_inline,
                                                     prefill_p16b::env_w2_band_discard_l2()},
                                {sh_ext, d_moe_out_band_, d_moe_ticket_, mb.sub_out_f32, counters + ctr_idx++},
                                starts, ends, tok_sub)) return false;
                        continue;
                    }
                    if (half_sh_inline) {
                        ds41::pp_prof::ScopeGuard sg_sh(pp_prof, L, ds41::pp_prof::Stage::kW2Shared, stream_);
                        if (!check_cuda(launch_linear_fp8_prequant(
                                            sh_fp8, sh_sc, lw.shared_w2, mb.sub_out_f32 + nt0 * 256, false,
                                            mb.m, cur_nt * 256, I_sh, nt0 * 256, 0, stream_,
                                            1, 0, 0, H, 0, 0, nullptr, nullptr, /*c_evict_last=*/true, false),
                                        "pp H16 staged inline shared_w2", err_out)) {
                            return false;
                        }
                    }
                    ds41::pp_prof::ScopeGuard sg_rw2(pp_prof, L, ds41::pp_prof::Stage::kW2Routed, stream_);
                    if (h16_use_l2pin) {
                        const int grp = std::min(4, ds41_w2_p15l_nt_group(mb.m, cur_nt, 256, 0));
                        const size_t band_pin_bytes = static_cast<size_t>(mb.m) * static_cast<size_t>(grp) * 256u * sizeof(float);
                        ensure_w2_l2_pin_limit(band_pin_bytes);
                        StreamL2PolicyGuard l2_pin(stream_, d_moe_out_band_, band_pin_bytes,
                                                   l2_persist_cur_bytes_, l2_policy_max_win_bytes_);
                        rt_prefill_moe_w2_p15l_ldmat_kernel<128, 256, false, false>
                            <<<sm_count, 512, ds41_w2_p15l_smem_bytes<128, 256, false>(), stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            starts, d_active_exp_, tile_ei, tile_moff, num_tiles,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            sh_ext, d_moe_out_band_, d_moe_ticket_, mb.sub_out_f32, counters + (ctr_idx++),
                            H, nt0, cur_nt, H, 0, half_sh_inline, grp, ends, tok_sub, mb.m);
                    } else if (use_w2_p13e) {
                        rt_prefill_moe_w2_p13e_kernel<128, true><<<sm_count, 512, 65536, stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            starts, d_active_exp_, tile_ei, tile_moff, num_tiles,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            sh_ext, d_moe_out_band_, d_moe_ticket_, mb.sub_out_f32, counters + (ctr_idx++),
                            H, nt0, cur_nt, H, 0, half_sh_inline, 0, ends, tok_sub, mb.m);
                    } else {
                        rt_prefill_moe_w2_c4_opt_kernel<128, true><<<sm_count, 512, 65536, stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            starts, d_active_exp_, tile_ei, tile_moff, num_tiles,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            sh_ext, d_moe_out_band_, d_moe_ticket_, mb.sub_out_f32, counters + (ctr_idx++),
                            H, nt0, cur_nt, H, 0, half_sh_inline, ends, tok_sub, mb.m);
                    }
                }
                return true;
            };

            // Reserve B0 before draining the last one or two A bands.
            PendingH16DmrDrain pending_a_drain{};
            int h16_decoupled_global_bd = 0;
            bool h16_a_rs_done = false;
            if (!run_hybrid_w2_half(mbA, d_expert_offs_, d_expert_mid_, 0, 0, h16_sh_a_precomputed,
                                    h16_a_rs_done, nullptr, &pending_a_drain, &h16_decoupled_global_bd)) {
                return false;
            }
            if (!h16_a_rs_done) {
                if (!check_cuda(cudaGetLastError(), "pp H16 A staged W2 producer launch", err_out) ||
                    !check_cuda(cudaEventRecord(mbA.ev_ready, stream_), "pp H16 A w2 done", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(comm_stream_, mbA.ev_ready, 0), "pp H16 comm wait A w2", err_out)) {
                    return false;
                }
                if (!run_sp_reducescatter_f32_to_bf16(
                        mbA.sub_out_f32, use_skip_h4b ? mbA.ffn_sub_out_bf16 : mbA.sub_out_bf16,
                        static_cast<size_t>(Ma) * H, comm_stream_, err_out)) {
                    return false;
                }
                if (h16_use_discard) {
                    ds41::prefill_p15o::launch_p15o_discard_l2_range(
                        mbA.sub_out_f32, static_cast<size_t>(Ma) * static_cast<size_t>(H) * sizeof(float), comm_stream_);
                }
                if (!check_cuda(cudaEventRecord(mbA.ev_w2_rs, comm_stream_), "pp H16 A w2_rs done", err_out)) return false;
            }

            // Partitioned W2 B (overlapping COMM7 A w2_rs!) -> COMM8 (B w2_rs)
            bool h16_b_rs_done = false;
            if (!run_hybrid_w2_half(mbB, d_expert_mid_, d_expert_offs_ + 1, Ma, Ma, false,
                                    h16_b_rs_done, &pending_a_drain, nullptr, &h16_decoupled_global_bd)) {
                return false;
            }
            if (pending_a_drain.active && !drain_h16_pending(pending_a_drain)) return false;
            if (h16_use_discard) {
                ds41::prefill_p15o::launch_p15o_discard_dead_moe_buffers(
                    nullptr, 0u, nullptr, 0u,
                    d_moe_act_fp8_, static_cast<size_t>(M) * static_cast<size_t>(kTopK) * static_cast<size_t>(I_rank),
                    stream_);
            }
            if (!h16_b_rs_done) {
                if (!check_cuda(cudaGetLastError(), "pp H16 B staged W2 producer launch", err_out)) {
                    return false;
                }
                if (Mb_pad > Mb) {
                    if (!check_cuda(cudaMemsetAsync(
                            mbB.sub_out_f32 + static_cast<size_t>(Mb) * H, 0,
                            static_cast<size_t>(Mb_pad - Mb) * H * sizeof(float), stream_),
                            "pp H16 B staged pad memset", err_out)) {
                        return false;
                    }
                }
                if (!check_cuda(cudaEventRecord(mbB.ev_ready, stream_), "pp H16 B w2 done", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(comm_stream_, mbB.ev_ready, 0), "pp H16 comm wait B w2", err_out)) {
                    return false;
                }
                if (!run_sp_reducescatter_f32_to_bf16(
                        mbB.sub_out_f32, use_skip_h4b ? mbB.ffn_sub_out_bf16 : mbB.sub_out_bf16,
                        static_cast<size_t>(Mb_pad) * H, comm_stream_, err_out)) {
                    return false;
                }
                if (h16_use_discard) {
                    ds41::prefill_p15o::launch_p15o_discard_l2_range(
                        mbB.sub_out_f32, static_cast<size_t>(Mb_pad) * static_cast<size_t>(H) * sizeof(float), comm_stream_);
                }
                if (!check_cuda(cudaEventRecord(mbB.ev_w2_rs, comm_stream_), "pp H16 B w2_rs done", err_out)) return false;
            }
            }
        } else {
            // ---- MODE 1: Merge A+B -> 1x Unified M-Token MoE + m1_bands Split-AB RS ----
            const int I_rank = lw.experts.inter_per_rank;
            const int I_sh = lw.shared_w1.rows;
            // Pass 15R/16B: Hide shared_w2(A) inside COMM6 ONLY when not using Pass 16B L2-hot in-band shared_w2!
            const bool m1_inband_sh =
                run_shared && ds41::prefill_p16b::env_prefill_inband_shared_w2() &&
                ((I_sh & 31) == 0) && ((reinterpret_cast<uintptr_t>(lw.shared_w2.weight) & 15u) == 0u);
            if (run_shared && m1_shw2_ovl && !m1_inband_sh) {
                ds41::pp_prof::ScopeGuard sg_sh(pp_prof, L, ds41::pp_prof::Stage::kW2Shared, stream_);
                if (!check_cuda(launch_linear_fp8_prequant(d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, d_shared_out_, false,
                                                           Ma, H, I_sh, 0, 0, stream_),
                                "pp M1 ovl shared_w2 A", err_out)) {
                    return false;
                }
            }
            {
                ds41::pp_prof::ScopeGuard sg_wb(pp_prof, L, ds41::pp_prof::Stage::kWaitMoeAgB, stream_);
                if (!check_cuda(cudaStreamWaitEvent(stream_, mbB.ev_comm, 0), "pp M1 wait B moe_ag", err_out)) return false;
            }
            const int a4_mt = env_prefill_opt_enabled() ? 128 : ((M <= 2048) ? 64 : 128);
            const bool m1_use_l2pin = m1_p15q_ok && env_prefill_w2_l2pin() && use_w2_p13e &&
                                      (M >= 1024) && (l2_persist_max_bytes_ > 0u) && (l2_policy_max_win_bytes_ > 0u);
            const bool m1_use_discard = m1_p15q_ok && env_prefill_discard_l2() && (M >= 256);
            {
                ds41::pp_prof::ScopeGuard sg_ub(pp_prof, L, ds41::pp_prof::Stage::kUnpackShCsrB, stream_);
                launch_unified_b_and_csr(a4_mt);
            }

            {
                const int max_tiles = std::min(4096, (M * kTopK + a4_mt - 1) / a4_mt + kNumRoutedExperts);
                {
                ds41::pp_prof::ScopeGuard sg_w13(pp_prof, L, ds41::pp_prof::Stage::kW1W3, stream_);
                if (m1_use_m96) {
                    const int max_tiles_96 = std::min(4096, (M * kTopK + 95) / 96 + kNumRoutedExperts);
                    rt_prefill_moe_w1w3_p15l_ldmat_kernel<96, 192, false>
                        <<<dim3(I_rank / 192, max_tiles_96), ds41_w1w3_p15l_threads<96, 192>(),
                           ds41_w1w3_p15l_smem_bytes<96, 192, false>(), stream_>>>(
                        d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                        lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                        d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
                } else if (M >= 129 && env_prefill_opt_enabled()) {
                    const bool use_tma_w1w3_m1 = use_zero_unpack_L || ds41::prefill_moe_tma::can_use_moe_tma_w1w3(
                        M, H, I_rank, lw.experts.tma_w1w3_valid, m1_use_zipf,
                        ds41::prefill_moe_tma::env_moe_tma_w1w3_mode(),
                        reinterpret_cast<uintptr_t>(d_act_fp8_), reinterpret_cast<uintptr_t>(d_act_scale_),
                        128);
                    const bool use_p16a_m1 = !use_tma_w1w3_m1 && env_prefill_w1w3_p16a() && !m1_use_zipf &&
                                             ((H & 127) == 0) && ((I_rank % 96) == 0) &&
                                             (d_p16a_work_items_ != nullptr) && (d_p16a_num_work_ != nullptr);
                    if (use_tma_w1w3_m1) {
                        if (!launch_unified_tma_w1w3(max_tiles, a4_mt)) return false;
                    } else if (use_p16a_m1) {
                        if (pp_prof.active()) pp_prof.gates().p16a_w1w3_used = true;
                        const int n_tiles = I_rank / 96;
                        const int max_work = std::min(p16a_work_cap_, max_tiles * n_tiles);
                        auto* witems = static_cast<Ds41P16aWorkItem*>(d_p16a_work_items_);
                        rt_p16a_build_expert_work_kernel<<<1, 1, 0, stream_>>>(
                            d_expert_offs_, d_num_active_, 128, n_tiles, p16a_work_cap_,
                            witems, d_p16a_num_work_);
                        rt_prefill_moe_w1w3_p16a_kernel<128, false>
                            <<<max_work, 384, ds41_w1w3_p16a_dyn_smem_bytes<128>(), stream_>>>(
                            d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                            d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                            lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                            lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                            d_moe_act_fp8_, d_moe_act_sc_, H, I_rank, witems, d_p16a_num_work_);
                    } else {
                        rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I_rank / 96, max_tiles), 384, 57344, stream_>>>(
                            d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                            d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                            lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                            lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                            d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
                    }
                } else {
                    rt_moe_prefill_w1w3_a4_kernel<128><<<dim3(I_rank / 96, max_tiles), 384, 57344, stream_>>>(
                        d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                        lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                        d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
                }
                }
                // Pass 16B: Direct-MR W2 Slot-5 TX + In-Band L2-Hot shared_w2 in Mode 1 (consume agreed plan!)
                const auto mode1_direct_plan =
                    (pp_agreed_w2_plan_.active &&
                     pp_agreed_w2_plan_.mode == ds41::pingpong::PingPongMode::kAttnPingPongUnifiedMoe)
                        ? pp_agreed_w2_plan_.m1_direct
                        : ds41::prefill_p16b::plan_mode1_direct(
                              Ma, Mb, comm_.w2_direct_mr_max_q_bytes, ds41::prefill_p16b::env_w2_direct_mr_bands(),
                              /*p16l_valid=*/false, use_w2_p13e, m1_use_l2pin, ds41::prefill_p16b::env_w2_direct_mr_tx(),
                              comm_.w2_direct_mr_enabled, comm_.w2_direct_mr_ring_ds && comm_.w2_direct_mr_reserve_tx &&
                                  comm_.w2_direct_mr_signal_tx && comm_.w2_direct_mr_wait_reduce, d_moe_out_band_ != nullptr, W);
                const auto& m1_dmr_plan = mode1_direct_plan.wire;
                if (pp_prof.active()) {
                    pp_prof.gates().m1_direct = mode1_direct_plan.reason;
                    pp_prof.gates().m1_cap = comm_.w2_direct_mr_max_q_bytes;
                }
                last_prefill_diag_.m1_dmr_valid = m1_dmr_plan.valid ? 1 : 0;
                const float* sh_ptr = (run_shared && !m1_inband_sh) ? d_shared_out_ : nullptr;
                const bool use_tma_w2_m1 = ds41::prefill_moe_tma::can_use_moe_tma_w2(
                    M, H, I_rank, 128, lw.experts.tma_w2_valid,
                    ds41::prefill_moe_tma::env_moe_tma_w2_mode(),
                    reinterpret_cast<uintptr_t>(d_moe_act_fp8_));
                const bool p24b_candidate = ds41::ced_w2_p24b::should_use_m1_p24b(
                    m1_p24b, resw2, M, H, I_rank, cfg_.max_batch_tokens, m1_dmr_plan);
                const bool p24a_candidate = !resw2 && ds41::prefill_p24a::env_w2_p24a_enabled() && !use_tma_w2_m1;
                const bool can_fuse_sh = ds41::prefill_p24a::can_use_w2_p24a_fused_shared(
                    p24b_candidate || p24a_candidate, p24b_candidate || ds41::prefill_p24a::env_w2_p24a_fused_shared(),
                    run_shared, m1_inband_sh, (sh_ptr != nullptr), 0,
                    M, H, I_sh, lw.shared_w2.rows, lw.shared_w2.cols,
                    reinterpret_cast<uintptr_t>(d_shared_act_fp8_), reinterpret_cast<uintptr_t>(d_shared_act_sc_),
                    reinterpret_cast<uintptr_t>(lw.shared_w2.weight),
                    reinterpret_cast<uintptr_t>(lw.shared_w2.scale), I_rank);
                const bool use_p24b_m1 = p24b_candidate && can_fuse_sh;
                const bool use_p24a_m1 = p24a_candidate && !use_p24b_m1;
                const bool use_p24a_fused_sh = use_p24a_m1 && can_fuse_sh;
                if (use_p24b_m1 || m1_use_m96 || m1_use_zipf) {
                    rt_moe_build_tiles_seq_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                        d_expert_offs_, d_num_active_, use_p24b_m1 ? ds41::ced_w2_p24b::kP24bMTile : a4_mt, 4096,
                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, use_p24b_m1 ? d_moe_work_ctr_ : nullptr);
                }
                if (run_shared && !m1_inband_sh) {
                    ds41::pp_prof::ScopeGuard sg_sh(pp_prof, L, ds41::pp_prof::Stage::kW2Shared, stream_);
                    if (m1_shw2_ovl) {
                        if (!check_cuda(launch_linear_fp8_prequant(
                                            d_shared_act_fp8_ + static_cast<size_t>(Ma) * I_sh,
                                            d_shared_act_sc_  + static_cast<size_t>(Ma) * (I_sh / 32),
                                            lw.shared_w2, d_shared_out_ + static_cast<size_t>(Ma) * H, false,
                                            Mb, H, I_sh, 0, 0, stream_),
                                        "pp M1 ovl shared_w2 B", err_out)) {
                            return false;
                        }
                    } else {
                        if (!check_cuda(launch_linear_fp8_prequant(d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, d_shared_out_, false,
                                                                   M, H, I_sh, 0, 0, stream_),
                                        "pp M1 shared_w2", err_out)) {
                            return false;
                        }
                    }
                }
                if (!w2_width_ok(I_rank, use_p24a_m1 && (m1_dmr_plan.valid || (m1_staged_candidate && !m1_use_l2pin)))) return false;
                const bool m1_discard = ds41::prefill_p16b::env_w2_band_discard_l2();
                // With no ring and q_rows=M every token maps to local row
                // tok. Reuse the same epilogue for the staged [M,band_cols]
                // buffer, then let the existing A/B collectives consume it.
                auto launch_m1_p24a = [&](int blocks, float* dst, uint32_t* ctr, int nt, int count,
                                          int width, int bd, const ds41::comm::GpuRingDevState* ring, bool fuse_band,
                                          int tx_desc_idx = -1) {
                    const uint32_t d_idx = (tx_desc_idx >= 0)
                        ? static_cast<uint32_t>(tx_desc_idx)
                        : static_cast<uint32_t>(bd);
                    auto launch = [&](auto discard, auto fused, auto fresh, auto inter_w) {
                        rt_prefill_moe_w2_p24a_kernel<decltype(discard)::value, decltype(fused)::value,
                                                     false, false, P24aRawTx, decltype(fresh)::value,
                                                     false, false, decltype(inter_w)::value>
                            <<<blocks, 512, 65536, stream_>>>(
                                d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                sh_ptr, d_moe_out_band_, d_moe_ticket_, dst, ctr,
                                H, nt, count, width, bd * width, m1_inband_sh && !fused, count,
                                ring, d_idx, ring ? m1_dmr_plan.q_rows : M, ring ? Ma : 0,
                                Ma_sp_stride, Mb_sp_stride, nullptr, 0, M, -1, 0,
                                d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2.weight, lw.shared_w2.scale, M, 0,
                                ds41::p37b::reuse_w2_weights());
                    };
                    ds41::prefill_p24a::dispatch_p24a_band(m1_discard, fuse_band, fresh_w2, I_rank, launch);
                };
                if (m1_dmr_plan.valid) {
                    // Pass 16B Mode 1 Direct-MR Slot-5 TX + In-Band shared_w2 + Stitch-Free Split-AB RS!
                    //   - Deletes 335.5 MB d_shared_out_ DRAM R+W (in-band L2-hot shared_w2 into d_moe_out_band_!)
                    //   - Deletes 503.3 MB ds41_ring_stage_prefill_rs_f32_kernel copy (Direct-MR slot-5 TX!)
                    //   - Deletes 83.9 MB rt_sp_stitch_nbands_bf16_kernel (fused strided Split-AB BF16 reduce!)
                    //   - 10 bands x 512 cols @ 16K (8 MiB/peer <= 12 MiB slot) -> only 10% tail exposed!
                    const int dmr_bands    = m1_dmr_plan.num_bands;
                    const int dmr_tpb      = m1_dmr_plan.tiles_per_band;
                    const int dmr_bcols    = m1_dmr_plan.band_cols;
                    const int dmr_sub_nt   = m1_dmr_plan.sub_nt;
                    const int dmr_q_rows   = m1_dmr_plan.q_rows;
                    const size_t dmr_q_el  = m1_dmr_plan.q_elems;
                    const int dmr_sm_res   = ds41::prefill_p16b::env_w2_overlap_sm_reserve(true);
                    const int dmr_ovl_sm   = std::max(1, sm_count - dmr_sm_res);
                    if (pp_prof.active()) {
                        auto& g = pp_prof.gates();
                        g.w2_dmr_used    = true;
                        g.w2_dmr_bands   = dmr_bands;
                        g.w2_dmr_sub_nt  = dmr_sub_nt;
                        g.w2_dmr_sm_res  = dmr_sm_res;
                        g.w2_dmr_discard = m1_discard;
                    }
                    const auto* ring_ds    = static_cast<const ds41::comm::GpuRingDevState*>(comm_.w2_direct_mr_ring_ds);
                    if (!use_zero_unpack_L && !use_p24b_m1 &&
                        !check_cuda(cudaMemsetAsync(d_moe_work_ctr_, 0, 32 * sizeof(uint32_t), stream_),
                                    "pp M1 dmr work_ctr memset", err_out)) {
                        return false;
                    }
                    int ctr_idx = 0;
                    const bool dmr_lag1 =
                        (dmr_bands >= 2) &&
                        (dmr_q_el * sizeof(float) > comm_.w2_direct_mr_pairwise_min_bytes);
                    if (pp_prof.active()) {
                        auto& g = pp_prof.gates();
                        g.p24a_layers += use_p24a_m1;
                        g.p24a_fused_layers += use_p24a_fused_sh;
                        g.m1_p16b_layers += !resw2 && !use_p24b_m1 && !use_p24a_m1 && !use_tma_w2_m1;
                    }
                    const bool m1_use_agreed = pp_agreed_w2_plan_.active &&
                        pp_agreed_w2_plan_.mode == ds41::pingpong::PingPongMode::kAttnPingPongUnifiedMoe;
                    const int m1_decoupled_mode = m1_use_agreed
                        ? pp_agreed_w2_plan_.decoupled_mode
                        : ds41::prefill_p24a::env_w2_decoupled_tx_mode();
                    const uint32_t m1_ring_slots = m1_use_agreed
                        ? pp_agreed_w2_plan_.ring_slots
                        : comm_.w2_direct_mr_ring_slots;
                    const bool m1_use_decoupled_tx = m1_use_agreed
                        ? pp_agreed_w2_plan_.decoupled_tx
                        : ds41::prefill_p24a::can_use_w2_decoupled_tx_unified(
                              ds41::prefill_p24a::env_w2_decoupled_tx_unified(),
                              m1_decoupled_mode, resw2,
                              m1_dmr_plan.valid, dmr_bands, dmr_q_el * sizeof(float),
                              comm_.w2_direct_mr_pairwise_min_bytes,
                              static_cast<bool>(comm_.w2_direct_mr_signal_tx_decoupled) &&
                                  static_cast<bool>(comm_.w2_direct_mr_wait_reduce_band),
                              m1_ring_slots);
                    const bool m1_decoupled_late_rx = m1_use_decoupled_tx && (m1_decoupled_mode >= 2);
                    const bool use_p24a_early_res = !m1_use_decoupled_tx && ds41::prefill_p24a::can_use_p24a_early_reserve(
                        ds41::prefill_p24a::env_w2_p24a_enabled(),
                        ds41::prefill_p24a::env_w2_p24a_early_reserve(),
                        static_cast<bool>(comm_.w2_direct_mr_reserve_tx_ahead), dmr_bands);
                    const size_t p24a_acc_bytes =
                        static_cast<size_t>(M) * static_cast<size_t>(std::min(dmr_tpb, dmr_sub_nt)) * 256u * sizeof(float);
                    const auto p24a_l2 = (use_p24a_m1 || resw2)
                        ? ds41::prefill_p24a::plan_p24a_l2_pin(
                              p24a_acc_bytes, l2_persist_cur_bytes_, l2_policy_max_win_bytes_,
                              ds41::prefill_p24a::env_w2_p24a_l2pin_mb())
                        : ds41::prefill_p24a::P24aL2PinPlan{};

                    struct M1DmrTxPoisonGuard {
                        const std::function<void()>& poison;
                        bool armed = false;
                        ~M1DmrTxPoisonGuard() { if (armed && poison) poison(); }
                    } m1_dmr_poison_guard{comm_.poison_ring, false};

                    m1_dmr_poison_guard.armed = true;
                    if (!m1_use_decoupled_tx) {
                        if (!comm_.w2_direct_mr_reserve_tx(
                                0u, dmr_q_el, m1_dmr_plan.pad_zero_start_elem, m1_dmr_plan.pad_zero_count,
                                d_sub_out_, comm_stream_, m1_dmr_plan.pad_rank_mask) ||
                            !check_cuda(cudaEventRecord(sp_w2_tx_ev_[0], comm_stream_), "pp M1 tx_ev[0]", err_out)) {
                            if (err_out && err_out->empty()) *err_out = "pp M1 Direct-MR reserve_tx[0] failed";
                            return false;
                        }
                        if (use_p24a_early_res) {
                            float* d_local_q_1 = d_sub_out_ + dmr_q_el;
                            if (!comm_.w2_direct_mr_reserve_tx_ahead(
                                    1u, dmr_q_el, m1_dmr_plan.pad_zero_start_elem, m1_dmr_plan.pad_zero_count,
                                    d_local_q_1, comm_stream_, m1_dmr_plan.pad_rank_mask, 2ull) ||
                                !check_cuda(cudaEventRecord(sp_w2_tx_ev_[1], comm_stream_), "pp M1 tx_ev[1] ahead", err_out)) {
                                if (err_out && err_out->empty()) *err_out = "pp M1 Direct-MR reserve_tx_ahead[1] failed";
                                return false;
                            }
                        }
                    }
                    {
                    StreamL2PolicyGuard p24a_l2_guard(
                        stream_,
                        p24a_l2.active ? static_cast<void*>(d_moe_out_band_) : nullptr,
                        p24a_l2.win_bytes, p24a_l2.pin_bytes, l2_policy_max_win_bytes_);
                    for (int bd = 0; bd < dmr_bands; ++bd) {
                        const uint32_t bslot = m1_use_decoupled_tx
                            ? (static_cast<uint32_t>(bd) % m1_ring_slots)
                            : static_cast<uint32_t>(bd);
                        const bool fuse_band = m1_use_decoupled_tx
                            ? use_p24a_fused_sh
                            : (use_p24a_fused_sh && !p39e::stage_before_credit(
                                  p39e_tx_stage, bd, false, dmr_lag1, use_p24a_early_res));
                        const int band_sm = (bd == 0) ? sm_count : dmr_ovl_sm;
                        float* d_local_q_bd = d_sub_out_ + static_cast<size_t>(bd) * dmr_q_el;
                        const int nt_begin = bd * dmr_tpb;
                        const int nt_end   = nt_begin + dmr_tpb;
                        const uint32_t desc_idx = m1_use_decoupled_tx ? 0u : static_cast<uint32_t>(bd);
                        for (int nt0 = nt_begin; nt0 < nt_end; nt0 += dmr_sub_nt) {
                            const int cur_nt = std::min(dmr_sub_nt, nt_end - nt0);
                            if (m1_inband_sh && !fuse_band && !use_p24b_m1) {
                                ds41::pp_prof::ScopeGuard sg_sh(pp_prof, L, ds41::pp_prof::Stage::kW2Shared, stream_);
                                if (!launch_shared_w2_band(
                                        lw, d_shared_act_fp8_, d_shared_act_sc_, d_moe_out_band_,
                                        M, cur_nt * 256, nt0 * 256, cur_nt * 256)) {
                                    return false;
                                }
                            }
                            if (nt0 == nt_begin) {
                                ds41::pp_prof::ScopeGuard sg_txw(
                                    pp_prof, L,
                                    (bd == 0) ? ds41::pp_prof::Stage::kW2WaitTx0 : ds41::pp_prof::Stage::kW2WaitTxN,
                                    stream_);
                                if (m1_use_decoupled_tx) {
                                    if (!m1_decoupled_late_rx && bd >= static_cast<int>(m1_ring_slots)) {
                                        if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[bslot], 0),
                                                        "pp M1 wait rx_reuse_ev", err_out)) {
                                            return false;
                                        }
                                    }
                                    if (!comm_.w2_direct_mr_reserve_tx(
                                            0u, dmr_q_el, m1_dmr_plan.pad_zero_start_elem,
                                            m1_dmr_plan.pad_zero_count, d_local_q_bd, stream_,
                                            m1_dmr_plan.pad_rank_mask)) {
                                        if (err_out && err_out->empty()) *err_out = "pp M1 Decoupled reserve_tx failed";
                                        return false;
                                    }
                                } else {
                                    if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[bd], 0), "pp M1 wait tx_ev", err_out)) {
                                        return false;
                                    }
                                }
                            }
                            ds41::pp_prof::ScopeGuard sg_rw2(pp_prof, L, ds41::pp_prof::Stage::kW2Routed, stream_);
                            uint32_t* ctr_ptr = d_moe_work_ctr_ + (ctr_idx++);
                            if (resw2) {
                                if (!launch_resw2(band_sm,
                                        {nt0, cur_nt, dmr_bcols, bd * dmr_bcols, m1_inband_sh, m1_discard},
                                        {sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_bd, ctr_ptr,
                                         ring_ds, bd, dmr_q_rows, Ma, Ma_sp_stride, Mb_sp_stride},
                                        d_expert_offs_)) return false;
                            } else if (use_p24b_m1) {
                                auto launch = [&](auto discard) {
                                    ds41::ced_w2_p24b::rt_ced_w2_direct_mr_p24b_kernel<
                                        576, 2, 2, decltype(discard)::value, false, true>
                                        <<<band_sm * 3, 128, 0, stream_>>>(
                                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                        d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                        nullptr, d_moe_out_band_, d_moe_ticket_, d_local_q_bd, ctr_ptr,
                                        H, bd * dmr_bcols, dmr_bcols, true, ring_ds, desc_idx, dmr_q_rows, -1, false,
                                        ds41::ced_w2_p24b::SharedW2{d_shared_act_fp8_, d_shared_act_sc_,
                                                                   lw.shared_w2.weight, lw.shared_w2.scale, M},
                                        Ma, Ma_sp_stride, Mb_sp_stride);
                                };
                                if (m1_discard) launch(std::true_type{});
                                else launch(std::false_type{});
                            } else if (use_p24a_m1) {
                                launch_m1_p24a(band_sm, d_local_q_bd, ctr_ptr, nt0, cur_nt, dmr_bcols, bd, ring_ds, fuse_band,
                                               static_cast<int>(desc_idx));
                            } else if (m1_discard) {
                                if (!use_tma_w2_m1 || !ds41::prefill_moe_tma::launch_prefill_moe_w2_tma<false, true, true, 0>(
                                        d_moe_act_fp8_, d_moe_act_sc_, static_cast<size_t>(M) * kTopK,
                                        d_expert_rows_, d_pair_slot_, d_expert_offs_, d_active_exp_,
                                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                        lw.experts.d_w2_tmaps, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                        lw.experts.w2_stack_tmap, lw.experts.w2_stack_valid,
                                        sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_bd, ctr_ptr,
                                        band_sm, H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, m1_inband_sh, cur_nt,
                                        ring_ds, desc_idx, dmr_q_rows, Ma, Ma_sp_stride, Mb_sp_stride, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, -1, stream_)) {
                                    rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<band_sm, 512, 65536, stream_>>>(
                                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                        d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                        sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_bd, ctr_ptr,
                                        H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, m1_inband_sh, cur_nt,
                                        ring_ds, desc_idx, dmr_q_rows, Ma, Ma_sp_stride, Mb_sp_stride);
                                }
                            } else {
                                if (!use_tma_w2_m1 || !ds41::prefill_moe_tma::launch_prefill_moe_w2_tma<false, true, false, 0>(
                                        d_moe_act_fp8_, d_moe_act_sc_, static_cast<size_t>(M) * kTopK,
                                        d_expert_rows_, d_pair_slot_, d_expert_offs_, d_active_exp_,
                                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                        lw.experts.d_w2_tmaps, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                        lw.experts.w2_stack_tmap, lw.experts.w2_stack_valid,
                                        sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_bd, ctr_ptr,
                                        band_sm, H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, m1_inband_sh, cur_nt,
                                        ring_ds, desc_idx, dmr_q_rows, Ma, Ma_sp_stride, Mb_sp_stride, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, -1, stream_)) {
                                    rt_prefill_moe_w2_p16b_kernel<128, false, true, false><<<band_sm, 512, 65536, stream_>>>(
                                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                        d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                        sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_bd, ctr_ptr,
                                        H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, m1_inband_sh, cur_nt,
                                        ring_ds, desc_idx, dmr_q_rows, Ma, Ma_sp_stride, Mb_sp_stride);
                                }
                            }
                        }
                        if (!check_cuda(cudaGetLastError(), "pp M1 W2 producer launch", err_out)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            return false;
                        }
                        if (m1_use_decoupled_tx) {
                            if (m1_decoupled_late_rx && bd >= static_cast<int>(m1_ring_slots)) {
                                ds41::pp_prof::ScopeGuard sg_lrx(
                                    pp_prof, L, ds41::pp_prof::Stage::kW2WaitTxN, stream_);
                                if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[bslot], 0),
                                                "pp M1 wait late rx_reuse_ev", err_out)) {
                                    return false;
                                }
                            }
                            if (bd + 1 == dmr_bands && dmr_bands >= static_cast<int>(m1_ring_slots)) {
                                const uint32_t next_bslot = (bslot + 1u) % m1_ring_slots;
                                if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[next_bslot], 0),
                                                "pp M1 wait tail rx_reuse_ev", err_out)) {
                                    return false;
                                }
                            }
                            ++comm_seq_;
                            if (!comm_.w2_direct_mr_signal_tx_decoupled(dmr_q_el, stream_, 0u, bslot)) {
                                if (err_out) *err_out = "pp M1 Decoupled signal_tx failed";
                                return false;
                            }
                            if (!check_cuda(cudaEventRecord(sp_w2_ev_[bslot], stream_), "pp M1 dec w2_ev", err_out) ||
                                !check_cuda(cudaStreamWaitEvent(comm_stream_, sp_w2_ev_[bslot], 0),
                                            "pp M1 comm wait dec w2_ev", err_out)) {
                                return false;
                            }
                            {
                            ds41::pp_prof::ScopeGuard sg_cw2(pp_prof, L, ds41::pp_prof::Stage::kCommW2Rs, comm_stream_);
                            if (!comm_.w2_direct_mr_wait_reduce_band(
                                    d_local_q_bd,
                                    reinterpret_cast<uint16_t*>(use_skip_h4b ? mbA.ffn_sub_out_bf16 : mbA.sub_out_bf16),
                                    reinterpret_cast<uint16_t*>(use_skip_h4b ? mbB.ffn_sub_out_bf16 : mbB.sub_out_bf16),
                                    dmr_q_el, H, dmr_bcols, bd * dmr_bcols, Ma_sp_stride, comm_stream_, bslot)) {
                                if (err_out) *err_out = "pp M1 Decoupled wait_reduce_band failed";
                                return false;
                            }
                            }
                            if (!check_cuda(cudaEventRecord(sp_w2_tx_ev_[bslot], comm_stream_),
                                            "pp M1 dec rx_reuse_ev", err_out)) {
                                return false;
                            }
                            continue;
                        }
                        if (!check_cuda(cudaEventRecord(sp_w2_ev_[bd], stream_), "pp M1 dmr w2_ev", err_out) ||
                            !check_cuda(cudaStreamWaitEvent(comm_stream_, sp_w2_ev_[bd], 0), "pp M1 dmr comm wait", err_out)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            return false;
                        }
                        ++comm_seq_;
                        {
                        ds41::pp_prof::ScopeGuard sg_cw2(pp_prof, L, ds41::pp_prof::Stage::kCommW2Rs, comm_stream_);
                        if (!comm_.w2_direct_mr_signal_tx(dmr_q_el, comm_stream_, desc_idx)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            if (err_out) *err_out = "pp M1 Direct-MR signal_tx failed";
                            return false;
                        }
                        if (use_p24a_early_res) {
                            if (bd + 2 < dmr_bands) {
                                float* d_local_q_ahead = d_sub_out_ + static_cast<size_t>(bd + 2) * dmr_q_el;
                                if (!comm_.w2_direct_mr_reserve_tx_ahead(
                                        static_cast<uint32_t>(bd + 2), dmr_q_el,
                                        m1_dmr_plan.pad_zero_start_elem, m1_dmr_plan.pad_zero_count,
                                        d_local_q_ahead, comm_stream_, m1_dmr_plan.pad_rank_mask, 2ull) ||
                                    !check_cuda(cudaEventRecord(sp_w2_tx_ev_[bd + 2], comm_stream_), "pp M1 tx_ev ahead", err_out)) {
                                    if (comm_.poison_ring) comm_.poison_ring();
                                    if (err_out && err_out->empty()) *err_out = "pp M1 Direct-MR reserve_tx_ahead failed";
                                    return false;
                                }
                            }
                        } else if (bd + 1 < dmr_bands) {
                            float* d_local_q_next = d_sub_out_ + static_cast<size_t>(bd + 1) * dmr_q_el;
                            if (!comm_.w2_direct_mr_reserve_tx(
                                    static_cast<uint32_t>(bd + 1), dmr_q_el,
                                    m1_dmr_plan.pad_zero_start_elem, m1_dmr_plan.pad_zero_count,
                                    d_local_q_next, comm_stream_, m1_dmr_plan.pad_rank_mask) ||
                                !check_cuda(cudaEventRecord(sp_w2_tx_ev_[bd + 1], comm_stream_), "pp M1 tx_ev", err_out)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                if (err_out && err_out->empty()) *err_out = "pp M1 Direct-MR reserve_tx failed";
                                return false;
                            }
                        }
                        if (!dmr_lag1) {
                            if (!comm_.w2_direct_mr_wait_reduce(
                                    d_local_q_bd,
                                    reinterpret_cast<uint16_t*>(use_skip_h4b ? mbA.ffn_sub_out_bf16 : mbA.sub_out_bf16),
                                    reinterpret_cast<uint16_t*>(use_skip_h4b ? mbB.ffn_sub_out_bf16 : mbB.sub_out_bf16),
                                    dmr_q_el, H, dmr_bcols, bd * dmr_bcols, Ma_sp_stride, comm_stream_, 0ull)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                if (err_out) *err_out = "pp M1 Direct-MR wait_reduce failed";
                                return false;
                            }
                        } else if (bd > 0) {
                            float* d_local_q_prev = d_sub_out_ + static_cast<size_t>(bd - 1) * dmr_q_el;
                            if (!comm_.w2_direct_mr_wait_reduce(
                                    d_local_q_prev,
                                    reinterpret_cast<uint16_t*>(use_skip_h4b ? mbA.ffn_sub_out_bf16 : mbA.sub_out_bf16),
                                    reinterpret_cast<uint16_t*>(use_skip_h4b ? mbB.ffn_sub_out_bf16 : mbB.sub_out_bf16),
                                    dmr_q_el, H, dmr_bcols, (bd - 1) * dmr_bcols, Ma_sp_stride, comm_stream_, 1ull)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                if (err_out) *err_out = "pp M1 Direct-MR wait_reduce(lag1) failed";
                                return false;
                            }
                        }
                        }
                    }
                    }
                    if (dmr_lag1 && !m1_use_decoupled_tx) {
                        ds41::pp_prof::ScopeGuard sg_cw2(pp_prof, L, ds41::pp_prof::Stage::kCommW2Rs, comm_stream_);
                        const int last_bd = dmr_bands - 1;
                        float* d_local_q_last = d_sub_out_ + static_cast<size_t>(last_bd) * dmr_q_el;
                        if (!comm_.w2_direct_mr_wait_reduce(
                                d_local_q_last,
                                reinterpret_cast<uint16_t*>(use_skip_h4b ? mbA.ffn_sub_out_bf16 : mbA.sub_out_bf16),
                                reinterpret_cast<uint16_t*>(use_skip_h4b ? mbB.ffn_sub_out_bf16 : mbB.sub_out_bf16),
                                dmr_q_el, H, dmr_bcols, last_bd * dmr_bcols, Ma_sp_stride, comm_stream_, 0ull)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            if (err_out) *err_out = "pp M1 Direct-MR wait_reduce(drain) failed";
                            return false;
                        }
                    }
                    if (!check_cuda(cudaEventRecord(mbA.ev_w2_rs, comm_stream_), "pp M1 dmr A w2_rs", err_out) ||
                        !check_cuda(cudaEventRecord(mbB.ev_w2_rs, comm_stream_), "pp M1 dmr B w2_rs", err_out)) {
                        return false;
                    }
                    m1_dmr_poison_guard.armed = false;
                    m1_prev_stitch_bands = 0;
                } else {
                const bool staged_p24a = m1_staged_candidate && use_p24a_m1 && !m1_use_l2pin &&
                    d_moe_out_band_ && d_moe_ticket_ && d_moe_work_ctr_;
                if (pp_prof.active()) {
                    auto& g = pp_prof.gates();
                    ++g.fallback_w2_calls;
                    g.staged_p24a_layers += staged_p24a;
                    g.p24a_layers += staged_p24a;
                    g.p24a_fused_layers += staged_p24a && use_p24a_fused_sh;
                }
                // m1_bands Split-AB W2 + RS fallback (with L2-hot in-band shared_w2 when DS41_PREFILL_INBAND_SHARED_W2=1!)
                const int nt_per_sub = (M <= 1024) ? 10 : ((M <= 4096) ? 4 : ((M <= 8192) ? 2 : 1));
                const float* m1_sh_ptr = (run_shared && !m1_inband_sh) ? d_shared_out_ : nullptr;
                if (!use_zero_unpack_L &&
                    !check_cuda(cudaMemsetAsync(d_moe_work_ctr_, 0, 32 * sizeof(uint32_t), stream_),
                                "pp M1 staged work_ctr memset", err_out)) {
                    return false;
                }
                int ctr_idx = 0;
                bool m1_used_cyc = false;
                size_t m1_cyc_bytes = 0u;
                for (int bd = 0; bd < m1_bands; ++bd) {
                    const int band_sm = (bd == 0) ? sm_count : overlap_sm_count;
                    float* d_band_f32 = d_sub_out_ + static_cast<size_t>(bd) * static_cast<size_t>(M_pad) * m1_band_cols;
                    const int nt_begin = bd * m1_tiles_per_band;
                    const int nt_end   = nt_begin + m1_tiles_per_band;
                    ds41::pp_prof::ScopeGuard sg_band(pp_prof, L, ds41::pp_prof::Stage::kW2Staged, stream_);
                    if (staged_p24a || resw2) {
                        const int group = ds41::prefill_p16b::w2_accumulator_tiles(M);
                        for (int nt = nt_begin; nt < nt_end; nt += group) {
                            const int count = std::min(group, nt_end - nt);
                            if (m1_inband_sh && !use_p24a_fused_sh) {
                                if (!launch_shared_w2_band(lw, d_shared_act_fp8_, d_shared_act_sc_, d_moe_out_band_,
                                                           M, count * 256, nt * 256, count * 256)) {
                                    return false;
                                }
                            }
                            uint32_t* ctr = d_moe_work_ctr_ + ctr_idx++;
                            if (resw2) {
                                if (!launch_resw2(band_sm,
                                        {nt, count, m1_band_cols, bd * m1_band_cols, m1_inband_sh, m1_discard},
                                        {sh_ptr, d_moe_out_band_, d_moe_ticket_, d_band_f32, ctr},
                                        d_expert_offs_)) return false;
                            } else {
                                launch_m1_p24a(band_sm, d_band_f32, ctr, nt, count, m1_band_cols,
                                               bd, nullptr, use_p24a_fused_sh);
                            }
                        }
                    } else if (m1_use_l2pin) {
                        const int grp = std::min(4, ds41_w2_p15l_nt_group(M, m1_tiles_per_band, 256, 0));
                        const size_t band_pin_bytes = static_cast<size_t>(M) * static_cast<size_t>(grp) * 256u * sizeof(float);
                        m1_used_cyc = true;
                        if (band_pin_bytes > m1_cyc_bytes) m1_cyc_bytes = band_pin_bytes;
                        ensure_w2_l2_pin_limit(band_pin_bytes);
                        StreamL2PolicyGuard l2_pin(stream_, d_moe_out_band_, band_pin_bytes,
                                                   l2_persist_cur_bytes_, l2_policy_max_win_bytes_);
                        if (m1_inband_sh) {
                            for (int nt0 = nt_begin; nt0 < nt_end; nt0 += nt_per_sub) {
                                const int cur_nt = std::min(nt_per_sub, nt_end - nt0);
                                if (!check_cuda(launch_linear_fp8_prequant(
                                                    d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2,
                                                    d_band_f32 + (nt0 - nt_begin) * 256, false,
                                                    M, cur_nt * 256, I_sh, nt0 * 256, 0, stream_,
                                                    1, 0, 0, m1_band_cols, 0, 0, nullptr, nullptr, /*c_evict_last=*/true, false),
                                                "pp M1 inband shared_w2", err_out)) {
                                    return false;
                                }
                                rt_prefill_moe_w2_p15l_ldmat_kernel<128, 256, false, false>
                                    <<<band_sm, 512, ds41_w2_p15l_smem_bytes<128, 256, false>(), stream_>>>(
                                    d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                    d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    nullptr, d_moe_out_band_, d_moe_ticket_,
                                    d_band_f32, d_moe_work_ctr_ + (ctr_idx++),
                                    H, nt0, cur_nt, m1_band_cols, bd * m1_band_cols, /*shared_in_band=*/true, std::min(grp, cur_nt));
                            }
                        } else {
                            rt_prefill_moe_w2_p15l_ldmat_kernel<128, 256, false, false>
                                <<<band_sm, 512, ds41_w2_p15l_smem_bytes<128, 256, false>(), stream_>>>(
                                d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                m1_sh_ptr, d_moe_out_band_, d_moe_ticket_,
                                d_band_f32, d_moe_work_ctr_ + (ctr_idx++),
                                H, nt_begin, m1_tiles_per_band, m1_band_cols, bd * m1_band_cols, /*shared_in_band=*/false, grp);
                        }
                    } else if (use_w2_p13e) {
                        if (m1_inband_sh) {
                            for (int nt0 = nt_begin; nt0 < nt_end; nt0 += nt_per_sub) {
                                const int cur_nt = std::min(nt_per_sub, nt_end - nt0);
                                if (!check_cuda(launch_linear_fp8_prequant(
                                                    d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2,
                                                    d_band_f32 + (nt0 - nt_begin) * 256, false,
                                                    M, cur_nt * 256, I_sh, nt0 * 256, 0, stream_,
                                                    1, 0, 0, m1_band_cols, 0, 0, nullptr, nullptr, /*c_evict_last=*/true, false),
                                                "pp M1 inband shared_w2", err_out)) {
                                    return false;
                                }
                                rt_prefill_moe_w2_p13e_kernel<128, true><<<band_sm, 512, 65536, stream_>>>(
                                    d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                    d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    nullptr, d_moe_out_band_, d_moe_ticket_,
                                    d_band_f32, d_moe_work_ctr_ + (ctr_idx++),
                                    H, nt0, cur_nt, m1_band_cols, bd * m1_band_cols, /*shared_in_band=*/true);
                            }
                        } else {
                            rt_prefill_moe_w2_p13e_kernel<128, true><<<band_sm, 512, 65536, stream_>>>(
                                d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                m1_sh_ptr, d_moe_out_band_, d_moe_ticket_,
                                d_band_f32, d_moe_work_ctr_ + (ctr_idx++),
                                H, nt_begin, m1_tiles_per_band, m1_band_cols, bd * m1_band_cols, /*shared_in_band=*/false);
                        }
                    } else {
                        for (int nt0 = nt_begin; nt0 < nt_end; nt0 += nt_per_sub) {
                            const int cur_nt = std::min(nt_per_sub, nt_end - nt0);
                            if (m1_inband_sh) {
                                if (!check_cuda(launch_linear_fp8_prequant(
                                                    d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2,
                                                    d_band_f32 + (nt0 - nt_begin) * 256, false,
                                                    M, cur_nt * 256, I_sh, nt0 * 256, 0, stream_,
                                                    1, 0, 0, m1_band_cols, 0, 0, nullptr, nullptr, /*c_evict_last=*/true, false),
                                                "pp M1 inband shared_w2", err_out)) {
                                    return false;
                                }
                            }
                            rt_prefill_moe_w2_c4_opt_kernel<128, true><<<band_sm, 512, 65536, stream_>>>(
                                d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                m1_sh_ptr, d_moe_out_band_, d_moe_ticket_,
                                d_band_f32, d_moe_work_ctr_ + (ctr_idx++),
                                H, nt0, cur_nt, m1_band_cols, bd * m1_band_cols, /*shared_in_band=*/m1_inband_sh);
                        }
                    }
                    if (!check_cuda(cudaGetLastError(), "pp M1 staged W2 producer launch", err_out)) {
                        return false;
                    }
                    if (Mb_pad > Mb) {
                        if (!check_cuda(cudaMemsetAsync(
                                d_band_f32 + static_cast<size_t>(M) * m1_band_cols, 0,
                                static_cast<size_t>(Mb_pad - Mb) * m1_band_cols * sizeof(float), stream_),
                                "pp M1 staged pad memset", err_out)) {
                            return false;
                        }
                    }
                    sg_band.stop();
                    if (!check_cuda(cudaEventRecord(sp_w2_ev_[bd], stream_), "pp M1 w2 band ev", err_out) ||
                        !check_cuda(cudaStreamWaitEvent(comm_stream_, sp_w2_ev_[bd], 0), "pp M1 comm wait band", err_out)) {
                        return false;
                    }
                    ds41::pp_prof::ScopeGuard sg_rs(pp_prof, L, ds41::pp_prof::Stage::kCommW2Rs, comm_stream_);
                    __nv_bfloat16* d_bf16_a = d_sub_out_band_bf16_ + static_cast<size_t>(bd) * static_cast<size_t>(Ma_sp_stride) * m1_band_cols;
                    __nv_bfloat16* d_bf16_b = d_sub_out_band_bf16_ + static_cast<size_t>(Ma_sp_stride) * H +
                                              static_cast<size_t>(bd) * static_cast<size_t>(Mb_sp_stride) * m1_band_cols;
                    if (!run_sp_reducescatter_f32_to_bf16(
                            d_band_f32, d_bf16_a, static_cast<size_t>(Ma_pad) * m1_band_cols, comm_stream_, err_out)) {
                        return false;
                    }
                    if (bd == m1_bands - 1) {
                        if (!check_cuda(cudaEventRecord(mbA.ev_w2_rs, comm_stream_), "pp M1 A w2_rs done", err_out)) return false;
                    }
                    if (!run_sp_reducescatter_f32_to_bf16(
                            d_band_f32 + static_cast<size_t>(Ma) * m1_band_cols,
                            d_bf16_b, static_cast<size_t>(Mb_pad) * m1_band_cols, comm_stream_, err_out)) {
                        return false;
                    }
                    if (m1_use_discard) {
                        ds41::prefill_p15o::launch_p15o_discard_l2_range(
                            d_band_f32, static_cast<size_t>(M_pad) * static_cast<size_t>(m1_band_cols) * sizeof(float), comm_stream_);
                    }
                    if (bd == m1_bands - 1) {
                        if (!check_cuda(cudaEventRecord(mbB.ev_w2_rs, comm_stream_), "pp M1 B w2_rs done", err_out)) return false;
                    }
                }
                if (m1_use_discard) {
                    ds41::prefill_p15o::launch_p15o_discard_dead_moe_buffers(
                        m1_used_cyc ? d_moe_out_band_ : nullptr,
                        m1_used_cyc ? m1_cyc_bytes : 0u,
                        (run_shared && !m1_inband_sh) ? d_shared_out_ : nullptr,
                        (run_shared && !m1_inband_sh) ? (static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float)) : 0u,
                        d_moe_act_fp8_, static_cast<size_t>(M) * static_cast<size_t>(kTopK) * static_cast<size_t>(I_rank),
                        stream_);
                }
                m1_prev_stitch_bands = m1_bands;
                }
            }
        }

        if (is_last) {
            ds41::pp_prof::ScopeGuard sg_fin(pp_prof, L, ds41::pp_prof::Stage::kFinalPost, stream_);
            // Close final layer FFN post-update for BOTH A and B into d_h4_a_!
            // Pass 16B+16C: Supports Direct-MR contiguous FFN output (m1_prev_stitch_bands==0),
            // fused Mode-1 band stitch (m1_prev_stitch_bands>0 && m_sp==m_sp_stride), AND h4_b-skip!
            const bool fin_m1_has_bands = needs_band_stitch && (m1_prev_stitch_bands > 0);
            if (!check_cuda(cudaStreamWaitEvent(stream_, mbA.ev_w2_rs, 0), "pp fin wait A w2_rs", err_out)) {
                if (comm_.poison_ring) comm_.poison_ring();
                return false;
            }
            const bool fin_a_fuse = fin_m1_has_bands && (use_skip_h4b || (Ma_sp == Ma_sp_stride));
            if (fin_m1_has_bands && !fin_a_fuse) {
                rt_sp_stitch_nbands_bf16_kernel<<<dim3((H / 8 + 255) / 256, Ma_sp_stride), 256, 0, stream_>>>(
                    mbA.ffn_sub_out_bf16, mbA.sub_out_bf16, Ma_sp_stride, H / m1_prev_stitch_bands, m1_prev_stitch_bands);
            }
            if (Ma_sp > 0) {
                const int fin_a_bcols = fin_a_fuse ? (H / m1_prev_stitch_bands) : 0;
                const __nv_bfloat16* fin_a_sub = (fin_a_fuse || use_skip_h4b) ? mbA.ffn_sub_out_bf16 : mbA.sub_out_bf16;
                if (glp_fold_at_exit && use_skip_h4b) {
                    if (!glp_post_fold_skip_h4b(mbA, L, fin_a_sub, fin_a_bcols)) return false;
                } else if (use_skip_h4b) {
                    rt_mhc_post_update_skip_h4b_kernel<<<dim3((H / 8 + 255) / 256, Ma_sp), 256, 0, stream_>>>(
                        mbA.h4_a, mbA.sub_out_bf16, mbA.post, mbA.comb,
                        fin_a_sub, mbA.ffn_post, mbA.ffn_comb, Ma_sp, H, fin_a_bcols, Ma_sp_stride);
                } else {
                    rt_mhc_post_update_kernel<true><<<dim3((H / 8 + 255) / 256, Ma_sp), 256, 0, stream_>>>(
                        mbA.h4_b, fin_a_sub, mbA.post, mbA.comb, mbA.h4_a, Ma_sp, H, fin_a_bcols);
                    if (glp_fold_at_exit && !glp_fold_rows(mbA, L)) return false;
                }
            }

            if (!check_cuda(cudaStreamWaitEvent(stream_, mbB.ev_w2_rs, 0), "pp fin wait B w2_rs", err_out)) {
                if (comm_.poison_ring) comm_.poison_ring();
                return false;
            }
            const bool fin_b_fuse = fin_m1_has_bands && (use_skip_h4b || (Mb_sp == Mb_sp_stride));
            if (fin_m1_has_bands && !fin_b_fuse) {
                rt_sp_stitch_nbands_bf16_kernel<<<dim3((H / 8 + 255) / 256, Mb_sp_stride), 256, 0, stream_>>>(
                    mbB.ffn_sub_out_bf16, mbB.sub_out_bf16, Mb_sp_stride, H / m1_prev_stitch_bands, m1_prev_stitch_bands);
            }
            if (Mb_sp > 0) {
                const int fin_b_bcols = fin_b_fuse ? (H / m1_prev_stitch_bands) : 0;
                const __nv_bfloat16* fin_b_sub = (fin_b_fuse || use_skip_h4b) ? mbB.ffn_sub_out_bf16 : mbB.sub_out_bf16;
                if (glp_fold_at_exit && use_skip_h4b) {
                    if (!glp_post_fold_skip_h4b(mbB, L, fin_b_sub, fin_b_bcols)) return false;
                } else if (use_skip_h4b) {
                    rt_mhc_post_update_skip_h4b_kernel<<<dim3((H / 8 + 255) / 256, Mb_sp), 256, 0, stream_>>>(
                        mbB.h4_a, mbB.sub_out_bf16, mbB.post, mbB.comb,
                        fin_b_sub, mbB.ffn_post, mbB.ffn_comb, Mb_sp, H, fin_b_bcols, Mb_sp_stride);
                } else {
                    rt_mhc_post_update_kernel<true><<<dim3((H / 8 + 255) / 256, Mb_sp), 256, 0, stream_>>>(
                        mbB.h4_b, fin_b_sub, mbB.post, mbB.comb, mbB.h4_a, Mb_sp, H, fin_b_bcols);
                    if (glp_fold_at_exit && !glp_fold_rows(mbB, L)) return false;
                }
            }
        }
        if (!check_cuda(cudaGetLastError(), "forward_prefill_pingpong_layer", err_out)) return false;
    }

    if (pp_prof.active()) {
        pp_prof.finalize_and_report(stream_, comm_stream_);
        cdf_profile.report();
    }
    pp_comm_drain_guard.armed = false;
    return true;
}

