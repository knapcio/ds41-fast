// src/runtime/27b_prefill_slice.cuh — Suspend/resume of a prefill chunk between encoder layers
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/27b_prefill_slice.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// DS41_PREFILL_SLICE. Exactness contract of prefill_slice_point():
//   1. Every stream the chunk used is drained and the ring is fault free, so no prefill kernel, band
//      reduction or Direct-MR credit is in flight. Collective sequence counters are global and
//      monotonic on every rank; nothing in a chunk depends on their value.
//   2. Decode, draft and slot work write at most the first kForeignRows rows of a shared buffer. Live
//      bytes in that range are copied to the tail of d_h4_b_ (dead between encoder layers) and back;
//      live rows past it, SP-only buffers and per-slot state are disjoint and are not copied.
//   3. Runtime members that steer kernel dispatch are restored with the bytes.
// The chunk then continues with the launches it would have issued without the pause.
// ============================================================================

static __global__ void rt_prefill_slice_sum_kernel(const uint32_t* p, size_t words, uint64_t salt,
                                                   unsigned long long* out) {
    unsigned long long acc = 0ULL;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += size_t(gridDim.x) * blockDim.x) {
        uint64_t x = (uint64_t(i) + salt) * 0x9E3779B97F4A7C15ULL ^ uint64_t(p[i]);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        acc += x ^ (x >> 31);
    }
    atomicAdd(out, acc);
}

// Sums whole pages of one slot and source through the page table, keyed by logical position.
static __global__ void rt_prefill_slice_page_sum_kernel(
    const uint8_t* pool, const int32_t* table, int pages, size_t page_bytes, uint64_t salt, unsigned long long* out
) {
    const size_t words = page_bytes / 4u;
    const size_t total = size_t(pages) * words;
    unsigned long long acc = 0ULL;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x) {
        const int32_t phys = table[i / words];
        const uint32_t w = phys < 0 ? 0xFFFFFFFFu
            : reinterpret_cast<const uint32_t*>(pool + size_t(phys) * page_bytes)[i % words];
        uint64_t x = (uint64_t(i) + salt) * 0x9E3779B97F4A7C15ULL ^ uint64_t(w);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        acc += x ^ (x >> 31);
    }
    atomicAdd(out, acc);
}

bool Ds41Tp4Runtime::ced_cyclic4_on() const noexcept {
    return ds41::cyclic4_ced::cyclic_tail_on(sp_ranks(), cfg_.max_batch_tokens);
}

bool Ds41Tp4Runtime::sp_prefill_eligible_for_rows(int rows) const noexcept {
    const char* sp_e = std::getenv("DS41_SP_PREFILL");
    const bool sp_env_on = (!sp_e || sp_e[0] == '\0') ? true : (std::atoi(sp_e) != 0);
    const int sp_min_m = ds41::prefix_resume::sp_min_rows_from_env(env_batch_invariant_exact() > 0, sp_ranks());
    return sp_env_on && comm_.sp_prefill_enabled && sp_world_ok() &&
           static_cast<bool>(comm_.reducescatter_f32_to_bf16) &&
           static_cast<bool>(comm_.allgather_bytes) &&
           rows >= sp_min_m;
}

bool Ds41Tp4Runtime::pp_layer_uses_cqsp64(int L, int ma, int mb) const noexcept {
    const int W = sp_ranks();
    const int ma_stride = sp_stride(ma), mb_stride = sp_stride(mb);
    return sp_world_ok() && env_enc_cqsp64() && enc_cqsp64_layer_ready(L) &&
           ds41::prefill_cqsp64::cqsp64_scratch_fits(ma_stride, ma_stride, cfg_.max_batch_tokens, W) &&
           ds41::prefill_cqsp64::cqsp64_scratch_fits(mb_stride, mb_stride, cfg_.max_batch_tokens, W) &&
           (kv_pool_.d_comp_kv_fp4_pool() != nullptr || compress_ratio_for_layer(L) == 0) &&
           !(env_batch_invariant_exact() > 0 && (ma <= 1024 || mb <= 1024));
}

bool Ds41Tp4Runtime::split_prefill_ok() const noexcept {
    if (!sp_world_ok() || nvme_offload_active_) return false;
    if (tp_policy_.even_sp_a2a) return true;
    if (!comm_.sp_prefill_enabled || !env_enc_cqsp64()) return false;
    for (int L = 0; L < kNumEncoderLayers; ++L) {
        if (!weights_->has_layer(L) || !enc_cqsp64_layer_ready(L) ||
            !ds41::prefill_moe::has_tile_kernels(weights_->layer(L).experts.inter_per_rank)) {
            return false;
        }
    }
    // Expert width 768 has one prefill W2 kernel, P24A, and it writes into a slot of the GPU ring.
    return comm_.w2_direct_mr_enabled && comm_.w2_direct_mr_ring_ds != nullptr &&
           static_cast<bool>(comm_.w2_direct_mr_reserve_tx) && static_cast<bool>(comm_.w2_direct_mr_signal_tx) &&
           static_cast<bool>(comm_.w2_direct_mr_wait_reduce) && d_moe_out_band_ != nullptr &&
           env_prefill_opt_enabled() && env_prefill_w2_p13e() && !env_prefill_w2_l2pin() &&
           ds41::prefill_p16b::env_w2_direct_mr_tx() && ds41::prefill_p24a::env_w2_p24a_enabled();
}

void Ds41Tp4Runtime::init_tile_moe() noexcept {
    namespace p24d = ds41::prefill_w1w3_p24d;
    tile_moe_ready_ = false;
    if (!p24d_smem_ok_ || !p24a_smem_ok_ ||
        !env_prefill_opt_enabled() || env_prefill_w2_l2pin() || env_prefill_w1w3_m96() || env_w2_zipf_interleave() ||
        !ds41::prefill_p24a::env_w2_p24a_enabled() || ds41::prefill_moe_tma::env_moe_tma_w1w3_mode() == 0 ||
        p24d::env_w1w3_p24d_mode() == 0 || cfg_.start_layer >= cfg_.end_layer) {
        return;
    }
    for (int L = cfg_.start_layer; L < cfg_.end_layer; ++L) {
        if (!weights_->has_layer(L)) return;
        const auto& experts = weights_->layer(L).experts;
        if (!ds41::moe_w2::p13c_only(experts.inter_per_rank, kHiddenSize) ||
            !p24d::can_use_w1w3_p24d(cfg_.max_batch_tokens, kHiddenSize, experts.inter_per_rank, experts.tma_w1w3_valid,
                                     /*zipf_interleave=*/false, /*env_mode=*/1,
                                     reinterpret_cast<uintptr_t>(d_act_fp8_), reinterpret_cast<uintptr_t>(d_act_scale_),
                                     d_p16a_work_items_ != nullptr && d_p16a_num_work_ != nullptr, p16a_work_cap_)) {
            return;
        }
    }
    tile_moe_ready_ = true;
}

bool Ds41Tp4Runtime::pp_transport_eligible() const noexcept {
    return split_prefill_ok() &&
           comm_stream_ != nullptr && env_sp_wo_a2a() &&
           static_cast<bool>(comm_.alltoall_bytes) &&
           static_cast<bool>(comm_.allgather_bytes) &&
           static_cast<bool>(comm_.reducescatter_f32_to_bf16);
}

bool Ds41Tp4Runtime::prefill_slice_supported(int rows) const noexcept {
    // The queued C1 pipeline keeps a draft in flight across forwards; it is off by default.
    if (!initialized_ || !sp_world_ok() ||
        cfg_.start_layer != 0 || cfg_.end_layer != kNumLayers || h_c1_ != nullptr || op_prof_ != nullptr ||
        d_h4_b_ == nullptr || rows > cfg_.max_batch_tokens || !env_prefill_mhc_skip_h4b() ||
        !sp_prefill_eligible_for_rows(rows) ||
        !ds41::prefill_slice::parking_fits(
            rows, cfg_.max_batch_tokens, sp_ranks(),
            (prefill_slice_test_ & ds41::prefill_slice::kTestPoison) != 0)) {
        return false;
    }
    // If ping-pong can be selected for `rows`, require rank-uniform skip_h4b eligibility so
    // adaptive/deadline encoder cuts are never sent on chunks that ping-pong cannot suspend.
    if (pp_transport_eligible() && rows >= pingpong_min_rows()) {
        auto pp_cfg = ds41::pingpong::PingPongConfig::from_env();
        if (pp_cfg.requested_mode != ds41::pingpong::PingPongMode::kSingleBatch) {
            pp_cfg.total_tokens = rows;
            pp_cfg.world_size = weights_->world_size();
            pp_cfg.sp_active = true;
            pp_cfg.worst_rank_free_mib = pp_cfg.hard_ram_floor_mib + (1ULL << 20);
            const auto pp_sel = ds41::pingpong::select_pingpong_mode(pp_cfg);
            if (pp_sel.selected_mode != ds41::pingpong::PingPongMode::kSingleBatch && pp_sel.split.valid) {
                if (!ds41::prefill_slice::pp_encoder_cuts_supported(
                        env_prefill_mhc_p13e(), env_prefill_mhc64(), env_prefill_mhc_skip_h4b(),
                        d_sub_out_band_bf16_ != nullptr,
                        pp_sel.split.a_tokens, pp_sel.split.b_tokens, pp_cfg.world_size)) {
                    return false;
                }
            }
        }
    }
    return true;
}

ds41::prefill_slice::ExecCapabilities Ds41Tp4Runtime::prefill_slice_exec_caps() const noexcept {
    ds41::prefill_slice::ExecCapabilities caps{};
    caps.mhc_skip_h4b              = env_prefill_mhc_skip_h4b();
    caps.mhc_p13e                  = env_prefill_mhc_p13e();
    caps.mhc64                     = env_prefill_mhc64();
    const auto pp_cfg = ds41::pingpong::PingPongConfig::from_env();
    caps.pp_requested_mode         = static_cast<int32_t>(pp_cfg.requested_mode);
    caps.pp_hybrid_16k_w1w3        = pp_cfg.hybrid_16k_w1w3;
    caps.pp_h16_asym_split         = pp_cfg.h16_asym_split;
    caps.pp_min_tokens             = pp_cfg.min_pingpong_tokens;
    caps.pp_auto_min_tokens        = pp_cfg.auto_min_pingpong_tokens;
    caps.pp_effective_min_rows     = pingpong_min_rows();
    caps.pp_hybrid_16k_min_m       = pp_cfg.hybrid_16k_min_tokens;
    caps.pp_h16_ma_tokens          = pp_cfg.h16_ma_tokens;
    caps.pp_m1_staged_p24a         = env_flag_with_alias("DS41_PP_M1_STAGED_P24A", nullptr, false);
    if (const char* eb = std::getenv("DS41_PP_M1_BANDS"); eb && eb[0] != '\0') {
        const int v = std::atoi(eb);
        if (v == 2 || v == 4 || v == 5 || v == 10) caps.pp_m1_bands_override = v;
    }
    caps.w2_direct_mr_tx           = ds41::prefill_p16b::env_w2_direct_mr_tx();
    caps.w2_direct_mr_bands        = ds41::prefill_p16b::env_w2_direct_mr_bands();
    caps.h16_w2_bands              = ds41::prefill_p16b::env_h16_w2_bands();
    caps.h16_unified_w2            = ds41::prefill_p16b::env_h16_unified_w2();
    caps.w2_dual_mb                = ds41::prefill_dual_mb::enabled();
    caps.w2_dual_mb_p24a           = ds41::prefill_dual_mb::p24a_enabled();
    caps.w2_direct_mr_cdfp16       = ds41::prefill_p16l::env_w2_direct_mr_cdfp16();
    caps.w2_p24a                   = ds41::prefill_p24a::env_w2_p24a_enabled();
    const char* sp_e               = std::getenv("DS41_SP_PREFILL");
    caps.sp_prefill_env            = (!sp_e || sp_e[0] == '\0') ? true : (std::atoi(sp_e) != 0);
    const char* sp_w2_e            = std::getenv("DS41_SP_W2_OVERLAP");
    caps.sp_w2_overlap             = (!sp_w2_e || sp_w2_e[0] == '\0') ? true : (std::atoi(sp_w2_e) != 0);
    caps.prefill_opt               = env_prefill_opt_enabled();
    caps.prefill_w2_p13e           = env_prefill_w2_p13e();
    caps.prefill_w2_l2pin          = env_prefill_w2_l2pin();
    caps.prefill_mhc_direct_moe_ag = env_prefill_mhc_direct_moe_ag();
    caps.enc_cqsp64                = env_enc_cqsp64();
    caps.longctx_opt               = env_longctx_opt();
    caps.longctx_shared_idx        = env_longctx_shared_idx();
    caps.csa2_shared_bigm          = cfg_.csa2_shared_bigm;
    caps.strided_enc_indexer_mode  = env_strided_enc_indexer_mode();
    caps.strided_enc_indexer_min_clen = env_strided_enc_indexer_min_clen();
    caps.ced_cyclic4_sp            = ced_cyclic4_on();
    caps.ced_c4_fused_idx_ag       = ds41::cyclic4_ced::env_ced_c4_fused_idx_ag();
    caps.ced_c4_cont_min_m         = ds41::cyclic4_ced::env_ced_c4_cont_min_m();
    caps.ced_c4_exit_layer         = caps.ced_cyclic4_sp
        ? ds41::cyclic4_ced::ced_c4_exit_layer(sp_ranks())
        : ds41::cyclic4_ced::env_ced_c4_exit_layer();
    caps.raw_sp_min_m              = env_sp_min_m();
    caps.ced_w2_stream_p18b        = ds41::ced_w2_p18b::env_ced_w2_stream_p18b();
    caps.ced_w2_stream_min_m       = ds41::ced_w2_p18b::env_ced_w2_stream_min_m();
    caps.ced_w2_stream_max_m       = ds41::ced_w2_p18b::env_ced_w2_stream_max_m();
    caps.decode_moe_opt            = env_decode_moe_opt();
    caps.tc_decode_gemv            = env_tc_decode_gemv();
    caps.local_pair_kv_any_m       = ds41::prefill_cqsp64::env_local_pair_kv_any_m();
    caps.dec_cqsp64                = ds41::prefill_cqsp64::env_dec_cqsp64_enabled();
    caps.l39_prefill_tail_trim     = env_l39_prefill_tail_trim();
    caps.ttft_lpt                  = env_flag_default_on("DS41_TTFT_LPT");
    caps.ttft_lpt_pair             = ds41::c1::opt_in(std::getenv("DS41_TTFT_LPT_PAIR"));
    caps.wormhole_low_m            = env_wormhole_low_m();
    caps.decode_fused              = env_decode_fused();
    caps.prefill_attn_opt          = env_prefill_attn_opt();
    caps.graph_ring_argmax         = env_graph_ring_argmax();
    caps.defer_dspark_seed         = defer_dspark_seed_enabled();
    caps.dspark_mtp2_demand_prune  = env_dspark_mtp2_demand_prune();
    caps.dspark_mk_shortlist_1ag   = ds41::dspark_diet_p20a::env_dspark_mk_shortlist_1ag();
    caps.cqsp64_all_chunks          = ds41::prefill_cqsp64::env_cqsp64_all_chunks();
    caps.dspark_direct_mr           = ds41::dspark_diet_p20a::env_dspark_direct_mr();
    caps.graph_engram_split         = graph_engram_split_enabled();
    caps.dspark_dense_fp4           = ds41::dspark_diet_p20a::env_dspark_dense_fp4();
    caps.dspark_fast_p17f           = ds41::dspark_p17f::env_dspark_fast_p17f();
    caps.cuda_graph                 = cuda_graph_enabled();
    caps.dspark_graph               = env_dspark_graph();
    caps.dspark_ring_graph          = env_dspark_ring_graph();
    caps.dspark_int8_head           = env_dspark_int8_head();
    caps.cert_split_nibble          = env_cert_split_nibble();
    caps.decode_moe_lpt_mode        = static_cast<int32_t>(ds41::decode_moe_lpt::decode_moe_lpt_env_mode());
    caps.prefill_moe_tma_w2_mode    = static_cast<int32_t>(ds41::prefill_moe_tma::env_moe_tma_w2_mode());
    caps.early_work_collective_mask = static_cast<int32_t>(
        early_mask_ & ds41::early_work::kCollectiveBits);
    const float base_scale = env_dspark_base_scale();
    const float mk_scale   = env_dspark_mk_scale();
    std::memcpy(&caps.dspark_base_scale_bits, &base_scale, sizeof(caps.dspark_base_scale_bits));
    std::memcpy(&caps.dspark_mk_scale_bits, &mk_scale, sizeof(caps.dspark_mk_scale_bits));
    return caps;
}

double Ds41Tp4Runtime::consume_prefill_resume_ms() noexcept {
    double total = std::exchange(prefill_resume_ms_, 0.0);
    if (prefill_restore_timing_pending_) {
        prefill_restore_timing_pending_ = false;
        if (ev_slice_restore_start_ != nullptr && ev_slice_restore_end_ != nullptr &&
            cudaEventQuery(ev_slice_restore_end_) == cudaSuccess) {
            float restore_gpu_ms = 0.0f;
            if (cudaEventElapsedTime(&restore_gpu_ms, ev_slice_restore_start_, ev_slice_restore_end_) == cudaSuccess &&
                restore_gpu_ms > 0.0f) {
                total += static_cast<double>(restore_gpu_ms);
            }
        }
    }
    return total;
}

bool Ds41Tp4Runtime::prefill_slice_events_ready() const noexcept {
    return ev_slice_join_comm_ != nullptr &&
           ev_slice_join_mhc_ != nullptr &&
           ev_slice_park_start_ != nullptr &&
           ev_slice_park_end_ != nullptr &&
           ev_slice_restore_start_ != nullptr &&
           ev_slice_restore_end_ != nullptr;
}

void Ds41Tp4Runtime::destroy_prefill_slice_events(bool preserve_gpu_bufs) noexcept {
    auto destroy_ev = [preserve_gpu_bufs](cudaEvent_t& ev) noexcept {
        if (ev != nullptr) {
            if (!preserve_gpu_bufs) (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    };
    destroy_ev(ev_slice_join_comm_);
    destroy_ev(ev_slice_join_mhc_);
    destroy_ev(ev_slice_park_start_);
    destroy_ev(ev_slice_park_end_);
    destroy_ev(ev_slice_restore_start_);
    destroy_ev(ev_slice_restore_end_);
    prefill_restore_timing_pending_ = false;
}

bool Ds41Tp4Runtime::ensure_prefill_slice_events(std::string* err_out) {
    cudaError_t created = cudaSuccess;
    auto ensure_ev = [&](cudaEvent_t& ev, unsigned int flags, const char* tag) -> bool {
        if (ev != nullptr) return true;
        created = flags == 0u ? cudaEventCreate(&ev) : cudaEventCreateWithFlags(&ev, flags);
        return check_cuda(created, tag, err_out);
    };
    if (ensure_ev(ev_slice_join_comm_,     cudaEventDisableTiming, "ev_slice_join_comm") &&
        ensure_ev(ev_slice_join_mhc_,      cudaEventDisableTiming, "ev_slice_join_mhc") &&
        ensure_ev(ev_slice_park_start_,    0u,                     "ev_slice_park_start") &&
        ensure_ev(ev_slice_park_end_,      0u,                     "ev_slice_park_end") &&
        ensure_ev(ev_slice_restore_start_, 0u,                     "ev_slice_restore_start") &&
        ensure_ev(ev_slice_restore_end_,   0u,                     "ev_slice_restore_end")) {
        return true;
    }
    destroy_prefill_slice_events();
    // A shared pass goes on without stops then. CUDA keeps the error, and the check behind the next launch would take it for
    // its own. Every other error stays.
    if (created == cudaErrorMemoryAllocation) (void)cudaGetLastError();
    return false;
}

bool Ds41Tp4Runtime::prefill_join_streams_to_main(std::string* err_out) {
    if (aux_stream_drain_failed_ && !rejoin_aux_stream_checked(err_out, "prefill_join_streams_to_main")) {
        return false;
    }
    auto join = [&](cudaStream_t s, cudaEvent_t ev, const char* tag) -> bool {
        if (s == nullptr) return true;
        if (ev == nullptr) {
            return check_cuda(cudaStreamSynchronize(s), tag, err_out);
        }
        return check_cuda(cudaEventRecord(ev, s), tag, err_out) &&
               check_cuda(cudaStreamWaitEvent(stream_, ev, 0), tag, err_out);
    };
    if (!join(comm_stream_, ev_slice_join_comm_, "join comm prefill slice") ||
        !join(s_aux_,       ev_aux_idle_,        "join aux prefill slice") ||
        !join(s_mhc_,       ev_slice_join_mhc_,  "join mhc prefill slice")) {
        return false;
    }
    aux_stream_used_ = false;
    return join_tp2_promo(err_out);
}

bool Ds41Tp4Runtime::prefill_drain_streams(std::string* err_out) {
    if (!rejoin_aux_stream_checked(err_out, "prefill_drain_streams")) return false;
    for (cudaStream_t s : {stream_, comm_stream_, s_aux_, s_promo_, s_mhc_}) {
        if (s != nullptr && !check_cuda(cudaStreamSynchronize(s), "drain prefill slice", err_out)) return false;
    }
    if (comm_.check_fault && !comm_.check_fault()) {
        if (err_out) *err_out = "TP4 comm/ring fault detected at a prefill slice boundary";
        return false;
    }
    return true;
}

// Batch metadata and index-group state. These are independent of the residual layout.
void Ds41Tp4Runtime::append_prefill_common_live(int M, std::vector<PrefillLiveRegion>& live) const {
    const size_t m = static_cast<size_t>(M);
    for (int32_t* p : {d_slot_ids_, d_token_ids_, d_positions_, d_tap_slot_dst_, d_cand_count_, d_comp_topk_n_}) {
        live.push_back({p, m * sizeof(int32_t), p, sizeof(int32_t)});
    }
    live.push_back({d_comp_topk_, m * kIndexTopK * sizeof(int32_t), d_comp_topk_, kIndexTopK * sizeof(int32_t)});
    if (d_cqsp64_topk_phys_ != nullptr) {
        // Both halves of a ping-pong chunk round up separately: at most one extra row. Interleaved
        // verify batches with M > 128 (e.g. 16 decoders at K=8 -> 144 rows, bounded by kForeignRows)
        // also resolve into d_cqsp64_topk_phys_, so park its overlapping prefix like other shared
        // row buffers.
        const size_t rows = std::min(static_cast<size_t>(cqsp64_topk_phys_cap_), static_cast<size_t>(sp_stride(M)) + 1u);
        live.push_back({d_cqsp64_topk_phys_, rows * ds41::prefill_slice::kCqsp64TopkPhysRowBytes,
                        d_cqsp64_topk_phys_, ds41::prefill_slice::kCqsp64TopkPhysRowBytes});
    }
    if (inline_win_p0_ < 0) {
        live.push_back({d_batch_win_prev_, m * kSwaWindow * sizeof(int32_t), d_batch_win_prev_, kSwaWindow * sizeof(int32_t)});
    }
}

// Test only: whatever the chunk reads after a resume must have been parked. Self-resetting counters
// keep their idle value and are left alone; integer work lists become zero, never a wild index.
bool Ds41Tp4Runtime::poison_prefill_dead_scratch(int M, std::string* err_out) noexcept {
    const size_t m = static_cast<size_t>(M), h = kHiddenSize;
    const size_t hl = static_cast<size_t>(ds41::tp::max_heads(weights_->world_size())) * kHeadDim;
    const size_t sub_sp_rows = static_cast<size_t>(std::min(sp_stride(M) + 1, sp_stride(cfg_.max_batch_tokens)));
    auto junk = [&](void* p, size_t bytes) -> bool {
        if (!p || bytes == 0u) return true;
        return check_cuda(cudaMemsetAsync(p, 0x7F, bytes, stream_), "poison prefill scratch", err_out);
    };
    auto zero = [&](void* p, size_t bytes) -> bool {
        if (!p || bytes == 0u) return true;
        return check_cuda(cudaMemsetAsync(p, 0, bytes, stream_), "zero prefill scratch", err_out);
    };
    return junk(d_h4_a_, m * kHcMult * h * 2u) &&
           junk(d_h4_b_, static_cast<size_t>(std::min(ds41::prefill_slice::kReservedRows, cfg_.max_batch_tokens)) * kHcMult * h * 2u) &&
           junk(d_pre_mix_a_, m * kHcMult * 4u) &&
           junk(d_pre_mix_b_, m * kHcMult * 4u) &&
           junk(d_hc_mixes_, m * 24u * 4u) &&
           junk(d_hc_post_, m * kHcMult * 4u) &&
           junk(d_hc_comb_, m * 16u * 4u) &&
           junk(d_mhc_rsqrt_, m * 4u) &&
           junk(d_mhc_rsqrt_b_, m * 4u) &&
           junk(d_x_norm_, m * h * 2u) &&
           junk(d_sub_out_, m * h * 4u) &&
           junk(d_sub_out_bf16_, sub_sp_rows * h * 2u) &&
           junk(d_sub_out_band_bf16_, sub_sp_rows * h * 2u) &&
           junk(d_act_fp8_, m * act_row_bytes()) &&
           junk(d_act_scale_, m * (act_row_bytes() / 32u)) &&
           junk(d_qr_, m * kQLoraRank * 2u) &&
           junk(d_q_local_, m * hl * 2u) &&
           junk(d_kv_win_cur_, m * kHeadDim * 2u) &&
           junk(d_o_local_, std::min(m * hl * 2u, o_local_bytes_)) &&
           junk(d_comp_ckv_, m * kHeadDim * 4u) &&
           junk(d_comp_cscore_, m * kHeadDim * 4u) &&
           junk(d_comp_latent_, m * kHeadDim * 2u) &&
           junk(d_iq_, m * kIndexHeads * kIndexHeadDim * 2u) &&
           junk(d_iw_, m * kIndexHeads * 4u) &&
           junk(d_router_raw_, m * kNumRoutedExperts * 4u) &&
           junk(d_router_rw_, m * kTopK * 4u) &&
           junk(d_pair_rw_, m * kTopK * 4u) &&
           junk(d_shared_out_, m * h * 4u) &&
           junk(d_hc_fn_hilo_scratch_, d_hc_fn_hilo_scratch_ ? size_t(24) * kHcMult * h * 2u : 0u) &&
           zero(d_comp_topk_, m * kIndexTopK * 4u) &&
           zero(d_comp_topk_n_, m * 4u) &&
           zero(d_router_eids_, m * kTopK * 4u) &&
           zero(d_slot_ids_, m * 4u) &&
           zero(d_token_ids_, m * 4u) &&
           zero(d_positions_, m * 4u);
}

bool Ds41Tp4Runtime::prefill_slice_point(
    int layer, int M, const std::vector<PrefillLiveRegion>& live, std::string* err_out
) {
    namespace ps = ds41::prefill_slice;
    // Conservative boundary retirement: if any post-submission CUDA or transport call fails
    // before the slice boundary completes, synchronize all streams and retire Direct-MR CQEs
    // so no prefill work remains in flight during error teardown.
    struct SliceFailDrainGuard {
        Ds41Tp4Runtime* rt = nullptr;
        bool armed = true;
        ~SliceFailDrainGuard() noexcept {
            if (!armed || rt == nullptr) return;
            rt->aux_stream_used_ = false;
            rt->prefill_restore_timing_pending_ = false;
            rt->prefill_parked_ = false;
            // Poison ring and close control sockets BEFORE synchronizing GPU streams on genuine
            // failures so any active ring wait or Direct-MR receive kernel unblocks immediately.
            // Skip transport poisoning during intentional abandonment of an already-parked,
            // synchronized slice (e.g. healthy engine shutdown), while retaining checked fences!
            if (!rt->prefill_slice_abandoning_) {
                if (rt->comm_.abort_transport) rt->comm_.abort_transport();
                else if (rt->comm_.poison_ring) rt->comm_.poison_ring();
            }
            for (cudaStream_t s : {rt->stream_, rt->comm_stream_, rt->s_aux_, rt->s_promo_, rt->s_mhc_}) {
                if (s != nullptr && cudaStreamSynchronize(s) != cudaSuccess) {
                    rt->mark_teardown_quarantined();
                }
            }
            if (!rt->prefill_slice_abandoning_ && rt->comm_.check_fault) (void)rt->comm_.check_fault();
        }
    } fail_guard{this, true};
    // The parking area and the rows that stay in place must not hold experts (DS41_TP2_WS_LOAN).
    if (tp2_ws_owner_.lent) {
        if (err_out) *err_out = "a prefill slice of " + std::to_string(M) + " rows found the workspace lent";
        return false;
    }
    if (!ensure_prefill_slice_events(err_out)) return false;
    if (!prefill_join_streams_to_main(err_out)) return false;

    const bool verify = (prefill_slice_test_ & ps::kTestChecksum) != 0;
    const bool poison = (prefill_slice_test_ & ps::kTestPoison) != 0;
    const size_t cap = ps::parking_bytes(cfg_.max_batch_tokens);
    uint8_t* const park = cap == 0u ? nullptr : reinterpret_cast<uint8_t*>(d_h4_b_) + static_cast<size_t>(ps::kReservedRows) * ps::kH4RowBytes;
    auto overlap = [&](const PrefillLiveRegion& r) -> size_t {
        if (poison) return r.bytes;
        return ps::overlap_bytes(static_cast<size_t>(static_cast<const uint8_t*>(r.ptr) - static_cast<const uint8_t*>(r.base)),
                                 r.bytes, r.row_bytes);
    };
    auto copy_overlap = [&](bool save) -> bool {
        size_t used = 0u;
        for (const auto& r : live) {
            const size_t n = overlap(r);
            if (n == 0u) continue;
            if (used + n > cap) {
                if (err_out) *err_out = "prefill slice state exceeds its parking area";
                return false;
            }
            if (!check_cuda(cudaMemcpyAsync(save ? park + used : r.ptr, save ? r.ptr : park + used, n,
                                            cudaMemcpyDeviceToDevice, stream_),
                            save ? "park prefill slice" : "restore prefill slice", err_out)) return false;
            used = (used + n + 255u) & ~size_t(255u);
        }
        return true;
    };
    auto checksum = [&](unsigned long long& sum) {
        sum = 0ULL;
        if (!d_slice_sum_ && !check_cuda(cudaMalloc(&d_slice_sum_, sizeof(*d_slice_sum_)), "slice checksum", err_out))
            return false;
        if (!check_cuda(cudaMemsetAsync(d_slice_sum_, 0, sizeof(*d_slice_sum_), stream_), "zero slice checksum", err_out))
            return false;
        uint64_t salt = 1u;
        for (const auto& r : live) {
            rt_prefill_slice_sum_kernel<<<96, 256, 0, stream_>>>(
                static_cast<const uint32_t*>(r.ptr), r.bytes / 4u, (salt++) << 40, d_slice_sum_);
        }
        return check_cuda(cudaMemcpyAsync(&sum, d_slice_sum_, sizeof(sum), cudaMemcpyDeviceToHost, stream_),
                          "D2H slice checksum", err_out) &&
               check_cuda(cudaStreamSynchronize(stream_), "sync slice checksum", err_out);
    };
    unsigned long long before = 0ULL, after = 0ULL;
    if (verify && !checksum(before)) return false;
    // All prefill streams are event-joined onto stream_; queue the parking D2D copies directly
    // behind the join so one host sync drains the joined streams and completes parking before
    // decode launches on the main, aux, comm, or mHC streams.
    const bool time_park = (ev_slice_park_start_ != nullptr && ev_slice_park_end_ != nullptr);
    if (time_park && !check_cuda(cudaEventRecord(ev_slice_park_start_, stream_), "record park start", err_out)) {
        return false;
    }
    if (!copy_overlap(true)) return false;
    if (time_park && !check_cuda(cudaEventRecord(ev_slice_park_end_, stream_), "record park end", err_out)) {
        return false;
    }
    if (!check_cuda(cudaStreamSynchronize(stream_), "sync prefill slice", err_out)) return false;
    const auto t_post_sync = std::chrono::steady_clock::now();
    // stream_ and comm_stream_ are already completed via event join + sync above; still drain
    // outstanding Direct-MR NIC send CQEs and check ring faults before yielding.
    const bool fault_ok = comm_.check_fault_joined
        ? comm_.check_fault_joined(stream_, comm_stream_)
        : (!comm_.check_fault || comm_.check_fault());
    if (!fault_ok) {
        if (err_out) *err_out = "TP4 comm/ring fault detected at a prefill slice boundary";
        return false;
    }
    float save_gpu_ms = 0.0f;
    if (time_park && !check_cuda(
            cudaEventElapsedTime(&save_gpu_ms, ev_slice_park_start_, ev_slice_park_end_),
            "elapsed park copy", err_out)) {
        return false;
    }

    // Members that other work overwrites and the remaining encoder layers read.
    const int   s_inline_p0    = inline_win_p0_;
    const bool  s_vis_active   = vis_chunk_active_;
    const bool  s_force_class  = force_prefill_class_active_;
    const int   s_topk_src     = topk_phys_resolved_src_;
    const int   s_cq_src       = cqsp64_phys_resolved_src_;
    const int   s_cq_rows      = cqsp64_phys_resolved_m_sp_;
    const auto* s_p15k_ptr     = p15k_phys_topk_ptr_;
    const int   s_p15k_rows    = p15k_phys_topk_rows_;
    const int   s_p15k_src     = p15k_phys_resolved_src_;
    const auto  s_diag         = last_prefill_diag_;
    const auto  s_agreed_w2    = pp_agreed_w2_plan_;
    const int   s_pf_end       = tp2_pf_end_layer_; // with 40 from a decode step, layer 19 would read ahead for nothing
    const size_t s_l2_pin      = l2_persist_cur_bytes_;
    const int   s_last_batch_m = dspark_last_batch_m_;
    const auto  s_row_validity = batch_row_validity_;
    const bool  s_snapshot     = kv_pool_.has_any_spec_snapshot();
    const bool  s_fork         = kv_pool_.has_active_fork();
    inline_win_p0_    = -1;
    vis_chunk_active_ = false;
    reset_w2_l2_pin_limit();

    prefill_parked_ = true;
    const double park_post_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_post_sync).count();
    // Publish save overhead BEFORE yielding so the caller charges it to the slice that just ran.
    prefill_save_ms_ = std::max(0.0, static_cast<double>(save_gpu_ms)) + park_post_ms;
    bool go = false;
    {
        // Suspend frozen TLS env overrides while this coroutine yields its OS thread.
        TcDecodeGemvSuspendGuard suspend_env_guard;
        go = prefill_slice_yield_(layer);
    }
    prefill_parked_ = false;

    inline_win_p0_             = s_inline_p0;
    vis_chunk_active_          = s_vis_active;
    force_prefill_class_active_ = s_force_class; // decode steps in between clear it
    topk_phys_resolved_src_    = s_topk_src;
    cqsp64_phys_resolved_src_  = s_cq_src;
    cqsp64_phys_resolved_m_sp_ = s_cq_rows;
    p15k_phys_topk_ptr_        = s_p15k_ptr;
    p15k_phys_topk_rows_       = s_p15k_rows;
    p15k_phys_resolved_src_    = s_p15k_src;
    last_prefill_diag_         = s_diag;
    pp_agreed_w2_plan_         = s_agreed_w2;
    tp2_pf_end_layer_          = s_pf_end;
    if (!go) {
        if (err_out) *err_out = "prefill chunk abandoned while suspended";
        return false;
    }
    // Same preamble as a fresh forward_tokens(): commit the window rows that the last decode step
    // deferred before this chunk reuses the taps and scratch they are read from (excluded from park_ms).
    InflightDsparkWinGuard inflight_win_guard{this, true};
    if (has_pending_dspark_seed() && !flush_pending_dspark_seed(err_out)) return false;
    // Restore the suspended pass's pre-publish batch row state (invalidating any interleaved decode's
    // batch rows before this resumed pass overwrites scratch/taps).
    dspark_last_batch_m_ = s_last_batch_m;
    batch_row_validity_  = s_row_validity;
    if (hfd_upd_pending_ && ev_hfd_upd_done_ != nullptr) {
        if (!check_cuda(cudaStreamWaitEvent(stream_, ev_hfd_upd_done_, 0),
                        "wait HFD before prefill slice resume", err_out)) {
            return false;
        }
        hfd_upd_pending_ = false;
    }
    // Keep the full 4-stream resume drain intact before restoring parked prefill state.
    const auto t_resume_drain0 = std::chrono::steady_clock::now();
    if (!prefill_drain_streams(err_out)) return false;
    inflight_win_guard.retire_synced();
    const double resume_drain_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_resume_drain0).count();
    // The KV source writer chooses its wire format from these two flags.
    if (kv_pool_.has_any_spec_snapshot() != s_snapshot || kv_pool_.has_active_fork() != s_fork) {
        if (err_out) *err_out = "speculative KV state changed across a prefill slice";
        return false;
    }
    if (poison && !poison_prefill_dead_scratch(M, err_out)) return false;
    const bool time_restore = (ev_slice_restore_start_ != nullptr && ev_slice_restore_end_ != nullptr);
    if (time_restore && !check_cuda(cudaEventRecord(ev_slice_restore_start_, stream_), "record restore start", err_out)) {
        return false;
    }
    if (!copy_overlap(false)) return false;
    cqsp64_inv_rope_cache_.bump_epoch();
    if (time_restore && !check_cuda(cudaEventRecord(ev_slice_restore_end_, stream_), "record restore end", err_out)) {
        return false;
    }
    if (verify) {
        if (!checksum(after)) return false;
        if (before != after) {
            if (err_out) *err_out = "live prefill state changed while suspended";
            return false;
        }
    }
    if (s_l2_pin > 0u) ensure_w2_l2_pin_limit(s_l2_pin); // cache hint only
    // Resume drain + async restore GPU copy time are collected without an extra sync by
    // consume_prefill_resume_ms() once the resumed slice reaches its next cut or finishes.
    prefill_resume_ms_ = resume_drain_ms;
    prefill_restore_timing_pending_ = time_restore;
    if (!check_cuda(cudaGetLastError(), "prefill_slice_point", err_out)) return false;
    fail_guard.armed = false;
    return true;
}

bool Ds41Tp4Runtime::slot_state_digest(int slot, bool final_chunk, uint64_t out[3], std::string* err_out) {
    out[0] = out[1] = out[2] = 0u;
    if (!initialized_ || slot < 0 || slot >= cfg_.max_slots) return false;
    unsigned long long* d_sum = nullptr;
    if (!check_cuda(cudaMalloc(&d_sum, 3u * sizeof(*d_sum)), "state digest", err_out)) return false;
    (void)cudaMemsetAsync(d_sum, 0, 3u * sizeof(*d_sum), stream_);
    for (int src = 0; src < kNumKvSources; ++src) {
        // Rows past the last complete page are covered by the ring and the hidden state.
        const int pages = kv_pool_.slot_comp_len(slot, src) / kv_layout::kKvPageTokens;
        if (pages <= 0) continue;
        const int32_t* table = kv_pool_.d_page_tables() +
            (static_cast<size_t>(slot) * kNumKvSources + static_cast<size_t>(src)) * kv_pool_.max_pages_per_slot();
        const uint64_t salt = (uint64_t(src) + 1u) << 48;
        rt_prefill_slice_page_sum_kernel<<<96, 256, 0, stream_>>>(
            kv_pool_.d_comp_kv_fp4_pool(), table, pages,
            static_cast<size_t>(kv_layout::kKvPageTokens) * kKvEntryBytes, salt, d_sum);
        rt_prefill_slice_page_sum_kernel<<<96, 256, 0, stream_>>>(
            reinterpret_cast<const uint8_t*>(kv_pool_.d_idx_k_packed_pool()), table, pages,
            sizeof(ds41::longctx::PackedIndexPage), salt + (1ULL << 40), d_sum);
    }
    const int ring_layers = final_chunk ? kv_pool_.num_layers() : std::min(kv_pool_.num_layers(), int(kNumEncoderLayers));
    const size_t ring_bf16 = static_cast<size_t>(kv_pool_.num_layers()) * kSwaWindow * kHeadDim;
    rt_prefill_slice_sum_kernel<<<96, 256, 0, stream_>>>(
        reinterpret_cast<const uint32_t*>(kv_pool_.d_win_ring() + static_cast<size_t>(slot) * ring_bf16),
        static_cast<size_t>(ring_layers) * kSwaWindow * kHeadDim / 2u, 0ULL, d_sum + 1);
    if (final_chunk) rt_prefill_slice_sum_kernel<<<1, 256, 0, stream_>>>(
        reinterpret_cast<const uint32_t*>(d_slot_last_hidden_ + static_cast<size_t>(slot) * kHiddenSize),
        static_cast<size_t>(kHiddenSize) / 2u, 0ULL, d_sum + 2);
    unsigned long long host[3] = {0ULL, 0ULL, 0ULL};
    const bool ok =
        check_cuda(cudaMemcpyAsync(host, d_sum, sizeof(host), cudaMemcpyDeviceToHost, stream_), "D2H state digest", err_out) &&
        check_cuda(cudaStreamSynchronize(stream_), "sync state digest", err_out);
    cudaFree(d_sum);
    for (int i = 0; i < 3; ++i) out[i] = host[i];
    return ok;
}
