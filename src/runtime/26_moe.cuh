// src/runtime/26_moe.cuh — MoE sublayer execution and direct-MR W2 dispatch
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/26_moe.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
bool Ds41Tp4Runtime::run_w2_direct_mr_cdfp16_bands(
    const LayerWeights& lw,
    int M, int H, int I_shared,
    int a4_m_tile,
    bool band_sh_inline,
    const float* sh_ptr,
    bool force_prefill_kernels,
    bool use_discard,
    int sm_count,
    int overlap_sm_count,
    float* d_local_q_base,
    uint16_t* d_out_bf16_a,
    uint16_t* d_out_bf16_b,
    const ds41::prefill_p16l::W2DirectMrCdfp16Plan& plan,
    std::string* err_out
) {
    using namespace ds41::pp_prof;
    auto& profile = *ds41::prefill_p16l::cuda::BandProfile::current;
    const int L = profile.layer;
    const bool fast = a4_m_tile == 128 && lw.experts.inter_per_rank == 576 &&
        ds41::prefill_p24a::env_w2_p24a_enabled();
    const int B            = plan.num_bands;
    const int tpb          = plan.tiles_per_band;
    const int bcols        = plan.band_cols;
    const int sub_nt       = plan.sub_nt;
    const int q_rows       = plan.q_rows;
    const size_t q_el      = plan.q_elems;
    const size_t max_sl    = plan.max_slice_bytes;
    const size_t r1_cb     = plan.r1_codes_bytes;
    const size_t bmap_b    = plan.bmap_bytes;
    const auto* ring_ds    = static_cast<const ds41::comm::GpuRingDevState*>(comm_.w2_direct_mr_ring_ds);

    if (!check_cuda(cudaMemsetAsync(d_moe_work_ctr_, 0, 32 * sizeof(uint32_t), stream_),
                    "p16l CDFP16 work_ctr memset", err_out)) {
        return false;
    }
    int ctr_idx = 0;

    struct Cdfp16TxPoisonGuard {
        const std::function<void()>& poison;
        bool armed = false;
        ~Cdfp16TxPoisonGuard() { if (armed && poison) poison(); }
    } cdf_poison_guard{comm_.poison_ring, false};

    ScopeGuard reserve(profile.pp, L, Stage::kCommW2Rs, comm_stream_);
    cdf_poison_guard.armed = true;
    if (!comm_.w2_direct_mr_cdfp16_reserve_tx(
            0, B, q_el, max_sl, r1_cb,
            plan.pad_zero_start_elem, plan.pad_zero_count, d_local_q_base, comm_stream_) ||
        !check_cuda(cudaEventRecord(sp_w2_tx_ev_[0], comm_stream_), "p16l tx_ev[0]", err_out)) {
        if (err_out && err_out->empty()) *err_out = "Pass 16L Direct-MR CDFP-16 reserve_tx[0] failed";
        return false;
    }

    reserve.stop();
    // Match split Mode 4. The prearmed persisting limit alone sets no access window.
    const auto pin = ds41::prefill_p24a::plan_p24a_l2_pin(
        fast ? size_t(M) * sub_nt * 256 * sizeof(float) : 0, l2_persist_cur_bytes_,
        l2_policy_max_win_bytes_, ds41::prefill_p24a::env_w2_p24a_l2pin_mb());
    StreamL2PolicyGuard guard(stream_, d_moe_out_band_, pin.win_bytes, pin.pin_bytes, l2_policy_max_win_bytes_);
    for (int b = 0; b < B; ++b) {
        ScopeGuard wait(profile.pp, L, b ? Stage::kW2WaitTxN : Stage::kW2WaitTx0, stream_);
        if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[b], 0), "p16l wait tx_ev", err_out)) {
            return false;
        }
        wait.stop();
        const int band_sm = (b == 0) ? sm_count : overlap_sm_count;
        const bool is_fp32_tail = ds41::prefill_p16l::p16l_band_is_fp32(b, B);
        const int p_cur = b % ds41::prefill_p16l::kP16lCyclicPlanes;
        float* d_local_q_b = d_local_q_base + static_cast<size_t>(b) * q_el;
        uint16_t* d_res16_p = comm_.w2_direct_mr_cdfp16_res16[p_cur];
        uint16_t* d_ext16_p = comm_.w2_direct_mr_cdfp16_extra16[p_cur];
        const int nt_begin = b * tpb;
        const int nt_end   = nt_begin + tpb;
        const uint32_t desc_idx = static_cast<uint32_t>(b);

        for (int nt0 = nt_begin; nt0 < nt_end; nt0 += sub_nt) {
            const int cur_nt = std::min(sub_nt, nt_end - nt0);
            if (band_sh_inline) {
                ScopeGuard shared(profile.pp, L, Stage::kW2Shared, stream_);
                if (!check_cuda(launch_linear_fp8_prequant(
                        d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, d_moe_out_band_, false,
                        M, cur_nt * 256, I_shared, nt0 * 256, 0, stream_,
                        1, 0, 0, cur_nt * 256, 0, 0, nullptr, nullptr, /*c_evict_last=*/true, force_prefill_kernels),
                        "p16l CDFP16 inline shared_w2", err_out)) {
                    return false;
                }
            }
            ScopeGuard producer(profile.pp, L, Stage::kW2Routed, stream_);
            uint32_t* ctr_ptr = d_moe_work_ctr_ + (ctr_idx++);
            const bool use_tma_w2 = ds41::prefill_moe_tma::can_use_moe_tma_w2(
                M, H, lw.experts.inter_per_rank, a4_m_tile, lw.experts.tma_w2_valid,
                ds41::prefill_moe_tma::env_moe_tma_w2_mode(),
                reinterpret_cast<uintptr_t>(d_moe_act_fp8_));
            auto launch_w2 = [&](auto m_tag, auto disc_tag, auto mode_tag) {
                constexpr int MT = decltype(m_tag)::value;
                constexpr bool DISC = decltype(disc_tag)::value;
                constexpr int MODE = decltype(mode_tag)::value;
                if constexpr (MT == 128) {
                    if (use_tma_w2 && ds41::prefill_moe_tma::launch_prefill_moe_w2_tma<false, true, DISC, MODE>(
                            d_moe_act_fp8_, d_moe_act_sc_, static_cast<size_t>(M) * kTopK,
                            d_expert_rows_, d_pair_slot_, d_expert_offs_, d_active_exp_,
                            d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                            lw.experts.d_w2_tmaps, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            lw.experts.w2_stack_tmap, lw.experts.w2_stack_valid,
                            sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                            band_sm, H, nt0, cur_nt, bcols, b * bcols, band_sh_inline, cur_nt,
                            ring_ds, desc_idx, q_rows,
                            plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp,
                            max_sl, r1_cb, d_res16_p, d_ext16_p, nullptr, 0, 0, -1, stream_)) {
                        return;
                    }
                    if (fast) {
                        using Tx = ds41::prefill_p16l::cuda::BandTx<MODE == 2>;
                        if (profile.pp.active() && !b && !nt0) ++profile.pp.gates().p24a_layers;
                        rt_prefill_moe_w2_p24a_kernel<DISC, false, false, false, Tx>
                            <<<band_sm, 512, 65536, stream_>>>(
                                d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                H, nt0, cur_nt, bcols, b * bcols, band_sh_inline, cur_nt,
                                ring_ds, desc_idx, q_rows, plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp,
                                nullptr, 0, M, -1, 0, nullptr, nullptr, nullptr, nullptr, 0, 0,
                                ds41::p37b::reuse_w2_weights(), Tx{max_sl, r1_cb, d_res16_p, d_ext16_p});
                        return;
                    }
                }
                constexpr size_t SMEM = (MT == 64) ? 49152u : 65536u;
                rt_prefill_moe_w2_p16b_kernel<MT, false, true, DISC, MODE><<<band_sm, 512, SMEM, stream_>>>(
                    d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                    d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                    sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                    H, nt0, cur_nt, bcols, b * bcols, band_sh_inline, cur_nt,
                    ring_ds, desc_idx, q_rows,
                    plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp,
                    max_sl, r1_cb, d_res16_p, d_ext16_p);
            };
            if (a4_m_tile == 64) {
                if (is_fp32_tail) {
                    if (use_discard) launch_w2(std::integral_constant<int, 64>{}, std::true_type{}, std::integral_constant<int, 1>{});
                    else             launch_w2(std::integral_constant<int, 64>{}, std::false_type{}, std::integral_constant<int, 1>{});
                } else {
                    if (use_discard) launch_w2(std::integral_constant<int, 64>{}, std::true_type{}, std::integral_constant<int, 2>{});
                    else             launch_w2(std::integral_constant<int, 64>{}, std::false_type{}, std::integral_constant<int, 2>{});
                }
            } else {
                if (is_fp32_tail) {
                    if (use_discard) launch_w2(std::integral_constant<int, 128>{}, std::true_type{}, std::integral_constant<int, 1>{});
                    else             launch_w2(std::integral_constant<int, 128>{}, std::false_type{}, std::integral_constant<int, 1>{});
                } else {
                    if (use_discard) launch_w2(std::integral_constant<int, 128>{}, std::true_type{}, std::integral_constant<int, 2>{});
                    else             launch_w2(std::integral_constant<int, 128>{}, std::false_type{}, std::integral_constant<int, 2>{});
                }
            }
        }

        if (!check_cuda(cudaGetLastError(), "p16l CDFP16 W2 producer launch", err_out)) {
            return false;
        }
        if (!check_cuda(cudaEventRecord(sp_w2_ev_[b], stream_), "p16l w2_ev", err_out) ||
            !check_cuda(cudaStreamWaitEvent(comm_stream_, sp_w2_ev_[b], 0), "p16l comm wait w2_ev", err_out)) {
            return false;
        }
        ScopeGuard comm(profile.pp, L, Stage::kCommW2Rs, comm_stream_);
        ++comm_seq_;
        if (!comm_.w2_direct_mr_cdfp16_signal_tx(max_sl, comm_stream_, desc_idx)) {
            if (err_out) *err_out = "Pass 16L Direct-MR CDFP-16 signal_tx failed";
            return false;
        }
        if (b + 1 < B) {
            float* d_local_q_next = d_local_q_base + static_cast<size_t>(b + 1) * q_el;
            if (!comm_.w2_direct_mr_cdfp16_reserve_tx(
                    b + 1, B, q_el, max_sl, r1_cb,
                    plan.pad_zero_start_elem, plan.pad_zero_count, d_local_q_next, comm_stream_) ||
                !check_cuda(cudaEventRecord(sp_w2_tx_ev_[b + 1], comm_stream_), "p16l tx_ev[b+1]", err_out)) {
                if (err_out && err_out->empty()) *err_out = "Pass 16L Direct-MR CDFP-16 reserve_tx failed";
                return false;
            }
        }
        const float* d_local_q_old = (b >= 2) ? (d_local_q_base + static_cast<size_t>(b - 2) * q_el) : nullptr;
        if (!comm_.w2_direct_mr_cdfp16_wait_process(
                b, B, d_local_q_b, d_local_q_old, d_out_bf16_a, d_out_bf16_b,
                q_el, r1_cb, bmap_b, max_sl, H, bcols, plan.split_ma_sp, comm_stream_)) {
            if (err_out) *err_out = "Pass 16L Direct-MR CDFP-16 wait_process failed";
            return false;
        }
    }
    if (!check_cuda(cudaGetLastError(), "run_w2_direct_mr_cdfp16_bands", err_out)) {
        return false;
    }
    cdf_poison_guard.armed = false;
    return true;
}

void Ds41Tp4Runtime::poison_nvme_offload() noexcept {
    if (tp2_gpu_fault_host_ != nullptr &&
        __atomic_load_n(tp2_gpu_fault_host_, __ATOMIC_ACQUIRE) == ds41::tp2::kTp2FaultNone) {
        __atomic_fetch_or(tp2_gpu_fault_host_, ds41::tp2::kTp2FaultIoError, __ATOMIC_RELEASE);
        ds41::arm64_dsb_sy();
    }
    if (comm_.ring_fault_host != nullptr) {
        ds41::tp2::latch_ring_fault(comm_.ring_fault_host);
    }
    if (comm_.abort_transport) {
        comm_.abort_transport();
    } else if (comm_.poison_ring) {
        comm_.poison_ring();
    }
}

bool Ds41Tp4Runtime::guesses_layer(int target, int M, const __nv_bfloat16* x) const {
    if (!tp2_router_guesses_ || !tp2_router_pred_.predicts(target - 1, M) || target >= cfg_.end_layer ||
        !weights_->has_layer(target) || !s_aux_ || !tp2_promo_ev_[0] || !tp2_promo_ev_[1]) return false;
    const LayerWeights& w = weights_->layer(target);
    return w.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16 &&
           ((reinterpret_cast<uintptr_t>(w.ffn_gate_weight.data) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u &&
           ds41::decode_fused::compute_binv_cosched_grid(M, w.shared_w1.rows, kHiddenSize).valid;
}

bool Ds41Tp4Runtime::fork_guess(cudaStream_t& on, std::string* err_out) {
    on = tp2_router_pred_.start == ds41::router_pred::Start::Front ? stream_ : s_aux_;
    if (on == stream_) return true;
    aux_stream_used_ = true;
    return check_cuda(cudaEventRecord(tp2_promo_ev_[0], stream_), "router pred fork record", err_out) &&
           check_cuda(cudaStreamWaitEvent(on, tp2_promo_ev_[0], 0), "router pred fork wait", err_out);
}

bool Ds41Tp4Runtime::launch_offload_router_pred(
    int layer_id, int M, GuessInput input, bool& launched, std::string* err_out
) {
    launched = false;
    const int next = layer_id + 1;
    if (!guesses_layer(next, M, input.first)) return true;
    cudaStream_t on;
    if (!fork_guess(on, err_out)) return false;
    launched = on == s_aux_;
    // The small gate is scaled for the state of the layer right in front of `target`, so a second guess reads the full one.
    const auto guess = [&](int target, bool second) {
        const LayerWeights& w = weights_->layer(target);
        ds41::router_pred::Extras extras{};
        if (d_tp2_pred_gate4_ != nullptr && !second) {
            extras.gate4 = d_tp2_pred_gate4_ + tp2_router_pred_.gate4_index(target) * ds41::guess_gate::kLayerBytes;
        }
        extras.correction  = d_tp2_pred_correction_;
        extras.real_scores = d_router_raw_;
        extras.run_key     = d_run_key_;
        extras.tile        = tp2_router_pred_.tile;
        return check_cuda(ds41::router_pred::launch_nvme_predict_next_layer_cold(
                              second ? input.second : input.first, static_cast<const __nv_bfloat16*>(w.ffn_gate_weight.data),
                              w.ffn_gate_bias.data, w.ffn_gate_bias.dtype,
                              &tp2_slot_table_dev_->hot_slot_ptrs[target][0], d_tp2_req_seq_, tp2_doorbell_dev_,
                              d_tp2_pred_raw_, target, M, w.shared_w1.rows, tp2_router_pred_.max_candidates, on,
                              d_cold_shield_, second, tp2_router_pred_.start == ds41::router_pred::Start::Fused,
                              extras),
                          "next-layer router pred", err_out);
    };
    if (!guess(next, false)) return false;
    // The rest of the hint: guesses for the layer after the next one, for a drive that has read those above.
    const int after = next + 1;
    if (!tp2_router_pred_.predicts_second(layer_id, M) || !guesses_layer(after, M, input.second)) return true;
    return guess(after, true);
}

// Part of a decode pass. Always queued, and the flag on the GPU says whether there is something to do: a replayed graph can
// have held copies back without this code having run, and the graph of the segment behind it may be captured only now.
bool Ds41Tp4Runtime::tp2_promote_held(bool pass_ends, std::string* err_out) {
    if (tp2_promo_in_wait_ == 0) return true;
    tp2_promo_open_ = true;
    return check_cuda(ds41::tp2_split_moe::launch_tp2_promote_held(
                          tp2_doorbell_dev_, pass_ends ? nullptr : d_tp2_wait_req_, tp2_gpu_fault_dev_,
                          &tp2_slot_table_dev_->hot_slot_ptrs[0][0], &tp2_slot_table_dev_->hot_slot_ids[0][0],
                          d_tp2_promo_barrier_, static_cast<size_t>(tp2_pool_backing_.slot_bytes),
                          ds41::tp2_split_moe::plan_tp2_promote_launch(true, true, true).grid_ctas, d_tp2_promo_orders_, s_promo_),
                      "tp2 promote held", err_out);
}

bool Ds41Tp4Runtime::tp2_drain_idle(std::string* err_out) {
    using namespace ds41::tp2_split_moe;
    rt_tp2_drain_idle_kernel<<<IdleMoves::kBlocks, 256, 0, stream_>>>(
        tp2_doorbell_dev_, tp2_gpu_fault_dev_, d_tp2_promo_orders_, tp2_pool_backing_.slot_bytes,
        &tp2_slot_table_dev_->hot_slot_ptrs[0][0], &tp2_slot_table_dev_->hot_slot_ids[0][0]);
    return check_cuda(cudaPeekAtLastError(), "tp2 drain idle movers", err_out);
}

// Copies are only held back inside a decode pass, whose last layer finishes them. If the pass broke off before that, whatever
// runs next does it first, and the main stream waits for it, so that no graph can overtake it. Outside of graphs only.
bool Ds41Tp4Runtime::tp2_finish_broken_pass(std::string* err_out) {
    if (!tp2_pass_open_) return true;
    if (!tp2_promote_held(/*pass_ends=*/true, err_out) || !join_tp2_promo(err_out)) return false;
    if (tp2_rotate_idle_ && !tp2_drain_idle(err_out)) return false;
    tp2_pass_open_ = mhc_side_decode_scope_; // a wide batch asks for this in the middle of its pass
    return true;
}

// Waits until the proxy has finished every decode request and the GPU has let go of the decode staging.
bool Ds41Tp4Runtime::tp2_quiesce_decode(std::string* err_out) {
    if (!tp2_finish_broken_pass(err_out)) return false;
    const uint64_t req_s = tp2_doorbell_host_->load_req_seq_acquire();
    // Leave room for the proxy's 15 s drive wait and 10 s staging wait.
    const uint64_t limit_ns = link_guard_ ? 30000000000ULL : 5000000000ULL;
    const uint64_t t0_ns = ds41::tp2::steady_now_ns();
    while (tp2_doorbell_host_->load_done_seq_acquire() < req_s) {
        if (nvme_offload_is_faulted()) {
            poison_nvme_offload();
            if (err_out) *err_out = "NVMe proxy faulted before prefill cold sweep";
            return false;
        }
        if (ds41::tp2::steady_now_ns() - t0_ns > limit_ns) {
            if (link_guard_ && tp2_doorbell_host_->load_done_seq_acquire() >= req_s && !nvme_offload_is_faulted()) break;
            if (tp2_gpu_fault_host_ != nullptr) {
                __atomic_fetch_or(tp2_gpu_fault_host_, ds41::tp2::kTp2FaultTimeout, __ATOMIC_RELEASE);
                ds41::arm64_dsb_sy();
            }
            poison_nvme_offload();
            if (err_out) *err_out = "NVMe proxy quiesce timeout before prefill cold sweep";
            return false;
        }
        ds41::tp2::cpu_relax();
    }
    const uint64_t promo_target = ds41::tp2::abi_host_load_acquire_u64(&tp2_doorbell_host_->out_promo_seq);
    while (tp2_doorbell_host_->load_promo_done_seq_acquire() < promo_target) {
        if (nvme_offload_is_faulted()) {
            poison_nvme_offload();
            if (err_out) *err_out = "NVMe proxy faulted waiting for decode staging release";
            return false;
        }
        if (ds41::tp2::steady_now_ns() - t0_ns > limit_ns) {
            if (link_guard_ && tp2_doorbell_host_->load_promo_done_seq_acquire() >= promo_target && !nvme_offload_is_faulted()) break;
            if (tp2_gpu_fault_host_ != nullptr) {
                __atomic_fetch_or(tp2_gpu_fault_host_, ds41::tp2::kTp2FaultTimeout, __ATOMIC_RELEASE);
                ds41::arm64_dsb_sy();
            }
            poison_nvme_offload();
            if (err_out) *err_out = "NVMe decode staging release timeout before prefill cold sweep";
            return false;
        }
        ds41::tp2::cpu_relax();
    }
    if (tp2_rotate_idle_ && ds41::tp2::abi_host_load_acquire_u64(&tp2_doorbell_host_->idle_pending) &&
        !check_cuda(cudaStreamSynchronize(stream_), "tp2 idle movers before loan", err_out)) return false;
    if (!tp2_proxy_.residents_in_place()) {
        poison_nvme_offload();
        if (err_out) *err_out = "NVMe offload: an expert is not in its slot (DS41_TP1_ROTATE_SLOTS)";
        return false;
    }
    return true;
}

bool Ds41Tp4Runtime::run_nvme_offload_moe_routed(
    int layer_id,
    int M,
    int H,
    int I_rank,
    const uint8_t* d_act_fp8,
    const uint8_t* d_act_scale,
    const int32_t* d_routed_eids,
    const float* d_routed_rw,
    const int32_t* d_num_active,
    bool run_shared,
    bool sp_active,
    bool force_prefill_kernels,
    const std::function<bool()>& start_shared,
    const std::function<bool()>& finish_shared,
    bool shared_beside,
    GuessInput input,
    float* d_moe_out,
    const ds41::tp2_split_moe::Tp2CombineTx& moe_tx,
    bool one_w2,
    std::string* err_out
) {
    const auto offload_spec = nvme_spec();
    if (layer_id < 0 || layer_id >= kNumLayers || !offload_spec.active || I_rank != offload_spec.inter_per_rank) {
        if (err_out) *err_out = "NVMe offload MoE invalid layer_id or expert width";
        return false;
    }
    if (nvme_offload_is_faulted()) {
        poison_nvme_offload();
        if (err_out) *err_out = "NVMe offload is faulted (fail-closed) at layer " + std::to_string(layer_id);
        return false;
    }
    if (!tp2_slot_table_dev_ || !tp2_slot_table_host_ || !tp2_doorbell_dev_ || !tp2_doorbell_host_ ||
        !tp2_gpu_fault_dev_ || !d_tp2_partials_ || !d_tp2_hot_active_ptrs_ || !d_tp2_cold_active_ptrs_) {
        if (err_out) *err_out = "NVMe offload device tables not initialized";
        return false;
    }

    auto* const slot_tbl_bytes = reinterpret_cast<uint8_t*>(tp2_slot_table_dev_);
    const size_t layer_ptr_off = static_cast<size_t>(layer_id) * ds41::tp2::kTp2DoorbellNumExperts * sizeof(const uint8_t*);
    const size_t layer_i32_off = static_cast<size_t>(layer_id) * ds41::tp2::kTp2DoorbellNumExperts * sizeof(int32_t);
    const uint8_t** const d_hot_ptrs_mut = reinterpret_cast<const uint8_t**>(
        slot_tbl_bytes + offsetof(ds41::tp2::Tp2SplitSlotTable, hot_slot_ptrs) + layer_ptr_off);
    const uint8_t* const* const d_hot_ptrs = static_cast<const uint8_t* const*>(d_hot_ptrs_mut);
    int32_t* const d_hot_slots_mut = reinterpret_cast<int32_t*>(
        slot_tbl_bytes + offsetof(ds41::tp2::Tp2SplitSlotTable, hot_slot_ids) + layer_i32_off);
    const uint8_t** const d_cold_ptrs_mut = reinterpret_cast<const uint8_t**>(
        slot_tbl_bytes + offsetof(ds41::tp2::Tp2SplitSlotTable, cold_staging_ptrs) + layer_ptr_off);
    int32_t* const d_cold_slots_mut = reinterpret_cast<int32_t*>(
        slot_tbl_bytes + offsetof(ds41::tp2::Tp2SplitSlotTable, cold_staging_slots) + layer_i32_off);

    const bool use_decode_split = nvme_offload_takes_decode_split(M, sp_active, force_prefill_kernels);

    // The promotions of the layer before read the request number, the cold expert ids and their count, and they discard the
    // activations. The split below is the first to write any of these.
    if (!join_tp2_promo(err_out)) return false;

    if (use_decode_split) {
        // Decode stages misses in the slabs that a cross-layer prefill read may still be writing. During a graph
        // capture there is nothing left to drain, forward_tokens did it.
        if (!drain_tp2_pf_prestream(err_out)) return false;
        // Wave B2 Decode / Verify Split-MoE Pipeline (0-ULP guaranteed, 100% CUDA-Graph safe):
        //   - Shared expert (`shared_w1w3` + `shared_w2`) is already running asynchronously on `s_aux_`, or starts
        //     there behind the doorbell and the guess (DS41_OFFLOAD_DOORBELL_FIRST),
        //     and joins via `finish_shared()` AFTER cold W2 completes (right before Phase C combine).
        //   - Step 0: Fused 1-CTA hot/cold CSR partition + `d_hot_active_ptrs_` populate + Tp2DoorbellAbi ring.
        //   - Phase A: GPU computes hot resident experts (`M_TILE=32` W13 when M >= 12) while CPU proxy fetches cold.
        //   - Phase B: Role-Major W13->W2 pipelined wait + cold compute (`M_TILE=32` W13 when M >= 12).
        //   - Phase C + Epilogue: Canonical ascending-slot FP32 combine (+ shared expert), overlapped on `s_aux_`
        //     in Mode A with GPU D2D promotion + fused dead-scratch L2 discard (`d_moe_act_fp8_`/`sc_`)
        //     + `hot_slot_ptrs`/`hot_slot_ids` publish + sparse cold staging clear + `promo_done_seq` release!
        const uint32_t doorbell_flags = tp2_decode_doorbell_flags_;
        const bool idle = tp2_rotate_idle_ && mhc_side_decode_scope_ && M <= 5;
        // DS41_TP2_PROMO_IN_WAIT, in a decode pass only: that always runs to the last layer. A small prefill chunk takes this
        // path too, but can end at layer 20, and nobody would finish what it had held back.
        const bool may_hold = tp2_promo_in_wait_ != 0 && mhc_side_decode_scope_;
        if (!check_cuda(ds41::tp2_split_moe::launch_tp2_split_hot_cold_csr(
                d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_slot_, d_num_active,
                d_hot_ptrs, d_cold_ptrs_mut,
                d_tp2_hot_ei_map_, d_tp2_cold_ei_map_, d_tp2_cold_eids_,
                d_tp2_num_hot_, d_tp2_num_cold_, d_tp2_num_misses_ + layer_id, d_tp2_wait_req_,
                /*d_tok_cold_mask=*/nullptr, d_tp2_work_ctrs_,
                tp2_doorbell_dev_, d_tp2_req_seq_,
                M, static_cast<uint32_t>(layer_id),
                ds41::tp2::kTp2PhaseDecodeSplit, /*bank_half=*/0u, tp2_step_id_,
                /*always_notify_lru=*/true, stream_, tp2_gpu_fault_dev_,
                doorbell_flags, 200000000u,
                d_tp2_hot_active_ptrs_, d_tp2_step_id_dev_,
                d_cold_shield_, cold_shield_cfg_.tau_at(layer_id), d_tp2_strip_ctrs_, idle ? d_slot_ids_ : nullptr),
                "tp2 split_hot_cold_csr", err_out)) {
            return false;
        }
        // While this layer computes and its cold experts come in: guess those of the next one for the proxy.
        bool pred_launched = false;
        if (!launch_offload_router_pred(layer_id, M, input, pred_launched, err_out) || !start_shared()) return false;
        // DS41_TP2_COLD_BESIDE: the split has rung the doorbell and written both lists. From here on the resident and the
        // cold experts share only read inputs and the fault word, which both raise with an atomic OR: their work counters,
        // activations and partials are apart. The waits of the cold side depend on the host alone.
        const cudaStream_t cold_stream = tp2_cold_beside_ ? s_promo_ : stream_;
        if (tp2_cold_beside_) {
            tp2_promo_open_ = true;
            if (!check_cuda(cudaEventRecord(tp2_promo_ev_[3], stream_), "tp2 cold fork record", err_out) ||
                !check_cuda(cudaStreamWaitEvent(cold_stream, tp2_promo_ev_[3], 0), "tp2 cold fork wait", err_out)) {
                return false;
            }
            // In front of the waits for the drive: the proxy may need a read buffer that these copies still hold.
            if (may_hold && !tp2_promote_held(/*pass_ends=*/false, err_out)) return false;
        }
        if (!check_cuda(ds41::tp2_split_moe::launch_tp2_decode_phase_a_hot_slots(
                d_act_fp8, d_act_scale, d_expert_rows_, d_pair_rw_, d_pair_slot_,
                d_expert_offs_, d_active_exp_, d_tp2_hot_ei_map_, d_tp2_num_hot_,
                d_tp2_hot_active_ptrs_, d_moe_act_fp8_, d_moe_act_sc_, d_tp2_partials_,
                d_tp2_work_ctrs_, M, H, I_rank, sm_count_, stream_,
                /*dev_ptr_table=*/true, /*is_cold=*/false, tp2_gpu_fault_dev_,
                ds41::tp2_split_moe::env_tp2_decode_stream(), d_tp2_strip_ctrs_),
                "tp2 decode_phase_a_hot_slots", err_out)) {
            return false;
        }
        // DS41_GAP_L2PF: with the shared expert on s_aux_ these were the last weights that stream_ reads in this layer.
        const bool gap_here = shared_beside && l2pf_windows::gap_on(gap_l2pf_, l2pf_windows::kGapExperts, M);
        if (gap_here && !check_cuda(cudaEventRecord(ev_gap_l2pf_, stream_), "gap l2pf behind the experts", err_out)) return false;
        const bool is_mode_a =
            (tp2_pool_backing_.mode == ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma);
        const auto promo_cfg = ds41::tp2_split_moe::plan_tp2_promote_launch(
            is_mode_a,
            s_aux_ != nullptr,
            tp2_promo_ev_[0] != nullptr && tp2_promo_ev_[1] != nullptr);
        // DS41_TP2_PROMO_IN_WAIT: the last half waits for the next layer with misses, behind the last layer it runs at once.
        const bool hold       = may_hold && promo_cfg.overlap_on_aux;
        const bool last_layer = layer_id + 1 >= cfg_.end_layer;
        // DS41_TP2_EARLY_PROMOTE: the W13 half of the promotions, while W2 is still on its way from the drive.
        const bool early_promote = (doorbell_flags & ds41::tp2::kTp2DoorbellFlagEarlyPromote) != 0u;
        if ((doorbell_flags & ds41::tp2::kTp2DoorbellFlagRoleMajorSplit) != 0u) {
            if (!check_cuda(ds41::tp2_split_moe::launch_tp2_decode_phase_b_cold_pipelined(
                    d_act_fp8, d_act_scale, d_expert_rows_, d_pair_rw_, d_pair_slot_,
                    d_expert_offs_, d_active_exp_, d_tp2_cold_ei_map_, d_tp2_num_cold_,
                    d_cold_ptrs_mut, d_moe_act_fp8_, d_moe_act_sc_, d_tp2_partials_,
                    d_tp2_work_ctrs_, tp2_doorbell_dev_, d_tp2_req_seq_, d_tp2_wait_req_,
                    tp2_gpu_fault_dev_, M, H, I_rank, sm_count_, cold_stream, 200000000u, comm_.ring_fault_dev,
                    d_tp2_cold_eids_, d_tp2_cold_active_ptrs_,
                    {d_tp2_promo_barrier_, static_cast<uint32_t>(layer_id), static_cast<size_t>(tp2_pool_backing_.slot_bytes),
                     early_promote ? promo_cfg.grid_ctas : 0, d_tp2_promo_orders_, hold && !last_layer && tp2_promo_in_wait_ > 1,
                     tp2_drive_cells_ && tp2_drive_cells_.may_swap(), idle}),
                    "tp2 decode_phase_b_cold_pipelined", err_out)) {
                return false;
            }
        } else {
            if (!check_cuda(ds41::tp2_split_moe::launch_tp2_wait_cold(
                    tp2_doorbell_dev_, d_tp2_req_seq_, d_tp2_wait_req_,
                    d_tp2_num_cold_, tp2_gpu_fault_dev_, cold_stream, 200000000u, comm_.ring_fault_dev,
                    d_cold_ptrs_mut, d_tp2_cold_eids_, d_tp2_cold_active_ptrs_, d_tp2_promo_orders_),
                    "tp2 wait_cold", err_out)) {
                return false;
            }
            if (!check_cuda(ds41::tp2_split_moe::launch_tp2_decode_phase_b_cold(
                    d_act_fp8, d_act_scale, d_expert_rows_, d_pair_rw_, d_pair_slot_,
                    d_expert_offs_, d_active_exp_, d_tp2_cold_ei_map_, d_tp2_num_cold_,
                    d_tp2_cold_active_ptrs_, d_moe_act_fp8_, d_moe_act_sc_, d_tp2_partials_,
                    d_tp2_work_ctrs_, M, H, I_rank, sm_count_, cold_stream,
                    /*dev_ptr_table=*/true, tp2_gpu_fault_dev_),
                    "tp2 decode_phase_b_cold", err_out)) {
                return false;
            }
        }
        if (tp2_cold_beside_ && !join_tp2_promo(err_out)) return false;
        // Join async shared_expert (`s_aux_`) AFTER cold W2 finishes and RIGHT BEFORE Phase C combine!
        if (!finish_shared()) return false;

        // Wave B2: Mode A (`HybridCudaMallocHostNuma`) promotes via GPU D2D publishing
        // `hot_slot_ptrs`/`hot_slot_ids`, and folds both dead-scratch L2 discards (`d_moe_act_fp8_`
        // + `d_moe_act_sc_`, saving 2 launches/layer = 80 launches/step!). In Mode A, overlap the
        // epilogue on `s_aux_` concurrently with `canonical_combine_f32` (intra-layer fork/join).
        const size_t dead_act_bytes = static_cast<size_t>(M) * kTopK * static_cast<size_t>(I_rank);
        const size_t dead_sc_bytes  = static_cast<size_t>(M) * kTopK * static_cast<size_t>(I_rank / 32);

        auto launch_promote_and_discard = [&](cudaStream_t promo_stream) -> bool {
            return check_cuda(ds41::tp2_split_moe::launch_tp2_promote_staging_to_resident(
                    tp2_doorbell_dev_, d_tp2_req_seq_, d_tp2_wait_req_, tp2_gpu_fault_dev_,
                    promo_cfg.is_mode_a ? d_hot_ptrs_mut : nullptr,
                    d_cold_ptrs_mut, d_tp2_promo_barrier_,
                    static_cast<uint32_t>(layer_id), promo_stream,
                    static_cast<size_t>(tp2_pool_backing_.slot_bytes), promo_cfg.grid_ctas,
                    promo_cfg.is_mode_a ? d_hot_slots_mut : nullptr,
                    d_cold_slots_mut,
                    d_tp2_cold_eids_, d_tp2_num_cold_,
                    d_moe_act_fp8_, dead_act_bytes,
                    d_moe_act_sc_, dead_sc_bytes, early_promote, d_tp2_promo_orders_, hold, idle),
                    "tp2 release_cold_staging_and_discard_l2", err_out);
        };

        if (promo_cfg.overlap_on_aux) {
            // On s_promo_ the promotions run on under the all-reduce and the next attention, up to join_tp2_promo().
            const bool late_join = tp2_promo_late_;
            const cudaStream_t promo_stream = late_join ? s_promo_ : s_aux_;
            if (!check_cuda(cudaEventRecord(tp2_promo_ev_[0], stream_), "tp2 promo fork record", err_out) ||
                !check_cuda(cudaStreamWaitEvent(promo_stream, tp2_promo_ev_[0], 0), "tp2 promo fork wait", err_out)) {
                return false;
            }
            // The router prediction on s_aux_ stays in front of the promotions.
            if (late_join && pred_launched &&
                (!check_cuda(cudaEventRecord(tp2_promo_ev_[1], s_aux_), "router pred done record", err_out) ||
                 !check_cuda(cudaStreamWaitEvent(s_promo_, tp2_promo_ev_[1], 0), "router pred promo wait", err_out))) {
                return false;
            }
            if (late_join) tp2_promo_open_ = true;
            else           aux_stream_used_ = true;
            if (!launch_promote_and_discard(promo_stream) ||
                (!late_join && !check_cuda(cudaEventRecord(tp2_promo_ev_[1], s_aux_), "tp2 promo done record", err_out))) {
                return false;
            }
            if (may_hold && last_layer && !tp2_promote_held(/*pass_ends=*/true, err_out)) return false;
            // Behind the record above, or the join of the router prediction below would wait for it. With one node not in a
            // layer with a missing expert: DRAM is busy with it and its promotion there. Two nodes lost with that rule.
            if (!launch_gap_l2pf(l2pf_windows::kGapExperts, layer_id, M, err_out, gap_here ? ev_gap_l2pf_ : nullptr,
                                 tp_policy_.gap_l2pf_no_miss ? d_tp2_num_misses_ + layer_id : nullptr)) return false;
            if (!check_cuda(ds41::tp2_split_moe::launch_tp2_canonical_combine_f32(
                    run_shared ? d_shared_out_ : nullptr, d_tp2_partials_, d_moe_out,
                    M, H, stream_, /*discard_partials_l2=*/true, tp2_gpu_fault_dev_,
                    /*out_stride=*/0, /*col0=*/0, d_cold_shield_, d_tp2_combine_, moe_tx),
                    "tp2 canonical_combine_f32", err_out)) {
                return false;
            }
            // Joins the router prediction too: on s_aux_ it runs before the promotion.
            if ((!late_join || pred_launched) &&
                !check_cuda(cudaStreamWaitEvent(stream_, tp2_promo_ev_[1], 0), "tp2 promo join wait", err_out)) {
                return false;
            }
        } else {
            if (!check_cuda(ds41::tp2_split_moe::launch_tp2_canonical_combine_f32(
                    run_shared ? d_shared_out_ : nullptr, d_tp2_partials_, d_moe_out,
                    M, H, stream_, /*discard_partials_l2=*/true, tp2_gpu_fault_dev_,
                    /*out_stride=*/0, /*col0=*/0, d_cold_shield_, d_tp2_combine_, moe_tx),
                    "tp2 canonical_combine_f32", err_out)) {
                return false;
            }
            if (!launch_promote_and_discard(stream_)) {
                return false;
            }
            if (pred_launched &&
                (!check_cuda(cudaEventRecord(tp2_promo_ev_[1], s_aux_), "router pred done record", err_out) ||
                 !check_cuda(cudaStreamWaitEvent(stream_, tp2_promo_ev_[1], 0), "router pred join wait", err_out))) {
                return false;
            }
        }
        return check_cuda(cudaGetLastError(), "run_nvme_offload_moe_routed decode", err_out);
    }

    // Prefill / wide-batch path with two cold banks. It leaves the decode cache alone, except for the
    // experts that DS41_TP2_PREFILL_SEED makes resident in the wave sweep below.
    // Quiesce any trailing fire-and-forget decode LRU doorbell AND GPU overflow-staging readers
    // before inspecting tp2_cache_dir_ or reusing tp2_prefill_bank_slabs_.
    if (!tp2_quiesce_decode(err_out)) return false;

    // Complete shared expert once for the full [0..M) batch before canonical combine / wave accum consumes d_shared_out_.
    // With DS41_TP2_PREFILL_ONE_W2 it is part of the W2 pass of the caller.
    if (!one_w2 && !finish_shared()) return false;
    if (tp1_lm_frame_) return tp1_lm_keep_expert_input(d_act_fp8, d_act_scale, M, run_shared, err_out);
    if (share_part_) return share_wait_for_experts(layer_id, d_act_fp8, d_act_scale, run_shared, d_moe_out, M, err_out);

#ifdef DS41_TP2_PREFILL_WAVE_LM_INCLUDED
    // Zero-Partials Ascending-`eid` Wave Sweep + L+1 Deterministic Bank-0 Pre-Stream + L37..L39 Sparse Skip!
    const bool use_eid_wave =
        ds41::tp2_wave_lm::env_tp2_prefill_eid_wave() &&
        (d_moe_out != nullptr) &&
        (tp2_prefill_bank_slots_ > 0u);
    if (use_eid_wave) {
        // Waves without W2 write neither buffer, whatever this rank does with the shared expert.
        Tp2PrefillChunk chunk{d_act_fp8, d_act_scale, run_shared || one_w2 ? d_shared_out_ : nullptr, d_moe_out, M};
        tp2_trace('A', layer_id, 0, 0, M, true);
        tp2_group_.on = false;
        // The map needs the CSR only, and the wait for the CSR brings its counts along.
        const bool map = one_w2 && tp2_groups_for(M);
        if ((map && !tp2_launch_groups(M, d_num_active, err_out)) || !tp2_read_chunk_csr(d_num_active, chunk, err_out)) {
            (void)drain_tp2_pf_prestream();
            return false;
        }
        if (map) tp2_take_groups(layer_id, chunk);
        // Without room for the copies the waves make the whole output, as without one_w2, and the bands of the caller send it.
        const bool w2_in_waves = one_w2 && !tp2_w2_has_room(layer_id, chunk);
        if ((w2_in_waves && !finish_shared()) ||
            !run_tp2_prefill_wave_sweep(layer_id, tp2_prestream_after(layer_id, M), tp2_bulk_cold(layer_id, M), &chunk, 1,
                                        nullptr, err_out, one_w2 && !w2_in_waves)) {
            return false;
        }
        if (w2_in_waves) return tp2_w2_from_rows(d_moe_out, M, err_out);
        if (one_w2) return check_cuda(cudaGetLastError(), "run_nvme_offload_moe_routed w1w3 waves", err_out);
        const size_t pairs = static_cast<size_t>(M) * kTopK;
        if (!check_cuda(ds41::ptx_l2::launch_discard_dead_scratch_l2(
                            d_moe_act_fp8_, pairs * static_cast<size_t>(I_rank), stream_),
                        "tp2 wave discard dead moe_act_fp8 L2", err_out) ||
            !check_cuda(ds41::ptx_l2::launch_discard_dead_scratch_l2(
                            d_moe_act_sc_, pairs * static_cast<size_t>(I_rank / 32), stream_),
                        "tp2 wave discard dead moe_act_sc L2", err_out)) {
            (void)drain_tp2_pf_prestream();
            return false;
        }
        tp2_trace_stage(PfStage::Discard, layer_id);
        if (layer_id + 1 >= tp2_pf_end_layer_) tp2_trace_flush();
        return check_cuda(cudaGetLastError(), "run_nvme_offload_moe_routed wave sweep", err_out);
    }

    // Fallback path (`DS41_TP2_PREFILL_EID_WAVE=0`): drain any stale pre-stream first.
    if (!drain_tp2_pf_prestream(err_out)) return false;
#endif

    // Copy this layer's static hot pointer table (3 KiB) ONCE into device-resident `cudaMalloc`
    // `d_tp2_hot_active_ptrs_` so prefill hot compute uses GPU `__ldg` instead of per-tile C2C `ld.acquire.sys`!
    if (!check_cuda(cudaMemcpyAsync(
            d_tp2_hot_active_ptrs_,
            tp2_slot_table_host_->hot_slot_ptrs[layer_id],
            static_cast<size_t>(kNumRoutedExperts) * sizeof(const uint8_t*),
            cudaMemcpyHostToDevice, stream_),
            "tp2 pf copy hot_active_ptrs", err_out)) {
        return false;
    }

    // Count this layer's total cold experts from the already-quiesced host hot-pointer table (~200 ns).
    int layer_total_cold = 0;
    for (int e = 0; e < kNumRoutedExperts; ++e) {
        if (tp2_slot_table_host_->hot_slot_ptrs[layer_id][e] == nullptr) {
            ++layer_total_cold;
        }
    }

    // Zero-extra-RAM 1-Sweep Prefill (`DS41_TP2_PREFILL_1SWEEP=1` default):
    // Reuses idle `d_pf_scratch_arena_` (~1,394.8 MiB) for FP32 partials + cold W2-tail/S2 stash:
    //   - M <= 11,766 -> T = 1 (1 sweep, zero stash copy)
    //   - M = 16,384  -> T = 2 (N_tile = 2560: 960 MiB partials + <=250 MiB cold stash + 16 MiB CSR = 1,226 MiB)
    //     -> 1 SINGLE NVMe sweep for the full 16K chunk with 0-ULP parity and ZERO extra RAM!
    const char* env_1sweep = std::getenv("DS41_TP2_PREFILL_1SWEEP");
    const bool enable_1sweep = (!env_1sweep || env_1sweep[0] == '\0') ? true : (std::atoi(env_1sweep) != 0);
    const auto tile_plan = ds41::tp2_split_moe::plan_tp2_prefill_w2_tiles(
        M, offload_spec.blob_offsets(),
        (d_pf_scratch_arena_ != nullptr && !tp2_ws_owner_.lent) ? pf_scratch_arena_bytes_ : 0u,
        layer_total_cold,
        tp2_partials_max_m_,
        // The stash copies W2 and S2 as one piece. Compact slots keep S2 elsewhere, so they take the windows below.
        enable_1sweep && !tp2_pool_backing_.blob_compact());

    float* pf_partials        = d_tp2_partials_;
    uint8_t* pf_stash_base    = nullptr;
    int    win_cap            = std::max(1, tile_plan.win_cap);
    const float* pf_sh_base   = run_shared ? d_shared_out_ : nullptr;
    int32_t* pf_csr_blk       = reinterpret_cast<int32_t*>(d_moe_out_band_);
    const int n_tile          = (tile_plan.tile_width > 0) ? tile_plan.tile_width : H;
    const bool multi_tile     = (tile_plan.num_tiles > 1);
    if (tile_plan.use_arena && d_pf_scratch_arena_ != nullptr) {
        if (run_shared && d_shared_out_ != nullptr && d_shared_out_ != d_moe_out) {
            if (!check_cuda(cudaMemcpyAsync(
                    d_moe_out, d_shared_out_,
                    static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream_),
                    "tp2 pf preserve shared_out before arena partials", err_out)) {
                return false;
            }
        }
        pf_partials   = reinterpret_cast<float*>(d_pf_scratch_arena_ + tile_plan.partials_offset);
        pf_stash_base = multi_tile ? (d_pf_scratch_arena_ + tile_plan.stash_offset) : nullptr;
        pf_sh_base    = run_shared ? d_moe_out : nullptr;
        pf_csr_blk    = reinterpret_cast<int32_t*>(d_pf_scratch_arena_ + tile_plan.csr_tail_offset);
    }
    for (int m0 = 0; m0 < M; m0 += win_cap) {
        const int sub_m = std::min(win_cap, M - m0);
        const int32_t* cur_num_active = d_num_active;

        if (M > win_cap) {
            // Rebuild CSR for token window [m0, m0 + sub_m) so every window executes the exact
            // same 0-ULP disjoint-partials + canonical combine kernels within bounded RAM.
            const int32_t* win_eids = d_routed_eids + static_cast<size_t>(m0) * kTopK;
            const float*   win_rw   = d_routed_rw   + static_cast<size_t>(m0) * kTopK;
            cur_num_active = d_num_active_;
            if (sub_m >= 128) {
                int32_t* d_csr_blk = pf_csr_blk;
                const int n_pairs = sub_m * kTopK;
                rt_moe_pack_csr_hist_kernel<<<kCsrParallelBlocks, 256, 0, stream_>>>(
                    win_eids, n_pairs, d_csr_blk);
                rt_moe_pack_csr_scan_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                    d_csr_blk, d_active_exp_, d_expert_offs_, d_num_active_,
                    0, nullptr, nullptr, nullptr);
                rt_moe_pack_csr_scatter_kernel<<<kCsrParallelBlocks, 256, 0, stream_>>>(
                    win_eids, win_rw, n_pairs, d_csr_blk,
                    d_expert_rows_, d_pair_rw_, d_tok_to_pairs_, d_pair_slot_);
            } else {
                const int csr_blk_threads = (sub_m * kTopK <= 768) ? kNumRoutedExperts : 256;
                rt_moe_pack_csr_kernel<<<1, csr_blk_threads, 0, stream_>>>(
                    win_eids, win_rw, sub_m,
                    d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_,
                    d_tok_to_pairs_, d_pair_slot_, d_num_active_,
                    0, nullptr, nullptr, nullptr, d_moe_work_ctr_);
            }
            if (!check_cuda(cudaGetLastError(), "tp2 prefill window csr", err_out)) return false;
        }

        if (!check_cuda(cudaMemcpyAsync(h_tp2_pf_num_active_, cur_num_active, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream_), "tp2 pf copy num_active", err_out) ||
            !check_cuda(cudaMemcpyAsync(h_tp2_pf_active_exp_, d_active_exp_,
                                        static_cast<size_t>(kNumRoutedExperts) * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream_), "tp2 pf copy active_exp", err_out) ||
            !check_cuda(cudaStreamSynchronize(stream_), "tp2 pf sync active_exp", err_out)) {
            return false;
        }

        const int n_act = std::clamp(*h_tp2_pf_num_active_, 0, kNumRoutedExperts);
        std::array<int32_t, kNumRoutedExperts> eid_to_ei{};
        eid_to_ei.fill(-1);
        std::vector<uint16_t> active_u16;
        active_u16.reserve(static_cast<size_t>(n_act));
        for (int ei = 0; ei < n_act; ++ei) {
            const int e = h_tp2_pf_active_exp_[ei];
            if (e >= 0 && e < kNumRoutedExperts) {
                eid_to_ei[static_cast<size_t>(e)] = ei;
                active_u16.push_back(static_cast<uint16_t>(e));
            }
        }

        ds41::tp2::PrefillSweepPlan plan{};
        if (!tp2_prefill_ctrl_.plan_layer_sweep(
                static_cast<uint32_t>(layer_id), active_u16.data(), active_u16.size(), plan)) {
            poison_nvme_offload();
            if (err_out) *err_out = "PrefillColdBankController::plan_layer_sweep failed";
            return false;
        }

        std::array<ds41::tp2::PrefillBankHandle, 2> bank_h{};
        struct BankDrainGuard {
            ds41::tp2::PrefillColdBankController* ctrl;
            std::array<ds41::tp2::PrefillBankHandle, 2>* handles;
            ~BankDrainGuard() {
                if (!ctrl || !handles) return;
                for (auto& h : *handles) {
                    if (h.in_flight) (void)ctrl->finish_chunk_async(h);
                }
            }
        } drain_guard{&tp2_prefill_ctrl_, &bank_h};

        // Kick off chunk 0 async NVMe read into bank 0 BEFORE hot-expert GPU compute (full overlap!).
        if (plan.num_chunks > 0u) {
            if (!tp2_prefill_ctrl_.start_chunk_async(plan, 0u, 0u, bank_h[0])) {
                poison_nvme_offload();
                if (err_out) *err_out = "PrefillColdBankController::start_chunk_async(0) failed";
                return false;
            }
        }

        // Clear the device-resident stash pointer table (`d_tp2_cold_active_ptrs_`, idle during prefill)
        // so any un-stashed expert entry fails closed cleanly before Tile 1..T-1 W2 runs.
        if (multi_tile) {
            if (!check_cuda(cudaMemsetAsync(
                    d_tp2_cold_active_ptrs_, 0,
                    static_cast<size_t>(kNumRoutedExperts) * sizeof(const uint8_t*), stream_),
                    "tp2 pf zero cold stash ptrs", err_out)) {
                return false;
            }
        }

        const uint8_t* const win_act_fp8 = d_act_fp8   + static_cast<size_t>(m0) * H;
        const uint8_t* const win_act_sc  = d_act_scale + static_cast<size_t>(m0) * (H / 32);

        // Zero-extra-RAM Prefill Hot-Bank Interleaving (0-ULP):
        // Upload the window's full `h_hot_map[0..n_hot-1]` ONCE, then slice hot compute across
        // `plan.num_chunks` so each double-buffered NVMe chunk overlaps with ~1/N hot slice
        // instead of blocking chunk 2 behind all ~252 hot experts!
        int32_t n_hot = 0;
        int32_t* const h_hot_map = h_tp2_pf_ei_map_ + 2 * kNumRoutedExperts;
        for (uint16_t e : plan.hot_eids) {
            if (e < kNumRoutedExperts && eid_to_ei[e] >= 0) {
                h_hot_map[n_hot++] = eid_to_ei[e];
            }
        }
        const uint32_t num_hot_slices = ds41::tp2_split_moe::tp2_prefill_num_hot_slices(n_hot, plan.num_chunks);
        if (n_hot > 0) {
            if (!check_cuda(cudaMemcpyAsync(d_tp2_hot_ei_map_, h_hot_map,
                                            static_cast<size_t>(n_hot) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream_),
                            "tp2 pf hot ei_map", err_out)) {
                return false;
            }
        }
        auto launch_hot_slice = [&](uint32_t slice_idx) -> bool {
            const auto sl = ds41::tp2_split_moe::tp2_prefill_hot_slice(n_hot, plan.num_chunks, slice_idx);
            if (sl.count <= 0) return true;
            // Ping-pong host pinned count slots [2] and [3]: slice s-2 is guaranteed complete
            // via cudaEventSynchronize(tp2_pf_bank_ev_[next_bank]) before slot reuse.
            int32_t* const h_cnt_slot = &h_tp2_pf_num_sub_[2u + (slice_idx & 1u)];
            *h_cnt_slot = sl.count;
            if (!check_cuda(cudaMemsetAsync(d_tp2_work_ctrs_, 0, 4u * sizeof(uint32_t), stream_),
                            "tp2 pf hot work_ctrs", err_out) ||
                !check_cuda(cudaMemcpyAsync(d_tp2_num_hot_, h_cnt_slot, sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream_),
                            "tp2 pf hot num", err_out)) {
                return false;
            }
            if (!multi_tile) {
                return check_cuda(ds41::tp2_split_moe::launch_tp2_decode_phase_a_hot_slots(
                    win_act_fp8, win_act_sc, d_expert_rows_, d_pair_rw_, d_pair_slot_,
                    d_expert_offs_, d_active_exp_, d_tp2_hot_ei_map_ + sl.begin, d_tp2_num_hot_,
                    d_tp2_hot_active_ptrs_, d_moe_act_fp8_, d_moe_act_sc_, pf_partials,
                    d_tp2_work_ctrs_, sub_m, H, I_rank, sm_count_, stream_,
                    /*dev_ptr_table=*/true, /*is_cold=*/false, tp2_gpu_fault_dev_),
                    "tp2 pf hot compute", err_out);
            }
            return check_cuda(ds41::tp2_split_moe::launch_tp2_prefill_w1w3_slots(
                       win_act_fp8, win_act_sc, d_expert_rows_, d_pair_rw_,
                       d_expert_offs_, d_active_exp_, d_tp2_hot_ei_map_ + sl.begin, d_tp2_num_hot_,
                       d_tp2_hot_active_ptrs_, d_moe_act_fp8_, d_moe_act_sc_,
                       d_tp2_work_ctrs_ + 0, sub_m, H, I_rank, sm_count_, stream_,
                       /*dev_ptr_table=*/true, /*is_cold=*/false, tp2_gpu_fault_dev_),
                       "tp2 pf hot w1w3", err_out) &&
                   check_cuda(ds41::tp2_split_moe::launch_tp2_prefill_w2_tile_slots(
                       d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                       d_expert_offs_, d_active_exp_, d_tp2_hot_ei_map_ + sl.begin, d_tp2_num_hot_,
                       d_tp2_hot_active_ptrs_, pf_partials, d_tp2_work_ctrs_ + 1,
                       sub_m, n_tile, I_rank, sm_count_, stream_,
                       /*dev_ptr_table=*/true, /*is_cold=*/false, tp2_gpu_fault_dev_,
                       /*col0=*/0, /*w2_col_base=*/0,
                       offload_spec.off_w2, offload_spec.off_s2),
                       "tp2 pf hot w2 tile0", err_out);
        };

        // Launch hot slice 0 while NVMe streams chunk 0 into bank 0!
        if (num_hot_slices > 0u) {
            if (!launch_hot_slice(0u)) return false;
        }

        // Double-buffered cold-bank sweep (bank 0 <-> bank 1) interleaved with hot slices 1..N-1
        int total_stashed_cold = 0;
        for (uint32_t chunk = 0u; chunk < plan.num_chunks; ++chunk) {
            const uint32_t cur_bank  = chunk & 1u;
            const uint32_t next_bank = (chunk + 1u) & 1u;

            if (!tp2_prefill_ctrl_.finish_chunk_async(bank_h[cur_bank])) {
                poison_nvme_offload();
                if (err_out) *err_out = "PrefillColdBankController::finish_chunk_async failed";
                return false;
            }
            if (chunk + 1u < plan.num_chunks) {
                if (chunk >= 1u) {
                    if (!check_cuda(cudaEventSynchronize(tp2_pf_bank_ev_[next_bank]),
                                    "tp2 pf wait next_bank ev", err_out)) {
                        return false;
                    }
                }
                if (!tp2_prefill_ctrl_.start_chunk_async(plan, chunk + 1u, next_bank, bank_h[next_bank])) {
                    poison_nvme_offload();
                    if (err_out) *err_out = "PrefillColdBankController::start_chunk_async(next) failed";
                    return false;
                }
            }

            int32_t* const h_b_map = h_tp2_pf_ei_map_ + static_cast<size_t>(cur_bank) * kNumRoutedExperts;
            const uint8_t** const h_b_ptrs = h_tp2_pf_slot_ptrs_ + static_cast<size_t>(cur_bank) * kNumRoutedExperts;
            std::memset(h_b_ptrs, 0, static_cast<size_t>(kNumRoutedExperts) * sizeof(const uint8_t*));
            int32_t n_sub = 0;
            for (uint16_t e : bank_h[cur_bank].eids) {
                if (e < kNumRoutedExperts && eid_to_ei[e] >= 0) {
                    const uint8_t* ptr = tp2_prefill_ctrl_.bank_expert_ptr(cur_bank, e);
                    if (!ptr) {
                        poison_nvme_offload();
                        if (err_out) *err_out = "PrefillColdBankController returned null bank expert ptr";
                        return false;
                    }
                    h_b_ptrs[e] = ptr;
                    h_b_map[n_sub++] = eid_to_ei[e];
                }
            }
            if (n_sub > 0) {
                h_tp2_pf_num_sub_[cur_bank] = n_sub;
                int32_t* const d_b_map = d_tp2_pf_ei_map_ + static_cast<size_t>(cur_bank) * kNumRoutedExperts;
                int32_t* const d_b_num = d_tp2_pf_num_sub_ + cur_bank;
                const uint8_t** const d_b_ptrs = d_tp2_pf_slot_ptrs_ + static_cast<size_t>(cur_bank) * kNumRoutedExperts;
                uint32_t* const d_b_ctrs = d_tp2_work_ctrs_ + 4u * (1u + cur_bank);
                if (!check_cuda(cudaMemsetAsync(d_b_ctrs, 0, 4u * sizeof(uint32_t), stream_),
                                "tp2 pf cold work_ctrs", err_out) ||
                    !check_cuda(cudaMemcpyAsync(d_b_map, h_b_map, static_cast<size_t>(n_sub) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, stream_), "tp2 pf cold ei_map", err_out) ||
                    !check_cuda(cudaMemcpyAsync(d_b_num, &h_tp2_pf_num_sub_[cur_bank], sizeof(int32_t),
                                                cudaMemcpyHostToDevice, stream_), "tp2 pf cold num", err_out) ||
                    !check_cuda(cudaMemcpyAsync(d_b_ptrs, h_b_ptrs,
                                                static_cast<size_t>(kNumRoutedExperts) * sizeof(const uint8_t*),
                                                cudaMemcpyHostToDevice, stream_), "tp2 pf cold slot_ptrs", err_out)) {
                    return false;
                }
                if (!multi_tile) {
                    if (!check_cuda(ds41::tp2_split_moe::launch_tp2_decode_phase_a_hot_slots(
                            win_act_fp8, win_act_sc, d_expert_rows_, d_pair_rw_, d_pair_slot_,
                            d_expert_offs_, d_active_exp_, d_b_map, d_b_num,
                            d_b_ptrs, d_moe_act_fp8_, d_moe_act_sc_, pf_partials,
                            d_b_ctrs, sub_m, H, I_rank, sm_count_, stream_,
                            /*dev_ptr_table=*/true, /*is_cold=*/true, tp2_gpu_fault_dev_),
                            "tp2 pf cold compute", err_out)) {
                        return false;
                    }
                } else {
                    if (total_stashed_cold + n_sub > tile_plan.max_stashed_cold) {
                        poison_nvme_offload();
                        if (err_out) *err_out = "1-sweep cold W2 stash capacity exceeded";
                        return false;
                    }
                    if (!check_cuda(ds41::tp2_split_moe::launch_tp2_prefill_w1w3_slots(
                            win_act_fp8, win_act_sc, d_expert_rows_, d_pair_rw_,
                            d_expert_offs_, d_active_exp_, d_b_map, d_b_num,
                            d_b_ptrs, d_moe_act_fp8_, d_moe_act_sc_,
                            d_b_ctrs + 0, sub_m, H, I_rank, sm_count_, stream_,
                            /*dev_ptr_table=*/true, /*is_cold=*/true, tp2_gpu_fault_dev_),
                            "tp2 pf cold w1w3", err_out) ||
                        !check_cuda(ds41::tp2_split_moe::launch_tp2_prefill_w2_tile_slots(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            d_expert_offs_, d_active_exp_, d_b_map, d_b_num,
                            d_b_ptrs, pf_partials, d_b_ctrs + 1,
                            sub_m, n_tile, I_rank, sm_count_, stream_,
                            /*dev_ptr_table=*/true, /*is_cold=*/true, tp2_gpu_fault_dev_,
                            /*col0=*/0, /*w2_col_base=*/0,
                            offload_spec.off_w2, offload_spec.off_s2),
                            "tp2 pf cold w2 tile0", err_out) ||
                        !check_cuda(ds41::tp2_split_moe::launch_tp2_stash_cold_w2_tail(
                            d_active_exp_, d_b_map, n_sub, d_b_ptrs,
                            pf_stash_base, total_stashed_cold, tile_plan.max_stashed_cold,
                            tile_plan.stash_src_off, tile_plan.stash_copy_bytes, tile_plan.stash_slot_stride,
                            d_tp2_cold_active_ptrs_, d_tp2_cold_ei_map_,
                            sm_count_, stream_, tp2_gpu_fault_dev_),
                            "tp2 pf stash cold w2 tail", err_out)) {
                        return false;
                    }
                    total_stashed_cold += n_sub;
                }
            }
            // Record cur_bank completion event IMMEDIATELY after cold compute (+ stash copy,
            // BEFORE hot slice chunk+1) so NVMe never overwrites live bank weights and can
            // recycle cur_bank while GPU computes hot slice chunk+1!
            if (!check_cuda(cudaEventRecord(tp2_pf_bank_ev_[cur_bank], stream_),
                            "tp2 pf record bank_ev", err_out)) {
                return false;
            }
            if (chunk + 1u < num_hot_slices) {
                if (!launch_hot_slice(chunk + 1u)) return false;
            }
        }

        // Canonical ascending-slot FP32 combine for Tile 0 (`col0 = 0`, width `n_tile`)
        const float* const win_sh_ptr = (pf_sh_base != nullptr) ? (pf_sh_base + static_cast<size_t>(m0) * H) : nullptr;
        float* const win_out_ptr      = d_moe_out + static_cast<size_t>(m0) * H;
        if (!check_cuda(ds41::tp2_split_moe::launch_tp2_canonical_combine_f32(
                win_sh_ptr, pf_partials, win_out_ptr,
                sub_m, n_tile, stream_, /*discard_partials_l2=*/true, tp2_gpu_fault_dev_,
                /*out_stride=*/H, /*col0=*/0, nullptr, d_tp2_combine_),
                "tp2 pf canonical_combine_f32 tile0", err_out)) {
            return false;
        }

        // Tiles 1 .. T-1: W2-only from resident hot slots + arena-stashed cold W2-tail/S2
        // (reusing live `d_moe_act_fp8_` / `d_moe_act_sc_` from Tile 0 -> ZERO extra NVMe I/O!).
        for (int tile = 1; tile < tile_plan.num_tiles; ++tile) {
            const int col0 = tile * n_tile;
            if (!check_cuda(cudaMemsetAsync(d_tp2_work_ctrs_, 0, 4u * sizeof(uint32_t), stream_),
                            "tp2 pf tileN work_ctrs", err_out)) {
                return false;
            }
            if (n_hot > 0) {
                if (!check_cuda(ds41::tp2_split_moe::launch_tp2_prefill_w2_tile_slots(
                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                        d_expert_offs_, d_active_exp_, d_tp2_hot_ei_map_, /*d_num_subset=*/nullptr,
                        d_tp2_hot_active_ptrs_, pf_partials, d_tp2_work_ctrs_ + 0,
                        sub_m, n_tile, I_rank, sm_count_, stream_,
                        /*dev_ptr_table=*/true, /*is_cold=*/false, tp2_gpu_fault_dev_,
                        /*col0=*/col0, /*w2_col_base=*/0,
                        offload_spec.off_w2, offload_spec.off_s2,
                        /*fixed_num_subset=*/n_hot),
                        "tp2 pf hot w2 tileN", err_out)) {
                    return false;
                }
            }
            if (total_stashed_cold > 0) {
                if (!check_cuda(ds41::tp2_split_moe::launch_tp2_prefill_w2_tile_slots(
                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                        d_expert_offs_, d_active_exp_, d_tp2_cold_ei_map_, /*d_num_subset=*/nullptr,
                        d_tp2_cold_active_ptrs_, pf_partials, d_tp2_work_ctrs_ + 1,
                        sub_m, n_tile, I_rank, sm_count_, stream_,
                        /*dev_ptr_table=*/true, /*is_cold=*/true, tp2_gpu_fault_dev_,
                        /*col0=*/col0, /*w2_col_base=*/n_tile,
                        /*w2_slot_off=*/0u, /*s2_slot_off=*/tile_plan.stash_s2_off,
                        /*fixed_num_subset=*/total_stashed_cold),
                        "tp2 pf cold stash w2 tileN", err_out)) {
                    return false;
                }
            }
            if (!check_cuda(ds41::tp2_split_moe::launch_tp2_canonical_combine_f32(
                    win_sh_ptr, pf_partials, win_out_ptr,
                    sub_m, n_tile, stream_, /*discard_partials_l2=*/true, tp2_gpu_fault_dev_,
                    /*out_stride=*/H, /*col0=*/col0, nullptr, d_tp2_combine_),
                    "tp2 pf canonical_combine_f32 tileN", err_out)) {
                return false;
            }
        }

        // Stage B W4 (MiaAI-Lab 0030/0038/0110): discard dead window SwiGLU scratch in L2 AFTER
        // all W2 tiles have finished reading `d_moe_act_fp8_` / `d_moe_act_sc_` (sm_120+).
        const size_t pf_dead_act_bytes = static_cast<size_t>(sub_m) * kTopK * static_cast<size_t>(I_rank);
        const size_t pf_dead_sc_bytes  = static_cast<size_t>(sub_m) * kTopK * static_cast<size_t>(I_rank / 32);
        if (!check_cuda(ds41::ptx_l2::launch_discard_dead_scratch_l2(d_moe_act_fp8_, pf_dead_act_bytes, stream_),
                        "tp2 pf discard dead moe_act_fp8 L2", err_out) ||
            !check_cuda(ds41::ptx_l2::launch_discard_dead_scratch_l2(d_moe_act_sc_, pf_dead_sc_bytes, stream_),
                        "tp2 pf discard dead moe_act_sc L2", err_out)) {
            return false;
        }
    }

    return check_cuda(cudaGetLastError(), "run_nvme_offload_moe_routed prefill", err_out);
}

bool Ds41Tp4Runtime::run_moe_sublayer(
    int layer_id,
    int M,
    const __nv_bfloat16* d_x_in,
    float* d_moe_out,
    std::string* err_out,
    bool x_act_fp8_ready,
    bool sp_active,
    bool force_prefill_kernels,
    bool skip_allreduce,
    bool sp_cyclic4,
    int c4_trim_off,
    bool* wormhole_armed_out,
    bool* wormhole_high_m_out,
    bool direct_moe_ag_ready,
    __nv_bfloat16* sp_sub_out_bf16_dst,
    const std::function<bool(cudaStream_t)>* ar_overlap_fn,
    bool* direct_mr_armed_out,
    bool* direct_mr_use_rsag_out,
    bool* wormhole_2wave_armed_out,
    int activation_row, bool short_prompt_lpt, bool router_ready,
    ds41::ced_tail::Rows tail_rows
) {
    if (wormhole_armed_out) *wormhole_armed_out = false;
    if (wormhole_high_m_out) *wormhole_high_m_out = false;
    if (direct_mr_armed_out) *direct_mr_armed_out = false;
    if (direct_mr_use_rsag_out) *direct_mr_use_rsag_out = false;
    if (wormhole_2wave_armed_out) *wormhole_2wave_armed_out = false;
    __nv_bfloat16* const sp_bf16_dst =
        (sp_sub_out_bf16_dst != nullptr) ? sp_sub_out_bf16_dst : d_sub_out_bf16_;
    // A part of a shared prefill pass waits for its experts with the shared expert in its own d_moe_out.
    struct SharedOutScope {
        float*& ptr;
        float*  own;
        void restore() noexcept { ptr = own; }
        ~SharedOutScope() { restore(); }
    } shared_out_scope{d_shared_out_, d_shared_out_};
    if (share_part_ != nullptr && !nvme_offload_takes_decode_split(M, sp_active, force_prefill_kernels)) {
        d_shared_out_ = d_moe_out;
    }
    const LayerWeights& lw = weights_->layer(layer_id);
    const int H = kHiddenSize;
    // Local views only. Both streams consume the same row as the BF16 router.
    auto* d_act_fp8_ = this->d_act_fp8_ + static_cast<size_t>(activation_row) * H;
    auto* d_act_scale_ = this->d_act_scale_ + static_cast<size_t>(activation_row) * (H / 32);
    // Moves M and every pointer to the rows past the first `n` rows, or back with -n (DS41_CED_TAIL_ROWS).
    int dead_rows = 0;
    auto skip_rows = [&](int n) {
        const std::ptrdiff_t rows = n;
        M -= n;
        dead_rows += n;
        d_act_fp8_ += rows * H;
        d_act_scale_ += rows * (H / 32);
        d_moe_out += rows * H;
    };
    const int R = weights_->rank();
    const int I_rank = lw.experts.inter_per_rank;
    const int I_shared = lw.shared_w1.rows;
    // Capture the CSR producer and every consumer with the same layer address.
    // No per-layer copy, reset, kernel argument or stream synchronization.
    int32_t* const num_active = profile_experts_ && !sp_active && !force_prefill_kernels &&
        M <= kDecodeGraphMaxM && layer_id >= 0 && layer_id < kNumLayers
        ? reinterpret_cast<int32_t*>(d_tetris_eids_ + ds41::moe_tetris::kTetrisBufElems) + layer_id
        : d_num_active_;
    const int M_sp_stride = sp_active ? sp_stride(M) : M;
    const int M_pad       = sp_active ? sp_pad(M) : M;
    const int M_sp        = sp_active
        ? (sp_cyclic4 ? ds41::cyclic4_ced::c4_count(c4_trim_off, c4_trim_off + M, R, sp_ranks())
                      : std::max(0, std::min(M_sp_stride, M - R * M_sp_stride)))
        : M;
    const size_t sp_ro    = (sp_active && !sp_cyclic4)
        ? (static_cast<size_t>(R) * static_cast<size_t>(M_sp_stride))
        : 0u;
    auto finish_sp_moe_rs = [&]() -> bool {
        if (sp_cyclic4) {
            const unsigned int pb = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(M_pad) * static_cast<size_t>(H >> 2) + 255u) / 256u));
            ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                ds41::cyclic4_ced::rt_cyclic4_pack_f32_rows_kernel<decltype(w)::value><<<pb, 256, 0, stream_>>>(
                    d_moe_out, d_shared_out_, c4_trim_off, M, M_sp_stride, H);
            });
            if (!check_cuda(cudaGetLastError(), "finish_sp_moe_rs cyclic4 pack launch", err_out)) {
                return false;
            }
            return run_sp_reducescatter_f32_to_bf16(
                d_shared_out_, sp_bf16_dst, static_cast<size_t>(M_pad) * H, stream_, err_out);
        }
        return run_sp_block_moe_reducescatter(d_moe_out, sp_bf16_dst, M, err_out);
    };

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

    const bool run_shared = (!lw.shared_replicated) || (weights_->rank() == 0);
    const bool tc_dec     = env_tc_decode_gemv();
    // DS41_FORCE_PREFILL_FAST: the prefill class keeps its shared expert and router kernels, and takes
    // the decode schedule around them. The routed P13C, LPT and Wormhole kernels give the same bits.
    const bool prefill_fast = ds41::force_prefill_fast::moe_on(
        ds41::force_prefill_fast::mask(), force_prefill_kernels, sp_active);
    const bool decode_schedule = !force_prefill_kernels || prefill_fast;
    // DS41_DECODE_M192_FAST: decode passes of 129..192 rows keep the kernels and the schedule of 128.
    namespace m192 = ds41::m192_fast;
    const int  sh_max_m   = m192::max_m(m192_on(m192::kSharedSide, M, force_prefill_kernels, sp_active));
    const bool router192  = m192_on(m192::kRouter, M, force_prefill_kernels, sp_active);
    const bool wide_sh    = decode_schedule && (M <= sh_max_m) && run_shared && wide_sh_enabled_ && (s_aux_ != nullptr);
    const bool can_fuse_sh_dec_outer =
        (M >= 1 && M <= sh_max_m) && tc_dec && ((I_shared & 31) == 0) && ((H & 31) == 0) &&
        ((ds41::dense_one::bits(lw.shared_w1.weight) & 15u) == 0u) &&
        ((ds41::dense_one::bits(lw.shared_w3.weight) & 15u) == 0u);
    const bool p12_sh_w2_outer =
        can_fuse_sh_dec_outer && env_decode_fused() && (!force_prefill_kernels) &&
        ((H & 15) == 0) && (lw.shared_w2.cols == I_shared) &&
        ((ds41::dense_one::bits(lw.shared_w2.weight) & 15u) == 0u);
    // Decide P24B before scheduling the shared producer. A disabled Direct-MR
    // path, incompatible band width or MAX_M cap must retain the P13C cutoff.
    const bool use_w2_opt = (M >= 129) && env_prefill_opt_enabled();
    const bool use_w2_p13e = use_w2_opt && env_prefill_w2_p13e();
    const bool sp_w2_overlap_env = sp_active && []() noexcept -> bool {
        const char* e = std::getenv("DS41_SP_W2_OVERLAP");
        if (!e || e[0] == '\0') return true;
        return std::atoi(e) != 0;
    }();
    // Both Block-SP and Cyclic-4 SP use the same slot-5 TX plan.
    const bool can_sp_w2_direct_mr =
        sp_active && sp_w2_overlap_env && comm_.sp_w2_overlap_enabled &&
        (comm_stream_ != nullptr) && use_w2_p13e &&
        ds41::prefill_p16b::env_w2_direct_mr_tx() &&
        comm_.w2_direct_mr_enabled && comm_.w2_direct_mr_ring_ds != nullptr &&
        static_cast<bool>(comm_.w2_direct_mr_reserve_tx) &&
        static_cast<bool>(comm_.w2_direct_mr_signal_tx) &&
        static_cast<bool>(comm_.w2_direct_mr_wait_reduce) &&
        d_moe_out_band_ != nullptr;
    const auto direct_mr_plan =
        can_sp_w2_direct_mr
            ? ds41::prefill_p16b::plan_w2_direct_mr_bands(
                  M, H, comm_.w2_direct_mr_max_q_bytes, 0, 0,
                  ds41::prefill_p16b::env_w2_direct_mr_bands(),
                  sp_cyclic4 ? c4_trim_off : -1, sp_ranks())
            : ds41::prefill_p16b::W2DirectMrBandPlan{};
    // DS41_TP2_PREFILL_ONE_W2: the wave sweep of the offload runs W1/W3, then the band loop below makes one W2 pass over
    // all experts of the layer. Every term is the same on both ranks: the two paths use the ring in different ways.
    const bool one_w2 = sp_active && !sp_cyclic4 && direct_mr_plan.valid && share_part_ == nullptr &&
                        tp1_lm_frame_ == nullptr && tp2_one_w2_for(M);
    struct OneW2Guard { // the slots that W2 holds, and the peer, which waits for our bands
        Ds41Tp4Runtime* rt;
        ~OneW2Guard() {
            if (!rt) return;
            rt->poison_nvme_offload();
            (void)rt->drain_tp2_pf_prestream();
        }
    } one_w2_guard{one_w2 ? this : nullptr};
    const bool block_experts = (short_prefill_ & cyclic4_ced::kBlockExperts) &&
        sp_active && !sp_cyclic4 && M >= ds41::prefix_resume::kSpMinRows && !env_prefill_w2_l2pin();
    const bool use_ced_w2_p24b =
        direct_mr_plan.valid && (block_experts || (sp_cyclic4 && direct_mr_plan.c4_trim_off >= 0)) &&
        ds41::ced_w2_p24b::should_use_ced_w2_direct_mr_p24b(
            M, H, I_rank, direct_mr_plan.band_cols, cfg_.max_batch_tokens,
            ds41::ced_w2_p24b::env_ced_w2_p24b(),
            ds41::ced_w2_p24b::env_ced_w2_p24b_min_m(),
            ds41::ced_w2_p24b::env_ced_w2_p24b_max_m());
    int p13c_max_m = ds41::cyclic4_ced::env_prefill_moe_p13c_max_m(sp_ranks());
    if (use_ced_w2_p24b) {
        p13c_max_m = 0;
    } else if (sp_cyclic4 && !ds41::ced_w2_p24b::env_ced_w2_p24b() &&
        ds41::ced_w2_p18b::env_ced_w2_stream_p18b() && env_prefill_opt_enabled() &&
        ds41::prefill_p16b::env_w2_direct_mr_tx() && comm_.w2_direct_mr_enabled &&
        (I_rank == 576) && ((H & 255) == 0) && (d_moe_sparse_ei_ != nullptr) && (d_shared_out_ != nullptr)) {
        const int p18b_min_m = ds41::ced_w2_p18b::env_ced_w2_stream_min_m();
        if (p18b_min_m > 1 && p13c_max_m >= p18b_min_m) {
            p13c_max_m = p18b_min_m - 1;
        }
    }
    // The width rules are in ds41_moe_w2_geom.hpp. 768 (world_size 3) has the one-wave LPT and C1 kernels, the
    // tiled P24D and P24A where tiled_pass() allows them, and p13c at every other M. The wormhole and the
    // other prefill band kernels are built for 576.
    const bool tiled_768 = ds41::moe_w2::tiled_pass(
        I_rank, H, M, p13c_max_m, direct_mr_plan.valid, tile_moe_ready_);
    const bool use_p13c_decode_moe_pre =
        ds41::moe_w2::p13c_pass(I_rank, H, (M >= 1 && M <= p13c_max_m) && tc_dec && env_decode_moe_opt(), tiled_768);
    const bool lpt_width_ok = ds41::moe_w2::lpt_width(I_rank);
    // Persistent LPT-Sorted Hybrid MoE Decode (`DS41_DECODE_MOE_LPT=1`, M = 4..96) +
    // Wave-Major LPT-1K + 2-Wave Wormhole (`2560+2560` M=9..32, optional `4096+1024` M=6..8)!
    const bool profile_separately = ds41::decode_moe_lpt::profile_lpt_separately(
        op_prof_ != nullptr, weights_->world_size());
    const bool extend_lpt = lpt_width_ok && short_prompt_lpt && ds41::decode_moe_lpt::extend_prompt_lpt(
        short_prompt_lpt, M, I_rank, ds41::decode_moe_lpt::decode_moe_lpt_env_mode(), profile_separately);
    const bool lpt_shape_ok =
        ds41::moe_w2::lpt_pass(I_rank, H, use_p13c_decode_moe_pre, decode_schedule, sp_active) &&
        (d_moe_lpt_state_ != nullptr);
    // DS41_C1_RDMA_STRIPE takes 4..8 rows, together with RedAsync only (init checks that). With a
    // replicated shared expert just one rank could split W1W3 from W2, so all ranks stay on one wave.
    // Every term here must be the same on all ranks: it picks the wire protocol.
    const bool stripe_rows = ds41::wormhole::c1_rdma_stripe_rows(M, ds41::wormhole::c1_rdma_stripe_env());
    const int lpt_wh_w0_cols = (stripe_rows && (!c1_moe_pdl_redasync_ || lw.shared_replicated))
        ? 0 : ds41::decode_moe_lpt::lpt_wormhole_w0_cols(M);
    const bool two_wave_ready =
        (lpt_wh_w0_cols > 0) && (H == ds41::comm::kRingWormholeHiddenSize) &&
        tp_policy_.wormhole && ds41::moe_w2::wormhole_width(I_rank) &&
        comm_.lpt_wormhole_2wave_enabled &&
        comm_.wormhole_high_m_rsag_enabled &&
        (comm_.direct_mr_ring_ctrl_dev != nullptr) &&
        (comm_.direct_mr_ring_dev_state != nullptr) &&
        static_cast<bool>(comm_.wormhole_2wave_finish_allreduce_f32) &&
        (!skip_allreduce || static_cast<bool>(comm_.wormhole_2wave_finish_fused_mhc_epilogue)) &&
        (d_wormhole_wave_sync_ != nullptr) &&
        (static_cast<size_t>(M) * ds41::comm::kRingWormholeHiddenSize <= comm_.graph_max_allreduce_elems);
    // DS41_DECODE_M64_FAST bit 8: 33..64 decode rows take LPT too, but only with two waves. Without
    // them, for extended prompts and for the prefill class, the path is the one of the bit being off.
    // Width 768 never has two waves. There one Direct-MR wave is enough.
    const bool one_wave_rows64 = ds41::moe_w2::one_wave_only(I_rank) && comm_.decode_direct_mr_enabled &&
        ds41::decode_moe_lpt::decode_direct_mr_enabled();
    const bool lpt_rows64 = lpt_shape_ok && (two_wave_ready || one_wave_rows64) && !extend_lpt && !force_prefill_kernels &&
        ds41::m32_fast::moe_two_wave64_on(ds41::m32_fast::mask(), M) &&
        ds41::decode_moe_lpt::decode_moe_lpt_env_default();
    const bool use_decode_moe_lpt_pre =
        lpt_shape_ok && (extend_lpt || lpt_rows64 || ds41::decode_moe_lpt::decode_moe_lpt_enabled(M));
    const ds41::decode_moe_lpt::LptDispatch lpt_dispatch{
        M, use_decode_moe_lpt_pre, extend_lpt, lw.shared_replicated, profile_separately, lpt_rows64};
    const bool use_lpt_wormhole_2w = two_wave_ready && lpt_dispatch.allow_two_wave(lpt_wh_w0_cols);
    // Native 4-wave cut-through Wormhole RoCE for decode MoE W2 (M = 1..192, 0-ULP, CUDA-Graph safe!).
    // Yields to Wave-Major LPT-1K + 2-Wave Wormhole when `use_lpt_wormhole_2w` is active!
    const bool wh_w2_high_m = (M > ds41::comm::kRingWormholeLowMMaxM);
    static const bool ttft_lpt_pair = ds41::c1::opt_in(std::getenv("DS41_TTFT_LPT_PAIR"));
    const bool use_wormhole_w2 =
        !p36a::prefer_prompt_lpt_pair(extend_lpt, use_decode_moe_lpt_pre, ttft_lpt_pair) &&
        (!use_lpt_wormhole_2w) &&
        decode_schedule && (!sp_active) &&
        use_p13c_decode_moe_pre && ds41::moe_w2::wormhole_width(I_rank) && (H == ds41::comm::kRingWormholeHiddenSize) &&
        tp_policy_.wormhole &&
        comm_.wormhole_roce_enabled &&
        (comm_.wormhole_ring_ctrl_dev != nullptr) &&
        (comm_.wormhole_ring_dev_state != nullptr) &&
        static_cast<bool>(comm_.wormhole_begin_op) &&
        static_cast<bool>(comm_.wormhole_finish_allreduce_f32) &&
        (!skip_allreduce || static_cast<bool>(comm_.wormhole_finish_fused_mhc_epilogue)) &&
        (d_wormhole_wave_sync_ != nullptr) &&
        (M >= 1) &&
        (static_cast<size_t>(M) * ds41::comm::kRingWormholeHiddenSize <= comm_.graph_max_allreduce_elems) &&
        ((!wh_w2_high_m && env_wormhole_low_m()) ||
         (wh_w2_high_m && comm_.wormhole_high_m_rsag_enabled && M <= ds41::kMaxVerifyRows));
    // Four-wave Wormhole retains its native W2. Only the W1W3 producer changes there.
    const auto c1_opts = ds41::c1::options();
    // P13C normally owns M=1..3. Honor explicit LPT disable, mode and split
    // overrides when running C1 kernels on short tails (Direct-MR 1-Wave enabled).
    const bool c1_short = M < ds41::decode_moe_lpt::kLptMinM && c1_opts.any() &&
        use_p13c_decode_moe_pre && lpt_width_ok && !force_prefill_kernels && !sp_active && d_moe_lpt_state_ &&
        ds41::decode_moe_lpt::decode_moe_lpt_env_default() &&
        ds41::c1::supports(M, H, I_rank, wide_sh && ds41::decode_moe_lpt::lpt_split_shared_overlap_enabled(),
                           ds41::decode_moe_lpt::select_decode_moe_lpt_width_mode(M, I_rank), 0);
    const bool use_lpt_pair = lpt_dispatch.use_pair(c1_short, use_wormhole_w2);
    // DS41_TP3_MOE_2WAVE_AR: the lock-free LPT pair of width 768 sends its output in two waves over the triangle.
    // It picks the wire protocol, so every term is the same on all ranks.
    const bool use_mesh3_2wave = tp3_moe_2wave_ && ds41::tp3_moe_2wave::rows_ok(M) && use_lpt_pair && !use_lpt_wormhole_2w &&
        I_rank == ds41::moe_w2::kTp3InterPerRank && H == ds41::tp3_moe_2wave::kHidden &&
        lpt_dispatch.allow_two_wave(ds41::tp3_moe_2wave::kW0Cols) &&
        (!skip_allreduce || static_cast<bool>(comm_.wormhole_2wave_finish_fused_mhc_epilogue));

    // Helper: Launch Shared W2 only (reused by both launch_shared_expert_on and RIDES co-schedule)
    auto launch_shared_w2_only_on = [&](cudaStream_t sh_stream) {
        const bool p12_sh_w2_ok = p12_sh_w2_outer;
        if (p12_sh_w2_ok && !sp_active && z2b_bridge_ &&
            z2b_bridge_->try_launch_shared_w2(
                layer_id, d_shared_act_fp8_, d_shared_act_sc_, d_shared_out_,
                M, H, I_shared, sh_stream, {},
                ds41::decode_fused::decode_pdl_enabled(M),
                ds41::decode_fused::decode_tide_enabled())) {
            // Z2B writes the same shared output and joins through ev_shared_done_.
            return cudaGetLastError();
        }
        DenseRaw raw(*this, layer_id, ds41::dense_one::kShared, M);
        if (const cudaError_t st = raw.need(sh_stream); st != cudaSuccess) return st;
        if (p12_sh_w2_ok) {
            return ds41::decode_fused::launch_shared_w2_p12(
                d_shared_act_fp8_, d_shared_act_sc_,
                lw.shared_w2.weight, lw.shared_w2.scale,
                d_shared_out_, M, H, I_shared, 0, lw.shared_w2.cols, sh_stream);
        } else {
            return launch_linear_fp8_prequant(d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, d_shared_out_, false,
                                              M, H, I_shared, 0, 0, sh_stream,
                                              1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels);
        }
    };

    // Up to how many rows the shared expert takes the P12 W1/W3 kernel when it runs alone.
    int sh_p12_max_m = ds41::decode_fused::kSharedW1W3P12MaxM;

    // The prefill W1/W3 kernel of the shared expert. A row does not depend on the others, so a chunk may go in parts.
    const bool p13d_sh_ok =
        (M > 128 || force_prefill_kernels) && env_prefill_attn_opt() &&
        (env_batch_invariant_exact() == 0 || M > 1024 || force_prefill_kernels) &&
        (((reinterpret_cast<uintptr_t>(d_act_scale_) | reinterpret_cast<uintptr_t>(lw.shared_w1.scale) |
           reinterpret_cast<uintptr_t>(lw.shared_w3.scale)) & 1u) == 0u);
    const bool prefill_sh_shape_ok =
        (I_shared & 63) == 0 && (H & 63) == 0 &&
        ((ds41::dense_one::bits(lw.shared_w1.weight) & 15u) == 0u) &&
        ((ds41::dense_one::bits(lw.shared_w3.weight) & 15u) == 0u);
    auto launch_shared_w1w3_rows = [&](int first, int rows, cudaStream_t sh_stream) {
        return ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
            d_act_fp8_ + static_cast<size_t>(first) * H, d_act_scale_ + static_cast<size_t>(first) * (H / 32),
            lw.shared_w1.weight, lw.shared_w1.scale,
            lw.shared_w3.weight, lw.shared_w3.scale,
            d_shared_act_fp8_ + static_cast<size_t>(first) * I_shared,
            d_shared_act_sc_ + static_cast<size_t>(first) * (I_shared / 32), rows, I_shared, H, sh_stream,
            /*allow_tma=*/true, 0, 0, d_sh_pair_buf_, d_sh_pair_ctr_);
    };
    // The rows whose W1/W3 already ran behind the all-gather.
    int sh_ready_first = 0, sh_ready_rows = 0;

    // Helper: Launch Shared Expert on any stream using zero-alias scratch (never clobbers d_act_fp8_!)
    auto launch_shared_expert_on = [&](cudaStream_t sh_stream) -> cudaError_t {
        cudaError_t serr = cudaSuccess;
        // The prefill class takes the prefill W1/W3 kernel at every row count. A single prompt is
        // trimmed to <= 128 rows in the last two layers and a batch is not, so a row-count switch
        // here would give the same row other bits alone than in a batch.
        const bool can_fuse_sh_dec = can_fuse_sh_dec_outer && !force_prefill_kernels;
        if (can_fuse_sh_dec) {
            const bool p12_sh_w1w3_ok =
                env_decode_fused() && (!force_prefill_kernels) &&
                (M <= sh_p12_max_m) && ((H % 512) == 0) &&
                (d_sh_p12_scratch_ != nullptr) && (d_sh_p12_ctr_ != nullptr);
            if (p12_sh_w1w3_ok) {
                serr = ds41::decode_fused::launch_shared_w1w3_swiglu_quant_p12(
                    d_act_fp8_, d_act_scale_,
                    lw.shared_w1.weight, lw.shared_w1.scale,
                    lw.shared_w3.weight, lw.shared_w3.scale,
                    d_sh_p12_scratch_, d_sh_p12_ctr_,
                    d_shared_act_fp8_, d_shared_act_sc_, M, I_shared, H, sh_stream);
                if (serr != cudaSuccess) return serr;
            } else if (M <= 16) {
                rt_shared_w1w3_swiglu_quant_decode_kernel<1><<<dim3((I_shared + 31) / 32, 1), 128, 0, sh_stream>>>(
                    d_act_fp8_, d_act_scale_,
                    lw.shared_w1.weight, lw.shared_w1.scale,
                    lw.shared_w3.weight, lw.shared_w3.scale,
                    d_shared_act_fp8_, d_shared_act_sc_, M, I_shared, H);
            } else {
                rt_shared_w1w3_swiglu_quant_decode_kernel<2><<<dim3((I_shared + 31) / 32, (M + 31) / 32), 128, 0, sh_stream>>>(
                    d_act_fp8_, d_act_scale_,
                    lw.shared_w1.weight, lw.shared_w1.scale,
                    lw.shared_w3.weight, lw.shared_w3.scale,
                    d_shared_act_fp8_, d_shared_act_sc_, M, I_shared, H);
            }
            if ((serr = cudaGetLastError()) != cudaSuccess) return serr;
            return launch_shared_w2_only_on(sh_stream);
        } else if (prefill_sh_shape_ok) {
            if (p13d_sh_ok) {
                for (const auto& r : ds41::tp2_wave_lm::rows_outside(M, sh_ready_first, sh_ready_rows)) {
                    if (r.rows > 0) launch_shared_w1w3_rows(r.first, r.rows, sh_stream);
                }
            } else if (M >= 129 && env_prefill_opt_enabled() && ((H & 127) == 0) &&
                       (env_batch_invariant_exact() == 0 || M > 1024 || force_prefill_kernels) &&
                       ((reinterpret_cast<uintptr_t>(d_act_scale_) & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(lw.shared_w1.scale) & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(lw.shared_w3.scale) & 3u) == 0u)) {
                dim3 sgrid((I_shared + 63) / 64, (M + 63) / 64);
                rt_prefill_shared_w1w3_64x64_k128_kernel<<<sgrid, 256, 0, sh_stream>>>(
                    d_act_fp8_, d_act_scale_,
                    lw.shared_w1.weight, lw.shared_w1.scale,
                    lw.shared_w3.weight, lw.shared_w3.scale,
                    d_shared_act_fp8_, d_shared_act_sc_, M, I_shared, H);
            } else {
                dim3 sgrid((I_shared + 63) / 64, (M + 127) / 128);
                rt_shared_w1w3_swiglu_quant_kernel<<<sgrid, 256, 0, sh_stream>>>(
                    d_act_fp8_, d_act_scale_,
                    lw.shared_w1.weight, lw.shared_w1.scale,
                    lw.shared_w3.weight, lw.shared_w3.scale,
                    d_shared_act_fp8_, d_shared_act_sc_, M, I_shared, H);
            }
            if ((serr = cudaGetLastError()) != cudaSuccess) return serr;
            tp2_trace_stage(PfStage::SharedW1W3, layer_id);
            if (dense_one_ && z2b_bridge_ && force_prefill_kernels && !sp_active && M <= ds41::dense_one::kPackedPrefillRows &&
                z2b_bridge_->try_launch_shared_w2(layer_id, d_shared_act_fp8_, d_shared_act_sc_, d_shared_out_, M, H, I_shared, sh_stream,
                                                  {}, /*enable_pdl=*/false, ds41::decode_fused::decode_tide_enabled())) {
                return cudaGetLastError();
            }
            DenseRaw raw(*this, layer_id, ds41::dense_one::kShared, M);
            if ((serr = raw.need(sh_stream)) != cudaSuccess) return serr;
            return launch_linear_fp8_prequant(d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, d_shared_out_, false,
                                              M, H, I_shared, 0, 0, sh_stream,
                                              1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels);
        } else {
            serr = launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.shared_w1, d_shared_gate_, false,
                                              M, I_shared, H, 0, 0, sh_stream);
            if (serr != cudaSuccess) return serr;
            serr = launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.shared_w3, d_shared_up_, false,
                                              M, I_shared, H, 0, 0, sh_stream);
            if (serr != cudaSuccess) return serr;
            const int tot_s = M * I_shared;
            rt_shared_swiglu_clamp_bf16_kernel<<<(tot_s + 255) / 256, 256, 0, sh_stream>>>(
                d_shared_gate_, d_shared_up_, d_shared_act_, tot_s);
            if ((serr = cudaGetLastError()) != cudaSuccess) return serr;
            DenseRaw raw(*this, layer_id, ds41::dense_one::kShared, M);
            if ((serr = raw.need(sh_stream)) != cudaSuccess) return serr;
            return launch_linear_fp8(d_shared_act_, d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, d_shared_out_, false,
                                     M, H, I_shared, 0, 0, sh_stream);
        }
    };

    auto launch_shared_async = [&](bool w2_only) {
        if (!check_cuda(cudaEventRecord(ev_moe_in_ready_, stream_), "record shared input", err_out) ||
            !check_cuda(cudaStreamWaitEvent(s_aux_, ev_moe_in_ready_, 0), "wait shared input", err_out)) return false;
        aux_stream_used_ = true;
        const cudaError_t serr = w2_only ? launch_shared_w2_only_on(s_aux_) : launch_shared_expert_on(s_aux_);
        if (!check_cuda(serr, "launch shared async", err_out)) return false;
        return check_cuda(cudaEventRecord(ev_shared_done_, s_aux_), "record shared W2", err_out);
    };

    // Starts the shared expert on `s_aux_` once per pass. DS41_OFFLOAD_DOORBELL_FIRST calls it late.
    bool shared_due = false;
    auto start_shared = [&]() {
        if (!shared_due) return true;
        shared_due = false;
        return launch_shared_async(false);
    };

    // Never rely on concurrent kernel residency for forward progress. This
    // dependency covers split and fused LPT, P13C and both four-wave Wormhole layouts.
    auto finish_shared = [&]() {
        if (wide_sh) {
            if (!start_shared()) return false;
            return check_cuda(cudaStreamWaitEvent(stream_, ev_shared_done_, 0), "wait shared W2", err_out);
        }
        if (run_shared) {
            return check_cuda(launch_shared_expert_on(stream_), "launch shared expert", err_out);
        }
        return true;
    };

    // v0.7 Native Vision: compute vl_bias_active BEFORE fused shared+router eligibility so
    // neither RIDES nor BINV co-scheduled routers silently bypass `bias_vl`!
    const bool vl_bias_active =
        vis_chunk_active_ && (d_vis_row_mask_ != nullptr) && lw.ffn_gate_bias_vl.valid();
    // DS41_NON_BOS_GUARD: a chunk with a row at position 0 takes the per-row canonical router in a masked
    // layer, as a vision chunk does. That row keeps the bias of the pack, every other row the masked one.
    const bool bos_bias_active =
        bos_chunk_active_ && (d_bos_row_mask_cur_ != nullptr) && lw.ffn_gate_bias_bos.valid();
    const bool alt_bias_active = vl_bias_active || bos_bias_active;

    // RIDES: Co-schedule shared_w1w3 (144C) + router_gemv (96C) = 240 CTAs (5.00x48 SMs!)
    // in ONE PDL grid on stream_ for M = 1..6 (0 register spill: -0.240 ms @ M=1, -0.149 ms @ M=6!),
    // then overlap shared_w2 (Z2B ODD_P) on s_aux_ with MoE W1W3! (M = 7..16 uses s_aux_ + RIDES96C.)
    const bool use_rides_sh_router =
        !alt_bias_active &&
        ds41::decode_fused::decode_rides_enabled() && env_decode_fused() &&
        (env_batch_invariant_exact() == 0) && !sp_active && !force_prefill_kernels &&
        wide_sh && run_shared && can_fuse_sh_dec_outer && (M >= 1 && M <= 6) &&
        ((H % 512) == 0) && (d_sh_p12_scratch_ != nullptr) && (d_sh_p12_ctr_ != nullptr) &&
        (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16) &&
        (((reinterpret_cast<uintptr_t>(d_x_in) |
           reinterpret_cast<uintptr_t>(lw.ffn_gate_weight.data)) & 15u) == 0u);

    // BINV=1 Exact 192-CTA Co-Scheduled Router (48C ascending-K BF16-TC +
    // last-CTA TopK-6/CSR) + Shared W1W3 (144C MXFP8 SwiGLU+Quant) = 4.00x48 SMs
    // in ONE PDL grid on stream_ for M = 1..16 (0-ULP bit-identical to M=1 BINV=1!),
    // then overlap shared_w2 on s_aux_ with router CSR and any standalone W1W3.
    const bool binv_cosched_sh_router_ok =
        !alt_bias_active &&
        ds41::decode_fused::binv_cosched_router_shared_enabled() && env_decode_fused() &&
        env_tc_decode_gemv() && (env_batch_invariant_exact() > 0) &&
        !sp_active && !force_prefill_kernels &&
        wide_sh && run_shared && can_fuse_sh_dec_outer &&
        ds41::decode_fused::compute_binv_cosched_grid(M, I_shared, H).valid &&
        (d_sh_p12_scratch_ != nullptr) && (d_sh_p12_ctr_ != nullptr) &&
        (d_moe_work_ctr_ != nullptr) &&
        (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16) &&
        (((reinterpret_cast<uintptr_t>(d_x_in) |
           reinterpret_cast<uintptr_t>(lw.ffn_gate_weight.data)) & 15u) == 0u);

    // DS41_TP3_ROUTER_RANK2: rank 2 routes for all three ranks. It takes the place of the co-scheduled grid
    // above and of nothing else, so the router bits are the same. The pass has one more exchange than without
    // it, therefore the test uses only what is equal on all ranks. Init checked the rest for every layer. A
    // rank that cannot follow now must stop: on its own path it would leave the others waiting.
    namespace rr = ds41::tp3_rank2;
    const bool use_rank2_router =
        rr::router_pass(tp3_router_rank2_rows_, M, sp_active, force_prefill_kernels, vl_bias_active) &&
        env_tc_decode_gemv() && (env_batch_invariant_exact() > 0);
    if (use_rank2_router && !binv_cosched_sh_router_ok) {
        if (err_out) *err_out = "DS41_TP3_ROUTER_RANK2: layer " + std::to_string(layer_id) + " cannot take the router of rank 2";
        return false;
    }
    // DS41_OFFLOAD_DOORBELL_FIRST: the same split of the grid, on the path that asks the drive for cold experts. The
    // other offload path (cold banks) keeps the grid.
    const bool doorbell_first =
        offload_doorbell_first_ && nvme_offload_active_ && binv_cosched_sh_router_ok && !use_rank2_router &&
        M <= rr::kRouterMaxRows && !ds41::p20bd::env_cert_int8_router() &&
        nvme_offload_takes_decode_split(M, sp_active, force_prefill_kernels);
    const bool use_binv_cosched_sh_router = binv_cosched_sh_router_ok && !use_rank2_router && !doorbell_first;
    // Its shared expert keeps the P12 kernel at 25..32 rows too: 192 CTAs at width 768, one wave on the 48 SMs. This is
    // what bench_tp3_router_shared_gpu compares with the co-scheduled grid and times.
    if (use_rank2_router || doorbell_first) sh_p12_max_m = rr::kRouterMaxRows;

    // 0. WIDE_SH=1 (M <= 96): Launch Shared Expert on side-stream s_aux_ CONCURRENTLY
    //    with Router Gate + Top-K6 + CSR Bucketing (+ standalone routed W1W3) on main stream_!
    //    Uses dedicated d_shared_act_fp8_/sc_ (zero aliasing with d_act_fp8_!) and waits on
    //    ev_shared_done_ before the first kernel that can read d_shared_out_.
    if (wide_sh && !use_rides_sh_router && !use_binv_cosched_sh_router) {
        if (!x_act_fp8_ready) {
            launch_act_quant_mxfp8(d_x_in, d_act_fp8_, d_act_scale_, M, H, stream_);
            x_act_fp8_ready = true;
        }
        shared_due = true;
        if (!doorbell_first && !start_shared()) return false;
    }

    // 1-2. Canonical Top-6 Router + CSR Packer (1-launch fused GEMV+Top6+CSR for M<=7,
    //      fused Top6+CSR for M=8..64 -> eliminates 1-2 kernel launches/layer, 0-ULP bit-exact!)
    // (GB10 silicon receipt):
    //   - p13c decode MoE is 0-ULP bit-exact with A4C4(128) across M=1..640 (0/M*5120 diffs!) and
    //     1.10x-1.26x faster (-0.77..-1.56 ms/L on CED L36..L39 & C8/C16 batched prefills M=128..640).
    //   - For M > 640 (A4/C4 prefill), MT=128 beats MT=64 at every M >= 32 (both skip inactive m_sub
    //     warps/tiles, while MT=128 halves cold MXFP4 weight reads for experts with 65..128 tokens!).
    // Pass 15M #4B: `DS41_PREFILL_MOE_P13C_MAX_M` (default 768) is the last row count of p13c. Longer passes
    // take the tiled kernels.
    prof_start();
    const bool use_p13c_decode_moe =
        ds41::moe_w2::p13c_pass(I_rank, H, (M >= 1 && M <= p13c_max_m) && tc_dec && env_decode_moe_opt(), tiled_768);
    const bool shape_a4_ok       = ((I_rank % 96) == 0) && (I_rank == 576 || tiled_768) && ((H % 256) == 0);
    const bool use_a4_w1w3_dec   = (!use_p13c_decode_moe) && (!force_prefill_kernels) && (M >= 17 && M <= 96) && tc_dec && shape_a4_ok;
    const bool use_a4_c4_prefill = (!use_p13c_decode_moe) && (M >= 17 || force_prefill_kernels) && shape_a4_ok && !use_a4_w1w3_dec;
    const int a4_m_tile = env_prefill_opt_enabled() ? 128 : ((M <= 2048) ? 64 : 128);
    // Expert-Adaptive Hybrid W1W3 (`M in [160, 2560]`, 0-ULP & BINV=1 exact):
    //   GB10 silicon-proven faster than BOTH `p13c<16>` AND `a4_opt<128>`/`p15l<96,192>` across M=160..2560!
    //   sparse experts (`m_cnt <= 16`) -> `p13c<16>` (245 GB/s!), dense experts (`m_cnt > 16`) -> `a4_opt<128>`!
    //   Width 768 has the hybrid with the sized P24D queues only, a4_opt is not tested there.
    const bool hybrid_768 = tiled_768 && ds41::prefill_w1w3_p24d::use_sized_queues(
        M, I_rank, p16a_work_cap_, false, ds41::p37b::ced_sized_w1w3());
    const bool use_p16h_hybrid_a4 =
        use_a4_c4_prefill && env_prefill_moe_hybrid_w1w3() && env_prefill_opt_enabled() && tc_dec && env_decode_moe_opt() &&
        (a4_m_tile == 128) && (M >= 160 && M <= 2560) &&
        (I_rank == 576 || hybrid_768) && ((H & 1023) == 0) && (d_moe_sparse_ei_ != nullptr);
    // Prefill MoE Turbo toggles (strictly 0-ULP; BINV=1 for M<=1024 stays 100% untouched!)
    const bool p15q_moe_ok =
        use_a4_c4_prefill && env_prefill_opt_enabled() &&
        (env_batch_invariant_exact() == 0 || M > 1024 || force_prefill_kernels);
    const bool use_w1w3_m96 =
        (!use_p16h_hybrid_a4) && p15q_moe_ok && env_prefill_w1w3_m96() && (M >= 1024) && ((I_rank % 192) == 0) && ((H % 128) == 0);
    const bool use_w2_zipf =
        (!use_p16h_hybrid_a4) && p15q_moe_ok && env_w2_zipf_interleave() && (M >= 128);
    const bool use_w2_p15l_l2pin =
        p15q_moe_ok && env_prefill_w2_l2pin() && env_prefill_w2_p13e() &&
        (M >= 1024) && (l2_persist_max_bytes_ > 0u) && (l2_policy_max_win_bytes_ > 0u);
    const bool use_discard_l2 =
        p15q_moe_ok && env_prefill_discard_l2() && (M >= 256);
    const int csr_tile_m = use_a4_c4_prefill
        ? (use_w2_zipf ? 0 : (use_w1w3_m96 ? 96 : a4_m_tile))
        : 0;

    const bool can_rides_router =
        !alt_bias_active &&
        ds41::decode_fused::decode_rides_enabled() && env_decode_fused() &&
        (env_batch_invariant_exact() == 0) &&
        (!sp_active) && (!force_prefill_kernels) && (M >= 1 && M <= 16) && (csr_tile_m == 0) &&
        (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16) && ((H & 31) == 0) &&
        ((reinterpret_cast<uintptr_t>(lw.ffn_gate_weight.data) & 15u) == 0u);
    const bool can_fuse_router_all =
        !alt_bias_active &&
        (env_batch_invariant_exact() == 0) &&
        (!sp_active) && (!force_prefill_kernels) && (M >= 1 && M <= 8) && (csr_tile_m == 0) &&
        (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16) && ((H & 31) == 0) &&
        ((reinterpret_cast<uintptr_t>(lw.ffn_gate_weight.data) & 15u) == 0u);
    const bool cert_router_eligible =
        !alt_bias_active &&
        ds41::p20bd::env_cert_int8_router() &&
        !sp_active && !force_prefill_kernels && (csr_tile_m == 0) &&
        (M >= 1 && M <= ds41::p20bd::env_cert_int8_router_max_m()) &&
        env_decode_fused() && env_tc_decode_gemv() &&
        lw.cert_router.valid() &&
        (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16) &&
        ((H % 512) == 0) &&
        (((reinterpret_cast<uintptr_t>(d_x_in) |
           reinterpret_cast<uintptr_t>(lw.ffn_gate_weight.data) |
           reinterpret_cast<uintptr_t>(lw.cert_router.w_int8)) & 15u) == 0u) &&
        (d_cert_router_surv_mask_ != nullptr) &&
        (d_cert_router_cand_eids_ != nullptr) &&
        (d_cert_router_cand_cnt_ != nullptr) &&
        (d_cert_router_arrive_ != nullptr);
    const bool use_p20d_cosched_sh_router =
        cert_router_eligible &&
        (M <= ds41::p20bd::env_cert_int8_router_cosched_max_m()) &&
        (use_binv_cosched_sh_router ||
         (use_rides_sh_router &&
          ds41::decode_fused::compute_binv_cosched_grid(M, I_shared, H).valid &&
          (d_moe_work_ctr_ != nullptr)));

    // Packed and split gathers advance the same ring sequence read by the
    // first W2 reservation. Ping-pong gathers already run on comm_stream_.
    auto order_w2_after_moe_ag = [&]() {
        if (!comm_.w2_direct_mr_enabled || !comm_stream_) return true;
        return check_cuda(cudaEventRecord(sp_moe_ag_done_ev_, stream_), "record MoE AllGather", err_out) &&
               check_cuda(cudaStreamWaitEvent(comm_stream_, sp_moe_ag_done_ev_, 0), "W2 wait MoE AllGather", err_out);
    };
    uint16_t* tap = nullptr;
    if (moe_tetris_capture_enabled_ && !sp_active && !force_prefill_kernels &&
        M >= 1 && M <= ds41::moe_tetris::kMaxTetrisM && weights_->rank() == 0 && d_tetris_eids_) {
        const int slot = ds41::moe_tetris::tap_slot_for_layer(layer_id);
        if (slot >= 0) tap = d_tetris_eids_ + slot * ds41::moe_tetris::kTetrisTapStrideElems;
    }
    // Where the ids and weights of this pass are. Only DS41_TP3_ROUTER_RANK2 moves them.
    int32_t* routed_eids = d_router_eids_;
    float*   routed_rw   = d_router_rw_;
    auto launch_topk_csr = [&]() {
        ds41::decode_fused::launch_router_topk6_csr_p15i(
            d_router_raw_, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
            routed_eids, routed_rw, d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_,
            d_tok_to_pairs_, d_pair_slot_, num_active, d_moe_work_ctr_, M, stream_, -1, tap);
        tap = nullptr; // Captured by value in the kernel arguments.
    };
    // Beside the real router, before the request. The guess joins before the next layer reuses H4 or the partials.
    GuessInput guess_input{d_x_in, d_x_in};
    if (tp2_router_pred_.mix && nvme_offload_active_ && share_h4b_rows_ == M &&
        nvme_offload_takes_decode_split(M, sp_active, force_prefill_kernels) && guesses_layer(layer_id + 1, M, d_x_in)) {
        namespace gm = ds41::guess_mix;
        const auto& here = lw.ffn_norm;
        const auto& next = weights_->layer(layer_id + 1).ffn_norm;
        // Split W2 writes M * kTopK rows of floats. The allocation holds at least kDecodeGraphMaxM * kTopK.
        static_assert(2 * ds41::router_pred::kMaxRows <= kDecodeGraphMaxM);
        auto* out = gm::scratch(d_tp2_partials_);
        const auto norm = gm::output_norm(tp2_router_pred_.gate4, here.data, next.data);
        if (here.dtype == ds41::pack::DTYPE_BF16 && next.dtype == ds41::pack::DTYPE_BF16 &&
            gm::aligned(d_h4_b_, d_x_in, here.data, norm, out)) {
            cudaStream_t on;
            if (!fork_guess(on, err_out) ||
                !check_cuda(gm::launch(d_h4_b_, d_x_in, here.data, norm, out, layer_id, M, on), "router guess mix", err_out)) return false;
            guess_input.first = out;
        }
    }
    bool sp_moe_ag_done = false;
    if (doorbell_first) {
        if (!check_cuda(ds41::decode_fused::launch_binv_router_only_gemv_p17e(
                d_x_in, static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data), d_router_raw_,
                M, I_shared, H, stream_), "router ahead of the shared expert", err_out)) {
            return false;
        }
        if (!offload_doorbell_first_ran_) {
            offload_doorbell_first_ran_ = true;
            std::fprintf(stderr, "[ds41_tp2] rank=%d first pass with the request for cold experts ahead of the shared expert: layer %d, %d rows\n",
                         weights_->rank(), layer_id, M);
        }
        launch_topk_csr();
    } else if (use_rank2_router) {
        // The whole shared expert already runs on s_aux_. Rank 2's top-6 kernel writes into its packet and
        // builds the CSR; the others build the same CSR from the packet. The gather is the only ring op
        // between the attention AllReduce and the MoE AllReduce, and it is done on stream_ before W1/W3 starts.
        const bool routes = R == rr::kRouterRank;
        const auto place = [&](uint8_t* packet) {
            routed_eids = reinterpret_cast<int32_t*>(packet);
            routed_rw   = reinterpret_cast<float*>(packet + rr::router_weights_off(M));
        };
        if (routes) {
            place(d_router_r2_tx_);
            if (!check_cuda(ds41::decode_fused::launch_binv_router_only_gemv_p17e(
                    d_x_in, static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data), d_router_raw_,
                    M, I_shared, H, stream_), "rank 2 router", err_out)) {
                return false;
            }
            launch_topk_csr();
        }
        if (!comm_.allgather_decode_bytes(d_router_r2_tx_, d_router_r2_rx_, rr::router_packet_bytes(M), stream_)) {
            if (err_out) *err_out = "DS41_TP3_ROUTER_RANK2: the gather of the routed experts failed";
            return false;
        }
        place(d_router_r2_rx_ + rr::router_gathered_off(M));
        if (!routes) {
            rt_moe_pack_csr_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                routed_eids, routed_rw, M,
                d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_, d_tok_to_pairs_, d_pair_slot_, num_active,
                0, nullptr, nullptr, nullptr, d_moe_work_ctr_, nullptr, /*from_ring=*/true);
        }
        if (!check_cuda(cudaGetLastError(), "rank 2 router CSR", err_out)) return false;
    } else if (use_p20d_cosched_sh_router && csr_tile_m == 0) {
        // 0-ULP Certified INT8 Router Screen+Filter co-scheduled inside 192-CTA grid
        // (reads 1.97 MB INT8 instead of 3.93 MB BF16!), followed by PDL Exact BF16 Rescore + TopK6 + CSR!
        if (!x_act_fp8_ready) {
            launch_act_quant_mxfp8(d_x_in, d_act_fp8_, d_act_scale_, M, H, stream_);
            x_act_fp8_ready = true;
        }
        ds41::p20bd::cuda::launch_binv_cosched_shared_w1w3_plus_cert_int8_router(
            d_act_fp8_, d_act_scale_,
            lw.shared_w1.weight, lw.shared_w1.scale,
            lw.shared_w3.weight, lw.shared_w3.scale,
            d_sh_p12_scratch_, d_sh_p12_ctr_,
            d_shared_act_fp8_, d_shared_act_sc_, I_shared,
            d_x_in, lw.cert_router,
            lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
            d_router_raw_,
            d_cert_router_surv_mask_, d_cert_router_cand_eids_, d_cert_router_cand_cnt_,
            d_cert_router_arrive_, M, H, stream_);
        if (!launch_shared_async(true)) return false;
        ds41::p20bd::cuda::launch_cert_router_rescore_topk6_csr(
            d_x_in, static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data),
            lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
            d_cert_router_surv_mask_, d_cert_router_cand_eids_, d_cert_router_cand_cnt_,
            d_router_raw_, d_router_eids_, d_router_rw_,
            d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_,
            d_tok_to_pairs_, d_pair_slot_, num_active, d_moe_work_ctr_,
            d_cert_router_arrive_, M, H, stream_);
    } else if (use_rides_sh_router && csr_tile_m == 0) {
        if (!x_act_fp8_ready) {
            launch_act_quant_mxfp8(d_x_in, d_act_fp8_, d_act_scale_, M, H, stream_);
            x_act_fp8_ready = true;
        }
        ds41::decode_fused::launch_rides_shared_w1w3_plus_router_p15s(
            d_act_fp8_, d_act_scale_,
            lw.shared_w1.weight, lw.shared_w1.scale,
            lw.shared_w3.weight, lw.shared_w3.scale,
            d_sh_p12_scratch_, d_sh_p12_ctr_,
            d_shared_act_fp8_, d_shared_act_sc_, I_shared,
            d_x_in, static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data),
            d_router_raw_, M, H, stream_);
        if (!launch_shared_async(true)) return false;
        launch_topk_csr();
    } else if (use_binv_cosched_sh_router && csr_tile_m == 0) {
        if (!x_act_fp8_ready) {
            launch_act_quant_mxfp8(d_x_in, d_act_fp8_, d_act_scale_, M, H, stream_);
            x_act_fp8_ready = true;
        }
        ds41::decode_fused::launch_binv_cosched_shared_w1w3_plus_router_gemv_p17e(
            d_act_fp8_, d_act_scale_,
            lw.shared_w1.weight, lw.shared_w1.scale,
            lw.shared_w3.weight, lw.shared_w3.scale,
            d_sh_p12_scratch_, d_sh_p12_ctr_,
            d_shared_act_fp8_, d_shared_act_sc_, I_shared,
            d_x_in, static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data),
            d_router_raw_, M, H, stream_);
        if (!launch_shared_async(true)) return false;
        launch_topk_csr();
    } else if (cert_router_eligible) {
        // Standalone 0-ULP Certified INT8 Router Screen+Filter -> Exact BF16 Rescore + TopK6 + CSR (M <= 32)
        ds41::p20bd::cuda::launch_cert_router_standalone(
            d_x_in, static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data),
            lw.cert_router,
            lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
            d_router_raw_,
            d_cert_router_surv_mask_,
            d_cert_router_cand_eids_, d_cert_router_cand_cnt_,
            d_router_eids_, d_router_rw_,
            d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_,
            d_tok_to_pairs_, d_pair_slot_, num_active, d_moe_work_ctr_,
            d_cert_router_arrive_, M, H, stream_);
    } else if (can_rides_router) {
        // RIDES: 96-CTA (2.00x48 SM) PDL router (1-launch M=1: 23.8us; 2-launch M=2..16: 25.4us, 0-ULP!)
        ds41::decode_fused::launch_router_rides_p15s(
            d_x_in, static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data),
            lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
            d_router_raw_, d_router_eids_, d_router_rw_,
            d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_,
            d_tok_to_pairs_, d_pair_slot_, num_active, d_moe_work_ctr_, M, H, stream_);
    } else if (can_fuse_router_all) {
        const auto* w_bf16 = static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data);
        const dim3 rgrid((kNumRoutedExperts + 7) / 8, 1);
        const dim3 rblk(32, 8);
        if (M == 1) {
            rt_router_gemv_topk6_csr_fused_kernel<1, true><<<rgrid, rblk, 0, stream_>>>(
                d_x_in, w_bf16, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
                d_router_raw_, d_router_eids_, d_router_rw_,
                d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_,
                d_tok_to_pairs_, d_pair_slot_, num_active, d_moe_work_ctr_, M, H);
        } else if (M == 6) {
            rt_router_gemv_topk6_csr_fused_kernel<6, true><<<rgrid, rblk, 0, stream_>>>(
                d_x_in, w_bf16, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
                d_router_raw_, d_router_eids_, d_router_rw_,
                d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_,
                d_tok_to_pairs_, d_pair_slot_, num_active, d_moe_work_ctr_, M, H);
        } else if (M == 8) {
            rt_router_gemv_topk6_csr_fused_kernel<8, true><<<rgrid, rblk, 0, stream_>>>(
                d_x_in, w_bf16, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
                d_router_raw_, d_router_eids_, d_router_rw_,
                d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_,
                d_tok_to_pairs_, d_pair_slot_, num_active, d_moe_work_ctr_, M, H);
        } else if (M <= 4) {
            rt_router_gemv_topk6_csr_fused_kernel<4, false><<<rgrid, rblk, 0, stream_>>>(
                d_x_in, w_bf16, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
                d_router_raw_, d_router_eids_, d_router_rw_,
                d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_,
                d_tok_to_pairs_, d_pair_slot_, num_active, d_moe_work_ctr_, M, H);
        } else {
            rt_router_gemv_topk6_csr_fused_kernel<8, false><<<rgrid, rblk, 0, stream_>>>(
                d_x_in, w_bf16, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
                d_router_raw_, d_router_eids_, d_router_rw_,
                d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_,
                d_tok_to_pairs_, d_pair_slot_, num_active, d_moe_work_ctr_, M, H);
        }
    } else {
        const __nv_bfloat16* x_router = sp_active ? (d_x_in + sp_ro * H) : d_x_in;
        const int M_router = sp_active ? M_sp : M;
        // router192: the kernel that launch_linear_dense takes for 33..128 rows.
        const bool p13d_router_ok =
            env_prefill_attn_opt() && (M_router > 128 || force_prefill_kernels) &&
            (env_batch_invariant_exact() == 0 || M > 1024 || force_prefill_kernels || (router192 && tc_dec)) &&
            (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16) &&
            ((H & 63) == 0) && ((kNumRoutedExperts & 1) == 0) &&
            (((reinterpret_cast<uintptr_t>(x_router) | reinterpret_cast<uintptr_t>(lw.ffn_gate_weight.data)) & 15u) == 0u);
        if (M_router > 0 && !router_ready) {
            if (p13d_router_ok) {
                ds41::prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(
                    x_router, static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data),
                    d_router_raw_, M_router, kNumRoutedExperts, H, 1.0f, nullptr, stream_);
            } else if (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16 && ((H & 31) == 0)) {
                namespace def = ds41::decode_evict_first;
                if (!check_cuda(launch_linear_dense<false, 2>(
                        x_router, lw.ffn_gate_weight.data, lw.ffn_gate_weight.dtype, d_router_raw_,
                        M_router, kNumRoutedExperts, H, 1.0f, nullptr, stream_, force_prefill_kernels, -1, -1, -1,
                        def::applies(def::mask(), def::kMoe, M_router)),
                        "run_moe_sublayer router dense", err_out)) {
                    return false;
                }
            } else {
                rt_router_scores_kernel<<<dim3((kNumRoutedExperts + 3) / 4, M_router), dim3(32, 4), 0, stream_>>>(
                    x_router, lw.ffn_gate_weight.data, lw.ffn_gate_weight.dtype, d_router_raw_,
                    M_router, kNumRoutedExperts, H);
            }
        }
        if (!alt_bias_active && !sp_active && csr_tile_m == 0 && env_decode_fused() &&
            (M <= 16 || (!force_prefill_kernels && M <= m192::max_m(router192) && env_batch_invariant_exact() > 0))) {
            // Wire PDL TopK-6 + CSR kernel (M <= 16, preloads gate_bias before pdl_wait
            // and wakes downstream Decode MoE W1W3 via pdl_launch_dependents, 0-ULP bit-exact!)
            launch_topk_csr();
        } else if (!alt_bias_active && !sp_active && M <= 128) {
            rt_router_topk6_pack_csr_fused_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                d_router_raw_, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype, M,
                d_router_eids_, d_router_rw_,
                d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_, d_tok_to_pairs_, d_pair_slot_, num_active,
                csr_tile_m, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, d_moe_work_ctr_);
        } else if (ds41::wide_csr::eligible(M, sp_active, alt_bias_active, d_wide_csr_tile_counts_ != nullptr)) {
            if (!check_cuda(ds41::wide_csr::launch_wide_router_topk6_csr(
                    d_router_raw_, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype, M,
                    d_router_eids_, d_router_rw_, d_wide_csr_tile_counts_,
                    d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_,
                    d_tok_to_pairs_, d_pair_slot_, num_active,
                    csr_tile_m, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, d_moe_work_ctr_,
                    stream_), "wide 2-stage router CSR", err_out)) {
                return false;
            }
            if (use_w2_zipf) {
                ds41::prefill_p15o::launch_p15o_zipf_interleave_tile_order(
                    d_expert_offs_, num_active, use_w1w3_m96 ? 96 : a4_m_tile,
                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, stream_, 4096);
            }
        } else {
            int32_t* eids_dst = sp_active ? (d_router_eids_ + sp_ro * kTopK) : d_router_eids_;
            float*   rw_dst   = sp_active ? (d_router_rw_ + sp_ro * kTopK) : d_router_rw_;
            const size_t moe_q_bytes = static_cast<size_t>(M_sp_stride) * kSpMoeAgRowBytes;
            const size_t q_local_cap =
                static_cast<size_t>(cfg_.max_batch_tokens) * ds41::tp::max_heads(weights_->world_size()) * kHeadDim * sizeof(__nv_bfloat16);
            const bool sp_packed_moe_ag_ok =
                sp_active && (H == kHiddenSize) && (kTopK == 6) &&
                (static_cast<size_t>(sp_ranks()) * moe_q_bytes <= q_local_cap);
            uint8_t* const sp_packed_all = sp_packed_moe_ag_ok ? reinterpret_cast<uint8_t*>(d_q_local_) : nullptr;
            uint8_t* const sp_packed_q   = sp_packed_moe_ag_ok ? (sp_packed_all + static_cast<size_t>(R) * moe_q_bytes) : nullptr;
            const bool use_direct_ag_tail = sp_packed_moe_ag_ok && direct_moe_ag_ready;
            if (M_router > 0) {
                const ds41::vision::VisionRouterMaskMap vl_map = alt_bias_active
                    ? ds41::vision::compute_vision_router_mask_map(
                          sp_active, sp_cyclic4, c4_trim_off, activation_row, static_cast<int>(sp_ro), R, sp_ranks())
                    : ds41::vision::VisionRouterMaskMap{};
                rt_router_topk6_canonical_kernel<<<M_router, 32, 0, stream_>>>(
                    d_router_raw_, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
                    eids_dst, rw_dst, M_router, use_direct_ag_tail ? sp_packed_q : nullptr,
                    kSpMoeAgRowBytes,
                    vl_bias_active ? lw.ffn_gate_bias_vl.data : nullptr,
                    vl_bias_active ? lw.ffn_gate_bias_vl.dtype : 0u,
                    vl_bias_active ? d_vis_row_mask_ : nullptr,
                    vl_map.base,
                    vl_map.stride,
                    nullptr,  // row_dead_mask
                    bos_bias_active ? lw.ffn_gate_bias_bos.data : nullptr,
                    bos_bias_active ? lw.ffn_gate_bias_bos.dtype : 0u,
                    bos_bias_active ? d_bos_row_mask_cur_ : nullptr);
            }
            if (sp_active) {
                if (sp_packed_moe_ag_ok) {
                    // Pack (fp8 + sc + eids + rw) = 5,328 B/row into ONE 1-chunk AllGather;
                    // when `use_direct_ag_tail` is set, Step 2 p13e + router ALREADY wrote packed_q directly!
                    if (!use_direct_ag_tail) {
                        uint8_t* fp8_sp = d_act_fp8_ + sp_ro * H;
                        uint8_t* sc_sp  = d_act_scale_ + sp_ro * (H / 32);
                        if (!x_act_fp8_ready && M_sp > 0) {
                            launch_act_quant_mxfp8(d_x_in + sp_ro * H, fp8_sp, sc_sp, M_sp, H, stream_);
                        }
                        if (M_sp > 0) {
                            const unsigned int pb = static_cast<unsigned int>(
                                std::min<size_t>(96u, (static_cast<size_t>(M_sp) * kSpMoeAgRowU4 + 255u) / 256u));
                            rt_sp_pack_moe_ag_kernel<<<pb, 256, 0, stream_>>>(
                                fp8_sp, sc_sp, eids_dst, rw_dst, sp_packed_q, M_sp);
                        }
                    }
                    // DS41_PREFILL_SHARED_BEHIND_AG: finish_shared() then has only the rows of the other ranks left. Our
                    // own rows are in d_act_fp8_ already, the unpack below skips them too. The decode branches of
                    // launch_shared_expert_on() take fewer rows than a split chunk has.
                    std::function<bool()> own_shared;
                    if (nvme_offload_active_ && run_shared && !wide_sh && p13d_sh_ok && prefill_sh_shape_ok && !sp_cyclic4 &&
                        !op_prof_ && comm_.allgather_bytes_behind && comm_.allgather_skips_inplace_self &&
                        ds41::tp2_wave_lm::shared_split_ok(M, static_cast<int>(sp_ro), M_sp) &&
                        ds41::ced_tail::dead_rows(M, tail_rows.live) == 0 && // skip_rows() would move the finished rows
                        ds41::tp2_wave_lm::env_prefill_shared_behind_ag()) {
                        own_shared = [&] {
                            sh_ready_first = static_cast<int>(sp_ro);
                            sh_ready_rows  = M_sp;
                            return check_cuda(launch_shared_w1w3_rows(sh_ready_first, sh_ready_rows, stream_),
                                              "shared W1/W3 behind the all-gather", err_out);
                        };
                    }
                    tp2_trace_stage(PfStage::Router, layer_id);
                    if (!run_sp_allgather_bytes(sp_packed_q, sp_packed_all, moe_q_bytes, stream_, err_out, own_shared) ||
                        !order_w2_after_moe_ag()) {
                        return false;
                    }
                    tp2_trace_stage(PfStage::MoeExchange, layer_id);
                    const unsigned int ub = static_cast<unsigned int>(
                        std::min<size_t>(96u, (static_cast<size_t>(M) * kSpMoeAgRowU4 + 255u) / 256u));
                    if (sp_cyclic4) {
                        ds41::comm::ring_dispatch_world(sp_ranks(), [&](auto w) {
                            ds41::cyclic4_ced::rt_cyclic4_unpack_moe_ag_kernel<decltype(w)::value><<<ub, 256, 0, stream_>>>(
                                sp_packed_all, d_act_fp8_, d_act_scale_, d_router_eids_, d_router_rw_, c4_trim_off, M, M_sp_stride);
                        });
                    } else {
                        rt_sp_unpack_moe_ag_kernel<<<ub, 256, 0, stream_>>>(
                            sp_packed_all, d_act_fp8_, d_act_scale_, d_router_eids_, d_router_rw_, M, M_sp_stride, R);
                    }
                    sp_moe_ag_done = true;
                } else {
                    // Not reachable: d_q_local_ has 16 KiB or more for a row, a packed row takes 5,376 bytes.
                    if (err_out) *err_out = "the buffer of the packed MoE exchange is too small";
                    return false;
                }
            }
            tp2_trace_stage(PfStage::Unpack, layer_id);
            // Both nodes have every row now. The oldest rows of a block tail feed nothing behind this layer: without
            // them in the lists their experts are neither read nor computed.
            // Not with one_w2: its bands and the half of the other node have every row of the chunk.
            if (sp_moe_ag_done && nvme_offload_active_ && !one_w2) skip_rows(ds41::ced_tail::dead_rows(M, tail_rows.live));
            const int32_t* const csr_eids = d_router_eids_ + static_cast<size_t>(dead_rows) * kTopK;
            const float* const   csr_rw   = d_router_rw_ + static_cast<size_t>(dead_rows) * kTopK;
            if (dead_rows > 0) {
                routed_eids += static_cast<size_t>(dead_rows) * kTopK;
                routed_rw += static_cast<size_t>(dead_rows) * kTopK;
            }
            if (M >= 128) {
                // Fast 48-CTA GPU CSR packer (reuses idle d_moe_out_band_ for 73 KB block histogram!)
                int32_t* d_csr_blk = reinterpret_cast<int32_t*>(d_moe_out_band_);
                const int n_pairs = M * kTopK;
                rt_moe_pack_csr_hist_kernel<<<kCsrParallelBlocks, 256, 0, stream_>>>(
                    csr_eids, n_pairs, d_csr_blk);
                rt_moe_pack_csr_scan_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                    d_csr_blk, d_active_exp_, d_expert_offs_, num_active,
                    csr_tile_m, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_);
                if (use_w2_zipf) {
                    // Zipf Front/Back tile interleaving is 100% deadlock-free & 0-ULP on zero-ticket W1W3;
                    // persistent ticket-ordered W2 requires canonical ascending-ei order (rebuilt before W2!).
                    ds41::prefill_p15o::launch_p15o_zipf_interleave_tile_order(
                        d_expert_offs_, num_active, use_w1w3_m96 ? 96 : a4_m_tile,
                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, stream_, 4096);
                }
                rt_moe_pack_csr_scatter_kernel<<<kCsrParallelBlocks, 256, 0, stream_>>>(
                    csr_eids, csr_rw, n_pairs, d_csr_blk,
                    d_expert_rows_, d_pair_rw_, d_tok_to_pairs_, d_pair_slot_);
            } else {
                const int csr_blk_threads = (M * kTopK <= 768) ? kNumRoutedExperts : 256;
                rt_moe_pack_csr_kernel<<<1, csr_blk_threads, 0, stream_>>>(
                    csr_eids, csr_rw, M,
                    d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_, d_tok_to_pairs_, d_pair_slot_, num_active,
                    csr_tile_m, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, d_moe_work_ctr_);
            }
        }
        const bool offload_prefill =
            nvme_offload_active_ && !nvme_offload_takes_decode_split(M, sp_active, force_prefill_kernels);
        tp2_trace_stage(PfStage::Csr, layer_id);
        if (offload_prefill) {
            // Two nodes still guess from the rows without their norm. The guess is a hint, so that costs reads, not bits.
            const auto* const p43b_norm =
                router_ready && tp_policy_.whole_mhc ? static_cast<const __nv_bfloat16*>(lw.ffn_norm.data) : nullptr;
            // The next layer computes only the last rows of this one. A node has the BF16 input of its own block, which
            // may hold none of them, and the FP8 input of all rows.
            const int  next_rows = std::min(tail_rows.next, M);
            const bool all_rows  = !sp_active || sp_moe_ag_done;
            const bool cut       = tail_rows.next < M + dead_rows && all_rows;
            const std::ptrdiff_t first = static_cast<std::ptrdiff_t>(M) - next_rows;
            const bool ok = !cut
                ? launch_tp2_stream_guess(layer_id + 1, x_router, M_router, p43b_norm, d_mhc_rsqrt_ + sp_ro, err_out)
                : !sp_active
                ? launch_tp2_stream_guess(layer_id + 1, d_x_in + first * H, next_rows, p43b_norm, d_mhc_rsqrt_ + first, err_out)
                // d_moe_out is idle until the first wave.
                : launch_tp2_stream_guess(layer_id + 1, nullptr, next_rows, nullptr, nullptr, err_out, d_act_fp8_ + first * H,
                                          d_act_scale_ + first * (H / 32), reinterpret_cast<__nv_bfloat16*>(d_moe_out));
            if (!ok) return false;
        }
        tp2_trace_stage(PfStage::Guess, layer_id);
    }
    // Certified and legacy routers still need the separate pack, and so does rank 0 when rank 2 routes.
    if (tap) {
        const int n_pairs = M * kTopK;
        rt_tetris_pack_eids_kernel<<<(n_pairs + 127) / 128, 128, 0, stream_>>>(routed_eids, tap, n_pairs);
    }
    if (op_prof_) {
        prof_end(op_prof_->moe_router_csr_ms);
        int32_t h_nact = 0;
        if (cudaMemcpy(&h_nact, num_active, sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess) {
            op_prof_->active_experts_sum += static_cast<uint64_t>(h_nact);
        }
    }

    // 3. Quantize d_x_in ONCE to block-32 MXFP8 (in SP mode: already done & gathered when sp_moe_ag_done!)
    if (sp_active) {
        if (!sp_moe_ag_done) {
            uint8_t* fp8_sp = d_act_fp8_ + sp_ro * H;
            uint8_t* sc_sp  = d_act_scale_ + sp_ro * (H / 32);
            if (!x_act_fp8_ready) {
                launch_act_quant_mxfp8(d_x_in + sp_ro * H, fp8_sp, sc_sp, M_sp, H, stream_);
            }
            if (!run_sp_allgather_bytes(fp8_sp, d_act_fp8_, static_cast<size_t>(M_sp_stride) * H, stream_, err_out) ||
                !run_sp_allgather_bytes(sc_sp, d_act_scale_, static_cast<size_t>(M_sp_stride) * (H / 32), stream_, err_out) ||
                !order_w2_after_moe_ag()) {
                return false;
            }
        }
    } else if (!x_act_fp8_ready) {
        launch_act_quant_mxfp8(d_x_in, d_act_fp8_, d_act_scale_, M, H, stream_);
    }

    stamp_decode(p36a::offset(layer_id, p36a::RoutedMoe));
    auto arm_next_layer_wait_l2pf = [&](unsigned path = 0) {
        if (d_stage_stamps_ && (prestaged_engram_mask_ & 0x80u) && p38a::detail()) {
            p38a::mark_kernel<<<1, 1, 0, stream_>>>(d_stage_stamps_ + p36a::offset(layer_id, p36a::MoeAr),
                d_stage_stamps_ + p38a::offset(layer_id, p38a::MoePath), path);
        } else stamp_decode(p36a::offset(layer_id, p36a::MoeAr));
        // Archaeology MAX_BS=7 gate: disable L2PF for M > 42 (B > 7) to avoid C16 L2 thrash (+2.75 ms/step)!
        if (sp_active || force_prefill_kernels || M > 42 || weights_->world_size() <= 1) return;
        // The skip knob is stale once the side stream runs the FFN projection (not in this window).
        if (l2pf_windows::skip_ring_l2pf_for_deferred_mhc(
                env_ring_wait_l2pf_skip_when_mhc_deferred(), mhc_behind_ar_, comm_.ar_overlap_supported,
                ds41::mhc_behind_ar::side_stream_ffn(mhc_side_mode_) && mhc_side_decode_scope_)) return;
        if (!env_ring_wait_l2pf() || !comm_.set_next_l2_prefetch) return;
        const int next_lid = layer_id + 1;
        const bool w1_tail = comm_.set_next_l2_prefetch_third && mhc_side_decode_scope_ && l2pf_windows::w1_tail(M);
        if (w1_tail && next_lid == cfg_.end_layer && l2pf_head_span_.valid()) {
            comm_.set_next_l2_prefetch(l2pf_head_span_.ptr, l2pf_head_span_.bytes, nullptr, 0u);
            return;
        }
        if (next_lid >= cfg_.end_layer || !weights_->has_layer(next_lid)) return;
        const LayerWeights& next_lw = weights_->layer(next_lid);
        const void*  p0 = nullptr;
        size_t       b0 = 0u;
        const void*  p1 = nullptr;
        size_t       b1 = 0u;
        const int W = weights_->world_size();
        const auto tp_shard = ds41::tp::attn_shard(R, W);
        const bool next_shard_qkv =
            d_sharded_ag_tx_ != nullptr && d_sharded_ag_buf_ != nullptr && M <= sharded_max_m_ &&
            ds41::sharded::should_shard_qkv(
                W, M, kQLoraRank, kHeadDim, static_cast<bool>(comm_.allgather_bf16),
                comm_.ring_decode_ag_enabled, /*sp_active=*/false);
        // DS41_TP3_WQB_FULL_L2PF: three ranks, 9..42 rows. The whole wq_b slice, split with W2 while W2 runs.
        // Skip when DS41_TP3_QTAIL_HEADS splits rank 2's wq_b reads into two non-contiguous ranges.
        if (next_shard_qkv && tp3_qtail_.heads(M) == 0 && l2pf_windows::wqb_full(W, M) && comm_.set_next_l2_prefetch_third &&
            comm_.decode_direct_mr_enabled && next_lw.wq_a.valid() && next_lw.wkv.valid() &&
            (M > l2pf_windows::kAgWqbMaxM || l2pf_w2_will_fire(next_lid, next_lw, M))) {
            const auto qa = sharded::qkv_weight_span(R, next_lw.wq_a.rows, next_lw.wq_a.cols, kQLoraRank, W);
            const auto kv = sharded::qkv_weight_span(R, next_lw.wkv.rows, next_lw.wkv.cols, kHeadDim, W);
            size_t unit = 0u;
            const auto wqb = wq_b_slice_span(next_lid, next_lw, M, unit);
            if (qa.bytes && kv.bytes && wqb.valid()) {
                const auto plan = l2pf_windows::wqb_full_plan(
                    M, {next_lw.wq_a.weight + qa.offset, qa.bytes}, {next_lw.wkv.weight + kv.offset, kv.bytes},
                    wqb, unit);
                comm_.set_next_l2_prefetch(plan.s0.ptr, plan.s0.bytes, plan.s1.ptr, plan.s1.bytes);
                comm_.set_next_l2_prefetch_third(plan.s2);
                return;
            }
        }
        // DS41_L2PF_WINDOWS bit 8 (W1): the same wq_a + wkv slices without the P38A Z2B AG hint, only
        // when bit 1 (W2) will prefetch wq_b under the next layer's q AllGather; otherwise keep wq_b here.
        if (next_shard_qkv &&
            (p38a::split_prefetch(M) || (l2pf_windows::w1_qkv(M) && l2pf_w2_will_fire(next_lid, next_lw, M))) &&
            comm_.decode_direct_mr_enabled &&
            next_lw.wq_a.valid() && next_lw.wkv.valid()) {
            const auto qa = sharded::qkv_weight_span(R, next_lw.wq_a.rows, next_lw.wq_a.cols, kQLoraRank, W);
            const auto kv = sharded::qkv_weight_span(R, next_lw.wkv.rows, next_lw.wkv.cols, kHeadDim, W);
            if (qa.bytes && kv.bytes) {
                l2pf_windows::W1Plan plan{{next_lw.wq_a.weight + qa.offset, qa.bytes},
                                          {next_lw.wkv.weight + kv.offset, kv.bytes}, {}};
                if (w1_tail) {
                    // Layer 14's Engram projection normally ran beside L1..L13, so only layer 1 starts with one.
                    const auto engram = next_lid == ds41::kEngramLayers[0] ? engram_wkv_head_span(next_lw, M)
                                                                           : l2pf_windows::Span{};
                    size_t unit = 0u;
                    const auto wqb = wq_b_slice_span(next_lid, next_lw, M, unit);
                    // The next QKV wait takes the head of `wqb`. Rank 2 with DS41_TP3_QTAIL_HEADS goes on behind it.
                    const auto rest = qtail_rest_span(next_lw, M);
                    plan = l2pf_windows::w1_tail_plan(
                        plan.s0, plan.s1, rest.valid() ? l2pf_windows::span_head(rest, unit, l2pf_windows::kW1TailBytes)
                                                       : l2pf_windows::span_tail(wqb, unit, l2pf_windows::kW1TailBytes), engram, W);
                }
                comm_.set_next_l2_prefetch(plan.s0.ptr, plan.s0.bytes, plan.s1.ptr, plan.s1.bytes);
                if (plan.s2.ptr != nullptr) comm_.set_next_l2_prefetch_third(plan.s2);
                return;
            }
        }
        if (next_lw.wq_a.valid()) {
            if (next_shard_qkv && next_lw.wq_a.rows >= kQLoraRank) {
                const auto q = sharded::row_shard(kQLoraRank, R, W);
                p0 = next_lw.wq_a.weight + static_cast<size_t>(q.first) * next_lw.wq_a.cols;
                b0 = std::min<size_t>(static_cast<size_t>(q.rows) * next_lw.wq_a.cols, 8ULL * 1024 * 1024);
            } else {
                p0 = next_lw.wq_a.weight;
                b0 = std::min<size_t>(static_cast<size_t>(next_lw.wq_a.rows) * next_lw.wq_a.cols, 8ULL * 1024 * 1024);
            }
        }
        l2pf_windows::Span qtail_rest; // rank 2: the reads of `wq_b` behind p1
        if (next_shard_qkv && tp3_qtail_.heads(M) > 0) {
            size_t unit = 0u;
            const auto first = wq_b_slice_span(next_lid, next_lw, M, unit), rest = qtail_rest_span(next_lw, M);
            // Up to 16 rows the next QKV wait takes `first`, so start with what it leaves.
            const bool ag_first = rest.valid() && l2pf_w2_will_fire(next_lid, next_lw, M);
            const auto sp = l2pf_windows::span_head(ag_first ? rest : first, unit, l2pf_windows::kSpanCapBytes);
            p1 = sp.ptr;
            b1 = sp.bytes;
            if (rest.valid() && !ag_first) qtail_rest = l2pf_windows::span_head(rest, unit, l2pf_windows::kSpanCapBytes - sp.bytes);
        } else if (next_lw.wq_b.valid()) {
            const int wqb_rows = next_lw.attn_sharded_in_pack ? next_lw.wq_b.rows : tp_shard.q_rows;
            const int wqb_off  = tp_shard.wq_b_off(next_lw.attn_sharded_in_pack);
            if (wqb_off + wqb_rows <= next_lw.wq_b.rows) {
                const void* z2b_ptr = nullptr;
                size_t      z2b_bytes = 0u;
                if (z2b_bridge_ != nullptr && z2b_bridge_->wq_b_prefetch_span(
                        next_lid, M, wqb_rows, next_lw.wq_b.cols, wqb_off, z2b_ptr, z2b_bytes)) {
                    p1 = z2b_ptr;
                    b1 = std::min<size_t>(z2b_bytes, 8ULL * 1024 * 1024);
                } else if (!next_lw.wq_b.packed_only) {
                    p1 = next_lw.wq_b.weight + static_cast<size_t>(wqb_off) * next_lw.wq_b.cols;
                    b1 = std::min<size_t>(static_cast<size_t>(wqb_rows) * next_lw.wq_b.cols, 8ULL * 1024 * 1024);
                }
            }
        }
        if ((p0 && b0 > 0u) || (p1 && b1 > 0u)) {
            comm_.set_next_l2_prefetch(p0, b0, p1, b1);
            if (qtail_rest.valid() && comm_.set_next_l2_prefetch_third) {
                comm_.set_next_l2_prefetch_third(l2pf_windows::as_rows(qtail_rest));
            }
            // Bit 16: go on after the arrival. Decode segments only (they join the stream at their end),
            // and not into a layer that starts the next segment: that join would then be on the path.
            if (comm_.set_next_l2_post && mhc_side_decode_scope_ && l2pf_windows::w1_post(M) &&
                !is_engram_layer(next_lid)) {
                comm_.set_next_l2_post(l2pf_windows::kPostBudgetNs);
            }
        }
    };

    // The sum of the experts is in the send buffer and the ring has the signal: only the receive side is left.
    const auto finish_direct_mr = [&](bool use_rsag, const char* what) {
        if (skip_allreduce) {
            if (direct_mr_armed_out) *direct_mr_armed_out = true;
            if (direct_mr_use_rsag_out) *direct_mr_use_rsag_out = use_rsag;
            return true;
        }
        ds41::mhc_behind_ar::ArOverlapArmGuard<cudaStream_t> dmr_moe_ar_guard(
            &comm_.set_next_ar_overlap_fn, ar_overlap_fn ? *ar_overlap_fn : nullptr);
        if (!comm_.direct_mr_finish_allreduce_f32(
                d_moe_out, static_cast<size_t>(M) * H, use_rsag, comm::RingArSite::Moe, stream_)) {
            if (err_out) *err_out = what;
            return false;
        }
        return true;
    };

    if (nvme_offload_active_) {
        constexpr uint32_t kTwoRounds = static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND);
        ds41::tp2_split_moe::Tp2CombineTx moe_tx{};
        uint32_t tx_op = 0u, tx_flags = 0u;
        if (tp2_combine_tx_ && nvme_offload_takes_decode_split(M, sp_active, force_prefill_kernels) &&
            comm_.direct_mr_select_op && comm_.direct_mr_finish_allreduce_f32 &&
            (!skip_allreduce || comm_.direct_mr_finish_fused_mhc_epilogue) &&
            comm_.direct_mr_select_op(static_cast<size_t>(M) * H, /*bf16_ag_exact=*/true, comm::RingArSite::Moe, tx_op, tx_flags)) {
            moe_tx = {static_cast<ds41::comm::GpuDirectRingControl*>(comm_.direct_mr_ring_ctrl_dev),
                      static_cast<ds41::comm::GpuRingDevState*>(comm_.direct_mr_ring_dev_state),
                      static_cast<ds41::comm::GpuDirectRingOp>(tx_op), tx_flags};
        }
        if (!run_nvme_offload_moe_routed(
                layer_id, M, H, I_rank, d_act_fp8_, d_act_scale_,
                routed_eids, routed_rw, num_active,
                run_shared, sp_active, force_prefill_kernels,
                start_shared, finish_shared, /*shared_beside=*/wide_sh, guess_input, d_moe_out, moe_tx, one_w2, err_out)) {
            return false;
        }
        shared_out_scope.restore();
        if (dead_rows > 0) {
            // The sum over the nodes and the mHC step still take every row of the block.
            const size_t bytes = static_cast<size_t>(dead_rows) * H * sizeof(float);
            skip_rows(-dead_rows);
            if (!check_cuda(cudaMemsetAsync(d_moe_out, 0, bytes, stream_), "clear unused tail rows", err_out)) return false;
        }
        if (sp_active && !one_w2) {
            return tp1_lm_frame_ ? true : finish_sp_moe_rs(); // the layer-major encoder has no routed experts yet
        }
        if (!one_w2) {
            arm_next_layer_wait_l2pf(moe_tx.on() ? p38a::Direct : 0u);
            if (moe_tx.on()) return finish_direct_mr(tx_op == kTwoRounds, "Direct-MR AllReduce behind the NVMe offload MoE failed");
            if (skip_allreduce) return true;
            ds41::mhc_behind_ar::ArOverlapArmGuard<cudaStream_t> ar_guard(
                &comm_.set_next_ar_overlap_fn, ar_overlap_fn ? *ar_overlap_fn : nullptr);
            return run_allreduce_f32(d_moe_out, static_cast<size_t>(M) * H, err_out,
                                     /*bf16_ag_exact=*/true, comm::RingArSite::Moe);
        }
    }

    if (use_a4_c4_prefill || one_w2) {
        DenseRaw raw(*this, layer_id, ds41::dense_one::kShared, M); // the bands below run W2 of the shared expert on stream_
        if (!check_cuda(raw.need(stream_), "unpack the shared expert", err_out)) return false;
        // L2-Hot Per-Band Shared W2!
        // When fused shared W1+W3 runs at prefill M >= 256, run ONLY shared W1+W3+SwiGLU+Quant
        // into d_shared_act_fp8_/sc_ (4.7 MB) here, then run shared W2 PER-BAND directly into
        // L2-hot d_moe_out_band_ (evict_last) right before each C4-K128 W2 band -> eliminates
        // 335.5 MB/L of d_shared_out_ DRAM round-trip with 0-ULP bit-exact FP32!
        const bool can_fuse_prefill_sh =
            run_shared && (I_shared & 63) == 0 && (H & 63) == 0 &&
            ((ds41::dense_one::bits(lw.shared_w1.weight) & 15u) == 0u) &&
            ((ds41::dense_one::bits(lw.shared_w3.weight) & 15u) == 0u);
        const bool use_l2_shared_band =
            !wide_sh && can_fuse_prefill_sh && (M >= 256) &&
            ((I_shared & 31) == 0) && ((ds41::dense_one::bits(lw.shared_w2.weight) & 15u) == 0u);

        bool shared_done = wide_sh;
        if (!wide_sh && run_shared) {
            prof_start();
            if (use_l2_shared_band) {
                const bool p13d_sh_ok =
                    env_prefill_attn_opt() && (M > 128 || force_prefill_kernels) &&
                    (env_batch_invariant_exact() == 0 || M > 1024 || force_prefill_kernels) &&
                    ((H & 63) == 0) && ((I_shared & 63) == 0) &&
                    (((reinterpret_cast<uintptr_t>(d_act_scale_) | reinterpret_cast<uintptr_t>(lw.shared_w1.scale) |
                       reinterpret_cast<uintptr_t>(lw.shared_w3.scale)) & 1u) == 0u);
                if (p13d_sh_ok) {
                    // All rows in one launch, unless some of them are done already.
                    for (const auto& r : ds41::tp2_wave_lm::rows_outside(M, sh_ready_first, sh_ready_rows)) {
                        if (r.rows <= 0) continue;
                        const size_t first = static_cast<size_t>(r.first);
                        ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
                            d_act_fp8_ + first * H, d_act_scale_ + first * (H / 32),
                            lw.shared_w1.weight, lw.shared_w1.scale,
                            lw.shared_w3.weight, lw.shared_w3.scale,
                            d_shared_act_fp8_ + first * I_shared, d_shared_act_sc_ + first * (I_shared / 32),
                            r.rows, I_shared, H, stream_);
                    }
                } else if (M >= 129 && env_prefill_opt_enabled() && ((H & 127) == 0) &&
                    (env_batch_invariant_exact() == 0 || M > 1024 || force_prefill_kernels) &&
                    ((reinterpret_cast<uintptr_t>(d_act_scale_) & 3u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(lw.shared_w1.scale) & 3u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(lw.shared_w3.scale) & 3u) == 0u)) {
                    dim3 sgrid((I_shared + 63) / 64, (M + 63) / 64);
                    rt_prefill_shared_w1w3_64x64_k128_kernel<<<sgrid, 256, 0, stream_>>>(
                        d_act_fp8_, d_act_scale_,
                        lw.shared_w1.weight, lw.shared_w1.scale,
                        lw.shared_w3.weight, lw.shared_w3.scale,
                        d_shared_act_fp8_, d_shared_act_sc_, M, I_shared, H);
                } else {
                    dim3 sgrid((I_shared + 63) / 64, (M + 127) / 128);
                    rt_shared_w1w3_swiglu_quant_kernel<<<sgrid, 256, 0, stream_>>>(
                        d_act_fp8_, d_act_scale_,
                        lw.shared_w1.weight, lw.shared_w1.scale,
                        lw.shared_w3.weight, lw.shared_w3.scale,
                        d_shared_act_fp8_, d_shared_act_sc_, M, I_shared, H);
                }
                shared_done = true;
            } else if (can_fuse_prefill_sh) {
                uint8_t* sh_fp8 = reinterpret_cast<uint8_t*>(d_shared_act_);
                uint8_t* sh_sc  = reinterpret_cast<uint8_t*>(d_shared_gate_);
                dim3 sgrid((I_shared + 63) / 64, (M + 127) / 128);
                rt_shared_w1w3_swiglu_quant_kernel<<<sgrid, 256, 0, stream_>>>(
                    d_act_fp8_, d_act_scale_,
                    lw.shared_w1.weight, lw.shared_w1.scale,
                    lw.shared_w3.weight, lw.shared_w3.scale,
                    sh_fp8, sh_sc, M, I_shared, H);
                if (!check_cuda(launch_linear_fp8_prequant(sh_fp8, sh_sc, lw.shared_w2, d_shared_out_, false,
                                                           M, H, I_shared, 0, 0, stream_,
                                                           1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels),
                                "run_moe_sublayer fused prefill shared_w2", err_out)) {
                    return false;
                }
                shared_done = true;
            } else {
                if (!check_cuda(launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.shared_w1, d_shared_gate_, false,
                                                           M, I_shared, H, 0, 0, stream_,
                                                           1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels),
                                "run_moe_sublayer shared_w1", err_out) ||
                    !check_cuda(launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.shared_w3, d_shared_up_, false,
                                                           M, I_shared, H, 0, 0, stream_,
                                                           1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels),
                                "run_moe_sublayer shared_w3", err_out)) {
                    return false;
                }
                const int tot_s = M * I_shared;
                rt_shared_swiglu_clamp_bf16_kernel<<<(tot_s + 255) / 256, 256, 0, stream_>>>(
                    d_shared_gate_, d_shared_up_, d_shared_act_, tot_s);
            }
            if (op_prof_) prof_end(op_prof_->moe_shared_ms);
        }

        // 4a. PATH A4: Row-Major Zero-Copy Blackwell W1+W3 + Hoisted Hybrid Scales + Parallel Hot-Expert M-Tiles!
        // Mapped P13C is limited to 16. CED uses M32 for the rest
        // of the configured sparse bucket, then M64/M96.
        prof_start();
        const int max_tiles = std::min(4096, (M * kTopK + a4_m_tile - 1) / a4_m_tile + kNumRoutedExperts);
        if (one_w2) {
            // The waves have done it.
        } else if (use_p16h_hybrid_a4) {
            namespace p24d = ds41::prefill_w1w3_p24d;
            const bool ced = (block_experts && use_ced_w2_p24b) || ((sp_cyclic4 || force_prefill_kernels) &&
                layer_id >= kNumEncoderLayers && layer_id < kNumLayers && M > 128);
            const int cutoff = ced || hybrid_768 ? ds41::ced_w2_p24b::env_ced_w1w3_p24b_sparse_m() : 16;
            const int mapped = ds41::p37b::p13_rows(cutoff);
            // tile_moe_ready_ has checked the terms of `sized` for hybrid_768.
            const bool sized = hybrid_768 || (ced && p24d::env_w1w3_p24d_mode() != 0 &&
                ds41::prefill_moe_tma::env_moe_tma_w1w3_mode() != 0 &&
                p24d::use_sized_queues(M, I_rank, p16a_work_cap_, false, ds41::p37b::ced_sized_w1w3()) &&
                p24d::can_use_w1w3_p24d(M, H, I_rank, lw.experts.tma_w1w3_valid, false, 1,
                    reinterpret_cast<uintptr_t>(d_act_fp8_), reinterpret_cast<uintptr_t>(d_act_scale_),
                    d_p16a_work_items_ && d_p16a_num_work_, p16a_work_cap_));
            if (sized) {
                if (block_experts && use_ced_w2_p24b) ++last_prefill_diag_.block_p24d;
                p24d::rt_p24d_build_work_96_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                    d_expert_offs_, num_active, p24d::compute_n_tiles_192(I_rank), p16a_work_cap_, false,
                    static_cast<p24d::P24dWorkItem*>(d_p16a_work_items_), d_p16a_num_work_, true, cutoff,
                    d_moe_sparse_ei_, d_moe_num_sparse_, d_moe_work_ctr_ + 28, p24d::env_w1w3_p24d_grp());
            } else {
                rt_moe_split_sparse_dense_w1w3_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                    d_expert_offs_, num_active, mapped, 128, 4096,
                    d_moe_sparse_ei_, d_moe_num_sparse_,
                    d_moe_dense_tile_ei_, d_moe_dense_tile_moff_, d_moe_num_dense_tiles_,
                    d_moe_work_ctr_ + 28);
            }
            if (!check_cuda(ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                    d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    d_moe_act_fp8_, d_moe_act_sc_, M, H, I_rank, sm_count_,
                    d_moe_num_sparse_, d_moe_work_ctr_ + 28, stream_, -1, d_moe_sparse_ei_),
                    "run_moe_sublayer sparse w1w3", err_out)) {
                return false;
            }
            if (sized) {
                p24d::launch_prefill_moe_w1w3_p24d(
                    d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    num_active, d_p16a_work_items_, d_p16a_num_work_, p16a_work_cap_, M,
                    lw.experts.d_w1_tmaps, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_tmaps, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    lw.experts.w1_stack_tmap, lw.experts.w3_stack_tmap, lw.experts.w1w3_stack_valid,
                    d_moe_act_fp8_, d_moe_act_sc_, H, I_rank, stream_, nullptr, 0, 0, 0, true, true, cutoff);
            } else {
                const int max_dt = std::min(4096, std::max(1, (M * kTopK) / (mapped + 1) + 32));
                rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I_rank / 96, max_dt), 384, 57344, stream_>>>(
                    d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    d_moe_dense_tile_ei_, d_moe_dense_tile_moff_, d_moe_num_dense_tiles_,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
            }
        } else if (use_w1w3_m96) {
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
            // Width 768 takes P24D below its automatic minimum too, the other W1/W3 kernels are not tested there.
            const bool use_tma_w1w3_sb = tiled_768 || ds41::prefill_moe_tma::can_use_moe_tma_w1w3(
                M, H, I_rank, lw.experts.tma_w1w3_valid, use_w2_zipf,
                ds41::prefill_moe_tma::env_moe_tma_w1w3_mode(),
                reinterpret_cast<uintptr_t>(d_act_fp8_), reinterpret_cast<uintptr_t>(d_act_scale_),
                a4_m_tile);
            const bool use_p16a_sb = !use_tma_w1w3_sb && env_prefill_w1w3_p16a() && !use_w2_zipf &&
                                     ((H & 127) == 0) && ((I_rank % 96) == 0) &&
                                     (d_p16a_work_items_ != nullptr) && (d_p16a_num_work_ != nullptr);
            if (use_tma_w1w3_sb) {
                if (tiled_768 || ds41::prefill_w1w3_p24d::can_use_w1w3_p24d(
                        M, H, I_rank, lw.experts.tma_w1w3_valid, use_w2_zipf,
                        ds41::prefill_w1w3_p24d::env_w1w3_p24d_mode(),
                        reinterpret_cast<uintptr_t>(d_act_fp8_), reinterpret_cast<uintptr_t>(d_act_scale_),
                        (d_p16a_work_items_ != nullptr && d_p16a_num_work_ != nullptr), p16a_work_cap_)) {
                    ds41::prefill_w1w3_p24d::launch_prefill_moe_w1w3_p24d(
                        d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                        num_active, d_p16a_work_items_, d_p16a_num_work_, p16a_work_cap_, M,
                        lw.experts.d_w1_tmaps, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                        lw.experts.d_w3_tmaps, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                        lw.experts.w1_stack_tmap, lw.experts.w3_stack_tmap, lw.experts.w1w3_stack_valid,
                        d_moe_act_fp8_, d_moe_act_sc_, H, I_rank, stream_);
                } else {
                    ds41::prefill_moe_tma::launch_prefill_moe_w1w3_tma(
                        d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, max_tiles, a4_m_tile,
                        lw.experts.d_w1_tmaps, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                        lw.experts.d_w3_tmaps, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                        lw.experts.w1_stack_tmap, lw.experts.w3_stack_tmap, lw.experts.w1w3_stack_valid,
                        d_moe_act_fp8_, d_moe_act_sc_, H, I_rank, stream_);
                }
            } else if (use_p16a_sb) {
                const int n_tiles = I_rank / 96;
                const int max_work = std::min(p16a_work_cap_, max_tiles * n_tiles);
                auto* witems = static_cast<Ds41P16aWorkItem*>(d_p16a_work_items_);
                rt_p16a_build_expert_work_kernel<<<1, 1, 0, stream_>>>(
                    d_expert_offs_, num_active, a4_m_tile, n_tiles, p16a_work_cap_,
                    witems, d_p16a_num_work_);
                if (a4_m_tile == 64) {
                    rt_prefill_moe_w1w3_p16a_kernel<64, false>
                        <<<max_work, 384, ds41_w1w3_p16a_dyn_smem_bytes<64>(), stream_>>>(
                        d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                        lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                        d_moe_act_fp8_, d_moe_act_sc_, H, I_rank, witems, d_p16a_num_work_);
                } else {
                    rt_prefill_moe_w1w3_p16a_kernel<128, false>
                        <<<max_work, 384, ds41_w1w3_p16a_dyn_smem_bytes<128>(), stream_>>>(
                        d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                        lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                        d_moe_act_fp8_, d_moe_act_sc_, H, I_rank, witems, d_p16a_num_work_);
                }
            } else if (a4_m_tile == 64) {
                rt_prefill_moe_w1w3_a4_opt_kernel<64><<<dim3(I_rank / 96, max_tiles), 384, 40960, stream_>>>(
                    d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
            } else {
                rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I_rank / 96, max_tiles), 384, 57344, stream_>>>(
                    d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
            }
        } else if (a4_m_tile == 64) {
            rt_moe_prefill_w1w3_a4_kernel<64><<<dim3(I_rank / 96, max_tiles), 384, 40960, stream_>>>(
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
        if (op_prof_) prof_end(op_prof_->moe_routed_w1w3_ms);

        // Rebuild canonical ascending-ei tile table for persistent ticket-ordered W2 whenever
        // W1W3 used M_TILE=96 or Zipf interleaving (ascending ei guarantees 100% deadlock-free slot 0..5 order!).
        if (use_w1w3_m96 || use_w2_zipf || (one_w2 && !tp2_group_.on)) { // groups build one table each, below
            rt_moe_build_tiles_seq_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                d_expert_offs_, d_num_active_, a4_m_tile, 4096,
                d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_);
        }

        // Finish Shared W2 fallback if not fused above, or wait on s_aux_ if WIDE_SH=1 (M <= 96)
        if (wide_sh) {
            prof_start();
            if (!check_cuda(cudaStreamWaitEvent(stream_, ev_shared_done_, 0), "wait shared W2 (A4)", err_out)) return false;
            if (op_prof_) prof_end(op_prof_->moe_shared_ms);
        } else if (run_shared && !shared_done) {
            prof_start();
            if (!check_cuda(launch_linear_fp8(d_shared_act_, d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, d_shared_out_, false,
                                              M, H, I_shared, 0, 0, stream_, force_prefill_kernels),
                            "run_moe_sublayer shared_w2 fallback", err_out)) {
                return false;
            }
            if (op_prof_) prof_end(op_prof_->moe_shared_ms);
        }

        // 4b. PATH C4-K128: K_STEP=128 Coalesced + Register-Hoisted Hybrid s2 Scales +
        //     L2-Hot Shared-Band + No-Fence-On-Slot5 + Backoff Ticket-Ordered Canonical W2!
        //     - nt_per_band = 4 (M<=4096) / 2 (M<=8192) -> <= 16.78 MB L2-resident (24 MB L2)!
        //     - Preserves 4-band (4 x 1280 cols) DS41_SP_W2_OVERLAP=1 contract 0-ULP bit-exact!
        prof_start();
        const int n_tiles256 = H / 256; // 20
        const bool use_w2_inplace = use_w2_opt && use_l2_shared_band;
        const int nt_per_band = (use_w2_inplace && M <= 1024) ? 10 : ((M <= 4096) ? 4 : ((M <= 8192) ? 2 : 1)); // <= 20.97 MB < 24 MB L2!
        const int sm_count = sm_count_;

        const int w2_l2_budget_mib = env_w2_l2_budget_mib();
        int num_sp_bands = 4;
        if (w2_l2_budget_mib > 0) {
            const size_t budget_bytes = static_cast<size_t>(w2_l2_budget_mib) * 1024u * 1024u;
            static constexpr int kCandBands[] = {4, 5, 10};
            num_sp_bands = 10;
            for (int cb : kCandBands) {
                if ((n_tiles256 % cb) == 0) {
                    const int cols = (n_tiles256 / cb) * 256;
                    if (static_cast<size_t>(M) * static_cast<size_t>(cols) * sizeof(float) <= budget_bytes) {
                        num_sp_bands = cb;
                        break;
                    }
                }
            }
            if ((n_tiles256 % num_sp_bands) != 0) num_sp_bands = 4;
        }
        const bool do_sp_w2_overlap =
            sp_active && !sp_cyclic4 && (sp_bf16_dst == d_sub_out_bf16_) && sp_w2_overlap_env && comm_.sp_w2_overlap_enabled &&
            (comm_stream_ != nullptr) && ((n_tiles256 % num_sp_bands) == 0) && (num_sp_bands <= kMaxSpW2Bands);

        const bool use_p16b_inband_sh = ds41::prefill_p16b::env_prefill_inband_shared_w2();
        const bool use_p16b_discard   = ds41::prefill_p16b::env_w2_band_discard_l2();
        const bool do_direct_mr_tx = direct_mr_plan.valid && !use_w2_p15l_l2pin;
        if (one_w2 && !do_direct_mr_tx) {
            if (err_out) *err_out = "DS41_TP2_PREFILL_ONE_W2: layer " + std::to_string(layer_id) + " has no band loop";
            return false;
        }
        if (last_prefill_diag_.pp_mode == 0 && sp_active && M == last_prefill_diag_.ma) {
            last_prefill_diag_.m1_dmr_valid = do_direct_mr_tx ? 1 : 0;
        }
        const int w2_overlap_sm_reserve = ds41::prefill_p16b::env_w2_overlap_sm_reserve(do_direct_mr_tx);

        // When DS41_PREFILL_INBAND_SHARED_W2=1 (default ON), run shared_w2 IN-BAND per
        // L2-hot sub-band (<= 16 MiB, c_evict_last=true) instead of materializing 335.5 MB d_shared_out_!
        const bool shared_precomputed_for_overlap =
            (do_sp_w2_overlap || do_direct_mr_tx) && use_l2_shared_band && (d_shared_out_ != nullptr) && !use_p16b_inband_sh;
        if (shared_precomputed_for_overlap) {
            if (!check_cuda(launch_linear_fp8_prequant(
                    d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, d_shared_out_, /*out_bf16=*/false,
                    M, H, I_shared, 0, 0, stream_,
                    1, 0, 0, 0, 0, 0, nullptr, nullptr, /*c_evict_last=*/false, force_prefill_kernels),
                    "run_moe_sublayer precomputed shared_w2", err_out)) {
                return false;
            }
        }
        bool used_cyclic_out_band = false;
        size_t cyclic_out_band_bytes = 0u;

        auto launch_c4_band = [&](int nt0, int cur_nt, float* d_dst_f32, int out_stride, int out_cbase, uint32_t* ctr_ptr, int band_sm_count) -> bool {
            const int dst_stride_eff = (out_stride > 0) ? out_stride : H;
            const bool band_sh_inline = use_l2_shared_band && !shared_precomputed_for_overlap;
            if (band_sh_inline) {
                float* sh_dst = (use_w2_inplace || use_w2_p15l_l2pin)
                    ? (d_dst_f32 + (nt0 * 256 - out_cbase))
                    : d_moe_out_band_;
                const int sh_c_stride = (use_w2_inplace || use_w2_p15l_l2pin) ? dst_stride_eff : (cur_nt * 256);
                if (!check_cuda(launch_linear_fp8_prequant(
                        d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, sh_dst, false,
                        M, cur_nt * 256, I_shared, nt0 * 256, 0, stream_,
                        1, 0, 0, sh_c_stride, 0, 0, nullptr, nullptr, /*c_evict_last=*/true, force_prefill_kernels),
                        "run_moe_sublayer c4 inline shared_w2", err_out)) {
                    return false;
                }
            }
            const float* sh_ptr = (run_shared && !band_sh_inline) ? d_shared_out_ : nullptr;
            if (use_w2_p15l_l2pin) {
                // Hardware Persisting L2 Pinning (up to 18 MiB on GB10) + batched fence.acq_rel.gpu!
                // - When destination band itself is contiguous and fits in persisting L2 (<= 18 MiB), pin d_dst_f32 in-place.
                // - When M < 16384 and in-place already fits in 24 MiB L2 (nt_group <= 16 MiB), stay INPLACE_DST=true
                //   (batched fence.acq_rel.gpu, avoiding extra 2x DRAM round-trip + keeping full 24 MiB L2 for act_fp8/shared!).
                // - When M >= 16384 (strided d_dst_f32 >= 320 MiB overflows L2), pin contiguous cyclic d_moe_out_band_ (16 MiB)!
                const size_t dst_band_bytes = static_cast<size_t>(M) * static_cast<size_t>(dst_stride_eff) * sizeof(float);
                const bool pin_inplace =
                    use_w2_inplace && (dst_stride_eff == cur_nt * 256) && (dst_band_bytes <= l2_persist_max_bytes_);
                const bool use_cyclic_pin = !pin_inplace && (!use_w2_inplace || M >= 16384);
                if (pin_inplace) {
                    ensure_w2_l2_pin_limit(dst_band_bytes);
                    StreamL2PolicyGuard l2_pin(stream_, d_dst_f32, dst_band_bytes,
                                               l2_persist_cur_bytes_, l2_policy_max_win_bytes_);
                    if (a4_m_tile == 64) {
                        rt_prefill_moe_w2_p15l_ldmat_kernel<64, 256, true, false>
                            <<<band_sm_count, 512, ds41_w2_p15l_smem_bytes<64, 256, false>(), stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            d_expert_offs_, d_active_exp_,
                            d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                            H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline, cur_nt);
                    } else {
                        rt_prefill_moe_w2_p15l_ldmat_kernel<128, 256, true, false>
                            <<<band_sm_count, 512, ds41_w2_p15l_smem_bytes<128, 256, false>(), stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            d_expert_offs_, d_active_exp_,
                            d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                            H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline, cur_nt);
                    }
                } else if (!use_cyclic_pin) {
                    if (a4_m_tile == 64) {
                        rt_prefill_moe_w2_p15l_ldmat_kernel<64, 256, true, false>
                            <<<band_sm_count, 512, ds41_w2_p15l_smem_bytes<64, 256, false>(), stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            d_expert_offs_, d_active_exp_,
                            d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                            H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline, 0);
                    } else {
                        rt_prefill_moe_w2_p15l_ldmat_kernel<128, 256, true, false>
                            <<<band_sm_count, 512, ds41_w2_p15l_smem_bytes<128, 256, false>(), stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            d_expert_offs_, d_active_exp_,
                            d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                            H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline, 0);
                    }
                } else {
                    const int grp = std::min(4, ds41_w2_p15l_nt_group(M, cur_nt, 256, 0));
                    const size_t band_pin_bytes = static_cast<size_t>(M) * static_cast<size_t>(grp) * 256u * sizeof(float);
                    used_cyclic_out_band = true;
                    if (band_pin_bytes > cyclic_out_band_bytes) cyclic_out_band_bytes = band_pin_bytes;
                    ensure_w2_l2_pin_limit(band_pin_bytes);
                    StreamL2PolicyGuard l2_pin(stream_, d_moe_out_band_, band_pin_bytes,
                                               l2_persist_cur_bytes_, l2_policy_max_win_bytes_);
                    if (a4_m_tile == 64) {
                        rt_prefill_moe_w2_p15l_ldmat_kernel<64, 256, false, false>
                            <<<band_sm_count, 512, ds41_w2_p15l_smem_bytes<64, 256, false>(), stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            d_expert_offs_, d_active_exp_,
                            d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                            H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline, grp);
                    } else {
                        rt_prefill_moe_w2_p15l_ldmat_kernel<128, 256, false, false>
                            <<<band_sm_count, 512, ds41_w2_p15l_smem_bytes<128, 256, false>(), stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            d_expert_offs_, d_active_exp_,
                            d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                            H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline, grp);
                    }
                }
            } else if (use_w2_p13e) {
                if (use_w2_inplace) {
                    if (a4_m_tile == 64) {
                        rt_prefill_moe_w2_p13e_kernel<64, true><<<band_sm_count, 512, 49152, stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            d_expert_offs_, d_active_exp_,
                            d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                            H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline);
                    } else {
                        rt_prefill_moe_w2_p13e_kernel<128, true><<<band_sm_count, 512, 65536, stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            d_expert_offs_, d_active_exp_,
                            d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                            H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline);
                    }
                } else {
                    if (a4_m_tile == 64) {
                        rt_prefill_moe_w2_p13e_kernel<64, false><<<band_sm_count, 512, 49152, stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            d_expert_offs_, d_active_exp_,
                            d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                            H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline);
                    } else {
                        rt_prefill_moe_w2_p13e_kernel<128, false><<<band_sm_count, 512, 65536, stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            d_expert_offs_, d_active_exp_,
                            d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                            H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline);
                    }
                }
            } else if (use_w2_inplace) {
                if (a4_m_tile == 64) {
                    rt_prefill_moe_w2_c4_opt_kernel<64, true><<<band_sm_count, 512, 49152, stream_>>>(
                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                        d_expert_offs_, d_active_exp_,
                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                        sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                        H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline);
                } else {
                    rt_prefill_moe_w2_c4_opt_kernel<128, true><<<band_sm_count, 512, 65536, stream_>>>(
                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                        d_expert_offs_, d_active_exp_,
                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                        sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                        H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline);
                }
            } else if (use_w2_opt) {
                if (a4_m_tile == 64) {
                    rt_prefill_moe_w2_c4_opt_kernel<64, false><<<band_sm_count, 512, 49152, stream_>>>(
                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                        d_expert_offs_, d_active_exp_,
                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                        sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                        H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline);
                } else {
                    rt_prefill_moe_w2_c4_opt_kernel<128, false><<<band_sm_count, 512, 65536, stream_>>>(
                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                        d_expert_offs_, d_active_exp_,
                        d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                        sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                        H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline);
                }
            } else if (a4_m_tile == 64) {
                rt_moe_prefill_w2_c4_k128_kernel<64><<<band_sm_count, 512, 49152, stream_>>>(
                    d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                    d_expert_offs_, d_active_exp_,
                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                    sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                    H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline);
            } else {
                rt_moe_prefill_w2_c4_k128_kernel<128><<<band_sm_count, 512, 65536, stream_>>>(
                    d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                    d_expert_offs_, d_active_exp_,
                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                    sh_ptr, d_moe_out_band_, d_moe_ticket_, d_dst_f32, ctr_ptr,
                    H, nt0, cur_nt, out_stride, out_cbase, band_sh_inline);
            }
            return true;
        };

        if (do_direct_mr_tx) {
            // Producer-to-NIC Direct-MR W2 Slot-5 TX + In-Band L2-Hot shared_w2!
            //   - Slots 0..4 stay 100% inside contiguous `cudaMalloc` `d_moe_out_band_` (<= 16 MiB L2-hot).
            //   - Slot 5 writes remote quarters directly to registered `ring_tx` (deleting 503 MB/L stage copy!)
            //     and local quarter to compact `d_local_q_bd` (1/4 size!).
            //   - `w2_direct_mr_wait_reduce` writes directly into strided `d_sub_out_bf16_` (deleting band stitch!).
            // DS41_PREFILL_W2_GROUP: two passes over half the rows each, with bands twice as wide. One loop runs over the
            // bands of both, so the ring sees one row of packets as ever.
            const bool grouped     = one_w2 && tp2_group_.on;
            const auto& dmr_shape  = grouped ? tp2_group_.halves.bands[0] : direct_mr_plan;
            const int dmr_bands    = grouped ? tp2_group_.halves.packets() : dmr_shape.num_bands;
            const int dmr_tpb      = dmr_shape.tiles_per_band;
            const int dmr_bcols    = dmr_shape.band_cols;
            const int dmr_sub_nt   = dmr_shape.sub_nt;
            const int dmr_q_rows   = dmr_shape.q_rows;
            const size_t dmr_q_el  = dmr_shape.q_elems;
            const auto dmr_packet = [&](int b) -> ds41::w2_group::Packet {
                if (grouped) return tp2_group_.halves.packet(b, H);
                return {&direct_mr_plan, 0, b, 0, M, 0, static_cast<size_t>(b) * dmr_q_el};
            };
            const auto dmr_reserve = [&](int b, uint32_t desc, cudaStream_t stream, bool ahead) -> bool {
                const auto k = dmr_packet(b);
                float* const own = d_moe_out + k.at; // what this rank keeps
                return ahead ? comm_.w2_direct_mr_reserve_tx_ahead(desc, k.plan->q_elems, k.plan->pad_zero_start_elem,
                                                                   k.plan->pad_zero_count, own, stream, k.plan->pad_rank_mask, 2ull)
                             : comm_.w2_direct_mr_reserve_tx(desc, k.plan->q_elems, k.plan->pad_zero_start_elem,
                                                             k.plan->pad_zero_count, own, stream, k.plan->pad_rank_mask);
            };
            // `band_slot` < 0: the coupled loop, which names the band by its distance to the newest one.
            const auto dmr_reduce = [&](int b, uint64_t seq_lag, int band_slot) -> bool {
                const auto k = dmr_packet(b);
                float* const own = d_moe_out + k.at; // what this rank keeps
                uint16_t* const dst = reinterpret_cast<uint16_t*>(sp_bf16_dst);
                const int col0 = k.band * dmr_bcols;
                if (grouped) {
                    return comm_.w2_direct_mr_wait_reduce_to_rows(own, dst, {tp2_group_tab_.own + k.own_row, {}, {}}, k.plan->q_elems, H, dmr_bcols, col0,
                                                                  comm_stream_, seq_lag, band_slot);
                }
                return band_slot >= 0
                    ? comm_.w2_direct_mr_wait_reduce_band(own, dst, nullptr, k.plan->q_elems, H, dmr_bcols, col0, 0,
                                                          comm_stream_, static_cast<uint32_t>(band_slot))
                    : comm_.w2_direct_mr_wait_reduce(own, dst, nullptr, k.plan->q_elems, H, dmr_bcols, col0, 0,
                                                     comm_stream_, seq_lag);
            };
            const int overlap_sm_count = std::max(1, sm_count - w2_overlap_sm_reserve);
            const bool band_sh_inline = use_l2_shared_band && !shared_precomputed_for_overlap;
            const float* sh_ptr = (run_shared && !band_sh_inline) ? d_shared_out_ : nullptr;
            const auto* ring_ds = static_cast<const ds41::comm::GpuRingDevState*>(comm_.w2_direct_mr_ring_ds);

            int ctr_idx = 0;

            const int dmr_c4_off   = direct_mr_plan.c4_trim_off;
            const bool dmr_lag1 =
                (dmr_bands >= 2) &&
                (dmr_q_el * sizeof(float) > comm_.w2_direct_mr_pairwise_min_bytes);
            const bool use_ced_w2_p18b =
                (!use_ced_w2_p24b) &&
                sp_cyclic4 && (dmr_c4_off >= 0) && (d_moe_sparse_ei_ != nullptr) && (d_shared_out_ != nullptr) &&
                ds41::ced_w2_p18b::should_use_ced_w2_stream_p18b(
                    M, H, I_rank, dmr_bcols, cfg_.max_batch_tokens,
                    ds41::ced_w2_p18b::env_ced_w2_stream_p18b(),
                    ds41::ced_w2_p18b::env_ced_w2_stream_min_m(),
                    ds41::ced_w2_p18b::env_ced_w2_stream_max_m());
            const int ced_sub_cols = use_ced_w2_p18b
                ? ds41::ced_w2_p18b::select_slot_sub_cols(M, cfg_.max_batch_tokens, dmr_bcols)
                : 0;
            const int ced_max_dt = use_ced_w2_p18b
                ? std::min(4096, std::max(1, (M * kTopK) / 33 + 64))
                : 0;
            const bool pair_m32 = use_ced_w2_p24b &&
                ds41::p37b::enabled("DS41_CED_W2_P24B_PAIR_M32", true);
            if (!use_ced_w2_p24b &&
                !check_cuda(cudaMemsetAsync(d_moe_work_ctr_, 0, 32 * sizeof(uint32_t), stream_),
                            "sb dmr work_ctr memset", err_out)) {
                return false;
            }
            if (use_ced_w2_p24b) {
                if (block_experts) ++last_prefill_diag_.block_p24b;
                rt_moe_build_tiles_seq_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                    d_expert_offs_, d_num_active_,
                    ds41::ced_w2_p24b::task_rows(pair_m32), 4096,
                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, d_moe_work_ctr_);
            } else if (use_ced_w2_p18b) {
                rt_moe_split_sparse_dense_w1w3_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                    d_expert_offs_, num_active, 32, 128, 4096,
                    d_moe_sparse_ei_, d_moe_num_sparse_,
                    d_moe_dense_tile_ei_, d_moe_dense_tile_moff_, d_moe_num_dense_tiles_,
                    d_moe_work_ctr_ + 28);
            }
            const bool use_tma_w2_sb = (!use_ced_w2_p18b && a4_m_tile == 128) && ds41::prefill_moe_tma::can_use_moe_tma_w2(
                M, H, I_rank, a4_m_tile, lw.experts.tma_w2_valid,
                ds41::prefill_moe_tma::env_moe_tma_w2_mode(),
                reinterpret_cast<uintptr_t>(d_moe_act_fp8_));
            const bool use_p24a_sb = (!use_ced_w2_p18b && a4_m_tile == 128) &&
                                     ds41::prefill_p24a::env_w2_p24a_enabled() && !use_tma_w2_sb;
            // Both fused prefixes require the same aligned, in-band FP8 inputs.
            const bool can_fuse_sh = ds41::prefill_p24a::can_use_w2_p24a_fused_shared(
                use_ced_w2_p24b || use_p24a_sb,
                use_ced_w2_p24b ? ds41::ced_w2_p24b::env_p42d_fuse_shared()
                                 : ds41::prefill_p24a::env_w2_p24a_fused_shared(),
                run_shared, band_sh_inline, (sh_ptr != nullptr), 0,
                M, H, I_shared, lw.shared_w2.rows, lw.shared_w2.cols,
                reinterpret_cast<uintptr_t>(d_shared_act_fp8_), reinterpret_cast<uintptr_t>(d_shared_act_sc_),
                ds41::dense_one::bits(lw.shared_w2.weight),
                reinterpret_cast<uintptr_t>(lw.shared_w2.scale), I_rank);
            const bool use_p24a_fused_sh = !use_ced_w2_p24b && can_fuse_sh;
            if (one_w2 && (!use_p24a_sb || !use_p24a_fused_sh)) { // no other kernel reads the pointers of the waves
                if (err_out) *err_out = "DS41_TP2_PREFILL_ONE_W2: layer " + std::to_string(layer_id) + " has no fused W2 kernel";
                return false;
            }
            if (!ds41::prefill_p24a::prefill_w2_width_ok(I_rank, use_p24a_sb)) {
                if (err_out) *err_out = "run_moe_sublayer: no tiled W2 kernel for expert width " + std::to_string(I_rank);
                return false;
            }
            // Nobody reads the input of the experts any more, so the new order of the small activations goes there.
            if (grouped && !tp2_w2_layer_.in_rows &&
                !check_cuda(ds41::w2_group::launch_shared_rows(tp2_group_.halves.layout, tp2_group_tab_, d_shared_act_fp8_,
                                                               d_shared_act_sc_, d_act_fp8_, d_act_scale_, I_shared, stream_),
                            "shared rows of the W2 groups", err_out)) {
                return false;
            }
            const bool use_p42d_fused_sh = use_ced_w2_p24b && can_fuse_sh;
            if (sp_cyclic4 && ds41::pp_prof::env_pp_profile_level() >= 2) {
                std::fprintf(stderr, "[ds41_pp_xray] rank=%d L=%d cyclic4 M=%d hybrid_w1w3=%d "
                             "dmr_w2=%s bands=%d cols=%d fuse_shared=%d\n", R, layer_id, M, int(use_p16h_hybrid_a4),
                             use_ced_w2_p24b ? "p24b" : use_ced_w2_p18b ? "p18b" :
                             use_p24a_sb ? "p24a" : use_tma_w2_sb ? "tma" : "p16b", dmr_bands, dmr_bcols,
                             int(use_p42d_fused_sh));
            }
            const int sb_decoupled_mode = ds41::prefill_p24a::env_w2_decoupled_tx_mode();
            const uint32_t sb_ring_slots = comm_.w2_direct_mr_ring_slots;
            if (one_w2) tp2_trace('W', layer_id, 0, 0, dmr_bands, true);
            const bool sb_use_decoupled_tx = ds41::prefill_p24a::can_use_w2_decoupled_tx_unified(
                ds41::prefill_p24a::env_w2_decoupled_tx_unified(),
                sb_decoupled_mode, /*resw2=*/false,
                dmr_shape.valid, dmr_bands, dmr_q_el * sizeof(float),
                comm_.w2_direct_mr_pairwise_min_bytes,
                static_cast<bool>(comm_.w2_direct_mr_signal_tx_decoupled) &&
                    static_cast<bool>(comm_.w2_direct_mr_wait_reduce_band),
                sb_ring_slots);
            const bool sb_decoupled_late_rx = sb_use_decoupled_tx && (sb_decoupled_mode >= 2);
            const bool use_p24a_early_res = !sb_use_decoupled_tx && ds41::prefill_p24a::can_use_p24a_early_reserve(
                ds41::prefill_p24a::env_w2_p24a_enabled(),
                ds41::prefill_p24a::env_w2_p24a_early_reserve(),
                static_cast<bool>(comm_.w2_direct_mr_reserve_tx_ahead), dmr_bands);
            const size_t p24a_acc_bytes =
                static_cast<size_t>(dmr_packet(0).rows) * static_cast<size_t>(std::min(dmr_tpb, dmr_sub_nt)) * 256u * sizeof(float);
            const auto p24a_l2 = (!use_ced_w2_p18b && ds41::prefill_p24a::env_w2_p24a_enabled())
                ? ds41::prefill_p24a::plan_p24a_l2_pin(
                      p24a_acc_bytes, l2_persist_cur_bytes_, l2_policy_max_win_bytes_,
                      ds41::prefill_p24a::env_w2_p24a_l2pin_mb())
                : ds41::prefill_p24a::P24aL2PinPlan{};

            struct SbDmrTxPoisonGuard {
                const std::function<void()>& poison;
                bool armed = false;
                ~SbDmrTxPoisonGuard() { if (armed && poison) poison(); }
            } sb_dmr_poison_guard{comm_.poison_ring, false};

            sb_dmr_poison_guard.armed = true;
            if (!sb_use_decoupled_tx) {
                // The pipelined W1/W3 kernel keeps every SM until it is done, so the reservation waits for the last wave.
                if (one_w2 && !order_w2_after_moe_ag()) return false;
                if (!dmr_reserve(0, 0u, comm_stream_, /*ahead=*/false) ||
                    !check_cuda(cudaEventRecord(sp_w2_tx_ev_[0], comm_stream_), "sp_w2_tx_ev[0] record", err_out)) {
                    if (err_out && err_out->empty()) *err_out = "Direct-MR W2 reserve_tx[0] failed";
                    return false;
                }
                if (use_p24a_early_res) {
                    if (!dmr_reserve(1, 1u, comm_stream_, /*ahead=*/true) ||
                        !check_cuda(cudaEventRecord(sp_w2_tx_ev_[1], comm_stream_), "sp_w2_tx_ev[1] ahead", err_out)) {
                        if (err_out && err_out->empty()) *err_out = "Direct-MR W2 reserve_tx_ahead[1] failed";
                        return false;
                    }
                }
            }
            {
            StreamL2PolicyGuard p24a_l2_guard(
                stream_,
                p24a_l2.active ? static_cast<void*>(d_moe_out_band_) : nullptr,
                p24a_l2.win_bytes, p24a_l2.pin_bytes, l2_policy_max_win_bytes_);
            for (int b = 0; b < dmr_bands; ++b) {
                const uint32_t bslot = sb_use_decoupled_tx
                    ? (static_cast<uint32_t>(b) % sb_ring_slots)
                    : static_cast<uint32_t>(b);
                const int band_sm = (b == 0) ? sm_count : overlap_sm_count;
                const auto packet = dmr_packet(b);
                float* d_local_q_b = d_moe_out + packet.at;
                const int nt_begin = packet.band * dmr_tpb;
                const int nt_end   = nt_begin + dmr_tpb;
                const uint32_t desc_idx = sb_use_decoupled_tx ? 0u : static_cast<uint32_t>(b);
                auto wait_band_tx = [&](const char* wait_tag) -> bool {
                    if (sb_use_decoupled_tx) {
                        if (!sb_decoupled_late_rx && b >= static_cast<int>(sb_ring_slots)) {
                            if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[bslot], 0),
                                            "sb wait rx_reuse_ev", err_out)) {
                                return false;
                            }
                        }
                        if (!dmr_reserve(b, 0u, stream_, /*ahead=*/false)) {
                            if (err_out && err_out->empty()) *err_out = "Direct-MR W2 Decoupled reserve_tx failed";
                            return false;
                        }
                        return true;
                    }
                    return check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[b], 0), wait_tag, err_out);
                };
                // In the trace x..y is the wait for a free send slot, y..x the band.
                auto prepare_band_tx = [&](const char* wait_tag) -> bool {
                    if (one_w2) tp2_trace('x', layer_id, 0, 0, b, true);
                    if (!wait_band_tx(wait_tag)) return false;
                    if (one_w2) tp2_trace('y', layer_id, 0, 0, b, true);
                    return true;
                };
                if (grouped && packet.band == 0) {
                    const int32_t* const starts = tp2_group_tab_.bounds + packet.group * kNumRoutedExperts;
                    rt_moe_build_tiles_seq_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                        starts, d_num_active_, a4_m_tile, 4096, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        nullptr, starts + kNumRoutedExperts);
                }
                if (use_ced_w2_p24b) {
                    const int band_c0 = b * dmr_bcols;
                    if (band_sh_inline && !use_p42d_fused_sh) {
                        if (!check_cuda(launch_linear_fp8_prequant(
                                d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, d_moe_out_band_, false,
                                M, dmr_bcols, I_shared, band_c0, 0, stream_,
                                1, 0, 0, dmr_bcols, 0, 0, nullptr, nullptr, /*c_evict_last=*/true, force_prefill_kernels),
                                "run_moe_sublayer dmr p24b inline shared_w2", err_out)) {
                            return false;
                        }
                    }
                    if (!prepare_band_tx("stream wait sp_w2_tx_ev p24b")) {
                        return false;
                    }
                    uint32_t* ctr_ptr = d_moe_work_ctr_ + (ctr_idx++);
                    auto launch_ced = [&](auto discard, auto pair, auto fuse) {
                        ds41::ced_w2_p24b::rt_ced_w2_direct_mr_p24b_kernel<
                            576, 2, 2, decltype(discard)::value, decltype(pair)::value, decltype(fuse)::value>
                            <<<band_sm * 3, 128, 0, stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            d_expert_offs_, d_active_exp_,
                            d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                            H, band_c0, dmr_bcols, band_sh_inline,
                            ring_ds, desc_idx, dmr_q_rows, dmr_c4_off,
                            ds41::ced_w2_p24b::SharedW2{d_shared_act_fp8_, d_shared_act_sc_,
                                                       lw.shared_w2.weight, lw.shared_w2.scale, M});
                    };
                    auto dispatch = [&](auto pair, auto fuse) {
                        if (use_p16b_discard) launch_ced(std::true_type{}, pair, fuse);
                        else launch_ced(std::false_type{}, pair, fuse);
                    };
                    if (use_p42d_fused_sh) {
                        if (pair_m32) dispatch(std::true_type{}, std::true_type{});
                        else dispatch(std::false_type{}, std::true_type{});
                    } else {
                        if (pair_m32) dispatch(std::true_type{}, std::false_type{});
                        else dispatch(std::false_type{}, std::false_type{});
                    }
                } else if (use_ced_w2_p18b && ced_sub_cols >= 256) {
                    const int band_c0 = b * dmr_bcols;
                    const int subs_per_band = dmr_bcols / ced_sub_cols;
                    for (int sb = 0; sb < subs_per_band; ++sb) {
                        const int sub_c0 = band_c0 + sb * ced_sub_cols;
                        const float* comb_sh_ptr = sh_ptr;
                        int comb_sh_stride = 0;
                        int comb_sh_cbase  = 0;
                        if (band_sh_inline) {
                            if (!check_cuda(launch_linear_fp8_prequant(
                                    d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, d_shared_out_, false,
                                    M, ced_sub_cols, I_shared, sub_c0, 0, stream_,
                                    1, 0, 0, ced_sub_cols, 0, 0, nullptr, nullptr, /*c_evict_last=*/true, force_prefill_kernels),
                                    "run_moe_sublayer dmr p18b inline shared_w2", err_out)) {
                                return false;
                            }
                            comb_sh_ptr    = d_shared_out_;
                            comb_sh_stride = ced_sub_cols;
                            comb_sh_cbase  = sub_c0;
                        }
                        uint32_t* ctr_ptr = d_moe_work_ctr_ + (ctr_idx++);
                        ds41::ced_w2_p18b::rt_ced_w2_sparse_slot_p18b_kernel<576, 2, 2>
                            <<<band_sm * 3, 128, 0, stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            d_expert_offs_, d_active_exp_, d_moe_sparse_ei_, d_moe_num_sparse_,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            d_moe_out_band_, ctr_ptr, H, sub_c0, ced_sub_cols);
                        ds41::ced_w2_p18b::rt_ced_w2_dense_slot_p18b_kernel<128, 256>
                            <<<dim3(ced_sub_cols / 256, ced_max_dt), 512, 65536, stream_>>>(
                            d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                            d_expert_offs_, d_active_exp_,
                            d_moe_dense_tile_ei_, d_moe_dense_tile_moff_, d_moe_num_dense_tiles_,
                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                            d_moe_out_band_, H, sub_c0, ced_sub_cols);
                        if (sb == 0) {
                            if (!prepare_band_tx("stream wait sp_w2_tx_ev p18b")) {
                                return false;
                            }
                        }
                        if (use_p16b_discard) {
                            ds41::ced_w2_p18b::rt_ced_w2_slot6_combine_p18b_kernel<true, true>
                                <<<M, ced_sub_cols / 4, 0, stream_>>>(
                                d_moe_out_band_, comb_sh_ptr, d_local_q_b,
                                M, H, sub_c0, ced_sub_cols, dmr_bcols, band_c0,
                                ring_ds, desc_idx, dmr_q_rows, dmr_c4_off,
                                comb_sh_stride, comb_sh_cbase);
                        } else {
                            ds41::ced_w2_p18b::rt_ced_w2_slot6_combine_p18b_kernel<true, false>
                                <<<M, ced_sub_cols / 4, 0, stream_>>>(
                                d_moe_out_band_, comb_sh_ptr, d_local_q_b,
                                M, H, sub_c0, ced_sub_cols, dmr_bcols, band_c0,
                                ring_ds, desc_idx, dmr_q_rows, dmr_c4_off,
                                comb_sh_stride, comb_sh_cbase);
                        }
                    }
                } else {
                for (int nt0 = nt_begin; nt0 < nt_end; nt0 += dmr_sub_nt) {
                    const int cur_nt = std::min(dmr_sub_nt, nt_end - nt0);
                    if (band_sh_inline && !use_p24a_fused_sh) {
                        if (!check_cuda(launch_linear_fp8_prequant(
                                d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, d_moe_out_band_, false,
                                M, cur_nt * 256, I_shared, nt0 * 256, 0, stream_,
                                1, 0, 0, cur_nt * 256, 0, 0, nullptr, nullptr, /*c_evict_last=*/true, force_prefill_kernels),
                                "run_moe_sublayer dmr inline shared_w2", err_out)) {
                            return false;
                        }
                    }
                    if (nt0 == nt_begin) {
                        if (!prepare_band_tx("stream wait sp_w2_tx_ev")) {
                            return false;
                        }
                    }
                    uint32_t* ctr_ptr = d_moe_work_ctr_ + (ctr_idx++);
                    if (one_w2 && tp2_w2_layer_.in_rows) {
                        if (!check_cuda(launch_tp2_rows_to_band({d_shared_out_, packet.rows, nt0 * 256, cur_nt * 256,
                                                                 nt0 * 256 - packet.band * dmr_bcols, dmr_bcols, packet.plan->q_rows,
                                                                 ring_ds, desc_idx, d_local_q_b,
                                                                 grouped ? tp2_group_tab_.old_of + packet.row0 : nullptr}, band_sm, stream_),
                                        "tp2 rows to band", err_out)) {
                            return false;
                        }
                    } else if (a4_m_tile == 64) {
                        if (use_p16b_discard) {
                            rt_prefill_moe_w2_p16b_kernel<64, false, true, true><<<band_sm, 512, 49152, stream_>>>(
                                d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                H, nt0, cur_nt, dmr_bcols, b * dmr_bcols, band_sh_inline, cur_nt,
                                ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, dmr_c4_off);
                        } else {
                            rt_prefill_moe_w2_p16b_kernel<64, false, true, false><<<band_sm, 512, 49152, stream_>>>(
                                d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                H, nt0, cur_nt, dmr_bcols, b * dmr_bcols, band_sh_inline, cur_nt,
                                ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, dmr_c4_off);
                        }
                    } else if (use_p24a_sb) {
                        const uint8_t* const* const w2_ptrs = one_w2 ? d_tp2_pf_slot_ptrs_ : lw.experts.d_w2_ptrs;
                        const uint8_t* const* const s2_ptrs = one_w2 ? d_tp2_pf_slot_ptrs_ + kNumRoutedExperts : lw.experts.d_s2_ptrs;
                        const uint32_t* const* const s2_offs = one_w2 ? nullptr : lw.experts.d_s2_offs;
                        const int32_t* const starts = grouped ? tp2_group_tab_.bounds + packet.group * kNumRoutedExperts : d_expert_offs_;
                        const int32_t* const ends   = grouped ? starts + kNumRoutedExperts : nullptr;
                        const int32_t* const w2_row = grouped ? tp2_group_tab_.row2 : d_expert_rows_;
                        const uint8_t* const w2_slot = grouped ? tp2_group_tab_.slot : d_pair_slot_;
                        const uint8_t* const sh_fp8 = (grouped ? d_act_fp8_ : d_shared_act_fp8_) + static_cast<size_t>(packet.row0) * I_shared;
                        const uint8_t* const sh_sc  = (grouped ? d_act_scale_ : d_shared_act_sc_) + static_cast<size_t>(packet.row0) * (I_shared / 32);
                        auto launch_p24a = [&](auto discard, auto fused, auto fresh, auto inter_w) {
                            constexpr bool kFused = decltype(fused)::value;
                            auto run = [&](auto tx, auto one_fence, auto... hints) { // a third argument: with L2 hints
                                rt_prefill_moe_w2_p24a_kernel<decltype(discard)::value, kFused, false, false, decltype(tx),
                                                             decltype(fresh)::value, decltype(one_fence)::value, false,
                                                             decltype(inter_w)::value, sizeof...(hints) != 0>
                                    <<<band_sm, 512, 65536, stream_>>>(
                                    d_moe_act_fp8_, d_moe_act_sc_, w2_row, w2_slot,
                                    starts, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    w2_ptrs, s2_ptrs, s2_offs,
                                    kFused ? nullptr : sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                    H, nt0, cur_nt, dmr_bcols, packet.band * dmr_bcols, !kFused && band_sh_inline, cur_nt,
                                    ring_ds, desc_idx, packet.plan->q_rows, 0, 0, 0, ends, packet.row0, packet.rows, dmr_c4_off, 0,
                                    kFused ? sh_fp8 : nullptr, kFused ? sh_sc : nullptr,
                                    kFused ? lw.shared_w2.weight : nullptr, kFused ? lw.shared_w2.scale : nullptr,
                                    kFused ? packet.rows : 0, 0, tiled_768 && ds41::p37b::reuse_w2_weights());
                            };
                            if constexpr (ds41::prefill_moe::tile_world(decltype(inter_w)::value) == 3) {
                                if (sp_cyclic4) return run(P24aCyclic3Tx{}, std::false_type{});
                            }
                            if constexpr (!decltype(fresh)::value) { // the variant that the ping-pong loop uses
                                if constexpr (tp2_w2_hints_v<decltype(discard)::value, kFused, false, decltype(inter_w)::value>) {
                                    if (one_w2 && tp2_w2_hints_) return run(P24aRawTx{}, std::true_type{}, std::true_type{});
                                }
                                if (one_w2 && tp2_w2_one_fence_) return run(P24aRawTx{}, std::true_type{});
                            }
                            run(P24aRawTx{}, std::false_type{});
                        };
                        ds41::prefill_p24a::dispatch_p24a_band(
                            use_p16b_discard, use_p24a_fused_sh, /*fresh=*/false, I_rank, launch_p24a);
                    } else {
                        if (use_p16b_discard) {
                            if (!use_tma_w2_sb || !ds41::prefill_moe_tma::launch_prefill_moe_w2_tma<false, true, true, 0>(
                                    d_moe_act_fp8_, d_moe_act_sc_, static_cast<size_t>(M) * kTopK,
                                    d_expert_rows_, d_pair_slot_, d_expert_offs_, d_active_exp_,
                                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_tmaps, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    lw.experts.w2_stack_tmap, lw.experts.w2_stack_valid,
                                    sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                    band_sm, H, nt0, cur_nt, dmr_bcols, b * dmr_bcols, band_sh_inline, cur_nt,
                                    ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, dmr_c4_off, stream_)) {
                                rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<band_sm, 512, 65536, stream_>>>(
                                    d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                    d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                    H, nt0, cur_nt, dmr_bcols, b * dmr_bcols, band_sh_inline, cur_nt,
                                    ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, dmr_c4_off);
                            }
                        } else {
                            if (!use_tma_w2_sb || !ds41::prefill_moe_tma::launch_prefill_moe_w2_tma<false, true, false, 0>(
                                    d_moe_act_fp8_, d_moe_act_sc_, static_cast<size_t>(M) * kTopK,
                                    d_expert_rows_, d_pair_slot_, d_expert_offs_, d_active_exp_,
                                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_tmaps, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    lw.experts.w2_stack_tmap, lw.experts.w2_stack_valid,
                                    sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                    band_sm, H, nt0, cur_nt, dmr_bcols, b * dmr_bcols, band_sh_inline, cur_nt,
                                    ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, dmr_c4_off, stream_)) {
                                rt_prefill_moe_w2_p16b_kernel<128, false, true, false><<<band_sm, 512, 65536, stream_>>>(
                                    d_moe_act_fp8_, d_moe_act_sc_, d_expert_rows_, d_pair_slot_,
                                    d_expert_offs_, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                    H, nt0, cur_nt, dmr_bcols, b * dmr_bcols, band_sh_inline, cur_nt,
                                    ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, dmr_c4_off);
                            }
                        }
                    }
                }
                }
                if (!check_cuda(cudaGetLastError(), "run_moe_sublayer W2 producer launch", err_out)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    return false;
                }
                if (sb_use_decoupled_tx) {
                    if (sb_decoupled_late_rx && b >= static_cast<int>(sb_ring_slots)) {
                        if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[bslot], 0),
                                        "sb wait late rx_reuse_ev", err_out)) {
                            return false;
                        }
                    }
                    if (b + 1 == dmr_bands && dmr_bands >= static_cast<int>(sb_ring_slots)) {
                        const uint32_t next_bslot = (bslot + 1u) % sb_ring_slots;
                        if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[next_bslot], 0),
                                        "sb wait tail rx_reuse_ev", err_out)) {
                            return false;
                        }
                    }
                    ++comm_seq_;
                    if (!comm_.w2_direct_mr_signal_tx_decoupled(packet.plan->q_elems, stream_, 0u, bslot)) {
                        if (err_out) *err_out = "Direct-MR W2 Decoupled signal_tx failed";
                        return false;
                    }
                    if (!check_cuda(cudaEventRecord(sp_w2_ev_[bslot], stream_), "sb dec w2_ev record", err_out) ||
                        !check_cuda(cudaStreamWaitEvent(comm_stream_, sp_w2_ev_[bslot], 0),
                                    "comm_stream wait sb dec w2_ev", err_out)) {
                        return false;
                    }
                    if (!dmr_reduce(b, 0ull, static_cast<int>(bslot))) {
                        if (err_out) *err_out = "Direct-MR W2 Decoupled wait_reduce_band failed";
                        return false;
                    }
                    if (!check_cuda(cudaEventRecord(sp_w2_tx_ev_[bslot], comm_stream_),
                                    "sb dec rx_reuse_ev record", err_out)) {
                        return false;
                    }
                    continue;
                }
                if (!check_cuda(cudaEventRecord(sp_w2_ev_[b], stream_), "sp_w2_ev dmr record", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(comm_stream_, sp_w2_ev_[b], 0), "comm_stream wait sp_w2_ev dmr", err_out)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    return false;
                }
                ++comm_seq_;
                if (!comm_.w2_direct_mr_signal_tx(packet.plan->q_elems, comm_stream_, desc_idx)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    if (err_out) *err_out = "Direct-MR W2 signal_tx failed";
                    return false;
                }
                if (use_p24a_early_res) {
                    if (b + 2 < dmr_bands) {
                        if (!dmr_reserve(b + 2, static_cast<uint32_t>(b + 2), comm_stream_, /*ahead=*/true) ||
                            !check_cuda(cudaEventRecord(sp_w2_tx_ev_[b + 2], comm_stream_), "sp_w2_tx_ev ahead", err_out)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            if (err_out && err_out->empty()) *err_out = "Direct-MR W2 reserve_tx_ahead failed";
                            return false;
                        }
                    }
                } else if (b + 1 < dmr_bands) {
                    if (!dmr_reserve(b + 1, static_cast<uint32_t>(b + 1), comm_stream_, /*ahead=*/false) ||
                        !check_cuda(cudaEventRecord(sp_w2_tx_ev_[b + 1], comm_stream_), "sp_w2_tx_ev record", err_out)) {
                        if (comm_.poison_ring) comm_.poison_ring();
                        if (err_out && err_out->empty()) *err_out = "Direct-MR W2 reserve_tx failed";
                        return false;
                    }
                }
                if (!dmr_lag1) {
                    if (!dmr_reduce(b, 0ull, -1)) {
                        if (comm_.poison_ring) comm_.poison_ring();
                        if (err_out) *err_out = "Direct-MR W2 wait_reduce failed";
                        return false;
                    }
                } else if (b > 0) {
                    if (!dmr_reduce(b - 1, 1ull, -1)) {
                        if (comm_.poison_ring) comm_.poison_ring();
                        if (err_out) *err_out = "Direct-MR W2 wait_reduce(lag1) failed";
                        return false;
                    }
                }
            }
            }
            if (dmr_lag1 && !sb_use_decoupled_tx) {
                if (!dmr_reduce(dmr_bands - 1, 0ull, -1)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    if (err_out) *err_out = "Direct-MR W2 wait_reduce(drain) failed";
                    return false;
                }
            }
            if (!check_cuda(cudaGetLastError(), "run_moe_sublayer_p16b_direct_mr", err_out)) {
                if (comm_.poison_ring) comm_.poison_ring();
                return false;
            }
            if (one_w2) tp2_trace('e', layer_id, 0, 0, dmr_bands, true); // e..c: from the last band of W2 to the last reduce
            if (!check_cuda(cudaEventRecord(sp_comm_done_ev_, comm_stream_), "sp_comm_done_ev dmr record", err_out) ||
                !check_cuda(cudaStreamWaitEvent(stream_, sp_comm_done_ev_, 0), "stream wait sp_comm_done_ev dmr", err_out)) {
                return false;
            }
            if (one_w2) tp2_trace('c', layer_id, 0, 0, dmr_bands, true);
            if (op_prof_) prof_end(op_prof_->moe_routed_w2_ms);
            if (!check_cuda(cudaGetLastError(), "run_moe_sublayer_p16b_direct_mr_done", err_out)) {
                return false;
            }
            sb_dmr_poison_guard.armed = false;
            if (one_w2 && !finish_tp2_one_w2(layer_id, M, err_out)) return false;
            one_w2_guard.rt = nullptr;
            return true;
        }
        if (do_sp_w2_overlap) {
            const int tiles_per_col_band = n_tiles256 / num_sp_bands; // 5 (4x1280), 4 (5x1024 @ 4K), or 2 (10x512 @ 8K)
            const int band_cols = tiles_per_col_band * 256;
            const int overlap_sm_count = std::max(1, sm_count - w2_overlap_sm_reserve);
            if (!check_cuda(cudaMemsetAsync(d_moe_work_ctr_, 0, 32 * sizeof(uint32_t), stream_),
                            "sb staged work_ctr memset", err_out)) {
                return false;
            }
            int ctr_idx = 0;
            // Interleave Band b W2 (Band 0 @ 48 SMs, Bands 1..N-1 @ 44 SMs) and Band b RS
            // inside the same loop so comm_stream_ immediately overlaps Band b RS with Band b+1 W2!
            // Generalized 16 MiB L2 W2 bands: 4x1280 (M<=3276), 5x1024 (M<=4096), 10x512 (M<=8192)!
            const bool w2_band_sublaunch = []() noexcept -> bool {
                const char* e = std::getenv("DS41_W2_BAND_SUBLAUNCH");
                return (e && e[0] != '\0' && std::atoi(e) != 0);
            }();
            const bool band_sh_inline_ovl = use_l2_shared_band && !shared_precomputed_for_overlap;
            const bool allow_single_band_launch =
                use_w2_inplace &&
                ((w2_band_sublaunch || band_sh_inline_ovl)
                     ? (tiles_per_col_band <= nt_per_band)
                     : (use_w2_p13e ? (tiles_per_col_band <= 5) : (tiles_per_col_band <= nt_per_band)));
            for (int b = 0; b < num_sp_bands; ++b) {
                const int band_sm = (b == 0) ? sm_count : overlap_sm_count;
                float* d_band_f32 = d_moe_out + static_cast<size_t>(b) * static_cast<size_t>(M_pad) * band_cols;
                const int nt_begin = b * tiles_per_col_band;
                const int nt_end   = nt_begin + tiles_per_col_band;
                if (allow_single_band_launch) {
                    // Single in-place band launch when p13e's internal adaptive nt_group
                    // handles L2 residency (nt_group=1 @ M=16K, 2 @ 8K, 3 @ 4K; 0.21 ms/L faster than sub-launch
                    // on GB10 silicon!), or when tiles_per_col_band <= nt_per_band!
                    if (!launch_c4_band(nt_begin, tiles_per_col_band, d_band_f32, band_cols, b * band_cols, d_moe_work_ctr_ + (ctr_idx++), band_sm)) {
                        return false;
                    }
                } else {
                    for (int nt0 = nt_begin; nt0 < nt_end; nt0 += nt_per_band) {
                        const int cur_nt = std::min(nt_per_band, nt_end - nt0);
                        if (!launch_c4_band(nt0, cur_nt, d_band_f32, band_cols, b * band_cols, d_moe_work_ctr_ + (ctr_idx++), band_sm)) {
                            return false;
                        }
                    }
                }
                if (!check_cuda(cudaGetLastError(), "run_moe_sublayer staged W2 producer launch", err_out)) {
                    return false;
                }
                if (M_pad > M) {
                    if (!check_cuda(cudaMemsetAsync(
                            d_band_f32 + static_cast<size_t>(M) * band_cols, 0,
                            static_cast<size_t>(M_pad - M) * band_cols * sizeof(float), stream_),
                            "run_moe_sublayer staged pad memset", err_out)) {
                        return false;
                    }
                }
                if (!check_cuda(cudaEventRecord(sp_w2_ev_[b], stream_), "sp_w2_ev record", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(comm_stream_, sp_w2_ev_[b], 0), "comm_stream wait sp_w2_ev", err_out)) {
                    return false;
                }
                __nv_bfloat16* d_band_bf16 = d_sub_out_band_bf16_ + static_cast<size_t>(b) * static_cast<size_t>(M_sp_stride) * band_cols;
                if (!run_sp_reducescatter_f32_to_bf16(
                        d_band_f32, d_band_bf16, static_cast<size_t>(M_pad) * band_cols, comm_stream_, err_out)) {
                    return false;
                }
                if (use_discard_l2) {
                    ds41::prefill_p15o::launch_p15o_discard_l2_range(
                        d_band_f32, static_cast<size_t>(M_pad) * static_cast<size_t>(band_cols) * sizeof(float), comm_stream_);
                }
            }
            if (use_discard_l2 && (used_cyclic_out_band || shared_precomputed_for_overlap)) {
                ds41::prefill_p15o::launch_p15o_discard_dead_moe_buffers(
                    used_cyclic_out_band ? d_moe_out_band_ : nullptr,
                    used_cyclic_out_band ? cyclic_out_band_bytes : 0u,
                    shared_precomputed_for_overlap ? d_shared_out_ : nullptr,
                    shared_precomputed_for_overlap ? (static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float)) : 0u,
                    nullptr, 0u,
                    stream_);
            }
            if (!check_cuda(cudaGetLastError(), "run_moe_sublayer_a4c4_sp_overlap", err_out)) return false;
            if (!check_cuda(cudaEventRecord(sp_comm_done_ev_, comm_stream_), "sp_comm_done_ev record", err_out) ||
                !check_cuda(cudaStreamWaitEvent(stream_, sp_comm_done_ev_, 0), "stream wait sp_comm_done_ev", err_out)) {
                return false;
            }
            rt_sp_stitch_nbands_bf16_kernel<<<dim3((H / 8 + 255) / 256, M_sp_stride), 256, 0, stream_>>>(
                d_sub_out_band_bf16_, d_sub_out_bf16_, M_sp_stride, band_cols, num_sp_bands);
            if (op_prof_) prof_end(op_prof_->moe_routed_w2_ms);
            return check_cuda(cudaGetLastError(), "rt_sp_stitch_nbands_bf16_kernel", err_out);
        }
        if (!check_cuda(cudaMemsetAsync(d_moe_work_ctr_, 0, 20 * sizeof(uint32_t), stream_),
                        "run_moe_sublayer a4c4 work_ctr memset", err_out)) {
            return false;
        }
        int ctr_idx = 0;
        for (int nt0 = 0; nt0 < n_tiles256; nt0 += nt_per_band) {
            const int cur_nt = std::min(nt_per_band, n_tiles256 - nt0);
            if (!launch_c4_band(nt0, cur_nt, d_moe_out, 0, 0, d_moe_work_ctr_ + (ctr_idx++), sm_count)) {
                return false;
            }
        }
        if (use_discard_l2) {
            const bool sh_dead_sep = run_shared && (!use_l2_shared_band || shared_precomputed_for_overlap) && (d_shared_out_ != nullptr);
            if (used_cyclic_out_band || sh_dead_sep) {
                ds41::prefill_p15o::launch_p15o_discard_dead_moe_buffers(
                    used_cyclic_out_band ? d_moe_out_band_ : nullptr,
                    used_cyclic_out_band ? cyclic_out_band_bytes : 0u,
                    sh_dead_sep ? d_shared_out_ : nullptr,
                    sh_dead_sep ? (static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float)) : 0u,
                    nullptr, 0u,
                    stream_);
            }
        }
        if (op_prof_) prof_end(op_prof_->moe_routed_w2_ms);

        if (!check_cuda(cudaGetLastError(), "run_moe_sublayer_a4c4", err_out)) return false;
        if (sp_active) {
            return finish_sp_moe_rs();
        }
        // Consumer (`rt_mhc_post_update*`) immediately rounds `d_moe_out` via `__floats2bfloat162_rn` -> 0-ULP BF16-AG exact!
        arm_next_layer_wait_l2pf();
        if (skip_allreduce) return true;
        ds41::mhc_behind_ar::ArOverlapArmGuard<cudaStream_t> ar_guard(
            &comm_.set_next_ar_overlap_fn, ar_overlap_fn ? *ar_overlap_fn : nullptr);
        return run_allreduce_f32(d_moe_out, static_cast<size_t>(M) * H, err_out, /*bf16_ag_exact=*/true, comm::RingArSite::Moe);
    }

    // 4. Decode / Small-M / Generic Exact-1214 MXFP8xMXFP4 W1+W3 + W2!
    prof_start();
    const int max_active = std::min(M * kTopK, kNumRoutedExperts);
    if (use_p13c_decode_moe) {
        // 0-ULP batch-invariant MoE kernels across M=1..640 (CUDA Graph safe for M<=96):
        //   - launch_decode_w1w3_p13c (k16seq for M=1; k32pp 512B burst for M=2..640)
        //   - launch_decode_w2_fused_combine_p13c (in-place ticket-ordered canonical combine directly into d_moe_out)
        const auto w2_path = ds41::moe_w2::w2_path(use_lpt_pair, use_wormhole_w2);
        if (!ds41::moe_w2::has_w2_kernel(w2_path, I_rank)) {
            if (err_out) {
                *err_out = std::string("run_moe_sublayer: the ") + ds41::moe_w2::w2_path_name(w2_path) +
                           " W2 has no kernel for expert width " + std::to_string(I_rank);
            }
            return false;
        }
        // A launcher without a kernel for the width launches nothing and only its return value says so.
        cudaError_t launch_err = cudaSuccess;
        auto launched = [&launch_err](cudaError_t e) { if (launch_err == cudaSuccess) launch_err = e; };
        if (M >= 128) {
            // rt_moe_pack_csr_scan_kernel (M>=128) does not reset d_moe_work_ctr_; zero slots [0, 1] explicitly!
            if (!check_cuda(cudaMemsetAsync(d_moe_work_ctr_, 0, 2 * sizeof(uint32_t), stream_),
                            "run_moe_sublayer p13c work_ctr memset", err_out)) {
                return false;
            }
        }
        if (use_wormhole_w2) {
            if (!comm_.wormhole_begin_op(M, wh_w2_high_m, /*use_pdl=*/false, stream_)) {
                if (err_out) *err_out = "TP4 Wormhole MoE W2 begin_op failed";
                return false;
            }
        }
        bool lpt_dmr_1w_armed = false;
        bool lpt_dmr_1w_use_rsag = false;
        if (use_lpt_pair) {
            ds41::decode_moe_lpt::LptDirectMrSink lpt_dmr_sink{};
            if (use_lpt_wormhole_2w) {
                lpt_dmr_sink.mode      = ds41::decode_moe_lpt::LptDirectMrMode::WORMHOLE_2WAVE;
                lpt_dmr_sink.ring_ctrl = static_cast<ds41::comm::GpuDirectRingControl*>(comm_.direct_mr_ring_ctrl_dev);
                lpt_dmr_sink.ring_ds   = static_cast<ds41::comm::GpuRingDevState*>(comm_.direct_mr_ring_dev_state);
                lpt_dmr_sink.wave_sync = static_cast<ds41::wormhole::WormholeSharedWaveSync*>(d_wormhole_wave_sync_);
                lpt_dmr_sink.flags     = comm_.direct_mr_ring_flags;
                lpt_dmr_sink.M         = M;
                lpt_dmr_sink.w0_cols   = lpt_wh_w0_cols;
            } else if (use_mesh3_2wave) {
                lpt_dmr_sink.mode      = ds41::decode_moe_lpt::LptDirectMrMode::MESH3_2WAVE;
                lpt_dmr_sink.ring_ctrl = static_cast<ds41::comm::GpuDirectRingControl*>(comm_.direct_mr_ring_ctrl_dev);
                lpt_dmr_sink.ring_ds   = static_cast<ds41::comm::GpuRingDevState*>(comm_.direct_mr_ring_dev_state);
                lpt_dmr_sink.wave_sync = static_cast<ds41::wormhole::WormholeSharedWaveSync*>(d_wormhole_wave_sync_);
                lpt_dmr_sink.flags     = comm_.direct_mr_ring_flags;
                lpt_dmr_sink.M         = M;
                lpt_dmr_sink.w0_cols   = ds41::tp3_moe_2wave::kW0Cols;
            } else if (comm_.decode_direct_mr_enabled && ds41::decode_moe_lpt::decode_direct_mr_enabled() &&
                       (H == ds41::comm::kRingWormholeHiddenSize) && tp_policy_.direct_mr &&
                       (comm_.direct_mr_ring_ctrl_dev != nullptr) &&
                       (comm_.direct_mr_ring_dev_state != nullptr) &&
                       static_cast<bool>(comm_.direct_mr_select_op) &&
                       static_cast<bool>(comm_.direct_mr_finish_allreduce_f32) &&
                       (!skip_allreduce || static_cast<bool>(comm_.direct_mr_finish_fused_mhc_epilogue))) {
                uint32_t dmr_op = 0u, dmr_flags = 0u;
                if (comm_.direct_mr_select_op(
                        static_cast<size_t>(M) * H, /*bf16_ag_exact=*/true, comm::RingArSite::Moe, dmr_op, dmr_flags)) {
                    lpt_dmr_1w_armed = true;
                    lpt_dmr_1w_use_rsag =
                        (dmr_op == static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND));
                    lpt_dmr_sink.mode      = ds41::decode_moe_lpt::LptDirectMrMode::DIRECT_MR_1WAVE;
                    lpt_dmr_sink.ring_ctrl = static_cast<ds41::comm::GpuDirectRingControl*>(comm_.direct_mr_ring_ctrl_dev);
                    lpt_dmr_sink.ring_ds   = static_cast<ds41::comm::GpuRingDevState*>(comm_.direct_mr_ring_dev_state);
                    lpt_dmr_sink.op        = static_cast<ds41::comm::GpuDirectRingOp>(dmr_op);
                    lpt_dmr_sink.flags     = dmr_flags |
                        p38a::preload_hint(M, skip_allreduce, ds41::pdl_epilogue::pdl_enabled_for_m(M));
                    lpt_dmr_sink.M         = M;
                }
            }
            // The input event forks s_aux_. Only W2 consumes its result.
            // Keep the fused path when there is no auxiliary work to hide.
            const bool split = wide_sh && ds41::decode_moe_lpt::lpt_split_shared_overlap_enabled();
            if (c1_moe_pdl_redasync_fatal_) {
                if (err_out) *err_out = "C1 MoE PDL red.async runtime poisoned after unrecoverable dispatch failure";
                return false;
            }
            ds41::decode_moe_lpt::LptPdlRedAsyncCtx pdl_ra{};
            if (split && c1_moe_pdl_redasync_ && s_w2_ != nullptr &&
                ev_shared_done_ != nullptr && layer_id >= 0 && layer_id < kNumLayers) {
                pdl_ra.s_w2         = s_w2_;
                pdl_ra.ev_csr_ready = ev_csr_ready_[static_cast<size_t>(layer_id)];
                pdl_ra.ev_sh_done   = ev_shared_done_;
                pdl_ra.ev_w1w3_pdl  = ev_w1w3_pdl_[static_cast<size_t>(layer_id)];
                pdl_ra.ev_w2_done   = ev_w2_done_[static_cast<size_t>(layer_id)];
                pdl_ra.fatal_out    = &c1_moe_pdl_redasync_fatal_;
            }
            const ds41::decode_moe_lpt::W2Rows prebound_w2_rows =
                (!weights_->nvme_offload_active() && layer_id >= 0 && layer_id < kNumLayers &&
                 lpt_w2_rows_cache_[layer_id].table != nullptr)
                    ? ds41::decode_moe_lpt::W2Rows(
                          lpt_w2_rows_cache_[layer_id].table,
                          lpt_w2_rows_cache_[layer_id].descriptors)
                    : ds41::decode_moe_lpt::W2Rows{};
            if (!ds41::decode_moe_lpt::launch_decode_moe_lpt_ordered(
                split, finish_shared,
                d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_pair_slot_,
                d_expert_offs_, d_active_exp_, num_active,
                lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                d_moe_act_fp8_, d_moe_act_sc_,
                run_shared ? d_shared_out_ : nullptr, d_moe_pair_out_, d_moe_out,
                d_moe_ticket_, d_moe_lpt_state_,
                M, H, I_rank, sm_count_, stream_, -1,
                /*d_shared_done_flag=*/nullptr,
                ds41::decode_moe_lpt::prompt_mode(extend_lpt,
                    ds41::decode_moe_lpt::decode_moe_lpt_fused_mode_env_default()),
                lpt_dmr_sink, -1, -1, -1, c1_opts, pdl_ra, prebound_w2_rows)) {
                if (c1_moe_pdl_redasync_fatal_) {
                    decode_graphs_.invalidate_all();
                }
                if (err_out && err_out->empty()) *err_out = "launch_decode_moe_lpt_ordered failed";
                return false;
            }
            // Keep the shared join and both projections together in the fused interval.
            if (op_prof_) prof_end(op_prof_->moe_combine_ms);
        } else {
            const bool use_p16h_hybrid_p13c =
                (!m192_on(m192::kOneW1W3, M, force_prefill_kernels, sp_active)) &&
                (!use_decode_moe_lpt_pre) && env_prefill_moe_hybrid_w1w3() && env_prefill_opt_enabled() &&
                (M >= 160 && M <= 2560) && shape_a4_ok && ((H & 1023) == 0) && (d_moe_sparse_ei_ != nullptr);
            if (use_decode_moe_lpt_pre) {
                launched(ds41::decode_moe_lpt::launch_decode_w1w3_lpt(
                    d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    d_moe_act_fp8_, d_moe_act_sc_, M, H, I_rank, sm_count_,
                    num_active, d_moe_work_ctr_ + 0, stream_, -1, extend_lpt));
            } else if (use_p16h_hybrid_p13c) {
                rt_moe_split_sparse_dense_w1w3_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                    d_expert_offs_, num_active, 16, 128, 4096,
                    d_moe_sparse_ei_, d_moe_num_sparse_,
                    d_moe_dense_tile_ei_, d_moe_dense_tile_moff_, d_moe_num_dense_tiles_,
                    d_moe_work_ctr_ + 0);
                launched(ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                    d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    d_moe_act_fp8_, d_moe_act_sc_, M, H, I_rank, sm_count_,
                    d_moe_num_sparse_, d_moe_work_ctr_ + 0, stream_, -1, d_moe_sparse_ei_));
                const int max_dt = std::min(4096, std::max(1, (M * kTopK) / 17 + 32));
                rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I_rank / 96, max_dt), 384, 57344, stream_>>>(
                    d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    d_moe_dense_tile_ei_, d_moe_dense_tile_moff_, d_moe_num_dense_tiles_,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
            } else {
                launched(ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                    d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                    d_moe_act_fp8_, d_moe_act_sc_, M, H, I_rank, sm_count_,
                    num_active, d_moe_work_ctr_ + 0, stream_));
            }
            // W2 would combine whatever activations the previous pass left behind.
            if (!check_cuda(launch_err, "run_moe_sublayer_p13c w1w3", err_out)) return false;
            if (op_prof_) prof_end(op_prof_->moe_routed_w1w3_ms);

            // Wait on overlapped Shared Expert (or run it serially) BEFORE fused-combine W2 reads d_shared_out_!
            prof_start();
            if (!finish_shared()) return false;
            if (op_prof_) prof_end(op_prof_->moe_shared_ms);

            prof_start();
            if (use_wormhole_w2) {
                auto* wh_ctrl = static_cast<ds41::comm::GpuDirectRingControl*>(comm_.wormhole_ring_ctrl_dev);
                const auto* wh_ds = static_cast<const ds41::comm::GpuRingDevState*>(comm_.wormhole_ring_dev_state);
                auto* wh_sync = static_cast<ds41::wormhole::WormholeSharedWaveSync*>(d_wormhole_wave_sync_);
                if (wh_w2_high_m) {
                    launched(ds41::wormhole::launch_decode_w2_wormhole_p15o<ds41::wormhole::WormholeTxLayout::WAVE_SUBQ_MAJOR>(
                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_, num_active,
                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                        d_expert_rows_, d_pair_slot_, run_shared ? d_shared_out_ : nullptr,
                        d_moe_out, d_moe_ticket_, d_moe_work_ctr_ + 1,
                        M, I_rank, H, sm_count_, stream_,
                        wh_ctrl, wh_ds, wh_sync, /*poll_shared_wave=*/false));
                } else {
                    launched(ds41::wormhole::launch_decode_w2_wormhole_p15o<ds41::wormhole::WormholeTxLayout::WAVE_MAJOR>(
                        d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_, num_active,
                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                        d_expert_rows_, d_pair_slot_, run_shared ? d_shared_out_ : nullptr,
                        d_moe_out, d_moe_ticket_, d_moe_work_ctr_ + 1,
                        M, I_rank, H, sm_count_, stream_,
                        wh_ctrl, wh_ds, wh_sync, /*poll_shared_wave=*/false));
                }
            } else {
                launched(ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                    d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_, num_active,
                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                    d_expert_rows_, d_pair_slot_, run_shared ? d_shared_out_ : nullptr,
                    d_moe_out, d_moe_ticket_, d_moe_work_ctr_ + 1,
                    M, I_rank, H, sm_count_, stream_,
                    -1, nullptr, nullptr));
            }
            if (op_prof_) prof_end(op_prof_->moe_routed_w2_ms);
        }

        launched(cudaGetLastError());
        if (!check_cuda(launch_err, "run_moe_sublayer_p13c", err_out)) return false;
        if (sp_active) {
            return finish_sp_moe_rs();
        }
        arm_next_layer_wait_l2pf(lpt_dmr_1w_armed ? p38a::Direct :
            ((use_lpt_wormhole_2w || use_mesh3_2wave || use_wormhole_w2) ? p38a::Waves : 0u));
        if (use_lpt_wormhole_2w || use_mesh3_2wave) {
            if (skip_allreduce) {
                if (wormhole_2wave_armed_out) *wormhole_2wave_armed_out = true;
                return true;
            }
            ds41::mhc_behind_ar::ArOverlapArmGuard<cudaStream_t> wh2_ar_guard(
                &comm_.set_next_ar_overlap_fn, ar_overlap_fn ? *ar_overlap_fn : nullptr);
            if (!comm_.wormhole_2wave_finish_allreduce_f32(d_moe_out, M, stream_)) {
                if (err_out) *err_out = use_mesh3_2wave ? "TP3 two-wave MoE AllReduce failed" : "TP4 Pass 17D 2-Wave Wormhole MoE LPT AllReduce failed";
                return false;
            }
            return true;
        }
        if (lpt_dmr_1w_armed) {
            return finish_direct_mr(lpt_dmr_1w_use_rsag, "TP4 Pass 17D Direct-MR 1-Wave MoE LPT AllReduce failed");
        }
        if (use_wormhole_w2) {
            if (skip_allreduce) {
                if (wormhole_armed_out) *wormhole_armed_out = true;
                if (wormhole_high_m_out) *wormhole_high_m_out = wh_w2_high_m;
                return true;
            }
            ds41::mhc_behind_ar::ArOverlapArmGuard<cudaStream_t> ar_guard(
                &comm_.set_next_ar_overlap_fn, ar_overlap_fn ? *ar_overlap_fn : nullptr);
            if (!comm_.wormhole_finish_allreduce_f32(d_moe_out, M, wh_w2_high_m, stream_)) {
                if (err_out) *err_out = "TP4 Wormhole MoE W2 AllReduce failed";
                return false;
            }
            return true;
        }
        if (skip_allreduce) return true;
        ds41::mhc_behind_ar::ArOverlapArmGuard<cudaStream_t> ar_guard(
            &comm_.set_next_ar_overlap_fn, ar_overlap_fn ? *ar_overlap_fn : nullptr);
        return run_allreduce_f32(d_moe_out, static_cast<size_t>(M) * H, err_out, /*bf16_ag_exact=*/true, comm::RingArSite::Moe);
    }
    // Every kernel below writes one d_moe_pair_out_ row per (token, expert) pair.
    if (static_cast<size_t>(M) * kTopK > moe_pair_out_rows_) {
        if (err_out) {
            *err_out = "run_moe_sublayer: M=" + std::to_string(M) + " needs more than the " +
                       std::to_string(moe_pair_out_rows_) + " allocated pair rows";
        }
        return false;
    }
    if (use_a4_w1w3_dec) {
        // Pass 7A-v3 M=17..96: Dynamic Work-Stealing Hoisted-Scale `dev_ld_u4_pol` Decode W1+W3 + W2!
        // M_SUB=1 (4 CTAs/SM) for M<=64 (avg m_cnt<=5.3 -> peak 240+ GB/s!), M_SUB=2 (3 CTAs/SM) for M>64!
        const int w1w3_ntiles = (I_rank + 31) / 32;
        if (M <= 64) {
            const int w1w3_grid = std::min(max_active * w1w3_ntiles, sm_count_ * 4);
            rt_moe_tc_decode_w1w3_kernel<1><<<w1w3_grid, 128, 0, stream_>>>(
                d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                d_moe_act_fp8_, d_moe_act_sc_, H, I_rank, num_active, d_moe_work_ctr_ + 0);
        } else {
            const int w1w3_grid = std::min(max_active * w1w3_ntiles, sm_count_ * 3);
            rt_moe_tc_decode_w1w3_kernel<2><<<w1w3_grid, 128, 0, stream_>>>(
                d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
                lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                d_moe_act_fp8_, d_moe_act_sc_, H, I_rank, num_active, d_moe_work_ctr_ + 0);
        }
        if (op_prof_) prof_end(op_prof_->moe_routed_w1w3_ms);
        prof_start();
        const int w2_ntiles = (H + 127) / 128;
        if (M <= 64) {
            const int w2_grid = std::min(max_active * w2_ntiles, sm_count_ * 4);
            rt_moe_tc_decode_w2_fast576_kernel<1><<<w2_grid, 128, 0, stream_>>>(
                d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_, num_active,
                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                d_moe_pair_out_, H, d_moe_work_ctr_ + 1);
        } else {
            const int w2_grid = std::min(max_active * w2_ntiles, sm_count_ * 3);
            rt_moe_tc_decode_w2_fast576_kernel<2><<<w2_grid, 128, 0, stream_>>>(
                d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_, num_active,
                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                d_moe_pair_out_, H, d_moe_work_ctr_ + 1);
        }
        if (op_prof_) prof_end(op_prof_->moe_routed_w2_ms);
    } else if (M >= 1 && M <= 96 && tc_dec) {
        // Pass 6C/7A-v3 M=1..16 (and generic I_rank M=17..96): Dynamic Work-Stealing Hoisted-Scale `dev_ld_u4_pol` MoE!
        const int w1w3_ntiles = (I_rank + 31) / 32;
        const int w1w3_grid = std::min(max_active * w1w3_ntiles, sm_count_ * 4);
        rt_moe_tc_decode_w1w3_kernel<1><<<w1w3_grid, 128, 0, stream_>>>(
            d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
            lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
            lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
            d_moe_act_fp8_, d_moe_act_sc_, H, I_rank, num_active, d_moe_work_ctr_ + 0);
        if (op_prof_) prof_end(op_prof_->moe_routed_w1w3_ms);
        prof_start();
        if (I_rank == 576 && ((H & 31) == 0)) {
            const int w2_ntiles = (H + 127) / 128;
            const int w2_grid = std::min(max_active * w2_ntiles, sm_count_ * 4);
            rt_moe_tc_decode_w2_fast576_kernel<1><<<w2_grid, 128, 0, stream_>>>(
                d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_, num_active,
                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                d_moe_pair_out_, H, d_moe_work_ctr_ + 1);
        } else if (I_rank <= 576) {
            rt_moe_tc_decode_w2_kernel<1><<<dim3((H + 63) / 64, max_active), 128, 0, stream_>>>(
                d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_,
                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                d_moe_pair_out_, I_rank, H);
        } else {
            rt_moe_exact1214_w2_kernel<1, 8><<<dim3((H + 255) / 256, max_active), 128, 0, stream_>>>(
                d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_,
                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                d_moe_pair_out_, I_rank, H);
        }
        if (op_prof_) prof_end(op_prof_->moe_routed_w2_ms);
    } else if (M <= 32) {
        // Fallback (DS41_TC_DECODE_GEMV=0): CUDA-core uint4 MXFP4 GEMV
        rt_moe_exact1214_w1w3_gemv_kernel<<<dim3((I_rank + 31) / 32, max_active), 128, 0, stream_>>>(
            d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
            lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
            lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
            d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
        if (op_prof_) prof_end(op_prof_->moe_routed_w1w3_ms);
        prof_start();
        rt_moe_exact1214_w2_gemv_kernel<<<dim3((H + 63) / 64, max_active), 128, 0, stream_>>>(
            d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_,
            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
            d_moe_pair_out_, I_rank, H);
        if (op_prof_) prof_end(op_prof_->moe_routed_w2_ms);
    } else if (M <= 96) {
        rt_moe_exact1214_w1w3_gemv_kernel<<<dim3((I_rank + 31) / 32, max_active), 128, 0, stream_>>>(
            d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
            lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
            lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
            d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
        if (op_prof_) prof_end(op_prof_->moe_routed_w1w3_ms);
        prof_start();
        if (I_rank <= 576) {
            rt_moe_exact1214_w2_resident_kernel<1, 8><<<dim3((H + 255) / 256, max_active), 128, 0, stream_>>>(
                d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_,
                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                d_moe_pair_out_, I_rank, H);
        } else {
            rt_moe_exact1214_w2_kernel<1, 8><<<dim3((H + 255) / 256, max_active), 128, 0, stream_>>>(
                d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_,
                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                d_moe_pair_out_, I_rank, H);
        }
        if (op_prof_) prof_end(op_prof_->moe_routed_w2_ms);
    } else if (M <= 512) {
        rt_moe_exact1214_w1w3_swiglu_quant_kernel<2, 8><<<dim3((I_rank + 63) / 64, max_active), 256, 0, stream_>>>(
            d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
            lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
            lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
            d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
        if (op_prof_) prof_end(op_prof_->moe_routed_w1w3_ms);
        prof_start();
        if (I_rank <= 576) {
            rt_moe_exact1214_w2_resident_kernel<2, 8><<<dim3((H + 255) / 256, max_active), 128, 0, stream_>>>(
                d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_,
                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                d_moe_pair_out_, I_rank, H);
        } else {
            rt_moe_exact1214_w2_kernel<2, 8><<<dim3((H + 255) / 256, max_active), 128, 0, stream_>>>(
                d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_,
                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                d_moe_pair_out_, I_rank, H);
        }
        if (op_prof_) prof_end(op_prof_->moe_routed_w2_ms);
    } else {
        rt_moe_exact1214_w1w3_swiglu_quant_kernel<4, 8><<<dim3((I_rank + 63) / 64, max_active), 256, 0, stream_>>>(
            d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
            lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
            lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
            d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
        if (op_prof_) prof_end(op_prof_->moe_routed_w1w3_ms);
        prof_start();
        if (I_rank <= 576) {
            rt_moe_exact1214_w2_resident_kernel<4, 8><<<dim3((H + 255) / 256, max_active), 128, 0, stream_>>>(
                d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_,
                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                d_moe_pair_out_, I_rank, H);
        } else {
            rt_moe_exact1214_w2_kernel<4, 8><<<dim3((H + 255) / 256, max_active), 128, 0, stream_>>>(
                d_moe_act_fp8_, d_moe_act_sc_, d_expert_offs_, d_active_exp_,
                lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                d_moe_pair_out_, I_rank, H);
        }
        if (op_prof_) prof_end(op_prof_->moe_routed_w2_ms);
    }

    // 5. Shared Expert: wait on s_aux_ if overlapped (WIDE_SH=1), else run serially on stream_!
    prof_start();
    if (!finish_shared()) return false;
    if (op_prof_) prof_end(op_prof_->moe_shared_ms);

    // 6. Lock-free canonical ascending-expert-ID gather-reduce + shared expert add (float4!)
    prof_start();
    rt_moe_canonical_combine_kernel<<<dim3((H / 4 + 255) / 256, M), 256, 0, stream_>>>(
        d_moe_pair_out_, d_tok_to_pairs_, run_shared ? d_shared_out_ : nullptr, d_moe_out, M, H);
    if (op_prof_) prof_end(op_prof_->moe_combine_ms);

    if (!check_cuda(cudaGetLastError(), "run_moe_sublayer", err_out)) return false;
    if (sp_active) {
        return finish_sp_moe_rs();
    }
    // Consumer (`rt_mhc_post_update*`) immediately rounds `d_moe_out` via `__floats2bfloat162_rn` -> 0-ULP BF16-AG exact!
    arm_next_layer_wait_l2pf();
    if (skip_allreduce) return true;
    ds41::mhc_behind_ar::ArOverlapArmGuard<cudaStream_t> ar_guard(
        &comm_.set_next_ar_overlap_fn, ar_overlap_fn ? *ar_overlap_fn : nullptr);
    return run_allreduce_f32(d_moe_out, static_cast<size_t>(M) * H, err_out, /*bf16_ag_exact=*/true, comm::RingArSite::Moe);
}

