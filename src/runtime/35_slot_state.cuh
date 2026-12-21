// src/runtime/35_slot_state.cuh — Parked-slot prefix checkpoint, restore, and hidden sampling
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/35_slot_state.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// Pass 5C Task D: Exact 0-ULP Parked-Slot Prefix Reuse Helpers
// ============================================================================

bool Ds41Tp4Runtime::checkpoint_slot_state(
    int slot_id,
    SlotStateCheckpoint& out_snap,
    std::string* err_out,
    bool resident_in_place
) {
    if (!initialized_ || slot_id < 0 || slot_id >= cfg_.max_slots) {
        if (err_out) *err_out = "Invalid runtime/slot_id in checkpoint_slot_state";
        return false;
    }
    // Mandatory Invariant 1 (17H.2): Flush any deferred DSpark SWA seed/commit BEFORE snapshotting/marking resident!
    if (has_pending_dspark_seed()) {
        if (!flush_pending_dspark_seed(err_out)) return false;
    }
    const int seq_len = kv_pool_.slot_seq_len(slot_id);
    const int n_layers = kv_pool_.num_layers();
    if (seq_len <= 0 || n_layers <= 0) {
        if (err_out) *err_out = "Slot has empty seq_len in checkpoint_slot_state";
        return false;
    }

    const size_t tap_elems = (d_slot_taps_ && dspark_num_taps_ > 0)
        ? (static_cast<size_t>(dspark_num_taps_) * kHiddenSize)
        : 0u;

    out_snap.seq_len = seq_len;
    out_snap.num_layers = n_layers;
    out_snap.num_taps = (tap_elems > 0u) ? dspark_num_taps_ : 0;
    for (int src = 0; src < kNumKvSources; ++src) {
        out_snap.comp_len[src] = kv_pool_.slot_comp_len(slot_id, src);
    }

    // Pass 17H.2: Zero-Copy In-Place Resident Finish (`ckpt 1`) Parking!
    // Permanent per-slot buffers (`d_win_ring`, `d_carry_*`, `d_slot_taps_`, `d_slot_last_hidden_`,
    // `d_dspark_win_kv_`) remain intact in GPU memory while the slot is parked -> 0 bytes D2H, 0 sync!
    if (resident_in_place) {
        sync_dspark_slot_state(slot_id);
        out_snap.resident_in_place = true;
        (void)out_snap.resident_meta.mark_resident(
            slot_id,
            kv_pool_.slot_reset_epoch(slot_id),
            seq_len,
            n_layers,
            out_snap.comp_len.data(),
            kNumKvSources);
        if (has_dspark() && dspark_win_valid_count_[static_cast<size_t>(slot_id)] > 0) {
            out_snap.dspark_num_layers      = weights_->dspark().num_layers;
            out_snap.dspark_win_last_pos    = dspark_win_last_pos_[static_cast<size_t>(slot_id)];
            out_snap.dspark_win_valid_count = dspark_win_valid_count_[static_cast<size_t>(slot_id)];
        } else {
            out_snap.dspark_num_layers      = 0;
            out_snap.dspark_win_last_pos    = -1;
            out_snap.dspark_win_valid_count = 0;
        }
        return true;
    }

    out_snap.resident_in_place = false;
    out_snap.resident_meta.invalidate();
    const size_t ring_elems = static_cast<size_t>(n_layers) * kSwaWindow * kHeadDim;
    const size_t carry_elems = static_cast<size_t>(3 * kHeadDim);
    out_snap.win_ring_bf16.resize(ring_elems);
    out_snap.carry_ckv.resize(carry_elems);
    out_snap.carry_cscore.resize(carry_elems);
    out_snap.taps_bf16.resize(tap_elems);
    out_snap.last_hidden_bf16.resize(static_cast<size_t>(kHiddenSize));

    const size_t ring_off = static_cast<size_t>(slot_id) * ring_elems;
    const size_t carry_off = static_cast<size_t>(slot_id) * carry_elems;
    if (!check_cuda(cudaMemcpyAsync(out_snap.win_ring_bf16.data(), kv_pool_.d_win_ring() + ring_off,
                                    ring_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_), "D2H ckpt ring", err_out) ||
        !check_cuda(cudaMemcpyAsync(out_snap.carry_ckv.data(), kv_pool_.d_carry_ckv() + carry_off,
                                    carry_elems * sizeof(float), cudaMemcpyDeviceToHost, stream_), "D2H ckpt carry_ckv", err_out) ||
        !check_cuda(cudaMemcpyAsync(out_snap.carry_cscore.data(), kv_pool_.d_carry_cscore() + carry_off,
                                    carry_elems * sizeof(float), cudaMemcpyDeviceToHost, stream_), "D2H ckpt carry_cscore", err_out) ||
        !check_cuda(cudaMemcpyAsync(out_snap.carry_pos.data(), kv_pool_.d_carry_pos() + static_cast<size_t>(slot_id) * 3u,
                                    3u * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "D2H ckpt carry_pos", err_out) ||
        !check_cuda(cudaMemcpyAsync(out_snap.last_hidden_bf16.data(),
                                    d_slot_last_hidden_ + static_cast<size_t>(slot_id) * kHiddenSize,
                                    static_cast<size_t>(kHiddenSize) * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream_), "D2H ckpt last_hidden", err_out)) {
        return false;
    }
    if (tap_elems > 0u) {
        if (!check_cuda(cudaMemcpyAsync(out_snap.taps_bf16.data(),
                                        d_slot_taps_ + static_cast<size_t>(slot_id) * tap_elems,
                                        tap_elems * sizeof(uint16_t),
                                        cudaMemcpyDeviceToHost, stream_), "D2H ckpt taps", err_out)) {
            return false;
        }
    }
    sync_dspark_slot_state(slot_id);
    if (has_dspark() && dspark_win_valid_count_[static_cast<size_t>(slot_id)] > 0) {
        const int n_mtp = weights_->dspark().num_layers;
        const size_t per_layer_elems = static_cast<size_t>(kSwaWindow) * kHeadDim;
        out_snap.dspark_num_layers = n_mtp;
        out_snap.dspark_win_last_pos = dspark_win_last_pos_[static_cast<size_t>(slot_id)];
        out_snap.dspark_win_valid_count = dspark_win_valid_count_[static_cast<size_t>(slot_id)];
        out_snap.dspark_win_kv_bf16.resize(static_cast<size_t>(n_mtp) * per_layer_elems);
        for (int m = 0; m < n_mtp; ++m) {
            if (!check_cuda(cudaMemcpyAsync(
                    out_snap.dspark_win_kv_bf16.data() + static_cast<size_t>(m) * per_layer_elems,
                    d_dspark_win_kv_[static_cast<size_t>(m)] + static_cast<size_t>(slot_id) * per_layer_elems,
                    per_layer_elems * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost, stream_), "D2H ckpt dspark_win_kv", err_out)) {
                return false;
            }
        }
    } else {
        out_snap.dspark_num_layers = 0;
        out_snap.dspark_win_last_pos = -1;
        out_snap.dspark_win_valid_count = 0;
        out_snap.dspark_win_kv_bf16.clear();
    }
    return check_cuda(cudaStreamSynchronize(stream_), "sync checkpoint_slot_state", err_out);
}

bool Ds41Tp4Runtime::restore_slot_state(
    int slot_id,
    const SlotStateCheckpoint& snap,
    std::string* err_out
) {
    if (!initialized_ || slot_id < 0 || slot_id >= cfg_.max_slots || !snap.valid()) {
        if (err_out) *err_out = "Invalid runtime/slot_id/snapshot in restore_slot_state";
        return false;
    }
    if (has_pending_dspark_seed()) {
        if (!flush_pending_dspark_seed(err_out)) return false;
    }
    if (auto* ps = h_c1_) ps->discard();
    if (snap.resident_in_place) {
        // Pass 17H.2: Zero-copy adopt of resident in-place parked slot (`ckpt 1`):
        // Verify `(slot_id, reset_epoch, committed_len, num_layers, comp_len[])` strictly -> 0 bytes H2D, 0 sync!
        std::array<int32_t, kNumKvSources> live_comp{};
        for (int src = 0; src < kNumKvSources; ++src) {
            live_comp[static_cast<size_t>(src)] = kv_pool_.slot_comp_len(slot_id, src);
        }
        if (!snap.resident_meta.can_adopt_zero_copy(
                slot_id,
                kv_pool_.slot_reset_epoch(slot_id),
                kv_pool_.slot_seq_len(slot_id),
                kv_pool_.num_layers(),
                live_comp.data(),
                kNumKvSources)) {
            if (err_out) {
                *err_out = "Stale or mismatched resident_in_place checkpoint in restore_slot_state";
            }
            return false;
        }
        sync_dspark_slot_state(slot_id);
        if (has_dspark() && snap.dspark_num_layers == weights_->dspark().num_layers &&
            snap.dspark_win_valid_count > 0 &&
            dspark_win_slot_epoch_[static_cast<size_t>(slot_id)] == snap.resident_meta.reset_epoch) {
            dspark_win_last_pos_[static_cast<size_t>(slot_id)]    = snap.dspark_win_last_pos;
            dspark_win_valid_count_[static_cast<size_t>(slot_id)] = snap.dspark_win_valid_count;
        } else if (!has_dspark() || snap.dspark_win_valid_count <= 0) {
            reset_dspark_window_slot(slot_id);
        }
        return true;
    }
    if (snap.num_layers != kv_pool_.num_layers() || snap.seq_len > kv_pool_.slot_seq_len(slot_id)) {
        if (err_out) *err_out = "Checkpoint geometry or seq_len mismatch in restore_slot_state";
        return false;
    }

    // 1. Truncate trailing compressed KV pages past `snap.seq_len` back to the free page pool
    if (!kv_pool_.truncate_slot(slot_id, snap.seq_len, stream_)) {
        if (err_out) *err_out = "truncate_slot failed in restore_slot_state";
        return false;
    }
    for (int src = 0; src < kNumKvSources; ++src) {
        kv_pool_.set_slot_comp_len(slot_id, src, snap.comp_len[src]);
    }
    kv_pool_.set_slot_seq_len(slot_id, snap.seq_len);

    // 2. Restore exact 128-slot SWA ring, 2:1 odd-token carry, taps, and last_hidden
    const size_t ring_elems = static_cast<size_t>(snap.num_layers) * kSwaWindow * kHeadDim;
    const size_t carry_elems = static_cast<size_t>(3 * kHeadDim);
    const size_t ring_off = static_cast<size_t>(slot_id) * ring_elems;
    const size_t carry_off = static_cast<size_t>(slot_id) * carry_elems;

    if (!check_cuda(cudaMemcpyAsync(kv_pool_.d_win_ring() + ring_off, snap.win_ring_bf16.data(),
                                    ring_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_), "H2D restore ring", err_out) ||
        !check_cuda(cudaMemcpyAsync(kv_pool_.d_carry_ckv() + carry_off, snap.carry_ckv.data(),
                                    carry_elems * sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D restore carry_ckv", err_out) ||
        !check_cuda(cudaMemcpyAsync(kv_pool_.d_carry_cscore() + carry_off, snap.carry_cscore.data(),
                                    carry_elems * sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D restore carry_cscore", err_out) ||
        !check_cuda(cudaMemcpyAsync(kv_pool_.d_carry_pos() + static_cast<size_t>(slot_id) * 3u, snap.carry_pos.data(),
                                    3u * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D restore carry_pos", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_slot_last_hidden_ + static_cast<size_t>(slot_id) * kHiddenSize,
                                    snap.last_hidden_bf16.data(),
                                    static_cast<size_t>(kHiddenSize) * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, stream_), "H2D restore last_hidden", err_out)) {
        return false;
    }
    if (d_slot_taps_ && snap.num_taps > 0 && snap.num_taps == dspark_num_taps_ &&
        snap.taps_bf16.size() == static_cast<size_t>(dspark_num_taps_) * kHiddenSize) {
        const size_t tap_elems = snap.taps_bf16.size();
        if (!check_cuda(cudaMemcpyAsync(d_slot_taps_ + static_cast<size_t>(slot_id) * tap_elems,
                                        snap.taps_bf16.data(),
                                        tap_elems * sizeof(uint16_t),
                                        cudaMemcpyHostToDevice, stream_), "H2D restore taps", err_out)) {
            return false;
        }
    }
    if (has_dspark() && snap.dspark_num_layers == weights_->dspark().num_layers &&
        snap.dspark_win_valid_count > 0 &&
        snap.dspark_win_kv_bf16.size() ==
            static_cast<size_t>(snap.dspark_num_layers) * kSwaWindow * kHeadDim) {
        const size_t per_layer_elems = static_cast<size_t>(kSwaWindow) * kHeadDim;
        for (int m = 0; m < snap.dspark_num_layers; ++m) {
            if (!check_cuda(cudaMemcpyAsync(
                    d_dspark_win_kv_[static_cast<size_t>(m)] + static_cast<size_t>(slot_id) * per_layer_elems,
                    snap.dspark_win_kv_bf16.data() + static_cast<size_t>(m) * per_layer_elems,
                    per_layer_elems * sizeof(uint16_t),
                    cudaMemcpyHostToDevice, stream_), "H2D restore dspark_win_kv", err_out)) {
                return false;
            }
        }
        dspark_win_slot_epoch_[static_cast<size_t>(slot_id)] = kv_pool_.slot_reset_epoch(slot_id);
        dspark_win_last_pos_[static_cast<size_t>(slot_id)] = snap.dspark_win_last_pos;
        dspark_win_valid_count_[static_cast<size_t>(slot_id)] = snap.dspark_win_valid_count;
    } else {
        reset_dspark_window_slot(slot_id);
    }
    return check_cuda(cudaStreamSynchronize(stream_), "sync restore_slot_state", err_out);
}

// DS41_PREFIX_RESUME (include/ds41_prefix_resume.hpp): turn a slot that holds exactly
// keep_len positions of shared donor pages (Ds41KvPool::share_prefix_pages) into the start
// state of a cone replay. Afterwards the slot holds exactly:
//   - compressed KV + index entries [0, keep_len) of all 4 sources (donor pages, read-only),
//   - zeroed SWA rings for all layers and empty 2:1 carries (as after a reset),
//   - seq_len = replay_start, no DSpark window, no spec snapshot, no fork,
//   - an armed redirect that keeps writes for [replay_start, keep_len) off the
//     donor pages until the first replay chunk has completed.
// Every rank executes this with identical arguments (rank 0 decides, CMD_ADOPT_PARKED).
bool Ds41Tp4Runtime::arm_prefix_resume(
    int slot_id,
    int replay_start,
    int keep_len,
    std::string* err_out
) {
    if (!initialized_ || slot_id < 0 || slot_id >= cfg_.max_slots) {
        if (err_out) *err_out = "Invalid runtime/slot_id in arm_prefix_resume";
        return false;
    }
    if (replay_start < 128 || keep_len <= replay_start || (replay_start % 128) != 0 || (keep_len % 128) != 0 ||
        keep_len != kv_pool_.slot_seq_len(slot_id)) {
        if (err_out) *err_out = "Invalid replay window in arm_prefix_resume";
        return false;
    }
    if (kv_pool_.has_active_fork()) {
        if (err_out) *err_out = "arm_prefix_resume with an active fork";
        return false;
    }
    if (has_pending_dspark_seed()) {
        if (!flush_pending_dspark_seed(err_out)) return false;
    }
    if (auto* ps = h_c1_) ps->discard();

    // 1. Drop compressed pages past keep_len (comp_len = keep_len / ratio per source).
    if (!kv_pool_.truncate_slot(slot_id, keep_len, stream_, /*device_committed=*/true)) {
        if (err_out) *err_out = "truncate_slot failed in arm_prefix_resume";
        return false;
    }
    for (int src = 0; src < kNumKvSources; ++src) {
        if (kv_pool_.slot_comp_len(slot_id, src) != keep_len / kKvCompressRatios[src]) {
            if (err_out) *err_out = "comp_len mismatch in arm_prefix_resume";
            return false;
        }
    }
    kv_pool_.set_slot_seq_len(slot_id, replay_start);

    // 2. Zero all 40 SWA rings and the 2:1 carries of this slot (carry_pos = -1).
    const size_t ring_elems = static_cast<size_t>(kv_pool_.num_layers()) * kSwaWindow * kHeadDim;
    const size_t carry_elems = static_cast<size_t>(3 * kHeadDim);
    if (!check_cuda(cudaMemsetAsync(kv_pool_.d_win_ring() + static_cast<size_t>(slot_id) * ring_elems, 0,
                                    ring_elems * sizeof(uint16_t), stream_), "resume zero ring", err_out) ||
        !check_cuda(cudaMemsetAsync(kv_pool_.d_carry_ckv() + static_cast<size_t>(slot_id) * carry_elems, 0,
                                    carry_elems * sizeof(float), stream_), "resume zero carry_ckv", err_out) ||
        !check_cuda(cudaMemsetAsync(kv_pool_.d_carry_cscore() + static_cast<size_t>(slot_id) * carry_elems, 0,
                                    carry_elems * sizeof(float), stream_), "resume zero carry_cscore", err_out) ||
        !check_cuda(cudaMemsetAsync(kv_pool_.d_carry_pos() + static_cast<size_t>(slot_id) * 3u, 0xFF,
                                    3u * sizeof(int32_t), stream_), "resume reset carry_pos", err_out)) {
        return false;
    }
    reset_dspark_window_slot(slot_id);

    // 3. Arm the write redirect (synchronizes the stream before uploading page ids).
    if (!kv_pool_.arm_resume_redirect(slot_id, replay_start, keep_len)) {
        if (err_out) *err_out = "arm_resume_redirect failed";
        return false;
    }
    return check_cuda(cudaStreamSynchronize(stream_), "sync arm_prefix_resume", err_out);
}

bool Ds41Tp4Runtime::vote_all_ranks(bool local_ok, bool* all_ok) {
    if (all_ok) *all_ok = false;
    const int W = weights_ ? weights_->world_size() : 1;
    if (W <= 1) {
        if (all_ok) *all_ok = local_ok;
        return true;
    }
    if (comm_.allgather_host_small) {
        const uint64_t mine = local_ok ? 1ULL : 2ULL; // 0 never sent: a zeroed slot means "no vote"
        uint64_t all[kWorldSize] = {0ULL, 0ULL, 0ULL, 0ULL};
        const uint32_t seq = comm_seq_++;
        if (!comm_.allgather_host_small(&mine, all, sizeof(uint64_t), seq)) return false;
        bool ok = true;
        for (int r = 0; r < W && r < kWorldSize; ++r) ok = ok && (all[r] == 1ULL);
        if (all_ok) *all_ok = ok;
        return true;
    }
    if (comm_.allreduce_argmax) {
        DistributedArgmaxCandidate cand{};
        cand.score = local_ok ? 0.0 : 1.0; // max over ranks: any failure wins
        cand.token_id = 0;
        const uint32_t seq = comm_seq_++;
        if (!comm_.allreduce_argmax(&cand, 1, seq)) return false;
        if (all_ok) *all_ok = (cand.score < 0.5);
        return true;
    }
    return false;
}

ds41::prefix_resume::DispatchThresholds Ds41Tp4Runtime::prefix_resume_dispatch_thresholds() const noexcept {
    ds41::prefix_resume::DispatchThresholds th{};
    const char* sp_env = std::getenv("DS41_SP_PREFILL");
    const bool sp_env_on = !sp_env || sp_env[0] == '\0' || std::atoi(sp_env) != 0;
    const bool sp_avail = sp_env_on && comm_.sp_prefill_enabled && weights_ && (weights_->world_size() == 4) &&
                          static_cast<bool>(comm_.reducescatter_f32_to_bf16) &&
                          static_cast<bool>(comm_.allgather_bytes);
    // Mirrors forward_tokens: under BINV the SP threshold is at least 1025.
    th.sp_min_m = sp_avail
        ? ((env_batch_invariant_exact() > 0) ? std::max(1025, env_sp_min_m()) : env_sp_min_m())
        : std::numeric_limits<int32_t>::max();
    // Ping-pong and single-batch prefill give the same bits from kKernelClassMinRows rows on
    // (test_glp_pingpong_runtime_gpu runs both paths), so the path alone never splits a class:
    // with GLP the runtime switches path at 7,168 rows, the class stays at 4,096.
    th.pp_min_m = std::min(pingpong_min_rows(), ds41::prefix_resume::kKernelClassMinRows);
    // Kernel switches inside the ping-pong range. Forcing a kernel on below its automatic
    // threshold (DS41_PREFILL_MOE_TMA_W1W3=1, DS41_W1W3_P24D=1) only makes this conservative.
    static_assert(ds41::prefix_resume::kKernelClassMinRows >= ds41::prefill_moe_tma::kMoeTmaW1W3MinMAuto &&
                  ds41::prefix_resume::kKernelClassMinRows >= ds41::prefill_w1w3_p24d::kW1W3P24dMinMAuto,
                  "prefix resume: chunk class must lie above the W1/W3 kernel switch");
    th.kernel_min_m = ds41::prefix_resume::kKernelClassMinRows;
    return th;
}

bool Ds41Tp4Runtime::sample_from_slot_last_hidden(
    int slot_id,
    int32_t position,
    const ds41::SampleParams* sample_params,
    TokenSampleOutput* out_tok,
    std::string* err_out
) {
    if (!initialized_ || slot_id < 0 || slot_id >= cfg_.max_slots || position < 0 || !out_tok) {
        if (err_out) *err_out = "Invalid arguments in sample_from_slot_last_hidden";
        return false;
    }
    if (hfd_upd_pending_ && ev_hfd_upd_done_ != nullptr) {
        if (!check_cuda(cudaStreamWaitEvent(stream_, ev_hfd_upd_done_, 0),
                        "wait HFD before sample_from_slot_last_hidden", err_out)) {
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

    const auto& fnw = weights_->final_norm();
    const auto& hw  = weights_->head_weight();
    if (!cfg_.run_lm_head || !fnw.valid() || !hw.valid()) {
        if (err_out) *err_out = "LM head not enabled/bound in sample_from_slot_last_hidden";
        return false;
    }

    // Place exact collapsed BF16 last_hidden into stream 0 with pre_mix={1,0,0,0} so
    // `rt_mhc_pre_mix_rmsnorm_kernel` executes the 0-ULP identical RMSNorm reduction order!
    const float pm4[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    if (!check_cuda(cudaMemsetAsync(d_h4_a_, 0, static_cast<size_t>(kHcMult) * kHiddenSize * sizeof(__nv_bfloat16), stream_),
                    "zero h4_a", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_h4_a_, d_slot_last_hidden_ + static_cast<size_t>(slot_id) * kHiddenSize,
                                    static_cast<size_t>(kHiddenSize) * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, stream_), "D2D last_hidden->h4", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_pre_mix_a_, pm4, sizeof(pm4), cudaMemcpyHostToDevice, stream_),
                    "H2D unit pre_mix", err_out)) {
        return false;
    }

    rt_mhc_pre_mix_rmsnorm_kernel<<<1, 256, 0, stream_>>>(
        d_h4_a_, d_pre_mix_a_, fnw.data, fnw.dtype, d_x_norm_, 1, kHiddenSize, kRmsNormEps);

    const int V_local = hw.rows;
    const int vocab_off = weights_->head_vocab_offset();
    const uint64_t h_seed = sample_params ? sample_params->seed : 0ULL;
    const uint64_t h_pos  = static_cast<uint64_t>(position);
    const float    h_temp = sample_params ? sample_params->temperature : 0.0f;

    if (!check_cuda(cudaMemcpyAsync(d_sample_seeds_, &h_seed, sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D seed", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_sample_pos_, &h_pos, sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D pos", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_sample_temps_, &h_temp, sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D temp", err_out)) {
        return false;
    }

    const bool use_cert_int8 =
        (env_batch_invariant_exact() == 0 || env_cert_int8_in_binv()) &&
        weights_->has_cert_int8_head() &&
        hw.dtype == ds41::pack::DTYPE_BF16 &&
        weights_->cert_int8_head().vocab_local == V_local &&
        V_local <= cert_head_rows_;

    if (use_cert_int8) {
        const auto& ch = weights_->cert_int8_head();
        const bool use_lo4_ref = env_cert_split_nibble_lo4_refine();
        launch_rt_cert_int8_lmhead_pass1(
            d_x_norm_, ch, d_cert_x_norms_,
            d_sample_seeds_, d_sample_pos_, d_sample_temps_,
            d_cert_coarse_, d_cert_best_lb_, d_cert_seed_v_, d_cert_n_surv_,
            1, V_local, kHiddenSize, vocab_off, stream_, false, use_lo4_ref);
        launch_rt_cert_int8_lmhead_rescore(
            d_x_norm_, static_cast<const __nv_bfloat16*>(hw.data), ch, d_cert_x_norms_,
            d_cert_seed_v_, d_sample_seeds_, d_sample_pos_, d_sample_temps_,
            d_cert_coarse_, d_cert_best_lb_, d_cert_surv_ids_, d_cert_n_surv_,
            d_arg_scores_, d_arg_ids_, 1, V_local, kHiddenSize, vocab_off, stream_,
            false, use_lo4_ref);
    } else {
        launch_linear_dense<false, 0>(
            d_x_norm_, hw.data, hw.dtype, d_logits_local_, 1, V_local, kHiddenSize, 1.0f, nullptr, stream_);
        rt_lm_head_local_argmax_kernel<<<1, 256, 0, stream_>>>(
            d_logits_local_, d_sample_seeds_, d_sample_pos_, d_sample_temps_,
            d_arg_scores_, d_arg_ids_, 1, V_local, vocab_off);
    }

    double h_score = 0.0;
    int32_t h_id = 0;
    if (!check_cuda(cudaMemcpyAsync(&h_score, d_arg_scores_, sizeof(double), cudaMemcpyDeviceToHost, stream_), "D2H arg_score", err_out) ||
        !check_cuda(cudaMemcpyAsync(&h_id, d_arg_ids_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "D2H arg_id", err_out) ||
        !check_cuda(cudaStreamSynchronize(stream_), "sync sample_from_slot_last_hidden", err_out)) {
        return false;
    }

    if (slot_state_faulted(slot_id)) h_score = ds41::numeric_guard::fault_score();
    DistributedArgmaxCandidate cand{h_score, h_id, 0};
    if (weights_->world_size() > 1) {
        const uint32_t seq = comm_seq_++;
        if (!comm_.allreduce_argmax || !comm_.allreduce_argmax(&cand, 1, seq)) {
            if (err_out) *err_out = "TP4 allreduce_argmax failed in sample_from_slot_last_hidden";
            return false;
        }
    }
    out_tok->token_id = cand.token_id;
    out_tok->best_score = cand.score;
    return true;
}
