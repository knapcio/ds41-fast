// src/runtime/35_slot_state.cuh — Parked-slot prefix checkpoint, restore, and hidden sampling
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/35_slot_state.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// Task D: Exact 0-ULP Parked-Slot Prefix Reuse Helpers
// ============================================================================

bool Ds41Tp4Runtime::checkpoint_slot_state(
    int slot_id,
    SlotStateCheckpoint& out_snap,
    std::string* err_out,
    bool resident_in_place,
    bool defer_fault_poison
) {
    if (!initialized_ || slot_id < 0 || slot_id >= cfg_.max_slots) {
        if (err_out) *err_out = "Invalid runtime/slot_id in checkpoint_slot_state";
        return false;
    }
    auto_seed_overlapped_pending_ = false;
    if (async_ckpt_faulted_ || async_ckpt_fsm_.active) {
        if (!finish_pending_async_checkpoint(err_out)) return false;
    }
    InflightDsparkWinGuard inflight_win_guard{this, true};
    // Mandatory Invariant 1 (17H.2): Flush any deferred DSpark SWA seed/commit BEFORE snapshotting/marking resident!
    // Force local 0-ULP main_proj (zero collectives) so rank-local CUDA errors cannot strand peers in allgather_bf16.
    if (has_pending_dspark_seed()) {
        if (!flush_pending_dspark_seed_with_reason(
                err_out, ds41::multislot_sync::BatchWinFlushReason::OutsideDraft,
                /*force_local_main_proj=*/true)) {
            return false;
        }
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

    // Zero-Copy In-Place Resident Finish (`ckpt 1`) Parking!
    // Permanent per-slot buffers (`d_win_ring`, `d_carry_*`, `d_slot_taps_`, `d_slot_last_hidden_`,
    // `d_dspark_win_kv_`) remain intact in GPU memory while the slot is parked -> 0 bytes D2H, 0 sync!
    if (resident_in_place) {
        if (has_inflight_dspark_win_slots()) {
            if (!check_cuda(cudaStreamSynchronize(stream_), "sync resident checkpoint_slot_state", err_out)) {
                return false;
            }
            const auto& fault_fn = (defer_fault_poison && comm_.probe_fault)
                ? comm_.probe_fault
                : comm_.check_fault;
            if (fault_fn && !fault_fn()) {
                if (err_out) *err_out = "TP4 comm/ring fault detected during resident checkpoint_slot_state";
                return false;
            }
            inflight_win_guard.retire_synced();
        } else {
            inflight_win_guard.disarm();
        }
        sync_dspark_slot_state(slot_id);
        out_snap.resident_in_place = true;
        out_snap.pre_think.invalidate();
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
    out_snap.pre_think.invalidate();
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
    bool pt_needs_carry = false;
    if (pre_think_ready_for_ckpt(slot_id, seq_len, &pt_needs_carry)) {
        out_snap.pre_think.seq_len = seq_len - 1;
        if (pt_needs_carry) {
            out_snap.pre_think.carry_pos.fill(seq_len - 2);
            out_snap.pre_think.carry_ckv.resize(carry_elems);
            out_snap.pre_think.carry_cscore.resize(carry_elems);
            if (!check_cuda(cudaMemcpyAsync(out_snap.pre_think.carry_ckv.data(),
                                            d_pre_think_carry_ckv_ + carry_off,
                                            carry_elems * sizeof(float), cudaMemcpyDeviceToHost, stream_),
                            "D2H ckpt pre_think carry_ckv", err_out) ||
                !check_cuda(cudaMemcpyAsync(out_snap.pre_think.carry_cscore.data(),
                                            d_pre_think_carry_cscore_ + carry_off,
                                            carry_elems * sizeof(float), cudaMemcpyDeviceToHost, stream_),
                            "D2H ckpt pre_think carry_cscore", err_out)) {
                out_snap.pre_think.invalidate();
                return false;
            }
        } else {
            out_snap.pre_think.carry_pos.fill(-1);
            out_snap.pre_think.carry_ckv.clear();
            out_snap.pre_think.carry_cscore.clear();
        }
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
    const bool had_inflight = has_inflight_dspark_win_slots();
    if (!check_cuda(cudaStreamSynchronize(stream_), "sync checkpoint_slot_state", err_out)) {
        return false;
    }
    const auto& fault_fn = (defer_fault_poison && comm_.probe_fault)
        ? comm_.probe_fault
        : comm_.check_fault;
    if (had_inflight && fault_fn && !fault_fn()) {
        if (err_out) *err_out = "TP4 comm/ring fault detected during checkpoint_slot_state";
        return false;
    }
    inflight_win_guard.retire_synced();
    return true;
}

bool Ds41Tp4Runtime::ensure_ckpt_host_stage(size_t total_bytes) noexcept {
    if (total_bytes == 0u) return true;
    if (h_ckpt_stage_ != nullptr && h_ckpt_stage_cap_ >= total_bytes) return true;
    uint8_t* new_buf = nullptr;
    if (cudaHostAlloc(reinterpret_cast<void**>(&new_buf), total_bytes, cudaHostAllocDefault) != cudaSuccess ||
        new_buf == nullptr) {
        (void)cudaGetLastError();
        return false;
    }
    if (h_ckpt_stage_ != nullptr) {
        (void)cudaFreeHost(h_ckpt_stage_);
    }
    h_ckpt_stage_ = new_buf;
    h_ckpt_stage_cap_ = total_bytes;
    return true;
}

// Staging of A7: 5.4 MiB pinned and up to 0.4 MiB on the GPU. init() reserves the largest layout, so
// that no request pays for the allocation and a failure stops the start instead of a running cluster.
bool Ds41Tp4Runtime::ensure_async_ckpt_stage(const ds41::sync_opt::AsyncCkptLayout& lay, std::string* err_out) {
    if (h_ckpt_stage_cap_ < lay.total_bytes) {
        if (h_ckpt_stage_) {
            (void)cudaFreeHost(h_ckpt_stage_);
            h_ckpt_stage_ = nullptr;
            h_ckpt_stage_cap_ = 0u;
        }
        if (!check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_ckpt_stage_),
                                      lay.total_bytes, cudaHostAllocDefault),
                        "cudaHostAlloc h_ckpt_stage", err_out)) {
            return false;
        }
        h_ckpt_stage_cap_ = lay.total_bytes;
    }
    if (d_ckpt_dspark_stage_elems_ < lay.dspark_elems) {
        if (d_ckpt_dspark_stage_) {
            (void)cudaFree(d_ckpt_dspark_stage_);
            d_ckpt_dspark_stage_ = nullptr;
            d_ckpt_dspark_stage_elems_ = 0u;
        }
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_ckpt_dspark_stage_),
                                   lay.dspark_elems * sizeof(__nv_bfloat16)),
                        "cudaMalloc d_ckpt_dspark_stage", err_out)) {
            return false;
        }
        d_ckpt_dspark_stage_elems_ = lay.dspark_elems;
    }
    return true;
}

bool Ds41Tp4Runtime::begin_async_checkpoint_slot_state(
    int slot_id,
    SlotStateCheckpoint& out_snap,
    std::function<void()> on_complete,
    std::string* err_out
) {
    if (!a7_async_ckpt_enabled_ || !s_ckpt_ || !ev_ckpt_ready_ || !ev_ckpt_done_) {
        if (!checkpoint_slot_state(slot_id, out_snap, err_out, false)) return false;
        if (on_complete) on_complete();
        return true;
    }
    if (!initialized_ || slot_id < 0 || slot_id >= cfg_.max_slots) {
        if (err_out) *err_out = "Invalid runtime/slot_id in begin_async_checkpoint_slot_state";
        return false;
    }
    auto_seed_overlapped_pending_ = false;
    if (async_ckpt_faulted_ || async_ckpt_fsm_.needs_drain_before_begin()) {
        if (!finish_pending_async_checkpoint(err_out)) return false;
    }
    // Mandatory Invariant 1 (17H.2): Flush any deferred DSpark SWA seed/commit BEFORE snapshotting!
    // Force rank-local main_proj so A7 never issues a cross-rank collective from a rank-local checkpoint.
    if (has_pending_dspark_seed()) {
        if (!flush_pending_dspark_seed_with_reason(
                err_out, ds41::multislot_sync::BatchWinFlushReason::OutsideDraft,
                /*force_local_main_proj=*/true)) {
            return false;
        }
    }
    const int seq_len = kv_pool_.slot_seq_len(slot_id);
    const int n_layers = kv_pool_.num_layers();
    if (seq_len <= 0 || n_layers <= 0) {
        if (err_out) *err_out = "Slot has empty seq_len in begin_async_checkpoint_slot_state";
        return false;
    }

    const int num_taps = (d_slot_taps_ && dspark_num_taps_ > 0) ? dspark_num_taps_ : 0;
    sync_dspark_slot_state(slot_id);
    const bool has_dspark_win = has_dspark() && dspark_win_valid_count_[static_cast<size_t>(slot_id)] > 0;
    const int dspark_n_mtp = has_dspark_win ? weights_->dspark().num_layers : 0;
    bool pt_needs_carry = false;
    const bool pt_ready = pre_think_ready_for_ckpt(slot_id, seq_len, &pt_needs_carry);

    const auto lay = ds41::sync_opt::compute_async_ckpt_layout(
        n_layers, kSwaWindow, kHeadDim, kHiddenSize, num_taps, dspark_n_mtp,
        pt_ready && pt_needs_carry);
    if (!lay.valid) {
        if (err_out) *err_out = "Invalid async checkpoint staging layout";
        return false;
    }

    if (!ensure_async_ckpt_stage(lay, err_out)) return false;

    // Protect d_dspark_win_kv_ from Step #1 draft_dspark_block cache-miss repair write race:
    // serialize its D2D snapshot into private d_ckpt_dspark_stage_ on stream_ BEFORE ev_ckpt_ready_!
    if (dspark_n_mtp > 0) {
        const size_t per_layer_elems = static_cast<size_t>(kSwaWindow) * kHeadDim;
        for (int m = 0; m < dspark_n_mtp; ++m) {
            if (!check_cuda(cudaMemcpyAsync(
                    d_ckpt_dspark_stage_ + static_cast<size_t>(m) * per_layer_elems,
                    d_dspark_win_kv_[static_cast<size_t>(m)] + static_cast<size_t>(slot_id) * per_layer_elems,
                    per_layer_elems * sizeof(uint16_t),
                    cudaMemcpyDeviceToDevice, stream_), "D2D ckpt dspark_win_kv stage", err_out)) {
                return false;
            }
        }
    }

    // Hand off stream_ -> dedicated s_ckpt_ (NEVER s_aux_, which HFD owns asynchronously).
    if (!check_cuda(cudaEventRecord(ev_ckpt_ready_, stream_), "record ev_ckpt_ready", err_out) ||
        !check_cuda(cudaStreamWaitEvent(s_ckpt_, ev_ckpt_ready_, 0), "wait ev_ckpt_ready on s_ckpt", err_out)) {
        return false;
    }

    // Exception-safe stream-drain guard: once the first async D2H copy is enqueued on s_ckpt_,
    // any failure or exception (including error-string formatting) before FSM registration
    // synchronously drains s_ckpt_ and latches sticky async_ckpt_faulted_.
    struct CkptSubmitGuard {
        cudaStream_t stream = nullptr;
        bool* faulted = nullptr;
        bool armed = false;
        ~CkptSubmitGuard() noexcept {
            if (armed) {
                if (stream) (void)cudaStreamSynchronize(stream);
                if (faulted) *faulted = true;
            }
        }
    } submit_guard{s_ckpt_, &async_ckpt_faulted_, true};

    const size_t ring_off = static_cast<size_t>(slot_id) * lay.ring_elems;
    const size_t carry_off = static_cast<size_t>(slot_id) * lay.carry_elems;
    if (!check_cuda(cudaMemcpyAsync(h_ckpt_stage_ + lay.off_ring, kv_pool_.d_win_ring() + ring_off,
                                    lay.ring_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, s_ckpt_),
                    "D2H async ckpt ring", err_out) ||
        !check_cuda(cudaMemcpyAsync(h_ckpt_stage_ + lay.off_carry_ckv, kv_pool_.d_carry_ckv() + carry_off,
                                    lay.carry_elems * sizeof(float), cudaMemcpyDeviceToHost, s_ckpt_),
                    "D2H async ckpt carry_ckv", err_out) ||
        !check_cuda(cudaMemcpyAsync(h_ckpt_stage_ + lay.off_carry_cscore, kv_pool_.d_carry_cscore() + carry_off,
                                    lay.carry_elems * sizeof(float), cudaMemcpyDeviceToHost, s_ckpt_),
                    "D2H async ckpt carry_cscore", err_out) ||
        !check_cuda(cudaMemcpyAsync(h_ckpt_stage_ + lay.off_carry_pos,
                                    kv_pool_.d_carry_pos() + static_cast<size_t>(slot_id) * 3u,
                                    3u * sizeof(int32_t), cudaMemcpyDeviceToHost, s_ckpt_),
                    "D2H async ckpt carry_pos", err_out) ||
        !check_cuda(cudaMemcpyAsync(h_ckpt_stage_ + lay.off_last_hidden,
                                    d_slot_last_hidden_ + static_cast<size_t>(slot_id) * kHiddenSize,
                                    static_cast<size_t>(kHiddenSize) * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, s_ckpt_),
                    "D2H async ckpt last_hidden", err_out)) {
        return false;
    }
    if (lay.tap_elems > 0u) {
        if (!check_cuda(cudaMemcpyAsync(h_ckpt_stage_ + lay.off_taps,
                                        d_slot_taps_ + static_cast<size_t>(slot_id) * lay.tap_elems,
                                        lay.tap_elems * sizeof(uint16_t),
                                        cudaMemcpyDeviceToHost, s_ckpt_),
                        "D2H async ckpt taps", err_out)) {
            return false;
        }
    }
    if (dspark_n_mtp > 0) {
        if (!check_cuda(cudaMemcpyAsync(h_ckpt_stage_ + lay.off_dspark_win,
                                        d_ckpt_dspark_stage_,
                                        lay.dspark_elems * sizeof(uint16_t),
                                        cudaMemcpyDeviceToHost, s_ckpt_),
                        "D2H async ckpt dspark_win_kv", err_out)) {
            return false;
        }
    }
    if (lay.has_pre_think) {
        if (!check_cuda(cudaMemcpyAsync(h_ckpt_stage_ + lay.off_pre_think_ckv,
                                        d_pre_think_carry_ckv_ + carry_off,
                                        lay.carry_elems * sizeof(float),
                                        cudaMemcpyDeviceToHost, s_ckpt_),
                        "D2H async ckpt pre_think carry_ckv", err_out) ||
            !check_cuda(cudaMemcpyAsync(h_ckpt_stage_ + lay.off_pre_think_cscore,
                                        d_pre_think_carry_cscore_ + carry_off,
                                        lay.carry_elems * sizeof(float),
                                        cudaMemcpyDeviceToHost, s_ckpt_),
                        "D2H async ckpt pre_think carry_cscore", err_out)) {
            return false;
        }
    }
    if (!check_cuda(cudaEventRecord(ev_ckpt_done_, s_ckpt_), "record ev_ckpt_done", err_out)) {
        return false;
    }

    // Freeze scalar metadata; keep out_snap invalidated until finish_pending_async_checkpoint().
    out_snap.invalidate();
    async_ckpt_meta_.invalidate();
    async_ckpt_meta_.seq_len = seq_len;
    async_ckpt_meta_.num_layers = n_layers;
    async_ckpt_meta_.num_taps = num_taps;
    for (int src = 0; src < kNumKvSources; ++src) {
        async_ckpt_meta_.comp_len[src] = kv_pool_.slot_comp_len(slot_id, src);
    }
    async_ckpt_meta_.resident_in_place = false;
    async_ckpt_meta_.resident_meta.invalidate();
    if (pt_ready) {
        async_ckpt_meta_.pre_think.seq_len = seq_len - 1;
        async_ckpt_meta_.pre_think.carry_pos.fill(pt_needs_carry ? (seq_len - 2) : -1);
    }
    if (has_dspark_win) {
        async_ckpt_meta_.dspark_num_layers = dspark_n_mtp;
        async_ckpt_meta_.dspark_win_last_pos = dspark_win_last_pos_[static_cast<size_t>(slot_id)];
        async_ckpt_meta_.dspark_win_valid_count = dspark_win_valid_count_[static_cast<size_t>(slot_id)];
    } else {
        async_ckpt_meta_.dspark_num_layers = 0;
        async_ckpt_meta_.dspark_win_last_pos = -1;
        async_ckpt_meta_.dspark_win_valid_count = 0;
    }

    async_ckpt_layout_ = lay;
    async_ckpt_dst_ = &out_snap;
    async_ckpt_on_complete_ = std::move(on_complete);
    if (!async_ckpt_fsm_.begin(slot_id, seq_len, dspark_n_mtp > 0)) {
        async_ckpt_dst_ = nullptr;
        async_ckpt_on_complete_ = nullptr;
        if (err_out) *err_out = "AsyncCkptFsm::begin failed";
        return false;
    }
    submit_guard.armed = false;
    return true;
}

bool Ds41Tp4Runtime::finish_pending_async_checkpoint(std::string* err_out) {
    if (async_ckpt_faulted_) {
        if (err_out) *err_out = "Async checkpoint previously faulted";
        return false;
    }
    if (!async_ckpt_fsm_.active) return true;
    const cudaError_t serr = ev_ckpt_done_ ? cudaEventSynchronize(ev_ckpt_done_) : cudaSuccess;
    SlotStateCheckpoint* dst = async_ckpt_dst_;
    const auto lay = async_ckpt_layout_;
    const auto meta = async_ckpt_meta_;
    auto cb = std::move(async_ckpt_on_complete_);
    async_ckpt_dst_ = nullptr;
    async_ckpt_on_complete_ = nullptr;
    async_ckpt_layout_ = ds41::sync_opt::AsyncCkptLayout{};
    async_ckpt_meta_.invalidate();
    (void)async_ckpt_fsm_.finish();

    if (serr != cudaSuccess || !dst || !h_ckpt_stage_ || !lay.valid) {
        async_ckpt_faulted_ = true;
        if (dst) dst->invalidate();
        if (err_out) {
            *err_out = (serr != cudaSuccess)
                ? (std::string("sync async checkpoint failed: ") + cudaGetErrorString(serr))
                : "Invalid pending async checkpoint state";
        }
        return false;
    }

    // Keep destination invalid until all potentially throwing allocations and payload copies
    // succeed; invalidate on any exceptional exit so partial snapshots can never look valid.
    dst->invalidate();
    struct DstInvalidGuard {
        SlotStateCheckpoint* ptr = nullptr;
        bool committed = false;
        ~DstInvalidGuard() noexcept {
            if (!committed && ptr) ptr->invalidate();
        }
    } dst_guard{dst, false};

    dst->win_ring_bf16.resize(lay.ring_elems);
    dst->carry_ckv.resize(lay.carry_elems);
    dst->carry_cscore.resize(lay.carry_elems);
    dst->last_hidden_bf16.resize(lay.hidden_elems);
    dst->taps_bf16.resize(lay.tap_elems);
    if (lay.dspark_elems > 0u && meta.dspark_num_layers > 0) {
        dst->dspark_win_kv_bf16.resize(lay.dspark_elems);
    } else {
        dst->dspark_win_kv_bf16.clear();
    }

    std::memcpy(dst->win_ring_bf16.data(), h_ckpt_stage_ + lay.off_ring, lay.ring_elems * sizeof(uint16_t));
    std::memcpy(dst->carry_ckv.data(), h_ckpt_stage_ + lay.off_carry_ckv, lay.carry_elems * sizeof(float));
    std::memcpy(dst->carry_cscore.data(), h_ckpt_stage_ + lay.off_carry_cscore, lay.carry_elems * sizeof(float));
    std::memcpy(dst->carry_pos.data(), h_ckpt_stage_ + lay.off_carry_pos, 3u * sizeof(int32_t));
    std::memcpy(dst->last_hidden_bf16.data(), h_ckpt_stage_ + lay.off_last_hidden, lay.hidden_elems * sizeof(uint16_t));
    if (lay.tap_elems > 0u) {
        std::memcpy(dst->taps_bf16.data(), h_ckpt_stage_ + lay.off_taps, lay.tap_elems * sizeof(uint16_t));
    }
    if (lay.dspark_elems > 0u && meta.dspark_num_layers > 0) {
        std::memcpy(dst->dspark_win_kv_bf16.data(), h_ckpt_stage_ + lay.off_dspark_win,
                    lay.dspark_elems * sizeof(uint16_t));
    }
    if (meta.pre_think.seq_len > 0 && meta.pre_think.seq_len + 1 == meta.seq_len) {
        dst->pre_think.seq_len = meta.pre_think.seq_len;
        dst->pre_think.carry_pos = meta.pre_think.carry_pos;
        if (lay.has_pre_think && dst->pre_think.needs_carry()) {
            dst->pre_think.carry_ckv.resize(lay.carry_elems);
            dst->pre_think.carry_cscore.resize(lay.carry_elems);
            std::memcpy(dst->pre_think.carry_ckv.data(), h_ckpt_stage_ + lay.off_pre_think_ckv,
                        lay.carry_elems * sizeof(float));
            std::memcpy(dst->pre_think.carry_cscore.data(), h_ckpt_stage_ + lay.off_pre_think_cscore,
                        lay.carry_elems * sizeof(float));
        } else {
            dst->pre_think.carry_ckv.clear();
            dst->pre_think.carry_cscore.clear();
        }
    } else {
        dst->pre_think.invalidate();
    }

    dst->seq_len = meta.seq_len;
    dst->num_layers = meta.num_layers;
    dst->num_taps = meta.num_taps;
    dst->comp_len = meta.comp_len;
    dst->resident_in_place = false;
    dst->resident_meta.invalidate();
    dst->dspark_num_layers = meta.dspark_num_layers;
    dst->dspark_win_last_pos = meta.dspark_win_last_pos;
    dst->dspark_win_valid_count = meta.dspark_win_valid_count;

    if (cb) cb();
    dst_guard.committed = true;
    return true;
}

bool Ds41Tp4Runtime::cancel_pending_async_checkpoint(int slot_id) noexcept {
    if (async_ckpt_faulted_) return false;
    if (!async_ckpt_fsm_.active) return true;
    if (slot_id >= 0 && async_ckpt_fsm_.slot_id != slot_id) return true;
    const cudaError_t serr = ev_ckpt_done_ ? cudaEventSynchronize(ev_ckpt_done_) : cudaSuccess;
    if (async_ckpt_dst_) async_ckpt_dst_->invalidate();
    async_ckpt_dst_ = nullptr;
    async_ckpt_on_complete_ = nullptr;
    async_ckpt_layout_ = ds41::sync_opt::AsyncCkptLayout{};
    async_ckpt_meta_.invalidate();
    (void)async_ckpt_fsm_.cancel_if_matching(async_ckpt_fsm_.slot_id); // the slot was checked above
    if (serr != cudaSuccess) {
        async_ckpt_faulted_ = true;
        return false;
    }
    return true;
}

bool Ds41Tp4Runtime::restore_slot_state(
    int slot_id,
    const SlotStateCheckpoint& snap,
    std::string* err_out,
    int32_t pre_think_seq_len
) {
    if (!initialized_ || slot_id < 0 || slot_id >= cfg_.max_slots || !snap.valid()) {
        if (err_out) *err_out = "Invalid runtime/slot_id/snapshot in restore_slot_state";
        return false;
    }
    clear_pre_think_slot_state(slot_id);
    tp2_run_key_.slot_changes_owner(slot_id); // the next request takes over no corrected guesses of the last one
    auto_seed_overlapped_pending_ = false;
    if (async_ckpt_faulted_ || async_ckpt_fsm_.active) {
        if (!finish_pending_async_checkpoint(err_out)) return false;
    }
    // Flush and sync any unrelated pending/inflight DSpark window commits BEFORE recoverable
    // per-slot validation so a rank-local restore failure never invalidates another active slot.
    if (!flush_and_sync_pending_dspark_window(err_out)) return false;
    if (auto* ps = h_c1_) ps->discard();
    const bool use_pre_think = pre_think_seq_len > 0;
    if (use_pre_think) {
        if (!pre_think_ckpt_enabled_ || !snap.pre_think_valid_for(pre_think_seq_len)) {
            if (err_out) *err_out = "Invalid or disabled pre-<think> checkpoint in restore_slot_state";
            return false;
        }
    }
    if (snap.resident_in_place) {
        // Zero-copy adopt of resident in-place parked slot (`ckpt 1`):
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
    const int32_t target_seq_len = use_pre_think ? pre_think_seq_len : snap.seq_len;
    if (snap.num_layers != kv_pool_.num_layers() || target_seq_len > kv_pool_.slot_seq_len(slot_id)) {
        if (err_out) *err_out = "Checkpoint geometry or seq_len mismatch in restore_slot_state";
        return false;
    }

    // 1. Truncate trailing compressed KV pages past `target_seq_len` back to the free page pool
    if (!kv_pool_.truncate_slot(slot_id, target_seq_len, stream_)) {
        if (err_out) *err_out = "truncate_slot failed in restore_slot_state";
        return false;
    }
    l20_store_.cut(slot_id, target_seq_len); // other tokens may follow from here
    const auto target_comp = use_pre_think
        ? ds41::pre_think_ckpt::comp_lens_for_seq_len(target_seq_len)
        : snap.comp_len;
    for (int src = 0; src < kNumKvSources; ++src) {
        kv_pool_.set_slot_comp_len(slot_id, src, target_comp[static_cast<size_t>(src)]);
    }
    kv_pool_.set_slot_seq_len(slot_id, target_seq_len);

    // 2. Restore exact 128-slot SWA ring, 2:1 odd-token carry, taps, and last_hidden.
    // Stage pageable snapshot vectors through reusable pinned `h_ckpt_stage_` (idle since
    // finish_pending_async_checkpoint() above) so every H2D is genuinely asynchronous on stream_,
    // joined by the single final cudaStreamSynchronize(stream_) below (zero UAF/race across
    // back-to-back slot adoptions). Falls back to direct pointers if pinned allocation fails.
    const size_t ring_elems = static_cast<size_t>(snap.num_layers) * kSwaWindow * kHeadDim;
    const size_t carry_elems = static_cast<size_t>(3 * kHeadDim);
    const size_t ring_off = static_cast<size_t>(slot_id) * ring_elems;
    const size_t carry_off = static_cast<size_t>(slot_id) * carry_elems;
    const bool restore_taps = !use_pre_think &&
        d_slot_taps_ && snap.num_taps > 0 && snap.num_taps == dspark_num_taps_ &&
        snap.taps_bf16.size() == static_cast<size_t>(dspark_num_taps_) * kHiddenSize;
    const auto dspark_rew = use_pre_think
        ? ds41::pre_think_ckpt::dspark_window_for_pre_think(
              snap.seq_len, snap.dspark_win_last_pos, snap.dspark_win_valid_count)
        : ds41::pre_think_ckpt::DsparkWindowRewind{snap.dspark_win_last_pos, snap.dspark_win_valid_count};
    const bool restore_dspark_win =
        has_dspark() && snap.dspark_num_layers == weights_->dspark().num_layers &&
        dspark_rew.valid_count > 0 &&
        snap.dspark_win_kv_bf16.size() ==
            static_cast<size_t>(snap.dspark_num_layers) * kSwaWindow * kHeadDim;

    const auto stage_lay = ds41::sync_opt::compute_async_ckpt_layout(
        snap.num_layers, kSwaWindow, kHeadDim, kHiddenSize,
        restore_taps ? snap.num_taps : 0,
        restore_dspark_win ? snap.dspark_num_layers : 0,
        /*include_pre_think=*/false);
    const bool use_pinned_stage = stage_lay.valid && ensure_ckpt_host_stage(stage_lay.total_bytes);

    auto stage_or_direct = [&](size_t off, const void* src, size_t bytes) noexcept -> const void* {
        if (!use_pinned_stage) return src;
        uint8_t* dst = h_ckpt_stage_ + off;
        std::memcpy(dst, src, bytes);
        return dst;
    };

    const void* src_ring = stage_or_direct(
        stage_lay.off_ring, snap.win_ring_bf16.data(), ring_elems * sizeof(uint16_t));
    const void* src_carry_ckv = nullptr;
    const void* src_carry_cscore = nullptr;
    const void* src_carry_pos = nullptr;
    const void* src_last_hidden = nullptr;
    const void* src_taps = nullptr;
    const void* src_dspark_win = nullptr;
    if (use_pre_think) {
        if (snap.pre_think.needs_carry()) {
            src_carry_ckv = stage_or_direct(
                stage_lay.off_carry_ckv, snap.pre_think.carry_ckv.data(), carry_elems * sizeof(float));
            src_carry_cscore = stage_or_direct(
                stage_lay.off_carry_cscore, snap.pre_think.carry_cscore.data(), carry_elems * sizeof(float));
        }
        src_carry_pos = stage_or_direct(
            stage_lay.off_carry_pos, snap.pre_think.carry_pos.data(), 3u * sizeof(int32_t));
    } else {
        src_carry_ckv = stage_or_direct(
            stage_lay.off_carry_ckv, snap.carry_ckv.data(), carry_elems * sizeof(float));
        src_carry_cscore = stage_or_direct(
            stage_lay.off_carry_cscore, snap.carry_cscore.data(), carry_elems * sizeof(float));
        src_carry_pos = stage_or_direct(
            stage_lay.off_carry_pos, snap.carry_pos.data(), 3u * sizeof(int32_t));
        src_last_hidden = stage_or_direct(
            stage_lay.off_last_hidden, snap.last_hidden_bf16.data(), static_cast<size_t>(kHiddenSize) * sizeof(uint16_t));
        if (restore_taps) {
            src_taps = stage_or_direct(
                stage_lay.off_taps, snap.taps_bf16.data(), snap.taps_bf16.size() * sizeof(uint16_t));
        }
    }
    if (restore_dspark_win) {
        src_dspark_win = stage_or_direct(
            stage_lay.off_dspark_win, snap.dspark_win_kv_bf16.data(),
            snap.dspark_win_kv_bf16.size() * sizeof(uint16_t));
    }

    auto check_vmm_cuda = [&](cudaError_t err, const char* what) -> bool {
        if (err == cudaSuccess) return true;
        // Latch terminal GPU fence loss across BOTH VMM and legacy backends BEFORE check_cuda() allocates!
        mark_teardown_quarantined();
        return check_cuda(err, what, err_out);
    };
    if (!check_vmm_cuda(cudaMemcpyAsync(kv_pool_.d_win_ring() + ring_off, src_ring,
                                        ring_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_), "H2D restore ring")) {
        return false;
    }
    if (use_pre_think) {
        if (snap.pre_think.needs_carry()) {
            if (!check_vmm_cuda(cudaMemcpyAsync(kv_pool_.d_carry_ckv() + carry_off, src_carry_ckv,
                                                carry_elems * sizeof(float), cudaMemcpyHostToDevice, stream_),
                                "H2D restore pre_think carry_ckv") ||
                !check_vmm_cuda(cudaMemcpyAsync(kv_pool_.d_carry_cscore() + carry_off, src_carry_cscore,
                                                carry_elems * sizeof(float), cudaMemcpyHostToDevice, stream_),
                                "H2D restore pre_think carry_cscore")) {
                return false;
            }
        } else {
            if (!check_vmm_cuda(cudaMemsetAsync(kv_pool_.d_carry_ckv() + carry_off, 0,
                                                carry_elems * sizeof(float), stream_),
                                "zero pre_think carry_ckv") ||
                !check_vmm_cuda(cudaMemsetAsync(kv_pool_.d_carry_cscore() + carry_off, 0,
                                                carry_elems * sizeof(float), stream_),
                                "zero pre_think carry_cscore")) {
                return false;
            }
        }
        if (!check_vmm_cuda(cudaMemcpyAsync(kv_pool_.d_carry_pos() + static_cast<size_t>(slot_id) * 3u,
                                            src_carry_pos,
                                            3u * sizeof(int32_t), cudaMemcpyHostToDevice, stream_),
                            "H2D restore pre_think carry_pos")) {
            return false;
        }
    } else {
        if (!check_vmm_cuda(cudaMemcpyAsync(kv_pool_.d_carry_ckv() + carry_off, src_carry_ckv,
                                            carry_elems * sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D restore carry_ckv") ||
            !check_vmm_cuda(cudaMemcpyAsync(kv_pool_.d_carry_cscore() + carry_off, src_carry_cscore,
                                            carry_elems * sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D restore carry_cscore") ||
            !check_vmm_cuda(cudaMemcpyAsync(kv_pool_.d_carry_pos() + static_cast<size_t>(slot_id) * 3u, src_carry_pos,
                                            3u * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D restore carry_pos") ||
            !check_vmm_cuda(cudaMemcpyAsync(d_slot_last_hidden_ + static_cast<size_t>(slot_id) * kHiddenSize,
                                            src_last_hidden,
                                            static_cast<size_t>(kHiddenSize) * sizeof(uint16_t),
                                            cudaMemcpyHostToDevice, stream_), "H2D restore last_hidden")) {
            return false;
        }
        if (restore_taps) {
            const size_t tap_elems = snap.taps_bf16.size();
            if (!check_vmm_cuda(cudaMemcpyAsync(d_slot_taps_ + static_cast<size_t>(slot_id) * tap_elems,
                                                src_taps,
                                                tap_elems * sizeof(uint16_t),
                                                cudaMemcpyHostToDevice, stream_), "H2D restore taps")) {
                return false;
            }
        }
    }
    if (restore_dspark_win) {
        const size_t per_layer_elems = static_cast<size_t>(kSwaWindow) * kHeadDim;
        const auto* dspark_src_u16 = static_cast<const uint16_t*>(src_dspark_win);
        for (int m = 0; m < snap.dspark_num_layers; ++m) {
            if (!check_vmm_cuda(cudaMemcpyAsync(
                    d_dspark_win_kv_[static_cast<size_t>(m)] + static_cast<size_t>(slot_id) * per_layer_elems,
                    dspark_src_u16 + static_cast<size_t>(m) * per_layer_elems,
                    per_layer_elems * sizeof(uint16_t),
                    cudaMemcpyHostToDevice, stream_), "H2D restore dspark_win_kv")) {
                return false;
            }
        }
        dspark_win_slot_epoch_[static_cast<size_t>(slot_id)] = kv_pool_.slot_reset_epoch(slot_id);
        dspark_win_last_pos_[static_cast<size_t>(slot_id)] = dspark_rew.last_pos;
        dspark_win_valid_count_[static_cast<size_t>(slot_id)] = dspark_rew.valid_count;
    } else {
        reset_dspark_window_slot(slot_id);
    }
    if (!check_vmm_cuda(cudaStreamSynchronize(stream_), "sync restore_slot_state")) {
        return false;
    }
    kv_pool_.note_stream_synced();
    return true;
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
    auto_seed_overlapped_pending_ = false;
    if (async_ckpt_faulted_ || async_ckpt_fsm_.active) {
        if (!finish_pending_async_checkpoint(err_out)) return false;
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
    // Flush and sync any unrelated pending/inflight DSpark window commits BEFORE per-slot resume mutations.
    if (!flush_and_sync_pending_dspark_window(err_out)) return false;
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
    auto check_vmm_cuda = [&](cudaError_t err, const char* what) -> bool {
        if (err == cudaSuccess) return true;
        mark_teardown_quarantined();
        return check_cuda(err, what, err_out);
    };
    const size_t ring_elems = static_cast<size_t>(kv_pool_.num_layers()) * kSwaWindow * kHeadDim;
    const size_t carry_elems = static_cast<size_t>(3 * kHeadDim);
    if (!check_vmm_cuda(cudaMemsetAsync(kv_pool_.d_win_ring() + static_cast<size_t>(slot_id) * ring_elems, 0,
                                        ring_elems * sizeof(uint16_t), stream_), "resume zero ring") ||
        !check_vmm_cuda(cudaMemsetAsync(kv_pool_.d_carry_ckv() + static_cast<size_t>(slot_id) * carry_elems, 0,
                                        carry_elems * sizeof(float), stream_), "resume zero carry_ckv") ||
        !check_vmm_cuda(cudaMemsetAsync(kv_pool_.d_carry_cscore() + static_cast<size_t>(slot_id) * carry_elems, 0,
                                        carry_elems * sizeof(float), stream_), "resume zero carry_cscore") ||
        !check_vmm_cuda(cudaMemsetAsync(kv_pool_.d_carry_pos() + static_cast<size_t>(slot_id) * 3u, 0xFF,
                                        3u * sizeof(int32_t), stream_), "resume reset carry_pos")) {
        return false;
    }
    reset_dspark_window_slot(slot_id);

    // 3. Arm the write redirect (synchronizes the stream before uploading page ids).
    if (!kv_pool_.arm_resume_redirect(slot_id, replay_start, keep_len)) {
        if (err_out) *err_out = "arm_resume_redirect failed";
        return false;
    }
    return check_vmm_cuda(cudaStreamSynchronize(stream_), "sync arm_prefix_resume");
}

bool Ds41Tp4Runtime::vote_all_ranks(bool local_ok, bool* all_ok, bool work_queued) {
    if (all_ok) *all_ok = false;
    const int W = weights_ ? weights_->world_size() : 1;
    if (W <= 1) {
        if (all_ok) *all_ok = local_ok;
        return true;
    }
    if (comm_.vote_bool) {
        const uint32_t seq = comm_seq_++;
        return comm_.vote_bool(local_ok, all_ok, seq, work_queued);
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

bool Ds41Tp4Runtime::agree_cold_shield(ds41::cold_shield::Rows& shield) {
    if (!shield.armed() || !weights_ || weights_->world_size() <= 1) return true;
    if (!comm_.allreduce_argmax) return false;
    DistributedArgmaxCandidate cand{};
    cand.score = -static_cast<double>(shield.live); // the largest wins
    if (!comm_.allreduce_argmax(&cand, 1, comm_seq_++)) return false;
    shield.live = std::clamp(static_cast<int32_t>(-cand.score), 1, shield.rows);
    return true;
}

ds41::prefix_resume::DispatchThresholds Ds41Tp4Runtime::prefix_resume_dispatch_thresholds_for_glp(bool step_glp) const noexcept {
    ds41::prefix_resume::DispatchThresholds th{};
    const char* sp_env = std::getenv("DS41_SP_PREFILL");
    const bool sp_env_on = !sp_env || sp_env[0] == '\0' || std::atoi(sp_env) != 0;
    const bool sp_avail = sp_env_on && comm_.sp_prefill_enabled && sp_world_ok() &&
                          static_cast<bool>(comm_.reducescatter_f32_to_bf16) &&
                          static_cast<bool>(comm_.allgather_bytes);
    th.sp_min_m = sp_avail
        ? ds41::prefix_resume::sp_min_rows_from_env(effective_batch_invariant_exact() > 0, sp_ranks())
        : std::numeric_limits<int32_t>::max();
    // Ping-pong and single-batch prefill give the same bits from kKernelClassMinRows rows on
    // (test_glp_pingpong_runtime_gpu runs both paths), so the path alone never splits a class:
    // with GLP the runtime switches path at 7,168 rows, the compiled class stays at 4,096. The
    // engine then applies DS41_PREFIX_CLASS_MIN_M (default 1025).
    th.pp_min_m = std::min(pingpong_min_rows_for_glp(step_glp), ds41::prefix_resume::kKernelClassMinRows);
    // Kernel switches inside the ping-pong range. Forcing a kernel on below its automatic
    // threshold (DS41_PREFILL_MOE_TMA_W1W3=1, DS41_W1W3_P24D=1) only makes this conservative.
    static_assert(ds41::prefix_resume::kKernelClassMinRows >= ds41::prefill_moe_tma::kMoeTmaW1W3MinMAuto &&
                  ds41::prefix_resume::kKernelClassMinRows >= ds41::prefill_w1w3_p24d::kW1W3P24dMinMAuto,
                  "prefix resume: chunk class must lie above the W1/W3 kernel switch");
    th.kernel_min_m = ds41::prefix_resume::kKernelClassMinRows;
    return th;
}

bool Ds41Tp4Runtime::micro_cont_runtime_ready() const noexcept {
    const auto on = [](const char* name) noexcept {
        const char* e = std::getenv(name);
        return !e || e[0] == '\0' || std::atoi(e) != 0;
    };
    const bool sp = prefix_resume_dispatch_thresholds().sp_min_m != std::numeric_limits<int32_t>::max();
    const int  world = weights_ ? static_cast<int>(weights_->world_size()) : 0;
    const bool tail = ds41::prefix_resume::micro_cont_tail_ok(world, ced_cyclic4_on(), ds41::prefix_resume::micro_cont_one_in_env());
    const bool ced_exact = on("DS41_CED_PREFILL") && on("DS41_CED_EXACT_TRIM") && cfg_.start_layer == 0 &&
                           cfg_.end_layer == kNumLayers;
    const bool ranks = weights_ && ds41::prefix_resume::micro_cont_ranks_ok(world, sp, tail);
    return ranks && ds41::prefix_resume::micro_cont_supported(
        /*park=*/true, effective_batch_invariant_exact() > 0, ced_exact);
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
    TcDecodeGemvScopeGuard tc_gemv_guard(freeze_tc_decode_gemv(), tc_decode_gemv_, batch_invariant_exact_);
    auto_seed_overlapped_pending_ = false;
    if (async_ckpt_faulted_ || async_ckpt_fsm_.active) {
        if (!finish_pending_async_checkpoint(err_out)) return false;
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
    if (teardown_quarantined()) {
        if (err_out) *err_out = "Runtime quarantined after lost GPU fence in sample_from_slot_last_hidden";
        return false;
    }
    if (!cfg_.run_lm_head || !fnw.valid() || !hw.valid()) {
        if (err_out) *err_out = "LM head not enabled/bound in sample_from_slot_last_hidden";
        return false;
    }

    // Stage all scalar H2D/D2H transfers in releasable native storage so a lost GPU fence
    // quarantines participating host addresses instead of unwinding stack variables mid-DMA.
    struct ScalarSampleDma {
        float pm4[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        uint64_t seed = 0ULL;
        uint64_t pos = 0ULL;
        float temp = 0.0f;
        double score = 0.0;
        int32_t id = 0;
    };
    std::unique_ptr<ScalarSampleDma> dma(new (std::nothrow) ScalarSampleDma{});
    if (!dma) {
        if (err_out) *err_out = "Host allocation failed for scalar sample DMA staging";
        return false;
    }
    dma->seed = sample_params ? sample_params->seed : 0ULL;
    dma->pos  = static_cast<uint64_t>(position);
    dma->temp = sample_params ? sample_params->temperature : 0.0f;
    struct ScalarSampleDrainGuard {
        Ds41Tp4Runtime* rt = nullptr;
        std::unique_ptr<ScalarSampleDma>* dma_ptr = nullptr;
        bool armed = false;
        ~ScalarSampleDrainGuard() noexcept {
            if (armed && rt && rt->stream_) {
                if (cudaStreamSynchronize(rt->stream_) != cudaSuccess) {
                    rt->mark_teardown_quarantined();
                    if (dma_ptr && *dma_ptr) (void)dma_ptr->release();
                }
            }
        }
    } scalar_drain{this, &dma, false};

    // Place exact collapsed BF16 last_hidden into stream 0 with pre_mix={1,0,0,0} so
    // `rt_mhc_pre_mix_rmsnorm_kernel` executes the 0-ULP identical RMSNorm reduction order!
    if (!check_cuda(cudaMemsetAsync(d_h4_a_, 0, static_cast<size_t>(kHcMult) * kHiddenSize * sizeof(__nv_bfloat16), stream_),
                    "zero h4_a", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_h4_a_, d_slot_last_hidden_ + static_cast<size_t>(slot_id) * kHiddenSize,
                                    static_cast<size_t>(kHiddenSize) * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, stream_), "D2D last_hidden->h4", err_out)) {
        return false;
    }
    scalar_drain.armed = true;
    if (!check_cuda(cudaMemcpyAsync(d_pre_mix_a_, dma->pm4, sizeof(dma->pm4), cudaMemcpyHostToDevice, stream_),
                    "H2D unit pre_mix", err_out)) {
        return false;
    }

    rt_mhc_pre_mix_rmsnorm_kernel<<<1, 256, 0, stream_>>>(
        d_h4_a_, d_pre_mix_a_, fnw.data, fnw.dtype, d_x_norm_, 1, kHiddenSize, kRmsNormEps);

    const int V_local = hw.rows;
    const int vocab_off = weights_->head_vocab_offset();

    if (!check_cuda(cudaMemcpyAsync(d_sample_seeds_, &dma->seed, sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D seed", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_sample_pos_, &dma->pos, sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D pos", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_sample_temps_, &dma->temp, sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D temp", err_out)) {
        return false;
    }

    const auto head_path = lm_head_path(1, /*needs_all_logits=*/false);

    if (head_path == ds41::lmhead_g16::HeadPath::kG16) {
        if (!run_lmhead_g16(1, /*exchange=*/false, err_out)) return false;
    } else if (head_path == ds41::lmhead_g16::HeadPath::kInt8) {
        const auto& ch = *target_int8_head();
        const bool use_lo4_ref = env_cert_split_nibble_lo4_refine();
        if (!check_cuda(launch_rt_cert_int8_lmhead_pass1(
                d_x_norm_, ch, d_cert_x_norms_,
                d_sample_seeds_, d_sample_pos_, d_sample_temps_,
                d_cert_coarse_, d_cert_best_lb_, d_cert_seed_v_, d_cert_n_surv_,
                1, V_local, kHiddenSize, vocab_off, stream_, false, use_lo4_ref,
                false, nullptr, lmhead_pdl_enabled_),
                "launch_rt_cert_int8_lmhead_pass1 (slot_state)", err_out) ||
            !check_cuda(launch_rt_cert_int8_lmhead_rescore(
                d_x_norm_, static_cast<const __nv_bfloat16*>(hw.data), ch, d_cert_x_norms_,
                d_cert_seed_v_, d_sample_seeds_, d_sample_pos_, d_sample_temps_,
                d_cert_coarse_, d_cert_best_lb_, d_cert_surv_ids_, d_cert_n_surv_,
                d_arg_scores_, d_arg_ids_, 1, V_local, kHiddenSize, vocab_off, stream_,
                false, use_lo4_ref, 0, false, lmhead_pdl_enabled_),
                "launch_rt_cert_int8_lmhead_rescore (slot_state)", err_out)) {
            return false;
        }
    } else {
        if (!check_cuda(launch_linear_dense<false, 0>(
                            d_x_norm_, hw.data, hw.dtype, d_logits_local_, 1, V_local, kHiddenSize, 1.0f, nullptr, stream_),
                        "lm_head dense linear (slot_state)", err_out)) {
            return false;
        }
        rt_lm_head_local_argmax_kernel<false><<<1, 256, 0, stream_>>>(
            d_logits_local_, d_sample_seeds_, d_sample_pos_, d_sample_temps_,
            d_arg_scores_, d_arg_ids_, 1, V_local, vocab_off, d_x_norm_);
        if (!check_cuda(cudaPeekAtLastError(), "rt_lm_head_local_argmax_kernel (slot_state)", err_out)) {
            return false;
        }
    }

    const bool d2h_ok =
        check_cuda(cudaGetLastError(), "sample_from_slot_last_hidden kernels", err_out) &&
        check_cuda(cudaMemcpyAsync(&dma->score, d_arg_scores_, sizeof(double), cudaMemcpyDeviceToHost, stream_), "D2H arg_score", err_out) &&
        check_cuda(cudaMemcpyAsync(&dma->id, d_arg_ids_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "D2H arg_id", err_out);
    scalar_drain.armed = false;
    const cudaError_t sync_err = cudaStreamSynchronize(stream_);
    if (sync_err != cudaSuccess) {
        // Latch quarantine and retain scalar DMA storage BEFORE any allocating diagnostic formatting!
        mark_teardown_quarantined();
        (void)dma.release();
        (void)check_cuda(sync_err, "sync sample_from_slot_last_hidden", err_out);
        return false;
    }
    if (!d2h_ok) {
        return false;
    }
    double h_score = dma->score;
    const int32_t h_id = dma->id;

    if (slot_state_faulted_at(slot_id, position)) h_score = ds41::numeric_guard::fault_score();
    DistributedArgmaxCandidate cand{h_score, h_id, 0};
    if (weights_->world_size() > 1) {
        const uint32_t seq = comm_seq_++;
        if (!reduce_lm_head_argmax(&cand, 1, seq)) {
            if (err_out) *err_out = "TP4 allreduce_argmax failed in sample_from_slot_last_hidden";
            return false;
        }
    }
    out_tok->token_id = cand.token_id;
    out_tok->best_score = cand.score;
    return true;
}

namespace {
// A8 (DS41_SYNC_BATCH_PREFIX_SAMPLE=1): Gather B slots' persistent BF16 last_hidden into
// d_h4_a_[b, 0, :], zero streams 1..3, and set d_pre_mix_a_[b] = {1, 0, 0, 0} so
// rt_mhc_pre_mix_rmsnorm_kernel executes the exact 0-ULP identical RMSNorm reduction order.
__global__ void rt_gather_slots_last_hidden_h4_kernel(
    const __nv_bfloat16* __restrict__ d_slot_last_hidden, // [max_slots, 5120]
    const int32_t* __restrict__ d_slot_ids,               // [B]
    __nv_bfloat16* __restrict__ d_h4_a,                   // [B, 4, 5120]
    float* __restrict__ d_pre_mix_a,                      // [B, 4]
    int B,
    int max_slots
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const int sid = d_slot_ids[b];
    if (sid < 0 || sid >= max_slots) return;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kHcMult) {
        d_pre_mix_a[b * kHcMult + tid] = (tid == 0) ? 1.0f : 0.0f;
    }
    constexpr int kVec64 =
        (kHiddenSize * static_cast<int>(sizeof(__nv_bfloat16))) / static_cast<int>(sizeof(uint64_t));
    static_assert(kVec64 * static_cast<int>(sizeof(uint64_t)) ==
                  kHiddenSize * static_cast<int>(sizeof(__nv_bfloat16)));
    const auto* src = reinterpret_cast<const uint64_t*>(
        d_slot_last_hidden + static_cast<size_t>(sid) * kHiddenSize);
    auto* dst0 = reinterpret_cast<uint64_t*>(
        d_h4_a + static_cast<size_t>(b) * kHcMult * kHiddenSize);
    auto* dst1 = dst0 + kVec64;
    auto* dst2 = dst1 + kVec64;
    auto* dst3 = dst2 + kVec64;
    for (int i = tid; i < kVec64; i += static_cast<int>(blockDim.x)) {
        dst0[i] = src[i];
        dst1[i] = 0ull;
        dst2[i] = 0ull;
        dst3[i] = 0ull;
    }
}
} // namespace

bool Ds41Tp4Runtime::sample_from_slots_last_hidden_batch(
    const int32_t* slot_ids,
    const int32_t* positions,
    const ds41::SampleParams* sample_params,
    int count,
    TokenSampleOutput* out_toks,
    std::string* err_out
) {
    if (!initialized_ || !slot_ids || !positions || !out_toks || count <= 0) {
        if (err_out) *err_out = "Invalid arguments in sample_from_slots_last_hidden_batch";
        return false;
    }
    for (int i = 0; i < count; ++i) {
        if (slot_ids[i] < 0 || slot_ids[i] >= cfg_.max_slots ||
            positions[i] < 0 || positions[i] >= cfg_.max_model_len) {
            if (err_out) *err_out = "Out-of-range slot_id or position in sample_from_slots_last_hidden_batch";
            return false;
        }
        if (sample_params &&
            (!std::isfinite(sample_params[i].temperature) || sample_params[i].temperature < 0.0f)) {
            if (err_out) *err_out = "Invalid temperature in sample_from_slots_last_hidden_batch";
            return false;
        }
    }
    // Same frozen BINV and GEMV settings as the one-slot path, not what the environment says by now.
    TcDecodeGemvScopeGuard tc_gemv_guard(freeze_tc_decode_gemv(), tc_decode_gemv_, batch_invariant_exact_);
    auto_seed_overlapped_pending_ = false;
    if (async_ckpt_faulted_ || async_ckpt_fsm_.active) {
        if (!finish_pending_async_checkpoint(err_out)) return false;
    }
    if (hfd_upd_pending_ && ev_hfd_upd_done_ != nullptr) {
        if (!check_cuda(
                cudaStreamWaitEvent(stream_, ev_hfd_upd_done_, 0),
                "wait HFD before batch hidden sampling",
                err_out)) {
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
        if (err_out) *err_out = "LM head not enabled/bound in sample_from_slots_last_hidden_batch";
        return false;
    }
    if (!h_fwd_slot_ids_ || !h_fwd_seeds_ || !h_fwd_spos_ || !h_fwd_temps_ ||
        !d_lm_arg_local_ || !h_lm_arg_out_) {
        if (err_out) *err_out = "Missing pinned/packed buffers in sample_from_slots_last_hidden_batch";
        return false;
    }

    const int V_local = hw.rows;
    const int vocab_off = weights_->head_vocab_offset();

    if (teardown_quarantined()) {
        if (err_out) *err_out = "Runtime quarantined after lost GPU fence in sample_from_slots_last_hidden_batch";
        return false;
    }
    for (int off = 0; off < count; ) {
        const int B = ds41::sync_opt::batch_prefix_sample_chunk_size(
            count - off, cfg_.max_batch_tokens, logits_buf_rows_, kDecodeGraphMaxM);
        if (B <= 0) {
            if (err_out) *err_out = "Zero chunk size in sample_from_slots_last_hidden_batch";
            return false;
        }
        if (B <= 64) prepare_lm_head(B, /*needs_all_logits=*/false);
        const auto head_path = lm_head_path(B, /*needs_all_logits=*/false);
        for (int b = 0; b < B; ++b) {
            h_fwd_slot_ids_[b] = slot_ids[off + b];
            h_fwd_seeds_[b]    = sample_params ? sample_params[off + b].seed : 0ULL;
            h_fwd_spos_[b]     = static_cast<uint64_t>(positions[off + b]);
            h_fwd_temps_[b]    = sample_params ? sample_params[off + b].temperature : 0.0f;
        }
        struct BatchSampleStreamDrainGuard {
            Ds41Tp4Runtime* rt = nullptr;
            bool armed = false;
            ~BatchSampleStreamDrainGuard() noexcept {
                if (armed && rt && rt->stream_) {
                    if (cudaStreamSynchronize(rt->stream_) != cudaSuccess) {
                        rt->mark_teardown_quarantined();
                    }
                }
            }
        } drain_guard{this, false};
        if (!check_cuda(cudaMemcpyAsync(d_slot_ids_, h_fwd_slot_ids_,
                                        static_cast<size_t>(B) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_), "H2D batch sample slots", err_out)) {
            return false;
        }
        drain_guard.armed = true;
        if (!check_cuda(cudaMemcpyAsync(d_sample_seeds_, h_fwd_seeds_,
                                        static_cast<size_t>(B) * sizeof(uint64_t),
                                        cudaMemcpyHostToDevice, stream_), "H2D batch sample seeds", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_sample_pos_, h_fwd_spos_,
                                        static_cast<size_t>(B) * sizeof(uint64_t),
                                        cudaMemcpyHostToDevice, stream_), "H2D batch sample pos", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_sample_temps_, h_fwd_temps_,
                                        static_cast<size_t>(B) * sizeof(float),
                                        cudaMemcpyHostToDevice, stream_), "H2D batch sample temps", err_out)) {
            return false;
        }

        rt_gather_slots_last_hidden_h4_kernel<<<B, 256, 0, stream_>>>(
            d_slot_last_hidden_, d_slot_ids_, d_h4_a_, d_pre_mix_a_, B, cfg_.max_slots);
        rt_mhc_pre_mix_rmsnorm_kernel<<<B, 256, 0, stream_>>>(
            d_h4_a_, d_pre_mix_a_, fnw.data, fnw.dtype, d_x_norm_, B, kHiddenSize, kRmsNormEps);

        if (head_path == ds41::lmhead_g16::HeadPath::kG16) {
            if (!run_lmhead_g16(B, /*exchange=*/false, err_out)) return false;
        } else if (head_path == ds41::lmhead_g16::HeadPath::kInt8 && B <= 64) {
            const auto& ch = *target_int8_head();
            const bool use_lo4_ref = env_cert_split_nibble_lo4_refine();
            if (!check_cuda(launch_rt_cert_int8_lmhead_pass1(
                    d_x_norm_, ch, d_cert_x_norms_,
                    d_sample_seeds_, d_sample_pos_, d_sample_temps_,
                    d_cert_coarse_, d_cert_best_lb_, d_cert_seed_v_, d_cert_n_surv_,
                    B, V_local, kHiddenSize, vocab_off, stream_, false, use_lo4_ref,
                    cert_int8_wide_fused_, nullptr, lmhead_pdl_enabled_),
                    "launch_rt_cert_int8_lmhead_pass1 (batch slot_state)", err_out) ||
                !check_cuda(launch_rt_cert_int8_lmhead_rescore(
                    d_x_norm_, static_cast<const __nv_bfloat16*>(hw.data), ch, d_cert_x_norms_,
                    d_cert_seed_v_, d_sample_seeds_, d_sample_pos_, d_sample_temps_,
                    d_cert_coarse_, d_cert_best_lb_, d_cert_surv_ids_, d_cert_n_surv_,
                    d_arg_scores_, d_arg_ids_, B, V_local, kHiddenSize, vocab_off, stream_,
                    false, use_lo4_ref, 0, cert_int8_wide_fused_, lmhead_pdl_enabled_),
                    "launch_rt_cert_int8_lmhead_rescore (batch slot_state)", err_out)) {
                return false;
            }
        } else if (env_batch_invariant_exact() == 0 && !env_tc_decode_gemv() && B > 1) {
            // Preserve exact scalar M=1 GEMV accumulation order when BINV=0 and TC decode GEMV is off.
            for (int b = 0; b < B; ++b) {
                if (!check_cuda(launch_linear_dense<false, 0>(
                                    d_x_norm_ + static_cast<size_t>(b) * kHiddenSize,
                                    hw.data, hw.dtype, d_logits_local_, 1, V_local, kHiddenSize, 1.0f, nullptr, stream_),
                                "lm_head dense linear (batch slot_state scalar)", err_out)) {
                    return false;
                }
                rt_lm_head_local_argmax_kernel<<<1, 256, 0, stream_>>>(
                    d_logits_local_, d_sample_seeds_ + b, d_sample_pos_ + b, d_sample_temps_ + b,
                    d_arg_scores_ + b, d_arg_ids_ + b, 1, V_local, vocab_off, d_x_norm_ + static_cast<size_t>(b) * kHiddenSize);
                if (!check_cuda(cudaPeekAtLastError(), "rt_lm_head_local_argmax_kernel (batch slot_state scalar)", err_out)) {
                    return false;
                }
            }
        } else {
            if (!check_cuda(launch_linear_dense<false, 0>(
                                d_x_norm_, hw.data, hw.dtype, d_logits_local_, B, V_local, kHiddenSize, 1.0f, nullptr, stream_),
                            "lm_head dense linear (batch slot_state)", err_out)) {
                return false;
            }
            rt_lm_head_local_argmax_kernel<<<B, 256, 0, stream_>>>(
                d_logits_local_, d_sample_seeds_, d_sample_pos_, d_sample_temps_,
                d_arg_scores_, d_arg_ids_, B, V_local, vocab_off, d_x_norm_);
            if (!check_cuda(cudaPeekAtLastError(), "rt_lm_head_local_argmax_kernel (batch slot_state)", err_out)) {
                return false;
            }
        }

        const int blk_b = (B + 31) / 32;
        rt_lm_head_pack_arg_cands_kernel<<<blk_b, 32, 0, stream_>>>(
            d_arg_scores_, d_arg_ids_, d_lm_arg_local_, B);
        const bool batch_ok =
            check_cuda(cudaGetLastError(), "sample_from_slots_last_hidden_batch kernels", err_out) &&
            check_cuda(cudaMemcpyAsync(h_lm_arg_out_, d_lm_arg_local_,
                                       static_cast<size_t>(B) * sizeof(DistributedArgmaxCandidate),
                                       cudaMemcpyDeviceToHost, stream_), "D2H batch argmax", err_out);
        drain_guard.armed = false;
        const cudaError_t sync_err = cudaStreamSynchronize(stream_);
        if (sync_err != cudaSuccess) {
            // Latch quarantine BEFORE any allocating diagnostic formatting in check_cuda()!
            mark_teardown_quarantined();
            (void)check_cuda(sync_err, "sync sample_from_slots_last_hidden_batch", err_out);
            return false;
        }
        if (!batch_ok) {
            return false;
        }

        for (int b = 0; b < B; ++b) {
            if (slot_state_faulted_at(slot_ids[off + b], positions[off + b])) {
                h_lm_arg_out_[b].score = ds41::numeric_guard::fault_score();
            }
        }
        if (weights_->world_size() > 1) {
            const uint32_t seq = comm_seq_++;
            if (!reduce_lm_head_argmax(h_lm_arg_out_, B, seq)) {
                if (err_out) *err_out = "TP4 allreduce_argmax failed in sample_from_slots_last_hidden_batch";
                return false;
            }
        }
        for (int b = 0; b < B; ++b) {
            out_toks[off + b].token_id   = h_lm_arg_out_[b].token_id;
            out_toks[off + b].best_score = h_lm_arg_out_[b].score;
        }
        off += B;
    }
    return true;
}

// Fills h_masked_->in for these rows, without masks.
bool Ds41Tp4Runtime::stored_rows_ready(const ds41::grammar::MaskedRow* rows, int n, std::string* err_out) {
    const auto fail = [&](const char* why) {
        if (err_out) *err_out = std::string("stored rows: ") + why;
        return false;
    };
    if (!initialized_ || !rows || n <= 0 || n > MaskedDrawInput::kRows) return fail("invalid arguments");
    const auto& fnw = weights_->final_norm();
    const auto& hw  = weights_->head_weight();
    if (!fnw.valid() || !hw.valid() || !masked_draws_ready()) return fail("no head or no buffers");
    if (teardown_quarantined()) return fail("runtime quarantined after a lost GPU fence");
    const int pass_rows = std::min(dspark_last_batch_m_, dspark_max_tap_rows_);
    auto& in = h_masked_->in;
    for (int i = 0; i < n; ++i) {
        const auto& r = rows[i];
        if (r.slot < 0 || r.slot >= cfg_.max_slots || r.position < 0 || r.batch_row >= pass_rows) return fail("row out of range");
        if (r.batch_row >= 0 && !batch_row_validity_.hidden_valid(r.batch_row, dspark_max_tap_rows_)) {
            return fail("row not captured in compact SP pass");
        }
        in.seeds[i]  = r.seed;
        in.pos[i]    = static_cast<uint64_t>(r.position);
        in.temps[i]  = r.temperature;
        in.active[i] = 1u;
        for (int s = 0; s < kHcMult; ++s) in.pre_mix[i][s] = s == 0 ? 1.0f : 0.0f;
    }
    return true;
}

// Queues the norm and the dense head for them. d_logits: [n, head rows]. `mask_words`: words of h_masked_->in.masks that go along.
template <class Check>
bool Ds41Tp4Runtime::queue_stored_rows(const ds41::grammar::MaskedRow* rows, int n, size_t mask_words, float* d_logits,
                                       const Check& check) {
    const auto& fnw = weights_->final_norm();
    const auto& hw  = weights_->head_weight();
    TcDecodeGemvScopeGuard tc_gemv_guard(freeze_tc_decode_gemv(), tc_decode_gemv_, batch_invariant_exact_);
    for (int i = 0; i < n; ++i) { // the stored state has its four streams mixed already
        const __nv_bfloat16* src = rows[i].batch_row >= 0
            ? d_batch_last_hidden_ + static_cast<size_t>(rows[i].batch_row) * kHiddenSize
            : d_slot_last_hidden_ + static_cast<size_t>(rows[i].slot) * kHiddenSize;
        if (!check(cudaMemcpyAsync(d_masked_->h4[i][0], src, kHiddenSize * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream_), "stored rows hidden")) return false;
    }
    const size_t in_bytes = offsetof(MaskedDrawInput, masks) + mask_words * sizeof(uint32_t);
    if (!check(cudaMemcpyAsync(&d_masked_->in, &h_masked_->in, in_bytes, cudaMemcpyHostToDevice, stream_),
               "stored rows inputs")) return false;
    rt_mhc_pre_mix_rmsnorm_kernel<<<n, 256, 0, stream_>>>(
        &d_masked_->h4[0][0][0], &d_masked_->in.pre_mix[0][0], fnw.data, fnw.dtype, &d_masked_->x_norm[0][0],
        n, kHiddenSize, kRmsNormEps);
    return check(launch_linear_dense<false, 0>(&d_masked_->x_norm[0][0], hw.data, hw.dtype, d_logits,
                                               n, hw.rows, kHiddenSize, 1.0f, nullptr, stream_), "stored rows head");
}

// A copy can fail after earlier copies were queued. Always fence, quarantine a
// lost fence and vote before formatting any CUDA or transport error.
template <class Queue>
bool Ds41Tp4Runtime::run_stored_rows(const Queue& queue, bool gather, std::string* err_out) {
    cudaError_t error = cudaSuccess;
    const char* what = gather ? "row logits all-gather failed" : "stored rows failed";
    const auto check = [&](cudaError_t e, const char* op) noexcept {
        const auto clt = ds41_consume_cublaslt_fatal();
        error = e == cudaSuccess ? clt : e;
        if (error != cudaSuccess) what = op;
        return error == cudaSuccess;
    };
    bool ok = false;
    try {
        ok = queue(check);
    } catch (...) {
        what = "exception queuing stored rows";
    }
    const cudaError_t sync = cudaStreamSynchronize(stream_);
    if (sync != cudaSuccess) {
        mark_teardown_quarantined();
        ok = check(sync, "sync stored rows");
    }
    if (ok && gather && comm_.check_fault) { // a timed-out peer can leave old logits without a CUDA error
        what = "row logits ring fault";
        try { ok = comm_.check_fault(); } catch (...) { ok = false; }
    }
    bool all = false;
    const bool voted = vote_all_ranks(ok, &all);
    if (ok && voted && all) return true;
    if (err_out && err_out->empty()) {
        if (error != cudaSuccess) (void)check_cuda(error, what, err_out);
        else if (!ok) *err_out = what;
        else *err_out = voted ? "stored rows: another rank failed" : "stored rows: rank vote failed";
    }
    return false;
}

bool Ds41Tp4Runtime::sample_rows_masked(
    const ds41::grammar::MaskedRow* rows,
    int n,
    const uint32_t* masks,
    TokenSampleOutput* out,
    std::string* err_out,
    bool* fault_witness
) {
    const auto fail = [&](const char* why) {
        if (err_out) *err_out = std::string("sample_rows_masked: ") + why;
        return false;
    };
    const auto queue = [&](const auto& check) {
        if (!masks || !out) return fail("invalid arguments");
        if (!stored_rows_ready(rows, n, err_out)) return false;
        constexpr uint32_t kWords = ds41::grammar::vocab_words(kVocabSize);
        const size_t mask_words = static_cast<size_t>(n) * kWords;
        std::memcpy(h_masked_->in.masks, masks, mask_words * sizeof(uint32_t));
        if (!queue_stored_rows(rows, n, mask_words, d_masked_logits_, check)) return false;
        rt_lm_head_local_argmax_kernel<true><<<n, 256, 0, stream_>>>(
            d_masked_logits_, d_masked_->in.seeds, d_masked_->in.pos, d_masked_->in.temps, d_masked_->scores, d_masked_->ids,
            n, weights_->head_weight().rows, weights_->head_vocab_offset(), &d_masked_->x_norm[0][0], d_masked_->in.masks, d_masked_->in.active,
            static_cast<int>(kWords));
        rt_lm_head_pack_arg_cands_kernel<<<1, 32, 0, stream_>>>(d_masked_->scores, d_masked_->ids, h_masked_->best, n);
        return check(cudaGetLastError(), "masked draw kernels");
    };
    if (!run_stored_rows(queue, /*gather=*/false, err_out)) return false;

    auto* best = h_masked_->best;
    for (int i = 0; i < n; ++i) {
        if (slot_state_faulted_at(rows[i].slot, rows[i].position)) {
            best[i].score = ds41::numeric_guard::fault_score();
            best[i].pad = 1;
        } else if (best[i].score == ds41::numeric_guard::fault_score() && last_row_faulted(rows[i].batch_row)) {
            best[i].pad = 1; // the winning rank saw this row fail verification too
        }
    }
    if (weights_->world_size() > 1) {
        const uint32_t seq = comm_seq_++;
        if (!reduce_lm_head_argmax(best, n, seq)) return fail("allreduce_argmax failed");
    }
    for (int i = 0; i < n; ++i) {
        out[i].token_id   = best[i].token_id;
        out[i].best_score = best[i].score;
        if (fault_witness) fault_witness[i] = best[i].pad != 0;
    }
    return true;
}

bool Ds41Tp4Runtime::gather_row_logits(const ds41::grammar::MaskedRow* rows, int n, const float** out, std::string* err_out) {
    if (out) *out = nullptr;
    const auto fail = [&](const char* why) {
        if (err_out) *err_out = std::string("gather_row_logits: ") + why;
        return false;
    };
    // Every rank fills a part of the same size. Rank 0 has the longest cut of the vocabulary.
    const int W = weights_ ? weights_->world_size() : 1, rank = weights_ ? weights_->rank() : 0;
    const size_t part = static_cast<size_t>(n) * static_cast<size_t>(ds41::tp::vocab_range(0, W).size());
    const auto queue_head = [&](const auto& check) {
        if (!row_logits_ready()) return fail("not available with these weights and settings");
        return stored_rows_ready(rows, n, err_out) &&
               queue_stored_rows(rows, n, 0u, d_masked_logits_ + static_cast<size_t>(rank) * part, check) &&
               check(cudaGetLastError(), "row logits head");
    };
    const auto queue_gather = [&](const auto& check) {
        if (W > 1 && !comm_.allgather_bytes(d_masked_logits_ + static_cast<size_t>(rank) * part, d_masked_logits_,
                                            part * sizeof(float), stream_, comm_seq_++)) return false;
        for (int r = 0; h_row_logits_ && r < W; ++r) {
            const auto cut = ds41::tp::vocab_range(r, W);
            const size_t width = static_cast<size_t>(cut.size()) * sizeof(float);
            if (!check(cudaMemcpy2DAsync(h_row_logits_ + cut.first, kVocabSize * sizeof(float),
                                         d_masked_logits_ + static_cast<size_t>(r) * part, width, width, static_cast<size_t>(n),
                                         cudaMemcpyDeviceToHost, stream_), "row logits")) return false;
        }
        return true;
    };
    // The first vote keeps every rank out of the all-gather if one cannot take part, so it waits for the head. The second one
    // keeps rank 0 from taking logits before every rank is through.
    if (!run_stored_rows(queue_head, /*gather=*/false, err_out)) return false;
    if (!run_stored_rows(queue_gather, /*gather=*/true, err_out)) return false;
    if (out) *out = h_row_logits_;
    return true;
}
