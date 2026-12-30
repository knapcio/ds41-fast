// src/runtime/30_dspark_window.cuh — DSpark window state, tap commits, and drafter scratch management
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/30_dspark_window.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// Stock 3-Layer DSpark (`mtp.0/1/2`) Drafter Runtime Implementation
// ============================================================================

bool Ds41Tp4Runtime::commit_slot_tap_from_batch(
    int slot_id,
    int batch_row,
    std::string* err_out
) {
    if (!initialized_) {
        if (err_out) *err_out = "Ds41Tp4Runtime not initialized";
        return false;
    }
    if (slot_id < 0 || slot_id >= cfg_.max_slots ||
        batch_row < 0 || batch_row >= std::min(dspark_last_batch_m_, dspark_max_tap_rows_)) {
        if (err_out) *err_out = "Invalid slot_id or batch_row in commit_slot_tap_from_batch";
        return false;
    }
    if (!batch_row_validity_.tap_valid(batch_row, dspark_max_tap_rows_) ||
        !batch_row_validity_.hidden_valid(batch_row, dspark_max_tap_rows_)) {
        if (err_out) *err_out = "batch_row was not captured in compact SP pass (commit_slot_tap_from_batch)";
        return false;
    }
    if (async_ckpt_faulted_ || async_ckpt_fsm_.active) {
        if (!finish_pending_async_checkpoint(err_out)) return false;
    }

    const size_t tap_elems = static_cast<size_t>(dspark_num_taps_) * kHiddenSize;
    if (!check_cuda(cudaMemcpyAsync(
            d_slot_taps_ + static_cast<size_t>(slot_id) * tap_elems,
            d_batch_taps_ + static_cast<size_t>(batch_row) * tap_elems,
            tap_elems * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_), "D2D commit_slot_tap", err_out)) {
        return false;
    }
    if (!check_cuda(cudaMemcpyAsync(
            d_slot_last_hidden_ + static_cast<size_t>(slot_id) * kHiddenSize,
            d_batch_last_hidden_ + static_cast<size_t>(batch_row) * kHiddenSize,
            static_cast<size_t>(kHiddenSize) * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_), "D2D commit_slot_hidden", err_out)) {
        return false;
    }
    return true;
}

void Ds41Tp4Runtime::sync_dspark_slot_state(int slot_id) noexcept {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= dspark_win_last_pos_.size()) return;
    const size_t si = static_cast<size_t>(slot_id);
    const uint64_t ep = kv_pool_.slot_reset_epoch(slot_id);
    const int seq_len = kv_pool_.slot_seq_len(slot_id);
    if (dspark_win_slot_epoch_[si] != ep) {
        dspark_win_slot_epoch_[si] = ep;
        dspark_win_last_pos_[si] = -1;
        dspark_win_valid_count_[si] = 0;
    } else if (dspark_win_last_pos_[si] >= seq_len) {
        if (seq_len <= 0) {
            dspark_win_last_pos_[si] = -1;
            dspark_win_valid_count_[si] = 0;
        } else {
            const int dropped = dspark_win_last_pos_[si] - (seq_len - 1);
            dspark_win_last_pos_[si] = seq_len - 1;
            dspark_win_valid_count_[si] = std::max(0, dspark_win_valid_count_[si] - dropped);
        }
    }
}

void Ds41Tp4Runtime::record_dspark_win_pos(int slot_id, int32_t pos) noexcept {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= dspark_win_last_pos_.size() || pos < 0) return;
    sync_dspark_slot_state(slot_id);
    const size_t si = static_cast<size_t>(slot_id);
    if (dspark_win_last_pos_[si] < 0) {
        dspark_win_last_pos_[si] = pos;
        dspark_win_valid_count_[si] = 1;
    } else if (pos == dspark_win_last_pos_[si] + 1) {
        dspark_win_last_pos_[si] = pos;
        dspark_win_valid_count_[si] = std::min(kSwaWindow, dspark_win_valid_count_[si] + 1);
    } else if (pos >= dspark_win_last_pos_[si] - dspark_win_valid_count_[si] + 1 &&
               pos <= dspark_win_last_pos_[si]) {
        // Idempotent rewrite inside existing valid window
    } else {
        dspark_win_last_pos_[si] = pos;
        dspark_win_valid_count_[si] = 1;
    }
}

bool Ds41Tp4Runtime::defer_dspark_seed_enabled() const noexcept {
    return defer_dspark_seed_;
}

bool Ds41Tp4Runtime::effective_dspark_fast_p17f() const noexcept {
    return dspark_fast_p17f_;
}

bool Ds41Tp4Runtime::effective_dspark_ring_graph() const noexcept {
    const bool freeze = a1_prologue_commit_fix_ || (weights_ && weights_->world_size() > 1);
    return freeze ? dspark_ring_graph_ : env_dspark_ring_graph();
}

bool Ds41Tp4Runtime::effective_dspark_graph() const noexcept {
    const bool freeze = a1_prologue_commit_fix_ || (weights_ && weights_->world_size() > 1);
    return freeze ? dspark_graph_ : env_dspark_graph();
}

bool Ds41Tp4Runtime::effective_tc_decode_gemv() const noexcept {
    return freeze_tc_decode_gemv() ? tc_decode_gemv_ : env_tc_decode_gemv();
}

bool Ds41Tp4Runtime::effective_decode_fused() const noexcept {
    return freeze_tc_decode_gemv() ? decode_fused_ : env_decode_fused();
}

bool Ds41Tp4Runtime::effective_dspark_body_opt() const noexcept {
    return freeze_tc_decode_gemv() ? dspark_body_opt_ : env_dspark_body_opt();
}

int Ds41Tp4Runtime::effective_batch_invariant_exact() const noexcept {
    return freeze_tc_decode_gemv() ? batch_invariant_exact_ : env_batch_invariant_exact();
}

bool Ds41Tp4Runtime::m192_on(unsigned bit, int M, bool force_prefill_kernels, bool sp_active) const noexcept {
    return ds41::m192_fast::kernel_on(decode_m192_mask_, bit, M,
        /*decode=*/!forward_is_prefill_ && !force_prefill_kernels && !sp_active, env_batch_invariant_exact() > 0);
}

bool Ds41Tp4Runtime::effective_dspark_win_kv() const noexcept {
    const bool freeze = a1_prologue_commit_fix_ || (weights_ && weights_->world_size() > 1);
    return freeze ? dspark_win_kv_ : env_dspark_win_kv();
}

bool Ds41Tp4Runtime::effective_dspark_dense_fp4_want() const noexcept {
    const bool freeze = a1_prologue_commit_fix_ || (weights_ && weights_->world_size() > 1);
    return freeze ? dspark_dense_fp4_want_ : ds41::dspark_diet_p20a::env_dspark_dense_fp4();
}

bool Ds41Tp4Runtime::effective_dspark_direct_mr() const noexcept {
    const bool freeze = a1_prologue_commit_fix_ || (weights_ && weights_->world_size() > 1);
    return freeze ? dspark_direct_mr_ : ds41::dspark_diet_p20a::env_dspark_direct_mr();
}

int Ds41Tp4Runtime::effective_dspark_mk_int8_tristate() const noexcept {
    const bool freeze = a1_prologue_commit_fix_ || (weights_ && weights_->world_size() > 1);
    return freeze ? dspark_mk_int8_tristate_ : ds41::dspark_diet_p20a::env_tristate("DS41_DSPARK_MK_INT8");
}

int Ds41Tp4Runtime::effective_dspark_c16_blk() const noexcept {
    return dspark_c16_blk_;
}

bool Ds41Tp4Runtime::flush_and_sync_pending_dspark_window(
    std::string* err_out,
    bool defer_fault_poison
) {
    if (!initialized_) return true;
    InflightDsparkWinGuard inflight_win_guard{this, true};
    // Force local 0-ULP main_proj (zero collectives) so rank-local CUDA errors
    // cannot strand peers in allgather_bf16 before the enclosing vote.
    if (has_pending_dspark_seed()) {
        if (!flush_pending_dspark_seed_with_reason(
                err_out, ds41::multislot_sync::BatchWinFlushReason::OutsideDraft,
                /*force_local_main_proj=*/true)) {
            return false;
        }
    }
    if (has_inflight_dspark_win_slots()) {
        if (!check_cuda(cudaStreamSynchronize(stream_), "sync pending dspark window", err_out)) {
            return false;
        }
        const auto& fault_fn = (defer_fault_poison && comm_.probe_fault)
            ? comm_.probe_fault
            : comm_.check_fault;
        if (fault_fn && !fault_fn()) {
            if (err_out) *err_out = "TP4 comm/ring fault detected during pending dspark window sync";
            return false;
        }
        inflight_win_guard.retire_synced();
    } else {
        inflight_win_guard.disarm();
    }
    return true;
}

void Ds41Tp4Runtime::reset_dspark_window_slot(int slot_id) noexcept {
    clear_inflight_dspark_win_slot(slot_id);
    if (auto* ps = h_c1_; ps && ps->plan.slot == slot_id) ps->discard();
    if (pending_dspark_seed_ && pending_dspark_seed_count_ > 0) {
        bool any_left = false;
        for (int i = 0; i < pending_dspark_seed_count_; ++i) {
            if (pending_dspark_seed_slots_[static_cast<size_t>(i)] == slot_id) {
                pending_dspark_seed_slots_[static_cast<size_t>(i)] = -1;
            } else if (pending_dspark_seed_slots_[static_cast<size_t>(i)] >= 0) {
                any_left = true;
            }
        }
        if (!any_left) {
            pending_dspark_seed_ = false;
            pending_dspark_seed_count_ = 0;
        }
    }
    if (!pending_batch_seed_slots_.empty()) {
        size_t w = 0u;
        for (size_t r = 0u; r < pending_batch_seed_slots_.size(); ++r) {
            if (pending_batch_seed_slots_[r] != slot_id) {
                if (w != r) {
                    pending_batch_seed_slots_[w] = pending_batch_seed_slots_[r];
                    pending_batch_seed_rows_[w]  = pending_batch_seed_rows_[r];
                    pending_batch_seed_pos_[w]   = pending_batch_seed_pos_[r];
                }
                ++w;
            }
        }
        pending_batch_seed_slots_.resize(w);
        pending_batch_seed_rows_.resize(w);
        pending_batch_seed_pos_.resize(w);
    }
    if (pending_batch_win_commit_ && pending_batch_win_commit_count_ > 0) {
        int remaining = 0;
        for (int i = 0; i < pending_batch_win_commit_count_; ++i) {
            if (pending_batch_win_slots_[static_cast<size_t>(i)] == slot_id) {
                pending_batch_win_slots_[static_cast<size_t>(i)] = -1;
            } else if (pending_batch_win_slots_[static_cast<size_t>(i)] >= 0) {
                ++remaining;
            }
        }
        if (remaining == 0) {
            pending_batch_win_commit_ = false;
            pending_batch_win_commit_count_ = 0;
            ++multislot_sync_stats_.a1_invalidated_before_flush;
        }
    }
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= dspark_win_last_pos_.size()) return;
    clear_pre_think_slot_state(slot_id);
    const size_t si = static_cast<size_t>(slot_id);
    dspark_win_slot_epoch_[si] = kv_pool_.slot_reset_epoch(slot_id);
    dspark_win_last_pos_[si] = -1;
    dspark_win_valid_count_[si] = 0;
}

void Ds41Tp4Runtime::truncate_dspark_window_slot(int slot_id, int new_len) noexcept {
    if (auto* ps = h_c1_; ps && ps->reusable && ps->plan.slot == slot_id)
        ps->discard();
    if (pending_dspark_seed_ && pending_dspark_seed_count_ > 0) {
        bool any_left = false;
        for (int i = 0; i < pending_dspark_seed_count_; ++i) {
            if (pending_dspark_seed_slots_[static_cast<size_t>(i)] == slot_id &&
                pending_dspark_seed_pos_[static_cast<size_t>(i)] >= new_len) {
                pending_dspark_seed_slots_[static_cast<size_t>(i)] = -1;
            } else if (pending_dspark_seed_slots_[static_cast<size_t>(i)] >= 0) {
                any_left = true;
            }
        }
        if (!any_left) {
            pending_dspark_seed_ = false;
            pending_dspark_seed_count_ = 0;
        }
    }
    if (!pending_batch_seed_slots_.empty()) {
        size_t w = 0u;
        for (size_t r = 0u; r < pending_batch_seed_slots_.size(); ++r) {
            if (!(pending_batch_seed_slots_[r] == slot_id && pending_batch_seed_pos_[r] >= new_len)) {
                if (w != r) {
                    pending_batch_seed_slots_[w] = pending_batch_seed_slots_[r];
                    pending_batch_seed_rows_[w]  = pending_batch_seed_rows_[r];
                    pending_batch_seed_pos_[w]   = pending_batch_seed_pos_[r];
                }
                ++w;
            }
        }
        pending_batch_seed_slots_.resize(w);
        pending_batch_seed_rows_.resize(w);
        pending_batch_seed_pos_.resize(w);
    }
    if (pending_batch_win_commit_ && pending_batch_win_commit_count_ > 0) {
        int remaining = 0;
        for (int i = 0; i < pending_batch_win_commit_count_; ++i) {
            if (pending_batch_win_slots_[static_cast<size_t>(i)] == slot_id &&
                pending_batch_win_pos_[static_cast<size_t>(i)] >= new_len) {
                pending_batch_win_slots_[static_cast<size_t>(i)] = -1;
            } else if (pending_batch_win_slots_[static_cast<size_t>(i)] >= 0) {
                ++remaining;
            }
        }
        if (remaining == 0) {
            pending_batch_win_commit_ = false;
            pending_batch_win_commit_count_ = 0;
            ++multislot_sync_stats_.a1_invalidated_before_flush;
        }
    }
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= dspark_win_last_pos_.size()) return;
    sync_dspark_slot_state(slot_id);
    const size_t si = static_cast<size_t>(slot_id);
    if (new_len <= 0) {
        dspark_win_last_pos_[si] = -1;
        dspark_win_valid_count_[si] = 0;
    } else if (dspark_win_last_pos_[si] >= new_len) {
        const int dropped = dspark_win_last_pos_[si] - (new_len - 1);
        dspark_win_last_pos_[si] = new_len - 1;
        dspark_win_valid_count_[si] = std::max(0, dspark_win_valid_count_[si] - dropped);
    }
}

bool Ds41Tp4Runtime::should_shard_dspark_main_proj(int count) const noexcept {
    if (!weights_) return false;
    return d_sharded_ag_tx_ != nullptr && d_sharded_ag_buf_ != nullptr &&
           count >= 1 && count <= sharded_max_m_ &&
           count <= ds41::sharded::kShardMainProjMaxM &&
           tp_policy_.sharded_main_proj &&
           static_cast<bool>(comm_.allgather_bf16) &&
           (kHiddenSize % 128) == 0 &&
           dspark_shard_main_proj_;
}

l2pf_windows::Span Ds41Tp4Runtime::dspark_draft_head_span() const noexcept {
    if (dspark_head_g16_) {
        const auto& g16 = weights_->lmhead_g16();
        return {g16.coarse, static_cast<size_t>(std::max(0, g16.vocab_local) / ds41::lmhead_g16::kTileRows) *
                                ds41::lmhead_g16::kTileBytes};
    }
    if (h_dspark_meta_slab_ == nullptr) return {};
    const auto& s = *static_cast<const ds41::dspark_p17f::DsparkHostState*>(h_dspark_meta_slab_);
    if (const auto& v = draft_vocab_packed_; v.packed7.draft5) return {v.packed7.draft5, v.draft5_bytes};
    if (s.packed7.draft5) return {s.packed7.draft5, s.draft5_bytes};
    return {s.packed7.tiles, s.packed7_bytes};
}

bool Ds41Tp4Runtime::should_shard_dspark_qkv(int count) const noexcept {
    if (!weights_) return false;
    if (d_sharded_ag_tx_ == nullptr || d_sharded_ag_buf_ == nullptr ||
        count < 1 || count > sharded_max_m_) {
        return false;
    }
    const int W = weights_->world_size();
    const bool freeze = a1_prologue_commit_fix_ || (W > 1);
    if (freeze) {
        return tp_policy_.sharded_qkv &&
               static_cast<bool>(comm_.allgather_bf16) &&
               dspark_shard_qkv_ &&
               count <= dspark_shard_qkv_max_m_ &&
               ((kQLoraRank & 3) == 0) && ((kHeadDim & 3) == 0);
    }
    return ds41::sharded::should_shard_qkv(
        W, count, kQLoraRank, kHeadDim, static_cast<bool>(comm_.allgather_bf16),
        comm_.ring_decode_ag_enabled, /*sp_active=*/false);
}

void Ds41Tp4Runtime::invalidate_dspark_win_slots(const int32_t* slots, int count) noexcept {
    if (!slots || count <= 0) return;
    for (int i = 0; i < count; ++i) {
        const int sid = slots[i];
        if (sid >= 0 && static_cast<size_t>(sid) < dspark_win_last_pos_.size()) {
            dspark_win_last_pos_[static_cast<size_t>(sid)] = -1;
            dspark_win_valid_count_[static_cast<size_t>(sid)] = 0;
            clear_inflight_dspark_win_slot(sid);
        }
    }
}

void Ds41Tp4Runtime::mark_inflight_dspark_win_slots(const int32_t* slots, int count) noexcept {
    if (!slots || count <= 0) return;
    for (int i = 0; i < count; ++i) {
        const int sid = slots[i];
        if (sid >= 0 && sid < 128) {
            inflight_dspark_win_slots_[static_cast<size_t>(sid >> 6)] |= (1ULL << (sid & 63));
        }
    }
}

void Ds41Tp4Runtime::clear_inflight_dspark_win_slot(int slot_id) noexcept {
    if (slot_id >= 0 && slot_id < 128) {
        inflight_dspark_win_slots_[static_cast<size_t>(slot_id >> 6)] &= ~(1ULL << (slot_id & 63));
    }
}

bool Ds41Tp4Runtime::has_inflight_dspark_win_slots() const noexcept {
    return (inflight_dspark_win_slots_[0] | inflight_dspark_win_slots_[1]) != 0ULL;
}

bool Ds41Tp4Runtime::has_inflight_dspark_win_slot(int slot_id) const noexcept {
    if (slot_id < 0 || slot_id >= 128) return false;
    return (inflight_dspark_win_slots_[static_cast<size_t>(slot_id >> 6)] & (1ULL << (slot_id & 63))) != 0ULL;
}

void Ds41Tp4Runtime::clear_inflight_dspark_win_slots() noexcept {
    inflight_dspark_win_slots_.fill(0ULL);
}

void Ds41Tp4Runtime::invalidate_inflight_dspark_win_slots() noexcept {
    bool any = false;
    for (size_t w = 0; w < inflight_dspark_win_slots_.size(); ++w) {
        uint64_t m = inflight_dspark_win_slots_[w];
        inflight_dspark_win_slots_[w] = 0ULL;
        while (m != 0ULL) {
            const int bit = __builtin_ctzll(m);
            m &= (m - 1ULL);
            const size_t sid = w * 64u + static_cast<size_t>(bit);
            if (sid < dspark_win_last_pos_.size()) {
                dspark_win_last_pos_[sid] = -1;
                dspark_win_valid_count_[sid] = 0;
                any = true;
            }
        }
    }
    if (any) ++multislot_sync_stats_.a1_inflight_invalidated_on_err;
}

bool Ds41Tp4Runtime::flush_pending_batch_win_commit(
    std::string* err_out,
    ds41::multislot_sync::BatchWinFlushReason reason
) {
    if (!pending_batch_win_commit_) return true;
    const int raw_cnt = pending_batch_win_commit_count_;
    pending_batch_win_commit_ = false;
    pending_batch_win_commit_count_ = 0;
    if (raw_cnt <= 0 || !has_dspark() || !effective_dspark_win_kv()) {
        if (raw_cnt > 0) invalidate_dspark_win_slots(pending_batch_win_slots_.data(), raw_cnt);
        ++multislot_sync_stats_.a1_invalidated_before_flush;
        return true;
    }
    int32_t s_arr[kSwaWindow];
    int32_t r_arr[kSwaWindow];
    int32_t p_arr[kSwaWindow];
    int n_valid = 0;
    for (int i = 0; i < raw_cnt && i < kSwaWindow; ++i) {
        if (pending_batch_win_slots_[static_cast<size_t>(i)] >= 0) {
            s_arr[n_valid] = pending_batch_win_slots_[static_cast<size_t>(i)];
            r_arr[n_valid] = pending_batch_win_rows_[static_cast<size_t>(i)];
            p_arr[n_valid] = pending_batch_win_pos_[static_cast<size_t>(i)];
            ++n_valid;
        }
    }
    if (n_valid <= 0) {
        ++multislot_sync_stats_.a1_invalidated_before_flush;
        return true;
    }
    struct WinCommitAbortGuard {
        Ds41Tp4Runtime* rt = nullptr;
        const int32_t* slots = nullptr;
        int count = 0;
        bool armed = true;
        ~WinCommitAbortGuard() noexcept {
            if (armed && rt && slots && count > 0) {
                rt->invalidate_dspark_win_slots(slots, count);
                ++rt->multislot_sync_stats_.a1_invalidated_before_flush;
            }
        }
    } abort_guard{this, s_arr, n_valid, true};
    if (!commit_dspark_window_from_batch(s_arr, r_arr, p_arr, n_valid, err_out, /*defer_to_draft_prologue=*/false)) {
        return false;
    }
    abort_guard.armed = false;
    multislot_sync_stats_.record_batch_win_flush(reason);
    return true;
}

bool Ds41Tp4Runtime::flush_pending_dspark_seed_with_reason(
    std::string* err_out,
    ds41::multislot_sync::BatchWinFlushReason reason,
    bool force_local_main_proj
) {
    // Drain all three pending queues into local storage before issuing any
    // commit so recursive calls cannot invert chronological ordering.
    std::vector<int32_t> b_slots = std::move(pending_batch_seed_slots_);
    std::vector<int32_t> b_rows  = std::move(pending_batch_seed_rows_);
    std::vector<int32_t> b_pos   = std::move(pending_batch_seed_pos_);
    pending_batch_seed_slots_.clear();
    pending_batch_seed_rows_.clear();
    pending_batch_seed_pos_.clear();

    const bool had_win_commit = pending_batch_win_commit_;
    int32_t w_slots[kSwaWindow];
    int32_t w_rows[kSwaWindow];
    int32_t w_pos[kSwaWindow];
    int w_valid = 0;
    if (had_win_commit) {
        const int raw_cnt = pending_batch_win_commit_count_;
        pending_batch_win_commit_ = false;
        pending_batch_win_commit_count_ = 0;
        if (raw_cnt > 0 && has_dspark() && effective_dspark_win_kv()) {
            for (int i = 0; i < raw_cnt && i < kSwaWindow; ++i) {
                if (pending_batch_win_slots_[static_cast<size_t>(i)] >= 0) {
                    w_slots[w_valid] = pending_batch_win_slots_[static_cast<size_t>(i)];
                    w_rows[w_valid]  = pending_batch_win_rows_[static_cast<size_t>(i)];
                    w_pos[w_valid]   = pending_batch_win_pos_[static_cast<size_t>(i)];
                    ++w_valid;
                }
            }
        } else if (raw_cnt > 0) {
            invalidate_dspark_win_slots(pending_batch_win_slots_.data(), raw_cnt);
        }
        if (w_valid <= 0) {
            ++multislot_sync_stats_.a1_invalidated_before_flush;
        }
    }

    int seed_cnt = 0;
    if (pending_dspark_seed_) {
        seed_cnt = pending_dspark_seed_count_;
        pending_dspark_seed_ = false;
        pending_dspark_seed_count_ = 0;
    }

    // RAII guard ensures all drained pending slots are invalidated on BOTH false
    // return AND exception unwinding (e.g. std::bad_alloc during CUDA error formatting).
    struct DrainAbortGuard {
        Ds41Tp4Runtime* rt = nullptr;
        const int32_t* seed_slots = nullptr;
        int seed_rem = 0;
        const std::vector<int32_t>* b_slots = nullptr;
        const int32_t* w_slots = nullptr;
        int* w_valid = nullptr;
        bool armed = true;
        ~DrainAbortGuard() noexcept {
            if (!armed || !rt) return;
            if (seed_slots && seed_rem > 0) rt->invalidate_dspark_win_slots(seed_slots, seed_rem);
            if (b_slots && !b_slots->empty()) {
                rt->invalidate_dspark_win_slots(b_slots->data(), static_cast<int>(b_slots->size()));
            }
            if (w_slots && w_valid && *w_valid > 0) {
                rt->invalidate_dspark_win_slots(w_slots, *w_valid);
                ++rt->multislot_sync_stats_.a1_invalidated_before_flush;
                *w_valid = 0;
            }
        }
    } drain_guard{this, pending_dspark_seed_slots_.data(), seed_cnt, &b_slots, w_slots, &w_valid, true};

    if (seed_cnt > 0 && has_dspark() && d_dspark_seed_taps_ != nullptr) {
        const size_t tap_dim = static_cast<size_t>(weights_->dspark().num_taps) * kHiddenSize;
        int i = 0;
        while (i < seed_cnt) {
            while (i < seed_cnt && pending_dspark_seed_slots_[static_cast<size_t>(i)] < 0) ++i;
            const int run_start = i;
            while (i < seed_cnt && pending_dspark_seed_slots_[static_cast<size_t>(i)] >= 0) ++i;
            const int run_len = i - run_start;
            if (run_len > 0) {
                if (!seed_dspark_window_from_taps_dev(
                        d_dspark_seed_taps_ + static_cast<size_t>(run_start) * tap_dim,
                        pending_dspark_seed_slots_.data() + run_start,
                        pending_dspark_seed_pos_.data() + run_start,
                        run_len,
                        err_out,
                        force_local_main_proj)) {
                    return false;
                }
            }
        }
    }
    drain_guard.seed_rem = 0;
    if (!b_slots.empty()) {
        if (!commit_dspark_window_from_batch_impl(
                b_slots.data(), b_rows.data(), b_pos.data(),
                static_cast<int>(b_slots.size()), err_out, /*defer_to_draft_prologue=*/false, force_local_main_proj)) {
            return false;
        }
    }
    drain_guard.b_slots = nullptr;
    if (w_valid > 0) {
        if (!commit_dspark_window_from_batch_impl(
                w_slots, w_rows, w_pos, w_valid, err_out, /*defer_to_draft_prologue=*/false, force_local_main_proj)) {
            return false;
        }
        drain_guard.armed = false;
        multislot_sync_stats_.record_batch_win_flush(reason);
    } else {
        drain_guard.armed = false;
    }
    return true;
}

bool Ds41Tp4Runtime::flush_pending_dspark_seed(std::string* err_out) {
    return flush_pending_dspark_seed_with_reason(
        err_out, ds41::multislot_sync::BatchWinFlushReason::OutsideDraft);
}

bool Ds41Tp4Runtime::defer_dspark_window_from_batch(
    const int32_t* slot_ids,
    const int32_t* batch_rows,
    const int32_t* positions,
    int count,
    std::string* err_out
) {
    if (!initialized_) {
        if (err_out) *err_out = "Ds41Tp4Runtime not initialized";
        return false;
    }
    if (!has_dspark() || count <= 0 || !effective_dspark_win_kv()) return true;
    if (!slot_ids || !batch_rows || !positions) {
        if (err_out) *err_out = "Null pointer in defer_dspark_window_from_batch";
        return false;
    }
    if (!ds41::packed_sp::validate_batch_window_rows(
            batch_row_validity_, dspark_last_batch_m_, dspark_max_tap_rows_, cfg_.max_slots,
            slot_ids, batch_rows, positions, count)) {
        if (err_out) *err_out = "Invalid or uncaptured slot_id, batch_row, or position in defer_dspark_window_from_batch";
        return false;
    }
    const size_t new_size = pending_batch_seed_slots_.size() + static_cast<size_t>(count);
    pending_batch_seed_slots_.reserve(new_size);
    pending_batch_seed_rows_.reserve(new_size);
    pending_batch_seed_pos_.reserve(new_size);
    pending_batch_seed_slots_.insert(pending_batch_seed_slots_.end(), slot_ids, slot_ids + count);
    pending_batch_seed_rows_.insert(pending_batch_seed_rows_.end(), batch_rows, batch_rows + count);
    pending_batch_seed_pos_.insert(pending_batch_seed_pos_.end(), positions, positions + count);
    return true;
}

bool Ds41Tp4Runtime::dspark_seed_fp4_main() const noexcept {
    return dspark_cfg_.dense_fp4 &&
           dspark_dense_fp4_ready_ &&
           dspark_main_proj_fp4_.valid() &&
           dspark_main_proj_fp4_.rows == kHiddenSize &&
           dspark_main_proj_fp4_.cols == weights_->dspark().num_taps * kHiddenSize;
}

// Taps -> main_proj (sharded unless force_local_main_proj) -> main_norm -> MXFP8.
// Both sharded and local paths accumulate sequentially in K and are 0-ULP identical.
bool Ds41Tp4Runtime::project_dspark_seed_main(
    const __nv_bfloat16* d_taps,
    int count,
    std::string* err_out,
    bool force_local_main_proj
) {
    ScopedLinearCfgOverride dspark_lin_cfg(
        dspark_cfg_.tc_decode_gemv, dspark_cfg_.binv_exact_val, dspark_cfg_.prefill_attn_opt);
    const auto& dsp = weights_->dspark();
    const int H = kHiddenSize;
    const int tap_dim = dsp.num_taps * H;

    // 1. Batched main_proj + main_norm ONCE across all `count` rows (`[count, 15360] -> [count, 5120]`)
    // When DS41_TC_DECODE_GEMV=0, force MMA sequential-K accumulation across all seed chunk counts
    // (`M = 1..128`) so split seed fragments (e.g. 128+1) match bit-for-bit without GEMV warp-sum drift.
    const bool force_seq_k = !dspark_cfg_.tc_decode_gemv;
    const bool use_fp4_main = dspark_seed_fp4_main();
    const bool use_shard_main = !force_local_main_proj && should_shard_dspark_main_proj(count);
    if (use_shard_main) {
        const int W = weights_->world_size();
        const auto rows = ds41::sharded::row_shard(H, weights_->rank(), W); // 1280 on each of four ranks
        const int n_local = rows.rows;
        const int row_off = rows.first;
        if (use_fp4_main) {
            launch_act_quant_mxfp8(d_taps, d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_, count, tap_dim, stream_);
            ds41::dspark_diet_p20a::cuda::launch_linear_mxfp4_bf16_p20a(
                d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_, dspark_main_proj_fp4_,
                d_sharded_ag_tx_, count, n_local, tap_dim, row_off, 0, stream_);
        } else {
            launch_linear_fp8(d_taps, d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_,
                              dsp.main_proj, d_sharded_ag_tx_, true,
                              count, n_local, tap_dim, row_off, 0, stream_, force_seq_k);
        }
        const size_t elems_per_rank = static_cast<size_t>(count) * static_cast<size_t>(rows.slot);
        if (count == 1 && W == kWorldSize) {
            if (!run_allgather_bf16(d_sharded_ag_tx_, d_dspark_seed_x_, elems_per_rank, stream_, err_out)) {
                return false;
            }
        } else {
            if (!run_allgather_bf16(d_sharded_ag_tx_, d_sharded_ag_buf_, elems_per_rank, stream_, err_out)) {
                return false;
            }
            if (!check_cuda(ds41::sharded::launch_unpack_shards_bf16(
                    d_sharded_ag_buf_, d_dspark_seed_x_, count, H, W, stream_),
                    "DSpark main_proj unpack", err_out)) return false;
        }
    } else {
        if (use_fp4_main) {
            launch_act_quant_mxfp8(d_taps, d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_, count, tap_dim, stream_);
            ds41::dspark_diet_p20a::cuda::launch_linear_mxfp4_bf16_p20a(
                d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_, dspark_main_proj_fp4_,
                d_dspark_seed_x_, count, H, tap_dim, 0, 0, stream_);
        } else {
            launch_linear_fp8(d_taps, d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_,
                              dsp.main_proj, d_dspark_seed_x_, true, count, H, tap_dim, 0, 0, stream_, force_seq_k);
        }
    }
    if (dspark_cfg_.fast_p17f && H == kHiddenSize) {
        ds41::dspark_p17f::dspark_main_norm_quant_5120_kernel<><<<count, 256, 0, stream_>>>(
            d_dspark_seed_x_, dsp.main_norm.data, dsp.main_norm.dtype,
            d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_, count, kRmsNormEps);
    } else {
        rt_rmsnorm_bf16_inplace_kernel<<<count, 256, 0, stream_>>>(
            d_dspark_seed_x_, dsp.main_norm.data, dsp.main_norm.dtype, count, H, kRmsNormEps);

        // 2. Quantize `main_x` ONCE to MXFP8 and compute `main_kv` for all 3 MTP layers -> fused norm+RoPE+qdq+scatter!
        launch_act_quant_mxfp8(d_dspark_seed_x_, d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_, count, H, stream_);
    }
    return check_cuda(cudaGetLastError(), "project_dspark_seed_main", err_out);
}

void Ds41Tp4Runtime::launch_dspark_seed_wkv(int m, int count, __nv_bfloat16* d_kv_out) {
    ScopedLinearCfgOverride dspark_lin_cfg(
        dspark_cfg_.tc_decode_gemv, dspark_cfg_.binv_exact_val, dspark_cfg_.prefill_attn_opt);
    const DsparkLayerWeights& lw = weights_->dspark().layers[m];
    const bool use_fp4_main = dspark_seed_fp4_main();
    if (use_fp4_main && dspark_layers_fp4_[static_cast<size_t>(m)].wkv.valid()) {
        ds41::dspark_diet_p20a::cuda::launch_linear_mxfp4_bf16_p20a(
            d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_,
            dspark_layers_fp4_[static_cast<size_t>(m)].wkv,
            d_kv_out, count, kHeadDim, kHiddenSize, 0, 0, stream_);
    } else {
        const bool force_seq_k = !dspark_cfg_.tc_decode_gemv;
        launch_linear_fp8_prequant(d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_,
                                   lw.wkv, d_kv_out, true, count, kHeadDim, kHiddenSize, 0, 0, stream_,
                                   1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_seq_k);
    }
}

bool Ds41Tp4Runtime::seed_dspark_window_from_taps_dev(
    const __nv_bfloat16* d_taps,
    const int32_t* h_slot_ids,
    const int32_t* h_positions,
    int count,
    std::string* err_out,
    bool force_local_main_proj
) {
    if (!has_dspark() || count <= 0) return true;
    TcDecodeGemvScopeGuard tc_gemv_guard(freeze_tc_decode_gemv(), tc_decode_gemv_, batch_invariant_exact_);
    if (!d_taps || !h_slot_ids || !h_positions || count > kSwaWindow) {
        if (err_out) *err_out = "Invalid arguments in seed_dspark_window_from_taps_dev";
        return false;
    }
    const auto& dsp = weights_->dspark();
    const float* freqs32 = d_rope_freqs_; // DSparkAttention uses standard theta=10000 RoPE (no YaRN)

    auto fail_seed = [&]() noexcept {
        invalidate_dspark_win_slots(h_slot_ids, count);
        return false;
    };
    const bool use_pinned_seed_meta =
        a6_overlap_autoseed_enabled_ &&
        h_dspark_seed_slot_ != nullptr &&
        h_dspark_seed_pos_ != nullptr &&
        ev_dspark_seed_h2d_done_ != nullptr;
    if (use_pinned_seed_meta) {
        if (a6_seed_h2d_faulted_) {
            if (err_out) *err_out = "A6 pinned seed H2D buffer previously faulted";
            return fail_seed();
        }
        if (dspark_seed_h2d_pending_) {
            if (!check_cuda(cudaEventSynchronize(ev_dspark_seed_h2d_done_), "sync dspark seed_meta h2d", err_out)) {
                a6_seed_h2d_faulted_ = true;
                return fail_seed();
            }
            dspark_seed_h2d_pending_ = false;
        }
        std::memcpy(h_dspark_seed_slot_, h_slot_ids, static_cast<size_t>(count) * sizeof(int32_t));
        std::memcpy(h_dspark_seed_pos_, h_positions, static_cast<size_t>(count) * sizeof(int32_t));
        struct SeedH2dErrGuard {
            Ds41Tp4Runtime* rt = nullptr;
            bool armed = false;
            ~SeedH2dErrGuard() noexcept {
                if (armed && rt && rt->stream_ != nullptr) {
                    if (!rt->prefill_slice_abandoning_) {
                        if (rt->comm_.abort_transport) rt->comm_.abort_transport();
                        else if (rt->comm_.poison_ring) rt->comm_.poison_ring();
                    }
                    if (cudaStreamSynchronize(rt->stream_) != cudaSuccess) {
                        rt->a6_seed_h2d_faulted_ = true;
                        rt->mark_teardown_quarantined();
                    }
                }
            }
        } seed_h2d_guard{this, false};
        if (!check_cuda(cudaMemcpyAsync(d_dspark_seed_slot_, h_dspark_seed_slot_,
                                        static_cast<size_t>(count) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_), "H2D dspark seed_slot pinned", err_out)) {
            return fail_seed();
        }
        seed_h2d_guard.armed = true;
        if (!check_cuda(cudaMemcpyAsync(d_dspark_seed_pos_, h_dspark_seed_pos_,
                                        static_cast<size_t>(count) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_), "H2D dspark seed_pos pinned", err_out) ||
            !check_cuda(cudaEventRecord(ev_dspark_seed_h2d_done_, stream_), "record dspark seed_meta h2d", err_out)) {
            return fail_seed();
        }
        seed_h2d_guard.armed = false;
        dspark_seed_h2d_pending_ = true;
    } else {
        if (!check_cuda(cudaMemcpyAsync(d_dspark_seed_slot_, h_slot_ids,
                                        static_cast<size_t>(count) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_), "H2D dspark seed_slot", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_dspark_seed_pos_, h_positions,
                                        static_cast<size_t>(count) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_), "H2D dspark seed_pos", err_out)) {
            return fail_seed();
        }
    }

    if (!project_dspark_seed_main(d_taps, count, err_out, force_local_main_proj)) return fail_seed();
    for (int m = 0; m < dsp.num_layers; ++m) {
        const DsparkLayerWeights& lw = dsp.layers[m];
        launch_dspark_seed_wkv(m, count, d_dspark_seed_kv_);
        rt_dspark_kv_norm_rope_qdq_scatter_kernel<<<count, 256, 0, stream_>>>(
            d_dspark_seed_kv_, lw.kv_norm.data, lw.kv_norm.dtype,
            d_dspark_seed_pos_, freqs32,
            d_dspark_seed_slot_, d_dspark_win_kv_[static_cast<size_t>(m)],
            count, kRmsNormEps);
        if (!check_cuda(cudaGetLastError(), "seed_dspark_window_from_taps_dev", err_out)) {
            return fail_seed();
        }
    }

    for (int i = 0; i < count; ++i) {
        record_dspark_win_pos(h_slot_ids[i], h_positions[i]);
    }
    mark_inflight_dspark_win_slots(h_slot_ids, count);
    return true;
}

bool Ds41Tp4Runtime::seed_dspark_window_prologue_graphed(int C_pad, std::string* err_out) {
    if (!has_dspark() || C_pad <= 0) return true;
    ScopedLinearCfgOverride dspark_lin_cfg(
        dspark_cfg_.tc_decode_gemv, dspark_cfg_.binv_exact_val, dspark_cfg_.prefill_attn_opt);
    if (C_pad > kSwaWindow) {
        if (err_out) *err_out = "Invalid C_pad in seed_dspark_window_prologue_graphed";
        return false;
    }
    const auto& dsp = weights_->dspark();
    const int H = kHiddenSize;
    const int tap_dim = dsp.num_taps * H;
    const float* freqs32 = d_rope_freqs_;
    auto prep_mark = [&](p38a::Prep mark) {
        if (d_stage_stamps_ && d_dspark_stamps_ && p38a::detail())
            p36a::stamp_kernel<<<1, 1, 0, stream_>>>(d_dspark_stamps_ + DsparkStepProfile::kStamps + mark);
    };
    prep_mark(p38a::ProjStart);
    // Padded seed rows already alias row zero. Quantize once at the
    // source, eliminating the intermediate BF16 write and reread.
    launch_gather_quant_taps(d_batch_taps_, d_dspark_seed_row_, d_dspark_seed_act_fp8_,
                             d_dspark_seed_act_sc_, C_pad, tap_dim, stream_);

    // 2. Batched `main_proj` (sharded TP4 or unsharded, MXFP4 when dense FP4 active!)
    const bool force_seq_k = !dspark_cfg_.tc_decode_gemv;
    const bool use_fp4_main = dspark_seed_fp4_main();
    const bool use_shard_main = should_shard_dspark_main_proj(C_pad);
    if (use_shard_main) {
        const int W = weights_->world_size();
        const auto rows = ds41::sharded::row_shard(H, weights_->rank(), W); // 1280 on each of four ranks
        const int n_local = rows.rows;
        const int row_off = rows.first;
        if (use_fp4_main) {
            ds41::dspark_diet_p20a::cuda::launch_linear_mxfp4_bf16_p20a(
                d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_, dspark_main_proj_fp4_,
                d_sharded_ag_tx_, C_pad, n_local, tap_dim, row_off, 0, stream_);
        } else {
            launch_linear_fp8_prequant(d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_,
                              dsp.main_proj, d_sharded_ag_tx_, true,
                              C_pad, n_local, tap_dim, row_off, 0, stream_,
                              1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_seq_k);
        }
        const size_t elems_per_rank = static_cast<size_t>(C_pad) * static_cast<size_t>(rows.slot);
        prep_mark(p38a::AgStart);
        if (!run_allgather_bf16(d_sharded_ag_tx_, d_sharded_ag_buf_, elems_per_rank, stream_, err_out)) {
            return false;
        }
        prep_mark(p38a::AgEnd);
        if (!check_cuda(ds41::sharded::launch_unpack_shards_bf16(
                d_sharded_ag_buf_, d_dspark_seed_x_, C_pad, H, W, stream_),
                "DSpark main_proj unpack (graph)", err_out)) return false;
    } else {
        if (use_fp4_main) {
            ds41::dspark_diet_p20a::cuda::launch_linear_mxfp4_bf16_p20a(
                d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_, dspark_main_proj_fp4_,
                d_dspark_seed_x_, C_pad, H, tap_dim, 0, 0, stream_);
        } else {
            launch_linear_fp8_prequant(d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_,
                              dsp.main_proj, d_dspark_seed_x_, true, C_pad, H, tap_dim, 0, 0, stream_,
                              1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_seq_k);
        }
    }

    // 3. Fused 0-ULP `main_norm + act_quant_mxfp8` (saves 1 launch + [C_pad, 5120] DRAM round-trip!)
    ds41::dspark_p17f::dspark_main_norm_quant_5120_kernel<><<<C_pad, 256, 0, stream_>>>(
        d_dspark_seed_x_, dsp.main_norm.data, dsp.main_norm.dtype,
        d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_, C_pad, kRmsNormEps);

    // 4. 3x (`wkv` + predicated `kv_norm_rope_qdq_scatter` skipping `slot < 0` padded rows!)
    for (int m = 0; m < dsp.num_layers; ++m) {
        const DsparkLayerWeights& lw = dsp.layers[m];
        if (use_fp4_main && dspark_layers_fp4_[static_cast<size_t>(m)].wkv.valid()) {
            ds41::dspark_diet_p20a::cuda::launch_linear_mxfp4_bf16_p20a(
                d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_,
                dspark_layers_fp4_[static_cast<size_t>(m)].wkv,
                d_dspark_seed_kv_, C_pad, kHeadDim, H, 0, 0, stream_);
        } else {
            launch_linear_fp8_prequant(d_dspark_seed_act_fp8_, d_dspark_seed_act_sc_,
                                       lw.wkv, d_dspark_seed_kv_, true, C_pad, kHeadDim, H, 0, 0, stream_,
                                       1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_seq_k);
        }
        ds41::dspark_p17f::dspark_kv_norm_rope_qdq_scatter_pred_kernel<><<<C_pad, 256, 0, stream_>>>(
            d_dspark_seed_kv_, lw.kv_norm.data, lw.kv_norm.dtype,
            d_dspark_seed_pos_, freqs32,
            d_dspark_seed_slot_, d_dspark_win_kv_[static_cast<size_t>(m)],
            C_pad, kRmsNormEps);
    }
    return check_cuda(cudaGetLastError(), "seed_dspark_window_prologue_graphed", err_out);
}

bool Ds41Tp4Runtime::can_defer_dspark_window_commit(int count) const noexcept {
    return count > 0 &&
           dspark_cfg_.fast_p17f &&
           count <= kSwaWindow &&
           ds41::dspark_p17f::select_commit_bucket(count) > 0 &&
           d_dspark_meta_slab_ != nullptr &&
           h_dspark_meta_slab_ != nullptr;
}

bool Ds41Tp4Runtime::commit_dspark_window_from_batch(
    const int32_t* slot_ids,
    const int32_t* batch_rows,
    const int32_t* positions,
    int count,
    std::string* err_out,
    bool defer_to_draft_prologue
) {
    return commit_dspark_window_from_batch_impl(
        slot_ids, batch_rows, positions, count, err_out, defer_to_draft_prologue, false);
}

bool Ds41Tp4Runtime::commit_dspark_window_from_batch_impl(
    const int32_t* slot_ids,
    const int32_t* batch_rows,
    const int32_t* positions,
    int count,
    std::string* err_out,
    bool defer_to_draft_prologue,
    bool force_local_main_proj
) {
    if (!initialized_) {
        if (err_out) *err_out = "Ds41Tp4Runtime not initialized";
        return false;
    }
    if (!has_dspark() || count <= 0 || !effective_dspark_win_kv()) return true;
    if (has_pending_dspark_seed()) {
        if (!flush_pending_dspark_seed(err_out)) return false;
    }
    if (!slot_ids || !batch_rows || !positions) {
        if (err_out) *err_out = "Null pointer in commit_dspark_window_from_batch";
        return false;
    }
    if (!ds41::packed_sp::validate_batch_window_rows(
            batch_row_validity_, dspark_last_batch_m_, dspark_max_tap_rows_, cfg_.max_slots,
            slot_ids, batch_rows, positions, count)) {
        if (err_out) *err_out = "Invalid or uncaptured slot_id, batch_row, or position in commit_dspark_window_from_batch";
        return false;
    }

    if (auto* ps = h_c1_; ps && ps->awaiting_commit) {
        if (!ps->matches_commit(slot_ids, batch_rows, positions, count)) {
            if (err_out) *err_out = "C1 verified tap rows disagree with host commit";
            return false;
        }
        for (int i = 0; i < count; ++i) record_dspark_win_pos(slot_ids[i], positions[i]);
        mark_inflight_dspark_win_slots(slot_ids, count);
        ps->awaiting_commit = false;
        ps->reusable = !ps->current().packet.reason;
        return true;
    }

    // DS41_EARLY_WORK bit 2: every row of this verify pass is already seeded in the staging buffer
    // (up to 64 rows, 16 with DS41_DSPARK_PREP_FAST=0).
    if (staged_seed_.covers(batch_rows, positions, count)) {
        if (!commit_staged_seed(slot_ids, batch_rows, positions, count, err_out)) {
            return false;
        }
        ++multislot_sync_stats_.a1_staged_seed_used;
        return true;
    }

    // Defer commit into the next DSpark full CUDA Graph prologue (ZERO ungraphed launches!).
    // Safety: automatically flushed before any intervening `forward_tokens` / `checkpoint_slot_state` /
    // `restore_slot_state` / `flush_pending_dspark_seed`, and slot-predicated on reset/truncate.
    if (defer_to_draft_prologue && can_defer_dspark_window_commit(count)) {
        for (int i = 0; i < count; ++i) {
            pending_batch_win_slots_[static_cast<size_t>(i)] = slot_ids[i];
            pending_batch_win_rows_[static_cast<size_t>(i)]  = batch_rows[i];
            pending_batch_win_pos_[static_cast<size_t>(i)]   = positions[i];
            record_dspark_win_pos(slot_ids[i], positions[i]);
        }
        pending_batch_win_commit_ = true;
        pending_batch_win_commit_count_ = count;
        ++multislot_sync_stats_.a1_deferred_commits_requested;
        return true;
    }

    // Guard multi-chunk eager submission: if a later chunk fails, invalidate earlier chunks
    // and any pending inflight slots; disarm on successful async handoff so tracking stays live
    // until the enclosing synchronization and fault check.
    InflightDsparkWinGuard eager_commit_guard{this, true};
    const int tap_dim = weights_->dspark().num_taps * kHiddenSize;
    const int gather_blocks = ((tap_dim & 7) == 0) ? (((tap_dim >> 3) + 255) / 256) : ((tap_dim + 255) / 256);
    for (int c0 = 0; c0 < count; c0 += kSwaWindow) {
        const int nc = std::min(kSwaWindow, count - c0);
        bool contiguous_rows = true;
        const int r0 = batch_rows[c0];
        for (int i = 1; i < nc; ++i) {
            if (batch_rows[c0 + i] != r0 + i) {
                contiguous_rows = false;
                break;
            }
        }
        const __nv_bfloat16* d_src_taps = nullptr;
        if (contiguous_rows) {
            // Zero-copy fast path: rows are contiguous inside d_batch_taps_!
            d_src_taps = d_batch_taps_ + static_cast<size_t>(r0) * tap_dim;
        } else {
            if (!check_cuda(cudaMemcpyAsync(d_dspark_seed_row_, batch_rows + c0,
                                            static_cast<size_t>(nc) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream_), "H2D dspark seed_row", err_out)) {
                invalidate_dspark_win_slots(slot_ids + c0, nc);
                return false;
            }
            rt_gather_slot_taps_kernel<<<dim3(gather_blocks, nc), 256, 0, stream_>>>(
                d_batch_taps_, d_dspark_seed_row_, d_dspark_seed_taps_, nc, tap_dim);
            if (!check_cuda(cudaGetLastError(), "rt_gather_slot_taps_kernel", err_out)) {
                invalidate_dspark_win_slots(slot_ids + c0, nc);
                return false;
            }
            d_src_taps = d_dspark_seed_taps_;
        }
        if (!seed_dspark_window_from_taps_dev(
                d_src_taps, slot_ids + c0, positions + c0, nc, err_out, force_local_main_proj)) {
            return false;
        }
    }
    eager_commit_guard.disarm();
    return true;
}

bool Ds41Tp4Runtime::debug_run_dspark_bidir_attn(
    const __nv_bfloat16* d_q_local,
    const __nv_bfloat16* d_win_kv_pool,
    const int32_t* h_slot_ids,
    const int32_t* h_win_start,
    const int32_t* h_win_count,
    const __nv_bfloat16* d_draft_kv,
    const void* d_attn_sink,
    uint32_t sink_dtype,
    __nv_bfloat16* d_o_local,
    float softmax_scale,
    int B, int blk, int H_local, int head_base_global,
    std::string* err_out
) {
    if (!initialized_ || B <= 0 || B > cfg_.max_slots || blk <= 0 || H_local <= 0 ||
        !d_q_local || !d_win_kv_pool || !h_slot_ids || !h_win_start || !h_win_count ||
        !d_draft_kv || !d_attn_sink || !d_o_local) {
        if (err_out) *err_out = "Invalid arguments in debug_run_dspark_bidir_attn";
        return false;
    }
    if (!d_dspark_slot_ids_ || !d_dspark_win_start_ || !d_dspark_win_count_) {
        if (err_out) *err_out = "DSpark window buffers not allocated";
        return false;
    }
    if (!check_cuda(cudaMemcpyAsync(d_dspark_slot_ids_, h_slot_ids, static_cast<size_t>(B) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_), "H2D dbg slot_ids", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_dspark_win_start_, h_win_start, static_cast<size_t>(B) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_), "H2D dbg win_start", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_dspark_win_count_, h_win_count, static_cast<size_t>(B) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_), "H2D dbg win_count", err_out)) {
        return false;
    }
    const int M_d = B * blk;
    rt_dspark_bidir_attn_kernel<<<dim3((H_local + 3) / 4, M_d), dim3(32, 4), 0, stream_>>>(
        d_q_local, d_win_kv_pool,
        d_dspark_slot_ids_, d_dspark_win_start_, d_dspark_win_count_,
        d_draft_kv, d_attn_sink, sink_dtype,
        d_o_local, softmax_scale, B, blk, H_local, head_base_global);
    return check_cuda(cudaStreamSynchronize(stream_), "sync debug_run_dspark_bidir_attn", err_out);
}

// Only constructed during profiled capture/eager dispatch. Replays use
// the same mapped buffer and output sync as the outer draft stamps.
void Ds41Tp4Runtime::stamp_dspark_body(int layer, DsparkStepProfile::BodyMark mark) {
    if (d_dspark_stamps_) {
        p36a::stamp_kernel<<<1, 1, 0, stream_>>>(
            d_dspark_stamps_ + DsparkStepProfile::body_stamp(layer, mark));
    }
}

bool Ds41Tp4Runtime::run_dspark_attention_sublayer(
    int mtp_idx,
    int B,
    int blk,
    const __nv_bfloat16* d_x_in,
    float* d_attn_out,
    std::string* err_out
) {
    ScopedLinearCfgOverride dspark_lin_cfg(
        dspark_cfg_.tc_decode_gemv, dspark_cfg_.binv_exact_val, dspark_cfg_.prefill_attn_opt);
    const DsparkLayerWeights& lw = weights_->dspark().layers[mtp_idx];
    const int W = weights_->world_size();
    const int R = weights_->rank();
    const auto tp_shard = ds41::tp::attn_shard(R, W);
    const int H_local = tp_shard.heads;
    const int o_groups_local = tp_shard.groups;
    const int o_mid_local_dim = tp_shard.o_mid;
    const int M_d = B * blk;
    // Official DSparkAttention uses standard RoPE (theta=10000, NO YaRN) = d_rope_freqs_[0..31]!
    const float* freqs32 = d_rope_freqs_;

    // 1. Quantize d_x_in ONCE and reuse for BOTH wq_a AND wkv (eliminates redundant MXFP8 quant!)
    //    (main_kv is ALREADY cached in `d_dspark_win_kv_[mtp_idx][slot, 0..127]` — ZERO extra main_kv compute!)
    launch_act_quant_mxfp8(d_x_in, d_act_fp8_, d_act_scale_, M_d, kHiddenSize, stream_);
    const bool use_shard_dspark_qkv = should_shard_dspark_qkv(M_d);
    if (use_shard_dspark_qkv) {
        const auto qkv = ds41::sharded::qkv_shard(R, W); // 320 + 128 rows on each of four ranks
        const int qr_local = qkv.q.rows;
        const int kv_local = qkv.kv.rows;
        const bool fused_ok = dspark_cfg_.tc_decode_gemv &&
            ds41::sharded::launch_fused_qkv_shard_mxfp8(
                d_act_fp8_, d_act_scale_,
                lw.wq_a.weight, lw.wq_a.scale, lw.wkv.weight, lw.wkv.scale,
                d_sharded_ag_tx_, M_d, qr_local, kv_local, kHiddenSize,
                qkv.q.first, qkv.kv.first, stream_);
        if (!fused_ok) {
            __nv_bfloat16* d_qr_tx = d_sharded_ag_tx_;
            __nv_bfloat16* d_kv_tx = d_sharded_ag_tx_ + static_cast<size_t>(M_d) * static_cast<size_t>(qr_local);
            launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wq_a, d_qr_tx, true,
                                       M_d, qr_local, kHiddenSize, qkv.q.first, 0, stream_);
            launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wkv, d_kv_tx, true,
                                       M_d, kv_local, kHiddenSize, qkv.kv.first, 0, stream_);
        }
        const size_t elems_per_rank = static_cast<size_t>(M_d) * static_cast<size_t>(qkv.slot());
        if (!run_allgather_bf16(d_sharded_ag_tx_, d_sharded_ag_buf_, elems_per_rank, stream_, err_out)) {
            return false;
        }
        if (!check_cuda(ds41::sharded::launch_unpack_qkv_shards_bf16(
                d_sharded_ag_buf_, d_qr_, d_kv_win_cur_, M_d, kQLoraRank, kHeadDim, W, stream_),
                "DSpark QKV unpack", err_out)) return false;
    } else {
        launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wq_a, d_qr_, true,
                                   M_d, kQLoraRank, kHiddenSize, 0, 0, stream_);
        launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wkv, d_kv_win_cur_, true,
                                   M_d, kHeadDim, kHiddenSize, 0, 0, stream_);
    }

    // 2. Fused q_norm + MXFP8 quant -> wq_b -> RoPE(draft_pos)
    rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<M_d, 256, 0, stream_>>>(
        d_qr_, lw.q_norm.data, lw.q_norm.dtype, d_act_fp8_, d_act_scale_, M_d, kQLoraRank, kRmsNormEps);
    const int wqb_row_off = tp_shard.wq_b_off(lw.attn_sharded_in_pack);
    launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.wq_b, d_q_local_, true,
                               M_d, H_local * kHeadDim, kQLoraRank, wqb_row_off, 0, stream_);
    rt_rope_tail64_bf16_kernel<<<dim3(H_local, M_d), 32, 0, stream_>>>(
        d_q_local_, d_positions_, freqs32, M_d, H_local, kHeadDim, false);

    // 3. Fused draft_kv post-op: kv_norm + RoPE(draft_pos) + act_quant_dequant_fp8 in 1 launch!
    rt_dspark_kv_norm_rope_qdq_scatter_kernel<<<M_d, 256, 0, stream_>>>(
        d_kv_win_cur_, lw.kv_norm.data, lw.kv_norm.dtype,
        d_positions_, freqs32, nullptr, nullptr, M_d, kRmsNormEps);

    // 4. Bidirectional Attention over `[window_kv_cache(<=128), draft_kv(blk)]` + `attn_sink`
    const int head_base = tp_shard.head_off(lw.attn_sharded_in_pack);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    const int h_warps = (M_d <= 8) ? 1 : ((M_d <= 16) ? 2 : 4);
    rt_dspark_bidir_attn_kernel<<<dim3((H_local + h_warps - 1) / h_warps, M_d), dim3(32, h_warps), 0, stream_>>>(
        d_q_local_, d_dspark_win_kv_[static_cast<size_t>(mtp_idx)],
        d_dspark_slot_ids_, d_dspark_win_start_, d_dspark_win_count_,
        d_kv_win_cur_,
        lw.attn_sink.data, lw.attn_sink.dtype,
        d_o_local_, attn_scale, B, blk, H_local, head_base);

    // 5. Inverse RoPE on o_local[..., -64:]
    rt_rope_tail64_bf16_kernel<<<dim3(H_local, M_d), 32, 0, stream_>>>(
        d_o_local_, d_positions_, freqs32, M_d, H_local, kHeadDim, true);

    // 6. Grouped LoRA output projection `wo_a` (Blackwell MMA!) -> `wo_b` -> TP4 AllReduce
    {
        const int o_flat_k = o_groups_local * 4096;
        launch_act_quant_mxfp8(d_o_local_, d_act_fp8_, d_act_scale_, M_d, o_flat_k, stream_);

        const int group_base = tp_shard.group_off(lw.attn_sharded_in_pack);
        launch_linear_fp8_prequant(
            d_act_fp8_, d_act_scale_, lw.wo_a, d_o_mid_local_, true,
            M_d, kOLoraRank, 4096,
            group_base * kOLoraRank, 0, stream_,
            /*groups=*/o_groups_local,
            /*a_row_stride=*/o_flat_k, /*a_group_off=*/4096,
            /*c_row_stride=*/o_mid_local_dim, /*c_group_off=*/kOLoraRank,
            /*w_group_row_stride=*/kOLoraRank);

        const int wob_col_off = tp_shard.wo_b_col_off(lw.wo_b.cols);
        launch_linear_fp8(d_o_mid_local_, d_act_fp8_, d_act_scale_, lw.wo_b, d_attn_out, false,
                          M_d, kHiddenSize, o_mid_local_dim, 0, wob_col_off, stream_);
    }

    if (!check_cuda(cudaGetLastError(), "run_dspark_attention_sublayer", err_out)) return false;
    stamp_dspark_body(mtp_idx, DsparkStepProfile::AttnAr);
    // Consumer (`rt_mhc_post_update_kernel`) immediately rounds `d_attn_out` via `__floats2bfloat162_rn` -> 0-ULP BF16-AG exact!
    return run_allreduce_f32(d_attn_out, static_cast<size_t>(M_d) * kHiddenSize, err_out, /*bf16_ag_exact=*/true, comm::RingArSite::Other);
}

bool Ds41Tp4Runtime::run_dspark_moe_sublayer(
    int mtp_idx,
    int M_d,
    const __nv_bfloat16* d_x_in,
    float* d_moe_out,
    std::string* err_out
) {
    ScopedLinearCfgOverride dspark_lin_cfg(
        dspark_cfg_.tc_decode_gemv, dspark_cfg_.binv_exact_val, dspark_cfg_.prefill_attn_opt);
    const auto& dsp = weights_->dspark();
    const DsparkLayerWeights& lw = dsp.layers[mtp_idx];
    const int H = kHiddenSize;
    const int E_mtp = lw.experts.num_experts;
    const int topk = dsp.topk;
    const int I_rank = lw.experts.inter_per_rank;
    const int I_shared = lw.shared_w1.rows;

    // 1. Canonical Top-3 Router over routed experts (`sqrtsoftplus + bias`, ascending-ID tie-break).
    //    `launch_linear_dense<false, 2>` requires E_mtp >= 8 and 16B-aligned BF16 weights;
    //    smaller expert counts fall back safely to `rt_router_scores_kernel`.
    if (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16 && ((H & 31) == 0) &&
        E_mtp >= 8 && ((reinterpret_cast<uintptr_t>(lw.ffn_gate_weight.data) & 15u) == 0u)) {
        launch_linear_dense<false, 2>(
            d_x_in, lw.ffn_gate_weight.data, lw.ffn_gate_weight.dtype, d_router_raw_,
            M_d, E_mtp, H, 1.0f, nullptr, stream_,
            /*force_prefill_kernels=*/false,
            dspark_cfg_.binv_exact ? 1 : 0,
            dspark_cfg_.tc_decode_gemv ? 1 : 0,
            dspark_cfg_.prefill_attn_opt ? 1 : 0);
    } else {
        rt_router_scores_kernel<<<dim3((E_mtp + 3) / 4, M_d), dim3(32, 4), 0, stream_>>>(
            d_x_in, lw.ffn_gate_weight.data, lw.ffn_gate_weight.dtype, d_router_raw_,
            M_d, E_mtp, H);
    }
    if (!check_cuda(cudaGetLastError(), "dspark router scores", err_out)) return false;
    rt_router_topk_generic_canonical_kernel<<<M_d, 32, 0, stream_>>>(
        d_router_raw_, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype,
        d_router_eids_, d_router_rw_, M_d, E_mtp, topk);
    if (!check_cuda(cudaGetLastError(), "dspark router topk", err_out)) return false;

    // 2. Pack active experts into canonical CSR on GPU
    rt_moe_pack_csr_generic_kernel<<<1, 256, 0, stream_>>>(
        d_router_eids_, d_router_rw_, M_d, E_mtp, topk,
        d_active_exp_, d_expert_offs_, d_expert_rows_, d_pair_rw_, d_tok_to_pairs_, d_num_active_);
    if (!check_cuda(cudaGetLastError(), "dspark router csr", err_out) ||
        !check_cuda(ds41::dspark_expert_cache::launch_dspark_expert_wait(
                        draft_expert_wait(mtp_idx), d_active_exp_, d_num_active_, false, stream_), "dspark expert wait", err_out)) {
        return false;
    }

    // 3. Quantize d_x_in ONCE (reused by shared W1, shared W3, and routed W1W3!)
    launch_act_quant_mxfp8(d_x_in, d_act_fp8_, d_act_scale_, M_d, H, stream_);
    if (!check_cuda(cudaGetLastError(), "dspark moe act quant", err_out)) return false;

    // 4. Overlap Shared Expert on s_aux_ concurrently with Routed MoE on stream_ (zero buffer alias, 0-ULP exact!)
    const bool run_shared = (!lw.shared_replicated) || (weights_->rank() == 0);
    const bool overlap_shared = run_shared && (s_aux_ != nullptr) && (ev_moe_in_ready_ != nullptr) &&
                                (ev_shared_done_ != nullptr) && (d_shared_act_fp8_ != nullptr) &&
                                (d_shared_act_sc_ != nullptr);
    if (overlap_shared) {
        if (!check_cuda(cudaEventRecord(ev_moe_in_ready_, stream_), "record dspark moe ready", err_out) ||
            !check_cuda(cudaStreamWaitEvent(s_aux_, ev_moe_in_ready_, 0), "wait dspark moe ready", err_out)) {
            return false;
        }
        launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.shared_w1, d_shared_gate_, false,
                                   M_d, I_shared, H, 0, 0, s_aux_);
        if (!check_cuda(cudaGetLastError(), "launch dspark shared w1", err_out)) return false;
        launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.shared_w3, d_shared_up_, false,
                                   M_d, I_shared, H, 0, 0, s_aux_);
        if (!check_cuda(cudaGetLastError(), "launch dspark shared w3", err_out)) return false;
        const int tot_s = M_d * I_shared;
        rt_shared_swiglu_clamp_bf16_kernel<<<(tot_s + 255) / 256, 256, 0, s_aux_>>>(
            d_shared_gate_, d_shared_up_, d_shared_act_, tot_s);
        if (!check_cuda(cudaGetLastError(), "launch dspark shared swiglu", err_out)) return false;
        launch_linear_fp8(d_shared_act_, d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, d_shared_out_, false,
                          M_d, H, I_shared, 0, 0, s_aux_);
        if (!check_cuda(cudaGetLastError(), "launch dspark shared w2", err_out) ||
            !check_cuda(cudaEventRecord(ev_shared_done_, s_aux_), "record dspark shared done", err_out)) {
            return false;
        }
        aux_stream_used_ = true;
    }

    // 5. Fused Exact-1214 Blackwell MXFP8xMXFP4 W1+W3+SwiGLU+(rw*a)->MXFP8 + W2 on stream_
    const int max_active = std::min(M_d * topk, E_mtp);
    if (M_d <= 16) {
        rt_moe_exact1214_w1w3_swiglu_quant_kernel<1, 4><<<dim3((I_rank + 31) / 32, max_active), 128, 0, stream_>>>(
            d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
            lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
            lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
            d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
        if (!check_cuda(cudaGetLastError(), "launch dspark routed w1w3", err_out)) return false;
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
    } else {
        rt_moe_exact1214_w1w3_swiglu_quant_kernel<2, 8><<<dim3((I_rank + 63) / 64, max_active), 256, 0, stream_>>>(
            d_act_fp8_, d_act_scale_, d_expert_rows_, d_pair_rw_, d_expert_offs_, d_active_exp_,
            lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
            lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
            d_moe_act_fp8_, d_moe_act_sc_, H, I_rank);
        if (!check_cuda(cudaGetLastError(), "launch dspark routed w1w3", err_out)) return false;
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
    }
    if (!check_cuda(cudaGetLastError(), "launch dspark routed w2", err_out)) return false;

    if (overlap_shared) {
        if (!check_cuda(cudaStreamWaitEvent(stream_, ev_shared_done_, 0), "wait dspark shared done", err_out)) {
            return false;
        }
    } else if (run_shared) {
        launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.shared_w1, d_shared_gate_, false,
                                   M_d, I_shared, H, 0, 0, stream_);
        if (!check_cuda(cudaGetLastError(), "launch dspark shared w1", err_out)) return false;
        launch_linear_fp8_prequant(d_act_fp8_, d_act_scale_, lw.shared_w3, d_shared_up_, false,
                                   M_d, I_shared, H, 0, 0, stream_);
        if (!check_cuda(cudaGetLastError(), "launch dspark shared w3", err_out)) return false;
        const int tot_s = M_d * I_shared;
        rt_shared_swiglu_clamp_bf16_kernel<<<(tot_s + 255) / 256, 256, 0, stream_>>>(
            d_shared_gate_, d_shared_up_, d_shared_act_, tot_s);
        if (!check_cuda(cudaGetLastError(), "launch dspark shared swiglu", err_out)) return false;
        launch_linear_fp8(d_shared_act_, d_act_fp8_, d_act_scale_, lw.shared_w2, d_shared_out_, false,
                          M_d, H, I_shared, 0, 0, stream_);
        if (!check_cuda(cudaGetLastError(), "launch dspark shared w2", err_out)) return false;
    }

    // 6. Canonical ascending-expert-ID combine + shared add + TP4 AllReduce
    rt_moe_canonical_combine_generic_kernel<<<dim3((H + 255) / 256, M_d), 256, 0, stream_>>>(
        d_moe_pair_out_, d_tok_to_pairs_, run_shared ? d_shared_out_ : nullptr, d_moe_out, M_d, H, topk);

    if (!check_cuda(cudaGetLastError(), "run_dspark_moe_sublayer", err_out)) return false;
    stamp_dspark_body(mtp_idx, DsparkStepProfile::MoeAr);
    // Consumer (`rt_mhc_post_update_kernel`) immediately rounds `d_moe_out` via `__floats2bfloat162_rn` -> 0-ULP BF16-AG exact!
    return run_allreduce_f32(d_moe_out, static_cast<size_t>(M_d) * H, err_out, /*bf16_ag_exact=*/true, comm::RingArSite::Other);
}

bool Ds41Tp4Runtime::ensure_cert_int8_head(std::string* err_out) {
    if (!initialized_ || !weights_) {
        if (err_out) *err_out = "ensure_cert_int8_head requires initialized runtime";
        return false;
    }
    if (weights_->has_cert_int8_head()) {
        return true; // Zero extra VRAM: reuse weights_->cert_int8_head() directly!
    }
    if (owned_dspark_int8_head_.valid()) {
        return true;
    }
    const auto& hw = weights_->head_weight();
    if (!hw.valid() || hw.dtype != ds41::pack::DTYPE_BF16 || hw.cols != kHiddenSize) {
        if (err_out) *err_out = "ensure_cert_int8_head requires bound BF16 head.weight";
        return false;
    }
    const int V_local = hw.rows;
    const size_t w_bytes = static_cast<size_t>(V_local) * kHiddenSize;
    const size_t v_bytes = static_cast<size_t>(V_local) * sizeof(float);

    // The drafter may have dropped the raw table and kept its scales.
    const bool have_scales = owned_dspark_int8_head_.row_scale != nullptr;
    if (have_scales && !dspark_head_bf16_refine_) {
        const auto* state = static_cast<const ds41::dspark_p17f::DsparkHostState*>(h_dspark_meta_slab_);
        if (!state || !state->packed7.tiles || state->packed_scale != owned_dspark_int8_head_.row_scale) {
            if (err_out) *err_out = "ensure_cert_int8_head: the packed INT8 head is missing";
            return false;
        }
        return check_cuda(ds41::dspark_p17f::restore_raw_head(state->packed7, owned_dspark_int8_head_.w_int8, stream_),
                          "restore DSpark INT8", err_out);
    }

    int8_t* d_w = nullptr;
    float* d_sc = const_cast<float*>(owned_dspark_int8_head_.row_scale);
    float* d_wn = const_cast<float*>(owned_dspark_int8_head_.row_wnorm);
    float* d_bd = const_cast<float*>(owned_dspark_int8_head_.row_bound);
    const auto free_new = [&] {
        if (d_w) cudaFree(d_w);
        if (have_scales) return;
        if (d_sc) cudaFree(d_sc);
        if (d_wn) cudaFree(d_wn);
        if (d_bd) cudaFree(d_bd);
    };
    if (!check_cuda(cudaMalloc(&d_w, w_bytes), "cudaMalloc dspark cert w_int8", err_out) ||
        (!have_scales &&
         (!check_cuda(cudaMalloc(&d_sc, v_bytes), "cudaMalloc dspark cert scale", err_out) ||
          !check_cuda(cudaMalloc(&d_wn, v_bytes), "cudaMalloc dspark cert wnorm", err_out) ||
          !check_cuda(cudaMalloc(&d_bd, v_bytes), "cudaMalloc dspark cert bound", err_out)))) {
        free_new();
        (void)cudaGetLastError(); // Clear recoverable OOM before falling back to BF16 head!
        return false;
    }
    rt_cert_int8_build_kernel<<<V_local, 256, 0, stream_>>>(
        static_cast<const __nv_bfloat16*>(hw.data), d_w, d_sc, d_wn, d_bd, V_local, kHiddenSize);
    if (!check_cuda(cudaStreamSynchronize(stream_), "sync dspark cert_int8_build", err_out)) {
        free_new();
        return false;
    }
    owned_dspark_int8_head_.w_int8 = d_w;
    owned_dspark_int8_head_.row_scale = d_sc;
    owned_dspark_int8_head_.row_wnorm = d_wn;
    owned_dspark_int8_head_.row_bound = d_bd;
    owned_dspark_int8_head_.vocab_local = V_local;
    owned_dspark_int8_head_.vocab_offset = weights_->head_vocab_offset();
    owned_dspark_int8_head_.hidden_size = kHiddenSize;
    if (env_cert_hi4_low_m() && ((kHiddenSize & 63) == 0)) {
        const size_t hi4_bytes = static_cast<size_t>(V_local) * static_cast<size_t>(kHiddenSize >> 1);
        const uint64_t need_mib = (hi4_bytes + v_bytes + (1ULL << 20) - 1ULL) >> 20;
        const uint64_t avail_mib = ds41::z2b::read_mem_available_mib();
        if (ds41::z2b::ram_budget_allows(avail_mib, need_mib, env_cert_hi4_min_free_mib(min_free_ram_mib_), 256ULL)) {
            uint8_t* d_hi4 = nullptr;
            float* d_bd_hi4 = nullptr;
            if (cudaMalloc(&d_hi4, hi4_bytes) == cudaSuccess &&
                cudaMalloc(&d_bd_hi4, v_bytes) == cudaSuccess) {
                ds41::cert_p17c::cuda::p17c_cert_build_decoupled_hi4_from_bf16_kernel<<<V_local, 256, 0, stream_>>>(
                    static_cast<const __nv_bfloat16*>(hw.data), d_sc, d_hi4, d_bd_hi4, V_local, kHiddenSize);
                if (cudaStreamSynchronize(stream_) == cudaSuccess) {
                    ds41::cert_p17c::cuda::register_decoupled_hi4_plane(
                        d_w, {d_hi4, d_bd_hi4, V_local, kHiddenSize});
                } else {
                    (void)cudaGetLastError();
                    cudaFree(d_hi4);
                    cudaFree(d_bd_hi4);
                }
            } else {
                (void)cudaGetLastError();
                if (d_hi4) cudaFree(d_hi4);
                if (d_bd_hi4) cudaFree(d_bd_hi4);
            }
        }
    }
    return true;
}

const CertInt8HeadView* Ds41Tp4Runtime::target_int8_head() const noexcept {
    if (weights_->has_cert_int8_head()) return &weights_->cert_int8_head();
    // The g16 planes replaced the table of the pack. The drafter's one has the same format and bounds.
    return (lmhead_g16_enabled_ && owned_dspark_int8_head_.valid()) ? &owned_dspark_int8_head_ : nullptr;
}

ds41::lmhead_g16::HeadCaps Ds41Tp4Runtime::lm_head_caps() const noexcept {
    const auto& hw = weights_->head_weight();
    const CertInt8HeadView* int8 = target_int8_head();
    ds41::lmhead_g16::HeadCaps c;
    c.bf16_head     = hw.dtype == ds41::pack::DTYPE_BF16 && hw.rows <= cert_head_rows_;
    c.certified     = env_batch_invariant_exact() == 0 || env_cert_int8_in_binv();
    c.g16           = lmhead_g16_enabled_ && weights_->lmhead_g16().vocab_local == hw.rows;
    c.g16_max_rows  = lmhead_g16_max_rows_;
    c.g16_parts_max = ds41::m192_fast::head_parts_max_rows(decode_m192_mask_, lmhead_g16_max_rows_);
    c.int8          = int8 != nullptr && int8->vocab_local == hw.rows;
    c.int8_max_m    = cert_int8_max_m_;
    return c;
}

ds41::lmhead_g16::HeadPath Ds41Tp4Runtime::lm_head_path(int rows, bool needs_all_logits) const noexcept {
    return ds41::lmhead_g16::select_head_path(rows, needs_all_logits, lm_head_caps());
}

void Ds41Tp4Runtime::prepare_lm_head(int rows, bool needs_all_logits) {
    if (lmhead_int8_refused_ || !ds41::lmhead_g16::wants_int8_fallback(rows, needs_all_logits, lm_head_caps())) return;
    const uint64_t need_mib = (ds41::lmhead_g16::int8_table_bytes(weights_->head_weight().rows) + (1ULL << 20) - 1ULL) >> 20;
    const uint64_t avail_mib = ds41::z2b::read_mem_available_mib();
    std::string err;
    bool ok = ds41::z2b::ram_budget_allows(avail_mib, need_mib, min_free_ram_mib_, 256ULL);
    if (!ok) {
        err = "MemAvailable " + std::to_string(avail_mib) + " MiB";
    } else {
        ok = ensure_cert_int8_head(&err);
    }
    if (!ok) {
        // Not an error and no matter for the other ranks: the dense head gives the same bits. One try,
        // because this runs before every wide pass.
        (void)cudaGetLastError();
        lmhead_int8_refused_ = true;
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_LMHEAD_G16=1: no INT8 LM head above %d rows (%s), using the BF16 head there\n",
                     weights_->rank(), lmhead_g16_max_rows_, err.c_str());
        return;
    }
    std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_LMHEAD_G16=1: INT8 LM head resident for passes above %d rows (+%llu MiB)\n",
                 weights_->rank(), lmhead_g16_max_rows_, static_cast<unsigned long long>(need_mib));
}

const CertInt8HeadView* Ds41Tp4Runtime::active_dspark_int8_head() const noexcept {
    if (weights_ && weights_->has_cert_int8_head()) {
        return &weights_->cert_int8_head();
    }
    if (owned_dspark_int8_head_.valid()) {
        return &owned_dspark_int8_head_;
    }
    return nullptr;
}

bool Ds41Tp4Runtime::ensure_dspark_int4_head(std::string* err_out) {
    if (!initialized_ || !weights_) {
        if (err_out) *err_out = "ensure_dspark_int4_head requires initialized runtime";
        return false;
    }
    const CertInt8HeadView* h8 = active_dspark_int8_head();
    if (!h8 || !h8->valid() || (h8->hidden_size & 31) != 0) {
        if (err_out) *err_out = "ensure_dspark_int4_head requires valid CertInt8HeadView";
        return false;
    }
    if (d_dspark_int4_w_ && d_dspark_int4_amax_ &&
        d_dspark_int4_rscale_ == h8->row_scale &&
        dspark_int4_v_local_ == h8->vocab_local &&
        dspark_int4_hidden_ == h8->hidden_size) {
        return true;
    }
    if (d_dspark_int4_w_) { cudaFree(d_dspark_int4_w_); d_dspark_int4_w_ = nullptr; }
    if (d_dspark_int4_amax_) { cudaFree(d_dspark_int4_amax_); d_dspark_int4_amax_ = nullptr; }
    d_dspark_int4_rscale_ = nullptr;
    dspark_int4_v_local_ = 0;
    dspark_int4_hidden_ = 0;

    const int V_local = h8->vocab_local;
    const int H = h8->hidden_size;
    const size_t w4_bytes = static_cast<size_t>(V_local) * static_cast<size_t>(H >> 1);
    const size_t am_bytes = static_cast<size_t>(V_local) * static_cast<size_t>(H >> 5);

    uint8_t* d_w4 = nullptr;
    uint8_t* d_am = nullptr;
    if (!check_cuda(cudaMalloc(&d_w4, w4_bytes), "cudaMalloc dspark_int4_w", err_out) ||
        !check_cuda(cudaMalloc(&d_am, am_bytes), "cudaMalloc dspark_int4_amax", err_out)) {
        if (d_w4) cudaFree(d_w4);
        if (d_am) cudaFree(d_am);
        (void)cudaGetLastError(); // Recoverable OOM: fall back to INT8 head cleanly
        return false;
    }
    if (h8->split_nibble) {
        dspark_int8::dspark_int4_build_from_split_nibble_kernel<><<<V_local, 256, 0, stream_>>>(
            h8->hi4_plane(), h8->lo4_plane(), d_w4, d_am, V_local, H);
    } else {
        dspark_int8::dspark_int4_build_from_int8_kernel<><<<V_local, 256, 0, stream_>>>(
            h8->w_int8, d_w4, d_am, V_local, H);
    }
    if (!check_cuda(cudaStreamSynchronize(stream_), "sync dspark_int4_build", err_out)) {
        cudaFree(d_w4);
        cudaFree(d_am);
        return false;
    }
    d_dspark_int4_w_ = d_w4;
    d_dspark_int4_amax_ = d_am;
    d_dspark_int4_rscale_ = h8->row_scale;
    dspark_int4_v_local_ = V_local;
    dspark_int4_hidden_ = H;
    invalidate_dspark_full_graphs();
    return true;
}

bool Ds41Tp4Runtime::ensure_dspark_svd_scratch(int min_rows, int rank_svd, int rescore_k, std::string* err_out) {
    if (!initialized_) {
        if (err_out) *err_out = "ensure_dspark_svd_scratch requires initialized runtime";
        return false;
    }
    const int rk = dspark_svd::canonicalize_svd_rescore_k(rescore_k);
    if (dspark_svd_scratch_.valid_for(min_rows, rank_svd, rk)) {
        return true;
    }
    const int alloc_rows = std::max(min_rows, std::max(dspark_svd_scratch_.max_rows, 128));
    const int alloc_rank = std::max(rank_svd, std::max(dspark_svd_scratch_.max_rank, 256));
    const int alloc_rk   = std::max(rk, std::max(dspark_svd_scratch_.max_rescore_k, 256));

    float*   d_zf   = nullptr;
    int8_t*  d_zq   = nullptr;
    float*   d_zsc  = nullptr;
    int32_t* d_cand = nullptr;
    if (!check_cuda(cudaMalloc(&d_zf, static_cast<size_t>(alloc_rows) * alloc_rank * sizeof(float)),
                    "cudaMalloc dspark_svd z_f32", err_out) ||
        !check_cuda(cudaMalloc(&d_zq, static_cast<size_t>(alloc_rows) * alloc_rank * sizeof(int8_t)),
                    "cudaMalloc dspark_svd z_q", err_out) ||
        !check_cuda(cudaMalloc(&d_zsc, static_cast<size_t>(alloc_rows) * sizeof(float)),
                    "cudaMalloc dspark_svd z_scale", err_out) ||
        !check_cuda(cudaMalloc(&d_cand, static_cast<size_t>(alloc_rows) * alloc_rk * sizeof(int32_t)),
                    "cudaMalloc dspark_svd cand_ids", err_out)) {
        if (d_zf)   cudaFree(d_zf);
        if (d_zq)   cudaFree(d_zq);
        if (d_zsc)  cudaFree(d_zsc);
        if (d_cand) cudaFree(d_cand);
        (void)cudaGetLastError();
        return false;
    }
    if (dspark_svd_scratch_.d_z_f32)    cudaFree(dspark_svd_scratch_.d_z_f32);
    if (dspark_svd_scratch_.d_z_q)      cudaFree(dspark_svd_scratch_.d_z_q);
    if (dspark_svd_scratch_.d_z_scale)  cudaFree(dspark_svd_scratch_.d_z_scale);
    if (dspark_svd_scratch_.d_cand_ids) cudaFree(dspark_svd_scratch_.d_cand_ids);

    dspark_svd_scratch_.d_z_f32       = d_zf;
    dspark_svd_scratch_.d_z_q         = d_zq;
    dspark_svd_scratch_.d_z_scale     = d_zsc;
    dspark_svd_scratch_.d_cand_ids    = d_cand;
    dspark_svd_scratch_.max_rows      = alloc_rows;
    dspark_svd_scratch_.max_rank      = alloc_rank;
    dspark_svd_scratch_.max_rescore_k = alloc_rk;
    invalidate_dspark_full_graphs();
    return true;
}

bool Ds41Tp4Runtime::ensure_dspark_mk_int8_head(
    const DenseTensorView& eff_mk_head,
    int V_local,
    int vocab_off,
    std::string* err_out
) {
    if (!initialized_ || !eff_mk_head.valid() ||
        eff_mk_head.dtype != ds41::pack::DTYPE_BF16 ||
        V_local <= 0 || eff_mk_head.cols <= 0 || ((eff_mk_head.cols & 7) != 0) ||
        eff_mk_head.cols > 512) {
        return false;
    }
    const int D_mk = eff_mk_head.cols;
    const int head_off = (eff_mk_head.rows <= V_local && vocab_off > 0) ? 0 : vocab_off;
    if (d_dspark_mk_i8_w_ && d_dspark_mk_i8_sc_ &&
        dspark_mk_i8_src_ == eff_mk_head.data &&
        dspark_mk_i8_v_local_ == V_local &&
        dspark_mk_i8_d_mk_ == D_mk &&
        dspark_mk_i8_head_off_ == head_off) {
        return true;
    }
    if (d_dspark_mk_i8_w_)  { cudaFree(d_dspark_mk_i8_w_);  d_dspark_mk_i8_w_  = nullptr; }
    if (d_dspark_mk_i8_sc_) { cudaFree(d_dspark_mk_i8_sc_); d_dspark_mk_i8_sc_ = nullptr; }
    dspark_mk_i8_src_ = nullptr;
    dspark_mk_i8_v_local_ = 0;
    dspark_mk_i8_d_mk_ = 0;
    dspark_mk_i8_head_off_ = 0;

    int8_t* d_w = nullptr;
    float*  d_s = nullptr;
    const size_t w_bytes = static_cast<size_t>(V_local) * static_cast<size_t>(D_mk) * sizeof(int8_t);
    const size_t s_bytes = static_cast<size_t>(V_local) * sizeof(float);
    if (!check_cuda(cudaMalloc(&d_w, w_bytes), "cudaMalloc dspark_mk_i8_w", err_out) ||
        !check_cuda(cudaMalloc(&d_s, s_bytes), "cudaMalloc dspark_mk_i8_sc", err_out)) {
        if (d_w) cudaFree(d_w);
        if (d_s) cudaFree(d_s);
        (void)cudaGetLastError();
        return false;
    }
    ds41::dspark_diet_p20a::cuda::launch_quant_mk_head_bf16_to_i8(
        static_cast<const __nv_bfloat16*>(eff_mk_head.data), eff_mk_head.rows, head_off,
        d_w, d_s, V_local, D_mk, stream_);
    if (!check_cuda(cudaGetLastError(), "launch_quant_mk_head_bf16_to_i8", err_out) ||
        !check_cuda(cudaStreamSynchronize(stream_), "sync dspark_mk_i8 quant", err_out)) {
        cudaFree(d_w);
        cudaFree(d_s);
        return false;
    }
    d_dspark_mk_i8_w_      = d_w;
    d_dspark_mk_i8_sc_     = d_s;
    dspark_mk_i8_src_      = eff_mk_head.data;
    dspark_mk_i8_v_local_  = V_local;
    dspark_mk_i8_d_mk_     = D_mk;
    dspark_mk_i8_head_off_ = head_off;
    invalidate_dspark_full_graphs();
    return true;
}

// Why not, or empty.
static std::string draft_vocab_no_room(uint64_t min_free_ram_mib) {
    namespace dv = ds41::draft_vocab;
    const uint64_t avail_mib = ds41::z2b::read_mem_available_mib();
    if (ds41::z2b::ram_budget_allows(avail_mib, dv::kBuildMib, min_free_ram_mib, dv::kLaterMib)) return {};
    return dv::no_room_text(avail_mib, min_free_ram_mib);
}

// DS41_DRAFT_VOCAB. The startup agreement compares the setting. The rest is local to a rank: without memory its drafter
// reads all rows, and the other ranks do not notice.
bool Ds41Tp4Runtime::init_draft_vocab(std::string* err_out) {
    namespace dv = ds41::draft_vocab;
    const dv::Mode mode = dv::env_mode(weights_->world_size());
    if (mode == dv::Mode::Off) {
        if (const char* env = std::getenv("DS41_DRAFT_VOCAB"); env && env[0]) {
            std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DRAFT_VOCAB: not active, set to %s\n", weights_->rank(), env);
        }
        return true;
    }
    const auto& g16_view = weights_->lmhead_g16();
    const int shard = weights_->head_weight().rows, D_mk = dspark_mk_i8_d_mk_;
    const dv::Form form = dv::form_of(mode, weights_->world_size(), dspark_head_g16_, dspark_head_bf16_refine_);
    if (form == dv::Form::Packed) return init_draft_vocab_packed(mode, err_out);
    // Only the 4-bit draft head of three and four nodes has no form. Three have one if it refines from head.weight.
    const char* why = form == dv::Form::None ? "with this number of nodes it needs DS41_DSPARK_HEAD_G16=0"
        : g16_view.row_ids == nullptr ? "it needs DS41_LMHEAD_G16"
        : !dspark_head_g16_ || !dspark_head_bf16_refine_ || !owned_dspark_int8_head_.row_scale ? "it needs DS41_DSPARK_HEAD_G16 and DS41_DSPARK_HEAD_BF16_REFINE"
        : !dspark_mk_int8_ready_ || dspark_mk_i8_v_local_ != shard || D_mk % 16 != 0 ? "it needs the INT8 Markov table, 16 columns or a multiple"
        : gumbel_top8_cfg_.hybrid_toprace ? "it does not work with DS41_HYBRID_TOPRACE" : nullptr;
    const std::string no_room = why == nullptr ? draft_vocab_no_room(min_free_ram_mib_) : std::string();
    if (!no_room.empty()) why = no_room.c_str();
    if (why == nullptr) {
        const cudaError_t st = dvoc::build(draft_vocab_, g16_view.draft_rows, g16_view.row_ids, d_dspark_mk_i8_w_, d_dspark_mk_i8_sc_,
                                           owned_dspark_int8_head_.row_scale, D_mk, stream_);
        if (st == cudaErrorMemoryAllocation) why = "no memory for its tables";
        else if (!check_cuda(st, "build the tables of DS41_DRAFT_VOCAB", err_out)) return false;
    }
    if (why != nullptr) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DRAFT_VOCAB: not active, %s\n", weights_->rank(), why);
        return true;
    }
    draft_vocab_mode_ = mode;
    draft_vocab_follow_.reset(cfg_.max_slots);
    std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DRAFT_VOCAB=%d: drafts read %d of %d rows (%.1f MiB of copies)\n",
                 weights_->rank(), static_cast<int>(mode), draft_vocab_.rows, shard,
                 static_cast<double>(dv::Tables::bytes(draft_vocab_.rows, D_mk)) / (1 << 20));
    return true;
}

// Three and four nodes. The target may read the INT8 head of the drafter, so it keeps its order and the kept rows are copied.
bool Ds41Tp4Runtime::init_draft_vocab_packed(ds41::draft_vocab::Mode mode, std::string* err_out) {
    namespace dv = ds41::draft_vocab;
    const int shard = weights_->head_weight().rows, D_mk = dspark_mk_i8_d_mk_;
    const auto* state = static_cast<const ds41::dspark_p17f::DsparkHostState*>(h_dspark_meta_slab_);
    const CertInt8HeadView& head = weights_->has_cert_int8_head() ? weights_->cert_int8_head() : owned_dspark_int8_head_;
    int kept = 0;
    const std::vector<int32_t> ids = dv::shard_order(weights_->head_vocab_offset(), shard, kept, dv::kHeadTile);
    const char* why = ids.empty() ? "this shard has no other vocabulary"
        : !lmhead_g16_enabled_ && !head.w_int8 ? "it needs DS41_LMHEAD_G16" // the first wider draft gives Packed7 back then
        : !state || !state->packed7.tiles || state->packed_scale != head.row_scale || head.split_nibble ? "it needs the packed INT8 draft head"
        : !dspark_mk_int8_ready_ || dspark_mk_i8_v_local_ != shard || D_mk % 16 != 0 ? "it needs the INT8 Markov table, 16 columns or a multiple"
        : gumbel_top8_cfg_.hybrid_toprace ? "it does not work with DS41_HYBRID_TOPRACE" : nullptr;
    const std::string no_room = why == nullptr ? draft_vocab_no_room(min_free_ram_mib_) : std::string();
    if (!no_room.empty()) why = no_room.c_str();
    if (why == nullptr) {
        const int8_t* raw = head.w_int8; // the drafter dropped it unless the target needs it
        int8_t* unpacked = nullptr;
        cudaError_t st = cudaSuccess;
        if (raw == nullptr) {
            st = ds41::dspark_p17f::restore_raw_head(state->packed7, raw, stream_);
            unpacked = const_cast<int8_t*>(raw);
        }
        if (st == cudaSuccess) {
            st = dvoc::build_packed(draft_vocab_, draft_vocab_packed_, ids, kept, raw, head.row_scale, kHiddenSize, d_dspark_mk_i8_w_,
                                    d_dspark_mk_i8_sc_, D_mk, state->packed7.draft5 != nullptr, stream_);
        }
        if (unpacked != nullptr) (void)cudaFree(unpacked);
        if (st == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            why = "no memory for its copies";
        } else if (!check_cuda(st, "build the copies of DS41_DRAFT_VOCAB", err_out)) {
            return false;
        }
    }
    if (why != nullptr) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DRAFT_VOCAB: not active, %s\n", weights_->rank(), why);
        return true;
    }
    draft_vocab_mode_ = mode;
    draft_vocab_follow_.reset(cfg_.max_slots);
    const size_t bytes = dv::Tables::bytes(kept, D_mk) + static_cast<size_t>(kept) * (kHiddenSize + sizeof(int32_t)) +
                         draft_vocab_packed_.packed7_bytes + draft_vocab_packed_.draft5_bytes;
    std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DRAFT_VOCAB=%d: drafts read %d of %d rows (%.1f MiB of copies)\n",
                 weights_->rank(), static_cast<int>(mode), kept, shard, static_cast<double>(bytes) / (1 << 20));
    return true;
}

// True if the small vocabulary fits every request of the batch. A draft that is queued behind the target pass has only the
// last token before that pass; try_reuse_c1_draft() asks again.
bool Ds41Tp4Runtime::draft_vocab_small(const int32_t* slot_ids, const int32_t* tokens, const int32_t* anchor_positions,
                                       const ds41::SampleParams* sample_params, int B) const noexcept {
    namespace dv = ds41::draft_vocab;
    bool small = draft_vocab_.rows > 0 && B > 0;
    for (int b = 0; small && b < B; ++b) {
        small = dv::in_turn(draft_vocab_mode_, anchor_positions[b], sample_params ? sample_params[b].seed : 0u) &&
                draft_vocab_fits(slot_ids[b], tokens[b], anchor_positions[b]);
    }
    return small;
}

// DS41_DRAFT_VOCAB=2: what the drafts of this rank really read. The lines of all ranks must be the same.
void Ds41Tp4Runtime::count_draft_vocab(bool small) noexcept {
    if (draft_vocab_mode_ != ds41::draft_vocab::Mode::Pick) return;
    auto& n = draft_vocab_count_;
    n.small += small;
    n.choices = n.choices * 1000003u + (small ? 2u : 1u);
    if (++n.drafts % 64 != 0) return;
    std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DRAFT_VOCAB: %llu drafts, %llu with the small vocabulary, choices %016llx\n", weights_->rank(),
                 static_cast<unsigned long long>(n.drafts), static_cast<unsigned long long>(n.small), static_cast<unsigned long long>(n.choices));
}

bool Ds41Tp4Runtime::ensure_dspark_shortlist_scratch(int min_k, std::string* err_out) {
    if (!initialized_ || min_k <= 0) return false;
    const int alloc_k = std::max(min_k, kMaxSpecK);
    if (d_dspark_sl_local_ && d_dspark_sl_gather_ && dspark_sl_cap_k_ >= alloc_k) {
        return true;
    }
    void* d_loc = nullptr;
    void* d_gat = nullptr;
    const size_t loc_bytes = static_cast<size_t>(alloc_k) *
                             static_cast<size_t>(ds41::dspark_diet_p20a::kShortlistTopS) *
                             sizeof(ds41::dspark_diet_p20a::ShortlistCandI8);
    const size_t gat_bytes = static_cast<size_t>(kWorldSize) * loc_bytes;
    if (!check_cuda(cudaMalloc(&d_loc, loc_bytes), "cudaMalloc dspark_sl_local", err_out) ||
        !check_cuda(cudaMalloc(&d_gat, gat_bytes), "cudaMalloc dspark_sl_gather", err_out)) {
        if (d_loc) cudaFree(d_loc);
        if (d_gat) cudaFree(d_gat);
        (void)cudaGetLastError();
        return false;
    }
    if (d_dspark_sl_local_)  cudaFree(d_dspark_sl_local_);
    if (d_dspark_sl_gather_) cudaFree(d_dspark_sl_gather_);
    d_dspark_sl_local_  = d_loc;
    d_dspark_sl_gather_ = d_gat;
    dspark_sl_cap_k_    = alloc_k;
    invalidate_dspark_full_graphs();
    return true;
}

void Ds41Tp4Runtime::release_dspark_dense_fp4() noexcept {
    for (void* p : dspark_dense_fp4_allocs_) {
        if (p) (void)cudaFree(p);
    }
    dspark_dense_fp4_allocs_.clear();
    dspark_main_proj_fp4_ = ds41::dspark_diet_p20a::DsparkMxfp4WeightView{};
    for (auto& l : dspark_layers_fp4_) {
        l = DsparkLayerFp4Cache{};
    }
    dspark_dense_fp4_src_   = nullptr;
    dspark_dense_fp4_ready_ = false;
}

bool Ds41Tp4Runtime::ensure_dspark_dense_fp4(std::string* err_out) {
    if (!initialized_ || !weights_ || !weights_->has_dspark()) return false;
    const auto& dsp = weights_->dspark();
    if (dspark_dense_fp4_ready_ && dspark_dense_fp4_src_ == dsp.main_proj.weight) {
        return true;
    }
    release_dspark_dense_fp4();

    auto quant_one = [&](const Fp8WeightView& src,
                         ds41::dspark_diet_p20a::DsparkMxfp4WeightView& dst) -> bool {
        if (!src.valid() || (src.cols & 31) != 0) return true;
        uint8_t* d_w = nullptr;
        uint8_t* d_s = nullptr;
        const size_t w_bytes = static_cast<size_t>(src.rows) * static_cast<size_t>(src.cols >> 1);
        const size_t s_bytes = static_cast<size_t>(src.rows) * static_cast<size_t>(src.cols >> 5);
        if (!check_cuda(cudaMalloc(&d_w, w_bytes), "cudaMalloc dspark_fp4_w", err_out) ||
            !check_cuda(cudaMalloc(&d_s, s_bytes), "cudaMalloc dspark_fp4_s", err_out)) {
            if (d_w) cudaFree(d_w);
            if (d_s) cudaFree(d_s);
            (void)cudaGetLastError();
            return false;
        }
        dspark_dense_fp4_allocs_.push_back(d_w);
        dspark_dense_fp4_allocs_.push_back(d_s);
        ds41::dspark_diet_p20a::cuda::launch_quant_fp8_to_mxfp4(
            src.weight, src.scale, d_w, d_s, src.rows, src.cols, stream_);
        dst.weight = d_w;
        dst.scale  = d_s;
        dst.rows   = src.rows;
        dst.cols   = src.cols;
        return true;
    };

    if (!quant_one(dsp.main_proj, dspark_main_proj_fp4_)) {
        release_dspark_dense_fp4();
        return false;
    }
    for (int m = 0; m < dsp.num_layers; ++m) {
        const auto& lw = dsp.layers[static_cast<size_t>(m)];
        auto& dst = dspark_layers_fp4_[static_cast<size_t>(m)];
        if (!quant_one(lw.wq_a, dst.wq_a) ||
            !quant_one(lw.wkv, dst.wkv) ||
            !quant_one(lw.wq_b, dst.wq_b) ||
            !quant_one(lw.wo_a, dst.wo_a) ||
            !quant_one(lw.wo_b, dst.wo_b) ||
            !quant_one(lw.shared_w1, dst.shared_w1) ||
            !quant_one(lw.shared_w3, dst.shared_w3) ||
            !quant_one(lw.shared_w2, dst.shared_w2)) {
            release_dspark_dense_fp4();
            return false;
        }
    }
    if (!check_cuda(cudaGetLastError(), "ensure_dspark_dense_fp4", err_out) ||
        !check_cuda(cudaStreamSynchronize(stream_), "sync ensure_dspark_dense_fp4", err_out)) {
        release_dspark_dense_fp4();
        return false;
    }
    dspark_dense_fp4_src_   = dsp.main_proj.weight;
    dspark_dense_fp4_ready_ = true;
    invalidate_dspark_body_graphs();
    return true;
}

void Ds41Tp4Runtime::invalidate_dspark_full_graphs() noexcept {
    dspark_full_graphs_.clear();
    ++dspark_scratch_gen_;
    clear_seed_graphs();
}

void Ds41Tp4Runtime::invalidate_dspark_body_graphs() noexcept {
    dspark_body_graphs_.clear();
    invalidate_dspark_full_graphs();
}
