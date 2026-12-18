// src/runtime/21_kv_pool.cuh — Ds41KvPool allocation, snapshot, rollback, and fork slot management
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/21_kv_pool.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// Ds41KvPool Implementation
// ============================================================================

Ds41KvPool::~Ds41KvPool() {
    destroy();
}

bool Ds41KvPool::init(int max_slots, int kv_pool_tokens, int num_layers, int max_model_len, cudaStream_t stream) {
    destroy();
    if (max_slots <= 0 || kv_pool_tokens <= 0 || num_layers <= 0 || max_model_len <= 0) return false;

    max_slots_ = max_slots;
    num_layers_ = num_layers;
    kv_pool_tokens_ = kv_pool_tokens;
    stream_ = stream;
    const auto layout = kv_layout::kv_pool_layout(
        max_slots, kv_pool_tokens, num_layers, max_model_len, kv_layout::kv_packed_only_from_env());
    total_pages_ = layout.pages;
    max_pages_per_slot_ = layout.pages_per_slot;

    auto alloc_z = [&](auto** ptr, size_t bytes) -> bool {
        if (cudaMalloc(reinterpret_cast<void**>(ptr), bytes) != cudaSuccess) return false;
        if (cudaMemset(*ptr, 0, bytes) != cudaSuccess) return false;
        allocated_bytes_ += bytes;
        return true;
    };

    static_assert(sizeof(__nv_bfloat16) == sizeof(uint16_t));
    if (!alloc_z(&d_win_ring_, layout.win) ||
        (layout.comp && !alloc_z(&d_comp_kv_pool_, layout.comp)) ||
        !alloc_z(&d_comp_kv_fp4_pool_, layout.comp_fp4) ||
        (layout.idx && !alloc_z(&d_idx_k_pool_, layout.idx)) ||
        !alloc_z(&d_idx_k_packed_pool_, layout.idx_packed) ||
        !alloc_z(&d_page_tables_, layout.tables) ||
        !alloc_z(&d_carry_ckv_, layout.carry) ||
        !alloc_z(&d_carry_cscore_, layout.carry) ||
        !alloc_z(&d_carry_pos_, layout.carry_pos) ||
        !alloc_z(&d_snap_win_ring_, layout.snap_win) ||
        !alloc_z(&d_snap_carry_ckv_, layout.carry) ||
        !alloc_z(&d_snap_carry_cscore_, layout.carry) ||
        !alloc_z(&d_snap_carry_pos_, layout.carry_pos) ||
        !alloc_z(&d_slot_snap_base_, layout.slot_int) ||
        !alloc_z(&d_slot_swa_src_, layout.slot_int) ||
        !alloc_z(&d_spec_even_ckv_, layout.spec_even) ||
        !alloc_z(&d_spec_even_cscore_, layout.spec_even) ||
        !alloc_z(&d_spec_even_pos_, layout.spec_even_pos) ||
        allocated_bytes_ != layout.bytes()) {
        destroy();
        return false;
    }
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_slot_swa_src_), layout.slot_int, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void**>(&h_page_tables_), layout.tables, cudaHostAllocDefault) != cudaSuccess) {
        destroy();
        return false;
    }
    std::memset(h_page_tables_, 0xFF, layout.tables);
    ds41::p17g::init_slot_swa_src(h_slot_swa_src_, max_slots_);
    if (cudaMemcpy(d_slot_swa_src_, h_slot_swa_src_, layout.slot_int, cudaMemcpyHostToDevice) != cudaSuccess) {
        destroy();
        return false;
    }

    (void)cudaMemset(d_page_tables_, 0xFF, layout.tables);  // -1 sentinel
    (void)cudaMemset(d_carry_pos_, 0xFF, layout.carry_pos);  // -1 sentinel
    (void)cudaMemset(d_snap_carry_pos_, 0xFF, layout.carry_pos);
    (void)cudaMemset(d_slot_snap_base_, 0xFF, layout.slot_int);
    (void)cudaMemset(d_spec_even_pos_, 0xFF, layout.spec_even_pos);

    slot_seq_len_.assign(static_cast<size_t>(max_slots_), 0);
    slot_reset_epoch_.assign(static_cast<size_t>(max_slots_), 0ULL);
    slot_comp_len_.assign(static_cast<size_t>(max_slots_), {0, 0, 0, 0});
    slot_snap_valid_.assign(static_cast<size_t>(max_slots_), 0u);
    slot_snap_base_pos_.assign(static_cast<size_t>(max_slots_), -1);
    slot_snap_k_.assign(static_cast<size_t>(max_slots_), 0);
    slot_h2d_pending_.assign(static_cast<size_t>(max_slots_), 0u);
    active_spec_snapshots_ = 0;
    host_page_tables_.resize(static_cast<size_t>(max_slots_));
    for (int s = 0; s < max_slots_; ++s) {
        for (int src = 0; src < kNumKvSources; ++src) {
            host_page_tables_[s][src].clear();
        }
    }
    free_pages_.resize(static_cast<size_t>(total_pages_));
    for (int p = 0; p < total_pages_; ++p) {
        free_pages_[static_cast<size_t>(p)] = total_pages_ - 1 - p; // pop_back allocates 0, 1, 2...
    }
    return true;
}

void Ds41KvPool::destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_win_ring_);
    freep(d_comp_kv_pool_);
    freep(d_comp_kv_fp4_pool_);
    freep(d_idx_k_pool_);
    freep(d_idx_k_packed_pool_);
    freep(d_page_tables_);
    freep(d_carry_ckv_);
    freep(d_carry_cscore_);
    freep(d_carry_pos_);
    freep(d_snap_win_ring_);
    freep(d_snap_carry_ckv_);
    freep(d_snap_carry_cscore_);
    freep(d_snap_carry_pos_);
    freep(d_slot_snap_base_);
    freep(d_slot_swa_src_);
    if (h_slot_swa_src_) {
        cudaFreeHost(h_slot_swa_src_);
        h_slot_swa_src_ = nullptr;
    }
    if (h_page_tables_) {
        cudaFreeHost(h_page_tables_);
        h_page_tables_ = nullptr;
    }
    stream_ = nullptr;
    freep(d_spec_even_ckv_);
    freep(d_spec_even_cscore_);
    freep(d_spec_even_pos_);
    for (auto& r : rr_) freep(r.d_ids);
    rr_.clear();
    rr_armed_ = 0;
    page_shares_.clear();
    slot_seq_len_.clear();
    slot_reset_epoch_.clear();
    slot_comp_len_.clear();
    slot_snap_valid_.clear();
    slot_snap_base_pos_.clear();
    slot_snap_k_.clear();
    slot_h2d_pending_.clear();
    host_page_tables_.clear();
    free_pages_.clear();
    max_slots_ = num_layers_ = kv_pool_tokens_ = total_pages_ = max_pages_per_slot_ = active_spec_snapshots_ = 0;
    allocated_bytes_ = 0;
    num_active_forks_ = 0;
    for (auto& fk : forks_) {
        fk = ForkSlotEntry{};
        fk.shared_pages.fill(0);
        fk.cow_page_idx.fill(-1);
    }
}

bool Ds41KvPool::reset_slot(int slot_id, cudaStream_t stream) {
    if (slot_id < 0 || slot_id >= max_slots_) return false;
    const cudaStream_t s = (stream != nullptr) ? stream : stream_;
    if (num_active_forks_ > 0 &&
        (slot_id == forks_[0].src_slot || find_fork_index_by_dst(slot_id) >= 0)) {
        (void)finish_fork_slots(forks_[0].src_slot, -1, s);
    }
    disarm_resume_redirect(slot_id);
    slot_seq_len_[slot_id] = 0;
    slot_reset_epoch_[slot_id] += 1ULL;
    bool ok = true;
    const size_t row_bytes = static_cast<size_t>(max_pages_per_slot_) * sizeof(int32_t);
    if (h_page_tables_ != nullptr && slot_h2d_pending_[slot_id]) {
        if (cudaStreamSynchronize(s) != cudaSuccess) ok = false;
        std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u);
    }
    for (int src = 0; src < kNumKvSources; ++src) {
        slot_comp_len_[slot_id][src] = 0;
        for (int32_t pg : host_page_tables_[slot_id][src]) {
            if (pg >= 0) release_page_(pg);
        }
        host_page_tables_[slot_id][src].clear();
        const size_t row_off = static_cast<size_t>(slot_id * kNumKvSources + src) * max_pages_per_slot_;
        if (h_page_tables_ != nullptr) {
            std::memset(h_page_tables_ + row_off, 0xFF, row_bytes);
        }
        int32_t* d_row = d_page_tables_ + row_off;
        if (cudaMemsetAsync(d_row, 0xFF, row_bytes, s) != cudaSuccess) ok = false;
    }
    if (cudaMemsetAsync(d_carry_pos_ + slot_id * 3, 0xFF, 3 * sizeof(int32_t), s) != cudaSuccess) ok = false;
    if (cudaMemsetAsync(d_snap_carry_pos_ + slot_id * 3, 0xFF, 3 * sizeof(int32_t), s) != cudaSuccess) ok = false;
    if (cudaMemsetAsync(d_slot_snap_base_ + slot_id, 0xFF, sizeof(int32_t), s) != cudaSuccess) ok = false;
    if (h_slot_swa_src_ != nullptr && d_slot_swa_src_ != nullptr) {
        h_slot_swa_src_[slot_id] = static_cast<int32_t>(slot_id);
        if (cudaMemcpyAsync(d_slot_swa_src_ + slot_id, h_slot_swa_src_ + slot_id,
                            sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess) {
            ok = false;
        }
    }
    if (cudaMemsetAsync(d_spec_even_pos_ + static_cast<size_t>(slot_id) * 3 * kMaxSpecEvenSlots,
                        0xFF, 3 * kMaxSpecEvenSlots * sizeof(int32_t), s) != cudaSuccess) {
        ok = false;
    }
    if (slot_snap_valid_[slot_id]) {
        slot_snap_valid_[slot_id] = 0u;
        if (active_spec_snapshots_ > 0) --active_spec_snapshots_;
    }
    slot_snap_base_pos_[slot_id] = -1;
    slot_snap_k_[slot_id] = 0;
    return ok;
}

bool Ds41KvPool::snapshot_slot_for_spec(int slot_id, int max_draft_k, cudaStream_t stream) {
    if (slot_id < 0 || slot_id >= max_slots_ || max_draft_k < 0 || max_draft_k > kMaxSpecK) return false;
    const int base_pos = slot_seq_len_[slot_id];
    const int snap_cnt = std::min(kMaxSpecSnapRing, max_draft_k + 1);

    // 1. Snapshot SWA ring slots `(base_pos + 0 .. base_pos + max_draft_k) & 127` across all layers
    rt_kv_win_ring_snapshot_kernel<<<dim3((kHeadDim + 255) / 256, num_layers_, snap_cnt), 256, 0, stream>>>(
        d_win_ring_, d_snap_win_ring_, slot_id, base_pos, snap_cnt, num_layers_);

    // 2. Snapshot pre-verify 2:1 odd-token carry state (sources 0, 1, 2)
    const size_t carry_slot_elems = 3u * kHeadDim;
    const size_t carry_off = static_cast<size_t>(slot_id) * carry_slot_elems;
    if (cudaMemcpyAsync(d_snap_carry_ckv_ + carry_off, d_carry_ckv_ + carry_off,
                        carry_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_snap_carry_cscore_ + carry_off, d_carry_cscore_ + carry_off,
                        carry_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_snap_carry_pos_ + slot_id * 3, d_carry_pos_ + slot_id * 3,
                        3 * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return false;
    }

    // 3. Arm verify-batch even-token recording for this slot
    const int32_t base_i32 = static_cast<int32_t>(base_pos);
    if (cudaMemcpyAsync(d_slot_snap_base_ + slot_id, &base_i32, sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemsetAsync(d_spec_even_pos_ + static_cast<size_t>(slot_id) * 3 * kMaxSpecEvenSlots,
                        0xFF, 3 * kMaxSpecEvenSlots * sizeof(int32_t), stream) != cudaSuccess) {
        return false;
    }

    if (!slot_snap_valid_[slot_id]) {
        slot_snap_valid_[slot_id] = 1u;
        ++active_spec_snapshots_;
    }
    slot_snap_base_pos_[slot_id] = base_pos;
    slot_snap_k_[slot_id] = max_draft_k;
    return cudaGetLastError() == cudaSuccess;
}

bool Ds41KvPool::queue_c1_rollback(const c1_pipe::Plan& p, c1_pipe::Device* dev, cudaStream_t stream) {
    if (!dev || p.slot < 0 || p.slot >= max_slots_ || !slot_snap_valid_[p.slot] || slot_snap_base_pos_[p.slot] != p.base ||
        slot_snap_k_[p.slot] < p.primary - 1 || slot_seq_len_[p.slot] != p.base + p.primary ||
        num_active_forks_ != p.forks) return false;
    for (int i = 0; i < num_active_forks_; ++i) {
        if (fork_src_slot(i) != p.slot || fork_dst_slot(i) != p.fork_slot[i] ||
            fork_j_star(i) != p.depth[i] || fork_base_pos(i) != p.base || fork_len(i) != p.fork_len[i]) return false;
    }
    // A continuation may cross a page boundary beyond the last primary row.
    // The engine preflights this growth before preparing the private pages.
    if (p.span > p.primary) {
        for (int src = 0; src < kNumKvSources; ++src)
            if (!ensure_compressed_capacity(p.slot, src, (p.base + p.span) / kKvCompressRatios[src], stream))
                return false;
    }
    const c1_pipe::KvView<__nv_bfloat16> kv{
        d_win_ring_, d_snap_win_ring_, num_layers_, d_carry_ckv_, d_carry_cscore_,
        d_spec_even_ckv_, d_spec_even_cscore_, d_carry_pos_, d_spec_even_pos_,
        d_page_tables_, max_pages_per_slot_, d_comp_kv_pool_, d_idx_k_pool_,
        d_comp_kv_fp4_pool_, d_idx_k_packed_pool_};
    c1_pipe::rollback<<<p.span * num_layers_ + 3 + kNumKvSources, 256, 0, stream>>>(p, dev, kv);
    return cudaGetLastError() == cudaSuccess;
}

bool Ds41KvPool::truncate_slot(int slot_id, int new_len, cudaStream_t stream, bool device_committed) {
    if (slot_id < 0 || slot_id >= max_slots_ || new_len < 0) return false;
    const int old_len = slot_seq_len_[slot_id];
    if (new_len > old_len) return false;

    const bool had_snap = (slot_snap_valid_[slot_id] != 0u);
    const int base_pos = slot_snap_base_pos_[slot_id];
    const int snap_k = slot_snap_k_[slot_id];

    if (new_len < old_len) {
        // 1. Restore overwritten SWA ring slots for rejected positions `[new_len .. old_len - 1]`
        if (!device_committed && had_snap && new_len >= base_pos) {
            const int end_pos = std::min(old_len, base_pos + snap_k + 1);
            const int restore_cnt = end_pos - new_len;
            if (restore_cnt > 0) {
                rt_kv_win_ring_restore_kernel<<<dim3((kHeadDim + 255) / 256, num_layers_, restore_cnt), 256, 0, stream>>>(
                    d_snap_win_ring_, d_win_ring_, slot_id, base_pos, new_len, restore_cnt, num_layers_);
            }
        }

        // 2. Restore exact 2:1 odd-token carry state for sources 0, 1, 2
        if (!device_committed) rt_kv_restore_carry_kernel<<<3, 256, 0, stream>>>(
            d_snap_carry_ckv_, d_snap_carry_cscore_, d_snap_carry_pos_,
            d_spec_even_ckv_, d_spec_even_cscore_, d_spec_even_pos_,
            d_carry_ckv_, d_carry_cscore_, d_carry_pos_,
            slot_id, new_len);

        // 3. Truncate compressed KV lengths and return freed trailing pages to `free_pages_`
        bool any_page_shrunk = false;
        for (int src = 0; src < kNumKvSources; ++src) {
            const int ratio = kKvCompressRatios[src];
            const int new_comp = new_len / ratio;
            slot_comp_len_[slot_id][src] = new_comp;
            const int need_pages = kv_layout::kv_pages_for_entries(new_comp);
            auto& tbl = host_page_tables_[slot_id][src];
            const int old_pages = static_cast<int>(tbl.size());
            if (old_pages > need_pages) {
                any_page_shrunk = true;
                while (static_cast<int>(tbl.size()) > need_pages) {
                    if (tbl.back() >= 0) release_page_(tbl.back());
                    tbl.pop_back();
                }
                int32_t* d_freed = d_page_tables_ + (slot_id * kNumKvSources + src) * max_pages_per_slot_ + need_pages;
                (void)cudaMemsetAsync(d_freed, 0xFF,
                                      static_cast<size_t>(old_pages - need_pages) * sizeof(int32_t), stream);
            }
        }
        if (any_page_shrunk && h_page_tables_ != nullptr && slot_h2d_pending_[slot_id]) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u);
        }

        slot_seq_len_[slot_id] = new_len;
        // Shared prefix pages (DS41_PREFIX_RESUME / DS41_PREFIX_SHARE) are read-only for every
        // holder: if the truncation left this slot's next append inside a page another slot
        // still holds, give this slot a private copy first.
        if (page_shares_.active() && !cow_shared_tail_pages_(slot_id, stream)) return false;
    }

    // Disarm snapshot after commit/rollback
    if (had_snap) {
        (void)cudaMemsetAsync(d_slot_snap_base_ + slot_id, 0xFF, sizeof(int32_t), stream);
        slot_snap_valid_[slot_id] = 0u;
        slot_snap_base_pos_[slot_id] = -1;
        slot_snap_k_[slot_id] = 0;
        if (active_spec_snapshots_ > 0) --active_spec_snapshots_;
    }

    if (stream == nullptr) {
        return cudaStreamSynchronize(nullptr) == cudaSuccess;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool Ds41KvPool::ensure_compressed_capacity(int slot_id, int src_idx, int min_comp_len, cudaStream_t stream) {
    if (slot_id < 0 || slot_id >= max_slots_ || src_idx < 0 || src_idx >= kNumKvSources) return false;
    const int need_pages = (min_comp_len + kKvPageTokens - 1) / kKvPageTokens;
    if (need_pages > max_pages_per_slot_) return false;
    auto& tbl = host_page_tables_[slot_id][src_idx];
    const int old_pages = static_cast<int>(tbl.size());
    if (need_pages <= old_pages) return true;
    const int add = need_pages - old_pages;
    if (static_cast<int>(free_pages_.size()) < add) return false;

    const size_t entry_off = static_cast<size_t>(slot_id * kNumKvSources + src_idx) * max_pages_per_slot_ + old_pages;
    int32_t* h_dst = (h_page_tables_ != nullptr) ? (h_page_tables_ + entry_off) : nullptr;
    for (int i = 0; i < add; ++i) {
        const int32_t pg = free_pages_.back();
        free_pages_.pop_back();
        tbl.push_back(pg);
        if (h_dst != nullptr) h_dst[i] = pg;
    }
    int32_t* d_dst = d_page_tables_ + entry_off;
    const size_t bytes = static_cast<size_t>(add) * sizeof(int32_t);
    cudaError_t err = cudaSuccess;
    if (h_dst != nullptr) {
        err = cudaMemcpyAsync(d_dst, h_dst, bytes, cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess) {
            slot_h2d_pending_[slot_id] = 1u;
        }
    } else {
        err = cudaMemcpyAsync(d_dst, tbl.data() + old_pages, bytes, cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    }
    if (err != cudaSuccess) {
        for (int i = add - 1; i >= 0; --i) {
            free_pages_.push_back(tbl.back());
            tbl.pop_back();
            if (h_dst != nullptr) h_dst[i] = -1;
        }
        return false;
    }
    return true;
}

bool Ds41KvPool::prepare_fork_slots(
    int src_slot,
    int num_forks,
    const int* fork_slots,
    int base_pos,
    const int* j_stars,
    cudaStream_t stream,
    const int* fork_lens
) {
    if (num_active_forks_ > 0 || num_forks < 1 || num_forks > kMaxForkBranches ||
        !fork_slots || !j_stars ||
        src_slot < 0 || src_slot >= max_slots_ || base_pos < 0) {
        return false;
    }
    int resolved_lens[kMaxForkBranches]{};
    for (int f = 0; f < num_forks; ++f) {
        if (fork_slots[f] < 0 || fork_slots[f] >= max_slots_ ||
            fork_slots[f] == src_slot ||
            j_stars[f] < 0 || j_stars[f] >= kMaxSpecK) {
            return false;
        }
        const int flen = (fork_lens != nullptr) ? fork_lens[f] : 1;
        if (flen < 1 || flen > ds41::ytree_p28a::kMaxForkLen || (f && flen != 1)) {
            return false;
        }
        resolved_lens[f] = flen;
        for (int g = 0; g < f; ++g) {
            if (fork_slots[f] == fork_slots[g]) return false;
        }
    }
    for (int f = 0; f < num_forks; ++f) {
        if (slot_seq_len_[fork_slots[f]] > 0) {
            if (!reset_slot(fork_slots[f], stream)) return false;
        }
    }

    // Atomic page-budget precheck across ALL branches before mutating pool state!
    int total_new_pages = 0;
    std::array<std::array<kv_layout::KvForkPages, kNumKvSources>, kMaxForkBranches> plans{};
    for (int f = 0; f < num_forks; ++f) {
        const int pos_s = base_pos + j_stars[f] + 1;
        const int flen  = resolved_lens[f];
        for (int src = 0; src < kNumKvSources; ++src) {
            auto& plan = plans[f][src];
            plan = kv_layout::kv_fork_pages(base_pos, pos_s + flen, kKvCompressRatios[src],
                static_cast<int>(host_page_tables_[src_slot][src].size()));
            if (plan.needed > max_pages_per_slot_) return false;
            total_new_pages += plan.needed - plan.shared;
        }
    }
    if (static_cast<int>(free_pages_.size()) < total_new_pages) {
        return false;
    }

    if (h_page_tables_ != nullptr) {
        bool need_sync = false;
        for (int f = 0; f < num_forks; ++f) {
            if (slot_h2d_pending_[fork_slots[f]]) {
                need_sync = true;
                break;
            }
        }
        if (need_sync) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u);
        }
    }

    const size_t carry_slot_elems = 3u * kHeadDim;

    for (int f = 0; f < num_forks; ++f) {
        const int fork_slot = fork_slots[f];
        const int j_star    = j_stars[f];
        const int flen      = resolved_lens[f];
        const int pos_s     = base_pos + j_star + 1;

        auto& fk = forks_[static_cast<size_t>(f)];
        fk = ForkSlotEntry{};
        fk.src_slot = src_slot;
        fk.dst_slot = fork_slot;
        fk.base_pos = base_pos;
        fk.j_star   = j_star;
        fk.fork_len = flen;
        fk.shared_pages.fill(0);
        fk.cow_page_idx.fill(-1);

        // Pass 17G Part 2: ZERO-COPY Historical SWA Ring!
        // Eliminates the 2 x 5 MiB = 10 MiB D2D SWA ring copy: historical reads (< base_pos)
        // read directly from `src_slot`'s ring via `d_slot_swa_src_[fork_slot] = src_slot`,
        // while `rt_kv_win_ring_commit_kernel` writes ONLY the sibling's new token(s) to
        // `fork_slot`'s ring (and `finish_fork_slots` copies the winning entries!).

        // 1. Copy 2:1 odd-token carry state (sources 0, 1, 2)
        if (cudaMemcpyAsync(
                d_carry_ckv_ + static_cast<size_t>(fork_slot) * carry_slot_elems,
                d_carry_ckv_ + static_cast<size_t>(src_slot)  * carry_slot_elems,
                carry_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(
                d_carry_cscore_ + static_cast<size_t>(fork_slot) * carry_slot_elems,
                d_carry_cscore_ + static_cast<size_t>(src_slot)  * carry_slot_elems,
                carry_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(
                d_carry_pos_ + fork_slot * 3,
                d_carry_pos_ + src_slot  * 3,
                3 * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            if (num_active_forks_ > 0) (void)finish_fork_slots(src_slot, -1, stream);
            return false;
        }
        // Pass 28A: When evaluating multi-token continuation (`flen > 1`), arm `d_slot_snap_base_[fork_slot]`
        // so the already-running `rt_csa2_record_spec_even_kernel` captures every even position in
        // `[pos_s .. pos_s + flen - 1]` for exact 0-ULP partial-continuation 2:1 carry commit!
        if (flen > 1 && d_slot_snap_base_ != nullptr && d_spec_even_pos_ != nullptr) {
            const int32_t ps_i32 = static_cast<int32_t>(pos_s);
            if (cudaMemcpyAsync(d_slot_snap_base_ + fork_slot, &ps_i32, sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemsetAsync(d_spec_even_pos_ + static_cast<size_t>(fork_slot) * 3 * kMaxSpecEvenSlots,
                                0xFF, 3 * kMaxSpecEvenSlots * sizeof(int32_t), stream) != cudaSuccess) {
                if (num_active_forks_ > 0) (void)finish_fork_slots(src_slot, -1, stream);
                return false;
            }
        }

        // 3. Build COW page tables: share read-only committed pages [0..sh), allocate fresh tail COW pages
        //    Register branch active before popping pages so any mid-loop failure cleanly releases ALL COW pages.
        num_active_forks_ = f + 1;
        for (int src = 0; src < kNumKvSources; ++src) {
            const auto& src_tbl = host_page_tables_[src_slot][src];
            auto& dst_tbl       = host_page_tables_[fork_slot][src];
            dst_tbl.clear();
            const int sh = plans[f][src].shared;
            const int nd = plans[f][src].needed;
            dst_tbl.reserve(static_cast<size_t>(nd));
            for (int p = 0; p < sh; ++p) {
                dst_tbl.push_back(src_tbl[static_cast<size_t>(p)]);
            }
            for (int p = sh; p < nd; ++p) {
                dst_tbl.push_back(free_pages_.back());
                free_pages_.pop_back();
            }
            fk.shared_pages[src] = sh;
            fk.cow_page_idx[src] = (sh < nd) ? sh : -1;

            // If `src_slot` already has committed entries inside tail page `sh`, COW-copy that single 64-tok page!
            if (plans[f][src].copy_tail) {
                const int32_t s_pg = src_tbl[static_cast<size_t>(sh)];
                const int32_t d_pg = dst_tbl[static_cast<size_t>(sh)];
                if (s_pg >= 0 && d_pg >= 0 && s_pg != d_pg) {
                    auto copy = [stream](void* dst, const void* src_ptr, size_t bytes) {
                        return cudaMemcpyAsync(dst, src_ptr, bytes, cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
                    };
                    if (!kv_layout::kv_copy_page(d_comp_kv_pool_, d_comp_kv_fp4_pool_, d_idx_k_pool_,
                                                 d_idx_k_packed_pool_, d_pg, s_pg, copy)) {
                        (void)finish_fork_slots(src_slot, -1, stream);
                        return false;
                    }
                }
            }

            const size_t row_off = static_cast<size_t>(fork_slot * kNumKvSources + src) * max_pages_per_slot_;
            int32_t* d_row = d_page_tables_ + row_off;
            if (nd > 0) {
                const size_t bytes = static_cast<size_t>(nd) * sizeof(int32_t);
                cudaError_t cpy_err = cudaSuccess;
                if (h_page_tables_ != nullptr) {
                    int32_t* h_row = h_page_tables_ + row_off;
                    std::memcpy(h_row, dst_tbl.data(), bytes);
                    cpy_err = cudaMemcpyAsync(d_row, h_row, bytes, cudaMemcpyHostToDevice, stream);
                    if (cpy_err == cudaSuccess) {
                        slot_h2d_pending_[fork_slot] = 1u;
                    }
                } else {
                    cpy_err = cudaMemcpyAsync(d_row, dst_tbl.data(), bytes, cudaMemcpyHostToDevice, stream);
                    if (cpy_err == cudaSuccess) cpy_err = cudaStreamSynchronize(stream);
                }
                if (cpy_err != cudaSuccess) {
                    (void)finish_fork_slots(src_slot, -1, stream);
                    return false;
                }
            }
            slot_comp_len_[fork_slot][src] = base_pos / kKvCompressRatios[src];
        }
        slot_seq_len_[fork_slot] = pos_s;
    }

    // Pass 17G Part 2: Publish 1-int per-slot SWA read-source mapping (e.g. 64 B async H2D vs 10 MiB D2D!)
    if (h_slot_swa_src_ != nullptr && d_slot_swa_src_ != nullptr) {
        ds41::p17g::apply_fork_slot_swa_src(h_slot_swa_src_, max_slots_, src_slot, num_forks, fork_slots);
        if (cudaMemcpyAsync(d_slot_swa_src_, h_slot_swa_src_,
                            static_cast<size_t>(max_slots_) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            (void)finish_fork_slots(src_slot, -1, stream);
            return false;
        }
    }

    return cudaGetLastError() == cudaSuccess;
}

bool Ds41KvPool::prepare_fork_slot(int src_slot, int fork_slot, int base_pos, int j_star, cudaStream_t stream) {
    return prepare_fork_slots(src_slot, 1, &fork_slot, base_pos, &j_star, stream);
}

bool Ds41KvPool::finish_fork_slots(int src_slot, int winner_idx, cudaStream_t stream, int win_fork_kv_len, bool device_committed) {
    if (num_active_forks_ <= 0 || forks_[0].src_slot != src_slot) {
        return false;
    }
    bool ok = true;

    // A queued C1 winner is already copied into the primary's writable pages.
    // Only the fork page releases below remain.
    if (!device_committed && winner_idx >= 0 && winner_idx < num_active_forks_) {
        const auto& win       = forks_[static_cast<size_t>(winner_idx)];
        const int   fork_slot = win.dst_slot;
        const int   pos_s     = win.base_pos + win.j_star + 1;
        const int   kv_len    = (win_fork_kv_len >= 1) ? std::min(win_fork_kv_len, win.fork_len) : 1;
        const int   new_len   = pos_s + kv_len;

        // 1. Roll src_slot back to `pos_s` (committing primary prefix [0..j_star] cleanly!)
        if (!truncate_slot(src_slot, pos_s, stream)) {
            ok = false;
        } else {
            // 2. Ensure src_slot has compressed capacity for `new_len = pos_s + kv_len`
            for (int src = 0; src < kNumKvSources && ok; ++src) {
                const int ratio = kKvCompressRatios[src];
                const int c_new = new_len / ratio;
                if (c_new > 0 && !ensure_compressed_capacity(src_slot, src, c_new, stream)) {
                    ok = false;
                }
            }
        }
        if (ok) {
            // 3. Copy winning sibling's SWA ring entries `(pos_s + 0 .. pos_s + kv_len - 1) & 127` across all layers -> src_slot
            rt_fork_commit_win_ring_kernel<<<num_layers_, 256, 0, stream>>>(
                d_win_ring_, fork_slot, src_slot, pos_s, num_layers_, kv_len);

            // 4. Copy ALL winning sibling's compressed KV entries `[pos_s / ratio .. new_len / ratio)` -> src_slot
            for (int src = 0; src < kNumKvSources; ++src) {
                const int ratio   = kKvCompressRatios[src];
                const int c_start = pos_s / ratio;
                const int c_new   = new_len / ratio;
                for (int c_idx = c_start; c_idx < c_new; ++c_idx) {
                    rt_fork_copy_single_comp_entry_kernel<<<1, 256, 0, stream>>>(
                        d_page_tables_, d_comp_kv_pool_, d_comp_kv_fp4_pool_,
                        d_idx_k_pool_, d_idx_k_packed_pool_,
                        fork_slot, src_slot, c_idx, src, max_pages_per_slot_);
                }
                slot_comp_len_[src_slot][src] = c_new;
            }

            // 5. Commit exact 2:1 odd-token carry state for `new_len = pos_s + kv_len`
            if ((new_len & 1) == 1) {
                if (kv_len == win.fork_len) {
                    const size_t carry_slot_elems = 3u * kHeadDim;
                    if (cudaMemcpyAsync(
                            d_carry_ckv_ + static_cast<size_t>(src_slot) * carry_slot_elems,
                            d_carry_ckv_ + static_cast<size_t>(fork_slot) * carry_slot_elems,
                            carry_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                        cudaMemcpyAsync(
                            d_carry_cscore_ + static_cast<size_t>(src_slot) * carry_slot_elems,
                            d_carry_cscore_ + static_cast<size_t>(fork_slot) * carry_slot_elems,
                            carry_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                        cudaMemcpyAsync(
                            d_carry_pos_ + src_slot * 3,
                            d_carry_pos_ + fork_slot * 3,
                            3 * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                        ok = false;
                    }
                } else {
                    rt_fork_commit_carry_from_spec_even_kernel<<<3, 256, 0, stream>>>(
                        d_spec_even_ckv_, d_spec_even_cscore_, d_spec_even_pos_,
                        d_carry_ckv_, d_carry_cscore_, d_carry_pos_,
                        fork_slot, src_slot, new_len - 1);
                }
            } else {
                if (cudaMemsetAsync(d_carry_pos_ + src_slot * 3, 0xFF, 3 * sizeof(int32_t), stream) != cudaSuccess) {
                    ok = false;
                }
            }

            if (ok) {
                slot_seq_len_[src_slot] = new_len;
            }
        }
    }

    // Always release ONLY each fork_slot's non-shared COW pages (NEVER double-free src_slot's shared pages!)
    int clear_fork_slots[kMaxForkBranches]{};
    const int clear_nf = num_active_forks_;
    for (int f = num_active_forks_ - 1; f >= 0; --f) {
        const auto& fk        = forks_[static_cast<size_t>(f)];
        const int   fork_slot = fk.dst_slot;
        clear_fork_slots[f]   = fork_slot;
        if (fork_slot < 0 || fork_slot >= max_slots_) continue;
        for (int src = 0; src < kNumKvSources; ++src) {
            auto& tbl = host_page_tables_[fork_slot][src];
            const int sh = fk.shared_pages[src];
            for (int p = static_cast<int>(tbl.size()) - 1; p >= sh; --p) {
                if (tbl[static_cast<size_t>(p)] >= 0) {
                    free_pages_.push_back(tbl[static_cast<size_t>(p)]);
                }
            }
            const int old_n = static_cast<int>(tbl.size());
            tbl.clear();
            slot_comp_len_[fork_slot][src] = 0;
            if (old_n > 0) {
                int32_t* d_row = d_page_tables_ + (fork_slot * kNumKvSources + src) * max_pages_per_slot_;
                (void)cudaMemsetAsync(d_row, 0xFF, static_cast<size_t>(old_n) * sizeof(int32_t), stream);
            }
        }
        (void)cudaMemsetAsync(d_carry_pos_ + fork_slot * 3, 0xFF, 3 * sizeof(int32_t), stream);
        if (fk.fork_len > 1 && d_slot_snap_base_ != nullptr) {
            (void)cudaMemsetAsync(d_slot_snap_base_ + fork_slot, 0xFF, sizeof(int32_t), stream);
        }
        slot_seq_len_[fork_slot] = 0;
        slot_reset_epoch_[fork_slot] += 1ULL;
    }

    if (h_slot_swa_src_ != nullptr && d_slot_swa_src_ != nullptr && clear_nf > 0) {
        ds41::p17g::clear_fork_slot_swa_src(h_slot_swa_src_, max_slots_, clear_nf, clear_fork_slots);
        if (cudaMemcpyAsync(d_slot_swa_src_, h_slot_swa_src_,
                            static_cast<size_t>(max_slots_) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            ok = false;
        }
    }

    num_active_forks_ = 0;
    for (auto& fk : forks_) {
        fk = ForkSlotEntry{};
        fk.shared_pages.fill(0);
        fk.cow_page_idx.fill(-1);
    }
    return ok && (cudaGetLastError() == cudaSuccess);
}

bool Ds41KvPool::finish_fork_slot(int src_slot, int fork_slot, bool took_sibling, int base_pos, int j_star, cudaStream_t stream) {
    (void)base_pos;
    (void)j_star;
    if (num_active_forks_ != 1 || forks_[0].src_slot != src_slot || forks_[0].dst_slot != fork_slot) {
        return false;
    }
    return finish_fork_slots(src_slot, took_sibling ? 0 : -1, stream);
}

void Ds41KvPool::set_slot_seq_len(int slot_id, int new_seq_len) {
    if (slot_id >= 0 && slot_id < max_slots_) slot_seq_len_[slot_id] = new_seq_len;
}

int Ds41KvPool::slot_seq_len(int slot_id) const noexcept {
    return (slot_id >= 0 && slot_id < max_slots_) ? slot_seq_len_[slot_id] : 0;
}

int Ds41KvPool::slot_comp_len(int slot_id, int src_idx) const noexcept {
    if (slot_id < 0 || slot_id >= max_slots_ || src_idx < 0 || src_idx >= kNumKvSources) return 0;
    return slot_comp_len_[slot_id][src_idx];
}

void Ds41KvPool::set_slot_comp_len(int slot_id, int src_idx, int new_comp_len) {
    if (slot_id >= 0 && slot_id < max_slots_ && src_idx >= 0 && src_idx < kNumKvSources) {
        slot_comp_len_[slot_id][src_idx] = new_comp_len;
    }
}

uint64_t Ds41KvPool::slot_reset_epoch(int slot_id) const noexcept {
    return (slot_id >= 0 && slot_id < max_slots_) ? slot_reset_epoch_[slot_id] : 0ULL;
}


// ============================================================================
// DS41_PREFIX_RESUME: shared prefix pages + per-slot compressed-write redirect
// ============================================================================
void Ds41KvPool::release_page_(int32_t page) {
    if (page_shares_.release(page)) free_pages_.push_back(page); // else another holder keeps it
}

bool Ds41KvPool::share_prefix_pages(int dst_slot, int src_slot, int len) {
    if (dst_slot < 0 || dst_slot >= max_slots_ || src_slot < 0 || src_slot >= max_slots_ ||
        dst_slot == src_slot || len <= 0 || (len % (2 * kKvPageTokens)) != 0 ||
        len > slot_seq_len_[src_slot] || slot_seq_len_[dst_slot] != 0 || num_active_forks_ > 0 ||
        slot_snap_valid_[dst_slot] || slot_snap_valid_[src_slot] || resume_redirect_armed(dst_slot)) {
        return false;
    }
    std::array<int, kNumKvSources> n{};
    for (int src = 0; src < kNumKvSources; ++src) {
        const int entries = len / kKvCompressRatios[src];
        n[src] = entries / kKvPageTokens;
        const auto& stbl = host_page_tables_[src_slot][src];
        if (!host_page_tables_[dst_slot][src].empty() || slot_comp_len_[src_slot][src] < entries ||
            n[src] > static_cast<int>(stbl.size()) || n[src] > max_pages_per_slot_) {
            return false;
        }
        for (int i = 0; i < n[src]; ++i) {
            const int32_t pg = stbl[static_cast<size_t>(i)];
            if (pg < 0 || pg >= total_pages_) return false;
            if (page_shares_.active() && !page_shares_.can_add(pg)) return false;
        }
    }
    page_shares_.init(total_pages_);
    // Pending async table uploads of this pool must land before the synchronous copies below.
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u);
    for (int src = 0; src < kNumKvSources; ++src) {
        const auto& stbl = host_page_tables_[src_slot][src];
        auto& dtbl = host_page_tables_[dst_slot][src];
        dtbl.assign(stbl.begin(), stbl.begin() + n[src]);
        for (int32_t pg : dtbl) page_shares_.add(pg);
        const size_t row_off = static_cast<size_t>(dst_slot * kNumKvSources + src) * max_pages_per_slot_;
        if (h_page_tables_ != nullptr && n[src] > 0) {
            std::memcpy(h_page_tables_ + row_off, dtbl.data(), static_cast<size_t>(n[src]) * sizeof(int32_t));
        }
        if (n[src] > 0 &&
            cudaMemcpy(d_page_tables_ + row_off, dtbl.data(), static_cast<size_t>(n[src]) * sizeof(int32_t),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            return false; // caller resets dst, which releases the references taken so far
        }
        slot_comp_len_[dst_slot][src] = len / kKvCompressRatios[src];
    }
    slot_seq_len_[dst_slot] = len;
    return true;
}

bool Ds41KvPool::cow_shared_tail_pages_(int slot_id, cudaStream_t stream) {
    const cudaStream_t s = (stream != nullptr) ? stream : stream_;
    for (int src = 0; src < kNumKvSources; ++src) {
        const int comp = slot_comp_len_[slot_id][src];
        if (comp % kKvPageTokens == 0) continue; // next append starts a fresh page
        auto& tbl = host_page_tables_[slot_id][src];
        const int idx = comp / kKvPageTokens;
        if (idx >= static_cast<int>(tbl.size())) continue;
        const int32_t old_pg = tbl[static_cast<size_t>(idx)];
        if (old_pg < 0 || page_shares_.refs(old_pg) <= 0) continue;
        if (free_pages_.empty()) return false;
        const int32_t new_pg = free_pages_.back();
        free_pages_.pop_back();
        auto copy = [s](void* dst, const void* src_ptr, size_t bytes) {
            return cudaMemcpyAsync(dst, src_ptr, bytes, cudaMemcpyDeviceToDevice, s) == cudaSuccess;
        };
        if (!kv_layout::kv_copy_page(d_comp_kv_pool_, d_comp_kv_fp4_pool_, d_idx_k_pool_,
                                     d_idx_k_packed_pool_, new_pg, old_pg, copy)) {
            free_pages_.push_back(new_pg);
            return false;
        }
        tbl[static_cast<size_t>(idx)] = new_pg;
        (void)page_shares_.release(old_pg); // refs > 0: the other holder keeps it
        const size_t row_off = static_cast<size_t>(slot_id * kNumKvSources + src) * max_pages_per_slot_ + idx;
        // Synchronous table update (rare: only after a truncation into a shared page).
        if (cudaStreamSynchronize(s) != cudaSuccess) return false;
        std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u);
        if (h_page_tables_ != nullptr) h_page_tables_[row_off] = new_pg;
        if (cudaMemcpy(d_page_tables_ + row_off, &new_pg, sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

bool Ds41KvPool::clone_prefix_pages(int dst_slot, int src_slot, int len, const int32_t* comp_lens) {
    if (dst_slot < 0 || dst_slot >= max_slots_ || src_slot < 0 || src_slot >= max_slots_ ||
        dst_slot == src_slot || len <= 0 || comp_lens == nullptr ||
        len > slot_seq_len_[src_slot] || slot_seq_len_[dst_slot] != 0 || num_active_forks_ > 0 ||
        slot_snap_valid_[dst_slot] || slot_snap_valid_[src_slot] || resume_redirect_armed(dst_slot)) {
        return false;
    }
    std::array<int, kNumKvSources> full{}, part{};
    int new_pages = 0;
    for (int src = 0; src < kNumKvSources; ++src) {
        const int entries = comp_lens[src];
        const auto& stbl = host_page_tables_[src_slot][src];
        if (entries != len / kKvCompressRatios[src] || entries > slot_comp_len_[src_slot][src] ||
            !host_page_tables_[dst_slot][src].empty()) {
            return false;
        }
        full[src] = entries / kKvPageTokens;
        part[src] = entries % kKvPageTokens;
        const int pages = full[src] + (part[src] ? 1 : 0);
        if (pages > static_cast<int>(stbl.size()) || pages > max_pages_per_slot_) return false;
        for (int i = 0; i < pages; ++i) {
            const int32_t pg = stbl[static_cast<size_t>(i)];
            if (pg < 0 || pg >= total_pages_) return false;
            if (i < full[src] && page_shares_.active() && !page_shares_.can_add(pg)) return false;
        }
        new_pages += part[src] ? 1 : 0;
    }
    if (static_cast<int>(free_pages_.size()) < new_pages) return false;
    page_shares_.init(total_pages_);
    // Pending async table uploads of this pool must land before the synchronous copies below.
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u);
    auto copy = [this](void* dst, const void* src_ptr, size_t bytes) {
        return cudaMemcpyAsync(dst, src_ptr, bytes, cudaMemcpyDeviceToDevice, stream_) == cudaSuccess;
    };
    for (int src = 0; src < kNumKvSources; ++src) {
        const auto& stbl = host_page_tables_[src_slot][src];
        auto& dtbl = host_page_tables_[dst_slot][src];
        dtbl.assign(stbl.begin(), stbl.begin() + full[src]);
        for (int32_t pg : dtbl) page_shares_.add(pg);
        if (part[src]) {
            const int32_t s_pg = stbl[static_cast<size_t>(full[src])];
            const int32_t d_pg = free_pages_.back();
            free_pages_.pop_back();
            dtbl.push_back(d_pg); // owned by dst from here on (reset releases it)
            if (!kv_layout::kv_copy_page(d_comp_kv_pool_, d_comp_kv_fp4_pool_, d_idx_k_pool_,
                                         d_idx_k_packed_pool_, d_pg, s_pg, copy)) {
                return false; // caller resets dst, which releases every page taken so far
            }
        }
        const int n = static_cast<int>(dtbl.size());
        const size_t row_off = static_cast<size_t>(dst_slot * kNumKvSources + src) * max_pages_per_slot_;
        if (h_page_tables_ != nullptr && n > 0) {
            std::memcpy(h_page_tables_ + row_off, dtbl.data(), static_cast<size_t>(n) * sizeof(int32_t));
        }
        if (n > 0 &&
            cudaMemcpy(d_page_tables_ + row_off, dtbl.data(), static_cast<size_t>(n) * sizeof(int32_t),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        slot_comp_len_[dst_slot][src] = comp_lens[src];
    }
    slot_seq_len_[dst_slot] = len;
    return cudaStreamSynchronize(stream_) == cudaSuccess;
}

bool Ds41KvPool::arm_resume_redirect(int slot_id, int replay_start, int keep_len) {
    if (slot_id < 0 || slot_id >= max_slots_) return false;
    if (rr_.size() != static_cast<size_t>(max_slots_)) rr_.resize(static_cast<size_t>(max_slots_));
    disarm_resume_redirect(slot_id);
    if (replay_start <= 0 || keep_len <= replay_start ||
        (replay_start % (2 * kKvPageTokens)) != 0 || (keep_len % (2 * kKvPageTokens)) != 0) {
        return false;
    }
    auto& r = rr_[static_cast<size_t>(slot_id)];
    std::array<int, kNumKvSources> pi0{}, pi1{};
    int need_cap = 0;
    for (int src = 0; src < kNumKvSources; ++src) {
        const int ratio = kKvCompressRatios[src];
        pi0[src] = (replay_start / ratio) / kKvPageTokens;
        pi1[src] = (keep_len / ratio) / kKvPageTokens;
        const auto& tbl = host_page_tables_[slot_id][src];
        if (pi1[src] > static_cast<int>(tbl.size()) || pi1[src] > max_pages_per_slot_ ||
            slot_comp_len_[slot_id][src] < keep_len / ratio) {
            return false;
        }
        for (int i = pi0[src]; i < pi1[src]; ++i) {
            if (tbl[static_cast<size_t>(i)] < 0) return false;
        }
        need_cap = std::max(need_cap, pi1[src] - pi0[src]);
    }
    // Buffers are kept per slot and only grow (never freed while serving: no cudaFree mid-forward).
    if (r.cap_per_src < need_cap) {
        if (r.d_ids != nullptr) {
            if (cudaFree(r.d_ids) != cudaSuccess) return false;
            r.d_ids = nullptr;
            r.cap_per_src = 0;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&r.d_ids),
                       static_cast<size_t>(kNumKvSources) * 2u * static_cast<size_t>(need_cap) * sizeof(int32_t)) !=
            cudaSuccess) {
            r.d_ids = nullptr;
            return false;
        }
        r.cap_per_src = need_cap;
    }
    const size_t per_src = 2u * static_cast<size_t>(r.cap_per_src);
    std::vector<int32_t> h(static_cast<size_t>(kNumKvSources) * per_src, -1); // sentinel half stays -1
    for (int src = 0; src < kNumKvSources; ++src) {
        const auto& tbl = host_page_tables_[slot_id][src];
        int32_t* orig = h.data() + static_cast<size_t>(src) * per_src;
        for (int i = pi0[src]; i < pi1[src]; ++i) orig[i - pi0[src]] = tbl[static_cast<size_t>(i)];
    }
    // Synchronous: arming happens at admission, never inside a forward.
    if (cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(r.d_ids, h.data(), h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    r.start = replay_start;
    r.keep = keep_len;
    r.pi0 = pi0;
    r.pi1 = pi1;
    r.armed = true;
    ++rr_armed_;
    return true;
}

bool Ds41KvPool::apply_resume_redirect(int slot_id, int src_idx, bool suppress, cudaStream_t stream) {
    if (!resume_redirect_armed(slot_id) || src_idx < 0 || src_idx >= kNumKvSources) return true;
    const auto& r = rr_[static_cast<size_t>(slot_id)];
    const int n = r.pi1[src_idx] - r.pi0[src_idx];
    if (n <= 0 || r.d_ids == nullptr) return true;
    const size_t per_src = 2u * static_cast<size_t>(r.cap_per_src);
    // suppress: copy the -1 sentinels (writers skip negative pages); otherwise restore the ids.
    const int32_t* from = r.d_ids + static_cast<size_t>(src_idx) * per_src + (suppress ? r.cap_per_src : 0);
    int32_t* dst = d_page_tables_ +
        static_cast<size_t>(slot_id * kNumKvSources + src_idx) * max_pages_per_slot_ + r.pi0[src_idx];
    return cudaMemcpyAsync(dst, from, static_cast<size_t>(n) * sizeof(int32_t),
                           cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
}

void Ds41KvPool::disarm_resume_redirect(int slot_id) noexcept {
    if (!resume_redirect_armed(slot_id)) return;
    // Host state only: page-table rows are restored after each redirected write on stream_.
    auto& r = rr_[static_cast<size_t>(slot_id)];
    r.start = r.keep = 0;
    r.pi0.fill(0);
    r.pi1.fill(0);
    r.armed = false;
    if (rr_armed_ > 0) --rr_armed_;
}

void Ds41KvPool::disarm_completed_resume_redirects() noexcept {
    if (rr_armed_ <= 0) return;
    for (int sl = 0; sl < max_slots_ && rr_armed_ > 0; ++sl) {
        if (resume_redirect_armed(sl) && slot_seq_len_[static_cast<size_t>(sl)] >= rr_[static_cast<size_t>(sl)].keep) {
            disarm_resume_redirect(sl);
        }
    }
}
