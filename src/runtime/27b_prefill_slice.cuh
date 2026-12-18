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

bool Ds41Tp4Runtime::prefill_slice_supported(int rows) const noexcept {
    // The queued C1 pipeline keeps a draft in flight across forwards; it is off by default.
    return initialized_ && weights_ != nullptr && weights_->world_size() == kWorldSize &&
           cfg_.start_layer == 0 && cfg_.end_layer == kNumLayers && h_c1_ == nullptr && op_prof_ == nullptr &&
           d_h4_b_ != nullptr && rows <= cfg_.max_batch_tokens && env_prefill_mhc_skip_h4b() &&
           ds41::prefill_slice::parking_fits(rows, cfg_.max_batch_tokens);
}

bool Ds41Tp4Runtime::prefill_drain_streams(std::string* err_out) {
    if (aux_stream_used_ && s_aux_ != nullptr) {
        cudaEventRecord(ev_aux_idle_, s_aux_);
        cudaStreamWaitEvent(stream_, ev_aux_idle_, 0);
        aux_stream_used_ = false;
    }
    for (cudaStream_t s : {stream_, comm_stream_, s_aux_, s_mhc_}) {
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
        // Both halves of a ping-pong chunk round up separately: at most one extra row. Decode batches
        // resolve pages into d_topk_phys_, never here (that path needs more than 128 rows).
        const size_t rows = std::min(static_cast<size_t>(cqsp64_topk_phys_cap_), (m + 3u) / 4u + 1u);
        live.push_back({d_cqsp64_topk_phys_, rows * kIndexTopK * sizeof(int32_t), d_cqsp64_topk_phys_, 0u});
    }
    if (inline_win_p0_ < 0) {
        live.push_back({d_batch_win_prev_, m * kSwaWindow * sizeof(int32_t), d_batch_win_prev_, kSwaWindow * sizeof(int32_t)});
    }
}

// Test only: whatever the chunk reads after a resume must have been parked. Self-resetting counters
// keep their idle value and are left alone; integer work lists become zero, never a wild index.
void Ds41Tp4Runtime::poison_prefill_dead_scratch(int M) noexcept {
    const size_t m = static_cast<size_t>(M), h = kHiddenSize;
    const size_t hl = static_cast<size_t>(kNumHeads / kWorldSize) * kHeadDim;
    auto junk = [&](void* p, size_t bytes) { if (p) (void)cudaMemsetAsync(p, 0x7F, bytes, stream_); };
    auto zero = [&](void* p, size_t bytes) { if (p) (void)cudaMemsetAsync(p, 0, bytes, stream_); };
    junk(d_h4_a_, m * kHcMult * h * 2u);
    junk(d_h4_b_, static_cast<size_t>(ds41::prefill_slice::kReservedRows) * kHcMult * h * 2u);
    junk(d_pre_mix_a_, m * kHcMult * 4u);
    junk(d_pre_mix_b_, m * kHcMult * 4u);
    junk(d_hc_mixes_, m * 24u * 4u);
    junk(d_hc_post_, m * kHcMult * 4u);
    junk(d_hc_comb_, m * 16u * 4u);
    junk(d_mhc_rsqrt_, m * 4u);
    junk(d_mhc_rsqrt_b_, m * 4u);
    junk(d_x_norm_, m * h * 2u);
    junk(d_sub_out_, m * h * 4u);
    junk(d_sub_out_bf16_, m / 4u * h * 2u);
    junk(d_sub_out_band_bf16_, m / 4u * h * 2u);
    junk(d_act_fp8_, m * 8192u);
    junk(d_act_scale_, m * 256u);
    junk(d_qr_, m * kQLoraRank * 2u);
    junk(d_q_local_, m * hl * 2u);
    junk(d_kv_win_cur_, m * kHeadDim * 2u);
    junk(d_o_local_, m * hl * 2u);
    junk(d_comp_ckv_, m * kHeadDim * 4u);
    junk(d_comp_cscore_, m * kHeadDim * 4u);
    junk(d_comp_latent_, m * kHeadDim * 2u);
    junk(d_iq_, m * kIndexHeads * kIndexHeadDim * 2u);
    junk(d_iw_, m * kIndexHeads * 4u);
    junk(d_router_raw_, m * kNumRoutedExperts * 4u);
    junk(d_router_rw_, m * kTopK * 4u);
    junk(d_pair_rw_, m * kTopK * 4u);
    junk(d_shared_out_, m * h * 4u);
    junk(d_hc_fn_hilo_scratch_, d_hc_fn_hilo_scratch_ ? size_t(24) * kHcMult * h * 2u : 0u);
    junk(d_glp_oproj_scale_, m * 4u);
    zero(d_comp_topk_, m * kIndexTopK * 4u);
    zero(d_comp_topk_n_, m * 4u);
    zero(d_router_eids_, m * kTopK * 4u);
    zero(d_slot_ids_, m * 4u);
    zero(d_token_ids_, m * 4u);
    zero(d_positions_, m * 4u);
}

bool Ds41Tp4Runtime::prefill_slice_point(
    int layer, int M, const std::vector<PrefillLiveRegion>& live, std::string* err_out
) {
    namespace ps = ds41::prefill_slice;
    if (!prefill_drain_streams(err_out)) return false;
    const auto t_drained = std::chrono::steady_clock::now();

    const bool verify = (prefill_slice_test_ & ps::kTestChecksum) != 0;
    const bool poison = (prefill_slice_test_ & ps::kTestPoison) != 0;
    uint8_t* const park = reinterpret_cast<uint8_t*>(d_h4_b_) + static_cast<size_t>(ps::kReservedRows) * ps::kH4RowBytes;
    const size_t cap = static_cast<size_t>(cfg_.max_batch_tokens - ps::kReservedRows) * ps::kH4RowBytes;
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
        (void)cudaMemsetAsync(d_slice_sum_, 0, sizeof(*d_slice_sum_), stream_);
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
    // The copies must be complete before decode launches on the aux and side streams.
    if (!copy_overlap(true) || !check_cuda(cudaStreamSynchronize(stream_), "sync prefill slice", err_out)) return false;

    // Members that other work overwrites and the remaining encoder layers read.
    const int   s_inline_p0    = inline_win_p0_;
    const bool  s_vis_active   = vis_chunk_active_;
    const int   s_topk_src     = topk_phys_resolved_src_;
    const int   s_cq_src       = cqsp64_phys_resolved_src_;
    const int   s_cq_rows      = cqsp64_phys_resolved_m_sp_;
    const auto* s_p15k_ptr     = p15k_phys_topk_ptr_;
    const int   s_p15k_rows    = p15k_phys_topk_rows_;
    const int   s_p15k_src     = p15k_phys_resolved_src_;
    const auto  s_diag         = last_prefill_diag_;
    const size_t s_l2_pin      = l2_persist_cur_bytes_;
    const bool  s_snapshot     = kv_pool_.has_any_spec_snapshot();
    const bool  s_fork         = kv_pool_.has_active_fork();
    // Numerical quarantine: decode points the router's fault reports at its own rows. The words that
    // mark a slot are sticky and stay. Decode batches never write row_slot.
    const auto* const sink = h_fault_sink_;
    const int32_t  s_sink_mode  = sink ? sink->mode : 0;
    const int32_t  s_sink_slot  = sink ? sink->slot : 0;
    const int32_t  s_sink_rows  = sink ? sink->rows : 0;
    const uint64_t s_sink_slots = sink ? sink->slots : 0u;
    inline_win_p0_    = -1;
    vis_chunk_active_ = false;
    reset_w2_l2_pin_limit();

    prefill_parked_ = true;
    const double park_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_drained).count();
    const bool go = prefill_slice_yield_(layer);
    const auto t_resumed = std::chrono::steady_clock::now();
    prefill_parked_ = false;

    inline_win_p0_             = s_inline_p0;
    vis_chunk_active_          = s_vis_active;
    topk_phys_resolved_src_    = s_topk_src;
    cqsp64_phys_resolved_src_  = s_cq_src;
    cqsp64_phys_resolved_m_sp_ = s_cq_rows;
    p15k_phys_topk_ptr_        = s_p15k_ptr;
    p15k_phys_topk_rows_       = s_p15k_rows;
    p15k_phys_resolved_src_    = s_p15k_src;
    last_prefill_diag_         = s_diag;
    if (!go) {
        if (err_out) *err_out = "prefill chunk abandoned while suspended";
        return false;
    }
    // Same preamble as a fresh forward_tokens(): commit the window rows that the last decode step
    // deferred before this chunk reuses the taps and scratch they are read from.
    if (has_pending_dspark_seed() && !flush_pending_dspark_seed(err_out)) return false;
    if (hfd_upd_pending_ && ev_hfd_upd_done_ != nullptr) {
        (void)cudaStreamWaitEvent(stream_, ev_hfd_upd_done_, 0);
        hfd_upd_pending_ = false;
    }
    if (!prefill_drain_streams(err_out)) return false;
    // The KV source writer chooses its wire format from these two flags.
    if (kv_pool_.has_any_spec_snapshot() != s_snapshot || kv_pool_.has_active_fork() != s_fork) {
        if (err_out) *err_out = "speculative KV state changed across a prefill slice";
        return false;
    }
    if (h_fault_sink_ != nullptr) { // all streams are drained
        h_fault_sink_->mode  = s_sink_mode;
        h_fault_sink_->slot  = s_sink_slot;
        h_fault_sink_->rows  = s_sink_rows;
        h_fault_sink_->slots = s_sink_slots;
    }
    if (poison) poison_prefill_dead_scratch(M);
    if (!copy_overlap(false)) return false;
    if (verify) {
        if (!checksum(after)) return false;
        if (before != after) {
            if (err_out) *err_out = "live prefill state changed while suspended";
            return false;
        }
    }
    if (s_l2_pin > 0u) ensure_w2_l2_pin_limit(s_l2_pin); // cache hint only
    prefill_park_ms_ = park_ms +
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_resumed).count();
    return check_cuda(cudaGetLastError(), "prefill_slice_point", err_out);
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
