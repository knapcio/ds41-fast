// src/runtime/23_cqsp_comm.cuh — CQSP-64 weight staging and TP4/SP collective dispatch helpers
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/23_cqsp_comm.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
void Ds41Tp4Runtime::release_enc_cqsp64_weights() noexcept {
    for (void* p : enc_cqsp64_owned_allocs_) {
        if (p) cudaFree(p);
    }
    enc_cqsp64_owned_allocs_.clear();
    for (auto& lw : enc_cqsp64_layers_) {
        lw = EncCqsp64LayerWeights{};
    }
    enc_cqsp64_enabled_ = false;
    enc_cqsp64_needs_lazy_gather_ = false;
    enc_cqsp64_num_sharded_ = 0;
    dec_cqsp64_enabled_ = false;
    dec_cqsp64_needs_lazy_gather_ = false;
    dec_cqsp64_num_sharded_ = 0;
}

static uint64_t read_host_mem_available_mib_cqsp64() noexcept {
    return ds41::z2b::read_mem_available_mib();
}

// The scan, startup agreement and staging pass must enumerate the same shards.
static bool cqsp64_shard_eligible(const LayerWeights& lw) noexcept {
    return lw.bound && lw.attn_sharded_in_pack && lw.wq_b.valid() && lw.wo_a.valid() &&
           lw.wo_b.valid() && lw.attn_sink.valid() &&
           prefill_cqsp64::is_quarter_attn_shard({lw.wq_b.rows, lw.wq_b.cols, lw.wo_a.rows, lw.wo_a.cols,
                                                  lw.wo_b.cols, lw.attn_sink.rows});
}

bool Ds41Tp4Runtime::init_enc_cqsp64_weights(std::string* /*err_out*/) {
    release_enc_cqsp64_weights();
    const bool is_tp2 = (weights_ != nullptr && tp_policy_.nvme_offload);
    auto explicit_on = [](const char* name) noexcept -> bool {
        const char* v = std::getenv(name);
        return v && (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
                     std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0);
    };
    // Two ranks run it in the encoder as well. It uses the same two-term sum over the ranks (RNE_BF16(p0 + p1) over
    // 2 x 4096 columns) as the ordinary attention path, and both gave the same text on two nodes. Two ranks never match
    // the bits of four: those add four terms. The decoder tail of two ranks runs it on request only.
    const bool enc_want = env_enc_cqsp64();
    const bool dec_want = is_tp2 ? explicit_on("DS41_DEC_CQSP64") : ds41::prefill_cqsp64::env_dec_cqsp64_enabled();
    if (!sp_world_ok() || (!enc_want && !dec_want)) {
        return false;
    }
    // Three ranks run it from unsharded packs only: the gather of pre-sharded weights below needs four equal
    // shards. Rank 2 of three would pass cqsp64_shard_eligible() alone, and the startup agreement would fail.

    auto scan_range = [&](int l_begin, int l_end, int& out_sharded, int& out_unsharded) {
        out_sharded = 0;
        out_unsharded = 0;
        for (int L = l_begin; L < l_end; ++L) {
            const LayerWeights& lw = weights_->layer(L);
            if (!lw.bound) continue;
            if (!lw.wq_b.valid() || !lw.wo_a.valid() || !lw.wo_b.valid() || !lw.attn_sink.valid()) continue;
            if (lw.wo_b.cols != ds41::prefill_cqsp64::kCqsp64OMidAllDim) continue;
            if (!lw.attn_sharded_in_pack) {
                if (lw.wq_b.rows == ds41::prefill_cqsp64::kCqsp64OFlatAllDim &&
                    lw.wq_b.cols == kQLoraRank &&
                    lw.wo_a.rows == ds41::prefill_cqsp64::kCqsp64OMidAllDim &&
                    lw.wo_a.cols == 4096 &&
                    lw.attn_sink.rows == kNumHeads) {
                    auto& dst = enc_cqsp64_layers_[static_cast<size_t>(L)];
                    dst.wq_b      = lw.wq_b;
                    dst.wo_a      = lw.wo_a;
                    dst.attn_sink = lw.attn_sink;
                    dst.ready     = true;
                    ++out_unsharded;
                }
            } else if (tp_policy_.cqsp64_gather && cqsp64_shard_eligible(lw)) {
                ++out_sharded;
            }
        }
    };

    int num_sharded = 0, num_unsharded_ready = 0;
    if (enc_want) {
        scan_range(0, kNumEncoderLayers, num_sharded, num_unsharded_ready);
    }
    int num_dec_sharded = 0, num_dec_unsharded_ready = 0;
    if (dec_want) {
        scan_range(ds41::prefill_cqsp64::kDecCqsp64StartLayer,
                   ds41::prefill_cqsp64::kDecCqsp64EndLayer,
                   num_dec_sharded, num_dec_unsharded_ready);
    }

    // Never issue a 4-rank collective inside init() (ranks may init sequentially in unit tests).
    // Unsharded packs (standard rank*.ds41) are immediately ready at 0 B extra RAM;
    // pre-sharded packs wait for coordinated startup or the first lockstep SP call.
    enc_cqsp64_num_sharded_ = num_sharded;
    enc_cqsp64_needs_lazy_gather_ = (num_sharded > 0) && static_cast<bool>(comm_.allgather_bytes);
    enc_cqsp64_enabled_ = (num_unsharded_ready > 0);
    dec_cqsp64_num_sharded_ = num_dec_sharded;
    dec_cqsp64_needs_lazy_gather_ = (num_dec_sharded > 0) && static_cast<bool>(comm_.allgather_bytes);
    dec_cqsp64_enabled_ = (num_dec_unsharded_ready > 0);
    return enc_cqsp64_enabled_ || enc_cqsp64_needs_lazy_gather_ ||
           dec_cqsp64_enabled_ || dec_cqsp64_needs_lazy_gather_;
}

// Stage the whole range locally before entering its first weight collective.
// A rank-local OOM must never strand peers in the middle of an AllGather.
// Publish views only after every rank has completed the same ordered batch.
template<class Layers, class Vote, class Gather, class OnSyncLost>
static bool gather_cqsp64_range(
    const Ds41ModelWeights& weights, int begin, int end, Layers& layers,
    std::vector<void*>& owned, cudaStream_t stream, const Tp4CommHooks& comm, Vote vote, Gather gather,
    std::string* err_out, OnSyncLost&& on_sync_lost, bool* fatal_out = nullptr
) {
    if (fatal_out) *fatal_out = false;
    struct Shard {
        void* full = nullptr;
        uint8_t* local = nullptr;
        size_t bytes = 0;
    };
    std::array<Shard, 5 * kNumEncoderLayers> batch{};
    static_assert(prefill_cqsp64::kDecCqsp64NumLayers <= kNumEncoderLayers);
    size_t count = 0;
    auto rollback = [&](bool sync_ok) noexcept {
        if (!sync_ok) {
            // Unresolved GPU synchronization: publish quarantine immediately via non-throwing hook
            // BEFORE any diagnostic string construction rather than calling cudaFree!
            on_sync_lost();
            return;
        }
        for (size_t i = 0; i < count; ++i) cudaFree(batch[i].full);
    };
    cudaError_t status = cudaSuccess;
    try {
        owned.reserve(owned.size() + 5u * (end - begin));
    } catch (const std::bad_alloc&) {
        status = cudaErrorMemoryAllocation;
    }
    auto stage = [&](const void* src, size_t bytes) {
        if (status != cudaSuccess) return;
        auto& shard = batch[count];
        status = cudaMalloc(&shard.full, bytes * kWorldSize);
        if (status != cudaSuccess) return;
        ++count;
        shard.bytes = bytes;
        shard.local = static_cast<uint8_t*>(shard.full) + weights.rank() * bytes;
        status = cudaMemcpyAsync(shard.local, src, bytes, cudaMemcpyDeviceToDevice, stream);
    };
    for (int l = begin; l < end; ++l) {
        const auto& lw = weights.layer(l);
        if (!cqsp64_shard_eligible(lw)) continue;
        for (const auto* w : {&lw.wq_b, &lw.wo_a}) {
            stage(w->weight, size_t(w->rows) * w->cols);
            stage(w->scale, size_t(w->rows / 32) * (w->cols / 32));
        }
        stage(lw.attn_sink.data, size_t(lw.attn_sink.rows) *
              (lw.attn_sink.dtype == pack::DTYPE_F32 ? 4u : 2u));
    }
    const bool oom = status == cudaErrorMemoryAllocation;
    if (oom) (void)cudaGetLastError();
    const auto sync = cudaStreamSynchronize(stream);
    const bool stage_sync_ok = (sync == cudaSuccess);
    if (!stage_sync_ok) on_sync_lost();
    bool stage_all_ok = false;
    const bool stage_vote_ok = vote((status == cudaSuccess || oom) && stage_sync_ok, &stage_all_ok);
    if (!stage_vote_ok || !stage_all_ok) {
        rollback(stage_sync_ok);
        if (fatal_out) *fatal_out = true;
        if (err_out) *err_out = "CQSP-64 local staging failed";
        return false;
    }
    // Separate collective transport failure (terminal!) from genuine coordinated OOM (optional fallback).
    bool oom_all_ok = false;
    const bool oom_vote_ok = vote(!oom, &oom_all_ok);
    if (!oom_vote_ok) {
        rollback(true);
        if (fatal_out) *fatal_out = true;
        if (err_out) *err_out = "CQSP-64 OOM agreement transport failed";
        return false;
    }
    if (!oom_all_ok) {
        rollback(true);
        return false; // Coordinated optional OOM fallback: retain all existing unsharded views.
    }
    // Run every shard gather allocation-free (no err_out construction inside gather callback!) so
    // any intermediate gather/sync failure ALWAYS fences, rolls back/quarantines, and sets fatal_out
    // BEFORE diagnostic string allocation!
    for (size_t i = 0; i < count; ++i) {
        const auto& shard = batch[i];
        if (!gather(shard.local, shard.full, shard.bytes)) {
            const bool post_fail_sync_ok = (cudaStreamSynchronize(stream) == cudaSuccess);
            rollback(post_fail_sync_ok);
            if (fatal_out) *fatal_out = true;
            if (err_out) *err_out = "CQSP-64 TP4 SP allgather_bytes failed";
            return false;
        }
    }
    const bool synced = cudaStreamSynchronize(stream) == cudaSuccess;
    if (!synced) on_sync_lost();
    const bool healthy = !comm.check_fault || comm.check_fault();
    bool gather_all_ok = false;
    const bool gather_vote_ok = vote(synced && healthy, &gather_all_ok);
    if (!gather_vote_ok || !gather_all_ok) {
        rollback(synced);
        if (fatal_out) *fatal_out = true;
        if (err_out) *err_out = "CQSP-64 gather synchronization or transport failed";
        return false;
    }
    size_t i = 0;
    for (int l = begin; l < end; ++l) {
        const auto& lw = weights.layer(l);
        if (!cqsp64_shard_eligible(lw)) continue;
        auto& dst = layers[static_cast<size_t>(l)];
        dst.wq_b = {static_cast<const uint8_t*>(batch[i].full),
                    static_cast<const uint8_t*>(batch[i + 1].full),
                    prefill_cqsp64::kCqsp64OFlatAllDim, kQLoraRank};
        dst.wo_a = {static_cast<const uint8_t*>(batch[i + 2].full),
                    static_cast<const uint8_t*>(batch[i + 3].full),
                    prefill_cqsp64::kCqsp64OMidAllDim, 4096};
        dst.attn_sink = {batch[i + 4].full, lw.attn_sink.dtype, kNumHeads, 1};
        dst.ready = true;
        i += 5;
    }
    for (i = 0; i < count; ++i) owned.push_back(batch[i].full);
    return true;
}

bool Ds41Tp4Runtime::ensure_enc_cqsp64_sharded_gathered(std::string* err_out, bool* fatal_out) {
    if (fatal_out) *fatal_out = false;
    if (!enc_cqsp64_needs_lazy_gather_) return enc_cqsp64_enabled_;
    enc_cqsp64_needs_lazy_gather_ = false;
    if (!weights_ || !tp_policy_.cqsp64_gather || !env_enc_cqsp64() ||
        !static_cast<bool>(comm_.allgather_bytes) || enc_cqsp64_num_sharded_ <= 0) {
        return enc_cqsp64_enabled_;
    }

    bool ram_transport_ok = true;
    const uint64_t avail_mib = cluster_min_host_mem_available_mib(&ram_transport_ok);
    if (!ram_transport_ok) {
        if (fatal_out) *fatal_out = true;
        if (err_out) *err_out = "CQSP-64 encoder RAM budget collective failed";
        return enc_cqsp64_enabled_;
    }
    const auto budget = ds41::prefill_cqsp64::compute_enc_cqsp64_budget(
        enc_cqsp64_num_sharded_, avail_mib, min_free_ram_mib_);
    if (!budget.fits_ram_floor) {
        return enc_cqsp64_enabled_; // Fail-closed fallback: honor configured RAM floor!
    }
    bool fatal = false;
    if (gather_cqsp64_range(
            *weights_, 0, kNumEncoderLayers,
            enc_cqsp64_layers_, enc_cqsp64_owned_allocs_, stream_, comm_,
            [&](bool ok, bool* all_ok) noexcept { return vote_all_ranks(ok, all_ok); },
            [&](const void* local, void* full, size_t bytes) noexcept {
                return run_sp_allgather_bytes(local, full, bytes, stream_, nullptr);
            }, err_out,
            [&]() noexcept { mark_teardown_quarantined(); },
            &fatal)) {
        enc_cqsp64_enabled_ = true;
    }
    if (fatal_out) *fatal_out = fatal;
    return enc_cqsp64_enabled_;
}

bool Ds41Tp4Runtime::ensure_dec_cqsp64_sharded_gathered(std::string* err_out, bool* fatal_out) {
    if (fatal_out) *fatal_out = false;
    if (!dec_cqsp64_needs_lazy_gather_) return dec_cqsp64_enabled_;
    dec_cqsp64_needs_lazy_gather_ = false;
    if (!weights_ || !tp_policy_.cqsp64_gather || !ds41::prefill_cqsp64::env_dec_cqsp64_enabled() ||
        !static_cast<bool>(comm_.allgather_bytes) || dec_cqsp64_num_sharded_ <= 0) {
        return dec_cqsp64_enabled_;
    }

    bool ram_transport_ok = true;
    const uint64_t avail_mib = cluster_min_host_mem_available_mib(&ram_transport_ok);
    if (!ram_transport_ok) {
        if (fatal_out) *fatal_out = true;
        if (err_out) *err_out = "CQSP-64 decoder RAM budget collective failed";
        return dec_cqsp64_enabled_;
    }
    const auto budget = ds41::prefill_cqsp64::compute_dec_cqsp64_budget(
        dec_cqsp64_num_sharded_, avail_mib, min_free_ram_mib_);
    if (!budget.fits_ram_floor) {
        return dec_cqsp64_enabled_; // Fail-closed fallback: honor configured RAM floor without touching L0..L19!
    }
    bool fatal = false;
    if (gather_cqsp64_range(
            *weights_, prefill_cqsp64::kDecCqsp64StartLayer, prefill_cqsp64::kDecCqsp64EndLayer,
            enc_cqsp64_layers_, enc_cqsp64_owned_allocs_, stream_, comm_,
            [&](bool ok, bool* all_ok) noexcept { return vote_all_ranks(ok, all_ok); },
            [&](const void* local, void* full, size_t bytes) noexcept {
                return run_sp_allgather_bytes(local, full, bytes, stream_, nullptr);
            }, err_out,
            [&]() noexcept { mark_teardown_quarantined(); },
            &fatal)) {
        dec_cqsp64_enabled_ = true;
    }
    if (fatal_out) *fatal_out = fatal;
    return dec_cqsp64_enabled_;
}

DecodeGraphCacheStats Ds41Tp4Runtime::decode_graph_stats() const noexcept {
    return decode_graphs_.stats();
}

bool Ds41Tp4Runtime::run_allreduce_f32(
    float* d_buf, size_t num_elems, std::string* err_out, bool bf16_ag_exact, comm::RingArSite site
) {
    const int W = weights_->world_size();
    if (W <= 1 || num_elems == 0) return true; // Exact no-op when world_size == 1!

    const uint32_t seq = comm_seq_++;
    const auto& bf16ag = (site == comm::RingArSite::Attention && comm_.allreduce_f32_bf16ag_attn)
        ? comm_.allreduce_f32_bf16ag_attn : comm_.allreduce_f32_bf16ag;
    if (bf16_ag_exact && bf16ag) {
        if (!bf16ag(d_buf, num_elems, stream_, seq)) {
            if (err_out) *err_out = "TP4 AllReduce (FP32-RS/BF16-AG) callback failed";
            return false;
        }
        return true;
    }
    if (comm_.allreduce_f32) {
        if (!comm_.allreduce_f32(d_buf, num_elems, stream_, seq)) {
            if (err_out) *err_out = "TP4 AllReduce callback failed";
            return false;
        }
        return true;
    }

    if (err_out) *err_out = "TP4 world_size > 1 requires comm_.allreduce_f32 (use make_roce_comm_hooks for DualRailRoceLink)";
    return false;
}

// Sequence-parallel byte exchanges on a single rank. In place they are the identity (the layer 20 checkpoint resume
// gathers that way). With a separate output they would leave it unwritten, so they fail instead of reporting success.
static bool sp_single_rank_exchange(const void* d_in, const void* d_out, const char* what, std::string* err_out) {
    if (d_in == d_out) return true;
    if (err_out) *err_out = std::string(what) + " with a separate output is not supported at world_size 1";
    return false;
}

bool Ds41Tp4Runtime::run_sp_reducescatter_f32_to_bf16(
    const float* d_in,
    __nv_bfloat16* d_out_bf16,
    size_t total_elems,
    cudaStream_t stream,
    std::string* err_out,
    const std::function<bool(size_t)>& on_summed
) {
    if (total_elems == 0u) return true;
    if (weights_->world_size() <= 1) { // converts FP32 to BF16, so it is never the identity
        if (err_out) *err_out = "SP ReduceScatter is not supported at world_size 1";
        return false;
    }
    if (!comm_.reducescatter_f32_to_bf16) {
        if (err_out) *err_out = "SP ReduceScatter requires comm_.reducescatter_f32_to_bf16";
        return false;
    }
    if (!check_cuda(cudaPeekAtLastError(), "pre-reducescatter pending CUDA error", err_out)) {
        return false;
    }
    const auto t0 = op_prof_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const uint32_t seq = comm_seq_++;
    auto* const out = reinterpret_cast<uint16_t*>(d_out_bf16);
    const bool behind = on_summed && comm_.reducescatter_f32_to_bf16_behind;
    if (behind ? !comm_.reducescatter_f32_to_bf16_behind(d_in, out, total_elems, stream, on_summed)
               : !comm_.reducescatter_f32_to_bf16(d_in, out, total_elems, stream, seq)) {
        if (err_out) *err_out = "TP4 SP reducescatter_f32_to_bf16 callback failed";
        return false;
    }
    if (op_prof_) {
        op_prof_->sp_rs_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

// Sums the experts of a chunk of M rows over the ranks and leaves the block of this rank in BF16. The rows behind M up
// to sp_pad(M) are cleared first, so d_moe_out has to have them.
bool Ds41Tp4Runtime::run_sp_block_moe_reducescatter(float* d_moe_out, __nv_bfloat16* d_out_bf16, int M, std::string* err_out) {
    const int pad = sp_pad(M) - M;
    if (pad > 0 && !check_cuda(cudaMemsetAsync(d_moe_out + static_cast<size_t>(M) * kHiddenSize, 0,
                                               static_cast<size_t>(pad) * kHiddenSize * sizeof(float), stream_),
                               "SP experts pad memset", err_out)) {
        return false;
    }
    return run_sp_reducescatter_f32_to_bf16(
        d_moe_out, d_out_bf16, static_cast<size_t>(sp_pad(M)) * kHiddenSize, stream_, err_out, sp_moe_rs_on_summed_);
}

bool Ds41Tp4Runtime::run_sp_allgather_bytes(
    const void* d_in_quarter,
    void* d_out_full,
    size_t quarter_bytes,
    cudaStream_t stream,
    std::string* err_out,
    const std::function<bool()>& on_wire
) {
    if (quarter_bytes == 0u) return true;
    if (weights_->world_size() <= 1) return sp_single_rank_exchange(d_in_quarter, d_out_full, "SP AllGather", err_out);
    if (!comm_.allgather_bytes) {
        if (err_out) *err_out = "SP AllGather requires comm_.allgather_bytes";
        return false;
    }
    if (!check_cuda(cudaPeekAtLastError(), "pre-allgather pending CUDA error", err_out)) {
        return false;
    }
    const auto t0 = op_prof_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const uint32_t seq = comm_seq_++;
    const bool behind = on_wire && comm_.allgather_bytes_behind;
    if (on_wire && !behind && !on_wire()) return false;
    if (behind ? !comm_.allgather_bytes_behind(d_in_quarter, d_out_full, quarter_bytes, stream, on_wire)
               : !comm_.allgather_bytes(d_in_quarter, d_out_full, quarter_bytes, stream, seq)) {
        if (err_out && err_out->empty()) *err_out = "TP4 SP allgather_bytes callback failed";
        return false;
    }
    if (op_prof_) {
        op_prof_->sp_ag_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

bool Ds41Tp4Runtime::run_sp_swa_boundary_exchange(
    const void* d_in_quarter,
    void* d_out_full,
    size_t quarter_bytes,
    cudaStream_t stream,
    std::string* err_out
) {
    if (!comm_.swa_boundary_exchange) {
        return run_sp_allgather_bytes(d_in_quarter, d_out_full, quarter_bytes, stream, err_out);
    }
    if (!check_cuda(cudaPeekAtLastError(), "pre-SWA-boundary pending CUDA error", err_out)) {
        return false;
    }
    const auto t0 = op_prof_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    ++comm_seq_; // as for the all-gather it stands in for
    if (!comm_.swa_boundary_exchange(d_in_quarter, d_out_full, quarter_bytes, stream)) {
        if (err_out) *err_out = "TP4 SP swa_boundary_exchange callback failed";
        return false;
    }
    if (op_prof_) {
        op_prof_->sp_ag_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

bool Ds41Tp4Runtime::run_sp_alltoall_bytes(
    const void* d_in_4q,
    void* d_out_4q,
    size_t quarter_bytes,
    cudaStream_t stream,
    std::string* err_out
) {
    if (quarter_bytes == 0u) return true;
    if (weights_->world_size() <= 1) return sp_single_rank_exchange(d_in_4q, d_out_4q, "SP All-to-All", err_out);
    if (!comm_.alltoall_bytes) {
        if (err_out) *err_out = "SP All-to-All requires comm_.alltoall_bytes";
        return false;
    }
    if (!check_cuda(cudaPeekAtLastError(), "pre-alltoall pending CUDA error", err_out)) {
        return false;
    }
    const auto t0 = op_prof_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const uint32_t seq = comm_seq_++;
    if (!comm_.alltoall_bytes(d_in_4q, d_out_4q, quarter_bytes, stream, seq)) {
        if (err_out) *err_out = "TP4 SP alltoall_bytes callback failed";
        return false;
    }
    if (op_prof_) {
        op_prof_->sp_rs_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

bool Ds41Tp4Runtime::run_sp_strided_idx_q_a2a(
    const void* d_iq_in,
    const float* d_iw_in,
    void* d_iq_out,
    float* d_iw_out,
    uint8_t* scr_base,
    int m_sp,
    cudaStream_t compute_stream,
    cudaStream_t comm_stream,
    std::string* err_out
) {
    if (m_sp <= 0) return true;
    if (!check_cuda(cudaPeekAtLastError(), "pre-strided-idx-q-a2a pending CUDA error", err_out)) {
        return false;
    }
    const int q_rows = m_sp >> 2;
    const size_t q_a2a_qbytes = static_cast<size_t>(q_rows) * kP15qIdxQRowBytes;
    const bool aliasing = (d_iq_in == d_iq_out) || (d_iw_in == d_iw_out);
    const bool use_fused_direct =
        static_cast<bool>(comm_.alltoall_idx_q) &&
        (!aliasing || q_a2a_qbytes <= comm_.ring_direct_a2a_max_chunk_bytes);
    if (use_fused_direct) {
        if (comm_stream != compute_stream) {
            if (!check_cuda(cudaEventRecord(pp_ev_kv_ready_, compute_stream), "sidx q fused ready", err_out) ||
                !check_cuda(cudaStreamWaitEvent(comm_stream, pp_ev_kv_ready_, 0), "sidx q fused wait", err_out)) {
                return false;
            }
        }
        const auto t0 = op_prof_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const bool ok = comm_.alltoall_idx_q(d_iq_in, d_iw_in, d_iq_out, d_iw_out, m_sp, comm_stream);
        if (op_prof_) {
            op_prof_->sp_rs_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        if (!ok) {
            if (err_out) *err_out = "TP4 SP fused Direct-MR alltoall_idx_q failed";
            return false;
        }
        if (comm_stream != compute_stream) {
            if (!check_cuda(cudaEventRecord(pp_ev_kv_done_, comm_stream), "sidx q fused done", err_out) ||
                !check_cuda(cudaStreamWaitEvent(compute_stream, pp_ev_kv_done_, 0), "sidx q fused stream wait", err_out)) {
                return false;
            }
        }
        return true;
    }
    uint8_t* const q_tx = scr_base;
    uint8_t* const q_rx = q_tx + 4u * q_a2a_qbytes;
    const unsigned int pb = static_cast<unsigned int>(
        std::min<size_t>(96u, (static_cast<size_t>(m_sp) * kP15qIdxQRowU4 + 255u) / 256u));
    rt_p15q_idx_a2a_pack_q_kernel<<<pb, 256, 0, compute_stream>>>(
        static_cast<const ds41::longctx::PackedIndexQuery*>(d_iq_in), d_iw_in, q_tx, m_sp, q_rows);
    if (comm_stream != compute_stream) {
        if (!check_cuda(cudaEventRecord(pp_ev_kv_ready_, compute_stream), "sidx q ready", err_out) ||
            !check_cuda(cudaStreamWaitEvent(comm_stream, pp_ev_kv_ready_, 0), "sidx q wait", err_out)) {
            return false;
        }
    }
    if (!run_sp_alltoall_bytes(q_tx, q_rx, q_a2a_qbytes, comm_stream, err_out)) {
        return false;
    }
    if (comm_stream != compute_stream) {
        if (!check_cuda(cudaEventRecord(pp_ev_kv_done_, comm_stream), "sidx q done", err_out) ||
            !check_cuda(cudaStreamWaitEvent(compute_stream, pp_ev_kv_done_, 0), "sidx q stream wait", err_out)) {
            return false;
        }
    }
    const unsigned int ub = static_cast<unsigned int>(
        std::min<size_t>(96u, (static_cast<size_t>(m_sp) * kP15qIdxQRowU4 + 255u) / 256u));
    rt_p15q_idx_a2a_unpack_q_kernel<<<ub, 256, 0, compute_stream>>>(
        q_rx, static_cast<ds41::longctx::PackedIndexQuery*>(d_iq_out), d_iw_out, m_sp);
    return true;
}

bool Ds41Tp4Runtime::run_sp_strided_idx_topk_a2a(
    const int32_t* d_topk_in,
    const int32_t* d_topk_n_in,
    int32_t* d_topk_out,
    int32_t* d_topk_n_out,
    uint8_t* scr_base,
    int m_sp,
    cudaStream_t compute_stream,
    cudaStream_t comm_stream,
    std::string* err_out
) {
    if (m_sp <= 0) return true;
    if (!check_cuda(cudaPeekAtLastError(), "pre-strided-idx-topk-a2a pending CUDA error", err_out)) {
        return false;
    }
    const int q_rows = m_sp >> 2;
    const size_t tk_a2a_qbytes = static_cast<size_t>(q_rows) * kP15qIdxTopkRowBytes;
    const bool aliasing = (d_topk_in == d_topk_out) || (d_topk_n_in == d_topk_n_out);
    const bool use_fused_direct =
        static_cast<bool>(comm_.alltoall_idx_topk) &&
        (!aliasing || tk_a2a_qbytes <= comm_.ring_direct_a2a_max_chunk_bytes);
    if (use_fused_direct) {
        if (comm_stream != compute_stream) {
            if (!check_cuda(cudaEventRecord(pp_ev_kv_ready_, compute_stream), "sidx tk fused ready", err_out) ||
                !check_cuda(cudaStreamWaitEvent(comm_stream, pp_ev_kv_ready_, 0), "sidx tk fused wait", err_out)) {
                return false;
            }
        }
        const auto t0 = op_prof_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const bool ok = comm_.alltoall_idx_topk(d_topk_in, d_topk_n_in, d_topk_out, d_topk_n_out, m_sp, comm_stream);
        if (op_prof_) {
            op_prof_->sp_rs_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        if (!ok) {
            if (err_out) *err_out = "TP4 SP fused Direct-MR alltoall_idx_topk failed";
            return false;
        }
        if (comm_stream != compute_stream) {
            if (!check_cuda(cudaEventRecord(pp_ev_kv_done_, comm_stream), "sidx tk fused done", err_out) ||
                !check_cuda(cudaStreamWaitEvent(compute_stream, pp_ev_kv_done_, 0), "sidx tk fused stream wait", err_out)) {
                return false;
            }
        }
        return true;
    }
    uint8_t* const tk_tx_a = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<uintptr_t>(scr_base) + 15u) & ~static_cast<uintptr_t>(15u));
    uint8_t* const tk_rx_a = tk_tx_a + 4u * tk_a2a_qbytes;
    const unsigned int pb = static_cast<unsigned int>(
        std::min<size_t>(96u, (static_cast<size_t>(m_sp) * kP15qIdxTopkRowU4 + 255u) / 256u));
    rt_p15q_idx_a2a_pack_topk_kernel<<<pb, 256, 0, compute_stream>>>(
        d_topk_in, d_topk_n_in, tk_tx_a, m_sp);
    if (comm_stream != compute_stream) {
        if (!check_cuda(cudaEventRecord(pp_ev_kv_ready_, compute_stream), "sidx tk ready", err_out) ||
            !check_cuda(cudaStreamWaitEvent(comm_stream, pp_ev_kv_ready_, 0), "sidx tk wait", err_out)) {
            return false;
        }
    }
    if (!run_sp_alltoall_bytes(tk_tx_a, tk_rx_a, tk_a2a_qbytes, comm_stream, err_out)) {
        return false;
    }
    if (comm_stream != compute_stream) {
        if (!check_cuda(cudaEventRecord(pp_ev_kv_done_, comm_stream), "sidx tk done", err_out) ||
            !check_cuda(cudaStreamWaitEvent(compute_stream, pp_ev_kv_done_, 0), "sidx tk stream wait", err_out)) {
            return false;
        }
    }
    const unsigned int ub = static_cast<unsigned int>(
        std::min<size_t>(96u, (static_cast<size_t>(m_sp) * kP15qIdxTopkRowU4 + 255u) / 256u));
    rt_p15q_idx_a2a_unpack_topk_kernel<<<ub, 256, 0, compute_stream>>>(
        tk_rx_a, d_topk_out, d_topk_n_out, m_sp, q_rows);
    return true;
}

void Ds41Tp4Runtime::launch_prefill_mxf4_full_indexer(
    const void* d_iq_packed,
    const float* d_iw,
    const int32_t* d_slot_ids,
    const int32_t* d_positions,
    int32_t* d_topk,
    int32_t* d_topk_n,
    int32_t* d_cblk,
    int32_t* d_ccnt,
    int m_q,
    int slot_id,
    int max_c_len,
    int max_ctx_tokens,
    int layer_id,
    int src_idx,
    int ratio,
    cudaStream_t stream,
    bool small_class
) {
    if (m_q <= 0) return;
    const auto* iq_pk = static_cast<const ds41::longctx::PackedIndexQuery*>(d_iq_packed);
    auto workspace = [&]() {
        ds41::longctx::LctxDecodeIndexerWorkspace ws{};
        ws.d_ord_scores = d_lctx_ord_scores_; ws.d_hist0 = d_lctx_hist0_;
        ws.d_hist1 = d_lctx_hist1_; ws.d_piv_ord = d_lctx_piv_ord_;
        ws.d_piv_idx = d_lctx_piv_idx_; ws.d_out_cnt = d_lctx_out_cnt_;
        ws.d_piv_cnt = d_lctx_piv_cnt_; ws.max_M = lctx_ws_max_m_;
        ws.max_c_len = lctx_ws_max_c_len_;
        ws.d_blk_max = d_lctx_blk_max_;
        return ws;
    };
    if (layer_id == kCandidateSourceLayer) {
        // The key-only certificates, split merges and strided top-512
        // exchange cannot produce the independent block mask.
        const auto ws = workspace();
        if (iq_pk && slot_id >= 0) {
            ds41::longctx::launch_prefill_indexer_mxf4_chunked_radix(
                iq_pk, d_iw, d_slot_ids, d_positions, kv_pool_.d_page_tables(),
                kv_pool_.d_idx_k_packed_pool(), ws, d_topk, d_topk_n, d_cblk, d_ccnt,
                m_q, max_c_len, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(), stream);
        } else {
            // Different slots must never share a page table. The BF16
            // fallback receives an already quantized/dequantized query.
            for (int i = 0; i < m_q; ++i) {
                auto* top = d_topk + static_cast<size_t>(i) * kIndexTopK;
                auto* blocks = d_cblk + static_cast<size_t>(i) * kCandidateTopKBlocks;
                const float* iw = d_iw + static_cast<size_t>(i) * kIndexHeads;
                if (iq_pk) {
                    ds41::longctx::launch_decode_indexer_mxf4_radix(
                        iq_pk + i, iw, d_slot_ids + i, d_positions + i, kv_pool_.d_page_tables(),
                        kv_pool_.d_idx_k_packed_pool(), ws, top, d_topk_n + i, blocks, d_ccnt + i,
                        1, max_c_len, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(),
                        0, 1, nullptr, nullptr, stream);
                } else {
                    auto run = [&](auto packed) {
                        ds41::longctx::launch_decode_indexer_mq_radix<kIndexTopK, decltype(packed)::value>(
                            d_iq_ + static_cast<size_t>(i) * kIndexHeads * kIndexHeadDim, iw,
                            d_slot_ids + i, d_positions + i, kv_pool_.d_page_tables(), kv_pool_.d_idx_k_pool(),
                            kv_pool_.d_idx_k_packed_pool(), ws, top, d_topk_n + i, blocks, d_ccnt + i,
                            1, max_c_len, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(), stream);
                    };
                    if (kv_pool_.d_idx_k_pool()) run(std::false_type{});
                    else run(std::true_type{});
                }
            }
        }
        return;
    }
    if (small_class && iq_pk != nullptr && slot_id >= 0 && lctx_ws_max_m_ > 0 && max_c_len <= lctx_ws_max_c_len_) {
        // DS41_FORCE_PREFILL_FAST bit 2. All rows belong to one slot. The page cutoffs live in the
        // radix workspace, so the kept certificates of the eight-query path stay valid.
        const auto ws = workspace();
        const bool cert_prune = csa2_cert_layer(layer_id) && env_longctx_cert_prune();
        for_each_lctx_tile(m_q, lctx_ws_max_m_, [&](int m0, int cm, int qgrp) {
            ds41::longctx::launch_decode_indexer_mxf4_radix(
                iq_pk + m0, d_iw + static_cast<size_t>(m0) * kIndexHeads, d_slot_ids + m0, d_positions + m0,
                kv_pool_.d_page_tables(), kv_pool_.d_idx_k_packed_pool(), ws,
                d_topk + static_cast<size_t>(m0) * kIndexTopK, d_topk_n + m0,
                d_cblk ? d_cblk + static_cast<size_t>(m0) * kCandidateTopKBlocks : nullptr,
                d_ccnt ? d_ccnt + m0 : nullptr,
                cm, max_c_len, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(),
                0, 1, nullptr, nullptr, stream, /*allow_shared_slot=*/qgrp > 1, /*graph_safe=*/false,
                qgrp, /*fork_aware=*/false, cert_prune);
        });
        return;
    }
    const int total_pages = (max_c_len + 63) >> 6;
    const int num_super_pages_aligned =
        ((total_pages + ds41::csa2_prune::kSuperPagePages - 1) / ds41::csa2_prune::kSuperPagePages) *
        ds41::csa2_prune::kSuperPagePages;
    const bool use_csa2_prune =
        (slot_id >= 0) &&
        (d_csa2_super_c_ != nullptr) && (d_csa2_r_lo_ != nullptr) && (d_csa2_r_hi_ != nullptr) &&
        ds41::csa2_prune::should_use_prefill_csa2_prune(
            ds41::csa2_prune::env_prefill_csa2_prune_mode(weights_->world_size()),
            max_ctx_tokens, max_c_len, num_super_pages_aligned, csa2_cert_max_pages_,
            ds41::csa2_prune::env_prefill_csa2_prune_min_ctx());
    const bool q8 = ds41::csa2_prune::prefill_indexer_takes_q8(
        prefill_indexer_q8_ && iq_pk != nullptr, m_q, slot_id, src_idx);
    if (use_csa2_prune) {
        ds41::csa2_prune::Csa2PrefillCertWorkspace cws{};
        cws.d_super_c = static_cast<ds41::longctx::PackedIndexPage*>(d_csa2_super_c_);
        cws.d_r_lo    = d_csa2_r_lo_;
        cws.d_r_hi    = d_csa2_r_hi_;
        cws.max_pages = csa2_cert_max_pages_; // per KV source
        // Q8 certifies only the pages written since the last call for this slot and source. Q4 certifies
        // all of them at the start of the workspace and drops what Q8 had kept.
        const cudaError_t st = ds41::csa2_prune::launch_prefill_indexer_mxf4_pruned_tracked(
            iq_pk, d_iw, d_slot_ids, d_positions,
            kv_pool_.d_page_tables(), kv_pool_.d_idx_k_packed_pool(), cws, kv_pool_.csa2_certs(), q8,
            d_topk, d_topk_n, d_cblk, d_ccnt,
            m_q, slot_id, max_c_len, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(), stream);
        if (st != cudaSuccess) ds41_record_cublaslt_fatal(st);
        return;
    }
    if (q8) {
        const cudaError_t st = ds41::longctx::launch_prefill_indexer_mxf4_q8_512t(
            iq_pk, d_iw, d_slot_ids, d_positions,
            kv_pool_.d_page_tables(), kv_pool_.d_idx_k_packed_pool(),
            d_topk, d_topk_n, m_q, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(), stream);
        if (st != cudaSuccess) ds41_record_cublaslt_fatal(st);
        return;
    }
    if (max_c_len <= 65536) {
        ds41::longctx::launch_prefill_indexer_mxf4_q4_256t(
            iq_pk, d_iw, d_slot_ids, d_positions,
            kv_pool_.d_page_tables(), kv_pool_.d_idx_k_packed_pool(),
            d_topk, d_topk_n, d_cblk, d_ccnt,
            m_q, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(), stream);
    } else if (max_c_len <= 131072 && max_c_len <= lctx_ws_max_c_len_ && lctx_ws_max_m_ > 0) {
        const auto ws = workspace();
        ds41::longctx::launch_prefill_indexer_mxf4_chunked_radix(
            iq_pk, d_iw, d_slot_ids, d_positions,
            kv_pool_.d_page_tables(), kv_pool_.d_idx_k_packed_pool(), ws,
            d_topk, d_topk_n, d_cblk, d_ccnt,
            m_q, max_c_len, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(), stream);
    } else {
        ds41::longctx::launch_prefill_indexer_mxf4<1, 8>(
            iq_pk, d_iw, d_slot_ids, d_positions,
            kv_pool_.d_page_tables(), kv_pool_.d_idx_k_packed_pool(),
            d_topk, d_topk_n, d_cblk, d_ccnt,
            m_q, layer_id, src_idx, ratio, kv_pool_.max_pages_per_slot(), stream);
    }
}

bool Ds41Tp4Runtime::run_allgather_bf16(
    const __nv_bfloat16* d_in_local,
    __nv_bfloat16* d_out_all,
    size_t elems_per_rank,
    cudaStream_t stream,
    std::string* err_out
) {
    if (elems_per_rank == 0u) return true;
    if (!comm_.allgather_bf16) {
        if (err_out) *err_out = "TP4 sharded read requires comm_.allgather_bf16";
        return false;
    }
    const uint32_t seq = comm_seq_++;
    if (!comm_.allgather_bf16(d_in_local, d_out_all, elems_per_rank, stream, seq)) {
        if (err_out) *err_out = "TP4 allgather_bf16 callback failed";
        return false;
    }
    return true;
}

// Whole rows from the start of what `run_engram_wkv_proj` reads for `lw` when it is sharded.
l2pf_windows::Span Ds41Tp4Runtime::engram_wkv_head_span(const LayerWeights& lw, int M) const {
    const Fp8WeightView& w = lw.engram.wkv;
    const bool sharded = d_sharded_ag_tx_ != nullptr && d_sharded_ag_buf_ != nullptr && M <= sharded_max_m_ &&
        ds41::sharded::should_shard_engram_wkv(weights_->world_size(), M, kEngramKvOutDim,
            static_cast<bool>(comm_.allgather_bf16), comm_.ring_decode_ag_enabled, /*sp_active=*/false,
            m192_on(ds41::m192_fast::kEngramWkv, M));
    if (!sharded || !w.valid() || w.rows != kEngramKvOutDim || w.cols != kEngramFlatDim) return {};
    const auto rows = ds41::tp::engram_wkv_range(weights_->rank(), weights_->world_size());
    return l2pf_windows::span_head({w.weight + static_cast<size_t>(rows.begin()) * kEngramFlatDim,
                                    static_cast<size_t>(rows.size()) * kEngramFlatDim},
                                   kEngramFlatDim, l2pf_windows::kSpanCapBytes);
}

bool Ds41Tp4Runtime::run_engram_wkv_proj(
    const __nv_bfloat16* d_rows_src,
    const Fp8WeightView& wkv,
    int M,
    bool sp_active,
    std::string* err_out,
    const int32_t* d_unique_src
) {
    const int W = weights_->world_size();
    const bool use_shard =
        d_sharded_ag_tx_ != nullptr && d_sharded_ag_buf_ != nullptr && M <= sharded_max_m_ &&
        ds41::sharded::should_shard_engram_wkv(
            W, M, kEngramKvOutDim, static_cast<bool>(comm_.allgather_bf16),
            comm_.ring_decode_ag_enabled, sp_active,
            m192_on(ds41::m192_fast::kEngramWkv, M, force_prefill_class_active_, sp_active));
    if (d_unique_src != nullptr) {
        ds41::engram_dedup_p24d::launch_engram_gather_quant_mxfp8(
            d_rows_src, d_unique_src, d_act_fp8_, d_act_scale_, M, kEngramFlatDim, stream_);
    }
    if (use_shard) {
        const auto rows = ds41::sharded::row_shard(kEngramKvOutDim, weights_->rank(), W); // 6400 on four ranks
        const int n_local = rows.rows;
        const int row_off = rows.first;
        if (d_unique_src != nullptr) {
            if (!check_cuda(launch_linear_fp8_prequant(
                                d_act_fp8_, d_act_scale_, wkv, d_sharded_ag_tx_, true,
                                M, n_local, kEngramFlatDim, row_off, 0, stream_,
                                1, 0, 0, 0, 0, 0, nullptr, nullptr, false, /*force_prefill_kernels=*/true),
                            "engram_wkv sharded prequant", err_out)) {
                return false;
            }
        } else {
            if (!check_cuda(launch_linear_fp8(
                                d_rows_src, d_act_fp8_, d_act_scale_,
                                wkv, d_sharded_ag_tx_, true,
                                M, n_local, kEngramFlatDim, row_off, 0, stream_, force_prefill_class_active_),
                            "engram_wkv sharded", err_out)) {
                return false;
            }
        }
        const size_t elems_per_rank = static_cast<size_t>(M) * static_cast<size_t>(rows.slot);
        if (M == 1 && W == kWorldSize) {
            // [4, 6400] IS [1, 25600] directly — zero extra unpack launch!
            if (!run_allgather_bf16(d_sharded_ag_tx_, d_engram_kv_, elems_per_rank, stream_, err_out)) {
                return false;
            }
        } else {
            if (!run_allgather_bf16(d_sharded_ag_tx_, d_sharded_ag_buf_, elems_per_rank, stream_, err_out)) {
                return false;
            }
            if (!check_cuda(ds41::sharded::launch_unpack_shards_bf16(
                    d_sharded_ag_buf_, d_engram_kv_, M, kEngramKvOutDim, W, stream_),
                    "engram_wkv unpack", err_out)) return false;
        }
        return true;
    }
    if (d_unique_src != nullptr) {
        if (!check_cuda(launch_linear_fp8_prequant(
                            d_act_fp8_, d_act_scale_, wkv, d_engram_kv_, true,
                            M, kEngramKvOutDim, kEngramFlatDim, 0, 0, stream_,
                            1, 0, 0, 0, 0, 0, nullptr, nullptr, false, /*force_prefill_kernels=*/true),
                        "engram_wkv prequant", err_out)) {
            return false;
        }
    } else {
        if (!check_cuda(launch_linear_fp8(
                            d_rows_src, d_act_fp8_, d_act_scale_,
                            wkv, d_engram_kv_, true,
                            M, kEngramKvOutDim, kEngramFlatDim, 0, 0, stream_, force_prefill_class_active_),
                        "engram_wkv", err_out)) {
            return false;
        }
    }
    return true;
}

