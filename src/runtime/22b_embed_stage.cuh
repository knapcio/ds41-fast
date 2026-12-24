// src/runtime/22b_embed_stage.cuh — DS41_OFFLOAD_EMBED: rows of embed.weight staged per batch
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/22b_embed_stage.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// Without embed.weight on the GPU, the host copies the rows of a batch into d_embed_staged_ and writes the row
// number of every token to d_embed_row_idx_. The embedding kernels are the resident ones: they index
// `embed_w[id * H + d]` and do not care whether `id` is a token of the full table or a row of the staged one, so
// they read the same bytes. A captured graph holds only the two fixed device addresses; the rows are uploaded
// before its launch. Copies and kernels share `stream_`, which keeps every batch in order, and a pinned segment is
// written again only after its last upload has finished.
// ============================================================================

bool Ds41Tp4Runtime::init_embed_stage(std::string* err_out) {
    namespace eo = ds41::embed_offload;
    if (!weights_->embed_cache()) return true;
    constexpr size_t kRowBytes = static_cast<size_t>(eo::kStageRows) * kHiddenSize * sizeof(__nv_bfloat16);
    constexpr size_t kIdxBytes = static_cast<size_t>(eo::kStageTokens) * sizeof(int32_t);
    if (!check_cuda(cudaMalloc(&d_embed_staged_, kRowBytes), "d_embed_staged", err_out) ||
        !check_cuda(cudaMalloc(&d_embed_row_idx_, kIdxBytes), "d_embed_row_idx", err_out)) {
        return false;
    }
    for (auto& seg : embed_stage_segs_) {
        if (!check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&seg.h_rows), kRowBytes, cudaHostAllocDefault),
                        "h_embed_rows", err_out) ||
            !check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&seg.h_row_idx), kIdxBytes, cudaHostAllocDefault),
                        "h_embed_row_idx", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&seg.uploaded, cudaEventDisableTiming), "ev_embed_uploaded", err_out)) {
            return false;
        }
    }
    return true;
}

// Uploads the rows of the longest prefix of `token_ids` that fits. Returns its length, 0 on failure.
int Ds41Tp4Runtime::stage_embed_batch(const int32_t* token_ids, int M, std::string* err_out) {
    namespace eo = ds41::embed_offload;
    embed_staged_tokens_ = 0;
    auto* const cache = weights_->embed_cache();
    auto& seg = embed_stage_segs_[embed_stage_next_];
    std::array<int32_t, eo::kStageRows> rows;
    eo::StageBatch b{};
    bool ok = false;
    if (!cache || !d_embed_staged_ || !token_ids || M <= 0) {
        if (err_out) *err_out = "embed.weight offload: no rows to stage";
    } else if (check_cuda(cudaEventSynchronize(seg.uploaded), "wait for staged embed rows", err_out)) {
        b = eo::plan_stage_batch(token_ids, M, rows.data(), seg.h_row_idx);
        ok = cache->fetch_rows_bf16(rows.data(), b.rows, seg.h_rows, err_out) &&
             check_cuda(cudaMemcpyAsync(d_embed_staged_, seg.h_rows,
                                        static_cast<size_t>(b.rows) * kHiddenSize * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, stream_), "H2D embed rows", err_out) &&
             check_cuda(cudaMemcpyAsync(d_embed_row_idx_, seg.h_row_idx, static_cast<size_t>(b.tokens) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_), "H2D embed row index", err_out) &&
             check_cuda(cudaEventRecord(seg.uploaded, stream_), "record staged embed rows", err_out);
    }
    if (!ok) {
        // This rank cannot run the step. The other one must not wait for it in the ring.
        if (comm_.abort_transport) comm_.abort_transport();
        else if (comm_.poison_ring) comm_.poison_ring();
        return 0;
    }
    embed_stage_next_ ^= 1;
    embed_staged_tokens_ = b.tokens;
    return b.tokens;
}

// For embeddings inside a CUDA graph: call it before capture and before every launch. No-op with a resident table.
bool Ds41Tp4Runtime::stage_embed_rows(const int32_t* token_ids, int M, std::string* err_out) {
    if (!weights_->embed_cache()) return true;
    const int n = stage_embed_batch(token_ids, M, err_out);
    if (n == M) return true;
    if (n > 0 && err_out) *err_out = "embed.weight offload: the batch needs more rows than the staging buffer has";
    embed_staged_tokens_ = 0;
    return false;
}

// What an embedding kernel over M tokens reads: the table and `d_token_ids`, or the staged rows and their index.
bool Ds41Tp4Runtime::embed_source(const int32_t* d_token_ids, int M, EmbedSource& out, std::string* err_out) const {
    const auto& ew = weights_->embed_weight();
    if (weights_->embed_cache()) {
        if (embed_staged_tokens_ != M) {
            if (err_out) *err_out = "embed.weight offload: the rows of this batch are not staged";
            return false;
        }
        out = {d_embed_row_idx_, d_embed_staged_, ew.dtype, ds41::embed_offload::kStageRows};
        return true;
    }
    if (!ew.valid()) {
        if (err_out) *err_out = "embed.weight not bound";
        return false;
    }
    out = {d_token_ids, ew.data, ew.dtype, ew.rows};
    return true;
}

// Embeds M tokens outside of a CUDA graph. `token_ids` are the values of `d_token_ids` on the host.
bool Ds41Tp4Runtime::launch_embed_mhc_init(
    const int32_t* token_ids,
    const int32_t* d_token_ids,
    __nv_bfloat16* d_h4,
    float* d_pre_mix,
    int M,
    int32_t* d_topk_n,
    int32_t* d_cand_n,
    std::string* err_out
) {
    for (int off = 0; off < M;) {
        const int n = weights_->embed_cache() ? stage_embed_batch(token_ids ? token_ids + off : nullptr, M - off, err_out) : M;
        EmbedSource src{};
        if (n <= 0 || !embed_source(d_token_ids, n, src, err_out)) return false;
        rt_embed_mhc_init_kernel<<<dim3((kHiddenSize + 255) / 256, n), 256, 0, stream_>>>(
            src.ids, src.data, src.dtype,
            d_h4 + static_cast<size_t>(off) * kHcMult * kHiddenSize, d_pre_mix + static_cast<size_t>(off) * kHcMult,
            n, kHiddenSize, src.rows,
            d_topk_n ? d_topk_n + off : nullptr, d_cand_n ? d_cand_n + off : nullptr);
        off += n;
    }
    return true;
}
