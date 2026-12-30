// Merge of the ranks' LM head argmax after allgather_decode_bytes. A file of its own, so that
// tests/test_ring3_gpu.cu can compile this kernel without the rest of the runtime.

// `W` ranks. Three ranks never write row 3, so reading it would let a zero beat negative scores.
// Raw NaN scores are promoted fail-closed to fault_score() (+inf). When `vocab_size > 0`,
// finite non-empty candidates from rank `r` are also checked against rank `r`'s vocab shard.
template <int W = 4>
__global__ void rt_lm_head_reduce4_argmax_kernel(
    const DistributedArgmaxCandidate* __restrict__ gathered_4xM,
    DistributedArgmaxCandidate* __restrict__ out_cands,
    int M,
    int32_t vocab_size = 0
) {
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M) return;
    auto load_cand = [&](int r) -> DistributedArgmaxCandidate {
        const DistributedArgmaxCandidate c = gathered_4xM[static_cast<size_t>(r) * M + m];
        if (vocab_size > 0) {
            const ds41::tp::Range rng = ds41::tp::split_blocks(vocab_size, ds41::tp::kScaleBlock, r, W);
            return ds41::numeric_guard::sanitize_argmax_cand(
                c, static_cast<int32_t>(rng.begin()), static_cast<int32_t>(rng.end()));
        }
        return ds41::numeric_guard::sanitize_argmax_cand(c);
    };
    DistributedArgmaxCandidate best = load_cand(0);
    #pragma unroll
    for (int r = 1; r < W; ++r) {
        best = ds41::numeric_guard::merge_argmax_cand(best, load_cand(r));
    }
    best.pad = 0;
    out_cands[m] = best;
}
