// Merge of the ranks' LM head argmax after allgather_decode_bytes. A file of its own, so that
// tests/test_ring3_gpu.cu can compile this kernel without the rest of the runtime.

// `W` ranks. Three ranks never write row 3, so reading it would let a zero beat negative scores.
template <int W = 4>
__global__ void rt_lm_head_reduce4_argmax_kernel(
    const DistributedArgmaxCandidate* __restrict__ gathered_4xM,
    DistributedArgmaxCandidate* __restrict__ out_cands,
    int M
) {
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M) return;
    DistributedArgmaxCandidate best = gathered_4xM[m];
    #pragma unroll
    for (int r = 1; r < W; ++r) {
        const DistributedArgmaxCandidate cand = gathered_4xM[static_cast<size_t>(r) * M + m];
        if (cand.score > best.score || (cand.score == best.score && cand.token_id < best.token_id)) {
            best = cand;
        }
    }
    best.pad = 0;
    out_cands[m] = best;
}
