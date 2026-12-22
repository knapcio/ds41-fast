#define DS41_DSPARK_P17F_ENGINE_ONLY 1
#include "c1_pipeline_cases.hpp"
using namespace p41c_test;

static void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "P41C CUDA error: %s\n", cudaGetErrorString(status));
        std::abort();
    }
}

// Exercise the same device descriptor as the captured P17F reducer. Both
// the sequence and the mapped slot must change without graph recapture.
__global__ void publish_step(const Device* dev, const Top8* draft, const int* k, int j) {
    if (j < *k) dev->publication.publish(j, draft[j]);
}

int main() {
    // Exercise both system-release markers and replay the real P17F unpack
    // node between them. The graph must consume the new device seed each time.
    struct Buffers {
        Slot ring[2];
        Slab observed;
        Winner winners[kMaxRows];
        Top8 proposals[kMaxDraft];
        int depth;
        KvImage kv;
    };
    Buffers *host, *mapped;
    check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&host), sizeof(Buffers), cudaHostAllocMapped));
    new (host) Buffers{};
    check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped), host, 0));
    cudaStream_t stream;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Device* dev;
    Winner* winners;
    Top8* draft;
    KvImage* kv;
    check_cuda(cudaMalloc(&dev, sizeof(Device)));
    check_cuda(cudaMalloc(&winners, sizeof(host->winners)));
    check_cuda(cudaMalloc(&draft, sizeof(host->proposals)));
    check_cuda(cudaMalloc(&kv, sizeof(KvImage)));
    Slab* unpacked;
    check_cuda(cudaMalloc(&unpacked, sizeof(Slab)));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    dspark_p17f::dspark_unpack_meta_slab_kernel<><<<1, 256, 0, stream>>>(
        &dev->slab, unpacked->slot_ids, unpacked->win_start, unpacked->win_count,
        unpacked->draft_ids, unpacked->draft_pos, unpacked->dedup_ids, unpacked->seeds,
        unpacked->temps, unpacked->spos, unpacked->top_ps, unpacked->prev_toks,
        unpacked->commit_rows, unpacked->commit_slots, unpacked->commit_pos, 1, kMaxDraft, kTile);
    for (int j = 0; j < kMaxDraft; ++j)
        publish_step<<<1, 1, 0, stream>>>(dev, draft, &mapped->depth, j);
    check_cuda(cudaStreamEndCapture(stream, &graph));
    check_cuda(cudaGraphInstantiate(&exec, graph, 0));
    check_cuda(cudaGraphDestroy(graph));
    static KvImage initial, expected;
    initial.init();

    trajectories([&](const Case& c, int step) {
        const auto& p = c.plan;
        const uint64_t seq = (1ULL << 33) + step;
        Slot& slot = host->ring[seq&1];
        Slot* out = &mapped->ring[seq&1];
        host->depth = p.draft_k;
        std::copy_n(c.winners, p.rows, host->winners);
        for (int j = 0; j < p.draft_k; ++j) {
            host->proposals[j].primary_id = step+j;
            host->proposals[j].fork_alt_id = step*2+j;
            host->proposals[j].p_top1 = 0.125f*j;
        }
        check_cuda(cudaMemcpyAsync(winners, host->winners, sizeof(host->winners), cudaMemcpyHostToDevice, stream));
        check_cuda(cudaMemcpyAsync(draft, host->proposals, sizeof(host->proposals), cudaMemcpyHostToDevice, stream));
        if (step%128 == 1) host->kv = expected = initial;
        host->kv.prepare(p);
        expected.prepare(p);
        expected.reference(c, step%2);
        check_cuda(cudaMemcpyAsync(kv, &host->kv, sizeof(KvImage), cudaMemcpyHostToDevice, stream));
        verify_and_seed<<<1, 1, 0, stream>>>(p, winners, c.blk, kDsparkNoiseTokenId, false, dev);
        auto view = KvImage::view(kv, step%2);
        rollback<<<p.primary*view.layers+3+kNumKvSources, 256, 0, stream>>>(p, dev, view);
        publish_verified<><<<1, 1, 0, stream>>>(dev, out, seq);
        check_cuda(cudaGraphLaunch(exec, stream));
        check_cuda(cudaMemcpyAsync(&host->observed, unpacked, sizeof(Slab), cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaMemcpyAsync(&host->kv, kv, sizeof(KvImage), cudaMemcpyDeviceToHost, stream));
        publish_draft<><<<1, 1, 0, stream>>>(nullptr, 0, 0, out, seq);
        check_cuda(cudaGetLastError());
        check_cuda(poll(slot.verified, seq, stream));
        assert(!slot.fault);
        assert(!std::memcmp(&slot.packet, &c.expected, sizeof(Packet)));
        check_cuda(poll(slot.drafted_steps, (seq << 4) | uint64_t(p.draft_k), stream));
        check_cuda(poll(slot.drafted, seq, stream));
        c.check(slot.packet, host->observed);
        assert(!std::memcmp(slot.proposals, host->proposals, p.draft_k*sizeof(Top8)));
        assert(!std::memcmp(&expected, &host->kv, sizeof(KvImage)));
    });
    check_cuda(cudaStreamSynchronize(stream));
    check_cuda(cudaStreamDestroy(stream));
    check_cuda(cudaGraphExecDestroy(exec));
    check_cuda(cudaFree(unpacked));
    check_cuda(cudaFree(kv));
    check_cuda(cudaFree(draft));
    check_cuda(cudaFree(winners));
    check_cuda(cudaFree(dev));
    check_cuda(cudaFreeHost(host));
}
