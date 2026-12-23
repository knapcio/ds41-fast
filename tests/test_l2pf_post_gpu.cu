// tests/test_l2pf_post_gpu.cu — L2 prefetch in and after the MoE AllReduce wait, on one GB10
// (no NIC, no model pack). argv: [reps], or w1 [reps].
//
// Without "w1": DS41_L2PF_WINDOWS bit 16.
// The MoE AllReduce window (W1) at M = 17..32 with the production kernels, 40 layers in one captured graph:
//   bg read (routed MoE, 24 MiB) -> signal -> 2-wave wait (+ prefetch wq_a slice 1.64 MB, wq_b 8 MiB)
//   -> fused epilogue -> sharded wq_a+wkv GEMV -> q AllGather wait (8 us) -> post norms
//   -> wq_b + RoPE (10.5 MB) -> bg read (18 MiB)
// "post" arms attach the cursor and fork `l2pf_post_kernel` after the wait. Checks: every output
// byte equals the arm without it; every cursor is in range; the post kernel ends by the deadline,
// and returns at once when it starts after it ("late"). Prints the time saved per layer.
//
// With "w1" (make test-l2pf-w1-wqb-gpu): DS41_L2PF_W1_WQB_TAIL, see Bench::w1 at the end.
#include "mhc_gpu_fixture.cuh"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_dspark_int8_head.cuh"
#include "ds41_wormhole_roce.cuh"
#include "ds41_l2pf_post.cuh"
#include <cassert>
using namespace ds41;
using namespace ds41::comm;
namespace {
constexpr int L = 40;
constexpr size_t kQa = size_t(320) * 5120, kKv = size_t(128) * 5120, kQb = size_t(8192) * 1280, kCap = size_t(8) << 20;
using l2pf_windows::PostCursor; using l2pf_windows::PostSpans;
struct Stamp { unsigned long long sig, wait_end, cos_end, post_end, land; };

__device__ __forceinline__ unsigned long long now() {
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__global__ void bg_read(const uint4* p, size_t n, unsigned* sink) {
    unsigned a = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint4 v = __ldcg(p + i); a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x9e3779b9u) atomicAdd(sink, 1u);
}
__global__ void signal_k(GpuRingDevState* ds, unsigned M, unsigned op, unsigned long long* t) {
    const uint64_t seq = ++ds->gpu_seq_counter;
    const uint32_t s = ring_slot_index(seq, 0);
    ds->slot_op[s] = op;
    ds->slot_flags[s] = 0; ds->slot_M[s] = M; ds->slot_w0_cols[s] = kRingWormhole2WaveSymW0Cols;
    *t = now();
}
__global__ void land_k(GpuDirectRingControl* c, const GpuRingDevState* ds, const unsigned long long* t, unsigned long long ns) {
    const uint64_t seq = ds->gpu_seq_counter;
    GpuDirectRingSlot* sl = &c->slots[ring_slot_index(seq, 0)];
    while (now() < *t + ns) {}
    auto put = [&](uint64_t* f) { asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(f), "l"(seq) : "memory"); };
    for (int p = 0; p < 3; ++p) {
        put(&sl->peer_rx_flag[p][0].seq);
        for (int w = 0; w < 2; ++w) put(&sl->peer_wave_rx_flag[p][w][0].seq);
    }
    for (int w = 0; w < 2; ++w) put(&sl->local_wave_aux_ready_seq[w].seq);
}
// One-wave arrival `ns` after the wait kernel started to poll, as the stage profile counts the wait.
__global__ void land_after_wait_k(GpuDirectRingControl* c, const GpuRingDevState* ds, Stamp* st, unsigned long long ns) {
    const uint64_t seq = ds->gpu_seq_counter;
    GpuDirectRingSlot* sl = &c->slots[ring_slot_index(seq, 0)];
    const volatile uint64_t* begin = &ds->wait_begin_ns;
    unsigned long long t0 = 0;
    while ((t0 = *begin) <= st->sig && now() < st->sig + 1000000ull) {}
    while (now() < t0 + ns) {}
    st->land = now();
    auto put = [&](uint64_t* f) { asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(f), "l"(seq) : "memory"); };
    for (int p = 0; p < 3; ++p) put(&sl->peer_rx_flag[p][0].seq);
    put(&sl->local_aux_ready_seq);
}
__global__ void stamp_k(unsigned long long* t) { *t = now(); }
// Adds an order-sensitive digest of `n` words to *acc: any single changed word changes it.
__global__ void digest_k(const uint32_t* p, size_t n, unsigned long long* acc) {
    unsigned long long a = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        a += (p[i] + 0x9e3779b97f4a7c15ull) * (2 * i + 1);
    atomicAdd(acc, a);
}
// The gap before layer 1 (its Engram rows are on the way): what DS41_EARLY_WORK bit 4 prefetches, for `ns`.
__global__ void gap_prefetch_k(const early_work::PfSpan s, unsigned long long ns) {
    const unsigned long long end = now() + ns;
    const uint32_t per_row = (s.head + 127u) >> 7, lines = s.rows * per_row;
    if (threadIdx.x >= 32u) for (uint32_t i = threadIdx.x - 32u; i < lines && now() < end; i += blockDim.x - 32u) {
        const uint8_t* p = s.ptr + size_t(i / per_row) * s.stride + size_t(i % per_row) * 128u;
        asm volatile("prefetch.global.L2::evict_normal [%0];" :: "l"(p));
    }
    while (now() < end) {}
}

__global__ void spin_k(unsigned ns) { const unsigned long long t = now(); while (now() < t + ns) {} }
template <class T> T* dev(size_t n, int b = 0) { T* p; CHECK_CUDA(cudaMalloc(&p, n * sizeof(T))); CHECK_CUDA(cudaMemset(p, b, n * sizeof(T))); return p; }
struct Arm { const char* name; bool pf; uint32_t post_ns, late_ns; };
double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
uint64_t fnv(const void* p, size_t n, uint64_t h) { auto* b = (const uint8_t*)p; for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull; return h; }
// The buffers both modes use.
struct Bench {
    static constexpr int MX = 32, H = 5120;
    static constexpr size_t wl = kQa + kKv + kQb, pool = size_t(1) << 30, kRx = size_t(2) << 20;
    cudaStream_t S, Sp, Sq;
    cudaEvent_t e[6];
    GpuDirectRingControl* ctrl;
    GpuRingDevState* ds = dev<GpuRingDevState>(1);
    std::vector<uint8_t> hw = std::vector<uint8_t>(wl);
    std::vector<__nv_bfloat16> xh = std::vector<__nv_bfloat16>(MX * 4 * H);
    uint8_t *W = dev<uint8_t>(wl * L), *Wsc = dev<uint8_t>(256 * 160, 119), *P = dev<uint8_t>(pool, 3);
    unsigned* sink = dev<unsigned>(1);
    __nv_bfloat16 *h4 = dev<__nv_bfloat16>(xh.size()), *h4o = dev<__nv_bfloat16>(xh.size()), *xo = dev<__nv_bfloat16>(MX * H);
    __nv_bfloat16* norm = dev<__nv_bfloat16>(H);
    float *post = dev<float>(MX * 4), *comb = dev<float>(MX * 16), *pre = dev<float>(MX * 4), *rs = dev<float>(MX);
    uint8_t *afp = dev<uint8_t>(MX * H), *asc = dev<uint8_t>(MX * 160), *scr = dev<uint8_t>(sizeof(pdl_epilogue::PdlEpilogueScratch));
    __nv_bfloat16 *tx = dev<__nv_bfloat16>(MX * 448), *ag = dev<__nv_bfloat16>(MX * 448 * 4);
    __nv_bfloat16 *qr = dev<__nv_bfloat16>(MX * 1280), *kv = dev<__nv_bfloat16>(MX * 512), *qout = dev<__nv_bfloat16>(MX * 8192);
    uint8_t *qfp = dev<uint8_t>(MX * 1280), *qsc = dev<uint8_t>(MX * 40);
    int32_t* pos = dev<int32_t>(MX);
    float* fr = dev<float>(4096);
    uint8_t* rx;
    PostCursor* cur = dev<PostCursor>(L);
    Stamp* st = dev<Stamp>(L);

    Bench() {
        for (auto* s : {&S, &Sp, &Sq}) CHECK_CUDA(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking));
        for (auto& x : e) CHECK_CUDA(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
        CHECK_CUDA(cudaMallocHost(&ctrl, sizeof *ctrl));
        std::mt19937 rng(7);
        for (auto& b : hw) b = uint8_t((rng() & 0x80) | (rng() % 0x60));
        for (int l = 0; l < L; ++l) CHECK_CUDA(cudaMemcpy(W + l * wl, hw.data(), wl, cudaMemcpyHostToDevice));
        for (auto& v : xh) v = __float2bfloat16((int(rng() % 8192) - 4096) / 4096.f);
        CHECK_CUDA(cudaMemcpy(h4, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(norm, xh.data(), H * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ag, xh.data(), MX * 448 * 8, cudaMemcpyHostToDevice));
        const std::vector<float> quarter(MX * 16, .25f);
        auto up = [&](float* p, size_t n) { CHECK_CUDA(cudaMemcpy(p, quarter.data(), n * 4, cudaMemcpyHostToDevice)); };
        up(post, MX * 4); up(comb, MX * 16); up(pre, MX * 4);
        std::vector<float> f(4096); for (int i = 0; i < 4096; ++i) f[i] = 1.f / (1 + i);
        CHECK_CUDA(cudaMemcpy(fr, f.data(), 16384, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMallocHost(&rx, 4 * kRx)); for (size_t i = 0; i < 2 * kRx; ++i) memcpy(rx + 2 * i, &xh[i % xh.size()], 2);
    }
    // A fresh ring: every slot reads the same payload, no flag has landed.
    void reset_ring(uint32_t profile_wait = 0) {
        GpuRingDevState d{}; d.direct_mr_enabled = 1; d.rx_capacity_bytes = kRx; d.self_rank = 0; d.profile_decode_wait = profile_wait;
        for (int s = 0; s < 3; ++s) { d.aux_buf[s] = d.tx_buf[s] = rx; for (int p = 0; p < 3; ++p) d.rx_buf[s][p] = rx + (p + 1) * kRx; }
        CHECK_CUDA(cudaDeviceSynchronize());
        memset((void*)ctrl, 0, sizeof *ctrl); CHECK_CUDA(cudaMemcpy(ds, &d, sizeof d, cudaMemcpyHostToDevice));
    }

    int bit16(int reps);
    int w1(int reps);

private:
    size_t bg_off = 0;
    void bg(size_t b) { // other layers' traffic
        if (bg_off + b > pool) bg_off = 0;
        bg_read<<<192, 256, 0, S>>>((const uint4*)(P + bg_off), b / 16, sink); bg_off += b;
    }
    void digest(const void* p, size_t bytes, unsigned long long* acc) { digest_k<<<16, 256, 0, S>>>((const uint32_t*)p, bytes / 4, acc); }
    void moe_wait(int M, int i, double wait_us, const l2pf_windows::W1Plan& plan);
    template <class F> std::vector<double> compare(int M, int iters, unsigned seqs, const std::vector<const char*>& arms, int reps, F&& body);
    unsigned long long* acc = dev<unsigned long long>(L);
    double noise = 0;    // |A' - A| of the last `compare`
    int failures = 0;
};
}

int Bench::bit16(int reps) {
    const Arm arms[] = {{"no-pf", false, 0, 0}, {"v0.7.9", true, 0, 0}, {"v0.7.9-A2", true, 0, 0},
                        {"post16", true, 16000, 0}, {"post30", true, 30000, 0},
                        {"shipped", true, l2pf_windows::kPostBudgetNs, 0}, {"post80", true, 80000, 0},
                        {"late", true, l2pf_windows::kPostBudgetNs, 90000}
    };
    const int NA = sizeof(arms) / sizeof(arms[0]);
    failures = 0;
    for (int M : {17, 24, 32}) for (int T : {4, 8, 15, 25}) {
        std::vector<cudaGraphExec_t> ex(NA);
        for (int a = 0; a < NA; ++a) {
            cudaGraph_t g; CHECK_CUDA(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal));
            bg_off = 0;
            for (int l = 0; l < L; ++l) {
                const uint8_t* w = W + l * wl;
                bg(size_t(24) << 20);
                signal_k<<<1, 1, 0, S>>>(ds, M, uint32_t(GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16), &st[l].sig);
                cudaEventRecord(e[0], S); cudaStreamWaitEvent(Sp, e[0], 0);
                land_k<<<1, 1, 0, Sp>>>(ctrl, ds, &st[l].sig, T * 1000ull);
                const uint8_t* qb = w + kQa + kKv;
                PostSpans sp{};
                if (arms[a].pf) { sp.ptr[0] = w; sp.bytes[0] = kQa; sp.ptr[1] = qb; sp.bytes[1] = kCap; }
                wormhole::ds41_ring_wormhole_2wave_wait_1warp_kernel<false><<<1, arms[a].pf ? 256 : 32, 0, S>>>(
                    ctrl, ds, 0ull, 40000000u, sp.ptr[0], sp.bytes[0], sp.ptr[1], sp.bytes[1], arms[a].post_ns ? cur + l : nullptr);
                if (arms[a].post_ns) {
                    assert(l2pf_windows::post_spans_ok(sp));
                    cudaEventRecord(e[2], S); cudaStreamWaitEvent(Sq, e[2], 0);
                    if (arms[a].late_ns) spin_k<<<1, 1, 0, Sq>>>(arms[a].late_ns);
                    l2pf_windows::launch_l2pf_post(sp, cur + l, arms[a].post_ns, Sq);
                    stamp_k<<<1, 1, 0, Sq>>>(&st[l].post_end);
                }
                CHECK_CUDA(pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(false, ctrl, ds, 0, h4, post, comb, pre, norm,
                    h4o, rs, xo, afp, asc, (pdl_epilogue::PdlEpilogueScratch*)scr, M, H, 1e-6f, S, false, /*wormhole_2wave=*/true));
                CHECK_CUDA(decode_fused::launch_fused_qkv_shard_mxfp8_p12(afp, asc, w, Wsc, w + kQa, Wsc, tx, M, 320, 128, H, 0, 0, S));
                signal_k<<<1, 1, 0, S>>>(ds, M, uint32_t(GpuDirectRingOp::ALLGATHER_BF16_1HOP), &st[l].wait_end);
                cudaEventRecord(e[3], S); cudaStreamWaitEvent(Sp, e[3], 0);
                land_k<<<1, 1, 0, Sp>>>(ctrl, ds, &st[l].wait_end, 8000ull);
                cudaEventRecord(e[1], Sp);
                ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, S>>>(ctrl, size_t(M) * 896, 40000000u, 0ull, ds);
                CHECK_CUDA(decode_fused::launch_fused_qkv_post_norms_p12(ag, qr, kv, norm, pack::DTYPE_BF16, norm, pack::DTYPE_BF16, pos, fr, qfp, qsc, M, 1e-6f, S));
                CHECK_CUDA(decode_fused::launch_wq_b_rope_p12(qfp, qsc, qb, Wsc, qout, M, 8192, 1280, 0, pos, fr, S));
                stamp_k<<<1, 1, 0, S>>>(&st[l].cos_end);
                bg(size_t(18) << 20);
                cudaStreamWaitEvent(S, e[1], 0);
                if (arms[a].post_ns) { cudaEventRecord(e[5], Sq); cudaStreamWaitEvent(S, e[5], 0); }
            }
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaStreamEndCapture(S, &g)); CHECK_CUDA(cudaGraphInstantiate(&ex[a], g, 0)); CHECK_CUDA(cudaGraphDestroy(g));
        }
        std::vector<std::vector<double>> tot(NA), path(NA), pk(NA), pd(NA);
        std::vector<uint64_t> hash(NA);
        cudaEvent_t b0, b1; cudaEventCreate(&b0); cudaEventCreate(&b1);
        for (int r = -1; r < reps; ++r) for (int ai = 0; ai < NA; ++ai) {
            const int a = r & 1 ? NA - 1 - ai : ai;  // balanced order
            GpuRingDevState d{}; reset_ring();
            cudaEventRecord(b0, S); CHECK_CUDA(cudaGraphLaunch(ex[a], S)); cudaEventRecord(b1, S);
            CHECK_CUDA(cudaStreamSynchronize(S));
            CHECK_CUDA(cudaMemcpy(&d, ds, sizeof d, cudaMemcpyDeviceToHost)); if (d.fault_cached || d.gpu_seq_counter != 2 * L) {
                std::printf("BAD REPLAY arm=%s M=%d T=%d rep=%d fault=%u ctrl_fault=%u seq=%llu\n", arms[a].name, M, T, r, d.fault_cached, ctrl->fault, (unsigned long long)d.gpu_seq_counter);
                return 2;
            }
            std::vector<uint8_t> o(M * 16384 + M * H); CHECK_CUDA(cudaMemcpy(o.data(), qout, M * 16384, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(o.data() + M * 16384, tx, M * 896, cudaMemcpyDeviceToHost)); CHECK_CUDA(cudaMemcpy(o.data() + M * 16384 + M * 896, afp, M * 4000, cudaMemcpyDeviceToHost));
            hash[a] = fnv(o.data(), o.size(), 14695981039346656037ull);
            if (r < 0) continue;
            float ms; cudaEventElapsedTime(&ms, b0, b1); tot[a].push_back(ms * 1000 / L);
            std::vector<Stamp> h(L); CHECK_CUDA(cudaMemcpy(h.data(), st, L * sizeof(Stamp), cudaMemcpyDeviceToHost));
            std::vector<PostCursor> hc(L); CHECK_CUDA(cudaMemcpy(hc.data(), cur, L * sizeof(PostCursor), cudaMemcpyDeviceToHost));
            PostSpans full{}; full.ptr[0] = full.ptr[1] = W; full.bytes[0] = kQa; full.bytes[1] = kCap;
            double p = 0, waited = 0; std::vector<double> end;
            for (int l = 0; l < L; ++l) {
                p += h[l].cos_end - (h[l].sig + T * 1000.0);
                if (!arms[a].post_ns) continue;
                for (uint32_t w = 0; w < l2pf_windows::kPfWarps; ++w) {
                    assert(hc[l].k[w] <= l2pf_windows::pf_total_iters(full));  // 0: already landed at its first check
                    waited += hc[l].k[w] * 4096 / 1e6;
                }
                assert(hc[l].arrival_ns >= h[l].sig + T * 1000ull);
                end.push_back((double(h[l].post_end) - double(hc[l].arrival_ns)) / 1000);
            }
            path[a].push_back(p / L / 1000); pk[a].push_back(waited / L);
            if (arms[a].post_ns) pd[a].push_back(med(end));
        }
        std::printf("M=%d T=%d us\n  %-12s %9s %8s %9s %8s %9s %10s %s\n", M, T, "arm", "graph/L", "d_graph", "arr->wq_b", "d_path", "wait_MB", "post_end", "outputs");
        for (int a = 0; a < NA; ++a) {
            const double pe = pd[a].empty() ? 0 : med(pd[a]);
            std::printf("  %-12s %9.2f %8.2f %9.2f %8.2f %9.2f %10.2f %s\n", arms[a].name, med(tot[a]), med(tot[a]) - med(tot[1]), med(path[a]),
                        med(path[a]) - med(path[1]), med(pk[a]), pe, hash[a] == hash[0] ? "same" : "DIFF");
            // Collected, so one failure does not hide the rest of the matrix.
            if (hash[a] != hash[0]) { std::puts("  FAIL: output differs (hints must be bit-exact)"); ++failures; }
            // The last paced hint may wait behind wq_b traffic; a late start issues nothing, but its
            // one CTA may first wait for a free slot beside wq_b.
            if (arms[a].post_ns && pe > std::max(arms[a].post_ns, arms[a].late_ns) / 1000.0 + (arms[a].late_ns ? 60 : 25)) {
                std::puts("  FAIL: the post-arrival kernel overran its deadline"); ++failures;
            }
        }
        for (auto x : ex) cudaGraphExecDestroy(x);
    }
    if (failures) { std::printf("FAILED: %d check(s)\n", failures); return 3; }
    std::puts("PASS DS41_L2PF_WINDOWS bit 16: outputs bit-identical, cursors in range, post-arrival prefetch ends by its deadline");
    return 0;
}

// ---------------------------------------------------------------- DS41_L2PF_W1_WQB_TAIL
// The third span of the MoE AllReduce wait at 3..8 rows, with the shipped wait kernels, span planners and
// decode kernels. Arrivals are timed from the start of the wait, with the per-layer medians of the v0.8.0
// stage profile (the 7 us of M = 3, and its q AllGather, are assumed).
//
//   layer    40 cold layers: 24 MiB read (routed MoE) -> wait -> fused epilogue -> wq_a + wkv -> q AllGather
//            wait (+ wq_b head, W2) -> norms -> wq_b + RoPE -> 18 MiB read. Arms: A stock, B and C the last
//            4 and 6 MiB of wq_b (C is what the runtime does), E 640 B of each row that W2 does not reach (3.75 MiB), A' stock again.
//   head     last layer -> INT8 LM head (165 MB). Stock hints nothing.
//   engram   L0 -> layer 1: wait -> gap with its own prefetch -> Engram projection (39 MB, the P12 GEMV with
//            the shape of the shipped one) -> wq_a + wkv. Stock hints wq_a + wkv.
//
// Not here: the coarse g16 head plane, the Engram all-gather and gate, and the network. The runtime leaves
// 1..3 rows alone; M = 3 shows what the longer list costs when the wait is over before it is reached.
// Exit code 0 when every output is bit-identical, whatever the verdict; 3 otherwise.
void Bench::moe_wait(int M, int i, double wait_us, const l2pf_windows::W1Plan& p) {
    const uint64_t n = uint64_t(M) * H;
    const bool rsag = M >= 4;  // 65,536 B, the shipped threshold
    signal_k<<<1, 1, 0, S>>>(ds, M, uint32_t(rsag ? GpuDirectRingOp::RS_F32_AG_BF16_2ROUND : GpuDirectRingOp::ALLREDUCE_F32_1HOP), &st[i].sig);
    cudaEventRecord(e[0], S); cudaStreamWaitEvent(Sp, e[0], 0);
    land_after_wait_k<<<1, 1, 0, Sp>>>(ctrl, ds, st + i, (unsigned long long)(wait_us * 1000));
    const unsigned threads = p.s0.valid() || p.s1.valid() ? 256 : 32;
    if (rsag) ds41_ring_wait_bf16ag_1thread_kernel<<<1, threads, 0, S>>>(ctrl, n, 40000000u, 0ull, ds, p.s0.ptr, p.s0.bytes, p.s1.ptr, p.s1.bytes, p.s2);
    else ds41_ring_wait_peer_flags_1thread_kernel<<<1, threads, 0, S>>>(ctrl, n * 4, 40000000u, 0ull, ds, p.s0.ptr, p.s0.bytes, p.s1.ptr, p.s1.bytes, p.s2);
}

// One captured graph of `iters` iterations per arm, replayed in balanced order. The first and the last
// arm are the same; the others are compared with their mean, round by round. Returns us saved per iteration.
template <class F>
std::vector<double> Bench::compare(int M, int iters, unsigned seqs, const std::vector<const char*>& arms, int reps, F&& body) {
    const int NA = int(arms.size());
    std::vector<cudaGraphExec_t> ex(NA);
    for (int a = 0; a < NA; ++a) {
        cudaGraph_t g; CHECK_CUDA(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal));
        bg_off = 0;
        for (int i = 0; i < iters; ++i) body(a, i);
        // The last arrival was forked onto Sp: join it, or the capture ends with unjoined work.
        CHECK_CUDA(cudaEventRecord(e[1], Sp)); CHECK_CUDA(cudaStreamWaitEvent(S, e[1], 0));
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaStreamEndCapture(S, &g)); CHECK_CUDA(cudaGraphInstantiate(&ex[a], g, 0)); CHECK_CUDA(cudaGraphDestroy(g));
    }
    std::vector<std::vector<double>> tot(NA), front(NA), back(NA);
    std::vector<int> bad(NA, 0);
    std::vector<unsigned long long> want(iters), got(iters);
    cudaEvent_t b0, b1; CHECK_CUDA(cudaEventCreate(&b0)); CHECK_CUDA(cudaEventCreate(&b1));
    for (int r = -1; r < reps; ++r) for (int k = 0; k < NA; ++k) {
        const int a = r & 1 ? NA - 1 - k : k;
        reset_ring(1); CHECK_CUDA(cudaMemset(acc, 0, L * sizeof *acc));
        cudaEventRecord(b0, S); CHECK_CUDA(cudaGraphLaunch(ex[a], S)); cudaEventRecord(b1, S);
        CHECK_CUDA(cudaStreamSynchronize(S)); CHECK_CUDA(cudaStreamSynchronize(Sp));
        GpuRingDevState d; CHECK_CUDA(cudaMemcpy(&d, ds, sizeof d, cudaMemcpyDeviceToHost));
        if (d.fault_cached || d.gpu_seq_counter != seqs * iters) {
            std::printf("BAD REPLAY arm=%s M=%d rep=%d fault=%u ctrl_fault=%u seq=%llu\n", arms[a], M, r, d.fault_cached, ctrl->fault, (unsigned long long)d.gpu_seq_counter);
            std::exit(2);
        }
        CHECK_CUDA(cudaMemcpy(got.data(), acc, iters * sizeof *acc, cudaMemcpyDeviceToHost));
        if (r < 0 && k == NA - 1) want = got;  // round -1 runs backwards, so the stock arm 0 comes last
        if (r < 0) continue;
        for (int i = 0; i < iters; ++i) bad[a] += got[i] != want[i];
        float ms; CHECK_CUDA(cudaEventElapsedTime(&ms, b0, b1)); tot[a].push_back(ms * 1000 / iters);
        std::vector<Stamp> h(iters); CHECK_CUDA(cudaMemcpy(h.data(), st, iters * sizeof(Stamp), cudaMemcpyDeviceToHost));
        double f = 0, b = 0;
        for (auto& x : h) { f += double(x.wait_end) - double(x.land); b += double(x.cos_end) - double(x.wait_end); }
        front[a].push_back(f / iters / 1000); back[a].push_back(b / iters / 1000);
    }
    for (auto x : ex) CHECK_CUDA(cudaGraphExecDestroy(x));
    CHECK_CUDA(cudaEventDestroy(b0)); CHECK_CUDA(cudaEventDestroy(b1));
    std::vector<double> saved(NA), d(reps);
    for (int a = 0; a < NA; ++a) {
        for (int r = 0; r < reps; ++r) d[r] = (tot[0][r] + tot[NA - 1][r]) / 2 - tot[a][r];
        saved[a] = med(d);
    }
    for (int r = 0; r < reps; ++r) d[r] = tot[NA - 1][r] - tot[0][r];
    noise = std::fabs(med(d));
    std::printf("  %-22s %10s %10s %10s %10s  %s\n", "arm", "graph us", "saved us", "to stamp 1", "to stamp 2", "outputs");
    for (int a = 0; a < NA; ++a) {
        std::printf("  %-22s %10.2f %10.2f %10.2f %10.2f  %s\n", arms[a], med(tot[a]), saved[a], med(front[a]), med(back[a]), bad[a] ? "DIFF" : "same");
        if (bad[a]) { std::printf("  FAIL: %d iteration(s) differ from the stock arm (hints must be bit-exact)\n", bad[a]); ++failures; }
    }
    std::printf("  A' - A: %.2f us\n", noise);
    return saved;
}

int Bench::w1(int reps) {
    using namespace l2pf_windows;
    struct Cell { int M; double wait, ag, gap; };  // us; gap: from L0 to layer 1's Engram rows
    const Cell cells[] = {{3, 7.0, 7.0, 0}, {4, 17.5, 7.05, 130}, {5, 18.0, 7.15, 72}, {6, 20.5, 7.3, 20}, {8, 25.0, 7.63, 20}};
    constexpr int kEngRows = 6400, kEngCols = 6144, kV = kVocabSize / kWorldSize, kEdges = 8;
    auto fill = [&](uint8_t* p, size_t n) { for (size_t o = 0; o < n; o += wl) CHECK_CUDA(cudaMemcpy(p + o, hw.data(), std::min(wl, n - o), cudaMemcpyHostToDevice)); };
    const size_t head_bytes = size_t(kV) * H, eng_bytes = size_t(kEngRows) * kEngCols;
    auto* head = dev<uint8_t>(head_bytes); fill(head, head_bytes);
    auto* eng = dev<uint8_t>(eng_bytes); fill(eng, eng_bytes);
    auto* head_scale = dev<float>(kV); { std::vector<float> v(kV, 1e-3f); CHECK_CUDA(cudaMemcpy(head_scale, v.data(), kV * 4, cudaMemcpyHostToDevice)); }
    auto *ar = dev<float>(8 * H), *y = dev<float>(8 * size_t(kV));
    auto* eng_out = dev<__nv_bfloat16>(8 * kEngRows);
    auto *eng_a = dev<uint8_t>(8 * kEngCols, 0x31), *eng_as = dev<uint8_t>(8 * kEngCols / 32, 119);

    const std::vector<const char*> names = {"A  stock", "B  +4 MiB wq_b tail", "C  +6 MiB wq_b tail", "E  K-prefix, 6144 rows", "A' stock"};
    std::vector<std::vector<double>> layer;
    std::vector<double> layer_noise, edge[2], edge_noise[2];
    failures = 0;
    for (const Cell& c : cells) {
        const int M = c.M;
        const bool pdl = pdl_epilogue::pdl_enabled_for_m(M);
        const unsigned unpack_ctas = std::min(48, (M * H / 8 + 255) / 256);
        std::printf("M=%d wait %.1f us, layer (stamp 1: wq_a + wkv done after the arrival, 2: wq_b done)\n", M, c.wait);
        layer.push_back(compare(M, L, 2, names, reps, [&](int a, int l) {
            const uint8_t *w = W + l * wl, *qb = w + kQa + kKv;
            const Span all = wq_b_raw_span(qb, 8192, 1280, 0, 8192, SIZE_MAX);
            W1Plan plan{{w, kQa}, {w + kQa, kKv}, {}};
            if (a == 1 || a == 2) plan = w1_tail_plan(plan.s0, plan.s1, span_tail(all, 1280, a == 1 ? size_t(4) << 20 : kW1TailBytes), {}, 4);
            if (a == 3) plan.s2 = early_work::pf_span(qb, 2048, 6144, 1280, 4u << 20);
            bg(size_t(24) << 20);
            moe_wait(M, l, c.wait, plan);
            auto* sc = (pdl_epilogue::PdlEpilogueScratch*)scr;
            CHECK_CUDA(M >= 4 ? pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(pdl, ctrl, ds, 0, h4, post, comb, pre, norm, h4o, rs, xo, afp, asc, sc, M, H, 1e-6f, S)
                              : pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(pdl, ctrl, ds, 0, nullptr, h4, post, comb, pre, norm, h4o, rs, xo, afp, asc, sc, M, H, 1e-6f, S));
            CHECK_CUDA(decode_fused::launch_fused_qkv_shard_mxfp8_p12(afp, asc, w, Wsc, w + kQa, Wsc, tx, M, 320, 128, H, 0, 0, S));
            signal_k<<<1, 1, 0, S>>>(ds, M, uint32_t(GpuDirectRingOp::ALLGATHER_BF16_1HOP), &st[l].wait_end);
            cudaEventRecord(e[3], S); cudaStreamWaitEvent(Sp, e[3], 0);
            land_k<<<1, 1, 0, Sp>>>(ctrl, ds, &st[l].wait_end, (unsigned long long)(c.ag * 1000));
            const Span w2 = wq_b_raw_span(qb, 8192, 1280, 0, 8192);
            ds41_ring_wait_peer_flags_1thread_kernel<<<1, 256, 0, S>>>(ctrl, size_t(M) * 896, 40000000u, 0ull, ds, w2.ptr, w2.bytes);
            CHECK_CUDA(decode_fused::launch_fused_qkv_post_norms_p12(ag, qr, kv, norm, pack::DTYPE_BF16, norm, pack::DTYPE_BF16, pos, fr, qfp, qsc, M, 1e-6f, S));
            CHECK_CUDA(decode_fused::launch_wq_b_rope_p12(qfp, qsc, qb, Wsc, qout, M, 8192, 1280, 0, pos, fr, S));
            stamp_k<<<1, 1, 0, S>>>(&st[l].cos_end);
            digest(qout, size_t(M) * 16384, acc + l); digest(tx, size_t(M) * 896, acc + l); digest(afp, size_t(M) * H, acc + l); digest(h4o, size_t(M) * 4 * H * 2, acc + l);
            bg(size_t(18) << 20);
        }));
        layer_noise.push_back(noise);
        if (!w1_tail_on(true, kAll, M)) continue;

        const std::vector<const char*> pair = {"A  stock", "B  DS41_L2PF_W1_WQB_TAIL", "A' stock"};
        std::printf("M=%d wait %.1f us, last layer -> INT8 LM head (stamp 2: head done)\n", M, c.wait);
        auto edge_front = [&](int a, int i, const W1Plan& stock, const W1Plan& hinted) {
            bg(size_t(24) << 20);
            moe_wait(M, i, c.wait, a == 1 ? hinted : stock);
            ds41_ring_unpack_bf16ag_vec_kernel<<<unpack_ctas, 256, 0, S>>>(ctrl, ar, nullptr, uint64_t(M) * H, 0ull, ds);
            stamp_k<<<1, 1, 0, S>>>(&st[i].wait_end);
        };
        edge[0].push_back(compare(M, kEdges, 1, pair, reps, [&](int a, int i) {
            edge_front(a, i, {}, {span_head({head, head_bytes}, H, kHeadHintBytes), {}, {}});
            if (!runtime::dspark_int8::launch_dspark_int8_head(h4, (const int8_t*)head, head_scale, y, M, kV, H, S)) CHECK_CUDA(cudaErrorInvalidValue);
            stamp_k<<<1, 1, 0, S>>>(&st[i].cos_end);
            digest(ar, size_t(M) * H * 4, acc + i); digest(y, size_t(M) * kV * 4, acc + i);
        })[1]);
        edge_noise[0].push_back(noise);

        std::printf("M=%d wait %.1f us, L0 -> layer 1 Engram, gap %.0f us (stamp 2: wq_a + wkv done)\n", M, c.wait, c.gap);
        edge[1].push_back(compare(M, kEdges, 1, pair, reps, [&](int a, int i) {
            const uint8_t* w = W + i * wl;
            const Span qa{w, kQa}, kvs{w + kQa, kKv};
            edge_front(a, i, {qa, kvs, {}}, w1_tail_plan(qa, kvs, {}, span_head({eng, eng_bytes}, kEngCols, kSpanCapBytes), 4));
            gap_prefetch_k<<<1, early_work::kPfThreads, 0, S>>>(early_work::pf_span(eng, 0, kEngRows, kEngCols, early_work::kL1GapBytes), (unsigned long long)(c.gap * 1000));
            decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 8, 2, 0><<<kEngRows / 32, 128, 0, S>>>(
                eng_a, eng_as, eng, Wsc, eng_out, M, kEngRows, kEngCols, 0, 0, kEngCols, kEngCols, 0, kEngRows, 0, 0);
            CHECK_CUDA(decode_fused::launch_fused_qkv_shard_mxfp8_p12(afp, asc, w, Wsc, w + kQa, Wsc, tx, M, 320, 128, H, 0, 0, S));
            stamp_k<<<1, 1, 0, S>>>(&st[i].cos_end);
            digest(eng_out, size_t(M) * kEngRows * 2, acc + i); digest(tx, size_t(M) * 896, acc + i);
        })[1]);
        edge_noise[1].push_back(noise);
    }

    // cells 2 and 3 are M = 5 and 6
    std::puts("\nVERDICT layer: GO >= 3.0 us/layer at M = 5 and 6 without a loss at M = 3, KILL < 2.0");
    const bool noisy = std::max(layer_noise[2], layer_noise[3]) > 1.0;
    for (int a = 1; a <= 3; ++a) {
        const double worst = std::min(layer[2][a], layer[3][a]), m3 = layer[0][a];
        const bool loss = m3 < -std::max(0.3, layer_noise[0]);
        std::printf("  %-22s M=5 %+.2f  M=6 %+.2f  M=3 %+.2f us/layer: %s\n", names[a], layer[2][a], layer[3][a], m3,
                    noisy ? "INCONCLUSIVE, A' - A is above 1 us" : worst < 2.0 ? "KILL" : loss ? "NO-GO, M = 3 loses" : worst >= 3.0 ? "GO" : "BETWEEN");
    }
    std::puts("VERDICT boundaries (once per step, mean over M = 4, 5, 6, 8): KILL < 5 us/step");
    for (int k = 0; k < 2; ++k) {
        double m = 0, n = 0;
        for (double x : edge[k]) m += x / edge[k].size();
        for (double x : edge_noise[k]) n = std::max(n, x);
        std::printf("  %-22s %+.2f us/step, worst A' - A %.2f: %s\n", k ? "L0 -> Engram" : "last layer -> LM head", m, n, n > 5 ? "INCONCLUSIVE" : m < 5 ? "KILL" : "KEEP");
    }
    if (failures) { std::printf("FAILED: %d arm(s) with different output\n", failures); return 3; }
    std::puts("PASS DS41_L2PF_W1_WQB_TAIL: outputs bit-identical in every arm (the verdicts above are separate)");
    return 0;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool w1 = argc > 1 && !std::strcmp(argv[1], "w1");
    const int reps = argc > 1 + w1 ? atoi(argv[1 + w1]) : w1 ? 41 : 15;
    if (reps < 1) { std::fprintf(stderr, "usage: %s [w1] [reps]\n", argv[0]); return 2; }
    Bench b;
    return w1 ? b.w1(reps) : b.bit16(reps);
}
