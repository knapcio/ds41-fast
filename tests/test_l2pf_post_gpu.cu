// tests/test_l2pf_post_gpu.cu — DS41_L2PF_WINDOWS bit 16 on one GB10 (no NIC, no model pack)
//
// The MoE AllReduce window (W1) at M = 17..32 with the production kernels, 40 layers in one captured graph:
//   bg read (routed MoE, 24 MiB) -> signal -> 2-wave wait (+ prefetch wq_a slice 1.64 MB, wq_b 8 MiB)
//   -> fused epilogue -> sharded wq_a+wkv GEMV -> q AllGather wait (8 us) -> post norms
//   -> wq_b + RoPE (10.5 MB) -> bg read (18 MiB)
// "post" arms attach the cursor and fork `l2pf_post_kernel` after the wait. Checks: every output
// byte equals the arm without it; every cursor is in range; the post kernel ends by the deadline,
// and returns at once when it starts after it ("late"). Prints the time saved per layer.
// argv: reps
#include "mhc_gpu_fixture.cuh"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_wormhole_roce.cuh"
#include "ds41_l2pf_post.cuh"
#include <cassert>
using namespace ds41;
using namespace ds41::comm;
namespace {
constexpr int L = 40;
constexpr size_t kQa = size_t(320) * 5120, kKv = size_t(128) * 5120, kQb = size_t(8192) * 1280, kCap = size_t(8) << 20;
using l2pf_windows::PostCursor; using l2pf_windows::PostSpans;
struct Stamp { unsigned long long sig, wait_end, cos_end, post_end; };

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
__global__ void stamp_k(unsigned long long* t) { *t = now(); }

__global__ void spin_k(unsigned ns) { const unsigned long long t = now(); while (now() < t + ns) {} }
template <class T> T* dev(size_t n, int b = 0) { T* p; CHECK_CUDA(cudaMalloc(&p, n * sizeof(T))); CHECK_CUDA(cudaMemset(p, b, n * sizeof(T))); return p; }
struct Arm { const char* name; bool pf; uint32_t post_ns, late_ns; };
double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
uint64_t fnv(const void* p, size_t n, uint64_t h) { auto* b = (const uint8_t*)p; for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull; return h; }
}
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const int reps = argc > 1 ? atoi(argv[1]) : 15;
    cudaStream_t S, Sp, Sq; for (auto* s : {&S, &Sp, &Sq}) CHECK_CUDA(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking));
    cudaEvent_t e[6]; for (auto& x : e) CHECK_CUDA(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
    GpuDirectRingControl* ctrl; CHECK_CUDA(cudaMallocHost(&ctrl, sizeof *ctrl));
    auto* ds = dev<GpuRingDevState>(1);
    constexpr int MX = 32, H = 5120;
    std::mt19937 rng(7);
    const size_t wl = kQa + kKv + kQb;
    std::vector<uint8_t> hw(wl); for (auto& b : hw) b = uint8_t((rng() & 0x80) | (rng() % 0x60));
    auto* W = dev<uint8_t>(wl * L); for (int l = 0; l < L; ++l) CHECK_CUDA(cudaMemcpy(W + l * wl, hw.data(), wl, cudaMemcpyHostToDevice));
    auto* Wsc = dev<uint8_t>(256 * 160, 119);
    const size_t pool = size_t(1) << 30; auto* P = dev<uint8_t>(pool, 3); auto* sink = dev<unsigned>(1);
    std::vector<__nv_bfloat16> xh(MX * 4 * H); for (auto& v : xh) v = __float2bfloat16((int(rng() % 8192) - 4096) / 4096.f);
    auto* h4 = dev<__nv_bfloat16>(xh.size()); CHECK_CUDA(cudaMemcpy(h4, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
    auto* h4o = dev<__nv_bfloat16>(xh.size()); auto* xo = dev<__nv_bfloat16>(MX * H);
    auto* norm = dev<__nv_bfloat16>(H); CHECK_CUDA(cudaMemcpy(norm, xh.data(), H * 2, cudaMemcpyHostToDevice));
    std::vector<float> fh(MX * 16, .25f);
    auto up = [&](float* p, size_t n) { CHECK_CUDA(cudaMemcpy(p, fh.data(), n * 4, cudaMemcpyHostToDevice)); };
    auto *post = dev<float>(MX * 4), *comb = dev<float>(MX * 16), *pre = dev<float>(MX * 4), *rs = dev<float>(MX), *rsin = dev<float>(MX);
    up(post, MX * 4); up(comb, MX * 16); up(pre, MX * 4); up(rsin, MX);
    auto *afp = dev<uint8_t>(MX * H), *asc = dev<uint8_t>(MX * 160);
    auto* scr = dev<uint8_t>(sizeof(pdl_epilogue::PdlEpilogueScratch));
    auto* tx = dev<__nv_bfloat16>(MX * 448); auto* ag = dev<__nv_bfloat16>(MX * 448 * 4); CHECK_CUDA(cudaMemcpy(ag, xh.data(), MX * 448 * 8, cudaMemcpyHostToDevice));
    auto* qr = dev<__nv_bfloat16>(MX * 1280); auto* kv = dev<__nv_bfloat16>(MX * 512); auto* qout = dev<__nv_bfloat16>(MX * 8192);
    auto *qfp = dev<uint8_t>(MX * 1280), *qsc = dev<uint8_t>(MX * 40); auto* pos = dev<int32_t>(MX); auto* fr = dev<float>(4096);
    { std::vector<float> f(4096); for (int i = 0; i < 4096; ++i) f[i] = 1.f / (1 + i); CHECK_CUDA(cudaMemcpy(fr, f.data(), 16384, cudaMemcpyHostToDevice)); }
    constexpr size_t kRx = size_t(2) << 20; uint8_t* rx; CHECK_CUDA(cudaMallocHost(&rx, 4 * kRx)); for (size_t i = 0; i < 2 * kRx; ++i) memcpy(rx + 2 * i, &xh[i % xh.size()], 2);
    auto* cur = dev<PostCursor>(L); auto* st = dev<Stamp>(L);

    const Arm arms[] = {{"no-pf", false, 0, 0}, {"v0.7.9", true, 0, 0}, {"v0.7.9-A2", true, 0, 0},
                        {"post16", true, 16000, 0}, {"post30", true, 30000, 0},
                        {"shipped", true, l2pf_windows::kPostBudgetNs, 0}, {"post80", true, 80000, 0},
                        {"late", true, l2pf_windows::kPostBudgetNs, 90000}
    };
    const int NA = sizeof(arms) / sizeof(arms[0]);
    int failures = 0;
    for (int M : {17, 24, 32}) for (int T : {4, 8, 15, 25}) {
        std::vector<cudaGraphExec_t> ex(NA);
        for (int a = 0; a < NA; ++a) {
            cudaGraph_t g; CHECK_CUDA(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal));
            size_t off = 0; auto bg = [&](size_t b) { if (off + b > pool) off = 0; bg_read<<<192, 256, 0, S>>>((const uint4*)(P + off), b / 16, sink); off += b; };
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
            GpuRingDevState d{}; d.direct_mr_enabled = 1; d.rx_capacity_bytes = kRx; d.self_rank = 0;
            for (uint32_t s = 0u; s < kGpuDirectRingSlots; ++s) { d.aux_buf[s] = rx; for (int p = 0; p < 3; ++p) d.rx_buf[s][p] = rx + (p + 1) * kRx; }
            CHECK_CUDA(cudaDeviceSynchronize());
            memset((void*)ctrl, 0, sizeof *ctrl); CHECK_CUDA(cudaMemcpy(ds, &d, sizeof d, cudaMemcpyHostToDevice));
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
