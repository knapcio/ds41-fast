// tests/test_prefill_dense_persist_gpu.cu — single-GB10 parity and timing of DS41_PREFILL_DENSE_PERSIST for
// one to four ranks, with 0, 2 and 4 SMs left free (DS41_PREFILL_DENSE_PERSIST_RESERVE_SMS).
//
//   make test-prefill-dense-persist-gpu
//   build/test_prefill_dense_persist_gpu [--reps N] [--quick] [--parity-only | --layer-only]
//
//   1. Parity: every output bit, and the bytes behind each output, against the production kernels.
//        token owner (CQSP-64), local rows x 64 heads: TP=4 with 4,096 rows and the halves 2,304 and 1,792,
//          TP=3 with 5,462 and 5,460 rows and the halves 3,072 and 2,390; wo_b sums as four or as three ranks do.
//          TP=2 with 8,192 rows.
//        head shards, all rows x this rank's heads: TP=4 with 16, TP=3 with 24, 24 and 16, TP=2 with 32 heads. One node
//          is the only shard: all 64 heads of 16,384 rows. Its FP32 wo_b is compared with cuBLASLt as well, which
//          prefill runs there by default.
//      Two kinds of data, positions from 0 and from 1,040,000 (long sine range reduction). The persistent wq_b has
//      no rotary embedding: its q is compared after a kernel that applies it with the function of the flash
//      attention kernels, then wq_b and flash attention are compared together (attention rounds a one-bit
//      difference in q away, so that alone is not enough). Tile counters must return to zero.
//   2. Registers per block: two persistent blocks must not fit on one SM, or the reserve would mean nothing.
//   3. Time per layer from a cold L2, interleaved with production.
//   4. Launch-to-done time of small high-priority kernels while each projection runs. The ring's wait, copy and
//      W2 kernels are such kernels: this is what the reserve is for.
//   5. One node: the kernels of a layer in the order of the server, from wq_a to the shared experts, in the buffers
//      they share there, without and with 13 MiB of L2 reserved for persisting data as prefill does, with the 16-head
//      and with the CQSP-64 flash attention. A kernel that wins alone can leave the L2 to the next one in a worse
//      state. The attention output and the input of the experts are compared as well.
//
// Exit code: 0 = pass, 1 = a difference or failure, 2 = usage, 3 = parity passed, but another process used the GPU.
#include "ds41_tp4_runtime.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_dense_persist.cuh"
#include "ds41_prefill_sp_a2a_kernels.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_superbatch.cuh"
#include "ds41_prefill_wob_canon4.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <functional>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "src/runtime/01_device_primitives.cuh"
#include "src/runtime/03_device_mem_mma.cuh"
#include "ds41_prefill_opt.cuh"  // namespaced by the runtime, like the files around it
#include "ds41_prefill_mhc_opt.cuh"
#include "src/runtime/06_norm_rope_quant.cuh"
#undef DS41_TP4_RUNTIME_TU

namespace pd = ds41::prefill_dense_p;
namespace po = ds41::prefill_attn_opt;
namespace cq = ds41::prefill_cqsp64;
namespace pk = ds41::prefill_p15k;
using bf16 = __nv_bfloat16;

#define CK(e) do { const cudaError_t r_ = (e); if (r_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(r_)); std::exit(1); } } while (0)

constexpr int H = kHiddenSize, QR = kQLoraRank, HD = kHeadDim, NQ = 32768, OM = 8192;
constexpr int BF = ds41::pack::DTYPE_BF16, F32 = ds41::pack::DTYPE_F32;
constexpr int kPages = 256;
constexpr size_t kGuard = 4096;                    // bytes behind every output, compared as well
constexpr int kReserve[] = {0, 2, 4};
constexpr int kMostRows = 16384;

// --- data -------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t mix(uint64_t i, uint32_t seed) {
    uint32_t x = uint32_t(i) * 2654435761u + seed * 1013904223u + uint32_t(i >> 32) * 77u;
    x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; return x ^ (x >> 16);
}
#define EACH(i, n) for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < (n); i += size_t(gridDim.x) * blockDim.x)
__device__ __forceinline__ float gauss(uint32_t x) {
    return sqrtf(-2.f * logf(((x & 0xFFFF) + 0.5f) / 65536.f)) * cosf(6.2831853f * (((x >> 16) + 0.5f) / 65536.f));
}
// kind 0: codes and scales as quantized activations have them. kind 1: every finite code, zero runs, wide scales.
__device__ __forceinline__ uint8_t code(size_t i, uint32_t seed, int kind) {
    const uint32_t x = mix(i, seed);
    if (kind == 0) { const __nv_fp8_e4m3 f(fmaxf(-448.f, fminf(448.f, 130.f * gauss(x)))); return *reinterpret_cast<const uint8_t*>(&f); }
    uint8_t b = uint8_t(x);
    if ((b & 0x7F) == 0x7F) b ^= 1;
    return (i >> 7) % 5 == 0 ? uint8_t(0) : b;
}
__device__ __forceinline__ uint8_t scale(size_t i, uint32_t seed, int kind) {
    const uint32_t x = mix(i, seed);
    return kind ? uint8_t(60 + x % 130) : uint8_t(119 + x % 9);
}
// Rows of `fp8` codes and `sc` scales; fp8 = 0: scales only, sc = 0: codes only.
__global__ void g_rows(uint8_t* d, size_t n, int fp8, int sc, uint32_t seed, int kind) {
    EACH(i, n) d[i] = int(i % size_t(fp8 + sc)) < fp8 ? code(i, seed, kind) : scale(i, seed, kind);
}
__global__ void g_bf16(bf16* d, size_t n, uint32_t seed, float sd) { EACH(i, n) d[i] = __float2bfloat16(sd * gauss(mix(i, seed))); }
__global__ void g_f32(float* d, size_t n, uint32_t seed, float lo, float hi) { EACH(i, n) d[i] = lo + (hi - lo) * ((mix(i, seed) >> 8) / 16777216.0f); }
// compressed KV rows: 256 bytes of FP4 pairs, then 32 block scales
__global__ void g_kv4(uint8_t* d, size_t n, uint32_t seed) { EACH(i, n) { const uint32_t x = mix(i, seed); d[i] = i % kKvEntryBytes < 256 ? uint8_t(x) : uint8_t(119 + x % 9); } }
__global__ void g_ndiff(const uint32_t* a, const uint32_t* b, size_t n, unsigned long long* c) {
    unsigned long long k = 0; EACH(i, n) k += a[i] != b[i]; if (k) atomicAdd(c, k);
}
// The rotary embedding as the flash attention kernels apply it to a q without one: same function, same factors.
__global__ void g_rope(bf16* q, const int32_t* pos, const float* freqs, int heads) {
    const int tid = threadIdx.x, lane = tid & 31;
    const float2 mine = ds41::prim::inv_rope_sincos(pos[blockIdx.x], freqs, lane);
    float2 sc[4];
    for (int j = 0; j < 4; ++j) sc[j] = ds41::prim::inv_rope_shfl(mine, (lane & 7) * 4 + j);
    for (int k = tid; k < heads * 8; k += 256) {
        uint4* p = reinterpret_cast<uint4*>(q + (size_t(blockIdx.x) * heads + (k >> 3)) * kHeadDim + kHeadDim - 64) + (k & 7);
        *p = ds41::prim::rope_u4(*p, sc);
    }
}
__global__ void g_round(const float* a, bf16* b, size_t n) { EACH(i, n) b[i] = __float2bfloat16_rn(a[i]); }
__global__ void g_touch(uint32_t* p, size_t n) { EACH(i, n) p[i] += 1u; }
__global__ void g_probe(int* p) { if (threadIdx.x == 0) p[blockIdx.x] += 1; }

cudaStream_t S, HP;
template <class T> struct Buf {
    T* p = nullptr; size_t n;
    explicit Buf(size_t c) : n(c) { CK(cudaMalloc(&p, c * sizeof(T) + kGuard)); CK(cudaMemset(p, 0, c * sizeof(T) + kGuard)); }
    Buf(const Buf&) = delete;
};
void fp8(Buf<uint8_t>& b, uint32_t s, int kind) { g_rows<<<512, 256, 0, S>>>(b.p, b.n, 1, 0, s, kind); }
void scl(Buf<uint8_t>& b, uint32_t s, int kind) { g_rows<<<512, 256, 0, S>>>(b.p, b.n, 0, 1, s, kind); }
void nrm(Buf<bf16>& b, uint32_t s, float sd) { g_bf16<<<512, 256, 0, S>>>(b.p, b.n, s, sd); }
void uni(Buf<float>& b, uint32_t s, float lo, float hi) { g_f32<<<64, 256, 0, S>>>(b.p, b.n, s, lo, hi); }
void put(void* d, const void* h, size_t bytes) { CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice)); }
void sync() { CK(cudaStreamSynchronize(S)); }

// --- comparison --------------------------------------------------------------------------------
struct Span { void *ref, *out; size_t bytes; const char* what; };
unsigned long long g_cmp = 0, g_bad = 0;
void clear(const std::vector<Span>& v) { for (const auto& s : v) CK(cudaMemsetAsync(s.out, 0x5A, s.bytes + kGuard, S)); }
void keep(const std::vector<Span>& v) { for (const auto& s : v) CK(cudaMemcpyAsync(s.ref, s.out, s.bytes + kGuard, cudaMemcpyDeviceToDevice, S)); }
void differ(const std::vector<Span>& v, const std::string& name) {
    static Buf<unsigned long long> c(1);
    for (const auto& s : v) {
        CK(cudaMemsetAsync(c.p, 0, 8, S));
        g_ndiff<<<256, 256, 0, S>>>(static_cast<const uint32_t*>(s.ref), static_cast<const uint32_t*>(s.out), (s.bytes + kGuard) / 4, c.p);
        unsigned long long k; CK(cudaMemcpyAsync(&k, c.p, 8, cudaMemcpyDeviceToHost, S)); sync();
        ++g_cmp; g_bad += k;
        if (k) std::printf("  DIFF %s, %s: %llu words\n", name.c_str(), s.what, k);
    }
}
bool gpu_shared() {                                // another process on the GPU makes a timing worthless
    FILE* f = popen("nvidia-smi --query-compute-apps=pid --format=csv,noheader", "r");
    if (!f) return true;
    int pid; bool other = false;
    while (std::fscanf(f, "%d", &pid) == 1) other |= pid != int(getpid());
    return pclose(f) != 0 || other;
}

int g_sms = 48;
Buf<int>* g_ctr = nullptr;
pd::Ctx ctx(int reserve) { return {g_ctr->p, pd::max_ctas(g_sms, reserve), pd::kAll}; }

// One projection: production (cx == nullptr) or persistent. Both write the same outputs.
struct Case {
    std::string name;
    std::vector<Span> outs;
    std::function<bool(const pd::Ctx* cx)> run;
};
void parity(const Case& c) {
    clear(c.outs);
    if (!c.run(nullptr)) { std::printf("  production %s did not run\n", c.name.c_str()); ++g_bad; return; }
    keep(c.outs);
    for (int r : kReserve) {
        const pd::Ctx cx = ctx(r);
        const std::string name = c.name + ", reserve " + std::to_string(r);
        clear(c.outs);
        if (!c.run(&cx)) { std::printf("  persistent %s did not run\n", name.c_str()); ++g_bad; continue; }
        CK(cudaGetLastError());
        differ(c.outs, name);
        int n[2]; CK(cudaMemcpyAsync(n, g_ctr->p, 8, cudaMemcpyDeviceToHost, S)); sync();
        if (n[0] || n[1]) { std::printf("  %s: tile counters not returned to zero\n", name.c_str()); ++g_bad; CK(cudaMemset(g_ctr->p, 0, g_ctr->n * 4)); }
    }
}

template <int MT, int NT, int KS, int ST, int OUT, int C4, int W, bool TS> void registers(const char* name) {
    cudaFuncAttributes a{};
    CK(cudaFuncGetAttributes(&a, pd::persist_kernel<MT, NT, KS, ST, OUT, C4, W, TS>));
    const int kb = (a.numRegs + 7) / 8 * 8 * 4 * W * 32 / 1024;
    std::printf("  %-26s %3d registers x %d threads = %3d of 256 KB, %d bytes of stack%s\n", name, a.numRegs, W * 32, kb, int(a.localSizeBytes),
                a.localSizeBytes ? "  <- SPILL" : "");
    if (kb <= 128) { std::printf("  %s: two blocks fit on one SM\n", name); ++g_bad; }
}

int run(int argc, char** argv) {
    bool parity_only = false, quick = false, layer_only = false; int reps = 11;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::max(3, std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--parity-only")) parity_only = true;
        else if (!std::strcmp(argv[i], "--layer-only")) layer_only = true;
        else { std::fprintf(stderr, "usage: %s [--reps N] [--quick] [--parity-only | --layer-only]\n", argv[0]); return 2; }
    }
    CK(cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, 0));
    int least = 0, greatest = 0; CK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    CK(cudaStreamCreateWithPriority(&S, cudaStreamNonBlocking, least));
    CK(cudaStreamCreateWithPriority(&HP, cudaStreamNonBlocking, greatest));
    const bool shared0 = gpu_shared();
    pd::init_kernel_attributes();
    ds41::prefill_tma::init_prefill_tma_kernel_attributes();

    // Inputs. A head shard multiplies all rows, a token owner its local rows by all heads.
    constexpr size_t MR = kMostRows, kOut = MR * NQ * 2;   // one node keeps all 64 heads of all rows
    Buf<int> ctr(pd::kCounterBytes / 4); g_ctr = &ctr;
    Buf<uint8_t> xh(MR * H), xhs(xh.n / 32), wqa(size_t(QR) * H), wqas(wqa.n / 1024), wkv(size_t(HD) * H), wkvs(wkv.n / 1024);
    Buf<uint8_t> xq(MR * QR), xqs(xq.n / 32), wqb(size_t(NQ) * QR), wqbs(wqb.n / 1024);
    Buf<uint8_t> xo(MR * NQ), xos(xo.n / 32), woa(size_t(OM) * 4096), woas(woa.n / 1024);
    Buf<uint8_t> xm(MR * OM), xms(xm.n / 32), wob(size_t(H) * OM), wobs(wob.n / 1024), rx(4 * ((MR + 3) / 4) * pd::kA2aRow);
    Buf<uint8_t> ra(kOut), oa(kOut), rb(MR * 1024), ob(MR * 1024);              // reference, output
    Buf<bf16> q0(MR * NQ), q1(q0.n);
    Buf<bf16> qin(MR * QR), kin(MR * HD), qn(QR), kn(HD), wscr(ds41::prefill_wob_canon4::kPersistScratchBytes / 2);
    Buf<float> qnf(QR), fr(32), sink(64);
    Buf<bf16> kraw(MR * HD), kbf(MR * HD), ring(size_t(128) * HD);
    Buf<uint8_t> kmx(MR * 528), pool(size_t(kPages) * 64 * kKvEntryBytes);
    Buf<int32_t> pos(MR), slot(MR), topk(MR * kIndexTopK), topn(MR), pt(4 * kPages);
    {
        std::vector<float> f(32); for (int i = 0; i < 32; ++i) f[i] = float(std::pow(10000.0, -i / 32.0));
        std::vector<int32_t> t(topk.n), n(MR), g(pt.n, 0);
        for (size_t m = 0; m < MR; ++m) { n[m] = m % 41 == 7 ? 77 : kIndexTopK; for (int k = 0; k < kIndexTopK; ++k) t[m * kIndexTopK + k] = int((m * 7 + k * 29) % (kPages * 64)); }
        for (int i = 0; i < kPages; ++i) g[i] = i;     // logical = physical rows
        put(fr.p, f.data(), 128); put(topk.p, t.data(), t.size() * 4); put(topn.p, n.data(), n.size() * 4); put(pt.p, g.data(), g.size() * 4);
    }
    int p0 = 0;
    const auto data = [&](int kind, int first_pos) {
        uint32_t s = 100 * kind + 1;
        for (auto* b : {&xh, &wqa, &wkv, &xq, &wqb, &xo, &woa, &xm, &wob}) fp8(*b, s++, kind);
        for (auto* b : {&xhs, &wqas, &wkvs, &xqs, &wqbs, &xos, &woas, &xms, &wobs}) scl(*b, s++, kind);
        g_rows<<<512, 256, 0, S>>>(rx.p, rx.n, pd::kA2aFp8, pd::kA2aRow - pd::kA2aFp8, s++, kind);
        nrm(qin, s++, kind ? 40.f : 0.5f); nrm(kin, s++, kind ? 40.f : 0.5f); nrm(qn, s++, 1.f); nrm(kn, s++, 1.f); uni(qnf, s++, 0.25f, 1.25f);
        nrm(kraw, s++, 0.5f); nrm(ring, s++, 0.05f); g_kv4<<<512, 256, 0, S>>>(pool.p, pool.n, s++); uni(sink, s++, -1.f, 1.f);
        p0 = first_pos;
        std::vector<int32_t> v(pos.n); for (size_t i = 0; i < v.size(); ++i) v[i] = p0 + int(i);
        sync(); put(pos.p, v.data(), v.size() * 4);
        cq::rt_kv_win_norm_rope_mxfp8_emit_kernel<<<int(MR), 256, 0, S>>>(kraw.p, kn.p, BF, pos.p, fr.p, kmx.p, nullptr, int(MR), kRmsNormEps);
        sync();
    };
    bf16* const obf = reinterpret_cast<bf16*>(oa.p);
    bf16* const obf2 = reinterpret_cast<bf16*>(ob.p);
    const float attn_scale = 1.0f / std::sqrt(float(HD));

    // --- token owner: M local rows, all 64 heads. The rows are the second rank's, so windows reach back into the first's.
    const auto tag = [](const char* what, int world, int M) { return std::string(what) + ", TP=" + std::to_string(world) + ", " + std::to_string(M) + " rows"; };
    const auto c_qkv = [&](int world, int M) { return Case{tag("wq_a + wkv", world, M),
        {{ra.p, oa.p, size_t(M) * QR * 2, "wq_a"}, {rb.p, ob.p, size_t(M) * HD * 2, "wkv"}},
        [=, &xh, &xhs, &wqa, &wqas, &wkv, &wkvs](const pd::Ctx* cx) {
            return cx ? pd::try_wq_a_wkv(*cx, xh.p, xhs.p, wqa.p, wqas.p, obf, QR, wkv.p, wkvs.p, obf2, HD, M, H, S)
                      : po::launch_prefill_wq_a_wkv_fused(xh.p, xhs.p, wqa.p, wqas.p, obf, QR, wkv.p, wkvs.p, obf2, HD, M, H, S) == cudaSuccess; }}; };
    const auto c_norm = [&](int world, int M, bool f32w) {
        const int32_t* const at = pos.p + (world == 1 ? 0 : M);   // one node has no second rank
        const size_t kv = size_t(M) * QR + kGuard;
        return Case{tag(f32w ? "norms (F32 weights)" : "norms", world, M),
            {{ra.p, oa.p, size_t(M) * QR, "q fp8"}, {rb.p, ob.p, size_t(M) * QR / 32, "q scale"}, {ra.p + kv, oa.p + kv, size_t(M) * 528, "kv rows"}},
            [=, &qin, &kin, &qnf, &qn, &kn, &fr, &oa, &ob](const pd::Ctx* cx) {
                const void* w = f32w ? static_cast<const void*>(qnf.p) : qn.p; const uint32_t dt = f32w ? F32 : BF;
                if (cx) {
                    if (!pd::norms_ok(*cx, M, {qin.p, kin.p, w})) return false;
                    return pd::launch_q_norm(qin.p, w, dt, oa.p, ob.p, M, kRmsNormEps, S) == cudaSuccess &&
                           pd::launch_kv_norm(kin.p, w, dt, at, fr.p, oa.p + kv, M, kRmsNormEps, S) == cudaSuccess;
                }
                rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<false><<<M, 256, 0, S>>>(qin.p, w, dt, oa.p, ob.p, M, QR, kRmsNormEps);
                cq::rt_kv_win_norm_rope_mxfp8_emit_kernel<<<M, 256, 0, S>>>(kin.p, w, dt, at, fr.p, oa.p + kv, nullptr, M, kRmsNormEps);
                return cudaPeekAtLastError() == cudaSuccess; }}; };
    const auto c_woa = [&](int world, int M) { return Case{tag("wo_a, 8 groups", world, M),
        {{ra.p, oa.p, size_t(M) * OM, "fp8"}, {rb.p, ob.p, size_t(M) * OM / 32, "scale"}},
        [=, &xo, &xos, &woa, &woas, &oa, &ob](const pd::Ctx* cx) {
            return cx ? pd::try_wo_a(*cx, xo.p, xos.p, woa.p, woas.p, oa.p, ob.p, M, 1024, 4096, 8, 0, OM, OM / 32, S)
                      : po::launch_prefill_wo_a_quant(xo.p, xos.p, woa.p, woas.p, oa.p, ob.p, M, 1024, 4096, 8, NQ, 4096, OM, 1024, 0, 1024, S) == cudaSuccess; }}; };
    const auto c_wob = [&](int world, int M) { return Case{tag("wo_b", world, M), {{ra.p, oa.p, size_t(M) * H * 2, "bf16"}},
        [=, &xm, &xms, &wob, &wobs, &wscr](const pd::Ctx* cx) {
            if (cx) return pd::try_wo_b(*cx, world, xm.p, xms.p, wob.p, wobs.p, obf, M, H, S);
            ds41::prefill_wob_canon4::launch_prefill_wob_contig_for_world(world, xm.p, xms.p, wob.p, wobs.p, obf, M, H, reinterpret_cast<float*>(wscr.p), S);
            return cudaPeekAtLastError() == cudaSuccess; }}; };
    // wq_b and flash attention together: only their product is comparable, because the RoPE moves between them.
    // plan 0: sliding window (HalfRegQ), 1: + CSA2 (HalfRegQ), 2: + CSA2, one row per block, 3: the same through page tables.
    enum { kSwa, kCsa2, kCsa2V0, kCsa2Pages };
    const char* const plans[] = {"SWA", "SWA + CSA2", "SWA + CSA2, V0", "SWA + CSA2, V0 with page tables"};
    const auto wqb64 = [&](const pd::Ctx* cx, bf16* q, int M) {
        return cx ? pd::try_wq_b_no_rope(*cx, xq.p, xqs.p, wqb.p, wqbs.p, q, M, NQ, QR, 0, S)
                  : po::launch_prefill_wq_b_rope_fused(xq.p, xqs.p, wqb.p, wqbs.p, q, pos.p + M, fr.p, M, NQ, QR, 0, S) == cudaSuccess; };
    const auto c_wqb = [&](int world, int M) { return Case{tag("wq_b with RoPE", world, M), {{ra.p, oa.p, size_t(M) * NQ * 2, "q"}},
        [=, &pos, &fr](const pd::Ctx* cx) {
            if (!wqb64(cx, obf, M)) return false;
            if (cx) g_rope<<<M, 256, 0, S>>>(obf, pos.p + M, fr.p, NQ / HD);
            return cudaPeekAtLastError() == cudaSuccess; }}; };
    const auto flash64 = [&](const bf16* q, int M, int plan, bool rope_q) {
        const bool swa = cq::env_cqsp64_swa_bf16_reuse();
        if (swa) cq::prepare_swa_bf16(kmx.p, kbf.p, M, M, S);
        return cq::launch_prefill_csa2_flash_attn_cqsp64(q, kmx.p, nullptr, ring.p, nullptr, pool.p, pt.p, topk.p, topn.p,
            slot.p, pos.p + M, sink.p, F32, fr.p, nullptr, oa.p, ob.p, attn_scale, M, 0, 1, plan ? 0 : -1, plan ? 2 : 0, kPages, S,
            plan >= kCsa2V0 ? 1 : 0, p0, plan == kSwa || plan == kCsa2Pages ? nullptr : topk.p, 2, swa ? kbf.p : nullptr, rope_q) == cudaSuccess; };
    const auto c_flash = [&](int world, int M, int plan) { return Case{tag("wq_b + flash", world, M) + ", " + plans[plan],
        {{ra.p, oa.p, size_t(M) * NQ, "o fp8"}, {rb.p, ob.p, size_t(M) * NQ / 32, "o scale"}},
        [=, &q0, &q1](const pd::Ctx* cx) { bf16* q = cx ? q1.p : q0.p; return wqb64(cx, q, M) && flash64(q, M, plan, cx != nullptr); }}; };

    // --- head shard: all M rows, the rank's heads, weights at the rank's offset in the full tensors
    const auto stag = [&](const char* what, int world, int rank, int M) { return tag(what, world, M) + ", rank " + std::to_string(rank); };
    const auto shard_wqb = [&](const pd::Ctx* cx, bf16* q, const ds41::tp::AttnShard& a, int M) {
        return cx ? pd::try_wq_b_no_rope(*cx, xq.p, xqs.p, wqb.p, wqbs.p, q, M, a.q_rows, QR, a.q_first, S)
                  : po::launch_prefill_wq_b_rope_fused(xq.p, xqs.p, wqb.p, wqbs.p, q, pos.p, fr.p, M, a.q_rows, QR, a.q_first, S) == cudaSuccess; };
    const auto s_wqb = [&](int world, int rank, int M) {
        const auto a = ds41::tp::attn_shard(rank, world);
        return Case{stag("wq_b with RoPE", world, rank, M) + ", " + std::to_string(a.heads) + " heads", {{ra.p, oa.p, size_t(M) * a.q_rows * 2, "q"}},
            [=, &pos, &fr](const pd::Ctx* cx) {
                if (!shard_wqb(cx, obf, a, M)) return false;
                if (cx) g_rope<<<M, 256, 0, S>>>(obf, pos.p, fr.p, a.heads);
                return cudaPeekAtLastError() == cudaSuccess; }}; };
    const auto s_flash = [&](int world, int rank, int M, bool csa2, bool phys) {
        const auto a = ds41::tp::attn_shard(rank, world);
        return Case{stag("wq_b + flash", world, rank, M) + ", " + std::to_string(a.heads) + " heads" + (csa2 ? phys ? ", CSA2" : ", CSA2 with page tables" : ""),
            {{ra.p, oa.p, size_t(M) * a.q_rows, "o fp8"}, {rb.p, ob.p, size_t(M) * a.q_rows / 32, "o scale"}},
            [=, &q0, &q1, &kraw, &ring, &pool, &pt, &topk, &topn, &slot, &pos, &sink, &fr, &oa, &ob, &p0](const pd::Ctx* cx) {
                bf16* q = cx ? q1.p : q0.p;
                return shard_wqb(cx, q, a, M) && pk::launch_p15k_csa2_flash_attn_opt(q, kraw.p, ring.p, nullptr, pool.p, pt.p, topk.p, topn.p,
                    slot.p, pos.p, sink.p, F32, fr.p, nullptr, oa.p, ob.p, attn_scale, M, a.heads, a.head_first, 0, 1, csa2 ? 0 : -1, csa2 ? 2 : 0,
                    kPages, S, p0, phys ? topk.p : nullptr, cx != nullptr) == cudaSuccess; }}; };
    const auto s_woa = [&](int world, int rank, int M) {
        const auto a = ds41::tp::attn_shard(rank, world);
        const int stride = (M + 3) / 4;
        if (world == 4) return Case{stag("wo_a into the all-to-all buffer", world, rank, M), {{ra.p, oa.p, size_t(4) * stride * pd::kA2aRow, "rows"}},
            [=, &xo, &xos, &woa, &woas, &oa](const pd::Ctx* cx) {
                return cx ? pd::try_wo_a_a2a(*cx, xo.p, xos.p, woa.p, woas.p, oa.p, M, stride, a.o_mid_first, S)
                          : pk::launch_p15k_wo_a_quant_sp_a2a(xo.p, xos.p, woa.p, woas.p, oa.p, M, stride, 1024, 4096, 2, OM, 4096, a.o_mid_first, 1024, S) == cudaSuccess; }};
        return Case{stag("wo_a", world, rank, M) + ", " + std::to_string(a.groups) + " groups",
            {{ra.p, oa.p, size_t(M) * a.o_mid, "fp8"}, {rb.p, ob.p, size_t(M) * a.o_mid / 32, "scale"}},
            [=, &xo, &xos, &woa, &woas, &oa, &ob](const pd::Ctx* cx) {
                return cx ? pd::try_wo_a(*cx, xo.p, xos.p, woa.p, woas.p, oa.p, ob.p, M, 1024, 4096, a.groups, a.o_mid_first, a.o_mid, a.o_mid / 32, S)
                          : po::launch_prefill_wo_a_quant(xo.p, xos.p, woa.p, woas.p, oa.p, ob.p, M, 1024, 4096, a.groups, a.groups * 4096, 4096,
                                                          a.o_mid, 1024, a.o_mid_first, 1024, S) == cudaSuccess; }}; };
    const auto s_wob = [&](int world, int rank, int M) {
        const auto a = ds41::tp::attn_shard(rank, world);
        if (world == 4) {
            const int stride = (M + 3) / 4, rows = std::min(stride, M - rank * stride);
            return Case{stag("wo_b from the all-to-all buffer", world, rank, M), {{ra.p, oa.p, size_t(rows) * H * 2, "bf16"}},
                [=, &rx, &wob, &wobs](const pd::Ctx* cx) {
                    return cx ? pd::try_wo_b_a2a(*cx, rx.p, wob.p, wobs.p, obf, rows, stride, H, S)
                              : pk::launch_p15k_wo_b_sp_a2a_64x128_k128(rx.p, wob.p, wobs.p, obf, rows, stride, H, S) == cudaSuccess; }};
        }
        return Case{stag("wo_b, FP32 partial", world, rank, M) + ", " + std::to_string(a.o_mid) + " columns", {{ra.p, oa.p, size_t(M) * H * 4, "f32"}},
            [=, &xm, &xms, &wob, &wobs, &oa](const pd::Ctx* cx) {
                if (cx) return pd::try_wo_b_partial(*cx, xm.p, xms.p, wob.p, wobs.p, reinterpret_cast<float*>(oa.p), M, H, a.o_mid, a.o_mid_first, OM, S);
                rt_prefill_linear_mxfp8_64x128_k128_kernel<false, false><<<dim3((H + 127) / 128, (M + 63) / 64), 256, 0, S>>>(
                    xm.p, xms.p, wob.p, wobs.p, oa.p, M, H, a.o_mid, 0, a.o_mid_first, OM, a.o_mid, 0, H, 0, 0, nullptr, nullptr, false);
                return cudaPeekAtLastError() == cudaSuccess; }}; };
    // The wo_b of one node as prefill runs it: cuBLASLt, or the kernel above without the library.
    const auto wob_clt = [&](int M) {
        bool fatal = false; cudaError_t e = cudaSuccess;
        return ds41::prefill_sb::launch_prefill_rowsplit_mxfp8(xm.p, xms.p, wob.p, wobs.p, oa.p, false, M, H, OM, 0, S,
            ds41::prefill_sb::frozen_rowsplit_config(), false, &fatal, &e, true); };
    const auto s_wob_clt = [&](int M) { return Case{tag("wo_b against cuBLASLt", 1, M), {{ra.p, oa.p, size_t(M) * H * 4, "f32"}},
        [=, &xm, &xms, &wob, &wobs, &oa](const pd::Ctx* cx) {
            return cx ? pd::try_wo_b_partial(*cx, xm.p, xms.p, wob.p, wobs.p, reinterpret_cast<float*>(oa.p), M, H, OM, 0, OM, S) : wob_clt(M); }}; };
    // The same rounded to BF16, for a reader that would round it anyway.
    const auto s_wob_bf16 = [&](int M) { return Case{tag("wo_b, BF16", 1, M), {{ra.p, oa.p, size_t(M) * H * 2, "bf16"}},
        [=, &xm, &xms, &wob, &wobs, &q1](const pd::Ctx* cx) {
            if (cx) return pd::try_wo_b_partial(*cx, xm.p, xms.p, wob.p, wobs.p, obf, M, H, OM, 0, OM, S, true);
            float* const f = reinterpret_cast<float*>(q1.p);
            rt_prefill_linear_mxfp8_64x128_k128_kernel<false, false><<<dim3((H + 127) / 128, (M + 63) / 64), 256, 0, S>>>(
                xm.p, xms.p, wob.p, wobs.p, f, M, H, OM, 0, 0, OM, OM, 0, H, 0, 0, nullptr, nullptr, false);
            g_round<<<512, 256, 0, S>>>(f, obf, size_t(M) * H);
            return cudaPeekAtLastError() == cudaSuccess; }}; };

    // 1. Parity.
    struct Rows { int world; std::vector<int> local, all; };
    const std::vector<Rows> sizes = quick ? std::vector<Rows>{{4, {4096}, {4096}}, {3, {5462, 5460}, {4096}}, {2, {4096}, {4096}}, {1, {}, {4096}}}
        : std::vector<Rows>{{4, {4096, 2304, 1792, 1761, 512}, {16384, 4093}}, {3, {5462, 5460, 3072, 2390, 2389, 513}, {16384, 4093}},
                            {2, {8192, 8190}, {16384, 4093}}, {1, {}, {16384, 15873, 4093, 513}}};
    const auto t0 = std::chrono::steady_clock::now();
    for (int kind = 0; kind < 2 && !layer_only; ++kind) {
        data(kind, kind ? 1040000 : 0);
        sync(); ds41::prefill_sb::sb_cublaslt_state().clear_stream(S);   // it keeps a copy of the weight scales it has seen
        for (const auto& z : sizes) {
            const unsigned long long cmp = g_cmp, bad = g_bad;
            for (int M : z.local) {
                parity(c_qkv(z.world, M));
                for (bool f : {false, true}) parity(c_norm(z.world, M, f));
                parity(c_woa(z.world, M));
                parity(c_wob(z.world, M));
                parity(c_wqb(z.world, M));
                for (int plan : {int(kSwa), int(kCsa2), int(kCsa2V0), int(kCsa2Pages)}) parity(c_flash(z.world, M, plan));
            }
            if (!z.local.empty()) std::printf("TP=%d token owner, data %d, positions from %d: %llu comparisons, %llu differing words or failures\n", z.world, kind, p0, g_cmp - cmp, g_bad - bad);
            const unsigned long long cmp2 = g_cmp, bad2 = g_bad;
            if (z.world == 1) for (int M : z.all) {
                parity(c_qkv(1, M));
                for (bool f : {false, true}) parity(c_norm(1, M, f));
                parity(s_wob_bf16(M));
                if (wob_clt(M)) parity(s_wob_clt(M));
                else std::printf("  cuBLASLt does not run here: %d rows of wo_b compared with the K128 kernel only\n", M);
            }
            for (int M : z.all) for (int rank = 0; rank < z.world; ++rank) {
                parity(s_wqb(z.world, rank, M));
                parity(s_flash(z.world, rank, M, false, false));
                parity(s_flash(z.world, rank, M, true, rank % 2 == 0));
                parity(s_woa(z.world, rank, M));
                parity(s_wob(z.world, rank, M));
            }
            std::printf("TP=%d head shards, data %d, positions from %d: %llu comparisons, %llu differing words or failures\n", z.world, kind, p0, g_cmp - cmp2, g_bad - bad2);
            std::fflush(stdout);
        }
    }

    // 2. Registers.
    if (!layer_only) {
    std::printf("Persistent blocks (one per SM, at most %d - reserve):\n", g_sms);
    registers<192, 128, 128, 2, pd::kBf16, pd::kPlain, 12, true>("wq_a + wkv");
    registers<128, 256, 128, 2, pd::kBf16, pd::kPlain, 8, true>("wq_b");
    registers<128, 256, 128, 2, pd::kQuant, pd::kPlain, 8, true>("wo_a");
    registers<128, 128, 128, 3, pd::kBf16, pd::kFour, 8, false>("wo_b, TP=4");
    registers<128, 128, 128, 3, pd::kBf16, pd::kFourA2a, 8, false>("wo_b, TP=4 all-to-all");
    registers<128, 128, 128, 3, pd::kBf16, pd::kThree, 8, false>("wo_b, TP=3");
    registers<128, 128, 128, 3, pd::kBf16, pd::kTwo, 8, false>("wo_b, TP=2");
    registers<128, 256, 128, 2, pd::kF32, pd::kPlain, 8, true>("wo_b, one rank's FP32");
    std::printf("PARITY %s: 0-ULP over %llu comparisons at reserve 0, 2 and 4, %llu differing words or failures, %.1f s\n\n", g_bad ? "FAIL" : "PASS", g_cmp, g_bad,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::fflush(stdout);
    }
    if (parity_only || g_bad) return g_bad ? 1 : 0;

    // 3. Time per layer.
    data(0, 0);
    Buf<uint8_t> fl(size_t(64) << 20);
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    constexpr int NV = 1 + int(sizeof kReserve / sizeof *kReserve);
    const auto median = [](std::vector<float>& v) { std::sort(v.begin(), v.end()); return double(v[v.size() / 2]); };
    const auto timed = [&](const std::function<bool(int v)>& f, double (&ms)[NV]) {   // v 0 = production, then kReserve
        std::vector<float> t[NV];
        for (int r = 0; r <= reps; ++r) for (int i = 0; i < NV; ++i) {
            const int v = r & 1 ? NV - 1 - i : i;
            CK(cudaMemsetAsync(fl.p, r, fl.n, S)); CK(cudaEventRecord(e0, S));
            if (!f(v)) { std::printf("a timed kernel did not run\n"); std::exit(1); }
            CK(cudaEventRecord(e1, S)); CK(cudaEventSynchronize(e1));
            float x; CK(cudaEventElapsedTime(&x, e0, e1)); if (r) t[v].push_back(x);
        }
        for (int v = 0; v < NV; ++v) ms[v] = median(t[v]);
    };
    if (!layer_only) {
    std::printf("Median ms per layer, cold L2, %d runs. The norms and flash attention do not depend on the reserve.\n", reps);
    std::printf("  %-34s %10s %10s %10s %10s\n", "", "production", "reserve 0", "reserve 2", "reserve 4");
    for (const auto& z : {Rows{4, {4096, 2304, 1792}, {}}, Rows{3, {5462, 5460, 3072, 2390}, {}}, Rows{2, {8192}, {}}}) for (int M : z.local) {
        double sum[NV] = {}, ms[NV];
        const auto line = [&](const char* name, const std::function<bool(int)>& f, bool add) {
            timed(f, ms); std::printf("  %-34s %10.3f %10.3f %10.3f %10.3f\n", name, ms[0], ms[1], ms[2], ms[3]);
            if (add) for (int v = 0; v < NV; ++v) sum[v] += ms[v]; };
        const auto of = [&](const Case& c) { return [&c](int v) { if (!v) return c.run(nullptr); const pd::Ctx cx = ctx(kReserve[v - 1]); return c.run(&cx); }; };
        std::printf(" TP=%d, %d local rows\n", z.world, M);
        const Case a = c_qkv(z.world, M), n = c_norm(z.world, M, false), oA = c_woa(z.world, M), oB = c_wob(z.world, M);
        line("wq_a + wkv (stage 2)", of(a), false);
        line("norms (32)", of(n), true);
        line("wq_b (4)", [&](int v) { if (!v) return wqb64(nullptr, q0.p, M); const pd::Ctx cx = ctx(kReserve[v - 1]); return wqb64(&cx, q1.p, M); }, true);
        if (!wqb64(nullptr, q0.p, M)) return 1;
        const pd::Ctx c2 = ctx(2); if (!wqb64(&c2, q1.p, M)) return 1;
        for (int plan : {int(kCsa2), int(kCsa2V0)}) line(plan == kCsa2 ? "flash attention, CSA2 (4)" : "flash attention, CSA2 V0", [&](int v) { return flash64(v ? q1.p : q0.p, M, plan, v != 0); }, plan == kCsa2);
        line("wo_a (8)", of(oA), true);
        line("wo_b (16)", of(oB), true);
        std::printf("  %-34s %10.3f %10.3f %10.3f %10.3f   saved %.3f / %.3f / %.3f\n", "sum for DS41_..._PERSIST=60", sum[0], sum[1], sum[2], sum[3],
                    sum[0] - sum[1], sum[0] - sum[2], sum[0] - sum[3]);
        std::fflush(stdout);
    }

    for (int M : {16384, 4096, 1025}) {      // one node: all heads of all rows
        double sum[NV] = {}, ms[NV];
        const auto line = [&](const char* name, const std::function<bool(int)>& f) {
            timed(f, ms); std::printf("  %-34s %10.3f %10.3f %10.3f %10.3f\n", name, ms[0], ms[1], ms[2], ms[3]);
            for (int v = 0; v < NV; ++v) sum[v] += ms[v]; };
        const auto of = [&](const Case& c) { return [&c](int v) { if (!v) return c.run(nullptr); const pd::Ctx cx = ctx(kReserve[v - 1]); return c.run(&cx); }; };
        const auto a = ds41::tp::attn_shard(0, 1);
        std::printf(" TP=1, %d rows\n", M);
        const Case k = c_qkv(1, M), oA = s_woa(1, 0, M), oB = wob_clt(M) ? s_wob_clt(M) : s_wob(1, 0, M);
        line("wq_a + wkv (2)", of(k));
        line("q_norm (32)", [&](int v) {
            if (v) return pd::launch_q_norm(qin.p, qn.p, BF, oa.p, ob.p, M, kRmsNormEps, S) == cudaSuccess;
            rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<M, 256, 0, S>>>(qin.p, qn.p, BF, oa.p, ob.p, M, QR, kRmsNormEps);
            return cudaPeekAtLastError() == cudaSuccess; });
        line("wq_b (4)", [&](int v) { if (!v) return shard_wqb(nullptr, q0.p, a, M); const pd::Ctx cx = ctx(kReserve[v - 1]); return shard_wqb(&cx, q1.p, a, M); });
        if (!shard_wqb(nullptr, q0.p, a, M)) return 1;
        const pd::Ctx c2 = ctx(2); if (!shard_wqb(&c2, q1.p, a, M)) return 1;
        line("flash attention, CSA2 (4)", [&](int v) {
            return pk::launch_p15k_csa2_flash_attn_opt(v ? q1.p : q0.p, kraw.p, ring.p, nullptr, pool.p, pt.p, topk.p, topn.p, slot.p, pos.p, sink.p, F32,
                fr.p, nullptr, oa.p, ob.p, attn_scale, M, a.heads, 0, 0, 1, 0, 2, kPages, S, p0, topk.p, v != 0) == cudaSuccess; });
        line("wo_a (8)", of(oA));
        line("wo_b (16)", of(oB));
        line("wo_b, BF16 (not in the sum)", [&](int v) { const pd::Ctx cx = ctx(kReserve[v ? v - 1 : 0]);
            return v ? pd::try_wo_b_partial(cx, xm.p, xms.p, wob.p, wobs.p, obf, M, H, OM, 0, OM, S, true) : wob_clt(M); });
        for (int v = 0; v < NV; ++v) sum[v] -= ms[v];
        std::printf("  %-34s %10.3f %10.3f %10.3f %10.3f   saved %.3f / %.3f / %.3f\n", "sum for DS41_..._PERSIST=62", sum[0], sum[1], sum[2], sum[3],
                    sum[0] - sum[1], sum[0] - sum[2], sum[0] - sum[3]);
        std::fflush(stdout);
    }

    // 4. How long a small high-priority kernel waits while the compute stream is busy with one projection.
    Buf<int> pr(48);
    const auto shot = [&](int blocks) {
        const auto c0 = std::chrono::steady_clock::now();
        g_probe<<<blocks, 32, 0, HP>>>(pr.p); CK(cudaStreamSynchronize(HP));
        return std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - c0).count(); };
    const auto stats = [](std::vector<float>& t) { std::sort(t.begin(), t.end()); return t.empty() ? std::pair<double, double>{0, 0} : std::pair<double, double>{t[t.size() / 2], t[t.size() * 95 / 100]}; };
    std::printf("\nLaunch-to-done time of a high-priority kernel, us, median / 95th percentile\n");
    for (int blocks : {2, 48}) {
        std::vector<float> idle; for (int i = 0; i < 300; ++i) idle.push_back(shot(blocks));
        const auto q = stats(idle);
        std::printf(" %d blocks, idle GPU %.1f / %.1f\n  %-28s %17s %17s %17s %17s\n", blocks, q.first, q.second, "", "production", "reserve 0", "reserve 2", "reserve 4");
        for (int world : {4, 3}) {
            const int M = world == 4 ? 4096 : 5462;
            const Case oA = c_woa(world, M), oB = c_wob(world, M);
            const auto busy = [&](const char* name, const std::function<bool(const pd::Ctx*)>& f) {
                std::printf("  TP=%d %-23s", world, name);
                for (int v = 0; v < NV; ++v) {
                    const pd::Ctx cx = ctx(v ? kReserve[v - 1] : 0);
                    std::vector<float> t;
                    for (int r = 0; r < 4; ++r) {
                        for (int i = 0; i < 12; ++i) f(v ? &cx : nullptr);
                        CK(cudaEventRecord(e1, S));
                        for (int i = 0; i < 400; ++i) { const float us = shot(blocks); if (cudaEventQuery(e1) == cudaSuccess && i > 3) break; if (i) t.push_back(us); }
                        sync();
                    }
                    const auto w = stats(t); std::printf(" %8.1f /%7.1f", w.first, w.second);
                }
                std::printf("\n"); };
            busy("wq_b", [&](const pd::Ctx* cx) { return wqb64(cx, cx ? q1.p : q0.p, M); });
            busy("wo_a", oA.run);
            busy("wo_b", oB.run);
        }
    }
    }

    // 5. One node, a layer as the server runs it.
    {
        Buf<uint8_t> act(MR * NQ), act_sc(act.n / 32), mid(MR * OM), mid_sc(mid.n / 32), w1(size_t(2304) * H), w1s(w1.n / 1024), w3(w1.n), w3s(w1s.n), w2(w1.n), w2s(w1s.n), moe(MR * 2304), moe_sc(moe.n / 32);
        Buf<bf16> qr(MR * QR), kv(MR * HD), h4(MR * 4 * H), h4b(h4.n), xn(MR * H), hn(H), gate(size_t(kNumRoutedExperts) * H);
        Buf<float> sub(MR * H), post(MR * 4), comb(MR * 16), pre(MR * 4), hc(size_t(24) * 4 * H), mix(MR * 24), sub0(sub.n), score(MR * kNumRoutedExperts), shared(sub.n);
        Buf<uint8_t> act0(MR * H);
        Buf<uint32_t> band(size_t(13) << 18);
        fp8(w1, 901, 0); fp8(w3, 902, 0); scl(w1s, 903, 0); scl(w3s, 904, 0); nrm(h4, 905, 0.5f); nrm(hn, 906, 1.f); fp8(w2, 911, 0); scl(w2s, 912, 0); nrm(gate, 913, 0.02f);
        uni(post, 907, 0.f, 1.f); uni(comb, 908, 0.f, 0.5f); uni(pre, 909, 0.f, 1.f); uni(hc, 910, -0.02f, 0.02f); sync();
        bool blocks64 = false;     // flash attention: a block per 16 heads, or CQSP-64 with all 64 heads in one block
        struct Step { const char* name; std::function<bool(const pd::Ctx&, int)> run; };
        const std::vector<Step> steps = {
            {"wq_a + wkv", [&](const pd::Ctx& c, int M) {
                return pd::try_wq_a_wkv(c, act.p, act_sc.p, wqa.p, wqas.p, qr.p, QR, wkv.p, wkvs.p, kv.p, HD, M, H, S) ||
                       po::launch_prefill_wq_a_wkv_fused(act.p, act_sc.p, wqa.p, wqas.p, qr.p, QR, wkv.p, wkvs.p, kv.p, HD, M, H, S) == cudaSuccess; }},
            {"KV norm", [&](const pd::Ctx&, int M) {
                if (blocks64) cq::rt_kv_win_norm_rope_mxfp8_emit_kernel<<<M, 256, 0, S>>>(kv.p, kn.p, BF, pos.p, fr.p, kmx.p, kv.p, M, kRmsNormEps);
                else rt_kv_win_norm_rope_fp8qdq_kernel<<<M, 256, 0, S>>>(kv.p, kn.p, BF, pos.p, fr.p, M, kRmsNormEps);
                return true; }},
            {"q_norm", [&](const pd::Ctx& c, int M) {
                if (pd::norms_ok(c, M, {qr.p, qn.p})) return pd::launch_q_norm(qr.p, qn.p, BF, act.p, act_sc.p, M, kRmsNormEps, S) == cudaSuccess;
                rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<M, 256, 0, S>>>(qr.p, qn.p, BF, act.p, act_sc.p, M, QR, kRmsNormEps); return true; }},
            {"wq_b", [&](const pd::Ctx& c, int M) {
                return pd::try_wq_b_no_rope(c, act.p, act_sc.p, wqb.p, wqbs.p, q0.p, M, NQ, QR, 0, S) ||
                       po::launch_prefill_wq_b_rope_fused(act.p, act_sc.p, wqb.p, wqbs.p, q0.p, pos.p, fr.p, M, NQ, QR, 0, S) == cudaSuccess; }},
            {"flash attention", [&](const pd::Ctx& c, int M) {
                if (blocks64) return cq::launch_prefill_csa2_flash_attn_cqsp64(q0.p, kmx.p, nullptr, ring.p, nullptr, pool.p, pt.p, topk.p, topn.p,
                    slot.p, pos.p, sink.p, F32, fr.p, nullptr, act.p, act_sc.p, attn_scale, M, 0, 1, 0, 2, kPages, S,
                    0, p0, topk.p, -999, nullptr, c.on(pd::kWqb) && M >= 512) == cudaSuccess;
                return pk::launch_p15k_csa2_flash_attn_opt(q0.p, kv.p, ring.p, nullptr, pool.p, pt.p, topk.p, topn.p, slot.p, pos.p, sink.p, F32,
                    fr.p, nullptr, act.p, act_sc.p, attn_scale, M, 64, 0, 0, 1, 0, 2, kPages, S, p0, topk.p, c.on(pd::kWqb) && M >= 512) == cudaSuccess; }},
            {"wo_a", [&](const pd::Ctx& c, int M) {
                return pd::try_wo_a(c, act.p, act_sc.p, woa.p, woas.p, mid.p, mid_sc.p, M, 1024, 4096, 8, 0, OM, OM / 32, S) ||
                       po::launch_prefill_wo_a_quant(act.p, act_sc.p, woa.p, woas.p, mid.p, mid_sc.p, M, 1024, 4096, 8, NQ, 4096, OM, 1024, 0, 1024, S) == cudaSuccess; }},
            {"wo_b", [&](const pd::Ctx& c, int M) {
                if (pd::try_wo_b_partial(c, mid.p, mid_sc.p, wob.p, wobs.p, sub.p, M, H, OM, 0, OM, S)) return true;
                bool fatal = false; cudaError_t e = cudaSuccess;
                return ds41::prefill_sb::launch_prefill_rowsplit_mxfp8(mid.p, mid_sc.p, wob.p, wobs.p, sub.p, false, M, H, OM, 0, S,
                    ds41::prefill_sb::frozen_rowsplit_config(), false, &fatal, &e, true); }},
            {"mHC", [&](const pd::Ctx&, int M) {
                rt_mhc_post_update_next_fused_p13e_kernel<false, true><<<ds41_mhc_p13e_grid(M, g_sms, 1), 128, 0, S>>>(
                    h4.p, sub.p, post.p, comb.p, pre.p, hc.p, hn.p, h4b.p, mix.p, xn.p, act.p, act_sc.p, M, H, kRmsNormEps, 1); return true; }},
            {"router scores", [&](const pd::Ctx&, int M) {
                po::launch_prefill_bf16_opt<false, 2>(xn.p, gate.p, score.p, M, kNumRoutedExperts, H, 1.f, nullptr, S);
                return cudaPeekAtLastError() == cudaSuccess; }},
            {"shared experts, W1 and W3", [&](const pd::Ctx&, int M) {
                return po::launch_prefill_shared_w1w3_opt(act.p, act_sc.p, w1.p, w1s.p, w3.p, w3s.p, moe.p, moe_sc.p, M, 2304, H, S) == cudaSuccess; }},
            {"shared experts, W2", [&](const pd::Ctx&, int M) {
                bool fatal = false; cudaError_t e = cudaSuccess;
                return ds41::prefill_sb::launch_prefill_rowsplit_mxfp8(moe.p, moe_sc.p, w2.p, w2s.p, shared.p, false, M, H, 2304, 0, S,
                    ds41::prefill_sb::frozen_rowsplit_config(), false, &fatal, &e, true); }}};
        struct Arm { const char* name; int stages, reserve; };
        const std::vector<Arm> arms = {{"production", 0, 0}, {"60", 60, 0}, {"60, reserve 2", 60, 2}, {"44 (no wo_b)", 44, 0}, {"4 (wq_b)", 4, 0}, {"16 (wo_b)", 16, 0}};
        std::vector<cudaEvent_t> ev(steps.size() + 1);
        for (auto& e : ev) CK(cudaEventCreate(&e));
        int most = 0; CK(cudaDeviceGetAttribute(&most, cudaDevAttrMaxPersistingL2CacheSize, 0));
        // One rank offloads its experts, and the kernels for those mark nothing as persisting. A prompt of one chunk only
        // sets the limit, a longer one (28c_tp1_layer_major.cuh) not even that. Four ranks set it and use it.
        const char* const l2[] = {"no L2 reserved", "13 MiB of L2 reserved, not used", "13 MiB of L2 reserved and used"};
        for (int run = 0; run < 6; ++run) {
            const int mib = run % 3 ? 13 : 0;
            const bool used = run % 3 == 2;
            blocks64 = run >= 3;
            CK(cudaCtxResetPersistingL2Cache());
            CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, std::min(size_t(mib) << 20, size_t(most))));
            for (int M : {16384, 8192, 1025}) {
                std::vector<std::vector<std::vector<float>>> t(arms.size(), std::vector<std::vector<float>>(steps.size() + 1));
                for (int n = 0; n <= reps; ++n) for (size_t i = 0; i < arms.size(); ++i) {
                    const size_t a = (i * (n & 1 ? arms.size() - 1 : 1) + n) % arms.size();
                    const pd::Ctx c{g_ctr->p, pd::max_ctas(g_sms, arms[a].reserve), arms[a].stages};
                    if (used) {                     // the experts of the layer before leave their part of the L2 behind
                        cudaStreamAttrValue w{}; w.accessPolicyWindow.base_ptr = band.p; w.accessPolicyWindow.num_bytes = band.n * 4;
                        w.accessPolicyWindow.hitRatio = 1.f; w.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting; w.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
                        CK(cudaStreamSetAttribute(S, cudaStreamAttributeAccessPolicyWindow, &w));
                        for (int k = 0; k < 3; ++k) g_touch<<<256, 256, 0, S>>>(band.p, band.n);
                        w = {}; CK(cudaStreamSetAttribute(S, cudaStreamAttributeAccessPolicyWindow, &w));
                    }
                    CK(cudaMemcpyAsync(act.p, xh.p, size_t(M) * H, cudaMemcpyDeviceToDevice, S)); CK(cudaMemcpyAsync(act_sc.p, xhs.p, size_t(M) * H / 32, cudaMemcpyDeviceToDevice, S));
                    CK(cudaMemsetAsync(fl.p, n, fl.n, S)); CK(cudaEventRecord(ev[0], S));
                    for (size_t k = 0; k < steps.size(); ++k) {
                        if (!steps[k].run(c, M)) { std::printf("%s did not run\n", steps[k].name); return 1; }
                        CK(cudaEventRecord(ev[k + 1], S));
                    }
                    sync(); CK(cudaGetLastError());
                    if (n == 0) {                   // warm-up run: compare instead of timing
                        const size_t sb = size_t(M) * H * 4, xb = size_t(M) * H;
                        if (i == 0) { CK(cudaMemcpyAsync(sub0.p, sub.p, sb, cudaMemcpyDeviceToDevice, S)); CK(cudaMemcpyAsync(act0.p, act.p, xb, cudaMemcpyDeviceToDevice, S)); }
                        else differ({{sub0.p, sub.p, sb - kGuard, "attention output"}, {act0.p, act.p, xb - kGuard, "input of the experts"}}, std::string("layer, ") + arms[a].name);
                        continue;
                    }
                    float x;
                    for (size_t k = 0; k < steps.size(); ++k) { CK(cudaEventElapsedTime(&x, ev[k], ev[k + 1])); t[a][k].push_back(x); }
                    CK(cudaEventElapsedTime(&x, ev[0], ev.back())); t[a].back().push_back(x);
                }
                std::printf("\nTP=1, a layer of %d rows, %s attention, %s, median ms of %d runs\n  %-28s", M, blocks64 ? "CQSP-64" : "16-head", l2[run % 3], reps, "");
                for (const auto& a : arms) std::printf(" %14s", a.name);
                for (size_t k = 0; k <= steps.size(); ++k) {
                    std::printf("\n  %-28s", k < steps.size() ? steps[k].name : "all, from start to end");
                    for (size_t a = 0; a < arms.size(); ++a) std::printf(" %14.3f", median(t[a][k]));
                }
                std::printf("\n  %-28s", "  fastest and slowest run");
                for (size_t a = 0; a < arms.size(); ++a) std::printf(" %6.2f..%6.2f", t[a].back().front(), t[a].back().back());
                std::printf("\n"); std::fflush(stdout);
            }
        }
        CK(cudaCtxResetPersistingL2Cache()); CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
        if (g_bad) { std::printf("LAYER FAIL: %llu differing words\n", g_bad); return 1; }
    }
    CK(cudaGetLastError());
    const bool shared = shared0 || gpu_shared();
    std::printf("\n%s: %llu comparisons, %llu differing. One GPU without a ring: the end-to-end gain needs a live A/B.\n",
                shared ? "TIMING INVALID (another process on the GPU, or a container without --pid=host)" : "DONE", g_cmp, g_bad);
    return shared ? 3 : 0;
}
}  // namespace
int prefill_dense_persist_test(int argc, char** argv) { return run(argc, argv); }
}  // namespace ds41::runtime
int main(int argc, char** argv) { return ds41::runtime::prefill_dense_persist_test(argc, argv); }
