// make test-dspark-expert-store-gpu on one GB10: three draft layers at expert width 2304 whose experts come from a file on
// demand (DS41_TP1_DSPARK_EXPERT_CACHE), against the same layers with all experts in memory.
//
// Must hold (exit 1): the FP32 output, the activations of both experts and the lists of experts have the same bytes
//   - on all three paths: the older MoE, the fused kernels, the chain of two to four nodes (up to 16 rows)
//   - for 1 to 16 chats, launched one by one and as a captured graph that is replayed
//   - with the smallest pool, which evicts all the time, and with half of the experts
//   - for graphs that are queued one behind the other without a wait of the host
// Then a file that is cut short, a changed byte, a stop during a wait, an abort, a drive that answers too late or never: the
// stream always ends, with a fault, and from that layer on every layer computes with zeros instead of memory that the drive
// may be writing.
// Then the time of a step of three layers for a hit and for one missing expert.
// Synthetic weights, no model pack. Needs 0.4 GB in $TMPDIR and about 8 GB of memory.
#include "ds41_tp4_runtime.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_block_verify_cuda.cuh"
#include "ds41_csa2_longctx.cuh"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_c1_decode.hpp"
#include "ds41_conc_unify.hpp"
#include "ds41_prefill_cdfp16_gate.hpp"
#include "ds41_decode_stage_telemetry.hpp"
#include "ds41_decode_ar_overlap.hpp"
#include "ds41_dspark_body_opt.cuh"
#include "ds41_cert_head_tc_cuda.cuh"
#include "ds41_numeric_guard.hpp"
#include "ds41_glp.hpp"
#include "kernels/ds41_glp.cu"
#include "ds41_hfd_fastweights_cuda.cuh"
#include "ds41_pb_cert_bv_cuda.cuh"
#include "ds41_router_l2_prefetch_cuda.cuh"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_dspark_fast_body.cuh"
#include "ds41_dspark_gumbel_1ag.cuh"
#include "ds41_c1_gpu_pipeline.cuh"
#include "ds41_predraft_compact.hpp"
#include "ds41_hybrid_toprace.hpp"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_sp_a2a_kernels.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_ced_w2_slotbuf.cuh"
#include "ds41_ced_w2_tiled.cuh"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_pp_profile.cuh"
#include "ds41_prefill_moe_tma.cuh"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w1w3_pipe.cuh"
#include "ds41_engram_dedup.hpp"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_prefill_w2_resw2.cuh"
#include "ds41_prefill_w2_cdfp16_cuda.cuh"
#include "ds41_prefill_wob_canon4.cuh"
#include "ds41_prefill_superbatch.cuh"
#include "ds41_scratch_arena.hpp"
#include "ds41_sharded_reads.cuh"
#include "ds41_spec_fork_exact.hpp"
#include "ds41_vision_roce_bcast.hpp"
#include "ds41_wormhole_roce.cuh"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <math_constants.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "../src/runtime/01_device_primitives.cuh"
#include "../src/runtime/02_env_flags.cuh"
#include "../src/runtime/03_device_mem_mma.cuh"
#include "../src/runtime/04_prefill_wire_philox.cuh"
#include "../src/runtime/06_norm_rope_quant.cuh"
#include "../src/runtime/07_linear_mxfp8.cuh"
#include "../src/runtime/08_linear_bf16.cuh"
#include "../src/runtime/15_moe_exact_shared.cuh"
#include "../src/runtime/18_dspark_kernels.cuh"

#define CUDA(...) do { const cudaError_t ec = (__VA_ARGS__); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #__VA_ARGS__, cudaGetErrorString(ec)); \
    std::exit(1); } } while (0)

constexpr int H = kHiddenSize, I = moe_w2::kTp1InterPerRank, E = kDsparkRoutedExperts, TOP = kDsparkTopK, L = kDsparkLayers;
constexpr int MaxM = 80, HB = H / 32, IB = I / 32, kKinds = 23; // different experts in the file
constexpr size_t kPart = size_t(I) * H / 2;
namespace dx = ds41::dspark_expert_cache;

template <class T> T* dev(size_t n) { T* p = nullptr; CUDA(cudaMalloc(&p, n * sizeof(T))); CUDA(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> T* put(const std::vector<T>& v) {
    T* p = dev<T>(v.size());
    CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
std::mt19937_64 g_rng(20261225);
std::vector<uint8_t> bytes(size_t n, uint8_t mask) {
    std::vector<uint8_t> v((n + 7) & ~size_t(7));
    uint64_t m = 0; std::memset(&m, mask, 8);
    for (size_t i = 0; i < v.size(); i += 8) { const uint64_t r = g_rng() & m; std::memcpy(v.data() + i, &r, 8); }
    v.resize(n);
    return v;
}
std::vector<uint8_t> scales(size_t n, int base) {
    std::vector<uint8_t> v = bytes(n, 3u);
    for (auto& b : v) b = static_cast<uint8_t>(b + base);
    return v;
}
constexpr int kind(int l, int e) { return (e * 7 + l * 5) % kKinds; } // neighbours in a layer and across layers differ

struct Out { // what one layer leaves behind
    int32_t *active = dev<int32_t>(E), *offs = dev<int32_t>(E + 1), *rows = dev<int32_t>(MaxM * TOP), *n_act = dev<int32_t>(1);
    uint8_t *sh_act = dev<uint8_t>(MaxM * I), *act = dev<uint8_t>(MaxM * TOP * I), *sc = dev<uint8_t>(MaxM * TOP * IB);
    float* out = dev<float>(MaxM * H);
    void poison(int b) const {
        CUDA(cudaMemset(active, b, E * 4)); CUDA(cudaMemset(offs, b, (E + 1) * 4)); CUDA(cudaMemset(rows, b, MaxM * TOP * 4));
        CUDA(cudaMemset(n_act, b, 4)); CUDA(cudaMemset(sh_act, b, MaxM * I)); CUDA(cudaMemset(act, b, MaxM * TOP * I));
        CUDA(cudaMemset(sc, b, MaxM * TOP * IB)); CUDA(cudaMemset(out, b, MaxM * H * 4));
        CUDA(cudaDeviceSynchronize());
    }
};

// 23 experts that all 384 names of the file point to, and their addresses in device memory.
struct File {
    std::string path;
    std::vector<uint8_t> data[kKinds][3];
    const uint8_t* d[kKinds][3];
    uint64_t at[kKinds][3];
    uint64_t end = 0;
    File() {
        const char* t = std::getenv("TMPDIR");
        path = std::string(t && *t ? t : "/tmp") + "/ds41_dexp_gpu_XXXXXX";
        const int fd = ::mkstemp(path.data());
        if (fd < 0) { std::perror(path.c_str()); std::exit(1); }
        for (int k = 0; k < kKinds; ++k) for (int p = 0; p < 3; ++p) {
            data[k][p] = bytes(kPart, 0xFFu);
            d[k][p] = put(data[k][p]);
            at[k][p] = end + 256u * (1u + unsigned(k * 3 + p) % 15u); // 256-byte alignment, no page boundary
            if (::pwrite(fd, data[k][p].data(), kPart, off_t(at[k][p])) != ssize_t(kPart)) { std::perror("write"); std::exit(1); }
            end = (at[k][p] + kPart + 4095u) / 4096u * 4096u;
        }
        if (::ftruncate(fd, off_t(end)) != 0 || ::fsync(fd) != 0) { std::perror("write"); std::exit(1); }
        ::close(fd);
    }
    ~File() { (void)::unlink(path.c_str()); }
};

struct Fixture {
    cudaStream_t s = nullptr, aux = nullptr; cudaEvent_t in = nullptr, done = nullptr, t0 = nullptr, t1 = nullptr;
    int sms = 48;
    __nv_bfloat16 *x[L], *gate[L], *sh_mid = dev<__nv_bfloat16>(MaxM * I);
    float *bias[L], *sh_g = dev<float>(MaxM * I), *sh_u = dev<float>(MaxM * I), *sh_out = dev<float>(MaxM * H);
    float *raw = dev<float>(MaxM * E), *rw = dev<float>(MaxM * TOP), *pair_rw = dev<float>(MaxM * TOP);
    float *pair_out = dev<float>(size_t(MaxM) * TOP * H), *gu = dev<float>(2 * MaxM * I + 256 * I);
    int32_t *eids = dev<int32_t>(MaxM * TOP), *pairs = dev<int32_t>(MaxM * TOP);
    uint8_t *fp8 = dev<uint8_t>(MaxM * H), *sc = dev<uint8_t>(MaxM * HB), *slot = dev<uint8_t>(MaxM * TOP), *sh_sc = dev<uint8_t>(MaxM * IB);
    uint32_t *arrive = dev<uint32_t>(16 * IB), *ticket = dev<uint32_t>(MaxM * ((H + 63) / 64)), *ctr = dev<uint32_t>(64);
    Fp8WeightView w1, w3, w2;
    struct Table { const uint8_t **w[3]; } resident[L], zeros[L];
    const uint8_t **es[3]; // scales, the same for every layer

    explicit Fixture(const File& f) {
        const std::vector<const uint8_t*> z(E, dev<uint8_t>(kPart));
        for (auto& t : zeros) for (auto**& w : t.w) w = put(z);
        CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); CUDA(cudaStreamCreateWithFlags(&aux, cudaStreamNonBlocking));
        for (cudaEvent_t* e : {&in, &done}) CUDA(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        for (cudaEvent_t* e : {&t0, &t1}) CUDA(cudaEventCreate(e));
        cudaDeviceProp p{}; CUDA(cudaGetDeviceProperties(&p, 0)); sms = p.multiProcessorCount;
        std::normal_distribution<float> nd;
        for (int l = 0; l < L; ++l) {
            x[l] = dev<__nv_bfloat16>(MaxM * H);
            std::vector<__nv_bfloat16> g(size_t(E) * H); for (auto& v : g) v = __float2bfloat16(0.02f * nd(g_rng));
            std::vector<float> b(E); for (auto& v : b) v = 0.05f * nd(g_rng);
            gate[l] = put(g); bias[l] = put(b);
            for (int k = 0; k < 3; ++k) {
                std::vector<const uint8_t*> v(E); for (int e = 0; e < E; ++e) v[e] = f.d[kind(l, e)][k];
                resident[l].w[k] = put(v);
            }
        }
        const auto fp8w = [](int rows, int cols) {
            Fp8WeightView v; v.weight = put(bytes(size_t(rows) * cols, 0xBFu)); v.scale = put(scales(size_t(rows / 32) * (cols / 32), 118));
            v.rows = rows; v.cols = cols; v.fp8_block32_valid = v.m3_fp8_layout_valid = true; return v;
        };
        w1 = fp8w(I, H); w3 = fp8w(I, H); w2 = fp8w(H, I);
        for (int k = 0; k < 3; ++k) {
            const size_t each = k == 2 ? size_t(H) * IB : size_t(I) * HB;
            const uint8_t* d = put(scales(each * E, 119));
            std::vector<const uint8_t*> v(E); for (int e = 0; e < E; ++e) v[e] = d + each * e;
            es[k] = put(v);
        }
    }
    void input(int M, float shared) {
        std::normal_distribution<float> nd;
        for (int l = 0; l < L; ++l) {
            std::vector<float> base(H); for (auto& v : base) v = nd(g_rng);
            std::vector<__nv_bfloat16> v(size_t(M) * H);
            for (int m = 0; m < M; ++m) for (int c = 0; c < H; ++c)
                v[size_t(m) * H + c] = __float2bfloat16(shared * base[c] + std::sqrt(1.0f - shared * shared) * nd(g_rng));
            CUDA(cudaMemcpy(x[l], v.data(), v.size() * 2, cudaMemcpyHostToDevice));
        }
        CUDA(cudaDeviceSynchronize());
    }
    enum Path { Old, Fast, M3 };
    // One layer. `w` is empty for the arm with all experts in memory.
    void layer(Path p, int l, int M, const Table& t, const dx::DsparkExpertWait& w, const Out& o) {
        const auto **e1 = t.w[0], **e3 = t.w[1], **e2 = t.w[2];
        launch_act_quant_mxfp8(x[l], fp8, sc, M, H, s);
        if (p == Fast) {
            CUDA(dspark_body_opt::launch_dspark_moe_sublayer_fast(
                x[l], fp8, sc, gate[l], bias[l], pack::DTYPE_F32, w1.weight, w1.scale, w3.weight, w3.scale, w2.weight, w2.scale,
                e1, es[0], nullptr, e3, es[1], nullptr, e2, es[2], nullptr, raw, eids, rw, o.active, o.offs, o.rows, pair_rw, pairs,
                slot, o.n_act, ctr, ticket, gu, arrive, o.sh_act, sh_sc, sh_out, o.act, o.sc, o.out,
                true, M, E, I, I, H, sms, s, aux, in, done, {}, {}, w));
            return;
        }
        if (p == M3) {
            CUDA(dspark_body_opt::launch_dspark_moe_m3_pdl(
                x[l], fp8, sc, gate[l], bias[l], pack::DTYPE_F32, w1.weight, w1.scale, w3.weight, w3.scale, w2.weight, w2.scale,
                e1, es[0], nullptr, e3, es[1], nullptr, e2, es[2], nullptr, raw, eids, rw, o.active, o.offs, o.rows, pair_rw, pairs,
                slot, o.n_act, ctr, o.sh_act, sh_sc, o.act, o.sc, o.out, M, E, I, H, sms, true, s, {}, w));
            return;
        }
        CUDA(launch_linear_dense<false, 2>(x[l], gate[l], pack::DTYPE_BF16, raw, M, E, H, 1.0f, nullptr, s, false, 1, 1, 1));
        rt_router_topk_generic_canonical_kernel<<<M, 32, 0, s>>>(raw, bias[l], pack::DTYPE_F32, eids, rw, M, E, TOP);
        rt_moe_pack_csr_generic_kernel<<<1, 256, 0, s>>>(eids, rw, M, E, TOP, o.active, o.offs, o.rows, pair_rw, pairs, o.n_act);
        CUDA(dx::launch_dspark_expert_wait(w, o.active, o.n_act, false, s));
        CUDA(launch_linear_fp8_prequant(fp8, sc, w1, sh_g, false, M, I, H, 0, 0, s));
        CUDA(launch_linear_fp8_prequant(fp8, sc, w3, sh_u, false, M, I, H, 0, 0, s));
        rt_shared_swiglu_clamp_bf16_kernel<<<(M * I + 255) / 256, 256, 0, s>>>(sh_g, sh_u, sh_mid, M * I);
        CUDA(launch_linear_fp8(sh_mid, o.sh_act, sh_sc, w2, sh_out, false, M, H, I, 0, 0, s));
        const int act = std::min(M * TOP, E);
        if (M <= 16) {
            rt_moe_exact1214_w1w3_swiglu_quant_kernel<1, 4><<<dim3(I / 32, act), 128, 0, s>>>(
                fp8, sc, o.rows, pair_rw, o.offs, o.active, e1, es[0], nullptr, e3, es[1], nullptr, o.act, o.sc, H, I);
            rt_moe_exact1214_w2_kernel<1, 8><<<dim3(H / 256, act), 128, 0, s>>>(o.act, o.sc, o.offs, o.active, e2, es[2], nullptr, pair_out, I, H);
        } else {
            rt_moe_exact1214_w1w3_swiglu_quant_kernel<2, 8><<<dim3(I / 64, act), 256, 0, s>>>(
                fp8, sc, o.rows, pair_rw, o.offs, o.active, e1, es[0], nullptr, e3, es[1], nullptr, o.act, o.sc, H, I);
            rt_moe_exact1214_w2_kernel<2, 8><<<dim3(H / 256, act), 128, 0, s>>>(o.act, o.sc, o.offs, o.active, e2, es[2], nullptr, pair_out, I, H);
        }
        rt_moe_canonical_combine_generic_kernel<<<dim3(H / 256, M), 256, 0, s>>>(pair_out, pairs, sh_out, o.out, M, H, TOP);
        CUDA(cudaGetLastError());
    }
    template <class Fn> cudaGraphExec_t capture(Fn&& fn) {
        cudaGraph_t g = nullptr; cudaGraphExec_t x = nullptr;
        CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal)); fn(); CUDA(cudaStreamEndCapture(s, &g));
        CUDA(cudaGraphInstantiate(&x, g, 0)); CUDA(cudaGraphDestroy(g));
        return x;
    }
};

// The reads of the engine, but from number `from` on the bytes arrive only when the test asks for them.
class LateReads final : public dx::ExpertReads {
public:
    struct Read { uint64_t offset; void* dst; uint32_t bytes; };
    struct Log { std::mutex mu; int from = 0, n = 0; std::vector<Read> late; };
    explicit LateReads(std::shared_ptr<Log> log) : log_(std::move(log)) {}
    bool open(const std::string& path) override { return r_.open(path); }
    uint64_t file_size() const override { return r_.file_size(); }
    bool submit(int slot, uint64_t offset, void* dst, uint32_t bytes) override {
        std::lock_guard<std::mutex> lk(log_->mu);
        late_[slot] = log_->n++ >= log_->from;
        if (!late_[slot]) return r_.submit(slot, offset, dst, bytes);
        log_->late.push_back({offset, dst, bytes});
        return true;
    }
    State poll(int slot) override { return late_[slot] ? State::Pending : r_.poll(slot); }
    bool settled() const override { return r_.settled(); }
private:
    std::shared_ptr<Log> log_;
    dx::UringExpertReads r_;
    bool late_[kSlots] = {};
};

// A store filled the way the pack loader does it, and the GPU's view of it.
struct Served {
    dx::DsparkExpertStore store;
    ds41::tp2::NvmeArbiter arbiter;
    Fixture::Table t[L];
    dx::DsparkExpertWait w{};
    Served(const File& f, int slots, uint32_t limit_ms = 8000u, std::unique_ptr<dx::ExpertReads> reads = nullptr)
        : store(dx::Geometry{}, std::move(reads)) {
        if (!store.configure(f.path, slots, limit_ms)) { std::printf("FAIL no io_uring here\n"); std::exit(1); }
        for (int l = 0; l < L; ++l) for (int e = 0; e < E; ++e) for (int k = 0; k < 3; ++k) {
            ds41::pack::TensorEntry te{};
            std::snprintf(te.name, sizeof(te.name), "mtp.%d.ffn.experts.%d.%s.weight", l, e, k == 0 ? "w1" : k == 1 ? "w3" : "w2");
            te.dtype = ds41::pack::DTYPE_MXFP4_I8; te.section = ds41::pack::SEC_DSPARK_MTP; te.ndim = 2;
            te.shape[0] = k == 2 ? H : I; te.shape[1] = (k == 2 ? I : H) / 2;
            te.data_offset = f.at[kind(l, e)][k]; te.data_nbytes = te.logical_nbytes = kPart;
            if (!store.wants(te) || !store.absorb(te, 0, f.data[kind(l, e)][k].data(), kPart)) { std::printf("FAIL absorb %s\n", te.name); std::exit(1); }
        }
        std::string err;
        if (!store.open(&err)) { std::printf("FAIL %s\n", err.c_str()); std::exit(1); }
        w.page = store.page(); w.pool = store.pool(); w.d_state = dev<uint64_t>(dx::kStateWords); w.zero = dev<uint8_t>(kPart);
        for (int l = 0; l < L; ++l) for (int k = 0; k < 3; ++k) {
            std::vector<const uint8_t*> v(E); for (int e = 0; e < E; ++e) v[e] = store.resident(l, e, k);
            w.d_weight[k][l] = t[l].w[k] = put(v);
        }
    }
    ~Served() { store.stop(); CUDA(cudaFree(w.d_state)); CUDA(cudaFree(const_cast<uint8_t*>(w.zero))); for (auto& a : t) for (auto** p : a.w) CUDA(cudaFree(p)); }
    dx::DsparkExpertWait wait(int l) const { auto x = w; x.layer = l; return x; }
};

bool same(const void* a, const void* b, size_t n, const char* what, const char* arm, int M, int l) {
    std::vector<uint8_t> x(n), y(n);
    CUDA(cudaMemcpy(x.data(), a, n, cudaMemcpyDeviceToHost)); CUDA(cudaMemcpy(y.data(), b, n, cudaMemcpyDeviceToHost));
    size_t bad = 0; for (size_t i = 0; i < n; ++i) bad += x[i] != y[i];
    if (bad) std::printf("FAIL %s M=%d layer %d %s: %zu of %zu bytes differ\n", arm, M, l, what, bad, n);
    return bad == 0;
}
int check(const Out& a, const Out& b, const char* arm, int M, int l) {
    const size_t P = size_t(M) * TOP;
    const struct { const void *x, *y; size_t n; const char* what; } parts[] = {
        {a.n_act, b.n_act, 4, "active count"}, {a.offs, b.offs, (E + 1) * 4, "offsets"}, {a.rows, b.rows, P * 4, "rows"},
        {a.sh_act, b.sh_act, size_t(M) * I, "shared activations"}, {a.act, b.act, P * I, "routed activations"},
        {a.sc, b.sc, P * IB, "routed scales"}, {a.out, b.out, size_t(M) * H * 4, "output"}};
    int bad = 0;
    int32_t n = 0;
    CUDA(cudaMemcpy(&n, a.n_act, 4, cudaMemcpyDeviceToHost));
    if (n < 1 || n > E) { std::printf("FAIL %s M=%d layer %d: %d experts\n", arm, M, l, n); return 1; }
    bad += !same(a.active, b.active, size_t(n) * 4, "numbers of the experts", arm, M, l);
    for (const auto& p : parts) bad += !same(p.x, p.y, p.n, p.what, arm, M, l);
    return bad;
}

// Several steps in the queue at once, each with a text of its own.
int test_queue(Fixture& f, const File& file) {
    constexpr int kSteps = 6;
    static __nv_bfloat16* in[kSteps][L];
    static Out a[kSteps][L], b[L], c[kSteps][L];
    for (auto& s : in) for (auto*& p : s) p = dev<__nv_bfloat16>(MaxM * H);
    int bad = 0;
    Served sv(file, dx::kMinSlots);
    sv.store.start(&sv.arbiter);
    for (int M : {5, 16, 20, 40}) for (int round = 0; round < 5; ++round) {
        const auto p = M <= 16 ? Fixture::M3 : Fixture::Fast;
        for (int i = 0; i < kSteps; ++i) {
            f.input(M, 0.3f);
            for (int l = 0; l < L; ++l) {
                CUDA(cudaMemcpy(in[i][l], f.x[l], size_t(M) * H * 2, cudaMemcpyDeviceToDevice));
                f.layer(p, l, M, f.resident[l], {}, a[i][l]);
            }
            CUDA(cudaStreamSynchronize(f.s));
        }
        cudaGraphExec_t g = f.capture([&] { for (int l = 0; l < L; ++l) f.layer(p, l, M, sv.t[l], sv.wait(l), b[l]); });
        const auto keep = [&](void* to, const void* from, size_t n) { CUDA(cudaMemcpyAsync(to, from, n, cudaMemcpyDeviceToDevice, f.s)); };
        for (int i = 0; i < kSteps; ++i) {
            for (int l = 0; l < L; ++l) keep(f.x[l], in[i][l], size_t(M) * H * 2);
            CUDA(cudaGraphLaunch(g, f.s));
            for (int l = 0; l < L; ++l) {
                const Out &o = b[l], &k = c[i][l];
                keep(k.active, o.active, E * 4); keep(k.offs, o.offs, (E + 1) * 4); keep(k.rows, o.rows, size_t(M) * TOP * 4);
                keep(k.n_act, o.n_act, 4); keep(k.sh_act, o.sh_act, size_t(M) * I); keep(k.act, o.act, size_t(M) * TOP * I);
                keep(k.sc, o.sc, size_t(M) * TOP * IB); keep(k.out, o.out, size_t(M) * H * 4);
            }
        }
        CUDA(cudaStreamSynchronize(f.s));
        CUDA(cudaGraphExecDestroy(g));
        if (sv.store.fault() != 0u) { std::printf("FAIL queue M=%d: fault %u\n", M, sv.store.fault()); return bad + 1; }
        for (int i = 0; i < kSteps; ++i) for (int l = 0; l < L; ++l) bad += check(a[i][l], c[i][l], "queue", M, l);
    }
    sv.store.stop();
    std::printf("%s %d graphs queued in groups of %d, %llu waits\n", bad ? "FAIL" : "PASS", 4 * 5 * kSteps, kSteps,
                (unsigned long long)sv.store.stats().requests);
    return bad;
}

int test_bytes(Fixture& f, const File& file) {
    static const char* kName[] = {"older", "fused", "chain"};
    Out a[L], b[L];
    int bad = 0, n = 0;
    for (int slots : {dx::kMinSlots, 192}) {
        Served sv(file, slots);
        sv.store.start(&sv.arbiter);
        for (int M : {1, 2, 4, 5, 8, 10, 15, 16, 20, 25, 40, 60, 80}) for (auto p : {Fixture::Old, Fixture::Fast, Fixture::M3}) {
            if (p == Fixture::M3 && M > 16) continue;
            const auto run = [&](bool on, const Out* o) {
                for (int l = 0; l < L; ++l) f.layer(p, l, M, on ? sv.t[l] : f.resident[l], on ? sv.wait(l) : dx::DsparkExpertWait{}, o[l]);
            };
            cudaGraphExec_t g = f.capture([&] { run(true, b); });
            for (int r = 0; r < 6; ++r) { // the graph stays, the text and the pool change
                f.input(M, r % 2 ? 0.0f : 0.9f);
                for (auto& o : a) o.poison(0x5A);
                run(false, a);
                for (auto& o : b) o.poison(0xA5);
                if (r % 3 == 2) run(true, b); else CUDA(cudaGraphLaunch(g, f.s));
                CUDA(cudaStreamSynchronize(f.s)); CUDA(cudaDeviceSynchronize());
                if (sv.store.fault() != 0u) { std::printf("FAIL %s M=%d: fault %u\n", kName[p], M, sv.store.fault()); return bad + 1; }
                for (int l = 0; l < L; ++l) bad += check(a[l], b[l], kName[p], M, l);
                n += L;
            }
            CUDA(cudaGraphExecDestroy(g));
        }
        sv.store.stop();
        const auto st = sv.store.stats();
        std::printf("%d slots: %llu experts read in %llu waits, %.2f ms per wait, longest %.2f ms\n", slots, (unsigned long long)st.experts,
                    (unsigned long long)st.requests, st.requests ? st.busy_ns / 1e6 / st.requests : 0.0, st.worst_ns / 1e6);
        if (st.experts < 500u) { std::printf("FAIL the pool hardly evicts\n"); ++bad; }
        if (sv.arbiter.total_inflight_bytes() != 0u) { std::printf("FAIL the arbiter lost credit\n"); ++bad; }
    }
    std::vector<float> o(H); CUDA(cudaMemcpy(o.data(), a[0].out, H * 4, cudaMemcpyDeviceToHost));
    double e2 = 0; for (float v : o) e2 += double(v) * v;
    if (!(e2 > 0) || !std::isfinite(e2)) { std::printf("FAIL the output is zero or not finite\n"); ++bad; }
    std::printf("%s %d layers with the same bytes, width %d\n", bad ? "FAIL" : "PASS", n, I);
    return bad;
}

// Every case must end the stream by itself, soon, and leave a fault that later layers see without waiting.
int test_faults(Fixture& f) {
    Out a[L], z[L], b[L];
    int bad = 0;
    const auto expect = [&](const char* what, Served& sv, uint32_t want, double limit_s, bool graph) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto run = [&] { for (int l = 0; l < L; ++l) f.layer(Fixture::M3, l, 16, sv.t[l], sv.wait(l), b[l]); };
        cudaGraphExec_t g = graph ? f.capture(run) : nullptr;
        uint32_t seen = 0u;
        for (int r = 0; r < 40 && seen == 0u; ++r) { // until an expert is missing that cannot be read
            f.input(16, 0.0f);
            if (graph) CUDA(cudaGraphLaunch(g, f.s)); else run();
            CUDA(cudaStreamSynchronize(f.s));
            seen = sv.store.fault();
        }
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        bool ok = seen == want && t < limit_s;
        // The step that met the fault, then the same text again: right up to the fault, zeros from there on.
        for (int again = 0; again < 2; ++again) {
            if (again) { if (graph) CUDA(cudaGraphLaunch(g, f.s)); else run(); }
            for (int l = 0; l < L; ++l) f.layer(Fixture::M3, l, 16, f.resident[l], {}, a[l]);
            for (int l = 0; l < L; ++l) f.layer(Fixture::M3, l, 16, f.zeros[l], {}, z[l]);
            CUDA(cudaStreamSynchronize(f.s));
            const auto out = [&](const Out& o) {
                std::vector<uint8_t> v(size_t(16) * H * 4); CUDA(cudaMemcpy(v.data(), o.out, v.size(), cudaMemcpyDeviceToHost)); return v;
            };
            bool ended = again != 0;
            for (int l = 0; l < L; ++l) {
                const auto x = out(b[l]), right = out(a[l]), none = out(z[l]);
                if (right == none) ok = false;
                if (!ended && x == right) continue;
                ended = true;
                if (x != none) { std::printf("FAIL %s: layer %d has neither the right bytes nor zeros\n", what, l); ok = false; }
            }
            ok = ok && ended;
        }
        if (graph) CUDA(cudaGraphExecDestroy(g));
        std::printf("%s %s: fault %u after %.2f s\n", ok ? "PASS" : "FAIL", what, seen, t);
        bad += !ok;
    };
    for (bool graph : {false, true}) {
        { File cut; Served sv(cut, dx::kMinSlots); // reads past the new end come back short
          if (::truncate(cut.path.c_str(), off_t(cut.at[12][1] + 4096u)) != 0) return 1;
          sv.store.start(&sv.arbiter); expect("short read", sv, dx::kFaultRead, 10.0, graph); }
        { File bent; Served sv(bent, dx::kMinSlots);
          const int fd = ::open(bent.path.c_str(), O_WRONLY); const uint8_t b0 = uint8_t(~bent.data[3][2][kPart - 1]);
          if (fd < 0 || ::pwrite(fd, &b0, 1, off_t(bent.at[3][2] + kPart - 1)) != 1 || ::fsync(fd) != 0) return 1;
          ::close(fd);
          sv.store.start(&sv.arbiter); expect("changed byte", sv, dx::kFaultRead, 10.0, graph); }
        File good;
        { Served sv(good, dx::kMinSlots); sv.arbiter.enter_p0_w13(); // holds every read back
          sv.store.start(&sv.arbiter);
          std::thread t([&] { std::this_thread::sleep_for(std::chrono::milliseconds(300)); sv.store.stop(); });
          expect("stop while the GPU waits", sv, dx::kFaultStopped, 10.0, graph); t.join(); sv.arbiter.exit_p0_w13(); }
        { Served sv(good, dx::kMinSlots); sv.arbiter.enter_p0_w13(); sv.store.start(&sv.arbiter);
          std::thread t([&] { std::this_thread::sleep_for(std::chrono::milliseconds(300)); sv.store.abort(false); });
          expect("abort while the GPU waits", sv, dx::kFaultStopped, 10.0, graph); t.join(); sv.arbiter.exit_p0_w13(); }
        { Served sv(good, dx::kMinSlots, 500u); sv.arbiter.enter_p0_w13(); sv.store.start(&sv.arbiter);
          expect("other reads never end", sv, dx::kFaultRead, 10.0, graph); sv.arbiter.exit_p0_w13(); }
    }
    for (int from : {0, 5}) { // the drive answers when the request, the step and the store are gone
        File good;
        const auto log = std::make_shared<LateReads::Log>();
        log->from = from;
        { Served sv(good, dx::kMinSlots, 500u, std::make_unique<LateReads>(log));
          sv.store.start(&sv.arbiter); expect("the drive is late", sv, dx::kFaultRead, 10.0, from != 0);
          for (const auto& r : log->late) std::memset(r.dst, 0xEE, r.bytes); // now it writes
          f.input(16, 0.0f);
          Out o[L];
          for (int l = 0; l < L; ++l) f.layer(Fixture::M3, l, 16, sv.t[l], sv.wait(l), o[l]);
          for (int l = 0; l < L; ++l) f.layer(Fixture::M3, l, 16, f.zeros[l], {}, z[l]);
          CUDA(cudaStreamSynchronize(f.s));
          for (int l = 0; l < L; ++l) bad += !same(o[l].out, z[l].out, size_t(16) * H * 4, "output after late bytes", "late", 16, l); }
        for (const auto& r : log->late) std::memset(r.dst, 0xDD, r.bytes); // kept by the store
        if (log->late.empty()) { std::printf("FAIL no read was late\n"); ++bad; }
    }
    { File good; Served sv(good, dx::kMinSlots); // nobody answers: the GPU's own limit
      expect("no answer at all", sv, dx::kFaultTimeout, 30.0, false); }
    return bad;
}

void timing(Fixture& f, const File& file, int reps) {
    Out a[L];
    std::printf("three layers as a graph, us, median of %d, and the longest\nrows      all in memory        192 slots, hits   misses per step   with misses\n", reps);
    for (int M : {2, 5, 10, 20, 40}) {
        Served sv(file, 192);
        sv.store.start(&sv.arbiter);
        const auto p = M <= 16 ? Fixture::M3 : Fixture::Fast;
        cudaGraphExec_t g0 = f.capture([&] { for (int l = 0; l < L; ++l) f.layer(p, l, M, f.resident[l], {}, a[l]); });
        cudaGraphExec_t g1 = f.capture([&] { for (int l = 0; l < L; ++l) f.layer(p, l, M, sv.t[l], sv.wait(l), a[l]); });
        std::vector<double> t[3]; uint64_t missed = 0;
        const auto one = [&](cudaGraphExec_t g) {
            CUDA(cudaEventRecord(f.t0, f.s)); CUDA(cudaGraphLaunch(g, f.s)); CUDA(cudaEventRecord(f.t1, f.s)); CUDA(cudaStreamSynchronize(f.s));
            float ms = 0; CUDA(cudaEventElapsedTime(&ms, f.t0, f.t1)); return double(ms) * 1e3;
        };
        for (int r = 0; r < reps; ++r) {
            f.input(M, 0.5f);
            const uint64_t before = sv.store.stats().experts;
            t[2].push_back(one(g1));
            missed += sv.store.stats().experts - before;
            t[0].push_back(one(g0)); t[1].push_back(one(g1)); // the same input again: every expert is there
        }
        for (auto& v : t) std::sort(v.begin(), v.end());
        std::printf("%4d %10.1f %8.1f %12.1f %8.1f %12.2f %12.1f %8.1f\n", M, t[0][reps / 2], t[0].back(), t[1][reps / 2], t[1].back(),
                    double(missed) / reps, t[2][reps / 2], t[2].back());
        CUDA(cudaGraphExecDestroy(g0)); CUDA(cudaGraphExecDestroy(g1));
    }
}
} // namespace
} // namespace ds41::runtime

int main(int argc, char** argv) {
    using namespace ds41::runtime;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const int reps = argc > 1 ? std::atoi(argv[1]) : 101;
    File file;
    Fixture f(file);
    int bad = test_bytes(f, file);
    if (!bad) bad = test_queue(f, file);
    if (!bad) bad = test_faults(f);
    if (bad) { std::printf("FAIL\n"); return 1; }
    timing(f, file, reps);
    std::printf("PASS\n");
    return 0;
}
