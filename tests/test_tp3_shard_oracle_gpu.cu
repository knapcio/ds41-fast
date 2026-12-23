// tests/test_tp3_shard_oracle_gpu.cu — the ranks of world_size 3 on one GB10, one after the other
//
//   make test-tp3-shard-oracle-gpu                                      synthetic weights
//   make test-tp3-shard-oracle-gpu TP3_ORACLE_ARGS="PACK_DIR [--layers 0,20] [--tp4-pack DIR]"
//
// Runs every rank's slice of one layer and of the LM head with the kernels of the runtime, and compares
// the result with world_size 1. No network and no engine, so it needs one Spark and none of the others.
//
//   wq_a, wkv, wq_b, attention, wo_a, W1/W3 (shared and experts), logits, sampled tokens
//       the slices of the ranks side by side equal the output of world_size 1, bit for bit
//   wo_b, shared W2, experts W2 + shared
//       (r0 + r1) + r2 in FP32 against the exact sum in FP64. The error may be at most 1.45 times that of
//       (r0 + r1) + (r2 + r3) at world_size 4: equal shards expect sqrt(4/3) = 1.15, asymmetric wo_b ~1.37
//   Z2B wo_b and shared W2, INT8 head
//       the same bits as the raw kernels, on each rank
//
// Slices of weights come from the hand-written tables in tp3_shard_oracle.hpp or from the rank packs,
// offsets passed to the kernels from ds41_tp_layout.hpp as in the runtime. The kernel is chosen by the
// number of rows, as in the runtime with its default settings: M = 1, 8, 32, 64, 128, 192. World_size 4
// runs through the same checks. At the end the test puts one wrong number at a time into rank 2 and
// must notice each of them.
//
// Not covered: AllReduce and all-gathers, the engine, prefill kernels above 192 rows, mHC, the router.
//
// Exit code: 0 pass, 1 a difference, 2 no GB10, a bad pack or a CUDA error. Times are only printed.
// The headers of src/ds41_tp4_runtime.cu, which its parts below expect.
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
#include "ds41_dspark_int8_head.cuh"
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
#include "tp3_shard_oracle.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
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
#include "../src/runtime/11_csa2_flash_attn.cuh"
#include "../src/runtime/15_moe_exact_shared.cuh"
#include "../src/runtime/16_lm_head.cuh"
} // namespace
} // namespace ds41::runtime

// A namespace of its own: its names hide those of the runtime.
namespace ds41::runtime::tp3_test {
namespace o = ds41::tp3_oracle;
namespace df = ds41::decode_fused;
namespace dm = ds41::decode_moe_opt;
using o::Bytes;
using BF = __nv_bfloat16;

#define GPU(...) do { const cudaError_t e_ = (__VA_ARGS__); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA failure at line %d: %s\n", __LINE__, cudaGetErrorString(e_)); \
    std::exit(2); } } while (0)

constexpr int H = kHiddenSize, D = kHeadDim, Q = kQLoraRank, Inter = kMoeInterSize;
constexpr int Ms[] = {1, 8, 32, 64, 128, 192}; // ascending
constexpr int Mmax = Ms[std::size(Ms) - 1];
constexpr int Routes = 3; // of attention
constexpr int LayerPages = 4, PoolPages = 64, KvSource = 1; // compressed KV of the fixture
int g_sms = 48;
cudaStream_t S{};

int g_checks = 0, g_failed = 0;
bool expect(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (ok) return true;
    ++g_failed;
    std::va_list args;
    va_start(args, fmt);
    std::fputs("FAIL ", stdout);
    std::vprintf(fmt, args);
    std::puts("");
    va_end(args);
    return false;
}

// ---------------------------------------------------------------- device memory
// Return only when S is done, so the host memory may be freed or read.
template <class T> void to_device(T* dst, const T* src, size_t n) {
    GPU(cudaMemcpyAsync(dst, src, n * sizeof(T), cudaMemcpyHostToDevice, S));
    GPU(cudaStreamSynchronize(S));
}
struct Arena {
    std::vector<void*> all;
    Arena() = default;
    Arena(const Arena&) = delete;
    template <class T> T* alloc(size_t n) {
        void* p{};
        GPU(cudaMalloc(&p, n * sizeof(T)));
        GPU(cudaMemsetAsync(p, 0, n * sizeof(T), S));
        all.push_back(p);
        return static_cast<T*>(p);
    }
    template <class T> T* upload(const std::vector<T>& v, size_t spare = 0) {
        T* p = alloc<T>(v.size() + spare);
        to_device(p, v.data(), v.size());
        return p;
    }
    BF* bf16(const Bytes& b) { return reinterpret_cast<BF*>(upload(b)); }
    ~Arena() { if (S) cudaStreamSynchronize(S); for (void* p : all) cudaFree(p); }
};
template <class T, class U> std::vector<T> host(const U* p, size_t n) {
    std::vector<T> v(n * sizeof(U) / sizeof(T));
    GPU(cudaMemcpyAsync(v.data(), p, n * sizeof(U), cudaMemcpyDeviceToHost, S));
    GPU(cudaStreamSynchronize(S));
    return v;
}
// Every output starts as NaN, so an element that no kernel writes shows.
template <class T> T* poison(T* p, size_t n) { GPU(cudaMemsetAsync(p, 0xff, n * sizeof(T), S)); return p; }

// One uploaded matrix.
struct Dev {
    const uint8_t *w = nullptr, *s = nullptr;
    int rows = 0, cols = 0;
    Fp8WeightView view() const { Fp8WeightView v; v.weight = w; v.scale = s; v.rows = rows; v.cols = cols; return v; }
};
Dev upload(Arena& mem, const o::Mat& a) { return {mem.upload(a.w), mem.upload(a.s), a.rows, a.cols}; }

// ---------------------------------------------------------------- kernels, chosen as in the runtime
// Buffers for the largest world_size and Mmax rows. The ranks take turns.
struct Buffers {
    Arena mem;
    BF* q = mem.alloc<BF>(size_t(Mmax) * kNumHeads * D);
    uint8_t* act = mem.alloc<uint8_t>(size_t(Mmax) * kNumHeads * D);
    uint8_t* act_sc = mem.alloc<uint8_t>(size_t(Mmax) * kNumHeads * D / 32);
    float* split_o = mem.alloc<float>(size_t(Mmax) * kNumHeads * 3 * D);
    float* split_ml = mem.alloc<float>(size_t(Mmax) * kNumHeads * 3 * 2);
    uint8_t* mid = mem.alloc<uint8_t>(size_t(Mmax) * tp::kOMidDim);
    uint8_t* mid_sc = mem.alloc<uint8_t>(size_t(Mmax) * tp::kOMidDim / 32);
    float *y = mem.alloc<float>(size_t(Mmax) * H), *shared = mem.alloc<float>(size_t(Mmax) * H), *z2b = mem.alloc<float>(size_t(Mmax) * H);
    uint8_t* sh = mem.alloc<uint8_t>(size_t(Mmax) * Inter);
    uint8_t* sh_sc = mem.alloc<uint8_t>(size_t(Mmax) * Inter / 32);
    float* sh_scratch = mem.alloc<float>(size_t(2) * Mmax * Inter);
    uint32_t* sh_ctr = mem.alloc<uint32_t>(size_t(Mmax / 32 + 1) * (Inter / 32));
    uint8_t* pair = mem.alloc<uint8_t>(size_t(Mmax) * kTopK * Inter);
    uint8_t* pair_sc = mem.alloc<uint8_t>(size_t(Mmax) * kTopK * Inter / 32);
    uint32_t* ticket = mem.alloc<uint32_t>(moe_w2::ticket_words(moe_w2::kTp3InterPerRank, Mmax, Mmax, H));
    uint32_t* work = mem.alloc<uint32_t>(64);
};

// What attention reads besides Q. One slot per row, whose own KV row is the last one of its window.
struct Kv {
    const BF *cur, *ring;
    const uint8_t* pool;
    const int32_t *win_prev, *pages, *topk, *topk_n, *slot, *pos;
    const float* freqs;
    int max_pos;
};

// Whether a pass of m rows runs the kernels of 128 rows: always up to there, above with DS41_DECODE_M192_FAST.
bool fused(unsigned bit, int m) { return m <= m192_fast::max_m(m192_fast::kernel_on(m192_fast::mask(), bit, m, true, true)); }

void launch_wq_b(const Dev& w, const uint8_t* a, const uint8_t* sa, const Kv& kv, BF* q, int m, int heads, int row_off) {
    if (fused(m192_fast::kQkv, m)) {
        GPU(df::launch_wq_b_rope_p12(a, sa, w.w, w.s, q, m, heads * D, Q, row_off, kv.pos, kv.freqs, S));
        return;
    }
    GPU(launch_linear_fp8_prequant(a, sa, w.view(), q, true, m, heads * D, Q, row_off, 0, S));
    const int per = std::min(8, heads);
    rt_rope_tail64_bf16_kernel<<<dim3((heads + per - 1) / per, m), dim3(32, per), 0, S>>>(q, kv.pos, kv.freqs, m, heads, D, false);
    GPU(cudaGetLastError());
}

// Route 0: decode with DS41_BATCH_INVARIANT_EXACT. 1: CQSP v2. 2: P15K, prefill.
void launch_attention(int route, const Kv& kv, const void* sink, uint32_t sink_dt, Buffers& b, int m, int heads, int head_base, int ratio) {
    const float scale = 1.0f / std::sqrt(float(D));
    if (route == 0) {
        longctx::launch_flash_decode_cqsp_splitk<false>(
            b.q, kv.cur, kv.ring, kv.win_prev, kv.pool, nullptr, kv.pages, kv.topk, kv.topk_n, nullptr, kv.slot, kv.pos, sink, sink_dt,
            kv.freqs, nullptr, b.act, b.act_sc, b.split_o, b.split_ml, scale, m, heads, head_base, 0, 1, KvSource, ratio, LayerPages,
            kv.max_pos >= 16384 ? 16384 : 64, ratio > 0 ? 3 : 1, S);
    } else if (route == 1) {
        GPU(cudaFuncSetAttribute(rt_csa2_swa_flash_attn_cqsp_v2_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176));
        GPU(cudaFuncSetAttribute(rt_csa2_swa_flash_attn_cqsp_v2_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176));
        for (int i = 0; i < tp::num_head16_windows(heads); ++i) {
            const auto hw = tp::head16_window(heads, i);
            const size_t d0 = size_t(hw.first) * D;
            auto kernel = hw.heads == 16 ? rt_csa2_swa_flash_attn_cqsp_v2_kernel<16> : rt_csa2_swa_flash_attn_cqsp_v2_kernel<8>;
            kernel<<<dim3(hw.tiles, m), 128, 50176, S>>>(
                b.q + d0, kv.cur, kv.ring, kv.win_prev, kv.pool, kv.pages, kv.topk, kv.topk_n, kv.slot, kv.pos, sink, sink_dt, kv.freqs,
                nullptr, b.act + d0, b.act_sc + d0 / 32, scale, m, heads, head_base + hw.first, 0, 1, KvSource, ratio, LayerPages, -1, nullptr);
        }
    } else {
        GPU(prefill_p15k::launch_p15k_csa2_flash_attn_opt(
            b.q, kv.cur, kv.ring, kv.win_prev, kv.pool, kv.pages, kv.topk, kv.topk_n, kv.slot, kv.pos, sink, sink_dt, kv.freqs, nullptr,
            b.act, b.act_sc, scale, m, heads, head_base, 0, 1, KvSource, ratio, LayerPages, S));
    }
    GPU(cudaGetLastError());
}

void launch_wo_a(const Dev& w, Buffers& b, int m, const tp::AttnShard& s, int group_base) {
    constexpr int R = kOLoraRank, K = tp::kGroupInDim;
    if (m <= int(z2b::kZ2bWoaMaxM)) {
        GPU(df::launch_wo_a_fp8_p12(b.act, b.act_sc, w.w, w.s, b.mid, b.mid_sc, m, R, K, s.groups, group_base * R, S));
    } else {
        GPU(launch_linear_fp8_prequant(b.act, b.act_sc, w.view(), nullptr, true, m, R, K, group_base * R, 0, S, s.groups, s.groups * K, K,
                                       s.o_mid, R, R, b.mid, b.mid_sc));
    }
}

void launch_wo_b(const Dev& w, Buffers& b, int m, int o_mid, int col_off) {
    if (m <= 128) GPU(df::launch_wo_b_p12(b.mid, b.mid_sc, w.w, w.s, b.y, m, H, o_mid, col_off, w.cols, S));
    else GPU(launch_linear_fp8_prequant(b.mid, b.mid_sc, w.view(), b.y, false, m, H, o_mid, 0, col_off, S));
}

void launch_shared_w1w3(const Dev& w1, const Dev& w3, const uint8_t* a, const uint8_t* sa, Buffers& b, int m) {
    const int n = w1.rows;
    if (m <= df::kSharedW1W3P12MaxM) {
        GPU(df::launch_shared_w1w3_swiglu_quant_p12(a, sa, w1.w, w1.s, w3.w, w3.s, b.sh_scratch, b.sh_ctr, b.sh, b.sh_sc, m, n, H, S));
    } else if (fused(m192_fast::kSharedSide, m)) {
        rt_shared_w1w3_swiglu_quant_decode_kernel<2><<<dim3((n + 31) / 32, (m + 31) / 32), 128, 0, S>>>(
            a, sa, w1.w, w1.s, w3.w, w3.s, b.sh, b.sh_sc, m, n, H);
    } else {
        rt_shared_w1w3_swiglu_quant_kernel<<<dim3((n + 63) / 64, (m + 127) / 128), 256, 0, S>>>(
            a, sa, w1.w, w1.s, w3.w, w3.s, b.sh, b.sh_sc, m, n, H);
    }
    GPU(cudaGetLastError());
}

void launch_shared_w2(const Dev& w2, Buffers& b, int m) {
    if (fused(m192_fast::kSharedSide, m)) GPU(df::launch_shared_w2_p12(b.sh, b.sh_sc, w2.w, w2.s, b.shared, m, H, w2.cols, 0, w2.cols, S));
    else GPU(launch_linear_fp8_prequant(b.sh, b.sh_sc, w2.view(), b.shared, false, m, H, w2.cols, 0, 0, S));
}

// Pointer tables with one entry per global expert id. An offset of null means raw scales.
struct Experts {
    const uint8_t *const *w1, *const *s1, *const *w3, *const *s3, *const *w2, *const *s2;
    const uint32_t *const *o1, *const *o3, *const *o2;
};
struct Csr { const int32_t *active, *offs, *rows, *n_active; const float* rw; const uint8_t* slot; int pairs; };

void launch_w1w3(const Experts& e, const Csr& r, const uint8_t* a, const uint8_t* sa, Buffers& b, int m, int inter) {
    GPU(cudaMemsetAsync(b.work, 0, 2 * sizeof(uint32_t), S));
    GPU(dm::launch_decode_w1w3_p13c(a, sa, r.rows, r.rw, r.offs, r.active, e.w1, e.s1, e.o1, e.w3, e.s3, e.o3, b.pair, b.pair_sc, m, H, inter,
                                    g_sms, r.n_active, b.work, S));
}
void launch_w2(const Experts& e, const Csr& r, Buffers& b, int m, int inter) {
    GPU(dm::launch_decode_w2_fused_combine_p13c(b.pair, b.pair_sc, r.offs, r.active, r.n_active, e.w2, e.s2, e.o2, r.rows, r.slot, b.shared,
                                                b.y, b.ticket, b.work + 1, m, inter, H, g_sms, S, -1, nullptr, nullptr));
}

// ---------------------------------------------------------------- one rank
// Host copies of one output per rank, joined by columns.
Bytes join(const std::vector<const Bytes*>& parts, int m) { return o::join_cols(parts, size_t(m)); }
template <class Out, class F> Bytes join(const std::vector<Out>& ranks, int m, F field) {
    std::vector<const Bytes*> p;
    for (const Out& r : ranks) p.push_back(&field(r));
    return join(p, m);
}
// No element is NaN any more: 0x7f and 0xff in E4M3, 0xff in UE8M0, 0xffff in BF16.
bool written(const Bytes& b, bool bf16 = false) {
    if (bf16) { for (size_t i = 0; i < b.size(); i += 2) if (b[i] == 0xff && b[i + 1] == 0xff) return false; return true; }
    return std::find(b.begin(), b.end(), uint8_t(0xff)) == b.end();
}
enum class Z2b { None, Same, Different };

struct AttnWeights {
    Dev wq_b, wo_a, wo_b;
    const void* sink = nullptr;
    uint32_t sink_dt = 0;
    bool presharded = false; // only the heads of the rank, see LayerWeights::attn_sharded_in_pack
};
struct AttnOut {
    Bytes q, act[Routes], act_sc[Routes], mid, mid_sc;
    std::vector<float> y;
    Z2b z2b = Z2b::None;
};
AttnOut run_attention(const AttnWeights& w, const tp::AttnShard& s, const uint8_t* qa, const uint8_t* qs, const Kv& kv, Buffers& b, int m,
                      int ratio, const z2b::RuntimeBridge* bridge = nullptr) {
    AttnOut r;
    const size_t flat = size_t(m) * s.heads * D, mid = size_t(m) * s.o_mid, out = size_t(m) * H;
    launch_wq_b(w.wq_b, qa, qs, kv, poison(b.q, flat), m, s.heads, s.wq_b_off(w.presharded));
    r.q = host<uint8_t>(b.q, flat);
    for (int route = Routes - 1; route >= 0; --route) { // wo_a goes on with route 0
        poison(b.act, flat);
        poison(b.act_sc, flat / 32);
        launch_attention(route, kv, w.sink, w.sink_dt, b, m, s.heads, s.head_off(w.presharded), ratio);
        r.act[route] = host<uint8_t>(b.act, flat);
        r.act_sc[route] = host<uint8_t>(b.act_sc, flat / 32);
    }
    poison(b.mid, mid);
    poison(b.mid_sc, mid / 32);
    launch_wo_a(w.wo_a, b, m, s, s.group_off(w.presharded));
    r.mid = host<uint8_t>(b.mid, mid);
    r.mid_sc = host<uint8_t>(b.mid_sc, mid / 32);
    poison(b.y, out);
    const int col_off = s.wo_b_col_off(w.wo_b.cols);
    launch_wo_b(w.wo_b, b, m, s.o_mid, col_off);
    r.y = host<float>(b.y, out);
    if (bridge && bridge->try_launch_wo_b(0, b.mid, b.mid_sc, poison(b.z2b, out), m, H, s.o_mid, col_off, df::decode_pdl_enabled(m), S)) {
        GPU(cudaGetLastError());
        r.z2b = std::memcmp(host<float>(b.z2b, out).data(), r.y.data(), out * sizeof(float)) == 0 ? Z2b::Same : Z2b::Different;
    }
    return r;
}
// The outputs that must be the same for every world_size, as the names of those that are not.
std::string differences(const std::vector<AttnOut>& ranks, const AttnOut& one, int m) {
    std::string bad;
    const auto cmp = [&](const char* name, auto field) { if (join(ranks, m, field) != field(one)) bad += std::string(" ") + name; };
    cmp("wq_b", [](const AttnOut& r) -> const Bytes& { return r.q; });
    static const char* const names[Routes] = {"attention", "attention(cqsp-v2)", "attention(p15k)"};
    for (int k = 0; k < Routes; ++k) {
        cmp(names[k], [k](const AttnOut& r) -> const Bytes& { return r.act[k]; });
        cmp((std::string(names[k]) + ".scale").c_str(), [k](const AttnOut& r) -> const Bytes& { return r.act_sc[k]; });
    }
    cmp("wo_a", [](const AttnOut& r) -> const Bytes& { return r.mid; });
    cmp("wo_a.scale", [](const AttnOut& r) -> const Bytes& { return r.mid_sc; });
    return bad;
}

struct MoeWeights { Dev sh1, sh3, sh2; Experts hybrid, raw; };
struct MoeOut {
    Bytes sh, sh_sc, pair, pair_sc;
    std::vector<float> shared, y;
    bool raw_same = true, tickets_free = true;
    Z2b z2b = Z2b::None;
};
// Without W2 at world_size 1: no kernel has that width, the exact sum takes its place.
MoeOut run_moe(const MoeWeights& w, const Csr& r, const uint8_t* a, const uint8_t* sa, Buffers& b, int m, const z2b::RuntimeBridge* bridge = nullptr) {
    MoeOut x;
    const int inter = w.sh1.rows;
    const size_t sh = size_t(m) * inter, pair = size_t(r.pairs) * inter, out = size_t(m) * H;
    poison(b.sh, sh);
    poison(b.sh_sc, sh / 32);
    launch_shared_w1w3(w.sh1, w.sh3, a, sa, b, m);
    x.sh = host<uint8_t>(b.sh, sh);
    x.sh_sc = host<uint8_t>(b.sh_sc, sh / 32);
    if (inter != Inter) {
        poison(b.shared, out);
        launch_shared_w2(w.sh2, b, m);
        x.shared = host<float>(b.shared, out);
        if (bridge && bridge->try_launch_shared_w2(0, b.sh, b.sh_sc, poison(b.z2b, out), m, H, inter, S, {}, df::decode_pdl_enabled(m),
                                                   df::decode_tide_enabled())) {
            GPU(cudaGetLastError());
            x.z2b = std::memcmp(host<float>(b.z2b, out).data(), x.shared.data(), out * sizeof(float)) == 0 ? Z2b::Same : Z2b::Different;
        }
    }
    for (const Experts* e : {&w.hybrid, &w.raw}) {
        poison(b.pair, pair);
        poison(b.pair_sc, pair / 32);
        launch_w1w3(*e, r, a, sa, b, m, inter);
        Bytes act = host<uint8_t>(b.pair, pair), sc = host<uint8_t>(b.pair_sc, pair / 32);
        std::vector<float> y;
        if (inter != Inter) {
            poison(b.y, out);
            launch_w2(*e, r, b, m, inter);
            y = host<float>(b.y, out);
            for (uint32_t t : host<uint32_t>(b.ticket, size_t(m) * H / 64)) x.tickets_free &= t == 0;
        }
        if (e == &w.hybrid) {
            x.pair = std::move(act);
            x.pair_sc = std::move(sc);
            x.y = std::move(y);
        } else {
            x.raw_same = act == x.pair && sc == x.pair_sc && y.size() == x.y.size() && std::memcmp(y.data(), x.y.data(), y.size() * sizeof(float)) == 0;
        }
    }
    return x;
}
std::string differences(const std::vector<MoeOut>& ranks, const MoeOut& one, int m, int pairs) {
    std::string bad;
    const auto cmp = [&](const char* name, int rows, auto field) { if (join(ranks, rows, field) != field(one)) bad += std::string(" ") + name; };
    cmp("shared.W1W3", m, [](const MoeOut& r) -> const Bytes& { return r.sh; });
    cmp("shared.W1W3.scale", m, [](const MoeOut& r) -> const Bytes& { return r.sh_sc; });
    cmp("experts.W1W3", pairs, [](const MoeOut& r) -> const Bytes& { return r.pair; });
    cmp("experts.W1W3.scale", pairs, [](const MoeOut& r) -> const Bytes& { return r.pair_sc; });
    return bad;
}

// The FP32 sum over the ranks against the exact one.
template <class Out> o::Err sum_error(const std::vector<Out>& ranks, std::vector<float> Out::*field, const std::vector<double>& exact) {
    std::vector<std::vector<float>> y;
    for (const Out& r : ranks) y.push_back(r.*field);
    return o::error(o::reduce(y), exact);
}

// ---------------------------------------------------------------- weights of one rank
Experts upload_experts(Arena& mem, const std::vector<o::Expert>& e, const std::vector<int>& ids, bool hybrid) {
    std::vector<const uint8_t*> w[3], s[3];
    std::vector<const uint32_t*> off[3];
    for (int k = 0; k < 3; ++k) { w[k].resize(kNumRoutedExperts); s[k].resize(kNumRoutedExperts); off[k].resize(kNumRoutedExperts); }
    for (size_t i = 0; i < e.size(); ++i) {
        const o::Mat* mats[3] = {&e[i].w1, &e[i].w3, &e[i].w2};
        for (int k = 0; k < 3; ++k) {
            const int id = ids[i];
            w[k][id] = mem.upload(mats[k]->w);
            if (!hybrid) { s[k][id] = mem.upload(mats[k]->s); continue; }
            std::vector<uint32_t> rows;
            s[k][id] = mem.upload(o::encode_scales(*mats[k], rows), 64); // kernels read whole words
            off[k][id] = mem.upload(rows);
        }
    }
    return {mem.upload(w[0]), mem.upload(s[0]), mem.upload(w[1]), mem.upload(s[1]), mem.upload(w[2]), mem.upload(s[2]),
            mem.upload(off[0]), mem.upload(off[1]), mem.upload(off[2])};
}
MoeWeights upload_moe(Arena& mem, const o::Layer& l, int first, int inter) {
    std::vector<o::Expert> e;
    for (const o::Expert& x : l.experts) e.push_back(o::slice_expert(x, first, inter));
    return {upload(mem, o::rows_of(l.sh1, first, inter)), upload(mem, o::rows_of(l.sh3, first, inter)), upload(mem, o::cols_of(l.sh2, first, inter)),
            upload_experts(mem, e, l.ids, true), upload_experts(mem, e, l.ids, false)};
}
AttnWeights upload_heads(Arena& mem, const o::Layer& l, const o::Slice& s) {
    const size_t elem = l.sink.size() / kNumHeads;
    return {upload(mem, o::rows_of(l.wq_b, s.q0, s.q_rows)), upload(mem, o::rows_of(l.wo_a, s.mid0, s.mid)), upload(mem, o::cols_of(l.wo_b, s.mid0, s.mid)),
            mem.upload(o::sub(l.sink, elem, size_t(s.head0), size_t(s.heads), 0, elem)), l.sink_dt, true};
}
Csr upload_route(Arena& mem, const o::Route& r, const std::vector<int>& ids) {
    std::vector<int32_t> active;
    for (int32_t e : r.active) active.push_back(ids[size_t(e)]);
    return {mem.upload(active), mem.upload(r.offs), mem.upload(r.rows), mem.upload(std::vector<int32_t>{int32_t(active.size())}), mem.upload(r.rw),
            mem.upload(r.slot), r.pairs()};
}
// What RuntimeBridge asks of the weights of one rank.
struct Z2bSource {
    struct None { int num_layers = 0; std::vector<LayerWeights> layers; } none;
    LayerWeights lw;
    int r = 0;
    int start_layer = 0, end_layer = 1;
    int rank() const { return r; }
    int world_size() const { return 3; }
    bool has_layer(int l) const { return l == 0; }
    const LayerWeights& layer(int) const { return lw; }
    bool has_dspark() const { return false; }
    const None& dspark() const { return none; }
};

// ---------------------------------------------------------------- one layer
// Inputs shared by all layers, Mmax rows. Row r is the same for every M.
struct Inputs {
    Arena mem;
    uint8_t *x = mem.alloc<uint8_t>(size_t(Mmax) * H), *xs = mem.alloc<uint8_t>(size_t(Mmax) * H / 32);
    BF* ring = mem.bf16(o::bf16_bytes(Mmax * kSwaWindow * D, 0.0f, 1.0f, 21));
    Kv kv{};
    int short_windows = 0;
    Inputs() {
        const BF* in = mem.bf16(o::bf16_bytes(Mmax * H, 0.0f, 1.0f, 20));
        launch_act_quant_mxfp8(in, x, xs, Mmax, H, S);
        GPU(cudaGetLastError());
        std::mt19937_64 rng(22);
        std::vector<int32_t> prev(size_t(Mmax) * kSwaWindow, -1), pages(size_t(Mmax) * kNumKvSources * LayerPages, -1), topk(size_t(Mmax) * kIndexTopK, -1),
            topk_n(Mmax), slot(Mmax), pos(Mmax);
        for (int m = 0; m < Mmax; ++m) {
            slot[m] = Mmax - 1 - m;
            pos[m] = m % 5 == 3 ? 3 + m % 90 : 400 + 97 * m; // some windows are not full yet
            prev[size_t(m) * kSwaWindow + std::min(pos[m], kSwaWindow - 1)] = m;
            for (int p = 0; p < LayerPages; ++p) pages[(size_t(slot[m]) * kNumKvSources + KvSource) * LayerPages + p] = int32_t(rng() % PoolPages);
            for (int c = 0; c < LayerPages * kv_layout::kKvPageTokens; ++c)
                if (rng() % 8 < unsigned(1 + m % 8)) topk[size_t(m) * kIndexTopK + topk_n[m]++] = c;
        }
        // Compressed KV: 512 E2M1 values, then one E4M3 scale per 16 of them, 0.125 to 0.5.
        Bytes pool(size_t(PoolPages) * kv_layout::kKvPageTokens * kKvEntryBytes);
        for (size_t i = 0; i < pool.size(); ++i) pool[i] = i % kKvEntryBytes < D / 2 ? uint8_t(rng()) : uint8_t(0x20 + rng() % 17);
        std::vector<float> freqs(32);
        for (int j = 0; j < 32; ++j) freqs[j] = float(std::pow(10000.0, -2.0 * j / 64));
        kv = {nullptr, ring, mem.upload(pool), mem.upload(prev), mem.upload(pages), mem.upload(topk), mem.upload(topk_n), mem.upload(slot),
              mem.upload(pos), mem.upload(freqs), *std::max_element(pos.begin(), pos.end())};
    }
};

struct World {
    int size;
    std::vector<AttnWeights> heads; // presharded
    std::vector<MoeWeights> moe;
};

const char* text(Z2b z) { return z == Z2b::Same ? "same bits" : z == Z2b::Different ? "DIFFERENT" : "not used"; }
std::vector<int> first_rows(int m) { std::vector<int> v(m); for (int i = 0; i < m; ++i) v[i] = i; return v; }

void test_layer(const std::string& name, const o::Layer& l, Inputs& in, Buffers& b, bool synthetic) {
    std::printf("\n%s: %zu experts\n", name.c_str(), l.ids.size());
    Arena mem;
    const Dev wq_a = upload(mem, l.wq_a), wkv = upload(mem, l.wkv);
    const void *q_norm = mem.upload(l.q_norm), *kv_norm = mem.upload(l.kv_norm);
    const AttnWeights full{upload(mem, l.wq_b), upload(mem, l.wo_a), upload(mem, l.wo_b), mem.upload(l.sink), l.sink_dt, false};
    const MoeWeights full_moe = upload_moe(mem, l, 0, Inter);
    std::vector<World> worlds;
    for (int size : {4, 3}) {
        World w{size, {}, {}};
        for (int r = 0; r < size; ++r) {
            const o::Slice& s = o::slice_of(r, size);
            w.heads.push_back(upload_heads(mem, l, s));
            w.moe.push_back(upload_moe(mem, l, s.inter0, s.inter));
        }
        worlds.push_back(std::move(w));
    }

    // wq_a and wkv. Every rank runs all rows at world_size 3. The slices are those of the early-work path.
    BF *qr = mem.alloc<BF>(size_t(Mmax) * Q), *kv = mem.alloc<BF>(size_t(Mmax) * D), *part = mem.alloc<BF>(size_t(Mmax) * Q);
    for (int m : Ms) {
        const auto rows = [&](const Dev& w, BF* out, tp::Range (*range)(int, int), const char* what) {
            GPU(launch_linear_fp8_prequant(in.x, in.xs, w.view(), poison(out, size_t(m) * w.rows), true, m, w.rows, H, 0, 0, S));
            const Bytes one = host<uint8_t>(out, size_t(m) * w.rows);
            expect(written(one, true), "%s: M=%d has NaN", what, m);
            for (int size : {3, 4}) {
                std::vector<Bytes> p;
                for (int r = 0; r < size; ++r) {
                    const auto n = range(r, size);
                    GPU(launch_linear_fp8_prequant(in.x, in.xs, w.view(), poison(part, size_t(m) * n.size()), true, m, int(n.size()), H, int(n.first), 0, S));
                    p.push_back(host<uint8_t>(part, size_t(m) * n.size()));
                }
                std::vector<const Bytes*> q;
                for (const Bytes& x : p) q.push_back(&x);
                expect(join(q, m) == one, "%s: M=%d, rows of %d ranks differ from world_size 1", what, m, size);
            }
        };
        rows(wq_a, qr, tp::q_lora_range, "wq_a");
        rows(wkv, kv, tp::kv_latent_range, "wkv");
    }
    uint8_t *qa = mem.alloc<uint8_t>(size_t(Mmax) * Q), *qs = mem.alloc<uint8_t>(size_t(Mmax) * Q / 32);
    rt_kv_win_norm_rope_fp8qdq_kernel<<<Mmax, 256, 0, S>>>(kv, kv_norm, l.kv_norm_dt, in.kv.pos, in.kv.freqs, Mmax, kRmsNormEps);
    rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<Mmax, 256, 0, S>>>(qr, q_norm, l.q_norm_dt, qa, qs, Mmax, Q, kRmsNormEps);
    GPU(cudaGetLastError());
    Kv kvs = in.kv;
    kvs.cur = kv;

    // The Z2B copies the runtime would make for each rank.
    std::vector<std::unique_ptr<z2b::RuntimeBridge>> bridges;
    bool z2b_off = false;
    for (int r = 0; r < 3; ++r) {
        Z2bSource src;
        src.r = r;
        src.lw.bound = true;
        src.lw.wo_b = full.wo_b.view();
        src.lw.shared_w1 = worlds[1].moe[r].sh1.view();
        src.lw.shared_w3 = worlds[1].moe[r].sh3.view();
        src.lw.shared_w2 = worlds[1].moe[r].sh2.view();
        bridges.push_back(std::make_unique<z2b::RuntimeBridge>());
        const bool on = bridges[r]->init_from_runtime_weights(src, src, H, kIndexHeads * kIndexHeadDim, Q, [](int) { return false; }, S);
        const auto& st = bridges[r]->stats();
        z2b_off |= st.disabled_by_env || st.disabled_by_ram_floor;
        expect(!st.disabled_by_error, "Z2B: rank %d could not be encoded or verified", r);
        if (synthetic && !z2b_off)
            expect(on && st.encoded_wo_b == 1 && st.encoded_shared_w2 == 1, "Z2B: rank %d encoded %u wo_b and %u shared W2", r,
                   st.encoded_wo_b, st.encoded_shared_w2);
    }
    if (z2b_off) std::puts("  Z2B is off (environment or too little free memory), so it is not compared");

    std::vector<Csr> csr;
    std::vector<o::Route> routes;
    for (int m : Ms) { routes.push_back(o::route(m, int(l.ids.size()), 23)); csr.push_back(upload_route(mem, routes.back(), l.ids)); }

    std::puts("     M   relative RMS error of the sums: wo_b TP1 / TP4 / TP3 (ratio)   shared W2 TP4 / TP3 (ratio)   MoE TP4 / TP3 (ratio)   Z2B");
    for (size_t i = 0; i < std::size(Ms); ++i) {
        const int m = Ms[i];
        o::Err wo[2], sh[2], moe[2];
        double wo1 = 0;
        Z2b z_wo = Z2b::None, z_sh = Z2b::None;
        // Attention without compressed KV, then with it.
        for (int ratio : {0, 2}) {
            const AttnOut one = run_attention(full, tp::attn_shard(0, 1), qa, qs, kvs, b, m, ratio);
            bool ok = written(one.q, true) && written(one.mid) && written(one.mid_sc);
            for (int k = 0; k < Routes; ++k) ok = ok && written(one.act[k]) && written(one.act_sc[k]);
            expect(ok, "attention: M=%d ratio=%d, world_size 1 has NaN", m, ratio);
            std::vector<double> exact(size_t(m) * H);
            o::add_matmul(exact, o::decode_act(one.mid.data(), one.mid_sc.data(), m, tp::kOMidDim).data(), first_rows(m), l.wo_b);
            wo1 = std::max(wo1, o::error(one.y, exact).rms);
            o::Err four;
            for (const World& w : worlds) for (bool presharded : {false, true}) {
                std::vector<AttnOut> r;
                for (int k = 0; k < w.size; ++k)
                    r.push_back(run_attention(presharded ? w.heads[k] : full, tp::attn_shard(k, w.size), qa, qs, kvs, b, m, ratio,
                                              w.size == 3 && !presharded ? bridges[k].get() : nullptr));
                const std::string bad = differences(r, one, m);
                expect(bad.empty(), "attention: M=%d ratio=%d world_size=%d%s: differs from world_size 1 in%s", m, ratio, w.size,
                       presharded ? " (sharded pack)" : "", bad.c_str());
                const o::Err e = sum_error(r, &AttnOut::y, exact);
                if (w.size == 4) { four = e; expect(e.finite && e.rms < o::kRmsAbsLimit, "wo_b: M=%d world_size=4, error %.2e", m, e.rms); }
                else expect(o::acceptable(e, four), "wo_b: M=%d ratio=%d, error %.2e of three ranks, %.2e of four", m, ratio, e.rms, four.rms);
                if (e.rms > wo[w.size == 3].rms) wo[w.size == 3] = e;
                for (const AttnOut& x : r) {
                    expect(x.z2b != Z2b::Different, "wo_b: M=%d, Z2B and FP8 give different bits", m);
                    if (x.z2b == Z2b::Same) z_wo = Z2b::Same;
                }
            }
        }
        // Shared expert and routed experts.
        const Csr& c = csr[i];
        const MoeOut one = run_moe(full_moe, c, in.x, in.xs, b, m);
        expect(written(one.sh) && written(one.sh_sc) && written(one.pair) && written(one.pair_sc), "MoE: M=%d, world_size 1 has NaN", m);
        expect(one.raw_same, "MoE: M=%d world_size=1, hybrid and raw scales give different bits", m);
        std::vector<double> shared(size_t(m) * H);
        o::add_matmul(shared, o::decode_act(one.sh.data(), one.sh_sc.data(), m, Inter).data(), first_rows(m), l.sh2);
        std::vector<double> total = shared;
        const std::vector<float> act = o::decode_act(one.pair.data(), one.pair_sc.data(), c.pairs, Inter);
        const o::Route& rt = routes[i];
        for (size_t e = 0; e < rt.active.size(); ++e)
            o::add_matmul(total, act.data() + size_t(rt.offs[e]) * Inter, std::vector<int>(rt.rows.begin() + rt.offs[e], rt.rows.begin() + rt.offs[e + 1]),
                          l.experts[size_t(rt.active[e])].w2);
        for (const World& w : worlds) {
            std::vector<MoeOut> r;
            for (int k = 0; k < w.size; ++k) r.push_back(run_moe(w.moe[k], c, in.x, in.xs, b, m, w.size == 3 ? bridges[k].get() : nullptr));
            const std::string bad = differences(r, one, m, c.pairs);
            expect(bad.empty(), "MoE: M=%d world_size=%d differs from world_size 1 in%s", m, w.size, bad.c_str());
            const int k3 = w.size == 3;
            sh[k3] = sum_error(r, &MoeOut::shared, shared);
            moe[k3] = sum_error(r, &MoeOut::y, total);
            for (int k = 0; k < w.size; ++k) {
                expect(r[k].raw_same, "MoE: M=%d world_size=%d rank %d, hybrid and raw scales give different bits", m, w.size, k);
                expect(r[k].tickets_free, "MoE: M=%d world_size=%d rank %d leaves tickets behind", m, w.size, k);
                expect(r[k].z2b != Z2b::Different, "shared W2: M=%d rank %d, Z2B and FP8 give different bits", m, k);
                if (r[k].z2b == Z2b::Same) z_sh = Z2b::Same;
            }
        }
        expect(sh[0].finite && sh[0].rms < o::kRmsAbsLimit && moe[0].finite && moe[0].rms < o::kRmsAbsLimit,
               "MoE: M=%d world_size=4, errors %.2e and %.2e", m, sh[0].rms, moe[0].rms);
        expect(o::acceptable(sh[1], sh[0]), "shared W2: M=%d, error %.2e of three ranks, %.2e of four", m, sh[1].rms, sh[0].rms);
        expect(o::acceptable(moe[1], moe[0]), "experts W2: M=%d, error %.2e of three ranks, %.2e of four", m, moe[1].rms, moe[0].rms);
        if (synthetic && !z2b_off && m <= 48) expect(z_wo == Z2b::Same && z_sh == Z2b::Same, "Z2B: M=%d did not run", m);
        std::printf("  %4d   %.2e / %.2e / %.2e (%.2f)   %.2e / %.2e (%.2f)   %.2e / %.2e (%.2f)   wo_b %s, shared W2 %s\n", m, wo1, wo[0].rms, wo[1].rms,
                    wo[1].rms / wo[0].rms, sh[0].rms, sh[1].rms, sh[1].rms / sh[0].rms, moe[0].rms, moe[1].rms, moe[1].rms / moe[0].rms,
                    text(z_wo), text(z_sh));
    }

    // One wrong number in rank 2 at a time: `rank * local_size`, which is right on every rank of world_size 4.
    const int m = 8;
    const AttnOut one = run_attention(full, tp::attn_shard(0, 1), qa, qs, kvs, b, m, 2);
    std::vector<double> exact(size_t(m) * H);
    o::add_matmul(exact, o::decode_act(one.mid.data(), one.mid_sc.data(), m, tp::kOMidDim).data(), first_rows(m), l.wo_b);
    std::vector<AttnOut> good;
    for (int k = 0; k < 3; ++k) good.push_back(run_attention(full, tp::attn_shard(k, 3), qa, qs, kvs, b, m, 2));
    struct Plant { const char* what; int tp::AttnShard::*field; int value; const char* seen; };
    for (const Plant& p : {Plant{"first row of wq_b 16384", &tp::AttnShard::q_first, 16384, " wq_b"},
                           Plant{"first head 32", &tp::AttnShard::head_first, 32, " attention"},
                           Plant{"first output group 4", &tp::AttnShard::group_first, 4, " wo_a"},
                           Plant{"first column of wo_b 4096", &tp::AttnShard::o_mid_first, 4096, " sum"}}) {
        tp::AttnShard s = tp::attn_shard(2, 3);
        s.*p.field = p.value;
        std::vector<AttnOut> r = good;
        r[2] = run_attention(full, s, qa, qs, kvs, b, m, 2);
        const std::string seen = (differences(r, one, m) + (sum_error(r, &AttnOut::y, exact).rms < o::kRmsAbsLimit ? "" : " sum"));
        expect(seen.find(p.seen) != std::string::npos, "self-check: rank 2 with %s was not noticed (seen:%s)", p.what, seen.c_str());
    }
    good[2].y.assign(good[2].y.size(), 0.0f);
    expect(sum_error(good, &AttnOut::y, exact).rms > o::kRmsAbsLimit, "self-check: a missing rank 2 was not noticed");
    const MoeOut one_moe = run_moe(full_moe, csr[1], in.x, in.xs, b, m);
    std::vector<MoeOut> r;
    for (int k = 0; k < 3; ++k) r.push_back(run_moe(k < 2 ? worlds[1].moe[k] : upload_moe(mem, l, 2 * kMoeInterPerRank, 768), csr[1], in.x, in.xs, b, m));
    expect(differences(r, one_moe, m, csr[1].pairs).find("experts.W1W3") != std::string::npos, "self-check: experts of rank 2 from row 1152 were not noticed");
}

// ---------------------------------------------------------------- LM head
struct Winners { std::vector<double> score; std::vector<int32_t> id; };
bool same(const Winners& a, const Winners& b) {
    return a.id == b.id && a.score.size() == b.score.size() && std::memcmp(a.score.data(), b.score.data(), a.score.size() * sizeof(double)) == 0;
}
// The reduction over the ranks: highest score, then the lower token.
Winners best_of(const std::vector<Winners>& ranks) {
    Winners w = ranks[0];
    for (const Winners& r : ranks) for (size_t m = 0; m < w.id.size(); ++m)
        if (r.score[m] > w.score[m] || (r.score[m] == w.score[m] && r.id[m] < w.id[m])) { w.score[m] = r.score[m]; w.id[m] = r.id[m]; }
    return w;
}

void test_head(const Bytes& head) {
    std::puts("\nLM head");
    constexpr int V = kVocabSize, CertM = 64, Vmax = 43104;
    Arena mem;
    const BF* w = mem.bf16(head);
    const BF* x = mem.bf16(o::bf16_bytes(Mmax * H, 0.0f, 1.0f, 30));
    float* logits = mem.alloc<float>(size_t(Mmax) * V);
    std::vector<uint64_t> seeds(Mmax), pos(Mmax);
    std::vector<float> temps(Mmax);
    for (int m = 0; m < Mmax; ++m) {
        seeds[m] = 0x9e3779b97f4a7c15ull * uint64_t(m + 1);
        pos[m] = uint64_t(100 + 7 * m);
        temps[m] = m % 3 == 0 ? 0.0f : m % 3 == 1 ? 0.7f : 1.0f;
    }
    const uint64_t *d_seeds = mem.upload(seeds), *d_pos = mem.upload(pos);
    const float* d_temps = mem.upload(temps);
    double* score = mem.alloc<double>(Mmax);
    int32_t* id = mem.alloc<int32_t>(Mmax);
    const auto dense = [&](int m, const BF* weights, int v, Bytes* out) {
        GPU(launch_linear_dense<false, 0>(x, weights, pack::DTYPE_BF16, poison(logits, size_t(m) * v), m, v, H, 1.0f, nullptr, S));
        if (out) *out = host<uint8_t>(logits, size_t(m) * v);
    };
    const auto sample = [&](int m, int v, int first) {
        rt_lm_head_local_argmax_kernel<<<m, 256, 0, S>>>(logits, d_seeds, d_pos, d_temps, score, id, m, v, first);
        GPU(cudaGetLastError());
        return Winners{host<double>(score, m), host<int32_t>(id, m)};
    };

    int8_t* i8 = mem.alloc<int8_t>(size_t(Vmax) * H);
    float *i8_scale = mem.alloc<float>(Vmax), *i8_norm = mem.alloc<float>(Vmax), *i8_bound = mem.alloc<float>(Vmax), *x_norm = mem.alloc<float>(CertM);
    double* coarse = mem.alloc<double>(size_t(CertM) * Vmax);
    unsigned long long *best = mem.alloc<unsigned long long>(CertM), *seed_v = mem.alloc<unsigned long long>(CertM);
    int32_t *surv = mem.alloc<int32_t>(size_t(CertM) * Vmax), *n_surv = mem.alloc<int32_t>(CertM);

    std::vector<Bytes> one(std::size(Ms));
    std::vector<Winners> winners(std::size(Ms));
    for (size_t i = 0; i < std::size(Ms); ++i) {
        dense(Ms[i], w, V, &one[i]);
        winners[i] = sample(Ms[i], V, 0);
    }
    for (int size : {4, 3}) {
        std::vector<std::vector<Bytes>> parts(std::size(Ms));
        std::vector<std::vector<Winners>> local(std::size(Ms));
        for (int r = 0; r < size; ++r) {
            const o::Slice& s = o::slice_of(r, size);
            const auto v = tp::vocab_range(r, size);
            expect(v.size() == s.vocab, "LM head: world_size=%d rank %d has %d rows, not %d", size, r, int(v.size()), s.vocab);
            const BF* rows = w + size_t(s.vocab0) * H; // rows of the rank's pack
            rt_cert_int8_build_kernel<<<s.vocab, 256, 0, S>>>(rows, i8, i8_scale, i8_norm, i8_bound, s.vocab, H);
            GPU(cudaGetLastError());
            CertInt8HeadView view;
            view.w_int8 = i8; view.row_scale = i8_scale; view.row_wnorm = i8_norm; view.row_bound = i8_bound;
            view.vocab_local = s.vocab; view.vocab_offset = int(v.first); view.hidden_size = H;
            for (size_t i = 0; i < std::size(Ms); ++i) {
                const int m = Ms[i];
                parts[i].emplace_back();
                dense(m, rows, s.vocab, &parts[i].back());
                local[i].push_back(sample(m, s.vocab, int(v.first)));
                if (m > CertM) continue;
                GPU(launch_rt_cert_int8_lmhead_pass1(x, view, x_norm, d_seeds, d_pos, d_temps, coarse, best, seed_v, n_surv, m, s.vocab, H, int(v.first), S));
                GPU(launch_rt_cert_int8_lmhead_rescore(x, rows, view, x_norm, seed_v, d_seeds, d_pos, d_temps, coarse, best, surv, n_surv, score, id, m,
                                                       s.vocab, H, int(v.first), S));
                expect(same({host<double>(score, m), host<int32_t>(id, m)}, local[i].back()),
                       "INT8 head: M=%d world_size=%d rank %d picks other tokens than BF16", m, size, r);
            }
        }
        for (size_t i = 0; i < std::size(Ms); ++i) {
            const int m = Ms[i];
            std::vector<const Bytes*> p;
            for (const Bytes& b : parts[i]) p.push_back(&b);
            expect(join(p, m) == one[i], "LM head: M=%d, logits of %d ranks differ from world_size 1", m, size);
            expect(same(best_of(local[i]), winners[i]), "LM head: M=%d, %d ranks sample other tokens than world_size 1", m, size);
        }
        if (size != 3) continue;
        int won[3] = {};
        for (int32_t t : winners.back().id) ++won[std::max(0, tp::vocab_owner(t, 3))];
        std::printf("  tokens sampled from ranks 0, 1, 2 at M=%d: %d, %d, %d\n", Mmax, won[0], won[1], won[2]);
        expect(won[2] > 0, "LM head: no sampled token is on rank 2, so its offset is not tested");
        dense(Mmax, w + size_t(o::kTp3[2].vocab0) * H, o::kTp3[2].vocab, nullptr);
        local.back()[2] = sample(Mmax, o::kTp3[2].vocab, 2 * o::kTp3[2].vocab);
        expect(!same(best_of(local.back()), winners.back()), "self-check: rank 2 with vocabulary offset 86144 was not noticed");
    }
}

// ---------------------------------------------------------------- width 768: registers, spills, times
template <class Kernel> void describe(const char* name, Kernel fn) {
    cudaFuncAttributes at{};
    int ctas = 0;
    GPU(cudaFuncGetAttributes(&at, fn));
    GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, fn, 128, 0));
    std::printf("  %-26s %3d registers %6zu B shared %4zu B stack %d CTAs/SM\n", name, at.numRegs, at.sharedSizeBytes, at.localSizeBytes, ctas);
}
template <class F> double median_ms(F launch) {
    cudaEvent_t a, z;
    GPU(cudaEventCreate(&a));
    GPU(cudaEventCreate(&z));
    std::vector<float> t(15);
    for (int i = -3; i < int(t.size()); ++i) {
        float ms = 0;
        GPU(cudaEventRecord(a, S));
        launch();
        GPU(cudaEventRecord(z, S));
        GPU(cudaEventSynchronize(z));
        GPU(cudaEventElapsedTime(&ms, a, z));
        if (i >= 0) t[size_t(i)] = ms;
    }
    GPU(cudaEventDestroy(a));
    GPU(cudaEventDestroy(z));
    std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end());
    return t[t.size() / 2];
}
// 384 expert ids share the weights of the test's experts, too many bytes for the L2 cache.
void width_768(const o::Layer& l, const Inputs& in, Buffers& b) {
    std::puts("\nExpert kernels at width 768");
    describe("W1/W3 M=1", dm::rt_moe_decode_w1w3_p15i_k16seq_kernel<16, true>);
    describe("W1/W3 M=2..6", dm::rt_moe_decode_w1w3_p13c_k32pp_kernel<8, true>);
    describe("W1/W3 M=7..16", dm::rt_moe_decode_w1w3_p13c_k32pp_kernel<16, true>);
    describe("W1/W3 M=17..", dm::rt_moe_decode_w1w3_p13c_k32pp_kernel<16, false>);
    describe("W2 M=1..8", dm::rt_moe_decode_w2_fast_p13c_kernel<768, 1, 2, true, true, true>);
    describe("W2 M=9..16", dm::rt_moe_decode_w2_fast_p13c_kernel<768, 1, 2, true, true, false>);
    describe("W2 M=17..48", dm::rt_moe_decode_w2_fast_p13c_kernel<768, 1, 2, true, false, false>);
    describe("W2 M=49..", dm::rt_moe_decode_w2_fast_p13c_kernel<768, 2, 2, true, false, false>);
    Arena mem;
    std::vector<int> all(kNumRoutedExperts);
    for (int i = 0; i < kNumRoutedExperts; ++i) all[size_t(i)] = i;
    const auto tables = [&](int inter) {
        std::vector<o::Expert> e;
        for (const o::Expert& x : l.experts) e.push_back(o::slice_expert(x, 0, inter));
        const Experts t = upload_experts(mem, e, l.ids, true);
        const auto spread = [&](auto p) { // the same pointer for every size()-th id
            auto v = host<std::decay_t<decltype(*p)>>(p, size_t(kNumRoutedExperts));
            const auto had = v;
            for (int i = 0; i < kNumRoutedExperts; ++i) v[size_t(i)] = had[size_t(l.ids[size_t(i) % l.ids.size()])];
            return mem.upload(v);
        };
        return Experts{spread(t.w1), spread(t.s1), spread(t.w3), spread(t.s3), spread(t.w2), spread(t.s2), spread(t.o1), spread(t.o3), spread(t.o2)};
    };
    const Experts w768 = tables(768), w576 = tables(576);
    std::puts("  W1/W3 + W2 of one layer, median ms          width 768   width 576   ratio (1.33 by bytes)");
    for (int m : Ms) {
        const Csr c = upload_route(mem, o::route(m, kNumRoutedExperts, 24), all);
        const auto time = [&](const Experts& e, int inter) {
            return median_ms([&] { launch_w1w3(e, c, in.x, in.xs, b, m, inter); launch_w2(e, c, b, m, inter); });
        };
        const double a = time(w768, 768), z = time(w576, 576);
        std::printf("  M=%-3d %5d (token, expert) pairs            %9.3f   %9.3f   %.2f\n", m, c.pairs, a, z, a / z);
    }
}

// ---------------------------------------------------------------- main
Bytes pack_head(const o::PackSet& p) {
    Bytes all;
    for (int r = 0; r < p.world(); ++r) {
        const auto t = p.ranks[size_t(r)]->get("head.weight");
        o::check(t.dtype == pack::DTYPE_BF16 && t.shape == std::vector<int>{o::slice_of(r, p.world()).vocab, H} && t.data.size() == size_t(t.shape[0]) * H * 2,
                 "head.weight of rank " + std::to_string(r) + " has the wrong shape");
        all.insert(all.end(), t.data.begin(), t.data.end());
    }
    return all;
}
Bytes random_head() {
    Bytes b(size_t(kVocabSize) * H * 2);
    o::parallel(kVocabSize, [&](int v) {
        std::mt19937_64 rng(uint64_t(v) + 40);
        for (int k = 0; k < H; ++k) {
            const float f = (float(uint32_t(rng()) >> 16) / 32768.0f - 1.0f) * 0.03f;
            std::memcpy(b.data() + (size_t(v) * H + k) * 2, reinterpret_cast<const uint8_t*>(&f) + 2, 2);
        }
    });
    return b;
}
bool same_layer(const o::Layer& a, const o::Layer& b) {
    bool ok = a.wq_a == b.wq_a && a.wkv == b.wkv && a.wq_b == b.wq_b && a.wo_a == b.wo_a && a.wo_b == b.wo_b && a.sh1 == b.sh1 && a.sh3 == b.sh3 &&
              a.sh2 == b.sh2 && a.q_norm == b.q_norm && a.kv_norm == b.kv_norm && a.sink == b.sink;
    for (size_t i = 0; i < a.experts.size(); ++i)
        ok = ok && a.experts[i].w1 == b.experts[i].w1 && a.experts[i].w3 == b.experts[i].w3 && a.experts[i].w2 == b.experts[i].w2;
    return ok;
}

int run(int argc, char** argv) {
    std::string dir, dir4;
    std::vector<int> layers{0, kNumLayers / 2};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tp4-pack" && i + 1 < argc) dir4 = argv[++i];
        else if (a == "--layers" && i + 1 < argc) {
            layers.clear();
            for (const char* p = argv[++i]; *p;) {
                char* end;
                const long l = std::strtol(p, &end, 10);
                o::check(end != p && (*end == ',' || !*end) && l >= 0 && l < kNumLayers, std::string("--layers: not a layer: ") + p);
                layers.push_back(int(l));
                p = *end ? end + 1 : end;
            }
            o::check(!layers.empty(), "--layers is empty");
        } else if (dir.empty() && !a.empty() && a[0] != '-') dir = a;
        else { std::fprintf(stderr, "usage: %s [PACK_DIR] [--layers 0,20] [--tp4-pack DIR]\n", argv[0]); return 2; }
    }
    o::check(dir4.empty() || !dir.empty(), "--tp4-pack needs the TP3 pack directory too");

    cudaDeviceProp prop{};
    GPU(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 1) { std::fprintf(stderr, "Requires sm_121a\n"); return 2; }
    if (env_batch_invariant_exact() == 0) { std::fprintf(stderr, "Unset DS41_BATCH_INVARIANT_EXACT: other kernels run without it\n"); return 2; }
    g_sms = prop.multiProcessorCount;
    GPU(cudaStreamCreate(&S));

    std::vector<int> ids;
    for (int i = 0; i < 16; ++i) ids.push_back(i * (kNumRoutedExperts - 1) / 15);
    {
        Inputs in;
        Buffers b;
        o::Layer l;
        if (dir.empty()) {
            l = o::random_layer(ids, 1);
            test_layer("Synthetic layer", l, in, b, true);
            test_head(random_head());
        } else {
            const o::PackSet p(dir, 3);
            std::unique_ptr<o::PackSet> p4;
            if (!dir4.empty()) {
                p4 = std::make_unique<o::PackSet>(dir4, 4);
                o::check(p4->ranks[0]->same_checkpoint(*p.ranks[0]), "the TP3 and TP4 packs come from different checkpoints");
            }
            for (int n : layers) {
                l = p.layer(n, ids);
                if (p4) expect(same_layer(l, p4->layer(n, ids)), "layer %d: the TP3 and TP4 packs hold different weights", n);
                test_layer("Layer " + std::to_string(n), l, in, b, false);
            }
            const Bytes head = pack_head(p);
            if (p4) expect(head == pack_head(*p4), "head.weight: the TP3 and TP4 packs hold different weights");
            test_head(head);
        }
        width_768(l, in, b);
    }
    GPU(cudaStreamDestroy(S));
    std::printf("\n%s: %d of %d checks failed\n", g_failed ? "FAIL" : "PASS", g_failed, g_checks);
    return g_failed ? 1 : 0;
}
} // namespace ds41::runtime::tp3_test

int main(int argc, char** argv) {
    try {
        return ds41::runtime::tp3_test::run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
}
