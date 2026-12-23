#pragma once
// Shared GB10 test primitives, production P24A kernel and CSR/scale fixtures.
#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"
#include "ds41_pack.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_cdfp16_rs.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace ds41;

#define CHECK_CUDA(expr)                                                            \
    do {                                                                            \
        cudaError_t _e = (expr);                                                    \
        if (_e != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(_e));                                   \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                       \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK FAIL %s:%d: %s\n", __FILE__, __LINE__,      \
                         (msg));                                                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace ds41::runtime {

// Exact Device Primitives matching src/ds41_tp4_runtime.cu
__device__ __forceinline__ uint64_t dev_evict_first_pol() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ uint64_t dev_evict_last_pol() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ void dev_cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}
__device__ __forceinline__ void dev_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    ds41::prim::cp_async_16b_hint(smem_ptr, gmem_ptr, pol);
}
__device__ __forceinline__ float4 dev_ld_f4_cg_pol(const float4* ptr, uint64_t pol) {
    float4 v;
    asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr), "l"(pol) : "memory");
    return v;
}
__device__ __forceinline__ void dev_st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) {
    asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
}
__device__ __forceinline__ uint32_t dev_ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ void dev_st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}
__device__ __forceinline__ void dev_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void dev_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void dev_cp_async_wait0()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void dev_expand_8fp4_to_mxf8f6f4_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
}
__device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}
template <int BID>
__device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e2m1_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa_pk, uint32_t sfb_pk
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    static_assert(BID >= 0 && BID < 4, "BID in 0..3");
    constexpr uint16_t kBid = static_cast<uint16_t>(BID);
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa_pk), "h"(kBid), "h"((uint16_t)0),
          "r"(sfb_pk), "h"(kBid), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa_pk; (void)sfb_pk;
#endif
}

// Include EXACT production headers under test!
#include "ds41_prefill_w2_direct_mr.cuh"
#include "ds41_prefill_w2_l2reuse.cuh"

} // namespace ds41::runtime

namespace {

constexpr int kH = 5120;
// Expert width of one rank: 576 at world_size 4, 768 (-DDS41_FIXTURE_INTER=768) at world_size 3.
#ifndef DS41_FIXTURE_INTER
#define DS41_FIXTURE_INTER 576
#endif
constexpr int kI = DS41_FIXTURE_INTER;
constexpr int kKBlks = kI / 32;
constexpr int kE = 384;

template<class T>
struct Buf {
    T* p = nullptr;
    size_t n;
    explicit Buf(size_t count) : n(count) {
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&p), bytes()));
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { cudaFree(p); }
    size_t bytes() const { return n * sizeof(T); }
    void fill(int v = 0) { CHECK_CUDA(cudaMemsetAsync(p, v, bytes())); }
    void put(const T* a) { CHECK_CUDA(cudaMemcpy(p, a, bytes(), cudaMemcpyHostToDevice)); }
    std::vector<T> get() const {
        std::vector<T> h(n);
        CHECK_CUDA(cudaMemcpy(h.data(), p, bytes(), cudaMemcpyDeviceToHost));
        return h;
    }
    void compare(const std::vector<T>& h, const char* name) const {
        auto actual = get();
        CHECK_TRUE(h.size() == n, "comparison size");
        if (std::memcmp(actual.data(), h.data(), bytes())) {
            for (size_t i = 0; i < n; ++i) {
                if (std::memcmp(&actual[i], &h[i], sizeof(T))) {
                    std::fprintf(stderr, "%s mismatch at %zu\n", name, i);
                    std::exit(1);
                }
            }
        }
    }
};

template<class F>
float time_ms(F f) {
    cudaEvent_t a, b;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));
    f();
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventRecord(a));
    constexpr int iters = 5;
    for (int i = 0; i < iters; ++i) f();
    CHECK_CUDA(cudaEventRecord(b));
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventSynchronize(b));
    float ms;
    CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));
    CHECK_CUDA(cudaEventDestroy(a));
    CHECK_CUDA(cudaEventDestroy(b));
    return ms / iters;
}

static __global__ void pattern(uint8_t* p, size_t n, unsigned seed, int mask) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned x = unsigned(i) + seed;
        x = (x ^ (x >> 16)) * 0x7feb352du;
        x = (x ^ (x >> 15)) * 0x846ca68bu;
        p[i] = (x ^ (x >> 16)) & mask;
    }
}

struct Slab {
    Buf<uint8_t> data;
    Buf<const uint8_t*> ptrs{kE};
    Slab(size_t stride, int seed) : data(kE * stride) {
        if (seed < 0) data.fill(-seed);
        else pattern<<<768, 256>>>(data.p, data.n, seed, 255);
        std::vector<const uint8_t*> h(kE);
        for (int e = 0; e < kE; ++e) h[e] = data.p + e * stride;
        ptrs.put(h.data());
    }
};

struct RoutingData {
    int M = 0;
    int tok_sub = 0;
    int n_tiles = 0;
    std::vector<int32_t> expert_offs, expert_ends, active_exp, expert_rows, tile_ei, tile_moff;
    std::vector<uint8_t> pair_slot;
};

RoutingData build_routing(int M, bool zipf, uint32_t seed, int tok_sub = 0) {
    RoutingData rd;
    rd.M = M;
    rd.tok_sub = tok_sub;
    std::mt19937 rng(seed);
    std::vector<double> weights(kE, 1.0);
    if (zipf) {
        for (int e = 0; e < kE; ++e) weights[e] = 1.0 / std::pow(static_cast<double>(e + 1), 0.85);
    }
    std::discrete_distribution<int> dist(weights.begin(), weights.end());
    std::vector<std::vector<std::pair<int, uint8_t>>> exp_rows(kE);
    for (int tok = 0; tok < M; ++tok) {
        int picked[ds41::kTopK];
        for (int s = 0; s < ds41::kTopK; ++s) {
            int e = dist(rng);
            for (int tries = 0; tries < 64; ++tries) {
                bool dup = false;
                for (int p = 0; p < s; ++p) if (picked[p] == e) { dup = true; break; }
                if (!dup) break;
                e = (e + 1) % kE;
            }
            picked[s] = e;
        }
        std::sort(picked, picked + ds41::kTopK);
        for (int s = 0; s < ds41::kTopK; ++s) {
            exp_rows[picked[s]].push_back({tok + tok_sub, static_cast<uint8_t>(s)});
        }
    }
    rd.expert_offs.resize(kE + 1, 0);
    rd.expert_ends.resize(kE, 0);
    rd.active_exp.resize(kE);
    for (int e = 0; e < kE; ++e) {
        rd.active_exp[e] = e;
        rd.expert_offs[e] = static_cast<int32_t>(rd.expert_rows.size());
        for (auto& pr : exp_rows[e]) {
            rd.expert_rows.push_back(pr.first);
            rd.pair_slot.push_back(pr.second);
        }
        rd.expert_ends[e] = static_cast<int32_t>(rd.expert_rows.size());
    }
    rd.expert_offs[kE] = static_cast<int32_t>(rd.expert_rows.size());
    for (int ei = 0; ei < kE; ++ei) {
        const int cnt = rd.expert_ends[ei] - rd.expert_offs[ei];
        for (int mo = 0; mo < cnt; mo += 128) {
            rd.tile_ei.push_back(ei);
            rd.tile_moff.push_back(mo);
        }
    }
    rd.n_tiles = static_cast<int>(rd.tile_ei.size());
    return rd;
}

struct DevRouting {
    int32_t *d_offs = nullptr, *d_ends = nullptr, *d_act = nullptr, *d_rows = nullptr;
    int32_t *d_tei = nullptr, *d_tmo = nullptr, *d_nt = nullptr;
    uint8_t *d_slot = nullptr;

    void upload(const RoutingData& r) {
        CHECK_CUDA(cudaMalloc(&d_offs, r.expert_offs.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ends, r.expert_ends.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_act,  r.active_exp.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_rows, r.expert_rows.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_slot, r.pair_slot.size()));
        CHECK_CUDA(cudaMalloc(&d_tei,  r.tile_ei.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tmo,  r.tile_moff.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_nt,   sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_offs, r.expert_offs.data(), r.expert_offs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ends, r.expert_ends.data(), r.expert_ends.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_act,  r.active_exp.data(),  r.active_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rows, r.expert_rows.data(), r.expert_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_slot, r.pair_slot.data(),   r.pair_slot.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tei,  r.tile_ei.data(),     r.tile_ei.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tmo,  r.tile_moff.data(),   r.tile_moff.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nt,   &r.n_tiles,           sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    void destroy() {
        cudaFree(d_offs); cudaFree(d_ends); cudaFree(d_act); cudaFree(d_rows);
        cudaFree(d_slot); cudaFree(d_tei);  cudaFree(d_tmo); cudaFree(d_nt);
    }
};

// Build compressed s2 table mixing mode 0 (raw), mode 1 (1-bit delta), mode 2 (2-bit delta)
void build_mixed_s2_modes(
    int n_experts,
    std::vector<uint8_t>& out_raw_s2,
    std::vector<uint8_t>& out_comp_s2,
    std::vector<uint32_t>& out_comp_offs,
    std::vector<size_t>& exp_byte_base,
    std::mt19937& rng
) {
    out_raw_s2.resize(static_cast<size_t>(n_experts) * kH * kKBlks);
    out_comp_offs.resize(static_cast<size_t>(n_experts) * kH);
    exp_byte_base.resize(n_experts);
    out_comp_s2.clear();
    out_comp_s2.reserve(out_raw_s2.size());

    for (int e = 0; e < n_experts; ++e) {
        exp_byte_base[e] = out_comp_s2.size();
        for (int col = 0; col < kH; ++col) {
            const uint32_t mode = static_cast<uint32_t>((e + col) % 3);
            const uint8_t base_sc = static_cast<uint8_t>(120u + (rng() % 12u));
            uint8_t* raw_row = &out_raw_s2[(static_cast<size_t>(e) * kH + col) * kKBlks];
            out_comp_offs[static_cast<size_t>(e) * kH + col] =
                static_cast<uint32_t>(out_comp_s2.size() - exp_byte_base[e]);

            if (mode == 1u) {
                uint32_t bits = 0u;
                for (int k = 0; k < kKBlks; ++k) {
                    uint32_t d = rng() & 1u;
                    raw_row[k] = static_cast<uint8_t>(base_sc + d);
                    bits |= (d << k);
                }
                out_comp_s2.push_back(1u);
                out_comp_s2.push_back(base_sc);
                out_comp_s2.push_back(static_cast<uint8_t>(bits & 0xFFu));
                out_comp_s2.push_back(static_cast<uint8_t>((bits >> 8) & 0xFFu));
                out_comp_s2.push_back(static_cast<uint8_t>((bits >> 16) & 0xFFu));
            } else if (mode == 2u) {
                uint32_t bits_lo = 0u;
                uint32_t bits_hi = 0u;
                for (int k = 0; k < kKBlks; ++k) {
                    uint32_t d = rng() & 3u;
                    raw_row[k] = static_cast<uint8_t>(base_sc + d);
                    if (k < 16) bits_lo |= (d << (k * 2));
                    else        bits_hi |= d << ((k - 16) * 2);
                }
                out_comp_s2.push_back(2u);
                out_comp_s2.push_back(base_sc);
                out_comp_s2.push_back(static_cast<uint8_t>(bits_lo & 0xFFu));
                out_comp_s2.push_back(static_cast<uint8_t>((bits_lo >> 8) & 0xFFu));
                out_comp_s2.push_back(static_cast<uint8_t>((bits_lo >> 16) & 0xFFu));
                out_comp_s2.push_back(static_cast<uint8_t>((bits_lo >> 24) & 0xFFu));
                for (int k = 16; k < kKBlks; k += 4) out_comp_s2.push_back(static_cast<uint8_t>(bits_hi >> ((k - 16) * 2)));
            } else {
                out_comp_s2.push_back(0u);
                for (int k = 0; k < kKBlks; ++k) {
                    raw_row[k] = static_cast<uint8_t>(118u + (rng() % 18u));
                    out_comp_s2.push_back(raw_row[k]);
                }
            }
        }
    }
}

} // namespace
