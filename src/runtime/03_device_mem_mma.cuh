// src/runtime/03_device_mem_mma.cuh — Device memory, MMA, SP A2A pack/unpack, and L2 prefetch helpers
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/03_device_mem_mma.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
[[maybe_unused]] __device__ __forceinline__ uint32_t dev_ld_acquire_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *reinterpret_cast<volatile const uint32_t*>(p);
#endif
}

[[maybe_unused]] __device__ __forceinline__ void dev_st_release_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.release.gpu.b32 [%0], %1;" :: "l"(p), "r"(v));
#else
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

[[maybe_unused]] __device__ __forceinline__ double dev_ld_cg_f64(const double* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    double v;
    asm volatile("ld.global.cg.f64 %0, [%1];" : "=d"(v) : "l"(p));
    return v;
#else
    return *reinterpret_cast<volatile const double*>(p);
#endif
}

__device__ __forceinline__ float dev_ld_cg_f32(const float* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
#else
    return *reinterpret_cast<volatile const float*>(p);
#endif
}

__device__ __forceinline__ float4 dev_ld_cg_f32x4(const float4* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
#else
    return *p;
#endif
}

// Pass 14D: SP Prefill `wo_a -> wo_b` 9.70x Token-Owner All-to-All pack/unpack/canonical-reduce kernels
//   Row format: 2048 B FP8 + 64 B UE8M0 = 2112 B/row (132 x uint4, 16B aligned!).
static constexpr int kSpWoA2aRowBytes  = 2112;
static constexpr int kSpWoA2aRowU4     = 132; // 128 fp8 + 4 scale
static constexpr int kSpQkvAgRowBytes  = 2352; // 1280 qr_fp8 + 48 (40 qr_sc + 8 pad) + 1024 kv_bf16 = 147 x uint4
static constexpr int kSpQkvAgRowU4     = 147;
static constexpr int kSpMoeAgRowBytes  = ds41::pingpong::kSingleBatchMoeAgRowBytes; // Legacy single-layer/CED: 5120 fp8 + 160 sc + 24 eids + 24 rw = 333 x uint4
static constexpr int kSpMoeAgRowU4     = 333;
static constexpr int kPpMoeAgRowBytes  = ds41::prefill_p21b::kMoeAgRowBytes; // Pass 24C Ping-Pong: 5376 B (42 x 128B L2-line aligned!)
static_assert(kPpMoeAgRowBytes == ds41::pingpong::kSpMoeAgRowBytes, "Ping-pong wire stride mismatch");
static constexpr int kPpMoeAgRowU4     = kPpMoeAgRowBytes / 16;              // 336 x uint4
static constexpr int kSpH4PackRowBytes = 40976; // 4*5120*2 h4 + 16 pre_mix = 2561 x uint4
static constexpr int kSpH4PackRowU4    = 2561;

__global__ void rt_sp_wo_a2a_pack_kernel(
    const uint8_t* __restrict__ mid_fp8, // [M, 2048]
    const uint8_t* __restrict__ mid_sc,  // [M, 64]
    uint8_t* __restrict__ a2a_tx,        // [4, M_sp_stride, 2112]
    int M, int M_sp_stride
) {
    const int M_pad = M_sp_stride * 4;
    const size_t tot_u4 = static_cast<size_t>(M_pad) * kSpWoA2aRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* fp8_4 = reinterpret_cast<const uint4*>(mid_fp8);
    const uint4* sc_4  = reinterpret_cast<const uint4*>(mid_sc);
    uint4* dst_4       = reinterpret_cast<uint4*>(a2a_tx);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t row = idx / kSpWoA2aRowU4;
        const size_t col = idx - row * kSpWoA2aRowU4;
        uint4 v;
        if (static_cast<int>(row) < M) {
            v = (col < 128u) ? fp8_4[row * 128u + col] : sc_4[row * 4u + (col - 128u)];
        } else {
            v = (col < 128u) ? make_uint4(0u, 0u, 0u, 0u)
                             : make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        }
        dst_4[idx] = v;
    }
}

__global__ void rt_sp_wo_a2a_unpack_kernel(
    const uint8_t* __restrict__ a2a_rx, // [4, M_sp_stride, 2112]
    uint8_t* __restrict__ unp_fp8,      // [4, M_sp, 2048]
    uint8_t* __restrict__ unp_sc,       // [4, M_sp, 64]
    int M_sp, int M_sp_stride
) {
    const size_t m_sp_sz = static_cast<size_t>(M_sp);
    const size_t q_u4    = static_cast<size_t>(M_sp_stride) * kSpWoA2aRowU4;
    const size_t tot_u4  = 4u * m_sp_sz * kSpWoA2aRowU4;
    const size_t tid     = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride  = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* src_4   = reinterpret_cast<const uint4*>(a2a_rx);
    uint4* fp8_4         = reinterpret_cast<uint4*>(unp_fp8);
    uint4* sc_4          = reinterpret_cast<uint4*>(unp_sc);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t row_all = idx / kSpWoA2aRowU4;
        const size_t col     = idx - row_all * kSpWoA2aRowU4;
        const size_t k       = row_all / m_sp_sz;
        const size_t m       = row_all - k * m_sp_sz;
        const uint4 v        = src_4[k * q_u4 + m * kSpWoA2aRowU4 + col];
        if (col < 128u) {
            fp8_4[(k * m_sp_sz + m) * 128u + col] = v;
        } else {
            sc_4[(k * m_sp_sz + m) * 4u + (col - 128u)] = v;
        }
    }
}

// Three ranks (W = 3) store three partials and sum them as (y0 + y1) + y2.
template <int W = 4>
__global__ void rt_sp_wo_a2a_reduce4_to_bf16_kernel(
    const float* __restrict__ y_4q,      // [W, M_sp, H] FP32
    __nv_bfloat16* __restrict__ out_bf16,// [M_sp, H] BF16
    size_t elems_per_q
) {
    const size_t n4 = elems_per_q >> 2;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const float4* y0 = reinterpret_cast<const float4*>(y_4q + 0u * elems_per_q);
    const float4* y1 = reinterpret_cast<const float4*>(y_4q + 1u * elems_per_q);
    const float4* y2 = reinterpret_cast<const float4*>(y_4q + 2u * elems_per_q);
    const float4* y3 = reinterpret_cast<const float4*>(y_4q + 3u * elems_per_q);
    uint2* dst = reinterpret_cast<uint2*>(out_bf16);
    auto sum = [](float a, float b, float c, float d) -> float {
        if constexpr (W == 4) return __fadd_rn(__fadd_rn(a, b), __fadd_rn(c, d));
        else return __fadd_rn(__fadd_rn(a, b), c);
    };
    for (size_t i = tid; i < n4; i += stride) {
        const float4 a = y0[i];
        const float4 b = y1[i];
        const float4 c = y2[i];
        float4 d{};
        if constexpr (W == 4) d = y3[i];
        const float s0 = sum(a.x, b.x, c.x, d.x);
        const float s1 = sum(a.y, b.y, c.y, d.y);
        const float s2 = sum(a.z, b.z, c.z, d.z);
        const float s3 = sum(a.w, b.w, c.w, d.w);
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0, s1);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(s2, s3);
        uint2 pk;
        pk.x = *reinterpret_cast<const uint32_t*>(&b01);
        pk.y = *reinterpret_cast<const uint32_t*>(&b23);
        dst[i] = pk;
    }
}

// Launches the reduction above for `world` partials.
inline void launch_sp_wob_reduce(int world, unsigned int blocks, const float* y, __nv_bfloat16* out,
                                 size_t elems_per_q, cudaStream_t stream) {
    if (world == 3) rt_sp_wo_a2a_reduce4_to_bf16_kernel<3><<<blocks, 256, 0, stream>>>(y, out, elems_per_q);
    else            rt_sp_wo_a2a_reduce4_to_bf16_kernel<><<<blocks, 256, 0, stream>>>(y, out, elems_per_q);
}

// Pass 14D: Packed Attention SP QKV AllGather (qr_fp8[1280B] + qr_sc[40B+8B] + kv_bf16[1024B] = 2352 B/row)
__attribute__((unused)) __global__ void rt_sp_pack_qkv_ag_kernel(
    const uint8_t* __restrict__ qr_fp8_sp,     // [M_sp, 1280]
    const uint8_t* __restrict__ qr_sc_sp,      // [M_sp, 40]
    const __nv_bfloat16* __restrict__ kv_sp,   // [M_sp, 512]
    uint8_t* __restrict__ packed_q,            // [M_sp_stride, 2352]
    int M_sp
) {
    const size_t tot_u4 = static_cast<size_t>(M_sp) * kSpQkvAgRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* fp8_4 = reinterpret_cast<const uint4*>(qr_fp8_sp);
    const uint4* kv_4  = reinterpret_cast<const uint4*>(kv_sp);
    uint4* dst_4       = reinterpret_cast<uint4*>(packed_q);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t m   = idx / kSpQkvAgRowU4;
        const size_t col = idx - m * kSpQkvAgRowU4;
        if (col < 80u) {
            dst_4[idx] = fp8_4[m * 80u + col];
        } else if (col < 83u) {
            const uint8_t* srow = qr_sc_sp + m * 40u; // 40 B/row is 8B-aligned (NOT 16B-aligned for odd m!)
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (col == 80u) {
                const uint2 a = *reinterpret_cast<const uint2*>(srow + 0u);
                const uint2 b = *reinterpret_cast<const uint2*>(srow + 8u);
                v = make_uint4(a.x, a.y, b.x, b.y);
            } else if (col == 81u) {
                const uint2 a = *reinterpret_cast<const uint2*>(srow + 16u);
                const uint2 b = *reinterpret_cast<const uint2*>(srow + 24u);
                v = make_uint4(a.x, a.y, b.x, b.y);
            } else {
                const uint2 a = *reinterpret_cast<const uint2*>(srow + 32u);
                v.x = a.x;
                v.y = a.y;
            }
            dst_4[idx] = v;
        } else {
            dst_4[idx] = kv_4[m * 64u + (col - 83u)];
        }
    }
}

__attribute__((unused)) __global__ void rt_sp_unpack_qkv_ag_kernel(
    const uint8_t* __restrict__ packed_all,    // [4, M_sp_stride, 2352]
    uint8_t* __restrict__ qr_fp8_full,         // [M, 1280]
    uint8_t* __restrict__ qr_sc_full,          // [M, 40]
    __nv_bfloat16* __restrict__ kv_full,       // [M, 512]
    int M, int M_sp_stride, int self_rank
) {
    const size_t tot_u4 = static_cast<size_t>(M) * kSpQkvAgRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* src_4 = reinterpret_cast<const uint4*>(packed_all);
    uint4* fp8_4       = reinterpret_cast<uint4*>(qr_fp8_full);
    uint4* kv_4        = reinterpret_cast<uint4*>(kv_full);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t m   = idx / kSpQkvAgRowU4;
        const int owner  = static_cast<int>(m) / M_sp_stride;
        if (owner == self_rank) continue; // Own quarter already in place!
        const size_t col = idx - m * kSpQkvAgRowU4;
        const uint4 v    = src_4[idx];
        if (col < 80u) {
            fp8_4[m * 80u + col] = v;
        } else if (col < 83u) {
            uint8_t* drow = qr_sc_full + m * 40u; // 40 B/row is 8B-aligned
            if (col == 80u) {
                *reinterpret_cast<uint2*>(drow + 0u)  = make_uint2(v.x, v.y);
                *reinterpret_cast<uint2*>(drow + 8u)  = make_uint2(v.z, v.w);
            } else if (col == 81u) {
                *reinterpret_cast<uint2*>(drow + 16u) = make_uint2(v.x, v.y);
                *reinterpret_cast<uint2*>(drow + 24u) = make_uint2(v.z, v.w);
            } else {
                *reinterpret_cast<uint2*>(drow + 32u) = make_uint2(v.x, v.y);
            }
        } else {
            kv_4[m * 64u + (col - 83u)] = v;
        }
    }
}

// Pass 14D/24C: Packed MoE SP AllGather (fp8[5120B] + sc[160B] + eids[24B] + rw[24B] [+ 48B L2-line pad in Ping-Pong])
__global__ void rt_sp_pack_moe_ag_kernel(
    const uint8_t* __restrict__ fp8_sp,  // [M_sp, 5120]
    const uint8_t* __restrict__ sc_sp,   // [M_sp, 160]
    const int32_t* __restrict__ eids_sp, // [M_sp, 6]
    const float* __restrict__ rw_sp,     // [M_sp, 6]
    uint8_t* __restrict__ packed_q,      // [M_sp_stride, row_u4 * 16]
    int M_sp,
    int row_u4 = kSpMoeAgRowU4
) {
    const size_t ru4 = static_cast<size_t>((row_u4 >= 333) ? row_u4 : kSpMoeAgRowU4);
    const size_t tot_u4 = static_cast<size_t>(M_sp) * ru4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* fp8_4 = reinterpret_cast<const uint4*>(fp8_sp);
    const uint4* sc_4  = reinterpret_cast<const uint4*>(sc_sp);
    uint4* dst_4       = reinterpret_cast<uint4*>(packed_q);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t m   = idx / ru4;
        const size_t col = idx - m * ru4;
        if (col < 320u) {
            dst_4[idx] = fp8_4[m * 320u + col];
        } else if (col < 330u) {
            dst_4[idx] = sc_4[m * 10u + (col - 320u)];
        } else if (col < 333u) {
            const uint32_t* ep = reinterpret_cast<const uint32_t*>(eids_sp + m * 6u);
            const uint32_t* rp = reinterpret_cast<const uint32_t*>(rw_sp + m * 6u);
            uint4 v;
            if (col == 330u) {
                v = make_uint4(ep[0], ep[1], ep[2], ep[3]);
            } else if (col == 331u) {
                v = make_uint4(ep[4], ep[5], rp[0], rp[1]);
            } else {
                v = make_uint4(rp[2], rp[3], rp[4], rp[5]);
            }
            dst_4[idx] = v;
        } else {
            dst_4[idx] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__global__ void rt_sp_unpack_moe_ag_kernel(
    const uint8_t* __restrict__ packed_all, // [4, M_sp_stride, row_u4 * 16]
    uint8_t* __restrict__ fp8_full,         // [M, 5120]
    uint8_t* __restrict__ sc_full,          // [M, 160]
    int32_t* __restrict__ eids_full,        // [M, 6]
    float* __restrict__ rw_full,            // [M, 6]
    int M, int M_sp_stride, int self_rank,
    int row_u4 = kSpMoeAgRowU4
) {
    const size_t ru4 = static_cast<size_t>((row_u4 >= 333) ? row_u4 : kSpMoeAgRowU4);
    const size_t tot_u4 = static_cast<size_t>(M) * ru4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* src_4 = reinterpret_cast<const uint4*>(packed_all);
    uint4* fp8_4       = reinterpret_cast<uint4*>(fp8_full);
    uint4* sc_4        = reinterpret_cast<uint4*>(sc_full);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t m  = idx / ru4;
        const int owner = static_cast<int>(m) / M_sp_stride;
        if (owner == self_rank) continue; // Own quarter already in place!
        const size_t col = idx - m * ru4;
        if (col >= 333u) continue;
        const uint4 v    = src_4[idx];
        if (col < 320u) {
            fp8_4[m * 320u + col] = v;
        } else if (col < 330u) {
            sc_4[m * 10u + (col - 320u)] = v;
        } else {
            uint32_t* ep = reinterpret_cast<uint32_t*>(eids_full + m * 6u);
            uint32_t* rp = reinterpret_cast<uint32_t*>(rw_full + m * 6u);
            if (col == 330u) {
                ep[0] = v.x; ep[1] = v.y; ep[2] = v.z; ep[3] = v.w;
            } else if (col == 331u) {
                ep[4] = v.x; ep[5] = v.y; rp[0] = v.z; rp[1] = v.w;
            } else {
                rp[2] = v.x; rp[3] = v.y; rp[4] = v.z; rp[5] = v.w;
            }
        }
    }
}

// Pass 14D: CED Surviving-Row SP Pack / Unpack kernels (40,976 B/row = 4*5120*2 h4 + 16 pre_mix = 2561 uint4)
struct SpCedRange4 {
    int lo[4];
    int cnt[4];
};

__global__ void rt_sp_ced_pack_h4_ranges_kernel(
    const __nv_bfloat16* __restrict__ h4_in,
    const float* __restrict__ pm_in,
    uint8_t* __restrict__ packed_out, // [4, pair_cap, 40976]
    SpCedRange4 ranges,
    int pair_cap
) {
    const int dst = static_cast<int>(blockIdx.y);
    const int cnt = ranges.cnt[dst];
    if (cnt <= 0) return;
    const int lo = ranges.lo[dst];
    const size_t tot_u4 = static_cast<size_t>(cnt) * kSpH4PackRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* h4_4 = reinterpret_cast<const uint4*>(h4_in);
    const uint4* pm_4 = reinterpret_cast<const uint4*>(pm_in);
    uint4* out_4 = reinterpret_cast<uint4*>(
        packed_out + static_cast<size_t>(dst) * static_cast<size_t>(pair_cap) * kSpH4PackRowBytes);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t r   = idx / kSpH4PackRowU4;
        const size_t col = idx - r * kSpH4PackRowU4;
        const size_t g   = static_cast<size_t>(lo) + r;
        out_4[idx] = (col < 2560u) ? h4_4[g * 2560u + col] : pm_4[g];
    }
}

__global__ void rt_sp_ced_unpack_h4_ranges_kernel(
    const uint8_t* __restrict__ packed_in, // [4, pair_cap, 40976]
    __nv_bfloat16* __restrict__ h4_out,
    float* __restrict__ pm_out,
    SpCedRange4 ranges,
    int pair_cap,
    int dst_row_base,
    int skip_src
) {
    const int src = static_cast<int>(blockIdx.y);
    if (src == skip_src) return;
    const int cnt = ranges.cnt[src];
    if (cnt <= 0) return;
    const int lo = ranges.lo[src];
    const size_t tot_u4 = static_cast<size_t>(cnt) * kSpH4PackRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* in_4 = reinterpret_cast<const uint4*>(
        packed_in + static_cast<size_t>(src) * static_cast<size_t>(pair_cap) * kSpH4PackRowBytes);
    uint4* h4_4 = reinterpret_cast<uint4*>(h4_out);
    uint4* pm_4 = reinterpret_cast<uint4*>(pm_out);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t r   = idx / kSpH4PackRowU4;
        const size_t col = idx - r * kSpH4PackRowU4;
        const size_t dg  = static_cast<size_t>(lo - dst_row_base) + r;
        const uint4 v    = in_4[idx];
        if (col < 2560u) {
            h4_4[dg * 2560u + col] = v;
        } else {
            pm_4[dg] = v;
        }
    }
}

// Paced 1-Warp L2 Prefetch Kernel (DS41_L2PF=1, M <= 16):
// Warms the next dense weight matrix into GB10's 24 MB L2 during idle DRAM windows
// (FlashAttn / RoCE AllReduce) in paced 8 KiB chunks. 100% read-only, 0-ULP side-effect-free!
__global__ void rt_l2_prefetch_paced_kernel(
    const uint8_t* __restrict__ ptr,
    size_t nbytes,
    uint32_t pace_ns
) {
    const int lane = static_cast<int>(threadIdx.x); // 0..31 (1 warp)
    // 8 KiB chunk = 2 x (32 lanes x 128 B cache line)
    for (size_t off = 0; off < nbytes; off += 8192u) {
        const size_t p0 = off + static_cast<size_t>(lane) * 128u;
        const size_t p1 = p0 + 4096u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if (p0 < nbytes) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr + p0));
        }
        if (p1 < nbytes) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr + p1));
        }
#else
        (void)p0; (void)p1;
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        if (pace_ns > 0u && off + 8192u < nbytes) {
            __nanosleep(pace_ns);
        }
#else
        (void)pace_ns;
#endif
    }
}

// Unified 4-scale UE8M0 reader supporting BOTH raw F8_E8M0 (`row_offs == nullptr`)
// and lossless hybrid 1-bit / 2-bit / raw `DTYPE_SCALE_HYB` (`row_offs != nullptr`)!

__device__ __forceinline__ uint32_t dev_read_4scales_u32(
    const uint8_t* blob,
    const uint32_t* row_offs,
    int row,
    int kb0,
    int num_cols
) {
    if (row_offs == nullptr) {
        const uint8_t* p = blob + static_cast<size_t>(row) * num_cols + kb0;
        if (kb0 + 4 <= num_cols && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
            return __ldg(reinterpret_cast<const uint32_t*>(p));
        }
        uint32_t s0 = (kb0 + 0 < num_cols) ? __ldg(p + 0) : 127u;
        uint32_t s1 = (kb0 + 1 < num_cols) ? __ldg(p + 1) : 127u;
        uint32_t s2 = (kb0 + 2 < num_cols) ? __ldg(p + 2) : 127u;
        uint32_t s3 = (kb0 + 3 < num_cols) ? __ldg(p + 3) : 127u;
        return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    // Single row_offs + mode + base load for hybrid 1-bit / 2-bit / raw!
    const uint8_t* sp = blob + __ldg(row_offs + row);
    const uint8_t mode = __ldg(sp);
    if (mode == 1u) {
        const uint32_t base = __ldg(sp + 1);
        const uint32_t bits = (__ldg(sp + 2 + (kb0 >> 3)) >> (kb0 & 7)) & 0x0Fu;
        uint32_t s0 = (kb0 + 0 < num_cols) ? (base + ((bits >> 0) & 1u)) : 127u;
        uint32_t s1 = (kb0 + 1 < num_cols) ? (base + ((bits >> 1) & 1u)) : 127u;
        uint32_t s2 = (kb0 + 2 < num_cols) ? (base + ((bits >> 2) & 1u)) : 127u;
        uint32_t s3 = (kb0 + 3 < num_cols) ? (base + ((bits >> 3) & 1u)) : 127u;
        return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    if (mode == 2u) {
        const uint32_t base = __ldg(sp + 1);
        const uint32_t byte = __ldg(sp + 2 + (kb0 >> 2)); // kb0 is multiple of 4!
        uint32_t s0 = (kb0 + 0 < num_cols) ? (base + ((byte >> 0) & 3u)) : 127u;
        uint32_t s1 = (kb0 + 1 < num_cols) ? (base + ((byte >> 2) & 3u)) : 127u;
        uint32_t s2 = (kb0 + 2 < num_cols) ? (base + ((byte >> 4) & 3u)) : 127u;
        uint32_t s3 = (kb0 + 3 < num_cols) ? (base + ((byte >> 6) & 3u)) : 127u;
        return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    const uint8_t* p = sp + 1 + kb0;
    uint32_t s0 = (kb0 + 0 < num_cols) ? __ldg(p + 0) : 127u;
    uint32_t s1 = (kb0 + 1 < num_cols) ? __ldg(p + 1) : 127u;
    uint32_t s2 = (kb0 + 2 < num_cols) ? __ldg(p + 2) : 127u;
    uint32_t s3 = (kb0 + 3 < num_cols) ? __ldg(p + 3) : 127u;
    return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
}

__device__ __forceinline__ void dev_expand_8fp4_to_mxf8f6f4_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
}

__device__ __forceinline__ uint32_t dev_extract_blk_for_lane(const uint4& my_blk, int g, int t, int ks) {
    const int src_lane = (g << 2) | ks;
    const uint32_t wx = __shfl_sync(0xFFFFFFFFu, my_blk.x, src_lane);
    const uint32_t wy = __shfl_sync(0xFFFFFFFFu, my_blk.y, src_lane);
    const uint32_t wz = __shfl_sync(0xFFFFFFFFu, my_blk.z, src_lane);
    const uint32_t ww = __shfl_sync(0xFFFFFFFFu, my_blk.w, src_lane);
    const uint32_t lo_word = (t < 2) ? wx : wy;
    const uint32_t hi_word = (t < 2) ? wz : ww;
    const uint32_t lo16 = (t & 1) ? (lo_word >> 16) : (lo_word & 0xFFFFu);
    const uint32_t hi16 = (t & 1) ? (hi_word >> 16) : (hi_word & 0xFFFFu);
    return lo16 | (hi16 << 16);
}

__device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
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
