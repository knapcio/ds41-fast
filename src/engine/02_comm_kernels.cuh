// src/engine/02_comm_kernels.cuh — GPU-Direct mapped-MR AllReduce and wire-conversion CUDA kernels
#ifndef DS41_ENGINE_TU
#error "src/engine/02_comm_kernels.cuh must only be included from src/ds41_engine.cu"
#endif

// ============================================================================
// GPU-Direct Mapped-MR AllReduce Kernels (0-ULP Bit-Exact FP32)
// On GB10 unified memory, float4 GPU kernels to/from cudaHostAllocMapped MRs
// run at ~180 GB/s (3.5x faster than cudaMemcpyAsync) and fuse Hop-1 add + H2D!
// ============================================================================
__global__ void ds41_ar_copy_f4_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t n
) {
    const size_t n4 = n >> 2;
    auto* d4 = reinterpret_cast<float4*>(dst);
    const auto* s4 = reinterpret_cast<const float4*>(src);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        d4[i] = s4[i];
    }
    const size_t tail = n4 << 2;
    for (size_t i = tail + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void ds41_ar_add_mapped_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ a,
    const float* __restrict__ b,
    size_t n
) {
    const size_t n4 = n >> 2;
    auto* d4 = reinterpret_cast<float4*>(dst);
    const auto* a4 = reinterpret_cast<const float4*>(a);
    const auto* b4 = reinterpret_cast<const float4*>(b);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 va = a4[i];
        float4 vb = b4[i];
        float4 vc;
        vc.x = __fadd_rn(va.x, vb.x);
        vc.y = __fadd_rn(va.y, vb.y);
        vc.z = __fadd_rn(va.z, vb.z);
        vc.w = __fadd_rn(va.w, vb.w);
        d4[i] = vc;
    }
    const size_t tail = n4 << 2;
    for (size_t i = tail + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = __fadd_rn(a[i], b[i]);
    }
}

inline void cpu_pause_hint() noexcept {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

inline int parse_pin_cpu_env() noexcept {
    const char* env = std::getenv("DS41_PIN_CPU");
    if (!env || env[0] == '\0') {
        // GB10 Grace: CPUs 0..4, 10..14 = slow Cortex-A725 (2.8 GHz);
        // CPUs 5..9, 15..19 = fast Cortex-X925 (3.9 GHz). Default to core 5!
        const long nprocs = ::sysconf(_SC_NPROCESSORS_ONLN);
        return (nprocs >= 10) ? 5 : -1;
    }
    char* end = nullptr;
    long val = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || val < -1 || val > 4096) return -1;
    return static_cast<int>(val);
}

inline bool read_proc_memavailable_mib(size_t& out_mib) noexcept {
    uint64_t mib = 0ULL;
    const bool ok = ds41::kv_vmm::read_proc_memavailable_mib_noalloc(mib);
    out_mib = static_cast<size_t>(mib);
    return ok;
}

inline bool pin_current_thread_to_cpu(int core_id, uint32_t rank) noexcept {
    if (core_id < 0) return false;
#ifdef __linux__
    if (core_id >= CPU_SETSIZE) {
        std::fprintf(stderr, "[ds41_engine] rank=%u DS41_PIN_CPU=%d exceeds CPU_SETSIZE (%d)\n",
                     rank, core_id, CPU_SETSIZE);
        return false;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);
    if (::sched_setaffinity(0, sizeof(set), &set) == 0) {
        std::fprintf(stderr, "[ds41_engine] rank=%u pinned engine step thread to CPU core %d\n",
                     rank, core_id);
        return true;
    }
    std::fprintf(stderr, "[ds41_engine] rank=%u sched_setaffinity(core=%d) failed: %s\n",
                 rank, core_id, std::strerror(errno));
    return false;
#else
    (void)rank;
    return false;
#endif
}

__global__ void ds41_ar_f32_to_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const float* __restrict__ src,
    size_t n
) {
    const size_t n4 = n >> 2;
    auto* d2 = reinterpret_cast<uint2*>(dst);
    const auto* s4 = reinterpret_cast<const float4*>(src);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 v = s4[i];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&b0);
        out.y = *reinterpret_cast<const uint32_t*>(&b1);
        d2[i] = out;
    }
    const size_t tail = n4 << 2;
    for (size_t i = tail + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
}

__global__ void ds41_ar_bf16_to_f32_kernel(
    float* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    size_t n
) {
    const size_t n4 = n >> 2;
    auto* d4 = reinterpret_cast<float4*>(dst);
    const auto* s2 = reinterpret_cast<const uint2*>(src);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const uint2 in = s2[i];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.y));
        d4[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    const size_t tail = n4 << 2;
    for (size_t i = tail + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = __bfloat162float(src[i]);
    }
}

// Pass 6B: Fused canonical FP32 add + exact IEEE RNE BF16 pack for SP ReduceScatter Step 1!
__global__ void ds41_ar_add_mapped_f32_to_bf16_kernel(
    uint16_t* __restrict__ dst_bf16,
    const float* __restrict__ a,
    const float* __restrict__ b,
    size_t n
) {
    const size_t n4 = n >> 2;
    auto* d2 = reinterpret_cast<uint2*>(dst_bf16);
    const auto* a4 = reinterpret_cast<const float4*>(a);
    const auto* b4 = reinterpret_cast<const float4*>(b);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 va = a4[i];
        const float4 vb = b4[i];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(__fadd_rn(va.x, vb.x), __fadd_rn(va.y, vb.y));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(__fadd_rn(va.z, vb.z), __fadd_rn(va.w, vb.w));
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&b0);
        out.y = *reinterpret_cast<const uint32_t*>(&b1);
        d2[i] = out;
    }
    const size_t tail = n4 << 2;
    for (size_t i = tail + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const __nv_bfloat16 bv = __float2bfloat16_rn(__fadd_rn(a[i], b[i]));
        dst_bf16[i] = *reinterpret_cast<const uint16_t*>(&bv);
    }
}

// Pass 6B: Vectorized GPU-Direct byte copy to/from mapped RDMA MRs for SP AllGather!
__global__ void ds41_ar_copy_bytes_kernel(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src,
    size_t nbytes
) {
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
    if ((align_mask & 15u) == 0u) {
        const size_t n16 = nbytes >> 4;
        auto* d16 = reinterpret_cast<uint4*>(dst);
        const auto* s16 = reinterpret_cast<const uint4*>(src);
        for (size_t i = tid; i < n16; i += stride) d16[i] = s16[i];
        const size_t tail = n16 << 4;
        for (size_t i = tail + tid; i < nbytes; i += stride) dst[i] = src[i];
    } else if ((align_mask & 3u) == 0u) {
        const size_t n4 = nbytes >> 2;
        auto* d4 = reinterpret_cast<uint32_t*>(dst);
        const auto* s4 = reinterpret_cast<const uint32_t*>(src);
        for (size_t i = tid; i < n4; i += stride) d4[i] = s4[i];
        const size_t tail = n4 << 2;
        for (size_t i = tail + tid; i < nbytes; i += stride) dst[i] = src[i];
    } else {
        for (size_t i = tid; i < nbytes; i += stride) dst[i] = src[i];
    }
}

__global__ void ds41_ar_copy3_f4_kernel(
    float* __restrict__ dst0, const float* __restrict__ src0, size_t n0,
    float* __restrict__ dst1, const float* __restrict__ src1, size_t n1,
    float* __restrict__ dst2, const float* __restrict__ src2, size_t n2
) {
    const int k = static_cast<int>(blockIdx.y);
    float* dst = (k == 0) ? dst0 : ((k == 1) ? dst1 : dst2);
    const float* src = (k == 0) ? src0 : ((k == 1) ? src1 : src2);
    const size_t n = (k == 0) ? n0 : ((k == 1) ? n1 : n2);
    if (n == 0u) return;
    const size_t n4 = n >> 2;
    auto* d4 = reinterpret_cast<float4*>(dst);
    const auto* s4 = reinterpret_cast<const float4*>(src);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        d4[i] = s4[i];
    }
    const size_t tail = n4 << 2;
    for (size_t i = tail + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = src[i];
    }
}

// Fused canonical ((r0 + r1) + (r2 + r3)) 4-way FP32 reduce -> local d_buf + 3 peer TX buffers
// (in BF16 when kOutBf16=true, else FP32). Note: dst_local may alias one of r0..r3 (no __restrict__).
template <bool kOutBf16>
__global__ void ds41_ar_add4_and_bcast3_kernel(
    const float* r0,
    const float* r1,
    const float* r2,
    const float* r3,
    float* dst_local,
    void* __restrict__ dst_tx0,
    void* __restrict__ dst_tx1,
    void* __restrict__ dst_tx2,
    size_t n
) {
    const size_t n4 = n >> 2;
    const auto* p0 = reinterpret_cast<const float4*>(r0);
    const auto* p1 = reinterpret_cast<const float4*>(r1);
    const auto* p2 = reinterpret_cast<const float4*>(r2);
    const auto* p3 = reinterpret_cast<const float4*>(r3);
    auto* dl4 = reinterpret_cast<float4*>(dst_local);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 a = p0[i];
        const float4 b = p1[i];
        const float4 c = p2[i];
        const float4 d = p3[i];
        float4 s;
        s.x = __fadd_rn(__fadd_rn(a.x, b.x), __fadd_rn(c.x, d.x));
        s.y = __fadd_rn(__fadd_rn(a.y, b.y), __fadd_rn(c.y, d.y));
        s.z = __fadd_rn(__fadd_rn(a.z, b.z), __fadd_rn(c.z, d.z));
        s.w = __fadd_rn(__fadd_rn(a.w, b.w), __fadd_rn(c.w, d.w));
        dl4[i] = s;
        if constexpr (kOutBf16) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(s.x, s.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(s.z, s.w);
            uint2 out;
            out.x = *reinterpret_cast<const uint32_t*>(&b0);
            out.y = *reinterpret_cast<const uint32_t*>(&b1);
            reinterpret_cast<uint2*>(dst_tx0)[i] = out;
            reinterpret_cast<uint2*>(dst_tx1)[i] = out;
            reinterpret_cast<uint2*>(dst_tx2)[i] = out;
        } else {
            reinterpret_cast<float4*>(dst_tx0)[i] = s;
            reinterpret_cast<float4*>(dst_tx1)[i] = s;
            reinterpret_cast<float4*>(dst_tx2)[i] = s;
        }
    }
    const size_t tail = n4 << 2;
    for (size_t i = tail + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float s = __fadd_rn(__fadd_rn(r0[i], r1[i]), __fadd_rn(r2[i], r3[i]));
        dst_local[i] = s;
        if constexpr (kOutBf16) {
            const __nv_bfloat16 bv = __float2bfloat16_rn(s);
            reinterpret_cast<__nv_bfloat16*>(dst_tx0)[i] = bv;
            reinterpret_cast<__nv_bfloat16*>(dst_tx1)[i] = bv;
            reinterpret_cast<__nv_bfloat16*>(dst_tx2)[i] = bv;
        } else {
            reinterpret_cast<float*>(dst_tx0)[i] = s;
            reinterpret_cast<float*>(dst_tx1)[i] = s;
            reinterpret_cast<float*>(dst_tx2)[i] = s;
        }
    }
}

template <bool kInBf16>
__global__ void ds41_ar_unpack3_from_rx_kernel(
    float* __restrict__ dst0, const void* __restrict__ rx0, size_t n0,
    float* __restrict__ dst1, const void* __restrict__ rx1, size_t n1,
    float* __restrict__ dst2, const void* __restrict__ rx2, size_t n2
) {
    const int k = static_cast<int>(blockIdx.y);
    float* dst = (k == 0) ? dst0 : ((k == 1) ? dst1 : dst2);
    const void* rx = (k == 0) ? rx0 : ((k == 1) ? rx1 : rx2);
    const size_t n = (k == 0) ? n0 : ((k == 1) ? n1 : n2);
    if (n == 0u) return;
    const size_t n4 = n >> 2;
    auto* d4 = reinterpret_cast<float4*>(dst);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    if constexpr (kInBf16) {
        const auto* s2 = reinterpret_cast<const uint2*>(rx);
        for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
            const uint2 in = s2[i];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.y));
            d4[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
        }
        const size_t tail = n4 << 2;
        const auto* sb = reinterpret_cast<const __nv_bfloat16*>(rx);
        for (size_t i = tail + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
            dst[i] = __bfloat162float(sb[i]);
        }
    } else {
        const auto* s4 = reinterpret_cast<const float4*>(rx);
        for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
            d4[i] = s4[i];
        }
        const size_t tail = n4 << 2;
        const auto* sf = reinterpret_cast<const float*>(rx);
        for (size_t i = tail + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
            dst[i] = sf[i];
        }
    }
}

inline int ar_grid_blocks(size_t n) noexcept {
    const size_t n4 = (n + 3u) >> 2;
    size_t blocks = (n4 + 255u) / 256u;
    if (blocks == 0u) blocks = 1u;
    if (blocks > 256u) blocks = 256u;
    return static_cast<int>(blocks);
}

