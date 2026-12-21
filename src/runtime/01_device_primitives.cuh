// src/runtime/01_device_primitives.cuh — Device numeric primitives (MXFP4/FP8/UE8M0/BF16)
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/01_device_primitives.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

inline cudaError_t& ds41_tls_cublaslt_fatal() noexcept {
    static thread_local cudaError_t err = cudaSuccess;
    return err;
}

inline void ds41_record_cublaslt_fatal(cudaError_t err) noexcept {
    if (err != cudaSuccess && ds41_tls_cublaslt_fatal() == cudaSuccess) {
        ds41_tls_cublaslt_fatal() = err;
    }
}

inline cudaError_t ds41_consume_cublaslt_fatal() noexcept {
    cudaError_t& slot = ds41_tls_cublaslt_fatal();
    const cudaError_t e = slot;
    slot = cudaSuccess;
    return e;
}

inline bool check_cuda(cudaError_t err, const char* what, std::string* err_out) {
    const cudaError_t clt_err = ds41_consume_cublaslt_fatal();
    if (err == cudaSuccess) err = clt_err;
    if (err == cudaSuccess) return true;
    if (err_out) {
        std::ostringstream oss;
        oss << what << ": " << cudaGetErrorString(err);
        *err_out = oss.str();
    }
    return false;
}

// ============================================================================
// Device Numeric Primitives (Exact Match to golden_teacher_1214.py)
// ============================================================================

__device__ __forceinline__ float dev_load_dense_elem(const void* data, uint32_t dtype, size_t idx) {
    if (dtype == ds41::pack::DTYPE_F32) {
        return __ldg(static_cast<const float*>(data) + idx);
    }
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(data) + idx));
}

__device__ __forceinline__ float dev_ue8m0_to_float(uint8_t s) { return ds41::prim::ue8m0_to_float(s); }
__device__ __forceinline__ float dev_ue8m0_to_inv_float(uint8_t s) { return ds41::prim::ue8m0_to_inv_float(s); }
__device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp8(float amax) { return ds41::prim::ue8m0_from_amax_fp8(amax); }
__device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp4(float amax) { return ds41::prim::ue8m0_from_amax_fp4(amax); }
__device__ __forceinline__ float dev_fp8_e4m3_to_float(uint8_t b) { return ds41::prim::fp8_e4m3_to_float(b); }

__device__ __forceinline__ __half2 dev_fp8x2_e4m3_to_half2(uint16_t packed2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed2));
    return *reinterpret_cast<const __half2*>(&h2_bits);
#else
    return __floats2half2_rn(
        dev_fp8_e4m3_to_float(static_cast<uint8_t>(packed2 & 0xFFu)),
        dev_fp8_e4m3_to_float(static_cast<uint8_t>(packed2 >> 8)));
#endif
}

__device__ __forceinline__ float2 dev_fp8x2_e4m3_to_float2(uint16_t packed2) {
    return __half22float2(dev_fp8x2_e4m3_to_half2(packed2));
}

// Single-block UE8M0 scale reader supporting BOTH raw F8_E8M0 and hybrid DTYPE_SCALE_HYB
__device__ __forceinline__ uint8_t dev_read_1scale_u8(
    const uint8_t* blob,
    const uint32_t* row_offs,
    int row,
    int kb,
    int num_cols
) {
    if (kb >= num_cols) return 127u;
    if (row_offs == nullptr) {
        return __ldg(blob + static_cast<size_t>(row) * num_cols + kb);
    }
    const uint8_t* sp = blob + __ldg(row_offs + row);
    const uint8_t mode = __ldg(sp);
    if (mode == 1u) {
        const uint8_t base = __ldg(sp + 1);
        const uint8_t b = __ldg(sp + 2 + (kb >> 3));
        return static_cast<uint8_t>(base + ((b >> (kb & 7)) & 1u));
    }
    if (mode == 2u) {
        const uint8_t base = __ldg(sp + 1);
        const uint8_t b = __ldg(sp + 2 + (kb >> 2));
        return static_cast<uint8_t>(base + ((b >> ((kb & 3) * 2)) & 3u));
    }
    return __ldg(sp + 1 + kb);
}

// Exact FP32 dot product of 8 MXFP8 (e4m3) activations (uint2 = 8 bytes) x 8 MXFP4 (e2m1) weights (uint32 = 4 bytes)
// E4M3 (3-bit mant) * E2M1 (1-bit mant) <= 5 mant bits, exp in [-10..+11] -> 100% EXACT in FP16 __hmul2!
__device__ __forceinline__ float dev_dot8_e4m3_e2m1_exact(uint32_t a_lo, uint32_t a_hi, uint32_t w_pk) {
    float acc = 0.0f;
    {
        __half2 a0 = dev_fp8x2_e4m3_to_half2(static_cast<uint16_t>(a_lo & 0xFFFFu));
        __half2 w0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(w_pk & 0xFFu), __NV_E2M1);
        float2 p0 = __half22float2(__hmul2(a0, w0));
        __half2 a1 = dev_fp8x2_e4m3_to_half2(static_cast<uint16_t>(a_lo >> 16));
        __half2 w1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>((w_pk >> 8) & 0xFFu), __NV_E2M1);
        float2 p1 = __half22float2(__hmul2(a1, w1));
        acc = (p0.x + p0.y) + (p1.x + p1.y);
    }
    {
        __half2 a2 = dev_fp8x2_e4m3_to_half2(static_cast<uint16_t>(a_hi & 0xFFFFu));
        __half2 w2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>((w_pk >> 16) & 0xFFu), __NV_E2M1);
        float2 p2 = __half22float2(__hmul2(a2, w2));
        __half2 a3 = dev_fp8x2_e4m3_to_half2(static_cast<uint16_t>(a_hi >> 16));
        __half2 w3 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>((w_pk >> 24) & 0xFFu), __NV_E2M1);
        float2 p3 = __half22float2(__hmul2(a3, w3));
        acc += (p2.x + p2.y) + (p3.x + p3.y);
    }
    return acc;
}

__device__ __forceinline__ float dev_dot32_e4m3_e2m1_exact(
    uint4 a0, uint4 a1, uint4 w_u4
) {
    float s0 = dev_dot8_e4m3_e2m1_exact(a0.x, a0.y, w_u4.x);
    float s1 = dev_dot8_e4m3_e2m1_exact(a0.z, a0.w, w_u4.y);
    float s2 = dev_dot8_e4m3_e2m1_exact(a1.x, a1.y, w_u4.z);
    float s3 = dev_dot8_e4m3_e2m1_exact(a1.z, a1.w, w_u4.w);
    return (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ uint8_t dev_float_to_fp8_e4m3(float v) { return ds41::prim::float_to_fp8_e4m3(v); }

__device__ __forceinline__ float dev_quant_fp4_e2m1_scalar(float scaled) {
#if DS41_HAS_PTX92_DEQUANT
    return ds41::prim::quant_fp4_e2m1_scalar(scaled);
#else
    // Exact nearest E2M1 grid value (ties to even), matching golden_teacher_1214.py:384-398
    float s = fmaxf(-6.0f, fminf(6.0f, scaled));
    float sign = (s < 0.0f) ? -1.0f : 1.0f;
    float mag = fabsf(s);
    float q;
    if (mag <= 0.25f) q = 0.0f;
    else if (mag < 0.75f) q = 0.5f;
    else if (mag <= 1.25f) q = 1.0f;
    else if (mag < 1.75f) q = 1.5f;
    else if (mag <= 2.5f) q = 2.0f;
    else if (mag < 3.5f) q = 3.0f;
    else if (mag <= 5.0f) q = 4.0f;
    else q = 6.0f;
    return sign * q;
#endif
}

__device__ __forceinline__ uint64_t dev_evict_first_pol() { return ds41::prim::evict_first_pol(); }
__device__ __forceinline__ uint64_t dev_evict_last_pol() { return ds41::prim::evict_last_pol(); }

__device__ __forceinline__ void dev_cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void dev_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) { ds41::prim::cp_async_16b_hint(smem_ptr, gmem_ptr, pol); }
__device__ __forceinline__ void dev_st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) { ds41::prim::st_u4_pol(ptr, v, pol); }
__device__ __forceinline__ void dev_st_u2_pol(uint2* ptr, uint2 v, uint64_t pol) { ds41::prim::st_u2_pol(ptr, v, pol); }
__device__ __forceinline__ void dev_st_u8_pol(uint8_t* ptr, uint8_t v, uint64_t pol) { ds41::prim::st_u8_pol(ptr, v, pol); }
__device__ __forceinline__ float4 dev_ld_f4_cg_pol(const float4* ptr, uint64_t pol) { return ds41::prim::ld_f4_cg_pol(ptr, pol); }
__device__ __forceinline__ void dev_st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) { ds41::prim::st_f4_cg_pol(ptr, v, pol); }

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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void dev_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ float dev_fast_exp2f(float x) {
    float r;
#if defined(__CUDA_ARCH__)
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
#else
    r = exp2f(x);
#endif
    return r;
}

__device__ __forceinline__ uint16_t dev_read_2scales_u16(
    const uint8_t* blob, const uint32_t* row_offs, int row, int kb0, int num_cols
) {
    if (row_offs == nullptr) {
        const uint8_t* p = blob + static_cast<size_t>(row) * num_cols + kb0;
        uint16_t s0 = (kb0 + 0 < num_cols) ? __ldg(p + 0) : 127u;
        uint16_t s1 = (kb0 + 1 < num_cols) ? __ldg(p + 1) : 127u;
        return static_cast<uint16_t>(s0 | (s1 << 8));
    }
    uint16_t s0 = dev_read_1scale_u8(blob, row_offs, row, kb0 + 0, num_cols);
    uint16_t s1 = dev_read_1scale_u8(blob, row_offs, row, kb0 + 1, num_cols);
    return static_cast<uint16_t>(s0 | (s1 << 8));
}

__device__ __forceinline__ void dev_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void dev_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void dev_cp_async_wait_n() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

__device__ __forceinline__ void dev_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void dev_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint4 dev_ld_u4_pol(const uint4* ptr, uint64_t pol) { return ds41::prim::ld_u4_pol(ptr, pol); }
__device__ __forceinline__ uint2 dev_ld_u2_pol(const uint2* ptr, uint64_t pol) { return ds41::prim::ld_u2_pol(ptr, pol); }
