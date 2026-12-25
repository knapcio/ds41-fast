// ============================================================================
// include/ds41_prefill_opt.cuh — Pass 7B 0-ULP Exact Prefill Compute Kernels
//                                (Blackwell GB10 sm_121a, M >= 129 ONLY)
//
// Included inside `namespace ds41::runtime { namespace { ... } }` from
// `src/ds41_tp4_runtime.cu` right after device MMA/memory primitives.
//
// Contains:
//   1. `ds41_prefill_try_cublaslt_mxfp8(...)`:
//      Dynamic `dlopen("libcublasLt.so.13")` non-split-K VEC32_UE8M0 MXFP8
//      GEMM (140-155 TF, 0-ULP bit-exact) with lazy device SFB swizzle cache
//      for BF16 unfused dense projections (wq_a, wkv, wq_b, idx_wq_b).
//   2. `rt_prefill_linear_mxfp8_64x128_k128_kernel<OUT_BF16, FUSE_QUANT>`:
//      Pure CUDA 64x128x128 2-stage 1-sync 256T TRUE 2-CTA/SM (49,696 B SMEM)
//      MXFP8 GEMM (124-129 TF, 0-ULP bit-exact) for wo_a (grouped + fused
//      block-32 quant), wo_b (FP32), shared_w2 (FP32 c_evict_last), & fallback.
//   3. `rt_prefill_shared_w1w3_64x64_k128_kernel`:
//      64x64x128 2-stage 1-sync 256T TRUE 2-CTA/SM (49,696 B SMEM, 4x fewer
//      barriers) fused Shared W1+W3+SwiGLU+MXFP8 Quant.
//   4. `rt_prefill_moe_w1w3_a4_opt_kernel<M_TILE>`:
//      Register-hoisted mode-1 hybrid scales + disjoint 3-warp scale loading +
//      unrolled 2-stage K-loop + skip empty smA rows (0-ULP exact).
//   5. `rt_prefill_moe_w2_c4_opt_kernel<M_TILE, INPLACE_DST>`:
//      XOR-swizzled STS.64 smOut (zero 8-way bank conflicts) + in-place
//      d_band_f32 / d_moe_out accumulation (zero slot-5 DRAM copy, 4x5 SP
//      bands eliminating 4+1 fragmentation) + skip empty smA rows (0-ULP).
//   6. `rt_prefill_bf16_gemm_64x64_kernel<OUT_BF16, EPILOGUE>`:
//      64x64x64 2-CTA/SM BF16 MMA saturating all 48 SMs on Router (N=384)
//      and Compressor (N=512) at M_sp = 256..1024 (1.62x faster, 0-ULP).
//   7. `rt_prefill_kv_win_ring_commit_contig_kernel`:
//      128-CTA uint4 ring commit for contiguous single-slot prefill chunks.
// ============================================================================
#pragma once

// Env toggles (default ON; set to 0 for A/B ablation or fallback)
inline bool env_prefill_opt_enabled() {
    static const bool v = []() noexcept -> bool {
        const char* e = std::getenv("DS41_PREFILL_OPT");
        if (!e || e[0] == '\0') return true;
        return std::atoi(e) != 0;
    }();
    return v;
}

inline bool env_prefill_cublaslt_enabled() {
    static const bool v = []() noexcept -> bool {
        const char* e = std::getenv("DS41_PREFILL_CUBLASLT");
        if (!e || e[0] == '\0') return true;
        return std::atoi(e) != 0;
    }();
    return v;
}

// ============================================================================
// 1. Dynamic cuBLASLt VEC32_UE8M0 Non-Split-K MXFP8 GEMM (0-ULP Bit-Exact!)
// ============================================================================

// Swizzle row-major activation scale [M, k_blks] -> cuBLASLt 128x4 scale tiles
__global__ void rt_prefill_swizzle_sfa_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int M, int k_blks, int m_pad, int k_tiles
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = m_pad * k_tiles;
    if (idx >= total) return;
    const int r = idx / k_tiles;
    const int kt = idx - r * k_tiles;
    uint32_t v = 0x7F7F7F7Fu;
    if (r < M) {
        const int kb0 = kt * 4;
        if (kb0 + 4 <= k_blks) {
            v = __ldg(reinterpret_cast<const uint32_t*>(src + static_cast<size_t>(r) * k_blks + kb0));
        } else {
            uint32_t b0 = (kb0 + 0 < k_blks) ? __ldg(src + static_cast<size_t>(r) * k_blks + kb0 + 0) : 127u;
            uint32_t b1 = (kb0 + 1 < k_blks) ? __ldg(src + static_cast<size_t>(r) * k_blks + kb0 + 1) : 127u;
            uint32_t b2 = (kb0 + 2 < k_blks) ? __ldg(src + static_cast<size_t>(r) * k_blks + kb0 + 2) : 127u;
            uint32_t b3 = (kb0 + 3 < k_blks) ? __ldg(src + static_cast<size_t>(r) * k_blks + kb0 + 3) : 127u;
            v = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    const int r_tile = r >> 7;
    const int inner_r = r & 127;
    const int sub = inner_r >> 5;
    const int row32 = inner_r & 31;
    const size_t dst_off = (static_cast<size_t>(r_tile) * k_tiles + kt) * 512u + row32 * 16 + sub * 4;
    *reinterpret_cast<uint32_t*>(dst + dst_off) = v;
}

// Swizzle block-32x32 weight scale [N/32, k_blks] -> cuBLASLt 128x4 scale tiles
// (replicates each [nb, kb] across all 32 rows of block nb — 0-ULP exact!)
__global__ void rt_prefill_swizzle_sfb_blk32_kernel(
    const uint8_t* __restrict__ src_blk32,
    uint8_t* __restrict__ dst,
    int N, int k_blks, int n_pad, int k_tiles
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = n_pad * k_tiles;
    if (idx >= total) return;
    const int r = idx / k_tiles;
    const int kt = idx - r * k_tiles;
    uint32_t v = 0x7F7F7F7Fu;
    if (r < N) {
        const int nb = r >> 5;
        const int kb0 = kt * 4;
        if (kb0 + 4 <= k_blks) {
            v = __ldg(reinterpret_cast<const uint32_t*>(src_blk32 + static_cast<size_t>(nb) * k_blks + kb0));
        } else {
            uint32_t b0 = (kb0 + 0 < k_blks) ? __ldg(src_blk32 + static_cast<size_t>(nb) * k_blks + kb0 + 0) : 127u;
            uint32_t b1 = (kb0 + 1 < k_blks) ? __ldg(src_blk32 + static_cast<size_t>(nb) * k_blks + kb0 + 1) : 127u;
            uint32_t b2 = (kb0 + 2 < k_blks) ? __ldg(src_blk32 + static_cast<size_t>(nb) * k_blks + kb0 + 2) : 127u;
            uint32_t b3 = (kb0 + 3 < k_blks) ? __ldg(src_blk32 + static_cast<size_t>(nb) * k_blks + kb0 + 3) : 127u;
            v = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    const int r_tile = r >> 7;
    const int inner_r = r & 127;
    const int sub = inner_r >> 5;
    const int row32 = inner_r & 31;
    const size_t dst_off = (static_cast<size_t>(r_tile) * k_tiles + kt) * 512u + row32 * 16 + sub * 4;
    *reinterpret_cast<uint32_t*>(dst + dst_off) = v;
}

#if defined(__linux__)
struct PrefillCublasLtState {
    using fn_create_t = cublasStatus_t (*)(cublasLtHandle_t*);
    using fn_destroy_t = cublasStatus_t (*)(cublasLtHandle_t);
    using fn_desc_create_t = cublasStatus_t (*)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
    using fn_desc_destroy_t = cublasStatus_t (*)(cublasLtMatmulDesc_t);
    using fn_desc_set_t = cublasStatus_t (*)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
    using fn_lay_create_t = cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t);
    using fn_lay_destroy_t = cublasStatus_t (*)(cublasLtMatrixLayout_t);
    using fn_pref_create_t = cublasStatus_t (*)(cublasLtMatmulPreference_t*);
    using fn_pref_destroy_t = cublasStatus_t (*)(cublasLtMatmulPreference_t);
    using fn_pref_set_t = cublasStatus_t (*)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t);
    using fn_heur_t = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
                                         cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                         cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*);
    using fn_cfg_get_t = cublasStatus_t (*)(const cublasLtMatmulAlgo_t*, cublasLtMatmulAlgoConfigAttributes_t,
                                            void*, size_t, size_t*);
    using fn_get_version_t = size_t (*)();
    using fn_matmul_t = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*,
                                           const void*, cublasLtMatrixLayout_t,
                                           const void*, cublasLtMatrixLayout_t, const void*,
                                           const void*, cublasLtMatrixLayout_t,
                                           void*, cublasLtMatrixLayout_t,
                                           const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);

    void* dl = nullptr;
    cublasLtHandle_t handle = nullptr;
    size_t workspace_bytes = 16ULL * 1024ULL * 1024ULL;

    fn_create_t p_create = nullptr;
    fn_destroy_t p_destroy = nullptr;
    fn_desc_create_t p_desc_create = nullptr;
    fn_desc_destroy_t p_desc_destroy = nullptr;
    fn_desc_set_t p_desc_set = nullptr;
    fn_lay_create_t p_lay_create = nullptr;
    fn_lay_destroy_t p_lay_destroy = nullptr;
    fn_pref_create_t p_pref_create = nullptr;
    fn_pref_destroy_t p_pref_destroy = nullptr;
    fn_pref_set_t p_pref_set = nullptr;
    fn_heur_t p_heur = nullptr;
    fn_cfg_get_t p_cfg_get = nullptr;
    fn_get_version_t p_get_version = nullptr;
    fn_matmul_t p_matmul = nullptr;
    size_t cublaslt_version = 0;

    struct SfbKey {
        const uint8_t* ptr;
        int n;
        int k;
        bool operator==(const SfbKey& o) const { return ptr == o.ptr && n == o.n && k == o.k; }
    };
    struct SfbHash {
        size_t operator()(const SfbKey& k) const {
            size_t h = reinterpret_cast<uintptr_t>(k.ptr);
            h ^= static_cast<size_t>(k.n) * 0x9E3779B97F4A7C15ULL;
            h ^= static_cast<size_t>(k.k) * 0xBF58476D1CE4E5B9ULL;
            return h;
        }
    };
    struct AlgoKey {
        int m, n, k, out_bf16, in_bf16;
        bool operator==(const AlgoKey& o) const {
            return m == o.m && n == o.n && k == o.k && out_bf16 == o.out_bf16 && in_bf16 == o.in_bf16;
        }
    };
    struct AlgoHash {
        size_t operator()(const AlgoKey& k) const {
            return (static_cast<size_t>(k.m) << 32) ^ (static_cast<size_t>(k.n) << 16) ^
                   (static_cast<size_t>(k.k) << 2) ^ (static_cast<size_t>(k.out_bf16) << 1) ^
                   static_cast<size_t>(k.in_bf16);
        }
    };
    struct CachedPlan {
        bool valid = false;
        cublasLtMatmulAlgo_t algo{};
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layA = nullptr;
        cublasLtMatrixLayout_t layB = nullptr;
        cublasLtMatrixLayout_t layC = nullptr;
    };
    struct StreamCtx {
        void* workspace = nullptr;
        uint8_t* sfa_buf = nullptr;
        size_t sfa_cap = 0;
        std::unordered_map<AlgoKey, CachedPlan, AlgoHash> plan_cache;
        std::unordered_map<SfbKey, uint8_t*, SfbHash> sfb_cache;
    };

    struct SfbStageGuard {
        cudaStream_t stream = nullptr;
        std::vector<std::pair<SfbKey, uint8_t*>> staged;
        bool committed = false;
        explicit SfbStageGuard(cudaStream_t s) noexcept : stream(s) {}
        SfbStageGuard(const SfbStageGuard&) = delete;
        SfbStageGuard& operator=(const SfbStageGuard&) = delete;
        cudaError_t rollback_sync() noexcept {
            cudaError_t serr = cudaSuccess;
            if (!committed && !staged.empty()) {
                serr = cudaStreamSynchronize(stream);
                if (serr == cudaSuccess) {
                    for (auto& kv : staged) {
                        if (kv.second) (void)cudaFree(kv.second);
                    }
                }
                // Quarantine staged allocations if stream sync failed so in-flight GPU work
                // can never touch freed memory.
                staged.clear();
            }
            committed = true;
            return serr;
        }
        ~SfbStageGuard() noexcept {
            (void)rollback_sync();
        }
        void commit(std::unordered_map<SfbKey, uint8_t*, SfbHash>& dst_cache) {
            auto merged = dst_cache;
            merged.reserve(merged.size() + staged.size());
            for (auto& kv : staged) {
                merged.emplace(kv.first, kv.second);
            }
            dst_cache.swap(merged);
            staged.clear();
            committed = true;
        }
    };

    std::mutex mu;
    bool init_attempted = false;
    bool ready = false;
    std::unordered_map<cudaStream_t, StreamCtx> stream_ctx;

    bool try_open_candidate(const char* path) {
        void* cand_dl = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
        if (!cand_dl) return false;
        auto c_create       = reinterpret_cast<fn_create_t>(dlsym(cand_dl, "cublasLtCreate"));
        auto c_destroy      = reinterpret_cast<fn_destroy_t>(dlsym(cand_dl, "cublasLtDestroy"));
        auto c_desc_create  = reinterpret_cast<fn_desc_create_t>(dlsym(cand_dl, "cublasLtMatmulDescCreate"));
        auto c_desc_destroy = reinterpret_cast<fn_desc_destroy_t>(dlsym(cand_dl, "cublasLtMatmulDescDestroy"));
        auto c_desc_set     = reinterpret_cast<fn_desc_set_t>(dlsym(cand_dl, "cublasLtMatmulDescSetAttribute"));
        auto c_lay_create   = reinterpret_cast<fn_lay_create_t>(dlsym(cand_dl, "cublasLtMatrixLayoutCreate"));
        auto c_lay_destroy  = reinterpret_cast<fn_lay_destroy_t>(dlsym(cand_dl, "cublasLtMatrixLayoutDestroy"));
        auto c_pref_create  = reinterpret_cast<fn_pref_create_t>(dlsym(cand_dl, "cublasLtMatmulPreferenceCreate"));
        auto c_pref_destroy = reinterpret_cast<fn_pref_destroy_t>(dlsym(cand_dl, "cublasLtMatmulPreferenceDestroy"));
        auto c_pref_set     = reinterpret_cast<fn_pref_set_t>(dlsym(cand_dl, "cublasLtMatmulPreferenceSetAttribute"));
        auto c_heur         = reinterpret_cast<fn_heur_t>(dlsym(cand_dl, "cublasLtMatmulAlgoGetHeuristic"));
        auto c_cfg_get      = reinterpret_cast<fn_cfg_get_t>(dlsym(cand_dl, "cublasLtMatmulAlgoConfigGetAttribute"));
        auto c_get_version  = reinterpret_cast<fn_get_version_t>(dlsym(cand_dl, "cublasLtGetVersion"));
        auto c_matmul       = reinterpret_cast<fn_matmul_t>(dlsym(cand_dl, "cublasLtMatmul"));
        if (!c_create || !c_destroy || !c_desc_create || !c_desc_destroy || !c_desc_set ||
            !c_lay_create || !c_lay_destroy || !c_pref_create || !c_pref_destroy ||
            !c_pref_set || !c_heur || !c_cfg_get || !c_get_version || !c_matmul) {
            dlclose(cand_dl);
            return false;
        }
        const size_t cand_ver = c_get_version();
        if (cand_ver == 0u || cand_ver > static_cast<size_t>(UINT32_MAX)) {
            dlclose(cand_dl);
            return false;
        }
        cublasLtHandle_t cand_handle = nullptr;
        if (c_create(&cand_handle) != CUBLAS_STATUS_SUCCESS || !cand_handle) {
            dlclose(cand_dl);
            return false;
        }
        dl             = cand_dl;
        handle         = cand_handle;
        p_create       = c_create;
        p_destroy      = c_destroy;
        p_desc_create  = c_desc_create;
        p_desc_destroy = c_desc_destroy;
        p_desc_set     = c_desc_set;
        p_lay_create   = c_lay_create;
        p_lay_destroy  = c_lay_destroy;
        p_pref_create  = c_pref_create;
        p_pref_destroy = c_pref_destroy;
        p_pref_set     = c_pref_set;
        p_heur         = c_heur;
        p_cfg_get      = c_cfg_get;
        p_get_version  = c_get_version;
        p_matmul       = c_matmul;
        cublaslt_version = cand_ver;
        ready = true;
        return true;
    }

    bool ensure_init() {
        if (init_attempted) return ready;
        init_attempted = true;
        if (const char* lib_dir = std::getenv("DS41_CUDA_LIB_DIR"); lib_dir && lib_dir[0] != '\0') {
            std::string dir(lib_dir);
            while (!dir.empty() && dir.back() == '/') dir.pop_back();
            const std::string cands[2] = {dir + "/libcublasLt.so.13", dir + "/libcublasLt.so"};
            for (const auto& p : cands) {
                if (try_open_candidate(p.c_str())) return true;
            }
            return false; // Strict pin: never silently fall back to system libraries when DS41_CUDA_LIB_DIR is set
        }
        const char* names[] = {
            "libcublasLt.so.13",
            "/usr/local/cuda/lib64/libcublasLt.so.13",
            "/usr/local/cuda/lib64/libcublasLt.so",
            "libcublasLt.so.12",
            "libcublasLt.so"
        };
        for (const char* nm : names) {
            if (try_open_candidate(nm)) return true;
        }
        return false;
    }

    // The caller then runs its own kernel: maybe slower, and the log should say so if a new cuBLASLt changes it.
    int no_plan_lines = 0;
    void note_no_plan(int M, int N, int K) {
        if (++no_plan_lines > 4) return;
        std::fprintf(stderr, "[ds41_tp4] NOTICE: cuBLASLt %zu has no plan without split K for M=%d N=%d K=%d, another kernel runs\n",
                     cublaslt_version, M, N, K);
    }

    void destroy_plan(CachedPlan& p) {
        if (p.layA && p_lay_destroy) p_lay_destroy(p.layA);
        if (p.layB && p_lay_destroy) p_lay_destroy(p.layB);
        if (p.layC && p_lay_destroy) p_lay_destroy(p.layC);
        if (p.desc && p_desc_destroy) p_desc_destroy(p.desc);
        p = CachedPlan{};
    }

    bool bind_mxfp8_scales(StreamCtx& ctx, const AlgoKey& key, CachedPlan* plan,
                           const uint8_t* a_scale, const uint8_t* b_scale) {
        if (!plan || !plan->valid || !plan->desc) return false;
        if (p_desc_set(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale, sizeof(a_scale)) == CUBLAS_STATUS_SUCCESS &&
            p_desc_set(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale, sizeof(b_scale)) == CUBLAS_STATUS_SUCCESS) {
            return true;
        }
        destroy_plan(*plan);
        ctx.plan_cache.erase(key);
        return false;
    }

    StreamCtx* get_stream_ctx(cudaStream_t stream, bool allow_alloc = true) {
        if (!allow_alloc) {
            auto it = stream_ctx.find(stream);
            if (it == stream_ctx.end() || !it->second.workspace) return nullptr;
            return &it->second;
        }
        auto& ctx = stream_ctx[stream];
        if (!ctx.workspace) {
            if (cudaPeekAtLastError() != cudaSuccess) return nullptr;
            const cudaError_t merr = cudaMalloc(&ctx.workspace, workspace_bytes);
            if (merr != cudaSuccess) {
                if (merr == cudaErrorMemoryAllocation &&
                    cudaPeekAtLastError() == cudaErrorMemoryAllocation) {
                    (void)cudaGetLastError();
                }
                ctx.workspace = nullptr;
                return nullptr;
            }
        }
        return &ctx;
    }

    bool ensure_sfa_buf(StreamCtx& ctx, size_t bytes, bool allow_alloc = true) {
        if (bytes <= ctx.sfa_cap && ctx.sfa_buf != nullptr) return true;
        if (!allow_alloc) return false;
        if (cudaPeekAtLastError() != cudaSuccess) return false;
        if (ctx.sfa_buf) {
            const cudaError_t ferr = cudaFree(ctx.sfa_buf);
            ctx.sfa_buf = nullptr;
            ctx.sfa_cap = 0;
            if (ferr != cudaSuccess) return false;
        }
        const cudaError_t merr = cudaMalloc(&ctx.sfa_buf, bytes);
        if (merr != cudaSuccess) {
            if (merr == cudaErrorMemoryAllocation &&
                cudaPeekAtLastError() == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
            }
            ctx.sfa_buf = nullptr;
            return false;
        }
        ctx.sfa_cap = bytes;
        return true;
    }

    uint8_t* stage_or_find_sfb_async(
        StreamCtx& ctx, const uint8_t* src_blk32, int N, int K, cudaStream_t stream,
        SfbStageGuard& guard
    ) {
        SfbKey key{src_blk32, N, K};
        auto it = ctx.sfb_cache.find(key);
        if (it != ctx.sfb_cache.end()) return it->second;
        for (const auto& kv : guard.staged) {
            if (kv.first == key) return kv.second;
        }
        if (cudaPeekAtLastError() != cudaSuccess) return nullptr;
        guard.staged.reserve(guard.staged.size() + 1u);
        const int k_blks = K >> 5;
        const int n_pad = ((N + 127) / 128) * 128;
        const int k_tiles = (k_blks + 3) / 4;
        const size_t bytes = static_cast<size_t>(n_pad) * static_cast<size_t>(k_tiles) * 4u;
        uint8_t* dst = nullptr;
        const cudaError_t merr = cudaMalloc(&dst, bytes);
        if (merr != cudaSuccess) {
            if (merr == cudaErrorMemoryAllocation &&
                cudaPeekAtLastError() == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
            }
            return nullptr;
        }
        const int total = n_pad * k_tiles;
        rt_prefill_swizzle_sfb_blk32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            src_blk32, dst, N, k_blks, n_pad, k_tiles);
        guard.staged.emplace_back(key, dst);
        if (cudaPeekAtLastError() != cudaSuccess) {
            return nullptr;
        }
        return dst;
    }

    uint8_t* get_or_swizzle_sfb(
        StreamCtx& ctx, const uint8_t* src_blk32, int N, int K, cudaStream_t stream,
        cudaError_t* fatal_err_out = nullptr,
        bool allow_alloc = true
    ) {
        if (fatal_err_out) *fatal_err_out = cudaSuccess;
        SfbKey key{src_blk32, N, K};
        auto it = ctx.sfb_cache.find(key);
        if (it != ctx.sfb_cache.end()) return it->second;
        // Live runtime calls pass allow_alloc=false so an uncached SFB cleanly falls back
        // to the zero-alloc custom MMA kernel instead of invoking cudaMalloc behind an
        // in-flight distributed collective.
        if (!allow_alloc) return nullptr;
        // Live path: NEVER call cudaStreamSynchronize(stream) here (must never block ahead of
        // outer runtime abort_transport on distributed collectives). ctx.sfb_cache is strictly
        // per-stream, so subsequent cuBLASLt launches on `stream` are stream-ordered after
        // the swizzle kernel without any host sync!
        SfbStageGuard guard(stream);
        uint8_t* dst = stage_or_find_sfb_async(ctx, src_blk32, N, K, stream, guard);
        if (!dst) {
            if (!guard.staged.empty()) {
                // Swizzle kernel launch failed after allocation: quarantine staged buffer without
                // synchronizing and propagate exact fatal error to outer runtime guard!
                const cudaError_t perr = cudaPeekAtLastError();
                guard.staged.clear();
                guard.committed = true;
                if (fatal_err_out) {
                    *fatal_err_out = (perr != cudaSuccess) ? perr : cudaErrorLaunchFailure;
                }
            } else {
                const cudaError_t perr = cudaPeekAtLastError();
                if (perr != cudaSuccess && fatal_err_out) *fatal_err_out = perr;
            }
            return nullptr;
        }
        try {
            guard.commit(ctx.sfb_cache);
        } catch (...) {
            // Host OOM while inserting into per-stream map: quarantine staged GPU buffer
            // without synchronizing and propagate fatal error.
            guard.staged.clear();
            guard.committed = true;
            if (fatal_err_out) *fatal_err_out = cudaErrorMemoryAllocation;
            return nullptr;
        }
        return dst;
    }

    CachedPlan* get_or_build_plan(StreamCtx& ctx, int M, int N, int K, bool out_bf16,
                                  const uint8_t* sfb_sw, const uint8_t* sfa_sw) {
        AlgoKey key{M, N, K, out_bf16 ? 1 : 0, 0};
        auto it = ctx.plan_cache.find(key);
        if (it != ctx.plan_cache.end()) return &it->second;

        CachedPlan plan;
        if (p_desc_create(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            p_lay_create(&plan.layA, CUDA_R_8F_E4M3, K, N, K) == CUBLAS_STATUS_SUCCESS &&
            p_lay_create(&plan.layB, CUDA_R_8F_E4M3, K, M, K) == CUBLAS_STATUS_SUCCESS &&
            p_lay_create(&plan.layC, out_bf16 ? CUDA_R_16BF : CUDA_R_32F, N, M, N) == CUBLAS_STATUS_SUCCESS) {
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            const bool desc_ok =
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)) == CUBLAS_STATUS_SUCCESS &&
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)) == CUBLAS_STATUS_SUCCESS &&
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sfb_sw, sizeof(sfb_sw)) == CUBLAS_STATUS_SUCCESS &&
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sfa_sw, sizeof(sfa_sw)) == CUBLAS_STATUS_SUCCESS;

            cublasLtMatmulPreference_t pref = nullptr;
            if (desc_ok && p_pref_create(&pref) == CUBLAS_STATUS_SUCCESS) {
                if (p_pref_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes)) ==
                    CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulHeuristicResult_t res[16];
                    int nres = 0;
                    if (p_heur(handle, plan.desc, plan.layA, plan.layB, plan.layC, plan.layC,
                               pref, 16, res, &nres) == CUBLAS_STATUS_SUCCESS) {
                        for (int i = 0; i < nres; ++i) {
                            if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
                            uint32_t sk = 0u;
                            size_t ret = 0;
                            if (p_cfg_get(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &ret) ==
                                    CUBLAS_STATUS_SUCCESS &&
                                ret == sizeof(sk) && sk == 1u) {
                                plan.algo = res[i].algo;
                                plan.valid = true;
                                break;
                            }
                        }
                    }
                }
                p_pref_destroy(pref);
            }
        }
        if (!plan.valid) {
            destroy_plan(plan);
            note_no_plan(M, N, K);
            return nullptr;
        }
        auto ins = ctx.plan_cache.emplace(key, plan);
        return &ins.first->second;
    }

    CachedPlan* get_or_build_bf16_plan(StreamCtx& ctx, int M, int N, int K, bool out_bf16) {
        AlgoKey key{M, N, K, out_bf16 ? 1 : 0, 1};
        auto it = ctx.plan_cache.find(key);
        if (it != ctx.plan_cache.end()) return &it->second;

        CachedPlan plan;
        if (p_desc_create(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            p_lay_create(&plan.layA, CUDA_R_16BF, K, N, K) == CUBLAS_STATUS_SUCCESS &&
            p_lay_create(&plan.layB, CUDA_R_16BF, K, M, K) == CUBLAS_STATUS_SUCCESS &&
            p_lay_create(&plan.layC, out_bf16 ? CUDA_R_16BF : CUDA_R_32F, N, M, N) == CUBLAS_STATUS_SUCCESS) {
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            const bool desc_ok =
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS;

            cublasLtMatmulPreference_t pref = nullptr;
            if (desc_ok && p_pref_create(&pref) == CUBLAS_STATUS_SUCCESS) {
                if (p_pref_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes)) ==
                    CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulHeuristicResult_t res[16];
                    int nres = 0;
                    if (p_heur(handle, plan.desc, plan.layA, plan.layB, plan.layC, plan.layC,
                               pref, 16, res, &nres) == CUBLAS_STATUS_SUCCESS) {
                        for (int i = 0; i < nres; ++i) {
                            if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
                            uint32_t sk = 0u;
                            size_t ret = 0;
                            if (p_cfg_get(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &ret) ==
                                    CUBLAS_STATUS_SUCCESS &&
                                ret == sizeof(sk) && sk == 1u) {
                                plan.algo = res[i].algo;
                                plan.valid = true;
                                break;
                            }
                        }
                    }
                }
                p_pref_destroy(pref);
            }
        }
        if (!plan.valid) {
            destroy_plan(plan);
            note_no_plan(M, N, K);
            return nullptr;
        }
        auto ins = ctx.plan_cache.emplace(key, plan);
        return &ins.first->second;
    }

    void clear_stream_and_sfb(cudaStream_t stream) {
        auto it = stream_ctx.find(stream);
        if (it != stream_ctx.end()) {
            for (auto& kv : it->second.plan_cache) {
                if (kv.second.layA && p_lay_destroy) p_lay_destroy(kv.second.layA);
                if (kv.second.layB && p_lay_destroy) p_lay_destroy(kv.second.layB);
                if (kv.second.layC && p_lay_destroy) p_lay_destroy(kv.second.layC);
                if (kv.second.desc && p_desc_destroy) p_desc_destroy(kv.second.desc);
            }
            for (auto& kv : it->second.sfb_cache) {
                if (kv.second) (void)cudaFree(kv.second);
            }
            it->second.sfb_cache.clear();
            if (it->second.sfa_buf) (void)cudaFree(it->second.sfa_buf);
            if (it->second.workspace) (void)cudaFree(it->second.workspace);
            stream_ctx.erase(it);
        }
        if (stream_ctx.empty()) {
            if (handle && p_destroy) {
                (void)p_destroy(handle);
                handle = nullptr;
            }
            if (dl) {
                dlclose(dl);
                dl = nullptr;
            }
            p_create = nullptr; p_destroy = nullptr;
            p_desc_create = nullptr; p_desc_destroy = nullptr; p_desc_set = nullptr;
            p_lay_create = nullptr; p_lay_destroy = nullptr;
            p_pref_create = nullptr; p_pref_destroy = nullptr; p_pref_set = nullptr;
            p_heur = nullptr; p_cfg_get = nullptr; p_get_version = nullptr; p_matmul = nullptr;
            cublaslt_version = 0u;
            init_attempted = false;
            ready = false;
        }
    }
};

inline PrefillCublasLtState& prefill_cublaslt_state() {
    static PrefillCublasLtState st;
    return st;
}

struct PrefillCublasLtWarmEntry {
    const uint8_t* w_weight;
    const uint8_t* w_scale;
    int N;
    int K;
    int w_row_off;
};

inline cudaError_t ds41_prefill_prewarm_cublaslt(
    const PrefillCublasLtWarmEntry* entries,
    size_t num_entries,
    const uint8_t* d_dummy_act_fp8,
    const uint8_t* d_dummy_act_scale,
    void* d_dummy_out_bf16,
    const __nv_bfloat16* d_dummy_bf16_x,
    const __nv_bfloat16* d_dummy_bf16_w,
    int bf16_n,
    int bf16_k,
    int max_M,
    cudaStream_t stream
) {
    if (!env_prefill_opt_enabled() || !env_prefill_cublaslt_enabled()) return cudaSuccess;
    if (max_M < 129 || !d_dummy_act_fp8 || !d_dummy_act_scale || !d_dummy_out_bf16) return cudaSuccess;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_st);
    if (cap_err != cudaSuccess) return cap_err;
    if (cap_st == cudaStreamCaptureStatusInvalidated) return cudaErrorStreamCaptureInvalidated;
    if (cap_st != cudaStreamCaptureStatusNone) return cudaSuccess;

    auto& st = prefill_cublaslt_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_init()) return cudaSuccess;
    auto* ctx = st.get_stream_ctx(stream);
    if (!ctx) return cudaPeekAtLastError();

    // Pre-size sfa_buf for max_M x K=5120 so first prefill never reallocates
    {
        const int m_pad = ((max_M + 127) / 128) * 128;
        const int k_tiles = ((5120 >> 5) + 3) / 4;
        if (!st.ensure_sfa_buf(*ctx, static_cast<size_t>(m_pad) * static_cast<size_t>(k_tiles) * 4u)) {
            return cudaPeekAtLastError();
        }
    }

    // Batch-swizzle ALL bound layer dense FP8 SFBs inside an RAII transaction; publish ONLY after sync succeeds!
    const PrefillCublasLtWarmEntry* first_valid = nullptr;
    uint8_t* first_sfb = nullptr;
    struct ShapeNK { int n, k; };
    std::vector<ShapeNK> uniq_shapes;
    PrefillCublasLtState::SfbStageGuard guard(stream);
    guard.staged.reserve(num_entries);
    if (const cudaError_t pending = cudaPeekAtLastError(); pending != cudaSuccess) return pending;
    for (size_t i = 0; i < num_entries; ++i) {
        const auto& e = entries[i];
        if (!e.w_weight || !e.w_scale || (e.N & 127) != 0 || (e.K & 127) != 0 || (e.w_row_off & 31) != 0) {
            continue;
        }
        const int k_blks = e.K >> 5;
        const uint8_t* w_sc_ptr = e.w_scale + static_cast<size_t>(e.w_row_off >> 5) * k_blks;
        uint8_t* sfb_sw = st.stage_or_find_sfb_async(*ctx, w_sc_ptr, e.N, e.K, stream, guard);
        if (!sfb_sw) {
            const cudaError_t perr = cudaPeekAtLastError();
            const cudaError_t rerr = guard.rollback_sync();
            return (perr != cudaSuccess) ? perr : rerr;
        }
        if (!first_valid) {
            first_valid = &e;
            first_sfb = sfb_sw;
        }
        bool seen = false;
        for (const auto& s : uniq_shapes) {
            if (s.n == e.N && s.k == e.K) { seen = true; break; }
        }
        if (!seen) uniq_shapes.push_back({e.N, e.K});
    }

    // Warm heuristic cache for canonical prefill shapes + 1 tiny dummy matmul to load cuBLASLt cubins
    const int warm_ms[] = {256, 512, 1024, 2048, 4096};
    if (first_valid && first_sfb && ctx->sfa_buf) {
        for (const auto& s : uniq_shapes) {
            for (int wm : warm_ms) {
                if (wm > max_M) continue;
                (void)st.get_or_build_plan(*ctx, wm, s.n, s.k, true, first_sfb, ctx->sfa_buf);
            }
        }
        const int wm0 = std::min(max_M, 256);
        auto* plan = st.get_or_build_plan(*ctx, wm0, first_valid->N, first_valid->K, true, first_sfb, ctx->sfa_buf);
        if (plan && plan->valid) {
            const int k_blks = first_valid->K >> 5;
            const int m_pad = ((wm0 + 127) / 128) * 128;
            const int k_tiles = (k_blks + 3) / 4;
            rt_prefill_swizzle_sfa_kernel<<<(m_pad * k_tiles + 255) / 256, 256, 0, stream>>>(
                d_dummy_act_scale, ctx->sfa_buf, wm0, k_blks, m_pad, k_tiles);
            if (const cudaError_t lerr = cudaPeekAtLastError(); lerr != cudaSuccess) {
                (void)guard.rollback_sync();
                return lerr;
            }
            const PrefillCublasLtState::AlgoKey wkey{wm0, first_valid->N, first_valid->K, 1, 0};
            if (st.bind_mxfp8_scales(*ctx, wkey, plan, first_sfb, ctx->sfa_buf)) {
                const float alpha = 1.0f, beta = 0.0f;
                const uint8_t* w_ptr = first_valid->w_weight + static_cast<size_t>(first_valid->w_row_off) * first_valid->K;
                const cublasStatus_t mst = st.p_matmul(
                    st.handle, plan->desc,
                    &alpha, w_ptr, plan->layA, d_dummy_act_fp8, plan->layB,
                    &beta, d_dummy_out_bf16, plan->layC, d_dummy_out_bf16, plan->layC,
                    &plan->algo, ctx->workspace, st.workspace_bytes, stream);
                if (mst == CUBLAS_STATUS_EXECUTION_FAILED || mst == CUBLAS_STATUS_INTERNAL_ERROR) {
                    const cudaError_t rerr = guard.rollback_sync();
                    return (rerr != cudaSuccess) ? rerr : cudaErrorLaunchFailure;
                }
            }
        }
    }

    if (d_dummy_bf16_x && d_dummy_bf16_w && bf16_n >= 64 && (bf16_n & 15) == 0 && (bf16_k & 31) == 0) {
        const int wm0 = std::min(max_M, 256);
        auto* bplan = st.get_or_build_bf16_plan(*ctx, wm0, bf16_n, bf16_k, true);
        if (bplan && bplan->valid) {
            const float alpha = 1.0f, beta = 0.0f;
            const cublasStatus_t mst = st.p_matmul(
                st.handle, bplan->desc,
                &alpha, d_dummy_bf16_w, bplan->layA, d_dummy_bf16_x, bplan->layB,
                &beta, d_dummy_out_bf16, bplan->layC, d_dummy_out_bf16, bplan->layC,
                &bplan->algo, ctx->workspace, st.workspace_bytes, stream);
            if (mst == CUBLAS_STATUS_EXECUTION_FAILED || mst == CUBLAS_STATUS_INTERNAL_ERROR) {
                const cudaError_t rerr = guard.rollback_sync();
                return (rerr != cudaSuccess) ? rerr : cudaErrorLaunchFailure;
            }
        }
    }
    const cudaError_t serr = cudaStreamSynchronize(stream);
    if (serr != cudaSuccess) {
        // Fence failed: quarantine staged buffers without freeing and propagate error!
        guard.staged.clear();
        guard.committed = true;
        return serr;
    }
    guard.commit(ctx->sfb_cache);
    return cudaSuccess;
}

inline void ds41_prefill_cublaslt_clear_stream(cudaStream_t stream) {
    auto& st = prefill_cublaslt_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.clear_stream_and_sfb(stream);
}

inline bool ds41_prefill_try_cublaslt_mxfp8(
    const uint8_t* d_act_fp8,
    const uint8_t* d_act_scale,
    const uint8_t* w_weight,
    const uint8_t* w_scale,
    void* d_out,
    bool out_bf16,
    int M, int N, int K,
    int w_row_off,
    cudaStream_t stream,
    bool* fatal_out = nullptr,
    cudaError_t* fatal_err_out = nullptr,
    bool allow_alloc = true
) {
    if (fatal_out) *fatal_out = false;
    if (fatal_err_out) *fatal_err_out = cudaSuccess;
    if (!env_prefill_cublaslt_enabled()) return false;
    if (M < 129 || (N & 127) != 0 || (K & 127) != 0 || (w_row_off & 31) != 0) return false;
    if (!d_act_fp8 || !d_act_scale || !w_weight || !w_scale || !d_out) return false;

    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false; // Never capture growable sfa_buf / lazy SFB pointers into a CUDA Graph!
    }

    auto& st = prefill_cublaslt_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (allow_alloc) {
        if (!st.ensure_init()) return false;
    } else if (!st.ready) {
        return false;
    }
    auto* ctx = st.get_stream_ctx(stream, allow_alloc);
    if (!ctx) return false;

    const int k_blks = K >> 5;
    const int m_pad = ((M + 127) / 128) * 128;
    const int k_tiles = (k_blks + 3) / 4;
    const size_t sfa_bytes = static_cast<size_t>(m_pad) * static_cast<size_t>(k_tiles) * 4u;
    if (!st.ensure_sfa_buf(*ctx, sfa_bytes, allow_alloc)) return false;

    const uint8_t* w_ptr = w_weight + static_cast<size_t>(w_row_off) * K;
    const uint8_t* w_sc_ptr = w_scale + static_cast<size_t>(w_row_off >> 5) * k_blks;
    cudaError_t sfb_err = cudaSuccess;
    uint8_t* sfb_sw = st.get_or_swizzle_sfb(*ctx, w_sc_ptr, N, K, stream, &sfb_err, allow_alloc);
    if (!sfb_sw) {
        if (sfb_err != cudaSuccess) {
            if (fatal_out) *fatal_out = true;
            if (fatal_err_out) *fatal_err_out = sfb_err;
        }
        return false;
    }

    if (const cudaError_t perr = cudaPeekAtLastError(); perr != cudaSuccess) {
        if (fatal_out) *fatal_out = true;
        if (fatal_err_out) *fatal_err_out = perr;
        return false;
    }
    const int tot_a = m_pad * k_tiles;
    rt_prefill_swizzle_sfa_kernel<<<(tot_a + 255) / 256, 256, 0, stream>>>(
        d_act_scale, ctx->sfa_buf, M, k_blks, m_pad, k_tiles);
    if (const cudaError_t lerr = cudaPeekAtLastError(); lerr != cudaSuccess) {
        if (fatal_out) *fatal_out = true;
        if (fatal_err_out) *fatal_err_out = lerr;
        return false;
    }

    auto* plan = st.get_or_build_plan(*ctx, M, N, K, out_bf16, sfb_sw, ctx->sfa_buf);
    if (!plan || !plan->valid) return false;

    const PrefillCublasLtState::AlgoKey pkey{M, N, K, out_bf16 ? 1 : 0, 0};
    if (!st.bind_mxfp8_scales(*ctx, pkey, plan, sfb_sw, ctx->sfa_buf)) return false;

    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t cst = st.p_matmul(
        st.handle, plan->desc,
        &alpha, w_ptr, plan->layA, d_act_fp8, plan->layB,
        &beta, d_out, plan->layC, d_out, plan->layC,
        &plan->algo, ctx->workspace, st.workspace_bytes, stream);
    if (cst == CUBLAS_STATUS_EXECUTION_FAILED || cst == CUBLAS_STATUS_INTERNAL_ERROR) {
        if (fatal_out) *fatal_out = true;
    }
    return (cst == CUBLAS_STATUS_SUCCESS);
}

inline bool ds41_prefill_try_cublaslt_bf16(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w,
    void* d_y,
    bool out_bf16,
    int M, int N, int K,
    float scale_out,
    cudaStream_t stream,
    bool* fatal_out = nullptr,
    bool allow_alloc = true
) {
    if (fatal_out) *fatal_out = false;
    if (!env_prefill_cublaslt_enabled()) return false;
    if (M < 129 || N < 64 || (K & 31) != 0 || (N & 15) != 0) return false;
    if (!d_x || !d_w || !d_y) return false;

    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false; // Never capture growable sfa_buf / lazy SFB pointers into a CUDA Graph!
    }

    auto& st = prefill_cublaslt_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (allow_alloc) {
        if (!st.ensure_init()) return false;
    } else if (!st.ready) {
        return false;
    }
    auto* ctx = st.get_stream_ctx(stream, allow_alloc);
    if (!ctx) return false;

    auto* plan = st.get_or_build_bf16_plan(*ctx, M, N, K, out_bf16);
    if (!plan || !plan->valid) return false;

    const float alpha = scale_out, beta = 0.0f;
    cublasStatus_t cst = st.p_matmul(
        st.handle, plan->desc,
        &alpha, d_w, plan->layA, d_x, plan->layB,
        &beta, d_y, plan->layC, d_y, plan->layC,
        &plan->algo, ctx->workspace, st.workspace_bytes, stream);
    if (cst == CUBLAS_STATUS_EXECUTION_FAILED || cst == CUBLAS_STATUS_INTERNAL_ERROR) {
        if (fatal_out) *fatal_out = true;
    }
    return (cst == CUBLAS_STATUS_SUCCESS);
}
#else
struct PrefillCublasLtWarmEntry {
    const uint8_t* w_weight;
    const uint8_t* w_scale;
    int N;
    int K;
    int w_row_off;
};
inline cudaError_t ds41_prefill_prewarm_cublaslt(
    const PrefillCublasLtWarmEntry*, size_t,
    const uint8_t*, const uint8_t*, void*,
    const __nv_bfloat16*, const __nv_bfloat16*, int, int, int, cudaStream_t
) {
    return cudaSuccess;
}
inline bool ds41_prefill_try_cublaslt_mxfp8(
    const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*,
    void*, bool, int, int, int, int, cudaStream_t,
    bool* fatal_out = nullptr, cudaError_t* fatal_err_out = nullptr, bool = true
) {
    if (fatal_out) *fatal_out = false;
    if (fatal_err_out) *fatal_err_out = cudaSuccess;
    return false;
}
inline bool ds41_prefill_try_cublaslt_bf16(
    const __nv_bfloat16*, const __nv_bfloat16*, void*, bool, int, int, int, float, cudaStream_t,
    bool* fatal_out = nullptr, bool = true
) {
    if (fatal_out) *fatal_out = false;
    return false;
}
inline void ds41_prefill_cublaslt_clear_stream(cudaStream_t) {}
#endif

// ============================================================================
// 2. Pure CUDA 64x128x128 2-Stage 1-Sync 256T TRUE 2-CTA/SM MXFP8 GEMM
//    - SMEM = 49,696 B <= 50,176 B -> GUARANTEED 2 CTAs/SM on GB10!
//    - 128B full DRAM cache-line loads, uint32_t scale loads, unrolled 0/1!
//    - Supports grouped batched wo_a + fused block-32 MXFP8 quant epilogue,
//      single-pass FP32 epilogue (wo_b, shared_w2 with c_evict_last), & BF16!
// ============================================================================
template <bool OUT_BF16, bool FUSE_QUANT = false>
__global__ __launch_bounds__(256, 2) void rt_prefill_linear_mxfp8_64x128_k128_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ C_out,
    int M, int N, int K,
    int w_row_off, int w_col_off, int w_cols_stride,
    int a_row_stride, int a_group_off,
    int c_row_stride, int c_group_off,
    int w_group_row_stride,
    uint8_t* __restrict__ C_fp8_out = nullptr,
    uint8_t* __restrict__ C_sc_out = nullptr,
    bool c_evict_last = false
) {
    constexpr int M_TILE = 64;
    constexpr int N_TILE = 128;
    constexpr int K_STEP = 128;
    constexpr int N_BLKS = 4; // 128 / 32

    const int grp_id = static_cast<int>(blockIdx.z);
    const int grid_n = static_cast<int>(gridDim.x);
    const int grid_m = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    constexpr int GROUP_M = 8;
    const int group_size = GROUP_M * grid_n;
    const int grp = lin / group_size;
    const int first_m = grp * GROUP_M;
    const int cur_gm = min(GROUP_M, grid_m - first_m);
    const int rem = lin - grp * group_size;
    const int m_cta = (first_m + (rem % cur_gm)) * M_TILE;
    const int n_cta = (rem / cur_gm) * N_TILE;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;                       // 0..7
    const int t = lane & 3;                        // 0..3
    // 2 M-warps x 4 N-warps -> each warp owns 32x32 (WM_SUB=2, WN_SUB=4 -> 32 acc floats!)
    const int mw = warp_id >> 2;                   // 0..1
    const int nw = warp_id & 3;                    // 0..3
    const int wm = mw * 32;
    const int wn = nw * 32;

    const int k_steps = K >> 7;        // K / 128
    const int a_k_blocks = a_row_stride >> 5;
    const int w_k_blocks = w_cols_stride >> 5;
    const int w_kb_off = w_col_off >> 5;
    const int g_a_col_off = grp_id * a_group_off;
    const int g_a_kb_off = g_a_col_off >> 5;
    const int g_w_row_off = w_row_off + grp_id * w_group_row_stride;
    const int g_c_col_off = grp_id * c_group_off;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    // 49,152 B union + 544 B scale SMEM = 49,696 B <= 50,176 B (TRUE 2 CTAs/SM!)
    __shared__ __align__(16) union {
        struct {
            uint4 smA[2][M_TILE][8];  // 16,384 B
            uint4 smB[2][N_TILE][8];  // 32,768 B
        } p;
        __nv_bfloat16 smC_bf[M_TILE][N_TILE]; // 16,384 B
        float         smC_f32[M_TILE][N_TILE]; // 32,768 B (1-pass FP32!)
    } sm;
    __shared__ __align__(16) uint32_t smSFA[2][M_TILE]; // 512 B
    __shared__ __align__(16) uint32_t smSFB[2][N_BLKS]; //  32 B

    float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

    const int a_r0 = tid >> 3, a_c0 = tid & 7, a_sw0 = a_c0 ^ (a_r0 & 7);
    const int a_r1 = (tid + 256) >> 3, a_c1 = (tid + 256) & 7, a_sw1 = a_c1 ^ (a_r1 & 7);
    const int gm_a0 = m_cta + a_r0, gm_a1 = m_cta + a_r1;

    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

    auto load_u32_scale = [](const uint8_t* p) -> uint32_t {
        if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            return __ldg(reinterpret_cast<const uint32_t*>(p));
        }
        return static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)))
             | (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + 2))) << 16);
    };

    auto issue_step = [&](int st, int ks_step) {
        const int kb0 = ks_step * 4;
        const int k_off = ks_step * K_STEP;
        // A: 64 x 8 uint4 = 512 -> 2 cp.async/thread
        if (gm_a0 < M) {
            dev_cp_async_16b_pol(&sm.p.smA[st][a_r0][a_sw0],
                A_fp8 + static_cast<size_t>(gm_a0) * a_row_stride + g_a_col_off + k_off + a_c0 * 16, el);
        } else {
            sm.p.smA[st][a_r0][a_sw0] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gm_a1 < M) {
            dev_cp_async_16b_pol(&sm.p.smA[st][a_r1][a_sw1],
                A_fp8 + static_cast<size_t>(gm_a1) * a_row_stride + g_a_col_off + k_off + a_c1 * 16, el);
        } else {
            sm.p.smA[st][a_r1][a_sw1] = make_uint4(0u, 0u, 0u, 0u);
        }
        // B: 128 x 8 uint4 = 1024 -> 4 cp.async/thread
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int u = it * 256 + tid;
            const int r = u >> 3, c = u & 7, sw = c ^ (r & 7);
            const int gn = n_cta + r;
            if (gn < N) {
                dev_cp_async_16b_pol(&sm.p.smB[st][r][sw],
                    W_fp8 + static_cast<size_t>(g_w_row_off + gn) * w_cols_stride + w_col_off + k_off + c * 16, el);
            } else {
                sm.p.smB[st][r][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        dev_cp_async_commit();
        if (tid < M_TILE) {
            const int gm = m_cta + tid;
            smSFA[st][tid] = (gm < M)
                ? load_u32_scale(A_scale + static_cast<size_t>(gm) * a_k_blocks + g_a_kb_off + kb0)
                : 0x7F7F7F7Fu;
        }
        if (tid >= 128 && tid < 128 + N_BLKS) {
            const int b_idx = tid - 128;
            const int gn = n_cta + b_idx * 32;
            smSFB[st][b_idx] = (gn < N)
                ? load_u32_scale(W_scale + static_cast<size_t>((g_w_row_off + gn) >> 5) * w_k_blocks + w_kb_off + kb0)
                : 0x7F7F7F7Fu;
        }
    };

    auto compute_step = [&](auto stage_tag) {
        constexpr int st = decltype(stage_tag)::value;
        uint32_t sfa_pk[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm + mi * 16 + g;
            sfa_pk[mi] = smSFA[st][(t & 1) ? (r0 + 8) : r0];
        }
        const uint32_t sfb_pk = smSFB[st][nw];

        #pragma unroll
        for (int kb_in = 0; kb_in < 4; ++kb_in) {
            const uint32_t sfb_v = (sfb_pk >> (kb_in * 8)) & 0xFFu;
            uint32_t a0[2], a1[2], a2[2], a3[2], sfa_v[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = wm + mi * 16 + a_lane_r;
                const int ac = kb_in * 2 + a_lane_c;
                dev_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm.p.smA[st][ar][ac ^ (ar & 7)]);
                sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
            }
            uint32_t b0_0, b1_0, b0_1, b1_1;
            {
                const int br = wn + b_lane_r;
                const int bc = kb_in * 2 + b_lane_c;
                dev_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.smB[st][br][bc ^ (br & 7)]);
            }
            uint32_t nb0_0, nb1_0, nb0_1, nb1_1;
            {
                const int br = wn + 16 + b_lane_r;
                const int bc = kb_in * 2 + b_lane_c;
                dev_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.p.smB[st][br][bc ^ (br & 7)]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                dev_mma_m16n8k32_e4m3_e4m3(d0[mi][0], d1[mi][0], d2[mi][0], d3[mi][0], a0[mi], a1[mi], a2[mi], a3[mi], b0_0, b1_0, sfa_v[mi], sfb_v);
                dev_mma_m16n8k32_e4m3_e4m3(d0[mi][1], d1[mi][1], d2[mi][1], d3[mi][1], a0[mi], a1[mi], a2[mi], a3[mi], b0_1, b1_1, sfa_v[mi], sfb_v);
                dev_mma_m16n8k32_e4m3_e4m3(d0[mi][2], d1[mi][2], d2[mi][2], d3[mi][2], a0[mi], a1[mi], a2[mi], a3[mi], nb0_0, nb1_0, sfa_v[mi], sfb_v);
                dev_mma_m16n8k32_e4m3_e4m3(d0[mi][3], d1[mi][3], d2[mi][3], d3[mi][3], a0[mi], a1[mi], a2[mi], a3[mi], nb0_1, nb1_1, sfa_v[mi], sfb_v);
            }
        }
    };

    if (k_steps > 0) {
        issue_step(0, 0);
        dev_cp_async_wait0();
        __syncthreads();
    }
    for (int ks = 0; ks < k_steps; ks += 2) {
        if (ks + 1 < k_steps) issue_step(1, ks + 1);
        compute_step(std::integral_constant<int, 0>{});
        if (ks + 1 < k_steps) {
            dev_cp_async_wait0();
            __syncthreads();
            if (ks + 2 < k_steps) issue_step(0, ks + 2);
            compute_step(std::integral_constant<int, 1>{});
            if (ks + 2 < k_steps) {
                dev_cp_async_wait0();
                __syncthreads();
            }
        }
    }
    if (K & 64) {
        // Clean K=64 tail step (e.g. shared_w2 K=576 = 4*128 + 64!)
        __syncthreads();
        const int kb0 = k_steps * 4;
        const int k_off = k_steps * K_STEP;
        {
            const int r = tid >> 2, c = tid & 3, sw = c ^ (r & 7), gm = m_cta + r;
            if (gm < M) {
                dev_cp_async_16b_pol(&sm.p.smA[0][r][sw],
                    A_fp8 + static_cast<size_t>(gm) * a_row_stride + g_a_col_off + k_off + c * 16, el);
            } else {
                sm.p.smA[0][r][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = it * 256 + tid;
            const int r = u >> 2, c = u & 3, sw = c ^ (r & 7), gn = n_cta + r;
            if (gn < N) {
                dev_cp_async_16b_pol(&sm.p.smB[0][r][sw],
                    W_fp8 + static_cast<size_t>(g_w_row_off + gn) * w_cols_stride + w_col_off + k_off + c * 16, el);
            } else {
                sm.p.smB[0][r][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        dev_cp_async_commit();
        if (tid < M_TILE) {
            const int gm = m_cta + tid;
            if (gm < M) {
                const uint8_t* p = A_scale + static_cast<size_t>(gm) * a_k_blocks + g_a_kb_off + kb0;
                smSFA[0][tid] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p))) | 0x7F7F0000u;
            } else {
                smSFA[0][tid] = 0x7F7F7F7Fu;
            }
        }
        if (tid >= 128 && tid < 128 + N_BLKS) {
            const int b_idx = tid - 128;
            const int gn = n_cta + b_idx * 32;
            if (gn < N) {
                const uint8_t* p = W_scale + static_cast<size_t>((g_w_row_off + gn) >> 5) * w_k_blocks + w_kb_off + kb0;
                smSFB[0][b_idx] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p))) | 0x7F7F0000u;
            } else {
                smSFB[0][b_idx] = 0x7F7F7F7Fu;
            }
        }
        dev_cp_async_wait0();
        __syncthreads();
        uint32_t sfa_pk[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm + mi * 16 + g;
            sfa_pk[mi] = smSFA[0][(t & 1) ? (r0 + 8) : r0];
        }
        const uint32_t sfb_pk = smSFB[0][nw];
        #pragma unroll
        for (int kb_in = 0; kb_in < 2; ++kb_in) {
            const uint32_t sfb_v = (sfb_pk >> (kb_in * 8)) & 0xFFu;
            uint32_t a0[2], a1[2], a2[2], a3[2], sfa_v[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = wm + mi * 16 + a_lane_r;
                const int ac = kb_in * 2 + a_lane_c;
                dev_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm.p.smA[0][ar][ac ^ (ar & 7)]);
                sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
            }
            uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
            dev_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.smB[0][wn + b_lane_r][(kb_in * 2 + b_lane_c) ^ ((wn + b_lane_r) & 7)]);
            dev_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.p.smB[0][wn + 16 + b_lane_r][(kb_in * 2 + b_lane_c) ^ ((wn + 16 + b_lane_r) & 7)]);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                dev_mma_m16n8k32_e4m3_e4m3(d0[mi][0], d1[mi][0], d2[mi][0], d3[mi][0], a0[mi], a1[mi], a2[mi], a3[mi], b0_0, b1_0, sfa_v[mi], sfb_v);
                dev_mma_m16n8k32_e4m3_e4m3(d0[mi][1], d1[mi][1], d2[mi][1], d3[mi][1], a0[mi], a1[mi], a2[mi], a3[mi], b0_1, b1_1, sfa_v[mi], sfb_v);
                dev_mma_m16n8k32_e4m3_e4m3(d0[mi][2], d1[mi][2], d2[mi][2], d3[mi][2], a0[mi], a1[mi], a2[mi], a3[mi], nb0_0, nb1_0, sfa_v[mi], sfb_v);
                dev_mma_m16n8k32_e4m3_e4m3(d0[mi][3], d1[mi][3], d2[mi][3], d3[mi][3], a0[mi], a1[mi], a2[mi], a3[mi], nb0_1, nb1_1, sfa_v[mi], sfb_v);
            }
        }
    }
    __syncthreads();

    if constexpr (OUT_BF16) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int lr0 = wm + mi * 16 + g;
            const int lr1 = lr0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int lc0 = wn + ni * 8 + t * 2;
                *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr0][lc0]) = __floats2bfloat162_rn(d0[mi][ni], d1[mi][ni]);
                *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr1][lc0]) = __floats2bfloat162_rn(d2[mi][ni], d3[mi][ni]);
            }
        }
        __syncthreads();
        if constexpr (FUSE_QUANT) {
            const int c_k_blocks = c_row_stride >> 5;
            const int g_c_kb_off = g_c_col_off >> 5;
            const int q_sub = tid & 7;
            const int q_unit = tid >> 3; // 0..31 (4 block-32s/row -> 8 rows/iter x 8 iters = 64 rows!)
            #pragma unroll
            for (int it = 0; it < (M_TILE * N_BLKS) / 32; ++it) {
                const int u = it * 32 + q_unit;
                const int r = u >> 2;
                const int nb = u & 3;
                const int gm = m_cta + r;
                const int gn_blk = n_cta + nb * 32;
                if (gm < M && gn_blk < N) {
                    const uint2 v2 = *reinterpret_cast<const uint2*>(&sm.smC_bf[r][nb * 32 + q_sub * 4]);
                    const unsigned qmask = 0xFFu << (tid & 24);
#if DS41_HAS_PTX92_DEQUANT
                    const __nv_bfloat162 amax_b2 = __hmax2(
                        __habs2(ds41::prim::u32_to_bf16x2(v2.x)),
                        __habs2(ds41::prim::u32_to_bf16x2(v2.y)));
                    const float2 af = __bfloat1622float2(amax_b2);
                    float amax = fmaxf(af.x, af.y);
                    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
                    const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
                    const uint32_t inv_bf2 = ds41::prim::ue8m0_to_inv_bf16x2_u32(s);
                    const uint32_t pk4 = ds41::prim::bf16x4_scale_to_fp8_e4m3x4_clamped(v2.x, v2.y, inv_bf2);
                    ds41::prim::st_global_u32(
                        C_fp8_out + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn_blk + q_sub * 4,
                        pk4);
#else
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v2.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v2.y));
                    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
                    const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
                    const float inv_s = dev_ue8m0_to_inv_float(s);
                    const uint32_t q0 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.x * inv_s)));
                    const uint32_t q1 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.y * inv_s)));
                    const uint32_t q2 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.x * inv_s)));
                    const uint32_t q3 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.y * inv_s)));
                    *reinterpret_cast<uint32_t*>(
                        C_fp8_out + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn_blk + q_sub * 4) =
                        q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
#endif
                    if (q_sub == 0) {
                        C_sc_out[static_cast<size_t>(gm) * c_k_blocks + g_c_kb_off + (gn_blk >> 5)] = s;
                    }
                }
            }
        } else {
            const uint4* smC4 = reinterpret_cast<const uint4*>(&sm.smC_bf[0][0]);
            #pragma unroll
            for (int u = tid; u < M_TILE * 16; u += 256) {
                const int r = u >> 4, c8 = u & 15;
                const int gm = m_cta + r, gn = n_cta + c8 * 8;
                if (gm < M && gn + 7 < N) {
                    dev_st_u4_pol(reinterpret_cast<uint4*>(
                        static_cast<__nv_bfloat16*>(C_out) + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn),
                        smC4[u], ef);
                } else if (gm < M && gn < N) {
                    __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(C_out) + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn;
                    for (int k = 0; k < 8 && gn + k < N; ++k) dst[k] = sm.smC_bf[r][c8 * 8 + k];
                }
            }
        }
    } else {
        // Single-pass FP32 epilogue with XOR-swizzled float2 STS.64 (zero bank conflicts!)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int lr0 = wm + mi * 16 + g;
            const int lr1 = lr0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int lc = wn + ni * 8 + t * 2;
                const int c4 = lc >> 2, sub = lc & 3;
                *reinterpret_cast<float2*>(&sm.smC_f32[lr0][(c4 ^ (lr0 & 7)) * 4 + sub]) = make_float2(d0[mi][ni], d1[mi][ni]);
                *reinterpret_cast<float2*>(&sm.smC_f32[lr1][(c4 ^ (lr1 & 7)) * 4 + sub]) = make_float2(d2[mi][ni], d3[mi][ni]);
            }
        }
        __syncthreads();
        const uint64_t c_pol = c_evict_last ? el : ef;
        const float4* smF4 = reinterpret_cast<const float4*>(&sm.smC_f32[0][0]);
        #pragma unroll
        for (int u = tid; u < M_TILE * 32; u += 256) {
            const int r = u >> 5, c4 = u & 31;
            const int gm = m_cta + r, gn = n_cta + c4 * 4;
            const float4 v = smF4[r * 32 + (c4 ^ (r & 7))];
            if (gm < M && gn + 3 < N) {
                dev_st_f4_cg_pol(reinterpret_cast<float4*>(
                    static_cast<float*>(C_out) + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn),
                    v, c_pol);
            } else if (gm < M && gn < N) {
                float* dst = static_cast<float*>(C_out) + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn;
                const float arr[4] = {v.x, v.y, v.z, v.w};
                for (int k = 0; k < 4 && gn + k < N; ++k) dst[k] = arr[k];
            }
        }
    }
}

// ============================================================================
// 3. Fused Shared W1+W3+SwiGLU+MXFP8 Quant: 64x64x128 2-Stage 1-Sync 2-CTA/SM
//    - SMEM = 49,696 B <= 50,176 B -> GUARANTEED 2 CTAs/SM!
//    - 4x fewer barriers (40 vs 160), full 128B cache lines, 0-ULP exact!
// ============================================================================
__global__ __launch_bounds__(256, 2) void rt_prefill_shared_w1w3_64x64_k128_kernel(
    const uint8_t* __restrict__ A_fp8,      // [M, K]
    const uint8_t* __restrict__ A_scale,    // [M, K/32]
    const uint8_t* __restrict__ W1_fp8,     // [N, K]
    const uint8_t* __restrict__ W1_scale,   // [N/32, K/32]
    const uint8_t* __restrict__ W3_fp8,     // [N, K]
    const uint8_t* __restrict__ W3_scale,   // [N/32, K/32]
    uint8_t* __restrict__ out_fp8,          // [M, N]
    uint8_t* __restrict__ out_scale,        // [M, N/32]
    int M, int N, int K
) {
    constexpr int M_TILE = 64;
    constexpr int N_TILE = 64;
    constexpr int K_STEP = 128;
    constexpr int N_BLKS = 2;

    const int grid_n = static_cast<int>(gridDim.x);
    const int grid_m = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    constexpr int GROUP_M = 8;
    const int group_size = GROUP_M * grid_n;
    const int grp = lin / group_size;
    const int first_m = grp * GROUP_M;
    const int cur_gm = min(GROUP_M, grid_m - first_m);
    const int rem = lin - grp * group_size;
    const int m_cta = (first_m + (rem % cur_gm)) * M_TILE;
    const int n_cta = (rem / cur_gm) * N_TILE;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    // 4 M-warps x 2 N-warps -> each warp owns 16x32 (M_SUB=1, N_SUB=4 -> 32 acc floats total!)
    const int wm = (warp_id >> 1) * 16; // 0, 16, 32, 48
    const int nw = warp_id & 1;         // 0, 1
    const int wn = nw * 32;

    const int k_blocks = K >> 5;
    const int k_steps = K >> 7;
    const int n_blocks = N >> 5;
    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) union {
        struct {
            uint4 smA[2][M_TILE][8];  // 16,384 B
            uint4 smB1[2][N_TILE][8]; // 16,384 B
            uint4 smB3[2][N_TILE][8]; // 16,384 B
        } p;
        uint8_t smOut[M_TILE][N_TILE]; // 4,096 B
    } sm;
    __shared__ __align__(16) uint32_t smSFA[2][M_TILE];  // 512 B
    __shared__ __align__(16) uint32_t smSFB1[2][N_BLKS]; //  16 B
    __shared__ __align__(16) uint32_t smSFB3[2][N_BLKS]; //  16 B

    float g0[4] = {}, g1[4] = {}, g2[4] = {}, g3[4] = {};
    float u0[4] = {}, u1[4] = {}, u2[4] = {}, u3[4] = {};

    const int r0 = tid >> 3, c0 = tid & 7, sw0 = c0 ^ (r0 & 7);
    const int r1 = (tid + 256) >> 3, c1 = (tid + 256) & 7, sw1 = c1 ^ (r1 & 7);
    const int gm0 = m_cta + r0, gm1 = m_cta + r1;
    const int gn0 = n_cta + r0, gn1 = n_cta + r1;

    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

    auto issue_step = [&](int st, int ks_step) {
        const int kb0 = ks_step * 4;
        const int k_off = ks_step * K_STEP;
        if (gm0 < M) dev_cp_async_16b_pol(&sm.p.smA[st][r0][sw0], A_fp8 + static_cast<size_t>(gm0) * K + k_off + c0 * 16, el);
        else         sm.p.smA[st][r0][sw0] = make_uint4(0u, 0u, 0u, 0u);
        if (gm1 < M) dev_cp_async_16b_pol(&sm.p.smA[st][r1][sw1], A_fp8 + static_cast<size_t>(gm1) * K + k_off + c1 * 16, el);
        else         sm.p.smA[st][r1][sw1] = make_uint4(0u, 0u, 0u, 0u);

        if (gn0 < N) {
            dev_cp_async_16b_pol(&sm.p.smB1[st][r0][sw0], W1_fp8 + static_cast<size_t>(gn0) * K + k_off + c0 * 16, el);
            dev_cp_async_16b_pol(&sm.p.smB3[st][r0][sw0], W3_fp8 + static_cast<size_t>(gn0) * K + k_off + c0 * 16, el);
        } else {
            sm.p.smB1[st][r0][sw0] = make_uint4(0u, 0u, 0u, 0u);
            sm.p.smB3[st][r0][sw0] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn1 < N) {
            dev_cp_async_16b_pol(&sm.p.smB1[st][r1][sw1], W1_fp8 + static_cast<size_t>(gn1) * K + k_off + c1 * 16, el);
            dev_cp_async_16b_pol(&sm.p.smB3[st][r1][sw1], W3_fp8 + static_cast<size_t>(gn1) * K + k_off + c1 * 16, el);
        } else {
            sm.p.smB1[st][r1][sw1] = make_uint4(0u, 0u, 0u, 0u);
            sm.p.smB3[st][r1][sw1] = make_uint4(0u, 0u, 0u, 0u);
        }
        dev_cp_async_commit();
        if (tid < M_TILE) {
            const int gm = m_cta + tid;
            smSFA[st][tid] = (gm < M)
                ? __ldg(reinterpret_cast<const uint32_t*>(A_scale + static_cast<size_t>(gm) * k_blocks + kb0))
                : 0x7F7F7F7Fu;
        }
        if (tid >= 128 && tid < 128 + N_BLKS) {
            const int b_idx = tid - 128;
            const int nb = (n_cta >> 5) + b_idx;
            if (nb < n_blocks) {
                smSFB1[st][b_idx] = __ldg(reinterpret_cast<const uint32_t*>(W1_scale + static_cast<size_t>(nb) * k_blocks + kb0));
                smSFB3[st][b_idx] = __ldg(reinterpret_cast<const uint32_t*>(W3_scale + static_cast<size_t>(nb) * k_blocks + kb0));
            } else {
                smSFB1[st][b_idx] = 0x7F7F7F7Fu;
                smSFB3[st][b_idx] = 0x7F7F7F7Fu;
            }
        }
    };

    auto compute_step = [&](auto stage_tag) {
        constexpr int st = decltype(stage_tag)::value;
        const int r_sfa = wm + g + ((t & 1) ? 8 : 0);
        const uint32_t sfa_pk = smSFA[st][r_sfa];
        const uint32_t sfb1_pk = smSFB1[st][nw];
        const uint32_t sfb3_pk = smSFB3[st][nw];

        #pragma unroll
        for (int kb_in = 0; kb_in < 4; ++kb_in) {
            const uint32_t sfa_v = (sfa_pk >> (kb_in * 8)) & 0xFFu;
            const uint32_t sfb1 = (sfb1_pk >> (kb_in * 8)) & 0xFFu;
            const uint32_t sfb3 = (sfb3_pk >> (kb_in * 8)) & 0xFFu;
            uint32_t a0, a1, a2, a3;
            {
                const int ar = wm + a_lane_r;
                const int ac = kb_in * 2 + a_lane_c;
                dev_ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[st][ar][ac ^ (ar & 7)]);
            }
            #pragma unroll
            for (int ni2 = 0; ni2 < 2; ++ni2) {
                const int br = wn + ni2 * 16 + b_lane_r;
                const int bc = kb_in * 2 + b_lane_c;
                uint32_t b1_0, b1_1, b1_2, b1_3;
                uint32_t b3_0, b3_1, b3_2, b3_3;
                dev_ldmatrix_x4(b1_0, b1_1, b1_2, b1_3, &sm.p.smB1[st][br][bc ^ (br & 7)]);
                dev_ldmatrix_x4(b3_0, b3_1, b3_2, b3_3, &sm.p.smB3[st][br][bc ^ (br & 7)]);
                dev_mma_m16n8k32_e4m3_e4m3(g0[ni2*2+0], g1[ni2*2+0], g2[ni2*2+0], g3[ni2*2+0], a0, a1, a2, a3, b1_0, b1_1, sfa_v, sfb1);
                dev_mma_m16n8k32_e4m3_e4m3(g0[ni2*2+1], g1[ni2*2+1], g2[ni2*2+1], g3[ni2*2+1], a0, a1, a2, a3, b1_2, b1_3, sfa_v, sfb1);
                dev_mma_m16n8k32_e4m3_e4m3(u0[ni2*2+0], u1[ni2*2+0], u2[ni2*2+0], u3[ni2*2+0], a0, a1, a2, a3, b3_0, b3_1, sfa_v, sfb3);
                dev_mma_m16n8k32_e4m3_e4m3(u0[ni2*2+1], u1[ni2*2+1], u2[ni2*2+1], u3[ni2*2+1], a0, a1, a2, a3, b3_2, b3_3, sfa_v, sfb3);
            }
        }
    };

    if (k_steps > 0) {
        issue_step(0, 0);
        dev_cp_async_wait0();
        __syncthreads();
    }
    for (int ks = 0; ks < k_steps; ks += 2) {
        if (ks + 1 < k_steps) issue_step(1, ks + 1);
        compute_step(std::integral_constant<int, 0>{});
        if (ks + 1 < k_steps) {
            dev_cp_async_wait0();
            __syncthreads();
            if (ks + 2 < k_steps) issue_step(0, ks + 2);
            compute_step(std::integral_constant<int, 1>{});
            if (ks + 2 < k_steps) {
                dev_cp_async_wait0();
                __syncthreads();
            }
        }
    }
    __syncthreads();

    auto swiglu_bf16 = [](float ga, float ua) -> float {
        float g_bf = __bfloat162float(__float2bfloat16_rn(ga));
        float u_bf = __bfloat162float(__float2bfloat16_rn(ua));
        float g_c = fminf(g_bf, kSwiGluLimit);
        float u_c = fmaxf(-kSwiGluLimit, fminf(u_bf, kSwiGluLimit));
        float silu_g = g_c / (1.0f + expf(-g_c));
        return __bfloat162float(__float2bfloat16_rn(__fmul_rn(silu_g, u_c)));
    };
    auto emit_row = [&](int lr, bool hi) {
        const int gm = m_cta + lr;
        float h[8];
        float amax = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            h[ni * 2 + 0] = swiglu_bf16(hi ? g2[ni] : g0[ni], hi ? u2[ni] : u0[ni]);
            h[ni * 2 + 1] = swiglu_bf16(hi ? g3[ni] : g1[ni], hi ? u3[ni] : u1[ni]);
            amax = fmaxf(amax, fmaxf(fabsf(h[ni * 2 + 0]), fabsf(h[ni * 2 + 1])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        const uint8_t s_u8 = dev_ue8m0_from_amax_fp8(amax);
        const float inv_s = dev_ue8m0_to_inv_float(s_u8);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#if DS41_HAS_PTX92_DEQUANT
            const uint16_t pk = ds41::prim::float2_to_fp8_e4m3x2_clamped(
                h[ni * 2 + 0] * inv_s, h[ni * 2 + 1] * inv_s);
#else
            const uint16_t pk = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, h[ni * 2 + 0] * inv_s))))
                              | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, h[ni * 2 + 1] * inv_s)))) << 8);
#endif
            std::memcpy(&sm.smOut[lr][wn + ni * 8 + t * 2], &pk, sizeof(pk));
        }
        if (t == 0 && gm < M) {
            out_scale[static_cast<size_t>(gm) * n_blocks + ((n_cta + wn) >> 5)] = s_u8;
        }
    };
    emit_row(wm + g, false);
    emit_row(wm + g + 8, true);
    __syncthreads();

    const uint4* smO4 = reinterpret_cast<const uint4*>(&sm.smOut[0][0]);
    const int r = tid >> 2, c16 = tid & 3, gm = m_cta + r;
    if (gm < M) {
        dev_st_u4_pol(reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(gm) * N + n_cta) + c16, smO4[tid], ef);
    }
}

// ============================================================================
// 4. Optimized MoE Routed W1+W3 (A4 — Pass 12):
//    - 2 M-warps x 6 N-warps (M_SUB=4/2, N_SUB=2): 2x fewer FP4 B expands +
//      unbranched full-tile fast path + empty-mi skip on small tail tiles!
//    - 2-stage K_STEP=128 pipeline (64B DRAM sector coalescing, 40 barriers)
//    - PTX scale_vec::1X byte_id=0..3 direct MMA scale selection (zero LDS.U8!)
//    - Overlapped cp.async + x_scale/hybrid scale loading BEFORE compute!
//    - Consistent L2 evict_first on last-M-tile weights, evict_last on reused!
// ============================================================================
template <int BYTE_ID>
__device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e2m1_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa_pk, uint32_t sfb_pk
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
          "r"(sfa_pk), "h"((uint16_t)BYTE_ID), "h"((uint16_t)0),
          "r"(sfb_pk), "h"((uint16_t)BYTE_ID), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa_pk; (void)sfb_pk;
#endif
}

template <int M_TILE>
__global__ __maxnreg__(144) void rt_prefill_moe_w1w3_a4_opt_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ tile_ei,
    const int32_t* __restrict__ tile_moff,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int K, int N
) {
    constexpr int N_TILE = 96;
    constexpr int K_STEP = 128;
    constexpr int M_WARPS = 2;
    constexpr int N_WARPS = 6;
    constexpr int M_SUB = M_TILE / (M_WARPS * 16); // 4 for MT=128, 2 for MT=64
    constexpr int N_SUB = 2;                       // 16 cols/warp -> 2x fewer B expands!
    static_assert(M_TILE == 64 || M_TILE == 128);

    const int nt = static_cast<int>(blockIdx.x);
    const int wt = static_cast<int>(blockIdx.y);
    if (wt >= *d_num_tiles) return;
    const int ei = tile_ei[wt];
    const int m_off = tile_moff[wt];
    const int p0 = expert_offs[ei];
    const int m_cnt = expert_offs[ei + 1] - p0;
    if (m_off >= m_cnt) return;
    const int m_valid = min(M_TILE, m_cnt - m_off);

    const int e = active_exp[ei];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id / N_WARPS;      // 0..1
    const int nw = warp_id - mw * N_WARPS; // 0..5
    const int wm = mw * (M_SUB * 16);
    const int wn = nw * 16;

    const int k_blks = K >> 5;
    const int k_steps = K / K_STEP;
    const int n_tiles = N / N_TILE;
    const int n_blks = N >> 5;
    const int col_base = nt * N_TILE;

    const uint8_t* w1_e = w1_ptrs[e];
    const uint8_t* s1_e = s1_ptrs[e];
    const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
    const uint8_t* w3_e = w3_ptrs[e];
    const uint8_t* s3_e = s3_ptrs[e];
    const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();
    const uint64_t x_pol = (nt < n_tiles - 1) ? el : ef;

    extern __shared__ uint8_t dyn_a4_opt[];
    uint4* smA_base  = reinterpret_cast<uint4*>(dyn_a4_opt);
    uint4* smB1_base = smA_base + 2 * M_TILE * 8;
    uint4* smB3_base = smB1_base + 2 * N_TILE * 4;
    uint8_t* smOut   = dyn_a4_opt;
    float* smAmax    = reinterpret_cast<float*>(dyn_a4_opt + M_TILE * N_TILE);
    __shared__ __align__(16) uint32_t smSFA[2][M_TILE];
    __shared__ __align__(16) uint32_t smSFB1[2][N_TILE];
    __shared__ __align__(16) uint32_t smSFB3[2][N_TILE];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];

    const int ln_load = tid >> 2;
    const int kb_load = tid & 3;
    const int sw_b_load = kb_load ^ ((ln_load >> 1) & 3);
    const uint4* w1_row_base = reinterpret_cast<const uint4*>(
        w1_e + static_cast<size_t>(col_base + ln_load) * (K >> 1));
    const uint4* w3_row_base = reinterpret_cast<const uint4*>(
        w3_e + static_cast<size_t>(col_base + ln_load) * (K >> 1));

    const bool has_more_m = (m_off + M_TILE < m_cnt);
    const int m_sub_act = min(M_SUB, max(0, (m_valid - wm + 15) >> 4));
    const bool warp_active = (m_sub_act > 0);
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;

    if (tid < M_TILE) {
        const bool v = (tid < m_valid);
        sm_rids[tid] = v ? expert_rows[p0 + m_off + tid] : -1;
        sm_rw[tid]   = v ? __ldg(pair_rw + p0 + m_off + tid) : 0.0f;
    }
    const int r_end = min(M_TILE, (m_valid + 15) & ~15);
    for (int u = tid + m_valid * 8; u < r_end * 8; u += 384) {
        const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
        smA_base[mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
        smA_base[M_TILE * 8 + mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
    }

    // Disjoint scale preload: tid 0..95 -> s1, tid 96..191 -> s3!
    const uint8_t* sp_row = nullptr;
    uint8_t mode_row = 0u, base_row = 0u;
    uint32_t hyb_w[5] = {0u, 0u, 0u, 0u, 0u};
    const bool preload_m1 = (K == 5120);
    if (tid < 2 * N_TILE) {
        const bool is3 = (tid >= N_TILE);
        const int sc_row = col_base + (is3 ? (tid - N_TILE) : tid);
        const uint8_t* s_e = is3 ? s3_e : s1_e;
        const uint32_t* o_e = is3 ? o3_e : o1_e;
        if (o_e == nullptr) {
            sp_row = s_e + static_cast<size_t>(sc_row) * k_blks;
            mode_row = 255u;
        } else {
            sp_row = s_e + __ldg(o_e + sc_row);
            mode_row = __ldg(sp_row);
            if (mode_row == 1u) {
                base_row = __ldg(sp_row + 1);
                if (preload_m1) {
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) {
                        const uint8_t* p = sp_row + 2 + w * 4;
                        hyb_w[w] = static_cast<uint32_t>(__ldg(p + 0))
                                 | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                                 | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
                                 | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
                    }
                }
            } else if (mode_row == 2u) {
                base_row = __ldg(sp_row + 1);
            }
        }
    }
    __syncthreads();

    auto read_4sc_fallback = [&](const uint8_t* sp, uint8_t mode, uint8_t base, int kb0) -> uint32_t {
        if (mode == 255u) {
            const uint8_t* p = sp + kb0;
            if (kb0 + 4 <= k_blks && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
                return __ldg(reinterpret_cast<const uint32_t*>(p));
            }
            uint32_t s0 = (kb0 + 0 < k_blks) ? __ldg(p + 0) : 127u;
            uint32_t s1 = (kb0 + 1 < k_blks) ? __ldg(p + 1) : 127u;
            uint32_t s2 = (kb0 + 2 < k_blks) ? __ldg(p + 2) : 127u;
            uint32_t s3 = (kb0 + 3 < k_blks) ? __ldg(p + 3) : 127u;
            return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        if (mode == 1u) {
            const uint32_t b = base;
            const uint32_t bits = (__ldg(sp + 2 + (kb0 >> 3)) >> (kb0 & 7)) & 0x0Fu;
            uint32_t s0 = (kb0 + 0 < k_blks) ? (b + ((bits >> 0) & 1u)) : 127u;
            uint32_t s1 = (kb0 + 1 < k_blks) ? (b + ((bits >> 1) & 1u)) : 127u;
            uint32_t s2 = (kb0 + 2 < k_blks) ? (b + ((bits >> 2) & 1u)) : 127u;
            uint32_t s3 = (kb0 + 3 < k_blks) ? (b + ((bits >> 3) & 1u)) : 127u;
            return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        if (mode == 2u) {
            const uint32_t b = base;
            const uint32_t byte = __ldg(sp + 2 + (kb0 >> 2));
            uint32_t s0 = (kb0 + 0 < k_blks) ? (b + ((byte >> 0) & 3u)) : 127u;
            uint32_t s1 = (kb0 + 1 < k_blks) ? (b + ((byte >> 2) & 3u)) : 127u;
            uint32_t s2 = (kb0 + 2 < k_blks) ? (b + ((byte >> 4) & 3u)) : 127u;
            uint32_t s3 = (kb0 + 3 < k_blks) ? (b + ((byte >> 6) & 3u)) : 127u;
            return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        const uint8_t* p = sp + 1 + kb0;
        uint32_t s0 = (kb0 + 0 < k_blks) ? __ldg(p + 0) : 127u;
        uint32_t s1 = (kb0 + 1 < k_blks) ? __ldg(p + 1) : 127u;
        uint32_t s2 = (kb0 + 2 < k_blks) ? __ldg(p + 2) : 127u;
        uint32_t s3 = (kb0 + 3 < k_blks) ? __ldg(p + 3) : 127u;
        return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    };

    const int a_lim = m_valid * 8;
    constexpr int A_ITERS = (M_TILE * 8 + 383) / 384; // 3 for MT=128, 2 for MT=64
    int32_t h_rid[A_ITERS];
    #pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
        const int u = tid + i * 384;
        h_rid[i] = (u < a_lim) ? sm_rids[u >> 3] : -1;
    }
    const uint8_t* x_sc_row_ptr = nullptr;
    if (tid >= 256 && tid < 256 + M_TILE) {
        const int rid = sm_rids[tid - 256];
        if (rid >= 0) x_sc_row_ptr = x_scale + static_cast<size_t>(rid) * k_blks;
    }

    auto issue_cp_and_sc = [&](int stage, int ks_step) {
        const int kb0 = ks_step * 4;
        uint4* smA_st = smA_base + stage * (M_TILE * 8);
        #pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            const int u = tid + i * 384;
            if (u < a_lim) {
                const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
                const uint4* src = reinterpret_cast<const uint4*>(
                    x_fp8 + static_cast<size_t>(h_rid[i]) * K + kb0 * 32);
                dev_cp_async_16b_pol(&smA_st[mr * 8 + sw], src + c16, x_pol);
            }
        }
        uint4* smB1_st = smB1_base + stage * (N_TILE * 4);
        uint4* smB3_st = smB3_base + stage * (N_TILE * 4);
        if (has_more_m) {
            dev_cp_async_16b_pol(&smB1_st[ln_load * 4 + sw_b_load], w1_row_base + kb0 + kb_load, el);
            dev_cp_async_16b_pol(&smB3_st[ln_load * 4 + sw_b_load], w3_row_base + kb0 + kb_load, el);
        } else {
            dev_cp_async_16b_pol(&smB1_st[ln_load * 4 + sw_b_load], w1_row_base + kb0 + kb_load, ef);
            dev_cp_async_16b_pol(&smB3_st[ln_load * 4 + sw_b_load], w3_row_base + kb0 + kb_load, ef);
        }
        dev_cp_async_commit();

        if (tid < 2 * N_TILE) {
            uint32_t pk;
            if (mode_row == 1u && preload_m1) {
                const uint32_t w_idx = static_cast<uint32_t>(ks_step) >> 3;
                const uint32_t shift = (static_cast<uint32_t>(ks_step) & 7u) * 4u;
                const uint32_t wv = (w_idx == 0u) ? hyb_w[0]
                                  : ((w_idx == 1u) ? hyb_w[1]
                                  : ((w_idx == 2u) ? hyb_w[2]
                                  : ((w_idx == 3u) ? hyb_w[3] : hyb_w[4])));
                const uint32_t bits = (wv >> shift) & 0x0Fu;
                const uint32_t b = base_row;
                pk = (b + ((bits >> 0) & 1u))
                   | ((b + ((bits >> 1) & 1u)) << 8)
                   | ((b + ((bits >> 2) & 1u)) << 16)
                   | ((b + ((bits >> 3) & 1u)) << 24);
            } else {
                pk = read_4sc_fallback(sp_row, mode_row, base_row, kb0);
            }
            if (tid < N_TILE) smSFB1[stage][tid] = pk;
            else              smSFB3[stage][tid - N_TILE] = pk;
        } else if (tid >= 256 && tid < 256 + M_TILE) {
            const int r = tid - 256;
            smSFA[stage][r] = (x_sc_row_ptr != nullptr)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_sc_row_ptr + kb0))
                : 0x7F7F7F7Fu;
        }
    };

    float g0[M_SUB][N_SUB], g1[M_SUB][N_SUB], g2[M_SUB][N_SUB], g3[M_SUB][N_SUB];
    float u0[M_SUB][N_SUB], u1[M_SUB][N_SUB], u2[M_SUB][N_SUB], u3[M_SUB][N_SUB];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni) {
            g0[mi][ni] = g1[mi][ni] = g2[mi][ni] = g3[mi][ni] = 0.0f;
            u0[mi][ni] = u1[mi][ni] = u2[mi][ni] = u3[mi][ni] = 0.0f;
        }

    auto compute_kb = [&](auto kb_tag, const uint4* smA_c, const uint4* smB1_c, const uint4* smB3_c,
                          const uint32_t* sfa_pk, const uint32_t* sfb1_pk, const uint32_t* sfb3_pk) {
        constexpr int kb_in = decltype(kb_tag)::value;
        uint32_t b1_0[N_SUB], b1_1[N_SUB], b3_0[N_SUB], b3_1[N_SUB];
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni) {
            const int col = wn + ni * 8 + g;
            const int swb = kb_in ^ ((col >> 1) & 3);
            const uint8_t* p1_b = reinterpret_cast<const uint8_t*>(&smB1_c[col * 4 + swb]);
            const uint8_t* p3_b = reinterpret_cast<const uint8_t*>(&smB3_c[col * 4 + swb]);
            const uint32_t pk1 = __byte_perm(
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p1_b + t * 2)),
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p1_b + 8 + t * 2)),
                0x5410u);
            const uint32_t pk3 = __byte_perm(
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p3_b + t * 2)),
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p3_b + 8 + t * 2)),
                0x5410u);
            dev_expand_8fp4_to_mxf8f6f4_b(pk1, b1_0[ni], b1_1[ni]);
            dev_expand_8fp4_to_mxf8f6f4_b(pk3, b3_0[ni], b3_1[ni]);
        }
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            if (mi < m_sub_act) {
                uint32_t a0, a1, a2, a3;
                const int ar = wm + mi * 16 + a_lane_r;
                const int ac = kb_in * 2 + a_lane_c;
                dev_ldmatrix_x4(a0, a1, a2, a3, &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(
                        g0[mi][ni], g1[mi][ni], g2[mi][ni], g3[mi][ni],
                        a0, a1, a2, a3, b1_0[ni], b1_1[ni], sfa_pk[mi], sfb1_pk[ni]);
                    dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(
                        u0[mi][ni], u1[mi][ni], u2[mi][ni], u3[mi][ni],
                        a0, a1, a2, a3, b3_0[ni], b3_1[ni], sfa_pk[mi], sfb3_pk[ni]);
                }
            }
        }
    };

    int cur = 0;
    issue_cp_and_sc(0, 0);
    dev_cp_async_wait0();
    __syncthreads();
    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
        const int nxt = cur ^ 1;
        if (ks + 1 < k_steps) issue_cp_and_sc(nxt, ks + 1);
        if (warp_active) {
            const uint4* smA_c  = smA_base  + cur * (M_TILE * 8);
            const uint4* smB1_c = smB1_base + cur * (N_TILE * 4);
            const uint4* smB3_c = smB3_base + cur * (N_TILE * 4);
            uint32_t sfa_pk[M_SUB];
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                const int r0 = wm + mi * 16 + g;
                sfa_pk[mi] = smSFA[cur][(t & 1) ? (r0 + 8) : r0];
            }
            uint32_t sfb1_pk[N_SUB], sfb3_pk[N_SUB];
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                const int col = wn + ni * 8 + g;
                sfb1_pk[ni] = smSFB1[cur][col];
                sfb3_pk[ni] = smSFB3[cur][col];
            }
            compute_kb(std::integral_constant<int, 0>{}, smA_c, smB1_c, smB3_c, sfa_pk, sfb1_pk, sfb3_pk);
            compute_kb(std::integral_constant<int, 1>{}, smA_c, smB1_c, smB3_c, sfa_pk, sfb1_pk, sfb3_pk);
            compute_kb(std::integral_constant<int, 2>{}, smA_c, smB1_c, smB3_c, sfa_pk, sfb1_pk, sfb3_pk);
            compute_kb(std::integral_constant<int, 3>{}, smA_c, smB1_c, smB3_c, sfa_pk, sfb1_pk, sfb3_pk);
        }
        if (ks + 1 < k_steps) {
            dev_cp_async_wait0();
            __syncthreads();
        }
        cur = nxt;
    }
    __syncthreads();

    auto exact1214_swiglu_rw = [](float ga, float ua, float rw) -> float {
        float g_bf = __bfloat162float(__float2bfloat16(ga));
        float u_bf = __bfloat162float(__float2bfloat16(ua));
        g_bf = fminf(g_bf, kSwiGluLimit);
        u_bf = fmaxf(-kSwiGluLimit, fminf(u_bf, kSwiGluLimit));
        float a = __fmul_rn(g_bf / (1.0f + expf(-g_bf)), u_bf);
        return __bfloat162float(__float2bfloat16(__fmul_rn(rw, a)));
    };

    // Pass 1: SwiGLU + rw in-place into g0..g3, reduce 16-col amax per warp -> smAmax[r][nw]
    if (warp_active) {
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            if (mi >= m_sub_act) break;
            const int r0 = wm + mi * 16 + g;
            const int r1 = r0 + 8;
            const float rw0 = (r0 < m_valid) ? sm_rw[r0] : 0.0f;
            const float rw1 = (r1 < m_valid) ? sm_rw[r1] : 0.0f;
            float amax0 = 0.0f, amax1 = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                g0[mi][ni] = exact1214_swiglu_rw(g0[mi][ni], u0[mi][ni], rw0);
                g1[mi][ni] = exact1214_swiglu_rw(g1[mi][ni], u1[mi][ni], rw0);
                amax0 = fmaxf(amax0, fabsf(g0[mi][ni]));
                amax0 = fmaxf(amax0, fabsf(g1[mi][ni]));
                g2[mi][ni] = exact1214_swiglu_rw(g2[mi][ni], u2[mi][ni], rw1);
                g3[mi][ni] = exact1214_swiglu_rw(g3[mi][ni], u3[mi][ni], rw1);
                amax1 = fmaxf(amax1, fabsf(g2[mi][ni]));
                amax1 = fmaxf(amax1, fabsf(g3[mi][ni]));
            }
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
            if (t == 0) {
                if (r0 < m_valid) smAmax[r0 * N_WARPS + nw] = amax0;
                if (r1 < m_valid) smAmax[r1 * N_WARPS + nw] = amax1;
            }
        }
    }
    __syncthreads();

    // Pass 2: Combine paired 16-col amax -> exact 32-col UE8M0 scale, quantize FP8 -> smOut
    const int n_blk_cta = (nt * N_TILE) >> 5;
    const int nw_pair = nw >> 1; // 0..2
    const int nw_lo = nw & ~1;
    const int nw_hi = nw | 1;
    if (warp_active) {
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            if (mi >= m_sub_act) break;
            const int r0 = wm + mi * 16 + g;
            const int r1 = r0 + 8;
            if (r0 < m_valid) {
                const float amax = fmaxf(smAmax[r0 * N_WARPS + nw_lo], smAmax[r0 * N_WARPS + nw_hi]);
                const uint8_t s_u8 = dev_ue8m0_from_amax_fp8(amax);
                const float inv_s = dev_ue8m0_to_inv_float(s_u8);
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    const int col = wn + ni * 8 + t * 2;
#if DS41_HAS_PTX92_DEQUANT
                    const uint16_t pk = ds41::prim::float2_to_fp8_e4m3x2_clamped(
                        __fmul_rn(g0[mi][ni], inv_s), __fmul_rn(g1[mi][ni], inv_s));
#else
                    const uint16_t pk = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g0[mi][ni], inv_s)))))
                                      | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g1[mi][ni], inv_s))))) << 8);
#endif
                    std::memcpy(&smOut[r0 * N_TILE + col], &pk, sizeof(pk));
                }
                if ((nw & 1) == 0 && t == 0) {
                    const size_t pid = static_cast<size_t>(p0 + m_off + r0);
                    dev_st_u8_pol(act_sc_out + pid * n_blks + n_blk_cta + nw_pair, s_u8, ef);
                }
            }
            if (r1 < m_valid) {
                const float amax = fmaxf(smAmax[r1 * N_WARPS + nw_lo], smAmax[r1 * N_WARPS + nw_hi]);
                const uint8_t s_u8 = dev_ue8m0_from_amax_fp8(amax);
                const float inv_s = dev_ue8m0_to_inv_float(s_u8);
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    const int col = wn + ni * 8 + t * 2;
#if DS41_HAS_PTX92_DEQUANT
                    const uint16_t pk = ds41::prim::float2_to_fp8_e4m3x2_clamped(
                        __fmul_rn(g2[mi][ni], inv_s), __fmul_rn(g3[mi][ni], inv_s));
#else
                    const uint16_t pk = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g2[mi][ni], inv_s)))))
                                      | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g3[mi][ni], inv_s))))) << 8);
#endif
                    std::memcpy(&smOut[r1 * N_TILE + col], &pk, sizeof(pk));
                }
                if ((nw & 1) == 0 && t == 0) {
                    const size_t pid = static_cast<size_t>(p0 + m_off + r1);
                    dev_st_u8_pol(act_sc_out + pid * n_blks + n_blk_cta + nw_pair, s_u8, ef);
                }
            }
        }
    }
    __syncthreads();

    const int total_out_u4 = m_valid * 6;
    for (int u = tid; u < total_out_u4; u += 384) {
        const int mr = u / 6;
        const int c16 = u - mr * 6;
        const size_t pid = static_cast<size_t>(p0 + m_off + mr);
        uint4 v = reinterpret_cast<const uint4*>(smOut + mr * N_TILE)[c16];
        dev_st_u4_pol(reinterpret_cast<uint4*>(act_fp8_out + pid * N + col_base) + c16, v, ef);
    }
}

// ============================================================================
// 5. Optimized MoE Routed W2 (C4-K128 — Pass 12):
//    - L2-resident nt_loc-grouped scheduling (for M > 4096 processes 1 col-tile
//      at a time -> 8-16 MiB instead of 25-50 MiB L2 spill, strictly ascending-wt
//      per nt_loc -> 100% deadlock-free & 0-ULP bit-exact!)
//    - 2 M-warps x 8 N-warps (M_SUB=4, N_SUB=4) + B-outer mi-inner + byte_id=0..3
//      + __maxnreg__(112): >= 8,192 free regs/SM for instant comm co-scheduling
//      (0.01ms vs 1.28ms!)
//    - Exclusive L2 priority for FP32 output (evict_first on w2_e & act_fp8!)
//    - Prologue cp.async(stage 0) overlapped with hybrid s2 pointer-chase +
//      compile-time IS_FULL K-step specialization + uint16_t act_scale loads
// ============================================================================
template <int M_TILE, bool INPLACE_DST>
__global__ __maxnreg__(112) void rt_prefill_moe_w2_c4_opt_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ tile_ei,
    const int32_t* __restrict__ tile_moff,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    const float* __restrict__ shared_out,
    float* __restrict__ out_fp32_band,
    uint32_t* __restrict__ ticket_band,
    float* __restrict__ moe_out_f32,
    uint32_t* __restrict__ work_ctr,
    int N, int nt256_start, int nt256_per_band,
    int out_row_stride = 0, int out_col_base = 0,
    bool shared_in_band = false,
    const int32_t* __restrict__ expert_ends = nullptr,
    int tok_sub_offset = 0,
    int m_est_override = 0
) {
    constexpr int N_TILE = 256;
    constexpr int K = 576;
    constexpr int K_BLKS = 18;
    constexpr int M_WARPS = 2;
    constexpr int M_SUB = M_TILE / (M_WARPS * 16); // 4 for MT=128, 2 for MT=64
    constexpr int N_SUB = 4;                       // 32 cols/warp -> 2x fewer B expands!
    static_assert(M_TILE == 64 || M_TILE == 128);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 3;       // 0..1
    const int nw = warp_id & 7;        // 0..7
    const int wm = mw * (M_SUB * 16);
    const int wn = nw * 32;

    const int n_tiles = *d_num_tiles;
    const int total_tiles = n_tiles * nt256_per_band;

    // Adaptive L2-resident nt_group keeping FP32 accumulation footprint <= 16.8 MiB (< 24 MB GB10 L2):
    //   M <= 2048: all nt256_per_band (<= 10.5 MiB)
    //   M <= 4096: <= 3 col-tiles (3+2 = 12.6 + 8.4 MiB instead of 21.0 MiB)
    //   M <= 8192: <= 2 col-tiles (2+1 = 16.8 + 8.4 MiB instead of 25.2 MiB L2 spill)
    //   M >  8192: 1 col-tile (16.8 MiB instead of 50.3 MiB L2 spill)
    const int m_est = (m_est_override > 0) ? m_est_override : max(1, __ldg(expert_offs + kNumRoutedExperts) / kTopK);
    const int nt_group = (m_est <= 2048)
        ? nt256_per_band
        : min(nt256_per_band, (m_est <= 4096) ? 3 : ((m_est <= 8192) ? 2 : 1));
    const int grp_tiles = n_tiles * nt_group;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    extern __shared__ uint8_t dyn_k128_opt[];
    uint4* smA_base = reinterpret_cast<uint4*>(dyn_k128_opt);
    uint4* smB_base = smA_base + 2 * M_TILE * 8;
    float* smOut    = reinterpret_cast<float*>(dyn_k128_opt);
    // Pre-decode ALL 5 K-steps (K=576 -> 18 k32 blocks) of scales ONCE in prologue:
    // frees ~12 live scale regs across the entire K-loop -> 0-spill at 112 regs!
    __shared__ __align__(16) uint32_t smSFA[5][M_TILE];
    __shared__ __align__(16) uint32_t smSFB[5][N_TILE];
    __shared__ int32_t sm_tok[M_TILE];
    __shared__ uint8_t sm_slot[M_TILE];
    __shared__ int sm_tile_id;

    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;

    while (true) {
        if (tid == 0) sm_tile_id = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int tile_id = sm_tile_id;
        if (tile_id >= total_tiles) break;

        const int g_idx = tile_id / grp_tiles;
        const int rem = tile_id - g_idx * grp_tiles;
        const int nt_base = g_idx * nt_group;
        const int cur_grp = min(nt_group, nt256_per_band - nt_base);
        const int wt = rem / cur_grp;
        const int nt_loc = nt_base + (rem - wt * cur_grp);
        const int col_global = (nt256_start + nt_loc) * N_TILE;

        const int ei = tile_ei[wt];
        const int m_off = tile_moff[wt];
        const int e = active_exp[ei];
        const int p0 = expert_offs[ei];
        const int m_cnt = (expert_ends ? expert_ends[ei] : expert_offs[ei + 1]) - p0;
        const int m_valid = min(M_TILE, m_cnt - m_off);

        const uint8_t* w2_e = w2_ptrs[e];
        const int base_row = p0 + m_off;

        // Pure cp.async stage issuer (ZERO scale logic or pointers live inside K-loop!)
        auto issue_cp = [&](int stage, int ks_step) {
            const int kb0 = ks_step * 4;
            const bool is_full = (ks_step < 4);
            uint4* smA_st = smA_base + stage * (M_TILE * 8);
            uint4* smB_st = smB_base + stage * (N_TILE * 4);

            const int a_tot = is_full ? (m_valid * 8) : (m_valid * 4);
            #pragma unroll 1
            for (int u = tid; u < a_tot; u += 512) {
                const int mr = is_full ? (u >> 3) : (u >> 2);
                const int c16 = is_full ? (u & 7) : (u & 3);
                const int sw = c16 ^ (mr & 7);
                const uint4* src = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(base_row + mr) * K + kb0 * 32);
                dev_cp_async_16b_pol(&smA_st[mr * 8 + sw], src + c16, ef);
            }
            const int b_tot = is_full ? (N_TILE * 4) : (N_TILE * 2);
            #pragma unroll 1
            for (int u = tid; u < b_tot; u += 512) {
                const int ln = is_full ? (u >> 2) : (u >> 1);
                const int c16 = is_full ? (u & 3) : (u & 1);
                const int sw = c16 ^ ((ln >> 1) & 3);
                const uint4* src = reinterpret_cast<const uint4*>(
                    w2_e + static_cast<size_t>(col_global + ln) * (K >> 1)) + kb0 + c16;
                dev_cp_async_16b_pol(&smB_st[ln * 4 + sw], src, ef);
            }
            dev_cp_async_commit();
        };

        // Zero tail smA rows & launch stage 0 cp.async IMMEDIATELY (overlaps DRAM with scale decode!)
        const int r_end = min(M_TILE, (m_valid + 15) & ~15);
        for (int u = tid + m_valid * 8; u < r_end * 8; u += 512) {
            const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
            smA_base[mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
            smA_base[M_TILE * 8 + mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        issue_cp(0, 0);

        // Overlapped with stage 0 cp.async: load tok/slot AND decode ALL 5 stages of smSFB + smSFA!
        if (tid < m_valid) {
            sm_tok[tid]  = __ldg(expert_rows + base_row + tid) - tok_sub_offset;
            sm_slot[tid] = __ldg(pair_slot + base_row + tid);
        }
        if (tid < N_TILE) {
            const uint8_t* s2_e = s2_ptrs[e];
            const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;
            const int sc_col = col_global + tid;
            const uint8_t* sp2_row;
            uint8_t mode2_row;
            if (o2_e == nullptr) {
                sp2_row = s2_e + static_cast<size_t>(sc_col) * K_BLKS;
                mode2_row = 255u;
            } else {
                sp2_row = s2_e + __ldg(o2_e + sc_col);
                mode2_row = __ldg(sp2_row);
            }
            if (mode2_row == 1u) {
                const uint32_t b = __ldg(sp2_row + 1);
                const uint32_t bits_lo = static_cast<uint32_t>(__ldg(sp2_row + 2))
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 3)) << 8)
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 4)) << 16);
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint32_t bits = (bits_lo >> (ks * 4)) & 0x0Fu;
                    uint32_t s0 = b + ((bits >> 0) & 1u);
                    uint32_t s1 = b + ((bits >> 1) & 1u);
                    uint32_t s2 = (ks < 4) ? (b + ((bits >> 2) & 1u)) : 127u;
                    uint32_t s3 = (ks < 4) ? (b + ((bits >> 3) & 1u)) : 127u;
                    smSFB[ks][tid] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                }
            } else if (mode2_row == 2u) {
                const uint32_t b = __ldg(sp2_row + 1);
                const uint32_t bits_lo = static_cast<uint32_t>(__ldg(sp2_row + 2))
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 3)) << 8)
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 4)) << 16)
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 5)) << 24);
                const uint32_t bits_hi = static_cast<uint32_t>(__ldg(sp2_row + 6));
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint32_t bv = (ks < 4) ? ((bits_lo >> (ks * 8)) & 0xFFu) : bits_hi;
                    uint32_t s0 = b + ((bv >> 0) & 3u);
                    uint32_t s1 = b + ((bv >> 2) & 3u);
                    uint32_t s2 = (ks < 4) ? (b + ((bv >> 4) & 3u)) : 127u;
                    uint32_t s3 = (ks < 4) ? (b + ((bv >> 6) & 3u)) : 127u;
                    smSFB[ks][tid] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                }
            } else {
                const uint8_t* p0_s = (mode2_row == 255u) ? sp2_row : (sp2_row + 1);
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint8_t* p = p0_s + ks * 4;
                    uint32_t s0 = __ldg(p + 0);
                    uint32_t s1 = __ldg(p + 1);
                    uint32_t s2 = (ks < 4) ? __ldg(p + 2) : 127u;
                    uint32_t s3 = (ks < 4) ? __ldg(p + 3) : 127u;
                    smSFB[ks][tid] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                }
            }
        } else if (tid >= 256 && tid < 256 + M_TILE) {
            const int r = tid - 256;
            if (r < m_valid) {
                const uint8_t* p0_a = act_scale + static_cast<size_t>(base_row + r) * K_BLKS;
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint8_t* p = p0_a + ks * 4;
                    uint32_t lo16 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)));
                    uint32_t hi16 = (ks < 4)
                        ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + 2)))
                        : 0x7F7Fu;
                    smSFA[ks][r] = lo16 | (hi16 << 16);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) smSFA[ks][r] = 0x7F7F7F7Fu;
            }
        }

        float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni)
                d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

        const int m_sub_act = min(M_SUB, max(0, (m_valid - wm + 15) >> 4));
        const bool warp_active = (m_sub_act > 0);

        auto compute_kb = [&](auto kb_tag, const uint4* smA_c, const uint4* smB_c,
                              int ks_idx, const uint32_t* sfb_pk) {
            constexpr int kb_in = decltype(kb_tag)::value;
            uint32_t b0[N_SUB], b1[N_SUB];
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                const int col = wn + ni * 8 + g;
                const int swb = kb_in ^ ((col >> 1) & 3);
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB_c[col * 4 + swb]);
                const uint32_t pk = __byte_perm(
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)),
                    0x5410u);
                dev_expand_8fp4_to_mxf8f6f4_b(pk, b0[ni], b1[ni]);
            }
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                if (mi < m_sub_act) {
                    uint32_t a0, a1, a2, a3;
                    const int ar = wm + mi * 16 + a_lane_r;
                    const int ac = kb_in * 2 + a_lane_c;
                    dev_ldmatrix_x4(a0, a1, a2, a3, &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                    const int r0 = wm + mi * 16 + g;
                    const uint32_t sfa_pk = smSFA[ks_idx][(t & 1) ? (r0 + 8) : r0];
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(
                            d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                            a0, a1, a2, a3, b0[ni], b1[ni], sfa_pk, sfb_pk[ni]);
                    }
                }
            }
        };

        dev_cp_async_wait0();
        __syncthreads();

        int cur = 0;
        #pragma unroll 1
        for (int ks_step = 0; ks_step < 5; ++ks_step) {
            const int nxt = cur ^ 1;
            if (ks_step + 1 < 5) issue_cp(nxt, ks_step + 1);

            if (warp_active) {
                const uint4* smA_c = smA_base + cur * (M_TILE * 8);
                const uint4* smB_c = smB_base + cur * (N_TILE * 4);
                uint32_t sfb_pk[N_SUB];
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) sfb_pk[ni] = smSFB[ks_step][wn + ni * 8 + g];
                compute_kb(std::integral_constant<int, 0>{}, smA_c, smB_c, ks_step, sfb_pk);
                compute_kb(std::integral_constant<int, 1>{}, smA_c, smB_c, ks_step, sfb_pk);
                if (ks_step < 4) {
                    compute_kb(std::integral_constant<int, 2>{}, smA_c, smB_c, ks_step, sfb_pk);
                    compute_kb(std::integral_constant<int, 3>{}, smA_c, smB_c, ks_step, sfb_pk);
                }
            }
            if (ks_step + 1 < 5) {
                dev_cp_async_wait0();
                __syncthreads();
            }
            cur = nxt;
        }
        __syncthreads();

        // Recompute epilogue-only scalars here to minimize K-loop register pressure!
        const int dst_stride = (out_row_stride > 0) ? out_row_stride : N;
        const int N_BAND = nt256_per_band * N_TILE;
        const int col_band = nt_loc * N_TILE;

        // XOR-swizzled STS.64 smOut + Ready-First L2-Hot Canonical FP32 Epilogue
        constexpr int MW_ROWS = M_SUB * 16; // 64 for MT=128, 32 for MT=64
        constexpr int CHUNK_ROWS = MW_ROWS;
        for (int c_idx = 0; c_idx < M_WARPS; ++c_idx) {
            const int r_base = c_idx * CHUNK_ROWS;
            const int chunk_valid = min(CHUNK_ROWS, max(0, m_valid - r_base));
            if (chunk_valid <= 0) break;

            if (mw == c_idx) {
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int lr0 = mi * 16 + g;
                    const int lr1 = lr0 + 8;
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int lc = wn + ni * 8 + t * 2;
                        const int c4 = lc >> 2, sub = lc & 3;
                        if (lr0 < chunk_valid) {
                            const int c4_sw = c4 ^ (lr0 & 7);
                            *reinterpret_cast<float2*>(&smOut[lr0 * N_TILE + c4_sw * 4 + sub]) = make_float2(d0[mi][ni], d1[mi][ni]);
                        }
                        if (lr1 < chunk_valid) {
                            const int c4_sw = c4 ^ (lr1 & 7);
                            *reinterpret_cast<float2*>(&smOut[lr1 * N_TILE + c4_sw * 4 + sub]) = make_float2(d2[mi][ni], d3[mi][ni]);
                        }
                    }
                }
            }
            __syncthreads();

            constexpr int R_STEPS = CHUNK_ROWS / 16;
            uint32_t rem_mask = 0u;
            #pragma unroll
            for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                if (warp_id + r_step * 16 < chunk_valid) rem_mask |= (1u << r_step);
            }
            while (rem_mask != 0u) {
                uint32_t rel_mask = 0u;
                bool did_any = false;
                #pragma unroll
                for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                    if ((rem_mask & (1u << r_step)) == 0u) continue;
                    const int lr = warp_id + r_step * 16;
                    const int tok = sm_tok[r_base + lr];
                    const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                    uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * nt256_per_band + nt_loc;

                    int ready = 0;
                    if (lane == 0) ready = (dev_ld_acquire_gpu_u32(tptr) == slot) ? 1 : 0;
                    ready = __shfl_sync(0xFFFFFFFFu, ready, 0);
                    if (!ready) continue;
                    // Pass 13 audit P1-2: Establish warp-wide memory ordering after lane-0
                    // acquire-gpu load before any lane reads global partial sums!
                    __syncwarp();

                    did_any = true;
                    rem_mask &= ~(1u << r_step);

                    const float4* row_f4 = reinterpret_cast<const float4*>(smOut + lr * N_TILE);
                    float4 v0 = row_f4[lane ^ (lr & 7)];
                    float4 v1 = row_f4[(lane + 32) ^ (lr & 7)];

                    float4* f32_base = INPLACE_DST
                        ? reinterpret_cast<float4*>(moe_out_f32 + static_cast<size_t>(tok) * dst_stride + (col_global - out_col_base))
                        : reinterpret_cast<float4*>(out_fp32_band + static_cast<size_t>(tok) * N_BAND + col_band);

                    if (slot == 0u) {
                        rel_mask |= (1u << r_step);
                        if (shared_in_band) {
                            const float4 s0 = dev_ld_f4_cg_pol(f32_base + lane,      el);
                            const float4 s1 = dev_ld_f4_cg_pol(f32_base + lane + 32, el);
                            v0.x = __fadd_rn(s0.x, v0.x); v0.y = __fadd_rn(s0.y, v0.y);
                            v0.z = __fadd_rn(s0.z, v0.z); v0.w = __fadd_rn(s0.w, v0.w);
                            v1.x = __fadd_rn(s1.x, v1.x); v1.y = __fadd_rn(s1.y, v1.y);
                            v1.z = __fadd_rn(s1.z, v1.z); v1.w = __fadd_rn(s1.w, v1.w);
                        } else if (shared_out != nullptr) {
                            const float4* sh_base = reinterpret_cast<const float4*>(
                                shared_out + static_cast<size_t>(tok) * N + col_global);
                            const float4 s0 = dev_ld_f4_cg_pol(sh_base + lane, ef);
                            const float4 s1 = dev_ld_f4_cg_pol(sh_base + lane + 32, ef);
                            v0.x = __fadd_rn(s0.x, v0.x); v0.y = __fadd_rn(s0.y, v0.y);
                            v0.z = __fadd_rn(s0.z, v0.z); v0.w = __fadd_rn(s0.w, v0.w);
                            v1.x = __fadd_rn(s1.x, v1.x); v1.y = __fadd_rn(s1.y, v1.y);
                            v1.z = __fadd_rn(s1.z, v1.z); v1.w = __fadd_rn(s1.w, v1.w);
                        }
                        dev_st_f4_cg_pol(f32_base + lane,      v0, el);
                        dev_st_f4_cg_pol(f32_base + lane + 32, v1, el);
                    } else if (slot < 5u) {
                        rel_mask |= (1u << r_step);
                        float4 a0 = dev_ld_f4_cg_pol(f32_base + lane,      el);
                        float4 a1 = dev_ld_f4_cg_pol(f32_base + lane + 32, el);
                        a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                        a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                        a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                        a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                        dev_st_f4_cg_pol(f32_base + lane,      a0, el);
                        dev_st_f4_cg_pol(f32_base + lane + 32, a1, el);
                    } else {
                        float4 a0 = dev_ld_f4_cg_pol(f32_base + lane,      ef);
                        float4 a1 = dev_ld_f4_cg_pol(f32_base + lane + 32, ef);
                        a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                        a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                        a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                        a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                        float4* dst = INPLACE_DST
                            ? f32_base
                            : reinterpret_cast<float4*>(moe_out_f32 + static_cast<size_t>(tok) * dst_stride + (col_global - out_col_base));
                        dev_st_f4_cg_pol(dst + lane,      a0, ef);
                        dev_st_f4_cg_pol(dst + lane + 32, a1, ef);
                        if (lane == 0) *tptr = 0u;
                    }
                }
                if (rel_mask != 0u) {
                    __threadfence();
                    __syncwarp();
                    if (lane == 0) {
                        #pragma unroll
                        for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                            if (rel_mask & (1u << r_step)) {
                                const int lr = warp_id + r_step * 16;
                                const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                                uint32_t* tptr = ticket_band + static_cast<size_t>(sm_tok[r_base + lr]) * nt256_per_band + nt_loc;
                                dev_st_release_gpu_u32(tptr, slot + 1u);
                            }
                        }
                    }
                } else if (!did_any) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    __nanosleep(64u);
#endif
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 6. 64x64x64 2-CTA/SM BF16 MMA for Router (N=384) & Compressor (N=512)
//    - Saturates all 48 GB10 SMs at M_sp = 256..1024 (1.62x faster, 0-ULP!)
// ============================================================================
template <int EPILOGUE>
__device__ __forceinline__ float dev_prefill_dense_epilogue(
    float v, float scale_out, const float* row_scale, int gm
) {
    if constexpr (EPILOGUE == 0) {
        return v * scale_out;
    } else if constexpr (EPILOGUE == 1) {
        return v * row_scale[gm];
    } else {
        const float sp = (v > 20.0f) ? v : log1pf(expf(v));
        return sqrtf(sp);
    }
}

template <bool OUT_BF16, int EPILOGUE>
__global__ __launch_bounds__(128, 2) void rt_prefill_bf16_gemm_64x64_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K,
    float scale_out,
    const float* __restrict__ row_scale
) {
    constexpr int BM = 64, BN = 64, BK = 64, ROW_U4 = 8;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    if (m0 >= M || n0 >= N) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int wid = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int mw = wid >> 1, nw = wid & 1;
    const int wm = mw * 32, wn = nw * 32;
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) uint4 smA[2][BM][ROW_U4]; // 16,384 B
    __shared__ __align__(16) uint4 smB[2][BN][ROW_U4]; // 16,384 B (total 32 KB -> 3 CTAs/SM!)

    auto load_st = [&](int st, int k0) {
        #pragma unroll
        for (int u = tid; u < BM * ROW_U4; u += 128) {
            const int r = u >> 3, c = u & 7, sw = c ^ (r & 7), gm = m0 + r;
            if (gm < M) dev_cp_async_16b_pol(&smA[st][r][sw], reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k0) + c, el);
            else        smA[st][r][sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int u = tid; u < BN * ROW_U4; u += 128) {
            const int r = u >> 3, c = u & 7, sw = c ^ (r & 7), gn = n0 + r;
            if (gn < N) dev_cp_async_16b_pol(&smB[st][r][sw], reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn) * K + k0) + c, el);
            else        smB[st][r][sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        dev_cp_async_commit();
    };

    float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

    const int a_r = lane & 15, a_c = lane >> 4;
    const int b_sub = lane & 7, b_hi = (lane & 8) ? 1 : 0, b_c = (lane >> 4) & 1;

    int cur = 0;
    if (K > 0) {
        load_st(0, 0);
        dev_cp_async_wait0();
        __syncthreads();
    }
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int nxt = cur ^ 1;
        if (k0 + BK < K) load_st(nxt, k0 + BK);
        #pragma unroll
        for (int ki = 0; ki < BK; ki += 16) {
            const int c0 = ki >> 3;
            uint32_t ra0[2], ra1[2], ra2[2], ra3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r = wm + mi * 16 + a_r;
                dev_ldmatrix_x4(ra0[mi], ra1[mi], ra2[mi], ra3[mi], &smA[cur][r][(c0 + a_c) ^ (r & 7)]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ni += 2) {
                const int rr = wn + (ni + b_hi) * 8 + b_sub;
                const int cc = c0 + b_c;
                uint32_t rb0, rb1, rb2, rb3;
                dev_ldmatrix_x4(rb0, rb1, rb2, rb3, &smB[cur][rr][cc ^ (rr & 7)]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    dev_mma_m16n8k16_bf16(d0[mi][ni],     d1[mi][ni],     d2[mi][ni],     d3[mi][ni],     ra0[mi], ra1[mi], ra2[mi], ra3[mi], rb0, rb2);
                    dev_mma_m16n8k16_bf16(d0[mi][ni + 1], d1[mi][ni + 1], d2[mi][ni + 1], d3[mi][ni + 1], ra0[mi], ra1[mi], ra2[mi], ra3[mi], rb1, rb3);
                }
            }
        }
        if (k0 + BK < K) {
            dev_cp_async_wait0();
            __syncthreads();
        }
        cur = nxt;
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gr0 = m0 + wm + mi * 16 + g;
        const int gr1 = gr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gc = n0 + wn + ni * 8 + t * 2;
            if (gr0 < M && gc + 1 < N) {
                float v0 = dev_prefill_dense_epilogue<EPILOGUE>(d0[mi][ni], scale_out, row_scale, gr0);
                float v1 = dev_prefill_dense_epilogue<EPILOGUE>(d1[mi][ni], scale_out, row_scale, gr0);
                if constexpr (OUT_BF16) {
                    *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(Y) + static_cast<size_t>(gr0) * N + gc) =
                        __floats2bfloat162_rn(v0, v1);
                } else {
                    float* dst = static_cast<float*>(Y) + static_cast<size_t>(gr0) * N + gc;
                    dst[0] = v0; dst[1] = v1;
                }
            }
            if (gr1 < M && gc + 1 < N) {
                float v2 = dev_prefill_dense_epilogue<EPILOGUE>(d2[mi][ni], scale_out, row_scale, gr1);
                float v3 = dev_prefill_dense_epilogue<EPILOGUE>(d3[mi][ni], scale_out, row_scale, gr1);
                if constexpr (OUT_BF16) {
                    *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(Y) + static_cast<size_t>(gr1) * N + gc) =
                        __floats2bfloat162_rn(v2, v3);
                } else {
                    float* dst = static_cast<float*>(Y) + static_cast<size_t>(gr1) * N + gc;
                    dst[0] = v2; dst[1] = v3;
                }
            }
        }
    }
}

// ============================================================================
// 7. Fast 128-CTA Contiguous Single-Slot Sliding-Window Ring Commit
// ============================================================================
__global__ void rt_prefill_kv_win_ring_commit_contig_kernel(
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ win_ring,
    int M, int layer_id, int num_layers
) {
    const int m0 = max(0, M - kSwaWindow);
    const int m = m0 + static_cast<int>(blockIdx.y);
    const int d8 = static_cast<int>(threadIdx.x); // 0..63 (64 uint4 = 512 BF16)
    if (m >= M || d8 >= (kHeadDim / 8)) return;
    const int slot = slot_ids[m];
    const int ring_slot = positions[m] & (kSwaWindow - 1);
    const size_t dst = (((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWindow) + ring_slot) * kHeadDim;
    reinterpret_cast<uint4*>(win_ring + dst)[d8] =
        reinterpret_cast<const uint4*>(kv_win_cur + static_cast<size_t>(m) * kHeadDim)[d8];
}

// ============================================================================
// 8. 0-ULP Exact Batched 8-Token CSA2 Compressed KV + Index-K Pool Writer
//    - Reads idx_wk [128, 512] ONCE per 8 emitted tokens (8x fewer L2 reads,
//      100% active threads, exact sequential FMA + exact FP64 reduction!)
// ============================================================================
template<class IndexWriter>
__global__ void rt_prefill_csa2_write_compressed_pool_opt_kernel(
    const __nv_bfloat16* __restrict__ latent,
    const __nv_bfloat16* __restrict__ idx_wk,
    const void* __restrict__ idx_k_norm,
    uint32_t knorm_dtype,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,
    const float* __restrict__ freqs32,
    __nv_bfloat16* __restrict__ comp_kv_pool,
    uint8_t* __restrict__ comp_kv_fp4_pool,
    __nv_bfloat16* __restrict__ idx_k_pool, IndexWriter write_index,
    int M, int src_idx, int ratio, int max_pages_per_slot, float eps
) {
    constexpr int TM = 8;
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int b = static_cast<int>(blockIdx.x);
    const int m_first = (ratio == 2) ? ((positions[0] & 1) ? 0 : 1) : 0;

    __shared__ float sm_lat[TM][kHeadDim];       // 16 KB
    __shared__ float sm_ik[TM][kIndexHeadDim];   //  4 KB
    __shared__ double sm_red[kIndexHeadDim];     //  1 KB
    __shared__ int32_t sm_m[TM];
    __shared__ int32_t sm_rope_pos[TM];
    __shared__ int32_t sm_phys_page[TM];
    __shared__ int32_t sm_page_off[TM];

    if (tid < TM) {
        const int m = m_first + (b * TM + tid) * ratio;
        int32_t valid_m = -1, rpos = 0, ppage = -1, poff = 0;
        if (m < M) {
            const int pos = positions[m];
            if (!(ratio == 2 && ((pos & 1) == 0))) {
                const int slot = slot_ids[m];
                const int c_idx = pos / ratio;
                const int page_i = c_idx / kKvPageTokens;
                poff = c_idx - page_i * kKvPageTokens;
                ppage = page_tables[(slot * kNumKvSources + src_idx) * max_pages_per_slot + page_i];
                if (ppage >= 0) {
                    valid_m = m;
                    rpos = c_idx * ratio;
                }
            }
        }
        sm_m[tid] = valid_m;
        sm_rope_pos[tid] = rpos;
        sm_phys_page[tid] = ppage;
        sm_page_off[tid] = poff;
    }
    __syncthreads();

    int n_valid = 0;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        if (sm_m[i] >= 0) {
            ++n_valid;
            if (tid < 64) {
                const uint4* src = reinterpret_cast<const uint4*>(latent + static_cast<size_t>(sm_m[i]) * kHeadDim);
                const uint4 v = __ldg(src + tid);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
                sm_lat[i][tid * 8 + 0] = f0.x; sm_lat[i][tid * 8 + 1] = f0.y;
                sm_lat[i][tid * 8 + 2] = f1.x; sm_lat[i][tid * 8 + 3] = f1.y;
                sm_lat[i][tid * 8 + 4] = f2.x; sm_lat[i][tid * 8 + 5] = f2.y;
                sm_lat[i][tid * 8 + 6] = f3.x; sm_lat[i][tid * 8 + 7] = f3.y;
            }
        }
    }
    if (n_valid == 0) return;
    __syncthreads();

    // 1. Batched exact-FMA index_k = latent @ idx_wk^T (reads idx_wk ONCE across all TM tokens!)
    float dot[TM];
    #pragma unroll
    for (int i = 0; i < TM; ++i) dot[i] = 0.0f;

    const uint4* w4 = reinterpret_cast<const uint4*>(idx_wk + static_cast<size_t>(tid) * kHeadDim);
    for (int k = 0; k < kHeadDim; k += 8) {
        const uint4 wv = __ldg(w4 + (k >> 3));
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            float d = dot[i];
            d = fmaf(sm_lat[i][k + 0], f0.x, fmaf(sm_lat[i][k + 1], f0.y, d));
            d = fmaf(sm_lat[i][k + 2], f1.x, fmaf(sm_lat[i][k + 3], f1.y, d));
            d = fmaf(sm_lat[i][k + 4], f2.x, fmaf(sm_lat[i][k + 5], f2.y, d));
            d = fmaf(sm_lat[i][k + 6], f3.x, fmaf(sm_lat[i][k + 7], f3.y, d));
            dot[i] = d;
        }
    }

    const float nw = dev_load_dense_elem(idx_k_norm, knorm_dtype, tid);
    for (int i = 0; i < TM; ++i) {
        if (sm_m[i] < 0) continue;
        const float bf = __bfloat162float(__float2bfloat16(dot[i]));
        sm_ik[i][tid] = bf;
        sm_red[tid] = static_cast<double>(bf) * static_cast<double>(bf);
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) sm_red[tid] += sm_red[tid + s];
            __syncthreads();
        }
        const float inv_rms = static_cast<float>(
            1.0 / sqrt(sm_red[0] / static_cast<double>(kIndexHeadDim) + static_cast<double>(eps)));
        sm_ik[i][tid] = __bfloat162float(__float2bfloat16(nw * (bf * inv_rms)));
        __syncthreads();

        // 2. Apply RoPE at rope_pos to sm_lat[i][448..512) and sm_ik[i][64..128)
        if (tid < 32) {
            const float angle = static_cast<float>(sm_rope_pos[i]) * freqs32[tid];
            const float cs = cosf(angle);
            const float sn = sinf(angle);
            float lx0 = sm_lat[i][kHeadDim - 64 + 2 * tid];
            float lx1 = sm_lat[i][kHeadDim - 64 + 2 * tid + 1];
            sm_lat[i][kHeadDim - 64 + 2 * tid]     = __bfloat162float(__float2bfloat16(lx0 * cs - lx1 * sn));
            sm_lat[i][kHeadDim - 64 + 2 * tid + 1] = __bfloat162float(__float2bfloat16(lx0 * sn + lx1 * cs));
            float kx0 = sm_ik[i][kIndexHeadDim - 64 + 2 * tid];
            float kx1 = sm_ik[i][kIndexHeadDim - 64 + 2 * tid + 1];
            sm_ik[i][kIndexHeadDim - 64 + 2 * tid]     = __bfloat162float(__float2bfloat16(kx0 * cs - kx1 * sn));
            sm_ik[i][kIndexHeadDim - 64 + 2 * tid + 1] = __bfloat162float(__float2bfloat16(kx0 * sn + kx1 * cs));
        }
        __syncthreads();

        const int phys_page = sm_phys_page[i];
        const int page_off = sm_page_off[i];

        // 3. Quant-dequant index_k (FP4 block-32 UE8M0) and pack the BF16-rounded values in registers.
        {
            float v = sm_ik[i][tid];
#if DS41_HAS_PTX92_DEQUANT
            const float amax = ds41::prim::warp_amax_f32_full(v);
#else
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
#endif
            const uint8_t s = dev_ue8m0_from_amax_fp4(amax);
            const float q = dev_quant_fp4_e2m1_scalar(v * dev_ue8m0_to_inv_float(s));
            const size_t dst = (static_cast<size_t>(phys_page) * kKvPageTokens + page_off) * kIndexHeadDim + tid;
            const __nv_bfloat16 bf = __float2bfloat16(q * dev_ue8m0_to_float(s));
            if (idx_k_pool) idx_k_pool[dst] = bf;
            write_index(phys_page, page_off, tid, bf);
        }

        // 4. Quant-dequant compress_kv (FP4 block-16 FP8-E4M3) -> 128 threads x 4 passes = 512 dims
        uint8_t* fp4_entry = (comp_kv_fp4_pool != nullptr)
            ? (comp_kv_fp4_pool + (static_cast<size_t>(phys_page) * kKvPageTokens + page_off) * kKvEntryBytes)
            : nullptr;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int d = pass * 128 + tid;
            float v = sm_lat[i][d];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            const float clamped = fmaxf(amax, 6.0f * (1.0f / 512.0f));
            const uint8_t sc_u8 = dev_float_to_fp8_e4m3(clamped * (1.0f / 6.0f));
            const float sc = dev_fp8_e4m3_to_float(sc_u8);
            const size_t dst = (static_cast<size_t>(phys_page) * kKvPageTokens + page_off) * kHeadDim + d;
#if DS41_HAS_PTX92_DEQUANT
            // Keep FP32 v/sc (no BF16 underflow drift!); clear nibble 8 (-0.0) -> 0 for packed format
            // while keeping -0.0 in BF16 QDQ output, matching stock (q < 0.0f) re-encode 0-ULP!
            const uint8_t raw_nib = ds41::prim::float_to_fp4_e2m1_nibble(v / sc);
            if (comp_kv_pool) {
                const float q = ds41::prim::fp4_e2m1_nibble_to_float(raw_nib);
                comp_kv_pool[dst] = __float2bfloat16(q * sc);
            }
            if (fp4_entry != nullptr) {
                const uint32_t nib = (raw_nib == 8u) ? 0u : static_cast<uint32_t>(raw_nib);
                const uint32_t nib_odd = __shfl_xor_sync(0xFFFFFFFFu, nib, 1);
                if ((tid & 1) == 0) {
                    fp4_entry[d >> 1] = static_cast<uint8_t>(nib | (nib_odd << 4));
                }
                if ((tid & 15) == 0) {
                    fp4_entry[256 + (d >> 4)] = sc_u8;
                }
            }
#else
            const float q = dev_quant_fp4_e2m1_scalar(v / sc);
            if (comp_kv_pool) comp_kv_pool[dst] = __float2bfloat16(q * sc);

            if (fp4_entry != nullptr) {
                const uint8_t sign = (q < 0.0f) ? 8u : 0u;
                const float a = fabsf(q);
                uint8_t code = 0u;
                if (a == 0.5f)      code = 1u;
                else if (a == 1.0f) code = 2u;
                else if (a == 1.5f) code = 3u;
                else if (a == 2.0f) code = 4u;
                else if (a == 3.0f) code = 5u;
                else if (a == 4.0f) code = 6u;
                else if (a == 6.0f) code = 7u;
                const uint32_t nib = static_cast<uint32_t>(sign | code);
                const uint32_t nib_odd = __shfl_xor_sync(0xFFFFFFFFu, nib, 1);
                if ((tid & 1) == 0) {
                    fp4_entry[d >> 1] = static_cast<uint8_t>(nib | (nib_odd << 4));
                }
                if ((tid & 15) == 0) {
                    fp4_entry[256 + (d >> 4)] = sc_u8;
                }
            }
#endif
        }
    }
}

// ============================================================================
// 9. 16x-Fewer-sincosf Prefill Tail-64 RoPE (1 warp/token across all heads!)
//    - Computes exact sincosf(pos * freqs32[pair]) ONCE per token instead of
//      once per (token, head) -> 100% 0-ULP bit-exact!
// ============================================================================
__global__ void rt_prefill_rope_tail64_bf16_kernel(
    __nv_bfloat16* __restrict__ x,        // [M, num_heads, D]
    const int32_t* __restrict__ positions,// [M]
    const float* __restrict__ freqs32,    // [32]
    int M, int num_heads, int D, bool inverse
) {
    const int m = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
    const int pair = static_cast<int>(threadIdx.x); // 0..31
    if (m >= M || pair >= 32) return;

    const float angle = static_cast<float>(__ldg(positions + m)) * __ldg(freqs32 + pair);
    float sn, cs;
    sincosf(angle, &sn, &cs);
    if (inverse) sn = -sn;

    __nv_bfloat16* base = x + static_cast<size_t>(m) * static_cast<size_t>(num_heads) * D + (D - 64);
    for (int h = 0; h < num_heads; ++h) {
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(base + static_cast<size_t>(h) * D) + pair;
        const float2 v = __bfloat1622float2(*p2);
        // Match exact baseline rt_rope_tail64_bf16_kernel FMA contraction (0-ULP bit-exact!)
        const float out_x = __fmaf_rn(cs, v.x, -__fmul_rn(sn, v.y));
        const float out_y = __fmaf_rn(cs, v.y,  __fmul_rn(sn, v.x));
        *p2 = __floats2bfloat162_rn(out_x, out_y);
    }
}
