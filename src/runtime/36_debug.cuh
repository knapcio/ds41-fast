// src/runtime/36_debug.cuh — Runtime debug inspection and single-op verification helpers
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/36_debug.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

void debug_act_quant_mxfp8(
    const __nv_bfloat16* d_x_bf16,
    uint8_t* d_act_fp8,
    uint8_t* d_act_scale,
    int M, int K,
    cudaStream_t stream
) {
    launch_act_quant_mxfp8(d_x_bf16, d_act_fp8, d_act_scale, M, K, stream);
}

cudaError_t debug_linear_fp8_prequant(
    const uint8_t* d_act_fp8,
    const uint8_t* d_act_scale,
    const Fp8WeightView& w,
    void* d_out,
    bool out_bf16,
    int M, int N, int K,
    int w_row_off, int w_col_off,
    cudaStream_t stream
) {
    const cudaError_t err = launch_linear_fp8_prequant(
        d_act_fp8, d_act_scale, w, d_out, out_bf16,
        M, N, K, w_row_off, w_col_off, stream);
    const cudaError_t tls_err = ds41_consume_cublaslt_fatal();
    return (err != cudaSuccess) ? err : tls_err;
}

bool debug_verify_cert_int8_wide_parity_gpu(
    int M,
    int V_local,
    float temperature,
    double* out_cert_ms,
    double* out_bf16_ms,
    std::string* err_out
) {
    if (M <= 0 || M > 64 || V_local <= 0) {
        if (err_out) *err_out = "invalid M or V_local (expected 1 <= M <= 64, V_local > 0)";
        return false;
    }
    const int K = kHiddenSize; // 5120
    const int vocab_off = 32320;
    std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * K);
    std::vector<__nv_bfloat16> h_W(static_cast<size_t>(V_local) * K);
    auto next_u32 = [](uint64_t& st) -> uint32_t {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        return static_cast<uint32_t>(st >> 32);
    };
    uint64_t rng = 0x1551C801ULL ^ (static_cast<uint64_t>(M) << 24) ^ static_cast<uint64_t>(V_local);
    for (auto& x : h_X) {
        const float v = (static_cast<float>(next_u32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.6f;
        x = __float2bfloat16(v);
    }
    for (auto& w : h_W) {
        const float v = (static_cast<float>(next_u32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
        w = __float2bfloat16(v);
    }
    // Inject strong sharp winners & close runners-up so both survivor pruning & tie/rescore are exercised
    for (int m = 0; m < M; ++m) {
        const int v_hot0 = (m * 97 + 13) % V_local;
        const int v_hot1 = (v_hot0 + 31) % V_local;
        for (int k = 0; k < 64; ++k) {
            h_X[static_cast<size_t>(m) * K + k] = __float2bfloat16(0.5f);
            h_W[static_cast<size_t>(v_hot0) * K + k] = __float2bfloat16(0.45f);
            h_W[static_cast<size_t>(v_hot1) * K + k] = __float2bfloat16(0.44f);
        }
    }

    std::vector<uint64_t> h_seeds(static_cast<size_t>(M));
    std::vector<uint64_t> h_pos(static_cast<size_t>(M));
    std::vector<float>    h_temps(static_cast<size_t>(M));
    const float t_mix[3] = {0.0f, 0.6f, 1.0f};
    for (int m = 0; m < M; ++m) {
        h_seeds[m] = 0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(m) * 1315423911ULL;
        h_pos[m]   = 256ULL + static_cast<uint64_t>(m * 5);
        h_temps[m] = (temperature < 0.0f) ? t_mix[m % 3] : temperature;
    }

    __nv_bfloat16* d_X = nullptr;
    __nv_bfloat16* d_W = nullptr;
    int8_t* d_Wi8 = nullptr;
    float* d_sc = nullptr;
    float* d_wn = nullptr;
    float* d_bd = nullptr;
    float* d_xnorm = nullptr;
    double* d_coarse = nullptr;
    unsigned long long* d_lb = nullptr;
    unsigned long long* d_sv = nullptr;
    int32_t* d_sids = nullptr;
    int32_t* d_nsurv = nullptr;
    uint64_t* d_seeds = nullptr;
    uint64_t* d_pos = nullptr;
    float* d_temps = nullptr;
    double* d_c_sc = nullptr;
    int32_t* d_c_id = nullptr;
    float* d_logits = nullptr;
    double* d_r_sc = nullptr;
    int32_t* d_r_id = nullptr;

    auto cleanup = [&]() {
        if (d_X) cudaFree(d_X);
        if (d_W) cudaFree(d_W);
        if (d_Wi8) cudaFree(d_Wi8);
        if (d_sc) cudaFree(d_sc);
        if (d_wn) cudaFree(d_wn);
        if (d_bd) cudaFree(d_bd);
        if (d_xnorm) cudaFree(d_xnorm);
        if (d_coarse) cudaFree(d_coarse);
        if (d_lb) cudaFree(d_lb);
        if (d_sv) cudaFree(d_sv);
        if (d_sids) cudaFree(d_sids);
        if (d_nsurv) cudaFree(d_nsurv);
        if (d_seeds) cudaFree(d_seeds);
        if (d_pos) cudaFree(d_pos);
        if (d_temps) cudaFree(d_temps);
        if (d_c_sc) cudaFree(d_c_sc);
        if (d_c_id) cudaFree(d_c_id);
        if (d_logits) cudaFree(d_logits);
        if (d_r_sc) cudaFree(d_r_sc);
        if (d_r_id) cudaFree(d_r_id);
    };

    const size_t coarse_elems = std::max<size_t>(
        static_cast<size_t>(64) * static_cast<size_t>(V_local),
        static_cast<size_t>(64) * 48u * 2u);
    if (!check_cuda(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)), "malloc d_X", err_out) ||
        !check_cuda(cudaMalloc(&d_W, h_W.size() * sizeof(__nv_bfloat16)), "malloc d_W", err_out) ||
        !check_cuda(cudaMalloc(&d_Wi8, static_cast<size_t>(V_local) * K * sizeof(int8_t)), "malloc d_Wi8", err_out) ||
        !check_cuda(cudaMalloc(&d_sc, static_cast<size_t>(V_local) * sizeof(float)), "malloc d_sc", err_out) ||
        !check_cuda(cudaMalloc(&d_wn, static_cast<size_t>(V_local) * sizeof(float)), "malloc d_wn", err_out) ||
        !check_cuda(cudaMalloc(&d_bd, static_cast<size_t>(V_local) * sizeof(float)), "malloc d_bd", err_out) ||
        !check_cuda(cudaMalloc(&d_xnorm, 64u * sizeof(float)), "malloc d_xnorm", err_out) ||
        !check_cuda(cudaMalloc(&d_coarse, coarse_elems * sizeof(double)), "malloc d_coarse", err_out) ||
        !check_cuda(cudaMalloc(&d_lb, 64u * sizeof(unsigned long long)), "malloc d_lb", err_out) ||
        !check_cuda(cudaMalloc(&d_sv, 64u * sizeof(unsigned long long)), "malloc d_sv", err_out) ||
        !check_cuda(cudaMalloc(&d_sids, static_cast<size_t>(16) * static_cast<size_t>(V_local) * sizeof(int32_t)), "malloc d_sids", err_out) ||
        !check_cuda(cudaMalloc(&d_nsurv, 64u * sizeof(int32_t)), "malloc d_nsurv", err_out) ||
        !check_cuda(cudaMalloc(&d_seeds, static_cast<size_t>(M) * sizeof(uint64_t)), "malloc d_seeds", err_out) ||
        !check_cuda(cudaMalloc(&d_pos, static_cast<size_t>(M) * sizeof(uint64_t)), "malloc d_pos", err_out) ||
        !check_cuda(cudaMalloc(&d_temps, static_cast<size_t>(M) * sizeof(float)), "malloc d_temps", err_out) ||
        !check_cuda(cudaMalloc(&d_c_sc, static_cast<size_t>(M) * sizeof(double)), "malloc d_c_sc", err_out) ||
        !check_cuda(cudaMalloc(&d_c_id, static_cast<size_t>(M) * sizeof(int32_t)), "malloc d_c_id", err_out) ||
        !check_cuda(cudaMalloc(&d_logits, static_cast<size_t>(M) * static_cast<size_t>(V_local) * sizeof(float)), "malloc d_logits", err_out) ||
        !check_cuda(cudaMalloc(&d_r_sc, static_cast<size_t>(M) * sizeof(double)), "malloc d_r_sc", err_out) ||
        !check_cuda(cudaMalloc(&d_r_id, static_cast<size_t>(M) * sizeof(int32_t)), "malloc d_r_id", err_out)) {
        cleanup();
        return false;
    }

    if (!check_cuda(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D X", err_out) ||
        !check_cuda(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D W", err_out) ||
        !check_cuda(cudaMemcpy(d_seeds, h_seeds.data(), static_cast<size_t>(M) * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D seeds", err_out) ||
        !check_cuda(cudaMemcpy(d_pos, h_pos.data(), static_cast<size_t>(M) * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D pos", err_out) ||
        !check_cuda(cudaMemcpy(d_temps, h_temps.data(), static_cast<size_t>(M) * sizeof(float), cudaMemcpyHostToDevice), "H2D temps", err_out)) {
        cleanup();
        return false;
    }

    rt_cert_int8_build_kernel<<<V_local, 256>>>(d_W, d_Wi8, d_sc, d_wn, d_bd, V_local, K);
    CertInt8HeadView ch{};
    ch.w_int8       = d_Wi8;
    ch.row_scale    = d_sc;
    ch.row_wnorm    = d_wn;
    ch.row_bound    = d_bd;
    ch.vocab_local  = V_local;
    ch.vocab_offset = vocab_off;
    ch.hidden_size  = K;

    if (!check_cuda(launch_rt_cert_int8_lmhead_pass1(
            d_X, ch, d_xnorm, d_seeds, d_pos, d_temps,
            d_coarse, d_lb, d_sv, d_nsurv, M, V_local, K, vocab_off, 0),
            "debug cert_int8 pass1", err_out) ||
        !check_cuda(launch_rt_cert_int8_lmhead_rescore(
            d_X, d_W, ch, d_xnorm, d_sv, d_seeds, d_pos, d_temps,
            d_coarse, d_lb, d_sids, d_nsurv, d_c_sc, d_c_id, M, V_local, K, vocab_off, 0),
            "debug cert_int8 rescore", err_out)) {
        cleanup();
        return false;
    }

    if (!check_cuda(launch_linear_dense<false, 0>(
                        d_X, d_W, ds41::pack::DTYPE_BF16, d_logits, M, V_local, K, 1.0f, nullptr, 0),
                    "debug cert_int8 ref dense", err_out)) {
        cleanup();
        return false;
    }
    rt_lm_head_local_argmax_kernel<<<M, 256>>>(
        d_logits, d_seeds, d_pos, d_temps, d_r_sc, d_r_id, M, V_local, vocab_off);
    if (!check_cuda(cudaPeekAtLastError(), "debug cert_int8 ref argmax", err_out)) {
        cleanup();
        return false;
    }

    if (!check_cuda(cudaDeviceSynchronize(), "sync cert_int8 parity", err_out)) {
        cleanup();
        return false;
    }

    std::vector<double> h_c_sc(static_cast<size_t>(M)), h_r_sc(static_cast<size_t>(M));
    std::vector<int32_t> h_c_id(static_cast<size_t>(M)), h_r_id(static_cast<size_t>(M));
    if (!check_cuda(cudaMemcpy(h_c_sc.data(), d_c_sc, static_cast<size_t>(M) * sizeof(double), cudaMemcpyDeviceToHost), "D2H c_sc", err_out) ||
        !check_cuda(cudaMemcpy(h_c_id.data(), d_c_id, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H c_id", err_out) ||
        !check_cuda(cudaMemcpy(h_r_sc.data(), d_r_sc, static_cast<size_t>(M) * sizeof(double), cudaMemcpyDeviceToHost), "D2H r_sc", err_out) ||
        !check_cuda(cudaMemcpy(h_r_id.data(), d_r_id, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H r_id", err_out)) {
        cleanup();
        return false;
    }

    for (int m = 0; m < M; ++m) {
        if (h_c_id[m] != h_r_id[m] ||
            std::memcmp(&h_c_sc[m], &h_r_sc[m], sizeof(double)) != 0) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "cert_int8 M=%d V=%d row=%d mismatch: cert=(id=%d, sc=%.15g) ref=(id=%d, sc=%.15g)",
                          M, V_local, m, h_c_id[m], h_c_sc[m], h_r_id[m], h_r_sc[m]);
            if (err_out) *err_out = buf;
            cleanup();
            return false;
        }
    }

    if (out_cert_ms != nullptr || out_bf16_ms != nullptr) {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (!check_cuda(cudaEventCreate(&ev0), "create ev0", err_out) ||
            !check_cuda(cudaEventCreate(&ev1), "create ev1", err_out)) {
            if (ev0) cudaEventDestroy(ev0);
            if (ev1) cudaEventDestroy(ev1);
            cleanup();
            return false;
        }
        constexpr int kWarm = 4, kIters = 12;
        for (int w = 0; w < kWarm; ++w) {
            if (!check_cuda(launch_rt_cert_int8_lmhead_pass1(
                    d_X, ch, d_xnorm, d_seeds, d_pos, d_temps,
                    d_coarse, d_lb, d_sv, d_nsurv, M, V_local, K, vocab_off, 0),
                    "debug cert_int8 warm pass1", err_out) ||
                !check_cuda(launch_rt_cert_int8_lmhead_rescore(
                    d_X, d_W, ch, d_xnorm, d_sv, d_seeds, d_pos, d_temps,
                    d_coarse, d_lb, d_sids, d_nsurv, d_c_sc, d_c_id, M, V_local, K, vocab_off, 0),
                    "debug cert_int8 warm rescore", err_out)) {
                cudaEventDestroy(ev0); cudaEventDestroy(ev1);
                cleanup();
                return false;
            }
        }
        if (!check_cuda(cudaDeviceSynchronize(), "debug cert_int8 warm sync", err_out) ||
            !check_cuda(cudaEventRecord(ev0), "debug cert_int8 ev0", err_out)) {
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            cleanup();
            return false;
        }
        for (int it = 0; it < kIters; ++it) {
            if (!check_cuda(launch_rt_cert_int8_lmhead_pass1(
                    d_X, ch, d_xnorm, d_seeds, d_pos, d_temps,
                    d_coarse, d_lb, d_sv, d_nsurv, M, V_local, K, vocab_off, 0),
                    "debug cert_int8 bench pass1", err_out) ||
                !check_cuda(launch_rt_cert_int8_lmhead_rescore(
                    d_X, d_W, ch, d_xnorm, d_sv, d_seeds, d_pos, d_temps,
                    d_coarse, d_lb, d_sids, d_nsurv, d_c_sc, d_c_id, M, V_local, K, vocab_off, 0),
                    "debug cert_int8 bench rescore", err_out)) {
                cudaEventDestroy(ev0); cudaEventDestroy(ev1);
                cleanup();
                return false;
            }
        }
        if (!check_cuda(cudaEventRecord(ev1), "debug cert_int8 ev1", err_out) ||
            !check_cuda(cudaEventSynchronize(ev1), "debug cert_int8 sync ev1", err_out)) {
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            cleanup();
            return false;
        }
        float ms_c = 0.0f;
        if (!check_cuda(cudaEventElapsedTime(&ms_c, ev0, ev1), "debug cert_int8 elapsed", err_out)) {
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            cleanup();
            return false;
        }
        if (out_cert_ms) *out_cert_ms = static_cast<double>(ms_c) / kIters;

        for (int w = 0; w < kWarm; ++w) {
            if (!check_cuda(launch_linear_dense<false, 0>(
                                d_X, d_W, ds41::pack::DTYPE_BF16, d_logits, M, V_local, K, 1.0f, nullptr, 0),
                            "debug cert_int8 bf16 warm dense", err_out)) {
                cudaEventDestroy(ev0); cudaEventDestroy(ev1);
                cleanup();
                return false;
            }
            rt_lm_head_local_argmax_kernel<<<M, 256>>>(
                d_logits, d_seeds, d_pos, d_temps, d_r_sc, d_r_id, M, V_local, vocab_off);
            if (!check_cuda(cudaPeekAtLastError(), "debug cert_int8 bf16 warm argmax", err_out)) {
                cudaEventDestroy(ev0); cudaEventDestroy(ev1);
                cleanup();
                return false;
            }
        }
        if (!check_cuda(cudaDeviceSynchronize(), "debug cert_int8 bf16 warm sync", err_out) ||
            !check_cuda(cudaEventRecord(ev0), "debug cert_int8 bf16 ev0", err_out)) {
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            cleanup();
            return false;
        }
        for (int it = 0; it < kIters; ++it) {
            if (!check_cuda(launch_linear_dense<false, 0>(
                                d_X, d_W, ds41::pack::DTYPE_BF16, d_logits, M, V_local, K, 1.0f, nullptr, 0),
                            "debug cert_int8 bf16 bench dense", err_out)) {
                cudaEventDestroy(ev0); cudaEventDestroy(ev1);
                cleanup();
                return false;
            }
            rt_lm_head_local_argmax_kernel<<<M, 256>>>(
                d_logits, d_seeds, d_pos, d_temps, d_r_sc, d_r_id, M, V_local, vocab_off);
            if (!check_cuda(cudaPeekAtLastError(), "debug cert_int8 bf16 bench argmax", err_out)) {
                cudaEventDestroy(ev0); cudaEventDestroy(ev1);
                cleanup();
                return false;
            }
        }
        if (!check_cuda(cudaEventRecord(ev1), "debug cert_int8 bf16 ev1", err_out) ||
            !check_cuda(cudaEventSynchronize(ev1), "debug cert_int8 bf16 sync ev1", err_out)) {
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            cleanup();
            return false;
        }
        float ms_b = 0.0f;
        if (!check_cuda(cudaEventElapsedTime(&ms_b, ev0, ev1), "debug cert_int8 bf16 elapsed", err_out)) {
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            cleanup();
            return false;
        }
        if (out_bf16_ms) *out_bf16_ms = static_cast<double>(ms_b) / kIters;

        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }

    cleanup();
    return true;
}

static __global__ void p17c_l2_flush_kernel(uint32_t* buf, size_t n, uint32_t val) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        buf[i] = val + static_cast<uint32_t>(i);
    }
}

bool debug_verify_p17c_cert_head_gpu(
    int M,
    int V_local,
    float temperature,
    int mode,
    int dist_kind,
    int surv_cap_override,
    bool run_bench_cold_l2,
    bool test_cuda_graph,
    P17cCertBenchStats* out_stats,
    std::string* err_out
) {
    if (M <= 0 || M > ds41::conc_unify::kCertInt8ExtMaxM || V_local <= 0 || mode < 0 || mode > 6) {
        if (err_out) *err_out = "invalid args to debug_verify_p17c_cert_head_gpu";
        return false;
    }
    if ((dist_kind == 4 || dist_kind == 5) && V_local < 2) {
        if (err_out) *err_out = "quarantine dist_kind requires V_local >= 2";
        return false;
    }
    const int K = kHiddenSize; // 5120
    const int vocab_off = 32320;

    std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * K);
    std::vector<__nv_bfloat16> h_W(static_cast<size_t>(V_local) * K);
    auto next_u32 = [](uint64_t& st) -> uint32_t {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        return static_cast<uint32_t>(st >> 32);
    };
    auto rand_gauss = [&](uint64_t& st) -> float {
        // Box-Muller / CLT sum of 6 uniforms -> unit variance Gaussian
        float s = 0.0f;
        for (int i = 0; i < 6; ++i) {
            s += (static_cast<float>(next_u32(st) & 0xFFFFu) / 65536.0f) - 0.5f;
        }
        return s * 1.41421356f; // var = 6 * (1/12) * 2 = 1.0
    };

    uint64_t rng = 0x17C5A001ULL ^ (static_cast<uint64_t>(M) << 24)
                 ^ (static_cast<uint64_t>(dist_kind) << 16) ^ static_cast<uint64_t>(V_local);

    if (dist_kind == 2) {
        // Artificially flat: all vocab rows nearly identical -> logits within ~[0, 0.6]
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                h_X[static_cast<size_t>(m) * K + k] = __float2bfloat16(rand_gauss(rng) * 0.8f);
            }
        }
        std::vector<__nv_bfloat16> base_w(K);
        for (int k = 0; k < K; ++k) base_w[k] = __float2bfloat16(rand_gauss(rng) * 0.025f);
        for (int v = 0; v < V_local; ++v) {
            std::memcpy(h_W.data() + static_cast<size_t>(v) * K, base_w.data(), K * sizeof(__nv_bfloat16));
            // Tiny perturbation on 4 dims -> small spread across vocab
            for (int j = 0; j < 4; ++j) {
                const int col = (v * 7 + j * 13) % K;
                const float dv = ((next_u32(rng) & 1u) ? 0.015f : -0.015f);
                h_W[static_cast<size_t>(v) * K + col] = __float2bfloat16(__bfloat162float(base_w[col]) + dv);
            }
        }
    } else if (dist_kind == 3) {
        // Exact ties: multiple distinct rows have bit-identical weights!
        for (auto& x : h_X) x = __float2bfloat16(rand_gauss(rng) * 0.9f);
        for (auto& w : h_W) w = __float2bfloat16(rand_gauss(rng) * 0.025f);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < 64; ++k) h_X[static_cast<size_t>(m) * K + k] = __float2bfloat16(1.0f);
        }
        const int tie_rows[4] = {17 % V_local, 513 % V_local, (V_local / 2 + 11) % V_local, (V_local - 3) % V_local};
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < K; ++k) {
                h_W[static_cast<size_t>(tie_rows[r]) * K + k] = (k < 64) ? __float2bfloat16(0.35f) : __float2bfloat16(0.0f);
            }
        }
    } else if (dist_kind == 4) {
        // Numerical quarantine overflow test: finite-norm X, one vocab row whose BF16 dot product
        // overflows FP32 on rows 0 and M-1 (4.0 * 2^126 -> +inf), while interior rows stay finite!
        for (auto& x : h_X) x = __float2bfloat16(rand_gauss(rng) * 0.05f);
        for (auto& w : h_W) w = __float2bfloat16(rand_gauss(rng) * 0.025f);
        for (int m = 0; m < M; ++m) {
            const bool make_ov = (m == 0 || m == M - 1);
            h_X[static_cast<size_t>(m) * K + 0] = __float2bfloat16(make_ov ? 4.0f : 0.0f);
            for (int k = 1; k < 64; ++k) {
                h_X[static_cast<size_t>(m) * K + k] = __float2bfloat16(1.0f);
            }
        }
        const int v_ov = (V_local > 37) ? 37 : (V_local - 1);
        const int v_ok = (v_ov == 0) ? 1 : 0;
        for (int k = 0; k < K; ++k) {
            h_W[static_cast<size_t>(v_ov) * K + k] = __float2bfloat16(0.0f);
            h_W[static_cast<size_t>(v_ok) * K + k] = (k >= 1 && k < 64) ? __float2bfloat16(0.25f) : __float2bfloat16(0.0f);
        }
        // 2^126 (~8.507059e37) is exactly representable in BF16; 4.0 * 2^126 overflows FP32!
        h_W[static_cast<size_t>(v_ov) * K + 0] = __float2bfloat16(8.507059173023462e37f);
    } else if (dist_kind == 5) {
        // Cancellation-after-overflow regression: W[0]=-2^126 * X[0]=4 overflows K-step 0 to -inf,
        // while W[16]=+2^126 * X[16]=2 makes the quantized approximation finite (-1.7014e38, err~3.5e35)!
        for (auto& x : h_X) x = __float2bfloat16(rand_gauss(rng) * 0.05f);
        for (auto& w : h_W) w = __float2bfloat16(rand_gauss(rng) * 0.025f);
        for (int m = 0; m < M; ++m) {
            const bool make_ov = (m == 0 || m == M - 1);
            h_X[static_cast<size_t>(m) * K + 0]  = __float2bfloat16(make_ov ? 4.0f : 0.0f);
            h_X[static_cast<size_t>(m) * K + 16] = __float2bfloat16(make_ov ? 2.0f : 0.0f);
            for (int k = 1; k < 64; ++k) {
                if (k == 16) continue;
                h_X[static_cast<size_t>(m) * K + k] = __float2bfloat16(1.0f);
            }
        }
        const int v_ov = (V_local > 37) ? 37 : (V_local - 1);
        const int v_ok = (v_ov == 0) ? 1 : 0;
        for (int k = 0; k < K; ++k) {
            h_W[static_cast<size_t>(v_ov) * K + k] = __float2bfloat16(0.0f);
            h_W[static_cast<size_t>(v_ok) * K + k] = (k >= 1 && k < 64 && k != 16) ? __float2bfloat16(0.25f) : __float2bfloat16(0.0f);
        }
        h_W[static_cast<size_t>(v_ov) * K + 0]  = __float2bfloat16(-8.507059173023462e37f);
        h_W[static_cast<size_t>(v_ov) * K + 16] = __float2bfloat16(8.507059173023462e37f);
    } else {
        // Realistic LLM head scale: x ~ N(0, 1.0^2) (||x|| ~ 71), w ~ N(0, 0.03^2) (||w|| ~ 2.15)
        for (auto& x : h_X) x = __float2bfloat16(rand_gauss(rng) * 1.0f);
        for (auto& w : h_W) w = __float2bfloat16(rand_gauss(rng) * 0.03f);
        if (dist_kind == 0) {
            // Sharp (code-like): strong top-1 (~+22) and runner-up (~+14)
            for (int m = 0; m < M; ++m) {
                const int v0 = (m * 97 + 13) % V_local;
                const int v1 = (v0 + 31) % V_local;
                const int k0 = (m * 64) % (K - 64);
                for (int k = 0; k < 64; ++k) {
                    h_X[static_cast<size_t>(m) * K + k0 + k] = __float2bfloat16(1.25f);
                    h_W[static_cast<size_t>(v0) * K + k0 + k] = __float2bfloat16(0.28f);
                    h_W[static_cast<size_t>(v1) * K + k0 + k] = __float2bfloat16(0.18f);
                }
            }
        } else {
            // Realistic prose: top-1 ~ +16, top-5 ~ +13..+15, top-25 ~ +10..+12
            for (int m = 0; m < M; ++m) {
                const int k0 = (m * 64) % (K - 64);
                for (int k = 0; k < 64; ++k) {
                    h_X[static_cast<size_t>(m) * K + k0 + k] = __float2bfloat16(1.15f);
                }
                for (int rank = 0; rank < 20; ++rank) {
                    const int vr = (m * 131 + rank * 47 + 7) % V_local;
                    const float wval = (rank == 0) ? 0.22f : (rank < 5 ? (0.205f - 0.008f * rank) : (0.16f - 0.002f * rank));
                    for (int k = 0; k < 64; ++k) {
                        h_W[static_cast<size_t>(vr) * K + k0 + k] = __float2bfloat16(wval);
                    }
                }
            }
        }
    }

    std::vector<uint64_t> h_seeds(static_cast<size_t>(M));
    std::vector<uint64_t> h_pos(static_cast<size_t>(M));
    std::vector<float>    h_temps(static_cast<size_t>(M));
    const float t_mix[3] = {0.0f, 0.6f, 1.0f};
    for (int m = 0; m < M; ++m) {
        h_seeds[m] = 0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(m) * 1315423911ULL;
        h_pos[m]   = 512ULL + static_cast<uint64_t>(m * 7);
        h_temps[m] = (temperature < 0.0f) ? t_mix[m % 3] : temperature;
    }

    __nv_bfloat16* d_X = nullptr;
    __nv_bfloat16* d_W = nullptr;
    int8_t* d_Wi8 = nullptr;
    uint8_t* d_hi4_dec = nullptr;
    float* d_bd_hi4_dec = nullptr;
    float* d_sc = nullptr;
    float* d_wn = nullptr;
    float* d_bd = nullptr;
    float* d_xnorm = nullptr;
    double* d_coarse = nullptr;
    unsigned long long* d_lb = nullptr;
    unsigned long long* d_sv = nullptr;
    int32_t* d_sids = nullptr;
    int32_t* d_nsurv = nullptr;
    uint64_t* d_seeds = nullptr;
    uint64_t* d_pos = nullptr;
    float* d_temps = nullptr;
    double* d_c_sc = nullptr;
    int32_t* d_c_id = nullptr;
    float* d_logits = nullptr;
    double* d_r_sc = nullptr;
    int32_t* d_r_id = nullptr;
    uint32_t* d_flush = nullptr;
    cudaStream_t stream = nullptr;

    auto cleanup = [&]() {
        if (d_Wi8) ds41::cert_p17c::cuda::unregister_decoupled_hi4_plane(d_Wi8);
        if (stream) cudaStreamDestroy(stream);
        if (d_flush) cudaFree(d_flush);
        if (d_X) cudaFree(d_X);
        if (d_W) cudaFree(d_W);
        if (d_Wi8) cudaFree(d_Wi8);
        if (d_hi4_dec) cudaFree(d_hi4_dec);
        if (d_bd_hi4_dec) cudaFree(d_bd_hi4_dec);
        if (d_sc) cudaFree(d_sc);
        if (d_wn) cudaFree(d_wn);
        if (d_bd) cudaFree(d_bd);
        if (d_xnorm) cudaFree(d_xnorm);
        if (d_coarse) cudaFree(d_coarse);
        if (d_lb) cudaFree(d_lb);
        if (d_sv) cudaFree(d_sv);
        if (d_sids) cudaFree(d_sids);
        if (d_nsurv) cudaFree(d_nsurv);
        if (d_seeds) cudaFree(d_seeds);
        if (d_pos) cudaFree(d_pos);
        if (d_temps) cudaFree(d_temps);
        if (d_c_sc) cudaFree(d_c_sc);
        if (d_c_id) cudaFree(d_c_id);
        if (d_logits) cudaFree(d_logits);
        if (d_r_sc) cudaFree(d_r_sc);
        if (d_r_id) cudaFree(d_r_id);
    };

    constexpr size_t kCertBufM = static_cast<size_t>(ds41::conc_unify::kCertInt8ExtMaxM);
    const size_t coarse_elems = std::max<size_t>(
        kCertBufM * static_cast<size_t>(V_local),
        kCertBufM * 48u * 2u);
    const size_t flush_elems = run_bench_cold_l2 ? (48ULL * 1024ULL * 1024ULL / sizeof(uint32_t)) : 256ULL;
    if (!check_cuda(cudaStreamCreate(&stream), "create stream", err_out) ||
        !check_cuda(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)), "malloc d_X", err_out) ||
        !check_cuda(cudaMalloc(&d_W, h_W.size() * sizeof(__nv_bfloat16)), "malloc d_W", err_out) ||
        !check_cuda(cudaMalloc(&d_Wi8, static_cast<size_t>(V_local) * K * sizeof(int8_t)), "malloc d_Wi8", err_out) ||
        !check_cuda(cudaMalloc(&d_sc, static_cast<size_t>(V_local) * sizeof(float)), "malloc d_sc", err_out) ||
        !check_cuda(cudaMalloc(&d_wn, static_cast<size_t>(V_local) * sizeof(float)), "malloc d_wn", err_out) ||
        !check_cuda(cudaMalloc(&d_bd, static_cast<size_t>(V_local) * sizeof(float)), "malloc d_bd", err_out) ||
        !check_cuda(cudaMalloc(&d_xnorm, kCertBufM * sizeof(float)), "malloc d_xnorm", err_out) ||
        !check_cuda(cudaMalloc(&d_coarse, coarse_elems * sizeof(double)), "malloc d_coarse", err_out) ||
        !check_cuda(cudaMalloc(&d_lb, kCertBufM * sizeof(unsigned long long)), "malloc d_lb", err_out) ||
        !check_cuda(cudaMalloc(&d_sv, kCertBufM * sizeof(unsigned long long)), "malloc d_sv", err_out) ||
        !check_cuda(cudaMalloc(&d_sids, static_cast<size_t>(16) * static_cast<size_t>(V_local) * sizeof(int32_t)), "malloc d_sids", err_out) ||
        !check_cuda(cudaMalloc(&d_nsurv, kCertBufM * sizeof(int32_t)), "malloc d_nsurv", err_out) ||
        !check_cuda(cudaMalloc(&d_seeds, static_cast<size_t>(M) * sizeof(uint64_t)), "malloc d_seeds", err_out) ||
        !check_cuda(cudaMalloc(&d_pos, static_cast<size_t>(M) * sizeof(uint64_t)), "malloc d_pos", err_out) ||
        !check_cuda(cudaMalloc(&d_temps, static_cast<size_t>(M) * sizeof(float)), "malloc d_temps", err_out) ||
        !check_cuda(cudaMalloc(&d_c_sc, static_cast<size_t>(M) * sizeof(double)), "malloc d_c_sc", err_out) ||
        !check_cuda(cudaMalloc(&d_c_id, static_cast<size_t>(M) * sizeof(int32_t)), "malloc d_c_id", err_out) ||
        !check_cuda(cudaMalloc(&d_logits, static_cast<size_t>(M) * static_cast<size_t>(V_local) * sizeof(float)), "malloc d_logits", err_out) ||
        !check_cuda(cudaMalloc(&d_r_sc, static_cast<size_t>(M) * sizeof(double)), "malloc d_r_sc", err_out) ||
        !check_cuda(cudaMalloc(&d_r_id, static_cast<size_t>(M) * sizeof(int32_t)), "malloc d_r_id", err_out) ||
        !check_cuda(cudaMalloc(&d_flush, flush_elems * sizeof(uint32_t)), "malloc d_flush", err_out)) {
        cleanup();
        return false;
    }

    if (!check_cuda(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D X", err_out) ||
        !check_cuda(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D W", err_out) ||
        !check_cuda(cudaMemcpy(d_seeds, h_seeds.data(), static_cast<size_t>(M) * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D seeds", err_out) ||
        !check_cuda(cudaMemcpy(d_pos, h_pos.data(), static_cast<size_t>(M) * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D pos", err_out) ||
        !check_cuda(cudaMemcpy(d_temps, h_temps.data(), static_cast<size_t>(M) * sizeof(float), cudaMemcpyHostToDevice), "H2D temps", err_out)) {
        cleanup();
        return false;
    }

    const bool is_split       = (mode == 2 || mode == 3);
    const bool is_dec_hi4     = (mode == 4 || mode == 5);
    const bool use_wide_fused = (mode == 6);
    const bool force_legacy   = (mode == 0);
    const bool split_lo4      = (mode == 3);

    if (is_split) {
        ds41::cert_p17c::cuda::p17c_cert_split_nibble_build_from_bf16_kernel<<<V_local, 256, 0, stream>>>(
            d_W, reinterpret_cast<uint8_t*>(d_Wi8), d_sc, d_wn, d_bd, V_local, K);
    } else {
        rt_cert_int8_build_kernel<<<V_local, 256, 0, stream>>>(d_W, d_Wi8, d_sc, d_wn, d_bd, V_local, K);
        if (is_dec_hi4) {
            if (!check_cuda(cudaMalloc(&d_hi4_dec, static_cast<size_t>(V_local) * static_cast<size_t>(K >> 1)), "malloc d_hi4_dec", err_out) ||
                !check_cuda(cudaMalloc(&d_bd_hi4_dec, static_cast<size_t>(V_local) * sizeof(float)), "malloc d_bd_hi4_dec", err_out)) {
                cleanup();
                return false;
            }
            ds41::cert_p17c::cuda::p17c_cert_build_decoupled_hi4_from_bf16_kernel<<<V_local, 256, 0, stream>>>(
                d_W, d_sc, d_hi4_dec, d_bd_hi4_dec, V_local, K);
            ds41::cert_p17c::cuda::register_decoupled_hi4_plane(d_Wi8, {d_hi4_dec, d_bd_hi4_dec, V_local, K});
        }
    }

    // Scoped env override for decoupled hi4 test modes 4 and 5 (restored on return!)
    struct EnvRestoreGuard {
        const char* name;
        bool had = false;
        std::string prev;
        EnvRestoreGuard(const char* n, const char* val) : name(n) {
            if (const char* old = std::getenv(n)) { had = true; prev = old; }
            if (val) setenv(n, val, 1);
            else     unsetenv(n);
        }
        ~EnvRestoreGuard() {
            if (had) setenv(name, prev.c_str(), 1);
            else     unsetenv(name);
        }
    };
    EnvRestoreGuard eg_p17c("DS41_CERT_P17C", (mode == 0) ? "0" : "1");
    EnvRestoreGuard eg_hi4("DS41_CERT_HI4_LOW_M", is_dec_hi4 ? "1" : "0");
    EnvRestoreGuard eg_max("DS41_CERT_HI4_LOW_M_MAX_M", is_dec_hi4 ? "16" : nullptr);
    EnvRestoreGuard eg_ref("DS41_CERT_HI4_LOW_M_I8_REFINE", (mode == 5) ? "1" : "0");

    CertInt8HeadView ch{};
    ch.w_int8       = d_Wi8;
    ch.row_scale    = d_sc;
    ch.row_wnorm    = d_wn;
    ch.row_bound    = d_bd;
    ch.vocab_local  = V_local;
    ch.vocab_offset = vocab_off;
    ch.hidden_size  = K;
    ch.split_nibble = is_split;

    int recorded_pass1_variant = -1;
    auto run_cert_once = [&](cudaStream_t st) -> bool {
        if (!check_cuda(launch_rt_cert_int8_lmhead_pass1(
                d_X, ch, d_xnorm, d_seeds, d_pos, d_temps,
                d_coarse, d_lb, d_sv, d_nsurv, M, V_local, K, vocab_off,
                st, force_legacy, split_lo4, use_wide_fused, &recorded_pass1_variant), "debug p17c pass1", err_out)) {
            return false;
        }
        if (!check_cuda(launch_rt_cert_int8_lmhead_rescore(
                d_X, d_W, ch, d_xnorm, d_sv, d_seeds, d_pos, d_temps,
                d_coarse, d_lb, d_sids, d_nsurv, d_c_sc, d_c_id, M, V_local, K, vocab_off,
                st, force_legacy, split_lo4, surv_cap_override, use_wide_fused), "debug p17c rescore", err_out)) {
            return false;
        }
        return true;
    };

    // Exact BF16 MMA + full FP64 argmax reference
    if (!check_cuda(launch_linear_dense<false, 0>(
                        d_X, d_W, ds41::pack::DTYPE_BF16, d_logits, M, V_local, K, 1.0f, nullptr, stream),
                    "debug p17c ref dense", err_out)) {
        cleanup();
        return false;
    }
    rt_lm_head_local_argmax_kernel<<<M, 256, 0, stream>>>(
        d_logits, d_seeds, d_pos, d_temps, d_r_sc, d_r_id, M, V_local, vocab_off);
    if (!check_cuda(cudaPeekAtLastError(), "debug p17c ref argmax", err_out)) {
        cleanup();
        return false;
    }

    // Eager Pass 17C run
    if (!run_cert_once(stream)) {
        cleanup();
        return false;
    }
    if (!check_cuda(cudaStreamSynchronize(stream), "sync p17c eager", err_out)) {
        cleanup();
        return false;
    }

    std::vector<double> h_c_sc(M), h_r_sc(M);
    std::vector<int32_t> h_c_id(M), h_r_id(M);
    int32_t h_nsurv[4] = {0, 0, 0, 0};
    if (!check_cuda(cudaMemcpy(h_c_sc.data(), d_c_sc, static_cast<size_t>(M) * sizeof(double), cudaMemcpyDeviceToHost), "D2H p17c c_sc", err_out) ||
        !check_cuda(cudaMemcpy(h_c_id.data(), d_c_id, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H p17c c_id", err_out) ||
        !check_cuda(cudaMemcpy(h_r_sc.data(), d_r_sc, static_cast<size_t>(M) * sizeof(double), cudaMemcpyDeviceToHost), "D2H p17c r_sc", err_out) ||
        !check_cuda(cudaMemcpy(h_r_id.data(), d_r_id, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H p17c r_id", err_out) ||
        !check_cuda(cudaMemcpy(h_nsurv, d_nsurv, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H p17c nsurv", err_out)) {
        cleanup();
        return false;
    }

    for (int m = 0; m < M; ++m) {
        const bool ref_fault = ds41::numeric_guard::score_faulted(h_r_sc[m]);
        const bool got_fault = ds41::numeric_guard::score_faulted(h_c_sc[m]);
        const bool score_eq  = (std::memcmp(&h_c_sc[m], &h_r_sc[m], sizeof(double)) == 0);
        const bool mismatch  = ref_fault ? !(got_fault && score_eq) : (h_c_id[m] != h_r_id[m] || !score_eq);
        if (mismatch) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "p17c eager M=%d V=%d mode=%d dist=%d cap=%d row=%d mismatch: got=(id=%d, sc=%.17g) ref=(id=%d, sc=%.17g) nsurv=(%d,%d)",
                          M, V_local, mode, dist_kind, surv_cap_override, m,
                          h_c_id[m], h_c_sc[m], h_r_id[m], h_r_sc[m], h_nsurv[0], h_nsurv[1]);
            if (err_out) *err_out = buf;
            cleanup();
            return false;
        }
        if (dist_kind == 4 || dist_kind == 5) {
            const bool expect_fault = (m == 0 || m == M - 1);
            if (got_fault != expect_fault) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "p17c quarantine M=%d mode=%d row=%d expected fault=%d got=%d (sc=%.17g)",
                              M, mode, m, expect_fault ? 1 : 0, got_fault ? 1 : 0, h_c_sc[m]);
                if (err_out) *err_out = buf;
                cleanup();
                return false;
            }
        }
    }

    P17cCertBenchStats stats{};
    stats.n_surv_stage1 = h_nsurv[0];
    stats.n_surv_stage2 = (mode == 3 || mode == 5) ? h_nsurv[1] : h_nsurv[0];
    stats.pass1_variant = recorded_pass1_variant;

    // CUDA Graph capture + replay parity test
    if (test_cuda_graph) {
        cudaMemsetAsync(d_c_sc, 0, static_cast<size_t>(M) * sizeof(double), stream);
        cudaMemsetAsync(d_c_id, 0, static_cast<size_t>(M) * sizeof(int32_t), stream);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        if (!check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin graph capture", err_out)) {
            cleanup(); return false;
        }
        const bool cap_body_ok = run_cert_once(stream);
        if (!check_cuda(cudaStreamEndCapture(stream, &graph), "end graph capture", err_out) ||
            !cap_body_ok ||
            !check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graph instantiate", err_out)) {
            if (graph) cudaGraphDestroy(graph);
            cleanup(); return false;
        }
        // Replay twice to verify state reset inside graph (including n_surv[0..1], best_lb, seed_v!)
        for (int rep = 0; rep < 2; ++rep) {
            std::fill(h_c_sc.begin(), h_c_sc.end(), -1e300);
            std::fill(h_c_id.begin(), h_c_id.end(), -1);
            if (!check_cuda(cudaMemsetAsync(d_c_sc, 0, static_cast<size_t>(M) * sizeof(double), stream), "graph reset sc", err_out) ||
                !check_cuda(cudaMemsetAsync(d_c_id, 0, static_cast<size_t>(M) * sizeof(int32_t), stream), "graph reset id", err_out) ||
                !check_cuda(cudaGraphLaunch(exec, stream), "graph launch", err_out) ||
                !check_cuda(cudaStreamSynchronize(stream), "graph sync", err_out) ||
                !check_cuda(cudaMemcpy(h_c_sc.data(), d_c_sc, static_cast<size_t>(M) * sizeof(double), cudaMemcpyDeviceToHost), "graph D2H sc", err_out) ||
                !check_cuda(cudaMemcpy(h_c_id.data(), d_c_id, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost), "graph D2H id", err_out)) {
                cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cleanup(); return false;
            }
            for (int m = 0; m < M; ++m) {
                const bool ref_fault = ds41::numeric_guard::score_faulted(h_r_sc[m]);
                const bool got_fault = ds41::numeric_guard::score_faulted(h_c_sc[m]);
                const bool score_eq  = (std::memcmp(&h_c_sc[m], &h_r_sc[m], sizeof(double)) == 0);
                const bool mismatch  = ref_fault ? !(got_fault && score_eq) : (h_c_id[m] != h_r_id[m] || !score_eq);
                if (mismatch) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf),
                                  "p17c GRAPH rep=%d M=%d mode=%d row=%d mismatch: got=(id=%d, sc=%.17g) ref=(id=%d, sc=%.17g)",
                                  rep, M, mode, m, h_c_id[m], h_c_sc[m], h_r_id[m], h_r_sc[m]);
                    if (err_out) *err_out = buf;
                    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cleanup(); return false;
                }
            }
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        stats.graph_ok = true;
    }

    // Cold-L2 latency benchmark (48 MB L2 flush before every single timed iteration!)
    if (run_bench_cold_l2) {
        const int kWarm  = (dist_kind == 2) ? 2 : 5;
        const int kIters = (dist_kind == 2) ? 9 : 25;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (!check_cuda(cudaEventCreate(&ev0), "bench create ev0", err_out) ||
            !check_cuda(cudaEventCreate(&ev1), "bench create ev1", err_out)) {
            if (ev0) cudaEventDestroy(ev0);
            if (ev1) cudaEventDestroy(ev1);
            cleanup();
            return false;
        }
        for (int w = 0; w < kWarm; ++w) {
            p17c_l2_flush_kernel<<<256, 256, 0, stream>>>(d_flush, flush_elems, static_cast<uint32_t>(w));
            if (!run_cert_once(stream)) {
                cudaEventDestroy(ev0); cudaEventDestroy(ev1); cleanup(); return false;
            }
        }
        if (!check_cuda(cudaStreamSynchronize(stream), "bench warm sync", err_out)) {
            cudaEventDestroy(ev0); cudaEventDestroy(ev1); cleanup(); return false;
        }

        std::vector<double> times_ms;
        times_ms.reserve(kIters);
        for (int it = 0; it < kIters; ++it) {
            p17c_l2_flush_kernel<<<256, 256, 0, stream>>>(d_flush, flush_elems, static_cast<uint32_t>(100 + it));
            if (!check_cuda(cudaEventRecord(ev0, stream), "bench ev0", err_out) ||
                !run_cert_once(stream) ||
                !check_cuda(cudaEventRecord(ev1, stream), "bench ev1", err_out) ||
                !check_cuda(cudaEventSynchronize(ev1), "bench sync ev1", err_out)) {
                cudaEventDestroy(ev0); cudaEventDestroy(ev1); cleanup(); return false;
            }
            float ms = 0.0f;
            if (!check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "bench elapsed", err_out)) {
                cudaEventDestroy(ev0); cudaEventDestroy(ev1); cleanup(); return false;
            }
            times_ms.push_back(static_cast<double>(ms));
        }
        std::sort(times_ms.begin(), times_ms.end());
        stats.p50_ms = times_ms[kIters / 2];
        stats.p95_ms = times_ms[(kIters * 95) / 100];

        std::vector<double> bf16_ms;
        bf16_ms.reserve(11);
        for (int it = 0; it < 11; ++it) {
            p17c_l2_flush_kernel<<<256, 256, 0, stream>>>(d_flush, flush_elems, static_cast<uint32_t>(200 + it));
            if (!check_cuda(cudaEventRecord(ev0, stream), "bench bf16 ev0", err_out) ||
                !check_cuda(launch_linear_dense<false, 0>(
                                d_X, d_W, ds41::pack::DTYPE_BF16, d_logits, M, V_local, K, 1.0f, nullptr, stream),
                            "bench bf16 dense", err_out)) {
                cudaEventDestroy(ev0); cudaEventDestroy(ev1); cleanup(); return false;
            }
            rt_lm_head_local_argmax_kernel<<<M, 256, 0, stream>>>(
                d_logits, d_seeds, d_pos, d_temps, d_r_sc, d_r_id, M, V_local, vocab_off);
            if (!check_cuda(cudaPeekAtLastError(), "bench bf16 argmax", err_out) ||
                !check_cuda(cudaEventRecord(ev1, stream), "bench bf16 ev1", err_out) ||
                !check_cuda(cudaEventSynchronize(ev1), "bench bf16 sync ev1", err_out)) {
                cudaEventDestroy(ev0); cudaEventDestroy(ev1); cleanup(); return false;
            }
            float ms = 0.0f;
            if (!check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "bench bf16 elapsed", err_out)) {
                cudaEventDestroy(ev0); cudaEventDestroy(ev1); cleanup(); return false;
            }
            bf16_ms.push_back(static_cast<double>(ms));
        }
        std::sort(bf16_ms.begin(), bf16_ms.end());
        stats.bf16_p50_ms = bf16_ms[5];

        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }

    if (out_stats) *out_stats = stats;
    cleanup();
    return true;
}

bool debug_verify_fused_router_m8_parity_gpu(
    int M,
    std::string* err_out
) {
    if (M < 1 || M > 8) {
        if (err_out) *err_out = "invalid M (expected 1 <= M <= 8)";
        return false;
    }
    const int K = kHiddenSize; // 5120
    const int E = kNumRoutedExperts; // 384
    const int n_pairs = M * kTopK;

    std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * K);
    std::vector<__nv_bfloat16> h_W(static_cast<size_t>(E) * K);
    std::vector<float> h_bias(static_cast<size_t>(E));
    uint64_t rng = 0x1551F008ULL ^ (static_cast<uint64_t>(M) << 16);
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return static_cast<uint32_t>(rng >> 32);
    };
    for (auto& x : h_X) x = __float2bfloat16((static_cast<float>(next_u32() & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f);
    for (auto& w : h_W) w = __float2bfloat16((static_cast<float>(next_u32() & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f);
    for (auto& b : h_bias) b = (static_cast<float>(next_u32() & 0xFFFFu) / 32768.0f - 1.0f) * 0.1f;

    __nv_bfloat16 *d_X = nullptr, *d_W = nullptr;
    float *d_bias = nullptr;
    float *d_raw_f = nullptr, *d_raw_r = nullptr;
    int32_t *d_eids_f = nullptr, *d_eids_r = nullptr;
    float *d_rw_f = nullptr, *d_rw_r = nullptr;
    int32_t *d_aexp_f = nullptr, *d_aexp_r = nullptr;
    int32_t *d_eoff_f = nullptr, *d_eoff_r = nullptr;
    int32_t *d_erow_f = nullptr, *d_erow_r = nullptr;
    float *d_prw_f = nullptr, *d_prw_r = nullptr;
    int32_t *d_t2p_f = nullptr, *d_t2p_r = nullptr;
    uint8_t *d_pslot_f = nullptr, *d_pslot_r = nullptr;
    int32_t *d_nact_f = nullptr, *d_nact_r = nullptr;
    uint32_t *d_ctr_f = nullptr, *d_ctr_r = nullptr;

    auto cleanup = [&]() {
        auto fp = [](auto* p) { if (p) cudaFree(p); };
        fp(d_X); fp(d_W); fp(d_bias);
        fp(d_raw_f); fp(d_raw_r); fp(d_eids_f); fp(d_eids_r);
        fp(d_rw_f); fp(d_rw_r); fp(d_aexp_f); fp(d_aexp_r);
        fp(d_eoff_f); fp(d_eoff_r); fp(d_erow_f); fp(d_erow_r);
        fp(d_prw_f); fp(d_prw_r); fp(d_t2p_f); fp(d_t2p_r);
        fp(d_pslot_f); fp(d_pslot_r); fp(d_nact_f); fp(d_nact_r);
        fp(d_ctr_f); fp(d_ctr_r);
    };

    auto az = [&](auto** p, size_t n) -> bool {
        if (cudaMalloc(reinterpret_cast<void**>(p), n) != cudaSuccess) return false;
        return cudaMemset(*p, 0, n) == cudaSuccess;
    };
    if (!az(&d_X, h_X.size() * sizeof(__nv_bfloat16)) ||
        !az(&d_W, h_W.size() * sizeof(__nv_bfloat16)) ||
        !az(&d_bias, h_bias.size() * sizeof(float)) ||
        !az(&d_raw_f, static_cast<size_t>(M * E) * sizeof(float)) ||
        !az(&d_raw_r, static_cast<size_t>(M * E) * sizeof(float)) ||
        !az(&d_eids_f, static_cast<size_t>(n_pairs) * sizeof(int32_t)) ||
        !az(&d_eids_r, static_cast<size_t>(n_pairs) * sizeof(int32_t)) ||
        !az(&d_rw_f, static_cast<size_t>(n_pairs) * sizeof(float)) ||
        !az(&d_rw_r, static_cast<size_t>(n_pairs) * sizeof(float)) ||
        !az(&d_aexp_f, static_cast<size_t>(E) * sizeof(int32_t)) ||
        !az(&d_aexp_r, static_cast<size_t>(E) * sizeof(int32_t)) ||
        !az(&d_eoff_f, static_cast<size_t>(E + 1) * sizeof(int32_t)) ||
        !az(&d_eoff_r, static_cast<size_t>(E + 1) * sizeof(int32_t)) ||
        !az(&d_erow_f, static_cast<size_t>(n_pairs) * sizeof(int32_t)) ||
        !az(&d_erow_r, static_cast<size_t>(n_pairs) * sizeof(int32_t)) ||
        !az(&d_prw_f, static_cast<size_t>(n_pairs) * sizeof(float)) ||
        !az(&d_prw_r, static_cast<size_t>(n_pairs) * sizeof(float)) ||
        !az(&d_t2p_f, static_cast<size_t>(n_pairs) * sizeof(int32_t)) ||
        !az(&d_t2p_r, static_cast<size_t>(n_pairs) * sizeof(int32_t)) ||
        !az(&d_pslot_f, static_cast<size_t>(n_pairs) * sizeof(uint8_t)) ||
        !az(&d_pslot_r, static_cast<size_t>(n_pairs) * sizeof(uint8_t)) ||
        !az(&d_nact_f, sizeof(int32_t)) ||
        !az(&d_nact_r, sizeof(int32_t)) ||
        !az(&d_ctr_f, 32u * sizeof(uint32_t)) ||
        !az(&d_ctr_r, 32u * sizeof(uint32_t))) {
        if (err_out) *err_out = "cudaMalloc failed in verify_fused_router_m8";
        cleanup();
        return false;
    }

    cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice);

    // Fused 1-launch router GEMV + Top-6 + CSR
    const dim3 rgrid((E + 7) / 8, 1);
    const dim3 rblk(32, 8);
    if (M == 8) {
        rt_router_gemv_topk6_csr_fused_kernel<8, true><<<rgrid, rblk>>>(
            d_X, d_W, d_bias, ds41::pack::DTYPE_F32, d_raw_f, d_eids_f, d_rw_f,
            d_aexp_f, d_eoff_f, d_erow_f, d_prw_f, d_t2p_f, d_pslot_f, d_nact_f, d_ctr_f, M, K);
    } else if (M == 6) {
        rt_router_gemv_topk6_csr_fused_kernel<6, true><<<rgrid, rblk>>>(
            d_X, d_W, d_bias, ds41::pack::DTYPE_F32, d_raw_f, d_eids_f, d_rw_f,
            d_aexp_f, d_eoff_f, d_erow_f, d_prw_f, d_t2p_f, d_pslot_f, d_nact_f, d_ctr_f, M, K);
    } else if (M == 1) {
        rt_router_gemv_topk6_csr_fused_kernel<1, true><<<rgrid, rblk>>>(
            d_X, d_W, d_bias, ds41::pack::DTYPE_F32, d_raw_f, d_eids_f, d_rw_f,
            d_aexp_f, d_eoff_f, d_erow_f, d_prw_f, d_t2p_f, d_pslot_f, d_nact_f, d_ctr_f, M, K);
    } else {
        rt_router_gemv_topk6_csr_fused_kernel<8, false><<<rgrid, rblk>>>(
            d_X, d_W, d_bias, ds41::pack::DTYPE_F32, d_raw_f, d_eids_f, d_rw_f,
            d_aexp_f, d_eoff_f, d_erow_f, d_prw_f, d_t2p_f, d_pslot_f, d_nact_f, d_ctr_f, M, K);
    }

    // Reference unfused 3-launch path (identical GEMV K-order + canonical Top-6 + canonical CSR packer)
    dim3 g_ref((E + 3) / 4, 1);
    dim3 b_ref(32, 4);
    rt_linear_bf16_gemv_multi_kernel<false, 2, 8, false><<<g_ref, b_ref>>>(
        d_X, d_W, d_raw_r, M, E, K, 1.0f, nullptr);
    rt_router_topk6_canonical_kernel<<<M, 32>>>(
        d_raw_r, d_bias, ds41::pack::DTYPE_F32, d_eids_r, d_rw_r, M);
    rt_moe_pack_csr_kernel<<<1, 256>>>(
        d_eids_r, d_rw_r, M, d_aexp_r, d_eoff_r, d_erow_r, d_prw_r, d_t2p_r, d_pslot_r,
        d_nact_r, 0, nullptr, nullptr, nullptr, d_ctr_r);

    if (!check_cuda(cudaDeviceSynchronize(), "sync fused router parity", err_out)) {
        cleanup();
        return false;
    }

    auto cmp_bytes = [&](const void* df, const void* dr, size_t nbytes, const char* tag) -> bool {
        std::vector<uint8_t> hf(nbytes), hr(nbytes);
        cudaMemcpy(hf.data(), df, nbytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hr.data(), dr, nbytes, cudaMemcpyDeviceToHost);
        if (std::memcmp(hf.data(), hr.data(), nbytes) != 0) {
            if (err_out) *err_out = std::string("0-ULP mismatch in fused router M=") + std::to_string(M) + " field=" + tag;
            return false;
        }
        return true;
    };

    const bool ok =
        cmp_bytes(d_raw_f,   d_raw_r,   static_cast<size_t>(M * E) * sizeof(float),     "raw_scores") &&
        cmp_bytes(d_eids_f,  d_eids_r,  static_cast<size_t>(n_pairs) * sizeof(int32_t), "router_eids") &&
        cmp_bytes(d_rw_f,    d_rw_r,    static_cast<size_t>(n_pairs) * sizeof(float),   "router_rw") &&
        cmp_bytes(d_nact_f,  d_nact_r,  sizeof(int32_t),                                "num_active") &&
        cmp_bytes(d_aexp_f,  d_aexp_r,  static_cast<size_t>(E) * sizeof(int32_t),       "active_exp") &&
        cmp_bytes(d_eoff_f,  d_eoff_r,  static_cast<size_t>(E + 1) * sizeof(int32_t),   "expert_offs") &&
        cmp_bytes(d_erow_f,  d_erow_r,  static_cast<size_t>(n_pairs) * sizeof(int32_t), "expert_rows") &&
        cmp_bytes(d_prw_f,   d_prw_r,   static_cast<size_t>(n_pairs) * sizeof(float),   "pair_rw") &&
        cmp_bytes(d_t2p_f,   d_t2p_r,   static_cast<size_t>(n_pairs) * sizeof(int32_t), "tok_to_pairs") &&
        cmp_bytes(d_pslot_f, d_pslot_r, static_cast<size_t>(n_pairs) * sizeof(uint8_t), "pair_slot");

    cleanup();
    return ok;
}

