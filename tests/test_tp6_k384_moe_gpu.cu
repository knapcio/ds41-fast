// ============================================================================
// tests/test_tp6_k384_moe_gpu.cu — TP6 (I_rank = 2304 / 6 = 384) MoE W2 kernel
//                                  exactness on GB10 (sm_121a)
//
// The K=576 (TP4) W2 kernels are the trusted reference. A K=384 problem is
// embedded into a K=576 one by zero-padding K blocks 12..17 (FP8 activations and
// FP4 weights = +0, scales = 2^0). Those blocks only add exact +0 products to
// the FP32 accumulators, so every K=384 kernel must match the padded K=576 run
// bit for bit. Each K=384 kernel also runs with hybrid (1-bit / 2-bit / raw)
// W2 scale rows and must match its own raw-scale run bit for bit.
//
// Kernels covered (all INPLACE / combined into moe_out_f32):
//   prefill: rt_prefill_moe_w2_p13e_kernel, rt_prefill_moe_w2_c4_opt_kernel,
//            rt_moe_prefill_w2_c4_k128_kernel (M_TILE 64 and 128)
//   decode:  launch_decode_w2_fused_combine_p13c (M = 1 .. 96)
//
// Build (after `make lib-cuda`):
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude -Isrc \
//        -DDS41_CUDA_MALLOC_SLAB=1 -DDS41_USE_CUDART=1 tests/test_tp6_k384_moe_gpu.cu \
//        build/pack_vmm_loader.o build/ds41_glp.o build/rdma_direct4.o build/gpu_direct_ring.o \
//        -libverbs -lpthread -ldl -o build/test_tp6_k384_moe_gpu
// ============================================================================
#include "../src/ds41_tp4_runtime.cu"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define K384_CHECK_CUDA(expr)                                                         \
    do {                                                                               \
        cudaError_t e__ = (expr);                                                      \
        if (e__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__,      \
                         __LINE__, cudaGetErrorString(e__));                           \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define K384_CHECK(cond, msg)                                                         \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);         \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

namespace {

constexpr int kH      = ds41::kHiddenSize;       // 5120
constexpr int kE      = ds41::kNumRoutedExperts; // 384 expert ids
constexpr int kDistinct = 8;                     // distinct weight sets (expert e uses e % 8)
constexpr int kTopK   = ds41::kTopK;             // 6
constexpr int kK6     = 384;                     // TP6 I_rank
constexpr int kK4     = 576;                     // TP4 I_rank
constexpr int kB6     = kK6 / 32;                // 12 scale blocks
constexpr int kB4     = kK4 / 32;                // 18 scale blocks
constexpr int kMaxM   = 2112;
constexpr int kMaxPairs = kMaxM * kTopK;

uint32_t mix32(uint32_t h) {
    h ^= h >> 16; h *= 0x7feb352du;
    h ^= h >> 15; h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

// Finite, non-zero FP8 e4m3 values (same family as tests/test_p16b_w2_gpu.cu).
uint8_t fp8_val(uint32_t h) { return static_cast<uint8_t>((h & 0x80u) | (0x18u + (h & 0x2Fu))); }

// Hybrid UE8M0 row encoding identical to pack/ds41_pack.py::encode_scales_hybrid_py.
void encode_hybrid_rows(const std::vector<uint8_t>& raw, int rows, int cols,
                        std::vector<uint8_t>& blob, std::vector<uint32_t>& offs) {
    blob.clear();
    offs.assign(static_cast<size_t>(rows), 0u);
    const int b1 = (cols + 7) / 8, b2 = (cols + 3) / 4;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = raw.data() + static_cast<size_t>(r) * cols;
        uint8_t mn = row[0], mx = row[0];
        for (int c = 1; c < cols; ++c) { mn = std::min(mn, row[c]); mx = std::max(mx, row[c]); }
        offs[static_cast<size_t>(r)] = static_cast<uint32_t>(blob.size());
        const int span = mx - mn;
        if (span <= 1) {
            blob.push_back(1); blob.push_back(mn);
            std::vector<uint8_t> bits(static_cast<size_t>(b1), 0);
            for (int c = 0; c < cols; ++c) if (row[c] != mn) bits[static_cast<size_t>(c >> 3)] |= static_cast<uint8_t>(1u << (c & 7));
            blob.insert(blob.end(), bits.begin(), bits.end());
        } else if (span <= 3) {
            blob.push_back(2); blob.push_back(mn);
            std::vector<uint8_t> bits(static_cast<size_t>(b2), 0);
            for (int c = 0; c < cols; ++c) bits[static_cast<size_t>(c >> 2)] |= static_cast<uint8_t>((row[c] - mn) << ((c & 3) * 2));
            blob.insert(blob.end(), bits.begin(), bits.end());
        } else {
            blob.push_back(0);
            blob.insert(blob.end(), row, row + cols);
        }
    }
}

template <class T>
T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    K384_CHECK_CUDA(cudaMalloc(&d, std::max<size_t>(1, v.size()) * sizeof(T)));
    if (!v.empty()) K384_CHECK_CUDA(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

struct WeightSet {
    // device expert pointer tables [kE]
    const uint8_t* const* w2 = nullptr;
    const uint8_t* const* s2 = nullptr;
    const uint32_t* const* s2_offs = nullptr; // nullptr -> raw [H, K_BLKS] scales
};

struct Fixture {
    WeightSet w6_raw, w6_hyb, w4_pad;
    uint8_t *d_act6 = nullptr, *d_asc6 = nullptr, *d_act4 = nullptr, *d_asc4 = nullptr;
    int32_t *d_rows = nullptr, *d_offs = nullptr, *d_act_exp = nullptr, *d_num_active = nullptr;
    int32_t *d_tile_ei = nullptr, *d_tile_moff = nullptr, *d_num_tiles = nullptr;
    uint8_t* d_slot = nullptr;
    float *d_out = nullptr, *d_band = nullptr;
    uint32_t *d_ticket = nullptr, *d_work = nullptr;
    std::vector<int32_t> h_offs, h_act, h_rows;
    std::vector<uint8_t> h_slots;
    int n_active = 0;
    int sm_count = 0;

    static WeightSet make_table(const std::vector<const uint8_t*>& w, const std::vector<const uint8_t*>& s,
                                const std::vector<const uint32_t*>* o) {
        std::vector<const uint8_t*> tw(kE), ts(kE);
        std::vector<const uint32_t*> to(kE);
        for (int e = 0; e < kE; ++e) {
            tw[static_cast<size_t>(e)] = w[static_cast<size_t>(e % kDistinct)];
            ts[static_cast<size_t>(e)] = s[static_cast<size_t>(e % kDistinct)];
            if (o) to[static_cast<size_t>(e)] = (*o)[static_cast<size_t>(e % kDistinct)];
        }
        WeightSet ws;
        ws.w2 = upload(tw);
        ws.s2 = upload(ts);
        ws.s2_offs = o ? upload(to) : nullptr;
        return ws;
    }

    void init() {
        K384_CHECK_CUDA(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
        std::vector<const uint8_t*> w6(kDistinct), s6(kDistinct), sh6(kDistinct), w4(kDistinct), s4(kDistinct);
        std::vector<const uint32_t*> o6(kDistinct);
        for (int d = 0; d < kDistinct; ++d) {
            std::vector<uint8_t> w6h(static_cast<size_t>(kH) * (kK6 / 2));
            std::vector<uint8_t> w4h(static_cast<size_t>(kH) * (kK4 / 2), 0);
            std::vector<uint8_t> s6h(static_cast<size_t>(kH) * kB6);
            std::vector<uint8_t> s4h(static_cast<size_t>(kH) * kB4, 127);
            for (int n = 0; n < kH; ++n) {
                for (int k = 0; k < kK6 / 2; ++k) {
                    const uint8_t v = static_cast<uint8_t>(mix32(static_cast<uint32_t>((d * kH + n) * 1000 + k) ^ 0x1234567u));
                    w6h[static_cast<size_t>(n) * (kK6 / 2) + k] = v;
                    w4h[static_cast<size_t>(n) * (kK4 / 2) + k] = v; // K blocks 12..17 stay +0
                }
                // Row n % 3 selects 1-bit (span 1), 2-bit (span 3) or raw (span 7) hybrid rows.
                const uint32_t mask = (n % 3 == 0) ? 1u : ((n % 3 == 1) ? 3u : 7u);
                const uint8_t base = static_cast<uint8_t>(119 + (n % 5));
                for (int b = 0; b < kB6; ++b) {
                    const uint8_t sc = static_cast<uint8_t>(base + (mix32(static_cast<uint32_t>((d * kH + n) * 64 + b) ^ 0xABCDEFu) & mask));
                    s6h[static_cast<size_t>(n) * kB6 + b] = sc;
                    s4h[static_cast<size_t>(n) * kB4 + b] = sc; // blocks 12..17 = 2^0
                }
            }
            std::vector<uint8_t> blob; std::vector<uint32_t> offs;
            encode_hybrid_rows(s6h, kH, kB6, blob, offs);
            w6[static_cast<size_t>(d)] = upload(w6h);
            s6[static_cast<size_t>(d)] = upload(s6h);
            sh6[static_cast<size_t>(d)] = upload(blob);
            o6[static_cast<size_t>(d)] = upload(offs);
            w4[static_cast<size_t>(d)] = upload(w4h);
            s4[static_cast<size_t>(d)] = upload(s4h);
        }
        w6_raw = make_table(w6, s6, nullptr);
        w6_hyb = make_table(w6, sh6, &o6);
        w4_pad = make_table(w4, s4, nullptr);

        std::vector<uint8_t> a6(static_cast<size_t>(kMaxPairs) * kK6), a4(static_cast<size_t>(kMaxPairs) * kK4, 0);
        std::vector<uint8_t> c6(static_cast<size_t>(kMaxPairs) * kB6), c4(static_cast<size_t>(kMaxPairs) * kB4, 127);
        for (int p = 0; p < kMaxPairs; ++p) {
            for (int k = 0; k < kK6; ++k) {
                const uint8_t v = fp8_val(mix32(static_cast<uint32_t>(p * kK6 + k) ^ 0x789ABCDEu));
                a6[static_cast<size_t>(p) * kK6 + k] = v;
                a4[static_cast<size_t>(p) * kK4 + k] = v;
            }
            for (int b = 0; b < kB6; ++b) {
                const uint8_t sc = static_cast<uint8_t>(122 + (mix32(static_cast<uint32_t>(p * 32 + b) ^ 0x89ABCDEFu) & 7u));
                c6[static_cast<size_t>(p) * kB6 + b] = sc;
                c4[static_cast<size_t>(p) * kB4 + b] = sc;
            }
        }
        d_act6 = upload(a6); d_asc6 = upload(c6);
        d_act4 = upload(a4); d_asc4 = upload(c4);

        K384_CHECK_CUDA(cudaMalloc(&d_rows, kMaxPairs * sizeof(int32_t)));
        K384_CHECK_CUDA(cudaMalloc(&d_slot, kMaxPairs * sizeof(uint8_t)));
        K384_CHECK_CUDA(cudaMalloc(&d_offs, (kE + 1) * sizeof(int32_t)));
        K384_CHECK_CUDA(cudaMalloc(&d_act_exp, kE * sizeof(int32_t)));
        K384_CHECK_CUDA(cudaMalloc(&d_num_active, sizeof(int32_t)));
        K384_CHECK_CUDA(cudaMalloc(&d_tile_ei, 8192 * sizeof(int32_t)));
        K384_CHECK_CUDA(cudaMalloc(&d_tile_moff, 8192 * sizeof(int32_t)));
        K384_CHECK_CUDA(cudaMalloc(&d_num_tiles, sizeof(int32_t)));
        K384_CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(kMaxM) * kH * sizeof(float)));
        K384_CHECK_CUDA(cudaMalloc(&d_band, static_cast<size_t>(kMaxM) * kH * sizeof(float)));
        K384_CHECK_CUDA(cudaMalloc(&d_ticket, static_cast<size_t>(kMaxM) * kH * sizeof(uint32_t)));
        K384_CHECK_CUDA(cudaMalloc(&d_work, 64 * sizeof(uint32_t)));
    }

    // Random distinct top-6 routing for M tokens, sorted CSR + tile queue of `tile_m` rows.
    void build_csr(int M, int tile_m, uint32_t seed) {
        std::mt19937 rng(seed);
        std::vector<std::vector<std::pair<int32_t, uint8_t>>> lists(kE);
        for (int t = 0; t < M; ++t) {
            int picked[kTopK]; int cnt = 0;
            while (cnt < kTopK) {
                const int e = static_cast<int>(rng() % kE);
                bool dup = false;
                for (int j = 0; j < cnt; ++j) dup = dup || (picked[j] == e);
                if (!dup) picked[cnt++] = e;
            }
            std::sort(picked, picked + kTopK);
            for (int s = 0; s < kTopK; ++s) lists[static_cast<size_t>(picked[s])].push_back({t, static_cast<uint8_t>(s)});
        }
        h_offs.assign(kE + 1, 0); h_act.assign(kE, 0); h_rows.clear(); h_slots.clear();
        std::vector<int32_t> tei, tmoff;
        int ei = 0;
        for (int e = 0; e < kE; ++e) {
            if (lists[static_cast<size_t>(e)].empty()) continue;
            h_act[static_cast<size_t>(ei)] = e;
            h_offs[static_cast<size_t>(ei)] = static_cast<int32_t>(h_rows.size());
            for (auto& kv : lists[static_cast<size_t>(e)]) { h_rows.push_back(kv.first); h_slots.push_back(kv.second); }
            for (int mo = 0; mo < static_cast<int>(lists[static_cast<size_t>(e)].size()); mo += tile_m) {
                tei.push_back(ei); tmoff.push_back(mo);
            }
            ++ei;
        }
        n_active = ei;
        for (int j = ei; j <= kE; ++j) h_offs[static_cast<size_t>(j)] = static_cast<int32_t>(h_rows.size());
        const int nt = static_cast<int>(tei.size());
        K384_CHECK(nt <= 8192, "tile queue overflow");
        K384_CHECK_CUDA(cudaMemcpy(d_offs, h_offs.data(), (kE + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        K384_CHECK_CUDA(cudaMemcpy(d_act_exp, h_act.data(), kE * sizeof(int32_t), cudaMemcpyHostToDevice));
        K384_CHECK_CUDA(cudaMemcpy(d_num_active, &n_active, sizeof(int32_t), cudaMemcpyHostToDevice));
        K384_CHECK_CUDA(cudaMemcpy(d_rows, h_rows.data(), h_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        K384_CHECK_CUDA(cudaMemcpy(d_slot, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
        K384_CHECK_CUDA(cudaMemcpy(d_tile_ei, tei.data(), tei.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        K384_CHECK_CUDA(cudaMemcpy(d_tile_moff, tmoff.data(), tmoff.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        K384_CHECK_CUDA(cudaMemcpy(d_num_tiles, &nt, sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    void reset(int M) {
        K384_CHECK_CUDA(cudaMemset(d_out, 0, static_cast<size_t>(M) * kH * sizeof(float)));
        K384_CHECK_CUDA(cudaMemset(d_ticket, 0, static_cast<size_t>(kMaxM) * kH * sizeof(uint32_t)));
        K384_CHECK_CUDA(cudaMemset(d_work, 0, 64 * sizeof(uint32_t)));
    }

    std::vector<float> fetch(int M) {
        K384_CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h(static_cast<size_t>(M) * kH);
        K384_CHECK_CUDA(cudaMemcpy(h.data(), d_out, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return h;
    }
};

size_t count_bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ? 1u : 0u;
    return n;
}

bool nonzero(const std::vector<float>& a) {
    for (float v : a) if (v != 0.0f) return true;
    return false;
}

// ---------------------------------------------------------------------------
// Prefill W2 kernels (INPLACE into moe_out_f32, single band covering all of H)
// ---------------------------------------------------------------------------
enum class PrefillKernel { P13E, C4_OPT, K128 };

const char* name_of(PrefillKernel k) {
    return k == PrefillKernel::P13E ? "p13e" : (k == PrefillKernel::C4_OPT ? "c4_opt" : "c4_k128");
}

template <PrefillKernel KER, int M_TILE, int KD>
void launch_prefill(Fixture& f, const uint8_t* act, const uint8_t* asc, const WeightSet& ws) {
    constexpr int smem = (M_TILE == 64) ? 49152 : 65536;
    const int nt256 = kH / 256;
    if constexpr (KER == PrefillKernel::P13E) {
        K384_CHECK_CUDA(cudaFuncSetAttribute(ds41::runtime::rt_prefill_moe_w2_p13e_kernel<M_TILE, true, KD>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        ds41::runtime::rt_prefill_moe_w2_p13e_kernel<M_TILE, true, KD><<<f.sm_count, 512, smem>>>(act, asc, f.d_rows, f.d_slot, f.d_offs, f.d_act_exp,
            f.d_tile_ei, f.d_tile_moff, f.d_num_tiles, ws.w2, ws.s2, ws.s2_offs,
            nullptr, f.d_band, f.d_ticket, f.d_out, f.d_work, kH, 0, nt256, kH, 0, false);
    } else if constexpr (KER == PrefillKernel::C4_OPT) {
        K384_CHECK_CUDA(cudaFuncSetAttribute(ds41::runtime::rt_prefill_moe_w2_c4_opt_kernel<M_TILE, true, KD>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        ds41::runtime::rt_prefill_moe_w2_c4_opt_kernel<M_TILE, true, KD><<<f.sm_count, 512, smem>>>(act, asc, f.d_rows, f.d_slot, f.d_offs, f.d_act_exp,
            f.d_tile_ei, f.d_tile_moff, f.d_num_tiles, ws.w2, ws.s2, ws.s2_offs,
            nullptr, f.d_band, f.d_ticket, f.d_out, f.d_work, kH, 0, nt256, kH, 0, false);
    } else {
        // c4_k128 combines through the L2 band (ticket order) into moe_out_f32.
        K384_CHECK_CUDA(cudaFuncSetAttribute(ds41::runtime::rt_moe_prefill_w2_c4_k128_kernel<M_TILE, KD>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        ds41::runtime::rt_moe_prefill_w2_c4_k128_kernel<M_TILE, KD><<<f.sm_count, 512, smem>>>(act, asc, f.d_rows, f.d_slot, f.d_offs, f.d_act_exp,
            f.d_tile_ei, f.d_tile_moff, f.d_num_tiles, ws.w2, ws.s2, ws.s2_offs,
            nullptr, f.d_band, f.d_ticket, f.d_out, f.d_work, kH, 0, nt256, kH, 0, false);
    }
    K384_CHECK_CUDA(cudaGetLastError());
}

template <PrefillKernel KER, int M_TILE>
void check_prefill(Fixture& f, int M) {
    f.build_csr(M, M_TILE, 1000u + static_cast<uint32_t>(M));
    f.reset(M); launch_prefill<KER, M_TILE, kK4>(f, f.d_act4, f.d_asc4, f.w4_pad);
    const auto ref = f.fetch(M);
    f.reset(M); launch_prefill<KER, M_TILE, kK6>(f, f.d_act6, f.d_asc6, f.w6_raw);
    const auto raw = f.fetch(M);
    f.reset(M); launch_prefill<KER, M_TILE, kK6>(f, f.d_act6, f.d_asc6, f.w6_hyb);
    const auto hyb = f.fetch(M);
    const size_t d_raw = count_bit_diffs(ref, raw), d_hyb = count_bit_diffs(raw, hyb);
    std::printf("  %-8s M_TILE=%3d M=%4d: K384 raw vs padded K576 = %zu bit diffs, hybrid vs raw = %zu\n",
                name_of(KER), M_TILE, M, d_raw, d_hyb);
    K384_CHECK(nonzero(ref), "reference output is all zero");
    K384_CHECK(d_raw == 0, "K=384 prefill W2 differs from zero-padded K=576 reference");
    K384_CHECK(d_hyb == 0, "K=384 prefill W2 hybrid scales differ from raw scales");
}

// ---------------------------------------------------------------------------
// Decode fused W2 + combine (p13c)
// ---------------------------------------------------------------------------
void check_decode(Fixture& f, int M) {
    f.build_csr(M, 128, 2000u + static_cast<uint32_t>(M));
    auto run = [&](const uint8_t* act, const uint8_t* asc, const WeightSet& ws, int K) {
        f.reset(M);
        K384_CHECK_CUDA(ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
            act, asc, f.d_offs, f.d_act_exp, f.d_num_active, ws.w2, ws.s2, ws.s2_offs,
            f.d_rows, f.d_slot, nullptr, f.d_out, f.d_ticket, f.d_work,
            M, K, kH, f.sm_count, nullptr, /*pdl_override=*/0));
        return f.fetch(M);
    };
    const auto ref = run(f.d_act4, f.d_asc4, f.w4_pad, kK4);
    const auto raw = run(f.d_act6, f.d_asc6, f.w6_raw, kK6);
    const auto hyb = run(f.d_act6, f.d_asc6, f.w6_hyb, kK6);
    const size_t d_raw = count_bit_diffs(ref, raw), d_hyb = count_bit_diffs(raw, hyb);
    std::printf("  p13c     decode    M=%4d: K384 raw vs padded K576 = %zu bit diffs, hybrid vs raw = %zu\n",
                M, d_raw, d_hyb);
    K384_CHECK(nonzero(ref), "decode reference output is all zero");
    K384_CHECK(d_raw == 0, "K=384 decode W2 differs from zero-padded K=576 reference");
    K384_CHECK(d_hyb == 0, "K=384 decode W2 hybrid scales differ from raw scales");
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    K384_CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== TP6 K=384 MoE W2 exactness on %s (sm_%d%d) ===\n", prop.name, prop.major, prop.minor);
    Fixture f;
    f.init();

    std::printf("[Test 1] Prefill W2 kernels: K=384 == zero-padded K=576, hybrid == raw\n");
    for (int M : {130, 517, 2050}) {
        check_prefill<PrefillKernel::P13E, 128>(f, M);
        check_prefill<PrefillKernel::P13E, 64>(f, M);
        check_prefill<PrefillKernel::C4_OPT, 128>(f, M);
        check_prefill<PrefillKernel::C4_OPT, 64>(f, M);
        check_prefill<PrefillKernel::K128, 128>(f, M);
        check_prefill<PrefillKernel::K128, 64>(f, M);
    }

    std::printf("[Test 2] Decode fused W2 + combine (p13c): K=384 == zero-padded K=576, hybrid == raw\n");
    for (int M : {1, 3, 8, 16, 33, 48, 96}) check_decode(f, M);

    std::printf("=== ALL TP6 K=384 MoE W2 CHECKS PASSED ===\n");
    return 0;
}
