// tests/test_prefill_m_invariance_gpu.cu: does the state after a prefill depend on its chunks?
//
// Prefix park/resume continues a checkpoint with a chunk of another size than the cold run
// used. That is exact only if every kernel selected by the row count M gives the same bits.
// Four in-process TP4 ranks (Direct-MR W2 ring and collectives emulated on the host) run all 40
// layers with the CED trapezoid. For each argument P1,P2,... the test prefills prompts ending at
// P1, P2, ... in one slot, then the last prompt cold, and compares the SWA rings of all layers,
// every compressed KV and index entry, the sampled token and its score.
//
//   test_prefill_m_invariance_gpu 26166,30243 24097,-20992,26166,30243
//
// A negative number -s makes the next prompt a prefix resume: slot 1 shares the compressed KV of
// slot 0 and replays from s. Every prompt end goes through checkpoint_slot_state and
// restore_slot_state, like a park and a checkpoint hit.
//
// "0:30243" runs the turns with DS41_PREFILL_PINGPONG=0 and the cold prefill with the mode of the
// environment, so it compares single-batch with ping-pong prefill of one prompt.
//
// "micro:24097,24367,24637" runs every turn after the first as a DS41_PREFIX_MICRO_CONT
// continuation of <= 1,024 rows: the checkpoint gate picks the first chunk and its kernel class, as
// in the engine. A turn the gate refuses is an error. A longer turn in the list takes the ordinary
// checkpoint rule, still with byte comparison. DS41_PREFIX_CLASS_MIN_M works as in the engine:
// "micro:18000,18270" (a cold final chunk of 1,886 rows) needs its default, 1025.
// DS41_PREFILL_CUBLASLT keeps its value. The output gives the cuBLASLt GEMMs of each chunk ("clt="); a
// chunk of <= 1,024 rows that has any is an error. With MINV_REQUIRE_CUBLASLT=1 the run also fails
// unless some continuation was compared with a cold chunk that used cuBLASLt.
//
// "multi:1,16,50,128,129,150,126" prefills each of these prompts alone, then all of them in one batch
// (600 rows here) with the head and prompt-length arguments the engine uses for batches of short
// prompts. Rings of all layers, compressed KV, index keys, pending 2:1 rows, last hidden state, logits
// and sampled tokens must match byte for byte (one BINV=1 prefill class, up to 2,048 rows).
//
// "sp:640,700,1024" is for the smallest sequence-parallel (SP) chunks. Each prompt runs alone with SP
// and the CED trapezoid, then with DS41_SP_MIN_M above its length (every rank computes all rows), then
// as a vision chunk without an image row, then in one batch with two short prompts (SP, no CED). All
// of it must match byte for byte. The test also checks that SP and Cyclic-4 ran, or did not run.
//
// "fast:64,270" compares DS41_FORCE_PREFILL_FAST=0 with bits 2, 4, 8, 16, the default 15 and 31, in one
// process: prompts of these lengths alone, byte for byte. "fast:65536,65600,65870" with a first number
// above 1,024 prefills that many tokens and continues with one turn per following number. Both print
// the time of the last forward. The four ranks share one GPU and the network is emulated, so the times
// only compare the settings with each other.
//
// Exit 1 when a run whose chunks all have more than 1,024 rows differs. Runs with smaller chunks are
// reported only, except in micro, multi, sp and fast mode, where every byte must match.
//
// Synthetic weights by default. MINV_PACK=<dir> loads rank0..3.ds41 (four full packs do not fit
// on one node: use packs whose expert entries alias a few layers); MINV_TOKENS=<int32 file> gives
// the prompt. MINV_GLP=1 turns on GLP steering. No NIC required.

#define main p24b_ced_tail_main
#include "test_p24b_ced_tail_gpu.cu"
#undef main
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_prefill_w2_reuse_policy.hpp"
#include "ds41_prefix_resume.hpp"
#include "prefill_mock_agreement.hpp"

#include <chrono>
#include <map>
#include <memory>
#include <random>

namespace {

constexpr int kEngRow = 24 * 256, kEngOut = 25600;

__global__ void fill_engram_rows_k(__nv_bfloat16* dst, const uint32_t* h4, int M) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size_t(M) * kEngRow;
         i += size_t(gridDim.x) * blockDim.x) {
        uint32_t h = h4[i / kEngRow] ^ (uint32_t(i % kEngRow) * 2654435761u);
        h = (h ^ (h >> 15)) * 2246822519u;
        dst[i] = __float2bfloat16(h4[i / kEngRow] == 0u ? 0.f : (float(int(h >> 24)) - 128.f) / 512.f);
    }
}

// The shared fixture uses a narrow range of FP8 exponents and block scales. Many dot products are
// then exact in FP32 whatever the summation order, and the test could not see an order change.
// Use every finite E4M3 code and 16 octaves of block scale, like trained weights.
__global__ void fill_fp8_full_k(uint8_t* p, size_t n, uint32_t seed) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        uint32_t h = (uint32_t(i) ^ seed) * 2654435761u;
        h = (h ^ (h >> 15)) * 2246822519u;
        h ^= h >> 13;
        p[i] = uint8_t((h & 0x80u) | ((h >> 8) % 0x7Fu));
    }
}
__global__ void fill_scale_wide_k(uint8_t* p, size_t n, uint32_t seed, int base) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        uint32_t h = (uint32_t(i) ^ seed) * 2654435761u;
        h = (h ^ (h >> 15)) * 2246822519u;
        p[i] = uint8_t(base + ((h >> 16) & 15u));
    }
}
void widen(const ds41::runtime::Fp8WeightView& v, uint32_t seed) {
    if (!v.weight || !v.scale) return;
    fill_fp8_full_k<<<256, 256>>>(const_cast<uint8_t*>(v.weight), size_t(v.rows) * v.cols, seed);
    fill_scale_wide_k<<<64, 256>>>(const_cast<uint8_t*>(v.scale), size_t(v.rows / 32) * (v.cols / 32), seed ^ 77u, 99);
}
template <class P>
void widen_scales(P* const* d_ptrs, size_t n, uint32_t seed) {
    std::vector<uint8_t*> h(8);
    CHECK_CUDA(cudaMemcpy(h.data(), d_ptrs, 8 * sizeof(void*), cudaMemcpyDeviceToHost));
    for (int t = 0; t < 8; ++t) fill_scale_wide_k<<<64, 256>>>(h[t], n, seed + t, 106);
}

// Numbered lines of nine words out of 26: repeated 4-grams and near-ties, like the documents of the four-node test.
std::vector<int32_t> g_tokens; // MINV_TOKENS

int token_at(int p) {
    if (size_t(p) < g_tokens.size()) return g_tokens[size_t(p)];
    const int line = p / 21, col = p % 21;
    if (col < 6) return 40 + col;
    if (col < 9) return 60 + (line / (col == 6 ? 100 : col == 7 ? 10 : 1)) % 10;
    if (col >= 18) return 80 + col;
    uint32_t h = uint32_t(p) * 2654435761u;
    h = (h ^ (h >> 13)) * 2246822519u;
    return 100 + int((h >> 12) % 26u);
}

// `text`: the prompt's first token is token_at(text).
uint32_t gram4(int p, int text = 0) {
    uint32_t h = 17u;
    for (int s = 0; s < 4; ++s) h = h * 1000003u + uint32_t(p >= s ? token_at(text + p - s) : 1025);
    return h;
}

// GLP steering as in production (hc_fold_pre_engram, layers 1-30) with random unit directions.
// It breaks the mHC fusion (and turns ping-pong off with DS41_PP_GLP=0), so other kernels run.
ds41::GlpFile random_glp() {
    ds41::GlpFile g;
    g.enabled = true;
    g.file_alpha = g.effective_alpha = 1.0f;
    g.hook_point = ds41::GlpHookPoint::HcFoldPreEngram;
    std::mt19937 rng(7u);
    std::normal_distribution<float> nd;
    for (int L = 1; L <= 30; ++L) {
        ds41::GlpLayerDirection d;
        d.layer_index = L;
        d.direction.resize(ds41::kHiddenSize);
        double n = 0.0;
        for (float& x : d.direction) { x = nd(rng); n += double(x) * x; }
        for (float& x : d.direction) x = float(x / std::sqrt(n));
        g.layers.push_back(std::move(d));
    }
    return g;
}

int g_rig_slots = 2;

struct Rig {
    Arena arena;
    std::array<ds41::pack::PackVmmLoader, 4> packs;
    std::array<ds41::runtime::Ds41ModelWeights, 4> ws;
    InProcTp4DirectMrComm comm;
    prefill_test::HostGather gather;
    std::array<ds41::runtime::Ds41Tp4Runtime, 4> rts;
    std::array<uint32_t*, 4> d_gram{};
    int chunk_start = 0, chunk_rows = 0;
    bool paired_engram_mode = false;
    bool batch_engram_mode = false; // several slots in one forward (multi mode)
    bool engram_quarters = false;   // rows of other ranks are zero in SP chunks, also without `sparse`
    std::vector<int> slot_text = std::vector<int>(size_t(g_rig_slots), 0); // gram4 `text` of each slot
    const bool sparse = std::getenv("MINV_GLP") ||
                        (std::getenv("DS41_PREFILL_PINGPONG") && std::atoi(std::getenv("DS41_PREFILL_PINGPONG")) == 0);

    ~Rig() {
        for (uint32_t*& p : d_gram) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        }
    }

    explicit Rig(int kv_tokens) {
        const bool tr = (std::getenv("MINV_TRACE") && std::atoi(std::getenv("MINV_TRACE")) != 0);
        auto trace = [&](const char* s) { if (tr) { std::fprintf(stderr, "[minv-trace] %s\n", s); std::fflush(stderr); } };
        constexpr int total = 16384;
        const char* dir = std::getenv("MINV_PACK");
        if (dir) {
            trace("load_pack");
            for (int r = 0; r < 4; ++r) {
                std::string err;
                CHECK_TRUE(packs[r].load_file(std::string(dir) + "/rank" + std::to_string(r) + ".ds41"), "load pack");
                CHECK_TRUE(ws[r].bind_from_pack(packs[r], r, 4, true, &err), err.c_str());
            }
        } else {
            trace("build_sharded_tp4_models");
            build_sharded_tp4_models(arena, ws);
            trace("synthetic_ranges");
            synthetic_ranges();
        }
        trace("comm_init");
        comm.init();
        ds41::runtime::ForwardConfig cfg{};
        cfg.max_slots = g_rig_slots;
        cfg.kv_pool_tokens = kv_tokens;
        cfg.max_batch_tokens = total;
        cfg.start_layer = 0;
        cfg.end_layer = ds41::kNumLayers;
        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaMalloc(&d_gram[r], size_t(total) * 4));
            auto h = comm.hooks(r);
            h.allgather_host_small = [this, r](const void* in, void* out, size_t n, uint32_t seq) {
                return gather.gather(r, in, out, n, seq, [this]() { comm.barrier_run([]() {}); });
            };
            h.allreduce_f32_bf16ag = [this, r, ar = h.allreduce_f32](float* d, size_t n, cudaStream_t st, uint32_t seq) {
                if (!ar(d, n, st, seq)) return false;
                std::vector<float> v(n);
                CHECK_CUDA(cudaMemcpy(v.data(), d, n * 4, cudaMemcpyDeviceToHost));
                for (float& x : v) x = ds41::comm::bf16_to_float(ds41::comm::float_to_bf16_rn(x));
                CHECK_CUDA(cudaMemcpy(d, v.data(), n * 4, cudaMemcpyHostToDevice));
                return true;
            };
            // Same slot bookkeeping as the ordinary reservation: signals retire in FIFO order.
            h.w2_direct_mr_reserve_tx_ahead = [rs = h.w2_direct_mr_reserve_tx](
                uint32_t d, size_t qe, size_t ps, size_t pc, float* loc, cudaStream_t st, uint32_t mask, uint64_t) {
                return rs(d, qe, ps, pc, loc, st, mask);
            };
            ds41::runtime::EngramRuntimeProvider eng;
            eng.fetch_rows = [this, r](int, const int32_t* slots, const int32_t*, const int32_t* pos, int M,
                                       __nv_bfloat16* dst, cudaStream_t st) {
                std::vector<uint32_t> g(M);
                for (int m = 0; m < M; ++m) g[m] = gram4(pos[m], slot_text[size_t(slots[m])]);
                CHECK_CUDA(cudaStreamSynchronize(st));
                // Like the sparse store: a rank only holds its own SP quarter, the rest is zero.
                // P1-3: Use production `ds41::pingpong::select_pingpong_mode` (asymmetric 9344+7040 on 16K!)
                // for single-batch, 2-way ping-pong (A/B), and paired-32K (A1/B1/A2/B2).
                const int sp_min = ds41::prefix_resume::sp_min_rows_from_env(/*binv=*/true, ds41::kWorldSize);
                if ((sparse || engram_quarters) && batch_engram_mode) {
                    // Positions restart in every slot: the quarter goes by batch row, and only with SP.
                    CHECK_TRUE(M == chunk_rows, "a batch is fetched in one call");
                    if (M >= sp_min)
                        for (int m = 0; m < M; ++m)
                            if (m / ((M + 3) / 4) != r) g[m] = 0u;
                } else if ((sparse || engram_quarters) && (paired_engram_mode || chunk_rows >= sp_min)) {
                    auto select_pp_split = [&](int total_m) {
                        ds41::pingpong::PingPongConfig pp_cfg = ds41::pingpong::PingPongConfig::from_env();
                        pp_cfg.total_tokens = total_m;
                        pp_cfg.world_size = 4;
                        pp_cfg.sp_active = true;
                        pp_cfg.worst_rank_free_mib = 65536ULL;
                        pp_cfg.preallocated_scratch_mb = 256;
                        if (const char* e_min = std::getenv("DS41_PREFILL_PINGPONG_MIN_M")) {
                            if (e_min[0] != '\0') {
                                const int v = std::max(64, std::atoi(e_min));
                                pp_cfg.min_pingpong_tokens = v;
                                pp_cfg.auto_min_pingpong_tokens = v;
                            }
                        } else if (pp_cfg.requested_mode == ds41::pingpong::PingPongMode::kAuto) {
                            pp_cfg.min_pingpong_tokens = ds41::pingpong::kMinPingPongChunkTokens;
                            pp_cfg.auto_min_pingpong_tokens = ds41::pingpong::kAutoPingPongMinTokens;
                        }
                        const auto sel = ds41::pingpong::select_pingpong_mode(pp_cfg);
                        return sel.split.valid
                            ? sel.split
                            : ds41::pingpong::compute_microbatch_split(total_m, true, rts[r].pingpong_min_rows());
                    };
                    const char* pp_env = std::getenv("DS41_PREFILL_PINGPONG");
                    const bool pp_disabled = (pp_env && std::atoi(pp_env) == 0);
                    const bool pp_active = !pp_disabled && (!std::getenv("MINV_GLP") || ds41::glp::glp_pingpong_switch_snapshot());
                    if (paired_engram_mode) {
                        const int m1 = 16384;
                        const int m2 = chunk_rows - m1;
                        const auto sp1 = select_pp_split(m1);
                        const auto sp2 = select_pp_split(m2);
                        for (int m = 0; m < M; ++m) {
                            const int rel = pos[m] - chunk_start;
                            int loc = 0, half_len = 1;
                            if (rel < sp1.a_tokens)            { loc = rel;                     half_len = sp1.a_tokens; }
                            else if (rel < m1)                 { loc = rel - sp1.a_tokens;      half_len = sp1.b_tokens; }
                            else if (rel < m1 + sp2.a_tokens)  { loc = rel - m1;                half_len = sp2.a_tokens; }
                            else                               { loc = rel - m1 - sp2.a_tokens; half_len = sp2.b_tokens; }
                            if (loc / ((half_len + 3) / 4) != r) g[m] = 0u;
                        }
                    } else if (pp_active && chunk_rows >= rts[r].pingpong_min_rows()) {
                        const auto sp = select_pp_split(chunk_rows);
                        for (int m = 0; m < M; ++m) {
                            const int rel = pos[m] - chunk_start;
                            const int loc = (rel < sp.a_tokens) ? rel : (rel - sp.a_tokens);
                            const int half_len = (rel < sp.a_tokens) ? sp.a_tokens : sp.b_tokens;
                            if (loc / ((half_len + 3) / 4) != r) g[m] = 0u;
                        }
                    } else {
                        const int stride = (chunk_rows + 3) / 4;
                        for (int m = 0; m < M; ++m)
                            if ((pos[m] - chunk_start) / stride != r) g[m] = 0u;
                    }
                }
                CHECK_CUDA(cudaMemcpy(d_gram[r], g.data(), size_t(M) * 4, cudaMemcpyHostToDevice));
                fill_engram_rows_k<<<256, 256, 0, st>>>(dst, d_gram[r], M);
                CHECK_CUDA(cudaStreamSynchronize(st));
                return ds41::runtime::EngramFetchStatus::READY;
            };
            trace("rts_init_rank");
            std::string err;
            CHECK_TRUE(rts[r].init(&ws[r], cfg, h, eng, &err), err.c_str());
            if (std::getenv("MINV_GLP")) CHECK_TRUE(rts[r].set_glp(random_glp(), &err), err.c_str());
        }
        trace("prewarm_and_paired_init");
        {
            std::array<std::thread, 4> wth;
            for (int r = 0; r < 4; ++r) {
                wth[r] = std::thread([&, r]() {
                    std::string perr;
                    CHECK_TRUE(rts[r].prewarm_prefill_cluster_agreed(&perr), perr.c_str());
                    if (ds41::paired_32k::env_paired_32k_enabled()) {
                        CHECK_TRUE(rts[r].init_paired_32k_cluster_agreed(&perr), perr.c_str());
                    }
                });
            }
            for (auto& t : wth) t.join();
        }
        trace("rig_ready");
    }


    void synthetic_ranges() {
        auto* w = static_cast<uint8_t*>(arena.alloc(size_t(kEngOut) * kEngRow));
        auto* s = static_cast<uint8_t*>(arena.alloc(size_t(kEngOut / 32) * (kEngRow / 32)));
        auto* q = static_cast<__nv_bfloat16*>(arena.alloc(ds41::kHiddenSize * 2));
        auto* k = static_cast<__nv_bfloat16*>(arena.alloc(ds41::kHiddenSize * 2));
        fill_fp8_full_k<<<256, 256>>>(w, size_t(kEngOut) * kEngRow, 91u);
        fill_scale_wide_k<<<64, 256>>>(s, size_t(kEngOut / 32) * (kEngRow / 32), 92u, 99);
        for (int L = 0; L < 4; ++L) { // templates repeat every four layers
            for (int r = 0; r < 4; ++r) {
                const auto& lw = ws[r].layer(L);
                const uint32_t sd = 1000u * (L + 1);
                if (r == 0) { widen(lw.wq_a, sd + 1); widen(lw.wkv, sd + 2); widen(lw.wo_b, sd + 3); }
                widen(lw.wq_b, sd + 10 + r);
                widen(lw.wo_a, sd + 20 + r);
                widen(lw.shared_w1, sd + 30 + r);
                widen(lw.shared_w3, sd + 40 + r);
                widen(lw.shared_w2, sd + 50 + r);
                if (L == 0) {
                    const size_t ns = size_t(ds41::kMoeInterPerRank) * (ds41::kHiddenSize / 32);
                    widen_scales(lw.experts.d_s1_ptrs, ns, 7000u + 100u * r);
                    widen_scales(lw.experts.d_s3_ptrs, ns, 8000u + 100u * r);
                    widen_scales(lw.experts.d_s2_ptrs, ns, 9000u + 100u * r);
                }
            }
        }
        widen(ws[0].layer(2).idx_wq_b, 501u);
        widen(ws[0].layer(20).idx_wq_b, 502u);
        CHECK_CUDA(cudaDeviceSynchronize());
        fill_bf16_k<<<64, 256>>>(q, ds41::kHiddenSize, 93u, 0.5f);
        fill_bf16_k<<<64, 256>>>(k, ds41::kHiddenSize, 94u, 0.5f);
        for (int r = 0; r < 4; ++r) {
            // Bind real sm_121a W1/W3/W2 TMA descriptors via Ds41ModelWeights (compiled once in ds41_tp4_runtime.o).
            auto exp_tma = ws[r].layer(0).experts;
            CHECK_TRUE(ws[r].build_manual_expert_tma_tables(exp_tma, ds41::kHiddenSize),
                       "build_manual_expert_tma_tables");
            CHECK_TRUE(exp_tma.tma_w1w3_valid, "synthetic tma_w1w3_valid");
            for (int L = 0; L < ds41::kNumLayers; ++L) {
                auto lw = ws[r].layer(L);
                lw.experts = exp_tma;
                ws[r].set_manual_layer(L, lw);
            }
            for (int L : ds41::kEngramLayers) {
                auto lw = ws[r].layer(L);
                lw.engram.q_weight = {q, ds41::pack::DTYPE_BF16, ds41::kHiddenSize, 1};
                lw.engram.k_weight = {k, ds41::pack::DTYPE_BF16, ds41::kHiddenSize, 1};
                lw.engram.wkv = {w, s, kEngOut, kEngRow};
                ws[r].set_manual_layer(L, lw);
            }
        }
    }
};

struct EndState {
    std::array<std::vector<uint16_t>, 4> ring; // [layers, 128, 512]
    std::array<std::array<std::vector<uint8_t>, ds41::kNumKvSources>, 4> comp;  // FP4 KV entries
    std::array<std::array<std::vector<uint8_t>, ds41::kNumKvSources>, 4> idx_k; // Packed/BF16 index keys
    std::array<std::vector<float>, 4> last_logits; // Full last-row local vocab logits
    std::vector<std::array<ds41::runtime::PrefillDiag, 4>> chunk_diags;
    std::array<double, 4> score{};
    std::array<int32_t, 4> tok{};
};

// FP4 zero has two encodings with the same value. Count those apart from real differences.
bool same_entry(const uint8_t* a, const uint8_t* b, bool* bytes_equal) {
    *bytes_equal = std::memcmp(a, b, 288) == 0;
    if (*bytes_equal) return true;
    auto canon = [](uint8_t v) { return uint8_t(((v & 0x0F) == 0x08 ? 0 : v & 0x0F) | ((v & 0xF0) == 0x80 ? 0 : v & 0xF0)); };
    for (int i = 0; i < 256; ++i)
        if (canon(a[i]) != canon(b[i])) return false;
    return std::memcmp(a + 256, b + 256, 32) == 0;
}

// Rings, compressed KV and index keys of one slot on every rank.
void capture_slot(Rig& rig, int slot, EndState& es) {
    for (int r = 0; r < 4; ++r) {
        CHECK_TRUE(!rig.rts[r].slot_state_faulted(slot), "healthy prefill marked as a numerical fault");
        auto& kv = rig.rts[r].kv_pool();
        es.ring[r].resize(size_t(kv.num_layers()) * ds41::kSwaWindow * ds41::kHeadDim);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(es.ring[r].data(), kv.d_win_ring() + size_t(slot) * es.ring[r].size(), es.ring[r].size() * 2, cudaMemcpyDeviceToHost));
        std::vector<int32_t> pt(size_t(ds41::kNumKvSources) * kv.max_pages_per_slot());
        CHECK_CUDA(cudaMemcpy(pt.data(), kv.d_page_tables() + size_t(slot) * pt.size(), pt.size() * 4, cudaMemcpyDeviceToHost));
        for (int src = 0; src < ds41::kNumKvSources; ++src) {
            constexpr size_t page = 64u * 288u;
            const int n = kv.slot_comp_len(slot, src), pages = (n + 63) / 64;
            auto& c = es.comp[r][src];
            c.assign(size_t(pages) * page, 0);
            for (int p = 0; p < pages; ++p) {
                const size_t at_page = size_t(pt[size_t(src) * kv.max_pages_per_slot() + p]);
                const size_t valid_n = std::min<size_t>(64, n - p * 64);
                CHECK_CUDA(cudaMemcpy(c.data() + p * page, kv.d_comp_kv_fp4_pool() + at_page * page,
                                      valid_n * 288u, cudaMemcpyDeviceToHost));
            }
            const bool packed_idx = (kv.d_idx_k_packed_pool() != nullptr);
            auto& ik = es.idx_k[r][src];
            if (packed_idx) {
                constexpr size_t pg_bytes = sizeof(ds41::longctx::PackedIndexPage);
                ik.assign(size_t(pages) * pg_bytes, 0);
                for (int p = 0; p < pages; ++p) {
                    const size_t at_page = size_t(pt[size_t(src) * kv.max_pages_per_slot() + p]);
                    ds41::longctx::PackedIndexPage pg{};
                    CHECK_CUDA(cudaMemcpy(&pg, kv.d_idx_k_packed_pool() + at_page, pg_bytes, cudaMemcpyDeviceToHost));
                    const int valid = std::min(64, n - p * 64);
                    // Zero uninitialized tail rows in both SoA arrays (values[valid..63] and scales[valid..63]).
                    if (valid < 64) {
                        std::memset(&pg.values[valid][0], 0, size_t(64 - valid) * sizeof(pg.values[0]));
                        std::memset(&pg.scales[valid][0], 0, size_t(64 - valid) * sizeof(pg.scales[0]));
                    }
                    std::memcpy(ik.data() + size_t(p) * pg_bytes, &pg, pg_bytes);
                }
            } else if (kv.d_idx_k_pool() != nullptr) {
                constexpr size_t idx_row_bytes = 128u * 2u;
                constexpr size_t idx_page_bytes = 64u * idx_row_bytes;
                ik.assign(size_t(pages) * idx_page_bytes, 0);
                const uint8_t* idx_src = reinterpret_cast<const uint8_t*>(kv.d_idx_k_pool());
                for (int p = 0; p < pages; ++p) {
                    const size_t at_page = size_t(pt[size_t(src) * kv.max_pages_per_slot() + p]);
                    CHECK_CUDA(cudaMemcpy(ik.data() + size_t(p) * idx_page_bytes, idx_src + at_page * idx_page_bytes,
                                          std::min<size_t>(64, n - p * 64) * idx_row_bytes, cudaMemcpyDeviceToHost));
                }
            }
        }
    }
}

// cuBLASLt GEMMs of one chunk, over all ranks.
int cublaslt_gemms(const std::array<ds41::runtime::PrefillDiag, 4>& d) {
    int n = 0;
    for (const auto& r : d) n += r.cublaslt_gemms;
    return n;
}
double g_last_forward_ms = 0.0; // wall time of the last forward of run_turns or run_prompts, all four ranks
int g_micro_vs_cublaslt = 0; // micro runs with a recomputed row whose cold chunk used cuBLASLt

// Slot 0 after a run, to start several runs from the same state.
struct TurnBase {
    int at = 0;
    ds41::prefix_resume::Provenance prov;
    std::array<ds41::runtime::SlotStateCheckpoint, 4> snap;
};

// Prefill prompts ending at ends[0] < ends[1] < ... in one slot, each with its own CED trapezoid.
// `from`: continue from that state instead of an empty slot. `to`: save the state at the end.
EndState run_turns(Rig& rig, const std::vector<int>& ends, std::string* diag, bool use_paired_32k = false,
                   double* elapsed_ms_out = nullptr, uint64_t* paired_dec_tx_calls_out = nullptr,
                   bool micro = false, const TurnBase* from = nullptr, TurnBase* to = nullptr) {
    constexpr int C = 16384;
    namespace pr = ds41::prefix_resume;
    pr::Provenance prov;
    // As prefix_dispatch_thresholds() in the engine: 1,025 rows unless DS41_PREFIX_CLASS_MIN_M moves the class.
    const pr::DispatchThresholds micro_th =
        pr::with_class_min(rig.rts[0].prefix_resume_dispatch_thresholds(), pr::class_min_override_from_env());
    if (micro) {
        for (auto& rt : rig.rts) CHECK_TRUE(rt.micro_cont_runtime_ready(), "micro mode needs the default CED/SP prefill and BINV=1");
    }
    EndState es;
    uint64_t paired_dec_tx_calls = 0;
    if (!from) for (auto& rt : rig.rts) CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset_slot");
    rig.comm.reset_counters();
    for (auto& rt : rig.rts) CHECK_TRUE(rt.kv_pool().reset_slot(1), "reset_slot");
    for (auto& rt : rig.rts) for (int s : {0, 1}) rt.clear_slot_state_fault(s);
    for (auto& rt : rig.rts) rt.reset_paired_32k_diag();
    const auto t_start = std::chrono::steady_clock::now();
    int at = 0, slot = 0, prompt_end = 0;
    if (from) {
        for (int r = 0; r < 4; ++r) {
            std::string err;
            CHECK_TRUE(rig.rts[r].restore_slot_state(0, from->snap[size_t(r)], &err), err.c_str());
        }
        at = prompt_end = from->at;
        prov = from->prov;
    }
    const int v_local = rig.ws[0].head_weight().rows;
    for (int r = 0; r < 4; ++r) es.last_logits[r].assign(size_t(v_local), 0.0f);
    for (const int P : ends) {
        if (P < 0) {
            const int keep = prompt_end / 128 * 128;
            for (auto& rt : rig.rts) {
                std::string err;
                CHECK_TRUE(slot == 0 && rt.kv_pool().share_prefix_pages(1, 0, keep), "share_prefix_pages");
                CHECK_TRUE(rt.arm_prefix_resume(1, -P, keep, &err), err.c_str());
            }
            slot = 1;
            at = -P;
            *diag += " resume(keep " + std::to_string(keep) + ")";
            continue;
        }
        pr::CkptGateResult gate{};
        if (micro && at > 0) {
            prov.adopt_checkpoint(at); // as the engine does when it takes the checkpoint
            gate = pr::checkpoint_gate(0, at, P, C, prov, micro_th, /*micro_cont_enabled=*/true);
            if (!gate.allowed() || gate.micro != (P - at <= pr::kBinvSmallMaxM)) {
                std::fprintf(stderr, "micro: hit=%d P=%d refused: %s\n", at, P, pr::ckpt_gate_reason(gate.verdict));
                CHECK_TRUE(false, "micro mode: the gate refused a continuation");
            }
        }
        while (at < P) {
            // The first chunk of a resume ends on a cold chunk boundary (plan_cone).
            const bool micro_first = gate.allowed() && at == prompt_end;
            const bool forced = micro_first && gate.force_prefill_class;
            const int M = micro_first ? gate.first_chunk : std::min(slot == 1 ? C - at % C : C, P - at);
            const int rem = P - at;
            const bool do_pair = use_paired_32k && (slot == 0) && (at % C == 0) &&
                                 (M == C) && (rem >= C + ds41::paired_32k::kMinSecondChunkTokens);
            if (do_pair) {
                const int M2 = std::min(C, rem - C);
                const int M_pair = C + M2;
                rig.chunk_start = at;
                rig.chunk_rows = M_pair;
                rig.paired_engram_mode = true;
                std::vector<int32_t> s(M_pair, slot), tok(M_pair), pos(M_pair);
                for (int i = 0; i < M_pair; ++i) { pos[i] = at + i; tok[i] = token_at(at + i); }
                const uint64_t dec_before_pair = rig.comm.dmr_decoupled_calls;
                std::array<std::thread, 4> th;
                for (int r = 0; r < 4; ++r) th[r] = std::thread([&, r]() {
                    ds41::runtime::ForwardOutput fo{};
                    fo.lm_head_last_row_only = true;
                    fo.skip_lm_head = at + M_pair < P;
                    if (!fo.skip_lm_head) {
                        fo.h_local_logits_out  = es.last_logits[r].data();
                        fo.h_local_logits_rows = 1;
                    }
                    std::string err;
                    CHECK_TRUE(rig.rts[r].forward_tokens_paired_32k(
                                   s.data(), tok.data(), pos.data(), C, M2, nullptr, &fo,
                                   &err, static_cast<uint32_t>(P)), err.c_str());
                    if (at + M_pair == P) {
                        es.score[r] = fo.sampled[M2 - 1].best_score;
                        es.tok[r]   = fo.sampled[M2 - 1].token_id;
                    }
                });
                for (auto& t : th) t.join();
                paired_dec_tx_calls += (rig.comm.dmr_decoupled_calls - dec_before_pair);
                rig.paired_engram_mode = false;
                char b[96];
                const auto& pd = rig.rts[0].paired_32k_diag();
                std::snprintf(b, sizeof(b), " [%d+%d+%d p32k inv=%llu w13=%llu w2=%u/%u l20=%u fb=%s]",
                              at, C, M2,
                              static_cast<unsigned long long>(pd.paired_invocations),
                              static_cast<unsigned long long>(pd.joint_w1w3_passes),
                              static_cast<unsigned>(pd.last_w2_variant_c0),
                              static_cast<unsigned>(pd.last_w2_variant_c1),
                              static_cast<unsigned>(pd.last_l20_disp),
                              pd.last_fallback_reason);
                *diag += b;
                at += M_pair;
                continue;
            }
            rig.chunk_start = at;
            rig.chunk_rows = M;
            rig.paired_engram_mode = false;
            std::vector<int32_t> s(M, slot), tok(M), pos(M);
            for (int i = 0; i < M; ++i) { pos[i] = at + i; tok[i] = token_at(at + i); }
            const auto t_fwd = std::chrono::steady_clock::now();
            std::array<std::thread, 4> th;
            for (int r = 0; r < 4; ++r) th[r] = std::thread([&, r]() {
                ds41::runtime::ForwardOutput fo{};
                fo.lm_head_last_row_only = true;
                fo.skip_lm_head = at + M < P;
                if (!fo.skip_lm_head && rig.ws[r].head_weight().valid()) {
                    fo.h_local_logits_out  = es.last_logits[r].data();
                    fo.h_local_logits_rows = 1;
                }
                std::string err;
                rig.rts[r].set_next_force_prefill_class(forced);
                CHECK_TRUE(rig.rts[r].forward_tokens(s.data(), tok.data(), pos.data(), M, nullptr, &fo, nullptr,
                                                     nullptr, &err, static_cast<uint32_t>(P)), err.c_str());
                if (at + M == P) { es.score[r] = fo.sampled[M - 1].best_score; es.tok[r] = fo.sampled[M - 1].token_id; }
            });
            for (auto& t : th) t.join();
            g_last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_fwd).count();
            std::array<ds41::runtime::PrefillDiag, 4> cdiag{};
            for (int r = 0; r < 4; ++r) cdiag[r] = rig.rts[r].last_prefill_diag();
            es.chunk_diags.push_back(cdiag);
            char b[96];
            const auto& d = cdiag[0];
            std::snprintf(b, sizeof(b), " [%d+%d mode=%d ma=%d mb=%d cq=%d swab=%d hrq=%d bf16=%d clt=%d]",
                          at, M, d.pp_mode, d.ma, d.mb, d.cqsp64_layers,
                          d.swa_boundary_ag_calls, d.cqsp64_halfregq_calls, d.cqsp64_swa_bf16_calls, cublaslt_gemms(cdiag));
            *diag += b;
            if (micro) {
                *diag += forced ? " forced" : "";
                CHECK_TRUE(M > pr::kBinvSmallMaxM || cublaslt_gemms(cdiag) == 0, "a chunk of <= 1,024 rows used cuBLASLt");
            }
            prov.observe_prefill_chunk(at, M, P, C, micro_th, /*small_prefill_class=*/micro); // text only
            at += M;
        }
        prompt_end = P;
        for (auto& rt : rig.rts) {
            ds41::runtime::SlotStateCheckpoint snap;
            std::string err;
            CHECK_TRUE(rt.checkpoint_slot_state(slot, snap, &err), err.c_str());
            CHECK_TRUE(rt.restore_slot_state(slot, snap, &err), err.c_str());
        }
    }
    if (to) {
        CHECK_TRUE(slot == 0, "a saved state belongs to slot 0");
        to->at = at;
        to->prov = prov;
        for (int r = 0; r < 4; ++r) {
            std::string err;
            CHECK_TRUE(rig.rts[r].checkpoint_slot_state(0, to->snap[size_t(r)], &err), err.c_str());
        }
    }
    if (elapsed_ms_out) {
        *elapsed_ms_out = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
    }
    if (paired_dec_tx_calls_out) {
        *paired_dec_tx_calls_out = paired_dec_tx_calls;
    }
    capture_slot(rig, slot, es);
    return es;
}

#if !defined(MINV_RIG_ONLY) && defined(DS41_TEST_HOOKS)
// Strict 0-byte OFF vs ON comparison for DS41_PREFILL_SWA_BOUNDARY_AG under identical
// ping-pong geometry: asserts exact activation counts on every chunk & rank, HalfRegQ &
// BF16-reuse activation when configured, and strict memcmp==0 on SWA rings, compressed
// FP4 KV, packed index-key pool, full rank-local logits, sampled token & bitwise score!
int compare_swa_boundary_off_vs_on(Rig& rig, const std::vector<int>& ends) {
    std::string d_off, d_on;
    for (auto& rt : rig.rts) rt.set_swa_boundary_ag_enabled(false);
    const EndState off = run_turns(rig, ends, &d_off, false);
    for (auto& rt : rig.rts) rt.set_swa_boundary_ag_enabled(true);
    const EndState on  = run_turns(rig, ends, &d_on,  false);
    for (auto& rt : rig.rts) rt.set_swa_boundary_ag_enabled(ds41::prefill_swa_boundary::env_enabled());

    std::printf("SWAB_OFF%s\nSWAB_ON %s\n", d_off.c_str(), d_on.c_str());

    CHECK_TRUE(off.chunk_diags.size() == on.chunk_diags.size(), "chunk count mismatch OFF vs ON");
    const bool expect_halfregq = ds41::prefill_cqsp64::env_cqsp64_all_chunks() &&
                                 ds41::prefill_cqsp64::env_prefill_cqsp64_qtiled_mode() > 0;
    const bool expect_bf16_swa = expect_halfregq && ds41::prefill_cqsp64::env_cqsp64_swa_bf16_reuse();

    int total_eligible_chunks = 0;
    for (size_t ci = 0; ci < off.chunk_diags.size(); ++ci) {
        for (int r = 0; r < 4; ++r) {
            const auto& a = off.chunk_diags[ci][r];
            const auto& b = on.chunk_diags[ci][r];
            CHECK_TRUE(a.pp_mode == b.pp_mode && a.ma == b.ma && a.mb == b.mb &&
                       a.cqsp64_layers == b.cqsp64_layers,
                       "OFF vs ON ping-pong geometry or CQSP-64 layer count diverged!");
            CHECK_TRUE(a.swa_boundary_ag_calls == 0, "OFF control must have 0 swa_boundary_ag_calls!");
            if (b.pp_mode != 0 && b.cqsp64_layers > 0) {
                const size_t cap = static_cast<size_t>((std::max(b.ma, b.mb) + 3) & ~3) * 2352u;
                const bool ea = ds41::prefill_swa_boundary::plan_microbatch(true, true, true, 4, b.ma, cap).valid;
                const bool eb = ds41::prefill_swa_boundary::plan_microbatch(true, true, true, 4, b.mb, cap).valid;
                const int exp_calls = (int(ea) + int(eb)) * b.cqsp64_layers;
                if (b.swa_boundary_ag_calls != exp_calls) {
                    std::fprintf(stderr,
                        "[FAIL] chunk=%zu rank=%d ma=%d mb=%d cqsp64=%d: swa_boundary_ag_calls=%d != expected=%d\n",
                        ci, r, b.ma, b.mb, b.cqsp64_layers, b.swa_boundary_ag_calls, exp_calls);
                    return 1;
                }
                if (exp_calls > 0 && r == 0) ++total_eligible_chunks;
                if (expect_halfregq && b.ma > 1024 && b.mb > 1024) {
                    CHECK_TRUE(b.cqsp64_halfregq_calls == 2 * b.cqsp64_layers,
                               "ALL_CHUNKS=1 expected HalfRegQ on all CQSP-64 microbatches (check CQSP-64 prewarm!)");
                }
                if (expect_bf16_swa && b.pp_mode != 2 && b.ma > 1024 && b.mb > 1024) {
                    CHECK_TRUE(b.cqsp64_swa_bf16_calls == 2 * b.cqsp64_layers,
                               "SWA_BF16_REUSE=1 expected prepare_swa_bf16 on all CQSP-64 microbatches!");
                }
            }
        }
    }
    CHECK_TRUE(total_eligible_chunks > 0, "expected at least one eligible CQSP-64 ping-pong chunk in swab: test!");

    size_t ring_diffs = 0, comp_byte_diffs = 0, idx_byte_diffs = 0, logit_byte_diffs = 0;
    for (int r = 0; r < 4; ++r) {
        CHECK_TRUE(off.ring[r].size() == on.ring[r].size(), "ring size");
        for (size_t i = 0; i < off.ring[r].size(); ++i) ring_diffs += (off.ring[r][i] != on.ring[r][i]);
        for (int src = 0; src < ds41::kNumKvSources; ++src) {
            CHECK_TRUE(off.comp[r][src].size() == on.comp[r][src].size(), "comp size");
            for (size_t i = 0; i < off.comp[r][src].size(); ++i)
                comp_byte_diffs += (off.comp[r][src][i] != on.comp[r][src][i]);
            CHECK_TRUE(off.idx_k[r][src].size() == on.idx_k[r][src].size(), "idx_k size");
            for (size_t i = 0; i < off.idx_k[r][src].size(); ++i)
                idx_byte_diffs += (off.idx_k[r][src][i] != on.idx_k[r][src][i]);
        }
        CHECK_TRUE(!off.last_logits[r].empty() && off.last_logits[r].size() == on.last_logits[r].size(), "full logits captured");
        const auto* la = reinterpret_cast<const uint8_t*>(off.last_logits[r].data());
        const auto* lb = reinterpret_cast<const uint8_t*>(on.last_logits[r].data());
        for (size_t i = 0; i < off.last_logits[r].size() * sizeof(float); ++i)
            logit_byte_diffs += (la[i] != lb[i]);
    }
    const bool score_bits_eq = (std::memcmp(off.score.data(), on.score.data(), sizeof(off.score)) == 0);
    const bool head = score_bits_eq && (off.tok == on.tok);
    const bool exact = (ring_diffs == 0 && comp_byte_diffs == 0 && idx_byte_diffs == 0 &&
                        logit_byte_diffs == 0 && head);
    std::printf("swab OFF vs ON %s token %d/%d score %.17g/%.17g strict_bytes(ring=%zu comp=%zu idxk=%zu logits=%zu) chunks=%d\n",
                exact ? "EXACT" : "DIFF", off.tok[0], on.tok[0], off.score[0], on.score[0],
                ring_diffs, comp_byte_diffs, idx_byte_diffs, logit_byte_diffs, total_eligible_chunks);
    std::fflush(stdout);
    return exact ? 0 : 1;
}
#endif

int compare_turns(Rig& rig, const std::vector<int>& ends, const char* turns_mode) {
    std::string d0, d1, d2;
    const bool use_p32k = (turns_mode != nullptr && std::strcmp(turns_mode, "p32k") == 0);
    const bool use_micro = (turns_mode != nullptr && std::strcmp(turns_mode, "micro") == 0);
    const bool set_pp = turns_mode != nullptr && !use_p32k && !use_micro;
    double ms_cold = 0.0, ms_got = 0.0;
    static std::map<int, EndState> colds;
    const bool repeat = colds.empty(); // check once that the cold run repeats
    // Always qualify parity against an explicitly coupled sequential reference.
    auto run_coupled_ref = [&](std::string* diag_out) -> EndState {
        const char* prev_dec = std::getenv("DS41_W2_DECOUPLED_TX");
        const bool had_prev = (prev_dec != nullptr);
        const std::string saved_dec = had_prev ? prev_dec : "";
        setenv("DS41_W2_DECOUPLED_TX", "0", 1);
        EndState r = run_turns(rig, {ends.back()}, diag_out, false, &ms_cold);
        if (had_prev) setenv("DS41_W2_DECOUPLED_TX", saved_dec.c_str(), 1);
        else          unsetenv("DS41_W2_DECOUPLED_TX");
        return r;
    };
    if (!colds.count(ends.back())) colds[ends.back()] = run_coupled_ref(&d0);
    const EndState& cold = colds[ends.back()];
    const EndState again = repeat ? run_coupled_ref(&d1) : cold;
    const char* env = std::getenv("DS41_PREFILL_PINGPONG");
    const std::string saved = env ? env : "";
    if (set_pp) setenv("DS41_PREFILL_PINGPONG", turns_mode, 1);
    uint64_t paired_dec_tx_calls = 0;
    const EndState got = run_turns(rig, ends, &d2, use_p32k, &ms_got, &paired_dec_tx_calls, use_micro);
    if (set_pp) setenv("DS41_PREFILL_PINGPONG", saved.c_str(), 1);
    std::printf("%s%sTURNS%s\n", d0.empty() ? "" : "COLD", d0.empty() ? "" : (d0 + "\n").c_str(), d2.c_str());
    if (use_p32k) {
        // P1-3: Assert exact paired invocations, joint 32K W1/W3 passes, W2 variant,
        // L20 disposition, and per-chunk decoupled TX band counts on EVERY rank!
        uint64_t expect_inv = 0;
        uint64_t expect_dec_c0 = 0;
        uint64_t expect_dec_c1 = 0;
        uint64_t expect_early_rx_waits = 0;
        uint64_t expect_late_rx_waits = 0;
        int last_pair_end = 0;
        int last_pair_p = 0;
        auto env_bool_def = [](const char* name, bool def) {
            const char* v = std::getenv(name);
            return (!v || v[0] == '\0') ? def : (std::atoi(v) != 0);
        };
        const bool dmr_tx_on   = env_bool_def("DS41_W2_DIRECT_MR_TX", true);
        const bool resw2_on    = env_bool_def("DS41_W2_P42A_RESW2", false);
        const bool p24a_on     = env_bool_def("DS41_W2_P24A", true);
        const bool unblk_c1_on = ds41::paired_32k::env_paired_32k_unblocked_c1() && dmr_tx_on;
        const bool ced_exact   = env_bool_def("DS41_CED_EXACT_TRIM", true);
        const int dec_mode_eff = (ds41::paired_32k::env_paired_32k_w2_decoupled_tx_allowed() &&
                                  dmr_tx_on && !resw2_on)
            ? ds41::prefill_p24a::env_w2_decoupled_tx_mode() : 0;
        const int half_pref = ds41::prefill_p16b::resolve_h16_preferred_bands(
            ds41::prefill_p16b::env_h16_w2_bands(),
            ds41::prefill_p16b::env_w2_direct_mr_bands(), false);
        auto chunk_dec_bands = [&](int m_c) -> uint64_t {
            if (dec_mode_eff <= 0) return 0ULL;
            auto pp_cfg = ds41::pingpong::PingPongConfig::from_env();
            pp_cfg.total_tokens = m_c;
            pp_cfg.min_pingpong_tokens = rig.rts[0].pingpong_min_rows();
            if (pp_cfg.requested_mode == ds41::pingpong::PingPongMode::kAuto) {
                pp_cfg.requested_mode = ds41::pingpong::PingPongMode::kHybrid16kW1W3;
                pp_cfg.min_pingpong_tokens = ds41::pingpong::kMinPingPongChunkTokens;
                pp_cfg.auto_min_pingpong_tokens = ds41::pingpong::kAutoPingPongMinTokens;
            }
            const auto sel = ds41::pingpong::select_pingpong_mode(pp_cfg);
            if (!sel.split.valid) return 0ULL;
            const auto wa = ds41::prefill_p16b::plan_w2_direct_mr_bands(
                sel.split.a_tokens, ds41::kHiddenSize,
                InProcTp4DirectMrComm::kMaxSlotQBytes, 0, 0, half_pref);
            const auto wb = ds41::prefill_p16b::plan_w2_direct_mr_bands(
                sel.split.b_tokens, ds41::kHiddenSize,
                InProcTp4DirectMrComm::kMaxSlotQBytes, 0, 0, half_pref);
            const bool dec_ok = ds41::prefill_p24a::can_use_w2_decoupled_tx_split_ab(
                dec_mode_eff, resw2_on,
                wa.valid, wa.num_bands, wa.q_elems * sizeof(float),
                wb.valid, wb.num_bands, wb.q_elems * sizeof(float),
                ds41::comm::kGpuDirectRingPairwiseMinBytes,
                /*has_decoupled_hooks=*/true,
                ds41::comm::kGpuDirectRingSlots);
            return dec_ok
                ? static_cast<uint64_t>(ds41::kNumEncoderLayers) *
                      static_cast<uint64_t>(wa.num_bands + wb.num_bands)
                : 0ULL;
        };
        auto add_chunk_rx_waits = [&](uint64_t chunk_total_bands) {
            if (chunk_total_bands == 0ULL) return;
            const uint64_t bands_per_layer = chunk_total_bands / static_cast<uint64_t>(ds41::kNumEncoderLayers);
            if (bands_per_layer > static_cast<uint64_t>(ds41::comm::kGpuDirectRingSlots)) {
                const uint64_t wrap_waits = static_cast<uint64_t>(ds41::kNumEncoderLayers) *
                    (bands_per_layer - static_cast<uint64_t>(ds41::comm::kGpuDirectRingSlots));
                if (dec_mode_eff >= 2) expect_late_rx_waits  += wrap_waits;
                else                   expect_early_rx_waits += wrap_waits;
            }
        };
        {
            int cur = 0;
            for (const int P : ends) {
                if (P < 0) break; // prefix resume switches to slot 1 where paired-32K is disabled
                while (cur < P) {
                    const int rem = P - cur;
                    if (cur % 16384 == 0 && rem >= 16384 + ds41::paired_32k::kMinSecondChunkTokens) {
                        const int m2 = std::min(16384, rem - 16384);
                        ++expect_inv;
                        const uint64_t b0 = chunk_dec_bands(16384);
                        const uint64_t b1 = chunk_dec_bands(m2);
                        expect_dec_c0 += b0;
                        expect_dec_c1 += b1;
                        if (unblk_c1_on && b0 > 0ULL && b1 > 0ULL) {
                            add_chunk_rx_waits(b0 + b1);
                        } else {
                            add_chunk_rx_waits(b0);
                            add_chunk_rx_waits(b1);
                        }
                        cur += 16384 + m2;
                        last_pair_end = cur;
                        last_pair_p = P;
                    } else {
                        cur += std::min(16384, rem);
                    }
                }
            }
        }
        const uint64_t expect_w13 = expect_inv * static_cast<uint64_t>(ds41::kNumEncoderLayers);
        const uint64_t expect_unblk_layers = unblk_c1_on ? expect_w13 : 0ULL;
        const int c1_win_tail  = ced_exact
            ? ds41::runtime::ced_exact_win_tail_for_layer(20)
            : ds41::runtime::ced_keep_tail_for_layer(20);
        const bool last_pair_handoff =
            (last_pair_end == last_pair_p) || ((last_pair_p - last_pair_end) < c1_win_tail);
        // Paired-32K always forces stock Split W2 because Dual-MB W2 is unsafe here (even if DS41_W2_P24A_DUAL_MB=1).
        const ds41::paired_32k::W2Variant expect_w2 =
            !dmr_tx_on ? ds41::paired_32k::W2Variant::kStagedRs
            : (resw2_on ? ds41::paired_32k::W2Variant::kResW2
            : (p24a_on ? ds41::paired_32k::W2Variant::kSplitP24aDmr
                       : ds41::paired_32k::W2Variant::kSplitP16bDmr));
        const ds41::paired_32k::L20Disposition expect_l20 =
            (expect_inv == 0) ? ds41::paired_32k::L20Disposition::kNone
            : (last_pair_handoff ? ds41::paired_32k::L20Disposition::kChunk1Handoff
                                 : ds41::paired_32k::L20Disposition::kBothEarlyExit);

        for (int r = 0; r < 4; ++r) {
            const auto& pd = rig.rts[r].paired_32k_diag();
            const bool counts_ok =
                (pd.paired_invocations == expect_inv) &&
                (pd.joint_w1w3_passes == expect_w13) &&
                (pd.unblocked_c1_layers == expect_unblk_layers) &&
                (pd.fallback_invocations == 0ULL) &&
                (pd.decoupled_tx_bands_c0 == expect_dec_c0) &&
                (pd.decoupled_tx_bands_c1 == expect_dec_c1) &&
                (pd.decoupled_early_rx_waits == expect_early_rx_waits) &&
                (pd.decoupled_late_rx_waits == expect_late_rx_waits);
            const bool w2_ok = (expect_inv == 0) ||
                (pd.last_w2_variant_c0 == expect_w2 && pd.last_w2_variant_c1 == expect_w2);
            const bool l20_ok = (pd.last_l20_disp == expect_l20);
            if (!counts_ok || !w2_ok || !l20_ok) {
                std::fprintf(stderr,
                    "FAIL P1-3 rank=%d P=%d: inv=%llu/%llu w13=%llu/%llu fb=%llu(%s) w2=%u/%u(expect %u) l20=%u(expect %u) dec_c0=%llu/%llu dec_c1=%llu/%llu early_rx=%llu/%llu late_rx=%llu/%llu\n",
                    r, ends.back(),
                    static_cast<unsigned long long>(pd.paired_invocations),
                    static_cast<unsigned long long>(expect_inv),
                    static_cast<unsigned long long>(pd.joint_w1w3_passes),
                    static_cast<unsigned long long>(expect_w13),
                    static_cast<unsigned long long>(pd.fallback_invocations),
                    pd.last_fallback_reason,
                    static_cast<unsigned>(pd.last_w2_variant_c0),
                    static_cast<unsigned>(pd.last_w2_variant_c1),
                    static_cast<unsigned>(expect_w2),
                    static_cast<unsigned>(pd.last_l20_disp),
                    static_cast<unsigned>(expect_l20),
                    static_cast<unsigned long long>(pd.decoupled_tx_bands_c0),
                    static_cast<unsigned long long>(expect_dec_c0),
                    static_cast<unsigned long long>(pd.decoupled_tx_bands_c1),
                    static_cast<unsigned long long>(expect_dec_c1),
                    static_cast<unsigned long long>(pd.decoupled_early_rx_waits),
                    static_cast<unsigned long long>(expect_early_rx_waits),
                    static_cast<unsigned long long>(pd.decoupled_late_rx_waits),
                    static_cast<unsigned long long>(expect_late_rx_waits));
                CHECK_TRUE(false, "paired-32K counter/W2/L20/decoupled-band mismatch");
            }
        }
        if (dec_mode_eff > 0 && expect_inv > 0) {
            CHECK_TRUE(expect_dec_c0 > 0,
                       "paired-32K decoupled TX expected >0 bands for Chunk 0 (M1=16384)");
            if (ends.back() >= 32768) {
                CHECK_TRUE(expect_dec_c1 > 0,
                           "paired-32K decoupled TX expected >0 bands for Chunk 1 (M2=16384)");
            }
            CHECK_TRUE(paired_dec_tx_calls >= expect_dec_c0 + expect_dec_c1,
                       "DS41_W2_DECOUPLED_TX enabled for paired-32K but comm decoupled TX count below expected bands");
        }
        std::printf("TIMING P=%d stock_16k_ms=%.2f paired_32k_ms=%.2f delta_ms=%.2f paired_inv=%llu joint_w1w3=%llu w2=%u l20=%u dec_tx=%llu(c0=%llu,c1=%llu)\n",
                    ends.back(), ms_cold, ms_got, ms_got - ms_cold,
                    static_cast<unsigned long long>(expect_inv),
                    static_cast<unsigned long long>(expect_w13),
                    static_cast<unsigned>(rig.rts[0].paired_32k_diag().last_w2_variant_c0),
                    static_cast<unsigned>(rig.rts[0].paired_32k_diag().last_l20_disp),
                    static_cast<unsigned long long>(paired_dec_tx_calls),
                    static_cast<unsigned long long>(rig.rts[0].paired_32k_diag().decoupled_tx_bands_c0),
                    static_cast<unsigned long long>(rig.rts[0].paired_32k_diag().decoupled_tx_bands_c1));
    }
    if (use_micro) {
        CHECK_TRUE(cold.chunk_diags.size() == size_t((ends.back() + 16383) / 16384), "one cold chunk per 16,384 rows");
        bool used = false;
        for (size_t k = size_t(ends.front() / 16384); k < cold.chunk_diags.size(); ++k) used |= cublaslt_gemms(cold.chunk_diags[k]) > 0;
        g_micro_vs_cublaslt += used;
    }
    int bad = 0;
    for (int pass = repeat ? 0 : 1; pass < 2; ++pass) {
        const EndState& x = pass ? got : again;
        const size_t per = size_t(ds41::kSwaWindow) * ds41::kHeadDim;
        std::string layers;
        for (size_t L = 0; L * per < cold.ring[0].size(); ++L) {
            size_t n = 0;
            for (int r = 0; r < 4; ++r)
                for (size_t i = L * per; i < (L + 1) * per; ++i) n += cold.ring[r][i] != x.ring[r][i];
            if (n) layers += " L" + std::to_string(L) + ":" + std::to_string(n);
        }
        for (int src = 0; src < ds41::kNumKvSources; ++src) {
            int n = 0, first = -1, zeros = 0;
            std::string where;
            for (int r = 0; r < 4; ++r) {
                const auto &a = cold.comp[r][src], &b = x.comp[r][src];
                CHECK_TRUE(a.size() == b.size(), "compressed length");
                for (size_t e = 0; e * 288 < a.size(); ++e)
                {
                    bool bytes = true;
                    const bool ok_entry = same_entry(&a[e * 288], &b[e * 288], &bytes);
                    // P1-3: Paired-32K requires strict byte-exact equality (even signed zero!). So does micro.
                    if (!ok_entry || ((use_p32k || use_micro) && !bytes)) {
                        if (n++ == 0) first = int(e);
                        if (r == 0 && where.size() < 160) {
                            int nibbles = 0, scales = 0;
                            for (int i = 0; i < 256; ++i) nibbles += ((a[e * 288 + i] ^ b[e * 288 + i]) & 15) != 0, nibbles += ((a[e * 288 + i] ^ b[e * 288 + i]) >> 4) != 0;
                            for (int i = 256; i < 288; ++i) scales += a[e * 288 + i] != b[e * 288 + i];
                            where += " " + std::to_string(e) + "(" + std::to_string(nibbles) + "v," + std::to_string(scales) + "s)";
                        }
                    }
                    else zeros += !bytes;
                }
            }
            if (n) std::printf("  source %d: %d entries over 4 ranks, rank 0 (values, scales):%s\n", src, n, where.c_str());
            if (zeros) std::printf("  source %d: %d entries differ only in the sign of zero\n", src, zeros);
            if (n) layers += " comp" + std::to_string(src) + ":" + std::to_string(n) + "@" + std::to_string(first);

            // P1-3: Compare compressed index-key pool bytes verbatim across all 4 ranks!
            size_t idx_byte_diffs = 0;
            for (int r = 0; r < 4; ++r) {
                const auto &ia = cold.idx_k[r][src], &ib = x.idx_k[r][src];
                CHECK_TRUE(ia.size() == ib.size(), "idx_k length");
                for (size_t bi = 0; bi < ia.size(); ++bi) idx_byte_diffs += (ia[bi] != ib[bi]);
            }
            if (idx_byte_diffs) layers += " idxk" + std::to_string(src) + ":" + std::to_string(idx_byte_diffs);
        }
        // P1-3: Compare full last-row local vocab logits byte-for-byte across all 4 ranks!
        size_t logit_byte_diffs = 0;
        for (int r = 0; r < 4; ++r) {
            const auto &la = cold.last_logits[r], &lb = x.last_logits[r];
            CHECK_TRUE(la.size() == lb.size(), "last_logits length");
            if (std::memcmp(la.data(), lb.data(), la.size() * sizeof(float)) != 0) {
                for (size_t i = 0; i < la.size(); ++i) {
                    uint32_t ua = 0, ub = 0;
                    std::memcpy(&ua, &la[i], 4); std::memcpy(&ub, &lb[i], 4);
                    if (ua != ub) ++logit_byte_diffs;
                }
            }
        }
        if (logit_byte_diffs) layers += " logits:" + std::to_string(logit_byte_diffs);
        const bool score_eq = (use_p32k || use_micro)
            ? (std::memcmp(cold.score.data(), x.score.data(), cold.score.size() * sizeof(double)) == 0)
            : (cold.score == x.score);
        const bool head = score_eq && cold.tok == x.tok;
        const bool same = layers.empty() && head;
        std::printf("%s %s token %d/%d score %.17g/%.17g state diffs%s\n", pass ? "turns vs cold" : "cold repeat  ",
                    same ? "SAME" : "DIFF", cold.tok[0], x.tok[0], cold.score[0], x.score[0],
                    layers.empty() ? " none" : layers.c_str());
        std::fflush(stdout);
        CHECK_TRUE(pass || same, "the cold prefill does not repeat: the harness is not deterministic");
        bad += !same;
    }
    int at = 0, smallest = 16384;
    for (int P : ends) {
        if (P < 0) at = -P;
        for (; at < P; at += std::min(16384, P - at)) smallest = std::min(smallest, P - at);
    }
    // P1-3: Never exempt small-tail mismatches during paired-32K qualification!
    if (use_p32k || use_micro) return bad;
    return bad && smallest > ds41::prefix_resume::kBinvSmallMaxM;
}

#ifndef MINV_RIG_ONLY
struct Prompt {
    int len = 0, text = 0; // tokens token_at(text) ... token_at(text + len - 1)
    bool operator<(const Prompt& o) const { return len != o.len ? len < o.len : text < o.text; }
};
struct PromptState {
    EndState es;
    std::array<ds41::runtime::SlotStateCheckpoint, 4> snap; // pending 2:1 rows and last hidden state
};

// One forward over whole prompts in slots first_slot, first_slot + 1, ... with the arguments the engine
// uses: a single prompt goes through the single-slot CED path, several through the batched path.
std::vector<PromptState> run_prompts(Rig& rig, const std::vector<Prompt>& prompts, int first_slot = 0) {
    const int n = int(prompts.size());
    CHECK_TRUE(n >= 1 && first_slot + n <= g_rig_slots, "multi: not enough slots");
    std::vector<int32_t> s, tok, pos;
    std::vector<int> tail;
    for (int k = 0; k < n; ++k) {
        const int slot = first_slot + k;
        for (auto& rt : rig.rts) {
            CHECK_TRUE(rt.kv_pool().reset_slot(slot), "reset_slot");
            rt.clear_slot_state_fault(slot);
        }
        rig.slot_text[size_t(slot)] = prompts[size_t(k)].text;
        for (int i = 0; i < prompts[size_t(k)].len; ++i) {
            s.push_back(slot);
            tok.push_back(token_at(prompts[size_t(k)].text + i));
            pos.push_back(i);
        }
        tail.push_back(int(s.size()) - 1);
    }
    const int M = int(s.size());
    CHECK_TRUE(M <= ds41::kPrefillBatchMaxRows, "multi: more rows than the engine batches");
    rig.comm.reset_counters();
    rig.chunk_start = 0;
    rig.chunk_rows = M;
    rig.batch_engram_mode = n > 1;
    const size_t v_local = size_t(rig.ws[0].head_weight().rows);
    std::vector<PromptState> out(static_cast<size_t>(n));
    std::array<std::vector<float>, 4> logits;
    const uint32_t prompt_total_len = n == 1 ? uint32_t(M) : (M <= ds41::runtime::kDecodeGraphMaxM ? 1u : 0u);
    const auto t_fwd = std::chrono::steady_clock::now();
    std::array<std::thread, 4> th;
    for (int r = 0; r < 4; ++r) th[r] = std::thread([&, r]() {
        logits[r].assign(size_t(n) * v_local, 0.f);
        ds41::runtime::ForwardOutput fo{};
        fo.lm_head_last_row_only = n == 1;
        fo.lm_head_slice_tails_only = n > 1 && M > n;
        fo.h_local_logits_out = logits[r].data();
        fo.h_local_logits_rows = n;
        fo.h_local_logits_slice_tails = fo.lm_head_slice_tails_only;
        std::string err;
        CHECK_TRUE(rig.rts[r].forward_tokens(s.data(), tok.data(), pos.data(), M, nullptr, &fo, nullptr, nullptr,
                                             &err, prompt_total_len), err.c_str());
        CHECK_TRUE(int(fo.sampled.size()) == M, "one sampled entry per batch row");
        for (int k = 0; k < n; ++k) {
            EndState& es = out[size_t(k)].es;
            es.score[r] = fo.sampled[size_t(tail[size_t(k)])].best_score;
            es.tok[r] = fo.sampled[size_t(tail[size_t(k)])].token_id;
            es.last_logits[r].assign(logits[r].begin() + long(size_t(k) * v_local),
                                     logits[r].begin() + long(size_t(k + 1) * v_local));
        }
    });
    for (auto& t : th) t.join();
    g_last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_fwd).count();
    rig.batch_engram_mode = false;
    for (int k = 0; k < n; ++k) {
        const int slot = first_slot + k;
        for (int r = 0; r < 4; ++r) {
            std::string err;
            CHECK_TRUE(rig.rts[r].checkpoint_slot_state(slot, out[size_t(k)].snap[size_t(r)], &err), err.c_str());
        }
        capture_slot(rig, slot, out[size_t(k)].es);
        rig.slot_text[size_t(slot)] = 0;
    }
    return out;
}

// Every byte a later step can read. Empty: identical.
std::string prompt_diffs(const PromptState& a, const PromptState& b, int len) {
    std::string d;
    auto add = [&](const std::string& what, size_t n) { if (n) d += " " + what + ":" + std::to_string(n); };
    auto bytes = [](const auto& x, const auto& y) {
        CHECK_TRUE(x.size() == y.size(), "multi: state size");
        const auto* p = reinterpret_cast<const uint8_t*>(x.data());
        const auto* q = reinterpret_cast<const uint8_t*>(y.data());
        size_t n = 0;
        for (size_t i = 0; i < x.size() * sizeof(x[0]); ++i) n += p[i] != q[i];
        return n;
    };
    // reset_slot keeps the ring memory: a prompt below 128 tokens fills only its first rows.
    const size_t row = ds41::kHeadDim, per = size_t(ds41::kSwaWindow) * row;
    const size_t used = size_t(std::min(len, ds41::kSwaWindow)) * row;
    CHECK_TRUE(a.es.ring[0].size() == size_t(ds41::kNumLayers) * per, "multi: rings of all layers");
    for (size_t L = 0; L < size_t(ds41::kNumLayers); ++L) {
        size_t n = 0;
        for (int r = 0; r < 4; ++r)
            for (size_t i = L * per; i < L * per + used; ++i) n += a.es.ring[r][i] != b.es.ring[r][i];
        add("L" + std::to_string(L), n);
    }
    for (int src = 0; src < ds41::kNumKvSources; ++src) {
        size_t comp = 0, idx = 0;
        for (int r = 0; r < 4; ++r) {
            comp += bytes(a.es.comp[r][src], b.es.comp[r][src]);
            idx += bytes(a.es.idx_k[r][src], b.es.idx_k[r][src]);
        }
        add("comp" + std::to_string(src), comp);
        add("idxk" + std::to_string(src), idx);
    }
    size_t carry = 0, hidden = 0, logits = 0;
    for (int r = 0; r < 4; ++r) {
        const auto &x = a.snap[size_t(r)], &y = b.snap[size_t(r)];
        carry += x.comp_len != y.comp_len || x.carry_pos != y.carry_pos;
        for (size_t c = 0; c < x.carry_pos.size(); ++c) {
            if (x.carry_pos[c] < 0) continue; // nothing pending: the arrays hold old values
            for (size_t i = c * row; i < (c + 1) * row; ++i) {
                carry += std::memcmp(&x.carry_ckv[i], &y.carry_ckv[i], 4) != 0;
                carry += std::memcmp(&x.carry_cscore[i], &y.carry_cscore[i], 4) != 0;
            }
        }
        hidden += bytes(x.last_hidden_bf16, y.last_hidden_bf16);
        logits += bytes(a.es.last_logits[r], b.es.last_logits[r]);
    }
    add("pending", carry);
    add("hidden", hidden);
    add("logits", logits);
    add("score", std::memcmp(a.es.score.data(), b.es.score.data(), sizeof(a.es.score)) != 0);
    add("token", a.es.tok != b.es.tok);
    return d;
}

int compare_multi(Rig& rig, const std::vector<int>& lens) {
    static std::map<Prompt, PromptState> solos;
    std::vector<Prompt> prompts;
    std::map<int, int> seen;
    int M = 0;
    for (int len : lens) {
        CHECK_TRUE(len >= 1 && len <= 512, "multi: the engine batches prompts of 1..512 tokens");
        prompts.push_back({len, 97 * len + 5003 * seen[len]++}); // every slot gets its own text
        M += len;
    }
    for (const Prompt& p : prompts) {
        if (solos.count(p)) continue;
        const bool first = solos.empty();
        solos[p] = std::move(run_prompts(rig, {p})[0]);
        if (first) { // a solo run must repeat, in any slot
            const std::string d = prompt_diffs(solos[p], run_prompts(rig, {p}, g_rig_slots - 1)[0], p.len);
            std::printf("multi solo repeat P=%d %s%s\n", p.len, d.empty() ? "SAME" : "DIFF", d.c_str());
            CHECK_TRUE(d.empty(), "a solo prefill does not repeat: the harness is not deterministic");
        }
    }
    const std::vector<PromptState> batch = run_prompts(rig, prompts);
    int bad = 0;
    for (size_t k = 0; k < prompts.size(); ++k) {
        const PromptState& solo = solos[prompts[k]];
        const std::string d = prompt_diffs(solo, batch[k], prompts[k].len);
        std::printf("multi M=%d slot=%zu P=%d %s token %d/%d score %.17g/%.17g state diffs%s\n",
                    M, k, prompts[k].len, d.empty() ? "SAME" : "DIFF", solo.es.tok[0], batch[k].es.tok[0],
                    solo.es.score[0], batch[k].es.score[0], d.empty() ? " none" : d.c_str());
        bad += !d.empty();
    }
    std::printf("multi M=%d: %d of %zu prompts differ from their solo prefill\n", M, bad, prompts.size());
    std::fflush(stdout);
    return bad;
}

int compare_sp(Rig& rig, const std::vector<int>& lens) {
    namespace pr = ds41::prefix_resume;
    const char* env = std::getenv("DS41_SP_MIN_M");
    const std::string saved = env ? env : "";
    auto set_sp_min = [&](int rows) { // 0: back to the setting of the environment
        if (rows > 0) setenv("DS41_SP_MIN_M", std::to_string(rows).c_str(), 1);
        else if (env) setenv("DS41_SP_MIN_M", saved.c_str(), 1);
        else          unsetenv("DS41_SP_MIN_M");
    };
    const int sp_min = pr::sp_min_rows_from_env(/*binv=*/true, ds41::kWorldSize);
    rig.engram_quarters = true;
    // Layers of the last forward that ran SP and Cyclic-4 SP, the same on every rank.
    auto layers = [&](bool want_sp, bool want_c4) {
        const auto d = rig.rts[0].last_prefill_diag();
        for (auto& rt : rig.rts)
            CHECK_TRUE(rt.last_prefill_diag().sp_layers == d.sp_layers && rt.last_prefill_diag().c4_layers == d.c4_layers,
                       "sp: ranks took different paths");
        CHECK_TRUE((d.sp_layers > 0) == want_sp && (d.c4_layers > 0) == want_c4, "sp: a chunk took the wrong path");
        CHECK_TRUE(cublaslt_gemms({rig.rts[0].last_prefill_diag(), rig.rts[1].last_prefill_diag(),
                                   rig.rts[2].last_prefill_diag(), rig.rts[3].last_prefill_diag()}) == 0,
                   "sp: a chunk of <= 2,048 rows used cuBLASLt");
        return "sp=" + std::to_string(d.sp_layers) + " c4=" + std::to_string(d.c4_layers);
    };
    static std::map<Prompt, PromptState> fillers;
    const std::vector<Prompt> small = {{16, 97 * 16}, {129, 97 * 129}};
    for (const Prompt& p : small)
        if (!fillers.count(p)) fillers[p] = std::move(run_prompts(rig, {p})[0]);
    int bad = 0;
    for (const int len : lens) {
        CHECK_TRUE(len >= 1 && len + 145 <= ds41::kPrefillBatchMaxRows, "sp: 1..1,903 tokens");
        const Prompt p{len, 131 * len};
        const bool sp = len >= sp_min;
        const bool c4 = sp && len > 4 * 127 + 1; // Cyclic-4 needs a trapezoid that is wider than one window
        const PromptState solo = std::move(run_prompts(rig, {p})[0]);
        const std::string path = layers(sp, c4);
        auto report = [&](const char* what, const std::string& how, const PromptState& a, const PromptState& b, int n) {
            const std::string d = prompt_diffs(a, b, n);
            std::printf("sp P=%d (%s) against %s (%s) %s token %d/%d state diffs%s\n", len, path.c_str(), what, how.c_str(),
                        d.empty() ? "SAME" : "DIFF", a.es.tok[0], b.es.tok[0], d.empty() ? " none" : d.c_str());
            bad += !d.empty();
        };
        set_sp_min(std::max(len, pr::kBinvSmallMaxM) + 1);
        const PromptState replicated = std::move(run_prompts(rig, {p})[0]);
        const std::string rep_path = layers(false, false);
        set_sp_min(0);
        report("replicated", rep_path, solo, replicated, len);
        if (sp) {
            // What a turn runs whose image lies in the cached prefix. Below the SP threshold such a
            // chunk keeps the small-batch kernels and is not comparable.
            for (auto& rt : rig.rts) { rt.set_vision_enabled(true); rt.set_next_vision_class(true); }
            const PromptState vision = std::move(run_prompts(rig, {p})[0]);
            const std::string vis_path = layers(true, c4);
            for (auto& rt : rig.rts) rt.set_vision_enabled(false);
            report("vision class", vis_path, solo, vision, len);
        }
        const std::vector<PromptState> batch = run_prompts(rig, {small[0], p, small[1]});
        const std::string batch_path = layers(len + 145 >= sp_min, false);
        report("batch", batch_path, solo, batch[1], len);
        report("batch, 16-token prompt", batch_path, fillers[small[0]], batch[0], small[0].len);
        report("batch, 129-token prompt", batch_path, fillers[small[1]], batch[2], small[1].len);
        std::fflush(stdout);
    }
    rig.engram_quarters = false;
    std::printf("sp: %d differences over %zu prompts\n", bad, lens.size());
    std::fflush(stdout);
    return bad;
}

// DS41_FORCE_PREFILL_FAST: every bit, the default 15 and all together against 0, in one process.
int compare_fast(Rig& rig, const std::vector<int>& nums) {
    const char* env = std::getenv("DS41_FORCE_PREFILL_FAST");
    const std::string saved = env ? env : "";
    const bool turns = nums[0] > ds41::prefix_resume::kBinvSmallMaxM;
    CHECK_TRUE(!turns || nums.size() > 1, "fast: a long prompt needs at least one turn");
    constexpr int kSettings[] = {0, 2, 4, 8, 16, 15, 31};
    constexpr int kRuns = 5; // the first warms up, the median of the others counts
    rig.engram_quarters = true;
    int bad = 0;
    TurnBase base_state;
    std::string how;
    auto turn = [&](int end, TurnBase& after) {
        return run_turns(rig, {end}, &how, false, nullptr, nullptr, /*micro=*/true, base_state.at ? &base_state : nullptr, &after);
    };
    if (turns) {
        setenv("DS41_FORCE_PREFILL_FAST", "0", 1);
        TurnBase first;
        turn(nums[0], first);
        base_state = std::move(first);
    }
    for (size_t k = turns ? 1 : 0; k < nums.size(); ++k) {
        TurnBase next; // the next turn starts from the state that flag 0 leaves
        const int rows = turns ? nums[k] - nums[k - 1] : nums[k];
        CHECK_TRUE(rows >= 1 && rows <= 1024, "fast: turns and prompts of 1..1,024 tokens");
        PromptState want;
        double base = 0.0;
        for (const int setting : kSettings) {
            setenv("DS41_FORCE_PREFILL_FAST", std::to_string(setting).c_str(), 1);
            PromptState got;
            std::vector<double> ms;
            for (int i = 0; i < kRuns; ++i) {
                if (turns) {
                    TurnBase after;
                    got.es = turn(nums[k], after);
                    got.snap = after.snap;
                    if (setting == 0) next = std::move(after);
                } else {
                    got = std::move(run_prompts(rig, {Prompt{rows, 131 * rows}})[0]);
                }
                if (i > 0) ms.push_back(g_last_forward_ms);
            }
            std::sort(ms.begin(), ms.end());
            const double med = 0.5 * (ms[(ms.size() - 1) / 2] + ms[ms.size() / 2]);
            const auto d = rig.rts[0].last_prefill_diag();
            if (setting == 0) { want = std::move(got); base = med; got = want; }
            const std::string diff = prompt_diffs(want, got, turns ? nums[k] : rows);
            std::printf("fast %s%d rows, DS41_FORCE_PREFILL_FAST=%-2d %s forward %8.2f ms (%+.2f) sp=%d c4=%d state diffs%s\n",
                        turns ? (std::to_string(nums[k - 1]) + "+").c_str() : "", rows, setting, diff.empty() ? "SAME" : "DIFF",
                        med, med - base, d.sp_layers, d.c4_layers, diff.empty() ? " none" : diff.c_str());
            std::fflush(stdout);
            bad += !diff.empty();
        }
        if (turns) base_state = std::move(next);
    }
    if (env) setenv("DS41_FORCE_PREFILL_FAST", saved.c_str(), 1);
    else     unsetenv("DS41_FORCE_PREFILL_FAST");
    rig.engram_quarters = false;
    std::printf("fast: %d settings differ from 0\n", bad);
    std::fflush(stdout);
    return bad;
}
#endif

} // namespace

#ifndef MINV_RIG_ONLY // the rig is also used by test_glp_pingpong_runtime_gpu.cu
int main(int argc, char** argv) {
    // Enforce BINV=1 so externally inherited DS41_BATCH_INVARIANT_EXACT=0 cannot weaken the gate.
    setenv("DS41_BATCH_INVARIANT_EXACT", "1", 1);
    setenv("DS41_SKIP_BOOT_SHA256", "1", 0);
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s [mode:]P1,P2,... [[mode:]P1,P2,... ...]\n", argv[0]);
        return 2;
    }
    bool any_p32k_arg = ds41::paired_32k::env_paired_32k_enabled();
    for (int a = 1; a < argc; ++a) {
        if (std::strncmp(argv[a], "p32k:", 5) == 0) any_p32k_arg = true;
        // One slot per prompt of the batch, and one more for the repeated solo run.
        if (std::strncmp(argv[a], "multi:", 6) == 0)
            g_rig_slots = std::max(g_rig_slots, 2 + int(std::count(argv[a], argv[a] + std::strlen(argv[a]), ',')));
        if (std::strncmp(argv[a], "sp:", 3) == 0) g_rig_slots = std::max(g_rig_slots, 3);
    }
    if (any_p32k_arg) {
        // P1-3: Explicitly ensure CQSP64 all-chunks is enabled for paired-32K qualification.
        setenv("DS41_PREFILL_CQSP64_ALL_CHUNKS", "1", 0);
        setenv("DS41_PREFILL_PAIRED_32K_W1W3", "1", 0);
    }
    if (const char* f = std::getenv("MINV_TOKENS")) {
        std::ifstream in(f, std::ios::binary | std::ios::ate);
        CHECK_TRUE(in.good(), "MINV_TOKENS");
        g_tokens.resize(size_t(in.tellg()) / 4);
        in.seekg(0);
        in.read(reinterpret_cast<char*>(g_tokens.data()), std::streamsize(g_tokens.size() * 4));
    }
    size_t max_kv_tokens = 65536u;
    for (int a = 1; a < argc; ++a) {
        const char* colon = std::strchr(argv[a], ':');
        for (const char* p = colon ? colon + 1 : argv[a]; *p;) {
            char* endp = nullptr;
            const long long raw = std::strtoll(p, &endp, 10);
            CHECK_TRUE(endp != p && (*endp == '\0' || *endp == ','), "invalid test length");
            const unsigned long long mag = (raw < 0)
                ? (static_cast<unsigned long long>(-(raw + 1)) + 1ULL)
                : static_cast<unsigned long long>(raw);
            CHECK_TRUE(mag <= static_cast<unsigned long long>(ds41::kMaxCtx), "test length exceeds kMaxCtx");
            const size_t rounded = ((static_cast<size_t>(mag) + 63u) / 64u) * 64u;
            if (rounded > max_kv_tokens) max_kv_tokens = rounded;
            p = (*endp == ',') ? (endp + 1) : endp;
        }
    }
    auto compare_pf_scratch_off_vs_on = [&](int kv_tokens, const std::vector<int>& ends) -> int {
        const char* prev_env = std::getenv("DS41_PF_SCRATCH");
        const std::string saved = prev_env ? prev_env : "";
        const bool had_env = (prev_env != nullptr);
        auto restore_env = [&]() {
            if (had_env) setenv("DS41_PF_SCRATCH", saved.c_str(), 1);
            else         unsetenv("DS41_PF_SCRATCH");
        };
        EndState off{}, on{};
        std::string d_off, d_on;
        {
            setenv("DS41_PF_SCRATCH", "0", 1);
            auto r_off = std::make_unique<Rig>(kv_tokens);
            for (int r = 0; r < 4; ++r) CHECK_TRUE(!r_off->rts[r].pf_scratch_enabled(), "PF_SCRATCH=0 expected off");
            off = run_turns(*r_off, ends, &d_off, false);
        }
        {
            setenv("DS41_PF_SCRATCH", "1", 1);
            auto r_on = std::make_unique<Rig>(kv_tokens);
            for (int r = 0; r < 4; ++r) CHECK_TRUE(r_on->rts[r].pf_scratch_enabled(), "PF_SCRATCH=1 expected on");
            on = run_turns(*r_on, ends, &d_on, false);
        }
        restore_env();
        std::printf("PFSCRATCH_OFF%s\nPFSCRATCH_ON %s\n", d_off.c_str(), d_on.c_str());
        size_t ring_diffs = 0, comp_byte_diffs = 0, idx_byte_diffs = 0, logit_byte_diffs = 0;
        for (int r = 0; r < 4; ++r) {
            CHECK_TRUE(off.ring[r].size() == on.ring[r].size(), "ring size");
            for (size_t i = 0; i < off.ring[r].size(); ++i) ring_diffs += (off.ring[r][i] != on.ring[r][i]);
            for (int src = 0; src < ds41::kNumKvSources; ++src) {
                CHECK_TRUE(off.comp[r][src].size() == on.comp[r][src].size(), "comp size");
                for (size_t i = 0; i < off.comp[r][src].size(); ++i)
                    comp_byte_diffs += (off.comp[r][src][i] != on.comp[r][src][i]);
                CHECK_TRUE(off.idx_k[r][src].size() == on.idx_k[r][src].size(), "idx_k size");
                for (size_t i = 0; i < off.idx_k[r][src].size(); ++i)
                    idx_byte_diffs += (off.idx_k[r][src][i] != on.idx_k[r][src][i]);
            }
            CHECK_TRUE(!off.last_logits[r].empty() && off.last_logits[r].size() == on.last_logits[r].size(), "full logits captured");
            const auto* la = reinterpret_cast<const uint8_t*>(off.last_logits[r].data());
            const auto* lb = reinterpret_cast<const uint8_t*>(on.last_logits[r].data());
            for (size_t i = 0; i < off.last_logits[r].size() * sizeof(float); ++i)
                logit_byte_diffs += (la[i] != lb[i]);
        }
        const bool score_bits_eq = (std::memcmp(off.score.data(), on.score.data(), sizeof(off.score)) == 0);
        const bool exact = (ring_diffs == 0 && comp_byte_diffs == 0 && idx_byte_diffs == 0 &&
                            logit_byte_diffs == 0 && score_bits_eq && off.tok == on.tok);
        std::printf("pfscratch OFF vs ON %s token %d/%d score %.17g/%.17g strict_bytes(ring=%zu comp=%zu idxk=%zu logits=%zu)\n",
                    exact ? "EXACT" : "DIFF", off.tok[0], on.tok[0], off.score[0], on.score[0],
                    ring_diffs, comp_byte_diffs, idx_byte_diffs, logit_byte_diffs);
        std::fflush(stdout);
        return exact ? 0 : 1;
    };
    int bad = 0;
    std::unique_ptr<Rig> rig_ptr;
    for (int a = 1; a < argc; ++a) {
        std::vector<int> ends;
        const char* colon = std::strchr(argv[a], ':');
        const std::string mode = colon ? std::string(argv[a], size_t(colon - argv[a])) : "";
        for (const char* p = colon ? colon + 1 : argv[a]; *p;) { ends.push_back(std::atoi(p)); while (*p && *p++ != ',') {} }
        if (mode == "pfscratch") {
            rig_ptr.reset();
            bad += compare_pf_scratch_off_vs_on(static_cast<int>(max_kv_tokens), ends);
        } else if (mode == "swab") {
            if (!rig_ptr) rig_ptr = std::make_unique<Rig>(static_cast<int>(max_kv_tokens));
#ifdef DS41_TEST_HOOKS
            bad += compare_swa_boundary_off_vs_on(*rig_ptr, ends);
#else
            std::fprintf(stderr, "swab: mode requires building test_prefill_m_invariance_gpu with -DDS41_TEST_HOOKS=1\n");
            return 2;
#endif
        } else if (mode == "multi") {
            if (!rig_ptr) rig_ptr = std::make_unique<Rig>(static_cast<int>(max_kv_tokens));
            bad += compare_multi(*rig_ptr, ends);
        } else if (mode == "sp") {
            if (!rig_ptr) rig_ptr = std::make_unique<Rig>(static_cast<int>(max_kv_tokens));
            bad += compare_sp(*rig_ptr, ends);
        } else if (mode == "fast") {
            if (!rig_ptr) rig_ptr = std::make_unique<Rig>(static_cast<int>(max_kv_tokens));
            bad += compare_fast(*rig_ptr, ends);
        } else {
            if (!rig_ptr) rig_ptr = std::make_unique<Rig>(static_cast<int>(max_kv_tokens));
            bad += compare_turns(*rig_ptr, ends, colon ? mode.c_str() : nullptr);
        }
    }
    const char* need = std::getenv("MINV_REQUIRE_CUBLASLT");
    if (need && std::atoi(need) != 0) {
        std::printf("micro: %d runs compared with a cold chunk that used cuBLASLt\n", g_micro_vs_cublaslt);
        if (g_micro_vs_cublaslt == 0) {
            std::printf("FAILED: no cold chunk used cuBLASLt, so the run says nothing about it\n");
            return 1;
        }
    }
    std::printf("%s\n", bad ? "FAILED: a continuation or a batch differs from a cold prefill" : "PASSED");
    return bad ? 1 : 0;
}
#endif
