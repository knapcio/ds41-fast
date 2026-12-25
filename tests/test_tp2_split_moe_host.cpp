// ============================================================================
// tests/test_tp2_split_moe_host.cpp — Host Unit Tests for Wave A2 TP=2 GPU
//   Hot-MoE Device Pointer Tables, Prefill Hot-Slice Interleaving, Monotonic
//   CUDA-Graph Step IDs, P0 Divergent __syncwarp Fix, and Fail-Closed Guards
// ============================================================================

#define DS41_TP4_RUNTIME_HOST_TP2_ONLY 1
#include "ds41_tp2_split_moe.cuh"
#include "ds41_tp4_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

static int g_checks = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

static uint32_t f32_bits(float x) noexcept {
    uint32_t b = 0u;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

static std::string read_file_text(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return {};
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::string out(sz > 0 ? static_cast<size_t>(sz) : 0u, '\0');
    if (sz > 0) {
        (void)std::fread(out.data(), 1u, static_cast<size_t>(sz), f);
    }
    std::fclose(f);
    return out;
}

static void test_prefill_hot_slice_partitioning() {
    namespace sp = ds41::tp2_split_moe;

    // 1. Zero hot experts -> 0 slices across all chunk counts
    for (uint32_t nc : {0u, 1u, 2u, 4u, 16u}) {
        CHECK(sp::tp2_prefill_num_hot_slices(0, nc) == 0u);
        const auto s = sp::tp2_prefill_hot_slice(0, nc, 0u);
        CHECK(s.begin == 0 && s.count == 0);
    }

    // 2. Single-chunk or zero-chunk layers -> single contiguous slice [0, n_hot)
    for (int32_t n_hot : {1, 7, 64, 252, 384}) {
        for (uint32_t nc : {0u, 1u}) {
            CHECK(sp::tp2_prefill_num_hot_slices(n_hot, nc) == 1u);
            const auto s0 = sp::tp2_prefill_hot_slice(n_hot, nc, 0u);
            CHECK(s0.begin == 0 && s0.count == n_hot);
            const auto s1 = sp::tp2_prefill_hot_slice(n_hot, nc, 1u);
            CHECK(s1.begin == n_hot && s1.count == 0);
        }
    }

    // 3. Multi-chunk interleaving -> exact contiguous, balanced, disjoint bijection over [0, n_hot)
    for (int32_t n_hot : {1, 2, 5, 7, 16, 63, 64, 128, 252, 267, 384}) {
        for (uint32_t nc : {2u, 3u, 4u, 7u, 8u, 16u, 32u}) {
            const uint32_t ns = sp::tp2_prefill_num_hot_slices(n_hot, nc);
            CHECK(ns == nc);

            int32_t pos = 0;
            int32_t min_cnt = n_hot;
            int32_t max_cnt = 0;
            for (uint32_t i = 0u; i < ns; ++i) {
                const auto sl = sp::tp2_prefill_hot_slice(n_hot, nc, i);
                CHECK(sl.begin == pos);
                CHECK(sl.count >= 0);
                pos += sl.count;
                if (sl.count < min_cnt) min_cnt = sl.count;
                if (sl.count > max_cnt) max_cnt = sl.count;
            }
            CHECK(pos == n_hot);
            CHECK(max_cnt - min_cnt <= 1);
            const auto oob = sp::tp2_prefill_hot_slice(n_hot, nc, ns);
            CHECK(oob.begin == n_hot && oob.count == 0);
        }
    }
}

static void test_prefill_hot_bank_interleaving_0ulp_parity() {
    namespace sp = ds41::tp2_split_moe;
    constexpr int M = 24;
    constexpr int H = 64;
    constexpr int kE = sp::kTp2NumExperts;

    std::mt19937 rng(20261224u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> shared_out(static_cast<size_t>(M) * H);
    std::vector<float> true_partials(static_cast<size_t>(M) * 6u * H);
    for (float& v : shared_out) v = dist(rng);
    for (float& v : true_partials) v = dist(rng);

    std::vector<float> ref_out(static_cast<size_t>(M) * H, 0.0f);
    sp::canonical_combine_f32_host(shared_out.data(), true_partials.data(), ref_out.data(), M, H);

    // Build synthetic CSR routing in canonical ascending expert_id order
    std::vector<std::array<int, 6>> routes(M);
    for (int tok = 0; tok < M; ++tok) {
        std::array<int, 6> pick{};
        for (int s = 0; s < 6; ++s) {
            int e = 0;
            do {
                e = static_cast<int>(rng() % kE);
            } while (std::find(pick.begin(), pick.begin() + s, e) != pick.begin() + s);
            pick[static_cast<size_t>(s)] = e;
        }
        std::sort(pick.begin(), pick.end());
        routes[static_cast<size_t>(tok)] = pick;
    }

    std::vector<int32_t> active_exp, expert_offs{0}, expert_rows;
    std::vector<uint8_t> pair_slot;
    for (int e = 0; e < kE; ++e) {
        const int start = static_cast<int>(expert_rows.size());
        for (int tok = 0; tok < M; ++tok) {
            for (int s = 0; s < 6; ++s) {
                if (routes[static_cast<size_t>(tok)][static_cast<size_t>(s)] == e) {
                    expert_rows.push_back(tok);
                    pair_slot.push_back(static_cast<uint8_t>(s));
                }
            }
        }
        if (static_cast<int>(expert_rows.size()) > start) {
            active_exp.push_back(e);
            expert_offs.push_back(static_cast<int>(expert_rows.size()));
        }
    }
    const int n_act = static_cast<int>(active_exp.size());

    std::array<bool, kE> hot_res{};
    for (int e = 0; e < kE; ++e) {
        hot_res[static_cast<size_t>(e)] = (e < 252);
    }
    const auto sched = sp::split_hot_cold_schedule_host(
        M, n_act, active_exp.data(), expert_offs.data(), expert_rows.data(), pair_slot.data(),
        hot_res.data(), nullptr);

    // Interleave hot slices with cold chunks of size 8 (Mode B default bank size = 8!)
    for (uint32_t chunk_sz : {4u, 8u, 16u}) {
        const uint32_t n_cold = static_cast<uint32_t>(sched.cold_ei_map.size());
        const uint32_t num_chunks = (n_cold + chunk_sz - 1u) / chunk_sz;
        const int32_t n_hot = static_cast<int32_t>(sched.hot_ei_map.size());
        const uint32_t num_hot_slices = sp::tp2_prefill_num_hot_slices(n_hot, num_chunks);

        std::vector<float> split_partials(static_cast<size_t>(M) * 6u * H, -999.0f);
        auto emit_ei = [&](int32_t ei) {
            for (int p = expert_offs[static_cast<size_t>(ei)]; p < expert_offs[static_cast<size_t>(ei + 1)]; ++p) {
                const int tok = expert_rows[static_cast<size_t>(p)];
                const int s = static_cast<int>(pair_slot[static_cast<size_t>(p)]);
                std::memcpy(
                    split_partials.data() + (static_cast<size_t>(tok) * 6u + s) * H,
                    true_partials.data() + (static_cast<size_t>(tok) * 6u + s) * H,
                    static_cast<size_t>(H) * sizeof(float));
            }
        };

        auto emit_hot_slice = [&](uint32_t sidx) {
            const auto sl = sp::tp2_prefill_hot_slice(n_hot, num_chunks, sidx);
            for (int32_t i = sl.begin; i < sl.begin + sl.count; ++i) {
                emit_ei(sched.hot_ei_map[static_cast<size_t>(i)]);
            }
        };

        // Interleaved execution order matching 26_moe.cuh:
        // hot slice 0 -> cold chunk 0 -> hot slice 1 -> cold chunk 1 -> ...
        if (num_hot_slices > 0u) emit_hot_slice(0u);
        for (uint32_t c = 0u; c < num_chunks; ++c) {
            const uint32_t beg = c * chunk_sz;
            const uint32_t end = std::min(n_cold, beg + chunk_sz);
            for (uint32_t i = beg; i < end; ++i) {
                emit_ei(sched.cold_ei_map[static_cast<size_t>(i)]);
            }
            if (c + 1u < num_hot_slices) emit_hot_slice(c + 1u);
        }

        std::vector<float> out(static_cast<size_t>(M) * H, 0.0f);
        sp::canonical_combine_f32_host(shared_out.data(), split_partials.data(), out.data(), M, H);
        for (size_t i = 0; i < ref_out.size(); ++i) {
            CHECK(f32_bits(out[i]) == f32_bits(ref_out[i]));
        }

        // Fail-closed combine zeroes output when null-slot fault (`kTp2FaultIoError`) is latched
        std::vector<float> fault_out(static_cast<size_t>(M) * H, 123.45f);
        sp::canonical_combine_f32_host(
            shared_out.data(), split_partials.data(), fault_out.data(), M, H, sp::kTp2FaultIoError);
        for (float v : fault_out) {
            CHECK(f32_bits(v) == 0u);
        }
    }
}

static void test_cuda_graph_monotonic_step_id() {
    namespace sp = ds41::tp2_split_moe;

    // 1. Capture at step 1, replay 10 steps with frozen arg_step_id = 1
    uint64_t dev_step = 0ull;
    for (uint64_t step = 1ull; step <= 10ull; ++step) {
        for (uint32_t layer = 0u; layer < 40u; ++layer) {
            const uint64_t sid = sp::tp2_advance_dev_step_id(dev_step, layer, /*frozen arg=*/1ull);
            CHECK(sid == step);
            CHECK(dev_step == step);
        }
    }

    // 2. Eager steps 1..4, then graph replay frozen at arg_step_id = 5
    dev_step = 0ull;
    for (uint64_t step = 1ull; step <= 4ull; ++step) {
        for (uint32_t layer = 0u; layer < 40u; ++layer) {
            CHECK(sp::tp2_advance_dev_step_id(dev_step, layer, step) == step);
        }
    }
    for (uint64_t step = 5ull; step <= 12ull; ++step) {
        for (uint32_t layer = 0u; layer < 40u; ++layer) {
            CHECK(sp::tp2_advance_dev_step_id(dev_step, layer, /*frozen=*/5ull) == step);
        }
    }

    // 3. Starting mid-model when dev_step == 0 initializes cleanly without sticking at 0
    dev_step = 0ull;
    CHECK(sp::tp2_advance_dev_step_id(dev_step, 5u, 0ull) == 1ull);
    CHECK(sp::tp2_advance_dev_step_id(dev_step, 6u, 0ull) == 1ull);
    CHECK(sp::tp2_advance_dev_step_id(dev_step, 0u, 0ull) == 2ull);
}

static void test_mode_b_ram_defaults_and_source_invariants() {
    namespace sa = ds41::runtime::tp2_stage_a;

    // Mode B defaults reclaim 232.5 MiB (partials 2048 -> 64) + 144 MiB (prefill bank 16 -> 8) = 376.5 MiB
    static_assert(sa::kDefaultModeBPartialsMaxM == 64);
    static_assert(sa::kDefaultModeBPrefillBankSlots == 8u);
    CHECK(sa::resolve_tp2_prefill_bank_slots(nullptr, sa::kDefaultModeBPrefillBankSlots) == 8u);
    CHECK(sa::resolve_tp2_prefill_bank_slots("16", sa::kDefaultModeBPrefillBankSlots) == 16u);
    // 48 on two nodes, and only where it cannot stop a start: Mode A, an automatic cache size and enough free RAM.
    static_assert(sa::kTwoNodePrefillBankSlots == 48u);
    static_assert(sa::large_banks_fit(2, true, true, sa::kLargeBanksMinAvailMiB));
    static_assert(!sa::large_banks_fit(2, true, true, sa::kLargeBanksMinAvailMiB - 1u) && !sa::large_banks_fit(2, true, true, 0u));
    static_assert(!sa::large_banks_fit(2, false, true, 1u << 17) && !sa::large_banks_fit(2, true, false, 1u << 17));
    static_assert(!sa::large_banks_fit(1, true, true, 1u << 17) && !sa::large_banks_fit(3, true, true, 1u << 17) &&
                  !sa::large_banks_fit(4, true, true, 1u << 17));
    {
        // The smallest RAM that votes for the large banks still gives every layer more experts than one step can pick.
        const uint64_t slot = ds41::tp2::kExpertSlotBytes;
        const uint64_t aux  = (sa::kDefaultStagingSlots + 2u * sa::kTwoNodePrefillBankSlots) * slot + (256ULL << 20);
        const uint32_t total = sa::compute_auto_total_slots(sa::kLargeBanksMinAvailMiB, 0u, aux, 0u, slot, sa::auto_headroom_mib(2));
        CHECK(total / ds41::tp2::kNumLayers >= 13u * 6u);
        CHECK(sa::check_tp2_mem_budget(sa::kLargeBanksMinAvailMiB, 0u, total * slot, aux, slot, total / ds41::tp2::kNumLayers));
    }
    // Stage A compatibility default stays untouched
    CHECK(sa::resolve_tp2_prefill_bank_slots(nullptr) == 16u);

    const std::string sp_src  = read_file_text("include/ds41_tp2_split_moe.cuh");
    const std::string hpp_src = read_file_text("include/ds41_tp4_runtime.hpp");
    const std::string s22_src = read_file_text("src/runtime/22_init_lifecycle.cuh");
    const std::string s26_src = read_file_text("src/runtime/26_moe.cuh");
    CHECK(!sp_src.empty() && !hpp_src.empty() && !s22_src.empty() && !s26_src.empty());

    // P0 divergent __syncwarp() fix: __syncwarp(0xFFFFFFFFu) MUST precede the (lane & 7) == 0 discard guard
    const size_t comb_pos = sp_src.find("rt_tp2_canonical_combine_f32_kernel");
    CHECK(comb_pos != std::string::npos);
    const size_t sync_pos = sp_src.find("__syncwarp(0xFFFFFFFFu);", comb_pos);
    const size_t disc_pos = sp_src.find("if ((lane & 7) == 0 && (col + 31) < H)", comb_pos);
    CHECK(sync_pos != std::string::npos && disc_pos != std::string::npos && sync_pos < disc_pos);
    CHECK(sp_src.find("if (discard_partials_l2 && (lane & 7) == 0", comb_pos) == std::string::npos);

    // Device pointer table (`ldg_dev_ptr` via `__ldg(const unsigned long long*)`), hot L2 cacheability (IS_COLD),
    // and fail-closed null-slot fault latching
    CHECK(sp_src.find("template <bool INDIRECT_SLOTS, bool IS_COLD = true, bool DEV_PTR_TABLE = false>") != std::string::npos);
    CHECK(sp_src.find("template <int M_SUB, bool INDIRECT_SLOTS, bool IS_COLD = true, bool DEV_PTR_TABLE = false>") != std::string::npos);
    CHECK(sp_src.find("detail::ldg_dev_ptr(cold_slot_ptrs + e)") != std::string::npos);
    CHECK(sp_src.find("__ldg(cold_slot_ptrs + e)") == std::string::npos);
    CHECK(sp_src.find("const uint64_t w_pol = IS_COLD ? ef : el;") != std::string::npos);
    CHECK(sp_src.find("detail::atomic_or_sys_u32(d_fault_out, kTp2FaultIoError);") != std::string::npos);

    // Sparse cold staging clear (no 384-elem C2C scan on hot path)
    const size_t promo_pos = sp_src.find("rt_tp2_promote_staging_to_resident_kernel");
    CHECK(promo_pos != std::string::npos);
    CHECK(sp_src.find("if (!faulted && d_cold_eids != nullptr && d_num_cold != nullptr)", promo_pos) != std::string::npos);

    // Runtime allocations, frees, and wiring
    CHECK(hpp_src.find("d_tp2_hot_active_ptrs_") != std::string::npos);
    CHECK(hpp_src.find("d_tp2_cold_active_ptrs_") != std::string::npos);
    CHECK(hpp_src.find("d_tp2_step_id_dev_") != std::string::npos);
    CHECK(s22_src.find("alloc_dev_z(&d_tp2_hot_active_ptrs_") != std::string::npos);
    CHECK(s22_src.find("alloc_dev_z(&d_tp2_cold_active_ptrs_") != std::string::npos);
    CHECK(s22_src.find("alloc_dev_z(&d_tp2_step_id_dev_") != std::string::npos);
    CHECK(s22_src.find("freep(d_tp2_hot_active_ptrs_);") != std::string::npos);
    CHECK(s22_src.find("freep(d_tp2_cold_active_ptrs_);") != std::string::npos);
    CHECK(s22_src.find("freep(d_tp2_step_id_dev_);") != std::string::npos);
    CHECK(s22_src.find("kDefaultModeBPartialsMaxM") != std::string::npos);
    CHECK(s22_src.find("large_banks ? tp2_stage_a::kTwoNodePrefillBankSlots : tp2_stage_a::kDefaultModeBPrefillBankSlots") != std::string::npos);
    CHECK(s26_src.find("d_tp2_hot_active_ptrs_") != std::string::npos);
    CHECK(s26_src.find("d_tp2_cold_active_ptrs_") != std::string::npos);
    CHECK(s26_src.find("d_tp2_step_id_dev_") != std::string::npos);
    CHECK(s26_src.find("tp2_prefill_hot_slice") != std::string::npos);
}

static void test_wave_b2_decode_w13_m32_dispatch_and_0ulp_parity() {
    namespace sp = ds41::tp2_split_moe;

    // 1. SMEM budget & occupancy static checks
    static_assert(sp::Tp2SplitSmemBudget::kDecodeW1W3M32SmemBytes == 33540u);
    static_assert(sp::Tp2SplitSmemBudget::kDecodeW1W3M32CtasPerSm == 3);
    static_assert(sp::Tp2SplitSmemBudget::kDecodeW1W3M32SmemBytes *
                  sp::Tp2SplitSmemBudget::kDecodeW1W3M32CtasPerSm <=
                  sp::Tp2SplitSmemBudget::kGb10SmemPerSm);

    // 2. Env parsing (`DS41_TP2_DECODE_W13_M32`, default ON)
    CHECK(sp::parse_tp2_decode_w13_m32_env(nullptr) == true);
    CHECK(sp::parse_tp2_decode_w13_m32_env("") == true);
    CHECK(sp::parse_tp2_decode_w13_m32_env("1") == true);
    CHECK(sp::parse_tp2_decode_w13_m32_env("0") == false);

    // 3. M >= 12 dispatch predicate (ON vs opt-out OFF)
    for (int M = 1; M < 12; ++M) {
        CHECK(!sp::tp2_should_use_w1w3_m32(M, /*decode_m32_enabled=*/true));
        CHECK(!sp::tp2_should_use_w1w3_m32(M, /*decode_m32_enabled=*/false));
    }
    for (int M = 12; M < 64; ++M) {
        CHECK(sp::tp2_should_use_w1w3_m32(M, /*decode_m32_enabled=*/true));
        CHECK(!sp::tp2_should_use_w1w3_m32(M, /*decode_m32_enabled=*/false));
    }
    for (int M : {64, 128, 256, 1024}) {
        CHECK(sp::tp2_should_use_w1w3_m32(M, /*decode_m32_enabled=*/true));
        CHECK(sp::tp2_should_use_w1w3_m32(M, /*decode_m32_enabled=*/false));
    }

    // 4. 0-ULP equivalence: M_TILE=32 (2x m16 sub-tiles) vs M_TILE=1 single-row GEMV
    //    using identical ascending K=0..159 (10 steps x 4 quads x 4 blocks) MMA order,
    //    exact1214 SwiGLU+rw, and UE8M0 block-32 quantization!
    constexpr int K_BLKS = 160;
    constexpr int N_TILE = 32;
    std::mt19937 rng(0xB21234u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    auto run_tiled_w13 = [&](int M, int m_tile,
                             const std::vector<float>& x_blk,
                             const std::vector<float>& w1_blk,
                             const std::vector<float>& w3_blk,
                             const std::vector<float>& rw,
                             std::vector<uint32_t>& out_act_bits,
                             std::vector<uint8_t>& out_sc) {
        out_act_bits.assign(static_cast<size_t>(M) * N_TILE, 0u);
        out_sc.assign(static_cast<size_t>(M), 0u);
        for (int m_off = 0; m_off < M; m_off += m_tile) {
            const int m_valid = std::min(m_tile, M - m_off);
            const int m_sub_act = (m_tile == 32) ? ((m_valid + 15) >> 4) : 1;
            const int sub_rows  = (m_tile == 32) ? 16 : m_tile;
            std::vector<float> g_acc(static_cast<size_t>(m_valid) * N_TILE, 0.0f);
            std::vector<float> u_acc(static_cast<size_t>(m_valid) * N_TILE, 0.0f);

            for (int ks = 0; ks < K_BLKS / 16; ++ks) {
                for (int q = 0; q < 4; ++q) {
                    for (int bid = 0; bid < 4; ++bid) {
                        const int kb = ks * 16 + q * 4 + bid;
                        for (int ms = 0; ms < m_sub_act; ++ms) {
                            for (int r_in = 0; r_in < sub_rows; ++r_in) {
                                const int mr = ms * sub_rows + r_in;
                                if (mr >= m_valid) continue;
                                const float xv = x_blk[static_cast<size_t>(m_off + mr) * K_BLKS + kb];
                                for (int c = 0; c < N_TILE; ++c) {
                                    volatile float pg = g_acc[static_cast<size_t>(mr) * N_TILE + c] +
                                                        xv * w1_blk[static_cast<size_t>(c) * K_BLKS + kb];
                                    volatile float pu = u_acc[static_cast<size_t>(mr) * N_TILE + c] +
                                                        xv * w3_blk[static_cast<size_t>(c) * K_BLKS + kb];
                                    g_acc[static_cast<size_t>(mr) * N_TILE + c] = pg;
                                    u_acc[static_cast<size_t>(mr) * N_TILE + c] = pu;
                                }
                            }
                        }
                    }
                }
            }

            for (int mr = 0; mr < m_valid; ++mr) {
                float row_act[N_TILE]{};
                float amax = 0.0f;
                const float r = rw[static_cast<size_t>(m_off + mr)];
                for (int c = 0; c < N_TILE; ++c) {
                    const float g = g_acc[static_cast<size_t>(mr) * N_TILE + c];
                    const float u = u_acc[static_cast<size_t>(mr) * N_TILE + c];
                    const float sig = 1.0f / (1.0f + std::exp(-g));
                    const float sw = (g * sig) * u * r;
                    row_act[c] = sw;
                    amax = std::max(amax, std::fabs(sw));
                    out_act_bits[static_cast<size_t>(m_off + mr) * N_TILE + c] = f32_bits(sw);
                }
                const int exp_val = (amax > 0.0f) ? (static_cast<int>(std::ceil(std::log2(amax / 448.0f))) + 127) : 0;
                out_sc[static_cast<size_t>(m_off + mr)] =
                    static_cast<uint8_t>(std::clamp(exp_val, 0, 254));
            }
        }
    };

    for (int M : {1, 8, 12, 16, 24, 32, 48}) {
        std::vector<float> x_blk(static_cast<size_t>(M) * K_BLKS);
        std::vector<float> w1_blk(static_cast<size_t>(N_TILE) * K_BLKS);
        std::vector<float> w3_blk(static_cast<size_t>(N_TILE) * K_BLKS);
        std::vector<float> rw(static_cast<size_t>(M));
        for (float& v : x_blk) v = dist(rng);
        for (float& v : w1_blk) v = dist(rng);
        for (float& v : w3_blk) v = dist(rng);
        for (float& v : rw) v = std::fabs(dist(rng)) * 0.25f + 0.05f;

        std::vector<uint32_t> bits_m1, bits_m8, bits_m32;
        std::vector<uint8_t>  sc_m1, sc_m8, sc_m32;
        run_tiled_w13(M, 1,  x_blk, w1_blk, w3_blk, rw, bits_m1,  sc_m1);
        run_tiled_w13(M, 8,  x_blk, w1_blk, w3_blk, rw, bits_m8,  sc_m8);
        run_tiled_w13(M, 32, x_blk, w1_blk, w3_blk, rw, bits_m32, sc_m32);

        CHECK(bits_m32 == bits_m1);
        CHECK(bits_m32 == bits_m8);
        CHECK(sc_m32 == sc_m1);
        CHECK(sc_m32 == sc_m8);
    }
}

static void test_wave_b2_fused_csr_doorbell_transitions() {
    namespace sp = ds41::tp2_split_moe;

    sp::Tp2DoorbellAbi db{};
    db.reset();
    uint64_t req_seq_state = 0ull;
    uint64_t step_id_dev   = 0ull;
    uint32_t gpu_fault     = sp::kTp2FaultNone;

    // 1. All-hot layer (n_cold == 0, nh == 6): rings doorbell with kTp2DoorbellFlagLruOnly, wait_required == false!
    {
        sp::Tp2SplitScheduleHost hot_only{};
        hot_only.hot_ei_map = {0, 1, 2, 3, 4, 5};
        hot_only.hot_bm[0]  = 0x3Full;
        hot_only.num_nvme_misses = 0;

        const auto r = sp::tp2_csr_doorbell_transition_host(
            hot_only, db, req_seq_state, step_id_dev,
            /*layer=*/0u, ds41::tp2::kTp2PhaseDecodeSplit, /*bank_half=*/0u,
            /*arg_step_id=*/1ull, /*always_notify_lru=*/true,
            ds41::tp2::kTp2DoorbellFlagRoleMajorSplit, gpu_fault);
        CHECK(r.rang_doorbell);
        CHECK(!r.wait_required);
        CHECK(!r.faulted);
        CHECK(r.published_seq == 1ull);
        CHECK(r.effective_cold == 0);
        CHECK((r.slot_flags & ds41::tp2::kTp2DoorbellFlagLruOnly) != 0u);
        CHECK((r.slot_flags & ds41::tp2::kTp2DoorbellFlagRoleMajorSplit) != 0u);
        CHECK(db.load_req_seq_acquire() == 1ull);
        CHECK(db.slot_for_seq(1ull).num_hot == 6u);
        CHECK(db.slot_for_seq(1ull).num_cold == 0u);
        CHECK(db.slot_for_seq(1ull).num_nvme_misses == 0u);
        CHECK(db.slot_for_seq(1ull).step_id == 1ull);
    }

    // 2. Cold-miss layer (n_cold == 2, nm == 2): wait_required == true, NO LRU-only flag
    {
        sp::Tp2SplitScheduleHost mixed{};
        mixed.hot_ei_map  = {0, 1, 2, 3};
        mixed.cold_ei_map = {4, 5};
        mixed.cold_eids   = {100, 200};
        mixed.hot_bm[0]   = 0x0Full;
        mixed.cold_bm[1]  = 1ull << (100 - 64);
        mixed.cold_bm[3]  = 1ull << (200 - 192);
        mixed.num_nvme_misses = 2;

        const auto r = sp::tp2_csr_doorbell_transition_host(
            mixed, db, req_seq_state, step_id_dev,
            /*layer=*/1u, ds41::tp2::kTp2PhaseDecodeSplit, /*bank_half=*/0u,
            /*arg_step_id=*/1ull, /*always_notify_lru=*/true,
            ds41::tp2::kTp2DoorbellFlagRoleMajorSplit, gpu_fault);
        CHECK(r.rang_doorbell);
        CHECK(r.wait_required);
        CHECK(!r.faulted);
        CHECK(r.published_seq == 2ull);
        CHECK(r.effective_cold == 2);
        CHECK((r.slot_flags & ds41::tp2::kTp2DoorbellFlagLruOnly) == 0u);
        CHECK(db.load_req_seq_acquire() == 2ull);
        CHECK(db.slot_for_seq(2ull).layer == 1u);
        CHECK(db.slot_for_seq(2ull).num_hot == 4u);
        CHECK(db.slot_for_seq(2ull).num_cold == 2u);
        CHECK(db.slot_for_seq(2ull).num_nvme_misses == 2u);
        CHECK(db.slot_for_seq(2ull).cold_bm[1] == (1ull << (100 - 64)));
        CHECK(db.slot_for_seq(2ull).cold_bm[3] == (1ull << (200 - 192)));
    }

    // 3. Cold already staged (n_cold == 1, nm == 0): wait_required == false, effective_cold == 1
    {
        sp::Tp2SplitScheduleHost staged{};
        staged.hot_ei_map  = {0, 1, 2, 3, 4};
        staged.cold_ei_map = {5};
        staged.cold_eids   = {77};
        staged.num_nvme_misses = 0;

        const auto r = sp::tp2_csr_doorbell_transition_host(
            staged, db, req_seq_state, step_id_dev,
            /*layer=*/2u, ds41::tp2::kTp2PhaseDecodeSplit, /*bank_half=*/0u,
            /*arg_step_id=*/1ull, /*always_notify_lru=*/true,
            ds41::tp2::kTp2DoorbellFlagNone, gpu_fault);
        CHECK(r.rang_doorbell);
        CHECK(!r.wait_required);
        CHECK(r.effective_cold == 1);
        CHECK((r.slot_flags & ds41::tp2::kTp2DoorbellFlagLruOnly) == 0u);
        CHECK(r.published_seq == 3ull);
    }

    // 4. 4-slot ring backpressure timeout -> fail-closed (latches timeout, zeroes effective_cold, sets wait_required)
    {
        db.store_done_seq_release(0ull);
        req_seq_state = 4ull; // next_seq = 5 > 4 while done_seq == 0 -> ring full!
        sp::Tp2SplitScheduleHost cold1{};
        cold1.cold_ei_map = {0};
        cold1.cold_eids   = {12};
        cold1.num_nvme_misses = 1;

        const auto r = sp::tp2_csr_doorbell_transition_host(
            cold1, db, req_seq_state, step_id_dev,
            /*layer=*/3u, ds41::tp2::kTp2PhaseDecodeSplit, /*bank_half=*/0u,
            /*arg_step_id=*/1ull, /*always_notify_lru=*/true,
            ds41::tp2::kTp2DoorbellFlagRoleMajorSplit, gpu_fault);
        CHECK(!r.rang_doorbell);
        CHECK(r.faulted);
        CHECK(r.fault == sp::kTp2FaultTimeout);
        CHECK(r.effective_cold == 0);
        CHECK(r.wait_required);
        CHECK((gpu_fault & sp::kTp2FaultTimeout) != 0u);
        CHECK((db.load_fault_acquire() & sp::kTp2FaultTimeout) != 0u);
    }
}

static void test_wave_b2_fused_promote_and_l2_discard_contract() {
    namespace sp = ds41::tp2_split_moe;

    // 1. Mode A vs Mode B launch config planner
    const auto cfg_a_aux = sp::plan_tp2_promote_launch(/*is_mode_a=*/true, /*has_aux=*/true, /*has_ev=*/true);
    CHECK(cfg_a_aux.is_mode_a && cfg_a_aux.grid_ctas == 16 && cfg_a_aux.overlap_on_aux);
    const auto cfg_a_noaux = sp::plan_tp2_promote_launch(/*is_mode_a=*/true, /*has_aux=*/false, /*has_ev=*/true);
    CHECK(cfg_a_noaux.is_mode_a && cfg_a_noaux.grid_ctas == 16 && !cfg_a_noaux.overlap_on_aux);
    const auto cfg_a_noev = sp::plan_tp2_promote_launch(/*is_mode_a=*/true, /*has_aux=*/true, /*has_ev=*/false);
    CHECK(cfg_a_noev.is_mode_a && cfg_a_noev.grid_ctas == 16 && !cfg_a_noev.overlap_on_aux);
    const auto cfg_b = sp::plan_tp2_promote_launch(/*is_mode_a=*/false, /*has_aux=*/true, /*has_ev=*/true);
    CHECK(!cfg_b.is_mode_a && cfg_b.grid_ctas == 1 && !cfg_b.overlap_on_aux);

    constexpr size_t kTestCopyBytes = 4096u;
    constexpr uintptr_t kActBase = 0x100000u; // 128B aligned
    constexpr uintptr_t kScBase  = 0x200000u; // 128B aligned
    constexpr size_t kM1ActBytes = 1u * 6u * 1152u; // 6,912 B = 54 x 128B lines
    constexpr size_t kM1ScBytes  = 1u * 6u * 36u;   //   216 B =  1 x 128B interior line

    // 2. Hot-hit fast path (`wait_required == 0`): discards dead scratch L2 & returns without touching doorbell/tables
    {
        sp::Tp2DoorbellAbi db{};
        db.reset();
        db.promo_done_seq = 5ull;
        std::array<const uint8_t*, sp::kTp2NumExperts> hot_ptrs{};
        std::array<int32_t, sp::kTp2NumExperts> hot_ids{};
        hot_ids.fill(-1);
        std::array<const uint8_t*, sp::kTp2NumExperts> cold_ptrs{};
        std::array<int32_t, sp::kTp2NumExperts> cold_slots{};
        cold_slots.fill(-1);

        const auto res = sp::tp2_promote_and_discard_host(
            &db, /*target=*/6ull, /*wait_required=*/0u, sp::kTp2FaultNone,
            hot_ptrs.data(), hot_ids.data(), cold_ptrs.data(), cold_slots.data(),
            nullptr, 0, /*layer=*/4u, kTestCopyBytes,
            kActBase, kM1ActBytes, kScBase, kM1ScBytes, /*l2_discard_enabled=*/true);
        CHECK(res.early_exited_hot_hit);
        CHECK(res.discarded_act_lines == 54u);
        CHECK(res.discarded_sc_lines == 1u);
        CHECK(res.promotions_copied == 0u);
        CHECK(res.hot_ptrs_published == 0u);
        CHECK(res.cold_ptrs_cleared == 0u);
        CHECK(!res.promo_seq_advanced);
        CHECK(db.load_promo_done_seq_acquire() == 5ull);
    }

    // 3. Mode A cold-miss promotion + fused L2 discard + sparse cold staging clear + promo_done_seq release
    {
        sp::Tp2DoorbellAbi db{};
        db.reset();
        std::vector<uint8_t> stg0(kTestCopyBytes, 0x5Au), stg1(kTestCopyBytes, 0xA5u);
        std::vector<uint8_t> dst0(kTestCopyBytes, 0x00u), dst1(kTestCopyBytes, 0x00u);

        std::array<const uint8_t*, sp::kTp2NumExperts> hot_ptrs{};
        std::array<int32_t, sp::kTp2NumExperts> hot_ids{};
        hot_ids.fill(-1);
        std::array<const uint8_t*, sp::kTp2NumExperts> cold_ptrs{};
        std::array<int32_t, sp::kTp2NumExperts> cold_slots{};
        cold_slots.fill(-1);

        const uint16_t e0 = 17u, e1 = 211u;
        cold_ptrs[e0]  = stg0.data();
        cold_slots[e0] = 0;
        cold_ptrs[e1]  = stg1.data();
        cold_slots[e1] = 1;
        const std::array<int32_t, 2> cold_eids = {static_cast<int32_t>(e0), static_cast<int32_t>(e1)};

        db.req_seq            = 12ull;
        db.done_seq           = 12ull;
        db.out_promo_seq      = 12ull;
        db.out_num_promotions = 2u;
        db.out_promotions[0]  = sp::Tp2PromotionRecord{7u, e0, 0, 41, -1, stg0.data(), dst0.data()};
        db.out_promotions[1]  = sp::Tp2PromotionRecord{7u, e1, 1, 99, 5,  stg1.data(), dst1.data()};

        const auto res = sp::tp2_promote_and_discard_host(
            &db, /*target=*/12ull, /*wait_required=*/1u, sp::kTp2FaultNone,
            hot_ptrs.data(), hot_ids.data(), cold_ptrs.data(), cold_slots.data(),
            cold_eids.data(), 2, /*layer=*/7u, kTestCopyBytes,
            kActBase, 16u * kM1ActBytes, kScBase, 16u * kM1ScBytes, /*l2_discard_enabled=*/true);
        CHECK(!res.early_exited_hot_hit);
        CHECK(res.discarded_act_lines == 16u * 54u);
        CHECK(res.discarded_sc_lines == (16u * kM1ScBytes) / 128u);
        CHECK(res.promotions_copied == 2u);
        CHECK(res.hot_ptrs_published == 2u);
        CHECK(res.cold_ptrs_cleared == 2u);
        CHECK(res.promo_seq_advanced);
        CHECK(dst0 == stg0 && dst1 == stg1);
        CHECK(hot_ptrs[e0] == dst0.data() && hot_ids[e0] == 41);
        CHECK(hot_ptrs[e1] == dst1.data() && hot_ids[e1] == 99);
        CHECK(cold_ptrs[e0] == nullptr && cold_slots[e0] == -1);
        CHECK(cold_ptrs[e1] == nullptr && cold_slots[e1] == -1);
        CHECK(db.load_promo_done_seq_acquire() == 12ull);
    }

    // 4. Faulted Mode A layer: fail-closed (no copy, no hot publish, full cold clear, promo_done_seq unchanged)
    {
        sp::Tp2DoorbellAbi db{};
        db.reset();
        db.promo_done_seq     = 12ull;
        db.req_seq            = 13ull;
        db.out_promo_seq      = 13ull;
        db.out_num_promotions = 1u;
        std::vector<uint8_t> stg(kTestCopyBytes, 0x77u), dst(kTestCopyBytes, 0xCCu);
        db.out_promotions[0]  = sp::Tp2PromotionRecord{7u, 33u, 0, 12, -1, stg.data(), dst.data()};

        std::array<const uint8_t*, sp::kTp2NumExperts> hot_ptrs{};
        std::array<int32_t, sp::kTp2NumExperts> hot_ids{};
        hot_ids.fill(-1);
        std::array<const uint8_t*, sp::kTp2NumExperts> cold_ptrs{};
        std::array<int32_t, sp::kTp2NumExperts> cold_slots{};
        cold_slots.fill(-1);
        cold_ptrs[33]  = stg.data();
        cold_slots[33] = 0;
        cold_ptrs[99]  = stg.data();
        cold_slots[99] = 1;

        const auto res = sp::tp2_promote_and_discard_host(
            &db, /*target=*/13ull, /*wait_required=*/1u, sp::kTp2FaultIoError,
            hot_ptrs.data(), hot_ids.data(), cold_ptrs.data(), cold_slots.data(),
            nullptr, 0, /*layer=*/7u, kTestCopyBytes,
            kActBase, kM1ActBytes, kScBase, kM1ScBytes, /*l2_discard_enabled=*/false);
        CHECK(res.discarded_act_lines == 0u && res.discarded_sc_lines == 0u);
        CHECK(res.promotions_copied == 0u);
        CHECK(res.hot_ptrs_published == 0u);
        CHECK(res.cold_ptrs_cleared == 2u);
        CHECK(!res.promo_seq_advanced);
        CHECK(dst[0] == 0xCCu);
        CHECK(hot_ptrs[33] == nullptr && hot_ids[33] == -1);
        CHECK(cold_ptrs[33] == nullptr && cold_ptrs[99] == nullptr);
        CHECK(db.load_promo_done_seq_acquire() == 12ull);
    }
}

static void test_wave_b2_source_wiring_invariants() {
    namespace sp = ds41::tp2_split_moe;
    const std::string sp_src  = read_file_text("include/ds41_tp2_split_moe.cuh");
    const std::string s26_src = read_file_text("src/runtime/26_moe.cuh");
    CHECK(!sp_src.empty() && !s26_src.empty());

    // 1. Batched decode M_TILE=32 W13 dispatch (`DS41_TP2_DECODE_W13_M32`, M >= 12) wired in Phase A & Phase B
    CHECK(sp_src.find("DS41_TP2_DECODE_W13_M32") != std::string::npos);
    CHECK(sp_src.find("tp2_should_use_w1w3_m32") != std::string::npos);
    const size_t pa_pos = sp_src.find("launch_tp2_decode_phase_a_hot_slots");
    const size_t pb_pos = sp_src.find("launch_tp2_decode_phase_b_cold(");
    const size_t pbp_pos = sp_src.find("launch_tp2_decode_phase_b_cold_pipelined(");
    CHECK(pa_pos != std::string::npos && pb_pos != std::string::npos && pbp_pos != std::string::npos);
    CHECK(sp_src.find("rt_tp2_split_w1w3_m32_kernel<true, kIsCold, kDevTbl>", pa_pos) < pb_pos);
    CHECK(sp_src.find("rt_tp2_split_w1w3_m32_kernel<true, true, kDevTbl>", pb_pos) < pbp_pos);
    CHECK(sp_src.find("rt_tp2_split_w1w3_m32_kernel<true, true, true>", pbp_pos) != std::string::npos);

    // 2. Zero `L2::evict_first` on hot resident pointers (`IS_COLD == false`)
    CHECK(sp_src.find("const uint64_t ef = IS_COLD ? evict_first_pol() : el;") != std::string::npos);

    // 3. Fused dead-scratch L2 discard & cold-source `L2::evict_first` inside `rt_tp2_promote_staging_to_resident_kernel`
    const size_t promo_k_pos = sp_src.find("rt_tp2_promote_staging_to_resident_kernel(");
    CHECK(promo_k_pos != std::string::npos);
    CHECK(sp_src.find("discard_global_l2_128b", promo_k_pos) != std::string::npos);
    const size_t copy_fn_pos = sp_src.find("void copy_from_staging_strided(");
    CHECK(copy_fn_pos != std::string::npos && copy_fn_pos < promo_k_pos);
    CHECK(sp_src.find("ld_global_nc_evict_first_u4(src4 + i)", copy_fn_pos) < promo_k_pos);
    // The promotion and the prefill residency seed write a slot with the same function, in whatever layout it has.
    const size_t slot_fn_pos = sp_src.find("bool write_resident_slot_strided(");
    const size_t seed_k_pos  = sp_src.find("rt_tp2_fill_resident_slot_kernel(");
    CHECK(copy_fn_pos < slot_fn_pos && slot_fn_pos < promo_k_pos && promo_k_pos < seed_k_pos);
    const size_t early_k_pos = sp_src.find("void rt_tp2_promote_w13_early_kernel(");
    CHECK(promo_k_pos < early_k_pos && early_k_pos < seed_k_pos);
    CHECK(sp_src.find("detail::write_promotions_strided(", promo_k_pos) < early_k_pos);
    CHECK(sp_src.find("detail::write_promotions_strided(", early_k_pos) < seed_k_pos);
    // The wait kernels read the words of the proxy for the copies, which take them from device memory.
    CHECK(sp_src.find("detail::put_promo_orders(doorbell, &doorbell->out_promo_seq") < promo_k_pos);
    CHECK(sp_src.find("detail::put_promo_orders(doorbell, &doorbell->early_promo_seq") < promo_k_pos);
    CHECK(sp_src.find("detail::promo_orders_current(doorbell, d_req_seq_state, d_orders)", promo_k_pos) < early_k_pos);
    CHECK(sp_src.find("detail::promo_orders_current(doorbell, d_req_seq_state, d_orders)", early_k_pos) < seed_k_pos);
    CHECK(sp_src.find("doorbell->out_promotions[", promo_k_pos) == std::string::npos);
    CHECK(sp_src.find("detail::write_resident_slot_strided(dst_ref, src, blob_bytes, d_pool_used", seed_k_pos) != std::string::npos);
    CHECK(sp_src.find("cudaMemsetAsync(d_pool_used, 0, sizeof(uint32_t), stream)", seed_k_pos) != std::string::npos);
    // Every kernel that reads a published slot reference resolves it through `view_expert_slot`.
    for (const char* k : {"void rt_tp2_split_w1w3_kernel(", "void rt_tp2_split_w1w3_m32_kernel(",
                          "void tp2_split_w2_partials_impl(", "void rt_tp2_split_w2_wave_accum_kernel("}) {
        const size_t beg = sp_src.find(k);
        CHECK(beg != std::string::npos);
        const size_t view = std::min(sp_src.find("view_expert_slot(slot_base", beg), sp_src.find("view_expert_slot_w2(slot_base", beg));
        CHECK(view < sp_src.find("__global__", beg));
    }

    const std::string strips = read_file_text("include/ds41_split_strips.cuh");
    CHECK(strips.find("slot_ref_address(") != std::string::npos && strips.find("slot_ref_is_compact(") != std::string::npos);

    // DS41_TP2_DECODE_STREAM: phase A and the pipelined phase B read from registers under the same condition.
    CHECK(sp::parse_tp2_decode_stream_env(nullptr) == sp::kTp2DecodeStreamDefault && sp::parse_tp2_decode_stream_env("") == sp::kTp2DecodeStreamDefault);
    CHECK(!sp::parse_tp2_decode_stream_env("0") && sp::parse_tp2_decode_stream_env("1"));
    CHECK(s26_src.find("cold_shield_cfg_.tau_at(layer_id), d_tp2_strip_ctrs_)") != std::string::npos); // the CSR step clears the words
    CHECK(s26_src.find("env_tp2_decode_stream(), d_tp2_strip_ctrs_)") != std::string::npos);
    CHECK(sp_src.find("ds41::split_strips::supports(inter_rank, M, H)", pa_pos) < pb_pos);
    CHECK(sp_src.find("ds41::split_strips::supports(inter_rank, M, H)", pbp_pos) != std::string::npos);
    CHECK(ds41::split_strips::supports(1152, 64, 5120) && !ds41::split_strips::supports(1152, 65, 5120) && ds41::split_strips::supports(2304, 1, 5120));
    CHECK(!ds41::split_strips::supports(576, 3, 5120) && !ds41::split_strips::supports(768, 3, 5120) && !ds41::split_strips::supports(1152, 3, 5100));

    // 4. `26_moe.cuh` decode path wiring:
    //    - `finish_shared()` joins AFTER cold W2 and RIGHT BEFORE canonical_combine_f32
    //    - Separate `launch_discard_dead_scratch_l2` calls removed from decode branch (folded into promote!)
    //    - Mode A `is_mode_a` wires `d_hot_ptrs_mut`, `d_hot_slots_mut`, `promo_cfg.grid_ctas`, and `s_aux_` overlap
    const size_t dec_beg = s26_src.find("if (use_decode_split)");
    const size_t dec_end = s26_src.find("run_nvme_offload_moe_routed decode", dec_beg);
    CHECK(dec_beg != std::string::npos && dec_end != std::string::npos && dec_beg < dec_end);
    const std::string dec_block = s26_src.substr(dec_beg, dec_end - dec_beg);

    const size_t pos_b_pipe = dec_block.find("launch_tp2_decode_phase_b_cold_pipelined");
    const size_t pos_b_cold = dec_block.find("launch_tp2_decode_phase_b_cold(");
    const size_t pos_fin_sh = dec_block.find("if (!finish_shared()) return false;");
    const size_t pos_comb   = dec_block.find("launch_tp2_canonical_combine_f32");
    CHECK(pos_b_pipe != std::string::npos && pos_b_cold != std::string::npos);
    CHECK(pos_fin_sh != std::string::npos && pos_comb != std::string::npos);
    CHECK(pos_b_pipe < pos_fin_sh && pos_b_cold < pos_fin_sh && pos_fin_sh < pos_comb);
    // DS41_OFFLOAD_DOORBELL_FIRST: the request, the guess, the shared expert, the resident experts. The path with cold
    // banks never starts it by itself: finish_shared() does before it waits, so no path reads the output of an old pass.
    const size_t pos_bell  = dec_block.find("launch_tp2_split_hot_cold_csr(");
    const size_t pos_guess = dec_block.find("!launch_offload_router_pred(");
    const size_t pos_start = dec_block.find("!start_shared()");
    CHECK(pos_bell < pos_guess && pos_guess < pos_start && pos_start < dec_block.find("launch_tp2_decode_phase_a_hot_slots("));
    const size_t fin_beg = s26_src.find("auto finish_shared = [&]()");
    const size_t fin_go  = s26_src.find("if (!start_shared()) return false;", fin_beg);
    CHECK(fin_beg != std::string::npos && fin_go < s26_src.find("cudaStreamWaitEvent(stream_, ev_shared_done_, 0)", fin_beg));
    CHECK(s26_src.find("shared_due = true;", fin_beg) < s26_src.find("if (!doorbell_first && !start_shared()) return false;", fin_beg));
    // DS41_TP2_EARLY_PROMOTE: behind the cold W13 compute, ahead of the wait for W2, and told to the promotion.
    const size_t pos_w13 = sp_src.find("rt_tp2_split_w1w3_m32_kernel<true, true, true>", pbp_pos);
    const size_t pos_ep  = sp_src.find("rt_tp2_promote_w13_early_kernel<<<", pbp_pos);
    const size_t pos_w2  = sp_src.find("err = launch_tp2_wait_cold(", pbp_pos);
    CHECK(pos_ep != std::string::npos && pos_w2 != std::string::npos && pos_w13 < pos_ep && pos_ep < pos_w2);
    CHECK(dec_block.find("early_promote ? promo_cfg.grid_ctas : 0, d_tp2_promo_orders_") < pos_fin_sh);
    CHECK(dec_block.find("d_moe_act_sc_, dead_sc_bytes, early_promote, d_tp2_promo_orders_)") != std::string::npos);

    // Separate L2 discard launches eliminated from decode branch (-2 launches/layer = -80/step)
    CHECK(dec_block.find("launch_discard_dead_scratch_l2") == std::string::npos);
    CHECK(dec_block.find("PoolBackingMode::HybridCudaMallocHostNuma") != std::string::npos);
    CHECK(dec_block.find("plan_tp2_promote_launch") != std::string::npos);
    CHECK(dec_block.find("d_hot_ptrs_mut") != std::string::npos);
    CHECK(dec_block.find("d_hot_slots_mut") != std::string::npos);
    CHECK(dec_block.find("promo_cfg.overlap_on_aux") != std::string::npos);
    CHECK(dec_block.find("launch_promote_and_discard(promo_stream)") != std::string::npos);
    // This block is captured into a CUDA graph: it must not record the events that prefill synchronizes on.
    CHECK(dec_block.find("tp2_promo_ev_[0]") != std::string::npos);
    CHECK(dec_block.find("tp2_pf_bank_ev_") == std::string::npos);
    CHECK(dec_block.find("/*d_tok_cold_mask=*/nullptr") != std::string::npos);
}

// DS41_TP2_PROMO_STREAM: the promotions of a layer read the request state that the split of the next layer overwrites.
// Everything that ends or drains a pass must know their stream.
void test_promotion_stream_joins() {
    namespace sp = ds41::tp2_split_moe;
    // On by default at two ranks only. One rank can turn the first two on, the third needs a peer.
    for (int w = 1; w <= 4; ++w) {
        for (const char* unset : {static_cast<const char*>(nullptr), ""}) {
            CHECK(sp::promo_stream_on(true, w, unset) == (w == 2));
            CHECK(sp::cold_beside_on(true, w, unset) == (w == 2));
            CHECK(sp::combine_tx_on(w, unset) == (w == 2));
        }
        CHECK(!sp::promo_stream_on(true, w, "0") && sp::promo_stream_on(true, w, "1"));
        CHECK(!sp::cold_beside_on(true, w, "0") && sp::cold_beside_on(true, w, "1"));
        CHECK(!sp::combine_tx_on(w, "0") && sp::combine_tx_on(w, "1") == (w > 1));
        // Mode B: the proxy fills the slots itself, nothing runs beside the layer.
        CHECK(!sp::promo_stream_on(false, w, nullptr) && !sp::promo_stream_on(false, w, "1"));
        CHECK(!sp::cold_beside_on(false, w, nullptr) && !sp::cold_beside_on(false, w, "1"));
    }
    // Three and four ranks never get there: only an active offload runs the function that reads the switches.
    CHECK(!ds41::tp::NvmeOffloadSpec::for_world(3).active && !ds41::tp::NvmeOffloadSpec::for_world(4).active);

    const std::string moe   = read_file_text("src/runtime/26_moe.cuh");
    const std::string layer = read_file_text("src/runtime/27_layer_forward.cuh");
    const std::string fwd   = read_file_text("src/runtime/29_decode_forward.cuh");
    const std::string init  = read_file_text("src/runtime/22_init_lifecycle.cuh");
    // In front of the split, of the prefill path and of everything else in the function that writes the request state.
    const size_t fn    = moe.find("bool Ds41Tp4Runtime::run_nvme_offload_moe_routed(");
    const size_t join  = moe.find("if (!join_tp2_promo(err_out)) return false;", fn);
    const size_t split = moe.find("launch_tp2_split_hot_cold_csr(", fn);
    const size_t fork  = moe.find("if (late_join) tp2_promo_open_ = true;", fn);
    CHECK(fn != std::string::npos && join < moe.find("if (use_decode_split) {", fn) && join < split && split < fork);
    CHECK(fork < moe.find("if (!launch_promote_and_discard(promo_stream)", fn));
    CHECK(moe.find("cudaStreamWaitEvent(s_promo_, tp2_promo_ev_[1], 0)", fn) < fork); // behind the router prediction
    // DS41_TP2_COLD_BESIDE: open before the first work on the stream, fork behind the split and the router prediction, join
    // in front of the shared expert, the combine and the promotions, and every cold launch on the stream of the fork.
    const size_t cold_open = moe.find("tp2_promo_open_ = true;", fn);
    const size_t cold_fork = moe.find("cudaStreamWaitEvent(cold_stream, tp2_promo_ev_[3], 0)", fn);
    const size_t cold_join = moe.find("if (tp2_cold_beside_ && !join_tp2_promo(err_out)) return false;", fn);
    CHECK(split < moe.find("launch_offload_router_pred(", split) && moe.find("launch_offload_router_pred(", split) < cold_open);
    CHECK(cold_open < cold_fork && cold_fork < moe.find("launch_tp2_decode_phase_a_hot_slots(", split));
    CHECK(cold_join != std::string::npos && cold_join < moe.find("if (!finish_shared()) return false;", split) && cold_join < fork);
    for (const char* launch : {"launch_tp2_decode_phase_b_cold_pipelined(", "launch_tp2_wait_cold(", "launch_tp2_decode_phase_b_cold("}) {
        const size_t at = moe.find(launch, split);
        CHECK(at != std::string::npos && cold_fork < at && at < cold_join);
        const std::string args = moe.substr(at, moe.find("err_out))", at) - at);
        CHECK(args.find("cold_stream") != std::string::npos && args.find("stream_,") == std::string::npos);
    }
    CHECK(init.find("(tp2_promo_late_ || tp2_cold_beside_) &&") != std::string::npos);
    // The end of a graph segment and of an eager pass, and their error exits, join s_aux_ through this function.
    const size_t rejoin = layer.find("bool Ds41Tp4Runtime::rejoin_aux_stream_checked(");
    CHECK(rejoin != std::string::npos && layer.find("if (!join_tp2_promo(err_out)) return false;", rejoin) <
                                             layer.find("return true;", rejoin));
    CHECK(fwd.find("aux_stream_used_ || aux_stream_drain_failed_ || tp2_promo_open_") != std::string::npos);
    CHECK(fwd.find("cudaStreamIsCapturing(s_promo_, &promo_cap)") != std::string::npos);
    CHECK(fwd.find("promo_cap_err != cudaSuccess || promo_cap != cudaStreamCaptureStatusNone") != std::string::npos);
    // Every list of streams that is drained has it.
    int lists = 0;
    for (const char* file : {"22_init_lifecycle", "27b_prefill_slice", "28_prefill_pingpong", "28c_tp1_layer_major",
                             "28d_shared_prefill", "29_decode_forward"}) {
        const std::string text = read_file_text((std::string("src/runtime/") + file + ".cuh").c_str());
        const std::string head = "for (cudaStream_t s : {";
        for (size_t at = text.find(head); at != std::string::npos; at = text.find(head, at + 1u)) {
            const std::string list = text.substr(at, text.find('}', at) - at), body = text.substr(at, 300u);
            if (list.find("s_aux_") == std::string::npos || body.find("cudaStreamSynchronize(s)") == std::string::npos) continue;
            CHECK(list.find("s_promo_") != std::string::npos);
            ++lists;
        }
    }
    CHECK(lists >= 10);
    CHECK(init.find("if (s_promo_ && cudaStreamSynchronize(s_promo_) != cudaSuccess) {") != std::string::npos);
    CHECK(init.find("if (s_promo_ && cudaStreamSynchronize(s_promo_) != cudaSuccess) teardown_sync_lost = true;") != std::string::npos);
    CHECK(init.find("(void)cudaStreamDestroy(s_promo_);") != std::string::npos);

    // DS41_TP2_COMBINE_TX: the last block signals, on both ways out, and never without a buffer.
    const std::string sp_src = read_file_text("include/ds41_tp2_split_moe.cuh");
    const size_t k = sp_src.find("void rt_tp2_canonical_combine_f32_kernel(");
    const size_t e = sp_src.find("// 11A.", k);
    CHECK(k != std::string::npos && e != std::string::npos);
    const std::string kernel = sp_src.substr(k, e - k);
    const size_t arrive1 = kernel.find("tp2_combine_tx_arrive("), arrive2 = kernel.find("tp2_combine_tx_arrive(", arrive1 + 1u);
    CHECK(kernel.find("if (d_moe_out == nullptr) return;") < arrive1 && arrive1 < kernel.find("evict_first_pol()"));
    CHECK(arrive2 != std::string::npos && kernel.find("tp2_combine_tx_arrive(", arrive2 + 1u) == std::string::npos);
    CHECK(arrive2 < kernel.find("if (discard_partials_l2) {"));
}

} // namespace

int main() {
    test_promotion_stream_joins();
    test_prefill_hot_slice_partitioning();
    test_prefill_hot_bank_interleaving_0ulp_parity();
    test_cuda_graph_monotonic_step_id();
    test_mode_b_ram_defaults_and_source_invariants();
    test_wave_b2_decode_w13_m32_dispatch_and_0ulp_parity();
    test_wave_b2_fused_csr_doorbell_transitions();
    test_wave_b2_fused_promote_and_l2_discard_contract();
    test_wave_b2_source_wiring_invariants();
    std::printf("[ALL PASS] test_tp2_split_moe_host (%d checks passed, 0 failures)\n", g_checks);
    return 0;
}
