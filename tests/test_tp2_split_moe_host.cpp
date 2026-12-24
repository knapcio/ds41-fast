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
    CHECK(s22_src.find("kDefaultModeBPrefillBankSlots") != std::string::npos);
    CHECK(s26_src.find("d_tp2_hot_active_ptrs_") != std::string::npos);
    CHECK(s26_src.find("d_tp2_cold_active_ptrs_") != std::string::npos);
    CHECK(s26_src.find("d_tp2_step_id_dev_") != std::string::npos);
    CHECK(s26_src.find("tp2_prefill_hot_slice") != std::string::npos);
}

} // namespace

int main() {
    test_prefill_hot_slice_partitioning();
    test_prefill_hot_bank_interleaving_0ulp_parity();
    test_cuda_graph_monotonic_step_id();
    test_mode_b_ram_defaults_and_source_invariants();
    std::printf("[ALL PASS] test_tp2_split_moe_host (%d checks passed, 0 failures)\n", g_checks);
    return 0;
}
