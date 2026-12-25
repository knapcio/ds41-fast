// tests/test_tp2_budget_and_plan_host.cpp
// Comprehensive host unit & fault-injection test suite for TP=2 Engineer E5:
//   - include/ds41_tp2_memory_budget.hpp
//   - include/ds41_tp2_prefill_plan.hpp
//   - include/ds41_tp2_kv_loan.hpp
//   - include/ds41_vmm_loader.hpp & src/pack_vmm_loader.cpp

#include "ds41_tp2_expert_cache.hpp"
#include "ds41_tp2_experts_format.hpp"
#include "ds41_tp2_kv_loan.hpp"
#include "ds41_tp2_memory_budget.hpp"
#include "ds41_tp2_prefill_plan.hpp"
#include "ds41_vmm_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <numeric>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

static int g_checks = 0;

#define REQ_CHECK(cond)                                                                         \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

// Independent reference SHA-256 for building valid synthetic .ds41 & DS41EXPB files in tests.
struct RefSha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t bitlen = 0;
    uint8_t  buf[64]{};
    size_t   buflen = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[4 * i]) << 24) | (uint32_t(block[4 * i + 1]) << 16) |
                   (uint32_t(block[4 * i + 2]) << 8) | uint32_t(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        for (size_t i = 0; i < len; ++i) {
            buf[buflen++] = data[i];
            if (buflen == 64) {
                transform(buf);
                bitlen += 512;
                buflen = 0;
            }
        }
    }

    void finish(uint8_t out[32]) noexcept {
        bitlen += buflen * 8ULL;
        buf[buflen++] = 0x80u;
        if (buflen > 56) {
            while (buflen < 64) buf[buflen++] = 0;
            transform(buf);
            buflen = 0;
        }
        while (buflen < 56) buf[buflen++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf[buflen++] = static_cast<uint8_t>((bitlen >> (i * 8)) & 0xFFu);
        }
        transform(buf);
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
            out[4 * i + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
            out[4 * i + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
            out[4 * i + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
    }
};

void compute_sha256(const uint8_t* data, size_t len, uint8_t out[32]) {
    RefSha256 h;
    h.update(data, len);
    h.finish(out);
}

uint64_t align_up(uint64_t v, uint64_t a) {
    return ((v + a - 1ULL) / a) * a;
}

bool write_all_file(const std::string& path, const uint8_t* data, size_t len) {
    int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) return false;
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::write(fd, data + off, len - off);
        if (w <= 0) {
            ::close(fd);
            return false;
        }
        off += static_cast<size_t>(w);
    }
    ::close(fd);
    return true;
}

struct TempPathGuard {
    std::string path;
    ~TempPathGuard() {
        if (!path.empty()) ::unlink(path.c_str());
    }
};

// ============================================================================
// 1. Memory Budget & -8.5 GiB Reclamation Tests
// ============================================================================
void test_memory_budget_and_reclamation() {
    using namespace ds41::tp2_budget;

    // DS41_Z2B_MXFP8 default policy: OFF on TP=1 and TP=2, ON on TP=3 and TP=4
    REQ_CHECK(!resolve_z2b_mxfp8_for_world(1, nullptr));
    REQ_CHECK(resolve_z2b_mxfp8_for_world(1, "1"));
    REQ_CHECK(!resolve_z2b_mxfp8_for_world(2, nullptr));
    REQ_CHECK(resolve_z2b_mxfp8_for_world(3, nullptr));
    REQ_CHECK(resolve_z2b_mxfp8_for_world(4, nullptr));
    REQ_CHECK(resolve_z2b_mxfp8_for_world(2, "1"));
    REQ_CHECK(!resolve_z2b_mxfp8_for_world(4, "0"));

    // Wave B1 Vision offload default policy: ExternalOnDemand on TP=1/2 unless disabled, Replicated on TP=3/4
    REQ_CHECK(resolve_default_vision_mode_for_world(1, nullptr) == VisionMode::ExternalOnDemand);
    REQ_CHECK(resolve_default_vision_mode_for_world(1, "0") == VisionMode::Replicated);
    REQ_CHECK(resolve_default_vision_mode_for_world(2, nullptr) == VisionMode::ExternalOnDemand);
    REQ_CHECK(resolve_default_vision_mode_for_world(2, "0") == VisionMode::Replicated);
    REQ_CHECK(resolve_default_vision_mode_for_world(3, nullptr) == VisionMode::Replicated);
    REQ_CHECK(resolve_default_vision_mode_for_world(4, nullptr) == VisionMode::Replicated);

    // V0 Naive (9.000 MiB canonical stride): 243/384
    const auto p_v0 = Tp2ReclamationPolicy::v0_naive();
    REQ_CHECK(p_v0.expert_slot_bytes == kTp2ExpertStreamSlotBytes);
    const auto b_v0 = compute_tp2_memory_budget(p_v0);
    REQ_CHECK(b_v0.viable);
    REQ_CHECK(b_v0.max_resident_per_layer == 243u);
    REQ_CHECK(b_v0.z2b_duplicate_bytes > 0ULL);

    // V1 Pack-Sharded (9.000 MiB stride): 262/384
    const auto p_v1 = Tp2ReclamationPolicy::v1_pack_sharded();
    const auto b_v1 = compute_tp2_memory_budget(p_v1);
    REQ_CHECK(b_v1.viable);
    REQ_CHECK(b_v1.max_resident_per_layer >= 261u && b_v1.max_resident_per_layer <= 263u);

    // V2 Recommended: Vision Replicated (honest until TP=2 ViT exists), 9.000 MiB stride,
    // ctx=320K, slots=16, Engram=768 MiB, Direct-MR=153 MiB, staging=576 MiB, Z2B=0 -> 265/384 safe cap!
    const auto p_v2 = Tp2ReclamationPolicy::v2_recommended();
    REQ_CHECK(!p_v2.z2b_mxfp8);
    REQ_CHECK(p_v2.shard_wo_b && p_v2.shard_embed && p_v2.shard_decoder_wq_wo);
    REQ_CHECK(p_v2.shard_dspark_attn && p_v2.shard_engram_wkv);
    REQ_CHECK(p_v2.vision_mode == VisionMode::Replicated);
    REQ_CHECK(p_v2.expert_slot_bytes == kTp2ExpertStreamSlotBytes);
    REQ_CHECK(p_v2.nvme_staging_mib == 576ULL);
    REQ_CHECK(p_v2.max_model_len >= 327680u);
    REQ_CHECK(p_v2.max_slots == 16u);
    REQ_CHECK(p_v2.engram_cache_mib >= 512ULL && p_v2.engram_cache_mib <= 768ULL);
    REQ_CHECK(p_v2.direct_mr_mib == 153ULL);

    const auto b_v2 = compute_tp2_memory_budget(p_v2);
    REQ_CHECK(b_v2.viable);
    REQ_CHECK(b_v2.z2b_duplicate_bytes == 0ULL);
    REQ_CHECK(b_v2.reclaimed_vs_v0_gib() >= 7.8 && b_v2.reclaimed_vs_v0_gib() <= 8.2);
    REQ_CHECK(b_v2.max_resident_per_layer >= 265u && b_v2.max_resident_per_layer <= 272u);

    // V3 Max-RAM (ExternalOnDemand Vision, 9.000 MiB stride): 274/384
    const auto p_v3 = Tp2ReclamationPolicy::v3_max_ram();
    const auto b_v3 = compute_tp2_memory_budget(p_v3);
    REQ_CHECK(b_v3.viable);
    REQ_CHECK(b_v3.max_resident_per_layer >= 273u && b_v3.max_resident_per_layer <= 276u);

    // V3 + Idle-KV Loan (1.5..2.0 GiB, never breaching 3072 MiB hard floor!): 278..288/384
    const auto p_v3_loan = Tp2ReclamationPolicy::v3_with_loan(1536ULL, false);
    const auto b_v3_loan = compute_tp2_memory_budget(p_v3_loan);
    REQ_CHECK(b_v3_loan.viable);
    REQ_CHECK(b_v3_loan.effective_floor_bytes == bytes_from_mib(3584ULL));
    REQ_CHECK(b_v3_loan.max_resident_per_layer >= 278u && b_v3_loan.max_resident_per_layer <= 284u);

    const auto p_v3_clean = Tp2ReclamationPolicy::v3_with_loan(2048ULL, true);
    const auto b_v3_clean = compute_tp2_memory_budget(p_v3_clean);
    REQ_CHECK(b_v3_clean.viable);
    REQ_CHECK(b_v3_clean.effective_floor_bytes == bytes_from_mib(kTp2AbsMinFreeRamMiB));
    REQ_CHECK(b_v3_clean.max_resident_per_layer >= 280u && b_v3_clean.max_resident_per_layer <= 288u);

    // Oversized loan_mib MUST clamp so effective_floor_bytes never drops below 3072 MiB!
    const auto p_v3_overloan = Tp2ReclamationPolicy::v3_with_loan(4096ULL, true);
    const auto b_v3_overloan = compute_tp2_memory_budget(p_v3_overloan);
    REQ_CHECK(b_v3_overloan.effective_floor_bytes == bytes_from_mib(kTp2AbsMinFreeRamMiB));
    REQ_CHECK(b_v3_overloan.max_resident_per_layer == b_v3_clean.max_resident_per_layer);

    // Fail-closed pressure floor & validation checks (canonical 9.000 MiB default!)
    const auto rej_unknown = approve_tp2_moe_budget(b_v2, 100000ULL, false);
    REQ_CHECK(!rej_unknown.approved);
    REQ_CHECK(rej_unknown.approved_total_slots == 0u);

    const auto rej_below_3g = approve_tp2_moe_budget(b_v2, 3071ULL, true, kTp2ExpertStreamSlotBytes, 3072ULL);
    REQ_CHECK(!rej_below_3g.approved);

    // Even if caller passes min_floor_mib=1024, 3072 MiB absolute floor is enforced fail-closed!
    const auto rej_abs_floor = approve_tp2_moe_budget(b_v2, 3000ULL, true, kTp2ExpertStreamSlotBytes, 1024ULL);
    REQ_CHECK(!rej_abs_floor.approved);
    REQ_CHECK(rej_abs_floor.effective_floor_mib == 3072ULL);

    // Below minimum slots for M<=32 (40 * 192 = 7680 slots -> 69,120 MiB at 9.000 MiB/slot)
    const auto rej_too_small = approve_tp2_moe_budget(b_v2, 50000ULL, true, kTp2ExpertStreamSlotBytes, 3072ULL);
    REQ_CHECK(!rej_too_small.approved);

    // Bad ctx (< 320K) or bad slots (< 16) rejected fail-closed
    auto p_bad_ctx = p_v2;
    p_bad_ctx.max_model_len = 262144u;
    const auto b_bad_ctx = compute_tp2_memory_budget(p_bad_ctx);
    REQ_CHECK(!b_bad_ctx.ctx_ok && !b_bad_ctx.viable);
    REQ_CHECK(!approve_tp2_moe_budget(b_bad_ctx, 110000ULL, true).approved);

    auto p_bad_slots = p_v2;
    p_bad_slots.max_slots = 4u;
    const auto b_bad_slots = compute_tp2_memory_budget(p_bad_slots);
    REQ_CHECK(!b_bad_slots.slots_ok && !b_bad_slots.viable);
    REQ_CHECK(!approve_tp2_moe_budget(b_bad_slots, 110000ULL, true).approved);

    // Tight MemAvailable (e.g. 90,000 MiB) trims approved slots to stay >= floor_mib
    const auto ok_tight = approve_tp2_moe_budget(b_v2, 90000ULL, true, kTp2ExpertStreamSlotBytes, 4096ULL);
    REQ_CHECK(ok_tight.approved);
    REQ_CHECK(ok_tight.post_alloc_free_mib >= 4096ULL);
    REQ_CHECK(ok_tight.approved_total_slots >= 40u * kTp2MinLayerCap);
    REQ_CHECK(ok_tight.approved_total_slots < b_v2.max_total_resident_slots);

    // Ample MemAvailable approves full V2 slots
    const auto ok_full = approve_tp2_moe_budget(b_v2, 110000ULL, true, kTp2ExpertStreamSlotBytes, 4096ULL);
    REQ_CHECK(ok_full.approved);
    REQ_CHECK(ok_full.approved_total_slots == b_v2.max_total_resident_slots);
    REQ_CHECK(ok_full.post_alloc_free_mib >= 4096ULL);

    // Wave B1 Mode A budget + carveout_backed_mib runtime admission approval
    const auto p_wb = Tp2ReclamationPolicy::wave_b_mode_a();
    const auto b_wb = compute_tp2_memory_budget(p_wb);
    REQ_CHECK(b_wb.viable);
    REQ_CHECK(b_wb.display_carveout_bytes == bytes_from_mib(1968ULL));
    REQ_CHECK(b_wb.nvme_staging_bytes == bytes_from_mib(216ULL));
    const auto ok_wb_no_co = approve_tp2_moe_budget(b_wb, 96000ULL, true, kTp2ExpertStreamSlotBytes, 4608ULL, 0ULL);
    const auto ok_wb_co    = approve_tp2_moe_budget(b_wb, 96000ULL, true, kTp2ExpertStreamSlotBytes, 4608ULL, 1968ULL);
    REQ_CHECK(ok_wb_no_co.approved && ok_wb_co.approved);
    REQ_CHECK(ok_wb_co.approved_total_slots > ok_wb_no_co.approved_total_slots);
    REQ_CHECK(ok_wb_co.post_alloc_free_mib >= 4608ULL);

    // Unified cap[0..39] reconciliation check: ds41_tp2_memory_budget == ds41_tp2_expert_cache!
    for (uint32_t avg : {243u, 265u, 274u, 280u, 288u}) {
        std::array<uint32_t, kTp2NumLayers> budget_caps{};
        REQ_CHECK(compute_nonuniform_layer_caps(avg * kTp2NumLayers, default_1214_entropy_weights(), budget_caps));

        std::array<uint32_t, ds41::tp2::kNumLayers> cache_caps{};
        uint32_t mn = 0u, mx = 0u;
        ds41::tp2::compute_layer_caps(avg, true, cache_caps, mn, mx);
        for (int l = 0; l < kTp2NumLayers; ++l) {
            REQ_CHECK(cache_caps[static_cast<size_t>(l)] == budget_caps[static_cast<size_t>(l)]);
        }

        ds41::tp2::Tp2ExpertCacheConfig ccfg{};
        ccfg.avg_cap = avg;
        ccfg.nonuniform_caps = true;
        ds41::tp2::Tp2ExpertCacheDir dir;
        REQ_CHECK(dir.init(ccfg));
        for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
            REQ_CHECK(dir.layer_cap(l) == budget_caps[l]);
        }
    }
}

// ============================================================================
// 2. Deterministic Nonuniform Per-Layer Cap Solver Tests
// ============================================================================
void test_nonuniform_layer_caps() {
    using namespace ds41::tp2_budget;

    const auto weights = default_1214_entropy_weights();
    double w_raw[kTp2NumLayers];
    for (int l = 0; l < kTp2NumLayers; ++l) w_raw[l] = weights[static_cast<size_t>(l)];

    // Test across V0/V2/V3/boundary total_slots
    const uint32_t test_totals[] = {
        7680u,  // exact minimum 40 * 192
        10200u, // avg 255
        11200u, // avg 280 (V2)
        11520u, // avg 288 (V3)
        12000u, // avg 300 (V3+Loan)
        12800u, // avg 320
        15359u, // 1 below max
        15360u, // exact maximum 40 * 384
    };

    for (uint32_t tot : test_totals) {
        uint32_t caps_r0[kTp2NumLayers]{};
        uint32_t caps_r1[kTp2NumLayers]{};
        REQ_CHECK(compute_nonuniform_layer_caps(tot, w_raw, caps_r0));
        REQ_CHECK(compute_nonuniform_layer_caps(tot, w_raw, caps_r1));

        uint64_t sum = 0ULL;
        for (int l = 0; l < kTp2NumLayers; ++l) {
            REQ_CHECK(caps_r0[l] == caps_r1[l]); // bit-identical across both ranks!
            REQ_CHECK(caps_r0[l] >= kTp2MinLayerCap);
            REQ_CHECK(caps_r0[l] <= kTp2MaxLayerCap);
            sum += caps_r0[l];
        }
        REQ_CHECK(sum == tot);
    }

    // At V2 avg=280 (11,200 slots): L0..L3 prioritized near 336..384, middle layers L14/L16 sparser
    uint32_t v2_caps[kTp2NumLayers]{};
    REQ_CHECK(compute_nonuniform_layer_caps(11200u, w_raw, v2_caps));
    for (int l = 0; l < 4; ++l) {
        REQ_CHECK(v2_caps[l] >= 336u && v2_caps[l] <= 384u);
    }
    REQ_CHECK(v2_caps[14] < 270u && v2_caps[16] < 270u);
    REQ_CHECK(v2_caps[1] > v2_caps[16]);

    // Saturation test: extreme weight on L0..L3 hits 384 ceiling without losing slots
    double extreme[kTp2NumLayers];
    for (int l = 0; l < kTp2NumLayers; ++l) extreme[l] = (l < 4) ? 100.0 : 1.0;
    uint32_t ext_caps[kTp2NumLayers]{};
    REQ_CHECK(compute_nonuniform_layer_caps(12000u, extreme, ext_caps));
    REQ_CHECK(ext_caps[0] == 384u && ext_caps[1] == 384u && ext_caps[2] == 384u && ext_caps[3] == 384u);
    uint32_t ext_sum = std::accumulate(ext_caps, ext_caps + kTp2NumLayers, 0u);
    REQ_CHECK(ext_sum == 12000u);

    // Equal weights with remainder 3: L0..L2 prioritized over L4..L39
    double equal_w[kTp2NumLayers];
    for (int l = 0; l < kTp2NumLayers; ++l) equal_w[l] = 1.0;
    uint32_t eq_caps[kTp2NumLayers]{};
    REQ_CHECK(compute_nonuniform_layer_caps(7680u + 3u, equal_w, eq_caps));
    REQ_CHECK(eq_caps[0] == 193u && eq_caps[1] == 193u && eq_caps[2] == 193u && eq_caps[3] == 192u);

    // Fail-closed invalid inputs
    uint32_t bad_caps[kTp2NumLayers]{};
    REQ_CHECK(!compute_nonuniform_layer_caps(7679u, w_raw, bad_caps));
    REQ_CHECK(bad_caps[0] == 0u);
    REQ_CHECK(!compute_nonuniform_layer_caps(15361u, w_raw, bad_caps));

    double bad_w[kTp2NumLayers];
    std::copy(w_raw, w_raw + kTp2NumLayers, bad_w);
    bad_w[7] = 0.0;
    REQ_CHECK(!compute_nonuniform_layer_caps(11200u, bad_w, bad_caps));

    bad_w[7] = -1.0;
    REQ_CHECK(!compute_nonuniform_layer_caps(11200u, bad_w, bad_caps));

    bad_w[7] = std::numeric_limits<double>::quiet_NaN();
    REQ_CHECK(!compute_nonuniform_layer_caps(11200u, bad_w, bad_caps));

    bad_w[7] = std::numeric_limits<double>::infinity();
    REQ_CHECK(!compute_nonuniform_layer_caps(11200u, bad_w, bad_caps));
}

// ============================================================================
// 3. Prefill Plan & CED Single-Sweep Scheduler Tests
// ============================================================================
void test_prefill_plan_and_ced() {
    using namespace ds41::tp2_prefill;
    using namespace ds41::tp2_budget;

    PrefillPlanConfig cfg64{};
    cfg64.bank_slots = 64u;
    cfg64.num_banks  = 2u;

    // 1. Short 8K chunk with < 25% cold hit -> SparseDemand (protects 8K TTFT!)
    const auto d_sparse = plan_prefill_chunk(8192u, 280u, 20u /* 19.2% of 104 */, cfg64);
    REQ_CHECK(d_sparse.strategy == PrefillStrategy::SparseDemand);
    REQ_CHECK(d_sparse.touched_cold == 20u);
    REQ_CHECK(d_sparse.nvme_bytes == 20ULL * kDefaultExpertBytes);
    REQ_CHECK(d_sparse.sweep_saved_bytes == 84ULL * kDefaultExpertBytes);
    REQ_CHECK(d_sparse.sweep_saved_ms > 0.0);
    REQ_CHECK(d_sparse.zero_refill_bubble);

    // 2. Threshold boundary: exact 25% (26/104) with >= 512 tokens -> Paired32kDoubleBankSweep
    const auto d_sweep = plan_prefill_chunk(8192u, 280u, 26u /* exact 25.0% */, cfg64);
    REQ_CHECK(d_sweep.strategy == PrefillStrategy::Paired32kDoubleBankSweep);
    REQ_CHECK(d_sweep.nvme_bytes == 104ULL * kDefaultExpertBytes);
    REQ_CHECK(d_sweep.zero_refill_bubble);

    // 3. Short prompt (< 512 tokens) uses SparseDemand even when > 25% cold (e.g. 50% touched)
    const auto d_short = plan_prefill_chunk(256u, 280u, 52u, cfg64);
    REQ_CHECK(d_short.strategy == PrefillStrategy::SparseDemand);
    REQ_CHECK(d_short.nvme_bytes == 52ULL * kDefaultExpertBytes);

    // 4. Double-buffered 2x64 vs 2x48 bank refill-bubble verification
    // Uniform cap=280 -> 104 cold/L
    uint32_t caps_280[kNumLayers];
    for (int l = 0; l < kNumLayers; ++l) caps_280[l] = 280u;

    const auto plan_128k_64 = plan_prompt_prefill(131072u, caps_280, cfg64);
    REQ_CHECK(plan_128k_64.valid);
    REQ_CHECK(plan_128k_64.num_encoder_macro_chunks == 4u); // 128K / 32K = 4
    REQ_CHECK(plan_128k_64.ced_decoder_sweeps == 1u);       // CED L20..L39 sweeps ONCE!
    REQ_CHECK(plan_128k_64.all_layers_zero_refill_bubble);  // 104 <= 2*64 = 128
    REQ_CHECK(plan_128k_64.max_waves_any_layer == 2u);
    REQ_CHECK(plan_128k_64.layers[0].waves.size() == 2u);
    REQ_CHECK(plan_128k_64.layers[0].waves[0].bank_idx == 0u);
    REQ_CHECK(plan_128k_64.layers[0].waves[0].slot_count == 64u);
    REQ_CHECK(plan_128k_64.layers[0].waves[1].bank_idx == 1u);
    REQ_CHECK(plan_128k_64.layers[0].waves[1].slot_count == 40u);
    // Encoder L0..L19 compute (163.2 ms) hides 104 * 9 MiB / 13 GB/s (75.5 ms) completely!
    REQ_CHECK(plan_128k_64.layers[0].hide_ratio == 1.0);
    REQ_CHECK(plan_128k_64.layers[0].exposed_nvme_ms_per_pass == 0.0);

    // Same 104 cold/L on 2x48 (96 total slots) -> 3 waves [48, 48, 8], refill bubble detected!
    PrefillPlanConfig cfg48 = cfg64;
    cfg48.bank_slots = 48u;
    const auto plan_128k_48 = plan_prompt_prefill(131072u, caps_280, cfg48);
    REQ_CHECK(plan_128k_48.valid);
    REQ_CHECK(!plan_128k_48.all_layers_zero_refill_bubble);
    REQ_CHECK(plan_128k_48.max_waves_any_layer == 3u);
    REQ_CHECK(plan_128k_48.layers[0].waves[0].slot_count == 48u);
    REQ_CHECK(plan_128k_48.layers[0].waves[1].slot_count == 48u);
    REQ_CHECK(plan_128k_48.layers[0].waves[2].slot_count == 8u);
    REQ_CHECK(plan_128k_48.layers[0].waves[2].bank_idx == 0u);

    // At 288 resident (96 cold/L), 2x48 has ZERO refill bubble!
    uint32_t caps_288[kNumLayers];
    for (int l = 0; l < kNumLayers; ++l) caps_288[l] = 288u;
    const auto plan_288_48 = plan_prompt_prefill(131072u, caps_288, cfg48);
    REQ_CHECK(plan_288_48.valid && plan_288_48.all_layers_zero_refill_bubble);
    REQ_CHECK(plan_288_48.max_waves_any_layer == 2u);

    // 5. CED Single-Sweep Invariant across 32K, 128K, 256K:
    // decoder_nvme_bytes stays identical across 32K, 128K, 256K (swept ONCE per prompt!)
    const auto plan_32k  = plan_prompt_prefill(32768u, caps_280, cfg64);
    const auto plan_256k = plan_prompt_prefill(262144u, caps_280, cfg64);
    REQ_CHECK(plan_32k.ced_decoder_sweeps == 1u);
    REQ_CHECK(plan_256k.ced_decoder_sweeps == 1u);
    REQ_CHECK(plan_32k.decoder_nvme_bytes == plan_128k_64.decoder_nvme_bytes);
    REQ_CHECK(plan_256k.decoder_nvme_bytes == plan_128k_64.decoder_nvme_bytes);
    REQ_CHECK(plan_256k.num_encoder_macro_chunks == 8u);
    REQ_CHECK(plan_256k.encoder_nvme_bytes == 8ULL * plan_32k.encoder_nvme_bytes);

    // 6. Asymmetric CED-resident (L20..L39 100% resident = 384): ced_decoder_sweeps == 0!
    uint32_t caps_ced_res[kNumLayers];
    for (int l = 0; l < 20; ++l) caps_ced_res[l] = 192u;
    for (int l = 20; l < 40; ++l) caps_ced_res[l] = 384u;
    const auto plan_ced0 = plan_prompt_prefill(131072u, caps_ced_res, cfg64);
    REQ_CHECK(plan_ced0.valid);
    REQ_CHECK(plan_ced0.ced_decoder_sweeps == 0u);
    REQ_CHECK(plan_ced0.decoder_nvme_bytes == 0ULL);

    // 7. Nonuniform caps where L16 has cap=248 (136 cold > 128): correctly flags refill bubble on L16 only
    const auto w = default_1214_entropy_weights();
    double w_raw[kNumLayers];
    for (int l = 0; l < kNumLayers; ++l) w_raw[l] = w[static_cast<size_t>(l)];
    uint32_t nonunif_caps[kNumLayers]{};
    REQ_CHECK(compute_nonuniform_layer_caps(11200u, w_raw, nonunif_caps));
    const auto plan_nonunif = plan_prompt_prefill(131072u, nonunif_caps, cfg64);
    REQ_CHECK(plan_nonunif.valid);
    REQ_CHECK(plan_nonunif.layers[1].zero_refill_bubble);
    REQ_CHECK(!plan_nonunif.layers[16].zero_refill_bubble);
}

// ============================================================================
// 4. Elastic Revocable CUDA VMM Idle-KV Loan State Machine Tests
// ============================================================================
void test_kv_loan_state_machine() {
    using namespace ds41::tp2_kv_loan;
    using namespace ds41::tp2_budget;

    uint32_t base_caps[kTp2NumLayers]{};
    for (int l = 0; l < kTp2NumLayers; ++l) base_caps[l] = 280u;

    KvLoanConfig cfg{};
    cfg.loan_budget_mib = 1920ULL; // 1.875 GiB -> +5 experts/layer (200 slots * 9 MiB = 1800 MiB)
    cfg.expert_slot_bytes = kTp2ExpertStreamSlotBytes; // 9.000 MiB
    cfg.max_loan_slots_per_layer = 6u;
    cfg.configured_min_free_mib = 4096ULL; // >= 3072 MiB floor
    cfg.pressure_margin_mib = 512ULL;
    cfg.reloan_headroom_mib = 512ULL;
    cfg.kv_reclaim_trigger_tokens = 65536u;
    cfg.kv_reloan_below_tokens = 32768u;
    cfg.reloan_cooldown_steps = 3u;
    REQ_CHECK(cfg.valid());
    REQ_CHECK(cfg.effective_min_free_mib() == 4096ULL);
    REQ_CHECK(cfg.effective_loan_slots_per_layer() == 5u);

    // Startup agreement digest fold sensitivity
    const uint64_t d_base = startup_digest_fold(0ULL, cfg);
    REQ_CHECK(d_base != 0ULL);
    KvLoanConfig cfg_off = cfg;
    cfg_off.enabled = false;
    REQ_CHECK(startup_digest_fold(0ULL, cfg_off) != d_base);
    KvLoanConfig cfg_diff_min = cfg;
    cfg_diff_min.configured_min_free_mib = 3072ULL;
    REQ_CHECK(startup_digest_fold(0ULL, cfg_diff_min) != d_base);
    KvLoanConfig cfg_clamp = cfg;
    cfg_clamp.configured_min_free_mib = 1024ULL; // clamps to 3072 MiB!
    REQ_CHECK(cfg_clamp.effective_min_free_mib() == 3072ULL);
    REQ_CHECK(startup_digest_fold(0ULL, cfg_clamp) == startup_digest_fold(0ULL, cfg_diff_min));

    Tp2ElasticKvLoanStateMachine r0, r1;
    REQ_CHECK(r0.init(cfg, base_caps));
    REQ_CHECK(r1.init(cfg, base_caps));
    REQ_CHECK(r0.state() == KvLoanState::KV_OWNED);
    REQ_CHECK(r0.state_digest_u64() == r1.state_digest_u64());

    // 1. Short-context decode with plenty of MemAvailable -> grants loan (KV_OWNED -> IDLE_LOANED)
    KvLoanDemandInput short_ok{};
    short_ok.active_kv_tokens = 8192u;
    short_ok.pending_prefill_tokens = 0u;
    short_ok.observed_mem_avail_mib = 10000ULL;
    short_ok.has_mem_avail = true;

    auto p0 = r0.evaluate_step(short_ok);
    auto p1 = r1.evaluate_step(short_ok);
    auto v  = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(p0, p1, true);
    REQ_CHECK(v.agreed && v.agreed_target_state == KvLoanState::IDLE_LOANED);
    REQ_CHECK(v.agreed_slots_per_layer == 5u);
    REQ_CHECK(r0.commit_transition(v, 0u, true));
    REQ_CHECK(r1.commit_transition(v, 0u, true));
    REQ_CHECK(r0.state() == KvLoanState::IDLE_LOANED);
    REQ_CHECK(r0.loaned_slots_per_layer() == 5u);
    REQ_CHECK(r0.loaned_total_slots() == 200u);
    REQ_CHECK(r0.effective_layer_cap(0) == 285u);
    REQ_CHECK(r0.state_digest_u64() == r1.state_digest_u64());

    // 2. Hysteresis check: KV in [32K, 64K) keeps IDLE_LOANED without revoking prematurely
    KvLoanDemandInput mid_ctx = short_ok;
    mid_ctx.active_kv_tokens = 48000u;
    p0 = r0.evaluate_step(mid_ctx);
    p1 = r1.evaluate_step(mid_ctx);
    v  = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(p0, p1, true);
    REQ_CHECK(v.agreed && v.agreed_target_state == KvLoanState::IDLE_LOANED);
    REQ_CHECK(r0.commit_transition(v, 4u, true));
    REQ_CHECK(r1.commit_transition(v, 4u, true));
    REQ_CHECK(r0.state() == KvLoanState::IDLE_LOANED);

    // 3. Long-context prefill arrives while in_use_loaned_slots > 0 -> IDLE_LOANED -> RECLAIMING -> KV_OWNED
    KvLoanDemandInput long_pf = mid_ctx;
    long_pf.long_prefill_incoming = true;
    long_pf.in_use_loaned_slots = 3u;
    p0 = r0.evaluate_step(long_pf);
    p1 = r1.evaluate_step(long_pf);
    v  = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(p0, p1, true);
    REQ_CHECK(v.agreed && v.agreed_target_state == KvLoanState::RECLAIMING);
    REQ_CHECK(v.reason == RevokeReason::LongContextPrefill);
    REQ_CHECK(r0.commit_transition(v, 3u, true));
    REQ_CHECK(r1.commit_transition(v, 3u, true));
    REQ_CHECK(r0.state() == KvLoanState::RECLAIMING);
    REQ_CHECK(r0.effective_layer_cap(0) == 285u); // still mapped until drained

    // Drain in-use slots to 0 -> RECLAIMING completes to KV_OWNED
    long_pf.in_use_loaned_slots = 0u;
    p0 = r0.evaluate_step(long_pf);
    p1 = r1.evaluate_step(long_pf);
    v  = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(p0, p1, true);
    REQ_CHECK(v.agreed && v.agreed_target_state == KvLoanState::KV_OWNED);
    REQ_CHECK(r0.commit_transition(v, 0u, true));
    REQ_CHECK(r1.commit_transition(v, 0u, true));
    REQ_CHECK(r0.state() == KvLoanState::KV_OWNED);
    REQ_CHECK(r0.loaned_slots_per_layer() == 0u);
    REQ_CHECK(r0.effective_layer_cap(0) == 280u);
    REQ_CHECK(r0.cooldown_remaining() == 3u);

    // 4. Cooldown blocks immediate re-loan for 3 steps, and hysteresis blocks in [32K, 64K)
    for (int step = 0; step < 3; ++step) {
        p0 = r0.evaluate_step(short_ok);
        p1 = r1.evaluate_step(short_ok);
        v  = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(p0, p1, true);
        REQ_CHECK(v.agreed && v.agreed_target_state == KvLoanState::KV_OWNED);
        REQ_CHECK(r0.commit_transition(v, 0u, true));
        REQ_CHECK(r1.commit_transition(v, 0u, true));
    }
    REQ_CHECK(r0.cooldown_remaining() == 0u);

    // Inside hysteresis band [32K, 64K): still stays KV_OWNED!
    p0 = r0.evaluate_step(mid_ctx);
    p1 = r1.evaluate_step(mid_ctx);
    v  = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(p0, p1, true);
    REQ_CHECK(v.agreed_target_state == KvLoanState::KV_OWNED);
    REQ_CHECK(r0.commit_transition(v, 0u, true));
    REQ_CHECK(r1.commit_transition(v, 0u, true));
    REQ_CHECK(r0.state() == KvLoanState::KV_OWNED);

    // Drops < 32K -> re-loans!
    p0 = r0.evaluate_step(short_ok);
    p1 = r1.evaluate_step(short_ok);
    v  = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(p0, p1, true);
    REQ_CHECK(v.agreed_target_state == KvLoanState::IDLE_LOANED);
    REQ_CHECK(r0.commit_transition(v, 0u, true));
    REQ_CHECK(r1.commit_transition(v, 0u, true));
    REQ_CHECK(r0.state() == KvLoanState::IDLE_LOANED);

    // 5. Emergency memory-pressure immediate revoke (MemAvailable < floor + pressure_margin)
    KvLoanDemandInput pressure = short_ok;
    pressure.observed_mem_avail_mib = 4500ULL; // < 4096 + 512 = 4608
    p0 = r0.evaluate_step(pressure);
    p1 = r1.evaluate_step(pressure);
    REQ_CHECK(p0.emergency_revoke && p0.reason == RevokeReason::EmergencyMemPressure);
    v = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(p0, p1, true);
    REQ_CHECK(v.agreed && v.agreed_target_state == KvLoanState::RECLAIMING);
    REQ_CHECK(r0.commit_transition(v, 0u, true));
    REQ_CHECK(r1.commit_transition(v, 0u, true));
    REQ_CHECK(r0.state() == KvLoanState::KV_OWNED);
    REQ_CHECK(r0.emergency_revokes() == 1ULL);

    // 6. Fail-closed when has_mem_avail == false (cannot grant loan)
    KvLoanDemandInput no_mem = short_ok;
    no_mem.has_mem_avail = false;
    p0 = r0.evaluate_step(no_mem);
    REQ_CHECK(p0.target_state == KvLoanState::KV_OWNED);

    // 7. Peer disagreement fails closed & forces reclaim if loaned
    // Drain cooldown and re-loan first
    for (int step = 0; step < 3; ++step) {
        p0 = r0.evaluate_step(short_ok);
        p1 = r1.evaluate_step(short_ok);
        v  = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(p0, p1, true);
        REQ_CHECK(r0.commit_transition(v, 0u, true));
        REQ_CHECK(r1.commit_transition(v, 0u, true));
    }
    p0 = r0.evaluate_step(short_ok);
    p1 = r1.evaluate_step(short_ok);
    v  = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(p0, p1, true);
    REQ_CHECK(r0.commit_transition(v, 0u, true));
    REQ_CHECK(r1.commit_transition(v, 0u, true));
    REQ_CHECK(r0.state() == KvLoanState::IDLE_LOANED);

    KvLoanRankProposal p1_bad = p1;
    p1_bad.proposal_digest ^= 0x1ULL;
    auto v_bad = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(p0, p1_bad, true);
    REQ_CHECK(!v_bad.agreed);
    REQ_CHECK(!r0.commit_transition(v_bad, 0u, true));
    REQ_CHECK(r0.state() == KvLoanState::RECLAIMING);

    // 8. Asymmetric memory pressure + asymmetric in_use_loaned_slots convergence (no livelock)
    //    MUST converge to KV_OWNED in lockstep without divergence or RECLAIMING livelock!
    {
        Tp2ElasticKvLoanStateMachine a0, a1;
        REQ_CHECK(a0.init(cfg, base_caps));
        REQ_CHECK(a1.init(cfg, base_caps));

        // Grant loan on both ranks
        auto q0 = a0.evaluate_step(short_ok);
        auto q1 = a1.evaluate_step(short_ok);
        auto qv = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(q0, q1, true);
        REQ_CHECK(qv.agreed && qv.agreed_target_state == KvLoanState::IDLE_LOANED);
        REQ_CHECK(a0.commit_transition(qv, 0u, true));
        REQ_CHECK(a1.commit_transition(qv, 0u, true));
        REQ_CHECK(a0.state() == KvLoanState::IDLE_LOANED && a1.state() == KvLoanState::IDLE_LOANED);

        // Scenario A: Rank 0 hits EmergencyMemPressure (in_use=0), Rank 1 sees healthy RAM (in_use=1)
        KvLoanDemandInput r0_press = short_ok;
        r0_press.observed_mem_avail_mib = 4500ULL;
        r0_press.in_use_loaned_slots = 0u;
        KvLoanDemandInput r1_calm = short_ok;
        r1_calm.in_use_loaned_slots = 1u;

        q0 = a0.evaluate_step(r0_press);
        q1 = a1.evaluate_step(r1_calm);
        qv = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(q0, q1, true);
        REQ_CHECK(!qv.agreed);
        REQ_CHECK(qv.agreed_target_state == KvLoanState::RECLAIMING);
        REQ_CHECK(!a0.commit_transition(qv, 0u, true));
        REQ_CHECK(!a1.commit_transition(qv, 1u, true));
        // BOTH ranks enter RECLAIMING (zero divergence!)
        REQ_CHECK(a0.state() == KvLoanState::RECLAIMING && a1.state() == KvLoanState::RECLAIMING);
        REQ_CHECK(a0.state_digest_u64() == a1.state_digest_u64());

        // Next step: Rank 0 already drained (in_use=0), Rank 1 STILL has in_use=1 -> BOTH stay RECLAIMING!
        q0 = a0.evaluate_step(r0_press);
        q1 = a1.evaluate_step(r1_calm);
        qv = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(q0, q1, true);
        REQ_CHECK(!qv.all_ranks_drained);
        (void)a0.commit_transition(qv, 0u, true);
        (void)a1.commit_transition(qv, 1u, true);
        REQ_CHECK(a0.state() == KvLoanState::RECLAIMING && a1.state() == KvLoanState::RECLAIMING);

        // Next step: Rank 1 finishes draining (in_use=0 on both) -> MUST converge to KV_OWNED (NO livelock!)
        r1_calm.in_use_loaned_slots = 0u;
        q0 = a0.evaluate_step(r0_press);
        q1 = a1.evaluate_step(r1_calm);
        REQ_CHECK(q0.proposal_digest == q1.proposal_digest);
        qv = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(q0, q1, true);
        REQ_CHECK(qv.agreed && qv.agreed_target_state == KvLoanState::KV_OWNED && qv.all_ranks_drained);
        REQ_CHECK(a0.commit_transition(qv, 0u, true));
        REQ_CHECK(a1.commit_transition(qv, 0u, true));
        REQ_CHECK(a0.state() == KvLoanState::KV_OWNED && a1.state() == KvLoanState::KV_OWNED);
        REQ_CHECK(a0.state_digest_u64() == a1.state_digest_u64());

        // Scenario B: Both ranks propose revoke from IDLE_LOANED, but Rank 0 has in_use=0 & Rank 1 has in_use=1!
        for (int s = 0; s < 3; ++s) {
            q0 = a0.evaluate_step(short_ok); q1 = a1.evaluate_step(short_ok);
            qv = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(q0, q1, true);
            REQ_CHECK(a0.commit_transition(qv, 0u, true) && a1.commit_transition(qv, 0u, true));
        }
        q0 = a0.evaluate_step(short_ok); q1 = a1.evaluate_step(short_ok);
        qv = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(q0, q1, true);
        REQ_CHECK(a0.commit_transition(qv, 0u, true) && a1.commit_transition(qv, 0u, true));
        REQ_CHECK(a0.state() == KvLoanState::IDLE_LOANED && a1.state() == KvLoanState::IDLE_LOANED);

        KvLoanDemandInput rev_r0 = short_ok;
        rev_r0.long_prefill_incoming = true;
        rev_r0.in_use_loaned_slots = 0u;
        KvLoanDemandInput rev_r1 = short_ok;
        rev_r1.observed_mem_avail_mib = 4500ULL;
        rev_r1.in_use_loaned_slots = 2u;

        q0 = a0.evaluate_step(rev_r0);
        q1 = a1.evaluate_step(rev_r1);
        qv = Tp2ElasticKvLoanStateMachine::evaluate_lockstep_vote(q0, q1, true);
        REQ_CHECK(!qv.all_ranks_drained && qv.max_in_use_loaned_slots == 2u);
        (void)a0.commit_transition(qv, 0u, true);
        (void)a1.commit_transition(qv, 2u, true);
        // CRITICAL: Rank 0 MUST NOT jump to KV_OWNED while Rank 1 is in RECLAIMING!
        REQ_CHECK(a0.state() == KvLoanState::RECLAIMING && a1.state() == KvLoanState::RECLAIMING);
        REQ_CHECK(a0.state_digest_u64() == a1.state_digest_u64());

        // Cluster demand reduction helper check
        const KvLoanDemandInput reduced = Tp2ElasticKvLoanStateMachine::reduce_cluster_demand(rev_r0, rev_r1);
        REQ_CHECK(reduced.observed_mem_avail_mib == 4500ULL);
        REQ_CHECK(reduced.long_prefill_incoming);
        REQ_CHECK(reduced.in_use_loaned_slots == 2u);
        REQ_CHECK(reduced.has_mem_avail);
    }

    // Hardware sync failure transitions to FAULTED fail-closed
    REQ_CHECK(!r1.commit_transition(v, 0u, false));
    REQ_CHECK(r1.state() == KvLoanState::FAULTED);
}

// ============================================================================
// 5. PackVmmLoader Split-Section Skip, Boot SHA-256 & DS41EXPB Tests
// ============================================================================
struct SyntheticTensorSpec {
    std::string name;
    ds41::pack::TensorDType dtype;
    ds41::pack::SectionKind section;
    uint64_t rows;
    uint64_t cols;
    std::vector<uint8_t> stored_bytes;
    std::vector<uint8_t> logical_bytes;
};

std::vector<uint8_t> build_synthetic_ds41_pack(
    const std::vector<SyntheticTensorSpec>& specs,
    const uint8_t checkpoint_sha[32],
    std::vector<uint64_t>& out_file_offsets
) {
    using namespace ds41::pack;
    const uint64_t table_offset = sizeof(PackHeader);
    const uint64_t raw_hdr_end  = table_offset + specs.size() * sizeof(TensorEntry);
    const uint64_t data_offset  = align_up(raw_hdr_end, kPackAlign);

    uint64_t cur = data_offset;
    out_file_offsets.clear();
    std::vector<TensorEntry> entries(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        TensorEntry& e = entries[i];
        std::memset(&e, 0, sizeof(e));
        std::strncpy(e.name, s.name.c_str(), sizeof(e.name) - 1u);
        e.dtype = static_cast<uint32_t>(s.dtype);
        e.section = static_cast<uint32_t>(s.section);
        e.ndim = 2u;
        e.shape[0] = s.rows;
        e.shape[1] = s.cols;
        e.data_offset = cur;
        e.data_nbytes = s.stored_bytes.size();
        e.logical_nbytes = s.logical_bytes.size();
        compute_sha256(s.logical_bytes.data(), s.logical_bytes.size(), e.sha256);
        out_file_offsets.push_back(cur);
        cur = align_up(cur + std::max<uint64_t>(s.stored_bytes.size(), 1ULL), 256ULL);
    }
    const uint64_t total_file_bytes = align_up(cur, kPackAlign);

    PackHeader hdr{};
    std::memcpy(hdr.magic, kPackMagic, 8);
    hdr.version = kPackVersion;
    hdr.rank = 0u;
    hdr.world_size = 2u;
    hdr.flags = PACK_FLAG_SCALE_CODES_HYBRID | PACK_FLAG_DSPARK_BUNDLED;
    hdr.num_tensors = specs.size();
    hdr.table_offset = table_offset;
    hdr.data_offset = data_offset;
    hdr.total_file_bytes = total_file_bytes;
    std::memcpy(hdr.checkpoint_sha256, checkpoint_sha, 32);

    std::vector<uint8_t> buf(static_cast<size_t>(total_file_bytes), 0u);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    std::memcpy(buf.data() + table_offset, entries.data(), entries.size() * sizeof(TensorEntry));
    for (size_t i = 0; i < specs.size(); ++i) {
        if (!specs[i].stored_bytes.empty()) {
            std::memcpy(buf.data() + entries[i].data_offset,
                        specs[i].stored_bytes.data(),
                        specs[i].stored_bytes.size());
        }
    }
    return buf;
}

bool build_synthetic_expb_file(
    const std::string& path,
    uint32_t num_layers,
    uint32_t num_experts,
    uint32_t hidden_size,
    uint32_t inter_rank,
    const uint8_t checkpoint_sha[32],
    bool mod8_align = true
) {
    std::vector<std::vector<uint16_t>> order(num_layers);
    for (uint32_t l = 0u; l < num_layers; ++l) {
        order[l].resize(num_experts);
        for (uint32_t slot = 0u; slot < num_experts; ++slot) {
            order[l][slot] = static_cast<uint16_t>((slot + l + 1u) % num_experts);
        }
    }
    return ds41::tp2::write_expb_file_atomic(
        path, /*rank=*/0u, /*world_size=*/2u, num_layers, num_experts, hidden_size, inter_rank,
        checkpoint_sha, order,
        [](uint32_t l, uint32_t eid, uint8_t* dst, size_t len) {
            for (size_t i = 0u; i < len; ++i) {
                dst[i] = static_cast<uint8_t>((l * 53u + eid * 19u + i * 7u) & 0xFFu);
            }
        },
        mod8_align);
}

void test_pack_vmm_loader_tp2_and_experts_bin() {
    using namespace ds41::pack;

    const std::string pid_str = std::to_string(static_cast<long>(::getpid()));
    const std::string pack_path = "/tmp/ds41_e5_pack_" + pid_str + ".ds41";
    const std::string exp_path  = "/tmp/ds41_e5_exp_" + pid_str + ".experts.bin";
    TempPathGuard g_pack{pack_path};
    TempPathGuard g_exp{exp_path};

    uint8_t ckpt_sha[32];
    for (int i = 0; i < 32; ++i) ckpt_sha[i] = static_cast<uint8_t>(0xA0 + i);

    // Build synthetic tensors across static sections + DSpark + skipped SEC_MOE_EXPERTS
    // Include both raw DTYPE_MXFP4_I8 and DTYPE_SCALE_HYB in SEC_MOE_EXPERTS, plus
    // a 256 KiB tensor so multi-tensor / alignment paths are exercised.
    std::vector<SyntheticTensorSpec> specs;

    {
        SyntheticTensorSpec s;
        s.name = "embed.weight";
        s.dtype = DTYPE_BF16;
        s.section = SEC_EMBED_HEAD;
        s.rows = 64;
        s.cols = 32;
        s.logical_bytes.resize(64u * 32u * 2u);
        for (size_t i = 0; i < s.logical_bytes.size(); ++i) s.logical_bytes[i] = static_cast<uint8_t>((i * 13u + 5u) & 0xFFu);
        s.stored_bytes = s.logical_bytes;
        specs.push_back(std::move(s));
    }
    {
        SyntheticTensorSpec s;
        s.name = "layers.0.moe.experts.0.w1.weight";
        s.dtype = DTYPE_MXFP4_I8;
        s.section = SEC_MOE_EXPERTS;
        s.rows = 256;
        s.cols = 1024;
        s.logical_bytes.resize(256u * 1024u);
        for (size_t i = 0; i < s.logical_bytes.size(); ++i) s.logical_bytes[i] = static_cast<uint8_t>((i * 7u + 19u) & 0xFFu);
        s.stored_bytes = s.logical_bytes;
        specs.push_back(std::move(s));
    }
    {
        // Hybrid 1-bit UE8M0 scale tensor inside SEC_MOE_EXPERTS (4 rows x 16 cols)
        SyntheticTensorSpec s;
        s.name = "layers.0.moe.experts.0.w1.scale";
        s.dtype = DTYPE_SCALE_HYB;
        s.section = SEC_MOE_EXPERTS;
        s.rows = 4;
        s.cols = 16;
        s.logical_bytes.resize(4u * 16u);
        s.stored_bytes.clear();
        for (uint64_t r = 0; r < 4u; ++r) {
            const uint8_t base = static_cast<uint8_t>(120u + r);
            s.stored_bytes.push_back(kScaleRow1Bit);
            s.stored_bytes.push_back(base);
            uint8_t b0 = 0x55u; // alternating 0,1
            uint8_t b1 = 0xAAu; // alternating 0,1
            s.stored_bytes.push_back(b0);
            s.stored_bytes.push_back(b1);
            for (uint64_t c = 0; c < 16u; ++c) {
                const uint8_t bits = (c < 8u) ? b0 : b1;
                const uint8_t bit = static_cast<uint8_t>((bits >> (c & 7u)) & 1u);
                s.logical_bytes[r * 16u + c] = static_cast<uint8_t>(base + bit);
            }
        }
        specs.push_back(std::move(s));
    }
    {
        SyntheticTensorSpec s;
        s.name = "dspark.mtp.0.moe.experts.0.w1.weight";
        s.dtype = DTYPE_MXFP4_I8;
        s.section = SEC_DSPARK_MTP;
        s.rows = 128;
        s.cols = 256;
        s.logical_bytes.resize(128u * 256u);
        for (size_t i = 0; i < s.logical_bytes.size(); ++i) s.logical_bytes[i] = static_cast<uint8_t>((i * 29u + 3u) & 0xFFu);
        s.stored_bytes = s.logical_bytes;
        specs.push_back(std::move(s));
    }

    std::vector<uint64_t> offsets;
    auto pack_bytes = build_synthetic_ds41_pack(specs, ckpt_sha, offsets);
    REQ_CHECK(write_all_file(pack_path, pack_bytes.data(), pack_bytes.size()));

    // 1. Baseline SkipSectionMask == 0 (TP=4 / TP=3 path untouched!)
    PackVmmLoader full_ldr;
    REQ_CHECK(full_ldr.load_file(pack_path, false));
    REQ_CHECK(full_ldr.skip_section_mask() == 0u);
    REQ_CHECK(full_ldr.skipped_payload_bytes() == 0ULL);
    REQ_CHECK(full_ldr.num_tensors() == 4u);
    const auto* full_moe = full_ldr.find("layers.0.moe.experts.0.w1.weight");
    REQ_CHECK(full_moe != nullptr && !full_ldr.is_tensor_skipped(full_moe));
    REQ_CHECK(full_ldr.tensor_data(full_moe) != nullptr);
    std::vector<uint8_t> host_copy;
    REQ_CHECK(full_ldr.copy_tensor_to_host(full_moe, host_copy));
    REQ_CHECK(host_copy == specs[1].stored_bytes);

    // 2. TP=2 Split-Section mode: skip SEC_MOE_EXPERTS while stream-verifying SHA-256 at boot!
    PackVmmLoader tp2_ldr;
    PackLoadOptions tp2_opts{};
    tp2_opts.use_o_direct = false;
    tp2_opts.skip_section_mask = (1u << SEC_MOE_EXPERTS);
    tp2_opts.verify_skipped_sha256 = true;
    REQ_CHECK(tp2_ldr.load_file(pack_path, tp2_opts));
    REQ_CHECK(tp2_ldr.skip_section_mask() == tp2_opts.skip_section_mask);
    REQ_CHECK(tp2_ldr.payload_bytes() < full_ldr.payload_bytes());
    REQ_CHECK(tp2_ldr.skipped_verified_tensors() == 2u);
    REQ_CHECK(tp2_ldr.skipped_payload_bytes() ==
              specs[1].stored_bytes.size() + specs[2].stored_bytes.size());

    // Static + DSpark tensors loaded & readable
    const auto* emb_e = tp2_ldr.find("embed.weight");
    const auto* dsk_e = tp2_ldr.find("dspark.mtp.0.moe.experts.0.w1.weight");
    REQ_CHECK(emb_e != nullptr && !tp2_ldr.is_tensor_skipped(emb_e));
    REQ_CHECK(dsk_e != nullptr && !tp2_ldr.is_tensor_skipped(dsk_e));
    REQ_CHECK(tp2_ldr.copy_tensor_to_host(emb_e, host_copy) && host_copy == specs[0].stored_bytes);
    REQ_CHECK(tp2_ldr.copy_tensor_to_host(dsk_e, host_copy) && host_copy == specs[3].stored_bytes);

    // Skipped SEC_MOE_EXPERTS tensors are NOT in slab_ (tensor_data == nullptr)
    const auto* moe_w = tp2_ldr.find("layers.0.moe.experts.0.w1.weight");
    const auto* moe_s = tp2_ldr.find("layers.0.moe.experts.0.w1.scale");
    REQ_CHECK(moe_w != nullptr && tp2_ldr.is_tensor_skipped(moe_w));
    REQ_CHECK(moe_s != nullptr && tp2_ldr.is_tensor_skipped(moe_s));
    REQ_CHECK(tp2_ldr.tensor_data(moe_w) == nullptr);
    REQ_CHECK(!tp2_ldr.copy_tensor_to_host(moe_w, host_copy));

    const auto sec_moe = tp2_ldr.section_summary(SEC_MOE_EXPERTS);
    REQ_CHECK(sec_moe.total_tensors == 2u && sec_moe.skipped_tensors == 2u && sec_moe.loaded_tensors == 0u);
    const auto sec_dsk = tp2_ldr.section_summary(SEC_DSPARK_MTP);
    REQ_CHECK(sec_dsk.total_tensors == 1u && sec_dsk.loaded_tensors == 1u && sec_dsk.skipped_tensors == 0u);

    // 3. Tampered-byte fail-closed rejection on skipped SEC_MOE_EXPERTS raw tensor
    {
        auto bad_raw = pack_bytes;
        bad_raw[static_cast<size_t>(offsets[1]) + 17u] ^= 0x01u;
        REQ_CHECK(write_all_file(pack_path, bad_raw.data(), bad_raw.size()));
        REQ_CHECK(!tp2_ldr.load_file(pack_path, tp2_opts));
        // Loader state remains intact (atomic rollback!)
        REQ_CHECK(tp2_ldr.copy_tensor_to_host(emb_e, host_copy) && host_copy == specs[0].stored_bytes);
    }

    // 4. Tampered-byte fail-closed rejection on skipped SEC_MOE_EXPERTS DTYPE_SCALE_HYB tensor
    {
        auto bad_hyb = pack_bytes;
        bad_hyb[static_cast<size_t>(offsets[2]) + 3u] ^= 0x04u;
        REQ_CHECK(write_all_file(pack_path, bad_hyb.data(), bad_hyb.size()));
        REQ_CHECK(!tp2_ldr.load_file(pack_path, tp2_opts));
    }

    // 5. Canonical DS41EXPB v1 validation, security DoS/overflow/symlink guards & Python packer E2E!
    {
        using namespace ds41::tp2;
        // 5a. Synthetic DS41EXPB v1 (mod-8 aligned 1 MiB stride, H=64, I=32) + full boot SHA-256!
        REQ_CHECK(build_synthetic_expb_file(exp_path, 2u, 3u, 64u, 32u, ckpt_sha, true));

        ExpertsBinMeta meta{};
        std::string err;
        REQ_CHECK(tp2_ldr.validate_experts_bin(exp_path, meta, /*require_tp2_9mib_geometry=*/false,
                                               /*verify_boot_sha256=*/true, &err));
        REQ_CHECK(meta.valid());
        REQ_CHECK(meta.hdr().num_layers == 2u && meta.hdr().experts_per_layer == 3u);
        REQ_CHECK(meta.hdr().blob_stride_bytes == kExpbMod8BlockBytes);
        REQ_CHECK(meta.layer_cold_tail_bytes(0u, 2u) == kExpbMod8BlockBytes);
        for (uint32_t l = 0u; l < 2u; ++l) {
            for (uint32_t e = 0u; e < 3u; ++e) {
                const uint16_t slot = meta.disk_slot(l, static_cast<uint16_t>(e));
                REQ_CHECK(meta.expert_id(l, slot) == e);
                REQ_CHECK(meta.index.disk_slot_of[l][e] == slot);
                REQ_CHECK(meta.index.eid_of_disk_slot[l][slot] == e);
                const uint64_t expected_off =
                    meta.hdr().data_offset + (static_cast<uint64_t>(l) * 3u + slot) * kExpbMod8BlockBytes;
                REQ_CHECK(meta.expert_file_offset(l, static_cast<uint16_t>(e)) == expected_off);
                REQ_CHECK(meta.index.byte_offset_of[l][e] == expected_off);
            }
        }

        // Reject require_tp2_9mib_geometry=true on H=64, I=32 synthetic file
        ExpertsBinMeta bad_meta{};
        REQ_CHECK(!tp2_ldr.validate_experts_bin(exp_path, bad_meta, /*require_tp2_9mib_geometry=*/true));

        // Reject checkpoint SHA-256 mismatch
        uint8_t wrong_sha[32]{};
        REQ_CHECK(!PackVmmLoader::load_and_validate_experts_bin_meta(exp_path, wrong_sha, bad_meta, false, false));

        // Reject symlink (O_NOFOLLOW hardening)
        {
            const std::string sym_path = exp_path + ".symlink";
            TempPathGuard g_sym{sym_path};
            (void)::unlink(sym_path.c_str());
            REQ_CHECK(::symlink(exp_path.c_str(), sym_path.c_str()) == 0);
            REQ_CHECK(!tp2_ldr.validate_experts_bin(sym_path, bad_meta, false));
            REQ_CHECK(!PackVmmLoader::load_and_validate_experts_bin_meta(sym_path, ckpt_sha, bad_meta, false, false));
        }

        // Reject non-zero tail pad byte (must fail boot SHA-256 + tail-pad zero verification!)
        {
            const std::string bad_pad_path = exp_path + ".badpad";
            TempPathGuard g_bp{bad_pad_path};
            REQ_CHECK(build_synthetic_expb_file(bad_pad_path, 1u, 2u, 64u, 32u, ckpt_sha, true));
            Ds41ExpbIndex idx;
            REQ_CHECK(load_expb_index(bad_pad_path, idx));
            const uint64_t pad_off = idx.entries[0].byte_offset + idx.entries[0].payload_bytes + 7ULL;
            const int fd = ::open(bad_pad_path.c_str(), O_RDWR);
            REQ_CHECK(fd >= 0);
            const uint8_t nonzero = 0x42u;
            REQ_CHECK(::pwrite(fd, &nonzero, 1u, static_cast<off_t>(pad_off)) == 1);
            ::close(fd);
            REQ_CHECK(!verify_expb_boot_sha256(bad_pad_path, idx, nullptr, &err, false));
            REQ_CHECK(err.find("tail pad") != std::string::npos);
        }

        // Reject non-zero W13 inter-pad byte (must fail boot SHA-256 + W13 inter-pad zero verification!)
        {
            const std::string bad_w13_path = exp_path + ".badw13pad";
            TempPathGuard g_w13{bad_w13_path};
            REQ_CHECK(build_synthetic_expb_file(bad_w13_path, 1u, 2u, 64u, 32u, ckpt_sha, true));
            Ds41ExpbIndex idx;
            REQ_CHECK(load_expb_index(bad_w13_path, idx));
            const uint64_t w13_pad_off = idx.entries[0].byte_offset + idx.hdr.off_w3_scale + 64ULL + 16ULL;
            const int fd = ::open(bad_w13_path.c_str(), O_RDWR);
            REQ_CHECK(fd >= 0);
            const uint8_t nonzero = 0x5Au;
            REQ_CHECK(::pwrite(fd, &nonzero, 1u, static_cast<off_t>(w13_pad_off)) == 1);
            ::close(fd);
            REQ_CHECK(!verify_expb_boot_sha256(bad_w13_path, idx, nullptr, &err, false));
            REQ_CHECK(err.find("W13 inter-pad") != std::string::npos);
        }

        // Reject 100 GiB sparse-file `data_offset` OOM DoS BEFORE allocating!
        {
            const std::string dos_path = exp_path + ".dos";
            TempPathGuard g_dos{dos_path};
            Ds41ExpbHeader evil{};
            std::memcpy(evil.magic, kExpbMagic, 8u);
            evil.version           = kExpbVersion;
            evil.rank              = 0u;
            evil.world_size        = 2u;
            evil.flags             = kExpbFlagRoleMajor;
            evil.num_layers        = 1u;
            evil.experts_per_layer = 2u;
            evil.hidden_size       = 64u;
            evil.inter_rank        = 32u;
            evil.off_w1_weight     = 0ULL;
            evil.off_w3_weight     = 1024ULL;
            evil.off_w1_scale      = 2048ULL;
            evil.off_w3_scale      = 2112ULL;
            evil.off_w2_weight     = 65536ULL;
            evil.off_w2_scale      = 66560ULL;
            evil.payload_bytes     = 66624ULL;
            evil.blob_stride_bytes = kExpbMod8BlockBytes;
            evil.table_offset      = kExpbHeaderBytes;
            evil.data_offset       = 100ULL << 30; // 100 GiB DoS data_offset!
            evil.total_file_bytes  = evil.data_offset + 2ULL * kExpbMod8BlockBytes;
            std::memcpy(evil.checkpoint_sha256, ckpt_sha, 32u);

            const int fd = ::open(dos_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
            REQ_CHECK(fd >= 0);
            REQ_CHECK(::write(fd, &evil, sizeof(evil)) == static_cast<ssize_t>(sizeof(evil)));
            // Sparse-extend to match total_file_bytes without consuming disk space
            REQ_CHECK(::ftruncate(fd, static_cast<off_t>(evil.total_file_bytes)) == 0);
            ::close(fd);
            REQ_CHECK(!PackVmmLoader::load_and_validate_experts_bin_meta(
                dos_path, ckpt_sha, bad_meta, false, false, true, false, 0u, 2u, &err));
        }

        // Reject 64-bit integer addition wraparound in header geometry!
        {
            Ds41ExpbHeader wrap{};
            std::memcpy(wrap.magic, kExpbMagic, 8u);
            wrap.version           = kExpbVersion;
            wrap.rank              = 0u;
            wrap.world_size        = 2u;
            wrap.flags             = kExpbFlagRoleMajor;
            wrap.num_layers        = 1u;
            wrap.experts_per_layer = 4u;
            wrap.hidden_size       = 64u;
            wrap.inter_rank        = 32u;
            wrap.off_w1_weight     = 0ULL;
            wrap.off_w3_weight     = 1024ULL;
            wrap.off_w1_scale      = 2048ULL;
            wrap.off_w3_scale      = 2112ULL;
            wrap.off_w2_weight     = 65536ULL;
            wrap.off_w2_scale      = 66560ULL;
            wrap.payload_bytes     = 66624ULL;
            wrap.blob_stride_bytes = 0x3FFFFFFFFFFF0000ULL; // wraps 4 * stride + data_offset!
            wrap.table_offset      = kExpbHeaderBytes;
            wrap.data_offset       = kExpbMdtsBytes;
            wrap.total_file_bytes  = 256ULL;
            ExpbValidateOptions vopts{};
            vopts.require_mod8_align = false;
            REQ_CHECK(!validate_expb_header(wrap, 256ULL, vopts, nullptr, nullptr, &err));
        }

        // Reject truncated file, bad magic, corrupt order_sha256, and duplicate expert_id
        {
            const std::string mut_path = exp_path + ".mut";
            TempPathGuard g_mut{mut_path};
            REQ_CHECK(build_synthetic_expb_file(mut_path, 1u, 2u, 64u, 32u, ckpt_sha, true));
            Ds41ExpbIndex orig;
            REQ_CHECK(load_expb_index(mut_path, orig));

            // (a) Corrupt order_sha256
            {
                const int fd = ::open(mut_path.c_str(), O_RDWR);
                REQ_CHECK(fd >= 0);
                uint8_t b = 0u;
                const off_t off = static_cast<off_t>(offsetof(Ds41ExpbHeader, order_sha256));
                REQ_CHECK(::pread(fd, &b, 1u, off) == 1);
                b ^= 0xFFu;
                REQ_CHECK(::pwrite(fd, &b, 1u, off) == 1);
                ::close(fd);
                REQ_CHECK(!tp2_ldr.validate_experts_bin(mut_path, bad_meta, false));
            }
            // (b) Duplicate expert_id in entry table
            REQ_CHECK(build_synthetic_expb_file(mut_path, 1u, 2u, 64u, 32u, ckpt_sha, true));
            {
                const int fd = ::open(mut_path.c_str(), O_RDWR);
                REQ_CHECK(fd >= 0);
                const uint32_t dup_eid = orig.entries[0].expert_id;
                const off_t off = static_cast<off_t>(
                    kExpbHeaderBytes + kExpbEntryBytes + offsetof(Ds41ExpbEntry, expert_id));
                REQ_CHECK(::pwrite(fd, &dup_eid, sizeof(dup_eid), off) == static_cast<ssize_t>(sizeof(dup_eid)));
                ::close(fd);
                REQ_CHECK(!tp2_ldr.validate_experts_bin(mut_path, bad_meta, false));
            }
            // (c) Bad magic
            REQ_CHECK(build_synthetic_expb_file(mut_path, 1u, 2u, 64u, 32u, ckpt_sha, true));
            {
                const int fd = ::open(mut_path.c_str(), O_RDWR);
                REQ_CHECK(fd >= 0);
                const char bad_m = 'X';
                REQ_CHECK(::pwrite(fd, &bad_m, 1u, 0) == 1);
                ::close(fd);
                REQ_CHECK(!tp2_ldr.validate_experts_bin(mut_path, bad_meta, false));
            }
            // (d) Truncated file
            REQ_CHECK(build_synthetic_expb_file(mut_path, 1u, 2u, 64u, 32u, ckpt_sha, true));
            REQ_CHECK(::truncate(mut_path.c_str(), static_cast<off_t>(orig.hdr.total_file_bytes - 4096ULL)) == 0);
            REQ_CHECK(!tp2_ldr.validate_experts_bin(mut_path, bad_meta, false));
        }

        // 5b. Full Python `pack/pack_model_1214.py --split-experts-bin` -> C++ Ds41ExpbIndex round-trip!
        //     Proves Python packer, PackVmmLoader, and C++ Ds41ExpbIndex agree to the EXACT byte!
        {
            const std::string py_dir = "/tmp/ds41_e1_cpp_expb_" + pid_str;
            const std::string py_script = "/tmp/ds41_e1_cpp_expb_" + pid_str + "_gen.py";
            TempPathGuard g_py{py_script};
            const std::string script_body =
                "import hashlib, json, os, shutil, struct, sys\n"
                "sys.path.insert(0, 'pack')\n"
                "import pack_model_1214 as pm\n"
                "d = '" + py_dir + "'\n"
                "shutil.rmtree(d, ignore_errors=True)\n"
                "ckpt = os.path.join(d, 'ckpt')\n"
                "out = os.path.join(d, 'out')\n"
                "os.makedirs(ckpt, exist_ok=True)\n"
                "H, I_full, L, E = 64, 64, 2, 4\n"
                "tensors = {'norm.weight': ('BF16', [H], bytes([0x3F, 0x80] * H))}\n"
                "for l in range(L):\n"
                "    for e in range(E):\n"
                "        p = f'layers.{l}.ffn.experts.{e}.'\n"
                "        tensors[p+'w1.weight'] = ('I8', [I_full, H//2], bytes(((l*7+e*13+i)&0xFF) for i in range(I_full*(H//2))))\n"
                "        tensors[p+'w3.weight'] = ('I8', [I_full, H//2], bytes(((l*11+e*17+i)&0xFF) for i in range(I_full*(H//2))))\n"
                "        tensors[p+'w2.weight'] = ('I8', [H, I_full//2], bytes(((l*19+e*23+i)&0xFF) for i in range(H*(I_full//2))))\n"
                "        tensors[p+'w1.scale']  = ('F8_E8M0', [I_full, H//32], bytes((120+((l+e+i)&3)) for i in range(I_full*(H//32))))\n"
                "        tensors[p+'w3.scale']  = ('F8_E8M0', [I_full, H//32], bytes((122+((l+e+i)&3)) for i in range(I_full*(H//32))))\n"
                "        tensors[p+'w2.scale']  = ('F8_E8M0', [H, I_full//32], bytes((124+((l+e+i)&3)) for i in range(H*(I_full//32))))\n"
                "hdr = {}\n"
                "off = 0\n"
                "blobs = []\n"
                "for k in sorted(tensors):\n"
                "    dt, sh, b = tensors[k]\n"
                "    hdr[k] = {'dtype': dt, 'shape': sh, 'data_offsets': [off, off+len(b)]}\n"
                "    blobs.append(b)\n"
                "    off += len(b)\n"
                "hb = json.dumps(hdr, separators=(',', ':')).encode('utf-8')\n"
                "sp = os.path.join(ckpt, 'model-00001-of-00001.safetensors')\n"
                "with open(sp, 'wb') as f:\n"
                "    f.write(struct.pack('<Q', len(hb)) + hb + b''.join(blobs))\n"
                "idx_b = json.dumps({'metadata': {}, 'weight_map': {k: 'model-00001-of-00001.safetensors' for k in tensors}}).encode('utf-8')\n"
                "with open(os.path.join(ckpt, 'model.safetensors.index.json'), 'wb') as f:\n"
                "    f.write(idx_b)\n"
                "ckpt_sha = hashlib.sha256(idx_b).digest()\n"
                "ord_raw = pm.encode_expert_order_v1([[3, 1, 0, 2], [2, 0, 3, 1]], ckpt_sha)\n"
                "ord_p = os.path.join(d, 'order.bin')\n"
                "with open(ord_p, 'wb') as f:\n"
                "    f.write(ord_raw)\n"
                "pm.pack_all_ranks(ckpt, out, world_size=2, split_experts_bin=True, expert_order_path=ord_p, verbose=False)\n"
                "pm.verify_experts_bin(os.path.join(out, 'rank0.experts.bin'), verify_sha256=True)\n"
                "pm.verify_experts_bin(os.path.join(out, 'rank1.experts.bin'), verify_sha256=True)\n"
                "# Reject duplicate & out-of-range orders in encode & decode!\n"
                "for bad_order in ([[0, 0, 1, 2], [0, 1, 2, 3]], [[0, 1, 2, 99], [0, 1, 2, 3]]):\n"
                "    try:\n"
                "        pm.encode_expert_order_v1(bad_order, ckpt_sha)\n"
                "        raise AssertionError('encode_expert_order_v1 accepted non-bijection')\n"
                "    except ValueError:\n"
                "        pass\n"
                "    bad_payload = struct.pack('<4I', *bad_order[0]) + struct.pack('<4I', *bad_order[1])\n"
                "    bad_hdr = struct.pack(pm.EXPERTS_ORDER_HDR_FMT, pm.EXPERTS_ORDER_MAGIC, pm.EXPERTS_ORDER_VERSION,\n"
                "                          2, 4, 0, ckpt_sha, 0, hashlib.sha256(bad_payload).digest())\n"
                "    try:\n"
                "        pm.decode_expert_order_v1(bad_hdr + bad_payload, ckpt_sha)\n"
                "        raise AssertionError('decode_expert_order_v1 accepted non-bijection')\n"
                "    except ValueError:\n"
                "        pass\n";
            REQ_CHECK(write_all_file(py_script,
                                     reinterpret_cast<const uint8_t*>(script_body.data()),
                                     script_body.size()));
            const std::string cmd = "python3 -B '" + py_script + "'";
            const int rc = std::system(cmd.c_str());
            REQ_CHECK(rc == 0);

            // Load rank0.ds41 + rank0.experts.bin and rank1.ds41 + rank1.experts.bin in C++!
            for (uint32_t rk = 0u; rk < 2u; ++rk) {
                const std::string p_ds41 = py_dir + "/out/rank" + std::to_string(rk) + ".ds41";
                const std::string p_expb = py_dir + "/out/rank" + std::to_string(rk) + ".experts.bin";
                PackVmmLoader ldr;
                REQ_CHECK(ldr.load_file(p_ds41, false));
                ExpertsBinMeta py_meta{};
                REQ_CHECK(ldr.validate_experts_bin(p_expb, py_meta, /*require_tp2_9mib_geometry=*/false,
                                                   /*verify_boot_sha256=*/true, &err));
                REQ_CHECK(py_meta.hdr().rank == rk && py_meta.hdr().world_size == 2u);
                REQ_CHECK((py_meta.hdr().flags & kExpbFlagSorted) != 0u);
                REQ_CHECK((py_meta.hdr().flags & kExpbFlagRoleMajor) != 0u);
                REQ_CHECK(py_meta.hdr().off_w1_weight == 0ULL &&
                          py_meta.hdr().off_w3_weight == 1024ULL &&
                          py_meta.hdr().off_w1_scale  == 2048ULL &&
                          py_meta.hdr().off_w3_scale  == 2112ULL &&
                          py_meta.hdr().off_w2_weight == 65536ULL &&
                          py_meta.hdr().off_w2_scale  == 66560ULL &&
                          py_meta.hdr().payload_bytes == 66624ULL);
                REQ_CHECK(py_meta.hdr().num_layers == 2u && py_meta.hdr().experts_per_layer == 4u);
                REQ_CHECK(py_meta.hdr().hidden_size == 64u && py_meta.hdr().inter_rank == 32u);
                // Exact custom DS41ORD1 permutation preserved in C++ Ds41ExpbIndex!
                // Layer 0: disk slots [0..3] -> eids [3, 1, 0, 2]
                REQ_CHECK(py_meta.expert_id(0u, 0u) == 3u && py_meta.expert_id(0u, 1u) == 1u &&
                          py_meta.expert_id(0u, 2u) == 0u && py_meta.expert_id(0u, 3u) == 2u);
                REQ_CHECK(py_meta.disk_slot(0u, 3u) == 0u && py_meta.disk_slot(0u, 1u) == 1u &&
                          py_meta.disk_slot(0u, 0u) == 2u && py_meta.disk_slot(0u, 2u) == 3u);
                // Layer 1: disk slots [0..3] -> eids [2, 0, 3, 1]
                REQ_CHECK(py_meta.expert_id(1u, 0u) == 2u && py_meta.expert_id(1u, 1u) == 0u &&
                          py_meta.expert_id(1u, 2u) == 3u && py_meta.expert_id(1u, 3u) == 1u);
            }
            // Cross-rank pairing (rank0.ds41 + rank1.experts.bin) MUST fail closed!
            {
                PackVmmLoader r0_ldr;
                REQ_CHECK(r0_ldr.load_file(py_dir + "/out/rank0.ds41", false));
                ExpertsBinMeta bad_rk{};
                REQ_CHECK(!r0_ldr.validate_experts_bin(py_dir + "/out/rank1.experts.bin", bad_rk, false));
            }
            const std::string rm_cmd = "rm -rf '" + py_dir + "'";
            (void)std::system(rm_cmd.c_str());
        }
    }
}

} // namespace

int main() {
    test_memory_budget_and_reclamation();
    test_nonuniform_layer_caps();
    test_prefill_plan_and_ced();
    test_kv_loan_state_machine();
    test_pack_vmm_loader_tp2_and_experts_bin();
    std::printf("[PASS] test_tp2_budget_and_plan_host: %d checks passed!\n", g_checks);
    return 0;
}
