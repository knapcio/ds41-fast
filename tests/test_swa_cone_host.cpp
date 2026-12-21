// ============================================================================
// tests/test_swa_cone_host.cpp — Pass 15E Host Verification Suite
//   Compiled with: clang++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude
//
// Verifies:
//   1. Exact SWA-Cone Replay length rule (`min_replay_tokens(128,20,256)==3072`),
//      planning, page-contiguity checks, admission guard (`is_chunked` revert),
//      SWA floor vector, compressor write masking, and page copy descriptors.
//   2. Full 20-layer SWA-128 + CSA2 causal-cone equivalence proof:
//      - N=3072 replay with poisoned SWA < s is BIT-EXACT (0 diffs) vs cold
//        prefill on ALL rows r >= F AND ALL adopted tree SWA rows r >= F - 512!
//      - Negative control: N=2048 < 2540 FAILS parity at r = F (proving the
//        20-layer cone dependency is genuinely exercised!).
//   3. SWA Prompt-Tail Keep (1024) rules 1/2/3 (chunked-safe + bounded hold).
//   4. Prefill Bypass (8192) Solo Short Pass strict alternation + Rank-Invariant
//      Integer Decode Yield cost model, bounds, and early cancellation.
//   5. Pure-host inclusion & invariants of `include/ds41_prefill_superbatch.cuh`
//      (`SuperbatchPlan16K`, `select_row_split_size`, `CedCyclic4View`).
// ============================================================================

#include "ds41_prefill_superbatch.cuh"
#include "ds41_swa_cone.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_TRUE(cond, msg)                                                       \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK FAIL %s:%d: %s\n", __FILE__, __LINE__,      \
                         (msg));                                                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

using namespace ds41::swa_cone;

inline uint64_t mix64(uint64_t a, uint64_t b, uint64_t c) noexcept {
    uint64_t x = a ^ (b + 0x9E3779B97F4A7C15ULL) ^ ((c << 17) | (c >> 47));
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

// ============================================================================
// 1. Exact SWA-Cone Length Rule & Planning Tests
// ============================================================================
void test_swa_cone_length_and_plan() {
    // 127 * 20 = 2540; guard = 127*19 + 256 + 256 = 2925 -> ceil256 = 3072
    CHECK_TRUE(min_replay_tokens(128, 20, 256) == 3072, "min_replay_tokens(128,20,256) must be 3072");
    // Verify tree adoption boundary F - 512 >= s + 127*19 when N = 3072
    CHECK_TRUE(3072 - 512 >= 127 * 19, "N=3072 must protect tree-adopted SWA at layer 19");
    // For 64-token pages: guard = 2413 + 128 + 64 = 2605 -> ceil64 = 2624
    CHECK_TRUE(min_replay_tokens(128, 20, 64) == 2624, "min_replay_tokens(128,20,64) must be 2624");

    // 320K multi-turn resume with evicted SWA (m=0, F=327680, N=8192)
    auto s320 = plan_window(/*m=*/0, /*F=*/327680, /*N=*/8192, /*min_save=*/8192, /*page=*/256);
    CHECK_TRUE(s320.has_value() && *s320 == 319488, "320K resume must start at s = F - 8192 = 319488");

    // 700K multi-turn resume (m=256, F=700416, N=8192)
    auto s700 = plan_window(/*m=*/256, /*F=*/700416, /*N=*/8192, /*min_save=*/8192, /*page=*/256);
    CHECK_TRUE(s700.has_value() && *s700 == 692224, "700K resume must start at s = 692224");

    // Unaligned F or N or insufficient savings -> nullopt
    CHECK_TRUE(!plan_window(0, 327681, 8192, 8192, 256).has_value(), "unaligned F must fail");
    CHECK_TRUE(!plan_window(0, 327680, 8190, 8192, 256).has_value(), "unaligned N must fail");
    CHECK_TRUE(!plan_window(315000, 327680, 8192, 8192, 256).has_value(), "saving < min_save must fail");

    // Build contiguous device page indices for F = 32768 (128 pages of 256 tokens, non-trivial physical page map)
    constexpr int32_t F = 32768;
    constexpr int32_t P = 256;
    std::vector<int32_t> dev_idx(F);
    for (int32_t pg = 0; pg < F / P; ++pg) {
        const int32_t phys_page = 1000 - pg * 3; // Arbitrary valid physical page ID
        for (int32_t off = 0; off < P; ++off) {
            dev_idx[static_cast<size_t>(pg * P + off)] = phys_page * P + off;
        }
    }

    SwaConeConfig cfg;
    cfg.enabled = true;
    cfg.replay_tokens = 8192;
    cfg.min_save_tokens = 8192;
    cfg.page_size = P;
    CHECK_TRUE(cfg.valid(), "default SwaConeConfig must be valid");

    auto plan = plan_swa_cone_request(/*m=*/0, F, F, dev_idx, cfg);
    CHECK_TRUE(plan.active, "valid 32K resume must activate SWA-Cone plan");
    CHECK_TRUE(plan.s == 24576 && plan.full_hit == 32768 && plan.replay_len() == 8192, "exact replay range");
    CHECK_TRUE(plan.saved_tokens() == 24576, "exact saved tokens");
    CHECK_TRUE(plan.src_pages.size() == 32u, "8192 / 256 = 32 resident pages");
    CHECK_TRUE(plan.src_pages[0] == (1000 - 96 * 3), "first src_page matches page 96");
    CHECK_TRUE(plan.src_pages[31] == (1000 - 127 * 3), "last src_page matches page 127");

    // Non-contiguous page in [s, F) -> fail closed!
    auto bad_idx = dev_idx;
    bad_idx[24576 + 17] += 5;
    auto bad_plan = plan_swa_cone_request(0, F, F, bad_idx, cfg);
    CHECK_TRUE(!bad_plan.active, "non-contiguous page must fail closed to stock");

    // Unpinned full_hit -> fail closed!
    auto unpinned = plan_swa_cone_request(0, F, F - 256, dev_idx, cfg);
    CHECK_TRUE(!unpinned.active, "unpinned full_hit must fail closed");

    // Ineligible cache/req flags -> fail closed!
    SwaConeEligibility elig;
    elig.hicache_enabled = true;
    CHECK_TRUE(!plan_swa_cone_request(0, F, F, dev_idx, cfg, elig).active, "HiCache must disable cone");
    elig = SwaConeEligibility{};
    elig.wants_prompt_logprobs = true;
    CHECK_TRUE(!plan_swa_cone_request(0, F, F, dev_idx, cfg, elig).active, "prompt logprobs must disable cone");

    // First-chunk admission contamination guard:
    //   1. Whole-prompt pass (is_chunked == false) MUST revert!
    {
        auto p1 = plan;
        CHECK_TRUE(!validate_first_chunk_admission(p1, 8192, /*is_chunked=*/false),
                   "non-chunked pass must revert to stock match");
        CHECK_TRUE(!p1.active && p1.s == 0 && p1.src_pages.empty(), "reverted plan must restore stock");
    }
    //   2. Short first chunk (< replay_len) MUST revert!
    {
        auto p2 = plan;
        CHECK_TRUE(!validate_first_chunk_admission(p2, 4096, /*is_chunked=*/true),
                   "chunk shorter than replay_len must revert");
        CHECK_TRUE(!p2.active, "reverted plan inactive");
    }
    //   3. Chunked pass covering [s, F) stays active!
    {
        auto p3 = plan;
        CHECK_TRUE(validate_first_chunk_admission(p3, 8192, /*is_chunked=*/true),
                   "chunked pass covering replay_len must stay active");
        CHECK_TRUE(p3.active, "valid plan remains active");
    }

    // Forward metadata helpers: floor vector, compressor write mask, page copy ops
    ConeBatch batch;
    batch.page_size = 256;
    batch.entries.push_back({/*start=*/128, /*n=*/512, /*ext=*/768, /*s=*/24576, {10, 20}});
    auto floor = build_swa_floor_vector(batch, /*padded_rows=*/1024);
    CHECK_TRUE(floor[0] == 0 && floor[127] == 0, "rows before replay entry have floor 0");
    CHECK_TRUE(floor[128] == 24576 && floor[895] == 24576, "replaying req rows floored at s");
    CHECK_TRUE(floor[896] == 0 && floor[1023] == 0, "rows after replay entry have floor 0");

    std::vector<int32_t> c1(1024, 777), c2(1024, 888);
    mask_compressor_write_locs(batch, &c1, &c2);
    CHECK_TRUE(c1[127] == 777 && c2[127] == 888, "pre-replay locs untouched");
    CHECK_TRUE(c1[128] == 0 && c1[639] == 0 && c2[128] == 0 && c2[639] == 0,
               "replay rows [start, start+n) redirected to padding slot 0");
    CHECK_TRUE(c1[640] == 777 && c2[640] == 888, "fresh post-F rows keep real compressor locs");

    std::vector<int32_t> out_loc(1024, 0);
    for (int32_t i = 0; i < 256; ++i) out_loc[static_cast<size_t>(128 + i)] = 50 * 256 + i;
    for (int32_t i = 0; i < 256; ++i) out_loc[static_cast<size_t>(384 + i)] = 51 * 256 + i;
    auto copies = build_full_page_copy_ops(batch, out_loc, /*rows_per_full_page=*/2);
    CHECK_TRUE(copies.size() == 4u, "2 pages * 2 subrows = 4 copy ops");
    CHECK_TRUE(copies[0].src_row == 20 && copies[0].dst_row == 100, "page 0 sub 0");
    CHECK_TRUE(copies[1].src_row == 21 && copies[1].dst_row == 101, "page 0 sub 1");
    CHECK_TRUE(copies[2].src_row == 40 && copies[2].dst_row == 102, "page 1 sub 0");
    CHECK_TRUE(copies[3].src_row == 41 && copies[3].dst_row == 103, "page 1 sub 1");
}

// ============================================================================
// 2. Full 20-Layer SWA-128 + Resident CSA2 Causal-Cone Exactness Simulator
// ============================================================================
struct ConeSimResult {
    std::vector<uint64_t> final_h;                   // [L] output of layer 19
    std::vector<std::vector<uint64_t>> swa_kv;       // [20][L] per-layer SWA KV
    std::array<std::vector<uint64_t>, 3> csa2_kv;    // kv_source layers {2, 8, 14}
};

// Exact causal 20-layer SWA-128 + CSA2 model:
//   - Layer l in 0..19 has SWA-128 reading swa_kv[l][max(floor, r - 127) .. r].
//   - Layers {2, 8, 14} write compressed KV (ratio 2) unless masked (r < F on replay).
//   - Layers 2..7 read src 0, 8..13 read src 1, 14..19 read src 2 for positions <= r.
ConeSimResult run_20layer_swa_csa2_sim(
    int32_t L,
    int32_t start_s,
    int32_t F,
    bool is_replay,
    const std::array<std::vector<uint64_t>, 3>* resident_csa2
) {
    constexpr int32_t E = 20;
    constexpr int32_t W = 128;
    ConeSimResult res;
    res.swa_kv.assign(E, std::vector<uint64_t>(static_cast<size_t>(L), 0xDEADBEEFCAFEBABEULL));
    for (int s = 0; s < 3; ++s) {
        if (is_replay && resident_csa2 != nullptr) {
            res.csa2_kv[s] = (*resident_csa2)[s];
            res.csa2_kv[s].resize(static_cast<size_t>(L / 2), 0ULL);
        } else {
            res.csa2_kv[s].assign(static_cast<size_t>(L / 2), 0ULL);
        }
    }

    // Token embeddings for [start_s, L) (exact per-row function of token ID & position)
    std::vector<uint64_t> h(static_cast<size_t>(L), 0xBAD00000BAD00000ULL);
    for (int32_t r = start_s; r < L; ++r) {
        h[static_cast<size_t>(r)] = mix64(0x123456789ABCDEF0ULL, static_cast<uint64_t>(r), static_cast<uint64_t>(r * 31 + 7));
    }

    const int32_t swa_floor = is_replay ? start_s : 0;
    for (int32_t l = 0; l < E; ++l) {
        // Compute SWA KV for rows [start_s, L)
        for (int32_t r = start_s; r < L; ++r) {
            res.swa_kv[static_cast<size_t>(l)][static_cast<size_t>(r)] =
                mix64(h[static_cast<size_t>(r)], static_cast<uint64_t>(l * 997 + 11), static_cast<uint64_t>(r));
        }

        // Compressor write at kv_source layers {2, 8, 14} (ratio 2):
        // On replay, writes for r < F are masked to padding slot 0 (keeping resident_csa2 intact!).
        int src_write = (l == 2) ? 0 : (l == 8) ? 1 : (l == 14) ? 2 : -1;
        if (src_write >= 0) {
            for (int32_t r = start_s; r < L; ++r) {
                if ((r & 1) == 1) {
                    if (is_replay && r < F) continue; // Masked to padding slot 0!
                    res.csa2_kv[static_cast<size_t>(src_write)][static_cast<size_t>(r / 2)] =
                        mix64(h[static_cast<size_t>(r - 1)], h[static_cast<size_t>(r)], static_cast<uint64_t>(l));
                }
            }
        }

        int src_read = (l < 2) ? -1 : (l < 8) ? 0 : (l < 14) ? 1 : 2;
        std::vector<uint64_t> next_h(static_cast<size_t>(L), 0xBAD00000BAD00000ULL);
        for (int32_t r = start_s; r < L; ++r) {
            // SWA-128 causal attention over [max(swa_floor, r - 127), r]
            const int32_t k0 = std::max(swa_floor, r - (W - 1));
            uint64_t swa_acc = 0x55AA55AA55AA55AAULL;
            for (int32_t k = k0; k <= r; ++k) {
                swa_acc = mix64(swa_acc, res.swa_kv[static_cast<size_t>(l)][static_cast<size_t>(k)],
                                static_cast<uint64_t>(r - k));
            }
            // CSA2 global compressed KV read (positions <= r)
            uint64_t csa_acc = 0xA5A5A5A5A5A5A5A5ULL;
            if (src_read >= 0) {
                const int32_t comp_n = (r + 1) / 2;
                // Sample deterministic subset + endpoints of resident compressed KV
                if (comp_n > 0) {
                    csa_acc = mix64(csa_acc, res.csa2_kv[static_cast<size_t>(src_read)][0], 1ULL);
                    csa_acc = mix64(csa_acc, res.csa2_kv[static_cast<size_t>(src_read)][static_cast<size_t>(comp_n / 2)], 2ULL);
                    csa_acc = mix64(csa_acc, res.csa2_kv[static_cast<size_t>(src_read)][static_cast<size_t>(comp_n - 1)], 3ULL);
                }
            }
            next_h[static_cast<size_t>(r)] = mix64(h[static_cast<size_t>(r)], swa_acc, csa_acc);
        }
        h = std::move(next_h);
    }
    res.final_h = std::move(h);
    return res;
}

void test_swa_cone_20layer_exactness_proof() {
    constexpr int32_t L = 4096;
    constexpr int32_t F = 3584; // 14 * 256
    auto cold = run_20layer_swa_csa2_sim(L, 0, F, false, nullptr);

    // Positive proof: N = 3072 (min_replay_tokens(128, 20, 256)), s = F - 3072 = 512
    {
        constexpr int32_t N = 3072;
        constexpr int32_t s = F - N;
        auto rep = run_20layer_swa_csa2_sim(L, s, F, true, &cold.csa2_kv);

        // 1. Every row r >= F MUST match cold prefill BIT-FOR-BIT!
        for (int32_t r = F; r < L; ++r) {
            CHECK_TRUE(rep.final_h[static_cast<size_t>(r)] == cold.final_h[static_cast<size_t>(r)],
                       "N=3072 SWA-Cone replay MUST be bit-exact vs cold prefill for all r >= F");
        }
        // 2. Every tree-adopted SWA row r >= F - 512 (page_floor(F - 1 - 256)) MUST match BIT-FOR-BIT
        //    at ALL 20 early layers l = 0..19!
        for (int32_t l = 0; l < 20; ++l) {
            const int32_t exact_from = exact_swa_row_start_for_layer(s, l, 128);
            CHECK_TRUE(F - 512 >= exact_from, "F - 512 must be >= exact_swa_row_start for all l=0..19");
            for (int32_t r = F - 512; r < L; ++r) {
                CHECK_TRUE(rep.swa_kv[static_cast<size_t>(l)][static_cast<size_t>(r)] ==
                           cold.swa_kv[static_cast<size_t>(l)][static_cast<size_t>(r)],
                           "Adopted tree SWA rows r >= F-512 must be bit-exact across all 20 layers");
            }
        }
        // 3. Resident CSA2 KV on [0, F/2) untouched & post-F CSA2 KV on [F/2, L/2) bit-exact!
        for (int src = 0; src < 3; ++src) {
            for (int32_t idx = 0; idx < L / 2; ++idx) {
                CHECK_TRUE(rep.csa2_kv[static_cast<size_t>(src)][static_cast<size_t>(idx)] ==
                           cold.csa2_kv[static_cast<size_t>(src)][static_cast<size_t>(idx)],
                           "CSA2 compressed KV must be bit-exact everywhere");
            }
        }
    }

    // Negative control: N = 2048 < 2540 MUST FAIL at r = F (proves cone dependency is genuinely tested!)
    {
        constexpr int32_t N_bad = 2048;
        constexpr int32_t s_bad = F - N_bad;
        auto bad = run_20layer_swa_csa2_sim(L, s_bad, F, true, &cold.csa2_kv);
        CHECK_TRUE(bad.final_h[static_cast<size_t>(F)] != cold.final_h[static_cast<size_t>(F)],
                   "Negative control: N=2048 < 127*20 MUST diverge from cold prefill at r = F!");
    }
}

// ============================================================================
// 3. SWA Prompt-Tail Keep (1024) Tests
// ============================================================================
void test_swa_prompt_tail_keep() {
    SwaPromptTailConfig cfg;
    CHECK_TRUE(cfg.keep_tokens == 1024 && cfg.hold_tokens == 8192 && cfg.enabled(),
               "default prompt-tail keep=1024, hold=8192");

    // Rule 1: prompt-end insert on 6200-token prompt (page=256 -> end=6144 -> floor=5120)
    auto d1 = compute_prompt_tail_floor(
        /*prompt_len=*/6200, /*seqlen=*/6200, /*cache_protected_len=*/0,
        /*page_size=*/256, SwaInsertPhase::kPromptEnd, cfg);
    CHECK_TRUE(d1.retain_floor.has_value() && *d1.retain_floor == 5120,
               "prompt-end floor must be page_floor(6200) - 1024 = 5120");

    // Rule 3a: chunked insert MUST NEVER apply prompt-tail floor (protects SWA-Cone!)
    auto d_chunk = compute_prompt_tail_floor(
        6200, 6200, 0, 256, SwaInsertPhase::kChunked, cfg);
    CHECK_TRUE(!d_chunk.retain_floor.has_value(), "chunked phase must never lower retain floor");

    // Rule 3b: once tree owns prompt end (cache_protected_len >= 6144), decode frees are stock!
    auto d_owned = compute_prompt_tail_floor(
        6200, 6250, /*cache_protected_len=*/6144, 256, SwaInsertPhase::kDecode, cfg);
    CHECK_TRUE(!d_owned.retain_floor.has_value(), "tree-owned prompt end must keep stock decode frees");

    // Rule 2: request-owned prompt end in decode holds up to keep + hold = 9216 tokens past floor, then releases!
    auto d_hold_ok = compute_prompt_tail_floor(
        6200, /*seqlen=*/5120 + 9216, /*cache_protected_len=*/0, 256, SwaInsertPhase::kDecode, cfg);
    CHECK_TRUE(d_hold_ok.retain_floor.has_value() && *d_hold_ok.retain_floor == 5120 && !d_hold_ok.released_by_hold_bound,
               "decode hold active at exact boundary keep + hold");

    auto d_hold_rel = compute_prompt_tail_floor(
        6200, /*seqlen=*/5120 + 9217, /*cache_protected_len=*/0, 256, SwaInsertPhase::kDecode, cfg);
    CHECK_TRUE(!d_hold_rel.retain_floor.has_value() && d_hold_rel.released_by_hold_bound,
               "decode hold must release past keep + hold to protect SWA pool");

    // Combining with a base retain floor takes min
    auto comb = combine_retain_floors(std::optional<int32_t>{4096}, d1.retain_floor);
    CHECK_TRUE(comb.has_value() && *comb == 4096, "combine_retain_floors takes min");
}

// ============================================================================
// 4. Prefill Bypass (8192) Solo Short Pass + Decode Yield Tests
// ============================================================================
void test_prefill_bypass_and_decode_yield() {
    PrefillBypassConfig bcfg;
    CHECK_TRUE(bcfg.fresh_token_limit == 8192 && bcfg.solo_short_pass && bcfg.enabled(),
               "default bypass limit = 8192 with solo_short_pass");

    std::vector<WaitingPrefillCandidate> q = {
        {/*req_id=*/101, /*total=*/20000, /*prefix=*/0,     true},  // 20000 fresh -> skip
        {/*req_id=*/102, /*total=*/9000,  /*prefix=*/0,     true},  // 9000 > 8192 -> skip
        {/*req_id=*/103, /*total=*/4096,  /*prefix=*/0,     false}, // doesn't fit without chunking -> skip
        {/*req_id=*/104, /*total=*/10000, /*prefix=*/9500,  true},  // 500 fresh <= 8192 -> ADMIT SOLO!
        {/*req_id=*/105, /*total=*/8192,  /*prefix=*/0,     true},  // exact 8192 boundary -> next solo
    };

    // Pass 1: long prompt active, not parked -> admits req 104 solo & parks long prompt
    auto r1 = plan_bypass_step(/*has_long=*/true, /*parked=*/false, q, bcfg);
    CHECK_TRUE(r1.ran_solo_short_pass && r1.long_now_parked &&
               r1.admitted_short_id == 104 && r1.admitted_short_rows == 500,
               "Pass 1 must admit 500-fresh req 104 solo and park long prompt");

    // Pass 2: long prompt WAS parked -> MUST resume long prompt alone (zero admission -> 0-ULP chunks!)
    auto r2 = plan_bypass_step(/*has_long=*/true, /*parked=*/r1.long_now_parked, q, bcfg);
    CHECK_TRUE(r2.ran_resumed_long && !r2.ran_solo_short_pass && !r2.long_now_parked &&
               r2.admitted_short_id == 0,
               "Pass 2 must strictly resume parked long prompt alone");

    // Pass 3 (after removing req 104): admits exact 8192-fresh req 105 solo!
    q.erase(q.begin() + 3);
    auto r3 = plan_bypass_step(/*has_long=*/true, /*parked=*/r2.long_now_parked, q, bcfg);
    CHECK_TRUE(r3.ran_solo_short_pass && r3.admitted_short_id == 105 && r3.admitted_short_rows == 8192,
               "Pass 3 must admit exact 8192-token prompt solo");

    // Decode Yield: exact integer microseconds & rank-invariant clamping
    DecodeYieldConfig ycfg;
    ycfg.share_pct = 40;
    ycfg.min_interval = 2;
    ycfg.max_steps = 128;

    CHECK_TRUE(DecodeYieldConfig::chunk_us(8192, 0) == 1354500, "chunk_us(8192, 0) exact");
    CHECK_TRUE(DecodeYieldConfig::step_us(4) == 26300 + 4 * 15200, "step_us(4) exact");

    DecodeYieldState yst;
    // Final chunk must NOT arm yield
    yst.arm_after_nonfinal_chunk(ycfg, 8192, 131072, /*running_bs=*/4, /*is_final=*/true);
    CHECK_TRUE(yst.yields_armed == 0 && yst.budget_left_us == 0, "final chunk must not arm yield");

    // Non-final 8K chunk at 131K prefix beside 4 running decoders
    yst.arm_after_nonfinal_chunk(ycfg, 8192, 131072, /*running_bs=*/4, /*is_final=*/false);
    CHECK_TRUE(yst.yields_armed == 1 && yst.budget_left_us > 0, "non-final chunk arms positive yield budget");

    int deferred = 0;
    while (yst.should_defer_prefill(/*has_long=*/true, /*running_bs=*/4)) {
        ++deferred;
    }
    // chunk_us(8192, 131072) = 1354500 + 63832 = 1418332 us
    // want = ceil(40 * 1418332 / 60) = 945555 us; step_us(4) = 87100 us -> ceil(945555/87100) = 11 steps!
    CHECK_TRUE(deferred == 11, "40% yield at 131K prefix & bs=4 must yield exactly 11 decode steps");

    // Early cancel when decode streams drain to 0
    yst.arm_after_nonfinal_chunk(ycfg, 8192, 131072, /*running_bs=*/2, /*is_final=*/false);
    CHECK_TRUE(!yst.should_defer_prefill(/*has_long=*/true, /*running_bs=*/0),
               "yield must cancel immediately when no decode stream remains");
    CHECK_TRUE(yst.early_cancels == 1 && yst.budget_left_us == 0, "early_cancels incremented");
}

// ============================================================================
// 5. Pure-Host Verification of `ds41_prefill_superbatch.cuh` Helpers
// ============================================================================
void test_superbatch_host_helpers() {
    using namespace ds41::prefill_sb;

    // GB10-calibrated ROW_SPLIT policy checks
    CHECK_TRUE(select_row_split_size(8192, 5120, 4096, 8192, 5120, 1152, true, RowSplitPolicy::kGb10CublasLtAuto) == 4096,
               "shared_w1w3@8192 must split at 4096");
    CHECK_TRUE(select_row_split_size(8192, 1280, 4096, 8192, 5120, 4096, true, RowSplitPolicy::kGb10CublasLtAuto) == 4096,
               "idx_wq_b@8192 must split at 4096");
    CHECK_TRUE(select_row_split_size(8192, 576, 4096, 8192, 5120, 5120, false, RowSplitPolicy::kGb10CublasLtAuto) == 4096,
               "shared_w2@8192 FP32-out must split at 4096");
    CHECK_TRUE(select_row_split_size(8192, 5120, 4096, 8192, 5120, 1792, true, RowSplitPolicy::kGb10CublasLtAuto) == 8192,
               "wq_a+wkv@8192 stays unsplit on cuBLASLt (182 TF)");
    CHECK_TRUE(select_row_split_size(8192, 5120, 4096, 8192, 5120, 1792, true, RowSplitPolicy::kForceMinK) == 4096,
               "kForceMinK splits wq_a+wkv@8192 at 4096");
    // CUDA 13.5 libcublasLt 13.11.0.59+ (131100) calibrated ROW_SPLIT policy checks
    CHECK_TRUE(select_row_split_size(16384, 1280, 4096, 8192, 5120, 4096, true, RowSplitPolicy::kGb10CublasLtAuto, 131100u) == 16384,
               "13.11.0.59: idx_wq_b@16384 stays unsplit (161 TF)");
    CHECK_TRUE(select_row_split_size(16384, 576, 4096, 8192, 5120, 5120, false, RowSplitPolicy::kGb10CublasLtAuto, 131100u) == 16384,
               "13.11.0.59: shared_w2@16384 FP32-out stays unsplit");
    CHECK_TRUE(select_row_split_size(16384, 5120, 4096, 8192, 5120, 1152, true, RowSplitPolicy::kGb10CublasLtAuto, 131100u) == 16384,
               "13.11.0.59: shared_w1w3@16384 stays unsplit (166 TF)");
    CHECK_TRUE(select_row_split_size(8192, 5120, 4096, 8192, 5120, 1152, true, RowSplitPolicy::kGb10CublasLtAuto, 131100u) == 4096,
               "13.11.0.59: shared_w1w3@8192 splits at 4096 (162 TF vs 130 TF)");
    CHECK_TRUE(select_row_split_size(8192, 5120, 4096, 8192, 5120, 1792, true, RowSplitPolicy::kGb10CublasLtAuto, 131100u) == 4096,
               "13.11.0.59: wq_a+wkv@8192 splits at 4096");
    CHECK_TRUE(select_row_split_size(16384, 5120, 4096, 8192, 5120, 1792, true, RowSplitPolicy::kGb10CublasLtAuto, 131100u) == 16384,
               "13.11.0.59: wq_a+wkv@16384 stays unsplit (181 TF)");
    CHECK_TRUE(select_row_split_size(8192, 1280, 4096, 8192, 5120, 4096, true, RowSplitPolicy::kGb10CublasLtAuto, 130101u) == 4096,
               "13.1.1.3 (130101): idx_wq_b@8192 preserves CUDA 13.0 split");

    // 128x4 swizzled SFA byte offset check
    // K=5120 -> k_blks=160 -> k_tiles=40 -> 4096 rows = 32 tiles * 40 * 512 = 655,360 B
    CHECK_TRUE(swizzled_sfa_byte_offset(4096, 5120) == 655360u, "swizzled SFA offset at r0=4096, K=5120");

    // SuperbatchPlan16K exact coverage + RAM floor guard
    auto p131 = SuperbatchPlan16K::build(131072, 0, /*worst_free_mib=*/16384);
    CHECK_TRUE(p131.used_16k_superbatch && p131.chunks.size() == 8u && p131.moe_weight_gb_saved > 300.0,
               "131K prompt with 16 GiB free uses 8 x 16K chunks and saves >300 GB cold MoE reads/rank");

    // Cyclic-4 CED invariants on M = 3769, 4096, 8192 for every arbitrary trim_off
    for (int M : {3769, 4096, 8192}) {
        std::array<CedCyclic4View, 4> views{};
        for (int r = 0; r < 4; ++r) {
            views[static_cast<size_t>(r)] = {r, M, 0};
        }
        for (int trim_off : {0, 1, 3, 127, 1228, 2541, 3000, M - 1, M}) {
            if (trim_off > M) continue;
            int sum = 0, mn = M, mx = 0;
            for (int r = 0; r < 4; ++r) {
                views[static_cast<size_t>(r)].advance_trim(trim_off);
                const int cnt = views[static_cast<size_t>(r)].local_rows();
                sum += cnt;
                mn = std::min(mn, cnt);
                mx = std::max(mx, cnt);
                // Bijection check: every local row maps back to a unique global row in [trim_off, M)
                for (int s = 0; s < cnt; ++s) {
                    const int ls = views[static_cast<size_t>(r)].l_start() + s;
                    const int gm = ced_cyclic4_global_row(r, ls);
                    CHECK_TRUE(gm >= trim_off && gm < M, "global row in active range");
                    CHECK_TRUE(ced_cyclic4_owner(gm) == r, "owner bijection");
                    CHECK_TRUE(ced_cyclic4_active_slot(gm, trim_off) == s, "active slot bijection");
                }
            }
            CHECK_TRUE(sum == M - trim_off, "sum of rank counts equals M - trim_off");
            CHECK_TRUE(mx - mn <= 1, "Cyclic-4 load imbalance <= 1 row for ALL trim offsets");
        }
    }
}

} // namespace

int main() {
    test_swa_cone_length_and_plan();
    std::printf("[PASS] 1. SWA-Cone Replay length rule (3072), planning, admission guard & metadata\n");
    test_swa_cone_20layer_exactness_proof();
    std::printf("[PASS] 2. 20-layer SWA-128 + CSA2 causal-cone bit-exact proof (N=3072 PASS, N=2048 neg-ctrl)\n");
    test_swa_prompt_tail_keep();
    std::printf("[PASS] 3. SWA Prompt-Tail Keep (1024) prompt-end, bounded decode hold, chunked guard\n");
    test_prefill_bypass_and_decode_yield();
    std::printf("[PASS] 4. Prefill Bypass (8192) solo short pass alternation + integer Decode Yield\n");
    test_superbatch_host_helpers();
    std::printf("[PASS] 5. SuperbatchPlan16K, ROW_SPLIT policy & CedCyclic4View host invariants\n");
    std::printf("ALL SWA-CONE & SUPERBATCH HOST TESTS PASSED!\n");
    return 0;
}
