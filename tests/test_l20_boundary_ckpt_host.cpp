// tests/test_l20_boundary_ckpt_host.cpp — Host + ASan unit tests for L20 boundary checkpoint
// geometry, fail-closed provenance planner, and bounded LRU pool.

#include "ds41_l20_boundary_ckpt.hpp"

#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

namespace {

int g_fails = 0;

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
            ++g_fails;                                                           \
        }                                                                        \
    } while (0)

void test_tail_slice_partition(int32_t M, int32_t Ma, int32_t Mb) {
    using ds41::l20_boundary::L20TailSlice;
    using ds41::l20_boundary::kTailRows;
    std::vector<int> seen(static_cast<size_t>(M), 0);
    int32_t total_rows = 0;
    size_t total_h4 = 0u;
    for (int r = 0; r < 4; ++r) {
        const auto s = L20TailSlice::compute(M, Ma, Mb, r, 4, kTailRows);
        CHECK(s.ok, "slice ok");
        CHECK(s.tail_start == M - kTailRows, "tail_start");
        for (int32_t g = s.a_g0; g < s.a_g0 + s.a_cnt; ++g) {
            CHECK(g >= s.tail_start && g < Ma, "a range bounds");
            seen[static_cast<size_t>(g)] += 1;
        }
        for (int32_t g = s.b_g0; g < s.b_g0 + s.b_cnt; ++g) {
            CHECK(g >= s.tail_start && g >= Ma && g < M, "b range bounds");
            seen[static_cast<size_t>(g)] += 1;
        }
        total_rows += s.total_rows();
        total_h4 += s.h4_bytes();
    }
    CHECK(total_rows == kTailRows, "disjoint sum equals kTailRows");
    CHECK(total_h4 == static_cast<size_t>(kTailRows) * ds41::l20_boundary::kH4RowBytes, "total h4 bytes");
    for (int32_t g = 0; g < M; ++g) {
        const int want = (g >= M - kTailRows) ? 1 : 0;
        CHECK(seen[static_cast<size_t>(g)] == want, "exact coverage without gaps or overlap");
    }
}

void test_slices() {
    // Production Mode 4 16K and 8K splits
    test_tail_slice_partition(16384, 9344, 7040);
    test_tail_slice_partition(8192, 4672, 3520);
    // Odd splits
    test_tail_slice_partition(8193, 4608, 3585);
    test_tail_slice_partition(4096, 2048, 2048); // tail_start=1555 < Ma=2048 -> spans BOTH A and B!
    test_tail_slice_partition(2541, 1271, 1270); // exact minimum chunk

    // Verify exact C=16384 Mode 4 rank counts (Ranks 0/1 = 0 rows, Rank 2 = 781, Rank 3 = 1760)
    const auto s0 = ds41::l20_boundary::L20TailSlice::compute(16384, 9344, 7040, 0, 4);
    const auto s1 = ds41::l20_boundary::L20TailSlice::compute(16384, 9344, 7040, 1, 4);
    const auto s2 = ds41::l20_boundary::L20TailSlice::compute(16384, 9344, 7040, 2, 4);
    const auto s3 = ds41::l20_boundary::L20TailSlice::compute(16384, 9344, 7040, 3, 4);
    CHECK(s0.total_rows() == 0 && s1.total_rows() == 0, "C=16384 R0/R1 have 0 tail rows");
    CHECK(s2.a_cnt == 0 && s2.b_g0 == 13843 && s2.b_cnt == 781, "C=16384 R2 exact tail slice");
    CHECK(s3.a_cnt == 0 && s3.b_g0 == 14624 && s3.b_cnt == 1760, "C=16384 R3 exact tail slice");

    // Invalid inputs rejected
    CHECK(!ds41::l20_boundary::L20TailSlice::compute(2540, 1270, 1270, 0, 4).ok, "M < 2541 rejected");
    CHECK(!ds41::l20_boundary::L20TailSlice::compute(16384, 9000, 7000, 0, 4).ok, "Ma+Mb != M rejected");
    CHECK(!ds41::l20_boundary::L20TailSlice::compute(16384, 9344, 7040, 4, 4).ok, "rank >= W rejected");
    std::printf("[PASS] test_slices (16K, 8K, odd, A+B overlap, exact byte accounting)\n");
}

void test_planner_fail_closed() {
    using namespace ds41::l20_boundary;
    L20BoundaryProvenance snap{};
    snap.p_ckpt            = 16384;
    snap.chunk_M           = 16384;
    snap.Ma                = 9344;
    snap.Mb                = 7040;
    snap.pp_mode           = 4;
    snap.rank              = 0;
    snap.world_size        = 4;
    snap.prefix_hash       = 0xABCDEF0123456789ULL;
    snap.ced_exact_trim    = true;
    snap.p21b_mhc_on       = true;
    snap.p21b_pipe_on      = true;
    snap.glp_l20_folded    = true;
    snap.prompt_has_vision = false;
    snap.glp_namespace_id  = 0x12345678ULL;
    for (int src = 0; src < ds41::kNumKvSources; ++src) {
        snap.comp_len[static_cast<size_t>(src)] = snap.p_ckpt / ds41::kKvCompressRatios[src];
    }
    snap.valid = true;

    L20ResumeQuery q{};
    q.prompt_len        = 16384 + 200;
    q.lcp               = 16384;
    q.chunk_M           = 16384;
    q.Ma                = 9344;
    q.Mb                = 7040;
    q.pp_mode           = 4;
    q.prefix_hash       = 0xABCDEF0123456789ULL;
    q.ced_exact_trim    = true;
    q.p21b_mhc_on       = true;
    q.p21b_pipe_on      = true;
    q.glp_l20_folded    = true;
    q.prompt_has_vision = false;
    q.glp_namespace_id  = 0x12345678ULL;

    // Admitted cases across N=1..4095
    {
        const auto p = plan_l20_boundary_resume(snap, q);
        CHECK(p.allowed() && p.new_tokens == 200 && p.surv_l20_rows == 2341 && !p.skip_chunk_k_decoder, "N=200");
    }
    {
        auto q1 = q; q1.prompt_len = 16384 + 1;
        const auto p = plan_l20_boundary_resume(snap, q1);
        CHECK(p.allowed() && p.new_tokens == 1 && p.surv_l20_rows == 2540 && !p.skip_chunk_k_decoder, "N=1");
    }
    {
        auto q2540 = q; q2540.prompt_len = 16384 + 2540;
        const auto p = plan_l20_boundary_resume(snap, q2540);
        CHECK(p.allowed() && p.surv_l20_rows == 1 && !p.skip_chunk_k_decoder, "N=2540");
    }
    {
        auto q2541 = q; q2541.prompt_len = 16384 + 2541;
        const auto p = plan_l20_boundary_resume(snap, q2541);
        CHECK(p.allowed() && p.surv_l20_rows == 0 && p.skip_chunk_k_decoder, "N=2541 skips chunk k decoder");
    }
    {
        auto q4095 = q; q4095.prompt_len = 16384 + 4095;
        const auto p = plan_l20_boundary_resume(snap, q4095);
        CHECK(p.allowed() && p.surv_l20_rows == 0 && p.skip_chunk_k_decoder, "N=4095 skips chunk k decoder");
    }

    // Every fail-closed rejection path
    {
        auto s = snap; s.valid = false;
        CHECK(plan_l20_boundary_resume(s, q).verdict == L20GateVerdict::kInvalidSnapshot, "invalid snap");
    }
    {
        auto s = snap; s.prefix_hash = 0ULL;
        CHECK(plan_l20_boundary_resume(s, q).verdict == L20GateVerdict::kInvalidSnapshot, "zero snap hash");
    }
    {
        auto s = snap; s.ced_exact_trim = false;
        CHECK(plan_l20_boundary_resume(s, q).verdict == L20GateVerdict::kExactCedRequired, "snap exact ced");
    }
    {
        auto qc = q; qc.ced_exact_trim = false;
        CHECK(plan_l20_boundary_resume(snap, qc).verdict == L20GateVerdict::kExactCedRequired, "query exact ced");
    }
    {
        auto qv = q; qv.prompt_has_vision = true;
        CHECK(plan_l20_boundary_resume(snap, qv).verdict == L20GateVerdict::kVisionDisallowed, "vision query");
    }
    {
        auto qh = q; qh.prefix_hash = 0x1111ULL;
        CHECK(plan_l20_boundary_resume(snap, qh).verdict == L20GateVerdict::kPrefixHashMismatch, "prefix hash mismatch");
    }
    {
        auto ql = q; ql.lcp = 16383;
        CHECK(plan_l20_boundary_resume(snap, ql).verdict == L20GateVerdict::kPrefixTooShort, "lcp < p_ckpt");
    }
    {
        auto qe = q; qe.prompt_len = 16384;
        CHECK(plan_l20_boundary_resume(snap, qe).verdict == L20GateVerdict::kNotExtension, "exact length");
    }
    {
        auto qc = q; qc.chunk_M = 8192;
        CHECK(plan_l20_boundary_resume(snap, qc).verdict == L20GateVerdict::kUnalignedBoundary, "chunk mismatch");
    }
    {
        auto qm = q; qm.Ma = 8192; qm.Mb = 8192;
        CHECK(plan_l20_boundary_resume(snap, qm).verdict == L20GateVerdict::kLayoutMismatch, "Ma/Mb mismatch");
    }
    {
        auto qp = q; qp.p21b_mhc_on = false;
        CHECK(plan_l20_boundary_resume(snap, qp).verdict == L20GateVerdict::kDispatchMismatch, "p21b mismatch");
    }
    {
        auto qpi = q; qpi.p21b_pipe_on = false;
        CHECK(plan_l20_boundary_resume(snap, qpi).verdict == L20GateVerdict::kDispatchMismatch, "pipe mismatch");
    }
    {
        auto qg = q; qg.glp_l20_folded = false;
        CHECK(plan_l20_boundary_resume(snap, qg).verdict == L20GateVerdict::kGlpMismatch, "glp fold mismatch");
    }
    {
        auto qn = q; qn.glp_namespace_id = 0xDEADBEEFULL;
        CHECK(plan_l20_boundary_resume(snap, qn).verdict == L20GateVerdict::kGlpMismatch, "glp ns mismatch");
    }
    {
        auto s = snap; s.comp_len[3] = 16383;
        CHECK(plan_l20_boundary_resume(s, q).verdict == L20GateVerdict::kInvalidSnapshot, "comp_len mismatch");
    }
    std::printf("[PASS] test_planner_fail_closed (all 15 rejection verdicts + N=1..4095 transitions)\n");
}

void test_lru_pool() {
    using Pool = ds41::l20_boundary::L20BoundaryPool<int>;
    static_assert(!std::is_copy_constructible<Pool>::value, "L20BoundaryPool must be non-copyable");
    static_assert(!std::is_copy_assignable<Pool>::value, "L20BoundaryPool must be non-copyable");
    Pool pool(3, 100);
    CHECK(pool.put({1, 16384}, 10, 40), "put 1");
    CHECK(pool.put({2, 16384}, 20, 40), "put 2");
    CHECK(pool.size() == 2 && pool.total_bytes() == 80, "size/bytes after 2 puts");
    // Touch key 1 so key 2 becomes LRU victim
    const int* v1 = pool.find_touch({1, 16384});
    CHECK(v1 != nullptr && *v1 == 10, "find_touch key 1");
    // Put key 3 (40 bytes -> 80+40=120 > 100 -> evicts key 2)
    CHECK(pool.put({3, 16384}, 30, 40), "put 3 evicts 2");
    CHECK(pool.find_touch({2, 16384}) == nullptr, "key 2 evicted");
    CHECK(pool.find_touch({1, 16384}) != nullptr, "key 1 retained");
    CHECK(pool.total_bytes() == 80 && pool.evictions() == 1, "bytes & eviction count");
    // Oversized item rejected without disturbing pool
    CHECK(!pool.put({4, 16384}, 40, 101), "oversized rejected");
    CHECK(pool.size() == 2 && pool.total_bytes() == 80, "pool intact after reject");
    // Erase works
    CHECK(pool.erase({1, 16384}) && pool.size() == 1 && pool.total_bytes() == 40, "erase");
    std::printf("[PASS] test_lru_pool (LRU touch, byte cap, entry cap, reject, erase)\n");
}

void test_env_default_off() {
    unsetenv("DS41_L20_BOUNDARY_CKPT");
    CHECK(!ds41::l20_boundary::env_l20_boundary_ckpt_enabled(), "default opt-in OFF");
    std::printf("[PASS] test_env_default_off (DS41_L20_BOUNDARY_CKPT defaults to 0)\n");
}

} // namespace

int main() {
    test_slices();
    test_planner_fail_closed();
    test_lru_pool();
    test_env_default_off();
    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
        return 1;
    }
    std::printf("ALL L20 BOUNDARY CHECKPOINT HOST TESTS PASSED!\n");
    return 0;
}
