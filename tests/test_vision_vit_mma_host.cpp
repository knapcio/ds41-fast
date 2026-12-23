// tests/test_vision_vit_mma_host.cpp: DS41_VISION_VIT_MMA without a GPU. The switch, the launch grid of a query
// range, slices of whole query tiles, and the startup agreement at three and four ranks. The kernel itself is
// checked by `make bench-vision-vit-mma-gpu`.
#include "ds41_fast.h"
#include "ds41_startup_agree.hpp"
#include "ds41_vision_dp.hpp"
#include "ds41_vision_inject.hpp"
#include "ds41_vision_tp.hpp"
#include "ds41_vision_vit_mma.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace vm = ds41::vision_vit_mma;

static void test_env() {
    for (const char* off : {"0", "true", "on", "2", "11", " 1", "1 ", "-1"}) assert(!vm::enabled_from_str(off));
    assert(vm::enabled_from_str(nullptr) && vm::enabled_from_str("") && vm::enabled_from_str("1"));
    ::unsetenv("DS41_VISION_VIT_MMA");
    assert(vm::env_enabled()); // default ON
    ::setenv("DS41_VISION_VIT_MMA", "0", 1);
    assert(!vm::env_enabled());
    ::setenv("DS41_VISION_VIT_MMA", "1", 1);
    assert(vm::env_enabled());
    ::unsetenv("DS41_VISION_VIT_MMA");
    std::printf("[PASS] test_env (default ON; \"0\" or malformed disables)\n");
}

// Marks the rows a launch writes, by the rule of the kernel: block x, warp w, row r -> begin + 128x + 32w + r < end.
static void mark(std::vector<uint8_t>& seen, vm::QueryRange q, const vm::Tiling& t) {
    for (uint32_t x = 0u; x < t.query_blocks; ++x) {
        const uint32_t q0 = q.begin + x * vm::kQueryTile;
        assert(q0 < q.end); // no block without a row
        for (uint32_t r = 0u; r < vm::kQueryTile; ++r) {
            if (q0 + r >= q.end) continue;
            assert(q0 + r < seen.size());
            ++seen[q0 + r];
        }
    }
}

static void test_tiling() {
    using ds41::vision::kVisionMaxPatches;
    for (const uint32_t L : {1u, 2u, 63u, 64u, 65u, 127u, 128u, 129u, 255u, 256u, 257u, 1521u, 2916u, 8649u, 9189u, kVisionMaxPatches}) {
        for (const uint32_t b : {0u, 1u, 5u, 127u, 128u, 1000u, L - 1u}) {
            for (const uint32_t n : {1u, 2u, 127u, 128u, 129u, 640u, L}) {
                if (b >= L) continue;
                const vm::QueryRange q{b, std::min(L, b + n)};
                for (const uint32_t heads : {4u, 16u}) {
                    vm::Tiling t;
                    assert(vm::make_tiling(L, heads, q, t));
                    assert(t.heads == heads && t.query_blocks >= 1u && t.query_blocks <= 65535u);
                    std::vector<uint8_t> seen(L, 0u);
                    mark(seen, q, t);
                    for (uint32_t r = 0u; r < L; ++r) assert(seen[r] == (r >= q.begin && r < q.end ? 1u : 0u));
                }
            }
        }
    }
    // Refused ranges leave the grid alone.
    vm::Tiling t{77u, 78u};
    struct Bad { uint32_t L, heads; vm::QueryRange q; };
    for (const Bad& x : {Bad{0u, 16u, {0u, 0u}}, Bad{64u, 0u, {0u, 64u}}, Bad{64u, 16u, {8u, 8u}}, Bad{64u, 16u, {9u, 8u}},
                         Bad{64u, 16u, {0u, 65u}}, Bad{64u, 16u, {64u, 64u}}, Bad{64u, 16u, {64u, 65u}}, Bad{64u, 16u, {0u, UINT32_MAX}}}) {
        assert(!vm::make_tiling(x.L, x.heads, x.q, t));
        assert(t.query_blocks == 77u && t.heads == 78u);
    }
    assert(vm::make_tiling(UINT32_MAX, 1u, {0u, UINT32_MAX}, t) && t.query_blocks == (1u << 25)); // no overflow
    std::printf("[PASS] test_tiling (every row of a range once and no other; 8 bad ranges refused)\n");
}

static void test_slices() {
    for (uint32_t L = 1u; L <= 9189u; L += L < 700u ? 1u : 499u) {
        vm::Tiling whole;
        assert(vm::make_tiling(L, 16u, {0u, L}, whole));
        for (const uint32_t per : {0u, 1u, 127u, 128u, 129u, 1000u, 1024u, L, UINT32_MAX}) {
            const vm::SlicePlan plan(L, per);
            assert(plan.rows % vm::kQueryTile == 0u && plan.rows >= vm::kQueryTile);
            if (per <= L) assert(plan.rows >= per && plan.rows < std::max(per, 1u) + vm::kQueryTile);
            uint32_t next = 0u, blocks = 0u;
            for (uint32_t i = 0u; i < plan.count(); ++i) {
                const vm::QueryRange q = plan.slice(i);
                vm::Tiling t;
                assert(q.begin == next && vm::make_tiling(L, 16u, q, t));
                assert(q.rows() == plan.rows || i + 1u == plan.count());
                next = q.end;
                blocks += t.query_blocks;
            }
            assert(next == L && blocks == whole.query_blocks); // slicing costs no extra thread block
            vm::Tiling t;
            assert(plan.slice(plan.count()).rows() == 0u && !vm::make_tiling(L, 16u, plan.slice(plan.count()), t));
        }
    }
    static_assert(vm::SlicePlan(8649u, 1000u).rows == 1024u && vm::SlicePlan(8649u, 1000u).count() == 9u);
    static_assert(vm::SlicePlan(8649u, 1000u).slice(8u).begin == 8192u && vm::SlicePlan(8649u, 1000u).slice(8u).end == 8649u);
    std::printf("[PASS] test_slices (slices cover the image once, in order, with the blocks of one launch)\n");
}

static void test_startup_agreement() {
    constexpr uint64_t base = 0x123456789ABCDEF0ULL;
    assert(vm::fold_startup_agreement(base, false) == base); // off: the digest of earlier builds
    const uint64_t on = vm::fold_startup_agreement(base, true);
    assert(on != base);
    for (uint32_t world = 3u; world <= 4u; ++world) {
        // Together with DP, and with TP on four ranks: every combination has its own digest.
        const uint64_t dp = ds41::vision_dp::fold_startup_agreement(base, true, world);
        const uint64_t tp = ds41::vision_tp::fold_vision_tp_startup_agreement(base, true, 4u, false);
        const std::vector<uint64_t> all = {base, on, dp, tp, vm::fold_startup_agreement(dp, true), vm::fold_startup_agreement(tp, true)};
        for (size_t i = 0u; i < all.size(); ++i) for (size_t j = 0u; j < i; ++j) assert(all[i] != all[j]);

        ds41::StartupAgreement a{};
        a.abi_version = DS41_ABI_VERSION;
        a.world_size = world;
        a.max_slots = 64u;
        a.max_graph_m = 96u;
        a.max_model_len = a.kv_pool_tokens = 1048576u;
        a.flags = ds41::STARTUP_FLAG_EMBED_REPLICATED;
        a.engram_meta_digest = 0x5566778899AABBCCULL;
        a.pack_digest_u64 = 0x1122334455667788ULL;
        a.engram_digest_u64 = 0x9988776655443322ULL;
        a.binary_digest_u64 = on;
        std::vector<ds41::StartupAgreement> cluster(world, a);
        std::string err;
        assert(ds41::verify_cluster_agreement(cluster.data(), static_cast<int>(world), &err));
        for (uint32_t r = 0u; r < world; ++r) { // the switch must be the same on every rank
            cluster[r].binary_digest_u64 = base;
            assert(!ds41::verify_cluster_agreement(cluster.data(), static_cast<int>(world), &err));
            cluster[r].binary_digest_u64 = on;
        }
    }
    std::printf("[PASS] test_startup_agreement (off unchanged; one differing rank rejected at 3 and 4 ranks)\n");
}

int main() {
    test_env();
    test_tiling();
    test_slices();
    test_startup_agreement();
    std::printf("ALL DS41_VISION_VIT_MMA host tests PASSED!\n");
    return 0;
}
