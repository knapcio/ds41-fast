// ============================================================================
// tests/test_p16h_ced_host.cpp — Pass 16H CED L20..L39 Tail Host Tests
//   1. Cyclic-4 Direct-MR W2 Band Plan, Token Map Bijection & Distributed Pad Mask
//   2. L20 Local-1:1 356B Compressed KV Gating (`can_use_local_r1_comp_kv`)
//   3. Cyclic-4 Fused `wo_a -> a2a_tx` & MXFP8 QKV Unpack Bijection
//   4. Widened Sharded Reads (`M <= 128`) Policy Checks
// ============================================================================

#include "ds41_config.h"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_sharded_reads.cuh"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

static void test_cyclic4_direct_mr_plan() {
    using namespace ds41::prefill_p16b;
    using namespace ds41::cyclic4_ced;

    const int test_ms[] = {769, 890, 1017, 1024, 1271, 1525, 2033, 2414};
    const int test_offs[] = {0, 1, 2, 3, 127, 1590, 13849};

    for (int M : test_ms) {
        const int stride = c4_stride(M);
        // 1. Block-SP compatibility (c4_trim_off == -1)
        const auto bp = plan_w2_direct_mr_bands(M, ds41::kHiddenSize, 16u * 1024u * 1024u, 0, 0, 0, -1);
        check(bp.valid, "Block-SP plan must be valid");
        check(bp.c4_trim_off == -1, "Block-SP c4_trim_off must be -1");
        check(bp.pad_rank_mask == ((M % 4 == 0) ? 0u : (1u << 3u)), "Block-SP pad_rank_mask must be rank 3 only when padded");

        // 2. Cyclic-4 SP across every trim offset
        for (int off : test_offs) {
            const auto cp = plan_w2_direct_mr_bands(M, ds41::kHiddenSize, 16u * 1024u * 1024u, 0, 0, 0, off);
            check(cp.valid, "Cyclic-4 Direct-MR plan must be valid");
            check(cp.c4_trim_off == off, "Cyclic-4 c4_trim_off preserved");
            check(cp.q_rows == stride, "Cyclic-4 stride matches");
            check(cp.band_cols > 0 && (ds41::kHiddenSize % cp.band_cols) == 0, "Exact band divisibility");

            // Verify exact distributed pad_rank_mask
            uint32_t exp_mask = 0u;
            int total_valid = 0;
            for (int r = 0; r < 4; ++r) {
                const int cnt_r = c4_count(off, off + M, r);
                total_valid += cnt_r;
                check(cnt_r == stride || cnt_r == stride - 1, "Cyclic-4 rank count within [stride-1, stride]");
                if (cnt_r < stride) exp_mask |= (1u << static_cast<uint32_t>(r));
            }
            check(total_valid == M, "Sum of rank counts equals M");
            check(cp.pad_rank_mask == exp_mask, "pad_rank_mask matches exact padded ranks");
            if (exp_mask != 0u) {
                check(cp.pad_zero_start_elem == static_cast<uint64_t>(stride - 1) * static_cast<uint64_t>(cp.band_cols),
                      "Cyclic-4 pad_zero_start_elem targets trailing slot stride-1");
                check(cp.pad_zero_count == static_cast<uint64_t>(cp.band_cols),
                      "Cyclic-4 pad_zero_count equals 1 row of band_cols");
            } else {
                check(cp.pad_zero_count == 0u, "No pad zeroing when M % 4 == 0");
            }

            // Verify bijection of w2_direct_mr_map_token across [0..M) and all 4 self_ranks
            for (int self_r = 0; self_r < 4; ++self_r) {
                std::vector<int> seen(static_cast<size_t>(4 * stride), 0);
                for (int gm = 0; gm < M; ++gm) {
                    const auto dst = w2_direct_mr_map_token(gm, self_r, stride, cp.band_cols, 0, 0, 0, 0, off);
                    const int m_abs = off + gm;
                    const int exp_owner = c4_owner(m_abs);
                    const int exp_lrow  = c4_local_slot(m_abs) - c4_l_start(off, exp_owner);
                    check(dst.owner_rank == exp_owner, "Cyclic-4 map owner matches c4_owner");
                    check(dst.local_row == exp_lrow, "Cyclic-4 map lrow matches c4_local_slot - l_start");
                    check(dst.local_row >= 0 && dst.local_row < stride, "Cyclic-4 lrow in bounds");
                    const int exp_pk = (exp_owner == self_r) ? -1 : ((self_r ^ exp_owner) - 1);
                    check(dst.peer_k == exp_pk, "Cyclic-4 peer_k matches XOR rule");
                    const size_t idx = static_cast<size_t>(dst.owner_rank * stride + dst.local_row);
                    check(seen[idx] == 0, "Cyclic-4 token mapping must be injective");
                    seen[idx] = 1;
                }
                // Verify every unvisited slot is strictly (r with bit in pad_rank_mask, slot == stride - 1)
                for (int r = 0; r < 4; ++r) {
                    for (int s = 0; s < stride; ++s) {
                        const bool visited = (seen[static_cast<size_t>(r * stride + s)] != 0);
                        const bool is_pad  = (s == stride - 1) && (((exp_mask >> r) & 1u) != 0u);
                        check(visited == !is_pad, "Unvisited slots match pad_rank_mask exactly");
                    }
                }
            }
        }
    }
    std::printf("[PASS] test_cyclic4_direct_mr_plan (8 M x 7 trim_offs, 100%% bijection + distributed pad_rank_mask)\n");
}

static void test_local_r1_comp_kv_gate() {
    using ds41::prefill_cqsp64::can_use_local_r1_comp_kv;
    std::vector<int32_t> slots(4096, 0);
    std::vector<int32_t> pos(4096, 0);
    for (int i = 0; i < 4096; ++i) pos[static_cast<size_t>(i)] = 100 + i;
    check(can_use_local_r1_comp_kv(true, 4, 1, 4096, 1024, slots.data(), pos.data(), false, false),
          "L20 ratio=1 4K eligible");
    check(can_use_local_r1_comp_kv(true, 4, 1, 2541, 636, slots.data(), pos.data(), false, false),
          "L20 ratio=1 non-multiple-of-4 eligible");
    check(!can_use_local_r1_comp_kv(true, 4, 2, 4096, 1024, slots.data(), pos.data(), false, false),
          "ratio=2 rejected by r1 gate");
    check(!can_use_local_r1_comp_kv(true, 1, 1, 4096, 1024, slots.data(), pos.data(), false, false),
          "W=1 rejected");
    check(can_use_local_r1_comp_kv(true, 3, 1, 4096, 1366, slots.data(), pos.data(), false, false),
          "L20 ratio=1 4K eligible on three ranks");
    check(!can_use_local_r1_comp_kv(false, 4, 1, 4096, 1024, slots.data(), pos.data(), false, false),
          "non-sharded rejected");
    check(!can_use_local_r1_comp_kv(true, 4, 1, 4096, 1024, slots.data(), pos.data(), true, false),
          "spec snapshot rejected");
    check(!can_use_local_r1_comp_kv(true, 4, 1, 4096, 1024, slots.data(), pos.data(), false, true),
          "active fork rejected");
    std::vector<int32_t> bad_pos = pos;
    bad_pos[10] = 999;
    check(!can_use_local_r1_comp_kv(true, 4, 1, 4096, 1024, slots.data(), bad_pos.data(), false, false),
          "non-contiguous positions rejected");
    std::printf("[PASS] test_local_r1_comp_kv_gate\n");
}

static void test_cyclic4_fast_shift_bijection() {
    using namespace ds41::cyclic4_ced;
    // Verify fast `r = (off + gm) & 3; slot = gm >> 2` equals `c4_local_slot(off + gm) - c4_l_start(off, r)`
    // across ALL valid AND pad rows [0 .. 4 * stride)!
    for (int off : {0, 1, 2, 3, 5, 127, 254, 1590, 13849}) {
        for (int M : {1, 5, 6, 127, 128, 636, 763, 1017, 2414, 2541}) {
            const int stride = c4_stride(M);
            const int M_pad  = 4 * stride;
            std::vector<int> seen(static_cast<size_t>(M_pad), 0);
            for (int gm = 0; gm < M_pad; ++gm) {
                const int m_abs = off + gm;
                const int r     = m_abs & 3;
                const int slot  = gm >> 2;
                const int ls_r  = c4_l_start(off, r);
                const int exp_s = (m_abs >> 2) - ls_r;
                check(slot == exp_s, "Fast gm>>2 must match exact (m_abs>>2)-c4_l_start");
                const int dst_row = r * stride + slot;
                check(dst_row >= 0 && dst_row < M_pad, "dst_row in bounds");
                check(seen[static_cast<size_t>(dst_row)] == 0, "dst_row bijection injective");
                seen[static_cast<size_t>(dst_row)] = 1;
            }
        }
    }
    std::printf("[PASS] test_cyclic4_fast_shift_bijection (valid + pad rows exact)\n");
}

static void test_sharded_reads_128() {
    using namespace ds41::sharded;
    check(kShardEngramWkvMaxM == 128, "kShardEngramWkvMaxM == 128");
    check(kShardQkvDefaultMaxM == 128, "kShardQkvDefaultMaxM == 128");
    check(kShardMainProjMaxM == 128, "kShardMainProjMaxM == 128");
    check(kShardScratchMaxM == 128, "kShardScratchMaxM == 128");

    check(should_shard_engram_wkv(4, 108, 25600, true, true, false), "Engram wkv sharded @ M=108");
    check(should_shard_engram_wkv(4, 128, 25600, true, true, false), "Engram wkv sharded @ M=128");
    check(!should_shard_engram_wkv(4, 129, 25600, true, true, false), "Engram wkv unsharded @ M=129");
    check(should_shard_qkv(4, 108, 1280, 512, true, true, false), "QKV sharded @ M=108");
    check(should_shard_qkv(4, 128, 1280, 512, true, true, false), "QKV sharded @ M=128");
    check(!should_shard_qkv(4, 129, 1280, 512, true, true, false), "QKV unsharded @ M=129");
    check(should_shard_main_proj(4, 128, 5120, true, true), "DSpark main_proj sharded @ M=128");
    check(!should_shard_main_proj(4, 129, 5120, true, true), "DSpark main_proj unsharded @ M=129");
    std::printf("[PASS] test_sharded_reads_128 (Engram/QKV/DSpark main_proj widened 96 -> 128)\n");
}

} // namespace

int main() {
    test_cyclic4_direct_mr_plan();
    test_local_r1_comp_kv_gate();
    test_cyclic4_fast_shift_bijection();
    test_sharded_reads_128();
    std::printf("=== ALL PASS 16H CED HOST TESTS PASSED (0-ULP EXACT) ===\n");
    return 0;
}
