// Host unit tests for DS41_C1_MOE_PDL_REDASYNC (mid-K2 PDL + per-expert
// red.async.release.gpu C1 decode W1/W3 -> W2 overlap).

#include "ds41_c1_decode.hpp"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_startup_agree.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>

int main() {
    namespace lpt = ds41::decode_moe_lpt;

    // 1. Standard kill-switch parsing ("0"/"1" + boolean aliases; malformed fails safe).
    unsetenv("DS41_C1_MOE_PDL_REDASYNC");
    assert(lpt::c1_moe_pdl_redasync_enabled() == lpt::kDefaultC1MoePdlRedasync);
    assert(lpt::parse_c1_moe_pdl_redasync(nullptr, false) == false);
    assert(lpt::parse_c1_moe_pdl_redasync("", false) == false);
    assert(lpt::parse_c1_moe_pdl_redasync(nullptr, true) == true);
    assert(lpt::parse_c1_moe_pdl_redasync("", true) == true);
    assert(lpt::parse_c1_moe_pdl_redasync("0", true) == false);
    assert(lpt::parse_c1_moe_pdl_redasync("false", true) == false);
    assert(lpt::parse_c1_moe_pdl_redasync("off", true) == false);
    assert(lpt::parse_c1_moe_pdl_redasync("no", true) == false);
    assert(lpt::parse_c1_moe_pdl_redasync("2", true) == false);
    assert(lpt::parse_c1_moe_pdl_redasync("10", true) == false);
    assert(lpt::parse_c1_moe_pdl_redasync("1", false) == true);
    assert(lpt::parse_c1_moe_pdl_redasync("true", false) == true);
    assert(lpt::parse_c1_moe_pdl_redasync("yes", false) == true);
    assert(lpt::parse_c1_moe_pdl_redasync("on", false) == true);

    // 2. StartupAgreement digest unconditionally folds frozen C1 dispatch controls
    //    (even when red.async is OFF) and fails closed when ON vs OFF or any
    //    transport-relevant C1 dispatch control differs across ranks.
    const uint32_t ctrl_all = ds41::c1::pack_pdl_redasync_control_flags(true, true, true, true, true);
    const uint64_t tag_off = ds41::c1::pdl_redasync_startup_tag(false, ctrl_all);
    const uint64_t tag_on  = ds41::c1::pdl_redasync_startup_tag(true, ctrl_all);
    assert(tag_off != 0ULL);
    assert(tag_on != 0ULL);
    assert(tag_on != tag_off);

    auto fnv1a_fold = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
        for (unsigned i = 0u; i < 8u; ++i) {
            h ^= (v >> (i * 8u)) & 0xFFULL;
            h *= 1099511628211ULL;
        }
        return h;
    };
    const uint64_t d_base = ds41::startup_runtime_config_digest_u64(
        true, true, true, 32, 1.0,
        true, true, true, 0, true, 0, true, true, 7, 1, ds41::kStartupProtocolRev);
    const uint64_t d_off = fnv1a_fold(d_base, tag_off);
    const uint64_t d_on  = fnv1a_fold(d_base, tag_on);
    assert(d_on != d_off);

    ds41::StartupAgreement ranks[4]{};
    for (int r = 0; r < 4; ++r) {
        ranks[r].abi_version = 1u;
        ranks[r].world_size = 4u;
        ranks[r].max_slots = 8u;
        ranks[r].max_graph_m = 48u;
        ranks[r].kv_pool_tokens = 1024u;
        ranks[r].binary_digest_u64 = d_on;
    }
    std::string err;
    assert(ds41::verify_cluster_agreement(ranks, 4, &err));
    ranks[3].binary_digest_u64 = d_off;
    assert(!ds41::verify_cluster_agreement(ranks, 4, &err));
    assert(err.find("binary_digest_u64") != std::string::npos);

    // Every individual C1 dispatch control bit must fail closed across ranks
    // both when red.async is ON and when red.async is OFF.
    const uint32_t ctrl_variants[] = {
        ds41::c1::pack_pdl_redasync_control_flags(false, true,  true,  true,  true),  // DS41_C1_W1W3
        ds41::c1::pack_pdl_redasync_control_flags(true,  false, true,  true,  true),  // DS41_C1_W2
        ds41::c1::pack_pdl_redasync_control_flags(true,  true,  false, true,  true),  // DS41_LPT_SPLIT_SHARED_OVERLAP
        ds41::c1::pack_pdl_redasync_control_flags(true,  true,  true,  false, true),  // DS41_WIDE_SH
        ds41::c1::pack_pdl_redasync_control_flags(true,  true,  true,  true,  false), // DS41_DECODE_PDL
    };
    for (uint32_t bad_ctrl : ctrl_variants) {
        const uint64_t bad_tag_on = ds41::c1::pdl_redasync_startup_tag(true, bad_ctrl);
        assert(bad_tag_on != tag_on);
        for (int r = 0; r < 4; ++r) ranks[r].binary_digest_u64 = d_on;
        ranks[3].binary_digest_u64 = fnv1a_fold(d_base, bad_tag_on);
        assert(!ds41::verify_cluster_agreement(ranks, 4, &err));
        assert(err.find("binary_digest_u64") != std::string::npos);

        const uint64_t bad_tag_off = ds41::c1::pdl_redasync_startup_tag(false, bad_ctrl);
        assert(bad_tag_off != tag_off);
        for (int r = 0; r < 4; ++r) ranks[r].binary_digest_u64 = d_off;
        ranks[3].binary_digest_u64 = fnv1a_fold(d_base, bad_tag_off);
        assert(!ds41::verify_cluster_agreement(ranks, 4, &err));
        assert(err.find("binary_digest_u64") != std::string::npos);
    }

    // 3. Shared production eligibility predicate (exact M=1..8, H=5120, I=576, split, mode=0,
    //    DMR in {0,1}, C1 W1W3 & W2 both on, and use_pdl=true precedence).
    for (int m = 0; m <= 12; ++m) {
        for (int dmr = 0; dmr <= 2; ++dmr) {
            const bool expect = (m >= 1 && m <= 8) && (dmr == 0 || dmr == 1);
            assert(lpt::c1_moe_pdl_redasync_supported(
                       m, ds41::kHiddenSize, ds41::kMoeInterPerRank, true, 0, dmr, true, true, true) == expect);
            assert(!lpt::c1_moe_pdl_redasync_supported(
                       m, ds41::kHiddenSize, ds41::kMoeInterPerRank, true, 0, dmr, true, true, false));
            assert(lpt::c1_moe_pdl_redasync_supported(
                       m, ds41::kHiddenSize, ds41::kMoeInterSize / 3, true, 0, dmr, true, true, true) == expect);
        }
    }
    assert(!lpt::c1_moe_pdl_redasync_supported(6, ds41::kHiddenSize, ds41::kMoeInterPerRank, false, 0, 1, true, true, true));
    assert(!lpt::c1_moe_pdl_redasync_supported(6, ds41::kHiddenSize, ds41::kMoeInterPerRank, true, 1, 1, true, true, true));
    assert(!lpt::c1_moe_pdl_redasync_supported(6, ds41::kHiddenSize, 512, true, 0, 1, true, true, true));
    assert(!lpt::c1_moe_pdl_redasync_supported(6, 4096, ds41::kMoeInterPerRank, true, 0, 1, true, true, true));
    assert(!lpt::c1_moe_pdl_redasync_supported(6, ds41::kHiddenSize, ds41::kMoeInterPerRank, true, 0, 1, false, true, true));
    assert(!lpt::c1_moe_pdl_redasync_supported(6, ds41::kHiddenSize, ds41::kMoeInterPerRank, true, 0, 1, true, false, true));

    // 4. Disjoint lpt_state slot ownership check:
    //    W1/W3 resets {0, 4, 6}; W2 resets {1, 3, 5, 7, 16..16+47}.
    static_assert(lpt::kLptStateOffDone == 16);
    static_assert(lpt::kLptStateOffDone + lpt::kLptMaxExperts <= lpt::kLptStateU32Count);
    const std::set<int> w1_reset_slots = {0, 4, 6};
    std::set<int> w2_reset_slots = {1, 3, 5, 7};
    for (int ei = 0; ei < 8 * ds41::kTopK; ++ei) {
        w2_reset_slots.insert(lpt::kLptStateOffDone + ei);
    }
    for (int s : w1_reset_slots) {
        assert(w2_reset_slots.count(s) == 0);
        assert(s >= 0 && s < lpt::kLptStateU32Count);
    }
    for (int s : w2_reset_slots) {
        assert(s >= 0 && s < lpt::kLptStateU32Count);
    }

    std::printf("PASS: test_pdl_moe_redasync_host\n");
    return 0;
}
