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

    // 1. Default OFF when unset; strict opt-in ("1" only).
    unsetenv("DS41_C1_MOE_PDL_REDASYNC");
    assert(lpt::c1_moe_pdl_redasync_enabled() == false);
    assert(lpt::parse_c1_moe_pdl_redasync(nullptr) == false);
    assert(lpt::parse_c1_moe_pdl_redasync("") == false);
    assert(lpt::parse_c1_moe_pdl_redasync("0") == false);
    assert(lpt::parse_c1_moe_pdl_redasync("false") == false);
    assert(lpt::parse_c1_moe_pdl_redasync("off") == false);
    assert(lpt::parse_c1_moe_pdl_redasync("2") == false);
    assert(lpt::parse_c1_moe_pdl_redasync("10") == false);
    assert(lpt::parse_c1_moe_pdl_redasync("true") == false);
    assert(lpt::parse_c1_moe_pdl_redasync("1") == true);

    // 2. StartupAgreement digest identity against frozen v0.8.0 baseline when OFF,
    //    and fail-closed cross-rank rejection when mixed ON vs OFF.
    assert(ds41::c1::pdl_redasync_startup_tag(false) == 0ULL);
    assert(ds41::c1::pdl_redasync_startup_tag(true) == 0x50444C5245444131ULL);

    constexpr uint64_t kFrozenV080Digest = 0xf5b94a6714cedc69ULL;
    const uint64_t rev_off = ds41::kStartupProtocolRev ^ ds41::c1::pdl_redasync_startup_tag(false);
    const uint64_t rev_on  = ds41::kStartupProtocolRev ^ ds41::c1::pdl_redasync_startup_tag(true);
    assert(rev_off == ds41::kStartupProtocolRev);
    assert(rev_on != rev_off);

    const uint64_t d_v080 = ds41::startup_runtime_config_digest_u64(
        true, true, true, 32, 1.0,
        true, true, true, 0, true, 0, true, true, 7, 1, 16ULL);
    const uint64_t d_base = ds41::startup_runtime_config_digest_u64(
        true, true, true, 32, 1.0,
        true, true, true, 0, true, 0, true, true, 7, 1, ds41::kStartupProtocolRev);
    const uint64_t d_off = ds41::startup_runtime_config_digest_u64(
        true, true, true, 32, 1.0,
        true, true, true, 0, true, 0, true, true, 7, 1, rev_off);
    const uint64_t d_on = ds41::startup_runtime_config_digest_u64(
        true, true, true, 32, 1.0,
        true, true, true, 0, true, 0, true, true, 7, 1, rev_on);
    assert(d_v080 == kFrozenV080Digest);
    assert(d_base != kFrozenV080Digest);
    assert(d_off == d_base);
    assert(d_on != d_base);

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

    // 3. Shared production eligibility predicate (exact M=1..8, H=5120, I=576, split, mode=0,
    //    DMR in {0,1}, C1 W1W3 & W2 both on, and use_pdl=true precedence).
    for (int m = 0; m <= 12; ++m) {
        for (int dmr = 0; dmr <= 2; ++dmr) {
            const bool expect = (m >= 1 && m <= 8) && (dmr == 0 || dmr == 1);
            assert(lpt::c1_moe_pdl_redasync_supported(
                       m, ds41::kHiddenSize, ds41::kMoeInterPerRank, true, 0, dmr, true, true, true) == expect);
            assert(!lpt::c1_moe_pdl_redasync_supported(
                       m, ds41::kHiddenSize, ds41::kMoeInterPerRank, true, 0, dmr, true, true, false));
        }
    }
    assert(!lpt::c1_moe_pdl_redasync_supported(6, ds41::kHiddenSize, ds41::kMoeInterPerRank, false, 0, 1, true, true, true));
    assert(!lpt::c1_moe_pdl_redasync_supported(6, ds41::kHiddenSize, ds41::kMoeInterPerRank, true, 1, 1, true, true, true));
    assert(!lpt::c1_moe_pdl_redasync_supported(6, ds41::kHiddenSize, 512, true, 0, 1, true, true, true));
    assert(!lpt::c1_moe_pdl_redasync_supported(6, 4096, ds41::kMoeInterPerRank, true, 0, 1, true, true, true));
    assert(!lpt::c1_moe_pdl_redasync_supported(6, ds41::kHiddenSize, ds41::kMoeInterPerRank, true, 0, 1, false, true, true));
    assert(!lpt::c1_moe_pdl_redasync_supported(6, ds41::kHiddenSize, ds41::kMoeInterPerRank, true, 0, 1, true, false, true));

    // 4. Disjoint lpt_state slot ownership check:
    //    W1/W3 resets {0, 4, 6}; W2 resets {1, 3, 5, 16..16+47}.
    static_assert(lpt::kLptStateOffDone == 16);
    static_assert(lpt::kLptStateOffDone + lpt::kLptMaxExperts <= lpt::kLptStateU32Count);
    const std::set<int> w1_reset_slots = {0, 4, 6};
    std::set<int> w2_reset_slots = {1, 3, 5};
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
