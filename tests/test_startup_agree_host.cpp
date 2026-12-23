#include "ds41_c1_opt_tree.hpp"
#include "ds41_ced_w2_tiled.cuh"
#include "ds41_conc_unify.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_dspark_svd_head.cuh"
#include "ds41_decode_m192_fast.hpp"
#include "ds41_decode_m32_fast.hpp"
#include "ds41_lmhead_g16_rt.hpp"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_predraft_compact.hpp"
#include "ds41_prefill_superbatch.cuh"
#include "ds41_startup_agree.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>

static int g_tests_run = 0;

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

static ds41::StartupAgreement make_valid_base(bool with_glp = true) {
    ds41::StartupAgreement a{};
    a.abi_version       = 1u;
    a.world_size        = 4u;
    a.max_slots         = 16u;
    a.kv_pool_tokens    = 524288u;
    a.max_graph_m       = 64u;
    a.flags             = ds41::STARTUP_FLAG_REUSE_EXACT |
                          ds41::STARTUP_FLAG_SKELETON_SAM |
                          ds41::STARTUP_FLAG_CONF_ALLOC |
                          ds41::STARTUP_FLAG_PREFILL_REPL |
                          ds41::STARTUP_FLAG_SHARDED_EMBED |
                          (with_glp ? ds41::STARTUP_FLAG_GLP_ENABLED : 0u);
    a.reserved          = 0ULL;
    a.pack_digest_u64   = 0x1122334455667788ULL;
    a.glp_digest_u64    = with_glp ? 0xAABBCCDDEEFF0011ULL : 0ULL;
    a.binary_digest_u64 = 0xCAFEBABE12345678ULL;
    a.engram_digest_u64 = 0x9988776655443322ULL;
    return a;
}

static std::array<ds41::StartupAgreement, 4> make_cluster(bool with_glp = true) {
    const ds41::StartupAgreement base = make_valid_base(with_glp);
    return {base, base, base, base};
}

static void assert_fails_with(const std::array<ds41::StartupAgreement, 4>& ranks,
                              const char* must_contain_1,
                              const char* must_contain_2 = nullptr) {
    std::string err = "stale_error_must_be_overwritten";
    const bool ok = ds41::verify_cluster_agreement(ranks.data(), 4, &err);
    CHECK(!ok);
    CHECK(!err.empty());
    CHECK(err.find(must_contain_1) != std::string::npos);
    if (must_contain_2 != nullptr) {
        CHECK(err.find(must_contain_2) != std::string::npos);
    }
    // Also verify null err_out behaves identically without crashing
    CHECK(!ds41::verify_cluster_agreement(ranks.data(), 4, nullptr));
    ++g_tests_run;
}

int main() {
    // 1. Compile-time layout guarantees
    static_assert(sizeof(ds41::StartupAgreement) == 64, "must be 64 bytes");
    static_assert(std::is_trivially_copyable_v<ds41::StartupAgreement>, "must be trivially copyable");

    // 2. Identical 4-rank pass (with GLP enabled and with GLP disabled)
    {
        auto c_glp = make_cluster(true);
        std::string err = "should_be_cleared";
        CHECK(ds41::verify_cluster_agreement(c_glp.data(), 4, &err));
        CHECK(err.empty());
        CHECK(ds41::verify_cluster_agreement(c_glp.data(), 4, nullptr));
        const uint64_t d0 = ds41::startup_agreement_digest_u64(c_glp[0]);
        for (int r = 1; r < 4; ++r) {
            CHECK(ds41::startup_agreement_digest_u64(c_glp[r]) == d0);
        }
        ++g_tests_run;

        auto c_noglp = make_cluster(false);
        CHECK(ds41::verify_cluster_agreement(c_noglp.data(), 4, &err));
        CHECK(err.empty());
        CHECK(ds41::startup_agreement_digest_u64(c_noglp[0]) != d0);
        ++g_tests_run;
    }

    // 3. Invalid arguments fail closed
    {
        std::string err;
        CHECK(!ds41::verify_cluster_agreement(nullptr, 4, &err));
        CHECK(err.find("null") != std::string::npos);

        auto c = make_cluster(true);
        CHECK(!ds41::verify_cluster_agreement(c.data(), 0, &err));
        CHECK(err.find("world_size") != std::string::npos);

        CHECK(!ds41::verify_cluster_agreement(c.data(), -1, &err));
        CHECK(err.find("world_size") != std::string::npos);

        CHECK(!ds41::verify_cluster_agreement(c.data(), ds41::kStartupAgreementMaxWorldSize + 1, &err));
        CHECK(err.find("world_size") != std::string::npos);
        ++g_tests_run;
    }

    // 4. Every single cross-rank numerical / topology / pack / GLP / binary / engram mismatch
    {
        auto c = make_cluster(true);
        c[1].abi_version = 2u;
        assert_fails_with(c, "rank 1", "abi_version");
    }
    {
        auto c = make_cluster(true);
        c[2].world_size = 2u;
        assert_fails_with(c, "rank 2", "world_size");
    }
    {
        auto c = make_cluster(true);
        c[3].max_slots = 32u;
        assert_fails_with(c, "rank 3", "max_slots");
    }
    {
        auto c = make_cluster(true);
        c[1].kv_pool_tokens = 1048576u;
        assert_fails_with(c, "rank 1", "kv_pool_tokens");
    }
    {
        auto c = make_cluster(true);
        c[2].max_graph_m = 128u;
        assert_fails_with(c, "rank 2", "max_graph_m");
    }
    {
        auto c = make_cluster(true);
        c[3].pack_digest_u64 ^= 0x1ULL;
        assert_fails_with(c, "rank 3", "pack_digest_u64");
    }
    {
        auto c = make_cluster(true);
        c[2].glp_digest_u64 ^= 0x8000000000000000ULL;
        assert_fails_with(c, "rank 2", "glp_digest_u64");
    }
    {
        auto c = make_cluster(true);
        c[1].binary_digest_u64 ^= 0xFFULL;
        assert_fails_with(c, "rank 1", "binary_digest_u64");
    }
    {
        using ds41::ced_w2_p24b::startup_digest;
        auto c = make_cluster();
        const auto seed = c[0].binary_digest_u64;
        for (auto& rank : c) rank.binary_digest_u64 = startup_digest(seed, true, 577, 2560, 768, false);
        CHECK(ds41::verify_cluster_agreement(c.data(), 4, nullptr));
        for (auto mismatch : {startup_digest(seed, false, 577, 2560, 768, false),
                              startup_digest(seed, true, 320, 2560, 768, false),
                              startup_digest(seed, true, 577, 4096, 768, false),
                              startup_digest(seed, true, 577, 2560, 512, false),
                              startup_digest(seed, true, 577, 2560, 768, true),
                              startup_digest(seed, true, 577, 2560, 768, false, true)}) {
            c[2].binary_digest_u64 = mismatch;
            assert_fails_with(c, "rank 2", "binary_digest_u64");
        }
    }
    {
        auto c = make_cluster(true);
        c[3].engram_digest_u64 ^= 0x10ULL;
        assert_fails_with(c, "rank 3", "engram_digest_u64");
    }
    {
        auto c = make_cluster(true);
        c[2].reserved = 1ULL;
        assert_fails_with(c, "rank 2", "reserved");
    }

    // 5. Every single feature flag bit mismatch fails closed and names the exact flag
    struct FlagCase {
        uint32_t bit;
        const char* name;
    };
    const FlagCase kFlagCases[] = {
        {ds41::STARTUP_FLAG_REUSE_EXACT,      "reuse_exact"},
        {ds41::STARTUP_FLAG_SKELETON_SAM,     "skeleton_sam"},
        {ds41::STARTUP_FLAG_CONF_ALLOC,       "conf_alloc"},
        {ds41::STARTUP_FLAG_PREFILL_REPL,     "prefill_repl"},
        {ds41::STARTUP_FLAG_SHARDED_EMBED,    "sharded_embed"},
        {ds41::STARTUP_FLAG_GLP_ENABLED,      "glp_enabled"},
        {ds41::STARTUP_FLAG_SHARD_ENGRAM_WKV, "shard_engram_wkv"},
        {ds41::STARTUP_FLAG_SHARD_QKV,        "shard_qkv"},
        {ds41::STARTUP_FLAG_SHARD_MAIN_PROJ,  "shard_main_proj"},
        {ds41::STARTUP_FLAG_SPEC_GCOUPLE,     "spec_gcouple"},
        {ds41::STARTUP_FLAG_BV_GPU_MERGE,     "bv_gpu_merge"},
        {ds41::STARTUP_FLAG_ENGRAM_PRIO_L1,   "engram_prio_l1"},
        {ds41::STARTUP_FLAG_DRAFT_DYN,        "draft_dyn"},
        {ds41::STARTUP_FLAG_BATCH_INVARIANT,  "batch_invariant"},
        {ds41::STARTUP_FLAG_SP_WO_A2A,        "sp_wo_a2a"},
        {ds41::STARTUP_FLAG_GSAMPLE_TOP8,     "gsample_top8"},
        {ds41::STARTUP_FLAG_KV_PACKED_ONLY,   "kv_packed_only"},
    };
    for (size_t i = 0; i < sizeof(kFlagCases) / sizeof(kFlagCases[0]); ++i) {
        auto c = make_cluster(true);
        const int bad_rank = static_cast<int>((i % 3) + 1);
        c[static_cast<size_t>(bad_rank)].flags ^= kFlagCases[i].bit;
        std::string err;
        CHECK(!ds41::verify_cluster_agreement(c.data(), 4, &err));
        CHECK(err.find("flags mismatch") != std::string::npos);
        CHECK(err.find(kFlagCases[i].name) != std::string::npos);
        ++g_tests_run;
    }

    // 6. Per-rank invariant failures (even when all 4 ranks agree on a broken value!)
    {
        auto c = make_cluster(true);
        for (auto& r : c) r.abi_version = 0u;
        assert_fails_with(c, "abi_version=0");
    }
    {
        auto c = make_cluster(true);
        for (auto& r : c) r.world_size = 2u;
        assert_fails_with(c, "does not match expected world_size=4");
    }
    {
        auto c = make_cluster(true);
        for (auto& r : c) r.max_slots = 0u;
        assert_fails_with(c, "max_slots=0");
    }
    {
        auto c = make_cluster(true);
        for (auto& r : c) r.kv_pool_tokens = 0u;
        assert_fails_with(c, "kv_pool_tokens=0");
    }
    {
        auto c = make_cluster(true);
        for (auto& r : c) r.max_graph_m = 0u;
        assert_fails_with(c, "max_graph_m=0");
    }
    {
        auto c = make_cluster(true);
        for (auto& r : c) r.flags |= (1u << 31);
        assert_fails_with(c, "unknown flags bits");
    }
    {
        auto c = make_cluster(true);
        for (auto& r : c) r.reserved = 0xDEADBEEFULL;
        assert_fails_with(c, "non-zero reserved");
    }
    {
        auto c = make_cluster(true);
        for (auto& r : c) r.glp_digest_u64 = 0ULL; // glp_enabled=1 but digest=0
        assert_fails_with(c, "glp_enabled flag set but glp_digest_u64=0");
    }
    {
        auto c = make_cluster(false);
        for (auto& r : c) r.glp_digest_u64 = 0x1234ULL; // glp_enabled=0 but digest!=0
        assert_fails_with(c, "glp_enabled flag is clear");
    }

    // 7. Multiple simultaneous mismatches across multiple ranks all reported
    {
        auto c = make_cluster(true);
        c[1].pack_digest_u64 ^= 1ULL;
        c[2].max_slots = 8u;
        c[3].engram_digest_u64 ^= 2ULL;
        std::string err;
        CHECK(!ds41::verify_cluster_agreement(c.data(), 4, &err));
        CHECK(err.find("rank 1 pack_digest_u64") != std::string::npos);
        CHECK(err.find("rank 2 max_slots") != std::string::npos);
        CHECK(err.find("rank 3 engram_digest_u64") != std::string::npos);
        ++g_tests_run;
    }

    // 8. Pass 9D runtime config digest catches DS41_SHARD_* and exact DS41_SPEC_GCOUPLE mismatches
    {
        const uint64_t d_base = ds41::startup_runtime_config_digest_u64(true, true, true, 32, 1.0);
        CHECK(d_base == ds41::startup_runtime_config_digest_u64(true, true, true, 32, 1.0));
        CHECK(d_base != ds41::startup_runtime_config_digest_u64(false, true, true, 32, 1.0));
        CHECK(d_base != ds41::startup_runtime_config_digest_u64(true, false, true, 32, 1.0));
        CHECK(d_base != ds41::startup_runtime_config_digest_u64(true, true, false, 32, 1.0));
        CHECK(d_base != ds41::startup_runtime_config_digest_u64(true, true, true, 64, 1.0));
        CHECK(d_base != ds41::startup_runtime_config_digest_u64(true, true, true, 32, 0.5));
        CHECK(d_base != ds41::startup_runtime_config_digest_u64(true, true, true, 32, 0.0));
        CHECK(ds41::startup_runtime_config_digest_u64(true, true, true, 32, -0.0) ==
              ds41::startup_runtime_config_digest_u64(true, true, true, 32, 0.0));
        auto c = make_cluster(true);
        for (auto& r : c) r.binary_digest_u64 = d_base;
        c[2].binary_digest_u64 = ds41::startup_runtime_config_digest_u64(true, true, true, 32, 0.5);
        assert_fails_with(c, "rank 2", "binary_digest_u64");
        ++g_tests_run;
    }

    // 9. Pass 13/14D/15: bv_gpu_merge, w2_l2_budget_mib, engram_prio_l1, draft_dyn, draft_max_k,
    //    batch_invariant_exact, sp_wo_a2a, sp_min_m, decode_rsag_min_bytes, Pass 15 flags, and proto_rev fail closed!
    {
        static_assert(ds41::kStartupProtocolRev == 21ULL, "the RSAG threshold per site needs protocol revision 21");
        const uint64_t d_ref = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0,
            /*ced_prefill=*/true, /*ced_exact_trim=*/true, /*dspark_win_kv=*/true,
            /*max_batch_tokens=*/4096,
            /*bv_gpu_merge=*/true,
            /*w2_l2_budget_mib=*/0,
            /*engram_prio_l1=*/true,
            /*draft_dyn=*/true,
            /*draft_max_k=*/7,
            /*batch_invariant_exact=*/1,
            /*proto_rev=*/ds41::kStartupProtocolRev,
            /*sp_wo_a2a=*/true,
            /*sp_min_m=*/640,
            /*decode_rsag_min_bytes=*/65536ULL);

        // P0-1: Mismatched DS41_BV_GPU_MERGE (1 vs 0) fails closed
        const uint64_t d_bv_off = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            /*bv_gpu_merge=*/false, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL);
        CHECK(d_ref != d_bv_off);
        {
            auto c = make_cluster(true);
            for (auto& r : c) r.binary_digest_u64 = d_ref;
            c[1].binary_digest_u64 = d_bv_off;
            assert_fails_with(c, "rank 1", "binary_digest_u64");
        }

        // P0-2: Mismatched DS41_W2_L2_BUDGET_MIB (0 vs 16, and 16 vs 8) fails closed
        const uint64_t d_w2_16 = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, /*w2_l2_budget_mib=*/16, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL);
        const uint64_t d_w2_8 = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, /*w2_l2_budget_mib=*/8, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL);
        CHECK(d_ref != d_w2_16);
        CHECK(d_w2_16 != d_w2_8);
        {
            auto c = make_cluster(true);
            for (auto& r : c) r.binary_digest_u64 = d_ref;
            c[2].binary_digest_u64 = d_w2_16;
            assert_fails_with(c, "rank 2", "binary_digest_u64");
        }

        // P0-3: Mixed Pass 14D (proto_rev=14) vs Pass 15 (proto_rev=15) binary fails closed
        const uint64_t d_rev14 = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, /*proto_rev=*/14ULL, true, 640, 65536ULL);
        CHECK(d_ref != d_rev14);
        {
            auto c = make_cluster(true);
            for (auto& r : c) r.binary_digest_u64 = d_ref;
            c[3].binary_digest_u64 = d_rev14;
            assert_fails_with(c, "rank 3", "binary_digest_u64");
        }

        // Pass 15 Grand Wire collective/spec flags fail closed on any rank mismatch
        const uint64_t d_pdl_off = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL,
            /*pdl_fused_epilogue=*/false);
        const uint64_t d_dspark_off = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL,
            true, /*dspark_body_opt=*/false);
        const uint64_t d_sb_off = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL,
            true, true, /*prefill_superbatch=*/false);
        const uint64_t d_fork_off = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL,
            true, true, true, /*spec_fork=*/false);
        const uint64_t d_cal_off = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL,
            true, true, true, true, /*proposal_calibrate=*/false);
        const uint64_t d_smem_off = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL,
            true, true, true, true, true, /*spec_mem=*/false);
        const uint64_t d_b18_0 = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL,
            true, true, true, true, true, true, /*b18_policy=*/0);
        const uint64_t d_ov_diff = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL,
            true, true, true, true, true, true, 3, /*dspark_override_digest=*/0x15F0C0FFEEULL);
        const uint64_t d_top8_on = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL,
            true, true, true, true, true, true, 3, 0ULL, /*gsample_top8=*/true, 0xABCDULL);
        const uint64_t d_top8_cfg = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL,
            true, true, true, true, true, true, 3, 0ULL, /*gsample_top8=*/true, 0xABCEULL);
        CHECK(d_ref != d_top8_on);
        CHECK(d_top8_on != d_top8_cfg);
        CHECK(d_ref != d_pdl_off);
        CHECK(d_ref != d_dspark_off);
        CHECK(d_ref != d_sb_off);
        CHECK(d_ref != d_fork_off);
        CHECK(d_ref != d_cal_off);
        CHECK(d_ref != d_smem_off);
        CHECK(d_ref != d_b18_0);
        CHECK(d_ref != d_ov_diff);
        {
            auto c = make_cluster(true);
            for (auto& r : c) r.binary_digest_u64 = d_ref;
            c[2].binary_digest_u64 = d_ov_diff;
            assert_fails_with(c, "rank 2", "binary_digest_u64");
        }
        {
            auto c = make_cluster(true);
            for (auto& r : c) r.flags |= ds41::STARTUP_FLAG_PDL_EPILOGUE | ds41::STARTUP_FLAG_SPEC_FORK;
            c[2].flags &= ~ds41::STARTUP_FLAG_PDL_EPILOGUE;
            assert_fails_with(c, "rank 2", "pdl_epilogue");
        }

        // Additional collective/numerics-critical knobs: engram_prio_l1, draft_dyn, draft_max_k, batch_invariant_exact,
        // sp_wo_a2a, sp_min_m, and decode_rsag_min_bytes
        const uint64_t d_prio_off = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, /*engram_prio_l1=*/false, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL);
        const uint64_t d_dyn_off = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, /*draft_dyn=*/false, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL);
        const uint64_t d_dmax_5 = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, /*draft_max_k=*/5, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL);
        const uint64_t d_bi_off = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, /*batch_invariant_exact=*/0, ds41::kStartupProtocolRev, true, 640, 65536ULL);
        const uint64_t d_a2a_off = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, /*sp_wo_a2a=*/false, 640, 65536ULL);
        const uint64_t d_spmin_256 = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, /*sp_min_m=*/256, 65536ULL);
        const uint64_t d_rsag_163k = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, /*decode_rsag_min_bytes=*/163841ULL);
        CHECK(d_ref != d_prio_off);
        CHECK(d_ref != d_dyn_off);
        CHECK(d_ref != d_dmax_5);
        CHECK(d_ref != d_bi_off);
        CHECK(d_ref != d_a2a_off);
        CHECK(d_ref != d_spmin_256);
        CHECK(d_ref != d_rsag_163k);
        // The attention threshold is the last argument. It is not mixed up with the shared one, and its default is
        // that of four ranks.
        const auto with_rsag = [](uint32_t shared, uint32_t attn) {
            return ds41::startup_runtime_config_digest_u64(
                true, true, true, 96, 1.0, true, true, true, 4096,
                true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, shared,
                true, true, true, true, true, true, 3, 0ULL, false, 0ULL, 0ULL, true, true, 2, 1, true, true, false, 0ULL, attn);
        };
        const uint64_t d_attn = with_rsag(65536u, 327680u);
        CHECK(with_rsag(65536u, 65536u) == d_ref);
        CHECK(d_attn != d_ref && d_attn != with_rsag(327680u, 65536u) && d_attn != with_rsag(65536u, 327684u));
        {
            auto c = make_cluster(true);
            for (auto& r : c) r.binary_digest_u64 = d_ref;
            c[2].binary_digest_u64 = d_attn;
            assert_fails_with(c, "rank 2", "binary_digest_u64");
        }
        {
            auto c = make_cluster(true);
            for (auto& r : c) r.binary_digest_u64 = d_ref;
            c[1].binary_digest_u64 = d_a2a_off;
            assert_fails_with(c, "rank 1", "binary_digest_u64");
        }
        {
            auto c = make_cluster(true);
            for (auto& r : c) r.binary_digest_u64 = d_ref;
            c[2].binary_digest_u64 = d_spmin_256;
            assert_fails_with(c, "rank 2", "binary_digest_u64");
        }
        {
            auto c = make_cluster(true);
            for (auto& r : c) r.binary_digest_u64 = d_ref;
            c[3].binary_digest_u64 = d_rsag_163k;
            assert_fails_with(c, "rank 3", "binary_digest_u64");
        }
        ++g_tests_run;
    }

    // Pass 15S: DS41SVD2 header validation, fast-head digest, DsparkFullGraphKey & startup agreement flags
    {
        namespace svd = ds41::runtime::dspark_svd;
        svd::Svd256FileHeader hdr{};
        std::memcpy(hdr.magic, "DS41SVD2", 8);
        hdr.version       = 1u;
        hdr.vocab_size    = 129280u;
        hdr.hidden_size   = 5120u;
        hdr.rank_svd      = 256u;
        hdr.world_size    = 4u;
        hdr.vt_offset     = 256ULL;
        hdr.uq_offset     = 2621696ULL;
        hdr.uscale_offset = 35717376ULL;
        hdr.total_bytes   = 36241408ULL;

        CHECK(svd::validate_svd256_header(hdr, 5120, 0, 32320, 36241408ULL));
        CHECK(svd::validate_svd256_header(hdr, 5120, 96960, 32320, 36241408ULL));
        // Out-of-bounds local slice or bad magic/version/truncation must fail closed
        CHECK(!svd::validate_svd256_header(hdr, 5120, 96961, 32320, 36241408ULL));
        CHECK(!svd::validate_svd256_header(hdr, 5120, 0, 32320, 35717376ULL));
        CHECK(!svd::validate_svd256_header(hdr, 4096, 0, 32320, 36241408ULL));
        auto bad_magic = hdr;
        bad_magic.magic[7] = '1';
        CHECK(!svd::validate_svd256_header(bad_magic, 5120, 0, 32320, 36241408ULL));

        CHECK(svd::canonicalize_svd_rescore_k(-1)  == 0);
        CHECK(svd::canonicalize_svd_rescore_k(0)   == 0);
        CHECK(svd::canonicalize_svd_rescore_k(32)  == 64);
        CHECK(svd::canonicalize_svd_rescore_k(128) == 128);
        CHECK(svd::canonicalize_svd_rescore_k(200) == 256);
        CHECK(svd::canonicalize_svd_rescore_k(999) == 512);

        const uint64_t fdig = svd::header_digest_u64(hdr);
        const uint64_t h_off  = svd::dspark_fast_head_config_digest_u64(false, false, 0, 0ULL);
        const uint64_t h_i4   = svd::dspark_fast_head_config_digest_u64(true,  false, 0, 0ULL);
        const uint64_t h_s0   = svd::dspark_fast_head_config_digest_u64(false, true,  0, fdig);
        const uint64_t h_s256 = svd::dspark_fast_head_config_digest_u64(false, true, 256, fdig);
        const uint64_t h_s256b = svd::dspark_fast_head_config_digest_u64(false, true, 256, fdig ^ 1ULL);
        CHECK(h_off != h_i4);
        CHECK(h_off != h_s0);
        CHECK(h_s0  != h_s256);
        CHECK(h_s256 != h_s256b);

        const uint64_t d_off = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL,
            true, true, true, true, true, true, 3, 0ULL, false, 0ULL, h_off);
        const uint64_t d_svd = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev, true, 640, 65536ULL,
            true, true, true, true, true, true, 3, 0ULL, false, 0ULL, h_s256);
        CHECK(d_off != d_svd);
        {
            auto c = make_cluster(true);
            for (auto& r : c) {
                r.flags |= ds41::STARTUP_FLAG_DSPARK_SVD_HEAD;
                r.binary_digest_u64 = d_svd;
            }
            c[2].flags &= ~ds41::STARTUP_FLAG_DSPARK_SVD_HEAD;
            assert_fails_with(c, "rank 2", "dspark_svd_head");
        }
        {
            auto c = make_cluster(true);
            for (auto& r : c) r.flags |= ds41::STARTUP_FLAG_DSPARK_INT4_HEAD;
            c[1].flags &= ~ds41::STARTUP_FLAG_DSPARK_INT4_HEAD;
            assert_fails_with(c, "rank 1", "dspark_int4_head");
        }

        // DsparkFullGraphKey distinguishes SVD mode, rescore_k, and INT4 mode
        ds41::runtime::DsparkFullGraphKey k1{}, k2{};
        k1.B = 16; k1.K = 5; k1.blk = 5; k1.use_int8 = 1;
        k2 = k1;
        k2.use_svd = 1; k2.svd_rescore_k = 256;
        CHECK(!(k1 == k2));
        ds41::runtime::DsparkFullGraphKeyHash hasher{};
        CHECK(hasher(k1) != hasher(k2));
        auto k3 = k2;
        k3.svd_rescore_k = 128;
        CHECK(!(k2 == k3));
        CHECK(hasher(k2) != hasher(k3));
        ++g_tests_run;
    }

    // 18. Default-ON Target LM Head PDL StartupAgreement folding, strict flag parser & DecodeGraphKey
    {
        CHECK(ds41::pdl_epilogue::parse_lmhead_pdl_flag(nullptr));
        CHECK(ds41::pdl_epilogue::parse_lmhead_pdl_flag(""));
        CHECK(ds41::pdl_epilogue::parse_lmhead_pdl_flag("1"));
        CHECK(!ds41::pdl_epilogue::parse_lmhead_pdl_flag("0"));
        CHECK(!ds41::pdl_epilogue::parse_lmhead_pdl_flag("2"));
        CHECK(!ds41::pdl_epilogue::parse_lmhead_pdl_flag("10"));
        CHECK(!ds41::pdl_epilogue::parse_lmhead_pdl_flag("true"));

        constexpr uint64_t base_d = 0x123456789ABCDEF0ULL;
        CHECK(ds41::pdl_epilogue::fold_lmhead_pdl_startup_agreement(base_d, false) == base_d);
        const uint64_t on_d = ds41::pdl_epilogue::fold_lmhead_pdl_startup_agreement(base_d, true);
        CHECK(on_d != base_d);
        auto c = make_cluster(true);
        for (auto& r : c) r.binary_digest_u64 = on_d;
        std::string err;
        CHECK(ds41::verify_cluster_agreement(c.data(), 4, &err));
        c[3].binary_digest_u64 = base_d;
        assert_fails_with(c, "rank 3", "binary_digest_u64");

        // DS41_LMHEAD_G16: on unless set to something other than "1", off leaves the digest alone, and one
        // rank without the threshold exchange is named at startup instead of hanging the ring.
        for (const char* v : {"0", "2", "10", "true", " 1"}) {
            setenv("DS41_LMHEAD_G16", v, 1);
            CHECK(!ds41::lmhead_g16::env_enabled());
        }
        for (const char* v : {"", "1"}) {
            setenv("DS41_LMHEAD_G16", v, 1);
            CHECK(ds41::lmhead_g16::env_enabled());
        }
        unsetenv("DS41_LMHEAD_G16");
        CHECK(ds41::lmhead_g16::env_enabled());
        CHECK(ds41::lmhead_g16::fold_startup_agreement(base_d, false, true) == base_d);
        CHECK(ds41::lmhead_g16::fold_startup_agreement(base_d, false, false) == base_d);
        const uint64_t g16_d = ds41::lmhead_g16::fold_startup_agreement(base_d, true, true);
        CHECK(g16_d != base_d && g16_d != on_d);
        CHECK(ds41::lmhead_g16::fold_startup_agreement(on_d, true, true) != on_d);
        for (int odd = 0; odd < 4; ++odd) for (bool majority : {false, true}) {
            auto c_g16 = make_cluster(true);
            for (auto& r : c_g16) r.binary_digest_u64 = majority ? g16_d : base_d;
            CHECK(ds41::verify_cluster_agreement(c_g16.data(), 4, &err));
            c_g16[static_cast<size_t>(odd)].binary_digest_u64 = majority ? base_d : g16_d;
            CHECK(!ds41::verify_cluster_agreement(c_g16.data(), 4, &err));
            if (odd != 0) assert_fails_with(c_g16, ("rank " + std::to_string(odd)).c_str(), "binary_digest_u64");
        }
        // DS41_CERT_INT8_IN_BINV=0 on one rank only: it would take the dense head and skip the exchange.
        const uint64_t g16_dense_d = ds41::lmhead_g16::fold_startup_agreement(base_d, true, false);
        CHECK(g16_dense_d != g16_d && g16_dense_d != base_d);
        // DS41_LMHEAD_G16_MAX_M: 16 rows are the digest from before the flag, every other limit is its own.
        CHECK(ds41::lmhead_g16::fold_startup_agreement(base_d, true, true, 16) == g16_d);
        CHECK(ds41::lmhead_g16::fold_startup_agreement(base_d, false, true, 64) == base_d);
        for (int rows : {17, 32, 48, 64}) {
            const uint64_t d = ds41::lmhead_g16::fold_startup_agreement(base_d, true, true, rows);
            CHECK(d != g16_d && d != base_d && d != ds41::lmhead_g16::fold_startup_agreement(base_d, true, true, rows - 1));
            auto c_rows = make_cluster(true);
            for (auto& r : c_rows) r.binary_digest_u64 = d;
            CHECK(ds41::verify_cluster_agreement(c_rows.data(), 4, &err));
            c_rows[1].binary_digest_u64 = g16_d; // would miss the exchange of a wide pass
            assert_fails_with(c_rows, "rank 1", "binary_digest_u64");
        }
        // DS41_DECODE_M64_FAST: only bit 8 (two waves instead of four at 33..64 rows) has a tag. A rank
        // without it would post the other protocol.
        const auto m64_d = [&](unsigned m32, unsigned m64) {
            return ds41::m32_fast::fold_startup_agreement(base_d, ds41::m32_fast::join(m32, m64));
        };
        for (unsigned bits : {0u, 2u, 4u, 6u}) CHECK(m64_d(14, bits) == base_d);
        CHECK(m64_d(14, 8) != base_d && m64_d(14, 8) == m64_d(0, 14));
        auto c_m64 = make_cluster(true);
        for (auto& r : c_m64) r.binary_digest_u64 = m64_d(14, 14);
        CHECK(ds41::verify_cluster_agreement(c_m64.data(), 4, &err));
        c_m64[3].binary_digest_u64 = base_d;
        assert_fails_with(c_m64, "rank 3", "binary_digest_u64");
        // DS41_DECODE_M192_FAST: off is the digest from before the flag. A rank with another mask would
        // shard other reads and miss exchanges of the LM head.
        CHECK(ds41::m192_fast::fold_startup_agreement(base_d, 0u) == base_d);
        CHECK(ds41::m192_fast::fold_startup_agreement(base_d, ds41::m192_fast::parse("0")) == base_d);
        // Unset, empty, "1" and "94" are one setting, on since v0.15.0: ranks may mix them, but not with "0".
        CHECK(ds41::m192_fast::fold_startup_agreement(base_d, ds41::m192_fast::parse(nullptr)) != base_d);
        for (const char* v : {"", "1", "94"})
            CHECK(ds41::m192_fast::fold_startup_agreement(base_d, ds41::m192_fast::parse(v)) ==
                  ds41::m192_fast::fold_startup_agreement(base_d, ds41::m192_fast::parse(nullptr)));
        for (unsigned mask : {2u, 4u, 32u, 64u, 128u, static_cast<unsigned>(ds41::m192_fast::kAll),
                              static_cast<unsigned>(ds41::m192_fast::kKnown)}) {
            auto c_m192 = make_cluster(true);
            for (auto& r : c_m192) r.binary_digest_u64 = ds41::m192_fast::fold_startup_agreement(base_d, mask);
            CHECK(ds41::verify_cluster_agreement(c_m192.data(), 4, &err));
            c_m192[2].binary_digest_u64 = base_d;
            assert_fails_with(c_m192, "rank 2", "binary_digest_u64");
            c_m192[2].binary_digest_u64 = ds41::m192_fast::fold_startup_agreement(base_d, mask ^ 8u);
            assert_fails_with(c_m192, "rank 2", "binary_digest_u64");
        }
        auto c_dense = make_cluster(true);
        for (auto& r : c_dense) r.binary_digest_u64 = g16_d;
        c_dense[2].binary_digest_u64 = g16_dense_d;
        assert_fails_with(c_dense, "rank 2", "binary_digest_u64");

        // C=1 adaptive depth + PLD startup agreement folding: 0ULL leaves base untouched, non-zero fails closed.
        CHECK(ds41::fold_c1_adapt_startup_agreement(base_d, 0ULL) == base_d);
        const uint64_t c1_on = ds41::fold_c1_adapt_startup_agreement(base_d, 0x4331414450543031ULL);
        CHECK(c1_on != base_d);
        auto c_c1 = make_cluster(true);
        for (auto& r : c_c1) r.binary_digest_u64 = c1_on;
        CHECK(ds41::verify_cluster_agreement(c_c1.data(), 4, &err));
        c_c1[1].binary_digest_u64 = base_d;
        assert_fails_with(c_c1, "rank 1", "binary_digest_u64");

        // v0.13.0 speculation defaults: each one is in the digest, so a rank that runs with one of
        // them at 0 is named at startup. All four at 0 give the v0.12.0 digest.
        {
            const char* const names[] = {"DS41_C1_OPT_TREE", "DS41_DSPARK_C8_ADAPT_BLK", "DS41_DSPARK_C2_ADAPT_K7",
                                         "DS41_DSPARK_K7_PROTECT_MASK"};
            const auto digest = [&] {
                uint64_t d = ds41::conc_unify::fold_startup_agreement(
                    base_d, ds41::conc_unify::startup_tag(ds41::conc_unify::EffectiveConfig::from_env()));
                d ^= ds41::c1::OptTreeConfig::from_env().digest_u64();
                return ds41::predraft_p27d::fold_dspark_k7_protect_agreement(
                    d, ds41::predraft_p27d::env_dspark_k7_protect_mask());
            };
            for (const char* n : names) unsetenv(n);
            const uint64_t shipped = digest();
            for (const char* n : names) {
                setenv(n, "1", 1);
                CHECK(digest() == shipped);
                setenv(n, "0", 1);
                auto c_spec = make_cluster(true);
                for (auto& r : c_spec) r.binary_digest_u64 = shipped;
                CHECK(ds41::verify_cluster_agreement(c_spec.data(), 4, &err));
                c_spec[3].binary_digest_u64 = digest();
                assert_fails_with(c_spec, "rank 3", "binary_digest_u64");
                unsetenv(n);
            }
            for (const char* n : names) setenv(n, "0", 1);
            CHECK(digest() == ds41::conc_unify::fold_startup_agreement(base_d, 0x9B2B4AF86936419DULL));
            for (const char* n : names) unsetenv(n);
        }

        // DS41_PREFILL_SRTF / DS41_C64_COPY_ONLY: each combination has its own digest, and one rank
        // with another value of either is named.
        uint64_t sched_d[4];
        for (int i = 0; i < 4; ++i) {
            sched_d[i] = ds41::fold_scheduler_startup_agreement(base_d, (i & 1) != 0, (i & 2) != 0);
            CHECK(sched_d[i] != base_d);
            for (int j = 0; j < i; ++j) CHECK(sched_d[i] != sched_d[j]);
        }
        for (int other = 0; other < 3; ++other) {
            auto c_sched = make_cluster(true);
            for (auto& r : c_sched) r.binary_digest_u64 = sched_d[3];
            CHECK(ds41::verify_cluster_agreement(c_sched.data(), 4, &err));
            c_sched[2].binary_digest_u64 = sched_d[other];
            assert_fails_with(c_sched, "rank 2", "binary_digest_u64");
        }

        // DecodeGraphKey distinguishes LM-head PDL bit (0x40 in short_idx_skip) on Full/SegC, shares SegA/SegB
        ds41::runtime::DecodeGraphKey g0{}, g1{};
        g0.M = 6; g0.do_head = 1; g0.generation = 1; g0.short_idx_skip = 0x08u;
        g1 = g0; g1.short_idx_skip |= 0x40u;
        CHECK(!(g0 == g1));
        ds41::runtime::DecodeGraphKeyHash gh{};
        CHECK(gh(g0) != gh(g1));
        CHECK(ds41::runtime::make_decode_graph_segment_key(g0, ds41::runtime::kDecodeGraphSegmentA, 0) ==
              ds41::runtime::make_decode_graph_segment_key(g1, ds41::runtime::kDecodeGraphSegmentA, 0));
        CHECK(ds41::runtime::make_decode_graph_segment_key(g0, ds41::runtime::kDecodeGraphSegmentB, 0) ==
              ds41::runtime::make_decode_graph_segment_key(g1, ds41::runtime::kDecodeGraphSegmentB, 0));
        CHECK(!(ds41::runtime::make_decode_graph_segment_key(g0, ds41::runtime::kDecodeGraphSegmentC, 0) ==
                ds41::runtime::make_decode_graph_segment_key(g1, ds41::runtime::kDecodeGraphSegmentC, 0)));

        // The g16 head has its own bit (0x80): graphs with the head differ, layer-only segments are shared.
        auto g2 = g0;
        g2.short_idx_skip |= 0x80u;
        CHECK(!(g0 == g2) && !(g1 == g2) && gh(g0) != gh(g2));
        for (const uint8_t seg : {ds41::runtime::kDecodeGraphSegmentA, ds41::runtime::kDecodeGraphSegmentB}) {
            CHECK(ds41::runtime::make_decode_graph_segment_key(g0, seg, 0) == ds41::runtime::make_decode_graph_segment_key(g2, seg, 0));
        }
        CHECK(!(ds41::runtime::make_decode_graph_segment_key(g0, ds41::runtime::kDecodeGraphSegmentC, 0) ==
                ds41::runtime::make_decode_graph_segment_key(g2, ds41::runtime::kDecodeGraphSegmentC, 0)));
        ++g_tests_run;
    }

    // 19. cuBLASLt StartupAgreement folding: every field mutation fails closed (including disabled vs unavailable)
    {
        auto compose_clt_digest = [](uint64_t base_digest, const ds41::prefill_sb::CublasLtStartupState& st) -> uint64_t {
            const uint64_t tag = ds41::prefill_sb::fold_cublaslt_startup_agreement(14695981039346656037ULL, st);
            uint64_t h = base_digest;
            const auto* p = reinterpret_cast<const uint8_t*>(&tag);
            for (size_t i = 0; i < sizeof(tag); ++i) {
                h ^= static_cast<uint64_t>(p[i]);
                h *= 1099511628211ULL;
            }
            return h;
        };

        constexpr uint64_t base_d = 0xCAFEBABE12345678ULL;
        ds41::prefill_sb::CublasLtStartupState s130{};
        s130.requested = 1u;
        s130.available = 1u;
        s130.cublaslt_version = 130101u;

        const uint64_t d130 = compose_clt_digest(base_d, s130);

        // Homogeneous 13.11.0.59 cluster passes
        {
            auto s135 = s130;
            s135.cublaslt_version = 131100u;
            const uint64_t d135 = compose_clt_digest(base_d, s135);
            CHECK(d135 != d130);
            auto c = make_cluster(true);
            for (auto& r : c) r.binary_digest_u64 = d135;
            std::string err;
            CHECK(ds41::verify_cluster_agreement(c.data(), 4, &err));
        }

        // Disabled (requested=0, available=0) vs unavailable (requested=1, available=0) must reject!
        {
            auto s_dis = s130; s_dis.requested = 0u; s_dis.available = 0u; s_dis.cublaslt_version = 0u;
            auto s_unav = s130; s_unav.requested = 1u; s_unav.available = 0u; s_unav.cublaslt_version = 0u;
            const uint64_t d_dis = compose_clt_digest(base_d, s_dis);
            const uint64_t d_unav = compose_clt_digest(base_d, s_unav);
            CHECK(d_dis != d_unav);
            auto c = make_cluster(true);
            for (auto& r : c) r.binary_digest_u64 = d_dis;
            c[2].binary_digest_u64 = d_unav;
            assert_fails_with(c, "rank 2", "binary_digest_u64");
        }

        // Independent single-field mutations must ALL reject across 4 ranks
        auto check_mutation_rejects = [&](auto mutate_fn, int bad_rank) {
            auto sm = s130;
            mutate_fn(sm);
            const uint64_t dm = compose_clt_digest(base_d, sm);
            CHECK(dm != d130);
            auto c = make_cluster(true);
            for (auto& r : c) r.binary_digest_u64 = d130;
            c[bad_rank].binary_digest_u64 = dm;
            const std::string exp_rank = "rank " + std::to_string(bad_rank);
            assert_fails_with(c, exp_rank.c_str(), "binary_digest_u64");
        };
        check_mutation_rejects([](auto& s) { s.cublaslt_version = 131100u; }, 2);
        check_mutation_rejects([](auto& s) { s.available = 0u; }, 1);
        check_mutation_rejects([](auto& s) { s.available = 0u; s.cublaslt_version = 0u; }, 1);
        check_mutation_rejects([](auto& s) { s.policy = static_cast<uint8_t>(ds41::prefill_sb::RowSplitPolicy::kForceMinK); }, 3);
        check_mutation_rejects([](auto& s) { s.enable_fp32_out = 0u; }, 1);
        check_mutation_rejects([](auto& s) { s.allow_k32_align = 0u; }, 2);
        check_mutation_rejects([](auto& s) { s.row_split_mxfp8 = 2048; }, 3);
        check_mutation_rejects([](auto& s) { s.row_split_bf16 = 1024; }, 1);
        check_mutation_rejects([](auto& s) { s.min_m = 4096; }, 2);
        check_mutation_rejects([](auto& s) { s.min_k = 2048; }, 3);
        ++g_tests_run;
    }

    std::printf("PASS: test_startup_agree_host (%d test cases, sizeof(StartupAgreement)=%zu)\n",
                g_tests_run, sizeof(ds41::StartupAgreement));
    return 0;
}
