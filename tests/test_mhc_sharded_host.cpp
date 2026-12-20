// tests/test_mhc_sharded_host.cpp — Host tests for DS41_MHC_SHARDED (3-group
// quarter-sharded Attention + FFN mHC, 288 B/row/rank) and DS41_GRAPH_NODE_PRIO.
#include "ds41_mhc_behind_ar.hpp"
#include "ds41_mhc_sharded.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,    \
                         (msg));                                              \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

void test_partition_and_alignment() {
    namespace sh = ds41::mhc_sharded;
    int seen[sh::kSplits] = {};
    for (int r = 0; r < ds41::kWorldSize; ++r) {
        int rank_total = 0;
        for (int g = 0; g < sh::kGroupsPerRank; ++g) {
            const int lbeg = sh::rank_group_local_begin(r, g);
            const int lcnt = sh::rank_group_split_count(r, g);
            CHECK(lcnt == 2 || lcnt == 4, "group split count is 2 or 4");
            rank_total += lcnt;
            for (int p = 0; p < lcnt; ++p) {
                const int lsk = lbeg + p;
                CHECK(sh::rank_group_for_local_split(r, lsk) == g, "group mapping inverse matches");
                const int gsk = sh::rank_split_begin(r) + lsk;
                CHECK(gsk >= 0 && gsk < sh::kSplits, "global split in range");
                ++seen[gsk];
            }
        }
        CHECK(rank_total == sh::kSplitsPerRank, "every rank owns exactly 10 splits (zero skew)");
    }
    for (int s = 0; s < sh::kSplits; ++s) {
        CHECK(seen[s] == 1, "each split owned by exactly one rank");
    }
    for (int m = 1; m <= sh::kMaxRows; ++m) {
        const size_t row_bytes = static_cast<size_t>(m) * sh::kPayloadBytesPerRow;
        CHECK((row_bytes & 31u) == 0u, "per-rank payload bytes 32B aligned for every M=1..8");
    }
}

void test_bit_exact_reduction() {
    namespace sh = ds41::mhc_sharded;
    std::mt19937 rng(20261220u);
    std::uniform_real_distribution<float> dist(-3.5f, 3.5f);
    std::uniform_int_distribution<int> exp_dist(-12, 12);

    for (int trial = 0; trial < 1000; ++trial) {
        float s[sh::kSplits];
        for (int i = 0; i < sh::kSplits; ++i) {
            if (trial == 0) {
                s[i] = (i & 1) ? -0.0f : 0.0f;
            } else if (trial == 1) {
                s[i] = std::ldexp(dist(rng), exp_dist(rng));
            } else {
                s[i] = dist(rng) * std::ldexp(1.0f, (trial % 7 == 0) ? exp_dist(rng) : 0);
            }
        }

        // Reference: dev_mhc_split_sinkhorn_warp16<40, true> exact order.
        float ref = 0.0f;
        for (int k = 0; k < 10; ++k) {
            const float g = (s[4 * k + 0] + s[4 * k + 1]) + (s[4 * k + 2] + s[4 * k + 3]);
            ref += g;
        }

        // Sharded: each rank compresses its 10 splits into 3 slots.
        float r_slots[4][3] = {};
        for (int r = 0; r < 4; ++r) {
            const int base = sh::rank_split_begin(r);
            for (int g = 0; g < 3; ++g) {
                const int lb = sh::rank_group_local_begin(r, g);
                const int lc = sh::rank_group_split_count(r, g);
                const float lo = s[base + lb + 0] + s[base + lb + 1];
                if (lc == 2) {
                    r_slots[r][g] = lo;
                } else {
                    const float hi = s[base + lb + 2] + s[base + lb + 3];
                    r_slots[r][g] = lo + hi;
                }
            }
        }
        const float got = sh::reduce_rank_groups_to_f32(r_slots[0], r_slots[1], r_slots[2], r_slots[3]);
        uint32_t u_ref = 0u, u_got = 0u;
        std::memcpy(&u_ref, &ref, sizeof(u_ref));
        std::memcpy(&u_got, &got, sizeof(u_got));
        CHECK(u_ref == u_got, "3-group quarter reduction is 0-ULP bit-identical to split40");
    }
}

void test_env_parsers_and_priorities() {
    namespace mbar = ds41::mhc_behind_ar;
    namespace sh   = ds41::mhc_sharded;

    // Graph node priority parser
    CHECK(!mbar::parse_graph_node_prio(nullptr), "graph prio unset -> off");
    CHECK(!mbar::parse_graph_node_prio(""), "graph prio empty -> off");
    CHECK(!mbar::parse_graph_node_prio("0"), "graph prio 0 -> off");
    CHECK(mbar::parse_graph_node_prio("1"), "graph prio 1 -> on");
    CHECK(!mbar::parse_graph_node_prio("2"), "graph prio 2 -> off");
    CHECK(!mbar::parse_graph_node_prio("1 "), "graph prio '1 ' -> off");

    // Aux stream priority parser
    CHECK(!mbar::parse_aux_stream_low_prio(nullptr), "aux prio unset -> high");
    CHECK(!mbar::parse_aux_stream_low_prio("high"), "aux prio high -> high");
    CHECK(mbar::parse_aux_stream_low_prio("low"), "aux prio low -> low");

    // Stream priority resolution on GB10 (least=0, greatest=-5)
    {
        const auto p_off = mbar::resolve_stream_priorities(0, -5, /*node_prio=*/false, false, false);
        CHECK(p_off.main_prio == 0 && p_off.mhc_prio == -5 && p_off.aux_prio == -5,
              "node_prio=0 keeps main=0, side=-5");

        const auto p_hi = mbar::resolve_stream_priorities(0, -5, /*node_prio=*/true, false, false);
        CHECK(p_hi.main_prio == -2 && p_hi.mhc_prio == -5 && p_hi.aux_prio == -5,
              "node_prio=1 sets main=-2 strictly between -5 and 0");
        CHECK(p_hi.mhc_prio < p_hi.main_prio && p_hi.main_prio < 0,
              "high side stream < main < low");

        const auto p_lo = mbar::resolve_stream_priorities(0, -5, /*node_prio=*/true, true, true);
        CHECK(p_lo.main_prio == -2 && p_lo.mhc_prio == 0 && p_lo.aux_prio == 0,
              "node_prio=1 with low side/aux keeps main higher priority than side/aux");
        CHECK(p_lo.main_prio < p_lo.mhc_prio && p_lo.main_prio < p_lo.aux_prio,
              "main < low mhc/aux");

        const auto p_flat = mbar::resolve_stream_priorities(0, 0, /*node_prio=*/true, true, false);
        CHECK(p_flat.main_prio == 0 && p_flat.mhc_prio == 0 && p_flat.aux_prio == 0,
              "flat priority range resolves to 0");
    }

    // DS41_MHC_SHARDED parser
    CHECK(sh::parse_mhc_sharded(nullptr) == sh::MhcShardMode::kOff, "sharded unset -> off");
    CHECK(sh::parse_mhc_sharded("") == sh::MhcShardMode::kOff, "sharded empty -> off");
    CHECK(sh::parse_mhc_sharded("0") == sh::MhcShardMode::kOff, "sharded 0 -> off");
    CHECK(sh::parse_mhc_sharded("1") == sh::MhcShardMode::kBoth, "sharded 1 -> both");
    CHECK(sh::parse_mhc_sharded("2") == sh::MhcShardMode::kAttnOnly, "sharded 2 -> attn");
    CHECK(sh::parse_mhc_sharded("3") == sh::MhcShardMode::kFfnOnly, "sharded 3 -> ffn");
    CHECK(sh::parse_mhc_sharded("4") == sh::MhcShardMode::kOff, "sharded 4 -> off");
    CHECK(sh::parse_mhc_sharded("1 ") == sh::MhcShardMode::kOff, "sharded '1 ' -> off");
    CHECK(!sh::mhc_sharded_value_recognised("4"), "4 not recognised");
    CHECK(sh::mhc_sharded_value_recognised("1"), "1 recognised");
    CHECK(sh::shard_attn_enabled(sh::MhcShardMode::kBoth) && sh::shard_ffn_enabled(sh::MhcShardMode::kBoth),
          "mode 1 enables both");
    CHECK(sh::shard_attn_enabled(sh::MhcShardMode::kAttnOnly) && !sh::shard_ffn_enabled(sh::MhcShardMode::kAttnOnly),
          "mode 2 enables attn only");
    CHECK(!sh::shard_attn_enabled(sh::MhcShardMode::kFfnOnly) && sh::shard_ffn_enabled(sh::MhcShardMode::kFfnOnly),
          "mode 3 enables ffn only");
}

void test_policy_and_digest() {
    namespace sh = ds41::mhc_sharded;
    sh::ShardPolicyInput ok{};
    ok.enabled      = true;
    ok.binv         = true;
    ok.deferred     = true;
    ok.onthefly_f32 = true;
    ok.p41a_terms   = false;
    ok.paired       = true;
    ok.rows         = 2;
    ok.hidden       = ds41::kHiddenSize;
    ok.world        = ds41::kWorldSize;
    ok.transport_ok = true;
    CHECK(sh::can_shard(ok), "valid decode config eligible");

    auto reject = [&](auto mut, const char* msg) {
        sh::ShardPolicyInput c = ok;
        mut(c);
        CHECK(!sh::can_shard(c), msg);
    };
    reject([](auto& c) { c.enabled = false; }, "disabled rejected");
    reject([](auto& c) { c.binv = false; }, "non-binv rejected");
    reject([](auto& c) { c.deferred = false; }, "non-deferred rejected");
    reject([](auto& c) { c.onthefly_f32 = false; }, "pre-split rejected");
    reject([](auto& c) { c.p41a_terms = true; }, "p41a_terms rejected");
    reject([](auto& c) { c.paired = false; }, "unpaired rejected");
    reject([](auto& c) { c.rows = 0; }, "M=0 rejected");
    reject([](auto& c) { c.rows = 9; }, "M=9 rejected");
    reject([](auto& c) { c.hidden = 4096; }, "H!=5120 rejected");
    reject([](auto& c) { c.world = 1; }, "W!=4 rejected");
    reject([](auto& c) { c.transport_ok = false; }, "no transport rejected");

    // Startup agreement digest
    const uint64_t base = 0x123456789abcdef0ULL;
    const sh::ShardAgreement a_off{sh::MhcShardMode::kOff, true, true, false, true, true};
    const sh::ShardAgreement a_both{sh::MhcShardMode::kBoth, true, true, false, true, true};
    const sh::ShardAgreement a_attn{sh::MhcShardMode::kAttnOnly, true, true, false, true, true};
    const sh::ShardAgreement a_ffn{sh::MhcShardMode::kFfnOnly, true, true, false, true, true};
    const sh::ShardAgreement a_no_otf{sh::MhcShardMode::kBoth, false, true, false, true, true};
    const sh::ShardAgreement a_unp{sh::MhcShardMode::kBoth, true, false, false, true, true};
    const sh::ShardAgreement a_p41{sh::MhcShardMode::kBoth, true, true, true, true, true};
    const sh::ShardAgreement a_no_fused{sh::MhcShardMode::kBoth, true, true, false, false, true};
    const sh::ShardAgreement a_no_tc{sh::MhcShardMode::kBoth, true, true, false, true, false};
    const uint64_t d_off      = sh::fold_startup_agreement(base, a_off);
    const uint64_t d_both     = sh::fold_startup_agreement(base, a_both);
    const uint64_t d_attn     = sh::fold_startup_agreement(base, a_attn);
    const uint64_t d_ffn      = sh::fold_startup_agreement(base, a_ffn);
    const uint64_t d_no_otf   = sh::fold_startup_agreement(base, a_no_otf);
    const uint64_t d_unp      = sh::fold_startup_agreement(base, a_unp);
    const uint64_t d_p41      = sh::fold_startup_agreement(base, a_p41);
    const uint64_t d_no_fused = sh::fold_startup_agreement(base, a_no_fused);
    const uint64_t d_no_tc    = sh::fold_startup_agreement(base, a_no_tc);
    CHECK(d_off == base, "off leaves startup digest unchanged");
    CHECK(d_both != base && d_attn != base && d_ffn != base, "active modes alter digest");
    CHECK(d_both != d_attn && d_both != d_ffn && d_attn != d_ffn, "modes produce distinct digests");
    CHECK(d_both != d_no_otf && d_both != d_unp && d_both != d_p41 &&
          d_both != d_no_fused && d_both != d_no_tc,
          "every wire-eligibility flag alters startup agreement digest");

    // Env agreement obeys DS41_MHC_BEHIND_AR=0 and captures all wire-eligibility flags
    ::setenv("DS41_MHC_SHARDED", "1", 1);
    ::setenv("DS41_MHC_BEHIND_AR", "0", 1);
    CHECK(sh::env_shard_agreement().mode == sh::MhcShardMode::kOff, "BEHIND_AR=0 disables sharded agreement");
    ::setenv("DS41_MHC_BEHIND_AR", "1", 1);
    ::setenv("DS41_MHC_ONTHEFLY_FP32", "0", 1);
    ::setenv("DS41_C1_MHC_PAIRED", "0", 1);
    ::setenv("DS41_DECODE_FUSED", "0", 1);
    ::setenv("DS41_TC_DECODE_GEMV", "0", 1);
    {
        const auto env_a = sh::env_shard_agreement();
        CHECK(env_a.mode == sh::MhcShardMode::kBoth &&
              !env_a.onthefly_f32 && !env_a.paired &&
              !env_a.decode_fused && !env_a.tc_decode_gemv,
              "env_shard_agreement reflects all wire-eligibility env flags");
        CHECK(!sh::env_c1_mhc_paired(), "env_c1_mhc_paired parses 0 -> false");
    }
    ::unsetenv("DS41_MHC_SHARDED");
    ::unsetenv("DS41_MHC_BEHIND_AR");
    ::unsetenv("DS41_MHC_ONTHEFLY_FP32");
    ::unsetenv("DS41_C1_MHC_PAIRED");
    ::unsetenv("DS41_DECODE_FUSED");
    ::unsetenv("DS41_TC_DECODE_GEMV");
    CHECK(sh::env_c1_mhc_paired(), "env_c1_mhc_paired unset -> true");
}

void test_ffn_and_attn_task_protocol() {
    namespace mbar = ds41::mhc_behind_ar;
    enum Stream { kMain = 0, kSide = 1 };
    std::vector<std::string> log;
    mbar::SideStreamOps<Stream> ops{};
    ops.side = kSide;
    ops.fork = [&](Stream m, Stream s) { log.push_back("fork:" + std::to_string(m) + "->" + std::to_string(s)); };
    ops.record_join = [&](Stream s) { log.push_back("rec_join:" + std::to_string(s)); };
    ops.wait_join = [&](Stream c) { log.push_back("wait_join:" + std::to_string(c)); };

    // FFN sharded protocol: arm at FFN entry -> router_shared -> fork at W1W3 ->
    // W1W3 -> join before W2 Direct-MR -> MoE AR callback is no-op!
    {
        log.clear();
        mbar::DeferredMhcTask<Stream> ffn{};
        int ffn_runs = 0;
        ffn.arm_side([&](Stream s) {
            ++ffn_runs;
            log.push_back("ffn_shard_ag_sinkhorn:" + std::to_string(s));
        }, ops);
        log.push_back("router_shared");
        CHECK(ffn.fork_now(kMain), "FFN fork at W1W3 succeeds");
        log.push_back("w1w3");
        ffn.ensure_ran(kMain); // finish_shared() pre-W2 join
        log.push_back("w2_dmr");
        auto cb = ffn.make_callback();
        CHECK(!cb, "callback after pre-W2 join is empty (no duplicate join in MoE AR)");
        ffn.ensure_ran(kMain); // fallback ensure_ran is idempotent no-op
        CHECK(ffn_runs == 1, "FFN sharded runs exactly once");
        CHECK(log.size() == 7 && log[0] == "router_shared" && log[1] == "fork:0->1" &&
              log[2] == "ffn_shard_ag_sinkhorn:1" && log[3] == "rec_join:1" &&
              log[4] == "w1w3" && log[5] == "wait_join:0" && log[6] == "w2_dmr",
              "FFN sharded timeline keeps router_shared clean and joins strictly before W2 Direct-MR");
    }

    // Error path: early return before pre-W2 join still joins forked stream via join_if_forked
    {
        log.clear();
        mbar::DeferredMhcTask<Stream> ffn{};
        ffn.arm_side([&](Stream s) { log.push_back("ffn_work:" + std::to_string(s)); }, ops);
        CHECK(ffn.fork_now(kMain), "fork succeeds");
        ffn.join_if_forked(kMain);
        CHECK(ffn.has_run() && log.back() == "wait_join:0", "guard joins forked task on error return");
    }
}

} // namespace

int main() {
    test_partition_and_alignment();
    test_bit_exact_reduction();
    test_env_parsers_and_priorities();
    test_policy_and_digest();
    test_ffn_and_attn_task_protocol();
    if (g_fail) return 1;
    std::printf("PASS: test_mhc_sharded_host\n");
    return 0;
}
