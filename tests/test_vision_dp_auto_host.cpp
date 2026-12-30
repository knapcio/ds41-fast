// tests/test_vision_dp_auto_host.cpp: automatic idle-cluster Vision DP (`DS41_VISION_DP=auto`)
// coexisting with sliced `DS41_VISION_ASYNC=1` without new env flags.
//
// Verifies:
//   1. Parsing of DS41_VISION_DP: unset / "" / "auto" -> Auto; "1" -> On; "0" / other -> Off.
//   2. Startup eligibility (`effective_mode`): W=2..4 replicated resident packs -> AutoIdle;
//      on-demand weights, TP4/--shard-vision, external rank-0-only --vision-pack, or W=1 -> Off.
//      Explicit DS41_VISION_DP=1 conflicts with TP4; Auto never conflicts with TP4.
//   3. Coexistence with `DS41_VISION_ASYNC`: AutoIdle keeps async vision ON (`mode_suppresses_async == false`),
//      while explicit AlwaysOn suppresses auto async vision (`mode_suppresses_async == true`).
//   4. Per-request dispatch (`should_use_dp_for_request`):
//        - 0 active streams + >= 2 uncached images (within wire limits) -> selects DP;
//        - >= 1 active streams + >= 2 uncached images in AutoIdle -> keeps sliced async vision (no DP);
//        - 1 uncached image -> never triggers unnecessary DP broadcast (even when idle or AlwaysOn);
//        - > kVisionMaxNewImages or > kVisionMaxTokensPerReq -> falls back cleanly (never violates wire limits);
//        - Explicit DS41_VISION_DP=0 -> never DP; explicit DS41_VISION_DP=1 -> DP even with active streams.
//   5. `StartupAgreement`: Off / AutoIdle / AlwaysOn produce distinct digests across W=2..4;
//      all-rank agreement passes and any single-rank mismatch fails closed.
//   6. Source wiring pins across `14_c_api.cuh`, `11_worker_step.cuh`, `ds41_fast.h`, `front/src/main.rs`.
//
// Host-only (pure C++17, no CUDA).
#include "ds41_config.h"
#include "ds41_fast.h"
#include "ds41_startup_agree.hpp"
#include "ds41_tp_layout.hpp"
#include "ds41_vision_dp.hpp"
#include "ds41_vision_job.hpp"

#include <arpa/inet.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

static int g_checks = 0;
#define CHECK(cond)                                                               \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

namespace dp = ds41::vision_dp;
namespace vj = ds41::vision_job;

static std::string read_file_text(const char* path) {
    std::ifstream ifs(path);
    CHECK(ifs.good());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static void test_env_parsing() {
    using dp::Setting;
    CHECK(dp::setting_from_str(nullptr) == Setting::Auto);
    CHECK(dp::setting_from_str("") == Setting::Auto);
    CHECK(dp::setting_from_str("auto") == Setting::Auto);
    CHECK(dp::setting_from_str("1") == Setting::On);
    for (const char* off : {"0", "false", "off", "true", "2", " 1", "AUTO"}) {
        CHECK(dp::setting_from_str(off) == Setting::Off);
    }

    ::unsetenv("DS41_VISION_DP");
    CHECK(dp::env_setting() == Setting::Auto);
    CHECK(!dp::env_enabled()); // legacy strict "1" helper preserved

    ::setenv("DS41_VISION_DP", "auto", 1);
    CHECK(dp::env_setting() == Setting::Auto);
    CHECK(!dp::env_enabled());

    ::setenv("DS41_VISION_DP", "0", 1);
    CHECK(dp::env_setting() == Setting::Off);
    CHECK(!dp::env_enabled());

    ::setenv("DS41_VISION_DP", "1", 1);
    CHECK(dp::env_setting() == Setting::On);
    CHECK(dp::env_enabled());

    ::unsetenv("DS41_VISION_DP");
}

static void test_startup_mode_and_async_coexistence() {
    using dp::Mode;
    using dp::Setting;

    // Conflicts with TP4 / --shard-vision: only explicit On conflicts, Auto gracefully disables DP.
    CHECK(dp::conflicts_with_tp(Setting::On, true));
    CHECK(!dp::conflicts_with_tp(Setting::On, false));
    CHECK(!dp::conflicts_with_tp(Setting::Auto, true));
    CHECK(!dp::conflicts_with_tp(Setting::Off, true));

    for (uint32_t world = 0u; world <= 6u; ++world) {
        const bool auto_w  = (world == 2u || world == 4u); // W=3 ring3 stays opt-in
        CHECK(dp::auto_world_supported(world) == auto_w);
        for (const bool tp : {false, true}) {
            for (const bool on_demand : {false, true}) {
                for (const bool repl : {false, true}) {
                    for (const bool ext : {false, true}) {
                        for (const bool headroom : {false, true}) {
                            for (const bool ring4 : {false, true}) {
                                for (const bool wired : {false, true}) {
                                    const bool elig = dp::auto_rank_eligible(
                                        true, tp, on_demand, repl, ext, headroom, world, ring4, wired);
                                    const bool want_auto =
                                        auto_w && !tp && !on_demand && repl && !ext && headroom &&
                                        (!ring4 || wired);
                                    CHECK(elig == want_auto);
                                    // Off always gives Mode::Off.
                                    CHECK(dp::effective_mode(Setting::Off, tp, on_demand, elig, world) == Mode::Off);
                                    // Explicit On matches legacy dp::effective(true, tp, on_demand, world),
                                    // including W=3 and unverified/wired switchless ring4!
                                    const Mode m_on = dp::effective_mode(Setting::On, tp, on_demand, elig, world);
                                    const bool legacy_on = dp::effective(true, tp, on_demand, world);
                                    CHECK(m_on == (legacy_on ? Mode::AlwaysOn : Mode::Off));
                                    // Auto requires W in {2,4}, (!ring4 || wired), replicated resident weights,
                                    // no external pack, and headroom.
                                    const Mode m_auto = dp::effective_mode(Setting::Auto, tp, on_demand, elig, world);
                                    CHECK(m_auto == (want_auto ? Mode::AutoIdle : Mode::Off));
                                    CHECK(dp::mode_active(m_auto) == want_auto);
                                    CHECK(!dp::mode_suppresses_async(m_auto));
                                    CHECK(dp::mode_suppresses_async(m_on) == legacy_on);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // W=3 stays Off in Auto mode even if wired_fabric=true (still explicit opt-in DS41_VISION_DP=1).
    CHECK(!dp::auto_rank_eligible(true, false, false, true, false, true, 3u, false, true));
    CHECK(dp::effective_mode(Setting::Auto, false, false, true, 3u) == Mode::Off);
    CHECK(dp::effective_mode(Setting::On, false, false, false, 3u) == Mode::AlwaysOn);
    // Switchless ring4: unverified -> Auto stays Off; wired-fabric verified -> Auto resolves to AutoIdle!
    CHECK(!dp::auto_rank_eligible(true, false, false, true, false, true, 4u, /*switchless_ring4=*/true, /*ring4_wired_fabric=*/false));
    CHECK(dp::auto_rank_eligible(true, false, false, true, false, true, 4u, /*switchless_ring4=*/true, /*ring4_wired_fabric=*/true));
    CHECK(dp::effective_mode(Setting::Auto, false, false,
                             dp::auto_rank_eligible(true, false, false, true, false, true, 4u, true, false), 4u) == Mode::Off);
    CHECK(dp::effective_mode(Setting::Auto, false, false,
                             dp::auto_rank_eligible(true, false, false, true, false, true, 4u, true, true), 4u) == Mode::AutoIdle);
    CHECK(dp::effective_mode(Setting::On, false, false, false, 4u) == Mode::AlwaysOn);

    // Coexistence with DS41_VISION_ASYNC:
    // On W=4 with replicated resident weights (default): AutoIdle + DS41_VISION_ASYNC are BOTH active!
    const Mode m4_auto = dp::effective_mode(Setting::Auto, false, false, true, 4u);
    CHECK(m4_auto == Mode::AutoIdle);
    const bool def4 = ds41::tp::tp_feature_policy(4).picture_defaults;
    CHECK(def4);
    CHECK(vj::effective(vj::Setting::Auto, def4, true, false, dp::mode_suppresses_async(m4_auto)));

    // Explicit DS41_VISION_DP=1 disables auto DS41_VISION_ASYNC (legacy behavior preserved),
    // while explicit DS41_VISION_ASYNC=1 still takes precedence.
    const Mode m4_on = dp::effective_mode(Setting::On, false, false, true, 4u);
    CHECK(m4_on == Mode::AlwaysOn);
    CHECK(!vj::effective(vj::Setting::Auto, def4, true, false, dp::mode_suppresses_async(m4_on)));
    CHECK(vj::effective(vj::Setting::On, def4, true, false, dp::mode_suppresses_async(m4_on)));

    // On W=2 with default lazy vision offload (on_demand=true): DP is Off, async vision stays ON.
    const Mode m2_lazy = dp::effective_mode(Setting::Auto, false, true, false, 2u);
    CHECK(m2_lazy == Mode::Off);
    CHECK(vj::effective(vj::Setting::Auto, ds41::tp::tp_feature_policy(2).picture_defaults,
                        true, false, dp::mode_suppresses_async(m2_lazy)));

    // On W=2 with DS41_TP2_VISION_OFFLOAD=0 (on_demand=false, replicated, headroom ok): AutoIdle + async BOTH active.
    const Mode m2_res = dp::effective_mode(Setting::Auto, false, false, true, 2u);
    CHECK(m2_res == Mode::AutoIdle);
    CHECK(vj::effective(vj::Setting::Auto, ds41::tp::tp_feature_policy(2).picture_defaults,
                        true, false, dp::mode_suppresses_async(m2_res)));
}

// Simulates two-step `agree_on_smallest` (prefill chunk + vision dp auto) across ranks,
// verifying asymmetric per-rank eligibility (`--vision-pack` on rank 0 only, tight worker headroom,
// and W=3) produces identical StartupAgreement digests AND preserves `DS41_LINK_GUARD`.
static void test_asymmetric_cluster_agreement_and_link_guard() {
    using dp::Mode;
    using dp::Setting;
    constexpr uint64_t kBase = 0x55AA123499887766ULL;
    constexpr size_t kMinFree = 3072u;

    struct RankInput {
        bool vision_enabled = true;
        bool pack_replicated = true;
        bool explicit_external_pack = false;
        bool avail_known = true;
        size_t avail_mib = 8192u;
        bool switchless_ring4 = false;
        bool ring4_wired_fabric = false;
        bool want_guard = true;
        Setting setting = Setting::Auto;
    };

    auto run_cluster = [&](const std::vector<RankInput>& inputs,
                           Mode expected_mode, int expected_smallest_rank,
                           bool expected_link_guard, bool expect_agree_ok) {
        const uint32_t world = static_cast<uint32_t>(inputs.size());
        // Simulate two consecutive `agree_on_smallest` calls preserving `want_guard` as in 14_c_api.cuh.
        auto sim_agree = [&](const std::vector<int32_t>& vals, int& out_smallest_rank, bool& out_guard) -> int32_t {
            int32_t agreed = vals[0];
            out_smallest_rank = 0;
            bool guard = inputs[0].want_guard;
            for (uint32_t r = 1u; r < world; ++r) {
                if (!inputs[r].want_guard) guard = false;
                if (vals[r] < agreed) {
                    agreed = vals[r];
                    out_smallest_rank = static_cast<int>(r);
                }
            }
            out_guard = guard;
            return agreed;
        };

        // Call 1: prefill chunk
        std::vector<int32_t> chunks(world, 16384);
        int chunk_rank = 0;
        bool guard_after_1 = false;
        (void)sim_agree(chunks, chunk_rank, guard_after_1);

        // Call 2: vision dp auto eligibility (passing `want_guard` again!)
        std::vector<int32_t> auto_votes(world, 0);
        for (uint32_t r = 0u; r < world; ++r) {
            const auto& in = inputs[r];
            const bool hr = dp::auto_headroom_ok(r, in.avail_known, in.avail_mib, kMinFree);
            auto_votes[r] = dp::auto_rank_eligible(
                in.vision_enabled, false, false, in.pack_replicated, in.explicit_external_pack,
                hr, world, in.switchless_ring4, in.ring4_wired_fabric) ? 1 : 0;
        }
        int auto_rank = 0;
        bool guard_after_2 = false;
        const int32_t agreed_auto = sim_agree(auto_votes, auto_rank, guard_after_2);
        CHECK(auto_rank == expected_smallest_rank);
        CHECK(guard_after_1 == expected_link_guard);
        CHECK(guard_after_2 == expected_link_guard);

        std::vector<ds41::StartupAgreement> ranks(world);
        for (uint32_t r = 0u; r < world; ++r) {
            const auto& in = inputs[r];
            const Mode mode = in.vision_enabled
                ? dp::effective_mode(in.setting, false, false, agreed_auto != 0, world)
                : Mode::Off;
            if (expect_agree_ok) CHECK(mode == expected_mode);
            std::memset(&ranks[r], 0, sizeof(ranks[r]));
            ranks[r].abi_version = DS41_ABI_VERSION;
            ranks[r].world_size = world;
            ranks[r].max_slots = 64u;
            ranks[r].max_graph_m = 96u;
            ranks[r].max_model_len = ranks[r].kv_pool_tokens = 524288u;
            ranks[r].flags = ds41::STARTUP_FLAG_EMBED_REPLICATED;
            ranks[r].engram_meta_digest = ranks[r].pack_digest_u64 = ranks[r].engram_digest_u64 = 0xABCDEF0123456789ULL;
            ranks[r].binary_digest_u64 = dp::fold_startup_agreement(kBase, mode, world);
        }
        std::string err;
        const bool ok = ds41::verify_cluster_agreement(ranks.data(), static_cast<int>(world), &err);
        CHECK(ok == expect_agree_ok);
    };

    // 1. Asymmetric `--vision-pack` passed ONLY to rank 0 (cluster_start.sh behavior):
    //    rank 0 has external pack (layout None), workers 1..3 have replicated packs ->
    //    ALL 4 ranks cleanly agree on Mode::Off with matching StartupAgreement digests!
    {
        std::vector<RankInput> r(4);
        r[0].pack_replicated = false;
        r[0].explicit_external_pack = true;
        run_cluster(r, Mode::Off, /*smallest_rank=*/0, /*link_guard=*/true, /*agree_ok=*/true);
    }

    // 2. Asymmetric worker headroom: worker 2 is 1 MiB below floor + kAutoWorkerHeadroomMib ->
    //    ALL 4 ranks cleanly agree on Mode::Off (worker 2 skips 211.3 MiB workspace) and pass agreement!
    {
        std::vector<RankInput> r(4);
        r[2].avail_mib = kMinFree + dp::kAutoWorkerHeadroomMib - 1u;
        run_cluster(r, Mode::Off, /*smallest_rank=*/2, /*link_guard=*/true, /*agree_ok=*/true);
    }

    // 3. Unknown /proc/meminfo on worker 1 -> fails closed to Mode::Off across all 4 ranks!
    {
        std::vector<RankInput> r(4);
        r[1].avail_known = false;
        run_cluster(r, Mode::Off, /*smallest_rank=*/1, /*link_guard=*/true, /*agree_ok=*/true);
    }

    // 4. Exact headroom boundary on workers (min_free + 512 MiB) + tight rank 0 (rank 0 already
    //    reserves workspace for --vision anyway) -> ALL 4 ranks agree on Mode::AutoIdle!
    {
        std::vector<RankInput> r(4);
        r[0].avail_mib = kMinFree; // rank 0 already pays for its own vision workspace
        for (size_t i = 1; i < 4; ++i) r[i].avail_mib = kMinFree + dp::kAutoWorkerHeadroomMib;
        run_cluster(r, Mode::AutoIdle, /*smallest_rank=*/0, /*link_guard=*/true, /*agree_ok=*/true);
    }

    // 5. Mixed DS41_LINK_GUARD (worker 3 off) -> link_guard stays false across both exchanges.
    {
        std::vector<RankInput> r(4);
        r[3].want_guard = false;
        run_cluster(r, Mode::AutoIdle, /*smallest_rank=*/0, /*link_guard=*/false, /*agree_ok=*/true);
    }

    // 6. W=3 with all ranks Auto + replicated + ample RAM -> resolves to Mode::Off on all 3 ranks!
    {
        std::vector<RankInput> r(3);
        run_cluster(r, Mode::Off, /*smallest_rank=*/0, /*link_guard=*/true, /*agree_ok=*/true);
    }

    // 7. 4-node switchless cable ring (ring4):
    //    a) Unverified routes -> Auto stays Off on all 4 ranks (DS41_PEERS TCP may cross LAN/Wi-Fi);
    //       explicit DS41_VISION_DP=1 still enables AlwaysOn.
    //    b) All 4 ranks verify wired fabric -> Auto resolves to AutoIdle (idle DP + busy ASYNC)
    //       while preserving DS41_LINK_GUARD!
    //    c) ANY 1 of 4 ranks fails wired-fabric verification -> Auto fails closed to Off on ALL 4 ranks!
    {
        std::vector<RankInput> r(4);
        for (auto& rank : r) { rank.switchless_ring4 = true; rank.ring4_wired_fabric = false; }
        run_cluster(r, Mode::Off, /*smallest_rank=*/0, /*link_guard=*/true, /*agree_ok=*/true);
        for (auto& rank : r) rank.setting = Setting::On;
        run_cluster(r, Mode::AlwaysOn, /*smallest_rank=*/0, /*link_guard=*/true, /*agree_ok=*/true);
    }
    {
        std::vector<RankInput> r(4);
        for (auto& rank : r) { rank.switchless_ring4 = true; rank.ring4_wired_fabric = true; }
        run_cluster(r, Mode::AutoIdle, /*smallest_rank=*/0, /*link_guard=*/true, /*agree_ok=*/true);
        // Verify AutoIdle on wired ring4 still keeps DS41_VISION_ASYNC active for busy clusters.
        CHECK(!dp::mode_suppresses_async(Mode::AutoIdle));
        CHECK(vj::effective(vj::Setting::Auto, ds41::tp::tp_feature_policy(4).picture_defaults,
                            true, false, dp::mode_suppresses_async(Mode::AutoIdle)));
    }
    for (int bad_rank = 0; bad_rank < 4; ++bad_rank) {
        std::vector<RankInput> r(4);
        for (auto& rank : r) { rank.switchless_ring4 = true; rank.ring4_wired_fabric = true; }
        r[static_cast<size_t>(bad_rank)].ring4_wired_fabric = false;
        run_cluster(r, Mode::Off, /*smallest_rank=*/bad_rank, /*link_guard=*/true, /*agree_ok=*/true);
    }

    // 8. Mixed explicit setting on eligible W=4 (rank 0 Auto, worker 1 Off) -> StartupAgreement rejects!
    {
        std::vector<RankInput> r(4);
        r[1].setting = Setting::Off;
        run_cluster(r, Mode::AutoIdle, /*smallest_rank=*/0, /*link_guard=*/true, /*agree_ok=*/false);
    }
}

static void test_per_request_dispatch() {
    using dp::Mode;
    constexpr uint64_t kSmallToks = 4096ULL;
    constexpr uint64_t kMaxToks = ds41::vision::kVisionMaxTokensPerReq;
    constexpr size_t kMaxImgs = ds41::vision::kVisionMaxNewImages;

    for (uint32_t world : {2u, 3u, 4u}) {
        // 1. Idle cluster (0 active decode streams) + >= 2 uncached images -> selects Vision DP!
        CHECK(dp::should_use_dp_for_request(Mode::AutoIdle, world, 2u, kSmallToks, /*active_requests=*/0u));
        CHECK(dp::should_use_dp_for_request(Mode::AutoIdle, world, 4u, kSmallToks, 0u));
        CHECK(dp::should_use_dp_for_request(Mode::AutoIdle, world, kMaxImgs, kMaxToks, 0u));

        // 2. Busy cluster (>= 1 active decode streams) + >= 2 uncached images -> NO DP (keeps sliced async vision)!
        for (size_t active : {size_t(1), size_t(2), size_t(16), size_t(64)}) {
            CHECK(!dp::should_use_dp_for_request(Mode::AutoIdle, world, 2u, kSmallToks, active));
            CHECK(!dp::should_use_dp_for_request(Mode::AutoIdle, world, 8u, kSmallToks, active));
        }

        // 3. Single uncached image (or 0 uncached) -> NEVER triggers unnecessary DP broadcast!
        for (Mode mode : {Mode::Off, Mode::AutoIdle, Mode::AlwaysOn}) {
            for (size_t active : {size_t(0), size_t(1)}) {
                CHECK(!dp::should_use_dp_for_request(mode, world, 0u, 0u, active));
                CHECK(!dp::should_use_dp_for_request(mode, world, 1u, 184u, active));
            }
        }

        // 4. Explicit DS41_VISION_DP=0 (Off) -> never DP.
        CHECK(!dp::should_use_dp_for_request(Mode::Off, world, 4u, kSmallToks, 0u));
        CHECK(!dp::should_use_dp_for_request(Mode::Off, world, 4u, kSmallToks, 3u));

        // 5. Explicit DS41_VISION_DP=1 (AlwaysOn) -> DP for >= 2 images both idle and busy.
        CHECK(dp::should_use_dp_for_request(Mode::AlwaysOn, world, 2u, kSmallToks, 0u));
        CHECK(dp::should_use_dp_for_request(Mode::AlwaysOn, world, 4u, kSmallToks, 5u));

        // 6. Wire limit guard: oversized batch falls back cleanly instead of failing worker validate_batch.
        CHECK(!dp::should_use_dp_for_request(Mode::AutoIdle, world, kMaxImgs + 1u, kSmallToks, 0u));
        CHECK(!dp::should_use_dp_for_request(Mode::AutoIdle, world, 16u, kMaxToks + 1u, 0u));
        CHECK(!dp::should_use_dp_for_request(Mode::AlwaysOn, world, kMaxImgs + 1u, kSmallToks, 0u));
        CHECK(!dp::should_use_dp_for_request(Mode::AlwaysOn, world, 16u, kMaxToks + 1u, 0u));
    }

    // Invalid world sizes (0, 1, 5) never use DP.
    for (uint32_t bad_w : {0u, 1u, 5u}) {
        CHECK(!dp::should_use_dp_for_request(Mode::AutoIdle, bad_w, 4u, kSmallToks, 0u));
        CHECK(!dp::should_use_dp_for_request(Mode::AlwaysOn, bad_w, 4u, kSmallToks, 0u));
    }
}

static void test_startup_agreement() {
    using dp::Mode;
    constexpr uint64_t kBase = 0x1122334455667788ULL;

    for (uint32_t world : {2u, 3u, 4u}) {
        const uint64_t d_off = dp::fold_startup_agreement(kBase, Mode::Off, world);
        const uint64_t d_auto = dp::fold_startup_agreement(kBase, Mode::AutoIdle, world);
        const uint64_t d_on = dp::fold_startup_agreement(kBase, Mode::AlwaysOn, world);

        CHECK(d_off == kBase);
        CHECK(d_off == dp::fold_startup_agreement(kBase, false, world));
        CHECK(d_on == dp::fold_startup_agreement(kBase, true, world));
        CHECK(d_auto != d_off && d_auto != d_on && d_on != d_off);

        // Build symmetric rank agreement tables and verify all-agree passes, any mismatch fails.
        auto make_ranks = [&](uint64_t digest) {
            std::vector<ds41::StartupAgreement> ranks(world);
            for (auto& a : ranks) {
                std::memset(&a, 0, sizeof(a));
                a.abi_version = DS41_ABI_VERSION;
                a.world_size = world;
                a.max_slots = 64u;
                a.max_graph_m = 96u;
                a.max_model_len = a.kv_pool_tokens = 524288u;
                a.flags = ds41::STARTUP_FLAG_EMBED_REPLICATED;
                a.engram_meta_digest = a.pack_digest_u64 = a.engram_digest_u64 = 0xABCDEF0123456789ULL;
                a.binary_digest_u64 = digest;
            }
            return ranks;
        };

        for (uint64_t d : {d_off, d_auto, d_on}) {
            auto ranks = make_ranks(d);
            std::string err;
            CHECK(ds41::verify_cluster_agreement(ranks.data(), static_cast<int>(world), &err));
            CHECK(err.empty());
        }

        // Cross-mode mismatch between rank 0 and any worker must fail closed.
        const uint64_t modes[3] = {d_off, d_auto, d_on};
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                if (a == b) continue;
                auto ranks = make_ranks(modes[a]);
                ranks[world - 1u].binary_digest_u64 = modes[b];
                std::string err;
                CHECK(!ds41::verify_cluster_agreement(ranks.data(), static_cast<int>(world), &err));
                CHECK(err.find("binary_digest_u64") != std::string::npos);
            }
        }
    }

    // Distinct world sizes also yield distinct AutoIdle digests.
    std::set<uint64_t> world_digests;
    for (uint32_t world : {2u, 3u, 4u}) {
        CHECK(world_digests.insert(dp::fold_startup_agreement(kBase, Mode::AutoIdle, world)).second);
    }
}

static void test_ring4_wired_fabric_sysfs_and_relay_agreement() {
    namespace fs = std::filesystem;
    namespace r4f = dp::ring4_fabric;

    auto make_v4 = [](const char* s) {
        struct sockaddr_in sin{};
        sin.sin_family = AF_INET;
        CHECK(::inet_pton(AF_INET, s, &sin.sin_addr) == 1);
        r4f::FabricIp ip{};
        CHECK(r4f::fabric_ip_from_sockaddr(reinterpret_cast<const struct sockaddr*>(&sin), ip));
        return ip;
    };
    auto make_v6 = [](const char* s) {
        struct sockaddr_in6 sin6{};
        sin6.sin6_family = AF_INET6;
        CHECK(::inet_pton(AF_INET6, s, &sin6.sin6_addr) == 1);
        r4f::FabricIp ip{};
        CHECK(r4f::fabric_ip_from_sockaddr(reinterpret_cast<const struct sockaddr*>(&sin6), ip));
        return ip;
    };

    // 1. IP normalization (incl. ::ffff:a.b.c.d unwrap) and loopback/multicast rejection.
    CHECK(r4f::is_routable_fabric_ip(make_v4("198.51.100.1")));
    CHECK(!r4f::is_routable_fabric_ip(make_v4("127.0.0.1")));
    CHECK(!r4f::is_routable_fabric_ip(make_v4("127.1.2.3")));
    CHECK(!r4f::is_routable_fabric_ip(make_v4("0.0.0.0")));
    CHECK(!r4f::is_routable_fabric_ip(make_v4("224.0.0.1")));
    CHECK(!r4f::is_routable_fabric_ip(make_v4("255.255.255.255")));
    CHECK(r4f::is_routable_fabric_ip(make_v6("fd00:1234::1")));
    CHECK(!r4f::is_routable_fabric_ip(make_v6("::1")));
    CHECK(!r4f::is_routable_fabric_ip(make_v6("::")));
    CHECK(!r4f::is_routable_fabric_ip(make_v6("ff02::1")));
    const r4f::FabricIp mapped_ok = make_v6("::ffff:198.51.100.11");
    CHECK(mapped_ok.family == 4u && mapped_ok == make_v4("198.51.100.11"));
    CHECK(r4f::is_routable_fabric_ip(mapped_ok));
    const r4f::FabricIp mapped_lo = make_v6("::ffff:127.0.0.1");
    CHECK(mapped_lo.family == 4u && !r4f::is_routable_fabric_ip(mapped_lo));

    // 2. Sysfs netdev verification against a temporary fake /sys/class/net tree.
    const fs::path tmp_root = fs::temp_directory_path() /
        ("ds41_test_ring4_sysfs_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    struct DirCleanup {
        fs::path p;
        ~DirCleanup() { std::error_code e; fs::remove_all(p, e); }
    } cleanup{tmp_root};

    auto write_text = [](const fs::path& p, const std::string& content) {
        fs::create_directories(p.parent_path());
        std::ofstream ofs(p);
        CHECK(ofs.good());
        ofs << content;
    };
    auto mk_nic = [&](const std::string& name, const std::string& operstate, const std::string& type,
                      const std::string& speed, const std::string& hca, bool wireless = false,
                      bool phy80211 = false) {
        const fs::path base = tmp_root / name;
        write_text(base / "operstate", operstate + "\n");
        write_text(base / "type", type + "\n");
        if (!speed.empty()) write_text(base / "speed", speed + "\n");
        if (!hca.empty()) fs::create_directories(base / "device" / "infiniband" / hca);
        if (wireless) fs::create_directories(base / "wireless");
        if (phy80211) fs::create_directories(base / "phy80211");
    };

    mk_nic("enp1s0f0np0", "up", "1", "200000", "rocep1s0f0");
    mk_nic("enp1s0f1np1", "up", "1", "100000", "rocep1s0f1");
    mk_nic("cx7_down", "down", "1", "200000", "rocep1s0f0");
    mk_nic("cx7_slow10g", "up", "1", "10000", "rocep1s0f0");
    mk_nic("enP7s7_rj45", "up", "1", "10000", "");
    mk_nic("wlan0", "up", "1", "1200", "", /*wireless=*/true);
    mk_nic("wlan1_phy", "up", "1", "200000", "rocep1s0f0", false, /*phy80211=*/true);
    mk_nic("tailscale0", "unknown", "65534", "", "");
    mk_nic("lo", "unknown", "772", "", "");

    // VLAN over ConnectX-7 (depth-1 lower_* pointing to verified RDMA NIC) -> PASS.
    mk_nic("enp1s0f0np0.100", "up", "1", "", "");
    fs::create_directories(tmp_root / "enp1s0f0np0.100" / "lower_enp1s0f0np0");
    // Bond over two ConnectX-7 NICs -> PASS.
    mk_nic("bond_cx7", "up", "1", "", "");
    fs::create_directories(tmp_root / "bond_cx7" / "lower_enp1s0f0np0");
    fs::create_directories(tmp_root / "bond_cx7" / "lower_enp1s0f1np1");
    // Mixed bridge/bond (one CX-7 + one RJ-45) -> FAIL CLOSED.
    mk_nic("br_mixed", "up", "1", "", "");
    fs::create_directories(tmp_root / "br_mixed" / "lower_enp1s0f0np0");
    fs::create_directories(tmp_root / "br_mixed" / "lower_enP7s7_rj45");

    const std::string root_s = tmp_root.string();
    CHECK(r4f::is_wired_rdma_netdev(root_s, "enp1s0f0np0"));
    CHECK(r4f::is_wired_rdma_netdev(root_s, "enp1s0f1np1"));
    CHECK(r4f::is_wired_rdma_netdev(root_s, "enp1s0f0np0.100"));
    CHECK(r4f::is_wired_rdma_netdev(root_s, "bond_cx7"));
    CHECK(!r4f::is_wired_rdma_netdev(root_s, "cx7_down"));
    CHECK(!r4f::is_wired_rdma_netdev(root_s, "cx7_slow10g"));
    CHECK(!r4f::is_wired_rdma_netdev(root_s, "enP7s7_rj45"));
    CHECK(!r4f::is_wired_rdma_netdev(root_s, "wlan0"));
    CHECK(!r4f::is_wired_rdma_netdev(root_s, "wlan1_phy"));
    CHECK(!r4f::is_wired_rdma_netdev(root_s, "tailscale0"));
    CHECK(!r4f::is_wired_rdma_netdev(root_s, "lo"));
    CHECK(!r4f::is_wired_rdma_netdev(root_s, "br_mixed"));
    CHECK(!r4f::is_wired_rdma_netdev(root_s, "nonexistent0"));
    CHECK(!r4f::is_wired_rdma_netdev(root_s, "../etc"));
    CHECK(!r4f::is_wired_rdma_netdev(root_s, ""));

    // 3. 4-rank ring4 relay verification & consensus agreement.
    //    Simulate exact `docs/switchless-ring.md` /30 per-cable ConnectX-7 subnets:
    //      0-1: 198.51.100.1 (R0 p01) <-> 198.51.100.2 (R1 p01)
    //      1-2: 198.51.100.5 (R1 p12) <-> 198.51.100.6 (R2 p12)
    //      2-3: 198.51.100.9 (R2 p23) <-> 198.51.100.10 (R3 p23)
    //      3-0: 198.51.100.13 (R3 p30) <-> 198.51.100.14 (R0 p30)
    //    DS41_PEERS = [r0_p01, r1_p01, r2_p12, r3_p30].
    const auto r0_p01 = make_v4("198.51.100.1");
    const auto r0_p30 = make_v4("198.51.100.14");
    const auto r1_p01 = make_v4("198.51.100.2");
    const auto r1_p12 = make_v4("198.51.100.5");
    const auto r2_p12 = make_v4("198.51.100.6");
    const auto r2_p23 = make_v4("198.51.100.9");
    const auto r3_p23 = make_v4("198.51.100.10");
    const auto r3_p30 = make_v4("198.51.100.13");
    const auto lo_vip = make_v4("203.0.113.11");
    const auto wifi_ip = make_v4("203.0.113.99");

    auto init_ring4_msgs = [&]() {
        std::vector<r4f::Ring4FabricRankMsg> msgs(4);
        for (int r = 0; r < 4; ++r) msgs[static_cast<size_t>(r)].local_ok = 1u;
        msgs[0].wired_ips[msgs[0].num_wired_ips++] = r0_p01;
        msgs[0].wired_ips[msgs[0].num_wired_ips++] = r0_p30;
        msgs[1].wired_ips[msgs[1].num_wired_ips++] = r1_p01;
        msgs[1].wired_ips[msgs[1].num_wired_ips++] = r1_p12;
        msgs[2].wired_ips[msgs[2].num_wired_ips++] = r2_p12;
        msgs[2].wired_ips[msgs[2].num_wired_ips++] = r2_p23;
        msgs[3].wired_ips[msgs[3].num_wired_ips++] = r3_p23;
        msgs[3].wired_ips[msgs[3].num_wired_ips++] = r3_p30;
        return msgs;
    };
    auto owns_on_rank = [&](int r, const r4f::FabricIp& ip) {
        if (r == 0) return ip == r0_p01 || ip == r0_p30;
        if (r == 1) return ip == r1_p01 || ip == r1_p12;
        if (r == 2) return ip == r2_p12 || ip == r2_p23;
        if (r == 3) return ip == r3_p23 || ip == r3_p30;
        return false;
    };
    // Simulate a rank's kernel route table lookup for `dst` -> returns (oif_ok, next_gw).
    auto check_relay_hop_table = [&](const r4f::Ring4FabricRankMsg* msgs, int r, const r4f::FabricIp& dst,
                                     int dst_rank, bool r1_wifi_bug = false, bool r3_3hop_loop = false) {
        // On /30 ring:
        //   R1 reaches r0_p01 directly (no gw), r2_p12 directly (no gw).
        //   R3 reaches r0_p01 via r0_p30 (R0's other wired port!), r2_p12 via r2_p23 (R2's other wired port!).
        if (r == 1) {
            if (dst == r0_p01) return true; // direct on cable 0-1
            if (dst == r2_p12) return !r1_wifi_bug; // direct on cable 1-2 (unless bug routes via Wi-Fi)
            return false;
        }
        if (r == 3) {
            if (dst == r0_p01) {
                const auto nh_gw = r3_3hop_loop ? r2_p23 : r0_p30;
                return r4f::find_unique_wired_ip_owner(msgs, 4, nh_gw) == dst_rank;
            }
            if (dst == r2_p12) {
                return r4f::find_unique_wired_ip_owner(msgs, 4, r2_p23) == dst_rank;
            }
            return false;
        }
        return false;
    };

    // Case A: Exact `docs/switchless-ring.md` /30 ring with:
    //   - R3 -> R0 via r0_p30 to r0_p01 (Case 1: local wired-RDMA delivery on R0!)
    //   - R0 -> R1 -> R2 and R2 -> R1 -> R0 (direct relay on R1)
    //   - R3 does NOT even need a route to r2_p12 when R0/R2 relay via R1 -> PASS!
    {
        auto msgs = init_ring4_msgs();
        msgs[3].hops[msgs[3].num_hops++] = {r0_p30, r0_p01}; // Case 1: R3 -> R0 across cable 3-0
        msgs[0].hops[msgs[0].num_hops++] = {r1_p01, r2_p12}; // R0 -> R2 via R1
        msgs[2].hops[msgs[2].num_hops++] = {r1_p12, r0_p01}; // R2 -> R0 via R1
        uint32_t masks[4]{};
        for (int r = 0; r < 4; ++r) {
            masks[r] = r4f::verify_ring4_relay_hops_with(
                r, msgs.data(), 4,
                [&](const r4f::FabricIp& ip) { return owns_on_rank(r, ip); },
                [&](const r4f::FabricIp& dst, int dst_rank) {
                    return check_relay_hop_table(msgs.data(), r, dst, dst_rank);
                });
        }
        CHECK(r4f::evaluate_ring4_fabric_agreement(msgs.data(), masks, 4));

        // Case B: Exact /30 ring with R2 -> R3 -> R0 (`r3_p23` -> `r0_p30` -> `r0_p01`) AND
        //         R0 -> R3 -> R2 (`r3_p30` -> `r2_p23` -> `r2_p12`) (Case 2!) -> PASS!
        auto msgs_r3 = init_ring4_msgs();
        msgs_r3[3].hops[msgs_r3[3].num_hops++] = {r0_p30, r0_p01}; // Case 1
        msgs_r3[2].hops[msgs_r3[2].num_hops++] = {r3_p23, r0_p01}; // Case 2: R2 -> R3 -> R0 (via r0_p30)
        msgs_r3[0].hops[msgs_r3[0].num_hops++] = {r3_p30, r2_p12}; // Case 2: R0 -> R3 -> R2 (via r2_p23)
        uint32_t masks_r3[4]{};
        for (int r = 0; r < 4; ++r) {
            masks_r3[r] = r4f::verify_ring4_relay_hops_with(
                r, msgs_r3.data(), 4,
                [&](const r4f::FabricIp& ip) { return owns_on_rank(r, ip); },
                [&](const r4f::FabricIp& dst, int dst_rank) {
                    return check_relay_hop_table(msgs_r3.data(), r, dst, dst_rank);
                });
        }
        CHECK(r4f::evaluate_ring4_fabric_agreement(msgs_r3.data(), masks_r3, 4));

        // Case C: 3-hop bounce / routing loop on R3 (`r3` sends `r0_p01` back to `r2_p23`, owner=2 != 0) -> FAIL CLOSED!
        uint32_t masks_loop[4]{};
        for (int r = 0; r < 4; ++r) {
            masks_loop[r] = r4f::verify_ring4_relay_hops_with(
                r, msgs_r3.data(), 4,
                [&](const r4f::FabricIp& ip) { return owns_on_rank(r, ip); },
                [&](const r4f::FabricIp& dst, int dst_rank) {
                    return check_relay_hop_table(msgs_r3.data(), r, dst, dst_rank, false, /*r3_3hop_loop=*/true);
                });
        }
        CHECK(!r4f::evaluate_ring4_fabric_agreement(msgs_r3.data(), masks_loop, 4));

        // Case D: Misconfigured relay (Rank 1 forwards r2_p12 out Wi-Fi) -> FAIL CLOSED!
        uint32_t bad_relay_masks[4]{};
        for (int r = 0; r < 4; ++r) {
            bad_relay_masks[r] = r4f::verify_ring4_relay_hops_with(
                r, msgs.data(), 4,
                [&](const r4f::FabricIp& ip) { return owns_on_rank(r, ip); },
                [&](const r4f::FabricIp& dst, int dst_rank) {
                    return check_relay_hop_table(msgs.data(), r, dst, dst_rank, /*r1_wifi_bug=*/true);
                });
        }
        CHECK(!r4f::evaluate_ring4_fabric_agreement(msgs.data(), bad_relay_masks, 4));

        // Case E: `dst` on `lo` VIP or Wi-Fi MUST STILL BE REJECTED even when `gw` is wired RDMA!
        for (const auto& bad_dst : {lo_vip, wifi_ip}) {
            auto bad_dst_msgs = init_ring4_msgs();
            bad_dst_msgs[3].hops[bad_dst_msgs[3].num_hops++] = {r0_p30, bad_dst}; // gw is wired RDMA, dst is NOT!
            uint32_t bad_dst_masks[4]{};
            for (int r = 0; r < 4; ++r) {
                bad_dst_masks[r] = r4f::verify_ring4_relay_hops_with(
                    r, bad_dst_msgs.data(), 4,
                    [&](const r4f::FabricIp& ip) { return owns_on_rank(r, ip); },
                    [&](const r4f::FabricIp&, int) { return true; });
            }
            CHECK(!r4f::evaluate_ring4_fabric_agreement(bad_dst_msgs.data(), bad_dst_masks, 4));
        }

        // Case F: External management router gateway (none of the 4 ranks owns gw) -> FAIL CLOSED!
        auto ext_gw = init_ring4_msgs();
        ext_gw[0].hops[ext_gw[0].num_hops++] = {make_v4("203.0.113.1"), r2_p12};
        uint32_t zero_masks[4]{0u, 0u, 0u, 0u};
        CHECK(!r4f::evaluate_ring4_fabric_agreement(ext_gw.data(), zero_masks, 4));

        // Case G: Any 1 of 4 ranks reports local_ok == 0 -> FAIL CLOSED!
        for (int bad = 0; bad < 4; ++bad) {
            auto one_bad = msgs;
            one_bad[static_cast<size_t>(bad)].local_ok = 0u;
            CHECK(!r4f::evaluate_ring4_fabric_agreement(one_bad.data(), masks, 4));
        }
    }

    // Case H: Asymmetric relay (0->1->2 and 2->3->0) + ECMP multipath (0->{1,3}->2) on /30 ring -> PASS!
    {
        auto msgs = init_ring4_msgs();
        msgs[3].hops[msgs[3].num_hops++] = {r0_p30, r0_p01}; // R3 -> R0 local delivery on R0
        msgs[0].hops[msgs[0].num_hops++] = {r1_p01, r2_p12}; // ECMP nexthop 1 via R1
        msgs[0].hops[msgs[0].num_hops++] = {r3_p30, r2_p12}; // ECMP nexthop 2 via R3
        msgs[2].hops[msgs[2].num_hops++] = {r3_p23, r0_p01}; // asymmetric return via R3 -> R0
        uint32_t masks[4]{};
        for (int r = 0; r < 4; ++r) {
            masks[r] = r4f::verify_ring4_relay_hops_with(
                r, msgs.data(), 4,
                [&](const r4f::FabricIp& ip) { return owns_on_rank(r, ip); },
                [&](const r4f::FabricIp& dst, int dst_rank) {
                    return check_relay_hop_table(msgs.data(), r, dst, dst_rank);
                });
        }
        CHECK(r4f::evaluate_ring4_fabric_agreement(msgs.data(), masks, 4));
    }
}

static void test_netlink_rtm_newroute_parser() {
    namespace r4f = dp::ring4_fabric;
    namespace nlw = dp::ring4_fabric::nl_wire;

    auto make_v4 = [](const char* s) {
        struct sockaddr_in sin{};
        sin.sin_family = AF_INET;
        CHECK(::inet_pton(AF_INET, s, &sin.sin_addr) == 1);
        r4f::FabricIp ip{};
        CHECK(r4f::fabric_ip_from_sockaddr(reinterpret_cast<const struct sockaddr*>(&sin), ip));
        return ip;
    };
    auto make_v6 = [](const char* s) {
        struct sockaddr_in6 sin6{};
        sin6.sin6_family = AF_INET6;
        CHECK(::inet_pton(AF_INET6, s, &sin6.sin6_addr) == 1);
        r4f::FabricIp ip{};
        CHECK(r4f::fabric_ip_from_sockaddr(reinterpret_cast<const struct sockaddr*>(&sin6), ip));
        return ip;
    };

    auto append_bytes = [](std::vector<uint8_t>& v, const void* p, size_t n) {
        const auto* b = reinterpret_cast<const uint8_t*>(p);
        v.insert(v.end(), b, b + n);
    };
    auto pad4 = [](std::vector<uint8_t>& v) {
        while ((v.size() & 3u) != 0u) v.push_back(0u);
    };
    auto make_attr = [&](uint16_t type, const void* data, size_t len) {
        std::vector<uint8_t> out;
        nlw::RtAttr a{};
        a.rta_len = static_cast<uint16_t>(sizeof(nlw::RtAttr) + len);
        a.rta_type = type;
        append_bytes(out, &a, sizeof(a));
        if (len > 0u) append_bytes(out, data, len);
        pad4(out);
        return out;
    };
    auto make_route_msg = [&](uint32_t seq, uint16_t nl_type, uint8_t af, uint8_t rtm_type,
                              const std::vector<uint8_t>& attrs) {
        std::vector<uint8_t> msg;
        nlw::NlMsgHdr h{};
        h.nlmsg_type = nl_type;
        h.nlmsg_seq = seq;
        nlw::RtMsg rtm{};
        rtm.rtm_family = af;
        rtm.rtm_type = rtm_type;
        append_bytes(msg, &h, sizeof(h));
        if (nl_type == nlw::kRtmNewRoute) {
            append_bytes(msg, &rtm, sizeof(rtm));
            msg.insert(msg.end(), attrs.begin(), attrs.end());
        } else if (nl_type == nlw::kNlMsgError) {
            int32_t err = -22;
            append_bytes(msg, &err, sizeof(err));
        }
        const uint32_t total = static_cast<uint32_t>(msg.size());
        std::memcpy(msg.data(), &total, sizeof(total));
        return msg;
    };
    auto make_nh = [&](int32_t ifindex, const std::vector<uint8_t>& sub_attrs) {
        std::vector<uint8_t> out;
        nlw::RtNexthop nh{};
        nh.rtnh_len = static_cast<uint16_t>(sizeof(nlw::RtNexthop) + sub_attrs.size());
        nh.rtnh_ifindex = ifindex;
        append_bytes(out, &nh, sizeof(nh));
        out.insert(out.end(), sub_attrs.begin(), sub_attrs.end());
        pad4(out);
        return out;
    };

    constexpr uint32_t kSeq = 0x52344642u;
    std::vector<r4f::RouteNexthop> hops;

    // 1. Direct IPv4 route (RTA_OIF=7, no gateway) -> Matched.
    {
        const int32_t oif = 7;
        auto msg = make_route_msg(kSeq, nlw::kRtmNewRoute, nlw::kLinuxAfInet, nlw::kRtnUnicast,
                                  make_attr(nlw::kRtaOif, &oif, sizeof(oif)));
        CHECK(r4f::parse_rtm_newroute_reply(msg.data(), msg.size(), kSeq, 4u, hops) == r4f::RouteParseStatus::Matched);
        CHECK(hops.size() == 1u && hops[0].oif == 7 && !hops[0].gateway.valid());
    }

    // 2. IPv4 gateway route (RTA_OIF=7 + RTA_GATEWAY=198.51.100.2) -> Matched with gateway.
    {
        const int32_t oif = 7;
        const auto gw = make_v4("198.51.100.2");
        auto attrs = make_attr(nlw::kRtaOif, &oif, sizeof(oif));
        auto a_gw = make_attr(nlw::kRtaGateway, gw.bytes, 4u);
        attrs.insert(attrs.end(), a_gw.begin(), a_gw.end());
        auto msg = make_route_msg(kSeq, nlw::kRtmNewRoute, nlw::kLinuxAfInet, nlw::kRtnUnicast, attrs);
        CHECK(r4f::parse_rtm_newroute_reply(msg.data(), msg.size(), kSeq, 4u, hops) == r4f::RouteParseStatus::Matched);
        CHECK(hops.size() == 1u && hops[0].oif == 7 && hops[0].gateway == gw);
    }

    // 3. IPv6 gateway route -> Matched with IPv6 gateway.
    {
        const int32_t oif = 9;
        const auto gw6 = make_v6("fd00:1234::2");
        auto attrs = make_attr(nlw::kRtaOif, &oif, sizeof(oif));
        auto a_gw = make_attr(nlw::kRtaGateway, gw6.bytes, 16u);
        attrs.insert(attrs.end(), a_gw.begin(), a_gw.end());
        auto msg = make_route_msg(kSeq, nlw::kRtmNewRoute, nlw::kLinuxAfInet6, nlw::kRtnUnicast, attrs);
        CHECK(r4f::parse_rtm_newroute_reply(msg.data(), msg.size(), kSeq, 6u, hops) == r4f::RouteParseStatus::Matched);
        CHECK(hops.size() == 1u && hops[0].oif == 9 && hops[0].gateway == gw6);
    }

    // 4. ECMP RTA_MULTIPATH with 2 nexthops -> BOTH nexthops captured!
    {
        const auto gw1 = make_v4("198.51.100.2");
        const auto gw2 = make_v4("198.51.100.13");
        auto nh1 = make_nh(7, make_attr(nlw::kRtaGateway, gw1.bytes, 4u));
        auto nh2 = make_nh(8, make_attr(nlw::kRtaGateway, gw2.bytes, 4u));
        std::vector<uint8_t> mp = nh1;
        mp.insert(mp.end(), nh2.begin(), nh2.end());
        auto msg = make_route_msg(kSeq, nlw::kRtmNewRoute, nlw::kLinuxAfInet, nlw::kRtnUnicast,
                                  make_attr(nlw::kRtaMultipath, mp.data(), mp.size()));
        CHECK(r4f::parse_rtm_newroute_reply(msg.data(), msg.size(), kSeq, 4u, hops) == r4f::RouteParseStatus::Matched);
        CHECK(hops.size() == 2u);
        CHECK(hops[0].oif == 7 && hops[0].gateway == gw1);
        CHECK(hops[1].oif == 8 && hops[1].gateway == gw2);
    }

    // 5. Top-level RTA_VIA (e.g. IPv4 route via inet6 fe80::1) -> MUST fail closed (Error)!
    {
        const int32_t oif = 7;
        uint8_t via_payload[18]{};
        via_payload[0] = nlw::kLinuxAfInet6;
        auto attrs = make_attr(nlw::kRtaOif, &oif, sizeof(oif));
        auto a_via = make_attr(nlw::kRtaVia, via_payload, sizeof(via_payload));
        attrs.insert(attrs.end(), a_via.begin(), a_via.end());
        auto msg = make_route_msg(kSeq, nlw::kRtmNewRoute, nlw::kLinuxAfInet, nlw::kRtnUnicast, attrs);
        CHECK(r4f::parse_rtm_newroute_reply(msg.data(), msg.size(), kSeq, 4u, hops) == r4f::RouteParseStatus::Error);
    }

    // 6. Nested RTA_VIA and RTA_ENCAP inside RTA_MULTIPATH -> MUST fail closed (Error)!
    {
        uint8_t via_payload[18]{};
        via_payload[0] = nlw::kLinuxAfInet6;
        auto nh_via = make_nh(7, make_attr(nlw::kRtaVia, via_payload, sizeof(via_payload)));
        auto msg = make_route_msg(kSeq, nlw::kRtmNewRoute, nlw::kLinuxAfInet, nlw::kRtnUnicast,
                                  make_attr(nlw::kRtaMultipath, nh_via.data(), nh_via.size()));
        CHECK(r4f::parse_rtm_newroute_reply(msg.data(), msg.size(), kSeq, 4u, hops) == r4f::RouteParseStatus::Error);

        uint32_t encap_data = 0x1234u;
        auto nh_enc = make_nh(7, make_attr(static_cast<uint16_t>(nlw::kRtaEncap | 0x8000u), &encap_data, sizeof(encap_data)));
        auto msg_enc = make_route_msg(kSeq, nlw::kRtmNewRoute, nlw::kLinuxAfInet, nlw::kRtnUnicast,
                                      make_attr(nlw::kRtaMultipath, nh_enc.data(), nh_enc.size()));
        CHECK(r4f::parse_rtm_newroute_reply(msg_enc.data(), msg_enc.size(), kSeq, 4u, hops) == r4f::RouteParseStatus::Error);
    }

    // 7. Top-level RTA_ENCAP, RTA_NEWDST, and RTA_ENCAP_TYPE -> MUST fail closed (Error)!
    for (uint16_t bad_type : {nlw::kRtaEncap, nlw::kRtaNewDst, nlw::kRtaEncapType}) {
        const int32_t oif = 7;
        uint32_t payload = 1u;
        auto attrs = make_attr(nlw::kRtaOif, &oif, sizeof(oif));
        auto a_bad = make_attr(bad_type, &payload, sizeof(payload));
        attrs.insert(attrs.end(), a_bad.begin(), a_bad.end());
        auto msg = make_route_msg(kSeq, nlw::kRtmNewRoute, nlw::kLinuxAfInet, nlw::kRtnUnicast, attrs);
        CHECK(r4f::parse_rtm_newroute_reply(msg.data(), msg.size(), kSeq, 4u, hops) == r4f::RouteParseStatus::Error);
    }

    // 8. NLMSG_ERROR, non-unicast (RTN_LOCAL=2), mismatched seq, and truncated/unpadded messages.
    {
        auto err_msg = make_route_msg(kSeq, nlw::kNlMsgError, nlw::kLinuxAfInet, nlw::kRtnUnicast, {});
        CHECK(r4f::parse_rtm_newroute_reply(err_msg.data(), err_msg.size(), kSeq, 4u, hops) == r4f::RouteParseStatus::Error);

        const int32_t oif = 7;
        auto local_msg = make_route_msg(kSeq, nlw::kRtmNewRoute, nlw::kLinuxAfInet, /*RTN_LOCAL=*/2u,
                                        make_attr(nlw::kRtaOif, &oif, sizeof(oif)));
        CHECK(r4f::parse_rtm_newroute_reply(local_msg.data(), local_msg.size(), kSeq, 4u, hops) == r4f::RouteParseStatus::Error);

        auto other_seq = make_route_msg(kSeq + 1u, nlw::kRtmNewRoute, nlw::kLinuxAfInet, nlw::kRtnUnicast,
                                        make_attr(nlw::kRtaOif, &oif, sizeof(oif)));
        CHECK(r4f::parse_rtm_newroute_reply(other_seq.data(), other_seq.size(), kSeq, 4u, hops) == r4f::RouteParseStatus::NotFound);

        // Truncated header / body / attr -> Error (zero ASan/UBSan issues).
        CHECK(r4f::parse_rtm_newroute_reply(local_msg.data(), 8u, kSeq, 4u, hops) == r4f::RouteParseStatus::Error);
        CHECK(r4f::parse_rtm_newroute_reply(local_msg.data(), local_msg.size() - 2u, kSeq, 4u, hops) == r4f::RouteParseStatus::Error);

        // Unpadded trailing message with wrong seq (nlmsg_len % 4 != 0) must NOT underflow!
        std::vector<uint8_t> unpadded(sizeof(nlw::NlMsgHdr) + 1u, 0u);
        nlw::NlMsgHdr uh{};
        uh.nlmsg_len = static_cast<uint32_t>(unpadded.size());
        uh.nlmsg_type = nlw::kRtmNewRoute;
        uh.nlmsg_seq = kSeq + 9u;
        std::memcpy(unpadded.data(), &uh, sizeof(uh));
        CHECK(r4f::parse_rtm_newroute_reply(unpadded.data(), unpadded.size(), kSeq, 4u, hops) == r4f::RouteParseStatus::NotFound);
    }
}

static void test_source_wiring() {
    const std::string hdr  = read_file_text("include/ds41_vision_dp.hpp");
    const std::string api  = read_file_text("src/engine/14_c_api.cuh");
    const std::string mesh = read_file_text("src/engine/06_cluster_mesh.cuh");
    const std::string worker = read_file_text("src/engine/11_worker_step.cuh");
    const std::string front_main = read_file_text("front/src/main.rs");

    CHECK(hdr.find("RTM_F_LOOKUP_TABLE | RTM_F_FIB_MATCH") != std::string::npos);

    CHECK(api.find("ds41::vision_dp::auto_rank_eligible(") != std::string::npos);
    {
        const size_t elig_pos = api.find("ds41::vision_dp::auto_rank_eligible(");
        const size_t elig_end = api.find(';', elig_pos);
        CHECK(elig_end != std::string::npos);
        const std::string call = api.substr(elig_pos, elig_end - elig_pos);
        CHECK(call.find("eng->cluster.sparknet_ring4()") != std::string::npos);
        CHECK(call.find("eng->cluster.ring4_peers_wired_fabric()") != std::string::npos);
    }
    CHECK(mesh.find("probe_local_ring4_fabric(") != std::string::npos);
    CHECK(mesh.find("verify_local_ring4_relay_hops(") != std::string::npos);
    CHECK(mesh.find("evaluate_ring4_fabric_agreement(") != std::string::npos);
    CHECK(mesh.find("ring4_peers_wired_fabric()") != std::string::npos);
    CHECK(api.find("ds41::vision_dp::effective_mode(") != std::string::npos);
    CHECK(api.find("ds41::vision_dp::mode_suppresses_async(eng->vision_dp_mode)") != std::string::npos);
    CHECK(api.find("ds41::vision_dp::should_use_dp_for_request(") != std::string::npos);
    CHECK(api.find("DS41_CAP_VISION_DP_AUTO") != std::string::npos);
    // Every `agree_on_smallest(` call in 14_c_api.cuh MUST forward `want_guard` so DS41_LINK_GUARD is never clobbered!
    size_t pos = 0u;
    int agree_calls = 0;
    while ((pos = api.find("agree_on_smallest(", pos)) != std::string::npos) {
        const size_t semi = api.find(';', pos);
        CHECK(semi != std::string::npos);
        const std::string stmt = api.substr(pos, semi - pos);
        CHECK(stmt.find("want_guard") != std::string::npos);
        ++agree_calls;
        pos = semi + 1u;
    }
    CHECK(agree_calls >= 2);
    CHECK(worker.find("case WorkerPollStatus::CmdVisionEncodeDp:") != std::string::npos);
    CHECK(worker.find("!engine->vision_dp_enabled") != std::string::npos);
    CHECK(front_main.find("DS41_CAP_VISION_DP_AUTO") != std::string::npos);
    CHECK(front_main.find("direct_dp") != std::string::npos);
    static_assert(DS41_CAP_VISION_DP_AUTO == (1ULL << 14));
}

int main() {
    test_env_parsing();
    test_startup_mode_and_async_coexistence();
    test_asymmetric_cluster_agreement_and_link_guard();
    test_per_request_dispatch();
    test_startup_agreement();
    test_ring4_wired_fabric_sysfs_and_relay_agreement();
    test_netlink_rtm_newroute_parser();
    test_source_wiring();
    std::printf("test_vision_dp_auto_host: PASS (%d checks)\n", g_checks);
    return 0;
}
