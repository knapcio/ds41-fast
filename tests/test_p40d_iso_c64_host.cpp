#include "ds41_engram_hash_exact.hpp"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_sched.hpp"
#include "ds41_spec.hpp"
#include "ds41_startup_agree.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

namespace {
using namespace ds41;

void test_engram() {
    // Frozen WordLevel fixture from pack/export_engram_hash_1214.py. Raw 0
    // and 1 alias, raw pad 2 compresses to 1, high IDs repeat earlier words.
    const uint32_t header[] = {1, kVocabSize, kEngramCompressedVocab, 1, 1, 14};
    const uint64_t mult[] = {
        76632096046245, 4839876093313, 35959672319349, 73987337458391,
        67716810739261, 51510806800915, 30921347202721, 82619226485591
    };
    const uint32_t primes[] = {
        16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
        16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
        16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
        16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
        16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
        16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889
    };
    std::vector<uint8_t> bytes;
    auto append = [&](const void* src, size_t n) {
        const auto* p = static_cast<const uint8_t*>(src);
        bytes.insert(bytes.end(), p, p + n);
    };
    append("DS41EGH1", 8);
    append(header, sizeof(header));
    append(mult, sizeof(mult));
    append(primes, sizeof(primes));
    uint32_t offset = 0;
    for (int i = 0; i < 48; ++i) {
        if (i == 24) offset = 0;
        append(&offset, sizeof(offset));
        offset += primes[i];
    }
    for (int i = 0; i < kVocabSize; ++i) {
        const uint32_t mapped = i > kEngramCompressedVocab ? i - kEngramCompressedVocab : i == 0 ? 0 : i - 1;
        append(&mapped, sizeof(mapped));
    }
    const auto sha = engram_pw::detail::sha256_bytes(bytes.data(), bytes.size());
    append(sha.data(), sha.size());
    char path[] = "/tmp/ds41-p40d-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0);
    FILE* file = fdopen(fd, "wb");
    assert(file && fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size());
    assert(fclose(file) == 0);
    engram::ExactHash hash;
    std::string error;
    assert(hash.load(path, error) && hash.exact());
    assert(unlink(path) == 0);
    assert(hash.digest_u64() == 0x36b75c78d3836591ULL);

    const uint64_t expected[2][24] = {
        {6690931, 22066764, 39988062, 58498294, 64731696, 80267772, 104559355, 125643349,
         129277257, 144889635, 175985648, 179556280, 203440438, 220093141, 226960012, 247852845,
         262955014, 275521237, 297606450, 317826927, 331743421, 337272017, 363851054, 374357962},
        {3718247, 30366710, 40271969, 50953027, 73517331, 95533130, 97060864, 122595539,
         133569742, 145059493, 170833265, 183316682, 193428881, 216537450, 233079292, 243453213,
         270308324, 281043462, 291920541, 308783554, 327643076, 347711160, 354318578, 374412849}
    };
    for (int li : {0, 1}) {
        int64_t raw[] = {129279, 99092, 1, kEngramPadTokenId};
        uint64_t rows[24]{};
        assert(hash.row_ids(li, raw, rows));
        assert(std::equal(rows, rows + 24, expected[li]));
        raw[2] = 0;
        assert(hash.row_ids(li, raw, rows));
        assert(std::equal(rows, rows + 24, expected[li]));
        raw[2] = -1;
        assert(!hash.row_ids(li, raw, rows));
    }
    std::array<StartupAgreement, 4> ranks{};
    for (auto& rank : ranks) {
        rank.abi_version = 1;
        rank.world_size = 4;
        rank.max_slots = 64;
        rank.max_graph_m = 96;
        rank.max_model_len = kMaxCtx;
        rank.kv_pool_tokens = 524288;
        rank.flags = STARTUP_FLAG_EMBED_REPLICATED;
        rank.engram_meta_digest = hash.digest_u64();
    }
    assert(verify_cluster_agreement(ranks.data(), 4, &error));
    ranks[2].engram_meta_digest ^= 1;
    assert(!verify_cluster_agreement(ranks.data(), 4, &error));
}

struct Pool {
    int pages, used, length;
    int total_pages() const { return pages; }
    int used_pages() const { return used; }
    int slot_comp_len(int slot, int src) const {
        assert(slot >= 0);
        return length / kKvCompressRatios[src];
    }
};

void test_admission() {
    // Q03 reproducers. The old 512-token headroom admitted both workloads.
    for (int b : {2, 64}) {
        const int cap = b == 2 ? 4096 : 524288;
        const int prompt = cap / b - 512;
        Pool pool{kv_layout::kv_pool_layout(b, cap, kNumLayers, kMaxCtx, true).pages, 0, 0};
        KvAdmissionBudget budget;
        for (int i = 0; i < b; ++i) budget.reserve(&pool, -1, prompt, 1024);
        assert(budget.pages > pool.total_pages());
        assert(!budget.fits(&pool, cap, 0));
        assert(!budget.fits(&pool, budget.tokens, 0)); // independently page-limited
        assert(pool.used == 0);
        KvAdmissionBudget retry;
        for (int i = 0; i < b; ++i) retry.reserve(&pool, -1, prompt, 512);
        assert(retry.fits(&pool, cap, 0));
        assert(!retry.fits(&pool, cap, 1));
    }
    Pool pool{12, 5, 128};
    assert(kv_growth_pages(pool, -1, 129) == 6);
    assert(kv_growth_pages(pool, -1, 130) == 9);
    assert(kv_private_fork_pages(pool, 0, 128, 130) == 4);
    KvAdmissionBudget budget;
    budget.reserve(&pool, 0, 128, 2);
    budget.reserve(&pool, -1, 1, 1);
    assert(budget.pages == 8);
    assert(!budget.fits(&pool, 4096, 0));
    ++pool.pages;
    assert(budget.fits(&pool, 4096, 0));
    ++pool.used; // parked or cancelled, still physically resident
    assert(!budget.fits(&pool, 4096, 0));
}

struct Runtime {
    bool pending[2] = {true, true};
    int epoch[2]{};
    bool kv_ok = true, hfd_ok = true;
    Runtime& kv_pool() { return *this; }
    bool reset_slot(int s) { ++epoch[s]; return kv_ok; }
    void clear_slot_state_fault(int) {}
    void reset_dspark_window_slot(int s) { assert(epoch[s] > 0); pending[s] = false; }
    bool reset_hfd_slot(int s) { assert(!pending[s]); return hfd_ok; }
};

void test_isolation() {
    for (const char* name : {"DS41_SPEC_MEM", "DS41_PREFIX_PARK", "DS41_ALLOW_NO_ENGRAM"}) {
        unsetenv(name);
        assert(!explicit_opt_in(name));
        for (const char* value : {"0", "", "2", "1junk", "1"}) {
            setenv(name, value, 1);
            assert(explicit_opt_in(name) == (std::strcmp(value, "1") == 0));
        }
        unsetenv(name);
    }
    Runtime rt;
    assert(reset_runtime_slot(rt, 1));
    assert(rt.pending[0] && !rt.pending[1]);
    rt.kv_ok = false;
    assert(!reset_runtime_slot(rt, 0) && !rt.pending[0]);
    rt.kv_ok = true;
    rt.hfd_ok = false;
    assert(!reset_runtime_slot(rt, 0) && !rt.pending[0]);
}

void test_fairness() {
    PrefillFairness fairness;
    std::vector<PrefillQueueItem> q{{100, 8195, 8195}, {101, 8195, 8195}, {0, 100, 100}};
    int last[2] = {-1, -1};
    for (int turn = 0; turn < 40; ++turn) {
        q.back().request_id = turn;
        const auto plan = plan_interleaved_prefill(q, 2048, 512, 16, &fairness);
        assert(plan.size() == 1);
        for (int i = 0; i < 2; ++i) ++q[i].wait_turns;
        if (plan[0].is_short) {
            assert(plan[0].chunk_tokens == 100);
            continue;
        }
        const int i = static_cast<int>(plan[0].request_id) - 100;
        assert(i >= 0 && i < 2 && turn - last[i] <= 8);
        last[i] = turn;
        assert(plan[0].chunk_tokens == std::min(q[i].remaining_tokens, 2048));
        q[i].remaining_tokens -= plan[0].chunk_tokens;
        q[i].wait_turns = 0;
    }
    assert(q[0].remaining_tokens == 0 && q[1].remaining_tokens == 0);
}

void test_pingpong() {
    using namespace pingpong;
    setenv("DS41_PREFILL_PINGPONG", "4", 1);
    unsetenv("DS41_H16_MA_TOKENS");
    unsetenv("DS41_H16_ASYM_SPLIT");
    unsetenv("DS41_PREFILL_PINGPONG_MIN_M");
    auto cfg = PingPongConfig::from_env();
    cfg.total_tokens = 16384;
    const auto boot = select_pingpong_mode(cfg);
    assert(boot.split.a_tokens == 9216 && boot.split.b_tokens == 7168);
    // Mode 4 with runtime_checks_scratch still enforces live worst_rank_free_mib >= hard_ram_floor_mib.
    cfg.worst_rank_free_mib = 5700;
    assert(select_pingpong_mode(cfg).selected_mode != PingPongMode::kHybrid16kW1W3);
    for (uint64_t free : {8192ULL, 8300ULL}) {
        cfg.worst_rank_free_mib = free;
        const auto hot = select_pingpong_mode(cfg);
        assert(hot.selected_mode == PingPongMode::kHybrid16kW1W3);
        assert(hot.split.a_tokens == boot.split.a_tokens);
        assert(hot.budget.delta_vs_8k_mib > 0 && hot.budget.projected_free_mib == free);
        auto cold = cfg;
        cold.runtime_checks_scratch = false;
        assert(select_pingpong_mode(cold).selected_mode != PingPongMode::kHybrid16kW1W3);
    }
    // Lowered runtime floor (DS41_MIN_FREE_MIB=3072) permits 5700 MiB, while 3071 MiB still fails closed.
    cfg.hard_ram_floor_mib = 3072;
    cfg.worst_rank_free_mib = 5700;
    assert(select_pingpong_mode(cfg).selected_mode == PingPongMode::kHybrid16kW1W3);
    cfg.worst_rank_free_mib = 3071;
    assert(select_pingpong_mode(cfg).selected_mode != PingPongMode::kHybrid16kW1W3);
    unsetenv("DS41_PREFILL_PINGPONG");
}

void test_predraft() {
    using B = GlobalScoredPrefixBudget;
    const char* name = "DS41_C64_K0_MIN_SLOTS";
    unsetenv(name);
    const int threshold = B::c64_k0_min_slots();
    assert(threshold == 0 && !B::target_only(47, threshold));
    for (int n : {48, 64}) assert(!B::target_only(n, threshold));
    for (int n = 1; n <= 16; ++n) {
        assert(!B::target_only(n, threshold));
        assert(B::predraft_slot_cap(n, 0, 7, 96, 0) == 7);
    }
    assert(B::max_proposals_per_slot(1) == 6);
    setenv(name, "32", 1);
    assert(!B::target_only(31, B::c64_k0_min_slots()));
    assert(B::target_only(32, B::c64_k0_min_slots()));
    setenv(name, "0", 1);
    assert(!B::target_only(64, B::c64_k0_min_slots()));
    setenv(name, "bad", 1);
    assert(B::c64_k0_min_slots() == 0);
    unsetenv(name);
    for (int n = 17; n <= 64; ++n) {
        assert(B::row_budget(n) <= 192);
        for (int limit : {64, 96, 128, 160, 192, 512}) {
            for (int step = 0; step < n; ++step) {
                int rows = n;
                for (int i = 0; i < n; ++i) rows += B::predraft_slot_cap(n, i, 8, limit, step);
                assert(rows == std::min({limit, 192, 9 * n}));
            }
        }
    }
}
} // namespace

int main() {
    test_engram();
    test_admission();
    test_isolation();
    test_fairness();
    test_pingpong();
    test_predraft();
    std::puts("PASS P40D Engram, isolation, KV admission, fairness, ping-pong and pre-draft");
}
