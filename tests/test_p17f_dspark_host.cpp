#include "ds41_dspark_fast_body.cuh"
#include "ds41_decode_graph.hpp"
#include "ds41_gumbel_top8_switch.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <vector>

static void test_env_gate_default_and_toggle() {
    unsetenv("DS41_DSPARK_FAST_P17F");
    assert(ds41::dspark_p17f::env_dspark_fast_p17f() == true);
    setenv("DS41_DSPARK_FAST_P17F", "0", 1);
    assert(ds41::dspark_p17f::env_dspark_fast_p17f() == false);
    setenv("DS41_DSPARK_FAST_P17F", "1", 1);
    assert(ds41::dspark_p17f::env_dspark_fast_p17f() == true);
    unsetenv("DS41_DSPARK_FAST_P17F");
}

static void test_mk_l2_keep() {
    using namespace ds41::dspark_p17f;
    unsetenv("DS41_DSPARK_MK_L2_KEEP_MIB");
    assert(env_mk_l2_keep_mib() == 20);
    setenv("DS41_DSPARK_MK_L2_KEEP_MIB", "0", 1);
    assert(env_mk_l2_keep_mib() == 0);
    setenv("DS41_DSPARK_MK_L2_KEEP_MIB", "20", 1);
    assert(env_mk_l2_keep_mib() == 20);
    setenv("DS41_DSPARK_MK_L2_KEEP_MIB", "-5", 1);
    assert(env_mk_l2_keep_mib() == 0);
    unsetenv("DS41_DSPARK_MK_L2_KEEP_MIB");
    // One node, INT8 table of 33 MB: 20 MiB over 48 CTAs. 0 = the hints of before.
    assert(mk_keep_rows(129280, 256, 48, 20) == (20 << 20) / 256 / 48);
    assert(mk_keep_rows(129280, 256, 48, 0) == kMkKeepAll);
    // Two, three and four nodes: the table fits, so the switch changes nothing.
    for (int vocab : {64640, 43104, 32320}) assert(mk_keep_rows(vocab, 256, 48, 20) == kMkKeepAll);
    assert(mk_keep_rows(129280, 256, 0, 20) == kMkKeepAll);
}

static void test_commit_buckets_and_policy() {
    assert(ds41::dspark_p17f::select_commit_bucket(0) == 0);
    assert(ds41::dspark_p17f::select_commit_bucket(-3) == 0);
    assert(ds41::dspark_p17f::select_commit_bucket(1) == 8);
    assert(ds41::dspark_p17f::select_commit_bucket(6) == 8);
    assert(ds41::dspark_p17f::select_commit_bucket(8) == 8);
    assert(ds41::dspark_p17f::select_commit_bucket(9) == 16);
    assert(ds41::dspark_p17f::select_commit_bucket(16) == 16);
    assert(ds41::dspark_p17f::select_commit_bucket(17) == 32);
    assert(ds41::dspark_p17f::select_commit_bucket(32) == 32);
    assert(ds41::dspark_p17f::select_commit_bucket(33) == 64);
    assert(ds41::dspark_p17f::select_commit_bucket(64) == 64);
    assert(ds41::dspark_p17f::select_commit_bucket(65) == 96);
    assert(ds41::dspark_p17f::select_commit_bucket(96) == 96);
    assert(ds41::dspark_p17f::select_commit_bucket(97) == 128);
    assert(ds41::dspark_p17f::select_commit_bucket(128) == 128);
    assert(ds41::dspark_p17f::select_commit_bucket(129) == 0);

    for (int c = 1; c <= 128; ++c) {
        const uint8_t bid = ds41::dspark_p17f::commit_bucket_id(c);
        assert(bid >= 1u && bid <= 6u);
        const int bsz = ds41::dspark_p17f::bucket_size_from_id(bid);
        assert(bsz == ds41::dspark_p17f::select_commit_bucket(c));
        assert(bsz >= c);
    }
    assert(ds41::dspark_p17f::commit_bucket_id(0) == 0u);
    assert(ds41::dspark_p17f::commit_bucket_id(129) == 0u);
    assert(ds41::dspark_p17f::bucket_size_from_id(0u) == 0);
    assert(ds41::dspark_p17f::bucket_size_from_id(7u) == 0);

    // 17F.1 mHC-behind-AR policy gates
    assert(ds41::dspark_p17f::can_use_p17f_mhc_behind_ar(true, 4, true, true, true, 5, 5120));
    assert(ds41::dspark_p17f::can_use_p17f_mhc_behind_ar(true, 4, true, true, true, 80, 5120));
    assert(ds41::dspark_p17f::can_use_p17f_mhc_behind_ar(true, 4, true, true, true, 128, 5120));
    assert(!ds41::dspark_p17f::can_use_p17f_mhc_behind_ar(false, 4, true, true, true, 5, 5120));
    assert(!ds41::dspark_p17f::can_use_p17f_mhc_behind_ar(true, 1, true, true, true, 5, 5120));
    assert(!ds41::dspark_p17f::can_use_p17f_mhc_behind_ar(true, 4, false, true, true, 5, 5120));
    assert(!ds41::dspark_p17f::can_use_p17f_mhc_behind_ar(true, 4, true, false, true, 5, 5120));
    assert(!ds41::dspark_p17f::can_use_p17f_mhc_behind_ar(true, 4, true, true, false, 5, 5120));
    assert(!ds41::dspark_p17f::can_use_p17f_mhc_behind_ar(true, 4, true, true, true, 0, 5120));
    assert(!ds41::dspark_p17f::can_use_p17f_mhc_behind_ar(true, 4, true, true, true, 129, 5120));
    assert(!ds41::dspark_p17f::can_use_p17f_mhc_behind_ar(true, 4, true, true, true, 5, 4096));

    // 17F.2 prologue commit policy gates
    assert(ds41::dspark_p17f::can_use_p17f_prologue_commit(true, 6, true, true, true));
    assert(ds41::dspark_p17f::can_use_p17f_prologue_commit(true, 96, true, true, true));
    assert(!ds41::dspark_p17f::can_use_p17f_prologue_commit(false, 6, true, true, true));
    assert(!ds41::dspark_p17f::can_use_p17f_prologue_commit(true, 0, true, true, true));
    assert(!ds41::dspark_p17f::can_use_p17f_prologue_commit(true, 129, true, true, true));
    assert(!ds41::dspark_p17f::can_use_p17f_prologue_commit(true, 6, false, true, true));
    assert(!ds41::dspark_p17f::can_use_p17f_prologue_commit(true, 6, true, false, true));
    assert(!ds41::dspark_p17f::can_use_p17f_prologue_commit(true, 6, true, true, false));
}

static void test_meta_slab_and_graph_key() {
    static_assert(alignof(ds41::dspark_p17f::DsparkCoalescedMetaSlab) == 64,
                  "DsparkCoalescedMetaSlab must be 64-byte aligned");
    static_assert(sizeof(ds41::dspark_p17f::DsparkCoalescedMetaSlab) <= 16384u,
                  "DsparkCoalescedMetaSlab must remain tiny (< 16 KB)");

    ds41::dspark_p17f::DsparkCoalescedMetaSlab slab{};
    std::memset(&slab, 0, sizeof(slab));
    for (int i = 0; i < ds41::dspark_p17f::kMaxMetaBatch; ++i) {
        slab.slot_ids[i]  = i;
        slab.win_start[i] = (i * 7) & 127;
        slab.win_count[i] = 1 + (i & 127);
        slab.prev_toks[i] = 1000 + i;
        slab.temps[i]     = 0.6f;
        slab.top_ps[i]    = 0.95f;
        slab.seeds[i]     = 0xABCD0000ULL + static_cast<uint64_t>(i);
        slab.spos[i]      = 10ULL + static_cast<uint64_t>(i);
    }
    static_assert(!ds41::dspark_router_rows_ok(0) && !ds41::dspark_router_rows_ok(257));
    static_assert(ds41::dspark_p17f::kMaxMetaDraftM == 256);
    for (int m = 0; m < 256; ++m) {
        assert(ds41::dspark_router_rows_ok(m + 1));
        assert((m >> 5) < ds41::kDsparkRouterWords);
        slab.draft_ids[m] = m;
        slab.draft_pos[m] = m + 1;
    }
    assert(slab.draft_pos[255] == 256);
    slab.dedup_ids[ds41::dspark_p17f::kMaxMetaBatch] = 128000;
    for (int i = 0; i < 8; ++i) {
        slab.commit_rows[i]  = (i < 5) ? i : 0;
        slab.commit_slots[i] = (i < 5) ? (i & 3) : -1;
        slab.commit_pos[i]   = (i < 5) ? (100 + i) : 0;
    }
    assert(slab.commit_slots[4] >= 0);
    assert(slab.commit_slots[5] == -1);
    assert(slab.commit_rows[7] == 0);

    // Graph key discriminates commit_bucket and p17f_fast cleanly (zero cache collisions!)
    ds41::runtime::DsparkFullGraphKey base{};
    base.B = 16;
    base.K = 5;
    base.blk = 5;
    base.use_int8 = 1;
    base.use_gumbel_top8 = 1;
    base.ring_mode = 1;

    std::unordered_set<size_t> hashes;
    const uint8_t buckets[7] = {0u, 8u, 16u, 32u, 64u, 96u, 128u};
    for (uint8_t p17f : {static_cast<uint8_t>(0u), static_cast<uint8_t>(1u)}) {
        for (uint8_t cb : buckets) {
            ds41::runtime::DsparkFullGraphKey k = base;
            k.p17f_fast = p17f;
            k.commit_bucket = cb;
            const size_t h = ds41::runtime::DsparkFullGraphKeyHash{}(k);
            assert(hashes.insert(h).second);
            if (p17f != 0u || cb != 0u) {
                assert(!(k == base));
            } else {
                assert(k == base);
            }
        }
    }
}

static void test_host_asym_12_2_1_1_invariants() {
    // Verify host-side Asym 12+2+1+1 quotas & deterministic tie-breaking match P17F bitonic sort.
    assert(ds41::gumbel_top8::asym_rank_k_local(0, 4) == 12);
    assert(ds41::gumbel_top8::asym_rank_k_local(1, 4) == 2);
    assert(ds41::gumbel_top8::asym_rank_k_local(2, 4) == 1);
    assert(ds41::gumbel_top8::asym_rank_k_local(3, 4) == 1);

    ds41::gumbel_top8::RankTop12LseCand ranks[4]{};
    // Populate exact 12+2+1+1 with intentional ties to verify smaller-ID wins!
    for (int k = 0; k < 12; ++k) {
        ranks[0].v[k]  = 10.0f - 0.5f * static_cast<float>(k);
        ranks[0].id[k] = 100 + k;
    }
    ranks[0].res_lse = 5.0f; ranks[0].res_max = 4.0f; ranks[0].inv_t_used = 1.0f;

    ranks[1].v[0] = 10.0f; ranks[1].id[0] = 50; // exact tie with ranks[0].v[0], smaller ID must win!
    ranks[1].v[1] = 8.25f; ranks[1].id[1] = 40000;
    ranks[1].res_lse = 4.5f; ranks[1].res_max = 3.5f; ranks[1].inv_t_used = 1.0f;

    ranks[2].v[0] = 9.75f; ranks[2].id[0] = 70000;
    ranks[2].res_lse = 4.0f; ranks[2].res_max = 3.0f; ranks[2].inv_t_used = 1.0f;

    ranks[3].v[0] = 9.25f; ranks[3].id[0] = 100000;
    ranks[3].res_lse = 3.5f; ranks[3].res_max = 2.5f; ranks[3].inv_t_used = 1.0f;

    ds41::SampleParams sp_greedy{};
    sp_greedy.temperature = 0.0f;
    sp_greedy.top_p = 1.0f;
    ds41::gumbel_top8::Top8SwitchConfig cfg{};
    cfg.enabled = true;
    cfg.bayes_top16 = true;

    const auto r_g = ds41::gumbel_top8::pick_top16_lse(
        ranks, 4, 12345ULL, 77ULL, sp_greedy, cfg, ds41::bverify::SpecVerifyMode::Gumbel, 0.9f, 0);
    assert(r_g.primary_id == 50);
    assert(r_g.fork_alt_id == 100);
    assert(r_g.fork2_alt_id == 70000);
    assert(r_g.is_gumbel_posterior == 0u);
    assert(r_g.used_bayes == 0u);

    ds41::SampleParams sp_stoch{};
    sp_stoch.temperature = 0.6f;
    sp_stoch.top_p = 0.95f;
    const auto r_s = ds41::gumbel_top8::pick_top16_lse(
        ranks, 4, 12345ULL, 77ULL, sp_stoch, cfg, ds41::bverify::SpecVerifyMode::Gumbel, 0.9f, 2);
    assert(r_s.is_gumbel_posterior == 1u);
    assert(r_s.used_bayes == 1u);
    assert(r_s.n_cands == 16u);
    assert(r_s.pi_primary > 0.0 && r_s.pi_primary <= 1.0);
}

int main() {
    test_env_gate_default_and_toggle();
    test_mk_l2_keep();
    test_commit_buckets_and_policy();
    test_meta_slab_and_graph_key();
    test_host_asym_12_2_1_1_invariants();
    std::printf("[PASS] test_p17f_dspark_host: all Pass 17F host policy, slab, graph-key, and Asym12+2+1+1 checks passed!\n");
    return 0;
}
