#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_sharded_reads.cuh"
#include "ds41_z2b_runtime_bridge.cuh"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>

static void prewarm_budget() {
    using namespace ds41::prefill_cqsp64;
    constexpr auto floor = ds41::kHardMinFreeRamMiB;
    unsetenv("DS41_PREWARM_CQSP64");
    assert(ds41::sharded::env_shard_flag("DS41_PREWARM_CQSP64", true));
    setenv("DS41_PREWARM_CQSP64", "0", 1);
    assert(!ds41::sharded::env_shard_flag("DS41_PREWARM_CQSP64", true));

    const auto enc = compute_enc_cqsp64_budget(20, floor);
    const auto dec = compute_dec_cqsp64_budget(17, floor);
    assert(!enc.fits_ram_floor && !dec.fits_ram_floor);
    assert(compute_enc_cqsp64_budget(0, floor).fits_ram_floor);
    assert(compute_dec_cqsp64_budget(0, floor).fits_ram_floor);
    assert(5 * (enc.num_sharded_enc_layers + dec.num_sharded_enc_layers) == 185);
    assert(enc.total_alloc_bytes + dec.total_alloc_bytes == 37ULL * 75571456);
    const uint64_t ranks[] = {16384, floor + enc.need_mib + dec.need_mib - 1, 15000, 12000};
    const auto avail = ds41::pingpong::agree_cluster_min_free_mib(ranks, 4);
    assert(compute_enc_cqsp64_budget(20, avail).fits_ram_floor);
    assert(!compute_dec_cqsp64_budget(17, avail - enc.need_mib).fits_ram_floor);
    assert(compute_dec_cqsp64_budget(17, avail - enc.need_mib + 1).fits_ram_floor);
}

static void pingpong_rows() {
    using namespace ds41::pingpong;
    PingPongConfig cfg{};
    cfg.total_tokens = 16384;
    cfg.hybrid_16k_w1w3 = true;
    auto rows = [&]() {
        const auto plan = select_pingpong_mode(cfg);
        if (plan.selected_mode == PingPongMode::kSingleBatch || !plan.split.valid) return 0;
        return std::max(plan.split.a_tokens, plan.split.b_tokens);
    };
    assert(rows() == 9216);
    cfg.h16_ma_tokens = 8960;
    assert(rows() == 8960);
    cfg.h16_asym_split = false;
    assert(rows() == 8192);
    cfg.total_tokens = 8193;
    assert(rows() == 4097); // B owns the odd tail.
    cfg.total_tokens = 16384;
    cfg.worst_rank_free_mib = ds41::kHardMinFreeRamMiB;
    assert(rows() == 0);

    // P0 regression: DS41_MIN_FREE_MIB=3072 wiring + pre-allocated scratch skips delta double-charge.
    assert(ds41::resolve_min_free_ram_mib(0) == ds41::kHardMinFreeRamMiB);
    assert(ds41::resolve_min_free_ram_mib(512) == ds41::kMinAllowedFreeRamMiB);
    assert(ds41::resolve_min_free_ram_mib(3072) == 3072);
    assert(ds41::resolve_min_free_ram_mib(6144) == 6144);
    PingPongConfig p44{};
    p44.total_tokens = 16384;
    p44.hybrid_16k_w1w3 = true;
    p44.hard_ram_floor_mib = ds41::resolve_min_free_ram_mib(3072);
    p44.worst_rank_free_mib = 4600; // post-Engram 20M-KV headroom (~4.6 GiB)
    p44.preallocated_scratch_mb = 9344;
    assert(select_pingpong_mode(p44).selected_mode == PingPongMode::kHybrid16kW1W3);
    p44.requested_mode = PingPongMode::kFullPingPong;
    assert(select_pingpong_mode(p44).selected_mode == PingPongMode::kFullPingPong);
    p44.requested_mode = PingPongMode::kAttnPingPongUnifiedMoe;
    assert(select_pingpong_mode(p44).selected_mode == PingPongMode::kAttnPingPongUnifiedMoe);
    p44.worst_rank_free_mib = 3071; // strictly below 3072 floor -> must still fail closed!
    assert(select_pingpong_mode(p44).selected_mode == PingPongMode::kSingleBatch);
    p44.requested_mode = PingPongMode::kHybrid16kW1W3;
    assert(select_pingpong_mode(p44).selected_mode == PingPongMode::kSingleBatch);
    p44.runtime_checks_scratch = true;
    assert(select_pingpong_mode(p44).selected_mode == PingPongMode::kSingleBatch);
    p44.worst_rank_free_mib = 3072;
    assert(select_pingpong_mode(p44).selected_mode == PingPongMode::kHybrid16kW1W3);
}

static void published_reservation() {
    using namespace ds41::comm;
    GpuRingDevState state{};
    auto& slot = state.direct_tx_slot[1];
    float tx = 0;
    slot.tx_base = &tx;
    slot.ok = 1;
    slot.slot_idx = 1;
    slot.target_seq = 7;
    // The RX cache can change independently of the published TX descriptor.
    for (uint32_t fault : {0u, 1u}) {
        state.fault_cached = fault;
        assert(ring_tx_reservation_matches(slot, 7, 1));
        assert(!ring_tx_reservation_matches(slot, 7 + kGpuDirectRingSlots, 1));
        assert(!ring_tx_reservation_matches(slot, 7, 2));
    }
    slot.ok = 0;
    assert(!ring_tx_reservation_matches(slot, 7, 1));
    slot.ok = 1;
    slot.tx_base = nullptr;
    assert(!ring_tx_reservation_matches(slot, 7, 1));
}

static void selective_projections() {
    using namespace ds41::z2b;
    using Kind = Z2bMatrixKind;
    for (auto key : {"DS41_Z2B_MXFP8", "DS41_Z2B_ALL_DENSE", "DS41_Z2B_SELECTIVE",
                     "DS41_Z2B_P37D_SHARED_W2", "DS41_DSPARK_Z2B"}) unsetenv(key);
    auto cfg = Z2bRuntimeConfig::from_env();
    assert(cfg.enabled && cfg.all_dense && cfg.selective && cfg.dspark_enabled && cfg.p37d_shared_w2);
    auto dispatch = [&](Kind kind, int m, int n, int k) {
        return should_dispatch_decode(kind, m, n, k, cfg.all_dense, cfg.selective);
    };
    assert(!projection_enabled(Kind::WqB, cfg.all_dense, cfg.selective));
    assert(!projection_enabled(Kind::WoA, cfg.all_dense, cfg.selective));
    for (int m = 0; m <= 49; ++m) {
        const bool valid = m >= 1 && m <= 48;
        assert(!dispatch(Kind::WqB, m, 8192, 1280));
        assert(!dispatch(Kind::WoA, m, 2048, 4096));
        assert(dispatch(Kind::WoB, m, 5120, 2048) == valid);
        assert(dispatch(Kind::SharedW2, m, 5120, 576) == valid);
        assert(dispatch(Kind::IdxWqB, m, 4096, 1280) == valid);
        assert(use_p37d_shared_w2(cfg.p37d_shared_w2, m, 5120, 576, false) == (valid && m <= 8));
        assert(!use_p37d_shared_w2(true, m, 5120, 576, true));
        assert(!use_p37d_shared_w2(true, m, 5120, 2304, false));
    }
    setenv("DS41_Z2B_P37D_SHARED_W2", "0", 1);
    cfg = Z2bRuntimeConfig::from_env();
    assert(!cfg.p37d_shared_w2 && dispatch(Kind::SharedW2, 1, 5120, 576));
    unsetenv("DS41_Z2B_P37D_SHARED_W2");
    setenv("DS41_Z2B_ALL_DENSE", "1", 1);
    setenv("DS41_Z2B_SELECTIVE", "0", 1);
    cfg = Z2bRuntimeConfig::from_env();
    assert(!cfg.selective && !cfg.p37d_shared_w2);
    assert(dispatch(Kind::WqB, 8, 8192, 1280) && dispatch(Kind::WoA, 8, 2048, 4096));
    setenv("DS41_Z2B_ALL_DENSE", "0", 1);
    setenv("DS41_Z2B_SELECTIVE", "1", 1);
    cfg = Z2bRuntimeConfig::from_env();
    assert(!cfg.selective && !cfg.p37d_shared_w2 && cfg.dspark_enabled);
    assert(dispatch(Kind::WoB, 1, 5120, 2048));
    assert(!dispatch(Kind::SharedW2, 16, 5120, 576) && dispatch(Kind::SharedW2, 17, 5120, 576));
    assert(!dispatch(Kind::IdxWqB, 32, 4096, 1280) && dispatch(Kind::IdxWqB, 33, 4096, 1280));
    setenv("DS41_Z2B_MXFP8", "0", 1);
    assert(!Z2bRuntimeConfig::from_env().enabled);
    unsetenv("DS41_Z2B_MXFP8");
    unsetenv("DS41_Z2B_MIN_FREE_MIB");
    assert(Z2bRuntimeConfig::from_env().min_free_ram_mib == ds41::kHardMinFreeRamMiB);
    assert(Z2bRuntimeConfig::from_env(3072).min_free_ram_mib == 3072);
    assert(Z2bRuntimeConfig::from_env(512).min_free_ram_mib == ds41::kMinAllowedFreeRamMiB);
    setenv("DS41_Z2B_MIN_FREE_MIB", "not-a-number", 1);
    assert(Z2bRuntimeConfig::from_env(3072).min_free_ram_mib == 3072);
    setenv("DS41_Z2B_MIN_FREE_MIB", "-500", 1);
    assert(Z2bRuntimeConfig::from_env(3072).min_free_ram_mib == 3072);
    setenv("DS41_Z2B_MIN_FREE_MIB", "4096", 1);
    assert(Z2bRuntimeConfig::from_env(3072).min_free_ram_mib == 4096);
    unsetenv("DS41_Z2B_MIN_FREE_MIB");
}

int main() {
    prewarm_budget();
    pingpong_rows();
    published_reservation();
    selective_projections();
    std::puts("Pass 39F CQSP-64 budgets, ping-pong sizing and selective Z2B passed");
}
