#include "ds41_decode_ar_overlap.hpp"
#include "ds41_sharded_reads.cuh"
#include "ds41_dspark_fast_body.cuh"
#include <cassert>
#include <cmath>

using namespace ds41;

static void test_collectives() {
    using namespace comm;
    RingDispatchConfig cfg{};
    cfg.ring_proxy_running = true;
    cfg.ring_rsag_min_elems = 65536 / sizeof(float); // engine default, not the fixture default
    for (int m = 1; m <= 8; ++m) {
        const size_t n = m * kHiddenSize;
        const auto mode = select_ring_direct_mode(cfg, n, true);
        assert(mode == (m < 4 ? RingDispatchMode::RING_ALLREDUCE_F32 :
                                RingDispatchMode::RING_RS_F32_AG_BF16));
        assert(select_ring_direct_mode(cfg, n, false) == RingDispatchMode::RING_ALLREDUCE_F32);
        const auto qp = ring_make_quarter_partition(n);
        size_t bytes = 0;
        for (int peer = 1; peer < 4; ++peer) {
            assert(qp.q_len[peer] == n / 4);
            bytes += qp.q_len[peer] * (sizeof(float) + sizeof(uint16_t));
        }
        assert(bytes == n * 9 / 2);
        if (m == 6) assert(bytes == 138240);
        for (unsigned flags : {0u, kRingFlagDefault, kRingFlagForceDualRail}) {
            for (size_t size : {n * 4, n, n / 2, size_t(m * 896)}) {
                auto dual = [&](uint32_t f) {
                    return ring_use_dual_rail(size, f, true, kGpuDirectRingRsbalMinBytes);
                };
                assert(dual(flags) == dual(flags | kRingLocalPdlConsumer));
                if (flags == kRingFlagDefault) assert(dual(flags) == (size >= 24576));
            }
        }
    }
    for (int m = 0; m <= 16; ++m) {
        for (int flags = 0; flags < 8; ++flags) {
            assert(mhc_behind_ar::can_overlap_wait_preload(m, flags & 1, flags & 2, flags & 4)
                   == (flags == 7 && m > 0 && m <= 8));
        }
    }
    size_t local = 0;
    for (int dim : {kQLoraRank, kHeadDim}) {
        for (int r = 0; r < 4; ++r) {
            auto span = sharded::qkv_weight_span(r, dim, kHiddenSize, dim);
            assert(span.bytes == size_t(dim * kHiddenSize / 4));
            assert(span.offset == r * span.bytes);
            if (r == 0) local += span.bytes;
            assert(!sharded::qkv_weight_span(r, dim - 1, kHiddenSize, dim).bytes);
            assert(!sharded::qkv_weight_span(r, dim, 5121, dim).bytes);
        }
        assert(!sharded::qkv_weight_span(4, dim, kHiddenSize, dim).bytes);
    }
    assert(local == 2293760 && 3 * local * kNumLayers == 275251200);
    // TP6 uneven 32-aligned QKV shard partition inside uniform wire_cols=320:
    //   ranks 0..3: qr=224, kv=96 (320); ranks 4..5: qr=192, kv=64 (256)
    assert(sharded::shard_qkv_wire_cols(6, kQLoraRank, kHeadDim) == 320);
    assert(sharded::should_shard_qkv(6, 16, kQLoraRank, kHeadDim, true, true, false));
    assert(!sharded::should_shard_qkv(6, 16, kQLoraRank, kHeadDim, true, true, true));
    int qr_sum = 0, kv_sum = 0;
    size_t qr_bytes_sum = 0, kv_bytes_sum = 0;
    for (int r = 0; r < 6; ++r) {
        const int ql = sharded::shard_qkv_qr_local(r, 6, kQLoraRank);
        const int qo = sharded::shard_qkv_qr_offset(r, 6, kQLoraRank);
        const int kl = sharded::shard_qkv_kv_local(r, 6, kHeadDim);
        const int ko = sharded::shard_qkv_kv_offset(r, 6, kHeadDim);
        assert((ql % 32) == 0 && (kl % 32) == 0 && ql + kl <= 320);
        assert(qo == qr_sum && ko == kv_sum);
        qr_sum += ql;
        kv_sum += kl;
        const auto qs = sharded::qkv_weight_span(r, kQLoraRank, kHiddenSize, kQLoraRank, 6);
        const auto ks = sharded::qkv_weight_span(r, kHeadDim, kHiddenSize, kHeadDim, 6);
        assert(qs.offset == size_t(qo) * kHiddenSize && qs.bytes == size_t(ql) * kHiddenSize);
        assert(ks.offset == size_t(ko) * kHiddenSize && ks.bytes == size_t(kl) * kHiddenSize);
        qr_bytes_sum += qs.bytes;
        kv_bytes_sum += ks.bytes;
    }
    assert(qr_sum == kQLoraRank && kv_sum == kHeadDim);
    assert(qr_bytes_sum == size_t(kQLoraRank) * kHiddenSize);
    assert(kv_bytes_sum == size_t(kHeadDim) * kHiddenSize);
    assert(!sharded::qkv_weight_span(6, kQLoraRank, kHiddenSize, kQLoraRank, 6).bytes);
    // TP6 32-aligned uneven row-sharding for main_proj (5120) and engram.wkv (25600)
    constexpr int kEngramWkvRows = 25600;
    assert(sharded::should_shard_main_proj(6, 16, kHiddenSize, true, true));
    assert(sharded::should_shard_engram_wkv(6, 16, kEngramWkvRows, true, true, false));
    assert(!sharded::should_shard_engram_wkv(6, 16, kEngramWkvRows, true, true, true));
    for (int full_n : {kHiddenSize, kEngramWkvRows}) {
        const int wire = sharded::shard_row_wire_cols(6, full_n);
        assert((wire % 32) == 0);
        int sum = 0;
        for (int r = 0; r < 6; ++r) {
            const int loc = sharded::shard_row_local(r, 6, full_n);
            const int off = sharded::shard_row_offset(r, 6, full_n);
            assert((loc % 32) == 0 && loc > 0 && loc <= wire);
            assert(off == sum);
            sum += loc;
        }
        assert(sum == full_n);
    }
}

static void test_accounting() {
    using namespace p38a;
    std::array<uint64_t, Words> s{};
    for (int l = 0; l < kNumLayers; ++l) {
        auto* base = s.data() + p36a::offset(l, p36a::AttnMhc);
        for (int i = 0; i < p36a::Stride; ++i) base[i] = 1000 + 1000*l + i*100;
        auto* r = s.data() + offset(l, QReady);
        r[QReady] = base[p36a::AttnQkv] + 20;
        r[QDone] = r[QReady] + 30;
        r[QNorm] = r[QDone] + 5;
        r[QPath] = Direct | Sharded | Z2bQ | AgWait;
        r[QPoll] = r[QReady] + 8;
        r[WoA] = base[p36a::AttnWoAr] + 25;
        r[WoB] = r[WoA] + 30;
        r[WoPath] = Direct | Z2bA | Z2bB;
        r[MoePath] = Direct;
        r[AttnBegin] = r[WoB] + 15;
        r[AttnEnd] = r[AttnBegin] + 20;
        r[AttnOp] = static_cast<unsigned>(comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND);
        r[MoeBegin] = base[p36a::MoeAr] + 12;
        r[MoeEnd] = r[MoeBegin] + 60;
        r[MoeOp] = static_cast<unsigned>(comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP);
        r[AttnMhcStart] = r[WoB] + 1;
        r[AttnMhcEnd] = r[WoB] + 14;
    }
    s[p36a::Head] = 42000;
    s[p36a::Head + 1] = 43000;
    const auto base = p36a::summarize(s.data(), 0, kNumLayers);
    assert(base.valid);
    Trace t;
    for (int l = 0; l < kNumLayers; ++l) t.add(s.data(), l);
    assert(t.zq == 40 && t.za == 40 && t.zb == 40 && t.direct == 40 && t.shard == 40);
    assert(t.qa + t.ag + t.norms + t.qb == base.ns[p36a::AttnQkv] && t.ag == 1200);
    assert(t.ag_samples == 40 && t.ag_poll == 880);
    assert(t.wa + t.wb + t.attn.before + t.attn.poll + t.attn.tail == base.ns[p36a::AttnWoAr]);
    assert(t.moe.before + t.moe.poll + t.moe.tail == base.ns[p36a::MoeAr]);
    assert(t.attn.mhc == 520 && t.attn.deferred == 40 && t.attn.rsag == 40 && t.moe.one == 40);
    // Stale observations, non-sharded execution and alternate transports.
    s[offset(1, QPath)] = 0;
    s[offset(1, AttnBegin)] = s[offset(0, AttnBegin)];
    s[offset(1, MoeOp)] = 0;
    s[offset(1, MoePath)] = Waves;
    Trace u;
    u.add(s.data(), 1);
    assert(!u.ag && !u.ag_samples && u.norms == 35 && u.attn.other == 45 && u.moe.other == 100 && u.moe.waves == 1);
    s[offset(1, WoA)] = 0;
    s[offset(1, QNorm)] = 0;
    Trace v;
    v.add(s.data(), 1);
    assert(v.wo_other == 100 && v.q_other == 100);
}

static void test_prep() {
    using namespace p38a;
    for (int c = 1; c <= 8; ++c) assert(dspark_p17f::select_commit_bucket(c) == 8);
    uint64_t marks[PrepCount]{2000,3000,4000,5000,6000,7000,8000};
    auto p = prep_times(1000, 9000, marks);
    assert(p.valid);
    for (double t : p.us) assert(t == 1);
    marks[AgStart] = marks[AgEnd] = 800;
    p = prep_times(1000, 9000, marks);
    assert(p.valid && p.us[AgEnd] == 0 && p.us[PrepCount] == 3);
    marks[ProjStart] = 0;
    assert(prep_times(1000, 9000, marks).us[PrepCount] == 4);
    marks[GraphStart] = 3900;
    assert(!prep_times(1000, 9000, marks).valid);
}

int main() {
    test_collectives();
    test_accounting();
    test_prep();
    std::puts("PASS p38a decode wire geometry, preload gates, projection and wait accounting, prep");
}
