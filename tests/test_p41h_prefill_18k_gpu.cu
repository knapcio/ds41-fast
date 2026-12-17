// make test-p41h-gpu on one GB10. No weights or NIC required.
#include "prefill_gpu_fixture.cuh"
#include <array>

namespace ds41::runtime {
#include "ds41_prefill_csr_scan_ab.cuh"
}

namespace {
using namespace ds41::runtime;

// Use independent physical expert histograms. A or B may be empty for
// an active expert, but both tables must use the same compact expert ID.
template<bool split>
void check_scan(int ma, int mb, bool skew) {
    constexpr int cap = 4096 * 6;
    auto a = build_routing(ma, skew, 41), b = build_routing(mb, skew, 42);
    std::vector<int> ha(kP16aCsrBlocks * kE), hb(ha.size());
    std::vector<int> ids[2], offsets[2];
    std::array<std::vector<w::P24dWorkItem>, 3> queues;
    int active = 0;
    for (int e = 0; e < kE; ++e) {
        const int na = a.expert_ends[e] - a.expert_offs[e];
        const int nb = b.expert_ends[e] - b.expert_offs[e];
        for (int j = 0; j < na; ++j) ++ha[j % kP16aCsrBlocks * kE + e];
        for (int j = 0; j < nb; ++j) ++hb[j % kP16aCsrBlocks * kE + e];
        if (!na && !nb) continue;
        for (int half = 0; half < (split ? 2 : 1); ++half) {
            const int count = split ? (half ? nb : na) : na + nb;
            for (int j = 0; j < count; j += 128) {
                ids[half].push_back(active);
                offsets[half].push_back(j);
            }
        }
        for (int n = 0; n < 3; ++n) {
            for (int j = 0; j < na + nb; j += 96) {
                const int left = na + nb - j;
                const int q = split || left > 64 ? 0 : (left <= 32 ? 1 : 2);
                queues[q].push_back({j, uint16_t(active), uint16_t(n)});
            }
        }
        ++active;
    }
    Buf<int> ca(ha.size()), cb(hb.size()), exp(kE), starts(kE + 1), mids(kE + 1), ne(1);
    Buf<int> ei(4096), off(4096), nt(1), bei(4096), boff(4096), bnt(1), jobs(1);
    Buf<uint32_t> counters(64);
    Buf<w::P24dWorkItem> items(cap);
    ca.put(ha.data()); cb.put(hb.data()); counters.fill(0xff); items.fill(0xff);
    w::CsrWork96 work{items.p, jobs.p, 3, cap, false, !split};
    rt_moe_pack_csr_scan_ab_kernel<split><<<1, kE>>>(
        ca.p, cb.p, exp.p, starts.p, mids.p, ne.p, 128, 4096, ei.p, off.p, nt.p,
        counters.p, work, split ? bei.p : nullptr, boff.p, bnt.p);
    CHECK_CUDA(cudaGetLastError());
    CHECK_TRUE(ne.get()[0] == active, "compact count");
    for (int half = 0; half < (split ? 2 : 1); ++half) {
        CHECK_TRUE((half ? bnt : nt).get()[0] == int(ids[half].size()), "tile count");
        const auto actual = (half ? bei : ei).get(), pos = (half ? boff : off).get();
        CHECK_TRUE(std::equal(ids[half].begin(), ids[half].end(), actual.begin()), "compact tile order");
        CHECK_TRUE(std::equal(offsets[half].begin(), offsets[half].end(), pos.begin()), "tile offset");
    }
    std::vector<uint32_t> expected(64, 0);
    if (!split) std::fill(expected.begin() + 32, expected.end(), 0xffffffffu);
    counters.compare(expected, "independent counter reset");
    const auto list = items.get();
    for (int q = 0; q < (split ? 1 : 3); ++q) {
        const int base = cap - q * p37b::tail_stride(3);
        const int count = q ? list[base].m_off : jobs.get()[0];
        CHECK_TRUE(count == int(queues[q].size()), "W1W3 work count");
        for (int i = 0; i < count; ++i) {
            const auto v = list[(q ? base + 1 : 0) + i], ref = queues[q][i];
            CHECK_TRUE(v.ei == ref.ei && v.nt == ref.nt && v.m_off == ref.m_off, "W1W3 queue");
        }
    }
}

void check_w2(int m, int split, int tok_sub, bool fused, bool ced) {
    const int width = m > 4608 ? 512 : 1024, nt = width / 256, rows = (m + 3) / 4;
    const size_t q = size_t(rows) * width;
    auto h = build_routing(m, tok_sub != 0 || ced, 41, tok_sub);
    DevRouting d, paired;
    d.upload(h);
    if (ced) retile(paired, h, 64);
    Slab weights(kH * kI / 2, 73);
    std::mt19937 rng(41);
    std::vector<uint8_t> raw, blob;
    std::vector<uint32_t> offs;
    std::vector<size_t> base;
    build_mixed_s2_modes(kE, raw, blob, offs, base, rng);
    Buf<uint8_t> data(blob.size());
    Buf<uint32_t> indices(offs.size());
    Buf<const uint8_t*> scales(kE);
    Buf<const uint32_t*> tables(kE);
    std::vector<const uint8_t*> sp(kE);
    std::vector<const uint32_t*> op(kE);
    for (int i = 0; i < kE; ++i) {
        sp[i] = data.p + base[i];
        op[i] = indices.p + i * kH;
    }
    data.put(blob.data()); indices.put(offs.data()); scales.put(sp.data()); tables.put(op.data());

    Buf<uint8_t> x(m * kTopK * kI), xs(x.n / 32), sx(m * kI), ss(sx.n / 32),
                 sw(kH * kI), sws(sw.n / 1024);
    pattern<<<768, 256>>>(x.p, x.n, 81, 0xbf);
    pattern<<<512, 256>>>(sx.p, sx.n, 82, 0xbf);
    pattern<<<512, 256>>>(sw.p, sw.n, 83, 0xbf);
    xs.fill(124); ss.fill(126); sws.fill(124);
    Buf<float> external(size_t(m) * kH), acc(size_t(m) * width), local(q), wire(3 * q);
    external.fill(0x3c);
    Buf<uint32_t> tickets(size_t(m) * width / 64), ctr(1);
    Buf<comm::GpuRingDevState> ring(1);
    comm::GpuRingDevState state{};
    state.direct_tx_slot[0].tx_base = wire.p;
    state.direct_tx_slot[0].self_rank = 1;
    state.direct_tx_slot[0].ok = 1;
    ring.put(&state);
    tickets.fill();

    auto bench = [&](auto fuse, auto fast) {
        constexpr bool F = decltype(fuse)::value, P = decltype(fast)::value;
        CHECK_CUDA(cudaFuncSetAttribute(
            rt_prefill_moe_w2_p24a_kernel<true, F, false, false, P24aRawTx, P>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        local.fill(0x57); wire.fill(0x57); acc.fill(P ? 0xc3 : 0xa2);
        const float ms = time_ms([&] {
            ctr.fill();
            if (ced && P) {
                ced_w2_p24b::rt_ced_w2_direct_mr_p24b_kernel<576, 2, 2, false, true>
                    <<<144, 128>>>(x.p, xs.p, paired.d_rows, paired.d_slot, paired.d_offs, paired.d_act,
                        paired.d_tei, paired.d_tmo, paired.d_nt, weights.ptrs.p, scales.p, tables.p,
                        external.p, acc.p, tickets.p, local.p, ctr.p, kH, 1024, width, false, ring.p, 0, rows, 11);
            } else {
                rt_prefill_moe_w2_p24a_kernel<true, F, false, false, P24aRawTx, P>
                    <<<48, 512, 65536>>>(x.p, xs.p, d.d_rows, d.d_slot, d.d_offs, d.d_act,
                        d.d_tei, d.d_tmo, d.d_nt, weights.ptrs.p, scales.p, tables.p,
                        F ? nullptr : external.p, acc.p, tickets.p, local.p, ctr.p,
                        kH, 4, nt, width, 1024, false, nt, ring.p, 0, rows, split,
                        split / 4, split ? rows - split / 4 : 0, d.d_ends, tok_sub, m, ced ? 11 : -1,
                        0, sx.p, ss.p, sw.p, sws.p, m);
            }
        });
        tickets.compare(std::vector<uint32_t>(tickets.n), "ticket reset");
        return ms;
    };
    auto test = [&](auto fuse) {
        const float before = bench(fuse, std::false_type{});
        const auto l = local.get(), tx = wire.get();
        const float after = bench(fuse, std::true_type{});
        local.compare(l, "W2 local FP32");
        wire.compare(tx, "W2 three peer payloads");
        std::printf("W2 M=%d N=%d fused=%d CED=%d reference %.3f ms candidate %.3f ms 0 ULP\n",
                    m, width, int(fused), int(ced), before, after);
    };
    if (fused) test(std::true_type{});
    else test(std::false_type{});
    d.destroy();
    if (ced) paired.destroy();
}
} // namespace

int main() {
    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp dev{};
    CHECK_CUDA(cudaGetDeviceProperties(&dev, 0));
    CHECK_TRUE(dev.major == 12 && dev.minor == 1, "requires sm_121a");
    CHECK_TRUE(!w::env_p24d_mtile_reuse() && w::env_w1w3_p24d_ws_mode() == -1,
               "unset DS41_P24D_MTILE_REUSE and DS41_W1W3_P24D_WS");
    CHECK_TRUE(w::env_w1w3_p24d_grp() == 1, "unset DS41_W1W3_P24D_GRP");
    w::init_prefill_w1w3_p24d_kernel_attributes();
    for (bool skew : {false, true}) {
        check_scan<false>(2048, 2064, skew);
        check_scan<true>(9344, 7040, skew);
        check_scan<true>(131, 135, skew);
        w1w3(4112, skew, false, true, 2048, W1W3Variant::PlainSized);
        w1w3(4117, skew, false, true, 2048, W1W3Variant::MixedSized);
    }
    w1w3(4608, false, false, true, 2304, W1W3Variant::PlainSized);
    // Cover the unsized queue with both the 384T and WS (16330) kernels.
    for (int m : {4117, 8212, 16330})
        w1w3(m, true, false, false, 0, W1W3Variant::MixedM96);
    w1w3(16384, true, false, true, 9344, W1W3Variant::Prime);
    check_w2(4112, 2048, 0, true, false);
    check_w2(9344, 0, 0, false, false);
    check_w2(7040, 0, 9344, true, false);
    check_w2(2414, 0, 0, false, true);
    check_w2(636, 0, 0, false, true);
    std::puts("PASS P41H");
}
