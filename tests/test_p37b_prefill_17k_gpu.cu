// make test-p37b-gpu  (CUDA 13+, GB10). No pack or NIC required.
#include "prefill_gpu_fixture.cuh"

namespace {
void w2(bool ced) {
    using namespace ds41::runtime;
    const int m = ced ? 2414 : 16383, a = ced ? 0 : 9344;
    const int width = ced ? 1024 : 256, rows = (m + 3) / 4;
    const size_t q = size_t(rows) * width, stride = q * 4 + (ced ? 0 : c::kP16lHeaderBytes);
    const size_t codes = c::p16l_r1_codes_bytes(q);
    const auto h = build_routing(m, false, 137);
    DevRouting d, paired;
    retile(d, h, ced ? 32 : 128);
    if (ced) retile(paired, h, 64);
    Slab weights(kH * kI / 2, 48), scales(kH * 18, -124);
    Buf<uint8_t> x(m * 6 * kI), xs(m * 6 * 18), wire(3 * stride);
    Buf<float> shared(size_t(m) * kH), acc(size_t(m) * width), local(q);
    Buf<uint32_t> tickets(size_t(m) * (width / 64)), ctr(1);
    Buf<uint16_t> res(3 * q), ext(3 * q);
    Buf<comm::GpuRingDevState> ring(1);
    comm::GpuRingDevState state{};
    state.direct_tx_slot[0].tx_base = reinterpret_cast<float*>(wire.p);
    state.direct_tx_slot[0].ok = 1;
    state.direct_tx_slot[0].self_rank = 2;
    ring.put(&state);
    pattern<<<768, 256>>>(x.p, x.n, 189, 0xbf);
    xs.fill(125);
    std::vector<float> sh(shared.n);
    for (size_t i = 0; i < sh.size(); ++i) sh[i] = float(int(i % 1877) - 938) / 817.0f;
    shared.put(sh.data());
    tickets.fill();

    auto launch_ced = [&](auto pair) {
        const auto& r = pair.value ? paired : d;
        ced_w2_p24b::rt_ced_w2_direct_mr_p24b_kernel<576, 2, 2, false, decltype(pair)::value>
            <<<144, 128>>>(x.p, xs.p, r.d_rows, r.d_slot, r.d_offs, r.d_act, r.d_tei, r.d_tmo,
                r.d_nt, weights.ptrs.p, scales.ptrs.p, nullptr, shared.p, acc.p, tickets.p, local.p,
                ctr.p, kH, 1024, width, false, ring.p, 0, rows, 11);
    };
    auto test = [&](auto compressed) {
        constexpr bool enc = decltype(compressed)::value;
        using Tx = c::cuda::BandTx<enc>;
        constexpr int mode = enc ? 2 : 1;
        CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, false, mode>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p24a_kernel<false, false, false, false, Tx>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        auto run = [&](int variant) {
            ctr.fill();
            if (ced) {
                if (variant) launch_ced(std::true_type{});
                else launch_ced(std::false_type{});
            } else if (variant == 0) {
                rt_prefill_moe_w2_p16b_kernel<128, false, true, false, mode><<<48, 512, 65536>>>(
                    x.p, xs.p, d.d_rows, d.d_slot, d.d_offs, d.d_act, d.d_tei, d.d_tmo, d.d_nt,
                    weights.ptrs.p, scales.ptrs.p, nullptr, shared.p, acc.p, tickets.p, local.p, ctr.p,
                    kH, 4, 1, width, 1024, false, 1, ring.p, 0, rows, a, a/4, rows-a/4,
                    stride, codes, res.p, ext.p);
            } else {
                rt_prefill_moe_w2_p24a_kernel<false, false, false, false, Tx><<<48, 512, 65536>>>(
                    x.p, xs.p, d.d_rows, d.d_slot, d.d_offs, d.d_act, d.d_tei, d.d_tmo, d.d_nt,
                    weights.ptrs.p, scales.ptrs.p, nullptr, shared.p, acc.p, tickets.p, local.p, ctr.p,
                    kH, 4, 1, width, 1024, false, 1, ring.p, 0, rows, a, a/4, rows-a/4,
                    nullptr, 0, m, -1, 0, nullptr, nullptr, nullptr, nullptr, 0, 0,
                    variant == 2, Tx{stride, codes, res.p, ext.p});
            }
        };
        auto bench = [&](int variant) {
            wire.fill(0x57); local.fill(0x57); res.fill(0x57); ext.fill(0x57);
            const float ms = time_ms([&]{ run(variant); });
            tickets.compare(std::vector<uint32_t>(tickets.n), "ticket reset");
            return ms;
        };
        const float ref = bench(0);
        const auto l = local.get();
        const auto tx = wire.get();
        const auto r = res.get(), xtra = ext.get();
        for (int v = 1; v <= (ced ? 1 : 2); ++v) {
            const float ms = bench(v);
            local.compare(l, "local FP32"); wire.compare(tx, "peer payload and guards");
            res.compare(r, "res16"); ext.compare(xtra, "extra16");
            std::printf("%s M=%d N=%d baseline %.3f ms candidate %.3f ms hint=%d 0 ULP\n",
                ced ? "CED W2 paired" : enc ? "CDFP16 W2" : "FP32 tail W2", m, width, ref, ms, v == 2);
        }
    };
    if (!ced) test(std::true_type{});
    test(std::false_type{});
    if (!ced) {
        // Compare headerless P24A with and without the L2 hint to the
        // exact FP32 tail above, including the partially populated B quarter.
        CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p24a_kernel<false, false>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        const auto l = local.get();
        const auto tail = wire.get();
        std::vector<uint8_t> raw(wire.n, 0x57);
        for (int k = 0; k < 3; ++k)
            std::memcpy(raw.data() + k * q * 4, tail.data() + k * stride + c::kP16lHeaderBytes, q * 4);
        for (bool hint : {false, true}) {
            wire.fill(0x57); local.fill(0x57);
            const float ms = time_ms([&]{
                ctr.fill();
                rt_prefill_moe_w2_p24a_kernel<false, false><<<48, 512, 65536>>>(
                    x.p, xs.p, d.d_rows, d.d_slot, d.d_offs, d.d_act, d.d_tei, d.d_tmo, d.d_nt,
                    weights.ptrs.p, scales.ptrs.p, nullptr, shared.p, acc.p, tickets.p, local.p, ctr.p,
                    kH, 4, 1, width, 1024, false, 1, ring.p, 0, rows, a, a/4, rows-a/4,
                    nullptr, 0, m, -1, 0, nullptr, nullptr, nullptr, nullptr, 0, 0, hint);
            });
            local.compare(l, "raw local"); wire.compare(raw, "raw peers");
            tickets.compare(std::vector<uint32_t>(tickets.n), "raw ticket reset");
            std::printf("P24A raw M=%d N=%d hint=%d %.3f ms 0 ULP\n", m, width, hint, ms);
        }
    }
    d.destroy();
    if (ced) paired.destroy();
}

// Exercise the same P24A slot-5 stores with adversarial inputs. All four
// simulated ranks exchange data through direct device pointers. The real
// P16L receiver creates bitmaps, packs and applies the b-2 patches.
template<bool Enc>
__global__ void send_band(comm::GpuRingDevState* state, int band, const float* src,
                          size_t q, c::cuda::BandTx<Enc> tx) {
    const int lane = threadIdx.x;
    const size_t off = blockIdx.x * 256;
    const float4* f = reinterpret_cast<const float4*>(src + off);
    tx.store(state->direct_tx_slot[static_cast<uint32_t>(band) % comm::kGpuDirectRingSlots].tx_base, blockIdx.y, q, off, lane, f[lane], f[lane + 32]);
    if (!lane && !blockIdx.x && !blockIdx.y) state->gpu_seq_counter = band + 1;
}

void check_repair() {
    constexpr int bands = 5, cols = 256, q = 145 * cols, total = q * bands; // Multi-CTA scans and partial exponent group
    const size_t stride = c::p16l_max_slice_bytes(q), codes = c::p16l_r1_codes_bytes(q);
    constexpr int kSlots = static_cast<int>(comm::kGpuDirectRingSlots);
    Buf<uint8_t> slots(4 * kSlots * 3 * stride);
    Buf<comm::GpuRingDevState> rings(4);
    Buf<float> src(4 * total);
    Buf<uint16_t> out(4 * total);
    std::vector<float> h(src.n);
    std::vector<uint16_t> ref(out.n);
    std::mt19937 gen(37);
    for (float& x : h) x = float(int(gen() % 100003) - 50001) / 9117.0f;
    const uint32_t special[] = {0, 0x80000000u, 1, 0x7f800000u, 0xff800000u, 0x7fc01234u, 0x0000ffffu};
    for (int i = 0; i < total; ++i) {
        if (i % 41 < 7) h[i] = cdfp16::u32_to_f32(special[i % 41]);
        const int j = (i % q / cols) * cols * bands + (i / q) * cols + i % cols;
        for (int r = 0; r < 4; ++r)
            ref[r * total + j] = cdfp16::reduce4_exact_bf16_bits(h[i], h[total+i], h[2*total+i], h[3*total+i]);
    }
    out.fill(0x55); src.put(h.data()); slots.fill();
    c::cuda::P16lDirectMrWorkspace ws[4];
    comm::GpuRingDevState ds[4]{};
    auto base = [&](int rank, int s) { return slots.p + (rank * kSlots + s) * 3 * stride; };
    for (int r = 0; r < 4; ++r) {
        CHECK_TRUE(ws[r].alloc(q), "P16L workspace");
        ds[r].self_rank = r;
        for (int s = 0; s < kSlots; ++s) {
            ds[r].direct_tx_slot[s].ok = 1;
            ds[r].direct_tx_slot[s].tx_base = reinterpret_cast<float*>(base(r, s));
            for (int k = 0; k < 3; ++k)
                ds[r].rx_buf[s][k] = base(r ^ (k + 1), s) + k * stride;
        }
    }
    rings.put(ds);
    for (int b = 0; b < bands; ++b) {
        for (int r = 0; r < 4; ++r) {
            auto send = [&](auto compressed) {
                using Tx = c::cuda::BandTx<decltype(compressed)::value>;
                send_band<decltype(compressed)::value><<<dim3(q / 256, 3), 32>>>(
                    rings.p + r, b, src.p + r * total + b * q, q,
                    Tx{stride, codes, ws[r].d_res16[b % 3], ws[r].d_extra16[b % 3]});
            };
            if (c::p16l_band_is_fp32(b, bands)) send(std::false_type{});
            else send(std::true_type{});
        }
        for (int r = 0; r < 4; ++r) {
            float* cur = src.p + r * total + b * q;
            CHECK_CUDA(c::cuda::launch_p16l_wait_process_band(nullptr, rings.p + r, ws[r], b, bands,
                cur, b >= 2 ? cur - 2 * q : nullptr, out.p + r * total, nullptr,
                q, codes, c::p16l_bmap_bytes(q), stride, cols * bands, cols, 0, 4, nullptr, true));
        }
    }
    out.compare(ref, "CDFP16 repaired BF16");
    for (const auto& state : rings.get()) CHECK_TRUE(!state.fault_cached, "P16L fault");
    for (auto& x : ws) x.release();
    std::puts("CDFP16 four-rank simulated repair + FP32 tail 0 ULP");
}

__global__ void fill_bf(__nv_bfloat16* dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = __float2bfloat16_rn(float(int((i * 2387u) % 491u) - 245) / 512.0f);
}

void attention(int first, int m, int origin, int mode, bool csa) {
    const int rows = first + m;
    Buf<__nv_bfloat16> q(m * 32768), ring(3 * 128 * 512), scratch(rows * 512), out(q.n);
    Buf<uint8_t> mx(rows * 528), pool(64 * 288), fp(q.n), sc(q.n / 32);
    Buf<int> pos(m), slot(m), phys(m * 512), n(m);
    Buf<float> sinks(64), freq(32);
    fill_bf<<<512, 256>>>(q.p, int(q.n));
    fill_bf<<<256, 256>>>(ring.p, int(ring.n));
    scratch.fill(0xff);
    std::mt19937 gen(719);
    std::vector<int> positions(m), top(phys.n), counts(m);
    std::vector<uint8_t> kv(mx.n), comp(pool.n);
    std::vector<float> f(32);
    for (int i = 0; i < 32; ++i) f[i] = std::pow(10000.f, -float(i) / 32.f);
    for (int i = 0; i < m; ++i) {
        positions[i] = origin + first + i;
        counts[i] = csa ? 33 + i % 31 : 0;
    }
    for (int& x : top) x = int(gen() % 64);
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = i % 528 < 512 ? gen() & 0xbf : 123 + gen() % 5;
    for (size_t i = 0; i < comp.size(); ++i) comp[i] = i % 288 < 256 ? gen() & 255 : 123 + gen() % 5;
    mx.put(kv.data()); pool.put(comp.data()); pos.put(positions.data()); n.put(counts.data());
    phys.put(top.data()); freq.put(f.data()); slot.fill(); sinks.fill();
    auto run = [&](bool reuse, bool bf) {
        if (reuse) cq::prepare_swa_bf16(mx.p, scratch.p, first, m, nullptr);
        CHECK_CUDA(cq::launch_prefill_csa2_flash_attn_cqsp64(
            q.p, mx.p, nullptr, ring.p, nullptr, csa ? pool.p : nullptr, nullptr, nullptr, n.p,
            slot.p, pos.p, sinks.p, pack::DTYPE_F32, freq.p, bf ? out.p : nullptr, fp.p, sc.p,
            1.f / std::sqrt(512.f), m, csa ? 2 : 0, 3, csa ? 0 : -1, int(csa),
            1, nullptr, 0, origin, csa ? phys.p : nullptr, mode, reuse ? scratch.p : nullptr));
    };
    for (bool bf : {true, false}) {
        out.fill(0x55); fp.fill(0x55); sc.fill(0x55);
        run(false, bf);
        const auto ref = out.get();
        const auto bytes = fp.get(), scales = sc.get();
        out.fill(0xaa); fp.fill(0xaa); sc.fill(0xaa);
        run(true, bf);
        if (bf) out.compare(ref, "attention BF16");
        fp.compare(bytes, "attention FP8"); sc.compare(scales, "attention UE8M0");
    }
    const float before = time_ms([&]{ run(false, false); });
    const float after = time_ms([&]{ run(true, false); });
    std::printf("CQSP64 M_sp=%d first=%d origin=%d CSA=%d mode=%d MX %.3f ms BF16 incl prep %.3f ms 0 ULP\n",
                m, first, origin, csa, mode, before, after);
}
} // namespace

int main() {
    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp dev{};
    CHECK_CUDA(cudaGetDeviceProperties(&dev, 0));
    CHECK_TRUE(dev.major == 12 && dev.minor == 1, "requires sm_121a");
    CHECK_TRUE(!w::env_p24d_mtile_reuse(), "unset DS41_P24D_MTILE_REUSE for the sized queue benchmark");
    w::init_prefill_w1w3_p24d_kernel_attributes();
    check_repair();
    w2(false);
    w1w3(4096, false, false, true);
    w1w3(8192, true, false, false);
    w1w3(16384, false, false, true);
    w1w3(1398, true, true, false);
    w2(true);
    attention(0, 257, 9344, 1, false);
    attention(1760, 1760, 9344, 0, true);
    attention(2336, 2336, 0, 1, true);
    std::puts("PASS P37B");
}
