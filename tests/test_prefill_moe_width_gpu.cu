// tests/test_prefill_moe_width_gpu.cu - the tiled prefill MoE kernels at one expert width, on one GB10.
//
// Width 768 (one rank of world_size 3) by default, 576 (world_size 4) with -DDS41_FIXTURE_INTER=576. The 576
// build is the control: its kernels are the production ones, so a failure there is a fault of this test.
//
// Reference: the p13c kernels of ds41_decode_moe_opt.cuh. They share no code with the kernels under test, use the
// same K32 MMA chain, and world_size 3 falls back to them. Rows: the exact decoder tail of three ranks (1017, 1525,
// 2033, 2541), 2732, 4096, 5460, 5462, 7168, 8192 and 16384.
//
//   1. W1/W3: P24D with the plain queue and with the P43A queue, the pipe on four row parts and on one chunk
//      (PIPE_SINGLE). Every FP8 and UE8M0 byte of the output buffers, also past the last pair.
//      A queue built for the wrong width must fail the comparison (columns 576..767). Up to 2560 rows also the
//      hybrid of single-batch passes: p13c for experts with few rows, sized P24D queues for the others.
//   2. W2: P24A with every launch form of the runtime: Mode 1 (whole chunk), Mode 4 (halves, one fence), a fresh
//      band, and routed only with an external shared_w2. All M x 5120 floats. Then into the ring slots, as every
//      rank: the contiguous rows of a single-batch pass and the A | B rows of Mode 1.
//
// Weights are random MXFP4 with raw, one-bit and two-bit scale rows. The W2 input is the W1/W3 output.
// Exit code: 0 = every byte equal, 1 = a difference or a CUDA error.
#ifndef DS41_FIXTURE_INTER
#define DS41_FIXTURE_INTER 768
#endif
#include "w1w3_gpu_fixture.cuh"
#include "shared_w2_reference.cuh"
#include "ds41_decode_moe_opt.cuh"

namespace {
namespace opt = ds41::decode_moe_opt;
using ds41::runtime::P24aCyclic3Tx;
using ds41::runtime::P24aRawTx;
using ds41::runtime::ref_shared_w2_band_kernel;
using ds41::runtime::rt_prefill_moe_w2_p24a_kernel;

constexpr int kRows[] = {385, 593, 768, 1017, 1525, 2033, 2541, 2732, 4096, 5460, 5462, 7168, 8192, 16384};
constexpr int kTestM = 16384, kSms = 48;
constexpr size_t kTestPairs = size_t(kTestM) * 6;
static_assert(ds41::prefill_moe::has_tile_kernels(kI));

template<class T> void put(T* dst, const std::vector<T>& v) {
    CHECK_CUDA(cudaMemcpy(dst, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
}

// ------------------------------------ W1/W3 -----------------------------------

struct W1W3Ref {
    Buf<uint8_t> x{size_t(kTestM) * kH}, xs{size_t(kTestM) * kKb};
    Buf<uint32_t> ctr{4};
    Buf<int32_t> sparse{size_t(kE)}, num_sparse{1};

    // p13c reads one contiguous activation table: join the packed row parts.
    World::Bytes run(World& W, const Csr& c) {
        for (int i = 0, at = 0; i < 4 && at < c.m; ++i) {
            const int end = i < 3 ? std::min(c.m, int(W.ag4.off[i])) : c.m;
            if (end <= at) continue;
            const uint8_t* src = W.ag4.ptr[i];
            CHECK_CUDA(cudaMemcpy2D(x.p + size_t(at) * kH, kH, src, kStride, kH, end - at, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy2D(xs.p + size_t(at) * kKb, kKb, src + kH, kStride, kKb, end - at, cudaMemcpyDeviceToDevice));
            at = end;
        }
        W.clear(0x55);
        ctr.fill(0);
        CHECK_CUDA(opt::launch_decode_w1w3_p13c(x.p, xs.p, c.rows, W.rw, c.offs, c.act, W.w1.wp, W.w1.sp, W.w1.op,
            W.w3.wp, W.w3.sp, W.w3.op, W.out, W.sc, c.m, kH, kI, kSms, c.n, ctr.p, nullptr));
        return W.read();
    }
};

template <int QueueWidth>
void build_queue(World& W, const Csr& c, bool p43a) {
    w::rt_p24d_build_work_96_kernel<QueueWidth><<<1, kE>>>(c.offs, c.n, QueueWidth / 192, kCap, false, W.items, W.jobs,
        false, -1, nullptr, nullptr, nullptr, 1, p43a);
    CHECK_CUDA(cudaGetLastError());
}

void p24d(World& W, const Csr& c, int ma, bool p43a, bool queue_ready) {
    const uint8_t none[128]{};
    w::launch_prefill_moe_w1w3_p24d(W.x[0], W.x[0] + kH, c.rows, W.rw, c.offs, c.act, c.n, W.items, W.jobs, kCap, c.m,
        W.w1.tm, W.w1.sp, W.w1.op, W.w3.tm, W.w3.sp, W.w3.op, none, none, false, W.out, W.sc, kH, kI, nullptr,
        W.x[1], ma, kStride, -2, queue_ready, false, -1, false, p43a);
    CHECK_CUDA(cudaGetLastError());
}

// The launches of run_moe_sublayer for 160..2560 rows. `in` holds the rows of the last reference run.
void hybrid(World& W, W1W3Ref& in, const Csr& c, int cutoff) {
    const uint8_t none[128]{};
    CHECK_TRUE(w::use_sized_queues(c.m, kI, kCap, false, true), "no room for the sized queues");
    w::rt_p24d_build_work_96_kernel<<<1, kE>>>(c.offs, c.n, kI / 192, kCap, false, W.items, W.jobs, true, cutoff,
        in.sparse.p, in.num_sparse.p, in.ctr.p, 1);
    CHECK_CUDA(opt::launch_decode_w1w3_p13c(in.x.p, in.xs.p, c.rows, W.rw, c.offs, c.act, W.w1.wp, W.w1.sp, W.w1.op,
        W.w3.wp, W.w3.sp, W.w3.op, W.out, W.sc, c.m, kH, kI, kSms, in.num_sparse.p, in.ctr.p, nullptr, -1, in.sparse.p));
    w::launch_prefill_moe_w1w3_p24d(in.x.p, in.xs.p, c.rows, W.rw, c.offs, c.act, c.n, W.items, W.jobs, kCap, c.m,
        W.w1.tm, W.w1.sp, W.w1.op, W.w3.tm, W.w3.sp, W.w3.op, none, none, false, W.out, W.sc, kH, kI, nullptr,
        nullptr, 0, 0, 0, true, true, cutoff);
    CHECK_CUDA(cudaGetLastError());
}

int w1w3_case(World& W, W1W3Ref& ref_run, const Csr& c, const char* route) {
    const int m = c.m, ma = (m / 2) & ~7;
    int checks = 0;
    auto expect = [&](const World::Bytes& ref, const char* name, auto launch) {
        W.clear(0x55);
        launch();
        const std::string what = std::string(name) + ", " + route;
        require_equal(ref, W.read(), what.c_str(), m);
        ++checks;
    };
    W.split_single(ma, m);
    const auto ref = ref_run.run(W, c);
    expect(ref, "P24D plain queue", [&] { build_queue<kI>(W, c, false); p24d(W, c, ma, false, true); });
    expect(ref, "P43A", [&] { build_queue<kI>(W, c, true); p24d(W, c, ma, true, true); });
    if (w::use_p43a(m, kH, kI, false, 1, -1))   // the launcher picks and builds the queue itself
        expect(ref, "P43A from the launcher", [&] { p24d(W, c, ma, true, false); });
    if (m <= 2560)
        for (const int cutoff : {32, 16}) expect(ref, "p13c + sized P24D", [&] { hybrid(W, ref_run, c, cutoff); });
    // The runtime takes the pipe for one chunk from 14,336 rows. The kernel has no such limit.
    CHECK_TRUE(W.pipe_gate(c) == (m >= w::kPipeSingleMinRows), "PIPE_SINGLE gate");
    expect(ref, "PIPE_SINGLE", [&] { build_queue<kI>(W, c, true); W.launch_pipe(c); });

    const int q = (m / 4) & ~3;
    W.split(q + 4, m / 2, q - 4);
    const auto ref4 = ref_run.run(W, c);
    expect(ref4, "PIPE, four parts", [&] { build_queue<kI>(W, c, true); W.launch_pipe(c); });
    expect(ref4, "P43A, four parts", [&] {
        const uint8_t none[128]{};
        build_queue<kI>(W, c, true);
        CHECK_CUDA(w::launch_prefill_moe_w1w3_p24d_4way(W.ag4, c.rows, W.rw, c.offs, c.act, c.n, W.items, W.jobs, kCap, m,
            W.w1.tm, W.w1.sp, W.w1.op, W.w3.tm, W.w3.sp, W.w3.op, none, none, false, W.out, W.sc, kH, kI, nullptr,
            -2, true, false, false, true));
    });
    if constexpr (kI == 768) {
        // Negative control: a three-panel queue leaves columns 576..767 at the fill value.
        W.clear(0x55);
        build_queue<576>(W, c, true);
        W.launch_pipe(c);
        CHECK_TRUE(W.read() != ref4, "a queue without the fourth N panel passed the comparison");
    }
    return checks;
}

// -------------------------------------- W2 ------------------------------------

struct Tiles {
    Buf<int32_t> starts{kE + 1}, ends{kE}, ei{4096}, moff{4096}, n{1};
};

struct W2 {
    uint8_t *wt, *sc;
    uint32_t* flat;
    const uint8_t **wp, **sp;
    const uint32_t** op;
    Buf<uint8_t> sh_x{size_t(kTestM) * kI}, sh_xs{size_t(kTestM) * kKBlks};
    Buf<uint8_t> sh_w{size_t(kH) * kI}, sh_ws{size_t(kH / 32) * kKBlks};
    Buf<float> sh_out{size_t(kTestM) * kH}, ref{size_t(kTestM) * kH}, out{size_t(kTestM) * kH};
    Buf<float> band{size_t(kTestM) * 1024};
    Buf<uint32_t> ticket{size_t(kTestM) * 80}, ctr{32};
    Buf<float> own{size_t(kTestM) * 512}, tx{size_t(kTestM) * 1024}; // one band: M/W rows of at most 1024 columns, W - 1 of them
    Buf<ds41::comm::GpuRingDevState> ring{1};
    Tiles whole, half[2];

    W2() {
        std::mt19937 rng(20261222u);
        const size_t wb = size_t(kH) * kI / 2;
        CHECK_CUDA(cudaMalloc(&wt, kE * wb));
        pattern<<<768, 256>>>(wt, kE * wb, 91, 255);
        std::vector<uint8_t> raw, comp;
        std::vector<uint32_t> off;
        std::vector<size_t> base;
        build_mixed_s2_modes(kE, raw, comp, off, base, rng);
        sc = up(comp); flat = up(off);
        std::vector<const uint8_t*> h(kE), s(kE);
        std::vector<const uint32_t*> o(kE);
        for (int e = 0; e < kE; ++e) { h[e] = wt + e * wb; s[e] = sc + base[e]; o[e] = flat + size_t(e) * kH; }
        wp = up(h); sp = up(s); op = up(o);
        pattern<<<768, 256>>>(sh_x.p, sh_x.n, 5, 0xbf);
        pattern<<<768, 256>>>(sh_w.p, sh_w.n, 6, 0xbf);
        std::vector<uint8_t> a(sh_xs.n), b(sh_ws.n);
        for (auto& v : a) v = uint8_t(118 + rng() % 8);
        for (auto& v : b) v = uint8_t(118 + rng() % 8);
        put(sh_xs.p, a); put(sh_ws.p, b);
    }
    ~W2() { for (void* p : {(void*)wt, (void*)sc, (void*)flat, (void*)wp, (void*)sp, (void*)op}) cudaFree(p); }

    // Rows [lo, hi) of every expert as M128 tiles. The rows of an expert ascend, so a half is one range.
    void tiles(Tiles& t, const Csr& c, int lo, int hi) {
        std::vector<int32_t> s(kE + 1, c.h_offs.back()), e(kE, c.h_offs.back()), ei, mo;
        for (int i = 0; i < c.active; ++i) {
            const auto b = c.h_rows.begin();
            const auto at = [&](int row) { return int32_t(std::lower_bound(b + c.h_offs[i], b + c.h_offs[i + 1], row) - b); };
            s[i] = at(lo); e[i] = at(hi);
            for (int j = 0; j < e[i] - s[i]; j += 128) { ei.push_back(i); mo.push_back(j); }
        }
        const std::vector<int32_t> n{int32_t(ei.size())};
        put(t.starts.p, s); put(t.ends.p, e); put(t.ei.p, ei); put(t.moff.p, mo); put(t.n.p, n);
    }

    template <bool FUSED, bool FRESH, bool ONE_FENCE>
    void p24a(const World& W, const Csr& c, const Tiles& t, int lo, int m) {
        const int group = ds41::prefill_p16b::w2_accumulator_tiles(m);
        ctr.fill(0);
        for (int nt = 0, i = 0; nt < kH / 256; nt += group, ++i)
            rt_prefill_moe_w2_p24a_kernel<true, FUSED, false, false, P24aRawTx, FRESH, ONE_FENCE, false, kI>
                <<<kSms, 512, 65536>>>(
                    W.out, W.sc, c.rows, c.slot, t.starts.p, c.act, t.ei.p, t.moff.p, t.n.p, wp, sp, op,
                    FUSED ? nullptr : sh_out.p + size_t(lo) * kH, band.p, ticket.p, out.p + size_t(lo) * kH, ctr.p + i,
                    kH, nt, group, kH, 0, false, group, nullptr, 0, m, 0, 0, 0, t.ends.p, lo, m, -1, 0,
                    sh_x.p + size_t(lo) * kI, sh_xs.p + size_t(lo) * kKBlks, sh_w.p, sh_ws.p, m, 0, true);
        CHECK_CUDA(cudaGetLastError());
    }

    // The bands of one rank into its own part and its TX slot. Every row must be where the plan puts it, and the
    // padding rows must keep the fill value: the reservation kernel zeroes them in production.
    // Tx = P24aCyclic3Tx: row t of the pass is row trim + t of the prompt and belongs to rank (trim + t) % 3.
    template <class Tx = P24aRawTx>
    void ring_bands(const World& W, const Csr& c, const std::vector<float>& want, int self, int half_a, int trim = -1) {
        namespace p16b = ds41::prefill_p16b;
        constexpr int kWorld = ds41::prefill_moe::tile_world(kI);
        const int m = c.m;
        const auto p = p16b::plan_w2_direct_mr_bands(m, kH, 12u << 20, half_a, half_a ? m - half_a : 0, 0, trim, kWorld);
        CHECK_TRUE(p.valid, "no ring plan");
        ds41::comm::GpuRingDevState h{};
        for (auto& s : h.direct_tx_slot) { s.tx_base = tx.p; s.self_rank = uint32_t(self); s.ok = 1u; }
        CHECK_CUDA(cudaMemcpy(ring.p, &h, sizeof(h), cudaMemcpyHostToDevice));
        ctr.fill(0);
        for (int b = 0, i = 0; b < p.num_bands; ++b) {
            own.fill(0x55); tx.fill(0x55);
            for (int nt = b * p.tiles_per_band; nt < (b + 1) * p.tiles_per_band; nt += p.sub_nt, ++i) {
                const int cur = std::min(p.sub_nt, (b + 1) * p.tiles_per_band - nt);
                rt_prefill_moe_w2_p24a_kernel<true, true, false, false, Tx, false, false, false, kI>
                    <<<kSms, 512, 65536>>>(
                        W.out, W.sc, c.rows, c.slot, c.offs, c.act, whole.ei.p, whole.moff.p, whole.n.p, wp, sp, op,
                        nullptr, band.p, ticket.p, own.p, ctr.p + i, kH, nt, cur, p.band_cols, b * p.band_cols, false, cur,
                        ring.p, uint32_t(b), p.q_rows, p.split_m_a, p.split_ma_sp, p.split_mb_sp, nullptr, 0, m, trim, 0,
                        sh_x.p, sh_xs.p, sh_w.p, sh_ws.p, m, 0, true);
            }
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaDeviceSynchronize());
            const auto mine = own.get(), sent = tx.get();
            std::vector<uint8_t> hit(size_t(kWorld) * p.q_rows, 0);
            const size_t bytes = size_t(p.band_cols) * sizeof(float);
            for (int t = 0; t < m; ++t) {
                const auto d = p16b::w2_direct_mr_map_token_for<kWorld, std::is_same_v<Tx, P24aCyclic3Tx>>(
                    t, self, p.q_rows, p.band_cols, 0, p.split_m_a, p.split_ma_sp, p.split_mb_sp, trim);
                const float* got = (d.peer_k < 0 ? mine.data() : sent.data() + size_t(d.peer_k) * p.q_elems) + d.elem_off;
                if (std::memcmp(got, want.data() + size_t(t) * kH + b * p.band_cols, bytes) != 0) {
                    std::printf("MISMATCH P24A ring rank %d half_a=%d trim=%d M=%d band %d token %d\n", self, half_a, trim, m, b, t);
                    std::exit(1);
                }
                hit[size_t(d.peer_k + 1) * p.q_rows + d.local_row] = 1;
            }
            for (size_t r = 0; r < hit.size(); ++r) {
                if (hit[r]) continue;
                const float* row = (r < size_t(p.q_rows) ? mine.data() + r * p.band_cols
                                                       : sent.data() + (r - p.q_rows) * p.band_cols);
                const auto* raw = reinterpret_cast<const uint8_t*>(row);
                CHECK_TRUE(std::all_of(raw, raw + bytes, [](uint8_t v) { return v == 0x55; }), "write into a padding row");
            }
        }
    }

    int run(const World& W, const Csr& c, const char* route) {
        const int m = c.m, ma = (m * 9 / 16) & ~7;   // Mode 4 splits 16K as 9216 + 7168
        ticket.fill(0); ctr.fill(0); ref.fill(0x55); sh_out.fill(0x55);
        ref_shared_w2_band_kernel<<<dim3(kH / 128, (m + 63) / 64), 256>>>(sh_x.p, sh_xs.p, sh_w.p, sh_ws.p, sh_out.p, m, kH, 0, kH);
        CHECK_CUDA(opt::launch_decode_w2_fused_combine_p13c(W.out, W.sc, c.offs, c.act, c.n, wp, sp, op, c.rows, c.slot,
            sh_out.p, ref.p, ticket.p, ctr.p, m, kI, kH, kSms, nullptr));
        const auto want = ref.get();
        tiles(whole, c, 0, m);
        tiles(half[0], c, 0, ma);
        tiles(half[1], c, ma, m);
        int checks = 0;
        auto expect = [&](const char* name, auto launch) {
            ticket.fill(0); out.fill(0x55);
            launch();
            out.compare(want, (std::string(name) + ", " + route + ", M=" + std::to_string(m)).c_str());
            const auto left = ticket.get();
            CHECK_TRUE(std::all_of(left.begin(), left.end(), [](uint32_t v) { return v == 0u; }), "tickets left behind");
            ++checks;
        };
        expect("P24A Mode 1", [&] { p24a<true, false, false>(W, c, whole, 0, m); });
        expect("P24A Mode 4 halves", [&] {
            p24a<true, false, true>(W, c, half[0], 0, ma);
            p24a<true, false, true>(W, c, half[1], ma, m - ma);
        });
        expect("P24A fresh band", [&] { p24a<true, true, false>(W, c, whole, 0, m); });
        expect("P24A routed only", [&] { p24a<false, false, true>(W, c, whole, 0, m); });
        constexpr int kWorld = ds41::prefill_moe::tile_world(kI);
        const int align = ds41::tp::sp_half_align(kWorld), half_a = (m / 2 + align) / align * align;
        ticket.fill(0);
        for (int self = 0; self < kWorld; ++self) {
            ring_bands(W, c, want, self, 0);
            ring_bands(W, c, want, self, half_a);
            checks += 2;
            if constexpr (kWorld == 3) { // DS41_TP3_CYCLIC3_CED, at a trim offset of each kind and with 0 to 2 rows of padding
                ring_bands<P24aCyclic3Tx>(W, c, want, self, 0, 13843 + self);
                ++checks;
            }
        }
        const auto left = ticket.get();
        CHECK_TRUE(std::all_of(left.begin(), left.end(), [](uint32_t v) { return v == 0u; }), "tickets left behind");
        return checks;
    }
};

template <bool FUSED, bool FRESH, bool ONE_FENCE, class Tx = P24aRawTx> void p24a_smem() {
    CHECK_CUDA(cudaFuncSetAttribute((rt_prefill_moe_w2_p24a_kernel<true, FUSED, false, false, Tx, FRESH, ONE_FENCE, false, kI>),
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    CHECK_CUDA(cudaSetDevice(0));
    int sms = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CHECK_TRUE(sms == kSms, "this test is for GB10 (48 SMs)");
    w::init_prefill_w1w3_p24d_kernel_attributes();
    CHECK_CUDA(w::init_prefill_w1w3_pipe_kernel_attributes(kI));
    p24a_smem<true, false, false>();
    p24a_smem<true, false, true>();
    p24a_smem<true, true, false>();
    p24a_smem<false, false, true>();
    if constexpr (ds41::prefill_moe::tile_world(kI) == 3) p24a_smem<true, false, false, P24aCyclic3Tx>();

    World W;
    W1W3Ref ref;
    W2 w2;
    W.w1.synth(1, 0.4, 0.05);
    W.w3.synth(2, 0.4, 0.05);
    unsigned seed = 700;
    int w1w3_checks = 0, w2_checks = 0;
    for (const int m : kRows) {
        const std::pair<const char*, Tokens> routes[] = {
            {"uniform", sample_weights(m, std::vector<double>(kE, 1.0), ++seed)}, {"zipf 1.2", zipf(m, 1.2, ++seed)},
            {"six experts", hot_six(m, 0)}, {"six + single rows", hot_six(m, 130)}};
        for (const auto& [name, tok] : routes) {
            const Csr c(tok);
            w1w3_checks += w1w3_case(W, ref, c, name);
            ref.run(W, c);   // the W2 input
            w2_checks += w2.run(W, c, name);
        }
        std::printf("width %d, M=%5d: equal to p13c on %zu routings\n", kI, m, std::size(routes));
    }
    std::printf("PASS test_prefill_moe_width_gpu: width %d, %d W1/W3 and %d W2 comparisons, 0 ULP\n", kI, w1w3_checks, w2_checks);
    return 0;
}
