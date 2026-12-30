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
//   3. DS41_PREFILL_W2_GROUP on four ranks (576 only): a pair of chunks as the paired 32K layer has it, 9216 + 7168 +
//      9216 + 7168 rows, on routes with the counts of real layers, with topics, with equal experts and with rows of one
//      kind. The map against the one made in plain C++. With it W1/W3, the shared rows and W2 on the sorted rows give the
//      bytes of every row that p13c gives, also when the map says no and the rows keep their order. The place of the
//      shared rows in the old order is overwritten first. Then the store of the reduce on every rank, from four
//      different operands: coupled, by band, and both forms of the paired ring, against the sum in plain C++.
//
// Weights are random MXFP4 with raw, one-bit and two-bit scale rows. The W2 input is the W1/W3 output.
// Exit code: 0 = every byte equal, 1 = a difference or a CUDA error.
#ifndef DS41_FIXTURE_INTER
#define DS41_FIXTURE_INTER 768
#endif
#include "w1w3_gpu_fixture.cuh"
#include "shared_w2_reference.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_ring4_paired_rs.hpp"
#include "ds41_prefill_w2_group.cuh"
#include "w2_group_reference.hpp"

#include <memory>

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
    Buf<uint8_t> x, xs;
    Buf<uint32_t> ctr{4};
    Buf<int32_t> sparse{size_t(kE)}, num_sparse{1};
    explicit W1W3Ref(int most = kTestM) : x(size_t(most) * kH), xs(size_t(most) * kKb) {}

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

// What W2 reads: the rows of the pairs, and the activations of the shared expert.
struct W2Rows {
    const int32_t* rows;
    const uint8_t *slot, *sh_x, *sh_xs;
};

struct W2 {
    const size_t most; // rows
    uint8_t *wt, *sc;
    uint32_t* flat;
    const uint8_t **wp, **sp;
    const uint32_t** op;
    Buf<uint8_t> sh_x{most * kI}, sh_xs{most * kKBlks};
    Buf<uint8_t> sh_w{size_t(kH) * kI}, sh_ws{size_t(kH / 32) * kKBlks};
    Buf<float> sh_out{most * kH}, ref{most * kH}, out{most * kH};
    Buf<float> band{most * 1024};
    Buf<uint32_t> ticket{most * 80}, ctr{32};
    Buf<float> own{most * 512}, tx{most * 1024}; // one band: M/W rows of at most 1024 columns, W - 1 of them
    Buf<ds41::comm::GpuRingDevState> ring{1};
    Tiles whole, half[2];

    explicit W2(int rows = kTestM) : most(size_t(rows)) {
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
    void p24a(const World& W, const Csr& c, const Tiles& t, int lo, int m, const W2Rows* sorted = nullptr) {
        const W2Rows r = sorted ? *sorted : W2Rows{c.rows, c.slot, sh_x.p, sh_xs.p};
        const int group = ds41::prefill_p16b::w2_accumulator_tiles(m);
        ctr.fill(0);
        for (int nt = 0, i = 0; nt < kH / 256; nt += group, ++i)
            rt_prefill_moe_w2_p24a_kernel<true, FUSED, false, false, P24aRawTx, FRESH, ONE_FENCE, false, kI>
                <<<kSms, 512, 65536>>>(
                    W.out, W.sc, r.rows, r.slot, t.starts.p, c.act, t.ei.p, t.moff.p, t.n.p, wp, sp, op,
                    FUSED ? nullptr : sh_out.p + size_t(lo) * kH, band.p, ticket.p, out.p + size_t(lo) * kH, ctr.p + i,
                    kH, nt, group, kH, 0, false, group, nullptr, 0, m, 0, 0, 0, t.ends.p, lo, m, -1, 0,
                    r.sh_x + size_t(lo) * kI, r.sh_xs + size_t(lo) * kKBlks, sh_w.p, sh_ws.p, m, 0, true);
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

    std::vector<float> reference(const World& W, const Csr& c) {
        const int m = c.m;
        ticket.fill(0); ctr.fill(0); ref.fill(0x55); sh_out.fill(0x55);
        ref_shared_w2_band_kernel<<<dim3(kH / 128, (m + 63) / 64), 256>>>(sh_x.p, sh_xs.p, sh_w.p, sh_ws.p, sh_out.p, m, kH, 0, kH);
        CHECK_CUDA(opt::launch_decode_w2_fused_combine_p13c(W.out, W.sc, c.offs, c.act, c.n, wp, sp, op, c.rows, c.slot,
            sh_out.p, ref.p, ticket.p, ctr.p, m, kI, kH, kSms, nullptr));
        return ref.get();
    }

    int run(const World& W, const Csr& c, const char* route) {
        const int m = c.m, ma = (m * 9 / 16) & ~7;   // Mode 4 splits 16K as 9216 + 7168
        const auto want = reference(W, c);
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

// ------------------------------- W2 over sorted rows on four ranks ------------------------------

namespace wg = ds41::w2_group;
namespace refmap = w2_group_reference;

template <class T>
std::vector<T> read(const T* p, size_t n) {
    std::vector<T> v(n);
    CHECK_CUDA(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

struct Quarters {
    static constexpr int kMaxPair = 32768;
    const std::array<int, 4> parts;
    const int pair_rows;
    const wg::Layout l;
    Buf<int32_t> mem{wg::Tables::bytes(size_t(kMaxPair)) / 4 + 1};
    wg::Tables t = wg::Tables::in(mem.p, size_t(kMaxPair));
    Buf<uint8_t> old_x{size_t(kMaxPair) * kI}, old_xs{size_t(kMaxPair) * kKBlks}, new_x{size_t(kMaxPair) * kI}, new_xs{size_t(kMaxPair) * kKBlks};
    Tiles tiles;
    // The receive slots and the outputs of one rank, whose four parts lie apart.
    Buf<ds41::comm::GpuRingDevState> ring{1};
    Buf<float> own, wire;
    std::array<std::unique_ptr<Buf<uint16_t>>, 4> out;

    explicit Quarters(std::array<int, 4> p = {9216, 7168, 9216, 7168})
        : parts(p),
          pair_rows(p[0] + p[1] + p[2] + p[3]),
          l(wg::quarters(p, 4)),
          own(size_t(std::max({p[0], p[1], p[2], p[3]}) / 4) * 512),
          wire(size_t(std::max({p[0], p[1], p[2], p[3]}) / 4) * 512 * 3) {
        CHECK_TRUE(l.world == 4 && pair_rows <= kMaxPair, "no layout for the pair");
        for (size_t i = 0; i < 4; ++i) out[i] = std::make_unique<Buf<uint16_t>>(size_t(l.from[i].stride) * kH);
    }

    refmap::HostMap map(const refmap::HostCsr& h, const Csr& c, const float* rw, int self, int least, const std::string& what) {
        mem.fill(0x55);
        CHECK_CUDA(wg::launch_map({c.offs, c.act, c.n, c.rows, rw, c.slot}, l, t, self, nullptr, least));
        CHECK_CUDA(cudaDeviceSynchronize());
        int saved = 0;
        const auto want = refmap::make_quarters(l, h, self, least, &saved);
        const size_t n = h.rows.size(), places = size_t(l.places());
        refmap::HostMap got{read(t.new_of, places), read(t.old_of, places), read(t.own, size_t(l.own)), read(t.bounds, 5u * kE),
                            read(t.row13, n), read(t.row2, n), read(t.rw, n), read(t.slot, n)};
        for (int g = 0; g <= l.n_to; ++g) for (int i = c.active; i < kE; ++i) got.bounds[size_t(g * kE + i)] = want.bounds[size_t(g * kE + i)];
        const std::string wrong = refmap::check_map(l, h, got, self);
        CHECK_TRUE(wrong.empty(), (what + ": " + wrong).c_str());
        CHECK_TRUE(read(t.saved, 1)[0] == saved, (what + ": visits that the order saves").c_str());
        CHECK_TRUE(got.new_of == want.new_of && got.old_of == want.old_of && got.own == want.own && got.bounds == want.bounds &&
                   got.row13 == want.row13 && got.row2 == want.row2 && got.rw == want.rw && got.slot == want.slot, (what + ": the map").c_str());
        if (saved < least) CHECK_TRUE(got.row13 == h.rows && got.row2 == h.rows && got.rw == h.rw && got.slot == h.slot, (what + ": not the plain order").c_str());
        else CHECK_TRUE(!refmap::first_part_in_last_set(l, got), (what + ": a row of the first part in the last set").c_str());
        return got;
    }

    // Part g as the runtime builds its tiles, with the kernel's own table of bounds.
    void part_tiles(const refmap::HostMap& m, int active, int g) {
        std::vector<int32_t> s(kE + 1, 0), e(kE, 0), ei, mo;
        for (int i = 0; i < active; ++i) {
            s[size_t(i)] = m.bounds[size_t(g * kE + i)];
            e[size_t(i)] = m.bounds[size_t((g + 1) * kE + i)];
            for (int j = 0; j < e[size_t(i)] - s[size_t(i)]; j += 128) { ei.push_back(i); mo.push_back(j); }
        }
        CHECK_TRUE(ei.size() <= tiles.ei.n, "room for the tiles");
        const std::vector<int32_t> n{int32_t(ei.size())};
        put(tiles.starts.p, s); put(tiles.ends.p, e); put(tiles.ei.p, ei); put(tiles.moff.p, mo); put(tiles.n.p, n);
    }

    static uint16_t bf16(float v) {
        uint32_t b = 0;
        std::memcpy(&b, &v, 4);
        return uint16_t((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
    }

    // Every rank stores its rows from four operands. Rank r gives for old row i what `want` has for another row.
    int reduce(const std::vector<float>& want, const refmap::HostCsr& h, int least, const std::string& what) {
        using namespace ds41::comm;
        using BF = __nv_bfloat16;
        constexpr int kCols = RingRowsToParts::kBandCols;
        const auto operand = [&](int rank, int row) { return want.data() + size_t((row + rank * 4099) % pair_rows) * kH; };
        int checks = 0;
        for (int self = 0; self < 4; ++self) {
            const auto m = refmap::make_quarters(l, h, self, least);
            const std::vector<int32_t> own_rows = m.own;
            put(t.own, own_rows);
            const bool plain = m.row2 == h.rows;
            for (int form = 0; form < (plain ? 5 : 4); ++form) { // 4 = the reduce without a table
                const bool by_band = form & 1, paired = form == 2 || form == 3;
                for (auto& o : out) o->fill(0x55);
                const std::array<int, 2> bands{form, kH / kCols - 1 - form};
                for (const int b : bands) for (int g = 0, first = 0; g < 4; first += l.to[g].stride, ++g) {
                    const size_t q = size_t(l.to[g].stride) * kCols;
                    std::vector<float> mine(q), rx(3 * q);
                    const auto fill = [&](float* to, int rank, int other = -1) {
                        for (int i = 0; i < l.to[g].stride; ++i) {
                            const int row = m.old_of[size_t(l.to[g].first + self * l.to[g].stride + i)];
                            const float *x = operand(rank, row) + b * kCols, *y = other < 0 ? nullptr : operand(other, row) + b * kCols;
                            for (int k = 0; k < kCols; ++k) to[size_t(i) * kCols + size_t(k)] = y ? x[k] + y[k] : x[k];
                        }
                    };
                    fill(mine.data(), self);
                    if (paired) {
                        std::fill(rx.begin(), rx.end(), 1e30f); // the middle packet is not read
                        fill(rx.data(), self ^ 1);
                        fill(rx.data() + 2 * q, self < 2 ? 2 : 0, self < 2 ? 3 : 1);
                    } else {
                        for (int k = 0; k < 3; ++k) fill(rx.data() + size_t(k) * q, ring_peer_rank(self, k, 4));
                    }
                    put(own.p, mine); put(wire.p, rx);
                    GpuRingDevState st{};
                    const uint64_t initial = 40, seq = 41 + uint64_t(g);
                    const uint32_t band_slot = uint32_t(g) % kGpuDirectRingDecoupledBandSlots, slot = ring_slot_index(seq, initial);
                    st.initial_seq = initial;
                    st.self_rank = uint32_t(self);
                    st.gpu_seq_counter = by_band ? ~uint64_t{0} : seq;
                    st.w2_decoupled_seq[band_slot] = by_band ? seq : ~uint64_t{0};
                    st.w2_decoupled_rx_ok[band_slot] = 1u;
                    for (int k = 0; k < 3; ++k) st.rx_buf[slot][k] = reinterpret_cast<std::decay_t<decltype(st.rx_buf[slot][k])>>(wire.p + size_t(k) * q);
                    CHECK_CUDA(cudaMemcpy(ring.p, &st, sizeof(st), cudaMemcpyHostToDevice));
                    RingRowsToParts rows{t.own + first, {}, {}};
                    for (int i = 0, at = 0; i < 4; at += l.from[i].stride, ++i) {
                        rows.out[i] = reinterpret_cast<BF*>(out[size_t(i)]->p);
                        rows.first[i] = at;
                    }
                    if (form == 4) {
                        ds41_ring_reduce_rs_f32_to_bf16_direct_kernel<4, RingRowsInOrder><<<96, 256>>>(nullptr, own.p, rows.out[g], nullptr, q, kH, kCols, b * kCols, 0, 0, ring.p, RingRowsInOrder{});
                    } else if (paired) {
                        ds41_ring4_paired_reduce_kernel<RingRowsToParts><<<96, 256>>>(own.p, rows.out[0], nullptr, q, kH, kCols, b * kCols, 0, 0ull, by_band ? int(band_slot) : -1, ring.p, rows);
                    } else if (by_band) {
                        ds41_ring_reduce_rs_f32_to_bf16_direct_band_kernel<4, RingRowsToParts><<<96, 256>>>(own.p, rows.out[0], nullptr, q, kH, kCols, b * kCols, 0, ring.p, band_slot, rows);
                    } else {
                        ds41_ring_reduce_rs_f32_to_bf16_direct_kernel<4, RingRowsToParts><<<96, 256>>>(nullptr, own.p, rows.out[0], nullptr, q, kH, kCols, b * kCols, 0, 0, ring.p, rows);
                    }
                    CHECK_CUDA(cudaGetLastError());
                    CHECK_CUDA(cudaDeviceSynchronize());
                }
                // Every row of the rank at its old place, and the other bands untouched.
                size_t wrong = 0;
                for (int g = 0; g < 4; ++g) {
                    const auto got = out[size_t(g)]->get();
                    for (int i = 0; i < l.from[g].stride; ++i) {
                        const int row = l.from[g].first + self * l.from[g].stride + i;
                        const float *a = operand(0, row), *b = operand(1, row), *c = operand(2, row), *d = operand(3, row);
                        for (int k = 0; k < kH; ++k) {
                            const bool in = k / kCols == bands[0] || k / kCols == bands[1];
                            wrong += got[size_t(i) * kH + size_t(k)] != (in ? bf16((a[k] + b[k]) + (c[k] + d[k])) : uint16_t(0x5555));
                        }
                    }
                }
                if (wrong) {
                    std::printf("MISMATCH %s: rank %d, form %d of the reduce: %zu values\n", what.c_str(), self, form, wrong);
                    std::exit(1);
                }
                ++checks;
            }
        }
        return checks;
    }

    int run(World& W, W1W3Ref& p13c, W2& w2, Csr& c, int self, const std::string& what, bool stores) {
        refmap::HostCsr h{c.h_offs, read(c.act, size_t(c.active)), c.h_rows, read(W.rw, c.h_rows.size()), read(c.slot, c.h_rows.size())};
        W.split(parts[0], parts[0] + parts[1], parts[2]);
        p13c.run(W, c);
        const auto want = w2.reference(W, c);
        int saved = 0, checks = 0;
        (void)refmap::make_quarters(l, h, self, 1, &saved);
        std::printf("%s: %d visits less\n", what.c_str(), saved);
        // The verdict as the engine asks for it, and the other one.
        std::vector<int> leasts{wg::kMinSavedVisits, saved >= wg::kMinSavedVisits ? saved + 1 : saved};
        for (const int least : leasts) {
            if (least <= 0) continue; // this order saves nothing, so there is no yes
            const auto m = map(h, c, W.rw, self, least, what);
            put(old_x.p, w2.sh_x.get()); put(old_xs.p, w2.sh_xs.get());
            new_x.fill(0x55); new_xs.fill(0x55);
            const size_t half = size_t(parts[0] + parts[1]);
            CHECK_CUDA(wg::launch_shared_rows(l, t, old_x.p, old_xs.p, new_x.p, new_xs.p, kI, nullptr, old_x.p + half * kI, old_xs.p + half * kKBlks, int(half)));
            CHECK_CUDA(cudaDeviceSynchronize());
            old_x.fill(0x7f); old_xs.fill(0x7f); // nobody may read the old place now
            std::swap(c.rows, t.row13);
            std::swap(W.rw, t.rw);
            W.clear(0x55);
            W.queue(c);
            W.launch(c, true);
            std::swap(c.rows, t.row13);
            std::swap(W.rw, t.rw);
            w2.ticket.fill(0); w2.out.fill(0x55);
            const W2Rows sorted{t.row2, t.slot, new_x.p, new_xs.p};
            for (int g = 0; g < 4; ++g) {
                part_tiles(m, c.active, g);
                w2.p24a<true, false, true>(W, c, tiles, l.to[g].first, 4 * l.to[g].stride, &sorted);
                CHECK_CUDA(cudaDeviceSynchronize());
            }
            const auto got = w2.out.get();
            for (int row = 0; row < pair_rows; ++row) {
                if (std::memcmp(got.data() + size_t(row) * kH, want.data() + size_t(m.old_of[size_t(row)]) * kH, size_t(kH) * 4) != 0) {
                    std::printf("MISMATCH %s: W2 of sorted row %d, before row %d\n", what.c_str(), row, m.old_of[size_t(row)]);
                    std::exit(1);
                }
            }
            // Verify no out-of-bounds write touched the unused FP32 suffix past shorter pairs.
            constexpr uint32_t kFillSentinel = 0x55555555u;
            for (int row = pair_rows; row < kMaxPair; ++row) {
                for (int k = 0; k < kH; ++k) {
                    uint32_t bits = 0u;
                    std::memcpy(&bits, &got[size_t(row) * kH + size_t(k)], sizeof(bits));
                    if (bits != kFillSentinel) {
                        std::printf("OOB WRITE %s: unused suffix row %d col %d got 0x%08x (want 0x%08x)\n",
                                    what.c_str(), row, k, bits, kFillSentinel);
                        std::exit(1);
                    }
                }
            }
            const auto left = w2.ticket.get();
            CHECK_TRUE(std::all_of(left.begin(), left.end(), [](uint32_t v) { return v == 0u; }), "tickets left behind");
            ++checks;
            if (stores) checks += reduce(want, h, least, what);
        }
        return checks;
    }
};

// Rows of four topics that all parts have, each topic with a quarter of the experts.
Tokens four_topics(int m, unsigned seed) {
    Tokens all(static_cast<size_t>(m));
    std::mt19937 rng(seed);
    std::array<Tokens, 4> of;
    for (int k = 0; k < 4; ++k) {
        std::vector<double> p(kE, 1e-9);
        for (int e = k * kE / 4; e < (k + 1) * kE / 4; ++e) p[size_t(e)] = 1.0;
        of[size_t(k)] = sample_weights(m, p, seed + 1 + unsigned(k));
    }
    for (int r = 0; r < m; ++r) all[size_t(r)] = of[std::array<size_t, 10>{0, 1, 1, 2, 2, 2, 3, 3, 3, 3}[rng() % 10u]][size_t(r)];
    return all;
}

struct FourRanksResult {
    int numerical = 0;
    int maps      = 0;
};

FourRanksResult four_ranks(World& W) {
    constexpr int m = Quarters::kMaxPair;
    W1W3Ref p13c(m);
    W2 w2(m);
    Quarters q;
    FourRanksResult res{};
    int self = 0;
    const auto one = [&](const std::string& name, const Tokens& tok, bool stores) {
        Csr c(tok);
        res.numerical += q.run(W, p13c, w2, c, self++ & 3, name, stores);
    };
    one("topics", four_topics(m, 31), true);
    one("equal experts", sample_weights(m, std::vector<double>(kE, 1.0), 32), true);
    one("six experts", hot_six(m, 0), false);
    one("six + single rows", hot_six(m, 130), false);
    const auto routes = load_routes("tests/w1w3_routes_32k.txt");
    for (size_t i = 0; i < routes.size(); ++i) {
        const auto& r = routes[i];
        one(r.text + " " + std::to_string(r.layer), realize_counts(m, r.cnt, 90u + unsigned(i)), i == 0);
    }
    // Extended quarters() GPU parity on decimal 32,000 ({9216, 7168, 8704, 6912}),
    // partial-tile 32,752 ({9216, 7168, 9088, 7280}, 128 exchanges before A2 + partial 128-row tail),
    // 128,000 tail pair 29,696 ({9216, 7168, 7424, 5888}), and adversarial A1-sorts-last
    // 24,580 ({9216, 7168, 4096, 4100}) requiring picks before A2.
    const auto run_ext = [&](const char* name, std::array<int, 4> parts, bool adversarial, bool run_numerical) {
        const int tot = parts[0] + parts[1] + parts[2] + parts[3];
        Quarters qe(parts);
        Tokens tok(static_cast<size_t>(tot));
        if (adversarial) {
            for (int r = 0; r < tot; ++r) {
                if (r < parts[0]) tok[size_t(r)] = {0, 1, 2, 3, 4, 5};
                else {
                    const int t = r - parts[0];
                    for (int j = 0; j < 6; ++j) tok[size_t(r)][size_t(j)] = 6 + (6 * t + j) % 378;
                }
            }
        } else {
            tok = four_topics(tot, 73);
        }
        Csr ce(tok);
        const refmap::HostCsr h{ce.h_offs, read(ce.act, size_t(ce.active)), ce.h_rows,
                                read(W.rw, ce.h_rows.size()), read(ce.slot, ce.h_rows.size())};
        for (int r = 0; r < 4; ++r) {
            (void)qe.map(h, ce, W.rw, r, 1, std::string(name) + " r=" + std::to_string(r));
            ++res.maps;
        }
        if (run_numerical) {
            res.numerical += qe.run(W, p13c, w2, ce, self++ & 3, name, /*stores=*/true);
        }
    };
    run_ext("ext-32000-topics", {9216, 7168, 8704, 6912}, false, false);
    run_ext("ext-32000-adv", {9216, 7168, 8704, 6912}, true, true);
    run_ext("ext-32752-adv", {9216, 7168, 9088, 7280}, true, true);
    run_ext("ext-29696-adv", {9216, 7168, 7424, 5888}, true, true);
    run_ext("ext-24580-adv", {9216, 7168, 4096, 4100}, true, false);
    return res;
}

template <bool FUSED, bool FRESH, bool ONE_FENCE, class Tx = P24aRawTx> void p24a_smem() {
    CHECK_CUDA(cudaFuncSetAttribute((rt_prefill_moe_w2_p24a_kernel<true, FUSED, false, false, Tx, FRESH, ONE_FENCE, false, kI>),
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    (void)argc; (void)argv;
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
    W.w1.synth(1, 0.4, 0.05);
    W.w3.synth(2, 0.4, 0.05);
    FourRanksResult w2_group{};
    if constexpr (kI == 576) {
        w2_group = four_ranks(W);
        std::printf("width %d, sorted rows of a pair of chunks: %d numerical comparisons (0 ULP), %d map comparisons\n",
                    kI, w2_group.numerical, w2_group.maps);
        if (argc > 1 && std::strcmp(argv[1], "--sorted") == 0) return 0;
    }
    W1W3Ref ref;
    W2 w2;
    unsigned seed = 700;
    int w1w3_checks = 0, w2_checks = w2_group.numerical;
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
