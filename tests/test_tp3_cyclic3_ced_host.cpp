// DS41_TP3_CYCLIC3_CED: the decoder tail of an exactly trimmed prompt on cyclic rows with three ranks
// (row m belongs to rank m % 3). Checked here on the host:
//   1. every row has one owner and one slot, at every trim offset, and four ranks keep their shipped expressions
//   2. the exchange that turns block rows into cyclic rows, from one batch and from the A/B halves
//   3. the W2 ring plan: owner, slot and padding of every row
//   4. the tail itself, L20..L39 on FP32 state: cyclic rows, block rows and an untrimmed run give the same bits
//      for M = 16384, odd M and both chunks of a paired 32K prompt
//   5. the switch: values, world sizes, batch sizes
// The kernels run the same index expressions (tp::CyclicRows). Their GPU test is not part of this file.

#include "ds41_config.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_tp_layout.hpp"
#include "ds41_vision_inject.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

namespace c4   = ds41::cyclic4_ced;
namespace tp   = ds41::tp;
namespace pp   = ds41::pingpong;
namespace p16b = ds41::prefill_p16b;
namespace ring = ds41::comm;

constexpr int    W        = 3;
constexpr int    H        = ds41::kHiddenSize;
constexpr size_t kSlotCap = 12u << 20; // one peer's part of a ring slot

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

// Where the kernels look for row g of a pass that starts at `off`: in the gathered buckets of all ranks.
size_t bucket_row(int g, int off, int stride) {
    const int m = off + g, r = tp::CyclicRows<W>::owner(m);
    return size_t(r) * stride + size_t(tp::CyclicRows<W>::slot(m) - tp::CyclicRows<W>::first(off, r));
}

void test_row_ownership() {
    long rows = 0;
    const auto check = [&](int M, int off) {
        const int n = M - off, stride = c4::c4_stride(n, W);
        CHECK(stride == int(tp::sp_stride(n, W)) && stride % 2 == 0);
        std::vector<uint8_t> seen(size_t(n), 0);
        int total = 0, lo = n + 1, hi = -1;
        for (int r = 0; r < W; ++r) {
            const int first = c4::c4_l_start(off, r, W), cnt = c4::c4_count(off, M, r, W);
            CHECK(first + cnt == c4::c4_l_end(M, r, W) || cnt == 0);
            CHECK(cnt <= stride && stride - cnt <= 2);
            total += cnt; lo = std::min(lo, cnt); hi = std::max(hi, cnt);
            for (int i = 0; i < cnt; ++i) {
                const int m = tp::CyclicRows<W>::row(first + i, r), g = m - off;
                CHECK(g >= 0 && g < n && !seen[size_t(g)]);
                seen[size_t(g)] = 1;
                CHECK(tp::CyclicRows<W>::owner(m) == r && tp::CyclicRows<W>::slot(m) == first + i);
                CHECK(i == g / W && bucket_row(g, off, stride) == size_t(r) * stride + i); // slot of the W2 map
            }
            // Slots behind the last row name rows that do not exist: the packing kernels zero those.
            for (int i = cnt; i < stride; ++i) CHECK(tp::CyclicRows<W>::row(first + i, r) >= M);
        }
        CHECK(total == n && hi - lo <= 1);
        rows += n;
    };
    for (int M = 1; M <= 400; ++M) for (int off = 0; off < M; ++off) check(M, off);
    for (int M : {2541, 4096, 4102, 8191, 8192, 9216, 12289, 16383, 16384}) {
        for (int off = 0; off < 7; ++off) check(M, off);
        for (int L = 20; L < ds41::kNumLayers; ++L) check(M, std::max(0, M - c4::ced_win_tail(L)));
        for (int off = 1; off < M; off += 131) check(M, off);
    }
    // A smaller tail starts a whole number of slots later: the trim moves no row between ranks.
    for (int off = 0; off < 40; ++off) for (int sub = off; sub < 400; ++sub) for (int r = 0; r < W; ++r) {
        CHECK(c4::c4_l_start(off, r, W) + c4::c4_delta_local(off, sub, r, W) == c4::c4_l_start(sub, r, W));
    }
    // Four ranks: the template and the default argument are the shipped expressions.
    for (int m = 0; m < 20000; ++m) {
        CHECK(tp::CyclicRows<4>::owner(m) == (m & 3) && tp::CyclicRows<4>::slot(m) == (m >> 2));
        CHECK(tp::CyclicRows<4>::owner(m) == c4::c4_owner(m) && tp::CyclicRows<4>::slot(m) == c4::c4_local_slot(m));
        for (int r = 0; r < 4; ++r) {
            CHECK(tp::CyclicRows<4>::first(m, r) == ((m <= 0) ? 0 : ((m + 3 - r) >> 2)) &&
                  tp::CyclicRows<4>::first(m, r) == c4::c4_l_start(m, r) && c4::c4_l_start(m, r) == c4::c4_l_start(m, r, 4));
            CHECK(tp::CyclicRows<4>::row(m, r) == ((m << 2) | r) && tp::CyclicRows<4>::row(m, r) == c4::c4_global_row(r, m));
        }
        CHECK(c4::c4_stride(m) == (m + 3) / 4);
    }
    // The image mask of the router names the same rows.
    for (int off : {0, 1, 2, 3, 13843}) for (int r = 0; r < W; ++r) for (int i = 0; i < 9; ++i) {
        const auto map = ds41::vision::compute_vision_router_mask_map(true, true, off, 0, 0, r, W);
        CHECK(map.orig_row(i) == tp::CyclicRows<W>::row(c4::c4_l_start(off, r, W) + i, r));
    }
    std::printf("[PASS] one owner and one slot for each of %ld rows, four ranks unchanged\n", rows);
}

// Block rows of [lo, hi) with new rows from `off` -> cyclic rows, with the plan, the ring and both kernels. Adds the
// rows to `out[rank]`, which starts at the first slot of `new_off`.
void exchange(int lo, int hi, int off, int new_off, std::array<std::vector<int>, W>& out) {
    std::array<c4::BlockToCyclic4Plan, W> plan;
    for (int r = 0; r < W; ++r) plan[r] = c4::BlockToCyclic4Plan::build(lo, off, hi, r, W);
    const int cap = plan[0].pair_cap;
    for (const auto& p : plan) CHECK(p.pair_cap == cap); // the ranks have to post the same size
    CHECK(cap > 0 && cap <= (int(tp::sp_stride(hi - lo, W)) + 2) / 3 + 1);
    std::array<std::vector<int>, W> tx, rx;
    for (auto* v : {&tx, &rx}) for (auto& b : *v) b.assign(size_t(W) * cap, -1);
    for (int src = 0; src < W; ++src) {
        const auto own = tp::sp_rows(hi - lo, src, W);
        for (int dst = 0; dst < W; ++dst) for (int i = 0; i < plan[src].send_r.cnt[dst]; ++i) {
            const int m = tp::CyclicRows<W>::row(plan[src].send_r.l_beg[dst] + i, dst);
            CHECK(m >= off && m - lo >= own.first && m - lo < own.first + own.size()); // the sender holds this row
            tx[src][size_t(dst) * cap + i] = m;
        }
    }
    for (int src = 0; src < W; ++src) for (int dst = 0; dst < W; ++dst)
        std::copy_n(tx[src].begin() + dst * cap, cap, rx[dst].begin() + src * cap);
    for (int dst = 0; dst < W; ++dst) for (int src = 0; src < W; ++src) for (int i = 0; i < plan[dst].recv_r.cnt[src]; ++i) {
        const int slot = plan[dst].recv_r.l_beg[src] + i - c4::c4_l_start(new_off, dst, W);
        CHECK(slot >= 0 && slot < int(out[dst].size()) && out[dst][slot] == -1);
        out[dst][slot] = rx[dst][size_t(src) * cap + i];
    }
}

std::array<std::vector<int>, W> cyclic_rows(int new_off, int M) {
    std::array<std::vector<int>, W> out;
    for (int r = 0; r < W; ++r) out[r].assign(size_t(c4::c4_count(new_off, M, r, W)), -1);
    return out;
}
void check_cyclic(const std::array<std::vector<int>, W>& got, int new_off) {
    for (int r = 0; r < W; ++r) for (size_t i = 0; i < got[r].size(); ++i)
        CHECK(got[r][i] == tp::CyclicRows<W>::row(c4::c4_l_start(new_off, r, W) + int(i), r));
}

// The rows of every entry of the tail, as forward_tokens() takes it.
std::array<std::vector<int>, W> enter_tail(int M, int ma, int new_off) {
    auto got = cyclic_rows(new_off, M);
    if (ma > 0 && new_off < ma) { // rows of both halves survive
        exchange(0, ma, new_off, new_off, got);
        exchange(ma, M, ma, new_off, got);
    } else {
        exchange(ma, M, new_off, new_off, got); // one batch, or the B half alone
    }
    check_cyclic(got, new_off);
    return got;
}

int split_a(int M) {
    return M <= 8192 ? 0 : pp::compute_h16_asymmetric_split(M, true, 1024, 0, pp::kSlotBytesPerRound, W).a_tokens;
}

void test_block_to_cyclic() {
    int n = 0;
    for (int M : {640, 763, 1024, 2541, 4096, 4102, 8191, 8192}) {
        for (int off = 0; off < 9; ++off, ++n) (void)enter_tail(M, 0, off);
        for (int off = 131; off < M - 128; off += 131, ++n) (void)enter_tail(M, 0, off);
    }
    for (int M = 8193; M <= 16384; M += 91) {
        const int ma = split_a(M);
        CHECK(ma > 0 && ma < M && ma % 6 == 0);
        for (int off : {0, 1, 2, ma - 1, ma, ma + 1, M - c4::ced_win_tail(20), M - 640}) { (void)enter_tail(M, ma, off); ++n; }
    }
    std::printf("[PASS] block rows to cyclic rows: %d exchanges\n", n);
}

// Every row of a pass has one place, in the TX part of its owner, and every place without a row is one that the ring
// zeroes. The ring may also zero places of real rows: the kernel stores those afterwards.
void test_w2_plan() {
    int n = 0;
    for (int M = 24; M <= 16384; M = M < 700 ? M + 1 : M + 409) for (int off : {0, 1, 2, 3, 4, 5, 127, 13843}) {
        const auto p = p16b::plan_w2_direct_mr_bands(M, H, kSlotCap, 0, 0, 0, off, W);
        const auto block = p16b::plan_w2_direct_mr_bands(M, H, kSlotCap, 0, 0, 0, -1, W);
        CHECK(p.valid && block.valid && p.c4_trim_off == off && p.q_rows == c4::c4_stride(M, W));
        // Same bands as the block split, so the same kernel sweeps the same columns.
        CHECK(p.num_bands == block.num_bands && p.band_cols == block.band_cols && p.sub_nt == block.sub_nt &&
              p.q_bytes == block.q_bytes && p.q_rows == block.q_rows);
        CHECK(p.pad_zero_start_row + p.pad_zero_rows == p.q_rows && p.pad_zero_rows <= 2);
        CHECK(p.pad_zero_count == size_t(p.pad_zero_rows) * p.band_cols &&
              p.pad_zero_start_elem == size_t(p.pad_zero_start_row) * p.band_cols);
        for (int self = 0; self < W; ++self) {
            std::vector<uint8_t> hit(size_t(W) * p.q_rows, 0);
            for (int t = 0; t < M; ++t) {
                const auto d = p16b::w2_direct_mr_map_token_for<3, true>(t, self, p.q_rows, p.band_cols, 7, 0, 0, 0, off);
                CHECK(d.owner_rank == (off + t) % 3 && size_t(d.owner_rank) * p.q_rows + d.local_row == bucket_row(t, off, p.q_rows));
                CHECK(d.elem_off == size_t(d.local_row) * p.band_cols + 7u && (d.owner_rank == self) == (d.peer_k < 0));
                if (d.peer_k >= 0) CHECK(d.peer_k < W - 1 && ring::ring_peer_rank(self, d.peer_k, W) == d.owner_rank);
                uint8_t& h = hit[size_t(d.owner_rank) * p.q_rows + d.local_row];
                CHECK(h == 0);
                h = 1;
            }
            for (int r = 0; r < W; ++r) for (int row = 0; row < p.q_rows; ++row) {
                const bool zeroed = ((p.pad_rank_mask >> r) & 1u) != 0u && row >= p.pad_zero_start_row;
                CHECK(hit[size_t(r) * p.q_rows + row] == 1 || zeroed);
            }
        }
        ++n;
    }
    CHECK(!p16b::plan_w2_direct_mr_bands(8192, H, kSlotCap, 4224, 3968, 0, 0, W).valid); // never together with a split
    // The block map of three ranks ignores the offset, and four ranks keep their own function.
    for (int t = 0; t < 4096; t += 5) {
        const auto a = p16b::w2_direct_mr_map_token_for<4>(t, 1, 1024, 512, 3, 0, 0, 0, 13843);
        const auto b = p16b::w2_direct_mr_map_token(t, 1, 1024, 512, 3, 0, 0, 0, 13843);
        CHECK(a.owner_rank == b.owner_rank && a.peer_k == b.peer_k && a.elem_off == b.elem_off && a.owner_rank == ((13843 + t) & 3));
    }
    std::printf("[PASS] W2 ring plan on cyclic rows: %d plans\n", n);
}

// ---- The tail on real numbers -------------------------------------------------------------------------------------
// A small model with the data flow of the real one: a row reads the keys of the 128 positions up to its own, then every
// rank adds its share of the experts and the owner sums the three shares in rank order. FP32 sums depend on the order,
// so a row that is summed by another rank, from another place or in another order shows up in the bits.
// The functions stay out of line, so every caller runs the same instructions (a compiler may fuse a * b + c or not).
#define NOINLINE __attribute__((noinline))
constexpr int kCols = 2;
using Vec = std::array<float, kCols>;

float hash01(uint32_t a, uint32_t b) {
    uint32_t x = a * 2654435761u ^ (b + 0x9E3779B9u) * 2246822519u;
    x ^= x >> 15; x *= 2869860233u; x ^= x >> 13;
    return float(x & 0xFFFFFFu) * (1.0f / 16777216.0f) - 0.5f;
}
Vec start_row(int pos) { return {hash01(uint32_t(pos), 1u), 3.0f * hash01(uint32_t(pos), 2u)}; }
NOINLINE Vec key_of(const Vec& h, int L) { return {h[0] * 0.7f + h[1] * hash01(uint32_t(L), 7u), h[1] * 1.1f - h[0] * 0.3f}; }
Vec cached_key(int pos, int L) { return {hash01(uint32_t(pos), 100u + uint32_t(L)), hash01(uint32_t(pos), 200u + uint32_t(L))}; }
// `keys` holds positions key0.. of this pass; positions below p0 come from the cache of earlier chunks. A position between
// them was trimmed: its key is NaN, so a trim that takes too much shows up in the bits.
NOINLINE Vec attend(const Vec& h, int pos, int L, const std::vector<Vec>& keys, int key0, int p0) {
    Vec s{0.0f, 0.0f};
    for (int q = std::max(0, pos - (ds41::kSwaWindow - 1)); q <= pos; ++q) {
        Vec k;
        if (q < p0) k = cached_key(q, L);
        else if (q >= key0) k = keys[size_t(q - key0)];
        else k = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
        const float w = hash01(uint32_t(pos - q), uint32_t(L));
        for (int c = 0; c < kCols; ++c) s[c] = std::fma(k[c], w, s[c]);
    }
    return {h[0] + 0.4f * s[0], h[1] - 0.3f * s[1]};
}
NOINLINE Vec expert_share(const Vec& h, int rank, int L) {
    const float g = 1.0f + 0.37f * float(rank) + 0.01f * float(L);
    return {std::sin(h[0] * g + h[1]) * (rank == 1 ? 31.0f : 0.9f), std::cos(h[1] * g) * (rank == 2 ? 0.013f : 1.7f)};
}
NOINLINE Vec ffn(const Vec& h, const Vec& sum) { return {h[0] * 0.5f + sum[0] * 0.03f, h[1] * 0.5f + sum[1] * 0.3f}; }

struct Prompt { int M, p0, total, ma; }; // a chunk of M rows at position p0, the prompt has `total` tokens

int tail_off(const Prompt& c, int tail, int cur) { // compute_ced_exact_off()
    const int raw = std::max(0, c.total - tail) - c.p0;
    if (raw <= cur) return cur;
    if (raw >= c.M) return c.M;
    return c.M <= 128 ? cur : raw;
}

// No trimming, no ranks: every row through all layers. The rows behind each layer.
std::vector<std::vector<Vec>> run_full(const Prompt& c) {
    std::vector<std::vector<Vec>> trace;
    std::vector<Vec> h(size_t(c.M)), k(size_t(c.M));
    for (int m = 0; m < c.M; ++m) h[m] = start_row(c.p0 + m);
    for (int L = 20; L < ds41::kNumLayers; ++L) {
        for (int m = 0; m < c.M; ++m) k[m] = key_of(h[m], L);
        for (int m = 0; m < c.M; ++m) {
            const Vec a = attend(h[m], c.p0 + m, L, k, c.p0, c.p0);
            Vec s[W];
            for (int r = 0; r < W; ++r) s[r] = expert_share(a, r, L);
            h[m] = ffn(a, {(s[0][0] + s[1][0]) + s[2][0], (s[0][1] + s[1][1]) + s[2][1]});
        }
        trace.push_back(h);
    }
    return trace;
}

struct TailResult { int layers = 0, cyclic_layers = 0, min_split = 1 << 30; long rows = 0; };

// The trimmed tail, layer by layer as forward_tokens() runs it. Every row that the last token can still see is compared
// with the untrimmed run. Without `cyclic`: today's block tail, which crops at L20/24/28/32 and leaves the split at L36.
// With it: from the first of those layers that trims, each rank keeps its rows m % 3 in slots and trims at every layer.
// Rows that a rank must not touch are NaN.
TailResult run_tail(const Prompt& c, bool cyclic, const std::vector<std::vector<Vec>>& full) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float kStale = 12345.0f;
    constexpr int kSpMinRows = 256; // of a split pass with three ranks, sp_min_rows_from_env()
    TailResult out;
    CHECK(c.M >= kSpMinRows && (!cyclic || c4::cyclic3_chunk_ok(c.M, c.total - c.p0 - c.M, kSpMinRows)));
    CHECK(c4::ced_c4_exit_layer(W) == 36);
    bool sp = true, cyc = false;
    int off = 0, base = 0, need = 0; // `need`: first row that the last token can see
    std::array<std::vector<Vec>, W> own; // cyclic: rows of a rank from slot c4_l_start(base)
    std::vector<Vec> all(size_t(c.M));
    for (int m = 0; m < c.M; ++m) all[m] = start_row(c.p0 + m);
    const auto slot0 = [&](int r, int o) { return c4::c4_l_start(o, r, W) - c4::c4_l_start(base, r, W); };

    for (int L = 20; L < ds41::kNumLayers; ++L) {
        const bool crop = L % 4 == 0 && L < 36; // layers where block rows may move
        const int cut = (!sp || cyc || crop || L == 36) ? tail_off(c, c4::ced_win_tail(L), off) : off;
        if (cut >= c.M) return out; // a chunk before the last one: no row is needed any more
        if (cyclic && sp && !cyc && crop && (cut > off || tail_off(c, c4::ced_compute_tail(L), cut) > cut)) {
            std::array<std::vector<int>, W> rows;
            if (L == 20) rows = enter_tail(c.M, c.ma, cut);
            else { rows = cyclic_rows(cut, c.M); exchange(off, c.M, cut, cut, rows); check_cyclic(rows, cut); }
            for (int r = 0; r < W; ++r) for (int m : rows[r]) own[r].push_back(all[m]);
            std::fill(all.begin(), all.end(), Vec{nan, nan});
            base = cut;
            cyc = true;
        }
        for (int m = off; m < cut && !cyc; ++m) all[m] = {nan, nan};
        off = cut;
        const int n = c.M - off;
        if (sp && L >= 36) { // gather, then every rank computes every row
            if (cyc) {
                const int stride = c4::c4_stride(n, W);
                std::vector<Vec> buckets(size_t(W) * stride, Vec{nan, nan});
                for (int r = 0; r < W; ++r)
                    std::copy_n(own[r].begin() + slot0(r, off), c4::c4_count(off, c.M, r, W), buckets.begin() + r * stride);
                for (int g = 0; g < n; ++g) all[off + g] = buckets[bucket_row(g, off, stride)];
            }
            sp = cyc = false;
        }
        out.cyclic_layers += cyc;
        if (sp) out.min_split = std::min(out.min_split, n);
        const int stride = int(tp::sp_stride(n, W));
        // Keys: each owner computes its rows, all ranks gather them.
        std::vector<Vec> keys(size_t(n), Vec{nan, nan});
        if (cyc) {
            std::vector<Vec> buckets(size_t(W) * stride, Vec{nan, nan});
            for (int r = 0; r < W; ++r) for (int i = 0; i < c4::c4_count(off, c.M, r, W); ++i)
                buckets[size_t(r) * stride + i] = key_of(own[r][slot0(r, off) + i], L);
            for (int g = 0; g < n; ++g) keys[g] = buckets[bucket_row(g, off, stride)];
        } else {
            for (int g = 0; g < n; ++g) keys[g] = key_of(all[off + g], L);
        }
        need = tail_off(c, c4::ced_compute_tail(L), need);
        if (need >= c.M) return out;
        const int q_off = (sp && !cyc) ? off : need; // blocks are not trimmed inside a layer
        CHECK(q_off <= need);
        const int nq = c.M - q_off;
        // Attention of the rows that go on, by their owner. The experts then see every row.
        std::vector<Vec> att(size_t(nq), Vec{nan, nan});
        for (int g = 0; g < nq; ++g) {
            const int m = q_off + g;
            Vec h = all[m];
            if (cyc) {
                const int r = tp::CyclicRows<W>::owner(m);
                h = own[r][slot0(r, off) + c4::c4_delta_local(off, q_off, r, W) + g / W];
            }
            att[g] = attend(h, c.p0 + m, L, keys, c.p0 + off, c.p0);
        }
        // W2 through the ring plan: each rank writes its share of every row, the owner sums in rank order.
        const auto p = p16b::plan_w2_direct_mr_bands(nq, H, kSlotCap, 0, 0, 0, cyc ? q_off : -1, W);
        const bool wired = sp && p.valid;
        std::vector<Vec> sum(static_cast<size_t>(nq));
        if (wired) {
            const size_t part = size_t(p.q_rows) * kCols;
            std::vector<std::vector<float>> mine(W, std::vector<float>(part, nan)), tx(W, std::vector<float>(part * 2, kStale));
            for (int self = 0; self < W; ++self) {
                for (int k = 0; k < W - 1; ++k) if ((p.pad_rank_mask >> ring::ring_peer_rank(self, k, W)) & 1u)
                    for (size_t i = size_t(p.pad_zero_start_row) * kCols; i < part; ++i) tx[self][k * part + i] = 0.0f;
                for (int t = 0; t < nq; ++t) {
                    const Vec v = expert_share(att[t], self, L);
                    for (int col = 0; col < kCols; ++col) {
                        const auto d = cyc ? p16b::w2_direct_mr_map_token_for<3, true>(t, self, p.q_rows, kCols, col, 0, 0, 0, q_off)
                                           : p16b::w2_direct_mr_map_token_for<3>(t, self, p.q_rows, kCols, col, 0, 0, 0, -1);
                        (d.peer_k < 0 ? mine[self][d.elem_off] : tx[self][size_t(d.peer_k) * part + d.elem_off]) = v[col];
                    }
                }
                for (float v : tx[self]) CHECK(v != kStale); // every place on the wire was written or zeroed
            }
            for (int self = 0; self < W; ++self) {
                const float* in[W];
                in[self] = mine[self].data();
                for (int k = 0; k < W - 1; ++k) {
                    const int peer = ring::ring_peer_rank(self, k, W);
                    in[peer] = tx[peer].data() + size_t(ring::ring_peer_index(peer, self, W)) * part;
                }
                const int first = cyc ? 0 : int(tp::sp_rows(nq, self, W).first);
                const int cnt = cyc ? c4::c4_count(q_off, c.M, self, W) : int(tp::sp_rows(nq, self, W).size());
                for (int i = 0; i < cnt; ++i) {
                    const int g = cyc ? tp::CyclicRows<W>::row(c4::c4_l_start(q_off, self, W) + i, self) - q_off : first + i;
                    for (int col = 0; col < kCols; ++col) {
                        const size_t e = size_t(i) * kCols + col;
                        sum[g][col] = (in[0][e] + in[1][e]) + in[2][e];
                    }
                }
            }
        } else {
            for (int g = 0; g < nq; ++g) {
                Vec s[W];
                for (int r = 0; r < W; ++r) s[r] = expert_share(att[g], r, L);
                sum[g] = {(s[0][0] + s[1][0]) + s[2][0], (s[0][1] + s[1][1]) + s[2][1]};
            }
        }
        for (int g = 0; g < nq; ++g) {
            const int m = q_off + g;
            const Vec v = ffn(att[g], sum[g]);
            if (cyc) { const int r = tp::CyclicRows<W>::owner(m); own[r][slot0(r, q_off) + g / W] = v; }
            else all[m] = v;
            if (m >= need) CHECK(std::memcmp(&v, &full[size_t(L - 20)][size_t(m)], sizeof(Vec)) == 0);
        }
        out.layers += 1;
        out.rows += c.M - need;
        // Rows that are not needed any more: nothing may read them again.
        for (int m = off; m < q_off; ++m) {
            if (cyc) { const int r = tp::CyclicRows<W>::owner(m); own[r][slot0(r, off) + (m - off) / W] = {nan, nan}; }
            else all[m] = {nan, nan};
        }
        off = q_off;
    }
    CHECK(!sp && off == c.M - 1);
    return out;
}

void test_tail_bits() {
    const auto chunk = [](int M, int p0, int total) { return Prompt{M, p0, total, split_a(M)}; };
    const struct { const char* name; Prompt c; } runs[] = {
        {"M = 16384", chunk(16384, 0, 16384)},
        {"odd M = 16383", chunk(16383, 0, 16383)},
        {"odd M = 8193, both halves survive", {8193, 0, 8193, 6144}},
        {"M = 8192, tail inside the second half", {8192, 0, 8192, 4224}},
        {"M = 4102", chunk(4102, 0, 4102)},
        {"M = 2541, nothing to trim at L20", chunk(2541, 0, 2541)},
        {"odd M = 1023", chunk(1023, 0, 1023)},
        {"16484 in all, first chunk", chunk(16384, 0, 16384 + 100)},
        {"paired 32K, second chunk", chunk(16384, 16384, 32768)},
        {"paired 32K, odd second chunk", chunk(16381, 16384, 32765)},
        {"last chunk of 128K", chunk(4096, 126976, 131072)},
    };
    for (const auto& t : runs) {
        const auto full = run_full(t.c);
        const auto block = run_tail(t.c, false, full), cyclic = run_tail(t.c, true, full);
        CHECK(cyclic.min_split >= c4::kCyclic3MinRows);
        CHECK(block.layers == cyclic.layers && block.rows == cyclic.rows && cyclic.rows > 0 && block.cyclic_layers == 0);
        CHECK(cyclic.layers == (t.c.p0 + t.c.M == t.c.total ? 20 : cyclic.layers) && cyclic.cyclic_layers > 0);
        std::printf("       %-38s %2d of %2d layers on cyclic rows, %ld row results, 0 bits differ\n", t.name,
                    cyclic.cyclic_layers, cyclic.layers, cyclic.rows);
    }
    // A first chunk of 32K has no row that the last token can see: nothing of the tail runs.
    CHECK(tail_off(chunk(16384, 0, 32768), c4::ced_win_tail(20), 0) == 16384);
    // The model tells orders apart: (r0 + r1) + r2 is not r0 + (r1 + r2) for some row.
    int differ = 0;
    for (int m = 0; m < 1000; ++m) {
        const Vec h = start_row(m), a = expert_share(h, 0, 20), b = expert_share(h, 1, 20), d = expert_share(h, 2, 20);
        differ += (a[0] + b[0]) + d[0] != a[0] + (b[0] + d[0]);
    }
    CHECK(differ > 50);
    std::printf("[PASS] L20..L39: cyclic rows, block rows and the untrimmed run agree bit for bit\n");
}

void test_switch() {
    const auto with = [](const char* v, int world, int batch) {
        if (v == nullptr) unsetenv(c4::kTp3Cyclic3Env); else setenv(c4::kTp3Cyclic3Env, v, 1);
        return c4::cyclic_tail_on(world, batch);
    };
    CHECK(std::strcmp(c4::kTp3Cyclic3Env, "DS41_TP3_CYCLIC3_CED") == 0);
    unsetenv("DS41_CED_CYCLIC4_SP");
    for (const char* v : {static_cast<const char*>(nullptr), "", "1"}) CHECK(with(v, 3, 16384));
    for (const char* v : {"0", "false", "no"}) CHECK(!with(v, 3, 16384));
    CHECK(with("1", 3, 16384) && with("1", 3, 8192) && with("1", 3, 4096));
    for (const char* v : {static_cast<const char*>(nullptr), "0", "1"}) {
        CHECK(with(v, 4, 16384) && with(v, 4, 1024)); // four ranks do not read it
        CHECK(!with(v, 2, 16384) && !with(v, 1, 16384));
    }
    setenv("DS41_CED_CYCLIC4_SP", "0", 1);
    CHECK(with("1", 3, 16384) && !with("1", 4, 16384)); // and three ranks do not read theirs
    unsetenv("DS41_CED_CYCLIC4_SP");
    // Three banks of batch / 3 rows hold the 848 rows of the longest tail from 2544 tokens on.
    CHECK(c4::c4_stride(c4::ced_win_tail(20), W) == 848 && !c4::cyclic3_banks_fit(2543) && c4::cyclic3_banks_fit(2544));
    CHECK(!with("1", 3, 2048));
    unsetenv(c4::kTp3Cyclic3Env);
    // Which chunks: replay the crops of the block tail. A chunk may only be cyclic if the block tail stays split up to L35.
    int cyclic = 0;
    for (int sp_min : {256, 640}) for (int M = 129; M <= 4096; M += 13) for (int behind = 0; behind <= 2700; behind += 7) {
        const Prompt c{M, 0, M + behind, 0};
        const auto left = [&](int L) { return M - tail_off(c, c4::ced_win_tail(L), 0); };
        bool block_split = M >= sp_min;
        for (int L : {20, 24, 28, 32}) block_split = block_split && left(L) >= sp_min;
        const bool ok = c4::cyclic3_chunk_ok(M, behind, sp_min);
        CHECK(!ok || (block_split && left(35) >= c4::kCyclic3MinRows));
        CHECK(ok || !block_split || left(35) < c4::kCyclic3MinRows);
        cyclic += ok;
    }
    CHECK(cyclic > 1000 && c4::cyclic3_chunk_ok(16384, 0, 256) && c4::cyclic3_chunk_ok(16384, 136, 256));
    CHECK(!c4::cyclic3_chunk_ok(16384, 137, 256) && !c4::cyclic3_chunk_ok(16384, 16384, 256) && !c4::cyclic3_chunk_ok(16384, -1, 256));
    CHECK(c4::cyclic3_chunk_ok(500, 0, 256) && !c4::cyclic3_chunk_ok(499, 0, 256) && !c4::cyclic3_chunk_ok(600, 0, 640));
    setenv("DS41_CED_C4_EXIT_LAYER", "37", 1);
    CHECK(c4::ced_c4_exit_layer(3) == 36 && c4::ced_c4_exit_layer(4) == 37);
    unsetenv("DS41_CED_C4_EXIT_LAYER");
    for (int L = 20; L < 36; ++L) { // the gathered keys and the 64-head weights fit in every batch size that turns it on
        const int win = c4::ced_win_tail(L), q = c4::ced_compute_tail(L);
        for (int batch : {2544, 4096, 8192, 16384})
            CHECK(ds41::prefill_cqsp64::dec_cqsp64_scratch_fits(win, c4::c4_stride(win, W), c4::c4_stride(q, W), batch, W));
    }
    std::printf("[PASS] DS41_TP3_CYCLIC3_CED: off by default, three ranks only, 2544 batch tokens or more\n");
}

} // namespace

int main() {
    test_row_ownership();
    test_block_to_cyclic();
    test_w2_plan();
    test_tail_bits();
    test_switch();
    std::printf("test_tp3_cyclic3_ced_host: all checks passed\n");
    return 0;
}
