// DS41_TP3_CYCLIC3_CED on one GPU: the kernels that move rows between the cyclic layout and the layout of all rows, with
// three ranks (and four as the control). One process plays all ranks, so no network is needed. Every output byte is
// compared with rows placed on the host by "row m belongs to rank m % W". The W2 kernel of this layout is in
// tests/test_prefill_moe_width_gpu.cu, the tail as a whole in tests/test_tp3_cyclic3_ced_host.cpp.
#include "ds41_config.h"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_sp_a2a_kernels.cuh"
#include "ds41_tp_layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace c4 = ds41::cyclic4_ced;

#define CHECK_CUDA(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

namespace {

using Bytes = std::vector<uint8_t>;
constexpr uint8_t kFill = 0x5A;
int g_checks = 0;

struct Dev {
    uint8_t* p = nullptr;
    size_t n;
    explicit Dev(size_t bytes) : n(bytes) {
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&p), n));
        CHECK_CUDA(cudaMemset(p, kFill, n));
    }
    explicit Dev(const Bytes& h) : Dev(h.size()) { CHECK_CUDA(cudaMemcpy(p, h.data(), n, cudaMemcpyHostToDevice)); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <class T> T* as() const { return reinterpret_cast<T*>(p); }
    Bytes get() const {
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        Bytes h(n);
        CHECK_CUDA(cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost));
        return h;
    }
};

Bytes random_rows(int rows, size_t row_bytes, uint32_t seed) {
    Bytes b(size_t(rows) * row_bytes);
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    for (auto& v : b) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = uint8_t(x >> 32); }
    return b;
}

// Host reference: rows [off, off + n) of `all` (row 0 is `off`) as W parts of `stride` rows, the rest of a part is `fill`.
Bytes deal(const Bytes& all, size_t row, int off, int W, int stride, uint8_t fill) {
    Bytes out(size_t(W) * stride * row, fill);
    std::vector<int> used(size_t(W), 0);
    for (size_t g = 0; g < all.size() / row; ++g) {
        const int r = (off + int(g)) % W;
        std::memcpy(out.data() + (size_t(r) * stride + used[size_t(r)]++) * row, all.data() + g * row, row);
    }
    return out;
}
Bytes part(const Bytes& dealt, size_t row, int stride, int r, int rows) {
    const auto b = dealt.begin() + long(size_t(r) * stride * row);
    return Bytes(b, b + long(size_t(rows) * row));
}
void expect(const Bytes& got, const Bytes& want, const char* what, int W, int off, int n) {
    if (got.size() != want.size() || std::memcmp(got.data(), want.data(), want.size()) != 0) {
        size_t i = 0;
        while (i < std::min(got.size(), want.size()) && got[i] == want[i]) ++i;
        std::printf("FAIL %s, %d ranks, rows %d..%d: byte %zu differs\n", what, W, off, off + n, i);
        std::exit(1);
    }
    ++g_checks;
}
unsigned blocks(size_t units) { return unsigned(std::min<size_t>(96u, (units + 255u) / 256u)); }

template <int W>
void run(int off, int n) {
    const int stride = c4::c4_stride(n, W), M = off + n;
    constexpr size_t kH4 = 4u * ds41::kHiddenSize * 2u, kPm = 16u;
    const Bytes h4 = random_rows(n, kH4, 1), pm = random_rows(n, kPm, 2);
    const Bytes h4_r = deal(h4, kH4, off, W, stride, kFill), pm_r = deal(pm, kPm, off, W, stride, kFill);
    const auto ok = [&](const Dev& d, const Bytes& want, const char* what) { expect(d.get(), want, what, W, off, n); };
    const auto count = [&](int r) { return c4::c4_count(off, M, r, W); };
    const Dev dh4(h4), dpm(pm);

    { // residual rows: out of all rows, and back through the gather at L36
        Dev packed(size_t(W) * stride * c4::kC4H4PackRowBytes);
        for (int r = 0; r < W; ++r) {
            const int cnt = count(r);
            if (cnt == 0) continue;
            const unsigned b = blocks(size_t(cnt) * c4::kC4H4PackRowU4);
            Dev o(size_t(cnt) * kH4), q(size_t(cnt) * kPm);
            c4::rt_cyclic4_gather_local_h4_pm_kernel<W><<<b, 256>>>(dh4.as<__nv_bfloat16>(), dpm.as<float>(), o.as<__nv_bfloat16>(), q.as<float>(), off, r, cnt);
            ok(o, part(h4_r, kH4, stride, r, cnt), "local h4");
            ok(q, part(pm_r, kPm, stride, r, cnt), "local pre_mix");
            c4::rt_cyclic4_pack_h4_pm_kernel<<<b, 256>>>(o.as<__nv_bfloat16>(), q.as<float>(), packed.p + size_t(r) * stride * c4::kC4H4PackRowBytes, cnt);
            CHECK_CUDA(cudaDeviceSynchronize());
        }
        Dev o(h4.size()), q(pm.size());
        c4::rt_cyclic4_unpack_h4_pm_kernel<W><<<blocks(size_t(n) * c4::kC4H4PackRowU4), 256>>>(packed.p, o.as<__nv_bfloat16>(), q.as<float>(), off, n, stride);
        ok(o, h4, "gathered h4");
        ok(q, pm, "gathered pre_mix");
    }
    { // block rows to cyclic rows. The first `cut` rows are trimmed on the way.
        const int cut = std::min(n - 1, 37), keep = n - cut, ks = c4::c4_stride(keep, W);
        const Bytes tail_h4(h4.begin() + long(size_t(cut) * kH4), h4.end()), tail_pm(pm.begin() + long(size_t(cut) * kPm), pm.end());
        const Bytes want_h4 = deal(tail_h4, kH4, off + cut, W, ks, kFill), want_pm = deal(tail_pm, kPm, off + cut, W, ks, kFill);
        std::vector<c4::BlockToCyclic4Plan> plan;
        for (int r = 0; r < W; ++r) plan.push_back(c4::BlockToCyclic4Plan::build(off, off + cut, M, r, W));
        const int cap = plan[0].pair_cap;
        const size_t piece = size_t(cap) * c4::kC4H4PackRowBytes;
        const unsigned b = blocks(size_t(cap) * c4::kC4H4PackRowU4);
        std::vector<Bytes> sent;
        for (int r = 0; r < W; ++r) {
            Dev tx(piece * W);
            c4::rt_cyclic4_pack_block_to_c4_h4_kernel<W><<<dim3(b, W), 256>>>(dh4.as<__nv_bfloat16>(), dpm.as<float>(), tx.p, plan[size_t(r)].send_r, off, cap);
            sent.push_back(tx.get());
        }
        for (int r = 0; r < W; ++r) {
            const auto& p = plan[size_t(r)];
            if (p.new_local_cnt == 0) continue;
            Bytes rx;
            for (int src = 0; src < W; ++src) rx.insert(rx.end(), sent[size_t(src)].begin() + long(piece * r), sent[size_t(src)].begin() + long(piece * (r + 1)));
            Dev in(rx), o(size_t(p.new_local_cnt) * kH4), q(size_t(p.new_local_cnt) * kPm);
            c4::rt_cyclic4_unpack_block_to_c4_h4_kernel<<<dim3(b, W), 256>>>(in.p, o.as<__nv_bfloat16>(), q.as<float>(), p.recv_r, p.new_l_start, cap);
            ok(o, part(want_h4, kH4, ks, r, p.new_local_cnt), "block to cyclic h4");
            ok(q, part(want_pm, kPm, ks, r, p.new_local_cnt), "block to cyclic pre_mix");
        }
    }
    { // slot ids, positions, candidate blocks, Q rows of one rank
        constexpr int kCols = 96;
        const Bytes slots = random_rows(n, 4, 3), pos = random_rows(n, 4, 4), blk = random_rows(n, kCols * 4, 5);
        const Bytes fp8 = random_rows(n, 1280, 6), sc = random_rows(n, 40, 7);
        const Dev ds(slots), dp(pos), db(blk), df(fp8), dc(sc);
        for (int r = 0; r < W; ++r) {
            const int cnt = count(r);
            if (cnt == 0) continue;
            const auto mine = [&](const Bytes& all, size_t row) { return part(deal(all, row, off, W, stride, kFill), row, stride, r, cnt); };
            Dev a(size_t(cnt) * 4), b(size_t(cnt) * 4), c(size_t(cnt) * kCols * 4), d(size_t(cnt) * 4), e(size_t(cnt) * 1280), f(size_t(cnt) * 40);
            c4::rt_cyclic4_extract_meta_kernel<W><<<(cnt + 255) / 256, 256>>>(ds.as<int32_t>(), dp.as<int32_t>(), a.as<int32_t>(), b.as<int32_t>(), off, r, cnt);
            c4::rt_cyclic4_gather_cand_kernel<W><<<dim3(1, cnt), 128>>>(db.as<int32_t>(), dp.as<int32_t>(), c.as<int32_t>(), d.as<int32_t>(), off, r, cnt, kCols);
            c4::rt_cyclic4_gather_qr_kernel<W><<<blocks(size_t(cnt) * 85), 256>>>(df.p, dc.p, e.p, f.p, off, r, cnt);
            ok(a, mine(slots, 4), "slot ids"); ok(b, mine(pos, 4), "positions");
            ok(c, mine(blk, kCols * 4), "candidate blocks"); ok(d, mine(pos, 4), "candidate counts");
            ok(e, mine(fp8, 1280), "Q rows"); ok(f, mine(sc, 40), "Q scales");
        }
    }
    { // expert sums into the parts of the ranks, with zeroed padding, and the gathers of single tensors
        constexpr int kCols = 512;
        const Bytes f32 = random_rows(n, kCols * 4, 8), i1 = random_rows(n, 4, 9);
        const Dev src(f32);
        Dev o(size_t(W) * stride * kCols * 4);
        c4::rt_cyclic4_pack_f32_rows_kernel<W><<<blocks(size_t(W) * stride * kCols / 4), 256>>>(src.as<float>(), o.as<float>(), off, n, stride, kCols);
        ok(o, deal(f32, kCols * 4, off, W, stride, 0), "FP32 rows");
        const Dev parts(deal(f32, kCols * 4, off, W, stride, kFill)), parts1(deal(i1, 4, off, W, stride, kFill));
        Dev a(f32.size()), b(f32.size()), c(i1.size());
        c4::rt_cyclic4_unpack_i32_rows_kernel<W><<<blocks(size_t(n) * kCols), 256>>>(parts.as<int32_t>(), a.as<int32_t>(), off, n, stride, kCols);
        c4::rt_cyclic4_unpack_bf16_rows_kernel<W><<<blocks(size_t(n) * kCols / 4), 256>>>(parts.as<__nv_bfloat16>(), b.as<__nv_bfloat16>(), off, n, stride, kCols * 2);
        c4::rt_cyclic4_unpack_i32_rows_kernel<W><<<blocks(size_t(n)), 256>>>(parts1.as<int32_t>(), c.as<int32_t>(), off, n, stride, 1);
        ok(a, f32, "int32 rows"); ok(b, f32, "BF16 rows"); ok(c, i1, "int32 column");
    }
    { // MoE input, index top-k and packed KV rows of all ranks
        const Bytes row = random_rows(n, c4::kC4MoeAgRowBytes, 10);
        const auto cols = [&](const Bytes& all, size_t bytes, size_t from, size_t len) {
            Bytes out;
            for (int g = 0; g < n; ++g) out.insert(out.end(), all.begin() + long(size_t(g) * bytes + from), all.begin() + long(size_t(g) * bytes + from + len));
            return out;
        };
        const Dev in(deal(row, c4::kC4MoeAgRowBytes, off, W, stride, kFill));
        Dev a(size_t(n) * 5120), b(size_t(n) * 160), c(size_t(n) * 24), d(size_t(n) * 24);
        c4::rt_cyclic4_unpack_moe_ag_kernel<W><<<blocks(size_t(n) * c4::kC4MoeAgRowU4), 256>>>(in.p, a.p, b.p, c.as<int32_t>(), d.as<float>(), off, n, stride);
        ok(a, cols(row, c4::kC4MoeAgRowBytes, 0, 5120), "MoE fp8"); ok(b, cols(row, c4::kC4MoeAgRowBytes, 5120, 160), "MoE scales");
        ok(c, cols(row, c4::kC4MoeAgRowBytes, 5280, 24), "expert ids"); ok(d, cols(row, c4::kC4MoeAgRowBytes, 5304, 24), "expert weights");

        const Bytes topk = random_rows(n, 2048, 11), topn = random_rows(n, 4, 12);
        const Bytes topk_r = deal(topk, 2048, off, W, stride, kFill), topn_r = deal(topn, 4, off, W, stride, kFill);
        Dev packed(size_t(W) * stride * c4::kC4IdxTopkRowBytes), e(topk.size()), f(topn.size());
        for (int r = 0; r < W; ++r) {
            const int cnt = count(r);
            if (cnt == 0) continue;
            const Dev k(part(topk_r, 2048, stride, r, cnt)), m(part(topn_r, 4, stride, r, cnt));
            c4::rt_cyclic4_pack_idx_topk_kernel<<<blocks(size_t(cnt) * c4::kC4IdxTopkRowU4), 256>>>(k.as<int32_t>(), m.as<int32_t>(), packed.p + size_t(r) * stride * c4::kC4IdxTopkRowBytes, cnt);
            CHECK_CUDA(cudaDeviceSynchronize());
        }
        c4::rt_cyclic4_unpack_idx_topk_kernel<W><<<blocks(size_t(n) * c4::kC4IdxTopkRowU4), 256>>>(packed.p, e.as<int32_t>(), f.as<int32_t>(), off, n, stride);
        ok(e, topk, "index top-k"); ok(f, topn, "index counts");

        const Bytes kv = random_rows(n, 528, 13);
        const Dev kv_in(deal(kv, 528, off, W, stride, kFill));
        Dev g(kv.size());
        ds41::prefill_cqsp64::rt_cyclic4_unpack_kv_mxfp8_kernel<W><<<blocks(size_t(n) * 33), 256>>>(kv_in.p, g.p, off, n, stride);
        ok(g, kv, "MXFP8 KV rows");
    }
    { // QKV of the 24/24/16 path, against the unpack kernel of the block split on the same rows in order
        constexpr size_t kRow = ds41::prefill_p15k::kSpQkvAgMxfp8RowBytes;
        const int delta = std::min(n - 1, 127);
        const Bytes rows = random_rows(n, kRow, 14);
        const Dev flat(rows), in(deal(rows, kRow, off, W, stride, kFill));
        Dev a(size_t(n) * 1280), b(size_t(n) * 40), c(size_t(n) * 1024), a2(size_t(n - delta) * 1280), b2(size_t(n - delta) * 40), c2(size_t(n) * 1024);
        CHECK_CUDA(ds41::prefill_p15k::launch_p15k_sp_unpack_qkv_ag_mxfp8(flat.p, a.p, b.p, c.as<__nv_bfloat16>(), n, n, -1, nullptr));
        CHECK_CUDA(ds41::prefill_p15k::launch_p15k_c4_unpack_qkv_ag_mxfp8(in.p, a2.p, b2.p, c2.as<__nv_bfloat16>(), off, n, delta, stride, nullptr, W));
        const Bytes fa = a.get(), sb = b.get();
        ok(a2, Bytes(fa.begin() + long(size_t(delta) * 1280), fa.end()), "QKV fp8"); ok(b2, Bytes(sb.begin() + long(size_t(delta) * 40), sb.end()), "QKV scales");
        ok(c2, c.get(), "QKV window keys");
    }
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    CHECK_CUDA(cudaSetDevice(0));
    // Trim offsets of every kind, and row counts with zero, one and two rows of padding on a rank.
    const struct { int off, n; } cases[] = {{0, 1}, {0, 6}, {1, 7}, {2, 8}, {3, 9}, {13843, 128}, {13844, 129}, {13845, 131}, {5651, 509}};
    for (const auto& c : cases) {
        run<3>(c.off, c.n);
        run<4>(c.off, c.n);
        std::printf("rows %5d..%5d: three and four ranks, equal\n", c.off, c.off + c.n);
    }
    std::printf("PASS test_tp3_cyclic3_ced_gpu: %d buffers, every byte equal\n", g_checks);
    return 0;
}
