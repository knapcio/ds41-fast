// tests/test_kv_forms_gpu.cu - one compressed KV state, stored in different bytes, on one GB10
//
//   make test-kv-forms-gpu
//
// The writers of the compressed KV pool do not all store the same bytes for the same values. A value that rounds to -0
// is nibble 8 or 0, and an index block whose largest code is 3.0 can also be stored with half the scale and doubled
// codes. Large chunks write one form, short chunks and chunks split over the Sparks another one.
//
//   1. Writers: the same rows through every writer. All values are equal. One Spark stores the bytes of the kernel for large
//      chunks at every row count, from odd and even positions, and when chunks and decode steps end inside a page.
//   2. Index readers: every scoring kernel gives the same bits for both forms, for each query head alone as well, while
//      the block scales inside a key lie close together. With 33 powers of two or more between them the 4-bit matrix
//      instruction can round the two forms differently. It multiplies by the scales of the query, so their spread counts
//      too. Equal values alone do not prove equal scores: the writers have to agree on the bytes. The test makes such keys
//      and checks the spread of every score that differs.
//   3. KV readers: every attention kernel gives the same bits for both forms, also where all values of a dimension are
//      zero with a sign. Only the kernel with one warp per head (head counts that are not a multiple of 16) may change
//      the sign of a zero in its output.
//   4. Copies of pages and entries keep every byte of both forms.
//   5. Time of the writers for 1 to 2,048 rows (--time).
//
// Exit code 0 = equal, 1 = a difference or a failed check.
#include "w2_gpu_fixture.cuh"
#include "ds41_csa2_longctx.cuh"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_sp_a2a_kernels.cuh"

#include "ds41_tp4_runtime.hpp"

#include <cublasLt.h>
#include <dlfcn.h>
#include <math_constants.h>

#include <functional>
#include <sstream>
#include <string>

namespace ds41::runtime_forms { // the runtime's own files
using namespace ds41::runtime;
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "src/runtime/01_device_primitives.cuh"
#include "src/runtime/03_device_mem_mma.cuh"
#include "ds41_prefill_opt.cuh"
#include "src/runtime/06_norm_rope_quant.cuh"
__device__ double dev_f32_to_f64_bits(float f) { return f; } // for the Engram kernel in 09, which this test does not run
#include "src/runtime/09_engram_csa2_kv.cuh"
#include "src/runtime/10_csa2_indexer.cuh"
#include "src/runtime/11_csa2_flash_attn.cuh"
#undef DS41_TP4_RUNTIME_TU
} // namespace
} // namespace ds41::runtime_forms

namespace {

namespace rf = ds41::runtime_forms;
namespace lc = ds41::longctx;
namespace cq = ds41::prefill_cqsp64;
namespace pr = ds41::csa2_prune;
using Bf16 = __nv_bfloat16;
using Page = lc::PackedIndexPage;
using ds41::kv_layout::kKvPageTokens;
constexpr float kEps = 1e-6f;

unsigned long long g_bad = 0;

__host__ __device__ uint32_t mix(size_t i, uint32_t seed) {
    uint32_t x = uint32_t(i) * 2654435761u ^ (uint32_t(i >> 32) + seed) * 1013904223u;
    x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    return x;
}
#define EACH(i, n) for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < (n); i += size_t(gridDim.x) * blockDim.x)
__global__ void fill_bf16(Bf16* p, size_t n, uint32_t seed, float amp) {
    EACH(i, n) p[i] = __float2bfloat16_rn((float(mix(i, seed) & 0xFFFFu) / 32768.f - 1.f) * amp);
}
__global__ void count_diffs(const uint8_t* a, const uint8_t* b, size_t n, unsigned long long* out) {
    unsigned long long d = 0;
    EACH(i, n) d += a[i] != b[i];
    if (d) atomicAdd(out, d);
}
template<class T> unsigned long long diffs(const Buf<T>& a, const Buf<T>& b) {
    static Buf<unsigned long long> d(1);
    d.fill(0);
    count_diffs<<<512, 256>>>(reinterpret_cast<const uint8_t*>(a.p), reinterpret_cast<const uint8_t*>(b.p), a.bytes(), d.p);
    CHECK_CUDA(cudaGetLastError());
    return d.get()[0];
}
void expect(bool ok, const char* what) {
    if (!ok) { std::printf("  FAILED: %s\n", what); ++g_bad; }
}

// ---- the two forms of an index page ---------------------------------------------------------------------------------
// Blocks as the first encoding leaves them. Its largest code is 3.0, 4.0 or 6.0, except at the smallest scale.
__global__ void fill_index(Page* pages, size_t rows, int profile, uint32_t seed) {
    EACH(i, rows * 4) {
        const size_t row = i >> 2;
        const int blk = int(i & 3);
        const uint32_t kind = mix(i, seed) >> 28, r = mix(i, seed + 1);
        int sc = profile >= 100 ? 127 - (profile - 100) / 2 + int(r % uint32_t(profile - 99))
               : profile == 0 || profile == 3 ? 121 + int(r % 10) : profile == 1 ? 95 + int(r % 60)
               : (r & 256) ? 1 + int(r % 3) : 200 + int(r % 41);
        uint8_t nib[32];
        for (int d = 0; d < 32; ++d) {
            const uint32_t v = mix(i * 32 + d, seed + 2);
            uint32_t code = (v >> 8) & 7u;
            if (kind < 7 && code > 5u) code = v >> 20 & 3u;       // largest code 3.0
            if (kind == 12) code = 0u;                             // only zeros of both signs
            if (kind == 13 && (v >> 16 & 7u)) code = 0u;           // mostly zeros
            nib[d] = uint8_t(code | (v & 8u));
        }
        const uint32_t at = r >> 27, sign = r >> 26 & 1u ? 8u : 0u;
        if (kind < 7) nib[at] = uint8_t(5u | sign);
        else if (kind == 12) sc = 1;                               // the scale of a zero block
        else if (kind == 14) { sc = 1; }                           // any codes at the smallest scale
        else nib[at] = uint8_t((r >> 25 & 1u ? 7u : 6u) | sign);
        if (profile == 3 && (r & 1u)) {                            // half of the blocks hold only zeros of both signs
            for (auto& x : nib) x &= 8u;
            sc = int(r >> 1 & 1u);                                 // scale 0 or 1, the encoder stores 1
        }
        uint8_t* v = pages[row / 64].values[row % 64] + blk * 16;
        for (int d = 0; d < 16; ++d) v[d] = uint8_t(nib[2 * d] | nib[2 * d + 1] << 4);
        pages[row / 64].scales[row % 64][blk] = uint8_t(sc);
    }
}
__global__ void spread_blocks(Bf16* p, size_t n, uint32_t seed, int spread) { // another power of two per block of 32
    EACH(i, n) {
        const uint32_t r = mix(i >> 5, seed);
        const float v = __bfloat162float(p[i]);
        p[i] = __float2bfloat16_rn(spread > 0 ? ldexpf(v, int(r % uint32_t(spread + 1)) - spread / 2) : r & 3u ? v : 0.f * v);
    }
}
// The form of the kernel for large chunks, from the runtime's own writer.
__global__ void rescale_index(const Page* in, rf::PrefillIndexWriter out) {
    const int row = int(blockIdx.x) & 63, pg = int(blockIdx.x) >> 6, d = int(threadIdx.x);
    const float sc = lc::lctx_ue8m0_to_float(in[pg].scales[row][d >> 5]);
    out(pg, row, d, __float2bfloat16(kv_layout::unpack_fp4(in[pg].values[row], d, sc)));
}
// out: values that differ (a zero has no sign here), values whose decoder to BF16 differs from the exact product, zeros
// with a sign in a, blocks with another scale.
__global__ void compare_index(const Page* a, const Page* b, size_t pages, unsigned long long* out) {
    unsigned long long n[4]{};
    EACH(i, pages * 64 * 128) {
        const size_t row = i >> 7;
        const int d = int(i & 127), pg = int(row >> 6), r = int(row & 63);
        float v[2];
        for (int k = 0; k < 2; ++k) {
            const Page& p = (k ? b : a)[pg];
            v[k] = kv_layout::unpack_fp4(p.values[r], d, lc::lctx_ue8m0_to_float(p.scales[r][d >> 5]));
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(p.values[r] + (d >> 3) * 4);
            const uint4 u = lc::lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(raw, p.scales[r][d >> 5]);
            const Bf16 got = reinterpret_cast<const Bf16*>(&u)[d & 7];
            n[1] += __float_as_uint(__bfloat162float(got)) != __float_as_uint(__bfloat162float(__float2bfloat16(v[k])));
        }
        n[0] += !(v[0] == v[1]);
        n[2] += __float_as_uint(v[0]) == 0x80000000u;
        n[3] += (d & 31) == 0 && a[pg].scales[r][d >> 5] != b[pg].scales[r][d >> 5];
    }
    for (int k = 0; k < 4; ++k) if (n[k]) atomicAdd(out + k, n[k]);
}
std::vector<unsigned long long> index_values(const Buf<Page>& a, const Buf<Page>& b) {
    Buf<unsigned long long> out(4);
    out.fill(0);
    compare_index<<<512, 256>>>(a.p, b.p, a.n, out.p);
    CHECK_CUDA(cudaGetLastError());
    return out.get();
}

// ---- the two forms of a KV entry ------------------------------------------------------------------------------------
__global__ void fill_kv(uint8_t* p, size_t rows, uint32_t seed) {
    EACH(i, rows * kKvEntryBytes) {
        const int b = int(i % kKvEntryBytes);
        const uint32_t r = mix(i, seed);
        if (b >= 256) { p[i] = uint8_t((r >> 9 & 15u) ? 0x28 + (r >> 13) % 12 : 1 + (r >> 13) % 0x7E); continue; }
        uint32_t v = r >> 8 & 0xFFu;
        if (r >> 16 & 1u) v &= 0xF8u;                              // zeros, half of them with a sign
        if (r >> 17 & 1u) v &= 0x8Fu;
        if (b % 32 == 5) v = 0x88u;                                // two dimensions of every block of 64 are -0 everywhere
        p[i] = uint8_t(v);
    }
}
__global__ void drop_neg_zero(const uint8_t* in, uint8_t* out, size_t rows, unsigned long long* changed) {
    unsigned long long n = 0;
    EACH(i, rows * kKvEntryBytes) {
        uint8_t v = in[i];
        if (i % kKvEntryBytes < 256) {
            if ((v & 0x0Fu) == 0x08u) { v &= 0xF0u; ++n; }
            if ((v & 0xF0u) == 0x80u) { v &= 0x0Fu; ++n; }
        }
        out[i] = v;
    }
    if (n) atomicAdd(changed, n);
}
__global__ void neg_zero_dims(Bf16* p, size_t n) {                 // the same dimensions of the window keys
    EACH(i, n) if ((i % 64) / 2 == 5) reinterpret_cast<uint16_t*>(p)[i] = 0x8000u;
}

// ---- 1. writers -----------------------------------------------------------------------------------------------------
struct Written {
    Buf<uint8_t> kv;
    Buf<Page> idx;
    // Pages hold rows of another text in the form of one node, as in a pool that is in use. `text` 0: empty pages.
    explicit Written(int pages, int text = 1) : kv(size_t(pages) * 64 * kKvEntryBytes), idx(pages) {
        kv.fill(text * 0x21); idx.fill(0);
        if (text == 0) return;
        Buf<Page> raw(pages);
        fill_index<<<64, 256>>>(raw.p, raw.n * 64, 0, uint32_t(4000 + text));
        rescale_index<<<unsigned(raw.n * 64), 128>>>(raw.p, rf::PrefillIndexWriter{idx.p});
        CHECK_CUDA(cudaDeviceSynchronize());
    }
};
struct WriterInput {
    int m, p0, ratio, pages;
    Buf<Bf16> latent, wk, norm;
    Buf<int> slot, pos, table;
    Buf<float> freqs;
    Buf<uint8_t> wire;
    WriterInput(int rows, int first, int r, uint32_t seed)
        : m(rows), p0(first), ratio(r), pages((first + rows) / r / 64 + 2), latent(size_t(rows) * kHeadDim),
          wk(size_t(kIndexHeadDim) * kHeadDim), norm(kIndexHeadDim), slot(rows), pos(rows), table(size_t(4) * pages),
          freqs(32), wire(size_t(rows) * 356) {
        fill_bf16<<<256, 256>>>(latent.p, latent.n, seed, 2.f);
        fill_bf16<<<64, 256>>>(wk.p, wk.n, seed + 1, 0.05f);
        fill_bf16<<<1, 128>>>(norm.p, norm.n, seed + 2, 1.f);
        if (rows > 1) CHECK_CUDA(cudaMemsetAsync(latent.p + kHeadDim, 0, kHeadDim * sizeof(Bf16))); // a row of zeros
        std::vector<int> hs(rows, 0), hp(rows), ht(table.n);
        for (int i = 0; i < rows; ++i) hp[i] = first + i;
        for (int i = 0; i < int(ht.size()); ++i) ht[i] = (i % pages * 7 + 3) % pages;
        if (pages % 7 == 0) for (int i = 0; i < int(ht.size()); ++i) ht[i] = pages - 1 - i % pages;
        std::vector<float> f(32);
        for (int i = 0; i < 32; ++i) f[i] = std::pow(10000.f, -float(i) / 32.f);
        slot.put(hs.data()); pos.put(hp.data()); table.put(ht.data()); freqs.put(f.data());
    }
    void rows(Written& w, bool keep, bool rescale, int at = 0, int n = 0) {
        n = n ? n : m;
        const auto write = rescale ? rf::rt_csa2_write_compressed_pool_kernel<true> : rf::rt_csa2_write_compressed_pool_kernel<false>;
        write<<<n, 256>>>(
            latent.p + size_t(at) * kHeadDim, wk.p, pack::DTYPE_BF16, norm.p, pack::DTYPE_BF16, slot.p + at, pos.p + at, table.p,
            freqs.p, nullptr, w.kv.p, nullptr, n, 0, ratio, pages, kEps, w.idx.p, keep);
    }
    void chunk(Written& w, int at = 0, int n = 0) {
        n = n ? n : m;
        const rf::PrefillIndexWriter writer{w.idx.p};
        const int start = p0 + at, emit = ratio == 2 ? (n + (start & 1)) / 2 : n;
        if (emit == 0) return;
        const int first = start / ratio, prefix = first % kKvPageTokens;
        if (prefix) rf::rt_repack_index_prefix_kernel<<<prefix, kIndexHeadDim>>>(table.p + first / kKvPageTokens, writer);
        rf::rt_prefill_csa2_write_compressed_pool_opt_kernel<<<(emit + 7) / 8, 128>>>(
            latent.p + size_t(at) * kHeadDim, wk.p, norm.p, pack::DTYPE_BF16, slot.p + at, pos.p + at, table.p, freqs.p, nullptr,
            w.kv.p, nullptr, writer, n, 0, ratio, pages, kEps);
    }
    void one_node(Written& w, int at, int n, bool prefill) { // the choice of run_kv_source_write_impl
        const auto form = kv_layout::kv_write_form(1, n, prefill, false);
        form.eight_rows ? chunk(w, at, n) : rows(w, form.keep_neg_zero, form.rescale_index, at, n);
    }
    // Bytes that differ between two pools: in the rows of this input, and in all others.
    std::pair<unsigned long long, unsigned long long> split_diffs(const Written& a, const Written& b) const {
        const auto ka = a.kv.get(), kb = b.kv.get();
        const auto ia = a.idx.get(), ib = b.idx.get();
        const auto map = table.get();
        const int first = p0 / ratio, count = ratio == 2 ? (m + (p0 & 1)) / 2 : m;
        std::pair<unsigned long long, unsigned long long> n{};
        for (int e = 0; e < pages * 64; ++e) {
            const int pg = map[e / 64], row = e % 64;
            const size_t at = (size_t(pg) * 64 + row) * kKvEntryBytes;
            unsigned long long d = 0;
            for (size_t i = 0; i < kKvEntryBytes; ++i) d += ka[at + i] != kb[at + i];
            for (int i = 0; i < 64; ++i) d += ia[pg].values[row][i] != ib[pg].values[row][i];
            for (int i = 0; i < 4; ++i) d += ia[pg].scales[row][i] != ib[pg].scales[row][i];
            (e >= first && e < first + count ? n.first : n.second) += d;
        }
        return n;
    }
    void sharded(Written& w) { // one entry per row: ratio 1
        cq::rt_prefill_csa2_pack_356b_local_kernel<<<(m + 7) / 8, 128>>>(
            latent.p, wk.p, norm.p, pack::DTYPE_BF16, freqs.p, wire.p, m, p0, kEps, 1);
        cq::rt_prefill_csa2_scatter_356b_to_pools_kernel<<<(m + 7) / 8, 256>>>(
            wire.p, table.p, nullptr, w.kv.p, nullptr, w.idx.p, 0, 0, p0, m, pages);
    }
};
// Blocks and values that are not in the form of one node: no zero with a sign, and a largest code of 4.0 or 6.0 in every index
// block above the smallest scale. Together with the value this leaves one possible byte.
unsigned long long other_form(const Written& w) {
    const auto kv = w.kv.get();
    const auto idx = w.idx.get();
    unsigned long long n = 0;
    for (size_t i = 0; i < kv.size(); ++i) if (i % kKvEntryBytes < 256) n += (kv[i] & 15u) == 8u || kv[i] >> 4 == 8u;
    for (const Page& p : idx) for (int r = 0; r < 64; ++r) for (int b = 0; b < 4; ++b) {
        int top = 0;
        for (int i = 0; i < 16; ++i) for (int v : {p.values[r][b * 16 + i] & 15, p.values[r][b * 16 + i] >> 4}) {
            top = std::max(top, v & 7);
            n += v == 8;
        }
        n += top == 0 ? p.scales[r][b] > 1 : top < 6 && p.scales[r][b] != 1;
    }
    return n;
}
void check_known_bytes() { // one key by hand
    Buf<Page> in(1), out(1);
    in.fill(0); out.fill(0);
    auto h = in.get();
    const uint8_t a[] = {0xD5, 0x18, 0x32, 0x94};                  // 3 -3 -0 .5 1 1.5 2 -.5: half the scale
    const uint8_t b[] = {0x86, 0x5D};                              // 4 -0 -3 3: only the sign of the zero goes
    for (int i = 0; i < 4; ++i) h[0].values[0][i] = a[i];
    for (int i = 0; i < 2; ++i) h[0].values[0][16 + i] = b[i];
    for (int i = 0; i < 16; ++i) h[0].values[0][32 + i] = 0x88;    // zeros with a sign
    h[0].values[0][48] = 0xD5;                                     // 3 -3 at the smallest scale
    const uint8_t sc[] = {127, 100, 1, 1};
    std::memcpy(h[0].scales[0], sc, 4);
    in.put(h.data());
    rescale_index<<<1, 128>>>(in.p, rf::PrefillIndexWriter{out.p});
    CHECK_CUDA(cudaDeviceSynchronize());
    Page want{};
    const uint8_t wa[] = {0xF7, 0x20, 0x54, 0xA6}, wb[] = {0x06, 0x5D}, wsc[] = {126, 100, 1, 1};
    std::memcpy(want.values[0], wa, 4); std::memcpy(want.values[0] + 16, wb, 2); want.values[0][48] = 0xD5;
    std::memcpy(want.scales[0], wsc, 4);
    const auto got = out.get();
    expect(!std::memcmp(&got[0], &want, sizeof(Page)), "the bytes of a known key");
}
void check_writers() {
    std::printf("1. Writers, bytes that differ from the kernel for large chunks (KV / index), and values. Starts 0, 1, 5773, 5774\n");
    check_known_bytes();
    for (int ratio : {1, 2}) for (int m : {1, 100, 128, 129, 732, 2048, 2049}) {
        unsigned long long kv[4]{}, idx[4]{}, values[4]{}, form = 0, shard = 0, others = 0, reused = 0, empty = 0;
        const char* names[] = {"one node", "one node in steps", "decode", "short chunk"};
        for (int p0 : {0, 1, 5773, 5774}) {
            WriterInput in(m, p0, ratio, 77u + m + p0);
            Written chunk(in.pages);
            in.chunk(chunk);
            auto arm = [&](int k, auto write) {
                Written w(in.pages), plain(in.pages);
                write(w);
                CHECK_CUDA(cudaGetLastError());
                Buf<unsigned long long> zeros(1);
                zeros.fill(0);
                drop_neg_zero<<<512, 256>>>(w.kv.p, plain.kv.p, size_t(in.pages) * 64, zeros.p);
                const auto n = index_values(w.idx, chunk.idx);
                kv[k] += diffs(w.kv, chunk.kv); idx[k] += diffs(w.idx, chunk.idx);
                values[k] += diffs(plain.kv, chunk.kv) + n[0] + n[1];
                if (k < 2) form += other_form(w);
                others += in.split_diffs(w, Written(in.pages)).second; // no writer changes rows of others
            };
            arm(0, [&](Written& w) { in.one_node(w, 0, m, true); });
            arm(1, [&](Written& w) {                               // chunks and decode steps that end inside a page
                int at = 0;
                for (int i = 0; at < m; ++i) {
                    const int steps[] = {101, 1, 6, 131, 1, 1, 57, 300}, n = std::min(steps[i % 8], m - at);
                    in.one_node(w, at, n, n > 6);
                    at += n;
                }
            });
            arm(2, [&](Written& w) { in.rows(w, false, false); });
            arm(3, [&](Written& w) { in.rows(w, true, false); });
            if (ratio == 1) {
                Written s(in.pages), r(in.pages);
                in.sharded(s);
                in.rows(r, true, false);
                shard += diffs(s.kv, r.kv) + diffs(s.idx, r.idx);
            }
            // What was in the page before does not count: both writers on pages with another text and on empty ones. On those
            // the kernel for large chunks also gives the empty rows before its first one the scale 1.
            for (int text : {2, 0}) {
                Written a(in.pages, text), b(in.pages, text);
                in.chunk(a);
                in.one_node(b, 0, m, true);
                const auto n = in.split_diffs(a, b);
                reused += in.split_diffs(a, chunk).first + n.first;
                (text ? reused : empty) += n.second;
            }
        }
        std::printf("  ratio %d M=%4d |", ratio, m);
        for (int k = 0; k < 4; ++k) std::printf(" %s %llu/%llu, values %llu;", names[k], kv[k], idx[k], values[k]);
        std::printf(" other form on one node %llu; rows of others %llu; other contents before %llu (empty rows before the start %llu)", form,
                    others, reused, empty);
        if (ratio == 1) std::printf("; sharded against short chunk %llu", shard);
        std::printf("\n");
        g_bad += kv[0] + idx[0] + kv[1] + idx[1] + values[0] + values[1] + values[2] + values[3] + form + shard + others + reused;
        if (m >= 732) expect(idx[2] != 0 && kv[3] != 0, "the forms do not differ, the test shows nothing");
    }
}

// ---- 2. index readers -----------------------------------------------------------------------------------------------
constexpr int kRows = 32;
constexpr int kSafeSpread = 33; // below it no score has differed, see DS41_PREFIX_DIGEST in docs/tuning.md
struct IndexOut {
    Buf<int> top, count, cand, cand_n, local_i;
    Buf<float> local_v;
    IndexOut() : top(size_t(kRows) * kIndexTopK), count(kRows), cand(size_t(kRows) * kCandidateTopKBlocks), cand_n(kRows),
                 local_i(top.n), local_v(top.n) {}
    void reset() { top.fill(0x5A); count.fill(0x5A); cand.fill(0x5A); cand_n.fill(0x5A); local_i.fill(0x5A); local_v.fill(0x5A); }
    unsigned long long against(const IndexOut& o) const {
        return diffs(top, o.top) + diffs(count, o.count) + diffs(cand, o.cand) + diffs(cand_n, o.cand_n) +
               diffs(local_i, o.local_i) + diffs(local_v, o.local_v);
    }
};
int spread(const Buf<Page>& pages) { // as DS41_PREFIX_DIGEST=1 prints it, but without the keys at the smallest scale
    const auto h = pages.get();
    int most = 0;
    for (const Page& p : h) for (int r = 0; r < 64; ++r)
        if (*std::min_element(p.scales[r], p.scales[r] + 4) > 1) most = std::max(most, kv_layout::index_scale_spread(p, r));
    return most;
}
struct IndexBench {
    int keys, pages;
    Buf<Page> chunk, large; // both forms
    Buf<Bf16> iq_raw, iq;
    Buf<lc::PackedIndexQuery> q;
    Buf<float> iw, one_head;
    Buf<int> slot, pos1, pos2, table;
    lc::LctxDecodeIndexerWorkspace ws{};
    Buf<uint32_t> ord, ref_ord, h0, h1, piv_o, blk;
    Buf<int> piv_i, out_n, piv_n, split_ia, split_ib;
    Buf<float> split_va, split_vb;
    pr::Csa2PrefillCertWorkspace certs;

    IndexBench(int n, int profile, uint32_t seed, int q_spread = 0) // q_spread -1: a quarter of the query blocks hold only zeros
        : keys(n), pages(n / 64 + 1), chunk(pages), large(pages), iq_raw(size_t(kRows) * kIndexHeads * kIndexHeadDim),
          iq(iq_raw.n), q(kRows), iw(kRows * kIndexHeads), one_head(iw.n), slot(kRows), pos1(kRows), pos2(kRows),
          table(size_t(4) * pages), ord(size_t(kRows) * (n + 64)), ref_ord(ord.n), h0(kRows * lc::kLctxRadixBins0),
          h1(kRows * lc::kLctxRadixBins1), piv_o(kRows * lc::kLctxMaxPivCand), blk(size_t(kRows) * (n + 64) / kCandidateBlockSize + 64),
          piv_i(kRows * lc::kLctxMaxPivCand), out_n(kRows), piv_n(kRows), split_ia(size_t(kRows) * 24 * 1024),
          split_ib(split_ia.n), split_va(split_ia.n), split_vb(split_ia.n) {
        fill_index<<<256, 256>>>(chunk.p, chunk.n * 64, profile, seed);
        rescale_index<<<unsigned(chunk.n * 64), 128>>>(chunk.p, rf::PrefillIndexWriter{large.p});
        fill_bf16<<<64, 256>>>(iq_raw.p, iq_raw.n, seed + 5, 3.f);
        if (q_spread) spread_blocks<<<64, 256>>>(iq_raw.p, iq_raw.n, seed + 6, q_spread);
        lc::lctx_pack_iq_bf16_to_mxf4_kernel<<<kRows, 128>>>(iq_raw.p, q.p, iq.p, kRows);
        std::vector<int> hs(kRows, 0), a(kRows), b(kRows), t(table.n);
        std::mt19937 rng(seed);
        for (int i = 0; i < kRows; ++i) { a[i] = keys - kRows + i; b[i] = 2 * (keys - kRows + i) + 1; }
        for (int s = 0; s < 4; ++s) {
            std::vector<int> o(pages);
            for (int i = 0; i < pages; ++i) o[i] = i;
            std::shuffle(o.begin(), o.end(), rng);
            std::copy(o.begin(), o.end(), t.begin() + size_t(s) * pages);
        }
        std::vector<float> w(iw.n);
        for (auto& x : w) x = 0.02f + float(rng() % 1000) / 4000.f;
        slot.put(hs.data()); pos1.put(a.data()); pos2.put(b.data()); table.put(t.data()); iw.put(w.data());
        ws.max_M = kRows; ws.max_c_len = (n + 63) & ~63;
        ws.d_ord_scores = ord.p; ws.d_hist0 = h0.p; ws.d_hist1 = h1.p; ws.d_piv_ord = piv_o.p; ws.d_piv_idx = piv_i.p;
        ws.d_out_cnt = out_n.p; ws.d_piv_cnt = piv_n.p; ws.d_blk_max = blk.p;
        for (auto* z : {&h0, &h1}) z->fill(0);
        out_n.fill(0); piv_n.fill(0);
        CHECK_TRUE(certs.alloc(pages + 64), "certificate workspace");
        CHECK_CUDA(cudaGetLastError());
    }
    ~IndexBench() { certs.release(); }

    // Every score of `h` rotated heads that differs between the forms: the sign of a zero, or the spread of its four block
    // products in powers of two (scale of the key times scale of the query, without products that are zero).
    struct Differing { unsigned long long n = 0, zeros = 0; int least = 1 << 20, shown = 0; };
    void classify(int h, Differing& out) const {
        const auto x = ref_ord.get(), y = ord.get();
        const auto pages_a = large.get(), pages_b = chunk.get();
        const auto qs = q.get();
        const auto map = table.get();
        auto value = [](uint32_t o) { // of lctx_float_to_ord_u32
            const uint32_t bits = o & 0x80000000u ? o ^ 0x80000000u : ~o;
            float f;
            std::memcpy(&f, &bits, 4);
            return f;
        };
        for (int r = 0; r < kRows; ++r) for (int c = 0; c < keys; ++c) {
            const size_t at = size_t(r) * ws.max_c_len + c;
            if (x[at] == y[at]) continue;
            ++out.n;
            const float a = value(x[at]), b = value(y[at]);
            if (a == 0.f && b == 0.f) { ++out.zeros; continue; }
            const int hd = (h + r) % kIndexHeads, pg = map[c / 64], row = c % 64;
            int low = 1 << 20, high = -(1 << 20);
            for (int k = 0; k < 4; ++k) {
                bool any = false;
                int tk = 0, tq = 0;
                for (int d = 0; d < 32; ++d) {
                    const int vk = pages_a[pg].values[row][k * 16 + d / 2] >> (d & 1) * 4 & 7, vq = qs[r].values[hd][k * 16 + d / 2] >> (d & 1) * 4 & 7;
                    any = any || (vk && vq);
                    tk = std::max(tk, vk); tq = std::max(tq, vq);
                }
                if (!any) continue;
                const int e = pages_a[pg].scales[row][k] + tk / 2 + qs[r].scales[hd][k] + tq / 2;
                low = std::min(low, e); high = std::max(high, e);
            }
            out.least = std::min(out.least, high - low);
            if (out.shown++ < 4) {
                std::printf("      %a against %a, key scales", a, b);
                for (int k = 0; k < 4; ++k) std::printf(" %d/%d", pages_a[pg].scales[row][k], pages_b[pg].scales[row][k]);
                std::printf(", query scales");
                for (int k = 0; k < 4; ++k) std::printf(" %d", qs[r].scales[hd][k]);
                std::printf(", spread %d\n", high - low);
            }
        }
    }

    // Scores of all keys for each head alone: the sum of four block products, without the other heads to hide a bit.
    unsigned long long heads(bool strict) {
        unsigned long long bad = 0, zero = 0, again = 0;
        Differing how;
        IndexOut out;
        for (int h = 0; h < kIndexHeads; ++h) {
            std::vector<float> w(one_head.n, 0.f);
            for (int r = 0; r < kRows; ++r) w[r * kIndexHeads + (h + r) % kIndexHeads] = 1.f;
            one_head.put(w.data());
            for (int k = 0; k < 3; ++k) {                          // large, large again, chunk
                ord.fill(0xEE);
                for (int r = 0; r < kRows; r += 8) {
                    auto v = ws;
                    v.d_ord_scores += size_t(r) * ws.max_c_len;
                    lc::launch_decode_indexer_mxf4_radix(
                        q.p + r, one_head.p + r * kIndexHeads, slot.p + r, pos1.p + r, table.p, (k == 2 ? chunk : large).p, v,
                        out.top.p, out.count.p, out.cand.p, out.cand_n.p, 8, keys, 2, 0, 1, pages, 0, 1, nullptr, nullptr,
                        nullptr);
                }
                if (!k) CHECK_CUDA(cudaMemcpy(ref_ord.p, ord.p, ord.bytes(), cudaMemcpyDeviceToDevice));
                if (k == 1) again += diffs(ord, ref_ord);
            }
            const auto d = diffs(ord, ref_ord);
            if (d) classify(h, how);
            bad += d;
            if (h == 0) { ref_ord.fill(0); zero = diffs(ord, ref_ord); }
        }
        CHECK_CUDA(cudaGetLastError());
        std::printf("    4-bit matrix instruction, one head at a time, %d x %d scores: %llu bytes differ (%llu for one form twice)\n",
                    kRows * kIndexHeads, keys, bad, again);
        if (bad) std::printf("      %llu scores: %llu only in the sign of a zero, the others with a spread of %d or more\n", how.n, how.zeros,
                             how.n == how.zeros ? 0 : how.least);
        expect(how.zeros == 0 && (how.n == 0 || how.least >= kSafeSpread), "scores differ below the spread that docs/tuning.md calls safe");
        expect(zero > size_t(keys) * kRows, "the scores are mostly zero");
        g_bad += again + (strict ? bad : 0);
        return bad;
    }

    void readers(bool strict) {
        struct Reader { std::string name; std::function<void(const Page*, IndexOut&)> run; };
        std::vector<Reader> list;
        auto add = [&](std::string n, std::function<void(const Page*, IndexOut&)> f) { list.push_back({std::move(n), std::move(f)}); };
        for (int layer : {2, kCandidateSourceLayer}) {
            const bool l20 = layer == kCandidateSourceLayer;
            const int src = l20 ? 3 : 0, ratio = l20 ? 1 : 2;
            const int* pos = l20 ? pos1.p : pos2.p;
            const std::string L = l20 ? " L20" : " L2";
            for (int m : {1, 2, 4, 6, 8}) for (int prune = 0; prune <= int(!l20); ++prune)
                add("decode radix M" + std::to_string(m) + (prune ? " pruned" : "") + L, [=](const Page* p, IndexOut& o) {
                    lc::launch_decode_indexer_mxf4_radix(q.p, iw.p, slot.p, pos, table.p, p, ws, o.top.p, o.count.p, o.cand.p,
                        o.cand_n.p, m, keys, layer, src, ratio, pages, 0, 1, nullptr, nullptr, nullptr, true, false, 0, false,
                        prune != 0);
                });
            for (int m : {1, 6, 8})
                add("decode split-K M" + std::to_string(m) + L, [=](const Page* p, IndexOut& o) {
                    lc::launch_decode_indexer_mxf4_splitk(q.p, iw.p, slot.p, pos, table.p, p, split_va.p, split_ia.p, split_vb.p,
                        split_ib.p, o.top.p, o.count.p, o.cand.p, o.cand_n.p, m, keys, layer, src, ratio, pages, 0, 1, nullptr,
                        nullptr, nullptr);
                });
            add("prefill Q4" + L, [=](const Page* p, IndexOut& o) {
                lc::launch_prefill_indexer_mxf4_q4_256t(q.p, iw.p, slot.p, pos, table.p, p, o.top.p, o.count.p, o.cand.p,
                    o.cand_n.p, kRows, layer, src, ratio, pages, nullptr);
            });
            add("prefill radix" + L, [=](const Page* p, IndexOut& o) {
                lc::launch_prefill_indexer_mxf4_chunked_radix(q.p, iw.p, slot.p, pos, table.p, p, ws, o.top.p, o.count.p,
                    o.cand.p, o.cand_n.p, kRows, keys, layer, src, ratio, pages, nullptr);
            });
            add("prefill 1x8" + L, [=](const Page* p, IndexOut& o) {
                lc::launch_prefill_indexer_mxf4<1, 8>(q.p, iw.p, slot.p, pos, table.p, p, o.top.p, o.count.p, o.cand.p,
                    o.cand_n.p, kRows, layer, src, ratio, pages, nullptr);
            });
            add("BF16 decode" + L, [=](const Page* p, IndexOut& o) {
                lc::launch_decode_indexer_mq_radix<kIndexTopK, true>(iq.p, iw.p, slot.p, pos, table.p, nullptr, p, ws, o.top.p,
                    o.count.p, o.cand.p, o.cand_n.p, 8, keys, layer, src, ratio, pages, nullptr);
            });
            add("BF16 prefill" + L, [=](const Page* p, IndexOut& o) {
                lc::launch_prefill_indexer_tiled_tc<16, 256, true>(iq.p, iw.p, slot.p, pos, table.p, nullptr, p, split_va.p,
                    split_ia.p, o.top.p, o.count.p, o.cand.p, o.cand_n.p, kRows, layer, src, ratio, pages, nullptr);
            });
            add("BF16 Q1" + L, [=](const Page* p, IndexOut& o) {
                rf::rt_csa2_indexer_tc_kernel<<<dim3(1, kRows), 256, 40960>>>(iq.p, iw.p, slot.p, pos, table.p, nullptr, p,
                    o.top.p, o.count.p, o.cand.p, o.cand_n.p, nullptr, nullptr, nullptr, kRows, layer, src, ratio, pages, 1);
            });
            add("BF16 Q4" + L, [=](const Page* p, IndexOut& o) {
                rf::rt_csa2_indexer_q4_tc_kernel<<<kRows / 4, 256, 49664>>>(iq.p, iw.p, slot.p, pos, table.p, nullptr, p, o.top.p,
                    o.count.p, o.cand.p, o.cand_n.p, kRows, layer, src, ratio, pages);
            });
            add("BF16 Q8" + L, [=](const Page* p, IndexOut& o) {
                rf::rt_csa2_indexer_q8_tc_kernel<<<kRows / 8, 256, rf::kIndexerQ8DynSmemBytes>>>(iq.p, iw.p, slot.p, pos, table.p,
                    nullptr, p, o.top.p, o.count.p, o.cand.p, o.cand_n.p, kRows, layer, src, ratio, pages);
            });
            for (int rank : {0, 3}) if (!l20) {
                add("decode radix, share " + std::to_string(rank) + " of 4" + L, [=](const Page* p, IndexOut& o) {
                    lc::launch_decode_indexer_mxf4_radix(q.p, iw.p, slot.p, pos, table.p, p, ws, o.top.p, o.count.p, o.cand.p,
                        o.cand_n.p, 6, keys, layer, src, ratio, pages, rank, 4, o.local_v.p, o.local_i.p, nullptr, true, false,
                        0, false, true);
                });
                add("BF16 decode, share " + std::to_string(rank) + " of 4" + L, [=](const Page* p, IndexOut& o) {
                    lc::launch_decode_indexer_tp4_local_top512<true>(iq.p, iw.p, slot.p, pos, table.p, nullptr, p, ws,
                        o.local_v.p, o.local_i.p, 6, keys, layer, src, ratio, pages, rank, 4, nullptr);
                });
            }
            if (l20) {
                add("candidates L20, then a layer above it", [=](const Page* p, IndexOut& o) {
                    lc::launch_decode_indexer_mxf4_radix(q.p, iw.p, slot.p, pos, table.p, p, ws, o.local_i.p, o.count.p, o.cand.p,
                        o.cand_n.p, 6, keys, layer, src, ratio, pages, 0, 1, nullptr, nullptr, nullptr);
                    lc::launch_cand_indexer_mxf4(q.p + 8, iw.p, slot.p, pos, table.p, p, o.cand.p, o.cand_n.p, nullptr,
                        split_ia.p, nullptr, split_ib.p, o.top.p, o.count.p, 6, src, ratio, pages, nullptr);
                });
                continue;
            }
            add("prefill Q8" + L, [=](const Page* p, IndexOut& o) {
                CHECK_CUDA(lc::launch_prefill_indexer_mxf4_q8_512t(q.p, iw.p, slot.p, pos, table.p, p, o.top.p, o.count.p, kRows,
                    layer, src, ratio, pages, nullptr));
            });
            add("prefill Q4 pruned" + L, [=](const Page* p, IndexOut& o) {
                CHECK_CUDA(pr::launch_prefill_indexer_mxf4_csa2_pruned(q.p, iw.p, slot.p, pos, table.p, p, certs, o.top.p,
                    o.count.p, o.cand.p, o.cand_n.p, kRows, 0, keys, layer, src, ratio, pages, nullptr));
            });
            add("prefill Q8 pruned" + L, [=](const Page* p, IndexOut& o) {
                CHECK_CUDA(pr::launch_build_page_certs(table.p, p, certs, 0, src, pages, keys,
                    pr::CertBuildRange{0, ((keys + 63) / 64 + 63) & ~63}, nullptr));
                CHECK_CUDA(pr::launch_prefill_indexer_mxf4_csa2_pruned_q8(q.p, iw.p, slot.p, pos, table.p, p, certs, o.top.p,
                    o.count.p, kRows, keys, layer, src, ratio, pages, nullptr));
            });
        }
        IndexOut a, b;
        int bad = 0, dead = 0;
        for (auto& r : list) {
            a.reset(); b.reset();
            r.run(large.p, a);
            CHECK_CUDA(cudaDeviceSynchronize());
            const auto ran = a.against(b);
            r.run(large.p, b);
            CHECK_CUDA(cudaDeviceSynchronize());
            const auto again = a.against(b);
            b.reset();
            r.run(chunk.p, b);
            CHECK_CUDA(cudaDeviceSynchronize());
            const auto d = a.against(b);
            if (d) { ++bad; std::printf("    %s: %llu bytes differ (%llu for one form twice)\n", r.name.c_str(), d, again); }
            if (!ran) { ++dead; std::printf("    %s: wrote nothing\n", r.name.c_str()); }
            g_bad += (strict ? d : 0) + again + !ran;
        }
        std::printf("    %zu index readers: %d with a difference, %d without output\n", list.size(), bad, dead);
    }
};
void check_index_readers() {
    std::printf("2. Index readers: scale and codes of a large chunk against those of a short one\n");
    lc::init_longctx_kernel_attributes();
    lc::init_longctx_mxf4_attributes();
    CHECK_CUDA(pr::init_csa2_prefill_prune_attributes());
    CHECK_CUDA(cudaFuncSetAttribute(rf::rt_csa2_indexer_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 40960));
    CHECK_CUDA(cudaFuncSetAttribute(rf::rt_csa2_indexer_q4_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 49664));
    CHECK_CUDA(cudaFuncSetAttribute(rf::rt_csa2_indexer_q8_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    int(rf::kIndexerQ8DynSmemBytes)));
    const char* names[] = {"usual scales", "scales over 60 powers of two", "smallest and largest scales",
                           "usual scales, blocks of zeros in keys and queries"};
    for (int profile : {0, 3, 1, 2}) for (int keys : {6000, 65536}) {
        const bool strict = profile == 0 || profile == 3;
        IndexBench b(keys, profile, 900u + profile * 10 + keys, profile == 3 ? -1 : 0);
        const auto n = index_values(b.chunk, b.large);
        std::printf("  %s, %d keys: %llu of %d blocks have another scale, %llu zeros had a sign, values that differ %llu, "
                    "wrong in BF16 %llu\n", names[profile], keys, n[3], b.pages * 256, n[2], n[0], n[1]);
        g_bad += n[0] + n[1];
        expect(n[3] > size_t(b.pages) * 256 / 4 && n[2] > 0, "the forms do not differ enough");
        b.heads(strict);
        b.readers(strict);
    }
    // The instruction multiplies the scale of the key by the scale of the query, so both spreads count.
    const int spreads[][2] = {{16, 0}, {24, 0}, {28, 0}, {30, 0}, {31, 0}, {32, 0}, {33, 0}, {34, 0}, {36, 0}, {40, 0}, {48, 0},
                              {0, 28}, {0, 32}, {0, 40}, {12, 12}, {16, 16}, {20, 20}, {24, 24}};
    for (const auto& x : spreads) {
        IndexBench b(65536, 100 + x[0], 7u + x[0] + 100 * x[1], x[1]);
        std::printf("  scales over %d powers of two in the key, %d in the query, idx_spread %d and %d:\n", x[0], x[1],
                    spread(b.chunk), spread(b.large));
        b.heads(x[0] + x[1] < 32);
    }
}

// ---- 3. KV readers --------------------------------------------------------------------------------------------------
struct AttnOut {
    Buf<uint8_t> fp8, sc;
    Buf<Bf16> o;
    explicit AttnOut(int m) : fp8(size_t(m) * 32768), sc(size_t(m) * 1024), o(fp8.n) {}
    void reset() { fp8.fill(0x5A); sc.fill(0x5A); o.fill(0x5A); }
    unsigned long long against(const AttnOut& x) const { return diffs(fp8, x.fp8) + diffs(sc, x.sc) + diffs(o, x.o); }
};
struct AttnBench {
    static constexpr int kLayers = 3, kLayer = 2;
    int m, p0, pages;
    Buf<Bf16> q, ring, win;
    Buf<uint8_t> win_fp8, signed_kv, plain_kv;
    Buf<int> pos, slot, table, topk, topk_n, phys;
    Buf<float> sink, freqs, split_o, split_ml;
    unsigned long long zeros = 0;

    AttnBench(int rows, int first, uint32_t seed)
        : m(rows), p0(first), pages((first + rows) / 128 + 2), q(size_t(rows) * 32768), ring(size_t(kLayers) * kSwaWindow * kHeadDim),
          win(size_t(rows) * kHeadDim), win_fp8(size_t(rows) * cq::kKvWinMxfp8RowBytes), signed_kv(size_t(pages) * 64 * kKvEntryBytes),
          plain_kv(signed_kv.n), pos(rows), slot(rows), table(size_t(4) * pages), topk(size_t(rows) * kIndexTopK), topk_n(rows),
          phys(topk.n), sink(kNumHeads), freqs(32), split_o(size_t(std::min(rows, 32)) * 64 * 3 * 512), split_ml(size_t(std::min(rows, 32)) * 64 * 3 * 2) {
        fill_bf16<<<512, 256>>>(q.p, q.n, seed, 1.4f);
        fill_bf16<<<256, 256>>>(ring.p, ring.n, seed + 1, 1.4f);
        neg_zero_dims<<<256, 256>>>(ring.p, ring.n);
        // Window keys in MXFP8 as their writer leaves them, and the BF16 copy.
        std::vector<uint8_t> h(win_fp8.n);
        for (size_t i = 0; i < h.size(); ++i) {
            const int b = int(i % cq::kKvWinMxfp8RowBytes);
            const uint32_t r = mix(i, seed + 2);
            h[i] = b >= kHeadDim ? uint8_t(116 + r % 6) : (b % 64) / 2 == 5 ? 0x80 : (r & 0x7Fu) == 0x7Fu ? uint8_t(r ^ 1u) : uint8_t(r);
        }
        win_fp8.put(h.data());
        cq::rt_kv_win_mxfp8_dequant_to_bf16_kernel<<<(m + 7) / 8, 256>>>(win_fp8.p, win.p, m);
        fill_kv<<<512, 256>>>(signed_kv.p, size_t(pages) * 64, seed + 3);
        Buf<unsigned long long> n(1);
        n.fill(0);
        drop_neg_zero<<<512, 256>>>(signed_kv.p, plain_kv.p, size_t(pages) * 64, n.p);
        zeros = n.get()[0];
        std::mt19937 rng(seed);
        std::vector<int> hp(m), hs(m, 0), hk(topk.n), hn(m), ht(table.n), order(pages);
        for (int i = 0; i < pages; ++i) order[i] = i;
        std::shuffle(order.begin(), order.end(), rng);
        for (size_t i = 0; i < ht.size(); ++i) ht[i] = order[i % pages];
        for (int i = 0; i < m; ++i) {
            hp[i] = p0 + i;
            const int avail = std::max(0, hp[i] + 1 - kSwaWindow) / 2, cnt = std::min(avail, int(kIndexTopK));
            hn[i] = i % 5 == 4 ? cnt * 2 / 3 : cnt;
            for (int k = 0; k < kIndexTopK; ++k)
                hk[size_t(i) * kIndexTopK + k] = k < hn[i] ? int(int64_t(k) * avail / hn[i]) : -1;
        }
        std::vector<float> f(32), sk(kNumHeads);
        for (int i = 0; i < 32; ++i) f[i] = std::pow(10000.f, -float(i) / 32.f);
        for (int i = 0; i < kNumHeads; ++i) sk[i] = float(i - 32) / 16.f;
        pos.put(hp.data()); slot.put(hs.data()); table.put(ht.data()); topk.put(hk.data()); topk_n.put(hn.data());
        freqs.put(f.data()); sink.put(sk.data());
        lc::lctx_resolve_topk_phys_rows_kernel<<<m, 256>>>(topk.p, topk_n.p, slot.p, table.p, phys.p, m, 0, pages);
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    void readers() {
        struct Reader { std::string name; std::function<void(const uint8_t*, AttnOut&)> run; };
        std::vector<Reader> list;
        auto add = [&](std::string n, std::function<void(const uint8_t*, AttnOut&)> f) { list.push_back({std::move(n), std::move(f)}); };
        const float scale = 1.f / std::sqrt(float(kHeadDim));
        const uint32_t f32 = pack::DTYPE_F32;
        if (m <= 32) {
            for (int heads : {4, 8, 16}) for (int splits : {1, 2, 3}) for (bool resolved : {false, true}) for (bool hi_lo : {false, true}) {
                add("decode " + std::to_string(heads) + " heads, " + std::to_string(splits) + " splits" + (hi_lo ? ", hi/lo" : ""),
                    [=](const uint8_t* kv, AttnOut& o) {
                        auto run = [&](auto tag) {
                            lc::launch_flash_decode_cqsp_splitk<decltype(tag)::value>(q.p, win.p, ring.p, nullptr, kv, nullptr,
                                table.p, topk.p, topk_n.p, resolved ? phys.p : nullptr, slot.p, pos.p, sink.p, f32, freqs.p,
                                nullptr, o.fp8.p, o.sc.p, split_o.p, split_ml.p, scale, m, kNumHeads, 0, kLayer, kLayers, 0, 2,
                                pages, p0 + m - 1, splits, nullptr, p0, nullptr, heads);
                        };
                        hi_lo ? run(std::true_type{}) : run(std::false_type{});
                    });
            }
            if (m >= 16) for (int heads : {4, 8})
                add("decode, three splits in one block, " + std::to_string(heads) + " heads", [=](const uint8_t* kv, AttnOut& o) {
                    lc::launch_flash_decode_cqsp_splitk<false>(q.p, win.p, ring.p, nullptr, kv, nullptr, table.p, topk.p, topk_n.p,
                        phys.p, slot.p, pos.p, sink.p, f32, freqs.p, nullptr, o.fp8.p, o.sc.p, split_o.p, split_ml.p, scale, m,
                        kNumHeads, 0, kLayer, kLayers, 0, 2, pages, p0 + m - 1, 3, nullptr, p0, nullptr, heads, true);
                });
            for (int splits : {1, 3})
                add("256 threads, " + std::to_string(splits) + " splits", [=](const uint8_t* kv, AttnOut& o) {
                    rf::rt_csa2_swa_flash_attn_tc_kernel<<<dim3(splits, kNumHeads / 16, m), 256>>>(q.p, win.p, ring.p, nullptr,
                        nullptr, table.p, topk.p, topk_n.p, slot.p, pos.p, sink.p, f32, o.o.p, split_o.p, split_ml.p, scale, m,
                        kNumHeads, 0, kLayer, kLayers, 0, 2, pages, splits, kv, p0);
                    if (splits > 1)
                        rf::rt_csa2_flash_split_merge_kernel<<<dim3(kNumHeads, m), 256>>>(split_o.p, split_ml.p, o.o.p, m,
                            kNumHeads, splits, nullptr, nullptr, nullptr, nullptr);
                });
            add("one warp per head", [=](const uint8_t* kv, AttnOut& o) {
                rf::rt_csa2_swa_flash_attn_kernel<<<dim3(kNumHeads / 4, m), dim3(32, 4)>>>(q.p, win.p, ring.p, nullptr, nullptr, kv,
                    table.p, topk.p, topk_n.p, slot.p, pos.p, sink.p, f32, o.o.p, scale, m, kNumHeads, 0, kLayer, kLayers, 0, 2,
                    pages, p0);
            });
        }
        auto v2 = [&](auto h) {
            constexpr int H = decltype(h)::value;
            CHECK_CUDA(cudaFuncSetAttribute(rf::rt_csa2_swa_flash_attn_cqsp_v2_kernel<H>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176));
            for (bool bf16 : {false, true})
                add("v2 " + std::to_string(H) + " heads" + (bf16 ? ", BF16 output" : ""), [=](const uint8_t* kv, AttnOut& o) {
                    rf::rt_csa2_swa_flash_attn_cqsp_v2_kernel<H><<<dim3(kNumHeads / H, m), 128, 50176>>>(q.p, win.p, ring.p, nullptr,
                        kv, table.p, topk.p, topk_n.p, slot.p, pos.p, sink.p, f32, bf16 ? nullptr : freqs.p, bf16 ? o.o.p : nullptr,
                        bf16 ? nullptr : o.fp8.p, bf16 ? nullptr : o.sc.p, scale, m, kNumHeads, 0, kLayer, kLayers, 0, 2, pages, p0);
                });
        };
        v2(std::integral_constant<int, 16>{}); v2(std::integral_constant<int, 8>{}); v2(std::integral_constant<int, 4>{});
        for (bool resolved : {false, true})
            add(std::string("prefill p15k") + (resolved ? ", resolved" : ""), [=](const uint8_t* kv, AttnOut& o) {
                CHECK_CUDA(ds41::prefill_p15k::launch_p15k_csa2_flash_attn_opt(q.p, win.p, ring.p, nullptr, kv, table.p, topk.p,
                    topk_n.p, slot.p, pos.p, sink.p, f32, freqs.p, nullptr, o.fp8.p, o.sc.p, scale, m, kNumHeads, 0, kLayer, kLayers,
                    0, 2, pages, nullptr, p0, resolved ? phys.p : nullptr));
            });
        add("prefill, first version", [=](const uint8_t* kv, AttnOut& o) {
            CHECK_CUDA(ds41::prefill_attn_opt::launch_prefill_csa2_flash_attn_opt(q.p, win.p, ring.p, nullptr, kv, table.p, topk.p,
                topk_n.p, slot.p, pos.p, sink.p, f32, freqs.p, nullptr, o.fp8.p, o.sc.p, scale, m, kNumHeads, 0, kLayer, kLayers, 0,
                2, pages, nullptr, p0));
        });
        for (int fast : {-2, 0, 2, 3}) for (bool mxfp8 : {false, true}) {
            if (fast == -2 && mxfp8) continue;
            add("token owner, " + (fast == -2 ? std::string("one stage") : "fast start " + std::to_string(fast)) +
                (mxfp8 ? ", MXFP8 window" : ""), [=](const uint8_t* kv, AttnOut& o) {
                CHECK_CUDA(cq::launch_prefill_csa2_flash_attn_cqsp64(q.p, fast == -2 ? nullptr : win_fp8.p, win.p, ring.p, nullptr,
                    kv, table.p, topk.p, topk_n.p, slot.p, pos.p, sink.p, f32, freqs.p, nullptr, o.fp8.p, o.sc.p, scale, m, kLayer,
                    kLayers, 0, 2, pages, nullptr, 0, p0, fast == -2 ? nullptr : phys.p, fast == -2 ? 0 : 2,
                    mxfp8 || fast == -2 ? nullptr : win.p, false, std::max(fast, 0)));
            });
        }
        AttnOut a(m), b(m);
        int bad = 0, dead = 0;
        for (auto& r : list) {
            a.reset(); b.reset();
            r.run(plain_kv.p, a);
            CHECK_CUDA(cudaDeviceSynchronize());
            const auto ran = a.against(b);
            r.run(plain_kv.p, b);
            CHECK_CUDA(cudaDeviceSynchronize());
            const auto again = a.against(b);
            b.reset();
            r.run(signed_kv.p, b);
            CHECK_CUDA(cudaDeviceSynchronize());
            const auto d = a.against(b);
            const bool per_head = r.name == "one warp per head";
            unsigned long long real = d;
            if (d) {
                ++bad;
                const auto x = a.o.get(), y = b.o.get();
                size_t sign = 0;
                for (size_t i = 0; i < x.size(); ++i) {
                    uint16_t u, v;
                    std::memcpy(&u, &x[i], 2); std::memcpy(&v, &y[i], 2);
                    sign += u != v && !((u | v) & 0x7FFFu);
                }
                std::printf("    %s: %llu bytes differ (%llu for one form twice), %zu BF16 values only in the sign of a zero\n",
                            r.name.c_str(), d, again, sign);
                if (per_head) real -= sign;                        // one byte each: the sign
            }
            if (!ran) { ++dead; std::printf("    %s: wrote nothing\n", r.name.c_str()); }
            g_bad += real + again + !ran;
        }
        std::printf("  M=%4d p0=%6d, %llu zeros with a sign: %zu KV readers, %d with a difference, %d without output\n", m, p0,
                    zeros, list.size(), bad, dead);
    }
};

// ---- 4. copies ------------------------------------------------------------------------------------------------------
__global__ void copy_entries(uint8_t* kv, Page* idx, int dst, int src) {
    kv_layout::kv_copy_entry<Bf16>(nullptr, kv, nullptr, idx, dst, src, int(blockIdx.x), int(threadIdx.x));
}
void check_copies() {
    // Pages 0-7: one form, 8-15 their copies by entry (forks), 16-23 by page (shared prefixes, parked slots).
    Buf<Page> idx(24);
    Buf<uint8_t> kv(size_t(24) * 64 * kKvEntryBytes);
    fill_index<<<64, 256>>>(idx.p, 24 * 64, 0, 31);
    fill_kv<<<512, 256>>>(kv.p, 24 * 64, 32);
    for (int p = 0; p < 8; ++p) {
        copy_entries<<<64, 256>>>(kv.p, idx.p, 8 + p, p);
        CHECK_TRUE(kv_layout::kv_copy_page(static_cast<Bf16*>(nullptr), kv.p, static_cast<Bf16*>(nullptr), idx.p, 16 + p, p,
            [](void* d, const void* s, size_t n) { return cudaMemcpyAsync(d, s, n, cudaMemcpyDeviceToDevice) == cudaSuccess; }),
            "page copy");
    }
    CHECK_CUDA(cudaGetLastError());
    const auto a = kv.get();
    const auto b = idx.get();
    const size_t n = a.size() / 3;
    unsigned long long bad = 0;
    for (int k : {1, 2}) bad += std::memcmp(a.data(), a.data() + k * n, n) != 0 || std::memcmp(b.data(), b.data() + 8 * k, 8 * sizeof(Page)) != 0;
    std::printf("4. Copies by entry and by page: %llu of 2 differ\n", bad);
    g_bad += bad;
}

// ---- 5. time --------------------------------------------------------------------------------------------------------
void time_writers() {
    std::printf("5. Time of the writers, ms (median of 41): row by row as before, row by row in one form, eight rows per block\n");
    for (int m : {1, 6, 64, 100, 128, 129, 160, 200, 256, 512, 732, 1024, 2048}) {
        WriterInput in(m, 5774, 1, 5);
        Written w(in.pages);
        cudaEvent_t e0, e1;
        CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
        std::vector<float> t[3];
        for (int r = -4; r < 41; ++r) for (int k = 0; k < 3; ++k) {
            const int arm = (k + r + 6) % 3;
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaEventRecord(e0));
            for (int n = 0; n < 4; ++n) arm == 2 ? in.chunk(w) : in.rows(w, arm == 0, arm == 1);
            CHECK_CUDA(cudaEventRecord(e1));
            CHECK_CUDA(cudaEventSynchronize(e1));
            float ms;
            CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            if (r >= 0) t[arm].push_back(ms / 4);
        }
        for (auto& v : t) std::sort(v.begin(), v.end());
        std::printf("  M=%4d | %.4f | %.4f | %.4f\n", m, t[0][20], t[1][20], t[2][20]);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    CHECK_CUDA(cudaSetDevice(0));
    check_writers();
    check_index_readers();
    std::printf("3. KV readers: zeros without a sign against zeros with one\n");
    for (int m : {1, 3, 6, 8, 16, 24}) AttnBench(m, 40001, 50u + m).readers();
    AttnBench(6, 700, 91).readers();
    AttnBench(256, 40000, 92).readers();
    AttnBench(1025, 7167, 93).readers();
    check_copies();
    if (argc > 1 && std::string(argv[1]) == "--time") time_writers();
    std::printf("%s: %llu\n", g_bad ? "DIFFERENT" : "EQUAL", g_bad);
    return g_bad != 0;
}
