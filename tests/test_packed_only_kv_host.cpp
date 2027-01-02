#include "ds41_engram_prewarm.hpp"
#include "ds41_fp4_e2m1.hpp"
#include "ds41_kv_layout.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <vector>

namespace {
using namespace ds41::kv_layout;
using namespace ds41::longctx;
using namespace ds41::engram_pw;
constexpr size_t MiB = 1u << 20;
constexpr size_t GiB = 1u << 30;

void check_layout() {
    unsetenv("DS41_KV_PACKED_ONLY");
    assert(kv_packed_only_from_env());
    setenv("DS41_KV_PACKED_ONLY", "0", 1);
    assert(!kv_packed_only_from_env());
    setenv("DS41_KV_PACKED_ONLY", "1", 1);
    assert(kv_packed_only_from_env());
    static_assert(sizeof(PackedIndexPage) == 4352);
    static_assert(offsetof(PackedIndexPage, scales) == 4096);
    static_assert(ds41::kKvEntryBytes == 288 && ds41::kIndexKeyBytes == 68);
    for (size_t t : {MiB / 2, 2 * MiB, 4 * MiB, 8 * MiB, 16 * MiB}) {
        const auto pk = kv_pool_layout(16, t, 40, MiB, true);
        const auto ab = kv_pool_layout(16, t, 40, MiB, false);
        const size_t reserve = 16 * 4 * 64;
        const size_t metadata = 16 * 6283392; // 40 KiB per ring slot and request slot: 16 ring slots, for copies of up to 15 tokens
        assert(pk.pages_per_slot == 16384 && pk.pages == ab.pages);
        assert(pk.comp == 0 && pk.idx == 0);
        assert(pk.comp_fp4 == t * 720 + reserve * 288);
        assert(pk.idx_packed == t * 170 + reserve * 68);
        assert(ab.comp == t * 2560 + reserve * 1024);
        assert(ab.idx == t * 640 + reserve * 256);
        assert(pk.bytes() == 890 * t + reserve * 356 + metadata);
        assert(ab.bytes() == 4090 * t + reserve * 1636 + metadata);
        const double ratio = double(ab.bytes() - metadata) / (pk.bytes() - metadata);
        assert(std::abs(ratio - 4.596) < 0.0005);
        if (t == 4 * MiB) assert(pk.bytes() <= 3.6 * GiB && ab.bytes() == 17261938688ull);
        if (t == 16 * MiB) assert(pk.bytes() <= 14.1 * GiB);
        std::printf("  %zu tokens: packed=%zu (%.4f GiB) legacy=%zu bytes\n",
                    t, pk.bytes(), double(pk.bytes()) / GiB, ab.bytes());
    }
    const auto odd = kv_pool_layout(1, 513, 40, 65, true);
    assert(odd.pages == 25 && odd.pages_per_slot == 2);

    // Two slots each reference 128 tokens (five pages) and a private tail.
    struct Pool {
        int used;
        int max_slots() const { return 2; }
        int kv_pool_tokens() const { return 4096; }
        int slot_seq_len(int i) const { return 128 + 2 * (i + 1); }
        std::vector<int> slot_page_table(int, int src) const {
            return std::vector<int>(1 + 2 / ds41::kKvCompressRatios[src]);
        }
        int used_pages() const { return used; }
    };
    assert(resident_tokens(Pool{18}) == 262); // independent prefixes
    assert(resident_tokens(Pool{13}) == 134); // one shared 128-token prefix
}

void check_mla() {
    // All finite positive E4M3 scales and both signs of every E2M1 value.
    // The historical MLA writer takes the sign AFTER rounding to the grid.
    std::array<uint8_t, 288> row{};
    constexpr float inputs[] = {0.25f, 0.5f, 1.25f, 1.5f, 2.5f, 3.0f, 5.0f, 6.0f};
    for (int base = 1; base <= 126; ++base) {
        for (int d = 0; d < 512; ++d) {
            const float x = (d & 8 ? -1.f : 1.f) * inputs[d & 7];
            const float q = ds41::quant_fp4_e2m1_scalar(x);
            const uint8_t nib = lctx_encode_fp4_e2m1_nibble(q);
            assert(nib == ((d % 16 == 8) ? 0 : d % 16));
            if (d & 1) row[d / 2] |= nib << 4;
            else row[d / 2] = nib;
            row[256 + d / 16] = 1 + (base - 1 + d / 16) % 126;
        }
        for (int d = 0; d < 512; ++d) {
            const float scale = fp8_e4m3fn_to_float_exact(row[256 + d / 16]);
            const float got = unpack_fp4(row.data(), d, scale);
            const float ref = ds41::decode_fp4_e2m1_nibble(d % 16 == 8 ? 0 : d % 16) * scale;
            assert(float_to_bf16_rne_exact(got) == float_to_bf16_rne_exact(ref));
            assert(got == bf16_to_float_exact(float_to_bf16_rne_exact(got)));
        }
    }
}

// Independent legacy repacker: choose the smallest power-of-two scale
// covering the BF16 block, then quantize adjacent values in scalar order.
void check_index() {
    PackedIndexPage direct{}, fused{}, legacy{};
    constexpr float grid[] = {-0.25f, -0.75f, 1.25f, 1.75f, -2.5f, 0.f, 3.f, -1.5f};
    for (int row = 0; row < 64; ++row) {
        for (int b = 0; b < 4; ++b) {
            std::array<float, 32> bf{};
            std::array<uint8_t, 32> nib{};
            // Maximum 3.25 rounds to 3, so repacking must halve the scale.
            const float peak = b == 0 ? 3.25f : b == 1 ? 5.5f : b == 2 ? 4.f : 0.f;
            const float unit = std::ldexp(1.f, row - 32);
            const auto sc = lctx_ue8m0_from_amax_fp4(peak * unit);
            const float scale = ue8m0_to_float_exact(sc);
            float max_bf = 0;
            for (int i = 0; i < 32; ++i) {
                const float v = peak == 0 ? 0 : (i == 31 ? peak : grid[i % 8]) * unit;
                nib[i] = lctx_encode_fp4_e2m1_nibble(v / scale);
                bf[i] = bf16_to_float_exact(float_to_bf16_rne_exact(
                    ds41::quant_fp4_e2m1_scalar(v / scale) * scale));
                max_bf = std::max(max_bf, std::abs(bf[i]));
            }
            const auto resc = lctx_ue8m0_from_amax_fp4(max_bf);
            if (b == 0) assert(resc + 1 == sc);
            uint8_t ref_sc = 1;
            while (6.f * std::ldexp(1.f, int(ref_sc) - 127) < max_bf) ++ref_sc;
            legacy.scales[row][b] = ref_sc;
            for (int i = 0; i < 32; i += 2) {
                const int d = b * 32 + i;
                store_index_lane(direct, row, d, nib[i], nib[i + 1], sc);
                const float inv = 1.f / ue8m0_to_float_exact(resc);
                store_index_lane(fused, row, d, lctx_encode_fp4_e2m1_nibble(bf[i] * inv),
                                 lctx_encode_fp4_e2m1_nibble(bf[i + 1] * inv), resc);
                const float ref = std::ldexp(1.f, int(ref_sc) - 127);
                legacy.values[row][d / 2] = ds41::encode_fp4_e2m1_nibble(bf[i] / ref) |
                                            (ds41::encode_fp4_e2m1_nibble(bf[i + 1] / ref) << 4);
            }
            for (int i = 0; i < 32; ++i) {
                const int d = b * 32 + i;
                const float normal = unpack_fp4(direct.values[row], d, ue8m0_to_float_exact(direct.scales[row][b]));
                const float opt = unpack_fp4(fused.values[row], d, ue8m0_to_float_exact(fused.scales[row][b]));
                assert(float_to_bf16_rne_exact(normal) == float_to_bf16_rne_exact(bf[i]));
                assert(float_to_bf16_rne_exact(opt) == float_to_bf16_rne_exact(bf[i] == 0 ? 0.f : bf[i]));
            }
        }
    }
    assert(std::memcmp(&legacy, &fused, sizeof(fused)) == 0);
    assert((direct.values[0][0] & 15) == 8 && (fused.values[0][0] & 15) == 0);
}

void check_forks(bool mla, bool idx) {
    // Pages 0,1 are parent tails. Pages 2,3 are private fork pages.
    std::vector<uint8_t> fp4(4 * 64 * 288);
    std::vector<PackedIndexPage> packed(4);
    std::vector<uint16_t> kv(mla ? 4 * 64 * 512 : 0), ik(idx ? 4 * 64 * 128 : 0);
    auto* a = mla ? kv.data() : nullptr;
    auto* b = idx ? ik.data() : nullptr;
    for (int r = 0; r < 128; ++r) {
        std::memset(&fp4[r * 288], r + 1, 288);
        std::memset(packed[r / 64].values[r % 64], r + 2, 64);
        std::memset(packed[r / 64].scales[r % 64], r + 3, 4);
        if (mla) std::fill_n(a + r * 512, 512, r + 4);
        if (idx) std::fill_n(b + r * 128, 128, r + 5);
    }
    const auto orig = fp4;
    const auto orig_idx = packed;
    for (int len : {63,64,65,127,128,129,511,512,513}) {
        for (int ratio : ds41::kKvCompressRatios) {
            const int committed = len / ratio;
            const int tail = committed % 64;
            const int end = (len + 8) / ratio;
            const int pages = kv_pages_for_entries(committed);
            const auto plan = kv_fork_pages(len, len + 8, ratio, pages);
            assert(plan.shared == committed / 64 && plan.copy_tail == (tail != 0));
            assert(plan.needed == (end + 63) / 64);
            std::fill(fp4.begin() + 128 * 288, fp4.end(), 0);
            packed[2] = packed[3] = {};
            if (mla) std::fill(kv.begin() + 128 * 512, kv.end(), 0);
            if (idx) std::fill(ik.begin() + 128 * 128, ik.end(), 0);
            size_t bytes = 0;
            auto copy = [&](void* dst, const void* src, size_t n) {
                std::memcpy(dst, src, n);
                bytes += n;
                return true;
            };
            if (plan.copy_tail)
                assert(kv_copy_page(a, fp4.data(), b, packed.data(), 2, 0, copy));
            assert(bytes == (tail ? 64u * (356 + mla * 1024 + idx * 256) : 0u));
            // Synchronize tentative prefix rows, including a possible second page.
            for (int r = tail; r < tail + end - committed; ++r)
                for (int tid = 0; tid < 256; ++tid)
                    kv_copy_entry(a, fp4.data(), b, packed.data(), 2 + r / 64, r / 64, r % 64, tid);
            for (int accepted = 0; accepted <= 8; ++accepted) {
                const int keep = (len + accepted) / ratio;
                assert(kv_pages_for_entries(keep) == (keep + 63) / 64);
                std::vector<int32_t> table, freed;
                for (int page = 0; page < plan.needed; ++page)
                    table.push_back(page < plan.shared ? 100 + page : 2 + page - plan.shared);
                kv_release_tail(table, freed, kv_pages_for_entries(keep));
                assert(int(table.size()) == (keep + 63) / 64);
                assert(int(table.size() + freed.size()) == plan.needed);
                for (int page = 0; page < plan.shared; ++page) assert(table[page] == 100 + page);
                for (int page : freed) assert(page >= 2 && page < 4);
                if (accepted == 0) assert(int(table.size()) == pages);
                for (int r = 0; r < tail + keep - committed; ++r) {
                    const auto& pg = packed[2 + r / 64];
                    assert(!std::memcmp(&fp4[(128 + r) * 288], &orig[r * 288], 288));
                    assert(!std::memcmp(pg.values[r % 64], orig_idx[r / 64].values[r % 64], 64));
                    assert(!std::memcmp(pg.scales[r % 64], orig_idx[r / 64].scales[r % 64], 4));
                    if (mla) assert(!std::memcmp(a + (128 + r) * 512, a + r * 512, 1024));
                    if (idx) assert(!std::memcmp(b + (128 + r) * 128, b + r * 128, 256));
                }
            }
            fp4[(128 + tail) * 288] ^= 0xff;
            packed[2].scales[tail][0] ^= 0xff;
            assert(!std::memcmp(fp4.data(), orig.data(), 128 * 288));
            assert(!std::memcmp(packed.data(), orig_idx.data(), 2 * sizeof(PackedIndexPage)));
        }
    }
}

// The pool runs out of pages at every point of a fork. The rollback gives back the pages of the fork, each once, and never
// one of the source.
void check_fork_without_pages() {
    int cut = 0;
    for (int len : {63, 128, 513, 4096 * 5 + 17}) {
        for (int ratio : ds41::kKvCompressRatios) {
            std::vector<int32_t> source;
            for (int page = 0; page < kv_pages_for_entries(len / ratio); ++page) source.push_back(100 + page);
            const auto before = source;
            const auto plan = kv_fork_pages(len, len + 200, ratio, static_cast<int>(source.size()));
            const int own = plan.needed - plan.shared;
            for (int left = 0; left <= own; ++left) {
                std::vector<int32_t> fork{7, 8}, pool, freed;
                for (int page = 0; page < left; ++page) pool.push_back(9000 + page);
                const auto all = pool;
                int shared = 0; // as in a new fork entry
                const bool ok = kv_build_fork_table(fork, source, plan, shared, [&]() -> int32_t {
                    if (pool.empty()) return -1;
                    const int32_t page = pool.back();
                    pool.pop_back();
                    return page;
                });
                assert(ok == (left == own) && shared == plan.shared);
                assert(static_cast<int>(fork.size()) == plan.shared + left && pool.empty());
                cut += !ok && plan.shared > 0;
                kv_release_fork_table(fork, shared, [&](int32_t page) { freed.push_back(page); });
                assert(fork.empty() && freed == all && source == before);
            }
        }
    }
    assert(cut > 0); // the case that matters: shared pages were in the table when the pool ran out
}

void check_write_form() {
    auto same = [](KvWriteForm f, bool eight, bool keep, bool rescale) {
        return f.eight_rows == eight && f.keep_neg_zero == keep && f.rescale_index == rescale;
    };
    for (int rows : {1, 100, 128, 129, 2048, 2049}) {
        const bool large = rows >= 129;
        for (bool prefill_class : {false, true}) {
            // One node: one form of the bytes for every row count, for prefill and decode.
            assert(same(kv_write_form(1, rows, prefill_class, false), large, false, true));
            // Forks: a short chunk goes row by row, which copies its rows to them.
            assert(same(kv_write_form(1, rows, prefill_class, true), large && !prefill_class, false, true));
            // Two to four nodes: the prefill class writes the bytes of a sharded chunk, the others as before.
            for (int world : {2, 3, 4})
                for (bool fork : {false, true})
                    assert(same(kv_write_form(world, rows, prefill_class, fork), large && !prefill_class, prefill_class, false));
        }
    }
}

void check_scale_spread() {
    PackedIndexPage page{};
    assert(index_scale_spread(page, 0) == 0);
    auto block = [&](int row, int b, uint8_t byte, uint8_t scale) {
        page.values[row][b * 16 + 7] = byte;
        page.scales[row][b] = scale;
    };
    block(3, 1, 0x70, 90); // 6.0
    assert(index_scale_spread(page, 3) == 0); // one block with values
    block(3, 2, 0x0D, 128); // -3.0
    assert(index_scale_spread(page, 3) == 37);
    block(3, 2, 0x0F, 127); // the same value with half the scale
    assert(index_scale_spread(page, 3) == 37);
    block(3, 0, 0x88, 1); // zeros with a sign, at the scale of a zero block
    assert(index_scale_spread(page, 3) == 37);
    block(3, 3, 0x17, 60);
    assert(index_scale_spread(page, 3) == 67 && index_scale_spread(page, 2) == 0 && index_scale_spread(page, 4) == 0);
}

void check_engram() {
    assert(parse_engram_safety_floor_mib_spec(nullptr) == 9216);
    assert(parse_engram_safety_floor_mib_spec("3071") == 3072);
    assert(compute_safe_engram_cache_mib(8192, 0) == 0);
    for (size_t floor : {3072u, 4096u, 8192u}) {
        for (const char* spec : {"auto", "16384"}) {
            const auto live = parse_engram_cache_mib_spec(spec, 12288, true, 0, floor);
            assert(live.cache_mib == 12288 - floor && live.post_alloc_free_mib == floor);
            assert(parse_engram_cache_mib_spec(spec, floor + 128, true, 128, floor).cache_mib == 0);
        }
    }
}
} // namespace

int main() {
    check_layout();
    check_mla();
    check_index();
    check_fork_without_pages();
    check_write_form();
    check_scale_spread();
    for (bool mla : {false, true})
        for (bool idx : {false, true}) check_forks(mla, idx);
    check_engram();
    std::puts("Pass 32C packed-only KV host tests passed");
}
