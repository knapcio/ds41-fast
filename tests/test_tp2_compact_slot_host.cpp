// ============================================================================
// tests/test_tp2_compact_slot_host.cpp: compact resident expert slots
//   (`include/ds41_tp2_compact_slot.hpp`, DS41_TP2_COMPACT_SLOTS), at the expert width of two ranks and of one
//   1. Layout offsets, alignment and slot reference tags
//   2. Scale rows: exact pack/unpack against the raw reader, detection of wide rows
//   3. Whole slots: every weight byte and every scale equal the raw blob
//   4. Wide rows: spans 4..255 at every block of S1, S3 and S2, all scale values, any packing order, a full pool
//   5. Boot check over an experts file, and boot preload into compact slots
//   6. Promotion: host mirror of the GPU kernel, and the NVMe proxy end to end, with prefill seeds
//   7. avg_cap gained at equal RAM
//   8. Compact experts files: converter, packer, header checks, and the engine reading one
// ============================================================================

#define DS41_TP4_RUNTIME_HOST_TP2_ONLY 1
#include "ds41_tp2_prefill_wave_lm.cuh"
#include "tp2_sim_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace tp2_sim;

// A 128 B aligned slot with guard bytes behind it.
struct SlotMem {
    CompactSlotLayout    l;
    std::vector<uint8_t> mem;
    explicit SlotMem(const CompactSlotLayout& layout)
        : l(layout), mem(static_cast<size_t>(layout.stride_bytes) + 256u, uint8_t{0xCD}) {}
    uint8_t* base() { return mem.data() + (128u - reinterpret_cast<uintptr_t>(mem.data()) % 128u) % 128u; }
    uint8_t* ref() { return make_slot_ref(base(), true); }
    uint8_t* scales() { return base() + l.off_s1; }
    bool guard_ok() {
        const uint8_t* p = base() + l.stride_bytes;
        return std::all_of(p, p + 128, [](uint8_t v) { return v == 0xCDu; });
    }
};

void test_layout_and_refs(const CompactSlotLayout& l) {
    const auto&    g   = l.raw;
    const uint64_t raw = g.slot_bytes;
    CHECK(l.valid() && layout_of(Blob(static_cast<size_t>(raw))).stride_bytes == l.stride_bytes);
    CHECK(l.stride_bytes % kPageBytes == 0ULL && l.stride_bytes < raw);
    if (l.w2_split == 1u) {
        CHECK(l.stride_bytes == 9048064ULL && raw - l.stride_bytes == 380ULL * 1024ULL); // 8.629 MiB
        CHECK(l.pool_bytes == 55040u && l.scale_rows() == 7424u);
    } else {
        CHECK(l.stride_bytes == 18100224ULL && raw - l.stride_bytes == 756ULL * 1024ULL); // 17.262 MiB
        CHECK(l.pool_bytes == 114176u && l.scale_rows() == 14848u);
        CHECK(l.pool_bytes >= 108u * 1024u && l.pool_bytes > 94104u); // L39 E7 needs 47,196 + 46,908 B
    }
    CHECK(l.off_s1 + l.scale_bytes() == l.off_w2 && l.off_w2 + g.w2_bytes == l.stride_bytes);
    // The parts do not overlap and all fit.
    CHECK(l.off_w1 == 0u && l.off_w3 == g.w1_bytes && l.off_s1 == l.off_w3 + g.w3_bytes);
    // Both blocks of a compact blob are whole pages: the drive reads nothing else.
    CHECK(l.off_w2 % kPageBytes == 0ULL && g.w2_bytes % kPageBytes == 0ULL);
    CHECK(l.off_s1 + uint64_t(l.rows_w13) * kPackedRowBytesW13 <= l.off_s3);
    CHECK(l.off_s3 + uint64_t(l.rows_w13) * kPackedRowBytesW13 <= l.off_s2);
    CHECK(l.off_s2 + uint64_t(l.rows_w2) * kPackedRowBytesW2 <= l.off_wide);
    CHECK(l.off_wide + l.pool_bytes == l.off_w2);
    CHECK(uint64_t(l.rows_w2) * kScaleBlksW2 == g.s2_bytes && uint64_t(l.rows_w13) * kScaleBlksW13 == g.s1_bytes);
    CHECK(s13_to_wide_rows(g.inter_per_rank, true) == l.off_wide - l.off_s1);
    CHECK(s13_to_wide_rows(g.inter_per_rank, false) == l.off_wide - l.off_s3);
    CHECK(has_compact_slots(1152) && has_compact_slots(2304) && !has_compact_slots(768) && !has_compact_slots(576));

    // Three real slots, so that every address formed below lies inside the buffer. Nothing is read.
    const std::unique_ptr<uint8_t, void (*)(void*)> own(
        static_cast<uint8_t*>(std::aligned_alloc(128u, static_cast<size_t>(3u * raw))), std::free);
    uint8_t* const mem = own.get();
    CHECK(mem != nullptr);
    uint8_t* const raw_ref = make_slot_ref(mem, false);
    uint8_t* const cmp_ref = make_slot_ref(mem, true);
    CHECK(raw_ref == mem && !slot_ref_is_compact(raw_ref) && slot_ref_address(raw_ref) == mem);
    CHECK(slot_ref_is_compact(cmp_ref) && slot_ref_address(cmp_ref) == mem);
    CHECK(!slot_ref_is_compact(nullptr));

    // Raw views reproduce the file offsets; the stash override moves W2/S2 of raw slots only.
    const Tp2SlotView r = view_expert_slot(raw_ref, g);
    CHECK(r.w1 == mem + g.off_w1 && r.w3 == mem + g.off_w3 && r.w2 == mem + g.off_w2);
    CHECK(r.s1 == mem + g.off_s1 && r.s3 == mem + g.off_s3 && r.s2 == mem + g.off_s2 && !r.compact);
    const Tp2SlotViewW2 st = view_expert_slot_w2(raw_ref, 0u, 4096u, g.inter_per_rank);
    CHECK(st.w2 == mem && st.s2 == mem + 4096 && !st.compact);
    const Tp2SlotViewW2 cw = view_expert_slot_w2(cmp_ref, 0u, 4096u, g.inter_per_rank);
    CHECK(cw.w2 == mem + l.off_w2 && cw.s2 == mem + l.off_s2 && cw.wide == mem + l.off_wide && cw.compact);
    const Tp2SlotView c = view_expert_slot(cmp_ref, g);
    CHECK(c.compact && c.w1 == mem && c.w3 == mem + l.off_w3 && c.w2 == mem + l.off_w2);
    CHECK(c.s1 == mem + l.off_s1 && c.s3 == mem + l.off_s3 && c.s2 == mem + l.off_s2 && c.wide == mem + l.off_wide);
    // A scale table carries the same tag. Raw rows are opened without a read.
    const ScaleRowRef raw_row = open_slot_scale_row(r.s2, 7u, kScaleBlksW2, 0u);
    CHECK(raw_row.row == r.s2 + 7u * 36u && raw_row.mode == kScaleRowRaw && raw_row.base == 0u);

    // Pool backing: compact stride and tag for residents only.
    Tp2PoolBacking pb{};
    pb.slot_bytes              = raw;
    pb.resident_layer_bases[3] = mem;
    pb.demand_staging_base     = mem;
    pb.demand_staging_slots    = 4u;
    CHECK(pb.resident_slot_stride() == raw);
    CHECK(pb.resident_slot_ptr(3u, 2u) == mem + 2u * raw);
    pb.resident_compact = true;
    CHECK(pb.resident_slot_stride() == l.stride_bytes);
    CHECK(slot_ref_address(pb.resident_slot_ptr(3u, 2u)) == mem + 2u * l.stride_bytes);
    CHECK(slot_ref_is_compact(pb.resident_slot_ptr(3u, 2u)));
    CHECK(pb.resident_slot_ptr(4u, 0u) == nullptr); // no slab: null, not a tagged null
    CHECK(pb.demand_staging_ptr(2u) == mem + 2u * raw);
    // A compact file: every slot is compact, whatever the pool says.
    for (const bool resident_compact : {true, false}) {
        pb.resident_compact = resident_compact;
        pb.slot_bytes       = l.stride_bytes;
        CHECK(pb.blob_compact() && pb.resident_slot_stride() == l.stride_bytes);
        CHECK(pb.resident_slot_ptr(3u, 2u) == make_slot_ref(mem + 2u * l.stride_bytes, true));
        CHECK(pb.demand_staging_ptr(2u) == make_slot_ref(mem + 2u * l.stride_bytes, true));
        CHECK(pb.resident_slot_ptr(4u, 0u) == nullptr);
    }
    pb.resident_compact = true;
    pb.slot_bytes = raw - 65536u; // a slot size without a compact layout
    CHECK(pb.resident_slot_stride() == 0ULL);
}

void test_scale_rows() {
    std::mt19937 rng(7u);
    for (uint32_t blocks : {kScaleBlksW13, kScaleBlksW2}) {
        std::vector<uint8_t> raw(blocks), row(packed_scale_row_bytes(blocks) + 1u);
        for (uint32_t span = 0u; span <= kPackedScaleMaxSpan; ++span) {
            for (uint32_t base = 0u; base + span <= 255u; ++base) {
                for (auto& v : raw) v = static_cast<uint8_t>(base + rng() % (span + 1u));
                row.back() = 0xEEu;
                CHECK(pack_scale_row(raw.data(), blocks, row.data()));
                CHECK(row.back() == 0xEEu); // nothing written past the row
                CHECK(wide_scale_row(row.data(), row[0], row.data()) == nullptr); // never taken for a wide row
                for (uint32_t kb = 0u; kb < blocks; kb += 4u) {
                    CHECK(read_packed_scales4(row.data(), 0u, blocks, kb, nullptr) == load_scale_u32(raw.data() + kb));
                }
            }
        }
        // A single block outside the span makes the row wide, wherever it sits, and leaves the output alone.
        for (uint32_t k = 0u; k < blocks; ++k) {
            std::fill(raw.begin(), raw.end(), uint8_t{100});
            raw[k] = static_cast<uint8_t>(k % 2u ? 104u : 96u);
            std::fill(row.begin(), row.end(), uint8_t{0x5A});
            CHECK(!pack_scale_row(raw.data(), blocks, row.data()));
            for (uint8_t v : row) CHECK(v == 0x5Au);
        }
    }
}

void test_whole_slots(const CompactSlotLayout& l) {
    const Blob blob = make_blob(11u, l);
    std::vector<uint8_t> mem(blob.size() + 128u, uint8_t{0xCD});
    uint8_t* const base = mem.data() + (128u - reinterpret_cast<uintptr_t>(mem.data()) % 128u) % 128u;

    CHECK(write_resident_slot(make_slot_ref(base, true), blob.data(), blob.size(), host_copy));
    CHECK(slot_matches_blob(make_slot_ref(base, true), blob));
    CHECK(base[l.stride_bytes] == 0xCDu); // stays inside its stride
    // A tagged table opens the same rows as the plain one.
    const uint32_t to_wide = static_cast<uint32_t>(l.off_wide - l.off_s2);
    uint32_t       n_wide  = 0u;
    for (uint32_t row = 0u; row < l.rows_w2; ++row) {
        const ScaleRowRef a = open_slot_scale_row(base + l.off_s2 + 1, row, kScaleBlksW2, to_wide);
        const ScaleRowRef b = open_packed_scale_row(base + l.off_s2, row, kScaleBlksW2, base + l.off_wide);
        CHECK(a.row == b.row && a.mode == b.mode && a.base == b.base);
        n_wide += a.mode == kScaleRowRaw;
    }
    CHECK(n_wide > 0u);
    // The two halves of a 72-block row have bases of their own.
    if (l.w2_split == 2u) {
        uint32_t differ = 0u;
        for (uint32_t row = 0u; row < l.rows_w2; row += 2u) {
            differ += base[l.off_s2 + row * kPackedRowBytesW2] != base[l.off_s2 + (row + 1u) * kPackedRowBytesW2];
        }
        CHECK(differ > l.rows_w2 / 4u);
    }
    // The comparison notices one wrong scale and one wrong weight.
    base[l.off_s2 + 5u * kPackedRowBytesW2 + 3u] ^= 0x10u;
    CHECK(!slot_matches_blob(make_slot_ref(base, true), blob));
    base[l.off_s2 + 5u * kPackedRowBytesW2 + 3u] ^= 0x10u;
    base[l.off_w2 + 77u] ^= 1u;
    CHECK(!slot_matches_blob(make_slot_ref(base, true), blob));

    CHECK(write_resident_slot(make_slot_ref(base, false), blob.data(), blob.size(), host_copy));
    CHECK(std::memcmp(base, blob.data(), blob.size()) == 0);

    // A short source and a failed copy are refused.
    CHECK(!write_resident_slot(make_slot_ref(base, true), blob.data(), 4096u, host_copy));
    CHECK(!write_resident_slot(make_slot_ref(base, true), blob.data(), blob.size(),
                               [](uint8_t*, const uint8_t*, size_t) { return false; }));

    // The prefill wave tables bind a compact hot slot and a raw cold slot side by side.
    std::array<const uint8_t*, kNumExperts> hot{}, cold{};
    uint8_t* const hot_ref = make_slot_ref(base, true);
    hot[5]  = hot_ref;
    cold[9] = blob.data();
    ds41::tp2_wave_lm::AscendingEidWave wave{};
    wave.e_lo        = 0;
    wave.e_hi        = 16;
    wave.active_eids = {5u, 9u};
    auto eff = std::make_unique<ds41::tp2_wave_lm::Tp2WaveEffectivePtrTables>();
    CHECK(ds41::tp2_wave_lm::build_wave_effective_ptrs(wave, l.raw, hot.data(), cold.data(), *eff));
    CHECK(eff->slot_bases[5] == hot_ref && eff->slot_bases[9] == blob.data());
    CHECK(eff->w2_ptrs[5] == base + l.off_w2 && eff->s2_ptrs[5] == base + l.off_s2);
    CHECK(eff->w2_ptrs[9] == blob.data() + l.raw.off_w2 && eff->s2_ptrs[9] == blob.data() + l.raw.off_s2);
}

bool pack(const Blob& blob, SlotMem& slot) {
    const bool ok = write_resident_slot(slot.ref(), blob.data(), blob.size(), host_copy);
    CHECK(slot.guard_ok());
    return ok;
}

// The weights are never the subject here, so all blobs share zero weights and the scale 100.
Blob flat_blob(const CompactSlotLayout& l) {
    Blob b(static_cast<size_t>(l.raw.slot_bytes), uint8_t{0});
    for (uint32_t row = 0u; row < l.scale_rows(); ++row) {
        std::memset(b.data() + scale_row_off(l, row), 100, scale_row_len(l, row));
    }
    return b;
}

void test_wide_rows(const CompactSlotLayout& l) {
    const uint32_t kS1 = 0u, kS3 = l.rows_w13, kS2 = 2u * l.rows_w13;
    std::mt19937 rng(77u);
    SlotMem slot(l);
    const Blob flat = flat_blob(l);
    CHECK(wide_row_bytes(flat) == 0u && pack(flat, slot) && slot_matches_blob(slot.ref(), flat));

    // The spans of the real weights (4..6), the first ones beyond, and the widest: the outlier sits once at every
    // block of an S2 row, so in both chunks 0..17 and 18..35, and in a different block of each S1 and S3 row.
    for (uint32_t span : {4u, 5u, 6u, 7u, 15u, 16u, 254u, 255u}) {
        for (uint32_t part = 0u; part < 2u; ++part) { // S1 and S3 blocks 0..79, then 80..159
            Blob b = flat;
            for (uint32_t k = 0u; k < kScaleBlksW2; ++k) {
                const uint32_t row = kS2 + (k * 1021u + span) % l.rows_w2;
                set_row_span(b, row, span, (k + 18u) % kScaleBlksW2, k, rng); // extremes in different chunks
                set_row_span(b, kS2 + (k * 1021u + span + 7u) % l.rows_w2, span, k / 18u * 18u + (k + 1u) % 18u, k,
                             rng); // both extremes in one chunk
            }
            for (uint32_t k = 0u; k < 80u; ++k) {
                const uint32_t at = part * 80u + k;
                set_row_span(b, kS1 + (k * 29u + span) % l.rows_w13, span, (at + 1u) % kScaleBlksW13, at, rng);
                set_row_span(b, kS3 + (k * 31u + span) % l.rows_w13, span, at, (at + 81u) % kScaleBlksW13, rng);
            }
            CHECK(wide_row_bytes(b) == 2u * kScaleBlksW2 * kScaleBlksW2 + 160u * kScaleBlksW13);
            CHECK(pack(b, slot) && slot_matches_blob(slot.ref(), b));
        }
    }

    // First and last row of each table, with one outlier in an otherwise flat row, up and down.
    for (uint32_t row : {kS1, kS3 - 1u, kS3, kS2 - 1u, kS2, l.scale_rows() - 1u}) {
        for (int delta : {-100, -4, 4, 155}) {
            for (uint32_t at : {0u, 17u, 18u, 35u}) {
                Blob b = flat;
                b[scale_row_off(l, row) + at] = static_cast<uint8_t>(100 + delta);
                CHECK(wide_row_bytes(b) == scale_row_len(l, row));
                CHECK(pack(b, slot) && slot_matches_blob(slot.ref(), b));
                CHECK(slot.scales()[locate_slot_scale_row(l, row).packed] == 0xFFu);
            }
        }
    }

    // No scale value is reserved: rows of all 256 values, rows that start like the marker itself, and rows of 255
    // and 252..255, which pack with a base of 255 or next to it.
    {
        Blob b = flat;
        uint32_t used = 0u;
        for (uint32_t r = 0u; r < 60u; ++r) {
            for (uint32_t row : {kS1 + r, kS3 + r, kS2 + r}) {
                uint8_t* p = b.data() + scale_row_off(l, row);
                const uint32_t n = scale_row_len(l, row);
                for (uint32_t k = 0u; k < n; ++k) {
                    p[k] = static_cast<uint8_t>(r % 4u == 0u ? 255u
                                              : r % 4u == 1u ? 252u + (k + r) % 4u
                                              : r % 4u == 2u ? k * 97u + r * 13u
                                                             : (k < 4u ? (0x000001FFu >> (8u * k)) & 0xFFu : 0u));
                }
                if (r % 4u >= 2u) used += n;
            }
        }
        CHECK(wide_row_bytes(b) == used && pack(b, slot) && slot_matches_blob(slot.ref(), b));
        for (uint32_t row : {kS1, kS3, kS2, kS1 + 1u, kS3 + 1u, kS2 + 1u}) { // packed, not wide
            const uint8_t* p = slot.scales() + locate_slot_scale_row(l, row).packed;
            CHECK(wide_scale_row(p, p[0], p) == nullptr);
        }
    }

    // The comparison notices a wrong pool byte and a wrong pool offset, in each table.
    const Blob mixed = make_blob(78u, l);
    CHECK(wide_row_bytes(mixed) > 0u && pack(mixed, slot) && slot_matches_blob(slot.ref(), mixed));
    slot.base()[l.off_wide + 1u] ^= 1u;
    CHECK(!slot_matches_blob(slot.ref(), mixed));
    slot.base()[l.off_wide + 1u] ^= 1u;
    for (uint32_t row : {kS1 + 3u, kS3 + 5u, kS2 + 9u}) {
        Blob b = mixed;
        set_row_span(b, row, 5u, 1u, 2u, rng);
        CHECK(pack(b, slot) && slot_matches_blob(slot.ref(), b));
        slot.scales()[locate_slot_scale_row(l, row).packed + 2u] ^= 1u;
        CHECK(!slot_matches_blob(slot.ref(), b));
    }

    // A slot that held wide rows takes an expert without any, and the other way round.
    CHECK(pack(flat, slot) && slot_matches_blob(slot.ref(), flat));
    CHECK(pack(mixed, slot) && slot_matches_blob(slot.ref(), mixed));
}

// The first `n1`, `n3` and `n2` rows of S1, S3 and S2 are wide.
Blob blob_with_wide_rows(const Blob& flat, uint32_t n1, uint32_t n3, uint32_t n2) {
    Blob b = flat;
    std::mt19937 rng(n1 * 7u + n3 * 3u + n2);
    for (uint32_t i = 0u; i < n1; ++i) set_row_span(b, i, 5u, 0u, 1u, rng);
    for (uint32_t i = 0u; i < n3; ++i) set_row_span(b, layout_of(b).rows_w13 + i, 5u, 0u, 1u, rng);
    for (uint32_t i = 0u; i < n2; ++i) set_row_span(b, 2u * layout_of(b).rows_w13 + i, 5u, 0u, 1u, rng);
    return b;
}

// The GPU promotion kernel: threads take rows in stripes and reserve pool room from one counter as they arrive.
bool pack_like_gpu(const Blob& blob, SlotMem& slot, uint32_t n_threads, uint32_t seed) {
    const CompactSlotLayout& l = slot.l;
    std::memcpy(slot.base(), blob.data(), static_cast<size_t>(l.off_s1));
    std::memcpy(slot.base() + l.off_w2, blob.data() + l.raw.off_w2, static_cast<size_t>(l.raw.w2_bytes));
    std::vector<uint32_t> order(l.scale_rows());
    std::iota(order.begin(), order.end(), 0u);
    std::shuffle(order.begin(), order.end(), std::mt19937(seed));
    std::atomic<uint32_t> pool{0u};
    std::atomic<bool>     fits{true};
    std::vector<std::thread> threads;
    for (uint32_t t = 0u; t < n_threads; ++t) {
        threads.emplace_back([&, t] {
            for (uint32_t i = t; i < l.scale_rows(); i += n_threads) {
                const uint32_t need = pack_slot_scale_row(l, blob.data(), order[i], slot.scales());
                if (need != 0u &&
                    !store_wide_slot_row(l, blob.data(), order[i], slot.scales(), pool.fetch_add(need))) {
                    fits = false;
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(slot.guard_ok());
    return fits;
}

void test_wide_row_pool_limit(const CompactSlotLayout& l) {
    SlotMem slot(l);
    const Blob flat = flat_blob(l);
    struct Case { uint32_t n1, n3, n2; bool fits; };
    const uint32_t s1 = l.pool_bytes / kScaleBlksW13, s2 = l.pool_bytes / kScaleBlksW2; // rows of one table that fit
    CHECK(s1 == (l.w2_split == 1u ? 344u : 713u) && s2 == (l.w2_split == 1u ? 1528u : 3171u));
    const uint32_t mix  = 244u;                                          // S1 and S3 rows beside as many S2 rows as fit
    const uint32_t mix2 = (l.pool_bytes - mix * kScaleBlksW13) / kScaleBlksW2;
    const Case cases[] = {
        {s1, 0u, 0u, true},       {s1 + 1u, 0u, 0u, false},
        {0u, s1, 0u, true},       {0u, s1 + 1u, 0u, false},
        {0u, 0u, s2, true},       {0u, 0u, s2 + 1u, false},
        {s1 / 2u, s1 - s1 / 2u, 0u, true}, {s1 / 2u, s1 - s1 / 2u, 4u, false},
        {200u, 44u, mix2, true},  {200u, 44u, mix2 + 1u, false}, {200u, 45u, mix2, false},
        {l.rows_w13, l.rows_w13, l.rows_w2, false},
    };
    uint32_t seed = 1u;
    for (const Case& c : cases) {
        const Blob b = blob_with_wide_rows(flat, c.n1, c.n3, c.n2);
        CHECK((wide_row_bytes(b) <= l.pool_bytes) == c.fits);
        CHECK(pack(b, slot) == c.fits);
        if (c.fits) CHECK(slot_matches_blob(slot.ref(), b));
        // Whether an expert fits, and what the kernels read, does not depend on the order of the reservations.
        for (uint32_t threads : {1u, 7u}) {
            std::memset(slot.base(), 0xA5, static_cast<size_t>(l.stride_bytes));
            CHECK(pack_like_gpu(b, slot, threads, seed++) == c.fits);
            if (c.fits) CHECK(slot_matches_blob(slot.ref(), b));
        }
        // A raw slot takes every expert.
        std::vector<uint8_t> raw(b.size());
        CHECK(write_resident_slot(raw.data(), b.data(), b.size(), host_copy) && raw == b);
    }
}

void test_boot_check(const CompactSlotLayout& l) {
    constexpr uint32_t kBlobs = 5u;
    char path[] = "/tmp/ds41_compact_slot_XXXXXX";
    const int fd = ::mkstemp(path);
    CHECK(fd >= 0);
    ::unlink(path);
    const Blob blob = make_blob(21u, l);
    for (uint32_t i = 0u; i < kBlobs; ++i) CHECK(expb_detail::write_exact(fd, blob.data(), blob.size()));

    Ds41ExpbIndex idx = make_flat_index(kBlobs, l);
    std::string why = "stale";
    uint32_t used = 1u;
    CHECK(wide_row_bytes(blob) > 0u);
    for (unsigned threads : {0u, 1u, 3u, 8u}) {
        CHECK(expb_scales_are_packable(fd, idx, threads, &why, &used));
        CHECK(why.empty() && used == wide_row_bytes(blob));
    }
    // Blob 3 fills the pool to the last byte, then needs one S2 row more.
    const Blob flat = flat_blob(l);
    auto write_scales = [&](const Blob& b) {
        const off_t at = static_cast<off_t>(3u * l.raw.slot_bytes);
        for (uint64_t off : {l.raw.off_s1, l.raw.off_s3, l.raw.off_s2}) { // three tables of one size
            CHECK(::pwrite(fd, b.data() + off, l.raw.s1_bytes, at + static_cast<off_t>(off)) ==
                  static_cast<ssize_t>(l.raw.s1_bytes));
        }
    };
    const uint32_t n1 = l.w2_split == 1u ? 228u : 594u, n3 = 26u, n2 = l.w2_split == 1u ? 400u : 416u;
    write_scales(blob_with_wide_rows(flat, n1, n3, n2));
    CHECK(expb_scales_are_packable(fd, idx, 4u, &why, &used) && used == l.pool_bytes);
    write_scales(blob_with_wide_rows(flat, n1, n3, n2 + 1u));
    CHECK(!expb_scales_are_packable(fd, idx, 4u, &why, &used) && used == l.pool_bytes + kScaleBlksW2);
    CHECK(why.find("layer 6 expert 43") != std::string::npos);
    write_scales(blob);
    CHECK(expb_scales_are_packable(fd, idx, 4u, &why));
    // Weights are not looked at; a short file, a closed file and a foreign geometry fail closed.
    idx.entries.back().byte_offset += l.raw.slot_bytes;
    CHECK(!expb_scales_are_packable(fd, idx, 2u, &why) && why.find("read failed") != std::string::npos);
    CHECK(!expb_scales_are_packable(-1, make_flat_index(1u, l)));
    Ds41ExpbIndex other = make_flat_index(1u, l);
    other.hdr.inter_rank = 768u;
    CHECK(!expb_scales_are_packable(fd, other, 1u, &why) && !why.empty());
    other = make_flat_index(1u, l.w2_split == 1u ? kLayoutW1 : kLayoutW2); // the stride of the other width
    other.hdr.inter_rank = static_cast<uint32_t>(l.raw.inter_per_rank);
    CHECK(!expb_scales_are_packable(fd, other, 1u, &why) && !why.empty());
    ::close(fd);
}

void test_preload_and_proxy(const CompactSlotLayout& l) {
    const Ds41ExpbIndex idx = make_full_index(l);
    const Ds41ExpbIndex compact_idx = make_full_index(l, true);
    SimPool::Options opt{};
    opt.layout = l;
    uint64_t digest[3] = {0ULL, 0ULL, 0ULL};
    for (const int form : {0, 1, 2}) { // raw file and slots, raw file and compact slots, compact file
        const bool compact = form != 0;
        opt.compact_file   = form == 2;
        SimPool pool(compact, opt);
        const uint64_t blob_bytes = pool.backing.slot_bytes;
        const uint64_t w13_bytes  = opt.compact_file ? l.off_w2 : l.raw.off_w2;
        // Every read stays inside one block of one expert.
        pool.file.on_read = [&](uint64_t off, uint32_t len) {
            if (off < kTmaAlignBytes) return; // pad read of the header page
            const uint64_t in = (off - kTmaAlignBytes) % blob_bytes;
            CHECK(in + len <= blob_bytes && off % kPageBytes == 0u && len % kPageBytes == 0u);
        };
        auto table = std::make_unique<Tp2SplitSlotTable>();
        Tp2ExpertCacheDir cache;
        std::string err;
        CHECK(sa::preload_mode_a_residency_from_expb(opt.compact_file ? compact_idx : idx, pool.caps(), 4096u, pool.engine,
                                                     pool.backing, *table, cache, digest[form], host_copy, &err));
        // From here on W1/W3 and W2 are blocks of their own.
        pool.file.on_read = [&](uint64_t off, uint32_t len) {
            if (off < kTmaAlignBytes) return;
            const uint64_t in = (off - kTmaAlignBytes) % blob_bytes;
            CHECK(in + len <= (in < w13_bytes ? w13_bytes : blob_bytes));
        };
        const uint32_t L = SimPool::kLayer;
        for (uint16_t e = 0u; e < SimPool::kCap; ++e) {
            const uint8_t* ref = table->load_hot_ptr_acquire(L, e);
            CHECK(ref != nullptr && slot_ref_is_compact(ref) == compact);
            CHECK(slot_matches_blob(ref, pool.file.of(L, e)));
        }
        CHECK(table->load_hot_ptr_acquire(L, SimPool::kCap) == nullptr);

        // Two cold experts of the same layer: staged raw, then promoted into the resident layout.
        Tp2DoorbellAbi db{};
        db.reset();
        Tp2NvmeProxyConfig cfg{};
        cfg.pin_cpu = -1;
        Tp2NvmeProxy proxy;
        CHECK(proxy.init(cfg, &cache, &pool.engine, &pool.arbiter, &db, nullptr, pool.backing, table.get()));
        CHECK(proxy.start());
        const uint16_t cold[2] = {200u, 301u};
        CHECK(proxy.submit_and_wait_layer(L, cold, 2u, 1u, DOORBELL_FLAG_ROLE_MAJOR_SPLIT));
        CHECK(db.out_num_promotions == 2u && db.out_cold_served == 2u);
        for (uint16_t e : cold) {
            const uint8_t* ref = table->load_hot_ptr_acquire(L, e);
            CHECK(ref != nullptr && slot_ref_is_compact(ref) == compact);
            CHECK(slot_matches_blob(ref, pool.file.of(L, e)));
        }
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint8_t* const src = db.out_promotions[i].src_staging_ptr;
            CHECK(slot_ref_is_compact(src) == opt.compact_file);
            CHECK(reinterpret_cast<uintptr_t>(slot_ref_address(src)) % kPageBytes == 0u);
            CHECK(slot_matches_blob(src, pool.file.of(L, cold[i])) || slot_matches_blob(src, pool.file.of(L, cold[1u - i])));
        }
        // Residents that were not evicted are untouched.
        uint32_t kept = 0u;
        for (uint16_t e = 0u; e < SimPool::kCap; ++e) {
            if (const uint8_t* ref = table->load_hot_ptr_acquire(L, e)) {
                CHECK(slot_matches_blob(ref, pool.file.of(L, e)));
                ++kept;
            }
        }
        CHECK(kept == SimPool::kCap - 2u);

        // DS41_TP2_PREFILL_SEED: a raw bank slot becomes a resident in the layout of the pool.
        PrefillRoutingHistogram hist;
        hist.record(L, 77u, 50u);
        hist.record(L, 78u, 40u);
        std::vector<PrefillAdmitEntry> seeds;
        CHECK(cache.layer(L).plan_post_prefill_admit(hist, 2u, seeds) && seeds.size() == 2u);
        CHECK(proxy.admit_prefill_expert(seeds[0], [&](uint8_t* dst) {
            const Blob& bank = pool.file.stored_of(L, 77u);
            return slot_ref_is_compact(dst) == compact && write_resident_slot(dst, bank.data(), bank.size(), host_copy);
        }));
        const uint8_t* const seeded = table->load_hot_ptr_acquire(L, 77u);
        CHECK(seeded != nullptr && slot_ref_is_compact(seeded) == compact);
        CHECK(slot_matches_blob(seeded, pool.file.of(L, 77u)));
        CHECK(seeds[0].victim_eid >= 0 &&
              table->load_hot_ptr_acquire(L, static_cast<uint16_t>(seeds[0].victim_eid)) == nullptr);
        // Scales that do not fit stop the proxy, and the expert is never published.
        const Blob bad = blob_with_wide_rows(make_blob(31u, l), l.pool_bytes / 320u + 10u, l.pool_bytes / 320u + 10u, 0u);
        CHECK(proxy.admit_prefill_expert(seeds[1], [&](uint8_t* dst) {
            return write_resident_slot(dst, bad.data(), bad.size(), host_copy);
        }) == !compact);
        CHECK((table->load_hot_ptr_acquire(L, 78u) == nullptr) == compact);
        CHECK((proxy.fault_code() == NvmeFaultCode::None) == !compact);
        proxy.stop();
    }
    // Ranks that disagree on the slot layout fail the startup agreement.
    CHECK(digest[0] != 0ULL && digest[1] != 0ULL && digest[0] != digest[1]);
    // So do ranks of which only one has a compact file.
    CHECK(digest[2] != 0ULL && digest[2] != digest[0] && digest[2] != digest[1]);

    // Mode B slots are NVMe targets: a compact Mode B pool over a raw file is refused.
    opt.compact_file = false;
    Tp2ExpertCacheConfig ccfg{};
    Tp2ExpertCacheDir cache;
    CHECK(cache.init(ccfg));
    SimPool pool(true, opt);
    pool.backing.mode = PoolBackingMode::DirectHostNumaVmm;
    Tp2DoorbellAbi db{};
    auto table = std::make_unique<Tp2SplitSlotTable>();
    Tp2NvmeProxy proxy;
    CHECK(!proxy.init(Tp2NvmeProxyConfig{}, &cache, &pool.engine, &pool.arbiter, &db, nullptr, pool.backing,
                      table.get()));
}

// The packer, the converter and `write_resident_slot` make the same bytes, and a compact blob is a compact slot.
void test_compact_blob(const CompactSlotLayout& l) {
    const Blob raw = make_blob(53u, l), blob = compact_blob(raw);
    CHECK(blob.size() == l.stride_bytes && slot_matches_blob(make_slot_ref(const_cast<uint8_t*>(blob.data()), true), raw));
    SlotMem slot(l);
    for (const bool tagged : {false, true}) { // the source may be a plain address or a slot reference
        std::memset(slot.base(), 0xA5, static_cast<size_t>(l.stride_bytes));
        const uint8_t* const src = tagged ? make_slot_ref(const_cast<uint8_t*>(blob.data()), true) : blob.data();
        CHECK(write_resident_slot(slot.ref(), src, blob.size(), host_copy) && slot.guard_ok());
        CHECK(std::memcmp(slot.base(), blob.data(), blob.size()) == 0);
    }
    // In two parts, each from its own block only.
    Blob first(blob.size(), 0x5Au), second(blob.size(), 0xA5u);
    std::memcpy(first.data(), blob.data(), static_cast<size_t>(l.off_w2));
    std::memcpy(second.data() + l.off_w2, blob.data() + l.off_w2, static_cast<size_t>(l.raw.w2_bytes));
    std::memset(slot.base(), 0xA5, static_cast<size_t>(l.stride_bytes));
    uint32_t used = 0u;
    CHECK(write_resident_slot_part(slot.ref(), first.data(), first.size(), SlotPart::kW13, used));
    CHECK(slot.base()[l.off_w2] == 0xA5u && slot.base()[l.stride_bytes - 1u] == 0xA5u);
    CHECK(write_resident_slot_part(slot.ref(), second.data(), second.size(), SlotPart::kW2, used) && used == 0u);
    CHECK(std::memcmp(slot.base(), blob.data(), blob.size()) == 0 && slot.guard_ok());
    // A compact blob never goes into a raw slot.
    CHECK(!write_resident_slot(slot.base(), blob.data(), blob.size(), host_copy));
}

std::string file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// A compact experts file: the converter, the packer and the C++ writer make the same file, and the engine takes it.
void test_experts_file(const CompactSlotLayout& l) {
    char dir_buf[] = "/tmp/ds41_compact_file_XXXXXX";
    CHECK(::mkdtemp(dir_buf) != nullptr);
    const std::string dir = dir_buf, src = dir + "/src", out = dir + "/out";
    const std::string name = "/rank0.experts.bin";
    CHECK(::mkdir(src.c_str(), 0755) == 0);
    std::ofstream(src + "/pack_manifest.json") << "{}";

    const uint32_t world = 2u / l.w2_split, inter = static_cast<uint32_t>(l.raw.inter_per_rank);
    constexpr uint32_t kLayers = 2u, kPer = 3u;
    const std::vector<std::vector<uint16_t>> order = {{2u, 0u, 1u}, {0u, 2u, 1u}};
    uint8_t ckpt[32];
    std::memset(ckpt, 0x3C, sizeof(ckpt));
    std::vector<Blob> raw;
    for (uint32_t i = 0u; i < kLayers * kPer; ++i) raw.push_back(make_blob(900u + i, l));
    std::string err;
    const auto write = [&](const std::string& path, bool compact) {
        return write_expb_file_atomic(
            path, 0u, world, kLayers, kPer, kExpbTp2HiddenSize, inter, ckpt, order,
            [&](uint32_t layer, uint32_t eid, uint8_t* dst, size_t bytes) {
                const Blob& b = raw[layer * kPer + eid];
                if (compact) {
                    const Blob c = compact_blob(b);
                    CHECK(bytes == c.size());
                    std::memcpy(dst, c.data(), bytes);
                } else {
                    std::memcpy(dst, b.data(), bytes);
                }
            },
            true, &err, compact);
    };
    CHECK(write(src + name, false) && write(dir + "/want.bin", true));
    const std::string before = file_bytes(src + name);
    const auto convert = [&] {
        return std::system(("python3 -B pack/compact_experts.py --jobs 2 " + src + " " + out + " > " + dir + "/log 2>&1").c_str());
    };
    if (convert() != 0) {
        std::fprintf(stderr, "%s\n", file_bytes(dir + "/log").c_str());
        CHECK(false);
    }
    const std::string want = file_bytes(dir + "/want.bin");
    CHECK(file_bytes(out + name) == want && file_bytes(src + name) == before);
    CHECK(file_bytes(out + "/pack_manifest.json") == "{}" && ::access((out + name + ".partial").c_str(), F_OK) != 0);
    CHECK(convert() != 0 && file_bytes(out + name) == want); // never writes over a file

    // The packer, whose tensors come in any order.
    {
        std::ofstream py(dir + "/pack.py");
        py << "import sys, random\nsys.path.insert(0, 'pack')\nimport pack_model_1214 as pm\n"
              "from compact_experts import ExpertsFile, _part\n"
              "src, out = sys.argv[1:]\ns = ExpertsFile(src)\ndata = open(src, 'rb').read()\n"
              "order = {l: [e[1] for e in s.entries if e[0] == l] for l in (0, 1)}\n"
              "w = pm.SplitExpertsBinWriter(out, s.rank, s.world_size, [0, 1], order, s.hidden, s.inter,\n"
              "                             s.checkpoint_sha, s.order_sha, True, compact=True)\n"
              "parts = [(e, p, k) for e in s.entries for p in ('w1', 'w2', 'w3') for k in ('weight', 'scale')]\n"
              "random.Random(5).shuffle(parts)\n"
              "for e, p, k in parts:\n"
              "    n = p if k == 'weight' else 's' + p[1]\n"
              "    w.write_part(e[0], e[1], p, k, _part(data[e[4]:e[4] + s.payload], s.layout, n))\n"
              "w.finalize()\npm.verify_experts_bin(out)\npm.verify_experts_bin(src)\n";
    }
    CHECK(std::system(("python3 -B " + dir + "/pack.py " + src + name + " " + dir + "/packed.bin").c_str()) == 0);
    CHECK(file_bytes(dir + "/packed.bin") == want);

    // The engine side: header, table, boot hashes, blobs.
    ExpbValidateOptions vopts{};
    vopts.expected_world_size = world;
    vopts.use_o_direct        = false;
    Ds41ExpbIndex idx;
    CHECK(load_expb_index(out + name, idx, vopts, &err));
    CHECK(idx.hdr.flags == (kExpbFlagRoleMajor | kExpbFlagSorted | kExpbFlagCompact) && idx.hdr.blob_stride_bytes == l.stride_bytes);
    CHECK(verify_expb_boot_sha256(out + name, idx, nullptr, &err, false));
    for (const Ds41ExpbEntry& e : idx.entries) {
        Blob slot(want.begin() + static_cast<std::ptrdiff_t>(e.byte_offset),
                  want.begin() + static_cast<std::ptrdiff_t>(e.byte_offset + l.stride_bytes));
        CHECK(slot_matches_blob(make_slot_ref(slot.data(), true), raw[e.layer_id * kPer + e.expert_id]));
    }
    // The flag, the stride and the offsets must agree. An engine without the flag refuses the file as a whole.
    const auto header_ok = [&](const std::function<void(Ds41ExpbHeader&)>& change) {
        Ds41ExpbHeader h = idx.hdr;
        change(h);
        return validate_expb_header(h, h.total_file_bytes, vopts, nullptr, nullptr, &err);
    };
    CHECK(header_ok([](Ds41ExpbHeader&) {}));
    CHECK(!header_ok([](Ds41ExpbHeader& h) { h.flags &= ~kExpbFlagCompact; }));
    CHECK(!header_ok([](Ds41ExpbHeader& h) { h.flags |= 1u << 3; }));
    CHECK(!header_ok([](Ds41ExpbHeader& h) { h.payload_bytes -= 4096u; }));
    CHECK(!header_ok([&](Ds41ExpbHeader& h) { h.blob_stride_bytes = l.raw.slot_bytes; }));
    CHECK(!header_ok([](Ds41ExpbHeader& h) { h.off_w2_weight += 4096u; }));

    // A damaged source gives no file. First a table whose first entry points to the second expert, with its digest.
    CHECK(::unlink((out + name).c_str()) == 0);
    {
        constexpr size_t kAt = kExpbHeaderBytes + offsetof(Ds41ExpbEntry, byte_offset);
        constexpr size_t kLen = sizeof(Ds41ExpbEntry) - offsetof(Ds41ExpbEntry, byte_offset);
        const auto put = [&](const std::string& bytes) {
            std::fstream f(src + name, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(static_cast<std::streamoff>(kAt));
            f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        };
        put(before.substr(kAt + sizeof(Ds41ExpbEntry), kLen));
        CHECK(convert() != 0 && ::access((out + name).c_str(), F_OK) != 0);
        CHECK(file_bytes(dir + "/log").find("offset/size mismatch") != std::string::npos);
        put(before.substr(kAt, kLen));
    }
    {
        std::fstream f(src + name, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(static_cast<std::streamoff>(kExpbMdtsBytes + l.raw.off_s2 + 11u));
        f.put('\x7E');
    }
    CHECK(convert() != 0 && ::access((out + name).c_str(), F_OK) != 0);
    CHECK(file_bytes(dir + "/log").find("the source is damaged") != std::string::npos);
    for (const char* f : {"/src/rank0.experts.bin", "/src/pack_manifest.json", "/out/rank0.experts.bin.partial",
                          "/out/pack_manifest.json", "/want.bin", "/packed.bin", "/pack.py", "/log", "/src", "/out", ""}) {
        CHECK(::remove((dir + f).c_str()) == 0);
    }
}

void test_promotion_mirror(const CompactSlotLayout& l) {
    const Blob good = make_blob(31u, l);
    const Blob bad  = blob_with_wide_rows(good, l.pool_bytes / 320u + 10u, l.pool_bytes / 320u + 10u, 0u);
    CHECK(wide_row_bytes(good) > 0u && wide_row_bytes(bad) > l.pool_bytes);
    std::vector<uint8_t> mem(2u * static_cast<size_t>(l.stride_bytes));
    uint8_t* const ref0 = make_slot_ref(mem.data(), true);
    uint8_t* const ref1 = make_slot_ref(mem.data() + l.stride_bytes, true);

    for (const bool with_bad : {false, true}) {
        Tp2DoorbellAbi db{};
        db.reset();
        std::array<const uint8_t*, kNumExperts> hot{}, cold{};
        const Blob& second = with_bad ? bad : good;
        cold[4] = good.data();
        cold[8] = second.data();
        const std::array<int32_t, 2> cold_eids = {4, 8};
        db.out_promo_seq      = 3ULL;
        db.out_num_promotions = 2u;
        db.out_promotions[0]  = Tp2PromotionRecord{2u, 4u, 0, 0, -1, good.data(), ref0};
        db.out_promotions[1]  = Tp2PromotionRecord{2u, 8u, 1, 1, -1, second.data(), ref1};
        const auto res = sp::tp2_promote_and_discard_host(
            &db, 3ULL, 1u, sp::kTp2FaultNone, hot.data(), nullptr, cold.data(), nullptr, cold_eids.data(), 2, 2u,
            good.size(), 0u, 0u, 0u, 0u, false);
        CHECK(cold[4] == nullptr && cold[8] == nullptr);
        if (!with_bad) {
            CHECK(res.promotions_copied == 2u && res.hot_ptrs_published == 2u && res.promo_seq_advanced);
            CHECK(hot[4] == ref0 && hot[8] == ref1);
            CHECK(slot_matches_blob(ref0, good) && slot_matches_blob(ref1, good));
        } else {
            // Scales that do not fit latch the fault: nothing is published, the staging ring is not released.
            CHECK(db.load_fault_acquire() == sp::kTp2FaultInvalid);
            CHECK(res.hot_ptrs_published == 0u && !res.promo_seq_advanced);
            CHECK(hot[4] == nullptr && hot[8] == nullptr);
        }
    }
}

// DS41_TP2_EARLY_PROMOTE: a slot written in two halves holds what one write gives, and each half reads only the block
// of the staging slot that the drive has delivered by then.
void test_slot_parts(const CompactSlotLayout& l) {
    const Blob blob = make_blob(47u, l);
    CHECK(wide_row_bytes(blob) > 0u);
    const size_t off_w2 = static_cast<size_t>(l.raw.off_w2);
    for (const bool compact : {false, true}) {
        const size_t bytes = static_cast<size_t>(compact ? l.stride_bytes : l.raw.slot_bytes);
        std::vector<uint8_t> whole(bytes, 0xEEu), halves(bytes, 0xEEu);
        uint32_t used = 0u;
        CHECK(write_resident_slot_part(make_slot_ref(whole.data(), compact), blob.data(), blob.size(), SlotPart::kAll, used));
        CHECK(slot_matches_blob(make_slot_ref(whole.data(), compact), blob));

        uint8_t* const ref = make_slot_ref(halves.data(), compact);
        Blob first(blob.size(), 0x5Au), second(blob.size(), 0xA5u);
        std::copy(blob.begin(), blob.begin() + static_cast<std::ptrdiff_t>(off_w2), first.begin());
        std::copy(blob.begin() + static_cast<std::ptrdiff_t>(off_w2), blob.end(), second.begin() + static_cast<std::ptrdiff_t>(off_w2));
        uint32_t used2 = 0u;
        CHECK(write_resident_slot_part(ref, first.data(), first.size(), SlotPart::kW13, used2));
        CHECK(halves != whole);
        // The first half leaves the W2 weights of the slot alone.
        const size_t w2_at = static_cast<size_t>(compact ? l.off_w2 : l.raw.off_w2);
        CHECK(std::all_of(halves.begin() + static_cast<std::ptrdiff_t>(w2_at),
                          halves.begin() + static_cast<std::ptrdiff_t>(w2_at + l.raw.w2_bytes),
                          [](uint8_t b) { return b == 0xEEu; }));
        CHECK(write_resident_slot_part(ref, second.data(), second.size(), SlotPart::kW2, used2));
        CHECK(halves == whole && used2 == used);

        // The same through the promotion: early half, then the promotion that publishes.
        for (const bool announced : {true, false}) {
            std::fill(halves.begin(), halves.end(), uint8_t{0xEEu});
            Tp2DoorbellAbi db{};
            db.reset();
            std::array<const uint8_t*, kNumExperts> hot{}, cold{};
            Blob staging = first;
            cold[4] = staging.data();
            const std::array<int32_t, 1> cold_eids = {4};
            db.out_num_promotions = 1u;
            db.out_promotions[0]  = Tp2PromotionRecord{2u, 4u, 0, 0, -1, staging.data(), ref};
            if (announced) db.early_promo_seq = 9ULL;
            std::vector<uint32_t> pool_used;
            CHECK(sp::tp2_promote_w13_early_host(db, 9ULL, 0u, sp::kTp2FaultNone, 2u, blob.size(), pool_used) == 0u);
            CHECK(sp::tp2_promote_w13_early_host(db, 9ULL, 1u, sp::kTp2FaultNone, 2u, blob.size(), pool_used) ==
                  (announced ? 1u : 0u));
            CHECK(db.promo_done_seq == 0ULL && staging == first);
            // Announced: W1/W3 are there and the W2 weights are not. Otherwise the slot is untouched.
            const auto untouched = [&](size_t from, size_t to) {
                return std::all_of(halves.begin() + static_cast<std::ptrdiff_t>(from), halves.begin() + static_cast<std::ptrdiff_t>(to),
                                   [](uint8_t b) { return b == 0xEEu; });
            };
            CHECK(untouched(w2_at, w2_at + static_cast<size_t>(l.raw.w2_bytes)));
            CHECK(announced ? std::equal(halves.begin(), halves.begin() + static_cast<std::ptrdiff_t>(l.off_s1), blob.begin())
                            : untouched(0u, bytes));
            staging          = announced ? second : blob;
            db.out_promo_seq = 9ULL;
            const auto res = sp::tp2_promote_and_discard_host(
                &db, 9ULL, 1u, sp::kTp2FaultNone, hot.data(), nullptr, cold.data(), nullptr, cold_eids.data(), 1, 2u,
                blob.size(), 0u, 0u, 0u, 0u, false, &pool_used);
            CHECK(res.promotions_copied == 1u && res.promo_seq_advanced && hot[4] == ref && slot_matches_blob(ref, blob));
        }
    }
    // The switch needs the two-phase read and slots that the GPU fills.
    const uint32_t rm = kTp2DoorbellFlagRoleMajorSplit;
    const uint32_t early = rm | kTp2DoorbellFlagEarlyPromote;
    CHECK(sp::decode_doorbell_flags(true, true, 1, nullptr) == early && sp::decode_doorbell_flags(true, true, 1, "") == early);
    CHECK(sp::decode_doorbell_flags(true, true, 2, nullptr) == rm && sp::decode_doorbell_flags(true, true, 2, "") == rm);
    for (const int world : {1, 2}) {
        CHECK(sp::decode_doorbell_flags(true, true, world, "0") == rm && sp::decode_doorbell_flags(true, true, world, "1") == early);
        CHECK(sp::decode_doorbell_flags(true, false, world, "1") == rm && sp::decode_doorbell_flags(false, true, world, "1") == 0u);
    }
}

void test_avg_cap_gain() {
    auto residents = [](const char* env, uint64_t slot) {
        return sa::residents_for_avg_cap(sa::resolve_tp2_avg_cap(env), slot);
    };
    const uint64_t kCompactW1 = kLayoutW1.stride_bytes, kCompactSlotStrideBytes = kLayoutW2.stride_bytes;
    // One rank: 130 raw slots per layer are the memory of 135 compact ones, and 134 that of 139.
    CHECK(sa::residents_for_avg_cap(130u, kLayoutW1.raw.slot_bytes) == 130u);
    CHECK(sa::residents_for_avg_cap(130u, kCompactW1) == 135u && sa::residents_for_avg_cap(134u, kCompactW1) == 139u);
    CHECK(residents(nullptr, kExpertSlotBytes) == 267u && residents(nullptr, kCompactSlotStrideBytes) == 278u);
    CHECK(residents("252", kExpertSlotBytes) == 252u && residents("252", kCompactSlotStrideBytes) == 262u);
    CHECK(residents("384", kCompactSlotStrideBytes) == kNumExperts && residents("1", kCompactSlotStrideBytes) == 1u);
    // Whatever the setting, compact slots never take more memory than it allowed before.
    for (uint32_t cap = 1u; cap <= kNumExperts; ++cap) {
        const uint32_t n = sa::residents_for_avg_cap(cap, kCompactSlotStrideBytes);
        CHECK(n >= cap && n * kCompactSlotStrideBytes <= cap * kExpertSlotBytes);
        const uint32_t n1 = sa::residents_for_avg_cap(cap, kCompactW1);
        CHECK(n1 >= cap && n1 * kCompactW1 <= cap * kLayoutW1.raw.slot_bytes);
    }
    // Over budget: the setting named in the error fits, and two more would not.
    for (uint64_t slot : {kExpertSlotBytes, kCompactSlotStrideBytes}) {
        const uint64_t avail = 90ULL << 10, floor = 4096ULL;
        uint32_t rec = 0u;
        std::string err;
        CHECK(!sa::check_tp2_mem_budget(avail, floor, 40ULL * 264u * slot, 0ULL, slot, 264u, &rec, &err));
        const uint32_t setting = static_cast<uint32_t>(std::atoi(err.c_str() + err.find("AVG_CAP=") + 8));
        auto fits = [&](uint32_t s) {
            const uint32_t n = sa::residents_for_avg_cap(s, slot);
            return sa::check_tp2_mem_budget(avail, floor, 40ULL * n * slot, 0ULL, slot, n);
        };
        CHECK(setting > 200u && fits(setting) && !fits(setting + 2u));
    }

    // `auto` over the RAM range a node boots with: +10..13 experts per layer, always inside the budget.
    const uint64_t aux = 80ULL * kExpertSlotBytes;
    for (uint64_t avail = 96000ULL; avail <= 112000ULL; avail += 1000ULL) {
        const uint32_t raw = sa::compute_auto_tp2_avg_cap(avail, 3072ULL, aux, 0ULL, kExpertSlotBytes);
        const uint32_t cmp = sa::compute_auto_tp2_avg_cap(avail, 3072ULL, aux, 0ULL, kCompactSlotStrideBytes);
        CHECK(cmp >= raw + 10u && cmp <= raw + 13u);
        CHECK(sa::check_tp2_mem_budget(avail, 3072ULL, uint64_t(cmp) * kNumLayers * kCompactSlotStrideBytes, aux,
                                       kCompactSlotStrideBytes, cmp));
    }
}

} // namespace

int main() {
    test_scale_rows();
    for (const CompactSlotLayout& l : {kLayoutW2, kLayoutW1}) {
        test_layout_and_refs(l);
        test_whole_slots(l);
        test_wide_rows(l);
        test_wide_row_pool_limit(l);
        test_boot_check(l);
        test_compact_blob(l);
        test_experts_file(l);
        test_slot_parts(l);
        test_promotion_mirror(l);
        test_preload_and_proxy(l);
    }
    test_avg_cap_gain();
    std::printf("[ALL PASS] test_tp2_compact_slot_host (%d checks passed, 0 failures)\n", g_checks);
    return 0;
}
