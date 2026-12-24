// ============================================================================
// tests/test_tp2_compact_slot_host.cpp: compact resident expert slots
//   (`include/ds41_tp2_compact_slot.hpp`, DS41_TP2_SCALE_HYB)
//   1. Layout offsets, alignment and slot reference tags
//   2. Scale rows: exact pack/unpack against the raw reader, detection of wide rows
//   3. Whole slots: every weight byte and every scale equal the 9.000 MiB blob
//   4. Wide rows: spans 4..255 at every block of S1, S3 and S2, all scale values, any packing order, a full pool
//   5. Boot check over an experts file, and boot preload into compact slots
//   6. Promotion: host mirror of the GPU kernel, and the NVMe proxy end to end, with prefill seeds
//   7. avg_cap gained at equal RAM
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
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace tp2_sim;

void test_layout_and_refs() {
    CHECK(kCompactSlotStrideBytes == 9048064ULL); // 8.629 MiB
    CHECK(kExpertSlotBytes - kCompactSlotStrideBytes == 380ULL * 1024ULL);
    CHECK(kCompactSlotStrideBytes % kPageBytes == 0ULL);
    CHECK(kCompactOffS1 + kCompactScaleBytes == kCompactSlotStrideBytes);
    // The parts do not overlap and all fit.
    CHECK(kCompactOffS1 + uint64_t(kScaleRowsW13) * kPackedRowBytesW13 <= kCompactOffS3);
    CHECK(kCompactOffS3 + uint64_t(kScaleRowsW13) * kPackedRowBytesW13 <= kCompactOffS2);
    CHECK(kCompactOffS2 + uint64_t(kScaleRowsW2) * kPackedRowBytesW2 <= kCompactOffWide);
    CHECK(kCompactOffWide + kWideRowPoolBytes == kCompactSlotStrideBytes);
    CHECK(kWideRowPoolBytes == 344u * kScaleBlksW13 && kWideRowPoolBytes / kScaleBlksW2 == 1528u);

    // Three real slots, so that every address formed below lies inside the buffer. Nothing is read.
    const std::unique_ptr<uint8_t, void (*)(void*)> own(
        static_cast<uint8_t*>(std::aligned_alloc(128u, 3u * kExpertSlotBytes)), std::free);
    uint8_t* const mem = own.get();
    CHECK(mem != nullptr);
    uint8_t* const raw_ref = make_slot_ref(mem, false);
    uint8_t* const cmp_ref = make_slot_ref(mem, true);
    CHECK(raw_ref == mem && !slot_ref_is_compact(raw_ref) && slot_ref_address(raw_ref) == mem);
    CHECK(slot_ref_is_compact(cmp_ref) && slot_ref_address(cmp_ref) == mem);
    CHECK(!slot_ref_is_compact(nullptr));

    // Raw views reproduce the file offsets; the stash override moves W2/S2 of raw slots only.
    const Tp2SlotView r = view_expert_slot(raw_ref);
    CHECK(r.w1 == mem + kOffW1Weight && r.w3 == mem + kOffW3Weight && r.w2 == mem + kOffW2Weight);
    CHECK(r.s1 == mem + kOffW1Scale && r.s3 == mem + kOffW3Scale && r.s2 == mem + kOffW2Scale && !r.compact);
    const Tp2SlotViewW2 st = view_expert_slot_w2(raw_ref, 0u, 4096u);
    CHECK(st.w2 == mem && st.s2 == mem + 4096 && !st.compact);
    const Tp2SlotViewW2 cw = view_expert_slot_w2(cmp_ref, 0u, 4096u);
    CHECK(cw.w2 == mem + kCompactOffW2 && cw.s2 == mem + kCompactOffS2 && cw.compact);
    // W=1 slots have their own raw offsets and no compact layout.
    const auto g1 = ds41::tp::NvmeOffloadSpec::for_world(1).blob_offsets();
    const Tp2SlotView r1 = view_expert_slot(raw_ref, g1);
    CHECK(r1.w1 == mem && r1.w3 == mem + g1.off_w3 && r1.w2 == mem + g1.off_w2 && !r1.compact);
    CHECK(r1.s1 == mem + g1.off_s1 && r1.s3 == mem + g1.off_s3 && r1.s2 == mem + g1.off_s2);
    CHECK(has_compact_slots(1152) && !has_compact_slots(2304) && !has_compact_slots(768) && !has_compact_slots(576));
    const Tp2SlotView c = view_expert_slot(cmp_ref);
    CHECK(c.compact && c.w1 == mem && c.w3 == mem + kCompactOffW3 && c.w2 == mem + kCompactOffW2);
    CHECK(c.s1 == mem + kCompactOffS1 && c.s3 == mem + kCompactOffS3 && c.s2 == mem + kCompactOffS2);
    // A scale table carries the same tag. Raw rows are opened without a read.
    const ScaleRowRef raw_row = open_slot_scale_row(r.s2, 7u, kScaleBlksW2);
    CHECK(raw_row.row == r.s2 + 7u * 36u && raw_row.mode == kScaleRowRaw && raw_row.base == 0u);

    // Pool backing: compact stride and tag for residents only.
    Tp2PoolBacking pb{};
    pb.resident_layer_bases[3] = mem;
    pb.demand_staging_base     = mem;
    pb.demand_staging_slots    = 4u;
    CHECK(pb.resident_slot_stride() == kExpertSlotBytes);
    CHECK(pb.resident_slot_ptr(3u, 2u) == mem + 2u * kExpertSlotBytes);
    pb.resident_compact = true;
    CHECK(pb.resident_slot_stride() == kCompactSlotStrideBytes);
    CHECK(slot_ref_address(pb.resident_slot_ptr(3u, 2u)) == mem + 2u * kCompactSlotStrideBytes);
    CHECK(slot_ref_is_compact(pb.resident_slot_ptr(3u, 2u)));
    CHECK(pb.resident_slot_ptr(4u, 0u) == nullptr); // no slab: null, not a tagged null
    CHECK(pb.demand_staging_ptr(2u) == mem + 2u * kExpertSlotBytes);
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
                CHECK(wide_scale_row(row.data(), row.data(), row[0]) == nullptr); // never taken for a wide row
                for (uint32_t kb = 0u; kb < blocks; kb += 4u) {
                    CHECK(read_packed_scales4(row.data(), 0u, blocks, kb) == load_scale_u32(raw.data() + kb));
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

void test_whole_slots() {
    const Blob blob = make_blob(11u);
    std::vector<uint8_t> mem(static_cast<size_t>(kExpertSlotBytes) + 128u, uint8_t{0xCD});
    uint8_t* const base = mem.data() + (128u - reinterpret_cast<uintptr_t>(mem.data()) % 128u) % 128u;

    CHECK(write_resident_slot(make_slot_ref(base, true), blob.data(), blob.size(), host_copy));
    CHECK(slot_matches_blob(make_slot_ref(base, true), blob));
    CHECK(base[kCompactSlotStrideBytes] == 0xCDu); // stays inside its stride
    // A tagged table opens the same rows as the plain one.
    for (uint32_t row : {0u, 1u, 640u, kScaleRowsW2 - 1u}) {
        const ScaleRowRef a = open_slot_scale_row(base + kCompactOffS2 + 1, row, kScaleBlksW2);
        const ScaleRowRef b = open_packed_scale_row(base + kCompactOffS2, row, kScaleBlksW2);
        CHECK(a.row == b.row && a.mode == b.mode && a.base == b.base);
    }
    // The comparison notices one wrong scale and one wrong weight.
    base[kCompactOffS2 + 5u * kPackedRowBytesW2 + 3u] ^= 0x10u;
    CHECK(!slot_matches_blob(make_slot_ref(base, true), blob));
    base[kCompactOffS2 + 5u * kPackedRowBytesW2 + 3u] ^= 0x10u;
    base[kCompactOffW2 + 77u] ^= 1u;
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
    CHECK(ds41::tp2_wave_lm::build_wave_effective_ptrs(wave, kExpbTp2Geometry, hot.data(), cold.data(), *eff));
    CHECK(eff->slot_bases[5] == hot_ref && eff->slot_bases[9] == blob.data());
    CHECK(eff->w2_ptrs[5] == base + kCompactOffW2 && eff->s2_ptrs[5] == base + kCompactOffS2);
    CHECK(eff->w2_ptrs[9] == blob.data() + kOffW2Weight && eff->s2_ptrs[9] == blob.data() + kOffW2Scale);
}

// A 128 B aligned slot with guard bytes behind it.
struct SlotMem {
    std::vector<uint8_t> mem = std::vector<uint8_t>(static_cast<size_t>(kCompactSlotStrideBytes) + 256u, uint8_t{0xCD});
    uint8_t* base() { return mem.data() + (128u - reinterpret_cast<uintptr_t>(mem.data()) % 128u) % 128u; }
    uint8_t* ref() { return make_slot_ref(base(), true); }
    uint8_t* scales() { return base() + kCompactOffS1; }
    bool guard_ok() {
        const uint8_t* p = base() + kCompactSlotStrideBytes;
        return std::all_of(p, p + 128, [](uint8_t v) { return v == 0xCDu; });
    }
};

bool pack(const Blob& blob, SlotMem& slot) {
    const bool ok = write_resident_slot(slot.ref(), blob.data(), blob.size(), host_copy);
    CHECK(slot.guard_ok());
    return ok;
}

// The weights are never the subject here, so all blobs share zero weights and the scale 100.
Blob flat_blob() {
    Blob b(static_cast<size_t>(kExpertSlotBytes), uint8_t{0});
    for (uint32_t row = 0u; row < kSlotScaleRows; ++row) {
        std::memset(b.data() + scale_row_off(row), 100, scale_row_len(row));
    }
    return b;
}

void test_wide_rows() {
    constexpr uint32_t kS1 = 0u, kS3 = kScaleRowsW13, kS2 = 2u * kScaleRowsW13;
    std::mt19937 rng(77u);
    SlotMem slot;
    const Blob flat = flat_blob();
    CHECK(wide_row_bytes(flat) == 0u && pack(flat, slot) && slot_matches_blob(slot.ref(), flat));

    // The spans of the real weights (4..6), the first ones beyond, and the widest: the outlier sits once at every
    // block of an S2 row, so in both chunks 0..17 and 18..35, and in a different block of each S1 and S3 row.
    for (uint32_t span : {4u, 5u, 6u, 7u, 15u, 16u, 254u, 255u}) {
        for (uint32_t part = 0u; part < 2u; ++part) { // S1 and S3 blocks 0..79, then 80..159
            Blob b = flat;
            for (uint32_t k = 0u; k < kScaleBlksW2; ++k) {
                const uint32_t row = kS2 + (k * 1021u + span) % kScaleRowsW2;
                set_row_span(b, row, span, (k + 18u) % kScaleBlksW2, k, rng); // extremes in different chunks
                set_row_span(b, kS2 + (k * 1021u + span + 7u) % kScaleRowsW2, span, k / 18u * 18u + (k + 1u) % 18u, k,
                             rng); // both extremes in one chunk
            }
            for (uint32_t k = 0u; k < 80u; ++k) {
                const uint32_t at = part * 80u + k;
                set_row_span(b, kS1 + (k * 29u + span) % kScaleRowsW13, span, (at + 1u) % kScaleBlksW13, at, rng);
                set_row_span(b, kS3 + (k * 31u + span) % kScaleRowsW13, span, at, (at + 81u) % kScaleBlksW13, rng);
            }
            CHECK(wide_row_bytes(b) == 2u * kScaleBlksW2 * kScaleBlksW2 + 160u * kScaleBlksW13);
            CHECK(pack(b, slot) && slot_matches_blob(slot.ref(), b));
        }
    }

    // First and last row of each table, with one outlier in an otherwise flat row, up and down.
    for (uint32_t row : {kS1, kS3 - 1u, kS3, kS2 - 1u, kS2, kSlotScaleRows - 1u}) {
        for (int delta : {-100, -4, 4, 155}) {
            for (uint32_t at : {0u, 17u, 18u, 35u}) {
                Blob b = flat;
                b[scale_row_off(row) + at] = static_cast<uint8_t>(100 + delta);
                CHECK(wide_row_bytes(b) == scale_row_len(row));
                CHECK(pack(b, slot) && slot_matches_blob(slot.ref(), b));
                CHECK(slot.scales()[locate_slot_scale_row(row).packed] == 0xFFu);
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
                uint8_t* p = b.data() + scale_row_off(row);
                const uint32_t n = scale_row_len(row);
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
            const uint8_t* p = slot.scales() + locate_slot_scale_row(row).packed;
            CHECK(wide_scale_row(p, p, p[0]) == nullptr);
        }
    }

    // The comparison notices a wrong pool byte and a wrong pool offset, in each table.
    const Blob mixed = make_blob(78u);
    CHECK(wide_row_bytes(mixed) > 0u && pack(mixed, slot) && slot_matches_blob(slot.ref(), mixed));
    slot.base()[kCompactOffWide + 1u] ^= 1u;
    CHECK(!slot_matches_blob(slot.ref(), mixed));
    slot.base()[kCompactOffWide + 1u] ^= 1u;
    for (uint32_t row : {kS1 + 3u, kS3 + 5u, kS2 + 9u}) {
        Blob b = mixed;
        set_row_span(b, row, 5u, 1u, 2u, rng);
        CHECK(pack(b, slot) && slot_matches_blob(slot.ref(), b));
        slot.scales()[locate_slot_scale_row(row).packed + 2u] ^= 1u;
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
    for (uint32_t i = 0u; i < n3; ++i) set_row_span(b, kScaleRowsW13 + i, 5u, 0u, 1u, rng);
    for (uint32_t i = 0u; i < n2; ++i) set_row_span(b, 2u * kScaleRowsW13 + i, 5u, 0u, 1u, rng);
    return b;
}

// The GPU promotion kernel: threads take rows in stripes and reserve pool room from one counter as they arrive.
bool pack_like_gpu(const Blob& blob, SlotMem& slot, uint32_t n_threads, uint32_t seed) {
    std::memcpy(slot.base(), blob.data(), static_cast<size_t>(kCompactOffW2));
    std::memcpy(slot.base() + kCompactOffW2, blob.data() + kOffW2Weight, kExpertW2Bytes);
    std::vector<uint32_t> order(kSlotScaleRows);
    std::iota(order.begin(), order.end(), 0u);
    std::shuffle(order.begin(), order.end(), std::mt19937(seed));
    std::atomic<uint32_t> pool{0u};
    std::atomic<bool>     fits{true};
    std::vector<std::thread> threads;
    for (uint32_t t = 0u; t < n_threads; ++t) {
        threads.emplace_back([&, t] {
            for (uint32_t i = t; i < kSlotScaleRows; i += n_threads) {
                const uint32_t need = pack_slot_scale_row(blob.data(), order[i], slot.scales());
                if (need != 0u &&
                    !store_wide_slot_row(blob.data(), order[i], slot.scales(), pool.fetch_add(need))) {
                    fits = false;
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(slot.guard_ok());
    return fits;
}

void test_wide_row_pool_limit() {
    SlotMem slot;
    const Blob flat = flat_blob();
    struct Case { uint32_t n1, n3, n2; bool fits; };
    const Case cases[] = {
        {344u, 0u, 0u, true},     {345u, 0u, 0u, false},  // S1 alone: 344 x 160 B is the whole pool
        {0u, 344u, 0u, true},     {0u, 345u, 0u, false},
        {0u, 0u, 1528u, true},    {0u, 0u, 1529u, false}, // S2 alone: 1528 x 36 B fits; 1529 overflows
        {172u, 172u, 0u, true},   {172u, 172u, 1u, false},
        {200u, 44u, 444u, true},  {200u, 44u, 445u, false}, {200u, 45u, 444u, false}, // 16 B left: nothing fits
        {kScaleRowsW13, kScaleRowsW13, kScaleRowsW2, false},
    };
    uint32_t seed = 1u;
    for (const Case& c : cases) {
        const Blob b = blob_with_wide_rows(flat, c.n1, c.n3, c.n2);
        CHECK((wide_row_bytes(b) <= kWideRowPoolBytes) == c.fits);
        CHECK(pack(b, slot) == c.fits);
        if (c.fits) CHECK(slot_matches_blob(slot.ref(), b));
        // Whether an expert fits, and what the kernels read, does not depend on the order of the reservations.
        for (uint32_t threads : {1u, 7u}) {
            std::memset(slot.base(), 0xA5, static_cast<size_t>(kCompactSlotStrideBytes));
            CHECK(pack_like_gpu(b, slot, threads, seed++) == c.fits);
            if (c.fits) CHECK(slot_matches_blob(slot.ref(), b));
        }
        // A raw slot takes every expert.
        std::vector<uint8_t> raw(static_cast<size_t>(kExpertSlotBytes));
        CHECK(write_resident_slot(raw.data(), b.data(), b.size(), host_copy) && raw == b);
    }
}

// An index over `n` consecutive blobs, enough for the boot check (which walks `entries`).
void test_boot_check() {
    constexpr uint32_t kBlobs = 5u;
    char path[] = "/tmp/ds41_compact_slot_XXXXXX";
    const int fd = ::mkstemp(path);
    CHECK(fd >= 0);
    ::unlink(path);
    const Blob blob = make_blob(21u);
    for (uint32_t i = 0u; i < kBlobs; ++i) CHECK(expb_detail::write_exact(fd, blob.data(), blob.size()));

    Ds41ExpbIndex idx = make_flat_index(kBlobs);
    std::string why = "stale";
    uint32_t used = 1u;
    CHECK(wide_row_bytes(blob) > 0u);
    for (unsigned threads : {0u, 1u, 3u, 8u}) {
        CHECK(expb_scales_are_packable(fd, idx, threads, &why, &used));
        CHECK(why.empty() && used == wide_row_bytes(blob));
    }
    // Blob 3 fills the pool to the last byte, then needs one S2 row more.
    const Blob flat = flat_blob();
    auto write_scales = [&](const Blob& b) {
        const off_t at = static_cast<off_t>(3u * kExpbTp2BlobStrideBytes);
        for (uint64_t off : {kOffW1Scale, kOffW3Scale, kOffW2Scale}) {
            CHECK(::pwrite(fd, b.data() + off, kExpertS1Bytes, at + static_cast<off_t>(off)) ==
                  static_cast<ssize_t>(kExpertS1Bytes));
        }
    };
    write_scales(blob_with_wide_rows(flat, 228u, 26u, 400u));
    CHECK(expb_scales_are_packable(fd, idx, 4u, &why, &used) && used == kWideRowPoolBytes);
    write_scales(blob_with_wide_rows(flat, 228u, 26u, 401u));
    CHECK(!expb_scales_are_packable(fd, idx, 4u, &why, &used) && used == kWideRowPoolBytes + kScaleBlksW2);
    CHECK(why.find("layer 6 expert 43") != std::string::npos);
    write_scales(blob);
    CHECK(expb_scales_are_packable(fd, idx, 4u, &why));
    // Weights are not looked at; a short file, a closed file and a foreign geometry fail closed.
    idx.entries.back().byte_offset += kExpbTp2BlobStrideBytes;
    CHECK(!expb_scales_are_packable(fd, idx, 2u, &why) && why.find("read failed") != std::string::npos);
    CHECK(!expb_scales_are_packable(-1, make_flat_index(1u)));
    Ds41ExpbIndex other = make_flat_index(1u);
    other.hdr.inter_rank = 768u;
    CHECK(!expb_scales_are_packable(fd, other, 1u, &why) && !why.empty());
    ::close(fd);
}

void test_preload_and_proxy() {
    const Ds41ExpbIndex idx = make_full_index();
    uint64_t digest[2] = {0ULL, 0ULL};
    for (const bool compact : {false, true}) {
        SimPool pool(compact);
        auto table = std::make_unique<Tp2SplitSlotTable>();
        Tp2ExpertCacheDir cache;
        std::string err;
        CHECK(sa::preload_mode_a_residency_from_expb(idx, pool.caps(), 4096u, pool.engine, pool.backing, *table,
                                                     cache, digest[compact], host_copy, &err));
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
            CHECK(!slot_ref_is_compact(db.out_promotions[i].src_staging_ptr));
            CHECK(reinterpret_cast<uintptr_t>(db.out_promotions[i].src_staging_ptr) % kPageBytes == 0u);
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
            const Blob& bank = pool.file.of(L, 77u);
            return slot_ref_is_compact(dst) == compact && write_resident_slot(dst, bank.data(), bank.size(), host_copy);
        }));
        const uint8_t* const seeded = table->load_hot_ptr_acquire(L, 77u);
        CHECK(seeded != nullptr && slot_ref_is_compact(seeded) == compact);
        CHECK(slot_matches_blob(seeded, pool.file.of(L, 77u)));
        CHECK(seeds[0].victim_eid >= 0 &&
              table->load_hot_ptr_acquire(L, static_cast<uint16_t>(seeds[0].victim_eid)) == nullptr);
        // Scales that do not fit stop the proxy, and the expert is never published.
        const Blob bad = blob_with_wide_rows(make_blob(31u), 200u, 200u, 0u);
        CHECK(proxy.admit_prefill_expert(seeds[1], [&](uint8_t* dst) {
            return write_resident_slot(dst, bad.data(), bad.size(), host_copy);
        }) == !compact);
        CHECK((table->load_hot_ptr_acquire(L, 78u) == nullptr) == compact);
        CHECK((proxy.fault_code() == NvmeFaultCode::None) == !compact);
        proxy.stop();
    }
    // Ranks that disagree on the slot layout fail the startup agreement.
    CHECK(digest[0] != 0ULL && digest[1] != 0ULL && digest[0] != digest[1]);

    // Mode B slots are NVMe targets: a compact Mode B pool is refused.
    Tp2ExpertCacheConfig ccfg{};
    Tp2ExpertCacheDir cache;
    CHECK(cache.init(ccfg));
    SimPool pool(true);
    pool.backing.mode = PoolBackingMode::DirectHostNumaVmm;
    Tp2DoorbellAbi db{};
    auto table = std::make_unique<Tp2SplitSlotTable>();
    Tp2NvmeProxy proxy;
    CHECK(!proxy.init(Tp2NvmeProxyConfig{}, &cache, &pool.engine, &pool.arbiter, &db, nullptr, pool.backing,
                      table.get()));
}

void test_promotion_mirror() {
    const Blob good = make_blob(31u);
    const Blob bad  = blob_with_wide_rows(good, 200u, 200u, 0u); // more than the pool holds
    CHECK(wide_row_bytes(good) > 0u && wide_row_bytes(bad) > kWideRowPoolBytes);
    std::vector<uint8_t> mem(2u * static_cast<size_t>(kCompactSlotStrideBytes));
    uint8_t* const ref0 = make_slot_ref(mem.data(), true);
    uint8_t* const ref1 = make_slot_ref(mem.data() + kCompactSlotStrideBytes, true);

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
            kExpertSlotBytes, 0u, 0u, 0u, 0u, false);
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

void test_avg_cap_gain() {
    auto residents = [](const char* env, uint64_t slot) {
        return sa::residents_for_avg_cap(sa::resolve_tp2_avg_cap(env), slot);
    };
    CHECK(residents(nullptr, kExpertSlotBytes) == 267u && residents(nullptr, kCompactSlotStrideBytes) == 278u);
    CHECK(residents("252", kExpertSlotBytes) == 252u && residents("252", kCompactSlotStrideBytes) == 262u);
    CHECK(residents("384", kCompactSlotStrideBytes) == kNumExperts && residents("1", kCompactSlotStrideBytes) == 1u);
    // Whatever the setting, compact slots never take more memory than it allowed before.
    for (uint32_t cap = 1u; cap <= kNumExperts; ++cap) {
        const uint32_t n = sa::residents_for_avg_cap(cap, kCompactSlotStrideBytes);
        CHECK(n >= cap && n * kCompactSlotStrideBytes <= cap * kExpertSlotBytes);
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
    test_layout_and_refs();
    test_scale_rows();
    test_whole_slots();
    test_wide_rows();
    test_wide_row_pool_limit();
    test_boot_check();
    test_promotion_mirror();
    test_preload_and_proxy();
    test_avg_cap_gain();
    std::printf("[ALL PASS] test_tp2_compact_slot_host (%d checks passed, 0 failures)\n", g_checks);
    return 0;
}
