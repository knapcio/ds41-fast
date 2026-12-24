#pragma once
// Shared by the slot and proxy tests of the expert offload: raw expert blobs of both widths (9 MiB at W=2, 18 MiB at
// W=1), a reader-exact slot comparison, and a Mode A pool over a simulated experts file.
// The including test defines DS41_TP4_RUNTIME_HOST_TP2_ONLY before its first include.

#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp2_split_moe.cuh"
#include "ds41_tp4_runtime.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <vector>

namespace tp2_sim {

using namespace ds41::tp2;
namespace sp = ds41::tp2_split_moe;
namespace sa = ds41::runtime::tp2_stage_a;

inline thread_local int g_checks = 0; // of the thread that prints it

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

using Blob = std::vector<uint8_t>;

inline constexpr CompactSlotLayout kLayoutW1 = compact_slot_layout(2304);
inline constexpr CompactSlotLayout kLayoutW2 = compact_slot_layout(1152);
inline CompactSlotLayout layout_of(const Blob& b) {
    return compact_slot_layout(ds41::tp::offload_blob_offsets_for_slot_bytes(b.size()));
}

// Blob offset of the first scale of slot row `row` (S1, S3, then S2), and the number of scales in it.
inline uint64_t scale_row_off(const CompactSlotLayout& l, uint32_t row) { return locate_slot_scale_row(l, row).raw; }
inline uint32_t scale_row_len(const CompactSlotLayout& l, uint32_t row) { return locate_slot_scale_row(l, row).blocks; }

// Overwrites one scale row with random values that span exactly `span` (>= 1): the minimum at block `lo_at`, the
// maximum at block `hi_at`.
inline void set_row_span(Blob& b, uint32_t row, uint32_t span, uint32_t lo_at, uint32_t hi_at, std::mt19937& rng) {
    const SlotScaleRow at   = locate_slot_scale_row(layout_of(b), row);
    uint8_t* const     p    = b.data() + at.raw;
    const uint32_t     base = rng() % (256u - span);
    for (uint32_t k = 0u; k < at.blocks; ++k) p[k] = static_cast<uint8_t>(base + rng() % (span + 1u));
    p[lo_at] = static_cast<uint8_t>(base);
    p[hi_at] = static_cast<uint8_t>(base + span);
}

// Pool bytes the wide rows of a blob need, counted without the code under test.
inline uint32_t wide_row_bytes(const Blob& b) {
    const CompactSlotLayout l = layout_of(b);
    uint32_t n = 0u;
    for (uint32_t row = 0u; row < l.scale_rows(); ++row) {
        const auto beg = b.begin() + static_cast<std::ptrdiff_t>(scale_row_off(l, row));
        const auto mm  = std::minmax_element(beg, beg + scale_row_len(l, row));
        if (*mm.second - *mm.first > 3) n += scale_row_len(l, row);
    }
    return n;
}

// A raw blob with random weights and scale rows that span at most `kPackedScaleMaxSpan`, plus a few wide rows at
// the spans measured in the 1214 weights: 4..5 in S2, 4..6 in S1 and S3.
inline Blob make_blob(uint32_t seed, const CompactSlotLayout& l = kLayoutW2) {
    constexpr uint32_t max_span = kPackedScaleMaxSpan;
    std::mt19937 rng(seed);
    Blob b(static_cast<size_t>(l.raw.slot_bytes), uint8_t{0});
    auto fill_weights = [&](uint64_t off, uint64_t bytes) {
        for (uint64_t i = 0u; i < bytes; i += 4u) {
            const uint32_t v = rng();
            std::memcpy(b.data() + off + i, &v, 4u);
        }
    };
    auto fill_scales = [&](uint64_t off, uint32_t rows, uint32_t blocks) {
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint32_t base = rng() % (256u - max_span);
            for (uint32_t k = 0u; k < blocks; ++k) {
                b[off + static_cast<uint64_t>(r) * blocks + k] = static_cast<uint8_t>(base + rng() % (max_span + 1u));
            }
        }
    };
    fill_weights(l.raw.off_w1, l.raw.w1_bytes);
    fill_weights(l.raw.off_w3, l.raw.w3_bytes);
    fill_weights(l.raw.off_w2, l.raw.w2_bytes);
    fill_scales(l.raw.off_s1, l.rows_w13, kScaleBlksW13);
    fill_scales(l.raw.off_s3, l.rows_w13, kScaleBlksW13);
    fill_scales(l.raw.off_s2, l.rows_w2, kScaleBlksW2);
    for (uint32_t i = 0u; i < 12u; ++i) {
        const uint32_t table = i < 8u ? 2u : i % 2u; // S2 most of the time
        const uint32_t row   = table == 2u ? 2u * l.rows_w13 + rng() % l.rows_w2
                                           : table * l.rows_w13 + rng() % l.rows_w13;
        const uint32_t len   = scale_row_len(l, row);
        const uint32_t lo_at = rng() % len;
        set_row_span(b, row, 4u + rng() % (table == 2u ? 2u : 3u), lo_at, (lo_at + 1u + rng() % (len - 1u)) % len, rng);
    }
    return b;
}

// The bytes the kernels with a hybrid scale decoder see for blocks [kb0, kb0 + 3] of row `row` in packed table
// `table`: an aligned word of a wide row (in the pool at `wide`), else mode 2.
inline uint32_t read_packed_scales4(const uint8_t* table, uint32_t row, uint32_t blocks, uint32_t kb0, const uint8_t* wide) {
    const ScaleRowRef r = open_packed_scale_row(table, row, blocks, wide);
    if (r.mode == kScaleRowRaw) return load_scale_u32(r.row + kb0);
    return r.mode == 2u && r.base == r.row[1] ? unpack_scales4(r.base, r.row[2 + (kb0 >> 2)]) : 0u;
}

// The blob as a compact file holds it. Its unused pool bytes are zero.
inline Blob compact_blob(const Blob& raw) {
    Blob b(static_cast<size_t>(layout_of(raw).stride_bytes), uint8_t{0});
    CHECK(write_resident_slot(make_slot_ref(b.data(), true), raw.data(), raw.size(), [](uint8_t* dst, const uint8_t* src, size_t n) {
        std::memcpy(dst, src, n);
        return true;
    }));
    return b;
}

// Every weight byte and every scale the kernels would read through `ref` equals the raw blob.
inline bool slot_matches_blob(const uint8_t* ref, const Blob& blob) {
    const CompactSlotLayout l = layout_of(blob);
    const auto&             g = l.raw;
    const Tp2SlotView v = view_expert_slot(ref, g);
    const Tp2SlotView r = view_expert_slot(blob.data(), g);
    if (std::memcmp(v.w1, r.w1, g.w1_bytes) != 0 || std::memcmp(v.w3, r.w3, g.w3_bytes) != 0 ||
        std::memcmp(v.w2, r.w2, g.w2_bytes) != 0) {
        return false;
    }
    if (!v.compact) {
        return std::memcmp(v.s1, r.s1, g.s1_bytes) == 0 && std::memcmp(v.s3, r.s3, g.s3_bytes) == 0 &&
               std::memcmp(v.s2, r.s2, g.s2_bytes) == 0;
    }
    // Whole rows, as the W1/W3 kernels and the tensor-core W2 kernel open them.
    const auto rows_equal = [&](const uint8_t* packed, const uint8_t* raw, uint32_t rows, uint32_t blocks) {
        for (uint32_t row = 0u; row < rows; ++row) {
            for (uint32_t kb = 0u; kb < blocks; kb += 4u) {
                if (read_packed_scales4(packed, row, blocks, kb, v.wide) !=
                    load_scale_u32(raw + static_cast<size_t>(row) * blocks + kb)) {
                    return false;
                }
            }
        }
        return true;
    };
    if (!rows_equal(v.s1, r.s1, l.rows_w13, kScaleBlksW13) || !rows_equal(v.s3, r.s3, l.rows_w13, kScaleBlksW13) ||
        !rows_equal(v.s2, r.s2, l.rows_w2, kScaleBlksW2)) {
        return false;
    }
    // S2 once more in chunks of 18 blocks, as the decode kernels read it.
    const int rows = g.hidden, blks = g.k_blks_i;
    for (int row = 0; row <= rows; ++row) { // one past the end: scale 1.0
        for (int kc = 0; kc < blks / 18; ++kc) {
            uint8_t want[20];
            std::memset(want, 0x7F, sizeof(want));
            if (row < rows) std::memcpy(want, r.s2 + static_cast<size_t>(row) * blks + kc * 18, 18u);
            uint32_t got[5];
            unpack_w2_scale_chunk(v.s2, v.wide, l.w2_split, row, rows, kc, got[0], got[1], got[2], got[3], got[4]);
            if (std::memcmp(want, got, sizeof(want)) != 0) return false;
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Simulated NVMe over a 40 x 384 experts file whose blob `gidx` is `blobs[gidx % n]`.
// ----------------------------------------------------------------------------
struct SimFile {
    std::vector<Blob> blobs;  // raw, for comparisons
    std::vector<Blob> stored; // the same experts in the form of the file
    std::function<void(uint64_t off, uint32_t len)> on_read; // Optional observer
    std::atomic<bool> fail{false};                           // Later reads fail with an I/O error
    void add(Blob raw, bool compact = false) {
        stored.push_back(compact ? compact_blob(raw) : raw);
        blobs.push_back(std::move(raw));
    }
    ds41::tp::ExpertBlobForm form() const { return ds41::tp::expert_blob_form(stored[0].size()); }
    const Blob& stored_of(uint32_t layer, uint32_t slot) const { return stored[(layer * kNumExperts + slot) % stored.size()]; }
    const Blob& of(uint32_t layer, uint32_t slot) const { return blobs[(layer * kNumExperts + slot) % blobs.size()]; }
    bool read(uint64_t off, void* dst, uint32_t len) const {
        if (off < kTmaAlignBytes) return false;
        if (on_read) on_read(off, len);
        if (fail) return false;
        off -= kTmaAlignBytes;
        const uint64_t slot = stored[0].size();
        auto* p = static_cast<uint8_t*>(dst);
        while (len > 0u) {
            const uint64_t gidx  = off / slot;
            const uint64_t in    = off % slot;
            const uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(len, slot - in));
            std::memcpy(p, stored[gidx % stored.size()].data() + in, chunk);
            p += chunk;
            off += chunk;
            len -= chunk;
        }
        return true;
    }
};

// A Mode A pool as the runtime builds it, over the simulated file. `num_layers` layers from `kLayer` on have
// real resident slots; all others share one.
struct SimPool {
    static constexpr uint32_t kLayer = 16u;
    static constexpr uint32_t kCap   = 4u;
    struct Options {
        uint32_t num_layers     = 1u;
        uint32_t num_blobs      = 3u; // Different experts of the file
        uint32_t staging_slots  = 8u;
        uint32_t overflow_slots = 0u; // Compute-only staging beyond `staging_slots`
        bool     probation      = false;
        bool     compact_file   = false; // needs a compact pool
        CompactSlotLayout layout = kLayoutW2; // expert width
    };

    SimFile             file;
    Options             opt;
    Tp2HostNumaSlab     staging, pad, resident, scrap, overflow, probation;
    NvmeArbiter         arbiter;
    Tp2NvmeUringEngine  engine;
    Tp2PoolBacking      backing;

    explicit SimPool(bool compact) : SimPool(compact, Options{}) {}
    SimPool(bool compact, const Options& options) : opt(options) {
        for (uint32_t s = 0u; s < opt.num_blobs; ++s) {
            file.add(make_blob(100u + s, opt.layout), opt.compact_file);
        }
        const size_t blob_bytes        = file.stored[0].size();
        backing.slot_bytes             = blob_bytes;
        backing.resident_compact       = compact;
        backing.resident_is_device_mem = false;
        const size_t stride = static_cast<size_t>(backing.resident_slot_stride());
        CHECK(staging.alloc(opt.staging_slots * blob_bytes, false, true));
        CHECK(pad.alloc(kPageBytes, true, true));
        CHECK(resident.alloc(opt.num_layers * kCap * stride, true));
        CHECK(scrap.alloc(stride, true));
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            backing.resident_layer_bases[l] =
                has_slots(l) ? resident.bytes_ptr() + (l - kLayer) * kCap * stride : scrap.bytes_ptr();
        }
        backing.demand_staging_base  = staging.bytes_ptr();
        backing.demand_staging_slots = opt.staging_slots;
        std::vector<RegisteredBufDesc> bufs;
        CHECK(sa::build_mode_a_registered_buffers(staging, pad, bufs));
        if (opt.overflow_slots > 0u) {
            CHECK(overflow.alloc(opt.overflow_slots * blob_bytes, true, true));
            backing.overflow_staging_bases[0]          = overflow.bytes_ptr();
            backing.overflow_staging_slots_per_bank[0] = opt.overflow_slots;
            backing.overflow_staging_buf_idxs[0]       = static_cast<uint16_t>(bufs.size());
            backing.overflow_staging_total_slots       = opt.overflow_slots;
            bufs.push_back({overflow.bytes_ptr(), overflow.requested_bytes()});
        }
        if (opt.probation) {
            CHECK(probation.alloc(kProbationSlots * blob_bytes, true, true));
            sa::attach_probation_slab(probation, bufs, backing);
        }
        Tp2NvmeEngineConfig cfg{};
        cfg.enable_apst_keepalive = false;
        CHECK(engine.init(cfg,
                          std::make_unique<SimUringBackend>(
                              [this](uint64_t off, void* dst, uint32_t len) { return file.read(off, dst, len); }),
                          bufs, sa::kModeAPadBufIdx, pad.data(), -1, -1, &arbiter));
    }
    ~SimPool() { engine.shutdown(); }

    bool has_slots(uint32_t l) const { return l >= kLayer && l < kLayer + opt.num_layers; }
    std::array<uint32_t, kNumLayers> caps() const {
        std::array<uint32_t, kNumLayers> c{};
        for (uint32_t l = 0u; l < kNumLayers; ++l) c[l] = has_slots(l) ? kCap : 1u;
        return c;
    }
};

inline bool host_copy(uint8_t* dst, const uint8_t* src, size_t n) {
    std::memcpy(dst, src, n);
    return true;
}

// An index over `n` consecutive blobs, enough for the boot check (which walks `entries`).
inline Ds41ExpbIndex make_flat_index(uint32_t n, const CompactSlotLayout& l = kLayoutW2) {
    Ds41ExpbIndex idx;
    std::memcpy(idx.hdr.magic, kExpbMagic, sizeof(kExpbMagic));
    idx.hdr.version           = kExpbVersion;
    idx.hdr.world_size        = 2u / l.w2_split;
    idx.hdr.num_layers        = 1u;
    idx.hdr.experts_per_layer = n;
    idx.hdr.hidden_size       = kExpbTp2HiddenSize;
    idx.hdr.inter_rank        = static_cast<uint32_t>(l.raw.inter_per_rank);
    idx.hdr.blob_stride_bytes = l.raw.slot_bytes;
    for (uint32_t i = 0u; i < n; ++i) {
        Ds41ExpbEntry e{};
        e.layer_id    = 6u;
        e.expert_id   = 40u + i;
        e.disk_slot   = i;
        e.byte_offset = i * l.raw.slot_bytes;
        idx.entries.push_back(e);
    }
    return idx;
}

inline Ds41ExpbIndex make_full_index(const CompactSlotLayout& l = kLayoutW2, bool compact_file = false) {
    Ds41ExpbIndex idx = make_flat_index(kNumExperts, l);
    if (compact_file) {
        idx.hdr.flags |= kExpbFlagCompact;
        idx.hdr.blob_stride_bytes = l.stride_bytes;
    }
    idx.hdr.num_layers  = kNumLayers;
    idx.hdr.data_offset = kTmaAlignBytes;
    idx.entries.clear();
    for (uint32_t layer = 0u; layer < kNumLayers; ++layer) {
        idx.layer_ids.push_back(layer);
        idx.has_layer[layer]        = true;
        idx.entry_index_base[layer] = layer * kNumExperts;
        for (uint32_t s = 0u; s < kNumExperts; ++s) {
            Ds41ExpbEntry e{};
            e.layer_id    = layer;
            e.expert_id   = s;
            e.disk_slot   = s;
            e.byte_offset = kTmaAlignBytes + (uint64_t(layer) * kNumExperts + s) * idx.hdr.blob_stride_bytes;
            idx.entries.push_back(e);
            idx.disk_slot_of[layer][s]     = static_cast<uint16_t>(s);
            idx.eid_of_disk_slot[layer][s] = static_cast<uint16_t>(s);
            idx.byte_offset_of[layer][s]   = e.byte_offset;
        }
    }
    return idx;
}

} // namespace tp2_sim
