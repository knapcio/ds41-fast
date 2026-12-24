#pragma once
// Shared by the TP=2 slot and proxy tests: raw 9.000 MiB expert blobs, a reader-exact slot comparison, and a
// Mode A pool over a simulated experts file.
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

inline int g_checks = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

using Blob = std::vector<uint8_t>;

// Blob offset of the first scale of slot row `row` (S1, S3, then S2), and the number of scales in it.
inline uint64_t scale_row_off(uint32_t row) { return locate_slot_scale_row(row).raw; }
inline uint32_t scale_row_len(uint32_t row) { return locate_slot_scale_row(row).blocks; }

// Overwrites one scale row with random values that span exactly `span` (>= 1): the minimum at block `lo_at`, the
// maximum at block `hi_at`.
inline void set_row_span(Blob& b, uint32_t row, uint32_t span, uint32_t lo_at, uint32_t hi_at, std::mt19937& rng) {
    uint8_t* const p    = b.data() + scale_row_off(row);
    const uint32_t base = rng() % (256u - span);
    for (uint32_t k = 0u; k < scale_row_len(row); ++k) p[k] = static_cast<uint8_t>(base + rng() % (span + 1u));
    p[lo_at] = static_cast<uint8_t>(base);
    p[hi_at] = static_cast<uint8_t>(base + span);
}

// Pool bytes the wide rows of a blob need, counted without the code under test.
inline uint32_t wide_row_bytes(const Blob& b) {
    uint32_t n = 0u;
    for (uint32_t row = 0u; row < kSlotScaleRows; ++row) {
        const auto beg = b.begin() + static_cast<std::ptrdiff_t>(scale_row_off(row));
        const auto mm  = std::minmax_element(beg, beg + scale_row_len(row));
        if (*mm.second - *mm.first > 3) n += scale_row_len(row);
    }
    return n;
}

// A raw 9.000 MiB blob with random weights and scale rows that span at most `max_span`, plus a few wide rows at
// the spans measured in the 1214 weights: 4..5 in S2, 4..6 in S1 and S3.
inline Blob make_blob(uint32_t seed, uint32_t max_span = kPackedScaleMaxSpan) {
    std::mt19937 rng(seed);
    Blob b(static_cast<size_t>(kExpertSlotBytes), uint8_t{0});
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
    fill_weights(kOffW1Weight, kExpertW1Bytes);
    fill_weights(kOffW3Weight, kExpertW3Bytes);
    fill_weights(kOffW2Weight, kExpertW2Bytes);
    fill_scales(kOffW1Scale, kScaleRowsW13, kScaleBlksW13);
    fill_scales(kOffW3Scale, kScaleRowsW13, kScaleBlksW13);
    fill_scales(kOffW2Scale, kScaleRowsW2, kScaleBlksW2);
    for (uint32_t i = 0u; i < 12u; ++i) {
        const uint32_t table = i < 8u ? 2u : i % 2u; // S2 most of the time
        const uint32_t row   = table == 2u ? 2u * kScaleRowsW13 + rng() % kScaleRowsW2
                                           : table * kScaleRowsW13 + rng() % kScaleRowsW13;
        const uint32_t lo_at = rng() % scale_row_len(row);
        set_row_span(b, row, 4u + rng() % (table == 2u ? 2u : 3u), lo_at,
                     (lo_at + 1u + rng() % (scale_row_len(row) - 1u)) % scale_row_len(row), rng);
    }
    return b;
}

// The bytes the kernels with a hybrid scale decoder see for blocks [kb0, kb0 + 3] of row `row` in packed table
// `table`: an aligned word of a wide row, else mode 2.
inline uint32_t read_packed_scales4(const uint8_t* table, uint32_t row, uint32_t blocks, uint32_t kb0) {
    const ScaleRowRef r = open_packed_scale_row(table, row, blocks);
    if (r.mode == kScaleRowRaw) return load_scale_u32(r.row + kb0);
    return r.mode == 2u && r.base == r.row[1] ? unpack_scales4(r.base, r.row[2 + (kb0 >> 2)]) : 0u;
}

// Every weight byte and every scale the kernels would read through `ref` equals the raw blob.
inline bool slot_matches_blob(const uint8_t* ref, const Blob& blob) {
    const Tp2SlotView v = view_expert_slot(ref);
    const Tp2SlotView r = view_expert_slot(blob.data());
    if (std::memcmp(v.w1, r.w1, kExpertW1Bytes) != 0 || std::memcmp(v.w3, r.w3, kExpertW3Bytes) != 0 ||
        std::memcmp(v.w2, r.w2, kExpertW2Bytes) != 0) {
        return false;
    }
    if (!v.compact) {
        return std::memcmp(v.s1, r.s1, kExpertS1Bytes) == 0 && std::memcmp(v.s3, r.s3, kExpertS3Bytes) == 0 &&
               std::memcmp(v.s2, r.s2, kExpertS2Bytes) == 0;
    }
    for (uint32_t row = 0u; row < kScaleRowsW13; ++row) {
        for (uint32_t kb = 0u; kb < kScaleBlksW13; kb += 4u) {
            const size_t raw = static_cast<size_t>(row) * kScaleBlksW13 + kb;
            if (read_packed_scales4(v.s1, row, kScaleBlksW13, kb) != load_scale_u32(r.s1 + raw) ||
                read_packed_scales4(v.s3, row, kScaleBlksW13, kb) != load_scale_u32(r.s3 + raw)) {
                return false;
            }
        }
    }
    const int rows = static_cast<int>(kScaleRowsW2);
    for (int row = 0; row <= rows; ++row) { // one past the end: scale 1.0 from both readers
        for (int kc = 0; kc < 2; ++kc) {
            uint32_t want[5], got[5];
            sp::decode_row_scales_36_chunk_host(r.s2, nullptr, row, rows, kc, want);
            unpack_w2_scale_chunk(v.s2, row, rows, kc, got[0], got[1], got[2], got[3], got[4]);
            if (std::memcmp(want, got, sizeof(want)) != 0) return false;
        }
        if (row == rows) break;
        for (uint32_t kb = 0u; kb < kScaleBlksW2; kb += 4u) { // the prefill kernel opens whole rows
            const uint32_t r2 = static_cast<uint32_t>(row);
            if (read_packed_scales4(v.s2, r2, kScaleBlksW2, kb) !=
                load_scale_u32(r.s2 + static_cast<size_t>(r2) * kScaleBlksW2 + kb)) {
                return false;
            }
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Simulated NVMe over a 40 x 384 experts file whose blob `gidx` is `blobs[gidx % n]`.
// ----------------------------------------------------------------------------
struct SimFile {
    std::vector<Blob> blobs;
    std::function<void(uint64_t off, uint32_t len)> on_read; // Optional observer
    std::atomic<bool> fail{false};                           // Later reads fail with an I/O error
    const Blob& of(uint32_t layer, uint32_t slot) const { return blobs[(layer * kNumExperts + slot) % blobs.size()]; }
    bool read(uint64_t off, void* dst, uint32_t len) const {
        if (off < kTmaAlignBytes) return false;
        if (on_read) on_read(off, len);
        if (fail) return false;
        off -= kTmaAlignBytes;
        auto* p = static_cast<uint8_t*>(dst);
        while (len > 0u) {
            const uint64_t gidx  = off / kExpertSlotBytes;
            const uint64_t in    = off % kExpertSlotBytes;
            const uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(len, kExpertSlotBytes - in));
            std::memcpy(p, blobs[gidx % blobs.size()].data() + in, chunk);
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
    };

    SimFile             file;
    Options             opt;
    Tp2HostNumaSlab     staging, pad, resident, scrap, overflow, probation;
    NvmeArbiter         arbiter;
    Tp2NvmeUringEngine  engine;
    Tp2PoolBacking      backing;

    explicit SimPool(bool compact) : SimPool(compact, Options{}) {}
    SimPool(bool compact, const Options& options) : opt(options) {
        for (uint32_t s = 0u; s < opt.num_blobs; ++s) file.blobs.push_back(make_blob(100u + s));
        backing.resident_compact       = compact;
        backing.resident_is_device_mem = false;
        const size_t stride = static_cast<size_t>(backing.resident_slot_stride());
        CHECK(staging.alloc(opt.staging_slots * kExpertSlotBytes, false, true));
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
            CHECK(overflow.alloc(opt.overflow_slots * kExpertSlotBytes, true, true));
            backing.overflow_staging_bases[0]          = overflow.bytes_ptr();
            backing.overflow_staging_slots_per_bank[0] = opt.overflow_slots;
            backing.overflow_staging_buf_idxs[0]       = static_cast<uint16_t>(bufs.size());
            backing.overflow_staging_total_slots       = opt.overflow_slots;
            bufs.push_back({overflow.bytes_ptr(), overflow.requested_bytes()});
        }
        if (opt.probation) {
            CHECK(probation.alloc(kProbationSlots * kExpertSlotBytes, true, true));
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

inline Ds41ExpbIndex make_flat_index(uint32_t n) {
    Ds41ExpbIndex idx;
    std::memcpy(idx.hdr.magic, kExpbMagic, sizeof(kExpbMagic));
    idx.hdr.version           = kExpbVersion;
    idx.hdr.world_size        = 2u;
    idx.hdr.num_layers        = 1u;
    idx.hdr.experts_per_layer = n;
    idx.hdr.hidden_size       = kExpbTp2HiddenSize;
    idx.hdr.inter_rank        = kExpbTp2InterRank;
    idx.hdr.blob_stride_bytes = kExpbTp2BlobStrideBytes;
    for (uint32_t i = 0u; i < n; ++i) {
        Ds41ExpbEntry e{};
        e.layer_id    = 6u;
        e.expert_id   = 40u + i;
        e.disk_slot   = i;
        e.byte_offset = i * kExpbTp2BlobStrideBytes;
        idx.entries.push_back(e);
    }
    return idx;
}

inline Ds41ExpbIndex make_full_index() {
    Ds41ExpbIndex idx = make_flat_index(kNumExperts);
    idx.hdr.num_layers  = kNumLayers;
    idx.hdr.data_offset = kTmaAlignBytes;
    idx.entries.clear();
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        idx.layer_ids.push_back(l);
        idx.has_layer[l]        = true;
        idx.entry_index_base[l] = l * kNumExperts;
        for (uint32_t s = 0u; s < kNumExperts; ++s) {
            Ds41ExpbEntry e{};
            e.layer_id    = l;
            e.expert_id   = s;
            e.disk_slot   = s;
            e.byte_offset = kTmaAlignBytes + (uint64_t(l) * kNumExperts + s) * kExpertSlotBytes;
            idx.entries.push_back(e);
            idx.disk_slot_of[l][s]     = static_cast<uint16_t>(s);
            idx.eid_of_disk_slot[l][s] = static_cast<uint16_t>(s);
            idx.byte_offset_of[l][s]   = e.byte_offset;
        }
    }
    return idx;
}

} // namespace tp2_sim
