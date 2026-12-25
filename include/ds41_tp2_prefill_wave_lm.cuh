#pragma once

// ============================================================================
// include/ds41_tp2_prefill_wave_lm.cuh — TP=2 Wave B3 Zero-Partials
//   Ascending-`eid` Wave Sweep Planner, Deterministic Bank-0 Pre-Stream,
//   and Zero-Extra-RAM 32K/64K Layer-Major Super-Chunk Encoder Planner
//
// Strict Invariants:
//   - 100% Native Lossless: 0-ULP bit-exact ascending slot=0..5 accumulation
//     `((((((shared + s0) + s1) + s2) + s3) + s4) + s5)`, BINV=1, TVD=0.
//   - 0 MiB extra permanent RAM: reuses existing `d_h4_a_`, `d_h4_b_`,
//     `d_sub_out_`, `d_pf_scratch_arena_`, and `d_act_fp8_` with fail-closed
//     disjoint byte-range proofs across every phase.
//   - TP=4 & TP=3 ZERO regression: all entry points strictly TP=2 gated.
//   - 100% host-compilable (pure C++17; zero CUDA runtime requirement on host).
// ============================================================================

#define DS41_TP2_PREFILL_WAVE_LM_INCLUDED 1

#include "ds41_config.h"
#include "ds41_tp_layout.hpp"
#include "ds41_tp2_prefill_stream.hpp"
#include "ds41_tp2_split_moe.cuh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::tp2_wave_lm {

inline constexpr int      kNumExperts               = ds41::kNumRoutedExperts; // 384
inline constexpr int      kNumLayers                = ds41::kNumLayers;        // 40
inline constexpr int      kNumEncoderLayers         = 20;
inline constexpr int      kTopK                     = ds41::kTopK;             // 6
inline constexpr int      kHidden                   = ds41::kHiddenSize;       // 5120
inline constexpr int      kHcMult                   = ds41::kHcMult;           // 4
inline constexpr int      kScaleGroup               = 32;
inline constexpr int      kTp2HeadsLocal            = 32;                      // 64 / 2
inline constexpr int      kHeadDim                  = ds41::kHeadDim;          // 512
inline constexpr size_t   kAlign256                 = 256u;
inline constexpr uint64_t kDefaultFileDataOffset    = 65536ULL;                // 64 KiB TMA align
inline constexpr size_t   kMinPhase2CsrGapBytes     = 16ULL << 20;             // 16 MiB CSR + shared temp
inline constexpr size_t   kDefaultParkingReserveB   = 64ULL << 20;             // > 44.53 MiB TP=2 16K overlap bound
inline constexpr size_t   kDefaultActFp8Bytes       = 256ULL << 20;            // 16K * 16384 B
inline constexpr size_t   kCqsp64KvRowBytes         = 528u;                    // 512B FP8 + 16B UE8M0

inline constexpr size_t align_up_sz(size_t v, size_t a) noexcept {
    return (a <= 1u) ? v : ((v + (a - 1u)) & ~(a - 1u));
}

inline constexpr size_t align_down_sz(size_t v, size_t a) noexcept {
    return (a <= 1u) ? v : (v & ~(a - 1u));
}

// ============================================================================
// 1. Runtime Environment Controls (`DS41_TP2_PREFILL_*`)
// ============================================================================
inline bool parse_env_bool_flag(const char* raw, bool default_val) noexcept {
    if (!raw || raw[0] == '\0') return default_val;
    if (raw[0] == '0' || raw[0] == 'f' || raw[0] == 'F' || raw[0] == 'n' || raw[0] == 'N') {
        return false;
    }
    if (raw[0] == '1' || raw[0] == 't' || raw[0] == 'T' || raw[0] == 'y' || raw[0] == 'Y') {
        return true;
    }
    return std::atoi(raw) != 0;
}

inline bool parse_tp2_prefill_eid_wave_env(const char* raw, bool default_val = true) noexcept {
    return parse_env_bool_flag(raw, default_val);
}

inline bool env_tp2_prefill_eid_wave() noexcept {
    return parse_tp2_prefill_eid_wave_env(std::getenv("DS41_TP2_PREFILL_EID_WAVE"), true);
}

inline bool parse_tp2_prefill_layer_major_env(const char* raw, bool default_val = false) noexcept {
    return parse_env_bool_flag(raw, default_val);
}

inline bool env_tp2_prefill_layer_major() noexcept {
    return parse_tp2_prefill_layer_major_env(std::getenv("DS41_TP2_PREFILL_LAYER_MAJOR"), false);
}

inline bool parse_tp2_prefill_bank0_prestream_env(const char* raw, bool default_val = false) noexcept {
    return parse_env_bool_flag(raw, default_val);
}

// Off by default: reading every cold expert costs more than knowing the first bank before routing saves, at each
// prompt length measured on one and two nodes.
inline bool env_tp2_prefill_bank0_prestream() noexcept {
    return parse_tp2_prefill_bank0_prestream_env(std::getenv("DS41_TP2_PREFILL_BANK0_PRESTREAM"), false);
}

// DS41_PREFILL_STREAM=1: the cold experts of a prefill come through one pool of slots (ds41_tp2_prefill_stream.hpp).
inline bool env_prefill_stream() noexcept {
    return parse_env_bool_flag(std::getenv("DS41_PREFILL_STREAM"), true);
}

// Rows of a chunk: `rows` of them from `first` on.
struct RowRun {
    int first = 0;
    int rows  = 0;
};

// DS41_PREFILL_CSR_EARLY: the active experts of a chunk go to the host in front of the shared expert, not behind it. The
// host plans the waves while the GPU computes the shared expert.
inline bool env_prefill_csr_early() noexcept {
    return parse_env_bool_flag(std::getenv("DS41_PREFILL_CSR_EARLY"), false);
}

// DS41_PREFILL_SHARED_BEHIND_AG: a rank computes W1/W3 of the shared expert for its own rows while the all-gather
// brings the rows of the others.
inline bool env_prefill_shared_behind_ag() noexcept {
    return parse_env_bool_flag(std::getenv("DS41_PREFILL_SHARED_BEHIND_AG"), false);
}

// The rows of [0, rows) outside [first, first + count), in at most two runs.
inline constexpr std::array<RowRun, 2> rows_outside(int rows, int first, int count) noexcept {
    return {RowRun{0, first}, RowRun{first + count, rows - first - count}};
}

// Both parts of a split W1/W3 keep the tensor-core kernel of the whole chunk, which starts at 2,048 rows. Other row
// counts are not split.
inline constexpr int kSharedSplitMinRows = 2048;
inline constexpr bool shared_split_ok(int rows, int first, int count) noexcept {
    for (const RowRun& r : rows_outside(rows, first, count)) {
        if (r.rows < 0 || (r.rows > 0 && r.rows < kSharedSplitMinRows)) return false;
    }
    return count >= kSharedSplitMinRows && count < rows;
}

// DS41_PREFILL_MHC_BEHIND_RS (two nodes): the mHC step between two layers starts on the rows that the reduce-scatter has
// already summed, while the rows behind them are on the cable.
inline bool env_prefill_mhc_behind_rs() noexcept {
    return parse_env_bool_flag(std::getenv("DS41_PREFILL_MHC_BEHIND_RS"), false);
}

// The rows of [0, rows) that a step may take next when `done` elements of `row_elems` per row are summed and the step has
// taken [0, taken). Runs start at a multiple of kMhcTileRows, the rows of one tile of the mHC kernel, so every tile holds
// the rows it has in one launch over all of them. Only the run behind the last element may end inside a tile.
inline constexpr int kMhcTileRows       = 16;
inline constexpr int kMhcBehindMinRows  = 256; // a shorter run waits for the next round
inline constexpr RowRun rows_arrived(size_t done, int row_elems, int taken, int rows) noexcept {
    const size_t whole = done / static_cast<size_t>(row_elems);
    const int end = whole >= static_cast<size_t>(rows) ? rows : static_cast<int>(whole) / kMhcTileRows * kMhcTileRows;
    const bool enough = end - taken >= kMhcBehindMinRows;
    return {taken, enough ? end - taken : 0};
}

// The next layer's router on the input of this layer's experts says which experts that layer will probably use. A
// sample of the rows is enough: up to kGuessSlices runs of kGuessSliceRows rows.
inline constexpr int kGuessSlices    = 4;
inline constexpr int kGuessSliceRows = 1024;
inline constexpr int kGuessRows      = kGuessSlices * kGuessSliceRows;

struct GuessSlice {
    int first = 0;
    int rows  = 0;
};
inline std::array<GuessSlice, kGuessSlices> guess_slices(int rows) noexcept {
    std::array<GuessSlice, kGuessSlices> s{};
    if (rows <= kGuessRows) {
        for (int i = 0; i < kGuessSlices; ++i) {
            const int first = std::min(rows, i * kGuessSliceRows);
            s[static_cast<size_t>(i)] = {first, std::min(rows - first, kGuessSliceRows)};
        }
        return s;
    }
    for (int i = 0; i < kGuessSlices; ++i) {
        s[static_cast<size_t>(i)] = {static_cast<int>(static_cast<int64_t>(rows - kGuessSliceRows) * i / (kGuessSlices - 1)),
                                     kGuessSliceRows};
    }
    return s;
}

// DS41_PREFILL_STREAM_GUESS=<n>: read an expert ahead once the sample routes n rows to it. 0 turns the guess off.
inline int env_stream_guess_min() noexcept {
    const char* raw = std::getenv("DS41_PREFILL_STREAM_GUESS");
    return raw && raw[0] != '\0' ? std::max(0, std::atoi(raw)) : 1;
}

// DS41_PREFILL_STREAM_WAVE=<full>,<idle>: a wave takes at most `full` cold experts and at least `idle`.
// The sizes hold for banks of up to 40 slots. Larger ones let the drive read further ahead, but the waves stay as they
// are: with a larger `idle` the GPU would wait longer for the first experts of a layer.
inline constexpr int kStreamWaveBankSlots = 40;
inline ds41::tp2::StreamWaveRule stream_wave_rule(int bank_slots) noexcept {
    ds41::tp2::StreamWaveRule r{};
    const int slots = std::min(bank_slots, kStreamWaveBankSlots);
    r.full = static_cast<uint32_t>(std::max(1, slots * 3 / 4));
    r.idle = static_cast<uint32_t>(std::max(1, slots / 5));
    if (const char* raw = std::getenv("DS41_PREFILL_STREAM_WAVE"); raw && raw[0] != '\0') {
        unsigned full = 0u, idle = 0u;
        if (std::sscanf(raw, "%u,%u", &full, &idle) == 2 && idle >= 1u && full >= idle &&
            full <= static_cast<unsigned>(bank_slots)) {
            r = {full, idle};
        }
    }
    return r;
}

// What the 32K layer-major encoder needs before the scheduler may offer it a pair of 16K chunks. Both ranks vote
// on it once at startup. Conditions that change per request are checked again before each pair.
struct LayerMajorGate {
    bool pair_enabled = false; // DS41_PREFILL_PAIRED_32K_W1W3
    bool switches_on  = false; // DS41_TP2_PREFILL_LAYER_MAJOR and DS41_TP2_PREFILL_EID_WAVE
    bool full_chunks  = false; // 16K prefill chunks through all 40 layers
    bool cqsp64       = false; // DS41_ENC_CQSP64=1 and the switches it depends on
    bool layers_ready = false; // every encoder layer has CQSP-64 weights, F32 mHC and experts of this rank's width
    bool comm_ready   = false; // the collectives of sequence-parallel prefill

    // Null when the encoder can run.
    constexpr const char* reject_reason() const noexcept {
        return !pair_enabled ? "DS41_PREFILL_PAIRED_32K_W1W3 is off"
             : !switches_on  ? "DS41_TP2_PREFILL_LAYER_MAJOR or DS41_TP2_PREFILL_EID_WAVE is off"
             : !full_chunks  ? "it needs 16384-row prefill chunks through all layers"
             : !cqsp64       ? "it needs DS41_ENC_CQSP64=1"
             : !layers_ready ? "an encoder layer has no CQSP-64 weights"
             : !comm_ready   ? "sequence-parallel prefill is off"
                             : nullptr;
    }
    constexpr bool ready() const noexcept { return reject_reason() == nullptr; }
};

// DS41_TP2_PREFILL_SEED (default 1 with NVMe offload, one or two ranks): a prefill sweep keeps the cold
// experts that the prompt uses most, so that decode starts with fewer misses. It copies them from the scratch
// banks, without another NVMe read. 0 turns it off, 1 keeps up to 16 experts per layer and sweep, 2..64 set
// that number. Residency decides where the bytes of an expert are read from, never what they are.
inline constexpr int      kPrefillSeedMinRows  = 128; // smaller batches say little about the prompt
inline constexpr uint32_t kPrefillSeedPerLayer = 16u;
inline constexpr uint32_t kPrefillSeedLimit    = 64u;

inline uint32_t parse_tp2_prefill_seed_env(const char* raw, int world_size) noexcept {
    if (!ds41::tp::uses_nvme_offload(world_size)) return 0u;
    if (!raw || raw[0] == '\0') return kPrefillSeedPerLayer;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0' || v < 0 || v == 1) return kPrefillSeedPerLayer;
    return static_cast<uint32_t>(std::min<long>(v, static_cast<long>(kPrefillSeedLimit)));
}

// DS41_TP2_PREFILL_SEED_ROWS, one node only: the shortest prompt that keeps experts.
inline int parse_tp2_prefill_seed_rows_env(const char* raw, int world_size) noexcept {
    if (world_size != 1 || !raw || raw[0] == '\0') return kPrefillSeedMinRows;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    return *end != '\0' || v < 1 || v > kPrefillSeedMinRows ? kPrefillSeedMinRows : static_cast<int>(v);
}

// For the startup agreement: everything that decides which experts a rank keeps. 0 when off.
inline uint64_t prefill_seed_startup_tag(uint32_t per_layer, uint32_t bank_slots, bool prestream) noexcept {
    if (per_layer == 0u) return 0ULL;
    return 0x5345454400000000ULL | (static_cast<uint64_t>(per_layer) << 16) | // "SEED"
           (static_cast<uint64_t>(bank_slots & 0x7FFFu) << 1) | (prestream ? 1ULL : 0ULL);
}

// ============================================================================
// 2. Zero-Partials Ascending-`eid` Wave Sweep Planner
//
// Partitions `eid in [0..383]` into minimal contiguous ascending waves
// `[e_lo, e_hi)` such that each wave holds `<= bank_slots` cold experts
// (and `0` cold waves when all active experts are resident!).
//
// Mathematical 0-ULP Guarantee:
//   - Waves form a strictly contiguous, disjoint, monotonic partition of [0..384):
//       0 == e_lo[0] < e_hi[0] == e_lo[1] < ... < e_hi[W-1] == 384.
//   - Every token's Top-6 experts are routed in strictly ascending `eid` order:
//       e_0 < e_1 < e_2 < e_3 < e_4 < e_5.
//   - Therefore `wave(e_0) <= wave(e_1) <= ... <= wave(e_5)` for EVERY token!
//   - Ticketed `P24A<1152>` (or ascending-ticket W2) accumulates directly into
//     FP32 `d_moe_out` across waves `0..W-1` with:
//       * 0 B FP32 partials (`-960 MiB` freed vs T=2 partials!)
//       * 0 B cold W2 stash D2D copy (`-250 MiB/L` saved!)
//       * Exact bit-for-bit parity with `canonical_combine_f32`!
//       * Zero cross-wave ticket deadlocks and automatic self-reset on `slot==5`!
// ============================================================================
struct AscendingEidWave {
    int                   wave_idx = 0;
    int                   bank_idx = -1; // -1 for all-hot wave; wave_idx & 1 for cold waves
    int                   e_lo     = 0;  // inclusive
    int                   e_hi     = 0;  // exclusive
    std::vector<uint16_t> hot_eids;        // active hot experts in [e_lo, e_hi), ascending eid
    std::vector<uint16_t> cold_eids;       // cold experts scheduled for bank_idx, ascending eid (<= bank_slots)
    std::vector<uint16_t> active_cold_eids;// active cold experts in [e_lo, e_hi), ascending eid
    std::vector<uint16_t> active_eids;     // all active experts in [e_lo, e_hi), ascending eid

    int num_hot() const noexcept { return static_cast<int>(hot_eids.size()); }
    int num_cold() const noexcept { return static_cast<int>(cold_eids.size()); }
    int num_active_cold() const noexcept { return static_cast<int>(active_cold_eids.size()); }
    int num_active() const noexcept { return static_cast<int>(active_eids.size()); }
};

// DS41_TP2_PREFILL_BANK0_PRESTREAM=1: reading every cold expert of a layer, up to 1 GiB, can pay off only if the rows
// use nearly all of them. The pre-stream
// of the next layer reads such a bulk wave before that layer is routed, so it follows the same rule.
// Smaller batches (decode fallback, short prompts) read just the experts that they route to.
inline constexpr int kBulkColdMinRows  = 1024;
inline constexpr int kBulkColdEndLayer = 37; // L37..L39: sparse CED tail (<= 6 active experts at L39)
inline constexpr bool use_bulk_cold(int rows, int layer) noexcept {
    return rows >= kBulkColdMinRows && layer < kBulkColdEndLayer;
}

struct AscendingEidWavePlan {
    bool                               valid                = false;
    bool                               all_hot              = false;
    bool                               contiguous_bulk_cold = false;
    int                                bank_slots           = 0;
    int                                total_active         = 0;
    int                                total_active_hot     = 0;
    int                                total_active_cold    = 0;
    int                                total_cold_to_fetch  = 0;
    int                                num_cold_waves       = 0;
    size_t                             partials_bytes       = 0u; // Always 0 B!
    size_t                             stash_copy_bytes     = 0u; // Always 0 B!
    std::vector<AscendingEidWave>      waves;
    std::array<int16_t, kNumExperts>   wave_of_eid{};

    AscendingEidWavePlan() noexcept { wave_of_eid.fill(-1); }
};

inline AscendingEidWavePlan plan_ascending_eid_waves(
    const bool* is_resident,
    const bool* active_mask,
    int bank_slots,
    bool contiguous_bulk_cold = false
) {
    AscendingEidWavePlan plan{};
    plan.contiguous_bulk_cold = contiguous_bulk_cold;
    plan.bank_slots           = bank_slots;
    if (!is_resident || bank_slots <= 0) {
        return plan;
    }

    int total_counted_cold = 0;
    for (int e = 0; e < kNumExperts; ++e) {
        const bool act = active_mask ? active_mask[e] : true;
        const bool res = is_resident[e];
        if (act) {
            ++plan.total_active;
            if (res) ++plan.total_active_hot;
            else     ++plan.total_active_cold;
        }
        if (!res && (contiguous_bulk_cold || act)) {
            ++total_counted_cold;
        }
    }

    plan.valid            = true;
    plan.partials_bytes   = 0u;
    plan.stash_copy_bytes = 0u;

    if (plan.total_active == 0) {
        plan.all_hot        = true;
        plan.num_cold_waves = 0;
        return plan;
    }

    // All active experts are resident -> 0 cold waves, 0 NVMe reads, single hot-only sweep!
    if (plan.total_active_cold == 0) {
        plan.all_hot        = true;
        plan.num_cold_waves = 0;
        AscendingEidWave w{};
        w.wave_idx = 0;
        w.bank_idx = -1;
        w.e_lo     = 0;
        w.e_hi     = kNumExperts;
        w.hot_eids.reserve(static_cast<size_t>(plan.total_active_hot));
        w.active_eids.reserve(static_cast<size_t>(plan.total_active));
        for (int e = 0; e < kNumExperts; ++e) {
            const bool act = active_mask ? active_mask[e] : true;
            if (act) {
                w.hot_eids.push_back(static_cast<uint16_t>(e));
                w.active_eids.push_back(static_cast<uint16_t>(e));
            }
            plan.wave_of_eid[static_cast<size_t>(e)] = 0;
        }
        plan.waves.push_back(std::move(w));
        return plan;
    }

    // Greedy minimal contiguous ascending-eid partition covering [0..kNumExperts).
    // Absorbs every hot/inactive expert right up to (and excluding) the (bank_slots+1)-th cold expert,
    // guaranteeing W == ceil(total_counted_cold / bank_slots) and 100% contiguous coverage of [0..384).
    const int expected_waves = (total_counted_cold + bank_slots - 1) / bank_slots;
    plan.waves.reserve(static_cast<size_t>(expected_waves));

    int e_lo     = 0;
    int wave_idx = 0;
    while (e_lo < kNumExperts) {
        AscendingEidWave w{};
        w.wave_idx = wave_idx;
        w.bank_idx = wave_idx & 1;
        w.e_lo     = e_lo;
        w.cold_eids.reserve(static_cast<size_t>(bank_slots));

        int e = e_lo;
        for (; e < kNumExperts; ++e) {
            const bool act = active_mask ? active_mask[e] : true;
            const bool res = is_resident[e];
            const bool counts_as_cold = !res && (contiguous_bulk_cold || act);
            if (counts_as_cold) {
                if (static_cast<int>(w.cold_eids.size()) >= bank_slots) {
                    break;
                }
                w.cold_eids.push_back(static_cast<uint16_t>(e));
                if (act) {
                    w.active_cold_eids.push_back(static_cast<uint16_t>(e));
                    w.active_eids.push_back(static_cast<uint16_t>(e));
                }
            } else if (act) {
                w.hot_eids.push_back(static_cast<uint16_t>(e));
                w.active_eids.push_back(static_cast<uint16_t>(e));
            }
            plan.wave_of_eid[static_cast<size_t>(e)] = static_cast<int16_t>(wave_idx);
        }
        w.e_hi = e;
        plan.total_cold_to_fetch += static_cast<int>(w.cold_eids.size());
        if (!w.cold_eids.empty()) {
            ++plan.num_cold_waves;
        }
        plan.waves.push_back(std::move(w));
        e_lo = e;
        ++wave_idx;
    }

    return plan;
}

// DS41_TEST_PREFILL_READ_FAULT=<rank>,<rows>[,unused]: a test. One expert read of that rank fails in the first prefill
// chunk with that many rows or more, as if the drive had reported an error: one that a wave of layer 10 waits for, or
// with `unused` one that no wave takes, behind the last wave of the chunk. `rows` counts for layer 10.
enum class TestReadFault : uint8_t { None, Needed, Unused };
inline TestReadFault test_prefill_read_fault(int rank, int layer, bool last_layer, int rows) noexcept {
    static const char* const raw = std::getenv("DS41_TEST_PREFILL_READ_FAULT");
    static bool armed = raw != nullptr && raw[0] != '\0';
    static bool chosen = false; // this chunk has enough rows; its last layers have fewer
    int want_rank = -1, want_rows = 0;
    if (!armed || std::sscanf(raw, "%d,%d", &want_rank, &want_rows) != 2 || rank != want_rank || want_rows < 1) {
        return TestReadFault::None;
    }
    const bool unused = std::strstr(raw, ",unused") != nullptr;
    if (layer == 10) chosen = rows >= want_rows;
    if (!chosen || !(unused ? last_layer : layer == 10)) return TestReadFault::None;
    armed = false;
    return unused ? TestReadFault::Unused : TestReadFault::Needed;
}

// One wave over [e_lo, e_hi) that reads only what it uses.
inline AscendingEidWave make_eid_wave(const std::array<bool, kNumExperts>& is_resident,
                                      const std::array<bool, kNumExperts>& active, int idx, int e_lo, int e_hi) {
    AscendingEidWave w{};
    w.wave_idx = idx;
    w.bank_idx = idx & 1;
    w.e_lo     = e_lo;
    w.e_hi     = e_hi;
    for (int e = e_lo; e < e_hi; ++e) {
        if (!active[static_cast<size_t>(e)]) continue;
        const auto eid = static_cast<uint16_t>(e);
        w.active_eids.push_back(eid);
        if (is_resident[static_cast<size_t>(e)]) {
            w.hot_eids.push_back(eid);
        } else {
            w.cold_eids.push_back(eid);
            w.active_cold_eids.push_back(eid);
        }
    }
    return w;
}

inline AscendingEidWavePlan plan_ascending_eid_waves(
    const std::array<bool, kNumExperts>& is_resident,
    const std::array<bool, kNumExperts>& active_mask,
    int bank_slots,
    bool contiguous_bulk_cold = false
) {
    return plan_ascending_eid_waves(is_resident.data(), active_mask.data(), bank_slots, contiguous_bulk_cold);
}

// ============================================================================
// 3. Wave CSR Sub-Slice & Unified `eff_*` Pointer Table Helper
//
// Because `rt_moe_pack_csr_scan_kernel` emits `active_exp[0..n_act-1]` in
// strictly ascending `eid` order, every contiguous wave `[e_lo, e_hi)` maps
// directly to a single contiguous sub-slice `[ei_begin, ei_begin + ei_count)`
// of `d_active_exp_` / `d_expert_offs_` with ZERO CSR rebuild!
// ============================================================================
struct WaveCsrSlice {
    int32_t ei_begin = 0;
    int32_t ei_count = 0;
    bool    valid    = false;
};

inline WaveCsrSlice find_wave_csr_slice(
    const int32_t* active_exp,
    int n_act,
    int e_lo,
    int e_hi
) noexcept {
    WaveCsrSlice sl{};
    if (n_act < 0 || n_act > kNumExperts || e_lo < 0 || e_hi < e_lo || e_hi > kNumExperts) {
        return sl;
    }
    if (n_act == 0) {
        sl.valid = true;
        return sl;
    }
    if (!active_exp) return sl;

    // Verify strict ascending monotonicity (fail-closed against corrupted CSR).
    for (int i = 0; i < n_act; ++i) {
        if (active_exp[i] < 0 || active_exp[i] >= kNumExperts) return sl;
        if (i > 0 && active_exp[i] <= active_exp[i - 1]) return sl;
    }

    const int32_t* lo_it = std::lower_bound(active_exp, active_exp + n_act, static_cast<int32_t>(e_lo));
    const int32_t* hi_it = std::lower_bound(lo_it, active_exp + n_act, static_cast<int32_t>(e_hi));
    sl.ei_begin = static_cast<int32_t>(lo_it - active_exp);
    sl.ei_count = static_cast<int32_t>(hi_it - lo_it);
    sl.valid    = true;
    return sl;
}

// Verify exact set equality between LBA-sorted prestreamed eids and Wave 0 cold eids
// (fail-closed if residency changed or Wave 0 contains any expert not in the prestream handle).
inline bool prestream_matches_cold_eids(
    const std::vector<uint16_t>& pre_eids,
    const std::vector<uint16_t>& wave0_cold_eids
) noexcept {
    if (pre_eids.size() != wave0_cold_eids.size()) return false;
    if (pre_eids.empty()) return true;
    std::vector<uint16_t> a = pre_eids;
    std::vector<uint16_t> b = wave0_cold_eids;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return a == b;
}

struct Tp2WaveEffectivePtrTables {
    std::array<const uint8_t*,  kNumExperts> slot_bases{};
    std::array<const uint8_t*,  kNumExperts> w1_ptrs{};
    std::array<const uint8_t*,  kNumExperts> w3_ptrs{};
    std::array<const uint8_t*,  kNumExperts> s1_ptrs{};
    std::array<const uint8_t*,  kNumExperts> s3_ptrs{};
    std::array<const uint8_t*,  kNumExperts> w2_ptrs{};
    std::array<const uint8_t*,  kNumExperts> s2_ptrs{};
    std::array<const uint32_t*, kNumExperts> s2_offs{};
    int                                      bound_hot  = 0;
    int                                      bound_cold = 0;

    void clear() noexcept {
        slot_bases.fill(nullptr);
        w1_ptrs.fill(nullptr);
        w3_ptrs.fill(nullptr);
        s1_ptrs.fill(nullptr);
        s3_ptrs.fill(nullptr);
        w2_ptrs.fill(nullptr);
        s2_ptrs.fill(nullptr);
        s2_offs.fill(nullptr);
        bound_hot  = 0;
        bound_cold = 0;
    }
};

// Populates unified `eff_*` pointer tables for ONE ascending-`eid` wave `[e_lo, e_hi)`.
// Hot experts bind from `hot_slot_ptrs[e]`, cold experts bind from `cold_bank_slot_ptrs[e]`,
// and every expert outside the wave is cleared to nullptr (fail-closed!).
inline bool build_wave_effective_ptrs(
    const AscendingEidWave& wave,
    const ds41::tp::OffloadBlobOffsets& blob, // slot geometry of the expert width of this rank
    const uint8_t* const* hot_slot_ptrs,
    const uint8_t* const* cold_bank_slot_ptrs,
    Tp2WaveEffectivePtrTables& out,
    const uint32_t* const* hot_s2_offs = nullptr
) noexcept {
    out.clear();
    if (!hot_slot_ptrs || blob.slot_bytes == 0ULL || wave.e_lo < 0 || wave.e_hi > kNumExperts || wave.e_lo > wave.e_hi) {
        return false;
    }
    for (uint16_t e_u16 : wave.active_eids) {
        const int e = static_cast<int>(e_u16);
        if (e < wave.e_lo || e >= wave.e_hi) {
            out.clear();
            return false;
        }
        const uint8_t* hot_p = hot_slot_ptrs[e];
        const bool is_hot = (hot_p != nullptr);
        const uint8_t* base = is_hot ? hot_p : (cold_bank_slot_ptrs ? cold_bank_slot_ptrs[e] : nullptr);
        if (!base) {
            out.clear();
            return false;
        }
        const size_t idx = static_cast<size_t>(e);
        const ds41::tp2::Tp2SlotView slot = ds41::tp2::view_expert_slot(base, blob);
        out.slot_bases[idx] = base;
        out.w1_ptrs[idx]    = slot.w1;
        out.w3_ptrs[idx]    = slot.w3;
        out.s1_ptrs[idx]    = slot.s1;
        out.s3_ptrs[idx]    = slot.s3;
        out.w2_ptrs[idx]    = slot.w2;
        out.s2_ptrs[idx]    = slot.s2;
        out.s2_offs[idx]    = (is_hot && hot_s2_offs) ? hot_s2_offs[e] : nullptr;
        if (is_hot) ++out.bound_hot;
        else        ++out.bound_cold;
    }
    return true;
}

// Host 0-ULP reference simulator for zero-partials ascending-`eid` ticketed accumulation.
// Proves bit-exact equality against `canonical_combine_f32_host` with 0 B FP32 partials
// and deadlock-free self-resetting tickets (`ticket == 0` after the final wave).
inline bool accumulate_ascending_eid_waves_f32_host(
    const AscendingEidWavePlan& plan,
    const int32_t* routed_eids,  // [M, kTopK], strictly ascending per token!
    const float* shared_out,     // [M, H] (nullable; may NOT be modified unless aliased carefully)
    const float* slot_partials,  // [M, kTopK, H] synthetic per-(tok, slot) W2 output
    float* moe_out,              // [M, H] accumulated in-place across waves (0 B partials buffer!)
    int M,
    int H,
    std::vector<uint32_t>* final_tickets_out = nullptr,
    bool reverse_within_wave = false
) {
    if (!plan.valid || !routed_eids || !slot_partials || !moe_out || M <= 0 || H <= 0) {
        return false;
    }
    // Validate strictly ascending routed_eids per token (router invariant).
    for (int tok = 0; tok < M; ++tok) {
        const int32_t* e_row = routed_eids + static_cast<size_t>(tok) * kTopK;
        for (int s = 0; s < kTopK; ++s) {
            if (e_row[s] < 0 || e_row[s] >= kNumExperts) return false;
            if (s > 0 && e_row[s] <= e_row[s - 1]) return false;
        }
    }

    std::vector<uint32_t> ticket(static_cast<size_t>(M), 0u);
    std::vector<int>      done_count(static_cast<size_t>(M), 0);

    for (const auto& w : plan.waves) {
        // Gather all (tok, slot) work items belonging to wave `w`.
        struct WorkItem { int tok; int slot; };
        std::vector<WorkItem> items;
        for (int tok = 0; tok < M; ++tok) {
            const int32_t* e_row = routed_eids + static_cast<size_t>(tok) * kTopK;
            for (int s = 0; s < kTopK; ++s) {
                const int e = e_row[s];
                if (e >= w.e_lo && e < w.e_hi) {
                    items.push_back(WorkItem{tok, s});
                }
            }
        }
        if (reverse_within_wave) {
            std::reverse(items.begin(), items.end());
        }

        // Simulate ticket spin-wait inside wave `w`: every item must make progress (deadlock-free!).
        std::vector<uint8_t> completed(items.size(), 0u);
        size_t remaining = items.size();
        while (remaining > 0u) {
            size_t progressed = 0u;
            for (size_t i = 0u; i < items.size(); ++i) {
                if (completed[i]) continue;
                const int tok  = items[i].tok;
                const int slot = items[i].slot;
                if (ticket[static_cast<size_t>(tok)] != static_cast<uint32_t>(slot)) {
                    continue; // Spinning on earlier slot
                }
                const size_t row_off = static_cast<size_t>(tok) * static_cast<size_t>(H);
                const size_t p_off   = (static_cast<size_t>(tok) * static_cast<size_t>(kTopK) +
                                        static_cast<size_t>(slot)) * static_cast<size_t>(H);
                for (int col = 0; col < H; ++col) {
                    const float base_v = (slot == 0)
                        ? (shared_out ? shared_out[row_off + static_cast<size_t>(col)] : 0.0f)
                        : moe_out[row_off + static_cast<size_t>(col)];
                    volatile float sum = base_v + slot_partials[p_off + static_cast<size_t>(col)];
                    moe_out[row_off + static_cast<size_t>(col)] = sum;
                }
                ticket[static_cast<size_t>(tok)] = (slot == kTopK - 1) ? 0u : static_cast<uint32_t>(slot + 1);
                ++done_count[static_cast<size_t>(tok)];
                completed[i] = 1u;
                ++progressed;
                --remaining;
            }
            if (progressed == 0u) {
                return false; // Deadlock detected!
            }
        }
    }

    // Every token must have accumulated all 6 slots and self-reset its ticket to 0!
    for (int tok = 0; tok < M; ++tok) {
        if (done_count[static_cast<size_t>(tok)] != kTopK || ticket[static_cast<size_t>(tok)] != 0u) {
            return false;
        }
    }
    if (final_tickets_out) {
        *final_tickets_out = std::move(ticket);
    }
    return true;
}

// ============================================================================
// 4. Deterministic Next-Layer Bank-0 Pre-Stream Planner (Zero Router Dep!)
//
// For `ContiguousBulk` prefill layers (`L+1`), computes Layer `L+1`'s Wave 0
// cold experts strictly from `is_resident[384]` + `bank_slots`, sorted in
// ascending physical file-offset (LBA) order. Enables `26_moe.cuh` to kick off
// Layer `L+1` Bank 0 immediately when Layer `L`'s last NVMe chunk finishes,
// hiding Bank 0 behind Layer `L` W2 + Layer `L+1` Attention (~0 ms stall!).
// ============================================================================
struct DeterministicBank0PrestreamPlan {
    bool                  valid               = false;
    bool                  has_work            = false; // false on all-resident layers (e.g. L0 384/384)
    int                   layer               = 0;
    int                   bank_slots          = 0;
    int                   total_cold_in_layer = 0;
    int                   wave0_e_lo          = 0;
    int                   wave0_e_hi          = 0; // matches plan_ascending_eid_waves(..., true).waves[0].e_hi!
    std::vector<uint16_t> wave0_cold_eids_asc;     // Wave 0 cold experts in ascending eid order
    std::vector<uint16_t> cold_eids_lba;           // Same experts sorted in ascending LBA / file-offset order
    std::vector<uint64_t> cold_file_offsets_lba;   // Exact physical byte offset matching cold_eids_lba
};

inline uint64_t resolve_expert_file_offset(
    int layer,
    uint16_t eid,
    const uint32_t* disk_slot_of,
    const uint64_t* byte_offset_of,
    uint64_t file_data_offset = kDefaultFileDataOffset,
    uint64_t slot_bytes = ds41::tp2_split_moe::kTp2SlotStrideBytes
) noexcept {
    if (layer < 0 || layer >= kNumLayers || eid >= static_cast<uint16_t>(kNumExperts)) {
        return file_data_offset;
    }
    const size_t flat = static_cast<size_t>(layer) * static_cast<size_t>(kNumExperts) +
                        static_cast<size_t>(eid);
    if (byte_offset_of != nullptr) {
        return byte_offset_of[flat];
    }
    const uint32_t phys_slot =
        (disk_slot_of != nullptr && disk_slot_of[flat] < static_cast<uint32_t>(kNumExperts))
            ? disk_slot_of[flat]
            : static_cast<uint32_t>(eid);
    return file_data_offset +
           (static_cast<uint64_t>(layer) * static_cast<uint64_t>(kNumExperts) +
            static_cast<uint64_t>(phys_slot)) * slot_bytes;
}

inline DeterministicBank0PrestreamPlan plan_deterministic_bank0_prestream(
    int layer,
    const bool* is_resident,
    int bank_slots,
    const uint32_t* disk_slot_of = nullptr,
    const uint64_t* byte_offset_of = nullptr,
    uint64_t file_data_offset = kDefaultFileDataOffset,
    uint64_t slot_bytes = ds41::tp2_split_moe::kTp2SlotStrideBytes
) {
    DeterministicBank0PrestreamPlan out{};
    out.layer      = layer;
    out.bank_slots = bank_slots;
    if (layer < 0 || layer >= kNumLayers || !is_resident || bank_slots <= 0 || slot_bytes == 0ULL) {
        return out;
    }

    out.valid      = true;
    out.wave0_e_lo = 0;
    out.wave0_e_hi = kNumExperts;
    out.wave0_cold_eids_asc.reserve(static_cast<size_t>(bank_slots));

    bool wave0_closed = false;
    for (int e = 0; e < kNumExperts; ++e) {
        if (!is_resident[e]) {
            ++out.total_cold_in_layer;
            if (static_cast<int>(out.wave0_cold_eids_asc.size()) < bank_slots) {
                out.wave0_cold_eids_asc.push_back(static_cast<uint16_t>(e));
            } else if (!wave0_closed) {
                out.wave0_e_hi = e; // First cold expert belonging to Wave 1
                wave0_closed   = true;
            }
        }
    }

    if (out.wave0_cold_eids_asc.empty()) {
        out.has_work = false;
        return out;
    }

    out.has_work      = true;
    out.cold_eids_lba = out.wave0_cold_eids_asc;
    std::sort(out.cold_eids_lba.begin(), out.cold_eids_lba.end(),
              [&](uint16_t a, uint16_t b) noexcept {
                  const uint64_t oa = resolve_expert_file_offset(
                      layer, a, disk_slot_of, byte_offset_of, file_data_offset, slot_bytes);
                  const uint64_t ob = resolve_expert_file_offset(
                      layer, b, disk_slot_of, byte_offset_of, file_data_offset, slot_bytes);
                  if (oa != ob) return oa < ob;
                  return a < b;
              });

    out.cold_file_offsets_lba.resize(out.cold_eids_lba.size());
    for (size_t i = 0u; i < out.cold_eids_lba.size(); ++i) {
        out.cold_file_offsets_lba[i] = resolve_expert_file_offset(
            layer, out.cold_eids_lba[i], disk_slot_of, byte_offset_of, file_data_offset, slot_bytes);
    }
    return out;
}

inline DeterministicBank0PrestreamPlan plan_deterministic_bank0_prestream(
    int layer,
    const std::array<bool, kNumExperts>& is_resident,
    int bank_slots,
    const uint32_t* disk_slot_of = nullptr,
    const uint64_t* byte_offset_of = nullptr,
    uint64_t file_data_offset = kDefaultFileDataOffset,
    uint64_t slot_bytes = ds41::tp2_split_moe::kTp2SlotStrideBytes
) {
    return plan_deterministic_bank0_prestream(
        layer, is_resident.data(), bank_slots, disk_slot_of, byte_offset_of, file_data_offset, slot_bytes);
}

// ============================================================================
// 5. Zero-Extra-RAM 32K (S=2) / 64K (S=4) & Coalesced Multi-Slot (S=2..3)
//    Layer-Major Super-Chunk Encoder Layout & Fail-Closed Overlap Planner
//
// Exact byte budgets for TP=2 (`max_batch_tokens = 16,384`, `H = 5120`):
//   - 1 SP `h4` slice (8,192 rows x 4 x 5120 x BF16) : 335,544,320 B (320.000 MiB)
//   - 1 FP32 `moe_out` (16,384 rows x 5120 x FP32)   : 335,544,320 B (320.000 MiB)
//   - 1 FFN staging slot (act_fp8 + act_scale + eids + rw):
//       80.000 + 2.500 + 0.375 + 0.375 MiB           :  87,293,952 B ( 83.250 MiB)
//
//   S = 2 (32,768 tokens; compatible with active slicing / resident decoders!):
//     * `h4`:      2 x 320 MiB inside `d_h4_a_` (640 MiB) ALONE (`d_h4_b_` untouched!)
//     * `moe_out`: sub 0 in `d_sub_out_` (320 MiB), sub 1 in `arena[0..320 MiB)`
//     * FFN stage: 2 x 83.25 = 166.500 MiB in `arena` tail `[1,228.3..1,394.8 MiB)`
//                  (staged during Phase 1 in `d_o_local_` tail `[528..694.5 MiB)` when
//                  `use_enc_cqsp64`, or `d_act_fp8_` tail `[128..211.25 MiB)` when `!use_enc_cqsp64`)
//
//   S = 4 (65,536 tokens; requires `resident_decoders == 0`):
//     * `h4`:      4 x 320 MiB across `d_h4_a_` (640 MiB) + `d_h4_b_` (640 MiB)
//     * `moe_out`: sub 0 in `d_sub_out_` (320 MiB), subs 1..3 in `arena[0..960 MiB)`
//     * FFN stage: 4 x 83.25 = 333.000 MiB in `arena` tail `[1,061.8..1,394.8 MiB)`
//                  (staged during Phase 1 in `d_o_local_` tail `[528..861 MiB)` when
//                  `use_enc_cqsp64`, or `d_sub_out_` `[0..249.75 MiB)` for subs 0..2 when `!use_enc_cqsp64`)
//
//   Coalesced Multi-Slot Long Prefill (`S = 2..3` distinct request slots for Staggered C4):
//     * Shares ONE Layer-Major NVMe sweep across `S` queued long-prefill slots
//     * Keeps Attention / KV / Indexer / CED strictly per-slot (`BINV=1`)
//     * Leaves >= 320 MiB of `d_h4_b_` untouched (`>> 44.53 MiB` overlap parking / `5 MiB`
//       2-layer yield!) when `S <= 3` and `resident_decoders > 0`!
// ============================================================================
enum class SuperChunkBacking : uint8_t {
    None         = 0u,
    H4A          = 1u,
    H4B          = 2u,
    SubOut       = 3u,
    ScratchArena = 4u,
    ActFp8       = 5u,
};

struct SuperChunkByteRange {
    SuperChunkBacking backing = SuperChunkBacking::None;
    size_t            begin   = 0u;
    size_t            end     = 0u;
    const char*       tag     = "";

    constexpr size_t size() const noexcept { return (end > begin) ? (end - begin) : 0u; }
};

struct SuperChunkBackingCaps {
    size_t h4_a_bytes    = 0u;
    size_t h4_b_bytes    = 0u;
    size_t sub_out_bytes = 0u;
    size_t arena_bytes   = 0u;
    size_t act_fp8_bytes = 0u;

    constexpr size_t capacity_of(SuperChunkBacking b) const noexcept {
        switch (b) {
            case SuperChunkBacking::H4A:          return h4_a_bytes;
            case SuperChunkBacking::H4B:          return h4_b_bytes;
            case SuperChunkBacking::SubOut:       return sub_out_bytes;
            case SuperChunkBacking::ScratchArena: return arena_bytes;
            case SuperChunkBacking::ActFp8:       return act_fp8_bytes;
            default:                              return 0u;
        }
    }
};

// Fail-closed pairwise non-overlap and bounds verifier across all live byte ranges.
inline bool verify_superchunk_ranges_disjoint(
    const std::vector<SuperChunkByteRange>& ranges,
    const SuperChunkBackingCaps& caps
) noexcept {
    for (size_t i = 0u; i < ranges.size(); ++i) {
        const auto& a = ranges[i];
        if (a.backing == SuperChunkBacking::None) continue;
        if (a.begin > a.end) return false;
        if (a.end > caps.capacity_of(a.backing)) return false;
        if (a.begin == a.end) continue;
        for (size_t j = i + 1u; j < ranges.size(); ++j) {
            const auto& b = ranges[j];
            if (b.backing != a.backing || b.begin == b.end) continue;
            // Overlap iff max(a.begin, b.begin) < min(a.end, b.end)
            if (a.begin < b.end && b.begin < a.end) {
                return false;
            }
        }
    }
    return true;
}

struct SuperChunkSubSlotLayout {
    int                 sub_idx          = 0;
    int                 slot_id          = 0; // Distinct request slot ID for coalesced multi-slot C4
    int                 tokens           = 0; // <= subchunk_m
    int                 sp_rows          = 0; // tp::sp_stride(tokens, 2)
    SuperChunkByteRange h4_range{};
    SuperChunkByteRange moe_out_range{};
    SuperChunkByteRange ffn_phase1_range{}; // Live during Phase 1 Attention loop
    SuperChunkByteRange ffn_phase2_range{}; // Live during Phase 2 Layer-Major MoE sweep
    size_t              act_fp8_off      = 0u;
    size_t              act_scale_off    = 0u;
    size_t              routed_eids_off  = 0u;
    size_t              routed_rw_off    = 0u;
    size_t              ffn_slot_bytes   = 0u;
};

struct Tp2LayerMajorSuperChunkPlan {
    bool                                  valid                       = false;
    const char*                           reject_reason               = "invalid";
    int                                   total_tokens                = 0;
    int                                   subchunk_m                  = 0;
    int                                   num_subchunks               = 0; // S in {2, 3, 4}
    int                                   resident_decoders           = 0;
    bool                                  use_enc_cqsp64              = false;
    bool                                  coalesced_multislot         = false;
    bool                                  per_slot_attention_isolated = true;
    bool                                  uses_h4_b                   = false;
    bool                                  compatible_with_slicing     = false;
    int                                   yield_cadence_layers        = 0;
    int                                   nvme_sweeps_saved           = 0;
    size_t                                extra_permanent_ram_bytes   = 0u; // Strictly 0 B!
    size_t                                h4_slice_bytes              = 0u;
    size_t                                moe_out_slot_bytes          = 0u;
    size_t                                ffn_stage_slot_bytes        = 0u;
    size_t                                arena_moe_out_bytes         = 0u;
    size_t                                arena_ffn_phase1_begin      = 0u;
    size_t                                arena_ffn_phase1_end        = 0u;
    size_t                                arena_ffn_phase2_begin      = 0u;
    size_t                                arena_ffn_phase2_end        = 0u;
    size_t                                arena_phase2_csr_gap_bytes  = 0u;
    size_t                                h4_b_free_bytes             = 0u;
    bool                                  phase1_disjoint_ok          = false;
    bool                                  phase2_disjoint_ok          = false;
    std::vector<SuperChunkSubSlotLayout>  subchunks;
    std::vector<SuperChunkByteRange>      phase1_live_ranges;
    std::vector<SuperChunkByteRange>      phase2_live_ranges;
};

inline constexpr size_t tp2_ffn_staging_slot_bytes(int subchunk_m) noexcept {
    if (subchunk_m <= 0) return 0u;
    const size_t m         = static_cast<size_t>(subchunk_m);
    const size_t act_fp8   = align_up_sz(m * static_cast<size_t>(kHidden), kAlign256);
    const size_t act_scale = align_up_sz(m * static_cast<size_t>(kHidden / kScaleGroup), kAlign256);
    const size_t eids      = align_up_sz(m * static_cast<size_t>(kTopK) * sizeof(int32_t), kAlign256);
    const size_t rw        = align_up_sz(m * static_cast<size_t>(kTopK) * sizeof(float), kAlign256);
    return align_up_sz(act_fp8 + act_scale + eids + rw, kAlign256);
}

namespace detail {

inline Tp2LayerMajorSuperChunkPlan build_tp2_superchunk_layout_impl(
    const int* slot_ids,
    const int* sub_tokens,
    int num_subchunks,
    int subchunk_m,
    size_t arena_bytes,
    size_t h4_a_bytes,
    size_t h4_b_bytes,
    size_t sub_out_bytes,
    int resident_decoders,
    bool use_enc_cqsp64,
    bool coalesced_multislot,
    size_t act_fp8_bytes,
    size_t parking_reserve_bytes
) {
    Tp2LayerMajorSuperChunkPlan plan{};
    plan.subchunk_m                = subchunk_m;
    plan.num_subchunks             = num_subchunks;
    plan.resident_decoders         = resident_decoders;
    plan.use_enc_cqsp64            = use_enc_cqsp64;
    plan.coalesced_multislot       = coalesced_multislot;
    plan.per_slot_attention_isolated = true;
    plan.extra_permanent_ram_bytes = 0u;

    if (num_subchunks < 2 || num_subchunks > 4 || subchunk_m <= 0 || !sub_tokens || resident_decoders < 0) {
        plan.reject_reason = "invalid_superchunk_args";
        return plan;
    }
    if (coalesced_multislot && (num_subchunks < 2 || num_subchunks > 3)) {
        plan.reject_reason = "coalesced_multislot_requires_s2_or_s3";
        return plan;
    }

    int total_tokens = 0;
    for (int s = 0; s < num_subchunks; ++s) {
        if (sub_tokens[s] <= 0 || sub_tokens[s] > subchunk_m) {
            plan.reject_reason = "invalid_subchunk_token_count";
            return plan;
        }
        total_tokens += sub_tokens[s];
    }
    plan.total_tokens = total_tokens;

    const size_t sp_rows_max = static_cast<size_t>(ds41::tp::sp_stride(subchunk_m, 2));
    const size_t h4_slice_b  = align_up_sz(
        sp_rows_max * static_cast<size_t>(kHcMult) * static_cast<size_t>(kHidden) * sizeof(uint16_t),
        kAlign256);
    const size_t moe_out_b   = align_up_sz(
        static_cast<size_t>(subchunk_m) * static_cast<size_t>(kHidden) * sizeof(float),
        kAlign256);
    const size_t act_fp8_off   = 0u;
    const size_t act_fp8_sz    = align_up_sz(static_cast<size_t>(subchunk_m) * static_cast<size_t>(kHidden), kAlign256);
    const size_t act_scale_off = act_fp8_off + act_fp8_sz;
    const size_t act_scale_sz  = align_up_sz(
        static_cast<size_t>(subchunk_m) * static_cast<size_t>(kHidden / kScaleGroup), kAlign256);
    const size_t eids_off      = act_scale_off + act_scale_sz;
    const size_t eids_sz       = align_up_sz(
        static_cast<size_t>(subchunk_m) * static_cast<size_t>(kTopK) * sizeof(int32_t), kAlign256);
    const size_t rw_off        = eids_off + eids_sz;
    const size_t rw_sz         = align_up_sz(
        static_cast<size_t>(subchunk_m) * static_cast<size_t>(kTopK) * sizeof(float), kAlign256);
    const size_t ffn_slot_b    = align_up_sz(rw_off + rw_sz, kAlign256);

    plan.h4_slice_bytes       = h4_slice_b;
    plan.moe_out_slot_bytes   = moe_out_b;
    plan.ffn_stage_slot_bytes = ffn_slot_b;

    const SuperChunkBackingCaps caps{h4_a_bytes, h4_b_bytes, sub_out_bytes, arena_bytes, act_fp8_bytes};

    // 1. Validate `h4` capacity across `d_h4_a_` (priority) and `d_h4_b_` (with decoder slicing guard).
    const size_t cap_h4_a = (h4_slice_b > 0u) ? (h4_a_bytes / h4_slice_b) : 0u;
    const size_t cap_h4_b = (h4_slice_b > 0u) ? (h4_b_bytes / h4_slice_b) : 0u;
    if (cap_h4_a == 0u || static_cast<size_t>(num_subchunks) > cap_h4_a + cap_h4_b) {
        plan.reject_reason = "h4_capacity_exceeded";
        return plan;
    }

    const size_t h4_b_used_slots =
        (static_cast<size_t>(num_subchunks) > cap_h4_a)
            ? (static_cast<size_t>(num_subchunks) - cap_h4_a)
            : 0u;
    const size_t h4_b_used_bytes = h4_b_used_slots * h4_slice_b;
    plan.uses_h4_b       = (h4_b_used_slots > 0u);
    plan.h4_b_free_bytes = (h4_b_bytes >= h4_b_used_bytes) ? (h4_b_bytes - h4_b_used_bytes) : 0u;
    plan.compatible_with_slicing = (plan.h4_b_free_bytes >= parking_reserve_bytes);

    if (resident_decoders > 0) {
        if (num_subchunks >= 4) {
            plan.reject_reason = "s4_requires_zero_resident_decoders";
            return plan;
        }
        if (plan.uses_h4_b && !coalesced_multislot) {
            plan.reject_reason = "resident_decoders_require_h4_b_untouched";
            return plan;
        }
        if (!plan.compatible_with_slicing) {
            plan.reject_reason = "h4_b_parking_reserve_exceeded";
            return plan;
        }
    }

    // 2. Validate Phase 2 (`moe_out` + CSR gap + FFN staging tail) in `d_sub_out_` + `d_pf_scratch_arena_`.
    if (sub_out_bytes < moe_out_b) {
        plan.reject_reason = "sub_out_too_small";
        return plan;
    }
    const size_t arena_moe_out_b = static_cast<size_t>(num_subchunks - 1) * moe_out_b;
    const size_t ffn_total_b     = static_cast<size_t>(num_subchunks) * ffn_slot_b;
    if (arena_bytes < arena_moe_out_b + kMinPhase2CsrGapBytes + ffn_total_b) {
        plan.reject_reason = "arena_too_small_for_phase2";
        return plan;
    }
    const size_t ffn_p2_begin = align_down_sz(arena_bytes - ffn_total_b, kAlign256);
    if (ffn_p2_begin < arena_moe_out_b + kMinPhase2CsrGapBytes) {
        plan.reject_reason = "arena_phase2_alignment_overflow";
        return plan;
    }
    plan.arena_moe_out_bytes        = arena_moe_out_b;
    plan.arena_ffn_phase2_begin     = ffn_p2_begin;
    plan.arena_ffn_phase2_end       = ffn_p2_begin + ffn_total_b;
    plan.arena_phase2_csr_gap_bytes = ffn_p2_begin - arena_moe_out_b;

    // 3. Validate Phase 1 FFN staging placement (strictly disjoint from live Phase 1 Attention buffers!).
    //    - `use_enc_cqsp64 == true`: Attention uses `d_q_local_` + `d_o_local_` head (`[0..528 MiB)`
    //      at 16K) and `[d_o_local_end .. arena_bytes)` for `d_o_mid_local_`/`d_qr_`/`d_kv_win_cur_`/Indexer.
    //      The unused `d_o_local_` tail `[528 MiB .. 1,024.25 MiB)` holds all `S` FFN staging slots
    //      (`[528 .. 694.5 MiB)` for S=2, `[528 .. 861 MiB)` for S=4) with ZERO overlap!
    //    - `use_enc_cqsp64 == false`: Non-CQSP64 Attention uses full `d_o_local_`. Sub-chunks `0..S-2`
    //      (the only ones that must survive subsequent Attention calls; sub `S-1` runs last!) stage in:
    //        * `d_act_fp8_` tail `[sp_woa_bytes .. act_fp8_bytes)` when `(S-1)*ffn_slot_b` fits (e.g. S=2), OR
    //        * `d_sub_out_` `[0 .. (S-1)*ffn_slot_b)` when `sub_out_bytes` fits (unused during SP Attention
    //          because SP `wo_b` writes `d_sub_out_bf16_`).
    const size_t max_m_pad4    = align_up_sz(static_cast<size_t>(subchunk_m) + 4u, 4u);
    const size_t q_local_bytes = align_up_sz(
        max_m_pad4 * static_cast<size_t>(kTp2HeadsLocal) * static_cast<size_t>(kHeadDim) * sizeof(uint16_t),
        kAlign256);
    const size_t o_local_end   = q_local_bytes + q_local_bytes; // end of d_o_local_ in ScratchArena
    const size_t cqsp64_kv_b   = align_up_sz(max_m_pad4 * kCqsp64KvRowBytes, kAlign256);
    // For subchunk_m=16384: q_local_bytes=512.125 MiB + >=15 MiB -> 528.000 MiB exact!
    const size_t cqsp64_head_end = std::max(
        align_up_sz(q_local_bytes + cqsp64_kv_b, 1ULL << 20),
        align_up_sz(q_local_bytes + (15ULL << 20), 1ULL << 20));
    const size_t sp_woa_act_b = align_up_sz(
        sp_rows_max * static_cast<size_t>(kTp2HeadsLocal) * static_cast<size_t>(kHeadDim), kAlign256);

    SuperChunkBacking p1_stage_backing = SuperChunkBacking::None;
    size_t            p1_stage_base    = 0u;
    int               p1_staged_count  = 0;

    if (use_enc_cqsp64) {
        if (o_local_end > arena_bytes || cqsp64_head_end + ffn_total_b > o_local_end) {
            plan.reject_reason = "o_local_tail_too_small_for_phase1_ffn";
            return plan;
        }
        p1_stage_backing            = SuperChunkBacking::ScratchArena;
        p1_stage_base               = cqsp64_head_end;
        p1_staged_count             = num_subchunks;
        plan.arena_ffn_phase1_begin = p1_stage_base;
        plan.arena_ffn_phase1_end   = p1_stage_base + ffn_total_b;
    } else {
        const size_t carry_bytes = static_cast<size_t>(num_subchunks - 1) * ffn_slot_b;
        if (act_fp8_bytes >= sp_woa_act_b + carry_bytes) {
            p1_stage_backing = SuperChunkBacking::ActFp8;
            p1_stage_base    = sp_woa_act_b;
            p1_staged_count  = num_subchunks - 1;
        } else if (sub_out_bytes >= carry_bytes) {
            p1_stage_backing = SuperChunkBacking::SubOut;
            p1_stage_base    = 0u;
            p1_staged_count  = num_subchunks - 1;
        } else {
            plan.reject_reason = "non_cqsp64_phase1_staging_too_small";
            return plan;
        }
    }

    // 4. Populate per-sub-chunk byte ranges and live sets for Phase 1 & Phase 2.
    plan.subchunks.resize(static_cast<size_t>(num_subchunks));
    for (int s = 0; s < num_subchunks; ++s) {
        auto& sc = plan.subchunks[static_cast<size_t>(s)];
        sc.sub_idx         = s;
        sc.slot_id         = slot_ids ? slot_ids[s] : 0;
        sc.tokens          = sub_tokens[s];
        sc.sp_rows         = static_cast<int>(ds41::tp::sp_stride(sub_tokens[s], 2));
        sc.act_fp8_off     = act_fp8_off;
        sc.act_scale_off   = act_scale_off;
        sc.routed_eids_off = eids_off;
        sc.routed_rw_off   = rw_off;
        sc.ffn_slot_bytes  = ffn_slot_b;

        if (static_cast<size_t>(s) < cap_h4_a) {
            const size_t off = static_cast<size_t>(s) * h4_slice_b;
            sc.h4_range = {SuperChunkBacking::H4A, off, off + h4_slice_b, "h4_slice_a"};
        } else {
            const size_t off = (static_cast<size_t>(s) - cap_h4_a) * h4_slice_b;
            sc.h4_range = {SuperChunkBacking::H4B, off, off + h4_slice_b, "h4_slice_b"};
        }

        if (s == 0) {
            sc.moe_out_range = {SuperChunkBacking::SubOut, 0u, moe_out_b, "moe_out_sub0"};
        } else {
            const size_t off = static_cast<size_t>(s - 1) * moe_out_b;
            sc.moe_out_range = {SuperChunkBacking::ScratchArena, off, off + moe_out_b, "moe_out_arena"};
        }

        if (s < p1_staged_count) {
            const size_t off = p1_stage_base + static_cast<size_t>(s) * ffn_slot_b;
            sc.ffn_phase1_range = {p1_stage_backing, off, off + ffn_slot_b, "ffn_stage_p1"};
        } else {
            // Last sub-chunk in !use_enc_cqsp64 stays in live working buffers after final Attention.
            sc.ffn_phase1_range = {SuperChunkBacking::None, 0u, 0u, "ffn_stage_p1_final_inplace"};
        }

        const size_t p2_off = ffn_p2_begin + static_cast<size_t>(s) * ffn_slot_b;
        sc.ffn_phase2_range = {SuperChunkBacking::ScratchArena, p2_off, p2_off + ffn_slot_b, "ffn_stage_p2"};
    }

    // Build Phase 1 live set (Attention + KV + Indexer + persistent h4 + Phase 1 FFN staging + parking reserve)
    for (const auto& sc : plan.subchunks) {
        plan.phase1_live_ranges.push_back(sc.h4_range);
        if (sc.ffn_phase1_range.backing != SuperChunkBacking::None) {
            plan.phase1_live_ranges.push_back(sc.ffn_phase1_range);
        }
    }
    if (use_enc_cqsp64) {
        plan.phase1_live_ranges.push_back(
            {SuperChunkBacking::ScratchArena, 0u, cqsp64_head_end, "p1_cqsp64_q_and_kv"});
        plan.phase1_live_ranges.push_back(
            {SuperChunkBacking::ScratchArena, o_local_end, arena_bytes, "p1_omid_qr_kvwin_idx"});
    } else {
        plan.phase1_live_ranges.push_back(
            {SuperChunkBacking::ScratchArena, 0u, arena_bytes, "p1_full_attn_arena"});
        if (p1_stage_backing == SuperChunkBacking::ActFp8) {
            plan.phase1_live_ranges.push_back(
                {SuperChunkBacking::ActFp8, 0u, sp_woa_act_b, "p1_sp_woa_act_fp8"});
        }
    }
    if (resident_decoders > 0) {
        plan.phase1_live_ranges.push_back(
            {SuperChunkBacking::H4B, h4_b_bytes - parking_reserve_bytes, h4_b_bytes, "p1_slice_parking_reserve"});
    }

    // Build Phase 2 live set (persistent h4 + S x FP32 moe_out + 16 MiB CSR gap + S x FFN staging + parking)
    for (const auto& sc : plan.subchunks) {
        plan.phase2_live_ranges.push_back(sc.h4_range);
        plan.phase2_live_ranges.push_back(sc.moe_out_range);
        plan.phase2_live_ranges.push_back(sc.ffn_phase2_range);
    }
    plan.phase2_live_ranges.push_back(
        {SuperChunkBacking::ScratchArena, arena_moe_out_b, arena_moe_out_b + kMinPhase2CsrGapBytes, "p2_csr_shared_gap"});
    if (resident_decoders > 0) {
        plan.phase2_live_ranges.push_back(
            {SuperChunkBacking::H4B, h4_b_bytes - parking_reserve_bytes, h4_b_bytes, "p2_slice_parking_reserve"});
    }

    plan.phase1_disjoint_ok = verify_superchunk_ranges_disjoint(plan.phase1_live_ranges, caps);
    plan.phase2_disjoint_ok = verify_superchunk_ranges_disjoint(plan.phase2_live_ranges, caps);
    if (!plan.phase1_disjoint_ok) {
        plan.reject_reason = "phase1_byte_overlap_detected";
        return plan;
    }
    if (!plan.phase2_disjoint_ok) {
        plan.reject_reason = "phase2_byte_overlap_detected";
        return plan;
    }

    plan.yield_cadence_layers = (resident_decoders > 0) ? 2 : 0; // 2-layer Engram-safe yield cadence!
    plan.nvme_sweeps_saved    = num_subchunks - 1;
    plan.valid                = true;
    plan.reject_reason        = "ok";
    return plan;
}

} // namespace detail

// Primary exact byte-level planner for single-slot 32K (S=2) / 64K (S=4) Layer-Major Super-Chunk Encoder.
inline Tp2LayerMajorSuperChunkPlan plan_tp2_layer_major_superchunk(
    int total_tokens,
    int subchunk_m,
    size_t arena_bytes,
    size_t h4_a_bytes,
    size_t h4_b_bytes,
    size_t sub_out_bytes,
    int resident_decoders,
    bool use_enc_cqsp64,
    size_t act_fp8_bytes = kDefaultActFp8Bytes,
    size_t parking_reserve_bytes = kDefaultParkingReserveB
) {
    Tp2LayerMajorSuperChunkPlan bad{};
    if (total_tokens <= 0 || subchunk_m <= 0) {
        bad.reject_reason = "invalid_token_or_subchunk_size";
        return bad;
    }
    const int num_sub = (total_tokens + subchunk_m - 1) / subchunk_m;
    if (num_sub < 2 || num_sub > 4) {
        bad.total_tokens  = total_tokens;
        bad.subchunk_m    = subchunk_m;
        bad.num_subchunks = num_sub;
        bad.reject_reason = (num_sub < 2) ? "single_chunk_no_superchunk_needed" : "exceeds_max_s4_superchunk";
        return bad;
    }
    std::array<int, 4> sub_toks{};
    std::array<int, 4> slot_ids{};
    int rem = total_tokens;
    for (int s = 0; s < num_sub; ++s) {
        sub_toks[static_cast<size_t>(s)] = std::min(subchunk_m, rem);
        slot_ids[static_cast<size_t>(s)] = 0;
        rem -= sub_toks[static_cast<size_t>(s)];
    }
    return detail::build_tp2_superchunk_layout_impl(
        slot_ids.data(), sub_toks.data(), num_sub, subchunk_m,
        arena_bytes, h4_a_bytes, h4_b_bytes, sub_out_bytes,
        resident_decoders, use_enc_cqsp64, /*coalesced_multislot=*/false,
        act_fp8_bytes, parking_reserve_bytes);
}

// Coalesced Multi-Slot Long Prefill planner (`S = 2..3` distinct request slots for Staggered C4):
// Shares ONE Layer-Major NVMe sweep while keeping Attention / KV / Indexer / CED strictly per-slot
// (`BINV=1`) and preserving >= 64 MiB (320 MiB at S=3, 640 MiB at S=2) of `d_h4_b_` for 2-layer
// Engram-safe overlap yields!
inline Tp2LayerMajorSuperChunkPlan plan_tp2_coalesced_multislot_prefill(
    const int* slot_ids,
    const int* slot_tokens,
    int num_slots,
    int subchunk_m,
    size_t arena_bytes,
    size_t h4_a_bytes,
    size_t h4_b_bytes,
    size_t sub_out_bytes,
    int resident_decoders,
    bool use_enc_cqsp64,
    size_t act_fp8_bytes = kDefaultActFp8Bytes,
    size_t parking_reserve_bytes = kDefaultParkingReserveB
) {
    Tp2LayerMajorSuperChunkPlan bad{};
    bad.coalesced_multislot = true;
    if (!slot_ids || !slot_tokens || num_slots < 2 || num_slots > 3) {
        bad.reject_reason = "coalesced_multislot_requires_2_or_3_slots";
        return bad;
    }
    // Enforce strictly distinct request slot IDs so per-slot KV/Indexer/CED isolation is unambiguous.
    for (int i = 0; i < num_slots; ++i) {
        if (slot_ids[i] < 0) {
            bad.reject_reason = "negative_slot_id";
            return bad;
        }
        for (int j = i + 1; j < num_slots; ++j) {
            if (slot_ids[i] == slot_ids[j]) {
                bad.reject_reason = "duplicate_slot_id_in_coalesced_batch";
                return bad;
            }
        }
    }
    return detail::build_tp2_superchunk_layout_impl(
        slot_ids, slot_tokens, num_slots, subchunk_m,
        arena_bytes, h4_a_bytes, h4_b_bytes, sub_out_bytes,
        resident_decoders, use_enc_cqsp64, /*coalesced_multislot=*/true,
        act_fp8_bytes, parking_reserve_bytes);
}

} // namespace ds41::tp2_wave_lm
