#pragma once

// ============================================================================
// include/ds41_engram_draft_prefetch.hpp — Pass 16J Incremental Draft-Depth
//   Engram L1 NVMe Prefetch (StepPrefetchCache + GPU->CPU DsparkStreamMailbox)
//
// Zero-quality-change, 100% 0-ULP / BINV=1 lossless latency hiding:
//   - At t=0 of speculative decode (BEFORE DSpark 3L body completes), submits
//     io_uring NVMe reads for the root token `cur_tok` at `base_pos`.
//   - Inside the single-graph DSpark rollout, each draft depth `j = 0..K-1`
//     publishes its newly sampled draft token(s) into a 64B-aligned pinned
//     mapped host mailbox (`DsparkStreamMailbox`) via a tiny 1-warp kernel
//     with system-scope release ordering (`__threadfence_system` + atomic).
//   - The Grace-CPU Engram L1 prefetch thread observes `draft_j` immediately
//     and submits io_uring READ_FIXED for its exact n-gram hashes while the
//     GPU is still executing `draft_{j+1}..draft_{K-1}` + Segment A (`L0`).
//   - Fetched 264 B raw FP8+UE8M0 rows land in an O(1)-reset generation-stamped
//     open-addressed `StepPrefetchCache` (~570 KiB, Grace L2/L3 resident).
//   - When `start_prefetch_for_batch()` runs for the verified batch (including
//     any confidence pruning, SAM chaining, or 1-row Fork-Verify), all matching
//     L1 rows hit RAM in ~15 ns (0 NVMe wait!), and L14 immediately wakes at
//     t ~= 0.015 ms to enjoy the full ~12.5 ms L0..L13 overlap window!
// ============================================================================

#include "ds41_config.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::engram_dpf {

inline constexpr int    kMaxDraftBatch     = 32;
inline constexpr int    kMaxDraftDepth     = 16;
inline constexpr size_t kRawRowBytes       = 264u; // 256 FP8 E4M3 + 8 UE8M0 scales
inline constexpr size_t kDecodeCompactHdrBytes   = 4u;   // uint32_t flat output row index (< M * 24)
inline constexpr size_t kDecodeCompactEntryBytes = kDecodeCompactHdrBytes + kRawRowBytes; // 268 B
inline constexpr int    kCompactRoceMaxM         = 1024; // Pass 26D: covers decode + all non-SP BINV=1 prefills (<= 6.28 MiB < 16 MiB MR)
inline constexpr size_t kStepCacheCapacity = 2048u; // power of 2 (~570 KiB total)
inline constexpr size_t kStepCacheMaxProbe = 16u;
inline constexpr size_t kStepCacheDeepProbe = 128u; // with DS41_ENGRAM_DRAFT_PF_DEPTH

inline constexpr bool can_use_compact_roce_m(int M, int sp_min_m) noexcept {
    return (M >= 1) && (M <= kCompactRoceMaxM) && (M < sp_min_m);
}

inline bool parse_engram_draft_prefetch_str(const char* v) noexcept {
    if (!v || !*v) return true; // Default ON in Pass 16J
    if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
        ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F'))) {
        return false;
    }
    return true;
}

inline bool engram_draft_prefetch_enabled_from_env() noexcept {
    static const bool enabled = parse_engram_draft_prefetch_str(
        std::getenv("DS41_ENGRAM_DRAFT_PREFETCH"));
    return enabled;
}

// Keep the explicit switch for every batch. Unset means automatic C1
// prefetch, with the old L1-only bandwidth policy on larger batches.
inline bool parse_engram_draft_prefetch_l14_str(const char* v) noexcept {
    return v && *v && parse_engram_draft_prefetch_str(v);
}

inline bool draft_forks_enabled(const char* v) noexcept {
    return parse_engram_draft_prefetch_str(v);
}

inline bool draft_l14_for_batch(const char* v, int B) noexcept {
    return v && *v ? parse_engram_draft_prefetch_l14_str(v) : B == 1;
}

inline bool engram_draft_prefetch_l14_enabled_from_env(int B = 1) noexcept {
    return draft_l14_for_batch(std::getenv("DS41_ENGRAM_DRAFT_PREFETCH_L14"), B);
}

// For C1, let L14 consume the completed prefix even if a newer L1 read
// is in flight. Never start a depth that L1 has not already covered.
inline constexpr int ready_l14_depths(int B, int published, int l1_done) noexcept {
    if (l1_done >= published) return published;
    return B == 1 && l1_done > 0 ? l1_done : 0;
}

// Pass 18E: Async background RoCE gather on isolated legacy peer_links_::qp for M <= 96 decode
// when GPU collectives run exclusively on ring_qp (ring_direct_active && direct_mr_active).
inline bool parse_engram_async_roce_str(const char* v) noexcept {
    if (!v || !*v) return true; // Default ON in Pass 18E (0-ULP, BINV=1, isolated QP)
    if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
        ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F'))) {
        return false;
    }
    return true;
}

inline bool engram_async_roce_enabled_from_env() noexcept {
    static const bool enabled = parse_engram_async_roce_str(
        std::getenv("DS41_ENGRAM_ASYNC_ROCE"));
    return enabled;
}

// Pass 25A: Compact 268 B Raw MXFP8+UE8M0 Decode Hypercube AllGather + GPU Dequant (M <= 96, W = 4).
// Replaces dense BF16 hypercube_gather_disjoint_bf16 (75% zeros, 384 KiB @ M=32) with compact
// owned-only 268 B entries (~51 KiB/rank @ M=32 = 5-7.5x less RoCE wire, zero 384 KiB memset/OR,
// 1.94x smaller H2D, 0-ULP bit-identical GPU dequant!).
inline bool parse_engram_decode_compact_roce_str(const char* v) noexcept {
    if (!v || !*v) return true; // Default ON in Pass 25A (0-ULP, BINV=1)
    if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
        ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F'))) {
        return false;
    }
    return true;
}

inline bool engram_decode_compact_roce_enabled_from_env() noexcept {
    static const bool enabled = parse_engram_decode_compact_roce_str(
        std::getenv("DS41_ENGRAM_DECODE_COMPACT_ROCE"));
    return enabled;
}

// Pass 25A: Pin Engram L1/L14 background prefetch threads to dedicated Cortex-X925 P-cores
// (CPUs 7 & 8 on GB10, avoiding main engine CPU 5 and ring proxy CPU 6).
inline bool parse_engram_pf_pin_str(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
        ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F'))) {
        return false;
    }
    return true;
}

inline bool engram_pf_pin_enabled_from_env() noexcept {
    static const bool enabled = parse_engram_pf_pin_str(
        std::getenv("DS41_ENGRAM_PF_PIN"));
    return enabled;
}

// Pass 25A: Cap speculative draft-prefetch depth on high-concurrency multi-user batches so
// background NVMe reads never flood the SSD with depths that PB-B18 prunes away.
inline constexpr int select_draft_pf_k_cap(int B, int K) noexcept {
    if (B <= 0 || K <= 0) return 0;
    if (B >= 12) return (K < 2) ? K : 2;
    if (B >= 6)  return (K < 3) ? K : 3;
    return K;
}

// The two switches below take one digit in range. Anything else, "0" included, leaves the shipped path on.
inline int parse_small_opt_in(const char* v, int max) noexcept {
    return v && v[0] >= '1' && v[0] <= '0' + max && v[1] == '\0' ? v[0] - '0' : 0;
}

// DS41_ENGRAM_DRAFT_PF_INFLIGHT=1..4: layer 1 draft reads that may be in flight at the same time.
// 0, the default: the worker waits for each read before it looks for the next drafted token.
inline constexpr int kMaxDraftPfInflight = 4;
inline int parse_draft_pf_inflight(const char* v) noexcept { return parse_small_opt_in(v, kMaxDraftPfInflight); }

// DS41_ENGRAM_DRAFT_PF_DEPTH=1..8: read ahead up to this many drafted tokens per stream, also with 6 or
// more streams. 0, the default: the caps above, which date from drafts of 2-3 tokens at C=8-16. Blocks
// of up to 7 tokens (8 at C=1) ship today. A value never lowers a cap.
inline constexpr int kMaxDraftPfDepth = 8;
inline int parse_draft_pf_depth(const char* v) noexcept { return parse_small_opt_in(v, kMaxDraftPfDepth); }

// Most rows one draft may put into the step cache, root tokens included: 9/16 of its slots. That is
// 16 streams x (1 + 8) tokens on three ranks. With kStepCacheDeepProbe every one of them finds a slot;
// a search of kStepCacheMaxProbe slots would turn about one row in 1,000 away at that load.
inline constexpr int kDraftPfMaxRows = static_cast<int>(kStepCacheCapacity) * 9 / 16;

// Engram rows of one token that a rank owns: 8 with three ranks, 6 with four. Shards split by row range
// instead of by head reach this only on average, which the free 7/16 of the cache covers.
inline constexpr int draft_pf_rows_per_token(int world) noexcept {
    constexpr int kRows = (ds41::kEngramMaxNgram - 1) * ds41::kEngramHeads;
    return world > 1 ? (kRows + world - 1) / world : kRows;
}

inline constexpr int select_draft_pf_k_cap(int B, int K, int want, int world) noexcept {
    const int base = select_draft_pf_k_cap(B, K);
    if (want <= 0 || base <= 0 || B > kMaxDraftBatch) return base;
    int cap = K < want ? K : want;
    const int fit = kDraftPfMaxRows / (B * draft_pf_rows_per_token(world)) - 1; // the root takes one
    if (cap > fit) cap = fit;
    return cap > base ? cap : base;
}

inline bool write_decode_compact_entry(
    uint8_t* dst268,
    uint32_t out_idx,
    const uint8_t* raw264
) noexcept {
    if (!dst268 || !raw264) return false;
    std::memcpy(dst268, &out_idx, sizeof(out_idx));
    std::memcpy(dst268 + kDecodeCompactHdrBytes, raw264, kRawRowBytes);
    return true;
}

inline bool read_decode_compact_entry_idx(
    const uint8_t* src268,
    uint32_t max_rows,
    uint32_t& out_idx
) noexcept {
    if (!src268) return false;
    uint32_t idx = 0u;
    std::memcpy(&idx, src268, sizeof(idx));
    if (idx >= max_rows) return false;
    out_idx = idx;
    return true;
}

// 64B-aligned GPU->CPU pinned mapped mailbox (`cudaHostAllocMapped` on GPU).
// Host writes (step_gen, B, K, published_steps=0) before launching DSpark;
// GPU writes tokens[j * B + bi], executes `__threadfence_system()`, and
// releases `published_steps = j + 1`.
struct alignas(64) DsparkStreamMailbox {
    uint64_t step_gen;
    int32_t  B;
    int32_t  K;
    uint32_t published_steps; // written by GPU with sys release, read by CPU with acquire
    uint32_t pad0;
    uint64_t pad1[5];         // keep tokens[] on its own 64B cache line
    int32_t  tokens[kMaxDraftDepth * kMaxDraftBatch];
    int32_t  alt_tokens[kMaxDraftDepth * kMaxDraftBatch];  // F=1 fork candidate (or -1)
    int32_t  alt2_tokens[kMaxDraftDepth * kMaxDraftBatch]; // F=2 fork candidate (or -1)

    inline void arm_host(uint64_t gen, int32_t b, int32_t k) noexcept {
        step_gen = gen;
        B = b;
        K = k;
        __atomic_store_n(&published_steps, 0u, __ATOMIC_RELEASE);
    }

    inline uint32_t load_published_acquire() const noexcept {
        return __atomic_load_n(&published_steps, __ATOMIC_ACQUIRE);
    }

    // Host-side simulation helper for unit testing without CUDA
    inline void publish_step_host(int32_t j, const int32_t* step_toks, int32_t b) noexcept {
        if (j < 0 || j >= kMaxDraftDepth || b <= 0 || b > kMaxDraftBatch || !step_toks) return;
        for (int32_t bi = 0; bi < b; ++bi) {
            const size_t idx = static_cast<size_t>(j) * static_cast<size_t>(b) + static_cast<size_t>(bi);
            tokens[idx] = step_toks[bi];
            alt_tokens[idx] = -1;
            alt2_tokens[idx] = -1;
        }
        __atomic_store_n(&published_steps, static_cast<uint32_t>(j + 1), __ATOMIC_RELEASE);
    }
};
static_assert(sizeof(DsparkStreamMailbox) % 64u == 0u, "DsparkStreamMailbox must be 64B aligned");

// C1 only. The caller acquired [first, end) and built the corresponding
// primary windows. Siblings replace just the current token. Keep indices
// into the primary prefix since appending to it may reallocate the vector.
inline void stage_c1_forks(const DsparkStreamMailbox& mb, int first, int end,
                           std::vector<int64_t>& primary, std::vector<int64_t>& deferred,
                           bool coalesce) {
    auto& dst = coalesce ? primary : deferred;
    for (int d = first; d < end && d <= 1; ++d) {
        const size_t i = size_t(d - first) * 4u;
        const int32_t a = mb.alt_tokens[d], b = mb.alt2_tokens[d];
        auto append = [&](int32_t token) {
            // A malformed hint must not invalidate the primary hash batch.
            if (token >= 0 && token != primary[i] && (!coalesce || token < kVocabSize))
                dst.insert(dst.end(), {token, primary[i + 1], primary[i + 2], primary[i + 3]});
        };
        append(a);
        if (b != a) append(b);
    }
}

inline uint64_t mix_gid_key(uint16_t layer_id, uint64_t gid) noexcept {
    uint64_t x = gid ^ (static_cast<uint64_t>(layer_id) * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

// O(1)-reset generation-stamped open-addressed raw-row cache for a single decode step.
// Single-writer (L1 draft prefetch thread), single-reader (L1 batch prefetch thread after
// draft prefetch joins) -> zero lock contention!
class StepPrefetchCache {
public:
    StepPrefetchCache() : slots_(kStepCacheCapacity) {}

    void begin_step() noexcept {
        if (++gen_ == 0u) {
            for (auto& s : slots_) s.gen = 0u;
            gen_ = 1u;
        }
        entry_count_ = 0u;
    }

    void clear() noexcept {
        entry_count_ = 0u;
        if (++gen_ == 0u) {
            for (auto& s : slots_) s.gen = 0u;
            gen_ = 1u;
        }
    }

    // Longest search for a row, or for a free slot for it. A search ends at the first free slot anyway.
    void set_max_probe(size_t n) noexcept { max_probe_ = n < kStepCacheCapacity ? n : kStepCacheCapacity; }

    bool has_entries() const noexcept { return entry_count_ > 0u; }
    size_t size() const noexcept { return entry_count_; }

    bool contains(uint16_t layer_id, uint64_t gid) const noexcept {
        if (entry_count_ == 0u) return false;
        const size_t mask = kStepCacheCapacity - 1u;
        const size_t base = static_cast<size_t>(mix_gid_key(layer_id, gid)) & mask;
        for (size_t p = 0u; p < max_probe_; ++p) {
            const Slot& s = slots_[(base + p) & mask];
            if (s.gen != gen_) return false;
            if (s.layer_id == layer_id && s.gid == gid) return true;
        }
        return false;
    }

    bool lookup(uint16_t layer_id, uint64_t gid, uint8_t* dst264) const noexcept {
        if (entry_count_ == 0u || !dst264) return false;
        const size_t mask = kStepCacheCapacity - 1u;
        const size_t base = static_cast<size_t>(mix_gid_key(layer_id, gid)) & mask;
        for (size_t p = 0u; p < max_probe_; ++p) {
            const Slot& s = slots_[(base + p) & mask];
            if (s.gen != gen_) return false;
            if (s.layer_id == layer_id && s.gid == gid) {
                std::memcpy(dst264, s.raw, kRawRowBytes);
                return true;
            }
        }
        return false;
    }

    bool insert(uint16_t layer_id, uint64_t gid, const uint8_t* raw264) noexcept {
        if (!raw264) return false;
        const size_t mask = kStepCacheCapacity - 1u;
        const size_t base = static_cast<size_t>(mix_gid_key(layer_id, gid)) & mask;
        for (size_t p = 0u; p < max_probe_; ++p) {
            Slot& s = slots_[(base + p) & mask];
            if (s.gen != gen_) {
                s.gen = gen_;
                s.layer_id = layer_id;
                s.gid = gid;
                std::memcpy(s.raw, raw264, kRawRowBytes);
                ++entry_count_;
                return true;
            }
            if (s.layer_id == layer_id && s.gid == gid) {
                return true; // already cached in current step
            }
        }
        return false;
    }

private:
    struct Slot {
        uint64_t gid      = 0u;
        uint32_t gen      = 0u;
        uint16_t layer_id = 0u;
        uint16_t pad      = 0u;
        uint8_t  raw[kRawRowBytes]{};
    };

    std::vector<Slot> slots_;
    uint32_t gen_ = 0u;
    size_t entry_count_ = 0u;
    size_t max_probe_ = kStepCacheMaxProbe;
};

// Build exact 4-token n-gram window `[t_p, t_{p-1}, t_{p-2}, t_{p-3}]` matching
// `ExternalEngramStore::snapshot_toks4()` bit-identically:
//   - `hist3` holds `[hist[base_pos - 1], hist[base_pos - 2], hist[base_pos - 3]]`
//     (with `ds41::kEngramPadTokenId` where `base_pos - sh < 0`).
//   - `depth = -1` builds the window for `cur_tok` at `base_pos`.
//   - `depth = j >= 0` builds the window for `draft_toks[j]` at `base_pos + 1 + j`,
//     where `draft_toks[0..j]` holds the slot's draft tokens at stride `stride` (i.e.
//     `draft_toks[d * stride + bi]` or contiguous when `stride == 1`).
inline void build_incremental_toks4(
    const int64_t hist3[3],
    int32_t cur_tok,
    const int32_t* draft_toks,
    int32_t stride,
    int32_t bi,
    int32_t depth,
    int64_t out_toks4[4],
    bool mask_vision_boundary = false
) noexcept {
    auto tok_at_rel = [&](int32_t rel_d) noexcept -> int64_t {
        // rel_d >= 0 => draft_toks[rel_d]
        // rel_d == -1 => cur_tok (at base_pos)
        // rel_d == -2 => hist3[0] (at base_pos - 1)
        // rel_d == -3 => hist3[1] (at base_pos - 2)
        // rel_d == -4 => hist3[2] (at base_pos - 3)
        if (rel_d >= 0) {
            return draft_toks
                ? static_cast<int64_t>(draft_toks[static_cast<size_t>(rel_d) * static_cast<size_t>(stride) + static_cast<size_t>(bi)])
                : static_cast<int64_t>(ds41::kEngramPadTokenId);
        }
        if (rel_d == -1) return static_cast<int64_t>(cur_tok);
        const int32_t h_idx = (-rel_d) - 2; // 0, 1, 2
        if (h_idx >= 0 && h_idx < 3) return hist3[h_idx];
        return static_cast<int64_t>(ds41::kEngramPadTokenId);
    };
    out_toks4[0] = tok_at_rel(depth);
    out_toks4[1] = ds41::kEngramPadTokenId;
    out_toks4[2] = ds41::kEngramPadTokenId;
    out_toks4[3] = ds41::kEngramPadTokenId;
    if (!mask_vision_boundary || out_toks4[0] != static_cast<int64_t>(ds41::kImageTokenId)) {
        for (int32_t sh = 1; sh < 4; ++sh) {
            const int64_t tv = tok_at_rel(depth - sh);
            if (mask_vision_boundary && tv == static_cast<int64_t>(ds41::kImageTokenId)) break;
            out_toks4[sh] = tv;
        }
    }
}

} // namespace ds41::engram_dpf
