#pragma once
// include/ds41_l20_boundary_ckpt.hpp — L20 Encoder/Decoder Boundary Checkpoint geometry,
// fail-closed provenance planner, and bounded LRU pool (0-ULP cold-identical continuation).
//
// Captures the exact sharded residual frontier right after Layer 20's compressed KV/index write
// and immediately before the Layer 20 exact-CED lightcone crop (`kTailRows = 2541`), together with
// encoder SWA-128 rings (L0..L19) and 2:1 carries (L2, L8, L14).
//
// On an exact full-chunk prefix extension `P_new = P_ckpt + N` (`N >= 1`), restoring this
// frontier skips 100% of L0..L19 encoder replay:
//   - N >= 2541: 0 layers replayed for Chunk k (exact CED has 0 surviving rows); proceed
//     directly to Chunk k+1 (`[P_ckpt, P_new)`).
//   - 1 <= N < 2541: execute ONLY L20..L39 of Chunk k on the exact cold surviving slice
//     (`2541 - N` rows) with the exact cold row counts, SP/Cyclic-4 layout, and GLP fold state,
//     then execute Chunk k+1 normally.

#include "ds41_config.h"
#include "ds41_prefix_resume.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <list>
#include <unordered_map>
#include <utility>

namespace ds41::l20_boundary {

inline constexpr int32_t kNumEncoderLayers = 20;
inline constexpr int32_t kTailRows         = ds41::prefix_resume::kCedExactTrapRows; // 2541
inline constexpr int32_t kDefaultMaxSlots  = 8;
inline constexpr int32_t kMaxAllowedSlots  = 32;

inline constexpr size_t kH4RowBytes =
    static_cast<size_t>(ds41::kHcMult) * static_cast<size_t>(ds41::kHiddenSize) * sizeof(uint16_t);
inline constexpr size_t kPreMixRowBytes =
    static_cast<size_t>(ds41::kHcMult) * sizeof(float);
inline constexpr size_t kEncRingElems =
    static_cast<size_t>(kNumEncoderLayers) * static_cast<size_t>(ds41::kSwaWindow) * static_cast<size_t>(ds41::kHeadDim);
inline constexpr size_t kEncRingBytes = kEncRingElems * sizeof(uint16_t);
inline constexpr size_t kCarryElems   = static_cast<size_t>(3 * ds41::kHeadDim);
inline constexpr size_t kCarryBytes   = kCarryElems * sizeof(float) * 2u + 3u * sizeof(int32_t);

// Opt-in feature flag (default OFF = 0 until live 4-node TP4 qualification passes).
inline bool env_l20_boundary_ckpt_enabled() noexcept {
    const char* e = std::getenv("DS41_L20_BOUNDARY_CKPT");
    return (e && e[0] != '\0') ? (std::atoi(e) != 0) : false;
}

inline int32_t env_l20_boundary_max_slots() noexcept {
    const char* e = std::getenv("DS41_L20_BOUNDARY_SLOTS");
    if (!e || e[0] == '\0') return kDefaultMaxSlots;
    const int32_t v = std::atoi(e);
    return std::max<int32_t>(1, std::min<int32_t>(kMaxAllowedSlots, v));
}

// Exact per-rank slice of `[chunk_M - tail_rows, chunk_M)` inside AB-SP sharded `d_h4_a_` / `d_pre_mix_a_`.
// For standard C=8192 and C=16384 Mode 1/4 splits, `chunk_M - 2541 > Ma`, so `a_cnt == 0` on all ranks
// and all 2,541 rows live strictly inside Half B (`[Ma, chunk_M)`). Both halves are represented so any
// valid split (including `Mb < tail_rows`) is handled identically without special cases.
struct L20TailSlice {
    int32_t chunk_M      = 0;
    int32_t Ma           = 0;
    int32_t Mb           = 0;
    int32_t tail_start   = 0; // chunk_M - tail_rows
    int32_t tail_rows    = 0;
    int32_t rank         = 0;
    int32_t world_size   = 4;
    // Half A global chunk row interval [a_g0, a_g1) owned by this rank inside [tail_start, Ma)
    int32_t a_g0         = 0;
    int32_t a_cnt        = 0;
    // Half B global chunk row interval [b_g0, b_g1) owned by this rank inside [max(tail_start, Ma), chunk_M)
    int32_t b_g0         = 0;
    int32_t b_cnt        = 0;
    bool    ok           = false;

    static L20TailSlice compute(
        int32_t chunk_M_in,
        int32_t Ma_in,
        int32_t Mb_in,
        int32_t rank_in,
        int32_t world_size_in = 4,
        int32_t tail_rows_in  = kTailRows
    ) noexcept {
        L20TailSlice s{};
        if (world_size_in <= 0 || rank_in < 0 || rank_in >= world_size_in) return s;
        if (chunk_M_in < tail_rows_in || tail_rows_in <= 0) return s;
        if (Ma_in <= 0 || Mb_in <= 0 || Ma_in + Mb_in != chunk_M_in) return s;

        s.chunk_M    = chunk_M_in;
        s.Ma         = Ma_in;
        s.Mb         = Mb_in;
        s.tail_rows  = tail_rows_in;
        s.tail_start = chunk_M_in - tail_rows_in;
        s.rank       = rank_in;
        s.world_size = world_size_in;

        const int32_t ma_stride = (Ma_in + world_size_in - 1) / world_size_in;
        const int32_t ma_lo     = rank_in * ma_stride;
        const int32_t ma_hi     = std::min(Ma_in, ma_lo + ma_stride);
        if (ma_hi > ma_lo) {
            const int32_t g0 = std::max(s.tail_start, ma_lo);
            const int32_t g1 = ma_hi;
            if (g1 > g0) {
                s.a_g0  = g0;
                s.a_cnt = g1 - g0;
            }
        }

        const int32_t mb_stride = (Mb_in + world_size_in - 1) / world_size_in;
        const int32_t mb_lo     = Ma_in + rank_in * mb_stride;
        const int32_t mb_hi     = std::min(chunk_M_in, mb_lo + mb_stride);
        if (mb_hi > mb_lo) {
            const int32_t g0 = std::max(s.tail_start, mb_lo);
            const int32_t g1 = mb_hi;
            if (g1 > g0) {
                s.b_g0  = g0;
                s.b_cnt = g1 - g0;
            }
        }

        s.ok = true;
        return s;
    }

    int32_t total_rows() const noexcept { return a_cnt + b_cnt; }
    size_t  h4_bytes() const noexcept { return static_cast<size_t>(total_rows()) * kH4RowBytes; }
    size_t  pre_mix_bytes() const noexcept { return static_cast<size_t>(total_rows()) * kPreMixRowBytes; }
    size_t  total_rank_bytes() const noexcept {
        return ok ? (h4_bytes() + pre_mix_bytes() + kEncRingBytes + kCarryBytes) : 0u;
    }
};

struct L20BoundaryProvenance {
    int32_t  p_ckpt            = 0;     // Exact prompt position at chunk end (e.g. 16384, 32768)
    int32_t  chunk_M           = 0;     // Full chunk size C (e.g. 16384 or 8192)
    int32_t  Ma                = 0;     // Ping-pong Half A rows
    int32_t  Mb                = 0;     // Ping-pong Half B rows
    int32_t  pp_mode           = 0;     // PingPongMode enum value (must be non-zero ping-pong)
    int32_t  rank              = 0;
    int32_t  world_size        = 4;
    uint64_t prefix_hash       = 0ULL;  // Non-zero exact token-prefix hash for [0, p_ckpt)
    bool     ced_exact_trim    = false; // Exact 2541-row CED trim must be active
    bool     p21b_mhc_on       = false; // Effective DS41_PREFILL_MHC_P21B dispatch
    bool     p21b_pipe_on      = false; // Effective DS41_PREFILL_MHC_PIPE dispatch
    bool     glp_l20_folded    = false; // Whether direction[19] fold was applied before L20 KV write
    bool     prompt_has_vision = false; // Prompt-wide vision exclusion (fail-closed)
    uint64_t glp_namespace_id  = 0ULL;
    std::array<int32_t, ds41::kNumKvSources> comp_len{};
    bool     valid             = false;
};

enum class L20GateVerdict : uint8_t {
    kAllow              = 0,
    kInvalidSnapshot    = 1,
    kVisionDisallowed   = 2,
    kPrefixTooShort     = 3,
    kNotExtension       = 4,
    kUnalignedBoundary  = 5,
    kLayoutMismatch     = 6,
    kGlpMismatch        = 7,
    kExactCedRequired   = 8,
    kPrefixHashMismatch = 9,
    kDispatchMismatch   = 10,
};

struct L20BoundaryPlan {
    L20GateVerdict verdict              = L20GateVerdict::kInvalidSnapshot;
    int32_t        p_ckpt               = 0;
    int32_t        new_tokens           = 0; // P_new - p_ckpt
    int32_t        surv_l20_rows        = 0; // max(0, 2541 - new_tokens)
    bool           skip_chunk_k_decoder = false;
    bool           allowed() const noexcept { return verdict == L20GateVerdict::kAllow; }
};

struct L20ResumeQuery {
    int32_t  prompt_len        = 0;
    int32_t  lcp               = 0;
    int32_t  chunk_M           = 0;
    int32_t  Ma                = 0;
    int32_t  Mb                = 0;
    int32_t  pp_mode           = 0;
    uint64_t prefix_hash       = 0ULL;
    bool     ced_exact_trim    = false;
    bool     p21b_mhc_on       = false;
    bool     p21b_pipe_on      = false;
    bool     glp_l20_folded    = false;
    bool     prompt_has_vision = false;
    uint64_t glp_namespace_id  = 0ULL;
};

// Fail-closed pre-mutation gate: returns kAllow only when EVERY exact-CED, prefix identity,
// prompt-wide non-vision, boundary, A/B layout, P21B/PIPE dispatch, and GLP invariant matches.
inline L20BoundaryPlan plan_l20_boundary_resume(
    const L20BoundaryProvenance& snap,
    const L20ResumeQuery& q
) noexcept {
    L20BoundaryPlan p{};
    if (!snap.valid || snap.p_ckpt <= 0 || snap.chunk_M < kTailRows ||
        snap.Ma <= 0 || snap.Mb <= 0 || snap.Ma + snap.Mb != snap.chunk_M || snap.pp_mode == 0 ||
        snap.prefix_hash == 0ULL) {
        p.verdict = L20GateVerdict::kInvalidSnapshot;
        return p;
    }
    if (!snap.ced_exact_trim || !q.ced_exact_trim) {
        p.verdict = L20GateVerdict::kExactCedRequired;
        return p;
    }
    if (snap.prompt_has_vision || q.prompt_has_vision) {
        p.verdict = L20GateVerdict::kVisionDisallowed;
        return p;
    }
    if (q.prefix_hash == 0ULL || q.prefix_hash != snap.prefix_hash) {
        p.verdict = L20GateVerdict::kPrefixHashMismatch;
        return p;
    }
    if (q.lcp < snap.p_ckpt) {
        p.verdict = L20GateVerdict::kPrefixTooShort;
        return p;
    }
    if (q.prompt_len <= snap.p_ckpt) {
        p.verdict = L20GateVerdict::kNotExtension;
        return p;
    }
    if (q.chunk_M != snap.chunk_M || (snap.p_ckpt % snap.chunk_M) != 0) {
        p.verdict = L20GateVerdict::kUnalignedBoundary;
        return p;
    }
    if (q.Ma != snap.Ma || q.Mb != snap.Mb || q.pp_mode != snap.pp_mode) {
        p.verdict = L20GateVerdict::kLayoutMismatch;
        return p;
    }
    if (q.p21b_mhc_on != snap.p21b_mhc_on || q.p21b_pipe_on != snap.p21b_pipe_on) {
        p.verdict = L20GateVerdict::kDispatchMismatch;
        return p;
    }
    if (q.glp_l20_folded != snap.glp_l20_folded || q.glp_namespace_id != snap.glp_namespace_id) {
        p.verdict = L20GateVerdict::kGlpMismatch;
        return p;
    }
    for (int src = 0; src < ds41::kNumKvSources; ++src) {
        if (snap.comp_len[static_cast<size_t>(src)] != snap.p_ckpt / ds41::kKvCompressRatios[src]) {
            p.verdict = L20GateVerdict::kInvalidSnapshot;
            return p;
        }
    }

    p.verdict              = L20GateVerdict::kAllow;
    p.p_ckpt               = snap.p_ckpt;
    p.new_tokens           = q.prompt_len - snap.p_ckpt;
    p.surv_l20_rows        = std::max<int32_t>(0, kTailRows - p.new_tokens);
    p.skip_chunk_k_decoder = (p.surv_l20_rows == 0);
    return p;
}

// Bounded O(1) LRU pool for L20 frontier snapshots, enforcing BOTH entry count and byte caps.
// Non-copyable so list iterators stored in `index_` can never alias another pool.
template <typename SnapshotT>
class L20BoundaryPool {
public:
    struct Key {
        uint64_t prefix_hash = 0ULL;
        int32_t  p_ckpt      = 0;
        bool operator==(const Key& o) const noexcept {
            return prefix_hash == o.prefix_hash && p_ckpt == o.p_ckpt;
        }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            return static_cast<size_t>(k.prefix_hash ^ (static_cast<uint64_t>(static_cast<uint32_t>(k.p_ckpt)) * 0x9e3779b97f4a7c15ULL));
        }
    };

    L20BoundaryPool(size_t max_entries = kDefaultMaxSlots, size_t max_bytes = 512ULL * 1024ULL * 1024ULL) noexcept
        : max_entries_(std::max<size_t>(1u, max_entries)), max_bytes_(max_bytes) {}

    L20BoundaryPool(const L20BoundaryPool&) = delete;
    L20BoundaryPool& operator=(const L20BoundaryPool&) = delete;
    L20BoundaryPool(L20BoundaryPool&&) = delete;
    L20BoundaryPool& operator=(L20BoundaryPool&&) = delete;

    bool put(const Key& k, SnapshotT snap, size_t bytes) {
        if (bytes > max_bytes_) return false;
        auto it = index_.find(k);
        if (it != index_.end()) {
            total_bytes_ -= it->second->bytes;
            lru_.erase(it->second);
            index_.erase(it);
        }
        while (!lru_.empty() && (lru_.size() >= max_entries_ || total_bytes_ + bytes > max_bytes_)) {
            const Key victim = lru_.back().key;
            total_bytes_ -= lru_.back().bytes;
            index_.erase(victim);
            lru_.pop_back();
            ++evictions_;
        }
        lru_.push_front(Entry{k, std::move(snap), bytes});
        index_[k] = lru_.begin();
        total_bytes_ += bytes;
        return true;
    }

    const SnapshotT* find_touch(const Key& k) noexcept {
        auto it = index_.find(k);
        if (it == index_.end()) return nullptr;
        lru_.splice(lru_.begin(), lru_, it->second);
        return &it->second->snap;
    }

    bool erase(const Key& k) noexcept {
        auto it = index_.find(k);
        if (it == index_.end()) return false;
        total_bytes_ -= it->second->bytes;
        lru_.erase(it->second);
        index_.erase(it);
        return true;
    }

    void clear() noexcept {
        index_.clear();
        lru_.clear();
        total_bytes_ = 0u;
    }

    size_t size() const noexcept { return lru_.size(); }
    size_t total_bytes() const noexcept { return total_bytes_; }
    size_t evictions() const noexcept { return evictions_; }

private:
    struct Entry {
        Key       key;
        SnapshotT snap;
        size_t    bytes = 0u;
    };
    size_t max_entries_;
    size_t max_bytes_;
    size_t total_bytes_ = 0u;
    size_t evictions_   = 0u;
    std::list<Entry> lru_;
    std::unordered_map<Key, typename std::list<Entry>::iterator, KeyHash> index_;
};

} // namespace ds41::l20_boundary
