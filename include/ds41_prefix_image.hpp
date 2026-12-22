#pragma once
// ============================================================================
// include/ds41_prefix_image.hpp — prefix reuse across image and text requests
// (`DS41_PREFIX_XMODAL`, default 1; 0 = image requests never read or leave a cached prefix).
//
// Token IDs do not identify an image: every image row carries the same placeholder token. Each
// slot therefore keeps its image spans (position, length, grid, source identity) next to its
// token history, and a donor is reused only up to reuse_cap():
//
//   1. Image identity. Reuse ends before the first image that differs on either side (added,
//      removed, moved, replaced by other bytes under the same placeholder tokens).
//   2. Chunk class. A prefill chunk with at least one image row (a "vision chunk") never runs the
//      dual-microbatch ping-pong path (29_decode_forward.cuh: `pp_layers_ok = !vis_chunk_active_`),
//      so its TEXT rows also run in another dispatch class than in a text chunk. Level-2 resume
//      and the checkpoint gate only pair rows of one class (ds41_prefix_resume.hpp), so reuse
//      also ends at the first cold chunk that is a vision chunk for one of the two prompts and
//      not for the other. This cap is dropped only where ping-pong cannot run at all (GLP steers
//      an encoder layer): then both kinds of chunk run the same single-batch SP kernels.
//
// What else depends on images in forward_tokens, and why rows below the cap are unaffected:
//   - bias_vl is selected per row from the row mask (12_moe_router_csr.cuh); with an inactive
//     mask a row reads gate.bias. In SP chunks both variants launch rt_router_topk6_canonical_kernel.
//   - The Engram gate skips masked rows only (09_engram_csa2_kv.cuh); the 4-gram lookback stops at
//     placeholder tokens, which are token history, equal for equal prefixes.
//   - The CED tail (M <= 128, no SP) uses another top-6 kernel in a vision chunk. These rows are
//     always recomputed; the replay runs them in the cold chunk's class (below).
//
// Recomputed rows: a replay or continuation chunk must run in the class of the cold chunk that
// holds its rows. If the image of that cold chunk lies entirely in the reused prefix, rank 0 sets
// kFwdFlagVisionClass and every rank runs the chunk as a vision chunk with an all-zero row mask.
//
// Comparing image marks next to token IDs and capping reuse before the first mismatch on either
// side follows dsgb10 733c069 (Jason, @jasonchen18616; MIT); this is an independent implementation
// for this engine's checkpoint/cone-resume planner. Pure C++17, host-tested
// (tests/test_prefix_image_host.cpp).
// ============================================================================

#include "ds41_prefix_resume.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::prefix_image {

using SourceId = std::array<uint8_t, 32>;

// One image span of a prompt, in prompt order. An all-zero id means "unknown source": such an
// image never equals any other image, itself included.
struct ImageMark {
    int32_t  start   = 0;
    int32_t  len     = 0;
    uint32_t n_vit_h = 0u;
    uint32_t n_vit_w = 0u;
    SourceId id{};

    int32_t end() const noexcept { return start + len; }
};
using Marks = std::vector<ImageMark>;

inline bool known_id(const SourceId& id) noexcept {
    for (uint8_t b : id) if (b != 0u) return true;
    return false;
}

inline bool same_image(const ImageMark& a, const ImageMark& b) noexcept {
    return a.start == b.start && a.len == b.len && a.n_vit_h == b.n_vit_h && a.n_vit_w == b.n_vit_w &&
           known_id(a.id) && a.id == b.id;
}

inline bool enabled_from_env() noexcept {
    const char* e = std::getenv("DS41_PREFIX_XMODAL");
    if (!e || !*e) return true;
    return std::strcmp(e, "0") != 0;
}

// True if an image overlaps positions [lo, hi).
inline bool overlaps(const Marks& m, int64_t lo, int64_t hi) noexcept {
    for (const ImageMark& i : m) {
        if (i.start >= hi) break; // sorted by start
        if (i.end() > lo) return true;
    }
    return false;
}

// Is cold chunk k (positions [kC, (k+1)C)) of the prompt with images `m` a vision chunk?
inline bool cold_chunk_is_vision(const Marks& m, int32_t k, int32_t chunk) noexcept {
    const int64_t lo = static_cast<int64_t>(k) * chunk;
    return overlaps(m, lo, lo + chunk);
}

// Class of the cold chunk that holds position `pos`.
inline bool vision_class_at(const Marks& m, int32_t pos, int32_t chunk) noexcept {
    return !m.empty() && pos >= 0 && chunk > 0 && cold_chunk_is_vision(m, pos / chunk, chunk);
}

// First position where the image lists put different images, limited to `common`.
inline int32_t image_match_cap(const Marks& donor, const Marks& prompt, int32_t common) noexcept {
    const size_t n = std::max(donor.size(), prompt.size());
    for (size_t i = 0; i < n; ++i) {
        const bool d = i < donor.size() && donor[i].start < common;
        const bool p = i < prompt.size() && prompt[i].start < common;
        if (!d && !p) break;
        if (d && p && same_image(donor[i], prompt[i])) continue;
        int32_t at = common;
        if (d) at = std::min(at, donor[i].start);
        if (p) at = std::min(at, prompt[i].start);
        return std::max(0, at);
    }
    return common;
}

enum class Cap : uint8_t { kNone = 0, kImage = 1, kVisionClass = 2 };

inline const char* cap_name(Cap c) noexcept {
    switch (c) {
        case Cap::kImage: return "image_mismatch";
        case Cap::kVisionClass: return "vision_chunk_class";
        default: return "none";
    }
}

struct ReuseCap {
    int32_t cap = 0;        // donor rows [0, cap) equal the cold rows of the new prompt
    Cap     reason = Cap::kNone;
};

// `common`: token LCP of donor and prompt. `class_matters`: an image row changes the dispatch of
// the other rows of its chunk (Ds41Tp4Runtime::vision_chunk_changes_dispatch()).
inline ReuseCap reuse_cap(const Marks& donor, const Marks& prompt, int32_t common, int32_t chunk,
                          bool class_matters) noexcept {
    ReuseCap r{std::max(0, common), Cap::kNone};
    if (donor.empty() && prompt.empty()) return r;
    const int32_t img = image_match_cap(donor, prompt, r.cap);
    if (img < r.cap) r = {img, Cap::kImage};
    if (!class_matters || chunk <= 0) return r;
    for (int32_t k = 0; static_cast<int64_t>(k) * chunk < r.cap; ++k) {
        if (cold_chunk_is_vision(donor, k, chunk) != cold_chunk_is_vision(prompt, k, chunk)) {
            return {k * chunk, Cap::kVisionClass};
        }
    }
    return r;
}

// Do all cold chunks that overlap [lo, hi) have one class? Only then can one chunk recompute them.
inline bool uniform_class(const Marks& m, int32_t lo, int32_t hi, int32_t chunk) noexcept {
    if (m.empty() || hi <= lo || chunk <= 0) return true;
    const bool v = cold_chunk_is_vision(m, lo / chunk, chunk);
    for (int32_t k = lo / chunk + 1; k <= (hi - 1) / chunk; ++k) {
        if (cold_chunk_is_vision(m, k, chunk) != v) return false;
    }
    return true;
}

// Continuation [hit, P) split as first, then min(rest, C): every chunk inside one class.
inline bool continuation_uniform(const Marks& m, int32_t hit, int32_t prompt_len, int32_t first,
                                 int32_t chunk) noexcept {
    const int32_t c = prefix_resume::long_lane_chunk(chunk);
    if (first <= 0 || c <= 0) return false;
    for (int32_t pos = hit, n = first; pos < prompt_len; pos += n, n = c) {
        n = std::min(n, prompt_len - pos);
        if (!uniform_class(m, pos, pos + n, c)) return false;
    }
    return true;
}

// checkpoint_gate() for a prompt with images. The caller has already checked reuse_cap() >= hit.
// Adds the class rule to every continuation chunk, and one more split: a first chunk that ends on
// the next cold chunk boundary, after which every chunk is the cold run's own chunk.
// Without images this is exactly checkpoint_gate().
inline prefix_resume::CkptGateResult checkpoint_gate(int32_t ckpt_id, int32_t hit, int32_t prompt_len,
                                                     int32_t chunk, const prefix_resume::Provenance& prov,
                                                     const prefix_resume::DispatchThresholds& th,
                                                     const Marks& prompt_marks,
                                                     bool micro_cont_enabled = false) noexcept {
    namespace pr = prefix_resume;
    // Micro-continuations are text-only: vision chunks have their own dispatch.
    pr::CkptGateResult r = pr::checkpoint_gate(ckpt_id, hit, prompt_len, chunk, prov, th,
                                               micro_cont_enabled && prompt_marks.empty());
    if (prompt_marks.empty() || hit == prompt_len) return r;
    if (!r.allowed() && r.verdict != pr::CkptGate::kContinuationClass) return r;
    const uint32_t cls = pr::dispatch_class(chunk, th);
    const int32_t c = pr::long_lane_chunk(chunk);
    const int32_t rows = prompt_len - hit;
    const int32_t n = (rows + c - 1) / c;
    const int32_t cands[3] = {rows - (n - 1) * c, (rows + n - 1) / n, std::min(rows, c - hit % c)};
    for (int32_t f : cands) {
        if (pr::continuation_chunks_in_class(rows, f, chunk, cls, th) &&
            continuation_uniform(prompt_marks, hit, prompt_len, f, chunk)) {
            r.verdict = pr::CkptGate::kAllow;
            r.first_chunk = f;
            return r;
        }
    }
    r.verdict = pr::CkptGate::kContinuationClass;
    r.first_chunk = 0;
    return r;
}

// Does a vision chunk run other kernels than a text chunk? A vision chunk never takes ping-pong; a
// text chunk does unless some layer of [start, end) blocks it (a steered layer, see
// glp::glp_layer_blocks_pingpong). Must use the predicate forward_tokens uses to select ping-pong.
template <typename BlocksPingpong>
constexpr bool vision_changes_dispatch(int start, int end, BlocksPingpong blocks) {
    for (int L = start; L < end; ++L) {
        if (blocks(L)) return false;
    }
    return true;
}

// Class of the chunk [lo, hi) that the engine is about to prefill. A chunk with image rows is a
// vision chunk by itself; `replay` (the request reused a prefix) adds the class of the cold chunk.
inline bool chunk_vision_class(const Marks& m, int32_t lo, int32_t hi, int32_t chunk, bool replay) noexcept {
    if (m.empty()) return false;
    if (overlaps(m, lo, hi)) return true;
    return replay && hi - lo > prefix_resume::kBinvSmallMaxM &&
           vision_class_at(m, lo, prefix_resume::long_lane_chunk(chunk));
}

} // namespace ds41::prefix_image
