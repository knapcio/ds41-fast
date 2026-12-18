#pragma once
// ============================================================================
// include/ds41_prefix_cancel_park.hpp — park the slot of a CANCELLED request
// (`DS41_PREFIX_CANCEL_PARK`, default 1; 0 = reset the slot as before).
//
// Before: a cancelled request (client Esc, disconnect, idle timeout, client-side stop
// sequence) always reset its slot. A checkpoint hit had already removed the parked entry
// from the pool (adoption consumes it), so the next turn of that conversation was a full
// cold prefill, and a cancelled cold prefill left nothing behind.
//
// Now finish_request_tp4_locked asks `decide()` what the slot may keep. It keeps ONLY state
// that already met the existing exactness contract before the cancelled request touched it,
// or that the cancelled request produced with the same kernels a parked request uses:
//
//   1. Checkpoints. A checkpoint snapshot (SWA rings, 2:1 carries, taps, last hidden, DSpark
//      window) plus the compressed KV pages [0, seq_len) is exactly the state the slot held
//      when the snapshot was taken, provided nothing wrote below seq_len since then. Every
//      later write of the slot is at a position >= its seq_len at adoption (continuation
//      prefill and decode append; speculative truncation never goes below the committed
//      length), and a later adoption restores the snapshot and truncates the pages back to
//      seq_len -- the same restore the normal path does for a ckpt 0 under a ckpt 1.
//      Accepted snapshots:
//        - ckpt 0 at the request's own prompt_ckpt_len: the adopted prompt-end checkpoint
//          (status quo before the request) or the request's own prompt-end checkpoint
//          (cancel after the prompt finished: prefill-written state, same as a max_tokens=1
//          request parks);
//        - a copied (non-resident) snapshot that was still valid right after the adoption
//          and still has that length (status quo before the request).
//      NOT accepted: a new finish-end ckpt 1 at the cancel point. Its KV rows were written
//      by decode/verify, which is not what a cold prefill writes. Resident (zero-copy)
//      snapshots are invalidated at adoption and are never re-used.
//   2. Resume-only donor (no checkpoint). DS41_PREFIX_RESUME reads a donor's compressed KV
//      [0, w) with w <= Provenance::relaxed_end (level 2) or the strict chunk prefix
//      (level 1), plus its token history; rings and carries start from zero. Provenance is
//      updated only by completed prefill chunks of the right class, so a cancelled partial
//      prefill exposes exactly the chunks it finished -- the same bytes the donor of a
//      finished prompt exposes for those chunks. Planner, cone, regime and admission rules
//      are unchanged.
//
// Never parked: image requests with DS41_PREFIX_XMODAL=0, validation negative controls (resume_no_park), and a resume
// child whose write redirect is still armed (cancelled before its first replay chunk).
// Pure C++17, host-tested (tests/test_prefix_cancel_park_host.cpp).
// ============================================================================

#include "ds41_prefix_resume.hpp"
#include "ds41_spec.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::prefix_cancel_park {

// DS41_PREFIX_CANCEL_PARK: unset/empty -> on; "0" -> off.
inline bool enabled_from_env() noexcept {
    const char* e = std::getenv("DS41_PREFIX_CANCEL_PARK");
    if (!e || !*e) return true;
    return std::strcmp(e, "0") != 0;
}

struct SnapshotView {
    bool    valid    = false;
    bool    resident = false;  // zero-copy in-place snapshot (never re-used here)
    int32_t seq_len  = 0;
};

struct Inputs {
    bool    park_enabled    = false;  // DS41_PREFIX_PARK
    bool    vision_no_park  = false;  // image request with DS41_PREFIX_XMODAL=0
    bool    resume_no_park  = false;  // validation negative control
    bool    resume_enabled  = false;  // DS41_PREFIX_RESUME > 0 and BINV=1
    bool    redirect_armed  = false;  // resume child before its first replay chunk
    int32_t cur_seq         = 0;      // slot seq_len (committed positions)
    int32_t history_len     = 0;      // slot token history length
    int32_t min_prefix      = 256;    // ParkedSlotPrefixManager::min_prefix_tokens()
    int32_t prompt_ckpt_len = 0;      // ActiveReq::prompt_ckpt_len
    int32_t adopted_len[2]  = {0, 0}; // copied snapshots still valid right after adoption
    SnapshotView snap[2]{};
    ds41::prefix_resume::Provenance prov{};
};

enum class Mode : uint8_t { kReset = 0, kCheckpoints = 1, kResumeOnly = 2 };

struct Decision {
    Mode mode = Mode::kReset;
    std::vector<ds41::ParkedSlotPrefixManager::CheckpointEntry> ckpts;
    int32_t resume_horizon = 0;  // provenance end a later resume may read (0 = none)
    const char* reason = "";
    bool park() const noexcept { return mode != Mode::kReset; }
};

// Positions of the slot a resume plan could keep as donor entries.
inline int32_t resume_horizon(const ds41::prefix_resume::Provenance& p, int32_t cur_seq) noexcept {
    const int32_t h = std::max(p.relaxed_end, p.strict_end);
    return std::max<int32_t>(0, std::min(h, cur_seq));
}

// Smallest horizon a resume can ever use (lcp_candidates minimum: cone + one granule).
inline constexpr int32_t kMinResumeHorizon =
    ds41::prefix_resume::kEncoderCone + ds41::prefix_resume::kGranule;

inline Decision decide(const Inputs& in) {
    Decision d;
    if (!in.park_enabled) { d.reason = "park_off"; return d; }
    if (in.vision_no_park) { d.reason = "vision"; return d; }
    if (in.resume_no_park) { d.reason = "no_park"; return d; }
    if (in.redirect_armed) { d.reason = "redirect_armed"; return d; }
    if (in.cur_seq <= 0 || in.history_len < in.cur_seq) { d.reason = "no_state"; return d; }
    for (int c = 0; c < ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot && c < 2; ++c) {
        const SnapshotView& s = in.snap[c];
        if (!s.valid || s.resident) continue;
        if (s.seq_len < in.min_prefix || s.seq_len > in.cur_seq) continue;
        const bool own_prompt_end = (c == 0) && in.prompt_ckpt_len > 0 && s.seq_len == in.prompt_ckpt_len;
        const bool pre_existing = in.adopted_len[c] > 0 && s.seq_len == in.adopted_len[c];
        if (!own_prompt_end && !pre_existing) continue;
        d.ckpts.push_back({c, s.seq_len});
    }
    d.resume_horizon = in.resume_enabled ? resume_horizon(in.prov, in.cur_seq) : 0;
    if (!d.ckpts.empty()) {
        d.mode = Mode::kCheckpoints;
        d.reason = "checkpoint";
        return d;
    }
    if (in.resume_enabled && d.resume_horizon >= kMinResumeHorizon) {
        d.mode = Mode::kResumeOnly;
        d.reason = "resume_only";
        return d;
    }
    d.reason = "nothing_exact";
    return d;
}

} // namespace ds41::prefix_cancel_park
