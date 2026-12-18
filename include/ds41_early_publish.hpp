// include/ds41_early_publish.hpp — Publish first tokens before the rest of the step runs
//
// One engine step runs the pending prefill groups and then the batched decode, and used to return
// every token at the end. A first token sampled by a prefill group therefore waited for all later
// groups and for the decode pass of the other streams. With DS41_EARLY_PUBLISH=1 (default) and a
// caller that passes a callback (ds41_engine_step_early), such tokens are handed over as soon as
// more work follows in the same step.
//
// Transport only: nothing that is sampled, scheduled, broadcast or written to KV depends on it, so
// outputs are bit-identical and workers do not know about it (not part of the startup agreement).
//
// The idea of publishing finished tokens ahead of trailing step work comes from MiaAI-Lab's
// "deadline-gated verified publish" (DSGB10_VERIFIED_PUBLISH, commit e6f8d01). Independent
// implementation; no code was copied.
#ifndef DS41_EARLY_PUBLISH_HPP
#define DS41_EARLY_PUBLISH_HPP

#include <cstddef>
#include <cstdlib>
#include <utility>
#include <vector>

namespace ds41::early_publish {

// Unset or empty: on. Otherwise on iff the integer value is non-zero.
inline bool parse_env(const char* e) noexcept {
    return (!e || e[0] == '\0') ? true : std::atoi(e) != 0;
}

// Moves the tokens that may be published now from `produced` to `early` (cleared first) and
// returns how many. Kept in `produced`, in order:
//   - terminal tokens (is_finished != 0): the caller frees the request when it sees one, so they
//     are only reported by the step that has completed the engine-side release;
//   - any token of a request that already has a kept token, so per-request order never changes.
template <typename StepTokenT>
inline size_t take_publishable(std::vector<StepTokenT>& produced, std::vector<StepTokenT>& early) {
    early.clear();
    size_t kept = 0u;
    for (size_t i = 0u; i < produced.size(); ++i) {
        bool keep = produced[i].is_finished != 0u;
        for (size_t j = 0u; !keep && j < kept; ++j) {
            keep = produced[j].request_id == produced[i].request_id;
        }
        if (keep) {
            if (kept != i) produced[kept] = produced[i];
            ++kept;
        } else {
            early.push_back(produced[i]);
        }
    }
    produced.resize(kept);
    return early.size();
}

} // namespace ds41::early_publish

#endif // DS41_EARLY_PUBLISH_HPP
