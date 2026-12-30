#pragma once
// Numerical quarantine contract.
//
// A row whose final hidden state or logits contain NaN/Inf has no target distribution. The
// sampler kernels then report kFaultScore instead of a score. Every reduction between the
// kernels and rank 0 (the in-graph ring argmax, the prompt gather, the host all-reduce, the C1
// packet) keeps the larger score, so a fault on any rank wins without a new field, collective
// or kernel. Scores of healthy rows are unchanged.
//
// A prefill row that is never sampled is covered by a per-slot host word (set by the RMSNorm of
// the compressed KV latents, see rt_rmsnorm_bf16_inplace_kernel). The word is rank-local and
// sticky until the slot is reset. It is folded into the score of the prompt's first token, and a
// rank votes "no" when a parked slot with the word set is offered for adoption.
#include <cmath>
#include <cstdint>
#include <limits>

#if defined(__CUDACC__)
#define DS41_NG_HD __host__ __device__ __forceinline__
#else
#define DS41_NG_HD inline
#endif

namespace ds41::numeric_guard {

// ds41_step_token_t::finish_reason of a quarantined request; the cause is in `reserved`.
inline constexpr uint8_t kFinishReasonFault = 4u;

enum class Fault : uint8_t {
    kNone        = 0u,
    kNonFinite   = 1u, // NaN/Inf in the hidden state, logits or KV state of the request
    kUncertified = 2u, // the verifier could not establish the exact target distribution
    kGrammar     = 3u, // constrained grammar callback error or dead-end (KV state unaffected)
};

DS41_NG_HD bool finite_f32(float x) noexcept {
#if defined(__CUDA_ARCH__)
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

DS41_NG_HD double fault_score() noexcept {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(0x7ff0000000000000LL);
#else
    return std::numeric_limits<double>::infinity();
#endif
}

// ||x|| of the final hidden state, as computed by the certified head. Any NaN/Inf element makes
// it non-finite. A finite norm bounds every logit (Cauchy-Schwarz), so all logits are finite.
// An all-zero row only occurs when the RMSNorm before the head overflowed.
DS41_NG_HD bool row_norm_ok(float x_norm) noexcept {
    return finite_f32(x_norm) && x_norm > 1e-30f;
}

// Are all rows of a step tokens that exist? A negative one is a large one here.
inline bool all_in_vocab(const int32_t* tokens, int n, int vocab) noexcept {
    uint32_t bad = 0u;
    for (int i = 0; i < n; ++i) bad |= static_cast<uint32_t>(static_cast<uint32_t>(tokens[i]) >= static_cast<uint32_t>(vocab));
    return bad == 0u;
}

// Healthy best scores are finite and far above the -1e300 "no finite logit" start value.
DS41_NG_HD bool score_faulted(double s) noexcept {
    return !(s > -1e299 && s < 1e300);
}

DS41_NG_HD bool is_nan_f64(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return isnan(x);
#else
    return std::isnan(x);
#endif
}

// Empty-shard / zero-eligible-token sentinel (-1e300 or -inf from masked or empty shards).
// Passes through reductions untouched so another rank's valid candidate wins, and an
// all-empty reduction remains <= -1e299 (classified as kGrammar when a grammar mask is active).
DS41_NG_HD bool is_empty_shard_score(double s) noexcept {
    return !is_nan_f64(s) && s <= -1e299;
}

DS41_NG_HD bool token_id_in_range(int32_t token_id, int32_t lo, int32_t hi) noexcept {
    return token_id >= lo && token_id < hi;
}

// Validate a distributed argmax candidate before merging:
//   - Raw NaN score -> promoted to {fault_score() (+inf), 0} so NaN never silently loses to a
//     finite score or causes rank-dependent merge order.
//   - Empty-shard sentinel (<= -1e299) or already-faulted score (>= 1e300) -> preserved verbatim
//     (keeping fault-witness metadata and valid empty-shard sentinels intact).
//   - Finite non-empty candidate when [lo, hi) is specified (hi > lo): token_id must lie in
//     [lo, hi); otherwise promoted fail-closed to {fault_score() (+inf), 0}.
template <typename CandidateT>
DS41_NG_HD CandidateT sanitize_argmax_cand(CandidateT cand, int32_t lo = 0, int32_t hi = 0) noexcept {
    if (is_nan_f64(cand.score)) {
        cand.score = fault_score();
        cand.token_id = 0;
        return cand;
    }
    if (is_empty_shard_score(cand.score) || cand.score >= 1e300) {
        return cand;
    }
    if (hi > lo && !token_id_in_range(cand.token_id, lo, hi)) {
        cand.score = fault_score();
        cand.token_id = 0;
    }
    return cand;
}

// NaN-safe associative, commutative argmax merge: raw NaN on either side becomes fault_score(),
// higher score wins, and exact score ties break to smaller token_id.
template <typename CandidateT>
DS41_NG_HD CandidateT merge_argmax_cand(CandidateT a, CandidateT b) noexcept {
    a = sanitize_argmax_cand(a);
    b = sanitize_argmax_cand(b);
    return (b.score > a.score || (b.score == a.score && b.token_id < a.token_id)) ? b : a;
}

} // namespace ds41::numeric_guard
