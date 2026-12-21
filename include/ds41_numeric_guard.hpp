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

// Healthy best scores are finite and far above the -1e300 "no finite logit" start value.
DS41_NG_HD bool score_faulted(double s) noexcept {
    return !(s > -1e299 && s < 1e300);
}

} // namespace ds41::numeric_guard
