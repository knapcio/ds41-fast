#pragma once

// ============================================================================
// ds41_dual_glp.hpp — Per-request Weightless GLP resolution & homogeneous-class
//                     scheduling helpers for simultaneous stock + GLP serving.
//
// Host-testable (zero CUDA dependencies) so every invariant is verified under
// ASan/UBSan in `tests/test_dual_glp_host.cpp`:
//   1. Fail-closed per-request GLP flag validation & cache namespace isolation.
//   2. Homogeneous-class decode batch partitioning with fair round-robin
//      alternation (zero starvation when stock and GLP streams run concurrently).
//   3. Homogeneous-class short-prefill grouping (never mixes stock & GLP rows).
// ============================================================================

#include "ds41_fast.h"
#include "ds41_glp.hpp"
#include "ds41_sched.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ds41::dual_glp {

struct ResolvedRequestGlp {
    bool     valid              = false;
    bool     glp_active         = false;
    uint64_t cache_namespace_id = ds41::glp::kStockCacheNamespaceId;
};

// Resolves effective per-request GLP execution state & prefix-cache namespace ID
// from `ds41_submit_opts_t::flags` and the engine's boot-time GLP state.
//
// Backwards-compatibility contract:
//   - flags == 0: inherits engine-global `engine_glp_active` and `engine_cache_namespace_id`.
//   - DS41_REQ_FLAG_GLP_DISABLE: forces GLP OFF (0-ULP stock) and stock namespace (0ULL).
//   - DS41_REQ_FLAG_GLP_ENABLE: requires `engine_glp_enabled`; uses `engine_glp_active`
//     (true when alpha > 0, false no-op when alpha == 0) and `engine_cache_namespace_id`.
//   - Unknown bits or both ENABLE+DISABLE set: fail-closed (`valid == false`).
inline constexpr ResolvedRequestGlp resolve_request_glp(
    uint8_t req_flags,
    bool engine_glp_enabled,
    bool engine_glp_active,
    uint64_t engine_cache_namespace_id
) noexcept {
    ResolvedRequestGlp out{};
    if ((req_flags & ~static_cast<uint8_t>(DS41_REQ_FLAG_KNOWN_MASK)) != 0u) {
        return out;
    }
    const bool req_disable = (req_flags & static_cast<uint8_t>(DS41_REQ_FLAG_GLP_DISABLE)) != 0u;
    const bool req_enable  = (req_flags & static_cast<uint8_t>(DS41_REQ_FLAG_GLP_ENABLE)) != 0u;
    if (req_disable && req_enable) {
        return out;
    }
    if (req_enable && !engine_glp_enabled) {
        return out;
    }
    out.valid = true;
    if (req_disable) {
        out.glp_active = false;
        out.cache_namespace_id = ds41::glp::kStockCacheNamespaceId;
    } else if (req_enable) {
        out.glp_active = engine_glp_active;
        out.cache_namespace_id = engine_cache_namespace_id;
    } else {
        out.glp_active = engine_glp_active;
        out.cache_namespace_id = engine_cache_namespace_id;
    }
    return out;
}

// Fair round-robin class picker when both stock (glp=false) and steered (glp=true)
// requests are runnable in the same decode step.
// Homogeneous steps (99% of traffic) do not flip `next_prefer_steered`.
inline constexpr bool pick_step_glp_class(
    bool has_stock,
    bool has_steered,
    bool& next_prefer_steered
) noexcept {
    if (has_stock && has_steered) {
        const bool chosen = next_prefer_steered;
        next_prefer_steered = !next_prefer_steered;
        return chosen;
    }
    return has_steered;
}

// Filters `ids` in-place to a single homogeneous GLP class (`glp_of(id) == chosen_glp`).
// Returns `chosen_glp` (false when `ids` is empty). When `ids` is already homogeneous,
// order and contents are untouched with zero allocations.
template <class IdT, class GlpPred>
inline bool partition_homogeneous_glp_batch(
    std::vector<IdT>& ids,
    GlpPred&& glp_of,
    bool& next_prefer_steered,
    bool* was_mixed_out = nullptr
) {
    if (was_mixed_out) *was_mixed_out = false;
    if (ids.empty()) return false;
    bool has_stock = false;
    bool has_steered = false;
    for (const IdT& id : ids) {
        if (glp_of(id)) has_steered = true;
        else has_stock = true;
        if (has_stock && has_steered) break;
    }
    const bool chosen = pick_step_glp_class(has_stock, has_steered, next_prefer_steered);
    if (has_stock && has_steered) {
        if (was_mixed_out) *was_mixed_out = true;
        ids.erase(
            std::remove_if(ids.begin(), ids.end(), [&](const IdT& id) { return glp_of(id) != chosen; }),
            ids.end());
    }
    return chosen;
}

// Groups mixed-class short prefill slices by GLP class while preserving relative order
// within each class, and fills `out_classes` (`0` = stock, `1` = steered) for passing
// directly to `group_prefill_slices(..., &out_classes)`.
template <class GlpPred>
inline void partition_prefill_plan_by_glp(
    std::vector<ds41::PrefillSlicePlan>& pf_plan,
    GlpPred&& glp_of_req_id,
    std::vector<uint8_t>& out_classes
) {
    out_classes.clear();
    if (pf_plan.empty()) return;
    if (pf_plan.size() > 1u) {
        const bool first_glp = glp_of_req_id(pf_plan[0].request_id);
        bool mixed = false;
        for (size_t i = 1u; i < pf_plan.size(); ++i) {
            if (glp_of_req_id(pf_plan[i].request_id) != first_glp) {
                mixed = true;
                break;
            }
        }
        if (mixed) {
            std::stable_partition(pf_plan.begin(), pf_plan.end(), [&](const ds41::PrefillSlicePlan& sl) {
                return glp_of_req_id(sl.request_id) == first_glp;
            });
        }
    }
    out_classes.reserve(pf_plan.size());
    for (const auto& sl : pf_plan) {
        out_classes.push_back(glp_of_req_id(sl.request_id) ? uint8_t{1} : uint8_t{0});
    }
}

} // namespace ds41::dual_glp
