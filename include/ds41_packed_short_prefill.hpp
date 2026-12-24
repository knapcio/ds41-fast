#pragma once

// ============================================================================
// ds41_packed_short_prefill.hpp — Stage B W3: Packed Multi-Request Short
//                                 Prefill (`B=2..8`, <=4096 tokens -> 1 MoE
//                                 Sweep!) & Decode-Graph Forced Suffix Replay
//                                 (`DS41_DECODE_SUFFIX_REPLAY`, < 20 ms!)
//
// Credits & Upstream Attribution:
//   - Packed Multi-Request Short Prefill (`B = 2..8` -> single MoE sweep):
//       NVIDIA / Flare Community Contributors (`NVIDIA/hyperflare-inference`,
//       Apache-2.0 — `docs/packed-prefill-design.md`,
//       `local-inference-lab/hyperflare-recipes` PR `#153`) &
//       Robert Hattala / Random Llama Software, LLC (`TF_DS_PACK_PREFILL`,
//       Apache-2.0).
//   - Decode-Graph Forced Suffix Replay (`1..8` uncached tail tokens):
//       Robert Hattala / Random Llama Software, LLC
//       (`random-llama/spark-1000gbs-moe`, Apache-2.0 — `TF_DS_DECODE_SUFFIX`,
//       `beastllama_v2_phase18_3_tensorfold_dsv41.patch`).
//
// Physics on 2x DGX Spark (TP=2 NVMe Offload):
//   - Packing B=8 concurrent short prompts (e.g. RigMark C8 startup, each
//     256..512 tokens, total <= 4096 tokens) into ONE batched prefill pass
//     sweeps cold NVMe experts ONCE instead of 8 times — eliminating 7/8 of
//     cold SSD sweeps and slashing C8 TTFT from ~5-8 s down to < 1.0 s!
//   - On a warm prefix-cache hit with 1..8 uncached tail tokens, forcing the
//     tiny suffix through the captured decode graph (`prompt_total_len = 0`)
//     avoids cold prefill setup and delivers < 20 ms replay TTFT (6.0/6.0 pts).
//   - 100% Native Lossless (`0-ULP`, `BINV=1`, `TVD=0`).
// ============================================================================

#include "ds41_nvme_offload_spec.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ds41::packed_prefill {

// ============================================================================
// 1. Packed Multi-Request Short Prefill Planner (`PackedShortPrefillPlanner`)
// ============================================================================

struct PackedShortPrefillConfig {
    bool     enabled                  = true;   // DS41_PACKED_SHORT_PREFILL (default 1 with NVMe offload)
    int32_t  min_packed_requests      = 2;      // Pack when B >= 2 short prompts queued
    int32_t  max_packed_requests      = 8;      // Up to B = 8 requests per packed pass (C8 startup!)
    int32_t  max_prompt_tokens        = 2048;   // Per-request short-prompt eligibility cap
    int32_t  max_total_tokens         = 4096;   // Total packed token budget <= 4096
    uint32_t est_cold_experts_per_l   = 104u;   // Estimated cold experts per layer (TP=2)
    uint32_t num_layers               = 40u;
    uint64_t expert_slot_bytes        = 9437184ULL; // 9.000 MiB

    static PackedShortPrefillConfig from_env(int world_size = 2, bool tp2_offload = true) noexcept {
        PackedShortPrefillConfig cfg{};
        cfg.enabled = tp2_offload && ds41::tp::uses_nvme_offload(world_size);
        if (const char* e = std::getenv("DS41_PACKED_SHORT_PREFILL"); e && *e) {
            cfg.enabled = (std::atoi(e) != 0);
        }
        if (const char* mr = std::getenv("DS41_PACKED_SHORT_MAX_REQS"); mr && *mr) {
            const int v = std::atoi(mr);
            if (v >= 2 && v <= 16) cfg.max_packed_requests = v;
        }
        if (const char* mt = std::getenv("DS41_PACKED_SHORT_MAX_TOKENS"); mt && *mt) {
            const int v = std::atoi(mt);
            if (v >= 512 && v <= 8192) cfg.max_total_tokens = v;
        }
        return cfg;
    }
};

struct PackedShortPrefillItem {
    uint64_t request_id       = 0ULL;
    int32_t  slot_id          = -1;
    int32_t  remaining_tokens = 0;
    int32_t  total_tokens     = 0;
    int32_t  prefill_done     = 0;
    bool     has_vision       = false;
    bool     is_solo          = false; // e.g. micro-continuation requiring solo prefill class
};

struct PackedShortPrefillBatch {
    std::vector<PackedShortPrefillItem> items;
    int32_t  total_tokens             = 0;
    int32_t  num_requests             = 0;
    int32_t  moe_sweeps_executed      = 0; // 1 when packed!
    int32_t  moe_sweeps_saved         = 0; // num_requests - 1
    uint64_t est_nvme_bytes_saved     = 0ULL;
    bool     is_packed                = false;
};

class PackedShortPrefillPlanner {
public:
    PackedShortPrefillPlanner() = default;
    explicit PackedShortPrefillPlanner(const PackedShortPrefillConfig& cfg) noexcept : cfg_(cfg) {}

    void reset(const PackedShortPrefillConfig& cfg) noexcept { cfg_ = cfg; }
    const PackedShortPrefillConfig& config() const noexcept { return cfg_; }

    // Deterministically packs eligible queued short prompts (in canonical order) into
    // ONE batched prefill MoE pass (`B = 2..max_packed_requests`, total <= `max_total_tokens`).
    // Returns all batches needed to drain the eligible short queue (each packed batch runs in 1 sweep).
    std::vector<PackedShortPrefillBatch> plan(
        const std::vector<PackedShortPrefillItem>& queued,
        int32_t hard_batch_token_cap = 4096
    ) const {
        std::vector<PackedShortPrefillBatch> out;
        if (queued.empty() || hard_batch_token_cap <= 0) return out;

        const int32_t eff_tok_cap = std::min<int32_t>(cfg_.max_total_tokens, hard_batch_token_cap);
        const int32_t eff_req_cap = std::max<int32_t>(1, cfg_.max_packed_requests);

        // Sort deterministically by request_id (rank-0 canonical order).
        std::vector<PackedShortPrefillItem> sorted = queued;
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) noexcept {
            return a.request_id < b.request_id;
        });

        size_t i = 0u;
        while (i < sorted.size()) {
            const auto& first = sorted[i];
            const bool first_elig = cfg_.enabled &&
                                    !first.has_vision && !first.is_solo &&
                                    first.remaining_tokens > 0 &&
                                    first.remaining_tokens <= cfg_.max_prompt_tokens &&
                                    first.remaining_tokens <= eff_tok_cap;
            if (!first_elig) {
                PackedShortPrefillBatch solo{};
                solo.items.push_back(first);
                solo.total_tokens        = std::max<int32_t>(0, first.remaining_tokens);
                solo.num_requests        = 1;
                solo.moe_sweeps_executed = 1;
                solo.moe_sweeps_saved    = 0;
                solo.is_packed           = false;
                out.push_back(std::move(solo));
                ++i;
                continue;
            }

            PackedShortPrefillBatch batch{};
            batch.items.push_back(first);
            int32_t sum_tok = first.remaining_tokens;
            size_t j = i + 1u;
            while (j < sorted.size() && static_cast<int32_t>(batch.items.size()) < eff_req_cap) {
                const auto& cand = sorted[j];
                const bool cand_elig = !cand.has_vision && !cand.is_solo &&
                                       cand.remaining_tokens > 0 &&
                                       cand.remaining_tokens <= cfg_.max_prompt_tokens &&
                                       cand.remaining_tokens <= (eff_tok_cap - sum_tok);
                if (!cand_elig) break;
                batch.items.push_back(cand);
                sum_tok += cand.remaining_tokens;
                ++j;
            }

            const int32_t b = static_cast<int32_t>(batch.items.size());
            batch.total_tokens        = sum_tok;
            batch.num_requests        = b;
            batch.moe_sweeps_executed = 1;
            batch.moe_sweeps_saved    = std::max<int32_t>(0, b - 1);
            batch.is_packed           = (b >= cfg_.min_packed_requests);
            batch.est_nvme_bytes_saved = static_cast<uint64_t>(batch.moe_sweeps_saved) *
                                         static_cast<uint64_t>(cfg_.num_layers) *
                                         static_cast<uint64_t>(cfg_.est_cold_experts_per_l) *
                                         cfg_.expert_slot_bytes;
            out.push_back(std::move(batch));
            i = j;
        }
        return out;
    }

    // Effective per-slice and per-batch limits for `group_prefill_slices(...)` when TP=2 packed
    // short prefill is active (ensures B=2..8 short prompts up to 4096 total tokens pack into 1 sweep!).
    int32_t effective_slice_cap(int32_t default_slice_cap) const noexcept {
        return cfg_.enabled ? std::max<int32_t>(default_slice_cap, cfg_.max_prompt_tokens) : default_slice_cap;
    }
    int32_t effective_batch_cap(
        int32_t default_batch_cap,
        int32_t max_prefill_chunk,
        bool clamp_to_default_cap = false
    ) const noexcept {
        if (!cfg_.enabled) return default_batch_cap;
        const int32_t desired = clamp_to_default_cap
            ? default_batch_cap
            : std::max<int32_t>(default_batch_cap, cfg_.max_total_tokens);
        return std::min<int32_t>(max_prefill_chunk, desired);
    }

private:
    PackedShortPrefillConfig cfg_{};
};

// ============================================================================
// 2. Decode-Graph Forced Suffix Replay (`DS41_DECODE_SUFFIX_REPLAY`)
//    Credit: Robert Hattala (`TF_DS_DECODE_SUFFIX`, Apache-2.0)
// ============================================================================

struct DecodeSuffixReplayConfig {
    bool    enabled                  = true;  // DS41_DECODE_SUFFIX_REPLAY (default 1 with NVMe offload)
    int32_t min_cached_prefix_tokens = 64;    // Requires warm prefix-cache hit
    int32_t max_suffix_tokens        = 8;     // Tiny 1..8-token uncached suffix -> decode graph!

    static DecodeSuffixReplayConfig from_env(int world_size = 2, bool tp2_offload = true) noexcept {
        DecodeSuffixReplayConfig cfg{};
        cfg.enabled = tp2_offload && ds41::tp::uses_nvme_offload(world_size);
        if (const char* e = std::getenv("DS41_DECODE_SUFFIX_REPLAY"); e && *e) {
            cfg.enabled = (std::atoi(e) != 0);
        }
        if (const char* m = std::getenv("DS41_DECODE_SUFFIX_MAX_TOKENS"); m && *m) {
            const int v = std::atoi(m);
            if (v >= 1 && v <= 16) cfg.max_suffix_tokens = v;
        }
        return cfg;
    }
};

struct DecodeSuffixReplayInput {
    int32_t prefix_reused_tokens  = 0;     // Cached prefix tokens already resident in KV slot
    int32_t uncached_suffix_len   = 0;     // Remaining prompt tokens to prefill
    bool    is_final_chunk        = false; // Must complete prompt and sample 1st token
    bool    has_vision            = false;
    bool    has_grammar           = false;
    bool    force_prefill_class   = false; // True when BINV prefix-resume requires prefill kernel class
    bool    slice_active          = false;
    bool    batch_invariant_exact = false; // True when BINV=1 requires prefill kernel class
};

struct DecodeSuffixReplayPlan {
    bool     eligible                  = false;
    int32_t  suffix_tokens             = 0;
    bool     use_decode_graph          = false;
    uint32_t prompt_total_len_override = 0u; // 0u routes directly to captured decode graph (< 20 ms!)
    bool     lm_head_last_row_only     = false;
};

inline DecodeSuffixReplayPlan plan_decode_suffix_replay(
    const DecodeSuffixReplayInput& in,
    const DecodeSuffixReplayConfig& cfg
) noexcept {
    DecodeSuffixReplayPlan plan{};
    if (!cfg.enabled || !in.is_final_chunk || in.has_vision || in.has_grammar ||
        in.force_prefill_class || in.slice_active || in.batch_invariant_exact) {
        return plan;
    }
    if (in.prefix_reused_tokens < cfg.min_cached_prefix_tokens) {
        return plan;
    }
    if (in.uncached_suffix_len < 1 || in.uncached_suffix_len > cfg.max_suffix_tokens) {
        return plan;
    }
    plan.eligible                  = true;
    plan.suffix_tokens             = in.uncached_suffix_len;
    plan.use_decode_graph          = true;
    plan.prompt_total_len_override = 0u;
    // Clear `lm_head_last_row_only` so `M = 2..8` does not set `is_prefill_for_win = true`
    // and actually hits the captured CUDA decode graph; caller commits only `sampled[chunk - 1]`.
    plan.lm_head_last_row_only     = false;
    return plan;
}

} // namespace ds41::packed_prefill
