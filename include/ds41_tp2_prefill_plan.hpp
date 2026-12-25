#pragma once

// ============================================================================
// include/ds41_tp2_prefill_plan.hpp — TP=2 Prefill Cold-Expert Sweep Scheduler
//   (Paired-32K + Layer-Major L0..L19 + Single-Sweep CED L20..L39 + Sparse-Tile Fallback)
//
// Pure C++17 header-only library (`namespace ds41::tp2_prefill`).
// Zero CUDA dependency.
//
// Key Architectural Rules:
//   1. `SparseDemand` vs `Paired32kDoubleBankSweep`:
//      When a short prompt / chunk touches < 25% of cold experts (e.g. short 8K
//      TTFT or sparse-routing batch), `SparseDemand` fetches only touched cold
//      experts via offset-sorted READ_FIXED instead of wasting ~1.1 s sweeping
//      the entire cold tail.
//   2. Layer-Major L0..L19 + CED L20..L39:
//      Encoder layers L0..L19 run in Paired-32K macro-chunks (~163.2 ms/L
//      compute hides contiguous NVMe sweep). Decoder layers L20..L39 execute
//      ONLY after CED tail-trim and are guaranteed to sweep NVMe AT MOST ONCE
//      per prompt (`ced_decoder_sweeps <= 1`).
//   3. Double-Buffered 2 x 48 / 2 x 64 Bank Schedule:
//      When `cold_count <= num_banks * bank_slots` (e.g., <= 128 for 2 x 64 or
//      <= 96 for 2 x 48), all cold experts fit across the two banks in <= 2
//      waves with ZERO refill bubble!
// ============================================================================

#include "ds41_tp2_memory_budget.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ds41::tp2_prefill {

inline constexpr int      kNumLayers           = ds41::tp2_budget::kTp2NumLayers;     // 40
inline constexpr int      kNumEncoderLayers    = ds41::tp2_budget::kTp2EncoderLayers; // 20
inline constexpr int      kNumDecoderLayers    = ds41::tp2_budget::kTp2DecoderLayers; // 20
inline constexpr uint32_t kNumExperts          = static_cast<uint32_t>(ds41::tp2_budget::kTp2NumExperts); // 384
inline constexpr uint32_t kSubchunk16k         = 16384u;
inline constexpr uint32_t kMacroChunk32k       = 32768u;
inline constexpr uint32_t kMacroChunk64k       = 65536u;
inline constexpr uint32_t kDefaultCedTailCap   = 2541u;
inline constexpr uint32_t kDefaultBankSlots48  = 48u;
inline constexpr uint32_t kDefaultBankSlots64  = 64u;
inline constexpr uint32_t kDefaultBankSlots72  = 72u;
inline constexpr uint32_t kDefaultNumBanks     = 2u;
inline constexpr float    kDefaultSparseThresh = 0.25f;
inline constexpr uint64_t kDefaultExpertBytes  = ds41::tp2_budget::kTp2ExpertStreamSlotBytes; // 9.000 MiB (72 x 128 KiB)
inline constexpr double   kDefaultPaired32kComputeMsPerLayer = 163.2; // TP=2 32K paired encoder compute ms/L
inline constexpr double   kDefaultSeqNvmeGBs   = 13.0;
inline constexpr double   kDefaultRandNvmeGBs  = 9.5;

enum class PrefillStrategy : uint8_t {
    AllResident              = 0, // 0 cold experts to read
    SparseDemand             = 1, // < 25% cold hit / short prompt: offset-sorted demand reads
    Paired32kDoubleBankSweep = 2, // Contiguous cold-tail double-buffered sweep (L0..19 + <=1x CED L20..39)
};

struct BankWave {
    uint32_t wave_idx        = 0u;
    uint32_t bank_idx        = 0u; // Alternates 0, 1, 0, ...
    uint32_t slot_start      = 0u; // Logical cold expert index start [0..cold_to_read)
    uint32_t slot_count      = 0u; // <= bank_slots
    uint64_t nvme_bytes      = 0ULL;
    double   nvme_read_ms    = 0.0;
};

struct LayerPrefillPlan {
    int                   layer              = 0;
    bool                  is_decoder_ced     = false;
    PrefillStrategy       strategy           = PrefillStrategy::AllResident;
    uint32_t              resident_cap       = kNumExperts;
    uint32_t              cold_total         = 0u;
    uint32_t              cold_to_read       = 0u;
    float                 cold_hit_ratio     = 0.0f;
    uint32_t              waves_needed       = 0u;
    bool                  zero_refill_bubble = true;
    uint64_t              nvme_bytes_per_pass = 0ULL;
    double                nvme_read_ms_per_pass = 0.0;
    double                compute_ms_per_pass   = 0.0;
    double                exposed_nvme_ms_per_pass = 0.0;
    double                hide_ratio         = 1.0; // min(1.0, compute_ms / nvme_read_ms)
    std::vector<BankWave> waves;
};

struct PrefillChunkDecision {
    PrefillStrategy strategy               = PrefillStrategy::AllResident;
    uint32_t        chunk_tokens           = 0u;
    uint32_t        cold_total             = 0u;
    uint32_t        touched_cold           = 0u;
    float           cold_hit_ratio         = 0.0f;
    bool            zero_refill_bubble     = true;
    uint64_t        nvme_bytes             = 0ULL;
    double          nvme_read_ms           = 0.0;
    double          compute_ms             = 0.0;
    double          exposed_nvme_ms        = 0.0;
    double          hide_ratio             = 1.0;
    uint64_t        sweep_saved_bytes      = 0ULL; // Bytes avoided when SparseDemand beats full sweep
    double          sweep_saved_ms         = 0.0;  // Time avoided on short prompts (e.g. 8K TTFT)
};

struct PrefillPlanConfig {
    uint32_t macro_chunk_tokens          = kMacroChunk32k;
    uint32_t min_macro_tokens            = 512u;
    uint32_t bank_slots                  = kDefaultBankSlots64; // 48 or 64
    uint32_t num_banks                   = kDefaultNumBanks;    // 2 (double-buffered)
    float    sparse_hit_threshold        = kDefaultSparseThresh; // < 0.25 -> SparseDemand
    uint64_t expert_bytes                = kDefaultExpertBytes;  // 9.000 MiB
    double   seq_nvme_gb_s               = kDefaultSeqNvmeGBs;   // 13.0 GB/s
    double   rand_nvme_gb_s              = kDefaultRandNvmeGBs;  // 9.5 GB/s
    double   paired32k_compute_ms_per_l  = kDefaultPaired32kComputeMsPerLayer; // 163.2 ms/L
    double   ced_tail_compute_ms_per_l   = 13.0;                 // ~2541 CED tail tokens
    uint32_t ced_tail_cap_tokens         = kDefaultCedTailCap;   // 2541 tokens
};

struct PromptPrefillPlan {
    bool                 valid                       = false;
    const char*          reject_reason               = "invalid";
    uint32_t             prompt_tokens               = 0u;
    uint32_t             macro_chunk_tokens          = kMacroChunk32k;
    uint32_t             num_encoder_macro_chunks    = 0u;
    uint32_t             ced_tail_tokens             = 0u;
    uint32_t             ced_decoder_sweeps          = 0u; // Guaranteed <= 1!
    PrefillStrategy      dominant_strategy           = PrefillStrategy::AllResident;
    bool                 all_layers_zero_refill_bubble = true;
    uint32_t             max_waves_any_layer         = 0u;
    uint64_t             encoder_nvme_bytes          = 0ULL;
    uint64_t             decoder_nvme_bytes          = 0ULL;
    uint64_t             total_nvme_bytes            = 0ULL;
    double               total_nvme_ms               = 0.0;
    double               total_compute_ms            = 0.0;
    double               total_exposed_nvme_ms       = 0.0;
    double               overall_hide_ratio          = 1.0;
    std::array<LayerPrefillPlan, kNumLayers> layers{};
};

inline double compute_ms_for_tokens(uint32_t tokens, double ref_32k_ms) noexcept {
    if (tokens == 0u || ref_32k_ms <= 0.0) return 0.0;
    return ref_32k_ms * (static_cast<double>(tokens) / static_cast<double>(kMacroChunk32k));
}

inline double nvme_ms_for_bytes(uint64_t bytes, double gb_s) noexcept {
    if (bytes == 0ULL || gb_s <= 0.0) return 0.0;
    // 1 GB/s = 1e9 bytes/s -> ms = bytes / (gb_s * 1e6)
    return static_cast<double>(bytes) / (gb_s * 1.0e6);
}

// Per-chunk decision: picks SparseDemand when < 25% of cold experts are touched (or short chunk),
// avoiding the full contiguous cold-tail sweep penalty on short 8K TTFT prompts.
inline PrefillChunkDecision plan_prefill_chunk(
    uint32_t chunk_tokens,
    uint32_t resident_cap,
    uint32_t touched_cold_experts,
    const PrefillPlanConfig& cfg = PrefillPlanConfig{}
) noexcept {
    PrefillChunkDecision d{};
    d.chunk_tokens = chunk_tokens;
    const uint32_t capped = std::min(resident_cap, kNumExperts);
    d.cold_total = kNumExperts - capped;
    d.touched_cold = std::min(touched_cold_experts, d.cold_total);
    d.compute_ms = compute_ms_for_tokens(chunk_tokens, cfg.paired32k_compute_ms_per_l);

    if (d.cold_total == 0u || d.touched_cold == 0u || chunk_tokens == 0u) {
        d.strategy = PrefillStrategy::AllResident;
        d.cold_hit_ratio = 0.0f;
        d.zero_refill_bubble = true;
        d.hide_ratio = 1.0;
        return d;
    }

    d.cold_hit_ratio = static_cast<float>(d.touched_cold) / static_cast<float>(d.cold_total);
    const bool sparse_by_ratio = (d.cold_hit_ratio < cfg.sparse_hit_threshold);
    const bool sparse_by_len   = (chunk_tokens < cfg.min_macro_tokens && d.touched_cold < d.cold_total);

    if (sparse_by_ratio || sparse_by_len) {
        d.strategy = PrefillStrategy::SparseDemand;
        d.nvme_bytes = static_cast<uint64_t>(d.touched_cold) * cfg.expert_bytes;
        d.nvme_read_ms = nvme_ms_for_bytes(d.nvme_bytes, cfg.rand_nvme_gb_s);
        const uint64_t full_sweep_bytes = static_cast<uint64_t>(d.cold_total) * cfg.expert_bytes;
        const double   full_sweep_ms    = nvme_ms_for_bytes(full_sweep_bytes, cfg.seq_nvme_gb_s);
        d.sweep_saved_bytes = (full_sweep_bytes > d.nvme_bytes) ? (full_sweep_bytes - d.nvme_bytes) : 0ULL;
        d.sweep_saved_ms    = (full_sweep_ms > d.nvme_read_ms) ? (full_sweep_ms - d.nvme_read_ms) : 0.0;
        d.zero_refill_bubble = (d.touched_cold <= cfg.num_banks * cfg.bank_slots);
    } else {
        d.strategy = PrefillStrategy::Paired32kDoubleBankSweep;
        d.nvme_bytes = static_cast<uint64_t>(d.cold_total) * cfg.expert_bytes;
        d.nvme_read_ms = nvme_ms_for_bytes(d.nvme_bytes, cfg.seq_nvme_gb_s);
        d.zero_refill_bubble = (d.cold_total <= cfg.num_banks * cfg.bank_slots);
    }

    d.exposed_nvme_ms = std::max(0.0, d.nvme_read_ms - d.compute_ms);
    d.hide_ratio = (d.nvme_read_ms > 0.0) ? std::min(1.0, d.compute_ms / d.nvme_read_ms) : 1.0;
    return d;
}

inline LayerPrefillPlan build_layer_prefill_plan(
    int layer,
    uint32_t resident_cap,
    float cold_hit_ratio,
    double compute_ms,
    const PrefillPlanConfig& cfg
) {
    LayerPrefillPlan lp{};
    lp.layer = layer;
    lp.is_decoder_ced = (layer >= kNumEncoderLayers);
    lp.resident_cap = std::min(resident_cap, kNumExperts);
    lp.cold_total = kNumExperts - lp.resident_cap;
    lp.cold_hit_ratio = std::max(0.0f, std::min(1.0f, cold_hit_ratio));
    lp.compute_ms_per_pass = compute_ms;

    if (lp.cold_total == 0u || lp.cold_hit_ratio <= 0.0f) {
        lp.strategy = PrefillStrategy::AllResident;
        lp.cold_to_read = 0u;
        lp.waves_needed = 0u;
        lp.zero_refill_bubble = true;
        lp.hide_ratio = 1.0;
        return lp;
    }

    const uint32_t touched = static_cast<uint32_t>(
        std::ceil(static_cast<double>(lp.cold_total) * static_cast<double>(lp.cold_hit_ratio)));
    const bool use_sparse = (lp.cold_hit_ratio < cfg.sparse_hit_threshold);

    if (use_sparse) {
        lp.strategy = PrefillStrategy::SparseDemand;
        lp.cold_to_read = std::min(lp.cold_total, touched);
    } else {
        lp.strategy = PrefillStrategy::Paired32kDoubleBankSweep;
        lp.cold_to_read = lp.cold_total;
    }

    const uint32_t bank_cap = std::max<uint32_t>(1u, cfg.bank_slots);
    const uint32_t banks    = std::max<uint32_t>(1u, cfg.num_banks);
    const double   bw       = use_sparse ? cfg.rand_nvme_gb_s : cfg.seq_nvme_gb_s;

    lp.waves_needed = (lp.cold_to_read + bank_cap - 1u) / bank_cap;
    lp.zero_refill_bubble = (lp.cold_to_read <= banks * bank_cap);
    lp.nvme_bytes_per_pass = static_cast<uint64_t>(lp.cold_to_read) * cfg.expert_bytes;
    lp.nvme_read_ms_per_pass = nvme_ms_for_bytes(lp.nvme_bytes_per_pass, bw);
    lp.exposed_nvme_ms_per_pass = std::max(0.0, lp.nvme_read_ms_per_pass - lp.compute_ms_per_pass);
    lp.hide_ratio = (lp.nvme_read_ms_per_pass > 0.0)
        ? std::min(1.0, lp.compute_ms_per_pass / lp.nvme_read_ms_per_pass)
        : 1.0;

    lp.waves.reserve(lp.waves_needed);
    uint32_t cursor = 0u;
    for (uint32_t w = 0u; w < lp.waves_needed; ++w) {
        const uint32_t cnt = std::min(bank_cap, lp.cold_to_read - cursor);
        BankWave bwv{};
        bwv.wave_idx     = w;
        bwv.bank_idx     = w % banks;
        bwv.slot_start   = cursor;
        bwv.slot_count   = cnt;
        bwv.nvme_bytes   = static_cast<uint64_t>(cnt) * cfg.expert_bytes;
        bwv.nvme_read_ms = nvme_ms_for_bytes(bwv.nvme_bytes, bw);
        lp.waves.push_back(bwv);
        cursor += cnt;
    }
    return lp;
}

// Plans an entire prompt across L0..L19 (Layer-Major Paired-32K macro-chunks)
// and L20..L39 (CED tail-trim guaranteed to sweep NVMe at most ONCE per prompt).
inline PromptPrefillPlan plan_prompt_prefill(
    uint32_t prompt_tokens,
    const uint32_t (&layer_caps)[kNumLayers],
    const PrefillPlanConfig& cfg = PrefillPlanConfig{},
    const float* custom_cold_hit_ratios = nullptr // optional [40], defaults to 1.0f (or sparse for short prompts)
) {
    PromptPrefillPlan plan{};
    if (prompt_tokens == 0u || cfg.macro_chunk_tokens == 0u || cfg.bank_slots == 0u ||
        cfg.num_banks < 1u || cfg.seq_nvme_gb_s <= 0.0 || cfg.rand_nvme_gb_s <= 0.0) {
        plan.reject_reason = "invalid_config_or_prompt";
        return plan;
    }
    for (int l = 0; l < kNumLayers; ++l) {
        if (layer_caps[l] > kNumExperts) {
            plan.reject_reason = "layer_cap_exceeds_experts";
            return plan;
        }
    }

    plan.prompt_tokens = prompt_tokens;
    plan.macro_chunk_tokens = cfg.macro_chunk_tokens;
    plan.num_encoder_macro_chunks = (prompt_tokens + cfg.macro_chunk_tokens - 1u) / cfg.macro_chunk_tokens;
    plan.ced_tail_tokens = std::min(prompt_tokens, cfg.ced_tail_cap_tokens);

    // Average tokens per encoder macro-chunk (for last/short prompt compute scaling)
    const uint32_t avg_enc_chunk_tokens = (plan.num_encoder_macro_chunks == 1u)
        ? prompt_tokens
        : cfg.macro_chunk_tokens;
    const double enc_compute_ms = compute_ms_for_tokens(avg_enc_chunk_tokens, cfg.paired32k_compute_ms_per_l);
    const double dec_compute_ms = (cfg.ced_tail_cap_tokens > 0u)
        ? cfg.ced_tail_compute_ms_per_l * (static_cast<double>(plan.ced_tail_tokens) /
                                           static_cast<double>(cfg.ced_tail_cap_tokens))
        : 0.0;

    bool any_decoder_nvme = false;
    uint32_t sparse_layers = 0u;
    uint32_t sweep_layers  = 0u;

    for (int l = 0; l < kNumLayers; ++l) {
        float hit_ratio = 1.0f;
        if (custom_cold_hit_ratios) {
            hit_ratio = custom_cold_hit_ratios[l];
        } else if (prompt_tokens < cfg.min_macro_tokens) {
            hit_ratio = 0.15f; // Short prompt triggers SparseDemand
        }

        const bool is_dec = (l >= kNumEncoderLayers);
        const double comp_ms = is_dec ? dec_compute_ms : enc_compute_ms;
        plan.layers[static_cast<size_t>(l)] = build_layer_prefill_plan(l, layer_caps[l], hit_ratio, comp_ms, cfg);
        const auto& lp = plan.layers[static_cast<size_t>(l)];

        if (!lp.zero_refill_bubble) {
            plan.all_layers_zero_refill_bubble = false;
        }
        plan.max_waves_any_layer = std::max(plan.max_waves_any_layer, lp.waves_needed);

        if (lp.strategy == PrefillStrategy::SparseDemand) ++sparse_layers;
        else if (lp.strategy == PrefillStrategy::Paired32kDoubleBankSweep) ++sweep_layers;

        if (!is_dec) {
            // Encoder L0..L19 executes per macro-chunk (Layer-Major within each 32K macro-chunk).
            // For multi-chunk prompts where the final chunk is shorter, scale accurately:
            uint64_t enc_bytes_all_chunks = 0ULL;
            double   enc_nvme_ms_all      = 0.0;
            double   enc_comp_ms_all      = 0.0;
            double   enc_exp_ms_all       = 0.0;
            uint32_t rem = prompt_tokens;
            for (uint32_t c = 0u; c < plan.num_encoder_macro_chunks; ++c) {
                const uint32_t c_tok = std::min(rem, cfg.macro_chunk_tokens);
                rem -= c_tok;
                const double c_comp_ms = compute_ms_for_tokens(c_tok, cfg.paired32k_compute_ms_per_l);
                enc_bytes_all_chunks += lp.nvme_bytes_per_pass;
                enc_nvme_ms_all      += lp.nvme_read_ms_per_pass;
                enc_comp_ms_all      += c_comp_ms;
                enc_exp_ms_all       += std::max(0.0, lp.nvme_read_ms_per_pass - c_comp_ms);
            }
            plan.encoder_nvme_bytes += enc_bytes_all_chunks;
            plan.total_nvme_ms      += enc_nvme_ms_all;
            plan.total_compute_ms   += enc_comp_ms_all;
            plan.total_exposed_nvme_ms += enc_exp_ms_all;
        } else {
            // CED Decoder L20..L39 sweeps NVMe AT MOST ONCE per prompt!
            if (lp.nvme_bytes_per_pass > 0ULL) {
                any_decoder_nvme = true;
            }
            plan.decoder_nvme_bytes    += lp.nvme_bytes_per_pass;
            plan.total_nvme_ms         += lp.nvme_read_ms_per_pass;
            plan.total_compute_ms      += lp.compute_ms_per_pass;
            plan.total_exposed_nvme_ms += lp.exposed_nvme_ms_per_pass;
        }
    }

    plan.ced_decoder_sweeps = any_decoder_nvme ? 1u : 0u;
    plan.total_nvme_bytes   = plan.encoder_nvme_bytes + plan.decoder_nvme_bytes;
    plan.overall_hide_ratio = (plan.total_nvme_ms > 0.0)
        ? std::max(0.0, std::min(1.0, 1.0 - (plan.total_exposed_nvme_ms / plan.total_nvme_ms)))
        : 1.0;

    if (sweep_layers == 0u && sparse_layers == 0u) {
        plan.dominant_strategy = PrefillStrategy::AllResident;
    } else if (sparse_layers > sweep_layers) {
        plan.dominant_strategy = PrefillStrategy::SparseDemand;
    } else {
        plan.dominant_strategy = PrefillStrategy::Paired32kDoubleBankSweep;
    }

    plan.valid = (plan.ced_decoder_sweeps <= 1u);
    plan.reject_reason = plan.valid ? "ok" : "ced_sweep_invariant_violated";
    return plan;
}

// Wave B3: Zero-extra-RAM Layer-Major Super-Chunk Encoder Sweep Planner (32K S=2 / 64K S=4 / Coalesced C4 S=2..3).
// Computes exact encoder NVMe sweep count & savings when combining S x 16K sub-chunks under ONE Layer-Major
// L0..L19 sweep with zero-partials ascending-eid waves (0 MiB extra permanent RAM).
struct SuperChunkSweepSummary {
    bool     valid                      = false;
    uint32_t total_tokens               = 0u;
    uint32_t subchunk_m                 = kSubchunk16k;
    uint32_t subchunks_per_superchunk   = 1u; // S in {1, 2, 3, 4}
    uint32_t num_superchunk_sweeps      = 0u;
    uint32_t baseline_16k_sweeps        = 0u;
    uint32_t encoder_sweeps_saved       = 0u;
    uint32_t ced_decoder_sweeps         = 0u; // Guaranteed <= 1
    bool     uses_h4_b                  = false;
    bool     compatible_with_slicing    = true;
    uint64_t extra_permanent_ram_bytes  = 0ULL; // Strictly 0 B
};

inline SuperChunkSweepSummary plan_layer_major_superchunk_sweeps(
    uint32_t total_tokens,
    uint32_t subchunk_m,
    uint32_t resident_decoders,
    bool coalesced_multislot = false,
    bool any_decoder_cold = true
) noexcept {
    SuperChunkSweepSummary s{};
    s.total_tokens              = total_tokens;
    s.subchunk_m                = (subchunk_m > 0u) ? subchunk_m : kSubchunk16k;
    s.extra_permanent_ram_bytes = 0ULL;
    if (total_tokens == 0u) return s;

    s.baseline_16k_sweeps = (total_tokens + s.subchunk_m - 1u) / s.subchunk_m;
    uint32_t max_s = (resident_decoders == 0u) ? 4u : (coalesced_multislot ? 3u : 2u);
    s.subchunks_per_superchunk = std::min(s.baseline_16k_sweeps, max_s);
    if (s.subchunks_per_superchunk == 0u) s.subchunks_per_superchunk = 1u;

    s.num_superchunk_sweeps =
        (s.baseline_16k_sweeps + s.subchunks_per_superchunk - 1u) / s.subchunks_per_superchunk;
    s.encoder_sweeps_saved =
        (s.baseline_16k_sweeps > s.num_superchunk_sweeps)
            ? (s.baseline_16k_sweeps - s.num_superchunk_sweeps)
            : 0u;
    s.ced_decoder_sweeps      = any_decoder_cold ? 1u : 0u;
    s.uses_h4_b               = (s.subchunks_per_superchunk > 2u);
    s.compatible_with_slicing = (s.subchunks_per_superchunk <= 3u);
    s.valid                   = (s.ced_decoder_sweeps <= 1u) &&
                                (resident_decoders == 0u || s.compatible_with_slicing);
    return s;
}

} // namespace ds41::tp2_prefill
