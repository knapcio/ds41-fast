#pragma once
// ============================================================================
// include/ds41_c1_tree_cost_v2.hpp — C1 Tree Cost v2 & Bias-Corrected
//   Closed-Loop Renewal-Rate Controller (100% Lossless / TVD=0 / BINV=1 Safe)
//
// Default ON via DS41_C1_TREE_COST_V2 (default 1 since v0.11.0; explicit 0 = bit-exact v0.8.0).
//
// Addresses four measured cost/control errors in stock v0.8.0 C1 tree planning:
//   1. Non-linear measured v0.8.0 T(M=1..8) step curve (21.00..34.87 ms) with
//      long-context KV floor shift, replacing the stale v0.7.4 GLP-on anchor.
//   2. Calibrated sibling (1.78 ms) and Y-continuation (1.89 ms) marginal costs
//      instead of 1.46-expert (~1.10 ms) underpricing.
//   3. Bias-corrected closed-loop renewal hurdle with low-exposure neutral
//      shrinkage:
//        b_hat = clamp((tau0 + EMA(act_spec)) / (tau0 + EMA(pred_spec)), lo, hi)
//        lambda_eff = clamp(alpha * (1000 * EMA(emit) / EMA(T_hat)) / b_hat, min, max)
//      Zero-exposure (K=0) steps update renewal rate without decaying bias EMAs,
//      preventing K=0 lock-in. Uses deterministic modeled step time by default
//      so BINV=1 stays bit-exact with zero wall-clock jitter.
//   4. Measured T(M) curve for T=0 greedy adaptive-K, replacing 19.0 + 3.0*k.
// ============================================================================

#include "ds41_c1_decode.hpp"
#include "ds41_top16_bayes_weights.hpp"
#include "ds41_tp3_cost_scale.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ds41::c1 {

struct TreeCostV2Config {
    static constexpr int kMaxM = 9;
    // Measured v0.8.0 b.rank0.log total step medians (GPU + gaps, ms) for M=1..8,
    // plus a conservative M=9 (K=8) prior (38.50 ms) until live GB10 sweep calibrates it.
    static constexpr double kDefaultStepMs[kMaxM + 1] = {
        0.0, 21.00, 23.42, 25.89, 27.78, 29.85, 31.77, 33.59, 34.87, 38.50
    };
    static constexpr double kDefaultSiblingMs      = 1.78;
    static constexpr double kDefaultContMs         = 1.89;
    static constexpr double kDefaultRenewalAlpha   = 1.00;
    static constexpr double kDefaultBiasLo         = 0.55;
    static constexpr double kDefaultBiasHi         = 1.15;
    static constexpr double kDefaultBiasPriorSpec  = 0.50; // Bayesian neutral-bias exposure prior (tok)
    static constexpr double kDefaultEmaDecay       = 0.10;
    static constexpr double kDefaultPriorWeight    = 6.0;
    static constexpr double kDefaultInitTps        = 90.0;
    static constexpr double kDefaultMinTps         = 20.0;
    static constexpr double kDefaultMaxTps         = 180.0;
    static constexpr double kDefaultPlantAlpha     = 0.12;

    bool   enabled                 = false;
    bool   closed_loop             = true;
    bool   bias_correct            = true;
    bool   plant_id                = false;
    bool   k8_unlocked             = false; // DS41_C1_K8_UNLOCK_TP3 (three ranks): K=8 needs no 5% lead for its first try
    bool   has_explicit_step_ms    = false; // True when DS41_C1_TREE_COST_V2_MS / DS41_C1_TREE_V2_STEP_MS parsed
    bool   has_explicit_sibling_ms = false; // True when DS41_C1_TREE_V2_SIBLING_MS parsed
    bool   has_explicit_cont_ms    = false; // True when DS41_C1_TREE_V2_CONT_MS parsed
    bool   stream_prices           = false; // DS41_STREAM_PRICES: the measured offload prices of one stream
    int    offload_world           = 0;     // 1 or 2 when the NVMe offload prices of that rank count are in use, else 0
    double step_ms[kMaxM + 1] = {
        0.0, 21.00, 23.42, 25.89, 27.78, 29.85, 31.77, 33.59, 34.87, 38.50
    };
    double sibling_ms      = kDefaultSiblingMs;
    double cont_ms         = kDefaultContMs;
    double renewal_alpha   = kDefaultRenewalAlpha;
    double bias_lo         = kDefaultBiasLo;
    double bias_hi         = kDefaultBiasHi;
    double bias_prior_spec = kDefaultBiasPriorSpec;
    double ema_decay       = kDefaultEmaDecay;
    double prior_weight    = kDefaultPriorWeight;
    double init_tps        = kDefaultInitTps;
    double former_init_tps = kDefaultInitTps; // the same at the former prices, see for_step()
    double min_tps         = kDefaultMinTps;
    double max_tps         = kDefaultMaxTps;
    double plant_alpha     = kDefaultPlantAlpha;

    // Limits of the prices. One rank needs wider ones: with many misses its nine-row step passes 250 ms,
    // where a cut-off table would call the last rows free, and it can emit less than 20 tokens/s.
    // The same holds for the prices of one stream on two ranks (285 ms for nine rows at 50 % misses).
    double max_step_ms() const noexcept { return offload_world == 1 ? 600.0 : stream_prices ? 300.0 : 250.0; }
    double max_row_ms() const noexcept { return offload_world == 1 ? 40.0 : offload_world == 2 ? 20.0 : 5.0; }
    double default_min_tps() const noexcept { return offload_world == 1 ? 5.0 : kDefaultMinTps; }

    static int64_t quant_us(double ms) noexcept {
        return std::llround(ms * 1000.0);
    }

    static int64_t quant_1e4(double x) noexcept {
        return std::llround(x * 10000.0);
    }

    // Quantize all effective parameters once to their canonical grid so every
    // consumer (sampled planner, greedy planner, EMA, startup digest) observes
    // identical values and two distinct effective configs can never collide.
    void canonicalize() noexcept {
        for (int i = 1; i <= kMaxM; ++i) {
            step_ms[i] = static_cast<double>(quant_us(std::clamp(step_ms[i], 5.0, max_step_ms()))) / 1000.0;
        }
        // Enforce non-decreasing step_ms[1..kMaxM].
        for (int i = 2; i <= kMaxM; ++i) {
            if (step_ms[i] < step_ms[i - 1]) step_ms[i] = step_ms[i - 1];
        }
        sibling_ms      = static_cast<double>(quant_us(std::clamp(sibling_ms, 0.50, max_row_ms()))) / 1000.0;
        cont_ms         = static_cast<double>(quant_us(std::clamp(cont_ms, 0.50, max_row_ms()))) / 1000.0;
        renewal_alpha   = static_cast<double>(quant_1e4(std::clamp(renewal_alpha, 0.50, 1.25))) / 10000.0;
        bias_lo         = static_cast<double>(quant_1e4(std::clamp(bias_lo, 0.30, 1.00))) / 10000.0;
        bias_hi         = static_cast<double>(quant_1e4(std::clamp(bias_hi, 1.00, 1.50))) / 10000.0;
        bias_prior_spec = static_cast<double>(quant_1e4(std::clamp(bias_prior_spec, 0.05, 5.00))) / 10000.0;
        ema_decay       = static_cast<double>(quant_1e4(std::clamp(ema_decay, 0.01, 0.50))) / 10000.0;
        prior_weight    = static_cast<double>(quant_1e4(std::clamp(prior_weight, 1.0, 50.0))) / 10000.0;
        init_tps        = static_cast<double>(quant_1e4(std::clamp(init_tps, default_min_tps(), 200.0))) / 10000.0;
        former_init_tps = static_cast<double>(quant_1e4(std::clamp(former_init_tps, default_min_tps(), 200.0))) / 10000.0;
        min_tps         = static_cast<double>(quant_1e4(std::clamp(min_tps, 5.0, 150.0))) / 10000.0;
        max_tps         = static_cast<double>(quant_1e4(std::clamp(max_tps, min_tps, 400.0))) / 10000.0;
        plant_alpha     = static_cast<double>(quant_1e4(std::clamp(plant_alpha, 0.01, 0.50))) / 10000.0;
    }

    static double parse_double(const char* name, double def, double lo, double hi) noexcept {
        const char* v = std::getenv(name);
        if (!v || !*v) return def;
        char* end = nullptr;
        const double d = std::strtod(v, &end);
        if (end == v || !std::isfinite(d) || d < lo || d > hi) return def;
        return d;
    }

    static bool parse_bool(const char* name, bool def) noexcept {
        const char* v = std::getenv(name);
        if (!v || !*v) return def;
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
            std::strcmp(v, "yes") == 0 || std::strcmp(v, "on") == 0) {
            return true;
        }
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
            std::strcmp(v, "no") == 0 || std::strcmp(v, "off") == 0) {
            return false;
        }
        return def;
    }

    // Optional override via "1:21.0,2:23.42,...,9:38.50" (key:value pairs, M=1..9)
    // OR positional CSV "21.0,23.42,...,34.87[,38.50]" (8-entry backward-compat or 9-entry).
    // Validates monotonicity of the ENTIRE resulting step_ms[1..kMaxM] table
    // (including singleton overrides!) and quantizes to exact microseconds.
    bool apply_step_ms_spec(const char* spec) noexcept {
        if (!spec || !*spec) return false;
        double parsed[kMaxM + 1];
        bool has_val[kMaxM + 1]{};
        for (int i = 0; i <= kMaxM; ++i) parsed[i] = step_ms[i];

        const bool has_colon = (std::strchr(spec, ':') != nullptr);
        if (!has_colon) {
            // Positional CSV: accept either 8 entries (M=1..8, backward-compat) or 9 entries (M=1..9).
            int idx = 0;
            const char* p = spec;
            while (*p != '\0') {
                while (*p == ' ' || *p == '\t' || *p == ',') ++p;
                if (*p == '\0') break;
                if (idx >= kMaxM) return false;
                char* end_ms = nullptr;
                const double msv = std::strtod(p, &end_ms);
                if (!end_ms || end_ms == p || !std::isfinite(msv) || msv < 5.0 || msv > max_step_ms()) {
                    return false;
                }
                ++idx;
                parsed[idx] = static_cast<double>(quant_us(msv)) / 1000.0;
                has_val[idx] = true;
                p = end_ms;
                while (*p == ' ' || *p == '\t') ++p;
                if (*p != '\0' && *p != ',') return false;
            }
            if (idx != 8 && idx != 9) return false;
            for (int i = 2; i <= idx; ++i) {
                if (parsed[i] < parsed[i - 1]) return false;
            }
            if (idx == 8) {
                // Backward-compatible 8-entry table: preserve conservative M=9 prior if
                // monotone, otherwise extrapolate smoothly from M=7..8 slope.
                const double slope = std::max(0.25, parsed[8] - parsed[7]);
                const double extrap = static_cast<double>(quant_us(std::min(max_step_ms(), parsed[8] + slope))) / 1000.0;
                parsed[9] = std::max(parsed[9], extrap);
            }
            for (int i = 2; i <= kMaxM; ++i) {
                if (parsed[i] < parsed[i - 1]) return false;
            }
            for (int i = 1; i <= kMaxM; ++i) step_ms[i] = parsed[i];
            return true;
        }

        int count = 0;
        const char* p = spec;
        while (*p != '\0') {
            while (*p == ' ' || *p == '\t' || *p == ',') ++p;
            if (*p == '\0') break;
            char* end_m = nullptr;
            const long mv = std::strtol(p, &end_m, 10);
            if (!end_m || end_m == p || *end_m != ':' || mv < 1 || mv > kMaxM) return false;
            char* end_ms = nullptr;
            const double msv = std::strtod(end_m + 1, &end_ms);
            if (!end_ms || end_ms == end_m + 1 || !std::isfinite(msv) || msv < 5.0 || msv > max_step_ms()) {
                return false;
            }
            parsed[mv] = static_cast<double>(quant_us(msv)) / 1000.0;
            has_val[mv] = true;
            ++count;
            p = end_ms;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p != '\0' && *p != ',') return false;
        }
        if (count <= 0) return false;
        int prev_m = -1;
        int first_m = -1;
        int last_m = -1;
        for (int i = 1; i <= kMaxM; ++i) {
            if (!has_val[i]) continue;
            if (prev_m >= 1 && parsed[i] < parsed[prev_m]) return false;
            prev_m = i;
            if (first_m < 0) first_m = i;
            last_m = i;
        }
        if (first_m >= 1 && last_m > first_m) {
            int left = first_m;
            for (int right = first_m + 1; right <= last_m; ++right) {
                if (!has_val[right]) continue;
                const double slope = (parsed[right] - parsed[left]) / static_cast<double>(right - left);
                for (int mid = left + 1; mid < right; ++mid) {
                    parsed[mid] = static_cast<double>(quant_us(
                        parsed[left] + slope * static_cast<double>(mid - left))) / 1000.0;
                    has_val[mid] = true;
                }
                left = right;
            }
            if (first_m > 1) {
                const double slope = std::max(0.25, parsed[first_m + 1] - parsed[first_m]);
                for (int i = first_m - 1; i >= 1; --i) {
                    parsed[i] = static_cast<double>(quant_us(std::max(5.0, parsed[i + 1] - slope))) / 1000.0;
                }
            }
            if (last_m < kMaxM) {
                const double slope = std::max(0.25, parsed[last_m] - parsed[last_m - 1]);
                for (int i = last_m + 1; i <= kMaxM; ++i) {
                    parsed[i] = static_cast<double>(quant_us(std::min(max_step_ms(), parsed[i - 1] + slope))) / 1000.0;
                }
            }
        }
        // Validate monotonicity across the ENTIRE table (catches non-monotone singletons too!).
        for (int i = 2; i <= kMaxM; ++i) {
            if (parsed[i] < parsed[i - 1]) return false;
        }
        for (int i = 1; i <= kMaxM; ++i) step_ms[i] = parsed[i];
        return true;
    }

    // One stream with offload: every further row costs about the same (measured), so the rows lie on a straight line.
    void scale_step_ms(const tp3_cost::Scale& s) noexcept {
        constexpr double row_ms = (kDefaultStepMs[8] - kDefaultStepMs[1]) / 7.0;
        for (int m = 1; m <= kMaxM; ++m) {
            step_ms[m] = s.step(stream_prices ? kDefaultStepMs[1] + (m - 1) * row_ms : kDefaultStepMs[m], kDefaultStepMs[1]);
        }
        if (k8_unlocked && !stream_prices) step_ms[9] = step_ms[8] * tp3_cost::kM9OverM8;
    }

    const tp3_cost::OffloadScale& offload_prices() const noexcept {
        return stream_prices ? tp3_cost::stream_scale(offload_world) : tp3_cost::offload_scale(offload_world);
    }

    // The environment is read after this, so an explicit value always wins.
    void scale_defaults(const tp3_cost::Scale& s) noexcept {
        scale_step_ms(s);
        if (!s.on()) return;
        sibling_ms = kDefaultSiblingMs * s.expert;
        cont_ms    = kDefaultContMs * s.expert;
        init_tps   = kDefaultInitTps * kDefaultStepMs[6] / step_ms[6]; // K = 5
    }

    static TreeCostV2Config from_env(const tp3_cost::Scale& scale = {}, int world = 4) noexcept {
        TreeCostV2Config cfg{};
        cfg.offload_world   = (ds41::tp::uses_nvme_offload(world) && scale.on()) ? world : 0;
        cfg.stream_prices   = cfg.offload_world != 0 && parse_bool("DS41_STREAM_PRICES", true);
        cfg.k8_unlocked     = tp3_cost::k8_unlock_from_env(world);
        TreeCostV2Config estimated{};
        estimated.k8_unlocked = cfg.k8_unlocked;
        estimated.scale_defaults(scale);
        cfg.scale_defaults(cfg.stream_prices ? tp3_cost::scale_at(cfg.offload_prices(), cfg.offload_prices().init_p_cold) : scale);
        cfg.enabled         = default_on(std::getenv("DS41_C1_TREE_COST_V2"));
        cfg.closed_loop     = parse_bool("DS41_C1_TREE_V2_CLOSED_LOOP", true);
        cfg.bias_correct    = parse_bool("DS41_C1_TREE_V2_BIAS_CORRECT", true);
        cfg.plant_id        = opt_in(std::getenv("DS41_C1_TREE_V2_PLANT_ID"));
        {
            const double prev_sib = cfg.sibling_ms;
            cfg.sibling_ms = parse_double("DS41_C1_TREE_V2_SIBLING_MS", cfg.sibling_ms, 0.50, cfg.max_row_ms());
            if (const char* v = std::getenv("DS41_C1_TREE_V2_SIBLING_MS"); v && *v) {
                char* end = nullptr;
                const double d = std::strtod(v, &end);
                cfg.has_explicit_sibling_ms = (end != v && *end == '\0' && std::isfinite(d));
            }
            (void)prev_sib;
        }
        {
            const double prev_cont = cfg.cont_ms;
            cfg.cont_ms = parse_double("DS41_C1_TREE_V2_CONT_MS", cfg.cont_ms, 0.50, cfg.max_row_ms());
            if (const char* v = std::getenv("DS41_C1_TREE_V2_CONT_MS"); v && *v) {
                char* end = nullptr;
                const double d = std::strtod(v, &end);
                cfg.has_explicit_cont_ms = (end != v && *end == '\0' && std::isfinite(d));
            }
            (void)prev_cont;
        }
        cfg.renewal_alpha   = parse_double("DS41_C1_TREE_V2_RENEWAL_ALPHA", kDefaultRenewalAlpha, 0.50, 1.25);
        cfg.bias_lo         = parse_double("DS41_C1_TREE_V2_BIAS_LO", kDefaultBiasLo, 0.30, 1.00);
        cfg.bias_hi         = parse_double("DS41_C1_TREE_V2_BIAS_HI", kDefaultBiasHi, 1.00, 1.50);
        cfg.bias_prior_spec = parse_double("DS41_C1_TREE_V2_BIAS_PRIOR_SPEC", kDefaultBiasPriorSpec, 0.05, 5.00);
        cfg.ema_decay       = parse_double("DS41_C1_TREE_V2_EMA_DECAY", kDefaultEmaDecay, 0.01, 0.50);
        cfg.prior_weight    = parse_double("DS41_C1_TREE_V2_PRIOR_WEIGHT", kDefaultPriorWeight, 1.0, 50.0);
        cfg.former_init_tps = parse_double("DS41_C1_TREE_V2_INIT_TPS", estimated.init_tps, cfg.default_min_tps(), 200.0);
        cfg.init_tps        = parse_double("DS41_C1_TREE_V2_INIT_TPS", cfg.init_tps, cfg.default_min_tps(), 200.0);
        cfg.min_tps         = parse_double("DS41_C1_TREE_V2_MIN_TPS", cfg.default_min_tps(), 5.0, 150.0);
        cfg.max_tps         = parse_double("DS41_C1_TREE_V2_MAX_TPS", kDefaultMaxTps, cfg.min_tps, 400.0);
        cfg.plant_alpha     = parse_double("DS41_C1_TREE_V2_PLANT_ALPHA", kDefaultPlantAlpha, 0.01, 0.50);
        if (const char* spec = std::getenv("DS41_C1_TREE_COST_V2_MS"); spec && *spec) {
            if (cfg.apply_step_ms_spec(spec)) cfg.has_explicit_step_ms = true;
        }
        if (const char* spec = std::getenv("DS41_C1_TREE_V2_STEP_MS"); spec && *spec) {
            if (cfg.apply_step_ms_spec(spec)) cfg.has_explicit_step_ms = true;
        }
        cfg.canonicalize();
        return cfg;
    }

    // The same config with the NVMe offload prices for the lockstep miss rate `p_cold` (one or two ranks,
    // two if the config was not built with offload prices). No clock is read, so all ranks agree.
    // Explicit environment values stay.
    TreeCostV2Config with_tp2_p_cold(double p_cold) const noexcept {
        TreeCostV2Config out = *this;
        if (!out.enabled) return out;
        if (out.offload_world == 0) out.offload_world = 2;
        const auto s = tp3_cost::scale_at(out.offload_prices(), p_cold);
        if (!out.has_explicit_step_ms) out.scale_step_ms(s);
        if (!out.has_explicit_sibling_ms) {
            out.sibling_ms = kDefaultSiblingMs * s.expert;
        }
        if (!out.has_explicit_cont_ms) {
            out.cont_ms = kDefaultContMs * s.expert;
        }
        out.canonicalize();
        return out;
    }

    // The prices of one step. The ones measured with one stream hold only while one request is live: with several, the
    // scheduler can still hand out a batch of one, so `before_split` counts the runnable requests before it split them.
    // They are for greedy requests: the planner of sampled ones estimates each draft differently, and there they gained
    // nothing. `p_cold` < 0: no miss rate is measured, the assumed one stays.
    TreeCostV2Config for_step(double p_cold, int live, int before_split, bool greedy) const noexcept {
        TreeCostV2Config out = *this;
        const bool former = stream_prices && !(live == 1 && before_split == 1 && greedy);
        if (former) {
            out.stream_prices = false;
            out.init_tps      = former_init_tps;
        }
        if (p_cold >= 0.0) return out.with_tp2_p_cold(p_cold);
        return former ? out.with_tp2_p_cold(out.offload_prices().init_p_cold) : out;
    }

    int64_t sibling_us() const noexcept { return quant_us(sibling_ms); }
    int64_t cont_us() const noexcept { return quant_us(cont_ms); }

    double primary_ms(int k, const double* plant_t_ms = nullptr) const noexcept {
        const int m = std::clamp(1 + k, 1, kMaxM);
        const double* tbl = plant_t_ms ? plant_t_ms : step_ms;
        return tbl[m];
    }

    int64_t step_us(int k, int forks, int cont = 0, int64_t kv_delta_us = 0,
                    int64_t route_corr_us = 0, const double* plant_t_ms = nullptr) const noexcept {
        const int64_t base = quant_us(primary_ms(k, plant_t_ms))
                           + (kv_delta_us > 0 ? kv_delta_us : 0);
        const int64_t raw = base + static_cast<int64_t>(forks) * sibling_us()
                          + static_cast<int64_t>(cont) * cont_us() + route_corr_us;
        return raw > 1000 ? raw : 1000;
    }

    // Canonical FNV-1a digest over the EXACT quantized effective values for TP4
    // startup agreement (returns 0 when disabled).
    uint64_t digest_u64() const noexcept {
        if (!enabled) return 0ULL;
        TreeCostV2Config c = *this;
        c.canonicalize();
        uint64_t h = 14695981039346656037ULL;
        auto mix_u64 = [&h](uint64_t v) noexcept {
            for (int i = 0; i < 8; ++i) {
                h ^= static_cast<uint64_t>((v >> (8 * i)) & 0xFFu);
                h *= 1099511628211ULL;
            }
        };
        auto mix_us = [&](double ms) noexcept { mix_u64(static_cast<uint64_t>(quant_us(ms))); };
        auto mix_q4 = [&](double x) noexcept { mix_u64(static_cast<uint64_t>(quant_1e4(x))); };
        mix_u64(0x5452454556320003ULL); // "TREEV2\x00\x03" (M=1..9 table)
        mix_u64((c.enabled ? 1ULL : 0ULL) | (c.closed_loop ? 2ULL : 0ULL) |
                (c.bias_correct ? 4ULL : 0ULL) | (c.plant_id ? 8ULL : 0ULL));
        for (int i = 1; i <= kMaxM; ++i) mix_us(c.step_ms[i]);
        mix_us(c.sibling_ms);
        mix_us(c.cont_ms);
        mix_q4(c.renewal_alpha);
        mix_q4(c.bias_lo);
        mix_q4(c.bias_hi);
        mix_q4(c.bias_prior_spec);
        mix_q4(c.ema_decay);
        mix_q4(c.prior_weight);
        mix_q4(c.init_tps);
        mix_q4(c.min_tps);
        mix_q4(c.max_tps);
        mix_q4(c.plant_alpha);
        if (c.k8_unlocked) mix_u64(0x4B38554E4C4F434BULL); // "K8UNLOCK"
        if (c.stream_prices) {
            mix_u64(0x53545245414D5052ULL); // "STREAMPR": also decides about the dead-row limit
            mix_q4(c.former_init_tps);      // sampled requests start with it
        }
        return h;
    }
};

// Optional bounded online EWMA plant-ID table for T(M=1..9) (rank-0 only,
// updated strictly from pure-primary steps when plant_id=1 && !binv_exact).
struct TreePlantIdTable {
    static constexpr int kMaxM = TreeCostV2Config::kMaxM;
    double   t_ms[kMaxM + 1]      = {0.0, 21.00, 23.42, 25.89, 27.78, 29.85, 31.77, 33.59, 34.87, 38.50};
    uint64_t obs_count[kMaxM + 1] = {};
    double   max_ms               = TreeCostV2Config{}.max_step_ms(); // the limit of the seeded table

    void seed(const TreeCostV2Config& cfg) noexcept {
        max_ms = cfg.max_step_ms();
        for (int i = 0; i <= kMaxM; ++i) {
            t_ms[i] = cfg.step_ms[i];
            obs_count[i] = 0u;
        }
    }

    bool observe_primary_step(int m_prim, double wall_ms, double alpha) noexcept {
        if (m_prim < 1 || m_prim > kMaxM) return false;
        if (!std::isfinite(wall_ms) || wall_ms <= 0.0) return false;
        const double cur = t_ms[m_prim];
        const double abs_c = std::clamp(wall_ms, 5.0, max_ms);
        const double safe = std::clamp(abs_c, std::max(5.0, cur * 0.50), std::min(max_ms, cur * 2.00));
        const double a = std::clamp(alpha, 0.01, 0.50);
        const double upd = (1.0 - a) * cur + a * safe;
        const double delta = upd - cur;
        t_ms[m_prim] = upd;
        ++obs_count[m_prim];
        if (delta != 0.0) {
            const double shift = 0.5 * delta;
            for (int m = 1; m <= kMaxM; ++m) {
                if (m != m_prim && obs_count[m] == 0u) {
                    t_ms[m] = std::clamp(t_ms[m] + shift, 5.0, max_ms);
                }
            }
        }
        // Enforce monotonicity across ALL buckets (observed and unobserved) around m_prim.
        for (int m = m_prim + 1; m <= kMaxM; ++m) {
            const double min_next = (obs_count[m] == 0u) ? (t_ms[m - 1] + 0.25) : t_ms[m - 1];
            if (t_ms[m] < min_next) {
                t_ms[m] = std::min(max_ms, min_next);
            }
        }
        for (int m = m_prim - 1; m >= 1; --m) {
            const double max_prev = (obs_count[m] == 0u) ? (t_ms[m + 1] - 0.25) : t_ms[m + 1];
            if (t_ms[m] > max_prev) {
                t_ms[m] = std::max(5.0, max_prev);
            }
        }
        return true;
    }
};

// Strictly per-request closed-loop renewal & bias-calibration tracker.
// Lives inside RequestSpecState (zero cross-request leakage, 100% BINV=1 deterministic
// when driven by modeled step time!).
struct TreeRenewalState {
    bool     active        = false;
    uint64_t steps         = 0u;
    uint64_t bias_steps    = 0u;
    double   ema_emit      = 2.70;
    double   ema_ms        = 30.0;
    double   ema_pred_spec = 0.0;
    double   ema_act_spec  = 0.0;

    void reset(const TreeCostV2Config& cfg = TreeCostV2Config{}) noexcept {
        active        = cfg.enabled;
        steps         = 0u;
        bias_steps    = 0u;
        ema_ms        = cfg.offload_world != 0 ? std::clamp(cfg.step_ms[6], 5.0, cfg.max_step_ms()) : 30.0;
        ema_emit      = std::max(1.0, cfg.init_tps * (ema_ms * 0.001));
        // Start bias EMAs at 0 so the Bayesian prior tau0 / tau0 = 1.0 governs
        // neutrally until genuine speculative exposure (pred_spec > 0) arrives.
        ema_pred_spec = 0.0;
        ema_act_spec  = 0.0;
    }

    // Bayesian neutral-prior bias estimate:
    //   b_hat = clamp((tau0 + ema_act_spec) / (tau0 + ema_pred_spec), bias_lo, bias_hi)
    // Shrinks smoothly to 1.0 when speculative exposure is zero or tiny, while
    // genuine misses under non-trivial exposure (E_hat > 1) still reduce b_hat.
    double current_bias_ratio(const TreeCostV2Config& cfg) const noexcept {
        if (!cfg.bias_correct) return 1.0;
        const double tau0 = std::max(0.05, cfg.bias_prior_spec);
        const double raw = (tau0 + std::max(0.0, ema_act_spec)) /
                           (tau0 + std::max(0.0, ema_pred_spec));
        return std::clamp(raw, cfg.bias_lo, cfg.bias_hi);
    }

    double current_hurdle_tps(const TreeCostV2Config& cfg) const noexcept {
        const double raw_tps = 1000.0 * ema_emit / std::max(1.0, ema_ms);
        double lam = cfg.renewal_alpha * raw_tps;
        if (cfg.bias_correct) {
            lam /= current_bias_ratio(cfg);
        }
        return std::clamp(lam, cfg.min_tps, cfg.max_tps);
    }

    top16_bayes::RenewalRate effective_hurdle(
        const TreeCostV2Config& cfg,
        top16_bayes::RenewalRate fallback_hurdle
    ) const noexcept {
        if (!cfg.enabled || !cfg.closed_loop) return fallback_hurdle;
        const double tps = current_hurdle_tps(cfg);
        return top16_bayes::RenewalRate::from(static_cast<float>(tps), 1000000);
    }

    void observe_step(
        const TreeCostV2Config& cfg,
        int emitted_tokens,
        double pred_expected_emit,
        double step_ms_used,
        bool sampled_step
    ) noexcept {
        if (!cfg.enabled) return;
        if (emitted_tokens < 1 || !std::isfinite(step_ms_used) || step_ms_used <= 0.0) return;
        active = true;
        ++steps;
        const double inv_n = 1.0 / (cfg.prior_weight + static_cast<double>(steps));
        const double a = (inv_n > cfg.ema_decay) ? inv_n : cfg.ema_decay;
        const double e = static_cast<double>(emitted_tokens);
        const double ms_c = std::clamp(step_ms_used, 5.0, std::max(500.0, cfg.max_step_ms()));
        ema_emit = (1.0 - a) * ema_emit + a * e;
        ema_ms   = (1.0 - a) * ema_ms   + a * ms_c;
        // Update bias calibration ONLY on sampled steps with genuine speculative
        // exposure (pred_expected_emit > 1). Zero-exposure K=0 steps carry no
        // probability-calibration evidence and must not decay bias EMAs.
        if (sampled_step && std::isfinite(pred_expected_emit) && pred_expected_emit > 1.0 + 1e-6) {
            ++bias_steps;
            const double inv_b = 1.0 / (cfg.prior_weight + static_cast<double>(bias_steps));
            const double ab = (inv_b > cfg.ema_decay) ? inv_b : cfg.ema_decay;
            const double p_spec = pred_expected_emit - 1.0;
            const double a_spec = std::max(0.0, e - 1.0);
            ema_pred_spec = (1.0 - ab) * ema_pred_spec + ab * p_spec;
            ema_act_spec  = (1.0 - ab) * ema_act_spec  + ab * a_spec;
        }
    }

    uint64_t digest_u64() const noexcept {
        if (!active) return 0ULL;
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&h](const void* p, size_t n) noexcept {
            const auto* b = static_cast<const uint8_t*>(p);
            for (size_t i = 0; i < n; ++i) {
                h ^= static_cast<uint64_t>(b[i]);
                h *= 1099511628211ULL;
            }
        };
        mix(&steps, sizeof(steps));
        mix(&bias_steps, sizeof(bias_steps));
        mix(&ema_emit, sizeof(ema_emit));
        mix(&ema_ms, sizeof(ema_ms));
        mix(&ema_pred_spec, sizeof(ema_pred_spec));
        mix(&ema_act_spec, sizeof(ema_act_spec));
        return h;
    }
};

} // namespace ds41::c1
