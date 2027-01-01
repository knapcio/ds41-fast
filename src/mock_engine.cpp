#include "ds41_fast.h"
#include "ds41_config.h"
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_req_timing_table.hpp"
#include "ds41_dual_glp.hpp"
#include "ds41_glp.hpp"
#include "ds41_grammar_mask.hpp"
#include "ds41_kv_state.hpp"
#include "ds41_sampler.hpp"
#include "ds41_sched.hpp"
#include "ds41_spec.hpp"
#include "ds41_tp2_idle_load.hpp"
#include "ds41_vision_inject.hpp"
#include "ds41_vision_job.hpp"
#include "ds41_vision_tp.hpp"
#include "ds41_prefix_image.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

struct MockReq {
    ds41_req_params_t params{};
    ds41::TokenFilter filter;
    std::vector<int32_t> prompt;
    int32_t generated = 0;
    int32_t prefill_done = 0;
    uint32_t prefill_wait_turns = 0;
    uint64_t admit_serial = 0;
    bool cancelled = false;
    bool ignore_eos = false;
    bool glp_active = false;
    uint64_t cache_ns_id = ds41::glp::kStockCacheNamespaceId;
    bool stepped = false;
    std::chrono::steady_clock::time_point admitted_tp{};
    std::chrono::steady_clock::time_point read_start_tp{};
    ds41_prefix_info_t prefix{};
    ds41::CedKvStateMachine kv;
    ds41::grammar::GrammarController grammar;
};

struct MockPrefixEntry {
    uint64_t namespace_id = 0ULL;
    uint64_t salt_id = 0ULL;
    std::vector<int32_t> prompt;
    ds41::prefix_image::Marks images;
};

// Mock only: what the tests of the vision jobs can set (ds41_mock_vision_async).
struct ds41_mock_vision_t {
    uint32_t enable;      // as DS41_VISION_ASYNC=1 at creation
    uint32_t unit_us;     // time of one unit on the clock of the mock encoder; five of 8 ms fill the default slice
    uint32_t sleep_us;    // real time of one unit
    uint32_t fail_unit;   // this unit of every job fails (UINT32_MAX = none)
    uint32_t lost_unit;   // the GPU wait after this unit fails (UINT32_MAX = none)
    uint32_t lost_begin;  // 1: the engine is lost while a job is started
    uint64_t avail_mib;   // MemAvailable of the memory check
};

struct ds41_engine_t {
    ds41_init_cfg_t cfg{};
    ds41::GlpFile glp_file{};
    uint16_t glp_steered_layers = 0u;
    uint64_t startup_digest = 0xD541121400000001ULL;
    uint64_t cache_namespace_id = ds41::glp::kStockCacheNamespaceId;
    bool glp_rr_prefer_steered = false;
    std::mutex mu;
    uint32_t steps = UINT32_MAX; // ds41_mock_steps
    uint32_t scorings = 0; // ds41_mock_scorings
    uint64_t lost_submit = 0; // ds41_mock_lost_submit
    uint32_t drafts = 0;   // ds41_mock_drafts
    uint32_t draft_seed = 0; // added to the seed of the target for them
    // ds41_mock_idle_load: the real timer of DS41_TP2_IDLE_LOAD, whose pieces move nothing.
    ds41::tp2_idle::IdleLoad idle_load;
    std::optional<uint64_t> work_ended_ns;
    uint32_t idle_began_ms = UINT32_MAX;
    std::unordered_map<uint64_t, MockReq> reqs;
    ds41::PrefillFairness prefill_fairness{};
    uint64_t next_admit_serial = 1ULL;
    ds41::ReqTimingTable req_timing;
    ds41_metrics_t metrics{};
    // Mock prefix cache: per-namespace recent prompts stand in for parked slots (LCP reuse).
    std::deque<MockPrefixEntry> parked;
    ds41_prefix_stats_t prefix_stats{};
    // DS41_VISION_ASYNC: the scheduler of the real engine on an encoder that only counts units.
    bool vision_async_enabled = false;
    bool vision_dp_auto_enabled = false;
    int vision_async_quantum_ms = ds41::vision_job::kQuantumDefaultMs;
    ds41::vision_job::JobTable vision_jobs;
    ds41::vision_job::CostModel vision_job_cost;
    ds41::vision_job::Cursor vision_units;
    ds41_mock_vision_t vision_mock{0u, 8000u, 0u, UINT32_MAX, UINT32_MAX, 0u, 1u << 20};
};

// Mock "encoder": rows are a function of the source identity, so a cached copy can be checked.
static uint16_t mock_feature(const ds41::prefix_image::SourceId& id, size_t i) {
    return static_cast<uint16_t>((id[i % 32u] << 8) ^ id[(i / 32u) % 32u] ^ (i * 40503u));
}
static size_t mock_feature_elems(const ds41_image_ref_t& im) {
    return static_cast<size_t>(im.span_len) * static_cast<size_t>(ds41::kHiddenSize);
}

static ds41::vision_job::MemoryView mock_vision_memory(const ds41_engine_t* engine) {
    return {true, engine->vision_mock.avail_mib, engine->cfg.min_free_ram_mib};
}

struct MockVisionGpu {
    ds41_engine_t* engine;
    ds41::vision_job::Clock::time_point clock = ds41::vision_job::Clock::now();

    bool join() { return true; }
    bool open(ds41::vision_job::Job& j, std::string*) { return engine->vision_units.begin(j.id, j.plan); }
    bool run(ds41::vision_job::Job& j, const ds41::vision_job::Ticket& t, std::string*) {
        if (engine->vision_units.reject_reason(t) != nullptr || !j.patches || t.seq == engine->vision_mock.fail_unit) return false;
        ++engine->vision_units.next;
        clock += std::chrono::microseconds(engine->vision_mock.unit_us);
        if (engine->vision_mock.sleep_us != 0u) std::this_thread::sleep_for(std::chrono::microseconds(engine->vision_mock.sleep_us));
        return true;
    }
    bool copy_rows(ds41::vision_job::Job& j, std::string*) {
        if (!engine->vision_units.complete()) return false;
        const size_t n = ds41::vision_job::span_elems(j.n_vit_h, j.n_vit_w);
        for (size_t i = 0u; i < n; ++i) j.rows[i] = mock_feature(j.source, i);
        return true;
    }
    bool sync() { return engine->vision_units.next == 0u || engine->vision_units.next - 1u != engine->vision_mock.lost_unit; }
    void close() { engine->vision_units.reset(); }
    ds41::vision_job::Clock::time_point now() const { return clock; }
};

static void mock_enable_vision_async(ds41_engine_t* engine) {
    if (engine->vision_async_enabled) return;
    engine->vision_async_enabled = true;
    engine->startup_digest = ds41::vision_job::fold_startup_agreement(
        engine->startup_digest, true, engine->vision_async_quantum_ms);
}

// Whether this step works. If not, it takes a nap without the lock: a loop of steps that holds the lock all the time keeps
// the test from ever getting it on Linux.
static bool mock_step_works(ds41_engine_t* engine) {
    {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->steps == UINT32_MAX) return true;
        if (engine->steps != 0u) {
            --engine->steps;
            return true;
        }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return false;
}

static ds41_status_t mock_vision_quantum(ds41_engine_t* engine) {
    if (!engine->vision_jobs.waits()) return DS41_OK;
    MockVisionGpu gpu{engine};
    const auto out = ds41::vision_job::run_quantum(engine->vision_jobs, engine->vision_job_cost, mock_vision_memory(engine),
                                                   engine->vision_async_quantum_ms, gpu);
    return out == ds41::vision_job::Outcome::Lost ? DS41_ERR_INTERNAL : DS41_OK;
}

static ds41_status_t mock_submit(ds41_engine_t* engine, const ds41_req_params_t* params,
                                 const int32_t* prompt_tokens, size_t prompt_len,
                                 ds41_image_ref_t* images, size_t num_images,
                                 const ds41_submit_opts_t* opts = nullptr,
                                 uint32_t* out_cached_tokens = nullptr);

static void mock_mark_read_started(ds41_engine_t* engine, uint64_t id, MockReq& r) noexcept {
    if (r.read_start_tp.time_since_epoch().count() != 0) return;
    const auto now = std::chrono::steady_clock::now();
    r.read_start_tp = now;
    if (r.admitted_tp.time_since_epoch().count() == 0) return;
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(now - r.admitted_tp).count();
    engine->req_timing.publish(id, us > 0 ? static_cast<uint64_t>(us) : 0ULL);
}

extern "C" {

// Not in ds41_fast.h: only this library has it.
ds41_status_t ds41_mock_vision_async(ds41_engine_t* engine, const ds41_mock_vision_t* set) {
    if (!engine || !set || engine->cfg.enable_vision == 0u) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->mu);
    engine->vision_mock = *set;
    if (set->enable != 0u) mock_enable_vision_async(engine);
    return DS41_OK;
}

// Not in ds41_fast.h: toggles DS41_CAP_VISION_DP_AUTO on the mock engine for frontend routing tests.
ds41_status_t ds41_mock_vision_dp_auto(ds41_engine_t* engine, uint32_t on) {
    if (!engine || engine->cfg.enable_vision == 0u) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->mu);
    engine->vision_dp_auto_enabled = (on != 0u);
    return DS41_OK;
}

// Not in ds41_fast.h either: the next `steps` steps work, all later ones do nothing until the next call (UINT32_MAX = no limit).
ds41_status_t ds41_mock_steps(ds41_engine_t* engine, uint32_t steps) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->mu);
    engine->steps = steps;
    return DS41_OK;
}

// Nor this: from now on every request drafts `drafts` tokens in each step. They are what it would draw without a grammar, or
// with `own_draw` a draw of their own from the same logits, of which the target refuses some.
ds41_status_t ds41_mock_drafts(ds41_engine_t* engine, uint32_t drafts, uint32_t own_draw) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->mu);
    engine->drafts = drafts;
    engine->draft_seed = own_draw ? 1u : 0u;
    return DS41_OK;
}

// Nor this: the engine breaks when the request with this number comes.
ds41_status_t ds41_mock_lost_submit(ds41_engine_t* engine, uint64_t request_id) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->mu);
    engine->lost_submit = request_id;
    return DS41_OK;
}

// Nor this: how many scorings have stood still so far, because no step was left.
uint32_t ds41_mock_scorings(ds41_engine_t* engine) {
    std::lock_guard<std::mutex> lk(engine->mu);
    return engine->scorings;
}

static uint64_t mock_now_ns() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

// Nor this: switches the idle load on (`on` != 0). Returns after how many ms the load of this pause began, UINT32_MAX if
// it did not begin yet.
uint32_t ds41_mock_idle_load(ds41_engine_t* engine, uint32_t on) {
    std::lock_guard<std::mutex> lk(engine->mu);
    if (on != 0u) {
        const bool active[ds41::tp2::kNumExperts] = {true};
        engine->idle_load.init(ds41::tp2_idle::kPerLayer);
        engine->idle_load.note_prompt(0u, active, 10);
    }
    return engine->idle_began_ms;
}

ds41_status_t ds41_engine_idle_tick(ds41_engine_t* engine, uint32_t* next_ms) {
    if (!engine || !next_ms) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->mu);
    *next_ms = 0u;
    if (!engine->idle_load.on() || !engine->reqs.empty()) return DS41_OK;
    const uint64_t now = mock_now_ns();
    *next_ms = engine->idle_load.wait_ms(engine->metrics.steps_total + 1u, now, engine->work_ended_ns);
    if (*next_ms > 0u) return DS41_OK;
    if (engine->idle_began_ms == UINT32_MAX) {
        engine->idle_began_ms = static_cast<uint32_t>((now - engine->work_ended_ns.value_or(now)) / 1000000ULL);
    }
    engine->idle_load.loaded(engine->idle_load.piece());
    *next_ms = 1u;
    return DS41_OK;
}

ds41_status_t ds41_engine_create(const ds41_init_cfg_t* cfg, ds41_engine_t** out_engine) {
    if (!cfg || !out_engine) return DS41_ERR_INVALID_ARG;
    *out_engine = nullptr;
    if (cfg->abi_version != DS41_ABI_VERSION) return DS41_ERR_ABI_MISMATCH;
    if (cfg->max_slots == 0 || cfg->max_slots > static_cast<uint32_t>(ds41::kMaxSlots)) {
        return DS41_ERR_INVALID_ARG;
    }
    if (cfg->reserved_flags[0] != 0u || cfg->reserved_flags[1] != 0u) {
        return DS41_ERR_INVALID_ARG;
    }
    const bool has_glp_path = (cfg->glp_path != nullptr && cfg->glp_path[0] != '\0');
    if (cfg->glp_has_alpha != 0u && !has_glp_path) {
        return DS41_ERR_INVALID_ARG;
    }
    const bool has_vision_pack = (cfg->vision_pack_path != nullptr && cfg->vision_pack_path[0] != '\0');
    if (has_vision_pack && cfg->enable_vision == 0u) {
        return DS41_ERR_INVALID_ARG;
    }
    try {
        auto eng = std::make_unique<ds41_engine_t>();
        eng->cfg = *cfg;
        if (cfg->enable_vision != 0u) {
            // Here the jobs run only if a test asks for them, with "1" or with ds41_mock_vision_async.
            const auto async = ds41::vision_job::env_setting();
            if (ds41::vision_job::conflicts_with_tp(async, ds41::vision_tp::env_vision_tp())) return DS41_ERR_INVALID_ARG;
            eng->vision_async_quantum_ms = ds41::vision_job::env_quantum_ms();
            if (async == ds41::vision_job::Setting::On) mock_enable_vision_async(eng.get());
        }
        if (has_glp_path) {
            std::string glp_err;
            if (!ds41::load_glp_gguf(cfg->glp_path, eng->glp_file, &glp_err,
                                     cfg->glp_has_alpha != 0u, cfg->glp_alpha)) {
                std::fprintf(stderr, "[ds41_mock] GLP load failed: %s\n", glp_err.c_str());
                return DS41_ERR_INVALID_ARG;
            }
            eng->glp_steered_layers = static_cast<uint16_t>(eng->glp_file.layers.size());
            eng->cache_namespace_id = eng->glp_file.cache_namespace_id;
            // Mix full effective GLP digest into startup_digest so any GLP/alpha difference is observable.
            uint64_t h = eng->startup_digest;
            for (uint8_t b : eng->glp_file.effective_digest) {
                h ^= static_cast<uint64_t>(b);
                h *= 1099511628211ULL;
            }
            eng->startup_digest = h;
            if (eng->glp_file.is_noop()) {
                std::vector<ds41::GlpLayerDirection>().swap(eng->glp_file.layers);
            }
        }
        *out_engine = eng.release();
        return DS41_OK;
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

void ds41_engine_destroy(ds41_engine_t* engine) {
    delete engine;
}

ds41_status_t ds41_engine_info(const ds41_engine_t* engine, ds41_engine_info_t* out_info) {
    if (!engine || !out_info) return DS41_ERR_INVALID_ARG;
    std::memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = DS41_ABI_VERSION;
    out_info->capabilities = DS41_CAP_LOSSLESS_0ULP | DS41_CAP_REUSE_EXACT |
                             DS41_CAP_DSPARK_NATIVE |
                             DS41_CAP_CONF_ROW_ALLOC | DS41_CAP_SHORT_PF_INTERLV |
                             DS41_CAP_ENGRAM_DRAFT_PF | DS41_CAP_WEIGHTLESS_GLP |
                             DS41_CAP_PER_REQ_GLP |
                             DS41_CAP_GRAMMAR_MASK | DS41_CAP_TOKEN_FILTER |
                             (engine->cfg.enable_vision ? DS41_CAP_VISION_PACK_1214 : 0ULL) |
                             (engine->vision_async_enabled ? DS41_CAP_VISION_ASYNC : 0ULL) |
                             (engine->cfg.enable_vision && engine->vision_dp_auto_enabled ? DS41_CAP_VISION_DP_AUTO : 0ULL);
    out_info->startup_digest = engine->startup_digest;
    out_info->cache_namespace_id = engine->cache_namespace_id;
    out_info->max_model_len = engine->cfg.max_model_len ? engine->cfg.max_model_len : ds41::kMaxCtx;
    out_info->kv_pool_tokens = engine->cfg.kv_pool_tokens ? engine->cfg.kv_pool_tokens : 2097152u;
    out_info->max_slots = engine->cfg.max_slots;
    out_info->prefill_shared_replicated = engine->cfg.enable_prefill_repl ? 1u : 0u;
    out_info->glp_alpha = engine->glp_file.enabled ? engine->glp_file.effective_alpha : 0.0f;
    out_info->glp_steered_layers = engine->glp_steered_layers;
    out_info->glp_enabled = engine->glp_file.enabled ? 1u : 0u;
    out_info->glp_active =
        (engine->glp_file.enabled && !engine->glp_file.is_noop() && engine->glp_steered_layers > 0u) ? 1u : 0u;
    out_info->glp_hook_point = !engine->glp_file.enabled
        ? DS41_GLP_HOOK_NONE
        : (engine->glp_file.hook_point == ds41::GlpHookPoint::HcFoldPreEngram
               ? DS41_GLP_HOOK_HC_FOLD_PRE_ENGRAM
               : DS41_GLP_HOOK_POST_LAYER_RESIDUAL);
    out_info->vision_active = engine->cfg.enable_vision ? 1u : 0u;
    out_info->vision_weights_zero_copy =
        (engine->cfg.enable_vision &&
         (engine->cfg.vision_pack_path == nullptr || engine->cfg.vision_pack_path[0] == '\0'))
            ? 1u
            : 0u;
    std::snprintf(out_info->engine_name, sizeof(out_info->engine_name), "ds41-fast-mock-v1");
    return DS41_OK;
}

ds41_status_t ds41_engine_submit(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len
) {
    try {
        return mock_submit(engine, params, prompt_tokens, prompt_len, nullptr, 0u, nullptr, nullptr);
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_submit_ex(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const ds41_submit_opts_t* opts,
    uint32_t* out_cached_tokens
) {
    try {
        return mock_submit(engine, params, prompt_tokens, prompt_len, nullptr, 0u, opts, out_cached_tokens);
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_prompt_logprobs(
    ds41_engine_t* engine,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    float* out_logprobs,
    int32_t* out_next_token_id,
    float* out_next_logprob
) {
    return ds41_engine_prompt_logprobs_ex(
        engine, prompt_tokens, prompt_len, nullptr, out_logprobs,
        out_next_token_id, out_next_logprob, nullptr, nullptr);
}

ds41_status_t ds41_engine_prompt_logprobs_cancellable(
    ds41_engine_t* engine,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    float* out_logprobs,
    int32_t* out_next_token_id,
    float* out_next_logprob,
    ds41_cancel_check_fn should_cancel,
    void* cancel_user
) {
    return ds41_engine_prompt_logprobs_ex(
        engine, prompt_tokens, prompt_len, nullptr, out_logprobs,
        out_next_token_id, out_next_logprob, should_cancel, cancel_user);
}

ds41_status_t ds41_engine_prompt_logprobs_ex(
    ds41_engine_t* engine,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const ds41_submit_opts_t* opts,
    float* out_logprobs,
    int32_t* out_next_token_id,
    float* out_next_logprob,
    ds41_cancel_check_fn should_cancel,
    void* cancel_user
) {
    if (!engine || !prompt_tokens || prompt_len == 0u || !out_logprobs) return DS41_ERR_INVALID_ARG;
    if (opts) {
        if (opts->ignore_eos > 1u) return DS41_ERR_INVALID_ARG;
        if (opts->vision_host_mib > 1024u) return DS41_ERR_INVALID_ARG;
    }
    const bool engine_glp_active =
        engine->glp_file.enabled && !engine->glp_file.is_noop() && engine->glp_steered_layers > 0u;
    const auto req_glp = ds41::dual_glp::resolve_request_glp(
        opts ? opts->flags : 0u, engine->glp_file.enabled, engine_glp_active, engine->cache_namespace_id);
    if (!req_glp.valid) return DS41_ERR_INVALID_ARG;
    const bool want_next = (out_next_token_id != nullptr || out_next_logprob != nullptr);
    const uint64_t max_len = engine->cfg.max_model_len ? static_cast<uint64_t>(engine->cfg.max_model_len)
                                                       : static_cast<uint64_t>(ds41::kMaxCtx);
    const uint64_t limit_len = want_next ? (max_len > 0u ? max_len - 1u : 0u) : max_len;
    if (prompt_len > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        static_cast<uint64_t>(prompt_len) > limit_len) {
        return DS41_ERR_INVALID_ARG;
    }
    for (size_t i = 0u; i < prompt_len; ++i) {
        if (prompt_tokens[i] < 0 || prompt_tokens[i] >= ds41::kVocabSize) return DS41_ERR_INVALID_ARG;
    }
    try {
        std::unique_lock<std::mutex> lk(engine->mu);
        if (!engine->reqs.empty()) return DS41_ERR_ADMISSION;
        if (should_cancel && should_cancel(cancel_user) != 0) return DS41_ERR_CANCELLED;
        if (engine->steps == 0u) ++engine->scorings;
        while (engine->steps == 0u) { // ds41_mock_steps(0): a long prompt, which can end between two chunks
            lk.unlock();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (should_cancel && should_cancel(cancel_user) != 0) return DS41_ERR_CANCELLED;
            lk.lock();
        }
        const float glp_lp_delta = req_glp.glp_active ? -0.11f : 0.0f;
        const int32_t glp_tok_shift = req_glp.glp_active ? 17 : 0;
        out_logprobs[0] = std::numeric_limits<float>::quiet_NaN();
        for (size_t i = 1u; i < prompt_len; ++i) {
            if (should_cancel && should_cancel(cancel_user) != 0) return DS41_ERR_CANCELLED;
            const float bucket = static_cast<float>((prompt_tokens[i] & 63) + 1) * 0.05f;
            out_logprobs[i] = -0.75f - bucket + glp_lp_delta;
        }
        if (out_next_token_id) *out_next_token_id = 32 + static_cast<int32_t>((prompt_len + static_cast<size_t>(glp_tok_shift)) % 90u);
        if (out_next_token_id) ++engine->metrics.emitted_tokens_total;
        if (out_next_logprob) *out_next_logprob = -0.42f + glp_lp_delta;
        return DS41_OK;
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

} // extern "C"

static ds41_status_t mock_submit(ds41_engine_t* engine, const ds41_req_params_t* params,
                                 const int32_t* prompt_tokens, size_t prompt_len,
                                 ds41_image_ref_t* images, size_t num_images,
                                 const ds41_submit_opts_t* opts,
                                 uint32_t* out_cached_tokens) {
    if (out_cached_tokens) *out_cached_tokens = 0u;
    if (!engine || !params || (!prompt_tokens && prompt_len > 0)) return DS41_ERR_INVALID_ARG;
    if (opts) {
        if (opts->ignore_eos > 1u) return DS41_ERR_INVALID_ARG;
        if (opts->vision_host_mib > 1024u) return DS41_ERR_INVALID_ARG;
    }
    const bool engine_glp_active =
        engine->glp_file.enabled && !engine->glp_file.is_noop() && engine->glp_steered_layers > 0u;
    const auto req_glp = ds41::dual_glp::resolve_request_glp(
        opts ? opts->flags : 0u, engine->glp_file.enabled, engine_glp_active, engine->cache_namespace_id);
    if (!req_glp.valid) return DS41_ERR_INVALID_ARG;
    const uint64_t req_ns_id = req_glp.cache_namespace_id;
    const char* sample_err = nullptr;
    if (!ds41::validate_tp4_sampling_contract(params->temperature, params->top_p, params->top_k, &sample_err,
                                              opts ? opts->min_p : 0.0f, /*filters_served=*/true)) {
        return DS41_ERR_INVALID_ARG;
    }
    if (params->max_tokens <= 0) return DS41_ERR_INVALID_ARG;
    const uint64_t max_model_len = engine->cfg.max_model_len ? static_cast<uint64_t>(engine->cfg.max_model_len)
                                                             : static_cast<uint64_t>(ds41::kMaxCtx);
    const uint64_t req_max_tok = static_cast<uint64_t>(params->max_tokens);
    if (prompt_len > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        static_cast<uint64_t>(prompt_len) >= max_model_len ||
        req_max_tok > (max_model_len - static_cast<uint64_t>(prompt_len))) {
        return DS41_ERR_INVALID_ARG;
    }
    for (size_t i = 0u; i < prompt_len; ++i) {
        if (prompt_tokens[i] < 0 || prompt_tokens[i] >= ds41::kVocabSize) return DS41_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lk(engine->mu);
    if (engine->lost_submit != 0u && params->request_id == engine->lost_submit) return DS41_ERR_INTERNAL;
    const uint32_t max_active = ds41::ctrl::resolve_max_active_requests(
        engine->cfg.max_slots, ds41::ctrl::env_max_active_requests_override(),
        static_cast<int>(engine->cfg.world_size));
    if (engine->reqs.size() >= max_active) return DS41_ERR_ADMISSION;
    // Mirror the real engine's logical KV budget independently of the slot cap.
    if (engine->cfg.kv_pool_tokens) {
        uint64_t tokens = prompt_len + req_max_tok;
        for (const auto& entry : engine->reqs)
            tokens += entry.second.prompt.size() + entry.second.params.max_tokens;
        if (tokens > engine->cfg.kv_pool_tokens) return DS41_ERR_ADMISSION;
    }
    if (engine->reqs.count(params->request_id)) return DS41_ERR_INVALID_ARG;

    const uint64_t req_salt_id = opts ? opts->cache_salt_hash : 0ULL;

    MockReq r;
    r.params = *params;
    r.ignore_eos = (opts != nullptr && opts->ignore_eos != 0u);
    r.glp_active = req_glp.glp_active;
    r.cache_ns_id = req_ns_id;
    ds41::SampleParams sp{params->seed, params->temperature, params->top_p, params->top_k, opts ? opts->min_p : 0.0f};
    r.filter = ds41::take_filter(sp, ds41::kVocabSize);
    r.params.temperature = sp.temperature;
    r.prompt.assign(prompt_tokens, prompt_tokens + prompt_len);
    {
        ds41::prefix_image::Marks marks(num_images);
        for (size_t i = 0u; i < num_images; ++i) {
            marks[i] = {static_cast<int32_t>(images[i].span_start), static_cast<int32_t>(images[i].span_len),
                        images[i].n_vit_h, images[i].n_vit_w, {}};
            std::memcpy(marks[i].id.data(), images[i].source_id, marks[i].id.size());
        }
        size_t lcp = 0;
        if (engine->cfg.reuse_exact && prompt_len > 0) {
            for (const auto& entry : engine->parked) {
                if (entry.namespace_id != req_ns_id || entry.salt_id != req_salt_id) continue;
                size_t cur = 0;
                const size_t n = std::min(prompt_len, entry.prompt.size());
                while (cur < n && entry.prompt[cur] == prompt_tokens[cur]) ++cur;
                cur = static_cast<size_t>(ds41::prefix_image::reuse_cap(
                    entry.images, marks, static_cast<int32_t>(cur), 2048, false).cap);
                if (cur > lcp) lcp = cur;
            }
        }
        bool have_data = true;
        ds41::vision::NewImages fresh{};
        for (size_t i = 0u; i < num_images; ++i) {
            auto& im = images[i];
            const size_t elems = mock_feature_elems(im);
            im.result = 0u;
            if (static_cast<size_t>(marks[i].end()) <= lcp) {
                im.result = DS41_IMAGE_SKIPPED;
                continue;
            }
            ++fresh.images;
            fresh.rows += im.span_len;
            if (im.features_bf16) {
                for (size_t k = 0u; k < elems; ++k) {
                    if (im.features_bf16[k] != mock_feature(marks[i].id, k)) return DS41_ERR_INVALID_ARG;
                }
                im.result = DS41_IMAGE_CACHED;
            } else if (im.patches_f32) {
                for (size_t k = 0u; im.features_out && k < elems; ++k) im.features_out[k] = mock_feature(marks[i].id, k);
                im.result = DS41_IMAGE_ENCODED;
            } else {
                im.result = DS41_IMAGE_NEEDED;
                have_data = false;
            }
        }
        // With the jobs as on a machine with `avail_mib` free after the start, else the smallest limit.
        const auto& mock = engine->vision_mock;
        const uint64_t rows = engine->vision_async_enabled && mock.avail_mib > engine->cfg.min_free_ram_mib
            ? ds41::vision::vision_row_limit(mock.avail_mib - engine->cfg.min_free_ram_mib) : ds41::vision::kVisionMinRowLimitBytes;
        if (!have_data || !fresh.allowed(ds41::vision::vision_tokens_in(rows))) return DS41_ERR_IMAGE_DATA;
        for (size_t i = 0u; engine->vision_units.active() && i < num_images; ++i) {
            if (images[i].result == DS41_IMAGE_ENCODED) return DS41_ERR_ADMISSION; // the encoder holds a paused job
        }
        r.prefix.prompt_tokens = static_cast<uint32_t>(prompt_len);
        r.prefix.reused_tokens = static_cast<uint32_t>(lcp);
        r.prefix.kind = (lcp == 0) ? DS41_PREFIX_KIND_MISS
                      : (lcp == prompt_len ? DS41_PREFIX_KIND_EXACT : DS41_PREFIX_KIND_CKPT);
        switch (r.prefix.kind) {
            case DS41_PREFIX_KIND_EXACT:
                engine->prefix_stats.exact_hits++;
                engine->metrics.prefix_cache_hits++;
                break;
            case DS41_PREFIX_KIND_CKPT:
                engine->prefix_stats.ckpt_hits++;
                engine->metrics.prefix_cache_hits++;
                break;
            default:
                engine->prefix_stats.misses++;
                break;
        }
        engine->prefix_stats.reused_tokens_total += lcp;
        engine->prefix_stats.prefilled_tokens_total += prompt_len - lcp;
        if (lcp > 0) {
            for (size_t i = 0u; i < lcp; ++i) {
                const int32_t tok = prompt_tokens[i];
                r.kv.append_token(tok, static_cast<uint64_t>(tok) * 2654435761ULL);
            }
            r.prefill_done = static_cast<int32_t>(lcp);
        }
        if (out_cached_tokens) *out_cached_tokens = static_cast<uint32_t>(lcp);
        if (engine->cfg.reuse_exact && prompt_len > 0) {
            for (auto it = engine->parked.begin(); it != engine->parked.end(); ++it) {
                if (it->namespace_id == req_ns_id && it->salt_id == req_salt_id) {
                    engine->parked.erase(it);
                    break;
                }
            }
            MockPrefixEntry pe;
            pe.namespace_id = req_ns_id;
            pe.salt_id = req_salt_id;
            pe.prompt.assign(prompt_tokens, prompt_tokens + prompt_len);
            pe.images = std::move(marks);
            engine->parked.push_back(std::move(pe));
            if (engine->parked.size() > static_cast<size_t>(engine->cfg.max_slots)) engine->parked.pop_front();
        }
    }
    r.admitted_tp = std::chrono::steady_clock::now();
    engine->req_timing.invalidate(params->request_id);
    engine->reqs.emplace(params->request_id, std::move(r));
    engine->metrics.active_slots = static_cast<uint32_t>(engine->reqs.size());
    return DS41_OK;
}

extern "C" {

ds41_status_t ds41_engine_submit_vl(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const ds41_image_input_t* images,
    size_t num_images
) {
    try {
        if (num_images == 0u) {
            return ds41_engine_submit(engine, params, prompt_tokens, prompt_len);
        }
        if (!images) return DS41_ERR_INVALID_ARG;
        std::vector<ds41_image_ref_t> refs(num_images);
        for (size_t i = 0u; i < num_images; ++i) {
            if (!images[i].patches_f32) return DS41_ERR_INVALID_ARG;
            refs[i] = ds41_image_ref_t{};
            refs[i].patches_f32 = images[i].patches_f32;
            refs[i].n_vit_h = images[i].n_vit_h;
            refs[i].n_vit_w = images[i].n_vit_w;
            refs[i].n_llm_h = images[i].n_llm_h;
            refs[i].n_llm_w = images[i].n_llm_w;
            refs[i].span_start = images[i].span_start;
            refs[i].span_len = images[i].span_len;
        }
        return ds41_engine_submit_images(engine, params, prompt_tokens, prompt_len, refs.data(), num_images);
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_submit_images(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    ds41_image_ref_t* images,
    size_t num_images
) {
    return ds41_engine_submit_images_ex(
        engine, params, prompt_tokens, prompt_len, images, num_images, nullptr, nullptr);
}

ds41_status_t ds41_engine_submit_images_ex(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    ds41_image_ref_t* images,
    size_t num_images,
    const ds41_submit_opts_t* opts,
    uint32_t* out_cached_tokens
) {
    try {
        if (num_images == 0u) {
            return ds41_engine_submit_ex(engine, params, prompt_tokens, prompt_len, opts, out_cached_tokens);
        }
        if (!engine || !params || !prompt_tokens || !images) return DS41_ERR_INVALID_ARG;
        if (!engine->cfg.enable_vision) return DS41_ERR_INVALID_ARG;
        std::vector<ds41::vision::ImageSpanMeta> spans(num_images);
        for (size_t i = 0u; i < num_images; ++i) {
            spans[i] = {images[i].n_vit_h, images[i].n_vit_w, images[i].n_llm_h,
                        images[i].n_llm_w, images[i].span_start, images[i].span_len};
        }
        if (!ds41::vision::validate_vl_image_spans(prompt_tokens, prompt_len, spans.data(), spans.size())) {
            return DS41_ERR_INVALID_ARG;
        }
        return mock_submit(engine, params, prompt_tokens, prompt_len, images, num_images, opts, out_cached_tokens);
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_vision_begin(ds41_engine_t* engine, const ds41_vision_job_req_t* req, uint64_t* out_job) {
    if (!engine || !req || !out_job) return DS41_ERR_INVALID_ARG;
    *out_job = 0u;
    if (!req->patches_f32 || req->reserved != 0u) return DS41_ERR_INVALID_ARG;
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (!engine->vision_async_enabled) return DS41_ERR_INVALID_ARG;
        if (engine->vision_mock.lost_begin != 0u) return DS41_ERR_INTERNAL;
        ds41::vision_job::Request q{};
        std::memcpy(q.source.data(), req->source_id, q.source.size());
        q.n_vit_h = req->n_vit_h;
        q.n_vit_w = req->n_vit_w;
        q.deadline_ms = req->deadline_ms;
        return engine->vision_jobs.begin(q, mock_vision_memory(engine), ds41::vision_job::Clock::now(),
                                         [](uint16_t* dst, size_t n) { std::fill(dst, dst + n, uint16_t{0}); }, *out_job);
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_vision_poll(
    ds41_engine_t* engine,
    uint64_t job,
    uint16_t* features_out,
    size_t features_elems,
    ds41_vision_job_status_t* out_status
) {
    if (!engine || !out_status) return DS41_ERR_INVALID_ARG;
    *out_status = ds41_vision_job_status_t{};
    std::lock_guard<std::mutex> lk(engine->mu);
    const ds41::vision_job::Job* j = engine->vision_jobs.find(job);
    return j ? ds41::vision_job::read_job(*j, features_out, features_elems, *out_status) : DS41_ERR_NOT_FOUND;
}

ds41_status_t ds41_engine_vision_cancel(ds41_engine_t* engine, uint64_t job) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->mu);
    if (!engine->vision_jobs.release(job)) return DS41_ERR_NOT_FOUND;
    if (engine->vision_units.job == job && !engine->vision_jobs.find(job)) engine->vision_units.reset();
    return DS41_OK;
}

ds41_status_t ds41_engine_cancel(ds41_engine_t* engine, uint64_t request_id) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->mu);
    auto it = engine->reqs.find(request_id);
    if (it == engine->reqs.end()) return DS41_ERR_NOT_FOUND;
    it->second.cancelled = true;
    return DS41_OK;
}

// Takes the tokenizer if the text of a token becomes that token again. The mock drafts nothing with it.
ds41_status_t ds41_engine_set_tokenizer(ds41_engine_t* engine, const ds41_tokenizer_t* tokenizer) {
    if (!engine || !tokenizer || !tokenizer->token_text || !tokenizer->encode) return DS41_ERR_INVALID_ARG;
    for (int32_t id = 0; id < 512; ++id) {
        const uint8_t* text = nullptr;
        int32_t back = -1;
        const size_t n = tokenizer->token_text(tokenizer->ctx, id, &text);
        if (n == 1u && text[0] == 'a')
            return tokenizer->encode(tokenizer->ctx, text, n, &back, 1u) == 1 && back == id ? DS41_OK : DS41_ERR_INVALID_ARG;
    }
    return DS41_ERR_INVALID_ARG;
}

ds41_status_t ds41_engine_set_request_grammar(
    ds41_engine_t* engine,
    uint64_t request_id,
    const ds41_grammar_hooks_t* hooks
) {
    return ds41_engine_set_request_grammar_v2(engine, request_id, hooks, 0u, -1);
}

ds41_status_t ds41_engine_set_request_grammar_v2(
    ds41_engine_t* engine,
    uint64_t request_id,
    const ds41_grammar_hooks_t* hooks,
    uint32_t first_checked,
    int32_t last_token
) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->mu);
    auto it = engine->reqs.find(request_id);
    if (it == engine->reqs.end()) return DS41_ERR_NOT_FOUND;
    if (it->second.stepped || it->second.cancelled) return DS41_ERR_INVALID_ARG;
    if (!it->second.grammar.install(hooks, first_checked, last_token)) return DS41_ERR_INVALID_ARG;
    return DS41_OK;
}

ds41_status_t ds41_engine_abort_all(ds41_engine_t* engine) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->reqs.clear();
        engine->vision_jobs.clear();
        engine->vision_units.reset();
        engine->metrics.active_slots = 0u;
        engine->metrics.kv_used_tokens = 0u;
        return DS41_OK;
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_step(
    ds41_engine_t* engine,
    ds41_step_token_t* out_tokens,
    size_t max_out_tokens,
    size_t* out_count
) {
    return ds41_engine_step_early(engine, out_tokens, max_out_tokens, out_count, nullptr, nullptr);
}

// Mirrors the real engine: with several requests active, a request's non-terminal first token goes
// to `on_early` and everything else to `out_tokens`.
ds41_status_t ds41_engine_step_early(
    ds41_engine_t* engine,
    ds41_step_token_t* out_tokens,
    size_t max_out_tokens,
    size_t* out_count,
    ds41_early_tokens_fn on_early,
    void* user
) {
    if (!engine || !out_tokens || !out_count) return DS41_ERR_INVALID_ARG;
    *out_count = 0;
    try {
    if (!mock_step_works(engine)) return DS41_OK;
    std::lock_guard<std::mutex> lk(engine->mu);
    *out_count = 0;
    if (const ds41_status_t vst = mock_vision_quantum(engine); vst != DS41_OK) return vst;
    if (engine->reqs.empty()) return DS41_OK;

    // 1. Interleaved short-prefill pass (persisting per-request wait & fairness as in production)
    std::vector<ds41::PrefillQueueItem> pf_q;
    for (auto& [id, r] : engine->reqs) {
        if (!r.cancelled && r.prefill_done < static_cast<int32_t>(r.prompt.size())) {
            if (r.admit_serial == 0ULL) r.admit_serial = engine->next_admit_serial++;
            pf_q.push_back({id, static_cast<int32_t>(r.prompt.size()) - r.prefill_done,
                            static_cast<int32_t>(r.prompt.size()), r.prefill_wait_turns, 0, r.admit_serial});
            r.prefill_wait_turns = ds41::ultralong::saturating_add_u32(r.prefill_wait_turns, 1u);
        }
    }
    auto pf_plan = ds41::plan_interleaved_prefill(pf_q, 2048, 256, 4, &engine->prefill_fairness);
    for (const auto& sl : pf_plan) {
        auto& r = engine->reqs.at(sl.request_id);
        r.prefill_wait_turns = 0u;
        mock_mark_read_started(engine, sl.request_id, r);
        r.stepped = true;
        for (int32_t i = 0; i < sl.chunk_tokens; ++i) {
            int32_t tok = r.prompt[r.prefill_done++];
            r.kv.append_token(tok, static_cast<uint64_t>(tok) * 2654435761ULL);
        }
        engine->metrics.prefix_cache_misses++;
    }

    // 2. Confidence-scored row auction across decode-ready requests (homogeneous GLP class per step)
    std::vector<uint64_t> dec_ids;
    for (const auto& [id, r] : engine->reqs) {
        if (r.cancelled) continue;
        if (r.prefill_done < static_cast<int32_t>(r.prompt.size())) continue;
        dec_ids.push_back(id);
    }
    std::sort(dec_ids.begin(), dec_ids.end());
    (void)ds41::dual_glp::partition_homogeneous_glp_batch(
        dec_ids,
        [&](uint64_t id) noexcept { return engine->reqs.at(id).glp_active; },
        engine->glp_rr_prefer_steered);
    std::vector<ds41::ActiveStreamBid> bids;
    int32_t slot = 0;
    for (uint64_t id : dec_ids) {
        const auto& r = engine->reqs.at(id);
        bids.push_back({id, slot++, 0.78f, 6, std::max(1, r.params.max_tokens - r.generated)});
    }
    auto allocs = ds41::allocate_rows_confidence_auction(bids, ds41::kMaxDecodeRowsV1);

    // 3. Emit cancelled completions first (rank-invariant ascending id)
    std::vector<uint64_t> finished_ids;
    for (const auto& [id, r] : engine->reqs) {
        if (r.cancelled && *out_count < max_out_tokens) {
            out_tokens[(*out_count)++] = {id, ds41::kEosTokenId, 1, 3, 0, 0};
            finished_ids.push_back(id);
        }
    }

    // 4. Deterministic FP64 Philox4x32 mock decode tokens
    static constexpr int32_t kMockVocab = 256;
    static constexpr int32_t kMockThinkEndId = ds41::kThinkEndTokenId;
    float logits[kMockVocab];
    const uint32_t g_words = ds41::grammar::vocab_words(ds41::kVocabSize);
    const size_t draft_rows = engine->drafts;
    std::vector<uint32_t> g_masks(g_words * (draft_rows + 1u));
    std::vector<uint8_t>  g_active(draft_rows + 1u);
    std::vector<int32_t>  drafts(draft_rows);
    std::vector<ds41::RankedToken> g_tokens;
    const auto draw_plain = [&](const MockReq& r, uint64_t pos, uint64_t seed) {
        const int glp_shift = r.glp_active ? 17 : 0;
        for (int i = 0; i < kMockVocab; ++i) {
            logits[i] = -2.0f + ((i == (((static_cast<int>(pos) + glp_shift) % 90) + 32)) ? 6.0f : 0.0f);
        }
        ds41::SampleParams sp{seed, r.params.temperature, r.filter.top_p, r.filter.top_k, r.filter.min_p};
        return ds41::sample_token_exact(logits, kMockVocab, pos, sp);
    };
    int32_t room = 0; // of the step of a request
    for (const auto& al : allocs) for (size_t row = 0; row <= draft_rows; ++row) {
        if (*out_count >= max_out_tokens) break;
        auto& r = engine->reqs.at(al.request_id);
        mock_mark_read_started(engine, al.request_id, r);
        r.stepped = true;
        const uint64_t pos = static_cast<uint64_t>(r.kv.committed_len());
        const uint64_t grammar_anchor_pos = (pos > 0ULL) ? (pos - 1ULL) : 0ULL;
        int32_t tok = ds41::kEosTokenId;
        bool grammar_complete = false;
        bool grammar_fault = false;

        if (row == 0u) {
            for (size_t j = 0; j < draft_rows; ++j) drafts[j] = draw_plain(r, pos + j, r.params.seed + engine->draft_seed);
            std::fill(g_active.begin(), g_active.end(), uint8_t{0});
            room = r.grammar.room(r.generated);
            grammar_fault = r.grammar.checks(r.generated) &&
                !r.grammar.build_verify_masks(drafts.data(), draft_rows, g_words, g_masks.data(), g_active.data());
        }
        if (grammar_fault || g_active[row] != 0u) { // a row without a mask is drawn like without a grammar
            if (!grammar_fault) {
                const uint32_t* mask_row = g_masks.data() + row * g_words;
                const auto allowed_id = [&](int32_t id) -> bool { return ds41::grammar::bit_allowed(mask_row, g_words, id); };
                const auto& filter = r.filter;
                // Unarmed reasoning mode (when </think> is allowed): only emit preferred mock
                // reasoning tokens if they are ACTUALLY allowed by the active mask (P2-01), and without a filter!
                bool picked = false;
                if (!filter.on() && allowed_id(kMockThinkEndId)) {
                    const int32_t pref = (r.generated < 2)
                        ? (static_cast<int32_t>('a') + 10 + r.generated)
                        : kMockThinkEndId;
                    if (allowed_id(pref)) {
                        tok = pref;
                        picked = true;
                    }
                }
                if (!picked) {
                    // Masked exact Philox4x32 Gumbel-Max over ALL allowed token IDs across [0, ds41::kVocabSize)
                    // that top_p, top_k and min_p leave
                    g_tokens.clear();
                    for (uint32_t wi = 0u; wi < g_words; ++wi) {
                        uint32_t w = mask_row[wi];
                        while (w != 0u) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(w));
                            w &= (w - 1u);
                            const int32_t i = static_cast<int32_t>((wi << 5u) | bit);
                            if (i >= ds41::kVocabSize) break;
                            float base = -2.0f + ((i < 266 && i == ((static_cast<int>(pos) % 90) + 32)) ? 1.5f : 0.0f);
                            if (i == (static_cast<int>('}') + 10) || i == (static_cast<int>(']') + 10) ||
                                i == (static_cast<int>('"') + 10) || i == ds41::kEosTokenId) {
                                base += 2.5f;
                            } else if (i == (static_cast<int>('\t') + 10) || i == (static_cast<int>('\n') + 10) ||
                                       i == (static_cast<int>('\r') + 10) || i == (static_cast<int>(' ') + 10)) {
                                base -= 1.0f;
                            } else if (i >= (static_cast<int>('0') + 10) && i <= (static_cast<int>('9') + 10)) {
                                base += 1.0f;
                            }
                            g_tokens.push_back({base, i, 0u});
                        }
                    }
                    int32_t best_id = -1;
                    if (r.params.temperature > 0.0f) {
                        const ds41::TokenRace race{r.params.seed, grammar_anchor_pos, 1.0 / static_cast<double>(r.params.temperature)};
                        best_id = ds41::filtered_winner(g_tokens, race, filter, {}).token;
                    } else if (!g_tokens.empty()) {
                        best_id = std::min_element(g_tokens.begin(), g_tokens.end(), ds41::ranks_ahead)->id;
                    }
                    if (best_id < 0) {
                        grammar_fault = true;
                    } else {
                        tok = best_id;
                    }
                }
            }
        } else {
            tok = draw_plain(r, pos, r.params.seed);
        }
        if (r.grammar.active() && !grammar_fault) {
            const int32_t g_rc = r.grammar.commit(tok);
            grammar_complete = g_rc == ds41::grammar::kAdvanceComplete;
            grammar_fault    = !grammar_complete && g_rc != ds41::grammar::kAdvanceContinue;
            if (!r.grammar.active()) room = std::numeric_limits<int32_t>::max(); // its last token was among them
        }

        if (grammar_fault) {
            out_tokens[(*out_count)++] = {
                al.request_id, ds41::kEosTokenId, 1, ds41::numeric_guard::kFinishReasonFault, 0,
                static_cast<uint8_t>(ds41::numeric_guard::Fault::kGrammar)
            };
            finished_ids.push_back(al.request_id);
            break;
        }

        r.kv.append_token(tok, static_cast<uint64_t>(tok) * 11400714819323198485ULL);
        r.generated++;

        engine->metrics.emitted_tokens_total += 1;

        const bool hit_eos = !r.ignore_eos && (tok == ds41::kEosTokenId);
        bool done = (r.generated >= r.params.max_tokens) || hit_eos || grammar_complete;
        uint8_t reason = done ? ((hit_eos || grammar_complete) ? 1 : 2) : 0;
        const ds41_step_token_t st{al.request_id, tok, static_cast<uint8_t>(done ? 1 : 0), reason, 0, 0};
        if (on_early && !done && r.generated == 1 && allocs.size() > 1u) {
            on_early(user, &st, 1u);
        } else {
            out_tokens[(*out_count)++] = st;
        }
        if (done) finished_ids.push_back(al.request_id);
        if (done || row >= draft_rows || tok != drafts[row] || static_cast<int32_t>(row) + 1 >= room) break; // the rows behind a refused draft do not count
    }

    for (uint64_t id : finished_ids) engine->reqs.erase(id);
    engine->metrics.steps_total++;
    engine->work_ended_ns = mock_now_ns();
    engine->idle_began_ms = UINT32_MAX;
    engine->metrics.active_slots = static_cast<uint32_t>(engine->reqs.size());
    uint32_t kv_sum = 0;
    for (const auto& [_, r] : engine->reqs) kv_sum += static_cast<uint32_t>(r.kv.committed_len());
    engine->metrics.kv_used_tokens = kv_sum;
    return DS41_OK;
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_health_generate(ds41_engine_t* engine, uint32_t /*timeout_ms*/) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    ds41_req_params_t p{};
    p.request_id = 0xFFFFFFFF00000001ULL;
    p.max_tokens = 1;
    p.temperature = 0.0f;
    p.top_p = 1.0f;
    int32_t prompt[2] = {ds41::kBosTokenId, 42};
    if (ds41_engine_submit(engine, &p, prompt, 2) != DS41_OK) return DS41_ERR_ADMISSION;
    ds41_step_token_t out[4];
    size_t n = 0;
    for (int i = 0; i < 4; ++i) {
        ds41_status_t st = ds41_engine_step(engine, out, 4, &n);
        if (st != DS41_OK) return st;
        for (size_t k = 0; k < n; ++k) {
            if (out[k].request_id == p.request_id && out[k].is_finished) return DS41_OK;
        }
    }
    return DS41_ERR_INTERNAL;
}

ds41_status_t ds41_engine_request_timing(const ds41_engine_t* engine, uint64_t request_id,
                                         ds41_req_timing_t* out_timing) {
    if (!engine || !out_timing) return DS41_ERR_INVALID_ARG;
    uint64_t admitted_to_read_us = 0u;
    if (!engine->req_timing.lookup(request_id, &admitted_to_read_us)) return DS41_ERR_NOT_FOUND;
    ds41_req_timing_t timing{};
    timing.read_started = 1u;
    timing.admitted_to_read_us = admitted_to_read_us;
    *out_timing = timing;
    return DS41_OK;
}

ds41_status_t ds41_engine_prefix_info(const ds41_engine_t* engine, uint64_t request_id,
                                      ds41_prefix_info_t* out_info) {
    if (!engine || !out_info) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(const_cast<ds41_engine_t*>(engine)->mu);
    auto it = engine->reqs.find(request_id);
    if (it == engine->reqs.end()) return DS41_ERR_NOT_FOUND;
    *out_info = it->second.prefix;
    return DS41_OK;
}

ds41_status_t ds41_engine_prefix_stats(const ds41_engine_t* engine, ds41_prefix_stats_t* out_stats) {
    if (!engine || !out_stats) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(const_cast<ds41_engine_t*>(engine)->mu);
    *out_stats = engine->prefix_stats;
    return DS41_OK;
}

ds41_status_t ds41_engine_metrics(const ds41_engine_t* engine, ds41_metrics_t* out_metrics) {
    if (!engine || !out_metrics) return DS41_ERR_INVALID_ARG;
    *out_metrics = engine->metrics;
    return DS41_OK;
}

} // extern "C"
