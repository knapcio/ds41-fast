#include "ds41_fast.h"
#include "ds41_config.h"
#include "ds41_glp.hpp"
#include "ds41_kv_state.hpp"
#include "ds41_sampler.hpp"
#include "ds41_sched.hpp"
#include "ds41_spec.hpp"
#include "ds41_vision_inject.hpp"
#include "ds41_prefix_image.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

struct MockReq {
    ds41_req_params_t params{};
    std::vector<int32_t> prompt;
    int32_t generated = 0;
    int32_t prefill_done = 0;
    bool cancelled = false;
    ds41_prefix_info_t prefix{};
    ds41::CedKvStateMachine kv;
    ds41::SkeletonSamIndex sam;
};

struct ds41_engine_t {
    ds41_init_cfg_t cfg{};
    ds41::GlpFile glp_file{};
    uint16_t glp_steered_layers = 0u;
    uint64_t startup_digest = 0xD541121400000001ULL;
    uint64_t cache_namespace_id = ds41::glp::kStockCacheNamespaceId;
    std::mutex mu;
    std::unordered_map<uint64_t, MockReq> reqs;
    ds41_metrics_t metrics{};
    // Mock prefix cache: the previous prompt stands in for a parked slot (LCP reuse).
    std::vector<int32_t> last_prompt;
    ds41::prefix_image::Marks last_images;
    ds41_prefix_stats_t prefix_stats{};
};

// Mock "encoder": rows are a function of the source identity, so a cached copy can be checked.
static uint16_t mock_feature(const ds41::prefix_image::SourceId& id, size_t i) {
    return static_cast<uint16_t>((id[i % 32u] << 8) ^ id[(i / 32u) % 32u] ^ (i * 40503u));
}
static size_t mock_feature_elems(const ds41_image_ref_t& im) {
    return static_cast<size_t>(im.span_len) * static_cast<size_t>(ds41::kHiddenSize);
}

static ds41_status_t mock_submit(ds41_engine_t* engine, const ds41_req_params_t* params,
                                 const int32_t* prompt_tokens, size_t prompt_len,
                                 ds41_image_ref_t* images, size_t num_images);

extern "C" {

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
                             DS41_CAP_DSPARK_NATIVE | DS41_CAP_SKELETON_SAM |
                             DS41_CAP_CONF_ROW_ALLOC | DS41_CAP_SHORT_PF_INTERLV |
                             DS41_CAP_ENGRAM_DRAFT_PF | DS41_CAP_WEIGHTLESS_GLP |
                             (engine->cfg.enable_vision ? DS41_CAP_VISION_PACK_1214 : 0ULL);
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
    return mock_submit(engine, params, prompt_tokens, prompt_len, nullptr, 0u);
}

} // extern "C"

static ds41_status_t mock_submit(ds41_engine_t* engine, const ds41_req_params_t* params,
                                 const int32_t* prompt_tokens, size_t prompt_len,
                                 ds41_image_ref_t* images, size_t num_images) {
    if (!engine || !params || (!prompt_tokens && prompt_len > 0)) return DS41_ERR_INVALID_ARG;
    const char* sample_err = nullptr;
    if (!ds41::validate_tp4_sampling_contract(params->temperature, params->top_p, params->top_k, &sample_err)) {
        return DS41_ERR_INVALID_ARG;
    }
    if (params->max_tokens <= 0) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->mu);
    if (engine->reqs.size() >= engine->cfg.max_slots) return DS41_ERR_ADMISSION;
    if (engine->reqs.count(params->request_id)) return DS41_ERR_INVALID_ARG;

    MockReq r;
    r.params = *params;
    if (r.params.top_k < 0) r.params.top_k = 0;
    r.prompt.assign(prompt_tokens, prompt_tokens + prompt_len);
    r.sam.append_tokens(prompt_tokens, prompt_len);
    {
        size_t lcp = 0;
        const size_t n = std::min(prompt_len, engine->last_prompt.size());
        while (lcp < n && engine->last_prompt[lcp] == prompt_tokens[lcp]) ++lcp;
        ds41::prefix_image::Marks marks(num_images);
        for (size_t i = 0u; i < num_images; ++i) {
            marks[i] = {static_cast<int32_t>(images[i].span_start), static_cast<int32_t>(images[i].span_len),
                        images[i].n_vit_h, images[i].n_vit_w, {}};
            std::memcpy(marks[i].id.data(), images[i].source_id, marks[i].id.size());
        }
        lcp = static_cast<size_t>(ds41::prefix_image::reuse_cap(
            engine->last_images, marks, static_cast<int32_t>(lcp), 2048, false).cap);
        bool have_data = true;
        for (size_t i = 0u; i < num_images; ++i) {
            auto& im = images[i];
            const size_t elems = mock_feature_elems(im);
            im.result = 0u;
            if (static_cast<size_t>(marks[i].end()) <= lcp) {
                im.result = DS41_IMAGE_SKIPPED;
            } else if (im.features_bf16) {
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
        if (!have_data) return DS41_ERR_IMAGE_DATA;
        engine->last_images = std::move(marks);
        r.prefix.prompt_tokens = static_cast<uint32_t>(prompt_len);
        r.prefix.reused_tokens = static_cast<uint32_t>(lcp);
        r.prefix.kind = (lcp == 0) ? DS41_PREFIX_KIND_MISS
                      : (lcp == prompt_len ? DS41_PREFIX_KIND_EXACT : DS41_PREFIX_KIND_CKPT);
        switch (r.prefix.kind) {
            case DS41_PREFIX_KIND_EXACT: engine->prefix_stats.exact_hits++; break;
            case DS41_PREFIX_KIND_CKPT:  engine->prefix_stats.ckpt_hits++; break;
            default:                     engine->prefix_stats.misses++; break;
        }
        engine->prefix_stats.reused_tokens_total += lcp;
        engine->prefix_stats.prefilled_tokens_total += prompt_len - lcp;
        engine->last_prompt.assign(prompt_tokens, prompt_tokens + prompt_len);
    }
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
    try {
        if (num_images == 0u) return ds41_engine_submit(engine, params, prompt_tokens, prompt_len);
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
        return mock_submit(engine, params, prompt_tokens, prompt_len, images, num_images);
    } catch (const std::bad_alloc&) {
        return DS41_ERR_OOM_FLOOR;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_cancel(ds41_engine_t* engine, uint64_t request_id) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->mu);
    auto it = engine->reqs.find(request_id);
    if (it == engine->reqs.end()) return DS41_ERR_NOT_FOUND;
    it->second.cancelled = true;
    return DS41_OK;
}

ds41_status_t ds41_engine_abort_all(ds41_engine_t* engine) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    try {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->reqs.clear();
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
    std::lock_guard<std::mutex> lk(engine->mu);
    *out_count = 0;
    if (engine->reqs.empty()) return DS41_OK;

    // 1. Interleaved short-prefill pass
    std::vector<ds41::PrefillQueueItem> pf_q;
    for (const auto& [id, r] : engine->reqs) {
        if (!r.cancelled && r.prefill_done < static_cast<int32_t>(r.prompt.size())) {
            pf_q.push_back({id, static_cast<int32_t>(r.prompt.size()) - r.prefill_done,
                            static_cast<int32_t>(r.prompt.size())});
        }
    }
    auto pf_plan = ds41::plan_interleaved_prefill(pf_q, 2048);
    for (const auto& sl : pf_plan) {
        auto& r = engine->reqs.at(sl.request_id);
        for (int32_t i = 0; i < sl.chunk_tokens; ++i) {
            int32_t tok = r.prompt[r.prefill_done++];
            r.kv.append_token(tok, static_cast<uint64_t>(tok) * 2654435761ULL);
        }
        engine->metrics.prefix_cache_misses++;
    }

    // 2. Confidence-scored row auction across decode-ready requests
    std::vector<ds41::ActiveStreamBid> bids;
    int32_t slot = 0;
    for (const auto& [id, r] : engine->reqs) {
        if (r.cancelled) continue;
        if (r.prefill_done < static_cast<int32_t>(r.prompt.size())) continue;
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
    float logits[kMockVocab];
    for (const auto& al : allocs) {
        if (*out_count >= max_out_tokens) break;
        auto& r = engine->reqs.at(al.request_id);
        uint64_t pos = static_cast<uint64_t>(r.kv.committed_len());
        for (int i = 0; i < kMockVocab; ++i) {
            logits[i] = -2.0f + ((i == ((static_cast<int>(pos) % 90) + 32)) ? 6.0f : 0.0f);
        }
        ds41::SampleParams sp{r.params.seed, r.params.temperature, r.params.top_p, r.params.top_k};
        int32_t tok = ds41::sample_token_exact(logits, kMockVocab, pos, sp);
        r.kv.append_token(tok, static_cast<uint64_t>(tok) * 11400714819323198485ULL);
        r.sam.append_tokens(&tok, 1);
        r.generated++;

        engine->metrics.emitted_tokens_total += 1;

        bool done = (r.generated >= r.params.max_tokens) || (tok == ds41::kEosTokenId);
        uint8_t reason = done ? ((tok == ds41::kEosTokenId) ? 1 : 2) : 0;
        const ds41_step_token_t st{al.request_id, tok, static_cast<uint8_t>(done ? 1 : 0), reason, 0, 0};
        if (on_early && !done && r.generated == 1 && allocs.size() > 1u) {
            on_early(user, &st, 1u);
        } else {
            out_tokens[(*out_count)++] = st;
        }
        if (done) finished_ids.push_back(al.request_id);
    }

    for (uint64_t id : finished_ids) engine->reqs.erase(id);
    engine->metrics.steps_total++;
    engine->metrics.active_slots = static_cast<uint32_t>(engine->reqs.size());
    uint32_t kv_sum = 0;
    for (const auto& [_, r] : engine->reqs) kv_sum += static_cast<uint32_t>(r.kv.committed_len());
    engine->metrics.kv_used_tokens = kv_sum;
    return DS41_OK;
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
