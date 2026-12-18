#ifndef DS41_FAST_H
#define DS41_FAST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Fail-closed ABI contract between Rust frontend (ds41-serve) and libds41_fast.{so,dylib}
// 3 (v0.8.0): finish reason 4, image references, early tokens, idle tick, stream slack. Raise it in
// every release that changes a struct, a symbol or the meaning of a value, so that ds41-serve and a
// library of different releases refuse each other instead of running with features missing.
#define DS41_ABI_VERSION 3u

// Capability bits negotiated at startup
#define DS41_CAP_LOSSLESS_0ULP     (1ULL << 0)
#define DS41_CAP_REUSE_EXACT       (1ULL << 1)
#define DS41_CAP_DSPARK_NATIVE     (1ULL << 2)
#define DS41_CAP_SKELETON_SAM      (1ULL << 3)
#define DS41_CAP_CONF_ROW_ALLOC    (1ULL << 4)
#define DS41_CAP_SHORT_PF_INTERLV  (1ULL << 5)
#define DS41_CAP_ENGRAM_DRAFT_PF   (1ULL << 6)
#define DS41_CAP_VISION_PACK_1214  (1ULL << 7)
#define DS41_CAP_WEIGHTLESS_GLP    (1ULL << 8)

// Weightless GLP hook points reported in ds41_engine_info_t::glp_hook_point
#define DS41_GLP_HOOK_NONE                0u
#define DS41_GLP_HOOK_POST_LAYER_RESIDUAL 1u
#define DS41_GLP_HOOK_HC_FOLD_PRE_ENGRAM  2u

typedef enum ds41_status_t {
    DS41_OK                = 0,
    DS41_ERR_INVALID_ARG   = -1,
    DS41_ERR_ABI_MISMATCH  = -2,
    DS41_ERR_ADMISSION     = -3,
    DS41_ERR_NOT_FOUND     = -4,
    DS41_ERR_OOM_FLOOR     = -5,
    DS41_ERR_INTERNAL      = -6,
    DS41_ERR_IMAGE_DATA    = -7   // ds41_engine_submit_images: see ds41_image_ref_t::result
} ds41_status_t;

typedef struct ds41_engine_t ds41_engine_t;

typedef struct ds41_init_cfg_t {
    uint32_t    abi_version;         // offset  0 (4 B)
    uint32_t    rank;                // offset  4 (4 B)
    uint32_t    world_size;          // offset  8 (4 B) - must be 4 for TP4 (1 allowed in mock/unit mode)
    uint32_t    max_model_len;       // offset 12 (4 B) - up to 1,048,576
    uint32_t    kv_pool_tokens;      // offset 16 (4 B)
    uint32_t    max_slots;           // offset 20 (4 B) - 1..64
    uint32_t    min_free_ram_mib;    // offset 24 (4 B) - hard floor (default 8192 MiB)
    uint8_t     reuse_exact;         // offset 28 (1 B) - default 1 (lossless KV 2:1 boundary replay)
    uint8_t     enable_skeleton_sam; // offset 29 (1 B) - default 1
    uint8_t     enable_conf_alloc;   // offset 30 (1 B) - default 1
    uint8_t     enable_prefill_repl; // offset 31 (1 B) - auto-gated by worst-rank MemAvailable
    const char* pack_path;           // offset 32 (8 B) - rank{r}.ds41 (nullable in mock)
    const char* peers;               // offset 40 (8 B) - comma-separated IPv4:port (nullable in mock)
    const char* verbs;               // offset 48 (8 B) - ConnectX-7 device list (nullable in mock)
    const char* glp_path;            // offset 56 (8 B) - optional Weightless GLP GGUF v3 path (NULL/empty = OFF)
    const char* vision_pack_path;    // offset 64 (8 B) - optional external vision_1214.ds41 override (NULL = zero-copy from rank0.ds41)
    float       glp_alpha;           // offset 72 (4 B) - alpha override when glp_has_alpha != 0 (ignored when 0)
    uint8_t     glp_has_alpha;       // offset 76 (1 B) - 1 = override file alpha with glp_alpha; 0 = use file alpha
    uint8_t     enable_vision;       // offset 77 (1 B) - 1 = opt-in native 1214 vision; 0 = OFF (zero overhead)
    uint8_t     reserved_flags[2];   // offset 78 (2 B) - must be 0
} ds41_init_cfg_t;

typedef struct ds41_engine_info_t {
    uint32_t abi_version;               // offset  0 (4 B)
    uint32_t max_model_len;             // offset  4 (4 B)
    uint64_t capabilities;              // offset  8 (8 B)
    uint64_t startup_digest;            // offset 16 (8 B)
    uint64_t cache_namespace_id;        // offset 24 (8 B) - 0 = stock lossless; non-zero = isolated GLP (sha256, alpha) namespace
    uint32_t kv_pool_tokens;            // offset 32 (4 B)
    uint32_t max_slots;                 // offset 36 (4 B)
    uint32_t prefill_shared_replicated; // offset 40 (4 B)
    float    glp_alpha;                 // offset 44 (4 B) - effective GLP alpha (0.0f when off/no-op)
    uint16_t glp_steered_layers;        // offset 48 (2 B) - number of layers with GLP directions (0..40)
    uint8_t  glp_enabled;               // offset 50 (1 B) - 1 if --glp file loaded (including alpha == 0.0f), 0 if stock
    uint8_t  glp_active;                // offset 51 (1 B) - 1 if GLP active (effective_alpha > 0 && steered_layers > 0)
    uint8_t  glp_hook_point;            // offset 52 (1 B) - DS41_GLP_HOOK_*
    uint8_t  vision_active;             // offset 53 (1 B) - 1 if opt-in native 1214 vision active & ready
    uint8_t  vision_weights_zero_copy;  // offset 54 (1 B) - 1 if rank 0 bound vision weights zero-copy from rank0.ds41
    uint8_t  info_reserved;             // offset 55 (1 B) - 0
    char     engine_name[64];           // offset 56 (64 B)
} ds41_engine_info_t;

#ifdef __cplusplus
static_assert(sizeof(void*) == 8, "ds41_fast.h ABI requires 64-bit pointers");
static_assert(sizeof(ds41_init_cfg_t) == 80, "ds41_init_cfg_t ABI size mismatch");
static_assert(alignof(ds41_init_cfg_t) == 8, "ds41_init_cfg_t ABI alignment mismatch");
static_assert(offsetof(ds41_init_cfg_t, abi_version) == 0, "abi_version offset");
static_assert(offsetof(ds41_init_cfg_t, rank) == 4, "rank offset");
static_assert(offsetof(ds41_init_cfg_t, world_size) == 8, "world_size offset");
static_assert(offsetof(ds41_init_cfg_t, max_model_len) == 12, "max_model_len offset");
static_assert(offsetof(ds41_init_cfg_t, kv_pool_tokens) == 16, "kv_pool_tokens offset");
static_assert(offsetof(ds41_init_cfg_t, max_slots) == 20, "max_slots offset");
static_assert(offsetof(ds41_init_cfg_t, min_free_ram_mib) == 24, "min_free_ram_mib offset");
static_assert(offsetof(ds41_init_cfg_t, reuse_exact) == 28, "reuse_exact offset");
static_assert(offsetof(ds41_init_cfg_t, enable_skeleton_sam) == 29, "enable_skeleton_sam offset");
static_assert(offsetof(ds41_init_cfg_t, enable_conf_alloc) == 30, "enable_conf_alloc offset");
static_assert(offsetof(ds41_init_cfg_t, enable_prefill_repl) == 31, "enable_prefill_repl offset");
static_assert(offsetof(ds41_init_cfg_t, pack_path) == 32, "pack_path offset");
static_assert(offsetof(ds41_init_cfg_t, peers) == 40, "peers offset");
static_assert(offsetof(ds41_init_cfg_t, verbs) == 48, "verbs offset");
static_assert(offsetof(ds41_init_cfg_t, glp_path) == 56, "glp_path offset");
static_assert(offsetof(ds41_init_cfg_t, vision_pack_path) == 64, "vision_pack_path offset");
static_assert(offsetof(ds41_init_cfg_t, glp_alpha) == 72, "glp_alpha offset");
static_assert(offsetof(ds41_init_cfg_t, glp_has_alpha) == 76, "glp_has_alpha offset");
static_assert(offsetof(ds41_init_cfg_t, enable_vision) == 77, "enable_vision offset");
static_assert(offsetof(ds41_init_cfg_t, reserved_flags) == 78, "reserved_flags offset");

static_assert(sizeof(ds41_engine_info_t) == 120, "ds41_engine_info_t ABI size mismatch");
static_assert(alignof(ds41_engine_info_t) == 8, "ds41_engine_info_t ABI alignment mismatch");
static_assert(offsetof(ds41_engine_info_t, abi_version) == 0, "info abi_version offset");
static_assert(offsetof(ds41_engine_info_t, max_model_len) == 4, "info max_model_len offset");
static_assert(offsetof(ds41_engine_info_t, capabilities) == 8, "info capabilities offset");
static_assert(offsetof(ds41_engine_info_t, startup_digest) == 16, "info startup_digest offset");
static_assert(offsetof(ds41_engine_info_t, cache_namespace_id) == 24, "info cache_namespace_id offset");
static_assert(offsetof(ds41_engine_info_t, kv_pool_tokens) == 32, "info kv_pool_tokens offset");
static_assert(offsetof(ds41_engine_info_t, max_slots) == 36, "info max_slots offset");
static_assert(offsetof(ds41_engine_info_t, prefill_shared_replicated) == 40, "info prefill_shared_replicated offset");
static_assert(offsetof(ds41_engine_info_t, glp_alpha) == 44, "info glp_alpha offset");
static_assert(offsetof(ds41_engine_info_t, glp_steered_layers) == 48, "info glp_steered_layers offset");
static_assert(offsetof(ds41_engine_info_t, glp_enabled) == 50, "info glp_enabled offset");
static_assert(offsetof(ds41_engine_info_t, glp_active) == 51, "info glp_active offset");
static_assert(offsetof(ds41_engine_info_t, glp_hook_point) == 52, "info glp_hook_point offset");
static_assert(offsetof(ds41_engine_info_t, vision_active) == 53, "info vision_active offset");
static_assert(offsetof(ds41_engine_info_t, vision_weights_zero_copy) == 54, "info vision_weights_zero_copy offset");
static_assert(offsetof(ds41_engine_info_t, info_reserved) == 55, "info info_reserved offset");
static_assert(offsetof(ds41_engine_info_t, engine_name) == 56, "info engine_name offset");
#endif

typedef struct ds41_req_params_t {
    uint64_t request_id;
    uint64_t seed;
    float    temperature;
    float    top_p;
    int32_t  top_k;
    int32_t  max_tokens;
    int32_t  reasoning_effort;    // 1..100
    uint8_t  thinking_mode;       // 1 = thinking, 0 = chat
} ds41_req_params_t;

typedef struct ds41_step_token_t {
    uint64_t request_id;
    int32_t  token_id;
    uint8_t  is_finished;
    uint8_t  finish_reason;       // 0=none, 1=eos, 2=length, 3=cancelled, 4=numerical fault
    uint8_t  from_sam;            // 1 if drafted by Skeleton SAM
    uint8_t  reserved;            // finish_reason 4: 1=NaN/Inf, 2=uncertified sample; else 0
} ds41_step_token_t;

typedef struct ds41_metrics_t {
    uint64_t steps_total;
    uint64_t draft_tokens_total;
    uint64_t accepted_tokens_total;
    uint64_t sam_accepted_total;
    uint64_t prefix_cache_hits;
    uint64_t prefix_cache_misses;
    uint32_t active_slots;
    uint32_t kv_used_tokens;
    uint64_t emitted_tokens_total;
    uint64_t spec_slot_steps_total;
} ds41_metrics_t;

// Engine lifecycle
ds41_status_t ds41_engine_create(const ds41_init_cfg_t* cfg, ds41_engine_t** out_engine);
void          ds41_engine_destroy(ds41_engine_t* engine);
ds41_status_t ds41_engine_info(const ds41_engine_t* engine, ds41_engine_info_t* out_info);

// Vision image input descriptor for ds41_engine_submit_vl() (v0.7 native 1214 VL).
// `patches_f32` holds [n_vit_h * n_vit_w * 588] normalized [-1, 1] RGB patches (3x14x14).
// `span_start`..`span_start + span_len` in `prompt_tokens` must contain `kImageTokenId` (129264),
// with `span_len == n_llm_h * (n_llm_w + 1) + 2` and `n_llm_{h,w} == ceil(n_vit_{h,w} / 3)`.
typedef struct ds41_image_input_t {
    const float* patches_f32;
    uint32_t     n_vit_h;
    uint32_t     n_vit_w;
    uint32_t     n_llm_h;
    uint32_t     n_llm_w;
    uint32_t     span_start;
    uint32_t     span_len;
} ds41_image_input_t;

// Request admission & execution (rank-invariant lockstep)
ds41_status_t ds41_engine_submit(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len
);
// Multimodal VL submission (delegates directly to ds41_engine_submit when num_images == 0).
ds41_status_t ds41_engine_submit_vl(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const ds41_image_input_t* images,
    size_t num_images
);

// Image descriptor for ds41_engine_submit_images() (optional symbol).
// Spans follow the ds41_image_input_t rules. Pixel data is optional per image:
//   - features_bf16: [span_len, 5120] BF16 rows this encoder produced earlier for the same source
//     (a feature cache); the ViT is skipped.
//   - patches_f32: preprocessed patches; the ViT runs. If features_out is set, it receives the
//     [span_len, 5120] BF16 rows.
//   - neither: allowed if the image lies entirely inside the reused prefix. Otherwise the submit
//     fails with DS41_ERR_IMAGE_DATA and result = DS41_IMAGE_NEEDED for every missing image.
// `source_id` identifies the pixels exactly: SHA-256 over the source bytes and the preprocessing
// identity. It is compared, with position, length and grid, before a cached prefix is reused.
// All-zero = unknown: the image never matches a cached one.
#define DS41_IMAGE_SKIPPED 1u  // inside the reused prefix: nothing encoded or sent
#define DS41_IMAGE_CACHED  2u  // features_bf16 used
#define DS41_IMAGE_ENCODED 3u  // ViT ran (features_out filled if given)
#define DS41_IMAGE_NEEDED  4u  // patches_f32 or features_bf16 required
#define DS41_IMAGE_FLAG_VERIFY 1u // both given: also run the ViT and compare the bytes (diagnostic)
typedef struct ds41_image_ref_t {
    const float*    patches_f32;
    const uint16_t* features_bf16;
    uint16_t*       features_out;
    uint8_t         source_id[32];
    uint32_t        n_vit_h;
    uint32_t        n_vit_w;
    uint32_t        n_llm_h;
    uint32_t        n_llm_w;
    uint32_t        span_start;
    uint32_t        span_len;
    uint32_t        flags;        // DS41_IMAGE_FLAG_*
    uint32_t        result;       // out: DS41_IMAGE_*, 0 if the submit failed earlier
} ds41_image_ref_t;
ds41_status_t ds41_engine_submit_images(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    ds41_image_ref_t* images,
    size_t num_images
);
ds41_status_t ds41_engine_cancel(ds41_engine_t* engine, uint64_t request_id);
// Terminal abort cleanup: quiesces CUDA work, clears pending vision injection descriptors,
// and immediately frees all active request slabs without requiring another distributed forward.
ds41_status_t ds41_engine_abort_all(ds41_engine_t* engine);

// Advances one lockstep engine iteration (may interleave short prefill + multi-slot verify)
ds41_status_t ds41_engine_step(
    ds41_engine_t* engine,
    ds41_step_token_t* out_tokens,
    size_t max_out_tokens,
    size_t* out_count
);

// Optional symbol (resolve with dlsym).
// Same as ds41_engine_step, but non-terminal tokens that are ready while more work remains in the
// step (first tokens of a prefill, with other prefills or streams still to run) are passed to
// `on_early` right away and are NOT repeated in `out_tokens`. Per request, early tokens always
// precede those returned by this call. `on_early` runs on the calling thread while the engine is
// locked: it must not block, must not call any ds41_engine_* function, and `tokens` is valid only
// during the call. Tokens passed early stay valid if the step then fails.
// on_early == NULL or DS41_EARLY_PUBLISH=0: identical to ds41_engine_step.
typedef void (*ds41_early_tokens_fn)(void* user, const ds41_step_token_t* tokens, size_t count);
ds41_status_t ds41_engine_step_early(
    ds41_engine_t* engine,
    ds41_step_token_t* out_tokens,
    size_t max_out_tokens,
    size_t* out_count,
    ds41_early_tokens_fn on_early,
    void* user
);

// Optional symbol (DS41_NVME_KV): background work of an idle rank 0. Call it from the thread that
// calls ds41_engine_step while no request is active. *next_ms = delay until the next call, 0 = never.
ds41_status_t ds41_engine_idle_tick(ds41_engine_t* engine, uint32_t* next_ms);

// Liveness & telemetry
ds41_status_t ds41_engine_health_generate(ds41_engine_t* engine, uint32_t timeout_ms);
ds41_status_t ds41_engine_metrics(const ds41_engine_t* engine, ds41_metrics_t* out_metrics);

// Prefix-cache observability (optional symbols, added after ABI v2 without changing it: the
// frontend resolves them with dlsym and treats a missing symbol as "not reported").
#define DS41_PREFIX_KIND_MISS   0u  // cold prefill of the whole prompt
#define DS41_PREFIX_KIND_CKPT   1u  // parked checkpoint adopted, prompt continues after it
#define DS41_PREFIX_KIND_EXACT  2u  // parked checkpoint covers the whole prompt
#define DS41_PREFIX_KIND_RESUME 3u  // DS41_PREFIX_RESUME: donor KV kept, replay from reused_tokens

typedef struct ds41_prefix_info_t {
    uint32_t kind;           // DS41_PREFIX_KIND_*
    uint32_t reused_tokens;  // prompt positions not prefilled again (checkpoint length / replay start)
    uint32_t prompt_tokens;
    uint32_t reserved;
} ds41_prefix_info_t;

typedef struct ds41_prefix_stats_t {
    uint64_t exact_hits;
    uint64_t ckpt_hits;
    uint64_t resume_hits;
    uint64_t misses;
    uint64_t reused_tokens_total;      // sum of reused_tokens over admitted requests
    uint64_t prefilled_tokens_total;   // sum of (prompt_tokens - reused_tokens)
    uint64_t cancel_parks;             // cancelled requests whose slot stayed parked with a checkpoint
    uint64_t cancel_parks_resume_only; // cancelled requests parked as resume-only donors
    uint64_t shared_adoptions;         // checkpoint hits served without consuming the parked slot
    uint64_t gate_redirects;           // longest checkpoint refused by the exactness gate
    uint64_t gate_not_prompt_end;      //   exact hit on a finish-end (decode) checkpoint
    uint64_t gate_provenance;          //   rows below the hit not from full-class prefill chunks
    uint64_t gate_small_continuation;  //   a continuation chunk would fall below the full-chunk class
    uint64_t gate_cold_final_chunk;    //   the cold run's final chunk is below the full-chunk class
} ds41_prefix_stats_t;

// Outcome of the prefix-cache lookup for an admitted request. Valid while the request is
// active (call it right after a successful submit). DS41_ERR_NOT_FOUND otherwise.
ds41_status_t ds41_engine_prefix_info(const ds41_engine_t* engine, uint64_t request_id,
                                      ds41_prefix_info_t* out_info);
ds41_status_t ds41_engine_prefix_stats(const ds41_engine_t* engine, ds41_prefix_stats_t* out_stats);

// Rank 0, optional. Time in microseconds, from now, until the first client stream would miss its next
// visible token if the engine committed no further token. Call it right before ds41_engine_step(); it
// applies to that step only. A negative value clears it. Scheduling only: output never depends on it.
ds41_status_t ds41_engine_set_stream_slack(ds41_engine_t* engine, int64_t slack_us);

#ifdef __cplusplus
static_assert(sizeof(ds41_prefix_info_t) == 16, "ds41_prefix_info_t size");
static_assert(sizeof(ds41_image_ref_t) == 88, "ds41_image_ref_t size");
static_assert(sizeof(ds41_prefix_stats_t) == 112, "ds41_prefix_stats_t size");
#endif

#ifdef __cplusplus
}
#endif

#endif // DS41_FAST_H
