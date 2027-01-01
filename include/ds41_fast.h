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
// 4 (v0.20.0): up to 128 images and 26,214 image tokens per request, DS41_IMAGE_SKIPPED also if other images are missing,
// ds41_engine_set_tokenizer, grammars without the request flag and the capability bit of v0.19.0, min_p of a request.
// 5 (v0.20.4): up to 1,024 images per request. The old limits, 128 images and 26,214 image tokens, count only behind the reused
// prefix, and more of them there give DS41_ERR_IMAGE_DATA. New in ds41_submit_opts_t: vision_host_mib, in bytes that had to be 0.
// 6: ds41_engine_set_request_grammar_v2, for hooks that begin later or end earlier (a budget for the thinking). A number of its
// own, because there is a library with 5 without this function.
#define DS41_ABI_VERSION 6u

// Capability bits negotiated at startup
#define DS41_CAP_LOSSLESS_0ULP     (1ULL << 0)
#define DS41_CAP_REUSE_EXACT       (1ULL << 1)
#define DS41_CAP_DSPARK_NATIVE     (1ULL << 2)
#define DS41_CAP_SKELETON_SAM      (1ULL << 3)  // not set any more; v0.20.4 was the last to set it
#define DS41_CAP_CONF_ROW_ALLOC    (1ULL << 4)
#define DS41_CAP_SHORT_PF_INTERLV  (1ULL << 5)
#define DS41_CAP_ENGRAM_DRAFT_PF   (1ULL << 6)
#define DS41_CAP_VISION_PACK_1214  (1ULL << 7)
#define DS41_CAP_WEIGHTLESS_GLP    (1ULL << 8)
#define DS41_CAP_GRAMMAR_MASK      (1ULL << 9)  // ds41_engine_set_request_grammar takes hooks
#define DS41_CAP_VISION_ASYNC      (1ULL << 10) // rank 0 encodes images in slices: ds41_engine_vision_begin works
#define DS41_CAP_PER_REQ_GLP       (1ULL << 11) // per-request GLP enable/disable via ds41_submit_opts_t::flags
// 1ULL << 12 and the request flag 1u << 2: v0.19.0 only, "a grammar follows this submit". Do not use them again.
#define DS41_CAP_TOKEN_FILTER      (1ULL << 13) // top_p < 1, top_k > 0 and min_p > 0 also at temperature > 0
#define DS41_CAP_VISION_DP_AUTO    (1ULL << 14) // idle-cluster multi-image Vision DP coexists with DS41_CAP_VISION_ASYNC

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
    DS41_ERR_INTERNAL        = -6,
    DS41_ERR_IMAGE_DATA      = -7,  // ds41_engine_submit_images: see ds41_image_ref_t::result
    DS41_ERR_NUMERICAL_FAULT = -8,  // ds41_engine_prompt_logprobs: rank-agreed numerical fault (engine stays healthy)
    DS41_ERR_CANCELLED       = -9   // ds41_engine_prompt_logprobs_cancellable: caller cancelled cooperatively
} ds41_status_t;

typedef struct ds41_engine_t ds41_engine_t;

typedef struct ds41_init_cfg_t {
    uint32_t    abi_version;         // offset  0 (4 B)
    uint32_t    rank;                // offset  4 (4 B)
    uint32_t    world_size;          // offset  8 (4 B) - 4 for TP4 (1 allowed in mock/unit mode; 3 is refused until the TP3 kernels land)
    uint32_t    max_model_len;       // offset 12 (4 B) - up to 1,048,576
    uint32_t    kv_pool_tokens;      // offset 16 (4 B)
    uint32_t    max_slots;           // offset 20 (4 B) - 1..128 (running and parked conversations together; at most 64 run at once)
    uint32_t    min_free_ram_mib;    // offset 24 (4 B) - hard floor (default 8192 MiB)
    uint8_t     reuse_exact;         // offset 28 (1 B) - default 1 (lossless KV 2:1 boundary replay)
    uint8_t     enable_skeleton_sam; // offset 29 (1 B) - without effect
    uint8_t     enable_conf_alloc;   // offset 30 (1 B) - default 1
    uint8_t     enable_prefill_repl; // offset 31 (1 B) - auto-gated by worst-rank MemAvailable
    const char* pack_path;           // offset 32 (8 B) - rank{r}.ds41 (nullable in mock)
    const char* peers;               // offset 40 (8 B) - comma-separated IPv4:port (nullable in mock)
    const char* verbs;               // offset 48 (8 B) - ConnectX-7 <dev>:<gid> list, two entries (four at world_size 3: next r0, r1, prev r0, r1)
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
    uint8_t  vision_row_limit_units;    // offset 55 (1 B) - rows of new images, all requests together, in 64 MiB. 0: 256 MiB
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
static_assert(offsetof(ds41_engine_info_t, vision_row_limit_units) == 55, "info vision_row_limit_units offset");
static_assert(offsetof(ds41_engine_info_t, engine_name) == 56, "info engine_name offset");
#endif

typedef struct ds41_req_params_t {
    uint64_t request_id;
    uint64_t seed;
    float    temperature;         // 0 selects greedy decoding. Positive values below 2^-20 are served at 2^-20.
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
    uint8_t  finish_reason;       // 0=none, 1=eos or grammar completion (retain token_id whenever token_id != EOS), 2=length, 3=cancelled, 4=fault (numerical or grammar)
    uint8_t  from_sam;            // 1 if it was a draft copied from earlier text, 0 if the draft model or the target gave it
    uint8_t  reserved;            // finish_reason 4: 1=NaN/Inf, 2=uncertified sample, 3=grammar callback/mask failure; else 0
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

// Per-request flags for ds41_submit_opts_t::flags (advertised by DS41_CAP_PER_REQ_GLP).
// Default (neither bit set): inherit engine-global GLP setting (backwards-compatible).
// Setting both bits simultaneously or setting GLP_ENABLE when --glp is not loaded returns DS41_ERR_INVALID_ARG.
#define DS41_REQ_FLAG_GLP_DISABLE  (1u << 0) // Force GLP OFF for this request (0-ULP stock, cache namespace 0)
#define DS41_REQ_FLAG_GLP_ENABLE   (1u << 1) // Force GLP ON for this request (requires engine glp_enabled == 1)
#define DS41_REQ_FLAG_KNOWN_MASK   (DS41_REQ_FLAG_GLP_DISABLE | DS41_REQ_FLAG_GLP_ENABLE)

// Optional extended submission flags for ds41_engine_submit_ex() (zero-initialized = default).
// `cache_salt_hash` is an exact caller-supplied 64-bit prefix-cache namespace identifier
// (0 = engine default namespace; non-zero = compared directly alongside the engine's GLP namespace).
// Callers needing strict string-equality isolation (such as ds41-serve) assign unique monotonic IDs.
typedef struct ds41_submit_opts_t {
    uint64_t cache_salt_hash;     // 0 = engine default namespace; non-zero = isolated prefix-cache namespace ID
    uint8_t  ignore_eos;          // 1 = do not stop on kEosTokenId; generate until max_tokens
    uint8_t  flags;               // DS41_REQ_FLAG_* bitmask (0 = legacy engine default)
    uint16_t vision_host_mib;     // MiB of pixels that the caller brings for one request at most, up to 1024. 0 = 256
    float    min_p;               // 0 = off, up to 1. Above 0 only with DS41_CAP_TOKEN_FILTER
} ds41_submit_opts_t;

// Request admission & execution (rank-invariant lockstep)
ds41_status_t ds41_engine_submit(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len
);
// Optional symbol (resolve with dlsym): extended text submission with per-request cache_salt
// isolation, ignore_eos, and cached_tokens readout.
ds41_status_t ds41_engine_submit_ex(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const ds41_submit_opts_t* opts,
    uint32_t* out_cached_tokens
);
// Optional symbol (resolve with dlsym): exact teacher-forced prompt log-probabilities over the
// full vocabulary (FP64 distributed log-softmax). `out_logprobs` must have `prompt_len` floats;
// `out_logprobs[0]` is NaN and `out_logprobs[i]` (i >= 1) is log P(prompt_tokens[i] | prompt[0..i-1]).
// Optional `out_next_token_id` and `out_next_logprob` receive greedy next token & logprob at the
// final prompt position when non-NULL.
ds41_status_t ds41_engine_prompt_logprobs(
    ds41_engine_t* engine,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    float* out_logprobs,
    int32_t* out_next_token_id,
    float* out_next_logprob
);
// Optional symbol (resolve with dlsym): cooperative chunk-boundary cancellable variant of
// ds41_engine_prompt_logprobs. `should_cancel(cancel_user)` returns non-zero to abort cleanly
// before the next chunk (resetting the temporary slot in lockstep and returning DS41_ERR_CANCELLED).
// `should_cancel` runs on the calling thread while the engine mutex is held: it must be
// non-blocking and must NOT call any `ds41_engine_*` function (re-entering the engine would deadlock).
typedef int (*ds41_cancel_check_fn)(void* user);
ds41_status_t ds41_engine_prompt_logprobs_cancellable(
    ds41_engine_t* engine,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    float* out_logprobs,
    int32_t* out_next_token_id,
    float* out_next_logprob,
    ds41_cancel_check_fn should_cancel,
    void* cancel_user
);
// Optional symbol (resolve with dlsym): cancellable prompt_logprobs with per-request opts
// (e.g. DS41_REQ_FLAG_GLP_DISABLE / DS41_REQ_FLAG_GLP_ENABLE for dual-model serving).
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
//     fails with DS41_ERR_IMAGE_DATA and result = DS41_IMAGE_NEEDED for every missing image,
//     DS41_IMAGE_SKIPPED for every image inside the reused prefix (the next submit can leave out its pixels).
// Up to 128 images may be not SKIPPED, with 26,214 tokens together. With more the submit fails with DS41_ERR_IMAGE_DATA, too,
// whatever data they have: add up their span_len. The same request fits only if more of it is in the prefix cache.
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
// Optional symbol (resolve with dlsym): multimodal submission with per-request opts (including
// DS41_REQ_FLAG_GLP_DISABLE / DS41_REQ_FLAG_GLP_ENABLE) and cached_tokens readout.
ds41_status_t ds41_engine_submit_images_ex(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    ds41_image_ref_t* images,
    size_t num_images,
    const ds41_submit_opts_t* opts,
    uint32_t* out_cached_tokens
);

// Sliced image encoding (DS41_CAP_VISION_ASYNC, rank 0; optional symbols, resolve with dlsym). Instead of
// running the ViT inside a submit, a job runs it in short slices between decode steps:
//   1. ds41_engine_submit_images without pixel data. If the image lies in the reused prefix, that is all.
//   2. Otherwise (DS41_IMAGE_NEEDED) ds41_engine_vision_begin, then ds41_engine_step as usual, also while
//      no request is active: every step runs one slice.
//   3. Once ds41_engine_vision_poll reports DS41_VISION_JOB_DONE, submit again with features_bf16.
// A failed or late job never touches running requests. While a job is partly encoded, a submit that would
// run the ViT itself (patches_f32) returns DS41_ERR_ADMISSION.
#define DS41_VISION_JOB_QUEUED  1u
#define DS41_VISION_JOB_RUNNING 2u
#define DS41_VISION_JOB_DONE    3u  // every unit ran and the rows were copied out after a stream sync
#define DS41_VISION_JOB_FAILED  4u  // see ds41_vision_job_status_t::error
typedef struct ds41_vision_job_req_t {
    const float* patches_f32;    // preprocessed patches, copied by the call
    uint8_t      source_id[32];  // as in ds41_image_ref_t; equal non-zero ids share one job
    uint32_t     n_vit_h;
    uint32_t     n_vit_w;
    uint32_t     deadline_ms;    // the job fails after this time; 0 = 120000
    uint32_t     reserved;       // must be 0
} ds41_vision_job_req_t;
typedef struct ds41_vision_job_status_t {
    uint32_t state;              // DS41_VISION_JOB_*
    int32_t  error;              // ds41_status_t of a failed job: DS41_ERR_OOM_FLOOR, DS41_ERR_ADMISSION (deadline)
                                 // or DS41_ERR_INTERNAL
    uint32_t units_done;
    uint32_t units_total;        // 0 until the job runs
    double   gpu_ms;
    uint32_t quanta;             // engine steps that ran a slice of it
    uint32_t reserved;
} ds41_vision_job_status_t;
// DS41_ERR_ADMISSION: four jobs exist, try again after one is given up. DS41_ERR_OOM_FLOOR: too little free
// memory, nothing was allocated. Every successful call needs one ds41_engine_vision_cancel, also after the
// job is done.
ds41_status_t ds41_engine_vision_begin(ds41_engine_t* engine, const ds41_vision_job_req_t* req, uint64_t* out_job);
// features_out (nullable): receives the [span_len, 5120] BF16 rows if, and only if, the state is DONE.
ds41_status_t ds41_engine_vision_poll(
    ds41_engine_t* engine,
    uint64_t job,
    uint16_t* features_out,
    size_t features_elems,
    ds41_vision_job_status_t* out_status
);
// Gives the job up. The last owner ends it in any state.
ds41_status_t ds41_engine_vision_cancel(ds41_engine_t* engine, uint64_t job);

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
// DS41_PREFIX_INFLIGHT_SHARE: a request that waits for another one's prefill reports MISS and 0
// reused tokens until it resumes from it, then RESUME. ds41_engine_prefix_stats counts it once,
// with the final outcome.
ds41_status_t ds41_engine_prefix_info(const ds41_engine_t* engine, uint64_t request_id,
                                      ds41_prefix_info_t* out_info);

// Optional symbol (resolve with dlsym): per-request phase timing, lock-free and safe to call
// from an HTTP thread while the engine is stepping (never takes the engine mutex). The engine
// publishes a fixed-size atomic table entry when it begins reading a request's prompt (or
// sampling an exact prefix-cache hit); `read_started` is 1 and `admitted_to_read_us` is the
// time from admission until that point, in microseconds. DS41_ERR_NOT_FOUND if no entry
// matches (request not started reading yet, or its slot was overwritten by a newer request).
typedef struct ds41_req_timing_t {
    uint8_t  read_started;
    uint8_t  pad[7];
    uint64_t admitted_to_read_us;
    uint64_t reserved;
} ds41_req_timing_t;
#ifdef __cplusplus
static_assert(sizeof(ds41_req_timing_t) == 24, "ds41_req_timing_t ABI size mismatch");
static_assert(alignof(ds41_req_timing_t) == 8, "ds41_req_timing_t ABI alignment mismatch");
static_assert(offsetof(ds41_req_timing_t, read_started) == 0, "read_started offset");
static_assert(offsetof(ds41_req_timing_t, pad) == 1, "pad offset");
static_assert(offsetof(ds41_req_timing_t, admitted_to_read_us) == 8, "admitted_to_read_us offset");
static_assert(offsetof(ds41_req_timing_t, reserved) == 16, "reserved offset");
#endif
ds41_status_t ds41_engine_request_timing(const ds41_engine_t* engine, uint64_t request_id,
                                         ds41_req_timing_t* out_timing);
ds41_status_t ds41_engine_prefix_stats(const ds41_engine_t* engine, ds41_prefix_stats_t* out_stats);

// Rank 0, optional. Time in microseconds, from now, until the first client stream would miss its next
// visible token if the engine committed no further token. Call it right before ds41_engine_step(); it
// applies to that step only. A negative value clears it. Scheduling only: output never depends on it.
ds41_status_t ds41_engine_set_stream_slack(ds41_engine_t* engine, int64_t slack_us);

// Rank 0, optional. The tokenizer of the server. The engine drafts from text with it (DS41_EDIT_COPY); output never
// depends on it. Both functions run inside this call and ds41_engine_step() and must not call the engine. `ctx` and the
// text of the tokens have to live as long as the engine.
typedef struct ds41_tokenizer_t {
    const void* ctx;
    // Bytes of a token. Returns their number, 0 for a token without text (special tokens).
    size_t (*token_text)(const void* ctx, int32_t token, const uint8_t** out_text);
    // Tokens of a piece of text. Returns their number, or -1 if they do not fit into `cap`.
    int32_t (*encode)(const void* ctx, const uint8_t* text, size_t len, int32_t* out_tokens, size_t cap);
} ds41_tokenizer_t;
ds41_status_t ds41_engine_set_tokenizer(ds41_engine_t* engine, const ds41_tokenizer_t* tokenizer);

// Per-request constrained grammar decoding hooks (optional symbol, zero ABI break).
//
// `build_verify_masks` builds per-row allowed-token bitmasks `[num_rows * vocab_words]` for
// non-speculative (`num_drafts == 0`, `num_rows == 1`) or speculative (`num_drafts == K`,
// `num_rows == K + 1`) verification from the committed grammar state WITHOUT mutating it:
//   - row 0 continues the last committed token (current committed state),
//   - row i+1 continues `draft_tokens[0..=i]` via a temporary walk of the grammar state,
//   - `out_row_active[r] == 1`: bit `(t & 31)` of `out_masks[r * vocab_words + (t >> 5)]` == 1 iff
//     token `t` is allowed on row `r`;
//   - `out_row_active[r] == 0`: row `r` is unconstrained (e.g. unarmed inside `<think>...</think>`,
//     or after a rejected / completing / dead-end draft).
// Returns 0 on success, non-zero on error.
//
// `advance_committed` advances the committed grammar state by `num_tokens` actually emitted tokens
// (never called for rejected speculative drafts!). Returns:
//    0 = continue
//    1 = complete (document finished; engine terminates request cleanly with finish_reason=1 after
//        this token — callers MUST retain the closing token whenever token_id != EOS!)
//   -1 = dead-end / invalid token (engine terminates request with finish_reason fault; any return
//        value other than 0 or 1 is treated as a grammar fault!)
//
// `destroy` releases `user_ctx`. Once `ds41_engine_set_request_grammar` returns `DS41_OK`, the
// engine owns `user_ctx` and invokes `destroy` exactly once on request finish/cancel/abort/destroy.
// If `ds41_engine_set_request_grammar` fails, the engine does NOT invoke `destroy`.
// When `user_ctx != NULL`, `destroy` MUST be non-NULL.
//
// Threading & exception contract: `build_verify_masks`, `advance_committed`, and `destroy` during
// step/cancel/abort are invoked synchronously while holding the engine mutex; `destroy` during
// `ds41_engine_destroy` runs under the caller's exclusive teardown ownership without acquiring the
// engine mutex (no concurrent API calls may be in flight). Callbacks MUST NOT re-enter any
// `ds41_engine_*` API and MUST NOT throw C++ exceptions across the C ABI boundary (the engine also
// guards against foreign C++ exceptions defensively).
typedef struct ds41_grammar_hooks_t {
    void* user_ctx;
    int32_t (*build_verify_masks)(
        void*          user_ctx,
        const int32_t* draft_tokens,
        size_t         num_drafts,
        uint32_t       vocab_words,
        uint32_t*      out_masks,
        uint8_t*       out_row_active
    );
    int32_t (*advance_committed)(
        void*          user_ctx,
        const int32_t* tokens,
        size_t         num_tokens
    );
    void (*destroy)(void* user_ctx);
} ds41_grammar_hooks_t;

// Optional symbol (resolve with dlsym): attach constrained-grammar callbacks to a freshly admitted
// request before it begins decoding (or clear with hooks == NULL). Without DS41_CAP_GRAMMAR_MASK, hooks get DS41_ERR_INVALID_ARG.
ds41_status_t ds41_engine_set_request_grammar(
    ds41_engine_t*              engine,
    uint64_t                    request_id,
    const ds41_grammar_hooks_t* hooks
);

// The same for hooks that allow everything for the first `first_checked` tokens, and again behind `last_token` (-1: they never
// do). Up to there the request runs like one without hooks, with every fast path of its own and of the requests next to it.
// `advance_committed` gets these tokens, too. Once `last_token` is committed, the engine destroys the hooks.
// Other arguments need another name: a caller that finds this symbol knows how to call it.
ds41_status_t ds41_engine_set_request_grammar_v2(
    ds41_engine_t*              engine,
    uint64_t                    request_id,
    const ds41_grammar_hooks_t* hooks,
    uint32_t                    first_checked,
    int32_t                     last_token
);

#ifdef __cplusplus
static_assert(sizeof(ds41_prefix_info_t) == 16, "ds41_prefix_info_t size");
static_assert(sizeof(ds41_image_ref_t) == 88, "ds41_image_ref_t size");
static_assert(sizeof(ds41_vision_job_req_t) == 56, "ds41_vision_job_req_t size");
static_assert(sizeof(ds41_vision_job_status_t) == 32, "ds41_vision_job_status_t size");
static_assert(sizeof(ds41_prefix_stats_t) == 112, "ds41_prefix_stats_t size");
static_assert(sizeof(ds41_submit_opts_t) == 16, "ds41_submit_opts_t size");
static_assert(alignof(ds41_submit_opts_t) == 8, "ds41_submit_opts_t alignment");
static_assert(offsetof(ds41_submit_opts_t, cache_salt_hash) == 0, "submit_opts cache_salt_hash offset");
static_assert(offsetof(ds41_submit_opts_t, ignore_eos) == 8, "submit_opts ignore_eos offset");
static_assert(offsetof(ds41_submit_opts_t, flags) == 9, "submit_opts flags offset");
static_assert(offsetof(ds41_submit_opts_t, vision_host_mib) == 10, "submit_opts vision_host_mib offset");
static_assert(offsetof(ds41_submit_opts_t, min_p) == 12, "submit_opts min_p offset");
static_assert(sizeof(ds41_grammar_hooks_t) == 32, "ds41_grammar_hooks_t size");
static_assert(sizeof(ds41_tokenizer_t) == 24, "ds41_tokenizer_t size");
#endif

#ifdef __cplusplus
}
#endif

#endif // DS41_FAST_H
