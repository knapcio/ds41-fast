//! Zero-dependency POSIX `dlopen` FFI bridge to `libds41_fast.{so,dylib}` (`ds41_fast.h` ABI v2).

use crate::tokenizer1214::BpeTokenizer1214;
use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::{Arc, OnceLock};

pub const DS41_ABI_VERSION: u32 = 6;

/// `library`: its ABI version, if it got far enough to report one.
pub fn abi_mismatch(library: Option<u32>) -> String {
    let library = library.map_or("another ABI version".to_string(), |v| format!("ABI {v}"));
    format!(
        "this ds41-serve needs a libds41_fast.so with ABI {DS41_ABI_VERSION}, but the library has {library}: \
         deploy both from the same release"
    )
}
pub const DS41_CAP_VISION_PACK_1214: u64 = 1u64 << 7;
pub const DS41_CAP_WEIGHTLESS_GLP: u64 = 1u64 << 8;
pub const DS41_CAP_GRAMMAR_MASK: u64 = 1u64 << 9;
/// Rank 0 encodes images in slices between decode steps (DS41_VISION_ASYNC=1).
pub const DS41_CAP_VISION_ASYNC: u64 = 1u64 << 10;
/// Engine supports per-request GLP enable/disable via `ds41_submit_opts_t::flags`.
pub const DS41_CAP_PER_REQ_GLP: u64 = 1u64 << 11;
/// The engine serves top_p, top_k and `Ds41SubmitOpts::min_p` at temperature > 0.
pub const DS41_CAP_TOKEN_FILTER: u64 = 1u64 << 13;
/// Idle-cluster multi-image Vision DP coexists with `DS41_CAP_VISION_ASYNC`.
pub const DS41_CAP_VISION_DP_AUTO: u64 = 1u64 << 14;
pub const DS41_REQ_FLAG_GLP_DISABLE: u8 = 1u8 << 0;
pub const DS41_REQ_FLAG_GLP_ENABLE: u8 = 1u8 << 1;
#[allow(dead_code)]
pub const DS41_REQ_FLAG_KNOWN_MASK: u8 = DS41_REQ_FLAG_GLP_DISABLE | DS41_REQ_FLAG_GLP_ENABLE;
pub const DS41_GLP_ALPHA_MAX: f32 = 8.0;
#[allow(dead_code)]
pub const DS41_GLP_HOOK_NONE: u8 = 0;
#[allow(dead_code)]
pub const DS41_GLP_HOOK_POST_LAYER_RESIDUAL: u8 = 1;
#[allow(dead_code)]
pub const DS41_GLP_HOOK_HC_FOLD_PRE_ENGRAM: u8 = 2;
pub const DS41_OK: i32 = 0;
pub const DS41_ERR_ABI_MISMATCH: i32 = -2;
pub const DS41_ERR_INVALID_ARG: i32 = -1;
pub const DS41_ERR_ADMISSION: i32 = -3;
pub const DS41_ERR_NOT_FOUND: i32 = -4;
pub const DS41_ERR_OOM_FLOOR: i32 = -5;
pub const DS41_ERR_INTERNAL: i32 = -6;
/// `ds41_engine_submit_images`: an image outside the reused prefix has no pixel data.
pub const DS41_ERR_IMAGE_DATA: i32 = -7;
/// `ds41_engine_prompt_logprobs`: rank-agreed numerical fault (engine remains healthy).
pub const DS41_ERR_NUMERICAL_FAULT: i32 = -8;
/// `ds41_engine_prompt_logprobs_cancellable`: caller cancelled cooperatively.
pub const DS41_ERR_CANCELLED: i32 = -9;

pub const DS41_IMAGE_SKIPPED: u32 = 1;
pub const DS41_IMAGE_CACHED: u32 = 2;
pub const DS41_IMAGE_ENCODED: u32 = 3;
pub const DS41_IMAGE_NEEDED: u32 = 4;
pub const DS41_IMAGE_FLAG_VERIFY: u32 = 1;

#[repr(C)]
pub struct Ds41InitCfg {
    pub abi_version: u32,
    pub rank: u32,
    pub world_size: u32,
    pub max_model_len: u32,
    pub kv_pool_tokens: u32,
    pub max_slots: u32,
    pub min_free_ram_mib: u32,
    pub reuse_exact: u8,
    pub enable_skeleton_sam: u8,
    pub enable_conf_alloc: u8,
    pub enable_prefill_repl: u8,
    pub pack_path: *const c_char,
    pub peers: *const c_char,
    pub verbs: *const c_char,
    pub glp_path: *const c_char,
    pub vision_pack_path: *const c_char,
    pub glp_alpha: f32,
    pub glp_has_alpha: u8,
    pub enable_vision: u8,
    pub reserved_flags: [u8; 2],
}

#[repr(C)]
pub struct Ds41EngineInfo {
    pub abi_version: u32,
    pub max_model_len: u32,
    pub capabilities: u64,
    pub startup_digest: u64,
    pub cache_namespace_id: u64,
    pub kv_pool_tokens: u32,
    pub max_slots: u32,
    pub prefill_shared_replicated: u32,
    pub glp_alpha: f32,
    pub glp_steered_layers: u16,
    pub glp_enabled: u8,
    pub glp_active: u8,
    pub glp_hook_point: u8,
    pub vision_active: u8,
    pub vision_weights_zero_copy: u8,
    pub vision_row_limit_units: u8,
    pub engine_name: [c_char; 64],
}

const _: () = {
    assert!(std::mem::size_of::<Ds41InitCfg>() == 80);
    assert!(std::mem::align_of::<Ds41InitCfg>() == 8);
    assert!(std::mem::offset_of!(Ds41InitCfg, abi_version) == 0);
    assert!(std::mem::offset_of!(Ds41InitCfg, rank) == 4);
    assert!(std::mem::offset_of!(Ds41InitCfg, world_size) == 8);
    assert!(std::mem::offset_of!(Ds41InitCfg, max_model_len) == 12);
    assert!(std::mem::offset_of!(Ds41InitCfg, kv_pool_tokens) == 16);
    assert!(std::mem::offset_of!(Ds41InitCfg, max_slots) == 20);
    assert!(std::mem::offset_of!(Ds41InitCfg, min_free_ram_mib) == 24);
    assert!(std::mem::offset_of!(Ds41InitCfg, reuse_exact) == 28);
    assert!(std::mem::offset_of!(Ds41InitCfg, enable_skeleton_sam) == 29);
    assert!(std::mem::offset_of!(Ds41InitCfg, enable_conf_alloc) == 30);
    assert!(std::mem::offset_of!(Ds41InitCfg, enable_prefill_repl) == 31);
    assert!(std::mem::offset_of!(Ds41InitCfg, pack_path) == 32);
    assert!(std::mem::offset_of!(Ds41InitCfg, peers) == 40);
    assert!(std::mem::offset_of!(Ds41InitCfg, verbs) == 48);
    assert!(std::mem::offset_of!(Ds41InitCfg, glp_path) == 56);
    assert!(std::mem::offset_of!(Ds41InitCfg, vision_pack_path) == 64);
    assert!(std::mem::offset_of!(Ds41InitCfg, glp_alpha) == 72);
    assert!(std::mem::offset_of!(Ds41InitCfg, glp_has_alpha) == 76);
    assert!(std::mem::offset_of!(Ds41InitCfg, enable_vision) == 77);
    assert!(std::mem::offset_of!(Ds41InitCfg, reserved_flags) == 78);

    assert!(std::mem::size_of::<Ds41EngineInfo>() == 120);
    assert!(std::mem::align_of::<Ds41EngineInfo>() == 8);
    assert!(std::mem::offset_of!(Ds41EngineInfo, abi_version) == 0);
    assert!(std::mem::offset_of!(Ds41EngineInfo, max_model_len) == 4);
    assert!(std::mem::offset_of!(Ds41EngineInfo, capabilities) == 8);
    assert!(std::mem::offset_of!(Ds41EngineInfo, startup_digest) == 16);
    assert!(std::mem::offset_of!(Ds41EngineInfo, cache_namespace_id) == 24);
    assert!(std::mem::offset_of!(Ds41EngineInfo, kv_pool_tokens) == 32);
    assert!(std::mem::offset_of!(Ds41EngineInfo, max_slots) == 36);
    assert!(std::mem::offset_of!(Ds41EngineInfo, prefill_shared_replicated) == 40);
    assert!(std::mem::offset_of!(Ds41EngineInfo, glp_alpha) == 44);
    assert!(std::mem::offset_of!(Ds41EngineInfo, glp_steered_layers) == 48);
    assert!(std::mem::offset_of!(Ds41EngineInfo, glp_enabled) == 50);
    assert!(std::mem::offset_of!(Ds41EngineInfo, glp_active) == 51);
    assert!(std::mem::offset_of!(Ds41EngineInfo, glp_hook_point) == 52);
    assert!(std::mem::offset_of!(Ds41EngineInfo, vision_active) == 53);
    assert!(std::mem::offset_of!(Ds41EngineInfo, vision_weights_zero_copy) == 54);
    assert!(std::mem::offset_of!(Ds41EngineInfo, vision_row_limit_units) == 55);
    assert!(std::mem::offset_of!(Ds41EngineInfo, engine_name) == 56);
};

#[repr(C)]
#[derive(Debug)]
pub struct Ds41ReqParams {
    pub request_id: u64,
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub max_tokens: i32,
    pub reasoning_effort: i32,
    pub thinking_mode: u8,
}

/// Result of `LoadedEngine::prompt_logprobs`: per-token prompt logprobs plus optional greedy next token.
pub struct PromptLogprobsOutput {
    pub logprobs: Vec<f32>,
    pub next_token: Option<(i32, f32)>,
}

#[repr(C)]
#[derive(Copy, Clone, Default, Debug, PartialEq)]
pub struct Ds41SubmitOpts {
    pub cache_salt_hash: u64,
    pub ignore_eos: u8,
    pub flags: u8,
    /// MiB of pixels that a request brings at most. 0 = 256
    pub vision_host_mib: u16,
    pub min_p: f32,
}

impl Ds41SubmitOpts {
    pub fn is_default(&self) -> bool {
        self.cache_salt_hash == 0
            && self.ignore_eos == 0
            && self.flags == 0
            && self.vision_host_mib == 0
            && self.min_p == 0.0
    }
}

const _: () = {
    assert!(std::mem::size_of::<Ds41SubmitOpts>() == 16);
    assert!(std::mem::align_of::<Ds41SubmitOpts>() == 8);
    assert!(std::mem::offset_of!(Ds41SubmitOpts, cache_salt_hash) == 0);
    assert!(std::mem::offset_of!(Ds41SubmitOpts, ignore_eos) == 8);
    assert!(std::mem::offset_of!(Ds41SubmitOpts, flags) == 9);
    assert!(std::mem::offset_of!(Ds41SubmitOpts, vision_host_mib) == 10);
    assert!(std::mem::offset_of!(Ds41SubmitOpts, min_p) == 12);
};

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Ds41ImageInput {
    pub patches_f32: *const f32,
    pub n_vit_h: u32,
    pub n_vit_w: u32,
    pub n_llm_h: u32,
    pub n_llm_w: u32,
    pub span_start: u32,
    pub span_len: u32,
}

/// `ds41_image_ref_t` (optional symbol `ds41_engine_submit_images`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Ds41ImageRef {
    pub patches_f32: *const f32,
    pub features_bf16: *const u16,
    pub features_out: *mut u16,
    pub source_id: [u8; 32],
    pub n_vit_h: u32,
    pub n_vit_w: u32,
    pub n_llm_h: u32,
    pub n_llm_w: u32,
    pub span_start: u32,
    pub span_len: u32,
    pub flags: u32,
    pub result: u32,
}
const _: () = assert!(std::mem::size_of::<Ds41ImageRef>() == 88);

pub const DS41_VISION_JOB_DONE: u32 = 3;
pub const DS41_VISION_JOB_FAILED: u32 = 4;

/// `ds41_vision_job_req_t` (optional symbol `ds41_engine_vision_begin`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Ds41VisionJobReq {
    pub patches_f32: *const f32,
    pub source_id: [u8; 32],
    pub n_vit_h: u32,
    pub n_vit_w: u32,
    pub deadline_ms: u32,
    pub reserved: u32,
}

/// `ds41_vision_job_status_t` (optional symbol `ds41_engine_vision_poll`).
#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct Ds41VisionJobStatus {
    pub state: u32,
    pub error: i32,
    pub units_done: u32,
    pub units_total: u32,
    pub gpu_ms: f64,
    pub quanta: u32,
    pub reserved: u32,
}
const _: () = {
    assert!(std::mem::size_of::<Ds41VisionJobReq>() == 56);
    assert!(std::mem::offset_of!(Ds41VisionJobReq, n_vit_h) == 40);
    assert!(std::mem::size_of::<Ds41VisionJobStatus>() == 32);
    assert!(std::mem::offset_of!(Ds41VisionJobStatus, gpu_ms) == 16);
};

#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct Ds41StepToken {
    pub request_id: u64,
    pub token_id: i32,
    pub is_finished: u8,
    pub finish_reason: u8,
    pub from_sam: u8,
    pub reserved: u8,
}

#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct Ds41Metrics {
    pub steps_total: u64,
    pub draft_tokens_total: u64,
    pub accepted_tokens_total: u64,
    pub sam_accepted_total: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub active_slots: u32,
    pub kv_used_tokens: u32,
    pub emitted_tokens_total: u64,
    pub spec_slot_steps_total: u64,
    // Rust-only tail after the original C layout. Filled via a separate out pointer.
    pub kv_resident_tokens: u32,
}
const _: () = assert!(std::mem::offset_of!(Ds41Metrics, kv_resident_tokens) == 72);

extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

const RTLD_NOW: i32 = 2;
#[cfg(target_os = "linux")]
const RTLD_LOAD_FLAGS: i32 = RTLD_NOW | 0x01000; // RTLD_NOW | RTLD_NODELETE
#[cfg(target_os = "macos")]
const RTLD_LOAD_FLAGS: i32 = RTLD_NOW | 0x80; // RTLD_NOW | RTLD_NODELETE
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
const RTLD_LOAD_FLAGS: i32 = RTLD_NOW;

type FnCreate = unsafe extern "C" fn(*const Ds41InitCfg, *mut *mut c_void) -> i32;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnInfo = unsafe extern "C" fn(*const c_void, *mut Ds41EngineInfo) -> i32;
type FnSubmit = unsafe extern "C" fn(*mut c_void, *const Ds41ReqParams, *const i32, usize) -> i32;
type FnSubmitEx = unsafe extern "C" fn(
    *mut c_void,
    *const Ds41ReqParams,
    *const i32,
    usize,
    *const Ds41SubmitOpts,
    *mut u32,
) -> i32;
type FnPromptLogprobs = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    usize,
    *mut f32,
    *mut i32,
    *mut f32,
) -> i32;
type FnCancelCheck = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnPromptLogprobsCancellable = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    usize,
    *mut f32,
    *mut i32,
    *mut f32,
    Option<FnCancelCheck>,
    *mut c_void,
) -> i32;
type FnPromptLogprobsEx = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    usize,
    *const Ds41SubmitOpts,
    *mut f32,
    *mut i32,
    *mut f32,
    Option<FnCancelCheck>,
    *mut c_void,
) -> i32;
type FnSubmitVl = unsafe extern "C" fn(
    *mut c_void,
    *const Ds41ReqParams,
    *const i32,
    usize,
    *const Ds41ImageInput,
    usize,
) -> i32;
type FnSubmitImages = unsafe extern "C" fn(
    *mut c_void,
    *const Ds41ReqParams,
    *const i32,
    usize,
    *mut Ds41ImageRef,
    usize,
) -> i32;
type FnSubmitImagesEx = unsafe extern "C" fn(
    *mut c_void,
    *const Ds41ReqParams,
    *const i32,
    usize,
    *mut Ds41ImageRef,
    usize,
    *const Ds41SubmitOpts,
    *mut u32,
) -> i32;
type FnVisionBegin = unsafe extern "C" fn(*mut c_void, *const Ds41VisionJobReq, *mut u64) -> i32;
type FnVisionPoll = unsafe extern "C" fn(*mut c_void, u64, *mut u16, usize, *mut Ds41VisionJobStatus) -> i32;
type FnCancel = unsafe extern "C" fn(*mut c_void, u64) -> i32;
type FnAbortAll = unsafe extern "C" fn(*mut c_void) -> i32;
type FnStep = unsafe extern "C" fn(*mut c_void, *mut Ds41StepToken, usize, *mut usize) -> i32;
type EarlyTokensFn = unsafe extern "C" fn(*mut c_void, *const Ds41StepToken, usize);
type FnStepEarly =
    unsafe extern "C" fn(*mut c_void, *mut Ds41StepToken, usize, *mut usize, EarlyTokensFn, *mut c_void) -> i32;
type FnHealth = unsafe extern "C" fn(*mut c_void, u32) -> i32;
type FnMetrics = unsafe extern "C" fn(*const c_void, *mut Ds41Metrics) -> i32;
type FnMetricsResident = unsafe extern "C" fn(*const c_void, *mut Ds41Metrics, *mut u32) -> i32;
type FnPrefixInfo = unsafe extern "C" fn(*const c_void, u64, *mut Ds41PrefixInfo) -> i32;
type FnSetStreamSlack = unsafe extern "C" fn(*mut c_void, i64) -> i32;
type FnPrefixStats = unsafe extern "C" fn(*const c_void, *mut Ds41PrefixStats) -> i32;
type FnIdleTick = unsafe extern "C" fn(*mut c_void, *mut u32) -> i32;
type FnBuildVerifyMasks = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    usize,
    u32,
    *mut u32,
    *mut u8,
) -> i32;
type FnAdvanceCommitted = unsafe extern "C" fn(*mut c_void, *const i32, usize) -> i32;
type FnDestroyGrammar = unsafe extern "C" fn(*mut c_void);
type FnSetRequestGrammar = unsafe extern "C" fn(*mut c_void, u64, *const Ds41GrammarHooks) -> i32;
type FnSetRequestGrammarV2 = unsafe extern "C" fn(*mut c_void, u64, *const Ds41GrammarHooks, u32, i32) -> i32;

/// For hooks that do not check every token: the first `first_checked` ones are free, and so are all behind `last`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreeTokens {
    pub first_checked: u32,
    pub last: i32,
}

/// `ds41_tokenizer_t` (optional symbol `ds41_engine_set_tokenizer`).
#[repr(C)]
struct Ds41Tokenizer {
    ctx: *const c_void,
    token_text: unsafe extern "C" fn(*const c_void, i32, *mut *const u8) -> usize,
    encode: unsafe extern "C" fn(*const c_void, *const u8, usize, *mut i32, usize) -> i32,
}
const _: () = assert!(std::mem::size_of::<Ds41Tokenizer>() == 24);
type FnSetTokenizer = unsafe extern "C" fn(*mut c_void, *const Ds41Tokenizer) -> i32;

/// What the callbacks of `Ds41Tokenizer` read.
struct TokenizerCtx {
    tokenizer: Arc<BpeTokenizer1214>,
    texts: OnceLock<Vec<Box<[u8]>>>, // filled when an engine asks for the first one
}

unsafe extern "C" fn tokenizer_token_text(ctx: *const c_void, token: i32, out: *mut *const u8) -> usize {
    let ctx = &*ctx.cast::<TokenizerCtx>();
    let text = usize::try_from(token).ok().and_then(|i| ctx.texts.get_or_init(|| ctx.tokenizer.token_texts()).get(i)).map_or(&[][..], |t| &t[..]);
    *out = text.as_ptr();
    text.len()
}

/// The text may end inside a character, which is then left out.
unsafe extern "C" fn tokenizer_encode(ctx: *const c_void, text: *const u8, len: usize, out: *mut i32, cap: usize) -> i32 {
    let ctx = &*ctx.cast::<TokenizerCtx>();
    let bytes = std::slice::from_raw_parts(text, len);
    let text = match std::str::from_utf8(bytes) {
        Ok(t) => t,
        Err(e) if e.error_len().is_none() => std::str::from_utf8_unchecked(&bytes[..e.valid_up_to()]),
        Err(_) => return -1,
    };
    let ids = ctx.tokenizer.encode_literal_bpe_serial(text);
    if ids.len() > cap {
        return -1;
    }
    std::ptr::copy_nonoverlapping(ids.as_ptr(), out, ids.len());
    ids.len() as i32
}

/// `ds41_grammar_hooks_t` (optional symbols `ds41_engine_set_request_grammar` and `ds41_engine_set_request_grammar_v2`).
/// Raw C descriptor; do not copy/clone because `user_ctx` has single-owner lifetime semantics.
#[repr(C)]
pub struct Ds41GrammarHooks {
    pub user_ctx: *mut c_void,
    pub build_verify_masks: Option<FnBuildVerifyMasks>,
    pub advance_committed: Option<FnAdvanceCommitted>,
    pub destroy: Option<FnDestroyGrammar>,
}
const _: () = assert!(std::mem::size_of::<Ds41GrammarHooks>() == 32);

/// Non-copyable RAII owner for a `Ds41GrammarHooks` allocation.
/// Ownership transfers into the C engine only when `LoadedEngine::set_request_grammar` returns `DS41_OK`;
/// otherwise `Drop` invokes `destroy(user_ctx)` exactly once.
pub struct OwnedGrammarHooks(Ds41GrammarHooks);

// Safety: `OwnedGrammarHooks` is created from a `Send` boxed session with single-owner transfer semantics.
unsafe impl Send for OwnedGrammarHooks {}

impl OwnedGrammarHooks {
    /// Wrap raw C grammar callbacks + owned context pointer into a single-owner RAII handle.
    ///
    /// # Safety
    /// - `hooks.user_ctx` must be exclusively owned by this handle (or null if `hooks.destroy` is null).
    /// - When `hooks.user_ctx` is non-null, `hooks.destroy` must be `Some(...)` and safe to call once.
    /// - `hooks.build_verify_masks` and `hooks.advance_committed` must never unwind across the C ABI.
    pub unsafe fn from_raw(hooks: Ds41GrammarHooks) -> Self {
        Self(hooks)
    }
}

impl Drop for OwnedGrammarHooks {
    fn drop(&mut self) {
        if !self.0.user_ctx.is_null() {
            if let Some(destroy) = self.0.destroy {
                unsafe { destroy(self.0.user_ctx) };
            }
            self.0.user_ctx = std::ptr::null_mut();
        }
    }
}

// `ds41_prefix_info_t::kind` values (documented here; the frontend only reads reused_tokens).
#[allow(dead_code)]
pub const DS41_PREFIX_KIND_MISS: u32 = 0;
#[allow(dead_code)]
pub const DS41_PREFIX_KIND_CKPT: u32 = 1;
#[allow(dead_code)]
pub const DS41_PREFIX_KIND_EXACT: u32 = 2;
#[allow(dead_code)]
pub const DS41_PREFIX_KIND_RESUME: u32 = 3;

/// `ds41_prefix_info_t`: prefix-cache outcome of one admitted request (optional symbol).
#[repr(C)]
#[derive(Copy, Clone, Default, Debug, PartialEq, Eq)]
pub struct Ds41PrefixInfo {
    pub kind: u32,
    pub reused_tokens: u32,
    pub prompt_tokens: u32,
    pub reserved: u32,
}

/// `ds41_prefix_stats_t`: engine-wide prefix-cache counters (optional symbol).
#[repr(C)]
#[derive(Copy, Clone, Default, Debug, PartialEq, Eq)]
pub struct Ds41PrefixStats {
    pub exact_hits: u64,
    pub ckpt_hits: u64,
    pub resume_hits: u64,
    pub misses: u64,
    pub reused_tokens_total: u64,
    pub prefilled_tokens_total: u64,
    pub cancel_parks: u64,
    pub cancel_parks_resume_only: u64,
    pub shared_adoptions: u64,
    pub gate_redirects: u64,
    pub gate_not_prompt_end: u64,
    pub gate_provenance: u64,
    pub gate_small_continuation: u64,
    pub gate_cold_final_chunk: u64,
}

const _: () = {
    assert!(std::mem::size_of::<Ds41PrefixInfo>() == 16);
    assert!(std::mem::size_of::<Ds41PrefixStats>() == 112);
};

#[derive(Clone, Debug)]
pub struct EngineLoadConfig {
    pub rank: u32,
    pub world_size: u32,
    pub max_model_len: u32,
    pub kv_pool_tokens: u32,
    pub max_slots: u32,
    pub min_free_ram_mib: u32,
    pub reuse_exact: bool,
    pub enable_conf_alloc: bool,
    pub enable_prefill_repl: bool,
    pub pack_path: Option<String>,
    pub peers: Option<String>,
    pub verbs: Option<String>,
    pub glp_path: Option<String>,
    pub glp_alpha: Option<f32>,
    pub enable_vision: bool,
    pub vision_pack_path: Option<String>,
}

impl Default for EngineLoadConfig {
    fn default() -> Self {
        Self {
            rank: 0,
            world_size: 4,
            max_model_len: 1_048_576,
            kv_pool_tokens: 2_097_152,
            max_slots: 64,
            min_free_ram_mib: 8192,
            reuse_exact: true,
            enable_conf_alloc: true,
            enable_prefill_repl: true,
            pack_path: None,
            peers: None,
            verbs: None,
            glp_path: None,
            glp_alpha: None,
            enable_vision: false,
            vision_pack_path: None,
        }
    }
}

/// `ds41_mock_vision_t` of src/mock_engine.cpp.
#[cfg(test)]
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct MockVision {
    pub enable: u32,
    pub unit_us: u32,
    pub sleep_us: u32,
    pub fail_unit: u32,
    pub lost_unit: u32,
    pub lost_begin: u32,
    pub avail_mib: u64,
}

#[cfg(test)]
impl Default for MockVision {
    fn default() -> Self {
        Self { enable: 1, unit_us: 8000, sleep_us: 0, fail_unit: u32::MAX, lost_unit: u32::MAX, lost_begin: 0, avail_mib: 1 << 20 }
    }
}

pub struct LoadedEngine {
    lib: *mut c_void,
    eng: *mut c_void,
    world_size: u32,
    fn_destroy: FnDestroy,
    fn_info: FnInfo,
    fn_submit: FnSubmit,
    // Optional (resolved with dlsym, absent in older libraries).
    fn_submit_ex: Option<FnSubmitEx>,
    fn_prompt_logprobs: Option<FnPromptLogprobs>,
    fn_prompt_logprobs_cancellable: Option<FnPromptLogprobsCancellable>,
    fn_prompt_logprobs_ex: Option<FnPromptLogprobsEx>,
    fn_submit_vl: FnSubmitVl,
    fn_cancel: FnCancel,
    fn_abort_all: FnAbortAll,
    fn_step: FnStep,
    // Optional (resolved with dlsym, absent in older libraries).
    fn_step_early: Option<FnStepEarly>,
    #[allow(dead_code)]
    fn_health: FnHealth,
    fn_metrics: FnMetrics,
    fn_metrics_resident: Option<FnMetricsResident>,
    // Optional (resolved with dlsym, absent in older libraries).
    fn_prefix_info: Option<FnPrefixInfo>,
    fn_prefix_stats: Option<FnPrefixStats>,
    fn_submit_images: Option<FnSubmitImages>,
    fn_submit_images_ex: Option<FnSubmitImagesEx>,
    fn_vision_begin: Option<FnVisionBegin>,
    fn_vision_poll: Option<FnVisionPoll>,
    fn_vision_cancel: Option<FnCancel>,
    fn_idle_tick: Option<FnIdleTick>,
    fn_set_stream_slack: Option<FnSetStreamSlack>,
    fn_set_request_grammar: Option<FnSetRequestGrammar>,
    fn_set_request_grammar_v2: Option<FnSetRequestGrammarV2>,
    fn_set_tokenizer: Option<FnSetTokenizer>,
    // The engine keeps a pointer to it.
    tokenizer: OnceLock<Box<TokenizerCtx>>,
    // Keep CString buffers alive across the entire lifetime of `eng` since C/CUDA engines copy Ds41InitCfg by value.
    _pack_path: Option<CString>,
    _peers: Option<CString>,
    _verbs: Option<CString>,
    _glp_path: Option<CString>,
    _vision_pack_path: Option<CString>,
}

unsafe impl Send for LoadedEngine {}
unsafe impl Sync for LoadedEngine {}

impl LoadedEngine {
    #[allow(dead_code)]
    pub fn load(lib_path: &str, max_slots: u32) -> Result<Self, String> {
        let cfg = EngineLoadConfig {
            max_slots,
            ..EngineLoadConfig::default()
        };
        Self::load_with_cfg(lib_path, &cfg)
    }

    pub fn load_with_cfg(lib_path: &str, load_cfg: &EngineLoadConfig) -> Result<Self, String> {
        let cpath = CString::new(lib_path).map_err(|e| format!("invalid --lib path: {e}"))?;
        let c_pack = match &load_cfg.pack_path {
            Some(s) if !s.is_empty() => Some(CString::new(s.as_str()).map_err(|e| format!("invalid --pack path: {e}"))?),
            _ => None,
        };
        let c_peers = match &load_cfg.peers {
            Some(s) if !s.is_empty() => Some(CString::new(s.as_str()).map_err(|e| format!("invalid --peers value: {e}"))?),
            _ => None,
        };
        let c_verbs = match &load_cfg.verbs {
            Some(s) if !s.is_empty() => Some(CString::new(s.as_str()).map_err(|e| format!("invalid --verbs value: {e}"))?),
            _ => None,
        };
        let c_glp = match &load_cfg.glp_path {
            Some(s) if !s.is_empty() => Some(CString::new(s.as_str()).map_err(|e| format!("invalid --glp path: {e}"))?),
            Some(_) => return Err("--glp path must be non-empty".to_string()),
            None => None,
        };
        let (glp_has_alpha, glp_alpha) = match load_cfg.glp_alpha {
            Some(a) => {
                if c_glp.is_none() {
                    return Err("--glp-alpha requires --glp".to_string());
                }
                if !a.is_finite() || !(0.0..=DS41_GLP_ALPHA_MAX).contains(&a) {
                    return Err(format!("invalid --glp-alpha '{a}': expected finite float in 0.0..={DS41_GLP_ALPHA_MAX}"));
                }
                (1u8, if a == 0.0 { 0.0 } else { a })
            }
            None => (0u8, 0.0f32),
        };
        let c_vision_pack = match &load_cfg.vision_pack_path {
            Some(s) if !s.is_empty() => {
                if !load_cfg.enable_vision {
                    return Err("--vision-pack requires --vision".to_string());
                }
                Some(CString::new(s.as_str()).map_err(|e| format!("invalid --vision-pack path: {e}"))?)
            }
            Some(_) => return Err("--vision-pack path must be non-empty".to_string()),
            None => None,
        };

        let lib = unsafe { dlopen(cpath.as_ptr(), RTLD_LOAD_FLAGS) };
        if lib.is_null() {
            return Err(format!("dlopen failed for {lib_path}"));
        }
        // RAII guard ensures dlclose() even if any dlsym() fails early
        struct LibGuard(*mut c_void);
        impl Drop for LibGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe { dlclose(self.0); }
                }
            }
        }
        let mut guard = LibGuard(lib);
        unsafe {
            let sym = |name: &str| -> Result<*mut c_void, String> {
                let cn = CString::new(name).unwrap();
                let p = dlsym(lib, cn.as_ptr());
                if p.is_null() {
                    Err(format!("missing symbol {name}"))
                } else {
                    Ok(p)
                }
            };
            let fn_create: FnCreate = std::mem::transmute(sym("ds41_engine_create")?);
            let fn_destroy: FnDestroy = std::mem::transmute(sym("ds41_engine_destroy")?);
            let fn_info: FnInfo = std::mem::transmute(sym("ds41_engine_info")?);
            let fn_submit: FnSubmit = std::mem::transmute(sym("ds41_engine_submit")?);
            let fn_submit_ex: Option<FnSubmitEx> =
                sym("ds41_engine_submit_ex").ok().map(|p| std::mem::transmute::<*mut c_void, FnSubmitEx>(p));
            let fn_prompt_logprobs: Option<FnPromptLogprobs> =
                sym("ds41_engine_prompt_logprobs").ok().map(|p| std::mem::transmute::<*mut c_void, FnPromptLogprobs>(p));
            let fn_prompt_logprobs_cancellable: Option<FnPromptLogprobsCancellable> =
                sym("ds41_engine_prompt_logprobs_cancellable")
                    .ok()
                    .map(|p| std::mem::transmute::<*mut c_void, FnPromptLogprobsCancellable>(p));
            let fn_prompt_logprobs_ex: Option<FnPromptLogprobsEx> =
                sym("ds41_engine_prompt_logprobs_ex")
                    .ok()
                    .map(|p| std::mem::transmute::<*mut c_void, FnPromptLogprobsEx>(p));
            let fn_submit_vl: FnSubmitVl = std::mem::transmute(sym("ds41_engine_submit_vl")?);
            let fn_cancel: FnCancel = std::mem::transmute(sym("ds41_engine_cancel")?);
            let fn_abort_all: FnAbortAll = std::mem::transmute(sym("ds41_engine_abort_all")?);
            let fn_step: FnStep = std::mem::transmute(sym("ds41_engine_step")?);
            let fn_step_early: Option<FnStepEarly> =
                sym("ds41_engine_step_early").ok().map(|p| std::mem::transmute::<*mut c_void, FnStepEarly>(p));
            let fn_health: FnHealth = std::mem::transmute(sym("ds41_engine_health_generate")?);
            let fn_metrics: FnMetrics = std::mem::transmute(sym("ds41_engine_metrics")?);
            let fn_metrics_resident = sym("ds41_engine_metrics_with_resident").ok()
                .map(|p| std::mem::transmute::<*mut c_void, FnMetricsResident>(p));
            let fn_prefix_info: Option<FnPrefixInfo> =
                sym("ds41_engine_prefix_info").ok().map(|p| std::mem::transmute::<*mut c_void, FnPrefixInfo>(p));
            let fn_prefix_stats: Option<FnPrefixStats> =
                sym("ds41_engine_prefix_stats").ok().map(|p| std::mem::transmute::<*mut c_void, FnPrefixStats>(p));
            let fn_submit_images: Option<FnSubmitImages> =
                sym("ds41_engine_submit_images").ok().map(|p| std::mem::transmute::<*mut c_void, FnSubmitImages>(p));
            let fn_submit_images_ex: Option<FnSubmitImagesEx> =
                sym("ds41_engine_submit_images_ex").ok().map(|p| std::mem::transmute::<*mut c_void, FnSubmitImagesEx>(p));
            let fn_vision_begin: Option<FnVisionBegin> =
                sym("ds41_engine_vision_begin").ok().map(|p| std::mem::transmute::<*mut c_void, FnVisionBegin>(p));
            let fn_vision_poll: Option<FnVisionPoll> =
                sym("ds41_engine_vision_poll").ok().map(|p| std::mem::transmute::<*mut c_void, FnVisionPoll>(p));
            let fn_vision_cancel: Option<FnCancel> =
                sym("ds41_engine_vision_cancel").ok().map(|p| std::mem::transmute::<*mut c_void, FnCancel>(p));
            let fn_idle_tick: Option<FnIdleTick> =
                sym("ds41_engine_idle_tick").ok().map(|p| std::mem::transmute::<*mut c_void, FnIdleTick>(p));

            let fn_set_stream_slack: Option<FnSetStreamSlack> =
                sym("ds41_engine_set_stream_slack").ok().map(|p| std::mem::transmute::<*mut c_void, FnSetStreamSlack>(p));
            let fn_set_request_grammar: Option<FnSetRequestGrammar> =
                sym("ds41_engine_set_request_grammar").ok().map(|p| std::mem::transmute::<*mut c_void, FnSetRequestGrammar>(p));
            let fn_set_request_grammar_v2: Option<FnSetRequestGrammarV2> =
                sym("ds41_engine_set_request_grammar_v2").ok().map(|p| std::mem::transmute::<*mut c_void, FnSetRequestGrammarV2>(p));
            let fn_set_tokenizer: Option<FnSetTokenizer> =
                sym("ds41_engine_set_tokenizer").ok().map(|p| std::mem::transmute::<*mut c_void, FnSetTokenizer>(p));

            let cfg = Ds41InitCfg {
                abi_version: DS41_ABI_VERSION,
                rank: load_cfg.rank,
                world_size: load_cfg.world_size,
                max_model_len: load_cfg.max_model_len,
                kv_pool_tokens: load_cfg.kv_pool_tokens,
                max_slots: load_cfg.max_slots,
                min_free_ram_mib: load_cfg.min_free_ram_mib,
                reuse_exact: u8::from(load_cfg.reuse_exact),
                enable_skeleton_sam: 0,
                enable_conf_alloc: u8::from(load_cfg.enable_conf_alloc),
                enable_prefill_repl: u8::from(load_cfg.enable_prefill_repl),
                pack_path: c_pack.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                peers: c_peers.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                verbs: c_verbs.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                glp_path: c_glp.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                vision_pack_path: c_vision_pack.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                glp_alpha,
                glp_has_alpha,
                enable_vision: u8::from(load_cfg.enable_vision),
                reserved_flags: [0u8; 2],
            };
            let mut eng: *mut c_void = std::ptr::null_mut();
            let rc = fn_create(&cfg, &mut eng);
            if rc == DS41_ERR_ABI_MISMATCH {
                return Err(abi_mismatch(None));
            }
            if rc != DS41_OK || eng.is_null() {
                return Err(format!("ds41_engine_create failed: rc={rc}"));
            }
            // Fail-closed ABI version & GLP activation verification
            let mut info: Ds41EngineInfo = std::mem::zeroed();
            let irc = fn_info(eng, &mut info);
            if irc != DS41_OK || info.abi_version != DS41_ABI_VERSION {
                fn_destroy(eng);
                return Err(abi_mismatch(Some(info.abi_version)));
            }
            if c_glp.is_some() {
                if (info.capabilities & DS41_CAP_WEIGHTLESS_GLP) == 0
                    || info.glp_enabled == 0
                    || info.cache_namespace_id == 0
                {
                    fn_destroy(eng);
                    return Err("engine failed to activate Weightless GLP namespace".to_string());
                }
            } else if info.glp_enabled != 0 || info.glp_active != 0 || info.cache_namespace_id != 0 {
                fn_destroy(eng);
                return Err("engine reported non-stock GLP state while --glp was not requested".to_string());
            }
            if load_cfg.enable_vision {
                if (info.capabilities & DS41_CAP_VISION_PACK_1214) == 0 || info.vision_active == 0 {
                    fn_destroy(eng);
                    return Err("engine failed to activate native 1214 vision".to_string());
                }
            } else if (info.capabilities & DS41_CAP_VISION_PACK_1214) != 0
                || info.vision_active != 0
                || info.vision_weights_zero_copy != 0
            {
                fn_destroy(eng);
                return Err("engine reported active vision state while --vision was not requested".to_string());
            }
            guard.0 = std::ptr::null_mut(); // ownership transferred to LoadedEngine
            Ok(Self {
                lib,
                eng,
                world_size: load_cfg.world_size,
                fn_destroy,
                fn_info,
                fn_submit,
                fn_submit_ex,
                fn_prompt_logprobs,
                fn_prompt_logprobs_cancellable,
                fn_prompt_logprobs_ex,
                fn_submit_vl,
                fn_cancel,
                fn_abort_all,
                fn_step,
                fn_step_early,
                fn_health,
                fn_metrics,
                fn_metrics_resident,
                fn_prefix_info,
                fn_prefix_stats,
                fn_submit_images,
                fn_submit_images_ex,
                fn_vision_begin,
                fn_vision_poll,
                fn_vision_cancel,
                fn_idle_tick,
                fn_set_stream_slack,
                fn_set_request_grammar,
                fn_set_request_grammar_v2,
                fn_set_tokenizer,
                tokenizer: OnceLock::new(),
                _pack_path: c_pack,
                _peers: c_peers,
                _verbs: c_verbs,
                _glp_path: c_glp,
                _vision_pack_path: c_vision_pack,
            })
        }
    }

    pub fn world_size(&self) -> u32 {
        self.world_size
    }

    pub fn info(&self) -> Ds41EngineInfo {
        unsafe {
            let mut info: Ds41EngineInfo = std::mem::zeroed();
            (self.fn_info)(self.eng, &mut info);
            info
        }
    }

    pub fn submit(&self, params: &Ds41ReqParams, prompt: &[i32]) -> i32 {
        unsafe { (self.fn_submit)(self.eng, params, prompt.as_ptr(), prompt.len()) }
    }

    /// Extended text submission with per-request `cache_salt` and `ignore_eos`.
    /// Fails closed with `DS41_ERR_NOT_FOUND` if non-default options are requested
    /// on a library that does not export `ds41_engine_submit_ex`.
    pub fn submit_ex(
        &self,
        params: &Ds41ReqParams,
        prompt: &[i32],
        opts: &Ds41SubmitOpts,
    ) -> Result<u32, i32> {
        if let Some(f) = self.fn_submit_ex {
            let mut cached: u32 = 0;
            let rc = unsafe {
                f(
                    self.eng,
                    params,
                    prompt.as_ptr(),
                    prompt.len(),
                    opts,
                    &mut cached,
                )
            };
            if rc == DS41_OK {
                Ok(cached)
            } else {
                Err(rc)
            }
        } else if opts.is_default() {
            let rc = self.submit(params, prompt);
            if rc == DS41_OK { Ok(0) } else { Err(rc) }
        } else {
            Err(DS41_ERR_NOT_FOUND)
        }
    }

    #[allow(dead_code)]
    pub fn prompt_logprobs(
        &self,
        prompt: &[i32],
        want_next: bool,
    ) -> Result<PromptLogprobsOutput, i32> {
        let never = std::sync::atomic::AtomicBool::new(false);
        self.prompt_logprobs_cancellable(prompt, want_next, &never)
    }

    pub fn prompt_logprobs_cancellable(
        &self,
        prompt: &[i32],
        want_next: bool,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<PromptLogprobsOutput, i32> {
        self.prompt_logprobs_ex_cancellable(prompt, &Ds41SubmitOpts::default(), want_next, cancelled)
    }

    pub fn prompt_logprobs_ex_cancellable(
        &self,
        prompt: &[i32],
        opts: &Ds41SubmitOpts,
        want_next: bool,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<PromptLogprobsOutput, i32> {
        unsafe extern "C" fn check_cancel_atomic(user: *mut c_void) -> c_int {
            if user.is_null() {
                return 0;
            }
            let flag = unsafe { &*(user as *const std::sync::atomic::AtomicBool) };
            c_int::from(flag.load(std::sync::atomic::Ordering::Acquire))
        }
        if !opts.is_default() && self.fn_prompt_logprobs_ex.is_none() {
            return Err(DS41_ERR_NOT_FOUND);
        }
        if self.fn_prompt_logprobs_ex.is_none()
            && self.fn_prompt_logprobs_cancellable.is_none()
            && self.fn_prompt_logprobs.is_none()
        {
            return Err(DS41_ERR_NOT_FOUND);
        }
        if prompt.is_empty() {
            return Err(DS41_ERR_INVALID_ARG);
        }
        let mut lps = vec![f32::NAN; prompt.len()];
        let mut next_tok: i32 = 0;
        let mut next_lp: f32 = f32::NAN;
        let (tok_ptr, lp_ptr) = if want_next {
            (&mut next_tok as *mut i32, &mut next_lp as *mut f32)
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };
        let rc = if let Some(fe) = self.fn_prompt_logprobs_ex {
            unsafe {
                fe(
                    self.eng,
                    prompt.as_ptr(),
                    prompt.len(),
                    opts,
                    lps.as_mut_ptr(),
                    tok_ptr,
                    lp_ptr,
                    Some(check_cancel_atomic),
                    (cancelled as *const std::sync::atomic::AtomicBool).cast_mut().cast::<c_void>(),
                )
            }
        } else if let Some(fc) = self.fn_prompt_logprobs_cancellable {
            unsafe {
                fc(
                    self.eng,
                    prompt.as_ptr(),
                    prompt.len(),
                    lps.as_mut_ptr(),
                    tok_ptr,
                    lp_ptr,
                    Some(check_cancel_atomic),
                    (cancelled as *const std::sync::atomic::AtomicBool).cast_mut().cast::<c_void>(),
                )
            }
        } else {
            let f = self.fn_prompt_logprobs.unwrap();
            unsafe {
                f(
                    self.eng,
                    prompt.as_ptr(),
                    prompt.len(),
                    lps.as_mut_ptr(),
                    tok_ptr,
                    lp_ptr,
                )
            }
        };
        if rc == DS41_OK {
            Ok(PromptLogprobsOutput {
                logprobs: lps,
                next_token: want_next.then_some((next_tok, next_lp)),
            })
        } else {
            Err(rc)
        }
    }

    pub fn submit_vl(
        &self,
        params: &Ds41ReqParams,
        prompt: &[i32],
        images: &[Ds41ImageInput],
    ) -> i32 {
        if images.is_empty() {
            return self.submit(params, prompt);
        }
        unsafe {
            (self.fn_submit_vl)(
                self.eng,
                params,
                prompt.as_ptr(),
                prompt.len(),
                images.as_ptr(),
                images.len(),
            )
        }
    }

    /// Like a library from before `ds41_engine_submit_images`.
    #[cfg(test)]
    pub fn without_image_refs(mut self) -> Self {
        (self.fn_submit_images, self.fn_submit_images_ex) = (None, None);
        self
    }

    pub fn supports_image_refs(&self) -> bool {
        self.fn_submit_images.is_some()
    }

    pub fn supports_image_refs_ex(&self) -> bool {
        self.fn_submit_images_ex.is_some()
    }

    pub fn supports_per_req_glp(&self) -> bool {
        self.fn_submit_ex.is_some() && (self.info().capabilities & DS41_CAP_PER_REQ_GLP) != 0
    }

    pub fn supports_token_filters(&self) -> bool {
        self.fn_submit_ex.is_some() && (self.info().capabilities & DS41_CAP_TOKEN_FILTER) != 0
    }

    /// `ds41_engine_submit_images`; writes each `result`. Only with `supports_image_refs()`.
    pub fn submit_images(&self, params: &Ds41ReqParams, prompt: &[i32], images: &mut [Ds41ImageRef]) -> i32 {
        let Some(f) = self.fn_submit_images else { return DS41_ERR_INVALID_ARG };
        unsafe { f(self.eng, params, prompt.as_ptr(), prompt.len(), images.as_mut_ptr(), images.len()) }
    }

    /// `ds41_engine_submit_images_ex`; writes each `result` and returns cached token count.
    pub fn submit_images_ex(
        &self,
        params: &Ds41ReqParams,
        prompt: &[i32],
        images: &mut [Ds41ImageRef],
        opts: &Ds41SubmitOpts,
    ) -> Result<u32, i32> {
        if let Some(f) = self.fn_submit_images_ex {
            let mut cached: u32 = 0;
            let rc = unsafe {
                f(
                    self.eng,
                    params,
                    prompt.as_ptr(),
                    prompt.len(),
                    images.as_mut_ptr(),
                    images.len(),
                    opts,
                    &mut cached,
                )
            };
            if rc == DS41_OK {
                Ok(cached)
            } else {
                Err(rc)
            }
        } else if opts.is_default() {
            let rc = self.submit_images(params, prompt, images);
            if rc == DS41_OK { Ok(0) } else { Err(rc) }
        } else {
            Err(DS41_ERR_NOT_FOUND)
        }
    }

    /// The engine encodes images in slices between steps instead of inside a submit.
    pub fn supports_vision_async(&self) -> bool {
        self.supports_image_refs()
            && self.fn_vision_begin.is_some()
            && self.fn_vision_poll.is_some()
            && self.fn_vision_cancel.is_some()
            && (self.info().capabilities & DS41_CAP_VISION_ASYNC) != 0
    }

    /// Starts an encoder job after checking `patches` matches the grid (`n_vit_h * n_vit_w * 588`).
    /// Every job needs one `vision_cancel`, also after it is done.
    pub fn vision_begin(
        &self,
        patches: &[f32],
        source_id: [u8; 32],
        n_vit_h: u32,
        n_vit_w: u32,
        deadline_ms: u32,
    ) -> Result<u64, i32> {
        let Some(f) = self.fn_vision_begin else { return Err(DS41_ERR_INVALID_ARG) };
        let expected = (n_vit_h as usize)
            .checked_mul(n_vit_w as usize)
            .and_then(|n| n.checked_mul(588));
        if expected != Some(patches.len()) || patches.is_empty() {
            return Err(DS41_ERR_INVALID_ARG);
        }
        let req = Ds41VisionJobReq {
            patches_f32: patches.as_ptr(),
            source_id,
            n_vit_h,
            n_vit_w,
            deadline_ms,
            reserved: 0,
        };
        let mut job = 0u64;
        let rc = unsafe { f(self.eng, &req, &mut job) };
        if rc == DS41_OK { Ok(job) } else { Err(rc) }
    }

    /// State of a job; fills `rows` only if it is DS41_VISION_JOB_DONE. An empty slice polls status only.
    pub fn vision_poll(&self, job: u64, rows: &mut [u16]) -> Result<Ds41VisionJobStatus, i32> {
        let Some(f) = self.fn_vision_poll else { return Err(DS41_ERR_INVALID_ARG) };
        let mut st = Ds41VisionJobStatus::default();
        let ptr = if rows.is_empty() { std::ptr::null_mut() } else { rows.as_mut_ptr() };
        let rc = unsafe { f(self.eng, job, ptr, rows.len(), &mut st) };
        if rc == DS41_OK { Ok(st) } else { Err(rc) }
    }

    pub fn vision_cancel(&self, job: u64) -> i32 {
        self.fn_vision_cancel.map_or(DS41_ERR_INVALID_ARG, |f| unsafe { f(self.eng, job) })
    }

    /// Hook of the mock library: turns the vision jobs on without the environment, and injects faults.
    #[cfg(test)]
    pub fn mock_vision_async(&self, set: &MockVision) -> i32 {
        type FnMock = unsafe extern "C" fn(*mut c_void, *const MockVision) -> i32;
        unsafe {
            let p = dlsym(self.lib, c"ds41_mock_vision_async".as_ptr());
            assert!(!p.is_null(), "not the mock library");
            std::mem::transmute::<*mut c_void, FnMock>(p)(self.eng, set)
        }
    }

    /// Hook of the mock library: toggles `DS41_CAP_VISION_DP_AUTO` to exercise frontend `direct_dp` routing.
    #[cfg(test)]
    pub fn mock_vision_dp_auto(&self, on: bool) -> i32 {
        type FnMock = unsafe extern "C" fn(*mut c_void, u32) -> i32;
        unsafe {
            let p = dlsym(self.lib, c"ds41_mock_vision_dp_auto".as_ptr());
            assert!(!p.is_null(), "not the mock library");
            std::mem::transmute::<*mut c_void, FnMock>(p)(self.eng, u32::from(on))
        }
    }

    /// Hook of the mock library: the next `steps` steps work, all later ones do nothing until the next call
    /// (`u32::MAX` = no limit). So a job or an answer stays as it is until the test lets it go on.
    #[cfg(test)]
    pub fn mock_steps(&self, steps: u32) {
        type FnMock = unsafe extern "C" fn(*mut c_void, u32) -> i32;
        unsafe {
            let p = dlsym(self.lib, c"ds41_mock_steps".as_ptr());
            assert!(!p.is_null(), "not the mock library");
            assert_eq!(std::mem::transmute::<*mut c_void, FnMock>(p)(self.eng, steps), DS41_OK);
        }
    }

    /// Hook of the mock library: every request drafts `drafts` tokens in each step, the ones that the target will draw or
    /// (`own_draw`) others now and then.
    #[cfg(test)]
    pub fn mock_drafts(&self, drafts: u32, own_draw: bool) {
        type FnMock = unsafe extern "C" fn(*mut c_void, u32, u32) -> i32;
        unsafe {
            let p = dlsym(self.lib, c"ds41_mock_drafts".as_ptr());
            assert!(!p.is_null(), "not the mock library");
            assert_eq!(std::mem::transmute::<*mut c_void, FnMock>(p)(self.eng, drafts, u32::from(own_draw)), DS41_OK);
        }
    }

    /// Hook of the mock library: it breaks when the request `req_id` comes.
    #[cfg(test)]
    pub fn mock_lost_submit(&self, req_id: u64) {
        type FnMock = unsafe extern "C" fn(*mut c_void, u64) -> i32;
        unsafe {
            let p = dlsym(self.lib, c"ds41_mock_lost_submit".as_ptr());
            assert!(!p.is_null(), "not the mock library");
            assert_eq!(std::mem::transmute::<*mut c_void, FnMock>(p)(self.eng, req_id), DS41_OK);
        }
    }

    /// Hook of the mock library: how many scorings have stood still so far (`mock_steps(0)`).
    #[cfg(test)]
    pub fn mock_scorings(&self) -> u32 {
        type FnMock = unsafe extern "C" fn(*mut c_void) -> u32;
        unsafe {
            let p = dlsym(self.lib, c"ds41_mock_scorings".as_ptr());
            assert!(!p.is_null(), "not the mock library");
            std::mem::transmute::<*mut c_void, FnMock>(p)(self.eng)
        }
    }

    /// Hook of the mock library: switches its idle load on. After how many ms the load of this pause began, `None` = not yet.
    #[cfg(test)]
    pub fn mock_idle_load(&self, on: bool) -> Option<u32> {
        type FnMock = unsafe extern "C" fn(*mut c_void, u32) -> u32;
        unsafe {
            let p = dlsym(self.lib, c"ds41_mock_idle_load".as_ptr());
            assert!(!p.is_null(), "not the mock library");
            let ms = std::mem::transmute::<*mut c_void, FnMock>(p)(self.eng, u32::from(on));
            (ms != u32::MAX).then_some(ms)
        }
    }

    pub fn cancel(&self, req_id: u64) -> i32 {
        unsafe { (self.fn_cancel)(self.eng, req_id) }
    }

    pub fn abort_all(&self) -> i32 {
        unsafe { (self.fn_abort_all)(self.eng) }
    }

    pub fn step(&self, out: &mut [Ds41StepToken]) -> Result<usize, i32> {
        let mut count: usize = 0;
        let rc = unsafe { (self.fn_step)(self.eng, out.as_mut_ptr(), out.len(), &mut count) };
        if rc == DS41_OK { Ok(count) } else { Err(rc) }
    }

    /// `step()`, but tokens that are ready while the step still has other work to do are passed to
    /// `on_early` right away instead of being returned. `on_early` must not block or call the engine.
    /// Falls back to `step()` with a library that lacks the symbol.
    pub fn step_early<F: FnMut(&[Ds41StepToken])>(
        &self,
        out: &mut [Ds41StepToken],
        on_early: &mut F,
    ) -> Result<usize, i32> {
        struct EarlyCtx<'a, F> {
            f: &'a mut F,
            panic_payload: Option<Box<dyn std::any::Any + Send>>,
        }
        unsafe extern "C" fn trampoline<F: FnMut(&[Ds41StepToken])>(
            user: *mut c_void,
            tokens: *const Ds41StepToken,
            count: usize,
        ) {
            if user.is_null() || tokens.is_null() || count == 0 {
                return;
            }
            let ctx = unsafe { &mut *(user as *mut EarlyCtx<'_, F>) };
            if ctx.panic_payload.is_some() {
                return;
            }
            let slice = unsafe { std::slice::from_raw_parts(tokens, count) };
            if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                (ctx.f)(slice);
            })) {
                ctx.panic_payload = Some(payload);
            }
        }
        let Some(f) = self.fn_step_early else {
            return self.step(out);
        };
        let mut count: usize = 0;
        let mut ctx = EarlyCtx { f: on_early, panic_payload: None };
        let user = (&mut ctx as *mut EarlyCtx<'_, F>) as *mut c_void;
        let rc = unsafe { f(self.eng, out.as_mut_ptr(), out.len(), &mut count, trampoline::<F>, user) };
        if let Some(payload) = ctx.panic_payload {
            std::panic::resume_unwind(payload);
        }
        if rc == DS41_OK { Ok(count) } else { Err(rc) }
    }

    #[allow(dead_code)]
    pub fn health_generate(&self, timeout_ms: u32) -> i32 {
        unsafe { (self.fn_health)(self.eng, timeout_ms) }
    }

    /// Prefix-cache outcome of an active request; `None` if the library does not report it
    /// or the request is no longer active.
    pub fn prefix_info(&self, req_id: u64) -> Option<Ds41PrefixInfo> {
        let f = self.fn_prefix_info?;
        let mut info = Ds41PrefixInfo::default();
        let rc = unsafe { f(self.eng, req_id, &mut info) };
        (rc == DS41_OK).then_some(info)
    }

    pub fn prefix_stats(&self) -> Option<Ds41PrefixStats> {
        let f = self.fn_prefix_stats?;
        let mut st = Ds41PrefixStats::default();
        let rc = unsafe { f(self.eng, &mut st) };
        (rc == DS41_OK).then_some(st)
    }

    /// Background work of an idle rank 0 (DS41_NVME_KV / DS41_KV_VMM). Returns the delay until
    /// the next call (`Ok(None)` = never/disabled) or `Err(rc)` on an engine/mesh fault.
    pub fn idle_tick(&self) -> Result<Option<std::time::Duration>, i32> {
        let Some(f) = self.fn_idle_tick else {
            return Ok(None);
        };
        let mut ms = 0u32;
        let rc = unsafe { f(self.eng, &mut ms) };
        if rc != DS41_OK {
            eprintln!("ds41-serve: engine idle tick failed (rc={rc}); background work stopped");
            return Err(rc);
        }
        Ok((ms > 0).then(|| std::time::Duration::from_millis(u64::from(ms))))
    }

    /// Time until the first client stream runs out of committed tokens; applies to the next `step`.
    pub fn set_stream_slack(&self, slack_us: i64) {
        if let Some(f) = self.fn_set_stream_slack {
            unsafe { f(self.eng, slack_us) };
        }
    }

    /// Hands the tokenizer to the engine, which decides whether it drafts from text (DS41_EDIT_COPY).
    /// False if the library is older than this call.
    pub fn set_tokenizer(&self, tokenizer: Arc<BpeTokenizer1214>) -> bool {
        let Some(set) = self.fn_set_tokenizer else { return false };
        let ctx = self.tokenizer.get_or_init(|| Box::new(TokenizerCtx { tokenizer, texts: OnceLock::new() }));
        let hooks = Ds41Tokenizer {
            ctx: std::ptr::from_ref::<TokenizerCtx>(ctx).cast(),
            token_text: tokenizer_token_text,
            encode: tokenizer_encode,
        };
        unsafe { set(self.eng, &hooks) == DS41_OK }
    }

    pub fn supports_grammar_mask(&self) -> bool {
        self.fn_set_request_grammar.is_some()
            && (self.info().capabilities & DS41_CAP_GRAMMAR_MASK) != 0
    }

    /// False if the library is older than `FreeTokens`. JSON schemas work without them.
    pub fn supports_free_tokens(&self) -> bool {
        self.fn_set_request_grammar_v2.is_some() && self.supports_grammar_mask()
    }

    /// Attach per-request constrained grammar callbacks.
    /// Ownership of `hooks` transfers to the engine only when this returns `DS41_OK`; on any
    /// error `hooks` is dropped automatically and releases its context exactly once.
    pub fn set_request_grammar(&self, req_id: u64, hooks: OwnedGrammarHooks, free: Option<FreeTokens>) -> i32 {
        let raw = &hooks.0 as *const Ds41GrammarHooks;
        let rc = match (free, self.fn_set_request_grammar, self.fn_set_request_grammar_v2) {
            (None, Some(f), _) => unsafe { f(self.eng, req_id, raw) },
            (Some(free), _, Some(f)) => unsafe { f(self.eng, req_id, raw, free.first_checked, free.last) },
            _ => DS41_ERR_INVALID_ARG,
        };
        if rc == DS41_OK {
            std::mem::forget(hooks);
        }
        rc
    }

    pub fn metrics(&self) -> Ds41Metrics {
        unsafe {
            if let Some(read) = self.fn_metrics_resident {
                let mut m = Ds41Metrics::default();
                let mut resident = u32::MAX;
                if read(self.eng, &mut m, &mut resident) == DS41_OK {
                    m.kv_resident_tokens = resident;
                    return m;
                }
            }
            // Discard both outputs on error, just as if the optional symbol were missing.
            let mut m = Ds41Metrics::default();
            (self.fn_metrics)(self.eng, &mut m);
            m.kv_resident_tokens = u32::MAX;
            m
        }
    }
}

impl Drop for LoadedEngine {
    fn drop(&mut self) {
        unsafe {
            (self.fn_destroy)(self.eng);
            dlclose(self.lib);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_metrics_fall_back_to_the_base_snapshot() {
        unsafe extern "C" fn extended(_: *const c_void, m: *mut Ds41Metrics, resident: *mut u32) -> i32 {
            (*m).active_slots = 2;
            *resident = 4096;
            DS41_OK
        }
        unsafe extern "C" fn failing(e: *const c_void, m: *mut Ds41Metrics, resident: *mut u32) -> i32 {
            extended(e, m, resident); // Neither partial output is valid on error.
            DS41_ERR_INTERNAL
        }
        let mut eng = LoadedEngine::load(crate::default_lib_path(), 16).expect("load mock lib");
        let params = Ds41ReqParams {
            request_id: 7, seed: 1, temperature: 0.0, top_p: 1.0, top_k: 0,
            max_tokens: 6, reasoning_effort: 0, thinking_mode: 0,
        };
        assert_eq!(eng.submit(&params, &[0, 10, 20, 30]), DS41_OK);
        eng.fn_metrics_resident = Some(extended);
        let m = eng.metrics();
        assert_eq!((m.active_slots, m.kv_resident_tokens), (2, 4096));
        for reader in [Some(failing as FnMetricsResident), None] {
            eng.fn_metrics_resident = reader;
            let m = eng.metrics();
            assert_eq!((m.active_slots, m.kv_resident_tokens), (1, u32::MAX));
        }
    }

    #[test]
    fn encode_leaves_out_half_a_character() {
        let tokenizer = Arc::new(BpeTokenizer1214::builtin_fallback());
        let ctx = TokenizerCtx { tokenizer, texts: OnceLock::new() };
        let ptr = std::ptr::from_ref(&ctx).cast::<c_void>();
        let encode = |text: &[u8], cap: usize| {
            let mut out = vec![0i32; 64];
            let n = unsafe { tokenizer_encode(ptr, text.as_ptr(), text.len(), out.as_mut_ptr(), cap) };
            (n, out)
        };
        let whole = encode(b"ab", 64);
        assert!(whole.0 > 0);
        assert_eq!(encode(b"ab\xC5", 64), whole);
        assert_eq!(encode(b"a\xFFb", 64).0, -1);
        assert_eq!(encode(b"ab", 0).0, -1);
        let mut text = std::ptr::null();
        assert_eq!(unsafe { tokenizer_token_text(ptr, -1, &mut text) }, 0);
        assert_eq!(unsafe { tokenizer_token_text(ptr, i32::MAX, &mut text) }, 0);
    }

    /// A front from before this call never makes it, and a library from before it does not have it. Both start.
    #[test]
    fn the_tokenizer_call_is_optional_on_both_sides() {
        let answer = |front_calls: bool, library_knows: bool| {
            let mut eng = LoadedEngine::load(crate::default_lib_path(), 16).expect("load mock lib");
            assert!(eng.fn_set_tokenizer.is_some());
            if !library_knows {
                eng.fn_set_tokenizer = None;
            }
            if front_calls {
                assert_eq!(eng.set_tokenizer(Arc::new(BpeTokenizer1214::builtin_fallback())), library_knows);
            }
            let params = Ds41ReqParams {
                request_id: 7, seed: 1, temperature: 0.0, top_p: 1.0, top_k: 0,
                max_tokens: 6, reasoning_effort: 0, thinking_mode: 0,
            };
            assert_eq!(eng.submit(&params, &[0, 10, 20, 30]), DS41_OK);
            let mut buf = [Ds41StepToken::default(); 16];
            let mut tokens = Vec::new();
            for _ in 0..12 {
                let n = eng.step(&mut buf).expect("step");
                tokens.extend(buf[..n].iter().map(|t| t.token_id));
            }
            assert_eq!(tokens.len(), 6);
            tokens
        };
        let both_new = answer(true, true);
        assert_eq!(answer(false, true), both_new);
        assert_eq!(answer(true, false), both_new);
    }
}
