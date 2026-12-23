//! Clean-room image decoding and DeepSeek-V4.1-Flash-1214 vision preprocessing.
//!
//! Zero external crates: uses vendored `stb_image.h` (PNG + JPEG only, bounded
//! memory allocator via `img/decode.c`) and pure-Rust base64 + PIL-compatible
//! antialiased bicubic resize (`ImageOps.pad(..., method=BICUBIC)`).

use crate::ffi;
use crate::vision_cache::{FeatureBuf, FeatureCache, Grid, Lookup, SourceId, FEATURE_DIM};
use std::collections::VecDeque;
use std::os::raw::{c_int, c_uchar};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

pub const VISION_PATCH_SIZE: u32 = 14;
pub const VISION_PATCH_DIM: usize = 3 * 14 * 14; // 588
pub const VISION_DOWNSAMPLE_RATIO: u32 = 3;
pub const VISION_MAX_IMAGE_TOKENS: u32 = 1024;
pub const VISION_MAX_VIT_DIM: u32 = VISION_MAX_IMAGE_TOKENS * VISION_DOWNSAMPLE_RATIO; // 3072
pub const VISION_MAX_PATCHES: u64 = 16_384;
pub const VISION_MIN_PIXELS: u32 = 295_936; // 544 * 544

pub const MAX_IMAGES_PER_REQUEST: usize = 32;
pub const MAX_VISION_TOKENS_PER_REQUEST: u32 = 16_384;
pub const MAX_CONCURRENT_IMAGE_DECODES: usize = 2;
pub const MAX_OUTSTANDING_VISION_HOST_BYTES: usize = 256 * 1024 * 1024; // 256 MiB aggregate cap
pub const MAX_BASE64_BYTES: usize = 24 * 1024 * 1024; // 24 MiB base64 (~18 MiB raw)
pub const MAX_RAW_IMAGE_BYTES: usize = 18 * 1024 * 1024;
pub const MAX_IMAGE_DIM: u32 = 16_384;
pub const MAX_IMAGE_PIXELS: u64 = 32_000_000;
const DECODE_MEM_BUDGET: usize = 192 * 1024 * 1024;

extern "C" {
    fn ds41_img_info(
        data: *const c_uchar,
        len: c_int,
        w: *mut c_int,
        h: *mut c_int,
        budget: usize,
    ) -> c_int;

    fn ds41_img_decode_rgb(
        data: *const c_uchar,
        len: c_int,
        dst_rgb: *mut c_uchar,
        expected_w: c_int,
        expected_h: c_int,
        budget: usize,
    ) -> c_int;
}

// ============================================================================
// Watchdog-safe Decode Concurrency Semaphore (max 2 concurrent C decodes)
// and Aggregate Outstanding Host Patch Slab Reservation (<= 256 MiB)
// ============================================================================

struct DecodeSemaphore {
    active: Mutex<usize>,
    cv: Condvar,
}

fn decode_semaphore() -> &'static DecodeSemaphore {
    static SEM: OnceLock<DecodeSemaphore> = OnceLock::new();
    SEM.get_or_init(|| DecodeSemaphore {
        active: Mutex::new(0),
        cv: Condvar::new(),
    })
}

struct DecodePermit;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitResolveError {
    Engine(i32),
    TimedOut,
    Disconnected,
}

impl SubmitResolveError {
    pub fn rc(self) -> i32 {
        match self {
            Self::Engine(rc) => rc,
            Self::TimedOut | Self::Disconnected => ffi::DS41_ERR_CANCELLED,
        }
    }
}

#[derive(Debug)]
enum DecodeWaitError {
    TimedOut,
    Disconnected,
}

impl DecodeSemaphore {
    fn acquire_until(
        &self,
        deadline: Option<std::time::Instant>,
        disconnected: &dyn Fn() -> bool,
    ) -> Result<(), DecodeWaitError> {
        let check_abort = || -> Result<(), DecodeWaitError> {
            if disconnected() {
                return Err(DecodeWaitError::Disconnected);
            }
            if let Some(dl) = deadline {
                if std::time::Instant::now() >= dl {
                    return Err(DecodeWaitError::TimedOut);
                }
            }
            Ok(())
        };
        check_abort()?;
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            // Always recheck disconnect and deadline BEFORE granting a permit, even when
            // capacity became available concurrently while waiting to reacquire the mutex.
            if let Err(err) = check_abort() {
                if *active < MAX_CONCURRENT_IMAGE_DECODES {
                    self.cv.notify_all();
                }
                return Err(err);
            }
            if *active < MAX_CONCURRENT_IMAGE_DECODES {
                *active += 1;
                return Ok(());
            }
            if let Some(dl) = deadline {
                let now = std::time::Instant::now();
                if now >= dl {
                    return Err(DecodeWaitError::TimedOut);
                }
                let slice = dl
                    .saturating_duration_since(now)
                    .min(std::time::Duration::from_millis(50));
                let (guard, timeout_res) = self
                    .cv
                    .wait_timeout(active, slice)
                    .unwrap_or_else(|e| e.into_inner());
                active = guard;
                if timeout_res.timed_out() && std::time::Instant::now() >= dl {
                    if *active < MAX_CONCURRENT_IMAGE_DECODES {
                        self.cv.notify_all();
                    }
                    return Err(DecodeWaitError::TimedOut);
                }
            } else {
                active = self.cv.wait(active).unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    fn release(&self) {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        *active = active.saturating_sub(1);
        // Broadcast so cancelled/expired waiters cannot consume a wakeup and strand eligible waiters.
        self.cv.notify_all();
    }
}

impl DecodePermit {
    fn acquire() -> Self {
        Self::acquire_until(None, &|| false)
            .expect("unbounded DecodePermit::acquire cannot time out or disconnect")
    }

    fn acquire_until(
        deadline: Option<std::time::Instant>,
        disconnected: &dyn Fn() -> bool,
    ) -> Result<Self, DecodeWaitError> {
        decode_semaphore().acquire_until(deadline, disconnected)?;
        Ok(DecodePermit)
    }
}

impl Drop for DecodePermit {
    fn drop(&mut self) {
        decode_semaphore().release();
    }
}

static OUTSTANDING_HOST_PATCH_BYTES: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug)]
pub struct VisionHostGuard<'a> {
    counter: &'a AtomicUsize,
    bytes: usize,
}

pub type VisionHostReservation = VisionHostGuard<'static>;

impl<'a> VisionHostGuard<'a> {
    pub fn try_reserve_in(counter: &'a AtomicUsize, bytes: usize, cap: usize) -> Result<Self, String> {
        if bytes == 0 {
            return Ok(Self { counter, bytes: 0 });
        }
        let mut cur = counter.load(Ordering::Acquire);
        loop {
            let next = cur
                .checked_add(bytes)
                .filter(|&v| v <= cap)
                .ok_or_else(|| {
                    format!(
                        "vision host memory budget exceeded (active={} + need={} > cap={} bytes)",
                        cur, bytes, cap
                    )
                })?;
            match counter.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(Self { counter, bytes }),
                Err(actual) => cur = actual,
            }
        }
    }
}

impl VisionHostReservation {
    pub fn try_reserve(bytes: usize) -> Result<Self, String> {
        Self::try_reserve_in(&OUTSTANDING_HOST_PATCH_BYTES, bytes, MAX_OUTSTANDING_VISION_HOST_BYTES)
    }
}

impl Drop for VisionHostGuard<'_> {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.counter.fetch_sub(self.bytes, Ordering::AcqRel);
            self.bytes = 0;
        }
    }
}

#[allow(dead_code)]
pub fn outstanding_vision_host_bytes() -> usize {
    OUTSTANDING_HOST_PATCH_BYTES.load(Ordering::Acquire)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageGridPlan {
    pub n_vit_h: u32,
    pub n_vit_w: u32,
    pub n_llm_h: u32,
    pub n_llm_w: u32,
    pub best_height: u32,
    pub best_width: u32,
    pub span_tokens: u32,
}

#[derive(Debug)]
pub struct PreparedImage {
    /// Empty when `features` are cached or `raw` is kept for a decode on demand.
    pub patches_f32: Vec<f32>,
    pub n_vit_h: u32,
    pub n_vit_w: u32,
    pub n_llm_h: u32,
    pub n_llm_w: u32,
    pub span_tokens: u32,
    pub span_start: u32,
    /// Identity of the pixels (vision_cache); all-zero = unknown, never matches a cached prefix.
    pub source_id: SourceId,
    /// Cached encoder output: the ViT is skipped.
    pub features: Option<Arc<FeatureBuf>>,
    /// Where the engine copies the encoder output for the cache.
    features_out: Option<FeatureBuf>,
    /// Source bytes of an image seen before whose features are not cached: decoded only if the
    /// engine asks for it (it may lie inside the reused prefix).
    raw: Vec<u8>,
    /// Submit without the patches: the engine must not run the ViT inside the call (`submit_resolving_with`).
    withhold_patches: bool,
    /// `features` come from an encoder job of this request, not from the cache.
    encoded: bool,
    /// DS41_IMAGE_* from the last submit.
    pub result: u32,
    _host_reservation: VisionHostReservation,
}

impl PreparedImage {
    fn grid(&self) -> Grid {
        Grid {
            n_vit_h: self.n_vit_h,
            n_vit_w: self.n_vit_w,
            n_llm_h: self.n_llm_h,
            n_llm_w: self.n_llm_w,
            span_tokens: self.span_tokens,
        }
    }

    fn from_grid(g: Grid, source_id: SourceId, features: Option<Arc<FeatureBuf>>, raw: Vec<u8>) -> Result<Self, String> {
        Ok(Self {
            patches_f32: Vec::new(),
            n_vit_h: g.n_vit_h,
            n_vit_w: g.n_vit_w,
            n_llm_h: g.n_llm_h,
            n_llm_w: g.n_llm_w,
            span_tokens: g.span_tokens,
            span_start: 0,
            source_id,
            features,
            features_out: None,
            raw,
            withhold_patches: false,
            encoded: false,
            result: 0,
            _host_reservation: VisionHostReservation::try_reserve(0)?,
        })
    }

    /// Hands the patches over to an encoder job.
    fn take_encode_input(&mut self) -> Result<EncodeInput, SubmitResolveError> {
        let rows = FeatureBuf::zeroed(self.span_tokens as usize * FEATURE_DIM)
            .ok_or(SubmitResolveError::Engine(ffi::DS41_ERR_OOM_FLOOR))?;
        let none = VisionHostReservation::try_reserve(0).map_err(|_| SubmitResolveError::Engine(ffi::DS41_ERR_OOM_FLOOR))?;
        Ok(EncodeInput {
            patches_f32: std::mem::take(&mut self.patches_f32),
            n_vit_h: self.n_vit_h,
            n_vit_w: self.n_vit_w,
            source_id: self.source_id,
            rows,
            _host_reservation: std::mem::replace(&mut self._host_reservation, none),
        })
    }

    fn has_pixels(&self) -> bool {
        !self.patches_f32.is_empty() || self.features.is_some()
    }

    /// Decode and preprocess a deferred image now.
    fn materialize(&mut self) -> Result<(), String> {
        if !self.patches_f32.is_empty() {
            return Ok(());
        }
        let p = prepare_image_from_bytes(&self.raw)?;
        if p.grid() != self.grid() {
            return Err("image grid changed between decodes".to_string());
        }
        self.patches_f32 = p.patches_f32;
        self._host_reservation = p._host_reservation;
        self.raw = Vec::new();
        Ok(())
    }

    /// Decode and preprocess a deferred image now, honouring an optional deadline and disconnect check.
    fn materialize_until(
        &mut self,
        deadline: Option<std::time::Instant>,
        disconnected: &dyn Fn() -> bool,
    ) -> Result<(), SubmitResolveError> {
        if !self.patches_f32.is_empty() {
            return Ok(());
        }
        if disconnected() {
            return Err(SubmitResolveError::Disconnected);
        }
        if let Some(dl) = deadline {
            if std::time::Instant::now() >= dl {
                return Err(SubmitResolveError::TimedOut);
            }
        }
        let p = prepare_image_from_bytes_until(&self.raw, deadline, disconnected)?;
        if p.grid() != self.grid() {
            eprintln!("ds41-serve: deferred image decode failed: image grid changed between decodes");
            return Err(SubmitResolveError::Engine(ffi::DS41_ERR_INVALID_ARG));
        }
        self.patches_f32 = p.patches_f32;
        self._host_reservation = p._host_reservation;
        self.raw = Vec::new();
        Ok(())
    }

    pub fn ffi_ref(&mut self, verify: bool) -> ffi::Ds41ImageRef {
        ffi::Ds41ImageRef {
            patches_f32: if self.patches_f32.is_empty() || self.withhold_patches {
                std::ptr::null()
            } else {
                self.patches_f32.as_ptr()
            },
            features_bf16: self.features.as_ref().map_or(std::ptr::null(), |f| f.as_ptr()),
            features_out: self.features_out.as_mut().map_or(std::ptr::null_mut(), FeatureBuf::as_mut_ptr),
            source_id: self.source_id,
            n_vit_h: self.n_vit_h,
            n_vit_w: self.n_vit_w,
            n_llm_h: self.n_llm_h,
            n_llm_w: self.n_llm_w,
            span_start: self.span_start,
            span_len: self.span_tokens,
            flags: if verify { ffi::DS41_IMAGE_FLAG_VERIFY } else { 0 },
            result: 0,
        }
    }
}

/// Resolve source bytes to an image: cached features, a deferred decode for an image of an earlier
/// admitted request, or a full decode.
pub fn resolve_image(raw: Vec<u8>, cache: &FeatureCache) -> Result<PreparedImage, String> {
    if !cache.is_active() {
        return prepare_image_from_bytes(&raw);
    }
    let id = cache.source_id(&raw);
    match cache.lookup(&id) {
        Lookup::Hit(grid, f) => {
            debug_assert_eq!(f.bytes(), grid.span_tokens as u64 * FEATURE_DIM as u64 * 2);
            let keep = if cache.verify() { raw } else { Vec::new() };
            let mut img = PreparedImage::from_grid(grid, id, Some(f), keep)?;
            if cache.verify() {
                img.materialize()?;
            }
            Ok(img)
        }
        Lookup::Known(grid) => PreparedImage::from_grid(grid, id, None, raw),
        Lookup::Unknown => {
            let mut img = prepare_image_from_bytes(&raw)?;
            img.source_id = id;
            Ok(img)
        }
    }
}

/// Patches for one encoder job (DS41_VISION_ASYNC=1) and the buffer for its rows.
pub struct EncodeInput {
    patches_f32: Vec<f32>,
    n_vit_h: u32,
    n_vit_w: u32,
    source_id: SourceId,
    rows: FeatureBuf,
    _host_reservation: VisionHostReservation,
}

/// Runs one encoder job and returns its complete rows.
pub type EncodeFn<'a> = dyn FnMut(EncodeInput) -> Result<FeatureBuf, SubmitResolveError> + 'a;

/// An encoder job on its way through the engine driver.
pub struct EncodeRequest {
    pub input: EncodeInput,
    pub deadline: Option<std::time::Instant>,
    /// Set by the waiting thread when it gives up.
    pub cancelled: Arc<AtomicBool>,
    pub reply: SyncSender<Result<FeatureBuf, SubmitResolveError>>,
}

/// Encoder jobs of the engine driver thread, the only caller of the engine. While it is not empty the
/// driver keeps stepping: the engine runs one slice per step.
#[derive(Default)]
pub struct EncodeQueue {
    waiting: VecDeque<EncodeRequest>,
    running: Vec<(u64, EncodeRequest)>,
}

impl EncodeQueue {
    pub fn is_empty(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty()
    }

    pub fn push(&mut self, req: EncodeRequest) {
        self.waiting.push_back(req);
    }

    /// Give up cancelled jobs, answer finished ones and start waiting ones. Call it before every step.
    pub fn service(&mut self, engine: &ffi::LoadedEngine) {
        let now = std::time::Instant::now();
        for (job, mut req) in std::mem::take(&mut self.running) {
            let done = if req.cancelled.load(Ordering::Acquire) {
                Err(SubmitResolveError::Engine(ffi::DS41_ERR_CANCELLED))
            } else if req.deadline.is_some_and(|d| now >= d) {
                Err(SubmitResolveError::TimedOut)
            } else {
                match engine.vision_poll(job, req.input.rows.as_mut_slice()) {
                    Ok(st) if st.state == ffi::DS41_VISION_JOB_DONE => Ok(()),
                    Ok(st) if st.state == ffi::DS41_VISION_JOB_FAILED => {
                        if st.error == ffi::DS41_ERR_ADMISSION {
                            Err(SubmitResolveError::TimedOut)
                        } else {
                            let rc = if st.error == ffi::DS41_OK { ffi::DS41_ERR_INTERNAL } else { st.error };
                            Err(SubmitResolveError::Engine(rc))
                        }
                    }
                    Ok(_) => {
                        self.running.push((job, req));
                        continue;
                    }
                    Err(rc) => Err(SubmitResolveError::Engine(rc)),
                }
            };
            let _ = engine.vision_cancel(job); // the engine frees a job only when its owner lets go
            let _ = req.reply.send(done.map(|()| req.input.rows));
        }
        while let Some(req) = self.waiting.pop_front() {
            if req.cancelled.load(Ordering::Acquire) {
                continue;
            }
            let now = std::time::Instant::now();
            if req.deadline.is_some_and(|d| now >= d) {
                let _ = req.reply.send(Err(SubmitResolveError::TimedOut));
                continue;
            }
            let input = &req.input;
            // The waiting thread gives up at the same deadline; this one also stops a job nobody waits for.
            let deadline_ms = req.deadline.map_or(0, |d| {
                let rem = d.saturating_duration_since(now);
                (rem.as_nanos().saturating_add(999_999) / 1_000_000).clamp(1, u32::MAX as u128) as u32
            });
            let started = engine.vision_begin(
                &input.patches_f32,
                input.source_id,
                input.n_vit_h,
                input.n_vit_w,
                deadline_ms,
            );
            match started {
                Ok(job) => {
                    let mut req = req;
                    req.input.patches_f32 = Vec::new(); // the engine has its own copy
                    self.running.push((job, req));
                }
                // The engine is full: keep the order and try again after the next step.
                Err(ffi::DS41_ERR_ADMISSION) if !self.running.is_empty() => {
                    self.waiting.push_front(req);
                    break;
                }
                Err(rc) => {
                    let _ = req.reply.send(Err(SubmitResolveError::Engine(rc)));
                }
            }
        }
    }

    /// Answer everyone with `rc` without calling the engine (it has failed, or abort_all follows).
    pub fn fail_all(&mut self, rc: i32) {
        for req in self.waiting.drain(..).chain(self.running.drain(..).map(|(_, r)| r)) {
            let _ = req.reply.send(Err(SubmitResolveError::Engine(rc)));
        }
    }

    /// Shutdown: also end the jobs in the engine.
    pub fn shut_down(&mut self, engine: &ffi::LoadedEngine, rc: i32) {
        for (job, _) in &self.running {
            let _ = engine.vision_cancel(*job);
        }
        self.fail_all(rc);
    }
}

/// `submit_resolving_with` without deadline or encoder jobs.
#[cfg(test)]
pub fn submit_resolving<T>(
    cache: &FeatureCache,
    prompt: Vec<i32>,
    images: Vec<PreparedImage>,
    submit: impl FnMut(Vec<i32>, Vec<PreparedImage>) -> (i32, T, Vec<i32>, Vec<PreparedImage>),
) -> Result<T, i32> {
    submit_resolving_until(cache, prompt, images, None, &|| false, submit).map_err(SubmitResolveError::rc)
}

#[cfg(test)]
pub fn submit_resolving_until<T>(
    cache: &FeatureCache,
    prompt: Vec<i32>,
    images: Vec<PreparedImage>,
    deadline: Option<std::time::Instant>,
    disconnected: &dyn Fn() -> bool,
    submit: impl FnMut(Vec<i32>, Vec<PreparedImage>) -> (i32, T, Vec<i32>, Vec<PreparedImage>),
) -> Result<T, SubmitResolveError> {
    submit_resolving_with(cache, prompt, images, deadline, disconnected, None, submit)
}

/// Submit a prompt with images. `submit` runs one attempt and returns (rc, payload, prompt,
/// images). If the engine needs pixels of a deferred image (DS41_ERR_IMAGE_DATA: it is not
/// inside the reused prefix), decode it here, on the HTTP thread, and submit again.
///
/// With `encode` (DS41_VISION_ASYNC=1) no submit carries patches to encode: the images the engine asks
/// for go through `encode` first, one after the other, and are submitted as features.
pub fn submit_resolving_with<T>(
    cache: &FeatureCache,
    mut prompt: Vec<i32>,
    mut images: Vec<PreparedImage>,
    deadline: Option<std::time::Instant>,
    disconnected: &dyn Fn() -> bool,
    mut encode: Option<&mut EncodeFn>,
    mut submit: impl FnMut(Vec<i32>, Vec<PreparedImage>) -> (i32, T, Vec<i32>, Vec<PreparedImage>),
) -> Result<T, SubmitResolveError> {
    for attempt in 0..3 {
        for img in &mut images {
            img.withhold_patches = encode.is_some() && img.features.is_none();
            if img.withhold_patches {
                continue;
            }
            if !img.patches_f32.is_empty() && img.features.is_none() && img.features_out.is_none() {
                img.features_out = cache.output_buffer(img.span_tokens);
            }
        }
        let (rc, out, p, imgs) = submit(prompt, images);
        prompt = p;
        images = imgs;
        if rc == ffi::DS41_OK {
            for img in images {
                let grid = img.grid();
                let c = &cache.counters;
                let (counter, features) = match img.result {
                    ffi::DS41_IMAGE_SKIPPED => (&c.skipped, None),
                    ffi::DS41_IMAGE_CACHED if img.encoded => (&c.encoded, None),
                    ffi::DS41_IMAGE_CACHED => (&c.cached, None),
                    ffi::DS41_IMAGE_ENCODED => (&c.encoded, img.features_out),
                    _ => continue,
                };
                counter.fetch_add(1, Ordering::Relaxed);
                cache.admit(img.source_id, grid, features);
            }
            return Ok(out);
        }
        if rc != ffi::DS41_ERR_IMAGE_DATA {
            return Err(SubmitResolveError::Engine(rc));
        }
        // First ask: decode what is needed. A second ask means the reusable prefix shrank in
        // between (the donor was evicted): decode everything.
        for img in images.iter_mut().filter(|i| {
            (!i.has_pixels() || i.withhold_patches) && (attempt > 0 || i.result == ffi::DS41_IMAGE_NEEDED)
        }) {
            if disconnected() {
                return Err(SubmitResolveError::Disconnected);
            }
            if let Some(dl) = deadline {
                if std::time::Instant::now() >= dl {
                    return Err(SubmitResolveError::TimedOut);
                }
            }
            if img.patches_f32.is_empty() {
                cache.counters.late_decodes.fetch_add(1, Ordering::Relaxed);
                img.materialize_until(deadline, disconnected)?;
            }
            if let Some(encode) = encode.as_deref_mut() {
                let rows = Arc::new(encode(img.take_encode_input()?)?);
                // Complete rows only: a failed or cancelled job never gets here.
                cache.admit_shared(img.source_id, img.grid(), Some(Arc::clone(&rows)));
                img.features = Some(rows);
                img.encoded = true;
            }
        }
    }
    Err(SubmitResolveError::Engine(ffi::DS41_ERR_INTERNAL))
}

#[inline]
pub const fn num_image_tokens(n_llm_h: u32, n_llm_w: u32) -> u32 {
    n_llm_h * (n_llm_w + 1) + 2
}

#[inline]
const fn ceil_div_u32(a: u32, b: u32) -> u32 {
    (a + b - 1) / b
}

/// Exact port of DeepSeek-V4.1-Flash-1214 `plan_image_grid` + `safe_resize`.
pub fn plan_image_grid_1214(orig_width: u32, orig_height: u32) -> Result<ImageGridPlan, String> {
    if orig_width == 0 || orig_height == 0 {
        return Err("image dimensions must be positive".to_string());
    }
    let p = VISION_PATCH_SIZE;
    let r_down = VISION_DOWNSAMPLE_RATIO;
    let max_n = VISION_MAX_IMAGE_TOKENS;

    let mut w = orig_width as u64;
    let mut h = orig_height as u64;
    let area = w.saturating_mul(h);
    if area > 0 && area < VISION_MIN_PIXELS as u64 {
        let ratio = (VISION_MIN_PIXELS as f64 / area as f64).sqrt();
        w = ((w as f64) * ratio) as u64;
        h = ((h as f64) * ratio) as u64;
        if w == 0 { w = 1; }
        if h == 0 { h = 1; }
    }

    let mut best_w = ceil_div_u32(w as u32, p) * p;
    let mut best_h = ceil_div_u32(h as u32, p) * p;
    let mut n_llm_h = ceil_div_u32(best_h / p, r_down);
    let mut n_llm_w = ceil_div_u32(best_w / p, r_down);

    if num_image_tokens(n_llm_h, n_llm_w) > max_n {
        let ratio = (h as f64) / (w as f64);
        let max_w_float = (((max_n - 2) as f64) / ratio + 0.25).sqrt() - 0.5;
        let max_h_float = max_w_float * ratio;
        let cell = p * r_down;
        if max_w_float < 1.0 {
            best_h = ((max_n - 2) / 2) * cell;
            best_w = cell;
        } else if max_h_float < 1.0 {
            best_h = cell;
            best_w = (max_n - 3) * cell;
        } else {
            let bw_scale = (max_w_float.floor() * cell as f64) / (w as f64);
            let bh_scale = (max_h_float.floor() * cell as f64) / (h as f64);
            let beta = bw_scale.min(bh_scale);
            let vh = (((h as f64) * beta / (p as f64)).floor() as u32).max(1);
            let vw = (((w as f64) * beta / (p as f64)).floor() as u32).max(1);
            best_h = vh * p;
            best_w = vw * p;
        }
        n_llm_h = ceil_div_u32(best_h / p, r_down);
        n_llm_w = ceil_div_u32(best_w / p, r_down);
        if num_image_tokens(n_llm_h, n_llm_w) > max_n {
            return Err("computed image token grid exceeds max_image_tokens".to_string());
        }
    }

    let n_vit_h = best_h / p;
    let n_vit_w = best_w / p;
    let total_patches = (n_vit_h as u64).saturating_mul(n_vit_w as u64);
    if n_vit_h == 0
        || n_vit_w == 0
        || n_vit_h > VISION_MAX_VIT_DIM
        || n_vit_w > VISION_MAX_VIT_DIM
        || total_patches > VISION_MAX_PATCHES
    {
        return Err("computed ViT patch grid out of supported bounds".to_string());
    }
    Ok(ImageGridPlan {
        n_vit_h,
        n_vit_w,
        n_llm_h,
        n_llm_w,
        best_height: best_h,
        best_width: best_w,
        span_tokens: num_image_tokens(n_llm_h, n_llm_w),
    })
}

/// Strict RFC 4648 base64 decoder (ignores ASCII whitespace, rejects invalid chars/padding/oversize).
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    if input.len() > MAX_BASE64_BYTES {
        return Err(format!("image base64 payload exceeds limit ({MAX_BASE64_BYTES} bytes)"));
    }
    let mut clean: Vec<u8> = Vec::with_capacity(input.len());
    for &b in input.as_bytes() {
        if !b.is_ascii_whitespace() {
            clean.push(b);
        }
    }
    if clean.is_empty() {
        return Err("empty base64 image data".to_string());
    }
    if clean.len() % 4 != 0 {
        return Err("invalid base64 length (must be multiple of 4)".to_string());
    }
    let est_out = (clean.len() / 4) * 3;
    if est_out > MAX_RAW_IMAGE_BYTES + 3 {
        return Err(format!("decoded image exceeds limit ({MAX_RAW_IMAGE_BYTES} bytes)"));
    }

    #[inline]
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    let mut out = Vec::with_capacity(est_out);
    let chunks = clean.chunks_exact(4);
    let total_chunks = chunks.len();
    for (ci, ch) in chunks.enumerate() {
        let is_last = ci + 1 == total_chunks;
        let a = val(ch[0]).ok_or_else(|| "invalid base64 character".to_string())?;
        let b = val(ch[1]).ok_or_else(|| "invalid base64 character".to_string())?;
        if ch[2] == b'=' {
            if !is_last || ch[3] != b'=' {
                return Err("invalid base64 padding".to_string());
            }
            out.push((a << 2) | (b >> 4));
        } else if ch[3] == b'=' {
            if !is_last {
                return Err("invalid base64 padding".to_string());
            }
            let c = val(ch[2]).ok_or_else(|| "invalid base64 character".to_string())?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        } else {
            let c = val(ch[2]).ok_or_else(|| "invalid base64 character".to_string())?;
            let d = val(ch[3]).ok_or_else(|| "invalid base64 character".to_string())?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            out.push((c << 6) | d);
        }
    }
    if out.len() > MAX_RAW_IMAGE_BYTES {
        return Err(format!("decoded image exceeds limit ({MAX_RAW_IMAGE_BYTES} bytes)"));
    }
    Ok(out)
}

/// Validate supported image media types (`image/png`, `image/jpeg`, `image/jpg`).
pub fn is_supported_media_type(mt: &str) -> bool {
    let norm = mt.trim().to_ascii_lowercase();
    matches!(norm.as_str(), "image/png" | "image/jpeg" | "image/jpg")
}

/// Parse an OpenAI `image_url` string. Strictly allows only `data:image/(png|jpeg|jpg);base64,...`.
pub fn parse_data_image_url(url: &str) -> Result<Vec<u8>, String> {
    let trimmed = url.trim();
    if !trimmed.starts_with("data:") {
        return Err(
            "only inline data:image/(png|jpeg);base64,... URLs are supported (remote/file URLs are disabled)"
                .to_string(),
        );
    }
    let rest = &trimmed["data:".len()..];
    let (header, payload) = rest
        .split_once(',')
        .ok_or_else(|| "malformed data: URL (missing comma separator)".to_string())?;
    let mut parts = header.split(';');
    let media_type = parts.next().unwrap_or("");
    if !is_supported_media_type(media_type) {
        return Err(format!(
            "unsupported image media type '{media_type}' (expected image/png or image/jpeg)"
        ));
    }
    let has_base64 = parts.any(|p| p.trim().eq_ignore_ascii_case("base64"));
    if !has_base64 {
        return Err("data: image URL must specify ;base64 encoding".to_string());
    }
    decode_base64(payload)
}

/// Check PNG or JPEG magic bytes before invoking C decoder.
fn has_valid_png_or_jpeg_magic(raw: &[u8]) -> bool {
    let is_png = raw.len() >= 8 && raw[..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let is_jpeg = raw.len() >= 3 && raw[0] == 0xFF && raw[1] == 0xD8 && raw[2] == 0xFF;
    is_png || is_jpeg
}

/// Decode raw PNG/JPEG bytes to RGB24 `(width, height, rgb_bytes)`.
/// Production callers (`prepare_image_from_bytes`) hold a `DecodePermit` across decode + resize.
pub fn decode_png_or_jpeg_rgb(raw: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    if raw.is_empty() {
        return Err("empty image data".to_string());
    }
    if raw.len() > MAX_RAW_IMAGE_BYTES || raw.len() > i32::MAX as usize {
        return Err("image payload too large".to_string());
    }
    if !has_valid_png_or_jpeg_magic(raw) {
        return Err("image bytes are neither valid PNG nor valid JPEG".to_string());
    }
    let mut w: c_int = 0;
    let mut h: c_int = 0;
    let info_ok = unsafe {
        ds41_img_info(raw.as_ptr(), raw.len() as c_int, &mut w, &mut h, 2 * 1024 * 1024)
    };
    if info_ok == 0 || w <= 0 || h <= 0 {
        return Err("failed to parse PNG/JPEG header".to_string());
    }
    let wu = w as u32;
    let hu = h as u32;
    if wu > MAX_IMAGE_DIM || hu > MAX_IMAGE_DIM {
        return Err(format!("image dimension {wu}x{hu} exceeds max {MAX_IMAGE_DIM}"));
    }
    let pixels = (wu as u64).saturating_mul(hu as u64);
    if pixels == 0 || pixels > MAX_IMAGE_PIXELS {
        return Err(format!("image pixel count {pixels} exceeds max {MAX_IMAGE_PIXELS}"));
    }
    let rgb_len = (pixels as usize)
        .checked_mul(3)
        .ok_or_else(|| "image RGB buffer size overflow".to_string())?;
    let mut rgb = vec![0u8; rgb_len];
    let dec_ok = unsafe {
        ds41_img_decode_rgb(
            raw.as_ptr(),
            raw.len() as c_int,
            rgb.as_mut_ptr(),
            w,
            h,
            DECODE_MEM_BUDGET,
        )
    };
    if dec_ok == 0 {
        return Err("failed to decode PNG/JPEG pixel data (corrupted or exceeded memory budget)".to_string());
    }
    Ok((wu, hu, rgb))
}

/// Python `round()` semantics (IEEE 754 round-half-to-even), matching `PIL.ImageOps.pad` & `contain`.
#[inline]
fn py_round_even_u32(v: f64) -> u32 {
    if !v.is_finite() || v <= 0.0 {
        return 0;
    }
    let rounded = v.round_ties_even();
    if rounded >= u32::MAX as f64 {
        u32::MAX
    } else {
        rounded as u32
    }
}

/// Keys cubic kernel (`a = -0.5`, support `2.0`), matching Pillow's `bicubic_filter` in `Resample.c`.
#[inline]
fn pil_bicubic_filter(mut x: f64) -> f64 {
    const A: f64 = -0.5;
    if x < 0.0 {
        x = -x;
    }
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

struct ResampleCoeffs1D {
    ksize: usize,
    bounds: Vec<(usize, usize)>, // (xmin, count) per output coordinate
    kk: Vec<f64>,                // flattened normalized weights [dst_len * ksize]
}

/// Exact port of Pillow `precompute_coeffs` (`Resample.c`) for `Image.Resampling.BICUBIC`.
fn pil_precompute_bicubic_coeffs(src_len: u32, dst_len: u32) -> ResampleCoeffs1D {
    let scale = (src_len as f64) / (dst_len as f64);
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let ss = 1.0 / filterscale;

    let mut bounds = Vec::with_capacity(dst_len as usize);
    let mut kk = vec![0.0f64; (dst_len as usize) * ksize];

    for xx in 0..(dst_len as usize) {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((center + support + 0.5).floor() as isize).min(src_len as isize) as usize;
        let count = xmax.saturating_sub(xmin);
        let row = &mut kk[xx * ksize..xx * ksize + ksize];
        let mut ww = 0.0f64;
        for x in 0..count {
            let w = pil_bicubic_filter(((x + xmin) as f64 - center + 0.5) * ss);
            row[x] = w;
            ww += w;
        }
        if ww != 0.0 {
            let inv = 1.0 / ww;
            for w in &mut row[..count] {
                *w *= inv;
            }
        }
        bounds.push((xmin, count));
    }

    ResampleCoeffs1D { ksize, bounds, kk }
}

/// Pillow-compatible separable antialiased bicubic resize (`u8 -> u8` horizontal, then vertical).
/// Uses `f64` weights and rounding (`clamp(0.0, 255.0).round() as u8`), matching Pillow's 2-pass
/// `ImagingResampleHorizontal` + `ImagingResampleVertical` within `<= 1` LSB (`91.69 dB` PSNR).
fn pil_resize_bicubic_rgb(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    // Pass 1: horizontal resample [sh, sw, 3] -> [sh, dw, 3] (or skip if sw == dw)
    let horiz: Vec<u8> = if sw == dw {
        src.to_vec()
    } else {
        let cx = pil_precompute_bicubic_coeffs(src_w, dst_w);
        let mut tmp = vec![0u8; sh * dw * 3];
        for y in 0..sh {
            let src_row = &src[y * sw * 3..(y + 1) * sw * 3];
            let dst_row = &mut tmp[y * dw * 3..(y + 1) * dw * 3];
            for xx in 0..dw {
                let (xmin, count) = cx.bounds[xx];
                let k = &cx.kk[xx * cx.ksize..xx * cx.ksize + count];
                let mut s0 = 0.0f64;
                let mut s1 = 0.0f64;
                let mut s2 = 0.0f64;
                for x in 0..count {
                    let w = k[x];
                    let idx = (xmin + x) * 3;
                    s0 += w * (src_row[idx] as f64);
                    s1 += w * (src_row[idx + 1] as f64);
                    s2 += w * (src_row[idx + 2] as f64);
                }
                let o = xx * 3;
                dst_row[o] = s0.clamp(0.0, 255.0).round() as u8;
                dst_row[o + 1] = s1.clamp(0.0, 255.0).round() as u8;
                dst_row[o + 2] = s2.clamp(0.0, 255.0).round() as u8;
            }
        }
        tmp
    };

    if sh == dh {
        return horiz;
    }

    // Pass 2: vertical resample [sh, dw, 3] -> [dh, dw, 3]
    let cy = pil_precompute_bicubic_coeffs(src_h, dst_h);
    let mut out = vec![0u8; dh * dw * 3];
    let row_stride = dw * 3;
    for yy in 0..dh {
        let (ymin, count) = cy.bounds[yy];
        let k = &cy.kk[yy * cy.ksize..yy * cy.ksize + count];
        let dst_row = &mut out[yy * row_stride..(yy + 1) * row_stride];
        for xx in 0..dw {
            let c_off = xx * 3;
            let mut s0 = 0.0f64;
            let mut s1 = 0.0f64;
            let mut s2 = 0.0f64;
            for y in 0..count {
                let w = k[y];
                let idx = (ymin + y) * row_stride + c_off;
                s0 += w * (horiz[idx] as f64);
                s1 += w * (horiz[idx + 1] as f64);
                s2 += w * (horiz[idx + 2] as f64);
            }
            dst_row[c_off] = s0.clamp(0.0, 255.0).round() as u8;
            dst_row[c_off + 1] = s1.clamp(0.0, 255.0).round() as u8;
            dst_row[c_off + 2] = s2.clamp(0.0, 255.0).round() as u8;
        }
    }
    out
}

/// Exact aspect-preserving PIL antialiased bicubic resize + centered RGB(127, 127, 127) pad
/// to `(dst_w, dst_h)`, matching `PIL.ImageOps.pad(image, (dst_w, dst_h), color=(127, 127, 127))`.
pub fn resize_and_pad_rgb(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    // Match `PIL.ImageOps.contain(image, (dst_w, dst_h))` exact dimension rounding
    let im_ratio = (src_w as f64) / (src_h as f64);
    let dest_ratio = (dst_w as f64) / (dst_h as f64);
    let (new_w, new_h) = if im_ratio != dest_ratio {
        if im_ratio > dest_ratio {
            let nh = py_round_even_u32((src_h as f64) / (src_w as f64) * (dst_w as f64)).clamp(1, dst_h);
            (dst_w, nh)
        } else {
            let nw = py_round_even_u32((src_w as f64) / (src_h as f64) * (dst_h as f64)).clamp(1, dst_w);
            (nw, dst_h)
        }
    } else {
        (dst_w, dst_h)
    };

    let resized = pil_resize_bicubic_rgb(src, src_w, src_h, new_w, new_h);
    if new_w == dst_w && new_h == dst_h {
        return resized;
    }

    let mut canvas = vec![127u8; (dst_w as usize) * (dst_h as usize) * 3];
    // Match `PIL.ImageOps.pad` centering=(0.5, 0.5): `round((dst - new) * 0.5)` (round-half-to-even!)
    let off_x = if new_w != dst_w {
        py_round_even_u32(((dst_w - new_w) as f64) * 0.5) as usize
    } else {
        0
    };
    let off_y = if new_h != dst_h {
        py_round_even_u32(((dst_h - new_h) as f64) * 0.5) as usize
    } else {
        0
    };

    let nw = new_w as usize;
    let dw = dst_w as usize;
    for y in 0..(new_h as usize) {
        let src_row = &resized[y * nw * 3..(y + 1) * nw * 3];
        let dst_off = ((off_y + y) * dw + off_x) * 3;
        canvas[dst_off..dst_off + nw * 3].copy_from_slice(src_row);
    }
    canvas
}

/// Convert RGB24 `[best_h, best_w, 3]` into normalized `[-1, 1]` patches `[n_vit_h * n_vit_w, 3, 14, 14]`.
fn pack_patches_f32(rgb: &[u8], best_w: u32, best_h: u32, n_vit_h: u32, n_vit_w: u32) -> Vec<f32> {
    let p = VISION_PATCH_SIZE as usize;
    let total_patches = (n_vit_h as usize) * (n_vit_w as usize);
    let mut out = vec![0.0f32; total_patches * VISION_PATCH_DIM];
    let bw = best_w as usize;
    let _ = best_h;
    for pr in 0..(n_vit_h as usize) {
        for pc in 0..(n_vit_w as usize) {
            let patch_base = (pr * (n_vit_w as usize) + pc) * VISION_PATCH_DIM;
            for ch in 0..3usize {
                let ch_base = patch_base + ch * p * p;
                for py in 0..p {
                    let y = pr * p + py;
                    for px in 0..p {
                        let x = pc * p + px;
                        let pix = rgb[(y * bw + x) * 3 + ch] as f32;
                        out[ch_base + py * p + px] = (pix / 255.0 - 0.5) / 0.5;
                    }
                }
            }
        }
    }
    out
}

/// Full end-to-end preprocessing from raw PNG/JPEG bytes to `PreparedImage`.
pub fn prepare_image_from_bytes(raw: &[u8]) -> Result<PreparedImage, String> {
    let decode_permit = DecodePermit::acquire();
    prepare_image_from_bytes_with_permit(raw, decode_permit)
}

fn check_resolve_budget(
    deadline: Option<std::time::Instant>,
    disconnected: &dyn Fn() -> bool,
) -> Result<(), SubmitResolveError> {
    if disconnected() {
        return Err(SubmitResolveError::Disconnected);
    }
    if let Some(dl) = deadline {
        if std::time::Instant::now() >= dl {
            return Err(SubmitResolveError::TimedOut);
        }
    }
    Ok(())
}

fn prepare_image_from_bytes_until(
    raw: &[u8],
    deadline: Option<std::time::Instant>,
    disconnected: &dyn Fn() -> bool,
) -> Result<PreparedImage, SubmitResolveError> {
    check_resolve_budget(deadline, disconnected)?;
    let decode_permit = DecodePermit::acquire_until(deadline, disconnected).map_err(|e| match e {
        DecodeWaitError::TimedOut => SubmitResolveError::TimedOut,
        DecodeWaitError::Disconnected => SubmitResolveError::Disconnected,
    })?;
    let map_err = |e: String| {
        eprintln!("ds41-serve: deferred image decode failed: {e}");
        SubmitResolveError::Engine(if e.contains("memory budget") {
            ffi::DS41_ERR_OOM_FLOOR
        } else {
            ffi::DS41_ERR_INVALID_ARG
        })
    };
    let (w, h, rgb) = decode_png_or_jpeg_rgb(raw).map_err(map_err)?;
    check_resolve_budget(deadline, disconnected)?;
    let plan = plan_image_grid_1214(w, h).map_err(map_err)?;
    let patch_bytes = (plan.n_vit_h as usize)
        .checked_mul(plan.n_vit_w as usize)
        .and_then(|p| p.checked_mul(VISION_PATCH_DIM))
        .and_then(|e| e.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| map_err("patch buffer size overflow".to_string()))?;
    let host_reservation = VisionHostReservation::try_reserve(patch_bytes).map_err(map_err)?;
    let padded = resize_and_pad_rgb(&rgb, w, h, plan.best_width, plan.best_height);
    drop(rgb);
    drop(decode_permit);
    check_resolve_budget(deadline, disconnected)?;
    let patches_f32 = pack_patches_f32(&padded, plan.best_width, plan.best_height, plan.n_vit_h, plan.n_vit_w);
    Ok(PreparedImage {
        patches_f32,
        n_vit_h: plan.n_vit_h,
        n_vit_w: plan.n_vit_w,
        n_llm_h: plan.n_llm_h,
        n_llm_w: plan.n_llm_w,
        span_tokens: plan.span_tokens,
        span_start: 0,
        source_id: [0u8; 32],
        features: None,
        features_out: None,
        raw: Vec::new(),
        withhold_patches: false,
        encoded: false,
        result: 0,
        _host_reservation: host_reservation,
    })
}

fn prepare_image_from_bytes_with_permit(raw: &[u8], decode_permit: DecodePermit) -> Result<PreparedImage, String> {
    let (w, h, rgb) = decode_png_or_jpeg_rgb(raw)?;
    let plan = plan_image_grid_1214(w, h)?;
    let patch_bytes = (plan.n_vit_h as usize)
        .checked_mul(plan.n_vit_w as usize)
        .and_then(|p| p.checked_mul(VISION_PATCH_DIM))
        .and_then(|e| e.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| "patch buffer size overflow".to_string())?;
    let host_reservation = VisionHostReservation::try_reserve(patch_bytes)?;
    let padded = resize_and_pad_rgb(&rgb, w, h, plan.best_width, plan.best_height);
    drop(rgb);
    drop(decode_permit);
    let patches_f32 = pack_patches_f32(&padded, plan.best_width, plan.best_height, plan.n_vit_h, plan.n_vit_w);
    Ok(PreparedImage {
        patches_f32,
        n_vit_h: plan.n_vit_h,
        n_vit_w: plan.n_vit_w,
        n_llm_h: plan.n_llm_h,
        n_llm_w: plan.n_llm_w,
        span_tokens: plan.span_tokens,
        span_start: 0,
        source_id: [0u8; 32],
        features: None,
        features_out: None,
        raw: Vec::new(),
        withhold_patches: false,
        encoded: false,
        result: 0,
        _host_reservation: host_reservation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    #[test]
    fn decode_semaphore_acquire_until_honours_deadline_and_disconnect() {
        let sem = DecodeSemaphore {
            active: Mutex::new(MAX_CONCURRENT_IMAGE_DECODES),
            cv: Condvar::new(),
        };
        let t0 = Instant::now();
        let err = sem
            .acquire_until(Some(t0 + Duration::from_millis(25)), &|| false)
            .unwrap_err();
        assert!(matches!(err, DecodeWaitError::TimedOut));
        assert!(t0.elapsed() < Duration::from_millis(500));

        let err2 = sem
            .acquire_until(Some(Instant::now() + Duration::from_secs(5)), &|| true)
            .unwrap_err();
        assert!(matches!(err2, DecodeWaitError::Disconnected));

        sem.release();
        assert!(sem
            .acquire_until(Some(Instant::now() + Duration::from_secs(1)), &|| false)
            .is_ok());
        sem.release();

        // Capacity available concurrently with expired deadline or disconnect must STILL fail
        // and leave the active permit count completely unchanged!
        let before = *sem.active.lock().unwrap();
        let err_exp = sem
            .acquire_until(Some(Instant::now() - Duration::from_millis(1)), &|| false)
            .unwrap_err();
        assert!(matches!(err_exp, DecodeWaitError::TimedOut));
        assert_eq!(*sem.active.lock().unwrap(), before);

        let err_disc = sem
            .acquire_until(Some(Instant::now() + Duration::from_secs(5)), &|| true)
            .unwrap_err();
        assert!(matches!(err_disc, DecodeWaitError::Disconnected));
        assert_eq!(*sem.active.lock().unwrap(), before);

        // Saturated waiter woken by concurrent release AFTER deadline expires must NOT acquire permit.
        let sem2 = std::sync::Arc::new(DecodeSemaphore {
            active: Mutex::new(MAX_CONCURRENT_IMAGE_DECODES),
            cv: Condvar::new(),
        });
        let sem2_bg = std::sync::Arc::clone(&sem2);
        let dl = Instant::now() + Duration::from_millis(20);
        let holder = std::thread::spawn(move || {
            let mut g = sem2_bg.active.lock().unwrap();
            std::thread::sleep(Duration::from_millis(35));
            *g -= 1;
            sem2_bg.cv.notify_one();
        });
        // Hold nothing; let waiter block until bg releases past deadline.
        let err_race = sem2.acquire_until(Some(dl), &|| false).unwrap_err();
        holder.join().unwrap();
        assert!(matches!(err_race, DecodeWaitError::TimedOut));
        assert_eq!(*sem2.active.lock().unwrap(), MAX_CONCURRENT_IMAGE_DECODES - 1);

        // Two disconnecting waiters + one unbounded eligible waiter sharing a saturated semaphore:
        // releasing both occupied permits MUST wake the unbounded waiter without stranding it!
        let sem3 = std::sync::Arc::new(DecodeSemaphore {
            active: Mutex::new(MAX_CONCURRENT_IMAGE_DECODES),
            cv: Condvar::new(),
        });
        let disc_flag = std::sync::Arc::new(AtomicBool::new(false));
        let (elig_tx, elig_rx) = std::sync::mpsc::channel();
        let mut cancel_handles = Vec::new();
        for _ in 0..2 {
            let s = std::sync::Arc::clone(&sem3);
            let d = std::sync::Arc::clone(&disc_flag);
            cancel_handles.push(std::thread::spawn(move || {
                s.acquire_until(
                    Some(Instant::now() + Duration::from_secs(5)),
                    &|| d.load(Ordering::Acquire),
                )
            }));
        }
        let s_elig = std::sync::Arc::clone(&sem3);
        let elig_handle = std::thread::spawn(move || {
            let r = s_elig.acquire_until(None, &|| false);
            let _ = elig_tx.send(r.is_ok());
            if r.is_ok() {
                s_elig.release();
            }
        });
        std::thread::sleep(Duration::from_millis(30));
        disc_flag.store(true, Ordering::Release);
        sem3.release();
        sem3.release();
        for h in cancel_handles {
            assert!(matches!(h.join().unwrap(), Err(DecodeWaitError::Disconnected)));
        }
        let got_elig = elig_rx.recv_timeout(Duration::from_secs(2)).expect("eligible waiter must not strand");
        assert!(got_elig);
        elig_handle.join().unwrap();
        assert_eq!(*sem3.active.lock().unwrap(), 0);
    }

    #[test]
    fn submit_resolving_until_aborts_before_deferred_decode_on_timeout_or_disconnect() {
        let cache = FeatureCache::new(0, 0, false, Box::new(|| None));
        let mk_deferred = || PreparedImage {
            patches_f32: Vec::new(),
            n_vit_h: 2,
            n_vit_w: 2,
            n_llm_h: 1,
            n_llm_w: 1,
            span_tokens: 4,
            span_start: 0,
            source_id: [1u8; 32],
            features: None,
            features_out: None,
            raw: vec![0u8; 16], // intentionally invalid image bytes: must NOT be decoded once expired/disconnected!
            withhold_patches: false,
            encoded: false,
            result: ffi::DS41_IMAGE_NEEDED,
            _host_reservation: VisionHostReservation::try_reserve(0).unwrap(),
        };

        // Expired deadline must return TimedOut before attempting deferred decode
        let res_to: Result<(), SubmitResolveError> = submit_resolving_until(
            &cache,
            vec![1, 2],
            vec![mk_deferred()],
            Some(Instant::now() - Duration::from_millis(1)),
            &|| false,
            |p, imgs| (ffi::DS41_ERR_IMAGE_DATA, (), p, imgs),
        );
        assert_eq!(res_to, Err(SubmitResolveError::TimedOut));

        // Client disconnect flipping during attempt 0 must return Disconnected before deferred decode
        let disc = AtomicBool::new(false);
        let res_disc: Result<(), SubmitResolveError> = submit_resolving_until(
            &cache,
            vec![1, 2],
            vec![mk_deferred()],
            Some(Instant::now() + Duration::from_secs(5)),
            &|| disc.load(Ordering::Acquire),
            |p, imgs| {
                disc.store(true, Ordering::Release);
                (ffi::DS41_ERR_IMAGE_DATA, (), p, imgs)
            },
        );
        assert_eq!(res_disc, Err(SubmitResolveError::Disconnected));
    }

    fn png_crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
            }
        }
        !crc
    }

    fn push_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        let crc_start = out.len();
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        let crc = png_crc32(&out[crc_start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    fn zlib_adler32(data: &[u8]) -> u32 {
        let (mut s1, mut s2) = (1u32, 0u32);
        for &b in data {
            s1 = (s1 + b as u32) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        (s2 << 16) | s1
    }

    #[test]
    fn rattle_stb_jpeg_256_huff_png_palette_and_fixed_blocks() {
        // #31: Crafted JPEG with 256-symbol Huffman table (255 8-bit codes + 1 9-bit code)
        // previously triggered fast-table sentinel 255 collision and aborted the server!
        let mut jpg = Vec::new();
        jpg.extend_from_slice(&[0xFF, 0xD8]); // SOI
        // DQT (table 0, all 1s)
        jpg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        jpg.extend_from_slice(&[1u8; 64]);
        // SOF0: 8x8 grayscale (1 component)
        jpg.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
        ]);
        // DHT DC table 0: 1 code of length 1 -> symbol 0
        jpg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00]);
        let mut dc_counts = [0u8; 16];
        dc_counts[0] = 1;
        jpg.extend_from_slice(&dc_counts);
        jpg.push(0x00);
        // DHT AC table 0: 255 codes of length 8 + 1 code of length 9 = 256 codes (all <= 9 bits!)
        let ac_len: u16 = 2 + 1 + 16 + 256;
        jpg.extend_from_slice(&[0xFF, 0xC4]);
        jpg.extend_from_slice(&ac_len.to_be_bytes());
        jpg.push(0x10); // AC class 1, table 0
        let mut ac_counts = [0u8; 16];
        ac_counts[7] = 255; // 8-bit codes: 0x00..0xFE
        ac_counts[8] = 1;   // 9-bit code: 0b111111110 (index 255 -> collides with fast sentinel 255!)
        jpg.extend_from_slice(&ac_counts);
        for v in 0u8..=255u8 {
            jpg.push(v);
        }
        // SOS: 1 component, DC=0, AC=0
        jpg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);
        // Entropy bytes: DC=0 (bit '0') then AC symbol 255 (bits '111111110' with FF00 byte stuffing)
        jpg.extend_from_slice(&[0x7F, 0x80, 0x00, 0x00]);
        jpg.extend_from_slice(&[0xFF, 0xD9]); // EOI
        assert!(
            decode_png_or_jpeg_rgb(&jpg).is_err(),
            "#31 crafted 256-code <=9-bit JPEG must fail cleanly without aborting"
        );

        // #32: Indexed-color 2x1 PNG with 1-entry PLTE (red) and pixel 1 = out-of-range index 42.
        // Must decode deterministically as (0,0,0), never uninitialized stack bytes.
        let mut png_pal = vec![137, 80, 78, 71, 13, 10, 26, 10];
        // IHDR: 2x1, 8-bit, color_type=3 (indexed)
        push_png_chunk(&mut png_pal, b"IHDR", &[0, 0, 0, 2, 0, 0, 0, 1, 8, 3, 0, 0, 0]);
        // PLTE: 1 color = (255, 0, 0)
        push_png_chunk(&mut png_pal, b"PLTE", &[255, 0, 0]);
        // Raw scanline: filter=0, idx0=0, idx1=42 (out of PLTE range!)
        let raw_pal = [0u8, 0u8, 42u8];
        let mut z_pal = vec![0x78, 0x01, 0x01, 3, 0, !3u8, 0xFF];
        z_pal.extend_from_slice(&raw_pal);
        z_pal.extend_from_slice(&zlib_adler32(&raw_pal).to_be_bytes());
        push_png_chunk(&mut png_pal, b"IDAT", &z_pal);
        push_png_chunk(&mut png_pal, b"IEND", &[]);
        for _ in 0..8 {
            let (w, h, rgb) = decode_png_or_jpeg_rgb(&png_pal).expect("paletted PNG decode");
            assert_eq!((w, h), (2, 1));
            assert_eq!(rgb, vec![255, 0, 0, 0, 0, 0], "#32 out-of-range palette index must be deterministic zero");
        }

        // #33: Valid 1x1 RGB PNG whose zlib stream starts with 50,000 empty fixed-Huffman blocks.
        // With cached fixed tables this completes in milliseconds instead of seconds.
        let raw_1x1 = [0u8, 12u8, 34u8, 56u8];
        let mut z_many = Vec::with_capacity(70_000);
        z_many.extend_from_slice(&[0x78, 0x01]);
        // Bitwriter LSB-first: empty fixed block = bfinal=0 (1b), btype=01 (2b), EOB=256 (7b of 0) => 10 bits = 0b0000000_01_0 = 0x002.
        let mut bitbuf: u64 = 0;
        let mut bitcnt: u32 = 0;
        for _ in 0..50_000 {
            bitbuf |= 0b010u64 << bitcnt;
            bitcnt += 10;
            while bitcnt >= 8 {
                z_many.push((bitbuf & 0xFF) as u8);
                bitbuf >>= 8;
                bitcnt -= 8;
            }
        }
        // Final uncompressed block: bfinal=1, btype=00 (3 bits), then align to byte boundary
        bitbuf |= 0b001u64 << bitcnt;
        bitcnt += 3;
        while bitcnt > 0 {
            z_many.push((bitbuf & 0xFF) as u8);
            bitbuf >>= 8;
            bitcnt = bitcnt.saturating_sub(8);
        }
        z_many.extend_from_slice(&[4, 0, !4u8, 0xFF]);
        z_many.extend_from_slice(&raw_1x1);
        z_many.extend_from_slice(&zlib_adler32(&raw_1x1).to_be_bytes());
        let mut png_many = vec![137, 80, 78, 71, 13, 10, 26, 10];
        push_png_chunk(&mut png_many, b"IHDR", &[0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0]);
        push_png_chunk(&mut png_many, b"IDAT", &z_many);
        push_png_chunk(&mut png_many, b"IEND", &[]);
        let t0 = Instant::now();
        let (w, h, rgb) = decode_png_or_jpeg_rgb(&png_many).expect("50k fixed-block PNG decode");
        let elapsed = t0.elapsed();
        assert_eq!((w, h), (1, 1));
        assert_eq!(rgb, vec![12, 34, 56]);
        assert!(
            elapsed < Duration::from_millis(500),
            "#33 50k empty fixed-Huffman blocks took {elapsed:?} (fixed table not reused)"
        );
    }
}
