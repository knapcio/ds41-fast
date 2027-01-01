//! Clean-room image decoding and DeepSeek-V4.1-Flash-1214 vision preprocessing.
//!
//! Zero external crates: uses vendored `stb_image.h` (PNG + JPEG) and a
//! vendored single-file libwebp decoder (`img/vendor/webpdec.h`, WebP lossy,
//! lossless, alpha and first-frame animation), both behind the bounded-memory
//! allocator of `img/decode.c`, plus pure-Rust base64 and PIL-compatible
//! antialiased bicubic resize (`ImageOps.pad(..., method=BICUBIC)`).

use crate::ffi;
use crate::vision_cache::{FeatureBuf, FeatureCache, Grid, Lookup, SourceId, FEATURE_DIM};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::os::raw::{c_int, c_uchar};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Condvar, Mutex};

pub const VISION_PATCH_SIZE: u32 = 14;
pub const VISION_PATCH_DIM: usize = 3 * 14 * 14; // 588
pub const VISION_DOWNSAMPLE_RATIO: u32 = 3;
pub const VISION_MAX_IMAGE_TOKENS: u32 = 1024;
pub const VISION_MAX_VIT_DIM: u32 = VISION_MAX_IMAGE_TOKENS * VISION_DOWNSAMPLE_RATIO; // 3072
pub const VISION_MAX_PATCHES: u64 = 16_384;
pub const VISION_MIN_PIXELS: u32 = 295_936; // 544 * 544

pub const MAX_IMAGES_PER_REQUEST: usize = 1024;
/// Of them so many can lie behind the reused prefix, with `limits::new_vision_tokens` together.
pub const MAX_NEW_IMAGES: usize = 128;
/// Wire limit of `CMD_VISION_ENCODE_DP` (`ds41::vision::kVisionMaxTokensPerReq`).
pub const MAX_DP_IMAGE_TOKENS_PER_REQ: u64 = 26_214;
pub const MAX_CONCURRENT_IMAGE_DECODES: usize = 2;
pub const MAX_BASE64_BYTES: usize = 24 * 1024 * 1024; // 24 MiB base64 (~18 MiB raw)
pub const MAX_RAW_IMAGE_BYTES: usize = 18 * 1024 * 1024;
pub const MAX_IMAGE_DIM: u32 = 16_384;
pub const MAX_IMAGE_PIXELS: u64 = 32_000_000;
const DECODE_MEM_BUDGET: usize = 192 * 1024 * 1024;
/// What all decoders together take for a moment, whatever the format: 568 MiB. What goes above the default limits leaves them room.
pub const DECODING_BYTES: usize = MAX_CONCURRENT_IMAGE_DECODES * (DECODE_MEM_BUDGET + 3 * MAX_IMAGE_PIXELS as usize);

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

    fn ds41_webp_info(
        data: *const c_uchar,
        len: c_int,
        w: *mut c_int,
        h: *mut c_int,
        budget: usize,
    ) -> c_int;

    fn ds41_webp_decode_rgb(
        data: *const c_uchar,
        len: c_int,
        dst_rgb: *mut c_uchar,
        expected_w: c_int,
        expected_h: c_int,
        budget: usize,
    ) -> c_int;
}

// ============================================================================
// Watchdog-safe Decode Concurrency Semaphore (max 2 concurrent C decodes, 6 looks into the cache)
// and Aggregate Outstanding Host Patch Slab Reservation (<= limits::host_patch_bytes, 256 MiB by default)
// ============================================================================

struct DecodeSemaphore {
    places: usize,
    active: Mutex<usize>,
    cv: Condvar,
}

/// Places for the decoders. Nobody waits for one of them with an image file in memory.
static DECODERS: DecodeSemaphore = DecodeSemaphore { places: MAX_CONCURRENT_IMAGE_DECODES, active: Mutex::new(0), cv: Condvar::new() };
/// Places for a look into the feature cache, which needs the whole file for a moment. So a cached image does not wait for a
/// decoder. Whoever gets a decoder at once keeps its place here meanwhile, so there are four more places than decoders.
static LOOKS: DecodeSemaphore = DecodeSemaphore { places: MAX_CONCURRENT_IMAGE_DECODES + 4, active: Mutex::new(0), cv: Condvar::new() };

struct DecodePermit(&'static DecodeSemaphore);

/// Front end only: the images of one request alone need more than the budget. This number minus the MiB is the error code.
const IMAGES_NEVER_FIT: i32 = -1_000_000;
/// The same: more images behind the reused prefix than the engine takes.
const TOO_MANY_NEW: i32 = -10_000_000;

/// Can the engine take these images, those behind the reused prefix, at all? If not, the code for `never_fit_text`.
pub fn new_can_fit<'a>(images: impl Iterator<Item = &'a PreparedImage>) -> Result<(), i32> {
    let (count, tokens) = images.fold((0, 0), |(n, t), i| (n + 1, t + i.span_tokens));
    if count > MAX_NEW_IMAGES || tokens > crate::limits::new_vision_tokens() { Err(TOO_MANY_NEW) } else { Ok(()) }
}

// Only successfully decoded files from this preparation pass can supply a grid.
#[derive(Default)]
struct BatchGrids {
    decoded: std::collections::HashMap<SourceId, Grid>,
    deferred: bool,
}

/// Prepares the images of a request. `files`: their base64 texts in the order of the prompt. The last one comes first, because only
/// the last images can be new if the request is to go through: MAX_NEW_IMAGES with `limits::new_vision_tokens` together. The ones before
/// them need only their size and identity. So a request never holds more than one with nothing but new images, and no more images
/// are decoded. An error comes with the index of the image.
pub fn prepare_images(files: &[&str], cache: &FeatureCache, request: &Preparing) -> Result<Vec<PreparedImage>, (usize, String)> {
    // Only async encoder jobs can supply features to another cold copy in this batch.
    if files.len() > 1 && cache.can_defer_duplicates() {
        let mut batch = BatchGrids::default();
        let result = prepare_batch(files, cache, request, Some(&mut batch));
        // Keeping compressed copies can exhaust a different budget from holding
        // patches. Drop all reservations on failure and try the original path once.
        if !batch.deferred || !matches!(&result, Err((_, msg)) if is_overload(msg)) {
            return result;
        }
    }
    prepare_batch(files, cache, request, None)
}

fn prepare_batch(
    files: &[&str], cache: &FeatureCache, request: &Preparing, mut batch: Option<&mut BatchGrids>,
) -> Result<Vec<PreparedImage>, (usize, String)> {
    let (mut images, mut tokens, mut can_be_new) = (Vec::with_capacity(files.len()), 0, true);
    for (i, file) in files.iter().enumerate().rev() {
        can_be_new &= images.len() < MAX_NEW_IMAGES;
        let mut prepare = || {
            request.check()?;
            let mut img = if can_be_new {
                resolve_image_until(file, cache, request, batch.as_deref_mut())?
            } else {
                resolve_size(file, cache, request)?
            };
            tokens += img.span_tokens;
            if can_be_new && tokens > crate::limits::new_vision_tokens() {
                can_be_new = false;
                img = PreparedImage::from_grid(img.grid(), img.source_id, None, Vec::new())?;
            }
            Ok(img)
        };
        images.push(prepare().map_err(|err| (i, err))?);
    }
    images.reverse();
    Ok(images)
}

/// Do the pixels of these images fit into the budget at all? If not, the code for `never_fit_text`.
pub fn pixels_can_fit<'a>(images: impl Iterator<Item = &'a PreparedImage>) -> Result<(), i32> {
    let bytes: usize = images.map(|i| i.n_vit_h as usize * i.n_vit_w as usize * VISION_PATCH_DIM * 4).sum();
    if bytes > crate::limits::host_patch_bytes() { Err(IMAGES_NEVER_FIT - bytes.div_ceil(1 << 20) as i32) } else { Ok(()) }
}

/// The same for the next submit, by what the engine said to this one: only images that it did not skip, because those in the reused
/// prefix need no pixels. With encoder jobs only cached images that are to be compared bring any.
fn next_pixels_can_fit(images: &[PreparedImage], jobs: bool) -> Result<(), i32> {
    pixels_can_fit(images.iter().filter(|i| i.result != ffi::DS41_IMAGE_SKIPPED).filter(|i| {
        (!jobs || i.features.is_some()) && (!i.patches_f32.is_empty() || i.result == ffi::DS41_IMAGE_NEEDED)
    }))
}

pub fn never_fit_text(rc: i32) -> Option<String> {
    let old = "Old images of the conversation count again if it is no longer cached, for example after a restart of the server: remove some of them or start a new conversation";
    if rc == TOO_MANY_NEW {
        return Some(format!("too many new images for one request: the server reads up to {MAX_NEW_IMAGES} at a time, with {} tokens together. Send new images over several turns. {old}", crate::limits::new_vision_tokens()));
    }
    let (need, cap) = (IMAGES_NEVER_FIT.saturating_sub(rc), crate::limits::host_patch_bytes() >> 20);
    (need > 0).then(|| format!("the pixels of the images in this request need {need} MiB, the server takes {cap} MiB at a time: send fewer or smaller ones, or raise DS41_VISION_HOST_MIB on the server. {old}"))
}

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
    fn try_acquire(&'static self) -> Option<DecodePermit> {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let free = *active < self.places;
        *active += usize::from(free);
        free.then(|| DecodePermit(self)) // not `then_some`: that makes a permit in any case, and its drop gives a place back
    }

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
                if *active < self.places {
                    self.cv.notify_all();
                }
                return Err(err);
            }
            if *active < self.places {
                *active += 1;
                return Ok(());
            }
            let slice = std::time::Duration::from_millis(50); // then look at the connection again
            let slice = deadline.map_or(slice, |dl| dl.saturating_duration_since(std::time::Instant::now()).min(slice));
            active = self.cv.wait_timeout(active, slice).unwrap_or_else(|e| e.into_inner()).0;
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
    fn acquire_until(
        deadline: Option<std::time::Instant>,
        disconnected: &dyn Fn() -> bool,
    ) -> Result<Self, DecodeWaitError> {
        DECODERS.acquire_until(deadline, disconnected)?;
        Ok(DecodePermit(&DECODERS))
    }

    /// A file is taken out of the text of a request only by whoever has a place.
    fn file(&self, base64: &str) -> Result<Vec<u8>, String> {
        decode_base64(base64)
    }
}

#[cfg(test)]
pub fn take_all_places() -> impl Sized {
    let all = |places: &'static DecodeSemaphore| -> Vec<_> { (0..places.places).map(|_| places.try_acquire().unwrap()).collect() };
    [all(&DECODERS), all(&LOOKS)]
}

#[cfg(test)]
pub fn take_decoders() -> impl Sized {
    [DECODERS.try_acquire().unwrap(), DECODERS.try_acquire().unwrap()]
}

impl Drop for DecodePermit {
    fn drop(&mut self) {
        self.0.release();
    }
}

static OUTSTANDING_HOST_PATCH_BYTES: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug)]
pub struct VisionHostGuard<'a> {
    counter: &'a AtomicUsize,
    bytes: usize,
}

pub type VisionHostReservation = VisionHostGuard<'static>;

/// How an error starts when other requests hold the memory for images.
const BUDGET_EXCEEDED: &str = "vision host memory budget exceeded";

/// The client may try again later: the answer is a 503 or 529 and not a 400.
pub fn is_overload(err: &str) -> bool {
    err.starts_with(BUDGET_EXCEEDED)
}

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
                        "{BUDGET_EXCEEDED} (active={} + need={} > cap={} bytes)",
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
        let held = OUTSTANDING_HOST_PATCH_BYTES.load(Ordering::Acquire);
        Self::try_reserve_in(&OUTSTANDING_HOST_PATCH_BYTES, bytes, free_ram_limit(held, bytes, crate::limits::host_patch_bytes()))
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

/// Bounds for what all waiting requests keep together: image files (`KeptFile`) and the input that /v1/responses is
/// going to store. With the default settings its longest conversation fits into the lower one (216 MiB of files, 32 MiB of input).
/// Conversations that leave its store while a request uses them come on top (`count_kept`), at most as much as the store holds.
const MIN_KEPT_FILE_BYTES: usize = 256 << 20;
const MAX_KEPT_FILE_BYTES: usize = 1 << 30;
static KEPT_FILE_BYTES: AtomicUsize = AtomicUsize::new(0);

/// The upper bound for the requests that wait for a look or a decoder (`Preparing`). They hold no files, only what they
/// brought and the messages made from it. The lower bound is the same as above: twelve requests with an image of 15 MiB.
const MAX_PREPARING_BYTES: usize = 2 << 30;
static PREPARING_BYTES: AtomicUsize = AtomicUsize::new(0);

/// The limit while `held` bytes are kept: with them MemAvailable stays above `floor`.
pub(crate) fn kept_file_limit(held: usize, available: Option<u64>, floor: u64, max: usize) -> usize {
    let bytes = available.map_or(0, |a| (held as u64).saturating_add(a).saturating_sub(floor));
    (bytes as usize).clamp(MIN_KEPT_FILE_BYTES, max)
}

/// The limit for `need` more bytes. Up to 256 MiB, the default of the limits, no look at the free RAM is needed.
pub fn free_ram_limit(held: usize, need: usize, max: usize) -> usize {
    if held.saturating_add(need) <= MIN_KEPT_FILE_BYTES {
        MIN_KEPT_FILE_BYTES
    } else {
        kept_file_limit(held, crate::vision_cache::mem_available(), crate::vision_cache::min_free_bytes() + DECODING_BYTES as u64, max)
    }
}

/// Room for `need` bytes that a request keeps while it waits. The room is given back when the guard is dropped.
pub fn reserve_kept(need: usize) -> Result<VisionHostReservation, String> {
    reserve_waiting(&KEPT_FILE_BYTES, MAX_KEPT_FILE_BYTES, need)
}

fn reserve_waiting(counter: &'static AtomicUsize, max: usize, need: usize) -> Result<VisionHostReservation, String> {
    let mut held = counter.load(Ordering::Acquire);
    loop {
        let all = held.saturating_add(need);
        // These bytes are in memory already, so MemAvailable does not count them any more.
        let limit = if all <= MIN_KEPT_FILE_BYTES {
            MIN_KEPT_FILE_BYTES
        } else {
            kept_file_limit(all, crate::vision_cache::mem_available(), crate::vision_cache::min_free_bytes(), max)
        };
        // Nothing needs no room, also while less than `held` is allowed.
        let fits = need == 0 || all <= limit;
        // The limit belongs to this `held`: if that has changed meanwhile, look again.
        match counter.compare_exchange(held, if fits { all } else { held }, Ordering::AcqRel, Ordering::Acquire) {
            Err(now) => held = now,
            Ok(_) if fits => return Ok(VisionHostGuard { counter, bytes: need }),
            Ok(_) => {
                let mib = |b: usize| b.div_ceil(1 << 20);
                return Err(format!(
                    "{BUDGET_EXCEEDED}: waiting requests hold {} MiB of images and long inputs, this one needs {} MiB, the limit is {} MiB now; {}",
                    mib(held), mib(need), mib(limit), if need > limit { "the input is too large, send less" } else { "try again later or send less" }
                ));
            }
        }
    }
}

impl VisionHostReservation {
    /// Changes the size of a `reserve_kept`. Less always works, and nobody else gets the room in between.
    pub fn resize_kept(mut self, bytes: usize) -> Result<Self, String> {
        if bytes > self.bytes {
            std::mem::forget(reserve_kept(bytes - self.bytes)?); // part of this one now
        } else {
            self.counter.fetch_sub(self.bytes - bytes, Ordering::AcqRel);
        }
        self.bytes = bytes;
        Ok(self)
    }
}

/// Counts bytes that a waiting request holds already, also above the limit. New ones are refused until there is room again.
pub fn count_kept(bytes: usize) -> VisionHostReservation {
    KEPT_FILE_BYTES.fetch_add(bytes, Ordering::AcqRel);
    VisionHostGuard { counter: &KEPT_FILE_BYTES, bytes }
}

/// Bytes of a picture file whose pixels the engine may ask for later. They count until they are dropped.
#[derive(Debug)]
struct KeptFile {
    bytes: Vec<u8>,
    _reservation: VisionHostReservation,
}

impl KeptFile {
    fn new(bytes: Vec<u8>) -> Result<Self, String> {
        let _reservation = reserve_kept(bytes.len())?;
        Ok(Self { bytes, _reservation })
    }

    fn none() -> Self {
        Self { bytes: Vec::new(), _reservation: VisionHostGuard { counter: &KEPT_FILE_BYTES, bytes: 0 } }
    }
}

#[cfg(test)]
pub fn kept_file_bytes() -> usize {
    KEPT_FILE_BYTES.load(Ordering::Acquire)
}

/// What the thread of each request that waits for a decoder has allocated.
#[cfg(test)]
pub static HELD_BEHIND_DECODERS: std::sync::Mutex<Vec<isize>> = std::sync::Mutex::new(Vec::new());

#[cfg(test)]
pub fn preparing_bytes() -> usize {
    PREPARING_BYTES.load(Ordering::Acquire)
}

#[cfg(test)]
pub fn fill_preparing(bytes: usize) -> VisionHostReservation {
    reserve_waiting(&PREPARING_BYTES, MAX_PREPARING_BYTES, bytes).unwrap()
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

impl ImageGridPlan {
    fn grid(&self) -> Grid {
        let ImageGridPlan { n_vit_h, n_vit_w, n_llm_h, n_llm_w, span_tokens, .. } = *self;
        Grid { n_vit_h, n_vit_w, n_llm_h, n_llm_w, span_tokens }
    }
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
    /// Source bytes of an image seen before whose features are not cached or are to be compared
    /// (DS41_VISION_CACHE_VERIFY): decoded only if the engine asks for it (it may lie inside the reused prefix).
    raw: KeptFile,
    /// Submit without the patches: the engine must not run the ViT inside the call (`submit_resolving_with`).
    withhold_patches: bool,
    /// `features` come from an encoder job of this request, not from the cache.
    encoded: bool,
    /// DS41_IMAGE_* from the last submit.
    pub result: u32,
    _host_reservation: VisionHostReservation,
}

impl PreparedImage {
    /// Bytes that stay in memory for this request: pixels, file and rows. The cache can let go of its rows meanwhile, so they count.
    pub fn held_bytes(&self) -> usize {
        let rows = [self.features.as_deref(), self.features_out.as_ref()].into_iter().flatten().map(|f| f.bytes() as usize);
        std::mem::size_of_val(self.patches_f32.as_slice()) + self.raw.bytes.len() + rows.sum::<usize>()
    }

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
            raw: KeptFile::new(raw)?,
            withhold_patches: false,
            encoded: false,
            result: 0,
            _host_reservation: VisionHostReservation::try_reserve(0)?,
        })
    }

    pub fn prepare_submit(&mut self, cache: &FeatureCache, jobs: bool) {
        self.withhold_patches = jobs && self.features.is_none();
        if self.withhold_patches {
            self.features_out = None;
        } else if !self.patches_f32.is_empty() && self.features.is_none() && self.features_out.is_none() {
            self.features_out = cache.output_buffer(self.span_tokens);
        }
    }

    /// Hands the patches over to an encoder job.
    pub fn take_encode_input(&mut self) -> Result<EncodeInput, SubmitResolveError> {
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

    /// Decode and preprocess a deferred image now, honouring an optional deadline and disconnect check.
    /// `make_room` gives some pixel memory back and returns false if there is none.
    fn materialize_until(
        &mut self,
        deadline: Option<std::time::Instant>,
        disconnected: &dyn Fn() -> bool,
        make_room: &mut dyn FnMut() -> bool,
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
        let p = prepare_image_from_bytes_until(&self.raw.bytes, deadline, disconnected, make_room)?;
        if p.grid() != self.grid() {
            eprintln!("ds41-serve: deferred image decode failed: image grid changed between decodes");
            return Err(SubmitResolveError::Engine(ffi::DS41_ERR_INVALID_ARG));
        }
        self.patches_f32 = p.patches_f32;
        self._host_reservation = p._host_reservation;
        if self.features.is_none() {
            self.raw = KeptFile::none();
        }
        Ok(())
    }

    /// Gives the pixels back that the engine was to compare with the features. The next `materialize_until` decodes them again.
    fn release_comparison(&mut self) {
        if self.features.is_some() && !self.patches_f32.is_empty() {
            self.release_pixels();
            self.result = ffi::DS41_IMAGE_NEEDED;
        }
    }

    fn release_pixels(&mut self) {
        self.patches_f32 = Vec::new();
        self._host_reservation = VisionHostGuard { counter: &OUTSTANDING_HOST_PATCH_BYTES, bytes: 0 };
    }

    pub fn ffi_ref(&mut self, verify: bool) -> ffi::Ds41ImageRef {
        ffi::Ds41ImageRef {
            patches_f32: if self.patches_f32.is_empty() || self.withhold_patches {
                std::ptr::null()
            } else {
                self.patches_f32.as_ptr()
            },
            // Left out while `raw` waits: so the engine asks for the pixels, unless the prefix holds the image.
            features_bf16: self.features.as_ref().filter(|_| self.raw.bytes.is_empty() || !self.patches_f32.is_empty()).map_or(std::ptr::null(), |f| f.as_ptr()),
            features_out: self.features_out.as_mut().map_or(std::ptr::null_mut(), FeatureBuf::as_mut_ptr),
            source_id: self.source_id,
            n_vit_h: self.n_vit_h,
            n_vit_w: self.n_vit_w,
            n_llm_h: self.n_llm_h,
            n_llm_w: self.n_llm_w,
            span_start: self.span_start,
            span_len: self.span_tokens,
            flags: if verify && self.features.is_some() { ffi::DS41_IMAGE_FLAG_VERIFY } else { 0 },
            result: 0,
        }
    }
}

/// A request while its images are prepared. It counts from the first time it has to wait until it has all its images.
/// This keeps many clients with long texts and large images away from the last free memory. It is not exact to the byte: a
/// request that is built for it can hold a few times what it counts, as it can while its body arrives, where nothing counts.
pub struct Preparing<'a> {
    disconnected: &'a dyn Fn() -> bool,
    /// What the request holds, without files and pixels.
    bytes: Cell<usize>,
    rooms: RefCell<Vec<VisionHostReservation>>,
}

impl<'a> Preparing<'a> {
    pub fn new(disconnected: &'a dyn Fn() -> bool, bytes: usize) -> Self {
        Self { disconnected, bytes: Cell::new(bytes), rooms: RefCell::default() }
    }

    /// The request has `bytes` more now, for example a message for the prompt.
    pub fn holds(&self, bytes: usize) {
        self.bytes.set(self.bytes.get().saturating_add(bytes));
    }

    /// Before every step that takes time.
    pub fn check(&self) -> Result<(), String> {
        if (self.disconnected)() { Err("client disconnected".to_string()) } else { Ok(()) }
    }

    fn place(&self, places: &'static DecodeSemaphore) -> Result<DecodePermit, String> {
        self.check()?;
        if let Some(free) = places.try_acquire() {
            return Ok(free);
        }
        let mut rooms = self.rooms.borrow_mut();
        let counted: usize = rooms.iter().map(|r| r.bytes).sum();
        let need = crate::response_store::above_free_part(self.bytes.get()).saturating_sub(counted);
        if need > 0 {
            rooms.push(reserve_waiting(&PREPARING_BYTES, MAX_PREPARING_BYTES, need)?);
        }
        #[cfg(test)]
        if std::ptr::eq(places, &DECODERS) {
            HELD_BEHIND_DECODERS.lock().unwrap().push(crate::responses::tests::held());
        }
        places.acquire_until(None, self.disconnected).map_err(|_| "client disconnected".to_string())?;
        Ok(DecodePermit(places))
    }
}

/// Resolve a file in base64 to an image: cached features, a deferred decode for an image of an earlier
/// admitted request, or a full decode, unless the client is gone.
fn resolve_image_until(
    base64: &str, cache: &FeatureCache, request: &Preparing, mut batch: Option<&mut BatchGrids>,
) -> Result<PreparedImage, String> {
    if !cache.is_active() {
        let decoder = request.place(&DECODERS)?;
        return prepare_image_from_bytes_with_permit(decoder.file(base64)?, decoder);
    }
    let look = request.place(&LOOKS)?;
    let raw = look.file(base64)?;
    let id = cache.source_id(&raw);
    match cache.lookup(&id) {
        Lookup::Hit(grid, f) => {
            debug_assert_eq!(f.bytes(), grid.span_tokens as u64 * FEATURE_DIM as u64 * 2);
            // To compare the features, the engine needs the pixels, too.
            let keep = if cache.verify() { raw } else { Vec::new() };
            PreparedImage::from_grid(grid, id, Some(f), keep)
        }
        Lookup::Known(grid) => PreparedImage::from_grid(grid, id, None, raw),
        Lookup::Unknown => {
            request.check()?;
            if let Some(grids) = batch.as_deref_mut() {
                if let Some(&grid) = grids.decoded.get(&id) {
                    // Keep independent bytes in case a prefix shrinks before submission.
                    grids.deferred = true;
                    return PreparedImage::from_grid(grid, id, None, raw);
                }
            }
            let (raw, decoder) = match DECODERS.try_acquire() {
                Some(free) => (raw, free),
                None => {
                    // Whoever waits gives the file back, and decodes the text again when it is its turn.
                    drop(raw);
                    drop(look);
                    let decoder = request.place(&DECODERS)?;
                    (decoder.file(base64)?, decoder)
                }
            };
            let mut img = prepare_image_from_bytes_with_permit(raw, decoder)?;
            img.source_id = id;
            if let Some(grids) = batch {
                if id != [0; 32] && !img.patches_f32.is_empty() {
                    grids.decoded.insert(id, img.grid());
                }
            }
            Ok(img)
        }
    }
}

/// The size and identity of an image, without rows, pixels or file. Of a new one only the header is read.
fn resolve_size(base64: &str, cache: &FeatureCache, request: &Preparing) -> Result<PreparedImage, String> {
    let look = request.place(&LOOKS)?;
    let raw = look.file(base64)?;
    let id = if cache.is_active() { cache.source_id(&raw) } else { [0; 32] };
    let grid = match cache.lookup(&id) {
        Lookup::Hit(grid, _) | Lookup::Known(grid) => grid,
        Lookup::Unknown => {
            let (w, h) = image_size(&raw)?;
            plan_image_grid_1214(w, h)?.grid()
        }
    };
    PreparedImage::from_grid(grid, id, None, Vec::new())
}

#[cfg(test)]
pub fn resolve_image(raw: Vec<u8>, cache: &FeatureCache) -> Result<PreparedImage, String> {
    resolve_image_until(&crate::tests::to_base64(&raw), cache, &Preparing::new(&|| false, 0), None)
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
    /// The answer if the server stops.
    pub stopped_rc: i32,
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

    /// The last job that the engine does not have yet and somebody still waits for.
    pub fn take_back(&mut self) -> Option<EncodeRequest> {
        self.waiting.retain(|req| !req.cancelled.load(Ordering::Acquire));
        self.waiting.pop_back()
    }

    /// Give up cancelled jobs, answer finished ones and start waiting ones. Call it before every step.
    /// Returns DS41_ERR_INTERNAL if the engine was lost while it started a job.
    pub fn service(&mut self, engine: &ffi::LoadedEngine) -> Option<i32> {
        let mut lost = None;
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
            let EncodeInput { rows, _host_reservation, .. } = req.input;
            drop(_host_reservation); // before the answer: the thread that waits may need this memory for its next image
            let _ = req.reply.send(done.map(|()| rows));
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
                    lost = lost.or((rc == ffi::DS41_ERR_INTERNAL).then_some(rc));
                    let _ = req.reply.send(Err(SubmitResolveError::Engine(rc)));
                }
            }
        }
        lost
    }

    /// Answer everyone with `rc` without calling the engine (it has failed, or abort_all follows).
    pub fn fail_all(&mut self, rc: i32) {
        self.fail_each(|_| rc);
    }

    fn fail_each(&mut self, rc: impl Fn(&EncodeRequest) -> i32) {
        for req in self.waiting.drain(..).chain(self.running.drain(..).map(|(_, r)| r)) {
            let _ = req.reply.send(Err(SubmitResolveError::Engine(rc(&req))));
        }
    }

    /// Shutdown: also end the jobs in the engine.
    pub fn shut_down(&mut self, engine: &ffi::LoadedEngine) {
        for (job, _) in &self.running {
            let _ = engine.vision_cancel(*job);
        }
        self.fail_each(|req| req.stopped_rc);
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
/// With `encode` the driver may let ready patches through. Images the engine asks for go
/// through `encode` one after the other and are submitted as features.
pub fn submit_resolving_with<T>(
    cache: &FeatureCache,
    mut prompt: Vec<i32>,
    mut images: Vec<PreparedImage>,
    deadline: Option<std::time::Instant>,
    disconnected: &dyn Fn() -> bool,
    mut encode: Option<&mut EncodeFn>,
    mut submit: impl FnMut(Vec<i32>, Vec<PreparedImage>) -> (i32, T, Vec<i32>, Vec<PreparedImage>),
) -> Result<T, SubmitResolveError> {
    // Only completed asynchronous jobs from this submission are reusable.
    // Keep positions independent, including across a shrinking prefix retry.
    let reuse = images.len() > 1 && encode.is_some() && cache.is_active() && !cache.verify();
    let mut completed = std::collections::HashMap::<SourceId, (Grid, Arc<FeatureBuf>)>::new();
    let mut attempts = images.len() + 1;
    while attempts > 0 {
        attempts -= 1;
        for img in &mut images {
            img.prepare_submit(cache, encode.is_some());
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
        // The engine looks at the free RAM before it asks for pixels. Without encoder jobs, pixels that never fit are the better
        // reason: no other time helps. An image that the engine said nothing about has 0 and counts only with pixels it already has.
        if rc == ffi::DS41_ERR_OOM_FLOOR && encode.is_none() {
            next_pixels_can_fit(&images, false).map_err(SubmitResolveError::Engine)?;
        }
        if rc != ffi::DS41_ERR_IMAGE_DATA {
            return Err(SubmitResolveError::Engine(rc));
        }
        // Nothing to decode if the images behind the reused prefix are too many.
        new_can_fit(images.iter().filter(|i| i.result != ffi::DS41_IMAGE_SKIPPED)).map_err(SubmitResolveError::Engine)?;
        next_pixels_can_fit(&images, encode.is_some()).map_err(SubmitResolveError::Engine)?;
        // An image gave its pixels to another one (`make_room` below), and now the engine does not use the prefix after all.
        // Nothing can bring them back, so no decode or encoder job starts any more. The client can try again.
        if images.iter().any(|i| i.result == ffi::DS41_IMAGE_NEEDED && i.patches_f32.is_empty() && i.raw.bytes.is_empty()) {
            return Err(SubmitResolveError::Engine(ffi::DS41_ERR_OOM_FLOOR));
        }
        // Another ask means that the reusable prefix shrank in between (the donor was evicted). Then an encoder job may need
        // the room of the images that were decoded for the last attempt, to compare them.
        if encode.is_some() && images.iter().any(|i| i.result == ffi::DS41_IMAGE_NEEDED && i.features.is_none()) {
            images.iter_mut().for_each(PreparedImage::release_comparison);
        }
        let (mut needed, mut rest): (Vec<_>, Vec<_>) = images.iter_mut().partition(|i| i.result == ffi::DS41_IMAGE_NEEDED);
        // An encoder job gives the memory of its image back, so images that hold some go before those that need it,
        // and those to compare, which keep it, go last.
        needed.sort_by_key(|i| (i.features.is_some(), i.patches_f32.is_empty()));
        for img in needed {
            if disconnected() {
                return Err(SubmitResolveError::Disconnected);
            }
            if let Some(dl) = deadline {
                if std::time::Instant::now() >= dl {
                    return Err(SubmitResolveError::TimedOut);
                }
            }
            if reuse && img.features.is_none() && img.source_id != [0; 32] {
                if let Some((grid, rows)) = completed.get(&img.source_id) {
                    if *grid == img.grid() {
                        img.release_pixels();
                        img.raw = KeptFile::none();
                        img.features = Some(Arc::clone(rows));
                        continue;
                    }
                }
            }
            if img.patches_f32.is_empty() {
                cache.counters.late_decodes.fetch_add(1, Ordering::Relaxed);
                // While there is no room, images that the reused prefix holds give theirs, one at a time and the first ones
                // first. The engine can still reuse less, and a shorter prefix holds those too. This request then holds memory where
                // it used to fail, so another one that needs memory meanwhile can be told to try again.
                let mut make_room = || {
                    let next = rest.iter_mut().find(|i| i.result == ffi::DS41_IMAGE_SKIPPED && !i.patches_f32.is_empty());
                    next.map(|i| i.release_pixels()).is_some()
                };
                img.materialize_until(deadline, disconnected, &mut make_room)?;
                if encode.is_some() && !img.withhold_patches && img.features.is_none() {
                    // A lone deferred picture can now submit directly. Allow a job if the encoder
                    // got busy during decode. Materializing it consumed its only file.
                    attempts += 1;
                    continue;
                }
            }
            if img.features.is_some() {
                continue; // the engine encodes it again and compares
            }
            if let Some(encode) = encode.as_deref_mut() {
                let rows = Arc::new(encode(img.take_encode_input()?)?);
                // Complete rows only: a failed or cancelled job never gets here.
                cache.admit_shared(img.source_id, img.grid(), Some(Arc::clone(&rows)));
                if reuse && img.source_id != [0; 32] {
                    completed.insert(img.source_id, (img.grid(), Arc::clone(&rows)));
                }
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
    let mut filtered;
    let clean = if input.bytes().any(|b| b.is_ascii_whitespace()) {
        filtered = Vec::with_capacity(input.len());
        filtered.extend(input.bytes().filter(|b| !b.is_ascii_whitespace()));
        &filtered[..]
    } else {
        input.as_bytes()
    };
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

    // 255: not in the alphabet
    const VALUES: [u8; 256] = {
        let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut t = [255; 256];
        let mut i = 0;
        while i < 64 {
            t[alphabet[i] as usize] = i as u8;
            i += 1;
        }
        t
    };
    #[inline]
    fn val(b: u8) -> Option<u8> {
        Some(VALUES[b as usize]).filter(|&v| v != 255)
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

/// Validate supported image media types (`image/png`, `image/jpeg`, `image/jpg`, `image/webp`).
pub fn is_supported_media_type(mt: &str) -> bool {
    let norm = mt.trim().to_ascii_lowercase();
    matches!(norm.as_str(), "image/png" | "image/jpeg" | "image/jpg" | "image/webp")
}

/// The base64 text in an OpenAI `image_url` string. Strictly allows only `data:image/(png|jpeg|jpg|webp);base64,...`.
pub fn data_url_payload(url: &str) -> Result<&str, String> {
    let trimmed = url.trim();
    if !trimmed.starts_with("data:") {
        return Err(
            "only inline data:image/(png|jpeg|webp);base64,... URLs are supported (remote/file URLs are disabled)"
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
            "unsupported image media type '{media_type}' (expected image/png, image/jpeg or image/webp)"
        ));
    }
    let has_base64 = parts.any(|p| p.trim().eq_ignore_ascii_case("base64"));
    if !has_base64 {
        return Err("data: image URL must specify ;base64 encoding".to_string());
    }
    Ok(payload)
}

#[cfg(test)]
pub fn parse_data_image_url(url: &str) -> Result<Vec<u8>, String> {
    decode_base64(data_url_payload(url)?)
}

/// Check PNG or JPEG magic bytes before invoking the C decoder.
fn has_valid_png_or_jpeg_magic(raw: &[u8]) -> bool {
    let is_png = raw.len() >= 8 && raw[..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let is_jpeg = raw.len() >= 3 && raw[0] == 0xFF && raw[1] == 0xD8 && raw[2] == 0xFF;
    is_png || is_jpeg
}

/// Check WebP magic bytes: a RIFF container whose four-cc at offset 8 is `WEBP`.
fn is_webp_magic(raw: &[u8]) -> bool {
    raw.len() >= 12 && &raw[..4] == b"RIFF" && &raw[8..12] == b"WEBP"
}

/// Colour channels that the frame header of a JPEG names. Only for the message about a picture that the decoder refused.
fn jpeg_channels(raw: &[u8]) -> Option<u8> {
    let mut i = 2;
    while raw.starts_with(&[0xFF, 0xD8]) && *raw.get(i)? == 0xFF {
        match *raw.get(i + 1)? {
            0xFF => i += 1, // a fill byte
            m @ 0xC0..=0xCF if !matches!(m, 0xC4 | 0xC8 | 0xCC) => return raw.get(i + 9).copied(),
            0x01 | 0xD0..=0xDA => return None, // the pixels begin, or a marker that has no place here
            _ => i += 2 + jpeg_segment_len(raw, i)?,
        }
    }
    None
}

fn jpeg_segment_len(raw: &[u8], i: usize) -> Option<usize> {
    Some(usize::from(u16::from_be_bytes([*raw.get(i + 2)?, *raw.get(i + 3)?])))
}

/// Width and height of PNG/JPEG/WebP bytes, within the limits. Only the header is read.
fn image_size(raw: &[u8]) -> Result<(u32, u32), String> {
    if raw.is_empty() {
        return Err("empty image data".to_string());
    }
    if raw.len() > MAX_RAW_IMAGE_BYTES || raw.len() > i32::MAX as usize {
        return Err("image payload too large".to_string());
    }
    let webp = is_webp_magic(raw);
    if !webp && !has_valid_png_or_jpeg_magic(raw) {
        return Err("image bytes are neither valid PNG, valid JPEG nor valid WebP".to_string());
    }
    let mut w: c_int = 0;
    let mut h: c_int = 0;
    let info_ok = unsafe {
        if webp {
            ds41_webp_info(raw.as_ptr(), raw.len() as c_int, &mut w, &mut h, 2 * 1024 * 1024)
        } else {
            ds41_img_info(raw.as_ptr(), raw.len() as c_int, &mut w, &mut h, 2 * 1024 * 1024)
        }
    };
    if info_ok == 0 || w <= 0 || h <= 0 {
        if jpeg_channels(raw) == Some(4) {
            return Err("JPEG with four colour channels (CMYK) is not supported, save the picture as RGB".to_string());
        }
        return Err(if webp { "failed to parse WebP header" } else { "failed to parse PNG/JPEG header" }.to_string());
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
    Ok((wu, hu))
}

/// Decode raw PNG/JPEG/WebP bytes to RGB24 `(width, height, rgb_bytes)`.
/// WebP (lossy, lossless, with or without alpha; animated files as their first
/// frame, the frame Pillow returns) goes through the vendored single-file
/// libwebp decoder behind the same bounded-memory allocator as stb_image.
/// Production callers hold a `DecodePermit` across decode + resize.
pub fn decode_image_rgb(raw: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let (wu, hu) = image_size(raw)?;
    let (w, h, webp) = (wu as c_int, hu as c_int, is_webp_magic(raw));
    let rgb_len = (wu as usize * hu as usize)
        .checked_mul(3)
        .ok_or_else(|| "image RGB buffer size overflow".to_string())?;
    let mut rgb = vec![0u8; rgb_len];
    let dec_ok = unsafe {
        if webp {
            ds41_webp_decode_rgb(
                raw.as_ptr(),
                raw.len() as c_int,
                rgb.as_mut_ptr(),
                w,
                h,
                DECODE_MEM_BUDGET,
            )
        } else {
            ds41_img_decode_rgb(
                raw.as_ptr(),
                raw.len() as c_int,
                rgb.as_mut_ptr(),
                w,
                h,
                DECODE_MEM_BUDGET,
            )
        }
    };
    if dec_ok == 0 {
        return Err(if webp {
            "failed to decode WebP pixel data (corrupted or exceeded memory budget)"
        } else {
            "failed to decode PNG/JPEG pixel data (corrupted or exceeded memory budget)"
        }
        .to_string());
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

const VISION_PARALLEL_PIXEL_THRESHOLD: usize = 262_144;
const VISION_PARALLEL_MAX_WORKERS: usize = 4;

fn vision_preprocess_workers(work_units: usize, min_units: usize) -> usize {
    if work_units < min_units {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, VISION_PARALLEL_MAX_WORKERS)
}

fn pil_resample_horiz_rows(
    src: &[u8],
    dst: &mut [u8],
    sw: usize,
    dw: usize,
    cx: &ResampleCoeffs1D,
) {
    let src_stride = sw * 3;
    let dst_stride = dw * 3;
    let rows = dst.len() / dst_stride;
    for y in 0..rows {
        let src_row = &src[y * src_stride..(y + 1) * src_stride];
        let dst_row = &mut dst[y * dst_stride..(y + 1) * dst_stride];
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
}

fn pil_resample_vert_rows(
    horiz: &[u8],
    dst: &mut [u8],
    y_start: usize,
    row_stride: usize,
    cy: &ResampleCoeffs1D,
) {
    let rows = dst.len() / row_stride;
    // Row-major accumulation adds the exact same f64 terms in the exact same sequential tap
    // order `y = 0..count` as column-major, producing 0-ULP bit-identical output while streaming
    // linearly through L1 cache.
    let mut acc = vec![0.0f64; row_stride];
    for local_y in 0..rows {
        let yy = y_start + local_y;
        let (ymin, count) = cy.bounds[yy];
        let k = &cy.kk[yy * cy.ksize..yy * cy.ksize + count];
        acc.fill(0.0);
        for y in 0..count {
            let w = k[y];
            let src_row = &horiz[(ymin + y) * row_stride..(ymin + y + 1) * row_stride];
            for (a, &p) in acc.iter_mut().zip(src_row.iter()) {
                *a += w * (p as f64);
            }
        }
        let dst_row = &mut dst[local_y * row_stride..(local_y + 1) * row_stride];
        for (d, &a) in dst_row.iter_mut().zip(acc.iter()) {
            *d = a.clamp(0.0, 255.0).round() as u8;
        }
    }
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
        let workers = vision_preprocess_workers(sh.saturating_mul(dw), VISION_PARALLEL_PIXEL_THRESHOLD).min(sh.max(1));
        if workers <= 1 {
            pil_resample_horiz_rows(src, &mut tmp, sw, dw, &cx);
        } else {
            let rows_per_chunk = (sh + workers - 1) / workers;
            let src_chunk_bytes = rows_per_chunk * sw * 3;
            let dst_chunk_bytes = rows_per_chunk * dw * 3;
            std::thread::scope(|s| {
                for (chunk_idx, dst_chunk) in tmp.chunks_mut(dst_chunk_bytes).enumerate() {
                    let src_start = chunk_idx * src_chunk_bytes;
                    let chunk_rows = dst_chunk.len() / (dw * 3);
                    let src_chunk = &src[src_start..src_start + chunk_rows * sw * 3];
                    let cx_ref = &cx;
                    s.spawn(move || {
                        pil_resample_horiz_rows(src_chunk, dst_chunk, sw, dw, cx_ref);
                    });
                }
            });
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
    let workers = vision_preprocess_workers(dh.saturating_mul(dw), VISION_PARALLEL_PIXEL_THRESHOLD).min(dh.max(1));
    if workers <= 1 {
        pil_resample_vert_rows(&horiz, &mut out, 0, row_stride, &cy);
    } else {
        let rows_per_chunk = (dh + workers - 1) / workers;
        let dst_chunk_bytes = rows_per_chunk * row_stride;
        std::thread::scope(|s| {
            for (chunk_idx, dst_chunk) in out.chunks_mut(dst_chunk_bytes).enumerate() {
                let y_start = chunk_idx * rows_per_chunk;
                let horiz_ref = &horiz;
                let cy_ref = &cy;
                s.spawn(move || {
                    pil_resample_vert_rows(horiz_ref, dst_chunk, y_start, row_stride, cy_ref);
                });
            }
        });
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

fn pack_patch_rows_f32(
    rgb: &[u8],
    out: &mut [f32],
    bw: usize,
    pr_start: usize,
    n_vit_w: usize,
    lut: &[f32; 256],
) {
    let p = VISION_PATCH_SIZE as usize;
    let pp = p * p;
    let row_patches = n_vit_w;
    let patch_rows = out.len() / (row_patches * VISION_PATCH_DIM);
    for local_pr in 0..patch_rows {
        let pr = pr_start + local_pr;
        for pc in 0..row_patches {
            let patch_base = (local_pr * row_patches + pc) * VISION_PATCH_DIM;
            let x0 = pc * p;
            for py in 0..p {
                let y = pr * p + py;
                let src_row_off = (y * bw + x0) * 3;
                let dst_y_off = patch_base + py * p;
                for px in 0..p {
                    let s = src_row_off + px * 3;
                    out[dst_y_off + px] = lut[rgb[s] as usize];
                    out[dst_y_off + pp + px] = lut[rgb[s + 1] as usize];
                    out[dst_y_off + 2 * pp + px] = lut[rgb[s + 2] as usize];
                }
            }
        }
    }
}

/// Convert RGB24 `[best_h, best_w, 3]` into normalized `[-1, 1]` patches `[n_vit_h * n_vit_w, 3, 14, 14]`.
fn pack_patches_f32(rgb: &[u8], best_w: u32, best_h: u32, n_vit_h: u32, n_vit_w: u32) -> Vec<f32> {
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = ((i as f32) / 255.0 - 0.5) / 0.5;
    }
    let vh = n_vit_h as usize;
    let vw = n_vit_w as usize;
    let total_patches = vh * vw;
    let mut out = vec![0.0f32; total_patches * VISION_PATCH_DIM];
    let bw = best_w as usize;
    let _ = best_h;
    if total_patches == 0 {
        return out;
    }
    let workers = vision_preprocess_workers(total_patches, 512).min(vh.max(1));
    if workers <= 1 {
        pack_patch_rows_f32(rgb, &mut out, bw, 0, vw, &lut);
    } else {
        let pr_per_chunk = (vh + workers - 1) / workers;
        let floats_per_chunk = pr_per_chunk * vw * VISION_PATCH_DIM;
        std::thread::scope(|s| {
            for (chunk_idx, out_chunk) in out.chunks_mut(floats_per_chunk).enumerate() {
                let pr_start = chunk_idx * pr_per_chunk;
                let lut_ref = &lut;
                s.spawn(move || {
                    pack_patch_rows_f32(rgb, out_chunk, bw, pr_start, vw, lut_ref);
                });
            }
        });
    }
    out
}

/// Full end-to-end preprocessing from raw PNG/JPEG/WebP bytes to `PreparedImage`.
#[cfg(test)]
pub fn prepare_image_from_bytes(raw: &[u8]) -> Result<PreparedImage, String> {
    prepare_image_from_bytes_with_permit(raw.to_vec(), DecodePermit::acquire_until(None, &|| false).unwrap())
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
    make_room: &mut dyn FnMut() -> bool,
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
    let (w, h, rgb) = decode_image_rgb(raw).map_err(map_err)?;
    check_resolve_budget(deadline, disconnected)?;
    let plan = plan_image_grid_1214(w, h).map_err(map_err)?;
    let patch_bytes = (plan.n_vit_h as usize)
        .checked_mul(plan.n_vit_w as usize)
        .and_then(|p| p.checked_mul(VISION_PATCH_DIM))
        .and_then(|e| e.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| map_err("patch buffer size overflow".to_string()))?;
    let host_reservation = loop {
        match VisionHostReservation::try_reserve(patch_bytes) {
            Err(_) if make_room() => {}
            r => break r.map_err(map_err)?,
        }
    };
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
        raw: KeptFile::none(),
        withhold_patches: false,
        encoded: false,
        result: 0,
        _host_reservation: host_reservation,
    })
}

fn prepare_image_from_bytes_with_permit(raw: Vec<u8>, decode_permit: DecodePermit) -> Result<PreparedImage, String> {
    let (w, h, rgb) = decode_image_rgb(&raw)?;
    let plan = plan_image_grid_1214(w, h)?;
    let patch_bytes = (plan.n_vit_h as usize)
        .checked_mul(plan.n_vit_w as usize)
        .and_then(|p| p.checked_mul(VISION_PATCH_DIM))
        .and_then(|e| e.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| "patch buffer size overflow".to_string())?;
    let Ok(host_reservation) = VisionHostReservation::try_reserve(patch_bytes) else {
        // No room now: treated like an image seen before, so submit_resolving_with sees all that the request needs.
        return PreparedImage::from_grid(plan.grid(), [0; 32], None, raw);
    };
    drop(raw);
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
        raw: KeptFile::none(),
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
    fn kept_files_get_what_is_free_within_two_bounds() {
        const MIB: usize = 1 << 20;
        let limit = |held: usize, available: u64| kept_file_limit(held * MIB, Some(available << 20), 3584 << 20, MAX_KEPT_FILE_BYTES) / MIB;
        assert_eq!([limit(300, 9000), limit(300, 3684), limit(300, 3584), limit(300, 3583), limit(300, 0)], [1024, 400, 300, 299, 256]);
        assert_eq!(kept_file_limit(300 * MIB, None, 0, MAX_KEPT_FILE_BYTES), 256 * MIB, "MemAvailable unknown");
        // Requests that wait for a decoder may have more, if it is free.
        let limit = |held: usize, available: u64| kept_file_limit(held * MIB, Some(available << 20), 3584 << 20, MAX_PREPARING_BYTES) / MIB;
        assert_eq!([limit(300, 9000), limit(1500, 4000), limit(300, 3683), limit(300, 3000)], [2048, 1916, 399, 256]);
    }

    #[test]
    fn base64_values_errors_and_line_breaks() {
        const ALPHABET: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        const CHAR: &str = "invalid base64 character";
        const PAD: &str = "invalid base64 padding";
        // Every character in every place, against a value that is looked up in the alphabet.
        for c in (0..=300).filter_map(char::from_u32) {
            for at in 0..4 {
                let mut q = ['Q'; 4];
                q[at] = c;
                let s: String = q.iter().collect();
                let got = decode_base64(&s);
                let v: Option<u32> = q.iter().try_fold(0, |v, &c| ALPHABET.find(c).map(|i| v << 6 | i as u32));
                match v {
                    Some(v) => assert_eq!(got.unwrap(), v.to_be_bytes()[1..]),
                    None if c == '=' && at == 3 => assert_eq!(got.unwrap(), [0x41, 0x04]),
                    None if c == '=' && at == 2 => assert_eq!(got.unwrap_err(), PAD),
                    None if c.len_utf8() == 1 && !c.is_ascii_whitespace() => assert_eq!(got.unwrap_err(), CHAR),
                    None => assert_eq!(got.unwrap_err(), "invalid base64 length (must be multiple of 4)"),
                }
            }
        }
        // The first fault counts.
        for (s, e) in [("QQ=Q", PAD), ("QQ==QQQQ", PAD), ("QQQ=QQQQ", PAD), ("!Q=Q", CHAR), ("QQQQ!Q==", CHAR), ("QQ=!", PAD), ("QQ==QQ!Q", PAD),
                       ("", "empty base64 image data"), (" \n\t", "empty base64 image data")] {
            assert_eq!(decode_base64(s).unwrap_err(), e, "{s:?}");
        }
        // Line breaks and blanks anywhere change nothing.
        let raw: Vec<u8> = (0..1000u32).map(|i| (i * i / 7) as u8).collect();
        for n in 995..1000 {
            let mut s = String::new();
            for part in raw[..n].chunks(3) {
                let v = part.iter().fold(0u32, |v, &b| v << 8 | b as u32) << (8 * (3 - part.len()));
                (0..4).for_each(|i| s.push(if i <= part.len() { ALPHABET.as_bytes()[(v >> (18 - 6 * i)) as usize & 63] as char } else { '=' }));
            }
            let wrapped: String = s.chars().enumerate().flat_map(|(i, c)| [Some(c), [Some('\n'), Some(' '), None, None, Some('\r')][i % 5]].into_iter().flatten()).collect();
            assert_eq!(decode_base64(&s).unwrap(), raw[..n]);
            assert_eq!(decode_base64(&wrapped).unwrap(), raw[..n]);
        }
    }

    #[test]
    fn webp_media_types_and_data_urls() {
        assert!(is_supported_media_type("image/webp"));
        assert!(is_supported_media_type(" IMAGE/WEBP "));
        assert!(!is_supported_media_type("image/webp2"));
        assert!(!is_supported_media_type("image/gif"));
        let b64 = crate::tests::webp_lossless_base64();
        let raw = parse_data_image_url(&format!("data:image/webp;base64,{b64}")).expect("webp data URL");
        assert_eq!(&raw[..4], b"RIFF");
        assert_eq!(&raw[8..12], b"WEBP");
        // The rejection of an unsupported type names the formats now accepted.
        let err = parse_data_image_url(&format!("data:image/gif;base64,{b64}")).unwrap_err();
        assert_eq!(err, "unsupported image media type 'image/gif' (expected image/png, image/jpeg or image/webp)");
        assert!(parse_data_image_url("data:image/webp,notbase64").is_err());
    }

    #[test]
    fn webp_decode_lossy_lossless_alpha_and_first_frame() {
        // Lossless: exact pixels of the reference decode (fixed gradient).
        let (w, h, rgb) = decode_image_rgb(&crate::tests::webp_lossless_bytes()).expect("lossless WebP decode");
        assert_eq!((w, h, rgb.len()), (64, 48, 64 * 48 * 3));
        let px = |x: usize, y: usize| rgb[(y * 64 + x) * 3..(y * 64 + x) * 3 + 3].to_vec();
        assert_eq!(px(0, 0), vec![0, 0, 0]);
        assert_eq!(px(63, 0), vec![255, 0, 146]);
        assert_eq!(px(0, 47), vec![0, 255, 108]);
        assert_eq!(px(63, 47), vec![255, 255, 255]);
        assert_eq!(px(32, 24), vec![129, 130, 129]);

        // Lossy: dimensions and the exact pixels the reference decoder produces.
        let (wy, hy, rgby) = decode_image_rgb(&crate::tests::webp_lossy_bytes()).expect("lossy WebP decode");
        assert_eq!((wy, hy, rgby.len()), (64, 48, 64 * 48 * 3));
        let pxy = |x: usize, y: usize| rgby[(y * 64 + x) * 3..(y * 64 + x) * 3 + 3].to_vec();
        assert_eq!(pxy(0, 0), vec![4, 0, 8]);
        assert_eq!(pxy(63, 47), vec![255, 255, 251]);

        // Lossy with alpha: alpha is dropped, RGB matches the reference convert('RGB').
        let (wa, ha, rgba) = decode_image_rgb(&crate::tests::webp_alpha_bytes()).expect("alpha WebP decode");
        assert_eq!((wa, ha, rgba.len()), (48, 32, 48 * 32 * 3));
        let pxa = |x: usize, y: usize| rgba[(y * 48 + x) * 3..(y * 48 + x) * 3 + 3].to_vec();
        assert_eq!(pxa(0, 0), vec![11, 3, 6]);
        assert_eq!(pxa(47, 31), vec![234, 230, 227]);

        // Animated: frame 1 composited on the canvas, as Pillow returns it.
        let (wn, hn, rgbn) = decode_image_rgb(&crate::tests::webp_anim_bytes()).expect("animated WebP decode");
        assert_eq!((wn, hn, rgbn.len()), (40, 30, 40 * 30 * 3));
        let pxn = |x: usize, y: usize| rgbn[(y * 40 + x) * 3..(y * 40 + x) * 3 + 3].to_vec();
        assert_eq!(pxn(0, 0), vec![6, 0, 1]);
        assert_eq!(pxn(39, 29), vec![252, 251, 254]);
    }

    #[test]
    fn webp_first_frame_in_its_place_and_largest_picture() {
        // 4x4 pixels, two frames. The first is 2x2 at (2, 2) with alpha 255, 128, 0 and 255, the file names a background color.
        let raw = decode_base64("UklGRp4AAABXRUJQVlA4WAoAAAASAAAAAwAAAwAAQU5JTQYAAAAA/wD/AABBTk1GQgAAAAEAAAEAAAEAAAEAACgAAABWUDhMKgAAAC8BQAAQHyAWTEMS3YNNLJj8QQw28nsICgiK6ywvCow+kA1QpgqziP7HDkFOTUYoAAAAAAAAAAAAAwAAAwAAKAAAAFZQOEwPAAAALwPAAAAHEP2P/gciov8BAA==").unwrap();
        let mut want = vec![0u8; 48]; // what Pillow gives for it
        want[30..36].copy_from_slice(&[10, 20, 30, 40, 50, 60]);
        want[42..].copy_from_slice(&[70, 80, 90, 200, 210, 220]);
        assert_eq!(decode_image_rgb(&raw).unwrap(), (4, 4, want));
        // 32 bytes with 8000x4000 lossless pixels of one color: 123 MiB for the pixels. The code tables of a file come on top, up to
        // about 50 MiB more with those that libwebp's own encoder writes.
        let (w, h, rgb) = decode_image_rgb(&decode_base64("UklGRhgAAABXRUJQVlA4TAwAAAAvP9/nA6hIGYrT/wA=").unwrap()).unwrap();
        assert!((w, h) == (8000, 4000) && rgb.chunks_exact(3).all(|p| p == [12, 34, 56]));
        // One column more is refused before anything is decoded.
        let wider = decode_base64("UklGRhgAAABXRUJQVlA4TAwAAAAvQN/nA6hIGYrT/wA=").unwrap();
        assert!(decode_image_rgb(&wider).unwrap_err().contains("pixel count 32004000 exceeds"));
        // Alpha is not even read, because decoding it could take more memory than the picture.
        let mut alpha = crate::tests::webp_alpha_bytes();
        let want = decode_image_rgb(&alpha).unwrap();
        let at = alpha.windows(4).position(|w| w == b"ALPH").unwrap();
        alpha[at + 8] = 0xff; // a compression that does not exist
        assert_eq!(decode_image_rgb(&alpha).unwrap(), want);
    }

    #[test]
    fn webp_magic_truncation_and_content_dispatch() {
        let good = crate::tests::webp_lossless_bytes();
        assert!(is_webp_magic(&good));
        // RIFF without the WEBP four-cc is not a WebP file.
        let mut riff_only = good.clone();
        riff_only[8..12].copy_from_slice(b"WAVE");
        assert!(!is_webp_magic(&riff_only));
        assert!(decode_image_rgb(&riff_only).is_err());
        assert!(!is_webp_magic(b"RIFF"));
        assert!(!is_webp_magic(b"RIFF\x00\x00\x00\x00WEB")); // 11 bytes, one short
        // Truncated files fail cleanly (verified boundary points of the fixture).
        for cut in [56usize, 227] {
            assert!(decode_image_rgb(&good[..cut]).is_err(), "truncated at {cut}");
        }
        // The decoder dispatches on the actual bytes, not the declared media type: a PNG-labelled data URL carrying WebP
        // bytes decodes as WebP, and a WebP-labelled one carrying PNG bytes as PNG.
        let b64 = crate::tests::webp_lossless_base64();
        for mt in ["image/png", "image/jpeg", "image/webp"] {
            let raw = parse_data_image_url(&format!("data:{mt};base64,{b64}")).expect("media type valid");
            let (w, h, _) = decode_image_rgb(&raw).expect("content-based dispatch decodes WebP bytes");
            assert_eq!((w, h), (64, 48));
        }
        let png = crate::tests::tiny_valid_png_base64();
        let raw = parse_data_image_url(&format!("data:image/webp;base64,{png}")).expect("media type valid");
        let (w, h, _) = decode_image_rgb(&raw).expect("content-based dispatch decodes PNG bytes");
        assert_eq!((w, h), (2, 2));
    }

    #[test]
    fn decode_semaphore_acquire_until_honours_deadline_and_disconnect() {
        let sem = DecodeSemaphore {
            places: MAX_CONCURRENT_IMAGE_DECODES,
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
        // Without a deadline as well, and also if the client goes away during the wait.
        let t0 = Instant::now();
        let err3 = sem.acquire_until(None, &|| t0.elapsed() > Duration::from_millis(80)).unwrap_err();
        assert!(matches!(err3, DecodeWaitError::Disconnected));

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
            places: MAX_CONCURRENT_IMAGE_DECODES,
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
            places: MAX_CONCURRENT_IMAGE_DECODES,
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

    /// However many images a request has, it holds what one with 128 images and 26,214 tokens may hold: rows, pixels and files.
    #[test]
    fn a_long_conversation_holds_no_more_than_a_request_could_before() {
        let cache = FeatureCache::new(u64::MAX, 0, false, Box::new(|| None));
        cache.activate(b"w");
        // Images that the server has seen, with rows or without. Their files can be anything, because nothing is decoded here.
        let file = |h: u32, w: u32, rows: bool, i: usize| {
            let raw = format!("{h} {w} {rows} {i}").into_bytes();
            let grid = Grid { n_vit_h: h * 3, n_vit_w: w * 3, n_llm_h: h, n_llm_w: w, span_tokens: num_image_tokens(h, w) };
            let rows = rows.then(|| FeatureBuf::zeroed(grid.span_tokens as usize * FEATURE_DIM).unwrap());
            cache.admit(cache.source_id(&raw), grid, rows);
            crate::tests::to_base64(&raw)
        };
        let holds = |i: &PreparedImage| i.features.is_some() || !i.raw.bytes.is_empty() || !i.patches_f32.is_empty();
        // 1,024 small images, 60 of full HD, and both kinds in turns.
        for (n, shapes, last) in [(1024, [(13, 13); 2], 128), (60, [(23, 41); 2], 27), (300, [(13, 13), (23, 41)], 44)] {
            for rows in [[false; 2], [n == 60; 2], [false, n == 60]] {
                let files: Vec<_> = (0..n).map(|i| file(shapes[i % 2].0, shapes[i % 2].1, rows[usize::from(i >= n / 2)], i)).collect();
                let files: Vec<_> = files.iter().map(String::as_str).collect();
                let images = prepare_images(&files, &cache, &Preparing::new(&|| false, 0)).unwrap();
                let ids: Vec<_> = files.iter().map(|f| cache.source_id(&decode_base64(f).unwrap())).collect();
                assert_eq!(images.iter().map(|i| i.source_id).collect::<Vec<_>>(), ids, "same order");
                let first = images.iter().position(holds).unwrap();
                assert!(images[first..].iter().all(holds) && n - first == last, "{n}: from {first}");
                assert!(new_can_fit(images[first..].iter()).is_ok() && new_can_fit(images[first - 1..].iter()).is_err());
            }
        }
        // An error comes with the place of the image.
        let bad = [file(13, 13, false, 0), "AAAA".to_string(), file(13, 13, false, 1)];
        let bad: Vec<_> = bad.iter().map(String::as_str).collect();
        assert_eq!(prepare_images(&bad, &cache, &Preparing::new(&|| false, 0)).unwrap_err().0, 1);
    }

    #[test]
    fn duplicate_files_fall_back_when_kept_bytes_are_full() {
        // Exercise the global reservation limit without disturbing parallel tests.
        if std::env::var_os("OWN_TEST_PROCESS").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "vision::tests::duplicate_files_fall_back_when_kept_bytes_are_full"])
                .env("OWN_TEST_PROCESS", "1")
                .output().unwrap();
            assert!(out.status.success(), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            return;
        }
        let cache = FeatureCache::new(0, 0, false, Box::new(|| None));
        cache.activate_engine(b"fixture", true);
        let file = crate::tests::tiny_valid_png_base64();
        let bytes = decode_base64(&file).unwrap().len();
        let request = Preparing::new(&|| false, 0);
        for remaining in [0, bytes] {
            let held = count_kept(MAX_KEPT_FILE_BYTES - remaining);
            let images = prepare_images(&[file.as_str(); 3], &cache, &request).unwrap();
            assert!(images.iter().all(|img| !img.patches_f32.is_empty() && img.raw.bytes.is_empty()));
            drop(images);
            drop(held);
            assert_eq!(kept_file_bytes(), 0);
        }
        let cancelled = Preparing::new(&|| true, 0);
        assert!(prepare_images(&[file.as_str(); 2], &cache, &cancelled).is_err());
        assert_eq!(kept_file_bytes(), 0);
    }

    #[test]
    fn sync_cold_duplicates_submit_once_with_pixels() {
        let cache = FeatureCache::new(0, 0, false, Box::new(|| None));
        cache.activate(b"fixture");
        let file = crate::tests::tiny_valid_png_base64();
        let request = Preparing::new(&|| false, 0);
        let images = prepare_images(&[file.as_str(); 2], &cache, &request).unwrap();
        let mut attempts = 0;
        let result = submit_resolving(&cache, vec![1], images, |prompt, mut images| {
            attempts += 1;
            assert!(!images[0].patches_f32.is_empty());
            assert_eq!(images[0].patches_f32, images[1].patches_f32);
            for img in &mut images {
                img.result = ffi::DS41_IMAGE_ENCODED;
            }
            (ffi::DS41_OK, (), prompt, images)
        });
        assert_eq!(result, Ok(()));
        assert_eq!(attempts, 1);
        assert_eq!(cache.counters.late_decodes.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn defer_only_exact_cold_repeats() {
        let a = crate::tests::tiny_valid_png_base64();
        let b = crate::tests::png_base64(1, 1, &[0, 22, 55, 77]);
        assert_ne!(a, b);
        let request = Preparing::new(&|| false, 0);
        for (active, verify) in [(true, false), (true, true), (false, false)] {
            let cache = FeatureCache::new(0, 0, verify, Box::new(|| None));
            if active {
                cache.activate_engine(b"fixture", true);
            }
            let images = prepare_images(&[&a, &b, &a, &b], &cache, &request).unwrap();
            assert_eq!(images.len(), 4);
            for (i, img) in images.iter().enumerate() {
                // Preparation walks backwards. Each file is decoded at its last position.
                let deferred = active && !verify && i < 2;
                assert_eq!(img.patches_f32.is_empty(), deferred);
                assert_eq!(!img.raw.bytes.is_empty(), deferred);
                assert_eq!(img.grid(), images[i % 2].grid());
                assert_eq!(img.source_id, images[i % 2].source_id);
            }
            if active && !verify {
                let mut jobs = 0;
                let result = submit_resolving_with(
                    &cache, vec![1], images, None, &|| false,
                    Some(&mut |input| {
                        jobs += 1;
                        Ok(input.rows)
                    }),
                    |prompt, mut images| {
                        let mut rc = ffi::DS41_OK;
                        for img in &mut images {
                            if img.features.is_some() {
                                img.result = ffi::DS41_IMAGE_CACHED;
                            } else {
                                img.result = ffi::DS41_IMAGE_NEEDED;
                                rc = ffi::DS41_ERR_IMAGE_DATA;
                            }
                        }
                        (rc, (), prompt, images)
                    },
                );
                assert_eq!(result, Ok(()));
                assert_eq!(jobs, 2);
                assert_eq!(cache.counters.late_decodes.load(Ordering::Relaxed), 0);
            }
        }
    }

    #[test]
    fn reuse_completed_rows_only_for_matching_images_in_one_submission() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Case { Repeat, Deferred, ShrinkingPrefix, Verify, Inactive, UnknownId, DifferentGrid }
        use Case::*;

        for case in [Repeat, Deferred, ShrinkingPrefix, Verify, Inactive, UnknownId, DifferentGrid] {
            let cache = FeatureCache::new(0, 0, case == Verify, Box::new(|| None));
            if case != Inactive {
                cache.activate(b"fixture");
            }
            let raw = decode_base64(&crate::tests::tiny_valid_png_base64()).unwrap();
            let mut images = Vec::new();
            for (i, id) in [1u8, 2, 1, 2].into_iter().enumerate() {
                let mut img = prepare_image_from_bytes(&raw).unwrap();
                img.source_id = if case == UnknownId { [0; 32] } else { [id; 32] };
                if case == DifferentGrid && i >= 2 {
                    img.span_tokens += 1;
                }
                if case == Deferred && i >= 2 {
                    img = PreparedImage::from_grid(img.grid(), img.source_id, None, raw.clone()).unwrap();
                }
                img.span_start = i as _;
                images.push(img);
            }
            let reuse = matches!(case, Repeat | Deferred | ShrinkingPrefix);
            let mut jobs = 0;
            let mut pass = 0;
            let result = submit_resolving_with(
                &cache, vec![1], images, None, &|| false,
                Some(&mut |mut input| {
                    jobs += 1;
                    input.rows.as_mut_slice()[0] = jobs;
                    Ok(input.rows)
                }),
                |prompt, mut images| {
                    pass += 1;
                    let mut rc = ffi::DS41_OK;
                    for (i, img) in images.iter_mut().enumerate() {
                        assert_eq!(img.span_start as usize, i);
                        if let Some(rows) = &img.features {
                            let expected = if reuse { i % 2 + 1 } else { i + 1 };
                            assert_eq!(rows.as_slice()[0] as usize, expected, "{case:?}");
                            assert!(img.patches_f32.is_empty() && img.raw.bytes.is_empty());
                            img.result = ffi::DS41_IMAGE_CACHED;
                        } else if case == ShrinkingPrefix && pass == 1 && i < 2 {
                            img.result = ffi::DS41_IMAGE_SKIPPED;
                        } else {
                            img.result = ffi::DS41_IMAGE_NEEDED;
                            rc = ffi::DS41_ERR_IMAGE_DATA;
                        }
                    }
                    (rc, (), prompt, images)
                },
            );
            assert_eq!(result, Ok(()), "{case:?}");
            assert_eq!(jobs, if reuse { 2 } else { 4 }, "{case:?}");
            assert_eq!(cache.counters.cached.load(Ordering::Relaxed), if reuse { 2 } else { 0 });
        }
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
            raw: KeptFile::new(vec![0u8; 16]).unwrap(), // intentionally invalid image bytes: must NOT be decoded once expired/disconnected!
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
    fn cmyk_jpeg_is_named_in_the_error() {
        // The start of a JPEG as Pillow writes it in CMYK (320x200): Adobe segment, one quantization table, frame header.
        let mut jpg = vec![0xFF, 0xD8, 0xFF, 0xEE, 0, 14];
        jpg.extend_from_slice(b"Adobe\0d\0\0\0\0\0"); // transform 0: CMYK
        jpg.extend_from_slice(&[0xFF, 0xDB, 0, 67, 0]);
        jpg.extend_from_slice(&[1; 64]);
        let frame = jpg.len();
        jpg.extend_from_slice(&[0xFF, 0xFF, 0xC0, 0, 20, 8, 0, 200, 1, 64, 4]);
        jpg.extend_from_slice(&[b'C', 0x11, 0, b'M', 0x11, 0, b'Y', 0x11, 0, b'K', 0x11, 0]);
        assert_eq!(jpeg_channels(&jpg), Some(4));
        assert!(decode_image_rgb(&jpg).unwrap_err().contains("CMYK"));
        for cut in 0..jpg.len() {
            assert!(!matches!(jpeg_channels(&jpg[..cut]), Some(n) if n != 4), "cut at {cut}");
            assert!(decode_image_rgb(&jpg[..cut]).is_err());
        }
        jpg.truncate(frame); // without a frame header the old message stays
        assert_eq!(jpeg_channels(&jpg), None);
        assert_eq!(decode_image_rgb(&jpg).unwrap_err(), "failed to parse PNG/JPEG header");
        assert_eq!(jpeg_channels(&[0xFF, 0xD8, 0xFF, 0xE0, 0, 0]), None); // a length of 0 cannot keep the loop in place
        assert_eq!(jpeg_channels(b"\x89PNG\r\n\x1a\n"), None);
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
            decode_image_rgb(&jpg).is_err(),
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
            let (w, h, rgb) = decode_image_rgb(&png_pal).expect("paletted PNG decode");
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
        let (w, h, rgb) = decode_image_rgb(&png_many).expect("50k fixed-block PNG decode");
        let elapsed = t0.elapsed();
        assert_eq!((w, h), (1, 1));
        assert_eq!(rgb, vec![12, 34, 56]);
        assert!(
            elapsed < Duration::from_millis(500),
            "#33 50k empty fixed-Huffman blocks took {elapsed:?} (fixed table not reused)"
        );
    }

    #[test]
    fn ffi_ref_marks_verify_only_for_cached_images() {
        let grid = Grid { n_vit_h: 6, n_vit_w: 6, n_llm_h: 2, n_llm_w: 2, span_tokens: 7 };
        let mut uncached = PreparedImage::from_grid(grid, [1u8; 32], None, Vec::new()).unwrap();
        assert_eq!(uncached.ffi_ref(true).flags & ffi::DS41_IMAGE_FLAG_VERIFY, 0);
        assert_eq!(uncached.ffi_ref(false).flags & ffi::DS41_IMAGE_FLAG_VERIFY, 0);

        let feat = Arc::new(FeatureBuf::zeroed(7 * 5120).unwrap());
        let mut cached = PreparedImage::from_grid(grid, [2u8; 32], Some(feat), Vec::new()).unwrap();
        assert_ne!(cached.ffi_ref(true).flags & ffi::DS41_IMAGE_FLAG_VERIFY, 0);
        assert_eq!(cached.ffi_ref(false).flags & ffi::DS41_IMAGE_FLAG_VERIFY, 0);
    }

    fn pil_resize_bicubic_rgb_scalar_ref(
        src: &[u8],
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
    ) -> Vec<u8> {
        if src_w == dst_w && src_h == dst_h {
            return src.to_vec();
        }
        let sw = src_w as usize;
        let sh = src_h as usize;
        let dw = dst_w as usize;
        let dh = dst_h as usize;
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
                    let (mut s0, mut s1, mut s2) = (0.0f64, 0.0f64, 0.0f64);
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
        let cy = pil_precompute_bicubic_coeffs(src_h, dst_h);
        let mut out = vec![0u8; dh * dw * 3];
        let row_stride = dw * 3;
        for yy in 0..dh {
            let (ymin, count) = cy.bounds[yy];
            let k = &cy.kk[yy * cy.ksize..yy * cy.ksize + count];
            let dst_row = &mut out[yy * row_stride..(yy + 1) * row_stride];
            for xx in 0..dw {
                let c_off = xx * 3;
                let (mut s0, mut s1, mut s2) = (0.0f64, 0.0f64, 0.0f64);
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

    #[test]
    fn parallel_bicubic_resize_and_patch_pack_are_zero_ulp_identical() {
        let cases = [
            (17u32, 13u32, 5u32, 7u32),
            (300, 200, 900, 600),
            (1024, 1200, 1024, 600),
            (1200, 1024, 600, 1024),
            (1920, 1080, 1344, 756),
        ];
        for (sw, sh, dw, dh) in cases {
            let mut src = vec![0u8; (sw as usize) * (sh as usize) * 3];
            for (i, b) in src.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(37).wrapping_add(i >> 7)) & 0xFF) as u8;
            }
            let got = pil_resize_bicubic_rgb(&src, sw, sh, dw, dh);
            let want = pil_resize_bicubic_rgb_scalar_ref(&src, sw, sh, dw, dh);
            assert_eq!(got, want, "bicubic resize must be 0-LSB identical for {sw}x{sh}->{dw}x{dh}");
        }

        // Verify pack_patches_f32 bit-for-bit equality (f32::to_bits) on parallel grid (>= 512 patches).
        let (vh, vw) = (32u32, 32u32);
        let (bw, bh) = (vw * VISION_PATCH_SIZE, vh * VISION_PATCH_SIZE);
        let mut rgb = vec![0u8; (bw as usize) * (bh as usize) * 3];
        for (i, b) in rgb.iter_mut().enumerate() {
            *b = (i % 256) as u8;
        }
        let got = pack_patches_f32(&rgb, bw, bh, vh, vw);
        let p = VISION_PATCH_SIZE as usize;
        for pr in 0..(vh as usize) {
            for pc in 0..(vw as usize) {
                let patch_base = (pr * (vw as usize) + pc) * VISION_PATCH_DIM;
                for ch in 0..3usize {
                    let ch_base = patch_base + ch * p * p;
                    for py in 0..p {
                        let y = pr * p + py;
                        for px in 0..p {
                            let x = pc * p + px;
                            let pix = rgb[(y * (bw as usize) + x) * 3 + ch] as f32;
                            let ref_val = (pix / 255.0 - 0.5) / 0.5;
                            assert_eq!(got[ch_base + py * p + px].to_bits(), ref_val.to_bits());
                        }
                    }
                }
            }
        }
    }
}
