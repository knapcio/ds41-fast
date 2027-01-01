//! RAM cache of final image features (the [span_tokens, 5120] BF16 rows the ViT and aligner
//! produce), so a screenshot that an agent sends again is neither decoded nor encoded again.
//!
//! - Key: SHA-256 over the preprocessing version, the vision weights identity and the source bytes.
//! - Value: the exact rows the engine copied out after encoding, plus the grid.
//! - Bounded by `DS41_VISION_CACHE_MIB` (default 256, 0 = off) and by memory pressure: features
//!   only use MemAvailable above `DS41_VISION_CACHE_RESERVE_MIB` (default `DS41_MIN_FREE_MIB` +
//!   1024). A background thread trims every 2 s, so the cache also shrinks when text load grows.
//! - Buffers are mmap'd, so eviction returns the pages to the kernel at once.
//! - An entry outlives its features: the grid alone lets a request refer to an image that lies
//!   inside a reused prefix without decoding it (DS41_ERR_IMAGE_DATA asks for the pixels if not).
//!
//! The content-keyed feature cache and "resolve pixels only after the restart point is known" follow
//! dsgb10 (Jason, @jasonchen18616; commits 4d6db7a, 69d981c, 2a4ff29; MIT). Independent implementation.

use crate::sha256;
use std::collections::HashMap;
use std::os::raw::{c_int, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

pub type SourceId = [u8; 32];

/// Change this whenever decode, resize, padding or patch packing in vision.rs can change a pixel.
const PREPROCESS_VERSION: &[u8] = b"ds41-vision-1214/stb+pil-bicubic/v1\0";
pub const FEATURE_DIM: usize = 5120;
const MAX_ENTRIES: usize = 4096;
const TRIM_INTERVAL: Duration = Duration::from_secs(2);
const MIB: u64 = 1024 * 1024;

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
}
const PROT_READ_WRITE: c_int = 0x1 | 0x2;
const MAP_PRIVATE: c_int = 0x2;
#[cfg(target_os = "macos")]
const MAP_ANON: c_int = 0x1000;
#[cfg(not(target_os = "macos"))]
const MAP_ANON: c_int = 0x20;

/// Anonymous mapping of u16 (BF16 bits), zero-filled.
pub struct FeatureBuf {
    ptr: *mut u16,
    elems: usize,
}

unsafe impl Send for FeatureBuf {}
unsafe impl Sync for FeatureBuf {}

impl FeatureBuf {
    pub fn zeroed(elems: usize) -> Option<Self> {
        if elems == 0 {
            return None;
        }
        let bytes = elems.checked_mul(2)?;
        let p = unsafe { mmap(std::ptr::null_mut(), bytes, PROT_READ_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0) };
        (p as isize != -1 && !p.is_null()).then_some(Self { ptr: p.cast(), elems })
    }
    pub fn as_ptr(&self) -> *const u16 {
        self.ptr
    }
    pub fn as_mut_ptr(&mut self) -> *mut u16 {
        self.ptr
    }
    pub fn as_mut_slice(&mut self) -> &mut [u16] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.elems) }
    }
    pub fn bytes(&self) -> u64 {
        self.elems as u64 * 2
    }
    #[cfg(test)]
    pub fn as_slice(&self) -> &[u16] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.elems) }
    }
}

impl Drop for FeatureBuf {
    fn drop(&mut self) {
        unsafe { munmap(self.ptr.cast(), self.elems * 2) };
    }
}

impl std::fmt::Debug for FeatureBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FeatureBuf({} B)", self.bytes())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub n_vit_h: u32,
    pub n_vit_w: u32,
    pub n_llm_h: u32,
    pub n_llm_w: u32,
    pub span_tokens: u32,
}

pub enum Lookup {
    /// Never part of an admitted request: decode now.
    Unknown,
    /// Admitted before, features not held.
    Known(Grid),
    Hit(Grid, Arc<FeatureBuf>),
}

struct Entry {
    grid: Grid,
    features: Option<Arc<FeatureBuf>>,
    used: u64,
}

#[derive(Default)]
struct Inner {
    entries: HashMap<SourceId, Entry>,
    bytes: u64,
    clock: u64,
}

impl Inner {
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }
    /// Drop least recently used features until at most `target` bytes are held.
    fn evict_to(&mut self, target: u64) -> u64 {
        let mut n = 0;
        while self.bytes > target {
            let Some(e) = self.entries.values_mut().filter(|e| e.features.is_some()).min_by_key(|e| e.used) else {
                break;
            };
            self.bytes -= e.features.take().map_or(0, |f| f.bytes());
            n += 1;
        }
        n
    }
}

type MemProbe = Box<dyn Fn() -> Option<u64> + Send + Sync>;

#[derive(Default)]
pub struct Counters {
    pub skipped: AtomicU64,
    pub cached: AtomicU64,
    pub encoded: AtomicU64,
    pub evicted: AtomicU64,
    pub late_decodes: AtomicU64,
}

pub struct FeatureCache {
    cap: u64,
    reserve: u64,
    verify: bool,
    engine: OnceLock<VisionEngine>,
    available: MemProbe,
    inner: Mutex<Inner>,
    pub counters: Counters,
}

struct VisionEngine {
    weights_id: Vec<u8>,
    vision_async: bool,
}

fn env_mib(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// /proc/meminfo MemAvailable in bytes (None where it does not exist).
pub fn mem_available() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

/// DS41_MIN_FREE_MIB in bytes.
pub fn min_free_bytes() -> u64 {
    resolve_min_free_mib(crate::env_u32("DS41_MIN_FREE_MIB", 0).into()) * MIB
}

/// The floor that the engine uses (`resolve_min_free_ram_mib` in ds41_config.h): 0 = default, never below 3 GiB.
fn resolve_min_free_mib(configured: u64) -> u64 {
    if configured == 0 { 8192 } else { configured.max(3072) }
}

pub fn global() -> &'static FeatureCache {
    static CACHE: OnceLock<FeatureCache> = OnceLock::new();
    CACHE.get_or_init(|| {
        FeatureCache::new(
            env_mib("DS41_VISION_CACHE_MIB", 256).min(4096) * MIB,
            env_mib("DS41_VISION_CACHE_RESERVE_MIB", min_free_bytes() / MIB + 1024) * MIB,
            env_mib("DS41_VISION_CACHE_VERIFY", 0) != 0,
            Box::new(mem_available),
        )
    })
}

/// Turn the global cache on (rank 0, --vision, library with ds41_engine_submit_images) and start
/// its pressure trimmer.
pub fn activate_global(weights_id: &[u8], vision_async: bool) {
    let c = global();
    c.activate_engine(weights_id, vision_async);
    eprintln!(
        "ds41-serve vision feature cache: cap={} MiB, keeps MemAvailable >= {} MiB, verify={}",
        c.cap / MIB, c.reserve / MIB, u8::from(c.verify)
    );
    if c.cap > 0 {
        let _ = std::thread::Builder::new().name("ds41-vision-cache".to_string()).spawn(|| loop {
            std::thread::sleep(TRIM_INTERVAL);
            global().trim();
        });
    }
}

impl FeatureCache {
    pub fn new(cap: u64, reserve: u64, verify: bool, available: MemProbe) -> Self {
        Self {
            cap,
            reserve,
            verify,
            engine: OnceLock::new(),
            available,
            inner: Mutex::new(Inner::default()),
            counters: Counters::default(),
        }
    }

    #[cfg(test)]
    pub fn activate(&self, weights_id: &[u8]) {
        self.activate_engine(weights_id, false);
    }
    /// Publish the weights identity and encoder capability together (one engine per process).
    pub fn activate_engine(&self, weights_id: &[u8], vision_async: bool) {
        self.engine.get_or_init(|| VisionEngine { weights_id: weights_id.to_vec(), vision_async });
    }
    pub fn is_active(&self) -> bool {
        self.engine.get().is_some()
    }
    pub fn can_defer_duplicates(&self) -> bool {
        !self.verify && self.engine.get().is_some_and(|engine| engine.vision_async)
    }
    pub fn verify(&self) -> bool {
        self.verify
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn source_id(&self, raw: &[u8]) -> SourceId {
        let w: &[u8] = self.engine.get().map_or(&[], |engine| engine.weights_id.as_slice());
        sha256::digest(&[PREPROCESS_VERSION, &(w.len() as u64).to_le_bytes(), w, raw])
    }

    /// Feature bytes the cache may hold now: what it holds plus MemAvailable above the reserve.
    fn target(&self, held: u64) -> u64 {
        match (self.available)() {
            Some(avail) => (held + avail).saturating_sub(self.reserve).min(self.cap),
            None => self.cap,
        }
    }

    pub fn lookup(&self, id: &SourceId) -> Lookup {
        let mut g = self.lock();
        let now = g.tick();
        match g.entries.get_mut(id) {
            None => Lookup::Unknown,
            Some(e) => {
                e.used = now;
                match &e.features {
                    Some(f) => Lookup::Hit(e.grid, Arc::clone(f)),
                    None => Lookup::Known(e.grid),
                }
            }
        }
    }

    /// Host buffer for the engine to copy `span_tokens` rows into; None if they would not be kept.
    pub fn output_buffer(&self, span_tokens: u32) -> Option<FeatureBuf> {
        let elems = span_tokens as usize * FEATURE_DIM;
        let need = elems as u64 * 2;
        if !self.is_active() || need > self.cap {
            return None;
        }
        let held = self.lock().bytes;
        (need <= self.target(held)).then(|| FeatureBuf::zeroed(elems)).flatten()
    }

    /// Record an image of an admitted request; `features` are the rows the engine returned.
    pub fn admit(&self, id: SourceId, grid: Grid, features: Option<FeatureBuf>) {
        self.admit_shared(id, grid, features.map(Arc::new));
    }

    /// `admit` for rows that a request still uses.
    pub fn admit_shared(&self, id: SourceId, grid: Grid, features: Option<Arc<FeatureBuf>>) {
        if !self.is_active() {
            return;
        }
        let mut g = self.lock();
        let now = g.tick();
        if !g.entries.contains_key(&id) && g.entries.len() >= MAX_ENTRIES {
            if let Some(old) = g.entries.iter().min_by_key(|(_, e)| e.used).map(|(k, _)| *k) {
                if let Some(f) = g.entries.remove(&old).and_then(|e| e.features) {
                    g.bytes -= f.bytes();
                }
            }
        }
        let e = g.entries.entry(id).or_insert(Entry { grid, features: None, used: now });
        e.used = now;
        let Some(f) = features.filter(|_| e.features.is_none()) else { return };
        let need = f.bytes();
        // The buffer is already resident, so MemAvailable does not count it any more.
        let target = self.target(g.bytes + need);
        if need > target {
            return;
        }
        let n = g.evict_to(target - need);
        g.bytes += need;
        if let Some(e) = g.entries.get_mut(&id) {
            e.features = Some(f);
        }
        drop(g);
        self.counters.evicted.fetch_add(n, Ordering::Relaxed);
    }

    /// Shrink to what memory pressure allows now.
    pub fn trim(&self) {
        let mut g = self.lock();
        if g.bytes == 0 {
            return;
        }
        let target = self.target(g.bytes);
        let n = g.evict_to(target);
        drop(g);
        self.counters.evicted.fetch_add(n, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub fn forget_all(&self) {
        *self.lock() = Inner::default();
    }

    #[cfg(test)]
    pub fn held_bytes(&self) -> u64 {
        self.lock().bytes
    }

    pub fn prometheus(&self) -> String {
        let (bytes, images) = {
            let g = self.lock();
            (g.bytes, g.entries.values().filter(|e| e.features.is_some()).count())
        };
        let c = &self.counters;
        let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
        format!(
            "# TYPE ds41_vision_images_total counter\n\
             ds41_vision_images_total{{result=\"skipped\"}} {}\n\
             ds41_vision_images_total{{result=\"cached\"}} {}\n\
             ds41_vision_images_total{{result=\"encoded\"}} {}\n\
             # TYPE ds41_vision_late_decodes_total counter\nds41_vision_late_decodes_total {}\n\
             # TYPE ds41_vision_cache_evictions_total counter\nds41_vision_cache_evictions_total {}\n\
             # TYPE ds41_vision_cache_bytes gauge\nds41_vision_cache_bytes {}\n\
             # TYPE ds41_vision_cache_images gauge\nds41_vision_cache_images {}\n",
            get(&c.skipped), get(&c.cached), get(&c.encoded), get(&c.late_decodes), get(&c.evicted), bytes, images
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROW: u64 = FEATURE_DIM as u64 * 2;
    fn grid(span: u32) -> Grid {
        Grid { n_vit_h: 39, n_vit_w: 39, n_llm_h: 13, n_llm_w: 13, span_tokens: span }
    }
    fn filled(c: &FeatureCache, span: u32, v: u16) -> Option<FeatureBuf> {
        let mut b = c.output_buffer(span)?;
        unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr(), span as usize * FEATURE_DIM) }.fill(v);
        Some(b)
    }
    fn cache(cap: u64, reserve: u64, avail: &Arc<AtomicU64>) -> FeatureCache {
        let a = Arc::clone(avail);
        let c = FeatureCache::new(cap, reserve, false, Box::new(move || Some(a.load(Ordering::Relaxed))));
        c.activate(b"w1");
        c
    }

    #[test]
    fn vision_cache_keeps_exact_bytes_and_evicts_lru() {
        let avail = Arc::new(AtomicU64::new(1 << 40));
        let c = cache(30 * ROW, 0, &avail);
        let ids: Vec<SourceId> = (0..4u8).map(|i| c.source_id(&[i])).collect();
        assert!(matches!(c.lookup(&ids[0]), Lookup::Unknown));
        for i in 0..3 {
            c.admit(ids[i], grid(10), filled(&c, 10, i as u16 + 1));
        }
        assert_eq!(c.held_bytes(), 30 * ROW);
        match c.lookup(&ids[0]) {
            Lookup::Hit(g, f) => {
                assert_eq!(g, grid(10));
                assert!(f.as_slice().iter().all(|&v| v == 1) && f.bytes() == 10 * ROW);
            }
            _ => panic!("expected a hit"),
        }
        c.admit(ids[3], grid(10), filled(&c, 10, 4)); // evicts 1, the least recently used
        assert!(matches!(c.lookup(&ids[1]), Lookup::Known(g) if g == grid(10)));
        assert!(matches!(c.lookup(&ids[0]), Lookup::Hit(..)));
        assert_eq!(c.held_bytes(), 30 * ROW);
        assert!(c.output_buffer(31).is_none(), "larger than the cap");
    }

    #[test]
    fn vision_cache_follows_memory_pressure() {
        let avail = Arc::new(AtomicU64::new(100 * ROW));
        let c = cache(50 * ROW, 60 * ROW, &avail);
        let ids: Vec<SourceId> = (0..4u8).map(|i| c.source_id(&[i])).collect();
        for (i, id) in ids.iter().enumerate() {
            c.admit(*id, grid(10), filled(&c, 10, i as u16));
            avail.fetch_sub(10 * ROW, Ordering::Relaxed);
        }
        assert_eq!(c.held_bytes(), 40 * ROW);
        c.trim();
        assert_eq!(c.held_bytes(), 40 * ROW, "exactly at the reserve");
        avail.store(45 * ROW, Ordering::Relaxed); // 15 rows short: drop two images
        c.trim();
        assert_eq!(c.held_bytes(), 20 * ROW);
        avail.store(10 * ROW, Ordering::Relaxed);
        c.trim();
        assert_eq!(c.held_bytes(), 0);
        assert!(c.output_buffer(1).is_none(), "off under pressure");
        assert!(matches!(c.lookup(&ids[3]), Lookup::Known(_)));
        let off = cache(0, 0, &avail);
        assert!(off.output_buffer(1).is_none());
    }

    #[test]
    fn the_memory_floor_is_that_of_the_engine() {
        let engine = include_str!("../../include/ds41_config.h");
        assert!(engine.contains("kHardMinFreeRamMiB = 8192;") && engine.contains("kMinAllowedFreeRamMiB = 3072;"));
        for (set, used) in [(0, 8192), (1, 3072), (3071, 3072), (3072, 3072), (3584, 3584), (9000, 9000)] {
            assert_eq!(resolve_min_free_mib(set), used, "DS41_MIN_FREE_MIB={set}");
        }
    }

    #[test]
    fn vision_cache_key_covers_source_and_weights() {
        let avail = Arc::new(AtomicU64::new(1 << 40));
        let a = cache(ROW, 0, &avail);
        let b = FeatureCache::new(ROW, 0, false, Box::new(|| None));
        b.activate(b"w2");
        assert_eq!(a.source_id(b"x"), a.source_id(b"x"));
        assert_ne!(a.source_id(b"x"), a.source_id(b"y"));
        assert_ne!(a.source_id(b"x"), b.source_id(b"x"));
        assert!(a.source_id(b"").iter().any(|&v| v != 0));
    }
}
