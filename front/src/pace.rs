//! Paced delivery of committed tokens while a long prompt is waiting for its first token.
//!
//! The engine commits tokens in bursts. While a long prefill runs, it commits few, so a stream that
//! sent everything at once would then stall. With `DS41_PREFILL_SLICE=1` each streaming handler keeps
//! the tokens it has received in a FIFO and releases them evenly, and the driver tells the engine how
//! long those reserves last. When no long prompt is waiting, batches pass straight through.
//!
//! The FIFO sits before detokenization, so the stop filter, tool-call streaming and finish handling
//! see the same token sequence as without pacing, only in different batches.

use crate::{ffi, StepBatch, StepResult};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A reserve above about four tokens is spread over this horizon instead of the slowest cadence.
const SPREAD_US: u64 = 1_000_000;
const MIN_INTERVAL_US: u64 = 5_000;
/// Safety valve, far above any reserve a prefill can build.
const MAX_HELD: usize = 256;
/// Non-streaming requests show no cadence; they keep about one decode step per prefill chunk.
const HIDDEN_GAP_US: u64 = 1_100_000;

/// Shared by the driver and all handlers.
pub struct Hub {
    epoch: Instant,
    enabled: bool,
    gap_us: u64,
    min_rows: usize,
    /// Admitted long prompts that have not produced a token yet.
    waiting: AtomicU32,
}

impl Hub {
    pub fn new(enabled: bool, gap_ms: u64, min_rows: usize) -> Arc<Self> {
        Arc::new(Self {
            // Never hand out 0: it means "nothing released yet".
            epoch: Instant::now() - Duration::from_micros(1),
            enabled,
            gap_us: gap_ms.clamp(60, 5_000) * 1_000,
            min_rows,
            waiting: AtomicU32::new(0),
        })
    }

    fn is_ascii_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
    }

    fn trim_ascii(s: &str) -> &str {
        let bytes = s.as_bytes();
        let mut lo = 0usize;
        let mut hi = bytes.len();
        while lo < hi && Self::is_ascii_ws(bytes[lo]) {
            lo += 1;
        }
        while hi > lo && Self::is_ascii_ws(bytes[hi - 1]) {
            hi -= 1;
        }
        &s[lo..hi]
    }

    /// Parses a base-0 signed integer string (decimal, `0x`/`0X` hex, or `0` octal) after trimming
    /// ASCII whitespace, matching C++ `ds41::prefill_slice::parse_int_trimmed` (`strtol(..., 0)`):
    /// rejects double signs (`++1`, `0x+1`) and saturates on signed 64-bit overflow.
    fn parse_base0_i64(raw: &str) -> Option<i64> {
        let s = Self::trim_ascii(raw);
        if s.is_empty() {
            return None;
        }
        let (neg, body) = if let Some(rest) = s.strip_prefix('-') {
            (true, rest)
        } else if let Some(rest) = s.strip_prefix('+') {
            (false, rest)
        } else {
            (false, s)
        };
        if body.is_empty() {
            return None;
        }
        let (radix, digits): (u32, &str) =
            if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
                if hex.is_empty() {
                    return None;
                }
                (16, hex)
            } else if body.len() > 1 && body.starts_with('0') {
                (8, &body[1..])
            } else {
                (10, body)
            };
        let mut acc: u64 = 0;
        let mut overflow = false;
        let limit: u64 = if neg { i64::MAX as u64 + 1 } else { i64::MAX as u64 };
        for b in digits.bytes() {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => return None,
            };
            if d >= radix {
                return None;
            }
            if !overflow {
                match acc.checked_mul(u64::from(radix)).and_then(|v| v.checked_add(u64::from(d))) {
                    Some(v) if v <= limit => acc = v,
                    _ => overflow = true,
                }
            }
        }
        if overflow {
            return Some(if neg { i64::MIN } else { i64::MAX });
        }
        if neg {
            Some(if acc == i64::MAX as u64 + 1 { i64::MIN } else { -(acc as i64) })
        } else {
            Some(acc as i64)
        }
    }

    fn resolve_env_i64(
        get_os: &mut impl FnMut(&str) -> Option<std::ffi::OsString>, name: &str, def: i64, lo: i64, hi: i64,
    ) -> i64 {
        match get_os(name).and_then(|v| v.to_str().and_then(Self::parse_base0_i64)) {
            Some(v) => v.clamp(lo, hi),
            None => def,
        }
    }

    /// Resolves whether stream pacing is enabled from an OS-string env lookup (preserving
    /// non-UTF-8 presence on Unix to match C++ `getenv()`):
    /// `DS41_STREAM_PACE` overrides when valid (malformed falls back as in v0.8.0); otherwise
    /// follows `DS41_PREFILL_SLICE` when present and non-blank (malformed/non-UTF-8 parses as 0),
    /// falling back to `DS41_PREFILL_SLICE_ADAPTIVE` (default `1` since v0.11.0).
    fn resolve_enabled_os(mut get_os: impl FnMut(&str) -> Option<std::ffi::OsString>) -> bool {
        let is_nonblank_os = |v: &std::ffi::OsStr| match v.to_str() {
            Some(s) => !Self::trim_ascii(s).is_empty(),
            None => !v.is_empty(), // non-UTF-8 bytes are nonblank malformed values in C++ getenv()
        };
        if let Some(v) = get_os("DS41_STREAM_PACE").and_then(|v| v.to_str().and_then(Self::parse_base0_i64)) {
            return v.clamp(0, 1) != 0;
        }
        if let Some(v) = get_os("DS41_PREFILL_SLICE").filter(|v| is_nonblank_os(v)) {
            return v.to_str().and_then(Self::parse_base0_i64).unwrap_or(0).clamp(0, 1) != 0;
        }
        if let Some(v) = get_os("DS41_PREFILL_SLICE_ADAPTIVE").filter(|v| is_nonblank_os(v)) {
            return v.to_str().and_then(Self::parse_base0_i64).unwrap_or(0).clamp(0, 1) != 0;
        }
        true // default enabled (DS41_PREFILL_SLICE_ADAPTIVE defaults to 1)
    }

    /// `DS41_STREAM_PACE` overrides; by default pacing follows `DS41_PREFILL_SLICE`
    /// (or `DS41_PREFILL_SLICE_ADAPTIVE` when `DS41_PREFILL_SLICE` is unset).
    pub fn from_env() -> Arc<Self> {
        let mut get_os = |k: &str| std::env::var_os(k);
        let enabled = Self::resolve_enabled_os(|k| std::env::var_os(k));
        let gap_ms = Self::resolve_env_i64(&mut get_os, "DS41_PREFILL_SLICE_GAP_MS", 250, 60, 5_000) as u64;
        let min_rows = Self::resolve_env_i64(&mut get_os, "DS41_PREFILL_SLICE_MIN_ROWS", 2048, 1025, 1 << 20) as usize;
        Self::new(enabled, gap_ms, min_rows)
    }

    fn now_us(&self) -> u64 {
        self.epoch.elapsed().as_micros() as u64
    }

    fn active(&self) -> bool {
        self.enabled && self.waiting.load(Ordering::Acquire) > 0
    }

    /// Time between two releases with `held` tokens in reserve. 10% of the gap covers delivery.
    fn interval_us(&self, held: u32) -> u64 {
        (SPREAD_US / u64::from(held.max(1))).clamp(MIN_INTERVAL_US, self.gap_us / 10 * 9)
    }
}

/// Reserve of one stream. Written by its handler, read by the driver.
#[derive(Default)]
pub struct Reserve {
    held: AtomicU32,
    last_release_us: AtomicU64,
    streaming: AtomicBool,
}

impl Reserve {
    /// When the client would miss its next token if nothing more were committed.
    fn deadline_us(&self, hub: &Hub, last_commit_us: u64) -> u64 {
        if !self.streaming.load(Ordering::Acquire) {
            return last_commit_us + HIDDEN_GAP_US;
        }
        let held = self.held.load(Ordering::Acquire).min(MAX_HELD as u32);
        let mut t = match self.last_release_us.load(Ordering::Acquire) {
            0 => last_commit_us,
            t => t,
        };
        for n in 1..=held {
            t += hub.interval_us(n);
        }
        t + hub.gap_us
    }
}

struct Tracked {
    reserve: Arc<Reserve>,
    long: bool,
    last_commit_us: u64, // 0 until the first token
}

/// Driver-side bookkeeping, owned by the driver thread.
pub struct Ledger {
    hub: Arc<Hub>,
    streams: HashMap<u64, Tracked>,
}

impl Ledger {
    pub fn new(hub: Arc<Hub>) -> Self {
        Self { hub, streams: HashMap::new() }
    }

    pub fn admitted(&mut self, req_id: u64, reserve: Arc<Reserve>, uncached_tokens: usize) {
        if !self.hub.enabled {
            return;
        }
        let long = uncached_tokens >= self.hub.min_rows;
        if long {
            self.hub.waiting.fetch_add(1, Ordering::AcqRel);
        }
        self.streams.insert(req_id, Tracked { reserve, long, last_commit_us: 0 });
    }

    /// Tokens of `req_id` are about to be sent to its handler.
    pub fn committed(&mut self, req_id: u64, tokens: usize) {
        let now = if self.hub.enabled { self.hub.now_us() } else { return };
        if let Some(s) = self.streams.get_mut(&req_id) {
            if std::mem::take(&mut s.long) {
                self.hub.waiting.fetch_sub(1, Ordering::AcqRel);
            }
            s.last_commit_us = now;
            s.reserve.held.fetch_add(tokens as u32, Ordering::AcqRel);
        }
    }

    /// Drops every stream the driver no longer serves (finished, cancelled, disconnected).
    pub fn retain(&mut self, live: impl Fn(u64) -> bool) {
        let hub = &self.hub;
        self.streams.retain(|id, s| {
            let keep = live(*id);
            if !keep && s.long {
                hub.waiting.fetch_sub(1, Ordering::AcqRel);
            }
            keep
        });
    }

    /// Microseconds until the first decoding stream runs dry. `None`: no long prompt is waiting, or
    /// nobody is decoding.
    pub fn slack_us(&self) -> Option<i64> {
        if !self.hub.active() {
            return None;
        }
        let first = self
            .streams
            .values()
            .filter(|s| s.last_commit_us != 0)
            .map(|s| s.reserve.deadline_us(&self.hub, s.last_commit_us))
            .min()?;
        Some(first.saturating_sub(self.hub.now_us()) as i64)
    }
}

/// Handler side: sits between the driver's channel and the detokenizer.
pub struct Pacer {
    hub: Arc<Hub>,
    reserve: Arc<Reserve>,
    fifo: VecDeque<ffi::Ds41StepToken>,
    /// Error or disconnect seen behind tokens that are still held.
    end: Option<i32>,
}

impl Pacer {
    pub fn new(hub: Arc<Hub>, reserve: Arc<Reserve>) -> Self {
        Self { hub, reserve, fifo: VecDeque::new(), end: None }
    }

    /// The handler streams to its client.
    pub fn set_streaming(&self) {
        self.reserve.streaming.store(true, Ordering::Release);
    }

    fn released(&self, n: usize) {
        self.reserve.held.fetch_sub(n as u32, Ordering::AcqRel);
        self.reserve.last_release_us.store(self.hub.now_us(), Ordering::Release);
    }

    fn release(&mut self, n: usize) -> StepBatch {
        self.released(n);
        if n == 1 {
            return StepBatch::from_slice(&[self.fifo.pop_front().unwrap_or_default()]);
        }
        let out: Vec<_> = self.fifo.drain(..n).collect();
        StepBatch::from_slice(&out)
    }

    /// Like `Receiver::recv_timeout`, with a closed channel reported as error -6 after the last
    /// held token.
    pub fn recv_timeout(&mut self, rx: &Receiver<StepResult>, timeout: Duration) -> Result<StepResult, RecvTimeoutError> {
        if !self.hub.enabled || !self.reserve.streaming.load(Ordering::Acquire) {
            return rx.recv_timeout(timeout).or_else(|e| match e {
                RecvTimeoutError::Timeout => Err(e),
                RecvTimeoutError::Disconnected => Ok(Err(-6)),
            });
        }
        let until = Instant::now() + timeout;
        loop {
            if self.fifo.is_empty() {
                if let Some(rc) = self.end.take() {
                    return Ok(Err(rc));
                }
                let left = until.saturating_duration_since(Instant::now());
                match rx.recv_timeout(left) {
                    Ok(Ok(batch)) if !self.hub.active() => {
                        self.released(batch.len());
                        return Ok(Ok(batch));
                    }
                    Ok(Ok(batch)) => self.fifo.extend(batch.iter().copied()),
                    Ok(Err(rc)) => return Ok(Err(rc)),
                    Err(RecvTimeoutError::Timeout) => return Err(RecvTimeoutError::Timeout),
                    Err(RecvTimeoutError::Disconnected) => return Ok(Err(-6)),
                }
                if self.fifo.is_empty() {
                    return Ok(Ok(StepBatch::from_slice(&[])));
                }
            }
            while self.end.is_none() {
                match rx.try_recv() {
                    Ok(Ok(batch)) => self.fifo.extend(batch.iter().copied()),
                    Ok(Err(rc)) => self.end = Some(rc),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        // Normal after a finish token; otherwise a truncated stream.
                        let finished = self.fifo.back().is_some_and(|t| t.is_finished != 0);
                        if finished {
                            break;
                        }
                        self.end = Some(-6);
                    }
                }
            }
            let n = self.fifo.len();
            let last = self.fifo.back().copied().unwrap_or_default();
            if last.is_finished != 0 && matches!(last.finish_reason, 3 | crate::FINISH_REASON_FAULT) && n > 1 {
                return Ok(Ok(self.release(n - 1))); // the caller turns a cancel or fault marker into an error
            }
            if last.is_finished != 0 || self.end.is_some() || !self.hub.active() || n > MAX_HELD {
                return Ok(Ok(self.release(n)));
            }
            let now = self.hub.now_us();
            let due = match self.reserve.last_release_us.load(Ordering::Acquire) {
                0 => now,
                t => t + self.hub.interval_us(n as u32),
            };
            if now >= due {
                return Ok(Ok(self.release(1)));
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(RecvTimeoutError::Timeout);
            }
            match rx.recv_timeout(left.min(Duration::from_micros(due - now))) {
                Ok(Ok(batch)) => self.fifo.extend(batch.iter().copied()),
                Ok(Err(rc)) => self.end = Some(rc),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => self.end = Some(-6),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{sync_channel, SyncSender};

    fn tok(id: i32, fin: u8, reason: u8) -> ffi::Ds41StepToken {
        ffi::Ds41StepToken { request_id: 1, token_id: id, is_finished: fin, finish_reason: reason, ..Default::default() }
    }

    struct Rig {
        hub: Arc<Hub>,
        ledger: Ledger,
        tx: Option<SyncSender<StepResult>>,
        rx: Receiver<StepResult>,
        pacer: Pacer,
    }

    fn rig(enabled: bool, long_waiting: bool) -> Rig {
        let hub = Hub::new(enabled, 100, 2048);
        let mut ledger = Ledger::new(Arc::clone(&hub));
        let reserve = Arc::new(Reserve::default());
        ledger.admitted(1, Arc::clone(&reserve), 10);
        if long_waiting {
            ledger.admitted(2, Arc::new(Reserve::default()), 50_000);
        }
        let (tx, rx) = sync_channel(64);
        let pacer = Pacer::new(Arc::clone(&hub), reserve);
        pacer.set_streaming();
        Rig { hub, ledger, tx: Some(tx), rx, pacer }
    }

    impl Rig {
        fn send(&mut self, toks: &[ffi::Ds41StepToken]) {
            self.ledger.committed(1, toks.len());
            self.tx.as_ref().unwrap().send(Ok(StepBatch::from_slice(toks))).unwrap();
        }
        fn next(&mut self) -> Vec<i32> {
            let b = self.pacer.recv_timeout(&self.rx, Duration::from_secs(5)).unwrap().unwrap();
            b.iter().map(|t| t.token_id).collect()
        }
    }

    #[test]
    fn passes_batches_through_when_no_long_prompt_waits() {
        for enabled in [false, true] {
            let mut r = rig(enabled, false);
            let t0 = Instant::now();
            for k in 0..20 {
                let b: Vec<_> = (0..5).map(|i| tok(k * 5 + i, 0, 0)).collect();
                r.send(&b);
                assert_eq!(r.next().len(), 5, "batches must not be split");
            }
            assert!(t0.elapsed() < Duration::from_millis(60), "{:?}", t0.elapsed());
            assert_eq!(r.ledger.slack_us(), None);
            assert_eq!(r.pacer.reserve.held.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn releases_evenly_and_in_order_under_pressure() {
        let mut r = rig(true, true);
        r.send(&(0..6).map(|i| tok(i, 0, 0)).collect::<Vec<_>>());
        assert_eq!(r.next(), [0], "the first token is never delayed");
        let (mut got, mut gaps, mut last) = (vec![0], vec![], Instant::now());
        for _ in 0..5 {
            got.extend(r.next());
            gaps.push(last.elapsed());
            last = Instant::now();
        }
        assert_eq!(got, [0, 1, 2, 3, 4, 5]);
        assert!(gaps.iter().all(|g| *g >= Duration::from_millis(80) && *g < Duration::from_millis(140)), "{gaps:?}");
    }

    #[test]
    fn slack_covers_the_whole_reserve() {
        let mut r = rig(true, true);
        assert_eq!(r.ledger.slack_us(), None, "nobody decodes yet");
        r.send(&[tok(0, 0, 0)]);
        r.next();
        let empty = r.ledger.slack_us().unwrap();
        assert!((80_000..=100_000).contains(&empty), "{empty}");
        r.send(&(1..5).map(|i| tok(i, 0, 0)).collect::<Vec<_>>());
        let four = r.ledger.slack_us().unwrap();
        assert!((420_000..=460_000).contains(&four), "4 x 90 ms + 100 ms, got {four}");
        // A large reserve is spread out: it never releases slower than the target, nor all at once.
        r.send(&(5..45).map(|i| tok(i, 0, 0)).collect::<Vec<_>>());
        let many = r.ledger.slack_us().unwrap();
        assert!(many > 1_500_000 && many < 5_000_000, "{many}");
        assert_eq!(r.hub.interval_us(1), 90_000);
        assert!(r.hub.interval_us(44) < 25_000);
    }

    #[test]
    fn non_streaming_requests_only_ask_for_a_slow_cadence() {
        let hub = Hub::new(true, 250, 2048);
        let mut l = Ledger::new(Arc::clone(&hub));
        l.admitted(1, Arc::new(Reserve::default()), 10);
        l.admitted(2, Arc::new(Reserve::default()), 9_000);
        l.committed(1, 3);
        let s = l.slack_us().unwrap();
        assert!(s > 1_000_000 && s <= 1_100_000, "{s}");
    }

    #[test]
    fn flushes_when_the_long_prompt_starts_or_leaves() {
        for cancelled in [false, true] {
            let mut r = rig(true, true);
            r.send(&(0..6).map(|i| tok(i, 0, 0)).collect::<Vec<_>>());
            assert_eq!(r.next(), [0]);
            if cancelled {
                r.ledger.retain(|id| id == 1);
            } else {
                r.ledger.committed(2, 1);
            }
            let t0 = Instant::now();
            assert_eq!(r.next(), [1, 2, 3, 4, 5]);
            assert!(t0.elapsed() < Duration::from_millis(20));
            assert_eq!(r.hub.waiting.load(Ordering::Acquire), 0);
            r.ledger.retain(|_| false);
            assert_eq!(r.hub.waiting.load(Ordering::Acquire), 0, "counted once");
        }
    }

    #[test]
    fn finish_cancel_and_errors_flush_without_losing_tokens() {
        // Finish: everything at once, finish token last.
        let mut r = rig(true, true);
        r.send(&[tok(0, 0, 0), tok(1, 0, 0), tok(2, 0, 0)]);
        assert_eq!(r.next(), [0]);
        r.send(&[tok(3, 0, 0), tok(4, 1, 1)]);
        r.tx = None;
        assert_eq!(r.next(), [1, 2, 3, 4]);
        // Cancel or numerical-fault marker: the tokens before it are delivered in a batch of their own.
        for reason in [3, crate::FINISH_REASON_FAULT] {
            let mut r = rig(true, true);
            r.send(&[tok(0, 0, 0), tok(1, 0, 0), tok(2, 0, 0)]);
            assert_eq!(r.next(), [0]);
            r.send(&[tok(1, 1, reason)]);
            assert_eq!(r.next(), [1, 2]);
            let b = r.pacer.recv_timeout(&r.rx, Duration::from_secs(1)).unwrap().unwrap();
            assert_eq!((b.len(), b[0].finish_reason), (1, reason));
        }
        // Engine error and a dropped channel: held tokens first, then the error.
        for err in [Some(-3), None] {
            let mut r = rig(true, true);
            r.send(&[tok(0, 0, 0), tok(1, 0, 0), tok(2, 0, 0)]);
            assert_eq!(r.next(), [0]);
            if let Some(rc) = err {
                r.tx.as_ref().unwrap().send(Err(rc)).unwrap();
            }
            r.tx = None;
            assert_eq!(r.next(), [1, 2]);
            let end = r.pacer.recv_timeout(&r.rx, Duration::from_secs(1)).unwrap();
            assert_eq!(end.err(), Some(err.unwrap_or(-6)));
        }
    }

    /// DS41_EARLY_PUBLISH: tokens sent from inside an engine step count like any other, or the
    /// reserve would underflow when the handler releases them.
    #[test]
    fn early_tokens_enter_the_reserve_and_end_the_wait() {
        for long_waiting in [false, true] {
            let mut r = rig(true, long_waiting);
            let mut active = HashMap::from([(1u64, r.tx.take().unwrap())]);
            let mut failed = Vec::new();
            crate::send_early(&active, &mut r.ledger, &[tok(7, 0, 0)], &mut failed);
            assert_eq!(r.pacer.reserve.held.load(Ordering::Acquire), 1);
            assert_eq!(r.next(), [7]);
            assert_eq!(r.pacer.reserve.held.load(Ordering::Acquire), 0);
            // The early first token of the long prompt itself stops the pacing.
            let (tx2, _rx2) = sync_channel(4);
            active.insert(2, tx2);
            crate::send_early(&active, &mut r.ledger, &[ffi::Ds41StepToken { request_id: 2, ..tok(8, 0, 0) }], &mut failed);
            assert!(failed.is_empty() && !r.hub.active());
        }
    }

    #[test]
    fn honours_the_caller_timeout_while_tokens_are_held() {
        let mut r = rig(true, true);
        r.send(&[tok(0, 0, 0), tok(1, 0, 0)]);
        assert_eq!(r.next(), [0]);
        let t0 = Instant::now();
        assert!(matches!(
            r.pacer.recv_timeout(&r.rx, Duration::from_millis(20)),
            Err(RecvTimeoutError::Timeout)
        ));
        assert!(t0.elapsed() < Duration::from_millis(60));
        assert_eq!(r.next(), [1]);
    }

    #[test]
    fn resolve_enabled_follows_slice_and_adaptive_precedence() {
        let eval = |pace: Option<&str>, slice: Option<&str>, adaptive: Option<&str>| {
            Hub::resolve_enabled_os(|k| match k {
                "DS41_STREAM_PACE" => pace.map(std::ffi::OsString::from),
                "DS41_PREFILL_SLICE" => slice.map(std::ffi::OsString::from),
                "DS41_PREFILL_SLICE_ADAPTIVE" => adaptive.map(std::ffi::OsString::from),
                _ => None,
            })
        };
        assert!(eval(None, None, None), "default on when all unset (adaptive slicing defaults to 1)");
        assert!(!eval(None, None, Some("0")), "explicit DS41_PREFILL_SLICE_ADAPTIVE=0 disables pacing when slice unset");
        assert!(eval(None, None, Some("1")), "adaptive enables pacing when slice unset");
        assert!(!eval(None, Some("0"), None), "explicit DS41_PREFILL_SLICE=0 disables pacing even with default adaptive");
        assert!(!eval(None, Some("0"), Some("1")), "explicit DS41_PREFILL_SLICE=0 wins over adaptive");
        assert!(eval(None, Some("1"), Some("0")), "DS41_PREFILL_SLICE=1 enables pacing");
        assert!(!eval(Some("0"), None, None), "explicit DS41_STREAM_PACE=0 overrides default on");
        assert!(!eval(Some("0"), Some("1"), Some("1")), "explicit DS41_STREAM_PACE=0 overrides all");
        assert!(eval(Some("1"), Some("0"), Some("0")), "explicit DS41_STREAM_PACE=1 overrides all");
        assert!(!eval(None, Some("bad"), Some("1")), "malformed explicit slice fails closed");
        assert!(!eval(None, None, Some("bad")), "malformed explicit adaptive fails closed");
        assert!(eval(Some("bad"), Some("1"), None), "malformed DS41_STREAM_PACE falls back as in v0.8.0");
        assert!(!eval(Some("bad"), Some("0"), None), "malformed DS41_STREAM_PACE falls back to explicit slice=0");
        assert!(eval(Some("bad"), None, None), "malformed DS41_STREAM_PACE falls back to default on");
        assert!(eval(Some(""), Some(""), Some("")), "empty strings treated as unset -> default on");
        assert!(eval(Some(""), Some(""), Some("1")), "empty strings treated as unset");
        assert!(!eval(Some(""), Some(""), Some("0")), "empty pace/slice with adaptive=0 disables pacing");
        assert!(eval(None, Some("   "), Some("1")), "whitespace-only master switch treated as unset");
        assert!(eval(None, Some("   "), Some("   ")), "whitespace-only slice and adaptive treated as unset -> default on");
        assert!(eval(None, None, Some("0x1")), "base-0 hex matches C++ strtol");
        assert!(eval(None, None, Some(" 1 ")), "trimmed decimal matches C++ env_int");
        assert!(!eval(None, None, Some("08")), "invalid base-0 octal matches C++ strtol");
        assert!(!eval(None, Some("++1"), None), "double sign rejected like C++ strtol");
        assert!(!eval(None, Some("0x+1"), None), "sign after radix rejected like C++ strtol");
        assert!(eval(None, Some("9223372036854775808"), None), "overflow saturates like C++ strtol");
        assert_eq!(
            Hub::resolve_env_i64(&mut |_| Some(std::ffi::OsString::from("-1")), "DS41_PREFILL_SLICE_GAP_MS", 250, 60, 5_000),
            60,
            "negative gap_ms clamps to lower bound 60 like C++ env_int"
        );
        assert_eq!(
            Hub::resolve_env_i64(&mut |_| Some(std::ffi::OsString::from("-1")), "DS41_PREFILL_SLICE_MIN_ROWS", 2048, 1025, 1 << 20),
            1025,
            "negative min_rows clamps to lower bound 1025 like C++ env_int"
        );
        assert_eq!(
            Hub::resolve_env_i64(&mut |_| Some(std::ffi::OsString::from("99999999")), "DS41_PREFILL_SLICE_MIN_ROWS", 2048, 1025, 1 << 20),
            1 << 20,
            "large min_rows clamps to upper bound 1<<20 like C++ env_int"
        );
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let bad_utf8 = std::ffi::OsString::from_vec(vec![0xFF]);
            let enabled = Hub::resolve_enabled_os(|k| match k {
                "DS41_PREFILL_SLICE" => Some(bad_utf8.clone()),
                "DS41_PREFILL_SLICE_ADAPTIVE" => Some(std::ffi::OsString::from("1")),
                _ => None,
            });
            assert!(!enabled, "non-UTF-8 DS41_PREFILL_SLICE fails closed like C++ getenv");
        }
    }
}
