//! In-memory store behind the Responses API (`store`, `previous_response_id`, GET, DELETE).
//!
//! A conversation is a chain of immutable segments. Each stored response adds one segment holding
//! only its own input and output items and points at its parent's segment, so branches share their
//! ancestors and evicting or deleting a parent never invalidates a descendant.
//!
//! The store keeps API items only. It holds no token IDs and no KV references: every request
//! renders and tokenizes the whole conversation again, and the engine alone decides KV reuse by
//! comparing token IDs.

use crate::JsonVal;
use std::collections::HashMap;
use std::mem::size_of;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub struct StoreLimits {
    /// Stored responses. 0 disables storage.
    pub max_responses: usize,
    /// Bytes of stored items and response objects; a shared segment counts once.
    pub max_bytes: usize,
    /// Idle time after which a response is dropped. `None` keeps it until evicted.
    pub ttl: Option<Duration>,
}

impl StoreLimits {
    pub fn from_env() -> Self {
        let ttl = crate::env_u32("DS41_RESPONSES_TTL_SECS", 3600);
        Self {
            max_responses: crate::env_u32("DS41_RESPONSES_STORE_MAX", 512) as usize,
            max_bytes: (crate::env_u32("DS41_RESPONSES_STORE_MIB", 256) as usize) << 20,
            ttl: (ttl > 0).then(|| Duration::from_secs(u64::from(ttl))),
        }
    }
}

struct Segment {
    parent: Option<Arc<Segment>>,
    items: Vec<JsonVal>,
    own_bytes: usize,
    chain_bytes: usize,
    /// Stored responses ending here plus stored child segments. Changed only under the store lock.
    store_refs: AtomicUsize,
}

impl Drop for Segment {
    // The last descendant may own thousands of evicted turns: unlink them without recursion.
    fn drop(&mut self) {
        let mut next = self.parent.take();
        while let Some(mut segment) = next.and_then(Arc::into_inner) {
            next = segment.parent.take();
        }
    }
}

/// An immutable conversation. Cloning and appending never copy earlier items.
#[derive(Clone, Default)]
pub struct History(Option<Arc<Segment>>);

impl History {
    pub fn append(&self, items: Vec<JsonVal>) -> History {
        if items.is_empty() {
            return self.clone();
        }
        let own_bytes = size_of::<Segment>()
            + items.capacity() * size_of::<JsonVal>()
            + items.iter().map(heap_bytes).sum::<usize>();
        History(Some(Arc::new(Segment {
            parent: self.0.clone(),
            items,
            own_bytes,
            chain_bytes: own_bytes + self.bytes(),
            store_refs: AtomicUsize::new(0),
        })))
    }

    /// All items, oldest first.
    pub fn items(&self) -> Vec<&JsonVal> {
        let segments: Vec<&Segment> = self.segments().collect();
        segments.iter().rev().flat_map(|s| s.items.iter()).collect()
    }

    fn segments(&self) -> impl Iterator<Item = &Segment> {
        std::iter::successors(self.0.as_deref(), |s| s.parent.as_deref())
    }

    /// Bytes of the whole chain, shared ancestors included.
    pub fn bytes(&self) -> usize {
        self.0.as_ref().map_or(0, |s| s.chain_bytes)
    }

    /// Count the chain as stored; returns the bytes that were not stored before.
    fn retain(&self) -> usize {
        self.segments()
            .take_while(|s| s.store_refs.fetch_add(1, Ordering::Relaxed) == 0)
            .map(|s| s.own_bytes)
            .sum()
    }

    /// Undo `retain`; returns the bytes no stored response reaches any more.
    fn release(&self) -> usize {
        self.segments()
            .take_while(|s| s.store_refs.fetch_sub(1, Ordering::Relaxed) == 1)
            .map(|s| s.own_bytes)
            .sum()
    }
}

fn heap_bytes(v: &JsonVal) -> usize {
    match v {
        JsonVal::Null | JsonVal::Bool(_) => 0,
        JsonVal::Num(n) => n.heap_bytes(),
        JsonVal::Str(s) => s.capacity(),
        JsonVal::Arr(a) => a.capacity() * size_of::<JsonVal>() + a.iter().map(heap_bytes).sum::<usize>(),
        JsonVal::Obj(o) => {
            o.capacity() * size_of::<(String, JsonVal)>()
                + o.iter().map(|(k, v)| k.capacity() + heap_bytes(v)).sum::<usize>()
        }
    }
}

struct Entry {
    body: Arc<str>,
    history: History,
    last_used: Instant,
    tick: u64,
}

#[derive(Default)]
struct Inner {
    entries: HashMap<String, Entry>,
    bytes: usize,
    tick: u64,
}

impl Inner {
    fn touch(&mut self, id: &str, now: Instant) -> Option<&Entry> {
        self.tick += 1;
        let tick = self.tick;
        let entry = self.entries.get_mut(id)?;
        entry.last_used = now;
        entry.tick = tick;
        Some(entry)
    }

    fn remove(&mut self, id: &str) -> Option<Entry> {
        let entry = self.entries.remove(id)?;
        self.bytes -= entry.body.len() + entry.history.release();
        Some(entry)
    }
}

pub struct ResponseStore {
    limits: StoreLimits,
    inner: Mutex<Inner>,
}

impl ResponseStore {
    pub fn new(limits: StoreLimits) -> Self {
        Self { limits, inner: Mutex::new(Inner::default()) }
    }

    pub fn limits(&self) -> &StoreLimits {
        &self.limits
    }

    pub fn enabled(&self) -> bool {
        self.limits.max_responses > 0 && self.limits.max_bytes > 0
    }

    /// Whether a response can be kept at all, after evicting everything else.
    pub fn fits(&self, history: &History, body_len: usize) -> bool {
        self.enabled() && history.bytes().saturating_add(body_len) <= self.limits.max_bytes
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Remove expired responses. The caller drops them after unlocking.
    fn expire(&self, g: &mut Inner, now: Instant) -> Vec<Entry> {
        let Some(ttl) = self.limits.ttl else { return Vec::new() };
        let ids: Vec<String> = g
            .entries
            .iter()
            .filter(|(_, e)| now.saturating_duration_since(e.last_used) >= ttl)
            .map(|(id, _)| id.clone())
            .collect();
        ids.iter().filter_map(|id| g.remove(id)).collect()
    }

    pub fn insert(&self, id: &str, body: Arc<str>, history: History) {
        self.insert_at(id, body, history, Instant::now());
    }

    pub fn insert_at(&self, id: &str, body: Arc<str>, history: History, now: Instant) {
        if !self.fits(&history, body.len()) {
            return;
        }
        let mut g = self.lock();
        let mut dropped = self.expire(&mut g, now);
        dropped.extend(g.remove(id));
        g.tick += 1;
        g.bytes += body.len() + history.retain();
        let tick = g.tick;
        g.entries.insert(id.to_string(), Entry { body, history, last_used: now, tick });
        // The new response is the most recent one and fits on its own, so it is never the victim.
        while g.entries.len() > self.limits.max_responses || g.bytes > self.limits.max_bytes {
            let Some(oldest) = g.entries.iter().min_by_key(|(_, e)| e.tick).map(|(id, _)| id.clone()) else {
                break;
            };
            dropped.extend(g.remove(&oldest));
        }
        drop(g);
    }

    /// The stored response object. Refreshes its idle time.
    pub fn get(&self, id: &str) -> Option<Arc<str>> {
        self.get_at(id, Instant::now())
    }

    pub fn get_at(&self, id: &str, now: Instant) -> Option<Arc<str>> {
        let mut g = self.lock();
        let _dropped = self.expire(&mut g, now);
        let body = g.touch(id, now).map(|e| Arc::clone(&e.body));
        drop(g);
        body
    }

    /// The conversation up to and including a stored response. Refreshes its idle time.
    pub fn history(&self, id: &str) -> Option<History> {
        let now = Instant::now();
        let mut g = self.lock();
        let _dropped = self.expire(&mut g, now);
        let history = g.touch(id, now).map(|e| e.history.clone());
        drop(g);
        history
    }

    pub fn delete(&self, id: &str) -> bool {
        let mut g = self.lock();
        let _dropped = self.expire(&mut g, Instant::now());
        let removed = g.remove(id);
        drop(g);
        removed.is_some()
    }

    /// Free expired responses while no request touches the store.
    pub fn sweep(&self) {
        let mut g = self.lock();
        let _dropped = self.expire(&mut g, Instant::now());
        drop(g);
    }

    #[cfg(test)]
    fn usage(&self) -> (usize, usize) {
        let g = self.lock();
        (g.entries.len(), g.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(max_responses: usize, max_bytes: usize, ttl_secs: u64) -> ResponseStore {
        ResponseStore::new(StoreLimits {
            max_responses,
            max_bytes,
            ttl: (ttl_secs > 0).then(|| Duration::from_secs(ttl_secs)),
        })
    }

    fn turn(text: &str) -> Vec<JsonVal> {
        vec![JsonVal::Str(text.to_string())]
    }

    fn texts(h: &History) -> Vec<&str> {
        h.items().iter().map(|v| v.as_str().unwrap()).collect()
    }

    fn body(s: &str) -> Arc<str> {
        Arc::from(s)
    }

    #[test]
    fn branches_share_ancestors_and_survive_parent_removal() {
        let st = store(8, 1 << 20, 0);
        let root = History::default().append(turn(&"r".repeat(1000)));
        let a = root.append(turn("a"));
        let b = root.append(turn("b"));
        assert!(Arc::ptr_eq(
            a.0.as_ref().unwrap().parent.as_ref().unwrap(),
            b.0.as_ref().unwrap().parent.as_ref().unwrap()
        ));
        st.insert("root", body("R"), root.clone());
        let (_, one) = st.usage();
        st.insert("a", body("A"), a);
        st.insert("b", body("B"), b);
        let (n, bytes) = st.usage();
        assert_eq!(n, 3);
        assert!(bytes < one + 1000, "the shared root must count once: {one} -> {bytes}");

        drop(root);
        assert!(st.delete("root"));
        assert!(!st.delete("root"));
        assert_eq!(texts(&st.history("a").unwrap()), ["r".repeat(1000).as_str(), "a"]);
        assert_eq!(texts(&st.history("b").unwrap()), ["r".repeat(1000).as_str(), "b"]);
        assert!(st.delete("a") && st.usage().1 > 1000);
        assert!(st.delete("b"));
        assert_eq!(st.usage(), (0, 0));
    }

    #[test]
    fn idle_ttl_count_and_byte_limits_evict() {
        let t0 = Instant::now();
        let st = store(2, 1 << 20, 60);
        let at = |s| t0 + Duration::from_secs(s);
        st.insert_at("a", body("A"), History::default(), at(0));
        st.insert_at("b", body("B"), History::default(), at(1));
        assert!(st.get_at("a", at(2)).is_some()); // "b" is now the least recently used
        st.insert_at("c", body("C"), History::default(), at(3));
        assert!(st.get_at("b", at(3)).is_none());
        assert_eq!(st.get_at("a", at(50)).as_deref(), Some("A")); // refreshes the idle time
        assert!(st.get_at("c", at(63)).is_none());
        assert!(st.get_at("a", at(109)).is_some());
        assert!(st.get_at("a", at(169)).is_none());
        assert_eq!(st.usage(), (0, 0));

        let st = store(100, 3000, 0);
        for id in ["a", "b", "c", "d"] {
            st.insert(id, body(&"x".repeat(900)), History::default());
        }
        assert!(st.get("a").is_none() && st.get("b").is_some() && st.get("d").is_some());
        // An oversized response is refused without evicting the others.
        assert!(!st.fits(&History::default().append(turn(&"y".repeat(4000))), 10));
        st.insert("big", body(&"y".repeat(4000)), History::default());
        assert!(st.get("big").is_none() && st.get("b").is_some());
    }

    #[test]
    fn disabled_store_keeps_nothing_and_deep_chains_drop_without_recursion() {
        let st = store(0, 1 << 20, 0);
        st.insert("a", body("A"), History::default());
        assert!(!st.enabled() && st.get("a").is_none());

        let st = store(1, 1 << 30, 0);
        let mut h = History::default();
        for i in 0..200_000 {
            h = h.append(turn(&i.to_string()));
        }
        st.insert("tail", body("T"), h.clone());
        assert_eq!(h.items().len(), 200_000);
        drop(h);
        st.insert("other", body("O"), History::default());
        assert_eq!(st.usage(), (1, 1));
    }
}
