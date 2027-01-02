//! Bounded sharded O(1) LRU cache mapping emitted tool call IDs (`call_...` / `toolu_...`)
//! to their exact model-emitted DSML parameter order and raw representation.
//!
//! When coding agents replay a previous assistant turn's tool call back as JSON arguments,
//! JSON serializers frequently reorder object keys alphabetically (and normalize whitespace or
//! numeric formatting). Rendering reordered keys back into DSML changes the prompt token
//! sequence from that tool call onward and silently busts the KV prefix cache.
//!
//! On lookup, this cache verifies:
//!   1. Exact `call_id` match
//!   2. Exact qualified `tool_name` match
//!   3. Exact canonical JSON equality (64-bit FNV-1a hash + byte-for-byte canonical comparison
//!      after recursive key sorting and exact numeric normalization)
//!
//! If the client mutated, added, or removed ANY argument value, canonical equality fails
//! closed and the client's arguments are used verbatim. When values match 100%, the exact
//! original DSML parameter order is replayed, preserving bit-exact KV prefix continuity at
//! 0 B GPU RAM.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock, PoisonError};

use crate::dsml_parser::{ToolCall, ToolParam};
use crate::{JsonVal, last_values, parse_json};

/// Number of independent lock-striped shards (power of two).
pub const SHARDS: usize = 16;
/// Maximum cached tool calls across all shards (1,024 per shard).
pub const MAX_ENTRIES: usize = 16_384;
/// Maximum resident host memory across all shards (64 MiB; 4 MiB per shard).
pub const MAX_BYTES: usize = 64 * 1024 * 1024;
/// Entries larger than 2 MiB are skipped so huge file-write tool calls never thrash the cache.
pub const MAX_ENTRY_BYTES: usize = 2 * 1024 * 1024;

struct RecalledEntry {
    name: String,
    canonical_args_hash: u64,
    canonical_args: Vec<u8>,
    params: Vec<ToolParam>,
}

struct LruNode {
    key: String,
    value: RecalledEntry,
    bytes: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

struct Shard {
    map: HashMap<String, usize>,
    nodes: Vec<Option<LruNode>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    bytes: usize,
    hits: u64,
    restores: u64,
    misses: u64,
    max_entries: usize,
    max_bytes: usize,
    max_entry_bytes: usize,
}

impl Shard {
    fn new(max_entries: usize, max_bytes: usize, max_entry_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            nodes: Vec::new(),
            free: Vec::new(),
            head: None,
            tail: None,
            bytes: 0,
            hits: 0,
            restores: 0,
            misses: 0,
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
            max_entry_bytes,
        }
    }

    fn unlink(&mut self, idx: usize) {
        let (prev, next) = match self.nodes.get_mut(idx).and_then(Option::as_mut) {
            Some(node) => (node.prev.take(), node.next.take()),
            None => return,
        };
        match prev {
            Some(p) => {
                if let Some(Some(pnode)) = self.nodes.get_mut(p) {
                    pnode.next = next;
                }
            }
            None => self.head = next,
        }
        match next {
            Some(n) => {
                if let Some(Some(nnode)) = self.nodes.get_mut(n) {
                    nnode.prev = prev;
                }
            }
            None => self.tail = prev,
        }
    }

    fn push_front(&mut self, idx: usize) {
        let old_head = self.head;
        if let Some(Some(node)) = self.nodes.get_mut(idx) {
            node.prev = None;
            node.next = old_head;
        }
        match old_head {
            Some(h) => {
                if let Some(Some(hnode)) = self.nodes.get_mut(h) {
                    hnode.prev = Some(idx);
                }
            }
            None => self.tail = Some(idx),
        }
        self.head = Some(idx);
    }

    fn move_to_front(&mut self, idx: usize) {
        if self.head == Some(idx) {
            return;
        }
        self.unlink(idx);
        self.push_front(idx);
    }

    fn evict_tail(&mut self) -> bool {
        let Some(tail_idx) = self.tail else {
            return false;
        };
        self.unlink(tail_idx);
        if let Some(node) = self.nodes.get_mut(tail_idx).and_then(Option::take) {
            self.map.remove(&node.key);
            self.bytes = self.bytes.saturating_sub(node.bytes);
            self.free.push(tail_idx);
            true
        } else {
            false
        }
    }

    fn insert(&mut self, call_id: String, value: RecalledEntry, size: usize) -> bool {
        if call_id.is_empty() || size > self.max_entry_bytes || size > self.max_bytes {
            return false;
        }

        if let Some(&idx) = self.map.get(&call_id) {
            if let Some(Some(node)) = self.nodes.get_mut(idx) {
                self.bytes = self.bytes.saturating_sub(node.bytes).saturating_add(size);
                node.value = value;
                node.bytes = size;
            }
            self.move_to_front(idx);
            while (self.bytes > self.max_bytes || self.map.len() > self.max_entries)
                && self.map.len() > 1
            {
                if !self.evict_tail() {
                    break;
                }
            }
            return true;
        }

        while self.map.len() >= self.max_entries
            || (self.bytes.saturating_add(size) > self.max_bytes && !self.map.is_empty())
        {
            if !self.evict_tail() {
                break;
            }
        }
        if self.bytes.saturating_add(size) > self.max_bytes {
            return false;
        }

        let node = LruNode {
            key: call_id.clone(),
            value,
            bytes: size,
            prev: None,
            next: None,
        };
        let idx = if let Some(slot) = self.free.pop() {
            self.nodes[slot] = Some(node);
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(Some(node));
            slot
        };
        self.map.insert(call_id, idx);
        self.bytes = self.bytes.saturating_add(size);
        self.push_front(idx);
        true
    }

    fn recall(
        &mut self,
        call_id: &str,
        name: &str,
        incoming_params: &[ToolParam],
    ) -> Option<Vec<ToolParam>> {
        let &idx = self.map.get(call_id)?;
        {
            let node = self.nodes.get(idx).and_then(Option::as_ref)?;
            if node.value.name != name {
                return None;
            }
            if params_byte_len(incoming_params) > self.max_entry_bytes {
                return None;
            }
            let (in_hash, in_canon) = canonicalize_params(incoming_params);
            if node.value.canonical_args_hash != in_hash || node.value.canonical_args != in_canon {
                return None;
            }
        }
        self.move_to_front(idx);
        let node = self.nodes.get(idx).and_then(Option::as_ref)?;
        Some(node.value.params.clone())
    }
}

pub struct ToolCallRecallCache {
    shards: [Mutex<Shard>; SHARDS],
    max_entry_bytes: usize,
}

impl ToolCallRecallCache {
    pub fn new(max_entries: usize, max_bytes: usize, max_entry_bytes: usize) -> Self {
        let per_entries = (max_entries / SHARDS).max(1);
        let per_bytes = (max_bytes / SHARDS).max(1);
        Self {
            shards: std::array::from_fn(|_| {
                Mutex::new(Shard::new(per_entries, per_bytes, max_entry_bytes))
            }),
            max_entry_bytes,
        }
    }

    fn shard_index(call_id: &str) -> usize {
        (fnv1a64(call_id.as_bytes()) as usize) & (SHARDS - 1)
    }

    /// Records a completed, model-emitted DSML tool call under `call_id`.
    /// Returns `true` if stored, `false` if skipped (empty ID/params or exceeds byte cap).
    pub fn record(&self, call_id: &str, tc: &ToolCall) -> bool {
        if call_id.is_empty() || tc.name.is_empty() || tc.params.is_empty() {
            return false;
        }
        let approx_params = params_byte_len(&tc.params);
        if call_id.len().saturating_add(tc.name.len()).saturating_add(approx_params)
            > self.max_entry_bytes
        {
            return false;
        }

        let (canonical_args_hash, canonical_args) = canonicalize_params(&tc.params);
        let entry_bytes = estimate_entry_bytes(call_id, &tc.name, &tc.params, &canonical_args);
        if entry_bytes > self.max_entry_bytes {
            return false;
        }

        let entry = RecalledEntry {
            name: tc.name.clone(),
            canonical_args_hash,
            canonical_args,
            params: tc.params.clone(),
        };
        let shard = &self.shards[Self::shard_index(call_id)];
        let mut guard = shard.lock().unwrap_or_else(PoisonError::into_inner);
        guard.insert(call_id.to_string(), entry, entry_bytes)
    }

    /// Looks up `call_id` and returns the exact original model-emitted `ToolParam` slice ONLY
    /// when `name` matches and `incoming_params` are 100% canonically equal in value.
    pub fn recall(
        &self,
        call_id: &str,
        name: &str,
        incoming_params: &[ToolParam],
    ) -> Option<Vec<ToolParam>> {
        if call_id.is_empty() || name.is_empty() || incoming_params.is_empty() {
            return None;
        }
        let shard = &self.shards[Self::shard_index(call_id)];
        let mut guard = shard.lock().unwrap_or_else(PoisonError::into_inner);
        let result = guard.recall(call_id, name, incoming_params);
        if let Some(params) = &result {
            guard.hits += 1;
            // A canonical match only needs restoration if the parsed arguments differ.
            if params.as_slice() != incoming_params {
                guard.restores += 1;
            }
        } else {
            guard.misses += 1;
        }
        result
    }

    pub fn prometheus(&self) -> String {
        // Read one shard at a time. The gauges use the LRU's own size accounting.
        let (mut hits, mut restores, mut misses) = (0u64, 0u64, 0u64);
        let (mut entries, mut bytes) = (0usize, 0usize);
        for shard in &self.shards {
            let guard = shard.lock().unwrap_or_else(PoisonError::into_inner);
            hits += guard.hits;
            restores += guard.restores;
            misses += guard.misses;
            entries += guard.map.len();
            bytes += guard.bytes;
        }
        format!(
            "# TYPE ds41_tool_recall_hits_total counter\nds41_tool_recall_hits_total {hits}\n\
             # TYPE ds41_tool_recall_restores_total counter\nds41_tool_recall_restores_total {restores}\n\
             # TYPE ds41_tool_recall_misses_total counter\nds41_tool_recall_misses_total {misses}\n\
             # TYPE ds41_tool_recall_entries gauge\nds41_tool_recall_entries {entries}\n\
             # TYPE ds41_tool_recall_bytes gauge\nds41_tool_recall_bytes {bytes}\n"
        )
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.lock().unwrap_or_else(PoisonError::into_inner).map.len())
            .sum()
    }

    #[cfg(test)]
    pub fn total_bytes(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.lock().unwrap_or_else(PoisonError::into_inner).bytes)
            .sum()
    }
}

pub fn global() -> &'static ToolCallRecallCache {
    static CACHE: OnceLock<ToolCallRecallCache> = OnceLock::new();
    CACHE.get_or_init(|| ToolCallRecallCache::new(MAX_ENTRIES, MAX_BYTES, MAX_ENTRY_BYTES))
}

fn params_byte_len(params: &[ToolParam]) -> usize {
    params
        .iter()
        .map(|p| size_of::<ToolParam>() + p.name.len() + p.value.len())
        .sum()
}

fn estimate_entry_bytes(
    call_id: &str,
    name: &str,
    params: &[ToolParam],
    canonical_args: &[u8],
) -> usize {
    size_of::<LruNode>()
        + call_id.len()
        + name.len()
        + params_byte_len(params)
        + canonical_args.len()
}

#[inline]
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn push_len(out: &mut Vec<u8>, len: usize) {
    out.extend_from_slice(&(len as u64).to_le_bytes());
}

#[inline]
fn push_str(out: &mut Vec<u8>, s: &str) {
    push_len(out, s.len());
    out.extend_from_slice(s.as_bytes());
}

/// Parses a JSON number token into an exact `i128` whenever it represents an integer value
/// (including forms like `"-0"`, `"42.0"`, `"1.5e2"`, `"100e-1"`), so `1` and `1.0` compare
/// canonically equal while preserving full 64-bit+ integer precision beyond `f64`'s 53 bits.
fn parse_exact_json_i128(raw: &str) -> Option<i128> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let (mantissa, exp10): (&str, i32) = match rest.find(['e', 'E']) {
        Some(pos) => {
            let e: i32 = rest[pos + 1..].parse().ok()?;
            (&rest[..pos], e)
        }
        None => (rest, 0),
    };
    let (int_part, frac_part) = match mantissa.split_once('.') {
        Some((i, f)) => (i, f),
        None => (mantissa, ""),
    };
    if int_part.is_empty() && frac_part.is_empty() {
        return None;
    }
    if !int_part.bytes().all(|b| b.is_ascii_digit())
        || !frac_part.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }

    let mut digits = String::with_capacity(int_part.len() + frac_part.len());
    digits.push_str(int_part);
    digits.push_str(frac_part);
    let trimmed = digits.trim_start_matches('0');
    if trimmed.is_empty() {
        return Some(0);
    }
    let frac_len = i32::try_from(frac_part.len()).ok()?;
    let shift = exp10.checked_sub(frac_len)?;

    let (sig_digits, trailing_zeros) = if shift < 0 {
        let drop_cnt = shift.checked_neg().and_then(|v| usize::try_from(v).ok())?;
        if drop_cnt >= trimmed.len() {
            return None;
        }
        let split = trimmed.len() - drop_cnt;
        if trimmed[split..].bytes().any(|b| b != b'0') {
            return None;
        }
        (&trimmed[..split], 0usize)
    } else {
        let z = usize::try_from(shift).ok()?;
        if z > 39 {
            return None;
        }
        (trimmed, z)
    };

    let mut acc: u128 = 0;
    for b in sig_digits.bytes() {
        acc = acc.checked_mul(10)?.checked_add(u128::from(b - b'0'))?;
    }
    for _ in 0..trailing_zeros {
        acc = acc.checked_mul(10)?;
    }

    if neg {
        if acc == (i128::MAX as u128) + 1 {
            Some(i128::MIN)
        } else if acc <= i128::MAX as u128 {
            Some(-(acc as i128))
        } else {
            None
        }
    } else if acc <= i128::MAX as u128 {
        Some(acc as i128)
    } else {
        None
    }
}

fn push_canonical_number(out: &mut Vec<u8>, raw: &str) {
    if let Some(i) = parse_exact_json_i128(raw) {
        out.push(b'I');
        out.extend_from_slice(&i.to_le_bytes());
        return;
    }
    if let Ok(v) = raw.trim().parse::<f64>() {
        if v.is_finite() {
            let norm = if v == 0.0 { 0.0f64 } else { v };
            out.push(b'F');
            out.extend_from_slice(&norm.to_bits().to_le_bytes());
            return;
        }
    }
    out.push(b'R');
    push_str(out, raw.trim());
}

fn push_canonical_json(out: &mut Vec<u8>, val: &JsonVal) {
    match val {
        JsonVal::Null => out.push(b'N'),
        JsonVal::Bool(b) => {
            out.push(b'B');
            out.push(u8::from(*b));
        }
        JsonVal::Num(n) => push_canonical_number(out, n),
        JsonVal::Str(s) => {
            out.push(b'S');
            push_str(out, s);
        }
        JsonVal::Arr(items) => {
            out.push(b'A');
            push_len(out, items.len());
            for item in items {
                push_canonical_json(out, item);
            }
        }
        JsonVal::IntArr(items) => {
            out.push(b'A');
            push_len(out, items.len());
            for &n in items {
                out.push(b'I');
                out.extend_from_slice(&(i128::from(n)).to_le_bytes());
            }
        }
        JsonVal::Obj(entries) => {
            let mut dedup = last_values(entries);
            dedup.sort_by(|a, b| a.0.cmp(b.0));
            out.push(b'O');
            push_len(out, dedup.len());
            for (k, v) in dedup {
                push_str(out, k);
                push_canonical_json(out, v);
            }
        }
    }
}

/// Produces a deterministic, order-independent canonical binary representation + 64-bit hash
/// for a tool call's parameters.
pub fn canonicalize_params(params: &[ToolParam]) -> (u64, Vec<u8>) {
    // Deduplicate top-level params last-wins, then sort lexicographically by name.
    let mut at: HashMap<&str, usize> = HashMap::with_capacity(params.len());
    let mut ordered: Vec<&ToolParam> = Vec::with_capacity(params.len());
    for p in params {
        match at.get(p.name.as_str()) {
            Some(&idx) => ordered[idx] = p,
            None => {
                at.insert(p.name.as_str(), ordered.len());
                ordered.push(p);
            }
        }
    }
    ordered.sort_by(|a, b| a.name.cmp(&b.name));

    let mut out = Vec::with_capacity(params_byte_len(params) + 16);
    out.push(b'P');
    push_len(&mut out, ordered.len());
    for p in ordered {
        push_str(&mut out, &p.name);
        if p.is_string {
            out.push(b'S');
            push_str(&mut out, &p.value);
        } else {
            match crate::limits::uncounted(|| parse_json(p.value.trim())) {
                Ok(val) => push_canonical_json(&mut out, &val),
                // Matches `format_non_string_param_json` fallback which quotes unparseable raw text as a JSON string.
                Err(_) => {
                    out.push(b'S');
                    push_str(&mut out, &p.value);
                }
            }
        }
    }
    let hash = fnv1a64(&out);
    (hash, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tp(name: &str, is_string: bool, value: &str) -> ToolParam {
        ToolParam {
            name: name.to_string(),
            is_string,
            value: value.to_string(),
        }
    }

    fn check_metrics(cache: &ToolCallRecallCache, hits: u64, restores: u64, misses: u64) {
        let metrics = cache.prometheus();
        for (suffix, expected) in [
            ("hits_total", hits),
            ("restores_total", restores),
            ("misses_total", misses),
            ("entries", cache.len() as u64),
            ("bytes", cache.total_bytes() as u64),
        ] {
            let row = format!("ds41_tool_recall_{suffix} {expected}");
            assert!(metrics.lines().any(|line| line == row), "missing {row} in {metrics}");
        }
    }

    #[test]
    fn metrics_distinguish_unchanged_hits_restores_and_misses() {
        let cache = ToolCallRecallCache::new(64, 1024 * 1024, 65_536);
        let call = ToolCall {
            name: "read".to_string(),
            params: vec![tp("path", true, "a"), tp("line", false, "42.0")],
        };
        check_metrics(&cache, 0, 0, 0);
        assert!(cache.record("a", &call));
        assert!(cache.record("b", &call));
        // Empty inputs bypass the lookup.
        assert!(cache.recall("", "read", &call.params).is_none());
        assert!(cache.recall("a", "", &call.params).is_none());
        assert!(cache.recall("a", "read", &[]).is_none());
        check_metrics(&cache, 0, 0, 0);

        assert!(cache.recall("a", "read", &call.params).is_some());
        check_metrics(&cache, 1, 0, 0);
        let mut reordered = call.params.clone();
        reordered.reverse();
        assert!(cache.recall("b", "read", &reordered).is_some());
        let mut params = call.params.clone();
        params[1].value = "42".to_string();
        assert!(cache.recall("a", "read", &params).is_some());
        check_metrics(&cache, 3, 2, 0);

        params[1].value = "43".to_string();
        assert!(cache.recall("a", "read", &params).is_none());
        assert!(cache.recall("a", "other", &call.params).is_none());
        assert!(cache.recall("unknown", "read", &call.params).is_none());
        check_metrics(&cache, 3, 2, 3);

        // Replacing an entry changes its byte charge without adding a lookup or a key.
        let before = cache.total_bytes();
        params[0].value = "longer path".to_string();
        assert!(cache.record("a", &ToolCall { name: call.name, params }));
        assert_eq!(cache.len(), 2);
        assert!(cache.total_bytes() > before);
        check_metrics(&cache, 3, 2, 3);
        assert_eq!(cache.prometheus(), cache.prometheus(), "scrapes must be read-only");
    }

    #[test]
    fn recalls_original_key_order_and_nested_json_on_alphabetized_replay() {
        let cache = ToolCallRecallCache::new(64, 1024 * 1024, 65_536);
        let emitted = ToolCall {
            name: "edit_file".to_string(),
            params: vec![
                tp("z_body", true, "fn main() {}"),
                tp("a_path", true, "src/lib.rs"),
                tp("m_opts", false, "{\"z\": 2, \"a\": 1.0}"),
            ],
        };
        assert!(cache.record("call_1_0", &emitted));

        // Client alphabetizes top-level and nested JSON keys, normalizes 1.0 -> 1.
        let client_replayed = vec![
            tp("a_path", true, "src/lib.rs"),
            tp("m_opts", false, "{\"a\":1,\"z\":2}"),
            tp("z_body", true, "fn main() {}"),
        ];
        let recalled = cache
            .recall("call_1_0", "edit_file", &client_replayed)
            .expect("exact canonical match must recall original DSML order");
        assert_eq!(recalled, emitted.params);
    }

    #[test]
    fn mutated_value_or_key_or_type_misses_cleanly() {
        let cache = ToolCallRecallCache::new(64, 1024 * 1024, 65_536);
        let emitted = ToolCall {
            name: "edit_file".to_string(),
            params: vec![
                tp("z_body", true, "fn main() {}"),
                tp("a_line", false, "42"),
                tp("m_opts", false, "{\"b\": 2, \"a\": 1}"),
            ],
        };
        assert!(cache.record("call_2_0", &emitted));

        // Mutated string value
        let mut_str = vec![
            tp("a_line", false, "42"),
            tp("m_opts", false, "{\"a\":1,\"b\":2}"),
            tp("z_body", true, "fn main() { println!(\"hi\"); }"),
        ];
        assert!(cache.recall("call_2_0", "edit_file", &mut_str).is_none());

        // Mutated nested number value
        let mut_nested = vec![
            tp("a_line", false, "42"),
            tp("m_opts", false, "{\"a\":1,\"b\":3}"),
            tp("z_body", true, "fn main() {}"),
        ];
        assert!(cache.recall("call_2_0", "edit_file", &mut_nested).is_none());

        // Type changed (number 42 -> string "42")
        let mut_type = vec![
            tp("a_line", true, "42"),
            tp("m_opts", false, "{\"a\":1,\"b\":2}"),
            tp("z_body", true, "fn main() {}"),
        ];
        assert!(cache.recall("call_2_0", "edit_file", &mut_type).is_none());

        // Extra key added
        let extra_key = vec![
            tp("a_line", false, "42"),
            tp("extra", false, "true"),
            tp("m_opts", false, "{\"a\":1,\"b\":2}"),
            tp("z_body", true, "fn main() {}"),
        ];
        assert!(cache.recall("call_2_0", "edit_file", &extra_key).is_none());

        // Wrong tool name
        let shuffled_valid = vec![
            tp("a_line", false, "42"),
            tp("m_opts", false, "{\"a\":1,\"b\":2}"),
            tp("z_body", true, "fn main() {}"),
        ];
        assert!(cache.recall("call_2_0", "other_tool", &shuffled_valid).is_none());

        // Precision beyond f64 53-bit mantissa must not collide
        let big = ToolCall {
            name: "id_op".to_string(),
            params: vec![tp("id", false, "9007199254740993")],
        };
        assert!(cache.record("call_big", &big));
        assert!(cache
            .recall("call_big", "id_op", &[tp("id", false, "9007199254740992")])
            .is_none());
        assert_eq!(
            cache.recall("call_big", "id_op", &[tp("id", false, "9007199254740993")]),
            Some(big.params)
        );
    }

    #[test]
    fn lru_entry_eviction_and_byte_cap_enforced() {
        // 16 entries total -> 1 entry per shard; find 3 IDs mapping to the same shard.
        let mut same_shard_ids = Vec::new();
        for i in 0..512 {
            let id = format!("call_lru_{i}");
            if ToolCallRecallCache::shard_index(&id) == 0 {
                same_shard_ids.push(id);
                if same_shard_ids.len() == 3 {
                    break;
                }
            }
        }
        assert_eq!(same_shard_ids.len(), 3);

        // 2 entries per shard (32 total)
        let cache = ToolCallRecallCache::new(32, 1024 * 1024, 65_536);
        let mk = |v: &str| ToolCall {
            name: "f".to_string(),
            params: vec![tp("b", true, v), tp("a", true, "x")],
        };
        let c0 = mk("v0");
        let c1 = mk("v1");
        let c2 = mk("v2");
        assert!(cache.record(&same_shard_ids[0], &c0));
        assert!(cache.record(&same_shard_ids[1], &c1));
        // Touch c0 so c1 becomes LRU
        assert!(cache.recall(&same_shard_ids[0], "f", &c0.params).is_some());
        // Insert c2 -> must evict c1, keep c0 and c2
        assert!(cache.record(&same_shard_ids[2], &c2));
        assert!(cache.recall(&same_shard_ids[1], "f", &c1.params).is_none());
        assert!(cache.recall(&same_shard_ids[0], "f", &c0.params).is_some());
        assert!(cache.recall(&same_shard_ids[2], "f", &c2.params).is_some());
        assert_eq!(cache.len(), 2);
        check_metrics(&cache, 3, 0, 1);

        // Byte cap & max_entry_bytes enforcement
        let tiny_cap = ToolCallRecallCache::new(1024, 16 * 1024, 512);
        let oversized = ToolCall {
            name: "write_file".to_string(),
            params: vec![tp("content", true, &"x".repeat(600))],
        };
        assert!(!tiny_cap.record("call_big_entry", &oversized));
        assert_eq!(tiny_cap.len(), 0);
        check_metrics(&tiny_cap, 0, 0, 0);

        let small = ToolCall {
            name: "write_file".to_string(),
            params: vec![tp("content", true, &"y".repeat(120))],
        };
        for i in 0..40 {
            let _ = tiny_cap.record(&format!("call_cap_{i}"), &small);
        }
        assert!(tiny_cap.total_bytes() <= 16 * 1024);
        check_metrics(&tiny_cap, 0, 0, 0);
    }
}
