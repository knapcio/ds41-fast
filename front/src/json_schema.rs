//! Zero-dependency constrained JSON-schema grammar decoder with per-row MTP/DSpark verify masks.
//!
//! Supported V1 subset (strictly validated; any unsupported constraining keyword returns an
//! explicit error naming the offending keyword so requests never silently fall back to unconstrained):
//! - `response_format` (Chat Completions): `{"type":"text"}`, `{"type":"json_object"}`,
//!   `{"type":"json_schema","json_schema":{"name":...,"schema":...,"strict":...,"description":...}}`
//! - `text.format` (Responses API): `{"type":"text"}`, `{"type":"json_object"}`,
//!   `{"type":"json_schema","name":...,"schema":...,"strict":...,"description":...}`
//! - Schema keywords: `type` (string or non-empty array of primitive type names), `properties`,
//!   `required`, `additionalProperties` (bool; defaults to `true` per JSON Schema), `items`,
//!   `minItems`, `maxItems`, `minLength`, `maxLength`, `minimum`, `maximum`, `exclusiveMinimum`,
//!   `exclusiveMaximum`, `enum`, plus non-constraining annotations (`title`, `description`,
//!   `default`, `$schema`).
//! - Nesting depth cap: 12 containers (enforced identically at compile time and runtime); object
//!   property cap: 128 keys per object (max 512 UTF-8 bytes per declared key); enum cap: 4096
//!   entries; literal trie node cap: 16,384 nodes (shrunk to fit after compilation); max schema
//!   nodes: 1024.
//! - `<think>...</think>` deferral: when `defer_until` is set to the `</think>` token ID, the
//!   grammar stays unarmed (all tokens except EOS allowed so reasoning cannot terminate early with
//!   an empty JSON body) until `</think>` is emitted or drafted, then arms immediately on the very
//!   next token/verify row.

use crate::ffi;
use crate::JsonVal;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex};

pub const MAX_DEPTH: usize = 12;
pub const MAX_PROPERTIES: usize = 128;
pub const MAX_PROP_NAME_BYTES: usize = 512;
pub const MAX_ENUM_ENTRIES: usize = 4096;

#[cfg(test)]
std::thread_local! {
    static TEST_JSON_SCHEMA_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub struct TestJsonSchemaGuard(Option<bool>);

#[cfg(test)]
impl TestJsonSchemaGuard {
    pub fn set(enabled: bool) -> Self {
        let prev = TEST_JSON_SCHEMA_OVERRIDE.with(|c| c.replace(Some(enabled)));
        Self(prev)
    }
}

#[cfg(test)]
impl Drop for TestJsonSchemaGuard {
    fn drop(&mut self) {
        TEST_JSON_SCHEMA_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// Opt-in gate for constrained JSON Schema / `json_object` decoding (`DS41_JSON_SCHEMA=1`).
/// Default off (`0`) preserves Stage 1 behavior (Chat ignores `response_format`; Responses rejects non-text).
pub fn env_json_schema_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_JSON_SCHEMA_OVERRIDE.with(|c| c.get()) {
        return v;
    }
    std::env::var("DS41_JSON_SCHEMA").ok().as_deref() == Some("1")
}
/// Hard cap on total compiled literal-trie nodes (shrunk to fit post-compile -> < 2 MiB resident).
pub const MAX_LITERAL_TRIE_NODES: usize = 16_384;
pub const MAX_SCHEMA_NODES: usize = 1024;
const MAX_WS_RUN: u8 = 8;
const MAX_NUM_BUF: usize = 48;
const MAX_ALLOWED_CACHE_ENTRIES: usize = 256; // <= ~4 MiB at V=129,280
const MAX_INTERNED_STATES: usize = 16_384;
const COMPACT_INTERNED_THRESHOLD: usize = 8_192;

const SUPPORTED_KEYWORDS: &str = "type, properties, required, additionalProperties, items, minItems, maxItems, minLength, maxLength, minimum, maximum, exclusiveMinimum, exclusiveMaximum, enum";

/// Number of `u32` words needed to hold a bitmask over `vocab_size` tokens.
#[inline]
pub fn vocab_words(vocab_size: usize) -> usize {
    vocab_size.div_ceil(32)
}

// ============================================================================
// 0. Exact Arbitrary-Precision Decimal Arithmetic (`DecNum`)
// ============================================================================

/// Exact decimal number `(-1)^neg * int(sig) * 10^exp10`.
/// Invariants:
/// - `sig` holds decimal digits `0..=9` with NO leading zeros and NO trailing zeros.
/// - Zero is represented uniquely as `neg = false, sig = [], exp10 = 0`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DecNum {
    neg: bool,
    sig: Vec<u8>,
    exp10: i64,
}

impl DecNum {
    fn zero() -> Self {
        Self {
            neg: false,
            sig: Vec::new(),
            exp10: 0,
        }
    }

    fn is_zero(&self) -> bool {
        self.sig.is_empty()
    }

    fn is_integer(&self) -> bool {
        self.is_zero() || self.exp10 >= 0
    }

    fn from_raw(neg: bool, raw_digits: &[u8], mut exp10: i64) -> Self {
        let first_nz = raw_digits.iter().position(|&d| d != 0);
        let Some(s) = first_nz else {
            return Self::zero();
        };
        let last_nz = raw_digits.iter().rposition(|&d| d != 0).unwrap();
        let trimmed_trailing = raw_digits.len() - 1 - last_nz;
        exp10 = exp10.saturating_add(trimmed_trailing as i64);
        Self {
            neg,
            sig: raw_digits[s..=last_nz].to_vec(),
            exp10,
        }
    }

    /// Parse a RFC 8259 JSON number spelling into an exact `DecNum`.
    fn parse(s: &str) -> Result<Self, String> {
        let b = s.as_bytes();
        if b.is_empty() {
            return Err("empty number".to_string());
        }
        let mut i = 0usize;
        let neg = if b[i] == b'-' {
            i += 1;
            true
        } else {
            false
        };
        if i >= b.len() {
            return Err(format!("invalid number '{s}'"));
        }
        let mut digits: Vec<u8> = Vec::with_capacity(b.len());
        if b[i] == b'0' {
            digits.push(0);
            i += 1;
        } else if b[i].is_ascii_digit() {
            while i < b.len() && b[i].is_ascii_digit() {
                digits.push(b[i] - b'0');
                i += 1;
            }
        } else {
            return Err(format!("invalid number '{s}'"));
        }
        let mut exp10: i64 = 0;
        if i < b.len() && b[i] == b'.' {
            i += 1;
            let f_start = i;
            while i < b.len() && b[i].is_ascii_digit() {
                digits.push(b[i] - b'0');
                i += 1;
            }
            if i == f_start {
                return Err(format!("invalid fractional number '{s}'"));
            }
            exp10 = exp10
                .checked_sub((i - f_start) as i64)
                .ok_or_else(|| format!("number exponent overflow in '{s}'"))?;
        }
        let all_zero = digits.iter().all(|&d| d == 0);
        if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
            i += 1;
            let exp_neg = if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
                let is_neg = b[i] == b'-';
                i += 1;
                is_neg
            } else {
                false
            };
            let e_start = i;
            let mut e_val: i64 = 0;
            while i < b.len() && b[i].is_ascii_digit() {
                if !all_zero {
                    let d = (b[i] - b'0') as i64;
                    e_val = e_val
                        .checked_mul(10)
                        .and_then(|v| v.checked_add(d))
                        .ok_or_else(|| format!("number exponent out of range in '{s}'"))?;
                    if e_val > 1_000_000 {
                        return Err(format!("number exponent out of range in '{s}'"));
                    }
                }
                i += 1;
            }
            if i == e_start {
                return Err(format!("invalid exponent in '{s}'"));
            }
            if !all_zero {
                let signed_e = if exp_neg { -e_val } else { e_val };
                exp10 = exp10
                    .checked_add(signed_e)
                    .ok_or_else(|| format!("number exponent overflow in '{s}'"))?;
            }
        }
        if i != b.len() {
            return Err(format!("trailing characters in number '{s}'"));
        }
        if all_zero {
            return Ok(Self::zero());
        }
        Ok(Self::from_raw(neg, &digits, exp10))
    }

    /// Power of 10 of the most significant digit (only valid when `!is_zero()`).
    fn mag_exp(&self) -> i64 {
        self.exp10 + (self.sig.len() as i64) - 1
    }

    fn cmp_mag(&self, other: &Self) -> Ordering {
        match (self.is_zero(), other.is_zero()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self
                .mag_exp()
                .cmp(&other.mag_exp())
                .then_with(|| self.sig.cmp(&other.sig)),
        }
    }

    /// Add `+10^{-k}` to `self`, assuming `self` is already a multiple of `10^{-k}` (`self.is_zero() || self.exp10 >= -(k as i64)`).
    fn add_grid_quantum(&self, k: usize) -> Self {
        let s = -(k as i64);
        if self.is_zero() {
            return Self {
                neg: false,
                sig: vec![1],
                exp10: s,
            };
        }
        debug_assert!(self.exp10 >= s);
        let pad_zeros = (self.exp10 - s) as usize;
        let mut digits = Vec::with_capacity(self.sig.len() + pad_zeros + 1);
        digits.extend_from_slice(&self.sig);
        digits.resize(self.sig.len() + pad_zeros, 0u8);
        if !self.neg {
            // Positive + 1 * 10^s: increment magnitude by 1
            let mut carry = 1u8;
            for d in digits.iter_mut().rev() {
                let sum = *d + carry;
                if sum >= 10 {
                    *d = sum - 10;
                    carry = 1;
                } else {
                    *d = sum;
                    carry = 0;
                    break;
                }
            }
            if carry > 0 {
                digits.insert(0, carry);
            }
            Self::from_raw(false, &digits, s)
        } else {
            // Negative + 1 * 10^s: decrement magnitude by 1 (always >= 0 since |self| >= 10^s)
            let mut borrow = 1u8;
            for d in digits.iter_mut().rev() {
                if *d >= borrow {
                    *d -= borrow;
                    borrow = 0;
                    break;
                } else {
                    *d = 10 + *d - borrow;
                    borrow = 1;
                }
            }
            debug_assert_eq!(borrow, 0);
            Self::from_raw(true, &digits, s)
        }
    }

    /// Smallest multiple of `10^{-k}` that is `>= self` (or strictly `> self` if `strict`).
    fn ceil_to_grid(&self, strict: bool, k: usize) -> Self {
        let s = -(k as i64);
        if self.is_zero() {
            return if strict {
                Self {
                    neg: false,
                    sig: vec![1],
                    exp10: s,
                }
            } else {
                Self::zero()
            };
        }
        if self.exp10 >= s {
            // Already an exact multiple of 10^{-k}
            return if strict {
                self.add_grid_quantum(k)
            } else {
                self.clone()
            };
        }
        // Not a multiple of 10^{-k}: remainder below 10^s is strictly non-zero
        let drop_n = (s - self.exp10) as usize;
        if drop_n >= self.sig.len() {
            // 0 < |self| < 10^s
            return if self.neg {
                Self::zero()
            } else {
                Self {
                    neg: false,
                    sig: vec![1],
                    exp10: s,
                }
            };
        }
        let trunc = Self::from_raw(self.neg, &self.sig[..self.sig.len() - drop_n], s);
        if self.neg {
            // Truncation toward zero already moved strictly upward past `self`
            trunc
        } else {
            trunc.add_grid_quantum(k)
        }
    }
}

impl Ord for DecNum {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.is_zero(), other.is_zero()) {
            (true, true) => Ordering::Equal,
            (true, false) => {
                if other.neg {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            }
            (false, true) => {
                if self.neg {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            }
            (false, false) => match (self.neg, other.neg) {
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                (false, false) => self.cmp_mag(other),
                (true, true) => other.cmp_mag(self),
            },
        }
    }
}

impl PartialOrd for DecNum {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Exact test: does the closed grid `[min_pt, max_pt]` of multiples of `10^{-k}` contain at least
/// one point satisfying `lo` and `hi`? Both `min_pt` and `max_pt` MUST be multiples of `10^{-k}`.
fn has_grid_point_in_bounds(
    min_pt: &DecNum,
    max_pt: &DecNum,
    k: usize,
    lo: &Option<(DecNum, bool)>,
    hi: &Option<(DecNum, bool)>,
) -> bool {
    if min_pt > max_pt {
        return false;
    }
    let start_pt = match lo {
        None => min_pt.clone(),
        Some((lv, le)) => match lv.cmp(min_pt) {
            Ordering::Less => min_pt.clone(),
            Ordering::Equal => {
                if *le {
                    min_pt.add_grid_quantum(k)
                } else {
                    min_pt.clone()
                }
            }
            Ordering::Greater => {
                // Fast reject before calling ceil_to_grid (bounds `lv` inside `[min_pt, max_pt]`)
                if lv > max_pt || (lv == max_pt && *le) {
                    return false;
                }
                lv.ceil_to_grid(*le, k)
            }
        },
    };
    if &start_pt > max_pt {
        return false;
    }
    match hi {
        None => true,
        Some((hv, he)) => {
            if *he {
                &start_pt < hv
            } else {
                &start_pt <= hv
            }
        }
    }
}

// ============================================================================
// 1. Compact Literal Trie (Enums + Strict/Open Property Keys)
// ============================================================================

#[derive(Clone, Debug, Default)]
struct LitTrieNode {
    edges: Vec<(u8, u32)>,
    terminal: Option<u16>,
    prop_mask: u128,
}

#[derive(Clone, Debug)]
struct LiteralTrie {
    nodes: Vec<LitTrieNode>,
}

impl LiteralTrie {
    fn new(node_budget: &mut usize) -> Result<Self, String> {
        *node_budget = node_budget.saturating_add(1);
        if *node_budget > MAX_LITERAL_TRIE_NODES {
            return Err(format!(
                "json_schema: total compiled enum/property trie nodes exceed limit of {MAX_LITERAL_TRIE_NODES}"
            ));
        }
        Ok(Self {
            nodes: vec![LitTrieNode::default()],
        })
    }

    fn shrink_to_fit(&mut self) {
        for n in &mut self.nodes {
            n.edges.shrink_to_fit();
        }
        self.nodes.shrink_to_fit();
    }

    fn insert(
        &mut self,
        bytes: &[u8],
        terminal_id: u16,
        prop_bit: u128,
        node_budget: &mut usize,
    ) -> Result<(), String> {
        let mut cur = 0usize;
        self.nodes[cur].prop_mask |= prop_bit;
        for &b in bytes {
            let next = match self.nodes[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                Ok(idx) => self.nodes[cur].edges[idx].1 as usize,
                Err(ins) => {
                    *node_budget = node_budget.saturating_add(1);
                    if *node_budget > MAX_LITERAL_TRIE_NODES {
                        return Err(format!(
                            "json_schema: total compiled enum/property trie nodes exceed limit of {MAX_LITERAL_TRIE_NODES}"
                        ));
                    }
                    let nid = self.nodes.len() as u32;
                    self.nodes.push(LitTrieNode::default());
                    self.nodes[cur].edges.insert(ins, (b, nid));
                    nid as usize
                }
            };
            cur = next;
            self.nodes[cur].prop_mask |= prop_bit;
        }
        self.nodes[cur].terminal = Some(terminal_id);
        Ok(())
    }

    #[inline]
    fn step(&self, node: u32, b: u8) -> Option<u32> {
        let n = &self.nodes[node as usize];
        n.edges
            .binary_search_by_key(&b, |&(eb, _)| eb)
            .ok()
            .map(|idx| n.edges[idx].1)
    }

    #[inline]
    fn step_bytes(&self, mut node: u32, bytes: &[u8]) -> Option<u32> {
        for &b in bytes {
            node = self.step(node, b)?;
        }
        Some(node)
    }

    #[inline]
    fn node(&self, node: u32) -> &LitTrieNode {
        &self.nodes[node as usize]
    }
}

// ============================================================================
// 2. Schema IR & Strict Compiler
// ============================================================================

const TY_OBJECT: u8 = 1 << 0;
const TY_ARRAY: u8 = 1 << 1;
const TY_STRING: u8 = 1 << 2;
const TY_INTEGER: u8 = 1 << 3;
const TY_NUMBER: u8 = 1 << 4;
const TY_BOOLEAN: u8 = 1 << 5;
const TY_NULL: u8 = 1 << 6;
const TY_ANY: u8 =
    TY_OBJECT | TY_ARRAY | TY_STRING | TY_INTEGER | TY_NUMBER | TY_BOOLEAN | TY_NULL;

#[derive(Clone, Debug)]
struct PropEntry {
    name: String,
    schema_idx: u32,
}

#[derive(Clone, Debug)]
struct SchemaNode {
    type_mask: u8,
    props: Vec<PropEntry>,
    req_mask: u128,
    additional: bool,
    /// Trie of canonical JSON-escaped property names INCLUDING closing `"` (for `additional: false`).
    strict_key_trie: Option<u32>,
    /// Trie of decoded UTF-8 property names (for `additional: true` declared property matching).
    raw_key_trie: Option<u32>,
    items: Option<u32>,
    min_items: u64,
    max_items: Option<u64>,
    min_len: u64,
    max_len: Option<u64>,
    lo_bound: Option<(DecNum, bool)>,
    hi_bound: Option<(DecNum, bool)>,
    has_enum: bool,
    /// Trie of canonical JSON-escaped enum string literals INCLUDING closing `"`.
    enum_str_trie: Option<u32>,
    /// Trie of canonical enum number byte spellings.
    enum_num_trie: Option<u32>,
    enum_bool_true: bool,
    enum_bool_false: bool,
    enum_null: bool,
}

impl SchemaNode {
    fn any() -> Self {
        Self {
            type_mask: TY_ANY,
            props: Vec::new(),
            req_mask: 0,
            additional: true,
            strict_key_trie: None,
            raw_key_trie: None,
            items: None,
            min_items: 0,
            max_items: None,
            min_len: 0,
            max_len: None,
            lo_bound: None,
            hi_bound: None,
            has_enum: false,
            enum_str_trie: None,
            enum_num_trie: None,
            enum_bool_true: false,
            enum_bool_false: false,
            enum_null: false,
        }
    }

    fn has_num_bounds(&self) -> bool {
        self.lo_bound.is_some() || self.hi_bound.is_some()
    }
}

#[derive(Clone, Debug)]
pub struct CompiledSchema {
    table: Vec<SchemaNode>,
    lit_tries: Vec<LiteralTrie>,
    any_idx: u32,
    root: u32,
    /// Serialized schema text (for optional `## Response Format:` prompt rendering).
    prompt_repr: String,
}

impl CompiledSchema {
    pub fn any_object() -> Self {
        let any = SchemaNode::any();
        let mut obj = SchemaNode::any();
        obj.type_mask = TY_OBJECT;
        obj.additional = true;
        Self {
            table: vec![any, obj],
            lit_tries: Vec::new(),
            any_idx: 0,
            root: 1,
            prompt_repr: r#"{"type":"object"}"#.to_string(),
        }
    }

    pub fn prompt_repr(&self) -> &str {
        &self.prompt_repr
    }

    pub fn compile_value(schema: &JsonVal) -> Result<Self, String> {
        let mut table = vec![SchemaNode::any()];
        let mut lit_tries = Vec::new();
        let mut byte_budget = 0usize;
        let mut nodes_seen = 1usize; // includes root any_idx
        let (root, unsat_reason) = compile_node(
            schema,
            0,
            true,
            "root",
            &mut table,
            &mut lit_tries,
            &mut byte_budget,
            &mut nodes_seen,
        )?;
        if table[root as usize].type_mask == 0 {
            return Err(unsat_reason.unwrap_or_else(|| {
                "json_schema: schema is unsatisfiable (no valid JSON value matches all constraints)"
                    .to_string()
            }));
        }
        Ok(Self {
            table,
            lit_tries,
            any_idx: 0,
            root,
            prompt_repr: schema.to_json_string(),
        })
    }

    pub fn into_mask(self, vocab: Arc<VocabTrie>, defer_until: Option<u32>) -> SchemaMask {
        SchemaMask::new(self, vocab, defer_until)
    }
}

fn json_escape_with_closing_quote(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() + 1);
    for ch in s.chars() {
        match ch {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\x08' => out.extend_from_slice(b"\\b"),
            '\x0c' => out.extend_from_slice(b"\\f"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            c if (c as u32) < 0x20 => {
                let esc = format!("\\u{:04x}", c as u32);
                out.extend_from_slice(esc.as_bytes());
            }
            c => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out.push(b'"');
    out
}

fn parse_type_bit(name: &str) -> Result<u8, String> {
    match name {
        "object" => Ok(TY_OBJECT),
        "array" => Ok(TY_ARRAY),
        "string" => Ok(TY_STRING),
        "integer" => Ok(TY_INTEGER),
        // Per JSON Schema, every integer is a number.
        "number" => Ok(TY_NUMBER | TY_INTEGER),
        "boolean" => Ok(TY_BOOLEAN),
        "null" => Ok(TY_NULL),
        other => Err(format!(
            "json_schema: unsupported type '{other}' (expected object/array/string/integer/number/boolean/null)"
        )),
    }
}

fn parse_non_neg_u64(kw: &str, v: &JsonVal) -> Result<u64, String> {
    let JsonVal::Num(s) = v else {
        return Err(format!(
            "json_schema: keyword '{kw}' must be a non-negative integer"
        ));
    };
    let dec = DecNum::parse(s)
        .map_err(|_| format!("json_schema: keyword '{kw}' must be a non-negative integer"))?;
    if dec.neg || !dec.is_integer() {
        return Err(format!(
            "json_schema: keyword '{kw}' must be a non-negative integer"
        ));
    }
    if dec.is_zero() {
        return Ok(0);
    }
    let mut acc: u64 = 0;
    for &d in &dec.sig {
        acc = acc
            .checked_mul(10)
            .and_then(|x| x.checked_add(u64::from(d)))
            .ok_or_else(|| format!("json_schema: keyword '{kw}' exceeds u64 range"))?;
    }
    for _ in 0..dec.exp10 {
        acc = acc
            .checked_mul(10)
            .ok_or_else(|| format!("json_schema: keyword '{kw}' exceeds u64 range"))?;
    }
    Ok(acc)
}

fn parse_dec_bound(kw: &str, v: &JsonVal) -> Result<DecNum, String> {
    match v {
        JsonVal::Num(s) => {
            DecNum::parse(s).map_err(|e| format!("json_schema: keyword '{kw}' invalid: {e}"))
        }
        _ => Err(format!("json_schema: keyword '{kw}' must be a finite number")),
    }
}

fn merge_lo_bound(
    cur: Option<(DecNum, bool)>,
    cand: DecNum,
    cand_excl: bool,
) -> Option<(DecNum, bool)> {
    match cur {
        None => Some((cand, cand_excl)),
        Some((prev, prev_excl)) => match cand.cmp(&prev) {
            Ordering::Greater => Some((cand, cand_excl)),
            Ordering::Less => Some((prev, prev_excl)),
            Ordering::Equal => Some((prev, prev_excl || cand_excl)),
        },
    }
}

fn merge_hi_bound(
    cur: Option<(DecNum, bool)>,
    cand: DecNum,
    cand_excl: bool,
) -> Option<(DecNum, bool)> {
    match cur {
        None => Some((cand, cand_excl)),
        Some((prev, prev_excl)) => match cand.cmp(&prev) {
            Ordering::Less => Some((cand, cand_excl)),
            Ordering::Greater => Some((prev, prev_excl)),
            Ordering::Equal => Some((prev, prev_excl || cand_excl)),
        },
    }
}

fn keyword_allowed_for_mask(type_mask: u8, kw: &str) -> bool {
    match kw {
        "type" | "enum" => true,
        "properties" | "required" | "additionalProperties" => (type_mask & TY_OBJECT) != 0,
        "items" | "minItems" | "maxItems" => (type_mask & TY_ARRAY) != 0,
        "minLength" | "maxLength" => (type_mask & TY_STRING) != 0,
        "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => {
            (type_mask & (TY_INTEGER | TY_NUMBER)) != 0
        }
        _ => false,
    }
}

fn compile_node(
    v: &JsonVal,
    depth: usize,
    reachable: bool,
    via: &str,
    table: &mut Vec<SchemaNode>,
    lit_tries: &mut Vec<LiteralTrie>,
    byte_budget: &mut usize,
    nodes_seen: &mut usize,
) -> Result<(u32, Option<String>), String> {
    if reachable && depth > MAX_DEPTH {
        return Err(format!(
            "json_schema: schema nesting exceeds limit of {MAX_DEPTH} levels (via '{via}')"
        ));
    }
    *nodes_seen = nodes_seen.saturating_add(1);
    if *nodes_seen > MAX_SCHEMA_NODES || table.len() >= MAX_SCHEMA_NODES {
        return Err(format!(
            "json_schema: schema exceeds limit of {MAX_SCHEMA_NODES} nodes"
        ));
    }
    let JsonVal::Obj(entries) = v else {
        return Err(format!(
            "json_schema: schema node at '{via}' must be a JSON object"
        ));
    };

    // Check every keyword first so unsupported keywords are always reported loudly by name.
    let mut seen_keys = HashSet::new();
    for (k, _) in entries {
        if !seen_keys.insert(k.as_str()) {
            return Err(format!("json_schema: duplicate keyword '{k}'"));
        }
        match k.as_str() {
            "type"
            | "properties"
            | "required"
            | "additionalProperties"
            | "items"
            | "minItems"
            | "maxItems"
            | "minLength"
            | "maxLength"
            | "minimum"
            | "maximum"
            | "exclusiveMinimum"
            | "exclusiveMaximum"
            | "enum" => {}
            // Non-constraining metadata annotations allowed anywhere (string annotations must be strings)
            "title" | "description" | "$schema" => {
                let val = v.get(k).unwrap();
                if val.as_str().is_none() {
                    return Err(format!("json_schema: keyword '{k}' must be a string"));
                }
            }
            "default" => {}
            other => {
                return Err(format!(
                    "json_schema: keyword '{other}' is not supported (supported keywords: {SUPPORTED_KEYWORDS})"
                ));
            }
        }
    }

    let mut node = SchemaNode::any();
    let mut explicit_type = false;

    if let Some(tv) = v.get("type") {
        explicit_type = true;
        node.type_mask = match tv {
            JsonVal::Str(name) => parse_type_bit(name)?,
            JsonVal::Arr(arr) => {
                if arr.is_empty() {
                    return Err("json_schema: 'type' array must not be empty".to_string());
                }
                let mut mask = 0u8;
                let mut seen_types = HashSet::new();
                for item in arr {
                    let Some(name) = item.as_str() else {
                        return Err(
                            "json_schema: 'type' array entries must be strings".to_string()
                        );
                    };
                    if !seen_types.insert(name) {
                        return Err(format!("json_schema: duplicate type '{name}' in 'type' array"));
                    }
                    mask |= parse_type_bit(name)?;
                }
                mask
            }
            _ => {
                return Err(
                    "json_schema: keyword 'type' must be a string or an array of type strings"
                        .to_string(),
                );
            }
        };
    }

    if explicit_type {
        for (k, _) in entries {
            if matches!(k.as_str(), "title" | "description" | "default" | "$schema") {
                continue;
            }
            if !keyword_allowed_for_mask(node.type_mask, k) {
                return Err(format!(
                    "json_schema: keyword '{k}' is not valid for the declared 'type'"
                ));
            }
        }
    } else {
        for (k, _) in entries {
            if matches!(
                k.as_str(),
                "title" | "description" | "default" | "$schema" | "enum"
            ) {
                continue;
            }
            return Err(format!(
                "json_schema: keyword '{k}' requires an explicit 'type'"
            ));
        }
    }

    // P1-04 / Round 3 P2-02: Align compile-time nesting with runtime container depth (`MAX_DEPTH` containers).
    // At `depth == MAX_DEPTH`, `MAX_DEPTH` containers are already open, so no further object/array
    // can be opened at runtime. Reject container-only schemas; for union/untyped schemas with a
    // feasible scalar alternative (even when container keywords like `maxItems` are also present
    // for the unreachable container branch), strip `TY_OBJECT | TY_ARRAY` and validate container
    // keywords syntactically without recursing into unreachable child schemas.
    let at_depth_cap = !reachable || depth == MAX_DEPTH;
    if reachable && depth == MAX_DEPTH {
        let scalar_mask = node.type_mask & !(TY_OBJECT | TY_ARRAY);
        if scalar_mask == 0 {
            return Err(format!(
                "json_schema: schema nesting exceeds limit of {MAX_DEPTH} containers (via '{via}')"
            ));
        }
        node.type_mask = scalar_mask;
    }

    // Object keywords
    let mut prop_unsat_reasons: Vec<Option<String>> = Vec::new();
    if let Some(pv) = v.get("properties") {
        let JsonVal::Obj(prop_entries) = pv else {
            return Err("json_schema: keyword 'properties' must be an object".to_string());
        };
        if prop_entries.len() > MAX_PROPERTIES {
            return Err(format!(
                "json_schema: object has {} properties, exceeding limit of {MAX_PROPERTIES}",
                prop_entries.len()
            ));
        }
        let mut prop_names = HashSet::new();
        for (pname, pschema) in prop_entries {
            if pname.len() > MAX_PROP_NAME_BYTES {
                return Err(format!(
                    "json_schema: property name length {} exceeds limit of {MAX_PROP_NAME_BYTES} bytes",
                    pname.len()
                ));
            }
            if !prop_names.insert(pname.as_str()) {
                return Err(format!(
                    "json_schema: duplicate property '{pname}' in 'properties'"
                ));
            }
            let (child_idx, child_unsat) = compile_node(
                pschema,
                depth + 1,
                !at_depth_cap,
                "properties",
                table,
                lit_tries,
                byte_budget,
                nodes_seen,
            )?;
            if !at_depth_cap {
                node.props.push(PropEntry {
                    name: pname.clone(),
                    schema_idx: child_idx,
                });
                prop_unsat_reasons.push(child_unsat);
            }
        }
    }

    // `additionalProperties`: bool only, defaulting to `true` per JSON Schema specification.
    node.additional = if let Some(ap) = v.get("additionalProperties") {
        match ap {
            JsonVal::Bool(b) => *b,
            _ => {
                return Err(
                    "json_schema: keyword 'additionalProperties' must be a boolean (schema-valued additionalProperties is not supported)"
                        .to_string(),
                );
            }
        }
    } else {
        true
    };

    let mut req_missing_prop: Option<String> = None;
    let mut req_unsat_reason: Option<String> = None;
    if let Some(rv) = v.get("required") {
        let Some(req_arr) = rv.as_arr() else {
            return Err("json_schema: keyword 'required' must be an array of strings".to_string());
        };
        if req_arr.len() > MAX_PROPERTIES {
            return Err(format!(
                "json_schema: 'required' has {} entries, exceeding limit of {MAX_PROPERTIES}",
                req_arr.len()
            ));
        }
        let mut seen_req = HashSet::with_capacity(req_arr.len());
        for item in req_arr {
            let Some(rname) = item.as_str() else {
                return Err(
                    "json_schema: keyword 'required' entries must be strings".to_string(),
                );
            };
            if !seen_req.insert(rname) {
                return Err(format!("json_schema: duplicate entry '{rname}' in 'required'"));
            }
            if rname.len() > MAX_PROP_NAME_BYTES {
                return Err(format!(
                    "json_schema: required property name length {} exceeds limit of {MAX_PROP_NAME_BYTES} bytes",
                    rname.len()
                ));
            }
            if at_depth_cap {
                continue;
            }
            if let Some(idx) = node.props.iter().position(|p| p.name == rname) {
                node.req_mask |= 1u128 << idx;
                if table[node.props[idx].schema_idx as usize].type_mask == 0
                    && req_unsat_reason.is_none()
                {
                    req_unsat_reason = prop_unsat_reasons
                        .get(idx)
                        .and_then(|r| r.clone())
                        .or_else(|| {
                            Some(format!(
                                "json_schema: required property '{rname}' has an unsatisfiable schema"
                            ))
                        });
                }
            } else if !node.additional {
                if req_missing_prop.is_none() {
                    req_missing_prop = Some(rname.to_string());
                }
            } else {
                if node.props.len() >= MAX_PROPERTIES {
                    return Err(format!(
                        "json_schema: object properties + required exceed limit of {MAX_PROPERTIES}"
                    ));
                }
                let idx = node.props.len();
                node.props.push(PropEntry {
                    name: rname.to_string(),
                    schema_idx: 0, // root any_idx == 0
                });
                prop_unsat_reasons.push(None);
                node.req_mask |= 1u128 << idx;
            }
        }
    }

    // Build compact property-key trie (strict escaped+quote trie when additional=false, raw UTF-8 trie when additional=true).
    if !at_depth_cap && !node.props.is_empty() {
        if !node.additional {
            let mut trie: Option<LiteralTrie> = None;
            for (idx, prop) in node.props.iter().enumerate() {
                // Skip optional properties whose child schema is unsatisfiable so the FSM never starts a dead-end key.
                if table[prop.schema_idx as usize].type_mask == 0 {
                    continue;
                }
                let esc_q = json_escape_with_closing_quote(&prop.name);
                if trie.is_none() {
                    trie = Some(LiteralTrie::new(byte_budget)?);
                }
                trie.as_mut()
                    .unwrap()
                    .insert(&esc_q, idx as u16, 1u128 << idx, byte_budget)?;
            }
            if let Some(mut t) = trie {
                t.shrink_to_fit();
                let tid = lit_tries.len() as u32;
                lit_tries.push(t);
                node.strict_key_trie = Some(tid);
            }
        } else {
            let mut trie = LiteralTrie::new(byte_budget)?;
            for (idx, prop) in node.props.iter().enumerate() {
                trie.insert(prop.name.as_bytes(), idx as u16, 1u128 << idx, byte_budget)?;
            }
            trie.shrink_to_fit();
            let tid = lit_tries.len() as u32;
            lit_tries.push(trie);
            node.raw_key_trie = Some(tid);
        }
    }

    // Array keywords
    let mut item_unsat_reason: Option<String> = None;
    if let Some(iv) = v.get("items") {
        let (item_idx, item_unsat) = compile_node(
            iv,
            depth + 1,
            !at_depth_cap,
            "items",
            table,
            lit_tries,
            byte_budget,
            nodes_seen,
        )?;
        if !at_depth_cap {
            node.items = Some(item_idx);
            item_unsat_reason = item_unsat;
        }
    }
    if let Some(mv) = v.get("minItems") {
        node.min_items = parse_non_neg_u64("minItems", mv)?;
    }
    if let Some(mv) = v.get("maxItems") {
        node.max_items = Some(parse_non_neg_u64("maxItems", mv)?);
    }

    // String keywords
    if let Some(mv) = v.get("minLength") {
        node.min_len = parse_non_neg_u64("minLength", mv)?;
    }
    if let Some(mv) = v.get("maxLength") {
        node.max_len = Some(parse_non_neg_u64("maxLength", mv)?);
    }

    // Exact decimal numeric bounds
    if let Some(mv) = v.get("minimum") {
        node.lo_bound = merge_lo_bound(node.lo_bound, parse_dec_bound("minimum", mv)?, false);
    }
    if let Some(mv) = v.get("exclusiveMinimum") {
        node.lo_bound = merge_lo_bound(
            node.lo_bound,
            parse_dec_bound("exclusiveMinimum", mv)?,
            true,
        );
    }
    if let Some(mv) = v.get("maximum") {
        node.hi_bound = merge_hi_bound(node.hi_bound, parse_dec_bound("maximum", mv)?, false);
    }
    if let Some(mv) = v.get("exclusiveMaximum") {
        node.hi_bound = merge_hi_bound(
            node.hi_bound,
            parse_dec_bound("exclusiveMaximum", mv)?,
            true,
        );
    }

    // Enum (O(N) HashSet deduplication + compiled LiteralTries + compile-time caps)
    // Evaluated BEFORE free-form fixed-point bound validation so representable numeric enum literals
    // like `{"type":"number","minimum":1e100,"enum":[1e100]}` are validated exactly against bounds!
    let mut unsat_reason: Option<String> = None;
    if let Some(ev) = v.get("enum") {
        let Some(arr) = ev.as_arr() else {
            return Err("json_schema: keyword 'enum' must be a non-empty array".to_string());
        };
        if arr.is_empty() {
            return Err("json_schema: keyword 'enum' must not be empty".to_string());
        }
        if arr.len() > MAX_ENUM_ENTRIES {
            return Err(format!(
                "json_schema: 'enum' has {} entries, exceeding limit of {MAX_ENUM_ENTRIES}",
                arr.len()
            ));
        }
        node.has_enum = true;
        let mut inferred_mask = 0u8;
        let mut str_seen: HashSet<Vec<u8>> = HashSet::new();
        let mut num_seen: HashSet<Vec<u8>> = HashSet::new();
        let mut str_trie: Option<LiteralTrie> = None;
        let mut num_trie: Option<LiteralTrie> = None;
        for item in arr {
            match item {
                JsonVal::Str(s) => {
                    if reachable && explicit_type && (node.type_mask & TY_STRING) == 0 {
                        continue;
                    }
                    let char_len = s.chars().count() as u64;
                    if char_len < node.min_len || node.max_len.is_some_and(|mx| char_len > mx) {
                        continue;
                    }
                    if reachable {
                        let esc_q = json_escape_with_closing_quote(s);
                        if str_seen.insert(esc_q.clone()) {
                            if str_trie.is_none() {
                                str_trie = Some(LiteralTrie::new(byte_budget)?);
                            }
                            str_trie.as_mut().unwrap().insert(&esc_q, 0, 1, byte_budget)?;
                        }
                    }
                    inferred_mask |= TY_STRING;
                }
                JsonVal::Num(n) => {
                    if explicit_type && (node.type_mask & (TY_NUMBER | TY_INTEGER)) == 0 {
                        continue;
                    }
                    let dec = DecNum::parse(n)
                        .map_err(|_| format!("json_schema: invalid numeric enum entry '{n}'"))?;
                    let is_int = dec.is_integer();
                    if reachable && explicit_type {
                        let allows_num = (node.type_mask & TY_NUMBER) != 0;
                        let allows_int = (node.type_mask & TY_INTEGER) != 0;
                        if !allows_num && !(allows_int && is_int) {
                            continue;
                        }
                    }
                    if !num_satisfies_bounds(&dec, &node) {
                        continue;
                    }
                    if reachable {
                        let b = n.as_bytes().to_vec();
                        if num_seen.insert(b.clone()) {
                            if num_trie.is_none() {
                                num_trie = Some(LiteralTrie::new(byte_budget)?);
                            }
                            num_trie.as_mut().unwrap().insert(&b, 0, 1, byte_budget)?;
                        }
                    }
                    inferred_mask |= if is_int { TY_INTEGER } else { TY_NUMBER };
                }
                JsonVal::Bool(b) => {
                    if reachable && explicit_type && (node.type_mask & TY_BOOLEAN) == 0 {
                        continue;
                    }
                    if *b {
                        node.enum_bool_true = true;
                    } else {
                        node.enum_bool_false = true;
                    }
                    inferred_mask |= TY_BOOLEAN;
                }
                JsonVal::Null => {
                    if reachable && explicit_type && (node.type_mask & TY_NULL) == 0 {
                        continue;
                    }
                    node.enum_null = true;
                    inferred_mask |= TY_NULL;
                }
                _ => {
                    return Err(
                        "json_schema: keyword 'enum' supports primitive values (string/number/integer/boolean/null) only"
                            .to_string(),
                    );
                }
            }
        }
        if reachable {
            node.type_mask &= inferred_mask;
            if node.type_mask == 0 {
                unsat_reason = Some(
                    "json_schema: no 'enum' entry satisfies the schema type and bounds".to_string(),
                );
            } else {
                if let Some(mut t) = str_trie {
                    t.shrink_to_fit();
                    let tid = lit_tries.len() as u32;
                    lit_tries.push(t);
                    node.enum_str_trie = Some(tid);
                }
                if let Some(mut t) = num_trie {
                    t.shrink_to_fit();
                    let tid = lit_tries.len() as u32;
                    lit_tries.push(t);
                    node.enum_num_trie = Some(tid);
                }
            }
        }
    } else if reachable {
        // Non-enum type-specific branch feasibility: strip unsatisfiable type bits from multi-type
        // unions (including nested container infeasibility), propagating `type_mask == 0` up to
        // parent containers so unions and optional properties prune infeasible branches cleanly.
        if (node.type_mask & TY_OBJECT) != 0 {
            if let Some(rname) = req_missing_prop {
                node.type_mask &= !TY_OBJECT;
                if node.type_mask == 0 {
                    unsat_reason = Some(format!(
                        "json_schema: required property '{rname}' is not declared in 'properties' while additionalProperties is false"
                    ));
                }
            } else if let Some(reason) = req_unsat_reason {
                node.type_mask &= !TY_OBJECT;
                if node.type_mask == 0 {
                    unsat_reason = Some(reason);
                }
            }
        }
        if (node.type_mask & TY_ARRAY) != 0 {
            if let Some(mx) = node.max_items {
                if node.min_items > mx {
                    node.type_mask &= !TY_ARRAY;
                    if node.type_mask == 0 {
                        unsat_reason = Some(format!(
                            "json_schema: minItems ({}) exceeds maxItems ({mx})",
                            node.min_items
                        ));
                    }
                }
            }
            if (node.type_mask & TY_ARRAY) != 0
                && node
                    .items
                    .is_some_and(|ii| table[ii as usize].type_mask == 0)
            {
                if node.min_items > 0 {
                    node.type_mask &= !TY_ARRAY;
                    if node.type_mask == 0 {
                        unsat_reason = item_unsat_reason.or_else(|| {
                            Some("json_schema: array requires items whose schema is unsatisfiable".to_string())
                        });
                    }
                } else {
                    // Empty array `[]` remains valid even when `items` is unsatisfiable.
                    node.max_items = Some(0);
                }
            }
        }
        if (node.type_mask & TY_STRING) != 0 {
            if let Some(mx) = node.max_len {
                if node.min_len > mx {
                    node.type_mask &= !TY_STRING;
                    if node.type_mask == 0 {
                        unsat_reason = Some(format!(
                            "json_schema: minLength ({}) exceeds maxLength ({mx})",
                            node.min_len
                        ));
                    }
                }
            }
        }
        if (node.type_mask & (TY_INTEGER | TY_NUMBER)) != 0 && node.has_num_bounds() {
            // Free-form bounded numeric branch: require at least one representable fixed-point value.
            if let Err(e) = validate_num_bounds(&node) {
                node.type_mask &= !(TY_INTEGER | TY_NUMBER);
                if node.type_mask == 0 {
                    unsat_reason = Some(e);
                }
            }
        }
    }

    if !reachable {
        return Ok((0, None));
    }
    if table.len() >= MAX_SCHEMA_NODES {
        return Err(format!(
            "json_schema: schema exceeds limit of {MAX_SCHEMA_NODES} nodes"
        ));
    }
    let idx = table.len() as u32;
    table.push(node);
    Ok((idx, unsat_reason))
}

fn validate_num_bounds(node: &SchemaNode) -> Result<(), String> {
    if let (Some((lv, le)), Some((hv, he))) = (&node.lo_bound, &node.hi_bound) {
        if lv > hv || (lv == hv && (*le || *he)) {
            return Err(
                "json_schema: numeric bounds are unsatisfiable (lower > upper)".to_string(),
            );
        }
    }
    let is_int_only = (node.type_mask & TY_NUMBER) == 0;
    // Verify at least one fixed-point number within MAX_NUM_BUF satisfies the bounds.
    let any_start = b"-0123456789".iter().any(|&b| {
        let buf = [b];
        num_prefix_feasible(&buf, NumStage::from_first_byte(b), is_int_only, node)
    });
    if !any_start {
        return if is_int_only {
            Err("json_schema: integer bounds contain no representable valid integer".to_string())
        } else {
            Err("json_schema: numeric bounds contain no representable fixed-point value within supported precision".to_string())
        };
    }
    Ok(())
}

fn num_satisfies_bounds(val: &DecNum, node: &SchemaNode) -> bool {
    if let Some((lv, le)) = &node.lo_bound {
        if *le {
            if val <= lv {
                return false;
            }
        } else if val < lv {
            return false;
        }
    }
    if let Some((hv, he)) = &node.hi_bound {
        if *he {
            if val >= hv {
                return false;
            }
        } else if val > hv {
            return false;
        }
    }
    true
}

/// Compile Chat Completions `response_format`:
/// - `{"type":"text"}` -> `Ok(None)`
/// - `{"type":"json_object"}` -> `Ok(Some(CompiledSchema::any_object()))`
/// - `{"type":"json_schema","json_schema":{"name":...,"schema":...}}` -> `Ok(Some(...))`
pub fn compile_chat_response_format(rf: &JsonVal) -> Result<Option<CompiledSchema>, String> {
    let JsonVal::Obj(entries) = rf else {
        return Err("response_format must be a JSON object".to_string());
    };
    let Some(kind) = rf.get("type").and_then(JsonVal::as_str) else {
        return Err(
            "response_format.type must be a string ('text', 'json_object', or 'json_schema')"
                .to_string(),
        );
    };
    match kind {
        "text" => {
            for (k, v) in entries {
                if k != "type" && !matches!(v, JsonVal::Null) {
                    return Err(format!(
                        "response_format: unexpected field '{k}' for type 'text'"
                    ));
                }
            }
            Ok(None)
        }
        "json_object" => {
            for (k, v) in entries {
                if k != "type" && !matches!(v, JsonVal::Null) {
                    return Err(format!(
                        "response_format: unexpected field '{k}' for type 'json_object'"
                    ));
                }
            }
            Ok(Some(CompiledSchema::any_object()))
        }
        "json_schema" => {
            for (k, v) in entries {
                if !matches!(k.as_str(), "type" | "json_schema") && !matches!(v, JsonVal::Null) {
                    return Err(format!(
                        "response_format: unexpected field '{k}' for type 'json_schema'"
                    ));
                }
            }
            let Some(js_obj @ JsonVal::Obj(js_entries)) = rf.get("json_schema") else {
                return Err(
                    "response_format.json_schema must be an object containing 'name' and 'schema'"
                        .to_string(),
                );
            };
            compile_json_schema_wrapper(js_obj, js_entries, "response_format.json_schema", false)
                .map(Some)
        }
        other => Err(format!(
            "response_format.type '{other}' is not supported (expected 'text', 'json_object', or 'json_schema')"
        )),
    }
}

/// Compile Responses API `text.format`:
/// - `{"type":"text"}` -> `Ok(None)`
/// - `{"type":"json_object"}` -> `Ok(Some(CompiledSchema::any_object()))`
/// - `{"type":"json_schema","name":...,"schema":...,"strict":...,"description":...}` -> `Ok(Some(...))`
pub fn compile_responses_text_format(tf: &JsonVal) -> Result<Option<CompiledSchema>, String> {
    let JsonVal::Obj(entries) = tf else {
        return Err("text.format must be a JSON object".to_string());
    };
    let Some(kind) = tf.get("type").and_then(JsonVal::as_str) else {
        return Err(
            "text.format.type must be a string ('text', 'json_object', or 'json_schema')"
                .to_string(),
        );
    };
    match kind {
        "text" => {
            for (k, v) in entries {
                if k != "type" && !matches!(v, JsonVal::Null) {
                    return Err(format!(
                        "text.format: unexpected field '{k}' for type 'text'"
                    ));
                }
            }
            Ok(None)
        }
        "json_object" => {
            for (k, v) in entries {
                if k != "type" && !matches!(v, JsonVal::Null) {
                    return Err(format!(
                        "text.format: unexpected field '{k}' for type 'json_object'"
                    ));
                }
            }
            Ok(Some(CompiledSchema::any_object()))
        }
        "json_schema" => {
            compile_json_schema_wrapper(tf, entries, "text.format", true).map(Some)
        }
        other => Err(format!(
            "text.format.type '{other}' is not supported (expected 'text', 'json_object', or 'json_schema')"
        )),
    }
}

fn compile_json_schema_wrapper(
    wrapper: &JsonVal,
    entries: &[(String, JsonVal)],
    path: &str,
    allow_type_field: bool,
) -> Result<CompiledSchema, String> {
    for (k, v) in entries {
        if matches!(v, JsonVal::Null) {
            continue;
        }
        let ok = matches!(k.as_str(), "name" | "schema" | "strict" | "description")
            || (allow_type_field && k == "type");
        if !ok {
            return Err(format!("{path}: unsupported field '{k}'"));
        }
    }
    let name_ok = wrapper
        .get("name")
        .and_then(JsonVal::as_str)
        .is_some_and(|s| !s.is_empty());
    if !name_ok {
        return Err(format!("{path}.name must be a non-empty string"));
    }
    if let Some(strict) = wrapper.get("strict").filter(|v| !matches!(v, JsonVal::Null)) {
        if strict.as_bool().is_none() {
            return Err(format!("{path}.strict must be a boolean"));
        }
    }
    if let Some(desc) = wrapper
        .get("description")
        .filter(|v| !matches!(v, JsonVal::Null))
    {
        if desc.as_str().is_none() {
            return Err(format!("{path}.description must be a string"));
        }
    }
    let Some(schema) = wrapper.get("schema") else {
        return Err(format!("{path}.schema is required"));
    };
    CompiledSchema::compile_value(schema)
}

// ============================================================================
// 3. Byte-Level Continuation-Stack JSON Machine
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum StrMode {
    Normal,
    Escape,
    /// Reading 4 hex digits after `\u`.
    UnicodeHex { rem: u8, acc: u16 },
    /// After high surrogate `\uD800..=\uDBFF`, next byte MUST be `\`.
    SurrogateBackslash { hi: u16 },
    /// After `\uD800..=\uDBFF\`, next byte MUST be `u`.
    SurrogateU { hi: u16 },
    /// Reading 4 hex digits of low surrogate `\uDC00..=\uDFFF`.
    LowSurrogateHex { hi: u16, rem: u8, acc: u16 },
    /// Reading continuation bytes of a raw UTF-8 multi-byte character.
    Utf8Cont { rem: u8, min_next: u8, max_next: u8 },
}

enum StrStep {
    Close,
    Continue {
        next: StrMode,
        raw_byte: Option<u8>,
    },
    Char {
        next: StrMode,
        utf8: [u8; 4],
        utf8_len: u8,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum NumStage {
    Start,
    AfterMinus,
    Zero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

impl NumStage {
    fn from_first_byte(b: u8) -> Self {
        match b {
            b'-' => NumStage::AfterMinus,
            b'0' => NumStage::Zero,
            _ => NumStage::IntDigits,
        }
    }

    fn can_end(self) -> bool {
        matches!(
            self,
            NumStage::Zero | NumStage::IntDigits | NumStage::FracDigits | NumStage::ExpDigits
        )
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Frame {
    DocEnd,
    Value {
        si: u32,
    },
    Lit {
        bytes: &'static [u8],
        pos: u8,
    },
    Str {
        si: u32,
        mode: StrMode,
        len: u64,
    },
    /// Enum string backed by `SchemaNode::enum_str_trie` (stores canonical escaped literal + closing `"`).
    StrEnum {
        si: u32,
        node: u32,
    },
    Num {
        si: u32,
        is_int_only: bool,
        stage: NumStage,
        buf: Vec<u8>, // Non-empty only when schema has numeric bounds
    },
    /// Enum number backed by `SchemaNode::enum_num_trie`.
    NumEnum {
        si: u32,
        node: u32,
    },
    ObjStart {
        si: u32,
    },
    ObjNextKey {
        si: u32,
        seen: u128,
    },
    /// Strict object key (`additionalProperties: false`) backed by `strict_key_trie` (escaped + closing `"`).
    ObjKeyStrict {
        si: u32,
        seen: u128,
        node: u32,
    },
    /// Open object key (`additionalProperties: true`) matching decoded UTF-8 incrementally against `raw_key_trie`.
    ObjKeyAny {
        si: u32,
        seen: u128,
        mode: StrMode,
        trie_node: Option<u32>,
    },
    ObjColon {
        si: u32,
        seen: u128,
        val_si: u32,
    },
    ObjAfterVal {
        si: u32,
        seen: u128,
    },
    ArrStart {
        si: u32,
    },
    ArrAfterVal {
        si: u32,
        count: u64,
    },
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct Machine {
    stack: Vec<Frame>,
    ws: u8,
}

#[inline]
fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

#[inline]
fn is_hex(b: u8) -> bool {
    b.is_ascii_hexdigit()
}

fn hex_val(b: u8) -> u16 {
    match b {
        b'0'..=b'9' => (b - b'0') as u16,
        b'a'..=b'f' => (b - b'a' + 10) as u16,
        b'A'..=b'F' => (b - b'A' + 10) as u16,
        _ => 0,
    }
}

fn container_depth(stack: &[Frame]) -> usize {
    stack
        .iter()
        .filter(|f| {
            matches!(
                f,
                Frame::ObjStart { .. }
                    | Frame::ObjNextKey { .. }
                    | Frame::ObjKeyStrict { .. }
                    | Frame::ObjKeyAny { .. }
                    | Frame::ObjColon { .. }
                    | Frame::ObjAfterVal { .. }
                    | Frame::ArrStart { .. }
                    | Frame::ArrAfterVal { .. }
            )
        })
        .count()
}

/// Step a single UTF-8 / JSON-escape string byte with exact UTF-16 surrogate-pair enforcement
/// and zero dead-end hex prefixes.
fn step_str_byte(mode: StrMode, b: u8) -> Result<StrStep, ()> {
    match mode {
        StrMode::Normal => {
            if b == b'"' {
                return Ok(StrStep::Close);
            }
            if b == b'\\' {
                return Ok(StrStep::Continue {
                    next: StrMode::Escape,
                    raw_byte: None,
                });
            }
            if b < 0x20 {
                return Err(());
            }
            if b < 0x80 {
                return Ok(StrStep::Char {
                    next: StrMode::Normal,
                    utf8: [b, 0, 0, 0],
                    utf8_len: 1,
                });
            }
            // UTF-8 lead bytes per RFC 3629
            let next = match b {
                0xC2..=0xDF => StrMode::Utf8Cont {
                    rem: 1,
                    min_next: 0x80,
                    max_next: 0xBF,
                },
                0xE0 => StrMode::Utf8Cont {
                    rem: 2,
                    min_next: 0xA0,
                    max_next: 0xBF,
                },
                0xE1..=0xEC | 0xEE..=0xEF => StrMode::Utf8Cont {
                    rem: 2,
                    min_next: 0x80,
                    max_next: 0xBF,
                },
                0xED => StrMode::Utf8Cont {
                    rem: 2,
                    min_next: 0x80,
                    max_next: 0x9F,
                },
                0xF0 => StrMode::Utf8Cont {
                    rem: 3,
                    min_next: 0x90,
                    max_next: 0xBF,
                },
                0xF1..=0xF3 => StrMode::Utf8Cont {
                    rem: 3,
                    min_next: 0x80,
                    max_next: 0xBF,
                },
                0xF4 => StrMode::Utf8Cont {
                    rem: 3,
                    min_next: 0x80,
                    max_next: 0x8F,
                },
                _ => return Err(()),
            };
            Ok(StrStep::Continue {
                next,
                raw_byte: Some(b),
            })
        }
        StrMode::Escape => {
            let decoded = match b {
                b'"' => b'"',
                b'\\' => b'\\',
                b'/' => b'/',
                b'b' => 0x08,
                b'f' => 0x0C,
                b'n' => b'\n',
                b'r' => b'\r',
                b't' => b'\t',
                b'u' => {
                    return Ok(StrStep::Continue {
                        next: StrMode::UnicodeHex { rem: 4, acc: 0 },
                        raw_byte: None,
                    });
                }
                _ => return Err(()),
            };
            Ok(StrStep::Char {
                next: StrMode::Normal,
                utf8: [decoded, 0, 0, 0],
                utf8_len: 1,
            })
        }
        StrMode::UnicodeHex { rem, acc } => {
            if !is_hex(b) {
                return Err(());
            }
            let new_acc = (acc << 4) | hex_val(b);
            // Early prune lone low surrogates `\uDCxx..=\uDFxx` as soon as second hex digit arrives
            if rem == 3 && matches!(new_acc, 0xDC..=0xDF) {
                return Err(());
            }
            if rem > 1 {
                return Ok(StrStep::Continue {
                    next: StrMode::UnicodeHex {
                        rem: rem - 1,
                        acc: new_acc,
                    },
                    raw_byte: None,
                });
            }
            if (0xD800..=0xDBFF).contains(&new_acc) {
                return Ok(StrStep::Continue {
                    next: StrMode::SurrogateBackslash { hi: new_acc },
                    raw_byte: None,
                });
            }
            if (0xDC00..=0xDFFF).contains(&new_acc) {
                return Err(());
            }
            let ch = char::from_u32(new_acc as u32).ok_or(())?;
            let mut utf8 = [0u8; 4];
            let len = ch.encode_utf8(&mut utf8).len() as u8;
            Ok(StrStep::Char {
                next: StrMode::Normal,
                utf8,
                utf8_len: len,
            })
        }
        StrMode::SurrogateBackslash { hi } => {
            if b != b'\\' {
                return Err(());
            }
            Ok(StrStep::Continue {
                next: StrMode::SurrogateU { hi },
                raw_byte: None,
            })
        }
        StrMode::SurrogateU { hi } => {
            if b != b'u' {
                return Err(());
            }
            Ok(StrStep::Continue {
                next: StrMode::LowSurrogateHex {
                    hi,
                    rem: 4,
                    acc: 0,
                },
                raw_byte: None,
            })
        }
        StrMode::LowSurrogateHex { hi, rem, acc } => {
            if !is_hex(b) {
                return Err(());
            }
            let hv = hex_val(b);
            // Early prune invalid low-surrogate hex digits so no dead-end prefix is ever admitted
            if rem == 4 && hv != 0xD {
                return Err(());
            }
            if rem == 3 && !matches!(hv, 0xC..=0xF) {
                return Err(());
            }
            let new_acc = (acc << 4) | hv;
            if rem > 1 {
                return Ok(StrStep::Continue {
                    next: StrMode::LowSurrogateHex {
                        hi,
                        rem: rem - 1,
                        acc: new_acc,
                    },
                    raw_byte: None,
                });
            }
            if !(0xDC00..=0xDFFF).contains(&new_acc) {
                return Err(());
            }
            let cp = 0x10000u32 + (((hi as u32 - 0xD800) << 10) | (new_acc as u32 - 0xDC00));
            let ch = char::from_u32(cp).ok_or(())?;
            let mut utf8 = [0u8; 4];
            let len = ch.encode_utf8(&mut utf8).len() as u8;
            Ok(StrStep::Char {
                next: StrMode::Normal,
                utf8,
                utf8_len: len,
            })
        }
        StrMode::Utf8Cont {
            rem,
            min_next,
            max_next,
        } => {
            if b < min_next || b > max_next {
                return Err(());
            }
            if rem == 1 {
                Ok(StrStep::Char {
                    next: StrMode::Normal,
                    utf8: [b, 0, 0, 0],
                    utf8_len: 1,
                })
            } else {
                Ok(StrStep::Continue {
                    next: StrMode::Utf8Cont {
                        rem: rem - 1,
                        min_next: 0x80,
                        max_next: 0xBF,
                    },
                    raw_byte: Some(b),
                })
            }
        }
    }
}

/// Exact fixed-point reachability check for bounded integers and bounded decimals within
/// `MAX_NUM_BUF` bytes. Sound AND complete: returns `true` iff at least one valid continuation
/// (of length `<= MAX_NUM_BUF`) exists that satisfies `node.lo_bound` and `node.hi_bound`.
fn num_prefix_feasible(
    buf: &[u8],
    stage: NumStage,
    is_int_only: bool,
    node: &SchemaNode,
) -> bool {
    if !node.has_num_bounds() || buf.is_empty() {
        return true;
    }
    if buf.len() > MAX_NUM_BUF {
        return false;
    }
    let rem = MAX_NUM_BUF - buf.len();

    // Case 1: bare `-` -> feasible iff at least one next digit `0..=9` is feasible!
    if buf == b"-" {
        if rem == 0 {
            return false;
        }
        return (b'0'..=b'9').any(|d| {
            let two = [b'-', d];
            let next_st = if d == b'0' {
                NumStage::Zero
            } else {
                NumStage::IntDigits
            };
            num_prefix_feasible(&two, next_st, is_int_only, node)
        });
    }

    // Case 2: `0` or `-0` (no decimal point yet)
    if buf == b"0" || buf == b"-0" {
        if is_int_only || rem < 2 {
            return num_satisfies_bounds(&DecNum::zero(), node);
        }
        let k = rem - 1;
        let nines = vec![9u8; k];
        let edge = DecNum::from_raw(false, &nines, -(k as i64)); // 1 - 10^{-k}
        return if buf == b"0" {
            has_grid_point_in_bounds(&DecNum::zero(), &edge, k, &node.lo_bound, &node.hi_bound)
        } else {
            let neg_edge = DecNum {
                neg: true,
                sig: edge.sig,
                exp10: edge.exp10,
            };
            has_grid_point_in_bounds(
                &neg_edge,
                &DecNum::zero(),
                k,
                &node.lo_bound,
                &node.hi_bound,
            )
        };
    }

    let neg = buf[0] == b'-';
    let body = &buf[usize::from(neg)..];

    // Case 3: has decimal point (AfterDot / FracDigits)
    if let Some(dot_idx) = body.iter().position(|&c| c == b'.') {
        if stage == NumStage::AfterDot && rem == 0 {
            return false;
        }
        let int_part = &body[..dot_idx];
        let frac_part = &body[dot_idx + 1..];
        let f = frac_part.len();
        let k = f + rem;

        let mut min_d = Vec::with_capacity(int_part.len() + f);
        for &c in int_part {
            min_d.push(c - b'0');
        }
        for &c in frac_part {
            min_d.push(c - b'0');
        }
        let mag_min = DecNum::from_raw(false, &min_d, -(f as i64));

        let mut max_d = Vec::with_capacity(min_d.len() + rem);
        max_d.extend_from_slice(&min_d);
        max_d.resize(min_d.len() + rem, 9u8);
        let mag_max = DecNum::from_raw(false, &max_d, -(k as i64));

        return if !neg {
            has_grid_point_in_bounds(&mag_min, &mag_max, k, &node.lo_bound, &node.hi_bound)
        } else {
            let lo_pt = DecNum::from_raw(true, &max_d, -(k as i64));
            let hi_pt = DecNum::from_raw(true, &min_d, -(f as i64));
            has_grid_point_in_bounds(&lo_pt, &hi_pt, k, &node.lo_bound, &node.hi_bound)
        };
    }

    // Case 4: non-zero integer prefix without decimal point (`IntDigits`)
    let mut base_d: Vec<u8> = Vec::with_capacity(body.len());
    for &c in body {
        base_d.push(c - b'0');
    }
    for d in 0..=rem {
        let rem2 = rem - d;
        let k = if is_int_only || rem2 < 2 { 0 } else { rem2 - 1 };

        let mut min_d = Vec::with_capacity(base_d.len() + d);
        min_d.extend_from_slice(&base_d);
        min_d.resize(base_d.len() + d, 0u8);
        let mag_min = DecNum::from_raw(false, &min_d, 0);

        let mut max_d = Vec::with_capacity(base_d.len() + d + k);
        max_d.extend_from_slice(&base_d);
        max_d.resize(base_d.len() + d + k, 9u8);
        let mag_max = DecNum::from_raw(false, &max_d, -(k as i64));

        if !neg {
            if let Some((hv, he)) = &node.hi_bound {
                if &mag_min > hv || (*he && &mag_min == hv) {
                    break;
                }
            }
            if has_grid_point_in_bounds(&mag_min, &mag_max, k, &node.lo_bound, &node.hi_bound) {
                return true;
            }
        } else {
            let hi_pt = DecNum::from_raw(true, &min_d, 0);
            if let Some((lv, le)) = &node.lo_bound {
                if &hi_pt < lv || (*le && &hi_pt == lv) {
                    break;
                }
            }
            let lo_pt = DecNum::from_raw(true, &max_d, -(k as i64));
            if has_grid_point_in_bounds(&lo_pt, &hi_pt, k, &node.lo_bound, &node.hi_bound) {
                return true;
            }
        }
    }
    false
}

fn num_can_finish(stage: NumStage, buf: &[u8], node: &SchemaNode) -> bool {
    if !stage.can_end() {
        return false;
    }
    if !node.has_num_bounds() {
        return true;
    }
    let Ok(s) = std::str::from_utf8(buf) else {
        return false;
    };
    let Ok(dec) = DecNum::parse(s) else {
        return false;
    };
    num_satisfies_bounds(&dec, node)
}

fn step_num_stage(
    stage: NumStage,
    is_int_only: bool,
    allow_exp: bool,
    b: u8,
) -> Option<NumStage> {
    match stage {
        NumStage::Start => match b {
            b'-' => Some(NumStage::AfterMinus),
            b'0' => Some(NumStage::Zero),
            b'1'..=b'9' => Some(NumStage::IntDigits),
            _ => None,
        },
        NumStage::AfterMinus => match b {
            b'0' => Some(NumStage::Zero),
            b'1'..=b'9' => Some(NumStage::IntDigits),
            _ => None,
        },
        NumStage::Zero => match b {
            b'.' if !is_int_only => Some(NumStage::AfterDot),
            b'e' | b'E' if !is_int_only && allow_exp => Some(NumStage::AfterExp),
            _ => None,
        },
        NumStage::IntDigits => match b {
            b'0'..=b'9' => Some(NumStage::IntDigits),
            b'.' if !is_int_only => Some(NumStage::AfterDot),
            b'e' | b'E' if !is_int_only && allow_exp => Some(NumStage::AfterExp),
            _ => None,
        },
        NumStage::AfterDot => match b {
            b'0'..=b'9' => Some(NumStage::FracDigits),
            _ => None,
        },
        NumStage::FracDigits => match b {
            b'0'..=b'9' => Some(NumStage::FracDigits),
            b'e' | b'E' if allow_exp => Some(NumStage::AfterExp),
            _ => None,
        },
        NumStage::AfterExp => match b {
            b'+' | b'-' => Some(NumStage::AfterExpSign),
            b'0'..=b'9' => Some(NumStage::ExpDigits),
            _ => None,
        },
        NumStage::AfterExpSign => match b {
            b'0'..=b'9' => Some(NumStage::ExpDigits),
            _ => None,
        },
        NumStage::ExpDigits => match b {
            b'0'..=b'9' => Some(NumStage::ExpDigits),
            _ => None,
        },
    }
}

fn feed_byte(compiled: &CompiledSchema, mut m: Machine, b: u8) -> Option<Machine> {
    let table = &compiled.table;
    let tries = &compiled.lit_tries;
    let any_idx = compiled.any_idx;
    loop {
        let top = m.stack.last()?.clone();
        match top {
            Frame::DocEnd => {
                // Once document is closed, reject trailing bytes (document is complete).
                return None;
            }
            Frame::Value { si } => {
                if is_json_ws(b) {
                    if m.ws >= MAX_WS_RUN {
                        return None;
                    }
                    m.ws += 1;
                    return Some(m);
                }
                m.ws = 0;
                let node = &table[si as usize];
                m.stack.pop();
                match b {
                    b'{' if (node.type_mask & TY_OBJECT) != 0 => {
                        if container_depth(&m.stack) >= MAX_DEPTH {
                            return None;
                        }
                        m.stack.push(Frame::ObjStart { si });
                        return Some(m);
                    }
                    b'[' if (node.type_mask & TY_ARRAY) != 0 => {
                        if container_depth(&m.stack) >= MAX_DEPTH {
                            return None;
                        }
                        m.stack.push(Frame::ArrStart { si });
                        return Some(m);
                    }
                    b'"' if (node.type_mask & TY_STRING) != 0 => {
                        if node.has_enum {
                            let _tid = node.enum_str_trie?;
                            m.stack.push(Frame::StrEnum { si, node: 0 });
                        } else {
                            m.stack.push(Frame::Str {
                                si,
                                mode: StrMode::Normal,
                                len: 0,
                            });
                        }
                        return Some(m);
                    }
                    b'-' | b'0'..=b'9' if (node.type_mask & (TY_INTEGER | TY_NUMBER)) != 0 => {
                        if node.has_enum {
                            let tid = node.enum_num_trie?;
                            let next = tries[tid as usize].step(0, b)?;
                            m.stack.push(Frame::NumEnum { si, node: next });
                            return Some(m);
                        }
                        let is_int_only = (node.type_mask & TY_NUMBER) == 0;
                        let allow_exp = !node.has_num_bounds();
                        let st = step_num_stage(NumStage::Start, is_int_only, allow_exp, b)?;
                        let buf = if node.has_num_bounds() {
                            vec![b]
                        } else {
                            Vec::new()
                        };
                        if !num_prefix_feasible(&buf, st, is_int_only, node) {
                            return None;
                        }
                        m.stack.push(Frame::Num {
                            si,
                            is_int_only,
                            stage: st,
                            buf,
                        });
                        return Some(m);
                    }
                    b't' if (node.type_mask & TY_BOOLEAN) != 0
                        && (!node.has_enum || node.enum_bool_true) =>
                    {
                        m.stack.push(Frame::Lit {
                            bytes: b"true",
                            pos: 1,
                        });
                        return Some(m);
                    }
                    b'f' if (node.type_mask & TY_BOOLEAN) != 0
                        && (!node.has_enum || node.enum_bool_false) =>
                    {
                        m.stack.push(Frame::Lit {
                            bytes: b"false",
                            pos: 1,
                        });
                        return Some(m);
                    }
                    b'n' if (node.type_mask & TY_NULL) != 0
                        && (!node.has_enum || node.enum_null) =>
                    {
                        m.stack.push(Frame::Lit {
                            bytes: b"null",
                            pos: 1,
                        });
                        return Some(m);
                    }
                    _ => return None,
                }
            }
            Frame::Lit { bytes, pos } => {
                if b != bytes[pos as usize] {
                    return None;
                }
                let next_pos = pos + 1;
                m.stack.pop();
                if (next_pos as usize) < bytes.len() {
                    m.stack.push(Frame::Lit {
                        bytes,
                        pos: next_pos,
                    });
                }
                m.ws = 0;
                return Some(m);
            }
            Frame::Str { si, mode, len } => {
                let node = &table[si as usize];
                match step_str_byte(mode, b).ok()? {
                    StrStep::Close => {
                        if len < node.min_len {
                            return None;
                        }
                        m.stack.pop();
                        m.ws = 0;
                        return Some(m);
                    }
                    StrStep::Continue { next, .. } => {
                        if let Some(mx) = node.max_len {
                            if len >= mx {
                                return None;
                            }
                        }
                        *m.stack.last_mut().unwrap() = Frame::Str {
                            si,
                            mode: next,
                            len,
                        };
                        m.ws = 0;
                        return Some(m);
                    }
                    StrStep::Char { next, .. } => {
                        let next_len = len + 1;
                        if let Some(mx) = node.max_len {
                            if next_len > mx {
                                return None;
                            }
                        }
                        // Canonicalize unbounded tail length so states collapse to O(1) interned states!
                        let canon_len = if node.max_len.is_none() && next_len >= node.min_len {
                            node.min_len
                        } else {
                            next_len
                        };
                        *m.stack.last_mut().unwrap() = Frame::Str {
                            si,
                            mode: next,
                            len: canon_len,
                        };
                        m.ws = 0;
                        return Some(m);
                    }
                }
            }
            Frame::StrEnum { si, node: tnode } => {
                let tid = table[si as usize].enum_str_trie?;
                let trie = &tries[tid as usize];
                let next = trie.step(tnode, b)?;
                if trie.node(next).terminal.is_some() {
                    // Terminal ONLY occurs on the final closing `"` (escaped `\"` is an internal node!).
                    m.stack.pop();
                } else {
                    *m.stack.last_mut().unwrap() = Frame::StrEnum { si, node: next };
                }
                m.ws = 0;
                return Some(m);
            }
            Frame::Num {
                si,
                is_int_only,
                stage,
                mut buf,
            } => {
                let node = &table[si as usize];
                let allow_exp = !node.has_num_bounds();
                if let Some(next_stage) = step_num_stage(stage, is_int_only, allow_exp, b) {
                    if node.has_num_bounds() {
                        if buf.len() >= MAX_NUM_BUF {
                            return None;
                        }
                        buf.push(b);
                        if !num_prefix_feasible(&buf, next_stage, is_int_only, node) {
                            return None;
                        }
                    }
                    *m.stack.last_mut().unwrap() = Frame::Num {
                        si,
                        is_int_only,
                        stage: next_stage,
                        buf,
                    };
                    m.ws = 0;
                    return Some(m);
                }
                if !num_can_finish(stage, &buf, node) {
                    return None;
                }
                m.stack.pop();
                m.ws = 0;
                if matches!(m.stack.last(), Some(Frame::DocEnd)) && is_json_ws(b) {
                    return Some(m);
                }
                continue;
            }
            Frame::NumEnum { si, node: tnode } => {
                let tid = table[si as usize].enum_num_trie?;
                let trie = &tries[tid as usize];
                if let Some(next) = trie.step(tnode, b) {
                    *m.stack.last_mut().unwrap() = Frame::NumEnum { si, node: next };
                    m.ws = 0;
                    return Some(m);
                }
                trie.node(tnode).terminal?;
                m.stack.pop();
                m.ws = 0;
                if matches!(m.stack.last(), Some(Frame::DocEnd)) && is_json_ws(b) {
                    return Some(m);
                }
                continue;
            }
            Frame::ObjStart { si } => {
                if is_json_ws(b) {
                    if m.ws >= MAX_WS_RUN {
                        return None;
                    }
                    m.ws += 1;
                    return Some(m);
                }
                m.ws = 0;
                let node = &table[si as usize];
                if b == b'}' {
                    if node.req_mask != 0 {
                        return None;
                    }
                    m.stack.pop();
                    return Some(m);
                }
                if b == b'"' {
                    m.stack.pop();
                    if !node.additional {
                        node.strict_key_trie?;
                        m.stack.push(Frame::ObjKeyStrict {
                            si,
                            seen: 0,
                            node: 0,
                        });
                    } else {
                        m.stack.push(Frame::ObjKeyAny {
                            si,
                            seen: 0,
                            mode: StrMode::Normal,
                            trie_node: node.raw_key_trie.map(|_| 0u32),
                        });
                    }
                    return Some(m);
                }
                return None;
            }
            Frame::ObjNextKey { si, seen } => {
                if is_json_ws(b) {
                    if m.ws >= MAX_WS_RUN {
                        return None;
                    }
                    m.ws += 1;
                    return Some(m);
                }
                m.ws = 0;
                if b != b'"' {
                    return None;
                }
                let node = &table[si as usize];
                m.stack.pop();
                if !node.additional {
                    m.stack.push(Frame::ObjKeyStrict {
                        si,
                        seen,
                        node: 0,
                    });
                } else {
                    m.stack.push(Frame::ObjKeyAny {
                        si,
                        seen,
                        mode: StrMode::Normal,
                        trie_node: node.raw_key_trie.map(|_| 0u32),
                    });
                }
                return Some(m);
            }
            Frame::ObjKeyStrict {
                si,
                seen,
                node: tnode,
            } => {
                let snode = &table[si as usize];
                let tid = snode.strict_key_trie?;
                let trie = &tries[tid as usize];
                let next = trie.step(tnode, b)?;
                let next_node = trie.node(next);
                if (next_node.prop_mask & !seen) == 0 {
                    return None;
                }
                if let Some(prop_idx) = next_node.terminal {
                    // Terminal ONLY occurs on the final unescaped closing `"`!
                    let idx = prop_idx as usize;
                    if ((seen >> idx) & 1) != 0 {
                        return None;
                    }
                    m.stack.pop();
                    m.stack.push(Frame::ObjColon {
                        si,
                        seen: seen | (1u128 << idx),
                        val_si: snode.props[idx].schema_idx,
                    });
                } else {
                    *m.stack.last_mut().unwrap() = Frame::ObjKeyStrict {
                        si,
                        seen,
                        node: next,
                    };
                }
                m.ws = 0;
                return Some(m);
            }
            Frame::ObjKeyAny {
                si,
                seen,
                mode,
                mut trie_node,
            } => {
                let snode = &table[si as usize];
                match step_str_byte(mode, b).ok()? {
                    StrStep::Close => {
                        let mut next_seen = seen;
                        let mut matched_val_si = None;
                        if let (Some(tid), Some(tn)) = (snode.raw_key_trie, trie_node) {
                            if let Some(prop_idx) = tries[tid as usize].node(tn).terminal {
                                let idx = prop_idx as usize;
                                if ((seen >> idx) & 1) != 0 {
                                    // Disallow duplicate declared keys
                                    return None;
                                }
                                let val_si = snode.props[idx].schema_idx;
                                if table[val_si as usize].type_mask == 0 {
                                    // Optional declared property has an unsatisfiable schema; reject closing this key.
                                    return None;
                                }
                                next_seen |= 1u128 << idx;
                                matched_val_si = Some(val_si);
                            }
                        }
                        m.stack.pop();
                        m.stack.push(Frame::ObjColon {
                            si,
                            seen: next_seen,
                            val_si: matched_val_si.unwrap_or(any_idx),
                        });
                        m.ws = 0;
                        return Some(m);
                    }
                    StrStep::Continue { next, raw_byte } => {
                        if let (Some(tid), Some(tn), Some(rb)) =
                            (snode.raw_key_trie, trie_node, raw_byte)
                        {
                            trie_node = tries[tid as usize].step(tn, rb);
                        }
                        *m.stack.last_mut().unwrap() = Frame::ObjKeyAny {
                            si,
                            seen,
                            mode: next,
                            trie_node,
                        };
                        m.ws = 0;
                        return Some(m);
                    }
                    StrStep::Char {
                        next,
                        utf8,
                        utf8_len,
                    } => {
                        if let (Some(tid), Some(tn)) = (snode.raw_key_trie, trie_node) {
                            trie_node = tries[tid as usize].step_bytes(tn, &utf8[..utf8_len as usize]);
                        }
                        *m.stack.last_mut().unwrap() = Frame::ObjKeyAny {
                            si,
                            seen,
                            mode: next,
                            trie_node,
                        };
                        m.ws = 0;
                        return Some(m);
                    }
                }
            }
            Frame::ObjColon { si, seen, val_si } => {
                if is_json_ws(b) {
                    if m.ws >= MAX_WS_RUN {
                        return None;
                    }
                    m.ws += 1;
                    return Some(m);
                }
                if b != b':' {
                    return None;
                }
                m.stack.pop();
                m.stack.push(Frame::ObjAfterVal { si, seen });
                m.stack.push(Frame::Value { si: val_si });
                m.ws = 0;
                return Some(m);
            }
            Frame::ObjAfterVal { si, seen } => {
                if is_json_ws(b) {
                    if m.ws >= MAX_WS_RUN {
                        return None;
                    }
                    m.ws += 1;
                    return Some(m);
                }
                m.ws = 0;
                let node = &table[si as usize];
                if b == b'}' {
                    if (seen & node.req_mask) != node.req_mask {
                        return None;
                    }
                    m.stack.pop();
                    return Some(m);
                }
                if b == b',' {
                    if !node.additional {
                        let remaining = node
                            .strict_key_trie
                            .is_some_and(|tid| (tries[tid as usize].node(0).prop_mask & !seen) != 0);
                        if !remaining {
                            return None;
                        }
                    }
                    m.stack.pop();
                    m.stack.push(Frame::ObjNextKey { si, seen });
                    return Some(m);
                }
                return None;
            }
            Frame::ArrStart { si } => {
                if is_json_ws(b) {
                    if m.ws >= MAX_WS_RUN {
                        return None;
                    }
                    m.ws += 1;
                    return Some(m);
                }
                m.ws = 0;
                let node = &table[si as usize];
                if b == b']' {
                    if node.min_items > 0 {
                        return None;
                    }
                    m.stack.pop();
                    return Some(m);
                }
                if node.max_items == Some(0) {
                    return None;
                }
                let item_si = node.items.unwrap_or(any_idx);
                let next_count = if node.max_items.is_none() && 1 >= node.min_items {
                    node.min_items
                } else {
                    1
                };
                m.stack.pop();
                m.stack.push(Frame::ArrAfterVal {
                    si,
                    count: next_count,
                });
                m.stack.push(Frame::Value { si: item_si });
                continue;
            }
            Frame::ArrAfterVal { si, count } => {
                if is_json_ws(b) {
                    if m.ws >= MAX_WS_RUN {
                        return None;
                    }
                    m.ws += 1;
                    return Some(m);
                }
                m.ws = 0;
                let node = &table[si as usize];
                if b == b']' {
                    if count < node.min_items {
                        return None;
                    }
                    m.stack.pop();
                    return Some(m);
                }
                if b == b',' {
                    if node.max_items.is_some_and(|mx| count >= mx) {
                        return None;
                    }
                    let item_si = node.items.unwrap_or(any_idx);
                    let next_count = if node.max_items.is_none() && count + 1 >= node.min_items {
                        node.min_items
                    } else {
                        count + 1
                    };
                    m.stack.pop();
                    m.stack.push(Frame::ArrAfterVal {
                        si,
                        count: next_count,
                    });
                    m.stack.push(Frame::Value { si: item_si });
                    return Some(m);
                }
                return None;
            }
        }
    }
}

fn can_emit_eos(compiled: &CompiledSchema, m: &Machine) -> bool {
    match m.stack.as_slice() {
        [Frame::DocEnd] => true,
        [Frame::DocEnd, Frame::Num { si, stage, buf, .. }] => {
            num_can_finish(*stage, buf, &compiled.table[*si as usize])
        }
        [Frame::DocEnd, Frame::NumEnum { si, node }] => compiled.table[*si as usize]
            .enum_num_trie
            .is_some_and(|tid| compiled.lit_tries[tid as usize].node(*node).terminal.is_some()),
        _ => false,
    }
}

fn is_machine_complete(m: &Machine) -> bool {
    matches!(m.stack.as_slice(), [Frame::DocEnd])
}

// ============================================================================
// 4. Vocabulary Byte Trie (Built Once Per Tokenizer, Shared Across Requests)
// ============================================================================

#[derive(Default)]
struct TrieNode {
    edges: Vec<(u8, u32)>,
    tokens: Vec<u32>,
}

pub struct VocabTrie {
    nodes: Vec<TrieNode>,
    id_to_bytes: HashMap<u32, Vec<u8>>,
    #[allow(dead_code)]
    vocab_size: usize,
    words: usize,
    max_tok_bytes: u64,
    eos_token_id: Option<u32>,
    /// Precomputed bitmask with all tokens in `0..vocab_size` allowed EXCEPT `eos_token_id`,
    /// used on unarmed deferred rows (inside `<think>...</think>`) so reasoning cannot end via EOS
    /// before producing the required structured JSON document.
    unarmed_no_eos: Arc<Vec<u32>>,
}

impl VocabTrie {
    /// Build a reusable byte trie over `(token_id, raw_bytes)` for all non-special vocab tokens.
    pub fn from_tokens(
        tokens: Vec<(u32, Vec<u8>)>,
        vocab_size: usize,
        eos_token_id: Option<u32>,
    ) -> Self {
        let mut nodes = vec![TrieNode::default()];
        let mut id_to_bytes = HashMap::with_capacity(tokens.len());
        let mut max_id = vocab_size;
        let mut max_tok_bytes = 1u64;
        if let Some(eos) = eos_token_id {
            max_id = max_id.max(eos as usize + 1);
        }
        for (tid, bytes) in tokens {
            max_id = max_id.max(tid as usize + 1);
            if bytes.is_empty() {
                continue;
            }
            max_tok_bytes = max_tok_bytes.max(bytes.len() as u64);
            let mut cur = 0usize;
            for &b in &bytes {
                let next = match nodes[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(idx) => nodes[cur].edges[idx].1 as usize,
                    Err(ins) => {
                        let nid = nodes.len() as u32;
                        nodes.push(TrieNode::default());
                        nodes[cur].edges.insert(ins, (b, nid));
                        nid as usize
                    }
                };
                cur = next;
            }
            nodes[cur].tokens.push(tid);
            id_to_bytes.insert(tid, bytes);
        }
        let words = vocab_words(max_id);
        let mut unarmed = vec![0xFFFF_FFFFu32; words];
        let rem_bits = max_id & 31;
        if rem_bits != 0 && !unarmed.is_empty() {
            *unarmed.last_mut().unwrap() = (1u32 << rem_bits) - 1;
        }
        if let Some(eos) = eos_token_id {
            let w = (eos as usize) >> 5;
            if w < unarmed.len() {
                unarmed[w] &= !(1u32 << (eos & 31));
            }
        }
        Self {
            nodes,
            id_to_bytes,
            vocab_size: max_id,
            words,
            max_tok_bytes,
            eos_token_id,
            unarmed_no_eos: Arc::new(unarmed),
        }
    }

    #[cfg(test)]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn words(&self) -> usize {
        self.words
    }
}

// ============================================================================
// 5. SchemaMask (Bounded Interned States + Memoized Allowed Bitsets + Per-Row Spec Masks)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyRowMask {
    /// Unarmed deferred row (inside `<think>...</think>`): all tokens allowed EXCEPT EOS.
    UnarmedNoEos(Arc<Vec<u32>>),
    /// Armed constrained row with a non-empty allowed token bitset.
    Armed(Arc<Vec<u32>>),
    /// Armed row reached an empty allowed set (dead-end; row 0 must fail closed!).
    ArmedDeadEnd,
    /// Unreachable speculative row (after refused draft, completion, or EOS): leave unmasked.
    Unreachable,
}

/// Clamp a string length or array item count to its exact mask-equivalence class for single-token
/// transitions of span `< cap` (`cap = max_tok_bytes + 1`). Eliminates O(N * V) CPU amplification
/// on long bounded strings/arrays (e.g. `minLength: 1_000_000, maxLength: 1_000_000`) while
/// producing bit-identical allowed-token sets at every step.
#[inline]
fn clamp_count_for_mask(val: u64, min_v: u64, max_v: Option<u64>, cap: u64) -> u64 {
    if val < min_v {
        val.max(min_v.saturating_sub(cap))
    } else if let Some(mx) = max_v {
        let hi_safe = mx.saturating_sub(cap);
        if val < hi_safe {
            min_v
        } else {
            val
        }
    } else {
        min_v
    }
}

fn canonicalize_for_mask(m: &Machine, table: &[SchemaNode], max_tok_bytes: u64) -> Machine {
    let cap = max_tok_bytes.saturating_add(1);
    let mut out = m.clone();
    for frame in &mut out.stack {
        match frame {
            Frame::Str { si, len, .. } => {
                let node = &table[*si as usize];
                *len = clamp_count_for_mask(*len, node.min_len, node.max_len, cap);
            }
            Frame::ArrAfterVal { si, count } => {
                let node = &table[*si as usize];
                *count = clamp_count_for_mask(*count, node.min_items, node.max_items, cap);
            }
            _ => {}
        }
    }
    out
}

struct SchemaCache {
    machines: Vec<Machine>,
    intern: HashMap<Machine, u32>,
    /// Keyed by mask-equivalent canonical `Machine` so distinct counter states far from length/item
    /// boundaries share one cached bitset (O(1) vocab traversals for 1M-char bounded strings!).
    allowed_cache: HashMap<Machine, Arc<Vec<u32>>>,
}

pub struct SchemaMask {
    compiled: CompiledSchema,
    vocab: Arc<VocabTrie>,
    defer_until: Option<u32>,
    start: u32,
    cache: Mutex<SchemaCache>,
}

impl SchemaMask {
    pub fn new(
        compiled: CompiledSchema,
        vocab: Arc<VocabTrie>,
        defer_until: Option<u32>,
    ) -> Self {
        let start_machine = Machine {
            stack: vec![Frame::DocEnd, Frame::Value { si: compiled.root }],
            ws: 0,
        };
        let mut intern = HashMap::new();
        intern.insert(start_machine.clone(), 0u32);
        let cache = SchemaCache {
            machines: vec![start_machine],
            intern,
            allowed_cache: HashMap::new(),
        };
        Self {
            compiled,
            vocab,
            defer_until,
            start: 0,
            cache: Mutex::new(cache),
        }
    }

    pub fn start_state(&self) -> u32 {
        self.start
    }

    pub fn defer_until(&self) -> Option<u32> {
        self.defer_until
    }

    pub fn is_complete(&self, state: u32) -> bool {
        let g = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        g.machines
            .get(state as usize)
            .is_some_and(is_machine_complete)
    }

    #[cfg(test)]
    pub fn can_eos(&self, state: u32) -> bool {
        let g = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        g.machines
            .get(state as usize)
            .is_some_and(|m| can_emit_eos(&self.compiled, m))
    }

    /// Feed a single emitted token ID into `state`, returning the next interned state ID or `None`
    /// if the token is disallowed by the schema or the state budget is exhausted.
    pub fn step(&self, state: u32, token_id: u32) -> Option<u32> {
        let cur = {
            let g = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            g.machines.get(state as usize)?.clone()
        };
        if self.vocab.eos_token_id == Some(token_id) {
            if can_emit_eos(&self.compiled, &cur) {
                let done = Machine {
                    stack: vec![Frame::DocEnd],
                    ws: 0,
                };
                return self.intern_machine(done);
            }
            return None;
        }
        let bytes = self.vocab.id_to_bytes.get(&token_id)?;
        let mut m = cur;
        for &b in bytes {
            m = feed_byte(&self.compiled, m, b)?;
        }
        self.intern_machine(m)
    }

    /// Feed raw UTF-8 bytes (helper for host tests & validation).
    #[cfg(test)]
    pub fn step_bytes(&self, state: u32, bytes: &[u8]) -> Option<u32> {
        let mut m = {
            let g = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            g.machines.get(state as usize)?.clone()
        };
        for &b in bytes {
            m = feed_byte(&self.compiled, m, b)?;
        }
        self.intern_machine(m)
    }

    fn intern_machine(&self, m: Machine) -> Option<u32> {
        let mut g = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&id) = g.intern.get(&m) {
            return Some(id);
        }
        if g.machines.len() >= MAX_INTERNED_STATES {
            return None;
        }
        let id = g.machines.len() as u32;
        g.intern.insert(m.clone(), id);
        g.machines.push(m);
        Some(id)
    }

    /// Compact the intern table down to the single live committed state when exclusively owned,
    /// keeping per-request memory strictly bounded across arbitrarily long generations.
    fn maybe_compact_single_owner(&self, live_state: u32) -> u32 {
        let mut g = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if g.machines.len() < COMPACT_INTERNED_THRESHOLD {
            return live_state;
        }
        let Some(live_m) = g.machines.get(live_state as usize).cloned() else {
            return live_state;
        };
        g.machines.clear();
        g.intern.clear();
        // Keep `allowed_cache` warm (it is keyed by canonical `Machine`, independent of state IDs,
        // and strictly bounded by `MAX_ALLOWED_CACHE_ENTRIES`).
        g.intern.insert(live_m.clone(), 0u32);
        g.machines.push(live_m);
        0u32
    }

    /// Compute (and bounded-cache) the allowed-token bitset `[vocab_words]` for `state` via pruned trie DFS.
    pub fn allowed(&self, state: u32) -> Arc<Vec<u32>> {
        let canon_key = {
            let g = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            let Some(cur) = g.machines.get(state as usize) else {
                return Arc::new(vec![0u32; self.vocab.words()]);
            };
            let key = canonicalize_for_mask(cur, &self.compiled.table, self.vocab.max_tok_bytes);
            if let Some(cached) = g.allowed_cache.get(&key) {
                return Arc::clone(cached);
            }
            key
        };

        let mut bits = vec![0u32; self.vocab.words()];
        if let Some(eos) = self.vocab.eos_token_id {
            if can_emit_eos(&self.compiled, &canon_key) {
                let w = (eos as usize) >> 5;
                if w < bits.len() {
                    bits[w] |= 1u32 << (eos & 31);
                }
            }
        }
        if !is_machine_complete(&canon_key) {
            // Iterative DFS over the vocabulary byte trie, pruning immediately on refused bytes.
            let mut stack: Vec<(usize, Machine)> = Vec::with_capacity(64);
            stack.push((0usize, canon_key.clone()));
            while let Some((nid, mach)) = stack.pop() {
                let node = &self.vocab.nodes[nid];
                for &(byte, child_id) in &node.edges {
                    if let Some(next_m) = feed_byte(&self.compiled, mach.clone(), byte) {
                        let child = &self.vocab.nodes[child_id as usize];
                        for &tid in &child.tokens {
                            let w = (tid as usize) >> 5;
                            if w < bits.len() {
                                bits[w] |= 1u32 << (tid & 31);
                            }
                        }
                        if !child.edges.is_empty() && !is_machine_complete(&next_m) {
                            stack.push((child_id as usize, next_m));
                        }
                    }
                }
            }
        }

        let arc = Arc::new(bits);
        let mut g = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if g.allowed_cache.len() >= MAX_ALLOWED_CACHE_ENTRIES {
            g.allowed_cache.clear();
        }
        g.allowed_cache.insert(canon_key, Arc::clone(&arc));
        arc
    }

    /// Build per-row verify masks (`VeloEngine#59` `schema_verify_masks` semantics + EOS masking
    /// during deferred `<think>...</think>` reasoning).
    ///
    /// - Row 0 continues the anchor token at `(state, armed)`.
    /// - Row `i + 1` continues `drafts[0..=i]` on a temporary copy of `(state, armed)`.
    /// - Unarmed rows (inside `<think>...</think>`) receive `UnarmedNoEos` (all tokens except EOS).
    /// - Stops immediately at the first draft that is refused, completes the document, hits EOS,
    ///   or reaches a dead-end all-zero allowed set; remaining speculative rows stay `Unreachable`.
    pub fn verify_masks(
        &self,
        mut state: u32,
        mut armed: bool,
        drafts: &[i32],
        m: usize,
    ) -> Vec<VerifyRowMask> {
        let mut rows: Vec<VerifyRowMask> = vec![VerifyRowMask::Unreachable; m];
        if m == 0 {
            return rows;
        }
        if !armed {
            rows[0] = VerifyRowMask::UnarmedNoEos(Arc::clone(&self.vocab.unarmed_no_eos));
        } else {
            let a = self.allowed(state);
            if a.iter().all(|&w| w == 0) {
                rows[0] = VerifyRowMask::ArmedDeadEnd;
                return rows;
            }
            rows[0] = VerifyRowMask::Armed(a);
        }
        for (i, &d) in drafts.iter().enumerate().take(m.saturating_sub(1)) {
            if d < 0 {
                break;
            }
            let tok = d as u32;
            if !armed {
                if self.vocab.eos_token_id == Some(tok) {
                    // EOS draft while unarmed is forbidden -> remaining rows unreachable
                    break;
                }
                if self.defer_until == Some(tok) {
                    armed = true;
                }
            } else {
                if self.vocab.eos_token_id == Some(tok) {
                    break;
                }
                match self.step(state, tok) {
                    None => break,
                    Some(ns) => {
                        if self.is_complete(ns) {
                            break;
                        }
                        state = ns;
                    }
                }
            }
            if !armed {
                rows[i + 1] = VerifyRowMask::UnarmedNoEos(Arc::clone(&self.vocab.unarmed_no_eos));
            } else {
                let a = self.allowed(state);
                if a.iter().all(|&w| w == 0) {
                    break;
                }
                rows[i + 1] = VerifyRowMask::Armed(a);
            }
        }
        rows
    }
}

// ============================================================================
// 6. Per-Request Session + Panic-Safe C ABI Bridge (`OwnedGrammarHooks`)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AdvanceStatus {
    Continue,
    Complete,
    DeadEnd,
}

pub struct SchemaSession {
    mask: Arc<SchemaMask>,
    state: u32,
    armed: bool,
}

impl SchemaSession {
    pub fn new(mask: Arc<SchemaMask>) -> Self {
        let state = mask.start_state();
        let armed = mask.defer_until().is_none();
        Self { mask, state, armed }
    }

    #[cfg(test)]
    pub fn is_armed(&self) -> bool {
        self.armed
    }

    #[cfg(test)]
    pub fn current_state(&self) -> u32 {
        self.state
    }

    pub fn build_verify_masks_into(
        &self,
        drafts: &[i32],
        req_vocab_words: usize,
        out_masks: &mut [u32],
        out_row_active: &mut [u8],
    ) -> Result<(), ()> {
        let m = drafts.len() + 1;
        if req_vocab_words == 0
            || out_row_active.len() < m
            || out_masks.len() < m.saturating_mul(req_vocab_words)
        {
            return Err(());
        }
        for flag in &mut out_row_active[..m] {
            *flag = 0;
        }
        let rows = self.mask.verify_masks(self.state, self.armed, drafts, m);
        for (r, row) in rows.into_iter().enumerate() {
            let dst = &mut out_masks[r * req_vocab_words..(r + 1) * req_vocab_words];
            match row {
                VerifyRowMask::UnarmedNoEos(bits) => {
                    let copy_n = bits.len().min(req_vocab_words);
                    dst[..copy_n].copy_from_slice(&bits[..copy_n]);
                    if copy_n < req_vocab_words {
                        dst[copy_n..].fill(0);
                    }
                    if dst.iter().all(|&w| w == 0) {
                        if r == 0 {
                            return Err(());
                        }
                        break;
                    }
                    out_row_active[r] = 1;
                }
                VerifyRowMask::Armed(bits) => {
                    let copy_n = bits.len().min(req_vocab_words);
                    dst[..copy_n].copy_from_slice(&bits[..copy_n]);
                    if copy_n < req_vocab_words {
                        dst[copy_n..].fill(0);
                    }
                    // Fail closed if row 0 has zero engine-representable allowed tokens!
                    if dst.iter().all(|&w| w == 0) {
                        if r == 0 {
                            return Err(());
                        }
                        break;
                    }
                    out_row_active[r] = 1;
                }
                VerifyRowMask::ArmedDeadEnd => {
                    if r == 0 {
                        return Err(());
                    }
                    break;
                }
                VerifyRowMask::Unreachable => {
                    // Leave row inactive (`out_row_active[r] = 0`).
                }
            }
        }
        Ok(())
    }

    pub fn advance_committed(&mut self, tokens: &[i32]) -> AdvanceStatus {
        for &tok_i32 in tokens {
            if tok_i32 < 0 {
                return AdvanceStatus::DeadEnd;
            }
            let tok = tok_i32 as u32;
            if !self.armed {
                if self.mask.vocab.eos_token_id == Some(tok) {
                    // EOS during deferred reasoning before `</think>` is a structured-output violation!
                    return AdvanceStatus::DeadEnd;
                }
                if self.mask.defer_until() == Some(tok) {
                    self.armed = true;
                }
                continue;
            }
            match self.mask.step(self.state, tok) {
                None => return AdvanceStatus::DeadEnd,
                Some(ns) => {
                    self.state = ns;
                    if self.mask.is_complete(ns) {
                        return AdvanceStatus::Complete;
                    }
                    if self.mask.allowed(ns).iter().all(|&w| w == 0) {
                        return AdvanceStatus::DeadEnd;
                    }
                    if Arc::strong_count(&self.mask) == 1 {
                        self.state = self.mask.maybe_compact_single_owner(self.state);
                    }
                }
            }
        }
        AdvanceStatus::Continue
    }

    /// Convert this owned session into a non-copyable RAII `OwnedGrammarHooks` handle.
    pub fn into_c_hooks(self) -> ffi::OwnedGrammarHooks {
        let ptr = Box::into_raw(Box::new(self)) as *mut c_void;
        // Safety: `ptr` is uniquely owned and `c_destroy` frees it exactly once; all callbacks
        // contain panics via `catch_unwind`.
        unsafe {
            ffi::OwnedGrammarHooks::from_raw(ffi::Ds41GrammarHooks {
                user_ctx: ptr,
                build_verify_masks: Some(c_build_verify_masks),
                advance_committed: Some(c_advance_committed),
                destroy: Some(c_destroy),
            })
        }
    }
}

unsafe extern "C" fn c_build_verify_masks(
    user_ctx: *mut c_void,
    draft_tokens: *const i32,
    num_drafts: usize,
    req_vocab_words: u32,
    out_masks: *mut u32,
    out_row_active: *mut u8,
) -> i32 {
    if user_ctx.is_null() || out_masks.is_null() || out_row_active.is_null() || req_vocab_words == 0
    {
        return -1;
    }
    if num_drafts > 0 && draft_tokens.is_null() {
        return -1;
    }
    let m = match num_drafts.checked_add(1) {
        Some(v) => v,
        None => return -1,
    };
    let total_words = match m.checked_mul(req_vocab_words as usize) {
        Some(v) => v,
        None => return -1,
    };
    let res = catch_unwind(AssertUnwindSafe(|| {
        let sess = &*(user_ctx as *const SchemaSession);
        let drafts = if num_drafts == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(draft_tokens, num_drafts)
        };
        let masks = std::slice::from_raw_parts_mut(out_masks, total_words);
        let active = std::slice::from_raw_parts_mut(out_row_active, m);
        match sess.build_verify_masks_into(drafts, req_vocab_words as usize, masks, active) {
            Ok(()) => 0,
            Err(()) => -1,
        }
    }));
    res.unwrap_or(-1)
}

unsafe extern "C" fn c_advance_committed(
    user_ctx: *mut c_void,
    tokens: *const i32,
    num_tokens: usize,
) -> i32 {
    if user_ctx.is_null() {
        return -1;
    }
    if num_tokens == 0 {
        return 0;
    }
    if tokens.is_null() {
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let sess = &mut *(user_ctx as *mut SchemaSession);
        let slice = std::slice::from_raw_parts(tokens, num_tokens);
        match sess.advance_committed(slice) {
            AdvanceStatus::Continue => 0,
            AdvanceStatus::Complete => 1,
            AdvanceStatus::DeadEnd => -1,
        }
    }));
    res.unwrap_or(-1)
}

unsafe extern "C" fn c_destroy(user_ctx: *mut c_void) {
    if !user_ctx.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(user_ctx as *mut SchemaSession));
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_json;

    fn test_vocab() -> Arc<VocabTrie> {
        let mut toks: Vec<(u32, Vec<u8>)> = Vec::new();
        // Single-byte ASCII + UTF-8 fallback tokens at 10..266
        for b in 0u8..=255u8 {
            toks.push((b as u32 + 10, vec![b]));
        }
        // Realistic multi-byte BPE tokens
        let multi: &[(u32, &[u8])] = &[
            (300, b"{\"name\":\""),
            (301, b"\",\"age\":"),
            (302, b"\"tags\":["),
            (303, b"true"),
            (304, b"false"),
            (305, b"null"),
            (306, b"\"active\":"),
            (307, b",\"score\":"),
            (308, b"\"ok\""),
            (309, b"\"err\""),
            (310, b"\n{"),
            (311, b"\xC3"),   // first byte of 'é' (U+00E9 = C3 A9)
            (312, b"\xA9\""), // second byte of 'é' + closing quote
            (313, b"\"a\""),
            (314, b"\"b\""),
            (315, b"thought "),
        ];
        for &(id, bytes) in multi {
            toks.push((id, bytes.to_vec()));
        }
        Arc::new(VocabTrie::from_tokens(toks, 400, Some(1)))
    }

    fn compile_mask(schema_json: &str, defer_until: Option<u32>) -> SchemaMask {
        let v = parse_json(schema_json).expect("valid JSON schema");
        let compiled = CompiledSchema::compile_value(&v).expect("schema compiles");
        compiled.into_mask(test_vocab(), defer_until)
    }

    fn accepts_doc(sm: &SchemaMask, doc: &str) -> bool {
        let Some(st) = sm.step_bytes(sm.start_state(), doc.as_bytes()) else {
            return false;
        };
        sm.is_complete(st) || sm.can_eos(st)
    }

    #[test]
    fn enforces_objects_nested_arrays_enums_strings_numbers_booleans_and_additional_props() {
        let schema = r#"{
            "type": "object",
            "title": "UserRecord",
            "description": "Strict structured user output",
            "properties": {
                "name": {"type": "string", "minLength": 2, "maxLength": 6},
                "age": {"type": "integer", "minimum": 0, "maximum": 120},
                "score": {"type": "number", "exclusiveMinimum": 0, "maximum": 100},
                "status": {"type": "string", "enum": ["ok", "err"]},
                "active": {"type": "boolean"},
                "note": {"type": ["string", "null"]},
                "tags": {"type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1, "maxItems": 3},
                "meta": {
                    "type": "object",
                    "properties": {"code": {"type": "integer", "enum": [1, 2, 3]}},
                    "required": ["code"],
                    "additionalProperties": false
                }
            },
            "required": ["name", "age", "status", "active", "tags", "meta"],
            "additionalProperties": false
        }"#;
        let sm = compile_mask(schema, None);

        assert!(accepts_doc(
            &sm,
            r#"{"name":"Al\n\"","age":42,"score":99.5,"status":"ok","active":true,"note":null,"tags":["x","y"],"meta":{"code":2}}"#
        ));
        assert!(accepts_doc(
            &sm,
            r#"{"name":"Bo","age":0,"status":"err","active":false,"note":"hi","tags":["a"],"meta":{"code":1}}"#
        ));
        assert!(accepts_doc(
            &sm,
            "{\"name\":\"\u{00E9}a\",\"age\":10,\"status\":\"ok\",\"active\":true,\"tags\":[\"z\"],\"meta\":{\"code\":3}}"
        ));

        // Rejections:
        assert!(!accepts_doc(
            &sm,
            r#"{"name":"Bo","age":10,"status":"ok","active":true,"tags":["a"]}"#
        ));
        assert!(!accepts_doc(
            &sm,
            r#"{"name":"Bo","age":10,"status":"ok","active":true,"tags":["a"],"meta":{"code":1},"extra":1}"#
        ));
        assert!(!accepts_doc(
            &sm,
            r#"{"name":"Bo","name":"Bo","age":10,"status":"ok","active":true,"tags":["a"],"meta":{"code":1}}"#
        ));
        assert!(!accepts_doc(
            &sm,
            r#"{"name":"A","age":10,"status":"ok","active":true,"tags":["a"],"meta":{"code":1}}"#
        ));
        assert!(!accepts_doc(
            &sm,
            r#"{"name":"1234567","age":10,"status":"ok","active":true,"tags":["a"],"meta":{"code":1}}"#
        ));
        assert!(!accepts_doc(
            &sm,
            r#"{"name":"Bo","age":-1,"status":"ok","active":true,"tags":["a"],"meta":{"code":1}}"#
        ));
        assert!(!accepts_doc(
            &sm,
            r#"{"name":"Bo","age":121,"status":"ok","active":true,"tags":["a"],"meta":{"code":1}}"#
        ));
        assert!(!accepts_doc(
            &sm,
            r#"{"name":"Bo","age":10.5,"status":"ok","active":true,"tags":["a"],"meta":{"code":1}}"#
        ));
        assert!(!accepts_doc(
            &sm,
            r#"{"name":"Bo","age":10,"score":0,"status":"ok","active":true,"tags":["a"],"meta":{"code":1}}"#
        ));
        assert!(!accepts_doc(
            &sm,
            r#"{"name":"Bo","age":10,"status":"bad","active":true,"tags":["a"],"meta":{"code":1}}"#
        ));
        assert!(!accepts_doc(
            &sm,
            r#"{"name":"Bo","age":10,"status":"ok","active":true,"tags":[],"meta":{"code":1}}"#
        ));
        assert!(!accepts_doc(
            &sm,
            r#"{"name":"Bo","age":10,"status":"ok","active":true,"tags":["a","b","c","d"],"meta":{"code":1}}"#
        ));
        assert!(!accepts_doc(
            &sm,
            r#"{"name":"Bo","age":10,"status":"ok","active":true,"tags":["a"],"meta":{"code":9}}"#
        ));
    }

    #[test]
    fn supports_additional_properties_default_true_and_utf8_split_tokens() {
        // P2-06: omitted additionalProperties defaults to true per JSON Schema
        let sm_default = compile_mask(
            r#"{"type":"object","properties":{},"required":["x"]}"#,
            None,
        );
        assert!(accepts_doc(&sm_default, r#"{"x":1,"extra":true}"#));
        assert!(!accepts_doc(&sm_default, r#"{"extra":true}"#));

        let sm_open = compile_mask(
            r#"{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"],"additionalProperties":true}"#,
            None,
        );
        assert!(accepts_doc(
            &sm_open,
            r#"{"extra":[1,true,null],"id":7,"more":{"k":"v"}}"#
        ));
        assert!(!accepts_doc(&sm_open, r#"{"extra":1}"#));
        assert!(!accepts_doc(&sm_open, r#"{"id":"not_int"}"#));

        // Split UTF-8 token across two BPE tokens (311 = 0xC3, 312 = 0xA9 + '"')
        let sm_utf8 = compile_mask(r#"{"type":"string","minLength":1,"maxLength":1}"#, None);
        let st1 = sm_utf8.step(sm_utf8.start_state(), b'"' as u32 + 10).unwrap();
        let st2 = sm_utf8.step(st1, 311).expect("UTF-8 lead byte allowed");
        let st3 = sm_utf8
            .step(st2, 312)
            .expect("UTF-8 cont byte + closing quote completes");
        assert!(sm_utf8.is_complete(st3));
    }

    #[test]
    fn unicode_surrogates_long_keys_escaped_quotes_exact_decimals_and_depth_cap() {
        // P1-06: Surrogate pair counts as 1 Unicode scalar and matches declared UTF-8 property!
        let sm_len = compile_mask(r#"{"type":"string","minLength":1,"maxLength":1}"#, None);
        assert!(accepts_doc(&sm_len, r#""\uD83D\uDE00""#));
        assert!(!accepts_doc(&sm_len, r#""\uD83D\uDE00a""#));
        // Lone high and lone low surrogates rejected!
        assert!(!accepts_doc(&sm_len, r#""\uD83D""#));
        assert!(!accepts_doc(&sm_len, r#""\uDE00""#));
        assert!(!accepts_doc(&sm_len, r#""\uD83D\u0041""#));

        // Surrogate-escaped emoji key under additionalProperties: true enforces declared integer schema!
        let sm_emoji = compile_mask(
            "{\"type\":\"object\",\"properties\":{\"\u{1F600}\":{\"type\":\"integer\"}},\"required\":[\"\u{1F600}\"],\"additionalProperties\":true}",
            None,
        );
        assert!(accepts_doc(&sm_emoji, r#"{"\uD83D\uDE00":42}"#));
        assert!(!accepts_doc(&sm_emoji, r#"{"\uD83D\uDE00":"wrong"}"#));

        // P1-07: 300-byte property name enforced cleanly; >512-byte rejected at compile time!
        let key300 = "k".repeat(300);
        let schema300 = format!(
            r#"{{"type":"object","properties":{{"{key300}":{{"type":"integer"}}}},"required":["{key300}"],"additionalProperties":true}}"#
        );
        let sm300 = compile_mask(&schema300, None);
        assert!(accepts_doc(&sm300, &format!(r#"{{"{key300}":7}}"#)));
        assert!(!accepts_doc(&sm300, &format!(r#"{{"{key300}":"bad"}}"#)));

        let key513 = "k".repeat(513);
        let schema513 = format!(r#"{{"type":"object","properties":{{"{key513}":{{"type":"integer"}}}}}}"#);
        let err513 = CompiledSchema::compile_value(&parse_json(&schema513).unwrap()).unwrap_err();
        assert!(err513.contains("512"), "expected key length cap error, got: {err513}");

        // P1-08: Escaped quotes inside enum strings and strict object property keys!
        let sm_esc_enum = compile_mask(r#"{"type":"string","enum":["a\"b","c\\d"]}"#, None);
        assert!(accepts_doc(&sm_esc_enum, r#""a\"b""#));
        assert!(accepts_doc(&sm_esc_enum, r#""c\\d""#));
        assert!(!accepts_doc(&sm_esc_enum, r#""a""#));

        let sm_esc_key = compile_mask(
            r#"{"type":"object","properties":{"a\"b":{"type":"integer"}},"required":["a\"b"],"additionalProperties":false}"#,
            None,
        );
        assert!(accepts_doc(&sm_esc_key, r#"{"a\"b":5}"#));
        assert!(!accepts_doc(&sm_esc_key, r#"{"a":5}"#));

        // P1-09: Bounded integer `[10, 12]` MUST prune `"9"` immediately (zero dead-end prefixes)!
        let sm_10_12 = compile_mask(r#"{"type":"integer","minimum":10,"maximum":12}"#, None);
        assert!(sm_10_12.step_bytes(sm_10_12.start_state(), b"9").is_none());
        assert!(sm_10_12.step_bytes(sm_10_12.start_state(), b"1").is_some());
        assert!(sm_10_12.step_bytes(sm_10_12.start_state(), b"13").is_none());
        assert!(accepts_doc(&sm_10_12, "10"));
        assert!(accepts_doc(&sm_10_12, "12"));
        assert!(!accepts_doc(&sm_10_12, "9"));

        // P1-09: Bounded number `[1, 2]` prunes `"9"` and disallows `"1e"` dead-ends!
        let sm_1_2 = compile_mask(r#"{"type":"number","minimum":1,"maximum":2}"#, None);
        assert!(sm_1_2.step_bytes(sm_1_2.start_state(), b"9").is_none());
        assert!(sm_1_2.step_bytes(sm_1_2.start_state(), b"1e").is_none());
        assert!(sm_1_2.step_bytes(sm_1_2.start_state(), b"2.1").is_none());
        assert!(accepts_doc(&sm_1_2, "1.5"));
        assert!(accepts_doc(&sm_1_2, "2.0"));

        // P1-10: Exact decimal bounds beat f64 rounding & underflow!
        let sm_big = compile_mask(r#"{"type":"integer","maximum":9007199254740992}"#, None);
        assert!(accepts_doc(&sm_big, "9007199254740992"));
        assert!(!accepts_doc(&sm_big, "9007199254740993"));

        let sm_zero_max = compile_mask(r#"{"type":"number","maximum":0}"#, None);
        assert!(accepts_doc(&sm_zero_max, "0"));
        assert!(accepts_doc(&sm_zero_max, "-0.0001"));
        assert!(!accepts_doc(&sm_zero_max, "1e-400"));
        assert!(!accepts_doc(&sm_zero_max, "0.0001"));

        // P2-05: Numeric enum type inference & integer subtyping!
        let sm_enum_ints = compile_mask(r#"{"enum":[1,2]}"#, None);
        assert!(accepts_doc(&sm_enum_ints, "1"));
        assert!(!accepts_doc(&sm_enum_ints, "3"));

        let sm_num_int_enum = compile_mask(r#"{"type":"number","enum":[1]}"#, None);
        assert!(accepts_doc(&sm_num_int_enum, "1"));

        let sm_int_1dot0 = compile_mask(r#"{"type":"integer","enum":[1.0]}"#, None);
        assert!(accepts_doc(&sm_int_1dot0, "1.0"));

        // P1-12: Large enum compiles fast in O(N) and rejects > MAX_ENUM_ENTRIES!
        let entries_1000: Vec<String> = (0..1000).map(|i| format!("\"v{i}\"")).collect();
        let big_enum_ok = format!(r#"{{"type":"string","enum":[{}]}}"#, entries_1000.join(","));
        let sm_big_enum = compile_mask(&big_enum_ok, None);
        assert!(accepts_doc(&sm_big_enum, "\"v999\""));
        assert!(!accepts_doc(&sm_big_enum, "\"v1000\""));

        let entries_over: Vec<String> = (0..=MAX_ENUM_ENTRIES).map(|i| format!("\"v{i}\"")).collect();
        let big_enum_err = format!(r#"{{"type":"string","enum":[{}]}}"#, entries_over.join(","));
        let err_enum = CompiledSchema::compile_value(&parse_json(&big_enum_err).unwrap()).unwrap_err();
        assert!(err_enum.contains("exceeding limit"), "got: {err_enum}");

        // P2-07 & Round 2 P1-04: Compiler & runtime agree identically on MAX_DEPTH = 12 containers!
        let sm_any = compile_mask(r#"{"type":"array"}"#, None);
        let depth12 = format!("{}{}", "[".repeat(MAX_DEPTH), "]".repeat(MAX_DEPTH));
        let depth13 = format!("{}{}", "[".repeat(MAX_DEPTH + 1), "]".repeat(MAX_DEPTH + 1));
        assert!(accepts_doc(&sm_any, &depth12));
        assert!(!accepts_doc(&sm_any, &depth13));

        // 13th container required (12 wrappers around an array) MUST be rejected at compile time!
        let mut s13 = r#"{"type":"array","maxItems":0}"#.to_string();
        for _ in 0..MAX_DEPTH {
            s13 = format!(r#"{{"type":"array","minItems":1,"items":{s13}}}"#);
        }
        let err13 = CompiledSchema::compile_value(&parse_json(&s13).unwrap()).unwrap_err();
        assert!(err13.contains("nesting"), "13th container must fail compile: {err13}");

        // 12th container (11 wrappers around an array) compiles and accepts!
        let mut s12 = r#"{"type":"array","maxItems":0}"#.to_string();
        for _ in 0..(MAX_DEPTH - 1) {
            s12 = format!(r#"{{"type":"array","minItems":1,"items":{s12}}}"#);
        }
        let sm12 = compile_mask(&s12, None);
        assert!(accepts_doc(&sm12, &depth12));

        // 12 wrappers around union ["array","string"] (even with unreachable array keywords like
        // maxItems:0 or minItems:1/maxItems:0) retains scalar "string" and forbids 13th '['!
        for leaf_schema in [
            r#"{"type":["array","string"]}"#,
            r#"{"type":["array","string"],"maxItems":0}"#,
            r#"{"type":["array","string"],"minItems":1,"maxItems":0}"#,
            r#"{"type":["object","string"],"properties":{"unused":{"type":"integer","enum":["impossible"]}}}"#,
        ] {
            let mut s12_union = leaf_schema.to_string();
            for _ in 0..MAX_DEPTH {
                s12_union = format!(r#"{{"type":"array","minItems":1,"items":{s12_union}}}"#);
            }
            let sm12_u = compile_mask(&s12_union, None);
            let ok_leaf = format!("{}\"x\"{}", "[".repeat(MAX_DEPTH), "]".repeat(MAX_DEPTH));
            assert!(accepts_doc(&sm12_u, &ok_leaf));
            assert!(!accepts_doc(&sm12_u, &depth13));
        }

        // Duplicate type/required entries and non-string annotation values must be rejected!
        for bad_syn in [
            r#"{"type":["string","string"]}"#,
            r#"{"type":"object","required":["x","x"]}"#,
            r#"{"type":"string","description":42}"#,
            r#"{"type":"string","title":true}"#,
        ] {
            assert!(
                CompiledSchema::compile_value(&parse_json(bad_syn).unwrap()).is_err(),
                "malformed syntax must be rejected: {bad_syn}"
            );
        }

        // Depth-12 unreachable property schemas MUST still fail full syntactic & keyword validation!
        for bad_leaf in [
            r#"{"type":["object","string"],"properties":{"x":42}}"#,
            r#"{"type":["object","string"],"properties":{"x":{"type":"string","pattern":"a"}}}"#,
            r#"{"type":["object","string"],"properties":{"x":{"type":42}}}"#,
            r#"{"type":["object","string"],"properties":{"x":{"type":"string","maxLength":false}}}"#,
            r#"{"type":["object","string"],"properties":{"x":{"type":"object","additionalProperties":{"pattern":"x"}}}}"#,
        ] {
            let mut s12_bad = bad_leaf.to_string();
            for _ in 0..MAX_DEPTH {
                s12_bad = format!(r#"{{"type":"array","minItems":1,"items":{s12_bad}}}"#);
            }
            assert!(
                CompiledSchema::compile_value(&parse_json(&s12_bad).unwrap()).is_err(),
                "malformed depth-12 unreachable property schema must be rejected: {bad_leaf}"
            );
        }

        // Round 2 P2-03: Representable scientific-notation numeric enums accepted despite fixed-point range!
        let sm_e100 = compile_mask(r#"{"type":"number","minimum":1e100,"enum":[1e100]}"#, None);
        assert!(accepts_doc(&sm_e100, "1e100"));
        let sm_em400 = compile_mask(
            r#"{"type":"number","exclusiveMinimum":0,"maximum":1e-400,"enum":[1e-400]}"#,
            None,
        );
        assert!(accepts_doc(&sm_em400, "1e-400"));

        // Round 2 P1-06: 1,000,000-char bounded string reuses 1 canonical mask cache entry across middle!
        let sm_huge = compile_mask(
            r#"{"type":"string","minLength":1000000,"maxLength":1000000}"#,
            None,
        );
        let mut st = sm_huge.step(sm_huge.start_state(), b'"' as u32 + 10).unwrap();
        let a_tok = b'a' as u32 + 10;
        let first_mask = sm_huge.allowed(st);
        for _ in 0..500 {
            st = sm_huge.step(st, a_tok).unwrap();
            let cur_mask = sm_huge.allowed(st);
            assert!(Arc::ptr_eq(&first_mask, &cur_mask), "equivalent bounded-string states must hit the exact same cached mask");
        }
        let cache_len = sm_huge.cache.lock().unwrap().allowed_cache.len();
        assert_eq!(cache_len, 1, "500 steps inside 1M-char bounded string must occupy exactly 1 mask cache entry");
    }

    #[test]
    fn rejects_unsupported_exotic_keywords_and_invalid_schemas_loudly() {
        for (schema, expected_kw) in [
            (r#"{"type":"string","pattern":"^[a-z]+$"}"#, "pattern"),
            (r#"{"type":"string","format":"email"}"#, "format"),
            (r#"{"oneOf":[{"type":"string"},{"type":"integer"}]}"#, "oneOf"),
            (r#"{"anyOf":[{"type":"string"}]}"#, "anyOf"),
            (r#"{"allOf":[{"type":"object"}]}"#, "allOf"),
            (r#"{"not":{"type":"null"}}"#, "not"),
            (r##"{"$ref":"#/$defs/Foo"}"##, "$ref"),
            (r#"{"type":"object","$defs":{"A":{"type":"string"}}}"#, "$defs"),
            (r#"{"const":"fixed"}"#, "const"),
            (r#"{"type":"array","uniqueItems":true}"#, "uniqueItems"),
            (r#"{"type":"integer","multipleOf":2}"#, "multipleOf"),
            (r#"{"type":"object","additionalProperties":{"type":"string"}}"#, "additionalProperties"),
            (r#"{"type":"object","properties":{"a":{"type":"string"}},"required":["b"],"additionalProperties":false}"#, "required"),
            (r#"{"type":"string","minLength":5,"maxLength":2}"#, "minLength"),
            (r#"{"type":"array","minItems":3,"maxItems":1}"#, "minItems"),
            (r#"{"type":"integer","exclusiveMinimum":1,"exclusiveMaximum":2}"#, "integer"),
        ] {
            let v = parse_json(schema).expect("test JSON parses");
            let err = CompiledSchema::compile_value(&v).unwrap_err();
            assert!(
                err.contains(expected_kw),
                "expected error mentioning '{expected_kw}', got: {err}"
            );
        }

        // Nesting depth > MAX_DEPTH (12) rejected
        let mut deep = r#"{"type":"integer"}"#.to_string();
        for _ in 0..=MAX_DEPTH {
            deep = format!(r#"{{"type":"array","items":{deep}}}"#);
        }
        let v = parse_json(&deep).unwrap();
        let err = CompiledSchema::compile_value(&v).unwrap_err();
        assert!(err.contains("nesting"), "expected nesting error, got: {err}");
    }

    #[test]
    fn verify_masks_ordinary_rejected_completion_dead_end_eos_and_think_defer() {
        // Small explicit vocab mirroring VeloEngine#59 schema_verify_tests
        // 0='{', 1='"a"', 2=':', 3='1', 4='}', 5='X', 6='thought', 7='</think>', 8=EOS
        let vocab = Arc::new(VocabTrie::from_tokens(
            vec![
                (0, b"{".to_vec()),
                (1, b"\"a\"".to_vec()),
                (2, b":".to_vec()),
                (3, b"1".to_vec()),
                (4, b"}".to_vec()),
                (5, b"X".to_vec()),
                (6, b"thought".to_vec()),
            ],
            16,
            Some(8),
        ));
        let schema = parse_json(
            r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}"#,
        )
        .unwrap();
        let compiled = CompiledSchema::compile_value(&schema).unwrap();

        // 1. Ordinary advancement + m=0 / m=1
        let sm = compiled.clone().into_mask(Arc::clone(&vocab), None);
        let st0 = sm.start_state();
        assert!(sm.verify_masks(st0, true, &[], 0).is_empty());
        assert_eq!(
            sm.verify_masks(st0, true, &[], 1)[0],
            VerifyRowMask::Armed(sm.allowed(st0))
        );

        let drafts = [0i32, 1, 2, 3];
        let rows = sm.verify_masks(st0, true, &drafts, 5);
        let mut st = st0;
        assert_eq!(rows[0], VerifyRowMask::Armed(sm.allowed(st)));
        for (i, &d) in drafts.iter().enumerate() {
            st = sm.step(st, d as u32).unwrap();
            assert_eq!(rows[i + 1], VerifyRowMask::Armed(sm.allowed(st)));
        }

        // 2. Rejected draft stops remaining rows
        let rej_rows = sm.verify_masks(st0, true, &[0, 4, 1, 2], 5);
        let st1 = sm.step(st0, 0).unwrap();
        assert_eq!(rej_rows[0], VerifyRowMask::Armed(sm.allowed(st0)));
        assert_eq!(rej_rows[1], VerifyRowMask::Armed(sm.allowed(st1)));
        assert_eq!(rej_rows[2], VerifyRowMask::Unreachable);
        assert_eq!(rej_rows[3], VerifyRowMask::Unreachable);
        assert_eq!(rej_rows[4], VerifyRowMask::Unreachable);

        // 3. Completion mid-round stops remaining rows
        let comp_rows = sm.verify_masks(st0, true, &[0, 1, 2, 3, 4, 5, 0], 7);
        assert!(matches!(comp_rows[4], VerifyRowMask::Armed(_)));
        assert_eq!(comp_rows[5], VerifyRowMask::Unreachable);
        assert_eq!(comp_rows[6], VerifyRowMask::Unreachable);

        // 4. Dead-end all-zero continuation stops and row 0 dead-end fails closed (P2-08)
        let dead_vocab = Arc::new(VocabTrie::from_tokens(
            vec![(0, b"\"".to_vec()), (1, b"A".to_vec()), (2, b"X".to_vec())],
            8,
            Some(7),
        ));
        let dead_schema =
            CompiledSchema::compile_value(&parse_json(r#"{"type":"string","enum":["AB"]}"#).unwrap())
                .unwrap();
        let dead_sm = Arc::new(dead_schema.into_mask(dead_vocab, None));
        let ds0 = dead_sm.start_state();
        let dead_rows = dead_sm.verify_masks(ds0, true, &[0, 1, 2], 4);
        assert!(matches!(dead_rows[0], VerifyRowMask::Armed(_)));
        assert!(matches!(dead_rows[1], VerifyRowMask::Armed(_)));
        assert_eq!(dead_rows[2], VerifyRowMask::Unreachable);
        assert_eq!(dead_rows[3], VerifyRowMask::Unreachable);

        // P2-08: Truncation emptying armed row 0 MUST fail closed (`Err(())`), never open!
        let high_vocab = Arc::new(VocabTrie::from_tokens(vec![(40, b"{".to_vec())], 64, Some(1)));
        let hi_sm = Arc::new(CompiledSchema::any_object().into_mask(high_vocab, None));
        let hi_sess = SchemaSession::new(hi_sm);
        let mut small_mask = [0u32; 1]; // only covers tokens 0..31, missing token 40!
        let mut act = [0u8; 1];
        assert!(hi_sess.build_verify_masks_into(&[], 1, &mut small_mask, &mut act).is_err());

        // 5. Think-close deferral (P1-04): unarmed rows mask out EOS (bit 8 == 0), allow </think> (bit 7 == 1),
        //    and arm immediately on the row after </think>; committing EOS unarmed returns DeadEnd!
        const THINK_TOK: i32 = 6;
        const THINK_CLOSE: i32 = 7;
        const EOS_TOK: i32 = 8;
        let sm_think = Arc::new(compiled.into_mask(vocab, Some(THINK_CLOSE as u32)));
        let ts0 = sm_think.start_state();
        let unarmed = sm_think.verify_masks(ts0, false, &[THINK_TOK, THINK_TOK, 0], 4);
        for row in &unarmed {
            match row {
                VerifyRowMask::UnarmedNoEos(bits) => {
                    assert_eq!((bits[0] >> EOS_TOK) & 1, 0, "EOS must be masked while unarmed");
                    assert_eq!((bits[0] >> THINK_CLOSE) & 1, 1, "</think> must be allowed while unarmed");
                    assert_eq!((bits[0] >> THINK_TOK) & 1, 1);
                }
                other => panic!("expected UnarmedNoEos, got {other:?}"),
            }
        }
        let mut sess_think = SchemaSession::new(Arc::clone(&sm_think));
        assert_eq!(sess_think.advance_committed(&[EOS_TOK]), AdvanceStatus::DeadEnd);

        let armed_mid = sm_think.verify_masks(ts0, false, &[THINK_TOK, THINK_CLOSE, 0, 1], 5);
        let ts1 = sm_think.step(ts0, 0).unwrap();
        let ts2 = sm_think.step(ts1, 1).unwrap();
        assert!(matches!(armed_mid[0], VerifyRowMask::UnarmedNoEos(_)));
        assert!(matches!(armed_mid[1], VerifyRowMask::UnarmedNoEos(_)));
        assert_eq!(armed_mid[2], VerifyRowMask::Armed(sm_think.allowed(ts0)));
        assert_eq!(armed_mid[3], VerifyRowMask::Armed(sm_think.allowed(ts1)));
        assert_eq!(armed_mid[4], VerifyRowMask::Armed(sm_think.allowed(ts2)));

        // P1-04: Root integer accepts EOS when valid and rejects EOS before any digit!
        let sm_root_int = Arc::new(compile_mask(r#"{"type":"integer","minimum":1}"#, None));
        let mut sess_int = SchemaSession::new(sm_root_int);
        assert_eq!(sess_int.advance_committed(&[1]), AdvanceStatus::DeadEnd);
        assert_eq!(sess_int.advance_committed(&[b'5' as i32 + 10]), AdvanceStatus::Continue);
        assert_eq!(sess_int.advance_committed(&[1]), AdvanceStatus::Complete);
    }

    /// Exact equivalence proof: M=1 non-speculative vs M=6 speculative per-row masks + rejection
    /// rollback, at BOTH T=0 (greedy) and T=1.0 (coupled Gumbel-Max), WITH AND WITHOUT `<think>`!
    #[test]
    fn exact_equivalence_m1_vs_m6_speculative_with_rejection_rollback_and_think() {
        let vocab = test_vocab();
        let v_size = vocab.vocab_size();
        let words = vocab.words();
        const THINK_END_ID: i32 = 399;

        let target_logits = |prefix: &[i32]| -> Vec<f32> {
            let mut h: u64 = 0x9E3779B97F4A7C15;
            for &t in prefix {
                h = h.wrapping_mul(0xBF58476D1CE4E5B9) ^ (t as u64).wrapping_add(1);
            }
            let mut logits = vec![-5.0f32; v_size];
            for (tid, slot) in logits.iter_mut().enumerate() {
                let x = h.wrapping_add((tid as u64).wrapping_mul(0x94D049BB133111EB));
                let z = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
                *slot = ((z & 0xFFFF) as f32 / 65535.0) * 6.0 - 3.0;
            }
            logits[b'}' as usize + 10] += 3.5;
            logits[b']' as usize + 10] += 3.5;
            logits[b'"' as usize + 10] += 2.0;
            logits[300] += 2.5;
            logits[301] += 2.5;
            logits[303] += 2.5;
            logits[308] += 2.5;
            logits[1] += 3.0;
            if prefix.len() == 3 {
                logits[THINK_END_ID as usize] = 20.0;
            } else if prefix.len() < 3 {
                logits[315] = 15.0;
            }
            logits
        };

        let sample_masked =
            |logits: &[f32], pos: u64, temp: f64, seed: u64, mask: Option<&[u32]>| -> i32 {
                let mut best_s = f64::NEG_INFINITY;
                let mut best_id = 0i32;
                for (tid, &lv) in logits.iter().enumerate() {
                    if let Some(m) = mask {
                        let w = tid >> 5;
                        if w >= m.len() || ((m[w] >> (tid & 31)) & 1) == 0 {
                            continue;
                        }
                    }
                    let sc = if temp <= 0.0 {
                        lv as f64
                    } else {
                        let mut x = seed
                            ^ pos.wrapping_mul(0x9E3779B97F4A7C15)
                            ^ (tid as u64).wrapping_mul(0xBF58476D1CE4E5B9);
                        x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
                        x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
                        let bits52 = (x ^ (x >> 31)) & ((1u64 << 52) - 1);
                        let u = (bits52 as f64 + 0.5) / 4503599627370496.0;
                        (lv as f64) / temp + (-(-u.ln()).ln())
                    };
                    if sc > best_s || (sc == best_s && (tid as i32) < best_id) {
                        best_s = sc;
                        best_id = tid as i32;
                    }
                }
                best_id
            };

        let schema = parse_json(
            r#"{
                "type": "object",
                "properties": {
                    "name": {"type": "string", "minLength": 1, "maxLength": 4},
                    "age": {"type": "integer", "minimum": 0, "maximum": 99},
                    "active": {"type": "boolean"}
                },
                "required": ["name", "age", "active"],
                "additionalProperties": false
            }"#,
        )
        .unwrap();
        let compiled = CompiledSchema::compile_value(&schema).unwrap();

        for (defer, temp, seed) in [
            (None, 0.0f64, 11u64),
            (None, 1.0f64, 22u64),
            (Some(THINK_END_ID as u32), 0.0f64, 33u64),
            (Some(THINK_END_ID as u32), 1.0f64, 44u64),
        ] {
            let mask_ref = Arc::new(compiled.clone().into_mask(Arc::clone(&vocab), defer));
            let mask_spec = Arc::new(compiled.clone().into_mask(Arc::clone(&vocab), defer));

            // Run M=1 reference
            let mut sess_m1 = SchemaSession::new(Arc::clone(&mask_ref));
            let mut out_m1: Vec<i32> = Vec::new();
            let mut prefix_m1: Vec<i32> = vec![0];
            for _ in 0..80 {
                let mut m_buf = vec![0u32; words];
                let mut act = [0u8; 1];
                sess_m1
                    .build_verify_masks_into(&[], words, &mut m_buf, &mut act)
                    .unwrap();
                let logits = target_logits(&prefix_m1);
                let tok = sample_masked(
                    &logits,
                    (prefix_m1.len() - 1) as u64,
                    temp,
                    seed,
                    (act[0] != 0).then_some(&m_buf[..]),
                );
                out_m1.push(tok);
                prefix_m1.push(tok);
                match sess_m1.advance_committed(&[tok]) {
                    AdvanceStatus::Complete => break,
                    AdvanceStatus::Continue => {
                        if tok == 1 {
                            break;
                        }
                    }
                    AdvanceStatus::DeadEnd => panic!("M=1 hit dead-end"),
                }
            }

            // Run M=6 speculative with mixed good + adversarial wrong drafts (forcing rollbacks!)
            let mut sess_m6 = SchemaSession::new(Arc::clone(&mask_spec));
            let mut out_m6: Vec<i32> = Vec::new();
            let mut prefix_m6: Vec<i32> = vec![0];
            let mut total_accepted = 0usize;
            let mut total_rejected = 0usize;
            for step_idx in 0..80 {
                if out_m6.len() >= 80 {
                    break;
                }
                let mut drafts = Vec::with_capacity(5);
                let mut sim_prefix = prefix_m6.clone();
                let mut sim_state = sess_m6.current_state();
                let mut sim_armed = sess_m6.is_armed();
                for j in 0..5 {
                    let d = if (step_idx + j) % 4 == 2 {
                        if j % 2 == 0 {
                            b'}' as i32 + 10
                        } else {
                            b'X' as i32 + 10
                        }
                    } else {
                        let am = if sim_armed {
                            mask_spec.allowed(sim_state)
                        } else {
                            Arc::clone(&vocab.unarmed_no_eos)
                        };
                        let logits = target_logits(&sim_prefix);
                        let dt = sample_masked(
                            &logits,
                            (sim_prefix.len() - 1) as u64,
                            temp,
                            seed,
                            Some(am.as_slice()),
                        );
                        if !sim_armed {
                            if defer == Some(dt as u32) {
                                sim_armed = true;
                            }
                        } else if let Some(ns) = mask_spec.step(sim_state, dt as u32) {
                            sim_state = ns;
                        }
                        dt
                    };
                    drafts.push(d);
                    sim_prefix.push(d);
                }

                let mut m_buf = vec![0u32; 6 * words];
                let mut act = [0u8; 6];
                sess_m6
                    .build_verify_masks_into(&drafts, words, &mut m_buf, &mut act)
                    .unwrap();

                let mut targets = Vec::with_capacity(6);
                let mut v_prefix = prefix_m6.clone();
                for r in 0..6 {
                    if r > 0 {
                        v_prefix.push(drafts[r - 1]);
                    }
                    let logits = target_logits(&v_prefix);
                    let row_mask = (act[r] != 0).then(|| &m_buf[r * words..(r + 1) * words]);
                    targets.push(sample_masked(
                        &logits,
                        (v_prefix.len() - 1) as u64,
                        temp,
                        seed,
                        row_mask,
                    ));
                }

                let mut a = 0usize;
                while a < 5 && targets[a] == drafts[a] {
                    a += 1;
                }
                total_accepted += a;
                if a < 5 {
                    total_rejected += 1;
                }

                let mut finished = false;
                for j in 0..=a {
                    let tok = targets[j];
                    out_m6.push(tok);
                    prefix_m6.push(tok);
                    match sess_m6.advance_committed(&[tok]) {
                        AdvanceStatus::Complete => {
                            finished = true;
                            break;
                        }
                        AdvanceStatus::Continue => {
                            if tok == 1 || out_m6.len() >= 80 {
                                finished = true;
                                break;
                            }
                        }
                        AdvanceStatus::DeadEnd => panic!("M=6 hit dead-end"),
                    }
                }
                if finished {
                    break;
                }
            }

            assert_eq!(
                out_m6, out_m1,
                "M=6 speculative must be 100% token-identical to M=1 (defer={defer:?}, temp={temp})"
            );
            assert!(total_accepted > 0, "speculation should accept drafts");
            assert!(total_rejected > 0, "test should exercise rejection rollback");

            let json_toks: &[i32] =
                if let Some(pos) = out_m6.iter().position(|&t| t == THINK_END_ID) {
                    assert!(
                        pos > 0,
                        "must emit unconstrained reasoning tokens before </think>"
                    );
                    &out_m6[pos + 1..]
                } else {
                    &out_m6[..]
                };
            let mut decoded = Vec::new();
            for &tid in json_toks {
                if let Some(bytes) = vocab.id_to_bytes.get(&(tid as u32)) {
                    decoded.extend_from_slice(bytes);
                }
            }
            let json_str = String::from_utf8(decoded).expect("valid UTF-8 JSON");
            let parsed = parse_json(&json_str).unwrap_or_else(|e| {
                panic!("generated output must parse as valid JSON: {json_str:?} (err={e})")
            });
            assert!(parsed.get("name").and_then(JsonVal::as_str).is_some());
            assert!(parsed.get("age").and_then(JsonVal::as_f64).is_some());
            assert!(parsed.get("active").and_then(JsonVal::as_bool).is_some());
        }
    }

    #[test]
    fn multi_type_union_strips_infeasible_branches_and_accepts_feasible_branch() {
        let cases = [
            (
                r#"{"type":["string","null"],"minLength":2,"maxLength":1}"#,
                r#"null"#,
                r#""a""#,
            ),
            (
                r#"{"type":["integer","null"],"exclusiveMinimum":1,"exclusiveMaximum":2}"#,
                r#"null"#,
                r#"1"#,
            ),
            (
                r#"{"type":["array","null"],"minItems":2,"maxItems":1}"#,
                r#"null"#,
                r#"[]"#,
            ),
            (
                r#"{"type":["object","null"],"required":["missing"],"additionalProperties":false}"#,
                r#"null"#,
                r#"{}"#,
            ),
            (
                r#"{"type":["string","null"],"minLength":2,"maxLength":1,"enum":["ab",null]}"#,
                r#"null"#,
                r#""ab""#,
            ),
            // P2-02: Nested container infeasibility pruned from unions and optional properties
            (
                r#"{"type":["array","null"],"minItems":1,"items":{"type":"string","minLength":2,"maxLength":1}}"#,
                r#"null"#,
                r#"[]"#,
            ),
            (
                r#"{"type":"array","minItems":0,"items":{"type":"string","minLength":2,"maxLength":1}}"#,
                r#"[]"#,
                r#"["a"]"#,
            ),
            (
                r#"{"type":"object","properties":{"ok":{"type":"integer"},"bad":{"type":"string","minLength":2,"maxLength":1}},"required":["ok"],"additionalProperties":false}"#,
                r#"{"ok":1}"#,
                r#"{"ok":1,"bad":"a"}"#,
            ),
            (
                r#"{"type":"object","properties":{"ok":{"type":"integer"},"bad":{"type":"string","minLength":2,"maxLength":1}},"required":["ok"],"additionalProperties":true}"#,
                r#"{"ok":1,"bad2":"a"}"#,
                r#"{"ok":1,"bad":"a"}"#,
            ),
            // P2-03: Mixed-type enum filters incompatible entries and keeps valid intersection
            (
                r#"{"type":"integer","enum":[1,1.5,"x"]}"#,
                r#"1"#,
                r#"1.5"#,
            ),
            // P2-04: Mathematically integral lexical spellings for length/item keywords
            (
                r#"{"type":"string","minLength":1.0,"maxLength":1e1}"#,
                r#""hello""#,
                r#""""#,
            ),
            (
                r#"{"type":"array","minItems":-0,"maxItems":1.0,"items":{"type":"integer"}}"#,
                r#"[7]"#,
                r#"[7,8]"#,
            ),
            // P2-05: Zero with huge exponent canonicalizes to 0; excluded numeric enum skipped before parse
            (
                r#"{"type":"string","enum":["ok",1e1000001]}"#,
                r#""ok""#,
                r#"1e1000001"#,
            ),
            (
                r#"{"type":"array","maxItems":0e1000001,"items":{"type":"integer"}}"#,
                r#"[]"#,
                r#"[1]"#,
            ),
        ];
        for (schema_str, valid_doc, invalid_doc) in cases {
            let sm = compile_mask(schema_str, None);
            assert!(
                accepts_doc(&sm, valid_doc),
                "union {schema_str} must accept {valid_doc}"
            );
            assert!(
                !accepts_doc(&sm, invalid_doc),
                "union {schema_str} must reject {invalid_doc}"
            );
        }
        // Single-type unsatisfiable schemas & oversized `required` arrays must fail at compile time.
        let mut big_req = String::from(r#"{"type":"object","additionalProperties":false,"required":["#);
        for i in 0..=MAX_PROPERTIES {
            if i > 0 {
                big_req.push(',');
            }
            big_req.push_str(&format!("\"k{i}\""));
        }
        big_req.push_str("]}");
        for bad in [
            r#"{"type":"string","minLength":2,"maxLength":1}"#,
            r#"{"type":"integer","exclusiveMinimum":1,"exclusiveMaximum":2}"#,
            r#"{"type":"array","minItems":2,"maxItems":1}"#,
            r#"{"type":"object","required":["missing"],"additionalProperties":false}"#,
            r#"{"type":"object","properties":{"bad":{"type":"string","minLength":2,"maxLength":1}},"required":["bad"],"additionalProperties":false}"#,
            r#"{"type":"integer","enum":[1.5,"x"]}"#,
            r#"{"type":"string","minLength":1.5}"#,
            big_req.as_str(),
        ] {
            assert!(
                CompiledSchema::compile_value(&parse_json(bad).unwrap()).is_err(),
                "single-type unsatisfiable or invalid schema must fail: {bad}"
            );
        }
        // Unreachable property at depth cap with excluded huge-exponent numeric enum must still compile.
        let mut at_cap_enum = r#"{"type":["object","string"],"properties":{"p":{"type":"string","enum":["ok",1e1000001]}}}"#.to_string();
        for _ in 0..MAX_DEPTH {
            at_cap_enum = format!(r#"{{"type":"object","properties":{{"a":{at_cap_enum}}}}}"#);
        }
        assert!(
            CompiledSchema::compile_value(&parse_json(&at_cap_enum).unwrap()).is_ok(),
            "depth-12 union with unreachable excluded huge-exponent numeric enum should compile"
        );
    }
}
