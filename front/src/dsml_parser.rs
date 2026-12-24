//! Streaming & Non-Streaming Parallel DSML Tool-Call Parser.
//!
//! Invariants:
//!  1. NEVER scans for `<｜DSML｜ invoke>` inside `<think>...</think>` or outside
//!     `<｜DSML｜ calls>...</｜DSML｜ calls>` (eliminates phantom tool calls!).
//!  2. Control markers are recognised only where the model emitted the control token itself
//!     (`｜DSML｜`, `</think>`), never from ordinary BPE text that spells the same characters.
//!     [`MarkedText`] carries those positions from the token decoder through the stop filter.
//!  3. NEVER emits truncated/unclosed `<｜DSML｜ invoke>` in either full or streaming
//!     mode -> 100% exact parity on both valid and truncated completions!
//!  4. Without tools (`parse_tools == false`) a generated `<｜DSML｜ calls>` block is neither a tool
//!     call nor visible text: it is dropped, identically in full and streaming mode.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolParam {
    pub name: String,
    pub is_string: bool,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    pub params: Vec<ToolParam>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContentSegment {
    Text(String),
    ToolUse(usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCompletion {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub segments: Vec<ContentSegment>,
    pub truncated_tool_call: bool,
}

use crate::encoding1214::{DSML_TOKEN, THINK_END};

/// Generated text plus the byte offsets where a control token (`｜DSML｜` or `</think>`) starts.
/// Only the token decoder adds marks, so text that merely spells a marker has none.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MarkedText {
    text: String,
    marks: Vec<usize>, // ascending
}

impl MarkedText {
    pub fn with_capacity(bytes: usize) -> Self {
        Self { text: String::with_capacity(bytes), marks: Vec::new() }
    }

    pub fn is_control_token(tok: &str) -> bool {
        tok == DSML_TOKEN || tok == THINK_END
    }

    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// Text sink and mark sink for the token decoder.
    pub fn parts_mut(&mut self) -> (&mut String, &mut Vec<usize>) {
        (&mut self.text, &mut self.marks)
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.marks.clear();
    }

    fn len(&self) -> usize {
        self.text.len()
    }

    fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn push(&mut self, other: &MarkedText) {
        let base = self.text.len();
        self.text.push_str(&other.text);
        self.marks.extend(other.marks.iter().map(|m| base + m));
    }

    pub fn truncate(&mut self, len: usize) {
        self.text.truncate(len);
        self.marks.retain(|&m| m < len);
    }

    fn drain_to(&mut self, n: usize) {
        self.text.drain(..n);
        self.marks.retain_mut(|m| {
            let keep = *m >= n;
            if keep {
                *m -= n;
            }
            keep
        });
    }

    /// Move the first `n` bytes, with their marks, to the end of `out`.
    fn move_prefix(&mut self, n: usize, out: &mut MarkedText) {
        let base = out.text.len();
        out.text.push_str(&self.text[..n]);
        out.marks.extend(self.marks.iter().take_while(|&&m| m < n).map(|m| base + m));
        self.drain_to(n);
    }

    /// First occurrence of `needle` that starts in `[from, to)`, ends by `to` and contains a
    /// control token the model emitted.
    fn find_in(&self, from: usize, to: usize, needle: &Marker) -> Option<usize> {
        let first = self.marks.partition_point(|&m| m < from + needle.token_at);
        self.marks[first..].iter().map(|&m| m - needle.token_at).take_while(|&p| p < to).find(|&p| {
            p + needle.text.len() <= to && self.text.as_bytes()[p..].starts_with(needle.text.as_bytes())
        })
    }

    fn find_from(&self, from: usize, needle: &Marker) -> Option<usize> {
        self.find_in(from, self.text.len(), needle)
    }

    fn find(&self, needle: &Marker) -> Option<usize> {
        self.find_from(0, needle)
    }

    fn has_mark_in(&self, from: usize, to: usize) -> bool {
        let first = self.marks.partition_point(|&m| m < from);
        self.marks.get(first).is_some_and(|&m| m < to)
    }

    /// Bytes at the end that may still grow into `needle`. A suffix reaching into the control
    /// token counts only if that token was really emitted.
    fn holdback(&self, needle: &Marker) -> usize {
        let max_len = self.text.len().min(needle.text.len() - 1);
        (1..=max_len)
            .rev()
            .find(|&len| {
                let start = self.text.len() - len;
                self.text.as_bytes().ends_with(&needle.text.as_bytes()[..len])
                    && (len <= needle.token_at
                        || self.marks.binary_search(&(start + needle.token_at)).is_ok())
            })
            .unwrap_or(0)
    }
}

/// A structural marker and the offset of its control token.
struct Marker {
    text: &'static str,
    token_at: usize,
}

const fn marker(text: &'static str, token_at: usize) -> Marker {
    Marker { text, token_at }
}

const THINK_CLOSE: Marker = marker("</think>", 0);
const DSML_OPEN: Marker = marker("<｜DSML｜", 1);
const CALLS_OPEN: Marker = marker("<｜DSML｜ calls>", 1);
const CALLS_CLOSE: Marker = marker("</｜DSML｜ calls>", 2);
const INVOKE_OPEN: Marker = marker("<｜DSML｜ invoke", 1);
const INVOKE_PREFIX: &str = "<｜DSML｜ invoke name=\"";
const INVOKE_CLOSE: Marker = marker("</｜DSML｜ invoke>", 2);
const PARAM_OPEN: Marker = marker("<｜DSML｜ parameter", 1);
const PARAM_PREFIX: &str = "<｜DSML｜ parameter name=\"";
const PARAM_CLOSE: Marker = marker("</｜DSML｜ parameter>", 2);

/// Reasoning slice and the offset where the visible content starts.
fn split_thinking(raw: &MarkedText, thinking_prefilled: bool) -> (&str, usize) {
    if !thinking_prefilled {
        return ("", 0);
    }
    match raw.find(&THINK_CLOSE) {
        Some(end_t) => (raw.text[..end_t].trim_start_matches('\n'), end_t + THINK_CLOSE.text.len()),
        None => (raw.text.trim_start_matches('\n'), raw.len()),
    }
}

pub fn parse_completion(raw: &MarkedText, thinking_prefilled: bool, parse_tools: bool) -> ParsedCompletion {
    let mut parsed = parse_dsml(raw, thinking_prefilled);
    if !parse_tools {
        parsed.tool_calls.clear();
        parsed.truncated_tool_call = false;
        parsed.segments.clear();
        if !parsed.content.is_empty() {
            parsed.segments.push(ContentSegment::Text(parsed.content.clone()));
        }
    }
    parsed
}

fn push_full_prose_segment(
    text: &str,
    emitted_prose: &mut bool,
    pending_ws: &mut String,
    content: &mut String,
    segments: &mut Vec<ContentSegment>,
) {
    if text.is_empty() {
        return;
    }
    let emit = if !*emitted_prose {
        let s = text.trim_start();
        let core = s.trim_end();
        if core.is_empty() {
            return;
        }
        *emitted_prose = true;
        pending_ws.push_str(&s[core.len()..]);
        core.to_string()
    } else {
        let core = text.trim_end();
        if core.is_empty() {
            pending_ws.push_str(text);
            return;
        }
        let mut s = std::mem::take(pending_ws);
        s.push_str(core);
        pending_ws.push_str(&text[core.len()..]);
        s
    };
    content.push_str(&emit);
    if let Some(ContentSegment::Text(prev)) = segments.last_mut() {
        prev.push_str(&emit);
    } else {
        segments.push(ContentSegment::Text(emit));
    }
}

fn parse_dsml(raw: &MarkedText, thinking_prefilled: bool) -> ParsedCompletion {
    let (reasoning_slice, start) = split_thinking(raw, thinking_prefilled);
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut segments = Vec::new();
    let mut emitted_prose = false;
    let mut pending_ws = String::new();
    let mut truncated_tool_call = false;
    let mut cur = start;

    while let Some(open_pos) = raw.find_from(cur, &CALLS_OPEN) {
        push_full_prose_segment(
            &raw.text[cur..open_pos],
            &mut emitted_prose,
            &mut pending_ws,
            &mut content,
            &mut segments,
        );
        let body_start = open_pos + CALLS_OPEN.text.len();
        let (block_end, next_cur) = match raw.find_from(body_start, &CALLS_CLOSE) {
            Some(close) => (close, close + CALLS_CLOSE.text.len()),
            None => (raw.len(), raw.len()),
        };
        parse_complete_invokes_in_block(raw, body_start, block_end, &mut tool_calls, &mut segments, &mut truncated_tool_call);
        cur = next_cur;
    }
    push_full_prose_segment(
        &raw.text[cur..],
        &mut emitted_prose,
        &mut pending_ws,
        &mut content,
        &mut segments,
    );

    ParsedCompletion {
        reasoning: reasoning_slice.to_string(),
        content,
        tool_calls,
        segments,
        truncated_tool_call,
    }
}

/// Strictly parses ONLY properly closed `<｜DSML｜ invoke ...>...</｜DSML｜ invoke>` entries,
/// flagging `truncated_tool_call` on any incomplete invoke opener/header, unclosed invoke
/// (including before a subsequent invoke opener), incomplete parameter opener/header, or
/// unclosed parameter before `</｜DSML｜ invoke>` / `</｜DSML｜ calls>` / EOS.
/// A header that contains another marker, or a parameter name used twice, also fails the invoke.
fn parse_complete_invokes_in_block(
    raw: &MarkedText,
    start: usize,
    end: usize,
    out: &mut Vec<ToolCall>,
    segments: &mut Vec<ContentSegment>,
    truncated_tool_call: &mut bool,
) {
    let text = &raw.text[..end];
    let mut cur = start;
    while let Some(inv_start) = raw.find_in(cur, end, &INVOKE_OPEN) {
        if !text[inv_start..].starts_with(INVOKE_PREFIX) {
            *truncated_tool_call = true;
            cur = inv_start + INVOKE_OPEN.text.len();
            continue;
        }
        let name_start = inv_start + INVOKE_PREFIX.len();
        let next_inv_after_name = raw.find_in(name_start, end, &INVOKE_OPEN);
        let Some(name_end) = text[name_start..].find("\">").map(|p| name_start + p) else {
            *truncated_tool_call = true;
            if let Some(ni) = next_inv_after_name {
                cur = ni;
                continue;
            }
            break;
        };
        let body_start = name_end + 2;
        if let Some(ni) = next_inv_after_name.filter(|&ni| ni < body_start) {
            *truncated_tool_call = true;
            cur = ni;
            continue;
        }
        if raw.has_mark_in(name_start, name_end) {
            *truncated_tool_call = true;
            cur = body_start;
            continue;
        }
        let inv_close = raw.find_in(body_start, end, &INVOKE_CLOSE);
        if let Some(ni) = raw.find_in(body_start, end, &INVOKE_OPEN) {
            if inv_close.is_none_or(|ic| ni < ic) {
                // Unclosed invoke terminated by a new invoke opener: resume at the new opener.
                *truncated_tool_call = true;
                cur = ni;
                continue;
            }
        }
        // Strict: ignore truncated/unclosed invoke!
        let Some(body_end) = inv_close else {
            *truncated_tool_call = true;
            break;
        };
        cur = body_end + INVOKE_CLOSE.text.len();
        let Some(params) = parse_params(raw, body_start, body_end) else {
            *truncated_tool_call = true;
            continue;
        };
        let idx = out.len();
        out.push(ToolCall { name: text[name_start..name_end].to_string(), params });
        segments.push(ContentSegment::ToolUse(idx));
    }
}

/// All parameters of one closed invoke body, or None if any of them is malformed.
fn parse_params(raw: &MarkedText, start: usize, end: usize) -> Option<Vec<ToolParam>> {
    const FLAG: &str = "\" string=\"";
    let text = &raw.text[..end];
    let mut params: Vec<ToolParam> = Vec::new();
    let mut cur = start;
    while let Some(p_start) = raw.find_in(cur, end, &DSML_OPEN) {
        if !text[p_start..].starts_with(PARAM_PREFIX) {
            return None;
        }
        let name_start = p_start + PARAM_PREFIX.len();
        let name_end = name_start + text[name_start..].find(FLAG)?;
        let flag_start = name_end + FLAG.len();
        let flag_end = flag_start + text[flag_start..].find("\">")?;
        let is_string = match &text[flag_start..flag_end] {
            "true" => true,
            "false" => false,
            _ => return None,
        };
        let name = &text[name_start..name_end];
        if raw.has_mark_in(name_start, name_end) || params.iter().any(|p| p.name == name) {
            return None;
        }
        let val_start = flag_end + 2;
        let val_end = raw.find_in(val_start, end, &PARAM_CLOSE)?;
        // An unclosed parameter followed by another parameter opener must never
        // consume the later parameter's closing tag.
        if raw.find_in(val_start, val_end, &PARAM_OPEN).is_some() {
            return None;
        }
        params.push(ToolParam {
            name: name.to_string(),
            is_string,
            value: text[val_start..val_end].to_string(),
        });
        cur = val_end + PARAM_CLOSE.text.len();
    }
    Some(params)
}

/// Streaming events emitted incrementally by [`StreamingDsmlSseState`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    ReasoningDelta(String),
    TextDelta(String),
    ToolStart { index: usize, name: String },
    ToolArgsDelta { index: usize, json_delta: String },
    ToolEnd { index: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DsmlStreamPhase {
    Thinking,
    Prose,
    InCalls,
    InInvoke { index: usize, param_count: usize },
    InStringParam { index: usize, param_count: usize },
    InRawParam {
        index: usize,
        param_count: usize,
        key_prefix: String,
        raw_value: String,
    },
}

fn suffix_prefix_holdback(s: &str, needle: &str) -> usize {
    let sb = s.as_bytes();
    let nb = needle.as_bytes();
    let max_len = sb.len().min(nb.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        if sb.ends_with(&nb[..len]) {
            return len;
        }
    }
    0
}

fn char_boundary_floor(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParamBoundary {
    ParamClose,
    InvokeClose,
    CallsClose,
    InvokeOpen,
    ParamOpen,
}

fn find_earliest<K: Copy>(s: &MarkedText, kinds: &[(&Marker, K)]) -> Option<(usize, usize, K)> {
    kinds
        .iter()
        .filter_map(|&(needle, kind)| s.find(needle).map(|pos| (pos, needle.text.len(), kind)))
        .min_by_key(|&(pos, ..)| pos)
}

fn find_earliest_param_boundary(s: &MarkedText) -> Option<(usize, usize, ParamBoundary)> {
    find_earliest(s, &[
        (&PARAM_CLOSE, ParamBoundary::ParamClose),
        (&INVOKE_CLOSE, ParamBoundary::InvokeClose),
        (&CALLS_CLOSE, ParamBoundary::CallsClose),
        (&INVOKE_OPEN, ParamBoundary::InvokeOpen),
        (&PARAM_OPEN, ParamBoundary::ParamOpen),
    ])
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InvokeBoundary {
    InvokeClose,
    CallsClose,
    InvokeOpen,
}

fn find_earliest_invoke_boundary(s: &MarkedText) -> Option<(usize, usize, InvokeBoundary)> {
    find_earliest(s, &[
        (&INVOKE_CLOSE, InvokeBoundary::InvokeClose),
        (&CALLS_CLOSE, InvokeBoundary::CallsClose),
        (&INVOKE_OPEN, InvokeBoundary::InvokeOpen),
    ])
}

fn push_coalesced_event(out: &mut Vec<StreamEvent>, ev: StreamEvent) {
    match (out.last_mut(), ev) {
        (Some(StreamEvent::ReasoningDelta(prev)), StreamEvent::ReasoningDelta(next)) => {
            prev.push_str(&next);
        }
        (Some(StreamEvent::TextDelta(prev)), StreamEvent::TextDelta(next)) => {
            prev.push_str(&next);
        }
        (
            Some(StreamEvent::ToolArgsDelta { index: prev_idx, json_delta: prev }),
            StreamEvent::ToolArgsDelta { index, json_delta },
        ) if *prev_idx == index => {
            prev.push_str(&json_delta);
        }
        (_, ev) => out.push(ev),
    }
}

/// Deterministic incremental SSE state machine shared by OpenAI `/v1/chat/completions`
/// (with or without `tools`) and Anthropic `/v1/messages` (`stream: true`).
///
/// Streams thinking (`</think>`), prose (`<｜DSML｜ calls>` holdback), and live tool-call
/// headers + incremental JSON argument deltas (`string="true"` streamed live; `string="false"`
/// formatted via `format_non_string` on `</｜DSML｜ parameter>`).
pub struct StreamingDsmlSseState {
    parse_tools: bool,
    phase: DsmlStreamPhase,
    buf: MarkedText,
    param_names: Vec<String>, // of the open invoke
    seen_reasoning_non_nl: bool,
    emitted_prose: bool,
    pending_ws: String,
    next_tool_index: usize,
    completed_tool_calls: usize,
    truncated_tool_call: bool,
    #[cfg(test)]
    trusted_input: TrustedChunks,
}

impl StreamingDsmlSseState {
    pub fn new(thinking_prefilled: bool, parse_tools: bool) -> Self {
        Self {
            parse_tools,
            phase: if thinking_prefilled {
                DsmlStreamPhase::Thinking
            } else {
                DsmlStreamPhase::Prose
            },
            buf: MarkedText::with_capacity(128),
            param_names: Vec::new(),
            seen_reasoning_non_nl: false,
            emitted_prose: false,
            pending_ws: String::new(),
            next_tool_index: 0,
            completed_tool_calls: 0,
            truncated_tool_call: false,
            #[cfg(test)]
            trusted_input: TrustedChunks::default(),
        }
    }

    /// `</think>` has not been consumed yet.
    pub fn in_thinking(&self) -> bool {
        matches!(self.phase, DsmlStreamPhase::Thinking)
    }

    pub fn completed_tool_calls(&self) -> usize {
        if self.parse_tools { self.completed_tool_calls } else { 0 }
    }

    pub fn had_truncated_tool_call(&self) -> bool {
        self.parse_tools && self.truncated_tool_call
    }

    fn emit_prose_segment(&mut self, text: &str, out: &mut Vec<StreamEvent>) {
        if text.is_empty() {
            return;
        }
        if !self.emitted_prose {
            let s = text.trim_start();
            let core = s.trim_end();
            if !core.is_empty() {
                self.emitted_prose = true;
                push_coalesced_event(out, StreamEvent::TextDelta(core.to_string()));
                self.pending_ws.push_str(&s[core.len()..]);
            }
        } else {
            let core = text.trim_end();
            if !core.is_empty() {
                let mut s = std::mem::take(&mut self.pending_ws);
                s.push_str(core);
                push_coalesced_event(out, StreamEvent::TextDelta(s));
                self.pending_ws.push_str(&text[core.len()..]);
            } else {
                self.pending_ws.push_str(text);
            }
        }
    }

    pub fn push<F>(
        &mut self,
        delta: &MarkedText,
        is_done: bool,
        format_non_string: &F,
        out: &mut Vec<StreamEvent>,
    ) where
        F: Fn(&str) -> String,
    {
        self.advance(delta, is_done, format_non_string, out);
        if !self.parse_tools {
            out.retain(|ev| matches!(ev, StreamEvent::ReasoningDelta(_) | StreamEvent::TextDelta(_)));
        }
    }

    fn advance<F>(
        &mut self,
        delta: &MarkedText,
        is_done: bool,
        format_non_string: &F,
        out: &mut Vec<StreamEvent>,
    ) where
        F: Fn(&str) -> String,
    {
        self.buf.push(delta);

        loop {
            match self.phase {
                DsmlStreamPhase::Thinking => {
                    if let Some(pos) = self.buf.find(&THINK_CLOSE) {
                        let raw_r = &self.buf.text[..pos];
                        let emit = if self.seen_reasoning_non_nl {
                            raw_r
                        } else {
                            raw_r.trim_start_matches('\n')
                        };
                        if !emit.is_empty() {
                            self.seen_reasoning_non_nl = true;
                            push_coalesced_event(out, StreamEvent::ReasoningDelta(emit.to_string()));
                        }
                        self.buf.drain_to(pos + THINK_CLOSE.text.len());
                        self.phase = DsmlStreamPhase::Prose;
                        continue;
                    }
                    if is_done {
                        let raw_r = self.buf.text.as_str();
                        let emit = if self.seen_reasoning_non_nl {
                            raw_r
                        } else {
                            raw_r.trim_start_matches('\n')
                        };
                        if !emit.is_empty() {
                            self.seen_reasoning_non_nl = true;
                            push_coalesced_event(out, StreamEvent::ReasoningDelta(emit.to_string()));
                        }
                        self.buf.clear();
                        break;
                    }
                    // `</think>` arrives as one token, so nothing has to be held back.
                    let cut = self.buf.len();
                    if cut > 0 {
                        let chunk = &self.buf.text[..cut];
                        let emit = if self.seen_reasoning_non_nl {
                            chunk
                        } else {
                            chunk.trim_start_matches('\n')
                        };
                        if !emit.is_empty() {
                            self.seen_reasoning_non_nl = true;
                            push_coalesced_event(out, StreamEvent::ReasoningDelta(emit.to_string()));
                        }
                        self.buf.drain_to(cut);
                    }
                    break;
                }

                DsmlStreamPhase::Prose => {
                    if let Some(open_pos) = self.buf.find(&CALLS_OPEN) {
                        let before = self.buf.text[..open_pos].to_string();
                        self.buf.drain_to(open_pos + CALLS_OPEN.text.len());
                        self.emit_prose_segment(&before, out);
                        self.phase = DsmlStreamPhase::InCalls;
                        continue;
                    }
                    if is_done {
                        if !self.buf.is_empty() {
                            let tail = std::mem::take(&mut self.buf).text;
                            self.emit_prose_segment(&tail, out);
                        }
                        self.pending_ws.clear();
                        break;
                    }
                    let hb = self.buf.holdback(&CALLS_OPEN);
                    let safe_end = char_boundary_floor(&self.buf.text, self.buf.len().saturating_sub(hb));
                    if safe_end > 0 {
                        let safe = self.buf.text[..safe_end].to_string();
                        self.buf.drain_to(safe_end);
                        self.emit_prose_segment(&safe, out);
                    }
                    break;
                }

                DsmlStreamPhase::InCalls => {
                    let inv_marker_pos = self.buf.find(&INVOKE_OPEN);
                    let close_pos = self.buf.find(&CALLS_CLOSE);
                    match (inv_marker_pos, close_pos) {
                        (None, Some(cp)) => {
                            self.buf.drain_to(cp + CALLS_CLOSE.text.len());
                            self.phase = DsmlStreamPhase::Prose;
                            continue;
                        }
                        (Some(ip), Some(cp)) if cp < ip => {
                            self.buf.drain_to(cp + CALLS_CLOSE.text.len());
                            self.phase = DsmlStreamPhase::Prose;
                            continue;
                        }
                        (Some(ip), maybe_cp) => {
                            let rest_from_ip = &self.buf.text[ip..];
                            if !rest_from_ip.starts_with(INVOKE_PREFIX) {
                                // Still waiting for the rest of `INVOKE_PREFIX` unless a later
                                // boundary or non-prefix character or EOS proves truncation.
                                if !is_done
                                    && maybe_cp.is_none()
                                    && INVOKE_PREFIX.starts_with(rest_from_ip)
                                {
                                    if ip > 0 {
                                        self.buf.drain_to(ip);
                                    }
                                    break;
                                }
                                self.truncated_tool_call = true;
                                if let Some(cp) = maybe_cp {
                                    // Check if another invoke opener appears before CALLS_CLOSE.
                                    if let Some(next_rel) =
                                        self.buf
                                            .find_in(ip + INVOKE_OPEN.text.len(), cp, &INVOKE_OPEN)
                                            .map(|p| p - ip - INVOKE_OPEN.text.len())
                                    {
                                        self.buf.drain_to(ip + INVOKE_OPEN.text.len() + next_rel);
                                    } else {
                                        self.buf.drain_to(cp + CALLS_CLOSE.text.len());
                                        self.phase = DsmlStreamPhase::Prose;
                                    }
                                    continue;
                                }
                                self.buf.drain_to(ip + INVOKE_OPEN.text.len());
                                if is_done && self.buf.is_empty() {
                                    break;
                                }
                                continue;
                            }
                            let name_start = ip + INVOKE_PREFIX.len();
                            let next_inv_after = self.buf.find_from(name_start, &INVOKE_OPEN).map(|p| p - name_start);
                            if let Some(name_end_rel) = self.buf.text[name_start..].find("\">") {
                                let header_end = name_start + name_end_rel + 2;
                                if let Some(ni_rel) = next_inv_after {
                                    let ni = name_start + ni_rel;
                                    if ni < header_end && maybe_cp.is_none_or(|cp| ni < cp) {
                                        self.buf.drain_to(ni);
                                        self.truncated_tool_call = true;
                                        continue;
                                    }
                                }
                                if let Some(cp) = maybe_cp {
                                    if cp < header_end {
                                        self.buf.drain_to(cp + CALLS_CLOSE.text.len());
                                        self.truncated_tool_call = true;
                                        self.phase = DsmlStreamPhase::Prose;
                                        continue;
                                    }
                                }
                                if self.buf.has_mark_in(name_start, name_start + name_end_rel) {
                                    self.buf.drain_to(header_end);
                                    self.truncated_tool_call = true;
                                    continue;
                                }
                                let name = self.buf.text[name_start..name_start + name_end_rel].to_string();
                                self.param_names.clear();
                                self.buf.drain_to(header_end);
                                let index = self.next_tool_index;
                                self.next_tool_index += 1;
                                out.push(StreamEvent::ToolStart { index, name });
                                push_coalesced_event(
                                    out,
                                    StreamEvent::ToolArgsDelta {
                                        index,
                                        json_delta: "{".to_string(),
                                    },
                                );
                                self.phase = DsmlStreamPhase::InInvoke {
                                    index,
                                    param_count: 0,
                                };
                                continue;
                            }
                            if let Some(ni_rel) = next_inv_after {
                                let ni = name_start + ni_rel;
                                if maybe_cp.is_none_or(|cp| ni < cp) {
                                    self.buf.drain_to(ni);
                                    self.truncated_tool_call = true;
                                    continue;
                                }
                            }
                            if let Some(cp) = maybe_cp {
                                self.buf.drain_to(cp + CALLS_CLOSE.text.len());
                                self.truncated_tool_call = true;
                                self.phase = DsmlStreamPhase::Prose;
                                continue;
                            }
                            if is_done {
                                self.truncated_tool_call = true;
                                self.buf.clear();
                                break;
                            }
                            if ip > 0 {
                                self.buf.drain_to(ip);
                            }
                            break;
                        }
                        (None, None) => {
                            if is_done {
                                self.buf.clear();
                                break;
                            }
                            let hb = self.buf.holdback(&INVOKE_OPEN)
                                .max(self.buf.holdback(&CALLS_CLOSE));
                            let drop_len =
                                char_boundary_floor(&self.buf.text, self.buf.len().saturating_sub(hb));
                            if drop_len > 0 {
                                self.buf.drain_to(drop_len);
                            }
                            break;
                        }
                    }
                }

                DsmlStreamPhase::InInvoke { index, param_count } => {
                    let dsml_marker_pos = self.buf.find(&DSML_OPEN);
                    let earliest_boundary = find_earliest_invoke_boundary(&self.buf);

                    if let Some((bpos, blen, bkind)) = earliest_boundary {
                        if dsml_marker_pos.is_none_or(|pp| bpos <= pp) {
                            match bkind {
                                InvokeBoundary::InvokeClose => {
                                    self.buf.drain_to(bpos + blen);
                                    push_coalesced_event(
                                        out,
                                        StreamEvent::ToolArgsDelta {
                                            index,
                                            json_delta: "}".to_string(),
                                        },
                                    );
                                    out.push(StreamEvent::ToolEnd { index });
                                    self.completed_tool_calls += 1;
                                    self.phase = DsmlStreamPhase::InCalls;
                                }
                                InvokeBoundary::CallsClose => {
                                    self.buf.drain_to(bpos + blen);
                                    out.push(StreamEvent::ToolEnd { index });
                                    self.truncated_tool_call = true;
                                    self.phase = DsmlStreamPhase::Prose;
                                }
                                InvokeBoundary::InvokeOpen => {
                                    // Unclosed invoke followed by another invoke opener: leave JSON
                                    // unclosed, mark truncated, and preserve the next opener for InCalls.
                                    self.buf.drain_to(bpos);
                                    out.push(StreamEvent::ToolEnd { index });
                                    self.truncated_tool_call = true;
                                    self.phase = DsmlStreamPhase::InCalls;
                                }
                            }
                            continue;
                        }
                    }

                    if let Some(pp) = dsml_marker_pos {
                        let rest_from_pp = &self.buf.text[pp..];
                        if !rest_from_pp.starts_with(PARAM_PREFIX) {
                            if !is_done
                                && earliest_boundary.is_none()
                                && (PARAM_PREFIX.starts_with(rest_from_pp)
                                    || INVOKE_OPEN.text.starts_with(rest_from_pp))
                            {
                                if pp > 0 {
                                    self.buf.drain_to(pp);
                                }
                                break;
                            }
                            // Malformed or partial DSML opener (e.g. `<｜DSML｜ param`) before
                            // close/next-invoke/EOS: treat as truncated and leave JSON unclosed.
                            if let Some((bpos, blen, bkind)) = earliest_boundary {
                                match bkind {
                                    InvokeBoundary::InvokeOpen => self.buf.drain_to(bpos),
                                    InvokeBoundary::InvokeClose | InvokeBoundary::CallsClose => {
                                        self.buf.drain_to(bpos + blen)
                                    }
                                };
                                out.push(StreamEvent::ToolEnd { index });
                                self.truncated_tool_call = true;
                                self.phase = if bkind == InvokeBoundary::CallsClose {
                                    DsmlStreamPhase::Prose
                                } else {
                                    DsmlStreamPhase::InCalls
                                };
                                continue;
                            }
                            if is_done {
                                out.push(StreamEvent::ToolEnd { index });
                                self.truncated_tool_call = true;
                                self.buf.clear();
                                self.phase = DsmlStreamPhase::Prose;
                                break;
                            }
                            if pp > 0 {
                                self.buf.drain_to(pp);
                            }
                            break;
                        }
                        let pns = pp + PARAM_PREFIX.len();
                        let header_parsed = self.buf.text[pns..].find("\" string=\"").and_then(|pne_rel| {
                            let flag_start = pns + pne_rel + "\" string=\"".len();
                            self.buf.text[flag_start..].find("\">").map(|flag_end_rel| {
                                (pne_rel, flag_start, flag_end_rel, flag_start + flag_end_rel + 2)
                            })
                        });
                        if let Some((pne_rel, flag_start, flag_end_rel, header_end)) = header_parsed {
                            if let Some((bpos, blen, bkind)) = earliest_boundary {
                                if bpos < header_end {
                                    match bkind {
                                        InvokeBoundary::InvokeOpen => self.buf.drain_to(bpos),
                                        InvokeBoundary::InvokeClose | InvokeBoundary::CallsClose => {
                                            self.buf.drain_to(bpos + blen)
                                        }
                                    };
                                    out.push(StreamEvent::ToolEnd { index });
                                    self.truncated_tool_call = true;
                                    self.phase = if bkind == InvokeBoundary::CallsClose {
                                        DsmlStreamPhase::Prose
                                    } else {
                                        DsmlStreamPhase::InCalls
                                    };
                                    continue;
                                }
                            }
                            let pname_slice = &self.buf.text[pns..pns + pne_rel];
                            let flag_slice = &self.buf.text[flag_start..flag_start + flag_end_rel];
                            let valid_flag = matches!(flag_slice, "true" | "false");
                            if !valid_flag || self.buf.has_mark_in(pns, pns + pne_rel)
                                || self.param_names.iter().any(|p| p == pname_slice) {
                                // Parameter header with a nested marker, a name already used in this invoke, or an
                                // invalid `string="..."` value: mark truncated and leave JSON unclosed.
                                if let Some((bpos, blen, bkind)) = earliest_boundary {
                                    match bkind {
                                        InvokeBoundary::InvokeOpen => self.buf.drain_to(bpos),
                                        InvokeBoundary::InvokeClose | InvokeBoundary::CallsClose => {
                                            self.buf.drain_to(bpos + blen)
                                        }
                                    };
                                    out.push(StreamEvent::ToolEnd { index });
                                    self.truncated_tool_call = true;
                                    self.phase = if bkind == InvokeBoundary::CallsClose {
                                        DsmlStreamPhase::Prose
                                    } else {
                                        DsmlStreamPhase::InCalls
                                    };
                                } else {
                                    self.buf.drain_to(header_end);
                                    out.push(StreamEvent::ToolEnd { index });
                                    self.truncated_tool_call = true;
                                    self.phase = DsmlStreamPhase::InCalls;
                                }
                                continue;
                            }
                            let pname = pname_slice.to_string();
                            self.param_names.push(pname.clone());
                            let is_string = flag_slice == "true";
                            self.buf.drain_to(header_end);
                            let mut key_prefix = String::with_capacity(pname.len() + 8);
                            if param_count > 0 {
                                key_prefix.push(',');
                            }
                            key_prefix.push('"');
                            crate::push_json_escaped(&mut key_prefix, &pname);
                            key_prefix.push_str("\":");
                            if is_string {
                                key_prefix.push('"');
                                push_coalesced_event(
                                    out,
                                    StreamEvent::ToolArgsDelta {
                                        index,
                                        json_delta: key_prefix,
                                    },
                                );
                                self.phase = DsmlStreamPhase::InStringParam {
                                    index,
                                    param_count: param_count + 1,
                                };
                            } else {
                                self.phase = DsmlStreamPhase::InRawParam {
                                    index,
                                    param_count: param_count + 1,
                                    key_prefix,
                                    raw_value: String::new(),
                                };
                            }
                            continue;
                        }
                        if let Some((bpos, blen, bkind)) = earliest_boundary {
                            match bkind {
                                InvokeBoundary::InvokeOpen => self.buf.drain_to(bpos),
                                InvokeBoundary::InvokeClose | InvokeBoundary::CallsClose => {
                                    self.buf.drain_to(bpos + blen)
                                }
                            };
                            out.push(StreamEvent::ToolEnd { index });
                            self.truncated_tool_call = true;
                            self.phase = if bkind == InvokeBoundary::CallsClose {
                                DsmlStreamPhase::Prose
                            } else {
                                DsmlStreamPhase::InCalls
                            };
                            continue;
                        }
                        if is_done {
                            // Never synthesize closing "}" on truncated invoke: leave JSON
                            // unparseable so clients never execute partial tool arguments.
                            out.push(StreamEvent::ToolEnd { index });
                            self.truncated_tool_call = true;
                            self.buf.clear();
                            self.phase = DsmlStreamPhase::Prose;
                            break;
                        }
                        if pp > 0 {
                            self.buf.drain_to(pp);
                        }
                        break;
                    }

                    if is_done {
                        out.push(StreamEvent::ToolEnd { index });
                        self.truncated_tool_call = true;
                        self.buf.clear();
                        self.phase = DsmlStreamPhase::Prose;
                        break;
                    }
                    let hb = self.buf.holdback(&DSML_OPEN)
                        .max(self.buf.holdback(&INVOKE_CLOSE))
                        .max(self.buf.holdback(&CALLS_CLOSE));
                    let drop_len =
                        char_boundary_floor(&self.buf.text, self.buf.len().saturating_sub(hb));
                    if drop_len > 0 {
                        self.buf.drain_to(drop_len);
                    }
                    break;
                }

                DsmlStreamPhase::InStringParam { index, param_count } => {
                    if let Some((pos, blen, kind)) = find_earliest_param_boundary(&self.buf) {
                        match kind {
                            ParamBoundary::ParamClose => {
                                let mut delta = String::with_capacity(pos + 8);
                                crate::push_json_escaped(&mut delta, &self.buf.text[..pos]);
                                delta.push('"');
                                push_coalesced_event(
                                    out,
                                    StreamEvent::ToolArgsDelta {
                                        index,
                                        json_delta: delta,
                                    },
                                );
                                self.buf.drain_to(pos + blen);
                                self.phase = DsmlStreamPhase::InInvoke { index, param_count };
                            }
                            ParamBoundary::InvokeClose
                            | ParamBoundary::CallsClose
                            | ParamBoundary::InvokeOpen
                            | ParamBoundary::ParamOpen => {
                                if pos > 0 {
                                    let mut delta = String::with_capacity(pos + 8);
                                    crate::push_json_escaped(&mut delta, &self.buf.text[..pos]);
                                    push_coalesced_event(
                                        out,
                                        StreamEvent::ToolArgsDelta {
                                            index,
                                            json_delta: delta,
                                        },
                                    );
                                }
                                if kind == ParamBoundary::InvokeOpen {
                                    self.buf.drain_to(pos);
                                } else {
                                    self.buf.drain_to(pos + blen);
                                }
                                out.push(StreamEvent::ToolEnd { index });
                                self.truncated_tool_call = true;
                                self.phase = if kind == ParamBoundary::CallsClose {
                                    DsmlStreamPhase::Prose
                                } else {
                                    DsmlStreamPhase::InCalls
                                };
                            }
                        }
                        continue;
                    }
                    if is_done {
                        // Escape and emit remaining bytes of the unterminated string parameter
                        // without appending a closing quote or brace so clients never execute it.
                        if !self.buf.is_empty() {
                            let mut delta = String::with_capacity(self.buf.len() + 8);
                            crate::push_json_escaped(&mut delta, &self.buf.text);
                            push_coalesced_event(
                                out,
                                StreamEvent::ToolArgsDelta {
                                    index,
                                    json_delta: delta,
                                },
                            );
                        }
                        out.push(StreamEvent::ToolEnd { index });
                        self.truncated_tool_call = true;
                        self.buf.clear();
                        self.phase = DsmlStreamPhase::Prose;
                        break;
                    }
                    let hb = self.buf.holdback(&PARAM_CLOSE)
                        .max(self.buf.holdback(&INVOKE_CLOSE))
                        .max(self.buf.holdback(&CALLS_CLOSE))
                        .max(self.buf.holdback(&INVOKE_OPEN))
                        .max(self.buf.holdback(&PARAM_OPEN));
                    let cut = char_boundary_floor(&self.buf.text, self.buf.len().saturating_sub(hb));
                    if cut > 0 {
                        let mut delta = String::with_capacity(cut + 8);
                        crate::push_json_escaped(&mut delta, &self.buf.text[..cut]);
                        push_coalesced_event(
                            out,
                            StreamEvent::ToolArgsDelta {
                                index,
                                json_delta: delta,
                            },
                        );
                        self.buf.drain_to(cut);
                    }
                    break;
                }

                DsmlStreamPhase::InRawParam { .. } => {
                    let DsmlStreamPhase::InRawParam {
                        index,
                        param_count,
                        mut key_prefix,
                        mut raw_value,
                    } = std::mem::replace(&mut self.phase, DsmlStreamPhase::Prose)
                    else {
                        unreachable!()
                    };

                    if let Some((pos, blen, kind)) = find_earliest_param_boundary(&self.buf) {
                        match kind {
                            ParamBoundary::ParamClose => {
                                raw_value.push_str(&self.buf.text[..pos]);
                                self.buf.drain_to(pos + blen);
                                key_prefix.push_str(&format_non_string(&raw_value));
                                push_coalesced_event(
                                    out,
                                    StreamEvent::ToolArgsDelta {
                                        index,
                                        json_delta: key_prefix,
                                    },
                                );
                                self.phase = DsmlStreamPhase::InInvoke { index, param_count };
                            }
                            ParamBoundary::InvokeClose
                            | ParamBoundary::CallsClose
                            | ParamBoundary::InvokeOpen
                            | ParamBoundary::ParamOpen => {
                                // Premature closure of non-string parameter: do not synthesize
                                // JSON or count invocation as complete.
                                if kind == ParamBoundary::InvokeOpen {
                                    self.buf.drain_to(pos);
                                } else {
                                    self.buf.drain_to(pos + blen);
                                }
                                out.push(StreamEvent::ToolEnd { index });
                                self.truncated_tool_call = true;
                                self.phase = if kind == ParamBoundary::CallsClose {
                                    DsmlStreamPhase::Prose
                                } else {
                                    DsmlStreamPhase::InCalls
                                };
                            }
                        }
                        continue;
                    }
                    if is_done {
                        // Do not flush a partial raw value or synthesize "}": keep JSON
                        // unparseable so clients never execute a truncated tool call.
                        self.buf.clear();
                        out.push(StreamEvent::ToolEnd { index });
                        self.truncated_tool_call = true;
                        self.phase = DsmlStreamPhase::Prose;
                        break;
                    }
                    let hb = self.buf.holdback(&PARAM_CLOSE)
                        .max(self.buf.holdback(&INVOKE_CLOSE))
                        .max(self.buf.holdback(&CALLS_CLOSE))
                        .max(self.buf.holdback(&INVOKE_OPEN))
                        .max(self.buf.holdback(&PARAM_OPEN));
                    let cut = char_boundary_floor(&self.buf.text, self.buf.len().saturating_sub(hb));
                    if cut > 0 {
                        raw_value.push_str(&self.buf.text[..cut]);
                        self.buf.drain_to(cut);
                    }
                    self.phase = DsmlStreamPhase::InRawParam {
                        index,
                        param_count,
                        key_prefix,
                        raw_value,
                    };
                    break;
                }
            }
        }
    }
}

fn find_earliest_stop(haystack: &str, stops: &[String]) -> Option<(usize, String)> {
    let mut best: Option<(usize, &str)> = None;
    for seq in stops {
        if seq.is_empty() {
            continue;
        }
        if let Some(pos) = haystack.find(seq.as_str()) {
            if best.is_none_or(|(bpos, _)| pos < bpos) {
                best = Some((pos, seq.as_str()));
            }
        }
    }
    best.map(|(pos, seq)| (pos, seq.to_string()))
}

/// Truncate a completed raw decode at the earliest post-thinking stop sequence (if any).
pub fn truncate_at_stop_sequence(raw: &mut MarkedText, thinking_prefilled: bool, stops: &[String]) -> Option<String> {
    if stops.is_empty() {
        return None;
    }
    let post_start = if thinking_prefilled {
        raw.find(&THINK_CLOSE)? + THINK_CLOSE.text.len()
    } else {
        0
    };
    let (rel, seq) = find_earliest_stop(&raw.text[post_start..], stops)?;
    raw.truncate(post_start + rel);
    Some(seq)
}

/// Streaming post-thinking stop-sequence filter with exact cross-chunk holdback.
/// Zero-cost pass-through when `stops` is empty.
pub struct PostThinkStopFilter {
    in_thinking: bool,
    stops: Vec<String>,
    buf: MarkedText,
    matched: Option<String>,
}

fn earliest_pending_stop_start(buf: &str, match_pos: usize, stops: &[String]) -> Option<usize> {
    let bb = buf.as_bytes();
    let mut best: Option<usize> = None;
    for s in stops {
        let sb = s.as_bytes();
        let max_len = bb.len().min(sb.len().saturating_sub(1));
        for len in 1..=max_len {
            let start = bb.len() - len;
            if start < match_pos && bb.ends_with(&sb[..len]) {
                best = Some(best.map_or(start, |b| b.min(start)));
            }
        }
    }
    best
}

impl PostThinkStopFilter {
    pub fn new(thinking_prefilled: bool, stops: Vec<String>) -> Self {
        Self {
            in_thinking: thinking_prefilled,
            stops,
            buf: MarkedText::default(),
            matched: None,
        }
    }

    pub fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    pub fn matched(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    pub fn push(&mut self, delta: &MarkedText, is_done: bool, out: &mut MarkedText) -> bool {
        if self.matched.is_some() {
            return true;
        }
        if self.stops.is_empty() {
            out.push(delta);
            return false;
        }
        self.buf.push(delta);
        loop {
            if self.in_thinking {
                // `</think>` arrives as one token: either it is here or nothing has to wait.
                let end = self.buf.find(&THINK_CLOSE).map(|pos| pos + THINK_CLOSE.text.len());
                self.buf.move_prefix(end.unwrap_or(self.buf.len()), out);
                if end.is_none() {
                    break;
                }
                self.in_thinking = false;
                continue;
            }
            if let Some((pos, seq)) = find_earliest_stop(&self.buf.text, &self.stops) {
                if !is_done {
                    if let Some(pending_start) =
                        earliest_pending_stop_start(&self.buf.text, pos, &self.stops)
                    {
                        let cut = char_boundary_floor(&self.buf.text, pending_start);
                        if cut > 0 {
                            self.buf.move_prefix(cut, out);
                        }
                        break;
                    }
                }
                self.buf.move_prefix(pos, out);
                self.buf.clear();
                self.matched = Some(seq);
                return true;
            }
            if is_done {
                self.buf.move_prefix(self.buf.len(), out);
                break;
            }
            let hb = self
                .stops
                .iter()
                .map(|s| suffix_prefix_holdback(&self.buf.text, s))
                .max()
                .unwrap_or(0);
            let cut = char_boundary_floor(&self.buf.text, self.buf.len().saturating_sub(hb));
            if cut > 0 {
                self.buf.move_prefix(cut, out);
            }
            break;
        }
        self.matched.is_some()
    }
}

/// Test shim for `&str` input: every control-token spelling counts as the real token. A spelling
/// split across calls is kept until it is complete, as a tokenizer would deliver it.
#[cfg(test)]
#[derive(Default)]
pub struct TrustedChunks(String);

#[cfg(test)]
impl TrustedChunks {
    pub fn push(&mut self, chunk: &str, is_done: bool) -> MarkedText {
        self.0.push_str(chunk);
        let hold = if is_done {
            0
        } else {
            // `｜` both ends and starts the DSML token: look only behind the last complete one.
            let done = [DSML_TOKEN, THINK_END].iter().filter_map(|t| self.0.rfind(t).map(|i| i + t.len())).max();
            let open = &self.0[done.unwrap_or(0)..];
            [DSML_TOKEN, THINK_END].iter().map(|t| suffix_prefix_holdback(open, t)).max().unwrap()
        };
        let tail = self.0.split_off(self.0.len() - hold);
        let ready = std::mem::replace(&mut self.0, tail);
        trusted(&ready)
    }
}

#[cfg(test)]
pub fn trusted(text: &str) -> MarkedText {
    let mut marks: Vec<usize> = [DSML_TOKEN, THINK_END]
        .iter()
        .flat_map(|t| text.match_indices(t).map(|(i, _)| i))
        .collect();
    marks.sort_unstable();
    MarkedText { text: text.to_string(), marks }
}

// `&str` entry points of the older tests, with every spelling trusted.
#[cfg(test)]
impl StreamingDsmlSseState {
    pub fn push_str<F>(&mut self, delta: &str, is_done: bool, format_non_string: &F, out: &mut Vec<StreamEvent>)
    where
        F: Fn(&str) -> String,
    {
        let ready = self.trusted_input.push(delta, is_done);
        self.push(&ready, is_done, format_non_string, out);
    }
}

#[cfg(test)]
pub fn parse_completion_with_think(raw: &str, thinking_prefilled: bool, parse_tools: bool) -> ParsedCompletion {
    parse_completion(&trusted(raw), thinking_prefilled, parse_tools)
}

#[cfg(test)]
pub fn parse_dsml_completion_with_think(raw: &str, thinking_prefilled: bool) -> ParsedCompletion {
    parse_completion_with_think(raw, thinking_prefilled, true)
}

#[cfg(test)]
pub fn parse_dsml_completion(raw: &str) -> ParsedCompletion {
    parse_completion_with_think(raw, false, true)
}

/// Whole-buffer reparse on every chunk: the reference for tool calls closed so far.
#[cfg(test)]
pub struct StreamingDsmlParser {
    buf: String,
    emitted_calls: usize,
    thinking_prefilled: bool,
}

#[cfg(test)]
impl StreamingDsmlParser {
    pub fn with_thinking(thinking_prefilled: bool) -> Self {
        Self { buf: String::new(), emitted_calls: 0, thinking_prefilled }
    }

    pub fn push_chunk(&mut self, delta: &str) -> Vec<ToolCall> {
        self.buf.push_str(delta);
        let mut calls = self.finish().tool_calls;
        let new = calls.split_off(self.emitted_calls.min(calls.len()));
        self.emitted_calls += new.len();
        new
    }

    pub fn finish(&self) -> ParsedCompletion {
        parse_dsml_completion_with_think(&self.buf, self.thinking_prefilled)
    }
}
