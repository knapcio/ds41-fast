//! Exact Rust port of DeepSeek-V4.1-Flash-1214 control-token-safe prompt encoding.
//!
//! Includes full multi-turn `tool` role merging and assistant `tool_calls` DSML history rendering
//! alongside anti-injection `special_spans`, 8 grounding tokens, and image blocks in `tool_result`.

use std::collections::HashMap;

use crate::dsml_parser::ToolCall;

pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const SYSTEM_TOKEN: &str = "<｜System｜>";
pub const USER_TOKEN: &str = "<｜User｜>";
pub const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const IMAGE_TOKEN: &str = "<｜deepseek_image｜>";
pub const IMAGE_TOKEN_ID: i32 = 129264;
pub const LATEST_REMINDER_TOKEN: &str = "<｜latest_reminder｜>";
pub const DSML_TOKEN: &str = "｜DSML｜";

pub const GROUNDING_TOKENS: [&str; 8] = [
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedPrompt {
    pub text: String,
    pub special_spans: Vec<(usize, usize)>,
}

impl EncodedPrompt {
    pub fn new() -> Self {
        Self { text: String::new(), special_spans: Vec::new() }
    }

    pub fn push_literal(&mut self, s: &str) {
        self.text.push_str(s);
    }

    pub fn push_special(&mut self, tok: &str) {
        if tok.is_empty() { return; }
        let start = self.text.len();
        self.text.push_str(tok);
        let end = self.text.len();
        self.special_spans.push((start, end));
    }

    pub fn push_assistant_content(&mut self, s: &str) {
        let base = self.text.len();
        self.text.push_str(s);
        // Each grounding token starts with '<' and contains no other '<', so one pass finds them all.
        for (start, _) in s.match_indices('<') {
            if let Some(token) = GROUNDING_TOKENS.iter().find(|&&tok| s[start..].starts_with(tok)) {
                self.special_spans.push((base + start, base + start + token.len()));
            }
        }
    }

    /// The prompt ends in an open `<think>`, so the completion starts with reasoning.
    pub fn opens_thinking(&self) -> bool {
        self.special_spans.last().is_some_and(|&(s, e)| e == self.text.len() && &self.text[s..e] == THINK_START)
    }

    /// The prompt ends where a new answer starts: in an open `<think>` or right after `</think>`. False after a task token and
    /// after text that the model is to continue (`wo_eos`).
    pub fn starts_answer(&self) -> bool {
        self.opens_thinking()
            || self.special_spans.last().is_some_and(|&(s, e)| e == self.text.len() && &self.text[s..e] == THINK_END)
    }

    pub fn segments(&self) -> Vec<(bool, &str)> {
        let mut out = Vec::new();
        let mut cur = 0usize;
        for &(s, e) in &self.special_spans {
            if s > cur { out.push((false, &self.text[cur..s])); }
            out.push((true, &self.text[s..e]));
            cur = e;
        }
        if cur < self.text.len() { out.push((false, &self.text[cur..])); }
        out
    }
}

#[derive(Debug, Clone)]
pub enum ContentBlock {
    Text(String),
    Tools { schemas: String, instruction: String },
    /// `response_format` of a system message, serialized.
    ResponseFormat(String),
    /// Index into the images collected while the request was parsed.
    Image(usize),
    ToolResult { id: String, blocks: Vec<ContentBlock> },
    /// A block type the format cannot carry, shown to the model by name.
    Unsupported(String),
}

impl ContentBlock {
    /// About what it takes in memory, twice its place because a vector has spare room. The blocks of a tool result are not in it.
    pub fn bytes(&self) -> usize {
        2 * size_of::<Self>() + match self {
            Self::Text(t) | Self::ResponseFormat(t) | Self::Unsupported(t) | Self::ToolResult { id: t, .. } => t.capacity(),
            Self::Tools { schemas, instruction } => schemas.capacity() + instruction.capacity(),
            Self::Image(_) => 0,
        }
    }
}

// 1214 render_tools. Only the fixed example contains trusted DSML markers.
fn render_tools(p: &mut EncodedPrompt, schemas: &str, instruction: &str) {
    const EXAMPLE: &str = r#"

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:

<｜DSML｜ calls>
<｜DSML｜ invoke name="$TOOL_NAME">
<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
...
</｜DSML｜ invoke>
<｜DSML｜ invoke name="$TOOL_NAME2">
...
</｜DSML｜ invoke>
</｜DSML｜ calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by "#;
    for (i, part) in EXAMPLE.split(DSML_TOKEN).enumerate() {
        if i > 0 { p.push_special(DSML_TOKEN); }
        p.push_literal(part);
    }
    p.push_special(THINK_START);
    p.push_literal("), you MUST output your complete reasoning inside ");
    p.push_special(THINK_START);
    p.push_literal("...");
    p.push_special(THINK_END);
    p.push_literal(" BEFORE any tool calls or final response.\n\nOtherwise, output directly after ");
    p.push_special(THINK_END);
    p.push_literal(" with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    p.push_literal(schemas);
    p.push_literal("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
    p.push_literal(instruction);
}

#[derive(Debug, Clone, Default)]
pub struct ChatMessage {
    pub role: String, // "system" | "developer" | "user" | "assistant" | "tool" | "latest_reminder"
    pub blocks: Vec<ContentBlock>,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    /// IDs of `tool_calls`, same order ("" = none given).
    pub tool_call_ids: Vec<String>,
    /// `tool` role: the call this result answers.
    pub tool_call_id: String,
    /// The message declares tools. They are rendered only in a system message.
    pub has_tools: bool,
    /// Quick-instruction task (`action`, `query`, ...) of the official format.
    pub task: Option<String>,
    /// Leave the assistant turn open, so that the model continues it.
    pub wo_eos: bool,
}

impl ChatMessage {
    /// About what it takes in memory without its role and the blocks of its content.
    pub fn own_bytes(&self) -> usize {
        let ids = self.tool_call_ids.iter().map(|id| 2 * size_of::<String>() + id.capacity()).sum::<usize>();
        let added = self.blocks.iter().filter(|b| matches!(b, ContentBlock::Tools { .. } | ContentBlock::ResponseFormat(_)));
        2 * size_of::<Self>() + self.reasoning.as_ref().map_or(0, String::capacity) + self.tool_call_id.capacity() + self.task.as_ref().map_or(0, String::capacity)
            + self.tool_calls.iter().map(ToolCall::bytes).sum::<usize>() + ids + added.map(ContentBlock::bytes).sum::<usize>()
    }
}

fn task_token(task: &str) -> Option<&'static str> {
    Some(match task {
        "action" => "<｜action｜>",
        "query" => "<｜query｜>",
        "authority" => "<｜authority｜>",
        "domain" => "<｜domain｜>",
        "title" => "<｜title｜>",
        "read_url" => "<｜read_url｜>",
        _ => return None,
    })
}

/// `merge_tool_messages` and `sort_tool_results_by_call_order` of the official encoder: tool
/// messages and consecutive user messages become one user message, and its tool results follow
/// the order of the calls in the preceding assistant message. `developer` becomes `system`.
/// Idempotent.
pub fn normalize_messages(messages: Vec<ChatMessage>) -> Vec<ChatMessage> {
    let mut out: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    for mut m in messages {
        match m.role.as_str() {
            "developer" => m.role = "system".to_string(),
            "tool" => {
                let block = ContentBlock::ToolResult { id: m.tool_call_id, blocks: m.blocks };
                match out.last_mut() {
                    Some(last) if last.role == "user" => last.blocks.push(block),
                    _ => out.push(ChatMessage {
                        role: "user".to_string(),
                        blocks: vec![block],
                        ..Default::default()
                    }),
                }
                continue;
            }
            "user" => {
                if let Some(last) = out.last_mut().filter(|l| l.role == "user" && l.task.is_none()) {
                    last.blocks.append(&mut m.blocks);
                    continue;
                }
            }
            _ => {}
        }
        out.push(m);
    }

    // Place of each call; the last one if an ID repeats.
    let mut call_at: HashMap<String, usize> = HashMap::new();
    for m in &mut out {
        if m.role == "assistant" && !m.tool_calls.is_empty() {
            call_at = m.tool_call_ids.iter().cloned().zip(0..).filter(|(id, _)| !id.is_empty()).collect();
        } else if m.role == "user" && !call_at.is_empty() {
            // Stable; an unknown ID sorts as the first call, like the official encoder.
            // Check monotonicity first so already-sorted tool results avoid all allocations/clones.
            let mut prev_key: Option<usize> = None;
            let mut sorted = true;
            for b in &m.blocks {
                if let ContentBlock::ToolResult { id, .. } = b {
                    let key = call_at.get(id).copied().unwrap_or(0);
                    if let Some(p) = prev_key {
                        if key < p {
                            sorted = false;
                            break;
                        }
                    }
                    prev_key = Some(key);
                }
            }
            if !sorted {
                let mut at: Vec<usize> = Vec::new();
                let mut results: Vec<(usize, ContentBlock)> = Vec::new();
                for (i, slot) in m.blocks.iter_mut().enumerate() {
                    if let ContentBlock::ToolResult { id, .. } = slot {
                        let key = call_at.get(id).copied().unwrap_or(0);
                        let moved = std::mem::replace(slot, ContentBlock::Text(String::new()));
                        at.push(i);
                        results.push((key, moved));
                    }
                }
                results.sort_by_key(|(key, _)| *key);
                for (i, (_, b)) in at.into_iter().zip(results) {
                    m.blocks[i] = b;
                }
            }
        }
    }
    out
}

/// Image indices in prompt order.
pub fn image_order(messages: &[ChatMessage]) -> Vec<usize> {
    fn walk(blocks: &[ContentBlock], out: &mut Vec<usize>) {
        for b in blocks {
            match b {
                ContentBlock::Image(i) => out.push(*i),
                ContentBlock::ToolResult { blocks, .. } => walk(blocks, out),
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    for m in messages {
        walk(&m.blocks, &mut out);
    }
    out
}

/// Returns `true` when `text` is blank or consists strictly of one or more balanced
/// `<system-reminder>...</system-reminder>` blocks separated by whitespace.
///
/// Fails closed (returns `false`) on any non-whitespace text outside reminder tags,
/// unclosed tags, or nested `<system-reminder>` tags.
fn is_system_reminder_only(text: &str) -> bool {
    const OPEN: &str = "<system-reminder>";
    const CLOSE: &str = "</system-reminder>";
    let mut rest = text.trim();
    while !rest.is_empty() {
        let Some(after_open) = rest.strip_prefix(OPEN) else {
            return false;
        };
        let Some(close_idx) = after_open.find(CLOSE) else {
            return false;
        };
        if after_open[..close_idx].contains(OPEN) {
            return false;
        }
        rest = after_open[close_idx + CLOSE.len()..].trim_start();
    }
    true
}

/// Last message that starts a user turn. A mid-conversation system message does; a user message
/// without real user text or top-level images (only tool results, optionally accompanied by
/// `<system-reminder>...</system-reminder>` blocks) does not.
fn last_user_index(messages: &[ChatMessage]) -> Option<usize> {
    messages.iter().enumerate().rposition(|(i, m)| match m.role.as_str() {
        "system" => i > 0,
        "user" => {
            if m.blocks.is_empty() {
                return true;
            }
            let has_tool_result = m.blocks.iter().any(|b| matches!(b, ContentBlock::ToolResult { .. }));
            m.blocks.iter().any(|b| match b {
                ContentBlock::Image(_) => true,
                ContentBlock::Text(t) => !(has_tool_result && !t.trim().is_empty() && is_system_reminder_only(t)),
                _ => false,
            })
        }
        _ => false,
    })
}

// Trusted text for this answer only. Never copy it into chat history or the Responses store.
pub const NO_TOOLS_HINT: &str = "Tools unavailable. Respond briefly without simulating calls. If the user specified exact text to accompany an action, return only that text.";

#[cfg(test)]
pub fn encode_normalized(
    messages: &[ChatMessage],
    thinking_mode: bool,
    reasoning_effort: u32,
) -> Result<EncodedPrompt, String> {
    encode_request(messages, thinking_mode, reasoning_effort, false)
}

/// The official DeepSeek-V4.1 prompt (`encoding/encoding.py` of the 1214 checkpoint), with the
/// same control-token boundaries. Reasoning of earlier turns is dropped unless the conversation
/// declares tools.
///
/// Intentional additions for serving compatibility:
/// - The official encoder ends a conversation that stops at an assistant message, a reminder, or
///   the leading system message without a generation header. The header is appended here because
///   the server always generates a new turn.
/// - A `user` message containing tool results whose accompanying text blocks are exclusively
///   balanced `<system-reminder>...</system-reminder>` blocks (as injected by Claude Code) does
///   not advance `last_user_index`, preserving active tool-loop reasoning and KV prefix continuity.
///
/// `messages` must have gone through [`normalize_messages`].
pub fn encode_request(
    messages: &[ChatMessage],
    thinking_mode: bool,
    reasoning_effort: u32,
    no_tools_hint: bool,
) -> Result<EncodedPrompt, String> {
    let mut p = EncodedPrompt::new();
    p.push_special(BOS_TOKEN);
    let drop_thinking = !messages.iter().any(|m| m.has_tools);
    let last_user = last_user_index(messages);
    // Whether message `idx` belongs to the current turn, or all turns keep their reasoning.
    let keeps_thinking = |idx: usize| thinking_mode && (!drop_thinking || last_user.is_none_or(|u| idx >= u));
    let mut open = false; // the prompt ends where the model continues

    for (idx, m) in messages.iter().enumerate() {
        crate::limits::check_prompt(p.text.len())?;
        let role = m.role.as_str();
        if idx == 0 && (thinking_mode || role == "system") {
            p.push_special(SYSTEM_TOKEN);
            if thinking_mode {
                p.push_literal(&format!(
                    "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                    reasoning_effort.clamp(1, 100)
                ));
            }
        }
        open = false;
        match role {
            "system" => {
                if idx > 0 {
                    p.push_special(SYSTEM_TOKEN);
                }
                push_joined_text(&mut p, &m.blocks, EncodedPrompt::push_literal);
                for b in &m.blocks {
                    match b {
                        ContentBlock::Tools { schemas, instruction } => render_tools(&mut p, schemas, instruction),
                        ContentBlock::ResponseFormat(schema) => {
                            p.push_literal("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                            p.push_literal(schema);
                        }
                        _ => {}
                    }
                }
            }
            "user" => {
                p.push_special(USER_TOKEN);
                push_user_blocks(&mut p, &m.blocks)?;
            }
            "latest_reminder" => {
                p.push_special(LATEST_REMINDER_TOKEN);
                push_joined_text(&mut p, &m.blocks, EncodedPrompt::push_literal);
            }
            "assistant" => {
                let answers_task = idx > 0 && messages[idx - 1].task.is_some();
                if keeps_thinking(idx) && last_user.is_none_or(|u| !drop_thinking || idx > u) && !answers_task {
                    p.push_assistant_content(m.reasoning.as_deref().unwrap_or(""));
                    p.push_special(THINK_END);
                }
                push_joined_text(&mut p, &m.blocks, EncodedPrompt::push_assistant_content);
                if !m.tool_calls.is_empty() {
                    render_tool_calls(&mut p, &m.tool_calls);
                }
                if m.wo_eos {
                    open = true;
                } else {
                    p.push_special(EOS_TOKEN);
                }
            }
            other => return Err(format!("Unsupported role: {other}")),
        }

        let next = messages.get(idx + 1).map(|n| n.role.as_str());
        if !matches!(next, None | Some("assistant" | "latest_reminder")) {
            continue;
        }
        if let Some(task) = &m.task {
            let token = task_token(task).ok_or_else(|| format!("Unknown task: {task}"))?;
            if task == "action" {
                p.push_special(ASSISTANT_TOKEN);
                p.push_special(if thinking_mode { THINK_START } else { THINK_END });
            }
            p.push_special(token);
            open = true;
        } else if role == "user" || (role == "system" && idx > 0) {
            // Appending a system message before computing last_user would drop the reasoning
            // of a tool loop. Render only at the final user / tool-result boundary, never on a
            // task, a continuation or a schema-constrained answer.
            if no_tools_hint && next.is_none() && role == "user"
                && !messages.iter().flat_map(|m| &m.blocks).any(|b| matches!(b, ContentBlock::ResponseFormat(_)))
            {
                p.push_special(SYSTEM_TOKEN);
                p.push_literal(NO_TOOLS_HINT);
            }
            p.push_special(ASSISTANT_TOKEN);
            p.push_special(if keeps_thinking(idx) { THINK_START } else { THINK_END });
            open = true;
        }
    }
    if !open {
        p.push_special(ASSISTANT_TOKEN);
        p.push_special(if thinking_mode { THINK_START } else { THINK_END });
    }
    crate::limits::check_prompt(p.text.len())?;
    Ok(p)
}

/// Text blocks joined by blank lines, as the official encoder joins list content outside user
/// messages. Other block types are skipped.
fn push_joined_text(p: &mut EncodedPrompt, blocks: &[ContentBlock], push: fn(&mut EncodedPrompt, &str)) {
    let mut first = true;
    for b in blocks {
        if let ContentBlock::Text(t) = b {
            if !first {
                p.push_literal("\n\n");
            }
            first = false;
            push(p, t);
        }
    }
}

fn push_user_blocks(p: &mut EncodedPrompt, blocks: &[ContentBlock]) -> Result<(), String> {
    for (i, b) in blocks.iter().enumerate() {
        if i > 0 {
            p.push_literal("\n\n");
        }
        match b {
            ContentBlock::Text(t) => p.push_literal(t),
            ContentBlock::Image(_) => p.push_special(IMAGE_TOKEN),
            ContentBlock::Unsupported(kind) => p.push_literal(&format!("[Unsupported {kind}]")),
            ContentBlock::ToolResult { blocks, .. } => {
                p.push_literal("<tool_result>");
                push_user_blocks(p, blocks)?;
                p.push_literal("</tool_result>");
            }
            ContentBlock::Tools { .. } | ContentBlock::ResponseFormat(_) => {
                return Err("Tool schemas require a system message".to_string());
            }
        }
    }
    Ok(())
}

fn render_tool_calls(p: &mut EncodedPrompt, calls: &[ToolCall]) {
    let tag = |p: &mut EncodedPrompt, open: &str, rest: &str| {
        p.push_literal(open);
        p.push_special(DSML_TOKEN);
        p.push_literal(rest);
    };
    tag(p, "\n\n<", " calls>\n");
    for tc in calls {
        tag(p, "<", " invoke name=\"");
        p.push_literal(&tc.name);
        p.push_literal("\">\n");
        if tc.params.is_empty() {
            p.push_literal("\n");
        }
        for par in &tc.params {
            tag(p, "<", " parameter name=\"");
            p.push_assistant_content(&par.name);
            p.push_literal(if par.is_string { "\" string=\"true\">" } else { "\" string=\"false\">" });
            p.push_assistant_content(&par.value);
            tag(p, "</", " parameter>\n");
        }
        tag(p, "</", " invoke>\n");
    }
    tag(p, "</", " calls>");
}

#[cfg(test)]
pub fn encode_messages_1214(
    messages: &[ChatMessage],
    thinking_mode: bool,
    reasoning_effort: u32,
) -> Result<EncodedPrompt, String> {
    encode_normalized(&normalize_messages(messages.to_vec()), thinking_mode, reasoning_effort)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_reminder_only_parser_edge_cases() {
        // Positive cases: blank / whitespace and one or more balanced reminder blocks.
        assert!(is_system_reminder_only(""));
        assert!(is_system_reminder_only("   \n\t\r\n  "));
        assert!(is_system_reminder_only("<system-reminder>Keep going.</system-reminder>"));
        assert!(is_system_reminder_only("  <system-reminder>\nŁódź — 天気\n</system-reminder>  "));
        assert!(is_system_reminder_only(
            "<system-reminder>First</system-reminder>\n\n<system-reminder>Second</system-reminder>"
        ));
        assert!(is_system_reminder_only("<system-reminder></system-reminder>"));

        // Negative cases (fail closed): real user text, sandwiched text, unclosed/nested/malformed tags.
        assert!(!is_system_reminder_only("What does it return?"));
        assert!(!is_system_reminder_only("Leading <system-reminder>x</system-reminder>"));
        assert!(!is_system_reminder_only("<system-reminder>x</system-reminder> trailing"));
        assert!(!is_system_reminder_only(
            "<system-reminder>a</system-reminder>\nReal question\n<system-reminder>b</system-reminder>"
        ));
        assert!(!is_system_reminder_only("<system-reminder>unclosed"));
        assert!(!is_system_reminder_only("</system-reminder>"));
        assert!(!is_system_reminder_only("</system-reminder><system-reminder>x</system-reminder>"));
        assert!(!is_system_reminder_only(
            "<system-reminder>outer <system-reminder>inner</system-reminder>"
        ));
        assert!(!is_system_reminder_only(
            "<system-reminder>outer <system-reminder>inner</system-reminder> tail</system-reminder>"
        ));
        assert!(!is_system_reminder_only("<SYSTEM-REMINDER>uppercase</SYSTEM-REMINDER>"));
        assert!(!is_system_reminder_only("<system-reminder id=\"1\">attr</system-reminder>"));
    }

    #[test]
    fn grounding_tokens_in_answers_are_found_in_one_pass() {
        // The earliest token first, then on behind its end.
        fn slow(s: &str) -> Vec<(usize, usize)> {
            let (mut out, mut at) = (Vec::new(), 0);
            while let Some((p, t)) = GROUNDING_TOKENS.iter().filter_map(|t| s[at..].find(t).map(|p| (at + p, t.len()))).min() {
                out.push((p, p + t));
                at = p + t;
            }
            out
        }
        assert!(GROUNDING_TOKENS.iter().all(|t| t.rfind('<') == Some(0)), "push_assistant_content relies on it");
        let mut parts: Vec<&str> = GROUNDING_TOKENS.to_vec();
        parts.extend(["", "<", "<<", "<｜", "<｜box", "｜>", "<｜/", "<｜BOX｜>", "a < b", "ż", "天", "\n", "10,20", "<｜box｜"]);
        let mut x = 1u32;
        for _ in 0..3000 {
            let mut s = String::new();
            for _ in 0..12 {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                s.push_str(parts[(x >> 16) as usize % parts.len()]);
            }
            let mut p = EncodedPrompt::new();
            p.push_literal("ż");
            p.push_assistant_content(&s);
            let want: Vec<_> = slow(&s).iter().map(|&(a, b)| (a + 2, b + 2)).collect();
            assert_eq!((p.text.strip_prefix('ż'), p.special_spans), (Some(&s[..]), want));
        }
    }

    #[test]
    fn tool_none_hint_only_precedes_a_fresh_unconstrained_answer() {
        let user = ChatMessage { role: "user".into(), blocks: vec![ContentBlock::Text("x".into())], ..Default::default() };
        let schema = ChatMessage { role: "system".into(), blocks: vec![ContentBlock::ResponseFormat("{}".into())], ..Default::default() };
        let task = ChatMessage { task: Some("action".into()), ..user.clone() };
        let open = ChatMessage { role: "assistant".into(), wo_eos: true, ..user.clone() };
        let reminder = ChatMessage { role: "latest_reminder".into(), ..user.clone() };
        let skipped = [vec![task], vec![user.clone(), open], vec![schema, user.clone()], vec![user.clone(), reminder]];
        for thinking in [false, true] {
            for msgs in &skipped {
                assert_eq!(encode_request(msgs, thinking, 25, true).unwrap(), encode_normalized(msgs, thinking, 25).unwrap());
            }
            let hinted = encode_request(std::slice::from_ref(&user), thinking, 25, true).unwrap();
            let end = if thinking { THINK_START } else { THINK_END };
            assert!(hinted.text.ends_with(&format!("x{SYSTEM_TOKEN}{NO_TOOLS_HINT}{ASSISTANT_TOKEN}{end}")));
            assert_eq!(hinted.opens_thinking(), thinking);
        }
    }

    #[test]
    fn last_user_index_ignores_tool_result_reminder_continuations_only() {
        let user_msg = |blocks: Vec<ContentBlock>| ChatMessage {
            role: "user".to_string(),
            blocks,
            ..Default::default()
        };
        let asst_msg = || ChatMessage {
            role: "assistant".to_string(),
            reasoning: Some("plan".to_string()),
            ..Default::default()
        };
        let tr = || ContentBlock::ToolResult {
            id: "c1".to_string(),
            blocks: vec![ContentBlock::Text("ok".to_string())],
        };

        // Tool result + trailing reminder(s) does not advance past index 0.
        let msgs = vec![
            user_msg(vec![ContentBlock::Text("start".to_string())]),
            asst_msg(),
            user_msg(vec![
                tr(),
                ContentBlock::Text("<system-reminder>Keep going.</system-reminder>".to_string()),
            ]),
        ];
        assert_eq!(last_user_index(&msgs), Some(0));

        // Blank or whitespace-only user text after tool_result DOES start a new user turn.
        let blank_after_tool = vec![
            user_msg(vec![ContentBlock::Text("start".to_string())]),
            asst_msg(),
            user_msg(vec![tr(), ContentBlock::Text("".to_string())]),
        ];
        assert_eq!(last_user_index(&blank_after_tool), Some(2));
        let ws_after_tool = vec![
            user_msg(vec![ContentBlock::Text("start".to_string())]),
            asst_msg(),
            user_msg(vec![
                tr(),
                ContentBlock::Text("  \n".to_string()),
                ContentBlock::Text("<system-reminder>Keep going.</system-reminder>".to_string()),
            ]),
        ];
        assert_eq!(last_user_index(&ws_after_tool), Some(2));

        // Image nested inside tool_result + trailing reminder does not advance past index 0.
        let nested_img = vec![
            user_msg(vec![ContentBlock::Text("start".to_string())]),
            asst_msg(),
            user_msg(vec![
                ContentBlock::ToolResult {
                    id: "c1".to_string(),
                    blocks: vec![ContentBlock::Image(0)],
                },
                ContentBlock::Text("<system-reminder>Look closely.</system-reminder>".to_string()),
            ]),
        ];
        assert_eq!(last_user_index(&nested_img), Some(0));

        // Top-level user image alongside tool_result DOES start a new user turn.
        let top_img = vec![
            user_msg(vec![ContentBlock::Text("start".to_string())]),
            asst_msg(),
            user_msg(vec![
                tr(),
                ContentBlock::Image(0),
                ContentBlock::Text("<system-reminder>note</system-reminder>".to_string()),
            ]),
        ];
        assert_eq!(last_user_index(&top_img), Some(2));

        // Real user text alongside tool_result + reminder DOES start a new user turn.
        let real_followup = vec![
            user_msg(vec![ContentBlock::Text("start".to_string())]),
            asst_msg(),
            user_msg(vec![
                tr(),
                ContentBlock::Text("<system-reminder>note</system-reminder>".to_string()),
                ContentBlock::Text("Now summarize.".to_string()),
            ]),
        ];
        assert_eq!(last_user_index(&real_followup), Some(2));

        // Standalone user message containing only <system-reminder> (no tool_result) DOES start a turn.
        let standalone_reminder = vec![
            user_msg(vec![ContentBlock::Text("start".to_string())]),
            asst_msg(),
            user_msg(vec![ContentBlock::Text(
                "<system-reminder>standalone</system-reminder>".to_string(),
            )]),
        ];
        assert_eq!(last_user_index(&standalone_reminder), Some(2));

        // Empty user message (no tool_result) DOES start a turn.
        let empty_user = vec![
            user_msg(vec![ContentBlock::Text("start".to_string())]),
            asst_msg(),
            user_msg(Vec::new()),
        ];
        assert_eq!(last_user_index(&empty_user), Some(2));
    }

    #[test]
    fn normalize_messages_preserves_sorted_and_stably_permutes_unsorted_without_cloning() {
        let make_asst = |ids: &[&str]| ChatMessage {
            role: "assistant".to_string(),
            tool_calls: ids.iter().map(|id| ToolCall { name: format!("call:{id}"), params: Vec::new() }).collect(),
            tool_call_ids: ids.iter().map(|id| (*id).to_string()).collect(),
            ..Default::default()
        };
        let make_tool = |id: &str, text: &str, img: Option<usize>| {
            let mut blocks = vec![ContentBlock::Text(text.to_string())];
            if let Some(i) = img {
                blocks.push(ContentBlock::Image(i));
            }
            ChatMessage {
                role: "tool".to_string(),
                tool_call_id: id.to_string(),
                blocks,
                ..Default::default()
            }
        };

        // 1. Already-sorted tool results: preserve exact String buffer pointers (zero clone/re-alloc).
        let payload_a = "A".repeat(4096);
        let payload_b = "B".repeat(4096);
        let ptr_a = payload_a.as_ptr();
        let ptr_b = payload_b.as_ptr();
        let sorted_in = vec![
            make_asst(&["c1", "c2"]),
            ChatMessage {
                role: "tool".to_string(),
                tool_call_id: "c1".to_string(),
                blocks: vec![ContentBlock::Text(payload_a), ContentBlock::Image(0)],
                ..Default::default()
            },
            ChatMessage {
                role: "tool".to_string(),
                tool_call_id: "c2".to_string(),
                blocks: vec![ContentBlock::Text(payload_b), ContentBlock::Image(1)],
                ..Default::default()
            },
        ];
        let sorted_out = normalize_messages(sorted_in);
        assert_eq!(sorted_out.len(), 2);
        assert_eq!(image_order(&sorted_out), vec![0, 1]);
        match (&sorted_out[1].blocks[0], &sorted_out[1].blocks[1]) {
            (
                ContentBlock::ToolResult { id: id0, blocks: b0 },
                ContentBlock::ToolResult { id: id1, blocks: b1 },
            ) => {
                assert_eq!(id0, "c1");
                assert_eq!(id1, "c2");
                let ContentBlock::Text(ref t0) = b0[0] else { panic!("expected text") };
                let ContentBlock::Text(ref t1) = b1[0] else { panic!("expected text") };
                assert_eq!(t0.as_ptr(), ptr_a, "already-sorted path must not clone payload");
                assert_eq!(t1.as_ptr(), ptr_b, "already-sorted path must not clone payload");
            }
            _ => panic!("expected tool results"),
        }

        // 2. Unsorted tool results with unknown IDs, duplicate call IDs, and interleaved user text:
        //    must stably reorder into call order without cloning strings and preserve image order.
        let p0 = "third".repeat(512);
        let p1 = "unknown_first".repeat(512);
        let p2 = "first".repeat(512);
        let p3 = "unknown_second".repeat(512);
        let p4 = "second".repeat(512);
        let ptrs = [p0.as_ptr(), p1.as_ptr(), p2.as_ptr(), p3.as_ptr(), p4.as_ptr()];
        let unsorted_in = vec![
            make_asst(&["c0", "c1", "c2"]),
            ChatMessage {
                role: "user".to_string(),
                blocks: vec![
                    ContentBlock::ToolResult { id: "c2".into(), blocks: vec![ContentBlock::Text(p0), ContentBlock::Image(10)] },
                    ContentBlock::Text("interleaved note".into()),
                    ContentBlock::ToolResult { id: "unknown_a".into(), blocks: vec![ContentBlock::Text(p1), ContentBlock::Image(11)] },
                    ContentBlock::ToolResult { id: "c0".into(), blocks: vec![ContentBlock::Text(p2), ContentBlock::Image(12)] },
                    ContentBlock::ToolResult { id: "unknown_b".into(), blocks: vec![ContentBlock::Text(p3), ContentBlock::Image(13)] },
                    ContentBlock::ToolResult { id: "c1".into(), blocks: vec![ContentBlock::Text(p4), ContentBlock::Image(14)] },
                ],
                ..Default::default()
            },
        ];
        let unsorted_out = normalize_messages(unsorted_in);
        let blocks = &unsorted_out[1].blocks;
        // Interleaved non-tool block stays in slot 1; tool results stably sort as:
        // key 0: unknown_a (img 11, p1), c0 (img 12, p2), unknown_b (img 13, p3)
        // key 1: c1 (img 14, p4)
        // key 2: c2 (img 10, p0)
        assert!(matches!(&blocks[1], ContentBlock::Text(s) if s == "interleaved note"));
        assert_eq!(image_order(&unsorted_out), vec![11, 12, 13, 14, 10]);
        let expected = [
            (0usize, "unknown_a", ptrs[1]),
            (2usize, "c0", ptrs[2]),
            (3usize, "unknown_b", ptrs[3]),
            (4usize, "c1", ptrs[4]),
            (5usize, "c2", ptrs[0]),
        ];
        for (slot, want_id, want_ptr) in expected {
            let ContentBlock::ToolResult { id, blocks: inner } = &blocks[slot] else {
                panic!("expected tool result at {slot}");
            };
            assert_eq!(id, want_id);
            let ContentBlock::Text(ref t) = inner[0] else { panic!("expected text") };
            assert_eq!(t.as_ptr(), want_ptr, "unsorted permutation must move without cloning");
        }

        // 3. Repeated call ID uses last position (matches existing contract).
        let rep = vec![
            make_asst(&["dup", "mid", "dup"]),
            make_tool("dup", "d", Some(0)),
            make_tool("mid", "m", Some(1)),
        ];
        let rep_out = normalize_messages(rep);
        assert_eq!(image_order(&rep_out), vec![1, 0]);
    }
}
