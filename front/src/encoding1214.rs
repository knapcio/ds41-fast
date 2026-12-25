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
        let mut cursor = 0usize;
        while cursor < s.len() {
            let mut best: Option<(usize, usize)> = None;
            for &gtok in &GROUNDING_TOKENS {
                if let Some(pos) = s[cursor..].find(gtok) {
                    let abs = cursor + pos;
                    if best.map_or(true, |(b_pos, _)| abs < b_pos) {
                        best = Some((abs, abs + gtok.len()));
                    }
                }
            }
            match best {
                Some((st, en)) => {
                    self.special_spans.push((base + st, base + en));
                    cursor = en;
                }
                None => break,
            }
        }
    }

    /// The prompt ends in an open `<think>`, so the completion starts with reasoning.
    pub fn opens_thinking(&self) -> bool {
        self.special_spans.last().is_some_and(|&(s, e)| e == self.text.len() && &self.text[s..e] == THINK_START)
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
            let at: Vec<usize> = (0..m.blocks.len())
                .filter(|&i| matches!(m.blocks[i], ContentBlock::ToolResult { .. }))
                .collect();
            let mut results: Vec<ContentBlock> = at.iter().map(|&i| m.blocks[i].clone()).collect();
            results.sort_by_key(|b| match b {
                ContentBlock::ToolResult { id, .. } => call_at.get(id).copied().unwrap_or(0),
                _ => 0,
            });
            for (i, b) in at.into_iter().zip(results) {
                m.blocks[i] = b;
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
pub fn encode_normalized(
    messages: &[ChatMessage],
    thinking_mode: bool,
    reasoning_effort: u32,
) -> Result<EncodedPrompt, String> {
    let mut p = EncodedPrompt::new();
    p.push_special(BOS_TOKEN);
    let drop_thinking = !messages.iter().any(|m| m.has_tools);
    let last_user = last_user_index(messages);
    // Whether message `idx` belongs to the current turn, or all turns keep their reasoning.
    let keeps_thinking = |idx: usize| thinking_mode && (!drop_thinking || last_user.is_none_or(|u| idx >= u));
    let mut open = false; // the prompt ends where the model continues

    for (idx, m) in messages.iter().enumerate() {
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
            p.push_special(ASSISTANT_TOKEN);
            p.push_special(if keeps_thinking(idx) { THINK_START } else { THINK_END });
            open = true;
        }
    }
    if !open {
        p.push_special(ASSISTANT_TOKEN);
        p.push_special(if thinking_mode { THINK_START } else { THINK_END });
    }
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
}
