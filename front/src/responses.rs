//! OpenAI Responses API: `POST /v1/responses`, `GET` and `DELETE /v1/responses/{id}`.
//!
//! A request becomes the same `ChatMessage` list the chat endpoint builds, over the stored items of
//! `previous_response_id` followed by the new input. Rendering is a function of that flat item list
//! and the current settings only, so chaining gives the same prompt tokens as sending the whole
//! conversation. The engine compares those tokens with its cached prefixes; a response ID never
//! selects KV.
//!
//! Parameters the server cannot honour are rejected, or, when they cannot change the output a
//! client relies on, listed in the response under `ds41.ignored_parameters`. Parameters the model
//! only sees as instructions are listed under `ds41.advisory_parameters`.

use crate::dsml_parser::{MarkedText, PostThinkStopFilter, StreamEvent, StreamingDsmlSseState, ToolCall, ToolParam};
use crate::encoding1214::{encode_request, image_order, normalize_messages, ChatMessage, ContentBlock, THINK_END};
use crate::json_schema::{self, CompiledSchema};
use crate::response_store::{above_free_part, heap_bytes, waiting_bytes, History, ResponseStore, StoreLimits};
use crate::think_budget::{Budget, Constraint};
use crate::tokenizer1214::BpeTokenizer1214;
use crate::{error_text, ffi, http_json_error, json_escape, parse_json, vision, EngineBackend, GenerationError, JsonVal};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MODEL: &str = "deepseek-v4.1-flash-1214";
const ROUTE: &str = "/v1/responses";
const SSE_HEADER: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";

static STORE: OnceLock<ResponseStore> = OnceLock::new();

pub fn store() -> &'static ResponseStore {
    STORE.get_or_init(|| ResponseStore::new(StoreLimits::from_env()))
}

// ---- Errors: every fallible step returns a complete HTTP error response ----

fn error_body(kind: &str, param: Option<&str>, code: Option<&str>, message: &str) -> String {
    let text = |v: &str| format!("\"{}\"", error_text(v));
    let quoted = |v: Option<&str>| v.map_or("null".to_string(), text);
    format!(
        "{{\"error\":{{\"message\":{},\"type\":\"{kind}\",\"param\":{},\"code\":{}}}}}",
        text(message),
        quoted(param),
        quoted(code)
    )
}

fn error(status: &str, kind: &str, param: Option<&str>, code: Option<&str>, message: &str) -> String {
    let body = error_body(kind, param, code, message);
    if status.starts_with("503") { crate::try_again(status, &body) } else { http_json_error(status, &body) }
}

fn error_retry_after(status: &str, kind: &str, param: Option<&str>, code: Option<&str>, message: &str, secs: u32) -> String {
    let body = error_body(kind, param, code, message);
    crate::try_again_after(status, &body, secs)
}

fn invalid(param: &str, message: &str) -> String {
    error("400 Bad Request", "invalid_request_error", Some(param), Some("invalid_value"), message)
}

fn unsupported(param: &str, message: &str) -> String {
    error("400 Bad Request", "invalid_request_error", Some(param), Some("unsupported_parameter"), message)
}

fn not_found(id: &str) -> String {
    let message = format!("Response with id '{id}' not found.");
    error("404 Not Found", "invalid_request_error", None, Some("response_not_found"), &message)
}

// ---- JSON helpers ----

fn js(s: &str) -> String {
    format!("\"{}\"", json_escape(s))
}

fn s(v: impl Into<String>) -> JsonVal {
    JsonVal::Str(v.into())
}

fn obj<const N: usize>(fields: [(&str, JsonVal); N]) -> JsonVal {
    JsonVal::Obj(fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

/// A field that is present and not null.
fn field<'a>(v: &'a JsonVal, key: &str) -> Option<&'a JsonVal> {
    v.get(key).filter(|v| !matches!(v, JsonVal::Null))
}

fn str_field<'a>(v: &'a JsonVal, key: &str) -> Option<&'a str> {
    v.get(key).and_then(JsonVal::as_str)
}

fn random_hex() -> Result<String, String> {
    let mut bytes = [0u8; 16];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .map_err(|e| {
            let message = format!("cannot allocate a response id: {e}");
            error("500 Internal Server Error", "server_error", None, None, &message)
        })?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

// ---- Request parameters ----

struct Request {
    /// Sampling, effort and tool fields in chat form, for the helpers shared with the chat API.
    chat: JsonVal,
    input: Vec<JsonVal>,
    instructions: Option<String>,
    previous: Option<String>,
    stream: bool,
    store: bool,
    parallel_tool_calls: bool,
    custom_tools: HashSet<String>,
    /// The tools that were declared in a namespace, as `namespace::name`.
    namespaced_tools: HashSet<String>,
    metadata: JsonVal,
    effort: Option<String>,
    tools: JsonVal,
    tool_choice: JsonVal,
    text_format: JsonVal,
    compiled_schema: Option<CompiledSchema>,
    requested_model: Option<String>,
    resolved_model: String,
    ignored: Vec<String>,
    advisory: Vec<String>,
}

impl Request {
    /// The tools as they came, their names and the instructions. The tools in chat form are in `chat`.
    fn own_bytes(&self) -> usize {
        heap_bytes(&self.tools)
            + self.instructions.as_ref().map_or(0, String::capacity)
            + name_bytes(self.custom_tools.iter().chain(&self.namespaced_tools))
    }
}

fn name_bytes<'a>(names: impl Iterator<Item = &'a String>) -> usize {
    names.map(|n| size_of::<String>() + n.capacity()).sum()
}

fn want_bool(key: &str, v: &JsonVal) -> Result<bool, String> {
    v.as_bool().ok_or_else(|| invalid(key, "Expected a boolean"))
}

fn want_str(key: &str, v: JsonVal) -> Result<String, String> {
    match v {
        JsonVal::Str(text) => Ok(text),
        _ => Err(invalid(key, "Expected a string")),
    }
}

/// Reject object fields outside `known` unless they are null or false.
fn only_fields(path: &str, v: &JsonVal, known: &[&str]) -> Result<(), String> {
    let JsonVal::Obj(entries) = v else {
        return Err(invalid(path, "Expected an object"));
    };
    for (key, value) in entries {
        if !known.contains(&key.as_str()) && !matches!(value, JsonVal::Null | JsonVal::Bool(false)) {
            let path = format!("{path}.{key}");
            return Err(unsupported(&path, &format!("'{path}' is not supported by this server")));
        }
    }
    Ok(())
}

fn parse_request(root: JsonVal, store_enabled: bool) -> Result<Request, String> {
    let JsonVal::Obj(entries) = root else {
        return Err(invalid("body", "Expected a JSON object"));
    };
    let mut r = Request {
        chat: JsonVal::Null,
        input: Vec::new(),
        instructions: None,
        previous: None,
        stream: false,
        store: store_enabled,
        parallel_tool_calls: true,
        custom_tools: HashSet::new(),
        namespaced_tools: HashSet::new(),
        metadata: JsonVal::Obj(Vec::new()),
        effort: None,
        tools: JsonVal::Arr(Vec::new()),
        tool_choice: s("auto"),
        text_format: obj([("type", s("text"))]),
        compiled_schema: None,
        requested_model: None,
        resolved_model: MODEL.to_string(),
        ignored: Vec::new(),
        advisory: Vec::new(),
    };
    let mut chat: Vec<(String, JsonVal)> = Vec::new();
    for (key, value) in entries {
        if matches!(value, JsonVal::Null) {
            continue;
        }
        let no = |message: &str| Err(unsupported(&key, message));
        match key.as_str() {
            "model" => {
                r.requested_model = Some(want_str(&key, value)?);
            }
            "input" => {
                r.input = match value {
                    JsonVal::Str(text) => {
                        vec![obj([("type", s("message")), ("role", s("user")), ("content", s(text))])]
                    }
                    JsonVal::Arr(items) => items,
                    _ => return Err(invalid("input", "Expected a string or an array of items")),
                }
            }
            "instructions" => r.instructions = Some(want_str(&key, value)?),
            "previous_response_id" => r.previous = Some(want_str(&key, value)?),
            "stream" => r.stream = want_bool(&key, &value)?,
            "store" => {
                r.store = want_bool(&key, &value)?;
                if r.store && !store_enabled {
                    return no("Response storage is disabled on this server; send store=false");
                }
            }
            "parallel_tool_calls" => r.parallel_tool_calls = want_bool(&key, &value)?,
            "background" => {
                if want_bool(&key, &value)? {
                    return no("Background mode is not supported; use stream=true");
                }
            }
            "max_output_tokens" => {
                let n = match &value {
                    JsonVal::Num(n) => n.parse::<i64>().ok().filter(|n| *n >= 1),
                    _ => None,
                };
                if n.is_none() {
                    return Err(invalid(&key, "Expected an integer >= 1"));
                }
                chat.push(("max_completion_tokens".to_string(), value));
            }
            "temperature" | "top_p" | "seed" => chat.push((key, value)),
            crate::think_budget::FIELD => {} // `create` has read it
            // Not a field of this API. The check of its value and the rest are in `parse_chat_req_params`.
            "metadata" => {
                let JsonVal::Obj(pairs) = &value else {
                    return Err(invalid(&key, "Expected an object of strings"));
                };
                let valid = pairs.len() <= 16
                    && pairs.iter().all(|(k, v)| {
                        k.chars().count() <= 64 && v.as_str().is_some_and(|v| v.chars().count() <= 512)
                    });
                if !valid {
                    return Err(invalid(&key, "Expected at most 16 pairs, keys up to 64 and string values up to 512 characters"));
                }
                r.metadata = value;
            }
            "reasoning" => {
                only_fields(&key, &value, &["effort", "summary", "generate_summary"])?;
                for k in ["summary", "generate_summary"] {
                    if field(&value, k).is_some() {
                        r.ignored.push(format!("reasoning.{k}"));
                    }
                }
                match field(&value, "effort") {
                    None => {}
                    Some(JsonVal::Str(e))
                        if matches!(e.as_str(), "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max") =>
                    {
                        r.effort = Some(e.clone());
                        chat.push(("reasoning_effort".to_string(), s(e.clone())));
                    }
                    Some(JsonVal::Num(n)) if n.parse::<i32>().is_ok_and(|n| (0..=100).contains(&n)) => {
                        chat.push(("reasoning_effort".to_string(), JsonVal::Num(n.clone())));
                    }
                    Some(_) => {
                        return Err(invalid(
                            "reasoning.effort",
                            "Expected none, minimal, low, medium, high, xhigh, max or an integer in [0, 100]",
                        ))
                    }
                }
            }
            "text" => {
                only_fields(&key, &value, &["format", "verbosity"])?;
                if let Some(fmt) = field(&value, "format") {
                    if json_schema::env_json_schema_enabled() {
                        r.compiled_schema = json_schema::compile_responses_text_format(fmt)
                            .map_err(|msg| invalid("text.format", &msg))?;
                        r.text_format = fmt.clone();
                    } else if str_field(fmt, "type") != Some("text") {
                        return Err(unsupported(
                            "text.format",
                            "Only the 'text' format is supported unless DS41_JSON_SCHEMA=1 is enabled",
                        ));
                    }
                }
                if field(&value, "verbosity").is_some_and(|v| v.as_str() != Some("medium")) {
                    return Err(unsupported("text.verbosity", "Only the default verbosity 'medium' is supported"));
                }
            }
            "tools" => r.tools = value,
            "tool_choice" => r.tool_choice = value,
            "truncation" => {
                if value.as_str() != Some("disabled") {
                    return no("Only truncation='disabled' is supported; the server never drops input");
                }
            }
            "include" => {
                let items = value.as_arr().ok_or_else(|| invalid("include", "Expected an array"))?;
                for item in items {
                    match item.as_str() {
                        // Agents send this with every request. `encrypted_content` stays absent.
                        Some(v @ "reasoning.encrypted_content") => r.ignored.push(format!("include[{v}]")),
                        Some(v) => return no(&format!("include value '{v}' is not supported")),
                        None => return Err(invalid("include", "Expected an array of strings")),
                    }
                }
            }
            "service_tier" => {
                if !matches!(value.as_str(), Some("auto" | "default")) {
                    return no("Only service_tier 'auto' and 'default' are supported");
                }
            }
            "stream_options" => only_fields(&key, &value, &[])?,
            "top_logprobs" => {
                if value.as_f64() != Some(0.0) {
                    return no("Log probabilities are not supported");
                }
            }
            "user" | "safety_identifier" | "prompt_cache_key" | "prompt_cache_retention" | "client_metadata" => {
                r.ignored.push(key)
            }
            "conversation" | "prompt" | "max_tool_calls" | "context_management" => {
                return no(&format!("'{key}' is not supported by this server"));
            }
            _ => {
                let message = format!("Unknown parameter: '{key}'.");
                return Err(error("400 Bad Request", "invalid_request_error", Some(&key), Some("unknown_parameter"), &message));
            }
        }
    }
    parse_tools(&mut r, &mut chat)?;
    r.chat = JsonVal::Obj(chat);
    Ok(r)
}

/// One `function` or `custom` tool in chat form. `namespace` has the name and the description of the one it is in.
fn parse_tool(
    r: &mut Request,
    names: &mut HashSet<String>,
    tool: &mut JsonVal,
    path: &str,
    namespace: Option<&JsonVal>,
) -> Result<JsonVal, String> {
    let kind = str_field(tool, "type").unwrap_or("").to_string();
    let custom = match kind.as_str() {
        "function" => false,
        "custom" => true,
        _ => {
            let message = format!("Tool type '{kind}' is not supported; only 'function' and 'custom' tools, run by the client, and namespaces of them are");
            return Err(unsupported(&format!("{path}.type"), &message));
        }
    };
    let name = str_field(tool, "name").filter(|n| !n.is_empty()).map(str::to_string);
    let Some(name) = name else {
        return Err(invalid(&format!("{path}.name"), "Expected a non-empty string"));
    };
    let full = full_name(path, &name, namespace.and_then(|n| n.get("name")))?;
    if !names.insert(full.clone()) {
        return Err(invalid(&format!("{path}.name"), &format!("Duplicate tool name '{full}'")));
    }
    if namespace.is_some() {
        r.namespaced_tools.insert(full.clone());
        description(tool, path)?;
    }
    let mut description = field(tool, "description").cloned();
    let parameters = if custom {
        only_fields(path, tool, &["type", "name", "description", "format"])?;
        if let Some(format) = field(tool, "format").filter(|f| str_field(f, "type") != Some("text")) {
            // Grammars are shown to the model, not enforced.
            let (Some("grammar"), Some(syntax), Some(definition)) =
                (str_field(format, "type"), str_field(format, "syntax"), str_field(format, "definition"))
            else {
                return Err(invalid(&format!("{path}.format"), "Expected type 'text', or 'grammar' with syntax and definition"));
            };
            let mut text = description.as_ref().and_then(JsonVal::as_str).unwrap_or("").to_string();
            if !text.is_empty() {
                text.push_str("\n\n");
            }
            let _ = write!(text, "The input must match this {syntax} grammar:\n{definition}");
            description = Some(s(text));
            r.advisory.push(format!("{path}.format"));
        }
        r.custom_tools.insert(full);
        let input = obj([("type", s("string")), ("description", s("Raw tool input"))]);
        Some(obj([
            ("type", s("object")),
            ("properties", obj([("input", input)])),
            ("required", JsonVal::Arr(vec![s("input")])),
        ]))
    } else {
        only_fields(path, tool, &["type", "name", "description", "parameters", "strict"])?;
        if let JsonVal::Obj(entries) = &mut *tool {
            let strict = entries.iter().any(|(k, v)| k == "strict" && matches!(v, JsonVal::Bool(true)));
            if strict {
                r.ignored.push(format!("{path}.strict"));
            }
            entries.retain(|(k, _)| k != "strict");
            entries.push(("strict".to_string(), JsonVal::Bool(false)));
        }
        field(tool, "parameters").cloned()
    };
    let mut function = vec![("name".to_string(), s(name))];
    function.extend(description.map(|d| ("description".to_string(), d)));
    function.extend(parameters.map(|p| ("parameters".to_string(), p)));
    function.extend(namespace.map(|n| ("namespace".to_string(), n.clone())));
    Ok(obj([("type", s("function")), ("function", JsonVal::Obj(function))]))
}

/// The description of a namespace or of a tool in one.
fn description<'a>(v: &'a JsonVal, path: &str) -> Result<Option<&'a str>, String> {
    let text = |d: &'a JsonVal| d.as_str().ok_or_else(|| invalid(&format!("{path}.description"), "Expected a string"));
    field(v, "description").map(text).transpose()
}

/// The name the model knows a tool by: `namespace::name`, as in the chat API, or the plain name without a namespace.
/// A call is split at the first `::`, so here, unlike in the chat API, the name cannot repeat the namespace.
fn full_name(path: &str, name: &str, namespace: Option<&JsonVal>) -> Result<String, String> {
    let Some(namespace) = namespace else { return Ok(name.to_string()) };
    let namespace = namespace_name(&format!("{path}.namespace"), namespace.as_str())?;
    if name.is_empty() || name.contains("::") {
        return Err(invalid(&format!("{path}.name"), "Expected a non-empty string without '::' for a tool in a namespace"));
    }
    Ok(format!("{namespace}::{name}"))
}

/// With a `:` at its end the first `::` of the full name would come too early.
fn namespace_name<'a>(path: &str, name: Option<&'a str>) -> Result<&'a str, String> {
    name.filter(|n| !n.is_empty() && !n.contains("::") && !n.ends_with(':'))
        .ok_or_else(|| invalid(path, "Expected a non-empty string without '::' and without ':' at the end"))
}

/// A namespace is copied for each of its tools, so a short request could take any amount of memory. The descriptions go
/// into the prompt as often: this is about a million tokens.
const MAX_NAMESPACE_COPIES: usize = 4 << 20;

/// Convert Responses tools and tool_choice to chat form and build the tools echoed to the client.
fn parse_tools(r: &mut Request, chat: &mut Vec<(String, JsonVal)>) -> Result<(), String> {
    let mut tools = std::mem::replace(&mut r.tools, JsonVal::Null);
    let JsonVal::Arr(entries) = &mut tools else {
        return Err(invalid("tools", "Expected an array"));
    };
    let mut names = HashSet::new();
    let mut chat_tools = Vec::with_capacity(entries.len());
    let mut copies = 0;
    for (i, tool) in entries.iter_mut().enumerate() {
        let path = format!("tools[{i}]");
        if str_field(tool, "type") != Some("namespace") {
            chat_tools.push(parse_tool(r, &mut names, tool, &path, None)?);
            continue;
        }
        only_fields(&path, tool, &["type", "name", "description", "tools"])?;
        let name = namespace_name(&format!("{path}.name"), str_field(tool, "name"))?;
        let mut namespace = vec![("name".to_string(), s(name))];
        namespace.extend(description(tool, &path)?.map(|d| ("description".to_string(), s(d))));
        // In chat form each tool has the object, and up to three sets have the name.
        let in_sets = 3 * name.len();
        let namespace = JsonVal::Obj(namespace);
        let JsonVal::Obj(fields) = tool else { unreachable!("it has a type") };
        // The last one, as in `JsonVal::get` and in the answer.
        let Some((_, JsonVal::Arr(inner))) = fields.iter_mut().rfind(|(k, _)| k == "tools") else {
            return Err(invalid(&format!("{path}.tools"), "Expected an array"));
        };
        copies += inner.len() * (in_sets + heap_bytes(&namespace));
        if copies > MAX_NAMESPACE_COPIES {
            let message = format!("The names and descriptions of the namespaces, once for each tool in them, take more than {} MiB", MAX_NAMESPACE_COPIES >> 20);
            return Err(invalid("tools", &message));
        }
        for (j, tool) in inner.iter_mut().enumerate() {
            chat_tools.push(parse_tool(r, &mut names, tool, &format!("{path}.tools[{j}]"), Some(&namespace))?);
        }
    }
    r.tools = tools;

    let choice = match &r.tool_choice {
        JsonVal::Str(c) if matches!(c.as_str(), "auto" | "none" | "required") => {
            if c == "required" {
                if r.compiled_schema.is_some() {
                    return Err(invalid(
                        "tool_choice",
                        "required tool_choice conflicts with constrained text.format (json_schema / json_object)",
                    ));
                }
                r.advisory.push("tool_choice".to_string());
            }
            s(c.clone())
        }
        choice @ JsonVal::Obj(_) => {
            let kind = str_field(choice, "type").unwrap_or("");
            if !matches!(kind, "function" | "custom") {
                return Err(unsupported("tool_choice", &format!("tool_choice type '{kind}' is not supported")));
            }
            if r.compiled_schema.is_some() {
                return Err(invalid(
                    "tool_choice",
                    "named tool_choice conflicts with constrained text.format (json_schema / json_object)",
                ));
            }
            let name = full_name("tool_choice", str_field(choice, "name").unwrap_or(""), field(choice, "namespace"))?;
            if !names.contains(&name) || r.custom_tools.contains(&name) != (kind == "custom") {
                return Err(invalid("tool_choice", &format!("Tool choice '{name}' does not match a declared {kind} tool")));
            }
            r.advisory.push("tool_choice".to_string());
            obj([("type", s("function")), ("function", obj([("name", s(name))]))])
        }
        _ => return Err(invalid("tool_choice", "Expected auto, none, required or a named tool")),
    };
    chat.push(("tools".to_string(), JsonVal::Arr(chat_tools)));
    chat.push(("tool_choice".to_string(), choice));
    Ok(())
}

// ---- Input items to chat messages ----

fn item_type(item: &JsonVal) -> &str {
    match str_field(item, "type") {
        Some(kind) => kind,
        None if item.get("role").is_some() => "message",
        None => "",
    }
}

fn is_call(kind: &str) -> bool {
    matches!(kind, "function_call" | "custom_tool_call")
}

fn is_output(kind: &str) -> bool {
    matches!(kind, "function_call_output" | "custom_tool_call_output")
}

/// Every output must answer an earlier call. The encoder puts parallel outputs in call order.
fn check_tool_outputs(items: &[&JsonVal], path: &dyn Fn(usize) -> String) -> Result<(), String> {
    let mut seen: HashSet<&str> = HashSet::new();
    for (i, item) in items.iter().enumerate() {
        let kind = item_type(item);
        if !is_call(kind) && !is_output(kind) {
            continue;
        }
        let Some(id) = str_field(item, "call_id").filter(|id| !id.is_empty()) else {
            return Err(invalid(&format!("{}.call_id", path(i)), "Expected a non-empty string"));
        };
        if is_call(kind) {
            seen.insert(id);
        } else if !seen.contains(id) {
            let message = format!("No tool call found for tool output with call_id '{id}'.");
            return Err(invalid(&path(i), &message));
        }
    }
    Ok(())
}

struct Conversation<'a> {
    messages: Vec<ChatMessage>,
    /// The files of the images as they come, and where each of them stands in the request.
    files: Vec<&'a str>,
    paths: Vec<String>,
    /// In the order of the prompt, once all messages are there.
    images: Vec<vision::PreparedImage>,
    vision_enabled: bool,
    preparing: &'a vision::Preparing<'a>,
    /// The last message is an assistant turn that following assistant items extend.
    open_turn: bool,
    ignored_detail: bool,
}

impl<'a> Conversation<'a> {
    fn push(&mut self, role: &str, blocks: Vec<ContentBlock>) {
        self.open_turn = role == "assistant";
        let message = ChatMessage { role: role.to_string(), blocks, ..Default::default() };
        self.preparing.holds(message.own_bytes());
        self.messages.push(message);
    }

    /// The assistant turn under construction: one model generation is one message.
    fn turn(&mut self) -> &mut ChatMessage {
        if !self.open_turn {
            self.push("assistant", Vec::new());
        }
        self.messages.last_mut().expect("an open turn has a message")
    }

    fn content(&mut self, content: Option<&'a JsonVal>, path: &str, images_allowed: bool) -> Result<Vec<ContentBlock>, String> {
        let parts = match content {
            Some(JsonVal::Str(text)) => {
                let text = ContentBlock::Text(text.clone());
                self.preparing.holds(text.bytes());
                return Ok(vec![text]);
            }
            Some(JsonVal::Arr(parts)) => parts,
            _ => return Err(invalid(path, "Expected a string or an array of content parts")),
        };
        let mut blocks = Vec::with_capacity(parts.len());
        self.preparing.holds(parts.len() * size_of::<ContentBlock>());
        for (i, part) in parts.iter().enumerate() {
            let path = format!("{path}[{i}]");
            match str_field(part, "type").unwrap_or("") {
                kind @ ("input_text" | "output_text" | "text" | "refusal") => {
                    let key = if kind == "refusal" { "refusal" } else { "text" };
                    let text = str_field(part, key).ok_or_else(|| invalid(&format!("{path}.{key}"), "Expected a string"))?;
                    blocks.push(ContentBlock::Text(text.to_string()));
                }
                "input_image" if images_allowed => {
                    let Some(url) = str_field(part, "image_url") else {
                        return Err(unsupported(&path, "Expected 'image_url' with a base64 PNG, JPEG or WebP data URL; file_id is not supported"));
                    };
                    self.ignored_detail |= field(part, "detail").is_some_and(|d| d.as_str() != Some("auto"));
                    // Same limits and errors as the chat API.
                    let image = crate::add_image(self.vision_enabled, &mut self.files, || vision::data_url_payload(url));
                    blocks.push(image.map_err(|e| invalid(&path, &e))?);
                    self.preparing.holds(size_of::<String>() + path.capacity());
                    self.paths.push(path);
                }
                "input_image" => return Err(unsupported(&path, "Images are only supported in user messages and tool outputs")),
                kind => return Err(unsupported(&path, &format!("Content type '{kind}' is not supported"))),
            }
            self.preparing.holds(blocks[i].bytes() - 2 * size_of::<ContentBlock>()); // its place counts already
        }
        Ok(blocks)
    }

    fn item(&mut self, item: &'a JsonVal, path: &str) -> Result<(), String> {
        match item_type(item) {
            "message" => {
                let role = str_field(item, "role").unwrap_or("");
                if !matches!(role, "user" | "assistant" | "system" | "developer") {
                    return Err(invalid(&format!("{path}.role"), "Expected user, assistant, system or developer"));
                }
                let blocks = self.content(item.get("content"), &format!("{path}.content"), role == "user")?;
                if role == "assistant" {
                    self.turn().blocks.extend(blocks);
                } else {
                    self.push(role, blocks);
                }
            }
            "reasoning" => {
                let text = reasoning_text(item, path)?;
                if !text.is_empty() {
                    if self.open_turn && (!self.turn().blocks.is_empty() || !self.turn().tool_calls.is_empty()) {
                        self.open_turn = false;
                    }
                    let reasoning = self.turn().reasoning.get_or_insert_with(String::new);
                    let before = reasoning.capacity();
                    if !reasoning.is_empty() {
                        reasoning.push_str("\n\n");
                    }
                    reasoning.push_str(&text);
                    let grown = reasoning.capacity() - before;
                    self.preparing.holds(grown);
                }
            }
            kind if is_call(kind) => {
                let Some(name) = str_field(item, "name").filter(|n| !n.is_empty()) else {
                    return Err(invalid(&format!("{path}.name"), "Expected a non-empty string"));
                };
                let name = full_name(path, name, field(item, "namespace"))?;
                let id = str_field(item, "call_id").unwrap_or("").to_string();
                let params = if kind == "custom_tool_call" {
                    let input = str_field(item, "input").ok_or_else(|| invalid(&format!("{path}.input"), "Expected a string"))?;
                    vec![ToolParam { name: "input".to_string(), is_string: true, value: input.to_string() }]
                } else {
                    let params = function_params(str_field(item, "arguments"));
                    crate::limits::check_values().map_err(|e| invalid(&format!("{path}.arguments"), &e))?;
                    let mut params = params.ok_or_else(|| invalid(&format!("{path}.arguments"), "Expected a string holding a JSON object"))?;
                    if !id.is_empty() {
                        if let Some(recalled) = crate::tool_recall::global().recall(&id, &name, &params) {
                            params = recalled;
                        }
                    }
                    params
                };
                let turn = self.turn();
                let call = ToolCall { name, params };
                let bytes = call.bytes() + 2 * size_of::<String>() + id.capacity();
                turn.tool_calls.push(call);
                turn.tool_call_ids.push(id);
                self.preparing.holds(bytes);
            }
            kind if is_output(kind) => {
                let blocks = self.content(item.get("output"), &format!("{path}.output"), true)?;
                self.push("tool", blocks);
                let id = str_field(item, "call_id").unwrap_or("").to_string();
                self.preparing.holds(id.capacity());
                self.messages.last_mut().expect("just pushed").tool_call_id = id;
            }
            kind => return Err(unsupported(path, &format!("Input item type '{kind}' is not supported"))),
        }
        Ok(())
    }
}

/// Parameters of a call in the history, rendered like the chat API renders them.
fn function_params(arguments: Option<&str>) -> Option<Vec<ToolParam>> {
    let arguments = arguments?;
    if arguments.trim().is_empty() {
        return Some(Vec::new());
    }
    let parsed = parse_json(arguments).ok().filter(|v| matches!(v, JsonVal::Obj(_)))?;
    Some(crate::tool_arguments_to_params(Some(&parsed)))
}

/// The full trace if the client kept it, otherwise the summary it sent.
fn reasoning_text(item: &JsonVal, path: &str) -> Result<String, String> {
    for key in ["content", "summary"] {
        let parts = item.get(key).and_then(JsonVal::as_arr).unwrap_or_default();
        let texts: Vec<&str> = parts.iter().filter_map(|p| str_field(p, "text")).collect();
        if !texts.is_empty() {
            return Ok(texts.join("\n\n"));
        }
    }
    if field(item, "encrypted_content").is_some() {
        let message = "Encrypted reasoning comes from another provider and cannot be read; remove the item";
        return Err(unsupported(&format!("{path}.encrypted_content"), message));
    }
    Ok(String::new())
}

/// Render the conversation. `known` is the number of leading items that come from the store.
fn build_conversation<'a>(
    items: Vec<&'a JsonVal>,
    known: usize,
    r: &Request,
    vision_enabled: bool,
    preparing: &'a vision::Preparing<'a>,
) -> Result<Conversation<'a>, String> {
    let path = |i: usize| {
        if i < known { "previous_response_id".to_string() } else { format!("input[{}]", i - known) }
    };
    if items.is_empty() {
        return Err(error(
            "400 Bad Request",
            "invalid_request_error",
            Some("input"),
            Some("missing_required_parameter"),
            "Missing required parameter: 'input'.",
        ));
    }
    check_tool_outputs(&items, &path)?;
    let mut c = Conversation {
        messages: Vec::new(),
        files: Vec::new(),
        paths: Vec::new(),
        images: Vec::new(),
        vision_enabled,
        preparing,
        open_turn: false,
        ignored_detail: false,
    };
    if let Some(text) = &r.instructions {
        let text = ContentBlock::Text(text.clone());
        preparing.holds(text.bytes());
        c.push("system", vec![text]);
    }
    for (i, item) in items.into_iter().enumerate() {
        if i < known { crate::limits::uncounted(|| c.item(item, &path(i))) } else { c.item(item, &path(i)) }?;
    }
    // Merge first: the images must follow the prompt order of the sorted tool outputs.
    c.messages = normalize_messages(std::mem::take(&mut c.messages));
    if let Some(tools) = crate::parse_tools(&r.chat).map_err(|e| invalid("tools", &e))? {
        if c.messages.first().is_none_or(|m| m.role != "system") {
            c.messages.insert(0, ChatMessage { role: "system".to_string(), ..Default::default() });
        }
        c.messages[0].blocks.push(tools);
        c.messages[0].has_tools = true;
    }
    if let Some(schema) = &r.compiled_schema {
        for m in &mut c.messages {
            m.blocks
                .retain(|b| !matches!(b, ContentBlock::ResponseFormat(_)));
        }
        if c.messages.first().is_none_or(|m| m.role != "system") {
            c.messages.insert(0, ChatMessage { role: "system".to_string(), ..Default::default() });
        }
        c.messages[0]
            .blocks
            .push(ContentBlock::ResponseFormat(schema.prompt_repr().to_string()));
    }
    let order = image_order(&c.messages);
    let files: Vec<_> = order.iter().map(|&i| c.files[i]).collect();
    // Same decoder and errors as the chat API.
    c.images = vision::prepare_images(&files, crate::vision_cache::global(), preparing).map_err(|(i, e)| {
        let path = &c.paths[order[i]];
        if vision::is_overload(&e) { error("503 Service Unavailable", "server_error", Some(path), None, &e) } else { invalid(path, &e) }
    })?;
    Ok(c)
}

// ---- The response object ----

/// Everything in the response object that does not change while it is generated.
struct Envelope {
    id: String,
    created_at: u64,
    store: bool,
    /// Rendered JSON members shared by every snapshot of this response.
    fixed: String,
    reasoning_effort: i32,
    ignored: Vec<String>,
    advisory: Vec<String>,
    budget: Option<Budget>,
}

impl Envelope {
    fn new(r: &Request, params: &ffi::Ds41ReqParams, budget: Option<Budget>) -> Result<Self, String> {
        let opt = |v: &Option<String>| v.as_deref().map_or("null".to_string(), js);
        let mut fixed = format!(
            "\"background\":false,\"instructions\":{},\"max_output_tokens\":{},\"max_tool_calls\":null,\"metadata\":{},\
             \"model\":{},\"parallel_tool_calls\":{},\"previous_response_id\":{},\
             \"reasoning\":{{\"effort\":{},\"summary\":null}},\"service_tier\":\"default\",\"temperature\":{},\
             \"text\":{{\"format\":{}}},\"tool_choice\":{},\"tools\":{},\"top_logprobs\":0,\
             \"top_p\":{},\"truncation\":\"disabled\",\"user\":null",
            opt(&r.instructions),
            params.max_tokens,
            r.metadata.to_json_string(),
            js(&r.resolved_model),
            r.parallel_tool_calls,
            opt(&r.previous),
            opt(&r.effort),
            params.temperature,
            r.text_format.to_json_string(),
            r.tool_choice.to_json_string(),
            r.tools.to_json_string(),
            params.top_p,
        );
        fixed.shrink_to_fit(); // the last small pieces double the buffer
        Ok(Self {
            id: format!("resp_{}", random_hex()?),
            created_at: unix_now(),
            store: r.store,
            fixed,
            reasoning_effort: params.reasoning_effort,
            ignored: r.ignored.clone(),
            advisory: r.advisory.clone(),
            budget,
        })
    }

    /// What stays in memory until the answer is complete, with the names of the custom tools and those in namespaces.
    fn kept_bytes(&self, custom_tools: &HashSet<String>, namespaced_tools: &HashSet<String>) -> usize {
        self.fixed.capacity() + name_bytes(self.ignored.iter().chain(&self.advisory).chain(custom_tools).chain(namespaced_tools))
    }

    fn render(&self, status: Status, output: &[JsonVal], usage: Option<&Usage>) -> String {
        let list = |v: &[String]| v.iter().map(|x| js(x)).collect::<Vec<_>>().join(",");
        let (error, incomplete) = match &status {
            Status::Failed(code, message) => (format!("{{\"code\":{},\"message\":{}}}", js(code), js(message)), "null"),
            Status::Incomplete => ("null".to_string(), "{\"reason\":\"max_output_tokens\"}"),
            _ => ("null".to_string(), "null"),
        };
        let completed_at = match status {
            Status::Completed => unix_now().to_string(),
            _ => "null".to_string(),
        };
        let items: Vec<String> = output.iter().map(JsonVal::to_json_string).collect();
        format!(
            "{{\"id\":\"{}\",\"object\":\"response\",\"created_at\":{},\"completed_at\":{completed_at},\"status\":\"{}\",\
             \"error\":{error},\"incomplete_details\":{incomplete},{},\"store\":{},\"output\":[{}],\"usage\":{},\
             \"ds41\":{{\"reasoning_effort\":{},\"ignored_parameters\":[{}],\"advisory_parameters\":[{}]{}}}}}",
            self.id,
            self.created_at,
            status.name(),
            self.fixed,
            self.store,
            items.join(","),
            usage.map_or("null".to_string(), Usage::json),
            self.reasoning_effort,
            list(&self.ignored),
            list(&self.advisory),
            usage.map_or_else(|| Budget::json(&self.budget, 0, false), |u| Budget::json(&self.budget, u.reasoning, u.thinking_closed)),
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Status {
    InProgress,
    Completed,
    Incomplete,
    Failed(&'static str, String),
}

impl Status {
    fn name(&self) -> &'static str {
        match self {
            Status::InProgress => "in_progress",
            Status::Completed => "completed",
            Status::Incomplete => "incomplete",
            Status::Failed(_, _) => "failed",
        }
    }
}

#[derive(Default)]
struct Usage {
    input: usize,
    cached: usize,
    output: usize,
    reasoning: usize,
    thinking_closed: bool,
}

impl Usage {
    fn json(&self) -> String {
        format!(
            "{{\"input_tokens\":{},\"input_tokens_details\":{{\"cached_tokens\":{},\"cache_write_tokens\":0}},\"output_tokens\":{},\
             \"output_tokens_details\":{{\"reasoning_tokens\":{}}},\"total_tokens\":{}}}",
            self.input,
            self.cached.min(self.input),
            self.output,
            self.reasoning,
            self.input + self.output
        )
    }
}

// ---- Output items and their events ----

enum Open {
    Reasoning(String),
    Message(String),
    Call(OpenCall),
}

struct OpenCall {
    call_id: String,
    /// Its field in the item, if the tool was declared in one.
    namespace: Option<String>,
    name: String,
    custom: bool,
    /// Argument JSON so far.
    args: String,
    /// Custom tools: decoded input already streamed, and the next unread byte of `args`.
    sent: String,
    cursor: usize,
}

impl OpenCall {
    const INPUT_PREFIX: &'static str = "{\"input\":\"";

    /// Decode the new part of a custom tool's `{"input":"..."}` argument.
    fn new_input(&mut self) -> String {
        let mut piece = String::new();
        if !self.args.starts_with(Self::INPUT_PREFIX) {
            return piece;
        }
        self.cursor = self.cursor.max(Self::INPUT_PREFIX.len());
        while let Some(c) = self.args[self.cursor..].chars().next() {
            if c == '"' {
                break;
            }
            if c != '\\' {
                piece.push(c);
                self.cursor += c.len_utf8();
                continue;
            }
            // Wait for the rest of an escape that is still arriving.
            let rest = &self.args[self.cursor..];
            let len = if rest[1..].starts_with('u') { 6 } else { 2 };
            let Some(Ok(JsonVal::Str(text))) = rest.get(..len).map(|e| parse_json(&format!("\"{e}\""))) else {
                break;
            };
            piece.push_str(&text);
            self.cursor += len;
        }
        self.sent.push_str(&piece);
        piece
    }
}

/// Builds output items from parser events and, for a stream, the matching SSE frames.
struct Output {
    streaming: bool,
    frames: String,
    sequence: u64,
    id_seed: String,
    next_id: u32,
    custom_tools: HashSet<String>,
    namespaced_tools: HashSet<String>,
    /// Stop after the first complete call (`parallel_tool_calls: false`).
    single_call: bool,
    items: Vec<JsonVal>,
    open: Option<(String, Open)>,
    last_completed_call_id: Option<String>,
    stopped: bool,
    malformed: bool,
}

impl Output {
    fn new(r: &Request) -> Result<Self, String> {
        Ok(Self {
            streaming: r.stream,
            frames: String::new(),
            sequence: 0,
            id_seed: random_hex()?,
            next_id: 0,
            custom_tools: r.custom_tools.clone(),
            namespaced_tools: r.namespaced_tools.clone(),
            single_call: !r.parallel_tool_calls,
            items: Vec::new(),
            open: None,
            last_completed_call_id: None,
            stopped: false,
            malformed: false,
        })
    }

    fn take_completed_call_id(&mut self) -> Option<String> {
        self.last_completed_call_id.take()
    }

    /// Item and call IDs are unrelated to the response ID, which grants access to the history.
    fn new_id(&mut self, prefix: &str) -> String {
        self.next_id += 1;
        format!("{prefix}_{}{:04x}", self.id_seed, self.next_id)
    }

    /// One SSE event; `members` are its JSON members after `type` and `sequence_number`.
    fn event(&mut self, name: &str, members: std::fmt::Arguments<'_>) {
        if self.streaming {
            let sequence = self.sequence;
            let _ = write!(
                self.frames,
                "event: {name}\ndata: {{\"type\":\"{name}\",\"sequence_number\":{sequence},{members}}}\n\n"
            );
            self.sequence += 1;
        }
    }

    fn item_event(&mut self, name: &str, item: &JsonVal) {
        let index = self.items.len();
        self.event(name, format_args!("\"output_index\":{index},\"item\":{}", item.to_json_string()));
    }

    /// An event about one part of the open item.
    fn part_event(&mut self, name: &str, id: &str, members: std::fmt::Arguments<'_>) {
        let index = self.items.len();
        self.event(name, format_args!("\"item_id\":\"{id}\",\"output_index\":{index},{members}"));
    }

    fn start(&mut self, item: Open) -> String {
        let (prefix, id_fields): (&str, Vec<(&str, JsonVal)>) = match &item {
            Open::Reasoning(_) => ("rs", vec![("type", s("reasoning")), ("summary", JsonVal::Arr(vec![])), ("content", JsonVal::Arr(vec![]))]),
            Open::Message(_) => ("msg", vec![("type", s("message")), ("role", s("assistant")), ("content", JsonVal::Arr(vec![]))]),
            Open::Call(c) if c.custom => ("ctc", vec![("type", s("custom_tool_call")), ("call_id", s(&*c.call_id)), ("name", s(&*c.name)), ("input", s(""))]),
            Open::Call(c) => ("fc", vec![("type", s("function_call")), ("call_id", s(&*c.call_id)), ("name", s(&*c.name)), ("arguments", s(""))]),
        };
        let id = self.new_id(prefix);
        let mut fields = vec![("id".to_string(), s(&*id)), ("status".to_string(), s("in_progress"))];
        fields.extend(id_fields.into_iter().map(|(k, v)| (k.to_string(), v)));
        if let Open::Call(OpenCall { namespace: Some(namespace), .. }) = &item {
            fields.push(("namespace".to_string(), s(&**namespace)));
        }
        self.item_event("response.output_item.added", &JsonVal::Obj(fields));
        let part = match &item {
            Open::Reasoning(_) => Some("{\"type\":\"reasoning_text\",\"text\":\"\"}"),
            Open::Message(_) => Some("{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[],\"logprobs\":[]}"),
            Open::Call(_) => None,
        };
        if let Some(part) = part {
            self.part_event("response.content_part.added", &id, format_args!("\"content_index\":0,\"part\":{part}"));
        }
        self.open = Some((id.clone(), item));
        id
    }

    fn finish_item(&mut self, item: JsonVal) {
        self.item_event("response.output_item.done", &item);
        self.items.push(item);
    }

    /// Finish an open reasoning or message item. An open call is dropped: it never completed. It gets no `done` either, as a
    /// client may keep and resend what is done, and cut arguments are refused on every later turn.
    fn close_text(&mut self, status: &str) {
        let Some((id, open)) = self.open.take() else { return };
        match open {
            Open::Reasoning(text) => {
                self.part_event("response.reasoning_text.done", &id, format_args!("\"content_index\":0,\"text\":{}", js(&text)));
                let part = obj([("type", s("reasoning_text")), ("text", s(text))]);
                self.part_event("response.content_part.done", &id, format_args!("\"content_index\":0,\"part\":{}", part.to_json_string()));
                self.finish_item(obj([
                    ("id", s(id)),
                    ("type", s("reasoning")),
                    ("status", s(status)),
                    ("summary", JsonVal::Arr(Vec::new())),
                    ("content", JsonVal::Arr(vec![part])),
                ]));
            }
            Open::Message(text) => {
                self.part_event("response.output_text.done", &id, format_args!("\"content_index\":0,\"text\":{},\"logprobs\":[]", js(&text)));
                let part = obj([
                    ("type", s("output_text")),
                    ("text", s(text)),
                    ("annotations", JsonVal::Arr(Vec::new())),
                    ("logprobs", JsonVal::Arr(Vec::new())),
                ]);
                self.part_event("response.content_part.done", &id, format_args!("\"content_index\":0,\"part\":{}", part.to_json_string()));
                self.finish_item(obj([
                    ("id", s(id)),
                    ("type", s("message")),
                    ("status", s(status)),
                    ("role", s("assistant")),
                    ("content", JsonVal::Arr(vec![part])),
                ]));
            }
            Open::Call(_) => {}
        }
    }

    fn apply(&mut self, event: StreamEvent) {
        self.last_completed_call_id = None;
        if self.stopped || self.malformed {
            return;
        }
        match event {
            StreamEvent::ReasoningDelta(delta) => {
                if delta.is_empty() {
                    return;
                }
                if !matches!(self.open, Some((_, Open::Reasoning(_)))) {
                    self.close_text("completed");
                    self.start(Open::Reasoning(String::new()));
                }
                let Some((id, Open::Reasoning(text))) = &mut self.open else { return };
                text.push_str(&delta);
                let id = id.clone();
                self.part_event("response.reasoning_text.delta", &id, format_args!("\"content_index\":0,\"delta\":{}", js(&delta)));
            }
            StreamEvent::TextDelta(delta) => {
                if delta.is_empty() {
                    return;
                }
                if !matches!(self.open, Some((_, Open::Message(_)))) {
                    self.close_text("completed");
                    self.start(Open::Message(String::new()));
                }
                let Some((id, Open::Message(text))) = &mut self.open else { return };
                text.push_str(&delta);
                let id = id.clone();
                self.part_event("response.output_text.delta", &id, format_args!("\"content_index\":0,\"delta\":{},\"logprobs\":[]", js(&delta)));
            }
            StreamEvent::ToolStart { name, .. } => {
                self.close_text("completed");
                let custom = self.custom_tools.contains(&name);
                let call_id = self.new_id("call");
                let parts = name.split_once("::").filter(|_| self.namespaced_tools.contains(&name));
                let (namespace, name) = match parts {
                    Some((namespace, bare)) => (Some(namespace.to_string()), bare.to_string()),
                    None => (None, name),
                };
                let call = OpenCall { call_id, namespace, name, custom, args: String::new(), sent: String::new(), cursor: 0 };
                self.start(Open::Call(call));
            }
            StreamEvent::ToolArgsDelta { json_delta, .. } => {
                let Some((id, Open::Call(call))) = &mut self.open else { return };
                call.args.push_str(&json_delta);
                let (name, delta) = if call.custom {
                    ("response.custom_tool_call_input.delta", call.new_input())
                } else {
                    ("response.function_call_arguments.delta", json_delta)
                };
                let id = id.clone();
                if !delta.is_empty() {
                    self.part_event(name, &id, format_args!("\"delta\":{}", js(&delta)));
                }
            }
            StreamEvent::ToolEnd { .. } => self.end_call(),
        }
    }

    /// Commit a call. Truncated or malformed arguments leave the JSON object unclosed: such a call
    /// gets no `done` event and never reaches the output or the history.
    fn end_call(&mut self) {
        let Some((id, Open::Call(call))) = self.open.take() else {
            self.malformed = true;
            return;
        };
        let Ok(args @ JsonVal::Obj(_)) = parse_json(&call.args) else {
            self.malformed = true;
            return;
        };
        let common = |kind: &str, key: &'static str, value: String| {
            let mut item = obj([
                ("id", s(&*id)),
                ("type", s(kind)),
                ("status", s("completed")),
                ("call_id", s(&*call.call_id)),
                ("name", s(&*call.name)),
                (key, s(value)),
            ]);
            if let (JsonVal::Obj(fields), Some(namespace)) = (&mut item, &call.namespace) {
                fields.push(("namespace".to_string(), s(&**namespace)));
            }
            item
        };
        let item = if call.custom {
            // The model may use another argument shape; pass it on as JSON text.
            let input = str_field(&args, "input").map_or_else(|| call.args.clone(), str::to_string);
            if let Some(rest) = input.strip_prefix(call.sent.as_str()).filter(|rest| !rest.is_empty()) {
                self.part_event("response.custom_tool_call_input.delta", &id, format_args!("\"delta\":{}", js(rest)));
            }
            self.part_event("response.custom_tool_call_input.done", &id, format_args!("\"input\":{}", js(&input)));
            common("custom_tool_call", "input", input)
        } else {
            self.part_event(
                "response.function_call_arguments.done",
                &id,
                format_args!("\"name\":{},\"arguments\":{}", js(&call.name), js(&call.args)),
            );
            self.last_completed_call_id = Some(call.call_id.clone());
            common("function_call", "arguments", call.args.clone())
        };
        self.finish_item(item);
        self.stopped = self.single_call;
    }
}

// ---- Handlers ----

struct Prepared {
    request: Request,
    params: ffi::Ds41ReqParams,
    history: History,
    prompt: Vec<i32>,
    images: Vec<vision::PreparedImage>,
    /// For `request.input`, which waits for the store, and for `history`.
    kept: vision::VisionHostReservation,
    /// For the tools and instructions of `request`, until the envelope has them.
    kept_fields: vision::VisionHostReservation,
}

fn prepare(
    root: JsonVal,
    store: &ResponseStore,
    tokenizer: &BpeTokenizer1214,
    vision_enabled: bool,
    token_filters: bool,
    max_model_len: usize,
    disconnected: &dyn Fn() -> bool,
) -> Result<Prepared, String> {
    // The whole request stays in memory while images wait for a decoder, and all but the input twice. (The message with the
    // instructions counts when it is made.)
    let twice = root.other_fields(&["input", "instructions"]).map(heap_bytes).sum::<usize>();
    let preparing = vision::Preparing::new(disconnected, heap_bytes(&root) + twice);
    let mut request = parse_request(root, store.enabled())?;
    let req_id = crate::NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed);
    let mut params = crate::parse_chat_req_params(&request.chat, req_id)?;
    crate::check_token_filters(token_filters, &params, &mut Default::default())?; // the endpoint has no min_p
    request.input.shrink_to_fit(); // the parser leaves room for more items
    let new = if request.store { waiting_bytes(&request.input) } else { 0 };
    // An earlier conversation needs a byte: it may leave the store meanwhile and counts in full then (`History::release`),
    // so none is taken while the waiting requests already hold more than the limit.
    let kept = vision::reserve_kept(new.max(usize::from(request.previous.is_some())))
        .map_err(|e| error("503 Service Unavailable", "server_error", Some("input"), None, &e))?;
    // The tools are there twice, as they came and in chat form. A new image may wait for its decoder below.
    let kept_fields = vision::reserve_kept(above_free_part(request.own_bytes()) + above_free_part(heap_bytes(&request.chat)))
        .map_err(|e| error("503 Service Unavailable", "server_error", None, None, &e))?;
    let history = match &request.previous {
        None => History::default(),
        Some(id) => store.history(id).ok_or_else(|| {
            error(
                "400 Bad Request",
                "invalid_request_error",
                Some("previous_response_id"),
                Some("previous_response_not_found"),
                &format!("Previous response with id '{id}' not found."),
            )
        })?,
    };
    let mut items = history.items();
    let known = items.len();
    items.extend(request.input.iter());
    preparing.holds(items.capacity() * size_of::<&JsonVal>());
    let Conversation { messages, mut images, ignored_detail, .. } = build_conversation(items, known, &request, vision_enabled, &preparing)?;
    drop(preparing);
    if ignored_detail {
        request.ignored.push("input_image.detail".to_string());
    }
    let encoded = encode_request(
        &messages,
        params.thinking_mode != 0,
        params.reasoning_effort as u32,
        crate::tool_none_hint(&request.chat),
    )
    .map_err(|e| invalid("input", &e))?;
    params.thinking_mode = u8::from(encoded.opens_thinking());
    let prompt = if images.is_empty() {
        tokenizer.encode_prompt(&encoded)
    } else {
        let spans: Vec<u32> = images.iter().map(|i| i.span_tokens).collect();
        let (ids, starts) = tokenizer.encode_prompt_vl(&encoded, &spans).map_err(|e| invalid("input", &e))?;
        for (image, start) in images.iter_mut().zip(starts) {
            image.span_start = start;
        }
        ids
    };
    let remaining = max_model_len.saturating_sub(prompt.len());
    if remaining == 0 {
        let message = format!("The conversation has {} tokens; the context window is {max_model_len}.", prompt.len());
        return Err(error("400 Bad Request", "invalid_request_error", Some("input"), Some("context_length_exceeded"), &message));
    }
    params.max_tokens = params.max_tokens.min(remaining.min(i32::MAX as usize) as i32);
    Ok(Prepared { request, params, history, prompt, images, kept, kept_fields })
}

fn submit_error(rc: i32) -> String {
    if let Some(text) = crate::vision::never_fit_text(rc) {
        return error("400 Bad Request", "invalid_request_error", None, None, &text);
    }
    match rc {
        ffi::DS41_ERR_INVALID_ARG => {
            error("400 Bad Request", "invalid_request_error", None, None, "The engine rejected the request parameters")
        }
        ffi::DS41_ERR_ADMISSION | ffi::DS41_ERR_OOM_FLOOR => {
            error_retry_after(
                "503 Service Unavailable",
                "server_error",
                None,
                Some("server_is_overloaded"),
                crate::refused_text(rc, "Engine busy or admission rejected"),
                crate::retry_after_secs(rc),
            )
        }
        _ => error("500 Internal Server Error", "server_error", None, None, &format!("Engine submit failed (rc={rc})")),
    }
}

/// Run the generation, handing finished frames (or `None` for a keepalive) to `send`.
fn generate(
    stream: &mut crate::StepRecv<'_>,
    tokenizer: &BpeTokenizer1214,
    params: &ffi::Ds41ReqParams,
    has_tools: bool,
    budget: &Option<Budget>,
    out: &mut Output,
    usage: &mut Usage,
    disconnected: &dyn Fn() -> bool,
    send: &mut dyn FnMut(Option<&str>) -> std::io::Result<()>,
) -> Result<Status, GenerationError> {
    let thinking = params.thinking_mode != 0;
    let max_steps = crate::compute_max_steps(usage.input, params.max_tokens);
    let mut wait = crate::GenerationWait::new(crate::generation_timeout(out.streaming), disconnected);
    let keepalive: Option<Duration> = if out.streaming { crate::sse_keepalive_interval() } else { None };
    let mut filter = PostThinkStopFilter::new(thinking, Vec::new());
    let mut parser = StreamingDsmlSseState::new(thinking, has_tools);
    let (mut pending, mut ids) = (Vec::new(), Vec::new());
    let (mut raw, mut text) = (MarkedText::default(), MarkedText::default());
    let mut events = Vec::new();
    let mut steps = 0usize;
    let mut idle_until = keepalive.map(|d| Instant::now() + d);
    loop {
        if steps >= max_steps {
            stream.cancel_for_timeout();
            return Err(GenerationError::TimedOut);
        }
        let Some(tokens) = stream.recv_next_until(&mut wait, idle_until)? else {
            send(None).map_err(|_| GenerationError::Disconnected)?;
            idle_until = keepalive.map(|d| Instant::now() + d);
            continue;
        };
        if tokens.is_empty() {
            continue;
        }
        steps += 1;
        let mut finish = None;
        let mut status = None;
        // One token at a time, to count the tokens up to and including `</think>` and keep
        // malformed-tool-call / stop detection independent of speculative batching boundaries.
        for token in tokens.iter() {
            let (was_thinking, before) = (parser.in_thinking(), usage.output);
            let mut forced = was_thinking && Budget::ended(budget, usage.reasoning + 1, true); // if this one ends it
            let (done, _) = crate::decode_step_with_stop_filter(
                std::slice::from_ref(token),
                tokenizer,
                &mut pending,
                &mut filter,
                None,
                &mut ids,
                &mut usage.output,
                &mut raw,
                &mut text,
                &mut forced,
            );
            parser.push(&text, false, &crate::format_non_string_param_json, &mut events);
            if was_thinking {
                usage.reasoning += usage.output - before;
                usage.thinking_closed = !parser.in_thinking();
            }
            for event in events.drain(..) {
                let completed_tc = match &event {
                    StreamEvent::ToolEnd { index } => parser.take_completed_call(*index),
                    _ => None,
                };
                out.apply(event);
                if let (Some(call_id), Some(tc)) = (out.take_completed_call_id(), completed_tc) {
                    crate::tool_recall::global().record(&call_id, &tc);
                }
            }
            if out.stopped {
                finish = done;
                status = Some(Status::Completed);
                break;
            }
            if out.malformed || parser.had_truncated_tool_call() {
                finish = done;
                status = Some(Status::Failed("server_error", "The model produced a malformed tool call".to_string()));
                break;
            }
            if let Some(code) = done {
                finish = Some(code);
                parser.push(&MarkedText::default(), true, &crate::format_non_string_param_json, &mut events);
                for event in events.drain(..) {
                    let completed_tc = match &event {
                        StreamEvent::ToolEnd { index } => parser.take_completed_call(*index),
                        _ => None,
                    };
                    out.apply(event);
                    if let (Some(call_id), Some(tc)) = (out.take_completed_call_id(), completed_tc) {
                        crate::tool_recall::global().record(&call_id, &tc);
                    }
                }
                let malformed = out.malformed || parser.had_truncated_tool_call();
                status = Some(if out.stopped {
                    Status::Completed
                } else if code != 1 {
                    Status::Incomplete
                } else if malformed {
                    Status::Failed("server_error", "The model produced a malformed tool call".to_string())
                } else {
                    Status::Completed
                });
                break;
            }
        }
        if let Some(status) = status {
            if finish.is_none() {
                if matches!(status, Status::Failed(_, _)) {
                    stream.cancel_for_timeout();
                } else {
                    stream.cancel_for_stop();
                }
            }
            out.close_text(if status == Status::Completed { "completed" } else { "incomplete" });
            return Ok(status);
        }
        if !out.frames.is_empty() {
            send(Some(&out.frames)).map_err(|_| GenerationError::Disconnected)?;
            stream.mark_first_event_emitted();
            out.frames.clear();
            idle_until = keepalive.map(|d| Instant::now() + d);
        }
    }
}

fn create<B: EngineBackend>(
    backend: &B,
    tokenizer: &BpeTokenizer1214,
    store: &ResponseStore,
    root: JsonVal,
    writer: &mut impl Write,
    disconnected: &dyn Fn() -> bool,
) -> Result<(), String> {
    let budget = Budget::from_request(&root, tokenizer)
        .map_err(|e| invalid(crate::think_budget::FIELD, &e))?;
    let p = prepare(root, store, tokenizer, backend.vision_enabled(), backend.token_filters(), backend.max_model_len(), disconnected)?;
    let Prepared { mut request, params, mut history, prompt, images, kept, kept_fields } = p;
    let resolved_model = backend
        .model_catalog()
        .resolve(request.requested_model.as_deref())
        .map_err(|msg| error("404 Not Found", "invalid_request_error", Some("model"), Some("model_not_found"), &msg))?;
    request.resolved_model = resolved_model.model_id;
    let submit_opts = ffi::Ds41SubmitOpts {
        flags: resolved_model.glp_flag,
        ..Default::default()
    };
    let schema = match request.compiled_schema.take() {
        Some(schema) => {
            if !backend.grammar_enabled() {
                return Err(unsupported(
                    "text.format",
                    json_schema::NO_GRAMMAR_MASKS,
                ));
            }
            let defer_until = if params.thinking_mode != 0 {
                tokenizer
                    .special_token_id(THINK_END)
                    .filter(|&id| id >= 0)
                    .map(|id| id as u32)
            } else {
                None
            };
            Some(Arc::new(schema.into_mask(tokenizer.grammar_vocab(), defer_until)))
        }
        None => None,
    };
    let grammar = Constraint::new(schema, &budget, &params, backend.budget_enabled())
        .map_err(|e| unsupported(crate::think_budget::FIELD, e))?;
    let mut envelope = Envelope::new(&request, &params, budget)?;
    let mut out = Output::new(&request)?;
    let mut usage = Usage { input: prompt.len(), ..Usage::default() };
    let has_tools = crate::request_has_tools_enabled(&request.chat);
    // The request may wait for minutes. The envelope has the tools and instructions as the answer shows them, so their
    // other copies go now; only the store needs the input and the history.
    let mut items = std::mem::take(&mut request.input);
    drop(request);
    if !envelope.store {
        items = Vec::new();
        history = History::default();
    }
    // Half as much more: small strings take more than their size.
    let input = items.capacity() * size_of::<JsonVal>() + items.iter().map(heap_bytes).sum::<usize>();
    crate::waitlist::also_holds(input + input / 2 + envelope.kept_bytes(&out.custom_tools, &out.namespaced_tools));
    // Held until the end: the last event has the envelope, too.
    let _kept_envelope = kept_fields.resize_kept(above_free_part(envelope.kept_bytes(&out.custom_tools, &out.namespaced_tools)))
        .map_err(|e| error("503 Service Unavailable", "server_error", None, None, &e))?;
    let mut stream = match backend.submit_request_full_cancellable(
        &params,
        prompt,
        images,
        submit_opts,
        grammar,
        crate::generation_timeout(out.streaming),
        disconnected,
    ) {
        Ok(s) => s,
        Err(GenerationError::Disconnected) => return Ok(()),
        Err(GenerationError::EngineError(rc)) => {
            eprintln!("ds41-serve submit failed: rc={rc} req={} prompt_len={} (responses)", params.request_id, usage.input);
            return Err(submit_error(rc));
        }
        Err(other) => {
            return Err(error(
                "504 Gateway Timeout",
                "server_error",
                None,
                Some(other.code()),
                &other.message(),
            ));
        }
    };
    usage.cached = crate::cached_prompt_tokens(stream.prefix(), usage.input);

    if out.streaming {
        stream.set_streaming();
        out.frames.push_str(SSE_HEADER);
        for name in ["response.created", "response.in_progress"] {
            // One at a time: each has the tools and instructions again, and the client may read slowly.
            out.event(name, format_args!("\"response\":{}", envelope.render(Status::InProgress, &[], None)));
            // Counted, not refused: the answer runs already, so clients that stop reading here can pass the limit for a while.
            let _room = vision::count_kept(above_free_part(out.frames.len()));
            if crate::write_sse_frame(writer, &out.frames).is_err() {
                return Ok(()); // dropping the stream cancels the request
            }
            out.frames = String::new();
        }
    }
    let mut send = |frames: Option<&str>| crate::write_sse_frame(writer, frames.unwrap_or(crate::OPENAI_SSE_KEEPALIVE));
    let result = generate(&mut stream, tokenizer, &params, has_tools, &envelope.budget, &mut out, &mut usage, disconnected, &mut send);
    // Stop the engine before storing: an early stop leaves the request running.
    drop(stream);
    let status = match result {
        Ok(status) => status,
        Err(GenerationError::Disconnected) => return Ok(()),
        Err(e) if !out.streaming => {
            return Err(error("500 Internal Server Error", "server_error", None, Some(e.code()), &e.message()));
        }
        Err(e) => {
            out.close_text("incomplete"); // what was sent so far gets its end, and a place in `output`
            let code = if matches!(e, GenerationError::GrammarFault) { e.code() } else { "server_error" };
            Status::Failed(code, e.message())
        }
    };

    let full = if envelope.store && matches!(status, Status::Completed | Status::Incomplete) {
        items.extend(out.items.iter().cloned());
        Some(history.append(items))
    } else {
        drop(items);
        None
    };
    envelope.store = full.is_some();
    let mut body = envelope.render(status.clone(), &out.items, Some(&usage));
    if let Some(full) = full {
        if store.fits(&full, body.len()) {
            store.insert(&envelope.id, Arc::from(body.as_str()), full);
        } else {
            envelope.store = false;
            envelope.ignored.push("store".to_string());
            body = envelope.render(status.clone(), &out.items, Some(&usage));
        }
    }
    drop((kept, history)); // the store has the input now, or nobody: a client that reads slowly holds no room
    let reply = if out.streaming {
        out.event(&format!("response.{}", status.name()), format_args!("\"response\":{body}"));
        out.frames
    } else {
        http_json_error("200 OK", &body)
    };
    drop((body, envelope)); // the client may read slowly
    let _ = crate::write_sse_frame(writer, &reply);
    Ok(())
}

/// Serve a Responses API request. Gives the request back if it is for another route.
pub fn serve<B: EngineBackend>(
    backend: &B,
    tokenizer: &BpeTokenizer1214,
    store: &ResponseStore,
    allow_remote_bind: bool,
    req: String,
    writer: &mut impl Write,
    disconnected: &dyn Fn() -> bool,
) -> Option<String> {
    let target = req.split_whitespace().nth(1).unwrap_or("");
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let rest = path.strip_prefix(ROUTE).filter(|rest| rest.is_empty() || rest.starts_with('/'));
    let Some(rest) = rest.map(str::to_string) else { return Some(req) };
    let has_query = !query.is_empty();
    let method = match crate::request_target(&req, allow_remote_bind) {
        Ok((method, _)) => method.to_string(),
        Err(response) => {
            let _ = crate::write_sse_frame(writer, &response);
            return None;
        }
    };
    let segments: Vec<&str> = rest.split('/').skip(1).collect();
    let reply = match (method.as_str(), segments.as_slice()) {
        ("POST", []) => {
            match crate::parse_body(req) {
                Ok(root) => create(backend, tokenizer, store, root, writer, disconnected).err(),
                Err(e) => Some(error("400 Bad Request", "invalid_request_error", None, Some("invalid_json"), &format!("Invalid JSON: {e}"))),
            }
        }
        ("GET", [_]) if has_query => {
            Some(unsupported("query", "Query parameters (stream, include, starting_after) are not supported; the stored object is returned"))
        }
        ("GET", [id]) => store.get(id).map_or_else(|| Some(not_found(id)), |body| {
            // The head alone, then the body from the store: no copy for a client that reads slowly.
            let head = http_json_error("200 OK", "").replace("Content-Length: 0", &format!("Content-Length: {}", body.len()));
            let _ = crate::write_sse_frame(writer, &head).and_then(|()| crate::write_sse_frame(writer, &body));
            None
        }),
        ("DELETE", [id]) => Some(if store.delete(id) {
            http_json_error("200 OK", &format!("{{\"id\":{},\"object\":\"response\",\"deleted\":true}}", js(id)))
        } else {
            not_found(id)
        }),
        ("POST", [id, "cancel"]) => Some(if store.get(id).is_some() {
            let message = "Only background responses can be cancelled, and background mode is not supported; close the connection to cancel";
            error("400 Bad Request", "invalid_request_error", None, None, message)
        } else {
            not_found(id)
        }),
        _ => Some(error("404 Not Found", "invalid_request_error", None, None, &format!("Unknown route: {method} {path}"))),
    };
    if let Some(reply) = reply {
        let _ = crate::write_sse_frame(writer, &crate::omit_body_for_head(method == "HEAD", reply));
    }
    None
}

#[cfg(test)]
#[path = "responses_tests.rs"]
pub mod tests;
