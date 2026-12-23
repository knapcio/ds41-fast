use super::*;
use crate::{StepBatch, StepRecv, StepResult};
use std::sync::{mpsc, Mutex};

/// Replays scripted generations and records every prompt it was given.
struct Backend {
    runs: Mutex<Vec<Vec<StepResult>>>,
    prompts: Mutex<Vec<Vec<i32>>>,
    images: Mutex<Vec<usize>>,
    cached: u32,
}

impl Backend {
    /// Each run is the generated text and the engine finish reason (1 = stop, 2 = length).
    fn new(runs: &[(&str, u8)]) -> Self {
        let runs = runs
            .iter()
            .map(|(text, finish)| {
                let record = |token_id, finish_reason: u8| ffi::Ds41StepToken {
                    request_id: 1,
                    token_id,
                    is_finished: u8::from(finish_reason != 0),
                    finish_reason,
                    from_sam: 0,
                    reserved: 0,
                };
                let mut tokens: Vec<_> = encode(text).into_iter().map(|id| record(id, 0)).collect();
                tokens.push(record(crate::EOS_TOKEN_ID, *finish));
                tokens.chunks(3).map(|c| Ok(StepBatch::from_slice(c))).collect()
            })
            .collect();
        Self { runs: Mutex::new(runs), prompts: Mutex::default(), images: Mutex::default(), cached: 0 }
    }

    fn prompt(&self, i: usize) -> Vec<i32> {
        self.prompts.lock().unwrap()[i].clone()
    }
}

impl EngineBackend for Backend {
    fn max_model_len(&self) -> usize {
        8192
    }
    fn vision_enabled(&self) -> bool {
        true
    }
    fn submit_request<'a>(&'a self, _: &ffi::Ds41ReqParams, prompt: Vec<i32>) -> Result<StepRecv<'a>, i32> {
        let batches = self.runs.lock().unwrap().remove(0);
        let reused_tokens = self.cached;
        let prefix = ffi::Ds41PrefixInfo { kind: 1, reused_tokens, prompt_tokens: prompt.len() as u32, reserved: 0 };
        self.prompts.lock().unwrap().push(prompt);
        let (tx, rx) = mpsc::sync_channel(batches.len() + 1);
        for batch in batches {
            tx.send(batch).unwrap();
        }
        Ok(StepRecv::Scripted { rx, finished: false, prefix: Some(prefix) })
    }
    fn submit_request_vl<'a>(
        &'a self,
        params: &ffi::Ds41ReqParams,
        prompt: Vec<i32>,
        images: Vec<vision::PreparedImage>,
    ) -> Result<StepRecv<'a>, i32> {
        self.images.lock().unwrap().push(images.len());
        self.submit_request(params, prompt)
    }
    fn metrics_snapshot(&self) -> ffi::Ds41Metrics {
        ffi::Ds41Metrics::default()
    }
}

/// Model output: every marker in `text` is the real control token.
fn encode(text: &str) -> Vec<i32> {
    tokenizer().encode_prompt(&crate::tests::generated(text))
}

fn tokenizer() -> &'static BpeTokenizer1214 {
    crate::default_fallback_tokenizer()
}

fn new_store() -> ResponseStore {
    ResponseStore::new(StoreLimits { max_responses: 16, max_bytes: 1 << 20, ttl: None })
}

fn http(b: &Backend, st: &ResponseStore, method: &str, path: &str, body: &str) -> String {
    let req = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n{body}");
    let mut out = Vec::new();
    assert!(serve(b, tokenizer(), st, false, req, &mut out, &|| false).is_none());
    String::from_utf8(out).unwrap()
}

/// Send a request and return (status line, parsed JSON body).
fn call(b: &Backend, st: &ResponseStore, method: &str, path: &str, body: &str) -> (String, JsonVal) {
    let raw = http(b, st, method, path, body);
    let (head, body) = raw.split_once("\r\n\r\n").unwrap();
    (head.lines().next().unwrap().to_string(), parse_json(body).unwrap())
}

fn post(b: &Backend, st: &ResponseStore, body: &str) -> JsonVal {
    let (status, v) = call(b, st, "POST", ROUTE, body);
    assert!(status.contains("200"), "{status}: {}", v.to_json_string());
    v
}

fn events(b: &Backend, st: &ResponseStore, body: &str) -> Vec<(String, JsonVal)> {
    let raw = http(b, st, "POST", ROUTE, body);
    let (head, frames) = raw.split_once("\r\n\r\n").unwrap();
    assert!(head.contains("text/event-stream"), "{raw}");
    let out: Vec<_> = frames
        .split_terminator("\n\n")
        .filter(|f| !f.starts_with(':'))
        .map(|f| {
            let (name, data) = f.strip_prefix("event: ").unwrap().split_once("\ndata: ").unwrap();
            (name.to_string(), parse_json(data).unwrap())
        })
        .collect();
    for (i, (name, data)) in out.iter().enumerate() {
        assert_eq!(text(data, "type"), name);
        assert_eq!(num(data, &["sequence_number"]), i);
    }
    out
}

fn text<'a>(v: &'a JsonVal, key: &str) -> &'a str {
    str_field(v, key).unwrap_or_else(|| panic!("no string {key} in {}", v.to_json_string()))
}

fn num(v: &JsonVal, path: &[&str]) -> usize {
    path.iter().fold(v, |v, k| v.get(k).unwrap()).as_f64().unwrap() as usize
}

fn output(v: &JsonVal) -> &[JsonVal] {
    v.get("output").unwrap().as_arr().unwrap()
}

fn types(events: &[(String, JsonVal)]) -> Vec<&str> {
    let mut names: Vec<&str> = events.iter().map(|(n, _)| n.strip_prefix("response.").unwrap()).collect();
    names.dedup(); // consecutive deltas
    names
}

fn joined(events: &[(String, JsonVal)], name: &str) -> String {
    events.iter().filter(|(n, _)| n == name).map(|(_, d)| text(d, "delta")).collect()
}

/// The item list as JSON without its brackets.
fn raw_items(items: &[JsonVal]) -> String {
    items.iter().map(JsonVal::to_json_string).collect::<Vec<_>>().join(",")
}

const TOOLS: &str = r#""tools":[{"type":"function","name":"read_file","description":"Read","parameters":{"type":"object","properties":{"path":{"type":"string"}}},"strict":true},{"type":"custom","name":"patch","format":{"type":"grammar","syntax":"lark","definition":"start: /.+/"}}]"#;

const CALLS: &str = "Look first.</think>On it.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n\
    <｜DSML｜ parameter name=\"path\" string=\"true\">a \"b\".rs</｜DSML｜ parameter>\n\
    <｜DSML｜ parameter name=\"lines\" string=\"false\">[1, 2]</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n\
    <｜DSML｜ invoke name=\"patch\">\n<｜DSML｜ parameter name=\"input\" string=\"true\">*** \"x\"\n\\tż\u{1}\n</｜DSML｜ parameter>\n\
    </｜DSML｜ invoke>\n</｜DSML｜ calls>";

#[test]
fn stream_events_follow_the_spec_order_and_match_the_stored_object() {
    let mut b = Backend::new(&[(CALLS, 1), (CALLS, 1)]);
    b.cached = 7;
    let st = new_store();
    let ev = events(&b, &st, &format!(r#"{{"input":"hi","stream":true,{TOOLS}}}"#));
    assert_eq!(
        types(&ev),
        [
            "created", "in_progress",
            "output_item.added", "content_part.added", "reasoning_text.delta", "reasoning_text.done", "content_part.done", "output_item.done",
            "output_item.added", "content_part.added", "output_text.delta", "output_text.done", "content_part.done", "output_item.done",
            "output_item.added", "function_call_arguments.delta", "function_call_arguments.done", "output_item.done",
            "output_item.added", "custom_tool_call_input.delta", "custom_tool_call_input.done", "output_item.done",
            "completed",
        ]
    );
    let response = ev.last().unwrap().1.get("response").unwrap();
    let items = output(response);
    // Every item event names the item found at its output_index in the final object.
    for (name, data) in &ev {
        if let Some(index) = data.get("output_index") {
            let item = &items[index.as_f64().unwrap() as usize];
            let id = str_field(data, "item_id").unwrap_or_else(|| text(data.get("item").unwrap(), "id"));
            assert_eq!(id, text(item, "id"), "{name}");
            if name == "response.output_item.done" {
                assert_eq!(data.get("item").unwrap().to_json_string(), item.to_json_string());
            }
        }
    }
    assert_eq!(joined(&ev, "response.reasoning_text.delta"), "Look first.");
    assert_eq!(joined(&ev, "response.output_text.delta"), "On it.");
    assert_eq!(joined(&ev, "response.function_call_arguments.delta"), text(&items[2], "arguments"));
    assert_eq!(text(&items[2], "arguments"), r#"{"path":"a \"b\".rs","lines":[1,2]}"#);
    assert_eq!(joined(&ev, "response.custom_tool_call_input.delta"), text(&items[3], "input"));
    assert_eq!(text(&items[3], "input"), "*** \"x\"\n\\tż\u{1}\n");

    let usage = response.get("usage").unwrap();
    let total = encode(CALLS).len() + 1;
    assert_eq!(num(usage, &["input_tokens"]), b.prompt(0).len());
    assert_eq!(num(usage, &["input_tokens_details", "cached_tokens"]), 7);
    assert_eq!(num(usage, &["output_tokens"]), total);
    let reasoning = num(usage, &["output_tokens_details", "reasoning_tokens"]);
    assert!(reasoning >= encode("Look first.").len() && reasoning < total / 2, "{reasoning} of {total}");
    assert_eq!(num(usage, &["total_tokens"]), b.prompt(0).len() + total);

    // What the server does not honour is stated, and strict is not echoed as accepted.
    let ds41 = response.get("ds41").unwrap().to_json_string();
    assert_eq!(ds41, r#"{"reasoning_effort":75,"ignored_parameters":["tools[0].strict"],"advisory_parameters":["tools[1].format"]}"#);
    assert_eq!(response.get("tools").unwrap().as_arr().unwrap()[0].get("strict").unwrap().as_bool(), Some(false));

    let (_, stored) = call(&b, &st, "GET", &format!("{ROUTE}/{}", text(response, "id")), "");
    assert_eq!(stored.to_json_string(), response.to_json_string());

    // The non-streaming object carries the same output apart from the random IDs.
    let plain = post(&b, &st, &format!(r#"{{"input":"hi",{TOOLS}}}"#));
    let shape = |v: &JsonVal| -> Vec<String> {
        output(v)
            .iter()
            .map(|i| {
                let JsonVal::Obj(f) = i else { panic!() };
                let keep = f.iter().filter(|(k, _)| k != "id" && k != "call_id").cloned().collect();
                JsonVal::Obj(keep).to_json_string()
            })
            .collect()
    };
    assert_eq!(shape(&plain), shape(response));
    assert_eq!(b.prompt(0), b.prompt(1));
}

#[test]
fn chat_completions_report_the_same_reasoning_tokens() {
    let st = new_store();
    for (generated, finish) in [(CALLS, 1), ("Think.</think>Hi", 1), ("</think>Hi", 1), ("Never closed", 1), ("Cut off", 2)] {
        let b = Backend::new(&[(generated, finish), (generated, finish)]);
        let response = post(&b, &st, r#"{"input":"hi"}"#);
        let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
        let raw = crate::handle_chat_completions(&b, tokenizer(), body, &|| false);
        let chat = parse_json(raw.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(b.prompt(0), b.prompt(1));
        assert_eq!(num(&chat, &["usage", "completion_tokens"]), num(&response, &["usage", "output_tokens"]), "{generated}");
        assert_eq!(
            num(&chat, &["usage", "completion_tokens_details", "reasoning_tokens"]),
            num(&response, &["usage", "output_tokens_details", "reasoning_tokens"]),
            "{generated}"
        );
    }
}

#[test]
fn tool_round_trip_by_id_equals_sending_everything_and_the_chat_prompt() {
    let b = Backend::new(&[(CALLS, 1), ("ok</think>Done.", 1), ("ok</think>Done.", 1), ("x", 1)]);
    let st = new_store();
    let first = post(&b, &st, &format!(r#"{{"instructions":"Be brief.","input":"fix it",{TOOLS}}}"#));
    let id = text(&first, "id");
    let items = output(&first);
    let (read, patch) = (text(&items[2], "call_id"), text(&items[3], "call_id"));
    assert_ne!(read, patch);
    // Parallel outputs arrive in the wrong order; the prompt lists them in call order.
    let outputs = format!(
        r#"{{"type":"custom_tool_call_output","call_id":"{patch}","output":"patched"}},{{"type":"function_call_output","call_id":"{read}","output":[{{"type":"input_text","text":"fn main"}}]}}"#
    );
    let chained = post(&b, &st, &format!(r#"{{"instructions":"Be brief.","previous_response_id":"{id}","input":[{outputs}],{TOOLS}}}"#));
    assert_eq!(text(&chained, "previous_response_id"), id);
    let whole = format!(
        r#"{{"instructions":"Be brief.","store":false,"input":[{{"role":"user","content":"fix it"}},{},{outputs}],{TOOLS}}}"#,
        raw_items(items)
    );
    let whole = post(&b, &st, &whole);
    assert_eq!(b.prompt(1), b.prompt(2));
    assert_eq!(whole.get("store").unwrap().as_bool(), Some(false));
    let (status, _) = call(&b, &st, "GET", &format!("{ROUTE}/{}", text(&whole, "id")), "");
    assert!(status.contains("404"));

    let chat = format!(
        r#"{{"messages":[{{"role":"system","content":"Be brief."}},{{"role":"user","content":"fix it"}},
        {{"role":"assistant","reasoning_content":"Look first.","content":"On it.","tool_calls":[
          {{"id":"1","type":"function","function":{{"name":"read_file","arguments":{}}}}},
          {{"id":"2","type":"function","function":{{"name":"patch","arguments":{{"input":{}}}}}}}]}},
        {{"role":"tool","tool_call_id":"1","content":"fn main"}},{{"role":"tool","tool_call_id":"2","content":"patched"}}],
        "tools":[{{"type":"function","function":{{"name":"read_file","description":"Read","parameters":{{"type":"object","properties":{{"path":{{"type":"string"}}}}}}}}}},
        {{"type":"function","function":{{"name":"patch","description":"The input must match this lark grammar:\nstart: /.+/","parameters":{{"type":"object","properties":{{"input":{{"type":"string","description":"Raw tool input"}}}},"required":["input"]}}}}}}]}}"#,
        js(text(&items[2], "arguments")),
        js(text(&items[3], "input")),
    );
    let reply = crate::handle_chat_completions(&b, tokenizer(), &chat, &|| false);
    assert!(reply.contains("200 OK"), "{reply}");
    assert_eq!(b.prompt(1), b.prompt(3));
}

#[test]
fn branches_from_one_parent_are_independent_and_outlive_it() {
    let b = Backend::new(&[("r</think>root", 1), ("a</think>left", 1), ("b</think>right", 1), ("c</think>more", 1), ("", 1)]);
    let st = new_store();
    let chain = |id: &str, input: &str| post(&b, &st, &format!(r#"{{"previous_response_id":"{id}","input":"{input}"}}"#));
    let root = post(&b, &st, r#"{"instructions":"Only for the root.","input":"start"}"#);
    let left = chain(text(&root, "id"), "go left");
    let right = chain(text(&root, "id"), "go right");
    let (status, deleted) = call(&b, &st, "DELETE", &format!("{ROUTE}/{}", text(&root, "id")), "");
    assert!(status.contains("200") && deleted.get("deleted").unwrap().as_bool() == Some(true));
    chain(text(&left, "id"), "again");

    // Instructions are not inherited; the other branch leaves no trace.
    let whole = format!(
        r#"{{"input":[{{"role":"user","content":"start"}},{},{{"role":"user","content":"go left"}},{},{{"role":"user","content":"again"}}]}}"#,
        raw_items(output(&root)),
        raw_items(output(&left))
    );
    post(&b, &st, &whole);
    assert_eq!(b.prompt(3), b.prompt(4));
    let (l, r) = (tokenizer().decode(&b.prompt(1)), tokenizer().decode(&b.prompt(2)));
    assert!(l.contains("go left") && !l.contains("go right") && !l.contains("Only for the root"));
    assert!(r.contains("go right") && !r.contains("left"));
    assert!(st.history(text(&right, "id")).is_some());
}

#[test]
fn effort_changes_rerender_the_whole_history() {
    let b = Backend::new(&[("plan</think>one", 1), ("two", 1), ("two", 1)]);
    let st = new_store();
    let first = post(&b, &st, r#"{"input":"a"}"#);
    let chained = format!(r#"{{"previous_response_id":"{}","input":"b","reasoning":{{"effort":"none"}}}}"#, text(&first, "id"));
    let second = post(&b, &st, &chained);
    post(&b, &st, r#"{"input":[{"role":"user","content":"a"},{"role":"assistant","content":"one"},{"role":"user","content":"b"}],"reasoning":{"effort":"none"}}"#);
    assert_eq!(b.prompt(1), b.prompt(2));
    assert_eq!(num(&second, &["usage", "output_tokens_details", "reasoning_tokens"]), 0);
    assert_eq!(num(&second, &["ds41", "reasoning_effort"]), 0);
}

#[test]
fn unknown_expired_and_uncancellable_ids_return_errors() {
    let b = Backend::new(&[("x</think>y", 1)]);
    let st = ResponseStore::new(StoreLimits { max_responses: 16, max_bytes: 1 << 20, ttl: Some(Duration::from_millis(200)) });
    let code = |v: &JsonVal| text(v.get("error").unwrap(), "code").to_string();
    let chain = |id: &str| call(&b, &st, "POST", ROUTE, &format!(r#"{{"input":"x","previous_response_id":"{id}"}}"#));
    let (status, v) = chain("resp_nope");
    assert!(status.contains("400"));
    assert_eq!(code(&v), "previous_response_not_found");
    for (method, path) in [("GET", "resp_nope"), ("DELETE", "resp_nope"), ("POST", "resp_nope/cancel")] {
        let (status, v) = call(&b, &st, method, &format!("{ROUTE}/{path}"), "");
        assert!(status.contains("404"), "{method}");
        assert_eq!(code(&v), "response_not_found");
    }
    let id = text(&post(&b, &st, r#"{"input":"x"}"#), "id").to_string();
    assert!(call(&b, &st, "POST", &format!("{ROUTE}/{id}/cancel"), "").0.contains("400"));
    assert!(call(&b, &st, "GET", &format!("{ROUTE}/{id}?stream=true"), "").0.contains("400"));
    std::thread::sleep(Duration::from_millis(250));
    assert_eq!(code(&chain(&id).1), "previous_response_not_found");

    // Reading by ID needs a local Host header, like POST.
    let req = format!("GET {ROUTE}/{id} HTTP/1.1\r\nHost: evil.example\r\n\r\n");
    let mut out = Vec::new();
    serve(&b, tokenizer(), &st, false, req, &mut out, &|| false);
    assert!(String::from_utf8(out).unwrap().starts_with("HTTP/1.1 403"));
    let other = "GET /v1/responsesx HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".to_string();
    assert!(serve(&b, tokenizer(), &st, false, other, &mut Vec::new(), &|| false).is_some());
}

#[test]
fn unsupported_parameters_are_rejected_by_name() {
    let b = Backend::new(&[]);
    let st = new_store();
    for (body, param) in [
        (r#""background":true"#, "background"),
        (r#""conversation":"c""#, "conversation"),
        (r#""prompt":{"id":"p"}"#, "prompt"),
        (r#""max_tool_calls":1"#, "max_tool_calls"),
        (r#""truncation":"auto""#, "truncation"),
        (r#""top_logprobs":2"#, "top_logprobs"),
        (r#""include":["message.output_text.logprobs"]"#, "include"),
        (r#""service_tier":"priority""#, "service_tier"),
        (r#""text":{"format":{"type":"json_schema","name":"n","schema":{"type":"string","pattern":"^[a-z]+$"}}}"#, "text.format"),
        (r#""text":{"verbosity":"low"}"#, "text.verbosity"),
        (r#""stream_options":{"include_obfuscation":true}"#, "stream_options.include_obfuscation"),
        (r#""reasoning":{"effort":"extreme"}"#, "reasoning.effort"),
        (r#""max_output_tokens":0"#, "max_output_tokens"),
        (r#""temperature":0.7,"top_p":0.9"#, "top_p"),
        (r#""metadata":{"a":1}"#, "metadata"),
        (r#""stop":"x""#, "stop"),
        (r#""tools":[{"type":"web_search"}]"#, "tools[0].type"),
        (r#""tools":[{"type":"function","name":"f","defer_loading":true}]"#, "tools[0].defer_loading"),
        (r#""tools":[{"type":"function","name":"f"},{"type":"custom","name":"f"}]"#, "tools[1].name"),
        (r#""tool_choice":"required""#, "tools"),
        (r#""tool_choice":{"type":"function","name":"f"}"#, "tool_choice"),
        (r#""tool_choice":{"type":"allowed_tools","mode":"auto","tools":[]}"#, "tool_choice"),
        (r#""input":[{"type":"item_reference","id":"msg_1"}]"#, "input[0]"),
        (r#""input":[{"type":"function_call_output","call_id":"c","output":"x"}]"#, "input[0]"),
        (r#""input":[{"type":"function_call","call_id":"c","name":"f","arguments":"[1]"}]"#, "input[0].arguments"),
        (r#""input":[{"type":"reasoning","summary":[],"encrypted_content":"zz"}]"#, "input[0].encrypted_content"),
        (r#""input":[{"role":"user","content":[{"type":"input_file","file_id":"f"}]}]"#, "input[0].content[0]"),
        (r#""input":[{"role":"user","content":[{"type":"input_image","image_url":"https://example.com/a.png"}]}]"#, "input[0].content[0]"),
        (r#""input":[]"#, "input"),
    ] {
        let (status, v) = call(&b, &st, "POST", ROUTE, &format!(r#"{{"input":"x",{body}}}"#));
        assert!(status.contains("400"), "{body}: {status}");
        assert_eq!(text(v.get("error").unwrap(), "param"), param, "{body}");
    }
    let off = ResponseStore::new(StoreLimits { max_responses: 0, max_bytes: 1 << 20, ttl: None });
    let (_, v) = call(&b, &off, "POST", ROUTE, r#"{"input":"x","store":true}"#);
    assert_eq!(text(v.get("error").unwrap(), "param"), "store");
    assert!(b.prompts.lock().unwrap().is_empty(), "nothing may reach the engine");
}

#[test]
fn ignored_parameters_are_stated_and_not_echoed() {
    let b = Backend::new(&[("a</think>b", 1)]);
    let off = ResponseStore::new(StoreLimits { max_responses: 0, max_bytes: 1 << 20, ttl: None });
    let v = post(&b, &off, r#"{"input":"x","user":"u","prompt_cache_key":"k","include":["reasoning.encrypted_content"],"reasoning":{"effort":"low","summary":"auto"},"metadata":{"a":"1"}}"#);
    assert_eq!(v.get("store").unwrap().as_bool(), Some(false));
    assert!(matches!(v.get("user"), Some(JsonVal::Null)));
    assert_eq!(v.get("reasoning").unwrap().to_json_string(), r#"{"effort":"low","summary":null}"#);
    assert_eq!(v.get("metadata").unwrap().to_json_string(), r#"{"a":"1"}"#);
    assert_eq!(num(&v, &["max_output_tokens"]), 8192 - b.prompt(0).len());
    let ds41 = v.get("ds41").unwrap();
    assert_eq!(num(ds41, &["reasoning_effort"]), 50);
    assert_eq!(
        ds41.get("ignored_parameters").unwrap().to_json_string(),
        r#"["user","prompt_cache_key","include[reasoning.encrypted_content]","reasoning.summary"]"#
    );
}

#[test]
fn truncated_calls_never_complete() {
    let cut = &CALLS[..CALLS.find("</｜DSML｜ parameter>\n</｜DSML｜ invoke>").unwrap()];
    for (finish, status) in [(2, "incomplete"), (1, "failed")] {
        let b = Backend::new(&[(cut, finish)]);
        let st = new_store();
        let ev = events(&b, &st, &format!(r#"{{"input":"hi","stream":true,{TOOLS}}}"#));
        assert!(!types(&ev).contains(&"function_call_arguments.done"));
        let (name, data) = ev.last().unwrap();
        assert_eq!(name, &format!("response.{status}"));
        let response = data.get("response").unwrap();
        assert_eq!(output(response).len(), 2, "reasoning and message only");
        // A failed response cannot be continued; a truncated one can.
        let kept = st.history(text(response, "id")).is_some();
        assert_eq!(kept, finish == 2);
        assert_eq!(response.get("store").unwrap().as_bool(), Some(kept));
    }
    // Truncated text keeps its item, marked incomplete.
    let b = Backend::new(&[("t</think>half a sent", 2)]);
    let v = post(&b, &new_store(), r#"{"input":"hi"}"#);
    assert_eq!(text(&v, "status"), "incomplete");
    assert_eq!(text(v.get("incomplete_details").unwrap(), "reason"), "max_output_tokens");
    assert_eq!(text(&output(&v)[0], "status"), "completed");
    assert_eq!(text(&output(&v)[1], "status"), "incomplete");
}

#[test]
fn parallel_tool_calls_false_stops_after_one_call() {
    let b = Backend::new(&[(CALLS, 1)]);
    let v = post(&b, &new_store(), &format!(r#"{{"input":"hi","parallel_tool_calls":false,{TOOLS}}}"#));
    assert_eq!(text(&v, "status"), "completed");
    let items = output(&v);
    assert_eq!(items.len(), 3);
    assert_eq!(text(&items[2], "name"), "read_file");
    assert!(num(&v, &["usage", "output_tokens"]) < encode(CALLS).len());
}

#[test]
fn engine_failure_mid_stream_ends_with_response_failed() {
    let b = Backend::new(&[("a</think>b", 1)]);
    b.runs.lock().unwrap()[0].insert(1, Err(-6));
    let st = new_store();
    let ev = events(&b, &st, r#"{"input":"hi","stream":true}"#);
    let (name, data) = ev.last().unwrap();
    assert_eq!(name, "response.failed");
    assert_eq!(text(data.get("response").unwrap().get("error").unwrap(), "code"), "server_error");
    assert!(st.history(text(data.get("response").unwrap(), "id")).is_none());
}

#[test]
fn images_in_history_and_tool_outputs_render_like_a_full_resend() {
    const PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
    let b = Backend::new(&[(CALLS, 1), ("k</think>a dot", 1), ("k</think>a dot", 1)]);
    let st = new_store();
    let user = format!(r#"{{"role":"user","content":[{{"type":"input_text","text":"see"}},{{"type":"input_image","image_url":"{PNG}","detail":"low"}}]}}"#);
    let first = post(&b, &st, &format!(r#"{{"input":[{user}],{TOOLS}}}"#));
    assert!(first.get("ds41").unwrap().to_json_string().contains("input_image.detail"));
    let answer = format!(
        r#"{{"type":"function_call_output","call_id":"{}","output":[{{"type":"input_image","image_url":"{PNG}"}}]}}"#,
        text(&output(&first)[2], "call_id")
    );
    post(&b, &st, &format!(r#"{{"previous_response_id":"{}","input":[{answer}],{TOOLS}}}"#, text(&first, "id")));
    post(&b, &st, &format!(r#"{{"input":[{user},{},{answer}],{TOOLS}}}"#, raw_items(output(&first))));
    assert_eq!(b.prompt(1), b.prompt(2));
    assert_eq!(*b.images.lock().unwrap(), [1, 2, 2]);
}

#[test]
fn markers_spelled_in_text_make_no_call() {
    let b = Backend::new(&[("", 1)]);
    let literal = CALLS.split_once("</think>").unwrap().1;
    let mut ids = encode("why</think>");
    ids.extend(tokenizer().encode_literal_bpe(literal));
    ids.push(crate::EOS_TOKEN_ID);
    let last = ids.len() - 1;
    let record = |(i, token_id)| ffi::Ds41StepToken {
        request_id: 1, token_id, is_finished: u8::from(i == last), finish_reason: u8::from(i == last), from_sam: 0, reserved: 0,
    };
    let tokens: Vec<_> = ids.into_iter().enumerate().map(record).collect();
    b.runs.lock().unwrap()[0] = tokens.chunks(5).map(|c| Ok(StepBatch::from_slice(c))).collect();
    let v = post(&b, &new_store(), &format!(r#"{{"input":"hi",{TOOLS}}}"#));
    assert_eq!(text(&v, "status"), "completed");
    assert_eq!(output(&v).len(), 2);
    assert_eq!(text(&output(&v)[1].get("content").unwrap().as_arr().unwrap()[0], "text"), literal);
}

#[test]
fn quarantined_requests_fail_and_are_not_stored() {
    for (stream, reason) in [(true, 4u8), (false, 4)] {
        let b = Backend::new(&[("a</think>b", reason)]);
        let st = new_store();
        if stream {
            let ev = events(&b, &st, r#"{"input":"hi","stream":true}"#);
            let (name, data) = ev.last().unwrap();
            let response = data.get("response").unwrap();
            assert_eq!(name, "response.failed");
            assert!(text(response.get("error").unwrap(), "message").contains("numerical fault"));
            assert!(st.history(text(response, "id")).is_none());
        } else {
            let (status, v) = call(&b, &st, "POST", ROUTE, r#"{"input":"hi"}"#);
            assert!(status.contains("500"), "{status}");
            assert_eq!(text(v.get("error").unwrap(), "code"), "numerical_fault");
        }
    }
}

/// Without tools the official encoder drops the reasoning of earlier turns; chaining must do the
/// same as the chat API.
#[test]
fn chained_turns_without_tools_equal_the_chat_prompt() {
    let b = Backend::new(&[("secret plan</think>one", 1), ("x</think>two", 1), ("x", 1)]);
    let st = new_store();
    let first = post(&b, &st, r#"{"input":"a"}"#);
    post(&b, &st, &format!(r#"{{"previous_response_id":"{}","input":"b"}}"#, text(&first, "id")));
    let chat = r#"{"messages":[{"role":"user","content":"a"},{"role":"assistant","reasoning_content":"secret plan","content":"one"},{"role":"user","content":"b"}]}"#;
    assert!(crate::handle_chat_completions(&b, tokenizer(), chat, &|| false).contains("200 OK"));
    assert_eq!(b.prompt(1), b.prompt(2));
    assert!(!tokenizer().decode(&b.prompt(1)).contains("secret plan"));
}

/// Images in parallel tool outputs follow the outputs when those are put in call order.
#[test]
fn images_follow_their_reordered_outputs() {
    const SMALL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
    let big = format!("data:image/png;base64,{}", crate::tests::png_base64(210, 42, &vec![0u8; 42 * (1 + 3 * 210)]));
    let out = |id: &str, url: &str| parse_json(&format!(r#"{{"type":"function_call_output","call_id":"{id}","output":[{{"type":"input_image","image_url":"{url}"}}]}}"#)).unwrap();
    let call = |id: &str| parse_json(&format!(r#"{{"type":"function_call","call_id":"{id}","name":"f","arguments":"{{}}"}}"#)).unwrap();
    let r = parse_request(parse_json(r#"{"input":"x"}"#).unwrap(), true).unwrap();
    let spans = |items: &[JsonVal]| {
        let c = build_conversation(items.iter().collect(), 0, &r, true).unwrap();
        c.images.iter().map(|i| i.span_tokens).collect::<Vec<_>>()
    };
    let sorted = spans(&[call("a"), call("b"), out("a", SMALL), out("b", &big)]);
    assert_ne!(sorted[0], sorted[1]);
    assert_eq!(sorted, spans(&[call("a"), call("b"), out("b", &big), out("a", SMALL)]));
}

#[test]
fn tool_output_with_system_reminder_preserves_interleaved_thinking() {
    let b = Backend::new(&[("plan_1</think>calling", 1), ("done</think>final", 1)]);
    let st = new_store();
    let req_first = r#"{
        "tool_choice": "none",
        "input": "list files"
    }"#;
    let first = post(&b, &st, req_first);
    assert_eq!(text(&first, "status"), "completed");

    let req_tool = r#"{
        "tool_choice": "none",
        "input": [
            {"role": "user", "content": "list files"},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "active tool thought"}]},
            {"type": "function_call", "call_id": "c1", "name": "ls", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "a.py"},
            {"role": "user", "content": "<system-reminder>Keep going.</system-reminder>"}
        ]
    }"#;
    let resp = post(&b, &st, req_tool);
    assert_eq!(text(&resp, "status"), "completed");
    let prompt0 = b.prompt(0);
    let prompt1 = b.prompt(1);
    assert!(
        prompt1.starts_with(&prompt0),
        "trailing <system-reminder> after function_call_output busted token-ID KV prefix"
    );
    let rendered = tokenizer().decode(&prompt1);
    assert!(
        rendered.contains("<｜Assistant｜><think>active tool thought</think>"),
        "trailing <system-reminder> after function_call_output dropped reasoning:\n{rendered}"
    );
    assert!(rendered.ends_with(
        "<｜User｜><tool_result>a.py</tool_result>\n\n<system-reminder>Keep going.</system-reminder><｜Assistant｜><think>"
    ));
}

#[test]
fn responses_api_enforces_text_format_json_schema_and_json_object_e2e() {
    let eng = Arc::new(ffi::LoadedEngine::load(crate::default_lib_path(), 4).unwrap());
    let driver = crate::EngineDriver::new(Arc::clone(&eng));
    let tok = BpeTokenizer1214::builtin_fallback();
    let st = new_store();

    // Default off (DS41_JSON_SCHEMA=0): Stage 1 behavior rejects non-text text.format cleanly
    {
        let _off_guard = crate::json_schema::TestJsonSchemaGuard::set(false);
        let obj_body = r#"{"input":"obj","reasoning":{"effort":"none"},"temperature":0,"max_output_tokens":32,"text":{"format":{"type":"json_object"}}}"#;
        let mut raw_off = Vec::new();
        let req_off = format!("POST {ROUTE} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{obj_body}", obj_body.len());
        assert!(serve(&driver, &tok, &st, true, req_off, &mut raw_off, &|| false).is_none());
        let resp_off = String::from_utf8(raw_off).unwrap();
        assert!(resp_off.starts_with("HTTP/1.1 400 Bad Request"), "default off must reject non-text format: {resp_off}");
        assert!(resp_off.contains("DS41_JSON_SCHEMA=1"), "error must mention opt-in gate: {resp_off}");
    }
    let _on_guard = crate::json_schema::TestJsonSchemaGuard::set(true);

    let body = r#"{
        "input": "classify",
        "reasoning": {"effort": "none"},
        "temperature": 0,
        "max_output_tokens": 64,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "verdict",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string", "enum": ["yes", "no"]},
                        "ok": {"type": "boolean"}
                    },
                    "required": ["label", "ok"],
                    "additionalProperties": false
                }
            }
        }
    }"#;
    let mut raw = Vec::new();
    let req = format!("POST {ROUTE} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{body}", body.len());
    assert!(serve(&driver, &tok, &st, true, req, &mut raw, &|| false).is_none());
    let resp_str = String::from_utf8(raw).unwrap();
    assert!(resp_str.starts_with("HTTP/1.1 200 OK"), "unexpected responses reply: {resp_str}");
    let json_body = resp_str.split("\r\n\r\n").nth(1).unwrap();
    let v = parse_json(json_body).unwrap();
    assert_eq!(text(&v, "status"), "completed");
    assert_eq!(
        v.get("text").and_then(|t| t.get("format")).and_then(|f| f.get("type")).and_then(JsonVal::as_str),
        Some("json_schema")
    );
    let out_text = v.get("output").unwrap().as_arr().unwrap()[0]
        .get("content").unwrap().as_arr().unwrap()[0]
        .get("text").unwrap().as_str().unwrap();
    let parsed_out = parse_json(out_text).unwrap_or_else(|e| panic!("output_text must be valid JSON: {out_text:?} ({e})"));
    assert!(matches!(parsed_out.get("label").and_then(JsonVal::as_str), Some("yes" | "no")));
    assert!(parsed_out.get("ok").and_then(JsonVal::as_bool).is_some());

    // json_object format works too
    let obj_body = r#"{"input":"obj","reasoning":{"effort":"none"},"temperature":0,"max_output_tokens":32,"text":{"format":{"type":"json_object"}}}"#;
    let mut raw_obj = Vec::new();
    let req_obj = format!("POST {ROUTE} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{obj_body}", obj_body.len());
    assert!(serve(&driver, &tok, &st, true, req_obj, &mut raw_obj, &|| false).is_none());
    let resp_obj = String::from_utf8(raw_obj).unwrap();
    assert!(resp_obj.starts_with("HTTP/1.1 200 OK"), "unexpected json_object reply: {resp_obj}");
    let v_obj = parse_json(resp_obj.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let txt_obj = v_obj.get("output").unwrap().as_arr().unwrap()[0]
        .get("content").unwrap().as_arr().unwrap()[0]
        .get("text").unwrap().as_str().unwrap();
    assert!(matches!(parse_json(txt_obj), Ok(JsonVal::Obj(_))), "json_object must yield JSON object: {txt_obj:?}");

    // Streaming SSE with text.format: json_schema (P2-15)
    let stream_body = r#"{
        "input": "stream verdict",
        "stream": true,
        "reasoning": {"effort": "none"},
        "temperature": 0,
        "max_output_tokens": 64,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "stream_verdict",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"v": {"type": "integer", "enum": [9]}},
                    "required": ["v"],
                    "additionalProperties": false
                }
            }
        }
    }"#;
    let mut raw_sse = Vec::new();
    let req_sse = format!("POST {ROUTE} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{stream_body}", stream_body.len());
    assert!(serve(&driver, &tok, &st, true, req_sse, &mut raw_sse, &|| false).is_none());
    let sse_str = String::from_utf8(raw_sse).unwrap();
    assert!(sse_str.starts_with("HTTP/1.1 200 OK"), "unexpected responses SSE: {sse_str}");
    let mut delta_acc = String::new();
    let mut completed_text: Option<String> = None;
    for line in sse_str.lines() {
        if let Some(payload) = line.strip_prefix("data: ") {
            if let Ok(ev) = parse_json(payload) {
                match ev.get("type").and_then(JsonVal::as_str) {
                    Some("response.output_text.delta") => {
                        if let Some(d) = ev.get("delta").and_then(JsonVal::as_str) {
                            delta_acc.push_str(d);
                        }
                    }
                    Some("response.completed") => {
                        completed_text = ev
                            .get("response")
                            .and_then(|r| r.get("output"))
                            .and_then(JsonVal::as_arr)
                            .and_then(|a| a.first())
                            .and_then(|o| o.get("content"))
                            .and_then(JsonVal::as_arr)
                            .and_then(|c| c.first())
                            .and_then(|c| c.get("text"))
                            .and_then(JsonVal::as_str)
                            .map(str::to_string);
                    }
                    _ => {}
                }
            }
        }
    }
    let final_txt = completed_text.expect("responses SSE must emit response.completed");
    assert_eq!(delta_acc, final_txt);
    let parsed_sse = parse_json(&final_txt).unwrap_or_else(|e| panic!("streamed responses JSON invalid: {final_txt:?} ({e})"));
    assert_eq!(parsed_sse.get("v").and_then(JsonVal::as_f64), Some(9.0));

    // P2-11: Mandatory tool_choice conflicts with text.format json_object -> HTTP 400
    let tc_body = r#"{
        "input": "conflict",
        "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}}],
        "tool_choice": "required",
        "text": {"format": {"type": "json_object"}}
    }"#;
    let mut raw_tc = Vec::new();
    let req_tc = format!("POST {ROUTE} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{tc_body}", tc_body.len());
    assert!(serve(&driver, &tok, &st, true, req_tc, &mut raw_tc, &|| false).is_none());
    let tc_resp = String::from_utf8(raw_tc).unwrap();
    assert!(tc_resp.starts_with("HTTP/1.1 400 Bad Request"), "expected 400 for tool_choice+text.format, got: {tc_resp}");
    assert!(tc_resp.contains("tool_choice"), "got: {tc_resp}");

    // Streaming Responses preserves `grammar_fault` code on cause=3 without misclassifying as server_error
    let b_gf = Backend::new(&[("a", 4u8)]);
    if let Ok(StepBatch::Inline { tokens, len }) = b_gf.runs.lock().unwrap()[0].last_mut().unwrap() {
        tokens[usize::from(*len) - 1].reserved = 3; // Fault::kGrammar
    }
    let st_gf = new_store();
    let ev_gf = events(&b_gf, &st_gf, r#"{"input":"hi","stream":true}"#);
    let (name_gf, data_gf) = ev_gf.last().unwrap();
    let resp_gf = data_gf.get("response").unwrap();
    assert_eq!(name_gf, "response.failed");
    assert_eq!(text(resp_gf.get("error").unwrap(), "code"), "grammar_fault");
    assert!(text(resp_gf.get("error").unwrap(), "message").contains("grammar fault"));
    assert!(st_gf.history(text(resp_gf, "id")).is_none());
}

#[test]
fn malformed_tool_call_at_token_limit_is_always_failed() {
    // #30: A broken tool call followed by max_output_tokens (finish=2) must report `failed`
    // identically whether delivered 1 token per batch or all tokens in a single batch.
    let broken_cases = [
        concat!(
            "t</think>ok\n",
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"read_file\">\n",
            "<｜DSML｜ parameter name=\"path\" string=\"true\">a</｜DSML｜ parameter>\n",
            "</｜DSML｜ calls>tail"
        ),
        concat!(
            "t</think>ok\n",
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke broken_header>\n",
            "</｜DSML｜ calls>tail"
        ),
    ];
    let record = |token_id, finish_reason: u8| ffi::Ds41StepToken {
        request_id: 1,
        token_id,
        is_finished: u8::from(finish_reason != 0),
        finish_reason,
        from_sam: 0,
        reserved: 0,
    };

    for broken in broken_cases {
        let mut full_toks: Vec<_> = encode(broken).into_iter().map(|id| record(id, 0)).collect();
        full_toks.push(record(crate::EOS_TOKEN_ID, 2)); // hit max_output_tokens

        for chunk_sz in [1usize, 3, full_toks.len()] {
            let batches: Vec<StepResult> = full_toks
                .chunks(chunk_sz)
                .map(|c| Ok(StepBatch::from_slice(c)))
                .collect();
            let b = Backend {
                runs: Mutex::new(vec![batches]),
                prompts: Mutex::default(),
                images: Mutex::default(),
                cached: 0,
            };
            let st = new_store();
            let v = post(&b, &st, &format!(r#"{{"input":"hi",{TOOLS}}}"#));
            assert_eq!(text(&v, "status"), "failed", "chunk_sz={chunk_sz} v={v:?}");
            assert_eq!(
                text(v.get("error").unwrap(), "message"),
                "The model produced a malformed tool call",
                "chunk_sz={chunk_sz}"
            );
            assert!(st.history(text(&v, "id")).is_none(), "failed response must not be stored");
        }
    }
}
