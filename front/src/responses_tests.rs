use super::*;
use crate::{StepBatch, StepRecv, StepResult};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::{mpsc, Mutex};

/// Counts the heap bytes that a thread has allocated and not freed, and the most there were.
struct CountingAllocator;
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;
thread_local! {
    static HELD: Cell<isize> = const { Cell::new(0) };
    static MOST: Cell<isize> = const { Cell::new(0) };
}

pub fn held() -> isize {
    HELD.with(Cell::get)
}

fn count(old: usize, new: usize, ok: bool) {
    if ok {
        let held = HELD.try_with(|h| {
            h.set(h.get() + new as isize - old as isize);
            h.get()
        });
        let _ = held.map(|held| MOST.try_with(|m| m.set(m.get().max(held))));
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = System.alloc(l);
        count(0, l.size(), !p.is_null());
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(l);
        count(0, l.size(), !p.is_null());
        p
    }
    unsafe fn realloc(&self, old: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        let p = System.realloc(old, l, new_size);
        count(l.size(), new_size, !p.is_null());
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l);
        count(l.size(), 0, true);
    }
}

/// Replays scripted generations and records every prompt it was given.
struct Backend {
    runs: Mutex<Vec<Vec<StepResult>>>,
    prompts: Mutex<Vec<Vec<i32>>>,
    /// `held()` at the place where a request waits for the engine.
    held: Mutex<Vec<isize>>,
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
        Self { runs: Mutex::new(runs), prompts: Mutex::default(), held: Mutex::default(), images: Mutex::default(), cached: 0 }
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
    fn budget_enabled(&self) -> bool {
        true
    }
    /// The script says what comes, whatever would be allowed.
    fn submit_request_with_grammar<'a>(
        &'a self,
        params: &ffi::Ds41ReqParams,
        prompt: Vec<i32>,
        _: Vec<vision::PreparedImage>,
        _: Option<Constraint>,
    ) -> Result<StepRecv<'a>, i32> {
        self.submit_request(params, prompt)
    }
    fn submit_request<'a>(&'a self, _: &ffi::Ds41ReqParams, prompt: Vec<i32>) -> Result<StepRecv<'a>, i32> {
        self.held.lock().unwrap().push(held());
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

const NAMESPACES: &str = r#""tools":[{"type":"function","name":"list","parameters":{"type":"object","properties":{}}},{"type":"namespace","name":"goals","description":"Goals of the user.","tools":[{"type":"function","name":"list","description":"List them","parameters":{"type":"object","properties":{}},"strict":false},{"type":"custom","name":"note"}]}]"#;

/// Some coding agents declare most of their tools in namespaces, and find the tool of a call by `namespace` and `name`.
#[test]
fn tools_in_namespaces_round_trip_and_equal_the_chat_prompt() {
    let calls = "Look.</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"goals::list\">\n</｜DSML｜ invoke>\n\
        <｜DSML｜ invoke name=\"goals::note\">\n<｜DSML｜ parameter name=\"input\" string=\"true\">hi</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n\
        <｜DSML｜ invoke name=\"list\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let b = Backend::new(&[(calls, 1), (calls, 1), ("ok</think>Done.", 1), ("ok</think>Done.", 1), ("x", 1), ("x", 1)]);
    let st = new_store();
    let first = post(&b, &st, &format!(r#"{{"input":"go",{NAMESPACES}}}"#));
    let items: Vec<&JsonVal> = output(&first).iter().filter(|i| is_call(text(i, "type"))).collect();
    let seen: Vec<_> = items.iter().map(|i| (text(i, "type"), str_field(i, "namespace"), text(i, "name"))).collect();
    let expected = [("function_call", Some("goals"), "list"), ("custom_tool_call", Some("goals"), "note"), ("function_call", None, "list")];
    assert_eq!(seen, expected);
    // The declaration is echoed as it came.
    assert_eq!(first.get("tools").unwrap().as_arr().unwrap()[1].get("tools").unwrap().as_arr().unwrap().len(), 2);

    // A stream names the namespace from the first event of a call on.
    let events = events(&b, &st, &format!(r#"{{"stream":true,"input":"go",{NAMESPACES}}}"#));
    for event in ["response.output_item.added", "response.output_item.done"] {
        let streamed: Vec<_> = events.iter().filter(|(n, _)| n == event).map(|(_, d)| d.get("item").unwrap())
            .filter(|i| is_call(text(i, "type")))
            .map(|i| (text(i, "type"), str_field(i, "namespace"), text(i, "name"))).collect();
        assert_eq!(streamed, expected, "{event}");
    }

    let outputs: Vec<String> = items.iter().map(|i| format!(
        r#"{{"type":"{}_output","call_id":"{}","output":"none"}}"#, text(i, "type"), text(i, "call_id"))).collect();
    let outputs = outputs.join(",");
    post(&b, &st, &format!(r#"{{"previous_response_id":"{}","input":[{outputs}],{NAMESPACES}}}"#, text(&first, "id")));
    let sent = raw_items(output(&first));
    post(&b, &st, &format!(r#"{{"input":[{{"role":"user","content":"go"}},{sent},{outputs}],{NAMESPACES}}}"#));
    assert_eq!(b.prompt(2), b.prompt(3), "by ID and as a whole");

    let chat = r#"{"messages":[{"role":"user","content":"go"},
        {"role":"assistant","reasoning_content":"Look.","content":"","tool_calls":[
          {"id":"1","type":"function","function":{"name":"list","namespace":"goals","arguments":"{}"}},
          {"id":"2","type":"function","function":{"name":"note","namespace":"goals","arguments":{"input":"hi"}}},
          {"id":"3","type":"function","function":{"name":"list","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"1","content":"none"},{"role":"tool","tool_call_id":"2","content":"none"},{"role":"tool","tool_call_id":"3","content":"none"}],
        "tools":[{"type":"function","function":{"name":"list","parameters":{"type":"object","properties":{}}}},
        {"type":"function","function":{"name":"list","description":"List them","parameters":{"type":"object","properties":{}},"namespace":{"name":"goals","description":"Goals of the user."}}},
        {"type":"function","function":{"name":"note","parameters":{"type":"object","properties":{"input":{"type":"string","description":"Raw tool input"}},"required":["input"]},"namespace":{"name":"goals","description":"Goals of the user."}}}]}"#;
    let reply = crate::handle_chat_completions(&b, tokenizer(), chat, &|| false);
    assert!(reply.contains("200 OK"), "{reply}");
    assert_eq!(b.prompt(2), b.prompt(4), "the chat API");

    // A named choice goes by both fields too.
    post(&b, &st, &format!(r#"{{"input":"go","tool_choice":{{"type":"custom","namespace":"goals","name":"note"}},{NAMESPACES}}}"#));
}

/// The description of a namespace is copied for each of its tools: many tools with a long one are refused before that.
#[test]
fn copies_of_a_namespace_are_bounded_and_counted() {
    const MIB: usize = 1 << 20;
    let tools = |kind: &str, n: usize| (0..n).map(|i| format!(r#"{{"type":"{kind}","name":"f{i}"}}"#)).collect::<Vec<_>>().join(",");
    let namespace = |name: &str, description: &str, tools: &str| format!(r#"{{"type":"namespace","name":"{name}","description":"{description}","tools":[{tools}]}}"#);
    let (st, long) = (new_store(), "d".repeat(MIB / 2));
    let (two, hundreds) = (tools("custom", 2), tools("function", 400));
    for (declared, fits) in [
        (namespace("n", &long, &two), true),
        (namespace("n", &long, &hundreds), false),
        (namespace(&long, "", &hundreds), false),
        // Each of these would fit alone.
        ((0..5).map(|i| namespace(&format!("n{i}"), &long, &two)).collect::<Vec<_>>().join(","), false),
    ] {
        // With "none" the tools do not get into the prompt.
        for choice in ["none", "auto"].into_iter().take(if fits { 1 } else { 2 }) {
            let b = Backend::new(&[("a", 1)]);
            let body = format!(r#"{{"input":"x","tool_choice":"{choice}","tools":[{declared}]}}"#);
            let before = held();
            MOST.with(|m| m.set(before));
            let (status, v) = call(&b, &st, "POST", ROUTE, &body);
            let most = (MOST.with(Cell::get) - before) as usize;
            assert_eq!(status.contains("200"), fits, "{choice}: {status}");
            if !fits {
                assert_eq!(text(v.get("error").unwrap(), "param"), "tools");
                assert!(most < 8 * body.len() + MIB, "{choice}: {most} bytes for a request of {}", body.len());
            }
        }
    }

    // What the request keeps is what it counts, with the names in the sets.
    let name = "n".repeat(1000);
    let body = format!(r#"{{"input":"x","tools":[{}]}}"#, namespace(&name, "", &tools("custom", 500)));
    let before = held();
    let r = parse_request(parse_json(&body).unwrap(), true).ok().unwrap();
    let (kept, counted) = ((held() - before) as usize, r.own_bytes() + heap_bytes(&r.chat));
    assert_eq!((r.custom_tools.len(), r.namespaced_tools.len()), (500, 500));
    assert!(counted <= kept && kept < counted + counted / 10, "{kept} bytes, {counted} counted");
    // And so does the list of waiting requests.
    let waiting = |tools: &str| {
        crate::waitlist::set_client(Default::default());
        post(&Backend::new(&[("a", 1)]), &st, &format!(r#"{{"input":"x","tool_choice":"none","tools":[{tools}]}}"#));
        crate::waitlist::client().bytes
    };
    let function = tools("function", 500);
    assert!(waiting(&namespace(&name, "", &function)) > waiting(&function) + 500 * 1000);
}

/// JSON with a key twice: the last one counts, for the model and in the answer.
#[test]
fn the_last_tools_of_a_namespace_count() {
    let b = Backend::new(&[("a", 1), ("a", 1)]);
    let st = new_store();
    let last = r#""tools":[{"type":"function","name":"second"}]"#;
    let ask = |tools: &str| post(&b, &st, &format!(r#"{{"input":"x","tools":[{{"type":"namespace","name":"n",{tools}}}]}}"#));
    let twice = ask(&format!(r#""tools":[{{"type":"function","name":"first"}}],{last}"#));
    let once = ask(last);
    assert_eq!(b.prompt(0), b.prompt(1));
    assert!(tokenizer().decode(&b.prompt(0)).contains("n::second"));
    assert_eq!(twice.get("tools").unwrap().to_json_string(), once.get("tools").unwrap().to_json_string());
}

/// Without a namespace a name may have a `::`. It comes back as it was declared.
#[test]
fn a_qualified_name_without_a_namespace_stays_whole() {
    let call = "x</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"goals::list\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let v = post(&Backend::new(&[(call, 1)]), &new_store(), r#"{"input":"x","tools":[{"type":"function","name":"goals::list"}]}"#);
    let item = output(&v).iter().find(|i| is_call(text(i, "type"))).unwrap();
    assert_eq!((text(item, "name"), item.get("namespace").is_none()), ("goals::list", true));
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
    let b = Backend::new(&[("x</think>y", 1), ("x</think>y", 1)]);
    let store = |ttl| ResponseStore::new(StoreLimits { max_responses: 16, max_bytes: 1 << 20, ttl });
    let (st, short) = (store(None), store(Some(Duration::from_millis(1))));
    let code = |v: &JsonVal| text(v.get("error").unwrap(), "code").to_string();
    let chain = |st: &ResponseStore, id: &str| call(&b, st, "POST", ROUTE, &format!(r#"{{"input":"x","previous_response_id":"{id}"}}"#));
    let (status, v) = chain(&st, "resp_nope");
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
    let expired = text(&post(&b, &short, r#"{"input":"x"}"#), "id").to_string();
    std::thread::sleep(Duration::from_millis(5));
    assert_eq!(code(&chain(&short, &expired).1), "previous_response_not_found");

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
        (r#""temperature":1e-60,"top_p":0.9"#, "top_p"),
        (r#""metadata":{"a":1}"#, "metadata"),
        (r#""stop":"x""#, "stop"),
        (r#""tools":[{"type":"web_search"}]"#, "tools[0].type"),
        (r#""tools":[{"type":"function","name":"f","defer_loading":true}]"#, "tools[0].defer_loading"),
        (r#""tools":[{"type":"function","name":"f"},{"type":"custom","name":"f"}]"#, "tools[1].name"),
        (r#""tools":[{"type":"namespace","tools":[]}]"#, "tools[0].name"),
        (r#""tools":[{"type":"namespace","name":"n"}]"#, "tools[0].tools"),
        (r#""tools":[{"type":"namespace","name":"n","tools":[{"type":"web_search"}]}]"#, "tools[0].tools[0].type"),
        (r#""tools":[{"type":"namespace","name":"n","tools":[{"type":"namespace","name":"m","tools":[]}]}]"#, "tools[0].tools[0].type"),
        (r#""tools":[{"type":"namespace","name":"n","tools":[{"type":"function","name":"f"},{"type":"custom","name":"f"}]}]"#, "tools[0].tools[1].name"),
        (r#""tools":[{"type":"function","name":"n::f"},{"type":"namespace","name":"n","tools":[{"type":"function","name":"f"}]}]"#, "tools[1].tools[0].name"),
        (r#""tools":[{"type":"namespace","name":"n","tools":[{"type":"function","name":"f"}]}],"tool_choice":{"type":"function","name":"f"}"#, "tool_choice"),
        (r#""input":[{"type":"function_call","call_id":"c","namespace":7,"name":"f","arguments":"{}"}]"#, "input[0].namespace"),
        (r#""input":[{"type":"function_call","call_id":"c","namespace":"n","name":"n::f","arguments":"{}"}]"#, "input[0].name"),
        (r#""tools":[{"type":"namespace","name":"n","tools":[{"type":"function","name":"n::"}]}]"#, "tools[0].tools[0].name"),
        (r#""tools":[{"type":"namespace","name":"n","tools":[{"type":"function","name":"n::f"}]}]"#, "tools[0].tools[0].name"),
        (r#""tools":[{"type":"namespace","name":"n","tools":[{"type":"function","name":"::f"}]}]"#, "tools[0].tools[0].name"),
        (r#""tools":[{"type":"namespace","name":"","tools":[]}]"#, "tools[0].name"),
        (r#""tools":[{"type":"namespace","name":"n::m","tools":[]}]"#, "tools[0].name"),
        (r#""tools":[{"type":"namespace","name":"n:","tools":[{"type":"function","name":"f"}]}]"#, "tools[0].name"),
        (r#""tools":[{"type":"namespace","name":"n","description":{"a":1},"tools":[]}]"#, "tools[0].description"),
        (r#""tools":[{"type":"namespace","name":"n","tools":[{"type":"function","name":"f","description":[1]}]}]"#, "tools[0].tools[0].description"),
        (r#""tools":[{"type":"namespace","name":"n","tools":[{"type":"function","name":"f"}],"tools":null}]"#, "tools[0].tools"),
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
    let b = Backend::new(&[("some words</think>and more", 1)]);
    b.runs.lock().unwrap()[0].insert(1, Err(-6));
    let st = new_store();
    let ev = events(&b, &st, r#"{"input":"hi","stream":true}"#);
    let (name, data) = ev.last().unwrap();
    assert_eq!(name, "response.failed");
    // Every item that was opened is closed and listed.
    let count = |name: &str| ev.iter().filter(|(n, _)| n == name).count();
    assert!(count("response.output_item.added") > 0);
    assert_eq!(count("response.output_item.added"), count("response.output_item.done"));
    assert_eq!(count("response.content_part.added"), count("response.content_part.done"));
    let items = output(data.get("response").unwrap());
    assert_eq!(items.len(), count("response.output_item.done"));
    assert_eq!(text(items.last().unwrap(), "status"), "incomplete");
    assert_eq!(text(data.get("response").unwrap().get("error").unwrap(), "code"), "server_error");
    assert!(st.history(text(data.get("response").unwrap(), "id")).is_none());
}

#[test]
fn a_client_can_go_on_after_an_engine_failure_in_a_call() {
    let cut = |end: &str| &CALLS[..CALLS.find(end).unwrap()];
    // In a function call, and in the custom call after a complete one.
    for (sent, done) in [(cut("</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"lines"), 2), (cut("\n\\tż"), 3)] {
        let b = Backend::new(&[(sent, 1), ("k</think>fine", 1)]);
        *b.runs.lock().unwrap()[0].last_mut().unwrap() = Err(-6);
        let st = new_store();
        let ev = events(&b, &st, &format!(r#"{{"input":"hi","stream":true,{TOOLS}}}"#));
        let (name, data) = ev.last().unwrap();
        assert_eq!(name, "response.failed");
        // The open call was announced, but is neither done nor listed.
        let items: Vec<_> = ev.iter().filter(|(n, _)| n == "response.output_item.done").map(|(_, d)| d.get("item").unwrap().clone()).collect();
        assert_eq!(ev.iter().filter(|(n, _)| n == "response.output_item.added").count(), done + 1);
        assert_eq!(items.len(), done);
        assert_eq!(raw_items(&items), raw_items(output(data.get("response").unwrap())));
        // The client keeps every item that was done and sends it again.
        let mut again = raw_items(&items);
        if done == 3 {
            again += &format!(r#",{{"type":"function_call_output","call_id":"{}","output":"x"}}"#, text(&items[2], "call_id"));
        }
        let v = post(&b, &st, &format!(r#"{{"input":[{{"role":"user","content":"hi"}},{again},{{"role":"user","content":"go on"}}],{TOOLS}}}"#));
        assert_eq!(text(&v, "status"), "completed");
    }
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

#[test]
fn tool_none_hint_is_opt_in_and_lasts_one_turn() {
    // The setting is read once per process. Exercise the real flag without affecting parallel tests.
    let Ok(value) = std::env::var("TEST_TOOL_NONE_HINT") else {
        for value in ["unset", "0", "1", "other"] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", "responses::tests::tool_none_hint_is_opt_in_and_lasts_one_turn"])
                .env("TEST_TOOL_NONE_HINT", value)
                .env_remove("DS41_HINT_TOOL_NONE");
            if value != "unset" {
                cmd.env("DS41_HINT_TOOL_NONE", value);
            }
            let out = cmd.output().unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && stdout.contains("1 passed"), "{value}: {stdout}{}", String::from_utf8_lossy(&out.stderr));
        }
        return;
    };
    let tok = tokenizer();
    let hint = crate::encoding1214::NO_TOOLS_HINT;
    for path in ["/v1/chat/completions", "/v1/messages", ROUTE] {
        let input = match path {
            ROUTE => r#""input":"Hello","store":false"#,
            _ => r#""messages":[{"role":"user","content":"Hello"}],"max_tokens":64"#,
        };
        let none = match path {
            "/v1/messages" => r#","tool_choice":{"type":"none"}"#,
            _ => r#","tool_choice":"none""#,
        };
        let tools = match path {
            "/v1/messages" => r#","tools":[{"name":"read_file","input_schema":{"type":"object"}}]"#,
            ROUTE => r#","tools":[{"type":"function","name":"read_file"}]"#,
            _ => r#","tools":[{"type":"function","function":{"name":"read_file"}}]"#,
        };
        for stream in [false, true] {
            for (choice, declared) in [("", ""), (r#","tool_choice":"auto""#, tools), (none, ""), (none, tools)] {
                let b = Backend::new(&[("a</think>Hello", 1)]);
                let body = format!(r#"{{{input},"stream":{stream}{choice}{declared}}}"#);
                let mut out = Vec::new();
                match path {
                    "/v1/messages" => crate::serve_parsed_anthropic_messages_live(&b, tok, parse_json(&body).unwrap(), None, &mut out, &|| false),
                    ROUTE => out = http(&b, &new_store(), "POST", ROUTE, &body).into_bytes(),
                    _ => crate::serve_parsed_openai_chat_live(&b, tok, parse_json(&body).unwrap(), None, &mut out, &|| false),
                }
                let reply = String::from_utf8(out).unwrap();
                assert!(reply.starts_with("HTTP/1.1 200"), "{path}: {reply}");
                let ids = b.prompt(0);
                let prompt = tok.decode(&ids);
                assert_eq!(prompt.contains("read_file"), choice != none && !declared.is_empty());
                assert_eq!(prompt.matches(hint).count(), usize::from(value == "1" && choice == none), "{path} {stream} {choice}");
                if path == "/v1/messages" {
                    let count = crate::handle_anthropic_count_tokens(tok, &body, false);
                    assert!(count.ends_with(&format!(r#"{{"input_tokens":{}}}"#, ids.len())));
                }
            }
        }
    }
    if value != "1" {
        return;
    }
    for enabled in [false, true] {
        let _schema = crate::json_schema::TestJsonSchemaGuard::set(enabled);
        let root = parse_json(r#"{"messages":[{"role":"user","content":"x"}],"tool_choice":"none","response_format":{"type":"json_object"}}"#).unwrap();
        assert!(!crate::prepare_chat(&root).unwrap().1.text.contains(hint));
    }

    // Replaying history must not accumulate hints, including after switching back to auto.
    let b = Backend::new(&[("a</think>one", 1), ("b</think>two", 1), ("c</think>three", 1), ("d", 1)]);
    let st = new_store();
    let first = post(&b, &st, r#"{"input":"x","tool_choice":"none"}"#);
    let second = post(&b, &st, &format!(r#"{{"previous_response_id":"{}","input":"y","tool_choice":"none"}}"#, text(&first, "id")));
    let last = post(&b, &st, &format!(r#"{{"previous_response_id":"{}","input":"z","tool_choice":"auto"}}"#, text(&second, "id")));
    for (i, response) in [&first, &second, &last].iter().enumerate() {
        assert_eq!(tokenizer().decode(&b.prompt(i)).matches(hint).count(), usize::from(i < 2));
        assert!(!response.to_json_string().contains(hint));
        assert_eq!(response.get("usage").unwrap().get("input_tokens").unwrap().to_json_string(), b.prompt(i).len().to_string());
    }
    let chat = r#"{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"one"},{"role":"user","content":"y"},{"role":"assistant","content":"two"},{"role":"user","content":"z"}]}"#;
    assert!(crate::handle_chat_completions(&b, tokenizer(), chat, &|| false).contains("200 OK"));
    assert_eq!(b.prompt(2), b.prompt(3));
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
        let preparing = vision::Preparing::new(&|| false, 0);
        let c = build_conversation(items.iter().collect(), 0, &r, true, &preparing).unwrap();
        c.images.iter().map(|i| i.span_tokens).collect::<Vec<_>>()
    };
    let sorted = spans(&[call("a"), call("b"), out("a", SMALL), out("b", &big)]);
    assert_ne!(sorted[0], sorted[1]);
    assert_eq!(sorted, spans(&[call("a"), call("b"), out("b", &big), out("a", SMALL)]));
    // A new image that comes first but stands behind 27 old ones of full HD in the prompt keeps its pixels.
    let cache = crate::vision_cache::global();
    cache.activate(b"test-weights");
    let grid = crate::vision_cache::Grid { n_vit_h: 69, n_vit_w: 122, n_llm_h: 23, n_llm_w: 41, span_tokens: 968 };
    let old: Vec<_> = (0..27).map(|i| {
        let raw = format!("an old output {i}").into_bytes();
        cache.admit(cache.source_id(&raw), grid, None);
        out("a", &format!("data:image/png;base64,{}", crate::tests::to_base64(&raw)))
    }).collect();
    let items: Vec<_> = [call("a"), call("b"), out("b", SMALL)].into_iter().chain(old).collect();
    let preparing = vision::Preparing::new(&|| false, 0);
    let c = build_conversation(items.iter().collect(), 0, &r, true, &preparing).unwrap();
    assert_eq!(c.images.iter().map(|i| i.held_bytes() > 0).collect::<Vec<_>>(), [vec![false], vec![true; 27]].concat());
    let bad = [call("a"), out("a", SMALL), call("b"), out("b", "data:image/png;base64,AAAA")];
    let err = build_conversation(bad.iter().collect(), 0, &r, true, &preparing).err().unwrap();
    assert!(err.starts_with("HTTP/1.1 400 ") && err.contains("input[3].output[0]"), "{err}");
    let items = [call("a"), out("a", SMALL)];
    let gone = build_conversation(items.iter().collect(), 0, &r, true, &vision::Preparing::new(&|| true, 0)).err().unwrap();
    assert!(gone.contains("client disconnected"), "{gone}");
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
fn an_engine_without_grammar_masks_refuses_a_schema_and_names_the_settings() {
    let _on_guard = crate::json_schema::TestJsonSchemaGuard::set(true);
    let (backend, tok) = (Backend::new(&[("fine", 1)]), BpeTokenizer1214::builtin_fallback());
    let chat = r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":8,"response_format":{"type":"json_object"}}"#;
    let body = r#"{"input":"x","max_output_tokens":8,"text":{"format":{"type":"json_object"}}}"#;
    let req = format!("POST {ROUTE} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{body}", body.len());
    let mut raw = Vec::new();
    assert!(serve(&backend, &tok, &new_store(), true, req, &mut raw, &|| false).is_none());
    for resp in [crate::handle_chat_completions(&backend, &tok, chat, &|| false), String::from_utf8(raw).unwrap()] {
        assert!(resp.starts_with("HTTP/1.1 400 Bad Request"), "{resp}");
        assert!(resp.contains("If DS41_BATCH_INVARIANT_EXACT and DS41_TC_DECODE_GEMV are both 0"), "{resp}");
    }
    assert!(backend.prompts.lock().unwrap().is_empty(), "nothing may reach the engine");
    let plain = r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":8}"#;
    let resp = crate::handle_chat_completions(&backend, &tok, plain, &|| false);
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "no schema, no refusal: {resp}");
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
                held: Mutex::default(),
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

/// While it waits, and while the answer runs, a request holds its long tools once, as the answer shows them, and its input
/// only if that is going to be stored.
#[test]
fn a_waiting_request_holds_its_tools_once() {
    const MIB: usize = 1 << 20;
    /// The length of every write, and `held()` meanwhile.
    struct Writes(Vec<u8>, Vec<(usize, isize)>);
    impl Write for Writes {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.1.push((bytes.len(), held()));
            self.0.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let (long, st) = ("d".repeat(8 * MIB), ResponseStore::new(StoreLimits { max_responses: 4, max_bytes: 64 * MIB, ttl: None }));
    for (stream, stored) in [(false, false), (false, true), (true, false), (true, true)] {
        let b = Backend::new(&[("Hm.</think>One and two and three and four.", 1)]);
        // `note` does not get into the prompt, so the short context of the test is enough.
        let req = format!(
            "POST {ROUTE} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n{{\"stream\":{stream},\"store\":{stored},\"tool_choice\":\"none\",\
             \"tools\":[{{\"type\":\"function\",\"name\":\"f\",\"description\":\"{long}\"}}],\
             \"input\":[{{\"role\":\"user\",\"content\":\"Hi\",\"note\":\"{}\"}}]}}",
            &long[..4 * MIB]
        );
        let mut out = Writes(Vec::with_capacity(64 * MIB), Vec::with_capacity(1000));
        let before = held() - req.capacity() as isize; // `serve` takes the request
        assert!(serve(&b, tokenizer(), &st, false, req, &mut out, &|| false).is_none());
        let mib = |held: isize| (held - before) as f64 / MIB as f64;
        let kept = if stored { 12.0 } else { 8.0 };
        let waiting = mib(b.held.lock().unwrap()[0]);
        assert!((kept..kept + 0.5).contains(&waiting), "stream={stream} store={stored}: {waiting} MiB");
        let tokens: Vec<f64> = out.1.iter().filter(|w| w.0 < MIB).map(|w| mib(w.1)).collect();
        assert_eq!(tokens.is_empty(), !stream);
        assert!(tokens.iter().all(|m| (kept..kept + 0.5).contains(m)), "stream={stream} store={stored}: {tokens:?} MiB");
        // The first events have them once more, in a buffer that may have room for twice as much.
        let first: Vec<f64> = out.1.iter().take(2).filter(|w| stream && w.0 > MIB).map(|w| mib(w.1)).collect();
        assert!(first.len() == if stream { 2 } else { 0 } && first.iter().all(|m| *m < kept + 16.5), "{first:?} MiB");
        // The client gets the same answer as before, with the tools.
        let answer = String::from_utf8(out.0).unwrap();
        assert_eq!(answer.matches(&long).count(), if stream { 3 } else { 1 });
        assert!(answer.contains("One and two and three and four.") && answer.contains(&format!("\"store\":{stored},")));
        let id = answer.split("\"resp_").nth(1).and_then(|s| s.split('"').next()).unwrap();
        let items = st.history(&format!("resp_{id}")).map(|h| h.items().len());
        assert_eq!(items, stored.then_some(3)); // the input, the reasoning, the message
        if stored {
            // A client that reads the stored response gets it from the store, not from a copy.
            let mut out = Writes(Vec::with_capacity(16 * MIB), Vec::with_capacity(10));
            let before = held();
            let req = format!("GET {ROUTE}/resp_{id} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
            assert!(serve(&b, tokenizer(), &st, false, req, &mut out, &|| false).is_none());
            assert!(out.1.iter().all(|w| w.1 - before < MIB as isize / 2), "{:?}", out.1);
            let (head, body) = std::str::from_utf8(&out.0).unwrap().split_once("\r\n\r\n").unwrap();
            assert!(head.starts_with("HTTP/1.1 200 OK\r\n") && head.contains(&format!("\r\nContent-Length: {}\r\n", body.len())), "{head}");
            assert!(body.len() > 8 * MIB && parse_json(body).is_ok());
        }
    }
}

#[test]
fn a_waiting_request_counts_its_input_for_the_store() {
    let parts = vec![r#"{"type":"input_text","text":"ab"}"#; 1000].join(",");
    let held = |store: bool| {
        crate::waitlist::set_client(Default::default());
        let b = Backend::new(&[("a", 1)]);
        post(&b, &new_store(), &format!(r#"{{"store":{store},"input":[{{"role":"user","content":[{parts}]}}]}}"#));
        crate::waitlist::client().bytes
    };
    // Two fields and their names for each part.
    assert!(held(true) > held(false) + 1000 * 2 * size_of::<(String, JsonVal)>());
}

/// Half a character, an ignored end token, `</think>`: where the budget ended the thinking, the half is not shown.
#[test]
fn half_a_character_before_the_end_by_a_budget() {
    let half = &tokenizer().encode_literal_bpe("🚀")[..2];
    // The second </think> ends nothing: the half before it is a part of the answer.
    let ids = [half, &[crate::EOS_TOKEN_ID], &encode("</think>ok"), half, &encode("</think>")].concat();
    for (budget, want) in [("null", "\u{FFFD}"), ("4", "\u{FFFD}"), ("3", ""), ("2", "")] {
        let b = Backend::new(&[("", 1)]);
        let mut runs = b.runs.lock().unwrap();
        let steps: Vec<_> = ids.iter().map(|&token_id| ffi::Ds41StepToken { token_id, ..Default::default() }).collect();
        runs[0].insert(0, Ok(StepBatch::from_slice(&steps)));
        drop(runs);
        let ev = events(&b, &new_store(), &format!(r#"{{"input":"x","stream":true,"thinking_token_budget":{budget}}}"#));
        assert_eq!(joined(&ev, "response.reasoning_text.delta"), want, "{budget}");
        assert!(joined(&ev, "response.output_text.delta").starts_with("ok\u{FFFD}"), "{budget}");
    }
}

#[test]
fn json_in_the_arguments_of_a_large_request_is_counted() {
    let call = format!(r#"{{"type":"function_call","call_id":"c","name":"f","arguments":"{{\"a\":[{}0]}}"}},{{"type":"function_call_output","call_id":"c","output":"x"}}"#, "0,".repeat(300_000));
    let body = format!(r#"{{"input":[{call},{}]}}"#, call.replace(r#""c""#, r#""d""#));
    let _alone = crate::limits::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for large in [false, true] {
        assert!(!large || crate::limits::reserve_large(33 << 20).is_ok());
        let answer = http(&Backend::new(&[("a", 1)]), &new_store(), "POST", ROUTE, &body);
        crate::limits::release_large();
        assert_eq!(large, answer.contains(" 400 ") && answer.contains("more than 500000 values"), "{}", &answer[..answer.len().min(300)]);
    }
    // But not those of the conversation behind it: this request brings as many as it may.
    let (b, st) = (Backend::new(&[("a", 1), ("b", 1)]), new_store());
    let first = post(&b, &st, r#"{"input":[{"type":"function_call","call_id":"c","name":"f","arguments":"{\"a\":1}"},{"type":"function_call_output","call_id":"c","output":"x"}]}"#);
    let zeros = "0,".repeat(crate::limits::MAX_VALUES - 5);
    assert!(crate::limits::reserve_large(33 << 20).is_ok());
    let answer = http(&b, &st, "POST", ROUTE, &format!(r#"{{"previous_response_id":"{}","input":"b","client_metadata":[{zeros}0]}}"#, text(&first, "id")));
    crate::limits::release_large();
    assert!(answer.contains(" 200 "), "{:.300}", answer);
}

#[test]
fn submit_error_retry_after_distinguishes_oom_floor_from_busy() {
    let oom = super::submit_error(crate::ffi::DS41_ERR_OOM_FLOOR);
    assert!(oom.starts_with("HTTP/1.1 503 Service Unavailable"), "{oom}");
    assert!(oom.contains("\r\nRetry-After: 60\r\n"), "{oom}");
    assert!(oom.contains("try again in a minute"), "{oom}");

    let busy = super::submit_error(crate::ffi::DS41_ERR_ADMISSION);
    assert!(busy.starts_with("HTTP/1.1 503 Service Unavailable"), "{busy}");
    assert!(busy.contains("\r\nRetry-After: 5\r\n"), "{busy}");
    assert!(!busy.contains("try again in a minute"), "{busy}");
}

#[test]
fn tool_recall_replays_original_dsml_order_on_responses_api_and_misses_on_mutation() {
    let emitted = "plan</think>\n\n<｜DSML｜ calls>\n\
        <｜DSML｜ invoke name=\"search\">\n\
        <｜DSML｜ parameter name=\"z_query\" string=\"true\">rust</｜DSML｜ parameter>\n\
        <｜DSML｜ parameter name=\"limit\" string=\"false\">10.0</｜DSML｜ parameter>\n\
        <｜DSML｜ parameter name=\"a_scope\" string=\"true\">src</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n\
        </｜DSML｜ calls>";
    let (b, st) = (Backend::new(&[(emitted, 1), ("done", 1), ("mutated", 1)]), new_store());
    let tools = r#"[{"type":"function","name":"search","parameters":{"type":"object"}}]"#;
    let first = post(&b, &st, &format!(r#"{{"input":"find","tools":{tools}}}"#));
    let call_item = first.get("output").and_then(JsonVal::as_arr).unwrap().iter()
        .find(|i| text(i, "type") == "function_call")
        .expect("function_call output item");
    let call_id = text(call_item, "call_id").to_string();

    // Turn 2: client resends the function_call with alphabetized JSON keys and `10` instead of `10.0`.
    let turn2 = format!(
        r#"{{"tools":{tools},"input":[
            {{"role":"user","content":"find"}},
            {{"type":"function_call","call_id":"{call_id}","name":"search","arguments":"{{\"a_scope\":\"src\",\"limit\":10,\"z_query\":\"rust\"}}"}},
            {{"type":"function_call_output","call_id":"{call_id}","output":"ok"}}
        ]}}"#
    );
    let _ = post(&b, &st, &turn2);
    let prompt2 = tokenizer().decode(&b.prompt(1));
    let pos_z = prompt2.find(r#"name="z_query" string="true">rust"#).expect("z_query preserved");
    let pos_limit = prompt2.find(r#"name="limit" string="false">10.0"#).expect("limit raw 10.0 preserved");
    let pos_a = prompt2.find(r#"name="a_scope" string="true">src"#).expect("a_scope preserved");
    assert!(pos_z < pos_limit && pos_limit < pos_a, "original DSML parameter order must be replayed:\n{prompt2}");

    // Turn 3: client mutates an argument value -> MUST miss cleanly and send client's new value.
    let turn3 = format!(
        r#"{{"tools":{tools},"input":[
            {{"role":"user","content":"find"}},
            {{"type":"function_call","call_id":"{call_id}","name":"search","arguments":"{{\"a_scope\":\"tests\",\"limit\":10,\"z_query\":\"rust\"}}"}},
            {{"type":"function_call_output","call_id":"{call_id}","output":"ok"}}
        ]}}"#
    );
    let _ = post(&b, &st, &turn3);
    let prompt3 = tokenizer().decode(&b.prompt(2));
    assert!(prompt3.contains(r#"name="a_scope" string="true">tests"#), "mutated arg must never replay stale value:\n{prompt3}");
    let p3_a = prompt3.find(r#"name="a_scope""#).unwrap();
    let p3_z = prompt3.find(r#"name="z_query""#).unwrap();
    assert!(p3_a < p3_z, "cache miss must keep client's argument order:\n{prompt3}");
}
