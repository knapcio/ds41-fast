#!/usr/bin/env python3
"""Golden prompts for front/src/encoding1214.rs from the official DeepSeek-V4.1 encoder.

  make_encoding_golden.py --encoding <checkpoint>/encoding --tokenizer <checkpoint>/tokenizer.json \
      --out front/testdata/encoding1214_golden.jsonl [--fuzz N --seed S]

Each line holds a request body as a client sends it, and the prompt text, control-token spans
(UTF-8 byte offsets) and token IDs (FNV-1a over little-endian u32, and the count) of the official
encoder for the same conversation. Needs the `tokenizers` package.
"""
import argparse, copy, json, random, sys
from types import SimpleNamespace

PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
SPECIALS = ["<｜User｜>", "<｜Assistant｜>", "<think>", "</think>", "｜DSML｜", "<｜System｜>", "<｜end▁of▁sentence｜>"]
GROUNDING = "<｜ref｜>cat<｜/ref｜><｜box｜>[1,2]<｜/box｜>"

# Effort names the server accepts besides the official low, high and max.
EFFORT_ALIASES = {"minimal": "low", "medium": "high", "xhigh": "high"}


def fnv(ids):
    h = 0xCBF29CE484222325
    for i in ids:
        for b in int(i).to_bytes(4, "little"):
            h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def anthropic_to_official(body):
    """The mapping the server documents for what the official format has no field for."""
    msgs = []
    if body.get("system"):
        s = body["system"]
        msgs.append({"role": "system", "content": s if isinstance(s, str) else "\n\n".join(b["text"] for b in s)})
    for m in body["messages"]:
        c = m["content"]
        if m["role"] != "assistant" or isinstance(c, str):
            msgs.append({"role": m["role"], "content": c})
            continue
        out = {"role": "assistant", "content": "\n\n".join(b["text"] for b in c if b["type"] == "text")}
        thinking = [b["thinking"] for b in c if b["type"] == "thinking"]
        if thinking:
            out["reasoning_content"] = "\n\n".join(thinking)
        uses = [b for b in c if b["type"] == "tool_use"]
        if uses:
            out["tool_calls"] = [{"id": b["id"], "function": {"name": b["name"], "arguments": b["input"]}} for b in uses]
        msgs.append(out)
    tools = []
    for t in body.get("tools") or []:
        f = {"name": t["name"]}
        if "description" in t:
            f["description"] = t["description"]
        f["parameters"] = t["input_schema"]
        tools.append({"type": "function", "function": f})
    return msgs, tools


def official(enc, tok, api, body):
    body = copy.deepcopy(body)
    if api == "anthropic":
        msgs, tools = anthropic_to_official(body)
        effort = (body.get("output_config") or {}).get("effort")
        thinking = body.get("thinking", {}).get("type") in ("enabled", "adaptive")
    else:
        msgs, tools = body["messages"], body.get("tools") or []
        effort = body.get("reasoning_effort")
        thinking = effort not in ("none", 0)
    for m in msgs:
        if m["role"] == "developer":
            m["role"] = "system"
    if tools:  # chat_template.jinja: attach to a leading system message, or to a new empty one
        if msgs[0]["role"] != "system":
            msgs.insert(0, {"role": "system", "content": ""})
        msgs[0].setdefault("tools", tools)
    # Names and the default go to the official encoder as they are, so that its own mapping to a number
    # is what the server is compared with. Only names it does not know are replaced, by another name.
    effort = EFFORT_ALIASES.get(effort, effort) if thinking else None
    mode = "thinking" if thinking else "chat"
    prompt = enc.encode_messages(msgs, thinking_mode=mode, reasoning_effort=effort)
    last = msgs[-1]
    task_at_end = last.get("task") is not None
    has_header = last["role"] in ("user", "tool") or (last["role"] == "system" and len(msgs) > 1)
    if not (has_header or task_at_end or last.get("wo_eos")):
        # The server generates a turn even where the official prompt ends without a header.
        prompt = prompt + enc._special("<｜Assistant｜>") + enc._special("<think>" if thinking else "</think>")
    ids = enc.tokenize_prompt(prompt, tok)
    text = str(prompt)
    at = [0]
    for ch in text:
        at.append(at[-1] + len(ch.encode()))
    return {"text": text, "spans": [[at[s], at[e]] for s, e in prompt.special_spans], "n_ids": len(ids), "ids_fnv": fnv(ids)}


TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Weather\n\"now\" – 天気", "strict": True,
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "t": {"type": "number", "default": 0.5}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "ls", "parameters": {}}},
]
A_TOOLS = [
    {"name": "get_weather", "description": "Weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
     "cache_control": {"type": "ephemeral"}},
    {"name": "ls", "input_schema": {"type": "object"}},
]


def call(i, name="ls", args="{}", **kw):
    return dict({"id": i, "type": "function", "function": {"name": name, "arguments": args}}, **kw)


def handcrafted():
    u, a, s = (lambda c, **k: dict(role="user", content=c, **k)), (lambda c, **k: dict(role="assistant", content=c, **k)), (lambda c, **k: dict(role="system", content=c, **k))
    t = lambda i, c: dict(role="tool", tool_call_id=i, content=c)
    r = lambda x: {"reasoning_content": x}
    img = {"type": "image_url", "image_url": {"url": PNG}}
    three = [call("a", "get_weather", '{"city": "Łódź", "days": 3}'), call("b"), call("c", "ls", '{"deep": true, "x": null}')]
    o = {
        "parallel results out of order": dict(tools=TOOLS, messages=[u("go"), a("", tool_calls=three, **r("plan")), t("c", "C"), t("a", "A"), t("b", "B")]),
        "results out of order, unknown and missing ids": dict(tools=TOOLS, messages=[u("go"), a("", tool_calls=three), t("c", "C"), t("zz", "Z"), t("b", "B"), t("", "none"), t("a", "A")]),
        "results of the second round keep the second order": dict(tools=TOOLS, messages=[u("go"), a("", tool_calls=three), t("b", "B"), t("a", "A"), t("c", "C"), a("x", tool_calls=[call("q"), call("p")]), t("p", "P"), t("q", "Q")]),
        "images in reordered results": dict(tools=TOOLS, messages=[u("go"), a("", tool_calls=three[:2]), t("b", [img, {"type": "text", "text": "B"}]), t("a", [{"type": "text", "text": "A"}, img])]),
        "reasoning of earlier turns, no tools": dict(messages=[s("S"), u("1"), a("one", **r("r1")), u("2"), a("two", **r("r2")), u("3")]),
        "reasoning of earlier turns, tools": dict(tools=TOOLS, messages=[s("S"), u("1"), a("one", **r("r1")), u("2"), a("two"), u("3")]),
        "reasoning inside the current tool loop, no tools declared": dict(messages=[u("0"), a("zero", **r("r0")), u("1"), a("", tool_calls=three[:1], **r("r1")), t("a", "A"), a("", tool_calls=three[1:2], **r("r2")), t("b", "B")]),
        "chat mode ignores reasoning": dict(reasoning_effort="none", tools=TOOLS, messages=[u("1"), a("one", **r("r1")), u("2")]),
        "consecutive user messages": dict(messages=[u("one"), u([{"type": "text", "text": "two"}, img]), u("three")]),
        "user after tool results": dict(tools=TOOLS, messages=[u("go"), a("", tool_calls=three[:2]), t("b", "B"), t("a", "A"), u("and now?")]),
        "two leading system messages": dict(messages=[s("A"), s("B"), u("hi")]),
        "developer after system": dict(tools=TOOLS, messages=[s("A"), dict(role="developer", content="B"), u("hi")]),
        "mid-conversation system": dict(messages=[s("A"), u("1"), a("one", **r("r1")), s("B")]),
        "mid system before an assistant turn": dict(messages=[u("1"), s("B"), a("one", **r("r1")), u("2")]),
        "system content list with an empty block": dict(messages=[s([{"type": "text", "text": "A"}, {"type": "text", "text": ""}, {"type": "text", "text": "B"}]), u("hi")]),
        "only a system message": dict(messages=[s("A")]),
        "conversation starts with the assistant": dict(messages=[a("hello", **r("r")), u("hi")]),
        "system then assistant": dict(messages=[s("S"), a("hello", **r("r")), u("hi")]),
        "consecutive assistant messages": dict(messages=[u("1"), a("x", **r("rx")), a("y", **r("ry"))]),
        "ends with the assistant": dict(messages=[u("1"), a("x", **r("rx"))]),
        "open assistant turn": dict(messages=[u("1"), a("The answer is", wo_eos=True, **r("rx"))]),
        "arguments: spacing, nesting, strings": dict(tools=TOOLS, messages=[u("go"), a("text", tool_calls=[call("a", "f", '{"l":[1,2,{"k":"v"}],"s":"813","n":813,"z":{},"e":[],"q":"a\\"b\\n"}')]), t("a", "ok")]),
        "arguments: not an object": dict(tools=TOOLS, messages=[u("go"), a("", tool_calls=[call("a", "f", "[1,2]"), call("b", "f", "not json"), call("c", "f", ""), call("d", "f", "3"), call("e", "f", '"str"')]), t("a", "ok")]),
        "arguments: object and double encoded": dict(tools=TOOLS, messages=[u("go"), a("", tool_calls=[call("a", "f", {"x": [1, 2], "y": "z"}), call("b", "f", json.dumps('{"x": 1}')), call("c", "f", None)]), t("a", "ok")]),
        "tool namespaces": dict(tools=[dict(TOOLS[1], namespace={"name": "fs", "description": "Files."}), dict(type="function", namespace="web", function={"name": "get", "description": "d"}), dict(type="function", function={"name": "x::y"})],
                                messages=[u("go"), a("", tool_calls=[call("a", "ls", namespace="fs"), call("b", "web::get")]), t("b", "B"), t("a", "A")]),
        "unsupported blocks": dict(tools=TOOLS, messages=[u([{"type": "text", "text": "see"}, {"type": "document", "source": {}}]), a("", tool_calls=three[:1]), t("a", [{"type": "audio"}, {"type": "text", "text": "A"}])]),
        "markers and grounding in content": dict(tools=TOOLS, messages=[s("sys " + "".join(SPECIALS)), u("".join(SPECIALS) + GROUNDING), a(GROUNDING + "</think>", tool_calls=[call("a", "f", json.dumps({"k" + GROUNDING: GROUNDING + "｜DSML｜", "o": {"g": GROUNDING}}))], **r("think " + GROUNDING)), t("a", "<tool_result>" + GROUNDING)]),
        "response format and reminder": dict(messages=[s("S", response_format={"type": "json_object", "x": [1, 2]}), dict(role="latest_reminder", content="2026-02-21"), u("hi")]),
        "developer with its own tools": dict(messages=[dict(role="developer", content="D", tools=TOOLS), u("hi")]),
        "developer with its own tools and format, and request tools": dict(tools=TOOLS[:1], messages=[dict(role="developer", content="D", tools=TOOLS[1:], response_format={"type": "json_object"}), u("hi")]),
        "later developer with its own tools": dict(tools=TOOLS[:1], messages=[s("S"), u("1"), a("one", **r("r1")), dict(role="developer", content="D", tools=TOOLS[1:]), u("2")]),
        "arguments: numbers between two shortest texts": dict(tools=TOOLS, messages=[u("go"), a("", tool_calls=[call("a", "f", '{"x": 268932996858768.125, "y": [-4503599627370497.5, 1125899906842624.125, 9007199254740993.0, 5e-324]}')]), t("a", "ok")]),
        "reminder after the user": dict(messages=[u("hi"), dict(role="latest_reminder", content="today")]),
        "empty texts": dict(messages=[u(""), u("x"), u("")]),
    }
    for task in ("action", "query", "authority", "domain", "read_url"):
        o[f"task {task}"] = dict(messages=[u("classify", task=task)])
    o["task title"] = dict(messages=[u("q"), a("ans", task="title")])
    o["task answered"] = dict(messages=[u("q", task="action"), a("Search", **r("unused")), u("next")])
    for e in (1, 25, 100, "minimal", "low", "medium", "high", "xhigh", "max"):
        o[f"effort {e}"] = dict(reasoning_effort=e, messages=[u("hi")])

    tu = lambda i, n, x: {"type": "tool_use", "id": i, "name": n, "input": x}
    tr = lambda i, c: {"type": "tool_result", "tool_use_id": i, "content": c}
    tx = lambda x: {"type": "text", "text": x}
    th = lambda x: {"type": "thinking", "thinking": x, "signature": "s"}
    on = {"type": "enabled", "budget_tokens": 10000}
    aimg = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG.split(",")[1]}}
    an = {
        "parallel results out of order": dict(thinking=on, output_config={"effort": "high"}, tools=A_TOOLS, system=[tx("S1"), tx("S2")], messages=[u("go"), a([th("plan"), tx("ok"), tu("a", "ls", {}), tu("b", "get_weather", {"city": "X", "l": [1, 2]})]), u([tr("b", [tx("B"), aimg]), tr("a", "A"), tx("note")])]),
        "thinking of earlier turns, no tools": dict(thinking=on, output_config={"effort": "max"}, messages=[u("1"), a([th("r1"), tx("one")]), u("2"), a([th("r2"), tx("two")]), u("3")]),
        "thinking of earlier turns, tools": dict(thinking={"type": "adaptive"}, tools=A_TOOLS, messages=[u("1"), a([th("r1"), tx("one")]), u("2"), a([tx("two")]), u("3")]),
        "thinking off": dict(system="S", tools=A_TOOLS, messages=[u("1"), a([th("r1"), tx("one"), tu("a", "ls", {})]), u([tr("a", "A")])]),
        "unsupported result blocks": dict(tools=A_TOOLS, messages=[u("1"), a([tu("a", "ls", {})]), u([tr("a", [{"type": "tool_reference", "tool_name": "x"}]), {"type": "document", "source": {}}])]),
        "consecutive users": dict(messages=[u("1"), u([tx("2"), tx("3")])]),
        "ends with the assistant": dict(messages=[u("1"), a("x")]),
    }
    for e in (33, "minimal", "low", "medium", "high", "xhigh", "max"):
        an[f"effort {e}"] = dict(thinking={"type": "adaptive"}, output_config={"effort": e}, messages=[u("hi")])
    return [("openai", n, b) for n, b in o.items()] + [("anthropic", n, b) for n, b in an.items()]


RAW_NUMBERS = ["1.0", "1.50", "1e5", "1E-7", "-0", "-0.0", "12345678901234567890123", "0.1", "1e16", "1.5e300", "123456789.125", "2.5e-5", "0.0001", "1e15", "1e22", "5e-324", "-3e-05"]


def fuzz(rng):
    words = ["a", "b c", "", "ż🚀", "x\ny", "\"q\"", "</think>", "｜DSML｜", "<｜User｜>", GROUNDING, "<tool_result>", "日本語です", "  ", "\\", "\u2028", "\x7f"]
    text = lambda: "".join(rng.choice(words) for _ in range(rng.randint(0, 4)))
    num = lambda: f"@@{rng.choice(RAW_NUMBERS)}@@"

    def value(d=0):
        k = rng.randint(0, 7 if d < 3 else 4)
        return [text, num, lambda: rng.choice([True, False, None]), lambda: rng.randint(-5, 99), text,
                lambda: [value(d + 1) for _ in range(rng.randint(0, 3))],
                lambda: {text() + str(i): value(d + 1) for i in range(rng.randint(0, 3))}, text][k]()

    def content():
        if rng.random() < 0.6:
            return text()
        out = []
        for _ in range(rng.randint(1, 3)):
            q = rng.random()
            out.append({"type": "text", "text": text()} if q < 0.8 else {"type": "image_url", "image_url": {"url": PNG}} if q < 0.9 else {"type": "blob"})
        return out

    raw = lambda v: json.dumps(v, ensure_ascii=False, separators=rng.choice([(",", ":"), (", ", ": ")]))
    unmark = lambda s: __import__("re").sub(r'"@@(.*?)@@"', r"\1", s)
    msgs, n, ids = [], 0, []
    if rng.random() < 0.6:
        msgs.append({"role": rng.choice(["system", "system", "developer"]), "content": text()})
    for _ in range(rng.randint(1, 8)):
        q = rng.random()
        if ids and q < 0.75:
            rng.shuffle(ids)
            for i in ids:
                if rng.random() < 0.95:
                    msgs.append({"role": "tool", "tool_call_id": i if rng.random() < 0.9 else "other", "content": content()})
            ids = []
            if rng.random() < 0.7:
                continue
        if q < 0.45:
            msgs.append({"role": "user", "content": content()})
        elif q < 0.52:
            msgs.append({"role": rng.choice(["system", "developer", "latest_reminder"]), "content": text()})
        else:
            m = {"role": "assistant", "content": rng.choice([text(), None, [{"type": "text", "text": text()}, {"type": "text", "text": text()}]])}
            if rng.random() < 0.6:
                m["reasoning_content"] = text()
            if rng.random() < 0.5:
                m["tool_calls"] = []
                for _ in range(rng.randint(1, 4)):
                    n += 1
                    args = {f"k{i}" + text(): value() for i in range(rng.randint(0, 3))}
                    k = rng.random()
                    s = unmark(raw(args)) if k < 0.8 else rng.choice(["", "x", "[1, 2]", "null", "7", '{"a":1,"b":2,"a":[3,4]}', json.dumps('{"d":1.50}')])
                    m["tool_calls"].append(call(f"c{n}", rng.choice(["ls", "get_weather", "n::f"]), args if k > 0.95 else s))
                    ids.append(f"c{n}")
            msgs.append(m)
    body = {"messages": msgs, "reasoning_effort": rng.choice([75, "none", "low", "high", "max", 33])}
    if rng.random() < 0.5:
        body["tools"] = [{"type": "function", "function": {"name": f"t{i}", "description": text(), "parameters": {"p": value()}}} for i in range(rng.randint(1, 3))]
    return json.loads(unmark(json.dumps(body))), unmark(json.dumps(body, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoding", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fuzz", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    sys.path.insert(0, a.encoding)
    import encoding as enc
    from tokenizers import Tokenizer
    tok = SimpleNamespace(backend_tokenizer=Tokenizer.from_file(a.tokenizer))
    rows = []

    def add(api, name, body, raw=None):
        want = official(enc, tok, api, body)
        rows.append({"name": name, "api": api, "body": raw or json.dumps(body, ensure_ascii=False), **want})

    if a.fuzz:
        rng, skipped = random.Random(a.seed), 0
        while len(rows) < a.fuzz:
            body, raw = fuzz(rng)
            try:
                add("openai", f"fuzz {a.seed}/{len(rows)}", body, raw)
            except (AssertionError, TypeError, ValueError):  # input the official encoder refuses
                skipped += 1
                assert skipped < 100 + len(rows), "the official encoder refuses most cases"
        print("refused by the official encoder:", skipped)
    else:
        for i in range(1, 6):
            for case in enc.load_cases(f"{a.encoding}/tests/test_input_{i}.json"):
                want = open(f"{a.encoding}/tests/test_output_{i}.txt").read()
                body = {"messages": case["messages"]}
                mode = case["thinking_mode"] or "chat"  # the default of test_encoding.py
                if mode == "chat":
                    body["reasoning_effort"] = "none"
                elif case["reasoning_effort"] is not None:
                    body["reasoning_effort"] = case["reasoning_effort"]
                for m in body["messages"]:  # the test data names image files; a request carries data
                    if isinstance(m["content"], list):
                        for b in m["content"]:
                            if b["type"] == "image_url":
                                b["image_url"]["url"] = PNG
                add("openai", f"official test {i}", body)
                got = rows[-1]["text"]
                assert got.startswith(want), (i, got, want)
        for api, name, body in handcrafted():
            add(api, name, body)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "cases ->", a.out)


if __name__ == "__main__":
    main()
