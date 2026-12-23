#!/usr/bin/env python3
"""Time to first token of short cold prompts and of cached replays, with enough samples to see jitter.

  python3 scripts/ttft_probe.py --base-url http://127.0.0.1:8199 --label new --out new.json

Each prompt is a token-ID array for /v1/completions (temperature 0, 8 tokens, streamed); the time runs
from the request to the first non-empty text. A new cache_salt makes a prompt cold; the same salt
replays it. Run it once per server start and compare the medians and the maxima. Standard library only.
"""
import argparse
import http.client
import json
import time
import urllib.parse
import uuid

UNIT = "The quick brown fox jumps over the lazy dog while the band plays a slow waltz near the old harbour.\n"


def post(url, path, body, timeout):
    conn_type = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = conn_type(url.hostname, url.port, timeout=timeout)
    data = json.dumps(body).encode()
    start = time.perf_counter()
    conn.request("POST", url.path.rstrip("/") + path, data, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise SystemExit(f"{path}: HTTP {resp.status}: {resp.read(400).decode(errors='replace')}")
    return conn, resp, start


def tokenize(url, model, text, timeout):
    conn, resp, _ = post(url, "/tokenize", {"model": model, "prompt": text, "add_special_tokens": False}, timeout)
    tokens = json.loads(resp.read())["tokens"]
    conn.close()
    return tokens


def first_token(url, model, tokens, salt, timeout):
    body = {"model": model, "prompt": tokens, "max_tokens": 8, "temperature": 0, "stream": True,
            "ignore_eos": True, "cache_salt": salt, "stream_options": {"include_usage": True}}
    conn, resp, start = post(url, "/v1/completions", body, timeout)
    ttft, text, cached = None, "", None
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        event = json.loads(line[5:])
        if "error" in event:
            raise SystemExit(f"server error: {event['error']}")
        for choice in event.get("choices") or []:
            if choice.get("text"):
                ttft = ttft if ttft is not None else time.perf_counter() - start
                text += choice["text"]
        if event.get("usage"):
            cached = (event["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    conn.close()
    if ttft is None:
        raise SystemExit("no text in the reply")
    return ttft * 1000.0, text, cached


def stats(ms):
    s = sorted(ms)
    return {"n": len(s), "min": s[0], "p50": s[len(s) // 2], "p90": s[min(len(s) - 1, len(s) * 9 // 10)], "max": s[-1]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--label", default="run")
    ap.add_argument("--model", default="")
    ap.add_argument("--cold", default="100,250,500,1000", help="prompt lengths measured cold")
    ap.add_argument("--warm", default="8192,32768,131072,262144", help="prompt lengths measured as cached replays")
    ap.add_argument("--cold-runs", type=int, default=15)
    ap.add_argument("--warm-runs", type=int, default=30)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--out", help="JSON file with every sample")
    a = ap.parse_args()
    url = urllib.parse.urlsplit(a.base_url)
    unit = tokenize(url, a.model, UNIT, a.timeout)
    result = {"label": a.label, "cold": {}, "warm": {}}
    print(f"{a.label:10} {'tokens':>8} {'n':>3} {'min':>8} {'p50':>8} {'p90':>8} {'max':>8}  ms", flush=True)

    def prompt(n):  # a fresh first line, so that prompts of different lengths share no prefix
        head = tokenize(url, a.model, f"Request {uuid.uuid4()}.\n", a.timeout)
        return (head + unit * (n // len(unit) + 1))[:n]

    def report(kind, n, ms, extra=""):
        s = stats(ms)
        result[kind][n] = {**s, "ms": ms}
        print(f"{kind:10} {n:8} {s['n']:3} {s['min']:8.1f} {s['p50']:8.1f} {s['p90']:8.1f} {s['max']:8.1f}{extra}", flush=True)

    for n in [int(x) for x in a.cold.split(",") if x]:
        first_token(url, a.model, prompt(n), uuid.uuid4().hex, a.timeout)  # not counted
        report("cold", n, [first_token(url, a.model, prompt(n), uuid.uuid4().hex, a.timeout)[0] for _ in range(a.cold_runs)])
    for n in [int(x) for x in a.warm.split(",") if x]:
        tokens, salt = prompt(n), uuid.uuid4().hex
        _, want, _ = first_token(url, a.model, tokens, salt, a.timeout)
        ms, misses, differ = [], 0, 0
        for _ in range(a.warm_runs):
            t, text, cached = first_token(url, a.model, tokens, salt, a.timeout)
            ms.append(t)
            misses += cached is not None and cached < n
            differ += text != want
        note = (f"  {misses} NOT FULLY CACHED" if misses else "") + (f"  {differ} TEXTS DIFFER FROM THE COLD RUN" if differ else "")
        report("warm", n, ms, note)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f)


if __name__ == "__main__":
    main()
