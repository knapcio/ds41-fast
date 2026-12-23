#!/usr/bin/env python3
"""Offline mock-server unit test for bench_full_suite.py, calibrate_dspark_proposal.py and
check_prefix_parity.py.

Spins up an in-process ThreadingHTTPServer on 127.0.0.1:0 implementing the
ds41-serve OpenAI streaming/JSON API, /health, /v1/models, and Prometheus /metrics,
then invokes the CLI tools as subprocesses and validates exit codes, JSON receipts,
SSE parsing, /metrics deltas, and qualification gates. If loopback binding is
denied, run the same CLIs in process over socket pairs with the same handler.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import http.client
import http.server
import io
import json
import os
import runpy
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Set, Tuple
from unittest.mock import patch


TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
BENCH_SCRIPT = os.path.join(TOOLS_DIR, "bench_full_suite.py")
CAL_SCRIPT = os.path.join(TOOLS_DIR, "calibrate_dspark_proposal.py")
SCAN_SCRIPT = os.path.join(TOOLS_DIR, "scan_sm121_binary.py")
PARITY_SCRIPT = os.path.join(TOOLS_DIR, "check_prefix_parity.py")
CSUF_SCRIPT = os.path.join(TOOLS_DIR, "build_corpus_suffix_p28b.py")
MODEL_ID = "deepseek-v4.1-flash-1214"


class MockEngineState:
    def __init__(self, force_nondet: bool = False) -> None:
        self.lock = threading.Lock()
        self.force_nondet = force_nondet
        self.req_counter = 0
        self.steps_total = 0
        self.draft_tokens_total = 0
        self.accepted_tokens_total = 0
        self.emitted_tokens_total = 0
        self.spec_slot_steps_total = 0
        self.sam_accepted_total = 0
        self.prefix_cache_hits = 0
        self.prefix_cache_misses = 0
        self.active_slots = 0
        self.kv_used_tokens = 0
        self.aborted_streams = 0
        self.seen_prefixes: Set[str] = set()

    def prometheus_text(self) -> str:
        with self.lock:
            avg_acc = (
                self.accepted_tokens_total / self.spec_slot_steps_total
                if self.spec_slot_steps_total > 0
                else 0.0
            )
            avg_emit = (
                self.emitted_tokens_total / self.steps_total
                if self.steps_total > 0
                else 0.0
            )
            return (
                f"# TYPE ds41_steps_total counter\nds41_steps_total {self.steps_total}\n"
                f"# TYPE ds41_draft_tokens_total counter\nds41_draft_tokens_total {self.draft_tokens_total}\n"
                f"# TYPE ds41_accepted_tokens_total counter\nds41_accepted_tokens_total {self.accepted_tokens_total}\n"
                f"# TYPE ds41_emitted_tokens_total counter\nds41_emitted_tokens_total {self.emitted_tokens_total}\n"
                f"# TYPE ds41_spec_slot_steps_total counter\nds41_spec_slot_steps_total {self.spec_slot_steps_total}\n"
                f"# TYPE ds41_sam_accepted_total counter\nds41_sam_accepted_total {self.sam_accepted_total}\n"
                f"# TYPE ds41_prefix_cache_hits counter\nds41_prefix_cache_hits {self.prefix_cache_hits}\n"
                f"# TYPE ds41_prefix_cache_misses counter\nds41_prefix_cache_misses {self.prefix_cache_misses}\n"
                f"# TYPE ds41_avg_accepted_drafts_per_step gauge\nds41_avg_accepted_drafts_per_step {avg_acc:.6f}\n"
                f"# TYPE ds41_avg_emitted_tokens_per_step gauge\nds41_avg_emitted_tokens_per_step {avg_emit:.6f}\n"
                f"# TYPE ds41_active_slots gauge\nds41_active_slots {self.active_slots}\n"
                f"# TYPE ds41_kv_used_tokens gauge\nds41_kv_used_tokens {self.kv_used_tokens}\n"
            )


def _estimate_prompt_tokens(text: str) -> int:
    # Approximate DeepSeek-V4.1-Flash BPE token count for structured telemetry (~2.56 tok/word, min 4).
    words = len(text.split())
    return max(4, int(round(words * 2.56)))


def _make_deterministic_pieces(prompt: str, seed: int, max_tokens: int, req_num: int, nondet: bool) -> Tuple[List[str], List[str]]:
    base_key = f"{prompt[:256]}|seed={seed}|max={max_tokens}"
    if nondet:
        base_key += f"|req={req_num}"
    digest = hashlib.sha256(base_key.encode("utf-8")).hexdigest()
    # Split into short reasoning + content chunks that cleanly sum up to max_tokens.
    if max_tokens <= 1:
        return ([], [f"OK-{digest[:6]}"])
    n_chunks = min(12, max(2, max_tokens // 16))
    r_chunks = max(1, n_chunks // 3)
    c_chunks = max(1, n_chunks - r_chunks)
    reasoning = [f"step{i}_{digest[i:i+6]} " for i in range(r_chunks)]
    content = [f"tok{i}_{digest[i+4:i+10]} " for i in range(c_chunks)]
    return reasoning, content


def make_handler(state: MockEngineState):
    class MockDs41Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Silence verbose HTTP request logs during unit tests.
            return

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()

        def do_GET(self) -> None:
            if self.path in ("/health", "/health_generate"):
                self._send_bytes(200, "application/json", b'{"status":"ok"}')
            elif self.path == "/v1/models":
                body = json.dumps({
                    "object": "list",
                    "data": [{"id": MODEL_ID, "object": "model"}],
                }).encode("utf-8")
                self._send_bytes(200, "application/json", body)
            elif self.path == "/metrics":
                body = state.prometheus_text().encode("utf-8")
                self._send_bytes(200, "text/plain", body)
            else:
                self._send_bytes(404, "text/plain", b"Not Found")

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_bytes(404, "text/plain", b"Not Found")
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            try:
                req = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                err = json.dumps({"error": f"bad json: {exc}"}).encode("utf-8")
                self._send_bytes(400, "application/json", err)
                return

            msgs = req.get("messages") or []
            user_prompt = ""
            for m in msgs:
                if isinstance(m, dict) and isinstance(m.get("content"), str):
                    user_prompt += m["content"]

            stream = bool(req.get("stream", False))
            max_tokens = max(1, int(req.get("max_tokens", 64)))
            temperature = float(req.get("temperature", 1.0))
            seed = int(req.get("seed", 42))
            want_logprobs = bool(req.get("logprobs", False))

            prompt_tokens = _estimate_prompt_tokens(user_prompt)
            prefix_key = user_prompt[:64]
            salted_key = f"{req.get('cache_salt', '')}|{prefix_key}"
            cached_tokens = 0

            with state.lock:
                state.req_counter += 1
                req_num = state.req_counter
                state.active_slots += 1
                state.kv_used_tokens += prompt_tokens
                if prefix_key in state.seen_prefixes:
                    state.prefix_cache_hits += 1
                else:
                    state.seen_prefixes.add(prefix_key)
                    state.prefix_cache_misses += 1
                if "cache_salt" in req:
                    cached_tokens = prompt_tokens // 2 if salted_key in state.seen_prefixes else 0
                    state.seen_prefixes.add(salted_key)

            try:
                # Simulate realistic prefill work briefly.
                time.sleep(0.001 + min(0.006, prompt_tokens / 10_000_000.0))

                reasoning_pieces, content_pieces = _make_deterministic_pieces(
                    user_prompt,
                    seed=seed,
                    max_tokens=max_tokens,
                    req_num=req_num,
                    nondet=state.force_nondet,
                )
                # Speculative metrics math: ~3.5 tokens emitted per step (1 + 2.5 accepted drafts, K=5).
                steps = max(1, (max_tokens + 3) // 4)
                spec_steps = steps
                draft_toks = spec_steps * 5
                acc_toks = max(0, max_tokens - steps)
                sam_acc = acc_toks // 4
                created = int(time.time())
                cid = f"chatcmpl-mock-{req_num}"

                if not stream:
                    with state.lock:
                        state.steps_total += steps
                        state.spec_slot_steps_total += spec_steps
                        state.draft_tokens_total += draft_toks
                        state.accepted_tokens_total += acc_toks
                        state.emitted_tokens_total += max_tokens
                        state.sam_accepted_total += sam_acc

                    choice: Dict[str, Any] = {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "".join(reasoning_pieces),
                            "content": "".join(content_pieces),
                        },
                        "finish_reason": "length",
                    }
                    if want_logprobs:
                        choice["logprobs"] = {
                            "content": [{"token": "OK", "logprob": -0.05, "top_logprobs": []}]
                        }
                    resp_obj = {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [choice],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": max_tokens,
                            "total_tokens": prompt_tokens + max_tokens,
                        },
                    }
                    self._send_bytes(200, "application/json", json.dumps(resp_obj).encode("utf-8"))
                    return

                # Streaming SSE path matching front/src/main.rs
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                events: List[Dict[str, Any]] = []
                sent_role = False
                for piece in reasoning_pieces:
                    delta: Dict[str, Any] = {"reasoning_content": piece}
                    if not sent_role:
                        delta["role"] = "assistant"
                        sent_role = True
                    events.append({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    })
                for piece in content_pieces:
                    delta = {"content": piece}
                    if not sent_role:
                        delta["role"] = "assistant"
                        sent_role = True
                    events.append({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    })

                if "[COLD-SALT:abort_storm_" in user_prompt:
                    per_chunk_sleep = 0.09
                else:
                    per_chunk_sleep = 0.004 if max_tokens >= 500 else 0.0005
                for ev in events:
                    chunk = f"data: {json.dumps(ev)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    time.sleep(per_chunk_sleep)

                tail_finish = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                }
                tail_usage = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                        "completion_tokens": max_tokens,
                        "total_tokens": prompt_tokens + max_tokens,
                    },
                }
                tail = (
                    f"data: {json.dumps(tail_finish)}\n\n"
                    f"data: {json.dumps(tail_usage)}\n\n"
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                self.wfile.write(tail)
                self.wfile.flush()

                with state.lock:
                    state.steps_total += steps
                    state.spec_slot_steps_total += spec_steps
                    state.draft_tokens_total += draft_toks
                    state.accepted_tokens_total += acc_toks
                    state.emitted_tokens_total += max_tokens
                    state.sam_accepted_total += sam_acc
            except (BrokenPipeError, ConnectionResetError, OSError):
                # Simulated client disconnect mid-stream: exit cleanly so finally decrements active_slots.
                with state.lock:
                    state.aborted_streams += 1
                return
            finally:
                with state.lock:
                    state.active_slots = max(0, state.active_slots - 1)
                    state.kv_used_tokens = max(0, state.kv_used_tokens - prompt_tokens)

    return MockDs41Handler


class MockServer(http.server.ThreadingHTTPServer):
    request_queue_size = 128  # Accept a full C64 burst.


class MockServerContext:
    def __init__(self, force_nondet: bool = False) -> None:
        self.state = MockEngineState(force_nondet=force_nondet)
        address = ("127.0.0.1", 0)
        handler = make_handler(self.state)
        try:
            self.server = MockServer(address, handler)
        except PermissionError:
            self.server = MockServer(address, handler, bind_and_activate=False)
            self._thread = None
            self.url = "http://127.0.0.1:8199"
            print("Loopback bind denied. Running mock HTTP over socket pairs.")
        else:
            self.url = f"http://127.0.0.1:{self.server.server_port}"
            self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "MockServerContext":
        if self._thread:
            self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._thread:
            self.server.shutdown()
            self._thread.join(timeout=5.0)
        self.server.server_close()

    def run_cmd(self, cmd: List[str], expect_rc: int = 0) -> subprocess.CompletedProcess:
        if self._thread:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        else:
            def connect(conn: http.client.HTTPConnection) -> None:
                assert f"http://{conn.host}:{conn.port}" == self.url
                conn.sock, peer = socket.socketpair()
                conn.sock.settimeout(conn.timeout)
                self.server.process_request(peer, ("127.0.0.1", 0))

            stdout, stderr = io.StringIO(), io.StringIO()
            with patch.object(http.client.HTTPConnection, "connect", connect), \
                    patch.object(sys, "argv", cmd[1:]), redirect_stdout(stdout), redirect_stderr(stderr):
                try:
                    runpy.run_path(cmd[1], run_name="__main__")
                except SystemExit as exc:
                    code = exc.code
                else:
                    code = 0
            proc = subprocess.CompletedProcess(cmd, code, stdout.getvalue(), stderr.getvalue())
        if proc.returncode != expect_rc:
            raise AssertionError(
                f"Command {cmd} exited with rc={proc.returncode} (expected {expect_rc})\n"
                f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
            )
        return proc


def test_bench_quick(srv: MockServerContext, tmpdir: str) -> None:
    out_json = os.path.join(tmpdir, "bench_quick.json")
    proc = srv.run_cmd([
        sys.executable, BENCH_SCRIPT,
        "--url", srv.url,
        "--mode", "quick",
        "--output-json", out_json,
    ])
    assert os.path.isfile(out_json), "quick JSON receipt not created"
    with open(out_json, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    assert data["schema_version"] == "ds41_bench_full_suite_v1"
    assert data["mode"] == "quick"
    assert data["model"] == MODEL_ID
    assert data["all_requests_ok"] is True
    assert data["cold_prefill_zero_reuse"] is True

    names = [r["name"] for r in data["results"]]
    expected = [
        "C1_code", "C1_prose", "C2", "C4", "C8", "C16",
        "PF_4K", "PF_8K", "PF_16K", "PF_32K",
    ]
    assert names == expected, f"Expected {expected}, got {names}"

    for r in data["results"]:
        assert r["requests_ok"] == r["requests_total"], f"{r['name']} had failed requests"
        assert r["agg_tok_s"] > 0.0, f"{r['name']} agg_tok_s <= 0"
        assert r["dec_tok_s"] > 0.0, f"{r['name']} dec_tok_s <= 0"
        assert r["ms_per_step"] > 0.0, f"{r['name']} ms_per_step <= 0"
        assert r["avg_k"] > 0.0, f"{r['name']} avg_k <= 0"
        if r["kind"] == "prefill":
            assert r["prefix_hits_delta"] == 0, f"{r['name']} had non-zero prefix reuse!"
            assert r["prompt_tokens_total"] >= 3500, f"{r['name']} prompt too short: {r['prompt_tokens_total']}"

    header = next(line for line in proc.stdout.splitlines() if line.startswith("Test "))
    assert header.split() == [
        "Test", "ok/req", "tok", "ttft_avg", "ttft_p50", "ttft_max", "wall",
        "agg_tok/s", "dec_tok/s", "acc/step", "avg_K", "ms/step", "reused",
    ]
    print("[PASS] test_bench_quick (10/10 cases, cold PF reused=0, metrics and JSON valid)")


def test_bench_concurrencies(srv: MockServerContext, tmpdir: str) -> None:
    out_json = os.path.join(tmpdir, "bench_concurrencies.json")
    for args, levels in ((["--mode", "full"], [2, 4, 8, 16, 32, 64]),
                         (["--mode", "quick", "--concurrencies", "32,64"], [32, 64])):
        srv.run_cmd([sys.executable, BENCH_SCRIPT, "--url", srv.url, *args, "--output-json", out_json])
        with open(out_json, encoding="utf-8") as fh:
            data = json.load(fh)
        assert data["all_requests_ok"] and data["cold_prefill_zero_reuse"]
        rows = [r for r in data["results"] if r["concurrency"] > 1]
        assert [(r["name"], r["requests_ok"]) for r in rows] == [(f"C{c}", c) for c in levels]
    for value in ("0", "65", "32,32", "32,", "abc"):
        proc = srv.run_cmd([sys.executable, BENCH_SCRIPT, "--concurrencies", value], expect_rc=2)
        assert "argument --concurrencies" in proc.stderr
    print("[PASS] test_bench_concurrencies (full C2–C64, custom sweep and input validation)")


def test_bench_qualify_pass(srv: MockServerContext, tmpdir: str) -> None:
    out_json = os.path.join(tmpdir, "bench_qualify.json")
    proc = srv.run_cmd([
        sys.executable, BENCH_SCRIPT,
        "--url", srv.url,
        "--mode", "qualify",
        "--output-json", out_json,
    ])
    assert os.path.isfile(out_json), "qualify JSON receipt not created"
    with open(out_json, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    qual = data["qualification"]
    assert qual["overall_pass"] is True, f"Qualify failed: {qual}"
    gates = qual["gates"]

    det = gates["determinism_8x8"]
    assert det["pass"] is True
    assert det["matched"] == 8 and det["total"] == 8
    assert det["unique_digests"] == 1 and len(det["sha256"]) == 64

    st = gates["streaming_usage"]
    assert st["pass"] is True
    assert st["done_received"] is True
    assert st["usage_present"] is True
    assert st["total_tokens"] == st["prompt_tokens"] + st["completion_tokens"]

    lp = gates["logprobs_and_json_usage"]
    assert lp["pass"] is True
    assert lp["logprobs_status"] == "returned"

    dc = gates["disconnect_cleanup"]
    assert dc["pass"] is True
    assert dc["slots_after"] == 0
    assert dc["post_health_ok"] is True

    rd = gates["rdma_counters"]
    assert rd["skipped"] is True and rd["pass"] is True

    assert "OVERALL QUALIFICATION: PASS" in proc.stdout
    print("[PASS] test_bench_qualify_pass (8/8 determinism PASS, SSE [DONE]+usage, disconnect slot=0)")


def test_bench_qualify_catches_nondeterminism(tmpdir: str) -> None:
    out_json = os.path.join(tmpdir, "bench_qualify_nondet.json")
    with MockServerContext(force_nondet=True) as srv:
        proc = srv.run_cmd(
            [
                sys.executable, BENCH_SCRIPT,
                "--url", srv.url,
                "--mode", "qualify",
                "--output-json", out_json,
            ],
            expect_rc=1,
        )
    with open(out_json, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    qual = data["qualification"]
    assert qual["overall_pass"] is False
    assert qual["gates"]["determinism_8x8"]["pass"] is False
    assert qual["gates"]["determinism_8x8"]["unique_digests"] == 8
    assert "OVERALL QUALIFICATION: FAIL" in proc.stdout
    print("[PASS] test_bench_qualify_catches_nondeterminism (correctly failed 8 divergent outputs)")


def test_calibrate_dry_run_and_live_eval(srv: MockServerContext, tmpdir: str) -> None:
    dry_json = os.path.join(tmpdir, "cal_dry.json")
    proc_dry = srv.run_cmd([
        sys.executable, CAL_SCRIPT,
        "--dry-run",
        "--output-json", dry_json,
    ])
    assert "DS41_SPEC_GCOUPLE=" in proc_dry.stdout
    assert "DS41_DSPARK_BASE_SCALE=" in proc_dry.stdout
    assert "DS41_DSPARK_MK_SCALE=" in proc_dry.stdout
    with open(dry_json, "r", encoding="utf-8") as fh:
        dry_data = json.load(fh)
    assert dry_data["mode"] == "dry_run"
    assert len(dry_data["planned_points"]) >= 10
    assert len(dry_data["prompts"]) == 6

    ledger_json = os.path.join(tmpdir, "cal_ledger.json")
    cal_out1 = os.path.join(tmpdir, "cal_eval1.json")
    proc_live1 = srv.run_cmd([
        sys.executable, CAL_SCRIPT,
        "--live-eval",
        "--url", srv.url,
        "--label", "mock-baseline",
        "--gcouple", "1.0",
        "--base-scale", "1.0",
        "--mk-scale", "1.0",
        "--append-json", ledger_json,
        "--output-json", cal_out1,
    ])
    with open(cal_out1, "r", encoding="utf-8") as fh:
        c1 = json.load(fh)
    assert c1["mode"] == "live_eval"
    assert len(c1["points"]) == 1
    pt1 = c1["points"][0]
    assert pt1["label"] == "mock-baseline"
    assert pt1["prompts_ok"] == 6 and pt1["prompts_total"] == 6
    assert pt1["acc_per_step"] > 0.0
    assert pt1["tok_per_step"] > 0.0
    assert pt1["decode_tok_s"] > 0.0
    assert pt1["ms_per_step"] > 0.0
    assert "| Rank | Label |" in proc_live1.stdout
    assert "BEST" in proc_live1.stdout

    # Evaluate a second point into the same ledger to confirm ranking across multiple points
    proc_live2 = srv.run_cmd([
        sys.executable, CAL_SCRIPT,
        "--live-eval",
        "--url", srv.url,
        "--label", "mock-coupled-0.8",
        "--gcouple", "0.8",
        "--base-scale", "0.92",
        "--mk-scale", "1.08",
        "--append-json", ledger_json,
    ])
    with open(ledger_json, "r", encoding="utf-8") as fh:
        ledger = json.load(fh)
    assert len(ledger["points"]) == 2
    assert ledger["best"] is not None
    assert "Recommended lossless calibration point:" in proc_live2.stdout
    print("[PASS] test_calibrate_dry_run_and_live_eval (dry-run + 2-point live-eval ledger ranked)")


def test_prefix_parity(srv: MockServerContext, tmpdir: str) -> None:
    proc = srv.run_cmd([sys.executable, PARITY_SCRIPT, "--url", srv.url])
    assert "7 of 7 cases equal" in proc.stdout and proc.stdout.count(" turn ") == 2, proc.stdout
    with MockServerContext(force_nondet=True) as other:
        proc = other.run_cmd([sys.executable, PARITY_SCRIPT, "--url", other.url], expect_rc=1)
    assert proc.stdout.count("FAIL: the answers differ") == 7, proc.stdout

    def digest(rank: int, seq: int, tail: str = "aa,bb,cc", rings: str = "01,02,03", ok: int = 1) -> str:
        return (f"[ds41_engine] prefix_digest rank={rank} seq={seq} ok={ok} last,taps,dspark={tail} dwin=9/128 "
                f"carry_pos=1,2,3 rings={rings} comp=11,12;13; idx=;;\n")

    resume = ("[ds41_engine] prefix_resume req=7 slot=1 donor=0 level=3 P=900 lcp=850 keep=768 replay_from=768 "
              "rows=132 first_chunk=132 live=0\n")
    pair = digest(2, 900) + digest(2, 900)
    for name, text, rc, expect in (
        ("equal", digest(0, 800) + resume + digest(0, 900) + digest(0, 900) + pair, 0, "2 of 2 prompts equal, ranks [0, 2]"),
        ("rings", resume + digest(0, 900) + digest(0, 900, rings="01,ff,03") + pair, 1, "DIFFERENT: rings at layer 1"),
        ("last", digest(0, 900) + digest(0, 900, tail="ab,bb,cc"), 1, "DIFFERENT: last"),
        ("drafts", digest(0, 900) + digest(0, 900, tail="aa,bb,cd"), 0, "equal, drafter state differs"),
        ("unread", digest(0, 900, ok=0) + digest(0, 900, ok=0), 1, "DIFFERENT: read"),
        ("alone", digest(0, 900), 1, "Nothing to compare"),
    ):
        log = os.path.join(tmpdir, f"parity_{name}.log")
        with open(log, "w", encoding="utf-8") as fh:
            fh.write(text)
        proc = srv.run_cmd([sys.executable, PARITY_SCRIPT, "--compare-logs", log], expect_rc=rc)
        assert expect in proc.stdout, (name, proc.stdout)
        assert ("No layer-20 resume" in proc.stdout) == ("level=3" not in text and name != "alone"), (name, proc.stdout)
    print("[PASS] test_prefix_parity (reused against cold answers, and the prefix_digest log comparison)")


def test_bench_abort_storm_and_rdma_all4(srv: MockServerContext, tmpdir: str) -> None:
    if TOOLS_DIR not in sys.path:
        sys.path.insert(0, TOOLS_DIR)
    import bench_full_suite as bfs

    # 1. RDMA all4 counter diffing (no label collision across 4 counters on the same port)
    c4 = bfs.resolve_rdma_counter_names("all4")
    assert c4 == (
        "rx_icrc_encapsulated",
        "packet_seq_err",
        "rnr_nak_retry_err",
        "out_of_sequence",
    )
    base = "/sys/class/infiniband/rocep1s0f0/ports/1/hw_counters"
    before = {"spark-01": {f"{base}/{c}": 0 for c in c4}}
    after_ok = {"spark-01": {f"{base}/{c}": 0 for c in c4}}
    rep_ok = bfs.diff_rdma_counters(before, after_ok, [], [], counter_names=c4)
    assert rep_ok["pass"] is True
    assert rep_ok["counters_found"] == 4
    assert len(rep_ok["per_host"]["spark-01"]) == 4
    assert "rocep1s0f0:p1/rnr_nak_retry_err" in rep_ok["per_host"]["spark-01"]

    after_bad = dict(after_ok["spark-01"])
    after_bad[f"{base}/rnr_nak_retry_err"] = 2
    rep_bad = bfs.diff_rdma_counters(before, {"spark-01": after_bad}, [], [], counter_names=c4)
    assert rep_bad["pass"] is False
    assert rep_bad["total_delta"] == 2
    assert rep_bad["per_counter_delta"]["rnr_nak_retry_err"] == 2

    # Missing requested counters MUST fail closed (P1-5 regression)
    only_one = {"spark-01": {f"{base}/packet_seq_err": 0}}
    rep_missing = bfs.diff_rdma_counters(only_one, only_one, [], [], counter_names=c4)
    assert rep_missing["pass"] is False, rep_missing
    assert len(rep_missing["missing_counters"]) == 3, rep_missing
    assert rep_missing["per_counter_delta"]["rnr_nak_retry_err"] is None

    # Single-counter legacy label stays exact (no '/packet_seq_err' suffix)
    c1 = bfs.resolve_rdma_counter_names("packet_seq_err")
    b1 = {"spark-01": {f"{base}/packet_seq_err": 5}}
    rep1 = bfs.diff_rdma_counters(b1, b1, [], [], counter_names=c1)
    assert rep1["pass"] is True
    assert "rocep1s0f0:p1" in rep1["per_host"]["spark-01"]

    # Invalid/malformed remote path & non-numeric port MUST fail closed
    bad_path = {"spark-01": {"/tmp/not_a_counter": 0}}
    assert bfs.diff_rdma_counters(bad_path, bad_path, [], [], counter_names=c1)["pass"] is False
    bad_port = {"spark-01": {"/sys/class/infiniband/rocep1s0f0/ports/abc/hw_counters/packet_seq_err": 0}}
    assert bfs.diff_rdma_counters(bad_port, bad_port, [], [], counter_names=c1)["pass"] is False

    # Port missing all 4 counters MUST surface as an error from read_rdma_hw_counters (P1 regression)
    fake_ssh_proc = subprocess.CompletedProcess(
        args=["ssh"],
        returncode=0,
        stdout=(
            f"{base}/rx_icrc_encapsulated=0\n"
            f"{base}/packet_seq_err=0\n"
            f"{base}/rnr_nak_retry_err=0\n"
            f"{base}/out_of_sequence=0\n"
            "MISSING:/sys/class/infiniband/rocep1s0f1/ports/1/hw_counters/rx_icrc_encapsulated\n"
        ),
        stderr="",
    )
    with patch.object(subprocess, "run", return_value=fake_ssh_proc):
        rd_map, rd_errs = bfs.read_rdma_hw_counters(["spark-01"], counter_names=c4)
    assert len(rd_errs) == 1 and "rocep1s0f1" in rd_errs[0], (rd_map, rd_errs)
    assert bfs.diff_rdma_counters(rd_map, rd_map, rd_errs, rd_errs, counter_names=c4)["pass"] is False

    # 2. Live raw-TCP abort storm -> C=4 recovery + negative HTTP 413 test (when real TCP loopback is active)
    if srv._thread is not None:
        aborts_before = srv.state.aborted_streams
        out_json = os.path.join(tmpdir, "qualify_abort_storm.json")
        proc = srv.run_cmd([
            sys.executable, BENCH_SCRIPT,
            "--url", srv.url,
            "--mode", "qualify",
            "--check-abort-storm",
            "--abort-storm-count", "4",
            "--abort-storm-prompt-tokens", "512",
            "--abort-storm-recovery-c", "4",
            "--output-json", out_json,
        ])
        with open(out_json, "r", encoding="utf-8") as fh:
            rec = json.load(fh)
        ab = rec["qualification"]["gates"]["hard_abort_storm_recovery"]
        assert rec["qualification"]["overall_pass"] is True, rec
        assert ab["pass"] is True, ab
        assert ab["aborted_mid_flight"] == 4, ab
        assert ab["rejected"] == 0 and ab["completed_before_abort"] == 0, ab
        assert ab["recovery_ok"] == 4, ab
        assert ab["slots_after_recovery"] == 0 and ab["idle_settled"] is True, ab
        assert srv.state.aborted_streams - aborts_before >= 4, (
            f"Expected real mid-stream disconnects, got {srv.state.aborted_streams - aborts_before}"
        )
        assert "Raw-TCP Hard-Abort Storm -> C=4 Recovery" in proc.stdout

        # Negative P1-1 regression: HTTP 413 rejection MUST fail hard_abort_raw_tcp!
        class Reject413Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return
            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 0:
                    self.rfile.read(n)
                body = b'{"error":"payload too large"}'
                self.send_response(413)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        rej_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Reject413Handler)
        rej_th = threading.Thread(target=rej_srv.serve_forever, daemon=True)
        rej_th.start()
        try:
            rej_client = bfs.OpenAIClient(f"http://127.0.0.1:{rej_srv.server_address[1]}")
            outcome, detail = rej_client.hard_abort_raw_tcp(MODEL_ID, "short", max_tokens=64, dwell_s=0.1)
            assert outcome == "rejected" and detail and "413" in detail, (outcome, detail)
        finally:
            rej_srv.shutdown()
            rej_srv.server_close()
            rej_th.join(timeout=5.0)
        print("[PASS] test_bench_abort_storm_and_rdma_all4 (4-counter RoCE + raw-TCP abort storm recovery + 413 reject)")
    else:
        print("[PASS] test_bench_abort_storm_and_rdma_all4 (4-counter RoCE passed; [SKIP] raw-TCP storm: loopback unavailable)")


def test_scan_sm121_and_csuf_pack_sha(tmpdir: str) -> None:
    if TOOLS_DIR not in sys.path:
        sys.path.insert(0, TOOLS_DIR)
    import ast
    import scan_sm121_binary as scan_mod
    import build_corpus_suffix_p28b as csuf_mod
    import stat
    import struct
    import types

    # 1. scan_sm121_binary architecture parsing (P1-3 + P2-5 regressions)
    ok, _, has_c, has_p = scan_mod.check_elf_ptx_listings(
        "ELF file    1: libds41_fast.1.sm_121a.cubin\n", "", require_sm121a_cubin=True
    )
    assert ok and has_c and not has_p
    bad_ok, _, _, _ = scan_mod.check_elf_ptx_listings(
        "ELF file    1: bad.1.sm_120a.cubin\n", ""
    )
    assert not bad_ok
    # Filename prefix sm_121a with terminal sm_120a MUST be rejected!
    spoof_ok, _, _, _ = scan_mod.check_elf_ptx_listings(
        "ELF file    1: sm_121a.1.sm_120a.cubin\n", "", require_sm121a_cubin=True
    )
    assert not spoof_ok
    # Family-compatible sm_120f / sm_121f PTX accepted; sm_120a PTX rejected
    assert scan_mod.check_elf_ptx_listings("", "PTX file    1: k.1.sm_120f.ptx\n")[0]
    assert scan_mod.check_elf_ptx_listings("", "PTX file    1: k.1.sm_121f.ptx\n")[0]
    assert not scan_mod.check_elf_ptx_listings("", "PTX file    1: k.1.sm_120a.ptx\n")[0]

    # 2. SASS & PTX scanners (P1-2, P1-4, P2-6 regressions)
    sass_clean = (
        "Function : my_kernel\n"
        "  /* multiline comment\n"
        "     LDG.E.256 R4, [R2.64] ;\n"
        "  */\n"
        "  /*0010*/ LDG.E.128 R4, [R2.64] ; // avoid LDG.E.256\n"
    )
    s_ok, s_err, s_hits = scan_mod.scan_sass_text(sass_clean)
    assert s_ok and s_err is None and s_hits == []
    # Empty SASS, header-only SASS, and bare ';' MUST fail closed!
    assert not scan_mod.scan_sass_text("")[0]
    assert not scan_mod.scan_sass_text("Function : k\n")[0]
    assert not scan_mod.scan_sass_text("Function : k\n/*0000*/ ;\n")[0]
    sass_bad = "Function : bad_kernel\n  /*0020*/ LDG.E.256 R4, [R2.64] ;\n"
    s_ok2, _, s_hits2 = scan_mod.scan_sass_text(sass_bad)
    assert not s_ok2 and len(s_hits2) == 1 and s_hits2[0][1] == "bad_kernel"

    # Reviewed manifest: passes reviewed kernel/opcode/count, fails closed on
    # count increase, unreviewed cache-policy variant, unlisted func, or strict-zero.
    rev_fn = "_ZN4ds414comm33ds41_ring_unpack_idx_q_a2a_kernelEPNS0_20GpuDirectRingControlEP5uint4S4_mmmmPKNS0_15GpuRingDevStateEPKS3_S9_"
    sass_rev_ok = f"Function : {rev_fn}\n  /*0010*/ LDG.E.ENL2.256 R4, [R2.64] ;\n"
    assert scan_mod.scan_sass_text(sass_rev_ok)[0]
    assert not scan_mod.scan_sass_text(sass_rev_ok, allowed_manifest={})[0]
    # Count > per-occurrence cap (1) MUST fail
    sass_rev_over = (
        f"Function : {rev_fn}\n"
        "  /*0010*/ LDG.E.ENL2.256 R4, [R2.64] ;\n"
        "  /*0020*/ LDG.E.ENL2.256 R8, [R2.64+0x20] ;\n"
    )
    assert not scan_mod.scan_sass_text(sass_rev_over)[0]
    # Unreviewed opcode / eviction variant (e.g. .EF or plain LDG.E.256) MUST fail
    sass_rev_bad_op = f"Function : {rev_fn}\n  /*0010*/ LDG.E.ENL2.EF.256 R4, [R2.64] ;\n"
    assert not scan_mod.scan_sass_text(sass_rev_bad_op)[0]
    # P1-4 bypass #5: trailing qualifier AFTER .256 MUST fail closed
    sass_rev_trail_op = f"Function : {rev_fn}\n  /*0010*/ LDG.E.ENL2.256.EF R4, [R2.64] ;\n"
    assert not scan_mod.scan_sass_text(sass_rev_trail_op)[0]
    # P1-4 bypass #4: SASS Function header inside a block comment MUST NOT change attribution
    sass_comment_spoof = (
        "Function : bad_kernel\n"
        f"  /*\nFunction : {rev_fn}\n  */\n"
        "  /*0010*/ LDG.E.ENL2.256 R4, [R2.64] ;\n"
    )
    assert not scan_mod.scan_sass_text(sass_comment_spoof)[0]

    # PTX manifest: reviewed kernel + allowed opcode passes; .nc / L1::evict_first or count+1 fails
    ptx_hdr = ".version 8.8\n.target sm_121a\n.address_size 64\n"
    ptx_rev_ok = (
        ptx_hdr
        + f".visible .entry {rev_fn}() {{\n"
        + "  ld.global.v4.b64 {%rd0,%rd1,%rd2,%rd3}, [%rd4];\n}\n"
    )
    assert scan_mod.scan_ptx_text(ptx_rev_ok)[0]
    assert not scan_mod.scan_ptx_text(ptx_rev_ok, allowed_manifest={})[0]
    ptx_rev_nc = (
        ptx_hdr
        + f".visible .entry {rev_fn}() {{\n"
        + "  ld.global.nc.L1::evict_first.v4.b64 {%rd0,%rd1,%rd2,%rd3}, [%rd4];\n}\n"
    )
    assert not scan_mod.scan_ptx_text(ptx_rev_nc)[0]
    ptx_rev_over = (
        ptx_hdr
        + f".visible .entry {rev_fn}() {{\n"
        + "  ld.global.v4.b64 {%rd0,%rd1,%rd2,%rd3}, [%rd4];\n"
        + "  ld.global.v4.b64 {%rd0,%rd1,%rd2,%rd3}, [%rd4+32];\n}\n"
    )
    assert not scan_mod.scan_ptx_text(ptx_rev_over)[0]
    # P1-4 bypass #1: two reviewed PTX ops on ONE line exceeding cap MUST fail
    ptx_two_on_one = (
        ptx_hdr
        + f".visible .entry {rev_fn}() {{\n"
        + "  ld.global.v4.b64 {%rd0,%rd1,%rd2,%rd3}, [%rd4]; ld.global.v4.b64 {%rd0,%rd1,%rd2,%rd3}, [%rd4+32];\n}\n"
    )
    assert not scan_mod.scan_ptx_text(ptx_two_on_one)[0]
    # P1-4 bypass #2: reviewed PTX op followed by unreviewed .nc op on same line MUST fail
    ptx_mix_on_one = (
        ptx_hdr
        + f".visible .entry {rev_fn}() {{\n"
        + "  ld.global.v4.b64 {%rd0,%rd1,%rd2,%rd3}, [%rd4]; ld.global.nc.v4.b64 {%rd0,%rd1,%rd2,%rd3}, [%rd4+32];\n}\n"
    )
    assert not scan_mod.scan_ptx_text(ptx_mix_on_one)[0]
    # P1-4 bypass #3: unlisted PTX entry whose declaration spans a multiline comment MUST NOT inherit prior reviewed func
    ptx_multiline_unlisted = (
        ptx_hdr
        + f".visible .entry {rev_fn}() {{\n  ret;\n}}\n"
        + ".visible .entry /* multiline\ncomment */ unlisted_bad_kernel() {\n"
        + "  ld.global.v4.b64 {%rd0,%rd1,%rd2,%rd3}, [%rd4];\n}\n"
    )
    assert not scan_mod.scan_ptx_text(ptx_multiline_unlisted)[0]
    # P1-5: cross-file total-count cap enforced across ptx-dir (cap=2 passes 2 files, fails 3 files)
    ptx_cap_dir = os.path.join(tmpdir, "ptx_cap_dir")
    os.makedirs(ptx_cap_dir, exist_ok=True)
    for fi in range(2):
        with open(os.path.join(ptx_cap_dir, f"tu{fi}.ptx"), "w", encoding="utf-8") as fh:
            fh.write(ptx_rev_ok)
    assert scan_mod.scan_ptx_dir(scan_mod.Path(ptx_cap_dir))[0]
    with open(os.path.join(ptx_cap_dir, "tu2.ptx"), "w", encoding="utf-8") as fh:
        fh.write(ptx_rev_ok)
    assert not scan_mod.scan_ptx_dir(scan_mod.Path(ptx_cap_dir))[0]
    # Pass 2 P1-4 + P2-5 regressions:
    # 1. Reviewed PTX function closes on same line that an unlisted entry begins
    ptx_same_line_close_open = (
        ptx_hdr
        + f".visible .entry {rev_fn}() {{\n  ret;\n}} .visible .entry bad() {{\n"
        + "  ld.global.v4.b64 {%rd0,%rd1,%rd2,%rd3}, [%rd4];\n  ret;\n}\n"
    )
    assert not scan_mod.scan_ptx_text(ptx_same_line_close_open)[0]
    # 2. Unlisted PTX function whose name is a reviewed name followed by '$'
    ptx_dollar_suffix = (
        ptx_hdr
        + f".visible .entry {rev_fn}$() {{\n"
        + "  ld.global.v4.b64 {%rd0,%rd1,%rd2,%rd3}, [%rd4];\n  ret;\n}\n"
    )
    assert not scan_mod.scan_ptx_text(ptx_dollar_suffix)[0]
    # 3. PTX .file string literals containing comment delimiters surrounding an unlisted function
    ptx_quoted_comment = (
        ptx_hdr
        + '.file 1 "a/*b.cu"\n'
        + ".visible .entry bad_hidden() {\n"
        + "  ld.global.v4.b64 {%rd0,%rd1,%rd2,%rd3}, [%rd4];\n  ret;\n}\n"
        + '.file 2 "c*/d.cu"\n'
    )
    assert not scan_mod.scan_ptx_text(ptx_quoted_comment)[0]
    # 4. Unreviewed SASS op on a Function : header line MUST fail closed
    sass_hdr_op = f"Function : {rev_fn} ; LDG.E.256 R4, [R2.64] ;\n  /*0010*/ NOP ;\n"
    assert not scan_mod.scan_sass_text(sass_hdr_op)[0]
    # 5. API max_hits=0 MUST still return ok=False for violations (SASS, PTX, and ptx_dir)
    assert not scan_mod.scan_sass_text(sass_bad, max_hits=0)[0]
    assert not scan_mod.scan_ptx_text(ptx_rev_nc, max_hits=0)[0]
    assert not scan_mod.scan_ptx_dir(scan_mod.Path(ptx_cap_dir), max_hits=0)[0]
    # 6. Adjacent PTX labels (`L0:ld.global.v4.b64`), qualifiers (`L0:ld.global.L2::256B.v4.b64`),
    #    and `%`-prefixed function names MUST fail closed!
    ptx_label_bad = (
        ptx_hdr
        + ".visible .entry bad_label() {\n"
        + "  L0:ld.global.v4.b64 {%rd0,%rd1,%rd2,%rd3}, [%rd4];\n"
        + "}\n"
    )
    assert not scan_mod.scan_ptx_text(ptx_label_bad)[0]
    ptx_label_qual_bad = (
        ptx_hdr
        + ".visible .entry bad_label_qual() {\n"
        + "  L0:ld.global.L2::256B.v4.b64 {%rd0,%rd1,%rd2,%rd3}, [%rd4];\n"
        + "}\n"
    )
    assert not scan_mod.scan_ptx_text(ptx_label_qual_bad)[0]
    ptx_pct_fn_bad = (
        ptx_hdr
        + f".visible .entry %{rev_fn}() {{\n"
        + "  ld.global.v8.u32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd0];\n"
        + "}\n"
    )
    assert not scan_mod.scan_ptx_text(ptx_pct_fn_bad)[0]
    ptx_clean = (
        ptx_hdr
        + "/* multiline comment:\n   ld.global.v8.u32 {r0,r1,r2,r3,r4,r5,r6,r7}, [rd];\n*/\n"
        + "// ld.global.v4.f64 is banned\n"
        + "ld.global.v4.u32 {%r0,%r1,%r2,%r3}, [%rd0];\n"
    )
    assert scan_mod.scan_ptx_text(ptx_clean)[0]
    assert scan_mod.scan_ptx_text(ptx_hdr + ".visible .entry k() { ret; }\n")[0]
    assert not scan_mod.scan_ptx_text("")[0]
    assert not scan_mod.scan_ptx_text(".version 8.8\n")[0]
    assert not scan_mod.scan_ptx_text(".version 8.8\n.target sm_121a\n")[0]
    assert not scan_mod.scan_ptx_text(ptx_hdr)[0]
    for bad_op in (
        "ld.global.v8.u32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd0];",
        "st.global.v8.b32 [%rd0], {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7};",
        "ld.global.v8.s32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd0];",
        "st.global.v8.f32 [%rd0], {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7};",
        "ld.global.nc.L2::evict_first.v4.f64 {%fd0,%fd1,%fd2,%fd3}, [%rd0];",
        "st.global.v4.u64 [%rd0], {%rd1,%rd2,%rd3,%rd4};",
        "ld.global.v4.b64 {%rd1,%rd2,%rd3,%rd4}, [%rd0];",
        "@p st.global.v4.s64 [%rd0], {%rd1,%rd2,%rd3,%rd4};",
    ):
        p_ok, _, p_hits = scan_mod.scan_ptx_text(ptx_hdr + bad_op + "\n")
        assert not p_ok and len(p_hits) == 1, bad_op

    ptx_dir = os.path.join(tmpdir, "keep_ptx")
    os.makedirs(ptx_dir, exist_ok=True)
    ok_empty, _, _ = scan_mod.scan_ptx_dir(scan_mod.Path(ptx_dir))
    assert not ok_empty
    with open(os.path.join(ptx_dir, "ok.ptx"), "w", encoding="utf-8") as fh:
        fh.write(ptx_clean)
    res_cli = subprocess.run(
        [sys.executable, SCAN_SCRIPT, "--ptx-dir", ptx_dir],
        capture_output=True, text=True, check=False,
    )
    assert res_cli.returncode == 0, res_cli.stdout + res_cli.stderr
    # P2-7: --require-sm121a-cubin rejected on PTX-only invocation
    res_incompat = subprocess.run(
        [sys.executable, SCAN_SCRIPT, "--require-sm121a-cubin", "--ptx-dir", ptx_dir],
        capture_output=True, text=True, check=False,
    )
    assert res_incompat.returncode == 2
    with open(os.path.join(ptx_dir, "bad.ptx"), "w", encoding="utf-8") as fh:
        fh.write(ptx_hdr + "ld.global.nc.L2::evict_first.v4.f64 {%fd0,%fd1,%fd2,%fd3}, [%rd0];\n")
    res_bad = subprocess.run(
        [sys.executable, SCAN_SCRIPT, "--ptx-dir", ptx_dir],
        capture_output=True, text=True, check=False,
    )
    assert res_bad.returncode == 1

    # Fake cuobjdump CLI test (P1-2 regression: empty SASS & nonzero exit with no-device-code phrase MUST fail!)
    fake_bin = os.path.join(tmpdir, "fake.so")
    open(fake_bin, "wb").write(b"\x7fELF")
    fake_cuobjdump = os.path.join(tmpdir, "fake_cuobjdump.py")
    with open(fake_cuobjdump, "w", encoding="utf-8") as fh:
        fh.write(
            f"#!{sys.executable}\n"
            "import os, sys\n"
            "mode = os.environ['FAKE_CUOBJ_MODE']\n"
            "if '--list-elf' in sys.argv:\n"
            "    print('ELF file    1: libds41_fast.1.sm_121a.cubin')\n"
            "    sys.exit(0)\n"
            "if '--list-ptx' in sys.argv:\n"
            "    sys.stderr.write('cuobjdump info    : File does not contain device code\\n')\n"
            "    sys.exit(0)\n"
            "if '-sass' in sys.argv:\n"
            "    if mode == 'ok':\n"
            "        print('Function : k1\\n  /*0000*/ LDG.E.128 R4, [R2.64] ;')\n"
            "        sys.exit(0)\n"
            "    if mode == 'empty_sass':\n"
            "        sys.exit(0)\n"
            "    if mode == 'masked_fail':\n"
            "        print('Function : k1\\n  /*0000*/ LDG.E.256 R4, [R2.64] ;')\n"
            "        sys.stderr.write('does not contain device code\\n')\n"
            "        sys.exit(1)\n"
        )
    os.chmod(fake_cuobjdump, os.stat(fake_cuobjdump).st_mode | stat.S_IXUSR)
    for mode, expected_rc in (("ok", 0), ("empty_sass", 1), ("masked_fail", 1)):
        env = dict(os.environ, FAKE_CUOBJ_MODE=mode)
        r = subprocess.run(
            [sys.executable, SCAN_SCRIPT, "--cuobjdump", fake_cuobjdump, "--require-sm121a-cubin", fake_bin],
            capture_output=True, text=True, env=env, check=False,
        )
        assert r.returncode == expected_rc, (mode, r.returncode, r.stdout, r.stderr)

    # 3. build_corpus_suffix_p28b --pack-rank0 extraction + validations (P2-8 regressions)
    pack_path = os.path.join(tmpdir, "rank0.ds41")
    fake_sha = bytes(range(1, 33))
    hdr = struct.pack("<8sIIIIQQQQ", b"DS41PACK", 1, 0, 4, 0, 0, 112, 112, 112) + fake_sha + (b"\x00" * 24)
    assert len(hdr) == 112
    with open(pack_path, "wb") as fh:
        fh.write(hdr)
    assert csuf_mod.extract_pack_checkpoint_sha256(csuf_mod.Path(pack_path)) == fake_sha

    # Reject rank != 0 and truncated pack
    rank1_path = os.path.join(tmpdir, "rank1.ds41")
    hdr_r1 = struct.pack("<8sIIIIQQQQ", b"DS41PACK", 1, 1, 4, 0, 0, 112, 112, 112) + fake_sha + (b"\x00" * 24)
    open(rank1_path, "wb").write(hdr_r1)
    try:
        csuf_mod.extract_pack_checkpoint_sha256(csuf_mod.Path(rank1_path))
        raise AssertionError("expected ValueError for rank=1")
    except ValueError:
        pass
    trunc_path = os.path.join(tmpdir, "trunc.ds41")
    hdr_tr = struct.pack("<8sIIIIQQQQ", b"DS41PACK", 1, 0, 4, 0, 0, 112, 65536, 65536) + fake_sha + (b"\x00" * 24)
    open(trunc_path, "wb").write(hdr_tr)
    try:
        csuf_mod.extract_pack_checkpoint_sha256(csuf_mod.Path(trunc_path))
        raise AssertionError("expected ValueError for truncated pack")
    except ValueError:
        pass

    jsonl_path = os.path.join(tmpdir, "docs.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for _ in range(4):
            fh.write(json.dumps({"tokens": [10, 20, 30, 40, 50, 60, 70]}) + "\n")
    csuf_out = os.path.join(tmpdir, "out.csuf")
    r_pack = subprocess.run(
        [sys.executable, CSUF_SCRIPT, "--input", jsonl_path, "--output", csuf_out, "--pack-rank0", pack_path],
        capture_output=True, text=True, check=False,
    )
    assert r_pack.returncode == 0, r_pack.stderr
    blob = open(csuf_out, "rb").read()
    assert blob[56:88] == fake_sha

    # Reject empty explicit SHA & output==pack collision
    r_empty_sha = subprocess.run(
        [sys.executable, CSUF_SCRIPT, "--input", jsonl_path, "--output", csuf_out, "--checkpoint-sha256", ""],
        capture_output=True, text=True, check=False,
    )
    assert r_empty_sha.returncode == 2
    r_collide = subprocess.run(
        [sys.executable, CSUF_SCRIPT, "--input", jsonl_path, "--output", pack_path, "--pack-rank0", pack_path],
        capture_output=True, text=True, check=False,
    )
    assert r_collide.returncode == 2

    r_warn = subprocess.run(
        [sys.executable, CSUF_SCRIPT, "--input", jsonl_path, "--output", csuf_out, "--tokenizer-sha256", fake_sha.hex()],
        capture_output=True, text=True, check=False,
    )
    assert r_warn.returncode == 0, r_warn.stderr
    assert "WARNING: --tokenizer-sha256" in r_warn.stderr
    assert "--pack-rank0" in r_warn.stderr

    # 4. golden_teacher_1214._load_compatible_tokenizer (P2-9 regressions, stdlib-safe AST load)
    gt_src = open(os.path.join(TOOLS_DIR, "golden_teacher_1214.py"), "r", encoding="utf-8").read()
    gt_tree = ast.parse(gt_src)
    fn_nodes = [
        node for node in gt_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_load_compatible_tokenizer"
    ]
    assert len(fn_nodes) == 1
    ns: Dict[str, Any] = {"Any": Any}
    exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), "golden_teacher_1214.py", "exec"), ns)
    load_compat_tok = ns["_load_compatible_tokenizer"]

    for bad_ver, vocab_attr in (("1.0.0", lambda: 10), ("v1.0", lambda: 10), ("0.21.0", None)):
        fake_tok_mod = types.ModuleType("tokenizers")
        fake_tok_mod.__version__ = bad_ver
        class _FakeTokenizer:
            get_vocab_size = staticmethod(vocab_attr) if callable(vocab_attr) else vocab_attr
            decode = staticmethod(lambda ids, skip_special_tokens=False: "")
            encode = staticmethod(lambda s: types.SimpleNamespace(ids=[]))
            id_to_token = staticmethod(lambda i: "")
            @classmethod
            def from_file(cls, p: str) -> "_FakeTokenizer":
                return cls()
        fake_tok_mod.Tokenizer = _FakeTokenizer
        with patch.dict(sys.modules, {"tokenizers": fake_tok_mod}):
            try:
                load_compat_tok("dummy.json")
                raise AssertionError(f"expected RuntimeError for version={bad_ver}, vocab_attr={vocab_attr}")
            except RuntimeError as exc:
                assert "tokenizers<1" in str(exc), str(exc)

    print("[PASS] test_scan_sm121_and_csuf_pack_sha (sm_121a/SASS/PTX guard + Pass 28B --pack-rank0 + tokenizers<1)")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="ds41_tools_test_") as tmpdir:
        with MockServerContext(force_nondet=False) as srv:
            test_bench_quick(srv, tmpdir)
            test_bench_concurrencies(srv, tmpdir)
            test_bench_qualify_pass(srv, tmpdir)
            test_bench_abort_storm_and_rdma_all4(srv, tmpdir)
            test_calibrate_dry_run_and_live_eval(srv, tmpdir)
            test_prefix_parity(srv, tmpdir)
            assert srv.state.active_slots == 0, f"Leaked active_slots={srv.state.active_slots}"
        test_bench_qualify_catches_nondeterminism(tmpdir)
        test_scan_sm121_and_csuf_pack_sha(tmpdir)

    print("\nALL OFFLINE TOOL TESTS PASSED (8/8 suites, 0 leaked slots)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
