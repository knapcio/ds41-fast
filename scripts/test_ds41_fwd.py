#!/usr/bin/env python3
"""Offline integration test for scripts/ds41_fwd.py against a mock engine.

Starts a fake engine that:
- /health: 200
- /metrics: a ds41_* exposition
- /v1/chat/completions: answers the admission-rejection 503 exactly twice,
  then 200 with a JSON body (so the forwarder must hold + retry and succeed).
- /v1/models: a model list.

Then starts ds41_fwd against it and checks: health passthrough, metric
aliases, the queued POST (held, retried, 200), and the waiting gauge rising
while the request is held.
"""
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import os
D = os.path.dirname(os.path.abspath(__file__))

DS41_METRICS = "\n".join([
    "# TYPE ds41_emitted_tokens_total counter",
    "ds41_emitted_tokens_total 63264",
    "# TYPE ds41_prefix_prefilled_tokens_total counter",
    "ds41_prefix_prefilled_tokens_total 117663",
    "# TYPE ds41_prefix_reused_tokens_total counter",
    "ds41_prefix_reused_tokens_total 1355394",
    "# TYPE ds41_active_slots gauge",
    "ds41_active_slots 16",
    "# TYPE ds41_slots_total gauge",
    "ds41_slots_total 16",
    "# TYPE ds41_draft_tokens_total counter",
    "ds41_draft_tokens_total 66572",
    "# TYPE ds41_accepted_tokens_total counter",
    "ds41_accepted_tokens_total 48543",
]) + "\n"

rejects_left = {"n": 2}
observations = {"waiting_seen": False}


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def handle_conn(conn):
    f = conn.makefile("rwb")
    try:
        while True:
            first = f.readline()
            if not first:
                return
            head = first.decode("latin-1")
            path = head.split()[1] if len(head.split()) > 1 else "/"
            clen = 0
            while True:
                line = f.readline().decode("latin-1")
                if line in ("\r\n", "\n", ""):
                    break
                if line.lower().startswith("content-length:"):
                    clen = int(line.split(":", 1)[1].strip())
            body = f.read(clen) if clen else b""

            if path == "/health":
                b = b'{"status":"ok"}'
                f.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                        + str(len(b)).encode() + b"\r\nConnection: close\r\n\r\n" + b)
                f.flush()
                return
            if path == "/metrics":
                b = DS41_METRICS.encode()
                f.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: "
                        + str(len(b)).encode() + b"\r\nConnection: close\r\n\r\n" + b)
                f.flush()
                return
            if path == "/v1/models":
                b = b'{"object":"list","data":[{"id":"spark","object":"model","owned_by":"ds41","max_model_len":1048576}]}'
                f.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                        + str(len(b)).encode() + b"\r\nConnection: close\r\n\r\n" + b)
                f.flush()
                return
            if path == "/v1/chat/completions":
                if rejects_left["n"] > 0:
                    rejects_left["n"] -= 1
                    b = b'{"error":"engine busy or admission rejected"}'
                    f.write(b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: "
                            + str(len(b)).encode() + b"\r\nConnection: close\r\n\r\n" + b)
                    f.flush()
                    return
                b = json.dumps({"choices": [{"message": {"content": "held-then-served"}}]}).encode()
                f.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                        + str(len(b)).encode() + b"\r\nConnection: close\r\n\r\n" + b)
                f.flush()
                return
            b = b'{"error":"not found"}'
            f.write(b"HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: "
                    + str(len(b)).encode() + b"\r\nConnection: close\r\n\r\n" + b)
            f.flush()
            return
    except Exception:
        pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def main():
    eng_port, fwd_port = free_port(), free_port()
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", eng_port))
    srv.listen(8)

    def accept_loop():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=handle_conn, args=(conn,), daemon=True).start()

    threading.Thread(target=accept_loop, daemon=True).start()

    fwd = subprocess.Popen(
        [sys.executable, os.path.join(D, "ds41_fwd.py"),
         "--upstream-port", str(eng_port), "--listen-port", str(fwd_port),
         "--max-wait", "30"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    # wait for the listener (health-gated bind)
    for _ in range(40):
        try:
            socket.create_connection(("127.0.0.1", fwd_port), 0.5).close()
            break
        except OSError:
            time.sleep(0.25)
    else:
        fwd.kill()
        print("FAIL: forwarder never bound")
        return 1

    ok = True

    # 1) health passthrough
    h = urllib.request.urlopen(f"http://127.0.0.1:{fwd_port}/health", timeout=5).read()
    print("health:", h.decode().strip())
    ok &= h == b'{"status":"ok"}'

    # 2) /metrics aliases
    m = urllib.request.urlopen(f"http://127.0.0.1:{fwd_port}/metrics", timeout=5).read().decode()
    for want in ("ds4_tokens_decoded_total 63264", 'ds4_tokens_prefilled_total{kind="cached"} 1355394',
                 "ds4_requests_inflight 16", "ds4_banks_total 16", "ds4_spec_accept_ratio 0.729",
                 "ds4_requests_waiting 0"):
        print(("  ok  " if want in m else "  MISS ") + want)
        ok &= want in m

    # 3) queued POST: two 503 rejections then success; watch the gauge mid-hold
    body = json.dumps({"model": "spark", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{fwd_port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    result = {}

    def post():
        t0 = time.time()
        d = json.load(urllib.request.urlopen(req, timeout=30))
        result["content"] = d["choices"][0]["message"]["content"]
        result["secs"] = time.time() - t0

    th = threading.Thread(target=post)
    th.start()
    while th.is_alive():
        try:
            mm = urllib.request.urlopen(f"http://127.0.0.1:{fwd_port}/metrics", timeout=2).read().decode()
            if "ds4_requests_waiting 1" in mm:
                observations["waiting_seen"] = True
                print("  ok  ds4_requests_waiting 1 observed mid-hold")
                break
        except Exception:
            pass
        time.sleep(0.1)
    th.join()
    print("queued POST ->", result.get("content"), f"in {result.get('secs', 0):.1f}s")
    ok &= result.get("content") == "held-then-served"
    ok &= observations["waiting_seen"]
    ok &= result.get("secs", 0) > 0.5  # it really waited through backoff

    fwd.terminate()
    try:
        out, _ = fwd.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        fwd.kill()
        out, _ = fwd.communicate()
    print("--- forwarder log ---")
    print("\n".join(l for l in out.splitlines() if "queue:" in l or "listening" in l))
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
