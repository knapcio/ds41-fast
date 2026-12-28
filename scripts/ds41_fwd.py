#!/usr/bin/env python3
"""An optional forwarder in front of the rank-0 loopback HTTP port.

The engine binds 127.0.0.1 only (a hard rule of the launcher). This script is
for the case where something on the LAN, or a dash on another box, needs to
reach the API: it listens on a LAN address and proxies to 127.0.0.1:8199.

It stays out of the way when it is not wanted:

- It binds the listen port only while /health on the engine answers 200, and
  releases the port the moment it does not, so nothing else is blocked from
  that port while the engine is down.
- GET /metrics answers with the engine's own exposition plus the ds4_* names
  sparkDash's LLMProbe parses (it classifies the engine by owned_by and reads
  ds4_* series). Everything is a translation of numbers the engine already
  publishes; nothing is invented. A server without the ds41_* series simply
  gets no alias lines.
- A POST to a generation endpoint that is refused because every slot is busy
  (the engine answers 503 at once, no work done, body
  {"error":"engine busy or admission rejected"}) is held and retried with
  backoff until the engine admits it, so a client without its own retry
  logic waits like it would on a server with a built-in queue. Other
  statuses, methods and paths are proxied byte for byte.

  python3 scripts/ds41_fwd.py --listen-port 8020

Standard library only.
"""
import argparse
import asyncio
import os
import re
import time

UP_HOST = os.environ.get("DS41_FWD_UPSTREAM_HOST", "127.0.0.1")
UP_PORT = int(os.environ.get("DS41_FWD_UPSTREAM_PORT", "8199"))
LISTEN_HOST = os.environ.get("DS41_FWD_LISTEN_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("DS41_FWD_LISTEN_PORT", "8020"))
INTERVAL = float(os.environ.get("DS41_FWD_HEALTH_INTERVAL", "5"))

QUEUE_PATHS = (
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/responses",
)
QUEUE_MAX_WAIT_S = float(os.environ.get("DS41_FWD_MAX_WAIT", "600"))
QUEUE_BACKOFF = (0.25, 0.5, 1.0, 1.0, 2.0)  # seconds; the last value repeats

# The admission-rejection 503 body is generic; the active_slots detail appears
# in the rank log, not in the HTTP body. Only this exact shape is retried;
# every other 503 (memory growth, vision, anything unknown) passes through.
ADMISSION_RE = re.compile(
    rb"engine busy or admission rejected|active_slots=\d+\s*>=\s*max_slots"
)
METRIC_RE_CACHE = {}

state = {"server": None}
# requests currently held in the queue, exposed as ds4_requests_waiting
QUEUE_STATE = {"waiting": 0}


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


async def health():
    try:
        r, w = await asyncio.wait_for(asyncio.open_connection(UP_HOST, UP_PORT), 2.0)
        w.write(b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n")
        await w.drain()
        data = await asyncio.wait_for(r.read(4096), 3.0)
        w.close()
        try:
            await w.wait_closed()
        except Exception:
            pass
        return b" 200 " in data.split(b"\r\n", 1)[0]
    except Exception:
        return False


async def pipe(src, dst, chunk=262144):
    try:
        while True:
            b = await src.read(chunk)
            if not b:
                break
            dst.write(b)
            await dst.drain()
    except Exception:
        pass
    finally:
        try:
            dst.close()
        except Exception:
            pass


# ---------------------------------------------------------------- metrics --
_last_metrics = {"t": 0.0, "decoded": None, "prefilled": None}


def _metric_val(txt, name):
    key = METRIC_RE_CACHE.get(name)
    if key is None:
        key = re.compile(r"^" + re.escape(name) + r"(?:\{[^}]*\})?\s+([\d.eE+-]+)\s*$", re.M)
        METRIC_RE_CACHE[name] = key
    m = key.search(txt)
    return float(m.group(1)) if m else None


def translate_metrics(body_txt):
    """Return the ds4_* alias lines for a ds41_* exposition."""
    out = []
    decoded = _metric_val(body_txt, "ds41_emitted_tokens_total")
    prefill_computed = _metric_val(body_txt, "ds41_prefix_prefilled_tokens_total")
    prefill_cached = _metric_val(body_txt, "ds41_prefix_reused_tokens_total")
    active = _metric_val(body_txt, "ds41_active_slots")
    slots_total = _metric_val(body_txt, "ds41_slots_total")
    draft = _metric_val(body_txt, "ds41_draft_tokens_total")
    accepted = _metric_val(body_txt, "ds41_accepted_tokens_total")

    if decoded is not None:
        out.append("# TYPE ds4_tokens_decoded_total counter")
        out.append(f"ds4_tokens_decoded_total {decoded}")
    if prefill_computed is not None:
        out.append("# TYPE ds4_tokens_prefilled_total counter")
        out.append(f'ds4_tokens_prefilled_total{{kind="computed"}} {prefill_computed}')
    if prefill_cached is not None:
        out.append(f'ds4_tokens_prefilled_total{{kind="cached"}} {prefill_cached}')
    if active is not None:
        out.append("# TYPE ds4_requests_inflight gauge")
        out.append(f"ds4_requests_inflight {active}")
    if slots_total is not None:
        out.append("# TYPE ds4_banks_total gauge")
        out.append(f"ds4_banks_total {slots_total}")
    if draft:
        ratio = (accepted or 0.0) / draft
        out.append("# TYPE ds4_spec_accept_ratio gauge")
        out.append(f"ds4_spec_accept_ratio {ratio:.6f}")
    # this forwarder's own queue depth, in the same namespace, but only when
    # the upstream really is a ds41 engine (a ds41_* series was found)
    if any(v is not None for v in (decoded, prefill_computed, prefill_cached, active, slots_total, draft)):
        out.append("# TYPE ds4_requests_waiting gauge")
        out.append(f"ds4_requests_waiting {QUEUE_STATE['waiting']}")

    # informational rolling-rate gauges; a dash prefers the counters above
    now = time.time()
    lm = _last_metrics
    if decoded is not None and lm["decoded"] is not None and 0 < now - lm["t"] < 90:
        dt = now - lm["t"]
        out.append("# TYPE ds4_decode_tok_s gauge")
        out.append(f"ds4_decode_tok_s {max(0.0, (decoded - lm['decoded']) / dt):.2f}")
        if prefill_computed is not None and lm["prefilled"] is not None:
            out.append("# TYPE ds4_prefill_tok_s gauge")
            out.append(f"ds4_prefill_tok_s {max(0.0, (prefill_computed - lm['prefilled']) / dt):.2f}")
    if decoded is not None:
        lm.update(t=now, decoded=decoded, prefilled=prefill_computed)
    return "\n".join(out)


async def fetch_upstream_metrics():
    r, w = await asyncio.wait_for(asyncio.open_connection(UP_HOST, UP_PORT), 5.0)
    w.write(b"GET /metrics HTTP/1.0\r\nHost: localhost\r\nConnection: close\r\n\r\n")
    await w.drain()
    data = b""
    while True:
        chunk = await asyncio.wait_for(r.read(65536), 10.0)
        if not chunk:
            break
        data += chunk
    try:
        w.close()
    except Exception:
        pass
    if b"\r\n\r\n" not in data:
        return ""
    return data.split(b"\r\n\r\n", 1)[1].decode("utf-8", "replace")


async def serve_metrics(client_w):
    try:
        body_txt = await fetch_upstream_metrics()
        aliases = translate_metrics(body_txt)
        payload = (body_txt.rstrip("\n") + "\n" + aliases + "\n").encode()
    except Exception as e:
        log(f"/metrics upstream fetch failed: {e}")
        payload = b""
    hdr = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/plain; version=0.0.4\r\n"
        b"Content-Length: " + str(len(payload)).encode() + b"\r\n"
        b"Connection: close\r\n\r\n"
    )
    try:
        client_w.write(hdr + payload)
        await client_w.drain()
    except Exception:
        pass
    finally:
        try:
            client_w.close()
        except Exception:
            pass


# ------------------------------------------------------------------ proxy --
async def read_head(r):
    """Read from the client until the end of the HTTP headers.

    Returns (raw_bytes_read, head_text) or (None, None) on an early close.
    """
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = await r.read(8192)
        if not chunk:
            return None, None
        buf += chunk
        if len(buf) > 262144:
            return None, None
    head = buf.split(b"\r\n\r\n", 1)[0].decode("latin-1", "replace")
    return buf, head


def parse_head(head):
    first = head.split("\r\n", 1)[0]
    parts = first.split()
    if len(parts) < 2:
        return None, None
    method, target = parts[0].upper(), parts[1]
    path = target.split("?", 1)[0]
    clen = None
    for line in head.split("\r\n")[1:]:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        if k.strip().lower() == "content-length":
            try:
                clen = int(v.strip())
            except ValueError:
                clen = None
    return (method, path), clen


async def upstream_response_head(up_r):
    """Read the upstream response head (status line + headers).

    Returns (head_bytes, status_code, content_length, rest_bytes). A cold
    generation can take minutes before the head arrives, so there is no short
    timeout here; the connection-level timeouts bound the failure modes.
    """
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = await up_r.read(8192)
        if not chunk:
            return None, None, None, None
        buf += chunk
        if len(buf) > 262144:
            return None, None, None, None
    head, rest = buf.split(b"\r\n\r\n", 1)
    head_txt = head.decode("latin-1", "replace")
    status = None
    try:
        status = int(head_txt.split(" ", 2)[1])
    except (IndexError, ValueError):
        status = None
    clen = None
    for line in head_txt.split("\r\n")[1:]:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        if k.strip().lower() == "content-length":
            try:
                clen = int(v.strip())
            except ValueError:
                clen = None
    return head + b"\r\n\r\n", status, clen, rest


async def handle(client_r, client_w):
    try:
        raw, head = await read_head(client_r)
        if raw is None:
            return
        parsed, clen = parse_head(head) if head else (None, None)
        if parsed is None:
            await blind_pipe(client_r, client_w, raw)
            return
        method, path = parsed

        if method == "GET" and path == "/metrics":
            await serve_metrics(client_w)
            return

        if method == "POST" and path in QUEUE_PATHS and clen is not None and clen <= 8 * 1024 * 1024:
            await queued_post(client_r, client_w, raw, clen)
            return

        await blind_pipe(client_r, client_w, raw)
    except Exception as e:
        log(f"handle error: {e!r}")
    finally:
        try:
            client_w.close()
        except Exception:
            pass


async def blind_pipe(client_r, client_w, prefix=b""):
    """Relay bytes in both directions, pushing the already-read prefix."""
    try:
        up_r, up_w = await asyncio.wait_for(asyncio.open_connection(UP_HOST, UP_PORT), 5.0)
    except Exception:
        return
    if prefix:
        up_w.write(prefix)
        await up_w.drain()
    await asyncio.gather(pipe(client_r, up_w), pipe(up_r, client_w))


async def _queued_post_inner(client_r, client_w, raw, clen, qstate):
    """POST with a small body: hold and retry the admission 503."""
    # read the full request body first
    request = raw
    need = clen - (len(raw) - len(raw.split(b"\r\n\r\n", 1)[0]) - 4)
    while need > 0:
        chunk = await client_r.read(min(need, 262144))
        if not chunk:
            break
        request += chunk
        need -= len(chunk)
    if need > 0:
        # truncated request: relay what we have
        await blind_pipe(client_r, client_w, request)
        return

    deadline = time.monotonic() + QUEUE_MAX_WAIT_S
    attempt = 0
    while True:
        attempt += 1
        try:
            up_r, up_w = await asyncio.wait_for(asyncio.open_connection(UP_HOST, UP_PORT), 5.0)
        except Exception:
            await asyncio.sleep(1.0)
            if time.monotonic() >= deadline:
                respond_503_unavailable(client_w)
                return
            continue
        up_w.write(request)
        await up_w.drain()
        head, status, clen_up, rest = await upstream_response_head(up_r)
        if head is None:
            try:
                up_w.close()
            except Exception:
                pass
            await asyncio.sleep(1.0)
            if time.monotonic() >= deadline:
                respond_503_unavailable(client_w)
                return
            continue

        if status == 503:
            # read a bounded amount of the rejection body to classify it
            body = rest
            if clen_up is not None and clen_up <= 8192:
                while len(body) < clen_up:
                    chunk = await asyncio.wait_for(up_r.read(clen_up - len(body)), 30.0)
                    if not chunk:
                        break
                    body += chunk
            if ADMISSION_RE.search(body) and time.monotonic() < deadline:
                try:
                    up_w.close()
                except Exception:
                    pass
                if not qstate["held"]:
                    qstate["held"] = True
                    QUEUE_STATE["waiting"] += 1
                backoff = QUEUE_BACKOFF[min(attempt - 1, len(QUEUE_BACKOFF) - 1)]
                log(f"queue: admission rejected (slots busy), holding request "
                    f"(attempt {attempt}, retry in {backoff}s)")
                await asyncio.sleep(backoff)
                continue
            # a different 503, or the deadline passed: pass it through
            client_w.write(head + body)
            try:
                await client_w.drain()
            except Exception:
                pass
            if clen_up is None or len(body) < clen_up:
                await pipe(up_r, client_w)
            try:
                up_w.close()
            except Exception:
                pass
            try:
                client_w.close()
            except Exception:
                pass
            return

        # any other status: relay head + what was already read, then stream
        client_w.write(head + rest)
        try:
            await client_w.drain()
        except Exception:
            return
        await asyncio.gather(
            pipe(up_r, client_w),
            pipe(client_r, up_w),
        )
        return


async def queued_post(client_r, client_w, raw, clen):
    """Track held requests so /metrics can expose the queue depth."""
    qstate = {"held": False}
    try:
        return await _queued_post_inner(client_r, client_w, raw, clen, qstate)
    finally:
        if qstate["held"]:
            QUEUE_STATE["waiting"] -= 1


def respond_503_unavailable(client_w):
    body = b'{"error":{"message":"ds41_fwd queue: upstream unavailable after retries","type":"upstream_error"}}'
    hdr = (
        b"HTTP/1.1 503 Service Unavailable\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: " + str(len(body)).encode() + b"\r\n"
        b"Connection: close\r\n\r\n"
    )
    try:
        client_w.write(hdr + body)
    except Exception:
        pass


async def main():
    global UP_HOST, UP_PORT, LISTEN_HOST, LISTEN_PORT, QUEUE_MAX_WAIT_S, INTERVAL
    ap = argparse.ArgumentParser(
        description="LAN forwarder for the rank-0 loopback HTTP port, with "
                    "sparkDash-compatible /metrics and a wait queue when every slot is busy.",
    )
    ap.add_argument("--upstream-host", default=UP_HOST, help="engine host (default: %(default)s)")
    ap.add_argument("--upstream-port", type=int, default=UP_PORT, help="engine port (default: %(default)s)")
    ap.add_argument("--listen-host", default=LISTEN_HOST, help="listen host (default: %(default)s)")
    ap.add_argument("--listen-port", type=int, default=LISTEN_PORT, help="listen port (default: %(default)s)")
    ap.add_argument("--max-wait", type=float, default=QUEUE_MAX_WAIT_S,
                    help="seconds a full-slot POST is held before the 503 is returned (default: %(default)s)")
    ap.add_argument("--health-interval", type=float, default=INTERVAL,
                    help="seconds between engine /health checks (default: %(default)s)")
    args = ap.parse_args()
    UP_HOST, UP_PORT = args.upstream_host, args.upstream_port
    LISTEN_HOST, LISTEN_PORT = args.listen_host, args.listen_port
    QUEUE_MAX_WAIT_S, INTERVAL = args.max_wait, args.health_interval

    log(f"ds41_fwd starting (up={UP_HOST}:{UP_PORT} listen={LISTEN_HOST}:{LISTEN_PORT})")
    while True:
        if await health():
            if state["server"] is None:
                state["server"] = await asyncio.start_server(handle, LISTEN_HOST, LISTEN_PORT)
                log(f"listening on {LISTEN_HOST}:{LISTEN_PORT} (engine up)")
        else:
            if state["server"] is not None:
                state["server"].close()
                await state["server"].wait_closed()
                state["server"] = None
                log("engine down: released port")
        await asyncio.sleep(INTERVAL)


if __name__ == "__main__":
    asyncio.run(main())
