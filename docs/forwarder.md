# The optional forwarder

`scripts/ds41_fwd.py` is for the case where the API must be reachable from the LAN while the engine keeps its loopback-only rule. Rank 0 binds `127.0.0.1:<port>` and nothing else, by design ([running](running.md#4-configure-roce-and-launch)). The forwarder is a small asyncio TCP proxy in front of that port. Its main job is a wait queue: when every slot is busy it holds the request and serves it when a slot frees, instead of letting the engine's instant 503 reach a client that may not retry. It also answers `/metrics` in the names sparkDash parses, so the dash's tiles, including the queue count, light up. Standard library only, one file, no build.

```
LAN client ──> ds41_fwd (0.0.0.0:8020) ──> engine (127.0.0.1:8199)
```

## What it adds over a plain proxy

**A wait queue when every slot is busy.** When all slots are taken, the engine answers a POST to a generation endpoint with `503` immediately, having done no work: `{"error":"engine busy or admission rejected"}`. Clients without retry logic see a failure. The forwarder holds such a request (with the body already read) and retries with backoff (0.25 s growing to 2 s) until the engine admits it, at most `--max-wait` seconds (default 600). Retrying is safe because the rejection happens before any compute: the same request can be re-submitted byte for byte. The engine has no queue of its own, so this is the same property a waiting list inside the server would have.

Anything that is not this exact 503 passes through untouched. A held request that reaches `--max-wait` gets the engine's 503 relayed to the client.

**`/metrics` in the names sparkDash parses.** The engine publishes its own `ds41_*` exposition. [sparkDash](https://github.com/MiaAI-Lab/sparkDash) classifies the engine by `owned_by` and reads `ds4_*` series, so the forwarder answers `GET /metrics` with the engine's exposition plus translated aliases:

| Alias | From | Meaning |
| :--- | :--- | :--- |
| `ds4_tokens_decoded_total` | `ds41_emitted_tokens_total` | generated tokens |
| `ds4_tokens_prefilled_total{kind="computed"}` | `ds41_prefix_prefilled_tokens_total` | cold prefill tokens |
| `ds4_tokens_prefilled_total{kind="cached"}` | `ds41_prefix_reused_tokens_total` | prefix-cache hits |
| `ds4_requests_inflight` | `ds41_active_slots` | busy slots |
| `ds4_banks_total` | `ds41_slots_total` | total slots |
| `ds4_spec_accept_ratio` | `ds41_accepted_tokens_total` / `ds41_draft_tokens_total` | speculative acceptance |
| `ds4_requests_waiting` | the forwarder's own queue depth | requests held below |

Every number is a translation of something the engine already published (the queue depth is the forwarder's own count). A `ds41_*` series that is missing is simply not aliased, and the original exposition is passed through unchanged, so other scrapers see exactly what they saw before.

**A listen port that follows the engine.** The forwarder binds only while `/health` on the engine answers `200`, checks every 5 s, and releases the port the moment it does not. When the engine is down, the port is free: another server (a TensorFold recipe, anything) can bind it, and clients get a connection refused instead of a hung proxy.

## Run it

Foreground, for a try-out:

```
python3 scripts/ds41_fwd.py
```

Defaults: upstream `127.0.0.1:8199`, listen `0.0.0.0:8020`. Flags and their `DS41_FWD_*` environment equivalents:

| Flag | Env | Default | Meaning |
| :--- | :--- | :--- | :--- |
| `--upstream-host` | `DS41_FWD_UPSTREAM_HOST` | `127.0.0.1` | engine host |
| `--upstream-port` | `DS41_FWD_UPSTREAM_PORT` | `8199` | engine port |
| `--listen-host` | `DS41_FWD_LISTEN_HOST` | `0.0.0.0` | listen host |
| `--listen-port` | `DS41_FWD_LISTEN_PORT` | `8020` | listen port |
| `--max-wait` | `DS41_FWD_MAX_WAIT` | `600` | seconds to hold a full-slot POST |
| `--health-interval` | `DS41_FWD_HEALTH_INTERVAL` | `5` | seconds between /health checks |

As a systemd unit on the rank-0 host:

```ini
[Unit]
Description=ds41_fwd LAN forwarder
After=network.target

[Service]
ExecStart=/usr/bin/env python3 /opt/ds41-fast/scripts/ds41_fwd.py
Restart=always

[Install]
WantedBy=multi-user.target
```

Or in a container with host networking, mounting the script read-only:

```
docker run -d --name ds41-fwd --network host --restart unless-stopped \
  -v /opt/ds41-fast/scripts/ds41_fwd.py:/fwd/ds41_fwd.py:ro \
  <any python image> python3 /fwd/ds41_fwd.py
```

## What it does not do

- No TLS, no authentication: whatever reaches the listen port reaches the engine. Put it on a trusted network, or in front of it put something that does auth.
- No buffering of responses: streams relay chunk by chunk, so a long answer keeps streaming exactly as it would from the engine.
- No rewrites of requests or responses (apart from the `/metrics` aliases above): headers, bodies, streaming frames and errors are proxied byte for byte.

## Verifying it

```
curl http://<host>:8020/health          # the engine's health, unchanged
curl http://<host>:8020/v1/models       # the engine's model list, unchanged
curl http://<host>:8020/metrics | grep '^ds4_'   # the alias lines
```

For the queue: start more concurrent generations than the engine has slots. Clients through the forwarder wait and then succeed; against the engine directly the same request would have been a `503` at once. `ds4_requests_waiting` on `/metrics` counts the requests being held.

With sparkDash pointed at the forwarder's port, the LLM panel shows decode and prefill tok/s, slots busy of total, the token ledger, the prefix-cache hit rate, speculative acceptance, and (once requests queue) the waiting count.
