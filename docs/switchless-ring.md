# Switchless Four-Spark Ring (`dgx-spark-networking`)

**Status: strict opt-in since v0.7.4.** The stock switched transport is unchanged unless you build with `SPARKNET_DIR` and set `DS41_SPARKNET_MAP`.

The backend is [christopherowen/dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking) (`sparknet` `v0.7.0+`, Apache-2.0), a plain-C RoCE library. On a four-node cable ring it:

- registers the `GpuDirectRingAllocator` slab directly with the local ConnectX-7 HCAs (Direct-MR)
- writes to both physical neighbors, `(r+1)&3` and `(r+3)&3`, in one RDMA hop
- reaches the opposite rank, `r^2`, through a 64×256 KiB 3-tier cut-through relay on two paths (rail 0 clockwise, rail 1 counterclockwise)
- runs host-side Engram sparse A2A over `roce_ctx_t` with cut-through `ring4` relay
- carries rank 0 → worker control traffic over RDMA

## Build

Clone `dgx-spark-networking` `v0.7.0` (or newer) and pass `SPARKNET_DIR` explicitly (`SPARKNET_DIR` is empty by default, and the Makefile never searches for a checkout):

```bash
git clone --branch v0.7.0 https://github.com/christopherowen/dgx-spark-networking.git /path/to/dgx-spark-networking
make -B -j4 lib-cuda SPARKNET_DIR=/path/to/dgx-spark-networking
```

Without `SPARKNET_DIR` you get the stock switched library, with no Sparknet code or dependency. If you launch that library with `DS41_SPARKNET_MAP` or `DS41_TRANSPORT=sparknet` set, startup fails with a rebuild message.

## Configure and launch

1. Deploy the rebuilt `libds41_fast.so` to all four nodes.
2. Keep `DS41_PEERS` set to the four management LAN endpoints (`<mgmt-ip>:29610`) in rank order. Startup handshakes and cross-rank agreement use TCP.
3. Put the `sparknet` site map JSON at the same path on all four nodes. It defines `roce_peer_hcas` and `roce_subnets` for each rank. `sparknet topology discover` can generate it.
4. Add the Sparknet variables to `DS41_ENV` in `cluster.conf`. Keep the array on one line, because the launcher rejects multi-line arrays:

   ```bash
   DS41_ENV=(DS41_SPEC_K=5 DS41_ENGRAM_CACHE_MIB=8192 DS41_DRIVER_BURST_CAP_US=12000 DS41_SPARKNET_MAP=/path/to/nodes-ring4.local.json SPARKNET_ROCE_PROXY_CPU=fast SPARKNET_ROCE_QP_TIMEOUT=10)
   ```

5. Launch with `scripts/cluster_4x_start.sh --config cluster.conf`.

### Environment variables

Only `DS41_SPARKNET_MAP` is required.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DS41_SPARKNET_MAP` | — | Path to the four-rank topology JSON |
| `DS41_SPARKNET_TOPOLOGY` | Auto-detected | Override: `ring4`, `direct`, `switched` or `mesh4` |
| `DS41_SPARKNET_SINGLE_LANE_MAX_BYTES` | `24576` | Single-lane threshold for host collectives, up to `1048576`. Must match on all ranks |
| `SPARKNET_ROCE_TRAFFIC_CLASS` | `DS41_RDMA_TRAFFIC_CLASS` (or `0`) | RoCEv2 GRH traffic class (`0..255`); takes precedence over `DS41_RDMA_TRAFFIC_CLASS` when set |
| `DS41_RDMA_TRAFFIC_CLASS` | `0` | Shared RoCEv2 GRH traffic class (`0..255`) across switched and `sparknet` fabrics; set `106` for standard DSCP 26 / ECN / TC3 lossless PFC fabrics |
| `SPARKNET_ROCE_PROXY_CPU` | Set by `sparknet` | Relay thread CPU pinning, for example `fast` |
| `SPARKNET_ROCE_QP_TIMEOUT` | Set by `sparknet` | Queue pair timeout, for example `10` |
| `SPARKNET_ROCE_HOST_WAKE` | `1` (set by `ds41-fast`) | Event-driven futex parking for `host_ctx_` so idle CPU stays near 0%; set `0` to disable |

### Startup checks

Startup fails closed in either case:

- **A required ring path is off.** Sparknet needs `DS41_RING_DIRECT`, `DS41_RING_ZERO_COPY`, `DS41_RING_PREFILL_RS` and `DS41_RING_PREFILL_AG`. All four default to `1`.
- **The ranks disagree.** Topology, stripe count, single-lane threshold, slab size and slab layout checksum must match on all four ranks.

## How it integrates

`SparknetRingMesh` implements `IRingTransport` with `supports_direct_mr() == true`. `GpuDirectRingProxy::start()` reads the topology once into `is_ring4_`, so switched runs make no per-operation topology call.

| Part | Behavior on the ring |
| :--- | :--- |
| Pairwise phase 0 | Writes to `rank^1` and `rank^3` at the same time on separate HCAs |
| Pairwise phase 1 | Sends to `rank^2`, split 50/50 across the two relay directions |
| Host collectives | Engram gather and sparse A2A, argmax and BlockVerify small AllGather use a separate `roce_ctx_t` |
| Reduction order | `((r0 + r1) + (r2 + r3))`, `0-ULP` canonical with `BINV=1` |

These GPU fast paths stay active:

- PDL fused mHC epilogues and DSpark fused mHC
- 2-wave and 4-wave Wormhole RoCE
- Direct-MR decode and QKV
- Prefill W2 Direct-MR band overlap
- Fused Indexer A2A
- RDMA step control

## Cable and address plan

Use both QSFP ports on each Spark and four 200G QSFP DAC cables. Port 0 goes to the next rank, port 1 to the previous one.

**Every cable needs two subnets.** Each QSFP port shows up as two network devices, because it sits on two PCIe links (`rocep1s0f0` and `roceP2p1s0f0` on port 0, `rocep1s0f1` and `roceP2p1s0f1` on port 1). One of them carries only about half of the 200G, so give both an address and list both in the map. These example addresses follow the `dgx-spark-networking` scheme; the last number is the rank plus one:

| Cable | First device pair (`rocep1s0f0` → `rocep1s0f1`) | Second device pair (`roceP2p1s0f0` → `roceP2p1s0f1`) |
| :--- | :--- | :--- |
| Rank 0 → 1 | `10.12.1.1` → `10.12.1.2` | `10.12.2.1` → `10.12.2.2` |
| Rank 1 → 2 | `10.23.1.2` → `10.23.1.3` | `10.23.2.2` → `10.23.2.3` |
| Rank 2 → 3 | `10.34.1.3` → `10.34.1.4` | `10.34.2.3` → `10.34.2.4` |
| Rank 3 → 0 | `10.14.1.4` → `10.14.1.1` | `10.14.2.4` → `10.14.2.1` |

All are `/24` networks with MTU 9000 and no IPv6. The matching map entries for rank 0:

```json
"roce_peer_hcas": {"1": ["rocep1s0f0", "roceP2p1s0f0"],
                   "3": ["rocep1s0f1", "roceP2p1s0f1"]},
"roce_subnets": {"rocep1s0f0": "10.12.1.0/24", "roceP2p1s0f0": "10.12.2.0/24",
                 "rocep1s0f1": "10.14.1.0/24", "roceP2p1s0f1": "10.14.2.0/24"}
```

The other ranks follow the same pattern. `sparknet topology discover` writes the whole map for you, and `sparknet topology validate` checks it. See the [topology guide](https://github.com/christopherowen/dgx-spark-networking/blob/main/docs/topology.md).

## Verify

1. **Host tests:** run `make -j8 test-all && make -j8 test-asan`. `test_sparknet_config_host` covers map parsing and malformed JSON. `test_gpu_direct_ring_host` checks that ring4 AllGather makes no opposite-rank writes.
2. **Hardware:** start the cluster. Each rank should log `sparknet Direct-MR RoCE mesh (ring4=1, ...)` and then `READY`.
3. **Exactness:** keep `DS41_BATCH_INVARIANT_EXACT=1` and run `tools/bench_full_suite.py --mode qualify` to check batch invariance. For `0-ULP` parity, compare the output with a switched run on identical inputs.
