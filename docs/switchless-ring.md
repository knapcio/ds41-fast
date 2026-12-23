# Four Sparks in a Cable Ring (TP=4, `dgx-spark-networking`)

*This page has only what is specific to this ring. The steps that all topologies share are in [Running ds41-fast](running.md). With a switch, see [tp4.md](tp4.md); with three Sparks, [tp3.md](tp3.md).*

**Status: strict opt-in since v0.7.4.** The stock switched transport is unchanged unless you build with `SPARKNET_DIR` and set `DS41_SPARKNET_MAP`.

The backend is [christopherowen/dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking) (`sparknet`, Apache-2.0) by Christopher Owen, a plain-C RoCE library. On a four-node cable ring it:

- registers the `GpuDirectRingAllocator` slab directly with the local ConnectX-7 HCAs (Direct-MR)
- writes to both physical neighbors, `(r+1)&3` and `(r+3)&3`, in one RDMA hop
- reaches the opposite rank, `r^2`, through a 64×256 KiB 3-tier cut-through relay on two paths (rail 0 clockwise, rail 1 counterclockwise)
- runs host-side Engram sparse A2A over `roce_ctx_t` with cut-through `ring4` relay
- carries rank 0 → worker control traffic over RDMA

## Build

**Use `dgx-spark-networking` `v0.8.0`.** Pass its path explicitly, the Makefile never searches for a checkout:

```bash
git clone --branch v0.8.0 https://github.com/christopherowen/dgx-spark-networking.git /path/to/dgx-spark-networking
make -B -j4 lib-cuda SPARKNET_DIR=/path/to/dgx-spark-networking
```

**With the optional CUDA 13.5.79 build** (the build behind our published numbers): append `SPARKNET_DIR=/path/to/dgx-spark-networking` to the 13.5 `make` line in [running.md](running.md#optional-side-by-side-cuda-13579-build-ptx-9192) and deploy `build-135/libds41_fast.so`. The command above makes a CUDA 13.0 library in `build/`.

| `sparknet` | Use it? |
| :--- | :--- |
| Before `v0.7.0` | No, the build stops with an error |
| `v0.7.0` to `v0.8.0` | Yes. The relay code is the same in all of them, and it is the code the ring reports in [#18](https://github.com/knapcio/ds41-fast/issues/18) were measured with |
| `v0.9.0` and later | Still recommend `v0.8.0`. In `v0.9.0+`, the relay thread sleeps when idle and data from a neighbor does not wake it when `host_wake` is on. `ds41-fast` forces `host_wake=0` on `ring4` for every `sparknet` version `>= v0.9.0` (before `roce_mesh_create()`, and re-asserted after `roce_mesh_start()` and `roce_start()`) to prevent stalls. The cost is small: the relay polls every ≤3&nbsp;ms when idle, so the first relayed write after an idle period can wait up to 3&nbsp;ms |

Build all four nodes against the same `sparknet` release. The nodes compare release, ABI and connection record sizes first, and startup stops with `sparknet cross-rank wire config mismatch` if they differ. A node that does not answer during this exchange stops startup after 60&nbsp;s.

If the RoCE mesh fails while the cluster runs, the session stops with `the RDMA control channel failed`. It does not continue over TCP, because a node could then run commands in the wrong order. Restart the cluster on all nodes.

Without `SPARKNET_DIR` you get the stock switched library, with no Sparknet code or dependency. If you launch that library with `DS41_SPARKNET_MAP` or `DS41_TRANSPORT=sparknet` set, startup fails with a rebuild message.

## Configure and launch

1. Deploy the rebuilt `libds41_fast.so` to all four nodes.
2. Keep `DS41_PEERS` set to the four management LAN endpoints (`<mgmt-ip>:29610`) in rank order. They carry startup handshakes and those control commands over TCP that do not fit the 4,080 bytes of a `sparknet` control slot. Every longer prompt chunk is one of them, up to 1.25 MB per node, which takes noticeable time if the management network is Wi-Fi; the opt-in [`DS41_ROCE_PREFILL_CTRL=1`](tuning.md) sends them over the ring. `DS41_VERBS` is not used on the ring; leave it at its default.
3. Put the `sparknet` node map (JSON) at the same absolute path (no `~`) on all four nodes. See [the address plan](#cable-and-address-plan) below.
4. Add the Sparknet variables to `DS41_ENV` in `cluster.conf`. Keep the array on one line, because the launcher rejects multi-line arrays:

   ```bash
   DS41_ENV=(DS41_SPEC_K=5 DS41_ENGRAM_CACHE_MIB=8192 DS41_DRIVER_BURST_CAP_US=12000 DS41_SPARKNET_MAP=/path/to/nodes-ring4.local.json SPARKNET_ROCE_PROXY_CPU=fast SPARKNET_ROCE_QP_TIMEOUT=10)
   ```

5. Launch with `scripts/cluster_start.sh --config cluster.conf`.

### Environment variables

Only `DS41_SPARKNET_MAP` is required.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DS41_SPARKNET_MAP` | — | Absolute path (no `~`) to the four-rank topology JSON |
| `DS41_SPARKNET_TOPOLOGY` | Auto-detected | `ring4`, or `direct`/`switched` if the map has routes to all three peers. `mesh4` (forwarding by the NIC) is not supported |
| `DS41_SPARKNET_SINGLE_LANE_MAX_BYTES` | `24576` | Single-lane threshold for host collectives, up to `1048576`. Must match on all ranks |
| `SPARKNET_ROCE_PROXY_CPU` | Host thread not pinned | Set it to `fast`: the host thread gets its own fast core. The relay thread already defaults to `fast` when the variable is unset |
| `SPARKNET_ROCE_QP_TIMEOUT` | `14` | Queue pair timeout as a power of two. `10` (about 4&nbsp;ms) recovers faster from a lost packet |
| `SPARKNET_ROCE_HOST_WAKE` | `1` on safe builds; forced `0` on `ring4` with `sparknet >= v0.9.0` | The host thread sleeps after 0.5&nbsp;s without work, which keeps an idle node cool. It stays awake while tokens are generated, so this costs nothing per step. On `ring4` with `sparknet >= v0.9.0`, `ds41-fast` forces `host_wake=0` before `roce_mesh_create()` and re-asserts it after `roce_mesh_start()` and `roce_start()` so the relay thread cannot oversleep. The relay then polls every ≤3&nbsp;ms when idle |
| `DS41_RDMA_TRAFFIC_CLASS`, `SPARKNET_ROCE_TRAFFIC_CLASS` | `0` | Leave at `0`. Direct cables need no PFC or ECN; the value `106` is for switches. The second variable wins if both are set |

### Startup checks

Startup fails closed in either case:

- **A required ring path is off.** Sparknet needs `DS41_RING_DIRECT`, `DS41_RING_ZERO_COPY` and `DS41_RING_PREFILL_AG`, and `DS41_RING_PREFILL_RS` only when sequence-parallel prefill is on. All four default to `1`.
- **The ranks disagree.** Topology, stripe count, single-lane threshold, slab size and slab layout checksum must match on all four ranks.

## How it integrates

`SparknetRingMesh` implements `IRingTransport` with `supports_direct_mr() == true`. `GpuDirectRingProxy::start()` reads the topology once into `is_ring4_`, so switched runs make no per-operation topology call.

| Part | Behavior on the ring |
| :--- | :--- |
| Pairwise phase 0 | Writes to `rank^1` and `rank^3` at the same time on separate HCAs |
| Pairwise phase 1 | Sends to `rank^2`, split 50/50 across the two relay directions |
| Host collectives | Engram gather and sparse A2A, argmax and BlockVerify small AllGather use a separate `roce_ctx_t` |
| Reduction order | `((r0 + r1) + (r2 + r3))`, `0-ULP` canonical with `BINV=1` |

The GPU fast paths are the same as with a switch, and startup fails if Direct-MR is not available:

- PDL fused mHC epilogues and DSpark fused mHC
- 2-wave and 4-wave Wormhole RoCE
- Direct-MR decode and QKV
- Prefill W2 Direct-MR band overlap
- Fused Indexer A2A
- RDMA step control
- mHC side stream, L2 prefetch windows and [early decode work](tuning.md#decode-kernel--pipeline-defaults). The early Engram all-gather uses the separate `roce_ctx_t`

Since v0.10.0 the six fast-profile flags (`DS41_C1_MOE_PDL_REDASYNC`, `DS41_DSPARK_MOE_M3_PDL`, `DS41_PF_SCRATCH`, `DS41_PREFILL_SWA_BOUNDARY_AG`, `DS41_W2_DECOUPLED_TX=2`, `DS41_PREFILL_PAIRED_32K_W1W3`) are on by default, also on `ring4`. They were checked for `ring4` by code review, but not yet benchmarked on a physical ring. If you troubleshoot a ring, turn them off one at a time with `=0` in `DS41_ENV`. With `DS41_PREFILL_SWA_BOUNDARY_AG=1` the SWA exchange moves to the small path, whose `rank^2` leg uses the CPU relay unless `DS41_RING4_SPARSE_SWA=1` is set (next section).

`DS41_VISION_ROCE_BCAST=1` is withheld automatically on `ring4`: image features go to the workers over TCP, and local vision staging stays on the stock path. To send them over RoCE, set `DS41_RING4_VISION_ROCE=1` on all four nodes. It splits each chunk between the two directions of the ring and uses direct cables only. It is tested on the host, but not yet timed on a physical ring.

## Opt-in prefill all-gather tuning

Large prefill all-gathers already go around the ring in both directions, three hops each. Three settings change how, all off by default. They give the same output bits and do nothing with three nodes or behind a switch:

```bash
DS41_RING4_AG_MIN_BYTES=131072 DS41_RING4_AG_ARRIVAL_UNPACK=1 DS41_RING4_AG_WAVE_KB=2048
```

- `DS41_RING4_AG_MIN_BYTES` lets all-gathers below 512&nbsp;KiB per rank take this path too, which spares them the relay to the opposite rank. Reduce-scatter, all-to-all and W2 keep their limit.
- `DS41_RING4_AG_ARRIVAL_UNPACK=1` unpacks the rows of the opposite rank first. They land after the second hop, those of the neighbors after the third.
- `DS41_RING4_AG_WAVE_KB` forwards parts above twice this size in waves instead of whole halves.

The first and the last must be equal on all four ranks, otherwise startup fails. None of them has been timed on a physical ring yet, so compare them one at a time. Details are in [tuning.md](tuning.md#rocev2-transport).

## Paired reduce-scatter (`DS41_RING4_PAIRED_RS=1`)

After the MoE matrix product W2, prefill adds the FP32 operands of the four ranks and rounds the sum to BF16. By default every rank sends a quarter to each of the three others, and the quarter for `rank^2` goes through a neighbour's CPU relay. The canonical sum is `((r0 + r1) + (r2 + r3))`, and both inner pairs share a cable, so the relay is not needed:

| Stage | Cable | What travels |
| :--- | :--- | :--- |
| 1 | `0 ⇄ 1`, `2 ⇄ 3` | Raw FP32 operands for the partner's quarter and for the quarter that the partner forms pair sums for |
| on the GPU | | `p01 = r0 + r1` or `p23 = r2 + r3` in FP32 |
| 2 | `0 ⇄ 3`, `1 ⇄ 2` | The FP32 pair sums |
| on the GPU | | `p01 + p23` in FP32, then one rounding to BF16 |

- **Output:** the same bytes as without the switch. Nothing is rounded to BF16 before the last sum, and the operand order is kept.
- **Traffic:** each rank sends 3 quarters. By default it sends 3 and relays 1. The cable between partners still carries 2 quarters each way, as before, so the gain depends on what limits your nodes: up to 25% of the wire time if it is the total per node, little or nothing if it is a single cable. This is arithmetic, not a measurement.
- **Cost:** five more kernel launches per band, and the proxy waits for the GPU between the two stages. Both stages run in two halves, so they overlap.
- **Scope:** bands above `DS41_ROCE_PAIRWISE_MIN_BYTES` (512 KiB per rank). Smaller ones, and the CDFP16 exchanges (`DS41_CDFP16_RS`, `DS41_W2_DIRECT_MR_CDFP16`), still use the relay.
- **Startup:** set it on all four ranks. Ranks that disagree refuse to start. The log says `DS41_RING4_PAIRED_RS=1: prefill reduce-scatters above ...` when it is active. With a switch or three nodes it does nothing.
- **State:** checked with host tests, and with the kernels in a CPU emulator. It has not run on a GPU or a physical ring yet. On one Spark, `make test-ring4-paired-rs-gpu` checks the kernels. Compare prefill speed with and without it before you keep it on.

## Opt-in transfers without the CPU relay

There is no cable to `rank^2`. A write to it passes through a neighbor's CPU relay and uses two cables, so an all-gather of `S` bytes per rank costs `4S` of traffic per rank. All-gathers of raw bytes above 512&nbsp;KiB already avoid that. These two switches do the same for smaller ones. Both are off by default. **Neither has been timed or run on a physical ring yet**; host tests check every byte and the traffic on a simulated ring.

| Variable | Default | With it on |
| :--- | :--- | :--- |
| `DS41_RING4_BF16_AG_MIN_BYTES` | `0` (off) | BF16 all-gathers with at least this many bytes per rank send to the two neighbors only, and each neighbor passes one half on to the opposite rank straight from its receive buffer: `3S` per rank, 25% less, and no relay. Try `16384` or `32768`; the largest value is `16777216` |
| `DS41_RING4_SPARSE_SWA` | `0` (off) | The SWA boundary exchange of prefill (`DS41_PREFILL_SWA_BOUNDARY_AG=1`) sends only what is read: `0→1`, `1→2`, `2→3`, `3→0`, `3→2`, and rank 3's rows through rank 2 to rank 1. That is 405,504 bytes instead of 1,081,344 per exchange (62.5% less), plus twelve 8-byte tokens |

- **What counts for the threshold:** the bytes one rank contributes to one gather. That is `896 × rows` for QKV, `12,800 × rows` for the sharded Engram projection, `1,280 × rows` for each wave of a 2560+2560 Wormhole AllReduce and `640 × rows` for each of four waves. With `16384`, QKV starts at 19 rows, the 2560+2560 AllReduce at 13 and the four-wave one at 26. The BF16 half of the older two-round AllReduce (`RS_F32_AG_BF16_2ROUND`) is not covered.
- **Cost:** the opposite rank's data arrives after two sends instead of one relayed one, and the ring proxy thread does the forwarding. While it adds up a Wormhole wave it cannot forward another, so measure before you keep it on.
- **Agreement:** set the same values on all four nodes. Startup stops if they differ. When both are off, the startup digest is the same as before. On a switched cluster and with three nodes both are ignored.
- The start log prints `ring4 options:` when one of them is on. Output is bit-identical, because only the route of the bytes changes.

## Opt-in low-CPU and power tuning

By default, host polling loops spin for lowest latency (`DS41_HOST_WFET=0`, `DS41_RING_RSAG_HELPER_SPIN_MS=50`, `DS41_DECODE_BLOCKING_SYNC=0`). On switchless `ring4` or thermally constrained clusters where lower host CPU utilization and power draw matter more than a small wake-up latency trade-off, add these opt-in variables to `DS41_ENV` (timing-only, `0-ULP` bit-identical output):

```bash
DS41_HOST_WFET=1 DS41_HOST_WFET_MASK=7 DS41_HOST_WFET_SPIN_NS=20000 DS41_HOST_WFET_NS=1000 DS41_RING_RSAG_HELPER_SPIN_MS=2
```

- `DS41_HOST_WFET=1` enables ARM64 `FEAT_WFxT` (`WFET`) hardware-timed waits in host polling loops (falls back to spinning automatically if `HWCAP2_WFXT` is absent). `DS41_HOST_WFET_MASK=7` covers the ring proxy / RSAG pool, worker control spin, and Engram draft-prefetch waits, entering `WFET` after `DS41_HOST_WFET_SPIN_NS=20000` (20&nbsp;µs) with a `DS41_HOST_WFET_NS=1000` (1&nbsp;µs) timeout quantum.
- `DS41_RING_RSAG_HELPER_SPIN_MS=2` shortens the Direct-MR RSAG helper pool active-spin window from `50`&nbsp;ms to `2`&nbsp;ms before parking on its condition variable, independently of proxy `DS41_RING_IDLE_SPIN_MS`.
- Optionally add `DS41_DECODE_BLOCKING_SYNC=1` to create targeted long decode and DSpark draft host completion events (`ev_fwd_out_`, `ev_auto_seed_out_`, `ev_decode_out_blocking_`) with `cudaEventBlockingSync` instead of busy-waiting. Keep it at `0` when targeting peak single-stream latency.

## Cable and address plan

Use both QSFP ports on each Spark and four 200G QSFP DAC cables. Port 0 goes to the next rank, port 1 to the previous one. If you cabled it the other way round, swap the two lists in the map; the engine only follows the map.

**Every cable needs two subnets.** Each QSFP port shows up as two network devices, because it sits on two PCIe links (`rocep1s0f0` and `roceP2p1s0f0` on port 0, `rocep1s0f1` and `roceP2p1s0f1` on port 1). One of them carries only about half of the 200G, so give both an address and list both in the map. These example addresses follow the `dgx-spark-networking` scheme; the last number is the rank plus one:

| Cable | First device pair (`rocep1s0f0` → `rocep1s0f1`) | Second device pair (`roceP2p1s0f0` → `roceP2p1s0f1`) |
| :--- | :--- | :--- |
| Rank 0 → 1 | `10.12.1.1` → `10.12.1.2` | `10.12.2.1` → `10.12.2.2` |
| Rank 1 → 2 | `10.23.1.2` → `10.23.1.3` | `10.23.2.2` → `10.23.2.3` |
| Rank 2 → 3 | `10.34.1.3` → `10.34.1.4` | `10.34.2.3` → `10.34.2.4` |
| Rank 3 → 0 | `10.14.1.4` → `10.14.1.1` | `10.14.2.4` → `10.14.2.1` |

All are `/24` networks with MTU 9000 and no IPv6. The map with the entry for rank 0 (add the other three to `nodes`):

```json
{
  "schema_version": 1,
  "nodes": [
    {
      "name": "spark-01", "rank": 0, "head": true,
      "management_ip": "198.51.100.11",
      "roce_peer_hcas": {"1": ["rocep1s0f0", "roceP2p1s0f0"],
                         "3": ["rocep1s0f1", "roceP2p1s0f1"]},
      "roce_subnets": {"rocep1s0f0": "10.12.1.0/24", "roceP2p1s0f0": "10.12.2.0/24",
                       "rocep1s0f1": "10.14.1.0/24", "roceP2p1s0f1": "10.14.2.0/24"}
    }
  ]
}
```

- **Order matters.** Both ends of a cable must list its two devices in the same order, so that the first device at one end shares a subnet with the first at the other.
- **No GID index.** `sparknet` finds it from the subnet. `roce_gid_index` and `roce_traffic_class` are old fields that its validator refuses.
- `sparknet topology discover HOST1 HOST2 HOST3 HOST4 --out DIR` reads your cabling and writes the map and the network files.

**Hosts:** allow unlimited locked memory (`ulimit -l unlimited`). The limit must apply to non-interactive SSH sessions (check with `ssh HOST 'ulimit -l'`), because the launcher starts the ranks that way and neither sets nor checks it. On kernel 7.0 also boot with `kho=off`; without it, registering memory with the NIC can fail. See `sparknet`'s [topology](https://github.com/christopherowen/dgx-spark-networking/blob/v0.8.0/docs/topology.md) and [host](https://github.com/christopherowen/dgx-spark-networking/blob/v0.8.0/docs/host-prerequisites.md) guides.

## Three nodes (experimental)

Three Sparks form a ring with three cables. That path is built into `ds41-fast` and does not use `sparknet`. Cables, settings and status are in [Three Sparks (TP=3)](tp3.md).

## Verify (four nodes)

**1. Check the map and each node** (changes nothing). Run in the `sparknet` checkout, the second command on every node with its own name:

```bash
python3 -m sparknet.cli topology validate nodes.json --transport oneshot-ring4
python3 -m sparknet.cli probe doctor nodes.json --node spark-01 --transport oneshot-ring4
```

**2. Measure a cable** with both devices at once, here rank 0 → 1 with `ds41-fast` stopped. `3` is the usual GID index; `show_gids` lists yours.

```bash
# on rank 1
ib_write_bw -d rocep1s0f1   -x 3 -p 18515 -D 5 --report_gbits &
ib_write_bw -d roceP2p1s0f1 -x 3 -p 18516 -D 5 --report_gbits & wait
# on rank 0
ib_write_bw -d rocep1s0f0   -x 3 -p 18515 -D 5 --report_gbits 10.12.1.2 &
ib_write_bw -d roceP2p1s0f0 -x 3 -p 18516 -D 5 --report_gbits 10.12.2.2 & wait
```

Expect about 98&nbsp;Gb/s on each, 196 together. One device alone gives about 109 (measured by [MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks)).

**3. Read the startup log.** Every rank prints one line per cable, and later `READY`:

```text
[ds41_sparknet] rank=0 link to rank 1: rocep1s0f0 + roceP2p1s0f0 (2 of 2 PCIe functions, port 200 Gb/s, MTU 9000)
```

A `WARNING` follows if a cable uses only one device, runs below 200&nbsp;Gb/s or has a small MTU, or if the two ends of a cable do not match in the map. In v0.7.9 and older, look for `n_hca=4, n_stripes=2` in the `sparknet Direct-MR RoCE mesh` line instead.

**4. Check that the load is even.** Run this on a node before and after a long prompt:

```bash
for d in /sys/class/infiniband/*; do echo "${d##*/} $(( $(cat $d/ports/1/counters/port_xmit_data) / 250000 )) MB"; done
```

All four devices should grow by a similar amount. `packet_seq_err` in `ports/1/hw_counters` should not grow at all.

**5. Exactness:** keep `DS41_BATCH_INVARIANT_EXACT=1` and run `tools/bench_full_suite.py --mode qualify`. For `0-ULP` parity, compare the output with a switched run on identical inputs.

**What we tested:** our own cluster has a switch. Host tests and builds are ours; every result on a real ring comes from users ([#6](https://github.com/knapcio/ds41-fast/pull/6), [#18](https://github.com/knapcio/ds41-fast/issues/18)). The v0.9.0 opt-in flags have not been measured on a ring yet.
