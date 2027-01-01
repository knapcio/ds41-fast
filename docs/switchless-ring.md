# Four Sparks in a Cable Ring (TP=4, `dgx-spark-networking`)

*This page has only what is specific to this ring. The steps that all topologies share are in [Running ds41-fast](running.md). With a switch, see [tp4.md](tp4.md); with three Sparks, [tp3.md](tp3.md).*

**Status: qualified on a physical four-Spark switchless ring (`v0.18.0`: SparkIndex 2.3 = 95.5, #1 Unchanged / #2 Overall; opt-in `SPARKNET_DIR` build since v0.7.4).** The stock switched transport is unchanged unless you build with `SPARKNET_DIR` and set `DS41_SPARKNET_MAP`.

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
2. Set `DS41_PEERS` to four mutually reachable endpoints (`<ip>:29610`) in rank order. They carry startup handshakes and TCP control traffic. Management LAN works out of the box (compact RDMA control bursts `DS41_ROCE_PREFILL_CTRL=1` and `DS41_PREFILL_MULTI_PAIR_CMD=1` keep long prompt chunks on the RoCE ring), and routing `DS41_PEERS` over the wired 200G mesh removes remaining Wi-Fi control jitter (see [below](#wired-200g-control-plane-ds41_peers)). `DS41_VERBS` is not used on the ring; leave it at its default.
3. Put the `sparknet` node map (JSON) at the same absolute path (no `~`) on all four nodes. See [the address plan](#cable-and-address-plan) below.
4. Add the Sparknet variables to `DS41_ENV` in `cluster.conf`. Keep the array on one line, because the launcher rejects multi-line arrays:

   ```bash
   DS41_ENV=(DS41_SPEC_K=5 DS41_ENGRAM_CACHE_MIB=8192 DS41_DRIVER_BURST_CAP_US=12000 DS41_SPARKNET_MAP=/path/to/nodes-ring4.local.json SPARKNET_ROCE_PROXY_CPU=fast)
   ```

5. Launch with `scripts/cluster_start.sh --config cluster.conf`.

### Wired 200G control plane (`DS41_PEERS`)

While the server runs, prompts, answers and pictures use the cables. With the default settings, the commands for pictures and for the log probabilities of a prompt can still take the management network when too many earlier control messages wait unconfirmed, which is rare. They do so always with `DS41_RDMA_CTRL=0` or if the control channel over the cables could not be set up at the start, and long ones, as well as long masks of a [JSON schema](tuning.md#ds41_json_schema), with `DS41_ROCE_PREFILL_CTRL=0`. **Four Sparks on a switch** send every picture and the prompt behind it over the management network, unless `DS41_VISION_ROCE_BCAST=1` is set ([details](tp4.md#pictures-behind-a-switch)). On a ring, default `DS41_VISION_DP=auto` activates only when all four ranks verify at startup that their `DS41_PEERS` TCP control routes stay on active ConnectX-7 interfaces (including any opposite-rank relay hop); otherwise `auto` stays off so pictures do not cross the management network. The pictures themselves, and at times the commands behind them, cross the management network only with explicit `DS41_VISION_DP=1` or `DS41_RING4_VISION_ROCE=0` (on two Sparks `DS41_TP2_VISION_ROCE=0`, on three `DS41_TP3_VISION_ROCE=0`), and with `DS41_VISION_TP=1` or a `--shard-vision` pack the replies of the other Sparks do.

On Wi-Fi one message can take 0.3&nbsp;s, and more than a second when a packet is lost. Up to v0.19.0 new prompts waited for it too: when all 64 slots held conversations, when the KV pool grew, and after a pause of two seconds or more.

To keep Wi-Fi out completely, point `DS41_PEERS` at IP-routed addresses assigned directly on your 200G ConnectX-7 cable interfaces (either the cable subnet addresses themselves, `/32` host addresses on a ConnectX-7 port, or VLAN/bond uppers over them, with static routes across the ring so rank 0 reaches rank 2 over the cables), and leave `DS41_HOSTS` on your SSH management addresses. (Loopback/`lo` virtual IPs fail closed under `DS41_VISION_DP=auto`; assign addresses on the ConnectX-7 interfaces or set `DS41_VISION_DP=1` explicitly.) On [three Sparks](tp3.md#control-traffic-over-the-cables) the Tailscale addresses do this without routes:

```bash
# Example using RFC 5737 documentation addresses routed over the 200G ConnectX-7 mesh:
DS41_PEERS="203.0.113.11:29610,203.0.113.12:29610,203.0.113.13:29610,203.0.113.14:29610"
```

Verify every node can ping all four peer IPs over the wired ring before launching.

### Environment variables

Only `DS41_SPARKNET_MAP` is required.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DS41_SPARKNET_MAP` | — | Absolute path (no `~`) to the four-rank topology JSON |
| `DS41_SPARKNET_TOPOLOGY` | Auto-detected | `ring4`, or `direct`/`switched` if the map has routes to all three peers. `mesh4` (forwarding by the NIC) is not supported |
| `DS41_SPARKNET_SINGLE_LANE_MAX_BYTES` | `24576` | Single-lane threshold for host collectives, up to `1048576`. Must match on all ranks |
| `SPARKNET_ROCE_PROXY_CPU` | Host thread not pinned | Set it to `fast`: the host thread gets its own fast core. The relay thread already defaults to `fast` when the variable is unset |
| `SPARKNET_ROCE_QP_TIMEOUT` | `14` | Queue pair timeout as a power of two. Leave it at `14`: with `10`, which this page recommended before, a short pause of the network can stop the engine |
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

Since v0.10.0 the six fast-profile flags (`DS41_C1_MOE_PDL_REDASYNC`, `DS41_DSPARK_MOE_M3_PDL`, `DS41_PF_SCRATCH`, `DS41_PREFILL_SWA_BOUNDARY_AG`, `DS41_W2_DECOUPLED_TX=2`, `DS41_PREFILL_PAIRED_32K_W1W3`) are on by default, also on `ring4`, and are live-verified on a physical four-Spark ring in v0.17.0. If you troubleshoot a ring, turn them off one at a time with `=0` in `DS41_ENV`. With `DS41_PREFILL_SWA_BOUNDARY_AG=1` the SWA exchange uses the sparse relay-free path (`DS41_RING4_SPARSE_SWA=1`, default ON on `ring4`).

`DS41_VISION_ROCE_BCAST=1` is withheld automatically on `ring4`. Instead, `DS41_RING4_VISION_ROCE=1` (default ON on `ring4`; set `0` for TCP) splits each Vision BF16 chunk between both directions of the ring using direct cables only (`6.984 s → 2.946 s` for five 1400×1400 PNGs on a physical 4-Spark ring, `0-ULP` bit-identical to TCP).

## Prefill all-gather tuning (default ON on `ring4`)

Large prefill all-gathers go around the ring in both directions, three hops each. Three settings control how (`DS41_RING4_AG_MIN_BYTES=131072` and `DS41_RING4_AG_ARRIVAL_UNPACK=1` are default ON on `ring4`; `DS41_RING4_AG_WAVE_KB` stays opt-in `0`). They give the same output bits and do nothing with three nodes or behind a switch:

- `DS41_RING4_AG_MIN_BYTES=131072` (default on `ring4`; `0` restores `DS41_ROCE_PAIRWISE_MIN_BYTES`) lets all-gathers above 128&nbsp;KiB per rank take the native two-way ring, sparing them the relay to the opposite rank. Reduce-scatter, all-to-all and W2 keep their limit.
- `DS41_RING4_AG_ARRIVAL_UNPACK=1` (default on `ring4`; `0` disables) unpacks the rows of the opposite rank first. They land after the second hop, those of the neighbors after the third.
- `DS41_RING4_AG_WAVE_KB=0` (opt-in) forwards parts above twice this size in waves instead of whole halves; `2048` helped 32K/64K slightly but regressed 128K/256K by 1.2–1.7%, so it remains off by default.

The first and the last must be equal on all four ranks, otherwise startup fails. Details are in [tuning.md](tuning.md#rocev2-transport).

## Paired reduce-scatter (`DS41_RING4_PAIRED_RS=1`, default ON on `ring4`)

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
- **State:** live-verified on a physical 4-Spark cable ring (`+6.4%` at 128K and `+8.5%` at 256K prefill on top of `DS41_ROCE_PREFILL_CTRL=1`, `0-ULP` bit-identical) and checked on one GB10 via `make test-ring4-paired-rs-gpu` (`12/12 PASS`, including raw-bit NaN checks for coupled and decoupled paths).

## Relay-free BF16 all-gather and sparse SWA (default ON on `ring4`)

There is no cable to `rank^2`. A write to it passes through a neighbor's CPU relay and uses two cables, so an all-gather of `S` bytes per rank costs `4S` of traffic per rank. Both switches below are default ON on `ring4` (set `0` to disable) and ignored on switched clusters and TP=3:

| Variable | Default (`ring4`) | With it on |
| :--- | :--- | :--- |
| `DS41_RING4_BF16_AG_MIN_BYTES` | `65536` (`0` = off) | BF16 all-gathers with at least this many bytes per rank send to the two neighbors only, and each neighbor passes one half on to the opposite rank straight from its receive buffer: `3S` per rank, 25% less, and no relay (live-verified on 4 Sparks: `C=64` jumped from `529.9` to `551.5 tok/s`); largest value `16777216` |
| `DS41_RING4_SPARSE_SWA` | `1` (`0` = off) | The SWA boundary exchange of prefill (`DS41_PREFILL_SWA_BOUNDARY_AG=1`) sends only what is read: `0→1`, `1→2`, `2→3`, `3→0`, `3→2`, and rank 3's rows through rank 2 to rank 1. That is 405,504 bytes instead of 1,081,344 per exchange (62.5% less), plus twelve 8-byte tokens |

- **What counts for the threshold:** the bytes one rank contributes to one gather. That is `896 × rows` for QKV, `12,800 × rows` for the sharded Engram projection, `1,280 × rows` for each wave of a 2560+2560 Wormhole AllReduce and `640 × rows` for each of four waves. With `16384`, QKV starts at 19 rows, the 2560+2560 AllReduce at 13 and the four-wave one at 26. The BF16 half of the older two-round AllReduce (`RS_F32_AG_BF16_2ROUND`) is not covered.
- **Cost:** the opposite rank's data arrives after two sends instead of one relayed one, and the ring proxy thread does the forwarding. While it adds up a Wormhole wave it cannot forward another, so measure before you keep it on.
- **Agreement:** set the same values on all four nodes. Startup stops if they differ. When both are off, the startup digest is the same as before. On a switched cluster and with three nodes both are ignored.
- The start log prints `ring4 options:` when one of them is on. Output is bit-identical, because only the route of the bytes changes.

## Opt-in low-CPU and power tuning

By default, host polling loops spin for lowest latency (`DS41_HOST_WFET=0`, `DS41_RING_RSAG_HELPER_SPIN_MS=50`, `DS41_DECODE_BLOCKING_SYNC=0`). On switchless `ring4` or thermally constrained clusters where lower host CPU utilization and power draw matter more than a small wake-up latency trade-off, add these opt-in variables to `DS41_ENV` (timing-only, `0-ULP` bit-identical output):

```bash
DS41_HOST_WFET=1 DS41_HOST_WFET_MASK=7 DS41_HOST_WFET_SPIN_NS=2000 DS41_HOST_WFET_NS=2000 DS41_RING_RSAG_HELPER_SPIN_MS=2 DS41_DECODE_BLOCKING_SYNC=1
```

- `DS41_HOST_WFET=1` enables ARM64 `FEAT_WFxT` (`WFET`) hardware-timed waits in host polling loops (falls back to spinning automatically if `HWCAP2_WFXT` is absent). `DS41_HOST_WFET_MASK=7` covers the ring proxy / RSAG pool, worker control spin, and Engram draft-prefetch waits, entering `WFET` after `DS41_HOST_WFET_SPIN_NS=2000` (2&nbsp;µs) of quiet with a `DS41_HOST_WFET_NS=2000` (2&nbsp;µs) timeout quantum.
- **Keep `DS41_HOST_WFET_SPIN_NS` short.** A loop only enters `WFET` after that much time without work. While tokens are generated the gaps between ring operations are shorter than 20&nbsp;µs, so with `20000` (or the default `500000`) the loops never sleep under load: they save power only on an idle cluster, which is not where the heat is.
- `DS41_RING_RSAG_HELPER_SPIN_MS=2` shortens the Direct-MR RSAG helper pool active-spin window from `50`&nbsp;ms to `2`&nbsp;ms before parking on its condition variable, independently of proxy `DS41_RING_IDLE_SPIN_MS`.
- `DS41_DECODE_BLOCKING_SYNC=1` creates targeted long decode and DSpark draft host completion events (`ev_fwd_out_`, `ev_auto_seed_out_`, `ev_decode_out_blocking_`) with `cudaEventBlockingSync` instead of busy-waiting. Leave it out when targeting peak single-stream latency.
- The two sparknet transport threads (`sparknet-proxy`, `sparknet-mesh`) are not reached by any of these settings and use one P-core each on every rank while tokens are generated. [`tools/spinwfe`](../tools/spinwfe/README.md) is an opt-in `LD_PRELOAD` shim that lets them wait in `WFET` too.

Measured on one four-node GB10 `ring4` cluster (v0.22.0, sparknet v0.8.0, P-cores capped at 2.9&nbsp;GHz), busy P-cores per rank from PMU cycles:

| Settings | 2 streams | 16 streams | 16-stream decode |
| :--- | ---: | ---: | ---: |
| `DS41_HOST_WFET_SPIN_NS=20000 DS41_HOST_WFET_NS=1000`, no blocking sync | 3.4 cores | 4.5 cores | 311 to 315 tok/s |
| the same plus `tools/spinwfe` at 5000&nbsp;ns | | 2.7 cores | 311 to 315 tok/s |
| the line above plus `tools/spinwfe` at 5000&nbsp;ns | 0.5 cores | 1.5 cores | 301 tok/s |

With the first row the hottest board sensor sat at 92&nbsp;°C under two streams. With the last row it levelled at 78&nbsp;°C under two streams (the fans were also moved in between, so part of that is airflow) and peaked at 89&nbsp;°C in a 12-minute run with all 128 slots busy. Of the 1.5 cores that remain at 16 streams, about 0.8 is the ring proxy thread waiting inside operations that are in flight (`ring_cpu_pause()` in `run_wormhole_2wave_rsag`), which no setting reaches yet.

Measure with PMU cycles, not `top`: a thread waiting in `WFET` still counts as running there. On GB10 pass the P-core PMU to `perf` (`-e armv8_pmuv3_1/cycles/`); the default event samples only the efficiency cores.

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

**Hosts:** allow unlimited locked memory (`ulimit -l unlimited`). The limit must apply to non-interactive SSH sessions (check with `ssh HOST 'ulimit -l'`), because the launcher starts the ranks that way. It warns at 2&nbsp;GiB or less and leaves the limit alone. On kernel 7.0 also boot with `kho=off`; without it, registering memory with the NIC can fail. See `sparknet`'s [topology](https://github.com/christopherowen/dgx-spark-networking/blob/v0.8.0/docs/topology.md) and [host](https://github.com/christopherowen/dgx-spark-networking/blob/v0.8.0/docs/host-prerequisites.md) guides.

<a id="three-nodes-experimental"></a>

## Three nodes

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

**What we tested:** live-verified on a physical four-Spark switchless ring (200G QSFP DAC ring with `sparknet v0.8.0` and CUDA 13.5.79, `0-ULP` bit-identical across text and 5-image vision, `0` `packet_seq_err` across all 16 HCAs).

## Benchmarks

**Newest numbers:** [v0.22.0 against v0.21.0](benchmarks.md#against-v0210). The tables below are older.

Measured on four NVIDIA DGX Sparks in a physical switchless 200G RoCE ring (`v0.18.0`, pure built-in defaults, CUDA&nbsp;13.5.79 build with `sparknet v0.8.0`, wired 200G control plane, Vision ON, GLP OFF, `0-ULP` lossless, `0 0 0 0` `packet_seq_err` across all 16 HCAs):

### SparkModelBench (official 7/7 lanes, `--effort low`, commit `7e5b724`)

| Test | Capped 2,200&nbsp;MHz (6-lane baseline) | Uncapped (official 7/7 leaderboard) |
| :--- | :--- | :--- |
| **SparkIndex 2.3** | — (6/7 lanes) | **95.5** (`95.4933`, **`#1 Unchanged` / `#2 Overall`**, `11/12` quality, `15/15` gates, `20.0/20.0` fidelity) |
| Decode, code / prose / structured | **142.21** / **87.55** / **193.58**&nbsp;tok/s | **142.83** / **88.32** / **194.77**&nbsp;tok/s (peak `145.7` / `104.8` / `198.2`, structured **`#1 Overall`**) |
| Concurrency (C1 / C2 / C4 / C8) | 106.31 / 134.61 / **210.20** / **292.97**&nbsp;tok/s | 106.81 / 137.66 / **213.50** / **311.85**&nbsp;tok/s (`316.6` peak) |
| Staggered C4 wall (max gap) | **13.74&nbsp;s** (R3 `13.70&nbsp;s`, gap `1.18&nbsp;s`) | **13.41&nbsp;s** (R2 `12.99&nbsp;s`, gap `1.18&nbsp;s` every round) |
| Cold prefill (8K / 32K / 64K / 131K / 262K) | 12,358 / 16,717 / 17,412 / **17,630** / 17,159&nbsp;tok/s | 12,406 / 16,909 / 17,601 / **17,571** / 17,508&nbsp;tok/s |
| Warm replay TTFT (8K–262K) | **0.004–0.010&nbsp;s** (`22.45M tok/s` at 262K) | **0.004–0.014&nbsp;s** (`19.15M tok/s` at 262K) |
| 2-hop needles (16K–128K) &amp; NLL | **24/24** (`47.80&nbsp;s`) · `NLL 0.87145` (`0` non-finite) | **24/24** (`47.32&nbsp;s`) · `NLL 0.87145` (short `1.29618` / 32K `0.55353`, `0` non-finite) |

### `sparkDash`, `speedbench`, `RealMark` and Vision (`v0.17.0`, capped 2,200&nbsp;MHz)

All published `speedbench` tables ran with reasoning effort 75: from v0.20.3 on, use `--effort high` to repeat them ([why](benchmarks.md#speedbench-effort)).

| Suite | Result |
| :--- | :--- |
| **`sparkDash` concurrent decode** (prose, `T=1.0`, thinking on, 400&nbsp;tok/req) | C8 `215.3` · C16 `296.0` · C32 `403.9` · **C64 `553.2`&nbsp;tok/s** |
| **`sparkDash` cold prefill** (net, 99.2&nbsp;ms overhead) | 4K `11,727` · 8K `15,508` · 16K `16,591` · 32K `18,018` · **64K `18,553`** · **128K `18,025`** · 256K `17,850`&nbsp;tok/s |
| **`speedbench` quick** (`30/30` valid, `2/2` sentinels identical) | **107.5&nbsp;tok/s** geomean (`103.8` median, **115.0&nbsp;ms** TTFT): agentic `123.7`, structured `123.1`, code `121.1`, longctx `106.3`, prose `93.9`, multilingual `90.8`&nbsp;tok/s |
| **`RealMark` quick** (1 lane, 3 tasks, 77K ctx, thinking off) | **1,779.0 · 98.1% (A)** (`3/3` in `37.30&nbsp;s`, `88.8`&nbsp;tok/s decode, `12,430`&nbsp;tok/s prefill, `0%` think leak) |
| **Multi-image Vision** (`5 × 1400×1400` PNG, default `DS41_RING4_VISION_ROCE=1`) | **PASS** in `2.95–3.23&nbsp;s` (`2.37×` faster than `6.98&nbsp;s` TCP, `0-ULP` bit-identical) |

### v0.20.3 against v0.20.2

Four Sparks in a cable ring at 2,200&nbsp;MHz, default settings, two starts each, the same text in all 30 answers.

| `speedbench` quick, one chat, `--effort high` | v0.20.2 | v0.20.3 |
| :--- | ---: | ---: |
| **All 30 prompts** | 108.9 | **110.5&nbsp;tok/s** (+1.5%) |
| Prose | 94.7 | 96.1&nbsp;tok/s |
| Code | 120.9 | 123.3&nbsp;tok/s |
| Long context | 112.5 | 115.3&nbsp;tok/s |
| Structured | 123.8 | 125.8&nbsp;tok/s |
| Multilingual | 94.8 | 96.0&nbsp;tok/s |

The sixth kind, agentic, is counted in the total but not listed: the very first question after a start is unsteady (109 to 149&nbsp;tok/s with the same text). Without the first question, all others together went from 108.0 to 110.0&nbsp;tok/s.

| `sparkDash` | v0.20.2 | v0.20.3 |
| :--- | ---: | ---: |
| 4 chats together | 169.6 | 168.3&nbsp;tok/s |
| 8 chats together | 222.5 | **230.2&nbsp;tok/s** (+3.5%) |
| First token of a new prompt, 16K tokens | 1.074 | 1.078&nbsp;s |
| 128K tokens | 7.149 | 7.149&nbsp;s |

With four chats, no clear change was measurable. From 4K to 128K tokens the first token differed by less than 0.5%. No conclusion at 256K: one of the four starts differs from the others.

See [TP=4 Switched](tp4.md#results) and [TP=3](tp3.md#benchmarks) for comparison.
