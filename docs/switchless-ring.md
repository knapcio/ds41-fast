# Switchless Four-Spark Ring (`dgx-spark-networking`)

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

**With the optional CUDA 13.5.79 build** (needed for the README numbers): append `SPARKNET_DIR=/path/to/dgx-spark-networking` to the 13.5 `make` line in [running.md](running.md#optional-side-by-side-cuda-13579-build-ptx-9192) and deploy `build-135/libds41_fast.so`. The command above makes a CUDA 13.0 library in `build/`.

| `sparknet` | Use it? |
| :--- | :--- |
| Before `v0.7.0` | No, the build stops with an error |
| `v0.7.0` to `v0.8.0` | Yes. The relay code is the same in all of them, and it is the code the ring reports in [#18](https://github.com/knapcio/ds41-fast/issues/18) were measured with |
| `v0.9.0` and later | Still recommend `v0.8.0`. In `v0.9.0+`, the relay thread sleeps when idle and data from a neighbor does not wake it when `host_wake` is on. `ds41-fast` forces `host_wake=0` on `ring4` for every `sparknet` version `>= v0.9.0` (before `roce_mesh_create()`, and re-asserted after `roce_mesh_start()` and `roce_start()`) to prevent stalls. The cost is small: the relay polls every ≤3&nbsp;ms when idle, so the first relayed write after an idle period can wait up to 3&nbsp;ms |

Without `SPARKNET_DIR` you get the stock switched library, with no Sparknet code or dependency. If you launch that library with `DS41_SPARKNET_MAP` or `DS41_TRANSPORT=sparknet` set, startup fails with a rebuild message.

## Configure and launch

1. Deploy the rebuilt `libds41_fast.so` to all four nodes.
2. Keep `DS41_PEERS` set to the four management LAN endpoints (`<mgmt-ip>:29610`) in rank order. They carry only startup handshakes and a little control traffic over TCP. `DS41_VERBS` is not used on the ring; leave it at its default.
3. Put the `sparknet` node map (JSON) at the same absolute path (no `~`) on all four nodes. See [the address plan](#cable-and-address-plan) below.
4. Add the Sparknet variables to `DS41_ENV` in `cluster.conf`. Keep the array on one line, because the launcher rejects multi-line arrays:

   ```bash
   DS41_ENV=(DS41_SPEC_K=5 DS41_ENGRAM_CACHE_MIB=8192 DS41_DRIVER_BURST_CAP_US=12000 DS41_SPARKNET_MAP=/path/to/nodes-ring4.local.json SPARKNET_ROCE_PROXY_CPU=fast SPARKNET_ROCE_QP_TIMEOUT=10)
   ```

5. Launch with `scripts/cluster_4x_start.sh --config cluster.conf`.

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

Since v0.10.0 the six fast-profile flags (`DS41_C1_MOE_PDL_REDASYNC`, `DS41_DSPARK_MOE_M3_PDL`, `DS41_PF_SCRATCH`, `DS41_PREFILL_SWA_BOUNDARY_AG`, `DS41_W2_DECOUPLED_TX=2`, `DS41_PREFILL_PAIRED_32K_W1W3`) are on by default, also on `ring4`. They were checked for `ring4` by code review, but not yet benchmarked on a physical ring. If you troubleshoot a ring, turn them off one at a time with `=0` in `DS41_ENV`. With `DS41_PREFILL_SWA_BOUNDARY_AG=1` the SWA exchange moves to the small path, whose `rank^2` leg uses the CPU relay.

`DS41_VISION_ROCE_BCAST=1` is withheld automatically on `ring4`: image features go to the workers over TCP, and local vision staging stays on the stock path.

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

**Status: never run on hardware.** The host tests pass and the library builds with CUDA 13.0, but nothing has run on a GPU or on three nodes yet. The engine therefore refuses `--world-size 3` unless `DS41_ENABLE_TP3=1` is set on every rank. The launcher below sets it.

With three Sparks and three cables, every node is one hop from both others. This path is part of `ds41-fast` and does not use `sparknet`: leave out `SPARKNET_DIR`, `DS41_SPARKNET_MAP` and the JSON map.

**Cables.** Port 0 goes to the next rank, port 1 to the previous one. Each cable needs two `/24` subnets, one per device pair:

| Cable | First device pair (`rocep1s0f0` → `rocep1s0f1`) | Second device pair (`roceP2p1s0f0` → `roceP2p1s0f1`) |
| :--- | :--- | :--- |
| Rank 0 → 1 | `10.12.1.1` → `10.12.1.2` | `10.12.2.1` → `10.12.2.2` |
| Rank 1 → 2 | `10.23.1.2` → `10.23.1.3` | `10.23.2.2` → `10.23.2.3` |
| Rank 2 → 0 | `10.13.1.3` → `10.13.1.1` | `10.13.2.3` → `10.13.2.1` |

**Settings that differ from four nodes:**

- `DS41_PEERS` lists the three management-LAN addresses. They carry the handshakes and control traffic. The cable addresses do not work here, because no single one is reachable from both other nodes.
- `DS41_VERBS` lists four devices in this order: two for the cable to the next rank, two for the cable to the previous rank. Both devices of a cable use the same GID index. If your ports are cabled the other way round, swap the two pairs.
- The launcher starts with a smaller KV pool (`DS41_KV_TOKENS=2097152`) and Engram cache (`DS41_ENGRAM_CACHE_MIB=2048`), because each node holds a third of the model instead of a quarter. Raise them only after checking `MemAvailable`.
- Every rank needs the same `DS41_PREFILL_CHUNK`. The example config sets `16384`, with the shared scratch buffers of `DS41_PF_SCRATCH=1` (also the default) to save memory. Set `8192` on every rank if a node runs short; without the variable each node picks 16384 or 8192 from its own free memory, and nodes that differ do not start.
- Do not set `DS41_VISION_TP=1`: it needs four ranks, and startup stops with an error. The packer rejects `--shard-vision` for the same reason. The log lists the other features that stay off (`world_size=3 (TP3) keeps these off`).
- The 4-bit LM head (`DS41_LMHEAD_G16`) is on by default, as on four nodes. Its planes take 248.6 MB per node, and the INT8 table is not loaded. `DS41_LMHEAD_G16=0` on every rank goes back to the INT8 or BF16 head.
- Ranks 0 and 1 hold 24 attention heads. From 8 rows on, decode runs them as two overlapping blocks of 16 heads instead of three of 8. This choice is not timed yet. `DS41_DECODE_ATTN_HEAD_SPLIT=8` goes back to blocks of 8; ranks may differ in it.

**Behind a switch (`DS41_TP3_SWITCHED=1`).** For a first start on three nodes of a switched four-node cluster, without recabling. Each node uses one port, as with four nodes:

```bash
DS41_TP3_SWITCHED=1
DS41_PEERS=RANK0_ROCE_IP:29610,RANK1_ROCE_IP:29610,RANK2_ROCE_IP:29610
DS41_VERBS=rocep1s0f0:3,roceP2p1s0f0:3
```

`DS41_PEERS` takes the RoCE addresses and `DS41_VERBS` the two devices of the connected port. Both links of a node share that port, so the all-gathers and AllReduces have half the bandwidth of the ring. Everything else, including the sums, is the same as on direct cables. All ranks must use the same value: ranks that differ refuse each other in the first handshake, before any RDMA setup. The default (unset or `0`) is the ring.

**Vision.** Rank 0 encodes the images and sends the features to ranks 1 and 2 over the control connection. This needs no setting and no extra pack. With `DS41_VISION_DP=1` the three nodes share the images of a request ([vision.md](vision.md#several-images-at-once-on-three-or-four-nodes-ds41_vision_dp1)). Neither has run on three nodes yet, so make the first start with `--no-vision` as shown below.

**Pack.** A four-rank pack cannot be reused. The shards are uneven (24, 24 and 16 attention heads), and the engine checks them when it loads:

```bash
PACK="$HOME/models/ds41-pack-tp3"
python3 pack/pack_model_1214.py --model-dir "$MODEL" --all-ranks --world-size 3 --out-dir "$PACK"
python3 pack/export_aux_tables_1214.py --model-dir "$MODEL" --world-size 3 --out-dir "$PACK" --split-engram --cert-int8
cp "$MODEL/tokenizer.json" "$PACK/tokenizer.json"
python3 -B pack/export_engram_hash_1214.py --tokenizer "$PACK/tokenizer.json" --out-dir "$PACK"
```

Copy the files to the nodes as in [running.md](running.md#3-distribute-and-verify-each-rank), with three hosts, ranks `0 1 2` and `ds41-pack-tp3`.

**Check the shards on one Spark first.** This runs all three ranks one after the other on a single GPU, without network or engine, and compares them with one rank:

```bash
make test-tp3-shard-oracle-gpu                             # synthetic weights
make test-tp3-shard-oracle-gpu TP3_ORACLE_ARGS="$PACK"     # layers 0 and 20 of the pack; needs all three rank files
```

Projections, attention, W1/W3, logits and sampled tokens must match bit for bit. The three-way sums after `wo_b` and W2 are compared with an exact FP64 sum, and their error may be at most 1.35 times that of four ranks (1.15 is expected, because three ranks round longer partial sums). `--tp4-pack DIR` also checks that a TP4 pack of the same checkpoint holds the same weights. The test ends with the times of the expert kernels at width 768 and 576. Stop the engine on that Spark first: the test needs about 5 GB.

More tests cover single parts with three-rank sizes, each on one Spark:

- `make test-ring3-gpu`: the GPU ring with three ranks in one process, reductions, gathers, merges, graph replay, 40 prefill reduce-scatters in a row, and a slow and a dead rank. Run it before the first start on three nodes.
- `make test-tp3-width-gpu`: the MoE and drafter kernels for 768-wide experts and the uneven QKV, Engram and drafter shards. Needs about 13 GB.
- `make test-p17g-attn-swa-gpu`: the attention blocks for 24 heads.
- `make test-tp3-lmhead-g16-gpu`: the 4-bit LM head against the BF16 head on all three vocabulary shards.

`make test-tp3-prefill-moe-gpu` checks the tiled prefill MoE kernels at width 768 in the same way, on 2,732 to 16,384 rows, with width 576 as the control. Split prefill (below) uses these kernels.

**Optional measurement on one Spark:** `make bench-tp3-wob-rowslices-gpu` runs for a few seconds and tells whether cutting `wo_b` by rows, with part of it computed during the network wait, would save more than 10 µs per layer. The engine does not do this yet.

**Launch:**

```bash
cp scripts/cluster3.conf.example cluster3.conf   # then set hosts, peers and devices
bash scripts/cluster_3x_start.sh --config cluster3.conf --no-vision --dry-run
bash scripts/cluster_3x_start.sh --config cluster3.conf --no-vision
curl -fsS http://127.0.0.1:8199/health_generate
bash scripts/cluster_3x_stop.sh --config cluster3.conf
```

Both scripts call the four-node ones with `--world-size 3`, so all other options are the same. Every rank should log `EXPERIMENTAL world_size=3`, and later `READY engine='ds41-fast-sm121a-v0.6-tp3'`.

**Sequence-parallel prefill** is on (`DS41_SP_PREFILL=1`, the default). Each rank keeps a third of the rows of a chunk: 5462, 5462 and 5460 of 16,384. The first two counts are equal and even, so that a pair of compressed KV rows never spans two ranks. The encoder layers use CQSP-64, which needs a pack without attention shards (the default). `DS41_SP_PREFILL=0` on every rank returns to one all-reduce of all rows per sublayer.

**Split prefill** cuts a chunk of more than 8,192 rows in two, so that one half computes while the other is on the wire: 9216 + 7168 rows of 16,384. Two chunks can run as a pair (paired 32K). With three ranks it needs the Direct-MR GPU ring, and every rank logs `split prefill (...): on` or `off` at startup. When it is off a chunk runs as one batch.

**Engram rows in sharded prefill.** Each rank gets only the rows of its own third, as packed 268-byte entries: about 11 MiB per peer and layer for 16,384 rows, instead of 192 MiB for the full BF16 rows. The rows travel over the host links, so the engine thread sends them, and `DS41_ENGRAM_ASYNC_ROCE_PREFILL` has no effect. `DS41_ENGRAM_SPARSE_A2A=0` on every rank returns to the full rows. The Engram blocks follow the thirds (`DS41_ENGRAM_SP_GRID=1`, the default).

**Expect it to be slower than four ranks** (not measured yet). The two- and four-wave sends stay off. Output is not expected to match a four-node run bit for bit, because the partial sums are split differently.

**Rank 2 has less to do** (16 attention heads, the others 24). `DS41_TP3_RANK2_BALANCE=1` on all three ranks gives it more of the attention mHC and of layer 14's Engram projection, with identical output. It is off by default, needs the GPU ring and has not been timed; see [tuning.md](tuning.md).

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
