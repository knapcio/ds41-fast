# Three Sparks (TP=3, experimental)

**Status: it runs, and tuning is in progress.** The first start on three Sparks in a switchless ring was on 2026-12-22. Most of the fast paths that make four Sparks quick are still off here, so expect it to be slower for now. The engine refuses three ranks unless `DS41_ENABLE_TP3=1` is set on every rank; the launcher sets it.

| Setup | Status | Benchmarks |
| :--- | :--- | :--- |
| [Switchless ring](#cables): three cables, no switch | Runs | In progress (measured on a live switchless ring) |
| [Behind a switch](#behind-a-switch): one port per Spark | Implemented | Not measured yet, the ring comes first |

This page has only what is specific to three Sparks. The steps that all topologies share are in [Running ds41-fast](running.md).

## What is different from four Sparks

- **Memory:** each Spark holds a third of the model instead of a quarter, about 22&nbsp;GiB more. The KV pool and the Engram cache are therefore smaller.
- **Pack:** the shards are uneven (24, 24 and 16 attention heads), so a four-rank pack does not work. The engine checks this when it loads.
- **Output:** not expected to match a four-Spark run bit for bit, because the partial sums are split differently.
- **Off for now:** among others, sequence-parallel prefill, the GPU ring collectives and graph capture. Each rank logs the full list at startup (`world_size=3 (TP3) keeps these off`).

## Cables

Three 200G QSFP DAC cables, and every Spark is one hop from both others. Port 0 goes to the next rank, port 1 to the previous one. [Each cable needs two subnets](switchless-ring.md#cable-and-address-plan), one per device pair. Example with `/24` networks and MTU 9000; the last number is the rank plus one:

| Cable | First device pair (`rocep1s0f0` → `rocep1s0f1`) | Second device pair (`roceP2p1s0f0` → `roceP2p1s0f1`) |
| :--- | :--- | :--- |
| Rank 0 → 1 | `10.12.1.1` → `10.12.1.2` | `10.12.2.1` → `10.12.2.2` |
| Rank 1 → 2 | `10.23.1.2` → `10.23.1.3` | `10.23.2.2` → `10.23.2.3` |
| Rank 2 → 0 | `10.13.1.3` → `10.13.1.1` | `10.13.2.3` → `10.13.2.1` |

The three-node ring is part of `ds41-fast`. It does not use `sparknet`, so leave out `SPARKNET_DIR`, `DS41_SPARKNET_MAP` and the JSON map of the [four-node ring](switchless-ring.md). To check a cable, use [its `ib_write_bw` test](switchless-ring.md#verify-four-nodes) with your addresses.

## Settings

Copy [`scripts/cluster3.conf.example`](../scripts/cluster3.conf.example) to `cluster.conf`. What differs from four Sparks:

| Setting | Three Sparks in a ring |
| :--- | :--- |
| `DS41_HOSTS` | Three SSH aliases. Three hosts select TP=3 |
| `DS41_PEERS` | The three **management-LAN** addresses, for handshakes and control traffic. A cable address does not work, because only one of the other two Sparks can reach it |
| `DS41_VERBS` | Four devices: two of the cable to the next rank, then two of the cable to the previous rank. Cabled the other way round? Swap the two pairs |
| `DS41_KV_TOKENS`, `DS41_ENGRAM_CACHE_MIB` | `2097152` and `2048`. Raise them only after checking `MemAvailable` |
| `DS41_PREFILL_CHUNK` | `8192`, the same on every rank. Without it, each node picks 16384 or 8192 from its own free memory, and nodes that differ do not start |
| `DS41_VISION` | `0`. The runs so far had vision off |

Do not set `DS41_LMHEAD_G16=1` or `DS41_VISION_TP=1`, and do not pack with `--shard-vision`. All three need four ranks and stop with an error.

### Behind a switch

`DS41_TP3_SWITCHED=1` runs three Sparks of a switched cluster without recabling. Each Spark uses one port, with the same addresses and devices as in a [four-Spark cluster](tp4.md#network-settings):

```bash
DS41_TP3_SWITCHED=1
DS41_PEERS=RANK0_ROCE_IP:29610,RANK1_ROCE_IP:29610,RANK2_ROCE_IP:29610
DS41_VERBS=rocep1s0f0:3,roceP2p1s0f0:3
```

The traffic to both other ranks shares that one port. The sums are the same as on direct cables. All ranks need the same value: ranks that differ refuse each other in the first handshake.

## Pack, copy and launch

Follow [From Hugging Face to the first request](running.md#from-hugging-face-to-the-first-request) with **`WORLD=3`**. It packs into `ds41-pack-tp3`, next to a four-rank pack if you have one.

After the start, every rank logs `EXPERIMENTAL world_size=3` and then `READY engine='ds41-fast-sm121a-v0.6-tp3'`.

## Check the shards on one Spark

Optional, and useful before the first start with a new pack. It runs all three ranks one after the other on a single GPU, without network or engine, and compares them with one rank. Stop the engine on that Spark first; the test needs about 5&nbsp;GB.

```bash
make test-tp3-shard-oracle-gpu                             # synthetic weights
make test-tp3-shard-oracle-gpu TP3_ORACLE_ARGS="$PACK"     # layers 0 and 20 of the pack; needs all three rank files
```

- Projections, attention, W1/W3, logits and sampled tokens must match bit for bit.
- The sums after `wo_b` and W2 are compared with an exact FP64 sum. Their error may be at most 1.45 times that of four ranks. About 1.37 is normal for `wo_b`, because the three shares are uneven.
- `--tp4-pack DIR` also checks that a four-rank pack of the same checkpoint holds the same weights.

## Benchmarks

| Test | Switchless ring | Behind a switch |
| :--- | :--- | :--- |
| Decode, one stream | In progress (measured on a live switchless ring) | Not measured yet |
| Concurrency | In progress (measured on a live switchless ring) | Not measured yet |
| Cold prefill | In progress (measured on a live switchless ring) | Not measured yet |
| SparkModelBench | In progress (measured on a live switchless ring) | Not measured yet |

Numbers appear here once a qualified run is done. Until then, see [TP=4](tp4.md#results) for what the engine does on four Sparks.
