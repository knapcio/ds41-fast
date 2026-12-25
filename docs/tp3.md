# Three Sparks (TP=3 Switchless Ring)

**Status: qualified in v0.16.0 on a live switchless ring (SparkIndex 2.3 = 85.2).** Three Sparks run the full GPU-Direct RoCE ring, split prefill (16,384-token chunks), paired 32K, Vision ON and an 8.4M-token elastic KV pool. The engine refuses three ranks unless `DS41_ENABLE_TP3=1` is set on every rank; the launcher sets it.

**v0.19.0 on three Sparks (2026-12-25)**, right after v0.18.0 on the same machines: the same hashes and 16 of 16 equal answers, and a load test of five minutes passed. `speedbench` quick gave 87.1&nbsp;tok/s instead of 79.6, because the pauses with a Wi-Fi management network are gone; without pauses both are equally fast. Cold prefill of 128K took 9.1&nbsp;s. The results [below](#benchmarks) are from v0.16.0.

| Setup | Status | Benchmarks |
| :--- | :--- | :--- |
| [Switchless ring](#cables): three cables, no switch | Qualified (`v0.16.0`) | **SparkIndex 2.3 = 85.2** ([below](#benchmarks)) |
| [Behind a switch](#behind-a-switch): one port per Spark | Experimental (`DS41_TP3_SWITCHED=1`) | Not benchmarked |

This page has only what is specific to three Sparks. The steps that all topologies share are in [Running ds41-fast](running.md).

- One or two Sparks? [TP=1](tp1.md) and [TP=2](tp2.md)
- Four Sparks? [With a switch](tp4.md) or [in a cable ring](switchless-ring.md)

## What is different from four Sparks

- **Memory:** each Spark holds a third of the model instead of a quarter, about 22&nbsp;GiB more. The KV pool and the Engram cache are therefore smaller, and less of the pool can be in memory at once.
- **Pack:** the shards are uneven (24, 24 and 16 attention heads), so a four-rank pack does not work. The engine checks this when it loads.
- **Output:** not expected to match a four-Spark run bit for bit, because the partial sums are split differently.
- **Off:** a few fast paths that need four ranks, among them the two- and four-wave sends, layer 20 checkpoints and tensor-parallel vision. Each rank logs the full list at startup (`world_size=3 (TP3) keeps these off`).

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
| `DS41_KV_TOKENS` | `8388608`. This reserves 7&nbsp;GiB of address space, not memory: the [elastic KV pool](tuning.md) maps about 356&nbsp;MiB at the start, grows on demand and stops where less than `DS41_MIN_FREE_MIB` (`3072`) would stay free. How much of the pool fits therefore depends on `MemAvailable`. With `DS41_KV_VMM=0` all of it is allocated at the start, so go back to `2097152` there |
| `DS41_ENGRAM_CACHE_MIB` | `2048`. The start holds back 4&nbsp;GiB for the KV pool and 4&nbsp;GiB as a floor, so the cache gets its full size from 10,240&nbsp;MiB `MemAvailable` on (`hard_clamped=0` in the log). Three-node starts so far had 10,899 to 13,779&nbsp;MiB. Raise it only after checking this |
| `DS41_PREFILL_CHUNK`, `DS41_PF_SCRATCH` | `16384` and `1`, the same on every rank. `DS41_PF_SCRATCH=1` (also the default) shares scratch buffers to save memory. Use a chunk of `8192` on every rank if a node runs short. If a node has too little free memory for 16384 at the start, all nodes use 8192, and the log says which node it was |
| `DS41_VISION` | `1`: images are on. `0` serves text only |

Do not set `DS41_VISION_TP=1` and do not pack with `--shard-vision`. Both need four ranks and stop with an error.

These switches matter only with three Sparks, or work differently there:

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `DS41_RING_DIRECT` | `1` | `0` moves the collectives from the GPU ring to the CPU. Decode graphs, split prefill and the uneven QKV, Engram and drafter shards then stay off as well |
| `DS41_SP_PREFILL` | `1` | `0` returns to one all-reduce of all rows per sublayer |
| `DS41_VISION_DP` | `0` | `1` spreads the images of a request [over all three Sparks](vision.md#several-images-at-once-on-three-or-four-nodes-ds41_vision_dp1) |
| `DS41_VISION_ASYNC` | `0` | `1` encodes images in slices of up to 40 ms between decode steps, so other streams do not wait for the whole image ([vision.md](vision.md#images-without-a-decode-pause-ds41_vision_async1)). Works the same with four Sparks |
| `DS41_TP3_RANK2_BALANCE` | `0` | `1` gives rank 2, which has 8 attention heads fewer, more of two other projections. The output stays the same |
| `DS41_TP3_ROUTER_RANK2` | `2` | Rank 2 computes the MoE router for all three ranks in decode passes up to 32 rows (`1` limits to 16 rows, `0` disables), with one small exchange per layer. The output stays bit-identical |
| `DS41_TP3_QTAIL_HEADS` | `auto` | Rank 2 computes the last 6 (up to 12 rows) or 4 (13–32 rows) Q heads of ranks 0 and 1 and sends them over the ring (`2`, `4`, `6` fix the count; `0` disables). The output stays bit-identical |
| `DS41_TP3_MOE_2WAVE_AR` | `0` | `1` sends the MoE output of decode passes with 17 to 64 rows in two waves, the first one while W2 still computes the second. The output stays bit-identical. Not yet timed ([tuning.md](tuning.md)) |
| `DS41_TP3_VISION_ROCE` | `0` | `1` sends image features from rank 0 to ranks 1 and 2 over RoCE instead of the management network. The output stays bit-identical. Not yet timed |
| `DS41_DECODE_RSAG_MIN_BYTES_ATTN` | `327680` | From this size on the attention all-reduce takes two rounds instead of one hop. 20,480 bytes are one row, so the default is 16 rows. The MoE all-reduce has its own limit, `DS41_DECODE_RSAG_MIN_BYTES`, `524288` (26 rows) |
| `DS41_RING_WAIT_L2PF_AFTER_R1` | `0` | `1` holds the weight prefetch of the two-round MoE all-reduce back until the first round is done |
| `DS41_TP3_COST_SCALE` | `0` | `1` plans draft trees with estimated step times for three ranks instead of those measured on four |
| `DS41_BUDGET_FINISH_WEIGHT` | `1.5` | At 2 or more streams, the request that will finish last gets more of the drafts. `0` counts all requests the same, as four Sparks do; up to `3` is allowed |
| `DS41_PREFILL_CSA2_PRUNE` | `0` | Disables prefill CSA2 page certificate pruning on three nodes (four nodes keep `auto`). Setting `1` re-enables it |
| `DS41_C1_K8_UNLOCK_TP3` | `1` | A single stream with reliable drafts verifies eight at once instead of seven. `0` turns it off |
| `DS41_TP3_ROUTER_ONE_WAVE` | `3` | Up to 32 rows, the router and shared-expert launch fits on 48 SMs in one wave (`1` = 1–16 rows five-per-SM, `2` = 17–32 rows 16-column tiles, `3` = both, `0` = old grid). The output stays bit-identical |
| `DS41_DEC_CQSP64` | `1` | Attention of the decoder layers in split prefill of one prompt: each rank computes all 64 heads for its own third of the rows, as in the encoder layers. `0` returns to 24, 24 and 16 heads for all rows, with an FP32 sum per layer |
| `DS41_TP3_CYCLIC3_CED` | `1` | Deals the rows of the decoder tail out to the ranks one by one so each layer computes only the rows it needs (`0` disables). Live-verified bit-identical on three Sparks. [Details](tuning.md#prefill--ced-defaults) |
| `DS41_PP_LOCAL_B` | `1` | Chunks above 8,192 rows: each rank starts the shared expert for its own third of the second half before the rows of the others arrive. `0` waits for them |
| `DS41_TP3_AG_CHUNK_KB` | `4096` | A longer prefill all-gather runs in equal rounds of at most this size, so that one round is on the wire while the next one is copied. `0` returns to rounds of 12 MiB and a rest |
| `DS41_FORCE_PREFILL_FAST` | `15` and bit `16` | Prefill is split over the ranks from 256 rows. `15` returns to 640, as with four ranks. Changes the output of some chunks [with images](#short-chunks-with-images) |
| `DS41_PREFILL_MOE_P13C_MAX_M` | `384` | Above this row count, split prefill runs the tiled MoE kernels. `768` is the limit of four ranks |
| `DS41_TP3_WQB_FULL_L2PF` | `1` | At 9–42 decode rows, the MoE all-reduce wait prefetches the whole 15.7&nbsp;MB `wq_b` slice instead of its first 8&nbsp;MiB. `0` = as before |
| `DS41_DSPARK_WAIT_L2PF` | `1` | The six all-reduce waits of the drafter prefetch up to 2&nbsp;MiB of the weights read next. `0` = off, as with four nodes |
| `DS41_ENGRAM_QUEUE_LOOKAHEAD` | `1` | The last chunk of a prompt already reads the Engram rows for the next waiting prompt (default `1` on three and four nodes; `0` disables) |
| `DS41_DECODE_ATTN_HEAD_SPLIT` | `auto` | From 8 rows on, ranks 0 and 1 run their 24 heads as two overlapping blocks of 16. `8` runs three blocks of 8 instead |

The [tuning reference](tuning.md) says more about most of them.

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

After the start, every rank logs `EXPERIMENTAL world_size=3`, `split prefill (ping-pong, paired 32K, decoupled W2): on`, `single-batch prefill MoE above 384 rows: tiled (P24D, P24A)`, `single-batch prefill attention above layer 19: CQSP-64` and then `READY engine='ds41-fast-sm121a-v0.6-tp3'`.

## How prefill is split

- **Rows:** each rank keeps a third of the rows of a chunk: 5462, 5462 and 5460 of 16,384. The first two counts are equal and even, so that a pair of compressed KV rows never spans two ranks. All layers that run split use CQSP-64, which needs a pack without attention shards (the default). In a chunk of several prompts the last three layers do not, and above 7,167 rows the decoder layers of such a chunk do not either.
- **Halves:** a chunk of 7,168 rows or more is cut in two, so that one half computes while the other is on the wire: 4224 + 3968 rows of 8,192, and 9216 + 7168 of 16,384. Two chunks of 16,384 can run as a pair (paired 32K). If the log says `off`, a chunk runs as one batch.
- **Shorter chunks and the decoder tail:** they run as one batch. Above 384 rows they take the tiled MoE kernels, and four ranks do so above 768. The lower limit is for chunks such as the 593 rows of four short prompts; it is an estimate, not a measurement on three Sparks. If the log says `p13c`, they keep the kernel for few rows, which is exact but slower on long chunks. `DS41_PREFILL_MOE_P13C_MAX_M`, equal on every rank, moves the limit. The tail drops rows it no longer needs at layers 20, 24, 28 and 32, or at every layer with `DS41_TP3_CYCLIC3_CED=1`.
- **Engram:** each rank gets only the rows of its own third, about 11 MiB per peer and layer for 16,384 rows instead of 192 MiB. They travel over the host links, so `DS41_ENGRAM_ASYNC_ROCE_PREFILL` has no effect. `DS41_ENGRAM_SPARSE_A2A=0` on every rank returns to the full rows.

### Compare the prefill switches

Each of these returns to the earlier behaviour without a rebuild. Set the same value on all three ranks and restart. Ranks that differ do not start, except with `DS41_PP_LOCAL_B`, which each rank may set for itself.

| Setting | What it undoes |
| :--- | :--- |
| `DS41_DEC_CQSP64=0` | CQSP-64 attention in the decoder layers |
| `DS41_PP_LOCAL_B=0` | The early start on the rank's own third of the second half |
| `DS41_TP3_AG_CHUNK_KB=0` | The equal rounds of long all-gathers |
| `DS41_FORCE_PREFILL_FAST=15` or `DS41_SP_MIN_M=640` | Split prefill from 256 rows. Chunks of 256 to 639 rows then also leave the tiled MoE kernels, which need split prefill |
| `DS41_PREFILL_MOE_P13C_MAX_M=768` | Tiled MoE kernels at 385 to 768 rows |

None of the five has been timed on three Sparks yet.

### Short chunks with images

Split prefill from 256 rows gives text the same bits as before. A chunk of 256 to 639 rows that contains an image leaves the small-batch kernels for the prefill kernels, so its output can differ from that of a start with `DS41_FORCE_PREFILL_FAST=15`. Without images, or with `DS41_VISION=0`, nothing changes.

## Check the shards on one Spark

Optional, and useful before the first start with a new pack. It runs all three ranks one after the other on a single GPU, without network or engine, and compares them with one rank. Stop the engine on that Spark first; the test needs about 5&nbsp;GB.

```bash
make test-tp3-shard-oracle-gpu                             # synthetic weights
make test-tp3-shard-oracle-gpu TP3_ORACLE_ARGS="$PACK"     # layers 0 and 20 of the pack; needs all three rank files
```

- Projections, attention, W1/W3, logits and sampled tokens must match bit for bit.
- The sums after `wo_b` and W2 are compared with an exact FP64 sum. Their error may be at most 1.45 times that of four ranks. About 1.37 is normal for `wo_b`, because the three shares are uneven.
- `--tp4-pack DIR` also checks that a four-rank pack of the same checkpoint holds the same weights.

More tests check single parts with three-rank sizes, each on one Spark:

| Command | What it checks |
| :--- | :--- |
| `make test-ring3-gpu` | The GPU ring with three ranks in one process: reductions, gathers, merges, graph replay, more than 16 prefill reduce-scatters in a row, the Q heads that rank 2 sends (`DS41_TP3_QTAIL_HEADS`), a slow and a dead rank. Run it before the first start |
| `make test-tp3-width-gpu` | Expert and drafter kernels at width 768, and the uneven QKV, Engram and drafter shards. Needs about 13&nbsp;GB |
| `make test-tp3-prefill-moe-gpu` | The tiled prefill kernels at width 768 on 385 to 16,384 rows, also into the ring slots of each rank |
| `make test-p17g-attn-swa-gpu` | Attention with 24 heads |
| `make test-tp3-lmhead-g16-gpu` | The 4-bit LM head against the BF16 head on all three vocabulary shards |

`make bench-tp3-wob-rowslices-gpu` is a measurement, not a test. It takes a few seconds and tells whether starting part of `wo_b` during the network wait would save more than 10 µs per layer. The engine does not do that yet.

`make bench-tp3-router-shared-gpu` compares every bit of the two grids of `DS41_TP3_ROUTER_ONE_WAVE` with the old one and times 40 layers of each with a cold L2 cache, on one Spark. The last lines say which bits of the switch should be on. It does the same for `DS41_TP3_ROUTER_RANK2`: the router alone on rank 2, and the shared expert plus the CSR from rank 2's packet on ranks 0 and 1, with a pause of `--gather-us` in place of the network. The last lines have one verdict for `1` (up to 16 rows) and one for `2` (up to 32).

`make bench-tp3-qtail-gpu` times `wq_b` with 24, 22, 20 and 18 heads on one Spark, and what rank 2 needs for the heads it takes over. It compares every bit first. The last line says whether 18 heads save at least 8 µs per layer at 6 rows, the limit below which `DS41_TP3_QTAIL_HEADS` is not worth a run on three nodes.

## Benchmarks

Measured on three NVIDIA DGX Sparks in a switchless 200G RoCE ring (`v0.16.0`, built-in defaults, CUDA&nbsp;13.5.79 build, GPU clock capped at 2,200&nbsp;MHz, Vision ON, `DS41_KV_TOKENS=8388608`, `DS41_ENGRAM_CACHE_MIB=2048`):

### SparkModelBench (7/7 lanes, `--effort low`, suite `f69e4fda7cc9`)

| Test | TP=3 Switchless Ring (`v0.16.0`) |
| :--- | :--- |
| **SparkIndex 2.3** | **85.2** (`11/12` quality, `15/15` gates, `20.0/20.0` fidelity) |
| Decode, code / prose / structured | **105.7** / **65.3** / **142.3**&nbsp;tok/s |
| Concurrency (C1 / C2 / C4 / C8) | 80.1 / 111.5 / **165.7** / **226.4**&nbsp;tok/s |
| Staggered C4 wall (gap) | **17.66&nbsp;s** (1.60–1.69&nbsp;s) |
| Cold prefill (8K / 32K / 64K / 128K / 256K) | 10,217 / 12,671 / 13,512 / **13,514** / 13,398&nbsp;tok/s |
| Warm replay TTFT (8K–256K) | **0.004–0.010&nbsp;s** (`646.5×` speedup) |
| 2-hop needles (16K–128K) &amp; NLL | **24/24** (`64.29&nbsp;s`) · short `1.29592` / 32K `0.55450` (`0` non-finite) |

### `speedbench` and `sparkDash` (`v0.19.0`)

| Suite | Result |
| :--- | :--- |
| **`speedbench` quick** (`30/30` valid, `2/2` sentinels identical) | **87.1&nbsp;tok/s** geomean (`88.0` median, **144.4&nbsp;ms** TTFT): agentic `103.6`, code `99.8`, structured `96.9`, longctx `88.7`, prose `73.9`, multilingual `73.1`&nbsp;tok/s |
| **`sparkDash` concurrent decode** | C1 `69.9` · C4 `122.8` · C8 `163.6` · C32 `324.9` (two runs) · **C64 `450.6`** (median of three: `425.4` right after a start, `450.6`, `452.7`)&nbsp;tok/s |
| **`sparkDash` cold prefill**, tokens / TTFT | 32K `13,790` · 64K `14,449` · 128K `14,472` · 256K `14,503`&nbsp;tok/s (net of 124.4&nbsp;ms: `14,551` · `14,856` · `14,674` · `14,604`) |

### `sparkDash`, `speedbench`, `RealMark` and Vision (`v0.16.0`)

| Suite | Result |
| :--- | :--- |
| **`sparkDash` concurrent decode** (prose, `T=1.0`, thinking on, 400&nbsp;tok/req) | C8 `163.3` · C16 `228.6` · C32 `315.5` · **C64 `437.2`&nbsp;tok/s** |
| **`sparkDash` cold prefill** (net, 123.9&nbsp;ms overhead) | 4K `10,754` · 8K `12,978` · 16K `13,134` · 32K `13,726` · 64K `13,944` · **128K `14,094`** · 256K `13,612`&nbsp;tok/s |
| **`speedbench` quick** (`30/30` valid, `2/2` sentinels identical) | **80.7&nbsp;tok/s** geomean (`80.3` median, **147.5&nbsp;ms** TTFT): agentic `96.0`, code `91.9`, structured `88.0`, longctx `82.2`, multilingual `69.1`, prose `68.7`&nbsp;tok/s |
| **`RealMark` quick** (1 lane, 3 tasks, 21K ctx, thinking off) | **1,641.3 · 98.5% (A)** (`3/3` in `42.64&nbsp;s`, `78.9`&nbsp;tok/s decode, `8,743`&nbsp;tok/s prefill, `0%` think leak) |
| **Multi-image Vision** (`5 × 1400×1400` PNG, `5,021` prompt tokens) | **PASS** in `7.15&nbsp;s` (default tensor-core ViT attention, `3.55×` faster cold 1400×1400: `9.48 s → 2.67 s`) |

See [TP=4](tp4.md#results) for the four-Spark comparison.
