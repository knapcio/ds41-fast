# Three Sparks (TP=3 Switchless Ring)

**Status: qualified in v0.16.0 on a live switchless ring (SparkIndex 2.3 = 85.2).** Three Sparks run the full GPU-Direct RoCE ring, split prefill (16,384-token chunks), paired 32K, Vision ON and an 8.4M-token elastic KV pool. The engine refuses three ranks unless `DS41_ENABLE_TP3=1` is set on every rank; the launcher sets it.

**v0.20.0 (2026-12-27):** one answer at 86.8&nbsp;tok/s on average, eight together at 178.0&nbsp;tok/s, and the first token of a new prompt of 128K tokens after 8.86&nbsp;s ([results](#speedbench-and-sparkdash-v0200)). A start takes about 36&nbsp;s. SparkIndex, SparkModelBench and RealMark are from v0.16.0.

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
- **Off:** a few fast paths that need four ranks, among them the two- and four-wave sends and tensor-parallel vision. Each rank logs the full list at startup (`world_size=3 (TP3) keeps these off`).
- **On by default (TP4 parity):**
  - Live-verified on three Sparks: layer 20 checkpoints (`DS41_L20_CKPT=1`, 512&nbsp;MiB/rank), EditCopy gutter/JSON/long (`DS41_EDIT_COPY_GUTTER=1`, `DS41_EDIT_COPY_JSON=1`, `DS41_EDIT_COPY_LONG=127`), and 4,096-row batch prefill (`DS41_FOLLOWUP_SHARED=1`, `DS41_PACKED_SHORT_PREFILL=1`, `DS41_PREFIX_SPLIT=1`).
  - Host-verified parity (pending live three-Spark timing): prompt-end SWA tail checkpoints (`kept_end`, auto-disabled via cluster vote if headroom is tight), pre-`<think>` checkpoints (`DS41_PRE_THINK_CKPT=1`), Latin draft vocabulary (`DS41_DRAFT_VOCAB=1`, auto-skips if free RAM is below headroom), 12&nbsp;MiB / 4-CTA attention-core L2 prefetch (`DS41_ATTN_L2PF_MB=12`), RDMA relaxed ordering (`DS41_RDMA_RELAXED_ORDERING=3`), fused decode KV search (`DS41_KV_SEARCH_ASIDE=3`), grouped decode indexer split (`DS41_IDX_SPLIT=1`), greedy tree V2 + `F=2` forks (`DS41_GREEDY_TREE_V2=1`, `DS41_C1_TREE_MAX_FORKS=2`), Wide-Verify (`DS41_WIDE_VERIFY_MAX_M=1024`), and filtered sampling fast paths (`DS41_FILTER_SHORTLIST=1`, `DS41_FILTER_PASS_LIST=1`).

## Cables

Three 200G QSFP DAC cables, and every Spark is one hop from both others. Port 0 goes to the next rank, port 1 to the previous one. [Each cable needs two subnets](switchless-ring.md#cable-and-address-plan), one per device pair. Example with `/24` networks and MTU 9000; the last number is the rank plus one:

| Cable | First device pair (`rocep1s0f0` → `rocep1s0f1`) | Second device pair (`roceP2p1s0f0` → `roceP2p1s0f1`) |
| :--- | :--- | :--- |
| Rank 0 → 1 | `10.12.1.1` → `10.12.1.2` | `10.12.2.1` → `10.12.2.2` |
| Rank 1 → 2 | `10.23.1.2` → `10.23.1.3` | `10.23.2.2` → `10.23.2.3` |
| Rank 2 → 0 | `10.13.1.3` → `10.13.1.1` | `10.13.2.3` → `10.13.2.1` |

The three-node ring is part of `ds41-fast`. It does not use `sparknet`, so leave out `SPARKNET_DIR`, `DS41_SPARKNET_MAP` and the JSON map of the [four-node ring](switchless-ring.md). To check a cable, use [its `ib_write_bw` test](switchless-ring.md#verify-four-nodes) with your addresses.

## Two cables with rank 0 in the middle

For three adjacent Sparks on an open chain, put the middle Spark first in
`DS41_HOSTS` and `DS41_PEERS`. Set `DS41_TP3_CHAIN=1` on its own line in
`cluster.conf`. Leave `DS41_TP3_SWITCHED` off. Use the same four entries in
`DS41_VERBS` as for the triangle. Connect rank 0 port 0 to rank 1 port 1,
and rank 0 port 1 to rank 2 port 0. The unused ports on 1 and 2 can stay
connected to a fourth Spark. Only rank 0 needs to reach both tips for setup.
Allow the extra TCP setup ports at the base port plus 9 and 10 on rank 0.

Rank 0 runs one host thread to relay traffic between the tips over a second
pair of RoCE links. The relay forwards the bytes in each direction without
reducing them. The destination sees the usual TP3 rank order, data and flag.
Allow about 288 MiB extra pinned memory on rank 0 with Direct-MR. Both
cables carry the relayed data too, so expect lower bandwidth than a triangle.
All ranks must agree on the topology before they open the RDMA links.

For a hardware check without model weights, build
[`test_chain3_roce`](../tests/test_chain3_roce.cpp) with the command at the
top of that file. Run `./test_chain3 RANK MIDDLE_IP 0` on all three nodes
at once using a private address for rank 0. Use `1` as the last argument
on all ranks if rank 0 connects to rank 1 on port 1. This test assumes GID
index 3 and uses TCP ports 29671, 29672, 29681 and 29682 on rank 0.
Check that all three ranks print PASS.

## Settings

Copy [`scripts/cluster3.conf.example`](../scripts/cluster3.conf.example) to `cluster.conf`. What differs from four Sparks:

| Setting | Three Sparks in a ring |
| :--- | :--- |
| `DS41_HOSTS` | Three SSH aliases. Three hosts select TP=3 |
| `DS41_PEERS` | Three addresses at which the Sparks reach each other, for handshakes and control traffic. Best are the **Tailscale** addresses, see [below](#control-traffic-over-the-cables). Management-LAN addresses work too. A cable address needs a route, because only one of the other two Sparks reaches it directly |
| `DS41_VERBS` | Four devices: two of the cable to the next rank, then two of the cable to the previous rank. Cabled the other way round? Swap the two pairs |
| `DS41_KV_TOKENS` | `8388608`. This reserves 7&nbsp;GiB of address space, not memory: the [elastic KV pool](tuning.md) maps about 356&nbsp;MiB at the start, grows on demand and stops where less than 3,584&nbsp;MiB (`DS41_MIN_FREE_MIB` + 512) would stay free. How much of the pool fits therefore depends on `MemAvailable`. With `DS41_KV_VMM=0` all of it is allocated at the start, so go back to `2097152` there |
| `DS41_ENGRAM_CACHE_MIB` | `2048`. The start holds back 4&nbsp;GiB for the KV pool and 4&nbsp;GiB as a floor, so the cache gets its full size from 10,240&nbsp;MiB `MemAvailable` on (`hard_clamped=0` in the log). The v0.22.0 parity defaults reserve ~640&nbsp;MiB of hard buffers (`DS41_L20_CKPT=1`, `DS41_WIDE_VERIFY_MAX_M=1024`, 4K follow-up taps/hidden) plus optional headroom-gated pools (`kept_end`, `DS41_DRAFT_VOCAB`) ahead of Engram sizing, so a tight node gets a smaller Engram cache (or set `DS41_L20_CKPT=0` to reclaim 512&nbsp;MiB). Raise `DS41_ENGRAM_CACHE_MIB` only after checking `hard_clamped=0` in the log |
| `DS41_PREFILL_CHUNK`, `DS41_PF_SCRATCH` | `16384` and `1`, the same on every rank. `DS41_PF_SCRATCH=1` (also the default) shares scratch buffers to save memory. Use a chunk of `8192` on every rank if a node runs short. If a node has less than about 9.7&nbsp;GiB of free memory after loading its pack, all nodes use 8192, and the log says which node it was |
| `DS41_VISION` | `1`: images are on. `0` serves text only |

Do not set `DS41_VISION_TP=1` and do not pack with `--shard-vision`. Both need four ranks and stop with an error.

These switches matter only with three Sparks, or work differently there:

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `DS41_RING_DIRECT` | `1` | `0` moves the collectives from the GPU ring to the CPU. Decode graphs, split prefill and the uneven QKV, Engram and drafter shards then stay off as well |
| `DS41_SP_PREFILL` | `1` | `0` returns to one all-reduce of all rows per sublayer |
| `DS41_PAGE_KINDS` | `1` | The start sorts the memory so that the weights read faster: 4.3 to 4.8% less time per step. The start takes 12 to 16&nbsp;s longer for that, and 0.2 to 0.4&nbsp;GiB less memory stays free ([details](tuning.md#ds41_page_kinds)); `0` = off |
| `DS41_VISION_DP` | `auto` | Resolves to off on three Sparks because control traffic may cross management LAN/Wi-Fi. Set `1` to opt in and spread the images of a request [over all three Sparks](vision.md#several-images-at-once-on-two-three-or-four-nodes-ds41_vision_dp) |
| `DS41_VISION_ASYNC` | `0` | `1` encodes images in slices of about 40 ms between decode steps, so other streams do not wait for the whole image ([vision.md](vision.md#images-without-a-decode-pause-ds41_vision_async)). On by default with two and four Sparks, not run on three yet |
| `DS41_TP3_RANK2_BALANCE` | `0` | `1` gives rank 2, which has 8 attention heads fewer, more of two other projections. The output stays the same |
| `DS41_TP3_ROUTER_RANK2` | `2` | Rank 2 computes the MoE router for all three ranks in decode passes up to 32 rows (`1` limits to 16 rows, `0` disables), with one small exchange per layer. The output stays bit-identical |
| `DS41_TP3_QTAIL_HEADS` | `auto` | Rank 2 computes the last 6 (up to 12 rows) or 4 (13–32 rows) Q heads of ranks 0 and 1 and sends them over the ring (`2`, `4`, `6` fix the count; `0` disables). The output stays bit-identical |
| `DS41_TP3_MOE_2WAVE_AR` | `0` | `1` sends the MoE output of decode passes with 17 to 64 rows in two waves, the first one while W2 still computes the second. The output stays bit-identical. Not yet timed ([tuning.md](tuning.md)) |
| `DS41_TP3_VISION_ROCE` | `1` | Image features go from rank 0 to ranks 1 and 2 over RoCE. `0` sends them over the management network: same answers, but running chats wait longer for a new picture when that network is Wi-Fi ([measured](tuning.md#ds41_tp3_vision_roce)) |
| `DS41_DECODE_RSAG_MIN_BYTES_ATTN` | `327680` | From this size on the attention all-reduce takes two rounds instead of one hop. 20,480 bytes are one row, so the default is 16 rows. The MoE all-reduce has its own limit, `DS41_DECODE_RSAG_MIN_BYTES`, `524288` (26 rows) |
| `DS41_RING_WAIT_L2PF_AFTER_R1` | `0` | `1` holds the weight prefetch of the two-round MoE all-reduce back until the first round is done |
| `DS41_TP3_COST_SCALE` | `0` | `1` plans the drafts of several requests with estimated step times for three ranks instead of those measured on four. A single request keeps its [measured ones](#step-times-of-one-request), only its first guess of the speed and the prices of experts and long contexts are scaled |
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
| `DS41_EDIT_COPY` | `1` | Copied drafts for text that repeats earlier text with changes. `0` = off |
| `DS41_DSPARK_WAIT_L2PF` | `1` | The six all-reduce waits of the drafter prefetch up to 2&nbsp;MiB of the weights read next. `0` = off, as with four nodes |
| `DS41_ENGRAM_QUEUE_LOOKAHEAD` | `1` | The last chunk of a prompt already reads the Engram rows for the next waiting prompt (default `1` on three and four nodes; `0` disables) |
| `DS41_DECODE_ATTN_HEAD_SPLIT` | `auto` | From 8 rows on, ranks 0 and 1 run their 24 heads as two overlapping blocks of 16. `8` runs three blocks of 8 instead |

The [tuning reference](tuning.md) says more about most of them.

### Control traffic over the cables

With Tailscale on all three Sparks, use their `100.x.y.z` addresses in `DS41_PEERS`. Tailscale finds the cables by itself. Check it on each Spark, the answer must name a cable address:

```bash
tailscale ping spark-02     # pong from spark-02 (100.x.y.z) via 10.12.2.2:41641 in 1ms
```

This matters most when the management network is Wi-Fi. Up to v0.19.0, new prompts and running answers waited for it whenever all 64 slots held conversations or the KV pool grew; with the Tailscale addresses v0.19.0 does not have these pauses either. Since v0.20.0 these messages use the cables. Four prompts of 15K tokens, one second apart, `DS41_PEERS` on Wi-Fi, eight rounds after other long prompts:

| Version | Rounds with a pause above 1.6&nbsp;s | Longest pause of a round, mean / highest | All four answers done |
| :--- | ---: | ---: | ---: |
| v0.19.0 | 7 of 8 | 2.0 / 2.6&nbsp;s | 18.4&nbsp;s |
| v0.20.0 | 0 of 8 | 1.4 / 1.5&nbsp;s | 17.0&nbsp;s |

Pictures and log probabilities of a prompt normally use the cables, too ([exceptions](switchless-ring.md#wired-200g-control-plane-ds41_peers)). The masks of a JSON schema use the cables, and only when the schema refuses a token ([details](tuning.md#ds41_json_schema)). `DS41_VISION_DP=1` adds up to about 20 MiB for each picture. If RDMA for pictures is not available, another 20 MiB go this way.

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

- **Rows:** each rank keeps a third of the rows of a chunk: 5462, 5462 and 5460 of 16,384. The first two counts are equal and even, so that a pair of compressed KV rows never spans two ranks. All layers that run split use CQSP-64, which needs a pack without attention shards (the default). In a chunk of several prompts the last three layers do not.
- **Halves:** a chunk of 7,168 rows or more is cut in two, so that one half computes while the other is on the wire: 4224 + 3968 rows of 8,192, and 9216 + 7168 of 16,384. Two chunks of 16,384 can run as a pair (paired 32K). If the log says `off`, a chunk runs as one batch.
- **Shorter chunks and the decoder tail:** they run as one batch. Above 384 rows they take the tiled MoE kernels, and four ranks do so above 768. The lower limit is for chunks such as the 593 rows of four short prompts; it is an estimate, not a measurement on three Sparks.

  If the log says `p13c`, they keep the kernel for few rows, which is exact but slower on long chunks. `DS41_PREFILL_MOE_P13C_MAX_M`, equal on every rank, moves the limit.

  The tail drops rows it no longer needs at every layer ([exceptions](tuning.md#ds41_tp3_cyclic3_ced)). With `DS41_TP3_CYCLIC3_CED=0` it does so only at layers 20, 24, 28, 32 and 36 while it runs split.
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

## Short next turns and copied drafts

Both are on by default with three Sparks since v0.20.0. The output stays the same.

**The next turn of a conversation** with up to 1,024 new tokens computes only these (`DS41_PREFIX_MICRO_CONT`). Before, it computed about the last 5,000 tokens again. First text at the client, median of five, in ms:

| Cached tokens | 60 new, before / now | 200 new | 450 new | 900 new |
| ---: | ---: | ---: | ---: | ---: |
| 6,000 | 604 / **108** | 604 / **210** | 603 / **236** | 598 / **286** |
| 16,800 | 793 / **112** | 797 / **213** | 779 / **242** | 744 / **298** |
| 33,000 | 841 / **114** | 803 / **219** | 808 / **247** | 770 / **302** |
| 60,000 | 638 / **122** | 636 / **224** | 639 / **251** | 643 / **311** |

**Copied drafts** (`DS41_EDIT_COPY`) help where an answer repeats earlier text with changes. One stream, own prompts, only the time of the decode steps:

| Text | Before | Now | |
| :--- | ---: | ---: | ---: |
| Agent (5 prompts) | 131.9&nbsp;tok/s | **137.9** | +4.5% |
| Edits (5) | 152.3 | **159.8** | +4.9% |
| Structured (6) | 119.7 | **123.8** | +3.4% |
| Code (8), temperature 0 / 1 | 122.6 / 121.9 | **124.9 / 125.6** | +1.9% / +3.0% |
| Prose (8) | 68.4 | 68.4 | 0.0% |

Ten of the 24 prompts that are not prose gain 3 to 37%, and some lose up to 2.7%.

## Step times of one request

How many drafts are checked depends on what a step costs. Since v0.20.0 one request plans with step times from measurements on three Sparks (within 2% of the medians), before with those of four Sparks and an estimate for nine rows:

| Rows in a step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before, ms | 21.0 | 23.4 | 25.9 | 27.8 | 29.9 | 31.8 | 33.6 | 34.9 | 36.1 |
| Now, ms | 23.6 | 27.0 | 30.4 | 33.6 | 36.9 | 40.4 | 43.8 | 47.1 | 50.4 |

A second draft for the same place costs 2.4 ms, the row behind it 2.3 ms. With a temperature above 0, prose gets about 1.5% faster (8 of 8 own prompts, 90% range +1.0 to +2.0%). At temperature 0 there is no measured change. The output stays the same. `DS41_C1_TREE_COST_V2_MS`, `DS41_C1_TREE_V2_SIBLING_MS` and `DS41_C1_TREE_V2_CONT_MS` set other values.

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
| `make test-attn-swa-gpu` | Attention with 24 heads |
| `make test-tp3-lmhead-g16-gpu` | The 4-bit LM head against the BF16 head on all three vocabulary shards |

`make bench-tp3-wob-rowslices-gpu` is a measurement, not a test. It takes a few seconds and tells whether starting part of `wo_b` during the network wait would save more than 10 µs per layer. The engine does not do that yet.

`make bench-tp3-router-shared-gpu` compares every bit of the two grids of `DS41_TP3_ROUTER_ONE_WAVE` with the old one and times 40 layers of each with a cold L2 cache, on one Spark. The last lines say which bits of the switch should be on.

It does the same for `DS41_TP3_ROUTER_RANK2`: the router alone on rank 2, and the shared expert plus the CSR from rank 2's packet on ranks 0 and 1, with a pause of `--gather-us` in place of the network. The last lines have one verdict for `1` (up to 16 rows) and one for `2` (up to 32).

`make bench-tp3-qtail-gpu` times `wq_b` with 24, 22, 20 and 18 heads on one Spark, and what rank 2 needs for the heads it takes over. It compares every bit first. The last line says whether 18 heads save at least 8 µs per layer at 6 rows, the limit below which `DS41_TP3_QTAIL_HEADS` is not worth a run on three nodes.

## Benchmarks

**Newest numbers:** [v0.22.0 against v0.21.0](benchmarks.md#against-v0210). The tables below are older.

Three NVIDIA DGX Sparks in a switchless 200G RoCE ring, default settings, CUDA&nbsp;13.5.79 build, GPU clock capped at 2,200&nbsp;MHz, vision on. Each heading names its version.

### `speedbench` and `sparkDash` (`v0.20.0`)

All published `speedbench` tables ran with reasoning effort 75: from v0.20.3 on, use `--effort high` to repeat them ([why](benchmarks.md#speedbench-effort)).

| `speedbench` quick, one stream | Decode |
| :--- | ---: |
| **All (geomean)** | **86.8&nbsp;tok/s** |
| Code | 98.0&nbsp;tok/s |
| Prose | 73.8&nbsp;tok/s |
| Structured | 96.6&nbsp;tok/s |
| Agentic | 104.8&nbsp;tok/s |
| Long context | 88.8&nbsp;tok/s |
| Multilingual | 73.1&nbsp;tok/s |

30 prompts at temperature 0, first token after 0.14&nbsp;s (median).

| `sparkDash` prompt | 8K | 32K | 64K | 128K | 256K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Cold prefill, tokens / TTFT, tok/s | 10,983 | 13,838 | 14,537 | 14,797 | 14,715 |

`sparkDash` itself subtracts the 0.12&nbsp;s of a very short prompt ([how](benchmarks.md#how-sparkdash-measures)): 14,593&nbsp;tok/s at 32K and 15,004&nbsp;tok/s at 128K.

| `sparkDash`, chats at once | 4 | 8 | 32 (v0.19.0) | 64 (v0.19.0) |
| :--- | ---: | ---: | ---: | ---: |
| Decode together, tok/s | 135.0 | 178.0 | 324.9 | 450.6 |

Prose, temperature 1.0, 400 tokens per answer. 32 chats: two runs. 64 chats: median of three, the first one right after a start gave 425.4.

### SparkModelBench (`v0.16.0`, 7/7 lanes, `--effort low`, suite `f69e4fda7cc9`)

| Test | TP=3 Switchless Ring (`v0.16.0`) |
| :--- | :--- |
| **SparkIndex 2.3** | **85.2** (`11/12` quality, `15/15` gates, `20.0/20.0` fidelity) |
| Decode, code / prose / structured | **105.7** / **65.3** / **142.3**&nbsp;tok/s |
| Concurrency (C1 / C2 / C4 / C8) | 80.1 / 111.5 / **165.7** / **226.4**&nbsp;tok/s |
| Staggered C4 wall (gap) | **17.66&nbsp;s** (1.60–1.69&nbsp;s) |
| Cold prefill (8K / 32K / 64K / 128K / 256K) | 10,217 / 12,671 / 13,512 / **13,514** / 13,398&nbsp;tok/s |
| Warm replay TTFT (8K–256K) | **0.004–0.010&nbsp;s** (`646.5×` speedup) |
| 2-hop needles (16K–128K) &amp; NLL | **24/24** (`64.29&nbsp;s`) · short `1.29592` / 32K `0.55450` (`0` non-finite) |

### `sparkDash`, `speedbench`, `RealMark` and Vision (`v0.16.0`)

| Suite | Result |
| :--- | :--- |
| **`sparkDash` concurrent decode** (prose, `T=1.0`, thinking on, 400&nbsp;tok/req) | C8 `163.3` · C16 `228.6` · C32 `315.5` · **C64 `437.2`&nbsp;tok/s** |
| **`sparkDash` cold prefill** (net, 123.9&nbsp;ms overhead) | 4K `10,754` · 8K `12,978` · 16K `13,134` · 32K `13,726` · 64K `13,944` · **128K `14,094`** · 256K `13,612`&nbsp;tok/s |
| **`speedbench` quick** (`30/30` valid, `2/2` sentinels identical) | **80.7&nbsp;tok/s** geomean (`80.3` median, **147.5&nbsp;ms** TTFT): agentic `96.0`, code `91.9`, structured `88.0`, longctx `82.2`, multilingual `69.1`, prose `68.7`&nbsp;tok/s |
| **`RealMark` quick** (1 lane, 3 tasks, 21K ctx, thinking off) | **1,641.3 · 98.5% (A)** (`3/3` in `42.64&nbsp;s`, `78.9`&nbsp;tok/s decode, `8,743`&nbsp;tok/s prefill, `0%` think leak) |
| **Multi-image Vision** (`5 × 1400×1400` PNG, `5,021` prompt tokens) | **PASS** in `7.15&nbsp;s` (default tensor-core ViT attention, `3.55×` faster cold 1400×1400: `9.48 s → 2.67 s`) |

See [TP=4](tp4.md#results) for the four-Spark comparison.
