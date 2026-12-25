# Two Sparks (TP=2 with NVMe offload)

**Status: ✅ Qualified.** Two DGX Sparks, connected by one cable, run DeepSeek-V4.1-Flash-1214 with its original weights. Each Spark computes half of every layer. The model is larger than the memory of both together, so each Spark keeps most of its share of the routed experts in RAM and reads the others from its SSD when a layer needs them.

This page has what is specific to two Sparks. The build and the API are the same for all topologies and are described in [Running ds41-fast](running.md).

- One Spark? [TP=1](tp1.md)
- Three Sparks? [TP=3](tp3.md)
- Four Sparks? [With a switch](tp4.md) or [in a cable ring](switchless-ring.md)

## What you need

- 2 × NVIDIA DGX Spark with the software from the [stack table](running.md#verified-nvidia-dgx-spark-stack)
- 1 × 200G QSFP DAC cable between them. No switch. A second cable is optional
- A management network (RJ-45 or Wi-Fi) for SSH
- Enough space on the internal NVMe SSD of each Spark (see below). Do not put the packs on a network share or a USB disk
- No other large program on the machines. The engine uses nearly all of the memory
- Better without a desktop session. The engine can then also use 1,968&nbsp;MiB per Spark that the firmware keeps for the display ([details](#how-it-works))

### Disk space

| What | Each Spark | Needed for |
| :--- | ---: | :--- |
| `rank<r>.experts.bin`: half of each of the 15,360 routed experts | 139.0&nbsp;GB | Running |
| `engram_L1_rank<r>.bin` and `engram_L14_rank<r>.bin` | 104.9&nbsp;GB (2 × 52.4) | Running |
| `rank<r>.ds41`: everything else | 13.6&nbsp;GB | Running |
| **Whole share** | **257.8&nbsp;GB** | Running |

While you pack, rank 0 holds the checkpoint (about 510&nbsp;GB) and both shares, about 1.1&nbsp;TB together. A drive of 1&nbsp;TB is too small for that. In that case, keep the checkpoint on an external disk or pack on another machine. The engine never reads the checkpoint, so you can delete it after packing.

## Cable and addresses

Connect **port 0 of one Spark to port 0 of the other**. Each port shows up as two RDMA devices, because it sits on two PCIe links. One device carries only about half of the 200G, so use both and give each its own subnet. Example with `/24` networks and MTU 9000:

| Device, the same on both Sparks | Rank 0 | Rank 1 |
| :--- | :--- | :--- |
| `rocep1s0f0` | `10.12.1.1` | `10.12.1.2` |
| `roceP2p1s0f0` | `10.12.2.1` | `10.12.2.2` |

`rdma link` shows which network interface belongs to which device. Set the addresses and the MTU on those interfaces so that they survive a reboot.

**Check the cable** before the first start, with both devices at once. `3` is the usual GID index; `show_gids` lists yours.

```bash
# on rank 1
ib_write_bw -d rocep1s0f0   -x 3 -p 18515 -D 5 --report_gbits &
ib_write_bw -d roceP2p1s0f0 -x 3 -p 18516 -D 5 --report_gbits & wait
# on rank 0
ib_write_bw -d rocep1s0f0   -x 3 -p 18515 -D 5 --report_gbits 10.12.1.2 &
ib_write_bw -d roceP2p1s0f0 -x 3 -p 18516 -D 5 --report_gbits 10.12.2.2 & wait
```

A good cable gives about the same [rates as in the ring guide](switchless-ring.md#verify-four-nodes). The engine does the rest itself; `sparknet` is not needed.

**Second cable (optional):** connect port 1 to port 1, give `rocep1s0f1` and `roceP2p1s0f1` two more subnets, and list all four devices in `DS41_VERBS`.

## Pack the model

[Build the engine](running.md#1-build-on-gb10) on rank 0 first. Then run this at the root of the repository, in the same Python environment:

```bash
REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214
MODEL="$HOME/models/${REPO##*/}"
PACK="$HOME/models/ds41-pack-tp2"

hf download "$REPO" --local-dir "$MODEL"
python3 pack/pack_model_1214.py --model-dir "$MODEL" \
  --all-ranks --world-size 2 --out-dir "$PACK"
python3 pack/export_aux_tables_1214.py --model-dir "$MODEL" \
  --world-size 2 --out-dir "$PACK" --split-engram --cert-int8
cp "$MODEL/tokenizer.json" "$PACK/tokenizer.json"
python3 -B pack/export_engram_hash_1214.py --tokenizer "$PACK/tokenizer.json" --out-dir "$PACK"
ls -l "$PACK"
```

- The packer writes the experts to their own files, `rank<r>.experts.bin`, for one and two Sparks. Do not turn this off with `--no-split-experts-bin`: the launcher stops without them.
- A pack for one, three or four Sparks does not work here.
- To pin one revision of the checkpoint, use the [longer version of these steps](running.md#2-pin-the-checkpoint-and-pack-all-ranks) with `WORLD=2`.

Copy the build and the share of rank 1 to the second Spark, here `spark-02`, and compare the checksums:

```bash
files=(rank1.ds41 rank1.experts.bin engram_L1_rank1.bin engram_L14_rank1.bin engram_manifest.json
       ds41_cert_int8_head_rank1.bin cert_int8_manifest.json engram_hash_meta_1214.bin
       pack_manifest.json tokenizer.json)
ssh spark-02 'mkdir -p ds41-run models/ds41-pack-tp2'
rsync -a "$HOME/ds41-run/"{ds41-serve,libds41_fast.so} spark-02:ds41-run/
(cd "$PACK" && rsync -a --info=progress2 "${files[@]}" spark-02:models/ds41-pack-tp2/)
(cd "$PACK" && sha256sum "${files[@]}") | ssh spark-02 'cd models/ds41-pack-tp2 && sha256sum -c -'
```

This comparison matters: the start checks the header and the table of `rank<r>.experts.bin`, but not the weights in it (`DS41_VERIFY_EXPERTS_SHA256=1` does, see [tuning](tuning.md)).

Rank 0 needs the same ten files with `rank0` in their names. Afterwards you can delete the files of rank 1 there.

Optional: this checks the free memory, the MTU, the error counters of the link and the headers of the pack files. Run it on each Spark with its own rank, and name the two network interfaces of the cable:

```bash
python3 scripts/fleet-doctor.py --world-size 2 --rank 0 --pack-dir "$HOME/models/ds41-pack-tp2" \
  --roce-ifaces INTERFACE_1 INTERFACE_2
```

## Configure and start

```bash
cp -n scripts/cluster2.conf.example cluster.conf
"${EDITOR:-vi}" cluster.conf                       # hosts and addresses
scripts/cluster_start.sh --config cluster.conf --dry-run
scripts/cluster_start.sh --config cluster.conf

curl -fsS http://127.0.0.1:8199/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Say hello."}],"max_tokens":64}'
```

What to change in [`scripts/cluster2.conf.example`](../scripts/cluster2.conf.example), with the addresses from above:

```bash
DS41_HOSTS=(spark-01 spark-02)                          # two hosts select TP=2; rank 0 first
DS41_PEERS=10.12.1.1:29610,10.12.1.2:29610              # same order
DS41_VERBS=rocep1s0f0:3,roceP2p1s0f0:3                  # device:GID index
# Two cables:
#DS41_VERBS=rocep1s0f0:3,roceP2p1s0f0:3,rocep1s0f1:3,roceP2p1s0f1:3
```

- **`DS41_HOSTS`** are SSH names. The Spark that you start from needs SSH without a password to both, also to itself.
- **`DS41_PEERS`** carries the first handshake and control traffic. The addresses of the cable work, and so do those of the management network. The model data always goes over the devices in `DS41_VERBS`.

To stop:

```bash
scripts/cluster_stop.sh --config cluster.conf
```

A start takes {{tp2.start.seconds}}&nbsp;s. The logs are `~/.cache/ds41-fast-cluster/rank<r>.log` on each Spark. A good start has these lines on both, with the same `residency_digest`:

```text
[ds41_engine] rank=0 NVMe offload ACTIVE (avg_cap=..., min_layer_cap=..., split_rows=..., dynamic_k=1, ...)
READY engine='ds41-fast-sm121a-v0.6-tp2'
```

The server listens on `127.0.0.1:8199` of rank 0 only and has no authentication. To use it from another computer, forward the port: `ssh -N -L 8199:127.0.0.1:8199 spark-01`.

<a id="how-tp2-native-lossless-works"></a>

## How it works

- **Experts on the SSD.** The model has 40 layers with 384 routed experts each. Each Spark has half of every expert, 8.629&nbsp;MiB, together 129&nbsp;GiB on its SSD. RAM holds {{tp2.start.experts_avg}} of the 384 per layer on average, between {{tp2.start.experts_min}} and {{tp2.start.experts_max}}: layers that spread their work over more experts get more places. While the server runs, the engine learns which experts are used together, keeps those that go with the present text and replaces the others.
- **Compact experts.** On the SSD and in RAM, an expert takes 8.629&nbsp;MiB instead of 9, because its scale bytes are stored as one base byte per row plus small offsets. The few rows that do not fit this form stay as they are. The kernels rebuild the original bytes, so the result has the same bits. Both Sparks need the same form of the experts file.
- **Reading a missing expert.** The engine reads it with `io_uring` straight from the drive into memory that the GPU can use, without the page cache. The first two weight matrices come first, so that the GPU starts with them while the third is still being read. The experts files are only read, never written.
- **Both Sparks in step.** The two halves of an expert are needed at the same moment. Both Sparks therefore keep the same experts in RAM and replace them in the same order. `residency_digest` in the log is a checksum of that state.
- **Read-ahead.** While a layer computes and the drive has nothing else to do, each Spark reads up to 4 experts that the next layer will probably need, guessed from past requests. A guess is only read while guesses like it have been right often enough. With a single chat that is almost never the case, so the read-ahead mostly helps when several chats run at the same time. A wrong guess costs a read and nothing else.
- **Long prompts.** Prefill runs in chunks of 16,384 tokens. For each chunk, a layer reads only the missing experts that the chunk uses, each of them once, in waves of up to 40, and computes one wave while the next one is read. A long prompt therefore costs far fewer reads per token than decoding.
- **Drafts.** Speculative decoding verifies several drafted tokens at once. More tokens need more experts, so the engine makes drafts shorter when many experts are missing, and longer when most are in RAM.
- **More memory for experts.** The draft model uses the LM head (the last matrix, which scores the next token) of the main model and keeps no copy of its own, which saves 281&nbsp;MiB per Spark. The vision weights are loaded when an image arrives and dropped after 60&nbsp;s without one. On Sparks without a desktop session, the engine also uses 1,968&nbsp;MiB of display memory that Linux does not count as RAM. If that memory is not available, the log says why, and the engine starts without it.
- **Same output.** Which experts are in RAM decides how fast a token comes, never which token. The weights are the original ones, and a request gives the same output alone or next to others. The output is not expected to match that of one, three or four Sparks bit for bit, because each of them adds up a different number of partial sums.

The [Engram tables](architecture.md) are read from the SSD in every topology. Here the cache for them is small, 384&nbsp;MiB per Spark or less.

<a id="settings--tuning"></a>

## Settings and tuning

The launcher sets good values for two Sparks by itself. These are the ones worth knowing. Use the same values on both Sparks; the launcher does that for you. Names with `TP2` apply to one and two Sparks.

| Setting | Default on two Sparks | What it does |
| :--- | :--- | :--- |
| `DS41_TP2_AVG_CAP` | `auto` | Memory for experts. `auto` fills what is free at boot and leaves 9.5&nbsp;GiB for the KV cache, the Engram cache and buffers; both Sparks agree on a number that fits on both. A number sets the average per layer in places of 9&nbsp;MiB; use a lower one if other programs need memory. If the number does not fit, the start stops and the message names one that does |
| `DS41_TP2_CAP_PROFILE` | `routed` | How the places are shared between the layers. `routed` gives each place to the layer where it saved the most reads in recorded decode steps of my own prompts, none of them from a benchmark. `entropy` is the older split. `routed` together with `corouted-next` below, against `entropy` with `corouted`: code 72.1 instead of 71.4 tok/s, prose the same (45.4). 4 different chats together 96.0 instead of 94.0 and 8 together 81.5 instead of 79.2 tok/s while all of them decode; from the first request to the last token 1.1 % faster with 8 chats, and with 4 inside the spread of the starts. 6.7 % fewer missing experts per decode step (one start with both, two without). `tail` moves places from layers 1–19 to layers 20–39. The total stays the same. The number of missing experts also sets the draft length of a single request (`DS41_TP2_DYNAMIC_K`, `DS41_STREAM_PRICES`), so the same text can take a decode step more or less |
| `DS41_TP2_WS_LOAN` | `1` | Lets experts use the prefill workspace while the server decodes: about 389 more places, with no more memory. `0` turns it off. A prompt or turn with more than 640 new tokens takes all of it back first, in about 50&nbsp;ms. The answers are the same. `2` also checks before every pass that nobody wrote into these places (slow, for tests) |
| `DS41_TP2_EVICTION` | `corouted-next` | Which expert leaves RAM when a missing one comes in. `corouted-next` learns while the server runs which experts come in the step after the present ones, and keeps those. `corouted` learns from the step before instead, with 0.6 % more reads in replays of recorded decode steps. `lfu` removes the one used least of late: prose and code decoded about 1% faster with `corouted` than with it, structured text at the same speed. The output is the same |
| `DS41_TP2_LOOKAHEAD_MAX` | `4` | Most experts to read ahead per layer, `1` to `4`, guessed from past requests. Each takes 18&nbsp;MiB of memory. `0` turns it off |
| `DS41_OFFLOAD_ROUTER_PRED` | `0` | `1` lets the GPU guess with the router of the next layer instead, up to `DS41_OFFLOAD_ROUTER_PRED_K` (`3`) experts per layer. This is the default on one Spark. On two it measured 0 to 1.5% slower, so it stays off |
| `DS41_TP2_DYNAMIC_K` | `1` | Draft length follows the number of missing experts. `0` turns it off |
| `DS41_C1_PLD_MAX_K` | `8` | An answer that copies a long passage of the conversation, such as a source file with small changes, takes up to eight tokens per step from it. It applies when 16 or more tokens match and the last copy held completely. `0` stops at five, which is also the limit with one, three and four Sparks. Other text does not gain. The output does not change |
| `DS41_TP2_C1_PLANNER_DEPTH` | `1` | A single request with a temperature above 0 drafts up to eight tokens when its drafts hold. `0` stops at five. At temperature 0 it always stops at five, because longer drafts were slower there. The output does not change |
| `DS41_TP2_DK_MIN_K` | `0` | Shortest draft with one or two active requests. `0` lets the engine skip drafts when they do not pay |
| `DS41_TP2_DEAD_ROWS_TAU` | adaptive | Drops late drafts that are unlikely to be used: below a probability of 0.20, more when many experts are missing. A number from `0` to `0.99` fixes the limit, `0` keeps all drafts. With one active request at temperature 0 the limit applies only if you set a number, because `DS41_STREAM_PRICES` already weighs every draft |
| `DS41_STREAM_PRICES` | `1` | With one active request at temperature 0, the engine decides how many drafts to check from step times measured with one request on this number of Sparks. `0` uses the older estimate, in which a further draft looked too cheap, and with it the limit of `DS41_TP2_DEAD_ROWS_TAU`. The output does not change |
| `DS41_TP2_COLD_SHIELD` | `0` | `1` lets the engine drop drafts in the middle of a pass when the experts they need cost too many reads. The output stays the same. It is off because it did not make decoding faster |
| `DS41_DSPARK_HEAD_G16` | `1` | The draft model uses the 4-bit form of the LM head, which saves memory. It changes what is drafted, never the output. `0` uses the INT8 head. With three or four Sparks the default is `0` |
| `DS41_DSPARK_HEAD_BF16_REFINE` | `1` | The draft model takes its exact scores from the LM head of the main model. `0` keeps a packed INT8 copy for that, which needs 281&nbsp;MiB more per Spark. The output is the same. With three or four Sparks the default is `0` |
| `DS41_TP2_DECODE_STREAM` | `1` | Faster kernels for the experts of a decode step. `0` uses the older ones, with the same output bits |
| `DS41_TP2_PROMO_STREAM` | `1` | Missing experts are copied to their places in RAM while the model already runs on; only the next layer waits for the copy. `0` waits at once. The output is the same. With one Spark the default is `0` |
| `DS41_TP2_COLD_BESIDE` | `1` | Experts from the SSD are computed beside the ones in RAM. `0` computes them afterwards, with the same output bits. With one Spark the default is `0` |
| `DS41_OFFLOAD_DOORBELL_FIRST` | `0` | `1` asks the SSD for the missing experts of a layer before its shared expert runs. That is the default on one Spark. On two it made no difference for prose. The output bits are the same |
| `DS41_TP2_COMBINE_TX` | `1` | The sum of the experts goes straight into the send buffer for the other Spark. `0` copies it there, with the same output bits |
| `DS41_ATTN_L2PF_MB` | `12` | While a decode step of up to 12 rows computes attention, the GPU loads this many MiB of the weights it needs next into its L2 cache. `0` turns it off. One, three and four Sparks load `2`. It goes together with `DS41_ATTN_L2PF_CTAS` (`4`) and `DS41_ATTN_L2PF_LATE_JOIN` (`1`), see [tuning.md](tuning.md). The output bits are the same |
| `DS41_TP2_PREFILL_TMA` | `1` | Faster tensor-core kernels for prefill chunks of 768 tokens or more. `0` uses the scalar kernels, with the same output bits |
| `DS41_TP2_PREFILL_ONE_W2` | `1` | In prefill chunks of 12,288 tokens or more the third matrix of the experts runs once per layer, behind all of them, and the half of the other Spark goes straight into the send buffer. `0` runs it for each group of experts, with the same output bits. [What it needs](tuning.md) |
| `DS41_TP2_PREFILL_PIPE` | `1` | A faster kernel for the first two matrices of the experts in prefill chunks of 10,240 tokens or more. `0` uses the one before, with the same output bits. With one Spark the default is `0` |
| `DS41_PREFILL_STREAM` | `1` | The SSD keeps reading experts while the GPU computes a prompt, and starts on the next layer early. `0` reads them bank by bank, with the same output bits |
| `DS41_PREFILL_EVEN_ROWS` | `10240` | A prompt whose last chunk would be shorter than this is cut into even chunks, for example 24K tokens into 12K + 12K instead of 16K + 8K, because a short chunk makes the GPU wait for the SSD. `0` turns it off, with the same output bits |
| `DS41_CED_TAIL_ROWS` | `7` | In layers 20 to 35 the engine leaves out the expert work of the prompt tokens that no later layer reads. `0` computes them all, with the same output bits. [More about it](tuning.md) |
| `DS41_DECODE_SHARE` | `0` | Percent of the time that running answers get while prompts are being read, up to `90`. `0` runs one decode step after every second or third layer of a prompt. The output bits are the same. [More about it](tuning.md#answers-next-to-long-prompts-one-spark) |
| `DS41_TP2_PREFILL_BANK_SLOTS` | `48` | Places that each of the two prefill banks has for itself; it borrows 32 more from decoding. While no prompt is read, decoding uses them for missing experts: with `48` a step can have 39 rows on the fast path (a little fewer if less memory is free at the start), with `8` only 13. At 2,200&nbsp;MHz, one start per setting, 8 chats together went from 129.9 to 152.9&nbsp;tok/s and 16 chats from 154.7 to 193.4&nbsp;tok/s. The 720&nbsp;MiB come out of the memory for experts, and the first token of a prompt of 2K to 8K tokens comes about 40&nbsp;ms later. With a number in `DS41_TP2_AVG_CAP`, or with less than 48&nbsp;GiB free on one of the Sparks at the start, the default is `8`, so that a start that worked before still works. Set the same value on both |
| `DS41_TP2_PREFILL_SEED` | `1` | After a prompt, up to 16 of its most used missing experts per layer stay in RAM, so that decoding starts with fewer reads. `2` to `64` sets the number, `0` turns it off |
| `DS41_ENC_CQSP64` | `1` | Prefill: each Spark computes the encoder attention of its own half of the prompt rows, which needs less traffic between the two. `0` splits the attention heads instead. The output is the same |
| `DS41_SCRATCH_FIT` | `1` | Work and Engram buffers are only as large as two Sparks need. `DS41_TP2_AVG_CAP=auto` gives the rest to experts. `0` uses the larger buffers. The output bits are the same |
| `DS41_OFFLOAD_EMBED` | `0` | `1` leaves `embed.weight` on the SSD, with 16,384 of its rows in RAM, and frees about 1.08&nbsp;GiB. `DS41_TP2_AVG_CAP=auto` gives that memory to experts |
| `DS41_GB10_DISPLAY_CARVEOUT` | `1` | Uses the display memory. `0` turns it off |
| `DS41_TP2_VISION_OFFLOAD` | `1` | Loads the vision weights only when an image arrives. `0` keeps them in RAM. `DS41_VISION_IDLE_UNLOAD_SEC` (`60`) sets how long they stay |
| `DS41_VISION` | `1` | `0` turns images off and saves a 211&nbsp;MiB workspace |
| `DS41_ENGRAM_CACHE_MIB` | `384` | RAM cache for the Engram tables. `auto` uses at most 384&nbsp;MiB. It ends up smaller if less than `DS41_ENGRAM_SAFETY_FLOOR_MIB` (`3072`) or `DS41_MIN_FREE_MIB` + 512 would stay free; the higher one counts. The log shows the final size |
| `DS41_MIN_FREE_MIB` | `3072` | The launcher does not start, and its watchdog stops the engine, below this much free memory. The engine itself gets a limit 512&nbsp;MiB higher, so the KV cache stops growing before the watchdog acts |

`DS41_PORT`, `DS41_MAX_SLOTS`, `DS41_KV_TOKENS`, `DS41_MAX_MODEL_LEN`, `DS41_VISION` and `DS41_MIN_FREE_MIB` are lines of their own in `cluster.conf`. All others go into the `DS41_ENV=(...)` array, which must stay on one line. Change one setting at a time and compare with your own prompts. [tuning.md](tuning.md) lists the settings that all topologies share.

## Results

Measured on {{measured.date}} on two DGX Sparks with one 200G cable and v0.19.0: default settings, CUDA 13.5.79 build, vision on, GLP off, GPU clock capped at 2,200&nbsp;MHz. After the start, {{tp2.start.free_gib}}&nbsp;GiB of memory were free on each Spark. All tests ran on the same server, one after the other, in this order: `speedbench`, `sparkDash` with long prompts, `sparkDash` with 8 streams, SparkModelBench. While a server runs, it learns which experts are used together, so decoding is slower directly after a start.

### speedbench

[`speedbench`](https://github.com/knapcio/speedbench) quick mode: 30 prompts one after the other, temperature 0, low reasoning effort, up to 160 tokens per answer.

| Category | Decode |
| :--- | ---: |
| **All (geomean)** | **{{tp2.speedbench.geomean}}&nbsp;tok/s** |
| Code | {{tp2.speedbench.code}}&nbsp;tok/s |
| Prose | {{tp2.speedbench.prose}}&nbsp;tok/s |
| Structured | {{tp2.speedbench.structured}}&nbsp;tok/s |
| Agentic | {{tp2.speedbench.agentic}}&nbsp;tok/s |
| Long context | {{tp2.speedbench.longctx}}&nbsp;tok/s |
| Multilingual | {{tp2.speedbench.multilingual}}&nbsp;tok/s |

The median time to first token was {{tp2.speedbench.ttft_s}}&nbsp;s. The same run gave 107.5&nbsp;tok/s on [four Sparks in a ring](switchless-ring.md#benchmarks) (v0.17.0) and 80.7&nbsp;tok/s on [three](tp3.md#benchmarks) (v0.16.0).

### sparkDash

| [`sparkDash`](https://github.com/MiaAI-Lab/sparkDash) prompt | 8K | 32K | 64K | 128K | 256K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Cold prefill, tokens / TTFT, tok/s | {{tp2.sparkdash.prefill_8k}} | {{tp2.sparkdash.prefill_32k}} | {{tp2.sparkdash.prefill_64k}} | {{tp2.sparkdash.prefill_128k}} | {{tp2.sparkdash.prefill_256k}} |

`sparkDash` itself reports a higher rate, because it subtracts the time of a very short prompt ([how](benchmarks.md#how-sparkdash-measures)), here {{tp2.sparkdash.overhead_s}}&nbsp;s. That net rate is {{tp2.sparkdash.net_32k}}&nbsp;tok/s at 32K and {{tp2.sparkdash.net_128k}}&nbsp;tok/s at 128K. Use it to compare with the `sparkDash` tables of three and four Sparks. The prompts are synthetic. Ordinary text needs more different experts from the SSD, so it takes longer.

8 streams together decode {{tp2.sparkdash.c8}}&nbsp;tok/s (prose, temperature 1.0, thinking on, 400 tokens per answer).

### SparkModelBench, quality part

[SparkModelBench](https://github.com/enntity/sparkmodelbench) at low reasoning effort, suite `19827fe1b246`, only the lanes that measure quality. The full SparkModelBench with the SparkIndex follows after the release.

| Lane | Result |
| :--- | :--- |
| Quality | {{tp2.smb.quality}} of 12 tasks{{tp2.smb.quality_note}} |
| 2-hop needles, 16K to 128K | {{tp2.smb.needles}} of 24 in {{tp2.smb.needles_s}}&nbsp;s |
| Prompt NLL, lower is better | {{tp2.smb.nll}} short · {{tp2.smb.nll32}} at 32K · 0 non-finite |

The first requests after a start are slower, because the experts they need are not in RAM yet. Send a few prompts before you measure.

## Limits

- **Speed depends on the SSDs and on the text.** A new topic needs other experts, so speed drops for a while and then recovers. Many requests on different topics compete for the same places in RAM. The slower drive of the two sets the pace.
- **16 request slots** by default, instead of 64 on three or four Sparks.
- **320K tokens per request** (327,680, prompt and answer together) by default, instead of 1M.
- **Memory is tight.** Below 3,072&nbsp;MiB of free memory on either Spark the engine is stopped, so that the machine does not hang. The log of that Spark then has a line with `WATCHDOG_KILL`. Do not start other large programs next to it. When the KV cache already holds several long prompts, an image or another long prompt can be refused with HTTP 503. Send it again when the others are done. To leave more room, set `DS41_TP2_AVG_CAP` to a number: `auto` equals about `{{tp2.start.auto_equals}}` on Sparks without a desktop session, and each step down frees 360&nbsp;MiB on each Spark.
- **Free memory in small pieces.** After days of use, a request that needs more context memory can hold up the others for about 10&nbsp;s, at worst about 17 to 20&nbsp;s (calculated), and an image can need this twice. If the memory still does not come, the request can get HTTP 503: try again in a minute. [Long pauses](running.md#long-pauses) explains the signs and what helps.
- **Not available on two Sparks:** `DS41_VISION_TP` and `--shard-vision` (four Sparks), and `DS41_L20_CKPT` (three or four).

## If the start fails

| Message or symptom | What to do |
| :--- | :--- |
| `rank<r>.experts.bin` is missing or has a wrong header | Copy it again, or pack again with `--world-size 2` and without `--no-split-experts-bin` |
| `the experts file of this rank is compact, but the peer rank needs raw slots` | The two packs come from different runs of the packer. Pack once for both Sparks and copy each its share |
| `uses RFC 5737 documentation IP` | Replace the example addresses in `DS41_PEERS` |
| The two Sparks disagree at the startup check | Use the same build, pack and settings on both. The launcher copies the settings, not the files |
| The memory plan does not fit | Set `DS41_TP2_AVG_CAP` to the value in the message, or close other programs |
| `GB10 display carve-out unavailable` | Not an error. The engine runs with 1,968&nbsp;MiB less. It needs a Spark without a desktop session |
| `WARNING:` with `watermark boost` or `vm.watermark_boost_factor` | The start goes on. When memory is fragmented, Linux can report up to 1.3&nbsp;GiB less free memory on that Spark than there is, and this can last. `auto` then keeps fewer experts in RAM on both, and images and long prompts can be refused earlier. `sudo sysctl -w vm.watermark_boost_factor=0` prevents it. To keep the setting, put `vm.watermark_boost_factor = 0` into a file in `/etc/sysctl.d/`. A boost that is already active and stays ends with a restart of the machine |
| `io_uring` is not allowed in a container | Start the container with `--security-opt seccomp=scripts/seccomp-io-uring.json` |

## Credits

Much of the offload design follows ideas and public measurements of the DGX Spark community: Christopher Owen (`spark-ds41f`), Carsen Klock (RAD), MiaAI-Lab and contributors, Ash Hart (TensorFold), NVIDIA and Robert Hattala. [Credits](../CREDITS.md) says who did what.
