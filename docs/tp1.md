# One Spark (TP=1 with NVMe offload)

**Status: ✅ Qualified.** One DGX Spark runs DeepSeek-V4.1-Flash-1214 with its original weights. The model is larger than the memory of one Spark, so most of the routed experts stay on the SSD and are read when a layer needs them. The rest of the model that computes every token is in RAM.

This page has what is specific to one Spark. The build and the API are the same for all topologies and are described in [Running ds41-fast](running.md).

- Two Sparks? [TP=2](tp2.md)
- Three Sparks? [TP=3](tp3.md)
- Four Sparks? [With a switch](tp4.md) or [in a cable ring](switchless-ring.md)

## What you need

- 1 × NVIDIA DGX Spark. No QSFP cable, no RDMA setup, no second machine
- The software from the [stack table](running.md#verified-nvidia-dgx-spark-stack)
- Enough space on the internal NVMe SSD (see below). Every token can cause reads from this drive, so do not put the pack on a network share or a USB disk
- No other large program on the machine. The engine uses nearly all of the memory
- Better without a desktop session. The engine can then also use 1,968&nbsp;MiB that the firmware keeps for the display ([details](#how-it-works))

### Disk space

| What | Size | Needed for |
| :--- | ---: | :--- |
| Checkpoint from Hugging Face | about 510&nbsp;GB | Packing only |
| `rank0.experts.bin`: all 15,360 routed experts | 278.0&nbsp;GB | Running |
| `engram_L1_rank0.bin` and `engram_L14_rank0.bin` | 209.7&nbsp;GB (2 × 104.9) | Running |
| `rank0.ds41`: everything else | 18.4&nbsp;GB | Running |
| **Whole pack** | **506.9&nbsp;GB** | Running |

While you pack, the checkpoint and the pack are on disk together, about 1.1&nbsp;TB. A Spark with a 1&nbsp;TB drive cannot hold both. In that case, keep the checkpoint on an external disk or pack on another machine, and write only the pack to the Spark. The engine never reads the checkpoint, so you can delete it after packing.

## Pack the model

[Build the engine](running.md#1-build-on-gb10) first. Then run this at the root of the repository, in the same Python environment:

```bash
REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214
MODEL="$HOME/models/${REPO##*/}"
PACK="$HOME/models/ds41-pack-tp1"

hf download "$REPO" --local-dir "$MODEL"
python3 pack/pack_model_1214.py --model-dir "$MODEL" \
  --all-ranks --world-size 1 --out-dir "$PACK"
python3 pack/export_aux_tables_1214.py --model-dir "$MODEL" \
  --world-size 1 --out-dir "$PACK" --split-engram --cert-int8
cp "$MODEL/tokenizer.json" "$PACK/tokenizer.json"
python3 -B pack/export_engram_hash_1214.py --tokenizer "$PACK/tokenizer.json" --out-dir "$PACK"
ls -l "$PACK"
```

- Keep `--all-ranks`, also for one Spark. It writes `pack_manifest.json`, which the launcher needs.
- The packer writes the experts to their own file, `rank0.experts.bin`, for one and two Sparks. Do not turn this off with `--no-split-experts-bin`: the launcher stops without that file.
- A pack for two, three or four Sparks does not work here.
- To pin one revision of the checkpoint, use the [longer version of these steps](running.md#2-pin-the-checkpoint-and-pack-all-ranks) with `WORLD=1`.

The directory must then have these ten files:

```text
rank0.ds41                    rank0.experts.bin
engram_L1_rank0.bin           engram_L14_rank0.bin         engram_manifest.json
ds41_cert_int8_head_rank0.bin cert_int8_manifest.json      engram_hash_meta_1214.bin
pack_manifest.json            tokenizer.json
```

If you copied the pack from another machine, compare the checksums (`sha256sum`) of both copies once. The start checks the header and the table of `rank0.experts.bin`, but not the weights in it, because reading the whole file would take too long. `DS41_VERIFY_EXPERTS_SHA256=1` checks them too, see [tuning](tuning.md).

Optional: this checks the free memory, a kernel memory setting and the headers of the pack files. `--expected-mtu 1500` is there because the script otherwise expects the MTU of a Spark cluster.

```bash
python3 scripts/fleet-doctor.py --world-size 1 --pack-dir "$PACK" --expected-mtu 1500
```

## Configure and start

```bash
cp -n scripts/cluster1.conf.example cluster.conf
scripts/cluster_start.sh --config cluster.conf --dry-run
scripts/cluster_start.sh --config cluster.conf

curl -fsS http://127.0.0.1:8199/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Say hello."}],"max_tokens":64}'
```

[`scripts/cluster1.conf.example`](../scripts/cluster1.conf.example) works without changes if the build and the pack are in the default places, `~/ds41-run` and `~/models/ds41-pack-tp1`. The important lines:

```bash
DS41_HOSTS=(localhost)        # one host selects TP=1
DS41_PORT=8199
DS41_MAX_SLOTS=16
DS41_KV_TOKENS=2097152
DS41_MAX_MODEL_LEN=327680
DS41_VISION=1
```

- **No SSH on the same machine.** `localhost`, `127.0.0.1` and the output of `hostname -s` start the engine directly. With any other name the launcher uses SSH, so you can also start a Spark from another computer.
- **No network settings.** Leave `DS41_PEERS` and `DS41_VERBS` out.

To stop:

```bash
scripts/cluster_stop.sh --config cluster.conf
```

A start takes {{tp1.start.seconds}}&nbsp;s. The log is `~/.cache/ds41-fast-cluster/rank0.log`. A good start has these lines:

```text
[ds41_engine] rank=0 NVMe offload ACTIVE (avg_cap=..., min_layer_cap=..., split_rows=..., dynamic_k=1, ...)
READY engine='ds41-fast-sm121a-v0.6-tp1'
```

The server listens on `127.0.0.1:8199` only and has no authentication. To use it from another computer, forward the port: `ssh -N -L 8199:127.0.0.1:8199 your-spark`.

## How it works

- **Experts on the SSD.** The model has 40 layers with 384 routed experts each. One expert takes 17.262&nbsp;MiB, all of them 259&nbsp;GiB on the SSD. RAM holds {{tp1.start.experts_avg}} experts per layer on average, between {{tp1.start.experts_min}} and {{tp1.start.experts_max}}: layers that spread their work over more experts get more places. While the server runs, the engine learns which experts are used together, keeps those that go with the present text and replaces the others.
- **Compact experts.** Packed scales make an expert 17.262&nbsp;MiB instead of 18, on the SSD and in RAM. A missing one arrives sooner, and more of them fit into the same memory. The result has the same bits. The [TP=2 page](tp2.md#how-it-works) explains the format.
- **Reading a missing expert.** The engine reads it with `io_uring` straight from the drive into memory that the GPU can use, without the page cache. The first two weight matrices come first, so that the GPU starts with them while the third is still being read. During that wait the first two are also copied to their place in RAM. The experts file is only read, never written.
- **Read-ahead.** While a layer waits for its own experts, the GPU asks the router of the next layer which experts it will probably pick. The first two weight matrices of all guesses are read first, then the third, as soon as the drive is free. A wrong guess costs a read and nothing else.
- **Long prompts.** Prefill runs in chunks of 16,384 tokens. For each chunk, a layer reads only the missing experts that the chunk uses, each of them once, in waves, and computes one wave while the next one is read. A long prompt therefore costs far fewer reads per token than decoding. Up to four chunks of one prompt go through the first 20 layers together and share these reads, so a 64K prompt reads the missing experts of those layers once instead of four times. The GPU cannot cache the memory that the drive fills, so the experts that many of these tokens use are copied to GPU memory first.
- **Prompts next to a running answer.** The engine does one piece of prefill at a time and decodes in between. While an answer is being written, a piece ends after about 5&nbsp;s, between two layers (up to 512 tokens and the encoding of a picture run whole), and then only decoding runs until the answers had a third of the time (`DS41_DECODE_SHARE=33`). Prompts keep the other two thirds, so neither side starves. The chunks of a prompt keep their size, so the output has the same bits. When nothing is being written, prompts run at full speed as before.
- **Drafts.** Speculative decoding verifies several drafted tokens at once. More tokens need more experts, so the engine makes drafts shorter when many experts are missing, and longer when most are in RAM.
- **More memory for experts.** `embed.weight` stays on the SSD, with 16,384 of its rows in RAM, which frees about 1.08&nbsp;GiB. The draft model uses the LM head (the last matrix, which scores the next token) of the main model and keeps no copy of its own, which saves 562&nbsp;MiB. Half of the draft model's own 384 experts stay on the SSD as well, which frees 3.4&nbsp;GB (`DS41_TP1_DSPARK_EXPERT_CACHE=50`); when a draft needs one of them, the GPU waits until it has been read. The vision weights are loaded when an image arrives and dropped after 60&nbsp;s without one. On a Spark without a desktop session, the engine also uses 1,968&nbsp;MiB of display memory that Linux does not count as RAM. If that memory is not available, the log says why, and the engine starts without it.
- **Same output.** Which experts are in RAM decides how fast a token comes, never which token. The weights are the original ones, and a request gives the same output alone or next to others. The output is not expected to match that of two, three or four Sparks bit for bit, because each of them adds up a different number of partial sums.

The [Engram tables](architecture.md) are read from the SSD in every topology. Here the cache for them is small, 384&nbsp;MiB or less.

## Settings and tuning

The launcher sets good values for one Spark by itself. These are the ones worth knowing. Names with `TP2` are older than TP=1; they apply to one and two Sparks.

| Setting | Default on one Spark | What it does |
| :--- | :--- | :--- |
| `DS41_TP2_AVG_CAP` | `auto` | Memory for experts. `auto` fills what is free at boot and leaves 8.5&nbsp;GiB for the KV cache, the Engram cache and buffers. A number sets the average per layer in places of 18&nbsp;MiB; use a lower one if other programs need memory. If the number does not fit, the start stops and the message names one that does |
| `DS41_TP2_CAP_PROFILE` | `routed` | How the places are shared between the layers. `routed` gives each place to the layer where it saved the most reads in recorded decode steps of my own prompts, none of them from a benchmark. `entropy` is the older split. `routed` together with `corouted-next` below, against `entropy` with `corouted`: ten prose prompts 18.39 instead of 18.25 tok/s (two starts with both, four without); code 20.6 instead of 20.2, structured text 42.6 instead of 42.0, 4 different chats together 15.2 instead of 14.5 and 8 together 12.2 instead of 11.6 tok/s in total, prompts included, with 4.4 % fewer missing experts per decode step (one start with both, two without). `tail` moves places from layers 1–19 to layers 20–39. The total stays the same. The number of missing experts also sets the draft length of a single request (`DS41_TP2_DYNAMIC_K`, `DS41_STREAM_PRICES`), so the same text can take a decode step more or less. |
| `DS41_TP2_WS_LOAN` | `1` | Lets experts use the prefill workspace while the server decodes: about 215 more places, with no more memory. `0` turns it off. A prompt or turn with more than 640 new tokens takes all of it back first, in about 50&nbsp;ms. The answers are the same. `2` also checks before every pass that nobody wrote into these places (slow, for tests) |
| `DS41_TP2_EVICTION` | `corouted-next` | Which expert leaves RAM when a missing one comes in. `corouted-next` learns while the server runs which experts come in the step after the present ones, and keeps those. `corouted` learns from the step before instead, with 0.8 to 1.5 % more reads in replays of recorded decode steps. `lfu` removes the one used least of late. The output is the same |
| `DS41_OFFLOAD_ROUTER_PRED` | `1` | Read-ahead with the router of the next layer. `0` turns it off |
| `DS41_OFFLOAD_ROUTER_PRED_K` | `5` | Most experts to read ahead per layer, `1` to `6`. Each takes 36&nbsp;MiB of memory |
| `DS41_TP2_DYNAMIC_K` | `1` | Draft length follows the number of missing experts. `0` turns it off |
| `DS41_C1_PLD_MAX_K` | `0` | `8` lets an answer that copies a long passage of the conversation take up to seven tokens per step from it instead of five. That is the default on two Sparks. On one Spark a copied source file came out 4% faster and a list as JSON records 2% slower, so it is off. The output does not change |
| `DS41_TP2_C1_PLANNER_DEPTH` | `0` | `1` lets a single request with a temperature above 0 draft up to seven tokens when its drafts hold. That is the default on two Sparks, but on one it made no difference: longer drafts need more reads. The output does not change |
| `DS41_TP2_DK_MIN_K` | `0` | Shortest draft with one or two active requests. `0` lets the engine skip drafts when they do not pay |
| `DS41_TP2_DEAD_ROWS_TAU` | adaptive | Drops late drafts that are unlikely to be used: below a probability of 0.20, more when many experts are missing. A number from `0` to `0.99` fixes the limit, `0` keeps all drafts. With one active request at temperature 0 the limit applies only if you set a number, because `DS41_STREAM_PRICES` already weighs every draft |
| `DS41_STREAM_PRICES` | `1` | With one active request at temperature 0, the engine decides how many drafts to check from step times measured with one request on this number of Sparks. `0` uses the older estimate, in which a further draft looked too cheap, and with it the limit of `DS41_TP2_DEAD_ROWS_TAU`. The output does not change |
| `DS41_OFFLOAD_DOORBELL_FIRST` | `1` | A layer asks the SSD for its missing experts before its shared expert runs. `0` asks later, with the same output bits |
| `DS41_TP2_PROMO_STREAM` | `1` | Missing experts are copied to their places in RAM while the model already runs on; only the next layer waits for the copy. `0` waits at once. The output is the same |
| `DS41_TP2_COLD_BESIDE` | `1` | Experts from the SSD are computed beside the ones in RAM. `0` computes them afterwards, with the same output bits |
| `DS41_TP2_EARLY_PROMOTE` | `1` | Copies the first two weight matrices of a missing expert to its place in RAM while the GPU still waits for the third. `0` copies all three afterwards. The output is the same |
| `DS41_TP2_COLD_SHIELD` | `0` | `1` lets the engine drop the last drafts in the middle of a pass when the experts they need cost too many reads. The output stays the same. It is off because it did not make decoding faster. `DS41_TP2_COLD_SHIELD_TAU` (`0.32`) sets how early it cuts: a higher value cuts more, `0` never cuts |
| `DS41_DSPARK_HEAD_G16` | `1` | The draft model uses the 4-bit form of the LM head, which saves memory. It changes what is drafted, never the output. `0` uses the INT8 head. With three or four Sparks the default is `0` |
| `DS41_DSPARK_HEAD_BF16_REFINE` | `1` | The draft model takes its exact scores from the LM head of the main model. `0` keeps a packed INT8 copy for that, which needs 562&nbsp;MiB more. The output is the same. With three or four Sparks the default is `0` |
| `DS41_TP1_DSPARK_FAST_MOE` | `1` | The draft model runs its experts with the faster kernels of two to four Sparks. `0` uses the older ones. The output is the same |
| `DS41_TP1_DSPARK_EXPERT_CACHE` | `50` | Percent of the draft model's 384 experts that stay in RAM, `34` to `99`. The others are read from the SSD when a draft needs them, and the freed RAM holds more experts of the main model. `0` keeps all of them in RAM. The output is the same |
| `DS41_DSPARK_MK_L2_KEEP_MIB` | `20` | How many MiB of the draft model's Markov table stay in the L2 cache between draft tokens. `0` turns it off. The output is the same |
| `DS41_PREFILL_CHUNK` | `16384` | Tokens per prefill chunk. Smaller chunks read the missing experts more often, which makes long prompts slower. If memory is short at the start, the engine uses `8192` and logs a warning |
| `DS41_TP1_LAYER_MAJOR` | `1` | Lets the chunks of a long prompt share their reads in the first 20 layers. `0` runs chunk by chunk, with the same output bits. `DS41_TP1_LAYER_MAJOR_MAX_SUBCHUNKS` (`4`) sets how many chunks go together, `2` to `8`. [More about both](tuning.md#shipped-defaults) |
| `DS41_PREFILL_COPY_COLD` | `1` | When chunks go through the model together, copies up to 16 experts at a time from the SSD buffer to GPU memory before the matrix kernels read them. At 2,200&nbsp;MHz, the first token of 65,274 tokens of ordinary text came after 21.0 and 20.4&nbsp;s instead of 26.4 and 23.7&nbsp;s. `0` turns it off, `2` to `24` sets the number. It needs no more memory and makes no copies while an answer is running. The output bits are the same |
| `DS41_TP1_ENGRAM_IDLE` | `4` | Four readers fetch the Engram rows of layer 14 of a prompt while the SSD has no expert to read. `0` uses one reader that does not wait for such a gap. The three more need 48&nbsp;MiB. The output bits are the same |
| `DS41_SCRATCH_FIT` | `1` | The work buffers of prefill are only as large as one Spark needs, 1,008&nbsp;MiB smaller with 16K chunks. `DS41_TP2_AVG_CAP=auto` gives that memory to experts, about 70 more. `0` uses the larger buffers. The output bits are the same |
| `DS41_ENC_CQSP64` | `1` | Prompts: attention kernels that compute all 64 heads of a token in one GPU block and read its keys once. `0` uses blocks of 16 heads. The output bits are the same |
| `DS41_PREFILL_DENSE_PERSIST` | `60` | Prompts: matrix kernels of the attention whose blocks stay on the GPU cores for many tiles. `0` uses one block per tile, [other values](tuning.md) select the matrices. The output bits are the same |
| `DS41_PREFILL_MHC_W1` | `15` | Prompts: fewer passes over the four streams that connect the layers. `0` turns it off, [other values](tuning.md) turn parts of it on. The output bits are the same |
| `DS41_TP2_DECODE_STREAM` | `1` | Faster kernels for the experts of a decode step. `0` uses the older ones, with the same output bits |
| `DS41_TP2_PREFILL_TMA` | `1` | Faster tensor-core kernels for prefill chunks of 4,096 tokens or more. `0` uses the scalar kernels, with the same output bits |
| `DS41_PREFILL_SHARED` | `4` | When several prompts of more than 1,024 tokens wait, up to four of them go through the model together and share their reads. Four different 16K prompts sent at once had their first token after 13, 35, 35 and 35 s; one after the other it was after 12, 25, 38 and 51 s. The first of them starts alone, because the engine was idle. All prompts of a group get their first token together, so a short one waits for the long ones: 22 s instead of 10 s for 2,844 tokens when it started together with three longer prompts. `0` runs one prompt after the other, with the same output bits |
| `DS41_DECODE_SHARE` | `33` | Percent of the time that running answers get while prompts are being read, `0` to `90`. More makes answers faster and prompts slower. With `33` the first token came after 22 instead of 10&nbsp;s on average in a mixed load. `0` runs one decode step after each piece of prefill, so an answer hardly moves while long prompts keep coming. The output bits are the same. [What to expect](tuning.md#answers-next-to-long-prompts-one-spark) |
| `DS41_PREFILL_STREAM` | `1` | The SSD keeps reading experts while the GPU computes a prompt, and starts on the next layer early. `0` reads them bank by bank, with the same output bits |
| `DS41_TP2_PREFILL_SEED` | `1` | After a prompt, up to 16 of its most used missing experts per layer stay in RAM, so that decoding starts with fewer reads. `2` to `64` sets the number, `0` turns it off |
| `DS41_TP2_PREFILL_SEED_ROWS` | `1` | The shortest prompt or turn, in new tokens, that leaves these experts in RAM, up to `128`. `1` includes every prompt. The output is the same |
| `DS41_TP2_IDLE_LOAD` | `1` | The server uses a pause: after a second without any request it reads up to 16 experts per layer that recent short prompts had in common, so that the next new conversation waits less for the SSD. They replace only experts that would leave RAM next. It reads in small pieces, about 12&nbsp;ms each by estimate, and a new request waits until the running piece has ended. `2` to `64` sets the number, `0` turns it off. The output is the same |
| `DS41_OFFLOAD_EMBED` | `1` | Leaves `embed.weight` on the SSD. `0` keeps it in RAM |
| `DS41_GB10_DISPLAY_CARVEOUT` | `1` | Uses the display memory. `0` turns it off |
| `DS41_TP2_VISION_OFFLOAD` | `1` | Loads the vision weights only when an image arrives. `0` keeps them in RAM. `DS41_VISION_IDLE_UNLOAD_SEC` (`60`) sets how long they stay |
| `DS41_VISION` | `1` | `0` turns images off and saves a 211&nbsp;MiB workspace |
| `DS41_ENGRAM_CACHE_MIB` | `384` | RAM cache for the Engram tables. `auto` uses at most 384&nbsp;MiB. It ends up smaller if less than `DS41_ENGRAM_SAFETY_FLOOR_MIB` (`3072`) or `DS41_MIN_FREE_MIB` + 512 would stay free; the higher one counts. The log shows the final size |
| `DS41_MIN_FREE_MIB` | `3072` | The launcher does not start, and its watchdog stops the engine, below this much free memory. The engine itself gets a limit 512&nbsp;MiB higher, so the KV cache stops growing before the watchdog acts |

`DS41_PORT`, `DS41_MAX_SLOTS`, `DS41_KV_TOKENS`, `DS41_MAX_MODEL_LEN`, `DS41_VISION` and `DS41_MIN_FREE_MIB` are lines of their own in `cluster.conf`. All others go into the `DS41_ENV=(...)` array, which must stay on one line. Change one setting at a time and compare with your own prompts. [tuning.md](tuning.md) lists the settings that all topologies share.

## Results

Measured on {{measured.date}} on one DGX Spark with v0.19.0: default settings, CUDA 13.5.79 build, vision on, GLP off, GPU clock capped at 2,200&nbsp;MHz. After the start, {{tp1.start.free_gib}}&nbsp;GiB of memory were free. All tests ran on the same server, one after the other, in this order: `speedbench`, `sparkDash` with long prompts, `sparkDash` with 8 streams, SparkModelBench. While a server runs, it learns which experts are used together, so decoding is slower directly after a start.

### speedbench

[`speedbench`](https://github.com/knapcio/speedbench) quick mode: 30 prompts one after the other, temperature 0, low reasoning effort, up to 160 tokens per answer.

| Category | Decode |
| :--- | ---: |
| **All (geomean)** | **{{tp1.speedbench.geomean}}&nbsp;tok/s** |
| Code | {{tp1.speedbench.code}}&nbsp;tok/s |
| Prose | {{tp1.speedbench.prose}}&nbsp;tok/s |
| Structured | {{tp1.speedbench.structured}}&nbsp;tok/s |
| Agentic | {{tp1.speedbench.agentic}}&nbsp;tok/s |
| Long context | {{tp1.speedbench.longctx}}&nbsp;tok/s |
| Multilingual | {{tp1.speedbench.multilingual}}&nbsp;tok/s |

The median time to first token was {{tp1.speedbench.ttft_s}}&nbsp;s. The same run gave 107.5&nbsp;tok/s on [four Sparks in a ring](switchless-ring.md#benchmarks) (v0.17.0) and 80.7&nbsp;tok/s on [three](tp3.md#benchmarks) (v0.16.0).

### sparkDash

| [`sparkDash`](https://github.com/MiaAI-Lab/sparkDash) prompt | 8K | 32K | 64K | 128K | 256K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Cold prefill, tokens / TTFT, tok/s | {{tp1.sparkdash.prefill_8k}} | {{tp1.sparkdash.prefill_32k}} | {{tp1.sparkdash.prefill_64k}} | {{tp1.sparkdash.prefill_128k}} | {{tp1.sparkdash.prefill_256k}} |

`sparkDash` itself reports a higher rate, because it subtracts the time of a very short prompt ([how](benchmarks.md#how-sparkdash-measures)), here {{tp1.sparkdash.overhead_s}}&nbsp;s. That net rate is {{tp1.sparkdash.net_32k}}&nbsp;tok/s at 32K and {{tp1.sparkdash.net_128k}}&nbsp;tok/s at 128K. Use it to compare with the `sparkDash` tables of three and four Sparks. The prompts are synthetic. Ordinary text needs more different experts from the SSD, so it takes longer.

8 streams together decode {{tp1.sparkdash.c8}}&nbsp;tok/s (prose, temperature 1.0, thinking on, 400 tokens per answer).

### SparkModelBench, quality part

[SparkModelBench](https://github.com/enntity/sparkmodelbench) at low reasoning effort, suite `19827fe1b246`, only the lanes that measure quality. The full SparkModelBench with the SparkIndex follows after the release.

| Lane | Result |
| :--- | :--- |
| Quality | {{tp1.smb.quality}} of 12 tasks{{tp1.smb.quality_note}} |
| 2-hop needles, 16K to 128K | {{tp1.smb.needles}} of 24 in {{tp1.smb.needles_s}}&nbsp;s |
| Prompt NLL, lower is better | {{tp1.smb.nll}} short · {{tp1.smb.nll32}} at 32K · 0 non-finite |

The first requests after a start are slower, because the experts they need are not in RAM yet. Send a few prompts before you measure.

## Limits

- **Speed depends on the SSD and on the text.** A new topic needs other experts, so speed drops for a while and then recovers. Many requests on different topics compete for the same places in RAM.
- **Long follow-up messages start slowly.** A text message of up to 1,024 new tokens continues directly from the end of the cached prompt: in 22 conversations of 1K to 48K tokens its first token came after 2.0 to 4.8&nbsp;s at 2,200&nbsp;MHz, against 4.8 to 18.8&nbsp;s without the cache. For a longer message, or one in a conversation with images, the engine may compute the last 5,000 tokens or so again.
- **Long prompts slow down running answers, and the other way round.** While prompts are being read, all running answers together get a third of the time, in turns: at most about 5&nbsp;s of prefill, then up to 2.5&nbsp;s of decoding. An image, a short prompt or the first chunk behind a cached prefix is not divided and can make a pause longer. Prompts pay for this. In a load test with six clients that sent prompts of up to 48K tokens, images and chats (2,200&nbsp;MHz, one run per setting), the slowest long prompt took 102&nbsp;s, and 37&nbsp;s without the share. The slowest chat answer took 115 instead of 166&nbsp;s. Next to an answer the prefill of a long prompt itself also runs about 40&nbsp;% slower (131K tokens of repeated text: 43.6 instead of 31.0&nbsp;s), and the time for the answers comes on top: [more numbers](tuning.md#answers-next-to-long-prompts-one-spark).
- **Several prompts of 11K to 16K tokens at once** are slow if each continues from a cached beginning, for example the same long system prompt. Such prompts cannot share their reads from the SSD, so they run one after the other.
- **16 request slots** by default, instead of 64 on three or four Sparks.
- **320K tokens per request** (327,680, prompt and answer together) by default, instead of 1M.
- **Memory is tight.** Below 3,072&nbsp;MiB of free memory the engine is stopped, so that the machine does not hang. The log then has a line with `WATCHDOG_KILL`. Do not start other large programs next to it. When the KV cache already holds several long prompts, an image or another long prompt can be refused with HTTP 503. Send it again when the others are done. To leave more room, for example for many long prompts and images at the same time, set `DS41_TP2_AVG_CAP` to a number: `auto` equals about `{{tp1.start.auto_equals}}` on a Spark without a desktop session, and each step down frees 720&nbsp;MiB.
- **Free memory in small pieces.** After days of use, a request that needs more context memory can hold up the others for about 10&nbsp;s, at worst about 17 to 20&nbsp;s (calculated), and an image can need this twice. If the memory still does not come, the request can get HTTP 503: try again in a minute. [Long pauses](running.md#long-pauses) explains the signs and what helps.
- **Not available on one Spark:** `DS41_VISION_TP` and `--shard-vision` (four Sparks), `DS41_L20_CKPT` (three or four), and `DS41_C1_GPU_PIPELINE` together with `DS41_OFFLOAD_EMBED=1`.

## If the start fails

| Message or symptom | What to do |
| :--- | :--- |
| `rank0.experts.bin` is missing or has a wrong header | Pack again with `--world-size 1` and without `--no-split-experts-bin` |
| The memory plan does not fit | Set `DS41_TP2_AVG_CAP` to the value in the message, or close other programs |
| `GB10 display carve-out unavailable` | Not an error. The engine runs with 1,968&nbsp;MiB less. It needs a Spark without a desktop session |
| `WARNING:` with `watermark boost` or `vm.watermark_boost_factor` | The start goes on. When memory is fragmented, Linux can report up to 1.3&nbsp;GiB less free memory than there is, and this can last. `auto` then keeps fewer experts in RAM (76 fewer in one measured case), and images and long prompts can be refused earlier. `sudo sysctl -w vm.watermark_boost_factor=0` prevents it. To keep the setting, put `vm.watermark_boost_factor = 0` into a file in `/etc/sysctl.d/`. A boost that is already active and stays ends with a restart of the machine |
| `io_uring` is not allowed in a container | Start the container with `--security-opt seccomp=scripts/seccomp-io-uring.json` |

## Credits

Much of the offload design follows ideas and public measurements of the DGX Spark community: Christopher Owen (`spark-ds41f`), Carsen Klock (RAD), MiaAI-Lab and contributors, Ash Hart (TensorFold), NVIDIA and Robert Hattala. [Credits](../CREDITS.md) says who did what.
