# One Spark (TP=1 with NVMe offload)

**Status: ✅ Qualified.** One DGX Spark runs DeepSeek-V4.1-Flash-1214 with its original weights. The model is larger than the memory, so the engine keeps the most used experts in RAM and reads the others from the SSD.

Other topologies: [two Sparks](tp2.md) · [three](tp3.md) · [four with a switch](tp4.md) · [four in a ring](switchless-ring.md)

## What you get

- **The original model.** What is in RAM decides how fast a token comes, never which token.
- **Speed:** one answer at 19.4&nbsp;tok/s on average, eight together at 30.4&nbsp;tok/s ([results](#results))
- **The same APIs** as with more Sparks: OpenAI and Anthropic, with images, tools and prefix caching
- **1M tokens** per request, prompt and answer together, 4M tokens for all requests ([how much fits](one-and-two-sparks-details.md#memory-for-long-conversations)), and **16 request slots**

## What you need

- 1 × NVIDIA DGX Spark with the software from the [stack table](running.md#verified-nvidia-dgx-spark-stack). No cable, no second machine
- 507&nbsp;GB on the internal NVMe SSD for the pack, and about 510&nbsp;GB more while you pack. No network share, no USB disk
- No other large program, because the engine uses nearly all of the memory
- Better without a desktop session: the engine can then use 1,968&nbsp;MiB more

A 1&nbsp;TB drive cannot hold the checkpoint and the pack together (about 1.1&nbsp;TB). In that case, keep the checkpoint on an external disk or pack on another machine. The engine never reads the checkpoint, so you can delete it after packing.

## Pack the model

[Clone the repository and build the engine](running.md#from-hugging-face-to-the-first-request) first. The speeds [below](#results) need the [CUDA 13.5.79 build](running.md#optional-side-by-side-cuda-13579-build-ptx-9192). Then run this at the root of the repository, in the same Python environment:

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
- Do not use `--no-split-experts-bin`. The launcher needs the experts in their own file.
- A pack for two, three or four Sparks does not work here.
- To pin one revision of the checkpoint, use the [longer version of these steps](running.md#2-pin-the-checkpoint-and-pack-all-ranks) with `WORLD=1`.

The pack then has [ten files](one-and-two-sparks-details.md#files-of-a-pack). If you copied the pack from another machine, compare the checksums (`sha256sum`) of both copies once. The start does not check the weights in `rank0.experts.bin`, because that would take too long (`DS41_VERIFY_EXPERTS_SHA256=1` does it).

Optional check of the memory, a kernel setting and the pack:

```bash
python3 scripts/fleet-doctor.py --world-size 1 --pack-dir "$PACK" --expected-mtu 1500
```

<a id="configure-and-start"></a>

## Start

```bash
cp -n scripts/cluster1.conf.example cluster.conf
scripts/cluster_start.sh --config cluster.conf --dry-run
scripts/cluster_start.sh --config cluster.conf

curl -fsS http://127.0.0.1:8199/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Say hello."}],"max_tokens":64}'
```

The example file works without changes if the build is in `~/ds41-run` and the pack in `~/models/ds41-pack-tp1`. To start a Spark from another computer, put its SSH name into `DS41_HOSTS`.

A start takes 98&nbsp;s. The first start takes longer, because it also compares the Engram tables with their checksums. The log is `~/.cache/ds41-fast-cluster/rank0.log`, and a good start ends with `READY engine='ds41-fast-sm121a-v0.6-tp1'`. To stop, run `scripts/cluster_stop.sh --config cluster.conf`.

The server listens on `127.0.0.1:8199` only and has no authentication. To use it from another computer, forward the port: `ssh -N -L 8199:127.0.0.1:8199 your-spark`.

### If the start fails

| Message or symptom | What to do |
| :--- | :--- |
| `rank0.experts.bin` is missing or has a wrong header | Pack again with `--world-size 1` and without `--no-split-experts-bin` |
| The memory plan does not fit | Set `DS41_TP2_AVG_CAP` to the value in the message, or close other programs |
| `GB10 display carve-out unavailable` | Not an error. A desktop session uses that memory, so the engine runs with 1,968&nbsp;MiB less |
| `WARNING:` with `watermark boost` or `vm.watermark_boost_factor` | The start goes on, but with fewer experts in RAM. `sudo sysctl -w vm.watermark_boost_factor=0` prevents it ([why](one-and-two-sparks-details.md#a-warning-about-the-watermark-boost)) |
| `io_uring` is not allowed in a container | Start the container with `--security-opt seccomp=scripts/seccomp-io-uring.json` |

## Results

Measured on 2026-12-25 with v0.19.0: default settings, CUDA 13.5.79 build, vision on, GLP off, GPU clock capped at 2,200&nbsp;MHz. After the start, 6.3&nbsp;GiB of memory were free, and RAM held 132 of the 384 experts per layer on average (106 to 214). `speedbench`, `sparkDash` with long prompts and `sparkDash` with 8 streams ran on the same server, in this order. SparkModelBench ran on another start of the server. The speeds were measured with limits of 320K tokens per request and 2M for all; the larger ones of now keep as many experts in RAM and change no output.

| [`speedbench`](https://github.com/knapcio/speedbench) quick, one stream | Decode |
| :--- | ---: |
| **All (geomean)** | **19.4&nbsp;tok/s** |
| Code | 19.8&nbsp;tok/s |
| Prose | 19.2&nbsp;tok/s |
| Structured | 21.4&nbsp;tok/s |
| Agentic | 19.5&nbsp;tok/s |
| Long context | 18.5&nbsp;tok/s |
| Multilingual | 18.5&nbsp;tok/s |

30 prompts at temperature 0, up to 160 tokens per answer, first token after 2.33&nbsp;s (median). The same tool gave 107.5&nbsp;tok/s on [four Sparks in a ring](switchless-ring.md#benchmarks) (v0.17.0) and 80.7&nbsp;tok/s on [three](tp3.md#benchmarks) (v0.16.0).

| [`sparkDash`](https://github.com/MiaAI-Lab/sparkDash) prompt | 8K | 32K | 64K | 128K | 256K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Cold prefill, tokens / TTFT, tok/s | 3,358 | 4,732 | 5,088 | 5,279 | 5,122 |

These prompts are synthetic; ordinary text needs more experts from the SSD, so it takes longer: 2,365, 3,570 and 4,010&nbsp;tok/s at 32K, 64K and 128K (tokens / time to first token, my own script, two runs each). `sparkDash` itself reports a higher rate, because it subtracts the 1.27&nbsp;s of a very short prompt ([how](benchmarks.md#how-sparkdash-measures)): 5,794&nbsp;tok/s at 32K and 5,564&nbsp;tok/s at 128K. That rate compares with the `sparkDash` tables of three and four Sparks. 8 streams together decode 30.4&nbsp;tok/s (prose, temperature 1.0, 400 tokens per answer).

| [SparkModelBench](https://github.com/enntity/sparkmodelbench) | Result |
| :--- | :--- |
| **SparkIndex 2.3** | **62.3** |
| Decode, code / prose / structured | **27.1** / **21.4** / **49.1**&nbsp;tok/s |
| 1 / 2 / 4 / 8 requests at once, code | 16.7 / 25.3 / 33.1 / 49.0&nbsp;tok/s |
| Four long requests, one per second | done after 82.9&nbsp;s, longest pause 2.68&nbsp;s |
| Cold prefill, 8K / 32K / 64K / 128K / 256K | 1,909 / 4,535 / 5,047 / 5,198 / 5,119&nbsp;tok/s |
| Quality | 11 of 12 tasks; the other one ran into the time limit of 300&nbsp;s |
| 2-hop needles, 16K to 128K | 24 of 24 in 280&nbsp;s |
| Prompt NLL, lower is better | 1.29573 short · 0.55490 at 32K · 0 non-finite |

Low reasoning effort, suite `19827fe1b246`. The SparkIndex was calculated with the script of the board on 2026-12-25. Its scale moves with new entries.

## Limits

- **Speed depends on the text.** A new topic needs other experts, so answers get slower for a while. Many requests on different topics compete for the same places in RAM.
- **Prompts and answers share the time.** While prompts are being read, running answers together get a third of it, so both take longer ([numbers](tuning.md#answers-next-to-long-prompts-one-spark)).
- **Long follow-up messages start slowly.** Behind a message of more than 1,024 new tokens, or in a conversation with images, about 5,000 tokens may be computed again.
- **Several prompts of 11K to 16K tokens at once** are slow if each continues from a cached beginning, because they run one after the other.
- **Memory is tight.** Below 3,072&nbsp;MiB of free memory the engine is stopped, so that the machine does not hang (`WATCHDOG_KILL` in the log). A long prompt or an image that does not fit gets HTTP 503; send it again when others are done.
- **Not available:** `DS41_VISION_TP` and `--shard-vision` (four Sparks), `DS41_L20_CKPT` (three or four), and `DS41_C1_GPU_PIPELINE` together with `DS41_OFFLOAD_EMBED=1`.

More: [known limits of v0.19.0](one-and-two-sparks-details.md#known-limits).

## If something is slow

| What you see | What to do |
| :--- | :--- |
| The first answers after a start are slow | Normal. The server still learns which experts your texts need. Send a few prompts before you measure |
| First tokens come late while others are being answered | `DS41_DECODE_SHARE=0` gives prompts more of the time. Running answers then hardly move while prompts are read |
| New conversations with the same system prompt and tools start slowly | `DS41_PREFIX_SPLIT=1` keeps that part. It helps one conversation after the other, but several that start together can get slower ([numbers](tuning.md#shared-beginnings-of-new-conversations-one-spark)) |
| Long prompts or images get HTTP 503 | Set `DS41_TP2_AVG_CAP` to a number. `auto` equals about `127` without a desktop session, and each step down frees 720&nbsp;MiB |
| Everything pauses for seconds after days of use | Free memory is in small pieces: [Long pauses](running.md#long-pauses) |

<a id="settings-and-tuning"></a>

## Settings

The defaults are good values for one Spark. `DS41_PORT`, `DS41_MAX_SLOTS`, `DS41_KV_TOKENS`, `DS41_MAX_MODEL_LEN`, `DS41_VISION` and `DS41_MIN_FREE_MIB` are lines of their own in `cluster.conf`. All others go into the `DS41_ENV=(...)` array, which must stay on one line. Names with `TP2` are older than TP=1 and apply to one and two Sparks.

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `DS41_TP2_AVG_CAP` | `auto` | Memory for experts: `auto` fills what is free, a number is the average per layer in places of 18&nbsp;MiB |
| `DS41_DECODE_SHARE` | `33` | Percent of the time for running answers while prompts are being read, `0` to `90` |
| `DS41_PREFIX_SPLIT` | `0` | `1` computes the shared beginning of new conversations only once |
| `DS41_TP2_IDLE_LOAD` | `1` | In a pause the server reads up to 16 experts per layer that the next prompt will probably need; `2` to `64` sets the number |
| `DS41_VISION` | `1` | `0` turns images off and saves 211&nbsp;MiB |
| `DS41_TP2_VISION_OFFLOAD` | `1` | Loads the vision weights when an image arrives and drops them after `DS41_VISION_IDLE_UNLOAD_SEC` (`60`) seconds without one |
| `DS41_MIN_FREE_MIB` | `3072` | The engine is stopped below this much free memory |
| `DS41_ENGRAM_CACHE_MIB` | `384` | RAM cache for the Engram tables; `auto` uses 384&nbsp;MiB at most |
| `DS41_PREFILL_CHUNK` | `16384` | Tokens per prompt chunk; `8192` needs less memory and is slower with long prompts |

The next ones make the engine faster. None of them changes the output, and `0` turns each off unless the table says otherwise. Change one at a time and compare with your own prompts.

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `DS41_TP2_CAP_PROFILE` | `routed` | Gives each place in RAM to the layer where it saves the most reads; `entropy` is the older split |
| `DS41_TP2_EVICTION` | `corouted-next` | Keeps the experts that usually come next; `corouted` and `lfu` are the older rules |
| `DS41_TP2_WS_LOAN` | `1` | Experts use the prompt buffers while no prompt is read, about 215 more places |
| `DS41_OFFLOAD_ROUTER_PRED` | `1` | Reads experts ahead, as the router of the next layer picks them (`DS41_OFFLOAD_ROUTER_PRED_K=5` per layer) |
| `DS41_TP2_PROMO_STREAM` | `1` | Missing experts are copied to RAM while the model already runs on |
| `DS41_TP2_COLD_BESIDE` | `1` | Experts from the SSD are computed beside the ones in RAM |
| `DS41_TP2_DECODE_STREAM` | `1` | Faster kernels for the experts of a decode step |
| `DS41_STREAM_PRICES` | `1` | One request at temperature 0: draft length from measured step times |
| `DS41_TP2_DYNAMIC_K` | `1` | Shorter drafts when many experts are missing |
| `DS41_TP2_DEAD_ROWS_TAU` | adaptive | Drops drafts that are unlikely to be used; a number from `0` to `0.99` fixes the limit |
| `DS41_TP1_DSPARK_EXPERT_CACHE` | `50` | Percent of the draft model's experts that stay in RAM; `0` keeps all |
| `DS41_DSPARK_HEAD_G16`, `DS41_DSPARK_HEAD_BF16_REFINE` | `1` | The draft model shares the last matrix of the main model, which saves 562&nbsp;MiB |
| `DS41_OFFLOAD_EMBED` | `1` | Leaves the word embeddings on the SSD, which frees 1.08&nbsp;GiB |
| `DS41_GB10_DISPLAY_CARVEOUT` | `1` | Uses the display memory of a Spark without a desktop session |
| `DS41_PREFILL_STREAM` | `1` | The SSD keeps reading while the GPU computes a prompt |
| `DS41_TP1_LAYER_MAJOR` | `1` | Up to four chunks of a long prompt share their reads |
| `DS41_PREFILL_COPY_COLD` | `1` | Copies much used experts to GPU memory while a long prompt is read |
| `DS41_PREFILL_SHARED` | `4` | Up to this many waiting prompts share their reads and get their first tokens together |
| `DS41_TP2_PREFILL_SEED` | `1` | The most used experts of a prompt stay in RAM for its answer |

[Tuning](tuning.md) has the other settings, also those that are off by default. [One and two Sparks: details](one-and-two-sparks-details.md) explains how each change works, with measurements.

## Credits

Much of the offload design follows ideas and public measurements of the DGX Spark community: Christopher Owen (`spark-ds41f`), Carsen Klock (RAD), MiaAI-Lab and contributors, Ash Hart (TensorFold), NVIDIA and Robert Hattala. [Credits](../CREDITS.md) says who did what.
