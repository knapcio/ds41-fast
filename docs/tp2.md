# Two Sparks (TP=2 with NVMe offload)

**Status: ✅ Qualified.** Two DGX Sparks, connected by one cable, run DeepSeek-V4.1-Flash-1214 with its original weights. Each computes half of every layer. The model is larger than the memory of both, so each Spark keeps most of its share of the experts in RAM and reads the others from its SSD.

Other topologies: [one Spark](tp1.md) · [three](tp3.md) · [four with a switch](tp4.md) · [four in a ring](switchless-ring.md)

<a id="how-tp2-native-lossless-works"></a>

## What you get

- **The original model.** What is in RAM decides how fast a token comes, never which token.
- **Speed:** one answer at 51.8&nbsp;tok/s on average, eight together at 110.1&nbsp;tok/s ([results](#results))
- **The same APIs** as with more Sparks: OpenAI and Anthropic, with images, tools and prefix caching
- **1M tokens** per request, prompt and answer together, 4M tokens for all requests ([how much fits](one-and-two-sparks-details.md#memory-for-long-conversations)), and **16 request slots**

## What you need

- 2 × NVIDIA DGX Spark with the software from the [stack table](running.md#verified-nvidia-dgx-spark-stack)
- 1 × 200G QSFP DAC cable between them, no switch. A second cable is optional
- A management network (RJ-45 or Wi-Fi) for SSH
- 258&nbsp;GB on the internal NVMe SSD of each Spark. Rank 0 needs about 1.1&nbsp;TB while you pack. No network share, no USB disk
- No other large program, because the engine uses nearly all of the memory
- Better without a desktop session: the engine can then use 1,968&nbsp;MiB more per Spark

If the drive of rank 0 is too small for the checkpoint (about 510&nbsp;GB) and both shares, keep the checkpoint on an external disk or pack on another machine. The engine never reads the checkpoint, so you can delete it after packing.

## Cable and addresses

Connect **port 0 of one Spark to port 0 of the other**. Each port shows up as two RDMA devices, and each carries about half of the 200G. So use both, and give each its own subnet. Example with `/24` networks and MTU 9000:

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

A good cable gives about the same [rates as in the ring guide](switchless-ring.md#verify-four-nodes). `sparknet` is not needed.

**Second cable (optional):** connect port 1 to port 1, give `rocep1s0f1` and `roceP2p1s0f1` two more subnets, and list all four devices in `DS41_VERBS`.

## Pack the model

[Clone the repository and build the engine](running.md#from-hugging-face-to-the-first-request) on rank 0 first. The speeds [below](#results) need the [CUDA 13.5.79 build](running.md#optional-side-by-side-cuda-13579-build-ptx-9192). Then run this at the root of the repository, in the same Python environment:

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

- Do not use `--no-split-experts-bin`. The launcher needs the experts in their own files.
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

This comparison matters, because the start does not check the weights in `rank<r>.experts.bin` (`DS41_VERIFY_EXPERTS_SHA256=1` does it). Rank 0 needs the same [ten files](one-and-two-sparks-details.md#files-of-a-pack) with `rank0` in their names. Afterwards you can delete the files of rank 1 there.

Optional check of the memory, the MTU, the link and the pack, on each Spark with its own rank and the two network interfaces of the cable (copy `scripts/fleet-doctor.py` to the second Spark):

```bash
python3 scripts/fleet-doctor.py --world-size 2 --rank 0 --pack-dir "$HOME/models/ds41-pack-tp2" \
  --roce-ifaces INTERFACE_1 INTERFACE_2
```

<a id="configure-and-start"></a>

## Start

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
- **`DS41_PEERS`** is for the handshake and control messages. Use the addresses of the cable, or those of the management network. The model data always goes over the devices in `DS41_VERBS`.

A start takes 75&nbsp;s. The first start takes longer, because it also compares the Engram tables with their checksums. The logs are `~/.cache/ds41-fast-cluster/rank<r>.log` on each Spark. After a good start both end with `READY engine='ds41-fast-sm121a-v0.6-tp2'` and have the same `residency_digest`. To stop, run `scripts/cluster_stop.sh --config cluster.conf`.

The server listens on `127.0.0.1:8199` of rank 0 only and has no authentication. To use it from another computer, forward the port: `ssh -N -L 8199:127.0.0.1:8199 spark-01`.

### If the start fails

| Message or symptom | What to do |
| :--- | :--- |
| `rank<r>.experts.bin` is missing or has a wrong header | Copy it again, or pack again with `--world-size 2` and without `--no-split-experts-bin` |
| `the experts file of this rank is compact, but the peer rank needs raw slots` | The two packs come from different runs of the packer. Pack once for both Sparks and copy each its share |
| `uses RFC 5737 documentation IP` | Replace the example addresses in `DS41_PEERS` |
| The two Sparks disagree at the startup check | Use the same build, pack and settings on both. The launcher copies the settings, not the files |
| The memory plan does not fit | Set `DS41_TP2_AVG_CAP` to the value in the message, or close other programs |
| `GB10 display carve-out unavailable` | Not an error. A desktop session uses that memory, so the engine runs with 1,968&nbsp;MiB less |
| `WARNING:` with `watermark boost` or `vm.watermark_boost_factor` | The start goes on, but with fewer experts in RAM. `sudo sysctl -w vm.watermark_boost_factor=0` on that Spark prevents it ([why](one-and-two-sparks-details.md#a-warning-about-the-watermark-boost)) |
| `io_uring` is not allowed in a container | Start the container with `--security-opt seccomp=scripts/seccomp-io-uring.json` |

## Results

Measured on 2026-12-25 with one 200G cable and v0.19.0: default settings, CUDA 13.5.79 build, vision on, GLP off, GPU clock capped at 2,200&nbsp;MHz. After the start, 7.4&nbsp;GiB of memory were free on each Spark, and RAM held 267 of the 384 experts per layer on average (234 to 369). `speedbench`, `sparkDash` with long prompts and `sparkDash` with 8 streams ran on the same server, in this order. SparkModelBench ran on another start of the server. The speeds were measured with limits of 320K tokens per request and 2M for all; the larger ones of now keep as many experts in RAM and change no output.

| [`speedbench`](https://github.com/knapcio/speedbench) quick, one stream | Decode |
| :--- | ---: |
| **All (geomean)** | **51.8&nbsp;tok/s** |
| Code | 55.8&nbsp;tok/s |
| Prose | 46.5&nbsp;tok/s |
| Structured | 58.0&nbsp;tok/s |
| Agentic | 57.0&nbsp;tok/s |
| Long context | 54.6&nbsp;tok/s |
| Multilingual | 43.9&nbsp;tok/s |

30 prompts at temperature 0, up to 160 tokens per answer, first token after 0.59&nbsp;s (median). The same tool gave 107.5&nbsp;tok/s on [four Sparks in a ring](switchless-ring.md#benchmarks) (v0.17.0) and 80.7&nbsp;tok/s on [three](tp3.md#benchmarks) (v0.16.0).

| [`sparkDash`](https://github.com/MiaAI-Lab/sparkDash) prompt | 8K | 32K | 64K | 128K | 256K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Cold prefill, tokens / TTFT, tok/s | 6,341 | 8,586 | 9,064 | 9,256 | 9,194 |

These prompts are synthetic; ordinary text needs more experts from the SSD, so it takes longer: 6,441, 7,032 and 7,326&nbsp;tok/s at 32K, 64K and 128K (tokens / time to first token, my own script, two runs each). `sparkDash` itself reports a higher rate, because it subtracts the 0.33&nbsp;s of a very short prompt ([how](benchmarks.md#how-sparkdash-measures)): 9,394&nbsp;tok/s at 32K and 9,476&nbsp;tok/s at 128K. That rate compares with the `sparkDash` tables of three and four Sparks. 8 streams together decode 110.1&nbsp;tok/s (prose, temperature 1.0, 400 tokens per answer).

| [SparkModelBench](https://github.com/enntity/sparkmodelbench) | Result |
| :--- | :--- |
| **SparkIndex 2.3** | **74.6** |
| Decode, code / prose / structured | **77.0** / **49.2** / **107.9**&nbsp;tok/s |
| 1 / 2 / 4 / 8 requests at once, code | 50.4 / 74.9 / 107.9 / 147.4&nbsp;tok/s |
| Four long requests, one per second | done after 29.0&nbsp;s, longest pause 0.24&nbsp;s |
| Cold prefill, 8K / 32K / 64K / 128K / 256K | 5,384 / 8,335 / 8,803 / 8,989 / 8,929&nbsp;tok/s |
| Quality | 11 of 12 tasks; the other one ran into the limit for output tokens |
| 2-hop needles, 16K to 128K | 24 of 24 in 99&nbsp;s |
| Prompt NLL, lower is better | 1.29630 short · 0.55583 at 32K · 0 non-finite |

Low reasoning effort, suite `19827fe1b246`. The SparkIndex was calculated with the script of the board on 2026-12-25; its scale moves with new entries.

## Limits

- **Speed depends on the text.** A new topic needs other experts, so answers get slower for a while. Many requests on different topics compete for the same places in RAM. The slower drive of the two sets the pace.
- **Memory is tight.** Below 3,072&nbsp;MiB of free memory on either Spark the engine is stopped, so that the machine does not hang (`WATCHDOG_KILL` in the log). A long prompt or an image that does not fit gets HTTP 503; send it again when others are done.
- **A drive or a cable that fails** ends the running requests, and the cluster needs a [new start](running.md#after-an-error-that-stops-the-engine).
- **Not available:** `DS41_VISION_TP` and `--shard-vision` (four Sparks), and `DS41_L20_CKPT` (three or four).

More: [known limits of v0.19.0](one-and-two-sparks-details.md#known-limits).

## If something is slow

| What you see | What to do |
| :--- | :--- |
| The first answers after a start are slow | Normal. The server still learns which experts your texts need. Send a few prompts before you measure |
| Everything is slower than in the results | Check that both devices of the cable are in `DS41_VERBS`, and measure the cable as shown [above](#cable-and-addresses) |
| New conversations with the same system prompt and tools start slowly | `DS41_PREFIX_SPLIT=1` keeps that part for later ones ([details](one-and-two-sparks-details.md#shared-beginnings-of-conversations)) |
| Long prompts or images get HTTP 503 | Set `DS41_TP2_AVG_CAP` to a number. `auto` equals about `256` without a desktop session, and each step down frees 360&nbsp;MiB on each Spark |
| Everything pauses for seconds after days of use | Free memory is in small pieces: [Long pauses](running.md#long-pauses) |

<a id="settings--tuning"></a>
<a id="settings-and-tuning"></a>

## Settings

The defaults are good values for two Sparks, and the launcher sets the same ones on both. `DS41_PORT`, `DS41_MAX_SLOTS`, `DS41_KV_TOKENS`, `DS41_MAX_MODEL_LEN`, `DS41_VISION` and `DS41_MIN_FREE_MIB` are lines of their own in `cluster.conf`. All others go into the `DS41_ENV=(...)` array, which must stay on one line.

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `DS41_TP2_AVG_CAP` | `auto` | Memory for experts: `auto` fills what is free, a number is the average per layer in places of 9&nbsp;MiB |
| `DS41_DECODE_SHARE` | `0` | Percent of the time for running answers while prompts are being read, up to `90` |
| `DS41_PREFIX_SPLIT` | `0` | `1` computes the shared beginning of new conversations only once |
| `DS41_VISION` | `1` | `0` turns images off and saves 211&nbsp;MiB |
| `DS41_TP2_VISION_OFFLOAD` | `1` | Loads the vision weights when an image arrives and drops them after `DS41_VISION_IDLE_UNLOAD_SEC` (`60`) seconds without one |
| `DS41_OFFLOAD_EMBED` | `0` | `1` leaves the word embeddings on the SSD, which frees 1.08&nbsp;GiB for experts |
| `DS41_MIN_FREE_MIB` | `3072` | The engine is stopped below this much free memory |
| `DS41_ENGRAM_CACHE_MIB` | `384` | RAM cache for the Engram tables; `auto` uses 384&nbsp;MiB at most |

The next ones make the engine faster. None of them changes the output, and `0` turns each off unless the table says otherwise. Change one at a time and compare with your own prompts.

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `DS41_TP2_CAP_PROFILE` | `routed` | Gives each place in RAM to the layer where it saves the most reads; `entropy` is the older split |
| `DS41_TP2_EVICTION` | `corouted-next` | Keeps the experts that usually come next; `corouted` and `lfu` are the older rules |
| `DS41_TP2_WS_LOAN` | `1` | Experts use the prompt buffers while no prompt is read, about 389 more places |
| `DS41_TP2_LOOKAHEAD_MAX` | `4` | Most experts to read ahead per layer, guessed from past requests |
| `DS41_TP2_PREFILL_BANK_SLOTS` | `48` | Places for missing experts when several chats decode together; `8` leaves more memory for other experts |
| `DS41_TP2_PROMO_STREAM` | `1` | Missing experts are copied to RAM while the model already runs on |
| `DS41_TP2_COLD_BESIDE` | `1` | Experts from the SSD are computed beside the ones in RAM |
| `DS41_TP2_DECODE_STREAM` | `1` | Faster kernels for the experts of a decode step |
| `DS41_STREAM_PRICES` | `1` | One request at temperature 0: draft length from measured step times |
| `DS41_C1_PLD_MAX_K` | `8` | Up to eight tokens per step when an answer copies a long passage; `0` stops at five |
| `DS41_TP2_DYNAMIC_K` | `1` | Shorter drafts when many experts are missing |
| `DS41_TP2_DEAD_ROWS_TAU` | adaptive | Drops drafts that are unlikely to be used; a number from `0` to `0.99` fixes the limit |
| `DS41_DSPARK_HEAD_G16`, `DS41_DSPARK_HEAD_BF16_REFINE` | `1` | The draft model shares the last matrix of the main model, which saves 281&nbsp;MiB per Spark |
| `DS41_GB10_DISPLAY_CARVEOUT` | `1` | Uses the display memory of Sparks without a desktop session |
| `DS41_PREFILL_STREAM` | `1` | The SSD keeps reading while the GPU computes a prompt |
| `DS41_TP2_PREFILL_ONE_W2`, `DS41_ENC_CQSP64`, `DS41_CED_TAIL_ROWS`, `DS41_PREFILL_EVEN_ROWS` | on | Long prompts with fewer passes, less work and less data on the cable |
| `DS41_TP2_PREFILL_SEED` | `1` | The most used experts of a prompt stay in RAM for its answer |

[Tuning](tuning.md) has the other settings, also those that are off by default. [One and two Sparks: details](one-and-two-sparks-details.md) explains how each change works, with measurements.

## Credits

Much of the offload design follows ideas and public measurements of the DGX Spark community: Christopher Owen (`spark-ds41f`), Carsen Klock (RAD), MiaAI-Lab and contributors, Ash Hart (TensorFold), NVIDIA and Robert Hattala. [Credits](../CREDITS.md) says who did what.
