# Changelog

## v0.19.0 — 2026-12-25

Adds **one Spark (TP=1)** and **two Sparks (TP=2)**, next to three and four. The model is larger than the memory of one or two Sparks, so the most used routed experts stay in RAM and the engine reads the others from the local SSD when a layer needs them. The weights are the original ones. Two Sparks need one QSFP cable and no switch, one Spark needs no network. Setup, settings and limits: [TP=1](docs/tp1.md), [TP=2](docs/tp2.md).

**Upgrading from v0.18.x:** packs for three and four Sparks stay valid. One and two Sparks each need their own pack (`--world-size 1` or `2`). The startup protocol revision goes from 21 to **22**: update `ds41-serve` and `libds41_fast.so` together on all nodes.

### Verified TP=1 Results (one NVIDIA DGX Spark, built-in defaults, CUDA 13.5.79 build, GPU clock capped at 2,200&nbsp;MHz, Vision ON, GLP off)

- **`speedbench` quick (30 prompts, one stream, temperature 0):** `{{tp1.speedbench.geomean}} tok/s` geomean: `{{tp1.speedbench.code}}` Code / `{{tp1.speedbench.prose}}` Prose / `{{tp1.speedbench.structured}}` Structured / `{{tp1.speedbench.agentic}}` Agentic / `{{tp1.speedbench.longctx}}` Long context / `{{tp1.speedbench.multilingual}}` Multilingual; `{{tp1.speedbench.ttft_s}} s` median TTFT.
- **`sparkDash`:** `{{tp1.sparkdash.c8}} tok/s` (C=8).
  - **Cold prefill, tokens / TTFT:** `{{tp1.sparkdash.prefill_8k}}` (8K) / `{{tp1.sparkdash.prefill_32k}}` (32K) / `{{tp1.sparkdash.prefill_64k}}` (64K) / `{{tp1.sparkdash.prefill_128k}}` (128K) / `{{tp1.sparkdash.prefill_256k}} tok/s` (256K).
  - **The same, net of `{{tp1.sparkdash.overhead_s}} s` for a very short prompt:** `{{tp1.sparkdash.net_32k}}` (32K) / `{{tp1.sparkdash.net_128k}} tok/s` (128K).
- **SparkModelBench, quality part (`--effort low`, suite `19827fe1b246`):**
  - **Quality:** `{{tp1.smb.quality}}/12` tasks passed{{tp1.smb.quality_note}}.
  - **Prompt NLL:** `{{tp1.smb.nll}}` (short) / `{{tp1.smb.nll32}}` (32K), `0` non-finite.
  - **2-hop needles (16K–128K):** `{{tp1.smb.needles}}/24` in `{{tp1.smb.needles_s}} s`.
- The full SparkModelBench with the SparkIndex follows after the release.

### Verified TP=2 Results (two NVIDIA DGX Sparks, one 200G cable, built-in defaults, CUDA 13.5.79 build, GPU clock capped at 2,200&nbsp;MHz, Vision ON, GLP off)

- **`speedbench` quick (30 prompts, one stream, temperature 0):** `{{tp2.speedbench.geomean}} tok/s` geomean: `{{tp2.speedbench.code}}` Code / `{{tp2.speedbench.prose}}` Prose / `{{tp2.speedbench.structured}}` Structured / `{{tp2.speedbench.agentic}}` Agentic / `{{tp2.speedbench.longctx}}` Long context / `{{tp2.speedbench.multilingual}}` Multilingual; `{{tp2.speedbench.ttft_s}} s` median TTFT.
- **`sparkDash`:** `{{tp2.sparkdash.c8}} tok/s` (C=8).
  - **Cold prefill, tokens / TTFT:** `{{tp2.sparkdash.prefill_8k}}` (8K) / `{{tp2.sparkdash.prefill_32k}}` (32K) / `{{tp2.sparkdash.prefill_64k}}` (64K) / `{{tp2.sparkdash.prefill_128k}}` (128K) / `{{tp2.sparkdash.prefill_256k}} tok/s` (256K).
  - **The same, net of `{{tp2.sparkdash.overhead_s}} s` for a very short prompt:** `{{tp2.sparkdash.net_32k}}` (32K) / `{{tp2.sparkdash.net_128k}} tok/s` (128K).
- **SparkModelBench, quality part (`--effort low`, suite `19827fe1b246`):**
  - **Quality:** `{{tp2.smb.quality}}/12` tasks passed{{tp2.smb.quality_note}}.
  - **Prompt NLL:** `{{tp2.smb.nll}}` (short) / `{{tp2.smb.nll32}}` (32K), `0` non-finite.
  - **2-hop needles (16K–128K):** `{{tp2.smb.needles}}/24` in `{{tp2.smb.needles_s}} s`.
- The full SparkModelBench with the SparkIndex follows after the release.

### Highlights & Changes (v0.19.0)

The measurements in this list are for single changes, made while this version was developed. Do not add them up. The results of the finished version are above.

- **Launcher and packer for one to four Sparks:** the number of `DS41_HOSTS` selects the topology. A single host that is the local machine starts without SSH. New examples: `scripts/cluster1.conf.example` and `scripts/cluster2.conf.example`. For one and two Sparks, `pack/pack_model_1214.py` writes the routed experts to a file of their own, `rank<r>.experts.bin`, in the new `DS41EXPB` format. The launcher checks that file before a start. It also warns when `cluster.conf` still points to v0.17 or v0.18 files, and when Linux reports less free memory than there is, because `DS41_TP2_AVG_CAP=auto` then keeps fewer experts in RAM (`vm.watermark_boost_factor`, [what to do](docs/tp1.md#if-the-start-fails)).
- **Experts on the SSD (one and two Sparks):**
  - A directory decides per layer which experts stay in RAM (`DS41_TP2_AVG_CAP`, `DS41_TP2_CAP_PROFILE`). `DS41_TP2_AVG_CAP=auto` fills the memory that is free at boot and leaves 8.5&nbsp;GiB on one Spark and 9.5&nbsp;GiB on two for the KV cache, buffers and images. The launcher gives the engine a memory floor 512&nbsp;MiB above `DS41_MIN_FREE_MIB`, so the KV cache stops growing before the memory watchdog acts. With two Sparks, both keep the same experts, and the start checks that.
  - Missing experts are read with `io_uring` and `O_DIRECT`, the first two weight matrices before the third, so that the GPU starts on the first part early. Demand reads go before all other reads.
  - Results do not depend on which experts are in RAM: hot and cold experts are added in the same order as if all were in RAM.
  - **Compact experts:** packed scales make an expert 17.262 instead of 18&nbsp;MiB on one Spark and 8.629 instead of 9&nbsp;MiB on two, in RAM and on the SSD. The packer writes this form. With the default `DS41_TP2_AVG_CAP=auto`, a freshly started server held on average {{tp1.start.experts_avg}} of the 384 experts per layer on one Spark and {{tp2.start.experts_avg}} on two. Same output bits.
  - **Experts in the prefill workspace (`DS41_TP2_WS_LOAN=1`):** the buffers of a 16K prefill chunk are idle while the server decodes, so they hold more experts then: about 215 on one Spark and 389 per Spark on two, with no more memory. A pass with more than 640 new tokens takes them back first, in about 50&nbsp;ms, and the most used experts stay. Same output bits.
  - **Which expert leaves RAM (one and two Sparks, `DS41_TP2_EVICTION=corouted`):** while the server runs, it learns which experts are used together and keeps those that go with the present text. `lfu` removes the expert used least of late. On two Sparks at 2,200&nbsp;MHz (temperature 0, five prompts of each kind, 300 generated tokens each) `corouted` decoded prose at 48.9 instead of 48.5&nbsp;tok/s, code at 61.8 instead of 61.0, and structured text at the same speed. The table below has one Spark.
  - **Which expert comes next (one and two Sparks, `DS41_TP2_EVICTION=corouted-next`, `DS41_TP2_CAP_PROFILE=routed`, on):** the rule above learned from the step before. It now learns which experts come in the step after the present ones. The places in RAM are also shared between the layers by the reads they saved in recorded decode steps of my own prompts, none of them from a benchmark; `tools/fit_layer_budgets.cpp` derives that table again. Measured on one Spark at 2,200&nbsp;MHz and temperature 0: ten prose prompts 18.39 instead of 18.25 tok/s (two starts with both, four without); code 20.6 instead of 20.2, structured text 42.6 instead of 42.0, 4 different chats together 15.2 instead of 14.5 and 8 together 12.2 instead of 11.6 tok/s in total, prompts included, with 4.4 % fewer missing experts per decode step (one start with both, two without). Same output bits; an answer can take a decode step more or less, because the draft length follows the number of missing experts. On two Sparks at 2,200&nbsp;MHz and temperature 0: code 72.1 instead of 71.4 tok/s, prose the same (45.4). 8 different chats together 81.5 instead of 79.2 tok/s while all of them decode, and 1.1 % faster from the first request to the last token. 4 chats gained about 1 %, which is inside the spread of the starts. 6.7 % fewer missing experts per decode step (one start with both, two without).
  - **Early copies (one Spark, `DS41_TP2_EARLY_PROMOTE=1`):** the first two weight matrices of a missing expert are copied to their place in RAM while the GPU still waits for the third.
  - **Less waiting in a decode step (one and two Sparks, `DS41_TP2_PROMO_STREAM=1`, `DS41_TP2_COLD_BESIDE=1`; two Sparks, `DS41_TP2_COMBINE_TX=1`; on):** missing experts are copied to their places in RAM while the model already runs on, they are computed beside the ones in RAM, and the sum of a layer goes straight into the send buffer. In eight starts of two Sparks at 2,200&nbsp;MHz and temperature 0, each switch on in four of them, the late copies made 4 and 8 chats together about 1.5% faster. For one chat each of the three gave 0.2 to 0.4% on code and structured text; on prose the gain was within the scatter. Same output bits. {{open.tp1_copies}}
  - **The SSD is asked first (one Spark, `DS41_OFFLOAD_DOORBELL_FIRST=1`):** in a decode step, a layer asks for its missing experts before its shared expert runs, not after, so they arrive earlier. For one chat at 2,200&nbsp;MHz and temperature 0, a decode step of ten prose prompts took 105.5 instead of 107.0&nbsp;ms (one start with it between two without it). Same output bits. On two Sparks this made no difference for prose, so it is off there.
  - **Copies of missing experts (one and two Sparks):** the kernel that waits for the SSD reads the copy orders once and puts them into GPU memory for all blocks of the copy, so that these do not read them from CPU memory one after the other. A copy uses 32 blocks. The copied bytes are the same.
  - **Read-ahead for the next layer:** one Spark asks the router of the next layer for up to 5 experts (`DS41_OFFLOAD_ROUTER_PRED=1`) and reads all three weight matrices of each (`DS41_OFFLOAD_ROUTER_PRED_W2=1`), two Sparks guess up to 4 from past requests (`DS41_TP2_LOOKAHEAD_MAX`). On two Sparks the router measured 0 to 1.5% slower, so it is off there.
  - `corouted`, the early copies and the read-ahead do not change the output. Averages of six prompts of each kind on one Spark at 2,200&nbsp;MHz, 300 generated tokens each. "Before" is `DS41_TP2_EVICTION=lfu`, `DS41_TP2_EARLY_PROMOTE=0` and `DS41_OFFLOAD_ROUTER_PRED_W2=0`:

    | Prompts | Before | `corouted` | All three |
    | :--- | ---: | ---: | ---: |
    | Prose | 16.4&nbsp;tok/s | 17.6&nbsp;tok/s | 17.9&nbsp;tok/s |
    | Code | 16.6&nbsp;tok/s | 18.1&nbsp;tok/s | 18.4&nbsp;tok/s |
    | Changing topics | 14.9&nbsp;tok/s | 15.7&nbsp;tok/s | 16.2&nbsp;tok/s |

    At temperature 0, all three together against "Before" on the same Spark, three prompts of each kind, 700 generated tokens or fewer each: prose 15.2 to 16.4, code 15.4 to 16.7, structured text 30.9 to 32.6&nbsp;tok/s. The answers were identical.

- **Short follow-up messages on one Spark (`DS41_PREFIX_MICRO_CONT=1`, on):** a text message of 1 to 1,024 new tokens continues from the end of the cached prompt, as on two and four Sparks. In 22 conversations of 1K to 48K tokens the first token came after 2.0 to 4.8&nbsp;s (2,200&nbsp;MHz). A replay of the last 5,000 tokens or so, which this avoids, took 6.9 to 7.5&nbsp;s. Answers and engine state were the same as after a cold prefill. For that, one Spark no longer joins layers 19 and 20 in cold prompts of about 1,000 to 2,500 tokens. One Spark now stores a conversation in the same bytes no matter how it was split into messages.
- **Prefill (one and two Sparks):** for each chunk, a layer reads only the missing experts that the chunk uses, each of them once, in waves, and computes one wave while the next is read. Chunks of 4,096 tokens and more use the tensor-core kernels (`DS41_TP2_PREFILL_TMA=1`), on two Sparks those of 768 tokens and more (`DS41_TP2_PREFILL_TMA_ROWS=768`). That brought the first token of prompts of 1K to 3K tokens about 1% earlier than with 4,096 (11 of 12 prompts, same output). On two Sparks, chunks of 10,240 tokens and more also compute the first two matrices of the experts in the pipelined kernel of v0.14.0 (`DS41_TP2_PREFILL_PIPE=1`): 128K tokens of repeated text, which need almost no reads, went through about 2.5% faster, and ordinary text of 8K to 64K tokens showed no difference. The experts a prompt uses most stay in RAM for the answer (`DS41_TP2_PREFILL_SEED=1`). Several short prompts can share one pass (`DS41_PACKED_SHORT_PREFILL=1`).
- **One pass of the last expert matrix per layer (two Sparks, `DS41_TP2_PREFILL_ONE_W2=1`, on):** in chunks of 12,288 tokens and more, the engine runs the first two matrices of the experts in waves as they arrive, and then the third matrix once for all experts of the layer. Its output is made in column bands that stay in the L2 cache, and the half of the other Spark goes straight into the send buffer. If a layer lacks the memory for this, that Spark computes it as before. The pass also tells the L2 cache which data nobody reads again (`DS41_TP2_PREFILL_W2_HINTS=1`, on). Same output bits. Time to the first token at 2,200&nbsp;MHz, averages of one to three starts with both off and with both on:

  | Prompt | Off | On | |
  | :--- | ---: | ---: | ---: |
  | New text, 12K | 2.68&nbsp;s | 2.64&nbsp;s | -1.4% |
  | New text, 16K | 3.10&nbsp;s | 2.98&nbsp;s | -3.7% |
  | New text, 32K | 5.39&nbsp;s | 5.18&nbsp;s | -4.0% |
  | Repeated benchmark prompt, 32K | 4.55&nbsp;s | 4.21&nbsp;s | -7.4% |
  | Repeated benchmark prompt, 128K | 15.70&nbsp;s | 14.50&nbsp;s | -7.6% |

  Shorter prompts take the path of before. New text of 8K to 11K tokens took 0.2 to 0.7% longer with the pass, although a repeated 8K prompt would gain about 7%.

- **Prompt rows shared between two Sparks (`DS41_ENC_CQSP64=1`, on):** in the first 20 layers each Spark computes the attention of its own half of the prompt rows with all 64 heads, so less data crosses the cable. Same output bits. Measured on two Sparks at 2,200&nbsp;MHz:

  | Prompt | Off | On |
  | :--- | ---: | ---: |
  | Repeated benchmark prompt, 8K | 3,792&nbsp;tok/s | 4,041&nbsp;tok/s |
  | Repeated benchmark prompt, 32K | 6,089&nbsp;tok/s | 6,898&nbsp;tok/s |
  | Repeated benchmark prompt, 128K | 6,964&nbsp;tok/s | 8,028&nbsp;tok/s |
  | Ordinary text, 31,470 tokens | 3,847&nbsp;tok/s | 4,156&nbsp;tok/s |

- **No work for prompt tokens that nothing reads (two Sparks, `DS41_CED_TAIL_ROWS=7`, on):** in the second half of the model, each layer needs fewer tokens of a prompt than the one before. The experts now leave out those that no later layer reads, and the two Sparks no longer send them to each other. Same output bits. In eight starts at 2,200&nbsp;MHz, four of them with the setting, the first token of source code came 2.8% earlier at 8K tokens, 1.6% at 32K and 1.0% at 64K. Repeated text and decoding did not change. On one Spark it was not measured and is off.

- **Experts as one stream (one and two Sparks, `DS41_PREFILL_STREAM=1`, on):** while the GPU computes a prompt, the SSD keeps reading. The experts of a layer go to the GPU as they arrive, and those that the next layer will probably need, according to its router on a sample of the rows, are read before that layer starts. Same output bits. Time to the first token of ordinary text (code and documentation), averages of the prompts of each size:

  | Prompt | One Spark, off | One Spark, on | Two Sparks, off | Two Sparks, on |
  | :--- | ---: | ---: | ---: | ---: |
  | 15,000 to 18,000 tokens | 17.7&nbsp;s | 15.2&nbsp;s | 5.3&nbsp;s | 3.7&nbsp;s |
  | 8,000 to 11,000 tokens | 13.6&nbsp;s | 12.4&nbsp;s | 3.8&nbsp;s | 2.7&nbsp;s |
  | About 2,000 tokens | 10.7&nbsp;s | 10.1&nbsp;s | 2.8&nbsp;s | 1.9&nbsp;s |
  | 1,000 to 1,400 tokens | 9.8&nbsp;s | 9.4&nbsp;s | 2.3&nbsp;s | 1.7&nbsp;s |

- **Even prompt chunks (two Sparks, `DS41_PREFILL_EVEN_ROWS=10240`, on):** a prompt that would end in a short chunk is cut into even ones, with the same output bits; with a last chunk of 2K to 7K tokens the time to the first token fell by 4 to 6 %, for example from 6.45 to 6.09&nbsp;s at 34,817 tokens and from 4.81 to 4.59&nbsp;s at 23,599.

- **Shared reads for long prompts (one Spark, `DS41_TP1_LAYER_MAJOR=1`):** up to four chunks of one prompt go through the first 20 layers together and read the missing experts of each layer once. Same output as chunk by chunk. Prompts of one chunk (16,384 tokens) run as before. Measured on one Spark:

  | Prompt | Chunk by chunk | Shared reads |
  | :--- | ---: | ---: |
  | Repeated benchmark prompt, 32K | 2,049&nbsp;tok/s | 2,395&nbsp;tok/s |
  | Repeated benchmark prompt, 64K | 3,102&nbsp;tok/s | 3,442&nbsp;tok/s |
  | Repeated benchmark prompt, 128K | 3,692&nbsp;tok/s | 3,864&nbsp;tok/s |
  | Ordinary text, 31,470 tokens | 1,259&nbsp;tok/s | 1,561&nbsp;tok/s |

  A short last chunk of up to 2,541 tokens goes along as well and shares the reads of all 40 layers (`DS41_TP1_LAYER_MAJOR_TAIL=1`, on with one Spark). Time to the first token with ordinary text, one run each: 13.0 to 13.4&nbsp;s instead of 18.1 to 20.5&nbsp;s at 17,000 to 18,900 tokens, and 15.9 to 17.2&nbsp;s instead of 21.1 to 22.7&nbsp;s at 33,384 to 34,000 tokens.

- **One pass of the matrix kernels for several chunks (one Spark, `DS41_PREFILL_JOIN_CHUNKS=1`, on):** chunks that share their reads now also share the matrix kernels, so the GPU reads the weights of an expert once and not once per chunk. Same output bits. Whole requests with ordinary text on one Spark at 2,200&nbsp;MHz, "off" measured before and after "on", both without the next setting:

  | Prompt | Off | On |
  | :--- | ---: | ---: |
  | 34,956 tokens | 17.8&nbsp;s | 16.6&nbsp;s |
  | 69,266 tokens | 31.8&nbsp;s | 29.9&nbsp;s |
  | 123,898 tokens | 45.3&nbsp;s | 41.7&nbsp;s |

- **Experts from the SSD copied to GPU memory (one Spark, `DS41_PREFILL_COPY_COLD=1`, on):** the GPU cannot cache the memory that the drive fills. When several chunks go through the model together, up to 16 experts at a time that many of their tokens use are therefore copied to GPU memory first. The places are borrowed from the experts of decoding for that time, so it needs no more memory. Same output bits. No copies are made while an answer is running, and two to four Sparks ignore the setting. Time to the first token of ordinary text on one Spark at 2,200&nbsp;MHz, two cold prompts after each start:

  | Prompt | Off | On |
  | :--- | ---: | ---: |
  | 65,274 tokens | 26.4 and 23.7&nbsp;s | 21.0 and 20.4&nbsp;s |
  | 130,810 tokens | 43.6 and 40.2&nbsp;s | 36.4 and 36.4&nbsp;s |

{{open.tp1_short_prompts}}

- **Faster attention and layer steps for prompts (one Spark, `DS41_ENC_CQSP64=1`, `DS41_PREFILL_DENSE_PERSIST=60` and `DS41_PREFILL_MHC_W1=15`, on):** in twelve starts at 2,200&nbsp;MHz, each switch on in six of them, prefill of 128K tokens of repeated text got 3.5, 5.1 and 2.9% faster (uncertainty 0.5 points) and of 64K tokens of ordinary text 2.1, 3.1 and 1.7% (uncertainty 2.2 points), prompts of 8K and decoding did not change, and the output has the same bits.

- **Engram rows read between the experts (one Spark, `DS41_TP1_ENGRAM_IDLE=4`, on):** four readers fetch the Engram rows of layer 14 of a prompt while the SSD has no expert to read, with the same output bits; 65,274 tokens of ordinary text have their first token after 22.9 instead of 23.3&nbsp;s.

{{open.prefix_split}}

- **No reuse of a cached prefix that costs time (one Spark, `DS41_PREFIX_PASS_COST=1`, on):** the first chunk behind a cached prefix cannot share its reads with other chunks. So a small reuse could take longer than a cold prefill: 16.9 instead of 13.4&nbsp;s for 20.9K tokens with 13.8K of them cached, and 46 instead of 14.6&nbsp;s for four prompts of 6K tokens at once (one Spark, 2,200&nbsp;MHz, without this setting). The engine now compares both, and computes the whole prompt if the reuse saves less than about a second. The usage then reports 0 cached tokens. Same output bits.

- **Memory pages for later (one and two Sparks, `DS41_TP2_HOLD_MIB=1024`, on):** the GPU driver asks Linux for memory in pages of 2&nbsp;MiB. When free memory is cut into smaller pieces, Linux has to compact it first, and requests wait. The server now sets the pages it needs later aside while it starts. On one Spark with a forced shortage of such pages, the first image after a start took 6.7 instead of 57.8&nbsp;s (one run each). Two Sparks set the pages aside in the same way; the effect of a shortage was not measured there. [Long pauses](docs/running.md#long-pauses) explains the signs.

- **Answers keep moving next to long prompts (one Spark, `DS41_DECODE_SHARE=33`, on):** while prompts are being read, running answers get a third of the time, and prefill stops between two layers after about 5&nbsp;s. Before, one decode step ran after each piece of prefill. Same output bits, and nothing changes while no answer runs. Prompts take longer in return. Measured in a load test with six clients on one Spark at 2,200&nbsp;MHz, one run per setting: longest pause of an answer 3.7 instead of 13.6&nbsp;s, slowest chat answer 115 instead of 166&nbsp;s with the same median (84&nbsp;s), but the first token after 22 instead of 10&nbsp;s on average and the slowest long prompt after 102 instead of 37&nbsp;s. `DS41_DECODE_SHARE=0` brings the old order back. [All numbers](docs/tuning.md#answers-next-to-long-prompts-one-spark).

- **Several long prompts at once (one Spark, `DS41_PREFILL_SHARED=4`, on):** up to four waiting prompts of more than 1,024 tokens go through the model together and share their reads from the SSD. Same output as one after the other. All prompts of a group get their first token together. One run each at 2,200&nbsp;MHz:

  | One Spark | One after the other | Together |
  | :--- | ---: | ---: |
  | Four prompts of 16K at once, last first token | 50.9&nbsp;s | 34.8&nbsp;s |
  | Four prompts of 16K at once, mean first token | 31.6&nbsp;s | 29.2&nbsp;s |
  | Prompts of 3K, 16K, 8K and 16K at once, last first token | 48.3&nbsp;s | 31.9&nbsp;s |
  | Staggered C4 lane, wall time | 97.0&nbsp;s | 90.8&nbsp;s |
  | Staggered C4 lane, longest pause of an answer | 8.5&nbsp;s | 4.7&nbsp;s |

- **Faster decode steps (one and two Sparks, `DS41_TP2_DECODE_STREAM=1`, on):** a decode step reads the experts in RAM straight into GPU registers, in address order and all three weight matrices in one kernel, instead of staging them in shared memory. The answers were identical with and without it. Averages of six prompts of each kind at 2,200&nbsp;MHz, temperature 0, 300 generated tokens each:

  | Prompts | Two Sparks, off | Two Sparks, on | One Spark, off | One Spark, on |
  | :--- | ---: | ---: | ---: | ---: |
  | Prose | 41.9&nbsp;tok/s | 46.2&nbsp;tok/s | 17.0&nbsp;tok/s | 17.6&nbsp;tok/s |
  | Code | 50.9&nbsp;tok/s | 56.3&nbsp;tok/s | 16.9&nbsp;tok/s | 17.4&nbsp;tok/s |
  | Structured text | 75.5&nbsp;tok/s | 84.5&nbsp;tok/s | 30.6&nbsp;tok/s | 31.9&nbsp;tok/s |

- **More weights loaded beside the attention (two Sparks, `DS41_ATTN_L2PF_MB=12`, `DS41_ATTN_L2PF_CTAS=4`, `DS41_ATTN_L2PF_LATE_JOIN=1`, on):** while a decode step computes attention, memory is mostly idle. In that time the GPU now loads the first 12&nbsp;MiB of the weights it needs next into its L2 cache instead of 2&nbsp;MiB. With one chat at 2,200&nbsp;MHz and temperature 0, ten prose prompts went from 43.6 to 44.3&nbsp;tok/s (+1.7%) and four code prompts from 61.6 to 62.4&nbsp;tok/s (+1.3%). One answer behind a prompt of 60K tokens was 1.8% faster, one behind 119K tokens 2.6%. That is one start with the new setting between two with the old one, which gave the same prose speed within 0.1%. With 8 chats it changes nothing measurable, because most of their steps have more than 12 rows, and there this prefetch is off. Same output bits. One, three and four Sparks keep 2&nbsp;MiB.
- **More chats at once (two Sparks, `DS41_TP2_PREFILL_BANK_SLOTS=48`):** while no prompt is read, decoding uses the places of the two prefill banks for missing experts. With 48 places per bank, a step of up to 39 rows stays on the fast path, with 8 only one of up to 13. On two Sparks at 2,200&nbsp;MHz, one start per setting, 8 chats together went from 129.9 to 152.9&nbsp;tok/s. One to four chats changed little. The 720&nbsp;MiB per Spark come out of the memory for experts, and the first token of a prompt of 2K to 8K tokens comes about 40&nbsp;ms later. With a number in `DS41_TP2_AVG_CAP`, or with less than 48&nbsp;GiB free on one of the Sparks, the default is 8. Same output bits.
- **Faster draft model (one Spark, `DS41_TP1_DSPARK_FAST_MOE=1` and `DS41_DSPARK_MK_L2_KEEP_MIB=20`, on):** the draft model runs its experts with the kernels that two to four Sparks already use, and 20&nbsp;MiB of its Markov table stay in the L2 cache from one draft token to the next. Drafts and output have the same bits. In twelve server starts, half of them with both switches on, structured text decoded 0.4 % faster; prose and code gained 1.1 and 0.5 %, which is within the scatter of that test.
- **Half of the draft model's experts on the SSD (one Spark, `DS41_TP1_DSPARK_EXPERT_CACHE=50`, on):** the draft model has 384 experts of its own. Half of them stay in RAM, and the freed 3.4&nbsp;GB hold 188 more experts of the main model (132 instead of 127 per layer). When a draft needs an expert that is not in RAM, the GPU waits until it has been read and its checksum matched; none is left out, so the output has the same bits. In the test below that happened 265 times, for 3.6&nbsp;ms on average. Three server starts at 2,200&nbsp;MHz, temperature 0:

  | Prompts | Off | On | Off again |
  | :--- | ---: | ---: | ---: |
  | Ten prose prompts, 200 tokens each | 18.83&nbsp;tok/s | 19.08&nbsp;tok/s | 18.81&nbsp;tok/s |
  | Six code prompts, 150 tokens each | 21.04&nbsp;tok/s | 21.60&nbsp;tok/s | 21.03&nbsp;tok/s |
  | Four structured prompts, 200 tokens each | 22.94&nbsp;tok/s | 23.38&nbsp;tok/s | not run |
  | Eight chats at once, 80 tokens each, one run | 29.34&nbsp;tok/s | 29.56&nbsp;tok/s | not run |

- **Drafting (one and two Sparks):** draft length follows the number of missing experts (`DS41_TP2_DYNAMIC_K`, `DS41_TP2_KNAPSACK_K`), and unlikely drafts are dropped before the first layer (`DS41_TP2_DEAD_ROWS_TAU`). After 15 steps without a draft, one step tries again, so that drafting cannot stay off by mistake. On two Sparks a single request with a temperature above 0 can draft up to eight tokens when its drafts hold (`DS41_TP2_C1_PLANNER_DEPTH=1`). Compared with five, that measured 0.5 to 2% faster for prose and code and 7 to 9% faster for structured text, with the same output. At temperature 0 structured text was 17% slower with it, so the limit stays at five there. On one Spark it made no difference and is off. With one active request, the engine can also drop the last drafts in the middle of a pass when the experts they need cost too many reads ("cold shield", `DS41_TP2_COLD_SHIELD=1`). The output stays the same. This is opt-in, because it did not make decoding faster.
- **Draft length for one request at temperature 0 (one and two Sparks, `DS41_STREAM_PRICES=1`, on):** the engine decides how many drafts to check from step times measured with one request. The older estimate made a further draft look too cheap. Measured at 2,200&nbsp;MHz with own prompts, 300 generated tokens each: ten prose prompts went from 17.7 to 17.9&nbsp;tok/s on one Spark (1.4%) and from 42.8 to 43.5&nbsp;tok/s on two (1.6%, average of two starts each). Code stayed at 17.6&nbsp;tok/s on one Spark. On two Sparks code was slower, by 0.3% and 1.8% in the two pairs of starts. Structured text gets the same drafts as before. The answers were identical. Requests with a temperature above 0 gained nothing, so they keep the older estimate, and so do several requests at once.
- **Longer copies (two Sparks, `DS41_C1_PLD_MAX_K=8`):** an answer that copies a long passage of the conversation takes up to eight tokens per step from it instead of five, as long as every token of the last copy held. This is for copied text only. One request, temperature 0: a source file with one name changed 88.5 → 102.7&nbsp;tok/s, a text quoted word for word 65.1 → 66.7&nbsp;tok/s, a list as JSON records unchanged (101.1 → 100.5&nbsp;tok/s). At temperature 1: 88.0 → 100.1, 67.5 → 70.2 and 107.3 → 107.2&nbsp;tok/s. Two runs each. The output is the same. On one Spark the file gained 4% and the JSON records lost 2%, so it is off there.
- **More memory for experts (one and two Sparks):**
  - The draft model uses the LM head of the main model instead of a copy of its own, which saves 562&nbsp;MiB on one Spark and 281&nbsp;MiB per Spark on two (`DS41_DSPARK_HEAD_G16`, `DS41_DSPARK_HEAD_BF16_REFINE`). Both are opt-in with three and four Sparks.
  - 1,968&nbsp;MiB of display memory outside Linux RAM on a Spark without a desktop session (`DS41_GB10_DISPLAY_CARVEOUT=1`). Without it the engine starts as usual.
  - The work buffers of prefill are only as large as one or two Sparks need (`DS41_SCRATCH_FIT=1`, on), and the memory that this frees holds more experts. On one Spark the buffers are 1,008&nbsp;MiB smaller with 16K chunks, and about 70 more experts stay in memory, also while a prompt is read. Same output bits.
  - Vision weights are loaded when an image arrives and dropped after 60&nbsp;s (`DS41_TP2_VISION_OFFLOAD=1`, `DS41_VISION_IDLE_UNLOAD_SEC`).
  - `embed.weight` stays on the SSD with 16,384 rows in RAM, which frees 1,102.5&nbsp;MiB (`DS41_OFFLOAD_EMBED`, on with one Spark, opt-in with two).
- **Tools:** `scripts/fleet-doctor.py` checks a node and its pack before a start, `scripts/memguard.sh` is a memory watchdog for use without the launcher, and `scripts/seccomp-io-uring.json` allows `io_uring` in a Docker container.
- **Tests:** `make test-tp1` and `make test-tp2` run the host tests of the new modes. `make test-tp2-shard-oracle-gpu`, `make test-tp2-prefill-waves-gpu`, `make test-tp2-early-promote-gpu` and `make test-offload-router-pred-gpu` run on one Spark without a pack.

### Fixes (any number of Sparks)

v0.18.1 already has some of these fixes: wrong prompt `logprobs` (#63), memory that arrives too slowly, failed allocations, cached prompts after damaged numbers, and the log of the server.

- **Pauses during decode when `DS41_PEERS` is a Wi-Fi network (two to four Sparks):** every 10&nbsp;s rank 0 asked the other ranks over TCP whether their memory runs low, and the step waited for the answers. A lost packet cost 0.3 to 1.4&nbsp;s. While a request runs, the question now goes over the cables. v0.18.0 and v0.18.1 have the same pauses.
- **Wrong prompt `logprobs` from 129 to 192 tokens (issue [#63](https://github.com/knapcio/ds41-fast/issues/63), reported by `@FedotCompot`):** `/v1/completions` with `echo` and `logprobs` returned wrong values that changed from call to call when a prompt, or the last chunk of a longer one, had 129 to 192 tokens. Two GPU streams raced for the compressed KV. Prompts up to 192 tokens are now scored with the prompt kernels, so the values no longer jump between 192 and 193 tokens; those for up to 128 tokens change slightly. Generated answers were not affected.
- **Memory that arrives too slowly:** when free memory is cut into small pieces, Linux needs up to several seconds for each page that the context memory asks for. On three and four Sparks, one that needs more than 15&nbsp;s in total would miss the deadline of that step, and the whole cluster would have to be restarted (found by reading the code, not reproduced). Now a Spark asks for no more pages after 5&nbsp;s, and the server tries once more, only for what the request needs. Other requests wait during the two tries, about 10&nbsp;s and at worst about 17 to 20&nbsp;s (calculated, with the slowest page seen so far, 3.7&nbsp;s). If the second try fails too, the context memory does not grow for 30&nbsp;s. A request that does not fit then gets HTTP 503 (529 on `/v1/messages`) with the text to try again in a minute, and the server goes on. An image on one or two Sparks can need the two tries twice. A single page that takes much longer than 3.7&nbsp;s can still miss the deadline. Tested with a forced shortage and shorter time limits than in the release: on one Spark (2&nbsp;s) one 256K prompt got its memory with the second try, and another one was served after idle conversations were dropped. On two Sparks (0.06&nbsp;s) one of six 256K prompts sent at the same time was served and five got the 503, while the answer beside them kept its text and paused for 1.0&nbsp;s at most. [Long pauses](docs/running.md#long-pauses) has the details.
- **Failed allocations and thread starts:** when the system had no memory or no thread left, three places of the Engram code kept half of their work, and the process could end later at another place. They now undo it and pass the error to their caller.
- **`/v1/messages`:** if a client disconnects while the engine has not accepted its request yet, the request is dropped, as on `/v1/chat/completions`. Before, its prompt could still be computed.
- The server now appends to its log. Before, it could write over the `WATCHDOG_KILL` line, which says that the watchdog stopped the server because memory ran low.
- **Clearer logs and smaller fixes (reported by Christopher Owen):** every rank says when it goes on without packed matrices, without the drafter's INT8 head or graph, or without a cuBLASLt plan. A request whose numbers turn out to be damaged also drops the cached prompts that share memory with its source. A conversation that cannot fit on the SSD no longer evicts the others first. `DS41_PEERS`, `DS41_SPARKNET_SINGLE_LANE_MAX_BYTES` and the names in `DS41_SPARKNET_MAP` are read strictly.
- **Front end (found and reported by Christopher Owen):** numbers and tools in a prompt are written exactly as DeepSeek's own encoder writes them, also floats halfway between two shortest texts and `tools` in a developer message. A `tool_choice` object without `type` now works. `tool_choice` `none` and a named tool also apply to the tools that system and developer messages declare. `/metrics` counts refused checkpoints of prompts with images as `reason="other"`. The server refuses to start without `--tokenizer`; `--allow-scaffold` allows that only with a test engine.
- **Start of the cluster (two to four Sparks, found and reported by Christopher Owen / `@christopherowen`):**
  - A foreign or silent connection to a port of `DS41_PEERS` no longer blocks or breaks the start. The port stays open until the right rank has greeted, and every wait has a limit and says in the log which rank it is waiting for. The limit behind the RDMA links follows `DS41_RDMA_SETUP_TIMEOUT_MS`. A rank that is lost while the ranks compare their settings ends the start on the others too. A port of rank 0 that leaves no room for the ports above it is refused.
  - All ranks use the smallest prompt chunk that fits any of them. Before, each one chose its size from its own free memory, and the start failed if two differed.
  - A rank pack with other weights than those of the other ranks is refused, also where only the weights differ that every rank keeps whole. So is a pack made with other packer options, such as `--replicate-shared` on one rank only. Packs from packers before v0.7.0 count as equal to new ones when their weights are the same.

### Diagnostics

- **Issue [#61](https://github.com/knapcio/ds41-fast/issues/61), reported by `@zhengzhanpeng`:** the cause is not found. v0.19.0 only improves the diagnostics: when the ring is poisoned, every rank logs the first fault, its code, and the number of the last ring operation that its GPU had signalled. `DS41_PREFILL_PAIRED_32K_W1W3=0` turns the paired path off.

### Known limits (v0.19.0)

- **One and two Sparks:** speed depends on the SSD and on the text. After a change of topic, decoding is slower for a while.
- **One Spark:** several prompts of 11K to 16K tokens that arrive together are slow if each continues from a cached beginning, for example the same long system prompt. Such prompts cannot share their reads from the SSD, so they run one after the other.
- **Little free memory:** when Linux has no free memory pages of 2&nbsp;MiB left and a request needs more context memory, the server tries twice to get it. Other answers wait meanwhile, about 10&nbsp;s and at worst about 17 to 20&nbsp;s (calculated), and an image on one or two Sparks can need this twice. A client that disconnects is noticed only afterwards. If both tries fail, the context memory does not grow for 30&nbsp;s, and a request that does not fit gets HTTP 503 (529 on `/v1/messages`) with the text to try again in a minute. This is unlikely on three and four Sparks, which have much more free memory.
- **Two Sparks, a drive that fails:** the request in progress ends with an error, and the server refuses new ones until you restart the cluster ([what to do](docs/running.md#after-an-error-that-stops-the-engine)).
- **Engram files:** if you swap an Engram file for another one of the same size and the pack has no `engram_manifest.json`, the start does not notice it. Keep the manifest with the pack.
- **Vision weights** are not part of the comparison of packs at the start. If the packs of two Sparks differ only there, the start does not notice it. Pack once and copy each Spark its share.
- **`DS41_NVME_KV` (off by default):** when a request turns out to have damaged numbers, its cached prompts in memory are dropped, but a copy that is already on the SSD is not. `python3 scripts/nvme_kv_ctl.py wipe` on every Spark removes all stored conversations.
- **`logprobs` in the chat API:** `/v1/chat/completions` ignores this field without saying so. `/v1/completions` with `echo` and `logprobs` returns the values of the prompt.

[TP=1](docs/tp1.md#limits) and [TP=2](docs/tp2.md#limits) list the other limits of one and two Sparks.

## v0.18.0 — 2026-12-23

Promotes five Wave-9 switchless-ring performance features to built-in defaults ON (`0-ULP` bit-identical, each independently overridable with `=0`), raising **TP=4 Switchless Ring** to **SparkIndex 2.3 = `95.5` (`#1 Unchanged` / `#2 Overall`, `194.77 tok/s` structured `#1 Overall`, `0` `packet_seq_err`, no switch)**. Adds simultaneous stock + Weightless GLP dual-model serving (`--glp-dual-model` / `DS41_GLP_DUAL_MODEL`, #59), eliminates active-decode KV VMM stalls and isolates `HostWorkerPool`, and resolves all 20+ open formal-verification audit issues `#14–#34`.

**Upgrading from v0.17.0:** no repacking for three- or four-Spark packs. Update `ds41-serve` and `libds41_fast.so` together on all nodes; startup digests reflect the newly default-on prefill features (set `=0` on all ranks to roll back any promoted switch).

### Verified TP=4 Switchless Ring Results (four NVIDIA DGX Sparks, pure `v0.18.0` built-in defaults, CUDA 13.5.79 + `sparknet v0.8.0`, wired 200G control plane, Vision ON, `0-ULP` lossless, `0 0 0 0` HCA `packet_seq_err`)

- **SparkModelBench (official 7/7 lanes, UNCAPPED stock clocks, `--effort low`, commit `7e5b724`):** **SparkIndex 2.3 = `95.5`** (`95.4933`) — **`#1 Unchanged`** (`as_shipped` native lossless; `+2.2` over #2 unchanged, `+4.4` over `christopherowen/spark-ds41f`), **`#2 Overall`** (ahead of lossy `Ocean's 14` `95.1`, within `0.7` of lossy `Bonelli W5 Speed` `96.2`, with no switch).
  - **Quality:** `11/12` tasks passed (`statement-redact` hits model output token cap — exact reference parity; `15/15` decode gates).
  - **Fidelity / Prompt NLL:** **`20.0/20.0`** (`NLL = 0.87145`, short `1.29618` / long 32K `0.55353`, `0` non-finite).
  - **2-hop needles (16K–128K):** **`24/24`** (`100.00%`) in **`47.32 s`** (`47.80 s` capped).
  - **Decode (median):** `142.83` Code (peak `145.7`) / `88.32` Prose (peak `104.8`) / **`194.77 tok/s`** Structured (peak `198.2`, **`#1 Overall`**).
  - **Concurrency (aggregate):** `106.81` (C=1) / `137.66` (C=2) / `213.50` (C=4) / **`311.85 tok/s`** (C=8, peak `316.6`).
  - **Staggered C4:** **`13.41 s`** median wall (R2 **`12.99 s`**), longest visible gap **`1.18 s`** across every round (zero jitter).
  - **Cold prefill & warm replay:** `12,406` (`0.004 s` replay, 8K) / `16,909` (`0.006 s`, 32K) / `17,601` (`0.007 s`, 64K) / `17,571` (`0.010 s`, 131K) / `17,508 tok/s` (`0.014 s` / `19.15M tok/s`, 262K).
- **2,200 MHz Capped Baseline (6-lane SparkModelBench, pure `v0.18.0` built-in defaults, `0 0 0 0` `packet_seq_err`):**
  - **Decode (median):** `142.21` Code / `87.55` Prose / `193.58 tok/s` Structured.
  - **Concurrency (aggregate):** `106.31` (C=1) / `134.61` (C=2) / `210.20` (C=4) / `292.97 tok/s` (C=8).
  - **Staggered C4:** `13.74 s` median wall (R3 `13.70 s`, max gap `1.18 s`).
  - **Cold prefill & warm replay:** `12,358` (`0.004 s`, 8K) / `16,717` (`0.005 s`, 32K) / `17,412` (`0.006 s`, 64K) / `17,630` (`0.007 s`, 131K) / `17,159 tok/s` (`0.010 s` / `22.45M tok/s`, 262K).
  - **Fidelity, Needles & Parity:** `NLL = 0.87145` (`0` non-finite), `24/24` needles (`47.80 s`), `0-ULP` parity (`9cff7ab961814552`, `3a103c873a605bad`), Vision smoke PASS.

### Highlights & Changes (v0.18.0)

- **Promoted Wave-9 built-in defaults (all `0-ULP` bit-identical and overridable with `=0`):**
  - `DS41_W2_DECOUPLED_TX_UNIFIED=1`: extends stream-side decoupled W2 Direct-MR TX to Mode 1 (`7K–8K`) and SingleBatch / Cyclic-4 CED (`4K`, `L20–L35`).
  - `DS41_ENGRAM_P32K_DOUBLE_BUF=1`: double-buffered eager Chunk-1 Engram prefetch in Paired 32K (~49.5 MiB/rank raw pinned host RAM; hides `C1_L1` and `C1_L14` NVMe stalls behind L0..L13).
  - `DS41_ENGRAM_QUEUE_LOOKAHEAD=1` (TP=3 and TP=4; `0` for `world < 3`): prefetches Engram rows for the first chunk of the next queued prompt during the current prompt's final chunk.
  - `DS41_PREFILL_MULTI_PAIR_CMD=1`: sends long-prompt token IDs once across Paired-32K runs so subsequent pairs fit in one ~100-byte RDMA control slot.
  - `DS41_MOE_REDASYNC_FAST_M8=3` (`1` = W1/W3, `2` = W2, `3` = both): enables the C1 fast `m_cnt <= 8` tile path inside 9–64-row RedAsync routed MoE kernels.
  - `DS41_RING4_WORMHOLE_PAIRED_RS` remains opt-in (`0`).
- **Simultaneous stock + Weightless GLP serving (#59, requested by `@pedrib`, inspired by `@christopherowen`'s `spark-ds41f`):** opt-in `--glp-dual-model` / `--glp-model-name` (`DS41_GLP_DUAL_MODEL` / `DS41_GLP_MODEL_NAME`) serves both `deepseek-v4.1-flash-1214` (`0-ULP` stock) and `deepseek-v4.1-flash-1214-weightless` (GLP-steered) from one engine instance with strict prefix/NVMe KV cache namespace isolation and dual-keyed CUDA Graphs ([glp.md](docs/glp.md#serving-stock-and-weightless-glp-simultaneously---glp-dual-model)).
- **Formal-verification audit hardening (`#14–#34`, reported by Christopher Owen / `@christopherowen` via `spark-ds41f-rattle`):** fixed all 20+ open audit issues across CUDA shared-memory warp races, alignment and numerical guards (`#14`, `#23–#25`, `#28–#29`), NVMe KV crash-recovery/sweep/restore durability (`#15–#19`, `#34`), RDMA setup timeout and atomic CAS fault-latching (`#20–#21`), `io_uring` async cancel safety (`#22`), tokenizer byte-unicode fallback and DSML tool-call truncation (`#26–#27`, `#30`), and `stb_image` DoS/OOB/UB hardening (`#31–#33`).
- **Active-decode latency, stability & wired 200G control plane:** defers KV VMM slab unmap while decode is active, isolates `HostWorkerPool` concurrency, lowers Engram NVMe APST keepalive to 7 ms, and documents routing `DS41_PEERS` over the wired 200G ConnectX-7 mesh in [switchless-ring.md](docs/switchless-ring.md#wired-200g-control-plane-ds41_peers) to eliminate Wi-Fi control stalls.

## v0.17.0 — 2026-12-23

Fully qualified **TP=4 Switchless Ring** (`sparknet v0.8.0`, **SparkIndex 2.3 = 94.6, `#1 Native`** uncapped; capped 128K prefill within `0.21%` of TP=4 Switched and `C=64` beating switched at `553.2 tok/s`), universal compact RDMA prefill control bursts (`DS41_ROCE_PREFILL_CTRL=1`), `wo_a` single-pass decode dispatch for 49–64 rows, `3 ms` adaptive idle-engine burst slide, **43 genuinely dead `__global__` CUDA kernels removed** (`-4,639` lines, 100% identical SASS on every remaining kernel), plus pre-release audit fixes and opt-in Wave-8 TP=3 features ready for live TP=3 qualification.

**Upgrading from v0.16.0:** no repacking for three- or four-Spark packs. Update `ds41-serve` and `libds41_fast.so` together on all nodes; on `ring4`, build all four nodes against the same `sparknet` release (`v0.8.0` recommended).

### Verified TP=4 Switchless Ring Results (four NVIDIA DGX Sparks, pure built-in defaults, zero `DS41_RING4_*` overrides, CUDA 13.5.79 + `sparknet v0.8.0`, Vision ON, `20.97M` elastic KV, `8 GiB` Engram cache, `0` `packet_seq_err` across 16 HCAs)

- **SparkModelBench (official 7/7 lanes, UNCAPPED, `--effort low`, suite `b1bb59a4f9a0`):** **SparkIndex 2.3 = `94.6` (`#1 Native`)**
  - **Quality:** `11/12` tasks passed (`15/15` decode gates).
  - **Prompt NLL:** `1.29618` (short) / `0.55353` (32K), `0` non-finite (`20.0/20.0` fidelity, `0.00000` diff vs TP=4 Switched).
  - **2-hop needles (16K–128K):** `24/24` (100%) in `63.82 s` (`52.40 s` capped).
  - **Decode (median):** `141.1` Code / `86.3` Prose / `188.2 tok/s` Structured (`136.4` / `85.2` / `184.6` capped at 2,200 MHz).
  - **Concurrency:** `103.2` (C=1) / `140.1` (C=2) / `207.6` (C=4) / **`304.2 tok/s`** (`308.4` peak, C=8; `296.6` capped).
  - **Staggered C4:** **`13.66 s`** median wall (`1.30–1.34 s` gap; `13.83 s` capped).
  - **Cold prefill:** `11,861` (8K) / `16,526` (32K) / `16,848` (64K) / `17,272` (128K) / `16,717 tok/s` (256K) uncapped; **`11,530` / `17,096` / `17,810` / `17,948` (`0.21%` from switched) / `17,094 tok/s`** capped at 2,200 MHz; warm replay `0.004–0.020 s` (`396.6×`).
- **`sparkDash` (capped 2,200 MHz, pure defaults):** concurrent decode `215.3` (C=8) / `296.0` (C=16) / `403.9` (C=32) / **`553.2 tok/s`** (C=64, beating TP=4 Switched `547.5`); cold prefill (net) `11,727` (4K) / `15,508` (8K) / `16,591` (16K) / `18,018` (32K) / **`18,553`** (64K) / **`18,025`** (128K) / `17,850 tok/s` (256K).
- **`speedbench` quick (capped 2,200 MHz, `30/30` valid, `2/2` sentinels identical):** **`107.5 tok/s`** geomean (`103.8` median, **`115.0 ms`** TTFT — agentic `123.7`, structured `123.1`, code `121.1`, longctx `106.3`, prose `93.9`, multilingual `90.8`).
- **`RealMark` quick (capped 2,200 MHz, 1 lane, 3 tasks, 77K ctx, thinking off):** **`1,779.0 · 98.1% (A)`** (`3/3` in `37.30 s`, `88.8 tok/s` decode, `12,430 tok/s` prefill, `0%` think leak).
- **Vision (`5 × 1400×1400` PNG, default `DS41_RING4_VISION_ROCE=1`):** `2.95–3.23 s` (`2.37×` faster than `6.98 s` TCP, `0-ULP` bit-identical).

### Highlights & Changes (v0.17.0)

- **Dead CUDA kernel cleanup (`692 → 649` `__global__` kernels, `-4,639` lines across 16 files):** removed 43 unreferenced historical kernels after full call-graph verification; every remaining engine, runtime and vision kernel verified `100%` identical in compiled SASS, register count and shared memory.
- **Pre-release code review fixes (0 P0, 0 P1, 3 P2 resolved):** isolated `ring4` from local async vision staging when global `DS41_VISION_ROCE_BCAST=1` is set; prevented `BurstWindow::observe` from reopening expired burst deadlines in `front/src/main.rs`; strengthened compile-time check `SPARKNET_ROCE_MESH_CTRL_SLOTS >= kRdmaCtrlRingSlots`; eagerly loaded paired-RS kernels in `tests/test_ring4_paired_rs_gpu.cu` so the 4-rank-on-1-GPU test passes cleanly under `CUDA_MODULE_LOADING=LAZY` (`12/12 PASS`).
- **Three nodes, two opt-in transfers over the direct cables** (both default to `0`, are bit-identical in host tests, and are scheduled for live TP=3 qualification in v0.18). Other node counts ignore them.
  - `DS41_TP3_MOE_2WAVE_AR=1` (new): the MoE all-reduce of decode passes with 17 to 64 rows starts to send the first 3,840 columns while W2 still computes the rest. The sum stays `(r0 + r1) + r2` in FP32.
  - `DS41_TP3_VISION_ROCE=1` (new): image features go from rank 0 to ranks 1 and 2 over RoCE instead of the management network.
- **Switchless four-node ring (`ring4`) — live-verified and promoted to default ON (`0-ULP` bit-identical across text and 5-image vision, `0` `packet_seq_err` across 16 HCAs):**
  - **Prefill all-gather on `ring4`:** `DS41_RING4_AG_MIN_BYTES=131072` (default on `ring4`) and `DS41_RING4_AG_ARRIVAL_UNPACK=1` (default on `ring4`) give prefill byte all-gathers above 128 KiB the relay-free two-way ring and unpack opposite-rank rows first. `DS41_RING4_AG_WAVE_KB` remains opt-in `0` (`2048` regressed 128K/256K by 1.2–1.7%). Ignored with three nodes or behind a switch ([switchless-ring.md](docs/switchless-ring.md#prefill-all-gather-tuning-default-on-on-ring4)).
  - **Paired prefill reduce-scatter (`DS41_RING4_PAIRED_RS`, default `1` on `ring4`):** exchanges raw FP32 operands with `rank^1`, forms `((r0 + r1) + (r2 + r3))` pair sums on GPU, and exchanges FP32 pair sums with `rank^3` — zero opposite-rank relay traffic (`+6.4%` at 128K and `+8.5%` at 256K prefill on top of `DS41_ROCE_PREFILL_CTRL=1`, `0-ULP` bit-identical). Ignored on switched or three-node clusters ([switchless-ring.md](docs/switchless-ring.md#paired-reduce-scatter-ds41_ring4_paired_rs1-default-on-on-ring4)).
  - **Startup & RDMA control hardening:** nodes built against different `sparknet` releases (`v0.8.0` and `v0.9.4` have connection records of 272 and 328 bytes) fail closed with both sizes named (60 s deadline); if the RDMA control channel fails after startup, the session stops cleanly instead of falling back to TCP out of order.
  - **Split Vision RoCE broadcast (`DS41_RING4_VISION_ROCE`, default `1` on `ring4`):** sends image features over RoCE in both directions (`6.984 s → 2.946 s` for five 1400×1400 PNGs on a 4-Spark cable ring, 2.37× faster, `0-ULP` bit-identical).
  - **Relay-free BF16 all-gather & sparse SWA (both default ON on `ring4`, ignored elsewhere):** `DS41_RING4_BF16_AG_MIN_BYTES=65536` (`4S → 3S` per rank, `C=64` jumped `529.9 → 551.5 tok/s`) and `DS41_RING4_SPARSE_SWA=1` (`1,081,344 → 405,504` bytes per SWA boundary exchange). See [switchless-ring.md](docs/switchless-ring.md#relay-free-bf16-all-gather-and-sparse-swa-default-on-on-ring4).
- **Compact RDMA prefill control bursts (`DS41_ROCE_PREFILL_CTRL`, default `1` across all multi-node topologies):** packs uniform prompt chunks (up to 197 KB with lookahead instead of 1.25 MB) and sends them over the RDMA control channel (`~0.037 ms` vs `53–161 ms` over Wi-Fi management TCP; `+11.8%` at 128K prefill on a 4-Spark ring over Wi-Fi management). Bit-identical; set `0` on all nodes to disable.
- **`wo_a` reads its weights once at 49 to 64 decode rows (`DS41_DECODE_M64_FAST` bit `2`, default ON):** the runtime now routes 49–64 decode rows to the single-pass kernel on both three and four nodes. GB10-verified (`make test-woa-dispatch-gpu`, `672/672` byte-identical across TP=3 and TP=4): **`-0.27 ms/step` (`-15.4%`)** on TP=4 (`1.750 → 1.481 ms`) and **`-0.18 ms/step`** on TP=3 (`2.343 → 2.167 ms`). `DS41_DECODE_M64_FAST=0` or a value without bit `2` keeps the old kernel.
- **Earlier start of the router and shared expert at 17 to 32 rows (`DS41_ROUTER_SHARED_M32_PDL`, new, opt-in, default `0`):** a sum of `1` = dependent launch of their common kernel, `2` = of the top-6 and CSR kernel behind it, `4` = on four nodes the attention epilogue lets it start early. GB10-verified (`make bench-tp3-router-shared-gpu`, `0` bits differ), saves only `0.80–0.93 µs/layer` (below the 5 µs/layer promotion bar, so kept default `0`).
- **Ring of four, review follow-up:** the cluster mesh reads the ring's opt-in settings once and every user takes that copy, so the startup agreement and the transfers cannot differ. The GPU test of `DS41_RING4_PAIRED_RS` compares raw bits against the normal path, also for NaN payloads. New host tests cover an RDMA control channel that fails after startup: neither prompt chunks nor image features may fall back to TCP.
- **Tokens of a long prompt sent once (`DS41_PREFILL_MULTI_PAIR_CMD`, new, opt-in, default `0`):** the first 32K pair of a prompt brings the token ids of the pairs after it, up to 1 MiB per command. Each later pair is then a command of about 100 bytes in one RDMA control slot instead of 1.1 to 1.25 MB over TCP. The other ranks rebuild the same rows and lookahead. Rank 0 still starts each pair on its own. Set it on all nodes. With `0`, wire format and startup digest are those of v0.16.0. Host-tested with simulated links; not yet run or timed on a cluster.
- **`DS41_PREFILL_PAIR_TIMES=1`** (new, measurement only, default `0`): logs per 32K pair how long the GPU waited before it and how long it ran.
- **Requests that arrive together start together more often:** on an idle engine, each request after the first now holds the start for 3 ms from its arrival instead of 1 ms, within the first 8 ms and never beyond `DS41_DRIVER_BURST_CAP_US`. A single request waits no longer than before.
- **Docs:** how to map the KV pool for four 128K prompts at boot (`DS41_KV_VMM_INIT_SLABS`, `DS41_KV_VMM_MIN_SLABS`), see [tuning.md](docs/tuning.md).

## v0.16.0 — 2026-12-23

Native, fully qualified **TP=3 Switchless Ring** (`--world-size 3`, **SparkIndex 2.3 = 85.2**, 80% of TP=4 throughput on 75% of hardware), **3.55× faster tensor-core ViT attention** on by default across all topologies, raised per-request Vision cap (`32` images / `16,384` image tokens), unified `cluster_start.sh` / `cluster_stop.sh` launcher, plus all 12 formal-audit stability & memory-ordering fixes reported by Christopher Owen and pre-release review fixes.

**Upgrading from v0.15.0:** no repacking for four-Spark packs; three-Spark clusters require a TP=3 pack (`WORLD=3`). Startup protocol revision is now **21**, so update `ds41-serve` and `libds41_fast.so` together on all nodes.

All results below were verified on three NVIDIA DGX Sparks in a switchless 200G RoCE ring with pure built-in defaults (CUDA 13.5.79, `libcublasLt` 13.11.0.59, zero `DS41_ENV` overrides, GLP off, Vision on, 8.4M elastic KV pool, GPU clock capped at 2,200 MHz):
- **SparkModelBench (all 7 lanes, `--effort low`, suite `f69e4fda7cc9`):** **SparkIndex 2.3 = `85.2`**
  - **Quality:** `11/12` tasks passed (`15/15` decode gates).
  - **Prompt NLL:** `1.29592` (short, `+0.0004` vs reference) / `0.55450` (32K), `0` non-finite (`20.0/20.0` fidelity).
  - **2-hop needles (16K–128K):** `24/24` (100%) in `64.29 s`.
  - **Decode (median):** `105.7 tok/s` Code / `65.3 tok/s` Prose / `142.3 tok/s` Structured.
  - **Concurrency:** `80.1` (C=1) / `111.5` (C=2) / `165.7` (C=4) / `226.4 tok/s` (C=8).
  - **Staggered C4:** `17.66 s` median wall (`1.60–1.69 s` max gap, `4/4` full streams).
  - **Cold prefill:** `10,217` (8K) / `12,671` (32K) / `13,512` (64K) / `13,514` (128K) / `13,398 tok/s` (256K); warm replay `0.004–0.010 s` (`646.5×` speedup).
- **`sparkDash` (pure defaults):** concurrent decode `163.3` (C=8) / `228.6` (C=16) / `315.5` (C=32) / **`437.2 tok/s`** (C=64); cold prefill `10,754` (4K) / `12,978` (8K) / `13,134` (16K) / `13,726` (32K) / `13,944` (64K) / **`14,094`** (128K) / `13,612 tok/s` (256K).
- **`speedbench` quick (`30/30` valid, `2/2` sentinels identical):** **`80.7 tok/s`** geomean (`80.3` median, **`147.5 ms`** median TTFT — agentic `96.0`, code `91.9`, structured `88.0`, longctx `82.2`, multilingual `69.1`, prose `68.7`).
- **`RealMark` quick (1 lane, 3 tasks, 21K ctx, thinking off):** **`1,641.3 · 98.5% (A)`** (`3/3` in `42.64 s`, `78.9 tok/s` decode, `8,743 tok/s` prefill, `0%` think leak).
- **Vision:** tensor-core ViT attention (`DS41_VISION_VIT_MMA=1` default) cuts cold 1400×1400 encode `9.48 s → 2.67 s` (`3.55×`); 5-image `1400×1400` (`5,021` prompt tokens) passes in `7.15 s`.

### Highlights & Audit Fixes

- **Twelve stability & memory-ordering fixes (audit by Christopher Owen):**
  - Replaced plain `atomicAdd` last-arrival checks with GPU-scope release/acquire `ds41::prim::last_arrival_gpu` (`atom.acq_rel.gpu.global.add.u32`) across all 18 cross-CTA handoff sites and added `__syncwarp(0xFFFFFFFFu)` before credit returns on all 5 send-credit paths in `ds41_gpu_direct_ring.hpp`.
  - Fixed multi-source KV rollback in `rollback_compressed_capacity` (and check `cudaMemsetAsync` before recycling pages), prefix continuation half-split `(c + rest + 1) / 2`, prefill deadline slicing L14→L13 step-back, startup `DS41_PREFILL_CHUNK` clamp hint, and control-wire bounds validation (including flattened draft-logit row bounds and poisoned teardown without TCP fallback).
- **Promoted Wave 7 winners to built-in defaults (all live-verified 0-ULP / lossless):** `DS41_PREFILL_FA_FAST_START=3`, `DS41_TP3_CYCLIC3_CED=1`, `DS41_TP3_ROUTER_RANK2=2`, `DS41_VISION_VIT_MMA=1`, `DS41_FIRST_TOKEN_FIRST=1`.
- **Vision per-request cap raised:** `kVisionMaxImagesPerReq` `16 → 32` and `kVisionMaxTokensPerReq` `4096 → 16384` (matching `kVisionRoceMaxRows`, `160 MiB` BF16 within the `256 MiB` VL slab cap).

### Detailed Engineering Notes (v0.16.0)

- **Cached prompts answer sooner (`DS41_FIRST_TOKEN_FIRST`, new, default `1`, any node count):** a fully cached prompt runs no layer, yet its first token waited for work that grew with the prompt. On a Mac, 262,144 tokens took 13 to 19&nbsp;ms in the draft state on rank 0 and 13&nbsp;ms in the HTTP server. The draft state now learns the prompt after the first token has left, and the server reads token-ID prompts without one allocation per token. Drafts and output are the same, and the startup agreement is unchanged. Not timed on the nodes yet; `0` restores the old order on rank 0.
- **Fixes for three opt-in switches:** `DS41_SYNC_BATCH_PREFIX_SAMPLE=1` sent every cached prompt's command over TCP on the management network instead of RDMA, could fail a valid cached prompt because of a numerical fault behind its end, and read two settings from the environment instead of the values fixed at startup. `DS41_SYNC_ASYNC_CKPT=1` allocated its staging memory during the first request, where a failure stopped the cluster; it is now reserved at startup. `DS41_SYNC_OVERLAP_AUTOSEED=1` is now part of the startup agreement. All three stay off by default.
- **Prefill faults on `sparknet` rings fixed (#54):** since v0.12.0, commands of 4,081 to 327,664 bytes went to the control channel of `sparknet`, which takes 4,080 at most. Rank 0 then shut the mesh down, for example when the last chunk of a prompt had 113 to 9,101 tokens. These commands now go over TCP, in order with the RDMA ones, as before v0.12.0. A control command that cannot be sent is logged with its type, size, peer and path, and the teardown message no longer blames the GPU when the transport failed. Tested in the host suite, not yet on a `sparknet` ring. The RDMA path of clusters without `sparknet` is unchanged.
- **Cold 16K prompts on three nodes are not sliced half way:** `DS41_PREFILL_SLICE_GRACE_MS` is `1900` with three nodes instead of `1500`, because a cold 16,384-token prompt takes 1.4 to 1.6 s there. Prompts of 32K and more are still sliced. Four nodes keep `1500`.
- **Prompts of about the same length can go in order of arrival (`DS41_PREFILL_SRTF_TIE_ROWS`, new, opt-in, default `0`):** the shortest prompt goes first, also when it is only one token shorter. In the staggered four-stream test on three nodes the fourth prompt has one token less than the third, so the third waited 4.6 to 5.1 s. With `1024` it goes first. Simulated: the longest time to first token falls from 4.9 to 3.9 s, with the same mean and total time. Not measured on nodes yet.
- **A limit for the pause of running streams (`DS41_PREFILL_SLICE_MAX_GAP_MS`, new, opt-in, default `0`):** a 16K prompt is prefilled in one piece, and the other streams stand still for 1.1 s on four nodes and 1.7 s on three. With a limit, such a prompt is cut into as few equal pieces as needed. Simulated for four staggered prompts: three nodes with `1100` pause for 1.0 instead of 1.8 s, four nodes with `700` for 0.6 instead of 1.15 s, and the round takes 0.06 s longer. Not measured on nodes yet. While both variables are `0`, which `test_staggered_c4_host` checks against the old rules, the schedule is the one of before.
- **Layer-20 checkpoints on three nodes (`DS41_L20_CKPT=1`, still opt-in):** the stored rows now follow the row split of three ranks, whose shares are even and not a plain third, and the resume reads three ranks. It was refused with three ranks before. The host tests run for both node counts, but it has not run on a GPU with three ranks yet. Four nodes keep the same layout.
- **`DS41_PREFIX_MICRO_CONT` can be turned on with three nodes:** it needed a kernel that only four nodes have and was therefore off there, even when set to `1`. Short follow-up turns then replay about 5K rows. An explicit `1` now works; without it three nodes stay as they were, and rank 0 logs that.
- **`tools/check_prefix_parity.py` (new):** sends prompts with edited endings and short follow-up turns to a running server and compares the answers after reuse with cold prefills. With `--compare-logs` it compares the `DS41_PREFIX_DIGEST=1` hashes of every rank.
- **Larger KV pool on three nodes:** the launcher and `cluster3.conf.example` set `DS41_KV_TOKENS=8388608` instead of `2097152`. The elastic KV pool uses memory only for tokens it holds and keeps `DS41_MIN_FREE_MIB` free, and the Engram cache keeps its `2048` MiB. With `DS41_KV_VMM=0`, set `2097152` again. Four nodes keep `20971520`.
- **Overlapped Engram reads for drafted tokens (`DS41_ENGRAM_DRAFT_PF_INFLIGHT`, `DS41_ENGRAM_DRAFT_PF_DEPTH`, new, opt-in, default `0`):** on three and four nodes the first keeps up to four layer-1 draft reads in flight, so a slow one no longer delays those behind it. The second reads ahead for up to eight drafted tokens per stream at 6 to 32 streams, where the limit was two or three. Output is identical. Neither has been timed yet.
- **Two opt-in kernel paths from the v0.16 branches:** `DS41_PREFILL_FA_FAST_START` (new, default `0`) lets prefill attention with CQSP-64 KV start before Q has arrived. `DS41_DECODE_EVICT_FIRST` (new, default `0`) gives the weights of decode steps of 49 to 64 rows an L2 hint. Both are bit-identical and not timed on a cluster. `make test-prefill-fa-faststart-gpu` and `make test-decode-evict-first-gpu` check them on one GB10.
- **Decode stage profile on any rank (`DS41_PROFILE_RANK`, new, default `0`):** `DS41_DECODE_STAGE_PROF=1` profiled rank 0 only. `1`, `2` or `3` picks another rank and `-1` all of them, and each line names its rank.
- **Experimental three-node ring (`--world-size 3`), off by default:** three Sparks with one direct cable between each pair, no switch. The packer writes uneven shards (24/24/16 heads, 43104/43104/43072 vocabulary rows), and the engine, loader, Engram gather and launcher accept three ranks. The engine refuses three ranks unless `DS41_ENABLE_TP3=1` is set on every rank; the launcher sets it. The first start on a live three-node ring was on 2026-12-22, and benchmarks are in progress. The fast paths below were merged after that start and have not run on three nodes yet. Four-node defaults are unchanged. See [tp3.md](docs/tp3.md).
- **Three nodes fail loudly instead of silently:** `DS41_VISION_TP=1` stops the start with an error that names the three-node mode, a MoE kernel launcher without a kernel for the expert width returns an error instead of launching nothing, and the log lists the features that stay off. That list, the switches in the code and the two refusals now come from one table (`include/ds41_tp_policy.hpp`), so the log also names what it left out before, such as the fast DSpark MoE, the fused mHC epilogue and the sharded indexer. Four nodes are unchanged.
- **Three nodes behind a switch (`DS41_TP3_SWITCHED=1`, new, default `0`):** a first three-node start needs no direct cables. Each node uses one QSFP port through the RoCE switch, with the addresses and the two devices of a four-node setup. Ranks with different cabling refuse each other in the first handshake. The direct ring stays the default for three nodes, and four nodes are unchanged. Not measured yet. See [tp3.md](docs/tp3.md#behind-a-switch).
- **GPU ring on three nodes:** the Direct-MR ring, CUDA graph capture of decode and draft steps, the GPU argmax merges, GPU block verification and the fused mHC epilogue now run with three ranks. A rank writes into a peer's slot only after the kernels that read the last content of that slot have finished. `DS41_DECODE_RSAG_MIN_BYTES` defaults to `524288` with three ranks (up to 25 rows go out in one hop); four ranks keep `65536`. `DS41_RING_DIRECT=0` goes back to the host collectives. `make test-ring3-gpu` runs three ranks on one GB10 without a network. Its first 11 checks pass there; the one for prefill reduce-scatters is newer and has not run on a GPU yet. Nothing is timed on three nodes yet.
- **Less waiting in the decode all-reduces of three nodes:** four changes, none timed on three nodes yet, and all of them keep the output bit-identical.
  - The attention all-reduce has its own limit for two rounds, `DS41_DECODE_RSAG_MIN_BYTES_ATTN` (new). It is `327680` (16 rows) with three nodes; the MoE all-reduce keeps `524288` (26 rows). Without the variable four nodes use `DS41_DECODE_RSAG_MIN_BYTES` for both, as before. The **startup protocol revision is now 21**, so update `ds41-serve` and `libds41_fast.so` on all nodes together.
  - `DS41_RING_WAIT_L2PF_AFTER_R1=1` (new, default `0`, three nodes only): the wait of a two-round MoE all-reduce starts its L2 prefetch after the first round, when the CPU no longer reads the operands from the same DRAM.
  - The MoE wait at 4 to 8 rows prefetches the tail of the next `wq_b` slice first and `wkv` last. `DS41_L2PF_W1_TAIL_MIN_M` (new, default `4`, any node count) sets the fewest rows for these extra spans. The order of four nodes is unchanged.
  - `wo_b` writes straight into the send buffer of the ring up to 64 rows instead of 32, which saves a copy kernel per layer. Four nodes keep 32; their larger outputs go out in waves.
- **Three-node host all-reduce runs on the worker pool and is profiled:** from 65,536 elements the send-buffer copies and the sum use up to eight pool threads instead of one, with the same `(r0 + r1) + r2` order. `DS41_PROFILE_STEP=1` now reports the three-node collectives too. Not measured on DGX Sparks yet.
- **Three-rank shards checked on one GPU (`make test-tp3-shard-oracle-gpu`, new):** runs the weight slices of all three ranks one after the other on one GB10, from synthetic weights or a real pack, and compares them with one rank: attention, shared and routed experts, LM head and sampled tokens. It also puts wrong rank-2 offsets in on purpose and must notice them. Builds with CUDA 13.0 and 13.5. In the first runs on two Sparks only the rounding error of the `wo_b` sum was above its limit, 1.37 times that of four ranks. That is normal for the uneven 24/24/16 split, and the limit is now 1.45.
- **Less attention work with 24 heads (ranks 0 and 1 of three nodes):** decode steps of 8 rows and more run two 16-head thread blocks per split, heads 0-15 and 8-23, instead of three with 8 heads, so each row loads its KV entries twice and not three times. The second block stores only heads 16-23. Prefill no longer computes heads 8-15 twice: the second launch covers heads 16-23 alone. `DS41_DECODE_ATTN_HEAD_SPLIT=8` brings the 8-head blocks back. The outputs are meant to be bit-identical; `make test-p17g-attn-swa-gpu` and `make test-tp3-shard-oracle-gpu` check that, but have not run on a GPU yet, and nothing is timed. The kernels of four nodes keep their machine code.
- **4-bit LM head on three nodes:** `DS41_LMHEAD_G16` now works with the uneven vocabulary shards (43,104, 43,104 and 43,072 tokens) and is on by default there, as on four nodes; `DS41_LMHEAD_G16=1` no longer stops the start. The scan and filter kernels take the row count of the shard as an argument, and the threshold merge reads three ranks and never the unwritten fourth. Passes of 65 to 192 rows run in parts as well (`DS41_DECODE_M192_FAST` bit `64`). The planes need 248.6 MB per node, and the INT8 table (221.2 MB) is not loaded. In graph decode the ranks exchange their thresholds over the GPU ring, as on four nodes; with `DS41_RING_DIRECT=0` each rank screens with its own. `DS41_DSPARK_HEAD_G16=1` still needs four nodes and stays inactive. `make test-tp3-lmhead-g16-gpu` checks scores and tokens against the BF16 head, but has not run on a GPU yet. The kernels of four nodes keep their machine code.
- **Fast decode kernels for the wider experts of three nodes:** each of three nodes holds 768 columns of an expert instead of 576. The size-sorted MoE kernels, their C1 variant with the overlapped second stage and the drafter's fast MoE chain now exist at that width and give the bits of the slower kernels they replace. QKV, Engram and drafter reads are split into the uneven shards of three nodes, and the MoE, `wo_b` and QKV kernels write straight into the send buffer of the GPU ring, as on four nodes. Both need the ring: with `DS41_RING_DIRECT=0` each node reads the full projections. `make test-tp3-width-gpu` (new) checks all of it bit for bit on one GB10. It builds with CUDA 13.0 but has not run on a GPU yet. The kernels of four nodes compile to the same machine code as before.
- **Expert-routing-aware draft trees on three nodes, and prices for them (`DS41_TP3_COST_SCALE=1`, new, default `0`):** a single sampled stream now plans its draft tree with the same planner as on four nodes. Its inputs do not depend on the number of nodes. The planner's step times were measured on four nodes; the new flag replaces them with an estimate for the larger three-node shards. Not timed on three nodes yet. Four nodes are unchanged.
- **More drafts for the request that finishes last (`DS41_BUDGET_FINISH_WEIGHT`, new, `1` on three nodes, `0` on four):** at 2 or more streams the profiled verify budget counted every token the same, so the slowest request of a round often ran alone at the end. Now tokens count more the longer their request still has to run. Simulated from recorded drafts, for equal jobs that start together: 0.5–2.6% more throughput, while the average request finishes slightly later. Not timed on nodes yet. With `0` the plans are bit-identical to before, which `test_profiled_budget_host` checks against the old planner on 20,000 random batches.
- **Eight drafts for a single stream on three nodes (`DS41_C1_K8_UNLOCK_TP3`, new, default `1`):** `K=8` has been allowed since v0.11.1 but never ran at short context. It had to promise 5% more than `K=7` until its first run, and the built-in price of nine rows allows 1–2% at most. Three nodes now skip the 5% and use a lower price for the ninth row, taken from very few measured steps. Expected: up to 3% on structured output, up to 1% on code, nothing on prose. Not timed yet. Four nodes ignore the switch, and their plans and startup digest are unchanged.
- **Tiled prefill MoE kernels at the three-node expert width:** the W1/W3 kernels (P43A queue, pipelined kernel for paired and single chunks) and the W2 kernel P24A now also exist for 768 columns, from the same templates as the 576-column ones. `make test-tp3-prefill-moe-gpu` (new) compares both widths with the decode kernels, every output byte, on one GB10. It compiles with CUDA 13.0 but has not run on a GPU yet. Three nodes use these kernels for split prefill (next entry). Four nodes run the same machine code as before.
- **Sequence-parallel and split prefill on three nodes:** each rank keeps a third of the rows of a chunk (5462, 5462 and 5460 of 16,384), with CQSP-64 encoder attention and a split `wo_b`. Chunks above 8,192 rows run as two halves that overlap their compute with the wire (ping-pong), two chunks can run as a pair (paired 32K), and the W2 kernel writes straight into the send slot of the GPU ring, also with its send on a second stream (`DS41_W2_DECOUPLED_TX=2`, the default). Engram rows go only to the rank that needs them. Every rank logs `split prefill (ping-pong, paired 32K, decoupled W2): on` or `off`; it needs the GPU ring, and `DS41_SP_PREFILL=0` turns all of it off. The ring waits of prefill release the receive slot of the operation before, so long runs of band sends do not stop at the fourth one. Host tests and `make test-ring3-gpu` cover the exchanges. `scripts/cluster3.conf.example` now sets `DS41_PREFILL_CHUNK=16384` with `DS41_PF_SCRATCH=1`. Not run on three nodes yet. Four nodes are unchanged.
- **Images without a decode pause (`DS41_VISION_ASYNC=1`, new, opt-in, default `0`):** rank 0 encodes an image in slices of up to 40 ms between decode steps instead of inside the submit, where every stream waited about 8.4 s for a 1400×1400 image. `DS41_VISION_ASYNC_QUANTUM_MS` sets the slice. The cuts are ranges of attention query rows and change no bit. Same on three and four nodes; not with `DS41_VISION_TP=1` or `--shard-vision`. Off, nothing changes. Host-tested, not run on a GPU yet. See [vision.md](docs/vision.md#images-without-a-decode-pause-ds41_vision_async1).
- **Several images at once (`DS41_VISION_DP=1`, new, opt-in, default `0`):** on three or four nodes every node encodes whole images with the full ViT weights it already has, so a request with several images no longer encodes them one after the other on rank 0. Image `i` goes to rank `i % world_size`; a single image stays on rank 0. No extra weights, `211.3 MiB` workspace on ranks 1 and up, and no change at all while it is off. Tensor-parallel vision stays four-rank only, because 16 heads and the 2816 and 5120 MLP channels do not split by 3. Not measured on real nodes yet.
- **ViT attention on tensor cores (`DS41_VISION_VIT_MMA=1`, new, opt-in, default `0`):** a second kernel for the 32 attention layers of the image encoder, for any number of nodes and also with `DS41_VISION_DP=1` or `DS41_VISION_TP=1`. It needs no extra memory. Image features differ from the default kernel by rounding; while it is off nothing changes. All ranks need the same value. It builds with CUDA 13.0 and 13.5 and has not run on a GPU yet; `make bench-vision-vit-mma-gpu` (new) checks and times it on one GB10. See [vision.md](docs/vision.md#faster-vit-attention-ds41_vision_vit_mma1).
- **More work for rank 2 of three (`DS41_TP3_RANK2_BALANCE`, new, default `0`):** rank 2 has 8 fewer attention heads than the others and waits for them. `1` gives it 4 of the 10 attention mHC sums and 18,176 of the 25,600 rows of layer 14's Engram projection. Output is bit-identical by construction and in the host test. Both parts need the GPU ring. It has not run on a GPU. See [tuning.md](docs/tuning.md).
- **Rank 2 of three computes Q heads for the others (`DS41_TP3_QTAIL_HEADS`, new, opt-in, default `0`):** in decode steps of 2 to 32 rows rank 2 projects the last 6 or 4 Q heads of ranks 0 and 1 first and sends them in one extra ring operation per layer; the other two place them before attention starts. The weights are already on every rank, so no repacking. Output is bit-identical by construction. Off, nothing changes on the wire and in the startup agreement. Four nodes run the same machine code as before. It has not run on a GPU and is not timed. See [tuning.md](docs/tuning.md).
- **Bench for cutting `wo_b` by rows on three nodes (`make bench-tp3-wob-rowslices-gpu`, new):** tells on one GB10 whether starting part of `wo_b` during the wait for the all-gather saves more than 10&nbsp;µs per layer, and checks that the bits stay. Builds with CUDA 13.0 and 13.5, not yet run on a GPU.
- **Rank 2 of three computes the MoE router for all (`DS41_TP3_ROUTER_RANK2`, new, default `0`):** in decode passes up to 16 rows ranks 0 and 1 no longer read the router gate (3.9&nbsp;MB per layer). Rank 2, which has fewer attention heads and waits for the others, routes with the default kernel and sends the ids and weights in one all-gather of 48 bytes per row. Output is bit-identical by construction. No new GPU kernel, and four nodes launch the same ones as before. It has not run on a GPU. See [tuning.md](docs/tuning.md).
- **The same up to 32 rows (`DS41_TP3_ROUTER_RANK2=2`, opt-in):** the value `2` extends the rank-2 router from 16 to 32 decode rows, with the router kernel those rows use today and at most 1,536 bytes per rank on the wire. The default `1` keeps its limit of 16 rows and its startup tag, and ranks with different values refuse each other. `make bench-tp3-router-shared-gpu` compares every bit up to 32 rows and prints a verdict for each value. It has not run on a GPU.
- **Decoder tail on cyclic rows for three nodes (`DS41_TP3_CYCLIC3_CED=1`, new, opt-in, default `0`):** row `m` of the last layers of a prompt belongs to rank `m % 3`, as four nodes do with `m % 4`. Every layer from 20 to 35 then computes only the rows that the last token can still see, and three row exchanges go away. The kernels of the four-node tail take the number of ranks as a template parameter. Output is bit-identical by design: `test_tp3_cyclic3_ced_host` checks the row maps, the padding on the ring and the whole tail against the block layout. Estimated gain 17–30&nbsp;ms per long prompt. It has not run on a GPU and is not timed. See [tuning.md](docs/tuning.md).
- **Router and shared expert in one wave on three nodes (`DS41_TP3_ROUTER_ONE_WAVE`, new, default `3`):** at expert width 768 their common launch has 240 thread blocks, but the kernels of four nodes use up to 128 registers, so a GB10 runs only 192 at once. Up to 16 rows use the same kernel compiled for five blocks per SM (at most 96 registers, no spills), and 17–32 rows use shared-expert tiles of 16 columns (144 blocks, 0 spills). Verified 0-ULP and faster across 1–32 rows on GB10 via `make bench-tp3-router-shared-gpu`. Four nodes run the same machine code as before.
- **Faster prefill on three nodes, four changes:** none has been timed on three nodes yet. Text output stays bit-identical by design, and four nodes are unchanged. All ranks need the same values, except for `DS41_PP_LOCAL_B`.
  - **Decoder layers with CQSP-64 attention:** in split prefill of one prompt, layers 20 to 35 now compute all 64 heads for the rank's own rows, as the encoder layers do. That removes an FP32 sum of all rows per layer and the uneven split into 24, 24 and 16 heads. It uses weights that are already in memory. `DS41_DEC_CQSP64=0` turns it off.
  - **Early start on the second half (`DS41_PP_LOCAL_B`, now on by default with three nodes):** above 8,192 rows each rank runs the shared expert on its own third of the second half while the other two thirds are on the wire. The alignment rule was the one of 576 columns and excluded chunks of 16,384 rows; at 768 columns an even row count is enough.
  - **Equal rounds in long all-gathers (`DS41_TP3_AG_CHUNK_KB`, new, default `4096`):** the MoE gather of a 16,384-row chunk no longer needs a second round for its last 266 KB. The value is part of the startup agreement of three nodes, so update all nodes together. `0` = the old rounds.
  - **Split prefill from 256 rows and tiled MoE kernels from 385:** four short prompts make a chunk of about 600 rows, and every rank computed all of it. `DS41_FORCE_PREFILL_FAST=15` or `DS41_SP_MIN_M=640` restores the first limit, `DS41_PREFILL_MOE_P13C_MAX_M=768` the second. The output of chunks of 256 to 639 rows with an image can change.
- **Persistent attention projections in split prefill (`DS41_PREFILL_DENSE_PERSIST`, new, opt-in, default `0`):** wq_a + wkv, wq_b, wo_a and wo_b run as one block per SM that walks many tiles, so the MMA pipeline does not drain between tiles, and the q and KV norms use one warp per row. The rotary embedding of the queries moves from wq_b into the flash attention kernels, where its factors are read once per row instead of once per head. The inverse RoPE after attention is still the exact one of v0.15.0. It works with three and four nodes. An earlier version saved up to 18 ms per 16K chunk on one GB10 but made four live nodes 1.6–2.2% slower: its blocks held all 48 SMs, so the ring kernels waited until a projection was finished. `DS41_PREFILL_DENSE_PERSIST_RESERVE_SMS` (new, default `2`, `0` to `8`) now keeps SMs free for them. Not timed with the reserve yet. `make test-prefill-dense-persist-gpu` (new) compares every output bit with the production kernels for the shapes of three and four nodes on one GB10, then prints the time per layer and the wait of a high-priority kernel with 0, 2 and 4 free SMs.
- **Three prefetches on three nodes:** all are on by default with three nodes and off with four, change no output bit, and have not been timed yet.
  - `DS41_TP3_WQB_FULL_L2PF` (new, default `1`, three nodes only): at 9 to 42 decode rows the MoE all-reduce wait prefetches the whole `wq_b` slice of the next layer. On ranks 0 and 1 that is 15.7 MB, of which only the first 8 MiB were prefetched before.
  - `DS41_DSPARK_WAIT_L2PF` (new): the six all-reduce waits of the drafter prefetch up to 2 MiB of the weights read next. `1` turns it on with four nodes.
  - `DS41_ENGRAM_QUEUE_LOOKAHEAD` (new): the last chunk of a prompt also starts the Engram reads for the first chunk of the prompt that runs next. `1` on rank 0 turns it on with four nodes.
- **One launcher for three and four nodes (`scripts/cluster_start.sh`, `scripts/cluster_stop.sh`):** the number of `DS41_HOSTS` selects the mode, and `--world-size 3|4` still works. `cluster_4x_start.sh`, `cluster_4x_stop.sh`, `cluster_3x_start.sh` and `cluster_3x_stop.sh` stay as one-line wrappers with the same options and the same output. Start and stop now share `scripts/cluster_common.sh`, so copy the whole `scripts/` directory when you update.
- **Failed starts always roll back:** the launcher skipped the rollback without a message if the stop script had lost its executable bit. It no longer needs that bit, and it reports a rollback that fails.
- **Swapped Engram tables stop the start (`DS41_VERIFY_ENGRAM`, new, default `1`):** the tables of two ranks have the same size, so the engine loaded swapped ones without a message and computed wrong logits. The launcher now compares each node's tables with the SHA-256 in `engram_manifest.json`, names the file whose data it found, and refuses manifests of another rank count or another export. The first start after this update reads both tables in full (about 52 GB per node with four ranks); later starts read only a table that changed. Nothing changes without a manifest and for rebalanced tables. `0` skips the check.
- **One documentation page per topology:** the README is now a short overview with a table of all four topologies. [tp4.md](docs/tp4.md) (new) has the cabling, settings and v0.15.0 results of four Sparks behind a switch, [tp3.md](docs/tp3.md) (new) everything specific to three Sparks. [running.md](docs/running.md) builds, packs and starts both sizes with the same commands, and the README's other benchmark tables moved to [benchmarks.md](docs/benchmarks.md). `make test-host` checks that every link between the pages works.
- **`cluster3.conf.example` turns vision off (`DS41_VISION=0`),** as in the three-node runs so far. The guide passed `--no-vision` for this before.

## v0.15.0 — 2026-12-22

Exact prefill inverse-RoPE across all FlashAttention epilogues, faster single-chunk 16K/32K prefill and high-concurrency `C=64` decode on by default, rank-aligned 2,304-row Engram prefill projections, plus opt-in TP4 Vision Encoder (PR #49 by Christopher Owen) and opt-in Layer-20 prefix checkpoints.

**Upgrading from v0.14.0:** no repacking and no ABI bump. Startup protocol revision remains 20, and the new defaults change what the ranks exchange; update `ds41-serve` and `libds41_fast.so` together on all four nodes.

All changes below were verified together on four DGX Sparks with pure built-in defaults (CUDA 13.5.79, `libcublasLt` 13.11.0.59, zero `DS41_ENV` overrides, GLP off, Vision on, GPU clock capped at 2,200 MHz):
- **SparkModelBench (all 7 lanes, `--effort low`, suite `7db91d665a6b`):**
  - **Quality:** `10/12` tasks passed (`security-boundary` restored to pass in `6.70 s`).
  - **Prompt NLL:** `1.29618` (short, 23,527 tokens) / `0.55353` (32K, 31,430 tokens, down `-0.00092` nats from `0.55445`), `0` non-finite.
  - **2-hop needles (16K–128K):** `24/24` (100%) in `49.07 s` (down from `53.24 s` in v0.14.0).
  - **Decode (`15/15` gates):** `136.82 tok/s` Code / `84.29 tok/s` Prose / `187.14 tok/s` Structured.
  - **Concurrency:** `103.77` (C=1) / `135.50` (C=2) / `208.65` (C=4) / `301.02 tok/s` (C=8).
  - **Staggered C4:** `13.54 s` median wall (`13.44 s` round 3, `1.17 s` max gap, `4/4` full streams — down `-0.48 s` from `14.02 s` in v0.14.0).
  - **Cold prefill:** `12,318` (8K) / `17,143` (32K) / `17,736` (64K) / `17,986` (128K) / `17,486 tok/s` (256K), warm replay `0.01–0.04 s`.
- **`sparkDash` (pure defaults):** cold prefill `16,851` (16K) / `17,887` (32K) / `18,339` (64K) / `18,398` (128K) / `17,849 tok/s` (256K); concurrent `213.7` (C=8) / `295.0` (C=16) / `409.2` (C=32) / `547.5 tok/s` (C=64; `563.9 tok/s` in controlled A/B).
- **Stability & parity:** `speedbench` quick (`30/30` valid, `2/2` sentinels identical, `101.0 tok/s` geomean, `115.7 ms` median TTFT); Vision PNG smoke pass (`0.59 s`); `4/4` `T=0`/`T=1` parity checks pass; `20×24K` TCP abort storm + `C=16` recovery (`364.7 tok/s`, `0.102 s` drain) pass.

### Fixes

- **Exact inverse RoPE in FlashAttention:** the attention output is rotated back by the position angle in its last 64 dimensions. Seven places did this with CUDA's fast `__sincosf`, whose error grows with the position: up to 0.004 rad at 32K, 0.018 at 128K, 0.035 at 256K and 0.14 at 1M. The forward rotation was already exact, so the two did not cancel. All seven now use the exact sine and cosine (at most 8.7e-8 rad from FP64 at every position below 1,048,576) and one shared rotation with a fixed order of operations. This affects every prefill layer, and decode steps of the layers without compressed keys. No kernel spills more registers than before, and no extra memory is added.
- **Pages with a NaN scale are no longer pruned:** the prefill indexer certificate now assigns an infinite bound whenever any block has `UE8M0 = 255`, preventing false pruning.
- **Generation timeouts (`DS41_REQ_TIMEOUT_SECS` / `DS41_STREAM_TIMEOUT_SECS`):** raised defaults from 15m / 30m to 1h (3600 s) / 2h (7200 s) to match the 128K `max_tokens` ceiling; setting `0` raises the wall-clock deadline to one year (effectively unlimited, while client disconnect still cancels immediately).
- **Pre-boot compaction (`scripts/cluster_4x_start.sh`):** attempts best-effort `drop_caches=3` before `compact_memory=1` when `DS41_PREBOOT_COMPACT=1`.

### Performance & Defaults

Both new defaults keep every output bit. `0` turns each off, and the launcher names them if an older config still sets them to `0`.

- **Pipelined W1/W3 for single prefill chunks (`DS41_PREFILL_W1W3_PIPE_SINGLE`, new, default `1`):** runs the pipelined W1/W3 kernel of paired 32K prefill on single Mode 4 chunks of 14,336 to 16,384 rows too. Four nodes: `15,931 → 16,620 tok/s` at 16K (+4.3%) and about `+300 tok/s` at 32K, byte-identical on CUDA 13.5 and 13.0, with no change in staggered C4 (`13.82` and `13.81 s`).
- **Decode steps of 65 to 192 rows (`DS41_DECODE_M192_FAST`, new, default `94`):** sharded attention and Engram reads, the shared expert beside the router and a single router kernel now reach 192 rows instead of 128, and the 4-bit LM head reaches 192 instead of 64. Four nodes at C=64: `548.0 → 563.9 tok/s` (+2.9%) with identical output, and no change at C=1 to C=16. All four ranks need the same value (startup agreement). Bit `128` (planner prices above 64 rows) stays opt-in: `222` reached `558.1 tok/s`. Bit `32` (one W1/W3 kernel from 160 rows) is slower and stays out.
- **Engram cuBLASLt prewarm & rank-aligned 2,304-row SP grid (`DS41_ENGRAM_SP_GRID`, default `1`):** prewarms `engram.wkv` scale copies at boot and steps SP Engram projections in rank-aligned chunks up to 2,304 rows (one 2,304-row and one 1,792-row cuBLASLt call per rank instead of falling back to K128/small kernels). Verified 0-ULP byte-identical (`945/945` on CUDA 13.5, `5,129/5,129` on CUDA 13.0 across `1,025..2,304` rows, `183.9 TF`, `-16.7 ms` per 32K prompt) on real L1/L14 weights.

### Opt-in

- **TP4 Vision Encoder (`DS41_VISION_TP`, new, opt-in, default `0`):** shards the 1214 Vision Encoder across all 4 ranks (PR #49 by Christopher Owen, with worker completion ACKs and fail-closed ring fault checks). Verified on four nodes over RoCE: `1.30×–3.10×` faster across 64×64 to 1400×1400 images (`8.75 s → 2.83 s` at 1400×1400), `-124.7 MiB` rank-0 workspace (`211.3 → 86.6 MiB`), `4/4` text parity exact.
- **Layer-20 checkpoints (`DS41_L20_CKPT`, new, opt-in, default `0`):** saves 512 MiB/rank of Layer-20 checkpoints (`DS41_L20_CKPT_MIB`) to skip layers 0–19 on edited/thinking prefix tails that miss full KV checkpoints. Verified on four nodes: `1.75×` faster 54K edited-tail replay (`0.878 s → 0.503 s`), bit-identical to cold prefill.
- **Engram NVMe diagnostics (`DS41_ENGRAM_KEEPALIVE_ROTATE`, `DS41_ENGRAM_STALL_LOG`, opt-in, default `0`).**

### Tests

- `make test-prefill-inv-rope-gpu`, `make test-prefill-indexer-nan-gpu`, `make test-engram-wkv-cublaslt-gpu`, `make test-l20-ckpt-gpu`, `make test-m192-fast-gpu`, `make test-w1w3-pipe-single-gpu`, and expanded `test_v07_vision_gpu` / `test_vision_tp_host`.

## v0.14.0 — 2026-12-22

Faster decode, long-prompt prefill and short prompts, all on by default. Output does not change; `0` turns each part off.

**Upgrading from v0.13.x:** no repacking and no ABI bump. The startup protocol revision is now 20, so update `ds41-serve` and `libds41_fast.so` together on all four nodes. Remove these flags from `DS41_ENV` if an older config sets them to `0`; the launcher names them.

All changes below were verified together on four DGX Sparks with pure built-in defaults (CUDA 13.5.79, `libcublasLt` 13.11.0.59, zero `DS41_ENV` overrides, GLP off, Vision on):
- **`speedbench` quick (`90/90` valid, `T=1.0`, thinking on, `2/2` sentinels identical):** `103.1 tok/s` geomean (`103.4` median; Agentic `122.4`, Structured `118.1`, Code `113.1`, Longctx `101.8`, Prose `89.7`, Multilingual `88.5 tok/s`), median TTFT `113.7 ms` (down from `135.9 ms` in v0.13.0).
- **RigMark (`--effort low`):** Decode `135.24 tok/s` Code / `87.16 tok/s` Prose / `187.20 tok/s` Structured (`15/15` gates); Staggered C4 `14.02 s` median wall (`13.93 s` warmup, `4/4` full streams); Concurrency `96.2` (C=1) / `138.4` (C=2) / `203.6` (C=4) / `292.1 tok/s` median (`305.7` peak, C=8); Cold prefill `16,990` (32K) / `17,621` (64K) / `17,844` (128K) / `17,393 tok/s` (256K), warm replay `0.01–0.04 s`.
- **Exactness & stability:** Prompt NLL `1.29487` (short, 23,527 tokens) / `0.55445` (32K, 31,430 tokens), `0` non-finite; `24/24` 2-hop long-context needles (16K–128K) in `53.24 s`; `4/4` bit-identical `T=0`/`T=1` decode parity vs v0.13.0; Vision PNG smoke pass; `20×24K` TCP abort storm + `C=16` recovery (`370.1 tok/s`, `0.102 s` drain) pass.
- **`sparkDash` (pure defaults):** fixed prefill overhead `98.9 ms` (down from `121 ms`), cold prefill `18,167 tok/s` (64K) / `18,117 tok/s` (128K) / `17,573 tok/s` (256K); concurrent `218.2` (C=8) / `290.6` (C=16) / `401.5` (C=32) / `542.7 tok/s` (C=64).

### Performance & Defaults

- **More L2 prefetch in the MoE AllReduce wait at 4 to 8 rows (`DS41_L2PF_W1_WQB_TAIL`, new, default `1`):** the prefetch ran out of work after about 10&nbsp;µs of 18–25&nbsp;µs. It now continues with the last 6 MiB of the next layer's `wq_b` slice. Before layer 1 it starts with the Engram `wkv` shard, and after the last layer it warms the first 5 MB of the active LM head plane. Prefetch hints only. Four nodes, RigMark: code `132.3 → 135.0 tok/s`, prose `86.8 → 87.6`, structured output `185.4 → 187.4`, with identical output in 4 of 4 checks. On one GB10 a cold layer took 8.0&nbsp;µs less at 5 rows, 9.4 at 6 and 12.1 at 8 (CUDA 13.5).
- **Pipelined W1/W3 for paired 32K prefill (`DS41_PREFILL_W1W3_PIPE`, new, default `1`):** one persistent CTA per SM works through the expert tiles and loads the next weights while it multiplies, instead of one CTA per tile. Same arithmetic, same bytes, 96 KiB of descriptors per MoE layer. If a node cannot configure the kernel or has no memory for the descriptors, it keeps the previous one. Four nodes: `17,281 → 18,095 tok/s` at 32K, `17,662 → 18,508` at 64K, `17,798 → 18,507` at 128K and `17,582 → 18,311` at 256K, with identical output on both parity prompts (18 and 39,616 tokens). Shorter prompts do not use the kernel; in the same run they moved between `-2.6%` (8K) and `+2.9%` (4K), which shows the spread between two boots.
- **4-bit LM head for up to 64 rows (`DS41_LMHEAD_G16_MAX_M`, new, default `64`):** `DS41_LMHEAD_G16` stopped at 16 rows, so wider passes went back to the 165 MB INT8 table. They now read the 93 MB coarse plane once: every loaded tile of vocabulary rows meets two to four tiles of 16 rows of X. The kernels for up to 16 rows are unchanged. On one GB10 all 15,216 compared rows had the bits of the BF16 head. `0` restores the limit of 16. All four ranks need the same value (startup agreement).
- **Decode steps of 33 to 64 rows (`DS41_DECODE_M64_FAST`, new, default `14`):** the fast paths of `DS41_DECODE_M32_FAST` stopped at 32 rows. Bit `2`: wq_a + wkv and wo_a read their weights once instead of twice. Bit `4`: programmatic dependent launch for the attention kernels. Bit `8`: LPT MoE with W2 overlapping W1/W3, and the AllReduce in two waves instead of four; this bit is part of the startup agreement. On one GB10 (CUDA 13.5 and 13.0) this and the wider LM head together saved 6.6 to 9.4&nbsp;ms per step at 36 to 64 rows, with identical output and no register spills. Verified live on four nodes (RigMark `C=4` `203.6 tok/s`, `C=8` `292.1 tok/s` median / `305.7` peak).
- **Faster short prompts and cached turns (`DS41_FORCE_PREFILL_FAST`, new, default `15`):** a text chunk of up to 1,024 rows runs the prefill kernels at every row count, so that it gets the same bits alone and in a batch. That had also switched off scheduling that changes no bit. It is back: the radix indexer with page pruning on all 48 SMs for up to 128 rows (bit `2`), the shared expert beside the routed experts, longest-first expert order and the early start of the W2 AllReduce (bit `4`), and the mHC projection behind the AllReduce with a new pre-mix kernel that keeps the prefill arithmetic (bit `8`). Bit `1` stands for these three. On one GB10 (CUDA 13.5 and 13.0) all comparisons were bit-identical, the indexer ran 5 to 8 times faster and the mHC step took 27 to 36&nbsp;ms less per short cached turn. All ranks need the same value. Verified live on four nodes (`speedbench` median TTFT `135.9 → 113.7 ms`, `sparkDash` fixed prefill overhead `121 → 98.9 ms`).
- **Draft window behind wide verify passes (`DS41_DSPARK_PREP_FAST`, new, default `1`):** `dspark_prep` takes 13–18&nbsp;µs after verify passes of up to 16 rows and 341–393&nbsp;µs after 28 to 56 rows, because the staged seed of `DS41_EARLY_WORK` stopped at 16 rows. The limit is now 64, so this work runs behind the verify pass while the host accepts. Same kernels and inputs, same drafts and output. Part of the startup agreement. Verified live on four nodes as part of the combined v0.14.0 qualification above.
- **DSpark head on the 4-bit plane of the target (`DS41_DSPARK_HEAD_G16`, new, opt-in, default `0`):** for up to 56 draft rows, scans the 4-bit plane of `DS41_LMHEAD_G16` and refines the top 64–128 tokens from INT8 weights, saving 103.4 MB per rank (exact `token`/`block` verification modes always keep INT8). Kept off by default after a 4-node A/B on real weights measured lower prose (`85.74` vs `86.88 tok/s`), `C=4` (`198.81` vs `202.22`), staggered C4 (`14.20` vs `13.97 s`), `C=32` (`389.7` vs `407.7`) and `C=64` (`542.6` vs `560.4`) throughput than the stock INT8 draft head.

### Opt-in

- **Sharded prefill from 256 rows (`DS41_FORCE_PREFILL_FAST=31`):** bit `16` splits chunks over the four ranks from 256 rows instead of 640. Chunks of 256 to 639 rows with an image would then run other kernels and their output could change, so it stays off.

### Tests

- `make test-l2pf-w1-wqb-gpu`, `make bench-prefill-w1w3-fa-gpu`, `make test-m64-fast-g16-gpu`, `make test-micro-ttft-fast-gpu` and `make test-dspark-prep-g16-gpu` compare each part with the previous path on one GB10 and print the times.
- **Launcher:** the old-binary warning now also names v0.13.1 files, and `DS41_ENV` entries that switch the new defaults off are listed at start.

## v0.13.1 — 2026-12-22

Fixes silently wrong attention context in v0.13.0. **Update all four nodes.** Until then, add `DS41_PREFILL_INDEXER_Q8=0` to `DS41_ENV` on v0.13.0 and restart. v0.12.0 and older are not affected.

**Upgrading from v0.13.0:** no repacking, no ABI bump and no protocol change. Update `ds41-serve` and `libds41_fast.so` together on all four nodes. Restarting also clears the prefix cache, which may hold affected conversations; the optional NVMe store empties itself when the library changes.

### Fixes

- **Wrong top-512 entries after a small prefill chunk (`DS41_PREFILL_INDEXER_Q8=1`, the default in v0.13.0):** the prefill indexer of layers 2, 8 and 14 skips index pages whose certificate, an upper bound on the page's score, is too low. v0.13.0 keeps these certificates between chunks. On a context of 32K tokens or more, a node that got fewer than 384 rows of a chunk still ran the four-query kernel, which wrote its certificates over the kept ones of layer 2. With four nodes these are chunks of about 640 to 1,535 rows, and for the last node also 1,537 and 1,538. The next large chunk then skipped pages it needed, so layers 2 to 7 attended to the wrong entries. There was no error, and one request could change the output of another. The four-query kernel now drops the kept certificates first, and the next large chunk builds all of them again. In a CPU emulation of both kernels with synthetic keys chosen to expose the fault, v0.13.0 got about 30% of layer 2's indices wrong and v0.13.1 none. How much real output suffered has not been measured.
- **Races in the prefill indexer kernels:** after each step, the warps of a block decide whether to merge their candidates. In the four-query kernels each warp decided alone from a shared counter, while a faster warp could already add candidates of the next page. They could then disagree, which could give wrong indices or a stuck kernel. The eight-query kernels decided together, but read a shared flag that another warp could be writing. Now each warp votes with the result of its own atomic append and the barrier combines the votes: nothing shared is read before the barrier, and no barrier was added. The four-query race is older than v0.13.0. No failure is known from either.

### Tests

- **Mixed chunk sizes:** the choice of kernel and the certificate bookkeeping are now in functions that the runtime and the tests share, so removing the fix fails the tests. `tests/test_p16e_indexer_host.cpp` runs large, small and unevenly split chunks of one slot and of two slots on one certificate workspace per rank. `make test-prefill-indexer-fallback-gpu` runs such sequences through the real kernels on a GB10 and compares every top-512 index with `DS41_PREFILL_INDEXER_Q8=0`; verified on GB10 with both CUDA 13.5 and CUDA 13.0 (0 of 80,933,376 top-512 indices differ across same-slot, two-slot and uneven-chunk sequences, vs 1.27–2.29M differing under v0.13.0 bookkeeping; `compute-sanitizer --tool synccheck`: 0 errors; full 20-scene Q8 suite: 0 diffs). Both also run the v0.13.0 bookkeeping as a control and require it to fail.
- **Launcher:** the old-binary warning now also names v0.13.0 files.

## v0.13.0 — 2026-12-22

**Upgrading from v0.12.0:** no repacking and no ABI bump (ABI version stays 3). The startup protocol revision is now 19, so update `ds41-serve` and `libds41_fast.so` together on all four nodes.

### Performance & Defaults

- **Short cached turns are on by default (`DS41_PREFIX_MICRO_CONT` `0 → 1`):** a text turn that adds 1 to 1,024 tokens to a cached conversation continues from its checkpoint instead of replaying about 5.1K rows or more. It works with the default `DS41_PREFILL_CUBLASLT=1` and also inside a cold final chunk of up to 1,024 rows. On one GPU 78 of 78 runs matched a cold prefill byte for byte, without and with GLP (`libcublasLt` 13.11.0.59). On 4× DGX Spark with GLP, 8 of 8 cached turns gave the cold output, and their median time to first token fell from 616.5 to 317.5 ms (87 new tokens at 93K context: 626.7 to 212.5 ms). `DS41_PREFIX_MICRO_CONT=0` restores the replay. The setting is part of the startup agreement, so all four ranks must use the same value.
- **Shared CSA2 page reads are on by default (`DS41_CSA2_SHARED_BIGM` `0 → 1`):** decode steps of 9 to 192 rows at long context read each index page once per group of rows of one slot. v0.12.0 kept this off, because it captured one decode graph per split of the rows between streams, up to 1,296 splits for four streams, against a cache of 192 graphs. The row groups now travel in the per-step metadata copy and the kernel reads them at replay, so a row count needs one graph, as with the flag off. The kernel also divides its blocks among the groups at replay, so the GPU stays as busy as with a launch sized for them. A row without neighbours of its slot now takes the plain scan of the ungrouped kernel: before that change, one GPU at 100K positions needed 0.185 instead of 0.215 ms per layer for 24 rows of four streams, but 0.680 instead of 0.532 ms for 64 rows with nothing to share. The result is bit-identical either way. `DS41_CSA2_SHARED_BIGM=0` restores one query per block. The setting is part of the startup agreement, so all four ranks must use the same value.
- **Sharded prefill from 640 rows (`DS41_SP_MIN_M`, was 1,025):** with `DS41_BATCH_INVARIANT_EXACT=1` a chunk of 640 to 1,024 rows ran in full on every rank. A prompt of 722 tokens took 414 ms that way, longer than one of 1,466 tokens (366 ms). These chunks now split their rows over the four ranks like longer ones: single prompts, batches of short prompts and cached turns. The threshold had seven copies in the runtime and the Engram store and is now one function (`sp_min_rows_from_env`). A chunk of this size that holds an image is sharded too and therefore runs the prefill kernels instead of the small-batch ones, so its output can differ from v0.12.0. `DS41_SP_MIN_M=1025` restores the old threshold; it is part of the startup agreement, so all four ranks must use the same value. `make test-prefill-multislot-binv-gpu` compares the sharded chunks byte for byte with unsharded ones, with batches and with cached turns. Not yet measured on four nodes.
- **Narrower tiles for prefill chunks of up to 128 rows:** the prefill kernels cut the columns into tiles of 128 (64 for the shared expert). With one row tile that made 14 blocks for `wq_a` + `wkv`, 16 for `wo_a` and 9 for the shared expert's W1/W3 on 48 SMs. These three projections now use tiles of 32, 32 and 16 columns, which makes 56, 64 and 36 blocks, and load three steps ahead instead of two. This applies to short prompts and short cached turns, and to the last layers of longer prompts, where the trapezoid leaves at most 128 rows. Each output is still summed in one block over the same steps in the same order, so the bits stay the same. `make test-prefill-narrow-gpu` compares both tile sizes byte for byte for every row count from 1 to 128 and prints their times. Not yet measured.
- **16K and 32K prefill no longer computes the first half's shared W2 early (`DS41_H16_HOIST_SHARED_W2_A` `1 → 0`):** four nodes were faster without it by 1.54% at 32K, 1.52% at 64K and 1.36% at 128K. Same bits. `DS41_H16_HOIST_SHARED_W2_A=1` restores it.
- **Eight-query prefill indexer (`DS41_PREFILL_INDEXER_Q8`, new, default `1`):** the CSA2 indexer of layers 2, 8 and 14 scores 8 queries per block against 2 key pages while the next 2 are in flight (was 4 queries, 1 page), in both the exhaustive and the page-pruned kernel. Page certificates are kept between prefill chunks, one slot at a time, and only pages with new keys are certified; reset, rollback, prefix sharing and NVMe restore invalidate them. Launches below 384 rows and layer 20 keep their current kernels. The top-512 indices are meant to be the same as with `0`, but small chunks between large ones could make them wrong (fixed in v0.13.1). On one GB10, 20 of 20 comparisons gave the same indices, 1.21 to 1.38 times faster at 32K to 256K, and building the certificates took a 14th of the time. `DS41_PREFILL_INDEXER_Q8=0` restores the four-query kernels. Not yet measured on four nodes.
- **Two-stage 4-bit LM head (`DS41_LMHEAD_G16`, new, default `1`):** target passes of up to 16 rows screen the vocabulary with a coarse 4-bit plane (93 MB per rank instead of the 165 MB INT8 table), refine the survivors with a residual plane and score the rest exactly from BF16. The four ranks share their score thresholds over the Direct-MR ring inside the decode graph (4 bytes per row and rank). Tokens and score bits equal the dense head at `T=0` and `T>0`. On one GB10 the runtime kernels gave 43,968 of 43,968 row results bit-identical to the BF16 head, and the head took `0.480` instead of `0.753 ms`, without the network time of the exchange. Four nodes, one boot per setting, RigMark medians of five runs: code `130.8 → 135.0 tok/s`, prose `85.3 → 86.8`, structured output `181.8 → 184.7`. Over all tokens that is `+1.7%`, `+1.3%` and `+2.6%`. All 15 outputs were identical, and so were 4 of 4 short prompts (two at `T=0`, two at `T=1`) and the batches at `C=16` and `C=64`. One round of those batches ran `4.4%` faster (code) and `1.1%` slower (prose) at `C=16`, and within `0.4%` at `C=64`. Memory per rank: `+20.9 MB` while the INT8 table stays unloaded, `+186.4 MB` once a pass of more than 16 rows or a draft batch of more than 8 rows brings it back. All four ranks need the same value (startup agreement). `DS41_LMHEAD_G16=0` restores the INT8 table; an engine without the LM head shard of a 4-rank cluster keeps it anyway.
- **Decode steps of 9 to 32 rows (`DS41_DECODE_M32_FAST`, new, default `14`):** extends four groups of kernels that stopped at 8 or 16 rows. Bit `1`: per-expert C1 tiles in the split LPT MoE. Bit `2`: wide weight loads for wq_a + wkv, wq_b and wo_a, and the register q/kv norm. Bit `4`: programmatic dependent launch for the attention kernels at 17–32 rows. Bit `8`: the routed-MoE W2 overlaps W1/W3 per expert, as it already did at up to 8 rows; W2 waits only for the 18 W1/W3 tiles of the expert it works on, not for the whole W1/W3 launch. On one GB10 every output byte matched the previous kernels, with CUDA 13.5 and 13.0. Over 40 layers, bits `2` and `4` together saved 0.27 to 1.33 ms per step. Bit `8` saved another 0.65 ms at 9 rows, 0.92 ms at 16 and 1.15 ms at 32 with CUDA 13.5 (0.58, 0.89 and 1.03 ms with CUDA 13.0), without register spills. Bit `1` was mixed or slower, so it stays off. `DS41_DECODE_M32_FAST=0` restores v0.12.0; `make test-m32-fast-gpu` runs the comparison. Not yet measured on four nodes.
- **Joint draft depth and siblings at `C=1`, `T=0` (`DS41_C1_OPT_TREE`, new, default `1`):** chooses the draft depth and the sibling rows together instead of one after the other. Drafts that the depth rule verifies to 5 or more tokens, with at least a 40% chance that all are accepted, keep the previous plan. Four nodes, one boot per setting, RigMark medians, measured before that rule was added: prose `81.3 → 84.1 tok/s`, code `131.0 → 131.4`, structured output `175.7 → 167.9`. Over all tokens that is `+2.2%`, `-0.2%` and `-4.9%`, and all 15 outputs were identical. The rule is meant for drafts like the structured ones, but the structured run took only `0.7%` more steps; the rest was more time per step and is not explained. The version with the rule has not been measured on four nodes yet. `DS41_C1_OPT_TREE=0` restores the previous planner.
- **Draft depth from recent acceptance at 2 to 16 streams (`DS41_DSPARK_C2_ADAPT_K7`, `DS41_DSPARK_C8_ADAPT_BLK`, new, default `1`):** at 2 to 7 streams, a request that keeps accepting whole blocks drafts 7 tokens. At 8 to 16 streams, each step drafts a block of 3, 5 or 7 tokens instead of the fixed 3, chosen from what the running requests recently accepted, and history copies are no longer cut to 3 tokens. In blocks of 6 to 8, the first five slots attend only to the five draft keys DSpark was trained with (`DS41_DSPARK_K7_PROTECT_MASK`, new, default `1`; this also applies to long drafts at `C=1`). Four nodes, one boot per setting, all three switches together, code prompts, medians of three rounds: `128.1 → 136.2 tok/s` at `C=2`, `200.6 → 199.9` at `C=4`, `290.7 → 291.8` at `C=8` (per stream `39.1 → 40.3`). Over all rounds that is `+3.6%`, `-0.5%` and `+1.1%`, and all 42 outputs were identical. Prose and `C=16` have not been measured on four nodes. With `0` for all three, drafting is the same as in v0.12.0; `DS41_CONC_UNIFY=0` also turns the two depth switches off.
- **New verify costs for `DS41_PROFILED_BUDGET`:** the `C=4` and `C=8` rows of the cost table were measured again on four nodes. A verify row above `M=64` now has its own price, `0.80 ms`. Before, the table extended its last slope (`1.09–1.23 ms`) to 192 rows. Four nodes measured `0.91 ms` without the `M=192` paths below; `0.80` allows for them and has not been measured with them yet. `DS41_PROFILED_BUDGET_TABLE` accepts the new price as `tail:ms`. The table only decides how many drafts are verified, so outputs do not change.
- **Fused AllReduce + mHC epilogue up to `M=192` (was 96):** decode steps with 97 to 192 verify rows no longer write the reduced `[M, 5120]` tensor to DRAM and read it back. Same arithmetic, no extra memory: the scratch is used only by the multi-CTA kernels at `M <= 28`. `DS41_FUSED_EPILOGUE_MAX_M=96` restores the old limit.
- **mHC projections behind the AllReduce up to `M=192` (was 128):** batches of 129 to 192 rows now run their mHC projections while the network transfer is in flight, in two launches that share the existing 512 KiB scratch. `DS41_MHC_BEHIND_AR=0` still turns the overlap off for every size.
- **4-wave Wormhole RoCE up to `M=192` (was 96):** the attention output and MoE AllReduce of 97 to 192 rows now start sending while the kernel is still computing the later columns. The ring buffers already had room (3.75 of 36 MiB at `M=192`). Above 128 rows the attention `wo_b` launch covers all rows of a column block before the next one, so the four waves finish in order. On one GB10 the three GPU suites for the epilogue, the mHC overlap and the Wormhole matched bit for bit up to 192 rows. Not yet measured on four nodes. **The startup protocol revision is now 19:** update all four nodes together, a mixed cluster stops at startup.

### Opt-in (default `0`)

- **Striped routed-MoE AllReduce at 4 to 8 rows (`DS41_C1_RDMA_STRIPE`, new, prototype):** the routed-MoE AllReduce at 4–8 rows starts sending its first 3,840 columns while W2 still computes the last 1,280. Two boots on four nodes gave identical RigMark outputs (30 of 30) but no clear gain, so it stays off. In the first, a step was 0.44 ms faster on prose, unchanged on code and 0.59 ms slower on structured output than in three boots without it. In the second, with the 4-bit LM head on in both arms, all tokens together were 0.7% faster on code and 0.3% on prose and structured output.

### Fixes

- **`reasoning_tokens` in `/v1/chat/completions`:** `usage.completion_tokens_details.reasoning_tokens` was missing, so OpenAI clients and benchmarks showed 0 reasoning tokens. Streamed and plain responses now report the exact count of tokens up to and including `</think>`, the same number as `/v1/responses`. `completion_tokens` does not change and still includes them.

### Tests & Documentation

- **Effort names against the official encoder:** `tools/make_encoding_golden.py` replaced `low`, `high` and `max` by numbers before it called the official encoder, so the golden test could not notice a different mapping. The names and the default now go through the encoder. 11 new cases cover every effort name on both APIs; the prompts of the 54 existing cases are unchanged.
- **Anthropic `cache_control`:** the [design notes](docs/design-notes.md#5-evaluated-not-built-checkpoints-at-cache_control-markers) explain why the markers do not place checkpoints.
- **Prefill stage times (`DS41_PROFILE_PREFILL`):** the profile now covers every stage of paired 32K prefill, not only the ping-pong path.

## v0.12.0 — 2026-12-22

High-concurrency speculation scaling (`M = 192`, `1,063 tok/s` code / `730 tok/s` prose at `C=64` with `54/54` `BINV=1` Solo==Batch parity), unified `BINV=1` prefill kernel class across `M <= 2048` (cutting `C=4` TTFT from `0.40 s → 0.33 s` and restoring `C=8` to `288 tok/s` with `0-ULP` parity), live-donor in-flight prefix sharing (`3.0×` faster simultaneous shared bursts), shortest-remaining-first prefill scheduling (`-40%` median `100K` cold TTFT), cached turns from `1,025` new tokens, `max_tokens` cap raised from `32K` to `128K`, and opt-in `0-ULP` micro-continuations.

**Upgrading from v0.11.1:** no repacking and no ABI bump (ABI version stays 3). The prefix-resume protocol and the size of a control frame between ranks changed. Update `ds41-serve` and `libds41_fast.so` together on all four nodes: mixed `v0.11.1` and `v0.12.0` ranks fail closed at startup, because all of this is part of the startup agreement. All new settings below must be the same on all four ranks.

### Measured

Four nodes, no GLP vector, Vision on (default), CUDA 13.5.79 build with runtime `libcublasLt` 13.11.0.59, and zero manual performance overrides (pure built-in v0.12.0 defaults; boot `MemAvailable` `24.0–24.8 GiB/node`):

- **High-concurrency saturation + `BINV=1` Solo==Batch parity (`256` output tokens, `T=0`):**
  - **Code:** `C=16: 616.9 tok/s`, `C=32: 849.1 tok/s`, `C=48: 970.6 tok/s`, **`C=64: 1,063.3 tok/s`** (`2.17×` v0.11.1).
  - **Prose:** `C=16: 381.3 tok/s`, `C=32: 521.3 tok/s`, `C=48: 630.8 tok/s`, **`C=64: 730.0 tok/s`** (`+48%` vs v0.11.1).
  - **Exactness:** **`54/54` (100%)** byte-identical `Solo == Batch` parity across `C=8` (`8/8` on ~150-token prompts crossing the 1,024-row boundary), `C=16` (`6/6`), `C=32` (`10/10`), `C=48` (`14/14`), and `C=64` (`16/16`).
- **In-flight live-donor prefix sharing (`4 × 93K` simultaneous uncached burst):** TTFTs **`5.71 / 6.32 / 6.95 / 7.60 s`** (**`3.0×` faster** than four independent prefills), follower output **`PASS` byte-identical** to a cold prefill (`3087c4fc73c4`).
- **SRTF prefill + `100K` real-world concurrency:**
  - `4 × 93K` distinct simultaneous prompts: sorted TTFTs **`5.77 / 11.87 / 18.12 / 24.55 s`** (`4.0×` faster first token, `15.08 s` mean).
  - `C=4 @ 100K`: cold median TTFT **`28.3 s → 17.1 s` (`-39.7%`)**; steady cached decode **`177.8 tok/s`** (`46.0 tok/s/stream`, `54.84 ms/step`, `21.8–22.7 GiB` free RAM/node).
  - `C=8 @ 100K`: cold median TTFT **`53.4 s → 35.4 s` (`-33.7%`)**; steady cached decode **`220.4 tok/s`** (`29.4 tok/s/stream`, `20.6–22.0 GiB` free RAM/node for `810K` active KV).
- **`speedbench` quick (`T=1.0`, thinking on, effort low):** `100.7 tok/s` geomean (`100.4 tok/s` median), Prose **`88.5 tok/s`**, Structured **`116.1 tok/s`**, `90/90` valid, `2/2` sentinels identical.
- **`sparkDash` concurrent decode (distinct prose, 400 tokens):** `156.2 tok/s` at 4 streams, `205.2` at 8, **`294.0`** at 16, `392.7` at 32, **`538.6 tok/s`** at 64 (`+7.2%` vs v0.11.0).
- **`sparkDash` cold prefill (synthetic prompts):** **`13,234 tok/s`** at 4K, **`16,072 tok/s`** at 8K, `15,629` at 16K, `17,224` at 32K, **`17,702 tok/s`** at 64K (`3.82 s` TTFT), `17,567` at 128K, **`17,210 tok/s`** at 256K (`15.35 s` TTFT).
- **RigMark & SparkModelBench lanes:** Code **`131.4 tok/s`**, Prose **`82.3 tok/s`**, Structured **`176.5 tok/s`**, `C=4` TTFT **`0.33 s`** (down from `0.40 s`), `C=8` **`288.4 tok/s`** (`0.35 s` TTFT), Staggered `C4` **`14.22 s`** (`13.94 s` best round), `24/24` 2-hop needles (`52.90 s`), Prompt NLL **`1.29487`** short mix / `0.55445` long 32K (`0` non-finite).
- **Abort storm & Vision:** `20/20` mid-flight 24K raw-TCP aborts drained in `0.10 s`, `16/16` immediate recovery at `356.4 tok/s`, `0` leaked slots, `0` errors; Vision PNG smoke `PASS` (`0.57 s`).

### Performance & Defaults

- **Cached turns from 1,025 new tokens (`DS41_PREFIX_CLASS_MIN_M` `4096 → 1025`):** a conversation turn that adds 1,025 to 4,095 tokens continues from its checkpoint instead of replaying about 5.1K rows or more. On 4× DGX Spark with GLP, 22 of 22 cached runs matched a cold prefill (`ENABLE_PREFIX_DIGEST=1` 22/22 too), and time to first token fell by a median of 236.8–244.4 ms (up to 448.6 ms). `DS41_PREFIX_CLASS_MIN_M=0` restores the 4,096-row class.
- **Requests that arrive together compute a shared prefix once (`DS41_PREFIX_INFLIGHT_SHARE`, default `1`):** a running request now serves as a live donor for followers sharing `>= 8,192` prefix tokens using exact `DS41_PREFIX_RESUME=2` page sharing and all-rank consensus. Measured `3.0×` faster on simultaneous `4 × 93K` shared bursts with byte-identical output to cold prefill. Set `0` on all four ranks to restore the previous behaviour.
- **Shortest prompt first (`DS41_PREFILL_SRTF=1`, new, default on):** among prompts above 512 tokens, the one with the fewest tokens left is prefilled first (with in-flight donor leaders prioritized ahead of non-donors and a 24-turn starvation bound). Keeps 32K pairing active while others wait and preserves adaptive slicing. Measured `-39.7%` median `C=4 @ 100K` cold TTFT (`28.3 s → 17.1 s`) and `-33.7%` at `C=8 @ 100K` (`53.4 s → 35.4 s`). `DS41_PREFILL_SRTF=0` restores round-robin; outputs are identical.
- **Speculation up to 64 streams (`DS41_C64_K0_MIN_SLOTS` `48 → 0`, `DS41_DECODE_MAX_M=192`, new):** neural and copy drafting stay active through 64 concurrent streams with verify batches up to 192 rows (was 96), calibrated cost rows for `C=2/8/16` (preserving the measured `C=4` row), and expanded rank-agreed control frames. `DS41_DECODE_MAX_M` lowers the limit to 96, 128 or 160. With an explicit `DS41_C64_K0_MIN_SLOTS=48`, `DS41_C64_COPY_ONLY=1` (default on) still drafts from a request's own repeated text (`>= 16` tokens) in free verify rows.
- **Unified `BINV=1` prefill kernel class across `M <= 2048`:** under `DS41_BATCH_INVARIANT_EXACT=1`, every text prefill chunk of up to 2,048 rows now runs one batch-invariant set of prefill kernels without entering `M`-dependent `cuBLASLt`, and batches write layer-20 compressed KV with the exact same norm kernel as a single prompt. `DS41_PREFILL_CUBLASLT=1` (default) still applies to larger chunks (`> 2048`). Verified `0-ULP` across all 40 rings, KV bytes, and logits on 12 multi-slot batches (`M = 2..2048`, with and without GLP) via `make test-prefill-multislot-binv-gpu`, and `54/54` live on four nodes. Decode is unchanged; `DS41_TTFT_LPT` has no effect under `BINV=1`.
- **Higher `max_tokens` cap (`32K → 128K` / `131,072`):** OpenAI and Anthropic requests can now ask for up to `131,072` completion tokens (clamped to remaining context headroom).
- **Anthropic `cache_control` profiling:** logs Anthropic `cache_control` marker counts and breakpoints in the frontend request profile (`front`).

### Opt-in (default `0`)

- **Short cached turns (`DS41_PREFIX_MICRO_CONT`, new, default `0`):** with `1` (and `DS41_PREFILL_CUBLASLT=0`), a turn that adds 1 to 1,024 tokens continues from its checkpoint in the forced prefill class instead of replaying `~5.1K+` rows. Verified `0-ULP` across all 4 passes (both `4096` and `1025`, without and with GLP) on one GPU via `make test-prefix-micro-cont-gpu`; remains opt-in pending 4-node qualification with `cuBLASLt`.
- **Shared CSA2 page reads (`DS41_CSA2_SHARED_BIGM`, new, default `0`):** with `1`, decode steps with 9 to 192 rows share compressed KV page reads per slot. Kept opt-in because keying captured decode graphs by per-stream row splits can exceed the 192-entry graph cache under concurrent long contexts.

### Documentation

The README `speedbench` quick, `sparkDash` concurrent decode, `sparkDash` prefill, and high-concurrency saturation tables were re-measured on v0.12.0 with the settings under Measured (all built-in defaults, zero manual performance overrides). The `speedbench longctx`, multi-turn prefix-caching, `RealMark` quick, `qeval`, and needle tables remain from the earlier verified releases.

## v0.11.1 — 2026-12-21

Faster long-context prefill (16K asymmetric split aligned to exact 128-row attention tiles), dramatically faster staggered multi-user latency without sacrificing large-prompt slicing, faster `C=1` adaptive speculation ramp-up (`5 → 7` instant promotion + profit-gated `K=8`), and targeted edge-case fixes.

**Upgrading from v0.11.0:** no repacking and no protocol or ABI bump (startup protocol revision stays 18, ABI version stays 3). Update `ds41-serve` and `libds41_fast.so` together on all four nodes (mixed `v0.11.0` and `v0.11.1` ranks fail closed at startup because `DS41_C1_ADAPT_MAX_K` default changed `7 → 8`). Every default is listed in [tuning.md](docs/tuning.md#shipped-defaults).

### Performance & Defaults

- **Tile-aligned 16K prefill split (`9216 / 7168`, was `9344 / 7040`):** aligns both halves to exact 128-row per-rank tiles (`18 + 14 = 32` tiles instead of `19 + 14 = 33`), eliminating a wasted partial tile on every 16K chunk. Measured on 4× DGX Spark (CUDA 13.5.79, `RigMark` cold prefill): **`+207..+303 tok/s`** across all long contexts — **`16,521 tok/s`** (32K, `1.98 s`), **`17,130 tok/s`** (64K, `3.83 s`), **`17,312 tok/s`** (128K, `7.57 s`), **`16,974 tok/s`** (256K, `15.44 s`).
- **Single-chunk prefill slice grace (`DS41_PREFILL_SLICE_GRACE_MS` `600 → 1500` ms):** lets single-chunk prompts up to 16,384 tokens (`~1.0–1.3 s`) finish undisturbed without mid-encoder park/unpark overhead, while multi-chunk prompts (`>= 32K`) continue to slice smoothly via `DS41_PREFILL_SLICE_ADAPTIVE=1`. Measured on staggered C4 (`4 × 15.5K` prompts + 400 decode tokens): median wall time **`15.97 s → 13.92 s`** (`-2.05 s`), stream-4 TTFT **`3.85 s → 1.48 s`**.
- **Faster `C=1` adaptive depth ramp-up (`DS41_C1_ADAPT_MAX_K` `7 → 8`, instant `5 → 7`, cooldown `8 → 2`):** promotes `K=5 → 7` immediately on a full `5/5` accept (matching `DS41_DRAFT_DYN` responsiveness on code/prose), enables profit-gated linear `K=8` (`M=9` `TreeCostV2` pricing + 5% promotion gate) by default, and shortens low-accept cooldown from `8` to `2` steps. Strictly `BINV=1` deterministic and `TVD=0`.

### Fixes

- **`DS41_PREFIX_CLASS_MIN_M=0`:** values `<= 0` are now treated as unset (`0`) as documented, instead of clamping to `1025`.
- **Anthropic/OpenAI history `reasoning_content: null`:** explicit `null` in `reasoning_content` now falls back cleanly to the `reasoning` field instead of dropping reasoning from conversation history.

## v0.11.0 — 2026-12-21

Single-stream speculative decoding gains lossless request-local adaptive draft depth (`K=5..7`) and allocation-free indexed Prompt Lookup Decoding (`PLD`), the target LM head PDL chain and batched speculative KV snapshot ship enabled by default, all v0.10.1 fast-stack launcher defaults are promoted into C++ and Rust, and new opt-in host CPU/power tuning knobs and `/metrics` histograms are added.

**Upgrading from v0.10.x:** no repacking and no protocol or ABI bump (startup protocol revision stays 18, ABI version stays 3). Rebuild or download and deploy `ds41-serve` and `libds41_fast.so` together on all four nodes (ring users: rebuild with `SPARKNET_DIR`). Because `DS41_C1_ADAPT_DEPTH=1`, `DS41_C1_PLD=1`, and `DS41_LMHEAD_PDL=1` are folded into the startup agreement digest when enabled, mixed v0.10.x and v0.11.0 ranks fail closed at startup. Note: `scripts/cluster_4x_start.sh` now defaults `DS41_SPEC_K=5` when omitted from `DS41_ENV` (pass `DS41_SPEC_K=0` explicitly for target-only decode), and warns if `cluster.conf` points to a slower CUDA 13.0 build, older binary filenames, or legacy overrides that disable v0.11.0 fast defaults. Every default is listed in [tuning.md](docs/tuning.md#shipped-defaults).

### Measured

Four nodes, no GLP vector, Vision on (default), `DS41_PREFIX_PARK=0`, CUDA 13.5.79 build with runtime `libcublasLt` 13.11.0.59, and zero manual performance overrides (pure built-in v0.11.0 defaults; boot `MemAvailable` `24.1–24.9 GiB/node`):

- **Warmed A/B qualification (`BINV=1`, `26/26` exact SHA-256 parity across `T=0` and `T=1.0`, `Solo == C=16` `4/4` exact parity, `0` `compute-sanitizer` errors):** v0.11.0 default-ON promotions (`DS41_C1_ADAPT_DEPTH=1`, `DS41_C1_PLD=1`, `DS41_C1_PLD_STOCHASTIC=1`, `DS41_LMHEAD_PDL=1`, `DS41_KV_BATCH_SNAPSHOT=1`) vs v0.10.1 defaults: **Code `T=0` `+13.1%` (`133.3 → 150.8 tok/s`)**, **JSON `T=0` `+19.9%` (`147.7 → 177.1 tok/s`)**, **Prose `T=0` `+7.4%` (`93.4 → 100.4 tok/s`)**, **Stochastic `T=1.0` `+1.8%` (`85.7 → 87.2 tok/s`)**.
- **`speedbench` quick (`T=1.0`, thinking on):** `100.8 tok/s` geomean (`102.7 tok/s` median), median TTFT `118.2 ms`. `90/90` valid, `2/2` sentinels identical (`0.34%` drift).
- **`sparkDash` concurrent decode:** `157.2 tok/s` at 4 streams, `209.3` at 8, `283.4` at 16, **`407.2 tok/s`** at 32 (TTFT `419 ms`), **`502.4 tok/s`** at 64.
- **`sparkDash` cold prefill, synthetic prompts:** `12,699 tok/s` at 4K, `15,529` at 8K, `16,176` at 16K, `17,249` at 32K, **`17,626 tok/s`** at 64K (`3.82 s` TTFT), `17,588` at 128K, **`17,234 tok/s`** at 256K (`15.31 s` TTFT).
- **Abort storm:** 20 raw-TCP requests of 24K tokens aborted mid-flight, followed at once by 16 concurrent requests. `20/20` aborted, drained in `0.10 s`; `16/16` completed at `333.4 tok/s`, `0` leaked slots, `0` errors.
- **RealMark quick (`T=0`, thinking off, 21K ctx, prefix caching on):** **`1,806.3 · 98.5% (Grade A)`** (`3/3` tasks in `36.29 s`, `96.2 tok/s` decode, `0%` thinking leak).
- **Vision:** PNG check `PASS` (zero-copy default ON).

### Defaults

- **C=1 adaptive draft depth (`DS41_C1_ADAPT_DEPTH=1`, `DS41_C1_ADAPT_MAX_K=7`):** request-local two-stage controller (`K=5..7` default; pass `DS41_C1_ADAPT_MAX_K=8` explicitly for linear `K=8` with `M=9` `TreeCostV2` pricing and a 5% untested promotion gate) driven by right-censored Kaplan-Meier survival and frozen cost tables. Strictly bypassed whenever `live_request_count != 1`; `TVD=0` and `BINV=1` deterministic. Set `DS41_C1_ADAPT_DEPTH=0` to disable.
- **Indexed Prompt Lookup Decoding (`DS41_C1_PLD=1`, `DS41_C1_PLD_STOCHASTIC=1`):** allocation-free per-request 4-gram suffix ring index (`~640 KiB`, `W=65536`, committed history only) that replaces the legacy allocating copy drafter across requests and bypasses DSpark neural drafting on profitable `C=1` matches (`DS41_C1_PLD_MIN_MATCH=6`, `DS41_C1_PLD_MIN_TOKENS=3`), including lossless Shared-Gumbel `T > 0` (`top_p == 1.0 && top_k == 0`). Set `DS41_C1_PLD=0` / `DS41_C1_PLD_STOCHASTIC=0` to disable (note `DS41_C1_PLD=0` is the off switch for the indexed `C=1` PLD path; `DS41_COPY_DRAFT=0` disables legacy/`C >= 2` copy drafts).
- **Target LM head PDL (`DS41_LMHEAD_PDL=1`):** Blackwell `sm_121a` PDL chain for the target LM head (`M <= 16`, `0-ULP` bit-exact). Set `=0` to disable.
- **Batched speculative KV snapshot (`DS41_KV_BATCH_SNAPSHOT=1`):** collapses multi-slot speculative KV snapshots into a single batched kernel (`0-ULP` bit-exact), snapshotted immutably at runtime init and logged at startup. `DS41_DSPARK_PROLOGUE_COMMIT_FIX` (A1) and `DS41_MULTISLOT_SYNC_OPT` remain opt-in (`0`).
- **v0.10.1 fast-stack launcher defaults promoted into C++ and Rust:** `DS41_KV_VMM=1`, `DS41_CONC_UNIFY=1`, `DS41_PREFILL_SLICE_ADAPTIVE=1` (and derived `DS41_PREFILL_SLICE=1` / `DS41_STREAM_PACE=1`), `DS41_C1_TREE_COST_V2=1`, `DS41_C1_DUAL_CONF_CUTOFF=1`, and `DS41_GRAPH_NODE_PRIO=0` now match out of the box without launcher env overrides.

### Opt-in & Tuning

- **Independent RSAG helper spin window (`DS41_RING_RSAG_HELPER_SPIN_MS`, default `50` ms, `0..5000`):** tunes the Direct-MR RSAG helper worker pool active-spin window independently of proxy `DS41_RING_IDLE_SPIN_MS`.
- **Blocking decode completion sync (`DS41_DECODE_BLOCKING_SYNC=0`):** opt-in `1` creates targeted long decode/draft host completion events with `cudaEventBlockingSync` instead of busy-waiting.
- **Low-CPU / switchless tuning profile:** documented in [switchless-ring.md](docs/switchless-ring.md#opt-in-low-cpu-and-power-tuning).
- **C=1 speculation telemetry (`DS41_C1_SPEC_STATS=0`, test only):** rank-0 periodic and shutdown summary of `M`/`K` histograms, neural/PLD acceptance, and lookup timings.

### Observability & Fixes

- **Prometheus `/metrics`:** exports prompt token counters, completion outcome labels, TTFT histograms, and request duration histograms (`front`).
- **Switchless `ring4` vision staging:** gates local async vision admission and pinned injection-plan staging on the negotiated effective `vision_roce_bcast` cluster capability (`is_active()`), keeping `ring4` on the stock local vision path while falling back to TCP.

### Documentation

The README `speedbench` quick, `sparkDash` concurrent decode, `sparkDash` prefill, and `RealMark` quick tables were re-measured on v0.11.0 with the settings under Measured (all built-in defaults, zero manual performance overrides). The `speedbench longctx`, prefix-caching, `qeval`, and needle tables remain from the earlier verified releases.

## v0.10.1 — 2026-12-21

Native Vision is now **enabled by default** in both `ds41-serve` and `scripts/cluster_4x_start.sh`.

**Upgrading from v0.10.0:** no repacking and no protocol change (startup protocol revision stays 18, ABI version stays 3). Update both `scripts/cluster_4x_start.sh` and `ds41-serve` together on all four nodes (running an older `v0.10.0` launcher with `v0.10.1` `ds41-serve` will not pass `--no-vision` when `DS41_VISION=0`). The CUDA engine (`libds41_fast.so`) is unchanged from v0.10.0. Existing `rank0.ds41`..`rank3.ds41` packs already include all 266 vision tensors and bind them zero-copy (`0.00 MiB` extra weight RAM, `211.30 MiB` workspace, `0-ULP` invariance on text-only requests).

### Changes

- **Vision default ON:** `ds41-serve` and `scripts/cluster_4x_start.sh` (`DS41_VISION=1`) enable Native Vision automatically at startup.
- **Full v0.10 fast stack enabled by default in `scripts/cluster_4x_start.sh`:** `DS41_KV_VMM=1` (elastic CUDA VMM KV, ~18 GiB more free RAM/node at boot), `DS41_CONC_UNIFY=1` (unified C=2..64 decode), `DS41_PREFILL_SLICE_ADAPTIVE=1` (mixed prefill/decode), `DS41_C1_TREE_COST_V2=1`, `DS41_C1_DUAL_CONF_CUTOFF=1`, and `DS41_GRAPH_NODE_PRIO=0` are now set by `env_default` in the cluster launcher so out-of-the-box deployments match the benchmark numbers immediately. Any individual flag can still be overridden in `DS41_ENV` (e.g. `DS41_KV_VMM=0`).
- **Opt-out flag (`--no-vision`):** pass `--no-vision` to `ds41-serve` or `scripts/cluster_4x_start.sh` (or set `DS41_VISION=0` in `cluster.conf` for the launcher) for text-only serving without reserving the `211.30 MiB` vision workspace.
- **Backwards compatibility & strict conflict checks:** `--vision` remains accepted as an explicit flag; duplicate or conflicting flags (`--vision` + `--no-vision`, `--no-vision` / `DS41_VISION=0` + `--vision-pack` / `DS41_VISION_PACK`) are rejected at startup, and the launcher unsets inherited `DS41_VISION_PACK` on remote ranks.

## v0.10.0 — 2026-12-21

The fast decode and prefill paths of v0.9.0 are now on by default. New opt-in features for concurrent decode, elastic KV memory and mixed prefill/decode, plus `/v1/completions`, prompt scoring and tokenizer endpoints.

**Upgrading from v0.9.0:** no repacking. Rebuild and deploy `ds41-serve` and `libds41_fast.so` together on all four nodes (ring users: rebuild with `SPARKNET_DIR`). **The startup protocol revision is now 18: upgrade all four ranks together.** A cluster that mixes v0.9.0 and v0.10.0 ranks refuses to start. The ABI version stays 3. Every default is listed in [tuning.md](docs/tuning.md#shipped-defaults).

### Measured

Four nodes, no GLP vector, `--vision` loaded, `DS41_PREFIX_PARK=0`, optional CUDA 13.5.79 build with runtime `libcublasLt` 13.11.0.59, default flags plus `DS41_KV_VMM=1 DS41_CONC_UNIFY=1 DS41_C1_TREE_COST_V2=1 DS41_C1_DUAL_CONF_CUTOFF=1 DS41_GRAPH_NODE_PRIO=0`.

- **`speedbench` quick:** 100.8&nbsp;tok/s geomean (median 100.7), median time to first token 119.9&nbsp;ms. 90 of 90 runs valid, `T=1.0`, thinking on; 2 of 2 sentinels identical.
- **`sparkDash` cold prefill, synthetic prompts:** 12,578&nbsp;tok/s at 4K, 17,575 at 64K, 17,611 at 128K, 17,104 at 256K.
- **`sparkDash` concurrent decode:** 291.5&nbsp;tok/s at 16 streams (TTFT 372&nbsp;ms), 402.1 at 32, 492.5 at 64.
- **Abort storm:** 20 raw-TCP requests of 24K tokens aborted mid-flight, then 16 concurrent requests at once. 20 of 20 aborted, drained in 0.10&nbsp;s; 16 of 16 completed at 364.1&nbsp;tok/s in total, no leaked slots, no errors.

### Defaults

The six fast-profile optimizations of v0.9.0 and one new prefill path are on by default. Each was hardened for fault propagation and startup agreement, falls back to the previous path where it cannot run (for example below CUDA 12.3 or at low occupancy), and is turned off with `=0`.

- **Decode:** `DS41_C1_MOE_PDL_REDASYNC=1` (MoE W1/W3 overlaps W2), `DS41_DSPARK_MOE_M3_PDL=1` (single-stream Dual-PDL DSpark MoE chain).
- **Prefill:** `DS41_PREFILL_SWA_BOUNDARY_AG=1` (boundary-only SWA KV AllGather), `DS41_W2_DECOUPLED_TX=2` (decoupled W2 transmit, late RX fence), `DS41_PREFILL_PAIRED_32K_W1W3=1` (two adjacent 16K chunks read their routed experts once).
- **Prefill, new:** `DS41_PREFILL_28B_UNBLOCKED_C1=1`. Inside paired 32K, the second chunk's W2 no longer waits for the first chunk's per-layer drains. No extra VRAM.
- **Memory:** `DS41_PF_SCRATCH=1` (shared prefill scratch buffers).

### Kernels and CUDA 13.5

- **No stack, no spills** in the hot decode and prefill kernels `P17F`, `P24D-WS`, `p12`, `p17c_cert` and `z2b`. `P17F` went from 3,376&nbsp;B of stack to 0&nbsp;B and 55.4% fewer SASS instructions. A stack-free `sincosf_exact_nostack` gives the same bits as CUDA `sincosf` for all 2^32 inputs.
- **TMA `evict_first` L2 hints** on streaming loads.
- **Runtime `libcublasLt`:** 13.1.1.3 (CUDA 13.0) and 13.11.0.59 (CUDA 13.5) are both qualified. The library reads the version at startup and uses the GEMM split policy calibrated for it. Select one with `DS41_CUDA_LIB_DIR`. See [running.md](docs/running.md#optional-side-by-side-cuda-13579-build-ptx-9192).
- **`DS41_LMHEAD_PDL=1` (opt-in):** PDL chain for the target LM head at up to 16 rows.

### Opt-in (default `0`)

All are described in [tuning.md](docs/tuning.md). The ranks must agree on them at startup.

- **Concurrent decode (`DS41_CONC_UNIFY=1`):** one profile for 2 to 64 streams: a single-read wide `CertINT8` LM head up to 96 rows (0 ULP against the BF16 head), the DSpark M3 MoE chain up to 16 rows, and the profiled verify budget up to 64 streams. Measured: 32 streams 361.7 → 402.1–404.8&nbsp;tok/s (+11%), time to first token at 16 streams 755 → 372&nbsp;ms (−50%), 64 streams 492.5&nbsp;tok/s.
- **Elastic KV memory (`DS41_KV_VMM=1`):** KV pages are mapped in slabs on demand through CUDA VMM instead of all at boot, and cold slabs are returned. The address range stays fixed, so CUDA graphs stay valid. With the full 1M context, about 23.5&nbsp;GiB stay free per node at boot instead of about 5.8&nbsp;GiB (about 18&nbsp;GiB more). Tunables: `DS41_KV_VMM_*`.
- **Mixed prefill and decode (`DS41_PREFILL_SLICE_ADAPTIVE=1`):** a long prefill is split into slices of 1 to 7 layers, depending on the chunk width, and running streams decode between them.
- **Multi-slot decode sync (`DS41_MULTISLOT_SYNC_OPT=1`, or `DS41_DSPARK_PROLOGUE_COMMIT_FIX` and `DS41_KV_BATCH_SNAPSHOT` one by one):** fewer CUDA calls per decode step with several slots.
- **C2T calibrator:** `DS41_C1_C2T_CALIB=1` now applies only up to `DS41_C1_C2T_MAX_TEMP` (default `0.70`). `0` or a value above 10 removes the cap.
- **Vision Direct-MR broadcast (`DS41_VISION_ROCE_BCAST=1`):** image features go to the workers over registered RoCE memory instead of TCP. Bit-identical. Withheld automatically on a switchless `ring4`.

### APIs

- **`POST /v1/completions`:** text completion of a raw prompt (string or token IDs), streaming and not. `echo: true` with `logprobs: 1` scores the prompt: it returns the log probability of every prompt token. A scoring request waits until running generations finish, and new requests queue behind it.
- **`POST /tokenize` and `POST /detokenize`.**
- **`cache_salt`:** requests with different salts never share a cached prefix. **`ignore_eos`:** generation continues past the end-of-sequence token. Both on the OpenAI endpoints only.
- **Constrained JSON (`DS41_JSON_SCHEMA=1`, opt-in):** `response_format` and `text.format` of type `json_schema` or `json_object` are enforced during decoding, including drafted tokens. With the default `0`, `response_format` is ignored on chat completions and a non-`text` `text.format` is rejected with HTTP `400`.

See [running.md](docs/running.md#completions-tokenizer-and-request-options).

### Startup Agreement

- **Protocol revision 18.** The digest now also covers the new default-on paths, the C1 dispatch and DSpark control flags, and every opt-in feature above when it is on.

### Fixes

- **Fault propagation:** partial LPT tickets are cleared on a fault, a transport abort is published before GPU drains, step faults latch, and the worker abort order of vision, scoring and grammar steps is fixed.
- **Control path:** unified TCP deadlines per command type; a worker poll that is interrupted by a signal no longer uses up its zero-timeout probe.
- **Engram:** the host-to-device fence records whether it waits on an event or on the stream, so a failed event record cannot accept a stale completion.
- **cuBLASLt:** no allocations during live serving; all MoE and debug CUDA calls are checked.
- **Vision:** suspended vision slices shut down cleanly; the worker vision watchdog only covers incomplete transfers.

### Tests

- GPU tests: the stack-free `P17F` reducer (0 ULP), `sincosf_exact_nostack` against CUDA `sincosf`, and the Bayes Top-16 probabilities (at most 32 ULP between GPU and libm `expf`/`logf`).
- Host tests: elastic KV pool, multi-slot sync, sync options, concurrent-decode profile, constrained JSON, Vision Direct-MR broadcast. Rust tests cover the new endpoints and request fields.

### Documentation

The README `speedbench` quick, `sparkDash` concurrent decode and `sparkDash` prefill tables were re-measured on v0.10.0 with the settings under Measured. The concurrent decode table was v0.8.0 on the default build before, so the two are not directly comparable. The `speedbench longctx`, prefix-caching and quality tables were not re-measured and are still the v0.8.0 measurements on the default build. The README figure for the 64K follow-up turn comes from the prefix-caching table.

## v0.9.0 — 2026-12-21

Faster single-stream decode and cold prefill, less prefill memory, a stricter startup agreement between the four ranks, and transport fixes. The largest gains are opt-in and off by default.

**Upgrading from v0.8.0:** no repacking. Rebuild and deploy `ds41-serve` and `libds41_fast.so` together on all four nodes (ring users: rebuild with `SPARKNET_DIR`). The startup protocol revision is now 17, so a node with another version is refused at startup. The ABI version stays 3. Every default is listed in [tuning.md](docs/tuning.md#shipped-defaults).

### Measured

Four nodes, no GLP vector, `DS41_PREFIX_PARK=0`, optional CUDA 13.5.79 build with runtime `libcublasLt` pinned to 13.1.1.3, and the opt-in flags `DS41_C1_MOE_PDL_REDASYNC=1 DS41_DSPARK_MOE_M3_PDL=1 DS41_PF_SCRATCH=1 DS41_PREFILL_SWA_BOUNDARY_AG=1 DS41_W2_DECOUPLED_TX=2 DS41_PREFILL_PAIRED_32K_W1W3=1`. **These are not the numbers of the default build and settings.**

- **`speedbench` quick:** 100.1&nbsp;tok/s geomean (median 101.2, aggregate 98.4, 2.90 tokens per step), median time to first token 121.4&nbsp;ms. 90 of 90 runs valid, `T=1.0`, `top_p=1.0`, thinking on; 2 of 2 sentinels byte-identical, 0.496% drift.
- **`sparkDash` cold prefill, synthetic prompts:** 12,703&nbsp;tok/s at 4K, 17,514 at 64K, 17,201 at 256K. The README has the full table.

Four-node A/B/B/A runs with a GLP vector (v0.8.0 → v0.9.0):

- **Single-stream decode, 144 prompts:** 87.7 → 93.3&nbsp;tok/s end-to-end wall throughput (+6.4%).
- **Cold prefill on real text, 4K to 72K, chat, code and prose:** faster in all 12 cells, +1.3% to +6.8% (+5.4% at 32K, +6.4% chat and +6.8% prose at 72K).

### Defaults

- **`DS41_C1_TREE_MAX_FORKS`: `4` → `1`.** At most one fork branch in the C1 renewal tree.
- **Auto ping-pong prefill starts at 7,168 rows** (was 3,584), and **`DS41_PP_M1_P24B`: `1` → `0`.** This recovers about 61&nbsp;ms at 4K (+18%).
- **`DS41_PREFILL_CQSP64_ALL_CHUNKS=1`:** the CQSP-64 encoder prefill path runs on all eligible chunks, not only the first. `0` restores the previous behaviour.
- **`DS41_MHC_SHARDED=1`:** rank-sharded attention mHC projection in decode.
- **`DS41_KV_WRITE_SIDE_STREAM=1`:** compressed KV source writes in decode run on the side stream. Same kernels, inputs and buffers; output is bit-identical. `0` keeps them on the main stream.
- **`DS41_GRAPH_NODE_PRIO=1` (new):** decode and draft CUDA graphs use stream node priority. `0` restores default stream priorities.
- **Engram hot cache:** `DS41_ENGRAM_CACHE_MIB` accepts up to 24,576&nbsp;MiB (24&nbsp;GiB) per rank. The default stays `8192`.

### Opt-in (default `0`)

All are described in [tuning.md](docs/tuning.md). The ranks must agree on them at startup.

- **Decode:** `DS41_C1_MOE_PDL_REDASYNC` (MoE W1/W3 overlaps W2), `DS41_DSPARK_MOE_M3_PDL` (single-stream Dual-PDL MoE chain), `DS41_C1_C2T_CALIB` (30-parameter acceptance calibrator for `T > 0`).
- **Prefill:** `DS41_PREFILL_SWA_BOUNDARY_AG` (boundary-only KV AllGather), `DS41_W2_DECOUPLED_TX` (`1` or `2`, decoupled W2 transmit), `DS41_PREFILL_PAIRED_32K_W1W3` (two adjacent 16K chunks read their routed experts once; about 169&nbsp;MiB more scratch per rank).
- **Memory:** `DS41_PF_SCRATCH` shares prefill scratch buffers between phases. Measured on four nodes: about 864&nbsp;MiB less per rank, 3.3 to 3.4&nbsp;GiB across the cluster.
- **Thermal:** `DS41_HOST_WFET` uses ARM64 `WFET` timed waits in host polling loops. Timing only; falls back to spinning where the CPU lacks the feature.
- **CUDA 13.5.79 build:** an optional side-by-side toolchain that enables the PTX 9.1/9.2 quantization, dequantization and reduction paths. CUDA 13.0.88 stays the default, and the runtime `libcublasLt` stays 13.1.1.3. See [running.md](docs/running.md#optional-side-by-side-cuda-13579-build-ptx-9192).

### Startup Agreement

- **Protocol revision 17.** The digest all four ranks compare at startup now covers the new transport, prefill and decode settings, including the opt-in flags above. Ranks that differ refuse to start instead of running mixed paths.
- Kernel launches, stream joins and collectives on the new paths are checked, and a failure on one rank is reported on all ranks.

### Fixes

- **Direct-MR receive:** a receive buffer could be overwritten one step late. The holes are closed.
- **Switchless ring with `sparknet` v0.9.0 or later:** the relay thread could sleep through data from a neighbor when `host_wake` was on. `ds41-fast` now forces `host_wake=0` on `ring4` for these versions. The relay polls every ≤3&nbsp;ms when idle. See [switchless-ring.md](docs/switchless-ring.md).
- **Tool loops with `<system-reminder>` text:** a `user` message that holds only tool results and `<system-reminder>` blocks continues the tool loop instead of starting a new user turn, so reasoning and the cached prefix are kept. See [running.md](docs/running.md#prompt-format).
- Eight prefill kernels no longer spill their phase masks to the local stack.

### Tests

- **Abort storm:** 20 raw-TCP requests of 24K tokens aborted mid-flight, followed at once by 16 concurrent requests. 20 of 20 aborted, drained in 0.10&nbsp;s; 16 of 16 completed at 348.3&nbsp;tok/s in total, no leaked slots, no errors.
- `tools/scan_sm121_binary.py` checks the built library against the reviewed `sm_121` instruction list.
- Host tests follow the 7,168-row ping-pong threshold and the new shipped defaults.

### Documentation

The README `speedbench` quick and `sparkDash` prefill tables were re-measured on v0.9.0 with the build and flags listed under Measured. The `speedbench longctx`, `sparkDash` concurrent decode, prefix-caching and quality tables were not re-measured and are still the v0.8.0 measurements on the default build. The README figures for 16 and 64 streams and for the 64K follow-up turn come from those tables.

## v0.8.0 — 2026-12-19

Prompts that match the official encoder, the OpenAI Responses API, image conversations that stay cached, earlier first tokens, and typed errors instead of output from damaged state.

**Upgrading from v0.6.0 / v0.7.x:** no repacking. Rebuild and deploy `ds41-serve` and `libds41_fast.so` together on all four nodes; a node with another version is refused at startup. Two changes alter output on purpose: prompt encoding for multi-turn, tool and system messages, and, without a GLP vector, the rounding of some prefills (see Prefill). Every default is listed in [tuning.md](docs/tuning.md#shipped-defaults).

### Prompt Format

**Chat and Anthropic prompts now match the official DeepSeek-V4.1 encoder** (`encoding/encoding.py` of the 1214 checkpoint) in text, control tokens and token IDs. Before, 40 of 54 test conversations differed or failed; now all of them match, and so do 40,000 random ones. A running conversation whose prompt changes misses the prefix cache once, on its first turn after the upgrade.

- **Parallel tool results follow the order of the calls**, with their images. The format carries no call IDs, so results sent in another order could be matched to the wrong call.
- Without declared tools, reasoning of earlier turns is dropped.
- Tool results and the user text after them, and consecutive user messages, form one turn.
- A second system or `developer` message keeps its own `<｜System｜>` token.
- Arguments in the history are written as `[1, 2]`; arguments that are not an object are kept.
- Tool namespaces, `latest_reminder`, and message-level `tools`, `response_format`, `task` and `wo_eos` work. See [running.md](docs/running.md#prompt-format).

### Numerical Quarantine

- **A request whose state or logits contain NaN or Inf ends with a typed error** (`numerical_fault`). Such a row used to count as "no candidate" and a token was emitted anyway. The slot is reset on all ranks; its state is never parked, shared or stored, and a cached donor it started from is dropped. Other requests continue. `ds41_numerical_faults_total` counts them. See [running.md](docs/running.md#numerical-faults).
- Every rank logs each report (`numerical fault rank=R ...`) and `fault reporting on rank=R` at startup.
- In the opt-in block and token verification modes, a substitute draw after a residual that rounded to zero is logged. Only a step without any valid token ends the request.
- **Router rows without six eligible experts** left an expert ID out of range, and the packer then wrote through an unset offset. Such a row now gets valid experts with weight 0, and every rank logs it. This needs NaN in the row's hidden state (router scores are never negative), which the KV and sampling checks above report, so the router itself never ends a request. Normal rows keep their result: all router variants, the certified ones included, gave identical experts and weights before and after the change on one GB10.

### Prefix Cache

- **Images (`DS41_PREFIX_XMODAL`, default `1`, with `--vision`):** adding, replacing or removing a screenshot no longer discards the cached text before it. Reuse ends before the first image that differs, and at the first 16K cold chunk that holds an image in only one of the two prompts. Image conversations are cached like text.
- **Image feature cache (`DS41_VISION_CACHE_MIB`, default `256`):** a repeated image skips decoding and the encoder. It only uses memory above a reserve and shrinks under pressure. See [vision.md](docs/vision.md#prefix-reuse-and-feature-cache).
- **NVMe tier (`DS41_NVME_KV`, default `0`, experimental):** idle conversations are stored in a private file on each node and read back after an eviction or a clean restart. **They are written unencrypted.** Every byte is checked against a checksum and all ranks must agree. Image conversations are not stored. Validated on four nodes: the qualification passed (23 state comparisons against a cold reference). See [running.md](docs/running.md#nvme-tier-optional).

### Concurrent Decode

- **Profiled verify budget (`DS41_PROFILED_BUDGET`, default `0`):** picks the verify batch size with the most expected tokens per millisecond from a measured cost table. Off until it is validated on four nodes.

- **Post-arrival L2 prefetch (`DS41_L2PF_WINDOWS` bit `16`; the default mask is now `31`):** in decode steps of 17 to 32 rows, the prefetch of the next layer's attention weights continues for up to 60&nbsp;µs after the MoE AllReduce has landed. Only prefetch hints are issued. On one GB10 with a simulated network it saves about 5.4&nbsp;µs per layer. `15` restores v0.7.9. After an idea from MiaAI-Lab (`fab1e46`).

### Single-Stream Decode

- **Router selection (`DS41_ROUTER_SORT4`, default `1`)** uses integer keys and sorted groups of four, and the **Engram gate (`DS41_ENGRAM_GATE_FAST`, default `1`)** a precomputed weight product. Both select or compute the same values as the previous kernels in a bit-for-bit comparison on one GB10. `0` restores the previous kernel.
- **Long-context index selectors** refine only the keys in the winning histogram bin. Always on; one more scratch buffer of 8&nbsp;MiB per rank at a 1M context limit. Compared with a CPU reference on one GB10.

### Prefill

- **Early first tokens (`DS41_EARLY_PUBLISH`, default `1`):** a first token is sent as soon as it is sampled instead of at the end of the engine step. A/B/B/A on 4 nodes: time to first token of a 60-token prompt fell from 133 to 103&nbsp;ms next to 1 live stream, 147 to 107&nbsp;ms next to 4 and 197 to 123&nbsp;ms next to 15. The second token follows later by about the same amount. A single request is unaffected, and outputs of single requests are identical.
- **Split Engram L1 reads (`DS41_ENGRAM_READ_RINGS`, default `4`):** in the first chunk of a prompt the GPU waits for the slowest rank to read its layer-1 Engram rows. Reads of 4,096 rows or more are now split over four readers. Every row lands at the same address, and a failed split is repeated on the single reader. Costs 48&nbsp;MiB of host memory per node. `1` restores the single reader.
- **Ping-pong prefill with a GLP vector (`DS41_PP_GLP`, default `1`):** a `hc_fold_pre_engram` vector no longer forces single-batch prefill for chunks of 7,168 rows or more. Both paths give identical bits for chunks of 4,096 rows or more in the four-rank GPU test. `0` restores the single-batch path. See [glp.md](docs/glp.md).
- **One kernel for the input of layer 20:** single-batch prefill used a fused kernel there that rounds a few elements differently from ping-pong prefill, and a conversation can mix both paths. Both now use the same kernel. Prompts with a chunk of 1,025 to 3,583 rows, and prompts with images, can therefore change slightly. Nothing changes where a GLP vector steers layer 19. This is the only cause of the cold-prefill hash differences from v0.7.9 without GLP: 46 of 120 qualification prompts matched, and reverting only this commit restored 120 of 120.
- **One memory barrier per W2 ticket release (`DS41_W2_ONE_FENCE`, default `1`):** the split W2 kernel of 16K prefill chunks used two. Output is bit-identical. About 3&nbsp;ms per 16K chunk (1% of this kernel's time) in a single-node kernel replay with expert routes from real text; not measured on four nodes. `0` restores two.
- **Prefill kernels (`DS41_RING_WIDE_COPY`, `DS41_ENGRAM_GATE_PREFILL`, `DS41_PREFILL_MHC_PIPE`, `DS41_PP_P39E_ROUTER`, all on by default):** wide AllGather copies (`0` one load in flight per thread, `1` eight, `2` also unpacks each peer as its phase lands), a faster Engram gate kernel in prefill, read-ahead mHC kernels and four-row top-6 router blocks in the packed ping-pong encoder path. Output bits are identical in all 30 test cells with and without GLP. On real text a chunk saved 13&nbsp;ms at 16K, 63&nbsp;ms at 64K (1.5 %) and 254&nbsp;ms at 256K (1.6 %) without GLP; with GLP, 64K saved 22&nbsp;ms (0.5 %) and 256K 124&nbsp;ms (0.7 %).
- **Layer-sliced prefill (`DS41_PREFILL_SLICE`, default `0`, experimental):** a long prefill can be suspended between encoder layers so that running streams keep producing tokens. Decode turns are scheduled from the tokens each stream has in reserve, and the server paces streaming responses while a long prompt waits. Not yet validated on four nodes. See [tuning.md](docs/tuning.md#layer-sliced-prefill-default-on-since-v0110).

### APIs

- **`POST /v1/responses`** (OpenAI Responses API), streaming and not, with `GET` and `DELETE`: text and images, function and custom tools, reasoning text, usage. `previous_response_id` continues or branches a conversation kept in memory on rank 0; chaining gives the same prompt as sending the whole conversation. Parameters the server cannot honour are rejected or listed in the response. The server has no authentication: anyone who can reach it with a response ID can read that conversation. See [running.md](docs/running.md#responses-api).
- **Tool-call markers count only as tokens.** Text that spells out the tool syntax or `</think>` stays text, also inside a real argument. A call with a repeated parameter, or a marker inside a header, never completes.
- New optional C symbols: `ds41_engine_step_early`, `ds41_engine_submit_images`, `ds41_engine_idle_tick`, `ds41_engine_set_stream_slack`. **The ABI version is now 3:** `ds41-serve` and `libds41_fast.so` of different releases refuse to start together and say why. The startup protocol revision is 16.

### Switchless Ring (opt-in build)

- Startup prints what each ring cable uses and warns about cables that run at half rate, a small MTU, ends that do not match in the map, and sparknet v0.9.x. Maps that could never start now fail with a clear message. Not tested on a real ring. See [switchless-ring.md](docs/switchless-ring.md).

### Fixes

- Accept JPEGs with one extra stuffed FF byte emitted by jpeg-js on byte-aligned scans (thanks @xiongyidxx, #23).

- **Engram startup on a slow disk:** the short disk probe at startup could run out of time and leave a reader that fails every read. The engine now continues without the padding the probe decides on.

### Credits

Ideas and prior work, reimplemented here: **MiaAI-Lab** (early publication, request quarantine, marker provenance, the disk tier, interruptible prefill with `@habituallyidle`), **Christopher Owen** (`spark-ds41f`: provenance, quarantine, layer yields), **Jason** (`@jasonchen18616`, `dsgb10`: response history, image-aware session forks, feature cache, long-read scheduling, streaming tool rules), **DeepSeek** (DeepGEMM, TileKernels, DeepSelect, DeepInfer). Details in [CREDITS.md](CREDITS.md).

### Tests

- `test_shipped_defaults_host` checks the shipped defaults against the table in [tuning.md](docs/tuning.md#shipped-defaults) and requires every test switch to be off.
- New host tests: early publication, numerical guard, image prefixes, prefill slicing, the NVMe tier, the profiled budget, Engram read rings. New GPU tests: `test-numeric-quarantine-gpu`, `test-kernel-micro-gpu`, `test-indexer-select-gpu`, `test-glp-pingpong-gpu`, `test-prefill-slice-gpu`.

### Documentation

The README long-context, sparkDash decode, prefix-caching, prefix-resume and RealMark quick tables, and the `qeval` result, were re-measured on v0.8.0. The speedbench quick, sparkDash prefill and remaining quality rows are still v0.7.9 measurements. The sparkDash 1-stream row is the median of 10 runs on v0.8.0. The v0.8.0 four-node qualification re-measured speed and prefill against v0.7.9: single-stream and concurrency stayed within the A/A spread, and cold prefill on real text was faster (with GLP +6.0 to +7.3%, without GLP +1.5 to +1.7%). The `exact`, `speed`, `public` and `prefill` gate parts passed on build r18 (7cd8ac8) with zero numerical faults in every candidate arm. The NVMe tier (experimental, default off) passed on four nodes (23 state comparisons against a cold reference).

**Correction:** the RealMark score 1,898.1 in the v0.7.9 README came from an early v0.7.9 build, before the final cache exactness rules, and was wrongly kept there. Under the same conditions the final v0.7.9 gives 1,743.3 and v0.8.0 1,759.7. The README keeps 1,756.2, the v0.8.0 quick run.

## v0.7.9 — 2026-12-18

Correctness fixes for prefill and prefix caching, +13–18% aggregate decode when requests do not start together, a prefix cache that survives cancels and side requests, and L2 prefetch in the decode wait windows.

**We recommend that everyone on v0.6.0–v0.7.8 updates.** No repacking is needed. Rebuild **both** `ds41-serve` and `libds41_fast.so` and deploy them together on all four nodes. Nothing warns you if only the library is new: a v0.7.8 `ds41-serve` loads it, but has no SSE keepalive and reports no cached tokens. See [running.md](docs/running.md#upgrading-from-v060-or-v07x).

### Correctness

- **Some tokens could be prefilled without their Engram vector (v0.6.0–v0.7.8).** For certain prefill chunk sizes, a few tokens that repeat an earlier 4-gram got an all-zero Engram vector at layers 1 and 14 instead of their own. Cold prefills were affected as well as cached, resumed and grouped ones, with default settings and without any error.
  - **Cause:** Engram rows are projected in blocks of 2,048, and in parallel prefill each rank loads only its own quarter of the chunk. If a rank owned at most 8 rows of a block, the 4-gram deduplication could copy a repeated row from a position that belongs to another rank, which is zero on this one.
  - **How often:** only prefill chunks of more than 1,024 rows, and under 1% of the sizes up to 16,384 (for example 2,717–2,728 or 8,173–8,188 rows; the exact set depends on the prefill mode). Within such a chunk, at most 8 rows per block and rank are exposed, and only if they repeat an earlier 4-gram. For evenly spread prompt lengths we estimate 0.3–0.6% of prefills. Real traffic was not measured.
  - **Effect:** the affected tokens miss one input at two layers, so the output can differ from a correct prefill. On four nodes, with 60 cold prompts constructed to hit the affected sizes, 30 gave a different text before the fix and none after it. This is not a rate for normal use. We have not seen failures, and did not measure the effect on quality.
  - **Evidence:** traced on four nodes, in builds whose code on this path equals v0.7.8. That v0.6.0–v0.7.7 have the same fault follows from their code and from the host model of the planner, not from runs of those versions.
  - **Fix:** a block that contains rows of other ranks is no longer deduplicated. `test_engram_sp_dedup_host` checks every chunk size from 1,025 to 16,384. With the fix, the state after all 60 prompts equals that of a prefill without deduplication on all four ranks. Until you can update, `DS41_ENGRAM_DEDUP_P24D=0` avoids the fault, at no measurable cost in time to first token.
- **Short follow-up turns could differ from a cold prefill (prefix caching, default since v0.7.6, opt-in before).** A continuation of at most 1,024 new rows after a cached prefix ran the small-batch kernels, while a cold prefill computes the same rows in a larger chunk with other kernels. The results are not bit-identical, so the `0-ULP` claim for prefix caching did not hold for such turns. A cached checkpoint is now continued only if every recomputed row runs in the same kernel class as in a cold prefill, with at least 4,096 rows per chunk. Anything shorter goes to prefix resume, or to a cold prefill below about 5.1K tokens.
  - **Cost:** a short turn at 30–100K tokens of context takes about 0.3–0.6&nbsp;s longer to its first token than before. Sending the identical prompt again still reuses the whole prefix.
  - The 4,096-row minimum is a precaution, separate from the Engram fix. See the [exactness rule](docs/running.md#exactness-rule).

- **Known limitation: layer 20 can round differently without a GLP vector.** Ping-pong and single-batch prefill compute the input norm of layer 20 with different kernels. Prompts that are prefilled together, chunks with images, and prefills without room for the ping-pong buffers take the single-batch path, so their output can differ from that of a single cold prefill of the same prompt. This is rounding, not wrong data. Changed in v0.8.0.

### Concurrent Decode

- **No draft limit for requests ahead of their peers:** `DS41_B18_LEAD_CUTOFF=0` and `DS41_B18_STRAGGLER_FLOOR=1` are now the built-in defaults (were `16` and `0.02`). The old rule gave no drafts to a request more than 16 tokens ahead of another one with a similar `max_tokens`, which is most requests when they do not start together.

Two A/B pairs on 4 nodes, T=0, requests starting 0.7&nbsp;s apart, production configuration with a GLP vector:

| Concurrent requests | Before | v0.7.9 defaults | Change |
| ---: | ---: | ---: | ---: |
| 2 | 111.8&nbsp;tok/s | 127.7&nbsp;tok/s | +14% |
| 4 | 148.0&nbsp;tok/s | 174.7&nbsp;tok/s | +18% |
| 8 | 197.3&nbsp;tok/s | 223.0&nbsp;tok/s | +13% |
| 16 | 255.2&nbsp;tok/s | 302.0&nbsp;tok/s | +18% |

Output hashes were identical (189/189 requests). Streams that start together gain 1–2%, and a single stream is unaffected.

### Prefix Cache

This work started from a user report about caching of large prompts.

- **A cancelled request keeps its cache (`DS41_PREFIX_CANCEL_PARK`, default `1`).** After a stop, disconnect or timeout, the conversation's cached prefix stays available. A cancelled cold prefill keeps the chunks it finished, so a retry resumes from them.
- **A cache hit no longer takes the conversation away from others (`DS41_PREFIX_SHARE`, default `1`).** The request runs in a new slot that shares the cached pages, so retries, side requests and concurrent requests over one prefix all hit.
- **Limits:** up to `DS41_PREFIX_CHAIN_MAX` (`4`) cached states per conversation and `DS41_PREFIX_CKPT_HOST_MIB` (`256`) of host memory per rank for checkpoints. Under memory pressure the least recently used conversation is evicted first.
- **Metrics:** `ds41_prefix_requests_total{outcome=...}`, reused and prefilled tokens, cancel parks, shared adoptions and `ds41_prefix_gate_redirects_total{reason=...}`.

### API

- **Cached tokens in `usage`:** OpenAI `prompt_tokens_details.cached_tokens` and Anthropic `cache_read_input_tokens`. **Anthropic `input_tokens` now excludes the cached part**, as in Anthropic's API; add both fields for the prompt length.
- **SSE keepalive (`DS41_SSE_KEEPALIVE_SECS`, default `10`, `0` = off):** while no token has arrived, streams send an Anthropic `ping` event or an SSE comment line, so long prefills do not hit client or proxy idle timeouts.

### Single-Stream Decode

- **Wait-window L2 prefetch (`DS41_L2PF_WINDOWS`, default `15`):** v0.7.8 moved the deferred mHC projection out of the AllReduce windows, so decode now spends those windows, and the q AllGather wait, waiting on the network with DRAM idle. The waiting kernel's spare warps prefetch the weights read next and stop when the collective lands:
  - the q AllGather wait prefetches this layer's wq_b slice (bit `1`, new);
  - the attention AllReduce wait prefetches the router gate, then shared_w1 (bit `2`; was shared_w1 + shared_w3);
  - the MoE AllReduce wait prefetches the next layer's wq_a + wkv slices (bit `8`; was wq_a + wq_b). It keeps the old wq_b span for any layer whose q AllGather cannot take the bit-`1` prefetch (for example `DS41_DECODE_FUSED=0`, Direct-MR off, or a mask without bit `1`), so no configuration prefetches less than v0.7.8.
- **Attention-core prefetch on by default (`DS41_ATTN_WINDOW_L2PF`, default `1`):** the first 2&nbsp;MiB of wo_a are prefetched on the aux stream during the attention core, 1 CTA paced at 128&nbsp;ns per line, with the `evict_normal` hint (bit `4`; was `evict_last`). The new defaults are `DS41_ATTN_L2PF_MB=2`, `DS41_ATTN_L2PF_CTAS=1`, `DS41_ATTN_L2PF_PACE_NS=128` (were `9`, `2`, `0`).
- The attention-core prefetch's nominal duration is capped at 48&nbsp;µs, so that a slow pace or a large `DS41_ATTN_L2PF_MB` cannot hold the aux stream past the window. Bulk (Z2B) prefetch chunks are 16-byte aligned multiples of 16 inside the blob, and the kernel re-checks this. With `DS41_CERT_INT8_ROUTER=1`, bit `2` prefetches the INT8 screen matrix instead of the bf16 gate.
- Only prefetch hints are issued: no store, no change to any compute kernel's inputs, and no collective added, removed, reordered or resized. Output is therefore bit-identical, and the settings are not part of the startup agreement. Set `DS41_L2PF_WINDOWS=0 DS41_ATTN_WINDOW_L2PF=0` to restore v0.7.8. Init prints the effective mask and budget on every rank.
- `DS41_RING_WAIT_L2PF_SKIP_WHEN_MHC_DEFERRED=1` no longer skips the prefetch in a window whose mHC projection runs on the side stream (decode, or prefill with `DS41_MHC_SIDE_STREAM_PREFILL=1`).

- **Early decode work (`DS41_EARLY_WORK`, default `15`):** parts of a decode step start before the critical path needs them. Kernels and inputs are the same, so output is bit-identical.
  - Layer 14's Engram projection runs on a side stream during layers 1–13, and its all-gather uses the host links (bit `1`, steps of at most 16 rows).
  - The DSpark window entries of all verify rows are computed right behind the verify pass, while the host accepts; the commit only copies the accepted ones (bit `2`, steps of at most 16 rows).
  - Weights that are read next are prefetched into L2 while the GPU waits for layer 1's Engram rows (bit `4`) and between the draft and the verify pass (bit `8`).
  - `0` turns it off. Bits `1` and `2` move collectives, so all ranks must use the same value (checked at startup). See [tuning.md](docs/tuning.md#decode-kernel--pipeline-defaults).

Measured on 4 nodes with the production configuration and a GLP vector, v0.7.9 without early decode work against v0.7.9:

| Workload | Without | v0.7.9 | Change |
| :--- | ---: | ---: | ---: |
| Python, T=0, 1 stream | 144.2&nbsp;tok/s | 146.2&nbsp;tok/s | +1.3% |
| Korean prose, T=0.7, 1 stream | 75.4&nbsp;tok/s | 75.8&nbsp;tok/s | +0.5% |
| Proof, T=1 with thinking, 1 stream | 88.9&nbsp;tok/s | 89.9&nbsp;tok/s | +1.1% |
| 4 streams, starting 0.7&nbsp;s apart | 175.4&nbsp;tok/s | 177.5&nbsp;tok/s | +1.2% |
| 16 streams, starting 0.7&nbsp;s apart | 305.9&nbsp;tok/s | 307.4&nbsp;tok/s | +0.5% |

A single stream gains 1.0% on average (A/B/B/A). Two runs of the same build differ by 0.74%, so the gain is small but above the spread. The results with 4 and 16 streams are one run per build, so they only show that nothing got slower. Output hashes were identical in every run, also with `DS41_EARLY_WORK=0` and `15` on the same build.

The L2 prefetch was measured earlier, without early decode work. Three A/B/B/A windows on 4 nodes with the production configuration, against v0.7.8 or the same build with the prefetch off:

| Workload | Off | v0.7.9 | Change |
| :--- | ---: | ---: | ---: |
| Python, T=0, 2,048 tokens | 142.1&nbsp;tok/s | 144.2&nbsp;tok/s | +1.5% |
| Korean prose, T=0.7, 2,048 tokens | 74.6&nbsp;tok/s | 74.8&nbsp;tok/s | +0.3% |
| Proof, T=1 with thinking, 3,072 tokens | 88.2&nbsp;tok/s | 89.1&nbsp;tok/s | +1.1% |

The gain is close to the run-to-run spread: in one of the three windows Python was 1% slower. Output hashes were identical in every run. Decode at 4 and 8 concurrent streams and cold-prefill time to first token were unchanged.

### Documentation

- [Switchless ring](docs/switchless-ring.md#cable-and-address-plan): the address plan was wrong. Each cable needs **two** subnets, one per PCIe function of the port. With the old plan, only one function per port had an address, which is about half of the link rate. If you set up a ring from it, please check yours.
- **Builds behind the README figures:** the concurrency, long-context, prefix-caching and prefix-resume tables were measured on the final v0.7.9 build. The single-stream `speedbench` table, `sparkDash` prefill, RealMark, qeval and the live checks come from a release candidate without the Engram fix, the prefix-cache changes, the two concurrency defaults and early decode work. Early decode work adds about 1% to a single stream, so the candidate's single-stream figures should be slightly low.
- The README's 16K and 64K decode figures are now the mean of 3 documents. Before, they came from one document, measured with v0.6.0 (99.0 and 100.1&nbsp;tok/s). On that same document v0.7.9 gives 97.0 and 107.7&nbsp;tok/s.
- [quality.md](docs/quality.md#2-reference-parity) now states that sparse-attention index scores are ranked in FP32, while the official `inference/model.py` ranks them in BF16. The engine has not changed here.

### Tests

- New host tests: `test_engram_sp_dedup_host`, `test_prefix_gate_host`, `test_prefix_share_host`, `test_prefix_cancel_park_host` and `test_prefill_thresholds_host`. `make test-prefill-m-invariance-gpu` compares chunk layouts with four in-process ranks on one GB10. `test_default_flags_parity_host` checks the new decode defaults in both places that use them.
- `test_early_work_host` covers the mask, row limits and commit bookkeeping of early decode work. `make test-early-work-gpu` compares it bit for bit with the serial order on one GB10.
- `test_l2pf_windows_host` (also under ASan) covers the mask parser and defaults, the per-window row limits, the wq_b slice on the TP4 shapes, the gate-first order and the skip rule. `test_default_flags_parity_host` and `test_p20bd_l2pf_router_host` check the new defaults and off switches. `make test-l2pf-windows-gpu` checks, on GB10, the q AllGather wait with a prefetch span (eager and captured graph), stop on arrival, the timeout path, the read time saved per window, and the bulk path with both hints over misaligned bases and odd sizes.

## v0.7.8 — 2026-12-18

Faster single-stream decode: the deferred mHC projection runs on its own CUDA stream.

**Upgrading from v0.6.0 / v0.7.x:** no repacking. Rebuild and deploy `ds41-serve` and `libds41_fast.so` together on all four nodes. See [running.md](docs/running.md#upgrading-from-v060-or-v07x).

### Single-Stream Decode

- **mHC side stream (`DS41_MHC_SIDE_STREAM`, default `1`):** the deferred mHC projection (Pass 17B, `DS41_MHC_BEHIND_AR=1`) is issued on a dedicated CUDA stream instead of inside the attention and MoE AllReduce windows, and those windows now only wait on an event. In mode `1` the attention projection is forked after the q path, so it overlaps the attention core, and the FFN projection is forked at FFN entry. Same kernel, inputs and buffers, and no collective is added, removed or reordered, so output is bit-identical. The side stream is used only in decode; prefill keeps the single-stream order because an earlier A/B showed slower TTFT on short prompts with it on.
- Set `DS41_MHC_SIDE_STREAM=0` to restore the previous behaviour. `2` forks only the attention projection; `3` forks the attention projection at layer entry and the FFN projection at FFN entry. Unset or empty means `1`; any other value turns it off and logs a warning. Init logs the effective mode on every rank, and falls back to `0` with a warning if the stream or its events cannot be created. It is not part of the startup agreement because ranks may differ without changing results.
- `DS41_MHC_SIDE_STREAM_PRIO=low` creates the side stream at the least priority (default: greatest). Decode CUDA graphs are instantiated without node priorities, so the priority applies to eager (non-graph) decode only.
- While the side stream is on, the P38A profiler's `mhc_inclusive`/`deferred` under-report; profile with `DS41_MHC_SIDE_STREAM=0` to measure the projection.

On 4 nodes, an A/B/B/A run against v0.7.7 with the production configuration (BINV, GLP loaded):

| Workload | v0.7.7 | v0.7.8 | Change |
| :--- | ---: | ---: | ---: |
| Python, T=0, 2,048 tokens | 143.1&nbsp;tok/s | 144.5&nbsp;tok/s | +1.0% |
| Korean prose, T=0.7, 2,048 tokens | 74.2&nbsp;tok/s | 75.3&nbsp;tok/s | +1.5% |
| Proof, T=1 with thinking, 3,072 tokens | 86.9&nbsp;tok/s | 88.0&nbsp;tok/s | +1.3% |
| 4 concurrent streams | 158.2&nbsp;tok/s | 158.1&nbsp;tok/s | 0.0% |
| 8 concurrent streams | 210.2&nbsp;tok/s | 211.7&nbsp;tok/s | +0.7% |

Output hashes were identical in every run: all single-stream cases, 144/144 concurrent streams, and 26/26 prefill outputs. Cold-prefill time to first token at 120–12,000 tokens is unchanged.

### Tests

- `test_mhc_side_stream_host` (also under ASan) models the fork/join dependencies on every AllReduce path, and `test_default_flags_parity_host` checks the new default. `make test-mhc-side-stream-gpu` checks 0 bit differences against the serial order in captured graphs on GB10, including a PDL epilogue with the wait fused in, launched directly after the join (`build/test_mhc_side_stream_gpu 32 0 prefill` runs the prefill-shaped eager and graph cases).

## v0.7.7 — 2026-12-17

Faster cold prefill for prompt lengths that are not a power of two, and a GPU test fix.

**Upgrading from v0.6.0 / v0.7.x:** no repacking. Rebuild and deploy `ds41-serve` and `libds41_fast.so` together on all four nodes. See [running.md](docs/running.md#upgrading-from-v060-or-v07x).

### Prefill

- **Mixed W1/W3 waves for any length from 4096 to 16384 rows (PR&nbsp;#3):** chat templates turn a 4096-token prompt into, for example, 4117 rows, which used to bypass the mixed-wave schedule. Mixed waves now apply to every eligible length in that range. Only the work queue changes; each output element is summed in the same order. On 4 nodes, output hashes were identical on all 38 test outputs (7 lengths × 5 runs plus 3 long generations), and cold-prefill time to first token was about 1–1.5% lower at 4.5K–12K tokens (8,210 tokens: 783&nbsp;ms → 773&nbsp;ms). Set `DS41_PP_W1W3_P43A=0` to disable mixing.

### Tests

- **P41F GPU test (PR&nbsp;#16):** prepares the W2 descriptor table before CUDA graph capture, as runtime initialization does, and keeps its descriptor checks active under `NDEBUG`.

## v0.7.6 — 2026-12-17

Turns on the bit-exact speedups that v0.7.5 shipped as opt-in.

**Upgrading from v0.6.0 / v0.7.x:** no repacking. Rebuild and deploy `ds41-serve` and `libds41_fast.so` together on all four nodes. See [running.md](docs/running.md#upgrading-from-v060-or-v07x).

### New Defaults

| Variable | Old default | New default | Effect |
| :--- | :---: | :---: | :--- |
| `DS41_PREFIX_PARK` | `0` | `1` | Multi-turn prefix caching, `0-ULP` against cold prefill |
| `DS41_PREFIX_RESUME` | `0` | `2` | Prefix resume after an early divergence (needs prefix caching) |
| `DS41_GLP_FUSED` | `0` | `1` | Fused GLP decode path; no effect without a GLP vector |

All three leave output identical; see the v0.7.5 notes for the validation. Set a variable to `0` to restore the previous behaviour. Set `DS41_PREFIX_PARK=0` to measure cold prefill and for multi-tenant serving, since cached state is shared across requests.

## v0.7.5 — 2026-12-17

Faster single-stream decode by default, an opt-in prefix resume that serves edited long prompts without a full prefill, and a faster bit-exact GLP decode path.

**Upgrading from v0.6.0 / v0.7.x:** no repacking. Rebuild and deploy `ds41-serve` and `libds41_fast.so` together on all four nodes. See [running.md](docs/running.md#upgrading-from-v060-or-v07x).

### Single-Stream Decode

- **C1 GPU draft/verify pipeline off by default (PR&nbsp;#19):** with the pipeline on, a queued K5 draft blocked the K5→K7 draft promotion after a fully accepted step. The host-orchestrated path is now the default. `DS41_C1_GPU_PIPELINE=1` restores the previous behaviour.

| Workload (C=1, 4 nodes, switched) | v0.7.4 | v0.7.5 | Change |
| :--- | ---: | ---: | ---: |
| Python, `T=0`, 2048 tokens | 141.0&nbsp;tok/s | 147.1&nbsp;tok/s | +4.3% |
| Prose, `T=0.7`, 2048 tokens | 76.0&nbsp;tok/s | 76.5&nbsp;tok/s | +0.6% |
| Proof with thinking, `T=1`, 3072 tokens | 92.3&nbsp;tok/s | 93.3&nbsp;tok/s | +1.1% |

Output hashes are identical in both arms. Steps with more than one request never used the pipeline.

### Prefix Resume (Opt-In)

`DS41_PREFIX_RESUME` (with `DS41_PREFIX_PARK=1`) serves a prompt that shares a long prefix with a parked sequence but diverges before its checkpoints, such as an edited tail of a long document or a new question after a shared document. It reuses the parked compressed KV and recomputes only the rows whose sliding-window and compressed-encoder state depend on the divergence.

- `1` replays the same prefill chunks a cold prefill would run.
- `2` replays the minimum window, at least about 5.1K rows (experimental).
- The new request shares the donor's KV pages through reference counts, so the donor stays parked and later exact hits are unaffected.
- All ranks vote before a resume is admitted; any failure, or any request without an eligible plan, takes the normal prefill path. The level and protocol version are part of the startup agreement.

| Case (`DS41_PREFIX_RESUME=2`) | Cold TTFT | Resumed TTFT |
| :--- | ---: | ---: |
| 128K document, last 200 tokens edited | 9.41&nbsp;s | **0.65&nbsp;s** |
| 128K document, edit at 64.5K | 6.28&nbsp;s | **2.03&nbsp;s** |
| 40K document, new question | 3.01&nbsp;s | **0.61&nbsp;s** |
| 17K document, new question | 1.70&nbsp;s | **0.90&nbsp;s** |

Outputs matched cold prefill on all 18 validation cases (`T=0` and seeded `T=1`, reasoning and content), on 30 randomized cases (3K–110K tokens), and on 14 questions over one shared document. A deliberately short replay differed, which shows the check is sensitive.

### Weightless GLP

- **Fused GLP decode path (opt-in, `DS41_GLP_FUSED=1`):** fuses the FFN post-update, the GLP fold and the next layer's pre-mix into one kernel with the same operation order, runs the deferred mHC rsqrt on several CTAs with the same FP64 reduction order, and keeps the BF16 attention all-gather on steered layers. Acts only on `hc_fold_pre_engram` vectors with a nonzero alpha. Output hashes are identical to the unfused path; single-stream decode with a 30-layer vector is about 1–2% faster. The switches are part of the startup agreement, and the launcher now accepts `DS41_GLP_FUSED*` in `DS41_ENV`.

### Known Limits

- `DS41_PREFIX_RESUME=2` is experimental: its bit identity across chunk shapes is established by the validation runs above, not by proof. `DS41_PREFIX_RESUME=1` replays the same chunks as a cold prefill.
- The failed-admission rollback path of prefix resume is covered by host tests; no admission vote failed in the cluster runs.
- The BF16 all-gather of `DS41_GLP_FUSED` is covered by host tests and end-to-end output hashes; there is no GPU buffer-level comparison yet.


## v0.7.4 — 2026-12-17

Adds an opt-in switchless four-Spark ring, fixes two numerical parity bugs and several CUDA and RoCE races, and lowers small-batch GLP decode overhead.

**Upgrading from v0.6.0 / v0.7.x:** no repacking. Rebuild and deploy `ds41-serve` and `libds41_fast.so` together on all four nodes. See [running.md](docs/running.md#upgrading-from-v060-or-v07x).

### Switchless 4-Spark Ring (Opt-In)

New Direct-MR transport through [`dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking), contributed by [@christopherowen](https://github.com/christopherowen) in PR&nbsp;#6. See the [setup guide](docs/switchless-ring.md).

- **Strict opt-in:** `SPARKNET_DIR` defaults to empty, and the build never searches for a checkout.
- **Ring schedule:** writes to both neighbors at once on separate HCAs, then splits opposite-rank traffic 50/50 across two relay directions. Host collectives use their own context.
- **Switched runs:** the topology is read once at startup, so there is no per-operation topology call.

Follow-up hardening:

- Startup fails closed if a required Direct-MR ring path is disabled, or if wire parameters or slab layout checksums differ between ranks.
- On faults, the transport stays alive until the Engram prefetch threads have joined.
- `StartupAgreement` uses the same ring-decode AllGather condition as the runtime hooks.
- Sparse Engram A2A zeros unused per-peer tail bytes.
- The topology JSON parser rejects malformed input and is tested under ASan and UBSan (`test_sparknet_config_host`).

### Correctness & Parity Fixes

- **Shared-expert SwiGLU parity:** rounds `w1` and `w3` outputs to BF16 before the SwiGLU clamp, matching `inference/model.py`. Contributed by [@christopherowen](https://github.com/christopherowen) in PR&nbsp;#7. A follow-up covers the DSpark `m32` and diet kernels and the GPU test references. `BINV=1` holds for `M <= 16` and `M > 16`.
- **Hybrid raw W1/W3 scales (PR&nbsp;#15):** skips the leading mode byte on raw rows in the TMA and tiled W1/W3 prefill kernels. No repacking needed. Covered by `tests/test_w1w3_hybrid_raw_gpu.cu`.

CUDA and RoCE synchronization fixes:

| PR | Fix |
| :--- | :--- |
| #5 | Disarms Engram prefetch workers before switching batch layouts |
| #8 | Removes a concurrent ring-fault read in the CED W2 producer |
| #9 | Keeps TP4 LPT transport in sync while profiling prefill |
| #10 | Preserves attention reduction order across prefill microbatches |
| #12 | Synchronizes W2 P24A warps after ticket acquisition |
| #13 | Avoids racing P24A claims in partial groups |

### Performance & CI

- **Small-batch GLP (PR&nbsp;#2):** keeps GLP inputs in registers, which lowers decode overhead while GLP is active. Output stays `0-ULP` identical.
- **CQSP barriers (PR&nbsp;#14):** synchronizes tile reuse and removes the paired barrier branches.
- **W2 GPU fixture (PR&nbsp;#4):** uses the production cache policy for async copies.
- **Ring host tests:** fixes a use-after-free in `wait_until` and makes the `p15q` out-of-order wave check deterministic on busy CI runners.

## v0.7.3 — 2026-12-16

Aligns the Weightless GLP `hc_fold_pre_engram` fold site, consolidates shared CUDA primitives with 0-byte SASS diff on GB10, renames internal pass-numbered headers, promotes the verified TP4 tuning flags to built-in defaults, and expands CI with ASan/UBSan and Clippy.

**Upgrading from v0.6.0 / v0.7.x:** no repacking. Rebuild and deploy `ds41-serve` and `libds41_fast.so` together on all four nodes. See [running.md](docs/running.md#upgrading-from-v060-or-v07x).

### Weightless GLP

- Aligned the `hc_fold_pre_engram` pre-Engram fold site in `src/runtime/27_layer_forward.cuh` and `src/runtime/29_decode_forward.cuh` to the previous layer's FFN write (`layer_id - 1`) so pre-Engram steering vectors match the intended layer index across prefill, eager decode, and CUDA Graphs.

### Codebase Maintainability & Defaults

- **Shared CUDA primitives (`include/ds41_cuda_primitives.cuh`):** consolidated 21 shared UE8M0, FP8, and L2 cache-policy helpers into `namespace ds41::prim`, removing 135 duplicate definitions across 25 files (`-782` net lines) with verified 0-byte normalized `cuobjdump -sass` diff on GB10 (`sm_121a`).
- **Semantic header & fixture names:** renamed 40 pass-numbered headers in `include/` (leaving 0 pass-numbered headers in `include/`) and 3 test fixtures in `tests/` to descriptive names across 147 referencing files.
- **Built-in TP4 defaults & tuning reference:** promoted the 31 verified TP4 lossless `DS41_*` flags to C++/CUDA defaults (all remain overridable by env var), shrinking `DS41_ENV` in `scripts/cluster.conf.example` from 48 entries to 3 operational overrides (`DS41_SPEC_K`, `DS41_ENGRAM_CACHE_MIB`, `DS41_DRIVER_BURST_CAP_US`). Added [docs/tuning.md](docs/tuning.md) and `tests/test_default_flags_parity_host.cpp`.

### CI & Build Hardening

- Added a parallel `sanitizers` GitHub Actions job running 9 host suites under ASan+LSan+UBSan (`make test-asan`, `-fno-sanitize-recover=all`), plus a Rust `cargo clippy --locked` gate, `bash -n scripts/*.sh`, and a tracked-file hygiene check.
- Added explicit `libclang-rt` runtime installation in CI, Makefile prerequisite tracking for `ds41_cuda_primitives.cuh` and default-parity headers, and strict `"1"`-only parsing for `DS41_PP_W1W3_P43A`.

## v0.7.2 — 2026-12-16

Hardens tool-call streaming, HTTP handling and shutdown, adds stop sequences, and qualifies opt-in multi-turn prefix caching.

**Upgrading from v0.6.0 / v0.7.0 / v0.7.1:** no repacking. Rebuild and deploy `ds41-serve` and `libds41_fast.so` together on all four nodes. See [running.md](docs/running.md#upgrading-from-v060-or-v07x).

### Streaming DSML Parser & SSE Parity

Fixes all 7 findings from the v0.7.1 audit, plus a second hardening round.

- The parser stops at the earliest matching boundary across parameter, invoke, calls and nested-opener tags.
- Malformed and partial headers are handled as truncation. The parser never synthesizes valid JSON from them.
- Unterminated string parameters flush deterministically.
- Leading and trailing whitespace is handled the same with tools on or off, without the 64-byte cap.
- Non-streaming Anthropic responses keep content blocks in order, including `[text, tool_use, text]`.
- `truncated_tool_call` takes precedence when choosing the finish reason.

### HTTP/1.1 & API

- **Chunked requests:** `Transfer-Encoding: chunked` bodies are decoded with size limits. Conflicting headers get HTTP `400`, per RFC 9112.
- **Stop sequences:** OpenAI `stop` and Anthropic `stop_sequences`, with batch-invariant matching of overlapping stops, early slot cancellation and exact `completion_tokens` usage.
- **Anthropic defaults:** `max_tokens=8192` and `temperature=1.0`. If a request omits `temperature` and sets `top_p<1` or `top_k>0`, decoding falls back to greedy.
- **Anthropic thinking controls:** `thinking.budget_tokens` and `output_config.effort`.

### Operations & Runtime

- `SIGINT` and `SIGTERM` now shut down gracefully, coordinating the rank-0 drain, `EngineDriver::shutdown()`, `ds41_engine_destroy()` and worker `CmdShutdown` cleanup.
- Removed the per-step `engine.metrics()` FFI mutex lock from `driver_loop`.
- Prompt encoding merges consecutive leading `system` and `developer` messages and preserves `prev_text` after `render_tools`.
- The `tokenizer.json` loader strictly validates UTF-16 surrogates and UTF-8 boundaries, and propagates errors.
- `Ds41KvPool` stages page-table H2D copies in pinned memory, rolls back on CUDA errors and runs `reset_slot` asynchronously in stream order.
- Added an offline GitHub Actions workflow (`.github/workflows/ci.yml`).

### Verified live on four Sparks

**`speedbench` quick:** 30 prompts × 3 seeds, `T=1.0`, `top_p=1.0`, thinking on. 90/90 valid decodes, `0` failed, `0` buffered tool-call spikes, 2/2 sentinels byte-identical with 0.334% drift.

- ALL: **92.2 tok/s** geomean, `91.4` median, `90.2` aggregate, `116.9 ms` median TTFT, `2.95` tok/step.
- Geomean by category: agentic `113.9`, structured `104.2`, code `100.1`, long context `90.3`, multilingual `79.8`, prose `79.6`.
- `agentic-01` now streams live at 135–190 tok/s with about 500 ms TTFT instead of buffering.

**Multi-turn prefix caching:** `DS41_PREFIX_PARK=1` with `BINV=1`, `0-ULP` bit-exact against `DS41_PREFIX_PARK=0` cold runs. It stays off in the example config. See [how to enable it](docs/running.md#multi-turn-prefix-caching).

| Prompt | Cold TTFT | Cached TTFT | Speedup |
| :--- | ---: | ---: | ---: |
| 18K | 1,592&nbsp;ms | 82.8&nbsp;ms | 19.2× |
| 57.5K | 3,939&nbsp;ms | 92.5&nbsp;ms | 42.6× |
| 20K + 301 new tokens | 1,628&nbsp;ms | 257&nbsp;ms | 6.3× |
| 64K + 301 new tokens | 4,344&nbsp;ms | 270&nbsp;ms | 16.1× |

With caching on, `qualify` passed (8/8 at T=0, 8/8 and solo=C8 at T=1.0), Needle passed at 118K and 460K, and C64 isolation held at 64/64 with 0 cross-leaks. Free RAM was 5.05–6.17&nbsp;GiB per node, and RDMA `packet_seq_err` stayed at `delta=0` on 16/16 counters.

## v0.7.1 — 2026-12-16

Adds live incremental SSE streaming for OpenAI tool calls and Anthropic `/v1/messages`, and modularizes the CUDA runtime and engine sources into thematic fragments.

**Upgrading from v0.6.0 / v0.7.0:** no repacking. Rebuild and deploy `ds41-serve` and `libds41_fast.so` together on all four nodes.

### Live SSE Streaming (`front/src/dsml_parser.rs`, `front/src/main.rs`)

- Replaced buffered SSE fallback for OpenAI `/v1/chat/completions` with `tools` and Anthropic `/v1/messages` (`stream: true`) with a shared incremental state machine (`StreamingDsmlSseState`).
- Streams thinking (`reasoning_content` / `thinking_delta`), prose (`content` / `text_delta` with minimal `<｜DSML｜ calls>` suffix holdback), and tool calls live on every step: emits tool headers immediately on `<｜DSML｜ invoke name="...">`, streams `string="true"` parameter values incrementally, and formats `string="false"` parameters via JSON parsing on close tag for exact parity with non-streaming output.
- Truncated or unclosed tool invocations are left unclosed/unparseable and report `length` / `max_tokens` so clients never execute partial tool arguments; empty-EOS OpenAI streams emit `role: "assistant"` before completion; mid-stream errors emit clean `event: error` frames without `[DONE]` or `message_stop`.

### Modular CUDA Source Layout & Docs

- Split `src/ds41_tp4_runtime.cu` into a 126-line top-level translation unit + 35 thematic `src/runtime/*.cuh` fragments, and `src/ds41_engine.cu` into a 132-line top-level translation unit + 14 thematic `src/engine/*.cuh` fragments, with `Makefile` wildcard dependency tracking and zero functional changes.
- Added [docs/design-notes.md](docs/design-notes.md) documenting GB10 roofline constraints, `1214` weight entropy measurements, active lossless mechanisms, and empirically rejected designs.

## v0.7.0 — 2026-12-16

Adds two opt-in features: native Vision and Weightless GLP steering. Both are off by default, and stock text serving is unchanged.

**Upgrading from v0.6.0:** no repacking. Rebuild and deploy `ds41-serve` and `libds41_fast.so` together on all four nodes. See [running.md](docs/running.md#upgrading-from-v060-or-v07x).

### Native Vision (`--vision`)

- 32-layer BF16 ViT and 3×3 aligner in CUDA (`sm_121a`), with learned span delimiters, Engram image-boundary masking and MoE `bias_vl` routing (row mapping verified across L20–L39).
- Base64 PNG and JPEG input through OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` and `/v1/messages/count_tokens`.
- All 266 BF16 vision tensors bind zero-copy from the existing `rank0.ds41`: `0.00 MiB` extra weight RAM.
- `211.30 MiB` encoder workspace, reserved at startup. `libcublas` loads through `dlopen` only when Vision is on.
- Pure-Rust implementation of PIL's antialiased bicubic resize (`91.69 dB` PSNR against PIL).

### Weightless GLP (`--glp`, `--glp-alpha`)

- Inference-time directional steering from GGUF v3 vector files. Weights are never modified.
- Supports the `residual_stream_post_layer` and `hc_fold_pre_engram` hook points across 4-stream mHC, prefill, eager decode and CUDA Graphs.
- `cache_namespace_id` isolates prefix and speculative caches per `(file_sha256, alpha)`.

### Verified live on four Sparks

| Configuration | Result | Free RAM per node |
| :--- | :--- | ---: |
| Default (both off) | `qualify` 6/6 PASS, `0 B` extra VRAM, `0` extra kernels | 5.80–6.64&nbsp;GiB |
| `--vision` | OpenAI PNG OCR and shapes PASS; Anthropic JPEG PASS in 0.74&nbsp;s; 9.5K-token context with a late PNG PASS in 2.03&nbsp;s; text-only requests `0-ULP` vs stock | 5.27–6.37&nbsp;GiB |
| `--glp` | alpha `0.0` is a `0-ULP` no-op; alpha `1.0` steering active, alone and with `--vision` | 5.2–6.3&nbsp;GiB |

RDMA `packet_seq_err` stayed at `delta=0` on 16/16 counters in every configuration. With Vision off, image requests get HTTP `400` before base64 decoding.

## v0.6.0 — 2026-12-16

### Lossless four-node TP4 release
- **Prefill and decode `sm_121a` optimizations:**
  - Wave-mixed 48-CTA W1W3 scheduling preserving TMA/L2 cache hints (`0-ULP` on GB10) and fused FFN RMSNorm + MXFP8 activation quantization in the router shared-memory stage.
  - Direct-MR fused shared-expert W2, streaming L2 eviction hints, batched sibling + primary C1 Engram L1 prefetch, and exact routing-aware speculation tree with in-graph Y-continuation.
  - Wired `DS41_MIN_FREE_MIB` into KV pool sizing and startup agreement, enabled `T=0` greedy adaptive-K, promoted verified decode/router kernel winners, and added graph capacity and slot-rollback safety guards.
  - Added exact L20 top-2048 certified long-context indexer pruning (`DS41_LONGCTX_CERT_PRUNE=1`, passing needle retrieval at 118,752 and 459,951 tokens).
- **20M lossless KV pool and 64 concurrent users:**
  - Scaled the shared packed-FP4 KV pool to `20,971,520` tokens across 64 slots (`1,048,576` max context) with an `8 GiB/rank` Engram cache while retaining `4.68–5.25 GiB` free RAM per node under peak load.
  - Live rank-0 localhost results (profiling off): prefill `13,546.5` (8K) to `15,713.5` (64K) and `15,276.9 tok/s` (256K); decode `88.6 tok/s` C1 (10-run median `88.4`), `344.2 tok/s` C16, `386.2 tok/s` C32, `547.1 tok/s` C64; `speedbench` `92.0 tok/s` median (`90.8` geomean); RealMark quick `1,533.2` (`98.4%`, Grade A); `qeval` `71/75`; `qualify` `6/6` pass (`solo==C8` determinism, 16/16 RDMA counters `delta=0`).
- **Frontend, tool calling, security, and release hardening:**
  - Wired official DeepSeek-V4.1-Flash-1214 DSML tool calling for OpenAI and Anthropic APIs, `enable_thinking`/`thinking` overrides, `/v1/messages?beta=true` routing, randomized omitted seed, and `/v1/models` `max_model_len`.
  - Bound rank-0 TCP control and RoCE handshake listeners strictly to configured local IPv4 addresses and hardened `ds41-serve` (disconnect cancel, request/stream timeouts, UTF-16 slicing, SSE error framing, `/health_generate` fault reporting).
  - Enforced Engram hash-metadata preflight across ranks, aligned launcher memory watchdog hysteresis and log rotation, tightened packer unknown-dtype rejection, and added the [Switchless 4-Spark Ring guide](docs/switchless-ring.md).

<details>
<summary><strong>Development history: v0.1.0 to v0.5.0</strong></summary>

## v0.5.0 — 2026-12-14

- **Attention, MoE, and megakernels:** Shipped register-score 64-head FP4-KV attention (`CQSP-64 v2`, up to `54.8 TFLOPS` at 16K), exact `Expert.forward` rounding (`0` BF16 bit diffs up to `M=16384`), fused C1 non-MoE megakernel, and L20 token-peek pruner.
- **Engram I/O and caching:** Added raw Linux `io_uring READ_FIXED` NVMe prefetch with background APST keepalive (`66.7×` faster than `pread` at C16) and a 2-tier 448 MiB deterministic Engram hot-RAM and previous-turn replay cache.
- **Reference tools and runtime:** Added the single-Spark out-of-core 40-layer PyTorch golden teacher (`tools/golden_teacher_1214.py`), content-addressed KV database, canonical 11-bucket CUDA graphs, TP4 row-sharded embeddings, opt-in weightless GLP kernel, double-buffered Direct-to-Wire RoCE, fail-closed startup agreement, and full 4-node cluster scripts.

## v0.4.0 — 2026-12-14

- **Sequence-parallel FP4-KV attention (`CQSP-64`):** Added swizzled `ldmatrix` 64-head attention, removing 20 attention RoCE collectives per prefill step.
- **Official checkpoint parity:** Aligned Sinkhorn-20, mHC post-residual layout, and 16-element compressed KV scales with the official `DeepSeek-V4.1-Flash-1214` reference implementation and verified live layer parity on GB10.
- **Engine and frontend hardening:** Replaced bringup routing with device-side CSR packing and lock-free canonical gather inside segmented CUDA graphs, added fail-closed pack validation, and switched `ds41-serve` to full `Content-Length`-framed HTTP/1.1 parsing.

## v0.3.0 — 2026-12-14

- **Blackwell `sm_121a` kernels:** Added offline warp-native `N8K32` fused MoE layout, native `MXFP8 × MXFP8` dense prefill GEMMs (`104.6 TFLOPS`), per-row INT8-coarse certified target LM head (`0/64` diffs at `T=0` and `T=1.0`, `2.08×` faster), L2-pinned Tensor-Core FlashMLA, and an L2-resident causal EAGLE-3 drafter.
- **Networking and speculation:** Verified dual-rail 200G RoCE sequence-parallel `BF16` ReduceScatter + `FP8` AllGather (`177.3 Gbps` full-duplex), added Markov conditional tree forking, multi-occurrence copy prediction, and synchronized multi-request Anthropic SSE streaming.

## v0.2.1 — 2026-12-14

- **Certified target head and coupled drafting:** Added FP8-coarse certified target LM head (`2.02×` faster, `0 ULP`), shared-Gumbel coupled drafting (`T > 0`), confidence MLP gating, and 64-row copy/prediction drafts.
- **Anthropic API and memory hygiene:** Added `POST /v1/messages` and `/v1/messages/count_tokens`, Claude Code prefix-cache protections, `amax >= 1e-4` MXFP8 clamp, and `POSIX_FADV_DONTNEED` in the VMM loader.

## v0.2.0 — 2026-12-14

- **Native `sm_121a` block-scaled MMA:** Implemented `MXFP8 × MXFP4` grouped MoE (`1.88×` over cuBLAS BF16 at `M=2048`), full-layer FP8 shared expert and Split-K FlashDecoding kernels, CUDA-graphed 3-layer DSpark with SVD drafter head, and NVMe `QD=12` Engram prefetch.
- **Hardware characterization and packer:** Measured GB10 peak TFLOPS (`214 TFLOPS` MXFP8×MXFP4), `cudaHostRegister` L2 penalties, and `L2::evict_first`/`evict_last` retention; built the full 40-layer TP4 packer (`pack/pack_model_1214.py`) with co-sharded ViT detection.

## v0.1.0 — 2026-12-14

- **Initial GB10 & 200G RoCE bringup:** Built the core `sm_121a` CUDA kernel modules (MXFP4 MoE with hybrid 1b/2b UE8M0 scales, mHC Sinkhorn-20, Direct-4 RoCE, Rank-256 SVD drafter head, Higham-certified CSA2 pruning), `libds41_fast.so`, `O_DIRECT` pack VMM loader, and standalone Rust `ds41-serve` frontend with the byte-level `1214` BPE tokenizer and OpenAI `/v1/chat/completions`.
- **Core architecture and simulator:** Implemented `ds41-sim` (calibrated within `±5%` across 12 anchors), empirical weight-entropy analysis, FP64 `Philox4x32` Gumbel-Max sampler, 2:1 compressed KV pending-carry state machine, Grace-CPU Skeleton SAM, and `0 ULP` CPU reference layer.

</details>
