# Four Sparks with a switch (TP=4)

**The default setup, and the one we measure.** Each Spark holds a quarter of the model and reaches the other three through a 200G RoCE switch.

This page has only what is specific to this topology: hardware, network settings and results. The steps that all topologies share are in [Running ds41-fast](running.md).

- No switch? [Four Sparks in a cable ring](switchless-ring.md)
- Three Sparks? [TP=3](tp3.md)
- Two Sparks? [TP=2 Native Lossless + NVMe Offload](tp2.md)

## Hardware

- 4 × NVIDIA DGX Spark
- A switch with four 200G RoCEv2 ports
- One cable per Spark, from one of its two QSFP ports to the switch. The second port stays empty
- A management network (RJ-45 or Wi-Fi) for SSH

A QSFP port shows up as two RDMA devices, because it sits on two PCIe links. The engine uses both, so list both in `DS41_VERBS`.

## Network settings

Copy [`scripts/cluster.conf.example`](../scripts/cluster.conf.example) to `cluster.conf` and set three things, in rank order:

| Setting | Value |
| :--- | :--- |
| `DS41_HOSTS` | Your four SSH aliases |
| `DS41_PEERS` | The RoCE address of each Spark, with port, in place of `198.51.100.11` to `.14` |
| `DS41_VERBS` | The two devices of the connected port and their GID index, for example `rocep1s0f0:3,roceP2p1s0f0:3`. `ibv_devinfo` lists the devices |

Leave `DS41_RDMA_TRAFFIC_CLASS` at `0` unless your switch is set up for lossless RoCE ([details](tuning.md#rocev2-transport)).

Then follow [From Hugging Face to the first request](running.md#from-hugging-face-to-the-first-request) with `WORLD=4`.

## Results

**v0.15.0, measured on 2026-12-22** on four DGX Sparks behind a 200G switch: default settings, no `DS41_ENV` overrides, CUDA 13.5.79 build with `libcublasLt` 13.11.0.59, vision on, GLP off, GPU clock capped at 2,200&nbsp;MHz.

### SparkModelBench

**SparkIndex 2.3: 95.3.** All seven lanes of [SparkModelBench](https://github.com/enntity/sparkmodelbench) at low reasoning effort, suite `7db91d665a6b` ([submission](https://github.com/Enntity/sparkmodelbench/pull/167)).

| Lane | Result |
| :--- | :--- |
| Decode, one stream | **136.8** code · **84.3** prose · **187.1** structured tok/s (15 of 15 gates) |
| Concurrency, 1 / 2 / 4 / 8 requests | 103.8 / 135.5 / 208.7 / **301.0**&nbsp;tok/s |
| Staggered C4, median | **13.54&nbsp;s**, 4 of 4 streams complete |
| Quality | 10 of 12 tasks |
| 2-hop needles, 16K to 128K | 24 of 24 in 49.07&nbsp;s |
| Prompt NLL, lower is better | 1.29618 short · 0.55353 at 32K · 0 non-finite |

| Cold prompt | 8K | 32K | 64K | 128K | 256K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Prefill, tok/s | 12,318 | 17,143 | 17,736 | **17,986** | 17,486 |

### sparkDash

[`sparkDash`](https://github.com/MiaAI-Lab/sparkDash): 400 output tokens per stream, and cold, unique prompts for prefill.

| Streams | Total | Per stream | TTFT |
| ---: | ---: | ---: | ---: |
| 8 | 213.7&nbsp;tok/s | 28.3&nbsp;tok/s | 340&nbsp;ms |
| 16 | 295.0&nbsp;tok/s | 19.2&nbsp;tok/s | 331&nbsp;ms |
| 32 | 409.2&nbsp;tok/s | 13.4&nbsp;tok/s | 642&nbsp;ms |
| 64 | **547.5&nbsp;tok/s** | 8.9&nbsp;tok/s | 911&nbsp;ms |

| Context | Prefill | TTFT |
| :--- | ---: | ---: |
| 4K | 12,262&nbsp;tok/s | 436&nbsp;ms |
| 8K | 15,422&nbsp;tok/s | 633&nbsp;ms |
| 16K | 16,851&nbsp;tok/s | 1.07&nbsp;s |
| 32K | 17,887&nbsp;tok/s | 1.93&nbsp;s |
| 64K | 18,339&nbsp;tok/s | 3.68&nbsp;s |
| 128K | **18,398&nbsp;tok/s** | 7.23&nbsp;s |
| 256K | 17,849&nbsp;tok/s | 14.79&nbsp;s |

These prompts are synthetic. Real text uses the model's experts differently, so its rate can differ: the SparkModelBench rows above use real prose. With a GLP vector loaded, prefill rates differ too.

`speedbench`, prefix caching and results of earlier releases are in [Benchmarks](benchmarks.md).
