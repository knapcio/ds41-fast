# ds41-fast ⚡

**Run [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on one, two, three or four NVIDIA DGX Sparks: original weights, lossless, with or without a switch.**

There is no framework underneath. A custom C++/CUDA engine runs the model, the Sparks talk to each other over 200G RoCE, and a small Rust server speaks the OpenAI and Anthropic APIs. With three or four Sparks, all experts of the model are in RAM. With one or two, the engine keeps the most used ones in RAM and reads the others from the SSD.

Version **v0.19.0** · [Changelog](CHANGELOG.md) · [Quick start](#-quick-start) · [Docs](#-docs)

## 🧭 Pick your topology

| Topology | You need | Status | SparkIndex 2.3 | Decode, code | Prefill, 128K |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **[TP=4 Switched](docs/tp4.md)** | 4 Sparks, 200G RoCE switch | ✅ Default | **95.3**\* | 136.8&nbsp;tok/s | 17,986&nbsp;tok/s |
| **[TP=4 Switchless Ring](docs/switchless-ring.md)** | 4 Sparks, 4 cables | ✅ Qualified (opt-in build) | **94.6**\* | 136.4&nbsp;tok/s | 17,948&nbsp;tok/s |
| **[TP=3 Switchless Ring](docs/tp3.md)** | 3 Sparks, 3 cables | ✅ Qualified | **85.2** | 105.7&nbsp;tok/s | 13,514&nbsp;tok/s |
| **[TP=2](docs/tp2.md)** | 2 Sparks, 1 cable | {{TP2_STATUS}} | {{TP2_SPARKINDEX}} | {{TP2_CODE}}&nbsp;tok/s | {{TP2_PREFILL_128K}}&nbsp;tok/s |
| **[TP=1](docs/tp1.md)** | 1 Spark | {{TP1_STATUS}} | {{TP1_SPARKINDEX}} | {{TP1_CODE}}&nbsp;tok/s | {{TP1_PREFILL_128K}}&nbsp;tok/s |

\*SparkIndex 2.3 rescales against the fastest entry on the board: `v0.17.0` TP=4 Switchless Ring scores **94.6 (#1 Native)** uncapped on the current anchors (where `v0.15.0` TP=4 Switched scores `93.4`; `95.3` was its score at release). The decode and prefill columns of TP=4 and TP=3 are capped at 2,200&nbsp;MHz. TP=2 and TP=1: GPU clock {{BENCH_CLOCK}}.

TP is the number of Sparks that share the model. The build and the APIs are the same everywhere. The weights are packed for one number of Sparks, and that pack does not work for another.

| | TP=4 | TP=3 | TP=2 | TP=1 |
| :--- | :--- | :--- | :--- | :--- |
| Experts | All in RAM | All in RAM | Most in RAM, the rest on SSD | {{TP1_RESIDENT_AVG}} of 384 per layer in RAM, the rest on SSD |
| Tokens per request | 1M | 1M | 320K | 320K |
| Request slots | 64 | 64 | 16 | 16 |
| Example config | [`cluster.conf.example`](scripts/cluster.conf.example) | [`cluster3.conf.example`](scripts/cluster3.conf.example) | [`cluster2.conf.example`](scripts/cluster2.conf.example) | [`cluster1.conf.example`](scripts/cluster1.conf.example) |

## ✨ What you get

- **Lossless:** original weights, no lossy quantization, and the same output alone or under load
- **Fast:** 137&nbsp;tok/s on code for one stream and up to 553&nbsp;tok/s across 64 streams on four Sparks (with or without a switch); 106 and 437&nbsp;tok/s on three. On code for one stream, {{TP2_CODE}}&nbsp;tok/s on two and {{TP1_CODE}}&nbsp;tok/s on one
- **Prefix caching:** on four Sparks, a short new turn on a 64K conversation gets its first token in 628&nbsp;ms instead of 4,229&nbsp;ms
- **Long context:** up to 1M tokens per request, up to 128K tokens per answer, 64 request slots (one and two Sparks: 320K tokens and 16 slots)
- **Vision:** PNG and JPEG input with any number of Sparks, up to 32 images (16,384 image tokens) per request, with 3.55× faster tensor-core image attention and nothing extra to download
- **Three APIs:** OpenAI `/v1/chat/completions` and [`/v1/responses`](docs/running.md#responses-api), Anthropic `/v1/messages` (works with Claude Code), with live streaming of thinking, text and tool calls

Everything above is on by default. Optional: [turn vision off](docs/vision.md#enable-or-disable-vision), [steer the model with a GLP vector](docs/glp.md), or [change any setting](docs/tuning.md).

## 📊 Performance

Default settings, vision on, CUDA 13.5.79 build, GPU clock capped at 2,200&nbsp;MHz (except TP=4 Switchless Ring SparkIndex 2.3, measured uncapped). TP=2 and TP=1: {{BENCH_BUILD}}, GPU clock {{BENCH_CLOCK}}. Speeds are in tok/s.

| Test | TP=4 Switched (v0.15.0) | TP=4 Switchless Ring (v0.17.0) | TP=3 Switchless Ring (v0.16.0) | TP=2 (v0.19.0) | TP=1 (v0.19.0) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SparkIndex 2.3** ([SparkModelBench](https://github.com/enntity/sparkmodelbench)) | **95.3** (`93.4` curr.) | **94.6** (`#1 Native`, uncapped) | **85.2** | {{TP2_SPARKINDEX}} | {{TP1_SPARKINDEX}} |
| One stream, code | **136.8** | **136.4** | **105.7** | {{TP2_CODE}} | {{TP1_CODE}} |
| One stream, prose | 84.3 | **85.2** | 65.3 | {{TP2_PROSE}} | {{TP1_PROSE}} |
| One stream, structured | 187.1 | 184.6 | 142.3 | {{TP2_STRUCTURED}} | {{TP1_STRUCTURED}} |
| 8 streams (`sparkDash`) | 213.7 | **215.3** | 163.3 | {{TP2_SPARKDASH_C8}} | {{TP1_SPARKDASH_C8}} |
| 32 streams (`sparkDash`) | 409.2 | 403.9 | 315.5 | – | – |
| 64 streams (`sparkDash`) | 547.5 | **553.2** | **437.2** | – | – |
| Cold prefill, 32K | 17,143 | 17,096 | 12,671 | {{TP2_PREFILL_32K}} | {{TP1_PREFILL_32K}} |
| Cold prefill, 128K | **17,986** | **17,948** | **13,514** | {{TP2_PREFILL_128K}} | {{TP1_PREFILL_128K}} |
| Cold prefill, 256K | 17,486 | 17,094 | 13,398 | {{TP2_PREFILL_256K}} | {{TP1_PREFILL_256K}} |
| 2-hop needles found | 24 of 24 | 24 of 24 | 24 of 24 | {{TP2_NEEDLES}} of 24 | {{TP1_NEEDLES}} of 24 |

TP=2 and TP=1 have 16 request slots, so there are no results with 32 and 64 streams.

**More for TP=4 Switchless Ring:** SparkModelBench quality 11/12, fidelity 20.0/20.0 (`0.00000` NLL diff vs switched), staggered C4 `13.83 s` capped (`13.66 s` uncapped), uncapped decode `141.1` code / `86.3` prose / `188.2` structured and C8 `304.2 tok/s`, `sparkDash` 128K prefill `18,025 tok/s`, RealMark quick `1,779.0 · 98.1% (A)`, speedbench quick `107.5 tok/s` geomean with `115.0 ms` TTFT, 5-image `1400×1400` Vision `2.95–3.23 s` over RoCE (`2.37×` faster than TCP).

**More for TP=3:** SparkModelBench quality 11/12 and fidelity 20.0/20.0, warm replay in 4–10&nbsp;ms, `sparkDash` 128K prefill 14,094&nbsp;tok/s, RealMark quick 1,641.3 · 98.5% (A), speedbench quick 80.7&nbsp;tok/s geomean with 147.5&nbsp;ms to first token.

[All TP=4 Switched results](docs/tp4.md#results) · [All TP=4 Ring results](docs/switchless-ring.md#benchmarks) · [All TP=3 results](docs/tp3.md#benchmarks) · [All TP=2 results](docs/tp2.md#results) · [All TP=1 results](docs/tp1.md#results) · [More benchmarks and methods](docs/benchmarks.md) · [What "lossless" covers](docs/quality.md)

## 🚀 Quick start

Run everything from **rank 0**, the first Spark. It needs SSH without a password to every Spark, including itself, and about 1.1&nbsp;TB of free disk space. A single Spark needs no SSH.

1. **Pick a topology** in the table above and cable the Sparks as its page shows.
2. **[Build](docs/running.md#1-build-on-gb10)** the engine and the server. For the numbers above, use the [CUDA 13.5.79 build](docs/running.md#optional-side-by-side-cuda-13579-build-ptx-9192).
3. **[Download and pack](docs/running.md#2-pin-the-checkpoint-and-pack-all-ranks)** the model for your number of Sparks.
4. **[Copy](docs/running.md#3-distribute-and-verify-each-rank)** each Spark its share.
   With one or two Sparks, take steps 3 and 4 from [TP=1](docs/tp1.md#pack-the-model) or [TP=2](docs/tp2.md#pack-the-model): there is one more file per Spark.
5. **Configure and launch:**

```bash
cp -n scripts/cluster.conf.example cluster.conf    # fewer Sparks: the example config from the table above
"${EDITOR:-vi}" cluster.conf                       # hosts, addresses, RDMA devices
scripts/cluster_start.sh --config cluster.conf --dry-run
scripts/cluster_start.sh --config cluster.conf

curl -fsS http://127.0.0.1:8199/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Say hello."}],"max_tokens":64}'
```

The number of hosts in the file selects the topology. To stop, run `scripts/cluster_stop.sh --config cluster.conf`.

The server listens on `127.0.0.1:8199` on rank 0 only and has no authentication. Cached prefixes are shared between requests, so [turn caching off](docs/running.md#multi-turn-prefix-caching) if your users must be kept apart.

**Upgrading?** [Keep your packs](docs/running.md#upgrading-from-an-earlier-version). The old script names (`cluster_4x_start.sh` and so on) still work.

## 📚 Docs

| Your topology | Every topology | Background |
| :--- | :--- | :--- |
| [TP=4 Switched](docs/tp4.md) | [Operations](docs/running.md) | [Architecture](docs/architecture.md) |
| [TP=4 Switchless Ring](docs/switchless-ring.md) | [Tuning](docs/tuning.md) | [Design notes](docs/design-notes.md) |
| [TP=3 Switchless Ring](docs/tp3.md) | [Vision](docs/vision.md) | [Benchmarks](docs/benchmarks.md) · [Quality](docs/quality.md) |
| [TP=2](docs/tp2.md) · [TP=1](docs/tp1.md) | [GLP steering](docs/glp.md) | [Tools](tools/README.md) |

## 🙏 Credits and license

ds41-fast builds on the work of others: DeepSeek AI (model), NVIDIA (DGX Spark), Andy Shu (`dsgb10`), Patrick Moorhead (`pico-dgx-ds4`), MiaAI-Lab and contributors (recipes, `sparkDash`, two-Spark work), Carsen Klock (RAD), Christopher Owen (`dgx-spark-networking`, switchless ring, display memory and SSD offload ideas), Jason McCartney (`SparkModelBench`), Alex Ellis (`RigMark`), `@nickharris808` (`certhead`), Matt Suiche (GLP and Weightless) and Kindling AI (RealMark). [Credits](CREDITS.md) has the full list with links.

The code uses the [MIT License](LICENSE). Model weights are a separate download under their upstream terms.
