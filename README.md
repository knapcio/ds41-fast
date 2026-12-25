# ds41-fast ⚡

**Run [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on one, two, three or four NVIDIA DGX Sparks: original weights, lossless, with or without a switch.**

There is no framework underneath. A custom C++/CUDA engine runs the model, the Sparks talk to each other over 200G RoCE, and a small Rust server speaks the OpenAI and Anthropic APIs. With three or four Sparks, all experts of the model are in RAM. With one or two, the engine keeps the most used ones in RAM and reads the others from the SSD.

Version **v0.19.0** · [Changelog](CHANGELOG.md) · [Quick start](#-quick-start) · [Docs](#-docs)

## 🧭 Pick your topology

| Topology | You need | Status | SparkIndex 2.3 | Decode, code | Prefill, 128K |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **[TP=4 Switched](docs/tp4.md)** | 4 Sparks, 200G RoCE switch | ✅ Default | **95.3**\* | 136.8&nbsp;tok/s | 17,986&nbsp;tok/s |
| **[TP=4 Switchless Ring](docs/switchless-ring.md)** | 4 Sparks, 4 cables | ✅ Qualified (opt-in build) | **95.5**\* | 142.2&nbsp;tok/s | 17,630&nbsp;tok/s |
| **[TP=3 Switchless Ring](docs/tp3.md)** | 3 Sparks, 3 cables | ✅ Qualified | **85.2** | 105.7&nbsp;tok/s | 13,514&nbsp;tok/s |
| **[TP=2](docs/tp2.md)** | 2 Sparks, 1 cable | ✅ Qualified | after the release | – | {{tp2.sparkdash.prefill_128k}}&nbsp;tok/s‡ |
| **[TP=1](docs/tp1.md)** | 1 Spark | ✅ Qualified | after the release | – | {{tp1.sparkdash.prefill_128k}}&nbsp;tok/s‡ |

\*SparkIndex 2.3 rescales against the fastest entry on the board: `v0.18.0` TP=4 Switchless Ring scores **95.5 (#1 Unchanged / #2 Overall)** uncapped on current anchors (where `v0.15.0` TP=4 Switched scores `93.4`; `95.3` was its score at release). Decode and prefill columns compare the three TP=4 and TP=3 topologies capped at 2,200&nbsp;MHz. TP=2 and TP=1: v0.19.0, GPU clock capped at 2,200&nbsp;MHz. The full SparkModelBench with the SparkIndex follows after the release.

‡Measured with `sparkDash`. The other values in this column are from SparkModelBench, which uses other prompts, so do not compare them directly.

TP is the number of Sparks that share the model. The build and the APIs are the same everywhere. The weights are packed for one number of Sparks, and that pack does not work for another.

| | TP=4 | TP=3 | TP=2 | TP=1 |
| :--- | :--- | :--- | :--- | :--- |
| Experts | All in RAM | All in RAM | Most in RAM, the rest on SSD | {{tp1.start.experts_avg}} of 384 per layer in RAM, the rest on SSD |
| Tokens per request | 1M | 1M | 320K | 320K |
| Request slots | 64 | 64 (example config: 16) | 16 | 16 |
| Example config | [`cluster.conf.example`](scripts/cluster.conf.example) | [`cluster3.conf.example`](scripts/cluster3.conf.example) | [`cluster2.conf.example`](scripts/cluster2.conf.example) | [`cluster1.conf.example`](scripts/cluster1.conf.example) |

## ✨ What you get

- **Lossless:** original weights, no lossy quantization, and the same output alone or under load
- **Fast:** 142&nbsp;tok/s on code (195&nbsp;tok/s structured) for one stream and up to 553&nbsp;tok/s across 64 streams on four Sparks (with or without a switch); 106 and 437&nbsp;tok/s on three. In `speedbench` quick with one stream, {{tp2.speedbench.geomean}}&nbsp;tok/s on two and {{tp1.speedbench.geomean}}&nbsp;tok/s on one (107.5&nbsp;tok/s on the ring of four)
- **Prefix caching:** on four Sparks, a short new turn on a 64K conversation gets its first token in 628&nbsp;ms instead of 4,229&nbsp;ms, and cached prompts replay in 4–14&nbsp;ms
- **Long context:** up to 1M tokens per request, up to 128K tokens per answer, 64 request slots (one and two Sparks: 320K tokens and 16 slots)
- **Vision:** PNG and JPEG input on one to four Sparks, up to 32 images (16,384 image tokens) per request, with 3.55× faster tensor-core image attention and nothing extra to download
- **Three APIs:** OpenAI `/v1/chat/completions` and [`/v1/responses`](docs/running.md#responses-api), Anthropic `/v1/messages` (works with Claude Code), with live streaming of thinking, text and tool calls

Everything above is on by default. Optional: [turn vision off](docs/vision.md#enable-or-disable-vision), [steer with a GLP vector or serve stock + Weightless side by side](docs/glp.md#serving-stock-and-weightless-glp-simultaneously---glp-dual-model), or [change any setting](docs/tuning.md).

## 📊 Performance

Default settings, vision on, CUDA 13.5.79 build, GPU clock capped at 2,200&nbsp;MHz (except TP=4 Switchless Ring SparkIndex 2.3, measured uncapped). TP=2 and TP=1: CUDA 13.5.79 build, GPU clock capped at 2,200&nbsp;MHz. Speeds are in tok/s.

| Test | TP=4 Switched (v0.15.0) | TP=4 Switchless Ring (v0.18.0) | TP=3 Switchless Ring (v0.16.0) | TP=2 (v0.19.0) | TP=1 (v0.19.0) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SparkIndex 2.3** ([SparkModelBench](https://github.com/enntity/sparkmodelbench)) | **95.3** (`93.4` curr.) | **95.5** (`#1 Unchanged`, uncapped) | **85.2** | after the release | after the release |
| One stream, code | 136.8 | **142.2** | 105.7 | – | – |
| One stream, prose | 84.3 | **87.6** | 65.3 | – | – |
| One stream, structured | 187.1 | **193.6** | 142.3 | – | – |
| One stream, `speedbench` quick (geomean) | 101.0§ | **107.5**† | 80.7 | {{tp2.speedbench.geomean}} | {{tp1.speedbench.geomean}} |
| 8 streams (`sparkDash`) | 213.7 | **215.3**† | 163.3 | {{tp2.sparkdash.c8}} | {{tp1.sparkdash.c8}} |
| 32 streams (`sparkDash`) | 409.2 | 403.9† | 315.5 | – | – |
| 64 streams (`sparkDash`) | 547.5 | **553.2**† | 437.2 | – | – |
| Cold prefill, 32K | **17,143** | 16,717 | 12,671 | {{tp2.sparkdash.prefill_32k}}‡ | {{tp1.sparkdash.prefill_32k}}‡ |
| Cold prefill, 128K | **17,986** | 17,630 | 13,514 | {{tp2.sparkdash.prefill_128k}}‡ | {{tp1.sparkdash.prefill_128k}}‡ |
| Cold prefill, 256K | **17,486** | 17,159 | 13,398 | {{tp2.sparkdash.prefill_256k}}‡ | {{tp1.sparkdash.prefill_256k}}‡ |
| 2-hop needles found | 24 of 24 | 24 of 24 | 24 of 24 | {{tp2.smb.needles}} of 24 | {{tp1.smb.needles}} of 24 |

TP=2 and TP=1 have 16 request slots, so there are no results with 32 and 64 streams. Their SparkIndex and the rows with one stream for code, prose and structured text need the full SparkModelBench, which follows after the release.

‡Cold prefill of TP=2 and TP=1 is measured with `sparkDash` (tokens / time to first token), and that of the other topologies with SparkModelBench. The two tools use different prompts, so do not compare these cells directly.

§Measured at temperature 1.0. The other values of this row are from temperature 0.

**More for TP=4 Switchless Ring (v0.18.0):** SparkModelBench `#1 Unchanged` / `#2 Overall`, quality `11/12`, fidelity `20.0/20.0` (`NLL 0.87145`, `0` non-finite), `24/24` needles in `47.32 s`, staggered C4 `13.41 s` uncapped (`13.74 s` capped, `1.18 s` max gap), uncapped decode `142.8` code / `88.3` prose / `194.8` structured (`#1 Overall`) and C8 `311.9 tok/s`, warm replay `4–14 ms` (`19.2–22.5M tok/s`). (†`sparkDash` multi-stream, `speedbench` `107.5 tok/s`, RealMark `1,779.0 · 98.1% (A)`, and 5-image Vision `2.95–3.23 s` were last measured in v0.17.0.)

**More for TP=3:** SparkModelBench quality 11/12 and fidelity 20.0/20.0, warm replay in 4–10&nbsp;ms, `sparkDash` 128K prefill 14,094&nbsp;tok/s, RealMark quick 1,641.3 · 98.5% (A), speedbench quick 80.7&nbsp;tok/s geomean with 147.5&nbsp;ms to first token.

[All TP=4 Switched results](docs/tp4.md#results) · [All TP=4 Ring results](docs/switchless-ring.md#benchmarks) · [All TP=3 results](docs/tp3.md#benchmarks) · [All TP=2 results](docs/tp2.md#results) · [All TP=1 results](docs/tp1.md#results) · [More benchmarks and methods](docs/benchmarks.md) · [What "lossless" covers](docs/quality.md)

## 🚀 Quick start

Run everything from **rank 0**, the first Spark. It needs SSH without a password to every Spark, including itself, and about 1.1&nbsp;TB of free disk space. A single Spark needs no SSH.

1. **Pick a topology** in the table above and cable the Sparks as its page shows.
2. **[Build](docs/running.md#1-build-on-gb10)** the engine and the server. For the numbers above, use the [CUDA 13.5.79 build](docs/running.md#optional-side-by-side-cuda-13579-build-ptx-9192).
3. **[Download and pack](docs/running.md#2-pin-the-checkpoint-and-pack-all-ranks)** the model for your number of Sparks.
4. **[Copy](docs/running.md#3-distribute-and-verify-each-rank)** each Spark its share. With one or two Sparks, take steps 3 and 4 from [TP=1](docs/tp1.md#pack-the-model) or [TP=2](docs/tp2.md#pack-the-model).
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

ds41-fast builds on the work of others: DeepSeek AI (model), NVIDIA (DGX Spark), Andy Shu (`dsgb10`), Patrick Moorhead (`pico-dgx-ds4`), MiaAI-Lab and contributors (recipes, `sparkDash`, two-Spark work), Carsen Klock (RAD), Christopher Owen (`dgx-spark-networking`, switchless ring, `spark-ds41f`, formal-verification audit, display memory and SSD offload ideas), Jason McCartney (`SparkModelBench`), Alex Ellis (`RigMark`), `@nickharris808` (`certhead`), Matt Suiche (GLP and Weightless), `@pedrib` (dual-model GLP request) and Kindling AI (RealMark). [Credits](CREDITS.md) has the full list with links.

The code uses the [MIT License](LICENSE). Model weights are a separate download under their upstream terms.
