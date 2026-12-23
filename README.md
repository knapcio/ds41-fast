# ds41-fast ⚡

**Run [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on three or four NVIDIA DGX Sparks: original weights, lossless, with or without a switch.**

There is no framework underneath. A custom C++/CUDA engine runs the model, the Sparks talk to each other over 200G RoCE, and a small Rust server speaks the OpenAI and Anthropic APIs.

Version **v0.15.0** · [Changelog](CHANGELOG.md) · [Quick start](#-quick-start) · [Docs](#-docs)

## 🧭 Pick your topology

| Topology | You need | Status | SparkIndex 2.3 | Decode, code | Prefill, 128K |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **[TP=4 Switched](docs/tp4.md)** | 4 Sparks, 200G RoCE switch | ✅ Default | **95.3** | 136.8&nbsp;tok/s | 17,986&nbsp;tok/s |
| **[TP=4 Switchless Ring](docs/switchless-ring.md)** | 4 Sparks, 4 cables | ☑️ Opt-in build | not measured by us | not measured by us | not measured by us |
| **[TP=3 Switchless Ring](docs/tp3.md)** | 3 Sparks, 3 cables | 🧪 Preview | **85.1** | 106.4&nbsp;tok/s | 13,363&nbsp;tok/s |
| **[TP=3 Switched](docs/tp3.md#behind-a-switch)** | 3 Sparks, 200G RoCE switch | 🧪 Experimental | in progress ¹ | in progress ¹ | in progress ¹ |

¹ Behind-a-switch TP=3 benchmark is in progress; switchless ring numbers above are from a qualified 7-lane SparkModelBench run (built-in defaults, CUDA 13.5.79 build, 2,200&nbsp;MHz cap, Vision ON, 8.4M elastic KV pool).

TP is the number of Sparks that share the model. Build, APIs and tuning are the same for all four. The weights are packed for three or for four Sparks, and one pack does not work for the other.

## ✨ What you get

- **Lossless:** original weights, no lossy quantization, and the same output alone or under load
- **Fast:** 137&nbsp;tok/s on code for one stream and 547&nbsp;tok/s across 64 streams on four Sparks
- **Prefix caching:** a short new turn on a 64K conversation gets its first token in 628&nbsp;ms instead of 4,229&nbsp;ms
- **Long context:** up to 1M tokens per request, up to 128K tokens per answer, 64 request slots
- **Vision:** PNG and JPEG input, on by default with four Sparks, nothing extra to download
- **Three APIs:** OpenAI `/v1/chat/completions` and [`/v1/responses`](docs/running.md#responses-api), Anthropic `/v1/messages` (works with Claude Code), with live streaming of thinking, text and tool calls

Everything above is on by default. Optional: [turn vision off](docs/vision.md#enable-or-disable-vision), [steer the model with a GLP vector](docs/glp.md), or [change any setting](docs/tuning.md).

## 📊 Performance

**TP=4 Switched, v0.15.0:** default settings, CUDA 13.5.79 build, GPU clock capped at 2,200&nbsp;MHz.

| Test | Result |
| :--- | :--- |
| **SparkIndex 2.3** ([SparkModelBench](https://github.com/enntity/sparkmodelbench)) | **95.3** |
| One stream, code / prose / structured | **136.8** / 84.3 / 187.1&nbsp;tok/s |
| 8 / 32 / 64 streams (`sparkDash`) | 213.7 / 409.2 / **547.5**&nbsp;tok/s |
| Cold prefill, 32K / 128K / 256K | 17,143 / **17,986** / 17,486&nbsp;tok/s |
| 2-hop needles, 16K to 128K | 24 of 24 |

[All v0.15.0 results](docs/tp4.md#results) · [More benchmarks and methods](docs/benchmarks.md) · [What "lossless" covers](docs/quality.md)

**TP=3 Switchless Ring:** SparkIndex&nbsp;2.3 **85.1** (106.4 / 66.8 / 142.8&nbsp;tok/s decode, 13,363&nbsp;tok/s cold prefill at 128K, 24/24 2-hop needles, 0.005–0.037&nbsp;s warm replay). [All TP=3 results](docs/tp3.md#benchmarks)

## 🚀 Quick start

Run everything from **rank 0**, the first Spark. It needs SSH without a password to every Spark, including itself, and about 1.1&nbsp;TB of free disk space.

1. **Pick a topology** in the table above and cable the Sparks as its page shows.
2. **[Build](docs/running.md#1-build-on-gb10)** the engine and the server. For the numbers above, use the [CUDA 13.5.79 build](docs/running.md#optional-side-by-side-cuda-13579-build-ptx-9192).
3. **[Download and pack](docs/running.md#2-pin-the-checkpoint-and-pack-all-ranks)** the model for three or four Sparks.
4. **[Copy](docs/running.md#3-distribute-and-verify-each-rank)** each Spark its share.
5. **Configure and launch:**

```bash
cp -n scripts/cluster.conf.example cluster.conf    # three Sparks: scripts/cluster3.conf.example
"${EDITOR:-vi}" cluster.conf                       # hosts, addresses, RDMA devices
scripts/cluster_start.sh --config cluster.conf --dry-run
scripts/cluster_start.sh --config cluster.conf

curl -fsS http://127.0.0.1:8199/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Say hello."}],"max_tokens":64}'
```

The number of hosts in the file selects three or four Sparks. To stop, run `scripts/cluster_stop.sh --config cluster.conf`.

The server listens on `127.0.0.1:8199` on rank 0 only and has no authentication. Cached prefixes are shared between requests, so [turn caching off](docs/running.md#multi-turn-prefix-caching) if your users must be kept apart.

**Upgrading?** [Keep your packs](docs/running.md#upgrading-from-an-earlier-version). The old script names (`cluster_4x_start.sh` and so on) still work.

## 📚 Docs

| Your topology | Every topology | Background |
| :--- | :--- | :--- |
| [TP=4 Switched](docs/tp4.md) | [Operations](docs/running.md) | [Architecture](docs/architecture.md) |
| [TP=4 Switchless Ring](docs/switchless-ring.md) | [Tuning](docs/tuning.md) | [Design notes](docs/design-notes.md) |
| [TP=3, both kinds](docs/tp3.md) | [Vision](docs/vision.md) · [GLP steering](docs/glp.md) | [Benchmarks](docs/benchmarks.md) · [Quality](docs/quality.md) · [Tools](tools/README.md) |

## 🙏 Credits and license

ds41-fast builds on the work of others: DeepSeek AI (model), NVIDIA (DGX Spark), Andy Shu (`dsgb10`), Patrick Moorhead (`pico-dgx-ds4`), MiaAI-Lab (recipes and `sparkDash`), Christopher Owen (`dgx-spark-networking`, switchless ring), Jason McCartney (`SparkModelBench`), Alex Ellis (`RigMark`), `@nickharris808` (`certhead`), Matt Suiche (GLP and Weightless) and Kindling AI (RealMark). [Credits](CREDITS.md) has the full list with links.

The code uses the [MIT License](LICENSE). Model weights are a separate download under their upstream terms.
