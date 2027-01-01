# Benchmarks & Calibration

This page keeps **measurements on real hardware** (Blackwell GB10) apart from **projections of an offline simulator**.

---

## Where the numbers are

| Topology | Results |
| :--- | :--- |
| One to four Sparks, newest version | [`speedbench` and `sparkDash` against v0.21.0](#against-v0210) |
| TP=4 Switched, v0.15.0 | [SparkModelBench and `sparkDash`](tp4.md#results). Everything below that names no other topology was measured on this one too |
| TP=4 Switchless Ring | [SparkModelBench from v0.18.0; `sparkDash`, `speedbench`, `RealMark` and Vision from v0.17.0](switchless-ring.md#benchmarks) |
| TP=3 Switchless Ring, v0.20.0 | [`speedbench` and `sparkDash`](tp3.md#benchmarks); SparkModelBench and `RealMark` from v0.16.0 |
| TP=2, v0.20.0 | [`speedbench` and `sparkDash`](tp2.md#results); SparkModelBench from v0.19.0 |
| TP=1, v0.20.0 | [`speedbench` and `sparkDash`](tp1.md#results); SparkModelBench from v0.19.0 |

**If you compare topologies:**

- **`speedbench`:** TP=4 Switched used temperature 1 and three seeds, 90 runs in all. TP=4 Switchless Ring has 30 runs. One, two and three Sparks used temperature 0 and one run per prompt in each of two starts, with up to 160 tokens per answer.
- <a id="speedbench-effort"></a>**`speedbench` and reasoning effort:** tables up to v0.21.0 ran with effort 75 (`--effort high`), while the [v0.22.0 comparison](#against-v0210) uses `speedbench`'s default effort (`low`, inside `chat_template_kwargs`). Up to v0.20.2 the server ignored `low` there and used 75; since v0.20.3 it counts as 50, which gives other prompts, other answers and other tok/s.
- **Prefill:** the README and the [comparison with v0.21.0](#against-v0210) divide the length of the prompt by the full time to the first token. The pages for four Sparks give the rate of `sparkDash`, which is a little higher ([why](#how-sparkdash-measures)).

The tables on this page were not measured again for v0.15.0, so each one names its release. They use the [example configuration](../scripts/cluster.conf.example) with no GLP vector, and prefix caching is off (`DS41_PREFIX_PARK=0`) except in the [prefix caching section](#prefix-caching).

To run them yourself, see [Qualify and measure](running.md#qualify-and-measure).

## <a id="against-v0210"></a>v0.22.0 against v0.21.0

Measured on 2026-12-31. Default settings of each release (four Sparks: 64 slots on v0.21.0, 128 on v0.22.0; three Sparks: 64; one and two Sparks: 16), clean CUDA 13.5.79 build, vision on, GLP off, GPU clock capped at 2,200&nbsp;MHz, the same Sparks and the same questions for both versions.

- **Four alternating starts (`ABBA`: old, new, new, old)** on every topology, using `speedbench` (`balanced`, `agent`, `longctx`, and `load` up to 128 chats on four Sparks) with `speedbench`'s default reasoning effort (`low`), unlike the older v0.21.0 and earlier tables below which used `--effort high` (effort 75). Both individual starts of each version are listed below; a percentage is shown wherever both starts of v0.22.0 beat both starts of v0.21.0, or both are slower.
- **0-ULP parity:** all deterministic `T=0` outputs matched bit for bit across all four starts (`18/18` on one, two, three and four Sparks; `8/8 same as c1` across concurrent waves; `32/32` comparable rows across the four-Spark edit/rewrite matrix, plus `3/3` 128-chat rows matching `C=1` on v0.22.0 where v0.21.0 served 64 of 128; `4/4` across the thinking-to-answer code-copy probe).
- **Local `sparkDash`:** run directly on rank 0 against `127.0.0.1:8199` (no SSH tunnel), 512 tokens, temperature 1, thinking on, 3 reps per start (6 reps per version across the two starts).

### Four Sparks in a cable ring

Final release build. `speedbench` (`balanced`, `agent`, `longctx`, `load` 90&nbsp;s per level with thinking on), four alternating starts (`v0.21.0` A1 / A2 → `v0.22.0` B1 / B2):

| Metric | v0.21.0 (A1 / A2) | v0.22.0 (B1 / B2) | Difference |
| :--- | ---: | ---: | ---: |
| Cluster startup, s | 50 / 83 | **31 / 34** | −51% |
| One chat, average, tok/s | 116.3 / 116.2 | **117.0 / 117.0** | +0.6% |
| One chat, prose, tok/s | 99.9 / 98.1 | 99.6 / 99.5 | no clear change |
| One chat, code, tok/s | 129.1 / 128.7 | **130.3 / 130.6** | +1.2% |
| One chat, structured, tok/s | 129.4 / 129.3 | **129.9 / 130.2** | +0.5% |
| One chat, agentic, tok/s | 126.3 / 126.0 | **126.9 / 126.7** | +0.5% |
| One chat, long context, tok/s | 123.5 / 123.4 | 122.6 / 123.0 | **−0.5%** |
| 4 chats decode, tok/s | 194.6 / 193.9 | **196.0 / 199.2** | +1.7% |
| 16 chats decode, tok/s | 318.1 / 317.0 | **319.8 / 319.6** | +0.6% |
| 64 chats decode, tok/s | 520.0 / 493.6 | **551.5 / 554.6** | +9.1% (TTFT med 605/735 → 842/826&nbsp;ms, +24%; p90 1,061/1,184 → 846/829&nbsp;ms, −25%) |
| Load (90&nbsp;s), 64 chats block, tok/s | 441.9 / 439.0 | **457.7 / 457.0** | +3.8% (per-stream 7.6/7.5 → 8.2/8.1&nbsp;tok/s) |
| Load (90&nbsp;s), 128 chats block, tok/s | 437.3 / 440.8 *(64 slots)* | **657.0 / 654.7** *(128 slots)* | capacity 64 → 128 (per-stream 7.7/7.6 → 6.1/6.0&nbsp;tok/s; TTFT med ~473 → ~742&nbsp;ms, p90 ~929 → ~1,719&nbsp;ms) |
| Agent, all 47 turns, tok/s | 124.9 / 124.3 | **125.8 / 125.7** | +0.9% |
| Agent turn 1 / turns 2+ median, tok/s | 134.0/133.4 · 119.6/118.3 | 130.6/131.1 · 117.5/117.4 | **−2.2%** / **−1.2%** |
| Agent turns 2+ TTFT, ms | 160.5 / 159.8 | 162.2 / 160.3 | no clear change |
| Cold prefill 8K, tok/s | 10,550 / 10,512 | **10,903 / 10,857** | +3.3% |
| Cold prefill 128K, tok/s | 16,123 / 15,993 | **16,548 / 16,592** | +3.2% (8.13/8.20 → 7.92/7.90&nbsp;s) |
| Cached TTFT 2K, s | 0.429 / 0.431 | **0.070 / 0.073** | −83% |
| Cached TTFT 8K, s | 0.605 / 0.609 | **0.069 / 0.072** | −88% |
| Cached TTFT 32K, s | 0.615 / 0.618 | **0.075 / 0.069** | −88% |
| Cached TTFT 128K, s | 0.736 / 0.736 | **0.074 / 0.074** | −90% |
| Decode after 128K prompt, tok/s | 103.1 / 101.8 | 98.8 / 99.1 | **−3.4%** *(different texts)* |

*At 128 chats in `load`, v0.21.0 defaults to 64 slots and refuses requests above 64 with HTTP 503, so its 437–441&nbsp;tok/s row reflects 64 active chats; v0.22.0 holds all 128 chats at once (~656&nbsp;tok/s aggregate), while each individual chat runs slower (~6.0 vs ~7.6&nbsp;tok/s per stream).*

High-concurrency, edit/rewrite, and small-loss rows on four Sparks (final release build, exact same four alternating starts, fixed seeds; `32/32` comparable rows 0-ULP bit-identical vs v0.21.0, and `3/3` 128-chat rows match `C=1` on v0.22.0):

| Workload | Chats | Mode | v0.21.0 (A1 / A2) | v0.22.0 (B1 / B2) | Difference | Max TTFT (A → B) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| Prose | 1 | T=1 | 88.6 / 88.2 | 88.3 / 88.7 | no clear change | 0.12 → 0.12&nbsp;s |
| Prose | 16 | T=1 | 303.7 / 301.2 | 299.5 / 300.3 | **−0.8%** | 0.39 → 0.38&nbsp;s |
| Prose | 64 | T=0 | 559.8 / 554.6 | 558.7 / 570.8 | no clear change | 0.86 → 0.68&nbsp;s |
| Prose *(64→128 slots)* | 128 | T=0 | 562.8 / 550.8 *(64/128)* | **807.1 / 810.1** *(128/128)* | capacity 64 → 128 | 0.88 → 1.18&nbsp;s |
| Code | 1 | T=0 | 111.3 / 111.2 | 110.5 / 110.1 | **−0.9%** | 0.10 → 0.09&nbsp;s |
| Code | 64 | T=1 | 610.9 / 607.5 | **669.7 / 661.8** | +9.3% | 1.51 → 1.08&nbsp;s |
| Code | 64 | T=0 | 672.2 / 677.4 | **771.0 / 762.5** | +13.6% | 0.85 → 0.64&nbsp;s |
| Code *(64→128 slots)* | 128 | T=0 | 679.3 / 680.0 *(64/128)* | **1,008.5 / 1,007.7** *(128/128)* | capacity 64 → 128 | 0.90 → 1.30&nbsp;s |
| Tool-call edits | 1 | T=1 | 112.1 / 111.9 | 109.7 / 109.5 | **−2.1%** | 0.42 → 0.44&nbsp;s |
| Tool-call edits | 16 | T=1 | 318.5 / 309.4 | **402.7 / 374.1** | +23.7% | 7.32 → 3.75&nbsp;s |
| Tool-call edits | 64 | T=1 | 444.6 / 437.7 | **562.4 / 586.7** | +30.2% | 34.7 → 16.6&nbsp;s |
| Tool-call edits | 1 | T=0 | 223.9 / 221.1 | **340.9 / 342.5** | +53.6% | 0.52 → 0.55&nbsp;s |
| Tool-call edits | 16 | T=0 | 436.5 / 429.6 | **840.4 / 826.1** | +92.4% | 7.90 → 4.07&nbsp;s |
| Tool-call edits | 64 | T=0 | 473.3 / 464.6 | **898.6 / 901.8** | +92.0% | 36.9 → 17.5&nbsp;s |
| Whole-file rewrite | 1 | T=1 | 172.5 / 170.5 | **205.5 / 205.7** | +19.9% | 0.38 → 0.39&nbsp;s |
| Whole-file rewrite | 16 | T=1 | 375.9 / 384.3 | **395.5 / 387.3** | +3.0% | 6.53 → 3.05&nbsp;s |
| Whole-file rewrite | 64 | T=1 | 512.8 / 521.1 | **576.0 / 591.5** | +12.9% | 31.4 → 13.2&nbsp;s |
| Whole-file rewrite | 1 | T=0 | 267.5 / 265.4 | **612.1 / 608.9** | +129.1% | 0.37 → 0.38&nbsp;s |
| Whole-file rewrite | 16 | T=0 | 588.0 / 574.0 | **1,098.2 / 1,046.5** | +84.6% | 6.67 → 3.27&nbsp;s |
| Whole-file rewrite | 64 | T=0 | 653.6 / 649.0 | **1,100.6 / 1,046.1** | +64.8% | 34.0 → 12.5&nbsp;s |
| Single edit, whole file | 1 | T=0 | 279.7 / 277.5 | **610.2 / 605.5** | +118.2% | 0.37 → 0.38&nbsp;s |
| Single edit, whole file | 16 | T=0 | 599.1 / 596.2 | **1,296.5 / 1,289.0** | +116.3% | 6.68 → 2.96&nbsp;s |
| Mixed | 1 | T=1 | 111.5 / 111.6 | 111.3 / 111.2 | **−0.2%** | 0.13 → 0.14&nbsp;s |
| Mixed | 1 | T=0 | 111.5 / 111.5 | 110.6 / 109.2 | **−1.4%** | 0.10 → 0.10&nbsp;s |
| Mixed | 16 | T=1 | 292.6 / 310.1 | **324.1 / 341.8** | +10.5% | 4.29 → 2.08&nbsp;s |
| Mixed | 64 | T=1 | 468.6 / 478.8 | **534.9 / 550.5** | +14.6% | 18.8 → 8.0&nbsp;s |
| Mixed | 16 | T=0 | 385.7 / 379.4 | **433.0 / 443.9** | +14.6% | 5.03 → 2.62&nbsp;s |
| Mixed | 64 | T=0 | 538.6 / 537.8 | **719.4 / 718.7** | +33.6% | 20.8 → 11.0&nbsp;s |
| Mixed *(64→128 slots)* | 128 | T=0 | 541.2 / 533.8 *(64/128)* | **799.2 / 823.6** *(128/128)* | capacity 64 → 128 | 19.2 → 22.9&nbsp;s |
| Thinking→answer code copy | 1 / 4 / 8 / 16 | T=1 (fixed seed) | 130.7/129.4 · 215.6/213.3 · 286.5/284.1 · 366.2/363.7 | 129.4/128.9 · 215.3/216.7 · 286.4/286.1 · **370.6/370.2** | flat at 1–8; **+1.5%** at 16 | 0-ULP |

Local `sparkDash` on four Sparks (`127.0.0.1:8199`, 512 tokens, temperature 1, thinking on, unseeded, 6 reps per version across the two starts — median and mean aggregate tok/s):

| Chats | Prose v0.21.0 (med / mean) | Prose v0.22.0 (med / mean) | Prose TTFT (A → B) | Code v0.21.0 (med / mean) | Code v0.22.0 (med / mean) | Code TTFT (A → B) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 102.9 / 100.5 | 98.8 / 98.8 | 121 → 116&nbsp;ms | 181.2 / 186.8 | 186.2 / 184.5 | 174 → 181&nbsp;ms |
| 2 | 142.3 / 142.8 | 143.7 / 144.6 | 172 → 168&nbsp;ms | 236.6 / 240.6 | 254.1 / 243.0 | 238 → 230&nbsp;ms |
| 4 | 202.4 / 201.1 | 202.9 / 202.8 | 204 → 194&nbsp;ms | 323.2 / 324.8 | 320.9 / 313.2 | 314 → 293&nbsp;ms |
| 8 | 276.1 / 276.3 | 277.6 / 278.0 | 276 → 261&nbsp;ms | 457.2 / 448.6 | 444.6 / 445.7 | 309 → 309&nbsp;ms |
| 16 | 371.5 / 375.2 | **381.7 / 383.1** (+2.1%) | 282 → 282&nbsp;ms | 572.2 / 562.8 | **594.3 / 591.1** (+5.0%) | 429 → 432&nbsp;ms |

*Unseeded `T=1` `sparkDash` prose at 1 chat spans 92.1–104.7&nbsp;tok/s on v0.21.0 and 95.3–102.5 on v0.22.0; on the fixed-seed prose prompt above, both versions are identical within noise (88.6/88.2 vs 88.3/88.7&nbsp;tok/s).*

**Sustained 128-chat soak (final release build, 15 minutes, thinking on, four Sparks, default settings):** `speedbench load --conc 128 --duration 900` completed **2,249 of 2,249 requests with 0 errors** (all 2,249 with thinking active, 575,744 output tokens, 524,874 reasoning tokens, 619.1&nbsp;tok/s overall block throughput, 5.28&nbsp;tok/s per-stream median, 618.7&nbsp;ms median / 767.6&nbsp;ms p90 TTFT). Steady-state throughput stayed flat between 610.0 and 615.2&nbsp;tok/s across minutes 3–14, with 21.0–21.9&nbsp;GiB (21,457–22,395&nbsp;MiB) `MemAvailable` remaining on all four Sparks after the run and 1 minute later (0 swap growth).

### Three Sparks in a cable ring

`speedbench` (`balanced`, `agent`, `longctx`), four alternating starts (`v0.21.0` A1 / A2 → `v0.22.0` B1 / B2, 64 slots) — measured on an earlier build of v0.22.0; final-build verification follows below:

| Metric | v0.21.0 (A1 / A2) | v0.22.0 (B1 / B2) | Difference |
| :--- | ---: | ---: | ---: |
| One chat, average, tok/s | 93.6 / 93.4 | 92.0 / 94.0 | no clear change |
| One chat, prose, tok/s | 78.0 / 78.2 | **78.4 / 78.4** | +0.4% |
| One chat, code, tok/s | 99.1 / 98.5 | **100.4 / 100.1** | +1.5% |
| One chat, multilingual, tok/s | 83.8 / 83.9 | 82.6 / 82.5 | **−1.6%** |
| 4 chats decode, tok/s | 153.6 / 153.7 | **153.9 / 153.9** | +0.2% |
| 16 chats decode, tok/s | 249.8 / 249.6 | 249.5 / 248.1 | **−0.4%** |
| 64 chats TTFT med / p90, ms | 697/700 · 1,264/1,255 | 1,070/957 · **1,073/960** | med **+45%**, p90 −19% |
| Agent turns 2+ cache hit | 77.6% / 77.6% | **100.0% / 100.0%** | +22.4 pp |
| Agent turns 2+ TTFT, ms | 420.4 / 424.8 | **207.0 / 207.7** | −51% |
| Agent turns 2+ e2e, s | 2.153 / 2.157 | **2.022 / 2.023** | −6.1% |
| Cold prefill 2K, tok/s | 3,946 / 3,939 | 3,879 / 3,854 | **−1.9%** |
| Cold prefill 8K, tok/s | 8,656 / 8,622 | 8,515 / 8,523 | **−1.4%** |
| Cold prefill 32K, tok/s | 12,363 / 12,477 | 12,462 / 12,354 | no clear change |
| Cold prefill 128K, tok/s | 12,940 / 13,043 | 12,772 / 12,892 | **−1.2%** |
| Cached TTFT 2K, s | 0.524 / 0.522 | **0.086 / 0.084** | −84% |
| Cached TTFT 8K, s | 0.738 / 0.739 | **0.085 / 0.087** | −88% |
| Cached TTFT 32K, s | 0.756 / 0.754 | **0.088 / 0.087** | −88% |
| Cached TTFT 128K, s | 0.914 / 0.912 | **0.089 / 0.091** | −90% |
| Decode after 32K prompt, tok/s | 86.9 / 82.2 | 80.9 / 81.5 | **−4.0%** |

**Final-build verification on three Sparks (clean release CUDA 13.5 binary, 0-ULP verified):** startup `33 s`, `balanced` one chat average `94.0 tok/s` (`18/18` valid), 4 chats decode `152.9 tok/s` (`8/8 same as c1`), 16 chats decode `249.2 tok/s` (`8/8 same as c1`), fixed-seed `sparkDash code` `310.5 tok/s` at 8 chats and `465.3 tok/s` at 16 chats (`0-ULP`), `longctx` cached TTFT `2K/8K/32K`: `0.085 / 0.086 / 0.088 s` (`32K` cold `12,386 tok/s`, decode `79.1 tok/s`).

Pre-final TP=3 paired edit/code check (single paired run `v0.21.0` → pre-final `v0.22.0`, 0-ULP verified):

- **`sparkDash code` (unseeded `T=1`, 3 reps, medians at 4 / 8 / 16 chats):** `248.3 / 333.4 / 463.5 → 248.9 / 331.2 / 464.6 tok/s`.
- **Thinking→answer code copy (fixed seed, `T=1`, 1,280 tok, 0-ULP):** 1 / 4 / 8 / 16 chats: `99.8 / 159.3 / 216.7 / 282.4 → 99.0 / 157.1 / 218.4 / 288.6 tok/s`.
- **Edits & rewrites (0-ULP):** `single_edit` `T=0` 1 / 16 chats `214.7 / 515.8 → 480.5 / 705.8 tok/s` (+124% / +37%); `tool_edit` `T=0` 1 / 16 / 64 chats `177.4 / 370.4 / 383.8 → 286.8 / 513.1 / 542.1 tok/s` (+62% / +39% / +41%); `tool_edit` `T=1` 1 / 16 / 64 chats `107.2 / 264.8 / 357.1 → 111.7 / 301.8 / 416.3 tok/s` (+4% / +14% / +17%); `rewrite` `T=0` 1 / 16 / 64 chats `208.1 / 509.8 / 504.5 → 464.2 / 571.5 / 610.5 tok/s` (+123% / +12% / +21%); `rewrite` `T=1` 1 / 16 / 64 chats `127.5 / 297.3 / 422.3 → 149.3 / 302.3 / 415.6 tok/s` (+17% / +1.7% / −1.6%, max TTFT 39.4 → 17.7&nbsp;s).
- **Agent & `longctx` re-check:** agent turns 2+ TTFT `208.4 ms` (e2e `2.021 s`, 100% cache hit), cached TTFT `2K/8K/32K/128K`: `0.085 / 0.086 / 0.087 / 0.091 s`, cold 128K prefill `13,009 tok/s`.

### Two Sparks

`speedbench` (`balanced`, `agent`, `longctx`), four alternating starts (`v0.21.0` A1 / A2 → `v0.22.0` B1 / B2, 16 slots) — measured on an earlier build of v0.22.0; final-build verification follows below:

| Metric | v0.21.0 (A1 / A2) | v0.22.0 (B1 / B2) | Difference |
| :--- | ---: | ---: | ---: |
| One chat, average, tok/s | 57.9 / 57.9 | **59.4 / 59.4** | +2.6% |
| One chat, prose, tok/s | 51.4 / 51.4 | **52.4 / 52.7** | +2.2% |
| One chat, code, tok/s | 62.6 / 62.7 | **64.8 / 65.0** | +3.6% |
| One chat, structured, tok/s | 67.3 / 67.2 | **70.3 / 70.2** | +4.5% |
| 4 chats decode, tok/s | 99.3 / 99.6 | **101.3 / 101.7** | +2.1% |
| 16 chats decode, tok/s | 136.6 / 136.7 | **146.9 / 146.4** | +7.3% |
| Agent turns 2+ TTFT, ms | 438.7 / 440.4 | **430.6 / 429.3** | −2.2% |
| Cold prefill 8K, tok/s | 4,099 / 4,084 | **4,160 / 4,156** | +1.6% |
| Cold prefill 32K, tok/s | 7,066 / 7,055 | **7,085 / 7,098** | +0.4% |
| Cached TTFT 2K, s | 1.313 / 1.306 | **1.002 / 1.000** | −24% |
| Cached TTFT 8K, s | 1.717 / 1.716 | **0.968 / 0.965** | −44% |
| Cached TTFT 32K, s | 1.850 / 1.826 | **1.011 / 1.005** | −45% |

**Final-build verification on two Sparks (clean release binaries, 0-ULP verified):**
- **CUDA 13.5:** startup `43 s`, `balanced` one chat average `59.4 tok/s`, 4 chats decode `101.2 tok/s` (`8/8 same as c1`), 16 chats decode `145.9 tok/s` (`8/8 same as c1`), `longctx` 32K cold `7,045 tok/s`, cached TTFT `2K/8K/32K`: `1.10 / 0.94 / 1.07 s`.
- **Thinking→answer code copy (fixed seed, `T=1`, 1,280 tok, 0-ULP):** `v0.21.0` `65.1 / 103.4 / 154.8` → final CUDA 13.5 **`65.3 / 105.1 / 167.8 tok/s`** (+0.3% / +1.6% / +8.4% at 1 / 4 / 16 chats); final CUDA 13.0 **`64.9 / 104.9 / 167.2 tok/s`** (bit-identical hash and step count across CUDA 13.5 and 13.0).

### One Spark

`speedbench` (`balanced`, `longctx`), four alternating starts (`v0.21.0` A1 / A2 → `v0.22.0` B1 / B2, 16 slots) — measured on an earlier build of v0.22.0; final-build verification follows below:

| Metric | v0.21.0 (A1 / A2) | v0.22.0 (B1 / B2) | Difference |
| :--- | ---: | ---: | ---: |
| Startup, s | 59 / 59 | **47 / 51** | −17% |
| One chat, average, tok/s | 21.7 / 21.8 | **21.9 / 21.9** | +0.7% |
| One chat, prose, tok/s | 20.3 / 20.3 | 20.3 / 20.4 | no clear change |
| One chat, code, tok/s | 22.8 / 22.8 | **23.1 / 23.0** | +1.1% |
| One chat, structured, tok/s | 23.8 / 23.8 | 23.7 / 23.7 | **−0.4%** |
| One chat, multilingual, tok/s | 20.4 / 20.5 | 20.3 / 20.3 | **−0.7%** |
| One chat, long context, tok/s | 20.4 / 20.7 | **20.9 / 21.0** | +1.9% |
| 4 chats decode, tok/s | 26.1 / 26.1 | 26.2 / 26.1 | no clear change |
| 8 chats decode, tok/s | 27.0 / 27.0 | **27.5 / 27.5** | +1.9% |
| Cold prefill 2K, tok/s | 274 / 272 | 270 / 270 | **−1.0%** |
| Cold prefill 8K, tok/s | 914 / 917 | 893 / 893 | **−2.5%** |
| Cold prefill 32K, tok/s | 2,760 / 2,756 | 2,731 / 2,712 | **−1.3%** |
| Cached TTFT 2K, s | 7.273 / 7.321 | **1.105 / 1.118** | −85% |
| Cached TTFT 8K, s | 8.887 / 8.820 | **0.759 / 0.755** | −91% |
| Cached TTFT 32K, s | 8.869 / 8.896 | **1.009 / 0.970** | −89% |

**Final-build verification on one Spark (clean release CUDA 13.5 binary, 0-ULP verified):** startup `45 s`, `balanced` one chat average `21.8 tok/s` (`18/18` valid), 4 chats decode `26.1 tok/s` (`8/8 same as c1`), 8 chats decode `27.3 tok/s` (`8/8 same as c1`), `longctx` cached TTFT `2K/8K/32K`: `1.11 / 0.76 / 0.97 s` (`32K` cold `2,710 tok/s`, decode `21.6 tok/s`).

## <a id="against-v0204"></a>v0.21.0 against v0.20.4

Measured on 2026-12-29. Default settings, CUDA 13.5.79 build, vision on, GLP off, GPU clock capped at 2,200&nbsp;MHz, the same Sparks and the same questions for both versions.

- **Writing, several chats and our own texts:** four starts count each time, old, new, new, old. The answers were equal in all four. "No clear change" means that the two pairs (starts 1 and 2, starts 3 and 4) disagree.
- **`speedbench`, one chat:** version 0.3.0 quick, `--effort high`, temperature 0, 30 questions, geometric mean.
- **Several chats as in `sparkDash`:** essays with thinking, temperature 1, 400 tokens per answer, time of the first token included. Five rounds per start on four Sparks, four on three, three on two, two on one.
- **Reading as in `sparkDash`, and with `speedbench longctx`:** one start of each version, so differences of up to 1% say nothing. The rate is the length of the prompt divided by the full time to the first token. For `sparkDash` it is the median of the single rates, for `speedbench` the median length divided by the median time. The two use different texts. Not done on one Spark.

### Four Sparks in a cable ring

`speedbench`, one chat, tok/s:

| Kind | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| **Average** | 111.3 | **111.5** | +0.2% |
| Prose | 96.4 | **96.6** | +0.2% |
| Code | 123.3 | **123.8** | +0.4% |
| Structured | 125.9 | **126.1** | +0.2% |
| Agentic | 125.2 | **125.5** | +0.2% |
| Multilingual | 96.4 | **96.2** | −0.2% |
| Long context | 115.3 | **115.7** | +0.4% |

`speedbench longctx`, reading a new text, tok/s:

| Tokens | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| 8K | 10,559 | **10,491** | −0.6% |
| 32K | 15,614 | **15,554** | −0.4% |
| 64K | 15,477 | **15,481** | 0.0% |
| 128K | 16,132 | **16,256** | +0.8% |

Several chats as in `sparkDash`, all together, tok/s:

| Chats | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| 4 | 173.7 | **174.0** | +0.2% |
| 8 | 229.7 | **230.0** | +0.1% |

Reading a new text as in `sparkDash`, tok/s:

| Tokens | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| 8K | 13,047 | **13,053** | 0.0% |
| 32K | 17,116 | **17,149** | +0.2% |
| 64K | 18,170 | **18,095** | −0.4% |
| 128K | 18,485 | **18,441** | −0.2% |

Our own texts, median seconds to the first token, less is better. The new prompts are manual pages, the next turns are source code behind 16K tokens:

| Prompt | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| New, 2K | 0.453 | **0.454** | no clear change |
| New, 8K | 0.788 | **0.789** | no clear change |
| New, 32K | 2.150 | **2.154** | no clear change |
| New, 128K | 8.109 | **8.117** | no clear change |
| Next turn, 100 tokens | 0.155 | **0.155** | no clear change |
| Next turn, 300 tokens | 0.271 | **0.271** | no clear change |

One chat that writes a list and a source file from its history once more with small changes, after 40K tokens of conversation, at temperature 0 and without thinking: 277.6 → **278.6**&nbsp;tok/s (+0.4%). Most of such a text is copied, so it is much faster than new text.

The libraries measured here are those of the release. Its server was repaired afterwards: a request with pictures that can never fit gets the right error message.

In the runs for reading, our manual pages were read once more, with one start of each version: 1.7% slower with the new version at 32K tokens, 0.8% at 128K. The four starts in the table above show no clear change there.

The four starts replace an earlier series, in which the memory of the Sparks had not been prepared equally. Nothing of it is mixed in.

The control addresses (`DS41_PEERS`) were those of the Wi-Fi in both versions. Better use [those of the cables](switchless-ring.md#wired-200g-control-plane-ds41_peers).

### Three Sparks in a cable ring

`speedbench`, one chat, tok/s:

| Kind | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| **Average** | 86.6 | **86.7** | no clear change |
| Prose | 73.7 | **73.7** | no clear change |
| Code | 97.5 | **97.7** | +0.2% |
| Structured | 96.5 | **96.4** | no clear change |
| Agentic | 104.5 | **104.8** | +0.2% |
| Multilingual | 73.1 | **73.0** | no clear change |
| Long context | 88.5 | **88.4** | no clear change |

`speedbench longctx`, reading a new text, tok/s:

| Tokens | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| 8K | 8,618 | **8,582** | −0.4% |
| 32K | 12,367 | **12,372** | 0.0% |
| 128K | 12,968 | **12,999** | +0.2% |

Several chats as in `sparkDash`, all together, tok/s:

| Chats | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| 4 | 133.9 | **134.0** | no clear change |
| 8 | 177.9 | **177.9** | 0.0% |

Reading a new text as in `sparkDash`, tok/s:

| Tokens | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| 8K | 10,872 | **10,970** | +0.9% |
| 32K | 13,829 | **13,851** | +0.2% |
| 128K | 14,774 | **14,782** | +0.1% |

Our own texts, median seconds to the first token, less is better. The new prompts are manual pages, the next turns are source code behind 16K tokens:

| Prompt | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| New, 2K | 0.562 | **0.562** | −0.1% |
| New, 8K | 0.962 | **0.959** | no clear change |
| New, 32K | 2.688 | **2.684** | no clear change |
| New, 128K | 10.061 | **10.065** | no clear change |
| Next turn, 100 tokens | 0.192 | **0.193** | no clear change |
| Next turn, 300 tokens | 0.335 | **0.336** | no clear change |

One chat that writes a list and a source file from its history once more with small changes, after 40K tokens of conversation, at temperature 0 and without thinking: 215.3 → **215.2**&nbsp;tok/s (no clear change). Most of such a text is copied, so it is much faster than new text.

The libraries measured here are those of the release. Its server was repaired afterwards: a request with pictures that can never fit gets the right error message.

Three Sparks keep the speed settings of v0.20.4, so no gain was expected. When four agents worked at the same time, the first token of their short turns came later with the new version in both pairs, by 0.5% on average: 0.311 → 0.313&nbsp;s.

One more start of the new version was stopped before its first question and repeated, because the experts were read from RAM at 241&nbsp;GB/s. The test asks for at least 242.

An earlier series ended after its first pair: preparing the memory took longer than 8&nbsp;s twice. In the series above both versions had up to 15&nbsp;s for it. In that first pair the new version was 0.7% slower to the first token at 32K tokens and 0.5% at 128K. Nothing of it is mixed in.

The control addresses (`DS41_PEERS`) were those of the Wi-Fi in both versions. Better use [those of the cables](switchless-ring.md#wired-200g-control-plane-ds41_peers).

### Two Sparks

`speedbench`, one chat, tok/s:

| Kind | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| **Average** | 56.7 | **56.8** | +0.2% |
| Prose | 50.1 | **50.2** | +0.1% |
| Code | 61.1 | **61.2** | +0.2% |
| Structured | 63.0 | **63.1** | +0.1% |
| Agentic | 65.7 | **66.1** | +0.5% |
| Multilingual | 48.0 | **48.0** | no clear change |
| Long context | 59.5 | **59.8** | +0.5% |

`speedbench longctx`, reading a new text, tok/s:

| Tokens | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| 8K | 4,160 | **4,135** | −0.6% |
| 32K | 6,895 | **7,169** | +4.0% |
| 128K | 7,533 | **7,861** | +4.4% |

Several chats as in `sparkDash`, all together, tok/s:

| Chats | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| 4 | 90.8 | **90.8** | no clear change |
| 8 | 120.0 | **120.2** | +0.1% |

Reading a new text as in `sparkDash`, tok/s:

| Tokens | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| 8K | 6,271 | **6,271** | 0.0% |
| 32K | 8,621 | **9,238** | +7.2% |
| 128K | 9,184 | **9,896** | +7.8% |

Our own texts, median seconds to the first token, less is better. The new prompts are manual pages, the next turns are source code behind 16K tokens:

| Prompt | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| New, 2K | 1.499 | **1.502** | no clear change |
| New, 8K | 2.073 | **2.075** | +0.1% |
| New, 32K | 4.951 | **4.749** | −4.1% |
| New, 128K | 17.867 | **17.142** | −4.1% |
| Next turn, 100 tokens | 0.462 | **0.464** | no clear change |
| Next turn, 300 tokens | 0.915 | **0.918** | +0.3% |

One chat that writes a list and a source file from its history once more with small changes, after 40K tokens of conversation, at temperature 0 and without thinking: 134.5 → **134.6**&nbsp;tok/s (no clear change). Most of such a text is copied, so it is much faster than new text.

Measured with an earlier build of v0.21.0, except for the two tables on reading as in `sparkDash` and with `speedbench`, which ran with the libraries of the release. On two Sparks the engine makes the same choices in both builds.

The memory was sorted in all four starts that count. Two more starts of the new version were stopped before the first question and repeated: getting the free memory took longer than the limit of 8&nbsp;s, so the engine did not sort it. The third try counted, one more than I had planned. The release waits up to 15&nbsp;s, which helps in most of these cases, but not in all.

### One Spark

`speedbench`, one chat, tok/s:

| Kind | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| **Average** | 21.7 | **22.2** | +2.4% |
| Prose | 21.6 | **21.9** | +1.4% |
| Code | 22.5 | **23.1** | +2.7% |
| Structured | 23.9 | **24.4** | +2.0% |
| Agentic | 21.0 | **22.0** | +4.8% |
| Multilingual | 20.9 | **21.2** | +1.5% |
| Long context | 20.4 | **20.9** | +2.6% |

Several chats as in `sparkDash`, all together, tok/s:

| Chats | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| 4 | 29.4 | **30.0** | +2.0% |
| 8 | 32.4 | **33.1** | +2.3% |

Our own texts, median seconds to the first token, less is better. The new prompts are manual pages, the next turns are source code behind 16K tokens:

| Prompt | v0.20.4 | new | Difference |
| :--- | ---: | ---: | ---: |
| New, 2K | 8.535 | **8.511** | −0.3% |
| New, 8K | 10.126 | **10.136** | no clear change |
| New, 32K | 13.257 | **13.156** | −0.8% |
| New, 128K | 33.783 | **33.494** | −0.9% |
| Next turn, 100 tokens | 2.295 | **2.302** | no clear change |
| Next turn, 300 tokens | 4.510 | **4.477** | −0.7% |

Measured with an earlier build of v0.21.0. The release differs from it on one Spark in three points: it takes requests of up to 32&nbsp;MiB instead of 128, waits up to 15&nbsp;s instead of 8 for the free memory, and encodes pictures inside the request again. None of them changes a choice of the engine in these questions.

In the last of the four starts, one of v0.20.4, 0.6% fewer experts were in RAM, so the new version may look slightly too good in one of the two pairs. Two starts of the same version differed by up to 0.5% with one chat, 0.9% with 4 and 8 chats, 1.2% in reading new prompts of 32K and 128K tokens, and 1.5% in the next turn of 300 tokens. So only the gains in writing are clear.

## SparkIndex

| Topology | SparkIndex 2.3 | Version | Conditions |
| :--- | ---: | :--- | :--- |
| TP=4 Switched | 95.3 | v0.15.0 | The score at its release, 93.4 on the scale of v0.18.0 |
| TP=4 Switchless Ring | 95.5 | v0.18.0 | GPU clock not capped |
| TP=3 Switchless Ring | 85.2 | v0.16.0 | |
| TP=2 | 74.6 | v0.19.0 | Calculated with the script of the board on 2026-12-25 |
| TP=1 | 62.3 | v0.19.0 | Calculated with the script of the board on 2026-12-25 |

SparkIndex compares every entry with the fastest ones on the board of [SparkModelBench](https://github.com/enntity/sparkmodelbench), so the same run gets a lower score when faster entries join. Each topology found 24 of 24 needles in its full run.

## speedbench (v0.14.0)

Single stream, [`speedbench`](https://github.com/knapcio/speedbench) quick mode: 30 prompts × 3 seeds, `T=1.0`, thinking on. A shorter run on v0.15.0 (30 runs) gave 101.0&nbsp;tok/s geomean and 115.7&nbsp;ms median TTFT.

| Category | Decode |
| :--- | ---: |
| **All (geomean)** | **103.1&nbsp;tok/s** |
| Agentic | 122.4&nbsp;tok/s |
| Structured | 118.1&nbsp;tok/s |
| Code | 113.1&nbsp;tok/s |
| Long context | 101.8&nbsp;tok/s |
| Prose | 89.7&nbsp;tok/s |
| Multilingual | 88.5&nbsp;tok/s |

Median decode 103.4&nbsp;tok/s, median time to first token **113.7&nbsp;ms**. 90 of 90 runs valid, 2 of 2 sentinels identical.

`python3 scripts/ttft_probe.py --base-url http://127.0.0.1:8199` measures the time to first token of short cold prompts (15 runs per length) and of fully cached ones (30 replays per length) and prints median, p90 and maximum, which shows jitter that three runs miss.

Long prompts (`speedbench longctx`, v0.8.0), geometric mean of 3 documents per size:

| Context | Decode | TTFT | Tokens |
| :--- | ---: | ---: | ---: |
| 16K | 85.4&nbsp;tok/s | 1.50&nbsp;s | 18,670 |
| 64K | 92.9&nbsp;tok/s | 5.15&nbsp;s | 74,654 |

## Many streams

`sparkDash` with 1 and 4 streams (v0.13.0); 8 to 64 streams are [measured on v0.15.0](tp4.md#sparkdash):

| Streams | Total | Per stream | TTFT |
| ---: | ---: | ---: | ---: |
| 1 | 84.0&nbsp;tok/s | 86.7&nbsp;tok/s | 157&nbsp;ms |
| 4 | 157.2&nbsp;tok/s | 43.3&nbsp;tok/s | 244&nbsp;ms |

Short prompts, 256 output tokens each, `T=0` (v0.12.0). The last column compares each answer with the same request running alone, byte by byte. With 8 streams, 8 of 8 matched, so 54 of 54 in total.

| Streams | Code total | Prose total | Same as alone |
| ---: | ---: | ---: | :---: |
| 16 | 616.9&nbsp;tok/s | 381.3&nbsp;tok/s | 6/6 |
| 32 | 849.1&nbsp;tok/s | 521.3&nbsp;tok/s | 10/10 |
| 48 | 970.6&nbsp;tok/s | 630.8&nbsp;tok/s | 14/14 |
| 64 | **1,063.3&nbsp;tok/s** | **730.0&nbsp;tok/s** | 16/16 |

### Short request during solo prefill

Run `python3 tools/bench_pd_retention.py --mode issue90 --url http://127.0.0.1:8199` on an isolated server. The target and actual send offsets are fractions of the solo long request's time to first text. Positive drift means a late send. Use `--max-send-drift-ms 50` to reject trials more than 50 ms early or late. The JSON retains the measurements. Client sends alone cannot establish when the engine started reading a request.

### Pauses when another prompt arrives

Measure both sides of a prefill change. Running streams may pause less while the new requests wait longer for their first text.

On a dedicated, freshly started server with at least 12 slots, run
`python3 tools/bench_stream_pauses.py --port 8199 --case B`. It sends synthetic prompts to loopback. For this case, eight streams generate 384 tokens each. After ten nonempty text chunks per stream, two uncached prompts of about 65K tokens arrive together. Omit `--case B` to also exercise a single long prompt, staggered streams and shorter arrivals. Case A has 7,800 lines (about 131K prompt tokens). Allow at least 132,000 tokens of context including the 32-token response, or check the exact count with your tokenizer.

- Pool consecutive nonempty text-chunk gaps from the original streams that overlap the arrival window. Include a crossing gap in full. The window starts at the first arrival send after body preparation, connection setup and a common barrier. `arrival_start_s` gives each send time relative to the first resident send. Check their spread for client skew. The window ends at the later first text of the arrivals or the earliest last text of a resident, whichever comes first. Report truncated windows separately. A chunk may contain several tokens.
- Compare the nearest-rank p95 and maximum gap, each arrival's time to first text, total output tokens per second and the output digest. Reproduce with the same model, warmup, input order and output caps. Repeat on fresh launches. The final replay checks the first arrival's answer and is excluded from throughput.
- Vary `DS41_PREFILL_SLICE_GAP_MS` for long prompts. For a single prompt within the grace period, try `--case S` and compare [the separate maximum gap](tuning.md#ds41_prefill_slice_max_gap_ms). Keep the other controls fixed.

## Prefix caching

Time to first token, against a cold prefill of the same prompt. The document rows are one run, the others the median of 3.

| Prompt | Cold | Cached | Release |
| :--- | ---: | ---: | :--- |
| 18K, same prompt again | 1,442&nbsp;ms | 10.2&nbsp;ms | v0.7.9 |
| 57.5K, same prompt again | 3,824&nbsp;ms | 18.7&nbsp;ms | v0.8.0 |
| 20K + 282 new tokens | 1,631&nbsp;ms | 997&nbsp;ms | v0.7.9 |
| 64K + 286 new tokens | 4,229&nbsp;ms | 628&nbsp;ms | v0.8.0 |
| 64K + 6,021 new tokens | 4,733&nbsp;ms | 651&nbsp;ms | v0.7.9 |
| 17K document, new question | 1.40&nbsp;s | 0.77&nbsp;s | v0.7.9 |
| 40K document, new question | 2.78&nbsp;s | 0.58&nbsp;s | v0.8.0 |
| 128K document, last 200 tokens edited | 8.79&nbsp;s | 0.64&nbsp;s | v0.8.0 |
| 128K document, edit at 64.5K | 5.77&nbsp;s | 2.13&nbsp;s | v0.8.0 |

How it works, and when a prefix is reused: [prefix caching](running.md#multi-turn-prefix-caching). Quality results (RealMark, `qeval`, needles) are in [Quality](quality.md).

### Shared chat prefixes on two Sparks (v0.22.1)

With [`DS41_PREFIX_BRANCHES=1`](tuning.md#ds41_prefix_branches), the median wait for the main chat to resume after four helpers finished fell from 1.04&nbsp;s to 0.41&nbsp;s. A chat with no helpers saw little change.

Two directly connected DGX Sparks (200&nbsp;Gb/s, CUDA 13.0) ran DeepSeek V4.1 Flash 1214 with 16 slots. Both runs used the [two-node profile](../scripts/cluster2.conf.example) with `DS41_TP2_EXTRA_HEADROOM_MIB=2048`, `DS41_TP2_PREFILL_BANK_SLOTS=48`, `DS41_PREFILL_LONG_ROWS=18432` and `DS41_PREFIX_CHAIN_MAX=4`. The chat test ran once with branches off, then once with branches on after a restart. It used a fixed order, so small differences may reflect [variation between starts](../CONTRIBUTING.md#measure-a-speedup).

**Time to first text (ms).** The local streaming client timed each request to the first nonempty answer text. Counts are per setting. The table pools three rounds and uses nearest-rank p90.

| Chat request | Count | Off p50 | On p50 | Off p90 | On p90 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Sequential follow-up | 36 | 412.6 | 410.9 | 512.7 | 509.7 |
| Helper in a batch of four | 48 | 2,514.0 | 1,101.1 | 3,527.8 | 1,687.3 |
| Main chat after the batch | 12 | 1,040.7 | 414.4 | 1,101.9 | 422.0 |

Each round started two independent chats with a synthetic weather log (32,801 tokens including the template), each with a fresh `cache_salt`. The table excludes the cold requests. In the sequential chat, the client kept each answer in the history for the next turn. It sent 12 follow-ups per round. In the other, four batches of four helpers branched from the same initial history. After each batch finished, the main chat continued with its own history, without the helpers' replies.

The client used `/v1/chat/completions` with temperature 0, `reasoning_effort="none"` and `max_tokens=16`. Prompt token counts and returned text matched across settings for all 96 follow-ups and six cold requests. Helpers reused 99.47% of input tokens with branches off and 99.55% with them on (sum of `cached_tokens` divided by sum of `prompt_tokens`). That fraction alone tells little about the wait for the first token.

**Editing the last two tokens.** A separate serial test recorded the resume level from the rank 0 `prefix_resume` log. Each comparison started with its own baseline. Raising the chain limit to 8 delayed the first fallback to level 3. With branches on and the limit at 4, all 30 edits used level 4 (`kept_end`).

| Comparison | Chain limit | Branches | Level 4 hits | First level 3 edit in each group | p50 (ms) | p90 (ms) |
| :--- | ---: | :--- | ---: | :--- | ---: | ---: |
| Chain limit | 4 | Off | 12/30 | 5, 5, 5 | 549.1 | 552.1 |
| Chain limit | 8 | Off | 24/30 | 9, 9, 9 | 53.9 | 553.9 |
| Branches | 4 | Off | 12/30 | 5, 5, 5 | 553.7 | 566.5 |
| Branches | 4 | On | 30/30 | None | 53.3 | 58.7 |

For each edit the streaming client used `/v1/completions` with temperature 0, `max_tokens=8` and `ignore_eos=true`. To repeat the edit pattern with [`ttft_probe.py`](../scripts/ttft_probe.py), tokenize its `UNIT` as `unit`, repeat it and take the first 32,768 token IDs as `ids`. Seed `ids` once per group with a fresh salt. For each `v` in `sorted(set(unit) - set(ids[-2:]))[:10]`, send `ids[:-2] + [v, v]` with the same salt using `first_token`. Time the ten edits only. Run three groups per setting.

### Concurrent edits near the end of a cached prefix

Run `python3 tools/bench_prefix_edits.py --port 8199` on a dedicated, freshly started loopback server with at least four slots and 60K context per stream. Prefer eight slots so an early edit is less likely to evict a different seed. Compare two otherwise identical runs, first with `DS41_L20_CKPT=0` and then with [checkpoints](tuning.md#ds41_l20_ckpt) enabled on every rank. Set the same memory budget on each rank and record it alongside your results.

Each group seeds four distinct synthetic prompts of roughly 54K tokens and issues two concurrent rounds of suffix edits. After three groups, a final edit revisits the first four prefixes. This exercises cache pressure without assuming any particular eviction order. The answer must contain the new number for every edit.

Each phase includes `lanes` in order 0 to 3. Their suffixes have 0, 32, 200 and 375 repeated sentences. Lane 3 reaches beyond the 2,176-token checkpoint range and serves as a control. Compare its six edits separately from the other lanes. `zero_reuse` counts requests with no cached tokens. A warning means all 24 edits were cold. Even nonzero reuse alone does not establish a checkpoint hit.

For each phase, `prefix_outcomes` sums the exact, checkpoint, resume and miss counters across its batches. It is `null` on engines without prefix statistics. Each batch must account for four requests. The counters cannot identify individual lanes or distinguish an L20 checkpoint from another checkpoint. Compare otherwise identical launches with L20 off and on.

Compare first-text median and nearest-rank p95 for seeds, edits and revisits separately. Check the input and cached token counts and compare the output digest before interpreting a speedup. Repeat with matched warmup and alternate launch order. For four revisits the p95 is the maximum. The client rejects cached seeds, incorrect answers and unrelated token generation during a batch.

## How `sparkDash` measures

- **Decode** uses prose, `temperature=1.0`, thinking on and `max_tokens=400`.
- **Prefill** uses cold, unique, synthetic prompts. The rate is tokens / (TTFT − overhead), where the overhead is the median time to first token of three very short prompts: about 0.1&nbsp;s on three and four Sparks, but 0.33&nbsp;s on two and 1.27&nbsp;s on one (v0.19.0), which read experts from the SSD even for a short prompt. So on one and two Sparks this net rate is higher than tokens / TTFT, most of all for short prompts; the pages for [one](tp1.md) and [two](tp2.md) Sparks give both. The TTFT column is the full measured time.

---

## Historical Microbenchmarks & Simulator Calibration

Archived single-node Blackwell GB10 (`sm_121a`, driver `595.91.07`, CUDA `13.0.88`, 121 GiB LPDDR5X) kernel measurements and offline simulator calibration used to gate architectural choices during engine bringup.

### GB10 Compute & Memory Hierarchy Microbenchmarks

| Tensor Core Instruction (`sm_121a`, 48 SMs) | Measured Peak (1× GB10) | 4× GB10 Aggregate | FLOP/clk/SM @ 2.2 GHz |
| :--- | ---: | ---: | ---: |
| `mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32` | `107.06 TFLOPS` | `428.2 TFLOPS` | `1014` |
| `mma.sync...kind::mxf8f6f4.m16n8k32.f32.e4m3.e2m1.ue8m0` | `214.00 TFLOPS` | `856.0 TFLOPS` | `2027` |
| `mma.sync...kind::mxf8f6f4.m16n8k32.f32.e4m3.e4m3.ue8m0` | `213.68 TFLOPS` | `854.7 TFLOPS` | `2023` |

- **`cudaMalloc` vs `cudaHostRegister` L2 retention:** `cudaMalloc` reached `248.0 GB/s` cold DRAM and `1,524.4 GB/s` L2-hot (`12 MB`), whereas `cudaHostRegister` reached `438.6 GB/s` (`3.5×` slower on GB10). Model weights and KV caches therefore stayed in `cudaMalloc` (today the KV pool uses CUDA virtual memory); `cudaHostRegister` is limited to `O_DIRECT` Engram and RDMA staging.
- **L2 eviction hints (`L2::evict_first` / `L2::evict_last`):** Re-reading `12.8 MB` (Shared Expert + Router Gate) after streaming `64 MB` of routed MoE weights improved from `0.0397 ms` (`330.5 GB/s`) to `0.0135 ms` (`969.5 GB/s`, `2.93×`).
- **L2 bubble-prefetch retention (`16 MB` set, `133 µs` compute bubble):** Cold DRAM read `0.0710 ms` (`236.3 GB/s`) vs L2-prefetched `0.0122 ms` (`1,374.6 GB/s`, `5.82×`).
- **Segmented CUDA Graphs:** 80-segment 40-layer graph replay measured `0.491 ms` vs `0.536 ms` eager launch while removing host-side router-to-MoE sync bubbles without GPU-polling RDMA hazards.

### MoE, Attention, LM Head & Engram Kernel Microbenchmarks

- **C1 MXFP4 MoE decode (`H=5120, I/rank=576`, 24 experts):** Native `<cuda_fp4.h>` + `uint4` with hybrid 1b/2b UE8M0 scales measured `0.298 ms` (`240.2 GB/s`, `+8.20%` vs `0.324 ms` / `231.8 GB/s` raw scales; `0 ULP`, `0 B` spills, 52 regs). Single-pass `mHC Sinkhorn-20` (`M=6`) measured `0.0496 ms/layer` (`max_diff = 0.00e+00`).
- **Layer-2 real-checkpoint MoE parity (`model-00005`):** RMSNorm + Top-6 router `0.00e+00` error; routed MoE `rel_err = 3.79e-07`, `0.1168 ms` at `M=1` (`230 GB/s`, `4.67 ms` × 40L); FP8 shared expert `0.0314 ms` (`282.0 GB/s`, `rel_err = 4.07e-7`).
- **Native `sm_121a` `MXFP8 × MXFP4` grouped MoE (`kernels/ds41_mxfp4_blackwell_mma.cu`, `max_rel = 2.18e-7` vs CPU ref):**

| Workload (Cold L2, Full `W1+W3+SwiGLU + act_quant + Grouped W2`) | `W1+W3+SwiGLU` | `W2 (+Gather)` | Total 1-Layer MoE | Reference |
| :--- | ---: | ---: | ---: | :--- |
| Wide `M=64` 3-bucket hybrid (`95` exp, `384` pairs) | `1.419 ms` (`199.2 GB/s`) | `0.921 ms` (`154.7 GB/s`) | `2.340 ms/L` (`93.6 ms` × 40L) | — |
| Cold prefill `M=2048` (`384 × 32`, lock-free gather) | `5.703 ms` (`200.3 GB/s`) | `4.588 + 0.718 ms` | `11.150 ms/L` (`154.1 GB/s`) | `1.88×` vs `20.94 ms` cuBLAS BF16 |
| Cold prefill `M=4096` (`384 × 64`, lock-free gather) | `7.503 ms` (`152.2 GB/s`) | `5.464 + 1.408 ms` | `14.664 ms/L` (`29.7 TFLOPS`) | `1.43×` vs `20.94 ms` cuBLAS BF16 |

- **Drafter and target LM heads (real `1214` weights):**
  - Rank-256 Int8 SVD drafter head (`DS41_DSPARK_SVD_HEAD=1`, off by default; `pack/build_svd_head.cu`, built in `802.3 ms`). For 64 artificial inputs, each a mix of two rows of the head with some noise, the top 512 of this head always had the best token (`64/64`) and `99.06%` of the best five. That does not hold for real text: of 4,890 drafts that the model accepted in recorded answers to 16 requests, only 30% were in the top 512 (calculated without quantization and before the Markov table; 88% are in the top 128 of the exact head). The draft model does not use this head by default. Its scan and rescore, without the step that picks the 512 tokens, took `0.063 ms` cold-L2 at `M=1` (`22.0×` vs `1.383 ms` BF16) and `0.083 ms` at `M=5` (`17.5×`). The full CUDA-graphed 3-layer DSpark (`block=5`) took `0.842 ms` with it instead of `2.202 ms` (`2.61×`).
  - Rank-256 SVD failed target-head certification (`75.3%` residual L2 norm, `18.8%` peaked / `0%` mixed certified) and was rejected for the target head.
- **Attention & pruning:** Split-K=8 shared-latent FP4-KV FlashDecoding (`M=6, 16H, D=512`, `attn_err = 3.17e-8`) reduced latency from `0.3489 ms` to `0.0522 ms/layer` (`6.68×`). Higham-certified CSA2 pruning (`N = 65,536`, Top-512) pruned `1,011 / 1,023` finalized sub-pages (`98.8%`) with `0/512` exact diffs (`0.0905 ms -> 0.0123 ms`, `7.36×`).
- **NVMe Engram & VMM loader:** `QD=12` `O_DIRECT` Engram reads (`12 × 16 KiB`) dropped from `3.408 ms` (`QD=1`) to `0.416 ms` (`8.19×`), leaving `0.011 ms` exposed stall behind `0.85 ms` DSpark. `PackVmmLoader` (`64 KiB O_DIRECT`) streamed `148.05 MB` at `2.15 GB/s` (`4.3×` over `mmap`), and real Layer-2 expert scales (`194,560` rows) compressed `6.48×` (`22.12 MB -> 3.42 MB`, `91.85%` 1-bit, `8.15%` 2-bit, `0.0005%` raw, `64/64` SHA-256 verified).

### Long-Context Decode Indexer Verification

For full scans with up to eight decode rows, `DS41_LONGCTX_SHARED_IDX=1` (default) shares packed pages across matching physical page IDs; setting it to `0` provides a single-query baseline.

`DS41_LONGCTX_CERT_PRUNE=1` (default `1`) seeds each row with 2,048 exact scores per rank and screens remaining full pages via their 256 scale bytes. Skipping the 4,096 value bytes requires a strict certificate for every row using that page; partial pages and nonpositive thresholds fall back to exact scoring with no extra per-page storage.

- `make -j8 test-host` exercises the packed host model and reports logical page traffic.
- `make test-longctx-gpu` on GB10 verifies graph replays against independent MXFP4 scores and a CPU sort across all four rank offsets, and separately times six-row replays of layer 20 at 16K and 64K keys. Pruning works on layers 2, 8 and 14 only, so these times do not show its gain.
- For end-to-end A/B comparisons, keep `DS41_BATCH_INVARIANT_EXACT=1`, prompts, output lengths, and sampling seeds fixed across ranks, and compare decode throughput separately from prefill alongside emitted tokens and speculative acceptance counts.

### 200G ConnectX-7 RoCE Direct-4 Microbenchmarks

Measured between two Sparks (`rocep1s0f0`, GID 3, MTU 1024, `tests/bench_rdma_direct4.cpp`, `RDMA_WRITE_WITH_IMM`, full-duplex, 500 iterations, single rail):

| TP4 AllReduce Payload | Latency / Hop | Unidirectional BW | × 80 Calls / Step (1-Rail) |
| :--- | ---: | ---: | ---: |
| `M=1` (`10 KiB`) | `6.83 µs` | `12.0 Gbps` | `0.55 ms/step` |
| `M=6` (`60 KiB`) | `11.17 µs` | `44.0 Gbps` | `0.89 ms/step` |
| `M=16` (`160 KiB`) | `18.25 µs` | `71.8 Gbps` | `1.46 ms/step` |
| `M=64` (`640 KiB`) | `55.62 µs` | `94.3 Gbps` | `4.45 ms/step` (~2.5 ms dual-rail) |

Single-buffer striping across both rails on a shared ConnectX-7 NIC added ~12 µs CQ/doorbell overhead (`67.65 µs` vs `55.62 µs` at `640 KiB`), so TP4 uses one rail per peer (peer-sharded across the two rails) rather than sub-splitting a single buffer.

### Offline Simulator Calibration (`±5%` Tolerance)

Run via `python3 -B -m sim.ds41sim calibrate` (12/12 pass):

| Anchor | Measured Reference | Predicted (`ds41-sim`) | Abs Error |
| :--- | ---: | ---: | ---: |
| `gpu_step_m1` | `18.65 ms` | `18.64 ms` | `0.03%` |
| `gpu_step_m6` | `32.85 ms` | `34.33 ms` | `4.50%` |
| `wide_step_m16` | `61.80 ms` | `60.85 ms` | `1.54%` |
| `wide_step_m32` | `98.30 ms` | `96.16 ms` | `2.18%` |
| `wide_step_m48` | `119.60 ms` | `118.81 ms` | `0.66%` |
| `wide_step_m64` | `139.10 ms` | `138.08 ms` | `0.73%` |
| `c1_chat_tps` | `79.50 tok/s` | `76.57 tok/s` | `3.69%` |
| `c1_code_tps` | `144.40 tok/s` | `138.53 tok/s` | `4.06%` |
| `c1_speedbench` | `99.20 tok/s` | `95.59 tok/s` | `3.64%` |
| `c8_distinct_tps` | `262.30 tok/s` | `267.04 tok/s` | `1.81%` |
| `c16_distinct_tps` | `318.00 tok/s` | `319.50 tok/s` | `0.47%` |
| `c16_copies_tps` | `351.60 tok/s` | `352.50 tok/s` | `0.25%` |

### Simulator Feature Kill-Gate Summary (`python3 -B -m sim.ds41sim study`)

| Feature | Verdict | Delta | Notes |
| :--- | :--- | ---: | :--- |
| `chained_dspark_skeleton_sam_superblock` | **KEEP** | `+34.75%` | Breaks `block=5` ceiling on 1214 code and parallel tools. Not confirmed on real answers, removed across all 1–4 Sparks |
| `certified_csa2_subpage_pruning_512k` | **KEEP** | `+16.57%` | Higham-certified `0/512` diffs at 512K context |
| `confidence_row_auction_c16` | **KEEP** | `+16.18%` | Fixed `B=64` budget across 16 streams |
| `interleaved_short_prefill_c16` | **KEEP** | `-79.90%` | C16 short-prompt p50 TTFT (`3092 -> 622 ms`) |
| `sam_prose_2nd_branch_zero_dspark_cost` | **KEEP** | `+4.58%` | Gated 1-token SAM fork at `0 ms` DSpark cost |
| `engram_draft_time_prefetch` | **KEEP** | `+3.35%` | Hides `1.25 ms` Layer-1 NVMe stall |
| `prefill_shared_replica_ram_vote` | **KEEP** | `23.37 GiB` free | Worst-rank floor `>= 8.0 GiB` |
| `spectree_2branch_prose_bidirectional` | **KILL** | `-5.00%` | Second bidirectional DSpark forward costs more than it gains |
| `z2b_mxfp8_dense_gb10_2200mhz` | **KILL** | `-1.64%` | Unpack penalty exceeds DRAM savings at 2200 MHz |
