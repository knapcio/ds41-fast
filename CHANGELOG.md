# Changelog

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
- **Layer-sliced prefill (`DS41_PREFILL_SLICE`, default `0`, experimental):** a long prefill can be suspended between encoder layers so that running streams keep producing tokens. Decode turns are scheduled from the tokens each stream has in reserve, and the server paces streaming responses while a long prompt waits. Not yet validated on four nodes. See [tuning.md](docs/tuning.md#layer-sliced-prefill-experimental-default-off).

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
- **Prefill & Decode `sm_121a` Optimizations (`P41`–`P44`):**
  - **P43A (`DS41_PP_W1W3_P43A=1`):** Wave-mixed 48-CTA W1W3 scheduling preserving `L2::cache_hint` and `tma_load_2d_hint` (`0-ULP` verified on GB10, `-0.49 to -0.53 ms/layer` across 4K/8K/16K).
  - **P43B (`DS41_PP_FUSE_P43B=1`):** Fused FFN RMSNorm + MXFP8 ActQuant inside the router SMEM stage (`0-ULP` verified on GB10, `-2.6 to -4.8 ms/40L` on TP4 16K).
  - **P43D (`DS41_C1_P43D=1`):** Batched `d=0/1` sibling + primary C1 Engram L1 prefetch inside queued `c1_pipe`.
  - **P42D / P42H (`DS41_CED_P42D_FUSE_SHARED=1`, `DS41_PP_M1_P24B=1`):** Direct-MR fused `shared_w2` + 3-CTA/SM Mode-1 P24B W2 + `st_f4_cg_pol(..., ef)` L2 streaming fix.
  - **P41I / P42B / P42G (`DS41_C1_ROUTING_TREE=1`, `DS41_C1_TREE_MAX_FORKS=4`, `DS41_DSPARK_INGRAPH_YCONT=1`):** Exact `TVD=0.0` routing-aware `F<=4` speculation tree with zero-DRAM-cost in-graph `bc=2` Y-continuation.
  - **P44 (`Pass 44A/B/C + LOO-A`):** Wired `DS41_MIN_FREE_MIB` directly into C++/CUDA KV pool sizing and startup agreement, enabled `T=0` greedy adaptive-K, promoted individually-verified leave-one-out winners (`DS41_C1_W1W3=1`, `DS41_C1_W2=1`, `DS41_ROUTER_SHARED_LDG256=1`, `DS41_PB_CERT_BV=0`, `DS41_B18_CUTOFF_C16=0.62`, auto L14 prefetch), and added `!kv_cap_prechecked_` graph safety guard + `SlotRollbackGuard`.
  - **Certified Long-Context Pruning (`DS41_LONGCTX_CERT_PRUNE=1`):** Exact L20 top-2048 indexer pruning (`speedbench longctx` **`16K = 99.0 tok/s`**, **`64K = 100.1 tok/s`**; Needle PASS at `118,752` and `459,951` tokens).
- **20M Lossless KV Pool & 64 Concurrent Users (`DS41_C64_K0_MIN_SLOTS=48`, `DS41_MIN_FREE_MIB=3072`):**
  - Scaled shared packed-FP4 KV pool to **`20,971,520` tokens (`20M`)** across **`64` slots** (`1,048,576` max context) with full `8 GiB/rank` Engram cache (`DS41_ENGRAM_SAFETY_FLOOR_MIB=4096`, `hard_clamped=0`), retaining `4.68–5.25 GiB` free RAM per node after peak `C64 + 256K + 457K` workloads.
  - Live rank-0 localhost results with profiling off:

    | Check | Result |
    | :--- | :--- |
    | Prefill 8K · 16K | 13,546.5 · 14,814.4&nbsp;tok/s |
    | Prefill 64K · 128K · 256K | 15,713.5 · 15,690.0 · 15,276.9&nbsp;tok/s |
    | Decode C1 | 88.6&nbsp;tok/s (10-run median 88.4&nbsp;tok/s, 126&nbsp;ms TTFT) |
    | Decode C16 | 344.2&nbsp;tok/s (286&nbsp;ms TTFT) |
    | Decode C32 | 386.2&nbsp;tok/s |
    | Decode C64 | 547.1&nbsp;tok/s (989&nbsp;ms TTFT) |
    | `speedbench` ALL | 92.0&nbsp;tok/s median, 91.4&nbsp;tok/s aggregate, 90.8&nbsp;tok/s non-buffered geomean |
    | `speedbench` by category | agentic&nbsp;113.5 · structured&nbsp;103.9 · code&nbsp;100.3 · longctx&nbsp;91.3 |
    | RealMark quick | 1,533.2 · 98.4% (Grade&nbsp;A), 3/3 in 47.8&nbsp;s, 0% thinking leak |
    | `qeval` | 71/75 (94.7%) |
    | `qualify` | 6/6 PASS: 8/8 and `solo==C8` determinism, 16/16 RDMA counters at `delta=0` |

- **Frontend, Tool Calling, Security & Release Hardening:**
  - Wired official `DeepSeek-V4.1-Flash-1214` DSML `"tools"` / `"tool_choice"` encoding (OpenAI & Anthropic APIs, verified 16/16 byte-exact against official `encoding/encoding.py`), `enable_thinking` / `thinking` overrides, Claude Code `/v1/messages?beta=true` query-string routing, randomized omitted seed (while preserving deterministic explicit `seed`), `reasoning_effort` standard values, Anthropic `thinking` round-trip, and `/v1/models` `max_model_len` (`51/51` Rust tests PASS, `9/9` launcher tests PASS).
  - Bound rank-0 TCP control listeners and per-rank RoCE handshake listeners strictly to configured local IPv4 addresses (loopback-only HTTP on `127.0.0.1:8199` with `Host` CSRF check and `Connection: close`).
  - Hardened Rust `ds41-serve`: non-streaming disconnect detection (`<=250 ms` slot cancel), configurable request/stream timeouts (`900s`/`1800s`), safe UTF-16 slicing, failed SSE error framing without `[DONE]`, `/health_generate` fault distinction, `developer` role mapping, `tool_choice: "none"` DSML preservation, `max_tokens` clamping.
  - Enforced exact `engram_hash_meta_1214.bin` preflight on all ranks, aligned launcher watchdog floor (`DS41_MIN_FREE_MIB=3072`) with 3-sample hysteresis + log rotation + `DS41_EXTRA_ARGS` reject list, strict unknown-dtype rejection in `pack_model_1214.py`, and added the community [Switchless 4-Spark Ring Porting Guide](docs/switchless-ring.md).

<details>
<summary><strong>Development history: v0.1.0 to v0.5.0</strong></summary>

## v0.5.0 — 2026-12-14

### Attention, MoE and Engram I/O kernels, golden teacher and release audit

Standalone kernel benchmarks cited in this and earlier entries are archived and no longer in the tree.

- **`CQSP-64 v2` Register-Score 64-Head FP4-KV Attention:**
  - Eliminates `k_half` split & `smSc` barriers with 8-warp `K_TILE=32` register-resident scores, deferred `row_l` reduction, exact FP16 `HMUL2` FP4×FP8_E4M3 dequant, and L2-pinned KV pool (`0 B` spills): **`0.907 ms/L` (`M=2K`, `47.3 TF`)**, **`1.673 ms/L` (`M=4K`, `51.3 TF`)**, **`3.205 ms/L` (`M=8K`, `53.6 TF`)**, and **`6.269 ms/L` (`M=16K`, `54.8 TFLOPS`, `1.92×` vs v0.4 `28.6 TF` with `8.3×` tighter FP64 parity `max_err = 1.214e-4`)**.
- **Official `1214` Exact `Expert.forward` (`rw * a` BEFORE `BF16 → e4m3 → W2`) & `M=16K` MoE Prefill (`src/cpu_ref_layer.cpp`):**
  - Verified live on GB10 (including the `0x3EA0` vs `0x3E9A` rounding counterexample) with `0 / 327,680` exact BF16 bit diffs: Cold-L2 `M=64` **`1.939 ms/L` (`77.5 ms` × 40L, `251.3 GB/s` W2)**, `M=4096` **`11.728 ms/L` (`37.1 TF`)**, `M=8192` **`19.074 ms/L` (`45.6 TF`, `10,737 tok/s` MoE)**, `M=16384` **`42.521 ms/L` (`40.9 TF`)**.
- **C1 Per-Layer Fused Non-MoE Megakernel & L20 Token-Peek Rank-64 Pruner (`kernels/ds41_c1_megakernel.cu`, `include/ds41_l20_pruner.hpp`, `tests/test_l20_pruner_host.cpp`):**
  - Fuses `mHC + RMSNorm + Top-6 Router + CSR Pack + ActQuant` (`0` bit diffs across 8/8 configs): 40-layer `M=1` **`10.67 → 1.219 ms` (`8.75×`)**, `M=6` **`14.87 → 1.747 ms` Eager (`8.51×`) / `24.53 → 2.744 ms` Graph (`8.94×`)**.
  - `L20TokenPeekProbe`: `655 KB`, `29.5 µs/draft` on Grace ARM64, exhaustive 64-seq TVD = **`3.178e-16`**, `0/2000` Philox diffs.
- **Out-of-Core 40-Layer Real `1214` Golden Teacher & Empirical `U(M)` Profiler (`tools/golden_teacher_1214.py`, `tools/README.md`):**
  - Verified live on real 40-layer `DeepSeek-V4.1-Flash-1214` weights (`'The capital of France is' → ' Paris' (0.7424)`, `'def fibonacci...' → ' n' (0.9870)`): measured `U_contig(6/64) = 21.40 / 89.64`, shared-KV sibling tree `U_sib(8) = 16.19` (`3.526/6` = `58.8%` overlap, `1.46` marginal experts/leaf), and mixed 4-domain `U_mix(64) = 139.69`.
- **Content-Addressed KV Database, Shared-Load FlashMLA & Tool-Window Shadow Re-Render (`include/ds41_kv_database.hpp`, `tests/test_kv_database_host.cpp`):**
  - `890 B/tok/rank` (`27.7M` tokens in 23 GiB RAM), `8.0×` shared prefix KV read savings across 8 parallel 64K forks, instant-cancel Shadow Re-Render (`208/208` checks PASS under ASan/UBSan & GCC 13 `-DNDEBUG`).
- **Live Dual-Rail 200G RoCE Verification on CRS812 (`src/rdma_direct4.cpp`, two nodes):**
  - **`6.81 µs`** (`10 KiB` 1-rail), **`7.22 µs`** (`16 KiB` 1-rail), **`9.69 µs`** (`60 KiB` 2-rail), **`53.46 µs`** (`1 MiB` 2-rail = **`156.93 Gb/s` uni / `313.85 Gb/s` bidir**), exact `0-ULP` BF16 AllReduce (`1.0 + 2.0 = 3.0 / 0x4040`), plus `scripts/cluster_4x_start.sh` `DS41_TOKENIZER` 4-rank SHA-256 preflight & `front/src/main.rs` `--allow-scaffold` live guard (`13/13` `.cu` 0-warn, `9/9` host C++ suites, `13/13` Rust tests `-D warnings`).
- **Zero-Dependency Raw Linux `io_uring READ_FIXED` + `bg-APST=7 ms` Keepalive (`include/ds41_engram_uring.hpp`, `tests/bench_engram_uring_apst.cpp`):**
  - Raw `<linux/io_uring.h>` syscalls (zero `liburing-dev`) with 64 KiB-aligned `IORING_REGISTER_BUFFERS`, `128 KiB` MDTS auto-splitting, ARM64 acquire/release + `dmb osh` DMA fence, per-ID CQE tracking with fail-closed `ring_poisoned_` (P0-09), Cortex-X925 `SCHED_FIFO` pinning, and dedicated `lifecycle_mu_` RAII `EngramApstKeepalive` (P0-10).
  - **Live GB10 receipts on REAL 94.56 GiB `1214` Engram shard (`model-00047-of-00048.safetensors`):**
    - `C16 QD=48 × 16 KiB`: `pread` `28.80 ms` → `io_uring READ_FIXED` **`0.432 ms` (`66.66×` faster, bit-exact)**.
    - Controlled idle-gap APST cliff (`25 ms` / `120 ms` idle): `1.240 → 0.744 ms` (`1.67×`, p95 `2.26×`) and **`10.319 → 0.601 ms` (`17.18×` — saves `9.72 ms/step` at C16)**.
- **2-Tier 448 MiB Deterministic Engram Hot-RAM & Previous-Turn Replay Cache (`include/ds41_engram_hot_cache.hpp`, `tests/test_engram_hot_cache.cpp`):**
  - Exact 1214 `264 B` row / `15 rows/4 KiB` zero-straddle packing, immutable Tier-1 Zipf table (`<= 256 MiB`) + position-independent Tier-2 LRU replay cache (`<= 192 MiB`), 64-bit `(CRC32|FNV-1a)` integrity tag with 1-bit corruption auto-heal: **`99.08%` Turn-2 RAM hit rate (`99.9919%` on shifted post-edit suffixes)** on 50K-token 20-line agentic edits and **`89.44%`** Zipf C16 hit rate (`0-ULP` byte-identical).
- **`19.61 MB` L2-Resident Causal Residual EAGLE-3 Training Suite + Engram L15 Tap (archived):**
  - Complete PyTorch 5-phase recurrent rollout (`K=1→4→8→failure→MXFP4 QAT`) + `Philox4x32` Gumbel-Max winner loss + DSpark Residual Cascade + 22 KB per-session Rank-8 LoRA + **Engram L15 Tap** (`+174,082 B` → **`19,608,578 B < 20 MB < 24 MB` L2**) + `.ds41_eagle3` exporter.
  - Live smoke-tested on a GB10 GPU (`nvcr.io/nvidia/pytorch:26.07-py3`): **`6.34 s`**, `loss 6.79 → 3.90`, `SQNR = 18.87 dB`, `Philox4x32` GPU vs CPU `0.000e+00`, 18/18 SHA-256 checksums verified.
- **Zero-Training Speculation Trio & CAST/Censoring (`include/ds41_spec_oracle.hpp`, `include/ds41_spec.hpp`):**
  - Added `CounterfactualAcceptanceOracle` (`992 B`, **`1.86 µs/depth`** on live GB10 Grace ARM64), `post_gumbel_margin_confidence` (`Δ_g`), 256-bit `SrpFuzzyCopyIndex` (`2 MiB` for 64K `h_39` vectors), `ced_forced_token_half_depth_eligible`, `CensoredAcceptanceTracker` (fixes C8–C32 shallow-`k` starvation), `CastTreeBuilder`, `CleanPrefixPass2Controller`, 256-row `RouterBranchDiscontinuer` (`12 KiB` mask), and full `NaN`-safe `safe_clamp01` guards (P1-03..P1-07).
- **Canonical 11-Bucket CUDA Graphs, Row-Sharded Embed, Opt-In Weightless GLP, Double-Buffered Direct-to-Wire RoCE & 4-Spark Ops:**
  - `src/ds41_engine.cu`, `kernels/ds41_layer_full.cu`, `kernels/ds41_mxfp4_blackwell_mma.cu`, `kernels/ds41_glp.cu`: 11 canonical graph buckets `{1..64}`, device `d_active_m` skipping padded rows in CSR/MoE (P1-08), canonical FP32 `pair_out_f32` gather eliminating extra BF16 rounding (P0-08), RAII `GpuWorkspace` (P1-09), buffered `health_generate` with real `timeout_ms` & 0 lost tokens (P0-06), warp-safe opt-in `ds41_glp.cu` (P1-10, `12/12` `.cu` modules 0 warnings).
  - `include/ds41_sharded_embed.hpp`: TP4 row-sharded `embed.weight` (`+0.993 GiB/rank` freed) with self-view/overlap/overflow guards (P0-14).
  - `src/pack_vmm_loader.cpp`: division-based extent validation, rank/world check, and inline FIPS 180-4 SHA-256 verification before atomic commit (P0-12).
  - `include/ds41_rdma.hpp`, `src/rdma_direct4.cpp`: double-buffered receive slots (`slot = seq & 1`), `imm_data`/length validation, fail-closed `poisoned_` (P0-11), `16 KiB` single-rail threshold, and zero-copy Direct-to-Wire MR accessors.
  - `front/src/{main.rs,ffi.rs}`, `include/ds41_startup_agree.hpp`, `scripts/cluster_4x_{start,stop}.sh`: full cluster CLI flags + `--worker` mode (P0-02), RFC 8259 multi-message JSON + real `tokenizer.json` decode (P0-04), non-truncating prefill/decode step loop with cancel+drain & HTTP 500 error propagation (P0-05), 64-byte fail-closed `StartupAgreement`, and strict 4-rank liveness check in cluster scripts (P1-11).
  - Unconditional `REQ_CHECK` (safe under `-DNDEBUG`) across all test suites + 64-head × 2-query (`0 / 65,536` bit diffs) verification in the CQSP-64 attention benchmark (P0-13, P1-12).

## v0.4.0 — 2026-12-14

### `CQSP-64` Swizzled `ldmatrix` Attention, Exact `1214` `model.py`/`kernel.py` Parity & Full P0/P1 Hardening
- **Complete-Query Sequence-Parallel 64-Head FP4-KV Attention (`CQSP-64`):**
  - 1 CTA (512 threads = 16 warps) owns 1 query × ALL 64 heads, dequantizing each 288B FP4-KV tile (`16 × 512`) ONCE via vectorized `uint4` 128B XOR-swizzled stores + register-prefetched KV pipelining + zero-bank-conflict hardware `ldmatrix.x4` (`QK^T`) & `ldmatrix.x4.trans` (`P@V`) directly into `mma.m16n8k16.row.col.f32.bf16` Tensor Cores.
  - **Live GB10 receipts (`0 / 8,192` exact FP32 bit diffs vs TP4-16, `4.98e-4` vs FP64 CPU ref):**
    - `M=2048`: **`1.670 ms/L` (`25.7 TF`)** — `1.85×` vs swizzled TP4-16 (`3.10×` vs original TP4-16) → **`33.4 ms` × 20L**.
    - `M=4096`: **`3.188 ms/L` (`26.9 TF`)** — `1.91×` vs swizzled TP4-16 (`3.22×` vs original) → **`63.8 ms` × 20L**.
    - `M=8192`: **`6.109 ms/L` (`28.1 TF`)** — `2.01×` vs swizzled TP4-16.
    - `M=16384`: **`12.023 ms/L` (`28.6 TF`)** — **`2.06×`** vs swizzled TP4-16 (**`3.38×`** vs original `40.63 ms`, saving **`572 ms` × 20L** and removing all 20 Attention RoCE collectives).
- **Exact Official `DeepSeek-V4.1-Flash-1214` `inference/model.py` & `inference/kernel.py` Parity (`tests/test_real_1214_golden_layer.cu`):**
  - Audited official downloaded `1214` `inference/{model.py,kernel.py}` directly on GB10 and aligned all GPU + CPU operators:
    - **Sinkhorn-20 (`kernels/ds41_mhc_norm.cu`, `src/cpu_ref_layer.cpp`):** Exact match to `kernel.py:436-459` (row-wise FP32 `softmax(-1) + eps`, col-norm, then `19×` row+col norm) — live GPU vs CPU `max_err = 5.96e-08`.
    - **mHC Post-Residual (`kernels/ds41_layer_full.cu`):** Fixed orientation to official `model.py:967` (`comb[i*4 + r]`, P1-04) — live GPU vs CPU `max_err = 4.47e-08`.
    - **Compressed KV Format (`kernels/ds41_layer_full.cu`, `tests/test_full_layer_1214.cu`):** Fixed compressed KV scale layout to official `model.py:760` (`16`-element groups, `32 × FP8 E4M3` scales = `288 B`, P0-08) + `kv_id < 0` bounds masking (`0.0512 ms/L` = `2.05 ms` × 40L).
  - **Live Real-Checkpoint Golden Parity on GB10 (`model-00002`, `model-00005`, `model-00043`):**
    - Real `embed.weight` → Real `layers.2.ffn_norm.weight` RMSNorm: `max_err = 5.96e-08`.
    - Real `layers.2.ffn.gate` Top-6 Canonical Router + Zero-Host-Bubble Device CSR Packer: **`0/48` ID diffs, `rw_err = 0.00e+00`**.
    - Real `norm.weight` → Real `head.weight` Per-Row INT8 Certified Target LM Head: **`0/8` diffs @ `T=0` AND `0/8` diffs @ `T=1.0` Philox4x32 Gumbel-Max (`99.9351%` pruned)**.
- **Production Engine & Frontend Hardening (`src/ds41_engine.cu`, `kernels/ds41_layer_full.cu`, `src/pack_vmm_loader.cpp`, `front/src/{main.rs,ffi.rs}`):**
  - **Eliminated hardcoded bringup routing & `atomicAdd` replay non-determinism (P0-02):** Added `ds41_device_pack_routed_pairs_kernel` feeding lock-free `ds41_moe_blackwell_w2_smem_resident_kernel<1,8,true>` + canonical `ds41_moe_lockfree_gather_reduce_kernel` inside segmented CUDA Graphs (up to `M=64`).
  - **Fail-closed `pack_path` loading (P0-01) & atomic bounds-validated `PackVmmLoader` (P1-11):** Rejects invalid/missing packs with `DS41_ERR_INVALID_ARG`, checks `fstat`, table extent, per-tensor bounds, and duplicate names before committing state.
  - **HTTP/1.1 Content-Length framing & FFI hygiene (P1-10/P1-12/P2):** Replaced 8 KiB single-read buffer in `front/src/main.rs` with full `Content-Length`-framed reader (up to 32 MiB), added `created` unix timestamp to OpenAI responses, and added RAII `dlclose` guard in `front/src/ffi.rs`.

## v0.3.0 — 2026-12-14

### Blackwell `sm_121a` kernel optimizations and release audit
- **Warp-Native `N8K32` Fused MoE + L2-Pinned Canonical `0-ULP` `W2+Gather`:**
  - Offline `N8K32` warp-native layout kills `288 B` `W2` cache-line misalignment and runtime warp shuffles; zero-extra-smem unioned `smA`/`smAct` + 16-byte XOR swizzle eliminates 8-way shared-memory bank conflicts; `BF16(rw * d)` before cast guarantees **`0 / 327,680` exact BF16 bit diffs even with unequal router weights**.
  - Live GB10 receipts: Cold-L2 `M=64` (95 exp) **`2.099 ms/L` (`83.9 ms` × 40L, `W2 = 215.6 GB/s`)**, Prefill `M=2048` **`8.852 ms/L` (`2.37×` vs `20.94 ms` cuBLAS BF16)**, Prefill `M=4096` **`11.159 ms/L` (`39.0 TF`)**.
- **Weight-As-A Hardware Check:** Verified Blackwell `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0` (Weight-As-A `m16` interleaving `W1`/`W3` for zero-smem in-register `SwiGLU`, `n8` activation half-padding): **`max_rel = 1.62e-7` (`0 ULP` hardware pass)**, **`1.407 ms`** (`M=64`) and **`6.673 ms`** (`M=4096`).
- **Native `sm_121a` `MXFP8 × MXFP8` Dense Prefill GEMMs (`kernels/ds41_dense_mxfp8_mma.cu`):** **`104.6 TFLOPS`** (`0/4096` exact bit diffs vs official `1214` `fp8_gemm`), all 5 dense GEMMs = **`1.657 ms/L` @ `M=2048` (`1.86×` vs cuBLAS BF16)** and **`3.182 ms/L` @ `M=4096`**; added `"memory"` clobbers to `cp.async` PTX.
- **Per-Row `INT8`-Coarse Certified Target LM Head for `T=0` & `T=1.0` Philox4x32 Gumbel-Max (`kernels/ds41_cert_int8_lmhead.cu`):**
  - Hardened with P0/P1 fixes: shared canonical `dev_canonical_bf16_dot_row()` reduction tree (P0-04), FP64 norm/residual accumulation + outward rounding (P0-05), exact `-INFINITY` ordered sentinel (P1-01), and exact symmetric `||x - x_bf16||_2 * ||W_v||_2` multi-row Cauchy-Schwarz enclosure.
  - Live GB10 on REAL `DeepSeek-V4.1-Flash-1214` `head.weight` (`model-00043-of-00048.safetensors`, `[32320, 5120]` BF16, `0.962%` residual): **`0/64` diffs**, **`99.997%` pruned (median=1, p95=1, max=1)**, **`0.790 ms`** (`2.08×`) at BOTH `T=0` and `T=1.0`, plus **`1.116 ms`** for ALL 6 C1-Verify tokens simultaneously @ `T=1.0` (`0/6` diffs) via zero-error `int8→bf16` `m16n8k16` Tensor Cores.
- **Tensor-Core Shared-Latent L2-Pinned FlashMLA:** Uses `1214` `kv_source=[2,8,14,20]` L2-pinned compaction + `m16n8k16` MQA-16 Tensor Cores (with `SPLIT_K` divisibility `static_assert` fix): **`0.0247 ms/L` (`0.99 ms` × 40L)** C1 `M=1`, **`0.0390 ms/L` (`1.56 ms` × 40L)** C1 Verify `M=6`, **`0.0900 ms/L` (`3.60 ms` × 40L)** C16 `M=16`, **`0.1948 ms/L` (`7.79 ms` × 40L)** C16 Verify `M=64` 2-TOK-FUSED (**`-17.79 ms/step`** vs scattered).
- **L2-Resident `19.80 MB` 1-Layer Dense Causal EAGLE-3 Drafter:** Vectorized `__hfma2` + `__dp4a` inside ONE CUDA Graph: Cold-L2 Step 1 = `0.1532 ms`, L2-Hot Steps 2..6 = **`0.0549 ms/step` (`2.79×`)**, FULL 6-step rollout = **`0.3461 ms`** (`2.43×` faster than `0.842 ms` 3L DSpark).
- **Live Dual-Rail 200G RoCE Sequence-Parallel `BF16 RS + x_fp8 AG` (`src/rdma_direct4.cpp`, `tests/bench_roce_sp_rs_fp8ag.cpp`):** Fixed CQ early-completion race (`done_s`/`done_r` counters) + bounds/timeout guards (P0-09/P1-08/P1-09); live two-node **`177.3 Gbps`** sustained full-duplex: **`1.98×` @ `M=64` (`-3.66 ms/step`)**, **`2.64×` @ `M=2048/4096` (`-141 to -282 ms` / 80 ARs)**.
- **Zero-Training Speculation & Concurrency Hardening (`include/ds41_spec.hpp`, `include/ds41_kv_state.hpp`, `include/ds41_config.h`, `front/src/main.rs`, `src/ds41_engine.cu`, `pack/pack_model_1214.py`):**
  - Added `MarkovConditionalTreeForker`, `OnlineSessionNgramBias`, `BytePricedRowMarket` (C1 + Global C16), `RouterBranchDiscontinuer` (768 B in-flight 0-ULP branch pruner), and 256-row multi-occurrence `CopyPredictionDrafter` (`8→32→64→128→192→256`).
  - Applied P0/P1 audit fixes: synchronized multi-request token dispatcher + full Anthropic SSE lifecycle + exact Content-Length in `front/src/main.rs` (P0-03/P1-12), CSA2 subnormal underflow bound (P0-06), `ds41::kRmsNormEps` (`1e-20`) & metrics mutex in `src/ds41_engine.cu` (P0-07/P1-16), cross-request `state_uid_` guard in `CedKvStateMachine` (P1-15), `pack_model_1214.py` rank/length validation (P1-14), official 1214 Engram vocab/table constants in `ds41_config.h`, and `11/11` `sm_121a` `.cu` modules in `Makefile cuda-check`.

## v0.2.1 — 2026-12-14

### FP8-Coarse Certified Target LM Head, Gumbel-Max Coupled Drafting & Claude Code Native Serving
- **FP8-Coarse Certified Target LM Head (`kernels/ds41_cert_lmhead.cu`):** Verified live on GB10 using real `1214` `[32320, 5120]` BF16 (`2.85%` row residual vs `75.3%` SVD): **`0/64` mismatches (`0 ULP`)**, **`99.997%` pruned** (median `1`, max `3` survivors), Cold-L2 **`1.6189 → 0.8022 ms` (`2.02×`, `-0.817 ms/step`)**.
- **Gumbel-Max Coupled Drafting + 15-Scalar Confidence MLP + 64-Row Copy/Prediction Drafts (`include/ds41_sampler.hpp`, `include/ds41_spec.hpp`):** Shared `Philox4x32` Gumbel noise (`gcouple=0.8`) for exact-distribution `T>0` drafting, deterministic `15→64→5` confidence MLP gate + dynamic `5→7` draft widening, and 64-row exact copy/prediction drafter (`8→32→64` with exponential backoff).
- **Anthropic Messages API & Claude Code Prefix-Cache Protection (`front/src/main.rs`):** Added `POST /v1/messages` (JSON + SSE) and `POST /v1/messages/count_tokens`, automatic `x-anthropic-billing-header` stripping, canonical `tool_use_id` argument cache (`16,384` entries), and OpenAI `prediction` parsing.
- **Official `1214` Numerics & GB10 Unified-Memory Hygiene:** Added `amax >= 1e-4` clamp in `ds41_act_quant_mxfp8_kernel` and `posix_fadvise(POSIX_FADV_DONTNEED)` in `src/pack_vmm_loader.cpp` so OS page cache never steals GB10's KV pool.
- Updated `CREDITS.md` with upstream attribution and upgraded `ds41-sim` (`C1 Prose = 106.5 tok/s` live-grounded).

## v0.2.0 — 2026-12-14

### Native Blackwell `sm_121a` MXFP8×MXFP4 Tensor Cores, Full-Layer Kernels & Hardware Physics Gates
- **Official `1214` Reference Audit:** Inspected real `DeepSeek-V4.1-Flash-1214` `config.json` & `inference/model.py` on GB10, confirming `1214` natively uses dynamic block-32 `UE8M0` `e4m3` activations × `e2m1` expert weights (`act_quant(32,ue8m0) + fp4_gemm`) and includes a built-in trained `DSparkConfidenceHead` + rank-256 `DSparkMarkovHead`.
- **Native `sm_121a` Block-Scaled `MXFP8 × MXFP4` Grouped MoE (`kernels/ds41_mxfp4_blackwell_mma.cu`):** Exploits Blackwell's `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0` (verified `0 ULP` / `rel_err = 2.18e-7` vs `1214` CPU ref), coalesced `uint4` + `L2::evict_first` streaming loads, `smA`-resident multi-N grouped `W2`, and lock-free BF16 gather-reduce:
  - Live GB10 `M=2048` (`384×32`) FULL 1-layer MoE (`W1+W3+SwiGLU+W2+Gather`): **`11.150 ms/L`** (`W1+W3 = 5.703 ms` @ `200.3 GB/s`, **`1.88×`** faster than `20.94 ms` cuBLAS BF16).
  - Live GB10 `M=4096` (`384×64`) FULL 1-layer MoE: **`14.664 ms/L` (`29.7 TFLOPS`)**.
  - Live Cold-L2 3-Bucket Blackwell Hybrid Wide `M=64` REAL Full MoE (`95` exp, `W1+W3 + REAL Grouped W2`, ZERO `1.5×` estimates): **`2.340 ms/L` (`93.6 ms` × 40L)**.
- **Round-2 GB10 Physics Gates:**
  - Gate 1 (True Peak TFLOPS): **`107.06 TFLOPS`** BF16→FP32, **`214.00 TFLOPS`** MXFP8×MXFP4 (`856 TF ×4`), **`213.68 TFLOPS`** MXFP8×MXFP8.
  - Gate 2 (`cudaHostRegister` L2 Gate): `cudaMalloc` L2-hot = `1,524.4 GB/s` vs `cudaHostRegister` = `438.6 GB/s` (`3.5×` penalty → weights/KV strictly `cudaMalloc`).
  - Gate 3 (`L2::evict_first` + `L2::evict_last`): **`2.93×`** faster re-read of `12.8 MB` kept Shared Expert + Router Gate after `64 MB` MoE stream (`330.5 → 969.5 GB/s`).
  - Gate 4 (Segmented CUDA Graphs): 80-segment graph replay verified; wired directly into `src/ds41_engine.cu` (`libds41_fast.so`, 8/8 `.cu` modules compile with 0 warnings, live `dlopen` PASS).
- **Full-Layer Kernels (`kernels/ds41_layer_full.cu`, `tests/test_full_layer_1214.cu`):** Verified real `1214` Layer-2 Shared Expert FP8 (`0.0314 ms`, `282.0 GB/s`, `rel=4.07e-7`), Split-K=8 Shared-Latent FP4-KV FlashDecoding (`0.3489 → 0.0522 ms`, **`6.68×`** faster, `attn_err=3.17e-8`), mHC pre/post mix, RoPE, and zero-host-bubble device bucket partitioner.
- **CUDA-Graphed 3L DSpark+SVD:** Cold-L2 3L DSpark (`block=5`) drops **`2.202 → 0.842 ms` (`2.61×`, saves `1.360 ms/step`)**.
- **Live NVMe Engram `QD=12` Prefetch (`tests/bench_engram_nvme.cpp`):** `12 × 16 KiB O_DIRECT` random reads drop `3.408 → 0.416 ms` (`8.19×`); overlapped behind `0.85 ms` DSpark leaves **`0.011 ms`** exposed stall (`99.7%` hidden).
- **Full 40-Layer TP4 Packer (`pack/pack_model_1214.py`):** Dynamic `weight_map`, co-sharded ViT auto-detection, exact 4-tensor `203 GB` `.engram.embed.` exclusion, `--dry-run` verified on real 96,085-tensor `1214` index.
- **Rejected experiment:** Tested R5c Higham-Certified Target LM Head Argmax on real `1214` `embed.weight` (`18.8%` cert pass rate at Rank-256, so it was dropped).
- **Live-Hardware-Grounded Simulator (`sim/ds41sim/`):** Added de-duplicated `LiveGB10Receipts` projections while keeping all 12 calibration points within `±5%`.

## v0.1.0 — 2026-12-14

### Live Blackwell GB10 & 200G RoCE (two nodes, `sm_121a`) Bringup
- Compiled all five production CUDA `sm_121a` kernel modules (`ds41_mxfp4_moe.cu`, `ds41_mhc_norm.cu`, `ds41_comm_direct4.cu`, `ds41_drafter_svd_head.cu`, `ds41_csa2_attn.cu`) cleanly on CUDA `13.0.88`.
- **C1 MXFP4 MoE:** Upgraded `ds41_mxfp4_moe.cu` to CUDA 13 native `<cuda_fp4.h>` + coalesced `uint4`/`float4` (`0 B` spills, 52 regs): **`240.2 GB/s`** sustained effective DRAM BW with hybrid 1b/2b UE8M0 scales (**`+8.20%`** vs raw at exact **`0 ULP`**).
- **Wide `M=64` Hybrid MoE:** Added `ds41_moe_cold_m1_smem_h_kernel` (`236.1 GB/s`) + software-pipelined `ds41_moe_tc_fused_w1w3_swiglu_kernel` (`180.8 GB/s`) → **`1.984 ms/layer`** (`79.4 ms` × 40L, `213.6 GB/s` eff BW, passing the `≤ 2.0 ms/L` gate).
- **Real `1214` Rank-256 Int8 SVD Drafter LM Head:** Built `pack/build_svd_head.cu` (cuBLAS + cuSOLVER, `802.3 ms` build time on real `1214` `[129280, 5120]` BF16) → **`100.00%` (64/64) Top-1 argmax**, **`99.06%` Top-5 recall@512**, and **`0.063 ms` cold-L2** (`22.0×`, saves `1.320 ms/step`) at `M=1` / **`0.083 ms`** (`17.5×`) at `M=5`.
- **L2 Bubble-Prefetch & Higham CSA2 GPU Pruning:** Verified **`5.82×`** L2 bubble-prefetch (`1,375 GB/s` across `133 µs` bubble) and **`7.36×`** Higham-certified CSA2 GPU pruning (`0/512` exact diffs at 65K ctx, `98.8%` sub-pages pruned).
- **Live 200G ConnectX-7 RoCE Direct-4 (two nodes):** Verified `libibverbs` `RDMA_WRITE_WITH_IMM` over `rocep1s0f0` GID 3: `6.83 µs` (`M=1`), `11.17 µs` (`M=6`, `0.89 ms/step`), `18.25 µs` (`M=16`), `55.62 µs` (`M=64`).
- **Real `1214` Layer-2 GPU vs CPU Verification:** Added `ds41_moe_down_mxfp4_0ulp_kernel` and `ds41_dense_fp8.cu` (32×32 FP8 E4M3 + BF16 RMSNorm + BF16 router); verified full Layer-2 routed MoE directly on real `model-00005-of-00048.safetensors` (`norm_err=0`, `rw_err=0`, `rel_err=3.79e-7`, `0.1168 ms` / `4.67 ms × 40L`).
- **Production `libds41_fast.so` & `O_DIRECT` VMM Loader:** Built `src/ds41_engine.cu` + `src/pack_vmm_loader.cpp` (`2.15 GB/s` `O_DIRECT` streaming on real `1214` shard `01`) and verified live GB10 `dlopen` execution (`test_so_gpu_e2e`).
- **Real `1214` BPE Tokenizer (`front/src/tokenizer1214.rs`):** Zero-dependency byte-level BPE + `tokenizer.json` loader enforcing `special_spans` anti-injection boundaries (7/7 `cargo test` PASS, zero warnings).
- **Real `1214` Shard `01` & `05` Packer Verification:** Packed and C++ SHA-256 verified real `1214` shards including `194,560` Layer-2 expert scale rows (`22.12 MB → 3.42 MB` = `15.44%`, `6.48×` smaller) and 8 co-sharded `vision.blocks.*` tensors.
- Upgraded standalone Rust `ds41-serve` to full OpenAI `POST /v1/chat/completions` (JSON + SSE streaming) with end-to-end tests.

### Architecture, Core Runtime, Simulator & Frontend
- Implemented `ds41-sim` calibrated within `0.03%–4.50%` across 12 measured reference points (`±5%` gate) with explicit feature kill criteria.
- Added empirical Shannon entropy audit of real `DeepSeek-V4.1-Flash-1214` weights (`MXFP4 = 97.4%`, `UE8M0 = 100.00% span ≤ 3`, `FP8 = 81.0%`, `BF16 = 67.0%`) and a 7-item lossless roadmap (historical design notes).
- Implemented C++17 core modules: FP64 `Philox4x32` sampler, KV 2:1 pending-carry state machine with `lineage_gen_id`, O(1) Grace-CPU Skeleton SAM + prose 2nd-branch fork, Higham-certified CSA2 pruner, Dinkelbach Adaptive-K controller, Target-Logit Recycler, Strictly-Causal CED Layer-20 pruner, and `0 ULP` CPU reference layer.
- Implemented `1214` co-sharded ViT `64 KiB O_DIRECT` packer (`pack/ds41_pack.py`) + C++ SHA-256 verifier.
- Implemented standalone Rust `ds41-serve` frontend with `1214` anti-injection `special_spans`, 8 grounding tokens, multi-turn `role: "tool"` merging, and exact streaming/full-parity parallel DSML parser.
- Incorporated full architecture and code review fixes.

</details>
