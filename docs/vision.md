# Native Vision

`ds41-fast` includes native image input for DeepSeek-V4.1-Flash-1214. It runs the model's own 32-layer BF16 ViT and 3×3 aligner in CUDA, with learned span delimiters, MoE `bias_vl` routing and Engram image-boundary masking.

**Upgrading from v0.6.0 or later needs no repacking.** Existing `rank0.ds41`..`rank3.ds41` packs already contain every tensor Vision needs.

Since **v0.10.1**, Vision is **on by default** (zero-copy weights, `211.3 MiB` workspace, `0-ULP` match on text-only requests). One and two Sparks load the encoder and its workspace only when an image arrives. To run text-only (on three and four Sparks this also frees the workspace), pass `--no-vision` (or set `DS41_VISION=0` in `cluster.conf`):

- `0 B` extra VRAM and `0` extra kernels when disabled
- `libcublas` is never loaded when disabled (it loads through `dlopen` only when vision is enabled)
- Image requests get HTTP `400` before base64 decoding when disabled

## Live 4-Spark Verification

| Check | Result |
| :--- | :--- |
| Extra weight RAM (266 tensors, zero-copy) | **0.00&nbsp;MiB** |
| Encoder workspace, reserved at startup | **211.30&nbsp;MiB** |
| Free RAM per node with Vision on | **5.27–6.37&nbsp;GiB** |
| OpenAI PNG, OCR and shapes | **PASS** |
| Anthropic JPEG | **PASS** in 0.74&nbsp;s |
| 9.5K-token context with a late PNG | **PASS** in 2.03&nbsp;s |
| Text-only requests with `--vision` on | **0-ULP** match vs stock |
| ConnectX-7 `packet_seq_err` | **16/16** counters at `delta=0` |

## Enable or Disable Vision

Vision is enabled by default in both `scripts/cluster_start.sh` and `ds41-serve`. Passing `--vision` remains accepted for backwards compatibility.

To disable Vision for text-only serving, pass `--no-vision` (or set `DS41_VISION=0` in `cluster.conf`):

```bash
scripts/cluster_start.sh --config cluster.conf --no-vision
```

If you run `ds41-serve` directly, pass `--no-vision` on **all four ranks** to disable it (or omit it to keep Vision on):

```bash
ds41-serve --lib libds41_fast.so --rank 0 --world-size 4 --pack rank0.ds41 --tokenizer tokenizer.json --no-vision ...
```

When Vision is enabled, at startup:

- **Rank 0** binds the 266 BF16 vision tensors (`vision.*`, `aligner.*`, `image_start/newline/end`) directly from the loaded `rank0.ds41`. It reserves the encoder workspace before the Engram cache is sized.
- **All ranks** check that `layers.*.ffn.gate.bias_vl` is present on all 40 layers and agree on `(vision_enabled, has_bias_vl)`. Any mismatch stops the launch.

### External vision pack

You only need this if your pack had its vision tensors stripped. Rank 0 can load them from a separate file:

```bash
scripts/cluster_start.sh --config cluster.conf --vision-pack ~/models/ds41-pack-tp4/vision_1214.ds41
```

- `--vision-pack` requires Vision to be enabled and conflicts with `--no-vision` or `DS41_VISION=0`. Without it, the engine falls back to `<pack_dir>/vision_1214.ds41` when the main pack has no vision tensors.
- The launcher passes `--vision-pack` to rank 0 only. With `DS41_VISION_DP=auto` (default), all ranks automatically agree to keep DP off so startup succeeds with rank-0 vision only. With explicit `DS41_VISION_TP=1` or `DS41_VISION_DP=1` every rank needs the tensors, so for stripped packs copy the file to `<pack_dir>/vision_1214.ds41` on all four nodes instead. A rank that finds no vision tensors stops the launch.
- The file's `checkpoint_sha256` must match the loaded model pack.
- Synthetic packs are rejected unless `DS41_ALLOW_SYNTHETIC_VISION_PACK=1` is set for unit tests.

### Tensor-Parallel Vision (`DS41_VISION_TP=1` and `--shard-vision`)

By default, Vision runs on rank 0 (`DS41_VISION_TP=0`, `211.30 MiB` workspace on rank 0). To shard the 32-layer ViT and 3×3 aligner across all four TP4 ranks (inspired by `spark-ds41f`'s TP vision sharding), add `DS41_VISION_TP=1` to the `DS41_ENV=(...)` list in `cluster.conf`:

```bash
DS41_ENV=(DS41_VISION_TP=1)
```

Keep any entries that are already in `DS41_ENV=(...)` rather than adding a second `DS41_ENV=(...)` line (a second assignment replaces the first, and the launcher rejects `DS41_ENV+=(...)`).

- **Zero repacking required:** On existing `v0.6.0+` replicated `rank{0..3}.ds41` packs, every rank binds its TP4 slice (`4` attention heads, `704` MLP intermediate channels, `1,280` aligner hidden channels) zero-copy directly from its loaded pack (`0.00 MiB` extra weight RAM).
- **Optional sharded packing (`--shard-vision`):** Passing `--shard-vision` to `pack/pack_model_1214.py` shards `wqkv`, `wo`, `mlp.w1`, `mlp.w2`, `aligner.w1`, and `aligner.w2` across the four rank packs, cutting per-rank vision weights from `925.58 MiB` to `232.43 MiB` (`-693.15 MiB`/rank, `-2.71 GiB` cluster-wide). TP4 vision activates automatically when loading a `--shard-vision` pack.
- **Smaller workspace:** Lifetime-aliased TP4 scratch + BF16 patch staging reserves `86.58 MiB` per rank (down from `211.30 MiB` on rank 0).
- **Not bit-identical to the rank-0 encoder:** TP4 adds the same terms in another order, so image features differ by BF16 rounding, about as much as moving one input value per patch by one BF16 ULP. Against an FP64 reference both encoders have the same error. Text-only requests do not change.
- **Exact collectives:** Row-parallel projections (`wo`, `mlp.w2`, `aligner.w2`) reduce FP32 partials through `ClusterMesh::hypercube_allreduce_f32` in canonical `((r0 + r1) + (r2 + r3))` order over Direct-MR RoCE (switched or switchless `sparknet` ring4), followed by fused residual + RMSNorm epilogues. Startup agreement folds `(vision_tp_enabled, tp_size, pack_sharded)` so mixed ranks fail closed.
- **Worker acknowledgment:** After each image every worker reports to rank 0 that its GPU stream and ring finished without a fault. Rank 0 uses the features only when all three reports match the image; otherwise the request fails and the cluster connection is closed.

### Several images at once on two, three or four nodes (`DS41_VISION_DP`)

Default `auto` (idle DP on 2-node, switched 4-node, and wired-fabric-verified switchless `ring4` clusters while keeping `DS41_VISION_ASYNC=1` when busy; set `0` to disable, or `1` to force always-on DP on 2, 3, or 4 nodes). Each node encodes whole images with its own copy of the ViT, so a request with several images no longer waits for rank 0 to encode them one after the other:

```bash
DS41_ENV=(DS41_VISION_DP=1)
```

Add `DS41_VISION_DP=1` inside your existing `DS41_ENV=(...)` list (do not add a second `DS41_ENV=(...)` line, which replaces the first; `DS41_ENV+=(...)` is rejected).

- **Default (`auto`):** active on **two** (with `DS41_TP2_VISION_OFFLOAD=0`), **switched four-node**, and **wired-fabric-verified switchless `ring4`** clusters when every rank has replicated in-pack vision weights in memory, no rank passed `--vision-pack`, and every worker has at least `512 MiB` free above `DS41_MIN_FREE_MIB`. All ranks agree on eligibility before workers reserve the workspace, so if any rank is ineligible `auto` cleanly turns off on all ranks. When the cluster is idle (no active streams) and a request brings two or more uncached images within the wire limits (`<= 128` images, `<= 26,214` image tokens), all ranks encode in parallel; whenever any stream is active, or for single-image / oversized batches, sliced `DS41_VISION_ASYNC=1` stays active with zero decode stalls.
- **Switchless four-node ring (`ring4`):** at startup all four ranks check that their `DS41_PEERS` TCP control sockets (using addresses assigned directly on ConnectX-7 cable interfaces or VLAN/bond uppers over them) and any opposite-rank relay hops stay strictly on active `>= 25 Gb/s` wired RDMA-backed (ConnectX-7) interfaces (no Wi-Fi, Tailscale, loopback/`lo` VIPs, management RJ-45, or external router). Both per-cable `/30` subnet rings and `/32` host addresses on ConnectX-7 ports verify cleanly. If all four ranks verify their wired routes, `auto` enables idle DP alongside busy `DS41_VISION_ASYNC=1`; if any rank cannot verify its routes, `auto` fails closed to off on all four ranks (explicit `DS41_VISION_DP=1` still opts in).
- **Three nodes (`W=3`):** `auto` resolves to off because `DS41_PEERS` TCP control traffic may cross management LAN or Wi-Fi; set `DS41_VISION_DP=1` explicitly to opt in.
- **Which images:** a request with two or more images to encode. Image `i` goes to rank `i % world_size`, counting only images that are not cached and not inside a reused prefix. A single image stays on rank 0, as without the switch. Large and small images are not balanced against each other.
- **Same features:** the nodes run the rank-0 encoder on the same weights and on the BF16 patches that it makes from its input as its first step. The GPU test compares the bytes (`make test-vision-gpu VISION_PACK=<pack_dir>/vision_1214.ds41`).
- **Memory:** no extra weights, because every default `rank{r}.ds41` already holds all vision tensors. Ranks 1 and up reserve the encoder workspace that rank 0 has anyway (`211.30 MiB` each), and need up to about 95 MiB of host RAM for the pixels while they encode, on two nodes up to 128 MiB.
- **Transport:** patches (up to 10.3 MiB per image) and features (up to 10 MiB) use the control connection. On the three-node ring and on switchless four-node rings with unverified/management `DS41_PEERS` routes that is often the management LAN, so `auto` stays off there and the gain with `DS41_VISION_DP=1` depends on it.
- **Failures:** if a node fails or stays silent, the request fails and the cluster connection is closed, as with `DS41_VISION_TP`.
- All ranks need the same value; ranks that differ do not start. Explicit `DS41_VISION_DP=1` cannot be combined with `DS41_VISION_TP=1` or a `--shard-vision` pack, where each rank holds only a slice of the weights (`auto` disables DP cleanly instead of failing).
- **Two nodes:** they load the vision weights on demand by default (`DS41_TP2_VISION_OFFLOAD=1`). DP is then inactive (with one log line if `1` was requested), and rank 0 encodes every image: a worker short of memory could only close the cluster connection, while rank 0 refuses just the one request.

Not measured on real nodes yet. The log line `data-parallel vision req=... images on ... ranks in ... ms` shows the time from sending the patches to having all features.

### Faster ViT attention (`DS41_VISION_VIT_MMA=1`)

Default ON (`1`). The 32 attention layers of the ViT are most of the work for a large image: 4.9 trillion multiply-adds at 1400×1400 (8,649 patches). The tensor-core kernel speeds up 1400×1400 ViT attention by ~38× (9.5 s → 2.67 s end-to-end cold TTFT on three Sparks). To fall back to the legacy scalar attention kernel, set on all ranks:

```bash
DS41_ENV=(DS41_VISION_VIT_MMA=0)
```

Add `DS41_VISION_VIT_MMA=0` inside your existing `DS41_ENV=(...)` list rather than replacing earlier entries (`DS41_ENV+=(...)` is rejected).

- **Where it works:** on any number of nodes, alone or with `DS41_VISION_DP=1`, `DS41_VISION_TP=1` (4 heads per rank), or `DS41_VISION_ASYNC`. All ranks need the same value; ranks that differ do not start.
- **How:** a thread block computes 128 patches of one head and reads the keys and values in tiles of 64. Scores, softmax sums and the output stay in FP32. The attention weights are rounded to FP16 for the last product, and the values are converted from BF16 to FP16.
- **Memory:** none beyond the existing workspace. A thread block uses 32 KiB of shared memory.
- **Rounding vs. scalar fallback:** because of FP16 conversion, features differ slightly by rounding from `DS41_VISION_VIT_MMA=0` (verified min cosine `0.99999986` against FP64 reference; bench tolerance `2e-3` or one BF16 step). Set `DS41_VISION_VIT_MMA=0` on every rank for legacy scalar compatibility.
- **Part of an image:** the kernel computes any query-row range on 128-row tiles, so it pairs directly with `DS41_VISION_ASYNC`.

On one GB10 this checks the results against the default kernel and an FP64 reference, then prints the times of both and the speedup at 544×544, 756×756 and 1400×1400 (verified 36.6×–38.3× speedup, 8,198 ms → 214 ms at 1400×1400, min cosine 0.99999986):

```bash
make bench-vision-vit-mma-gpu
make bench-vision-vit-mma-gpu VIT_MMA_ARGS="--pack <pack_dir>/vision_1214.ds41"   # also whole images, real weights
```

### Images without a decode pause (`DS41_VISION_ASYNC`)

On by default with two and four Sparks. `1` turns it on with one or three: three have not run it yet, and with one it can need more memory than is free (see "Memory" below). Rank 0 encodes the new images of a request one after another, in slices between decode steps, so running streams go on. With `0` it encodes all of them inside the submit, and every running stream waits (3.9 s for 20 of 1024×1024 on three Sparks):

```bash
DS41_ENV=(DS41_VISION_ASYNC=0)
```

Add `DS41_VISION_ASYNC=0` inside your existing `DS41_ENV=(...)` list rather than replacing earlier entries (`DS41_ENV+=(...)` is rejected).

- **What changes for running streams:** while an image is encoded, each engine step takes about `DS41_VISION_ASYNC_QUANTUM_MS` longer (default `40`, allowed 8–100). The image itself takes longer when other streams run, because it only gets that share of each step. Without images nothing changes.
- **Measured** with four new full HD images beside a chat that was writing (median of three requests, one start with `0` and one with `1`):

  | | Longest pause of the chat, `0` → `1` | First word about the images, `0` → `1` |
  | :--- | ---: | ---: |
  | Four Sparks | 1.99 → 0.57&nbsp;s | 2.15 → 3.30&nbsp;s |
  | Two Sparks | 1.56 → 0.23&nbsp;s | 4.44 → 6.33&nbsp;s |

- **The first image after a start** takes up to 0.2&nbsp;s longer than with `0`, later ones do not.
- **One and two Sparks** load the encoder with the first image, and again after a minute without images. Running streams wait for that, about 0.6 s.
- **Same features:** the slices are ranges of attention query rows. A query row reads all keys and values but no other query row, so the cuts change no bit. The host test compares the bytes on a small CPU model, and `make test-vision-gpu VISION_PACK=<pack_dir>/vision_1214.ds41` compares them for the real encoder.
- **Prefill:** a step runs an image slice or a prefill chunk, never both. While both wait they take turns.
- **Memory:** nothing extra on the GPU. Each image needs up to about 20 MiB of host RAM while it is encoded, at most four at once; further images wait in line. If that is not free, an idle server first drops stored conversations. Otherwise the request gets the `503` and decoding goes on. A request with many new images needs up to about 140&nbsp;MiB more free memory than with `0`, on one and two Sparks only if another image came within the last minute. On one Spark that can be too much: twelve full HD images beside a stored chat got a `503`, 48&nbsp;MiB short.
- **Failures:** if the client disconnects or its timeout passes, the job ends shortly after. A failed job fails only its own request and is not retried. Features reach the request and the cache only after the whole image is encoded. If a GPU wait fails, the engine stops, as after any other GPU fault.
- All ranks need the same two values; ranks that differ do not start.
- **Coexistence:** runs alongside default `DS41_VISION_DP=auto` (on eligible two-node, switched four-node, and wired-fabric-verified `ring4` clusters, idle multi-image requests within wire limits use DP across all ranks; busy clusters, single images, unverified switchless rings, and oversized batches stay on rank 0's slices). **Off** beside `DS41_VISION_TP=1`, a `--shard-vision` pack and explicit `DS41_VISION_DP=1`, which encode the images in their own way. With `DS41_VISION_ASYNC=1` in the list, the first two do not start, and beside `DS41_VISION_DP=1` all images go through rank 0's slices.
- `DS41_VISION_CACHE_VERIFY=1` still encodes inside the submit. Such a request gets HTTP 503 while a job is half done.

The log line `vision job=... done: ... units in ... slices, gpu ... ms, wall ... ms` shows the encoder time and how long the image took in total.

**Two nodes:** rank 0 encodes and sends the features to rank 1 over the cable, up to 160&nbsp;MiB for one chunk of the prompt. `DS41_TP2_VISION_ROCE=0` sends them over TCP to the address in `DS41_PEERS` instead.

**Three nodes:** Vision works without any switch: rank 0 encodes and sends the features to ranks 1 and 2 over RoCE. `DS41_TP3_VISION_ROCE=0` sends them over TCP instead. `DS41_VISION_TP=1` is refused there, because the ViT does not split by three ([numbers](vision_1214_spec.md#three-ranks)).

**Four nodes:** on a switchless ring the features go over the cables. Behind a switch they go over TCP to the addresses in `DS41_PEERS`, unless you set `DS41_VISION_ROCE_BCAST=1` ([details](tp4.md#pictures-behind-a-switch)).

## Send an Image

Images must be inline base64 PNG, JPEG or WebP. Remote and file URLs are rejected to prevent SSRF.

**OpenAI** `/v1/chat/completions`:

```json
{
  "type": "image_url",
  "image_url": { "url": "data:image/webp;base64,..." }
}
```

**Anthropic** `/v1/messages` and `/v1/messages/count_tokens`:

```json
{
  "type": "image",
  "source": { "type": "base64", "media_type": "image/webp", "data": "..." }
}
```

WebP may be lossy or lossless, with or without alpha. Of an animated file the model sees the first frame. The limits are the same for all formats: 18&nbsp;MiB per file, 16,384 pixels per side, 32&nbsp;million pixels, 1,024 images per request. The content of the file decides how it is read, not the media type in the request.

Resizing uses a pure-Rust version of PIL's separable antialiased bicubic algorithm, equivalent to `PIL.ImageOps.pad(..., method=Image.Resampling.BICUBIC, color=(127, 127, 127))`. Output stays within 1 LSB of PIL (`91.69 dB` PSNR).

**Large blocky digits.** In a small 40-image single-digit check (one node, thinking off, temperature 0), a very large blocky 5×7 pixel font at 900&nbsp;px misread some `3` and `6` digits as `5` (32/40 with the question after the image, 38/40 with it before). The same font at 108&nbsp;px scored 40/40, and Arial scored 40/40 at every tested size (108–900&nbsp;px). Putting the question before the image or sending a smaller picture helped for that blocky font.

## Prefix reuse and feature cache

An agent that adds, replaces or removes a screenshot keeps the cached text before it (`DS41_PREFIX_XMODAL`, default `1`).

**What is matched.** Every image row has the same placeholder token, so token IDs alone do not identify an image. Each cached prefix also keeps its image spans: position, length, grid and a SHA-256 over the source bytes, the preprocessing version and the vision weights identity. Reuse stops before the first image that differs on either side. The same picture in another file encoding counts as a different image.

**Exactness.** The [exactness rule](running.md#exactness-rule) still decides what is reused. Images add two points:

- *Reused rows.* A prefill chunk with an image never uses the dual-microbatch ping-pong path, so its text rows run in another dispatch class than in a text chunk. Reuse therefore also stops at the first 16K cold chunk that holds an image in only one of the two prompts (`cap=vision_chunk_class`). The cap does not apply (`class_rule=0`) where a GLP vector switches ping-pong off for every chunk: `residual_stream_post_layer` vectors on an encoder layer, or `DS41_PP_GLP=0`.
- *Recomputed rows.* If the image of a cold chunk lies inside the reused prefix, the replayed rest of that chunk still runs as a vision chunk on all ranks, with no image row.

`bias_vl` and the Engram image mask are per row, and the Engram lookback depends on token history only, so they do not affect other rows.

**Feature cache.** `ds41-serve` on rank 0 keeps the encoder output of recent images in RAM and copies those bytes back instead of decoding and encoding again. Limits: `DS41_VISION_CACHE_MIB` and memory pressure ([tuning.md](tuning.md)). An image that lies entirely inside the reused prefix is neither decoded, encoded nor sent to the other ranks.

**Sizing the feature cache.** Allow 10&nbsp;KiB per image token on rank 0. For example, 32 images of 968 tokens each need 302.5&nbsp;MiB across requests. The default 256&nbsp;MiB cannot hold the whole set. A 512&nbsp;MiB cache can, if memory pressure permits.

To check, send four batches of eight images twice in the same order. Change the text **before** the first image on each request and keep the image bytes identical. Compare the counters below before and after the second pass. `cached` counts feature hits, `encoded` counts new encodes, and `skipped` means the prefix already covered the image. If all the images were skipped, the test only measured prefix reuse.

[Run the synthetic example](../tools/bench_vision_cache.py) with `python3 tools/bench_vision_cache.py --port 8199` on rank 0 of an **isolated**, freshly started vision server. Substitute its loopback port. Run once per cache size with other settings fixed. The two JSON lines report cold and replay counters, end-of-pass feature memory in MiB and summed request times in seconds. Exact hit counts depend on memory pressure and eviction order.

**Observability.** One engine log line per image request: `prefix_images req=... images= skipped= cached= encoded= reused= cap=`. `/metrics`: `ds41_vision_images_total{result="skipped|cached|encoded"}`, `ds41_vision_cache_bytes`, `ds41_vision_cache_images`, `ds41_vision_cache_evictions_total`, `ds41_vision_late_decodes_total`.

## Guardrails & Limits

| Limit | Value | Enforced by |
| :--- | ---: | :--- |
| Images per request, old ones included | `1,024` | Frontend + engine |
| New images per request | `128` | Frontend + engine |
| Image file | `18 MiB` | Frontend |
| Input image size | `32 MP`, max side `16,384` | Frontend (`192 MiB` decoder budget) |
| Tokens per image span | `1,024` | Grid planner + engine |
| Tokens of its new images | `26,214` to `131,072`, by free RAM; one and three Sparks `26,214` | Frontend + engine |
| HTTP request | `128 MiB`, about 96 MiB of image files ([needs free RAM](#the-size-of-a-request)); one and three Sparks `32 MiB` | Frontend |
| ViT grid side | `3,072` (max `16,384` patches) | Frontend + engine |
| Concurrent image decodes | `2` | Frontend, held through decode and resize |
| Outstanding vision buffers | `256 MiB` to `2 GiB` of features in the engine, by free RAM; `256` to `1,024 MiB` of pixels in the frontend (`DS41_VISION_HOST_MIB`) | Frontend + engine |
| Free RAM needed to admit an image | `min_free_ram_mib + 5 × slab + 64 MiB`, `4 × slab` with `DS41_VISION_ASYNC=0`; with one and two nodes about 1.0 to 1.2 GiB more while the vision encoder is not loaded | Checked before encoding. If nothing is running, the server first drops stored conversations to make room |

**A conversation may hold many more images than one request can bring.** Old images in the [prefix cache](#prefix-reuse-and-feature-cache) need no work and do not count as new. So an agent can go on adding pictures until the context is full, there are 1,024 of them, or the HTTP request is too large: a client sends all old files again each time.

How many tokens the new images of a request may have depends on the RAM that is free once the server has started, because the encoded images wait there for the prefill. With one and three Sparks it is always 26,214. `ds41-serve limits:` in the log shows it as `new_vision_tokens`:

| Image size | Tokens | At least (26,214 tokens) | With 10&nbsp;GiB free above the floor (131,072) |
| :--- | ---: | ---: | ---: |
| 544×544 | 184 | 128 | 128 |
| 800×600 | 317 | 82 | 128 |
| 1024×1024 | 652 | 40 | 128 |
| 1920×1080, 4K | 968 | 27 | 128 |

If one request needs more, the answer is a `400` that says so: send the images over several turns. If other requests hold the memory, or another request with the same conversation is not finished yet, the answer is a `503`, or a `529` on `/v1/messages`, with `Retry-After`: try again.

**On two Sparks plan with 40 new images of 1024×1024 per request at most**, also if the log allows more, and with fewer on a server that has been in use for a while. A request can be refused with `503` and "try again in a minute". With little free RAM it can take several tries, and on a server that has been in use for a while it may not work at all, even when nothing else runs. Then send fewer new images per request. Measured with 41 of them, which need about 5&nbsp;GB of free RAM on the first Spark: on a fresh server the first request was answered at once, the second one 53 seconds after its first try. After some minutes of mixed use both were refused for the 47 seconds in which the client kept asking. By the formula above, the RAM that was free then was enough for 12 to 30 such images (calculated).

**After a restart of the server all images of a conversation are new.** The same is true if it was dropped from the prefix cache, or if something before the images changed, such as the system prompt. In rare cases a request that fails while it takes over a cached conversation drops it, too, for example when free RAM runs out at that moment: the next request then reads everything again. The feature cache can still hold some of them. A conversation with more than the table says then gets the `400` until you remove old images or start a new one. The server never leaves an image out or makes it smaller by itself, because that would change the answers.

While a request waits, the server also keeps the files of its images that it has seen before. `/v1/responses` keeps the new input as well if it is going to store the response, and the tools and instructions that its answer repeats; up to 256 KiB of each is not counted. A conversation that is deleted or evicted while a request continues it also counts, until that request ends.

All requests together may keep 256 MiB, and up to 1 GiB if enough RAM is free. Above that the answer is the same `503` or `529`.

New images are decoded two at a time. A request that waits for this keeps its own text, but not the decoded file of the image that waits.

These requests have a limit of their own: 256 MiB together, and up to 2 GiB if enough RAM is free. That is 12 to about 100 requests with an image of 15 MiB each. Above that the answer is the `503` or `529`, too. Requests that are still arriving do not count yet, up to 32&nbsp;MiB each and one larger one: if many clients send large images at the same moment, limit them in front of the server.

### The size of a request

An agent sends all files of a chat again in every turn. With two and four Sparks the server takes requests up to 128&nbsp;MiB, about 96&nbsp;MiB of files or 60 screenshots of 1.5&nbsp;MB. With one and three the default is 32&nbsp;MiB, about 16 such screenshots. `DS41_HTTP_BODY_MIB` sets it, from `1` to `256`.

- **Above 32&nbsp;MiB** a request needs twice its size in free RAM above `DS41_MIN_FREE_MIB` + 512, and 568&nbsp;MiB beside it for two picture decoders. The RAM is taken only when such a request comes. If it is not there, the answer is a `413` with the numbers. Expect that once stored conversations fill the RAM: none is dropped for the size of a request. Send fewer or smaller files then. On one Spark the experts fill the RAM, so raising the limit there brings little. New images need room of their own, by their number and size in pixels ([what an image needs](#guardrails--limits)): 12 of full HD in a request of 46&nbsp;MiB got a `503` there although nothing else ran.
- One such request is read at a time. The next one gets a `503` with `Retry-After`. It has 30&nbsp;seconds to arrive and one more for each MiB that is there, so about 9&nbsp;Mbit/s are enough.
- The room is for pictures: at most 32&nbsp;MiB of text (33&nbsp;MiB with what the chat format adds) and 500,000 JSON values, else a `400`. The conversation behind a `previous_response_id` does not count. With 15&nbsp;million such values in it, reading took 1&nbsp;GiB. Smaller requests are read as before.
- A client that is still sending when it gets a `413` or `503` usually sees the answer, but not always: the server reads on for 5&nbsp;seconds, for up to 8 such clients at once.

### The memory for pixels

New images wait with their pixels, 256&nbsp;MiB for all requests together. The images of one request take turns. But 13 new full HD images fill this memory, and until some of them are encoded, another request with new images can get a `503` or `529`. With `DS41_VISION_ASYNC=0`, the default on one and three Sparks, 13 is also the most that one request can bring, not the 27 of the table above. The first Spark can take more, up to 1,024.

Add `DS41_VISION_HOST_MIB=512` **inside** the parentheses of your `DS41_ENV=( ... )` in `cluster.conf`. A second `DS41_ENV=` line would replace all your other settings.

- A value outside the range stops the start and names the setting.
- A value above 256 needs free RAM: the whole value, 568&nbsp;MiB for two picture decoders, and `DS41_MIN_FREE_MIB` + 512. For `512` with the default floor that is 4,664&nbsp;MiB. The server checks it at the start and again for each request. If there is too little, 256&nbsp;MiB stay.

Requests with images are parked in the prefix cache together with their image spans, and no prefix is reused at or after an image that differs ([details](#prefix-reuse-and-feature-cache)). `DS41_PREFIX_XMODAL=0` keeps them out of the cache.

See the [architecture spec](vision_1214_spec.md) for tensor shapes and encoder math, and [quality.md](quality.md#3-vision-and-glp-contracts-v070) for the verification contract.
