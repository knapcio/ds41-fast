# Runtime Configuration & Tuning Reference (`DS41_*`)

`ds41-fast` ships with its empirically verified 4× DGX Spark (GB10, `sm_121a`) lossless TP4 profile built in as the C++/CUDA default. You do not need a long list of environment variables in `cluster.conf` to reach release performance or `0-ULP` / `BINV=1` parity.

Every promoted default remains overridable via its `DS41_*` environment variable for A/B experiments, debugging, or non-standard topologies.

---

## 1. Operational Settings (`scripts/cluster.conf.example`)

These are the only settings normally configured per cluster:

| Setting | Default in `cluster.conf.example` | Purpose |
| :--- | :--- | :--- |
| `DS41_HOSTS` | `(spark-01 spark-02 spark-03 spark-04)` | Four SSH aliases in rank order `0..3`. |
| `DS41_PEERS` | `198.51.100.11..14:29610` | Four rank-ordered RoCEv2 IPv4:port endpoints (replace RFC 5737 placeholders before live launch). Switchless ring: management-LAN addresses, plus `DS41_SPARKNET_MAP=/abs/path/nodes.json` in `DS41_ENV`; see [switchless-ring.md](switchless-ring.md#configure-and-launch). |
| `DS41_VERBS` | `rocep1s0f0:3,roceP2p1s0f0:3` | Two RDMA devices sharing the first GID index. |
| `DS41_PORT` | `8199` | Rank-0 HTTP loopback port (`127.0.0.1:<port>`). |
| `DS41_MAX_SLOTS` | `64` | Maximum concurrent request slots (`1..64`). |
| `DS41_KV_TOKENS` | `20971520` | Aggregate lossless KV pool tokens per rank (`1024..33554432`). |
| `DS41_MAX_MODEL_LEN` | `1048576` | Maximum prompt + generation length (`1024..1048576`, `<= DS41_KV_TOKENS`). |
| `DS41_ENGRAM_SAFETY_FLOOR_MIB` | `4096` | Post-runtime RAM reserve before sizing the Engram hot cache (`>= 3072`). |
| `DS41_MIN_FREE_MIB` | `3072` | Preflight and watchdog `MemAvailable` floor in MiB (`>= 3072`). |
| `DS41_PREBOOT_COMPACT` | `1` | Non-fatal pre-launch `compact_memory` pass (`0` to skip). |

### Operational `DS41_ENV` overrides in `cluster.conf.example`

| Variable | Value in `cluster.conf.example` | Library default (when unset) | Purpose |
| :--- | :--- | :--- | :--- |
| `DS41_SPEC_K` | `5` | `0` (target-only) | Enables 5-token DSpark speculative decoding in TP4 serving while keeping direct C-API / unit-test callers target-only unless opted in. |
| `DS41_ENGRAM_CACHE_MIB` | `8192` | `auto` (launcher sets `8192`) | Requested per-rank Engram hot cache size in MiB (`auto` or `0..24576`), clamped by `DS41_ENGRAM_SAFETY_FLOOR_MIB`. |
| `DS41_DRIVER_BURST_CAP_US` | `12000` | `5000` | Frontend request-arrival burst coalescing window in microseconds (`front/src/main.rs`). |

---

## 2. Built-In Production Defaults (No Longer Needed in `cluster.conf`)

**The shipped defaults are our production values.** Nothing here is left at a test or debug setting, and you do not need to enable anything to get the published performance. `test_default_flags_parity_host` checks the main ones when the variables are unset.

Set any variable explicitly in `DS41_ENV=(...)` to override it.

The defaults that matter most to users: prefix caching (`DS41_PREFIX_PARK`), prefix resume (`DS41_PREFIX_RESUME=2`), the fused GLP path (`DS41_GLP_FUSED`, 1–2% faster decode while a GLP vector is loaded), the decode mHC side stream (`DS41_MHC_SIDE_STREAM`), wait-window L2 prefetch (`DS41_L2PF_WINDOWS=31`, `DS41_ATTN_WINDOW_L2PF`), early decode work (`DS41_EARLY_WORK=15`) and equal drafting for concurrent requests (`DS41_B18_LEAD_CUTOFF=0`, `DS41_B18_STRAGGLER_FLOOR=1`). Set a variable to `0` to turn it off. The two drafting settings are the exception: `16` and `0.02` bring back a draft limit for requests that are ahead of the others. The tables below give the details.

Since v0.10.0 the fast decode and prefill paths are on by default too: `DS41_C1_MOE_PDL_REDASYNC=1`, `DS41_DSPARK_MOE_M3_PDL=1`, `DS41_PF_SCRATCH=1`, `DS41_PREFILL_SWA_BOUNDARY_AG=1`, `DS41_W2_DECOUPLED_TX=2`, `DS41_PREFILL_PAIRED_32K_W1W3=1` and `DS41_PREFILL_28B_UNBLOCKED_C1=1`. Since v0.11.0/v0.11.1 the C=1 adaptive draft depth (`DS41_C1_ADAPT_DEPTH=1`, `DS41_C1_ADAPT_MAX_K=8`), indexed Prompt Lookup Decoding (`DS41_C1_PLD=1`, `DS41_C1_PLD_STOCHASTIC=1`), target LM head PDL chain (`DS41_LMHEAD_PDL=1`), and batched speculative KV snapshot (`DS41_KV_BATCH_SNAPSHOT=1`) also ship enabled by default. Since v0.12.0 so do shortest-prompt-first prefill (`DS41_PREFILL_SRTF=1`), prefix sharing between running requests (`DS41_PREFIX_INFLIGHT_SHARE=1`), cached turns from 1,025 new tokens (`DS41_PREFIX_CLASS_MIN_M=1025`) and speculation up to 64 streams (`DS41_C64_K0_MIN_SLOTS=0`, `DS41_DECODE_MAX_M=192`). Since v0.13.0 so do cached turns of up to 1,024 new tokens (`DS41_PREFIX_MICRO_CONT=1`), shared index page reads for 9–192 decode rows at long context (`DS41_CSA2_SHARED_BIGM=1`), fast attention and MoE kernels for 9–32 decode rows (`DS41_DECODE_M32_FAST=14`), the 4-bit certified LM head (`DS41_LMHEAD_G16=1`), the eight-query prefill indexer (`DS41_PREFILL_INDEXER_Q8=1`), the joint draft plan of a single greedy stream (`DS41_C1_OPT_TREE=1`) and draft depth from recent acceptance at 2 to 16 streams (`DS41_DSPARK_C2_ADAPT_K7=1`, `DS41_DSPARK_C8_ADAPT_BLK=1`, `DS41_DSPARK_K7_PROTECT_MASK=1`). v0.13.0 also turns the early shared W2 of 16K and 32K prefill off (`DS41_H16_HOIST_SHARED_W2_A=0`), because prefill is faster without it. Each falls back to the previous path where it cannot run, and `=0` turns it off. The two speculation limits are the exception: `DS41_C64_K0_MIN_SLOTS=48` and `DS41_DECODE_MAX_M=96` bring back the old ones. Collective- and policy-affecting flags are part of the startup agreement.

### Shipped Defaults

What a server does with none of these set (`0` also stands for unset). `on`: ships on. `opt-in`: ships off, because it is not qualified on four nodes yet or has a cost. `test only`: never set it in production; some change outputs. `test_shipped_defaults_host` checks this table against the code.

<!-- shipped-defaults:begin -->
| Variable | Default | Kind | Meaning |
| :--- | :--- | :--- | :--- |
| `DS41_PREFIX_PARK` | `1` | on | Keeps finished conversations in memory for reuse |
| `DS41_PREFIX_RESUME` | `2` | on | Resumes inside a cached prefix; `2` = latest exact start |
| `DS41_PREFIX_SHARE` | `1` | on | Requests share a cached prefix without consuming it |
| `DS41_PREFIX_INFLIGHT_SHARE` | `1` | on | Requests that arrive together prefill a shared prefix once |
| `DS41_PREFIX_MICRO_CONT` | `1` | on | Continues a cached prompt by up to 1,024 rows without a replay |
| `DS41_PREFIX_CANCEL_PARK` | `1` | on | A cancelled request stays cached |
| `DS41_PREFIX_XMODAL` | `1` | on | Reuse across text and image turns (with `--vision`) |
| `DS41_PREFIX_CLASS_MIN_M` | `1025` | value | Smallest chunk that may continue a cached prefix |
| `DS41_VISION_CACHE_MIB` | `256` | on | Image feature cache (with `--vision`) |
| `DS41_EARLY_PUBLISH` | `1` | on | First tokens leave before the rest of the step |
| `DS41_END_EARLY` | `1` | on | Finished streams are flushed first |
| `DS41_BATCH_PREFILL` | `1` | on | Short prompts prefill together |
| `DS41_CTRL_COALESCE_TRUNC` | `1` | on | Truncations travel with the next command |
| `DS41_RESPONSES_STORE_MAX` | `512` | value | Stored Responses API objects |
| `DS41_BATCH_INVARIANT_EXACT` | `1` | on | Batch-invariant kernels |
| `DS41_MHC_BEHIND_AR` | `1` | on | mHC projection overlaps the network |
| `DS41_MHC_SIDE_STREAM` | `1` | on | mHC projection on its own stream (decode) |
| `DS41_KV_WRITE_SIDE_STREAM` | `1` | on | Compressed KV source writes on the aux stream (decode) |
| `DS41_GRAPH_NODE_PRIO` | `0` | opt-in | Decode/draft CUDA graphs use stream node priority (mid-priority main, high side streams) |
| `DS41_MHC_SHARDED` | `1` | on | Rank-sharded attention mHC projection on the Direct-MR q AllGather (288 B/row/rank) |
| `DS41_L2PF_WINDOWS` | `31` | on | L2 prefetch in all four wait windows, and after the MoE one |
| `DS41_EARLY_WORK` | `15` | on | Engram, draft-window and prefetch work before a decode step needs it |
| `DS41_DSPARK_PREP_FAST` | `0` | opt-in | Draft-window entries behind verify passes of up to 64 rows instead of 16 (`0-ULP` bit-exact) |
| `DS41_ATTN_WINDOW_L2PF` | `1` | on | L2 prefetch during the attention core |
| `DS41_ROUTER_SORT4` | `1` | on | Sorted router selection |
| `DS41_DECODE_M32_FAST` | `14` | on | Dense-load, PDL and MoE overlap fast paths for decode steps of 9 to 32 rows |
| `DS41_DECODE_M64_FAST` | `0` | opt-in | The same for 33 to 64 rows: `1` = all, or an even bit mask from `2` to `14` (`0-ULP` bit-exact) |
| `DS41_FORCE_PREFILL_FAST` | `0` | opt-in | Faster scheduling for text chunks of 1 to 1,024 rows, and sharded prefill from 256 rows |
| `DS41_ENGRAM_GATE_FAST` | `1` | on | Shorter Engram gate |
| `DS41_ENGRAM_LOOKAHEAD` | `1` | on | Engram prefetch for the next prefill chunk |
| `DS41_ENGRAM_READ_RINGS` | `4` | on | Readers that share the first Engram read of a prompt |
| `DS41_KV_PACKED_ONLY` | `1` | on | Packed KV without a BF16 copy |
| `DS41_CSA2_SHARED_BIGM` | `1` | on | Shares CSA2 page reads within each slot for 9–192 decode rows. Rows that share pages are also pruned at L2, L8 and L14 (`DS41_LONGCTX_CERT_PRUNE`); a row without neighbours of its slot gets the plain scan. One captured decode graph per row count serves every split of the rows between streams. |
| `DS41_LONGCTX_CERT_PRUNE` | `1` | on | Certified index pruning at long context |
| `DS41_SPEC_VERIFY_MODE` | `gumbel` | value | Verification against the full-vocabulary sample |
| `DS41_GSAMPLE_TOP8` | `1` | on | Gumbel-coupled draft proposals |
| `DS41_BAYES_TOP16` | `1` | on | Top-16 proposal posterior |
| `DS41_CLAIRVOYANT_B18` | `1` | on | Verify budget uses the realized noise |
| `DS41_C1_TREE_MAX_FORKS` | `1` | value | Max simultaneous C1 dynamic renewal tree fork branches (`0..4`) |
| `DS41_WPR_NO_STALE_PROMO` | `1` | on | Suppress WPR Case 4/5 synthetic stale-candidate insertions (keeps DSpark agreement boosts) |
| `DS41_B18_LEAD_CUTOFF` | `0` | value | No draft cap for requests ahead of their peers |
| `DS41_B18_STRAGGLER_FLOOR` | `1` | value | No draft priority for requests behind their peers |
| `DS41_PREFILL_CHUNK` | `16384` | value | Prefill chunk rows |
| `DS41_PP_FUSE_P43B` | `1` | on | FFN norm fused into the prefill router |
| `DS41_H16_HOIST_SHARED_W2_A` | `0` | opt-in | Computes the shared expert's W2 of the first half early in 16K and 32K prefill (slower) |
| `DS41_W2_ONE_FENCE` | `1` | on | One memory barrier per W2 ticket release (16K prefill) |
| `DS41_PREFILL_MHC_PIPE` | `1` | on | Read-ahead and FP64-light prefill mHC kernels |
| `DS41_PP_P39E_ROUTER` | `1` | on | Four-row top-6 router blocks in the packed ping-pong encoder path |
| `DS41_ENGRAM_GATE_PREFILL` | `1` | on | Faster Engram gate kernel in prefill |
| `DS41_RING_WIDE_COPY` | `2` | on | Bulk byte AllGather copies (eight loads in flight, per-peer unpack) |
| `DS41_RING_RSAG_HELPER_SPIN_MS` | `50` | value | RSAG helper pool active-spin window in ms before parking (`0..5000`, independent of proxy `DS41_RING_IDLE_SPIN_MS`) |
| `DS41_PREFILL_CQSP64_ALL_CHUNKS` | `1` | on | All-chunks HalfRegQQ4 CQSP-64 encoder prefill |
| `DS41_GLP_FUSED` | `1` | on | Fused GLP kernels (with a GLP vector) |
| `DS41_PP_GLP` | `1` | on | Ping-pong prefill with a GLP vector |
| `DS41_NVME_KV` | `0` | opt-in | Conversations on the local NVMe |
| `DS41_KV_VMM` | `1` | on | Elastic CUDA VMM backing for paged KV pools (zero-RAM VA reservation + on-demand slab map/unmap) |
| `DS41_PREFILL_SRTF` | `1` | on | The waiting prompt with the least left to prefill goes first |
| `DS41_SP_MIN_M` | `640` | value | Smallest prefill chunk that is split over the four ranks |
| `DS41_PREFILL_SLICE` | `1` | on | Long prefill yields to decode between layers |
| `DS41_PREFILL_SLICE_ADAPTIVE` | `1` | on | Inverse chunk-width layer slicing (target step `clamp(4096/rows, 1, 7)`) |
| `DS41_STREAM_PACE` | `1` | on | Paced delivery; follows `DS41_PREFILL_SLICE` / `DS41_PREFILL_SLICE_ADAPTIVE` when unset |
| `DS41_PROFILED_BUDGET` | `1` | on | Verify budget from a measured cost table (enabled by `DS41_CONC_UNIFY=1`) |
| `DS41_C64_K0_MIN_SLOTS` | `0` | value | Neural and copy drafts at every concurrency. Set to 48 for the previous target-only crossover. |
| `DS41_C64_COPY_ONLY` | `1` | on | With an explicit `DS41_C64_K0_MIN_SLOTS`: prompt-lookup drafts for requests in a long repeat past the crossover |
| `DS41_DECODE_MAX_M` | `192` | value | Limit verify rows and decode graph capture to 96, 128, 160 or 192 on all ranks. |
| `DS41_CONC_UNIFY` | `1` | on | Unified concurrent-decode C=2..64 profile (wide-fused CertINT8 M<=96, K0 crossover disabled, blk=3, profiled budget C<=64, DSpark M3 M<=16, adaptive draft depth C<=16) |
| `DS41_SPEC_MEM` | `0` | opt-in | Persistent speculative memory |
| `DS41_PB_CERT_BV` | `0` | opt-in | Certified block verification |
| `DS41_PREFILL_INDEXER_Q8` | `1` | on | Eight-query prefill indexer kernels and page certificates kept across chunks |
| `DS41_HYBRID_TOPRACE` | `0` | opt-in | Hybrid top-race sampling |
| `DS41_C1_RDMA_STRIPE` | `0` | opt-in | Routed-MoE AllReduce at 4–8 rows starts sending while W2 still computes |
| `DS41_L2PF_W1_WQB_TAIL` | `0` | opt-in | MoE AllReduce wait at 4–8 rows also prefetches the `wq_b` tail, the layer 1 Engram shard and the LM head |
| `DS41_CDFP16_RS` | `0` | opt-in | CDFP16 ReduceScatter |
| `DS41_W2_DIRECT_MR_CDFP16` | `0` | opt-in | CDFP16 W2 Direct-MR |
| `DS41_W2_DECOUPLED_TX` | `2` | on | Decoupled stream-side W2 Direct-MR TX (`1` early RX fence, `2` late RX fence before signal; `0` disables) |
| `DS41_VISION_ROCE_BCAST` | `0` | opt-in | Broadcasts Vision BF16 features over registered Direct-MR RoCE instead of TCP (and enables local async vision staging only when cluster capability is active) |
| `DS41_SYNC_OVERLAP_AUTOSEED` | `0` | opt-in | Overlaps K=0 auto DSpark window seeding behind sample return with pinned metadata |
| `DS41_SYNC_ASYNC_CKPT` | `0` | opt-in | Overlaps deferred prompt-end checkpoint D2H on a dedicated copy stream behind Step #1 draft |
| `DS41_SYNC_BATCH_PREFIX_SAMPLE` | `0` | opt-in | Batches exact full-prompt prefix-cache hit sampling into one control command and sync |
| `DS41_DECODE_BLOCKING_SYNC` | `0` | opt-in | Uses `cudaEventBlockingSync` on targeted long decode/draft host output completion events |
| `DS41_JSON_SCHEMA` | `0` | opt-in | Enables constrained `response_format` / `text.format` (`json_schema` / `json_object`) grammar enforcement |
| `DS41_MHC_SIDE_STREAM_PREFILL` | `0` | opt-in | mHC side stream in prefill |
| `DS41_C1_TREE_COST_V2` | `1` | on | Measured v0.8.0 C1 tree cost curve and bias-corrected closed-loop hurdle |
| `DS41_C1_DUAL_CONF_CUTOFF` | `1` | on | Dual-confidence speculative prefix cutoff in the C1 renewal tree |
| `DS41_C1_DUAL_CONF_MAX_TEMP` | `0.70` | value | Optional upper temperature gate for `DS41_C1_DUAL_CONF_CUTOFF` (`0` = unrestricted) |
| `DS41_C1_C2T_CALIB` | `0` | opt-in | 30-parameter C2T logistic calibrator for `T > 0` C1 renewal tree probabilities |
| `DS41_C1_C2T_MAX_TEMP` | `0.70` | value | Optional upper temperature gate for `DS41_C1_C2T_CALIB` (`0` or `> 10` = unrestricted) |
| `DS41_C1_OPT_TREE` | `1` | on | Joint draft depth and sibling plan for single-stream `T = 0` decode |
| `DS41_PREFILL_SWA_BOUNDARY_AG` | `1` | on | Boundary-only 128-row SWA KV AllGather in encoder CQSP-64 ping-pong prefill |
| `DS41_PP_M1_P24B` | `0` | opt-in | Direct-MR tiled W2 on Mode-1 ping-pong prefill (`M <= 4608`) |
| `DS41_C1_MOE_PDL_REDASYNC` | `1` | on | Mid-K2 PDL + `red.async` C1 decode MoE W1/W3 to W2 overlap on `s_w2_` |
| `DS41_DSPARK_MOE_M3_PDL` | `1` | on | Single-stream Dual-PDL DSpark M3 MoE chain (`M <= 8`) |
| `DS41_LMHEAD_PDL` | `1` | on | Blackwell sm_121a PDL chain for the target LM head (`M <= 16`, `0-ULP` bit-exact) |
| `DS41_LMHEAD_G16` | `1` | on | Two-stage 4-bit certified target LM head for `M <= 16` instead of the INT8 table (`0-ULP` bit-exact) |
| `DS41_LMHEAD_G16_MAX_M` | `0` | opt-in | Rows up to which `DS41_LMHEAD_G16` replaces the INT8 head: `17` to `64`, `0` = 16 (`0-ULP` bit-exact) |
| `DS41_LMHEAD_G16_WARPS` | `16` | value | Scan shape of `DS41_LMHEAD_G16`: `16`, `24` or `8` warps per CTA (speed only) |
| `DS41_DSPARK_HEAD_G16` | `0` | opt-in | DSpark proposals from the 4-bit plane of the target LM head, best tokens refined to the INT8 logits |
| `DS41_KV_BATCH_SNAPSHOT` | `1` | on | Batched speculative KV snapshot kernel for multi-slot decode (`0-ULP` bit-exact) |
| `DS41_MULTISLOT_SYNC_OPT` | `0` | opt-in | Master switch enabling A1 prologue commit folding alongside default-on A3 batched KV snapshot |
| `DS41_DSPARK_PROLOGUE_COMMIT_FIX` | `0` | opt-in | Folds deferred DSpark window commits into the captured draft prologue instead of a separate flush |
| `DS41_DSPARK_C8_ADAPT_BLK` | `1` | on | Draft block of 3, 5 or 7 tokens from recent acceptance at 8 to 16 streams (enabled by `DS41_CONC_UNIFY=1`) |
| `DS41_DSPARK_C2_ADAPT_K7` | `1` | on | 7-token drafts at 2 to 7 streams for requests that keep accepting whole blocks (enabled by `DS41_CONC_UNIFY=1`) |
| `DS41_DSPARK_K7_PROTECT_MASK` | `1` | on | In draft blocks of 6 to 8, slots 0..4 attend only to draft keys 0..4 (their trained K=5 context) |
| `DS41_C1_ADAPT_DEPTH` | `1` | on | Request-local C=1 adaptive draft depth controller (`K=5..DS41_C1_ADAPT_MAX_K`, `TVD=0`, `BINV=1`) |
| `DS41_C1_ADAPT_MAX_K` | `8` | value | Maximum C=1 adaptive draft width (`5..8`; `K=8` is linear-only and gated by `M=9` `TreeCostV2` pricing + 5% promotion gate) |
| `DS41_C1_PLD` | `1` | on | Allocation-free per-request indexed Prompt Lookup Decoding with neural bypass (`C=1`, `TVD=0`, `BINV=1`) |
| `DS41_C1_PLD_STOCHASTIC` | `1` | on | Lossless Shared-Gumbel `T > 0` PLD (`top_p == 1.0 && top_k == 0`) |
| `DS41_PREFILL_PAIRED_32K_W1W3` | `1` | on | Paired 32K W1/W3 prefill across two adjacent 16K-class chunks |
| `DS41_PREFILL_W1W3_PIPE` | `0` | opt-in | Pipelined W1/W3 kernel for the joint pass of paired 32K prefill |
| `DS41_PREFILL_28B_UNBLOCKED_C1` | `1` | on | Unblocked cross-chunk C0->C1 Direct-MR Mode-2 W2 pipelining in paired 32K |
| `DS41_PF_SCRATCH` | `1` | on | Typed 4-phase prefill scratch arena aliasing |
| `DS41_HOST_WFET` | `0` | opt-in | ARM64 `FEAT_WFxT` (`WFET`) hardware-timed waits in host polling loops |
| `DS41_TEST_FAULT_SEED` | `0` | test only | Injects a numerical fault |
| `DS41_PREFIX_RESUME_UNSAFE_SHIFT` | `0` | test only | Wrong replay start; validation builds only |
| `DS41_PREFIX_DIGEST` | `0` | test only | Slot state hashes |
| `DS41_PREFILL_DIGEST` | `0` | test only | State hashes per prefill chunk |
| `DS41_PREFILL_SLICE_TEST` | `0` | test only | Checksum or poison at every cut |
| `DS41_PREFILL_SLICE_FORCE` | `0` | test only | Fixed cut mask |
| `DS41_PREFILL_SLICE_LOG` | `0` | test only | One line per sliced chunk |
| `DS41_PROFILED_BUDGET_SWEEP` | `0` | test only | Calibration run |
| `DS41_NVME_KV_VERIFY` | `0` | test only | GPU readback after a restore |
| `DS41_VISION_CACHE_VERIFY` | `0` | test only | Re-encodes cached images |
| `DS41_ALLOW_NO_ENGRAM` | `0` | test only | Starts without Engram data |
| `DS41_ALLOW_SYNTHETIC_VISION_PACK` | `0` | test only | Starts without vision weights |
| `DS41_PROFILE_STEP` | `0` | test only | Step profile |
| `DS41_PROFILE_OPS` | `0` | test only | Kernel profile |
| `DS41_PROFILE_SKEW` | `0` | test only | Rank skew profile |
| `DS41_PROFILE_EXPERTS` | `0` | test only | Expert statistics |
| `DS41_PP_PROFILE` | `0` | test only | Ping-pong profile |
| `DS41_PROFILE_PREFILL` | `0` | test only | Same switch as `DS41_PP_PROFILE` |
| `DS41_DECODE_STAGE_PROF` | `0` | test only | Decode stage profile |
| `DS41_P38A_PROF` | `0` | test only | AllReduce overlap profile |
| `DS41_PREFILL_ROW_SPLIT_FORCE` | `0` | test only | Forces row-split GEMMs |
| `DS41_FORCE_HOST_SLAB` | `0` | test only | Loads weights to host memory |
| `DS41_TRACE_DUMP_PATH` | `0` | test only | Trace capture |
| `DS41_W4_PRUNE_STATS` | `0` | test only | Rank-0 Wave-4 WPR/DualConf provenance counters and summary log |
| `DS41_C1_SPEC_STATS` | `0` | test only | Rank-0 periodic and shutdown C=1 adaptive-depth and PLD telemetry |
<!-- shipped-defaults:end -->

### Correctness, Batch Invariance & Memory Layout

| Variable | Built-in Default | Override / Notes |
| :--- | :--- | :--- |
| `DS41_BATCH_INVARIANT_EXACT` | `1` | `0-ULP` batch-invariant execution (`BINV=1`). Set `0` only for non-BINV experiments. Prefix resume needs `1`: with `0`, short follow-up turns and edited prompts are prefilled cold. |
| `DS41_KV_PACKED_ONLY` | `1` | Native packed FP4 KV pool without duplicate BF16 shadows. Set `0` to allocate BF16 shadows. |
| `DS41_CDFP16_RS` | `0` | Certified CDFP-16 ReduceScatter codec (opt-in `1`; raw FP32 RS is faster on 200G switch). |
| `DS41_W2_DIRECT_MR_CDFP16` | `0` | Piggyback CDFP-16 W2 Direct-MR codec (opt-in `1`). |
| `DS41_PREFILL_SWA_BOUNDARY_AG` | `1` | Default-on (`0` disables) 0-ULP boundary-only SWA KV AllGather for contiguous single-slot encoder CQSP-64 ping-pong microbatches (`67,584 B/rank` vs `1,081,344 B/rank` at 8,192 rows/half: **−93.75%** logical / K4 per-rank data traffic [`3,244,032 B -> 202,752 B`], **−91.67%** physical switchless `ring4` per-rank data traffic [`3,244,032 B -> 270,336 B`] due to the opposite-rank relay hop; cluster-agreed admission, fails closed to stock full SWA KV AG on small, irregular, multi-slot, forked, or non-contiguous layouts). |
| `DS41_EARLY_PUBLISH` | `1` | Sends a first token to the client as soon as it is sampled when the same step still has other prefills or streams to run. Transport only, output is bit-identical. Set `0` to send it at the end of the step. With `DS41_PROFILE_STEP=1`, rank 0 logs the time gained (`EARLY_PUBLISH ahead_ms`). |
| `DS41_SPEC_MEM` | `0` | Persistent NVMe speculative memory (opt-in `1`). |
| `DS41_PREFIX_PARK` | `1` | Prefix KV parking across requests. Set `0` for cold-prefill benchmarks and multi-tenant serving. A checkpoint is reused only under the exactness rule in [running.md](running.md#exactness-rule) (short text continuations with `DS41_PREFIX_MICRO_CONT`, others of at least 1,025 rows per chunk, prompt-end checkpoints for identical prompts); other hits go to prefix resume or a cold prefill. |
| `DS41_GLP_FUSED` | `1` | Set `0` to disable. Acts only with a `--glp` vector whose hook point is `hc_fold_pre_engram` and alpha ≠ 0; otherwise no effect. Bit-exact fused GLP fold at the FFN→next-layer boundary, multi-CTA deferred rsqrt, and BF16-AG attention AllReduce on steered layers. BF16-AG is exact there only because the GLP `o_proj` kernel rounds every input element to BF16 before use; without this flag steered layers keep the FP32 AllReduce. `DS41_GLP_FUSED_FFN=0` / `DS41_GLP_FUSED_AG=0` turn one part off. The effective switches are part of the startup agreement, so all four ranks must use the same values. |
| `DS41_PP_GLP` | `1` | Ping-pong prefill with an active `hc_fold_pre_engram` vector. `0` restores single-batch prefill for steered ranges. No effect without GLP or at alpha 0. Part of the startup agreement. See [glp.md](glp.md) |
| `DS41_PREFIX_RESUME` | `2` | Set `0` to disable. With `DS41_PREFIX_PARK=1` (default): a prompt that shares a long prefix with a parked sequence but diverges before its checkpoints resumes from the parked compressed KV in a new slot and recomputes everything from a replay start before the divergence. `1` replays whole cold-prefill chunks (the replay runs the same chunks as a cold prefill). `2` (experimental) starts later: at least about 5.1K rows before the prompt end, and more when the divergence is earlier or the first chunk must be lengthened to keep the same kernel dispatch class as a cold prefill. The donor stays parked, an exact checkpoint hit always wins, and any request without an eligible plan (or whose admission vote fails on any rank) takes the `0` path. Set it identically on all ranks (checked at startup). |
| `DS41_PREFIX_SHARE` | `1` | Set `0` to disable. A checkpoint hit on a parked conversation runs in a new slot that shares the parked pages (whole pages shared, the partial last page and the checkpoint snapshot copied), so the parked conversation stays available for concurrent requests, side requests and retries. The new slot holds byte for byte what the old consuming adoption left in the parked slot. Resident (zero-copy) finish checkpoints, a full slot table or KV budget fall back to the consuming adoption. Set it identically on all ranks (checked at startup). |
| `DS41_PREFIX_INFLIGHT_SHARE` | `1` | Set `0` to reuse only parked conversations, as before. With `1` a running request is a resume donor too, so agents that start together on one uncached prompt prefix compute it once. A new request whose prefix a running one already holds resumes from it at once. If the other request is still prefilling that prefix, the new one waits (it computes nothing and does not enter the prefill queue) and resumes as soon as the shared part is complete. With `DS41_PREFILL_SRTF=1` the other request's prefill then goes ahead of prompts nobody waits for. If the other request is cancelled, fails or finishes first, the waiting one uses what is left in the cache, waits for another running request, or prefills cold. The rules are those of `DS41_PREFIX_RESUME`, which must be on: same KV, about 5–10K rows recomputed, same `cache_salt` and GLP vector. Applies from 8,192 shared tokens, and only if that is at least 4,096 more than the best parked match. Set it identically on all ranks (checked at startup). |
| `DS41_PREFIX_MICRO_CONT` | `1` | A prompt that adds 1–1,024 tokens to a cached prompt end continues from that checkpoint instead of replaying about 5.1K rows or more. Set `0` for the replay (the default before v0.13.0). The new rows run in the kernel class of the cold chunk that covers them, so the output equals a cold prefill: 78 of 78 runs matched byte for byte on one GPU, and 8 of 8 cached turns gave the cold output on four nodes with GLP (7 of them of this size). The median time to first token of those turns fell from 617 to 318&nbsp;ms. With the default `DS41_PREFIX_CLASS_MIN_M=1025` every text turn of this size qualifies, wherever it starts. A higher minimum refuses turns whose cold final chunk (16,384-row grid) has between 1,025 rows and that minimum, counted to the end of the new or of the cached prompt; with 4,096 about 80% remain. Cached rows from a chunk of up to 1,024 rows also become reusable for longer turns and prefix resume. Image prompts and checkpoints without a known chunk history (for example a short prompt prefilled in a batch) still take a resume or a cold prefill. Needs `DS41_PREFIX_PARK=1`, `DS41_BATCH_INVARIANT_EXACT=1` and the default CED/SP prefill; otherwise it is off (with a warning if you set it to `1`). It works with `DS41_PREFILL_CUBLASLT=1`: chunks of up to 2,048 rows never use `cuBLASLt`, larger cold chunks keep it at full speed. `make test-prefix-micro-cont-cublaslt-gpu` compares both byte for byte on one GPU; run it with the `libcublasLt` you deploy. Set it identically on all ranks (checked at startup). |
| `DS41_PREFIX_CLASS_MIN_M` | `1025` | Minimum chunk rows for a checkpoint continuation or a resume lead-in (`4096` before v0.12.0). A cached turn that adds 1,025 to 4,095 tokens now continues from its checkpoint instead of replaying about 5.1K rows or more. On four nodes with GLP, 22 of 22 cached runs matched a cold prefill. A larger value replays more rows. `0` restores the 4,096-row class; values from 1 to 1024 are raised to 1025. With GLP, `7168` keeps every row of a cached turn on the prefill path of a cold prefill. Set it identically on all ranks (checked at startup). |
| `DS41_PREFIX_DIGEST` | `0` | Debug. `1` prints hashes of the slot state at every prompt end on every rank (`prefix_digest` log lines), also with `DS41_PREFIX_PARK=0`. Compare two boots to tell a prefill difference from a decode difference. Adds tens of milliseconds per prompt; set it identically on all ranks. |
| `DS41_PREFIX_XMODAL` | `1` | Set `0` to prefill image requests cold and leave nothing cached after them, as before. With `1` (and `--vision`) text and image prompts reuse each other's prefix up to the first differing image; see [vision.md](vision.md#prefix-reuse-and-feature-cache). Rank 0 only. |
| `DS41_VISION_CACHE_MIB` | `256` | RAM on rank 0 for encoded image features (10&nbsp;KiB per image token, 1.8–10&nbsp;MiB per image). `0` = off, maximum 4096. |
| `DS41_VISION_CACHE_RESERVE_MIB` | `DS41_MIN_FREE_MIB` + 1024 | The feature cache only uses `MemAvailable` above this. It shrinks to zero under pressure (checked on every insert and every 2&nbsp;s). |
| `DS41_VISION_CACHE_VERIFY` | `0` | Diagnostic: `1` encodes cached images again and compares the bytes (`vision_feature_verify ... match`). |
| `DS41_VISION_ROCE_BCAST` | `0` | Opt-in (`1`): broadcasts Vision BF16 chunk embeddings from rank 0 to workers over the registered Direct-MR RoCE ring (`BCAST_ROOT0_BYTES_1HOP`), keeping positions and monotonic `vision_chunk_seq` on the TCP control FIFO. Bit-identical to TCP (`0`). Local async vision admission and pinned injection-plan staging are gated on the effective negotiated capability in cluster mode so switchless `ring4` (where RoCE broadcast is withheld automatically) stays on the stock local vision path while falling back to TCP. Also falls back to TCP when disabled, when Direct-MR is unavailable at startup agreement, or when a healthy payload exceeds the chunking budget; a sticky ring fault or poisoned mesh fails closed as a coordinated fatal error (never silently retried over TCP). Part of cluster capability and startup agreement; zero effect on text-only prompts. |
| `DS41_SYNC_OVERLAP_AUTOSEED` | `0` | Opt-in (`1`): overlaps `auto_seed_dspark_win` (`K=0`, e.g. `C=48..64`) behind `ev_auto_seed_out_` using pinned slot/position staging so sample return does not stall behind 64-row DSpark window seeding. Keeps all `K=0` SAM/copy/TAGE updates intact; `0-ULP` identical to `0`. |
| `DS41_SYNC_ASYNC_CKPT` | `0` | Opt-in (`1`): overlaps deferred prompt-end `ckpt 0` target-state D2H on a dedicated non-blocking `s_ckpt_` stream (never `s_aux_`) behind Step #1 draft, serializing `d_dspark_win_kv_` via a `stream_` D2D snapshot before `ev_ckpt_ready_` so cache-miss repair cannot race. Joined before any target write, adopt, reset, spill, or publication; `0-ULP` identical to `0`. |
| `DS41_SYNC_BATCH_PREFIX_SAMPLE` | `0` | Opt-in (`1`): batches exact full-prompt prefix-cache hit sampling in a step into a single `CMD_SAMPLE_FROM_HIDDEN_BATCH` with pinned output, one stream sync, per-slot fault masking, and one `allreduce_argmax`. Part of startup agreement when enabled; `0` adds no A8-specific contribution to the startup digest. |
| `DS41_DECODE_BLOCKING_SYNC` | `0` | Opt-in (`1`): creates targeted long decode and DSpark draft host output completion events (`ev_fwd_out_`, `ev_auto_seed_out_`, and `ev_decode_out_blocking_`) with `cudaEventBlockingSync | cudaEventDisableTiming` instead of busy-waiting. Leaves short inter-stream dependency events and default behavior untouched; host-local wait policy only. |
| `DS41_PREFIX_CANCEL_PARK` | `1` | Set `0` to reset the slot of a cancelled request (client stop, disconnect, timeout) as before. With `1` the slot keeps the checkpoints that existed before the request or its own prompt-end checkpoint; without one it parks as a resume-only donor over the prefill chunks it completed, so a retry resumes instead of prefilling cold. Decode-written state is never kept. Rank 0 only. |
| `DS41_PREFIX_CHAIN_MAX` | `4` | Parked slots kept per conversation lineage (slots that share pages: `DS41_PREFIX_SHARE` chains, resume children). When a slot parks, the oldest members of its lineage beyond this are evicted. `0` = no limit. Eviction under KV pressure is lineage-aware: the least recently used conversation goes first. Rank 0 only. |
| `DS41_PREFIX_CKPT_HOST_MIB` | `256` | Host memory for checkpoint snapshots per rank (about 5.4 MB each). Above it, buffers of slots without a valid snapshot are released and least recently used parked lineages are evicted. Minimum 16. Set it identically on all ranks. |
| `DS41_NVME_KV` | `0` | Set `1` to keep idle conversations in a private file on each node's NVMe, so that evicted conversations and planned restarts do not need a cold prefill. **Writes conversations to disk unencrypted**: read [NVMe tier](running.md#nvme-tier-optional) first. Needs `DS41_PREFIX_PARK=1` and `DS41_KV_PACKED_ONLY=1`; must be set on all ranks or none. |
| `DS41_KV_VMM` | `1` | Default-on (`0` rolls back to static `cudaMalloc` allocations): backs the page-indexed compressed KV and packed index pools with CUDA Virtual Memory Management: reserves contiguous VA up to `DS41_KV_TOKENS` at boot (0 physical RAM so CUDA Graphs stay valid), physically maps aligned slabs on demand in cross-rank lockstep above `DS41_MIN_FREE_MIB`, and unmaps cold empty slabs back to Linux. Fails closed if CUDA VMM is unavailable on the device/driver (use `DS41_KV_VMM=0` as the compatibility escape hatch). Measured on four nodes with the full 1M context: about 23.5&nbsp;GiB `MemAvailable` per node at boot instead of about 5.8&nbsp;GiB. Must be set identically on all ranks; the settings below are part of the startup agreement when it is on. |
| `DS41_KV_VMM_SLAB_PAGES` | `2048` | KV pages per mapped slab (`256..8192`, rounded up to a multiple of 64; about 44.5&nbsp;MiB per slab at the default). |
| `DS41_KV_VMM_INIT_SLABS` / `DS41_KV_VMM_MIN_SLABS` | `4` / `4` | Slabs mapped at boot, and the floor kept mapped when shrinking (`1..1024`). |
| `DS41_KV_VMM_HEADROOM_SLABS` | `2` | Mapped slabs kept free ahead of demand (`0..64`). |
| `DS41_KV_VMM_SHRINK_HYSTERESIS` / `DS41_KV_VMM_SHRINK_COOLDOWN_MS` | `4` / `2000` | Extra free slabs needed before unmapping (`0..128`), and the minimum time between shrinks (`0..3600000` ms). |
| `DS41_KV_VMM_PRESSURE_MARGIN_MIB` | `1024` | A rank reports memory pressure when `MemAvailable` falls below `DS41_MIN_FREE_MIB` plus this margin (`128..65536`). |
| `DS41_KV_VMM_ENGRAM_RESERVE_MIB` | `4096` | RAM held back from the Engram hot cache at boot for later KV growth (`0..65536`). |
| `DS41_NVME_KV_DIR` | `~/.cache/ds41-fast-kv` | Directory (created 0700; refused if other users can access it). |
| `DS41_NVME_KV_GIB` / `DS41_NVME_KV_MIN_FREE_GIB` | `32` / `64` | Size cap: file size per rank, reserved at start (about 36M tokens; the least recently used conversations go first), and the space that must stay free beside it. If it does not, the tier turns off on all ranks. |
| `DS41_NVME_KV_DELAY_MS` | `60000` | How long a parked conversation must be unused before it is stored. |
| `DS41_NVME_KV_MIN_TOKENS` / `DS41_NVME_KV_MIN_SAVE` | `8192` / `4096` | Shortest conversation stored, and the fewest prefill rows a restore must save. |
| `DS41_NVME_KV_WRITE_MBPS` / `DS41_NVME_KV_BUSY_WRITE_MBPS` | `1000` / `64` | Write rate per rank while the engine is idle and while it works (shared with the Engram reads; `0` pauses). |
| `DS41_NVME_KV_DEADLINE_MS` / `DS41_NVME_KV_FLUSH_MS` | `2500` / `4000` | A restore is given up after this time (at most 4000: the mesh vote times out at 5 s). Time a clean shutdown may spend storing conversations. |
| `DS41_NVME_KV_TTL_HOURS` | `168` | Stored conversations are erased this long after their last use (7 days). Every restore or cache hit restarts the time. Fractions are allowed; `0` = no limit. Rank 0 decides. |
| `DS41_NVME_KV_VERIFY` | `0` | Set `1` to read restored pages back from the GPU and check them again (validation). |

### Test Hooks

`DS41_TEST_FAULT_SEED=<n>` (unset = off) makes every request with `seed=<n>` hit a [numerical fault](running.md#numerical-faults) after 16 tokens. Use it to test client error handling, never in production.

### Decode Kernel & Pipeline Defaults

| Variable | Built-in Default | Override / Notes |
| :--- | :--- | :--- |
| `DS41_P41B_DENSE` | `2` (`Wide`) | Dense GEMV load mode: `2` = LDG.256 (default), `1` = hinted `cp.async`, `0` = legacy P12 control. |
| `DS41_DSPARK_HEAD_PACKED5` | `1` | Packed5 DSpark LM head. Set `0` to fall back to INT8/BF16 head. |
| `DS41_INLINE_W2_SCALES` | `1` | Inline UE8M0 W2 scale descriptors in decode LPT MoE. Set `0` for legacy offset table. |
| `DS41_C1_W1W3` | `1` | C1 small-M MoE W1/W3 specialization (`M <= 8`). Set `0` to disable. |
| `DS41_C1_W2` | `1` | C1 small-M MoE W2 specialization (`M <= 8`). Set `0` to disable. |
| `DS41_C1_MOE_PDL_REDASYNC` | `1` | Default-on (`0`/`false`/`no`/`off` disables; `1`/`true`/`yes`/`on` requires; unrecognized disables) mid-K2 PDL + per-expert `red.async.release.gpu` overlap between C1 decode MoE W1/W3 and W2 on `s_w2_` (inherits `s_aux_` priority policy under `DS41_GRAPH_NODE_PRIO`; keeps Shared-W2 on `s_aux_`; gracefully falls back to off when defaulted on unsupported CUDA < 12.3 or occupancy < 3 CTAs/SM; folded into startup agreement). |
| `DS41_C1_RDMA_STRIPE` | `0` | Prototype: two boots on four nodes gave identical outputs but no clear gain. `1`: at 4–8 rows (`C=1` decode) the routed-MoE AllReduce goes out in two parts. Columns 0–3839 (FP32 ReduceScatter, BF16 AllGather) leave while W2 still computes the last 1,280, which follow in one FP32 hop and are summed on the GPU. Same order of addition and one rounding, so the result is bit-identical. The attention AllReduce is unchanged. Needs `DS41_C1_MOE_PDL_REDASYNC=1` and its default C1 kernels, the engine refuses to start without them. Same value on all four ranks. |
| `DS41_DSPARK_MOE_M3_PDL` | `1` | Default-on (`0`/`false`/`no`/`off` disables; `1`/`true`/`yes`/`on` enables; unrecognized disables) single-stream Dual-PDL DSpark M3 MoE chain (`M <= 16` default under `DS41_CONC_UNIFY=1`; `M <= 8` when `DS41_DSPARK_MOE_M3_MAX_M=8` or `DS41_CONC_UNIFY=0`; `I_rank == I_shared == 576`; snapshotted at init and folded into startup agreement). |
| `DS41_LMHEAD_PDL` | `1` | Default-on since v0.11.0 (unset, empty, or `1` enables; `0` or malformed disables): Blackwell sm_121a PDL chain for the target LM head (`M <= 16`). Output is `0-ULP` bit-identical. Part of the startup agreement when on. |
| `DS41_LMHEAD_G16` | `1` | Default-on since v0.13.0 (unset, empty or `1` enables, anything else disables), same value on all four ranks (startup agreement). Passes of up to 16 rows screen the target LM head with two 4-bit planes instead of the INT8 table, then score the survivors from BF16: same tokens and score bits at every temperature. In graph decode the ranks exchange one FP32 threshold per row (at most 64 bytes per rank) over the Direct-MR ring first. Logprobs, block verification and grammar masks use the dense head as before. The planes (186.4 MB per rank) are built at startup and the INT8 table (165.9 MB) is not loaded. It comes back the first time a pass has more than 16 rows (`DS41_LMHEAD_G16_MAX_M`) or a draft batch more than 8, which needs another 165.5 MB per rank. Net per rank: +20.9 MB before that, +186.4 MB after it (from the start with `DS41_DSPARK_HEAD_PACKED7=0`). A rank that cannot build the planes does not start. An engine without the LM head shard of a 4-rank cluster keeps the INT8 table, unless `1` is set explicitly: then it does not start. Its kernels always run as a PDL chain, whatever `DS41_LMHEAD_PDL` says. |
| `DS41_LMHEAD_G16_MAX_M` | `0` | Opt-in, needs `DS41_LMHEAD_G16=1`: a number from `17` to `64` raises the row limit of the 4-bit LM head from 16 to that number. Unset, empty, `0` or anything else means 16. A wider pass still reads each 4-bit plane once: every loaded tile of eight vocabulary rows meets two to four tiles of 16 rows of X. Same score bits and ids as the dense BF16 head. The scratch is the one of the INT8 head, so the only extra memory is 960 bytes of thresholds. With `64`, target passes no longer bring the INT8 table back unless they have more than 64 rows. The threshold exchange grows to 4 bytes per row, at most 256 bytes per rank. The limit decides which passes make that exchange, so it is part of the startup agreement when raised: same value on all four ranks. `make test-m64-fast-g16-gpu` compares it with the BF16 head and times it against the INT8 head. Not yet measured. |
| `DS41_LMHEAD_G16_WARPS` | `16` | Warps per CTA of the first scan of `DS41_LMHEAD_G16`: `16`, `24` or `8`, anything else means `16`. Passes of more than 16 rows always use 16. Changes speed only. `make bench-lmhead-g16-gpu` with `--head` and `--hidden` times all three. |
| `DS41_DSPARK_HEAD_G16` | `0` | Opt-in (only `1` turns it on). DSpark multiplies its hidden states by the LM head of the target. With this flag it scans the 93.1 MB 4-bit plane that `DS41_LMHEAD_G16` keeps resident, then replaces the logits of the best 128 tokens per draft row (96 at 9–16 rows, 64 above) by the ones of the INT8 head, bit for bit. All other logits stay 4-bit approximations, and the rollout reads them too, so a draft can differ from the default one. The target checks every draft token, so the output does not depend on it, only the acceptance could. Up to 96 draft rows. The 5-bit draft table (103.4 MB per rank) is not built, and a draft batch of more than 8 rows no longer brings back the raw INT8 table (165.5 MB); a target pass of more than 16 rows still does. Needs `DS41_LMHEAD_G16=1` and `DS41_DSPARK_HEAD_PACKED7=1` (both default); otherwise the init log says why it is not active. Not part of the startup agreement. `make test-dspark-prep-g16-gpu` with `--head` and `--hidden` compares bits, agreement and times; not yet run on a GPU. |
| `DS41_MULTISLOT_SYNC_OPT` | `0` | Opt-in master switch (`1`): enables A1 (`DS41_DSPARK_PROLOGUE_COMMIT_FIX`) alongside default-on A3 (`DS41_KV_BATCH_SNAPSHOT`). Explicit per-feature values (`0` or `1`) override for isolated A/B runs (e.g. `DS41_KV_BATCH_SNAPSHOT=0` disables A3 even when `DS41_MULTISLOT_SYNC_OPT=1`). |
| `DS41_DSPARK_PROLOGUE_COMMIT_FIX` | `0` | Opt-in (`1`): the deferred DSpark window commit of a batch is folded into the captured draft prologue instead of a separate flush. Part of the startup agreement when on. Follows `DS41_MULTISLOT_SYNC_OPT` when unset. |
| `DS41_KV_BATCH_SNAPSHOT` | `1` | Default-on since v0.11.0 (unset, empty, or `1` enables; `0` or malformed disables): speculative KV snapshots of several slots run as one batched kernel instead of per-slot copies (`0-ULP` bit-exact). Snapshotted immutably at runtime init and logged at startup. |
| `DS41_HOST_WFET` | `0` | Opt-in (`1`) ARM64 `FEAT_WFxT` (`WFET`) hardware-timed waits in host polling loops (`DS41_HOST_WFET_MASK`, default `1` = proxy only; `DS41_HOST_WFET_NS`, default `2000`; `DS41_HOST_WFET_SPIN_NS`, default `500000`). Timing only; falls back to spin when `HWCAP2_WFXT` is absent. |
| `DS41_C1_GPU_PIPELINE` | `0` | C1 GPU-resident draft/verify pipeline (opt-in `1`). Off by default: a queued draft blocks the K5→K7 draft promotion, and on the measured TP4 configuration the host-orchestrated path was faster with identical output. |
| `DS41_MHC_SIDE_STREAM` | `1` | Runs the deferred mHC projection (`DS41_MHC_BEHIND_AR=1`, default) on its own CUDA stream during decode, joined by event before the AllReduce epilogue. Same kernel, inputs and buffers, so output is bit-identical. `0` = off (projection runs inside the AllReduce window as before), `1` = attention projection forked after the q path and FFN projection at FFN entry, `2` = attention projection only (FFN stays in the MoE AllReduce window), `3` = attention projection forked at layer entry and FFN projection at FFN entry. Unset or empty means `1`; any other value turns it off, with a warning in the init log (which always prints the effective mode). If the stream or its events cannot be created, init logs a warning and falls back to `0`. Note: when `DS41_MHC_SHARDED=1` (default), `DS41_MHC_SIDE_STREAM=0` still creates and uses the side stream for the sharded attention projection; set `DS41_MHC_SHARDED=0` as well to disable all side-stream mHC work. Prefill keeps the single-stream order (`DS41_MHC_SIDE_STREAM_PREFILL=1` also enables it there, diagnostic only). No collective changes, so it is not part of the startup agreement and ranks may differ. While it is on, the P38A profiler's `mhc_inclusive`/`deferred` under-report (the projection starts before the AllReduce window); profile with `0` to measure the projection. |
| `DS41_MHC_SIDE_STREAM_PRIO` | `high` | Side-stream priority (`s_mhc_`): `low` = least priority, anything else = greatest. Applies to both graph replay (when `DS41_GRAPH_NODE_PRIO=1`, opt-in) and eager decode. |
| `DS41_KV_WRITE_SIDE_STREAM` | `1` | Forks non-SP decode compressed KV source writes (layers 2, 8, 14, 20) onto `s_aux_` ahead of `q_a`/`wkv` and joins by event before compressed-cache consumers and attention-core L2 prefetch. Same kernels, inputs and buffers, so output is bit-identical. Set `0` to keep KV writes on the main stream. |
| `DS41_GRAPH_NODE_PRIO` | `0` | Opt-in (`1`): instantiates decode and draft CUDA graphs with `cudaGraphInstantiateFlagUseNodePriority` and creates the main compute stream (`stream_`) at mid priority between least and greatest, keeping `s_mhc_` and `s_aux_` at greatest priority. Unset, empty, or `0` uses default stream priority and graph instantiation without priority flags; any other value keeps it off with a warning in the init log. |
| `DS41_MHC_SHARDED` | `1` | Rank-sharded attention mHC projection during BINV=1 decode (`M <= 8`, `H = 5120`, `W = 4`): each rank runs 10 contiguous K-splits (30 CTAs, 4× less DRAM) concurrently with Direct-MR QKV (56 CTAs), sharing the 86-CTA wave barrier to append 288 B/row/rank of 3-group FP32 partials onto the q AllGather; a 1-CTA receiver runs Sinkhorn bit-identically (`0-ULP`) to the 40-split kernel. Unset or empty means `1`; `0` rolls back to the unsharded 120-CTA attention mHC projection; any other value turns it off with a warning in the init log. `DS41_MHC_SIDE_STREAM=0` still uses the sharded attention side stream while `DS41_MHC_SHARDED=1` is enabled (set `DS41_MHC_SHARDED=0` to disable sharded attention). Changes the q AllGather wire payload, so it is part of the startup agreement and all four ranks must use the same value. |
| `DS41_L2PF_WINDOWS` | `31` | L2 prefetch in the decode wait windows that `DS41_MHC_SIDE_STREAM` emptied (since v0.7.9). Decimal bit mask: `1` = the Direct-MR q AllGather wait prefetches this layer's wq_b slice, stopping when the gather lands; `2` = the attention AllReduce wait prefetches the router gate (the INT8 screen matrix when `DS41_CERT_INT8_ROUTER=1` applies), then shared_w1 (instead of shared_w1 + shared_w3); `4` = the attention-core prefetch (`DS41_ATTN_WINDOW_L2PF`) uses `evict_normal` instead of `evict_last`; `8` = the MoE AllReduce wait prefetches the next layer's wq_a + wkv slices instead of wq_a + wq_b, but only when bit `1` will prefetch wq_b under that layer's q AllGather (otherwise the wq_b span is kept); `16` = decode with 17 to 32 rows: after the MoE AllReduce lands, a kernel on its own stream goes on prefetching the next layer's wq_a and wq_b from where the wait kernel stopped, until 60&nbsp;µs after the arrival (idea: MiaAI-Lab `fab1e46`). Hints only, so output is bit-identical. Bits 1, 2, 8 and 16 need `DS41_RING_WAIT_L2PF` (default on). `0` restores v0.7.8, `15` is v0.7.9; unset or empty means `31`; any other value is `0` with a warning. The init log always prints the effective mask, whether the wait-kernel prefetch is really armed (`DS41_RING_WAIT_L2PF` and the direct ring), and the attention-core budget. Not part of the startup agreement, since ranks may differ without changing results. |
| `DS41_L2PF_W1_WQB_TAIL` | `0` | `1`: more work for the MoE AllReduce wait at 4–8 decode rows, where wq_a + wkv take about 10&nbsp;µs of an 18–25&nbsp;µs wait. After them the wait kernel goes on with the last 6&nbsp;MiB of this rank's wq_b slice (the q AllGather wait starts at its head). Before layer 1 it takes the Engram `wkv` shard first, then wq_a and wkv. After the last layer it takes the first 5&nbsp;MB of the active LM head plane (the coarse 4-bit plane with the default `DS41_LMHEAD_G16=1`, else INT8). Steps of 1–3 rows and prefill are unchanged. Hints only, so output is bit-identical. On one GB10 a cold layer took 8.0&nbsp;µs less at 5 rows, 9.4 at 6 and 12.1 at 8 (`make test-l2pf-w1-wqb-gpu`); not yet measured on four nodes. Needs `DS41_L2PF_WINDOWS` bits 1 and 8 and `DS41_RING_WAIT_L2PF`; the init log says whether it is active. `DS41_C1_RDMA_STRIPE=1` shortens the same wait and drops the wq_b tail; `DS41_P41A_COMPACT_WAIT=1` drops every third span. Not part of the startup agreement. |
| `DS41_EARLY_WORK` | `15` | Decode work started before the critical path needs it. Decimal bit mask (bits `1` and `2` act on steps of at most 16 rows): `1` = layer 14's Engram projection runs on a side stream during layers 1–13 and its all-gather goes over the host links; `2` = the DSpark window entries of all verify rows are computed right behind the verify pass, while the host accepts, and the commit copies the accepted rows; `4` = while the GPU waits for layer 1's Engram rows, the head of that layer's wkv shard is prefetched into L2; `8` = layer 0's attention weights are prefetched into L2 between the draft and the verify pass. Same kernels and inputs, so output and drafts are bit-identical. Bits 1 and 2 move collectives and are part of the startup agreement: all ranks must use the same value. `0` = off; unset or empty means `15`; any other value is `0` with a warning. Init logs the effective mask. |
| `DS41_DSPARK_PREP_FAST` | `0` | Opt-in (only `1` turns it on), same value on all four ranks (startup agreement when on). Raises the row limit of bit `2` of `DS41_EARLY_WORK` from 16 to 64. Without it, a verify pass of 17 or more rows leaves the window entries of its accepted rows to the next draft, which then reads 27.5 MB of weights (main_proj and three wkv projections) and waits for one more all-gather before the drafter starts: the step of `dspark_prep` from 13–18 to 341–393&nbsp;µs. With it, that work runs behind the verify pass while the host accepts, for all verify rows. Same kernels and inputs, so drafts and output are bit-identical. The gain is at most the time the host spends between the two passes. The first pass of each row count from 17 to 64 captures one more graph. No effect without bit `2`. `make test-dspark-prep-g16-gpu`; not yet run on a GPU. |
| `DS41_ATTN_WINDOW_L2PF` | `1` | Prefetches the first `DS41_ATTN_L2PF_MB` of this layer's wo_a (then wo_b) into L2 on the aux stream while the attention core runs, for decode with at most `DS41_ATTN_L2PF_MAX_M` (default `12`) rows. Default on since v0.7.9; `0` = off. Hints only, bit-identical. |
| `DS41_ATTN_L2PF_MB` / `DS41_ATTN_L2PF_CTAS` / `DS41_ATTN_L2PF_PACE_NS` | `2` / `1` / `128` | Budget of the attention-core prefetch: MiB (clamped to 20; `0` = off), CTAs (1..8) and the sleep after each 128-byte line per thread (0..256 ns; `0` = unpaced). Before v0.7.9: `9` / `2` / `0`. The prefetch runs on the aux stream, which later carries the shared expert's W2, so its nominal duration is capped at 48&nbsp;µs: paced, `ceil(MB·8192 / (CTAS·128)) · PACE_NS`; unpaced, `MB / 200 GB/s`. A larger request is trimmed to fit, and the init log warns. The default is 16.4&nbsp;µs, and the old 9 / 2 / 0 (47&nbsp;µs) fits. |
| `DS41_RING_WAIT_L2PF` | `1` | The AllReduce (and, with `DS41_L2PF_WINDOWS` bit 1, the q AllGather) wait kernel uses its spare warps to prefetch the next weights until the collective lands. `0` = off; on a 4-node A/B against v0.7.8, turning it off made single-stream decode 2.8–6.6% slower. |
| `DS41_ROUTER_SHARED_LDG256` | `1` | Fused router + shared expert LDG.256 kernel (`M <= 8`). Set `0` to disable. |
| `DS41_ROUTER_SORT4` | `1` | Router top-6 selection with integer keys and sorted groups of four (decode, and prefill batches that use the decode router). Bit-identical to the original scan, so ranks may differ. `0` = original scan. |
| `DS41_DECODE_M32_FAST` | `14` | Decimal bit mask that extends kernels tuned for at most 8 or 16 rows to decode steps of up to 32: `1` = 9–32 rows: in the split LPT MoE, an expert with at most eight rows runs the C1 W1/W3 and W2 tiles (`DS41_C1_W1W3` and `DS41_C1_W2` still switch each half); `2` = 9–32 rows: the wide weight loads (`DS41_P41B_DENSE=2`) for the sharded wq_a + wkv, wq_b and wo_a, and the register form of the q/kv norm; `4` = 17–32 rows: programmatic dependent launch for those kernels and FlashAttention (`DS41_DECODE_PDL=0` still turns it off); `8` = 9–32 rows: in the split LPT MoE, W2 overlaps W1/W3 per expert as it does at up to 8 rows (needs `DS41_C1_MOE_PDL_REDASYNC=1` and `DS41_DECODE_PDL=1`; bit `1` then has no effect). Add the bits you want, `0` = the kernels of v0.12.0. Same inputs, accumulation order and collectives. On one GB10 every output byte matched `0` for every bit; `6` saved 0.27 to 1.33 ms per step and bit `8` another 0.58 to 1.15 ms (`make test-m32-fast-gpu`). Bit `1` was mixed or slower there, so it is off by default. Any other value is `0` with a warning. Not part of the startup agreement. |
| `DS41_DECODE_M64_FAST` | `0` | Opt-in: the bits of `DS41_DECODE_M32_FAST` for decode steps of 33 to 64 rows, set separately. `1` = all of them, or an even sum of: `2` = wq_a + wkv (above 32 rows) and wo_a (above 48) read their weights once instead of twice, with the wide loads there and in wq_b, and the register form of the q/kv norm; `4` = programmatic dependent launch for FlashAttention, the top-k row lookup and the q/kv norm, and for wq_a + wkv, wq_b and wo_a when `2` is set too (`DS41_DECODE_PDL=0` turns it off); `8` = the routed MoE takes the path of 13–32 rows: LPT order, W2 overlapping W1/W3 per expert (needs `DS41_C1_MOE_PDL_REDASYNC=1` and `DS41_DECODE_PDL=1`), and the AllReduce in two waves of 2,560 columns instead of four of 1,280. `DS41_DECODE_MOE_LPT=0`, `DS41_LPT_WORMHOLE=0` or a missing two-wave ring leaves the four-wave path in place. Same inputs, accumulation order and order of addition, so every output bit stays the same. Bit `8` changes what goes over the ring and is part of the startup agreement: same value on all four ranks. LPT was switched off above 32 rows because the four-wave path was faster with some expert distributions, so try `6` on its own as well. Any other value is `0` with a warning. `make test-m64-fast-g16-gpu` compares and times it on one GB10. Not yet measured. |
| `DS41_FORCE_PREFILL_FAST` | `0` | Faster scheduling for text chunks of 1 to 1,024 rows (short prompts, batches of them and short cached turns) with `DS41_BATCH_INVARIANT_EXACT=1`. These chunks run the prefill kernels at every row count, and that also turned off scheduling that changes no bits. Decimal bit mask: `1` = all of the following; `2` = the CSA2 indexer of layers 2, 8 and 14 uses the radix kernel with certified page pruning for up to 128 rows, on all 48 SMs (the four-query kernel starts one block per four rows); `4` = the shared expert runs beside the router and the routed W1/W3 (up to 128 rows), routed experts start in longest-first order (4 to 96 rows), and W2 starts to send while it still computes (Wormhole RoCE, up to 192 rows); `8` = the mHC pre-mix uses one block per row and the projection runs behind the AllReduce (up to 128 rows, needs `DS41_MHC_BEHIND_AR=1`); `16` = chunks are split over the four ranks from 256 rows instead of 640. A `DS41_SP_MIN_M` that is set still counts, so `DS41_SP_MIN_M=640` keeps 640 with bit `16`. With bit `16`, chunks with images of 256 to 639 rows are split too and run the prefill kernels, so their output can change. Anything that is not a mask from 0 to 31 is `0` with a warning. Bits `4` and `16` change what goes over the network, so the mask is part of the startup agreement and all four ranks need the same value. Not yet run on a GPU: `make test-micro-ttft-fast-gpu` compares every bit and prints the times. |
| `DS41_ENGRAM_GATE_FAST` | `1` | Engram gate with precomputed `q_weight * k_weight` (only when every product is exact in FP32) and a shorter FP64 reduction in the same tree order. Bit-identical. Adds 80&nbsp;KB per Engram layer. `0` = original kernel. |
| `DS41_LONGCTX_CERT_PRUNE` | `1` | Certified `0-ULP` long-context CSA2 candidate pruning. Set `0` to disable. |
| `DS41_PREFILL_INDEXER_Q8` | `1` | Prefill CSA2 indexer (layers 2, 8, 14) for launches of at least 384 rows. `1` = kernels that score 8 queries per block with 2 key pages in flight, and page certificates that are kept between prefill chunks, so that only new pages are certified (one slot at a time: a chunk of another slot certifies all of its pages). A smaller launch at 32K context or more runs the 4-query kernel and drops the kept certificates, so the next large chunk certifies all pages again. `0` = 4-query kernels, all certificates rebuilt for every call. The top-512 indices are identical, so ranks may differ. v0.13.0 could pick wrong indices with `1` after such a smaller launch: update, or set `0` there. Read at startup; adds 228&nbsp;bytes of memory per 64-entry index page of `max_model_len` (3.6&nbsp;MiB at 1M positions). On one GB10, 20 of 20 comparisons gave the indices of `0`, 1.21 to 1.38 times faster at 32K to 256K (`make test-prefill-indexer-q8-gpu`). |
| `DS41_H16_HOIST_SHARED_W2_A` | `0` | `1` = in 16K and 32K prefill, computes the shared expert's W2 of the first half while the MoE inputs of the second half are still on the network (default until v0.12.0). `0` computes it later, together with the routed W2. Same bits. On four nodes `0` is faster by 1.54% at 32K, 1.52% at 64K and 1.36% at 128K. |
| `DS41_ENGRAM_PRIO_L1` | `2` | L1→L14 Engram NVMe pipeline serialization (`0` = parallel, `1` = submit-pipelined, `2` = strict serialize). |
| `DS41_ENGRAM_READ_RINGS` | `4` | io_uring readers that share one L1 Engram read of at least 4,096 rows in a first (non-lookahead) prefill chunk. `1` = single reader, at most `6`. Local I/O only, output is identical. |
| `DS41_ENGRAM_DRAFT_PREFETCH_FORKS` | `1` | Prefetch Engram L1 rows for chosen fork branches during draft rollout. Set `0` to disable. |
| `DS41_C1_P43D` | `1` | Queued C1 L1 Engram publication path. Set `0` to disable. Takes effect only with a queued draft from `DS41_C1_GPU_PIPELINE=1`. |

### Speculative Tree, Verification & Multi-User Budgeting Defaults

| Variable | Built-in Default | Override / Notes |
| :--- | :--- | :--- |
| `DS41_SPEC_VERIFY_MODE` | `gumbel` | Verification policy: `gumbel` (Shared-Gumbel, default), `token`, `block`, or `c1_block`. |
| `DS41_PB_CERT_BV` | `0` | Progressive-bitplane certified BlockVerify LM head (default OFF; Shared-Gumbel uses `gsample_top8` + `bayes_top16`). |
| `DS41_GSAMPLE_TOP8` | `1` | Shared-Gumbel Top-16+LSE candidate path. Set `0` to disable. |
| `DS41_BAYES_TOP16` | `1` | `< 4 KB` Bayes-optimal Exact-Gumbel Top-16 scorer. Set `0` for analytical fallback. |
| `DS41_HYBRID_TOPRACE` | `0` | Hybrid TopClean∪TopRace wire candidates (opt-in `1`). |
| `DS41_C1_ROUTING_TREE` | `1` | Expert-routing-aware C1 tree planner. Set `0` to disable. |
| `DS41_C1_TREE_MAX_FORKS` | `1` | Max simultaneous C1 dynamic renewal tree fork branches (`0..4`). |
| `DS41_C1_ROUTING_HURDLE_TPS` | `90` | C1 routing tree throughput hurdle in tok/s (or `auto`). |
| `DS41_C1_TREE_COST_V2` | `1` | Default-on (`0` disables): measured v0.8.0 `T(M)` step curve (extended to `M=1..9`), calibrated sibling/continuation costs, and bias-corrected closed-loop renewal hurdle (strictly lossless, `BINV=1` deterministic). |
| `DS41_C1_ADAPT_DEPTH` | `1` | Default-on since v0.11.0 (unset, empty, or `1` enables; `0` or malformed disables): request-local `C=1` two-stage adaptive draft width controller (`K=5..DS41_C1_ADAPT_MAX_K`) using right-censored Kaplan-Meier survival and frozen `TreeCostV2` pricing. Strictly bypassed when `live_request_count != 1`; `TVD=0` and `BINV=1` deterministic; folded into TP4 startup agreement when on. |
| `DS41_C1_ADAPT_MAX_K` | `8` | Maximum `C=1` adaptive draft width (`5..8`, default `8` since v0.11.1). `K=8` is linear-only, gated by `M=9` `TreeCostV2` pricing with a 5% untested promotion gate, and bypasses the 8-row GPU pipeline. Folded into startup agreement when `DS41_C1_ADAPT_DEPTH=1` or `DS41_C1_PLD=1`. |
| `DS41_C1_PLD` | `1` | Default-on since v0.11.0 (unset, empty, or `1` enables; `0` or malformed disables): allocation-free per-request 4-gram suffix ring index (`~640 KiB`, `W=65536`, committed history only) for `C=1` Prompt Lookup Decoding with neural DSpark bypass on economical hits. Strictly `TVD=0` and `BINV=1` under Shared-Gumbel verification; folded into TP4 startup agreement when on. |
| `DS41_C1_PLD_STOCHASTIC` | `1` | Default-on since v0.11.0 (unset, empty, or `1` enables; `0` or malformed disables): enables lossless Shared-Gumbel `T > 0` PLD when `top_p == 1.0 && top_k == 0`. Greedy (`T=0`) PLD remains eligible whenever `DS41_C1_PLD=1`. |
| `DS41_C1_PLD_MIN_MATCH` | `6` | Minimum suffix match length (`4..64`, default `6`) required for a full PLD hit (`partial` hits require `max(min_match + 2, 8)`). |
| `DS41_C1_PLD_MIN_TOKENS` | `3` | Minimum continuation tokens (`1..8`, default `3`) required for a partial PLD hit. |
| `DS41_C1_SPEC_STATS` | `0` | Diagnostic only (`1`): records rank-0 `C=1` adaptive-depth and PLD telemetry (verify `M` and `K` histograms, acceptance rates, PLD hit/miss/bypass counts and lookup latency) and logs `[ds41_c1_spec_stats]` periodically and on shutdown. Keep `0` in production. |
| `DS41_C1_TREE_V2_SIBLING_MS` | `1.78` | Sibling fork marginal cost in ms when `DS41_C1_TREE_COST_V2=1` (`0.50..5.00`). |
| `DS41_C1_TREE_V2_CONT_MS` | `1.89` | Y-continuation marginal cost in ms when `DS41_C1_TREE_COST_V2=1` (`0.50..5.00`). |
| `DS41_C1_TREE_V2_CLOSED_LOOP` | `1` | Enable per-request closed-loop renewal hurdle when `DS41_C1_TREE_COST_V2=1` (`0` uses static `DS41_C1_ROUTING_HURDLE_TPS`). |
| `DS41_C1_TREE_V2_RENEWAL_ALPHA` | `1.00` | Renewal-rate hurdle multiplier when `DS41_C1_TREE_COST_V2=1` (`0.50..1.25`). |
| `DS41_C1_TREE_V2_BIAS_CORRECT` | `1` | Enable causal optimism-ratio bias correction on the closed-loop hurdle (`0`/`1`). |
| `DS41_C1_TREE_V2_BIAS_PRIOR_SPEC` | `0.50` | Neutral-bias Bayesian exposure prior in speculative tokens (`0.05..5.00`). |
| `DS41_C1_TREE_V2_PLANT_ID` | `0` | Opt-in (`1`) online wall-clock EWMA step-time update on pure-primary steps (non-`BINV` only). |
| `DS41_WPR_NO_STALE_PROMO` | `1` | Suppress WPR synthetic insertion of rejected-path tokens absent from DSpark's top-3 (Cases 4/5) while preserving genuine DSpark agreement boosts (Cases 1/2/3). Set `0` to re-enable synthetic promotions. Strictly `TVD=0` under Shared-Gumbel `BINV=1`. |
| `DS41_C1_DUAL_CONF_CUTOFF` | `1` | Default-on (`0` disables): dual-confidence C1 prefix cutoff: stops extending the speculative tree at the first draft depth `j >= 1` where both `C_j = prod_{i=0..j} clamp(conf_i, 0, 1) < DS41_C1_DUAL_CONF_C` and `p1[j] < DS41_C1_DUAL_CONF_P`, keeping depth `0` and limiting primary, sibling, and continuation rows to the surviving depth. Any missing, negative, or non-finite `conf` or `p1` falls back cleanly without cutting. Interaction with `DS41_C1_TREE_MIN_K`: the default floor (`1`) preserves depth `0`; explicit `MIN_K=0` still permits the economic planner to choose `K=0`; explicit floors above the cutoff are reduced to surviving availability. Strictly `TVD=0` under Shared-Gumbel `BINV=1`. |
| `DS41_C1_DUAL_CONF_C` | `0.20` | Cumulative DSpark confidence-product threshold in `[0.0, 1.0]` for `DS41_C1_DUAL_CONF_CUTOFF=1`. |
| `DS41_C1_DUAL_CONF_P` | `0.75` | Current-depth primary posterior threshold in `[0.0, 1.0]` for `DS41_C1_DUAL_CONF_CUTOFF=1`. |
| `DS41_C1_DUAL_CONF_MAX_TEMP` | `0.70` | Optional request-local upper temperature gate in `[0.0, 10.0]` when `DS41_C1_DUAL_CONF_CUTOFF=1`. Default `0.70` applies DualConf only when `0 < temp <= 0.70` (leaving greedy `T=0` unchanged and bypassing `T=1.0` thinking); set `0` for unrestricted activation. Folded into TP4 startup agreement when `DS41_C1_DUAL_CONF_CUTOFF=1` and `> 0`. |
| `DS41_C1_C2T_CALIB` | `0` | Opt-in (`1`) 30-parameter (`120 B`, sub-microsecond CPU, `0` GPU FLOPs) C2T logistic acceptance calibrator for `T > 0` C1 renewal tree planning (`p1`, `p2`, `p3`, and guarded first-continuation damping on the pre-C2T primary-depth proxy). Runs orthogonally after `DS41_C1_DUAL_CONF_CUTOFF` on raw `oco_p1`, leaves greedy `T=0` untouched, preserves `TVD=0` and `BINV=1`, and folds its config and weight digest into TP4 startup agreement when enabled. |
| `DS41_C1_C2T_MAX_TEMP` | `0.70` | Optional request-local upper temperature gate for `DS41_C1_C2T_CALIB=1`. Default `0.70` applies C2T only when `0 < temp <= 0.70` (leaving greedy `T=0` untouched and bypassing `T=1.0`); set `0` or `> 10` to disable the temperature cap. Folded into `C2TCalibratorConfig::digest_u64()` for TP4 startup agreement when `DS41_C1_C2T_CALIB=1`. |
| `DS41_C1_OPT_TREE` | `1` | Default-on since v0.13.0 (`0` disables), single stream at `T = 0` only: chooses the draft depth and the sibling rows together, with the measured `DS41_C1_TREE_COST_V2` step times and a frozen 7-parameter acceptance model. With `0`, the depth is chosen first and a fixed gate may then add one sibling. Output tokens do not change (`TVD=0`, `BINV=1`). Needs `DS41_C1_TREE_COST_V2=1` with its closed loop on; `DS41_C1_TREE_MAX_FORKS` limits the siblings. Drafts that the depth rule verifies to 5 or more tokens, with at least a 40% chance that all are accepted, keep the plan of `0`. On four nodes, before that last rule was added: prose `+2.2%`, code `-0.2%`, structured output `-4.9%` (one boot per setting, all tokens over all decode time). Same value on all four ranks (startup agreement). |
| `DS41_W4_PRUNE_STATS` | `0` | Diagnostic only (`1`): records rank-0 Wave-4 WPR/DualConf provenance counters (candidate-level counts, materialized forks after cap/SAM/row/KV filtering, actual sibling hits, eligible/cut/invalid counts, and `d1..d7` histogram) and logs `[ds41_w4_stats]` periodically and on shutdown. Keep `0` in timing runs for zero hot-path overhead. |
| `DS41_YTREE_FORK_CONT` | `1` | Multi-token Y-Tree fork continuation (`L_fork = 1..3`). Set `0` for `L_fork = 1`. |
| `DS41_DSPARK_INGRAPH_YCONT` | `1` | In-graph Markov continuation for Y-Tree branch 0. Set `0` to disable. |
| `DS41_CONC_UNIFY` | `1` | Default-on (`0` restores legacy v0.9.0 concurrent defaults): unified concurrent-decode `C=2..64` bundle (`0-ULP` / `TVD=0` / `BINV=1`, folded into startup agreement). Sets effective defaults when unset: `DS41_CERT_INT8_MAX_M=96`, `DS41_CERT_INT8_WIDE_FUSED=1`, `DS41_C64_K0_MIN_SLOTS=0`, `DS41_DSPARK_C16_BLK=3`, `DS41_PROFILED_BUDGET=1`, `DS41_PROFILED_BUDGET_MAX_C=64`, `DS41_PROFILED_BUDGET_MAX_M=192`, `DS41_DSPARK_MOE_M3_MAX_M=16`, `DS41_DSPARK_C8_ADAPT_BLK=1`, `DS41_DSPARK_C2_ADAPT_K7=1`. Every knob remains independently overridable. |
| `DS41_CERT_INT8_MAX_M` | `96` | Maximum decode verify batch `M` eligible for certified INT8 LM-head screening (`96` default under `DS41_CONC_UNIFY=1`; `64` when `DS41_CONC_UNIFY=0` or explicitly set to `64`). `0-ULP` identical to BF16 LM head. |
| `DS41_CERT_INT8_WIDE_FUSED` | `1` | Default-on under `DS41_CONC_UNIFY=1` (`0` disables): single-read wide-tile fused `CertINT8` Pass-1 (`M_TILE=48/64/96`), reading `W_int8` once from DRAM without an intermediate `yhat_f32` round-trip. |
| `DS41_C64_K0_MIN_SLOTS` | `0` | `0` = no crossover: neural and copy drafts stay on up to 64 streams, within `DS41_DECODE_MAX_M` verify rows. `17` to `65` = at that many concurrent streams, decode without DSpark (`48` was the default before v0.12.0). Any other value is `0`. Part of the startup agreement. |
| `DS41_C64_COPY_ONLY` | `1` | Acts only with an explicit `DS41_C64_K0_MIN_SLOTS` above `0`. At or above that threshold, a request whose last 16 or more tokens repeat its own earlier text drafts the continuation from that text. The drafts use only the verify rows left free below `DS41_DECODE_MAX_M`, longest match first; DSpark stays off. Applies to greedy and Shared-Gumbel requests, and a step with exact Block/Token requests is unchanged. Needs `DS41_C1_PLD=1` and `DS41_COPY_DRAFT=1`. Outputs do not change. `0` runs every such step without drafts. Set it identically on all ranks (checked at startup). |
| `DS41_PROFILED_BUDGET` | `1` | Default-on under `DS41_CONC_UNIFY=1` (`0` restores PB-B18 / MoE-TETRIS): verify budget from a frozen cost table at `2..DS41_PROFILED_BUDGET_MAX_C` concurrent requests (`64` default; `16` when `DS41_CONC_UNIFY=0`). |
| `DS41_PROFILED_BUDGET_MAX_C` | `64` | Largest concurrency `C` handled by `DS41_PROFILED_BUDGET` (`2..64`; `64` default under `DS41_CONC_UNIFY=1`, `16` when `DS41_CONC_UNIFY=0`). |
| `DS41_PROFILED_BUDGET_MAX_M` | `192` | Largest verify batch the profiled budget may choose (`2..192` default under `DS41_CONC_UNIFY=1`; `2..64` when `DS41_CONC_UNIFY=0`, independent of `DS41_CERT_INT8_MAX_M`). |
| `DS41_PROFILED_BUDGET_TABLE` | unset | Replaces cost-table entries: `C:ms,...;C:...;tail:ms` with `C` in `2,4,8,16` and nine values for `M = 1,8,9,16,17,24,32,48,64`. `tail` is the cost in ms of each verify row above `M=64`, at every `C` (built-in `0.8`). Entries that are not listed keep their built-in values, so `tail:0.7` alone is valid. A malformed string is rejected as a whole and logged. |
| `DS41_DSPARK_C8_ADAPT_BLK` | `1` | Default-on under `DS41_CONC_UNIFY=1` since v0.13.0 (`0` disables), at 8 to 16 concurrent requests: each step drafts one block of 3, 5 or 7 tokens for the whole batch, chosen from the mean recent accepted run of its requests, instead of the fixed `DS41_DSPARK_C16_BLK`. From 8 requests up, history copies may also use up to 8 tokens; the verify budget prices them by how often that request's copies held. Above 16 requests the verify-row budget already limits the draft depth, so the block does not change. |
| `DS41_DSPARK_C2_ADAPT_K7` | `1` | Default-on under `DS41_CONC_UNIFY=1` since v0.13.0 (`0` disables), at 2 to 7 concurrent requests: a request whose recent steps accepted (almost) whole blocks drafts 7 tokens until its acceptance drops. The other requests keep their depth. |
| `DS41_PROFILED_BUDGET_SWEEP` | `0` | Calibration only: cycles the verify batch size and logs each step time on rank 0. |
| `DS41_B18_LEAD_CUTOFF` | `0` | Drafting stops for a request more than this many tokens ahead of a peer with a similar `max_tokens`. `0` = no limit (default since v0.7.9; was `16`). |
| `DS41_B18_STRAGGLER_FLOOR` | `1` | Smallest draft priority of a request ahead of its peers. `1` = equal priority (default since v0.7.9; was `0.02`). |
| `DS41_B18_BUDGET_C4` | `20` | PB-B18 verify row budget anchor at concurrency 4. |
| `DS41_B18_BUDGET_C8` | `24` | PB-B18 verify row budget anchor at concurrency 8. |
| `DS41_B18_CUTOFF_C4` | `0.55` | MoE-TETRIS survival cutoff anchor at concurrency 4. |
| `DS41_B18_CUTOFF_C8` | `0.60` | MoE-TETRIS survival cutoff anchor at concurrency 8. |
| `DS41_B18_CUTOFF_C16` | `0.62` | MoE-TETRIS survival cutoff anchor at concurrency 16. |
| `DS41_MOE_TETRIS_BASE_MS` | `13.5` | MoE-TETRIS fixed step latency floor in milliseconds. |

`DS41_DSPARK_C8_ADAPT_BLK` and `DS41_DSPARK_C2_ADAPT_K7` are independent and must be the same on all four ranks (startup agreement). Both act only on steps planned by `DS41_PROFILED_BUDGET` with shared-Gumbel or greedy verification, so the output does not change (`TVD=0`), and never with exact Block/Token verification under `BINV=1`. Explicit lower limits (`DS41_SPEC_K`, `DS41_DRAFT_MAX`, `DS41_B18_MAX_K_C4/C8/C16`, `DS41_B18_BUDGET_C*`, `DS41_DECODE_MAX_M`) stay in force. The verify budget chooses which drafted rows are verified, but it runs after the draft: a deeper block costs draft time even when its extra rows are dropped. To compare, run the same prompts with `0` and `1` and read `ds_blk`, `ds_body_ms`, `ds_roll_ms` and `out` in the `[ds41_prof]` lines.

### Prefill & CED Defaults

| Variable | Built-in Default | Override / Notes |
| :--- | :--- | :--- |
| `DS41_PREFILL_CHUNK` | `16384` | Maximum prefill superbatch chunk size (automatically clamped to `8192` if `MemAvailable` is tight). |
| `DS41_PREFILL_HYBRID_16K_W1W3` | `1` | Mode-4 hybrid unified-W1W3 + split-W2 prefill schedule for `M >= 8193`. Set `0` to disable. |
| `DS41_CED_P42D_FUSE_SHARED` | `1` | Fused shared-expert reduction in tiled Direct-MR CED W2. Set `0` to disable. |
| `DS41_CED_W2_P24B_MIN_M` | `320` | Minimum CED token count for Direct-MR tiled W2 (`320..INT_MAX`). |
| `DS41_PP_M1_P24B` | `0` | Direct-MR tiled W2 on Mode-1 ping-pong prefill (`M <= 4608`). Set `1` to opt in. |
| `DS41_PP_W1W3_P43A` | `1` | Mix single-tile and multi-tile experts in W1/W3 prefill waves for `4096 <= M <= 32768` by default. Mixing at `3584 <= M < 4096` requires `DS41_PREFILL_MOE_TMA_W1W3=1` and `DS41_W1W3_P24D=1`. These overrides lower the TMA and P24D thresholds to `129` for all eligible prefills. Set `DS41_PP_W1W3_P43A=0` to disable mixing. |
| `DS41_PREFILL_CQSP64_ALL_CHUNKS` | `1` | Enables HalfRegQQ4 CQSP-64 encoder prefill across all eligible chunks (requires prewarmed phys-cache; folded into startup agreement). Set `0` to restrict HalfRegQQ4 to the initial chunk. |
| `DS41_W2_DECOUPLED_TX` | `2` | Default-on Mode `2` (`0` disables, `1` early RX fence, `2` late RX fence before signal) decoupled stream-side W2 Direct-MR TX overlap in prefill (`DS41_P32K_W2_DECOUPLED_TX=0` disables it inside paired 32K only). |
| `DS41_PREFILL_PAIRED_32K_W1W3` | `1` | Default-on (`0` disables) paired 32K W1/W3 prefill across two adjacent 16K-class chunks so the 384 routed experts are read once per pair (cluster-agreed at boot and per step; requires empty prefill queue at admission; ~169 MiB extra scratch per rank). |
| `DS41_PREFILL_W1W3_PIPE` | `0` | Set `1` to run the joint W1/W3 pass of paired 32K prefill with one persistent, pipelined CTA per SM instead of one CTA per tile. Same output bytes, so ranks need not agree. Adds 96 KiB of TMA descriptors per MoE layer. Needs `DS41_PP_W1W3_P43A=1` and row-coded weight scales; otherwise the P24D kernel runs. Check a machine with `make bench-prefill-w1w3-fa-gpu` first. |
| `DS41_PREFILL_28B_UNBLOCKED_C1` | `1` | Default-on (`0`/`false`/`no`/`off` disables; `1`/`true`/`yes`/`on` enables; unrecognized disables) unblocked cross-chunk C0->C1 Direct-MR W2 pipelining inside paired 32K using disjoint quarter-packed slices of `d_sub_out_` (0 extra VRAM; removes 20 per-layer C0->C1 Mode-2 drains; snapshotted at init and folded into startup and step agreement). |
| `DS41_PF_SCRATCH` | `1` | Default-on (`0`/`false`/`no`/`off` disables; `1`/`true`/`yes`/`on` enables; unrecognized disables) typed 4-phase prefill scratch arena aliasing disjoint runtime scratch buffers (~992 MiB/rank saved at 16K; snapshotted and folded into startup agreement). |
| `DS41_PP_FUSE_P43B` | `1` | Fused ping-pong prefill epilogue path. Set `0` to disable. |
| `DS41_PREFILL_MHC_PIPE` | `1` | Read-ahead and FP64-light prefill mHC kernels (P21B). Same output bits. Set `0` for the previous kernels. |
| `DS41_PP_P39E_ROUTER` | `1` | Four-row top-6 router blocks in the packed ping-pong encoder path. Same output bits. Set `0` for one row per block. |
| `DS41_ENGRAM_GATE_PREFILL` | `1` | Faster Engram gate kernel (all but the prestaged decode-graph path). Same output bits. Set `0` for the previous kernel. |
| `DS41_RING_WIDE_COPY` | `2` | Bulk byte AllGather copies: `0` one load in flight per thread, `1` eight, `2` also unpacks each peer as its phase lands. Copies the same bytes, so ranks need not agree. |
| `DS41_W2_P24A_WEIGHT_REUSE` | `1` | Sibling L2 weight reuse in prefill W2. Set `0` to disable. |
| `DS41_W2_ONE_FENCE` | `1` | One GPU-scope memory barrier per ticket release instead of two in the split (16K ping-pong) W2 kernel. Same output bits. `0` = two. |

### Layer-Sliced Prefill (default on since v0.11.0)

A cold prefill chunk of 16,384 tokens takes about 1.1 s, and without slicing no other stream decodes during it. With `DS41_PREFILL_SLICE=1` the chunk can be suspended between encoder layers for a decode step, and then continues with the same kernels, buffers and reductions. Chunk sizes and boundaries never change. With no decoding stream the chunk is not sliced. Rank 0 chooses the cuts and sends them with the command, so only rank 0 reads the scheduling variables. All four ranks must run the same build (checked at startup).

The reserve of committed tokens decides when to cut in deadline mode (`DS41_PREFILL_SLICE=1`, `DS41_PREFILL_SLICE_ADAPTIVE=0`). While a long prompt waits for its first token, the server holds the tokens of each streaming response in a FIFO, releases them evenly, and tells the engine when the first stream would run dry (`ds41_engine_set_stream_slack`). In deadline mode, prefill runs until the decode step that prevents this has to start, and if no reserve runs out there are no cuts.

In adaptive mode (`DS41_PREFILL_SLICE_ADAPTIVE=1`), encoder slices target `clamp(4096 / max(rows, 1), 1, 7)` layers (`1` layer at `2049..16384` rows, `2` at `1366..2048`, `3` at `1025..1365` under the `DS41_PREFILL_SLICE_MIN_ROWS >= 1025` floor), extending across Engram boundaries (`L1` and `L14`, so at the 1-layer target `L0..L1` and `L13..L14` run as 2-layer slices while wider targets extend past `L1`/`L14`, e.g. `L0..L2` at `1200` rows or `L12..L14` at `2048` rows) and interleaving an eligible resident decode step between slices even while a reserve exists (including non-streaming decoders, trading some incoming prompt TTFT for lower resident-stream latency). `DS41_PREFILL_SLICE_GRACE_MS` still applies unless set to `0`. Ping-pong mid-encoder slicing requires `DS41_PREFILL_MHC_P13E=1`, `DS41_PREFILL_MHC_SKIP_H4B=1`, and either `DS41_PREFILL_MHC64=0` or both ping-pong collective strides `< 1024` (with `DS41_PREFILL_MHC64=1`, ping-pong chunks where `max(Ma_sp_stride, Mb_sp_stride) >= 1024` run unsliced).

With `DS41_PREFILL_SRTF=1` (default) and a second long prompt in the queue, adaptive mode cuts at the deadline instead of after every layer, because each extra decode step would delay every waiting prompt. Resident streams then decode more slowly during the queue, but still within the gap target.

When no long prompt is waiting, tokens are sent at once, as without this feature. A finish, a cancel or an error sends all held tokens first. Pacing changes delivery times only: the stop filter, tool calls and finish reasons see the same token sequence. With no active resident decoder (`C=1`), neither mode suspends prefill or allocates slice CUDA events.

| Variable | Built-in Default | Override / Notes |
| :--- | :--- | :--- |
| `DS41_PREFILL_SLICE` | `1` | Default-on (follows `DS41_PREFILL_SLICE_ADAPTIVE=1` when unset; explicit `0` disables both). Slicing also needs a chunk of at least `DS41_PREFILL_SLICE_MIN_ROWS`, `DS41_C1_GPU_PIPELINE=0`, `DS41_PROFILE_STEP=0`, `DS41_PROFILE_OPS=0`, and rank-uniform `h4_b`-skip eligibility on ping-pong chunks; otherwise the chunk runs whole. |
| `DS41_PREFILL_SLICE_ADAPTIVE` | `1` | Default-on (`0` disables adaptive mode; set `DS41_PREFILL_SLICE=1` alongside `0` for deadline mode). Adaptive inverse-chunk-width slicing (target step `clamp(4096 / max(rows, 1), 1, 7)` layers — `1..3` reachable for chunks `>= 1025` rows — extending over Engram boundaries `L1`/`L14` and interleaving resident decode between slices). Implies `DS41_PREFILL_SLICE=1` when `DS41_PREFILL_SLICE` is unset; an explicit `DS41_PREFILL_SLICE=0` disables both. Takes zero suspensions and allocates zero slice events when no resident decoder is active (`C=1`). |
| `DS41_PREFILL_SRTF` | `1` | Order of prompts above 512 tokens that wait for prefill. `1`: the prompt with the fewest tokens left goes first (ties: longer wait, then older request). A prompt that other requests wait for (`DS41_PREFIX_INFLIGHT_SHARE`) goes ahead of those nobody waits for. A prompt passed over for 24 scheduling turns gets the next chunk whatever its length, so none starves. An idle engine keeps pairing 32K chunks of that prompt while others wait, unless a short prompt waits or the 24-turn limit is due. While another prompt of at least `DS41_PREFILL_SLICE_MIN_ROWS` tokens waits, adaptive slicing cuts only as often as `DS41_PREFILL_SLICE_GAP_MS` requires. `0`: round-robin, one chunk each, as before v0.12.0. Chunk sizes and boundaries, and therefore outputs, are the same in both. Set it identically on all ranks (checked at startup). |
| `DS41_PREFILL_SLICE_GAP_MS` | `250` | Target time between two visible tokens of a stream during a long prefill (60..5000). Read by the engine and the server. Higher values cost the new prompt less time. It is a soft target: a slice holds at least one layer, and the decoder layers of a final chunk run as one piece. In deadline mode (`DS41_PREFILL_SLICE_ADAPTIVE=0`), non-streaming requests get a decode step about every 1.1 s. |
| `DS41_PREFILL_SLICE_GRACE_MS` | `1500` | A prompt expected to finish within this many ms of its start is never interrupted (0..5000). The default covers single-chunk cold prompts up to 16,384 tokens (~1.0–1.3 s) without mid-encoder park/unpark overhead, while multi-chunk prompts (`>= 32K`) are sliced smoothly. `0` applies the gap target to every prompt. |
| `DS41_STREAM_PACE` | `1` (follows `DS41_PREFILL_SLICE`) | Default-on (follows `DS41_PREFILL_SLICE` / `DS41_PREFILL_SLICE_ADAPTIVE` when unset). `0` disables pacing in the server. The engine then assumes an empty reserve after every decode step, which costs the new prompt more time. |
| `DS41_PREFILL_SLICE_MIN_ROWS` | `2048` | Smallest chunk that may be sliced (at least 1025). |
| `DS41_PREFILL_SLICE_LOG` | `0` | `1` logs one `[ds41_slice]` line per sliced chunk. |
| `DS41_PREFILL_SLICE_FORCE` | `0` | Tests: fixed cut mask (bit L = suspend before layer L, layers 2..20, `0x1FFFFC` = all), also without decoding streams. |
| `DS41_PREFILL_SLICE_TEST` | `0` | Tests, set on all ranks: `1` verifies that all live state is unchanged after every resume, including the rows that stay in place; `2` parks everything, overwrites the scratch and restores it, which finds state missing from the live set; `3` both. Use `1` and `2` in separate runs: `2` disables the in-place rows that `1` is meant to check. Slow. |
| `DS41_PREFILL_DIGEST` | `0` | Tests, set on all ranks: logs a `[ds41_digest]` checksum of the KV pages, rings and last hidden state after every single-prompt prefill chunk. Slow. |

### Server API

Read by `ds41-serve` on rank 0. Set it in `DS41_ENV`.

| Variable | Built-in Default | Override / Notes |
| :--- | :--- | :--- |
| `DS41_JSON_SCHEMA` | `0` | Opt-in (`1`): enforces `response_format` (`/v1/chat/completions`) and `text.format` (`/v1/responses`) of type `json_schema` or `json_object` during decoding. With `0`, `response_format` is ignored on chat completions and a non-`text` `text.format` is rejected with HTTP `400`. See [running.md](running.md#prompt-format). |

### RoCEv2 Transport

| Variable | Built-in Default | Override / Notes |
| :--- | :--- | :--- |
| `DS41_RDMA_TRAFFIC_CLASS` | `0` | RoCEv2 GRH `traffic_class` (`0..255`) applied to switched RDMA QPs and used as fallback for `sparknet` when `SPARKNET_ROCE_TRAFFIC_CLASS` is unset. Keep `0` on non-PFC fabrics; set `106` for standard RoCEv2 DSCP 26 / ECN / TC3 lossless PFC fabrics. |
| `DS41_RING_RSAG_HELPER_SPIN_MS` | `50` | Active-spin window in milliseconds (`0..5000`, default `50`) for the Direct-MR RSAG helper worker pool before parking on its condition variable. Tunable independently of proxy `DS41_RING_IDLE_SPIN_MS` (also `50` ms default in engine). |

---

## 3. Profiling & Experimental Knobs (Default OFF)

Keep these unset (`0`) in production; enable selectively during profiling or research runs:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DS41_PROFILE_STEP` | `0` | Per-step latency breakdown logging (allocates GPU timestamp buffers when `1`). |
| `DS41_PROFILE_OPS` | `0` | Detailed per-operator timing on rank 0. For paired LPT kernels, `comb` includes W1W3, the shared expert join, W2 and any send-credit wait and signaling. It excludes collective completion. Profiling synchronizes the head and can delay peers. |
| `DS41_PROFILE_SKEW` | `0` | Per-hop RoCE rank-skew sampling. |
| `DS41_DSPARK_K7_PROTECT_MASK` | `1` | Default-on since v0.13.0 (`0` disables), same value on all four ranks (startup agreement). DSpark was trained on blocks of five. In a block of 6 to 8 every slot attends to every noise key, which changes the context of slots 0..4. With `1`, slots 0..4 see draft keys 0..4 only, and slots 5..7 still see the whole block. Blocks of five are not affected. Only draft proposals change, so output tokens stay the same with the default `gumbel` verifier. Offline replay at a fixed `K=7`: `+0.063` accepted drafts per step on thinking (90% CI `0.047..0.079`), `+0.040` on code (`-0.012..0.093`). On four nodes it ran only together with `DS41_DSPARK_C8_ADAPT_BLK` and `DS41_DSPARK_C2_ADAPT_K7`. |
| `DS41_PROFILE_PREFILL` | `0` | Prefill encoder stage times per rank, for the single-chunk ping-pong path and for the paired-32K path (`DS41_PP_PROFILE` is the same switch, the higher level wins). `1` prints one table per L0..L19 range with total, per-layer and share-of-wall times; paired ranges add A1/B1/A2/B2/pair columns. `2` adds one line per layer, `3` a timeline. `WAIT_*` is compute-stream time blocked on a collective or a send credit, `COMM_*` is comm-stream time that overlaps compute and is not part of the wall. `0` creates no events. The report synchronizes both streams after the last layer, so take tok/s from a run without it. |
| `DS41_DSPARK_GUMBEL_1AG` | `0` | Experimental single-AllGather C1 Shared-Gumbel rollout (set identically on all 4 ranks). |
| `DS41_GATE_SEP` | `0` | Separate router gate stream (empirically slower on GB10; kept for A/B only). |
| `DS41_CERT_HI4_LOW_M` | `0` | Decoupled low-M 4-bit certified head plane (empirically slower than INT8 at `M >= 4`). |
| `DS41_CED_P42D_PERSIST_M32` | `0` | Persistent M32 CED W2 mode (empirically slower on GB10 cold prefill). |
| `DS41_ENGRAM_DRAFT_PREFETCH_L14` | unset (auto) | Auto enables L14 draft prefetch for `C1` and disables for `C > 1`; leave unset unless testing. |
