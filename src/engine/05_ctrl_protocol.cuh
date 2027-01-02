// src/engine/05_ctrl_protocol.cuh — Rank-0 to worker lockstep control protocol structures
#ifndef DS41_ENGINE_TU
#error "src/engine/05_ctrl_protocol.cuh must only be included from src/ds41_engine.cu"
#endif
// ============================================================================
// Rank-0 <-> Workers Compact Lockstep Control Protocol + Dual-Rail RoCE Mesh
// ============================================================================
constexpr uint32_t kCtrlMagic                  = 0x4453434Du; // "DSCM"
constexpr uint32_t kCtrlHandshakeMagic         = 0x44535357u; // "DSSW" (switched RoCE)
constexpr uint32_t kCtrlHandshakeSparknetMagic = 0x4453534Eu; // "DSSN" (sparknet Direct-MR)
constexpr uint32_t kCtrlHandshakeTp3SwitchedMagic = 0x44535333u; // "DSS3" (three ranks behind a switch)

// The first message between ranks. Ranks that use different links refuse each other here, before any RDMA setup.
constexpr uint32_t kCtrlHandshakeTp3ChainMagic = 0x44534333u; // "DSC3" (1--0--2)
enum class CtrlTransport { Roce, Sparknet, Tp3Switched, Tp3Chain };
constexpr uint32_t ctrl_handshake_magic(CtrlTransport t) noexcept {
    return t == CtrlTransport::Sparknet ? kCtrlHandshakeSparknetMagic
         : t == CtrlTransport::Tp3Chain ? kCtrlHandshakeTp3ChainMagic
         : t == CtrlTransport::Tp3Switched ? kCtrlHandshakeTp3SwitchedMagic : kCtrlHandshakeMagic;
}
static_assert(ctrl_handshake_magic(CtrlTransport::Roce) == kCtrlHandshakeMagic &&
              ctrl_handshake_magic(CtrlTransport::Sparknet) == kCtrlHandshakeSparknetMagic &&
              ctrl_handshake_magic(CtrlTransport::Tp3Switched) == kCtrlHandshakeTp3SwitchedMagic);
constexpr uint32_t kCtrlMeshReadyMagic         = 0x524F4345u; // "ROCE"

enum StepCmdOp : uint32_t {
    CMD_NOP                = 0,
    CMD_FORWARD            = 1,
    CMD_RESET_SLOT         = 2,
    CMD_SHUTDOWN           = 3,
    CMD_DRAFT_DSPARK       = 4,
    CMD_SNAPSHOT_SPEC      = 5,
    CMD_TRUNCATE_SLOT      = 6,
    CMD_CHECKPOINT_SLOT    = 7,
    CMD_ADOPT_PARKED       = 8,
    CMD_EVICT_PARKED       = 9,
    CMD_SAMPLE_FROM_HIDDEN = 10,
    CMD_BLOCK_VERIFY       = 11,
    CMD_PREPARE_FORK       = 12, // Lockstep 1-row COW fork slot prepare (B == 1, M = K + 2)
    CMD_FINISH_FORK        = 13, // Lockstep 1-row fork commit/rollback & COW page release
    CMD_CTRL_TCP_SYNC      = 14, // Strict FIFO ordering / credit-window drain barrier between RDMA & TCP ctrl
    CMD_EVAL_DSPARK_PROBS  = 15, // Exact distributed FP64 r_j(mix_tok) query for causal optimal_alpha
    CMD_TRACE_GATHER_TOP32 = 16, // Opt-in global 4-rank Top-32 + exact LSE gather for DS41TRC2 (OFF by default)
    CMD_DSPARK_FORK_CONT   = 17, // Zero-extra-layer Markov-head Y-Tree fork continuation (B == 1, L_cont in 1..2)
    CMD_VISION_CHUNK       = 18, // v0.7 Native Vision: rank-0 -> workers VL chunk BF16 embeddings over TCP ctrl
    CMD_NVME_KV            = 19, // DS41_NVME_KV: spill a parked slot to / restore it from the local NVMe file
    CMD_PREFILL_RESUME     = 20, // DS41_PREFILL_SLICE: count = chunk generation, flags = remaining cut mask
    CMD_KV_VMM_SYNC              = 21, // DS41_KV_VMM: lockstep slab map (with cross-rank vote) or cold-slab unmap
    CMD_SAMPLE_FROM_HIDDEN_BATCH = 22, // A8 (DS41_SYNC_BATCH_PREFIX_SAMPLE=1): batched exact-prefix hit sampling
    CMD_PROMPT_LOGPROBS          = 23, // Exact chunked distributed FP64 prompt logprobs from last forward hidden states
    CMD_GRAMMAR_MASK             = 24, // count = rows whose token a JSON schema refused, flags = words per mask: draw them again. flags = 0: bring their logits to rank 0
    CMD_VISION_ENCODE            = 25, // DS41_VISION_TP: lockstep 4-rank TP4 ViT + 3x3 aligner image encoding
    CMD_VISION_ENCODE_DP         = 26, // DS41_VISION_DP: each rank encodes whole images of one request (2 to 4 ranks)
    CMD_DRAFT_PART_V2            = 27, // Exact 2-packet fragmentation for oversized CMD_DRAFT_DSPARK (B = 65..128)
    CMD_WIDE_FORWARD             = 28, // DS41_WIDE_VERIFY_MAX_M: lockstep wide speculative target forward (28 + 36*M B)
    CMD_WIDE_FINISH              = 29, // DS41_WIDE_VERIFY_MAX_M: lockstep wide transaction commit/abort (28 + 8*C B)
    CMD_VISION_QUANTUM           = 30, // L5-Rebal (W=2): Rank-1 lazy Vision quantum / whole-image encode / cancel
};
static_assert(static_cast<uint32_t>(CMD_DRAFT_PART_V2) == ds41::ctrl::kDraftPartV2Op,
              "CMD_DRAFT_PART_V2 opcode must match ds41::ctrl::kDraftPartV2Op");

constexpr uint32_t kKvVmmOpGrow          = 1u;
constexpr uint32_t kKvVmmOpShrink        = 2u;
constexpr uint32_t kKvVmmOpProbe         = 3u;
// WireKvVmmCmd::flags bits:
// Bit 0: soft/headroom/evictable growth — every rank enforces its own unloaded lazy Vision reserve.
constexpr uint32_t kKvVmmFlagProtectLazyVision = 1u;
constexpr uint32_t kKvVmmFlagValidMask         = kKvVmmFlagProtectLazyVision;
// Distinct named CMD_EVICT_PARKED flags (single source of truth in ds41::ctrl):
constexpr uint32_t kEvictFlagVmmAck       = ds41::ctrl::kEvictFlagVmmAck;
constexpr uint32_t kEvictFlagVerifiedVote = ds41::ctrl::kEvictFlagVerifiedVote;
constexpr uint32_t kEvictFlagValidMask    = ds41::ctrl::kEvictFlagValidMask;
static_assert((kEvictFlagVmmAck & kEvictFlagVerifiedVote) == 0u);
struct WireKvVmmCmd {
    uint32_t op;         // one of kKvVmmOp*
    uint32_t n_slabs;    // number of int32_t slab IDs following on the wire
    uint32_t tx_id;      // monotonic transaction ID assigned by Rank 0
    uint32_t flags;      // bitmask of kKvVmmFlag*
    uint64_t floor_mib;  // MemAvailable hard floor (MiB) enforced on every rank
};
static_assert(sizeof(WireKvVmmCmd) == 24u && std::is_trivially_copyable<WireKvVmmCmd>::value);

// Payload of CMD_NVME_KV. Spill: no collective follows. Restore: every rank votes. Retain: followed
// by n_supersede WireNvmeKvLive items, the records rank 0 keeps; every other record is dropped and
// erased (expiry, and records that only some ranks still hold).
constexpr uint32_t kNvmeKvSpill = 1u;
constexpr uint32_t kNvmeKvRestore = 2u;
constexpr uint32_t kNvmeKvRetain = 3u;
constexpr uint32_t kNvmeKvMaxSupersede = 4u;
// WireNvmeKvCmd::reserved bit 0: record belongs to stock namespace (0ULL) on a GLP-enabled engine.
constexpr uint32_t kNvmeKvFlagStockNs = 1u;
struct WireNvmeKvCmd {
    uint32_t kind;
    int32_t  slot;
    uint64_t uid;
    uint64_t token_digest;
    int64_t  now_unix; // rank 0 clock: creation or last-use time
    int32_t  len;
    int32_t  ckpt_len;
    int32_t  strict_end;
    int32_t  strict_chunk;
    int32_t  strict_frozen;
    int32_t  relaxed_end;
    uint32_t n_supersede;
    uint32_t reserved;
    uint64_t supersede[kNvmeKvMaxSupersede];
};
static_assert(sizeof(WireNvmeKvCmd) == 96u && std::is_trivially_copyable<WireNvmeKvCmd>::value);
using WireNvmeKvLive = ds41::nvme_kv::Store::Live;
static_assert(sizeof(WireNvmeKvLive) == 16u && std::is_trivially_copyable<WireNvmeKvLive>::value);

// Lockstep CmdForward flag for batched multi-request prefill DSpark SWA-128 seeding.
constexpr uint32_t kFwdFlagSeedPrefillDsparkWin = 32u;
// Lockstep CmdForward flag for batched prefill tail-row-only LM head gather.
constexpr uint32_t kFwdFlagLmHeadSliceTails     = 64u;
// Lockstep CmdForward flag fusing snapshot_spec metadata into CmdForward
// (eliminates 1 serial control broadcast + starts Ranks 1..3 Engram L1 prefetch before snapshot!).
constexpr uint32_t kFwdFlagInlineSnapshotSpec = 128u;
// Lockstep CmdForward flag disabling PB-Cert-BV Stage 1 on SAM/Fork/Token steps.
constexpr uint32_t kFwdFlagDisablePbCert        = 256u;
// Lockstep CmdForward flag fusing WireForkCmd prepare_fork inline into CmdForward!
constexpr uint32_t kFwdFlagInlinePrepareFork  = 512u;
// Lockstep CmdForward flag piggybacking next-chunk Engram lookahead tokens (32K-128K)!
constexpr uint32_t kFwdFlagInlineEngramLookahead = 1024u;
// Lockstep flags piggybacking deferred prior-step truncate_slots (+ optional finish_fork)
// onto the next step's CmdForward or CmdDraftDspark!
constexpr uint32_t kFwdFlagInlineTruncate        = 2048u;
// Bits 12..19 remain reserved (previously used by the removed C1 GPU pipeline).
constexpr uint32_t kFwdFlagReservedC1PipeMask    = 0xffu << 12;
// v0.7 Native Vision: bit 20 marks a vision-bearing
// CMD_FORWARD sent behind CMD_VISION_CHUNK, in order on RDMA or TCP, with matching uint32_t sequence ID.
constexpr uint32_t kFwdFlagHasVisionChunk        = 1u << 20;
// DS41_PREFIX_XMODAL: run this forward as a vision chunk although it carries no image row
// (Ds41Tp4Runtime::set_next_vision_class). Never set together with kFwdFlagHasVisionChunk.
constexpr uint32_t kFwdFlagVisionClass           = 1u << 21;
// DS41_PREFILL_SLICE: a WirePrefillSlice trailer ends the frame. Absent on every unsliced forward.
constexpr uint32_t kFwdFlagPrefillSlice          = 1u << 22;
// DS41_PREFILL_PAIRED_32K_W1W3: a WirePaired32k trailer ends the frame (two 16K-class chunks paired).
constexpr uint32_t kFwdFlagPaired32k             = 1u << 23;
// DS41_ROCE_PREFILL_CTRL: the rows are in the compact form of ds41_prefill_ctrl.hpp. Only on the wire: the
// parser expands the rows and clears the bit.
constexpr uint32_t kFwdFlagCompactPrefill        = 1u << 25;
// DS41_PREFILL_MULTI_PAIR_CMD: the token ids of this pair and of its lookahead come from the run that
// ds41_prefill_pair_run.hpp describes. Only on the wire, like the bit above, and only with kFwdFlagPaired32k.
constexpr uint32_t kFwdFlagPairRun               = 1u << 26;
// DS41_TP2_COLD_SHIELD: a cold_shield::Rows trailer ends the frame. The rank may cut rows off this verify pass, and all
// ranks agree on the live rows behind it (Ds41Tp4Runtime::agree_cold_shield).
constexpr uint32_t kFwdFlagColdShield            = 1u << 28;
// DS41_PREFILL_SHARED: the rows are the chunk of one prompt in a pass over several. The next command brings another one,
// and the first command without the bit is the last chunk and starts the pass.
constexpr uint32_t kFwdFlagSharedPrefill         = 1u << 30;
// DS41_TP2_LAYER_MAJOR: a WireLayerMajor trailer ends the frame. The rows are several prefill chunks that share the
// encoder expert reads (forward_tokens_tp1_layer_major).
constexpr uint32_t kFwdFlagLayerMajor            = 1u << 29;
// Per-request GLP dual-model control: run this forward with GLP OFF (0-ULP stock) on a GLP-loaded engine.
constexpr uint32_t kFwdFlagGlpDisable            = 1u << 27;
// DS41_PREFIX_MICRO_CONT: run this forward (<= 1024 prompt rows of one slot) with the prefill kernels
// of a cold chunk of > 1024 rows (Ds41Tp4Runtime::set_next_force_prefill_class). No trailer.
constexpr uint32_t kFwdFlagForcePrefillClass     = ds41::prefix_resume::kForwardFlagForcePrefillClass;
// It never goes with these: other chunk kinds, batched prefill, decode extras.
constexpr uint32_t kFwdForcePrefillExcludes =
    kFwdFlagHasVisionChunk | kFwdFlagVisionClass | kFwdFlagPrefillSlice | kFwdFlagPaired32k |
    kFwdFlagSeedPrefillDsparkWin | kFwdFlagLmHeadSliceTails | kFwdFlagInlineSnapshotSpec |
    kFwdFlagInlinePrepareFork;
static_assert(kFwdFlagForcePrefillClass == (1u << 24) &&
              (kFwdFlagForcePrefillClass & (kFwdForcePrefillExcludes | kFwdFlagDisablePbCert |
                                            kFwdFlagInlineEngramLookahead | kFwdFlagInlineTruncate |
                                            kFwdFlagReservedC1PipeMask | 31u)) == 0u);
static_assert(((kFwdFlagCompactPrefill | kFwdFlagPairRun | kFwdFlagGlpDisable) &
               (kFwdFlagForcePrefillClass | kFwdForcePrefillExcludes | kFwdFlagDisablePbCert |
                kFwdFlagInlineEngramLookahead | kFwdFlagInlineTruncate | kFwdFlagReservedC1PipeMask | 31u)) == 0u &&
              kFwdFlagCompactPrefill != kFwdFlagPairRun &&
              kFwdFlagGlpDisable != kFwdFlagCompactPrefill &&
              kFwdFlagGlpDisable != kFwdFlagPairRun);
static_assert((kFwdFlagColdShield & (kFwdFlagCompactPrefill | kFwdFlagPairRun | kFwdFlagGlpDisable | kFwdFlagForcePrefillClass |
                                     kFwdForcePrefillExcludes | kFwdFlagDisablePbCert | kFwdFlagInlineEngramLookahead |
                                     kFwdFlagInlineTruncate | kFwdFlagReservedC1PipeMask | 31u)) == 0u);
static_assert((kFwdFlagSharedPrefill & (kFwdFlagColdShield | kFwdFlagCompactPrefill | kFwdFlagPairRun | kFwdFlagGlpDisable |
                                        kFwdFlagForcePrefillClass | kFwdForcePrefillExcludes | kFwdFlagDisablePbCert |
                                        kFwdFlagInlineEngramLookahead | kFwdFlagInlineTruncate |
                                        kFwdFlagReservedC1PipeMask | 31u)) == 0u);
static_assert((kFwdFlagHasVisionChunk & (kFwdFlagVisionClass | kFwdFlagPrefillSlice | kFwdFlagPaired32k)) == 0u &&
              (kFwdFlagVisionClass & (kFwdFlagPrefillSlice | kFwdFlagPaired32k)) == 0u &&
              (kFwdFlagPrefillSlice & kFwdFlagPaired32k) == 0u);
// It goes with the flags of a plain prefill chunk alone.
constexpr uint32_t kFwdLayerMajorAllows = 1u | 2u | 4u | kFwdFlagLayerMajor | kFwdFlagCompactPrefill | kFwdFlagInlineTruncate |
                                          kFwdFlagGlpDisable;
static_assert((kFwdFlagLayerMajor & (kFwdFlagSharedPrefill | kFwdFlagColdShield | kFwdFlagCompactPrefill | kFwdFlagPairRun | kFwdFlagGlpDisable |
                                     kFwdFlagForcePrefillClass | kFwdForcePrefillExcludes | kFwdFlagDisablePbCert |
                                     kFwdFlagInlineEngramLookahead | kFwdFlagInlineTruncate |
                                     kFwdFlagReservedC1PipeMask | 31u)) == 0u);
// This prompt chunk (DS41_PREFILL_EARLY_W13, DS41_PREFILL_FEW_GUESSES, DS41_PREFILL_SEED_BESIDE) or this decode step
// (DS41_TP2_ENGRAM_IN_WAIT on two nodes) belongs to the only request, which only rank 0 knows
// (Ds41Tp4Runtime::tp2_set_lone_request). No trailer.
constexpr uint32_t kFwdFlagLoneRequest = 1u << 31;
static_assert((kFwdFlagLoneRequest & (kFwdLayerMajorAllows | kFwdFlagSharedPrefill | kFwdFlagColdShield | kFwdFlagPairRun |
                                      kFwdFlagForcePrefillClass | kFwdForcePrefillExcludes | kFwdFlagDisablePbCert |
                                      kFwdFlagInlineEngramLookahead | kFwdFlagReservedC1PipeMask | 31u)) == 0u);
constexpr uint32_t kDraftFlagBodyBlk2       = 0x80000000u; // Explicit physical DSpark block=2 (valid only when K <= 2)
constexpr uint32_t kDraftFlagSlotDepth      = 0x40000000u;
constexpr uint32_t kDraftFlagInlineTruncate = 0x20000000u;
// DS41_DSPARK_BLK_BY_CHATS: the step has 8 chats or more, so the drafter may run its short block (predraft_p27d::wide_step_mark).
constexpr uint32_t kDraftFlagWideStep = 0x8000u;
constexpr uint32_t kDraftDepthMask    = 0x7FFFu; // the draft depth K
static_assert((kDraftFlagBodyBlk2 & (kDraftFlagSlotDepth | kDraftFlagInlineTruncate |
                                     kDraftFlagWideStep | kDraftDepthMask | 0x1FFF0000u)) == 0u);

inline constexpr int wire_draft_body_blk_override(uint32_t flags) noexcept {
    return (flags & kDraftFlagBodyBlk2) != 0u ? 2 : 0;
}

inline constexpr bool wire_draft_body_blk_valid(uint32_t flags, uint32_t k) noexcept {
    return (flags & kDraftFlagBodyBlk2) == 0u || (k >= 1u && k <= 2u);
}

struct WireEngramLookaheadHdr {
    int32_t  slot_id    = -1;
    int32_t  pos0       = 0;
    int32_t  next_m     = 0;
    int32_t  next_pp_ma = 0;
    uint32_t next_pp_ab = 0u;
    uint32_t reserved   = 0u;
};

struct WirePrefillSlice {
    uint32_t generation = 0u; // never 0 on the wire
    uint32_t cuts = 0u;       // bit L: suspend before encoder layer L
    bool valid() const noexcept { return generation != 0u && cuts != 0u && ds41::prefill_slice::valid_mask(cuts); }
};
static_assert(sizeof(WirePrefillSlice) == 8);

struct WirePaired32k {
    int32_t chunk0_tokens = 0;
    int32_t chunk1_tokens = 0;
    bool valid(int total_m, int max_chunk1 = ds41::paired_32k::kFullChunkTokens) const noexcept {
        const int cap = std::min(max_chunk1, ds41::paired_32k::kMaxChunk1Tokens);
        const bool tail_ok =
            (chunk1_tokens <= ds41::paired_32k::kFullChunkTokens) ||
            (((chunk1_tokens - ds41::paired_32k::kFullChunkTokens) % ds41::paired_32k::kTailAbsorbAlign) == 0);
        return chunk0_tokens == ds41::paired_32k::kFullChunkTokens &&
               chunk1_tokens >= ds41::paired_32k::kMinSecondChunkTokens &&
               chunk1_tokens <= cap && tail_ok &&
               (chunk0_tokens + chunk1_tokens == total_m);
    }
};
static_assert(sizeof(WirePaired32k) == 8 && std::is_trivially_copyable<WirePaired32k>::value);

struct WireLayerMajor {
    ds41::tp1_lm::Group group{};
    bool valid(int total_m) const noexcept {
        return group.count >= 2 && group.count <= ds41::tp1_lm::kMaxSubchunks && group.chunk_rows > 0 &&
               group.chunk_rows <= ds41::runtime::kMaxPrefillBatch && group.last_rows > 0 &&
               group.last_rows <= group.chunk_rows && group.rows() == total_m;
    }
};
static_assert(sizeof(WireLayerMajor) == 12 && std::is_trivially_copyable<WireLayerMajor>::value);

using ds41::ctrl::kMaxWireForkBranches;
using ds41::ctrl::WireForkCmd;
static_assert(kMaxWireForkBranches == ds41::runtime::Ds41KvPool::kMaxForkBranches);

struct StepCmdHeader {
    uint32_t magic;
    uint32_t op;
    uint32_t count; // M for CMD_FORWARD, slot_id for RESET/CHECKPOINT/ADOPT/EVICT/SAMPLE, B for DSpark/Snapshot/Truncate
    uint32_t flags; // CMD_FORWARD bit 0: has_sp; CMD_DRAFT_DSPARK low 15b: K, bit 15: kDraftFlagWideStep, bit 16: has_sp; CHECKPOINT/ADOPT: ckpt_id
    uint32_t prompt_total_len; // Full prompt length P for prefill CED trapezoid (0 => no crop / decode)
};

struct WireTruncateItem {
    int32_t slot_id;
    int32_t new_len;
    int32_t tap_batch_row;   // >=0 => commit_slot_tap_from_batch; <0 => skip
    int32_t batch_start_row; // >=0 => starting row in verify batch for DSpark 128-SWA window commit
    int32_t base_pos;        // >=0 => starting position for batch_start_row (count = new_len - base_pos)
};

struct WireSampleParams {
    uint64_t seed;
    float    temperature;
    float    top_p;
    int32_t  top_k;
    int32_t  draft_k = 0; // Former tail padding, valid only with kDraftFlagSlotDepth.
};
static_assert(sizeof(WireSampleParams) == 24);

// Bound the single-packet decode command (B <= kMaxActiveRequests = 64) including a deferred truncate
// and finish-fork. Slot IDs span kMaxSlots (128); oversized B = 65..128 drafts fragment via CMD_DRAFT_PART_V2.
constexpr size_t kDecodeTrailerBytes = sizeof(ds41::ctrl::InlineTruncateWireHdr) +
    sizeof(WireForkCmd) + ds41::kMaxActiveRequests * sizeof(WireTruncateItem);
constexpr size_t kDecodeRowBytes = 3 * sizeof(int32_t) + sizeof(WireSampleParams);
static_assert(sizeof(StepCmdHeader) + ds41::kMaxVerifyRows * kDecodeRowBytes +
    sizeof(uint32_t) + ds41::kMaxActiveRequests * 2 * sizeof(int32_t) + sizeof(WireForkCmd) +
    kDecodeTrailerBytes + sizeof(ds41::cold_shield::Rows) <= ds41::ctrl::kRdmaCtrlMaxPayloadBytes);
static_assert(std::is_trivially_copyable<ds41::cold_shield::Rows>::value);
static_assert(sizeof(StepCmdHeader) == ds41::ctrl::kDraftPartV2HdrBytes,
              "StepCmdHeader must stay 20 bytes for CMD_DRAFT_PART_V2 framing");
static_assert(sizeof(StepCmdHeader) + sizeof(uint64_t) + kDecodeTrailerBytes +
    ds41::kMaxActiveRequests * (kDecodeRowBytes + sizeof(ds41::propcal_p19c::DevicePropCalTable5x4) +
        sizeof(ds41::propcal_p19c::DeviceSlotSuffixTable) + sizeof(float) +
        sizeof(ds41::p25b::DeviceSamSoftPriorTable) + sizeof(int32_t)) <=
    ds41::ctrl::kRdmaCtrlMaxPayloadBytes);
static_assert(static_cast<uint32_t>(CMD_WIDE_FORWARD) == 28u &&
              static_cast<uint32_t>(CMD_WIDE_FINISH)  == 29u);
#ifdef DS41_WIDE_VERIFY_HPP
static_assert(static_cast<uint32_t>(CMD_WIDE_FORWARD) == ds41::wide_verify::kCmdWideForward &&
              static_cast<uint32_t>(CMD_WIDE_FINISH)  == ds41::wide_verify::kCmdWideFinish);
static_assert(ds41::wide_verify::wide_forward_wire_bytes(ds41::wide_verify::kWideMaxRows) <=
              ds41::ctrl::kRdmaCtrlMaxPayloadBytes);
static_assert(ds41::wide_verify::wide_finish_wire_bytes(ds41::wide_verify::kWideMaxRuns) <=
              ds41::ctrl::kRdmaCtrlMaxPayloadBytes);
#endif

// Worst-case B = 128 CMD_DRAFT_DSPARK payload (with all optional per-slot tables and
// 128-slot deferred truncate + finish-fork trailer): exact 2-packet CMD_DRAFT_PART_V2 proof.
constexpr size_t kDecodeTrailerBytes128 = sizeof(ds41::ctrl::InlineTruncateWireHdr) +
    sizeof(WireForkCmd) + ds41::kMaxSlots * sizeof(WireTruncateItem);
constexpr size_t kDraftV2MaxBodyBytes = sizeof(uint64_t) + kDecodeTrailerBytes128 +
    ds41::kMaxSlots * (kDecodeRowBytes + sizeof(ds41::propcal_p19c::DevicePropCalTable5x4) +
        sizeof(ds41::propcal_p19c::DeviceSlotSuffixTable) + sizeof(float) +
        sizeof(ds41::p25b::DeviceSamSoftPriorTable) + sizeof(int32_t));
static_assert(kDraftV2MaxBodyBytes <= ds41::ctrl::kDraftPartV2MaxBodyBytes,
              "Worst-case B=128 CMD_DRAFT_DSPARK SoA body must fit inside kDraftPartV2MaxBodyBytes");
static_assert(sizeof(StepCmdHeader) + ds41::ctrl::kDraftPartV2ExtBytes +
                  ds41::ctrl::kDraftPartV2SplitBytes <= ds41::ctrl::kRdmaCtrlMaxPayloadBytes,
              "CMD_DRAFT_PART_V2 part 0 must fit inside one 320 KiB RDMA ctrl slot");
static_assert(sizeof(StepCmdHeader) + ds41::ctrl::kDraftPartV2ExtBytes +
                  (kDraftV2MaxBodyBytes - ds41::ctrl::kDraftPartV2SplitBytes) <= ds41::ctrl::kRdmaCtrlMaxPayloadBytes,
              "CMD_DRAFT_PART_V2 part 1 must fit inside one 320 KiB RDMA ctrl slot");

struct WireDsparkForkContCmd {
    WireSampleParams sp{};
    int32_t          base_pos   = 0;
    int32_t          alt_tok    = -1;
    int32_t          fork_depth = -1;
    int32_t          num_cont   = 0;
};
static_assert(std::is_trivially_copyable<WireDsparkForkContCmd>::value, "WireDsparkForkContCmd must be POD");

struct HandshakePacket {
    uint32_t magic;
    uint32_t rank;
    uint32_t world_size;
    uint32_t num_bound_layers;
};
static_assert(sizeof(HandshakePacket) == 16u, "HandshakePacket must stay 16 bytes for mixed-version fail-closed checks");

enum class WorkerPollStatus {
    Timeout,
    CmdForward,
    CmdResetSlot,
    CmdDraftDspark,
    CmdSnapshotSpec,
    CmdTruncateSlot,
    CmdCheckpointSlot,
    CmdAdoptParked,
    CmdEvictParked,
    CmdSampleFromHidden,
    CmdSampleFromHiddenBatch,
    CmdBlockVerify,
    CmdEvalDsparkProbs,
    CmdVisionChunk,
    CmdVisionEncode,
    CmdVisionEncodeDp,
    CmdVisionQuantum,
    CmdPrefillResume,
    CmdTraceGatherTop32,
    CmdDsparkForkCont,
    CmdPrepareFork,
    CmdFinishFork,
    CmdNvmeKv,
    CmdKvVmmSync,
    CmdPromptLogprobs,
    CmdGrammarMask,
    CmdWideForward,
    CmdWideFinish,
    CmdShutdown,
    Error,
};

