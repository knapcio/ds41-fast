#ifndef DS41_MHC_BEHIND_AR_HPP
#define DS41_MHC_BEHIND_AR_HPP

// ============================================================================
// On-the-Fly FP32 -> 3xBF16 mHC Split + mHC-Behind-AR Overlap
//
// Clean-room host/device policy, bit-exact reference math, and RAII execution
// guards for `ds41-fast` (`BINV=1`, 0-ULP bit-exact, CUDA-Graph safe, 4-rank
// lockstep exact):
//
//   Part 1 (`DS41_MHC_ONTHEFLY_FP32=1`, default ON):
//     Reads raw FP32 `hc_fn` (1.97 MB/sublayer) directly instead of pre-expanded
//     3xBF16 `d_hc_{attn,ffn}_hilo_` (2.95 MB/sublayer) and computes the exact
//     3-term BF16 split `(hi, mid, lo)` in registers:
//       hi  = rne_bf16(w)
//       r1  = w - f32(hi)
//       mid = rne_bf16(r1)
//       lo  = rne_bf16(r1 - f32(mid))
//     - 0-ULP bit-identical to pre-split 3xBF16 (`rt_split_pack_hc_fn_f32_kernel`)
//     - -78.64 MB/step DRAM read reduction across 80 sublayers
//     - -235.93 MB (-225.0 MiB) RAM saved per Spark (skips pre-split allocation)
//
//   Part 2 (`DS41_MHC_BEHIND_AR=1`, default ON):
//     Defers all 80 decode mHC projections (`M = 1..192`) into the single-stream
//     RoCE AllReduce window (RIGHT AFTER Ring `signal_ready` / Wormhole TX waves
//     in flight, and RIGHT BEFORE Ring `wait` + L2PF + fused mHC epilogue):
//       1. Dedicated 512 KiB `d_mhc_split_scratch_` (`128 x 24 x 40 x 4 B = 480 KiB`)
//          (`M > 128` runs in 128-row chunks that reuse it, one after another)
//          + 128 B cache-line-aligned self-resetting `d_mhc_arrive_ctr_`
//          + independent `d_mhc_rsqrt_` (`h4_a`) / `d_mhc_rsqrt_b_` (`h4_b`).
//       2. Splits `attn_precomputed` into `MhcLayerCarryState { attn_input_ready,
//          attn_mhc_coeff_ready }`.
//       3. Respects Engram & segment/exit boundaries (`L0->L1`, `L13->L14`,
//          `L39->final`): projects `h4_a` strictly AFTER Engram mutation.
//       4. `DeferredMhcTask` + `ArOverlapArmGuard` guarantee EXACTLY-ONCE
//          execution across RSAG, 1-hop, PDL (`out_executed=true/false`),
//          Wormhole (low-M & high-M), non-ring fallback, eager, and CUDA Graphs.
//       5. Runs mHC FIRST in the AR window, leaving remaining wait slack for L2PF.
// ============================================================================

#include "ds41_config.h"
#include "ds41_tp_policy.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <utility>

namespace ds41::mhc_behind_ar {

// ============================================================================
// Memory & Bandwidth Accounting Constants (H = 5120, 40 layers = 80 sublayers)
// ============================================================================

// Largest decode batch whose projections are deferred. Separate from the scratch size:
// the split40 launcher walks M in chunks of kMhcSplitScratchMaxM rows on one stream, and
// its kernel resets the arrive counter before it ends, so one scratch serves any M.
inline constexpr int    kMhcBehindArMaxM      = ds41::kMaxVerifyRows;
// Wide sequential-chunk ceiling reusing the single 512 KiB 128-row split scratch (4 x 128 = 512).
inline constexpr int    kMhcBehindArWideMaxM  = 512;
// Rows per split40 launch, and the row capacity of the split scratch.
inline constexpr int    kMhcSplitScratchMaxM  = 128;
inline constexpr int    kMhcMaxWideChunks     = kMhcBehindArWideMaxM / kMhcSplitScratchMaxM; // 4
static_assert(kMhcBehindArWideMaxM == kMhcMaxWideChunks * kMhcSplitScratchMaxM,
              "Wide mHC ceiling must divide evenly into 128-row sequential scratch chunks");

struct MhcChunkPlan {
    int num_chunks = 0;
    int chunk_m0[kMhcMaxWideChunks]{};
    int chunk_mc[kMhcMaxWideChunks]{};
};

// Partition M in [1, kMhcBehindArWideMaxM] into <= 4 sequential chunks of <= 128 rows
// reusing the single 512 KiB d_mhc_split_scratch_ and self-resetting d_mhc_arrive_ctr_.
inline constexpr MhcChunkPlan plan_mhc_split40_chunks(int M) noexcept {
    MhcChunkPlan plan{};
    if (M <= 0 || M > kMhcBehindArWideMaxM) return plan;
    for (int m0 = 0; m0 < M && plan.num_chunks < kMhcMaxWideChunks; m0 += kMhcSplitScratchMaxM) {
        const int rem = M - m0;
        const int mc  = (rem < kMhcSplitScratchMaxM) ? rem : kMhcSplitScratchMaxM;
        plan.chunk_m0[plan.num_chunks] = m0;
        plan.chunk_mc[plan.num_chunks] = mc;
        ++plan.num_chunks;
    }
    return plan;
}
inline constexpr int    kMhcSplitScratchCols  = 24;
inline constexpr int    kMhcSplitScratchK     = 40;
inline constexpr size_t kMhcSplitScratchElems =
    static_cast<size_t>(kMhcSplitScratchMaxM) *
    static_cast<size_t>(kMhcSplitScratchCols) *
    static_cast<size_t>(kMhcSplitScratchK); // 122,880 floats
inline constexpr size_t kMhcSplitScratchMinBytes =
    kMhcSplitScratchElems * sizeof(float); // 491,520 B (480 KiB)
inline constexpr size_t kMhcSplitScratchAllocBytes = 512u * 1024u; // 524,288 B (512 KiB)
inline constexpr size_t kMhcArriveCtrAllocBytes    = 128u;         // 1 cache line (128 B aligned)

inline constexpr size_t kRawFp32HcFnBytesPerSublayer =
    static_cast<size_t>(24) * static_cast<size_t>(ds41::kHcMult) *
    static_cast<size_t>(ds41::kHiddenSize) * sizeof(float); // 1,966,080 B
inline constexpr size_t kPreSplitHiloBytesPerSublayer =
    static_cast<size_t>(24) * static_cast<size_t>(ds41::kHcMult) *
    static_cast<size_t>(ds41::kHiddenSize) * 3u * sizeof(uint16_t); // 2,949,120 B
inline constexpr size_t kNumSublayers40L = static_cast<size_t>(ds41::kNumLayers) * 2u; // 80
inline constexpr size_t kPreSplitHiloBytes40L =
    kPreSplitHiloBytesPerSublayer * kNumSublayers40L; // 235,929,600 B (235.93 MB / 225.0 MiB)
inline constexpr size_t kBandwidthSavedBytesPerStep40L =
    (kPreSplitHiloBytesPerSublayer - kRawFp32HcFnBytesPerSublayer) * kNumSublayers40L; // 78,643,200 B

static_assert(kMhcSplitScratchMinBytes == 491520u, "128*24*40*4 must be 491,520 B");
static_assert(kMhcSplitScratchAllocBytes >= kMhcSplitScratchMinBytes, "512 KiB scratch must cover 128x24x40x4B");
static_assert(kPreSplitHiloBytes40L == 235929600u, "Pre-split 3xBF16 buffer is 235,929,600 B");
static_assert(kBandwidthSavedBytesPerStep40L == 78643200u, "BW savings per step is 78,643,200 B");

// ============================================================================
// Environment Variable Gates (both default ON = 1)
// ============================================================================

inline bool parse_env_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return true;
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

inline bool env_mhc_onthefly_fp32() noexcept {
    return parse_env_default_on("DS41_MHC_ONTHEFLY_FP32");
}

// Single-wave decode only. Boundary layers without a fused consumer
// keep a normal completion dependency. Never infer PDL from M alone.
inline constexpr bool can_overlap_wait_preload(int rows, bool fused_consumer,
                                              bool pdl, bool enabled) noexcept {
    return enabled && fused_consumer && pdl && rows >= 1 && rows <= 8;
}

inline bool env_mhc_behind_ar() noexcept {
    return parse_env_default_on("DS41_MHC_BEHIND_AR");
}

// DS41_MHC_SIDE_STREAM (default 1): issue deferred mHC projections on a
// dedicated stream (DS41_MHC_SIDE_STREAM_PRIO) and turn the AR-window callback into an event
// join. Same kernel, inputs and buffers, so outputs are bit-identical. Only
// the stream changes and no collective is added or reordered, so ranks may
// differ in this flag without affecting results (not in the startup digest,
// like DS41_MHC_BEHIND_AR).
//   unset/empty  same as 1
//   0  off (unchanged single-stream)
//   1  attention projection forked at the attention core (after the q path),
//      FFN projection forked at FFN entry (after the attention epilogue)
//   2  attention as in 1; FFN projection stays in the MoE AR window
//   3  both forked as soon as their inputs are final (attention at layer entry, FFN at FFN entry)
//   anything else  off (fail safe: a malformed value never enables a mode)
// A fork placed before DRAM-light work hides the 1.97 MB read; a fork beside a
// bandwidth-bound GEMV costs that GEMV about 1.97 MB of DRAM time instead.
enum class MhcSideStreamMode : int { kOff = 0, kCoreAndFfn = 1, kCoreOnly = 2, kEntry = 3 };

inline MhcSideStreamMode parse_mhc_side_stream(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return MhcSideStreamMode::kCoreAndFfn;
    if (v[0] < '0' || v[0] > '3' || v[1] != '\0') return MhcSideStreamMode::kOff;
    return static_cast<MhcSideStreamMode>(v[0] - '0');
}

inline MhcSideStreamMode env_mhc_side_stream() noexcept {
    return parse_mhc_side_stream(std::getenv("DS41_MHC_SIDE_STREAM"));
}

// False for a value that `parse_mhc_side_stream` maps to off only because it
// is malformed (e.g. "1 ", "01", "on"); init logs a warning for those.
inline bool mhc_side_stream_value_recognised(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || (v[0] >= '0' && v[0] <= '3' && v[1] == '\0');
}

inline constexpr bool side_stream_attn(MhcSideStreamMode m) noexcept { return m != MhcSideStreamMode::kOff; }
inline constexpr bool side_stream_attn_at_core(MhcSideStreamMode m) noexcept {
    return m == MhcSideStreamMode::kCoreAndFfn || m == MhcSideStreamMode::kCoreOnly;
}
inline constexpr bool side_stream_ffn(MhcSideStreamMode m) noexcept {
    return m == MhcSideStreamMode::kCoreAndFfn || m == MhcSideStreamMode::kEntry;
}

// DS41_TP1_MHC_SIDE (opt-in, only "1"): one node has no AllReduce to hide the projection behind, so it runs on the main
// stream. But the attention core leaves DRAM idle there too. With "1" the projections use the side stream as chosen by
// DS41_MHC_SIDE_STREAM. The consumer of their output joins it (`ensure_ran`), as on every path without a ring.
// Only inside a decode graph segment: elsewhere nothing forks, and the projection would just run later.
inline bool env_tp1_mhc_side() noexcept {
    const char* v = std::getenv("DS41_TP1_MHC_SIDE");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline constexpr bool one_node_side_stream(bool enabled, bool decode_segment, MhcSideStreamMode mode, bool ffn) noexcept {
    return enabled && decode_segment && (ffn ? side_stream_ffn(mode) : side_stream_attn(mode));
}

// The side stream is used only inside decode graph segments (captured or
// eager). Prefill and every other caller keep the single-stream order, which
// left TTFT +7-10 ms on short prompts (M 77-117, eager) in the first TP4 A/B.
// DS41_MHC_SIDE_STREAM_PREFILL=1 (diagnostic only) also allows it there.
inline bool parse_mhc_side_stream_prefill(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// DS41_MHC_SIDE_STREAM_PRIO=low creates the side stream at the least priority;
// anything else (default) at the greatest. With DS41_GRAPH_NODE_PRIO=1 (opt-in),
// decode/draft CUDA graphs are instantiated with
// cudaGraphInstantiateFlagUseNodePriority and `stream_` runs at mid priority so
// side-stream priority takes effect inside graph replay as well as eager decode.
inline bool parse_mhc_side_stream_low_prio(const char* v) noexcept {
    return v != nullptr && std::strcmp(v, "low") == 0;
}

// DS41_GRAPH_NODE_PRIO (default 0 since v0.11.0): when set to 1, instantiate
// decode/draft CUDA graphs with cudaGraphInstantiateFlagUseNodePriority and
// create the main compute stream at mid priority between least and greatest,
// keeping s_mhc_ and s_aux_ at greatest priority (unless
// DS41_MHC_SIDE_STREAM_PRIO=low is set for diagnostics).
// Unset, empty, or 0 uses default stream priority and graph instantiation
// without priority flags.
inline bool parse_graph_node_prio(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    return v[0] == '1' && v[1] == '\0';
}

inline bool env_graph_node_prio() noexcept {
    return parse_graph_node_prio(std::getenv("DS41_GRAPH_NODE_PRIO"));
}

inline bool graph_node_prio_value_recognised(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || ((v[0] == '0' || v[0] == '1') && v[1] == '\0');
}

struct StreamPriorities {
    int main_prio = 0;
    int mhc_prio  = 0;
    int aux_prio  = 0;
};

// CUDA stream priorities use numerically smaller integers for higher priority
// (greatest_prio <= least_prio, e.g. -5 <= 0 on GB10). When node_prio is off,
// main_prio stays 0 (default stream creation). When node_prio is on, main_prio
// sits strictly between greatest and least whenever the device offers >= 3
// levels, while s_aux_ stays at greatest priority and s_mhc_ uses greatest
// priority (or least when DS41_MHC_SIDE_STREAM_PRIO=low).
inline constexpr StreamPriorities resolve_stream_priorities(
    int least_prio, int greatest_prio, bool node_prio, bool mhc_low
) noexcept {
    StreamPriorities p{};
    p.main_prio = node_prio ? ((least_prio + greatest_prio) / 2) : 0;
    p.mhc_prio  = mhc_low ? least_prio : greatest_prio;
    p.aux_prio  = greatest_prio;
    return p;
}

// The paired FP32 path already requires BINV's 40 splits, 1..8 rows and
// fused Sinkhorn. Keep this scheduling experiment opt-in until GPU A/B.
inline constexpr bool use_p41a_split40(int rows, int hidden, bool binv, bool enabled) noexcept {
    return enabled && binv && rows >= 1 && rows <= 8 && hidden == 5120;
}

// Order within each split is block 0 streams 0..3, then block 1 streams
// 0..3. The four consecutive K16 operations within each step stay ordered.
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr int split40_step_offset(int split, int step) noexcept {
    return (step & 3) * 5120 + split * 128 + (step >> 2) * 64;
}

// ============================================================================
// Host Bit-Exact FP32 -> 3xBF16 RNE Split Reference (matches Blackwell cvt.rn)
// ============================================================================

inline uint16_t f32_to_bf16_rne_bits(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    // Preserve NaN payload (quiet NaN)
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    // IEEE-754 Round-to-Nearest-Even from FP32 -> BF16
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline void split_f32_to_3xbf16_bits(float w, uint16_t& hi_out, uint16_t& mid_out, uint16_t& lo_out) noexcept {
    const uint16_t hi = f32_to_bf16_rne_bits(w);
    const float r1 = w - bf16_bits_to_f32(hi);
    const uint16_t mid = f32_to_bf16_rne_bits(r1);
    const float r2 = r1 - bf16_bits_to_f32(mid);
    const uint16_t lo = f32_to_bf16_rne_bits(r2);
    hi_out  = hi;
    mid_out = mid;
    lo_out  = lo;
}

// Canonical XOR-swizzled uint4 index inside pre-split `hc_fn_hilo[H/64, 4, 3, 24, 64]`
// (each uint4 holds 8 BF16s). Matches `rt_split_pack_hc_fn_f32_kernel` 1:1.
inline size_t hilo_swizzled_u4_index(int d_blk, int stream_r, int term, int nr, int c8) noexcept {
    const size_t base_r = (static_cast<size_t>(d_blk) * 4u + static_cast<size_t>(stream_r)) * (3u * 24u * 8u);
    const int swz_c = c8 ^ (nr & 7);
    return base_r + (static_cast<size_t>(term) * 24u + static_cast<size_t>(nr)) * 8u + static_cast<size_t>(swz_c);
}

// ============================================================================
// Split Layer Carry State (Safety Spec #2 & #3)
//   Replaces single `bool attn_precomputed` so Step 3 of Layer L can prepare
//   Layer L+1's Attention input (`d_x_norm_`, `d_act_fp8_`, `d_act_scale_`,
//   and `d_mhc_rsqrt_` for `d_h4_a_`) WITHOUT eagerly running Layer L+1's
//   Attention mHC projection (`d_pre_mix_b_`, `d_hc_post_`, `d_hc_comb_`).
// ============================================================================

struct MhcLayerCarryState {
    bool attn_input_ready       = false; // x_norm / act_fp8 / act_scale (+ d_mhc_rsqrt_ in small-M) ready
    bool attn_mhc_coeff_ready   = false; // d_pre_mix_b_ / d_hc_post_ / d_hc_comb_ (or prefill mix_sp) ready
    bool attn_mhc_sinkhorn_done = false; // Step 3 fused Sinkhorn already populated pm_b/post/comb!
    int  attn_hc_bank           = 0;     // 0 or 1 ping-pong bank for Cyclic-4 d_hc_post_/d_hc_comb_!

    void reset() noexcept {
        attn_input_ready       = false;
        attn_mhc_coeff_ready   = false;
        attn_mhc_sinkhorn_done = false;
        attn_hc_bank           = 0;
    }

    // Safety Spec #3: Engram mutates `d_h4_a_` on layers 1 & 14 -> BOTH input and
    // mHC coefficients MUST be invalidated so `h4_a` is projected strictly AFTER Engram.
    void invalidate_for_engram() noexcept {
        reset();
    }

    static constexpr MhcLayerCarryState none() noexcept {
        return MhcLayerCarryState{false, false};
    }
    static constexpr MhcLayerCarryState fully_precomputed() noexcept {
        return MhcLayerCarryState{true, true};
    }
    static constexpr MhcLayerCarryState input_only_deferred_mhc() noexcept {
        return MhcLayerCarryState{true, false};
    }
};

// ============================================================================
// Pure Eligibility Policy for Deferring mHC Projection Behind RoCE AllReduce
// ============================================================================

struct MhcBehindArPolicyInput {
    bool env_enabled           = true;
    bool force_prefill_kernels = false;
    bool sp_active             = false;
    int  M                     = 0;
    int  M_q                   = 0;
    int  H                     = ds41::kHiddenSize;
    int  world_size            = 1;
    bool ar_overlap_supported  = false;
    bool hc_fn_is_f32          = false;
    bool norm_is_bf16          = false;
    bool has_dedicated_scratch = false;
    bool one_node_side         = false; // see one_node_side_stream(), for the sublayer in question
    int  max_m_override        = 0;     // 0 -> kMhcBehindArMaxM (192); opt-in up to kMhcBehindArWideMaxM (512)
};

inline bool can_defer_mhc_behind_ar(const MhcBehindArPolicyInput& in) noexcept {
    if (!in.env_enabled) return false;
    if (in.force_prefill_kernels || in.sp_active) return false;
    const int eff_max_m = (in.max_m_override > 0)
        ? ((in.max_m_override < kMhcBehindArWideMaxM) ? in.max_m_override : kMhcBehindArWideMaxM)
        : kMhcBehindArMaxM;
    if (in.M <= 0 || in.M > eff_max_m || in.M_q != in.M) return false;
    if ((in.H & 63) != 0 || in.H < 2560) return false;
    const auto policy = ds41::tp::tp_feature_policy(in.world_size);
    if (policy.uses_rdma ? !(policy.mhc_behind_ar && in.ar_overlap_supported) : !in.one_node_side) return false;
    if (!in.hc_fn_is_f32 || !in.norm_is_bf16) return false;
    if (!in.has_dedicated_scratch) return false;
    return true;
}

// ============================================================================
// Exactly-Once Deferred Task & RAII AR-Window Arm Guard (Safety Spec #4)
//   Guarantees:
//     1. The deferred mHC projection runs AT MOST ONCE (idempotent `ran_` latch).
//     2. `ensure_ran(stream)` runs it IMMEDIATELY if no Ring/Wormhole AR window
//        invoked it (e.g. `out_executed=false` -> non-ring fallback, W=1, etc.).
//     3. `ArOverlapArmGuard` ALWAYS clears `set_next_ar_overlap_fn(nullptr)` on
//        scope exit (normal OR error return), preventing dangling stack captures.
// ============================================================================

// Stream/event primitives for the DS41_MHC_SIDE_STREAM fork/join. The runtime
// binds them to CUDA events; host tests bind them to a mock. Each op returns
// false on error so dependency failures suppress dependent launches immediately.
template <typename StreamT>
struct SideStreamOps {
    StreamT side{};
    std::function<bool(StreamT main, StreamT side)> fork{};  // record on main, side waits; false on error
    std::function<bool(StreamT side)> record_join{};          // record after the projection; false on error
    std::function<bool(StreamT consumer)> wait_join{};        // consumer waits for that record; false on error
    bool valid() const noexcept {
        return static_cast<bool>(fork) && static_cast<bool>(record_join) && static_cast<bool>(wait_join);
    }
};

template <typename StreamT>
class DeferredMhcTask {
public:
    DeferredMhcTask() = default;

    void arm(std::function<void(StreamT)> fn) {
        fn_            = std::move(fn);
        armed_         = static_cast<bool>(fn_);
        ran_           = false;
        calls_         = 0;
        side_pending_  = false;
        forked_        = false;
        join_recorded_ = false;
        failed_        = false;
        ops_           = SideStreamOps<StreamT>{};
    }

    // DS41_MHC_SIDE_STREAM: arm for a later `fork_now`. Until then the task
    // behaves exactly like `arm` (a join before the fork runs `fn` inline on
    // the consumer stream, i.e. today's order). Invalid ops fall back to `arm`.
    void arm_side(std::function<void(StreamT)> fn, const SideStreamOps<StreamT>& ops) {
        arm(std::move(fn));
        if (armed_ && ops.valid()) {
            ops_          = ops;
            side_pending_ = true;
        }
    }

    // Issue the projection on the side stream, ordered after all work already
    // on `main`. Suppresses launching `fn_` if the fork dependency fails.
    // Returns true iff the fork and its join-event record succeeded.
    bool fork_now(StreamT main) {
        if (!armed_ || ran_ || failed_ || !side_pending_) return false;
        side_pending_ = false;
        if (!ops_.fork(main, ops_.side)) {
            failed_ = true;
            return false;
        }
        fn_(ops_.side);
        forked_ = true;
        if (!ops_.record_join(ops_.side)) {
            failed_        = true;
            join_recorded_ = false;
            return false;
        }
        join_recorded_ = true;
        return true;
    }

    // Fork immediately (inputs are final now). Returns false iff side-stream
    // fork or join-event record failed (invalid ops fall back cleanly to lazy).
    bool arm_forked(std::function<void(StreamT)> fn, StreamT main, const SideStreamOps<StreamT>& ops) {
        arm_side(std::move(fn), ops);
        if (!side_pending_) return true;
        return fork_now(main);
    }

    bool is_armed() const noexcept { return armed_; }
    bool is_forked() const noexcept { return forked_; }
    bool fork_pending() const noexcept { return armed_ && !ran_ && !failed_ && side_pending_; }
    bool has_run() const noexcept  { return ran_; }
    bool has_failed() const noexcept { return failed_; }
    int  run_count() const noexcept { return calls_; }

    // Error-path safety: a fork must be joined back before stream capture
    // ends. Preserves unjoined state if record_join/wait_join fails.
    bool join_if_forked(StreamT stream) {
        if (!forked_ || ran_) return !failed_;
        return invoke_once(stream);
    }

    // Invoked from inside the AR window (after signal_ready, before wait) OR fallback.
    // Returns false immediately if a fork or join dependency failed, without
    // marking a failed join as consumed.
    bool invoke_once(StreamT stream) {
        if (!armed_ || ran_) return !failed_;
        if (failed_ && !forked_) return false;
        if (forked_) {
            if (!join_recorded_) {
                if (!ops_.record_join(ops_.side)) {
                    failed_ = true;
                    return false;
                }
                join_recorded_ = true;
            }
            if (!ops_.wait_join(stream)) {
                failed_ = true;
                return false;
            }
            ran_ = true;
            ++calls_;
            return !failed_;
        }
        ran_ = true;
        ++calls_;
        side_pending_ = false;
        if (fn_) fn_(stream);
        return true;
    }

    // Must be called strictly BEFORE any consumer reads `d_hc_post_`, `d_hc_comb_`, `d_pre_mix_*`.
    bool ensure_ran(StreamT stream) {
        if (!armed_) return true;
        if (ran_) return !failed_;
        return invoke_once(stream);
    }

    // Returns a lightweight callback suitable for `comm_.set_next_ar_overlap_fn`.
    // Safe only while this `DeferredMhcTask` is alive (enforced by `ArOverlapArmGuard`).
    std::function<bool(StreamT)> make_callback() {
        if (!armed_ || ran_) return nullptr;
        return [this](StreamT s) -> bool { return this->invoke_once(s); };
    }

private:
    std::function<void(StreamT)> fn_{};
    SideStreamOps<StreamT> ops_{};
    bool armed_         = false;
    bool ran_           = false;
    int  calls_         = 0;
    bool side_pending_  = false;
    bool forked_        = false;
    bool join_recorded_ = false;
    bool failed_        = false;
};

template <typename StreamT>
class ArOverlapArmGuard {
public:
    using CallbackFn = std::function<bool(StreamT)>;
    using SetterFn   = std::function<void(CallbackFn)>;

    ArOverlapArmGuard(const SetterFn* setter, CallbackFn cb)
        : setter_(setter), armed_(false) {
        if (setter_ && *setter_ && cb) {
            (*setter_)(std::move(cb));
            armed_ = true;
        }
    }

    ArOverlapArmGuard(const ArOverlapArmGuard&) = delete;
    ArOverlapArmGuard& operator=(const ArOverlapArmGuard&) = delete;

    void disarm() noexcept {
        if (armed_ && setter_ && *setter_) {
            (*setter_)(nullptr);
        }
        armed_ = false;
    }

    ~ArOverlapArmGuard() noexcept {
        disarm();
    }

private:
    const SetterFn* setter_;
    bool armed_;
};

// ============================================================================
// Fused DSpark 4-Stream mHC Mean Tap Capture (0-ULP Bit-Exact)
//
// Fuses L37/L38/L39 DSpark tap capture (`0.25f * (((s0 + s1) + s2) + s3)`) from
// the already-rounded BF16 `h4_out` registers directly inside the preceding
// layer's fused Ring-mHC epilogue, eliminating 3 separate kernel launches and
// 3 full H4 reads (122.9 KB/row) per decode step.
// ============================================================================
struct FusedMhcTapTarget {
    const int32_t* slot_dst     = nullptr; // [M]: >= 0 => also write slot_taps[dst]
    void*          batch_taps   = nullptr; // __nv_bfloat16* [max_tap_rows, num_taps, H] (nullable)
    void*          slot_taps    = nullptr; // __nv_bfloat16* [max_slots, num_taps, H] (nullable)
    int            max_tap_rows = 0;
    int            num_taps     = 0;
    int            tap_idx      = -1;
    bool*          consumed_out = nullptr; // set true ONLY when fused epilogue launched cleanly

    constexpr bool active() const noexcept {
        return tap_idx >= 0 && num_taps > 0 && (batch_taps != nullptr || slot_taps != nullptr);
    }
};

// RAII scope guard guaranteeing one-shot tap capture state is always cleared on
// exit (even on error or fallback to standalone `rt_capture_mhc_mean_tap_kernel`).
class FusedMhcTapArmGuard {
public:
    FusedMhcTapArmGuard(
        const std::function<void(FusedMhcTapTarget)>* setter,
        FusedMhcTapTarget target
    ) noexcept
        : setter_(setter), armed_(false) {
        if (setter_ && *setter_ && target.active()) {
            (*setter_)(target);
            armed_ = true;
        }
    }

    ~FusedMhcTapArmGuard() noexcept {
        if (armed_ && setter_ && *setter_) {
            (*setter_)(FusedMhcTapTarget{});
        }
    }

    FusedMhcTapArmGuard(const FusedMhcTapArmGuard&) = delete;
    FusedMhcTapArmGuard& operator=(const FusedMhcTapArmGuard&) = delete;

private:
    const std::function<void(FusedMhcTapTarget)>* setter_;
    bool armed_;
};

// Pure host reference matching `rt_capture_mhc_mean_tap_kernel` and fused
// `mhc_mean4_bf16_pair` bit-for-bit (0-ULP, IEEE-754 RNE).
inline uint16_t bf16_rne_from_f32_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        // Inf or NaN: preserve sign/exp; quietize NaN payload if non-zero.
        if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounded = u + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

inline float f32_from_bf16_bits(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t mhc_mean4_bf16_bits(uint16_t b0, uint16_t b1, uint16_t b2, uint16_t b3) noexcept {
    const float s0 = f32_from_bf16_bits(b0);
    const float s1 = f32_from_bf16_bits(b1);
    const float s2 = f32_from_bf16_bits(b2);
    const float s3 = f32_from_bf16_bits(b3);
    const float avg = 0.25f * (((s0 + s1) + s2) + s3);
    return bf16_rne_from_f32_bits(avg);
}

} // namespace ds41::mhc_behind_ar

#endif // DS41_MHC_BEHIND_AR_HPP

// Included a second time inside the runtime's anonymous namespace, after
// ds41_mhc_split40.cuh. Use the same device primitives and Sinkhorn as the
// reference kernel without exposing them to unrelated CUDA translation units.
#ifdef DS41_P41A_SPLIT40_IMPL
#undef DS41_P41A_SPLIT40_IMPL

// Reference rt_mhc_project_hilo_tc_split40_kernel<1,true,true> reads
// 1,966,080 B of FP32 weights per sublayer, splits in registers and runs
// eight cp.async commit/wait + CTA barriers. One warp accumulates three
// independent 32-MMA chains. All threads fence, then a CTA barrier, one
// atomicAdd and a final CTA barrier elect the Sinkhorn CTA.
//
// P41A keeps 3 x 40 CTAs. Stage all steps once (8 KiB A + 24 KiB B)
// and give each chain a warp. Three CTA barriers cover input, residuals
// and last-CTA election. Warp zero publishes the same [row, column, split]
// floats with one acq_rel arrival. Both paths reset the counter and run
// dev_mhc_split_sinkhorn_warp16<40,true> once per row: ten ordered sums
// of four, rsqrt/scale/bias, pre/post sigmoids, 4x4 softmax and 20
// Sinkhorn iterations. The next kernel sees the same pre/post/comb buffers.
__global__ __launch_bounds__(128, 2) void rt_mhc_split40_terms_kernel(
    const __nv_bfloat16* __restrict__ h4, const float* __restrict__ weights,
    float* __restrict__ splits, int rows, uint32_t* __restrict__ counter,
    const float* rsqrt_vals, const void* scale, uint32_t scale_dtype,
    const void* bias, uint32_t bias_dtype, float* pre, float* post, float* comb
) {
    constexpr int width = 4 * 5120;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int split = blockIdx.z, col = blockIdx.x * 8;
    __shared__ uint4 a[8][8][8];
    __shared__ uint4 b[3][8][8][8];
    __shared__ float2 residual[2][32];

    const uint64_t ef = dev_evict_first_pol(), el = dev_evict_last_pol();
    // Two warps per A step. Zero pad rows up to 8, and supply zero
    // registers for the unused lower half of each m16n8k16 A fragment.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int step = 2 * i + (tid >> 6);
        const int row = (tid >> 3) & 7, c = tid & 7;
        uint4* dst = &a[step][row][c ^ row];
        if (row < rows) {
            const int off = ds41::mhc_behind_ar::split40_step_offset(split, step);
            dev_cp_async_16b_pol(dst, h4 + row * width + off + 8 * c, el);
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }
    dev_cp_async_commit();

    const int r = tid >> 4, j = tid & 15;
    float4 w[8];
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int off = ds41::mhc_behind_ar::split40_step_offset(split, step);
        w[step] = dev_ld_f4_cg_pol(
            reinterpret_cast<const float4*>(weights + (col + r) * width + off) + j, ef);
    }
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        uint2 hi, mid, lo;
        dev_mhc_split_pair3_f32(w[step].x, w[step].y, hi.x, mid.x, lo.x);
        dev_mhc_split_pair3_f32(w[step].z, w[step].w, hi.y, mid.y, lo.y);
        const int swz = (j >> 1) ^ r;
        reinterpret_cast<uint2*>(&b[0][step][r][swz])[j & 1] = hi;
        reinterpret_cast<uint2*>(&b[1][step][r][swz])[j & 1] = mid;
        reinterpret_cast<uint2*>(&b[2][step][r][swz])[j & 1] = lo;
    }
    dev_cp_async_wait0();
    __syncthreads();

    float x = 0, y = 0;
    if (warp < 3) {
        float pad0 = 0, pad1 = 0;
        const int row = lane & 7;
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int c = (half * 4 + (lane >> 3)) ^ row;
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                dev_ldmatrix_x4(a0, a1, a2, a3, &a[step][row][c]);
                dev_ldmatrix_x4(b0, b1, b2, b3, &b[warp][step][row][c]);
                dev_mma_m16n8k16_bf16(x, y, pad0, pad1, a0, 0, a1, 0, b0, b1);
                dev_mma_m16n8k16_bf16(x, y, pad0, pad1, a2, 0, a3, 0, b2, b3);
            }
        }
        if (warp != 0) residual[warp - 1][lane] = make_float2(x, y);
    }
    __syncthreads();
    int last = 0;
    if (warp == 0) {
        const int row = lane >> 2, c = col + 2 * (lane & 3);
        if (row < rows) {
            const float2 m = residual[0][lane], l = residual[1][lane];
            const int idx = (row * 24 + c) * 40 + split;
            splits[idx] = x + (m.x + l.x);
            splits[idx + 40] = y + (m.y + l.y);
        }
        // Only warp zero stores splits. Order all its stores before the
        // leader's release, and acquire every prior CTA's publication.
        __syncwarp();
        if (lane == 0) {
            uint32_t prev;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev) : "l"(counter) : "memory");
            last = prev + 1u == gridDim.x * gridDim.z;
            if (last) *counter = 0;
        }
    }
    const int run_sinkhorn = __syncthreads_or(last);
    const int row = tid >> 4;
    if (run_sinkhorn && row < rows) {
        dev_mhc_split_sinkhorn_warp16<40, true>(row, lane & 15, splits, rsqrt_vals,
            scale, scale_dtype, bias, bias_dtype, pre, post, comb);
    }
}

inline void launch_p41a_or_paired(
    cudaStream_t stream, bool binv,
    const __nv_bfloat16* h4, const void* weights, float* splits, int rows, int hidden,
    uint32_t* counter, const float* rsqrt_vals, const void* scale, uint32_t scale_dtype,
    const void* bias, uint32_t bias_dtype, float* pre, float* post, float* comb
) {
    static const bool enabled = [] {
        const char* v = std::getenv("DS41_P41A_MHC_TERMS");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (!ds41::mhc_behind_ar::use_p41a_split40(rows, hidden, binv, enabled) || !counter || !rsqrt_vals) {
        rt_mhc_project_hilo_tc_split40_kernel<1, true, true><<<dim3(3, 1, 40), 128, 0, stream>>>(
            h4, weights, splits, rows, hidden, counter, rsqrt_vals,
            scale, scale_dtype, bias, bias_dtype, pre, post, comb);
        return;
    }
    rt_mhc_split40_terms_kernel<<<dim3(3, 1, 40), 128, 0, stream>>>(
        h4, static_cast<const float*>(weights), splits, rows, counter, rsqrt_vals,
        scale, scale_dtype, bias, bias_dtype, pre, post, comb);
}
#endif // DS41_P41A_SPLIT40_IMPL
