#pragma once
// ============================================================================
// include/ds41_prefill_w2_l2reuse_plan.hpp — Blackwell sm_121a Prefill W2 Planner
//   Host+Device Env Controls, Direct-MR L2 Persisting Window Planner,
//   0-ULP Fused Shared-W2 Eligibility Guard, and 1-Band-Ahead Early TX Reserve
//   Schedule Verifier
//
// 100% host+device C++17 (zero CUDA-only dependencies) so `test-host` verifies
// every policy guard, L2 partition clamp, fused-shared check, and 3-slot ring
// schedule bijection under `-Wall -Wextra -Werror`.
// ============================================================================

#include "ds41_config.h"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_tp2_compact_slot.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace ds41 {
namespace prefill_p24a {

// Hardware-tuned default persisting L2 cap on GB10 (24 MiB L2, 18 MiB hw max):
// 13 MiB protects d_moe_out_band_ (13.75 MiB @ Mb=7040, 18.25 MiB @ Ma=9344)
// while ALWAYS leaving >= 11 MiB of non-persisting L2 for sibling act_fp8 reuse,
// W2 streaming, ticket_band, and concurrent Direct-MR RDMA comm!
// (Silicon-verified on spark-01: 11-15 MiB flat optimal; >=17 MiB hits L2 cliff.)
inline constexpr int kDefaultP24aL2PinMb     = 13;
inline constexpr int kMaxP24aL2PinMb         = 18;
inline constexpr int kP24aFusedSharedK       = 576; // TP4 sharded shared_w2 K = kMoeInterPerRank
inline constexpr uint32_t kP24aRingSlots     = 3u;  // Matches ds41::comm::kGpuDirectRingSlots
inline constexpr uint32_t kP24aRingSlotLimit = 8u;  // Upper bound compatible with WH-1 DS41_RING_SLOTS=3..8

// ============================================================================
// Environment Controls (independent kill switches for every P24A component!)
// ============================================================================

// Master gate for prefill W2 kernel (default ON = 1; 0 reverts to P16B).
inline bool env_w2_p24a_enabled() noexcept {
    const char* v = std::getenv("DS41_W2_P24A");
    if (!v || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

// Direct-MR-compatible Persisting L2 cap in MiB (default 13; 0 disables L2Pin).
inline int env_w2_p24a_l2pin_mb() noexcept {
    const char* v = std::getenv("DS41_W2_P24A_L2PIN_MB");
    if (!v || v[0] == '\0') return kDefaultP24aL2PinMb;
    const int parsed = std::atoi(v);
    if (parsed <= 0) return 0;
    return (parsed > kMaxP24aL2PinMb) ? kMaxP24aL2PinMb : parsed;
}

// 0-ULP Fused shared_w2 persistent prefix inside W2 (default ON = 1; deletes
// 200 tiny banded shared_w2(B) launches/20L!).
inline bool env_w2_p24a_fused_shared() noexcept {
    const char* v = std::getenv("DS41_W2_P24A_FUSED_SHARED");
    if (!v || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

// One GPU-scope barrier per P24A ticket release instead of two (split W2).
// Same bits, so ranks may differ. Default on.
inline bool env_w2_one_fence() noexcept {
    const char* v = std::getenv("DS41_W2_ONE_FENCE");
    return !v || !*v || std::atoi(v) != 0;
}

// 1-band-ahead Direct-MR TX slot reservation (`seq_offset=2`, default OFF = 0
// after live 4-Spark C16 SingleBatch deadlock in task-10240; opt-in via =1).
inline bool env_w2_p24a_early_reserve() noexcept {
    const char* v = std::getenv("DS41_W2_P24A_EARLY_RESERVE");
    if (!v || v[0] == '\0') return false;
    return std::atoi(v) != 0;
}

// FlashOverlap Decoupled W2 TX mode (opt-in default OFF = 0):
//   0 = OFF (stock coupled comm_stream_ path)
//   1 = Early RX reuse fence (wait RX retirement -> reserve TX -> W2 -> signal)
//   2 = Late RX reuse fence  (reserve TX -> W2 -> wait RX retirement -> signal;
//       overlaps TX credit + W2 GEMM with previous slot's RX reduction!)
//   Moves W2 Direct-MR `reserve_tx` + `signal_tx` onto `stream_` with explicit
//   per-band sequence handoff (`w2_decoupled_seq[band_slot]`) and RX-reuse event
//   fencing (`sp_w2_tx_ev_[band_slot]`), keeping `comm_stream_` dedicated purely
//   to `wait_reduce` so neither `signal_tx` nor `reserve_tx` suffers head-of-line
//   blocking behind `wait_reduce` or cross-stream ping-pong.
//   0-ULP identical wire bytes & reduction order on both K4 and switchless ring4.
inline constexpr int kDefaultW2DecoupledTxMode = 2;

inline constexpr int parse_w2_decoupled_tx_mode(
    const char* v, int default_mode = kDefaultW2DecoupledTxMode
) noexcept {
    return ds41::parse_mode_012_with_default(v, default_mode);
}

inline int env_w2_decoupled_tx_mode() noexcept {
    return parse_w2_decoupled_tx_mode(std::getenv("DS41_W2_DECOUPLED_TX"));
}

inline bool env_w2_decoupled_tx() noexcept {
    return env_w2_decoupled_tx_mode() != 0;
}

// Fail-closed 4-rank startup digest fold for effective DS41_W2_DECOUPLED_TX mode
// (normalized to 0 / 1 / 2) using bytewise FNV-1a with a domain tag so mixed
// decoupled-mode ranks are rejected at cluster startup before any forward pass.
inline constexpr uint64_t fold_w2_decoupled_tx_startup_digest(
    uint64_t h,
    int decoupled_mode
) noexcept {
    const uint32_t eff_mode = (decoupled_mode <= 0) ? 0u : ((decoupled_mode >= 2) ? 2u : 1u);
    const uint64_t tag = (0x464F5732ULL << 32) | static_cast<uint64_t>(eff_mode);
    for (unsigned i = 0u; i < 8u; ++i) {
        h ^= (tag >> (i * 8u)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

// FlashOverlap Decoupled W2 TX extension for unified W2 paths:
//   - Mode 1 (`kAttnPingPongUnifiedMoe`, 7K..8K, 10 bands x 20 layers)
//   - SingleBatch & Cyclic-4 CED (`4K` and `L20..L35` tail, 5 bands x 16..20 layers)
// Default ON (=1) since v0.18.0 (`=0` disables). When enabled alongside
// DS41_W2_DECOUPLED_TX={1,2}, moves Direct-MR `reserve_tx` + `signal_tx_decoupled`
// onto `stream_` and keeps `comm_stream_` dedicated to `ring4_paired_forward` +
// `wait_reduce_band`, eliminating the per-band serialized stage-1 RDMA stall on
// `ring4` and cross-stream ping-pong on K4. 0-ULP exact.
inline constexpr bool kDefaultW2DecoupledTxUnified = true;

inline constexpr bool parse_w2_decoupled_tx_unified(
    const char* v, bool default_val = kDefaultW2DecoupledTxUnified
) noexcept {
    return ds41::parse_bool_with_default(v, default_val);
}

inline bool env_w2_decoupled_tx_unified() noexcept {
    return parse_w2_decoupled_tx_unified(std::getenv("DS41_W2_DECOUPLED_TX_UNIFIED"));
}

// Fail-closed startup digest fold for DS41_W2_DECOUPLED_TX_UNIFIED.
// Folds tag when true (default ON in v0.18.0); leaves digest unchanged when false (`=0`).
inline constexpr uint64_t fold_w2_decoupled_tx_unified_startup_digest(
    uint64_t h,
    bool unified
) noexcept {
    if (!unified) return h;
    constexpr uint64_t kTag = (0x464F5755ULL << 32) | 1ULL; // "FOWU" | unified=1
    for (unsigned i = 0u; i < 8u; ++i) {
        h ^= (kTag >> (i * 8u)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

// ============================================================================
// 1. Direct-MR Persisting L2 Window Planner
// ============================================================================
struct P24aL2PinPlan {
    bool   active    = false;
    size_t pin_bytes = 0u;
    size_t win_bytes = 0u;
    float  hit_ratio = 0.0f;
};

inline P24aL2PinPlan plan_p24a_l2_pin(
    size_t acc_bytes,
    size_t persisting_max_bytes,
    size_t max_win_bytes,
    int cap_mb
) noexcept {
    P24aL2PinPlan p{};
    if (acc_bytes == 0u || persisting_max_bytes == 0u || max_win_bytes == 0u || cap_mb <= 0) {
        return p;
    }
    const size_t cap_bytes = static_cast<size_t>(cap_mb) << 20;
    const size_t win = (acc_bytes < max_win_bytes) ? acc_bytes : max_win_bytes;
    size_t pin = (acc_bytes < persisting_max_bytes) ? acc_bytes : persisting_max_bytes;
    if (pin > cap_bytes) pin = cap_bytes;
    if (pin > win) pin = win;
    if (pin == 0u || win == 0u) return p;

    p.active    = true;
    p.pin_bytes = pin;
    p.win_bytes = win;
    p.hit_ratio = (win <= pin) ? 1.0f : (static_cast<float>(pin) / static_cast<float>(win));
    return p;
}

// Compute the once-per-prefill persisting L2 device reservation size (never changes
// mid-layer; reset to 0 after prefill sync so decode is 100% untouched!).
inline size_t prearm_p24a_l2_pin_bytes(
    int M,
    size_t persisting_max_bytes,
    size_t max_win_bytes,
    bool p24a_enabled,
    int cap_mb,
    bool is_prefill = true
) noexcept {
    if (!is_prefill || !p24a_enabled || M <= 128 || persisting_max_bytes == 0u || max_win_bytes == 0u || cap_mb <= 0) {
        return 0u;
    }
    const size_t cap_bytes = static_cast<size_t>(cap_mb) << 20;
    size_t pin = (cap_bytes < persisting_max_bytes) ? cap_bytes : persisting_max_bytes;
    if (pin > max_win_bytes) pin = max_win_bytes;
    return pin;
}

// Decide whether `forward_tokens` should reset a stale persisting L2 limit and/or
// pre-arm a prefill-only persisting L2 reservation. Decode passes (`!is_prefill`),
// including `M = 129..192` high-concurrency / long-copy decode, must never arm
// prefill-only L2 persistence.
struct ForwardL2PinAction {
    bool reset_stale = false;
    size_t prearm_bytes = 0u;
};

inline ForwardL2PinAction plan_forward_w2_l2_pin(
    bool is_prefill,
    int M,
    int decode_graph_max_m,
    size_t cur_pin_bytes,
    size_t persisting_max_bytes,
    size_t max_win_bytes,
    bool p15q_l2pin_enabled,
    bool binv_exact,
    bool sp_active,
    bool p24a_enabled,
    int p24a_cap_mb
) noexcept {
    ForwardL2PinAction a{};
    if ((!is_prefill || M <= decode_graph_max_m) && cur_pin_bytes > 0u) {
        a.reset_stale = true;
    }
    if (is_prefill && M > 128 && persisting_max_bytes > 0u) {
        size_t want_pin = 0u;
        if (p15q_l2pin_enabled && (!binv_exact || M > 1024 || M >= 16384)) {
            const size_t p15q_pin = (M >= 16384)
                ? ((16u * 1024u * 1024u < persisting_max_bytes) ? (16u * 1024u * 1024u) : persisting_max_bytes)
                : persisting_max_bytes;
            if (M >= 16384 || sp_active) {
                want_pin = p15q_pin;
            }
        }
        const size_t p24a_pin = prearm_p24a_l2_pin_bytes(
            M, persisting_max_bytes, max_win_bytes, p24a_enabled, p24a_cap_mb, is_prefill);
        if (p24a_pin > want_pin) want_pin = p24a_pin;
        a.prearm_bytes = want_pin;
    }
    return a;
}

// ============================================================================
// 2. 0-ULP Fused Shared-W2 Eligibility Guard
// ============================================================================
inline bool can_use_w2_p24a_fused_shared(
    bool p24a_enabled,
    bool fused_shared_enabled,
    bool run_shared,
    bool sh_inline,
    bool has_ext_shared_out,
    int sh_ext_limit_tok,
    int m_cur,
    int H,
    int I_sh,
    int sh_w2_rows,
    int sh_w2_cols,
    uintptr_t sh_act_fp8_addr,
    uintptr_t sh_act_sc_addr,
    uintptr_t sh_w2_fp8_addr,
    uintptr_t sh_w2_sc_addr,
    int I_rank = kP24aFusedSharedK // expert width of the P24A instance that would run the prefix
) noexcept {
    if (!p24a_enabled || !fused_shared_enabled) return false;
    if (!run_shared || !sh_inline) return false;
    if (has_ext_shared_out || sh_ext_limit_tok > 0) return false;
    if (m_cur <= 0 || H <= 0 || (H & 255) != 0) return false;
    if (!prefill_moe::has_tile_kernels(I_rank)) return false;
    if (I_sh != I_rank || sh_w2_cols != I_rank || sh_w2_rows != H) return false;
    if (sh_act_fp8_addr == 0u || sh_act_sc_addr == 0u || sh_w2_fp8_addr == 0u || sh_w2_sc_addr == 0u) return false;
    if ((sh_act_fp8_addr & 15u) != 0u || (sh_w2_fp8_addr & 15u) != 0u) return false;
    if ((sh_act_sc_addr & 1u) != 0u || (sh_w2_sc_addr & 1u) != 0u) return false;
    return true;
}

// Turns the run-time choices of one P24A band into template arguments: calls
// launch(discard, fused, fresh, width) with integral constants.
template <class Launch>
inline void dispatch_p24a_band(bool discard, bool fuse, bool fresh, int I_rank, const Launch& launch) {
    prefill_moe::with_tile_width(I_rank, [&](auto w) {
        auto dispatch = [&](auto d, auto f) {
            if (fresh) launch(d, f, std::true_type{}, w);
            else launch(d, f, std::false_type{}, w);
        };
        auto select_fusion = [&](auto d) {
            if (fuse) dispatch(d, std::true_type{});
            else dispatch(d, std::false_type{});
        };
        if (discard) select_fusion(std::true_type{});
        else select_fusion(std::false_type{});
    });
}

// P24A is the only prefill W2 kernel with 768 and 1152 instances. A routed W2 pass of
// either width on any other kernel would read 576-byte rows, so it must stop.
constexpr bool prefill_w2_width_ok(int I_rank, bool p24a) noexcept {
    return (I_rank != moe_w2::kTp3InterPerRank && I_rank != moe_w2::kTp2InterPerRank) || p24a;
}

// ============================================================================
// 3. 1-Band-Ahead Early Direct-MR TX Reservation Schedule (`seq_offset = 2`)
// ============================================================================
// For a Direct-MR band loop of `num_bands >= 2` on a 3-slot ring (`kP24aRingSlots = 3`):
//   - Before band 0:
//       reserve(bd=0, seq_offset=1) -> records tx_ev[0]
//       [optional prev_drain runs here while W2(0) can already start!]
//       reserve(bd=1, seq_offset=2) -> records tx_ev[1] (pre-armed 1 band ahead!)
//   - After signal_tx(bd) advances gpu_seq_counter by +1:
//       if (bd + 2 < num_bands):
//           reserve(bd+2, seq_offset=2) -> records tx_ev[bd+2] (1 full band ahead!)
//
// Safety proof (3-slot ring):
//   - At `reserve(bd+2, seq_offset=2)`, `signal_tx(bd)` JUST ran (`gpu_seq = S0 + bd + 1`),
//     so `next_seq = S0 + bd + 3`, `desc_idx = (bd + 2) % 3`, and `slot_idx = (next_seq - init - 1) % 3`.
//   - Wait: `bd + 2` reuses `desc_idx` previously used by `bd - 1` (for `bd >= 1`), which
//     ALREADY completed `sp_w2_ev_[bd - 1]` AND `signal_tx(bd - 1)` one full band earlier!
//   - Send-credit check waits for `prev_seq = next_seq - 3 = S0 + bd`, i.e., `bd - 1`'s RDMA send!
//   - `pad_zero` writes to `slot[sidx].tx_buf` ONLY after `send_done_seq >= prev_seq` AND to
//     disjoint `d_local_q[bd + 2]`!
struct EarlyReserveStep {
    bool     valid       = false;
    int      band_idx    = 0;
    uint32_t desc_idx    = 0u;
    uint64_t seq_offset  = 1ull;
    uint64_t next_seq    = 0ull;
    uint32_t slot_idx    = 0u;
    uint64_t credit_seq  = 0ull; // 0 if no credit needed (elapsed <= 3)
};

inline bool can_use_p24a_early_reserve(
    bool p24a_enabled,
    bool early_reserve_enabled,
    bool has_ahead_hook,
    int num_bands
) noexcept {
    return p24a_enabled && early_reserve_enabled && has_ahead_hook && (num_bands >= 2);
}

// Verify that for any `num_bands >= 2` and any starting `gpu_seq_start >= initial_seq`,
// the early-reserve schedule produces the exact canonical sequence `S0+1 .. S0+num_bands`,
// matches every `signal_tx(bd)` slot index, never clobbers an active `direct_tx_slot[di]`,
// and checks the exact send credit `next_seq - 3`.
inline bool verify_p24a_early_reserve_schedule(
    int num_bands,
    uint64_t initial_seq,
    uint64_t gpu_seq_start
) noexcept {
    if (num_bands < 2 || gpu_seq_start < initial_seq) return false;

    uint64_t gpu_seq = gpu_seq_start;
    int desc_owner[kP24aRingSlots] = {-1, -1, -1};
    uint64_t desc_seq[kP24aRingSlots] = {0ull, 0ull, 0ull};
    uint32_t desc_sidx[kP24aRingSlots] = {0u, 0u, 0u};

    auto do_reserve = [&](int bd, uint64_t seq_off) noexcept -> bool {
        if (bd < 0 || bd >= num_bands) return false;
        const uint32_t di = static_cast<uint32_t>(bd) % kP24aRingSlots;
        // Must NOT overwrite a descriptor still owned by an unfinished band!
        if (desc_owner[di] >= 0) return false;
        const uint64_t next_seq = gpu_seq + seq_off;
        if (next_seq != gpu_seq_start + static_cast<uint64_t>(bd) + 1ull) return false;
        const uint32_t sidx = static_cast<uint32_t>(((next_seq - initial_seq) - 1ull) % kP24aRingSlots);
        // Must NOT collide with any other live descriptor's ring slot!
        for (uint32_t j = 0u; j < kP24aRingSlots; ++j) {
            if (j != di && desc_owner[j] >= 0 && desc_sidx[j] == sidx) return false;
        }
        desc_owner[di] = bd;
        desc_seq[di]   = next_seq;
        desc_sidx[di]  = sidx;
        return true;
    };

    // Pre-loop: reserve band 0 (seq_off=1) and band 1 (seq_off=2)
    if (!do_reserve(0, 1ull)) return false;
    if (!do_reserve(1, 2ull)) return false;

    for (int bd = 0; bd < num_bands; ++bd) {
        const uint32_t di = static_cast<uint32_t>(bd) % kP24aRingSlots;
        // W2(bd) consumes descriptor `di` -> must match `bd`!
        if (desc_owner[di] != bd) return false;
        // signal_tx(bd) advances gpu_seq by +1 and must hit the EXACT same slot!
        ++gpu_seq;
        const uint32_t sig_sidx = static_cast<uint32_t>(((gpu_seq - initial_seq) - 1ull) % kP24aRingSlots);
        if (desc_seq[di] != gpu_seq || desc_sidx[di] != sig_sidx) return false;
        // W2(bd) is now completely done with `direct_tx_slot[di]`!
        desc_owner[di] = -1;

        if (bd + 2 < num_bands) {
            if (!do_reserve(bd + 2, 2ull)) return false;
        }
    }
    return (gpu_seq == gpu_seq_start + static_cast<uint64_t>(num_bands)) &&
           desc_owner[0] == -1 && desc_owner[1] == -1 && desc_owner[2] == -1;
}

// ============================================================================
// 4. FlashOverlap Decoupled W2 TX Eligibility & Schedule Verifier
// ============================================================================
// Transaction-wide Split-AB eligibility gate:
//   - Requires BOTH halves A and B to have valid Direct-MR plans (>= 2 bands each)
//     so A and B NEVER split ownership of `gpu_seq_counter` / `fault_cached` across
//     generic fallback RS and decoupled TX (eliminates mixed fallback-A/decoupled-B!).
//   - Requires BOTH halves' quarter bytes to strictly exceed the cluster-negotiated
//     `negotiated_pairwise_min_bytes` (matching `GpuDirectRingProxy::cfg_.pairwise_min_bytes`),
//     guaranteeing pairwise K4 / switchless `ring4` phase-ack isolation before any
//     remote peer writes into a reused RX ring slot.
//   - Fails closed on any out-of-range `ring_slots` (no silent coercion).
inline bool can_use_w2_decoupled_tx_split_ab(
    int decoupled_mode,
    bool resw2,
    bool a_valid,
    int a_num_bands,
    size_t a_q_bytes,
    bool b_valid,
    int b_num_bands,
    size_t b_q_bytes,
    size_t negotiated_pairwise_min_bytes,
    bool has_decoupled_hooks,
    uint32_t ring_slots
) noexcept {
    if (decoupled_mode <= 0 || resw2 || !has_decoupled_hooks) return false;
    if (ring_slots < kP24aRingSlots || ring_slots > kP24aRingSlotLimit) return false;
    if (!a_valid || !b_valid) return false;
    if (a_num_bands < 2 || b_num_bands < 2) return false;
    if (a_q_bytes <= negotiated_pairwise_min_bytes ||
        b_q_bytes <= negotiated_pairwise_min_bytes) {
        return false;
    }
    return true;
}

inline bool can_use_w2_decoupled_tx_unified(
    bool unified_enabled,
    int decoupled_mode,
    bool resw2,
    bool plan_valid,
    int num_bands,
    size_t q_bytes,
    size_t negotiated_pairwise_min_bytes,
    bool has_decoupled_hooks,
    uint32_t ring_slots
) noexcept {
    if (!unified_enabled || decoupled_mode <= 0 || resw2 || !has_decoupled_hooks) return false;
    if (ring_slots < kP24aRingSlots || ring_slots > kP24aRingSlotLimit) return false;
    if (!plan_valid || num_bands < 2) return false;
    if (q_bytes <= negotiated_pairwise_min_bytes) return false;
    return true;
}

inline bool can_use_w2_decoupled_tx(
    bool decoupled_enabled,
    bool dmr_lag1,
    bool has_decoupled_hooks,
    int num_bands,
    uint32_t ring_slots = kP24aRingSlots
) noexcept {
    return decoupled_enabled && dmr_lag1 && has_decoupled_hooks &&
           (num_bands >= 2) && (ring_slots >= kP24aRingSlots) && (ring_slots <= kP24aRingSlotLimit);
}

// Verify that running Split-AB (`bands_a` + `bands_b`) with decoupled `stream_`
// reserve/signal and asynchronous `comm_stream_` wait_reduce never aliases
// `direct_tx_slot[0]`, `w2_decoupled_seq[band_slot]`, `slot_op`/`slot_flags`,
// `tx_buf[sidx]`, or `rx_buf[sidx]` while TX CQE or RX reduction is live,
// for BOTH Mode 1 (early RX reuse fence) and Mode 2 (late RX reuse fence before
// signal), AND verifies tail-transition safety for a subsequent non-pairwise
// collective at `S_last + 1`.
inline bool verify_w2_decoupled_tx_schedule(
    int bands_a,
    int bands_b,
    uint32_t ring_slots,
    uint64_t initial_seq,
    uint64_t gpu_seq_start,
    bool late_rx_fence = false
) noexcept {
    if (bands_a < 2 || bands_b < 2 || bands_a > 1024 || bands_b > 1024 ||
        ring_slots < kP24aRingSlots || ring_slots > kP24aRingSlotLimit) {
        return false;
    }
    const uint32_t total = static_cast<uint32_t>(bands_a) + static_cast<uint32_t>(bands_b);
    uint64_t gpu_seq = gpu_seq_start;
    uint8_t  band_slot_rx_live[kP24aRingSlotLimit]{};
    uint64_t band_slot_seq[kP24aRingSlotLimit]{};
    uint32_t band_slot_sidx[kP24aRingSlotLimit]{};
    uint8_t  slot_tx_live[kP24aRingSlotLimit]{};
    uint64_t slot_tx_seq[kP24aRingSlotLimit]{};
    uint8_t  slot_rx_live[kP24aRingSlotLimit]{};
    uint64_t slot_rx_seq[kP24aRingSlotLimit]{};
    uint8_t  slot_meta_live[kP24aRingSlotLimit]{};

    auto retire_band_rx = [&](uint32_t bslot_to_retire) -> bool {
        if (!band_slot_rx_live[bslot_to_retire]) return false;
        const uint64_t prev_seq  = band_slot_seq[bslot_to_retire];
        const uint32_t prev_sidx = band_slot_sidx[bslot_to_retire];
        if (!slot_rx_live[prev_sidx] || slot_rx_seq[prev_sidx] != prev_seq) return false;
        slot_rx_live[prev_sidx]            = 0u;
        slot_meta_live[prev_sidx]          = 0u;
        band_slot_rx_live[bslot_to_retire] = 0u;
        return true;
    };

    for (uint32_t gbd = 0u; gbd < total; ++gbd) {
        const uint32_t bslot = gbd % ring_slots;
        const uint64_t next_seq = gpu_seq + 1ull;
        const uint32_t sidx = static_cast<uint32_t>(
            ((next_seq - initial_seq) - 1ull) % static_cast<uint64_t>(ring_slots));

        // Mode 1 (Early RX fence): retire `gbd - ring_slots` RX & metadata BEFORE reserve_tx.
        if (!late_rx_fence && gbd >= ring_slots) {
            if (!retire_band_rx(bslot)) return false;
        }

        // `reserve_tx(desc=0)` on `stream_`: waits for `send_done_seq >= next_seq - ring_slots`.
        // Verify that the prior TX on `sidx` matches `next_seq - ring_slots` before freeing `tx_buf[sidx]`.
        if (gbd >= ring_slots) {
            const uint64_t expected_prev = next_seq - static_cast<uint64_t>(ring_slots);
            if (!slot_tx_live[sidx] || slot_tx_seq[sidx] != expected_prev) return false;
            slot_tx_live[sidx] = 0u;
        }
        // `W2(gbd)` writes `tx_buf[sidx]` — TX buffer MUST NOT be live!
        // (In Mode 2, `slot_rx_live[sidx]` and `slot_meta_live[sidx]` MAY still be live while
        //  W2 writes `tx_buf[sidx]` because TX and RX regions are disjoint and reserve/W2 do
        //  not touch `slot_op`, `slot_flags`, `w2_decoupled_seq`, or `rx_buf[sidx]`!)
        if (slot_tx_live[sidx]) return false;

        // Mode 2 (Late RX fence): retire `gbd - ring_slots` RX & metadata IMMEDIATELY BEFORE signal_tx!
        if (late_rx_fence && gbd >= ring_slots) {
            if (!retire_band_rx(bslot)) return false;
        }

        // Tail-transition fence on the final band (`gbd == total - 1`): retire `total - ring_slots`
        // BEFORE signaling `S_last`, so ANY subsequent non-pairwise collective at `S_last + 1`
        // (which maps to `sidx(total - ring_slots)`) finds its RX slot already retired!
        if (gbd + 1u == total && total >= ring_slots) {
            const uint32_t next_bslot = (bslot + 1u) % ring_slots;
            if (!retire_band_rx(next_bslot)) return false;
        }

        // `signal_tx_decoupled` writes `slot_op[sidx]`, `slot_flags[sidx]`, `w2_decoupled_seq[bslot]`,
        // and rings `gpu_ready_seq` — RX, metadata, and `bslot` MUST all be retired!
        if (slot_rx_live[sidx] || slot_meta_live[sidx] || band_slot_rx_live[bslot]) return false;

        ++gpu_seq;
        if (gpu_seq != next_seq) return false;
        slot_tx_live[sidx]        = 1u;
        slot_tx_seq[sidx]         = gpu_seq;
        slot_rx_live[sidx]        = 1u;
        slot_rx_seq[sidx]         = gpu_seq;
        slot_meta_live[sidx]      = 1u;
        band_slot_seq[bslot]      = gpu_seq;
        band_slot_sidx[bslot]     = sidx;
        band_slot_rx_live[bslot]  = 1u;
    }

    // Verify a subsequent non-pairwise collective at `S_last + 1` lands on an ALREADY-RETIRED RX slot!
    {
        const uint64_t next_coll_seq = gpu_seq + 1ull;
        const uint32_t next_coll_sidx = static_cast<uint32_t>(
            ((next_coll_seq - initial_seq) - 1ull) % static_cast<uint64_t>(ring_slots));
        if (slot_rx_live[next_coll_sidx] || slot_meta_live[next_coll_sidx]) return false;
    }

    // Drain remaining outstanding bands on `comm_stream_` before `mbB.ev_w2_rs`.
    // (When `total >= ring_slots`, `total - ring_slots` was already retired by the tail fence,
    //  leaving exactly `ring_slots - 1` bands still pending.)
    const uint32_t first_pending = (total >= ring_slots) ? (total - ring_slots + 1u) : 0u;
    for (uint32_t rem = first_pending; rem < total; ++rem) {
        const uint32_t bslot = rem % ring_slots;
        const uint64_t expected_seq = gpu_seq_start + static_cast<uint64_t>(rem) + 1ull;
        if (!band_slot_rx_live[bslot] || band_slot_seq[bslot] != expected_seq) return false;
        if (!retire_band_rx(bslot)) return false;
    }
    for (uint32_t i = 0u; i < ring_slots; ++i) {
        if (band_slot_rx_live[i] || slot_rx_live[i] || slot_meta_live[i]) return false;
    }
    return gpu_seq == gpu_seq_start + static_cast<uint64_t>(total);
}

// Unified single-pass decoupled W2 TX verifier (Mode 1 10-band Split-AB & SingleBatch/CED 5-band).
inline bool verify_w2_decoupled_tx_unified_schedule(
    int num_bands,
    uint32_t ring_slots,
    uint64_t initial_seq,
    uint64_t gpu_seq_start,
    bool late_rx_fence = false
) noexcept {
    if (num_bands < 2 || num_bands > 1024 ||
        ring_slots < kP24aRingSlots || ring_slots > kP24aRingSlotLimit) {
        return false;
    }
    const uint32_t total = static_cast<uint32_t>(num_bands);
    uint64_t gpu_seq = gpu_seq_start;
    uint8_t  band_slot_rx_live[kP24aRingSlotLimit]{};
    uint64_t band_slot_seq[kP24aRingSlotLimit]{};
    uint32_t band_slot_sidx[kP24aRingSlotLimit]{};
    uint8_t  slot_tx_live[kP24aRingSlotLimit]{};
    uint64_t slot_tx_seq[kP24aRingSlotLimit]{};
    uint8_t  slot_rx_live[kP24aRingSlotLimit]{};
    uint64_t slot_rx_seq[kP24aRingSlotLimit]{};
    uint8_t  slot_meta_live[kP24aRingSlotLimit]{};

    auto retire_band_rx = [&](uint32_t bslot_to_retire) -> bool {
        if (!band_slot_rx_live[bslot_to_retire]) return false;
        const uint64_t prev_seq  = band_slot_seq[bslot_to_retire];
        const uint32_t prev_sidx = band_slot_sidx[bslot_to_retire];
        if (!slot_rx_live[prev_sidx] || slot_rx_seq[prev_sidx] != prev_seq) return false;
        slot_rx_live[prev_sidx]            = 0u;
        slot_meta_live[prev_sidx]          = 0u;
        band_slot_rx_live[bslot_to_retire] = 0u;
        return true;
    };

    for (uint32_t bd = 0u; bd < total; ++bd) {
        const uint32_t bslot = bd % ring_slots;
        const uint64_t next_seq = gpu_seq + 1ull;
        const uint32_t sidx = static_cast<uint32_t>(
            ((next_seq - initial_seq) - 1ull) % static_cast<uint64_t>(ring_slots));

        if (!late_rx_fence && bd >= ring_slots) {
            if (!retire_band_rx(bslot)) return false;
        }
        if (bd >= ring_slots) {
            const uint64_t expected_prev = next_seq - static_cast<uint64_t>(ring_slots);
            if (!slot_tx_live[sidx] || slot_tx_seq[sidx] != expected_prev) return false;
            slot_tx_live[sidx] = 0u;
        }
        if (slot_tx_live[sidx]) return false;
        if (late_rx_fence && bd >= ring_slots) {
            if (!retire_band_rx(bslot)) return false;
        }
        if (bd + 1u == total && total >= ring_slots) {
            const uint32_t next_bslot = (bslot + 1u) % ring_slots;
            if (!retire_band_rx(next_bslot)) return false;
        }
        if (slot_rx_live[sidx] || slot_meta_live[sidx] || band_slot_rx_live[bslot]) return false;

        ++gpu_seq;
        if (gpu_seq != next_seq) return false;
        slot_tx_live[sidx]       = 1u;
        slot_tx_seq[sidx]        = gpu_seq;
        slot_rx_live[sidx]       = 1u;
        slot_rx_seq[sidx]        = gpu_seq;
        slot_meta_live[sidx]     = 1u;
        band_slot_seq[bslot]     = gpu_seq;
        band_slot_sidx[bslot]    = sidx;
        band_slot_rx_live[bslot] = 1u;
    }

    // Verify a subsequent non-pairwise collective at S_last + 1 lands on an already-retired RX slot!
    {
        const uint64_t next_coll_seq = gpu_seq + 1ull;
        const uint32_t next_coll_sidx = static_cast<uint32_t>(
            ((next_coll_seq - initial_seq) - 1ull) % static_cast<uint64_t>(ring_slots));
        if (slot_rx_live[next_coll_sidx] || slot_meta_live[next_coll_sidx]) return false;
    }

    const uint32_t first_pending = (total >= ring_slots) ? (total - ring_slots + 1u) : 0u;
    for (uint32_t rem = first_pending; rem < total; ++rem) {
        const uint32_t bslot = rem % ring_slots;
        const uint64_t expected_seq = gpu_seq_start + static_cast<uint64_t>(rem) + 1ull;
        if (!band_slot_rx_live[bslot] || band_slot_seq[bslot] != expected_seq) return false;
        if (!retire_band_rx(bslot)) return false;
    }
    for (uint32_t i = 0u; i < ring_slots; ++i) {
        if (band_slot_rx_live[i] || slot_rx_live[i] || slot_meta_live[i]) return false;
    }
    return gpu_seq == gpu_seq_start + static_cast<uint64_t>(total);
}

} // namespace prefill_p24a
} // namespace ds41
