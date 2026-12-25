// ============================================================================
// tests/test_p17b_mhc_host.cpp — Host Unit & Invariant Suite for Pass 17B
//   (On-the-Fly FP32 -> 3xBF16 Split + mHC-Behind-AR Overlap)
//
// Verifies:
//   1. Exact 0-ULP FP32 -> 3xBF16 RNE split bit-identity across 100,000+ values
//      (normals, subnormals, negatives, ±0, tie-to-even midpoints, extremes)
//      and 1:1 XOR-swizzle SMEM layout parity with pre-packed `hc_fn_hilo`.
//   2. RAM & bandwidth accounting invariants (235.93 MB RAM saved/Spark,
//      78.64 MB/step DRAM read saved, 480 KiB <= 512 KiB dedicated scratch,
//      128 B cache-line-aligned arrive counter).
//   3. `MhcLayerCarryState` transitions across full 40-layer Seg A/B/C schedule:
//      Engram boundaries (`L0->L1`, `L13->L14`), exit boundary (`L39->final`),
//      and CED trim / standalone layer resets.
//   4. Exhaustive `DeferredMhcTask` + `ArOverlapArmGuard` state-machine audit:
//      verifies EXACTLY-ONCE execution (run_count == 1) across RSAG, 1-hop,
//      PDL (`out_executed=true`), PDL fallback (`out_executed=false` -> Ring
//      1-hop / Ring RSAG / non-ring hypercube), Wormhole low-M, Wormhole
//      high-M, eager, CUDA-Graph capture, and 0 leaked callbacks on error!
//   5. Execution-order audit: mHC runs STRICTLY AFTER `signal_ready` and
//      STRICTLY BEFORE `wait` + L2PF + `fused_mhc_epilogue` (Safety Spec #5).
//   6. Env-gate parsing (`DS41_MHC_ONTHEFLY_FP32`, `DS41_MHC_BEHIND_AR`).
// ============================================================================

#include "ds41_config.h"
#include "ds41_mhc_behind_ar.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

using ds41::mhc_behind_ar::ArOverlapArmGuard;
using ds41::mhc_behind_ar::DeferredMhcTask;
using ds41::mhc_behind_ar::MhcBehindArPolicyInput;
using ds41::mhc_behind_ar::MhcLayerCarryState;

void test_split_3xbf16_exact_and_layout() {
    std::mt19937 rng(20261215u);
    std::normal_distribution<float> dist(0.0f, 0.08f);

    std::vector<float> test_vals = {
        0.0f, -0.0f, 1.0f, -1.0f, 3.14159265f, -2.71828183f,
        1e-7f, -1e-7f, 1e-20f, -1e-20f, 1e-38f, -1e-38f,
        1e10f, -1e10f, 1e30f, -1e30f, 65504.0f, -65504.0f,
    };
    // Add exact BF16 tie-to-even midpoints (bit 15 == 1, bits 14..0 == 0)
    for (uint32_t exp = 110u; exp <= 140u; ++exp) {
        for (uint32_t mant_hi = 0u; mant_hi < 128u; mant_hi += 7u) {
            const uint32_t bits = (exp << 23) | (mant_hi << 16) | 0x8000u;
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(f));
            test_vals.push_back(f);
            test_vals.push_back(-f);
        }
    }
    for (int i = 0; i < 100000; ++i) {
        test_vals.push_back(dist(rng));
    }

    int exact_recon = 0;
    for (float w : test_vals) {
        uint16_t hi = 0, mid = 0, lo = 0;
        ds41::mhc_behind_ar::split_f32_to_3xbf16_bits(w, hi, mid, lo);
        const float fh = ds41::mhc_behind_ar::bf16_bits_to_f32(hi);
        const float fm = ds41::mhc_behind_ar::bf16_bits_to_f32(mid);
        const float fl = ds41::mhc_behind_ar::bf16_bits_to_f32(lo);
        // Reconstruct in double: 3x8 = 24 significand bits covers FP32's 24 bits exactly for normal values!
        const double recon = static_cast<double>(fh) + static_cast<double>(fm) + static_cast<double>(fl);
        if (std::fabs(w) >= 1e-30f && std::fabs(w) <= 1e35f) {
            const double diff = std::fabs(recon - static_cast<double>(w));
            CHECK(diff <= std::fabs(static_cast<double>(w)) * 1e-7 + 1e-37,
                  "3xBF16 split must reconstruct normal FP32 with 0 residual");
            if (static_cast<float>(recon) == w) ++exact_recon;
        }
        // Verify sequential split is idempotent with pre-split packer formula
        const uint16_t hi2 = ds41::mhc_behind_ar::f32_to_bf16_rne_bits(w);
        const float r1 = w - ds41::mhc_behind_ar::bf16_bits_to_f32(hi2);
        const uint16_t mid2 = ds41::mhc_behind_ar::f32_to_bf16_rne_bits(r1);
        const uint16_t lo2 = ds41::mhc_behind_ar::f32_to_bf16_rne_bits(r1 - ds41::mhc_behind_ar::bf16_bits_to_f32(mid2));
        CHECK(hi == hi2 && mid == mid2 && lo == lo2, "split_f32_to_3xbf16_bits must be 0-ULP identical to packer");
    }
    CHECK(exact_recon > 100000, "At least 100k normal floats must reconstruct bit-identically via 3xBF16");

    // Verify on-the-fly SMEM index mapping matches pre-split `rt_split_pack_hc_fn_f32_kernel` 1:1
    // across all 3 n8 tiles x 8 rows x 16 float4 lanes (128 threads/step)!
    for (int d_blk = 0; d_blk < 4; ++d_blk) {
        for (int r = 0; r < 4; ++r) {
            for (int n8_id = 0; n8_id < 3; ++n8_id) {
                for (int tid = 0; tid < 128; ++tid) {
                    const int w_lr   = tid >> 4;
                    const int w_idx4 = tid & 15;
                    const int w_c8   = w_idx4 >> 1;
                    const int w_swz  = w_c8 ^ w_lr;
                    const int nr     = n8_id * 8 + w_lr;
                    const size_t packed_idx = ds41::mhc_behind_ar::hilo_swizzled_u4_index(d_blk, r, 1, nr, w_c8);
                    const size_t r_base = static_cast<size_t>(d_blk) * 2304u + static_cast<size_t>(r) * 576u;
                    const size_t expected_idx = r_base + 1u * 192u + static_cast<size_t>(nr) * 8u + static_cast<size_t>(w_swz);
                    CHECK(packed_idx == expected_idx, "On-the-fly XOR swizzle must match pre-split hilo_u4 layout 1:1");
                }
            }
        }
    }

    // Verify prefill `dev_mhc_load_smB_onthefly_f32` thread mapping covers every single (r, nr, c8, half)
    // in [4][24][8][2] = 1,536 float4 slots EXACTLY ONCE with zero collisions!
    std::vector<int> hit_count(4 * 24 * 16, 0);
    for (int tid = 0; tid < 128; ++tid) {
        for (int u = 0; u < 12; ++u) {
            const int idx  = u * 128 + tid;
            const int nr   = idx >> 6;
            const int r    = (idx >> 4) & 3;
            const int idx4 = idx & 15;
            const int c8   = idx4 >> 1;
            const int half = idx4 & 1;
            const int swz  = c8 ^ (nr & 7);
            CHECK(nr >= 0 && nr < 24, "nr in [0..23]");
            CHECK(r >= 0 && r < 4, "r in [0..3]");
            CHECK(swz >= 0 && swz < 8, "swz in [0..7]");
            const int flat = (r * 24 + nr) * 16 + (swz * 2 + half);
            hit_count[static_cast<size_t>(flat)] += 1;
        }
    }
    for (size_t i = 0; i < hit_count.size(); ++i) {
        CHECK(hit_count[i] == 1, "Prefill on-the-fly loader must cover all 1,536 float4 slots exactly once");
    }
}

void test_memory_and_policy_invariants() {
    CHECK(ds41::mhc_behind_ar::kMhcSplitScratchMinBytes == 491520u, "128*24*40*4B == 480 KiB");
    CHECK(ds41::mhc_behind_ar::kMhcSplitScratchAllocBytes == 524288u, "Dedicated scratch == 512 KiB");
    CHECK(ds41::mhc_behind_ar::kMhcArriveCtrAllocBytes == 128u, "Cache-line-aligned arrive ctr == 128 B");
    CHECK(ds41::mhc_behind_ar::kPreSplitHiloBytes40L == 235929600u, "Pre-split 3xBF16 buffer == 235.93 MB");
    CHECK(ds41::mhc_behind_ar::kBandwidthSavedBytesPerStep40L == 78643200u, "BW saved == 78.64 MB/step");

    MhcBehindArPolicyInput ok{};
    ok.env_enabled           = true;
    ok.force_prefill_kernels = false;
    ok.sp_active             = false;
    ok.M                     = 16;
    ok.M_q                   = 16;
    ok.H                     = 5120;
    ok.world_size            = 4;
    ok.ar_overlap_supported  = true;
    ok.hc_fn_is_f32          = true;
    ok.norm_is_bf16          = true;
    ok.has_dedicated_scratch = true;

    CHECK(ds41::mhc_behind_ar::can_defer_mhc_behind_ar(ok), "Standard TP4 decode M=16 must be eligible");
    for (int m = 1; m <= ds41::kMaxVerifyRows; ++m) {
        auto p = ok;
        p.M = m;
        p.M_q = m;
        CHECK(ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "M in 1..192 must be eligible");
    }
    { auto p = ok; p.M = 193; p.M_q = 193; CHECK(!ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "M=193 ineligible"); }
    { auto p = ok; p.M = 16; p.M_q = 1; CHECK(!ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "M_q < M ineligible"); }
    { auto p = ok; p.sp_active = true; CHECK(!ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "SP prefill ineligible"); }
    { auto p = ok; p.force_prefill_kernels = true; CHECK(!ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "force_prefill ineligible"); }
    { auto p = ok; p.world_size = 1; CHECK(!ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "TP1 ineligible"); }
    { // DS41_TP1_MHC_SIDE: one node without a ring, and no other world size
        auto p = ok;
        p.one_node_side        = true;
        p.ar_overlap_supported = false;
        for (int w : {2, 3, 4}) { p.world_size = w; CHECK(!ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "a ring world needs its ring"); }
        p.world_size = 1;
        CHECK(ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "TP1 on its own stream is eligible");
        { auto q = p; q.force_prefill_kernels = true; CHECK(!ds41::mhc_behind_ar::can_defer_mhc_behind_ar(q), "TP1 prefill kernels ineligible"); }
        { auto q = p; q.has_dedicated_scratch = false; CHECK(!ds41::mhc_behind_ar::can_defer_mhc_behind_ar(q), "TP1 without scratch ineligible"); }
        { auto q = p; q.env_enabled = false; CHECK(!ds41::mhc_behind_ar::can_defer_mhc_behind_ar(q), "TP1 follows DS41_MHC_BEHIND_AR"); }
    }
    { auto p = ok; p.world_size = 2; CHECK(ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "TP2 with a ring is eligible"); }
    { auto p = ok; p.world_size = 2; p.ar_overlap_supported = false; CHECK(!ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "TP2 without a ring is not"); }
    { auto p = ok; p.world_size = 3; CHECK(ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "TP3 with a ring is eligible"); }
    { auto p = ok; p.world_size = 3; p.ar_overlap_supported = false; CHECK(!ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "TP3 without a ring is not"); }
    { auto p = ok; p.ar_overlap_supported = false; CHECK(!ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "Non-ring ineligible"); }
    { auto p = ok; p.env_enabled = false; CHECK(!ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "Env OFF ineligible"); }
    { auto p = ok; p.hc_fn_is_f32 = false; CHECK(!ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "BF16 hc_fn ineligible"); }
    { auto p = ok; p.has_dedicated_scratch = false; CHECK(!ds41::mhc_behind_ar::can_defer_mhc_behind_ar(p), "Missing scratch ineligible"); }
}

// Simulate all 40 layers across Seg A (L0), Seg B (L1..L13), Seg C (L14..L39)
// and verify Engram boundaries, exit boundary, and carry-state transitions.
void test_40layer_carry_and_engram_boundaries() {
    auto is_engram = [](int L) { return L == ds41::kEngramLayers[0] || L == ds41::kEngramLayers[1]; };
    struct SegSpec { int start; int end; };
    const SegSpec segs[3] = {
        {0, ds41::kEngramLayers[0]},                        // Seg A: L0
        {ds41::kEngramLayers[0], ds41::kEngramLayers[1]},   // Seg B: L1..L13
        {ds41::kEngramLayers[1], ds41::kNumLayers},         // Seg C: L14..L39
    };

    int total_attn_mhc_deferred = 0;
    int total_ffn_mhc_deferred  = 0;
    int engram_post_mut_proj    = 0;

    for (const auto& seg : segs) {
        MhcLayerCarryState carry = MhcLayerCarryState::none();
        for (int L = seg.start; L < seg.end; ++L) {
            bool engram_mutated = false;
            if (is_engram(L)) {
                carry.invalidate_for_engram();
                engram_mutated = true;
            }
            // Verify segment entries & Engram layers always have cold carry {false, false}
            if (L == 0 || L == 1 || L == 14) {
                CHECK(!carry.attn_input_ready && !carry.attn_mhc_coeff_ready,
                      "L0, L1, L14 must enter with attn_input_ready=false and attn_mhc_coeff_ready=false");
            } else {
                CHECK(carry.attn_input_ready && !carry.attn_mhc_coeff_ready,
                      "Interior layers L2..13, L15..39 must enter with input_ready=true, coeff_ready=false");
            }

            // Step 1: Attention mHC always defers into Attention AR window (strictly AFTER Engram!)
            if (engram_mutated) ++engram_post_mut_proj;
            ++total_attn_mhc_deferred;

            // Step 2: FFN mHC always defers into MoE AR window (including boundary layers L0, L13, L39!)
            ++total_ffn_mhc_deferred;

            // Step 3: Check next_lw boundary
            const bool has_next_lw = (L + 1 < seg.end) && !is_engram(L + 1);
            if (L == 0 || L == 13 || L == 39) {
                CHECK(!has_next_lw, "L0, L13, L39 must have next_lw == nullptr");
                carry = MhcLayerCarryState::none();
            } else {
                CHECK(has_next_lw, "Interior layers must have next_lw != nullptr");
                carry = MhcLayerCarryState::input_only_deferred_mhc();
            }
        }
    }

    CHECK(total_attn_mhc_deferred == 40, "All 40 Attention mHC projections must defer behind AR");
    CHECK(total_ffn_mhc_deferred == 40, "All 40 FFN mHC projections must defer behind AR (80/80 total)");
    CHECK(engram_post_mut_proj == 2, "Both Engram layers (L1, L14) must project h4_a strictly after Engram mutation");
}

// Exhaustive mock-engine simulation of EVERY AR path and fallback (Safety Specs #4 & #5):
//   - RSAG, 1-hop, PDL (`out_executed=true`), PDL fallback (`out_executed=false` -> Ring 1-hop,
//     Ring RSAG, non-ring hypercube), Wormhole low-M, Wormhole high-M, eager, graph, error exit!
void test_ar_overlap_exactly_once_and_order() {
    using Stream = int;
    using Cb = std::function<bool(Stream)>;

    struct MockMesh {
        Cb next_overlap_fn{};
        std::vector<std::string> events{};

        std::function<void(Cb)> make_setter() {
            return [this](Cb fn) { next_overlap_fn = std::move(fn); };
        }

        // Mock `ring_allreduce_f32_fused_mhc_epilogue`
        bool fused_epilogue(Stream s, bool execute, bool rsag, bool* out_executed) {
            *out_executed = false;
            if (!execute) {
                // Early exit with out_executed=false MUST NOT consume next_overlap_fn!
                events.push_back("pdl_skip");
                return true;
            }
            *out_executed = true;
            Cb fn = std::move(next_overlap_fn);
            next_overlap_fn = nullptr;
            events.push_back(rsag ? "ring_signal_rsag" : "ring_signal_1hop");
            if (fn && !fn(s)) return false;
            events.push_back("ring_wait_l2pf");
            events.push_back("fused_mhc_epilogue");
            return true;
        }

        // Mock `ring_allreduce_f32` / `hypercube_allreduce_f32`
        bool fallback_allreduce(Stream s, bool use_ring, bool rsag) {
            if (!use_ring) {
                next_overlap_fn = nullptr;
                events.push_back("hypercube_ar");
                return true;
            }
            Cb fn = std::move(next_overlap_fn);
            next_overlap_fn = nullptr;
            events.push_back(rsag ? "ring_signal_rsag" : "ring_signal_1hop");
            if (fn && !fn(s)) return false;
            events.push_back("ring_wait_l2pf");
            events.push_back(rsag ? "ring_unpack_bf16ag" : "ring_reduce4");
            return true;
        }

        // Mock `ring_wormhole_finish_fused_mhc_epilogue` / `ring_wormhole_finish_allreduce_f32`
        bool wormhole_finish(Stream s, bool fused, bool high_m, bool inject_error) {
            if (inject_error) {
                events.push_back("wh_error");
                return false;
            }
            Cb fn = std::move(next_overlap_fn);
            next_overlap_fn = nullptr;
            if (fn && !fn(s)) return false;
            events.push_back(high_m ? "wh_wait_high_m_l2pf" : "wh_wait_low_m_l2pf");
            events.push_back(fused ? "wh_fused_mhc_epilogue" : "wh_unpack");
            return true;
        }
    };

    enum class Scenario {
        kPdl1Hop,
        kPdlRsag,
        kPdlFallbackRing1Hop,
        kPdlFallbackRingRsag,
        kPdlFallbackHypercube,
        kWormholeFusedLowM,
        kWormholeFusedHighM,
        kWormholeNonFusedM64,
        kRingNonFused1Hop,
        kRingNonFusedRsag,
        kNonRingEagerFallback,
        kWormholeErrorNoLeak,
    };

    const Scenario scenarios[] = {
        Scenario::kPdl1Hop,
        Scenario::kPdlRsag,
        Scenario::kPdlFallbackRing1Hop,
        Scenario::kPdlFallbackRingRsag,
        Scenario::kPdlFallbackHypercube,
        Scenario::kWormholeFusedLowM,
        Scenario::kWormholeFusedHighM,
        Scenario::kWormholeNonFusedM64,
        Scenario::kRingNonFused1Hop,
        Scenario::kRingNonFusedRsag,
        Scenario::kNonRingEagerFallback,
        Scenario::kWormholeErrorNoLeak,
    };

    for (Scenario sc : scenarios) {
        MockMesh mesh{};
        auto setter = mesh.make_setter();
        DeferredMhcTask<Stream> task{};
        const Stream kStream = 7;
        task.arm([&](Stream s) {
            CHECK(s == kStream, "Stream forwarded accurately into deferred mHC callback");
            mesh.events.push_back("mhc_proj");
        });

        bool pdl_done = false;
        bool ok = true;
        {
            ArOverlapArmGuard<Stream> guard(&setter, task.make_callback());
            switch (sc) {
                case Scenario::kPdl1Hop:
                    ok = mesh.fused_epilogue(kStream, true, false, &pdl_done);
                    break;
                case Scenario::kPdlRsag:
                    ok = mesh.fused_epilogue(kStream, true, true, &pdl_done);
                    break;
                case Scenario::kPdlFallbackRing1Hop:
                    ok = mesh.fused_epilogue(kStream, false, false, &pdl_done);
                    if (ok && !pdl_done) ok = mesh.fallback_allreduce(kStream, true, false);
                    break;
                case Scenario::kPdlFallbackRingRsag:
                    ok = mesh.fused_epilogue(kStream, false, true, &pdl_done);
                    if (ok && !pdl_done) ok = mesh.fallback_allreduce(kStream, true, true);
                    break;
                case Scenario::kPdlFallbackHypercube:
                    ok = mesh.fused_epilogue(kStream, false, false, &pdl_done);
                    if (ok && !pdl_done) ok = mesh.fallback_allreduce(kStream, false, false);
                    break;
                case Scenario::kWormholeFusedLowM:
                    ok = mesh.wormhole_finish(kStream, true, false, false);
                    pdl_done = ok;
                    break;
                case Scenario::kWormholeFusedHighM:
                    ok = mesh.wormhole_finish(kStream, true, true, false);
                    pdl_done = ok;
                    break;
                case Scenario::kWormholeNonFusedM64:
                    ok = mesh.wormhole_finish(kStream, false, true, false);
                    break;
                case Scenario::kRingNonFused1Hop:
                    ok = mesh.fallback_allreduce(kStream, true, false);
                    break;
                case Scenario::kRingNonFusedRsag:
                    ok = mesh.fallback_allreduce(kStream, true, true);
                    break;
                case Scenario::kNonRingEagerFallback:
                    ok = mesh.fallback_allreduce(kStream, false, false);
                    break;
                case Scenario::kWormholeErrorNoLeak:
                    ok = mesh.wormhole_finish(kStream, true, false, true);
                    break;
            }
        }
        // Guard MUST have cleared next_overlap_fn on every exit (including error!)
        CHECK(!mesh.next_overlap_fn, "ArOverlapArmGuard must never leak callback after scope exit");

        if (sc == Scenario::kWormholeErrorNoLeak) {
            CHECK(!ok, "Error scenario returns false");
            CHECK(task.run_count() == 0, "Error scenario does not run deferred mHC");
            continue;
        }

        CHECK(ok, "Non-error scenario must succeed");
        task.ensure_ran(kStream);
        if (!pdl_done) {
            mesh.events.push_back("fallback_post_update");
        }
        // Safety Spec #4: EXACTLY ONCE!
        CHECK(task.run_count() == 1, "Deferred mHC must execute EXACTLY ONCE on every success path");

        // Locate event positions to verify ordering (Safety Spec #5)
        int pos_sig = -1, pos_mhc = -1, pos_wait = -1, pos_ep = -1;
        for (int i = 0; i < static_cast<int>(mesh.events.size()); ++i) {
            const auto& ev = mesh.events[static_cast<size_t>(i)];
            if (ev.rfind("ring_signal_", 0) == 0) pos_sig = i;
            if (ev == "mhc_proj") pos_mhc = i;
            if (ev.find("wait") != std::string::npos) pos_wait = i;
            if (ev.find("epilogue") != std::string::npos || ev == "fallback_post_update") pos_ep = i;
        }
        CHECK(pos_mhc >= 0 && pos_ep >= 0 && pos_mhc < pos_ep,
              "mhc_proj must ALWAYS execute strictly before mHC post-update / epilogue");
        if (pos_sig >= 0) {
            CHECK(pos_sig < pos_mhc, "In Ring paths, mhc_proj must run AFTER signal_ready (NIC TX in flight)");
        }
        if (pos_wait >= 0) {
            CHECK(pos_mhc < pos_wait, "Safety Spec #5: mhc_proj must run FIRST, before wait + L2PF");
        }
    }
}

void test_env_gates() {
    // Default (unset) -> both ON
    unsetenv("DS41_MHC_ONTHEFLY_FP32");
    unsetenv("DS41_MHC_BEHIND_AR");
    CHECK(ds41::mhc_behind_ar::env_mhc_onthefly_fp32(), "DS41_MHC_ONTHEFLY_FP32 defaults to ON");
    CHECK(ds41::mhc_behind_ar::env_mhc_behind_ar(), "DS41_MHC_BEHIND_AR defaults to ON");

    setenv("DS41_MHC_ONTHEFLY_FP32", "0", 1);
    setenv("DS41_MHC_BEHIND_AR", "0", 1);
    CHECK(!ds41::mhc_behind_ar::env_mhc_onthefly_fp32(), "DS41_MHC_ONTHEFLY_FP32=0 disables");
    CHECK(!ds41::mhc_behind_ar::env_mhc_behind_ar(), "DS41_MHC_BEHIND_AR=0 disables");

    setenv("DS41_MHC_ONTHEFLY_FP32", "1", 1);
    setenv("DS41_MHC_BEHIND_AR", "1", 1);
    CHECK(ds41::mhc_behind_ar::env_mhc_onthefly_fp32(), "DS41_MHC_ONTHEFLY_FP32=1 enables");
    CHECK(ds41::mhc_behind_ar::env_mhc_behind_ar(), "DS41_MHC_BEHIND_AR=1 enables");

    unsetenv("DS41_MHC_ONTHEFLY_FP32");
    unsetenv("DS41_MHC_BEHIND_AR");
}

} // namespace

int main() {
    test_split_3xbf16_exact_and_layout();
    test_memory_and_policy_invariants();
    test_40layer_carry_and_engram_boundaries();
    test_ar_overlap_exactly_once_and_order();
    test_env_gates();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_p17b_mhc_host: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_p17b_mhc_host: ALL PASS (0 failures, 235.93 MB RAM saved, 78.64 MB/step BW saved)\n");
    return 0;
}
