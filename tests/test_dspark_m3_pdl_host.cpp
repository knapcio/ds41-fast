// tests/test_dspark_m3_pdl_host.cpp
// Host unit tests for opt-in DSpark M3 Dual-PDL MoE (`DS41_DSPARK_MOE_M3_PDL=0|1`):
//   1. Strict env parsing (only literal "1" enables M3).
//   2. Complete P0 Gate 2 dispatch guards (M, H, I_rank, I_shared, E_mtp, topk,
//      run_shared/shared_replicated, dense FP4, hybrid scales, Z2B shared_w2,
//      gate weight/bias shape/ndim/nbytes/alignment, expert/scratch validity,
//      Direct-MR op/M checks).
//   3. StartupAgreement parity (frozen v0.8.0 digest when off vs fail-closed on
//      mixed env, PDL, MTP2 demand prune, Direct-MR, dense FP4, or layer mask).
//   4. Task partitioning, fast division by 18, slot mapping, and ascending-slot
//      FP32 combine contract for valid top-3 routing (n_active >= 3).

#include "ds41_dspark_moe_m3_pdl.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_startup_agree.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace ds41::dspark_moe_m3;

DsparkMoeM3DispatchParams make_valid_params(int M = 5) {
    DsparkMoeM3DispatchParams p{};
    p.env_enabled                = true;
    p.M                          = M;
    p.H                          = 5120;
    p.E_mtp                      = 128;
    p.topk                       = 3;
    p.I_rank                     = 576;
    p.I_shared                   = 576;
    p.sm_count                   = 48;
    p.run_shared                 = true;
    p.shared_replicated          = false;
    p.use_dense_fp4              = false;
    p.hybrid_scales_valid        = true;
    p.gate_weight_bf16_valid     = true;
    p.gate_bias_valid            = true;
    p.shared_weights_valid       = true;
    p.experts_ptrs_valid         = true;
    p.scratch_ptrs_valid         = true;
    p.dmr_armed                  = false;
    p.dmr_sink_valid             = false;
    p.dmr_op                     = 0u;
    p.dmr_M                      = 0;
    return p;
}

void test_env_parsing() {
    assert(!parse_dspark_moe_m3_pdl_env(nullptr, false));
    assert(!parse_dspark_moe_m3_pdl_env("", false));
    assert(parse_dspark_moe_m3_pdl_env(nullptr, true));
    assert(parse_dspark_moe_m3_pdl_env("", true));
    assert(!parse_dspark_moe_m3_pdl_env("0", true));
    assert(!parse_dspark_moe_m3_pdl_env("false", true));
    assert(!parse_dspark_moe_m3_pdl_env("no", true));
    assert(!parse_dspark_moe_m3_pdl_env("off", true));
    assert(parse_dspark_moe_m3_pdl_env("1", false));
    assert(parse_dspark_moe_m3_pdl_env("true", false));
    assert(parse_dspark_moe_m3_pdl_env("yes", false));
    assert(parse_dspark_moe_m3_pdl_env("on", false));
    assert(!parse_dspark_moe_m3_pdl_env("2", true));
    assert(!parse_dspark_moe_m3_pdl_env("01", true));
    assert(!parse_dspark_moe_m3_pdl_env("10", true));
    assert(!parse_dspark_moe_m3_pdl_env("1 ", true));
    assert(!parse_dspark_moe_m3_pdl_env(" 1", true));
    assert(!parse_dspark_moe_m3_pdl_env("-1", true));
}

void test_ring_op_constants() {
    assert(kRingOpAllreduceF32_1Hop ==
           static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP));
    assert(kRingOpRsF32AgBf16_2Round ==
           static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND));
    assert(dmr_op_supported_for_m3(static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP)));
    assert(dmr_op_supported_for_m3(static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND)));
    assert(!dmr_op_supported_for_m3(static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::NONE)));
    assert(!dmr_op_supported_for_m3(static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::ALLREDUCE_BF16_1HOP)));
    assert(!dmr_op_supported_for_m3(static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::ALLTOALL_FP8_1HOP)));
    assert(!dmr_op_supported_for_m3(static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::ALLGATHER_FP8_1HOP)));
    assert(!dmr_op_supported_for_m3(99u));
}

void test_gate_tensor_validators() {
    alignas(16) uint8_t buf[64]{};
    const uint64_t gw_bytes = static_cast<uint64_t>(128) * 5120u * 2u;
    const uint64_t gb_f32_bytes = static_cast<uint64_t>(128) * 4u;
    const uint64_t gb_bf16_bytes = static_cast<uint64_t>(128) * 2u;

    // Gate weight valid
    assert(gate_weight_tensor_valid(buf, ds41::pack::DTYPE_BF16, 2u, 128, 5120, gw_bytes, 128, 5120));
    // Gate weight rejections: null, wrong dtype, 3D/1D, wrong rows/cols, wrong nbytes, unaligned
    assert(!gate_weight_tensor_valid(nullptr, ds41::pack::DTYPE_BF16, 2u, 128, 5120, gw_bytes, 128, 5120));
    assert(!gate_weight_tensor_valid(buf, ds41::pack::DTYPE_F32, 2u, 128, 5120, gw_bytes * 2u, 128, 5120));
    assert(!gate_weight_tensor_valid(buf, ds41::pack::DTYPE_BF16, 3u, 128, 5120, gw_bytes, 128, 5120));
    assert(!gate_weight_tensor_valid(buf, ds41::pack::DTYPE_BF16, 1u, 128, 5120, gw_bytes, 128, 5120));
    assert(!gate_weight_tensor_valid(buf, ds41::pack::DTYPE_BF16, 2u, 64, 5120, gw_bytes, 128, 5120));
    assert(!gate_weight_tensor_valid(buf, ds41::pack::DTYPE_BF16, 2u, 128, 4096, gw_bytes, 128, 5120));
    assert(!gate_weight_tensor_valid(buf, ds41::pack::DTYPE_BF16, 2u, 128, 5120, gw_bytes - 2u, 128, 5120));
    assert(!gate_weight_tensor_valid(buf + 2, ds41::pack::DTYPE_BF16, 2u, 128, 5120, gw_bytes, 128, 5120));

    // Gate bias valid (1D F32, 2D [128, 1] F32, 1D BF16)
    assert(gate_bias_tensor_valid(buf, ds41::pack::DTYPE_F32, 1u, 128, 1, gb_f32_bytes, 128));
    assert(gate_bias_tensor_valid(buf, ds41::pack::DTYPE_F32, 2u, 128, 1, gb_f32_bytes, 128));
    assert(gate_bias_tensor_valid(buf + 2, ds41::pack::DTYPE_BF16, 1u, 128, 1, gb_bf16_bytes, 128));
    // Gate bias rejections: [128, 2], 3D, unaligned F32/BF16, wrong nbytes, unsupported dtype
    assert(!gate_bias_tensor_valid(buf, ds41::pack::DTYPE_F32, 2u, 128, 2, gb_f32_bytes * 2u, 128));
    assert(!gate_bias_tensor_valid(buf, ds41::pack::DTYPE_F32, 3u, 128, 1, gb_f32_bytes, 128));
    assert(!gate_bias_tensor_valid(buf + 2, ds41::pack::DTYPE_F32, 1u, 128, 1, gb_f32_bytes, 128));
    assert(!gate_bias_tensor_valid(buf + 1, ds41::pack::DTYPE_BF16, 1u, 128, 1, gb_bf16_bytes, 128));
    assert(!gate_bias_tensor_valid(buf, ds41::pack::DTYPE_F32, 1u, 128, 1, gb_f32_bytes + 4u, 128));
    assert(!gate_bias_tensor_valid(buf, ds41::pack::DTYPE_F8_E4M3, 1u, 128, 1, 128u, 128));
}

void test_dispatch_guards() {
    // 1. All M in [1..8] accepted with and without Direct-MR.
    for (int m = 1; m <= 8; ++m) {
        auto p = make_valid_params(m);
        assert(can_use_dspark_moe_m3_pdl(p));

        p.dmr_armed = true;
        p.dmr_sink_valid = true;
        p.dmr_M = m;
        p.dmr_op = kRingOpAllreduceF32_1Hop;
        assert(can_use_dspark_moe_m3_pdl(p));
        p.dmr_op = kRingOpRsF32AgBf16_2Round;
        assert(can_use_dspark_moe_m3_pdl(p));
    }

    // Valid E_mtp multiples of 8 in (0..128]
    for (int e : {8, 32, 64, 120, 128}) {
        auto p = make_valid_params(5);
        p.E_mtp = e;
        assert(can_use_dspark_moe_m3_pdl(p));
    }

    // 2. Every single P0 Gate 2 rejection condition must cleanly fall back to stock.
    {
        auto p = make_valid_params();
        p.env_enabled = false;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    for (int bad_m : {-1, 0, 9, 10, 16, 48, 128}) {
        auto p = make_valid_params(bad_m);
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    for (int bad_h : {0, 2560, 4096, 5128}) {
        auto p = make_valid_params();
        p.H = bad_h;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    for (int bad_i : {0, 256, 512, 640, 2304}) {
        auto p1 = make_valid_params();
        p1.I_rank = bad_i;
        assert(!can_use_dspark_moe_m3_pdl(p1));
        auto p2 = make_valid_params();
        p2.I_shared = bad_i;
        assert(!can_use_dspark_moe_m3_pdl(p2));
    }
    for (int bad_k : {0, 1, 2, 4, 6}) {
        auto p = make_valid_params();
        p.topk = bad_k;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    for (int bad_e : {-8, 0, 3, 12, 124, 136, 384}) {
        auto p = make_valid_params();
        p.E_mtp = bad_e;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    for (int bad_sm : {-1, 0}) {
        auto p = make_valid_params();
        p.sm_count = bad_sm;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    {
        auto p = make_valid_params();
        p.run_shared = false;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    {
        auto p = make_valid_params();
        p.run_shared = true;
        p.shared_replicated = true;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    {
        auto p = make_valid_params();
        p.use_dense_fp4 = true;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    {
        auto p = make_valid_params();
        p.hybrid_scales_valid = false;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    {
        auto p = make_valid_params();
        p.gate_weight_bf16_valid = false;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    {
        auto p = make_valid_params();
        p.gate_bias_valid = false;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    {
        auto p = make_valid_params();
        p.shared_weights_valid = false;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    {
        auto p = make_valid_params();
        p.experts_ptrs_valid = false;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    {
        auto p = make_valid_params();
        p.scratch_ptrs_valid = false;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    // Direct-MR invalid configurations must reject cleanly
    {
        auto p = make_valid_params(6);
        p.dmr_armed = true;
        p.dmr_sink_valid = false;
        p.dmr_op = kRingOpRsF32AgBf16_2Round;
        p.dmr_M = 6;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    {
        auto p = make_valid_params(6);
        p.dmr_armed = true;
        p.dmr_sink_valid = true;
        p.dmr_op = kRingOpRsF32AgBf16_2Round;
        p.dmr_M = 5;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }
    {
        auto p = make_valid_params(6);
        p.dmr_armed = true;
        p.dmr_sink_valid = true;
        p.dmr_op = static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::ALLREDUCE_BF16_1HOP);
        p.dmr_M = 6;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }

    assert(gate_bias_dtype_supported(ds41::pack::DTYPE_F32));
    assert(gate_bias_dtype_supported(ds41::pack::DTYPE_BF16));
    assert(!gate_bias_dtype_supported(ds41::pack::DTYPE_F8_E4M3));
    assert(!gate_bias_dtype_supported(ds41::pack::DTYPE_F8_E8M0));
    assert(!gate_bias_dtype_supported(ds41::pack::DTYPE_MXFP4_I8));
    assert(!gate_bias_dtype_supported(ds41::pack::DTYPE_SCALE_HYB));
    assert(!gate_bias_dtype_supported(99u));
}

uint64_t fnv1a_fold_u64(uint64_t h, uint64_t v) noexcept {
    for (unsigned i = 0u; i < 8u; ++i) {
        h ^= (v >> (i * 8u)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

ds41::StartupAgreement make_base_agree(uint64_t proto_rev, uint64_t m3_tag = 0ULL) {
    ds41::StartupAgreement a{};
    a.abi_version        = 1u;
    a.world_size         = 4u;
    a.max_slots          = 64u;
    a.max_graph_m        = 64u;
    a.max_model_len      = 1048576u;
    a.kv_pool_tokens     = 20971520u;
    a.reserved           = 0u;
    a.flags              = ds41::STARTUP_FLAG_DSPARK_BODY_OPT |
                           ds41::STARTUP_FLAG_DECODE_DIRECT_MR |
                           ds41::STARTUP_FLAG_EMBED_REPLICATED;
    a.engram_meta_digest = 0x1122334455667788ULL;
    a.pack_digest_u64    = 0x99AABBCCDDEEFF00ULL;
    a.glp_digest_u64     = 0ULL;
    a.binary_digest_u64  = ds41::startup_runtime_config_digest_u64(
        true, true, true, 16, 0.0, true, true, true, 16384, true, 0, true, true, 7, 1, proto_rev);
    // Match production StartupAgreement proto_fields FNV-1a folding in src/engine/14_c_api.cuh.
    a.binary_digest_u64  = fnv1a_fold_u64(a.binary_digest_u64, m3_tag);
    a.engram_digest_u64  = 0xCAFEBABE12345678ULL;
    return a;
}

void test_bind_time_layout_validators() {
    alignas(16) uint8_t aligned_buf[64]{};
    const uint8_t* ptr16 = aligned_buf;
    const uint8_t* ptr1  = aligned_buf + 1;

    // 1. Shared FP8 layout validators: valid raw UE8M0 & decoded hybrid for W1/W3 [576, 5120] and W2 [5120, 576].
    assert(shared_fp8_block32_structurally_valid(
        ptr16, ds41::pack::DTYPE_F8_E4M3, 2u, 576, 5120, 576ull * 5120ull,
        ptr1,  ds41::pack::DTYPE_F8_E8M0, 2u, 18, 160, 18ull * 160ull));
    assert(shared_fp8_m3_layout_valid(
        ptr16, ds41::pack::DTYPE_F8_E4M3, 2u, 576, 5120, 576ull * 5120ull,
        ptr1,  ds41::pack::DTYPE_F8_E8M0, 2u, 18, 160, 18ull * 160ull));
    assert(shared_fp8_m3_layout_valid(
        ptr16, ds41::pack::DTYPE_F8_E4M3, 2u, 5120, 576, 5120ull * 576ull,
        ptr16, ds41::pack::DTYPE_SCALE_HYB, 2u, 160, 18, 160ull * 18ull));

    // Invalid model layouts MUST fail bind-time structural check (reach NEITHER stock NOR M3, R3 P1-1):
    // - bad scale shape [160, 16] on [5120, 576] shared W2
    assert(!shared_fp8_block32_structurally_valid(
        ptr16, ds41::pack::DTYPE_F8_E4M3, 2u, 5120, 576, 5120ull * 576ull,
        ptr16, ds41::pack::DTYPE_F8_E8M0, 2u, 160, 16, 160ull * 16ull));
    assert(!shared_fp8_m3_layout_valid(
        ptr16, ds41::pack::DTYPE_F8_E4M3, 2u, 5120, 576, 5120ull * 576ull,
        ptr16, ds41::pack::DTYPE_F8_E8M0, 2u, 160, 16, 160ull * 16ull));
    // - bad decoded hybrid byte count
    assert(!shared_fp8_block32_structurally_valid(
        ptr16, ds41::pack::DTYPE_F8_E4M3, 2u, 5120, 576, 5120ull * 576ull,
        ptr16, ds41::pack::DTYPE_SCALE_HYB, 2u, 160, 18, 160ull * 17ull));
    // - non-E4M3 weight dtype
    assert(!shared_fp8_block32_structurally_valid(
        ptr16, ds41::pack::DTYPE_BF16, 2u, 5120, 576, 5120ull * 576ull,
        ptr16, ds41::pack::DTYPE_F8_E8M0, 2u, 160, 18, 160ull * 18ull));
    // - truncated weight nbytes
    assert(!shared_fp8_block32_structurally_valid(
        ptr16, ds41::pack::DTYPE_F8_E4M3, 2u, 5120, 576, 5120ull * 576ull - 1ull,
        ptr16, ds41::pack::DTYPE_F8_E8M0, 2u, 160, 18, 160ull * 18ull));
    // Misaligned FP8 weight pointer MUST fail bind-time structural check too
    // (stock cp.async / uint4 loads require 16B alignment, R4 P1-1).
    assert(!shared_fp8_block32_structurally_valid(
        ptr1,  ds41::pack::DTYPE_F8_E4M3, 2u, 5120, 576, 5120ull * 576ull,
        ptr16, ds41::pack::DTYPE_F8_E8M0, 2u, 160, 18, 160ull * 18ull));
    assert(!shared_fp8_m3_layout_valid(
        ptr1,  ds41::pack::DTYPE_F8_E4M3, 2u, 5120, 576, 5120ull * 576ull,
        ptr16, ds41::pack::DTYPE_F8_E8M0, 2u, 160, 18, 160ull * 18ull));

    // Gate structural validator (R5 P1-1, R4 P1-2): accepts 16B-aligned BF16 AND 4B-aligned
    // legacy F32 at bind time; rejects BF16 offsets 4/8/12, wrong width [128, 4096], bad dtype.
    assert(gate_weight_structurally_valid(
        ptr16, ds41::pack::DTYPE_BF16, 2u, 128, 5120, 128ull * 5120ull * 2ull, 128, 5120));
    assert(gate_weight_structurally_valid(
        ptr16, ds41::pack::DTYPE_F32, 2u, 128, 5120, 128ull * 5120ull * 4ull, 128, 5120));
    assert(gate_weight_structurally_valid(
        aligned_buf + 4, ds41::pack::DTYPE_F32, 2u, 128, 5120, 128ull * 5120ull * 4ull, 128, 5120));
    assert(!gate_weight_tensor_valid(
        ptr16, ds41::pack::DTYPE_F32, 2u, 128, 5120, 128ull * 5120ull * 4ull, 128, 5120));
    for (int off : {1, 2, 4, 8, 12}) {
        assert(!gate_weight_structurally_valid(
            aligned_buf + off, ds41::pack::DTYPE_BF16, 2u, 128, 5120, 128ull * 5120ull * 2ull, 128, 5120));
        assert(!gate_weight_tensor_valid(
            aligned_buf + off, ds41::pack::DTYPE_BF16, 2u, 128, 5120, 128ull * 5120ull * 2ull, 128, 5120));
    }
    assert(!gate_weight_structurally_valid(
        ptr16, ds41::pack::DTYPE_BF16, 2u, 128, 4096, 128ull * 4096ull * 2ull, 128, 5120));
    assert(!gate_weight_structurally_valid(
        ptr16, ds41::pack::DTYPE_F8_E4M3, 2u, 128, 5120, 128ull * 5120ull, 128, 5120));

    // 2. Routed MXFP4 expert layout validators (two-tier bind vs M3 eligibility, R3 P1-1).
    auto make_desc = [](const void* p, uint32_t dt, uint32_t nd, int r, int c, uint64_t nb) {
        return RawTensorDesc{p, dt, nd, r, c, nb};
    };
    const auto ok_w1 = make_desc(ptr16, ds41::pack::DTYPE_MXFP4_I8, 2u, 576, 2560, 576ull * 2560ull);
    const auto ok_w3 = make_desc(ptr16, ds41::pack::DTYPE_MXFP4_I8, 2u, 576, 2560, 576ull * 2560ull);
    const auto ok_w2 = make_desc(ptr16, ds41::pack::DTYPE_MXFP4_I8, 2u, 5120, 288, 5120ull * 288ull);
    // Unaligned scale pointers are valid because M3 uses load_u32_unaligned / byte loads.
    const auto ok_s1 = make_desc(ptr1,  ds41::pack::DTYPE_F8_E8M0, 2u, 576, 160, 576ull * 160ull);
    const auto ok_s3 = make_desc(ptr1,  ds41::pack::DTYPE_F8_E8M0, 2u, 576, 160, 576ull * 160ull);
    const auto ok_s2 = make_desc(ptr1,  ds41::pack::DTYPE_F8_E8M0, 2u, 5120, 18, 5120ull * 18ull);
    assert(routed_expert_structurally_valid(576, 5120, ok_w1, ok_w3, ok_w2, ok_s1, ok_s3, ok_s2));
    assert(routed_expert_m3_layout_valid(576, 5120, ok_w1, ok_w3, ok_w2, ok_s1, ok_s3, ok_s2));

    // Internally consistent wrong-width experts (hidden_dim=4096) MUST fail bind-time structural check
    // so they reach NEITHER stock NOR M3 kernels!
    const auto bad_w1 = make_desc(ptr16, ds41::pack::DTYPE_MXFP4_I8, 2u, 576, 2048, 576ull * 2048ull);
    const auto bad_w3 = make_desc(ptr16, ds41::pack::DTYPE_MXFP4_I8, 2u, 576, 2048, 576ull * 2048ull);
    const auto bad_w2 = make_desc(ptr16, ds41::pack::DTYPE_MXFP4_I8, 2u, 4096, 288, 4096ull * 288ull);
    const auto bad_s1 = make_desc(ptr16, ds41::pack::DTYPE_F8_E8M0, 2u, 576, 128, 576ull * 128ull);
    const auto bad_s3 = make_desc(ptr16, ds41::pack::DTYPE_F8_E8M0, 2u, 576, 128, 576ull * 128ull);
    const auto bad_s2 = make_desc(ptr16, ds41::pack::DTYPE_F8_E8M0, 2u, 4096, 18, 4096ull * 18ull);
    assert(!routed_expert_structurally_valid(576, 4096, bad_w1, bad_w3, bad_w2, bad_s1, bad_s3, bad_s2));
    assert(!routed_expert_m3_layout_valid(576, 4096, bad_w1, bad_w3, bad_w2, bad_s1, bad_s3, bad_s2));

    // Valid-but-M3-ineligible: I_rank=512 (stock supports it -> structural PASS, M3 FAIL).
    const auto s512_w1 = make_desc(ptr16, ds41::pack::DTYPE_MXFP4_I8, 2u, 512, 2560, 512ull * 2560ull);
    const auto s512_w3 = make_desc(ptr16, ds41::pack::DTYPE_MXFP4_I8, 2u, 512, 2560, 512ull * 2560ull);
    const auto s512_w2 = make_desc(ptr16, ds41::pack::DTYPE_MXFP4_I8, 2u, 5120, 256, 5120ull * 256ull);
    const auto s512_s1 = make_desc(ptr16, ds41::pack::DTYPE_F8_E8M0, 2u, 512, 160, 512ull * 160ull);
    const auto s512_s3 = make_desc(ptr16, ds41::pack::DTYPE_F8_E8M0, 2u, 512, 160, 512ull * 160ull);
    const auto s512_s2 = make_desc(ptr16, ds41::pack::DTYPE_F8_E8M0, 2u, 5120, 16, 5120ull * 16ull);
    assert(routed_expert_structurally_valid(512, 5120, s512_w1, s512_w3, s512_w2, s512_s1, s512_s3, s512_s2));
    assert(!routed_expert_m3_layout_valid(512, 5120, s512_w1, s512_w3, s512_w2, s512_s1, s512_s3, s512_s2));

    // Hybrid scale dtype (DTYPE_SCALE_HYB): supported by BOTH stock AND M3!
    // Minimum valid 1-bit hybrid sizes: S1/S3 [576,160] >= 576*22 = 12672 B, S2 [5120,18] >= 5120*5 = 25600 B.
    auto hyb_s1 = ok_s1; hyb_s1.dtype = ds41::pack::DTYPE_SCALE_HYB; hyb_s1.nbytes = 16384ull;
    auto hyb_s3 = ok_s3; hyb_s3.dtype = ds41::pack::DTYPE_SCALE_HYB; hyb_s3.nbytes = 20480ull;
    auto hyb_s2 = ok_s2; hyb_s2.dtype = ds41::pack::DTYPE_SCALE_HYB; hyb_s2.nbytes = 32768ull;
    assert(routed_expert_structurally_valid(576, 5120, ok_w1, ok_w3, ok_w2, hyb_s1, hyb_s3, hyb_s2));
    assert(routed_expert_m3_layout_valid(576, 5120, ok_w1, ok_w3, ok_w2, hyb_s1, hyb_s3, hyb_s2));
    // Mixed raw + hybrid across s1/s3/s2 also supported.
    assert(routed_expert_m3_layout_valid(576, 5120, ok_w1, ok_w3, ok_w2, ok_s1, ok_s3, hyb_s2));
    assert(routed_expert_m3_layout_valid(576, 5120, ok_w1, ok_w3, ok_w2, hyb_s1, ok_s3, ok_s2));
    // Empty hybrid blob (nbytes == 0) MUST fail BOTH structural AND M3 validation.
    auto empty_hyb_s2 = hyb_s2; empty_hyb_s2.nbytes = 0ull;
    assert(!routed_expert_structurally_valid(576, 5120, ok_w1, ok_w3, ok_w2, ok_s1, ok_s3, empty_hyb_s2));
    assert(!routed_expert_m3_layout_valid(576, 5120, ok_w1, ok_w3, ok_w2, ok_s1, ok_s3, empty_hyb_s2));

    // Verify DTYPE_SCALE_HYB mode constants match pack spec (0=raw, 1=1-bit, 2=2-bit).
    assert(ds41::pack::kScaleRowRaw == 0u);
    assert(ds41::pack::kScaleRow1Bit == 1u);
    assert(ds41::pack::kScaleRow2Bit == 2u);

    // Misaligned weight ptr MUST fail bind-time structural check too
    // (stock uint4 / ld.global.v4.u32 weight loads require 16B alignment, R4 P1-1).
    auto unaligned_w2 = ok_w2; unaligned_w2.data = ptr1;
    assert(!routed_expert_structurally_valid(576, 5120, ok_w1, ok_w3, unaligned_w2, ok_s1, ok_s3, ok_s2));
    assert(!routed_expert_m3_layout_valid(576, 5120, ok_w1, ok_w3, unaligned_w2, ok_s1, ok_s3, ok_s2));

    // Truncated raw scale -> structural FAIL and M3 FAIL.
    auto short_s1 = ok_s1; short_s1.nbytes -= 1ull;
    assert(!routed_expert_structurally_valid(576, 5120, ok_w1, ok_w3, ok_w2, short_s1, ok_s3, ok_s2));
    assert(!routed_expert_m3_layout_valid(576, 5120, ok_w1, ok_w3, ok_w2, short_s1, ok_s3, ok_s2));
}

void test_startup_agreement_parity() {
    // Exercise the exact production control-flag packer and geometry digest builder.
    const uint32_t ctrl_full = pack_dspark_m3_control_flags(
        /*pdl_enabled=*/true,
        /*mtp2_demand_prune=*/true,
        /*dspark_direct_mr_env=*/true,
        /*dspark_dense_fp4_env=*/false,
        /*dspark_dense_fp4_ready=*/false,
        /*dspark_body_opt=*/true,
        /*decode_direct_mr_active=*/true,
        /*fast_p17f=*/true,
        /*c16_blk=*/0,
        /*tc_decode_gemv=*/true,
        /*prefill_attn_opt=*/true,
        /*batch_invariant_exact=*/true);
    auto make_layer = [](uint32_t ne, uint32_t gr, uint32_t ir, uint32_t is,
                         uint32_t gw_dt, uint32_t gb_dt, uint8_t srep, uint8_t sfast, uint8_t m3e, uint8_t hyb) {
        return DsparkM3LayerGeom{ne, gr, ir, is, gw_dt, gb_dt, srep, sfast, m3e, hyb};
    };
    const auto L128 = make_layer(128u, 128u, 576u, 576u, ds41::pack::DTYPE_BF16, ds41::pack::DTYPE_F32, 0u, 1u, 1u, 0u);
    const auto Lhyb = make_layer(128u, 128u, 576u, 576u, ds41::pack::DTYPE_BF16, ds41::pack::DTYPE_F32, 0u, 1u, 1u, 1u);
    const auto L64  = make_layer(64u,  64u,  576u, 576u, ds41::pack::DTYPE_BF16, ds41::pack::DTYPE_F32, 0u, 1u, 1u, 0u);
    const auto Lbf  = make_layer(128u, 128u, 576u, 576u, ds41::pack::DTYPE_BF16, ds41::pack::DTYPE_BF16, 0u, 1u, 1u, 0u);
    const DsparkM3LayerGeom g_128[3]  = {L128, L128, L128};
    const DsparkM3LayerGeom g_hyb[3]  = {Lhyb, Lhyb, Lhyb};
    const DsparkM3LayerGeom g_mix[3]  = {L128, L64,  L128};
    const DsparkM3LayerGeom g_4l[4]   = {L128, L128, L128, L128};
    const DsparkM3LayerGeom g_bf16[3] = {L128, Lbf,  L128};
    const uint64_t geom_128  = dspark_m3_layer_geometry_digest(3u, 0x7u, g_128);
    const uint64_t geom_hyb  = dspark_m3_layer_geometry_digest(3u, 0x7u, g_hyb);
    const uint64_t geom_mix  = dspark_m3_layer_geometry_digest(3u, 0x7u, g_mix);
    const uint64_t geom_4l   = dspark_m3_layer_geometry_digest(4u, 0x7u, g_4l);
    const uint64_t geom_2l   = dspark_m3_layer_geometry_digest(3u, 0x3u, g_128);
    const uint64_t geom_bf16 = dspark_m3_layer_geometry_digest(3u, 0x7u, g_bf16);

    // Even when M3 is off (DS41_DSPARK_MOE_M3_PDL=0), frozen collective-affecting DSpark
    // control flags are unconditionally folded so mixed P17F / C16_BLK / body_opt / etc.
    // fail closed at StartupAgreement; mask and geometry are ignored when M3 is off.
    const uint64_t base_proto = ds41::kStartupProtocolRev;
    const uint64_t tag_off    = ds41::dspark_moe_m3_pdl_startup_tag(false, ctrl_full, 0x7u, geom_128);
    const uint64_t tag_off_alt_geom = ds41::dspark_moe_m3_pdl_startup_tag(false, ctrl_full, 0x0u, geom_hyb);
    assert(tag_off != 0ULL);
    assert(tag_off == tag_off_alt_geom);

    const uint64_t tag_on = ds41::dspark_moe_m3_pdl_startup_tag(true, ctrl_full, 0x7u, geom_128);
    assert(tag_on != 0ULL);
    assert(tag_on != tag_off);

    // Test EVERY individual control flag independently (keeping mask & geometry constant!).
    const uint32_t single_ctrl_variants[] = {
        pack_dspark_m3_control_flags(false, true,  true,  false, false, true,  true,  true,  0, true,  true,  true),  // pdl_enabled
        pack_dspark_m3_control_flags(true,  false, true,  false, false, true,  true,  true,  0, true,  true,  true),  // mtp2_demand_prune
        pack_dspark_m3_control_flags(true,  true,  false, false, false, true,  true,  true,  0, true,  true,  true),  // dspark_direct_mr_env
        pack_dspark_m3_control_flags(true,  true,  true,  true,  false, true,  true,  true,  0, true,  true,  true),  // dspark_dense_fp4_env
        pack_dspark_m3_control_flags(true,  true,  true,  false, true,  true,  true,  true,  0, true,  true,  true),  // dspark_dense_fp4_ready
        pack_dspark_m3_control_flags(true,  true,  true,  false, false, false, true,  true,  0, true,  true,  true),  // dspark_body_opt
        pack_dspark_m3_control_flags(true,  true,  true,  false, false, true,  false, true,  0, true,  true,  true),  // decode_direct_mr_active
        pack_dspark_m3_control_flags(true,  true,  true,  false, false, true,  true,  false, 0, true,  true,  true),  // fast_p17f
        pack_dspark_m3_control_flags(true,  true,  true,  false, false, true,  true,  true,  2, true,  true,  true),  // c16_blk=2
        pack_dspark_m3_control_flags(true,  true,  true,  false, false, true,  true,  true,  3, true,  true,  true),  // c16_blk=3
        pack_dspark_m3_control_flags(true,  true,  true,  false, false, true,  true,  true,  0, false, true,  true),  // tc_decode_gemv
        pack_dspark_m3_control_flags(true,  true,  true,  false, false, true,  true,  true,  0, true,  false, true),  // prefill_attn_opt
        pack_dspark_m3_control_flags(true,  true,  true,  false, false, true,  true,  true,  0, true,  true,  false), // batch_invariant_exact
        pack_dspark_m3_control_flags(true,  true,  true,  false, false, true,  true,  true,  0, true,  true,  true,  false), // decode_fused
    };
    const auto a_off  = make_base_agree(base_proto, tag_off);
    const auto a_on   = make_base_agree(base_proto, tag_on);

    assert(ds41::startup_agreement_digest_u64(a_off) != ds41::startup_agreement_digest_u64(a_on));

    // All 4 ranks agree on M3=0 with matching control flags -> PASS
    {
        ds41::StartupAgreement ranks[4] = {a_off, a_off, a_off, a_off};
        std::string err;
        assert(ds41::verify_cluster_agreement(ranks, 4, &err));
        assert(err.empty());
    }

    // Even with M3=0, every control-flag divergence (including P17F and C16_BLK) must fail closed.
    for (uint32_t bad_ctrl : single_ctrl_variants) {
        const uint64_t bad_off_tag = ds41::dspark_moe_m3_pdl_startup_tag(false, bad_ctrl, 0x7u, geom_128);
        assert(bad_off_tag != tag_off);
        const auto a_bad_off = make_base_agree(base_proto, bad_off_tag);
        ds41::StartupAgreement ranks[4] = {a_off, a_off, a_bad_off, a_off};
        std::string err;
        assert(!ds41::verify_cluster_agreement(ranks, 4, &err));
        assert(err.find("binary_digest_u64") != std::string::npos);
    }

    // All 4 ranks agree on M3=1 -> PASS
    {
        ds41::StartupAgreement ranks[4] = {a_on, a_on, a_on, a_on};
        std::string err;
        assert(ds41::verify_cluster_agreement(ranks, 4, &err));
        assert(err.empty());
    }

    // M3=0 vs M3=1 must fail closed.
    {
        ds41::StartupAgreement ranks[4] = {a_on, a_on, a_off, a_on};
        std::string err;
        assert(!ds41::verify_cluster_agreement(ranks, 4, &err));
        assert(err.find("binary_digest_u64") != std::string::npos);
    }

    // Every single control-bit divergence must fail closed independently.
    for (uint32_t bad_ctrl : single_ctrl_variants) {
        const uint64_t bad_tag = ds41::dspark_moe_m3_pdl_startup_tag(true, bad_ctrl, 0x7u, geom_128);
        assert(bad_tag != tag_on);
        const auto a_bad = make_base_agree(base_proto, bad_tag);
        ds41::StartupAgreement ranks[4] = {a_on, a_bad, a_on, a_on};
        std::string err;
        assert(!ds41::verify_cluster_agreement(ranks, 4, &err));
        assert(err.find("binary_digest_u64") != std::string::npos);
    }

    // Two individually eligible layouts with identical eligible_layer_mask=0x7u
    // but different per-layer E_mtp (128 vs 64), different bound_layer_count (3 vs 4),
    // OR different gate-bias precision (F32 vs BF16) MUST fail closed.
    const uint64_t geom_mismatch_tags[] = {
        ds41::dspark_moe_m3_pdl_startup_tag(true, ctrl_full, 0x7u, geom_hyb),
        ds41::dspark_moe_m3_pdl_startup_tag(true, ctrl_full, 0x7u, geom_mix),
        ds41::dspark_moe_m3_pdl_startup_tag(true, ctrl_full, 0x7u, geom_4l),
        ds41::dspark_moe_m3_pdl_startup_tag(true, ctrl_full, 0x3u, geom_2l),
        ds41::dspark_moe_m3_pdl_startup_tag(true, ctrl_full, 0x7u, geom_bf16),
    };
    for (uint64_t bad_tag : geom_mismatch_tags) {
        assert(bad_tag != tag_on);
        const auto a_bad = make_base_agree(base_proto, bad_tag);
        ds41::StartupAgreement ranks[4] = {a_on, a_on, a_bad, a_on};
        std::string err;
        assert(!ds41::verify_cluster_agreement(ranks, 4, &err));
        assert(err.find("binary_digest_u64") != std::string::npos);
    }

    // Fallback-path divergence with IDENTICAL INELIGIBLE masks (0x0u):
    // differing gate_weight_dtype (BF16 vs F32), routed_inter_rank (576 vs 512),
    // shared_inter_dim, shared_replicated, or stock_fast_eligible MUST fail closed.
    const auto FbBase = make_layer(128u, 128u, 576u, 576u, ds41::pack::DTYPE_BF16, ds41::pack::DTYPE_F32, 0u, 1u, 0u, 1u);
    const DsparkM3LayerGeom fb_base[3]  = {FbBase, FbBase, FbBase};
    const uint64_t tag_fb_base = ds41::dspark_moe_m3_pdl_startup_tag(
        true, ctrl_full, 0x0u, dspark_m3_layer_geometry_digest(3u, 0x0u, fb_base));
    const auto a_fb_base = make_base_agree(base_proto, tag_fb_base);
    const DsparkM3LayerGeom fb_variants[][3] = {
        {FbBase, make_layer(128u, 128u, 576u, 576u, ds41::pack::DTYPE_F32,  ds41::pack::DTYPE_F32, 0u, 0u, 0u, 1u), FbBase}, // gate F32 legacy
        {FbBase, make_layer(128u, 128u, 512u, 576u, ds41::pack::DTYPE_BF16, ds41::pack::DTYPE_F32, 0u, 1u, 0u, 1u), FbBase}, // I_rank 512
        {FbBase, make_layer(128u, 128u, 576u, 512u, ds41::pack::DTYPE_BF16, ds41::pack::DTYPE_F32, 0u, 1u, 0u, 1u), FbBase}, // I_shared 512
        {FbBase, make_layer(128u, 128u, 576u, 576u, ds41::pack::DTYPE_BF16, ds41::pack::DTYPE_F32, 1u, 1u, 0u, 1u), FbBase}, // shared_replicated
        {FbBase, make_layer(128u, 128u, 576u, 576u, ds41::pack::DTYPE_BF16, ds41::pack::DTYPE_F32, 0u, 0u, 0u, 1u), FbBase}, // stock_fast off
    };
    for (const auto& fv : fb_variants) {
        const uint64_t bad_fb = ds41::dspark_moe_m3_pdl_startup_tag(
            true, ctrl_full, 0x0u, dspark_m3_layer_geometry_digest(3u, 0x0u, fv));
        assert(bad_fb != tag_fb_base);
        const auto a_bad = make_base_agree(base_proto, bad_fb);
        ds41::StartupAgreement ranks[4] = {a_fb_base, a_bad, a_fb_base, a_fb_base};
        std::string err;
        assert(!ds41::verify_cluster_agreement(ranks, 4, &err));
        assert(err.find("binary_digest_u64") != std::string::npos);
    }

    // Same-geometry, zero-eligibility-mask mismatch on routing arithmetic control.
    {
        const uint32_t ctrl_no_tc = pack_dspark_m3_control_flags(
            true, true, true, false, false, true, true, true, 0, false, true, false);
        const uint32_t ctrl_tc = pack_dspark_m3_control_flags(
            true, true, true, false, false, true, true, true, 0, true, true, false);
        const uint64_t g0 = dspark_m3_layer_geometry_digest(3u, 0x0u, fb_base);
        const uint64_t t_a = ds41::dspark_moe_m3_pdl_startup_tag(true, ctrl_no_tc, 0x0u, g0);
        const uint64_t t_b = ds41::dspark_moe_m3_pdl_startup_tag(true, ctrl_tc, 0x0u, g0);
        assert(t_a != t_b);
        ds41::StartupAgreement ranks[4] = {
            make_base_agree(base_proto, t_a),
            make_base_agree(base_proto, t_b),
            make_base_agree(base_proto, t_a),
            make_base_agree(base_proto, t_a)};
        std::string err;
        assert(!ds41::verify_cluster_agreement(ranks, 4, &err));
    }

    // Full-width 32-bit dimension hashing (no 16-bit clamping collapse, R5 P2-1).
    {
        const DsparkM3LayerGeom g_65536[1] = {
            make_layer(128u, 128u, 65536u, 576u, ds41::pack::DTYPE_BF16, ds41::pack::DTYPE_F32, 0u, 0u, 0u, 0u)};
        const DsparkM3LayerGeom g_65568[1] = {
            make_layer(128u, 128u, 65568u, 576u, ds41::pack::DTYPE_BF16, ds41::pack::DTYPE_F32, 0u, 0u, 0u, 0u)};
        assert(dspark_m3_layer_geometry_digest(1u, 0x0u, g_65536) !=
               dspark_m3_layer_geometry_digest(1u, 0x0u, g_65568));
    }

    // Verify wraparound-safe strict sequence ordering helper used by multi-CTA credit election (P2-2).
    assert(ds41::comm::ring_seq_gt(1ull, 0ull));
    assert(!ds41::comm::ring_seq_gt(0ull, 0ull));
    assert(ds41::comm::ring_seq_gt(0ull, UINT64_MAX));
    assert(!ds41::comm::ring_seq_gt(UINT64_MAX, 0ull));
    assert(ds41::comm::ring_seq_gt(5ull, UINT64_MAX - 2ull));
}

// Three ranks have experts 768 wide: 24 scale blocks where four ranks have 18.
void test_width_768() {
    for (int M = 1; M <= 16; ++M) {
        auto p = make_valid_params(M);
        p.allow_m16 = true;
        p.I_rank = p.I_shared = 768;
        assert(can_use_dspark_moe_m3_pdl(p));
        p.I_shared = 576;
        assert(!can_use_dspark_moe_m3_pdl(p));
        p.I_rank = 576;
        p.I_shared = 768;
        assert(!can_use_dspark_moe_m3_pdl(p));
    }

    alignas(16) static const uint8_t buf[32] = {};
    const auto desc = [&](uint32_t dt, int r, int c) {
        return RawTensorDesc{buf, dt, 2u, r, c, static_cast<uint64_t>(r) * static_cast<uint64_t>(c)};
    };
    constexpr uint32_t W = ds41::pack::DTYPE_MXFP4_I8, S = ds41::pack::DTYPE_F8_E8M0;
    const auto valid = [&](int k, int cols) { // experts of width `cols` in a layer that says `k`
        return routed_expert_m3_layout_valid(k, 5120, desc(W, cols, 2560), desc(W, cols, 2560), desc(W, 5120, cols / 2),
                                             desc(S, cols, 160), desc(S, cols, 160), desc(S, 5120, cols / 32));
    };
    assert(valid(768, 768) && valid(576, 576) && valid(1152, 1152));
    assert(!valid(768, 576) && !valid(576, 768) && !valid(1152, 768) && valid(2304, 2304) && !valid(512, 512));
    // One node: DS41_TP1_DSPARK_FAST_MOE=0 turns width 2304 off and no other one.
    for (int k : {0, 256, 512, 576, 768, 1152, 2304}) {
        assert(m3_width(k) == (k == 576 || k == 768 || k == 1152 || k == 2304));
        assert(dspark_fast_moe_allowed(k, true) == ds41::moe_w2::dspark_width(k));
        assert(dspark_fast_moe_allowed(k, false) == (ds41::moe_w2::dspark_width(k) && k != 2304));
    }

    // W1/W3: every block of the shared and the routed experts is one task, and the first CTAs cover
    // the shared expert.
    for (int blocks : {18, 24}) {
        for (int sms : {0, 1, 8, 9, 12, 48}) {
            const int grid = fused_w1w3_grid_ctas(sms, blocks);
            assert(grid >= blocks && grid >= 2 * sms && (grid == blocks || grid == 2 * sms));
        }
        for (int n_act : {0, 3, 24}) {
            const int total = fused_w1w3_total_tasks(n_act, blocks);
            std::vector<int> hits(static_cast<size_t>(total), 0);
            for (int task = 0; task < total; ++task) {
                const auto tc = fused_w1w3_decode_task(task, blocks);
                assert(tc.is_shared == (task < blocks) && tc.nb >= 0 && tc.nb < blocks);
                assert(tc.is_shared ? tc.ei == -1 : (tc.ei >= 0 && tc.ei < n_act));
                ++hits[static_cast<size_t>((tc.ei + 1) * blocks + tc.nb)];
            }
            for (int h : hits) assert(h == 1);
        }
    }

    // W2: the CTAs the kernel is built for fit in one SM.
    for (int k : {576, 768}) {
        for (int m_tile : {8, 16}) {
            assert(compact_w2_ctas_per_sm(m_tile, k) * compact_w2_smem_bytes(m_tile, k) <= ds41::moe_w2::kSmemPerSm);
        }
    }
    assert(compact_w2_ctas_per_sm(8, 576) == 4 && compact_w2_ctas_per_sm(16, 576) == 3); // as before
    assert(compact_w2_ctas_per_sm(8, 768) == 4 && compact_w2_ctas_per_sm(16, 768) == 2);
    assert(3 * compact_w2_smem_bytes(16, 768) > ds41::moe_w2::kSmemPerSm);
    // 56 bytes are left per CTA. The compiled size is what counts, so a new array may cost the fourth CTA.
    assert(compact_w2_smem_bytes(8, 768) == ds41::moe_w2::kSmemPerSm / 4 - 56);
}

void test_index_offset_and_task_math() {
    // 1. Exhaustive verification of fast division by 18 across all 576 uint4 chunks.
    for (int u = 0; u < kDsparkM3BurstU4; ++u) {
        const int r = compact_w2_fast_div18(u);
        const int c = u - r * 18;
        assert(r == u / 18);
        assert(c == u % 18);
        assert(r >= 0 && r < 32);
        assert(c >= 0 && c < 18);
    }

    // 2. Grid sizing invariants.
    assert(fused_w1w3_grid_ctas(48) == 96);
    assert(fused_w1w3_grid_ctas(16) == 32);
    assert(fused_w1w3_grid_ctas(9) == 18);
    assert(fused_w1w3_grid_ctas(4) == 18);
    assert(fused_w1w3_grid_ctas(0) == 18);
    assert(compact_w2_grid_ctas(5120) == 160);
    assert(compact_w2_smout_slot(0) == 1);
    assert(compact_w2_smout_slot(1) == 2);
    assert(compact_w2_smout_slot(2) == 3);

    // 3. Simulate persistent dynamic work-stealing across valid top-3 active counts (3..24)
    //    plus defensive n_active=0 (shared-only tasks).
    for (int sm_count : {4, 16, 48}) {
        const int grid = fused_w1w3_grid_ctas(sm_count);
        assert(grid >= kDsparkM3NBlocks);
        for (int n_act : {0, 3, 5, 11, 14, 24}) {
            const int total = fused_w1w3_total_tasks(n_act);
            assert(total == (1 + n_act) * 18);
            std::vector<int> shared_hits(kDsparkM3NBlocks, 0);
            std::vector<int> routed_hits(static_cast<size_t>(n_act) * kDsparkM3NBlocks, 0);
            int work_ctr = 0;
            std::vector<int> cur_task(static_cast<size_t>(grid));
            for (int bid = 0; bid < grid; ++bid) cur_task[static_cast<size_t>(bid)] = bid;
            for (int bid = 0; bid < kDsparkM3NBlocks; ++bid) {
                const auto tc = fused_w1w3_decode_task(cur_task[static_cast<size_t>(bid)]);
                assert(tc.is_shared && tc.nb == bid && tc.ei == -1);
            }
            bool any_active = true;
            while (any_active) {
                any_active = false;
                for (int bid = 0; bid < grid; ++bid) {
                    const int task = cur_task[static_cast<size_t>(bid)];
                    if (task >= total) continue;
                    any_active = true;
                    const auto tc = fused_w1w3_decode_task(task);
                    if (tc.is_shared) {
                        assert(tc.nb >= 0 && tc.nb < kDsparkM3NBlocks);
                        shared_hits[static_cast<size_t>(tc.nb)]++;
                    } else {
                        assert(tc.ei >= 0 && tc.ei < n_act);
                        assert(tc.nb >= 0 && tc.nb < kDsparkM3NBlocks);
                        routed_hits[static_cast<size_t>(tc.ei) * kDsparkM3NBlocks + tc.nb]++;
                    }
                    cur_task[static_cast<size_t>(bid)] = grid + (work_ctr++);
                }
            }
            for (int nb = 0; nb < kDsparkM3NBlocks; ++nb) {
                assert(shared_hits[static_cast<size_t>(nb)] == 1);
            }
            for (int ei = 0; ei < n_act; ++ei) {
                for (int nb = 0; nb < kDsparkM3NBlocks; ++nb) {
                    assert(routed_hits[static_cast<size_t>(ei) * kDsparkM3NBlocks + nb] == 1);
                }
            }
        }
    }
}

void test_fp32_ascending_slot_contract() {
    // Valid top-3 routing (including repair_sorted) always populates 3 distinct
    // ascending-ID slots (pair_slot in {0, 1, 2}) for every token m in [0..M-1],
    // giving n_active >= 3. Verify that M3's SMEM slot table [0=shared, 1..3=routed]
    // reduces in the exact same left-to-right IEEE-754 order as stock ticket combine.
    auto fbits = [](float x) -> uint32_t {
        uint32_t b = 0u;
        std::memcpy(&b, &x, sizeof(b));
        return b;
    };
    const float edge_cases[][4] = {
        {1.0f, 1e-7f, -1.0f, 2e-7f},
        {0.0f, -0.0f, 3.1415927f, -3.1415925f},
        {1e-20f, 1e20f, -1e20f, 1e-20f},
    };
    for (const auto& v : edge_cases) {
        float stock = ((v[0] + v[1]) + v[2]) + v[3];
        float sm_slots[4] = {v[0], v[1], v[2], v[3]};
        float m3 = sm_slots[0];
        for (int s = 0; s < 3; ++s) {
            m3 = m3 + sm_slots[compact_w2_smout_slot(s)];
        }
        assert(fbits(stock) == fbits(m3));
    }
}

} // namespace

int main() {
    test_env_parsing();
    test_ring_op_constants();
    test_gate_tensor_validators();
    test_bind_time_layout_validators();
    test_dispatch_guards();
    test_startup_agreement_parity();
    test_width_768();
    test_index_offset_and_task_math();
    test_fp32_ascending_slot_contract();
    std::printf("test_dspark_m3_pdl_host: ALL PASSED\n");
    return 0;
}
