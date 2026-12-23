#include "ds41_decode_graph.hpp"
#include "ds41_engram_dedup.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_oco_sam_hfd.hpp"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w2_cdfp16_plan.hpp"
#include "ds41_ytree_cont.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr size_t slot = ds41::comm::kRingSlotRxBytes;
constexpr int H = ds41::kHiddenSize;

void test_proposal_biases() {
    using namespace ds41::p25b;
    using ds41::ytree_p28a::can_reuse_base_logits;
    static_assert(can_reuse_base_logits(false, false));
    static_assert(!can_reuse_base_logits(true, false));
    static_assert(!can_reuse_base_logits(false, true));
    static_assert(!can_reuse_base_logits(true, true));

    unsetenv("DS41_SAM_SOFT_PRIOR");
    assert(!SamSoftPriorConfig::from_env().enabled);
    setenv("DS41_SAM_SOFT_PRIOR", "1", 1);
    const auto cfg = SamSoftPriorConfig::from_env();
    assert(cfg.enabled);
    DeviceSamSoftPriorTable tbl{};
    build_sam_soft_prior_table_from_history(tbl, nullptr, 0, 3, cfg, 99, 4, 0.0f);
    assert(!tbl.active && tbl.tage_delta0 == 0.0f);
    for (float c : {0.0f, std::nextafter(cfg.min_tage_conf, 0.0f),
                    std::numeric_limits<float>::quiet_NaN()}) {
        build_sam_soft_prior_table_from_history(tbl, nullptr, 0, 3, cfg, 99, 8, c);
        assert(!tbl.active && tbl.tage_tok0 == -1 && tbl.tage_delta0 == 0.0f);
    }
    const float base = cfg.w_sam * std::log(5.0f);
    for (float c : {cfg.min_tage_conf, 0.5f, 1.0f}) {
        build_sam_soft_prior_table_from_history(tbl, nullptr, 0, 3, cfg, 99, 4, c);
        assert(tbl.active && tbl.tage_tok0 == 99 && tbl.tage_delta0 == base * c);
        int32_t tok;
        float delta;
        assert(lookup_sam_soft_prior(tbl, tbl.init_ctx, tbl.init_ctx_len, 0, tok, delta));
        assert(tok == 99 && delta == base * c);
        assert(!lookup_sam_soft_prior(tbl, tbl.init_ctx, tbl.init_ctx_len, 1, tok, delta));
    }
    // A real four-token history match still wins over a weak provider.
    constexpr int32_t history[] = {1, 2, 3, 4, 17, 1, 2, 3};
    build_sam_soft_prior_table_from_history(tbl, history, 8, 4, cfg, 99, 8, 0.1f);
    int32_t tok;
    float delta;
    assert(lookup_sam_soft_prior(tbl, tbl.init_ctx, tbl.init_ctx_len, 0, tok, delta));
    assert(tok == 17 && delta == base && tbl.tage_delta0 == 0.0f);
}

void test_cdfp16() {
    using namespace ds41::prefill_p16l;
    using ds41::prefill_p16b::direct_mr_comm_blocks;
    static_assert(direct_mr_comm_blocks(true, false, 8) == 16);
    static_assert(direct_mr_comm_blocks(true, true, 4) == 4);
    static_assert(direct_mr_comm_blocks(false, true, 4) == 32);
    unsetenv("DS41_W2_DIRECT_MR_CDFP16");
    assert(!env_w2_direct_mr_cdfp16());
    const size_t cap = workspace_q_elems(slot);
    assert(cap == 1152u * 1024u);
    for (int m : {3584, 4081, 4096, 4155, 4608, 4609, 8142, 8192}) {
        const auto split = ds41::pingpong::compute_microbatch_split(m);
        const auto p = plan_w2_direct_mr_cdfp16(m, H, slot, cap, split.a_tokens, split.b_tokens);
        assert(p.valid && p.num_bands == (m <= 4608 ? 5 : 10));
        assert(p.sub_nt == p.tiles_per_band && p.band_cols * p.num_bands == H);
        assert(p.cdfp16_bands == p.num_bands - 2 && p.fp32_tail_bands == 2);
        assert(p.max_slice_bytes <= slot && p.q_elems <= cap && p.pad_zero_rows == 4 * p.q_rows - m);
    }
    const size_t tight = p16l_max_slice_bytes(cap) - 1;
    assert(workspace_q_elems(tight) < cap);
    assert(plan_w2_direct_mr_cdfp16(4608, H, tight, cap).num_bands == 10);
    assert(plan_w2_direct_mr_cdfp16(4608, H, slot, cap - 1).num_bands == 10);
    assert(plan_w2_direct_mr_cdfp16(4096, H, slot, cap, 2048, 2048, 20).num_bands == 20);
}

void test_eligibility() {
    using namespace ds41::prefill_p21b;
    unsetenv("DS41_PREFILL_MODE1_ZERO_UNPACK");
    assert(env_prefill_mode1_zero_unpack());
    constexpr uintptr_t a = 0x10000, b = 0x20000;
    auto eligible = [](int m, bool on, bool csr, bool shared, bool routed) {
        return should_use_zero_unpack(true, true, false, routed, shared, 2048, m - 2048,
                                      H, a, b, on, csr);
    };
    assert(eligible(3584, true, true, true, true));
    assert(!eligible(3583, true, true, true, true));
    assert(!eligible(8193, true, true, true, true));
    setenv("DS41_PREFILL_MODE1_ZERO_UNPACK", "0", 1);
    assert(!eligible(4096, env_prefill_mode1_zero_unpack(), true, true, true));
    unsetenv("DS41_PREFILL_MODE1_ZERO_UNPACK");
    assert(!eligible(4096, true, false, true, true));
    assert(!eligible(4096, true, true, false, true));
    assert(!eligible(4096, true, true, true, false));
    assert(!should_use_zero_unpack(true, true, false, true, true, 2049, 2047, H, a, b, true));
    assert(!should_use_zero_unpack(true, true, false, true, true, 2048, 2048, H, a, b + 8, true));
    assert(!should_use_zero_unpack(false, true, false, true, true, 2048, 2048, H, a, b, true));
    assert(should_use_zero_unpack(true, true, true, true, true, 9344, 7040, H, a, b, false));
}

void test_split_rows(int m) {
    using namespace ds41::prefill_p21b;
    const auto split = ds41::pingpong::compute_microbatch_split(m);
    const int ma = split.a_tokens, mb = split.b_tokens;
    assert(split.valid && ma % 4 == 0 && ma + mb == m);
    constexpr int scales = H / 32, k = ds41::kTopK;
    constexpr int stride = 5376;
    static_assert(H == 5120 && scales == 160 && k == 6);
    static_assert(kMoeAgRowBytes == stride && kMoeAgScaleOffset == H);
    static_assert(kMoeAgEidsOffset == H + scales && kMoeAgRwOffset == H + scales + 24);

    // Independent rank-major AG allocations. Poison unused rank-3 rows and the
    // 48-byte tail of every row. The reference uses the legacy contiguous arrays.
    std::vector<uint8_t> a(ma * stride, 0xcd), b(((mb + 3) / 4) * 4 * stride, 0xcd);
    std::vector<uint8_t> fp8(m * H), sc(m * scales);
    std::vector<int32_t> ids(m * k);
    std::vector<float> weights(m * k);
    const auto pa = reinterpret_cast<uintptr_t>(a.data());
    const auto pb = reinterpret_cast<uintptr_t>(b.data());
    // Below 4096 the existing routed policies require explicit enablement.
    const int mode = m < 4096 ? 1 : -1;
    const bool tma = ds41::prefill_moe_tma::can_use_moe_tma_w1w3(
        m, H, 576, true, false, mode, pa, pa + H, 128);
    const bool p24d = ds41::prefill_w1w3_p24d::can_use_w1w3_p24d(
        m, H, 576, true, false, mode, pa, pa + H, true, 4096 * 6);
    assert(tma && p24d && should_use_zero_unpack(true, true, false, tma, true, ma, mb, H, pa, pb, true));
    for (int half = 0; half < 2; ++half) {
        const int rows = half ? mb : ma, q = (rows + 3) / 4;
        auto* buf = half ? b.data() : a.data();
        for (int r = 0; r < 4; ++r) {
            for (int i = 0; i < q && r * q + i < rows; ++i) {
                const int t = (half ? ma : 0) + r * q + i;
                auto* row = buf + (r * q + i) * stride;
                for (int j = 0; j < H; ++j) fp8[t * H + j] = static_cast<uint8_t>(t * 13 + j + (t >> 8));
                for (int j = 0; j < scales; ++j) sc[t * scales + j] = static_cast<uint8_t>(t + 3 * j);
                for (int j = 0; j < k; ++j) {
                    ids[t * k + j] = (t + j) % ds41::kNumRoutedExperts;
                    weights[t * k + j] = (t * k + j + 1) / 65536.0f;
                }
                std::memcpy(row, fp8.data() + t * H, H);
                std::memcpy(row + H, sc.data() + t * scales, scales);
                std::memcpy(row + 5280, ids.data() + t * k, 24);
                std::memcpy(row + 5304, weights.data() + t * k, 24);
            }
        }
    }
    // Check both shared input strides, all CSR slots and the actual routed
    // P24D/TMA resolver in reverse token order, including Ma-1, Ma and M-1.
    for (int t = m - 1; t >= 0; --t) {
        const auto* base = t < ma ? a.data() : b.data();
        const int off = compute_zero_unpack_row_offset_bytes(t < ma ? t : t - ma);
        const auto* routed = ds41::prefill_moe_tma::split_ag_row(a.data(), b.data(), t, ma, kMoeAgRowBytes);
        assert(routed == base + off);
        assert(std::memcmp(routed, fp8.data() + t * H, H) == 0);
        assert(std::memcmp(base + kMoeAgScaleOffset + off, sc.data() + t * scales, scales) == 0);
        assert(std::memcmp(base + off + kMoeAgEidsOffset, ids.data() + t * k, 24) == 0);
        assert(std::memcmp(base + off + kMoeAgRwOffset, weights.data() + t * k, 24) == 0);
    }
    assert(ds41::pingpong::detail::wire_sp_moe_ag_bytes(mb, 4) == 3 * b.size() / 4);
    // Three ranks send whole even strides: 8192 rows are 3 x 2732, not 3 x 2731.
    namespace pp = ds41::pingpong;
    assert(pp::detail::wire_sp_moe_ag_bytes(8192, 3) == 2ull * 2732 * pp::kSpMoeAgRowBytes);
    assert(pp::detail::wire_wo_a2a_bytes(8192, 3) == 2ull * 2732 * pp::kSpWoA2aRowBytes);
    assert(pp::detail::wire_w2_rs_bytes(8192, 5120, 3) == 2ull * 2732 * 5120 * 4);
    assert(pp::detail::wire_w2_rs_bytes(8191, 5120, 4) == 3ull * 2048 * 5120 * 4);
}

void test_wire_and_scratch() {
    using namespace ds41::pingpong;
    static_assert(kSpMoeAgRowBytes == 5376 && slot == 12u * 1024 * 1024);
    const auto s = compute_h16_asymmetric_split(16384, true, 3584, 9472, slot);
    assert(s.valid && s.a_tokens == 9344);
    const size_t bytes = (s.a_tokens / 4) * kSpMoeAgRowBytes;
    assert(slot - bytes == 24576 && bytes + 32 * kSpMoeAgRowBytes > slot);
    assert(compute_h16_asymmetric_split(16384, true, 3584, 9344, bytes - 1).a_tokens < 9344);
    constexpr int scratch = ds41::engram_dedup_p24d::kMaxEngramDedupChunk;
    static_assert(scratch == 2304);
    // The widest A half has quarters of 2,336 rows, more than the scratch holds: two even blocks each.
    for (int m0 = 0; m0 < s.a_tokens; m0 += 1168) {
        assert(ds41::runtime::engram_block_rows(m0, s.a_tokens, scratch, true) == 1168);
    }
    for (int mb : {2049, 2107, 2176}) { // unsharded: 2,048 rows and a short tail
        assert(ds41::runtime::engram_block_rows(0, mb, scratch, false) == 2048);
        assert(ds41::runtime::engram_block_rows(2048, mb, scratch, false) == mb - 2048);
    }
}

} // namespace

int main() {
    test_proposal_biases();
    test_cdfp16();
    test_eligibility();
    for (int m : {3584, 4081, 4096, 4155, 8142, 8192}) test_split_rows(m);
    test_wire_and_scratch();
    std::puts("[PASS] 30B proposal guards, CDFP16, split MoE-AG byte parity, wire and scratch bounds");
}
