// ============================================================================
// tests/test_tp2_layout_host.cpp — Standalone Host & ASan/UBSan Test Suite for
//   WORLD=2 (TP=2) Layout, Policy, Weight Geometry, 64-bit Inline W2 Scales,
//   Paired-32K Budget Cap, and W=4 / W=3 Zero-Regression Checks.
// ============================================================================

#include "ds41_config.h"
#include "ds41_inline_w2_scales.hpp"
#include "ds41_prefill_paired_32k.hpp"
#include "ds41_tp_layout.hpp"
#include "ds41_tp_policy.hpp"
#include "ds41_tp_weight_check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

using namespace ds41;

#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #c); \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

namespace {

void test_config_apst_keepalive() {
    static_assert(kEngramApstKeepaliveMs == 7, "APST keepalive must be 7 ms (below 25 ms Stage-1 cliff)");
    CHECK(kEngramApstKeepaliveMs >= 5 && kEngramApstKeepaliveMs <= 10);
    std::printf("[PASS] test_config_apst_keepalive (kEngramApstKeepaliveMs=%d)\n", kEngramApstKeepaliveMs);
}

void test_tp2_geometry_and_peers() {
    CHECK(tp::runtime_supports_world(2) && tp::runtime_supports_world(2, true));
    CHECK(tp::runtime_supports_world(4) && !tp::runtime_supports_world(3) && tp::runtime_supports_world(3, true));
    CHECK(tp::ring_world(2) && tp::ring_world(3) && tp::ring_world(4) && !tp::ring_world(1) && !tp::ring_world(5));
    CHECK(tp::sp_capable(2) && tp::sp_capable(3) && tp::sp_capable(4) && !tp::sp_capable(1));
    CHECK(tp::sp_layout_world(2) == 2 && tp::sp_layout_world(3) == 3 && tp::sp_layout_world(4) == 4 &&
          tp::sp_layout_world(1) == 4);

    // Exact even TP=2 dimensions (zero rank residue).
    for (int r = 0; r < 2; ++r) {
        CHECK(tp::group_range(r, 2) == (tp::Range{r * 4, (r + 1) * 4}));
        CHECK(tp::head_range(r, 2) == (tp::Range{r * 32, (r + 1) * 32}));
        CHECK(tp::wq_b_rows(r, 2) == (tp::Range{r * 16384, (r + 1) * 16384}));
        CHECK(tp::o_mid_range(r, 2) == (tp::Range{r * 4096, (r + 1) * 4096}));
        CHECK(tp::moe_inter_range(r, 2) == (tp::Range{r * 1152, (r + 1) * 1152}));
        CHECK(tp::vocab_range(r, 2) == (tp::Range{r * 64640, (r + 1) * 64640}));
        CHECK(tp::hidden_range(r, 2) == (tp::Range{r * 2560, (r + 1) * 2560}));
        CHECK(tp::q_lora_range(r, 2) == (tp::Range{r * 640, (r + 1) * 640}));
        CHECK(tp::kv_latent_range(r, 2) == (tp::Range{r * 256, (r + 1) * 256}));
        CHECK(tp::engram_wkv_range(r, 2) == (tp::Range{r * 12800, (r + 1) * 12800}));
        CHECK(tp::wob_slice_cols<2>(r, 4096, tp::kOMidDim) == 4096);
    }
    CHECK(tp::max_heads(2) == 32 && tp::max_attn_shard(2).o_mid == 4096 && tp::max_attn_shard(2).q_rows == 16384);
    CHECK(tp::num_head16_windows(32) == 1 && tp::head16_window(32, 0).tiles == 2 && tp::head16_window(32, 0).heads == 16);

    // Engram 12/24 columns = exact [4, 4, 4] per n-gram order on both TP=2 ranks.
    int cols[2] = {};
    int per_order[3][2] = {};
    for (int h = 0; h < tp::kEngramHashCols; ++h) {
        const int o = tp::engram_owner(h, 2);
        CHECK(o == 0 || o == 1);
        ++cols[o];
        ++per_order[h / 8][o];
    }
    for (int r = 0; r < 2; ++r) {
        CHECK(cols[r] == 12);
        for (int n = 0; n < 3; ++n) CHECK(per_order[n][r] == 4);
    }

    // Bounded peer_rank / peer_index for W=2.
    CHECK(tp::num_peers(2) == 1);
    CHECK(tp::peer_rank(0, 0, 2) == 1 && tp::peer_rank(1, 0, 2) == 0);
    CHECK(tp::peer_rank(0, 1, 2) == -1 && tp::peer_rank(1, 1, 2) == -1 && tp::peer_rank(0, -1, 2) == -1);
    CHECK(tp::peer_rank(2, 0, 2) == -1 && tp::peer_rank(-1, 0, 2) == -1);
    CHECK(tp::peer_index(0, 1, 2) == 0 && tp::peer_index(1, 0, 2) == 0);
    CHECK(tp::peer_index(0, 0, 2) == -1 && tp::peer_index(1, 1, 2) == -1);
    CHECK(tp::peer_index(0, 2, 2) == -1 && tp::peer_index(2, 0, 2) == -1);

    // CyclicRows<2> bijection & first(off, rank).
    for (int m = 0; m < 512; ++m) {
        const int own = tp::CyclicRows<2>::owner(m);
        const int sl  = tp::CyclicRows<2>::slot(m);
        CHECK(own == (m & 1) && sl == (m >> 1));
        CHECK(tp::CyclicRows<2>::row(sl, own) == m);
    }
    for (int off = 0; off <= 64; ++off) {
        for (int r = 0; r < 2; ++r) {
            const int f = tp::CyclicRows<2>::first(off, r);
            CHECK(tp::CyclicRows<2>::row(f, r) >= off);
            if (f > 0) CHECK(tp::CyclicRows<2>::row(f - 1, r) < off);
        }
    }

    // Canonical sum order at W=2, W=3, W=4.
    const float a = 1.0e8f, b = -1.0e8f, c = 0.25f, d = 3.0f;
    CHECK(tp::canonical_sum(a, b, 99.0f, 99.0f, 2) == 0.0f);
    CHECK(tp::canonical_sum(a, c, 99.0f, 99.0f, 2) == (a + c));
    CHECK(tp::canonical_sum(a, b, c, d, 4) == (a + b) + (c + d));
    CHECK(tp::canonical_sum(a, b, c, 99.0f, 3) == 0.25f);
    std::printf("[PASS] test_tp2_geometry_and_peers\n");
}

void test_tp2_sp_stride_and_ced() {
    // Audit sp_stride(rows, 2) across all 1..2048 plus key chunk sizes:
    // stride must ALWAYS be even so no 2:1 KV compression pair straddles rank 0 and rank 1.
    std::vector<int64_t> sizes;
    for (int64_t m = 1; m <= 2048; ++m) sizes.push_back(m);
    for (int64_t m : {4095, 4096, 4097, 8191, 8192, 8193, 16383, 16384, 32768}) sizes.push_back(m);

    int64_t prev_pad = 0;
    for (int64_t m : sizes) {
        const int64_t s = tp::sp_stride(m, 2);
        const int64_t pad = tp::sp_pad_rows(m, 2);
        CHECK(s > 0 && (s % 2) == 0);
        CHECK(pad == 2 * s && pad >= m && pad <= m + 3);
        CHECK(pad >= prev_pad);
        prev_pad = pad;

        const tp::Range r0 = tp::sp_rows(m, 0, 2);
        const tp::Range r1 = tp::sp_rows(m, 1, 2);
        CHECK(r0.begin() == 0 && r0.end() == r1.begin() && r1.end() == m);
        CHECK(r0.size() <= s && r1.size() <= s);
        if (r0.end() != m) CHECK((r0.end() % 2) == 0); // 2:1 KV pair never split across ranks!
    }
    CHECK(tp::sp_stride(0, 2) == 0 && tp::sp_stride(-5, 2) == 0);
    CHECK(tp::sp_stride(6, 2) == 4 && tp::sp_rows(6, 0, 2).size() == 4 && tp::sp_rows(6, 1, 2).size() == 2);
    CHECK(tp::sp_stride(8193, 2) == 4098 && tp::sp_rows(8193, 0, 2).size() == 4098 && tp::sp_rows(8193, 1, 2).size() == 4095);
    CHECK(tp::sp_stride(16384, 2) == 8192 && tp::sp_rows(16384, 0, 2).size() == 8192 && tp::sp_rows(16384, 1, 2).size() == 8192);

    // CED tail gathers at any offset must fit within sp_alloc_rows(m, 2).
    for (int64_t m : {64, 512, 1025, 2048, 8192, 16384}) {
        const int64_t alloc = tp::sp_alloc_rows(m, 2);
        CHECK(alloc % 4 == 0);
        for (int64_t off = 0; off < m; ++off) {
            CHECK(off + 2 * tp::sp_stride(m - off, 2) <= alloc);
        }
    }

    // Half-alignment property for ping-pong / paired-32k splits at W=2.
    const int q = tp::sp_half_align(2);
    CHECK(q == 4);
    for (int m = 16; m <= 64; ++m) {
        for (int a = q; a < m; a += q) {
            CHECK(tp::sp_pad_rows(a, 2) == a);
            CHECK(a + tp::sp_pad_rows(m - a, 2) == tp::sp_pad_rows(m, 2));
            CHECK(tp::sp_stride(a, 2) + tp::sp_stride(m - a, 2) == tp::sp_stride(m, 2));
        }
    }

    // Zero regression on W=4 and W=3.
    for (int64_t m = 1; m <= 256; ++m) {
        CHECK(tp::sp_stride(m, 4) == (m + 3) / 4);
        CHECK(tp::sp_stride(m, 3) % 2 == 0 && tp::sp_pad_rows(m, 3) >= m && tp::sp_pad_rows(m, 3) <= m + 5);
    }
    std::printf("[PASS] test_tp2_sp_stride_and_ced\n");
}

void test_tp2_feature_policy() {
    using P = tp::TpFeaturePolicy;
    const P p4 = tp::tp_feature_policy(4);
    const P p3 = tp::tp_feature_policy(3);
    const P p2 = tp::tp_feature_policy(2);
    const P p1 = tp::tp_feature_policy(1);

    // W=4 and W=3 zero regression.
    CHECK(tp::num_features_off(p4) == 0 && tp::features_off(p4).empty());
    CHECK(tp::num_features_off(p3) == 11 && !p3.even_sp_a2a && !p3.gumbel_1ag && p3.sp_prefill && p3.gpu_ring && p3.direct_mr);
    CHECK(!p1.sp_prefill && !p1.gpu_ring && !p1.direct_mr && !p1.even_sp_a2a);

    // W=2 enables ring collectives, sequence parallel, even_sp_a2a, and c1_t1.
    CHECK(p2.sp_prefill && p2.sparse_engram && p2.gpu_ring && p2.direct_mr);
    CHECK(p2.fused_mhc_epilogue && p2.mhc_behind_ar && p2.sharded_mhc && p2.gpu_merge);
    CHECK(p2.sharded_qkv && p2.sharded_engram && p2.sharded_main_proj && p2.sharded_indexer && p2.sharded_reads());
    CHECK(p2.lmhead_g16 && p2.sampled_tree && p2.rdma_ctrl && p2.l20_ckpt && p2.vision_roce_bcast);
    CHECK(p2.even_sp_a2a && p2.c1_t1);

    // W=4-only features remain strictly gated off at W=2.
    CHECK(p2.gumbel_1ag && !p2.wormhole && !p2.shortlist_1ag && !p2.compact_engram && !p2.cyclic4_tail);
    CHECK(!p2.prefill_indexer && !p2.cqsp64_gather && !p2.joint_w2 && !p2.vision_tp);

    // Width-dependent features track the loaded pack width cleanly.
    CHECK(p2.lpt_moe == moe_w2::lpt_width(1152));
    CHECK(p2.dspark_fast_moe == moe_w2::dspark_width(1152));
    CHECK(p2.w1w3_pipe == prefill_moe::has_tile_kernels(1152));
    CHECK(p2.split_prefill == prefill_moe::has_tile_kernels(1152));

    // Unified TpTopologySpec & NvmeOffloadSpec invariants across W in {1, 2, 3, 4}
    {
        const auto t1 = tp::TpTopologySpec::for_world(1);
        const auto t2 = tp::TpTopologySpec::for_world(2);
        const auto t3 = tp::TpTopologySpec::for_world(3);
        const auto t4 = tp::TpTopologySpec::for_world(4);
        CHECK(t1.valid && !t1.uses_rdma && !t1.ring_world && t1.nvme_offload && t1.default_lazy_vision && !t1.default_z2b_mxfp8);
        CHECK(t1.inter_per_rank == kInter1 && t1.local_heads(0) == kLocalHeads1 && t1.vocab_rows(0) == kVocabRows1);
        CHECK(t1.offload.active && t1.offload.slot_bytes == (18ULL << 20) &&
              t1.offload.mdts_w13_chunks == 96u && t1.offload.mdts_w2_chunks == 48u &&
              t1.offload.min_layer_cap == 72u && t1.offload.default_avg_cap == 130u &&
              t1.offload.default_prefill_chunk == 16384 && t1.default_prefill_chunk == 16384);
        // The specs are temporaries at most call sites, so a reference to their geometry would dangle.
        static_assert(!std::is_reference_v<decltype(tp::NvmeOffloadSpec::for_world(2).blob_offsets())>);
        CHECK(p1.lmhead_g16 && p1.sampled_tree && p1.l20_ckpt && p1.c1_t1 && !p1.uses_rdma && p1.nvme_offload);
        CHECK(!p1.sharded_mhc && !p1.mhc_behind_ar && !p1.fused_mhc_epilogue);

        CHECK(t2.valid && t2.uses_rdma && t2.ring_world && t2.nvme_offload && t2.default_lazy_vision && !t2.default_z2b_mxfp8);
        CHECK(t2.inter_per_rank == kInter2 && t2.local_heads(0) == kLocalHeads2 && t2.vocab_rows(0) == kVocabRows2);
        CHECK(t2.offload.active && t2.offload.slot_bytes == (9ULL << 20) &&
              t2.offload.mdts_w13_chunks == 48u && t2.offload.mdts_w2_chunks == 24u &&
              t2.offload.min_layer_cap == 192u && t2.offload.default_avg_cap == 267u &&
              t2.offload.default_prefill_chunk == 16384 && t2.default_prefill_chunk == 16384);

        CHECK(t3.valid && t3.uses_rdma && !t3.nvme_offload && !t3.offload.active && t3.default_z2b_mxfp8);
        CHECK(t3.inter_per_rank == kInter3 && t3.local_heads(0) == 24 && t3.local_heads(2) == 16);
        CHECK(t4.valid && t4.uses_rdma && !t4.nvme_offload && !t4.offload.active && t4.default_z2b_mxfp8);
        CHECK(t4.inter_per_rank == kInter4 && t4.local_heads(0) == kLocalHeads4 && t4.vocab_rows(0) == kVocabRows4);
        CHECK(tp::TpTopologySpec::supports_width(2304) && tp::TpTopologySpec::supports_width(1152) &&
              tp::TpTopologySpec::supports_width(768) && tp::TpTopologySpec::supports_width(576));
    }

    // Boot-log feature name count matches num_features_off for every world.
    for (int w = 0; w <= 5; ++w) {
        const P p = tp::tp_feature_policy(w);
        const std::string off = tp::features_off(p);
        int count = 0;
        if (!off.empty()) {
            count = 1;
            for (size_t pos = 0; (pos = off.find(", ", pos)) != std::string::npos; pos += 2) ++count;
        }
        CHECK(count == tp::num_features_off(p));
    }
    std::printf("[PASS] test_tp2_feature_policy (W=4 off=%d, W=3 off=%d, W=2 off=%d)\n",
                tp::num_features_off(p4), tp::num_features_off(p3), tp::num_features_off(p2));
}

tp::Fp8Dims fp8(int64_t rows, int64_t cols) { return {rows, cols, rows / 32, cols / 32, true}; }

tp::LayerShardDims make_tp2_layer(bool attn_sharded, bool wo_b_sharded, bool shared_full) {
    const tp::AttnShard a = tp::attn_shard(0, 2);
    tp::LayerShardDims d{};
    d.wq_b_rows    = attn_sharded ? a.q_rows : kNumHeads * kHeadDim;
    d.wo_a_rows    = attn_sharded ? a.o_mid : tp::kOMidDim;
    d.wo_b_cols    = (attn_sharded || wo_b_sharded) ? a.o_mid : tp::kOMidDim;
    d.sink_elems   = attn_sharded ? a.heads : kNumHeads;
    d.expert_inter = 1152;
    const int64_t sh = shared_full ? kMoeInterSize : 1152;
    d.shared_w1 = d.shared_w3 = fp8(sh, kHiddenSize);
    d.shared_w2 = fp8(kHiddenSize, sh);
    return d;
}

void test_tp2_weight_checks() {
    // High-level validate_tp_weight_geometry across W=1..4.
    CHECK(tp::validate_tp_weight_geometry(0, 2, 1152, 32, 64640, 12) == nullptr);
    CHECK(tp::validate_tp_weight_geometry(1, 2, 1152, 32, 64640, 12) == nullptr);
    CHECK(tp::validate_tp_weight_geometry(2, 2, 1152, 32, 64640, 12) != nullptr);
    CHECK(tp::validate_tp_weight_geometry(0, 2, 576, 32, 64640, 12) != nullptr);
    CHECK(tp::validate_tp_weight_geometry(0, 2, 1152, 16, 64640, 12) != nullptr);
    CHECK(tp::validate_tp_weight_geometry(0, 2, 1152, 32, 32320, 12) != nullptr);
    CHECK(tp::validate_tp_weight_geometry(0, 2, 1152, 32, 64640, 6) != nullptr);
    CHECK(tp::validate_tp_weight_geometry(0, 4, 576, 16, 32320, 6) == nullptr);
    CHECK(tp::validate_tp_weight_geometry(2, 3, 768, 16, 43072, 8) == nullptr);

    // Layer shard checks for W=2: full attn, encoder wo_b-only sharded, decoder full sharded, shared sharded/rep.
    for (int r = 0; r < 2; ++r) {
        for (bool attn_sh : {false, true}) {
            for (bool wob_sh : {false, true}) {
                for (bool sh_full : {false, true}) {
                    const auto ok = make_tp2_layer(attn_sh, wob_sh, sh_full);
                    CHECK(tp::check_layer_shards(ok, r, 2) == nullptr);
                }
            }
        }
        auto bad_inter = make_tp2_layer(false, false, false);
        bad_inter.expert_inter = 576;
        CHECK(tp::check_layer_shards(bad_inter, r, 2) != nullptr);
        bad_inter.expert_inter = 768;
        CHECK(tp::check_layer_shards(bad_inter, r, 2) != nullptr);

        auto bad_sink = make_tp2_layer(true, true, false);
        bad_sink.sink_elems = kNumHeads; // mismatched with sharded wq_b
        CHECK(tp::check_layer_shards(bad_sink, r, 2) != nullptr);
    }

    // W=4 rejects TP=2 (1152-wide) and TP=3 (768-wide) packs cleanly.
    auto tp2_on_tp4 = make_tp2_layer(false, false, false);
    CHECK(tp::check_layer_shards(tp2_on_tp4, 0, 4) != nullptr);

    // Shared layout consistency across layers at W=2.
    CHECK(tp::check_same_shared_layout(1152, 1152, 2) == nullptr);
    CHECK(tp::check_same_shared_layout(2304, 2304, 2) == nullptr);
    CHECK(tp::check_same_shared_layout(1152, 2304, 2) != nullptr);

    // Vocab offset and cert header checks at W=2.
    CHECK(tp::head_vocab_offset(64640, 0, 2) == 0);
    CHECK(tp::head_vocab_offset(64640, 1, 2) == 64640);
    CHECK(tp::head_vocab_offset(kVocabSize, 1, 2) == 0);
    CHECK(tp::head_vocab_offset(32320, 0, 2) == -1);
    CHECK(tp::head_vocab_offset(43104, 0, 2) == -1);
    for (int r = 0; r < 2; ++r) {
        const tp::Range v = tp::vocab_range(r, 2);
        CHECK(tp::check_cert_header(kVocabSize, v.size(), v.begin(), r, 2, r, 2) == nullptr);
        CHECK(tp::check_cert_header(kVocabSize, v.size(), v.begin(), r ^ 1, 2, r, 2) != nullptr);
        CHECK(tp::check_cert_header(kVocabSize, v.size(), v.begin(), r, 4, r, 2) != nullptr);
        CHECK(tp::check_cert_header(kVocabSize, v.size() - 32, v.begin(), r, 2, r, 2) != nullptr);
    }
    std::printf("[PASS] test_tp2_weight_checks\n");
}

// Standalone exact encoder matching ds41::ref::encode_ue8m0_scales_hybrid / ds41_pack.py.
std::vector<uint8_t> encode_hybrid_scales_local(const uint8_t* raw, int rows, int cols) {
    std::vector<uint8_t> out;
    const int bit1_bytes = (cols + 7) / 8;
    const int bit2_bytes = (cols + 3) / 4;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = raw + static_cast<size_t>(r) * static_cast<size_t>(cols);
        uint8_t mn = row[0], mx = row[0];
        for (int c = 1; c < cols; ++c) {
            if (row[c] < mn) mn = row[c];
            if (row[c] > mx) mx = row[c];
        }
        const unsigned span = static_cast<unsigned>(mx) - static_cast<unsigned>(mn);
        if (span <= 1u) {
            out.push_back(1u);
            out.push_back(mn);
            const size_t base_off = out.size();
            out.resize(base_off + static_cast<size_t>(bit1_bytes), 0u);
            for (int c = 0; c < cols; ++c) {
                if (row[c] != mn) out[base_off + static_cast<size_t>(c >> 3)] |= static_cast<uint8_t>(1u << (c & 7));
            }
        } else if (span <= 3u) {
            out.push_back(2u);
            out.push_back(mn);
            const size_t base_off = out.size();
            out.resize(base_off + static_cast<size_t>(bit2_bytes), 0u);
            for (int c = 0; c < cols; ++c) {
                const uint8_t delta = static_cast<uint8_t>(row[c] - mn);
                out[base_off + static_cast<size_t>(c >> 2)] |= static_cast<uint8_t>(delta << ((c & 3) * 2));
            }
        } else {
            out.push_back(0u);
            out.insert(out.end(), row, row + cols);
        }
    }
    return out;
}

void test_inline_w2_u64_0ulp() {
    using namespace ds41::inline_w2_u64;
    static_assert(kScales == 36u, "TP=2 W2 has 1152 / 32 = 36 scale columns");
    static_assert(!needs_u64(18u) && !needs_u64(23u) && needs_u64(24u) && needs_u64(36u) && !needs_u64(56u));

    uint64_t word = 0ULL;
    uint8_t decoded[kScales]{};

    // 1. Every single delta bit position 0..35 and boundary bases (0, 127, 254, 255).
    for (unsigned base : {0u, 1u, 127u, 254u, 255u}) {
        CHECK(pack(static_cast<uint8_t>(base), 0ULL, word));
        CHECK(is_inline(word) && decode(word, decoded));
        for (unsigned j = 0; j < kScales; ++j) CHECK(decoded[j] == base);

        for (unsigned bit = 0; bit < kScales; ++bit) {
            const uint64_t mask = uint64_t{1} << bit;
            const bool ok = pack(static_cast<uint8_t>(base), mask, word);
            CHECK(ok == (base != 255u));
            if (!ok) continue;
            CHECK(is_inline(word) && decode(word, decoded));
            for (unsigned j = 0; j < kScales; ++j) {
                CHECK(decoded[j] == base + (j == bit ? 1u : 0u));
            }
            // Verify InlineW2Scale64 struct accessors and fast 9-word unpack!
            const InlineW2Scale64<36> desc{word};
            CHECK(desc.is_inline() && desc.base() == base && desc.deltas() == mask);
            uint32_t packed9[9]{};
            unpack_9_words(word, packed9);
            for (unsigned w = 0; w < 9u; ++w) {
                CHECK(packed9[w] == unpack_4sc_word(word, w));
                for (unsigned lane = 0; lane < 4u; ++lane) {
                    const uint8_t b = static_cast<uint8_t>((packed9[w] >> (lane * 8u)) & 0xFFu);
                    CHECK(b == decoded[w * 4u + lane]);
                }
            }
        }
    }

    // Reject illegal masks, reserved bits, and base=255 with non-zero delta.
    CHECK(!pack(0u, kMask + 1ULL, word));
    CHECK(!decode(uint64_t{1} << 44, decoded)); // reserved bit 44
    CHECK(!decode(uint64_t{1} << 62, decoded)); // reserved bit 62
    CHECK(!decode((uint64_t{255} << kScales) | 1ULL, decoded));

    // 2. Full 5120-row mixed hybrid (1-bit / 2-bit / raw) 0-ULP round-trip with both encode() and encode_from_hybrid()!
    constexpr int kRows = 5120;
    std::vector<uint8_t> raw(static_cast<size_t>(kRows) * kScales);
    std::mt19937_64 rng(20261223ULL);
    for (int i = 0; i < kRows; ++i) {
        const int span = (i % 10 != 0) ? 1 : ((i % 20 == 0) ? 3 : 12);
        const unsigned base = static_cast<unsigned>(rng() % (256u - static_cast<unsigned>(span)));
        for (unsigned j = 0; j < kScales; ++j) {
            const unsigned d = (j == 0) ? 0u : ((j == kScales - 1) ? static_cast<unsigned>(span)
                                                                    : static_cast<unsigned>(rng() % (span + 1)));
            raw[static_cast<size_t>(i) * kScales + j] = static_cast<uint8_t>(base + d);
        }
    }
    const auto hybrid_bytes = encode_hybrid_scales_local(raw.data(), kRows, static_cast<int>(kScales));
    const uint8_t* bytes = hybrid_bytes.data();
    const size_t total_bytes = hybrid_bytes.size();

    size_t off = 0;
    for (int i = 0; i < kRows; ++i) {
        const uint8_t* row = raw.data() + static_cast<size_t>(i) * kScales;
        const unsigned mode = bytes[off];
        const size_t len = (mode == 1u) ? (2u + (kScales + 7u) / 8u)
                                        : ((mode == 2u) ? (2u + (kScales * 2u + 7u) / 8u) : (1u + kScales));
        uint64_t w_raw = 0ULL, w_hyb = 0ULL;
        CHECK(encode(row, off, w_raw));
        CHECK(encode_from_hybrid(bytes, off, total_bytes, w_hyb));
        CHECK(w_raw == w_hyb);
        CHECK(is_inline(w_raw) == (mode == 1u));
        if (mode != 1u) {
            CHECK(w_raw == (kFallback | static_cast<uint64_t>(off)));
            CHECK(InlineW2Scale64<36>{w_raw}.fallback_offset() == off);
        }
        CHECK(decode(w_raw, decoded, bytes, total_bytes));
        CHECK(std::memcmp(row, decoded, kScales) == 0);

        if (is_inline(w_raw)) {
            uint32_t packed9[9]{};
            unpack_9_words(w_raw, packed9);
            for (unsigned c = 0; c < kScales; ++c) {
                const uint8_t b = static_cast<uint8_t>((packed9[c / 4u] >> ((c % 4u) * 8u)) & 0xFFu);
                CHECK(b == row[c]);
            }
        } else {
            // Exact truncation boundary test on fallback decoding.
            CHECK(decode(w_raw, decoded, bytes, off + len));
            CHECK(std::memcmp(row, decoded, kScales) == 0);
            CHECK(!decode(w_raw, decoded, bytes, off + len - 1));
        }
        off += len;
    }
    CHECK(off == total_bytes);

    // 3. Also verify generic InlineW2Scale64<24> (e.g. TP=3 24-scale rows).
    {
        uint8_t row24[24]{}, dec24[24]{};
        for (unsigned j = 0; j < 24u; ++j) row24[j] = static_cast<uint8_t>(120u + (j & 1u));
        uint64_t w24 = 0ULL;
        CHECK(InlineW2Scale64<24>::encode(row24, 0, w24));
        CHECK(InlineW2Scale64<24>{w24}.is_inline());
        CHECK(InlineW2Scale64<24>::decode(w24, dec24));
        CHECK(std::memcmp(row24, dec24, 24u) == 0);
    }

    // 4. Zero regression on 32-bit ds41::inline_w2 (kScales = 18 for TP=4).
    {
        uint32_t w32 = 0u;
        uint8_t r18[ds41::inline_w2::kScales]{}, d18[ds41::inline_w2::kScales]{};
        for (unsigned j = 0; j < ds41::inline_w2::kScales; ++j) r18[j] = static_cast<uint8_t>(126u + (j & 1u));
        CHECK(ds41::inline_w2::encode(r18, 0, w32) && ds41::inline_w2::is_inline(w32));
        CHECK(ds41::inline_w2::decode(w32, d18));
        CHECK(std::memcmp(r18, d18, ds41::inline_w2::kScales) == 0);
    }
    std::printf("[PASS] test_inline_w2_u64_0ulp (36 scales, %d rows 0-ULP verified)\n", kRows);
}

void test_paired_32k_tp2_cap_and_engram() {
    using namespace ds41::paired_32k;

    // W=4 and W=3 caps unchanged at 200 MiB.
    static_assert(kMaxExtraScratchBudgetMiB == 200ULL);
    CHECK(max_extra_scratch_budget_mib(4) == 200ULL);
    CHECK(max_extra_scratch_budget_mib(3) == 200ULL);
    CHECK(max_extra_scratch_budget_mib(2) == kMaxExtraScratchBudgetTp2MiB);

    const auto sb4 = compute_scratch_bytes(kFullChunkTokens, 576, 576, 4);
    const auto sb3 = compute_scratch_bytes(kFullChunkTokens, 768, 768, 3);
    const auto sb2_sh = compute_scratch_bytes(kFullChunkTokens, 1152, 1152, 2);
    const auto sb2_rep = compute_scratch_bytes(kFullChunkTokens, 1152, 2304, 2);
    const auto sb2_over = compute_scratch_bytes(kFullChunkTokens, 1152, 3072, 2);

    CHECK(sb4.within_hard_cap() && sb4.hard_cap_mib() == 200ULL && sb4.total_mib() <= 175ULL);
    CHECK(sb3.within_hard_cap() && sb3.hard_cap_mib() == 200ULL && sb3.total_mib() <= 200ULL);
    CHECK(sb2_sh.within_hard_cap() && sb2_sh.hard_cap_mib() == kMaxExtraScratchBudgetTp2MiB);
    CHECK(sb2_sh.total_mib() >= 245ULL && sb2_sh.total_mib() <= 260ULL);
    CHECK(sb2_rep.within_hard_cap() && sb2_rep.total_mib() >= 265ULL && sb2_rep.total_mib() <= 275ULL);
    CHECK(!sb2_over.within_hard_cap());

    // Exact RAM floor boundary checks for W=2.
    const uint64_t need = sb2_sh.total_mib();
    const uint64_t peak = sb2_sh.boot_peak_mib();
    CHECK(!sb2_sh.fits_ram_floor(0ULL, 3072ULL, false));
    CHECK(!sb2_sh.fits_ram_floor(ds41::paired_32k::kHardMinFreeRamMiB + need - 1ULL, 0ULL, false));
    CHECK(sb2_sh.fits_ram_floor(ds41::paired_32k::kHardMinFreeRamMiB + need, 0ULL, false));
    CHECK(!sb2_sh.fits_ram_floor(ds41::paired_32k::kHardMinFreeRamMiB + peak - 1ULL, 0ULL, true));
    CHECK(sb2_sh.fits_ram_floor(ds41::paired_32k::kHardMinFreeRamMiB + peak, 0ULL, true));

    // Paired32kEngramSplit bijection & disjoint local-Q layout at world=2.
    for (int32_t m2 : {8193, 9001, 12287, 16383, 16384}) {
        const int32_t m1 = 16384;
        const int32_t ma1 = 8192;
        const int32_t ma2 = ((m2 / 2) & ~3);
        const Paired32kEngramSplit sp{m1, ma1, m2, ma2, 2};
        CHECK(sp.valid());
        CHECK(sp.sp_rows_for_rank(0) + sp.sp_rows_for_rank(1) == m1 + m2);

        std::array<std::vector<int32_t>, 2> seen;
        for (int r = 0; r < 2; ++r) {
            seen[static_cast<size_t>(r)].assign(static_cast<size_t>(sp.sp_rows_for_rank(r)), -1);
        }
        for (int32_t tok = 0; tok < m1 + m2; ++tok) {
            uint32_t q = 99u, lm = 999999u;
            sp.map_tok(static_cast<uint32_t>(tok), q, lm);
            CHECK(q < 2u && static_cast<int32_t>(lm) < sp.sp_rows_for_rank(static_cast<int32_t>(q)));
            CHECK(seen[q][lm] == -1);
            seen[q][lm] = tok;
        }
        const auto ql = plan_disjoint_local_q_layout(ma1, m1 - ma1, ma2, m2 - ma2, 16384, 2);
        CHECK(ql.valid && ql.total_rows <= 16384u);
    }

    std::printf("[PASS] test_paired_32k_tp2_cap_and_engram (W2 sh=%llu MiB, rep=%llu MiB, cap=%llu MiB)\n",
                static_cast<unsigned long long>(sb2_sh.total_mib()),
                static_cast<unsigned long long>(sb2_rep.total_mib()),
                static_cast<unsigned long long>(sb2_sh.hard_cap_mib()));
}

} // namespace

int main() {
    test_config_apst_keepalive();
    test_tp2_geometry_and_peers();
    test_tp2_sp_stride_and_ced();
    test_tp2_feature_policy();
    test_tp2_weight_checks();
    test_inline_w2_u64_0ulp();
    test_paired_32k_tp2_cap_and_engram();
    std::printf("[ALL PASS] test_tp2_layout_host\n");
    return 0;
}
