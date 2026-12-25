// tests/test_cqsp64_enc_host.cpp — Pass 15M Host Unit Tests for Encoder-Only
//   L0..L19 CQSP-64 Attention, 528 B MXFP8 kv_win Wire, and 356 B Local-Pair comp_kv.

#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_tp_policy.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_pass = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
        ++g_pass;                                                                \
    } while (0)

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rand_sym(uint32_t& s, float scale) {
    const float u = static_cast<float>(xorshift32(s) & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    return (u * 2.0f - 1.0f) * scale;
}

void test_kv_win_528b_mxfp8_exact_roundtrip() {
    using namespace ds41::prefill_cqsp64;

    CHECK(kKvWinMxfp8DataBytes == 512);
    CHECK(kKvWinMxfp8ScaleBytes == 16);
    CHECK(kKvWinMxfp8RowBytes == 528);
    CHECK(kKvWinMxfp8RowU4 == 33);
    CHECK((kKvWinMxfp8RowBytes % 16) == 0);

    // 4.45x wire shrink vs legacy 2,352 B/row qkv_ag
    const double shrink = 2352.0 / static_cast<double>(kKvWinMxfp8RowBytes);
    CHECK(shrink > 4.45 && shrink < 4.46);

    uint32_t rng = 0x15A1528Bu;
    constexpr int kRows = 64;
    for (int r = 0; r < kRows; ++r) {
        std::vector<uint16_t> bf_in(512);
        const float row_scale = (r == 0) ? 0.0f : (r == 1 ? 1e-6f : (r == 2 ? 600.0f : std::pow(10.0f, rand_sym(rng, 2.5f))));
        for (int d = 0; d < 512; ++d) {
            float v = (r == 3 && (d & 31) == 0) ? 448.0f : rand_sym(rng, row_scale);
            bf_in[d] = host_f32_to_bf16_rn(v);
        }

        // Reference scalar block-32 QDQ (exact match to rt_kv_win_norm_rope_fp8qdq_kernel lines 4030-4038)
        std::vector<uint16_t> ref_bf(512);
        for (int blk = 0; blk < 16; ++blk) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = std::fmax(amax, std::fabs(host_bf16_to_f32(bf_in[blk * 32 + i])));
            }
            const uint8_t s = host_ue8m0_from_amax_fp8(amax);
            const float sc = host_ue8m0_to_float(s);
            const float inv_s = host_ue8m0_to_inv_float(s);
            for (int i = 0; i < 32; ++i) {
                const float v = host_bf16_to_f32(bf_in[blk * 32 + i]);
                const uint8_t q = host_float_to_fp8_e4m3(std::fmax(-448.0f, std::fmin(448.0f, v * inv_s)));
                ref_bf[blk * 32 + i] = host_f32_to_bf16_rn(host_fp8_e4m3_to_float(q) * sc);
            }
        }

        // Packed 528 B wire round-trip
        uint8_t wire[kKvWinMxfp8RowBytes];
        std::memset(wire, 0xA5, sizeof(wire));
        host_kv_win_pack_528b(bf_in.data(), wire);

        std::vector<uint16_t> got_bf(512);
        host_kv_win_unpack_528b(wire, got_bf.data());

        int diffs = 0;
        for (int d = 0; d < 512; ++d) {
            if (got_bf[d] != ref_bf[d]) ++diffs;
        }
        CHECK(diffs == 0);

        // Idempotence: repacking the dequantized BF16 keeps exact values!
        uint8_t wire2[kKvWinMxfp8RowBytes];
        host_kv_win_pack_528b(got_bf.data(), wire2);
        std::vector<uint16_t> got_bf2(512);
        host_kv_win_unpack_528b(wire2, got_bf2.data());
        int diffs2 = 0;
        for (int d = 0; d < 512; ++d) {
            if (got_bf2[d] != got_bf[d]) ++diffs2;
        }
        CHECK(diffs2 == 0);
    }
}

void test_comp_kv_356b_local_pair_exact() {
    using namespace ds41::prefill_cqsp64;

    CHECK(kCompKvPairFp4Bytes == 288);
    CHECK(kCompKvPairIdxKBytes == 68);
    CHECK(kCompKvPairWireBytes == 356);
    CHECK(kCompKvPairWireU32 == 89);

    // 11.5x wire shrink vs FP32 ckv(2048B) + cscore(4B) = 2052 B/row -> 178 B/row
    const double shrink = 2052.0 / (static_cast<double>(kCompKvPairWireBytes) / 2.0);
    CHECK(shrink > 11.52 && shrink < 11.54);

    // Preconditions for local-pair 2:1 comp_kv
    std::vector<int32_t> slots(16, 3);
    std::vector<int32_t> pos(16);
    for (int i = 0; i < 16; ++i) pos[i] = 100 + i; // even start, M=16, M_sp_stride=4 (even)
    CHECK(can_use_local_pair_comp_kv(true, 4, 2, 16, 4, slots.data(), pos.data(), false, false));
    // Reject odd start position
    for (int i = 0; i < 16; ++i) pos[i] = 101 + i;
    CHECK(!can_use_local_pair_comp_kv(true, 4, 2, 16, 4, slots.data(), pos.data(), false, false));
    // Reject odd M_sp_stride (pair straddles rank boundary!)
    for (int i = 0; i < 12; ++i) pos[i] = 100 + i;
    CHECK(!can_use_local_pair_comp_kv(true, 4, 2, 12, 3, slots.data(), pos.data(), false, false));
    // Three ranks: the stride is always even, so every even chunk is eligible (12 rows: 4 + 4 + 4).
    CHECK(can_use_local_pair_comp_kv(true, 3, 2, 12, int(ds41::tp::sp_stride(12, 3)), slots.data(), pos.data(), false, false));
    CHECK(!can_use_local_pair_comp_kv(true, 3, 2, 11, int(ds41::tp::sp_stride(11, 3)), slots.data(), pos.data(), false, false));
    CHECK(!can_use_local_pair_comp_kv_any_m(true, 3, 2, 12, 4, slots.data(), pos.data(), false, false)); // four ranks only
    // Two ranks: the stride is always even, so every even chunk is eligible (12 rows: 6 + 6).
    CHECK(can_use_local_pair_comp_kv(true, 2, 2, 12, int(ds41::tp::sp_stride(12, 2)), slots.data(), pos.data(), false, false));
    CHECK(!can_use_local_pair_comp_kv(true, 2, 2, 11, int(ds41::tp::sp_stride(11, 2)), slots.data(), pos.data(), false, false));
    CHECK(!can_use_local_pair_comp_kv(true, 1, 2, 12, 12, slots.data(), pos.data(), false, false));
    // Reject ratio == 1 (L20)
    for (int i = 0; i < 16; ++i) pos[i] = 100 + i;
    CHECK(!can_use_local_pair_comp_kv(true, 4, 1, 16, 4, slots.data(), pos.data(), false, false));
    // Reject spec snapshot or active fork
    CHECK(!can_use_local_pair_comp_kv(true, 4, 2, 16, 4, slots.data(), pos.data(), true, false));
    CHECK(!can_use_local_pair_comp_kv(true, 4, 2, 16, 4, slots.data(), pos.data(), false, true));
    // Reject multi-slot or non-contiguous positions
    slots[8] = 4;
    CHECK(!can_use_local_pair_comp_kv(true, 4, 2, 16, 4, slots.data(), pos.data(), false, false));
    slots[8] = 3;
    pos[8] = 500;
    CHECK(!can_use_local_pair_comp_kv(true, 4, 2, 16, 4, slots.data(), pos.data(), false, false));

    // Exact 0-ULP pack/unpack verification for 356 B wire payload (including all E2M1 midpoints!)
    uint32_t rng = 0x356B1214u;
    for (int p = 0; p < 32; ++p) {
        std::vector<float> lat(512), ik(128);
        const float sc_l = (p == 0) ? 0.0f : (p == 1 ? 1e-5f : 3.5f);
        const float sc_k = (p == 0) ? 0.0f : (p == 1 ? 1e-5f : 5.0f);
        for (int d = 0; d < 512; ++d) lat[d] = rand_sym(rng, sc_l);
        for (int d = 0; d < 128; ++d) ik[d] = rand_sym(rng, sc_k);
        if (p == 2) {
            // Exact FP4 E2M1 tie-to-even midpoints!
            const float mids[8] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f, -1.75f};
            for (int d = 0; d < 8; ++d) {
                lat[d] = mids[d];
                ik[d]  = mids[d];
            }
            lat[15] = 6.0f;
            ik[31]  = 6.0f;
        }

        // Scalar reference matching rt_csa2_write_compressed_pool_kernel
        std::vector<uint16_t> ref_comp_bf(512), ref_ik_bf(128);
        std::vector<uint8_t>  ref_fp4(288, 0), ref_ik_pk(68, 0);
        for (int blk = 0; blk < 32; ++blk) {
            float amax = 0.0f;
            for (int i = 0; i < 16; ++i) amax = std::fmax(amax, std::fabs(lat[blk * 16 + i]));
            const float clamped = std::fmax(amax, 6.0f * (1.0f / 512.0f));
            const uint8_t sc_u8 = host_float_to_fp8_e4m3(clamped * (1.0f / 6.0f));
            const float sc = host_fp8_e4m3_to_float(sc_u8);
            ref_fp4[256 + blk] = sc_u8;
            for (int i = 0; i < 16; ++i) {
                const uint8_t nib = host_encode_fp4_e2m1_nibble(lat[blk * 16 + i] / sc);
                const float q = host_decode_fp4_e2m1_nibble(nib);
                ref_comp_bf[blk * 16 + i] = host_f32_to_bf16_rn(q * sc);
                if ((i & 1) == 0) ref_fp4[blk * 8 + (i >> 1)] = nib;
                else              ref_fp4[blk * 8 + (i >> 1)] |= static_cast<uint8_t>(nib << 4);
            }
        }
        for (int blk = 0; blk < 4; ++blk) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(ik[blk * 32 + i]));
            const uint8_t s = host_ue8m0_from_amax_fp4(amax);
            const float sc = host_ue8m0_to_float(s);
            const float inv_s = host_ue8m0_to_inv_float(s);
            ref_ik_pk[64 + blk] = s;
            for (int i = 0; i < 32; ++i) {
                const uint8_t nib = host_encode_fp4_e2m1_nibble(ik[blk * 32 + i] * inv_s);
                const float q = host_decode_fp4_e2m1_nibble(nib);
                ref_ik_bf[blk * 32 + i] = host_f32_to_bf16_rn(q * sc);
                if ((i & 1) == 0) ref_ik_pk[blk * 16 + (i >> 1)] = nib;
                else              ref_ik_pk[blk * 16 + (i >> 1)] |= static_cast<uint8_t>(nib << 4);
            }
        }

        uint8_t wire[kCompKvPairWireBytes];
        host_comp_kv_pack_356b(lat.data(), ik.data(), wire);
        CHECK(std::memcmp(wire, ref_fp4.data(), 288) == 0);
        CHECK(std::memcmp(wire + 288, ref_ik_pk.data(), 68) == 0);

        std::vector<uint16_t> got_comp_bf(512), got_ik_bf(128);
        host_comp_kv_unpack_356b(wire, got_comp_bf.data(), got_ik_bf.data());
        CHECK(got_comp_bf == ref_comp_bf);
        CHECK(got_ik_bf == ref_ik_bf);
    }
}

void test_cqsp64_layout_and_memory_accounting() {
    using namespace ds41::prefill_cqsp64;

    // SMEM must strictly fit inside GB10's 101,376 B (99 KiB) dynamic SMEM limit!
    CHECK(kCqsp64FlashSmemBytes <= 101376u);

    // Encoder-only gating: L0..L19 only, L20..L39 stay TP4-sharded at 0 extra RAM!
    for (int L = 0; L < 40; ++L) {
        CHECK(is_encoder_cqsp64_layer(L) == (L < 20));
    }
    CHECK(!is_encoder_cqsp64_layer(-1));
    CHECK(!is_encoder_cqsp64_layer(40));

    // Index consumer groups on L0..L19
    CHECK(encoder_index_consumer_end(2) == 7);
    CHECK(encoder_index_consumer_end(8) == 13);
    CHECK(encoder_index_consumer_end(14) == 19);
    CHECK(encoder_index_consumer_end(20) == -1);
    CHECK(encoder_index_consumer_end(0) == -1);

    // Head-group & Canonical-4 wo_b quarter layout
    for (int h = 0; h < 64; ++h) {
        const int g = cqsp64_head_to_ogroup(h);
        const int q = cqsp64_ogroup_to_quarter(g);
        CHECK(g >= 0 && g < 8);
        CHECK(q >= 0 && q < 4);
        CHECK(cqsp64_quarter_col_offset(q) == q * 2048);
        CHECK(cqsp64_quarter_sc_offset(q) == q * 64);
    }

    // Q_PER_CTA default (0-spill QPC=1 fastest across 4K & 16K on 48-SM GB10)
    CHECK(cqsp64_pick_q_per_cta(4096) == 1);
    CHECK(cqsp64_pick_q_per_cta(1024) == 1);
    CHECK(cqsp64_pick_q_per_cta(192) == 1);
    CHECK(cqsp64_pick_q_per_cta(64) == 1);

    // Scratch reuse inside existing TP4-16 allocations (0 extra VRAM!)
    CHECK(cqsp64_scratch_fits(4096, 4096, 16384, 4));
    CHECK(cqsp64_scratch_fits(2048, 2048, 16384, 4));
    CHECK(cqsp64_scratch_fits(1024, 1024, 4096, 4));
    CHECK(!cqsp64_scratch_fits(4097, 4097, 16384, 4)); // exceeds max_M * 16 heads
    CHECK(!cqsp64_scratch_fits(1024, 1024, 4096, 1));  // needs two, three, or four ranks
    CHECK(cqsp64_scratch_fits(1024, 1024, 4096, 2));
    CHECK(cqsp64_scratch_fits(2048, 2048, 4096, 2));
    CHECK(!cqsp64_scratch_fits(2049, 2049, 4096, 2));
    // Three ranks hold a third of the rows, and buffers for 24 heads: 5462 rows need 32768 columns, 6144 fit.
    for (int m : {4096, 8192, 16384}) {
        const int s = static_cast<int>(ds41::tp::sp_stride(m, 3));
        CHECK(cqsp64_scratch_fits(s, s, m, 3));
        CHECK(!cqsp64_scratch_fits(s, s, m, 4)); // the four-rank buffers would overflow
        CHECK(cqsp64_scratch_fits(m * 3 / 8, m * 3 / 8, m, 3) && !cqsp64_scratch_fits(m * 3 / 8 + 1, m * 3 / 8 + 1, m, 3));
    }
    // The cyclic tail of three ranks (DS41_TP3_CYCLIC3_CED): its longest pass has 2541 rows, 848 per rank.
    for (int m : {4096, 8192, 16384}) CHECK(dec_cqsp64_scratch_fits(2541, 848, 847, m, 3) && dec_cqsp64_scratch_fits(382, 128, 128, m, 3));
    CHECK(!dec_cqsp64_scratch_fits(4096, 1537, 1537, 4096, 3)); // 1536 rows of 32768 columns fill 4096 x 24 heads
    CHECK(!dec_cqsp64_scratch_fits(1024, 512, 512, 4096, 1) && dec_cqsp64_scratch_fits(1024, 512, 512, 4096, 2));

    // Memory accounting:
    // Case A: Unsharded rank*.ds41 (default pack_model_1214.py) -> 0 extra RAM!
    const auto b_unsharded = compute_enc_cqsp64_budget(0, 8192);
    CHECK(b_unsharded.total_alloc_bytes == 0u);
    CHECK(b_unsharded.need_mib == 0u);
    CHECK(b_unsharded.fits_ram_floor);

    // Case B: Pre-sharded 20 encoder layers -> exact 32x32 FP8 block scales, 56.68 MB/L net delta (~1.06 GiB net / 1.41 GiB alloc)
    const auto b_sharded_ok = compute_enc_cqsp64_budget(20, 20000);
    CHECK(b_sharded_ok.wqb_weight_bytes_per_layer == 41943040u);
    CHECK(b_sharded_ok.wqb_scale_bytes_per_layer == 40960u);
    CHECK(b_sharded_ok.woa_weight_bytes_per_layer == 33554432u);
    CHECK(b_sharded_ok.woa_scale_bytes_per_layer == 32768u);
    CHECK(b_sharded_ok.full_bytes_per_layer == 75571456u);
    CHECK(b_sharded_ok.net_delta_bytes_per_layer == 56678592u);
    CHECK(b_sharded_ok.total_net_delta_bytes == 20u * 56678592u);
    CHECK(b_sharded_ok.need_mib == 1442u);
    CHECK(b_sharded_ok.fits_ram_floor);

    // Case C: Fail-closed fallback when free RAM is below 8192 MiB floor + need_mib!
    const auto b_oom = compute_enc_cqsp64_budget(20, 9000);
    CHECK(!b_oom.fits_ram_floor);
}

// Every rank has to find the same layers to gather, or the startup agreement stops the start.
void test_sharded_pack_scan_is_rank_uniform() {
    using namespace ds41::prefill_cqsp64;
    namespace tp = ds41::tp;
    const auto shape = [](int rank, int world) { // a pack with sharded wq_b, wo_a and sink, and the whole wo_b
        const tp::AttnShard s = tp::attn_shard(rank, world);
        return AttnShardShape{s.heads * ds41::kHeadDim, ds41::kQLoraRank, s.o_mid, 4096, kCqsp64OMidAllDim, s.heads};
    };
    CHECK(shape(0, 3).sink_rows == 24 && shape(1, 3).sink_rows == 24 && shape(2, 3).sink_rows == 16);
    // The shapes alone mislead rank 2 of three.
    CHECK(!is_quarter_attn_shard(shape(0, 3)) && !is_quarter_attn_shard(shape(1, 3)) && is_quarter_attn_shard(shape(2, 3)));
    for (int world : {3, 4}) { // the condition of init_enc_cqsp64_weights()
        for (int r = 0; r < world; ++r)
            CHECK((tp::tp_feature_policy(world).cqsp64_gather && is_quarter_attn_shard(shape(r, world))) == (world == 4));
    }
    AttnShardShape cut = shape(1, 4);
    cut.wo_b_cols /= 4; // no rank can gather a wo_b that was cut
    CHECK(!is_quarter_attn_shard(cut));
}

} // namespace

int main() {
    test_kv_win_528b_mxfp8_exact_roundtrip();
    test_comp_kv_356b_local_pair_exact();
    test_cqsp64_layout_and_memory_accounting();
    test_sharded_pack_scan_is_rank_uniform();
    std::printf("[PASS] test_cqsp64_enc_host: %d assertions passed (0-ULP 528B kv_win, 356B comp_kv, CQSP-64 layout/budget)\n", g_pass);
    return 0;
}
