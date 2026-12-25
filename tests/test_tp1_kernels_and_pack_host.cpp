// ============================================================================
// tests/test_tp1_kernels_and_pack_host.cpp — Host Verification for TP=1:
//   1. OffloadBlobOffsets(2304) exact 18.000 MiB (96 + 48 mod-8 MDTS) layout
//      and OffloadBlobOffsets(1152) unchanged 9.000 MiB layout parity
//   2. Geom<2304>, Tp1SplitSmemBudget, width helpers, and Direct-MR World=1 map
//   3. decode_row_scales_chunk_host<72> & <36> across raw and hybrid modes 0/1/2
//   4. K_DIM=2304 0-ULP split-MoE chunked W2 dot & wave/tile planner parity
//   5. pack/pack_model_1214.py --world-size 1 (DS41EXPB + DS41ORD1 + manifest), and one experts.bin policy for
//      the flagless dry run, pack_model() and pack_all_ranks()
//   6. scripts/cluster_start.sh --config scripts/cluster1.conf.example --dry-run
//   7. Mode B slabs, registered buffers, staging clamps and residency agreement at W=1, with W=2 as the control
//   8. Braces of ds41_tp2_split_moe.cuh, including the __CUDACC__ sections that no host compiler parses
//
// Sizes, slab counts and digests below are literals on purpose: they check the shared builder in
// ds41_nvme_offload_spec.hpp instead of repeating it.
// ============================================================================

#include "ds41_dspark_moe_m3_pdl.hpp"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_tp2_split_moe.cuh"
#define DS41_TP4_RUNTIME_HOST_TP2_ONLY 1
#include "ds41_tp4_runtime.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

static int g_checks = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

static uint32_t f32_bits(float x) noexcept {
    uint32_t b = 0u;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

static float ue8m0_f32(uint8_t s) noexcept {
    if (s == 0xFFu) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(s) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static float fp4_e2m1_f32(uint8_t nib) noexcept {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static std::array<float, 256> build_fp8_e4m3_lut() noexcept {
    std::array<float, 256> lut{};
    for (int b = 0; b < 256; ++b) {
        const uint8_t u = static_cast<uint8_t>(b);
        const int exp = (u >> 3) & 0xF;
        const int man = u & 0x7;
        float val = 0.0f;
        if (exp == 0xF && man == 0x7) {
            val = 0.0f; // NaN mapped safely for finite synthetic test inputs
        } else if (exp == 0) {
            val = std::ldexp(static_cast<float>(man) / 8.0f, -6);
        } else {
            val = std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
        }
        lut[static_cast<size_t>(b)] = (u & 0x80u) ? -val : val;
    }
    return lut;
}

static std::string run_capture(const std::string& cmd, int* rc_out = nullptr) {
    FILE* pipe = ::popen(cmd.c_str(), "r");
    CHECK(pipe != nullptr);
    std::string out;
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        out += buf;
    }
    const int status = ::pclose(pipe);
    if (rc_out) *rc_out = status;
    return out;
}

static void test_offload_blob_offsets() {
    namespace sp = ds41::tp2_split_moe;

    constexpr sp::OffloadBlobOffsets tp2 = sp::make_offload_blob_offsets(1152);
    CHECK(tp2.hidden == 5120 && tp2.inter_per_rank == 1152);
    CHECK(tp2.w1_bytes == sp::kTp2W1Bytes && tp2.w3_bytes == sp::kTp2W3Bytes && tp2.w2_bytes == sp::kTp2W2Bytes);
    CHECK(tp2.s1_bytes == sp::kTp2S1Bytes && tp2.s3_bytes == sp::kTp2S3Bytes && tp2.s2_bytes == sp::kTp2S2Bytes);
    CHECK(tp2.off_w1 == sp::kTp2OffW1 && tp2.off_w3 == sp::kTp2OffW3);
    CHECK(tp2.off_s1 == sp::kTp2OffS1 && tp2.off_s3 == sp::kTp2OffS3);
    CHECK(tp2.w13_block_bytes == sp::kTp2W13BlockBytes && tp2.w13_pad_bytes == 24576u);
    CHECK(tp2.off_w2 == sp::kTp2OffW2 && tp2.off_s2 == sp::kTp2OffS2);
    CHECK(tp2.payload_bytes == 9424896u && tp2.tail_pad_bytes == 12288u);
    CHECK(tp2.slot_bytes == 9437184u);
    CHECK(tp2.mdts_w13_chunks == 48 && tp2.mdts_w2_chunks == 24 && tp2.mdts_total_chunks == 72);
    CHECK(tp2.slab_layout().split_slots == 112u && tp2.slab_layout().slabs_per_layer == 4u);

    constexpr sp::OffloadBlobOffsets tp1 = sp::make_offload_blob_offsets(2304);
    CHECK(tp1.hidden == 5120 && tp1.inter_per_rank == 2304);
    CHECK(tp1.k_blks_h == 160 && tp1.k_blks_i == 72);
    CHECK(tp1.w1_bytes == 5898240u && tp1.w3_bytes == 5898240u && tp1.w2_bytes == 5898240u);
    CHECK(tp1.s1_bytes == 368640u && tp1.s3_bytes == 368640u && tp1.s2_bytes == 368640u);
    CHECK(tp1.off_w1 == 0u && tp1.off_w3 == 5898240u);
    CHECK(tp1.off_s1 == 11796480u && tp1.off_s3 == 12165120u);
    CHECK(tp1.w13_block_bytes == 12582912u && tp1.w13_pad_bytes == 49152u);
    CHECK(tp1.off_w2 == 12582912u && tp1.off_s2 == 18481152u);
    CHECK(tp1.payload_bytes == 18849792u && tp1.tail_pad_bytes == 24576u);
    CHECK(tp1.slot_bytes == 18874368u);
    CHECK((tp1.off_w1 % 65536u) == 0u && (tp1.off_w3 % 65536u) == 0u && (tp1.off_w2 % 65536u) == 0u);
    CHECK((tp1.off_s1 % 4096u) == 0u && (tp1.off_s3 % 4096u) == 0u && (tp1.off_s2 % 4096u) == 0u);
    CHECK(tp1.mdts_w13_chunks == 96 && tp1.mdts_w2_chunks == 48 && tp1.mdts_total_chunks == 144);
    CHECK((tp1.mdts_w13_chunks % 8) == 0 && (tp1.mdts_w2_chunks % 8) == 0 && (tp1.mdts_total_chunks % 8) == 0);
    CHECK(tp1.slab_layout().split_slots == 56u && tp1.slab_layout().slabs_per_layer == 7u);
    CHECK(tp1.slab_layout().max_slab_bytes == 56u * 18874368ull && tp1.slab_layout().max_slab_bytes < (1024ull << 20));
    CHECK(sp::make_offload_blob_offsets(2304).slot_bytes == 18874368u);
    CHECK(sp::make_offload_blob_offsets(1152).slot_bytes == 9437184u);
    std::printf("[PASS] test_offload_blob_offsets\n");
}

static void test_geom_smem_and_routing() {
    namespace w2 = ds41::moe_w2;
    namespace sp = ds41::tp2_split_moe;
    namespace pf = ds41::prefill_moe;
    using G1 = w2::Geom<2304>;
    using G2 = w2::Geom<1152>;

    CHECK(G1::kChunkDim == 576 && G1::kNumChunks == 4);
    CHECK(G1::kTotalBlks == 72 && G1::kBlks == 18 && G1::kSfWords == 5);
    CHECK(G1::kAStride == 40 && G1::kBStride == 19);
    CHECK(G1::kBurstU4 == 576 && G1::kBurstIters == 5);
    CHECK(G1::smem_bytes(16) == G2::smem_bytes(16));
    CHECK(G1::smem_bytes(32) == G2::smem_bytes(32));
    CHECK(G1::kCtasHalfM * G1::smem_bytes(8) <= w2::kSmemPerSm);
    CHECK(G1::kCtasSub1 * G1::smem_bytes(16) <= w2::kSmemPerSm);
    CHECK(G1::kCtasSub2 * G1::smem_bytes(32) <= w2::kSmemPerSm);

    // Kernel instantiation predicates include 2304 while existing policy predicates remain strict.
    CHECK(w2::p13c_kernel_width(2304) && w2::lpt_kernel_width(2304) && w2::dspark_kernel_width(2304));
    CHECK(!w2::p13c_width(2304) && !w2::lpt_width(2304) && w2::dspark_width(2304));
    CHECK(pf::has_tile_kernel_inst(2304) && pf::tile_kernel_world(2304) == 1);
    int dispatched_w = 0;
    pf::with_tile_width_all(2304, [&](auto w) { dispatched_w = decltype(w)::value; });
    CHECK(dispatched_w == 2304);

    CHECK(sp::Tp1SplitSmemBudget::kDecodeW2Sub1SmemBytes == sp::Tp2SplitSmemBudget::kDecodeW2Sub1SmemBytes);
    CHECK(sp::Tp1SplitSmemBudget::kDecodeW2Sub2SmemBytes == sp::Tp2SplitSmemBudget::kDecodeW2Sub2SmemBytes);
    CHECK(ds41::dspark_moe_m3::compact_w2_smem_bytes(8, 2304) ==
          ds41::dspark_moe_m3::compact_w2_smem_bytes(8, 576));

    // World=1 Direct-MR map always targets rank 0 local buffer (peer_k == -1).
    for (int tok = 0; tok < 17; ++tok) {
        const auto m = ds41::prefill_p16b::w2_direct_mr_map_token_for<1, false>(
            tok, 0, 17, 5120, 128, 0, 0, 0, -1);
        CHECK(m.owner_rank == 0 && m.peer_k == -1 && m.local_row == tok);
        CHECK(m.elem_off == static_cast<size_t>(tok) * 5120u + 128u);
    }
    std::printf("[PASS] test_geom_smem_and_routing\n");
}

template <int K_TOTAL_BLKS>
static void check_scale_decoder_for_width() {
    namespace sp = ds41::tp2_split_moe;
    constexpr int kRows = 6;
    constexpr int kChunks = K_TOTAL_BLKS / 18;

    // Raw table: [kRows, K_TOTAL_BLKS]
    std::vector<uint8_t> raw(static_cast<size_t>(kRows * K_TOTAL_BLKS));
    for (int r = 0; r < kRows; ++r) {
        for (int b = 0; b < K_TOTAL_BLKS; ++b) {
            if (r == 0 || r == 3) {
                raw[static_cast<size_t>(r * K_TOTAL_BLKS + b)] = static_cast<uint8_t>(110 + ((r + b) & 1));
            } else if (r == 1 || r == 4) {
                raw[static_cast<size_t>(r * K_TOTAL_BLKS + b)] = static_cast<uint8_t>(120 + ((r * 3 + b) % 4));
            } else {
                raw[static_cast<size_t>(r * K_TOTAL_BLKS + b)] = static_cast<uint8_t>(80 + ((r * 19 + b * 7) % 64));
            }
        }
    }

    // Encode hybrid rows: modes 1, 2, 0 interleaved.
    std::vector<uint8_t> hyb;
    std::vector<uint32_t> offs(static_cast<size_t>(kRows));
    for (int r = 0; r < kRows; ++r) {
        offs[static_cast<size_t>(r)] = static_cast<uint32_t>(hyb.size());
        const uint8_t* row = raw.data() + static_cast<size_t>(r * K_TOTAL_BLKS);
        uint8_t mn = 255u, mx = 0u;
        for (int b = 0; b < K_TOTAL_BLKS; ++b) {
            if (row[b] < mn) mn = row[b];
            if (row[b] > mx) mx = row[b];
        }
        const int span = mx - mn;
        if (span <= 1) {
            hyb.push_back(1u);
            hyb.push_back(mn);
            std::vector<uint8_t> packed((K_TOTAL_BLKS + 7) / 8, 0u);
            for (int b = 0; b < K_TOTAL_BLKS; ++b) {
                if (row[b] != mn) packed[static_cast<size_t>(b >> 3)] |= static_cast<uint8_t>(1u << (b & 7));
            }
            hyb.insert(hyb.end(), packed.begin(), packed.end());
        } else if (span <= 3) {
            hyb.push_back(2u);
            hyb.push_back(mn);
            std::vector<uint8_t> packed((K_TOTAL_BLKS + 3) / 4, 0u);
            for (int b = 0; b < K_TOTAL_BLKS; ++b) {
                packed[static_cast<size_t>(b >> 2)] |= static_cast<uint8_t>((row[b] - mn) << ((b & 3) * 2));
            }
            hyb.insert(hyb.end(), packed.begin(), packed.end());
        } else {
            hyb.push_back(0u);
            hyb.insert(hyb.end(), row, row + K_TOTAL_BLKS);
        }
    }

    for (int r = 0; r <= kRows + 1; ++r) {
        for (int kc = 0; kc < kChunks; ++kc) {
            uint32_t w_raw[5], w_hyb[5];
            sp::decode_row_scales_chunk_host<K_TOTAL_BLKS>(raw.data(), nullptr, r, kRows, kc, w_raw);
            sp::decode_row_scales_chunk_host<K_TOTAL_BLKS>(hyb.data(), offs.data(), r, kRows, kc, w_hyb);
            for (int i = 0; i < 5; ++i) CHECK(w_raw[i] == w_hyb[i]);
            if (r >= kRows) {
                for (int i = 0; i < 5; ++i) CHECK(w_raw[i] == 0x7F7F7F7Fu);
            } else {
                for (int kb = 0; kb < 18; ++kb) {
                    const uint8_t got = static_cast<uint8_t>((w_hyb[kb >> 2] >> ((kb & 3) * 8)) & 0xFFu);
                    const uint8_t exp = raw[static_cast<size_t>(r * K_TOTAL_BLKS + kc * 18 + kb)];
                    CHECK(got == exp);
                }
                CHECK((w_hyb[4] >> 16) == 0x7F7Fu);
            }
        }
    }
}

static void test_split_moe_2304_zero_ulp() {
    namespace sp = ds41::tp2_split_moe;
    check_scale_decoder_for_width<36>();
    check_scale_decoder_for_width<72>();

    const auto lut = build_fp8_e4m3_lut();
    constexpr int K = 2304;
    constexpr int K_BLKS = 72;
    constexpr int N = 4;

    std::vector<uint8_t> act_fp8(K);
    std::vector<uint8_t> act_sc(K_BLKS);
    std::vector<uint8_t> w2_fp4(N * (K / 2));
    std::vector<uint8_t> s2_raw(N * K_BLKS);

    for (int k = 0; k < K; ++k) {
        act_fp8[static_cast<size_t>(k)] = static_cast<uint8_t>(((k * 37 + 11) % 240));
    }
    for (int b = 0; b < K_BLKS; ++b) {
        act_sc[static_cast<size_t>(b)] = static_cast<uint8_t>(125 + ((b * 5) % 5));
    }
    for (int row = 0; row < N; ++row) {
        for (int i = 0; i < K / 2; ++i) {
            w2_fp4[static_cast<size_t>(row * (K / 2) + i)] = static_cast<uint8_t>(((row * 53 + i * 19) & 0xFF));
        }
        for (int b = 0; b < K_BLKS; ++b) {
            if (row == 0) s2_raw[static_cast<size_t>(row * K_BLKS + b)] = static_cast<uint8_t>(126 + (b & 1));
            else if (row == 1) s2_raw[static_cast<size_t>(row * K_BLKS + b)] = static_cast<uint8_t>(124 + ((b * 3) & 3));
            else s2_raw[static_cast<size_t>(row * K_BLKS + b)] = static_cast<uint8_t>(120 + ((row * 7 + b) % 12));
        }
    }

    // Build hybrid encoded table for N rows too.
    std::vector<uint8_t> s2_hyb;
    std::vector<uint32_t> s2_offs(N);
    for (int row = 0; row < N; ++row) {
        s2_offs[static_cast<size_t>(row)] = static_cast<uint32_t>(s2_hyb.size());
        const uint8_t* rptr = s2_raw.data() + static_cast<size_t>(row * K_BLKS);
        uint8_t mn = 255u, mx = 0u;
        for (int b = 0; b < K_BLKS; ++b) {
            mn = std::min(mn, rptr[b]);
            mx = std::max(mx, rptr[b]);
        }
        if (mx - mn <= 1) {
            s2_hyb.push_back(1u); s2_hyb.push_back(mn);
            std::vector<uint8_t> p(9, 0u);
            for (int b = 0; b < K_BLKS; ++b) if (rptr[b] != mn) p[b >> 3] |= static_cast<uint8_t>(1u << (b & 7));
            s2_hyb.insert(s2_hyb.end(), p.begin(), p.end());
        } else if (mx - mn <= 3) {
            s2_hyb.push_back(2u); s2_hyb.push_back(mn);
            std::vector<uint8_t> p(18, 0u);
            for (int b = 0; b < K_BLKS; ++b) p[b >> 2] |= static_cast<uint8_t>((rptr[b] - mn) << ((b & 3) * 2));
            s2_hyb.insert(s2_hyb.end(), p.begin(), p.end());
        } else {
            s2_hyb.push_back(0u);
            s2_hyb.insert(s2_hyb.end(), rptr, rptr + K_BLKS);
        }
    }

    for (int row = 0; row < N; ++row) {
        const uint8_t* w_row = w2_fp4.data() + static_cast<size_t>(row * (K / 2));
        // Flat single-pass k = 0..2303 reference dot product:
        float flat_acc = 0.0f;
        for (int blk = 0; blk < K_BLKS; ++blk) {
            const float sa = ue8m0_f32(act_sc[static_cast<size_t>(blk)]);
            const float sb = ue8m0_f32(s2_raw[static_cast<size_t>(row * K_BLKS + blk)]);
            float bsum = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const int k = blk * 32 + i;
                const uint8_t wb = w_row[k >> 1];
                const uint8_t nib = (k & 1) ? ((wb >> 4) & 0xFu) : (wb & 0xFu);
                volatile float prod = (lut[act_fp8[static_cast<size_t>(k)]] * sa) * (fp4_e2m1_f32(nib) * sb);
                volatile float s = bsum + prod;
                bsum = s;
            }
            volatile float tot = flat_acc + bsum;
            flat_acc = tot;
        }
        const float chunk_raw = sp::split_w2_chunked_dot_ref_host<2304>(
            act_fp8.data(), act_sc.data(), w_row, s2_raw.data(), nullptr, row, N, lut.data());
        const float chunk_hyb = sp::split_w2_chunked_dot_ref_host<2304>(
            act_fp8.data(), act_sc.data(), w_row, s2_hyb.data(), s2_offs.data(), row, N, lut.data());
        CHECK(f32_bits(flat_acc) == f32_bits(chunk_raw));
        CHECK(f32_bits(flat_acc) == f32_bits(chunk_hyb));
    }

    // Verify 1-sweep arena planner with TP=1 (inter_rank = 2304).
    constexpr sp::OffloadBlobOffsets tp1 = sp::kTp1BlobOffsets;
    const auto p_tp1 = sp::plan_tp2_prefill_w2_tiles(
        16384, tp1, 1400ULL << 20, 160, 2048);
    CHECK(p_tp1.use_arena && p_tp1.num_windows == 1 && p_tp1.num_tiles > 1);
    CHECK(p_tp1.stash_src_off == tp1.off_w2 + static_cast<size_t>(p_tp1.tile_width) * 1152u);
    CHECK(p_tp1.stash_s2_off == static_cast<size_t>(5120 - p_tp1.tile_width) * 1152u);
    CHECK(p_tp1.stash_copy_bytes == p_tp1.stash_s2_off + 5120u * 72u);
    CHECK(p_tp1.stash_src_off + p_tp1.stash_copy_bytes == tp1.payload_bytes);
    CHECK(p_tp1.stash_offset >= p_tp1.partials_bytes);
    CHECK(p_tp1.stash_offset + p_tp1.stash_total_bytes <= p_tp1.csr_tail_offset);

    std::printf("[PASS] test_split_moe_2304_zero_ulp\n");
}

static void test_pack_tp1_dry_run_and_roundtrip() {
    char tmpl[] = "/tmp/ds41_tp1_pack_XXXXXX";
    char* tmp_dir = ::mkdtemp(tmpl);
    CHECK(tmp_dir != nullptr);

    const std::string py_script =
        "python3 -B - <<'PYEOF'\n"
        "import hashlib, json, os, struct, subprocess, sys\n"
        "sys.path.insert(0, 'pack')\n"
        "import pack_model_1214 as pm\n"
        "\n"
        "assert pm.offload_experts_default(1) is True and pm.offload_experts_default(2) is True\n"
        "assert pm.offload_experts_default(3) is False and pm.offload_experts_default(4) is False\n"
        "l1 = pm.compute_experts_bin_layout(5120, 2304)\n"
        "assert (l1['off_w1'], l1['off_w3'], l1['off_s1'], l1['off_s3'], l1['off_w2'], l1['off_s2'], l1['payload_bytes'], l1['blob_stride_bytes']) == (\n"
        "    0, 5898240, 11796480, 12165120, 12582912, 18481152, 18849792, 18874368\n"
        "), l1\n"
        "l2 = pm.compute_experts_bin_layout(5120, 1152)\n"
        "assert (l2['off_w2'], l2['payload_bytes'], l2['blob_stride_bytes']) == (6291456, 9424896, 9437184), l2\n"
        "\n"
        "td = '" + std::string(tmp_dir) + "'\n"
        "ckpt = os.path.join(td, 'ckpt')\n"
        "out = os.path.join(td, 'out')\n"
        "os.makedirs(ckpt, exist_ok=True)\n"
        "def write_st(path, tensors):\n"
        "    hdr, off, blobs = {}, 0, []\n"
        "    for name in sorted(tensors):\n"
        "        dt, sh, blob = tensors[name]\n"
        "        hdr[name] = {'dtype': dt, 'shape': list(sh), 'data_offsets': [off, off + len(blob)]}\n"
        "        blobs.append(blob)\n"
        "        off += len(blob)\n"
        "    hb = json.dumps(hdr, separators=(',', ':')).encode('utf-8')\n"
        "    with open(path, 'wb') as f:\n"
        "        f.write(struct.pack('<Q', len(hb)))\n"
        "        f.write(hb)\n"
        "        for b in blobs:\n"
        "            f.write(b)\n"
        "\n"
        "H, V, I = 64, 64, 128\n"
        "ts = {\n"
        "    'embed.weight': ('BF16', [V, H], b'\\x3f\\x80' * (V * H)),\n"
        "    'head.weight': ('BF16', [V, H], b'\\x3f\\x80' * (V * H)),\n"
        "    'vision.blocks.0.norm1.weight': ('BF16', [H], b'\\x3f\\x80' * H),\n"
        "    'layers.0.ffn.experts.0.w1.weight': ('I8', [I, H // 2], bytes((r + c) & 255 for r in range(I) for c in range(H // 2))),\n"
        "    'layers.0.ffn.experts.0.w1.scale': ('F8_E8M0', [I, H // 32], b'\\x7f' * (I * (H // 32))),\n"
        "    'layers.0.ffn.experts.0.w3.weight': ('I8', [I, H // 2], bytes((r * 3 + c) & 255 for r in range(I) for c in range(H // 2))),\n"
        "    'layers.0.ffn.experts.0.w3.scale': ('F8_E8M0', [I, H // 32], b'\\x7e' * (I * (H // 32))),\n"
        "    'layers.0.ffn.experts.0.w2.weight': ('I8', [H, I // 2], bytes((r * 5 + c) & 255 for r in range(H) for c in range(I // 2))),\n"
        "    'layers.0.ffn.experts.0.w2.scale': ('F8_E8M0', [H, I // 32], b'\\x7d' * (H * (I // 32))),\n"
        "    'layers.0.ffn.experts.1.w1.weight': ('I8', [I, H // 2], bytes(I * (H // 2))),\n"
        "    'layers.0.ffn.experts.1.w1.scale': ('F8_E8M0', [I, H // 32], b'\\x7f' * (I * (H // 32))),\n"
        "    'layers.0.ffn.experts.1.w3.weight': ('I8', [I, H // 2], bytes(I * (H // 2))),\n"
        "    'layers.0.ffn.experts.1.w3.scale': ('F8_E8M0', [I, H // 32], b'\\x7f' * (I * (H // 32))),\n"
        "    'layers.0.ffn.experts.1.w2.weight': ('I8', [H, I // 2], bytes(H * (I // 2))),\n"
        "    'layers.0.ffn.experts.1.w2.scale': ('F8_E8M0', [H, I // 32], b'\\x7f' * (H * (I // 32))),\n"
        "}\n"
        "sh = 'model-00001-of-00001.safetensors'\n"
        "write_st(os.path.join(ckpt, sh), ts)\n"
        "idx_b = json.dumps({'metadata': {}, 'weight_map': {k: sh for k in ts}}).encode('utf-8')\n"
        "with open(os.path.join(ckpt, 'model.safetensors.index.json'), 'wb') as f:\n"
        "    f.write(idx_b)\n"
        "ckpt_sha = hashlib.sha256(idx_b).digest()\n"
        "ord_p = os.path.join(td, 'ord.bin')\n"
        "with open(ord_p, 'wb') as f:\n"
        "    f.write(pm.encode_expert_order_v1([[1, 0]], ckpt_sha))\n"
        "\n"
        "# Without the flag, the dry run, pack_model() and pack_all_ranks() must take the same decision.\n"
        "cli = [sys.executable, '-B', 'pack/pack_model_1214.py', '--model-dir', ckpt, '--all-ranks', '--dry-run', '--quiet']\n"
        "for ws, want in ((1, True), (2, True), (4, False)):\n"
        "    d = json.loads(subprocess.check_output(cli + ['--world-size', str(ws)], text=True))\n"
        "    assert d['split_experts_bin'] is want and (d.get('experts_bin_est') is not None) is want, (ws, d)\n"
        "    o = os.path.join(td, 'flagless%d' % ws)\n"
        "    os.makedirs(o)\n"
        "    r = pm.pack_model(ckpt, os.path.join(o, 'rank0.ds41'), rank=0, world_size=ws, expert_order_path=ord_p if want else None, verbose=False)\n"
        "    assert os.path.isfile(os.path.join(o, 'rank0.experts.bin')) is want, ws\n"
        "    assert 'manifest' not in r and 'manifest_path' not in r and 'ranks' not in r, sorted(r)\n"
        "    assert not [f for f in os.listdir(o) if 'manifest' in f], os.listdir(o)\n"
        "cli_dry = subprocess.check_output([\n"
        "    sys.executable, '-B', 'pack/pack_model_1214.py', '--model-dir', ckpt,\n"
        "    '--world-size', '1', '--all-ranks', '--split-experts-bin', '--dry-run', '--quiet'\n"
        "], text=True)\n"
        "dry = json.loads(cli_dry)\n"
        "assert dry['world_size'] == 1 and dry['split_experts_bin'] is True and dry['experts_bin_est']['inter_rank'] == 128\n"
        "res = pm.pack_all_ranks(ckpt, out, world_size=1, split_experts_bin=True, expert_order_path=ord_p, verbose=False)\n"
        "m = res['manifest']\n"
        "assert m['world_size'] == 1 and len(m['ranks']) == 1 and m['split_experts_bin'] is True\n"
        "assert os.path.isfile(res['manifest_path'])\n"
        "ev = pm.verify_experts_bin(os.path.join(out, 'rank0.experts.bin'), verify_sha256=True)\n"
        "assert ev['world_size'] == 1 and ev['inter_rank'] == 128 and [e['expert_id'] for e in ev['entries']] == [1, 0]\n"
        "\n"
        "# What the engine cannot use is refused: some layers with an experts file, a part of engram.wkv, experts of a wrong\n"
        "# shape with the right number of bytes.\n"
        "ex = lambda *ls: ['layers.%d.ffn.experts.0.w1.weight' % l for l in ls]\n"
        "assert pm.resolve_split_experts_bin(None, 1, ex(0, 1), ex(0, 1)) is True\n"
        "assert pm.resolve_split_experts_bin(None, 1, ex(0), ex(0, 1)) is False\n"
        "def refused(word, f, *a, **k):\n"
        "    try:\n"
        "        f(*a, **k)\n"
        "    except ValueError as e:\n"
        "        assert word in str(e), e\n"
        "    else:\n"
        "        raise AssertionError(word)\n"
        "refused('--layers', pm.resolve_split_experts_bin, True, 1, ex(0), ex(0, 1))\n"
        "refused('--shard-engram-wkv', pm.pack_model, ckpt, os.path.join(td, 'bad.ds41'), rank=0, world_size=2, shard_engram_wkv=True, verbose=False)\n"
        "n = 'layers.0.ffn.experts.1.w2.weight'\n"
        "for form in (('I8', [H // 2, I]), ('F8_E4M3', [H, I // 2])):\n"
        "    write_st(os.path.join(ckpt, sh), dict(ts, **{n: (form[0], form[1], ts[n][2])}))\n"
        "    refused(n, pm.pack_model, ckpt, os.path.join(td, 'bad.ds41'), rank=0, world_size=2, verbose=False)\n"
        "print('PACK_TP1_OK')\n"
        "PYEOF";
    int rc = -1;
    const std::string out = run_capture(py_script, &rc);
    (void)::system((std::string("rm -rf ") + tmp_dir).c_str());
    CHECK(rc == 0);
    CHECK(out.find("PACK_TP1_OK") != std::string::npos);
    std::printf("[PASS] test_pack_tp1_dry_run_and_roundtrip\n");
}

static void test_cluster_start_tp1_dry_run() {
    int rc = -1;
    const std::string out = run_capture(
        "bash scripts/cluster_start.sh --config scripts/cluster1.conf.example --dry-run", &rc);
    CHECK(rc == 0);
    CHECK(out.find("TP1") != std::string::npos);
    CHECK(out.find("1-node TP1") != std::string::npos);
    CHECK(out.find("--world-size 1 ") != std::string::npos);
    CHECK(out.find("DS41_WORLD_SIZE=1 ") != std::string::npos);
    CHECK(out.find("DS41_TP2_AVG_CAP=auto ") != std::string::npos);
    CHECK(out.find("--bind 127.0.0.1:8199") != std::string::npos);
    CHECK(out.find("--peers") == std::string::npos);
    CHECK(out.find("--verbs") == std::string::npos);
    CHECK(out.find("rank<r>.experts.bin (DS41EXPB)") != std::string::npos);
    std::printf("[PASS] test_cluster_start_tp1_dry_run\n");
}

static void test_mode_b_slabs_and_registered_buffers() {
    namespace tp2 = ds41::tp2;
    namespace sa  = ds41::runtime::tp2_stage_a;

    struct Want {
        int      world;
        uint64_t slot_bytes;
        uint32_t split;
        uint32_t slabs;
        uint16_t staging_buf;
        uint32_t staging_max;
    };
    for (const Want& w : {Want{1, 18874368ULL, 56u, 7u, 280u, 56u}, Want{2, 9437184ULL, 112u, 4u, 160u, 96u}}) {
        const auto layout = tp2::expert_slab_layout(w.slot_bytes);
        CHECK(layout.split_slots == w.split && layout.slabs_per_layer == w.slabs);
        CHECK(layout.max_slab_bytes == (1008ULL << 20));

        std::array<uint32_t, tp2::kNumLayers> caps{};
        caps.fill(384u);
        std::array<std::array<uint64_t, tp2::kMaxSlabsPerLayer>, tp2::kNumLayers> sizes{};
        uint32_t active = 0u;
        CHECK(tp2::plan_mode_b_layer_slab_sizes(caps, w.slot_bytes, sizes, &active));
        CHECK(active == 40u * w.slabs);
        uint64_t layer_bytes = 0ULL;
        for (uint64_t b : sizes[39]) {
            CHECK(b <= (1008ULL << 20));
            layer_bytes += b;
        }
        CHECK(layer_bytes == 384ULL * w.slot_bytes);
        // Four slabs hold a 9 MiB layer. An 18 MiB layer does not fit, and must fail instead of being cut off.
        std::array<std::array<uint64_t, 4>, tp2::kNumLayers> four{};
        CHECK(tp2::plan_mode_b_layer_slab_sizes(caps, w.slot_bytes, four) == (w.world == 2));

        // Every slot lies inside its own slab, and the pointer and the buffer index name the same slab.
        tp2::Tp2PoolBacking backing{};
        backing.mode       = tp2::PoolBackingMode::DirectHostNumaVmm;
        backing.slot_bytes = w.slot_bytes;
        for (uint32_t k = 0u; k < w.slabs; ++k) {
            backing.direct_vmm_slabs[3][k] = reinterpret_cast<uint8_t*>((static_cast<uintptr_t>(k) + 1u) << 32);
        }
        for (uint32_t slot = 0u; slot < 384u; ++slot) {
            const uint32_t k = slot / w.split;
            const uint64_t off = static_cast<uint64_t>(slot % w.split) * w.slot_bytes;
            CHECK(off + w.slot_bytes <= (1008ULL << 20));
            CHECK(reinterpret_cast<uintptr_t>(backing.resident_slot_ptr(3u, slot)) ==
                  ((static_cast<uintptr_t>(k) + 1u) << 32) + off);
            CHECK(backing.resident_buf_index(3u, slot) == 3u * w.slabs + k);
        }

        CHECK(sa::mode_b_staging_buf_idx(w.slot_bytes) == w.staging_buf);
        CHECK(sa::mode_b_pad_buf_idx(w.slot_bytes) == w.staging_buf + 1u);
        auto slabs = std::make_unique<
            std::array<std::array<tp2::Tp2HostNumaSlab, tp2::kMaxSlabsPerLayer>, tp2::kNumLayers>>();
        tp2::Tp2HostNumaSlab staging, pad;
        CHECK((*slabs)[39][w.slabs - 1u].alloc(8192u) && staging.alloc(16384u) && pad.alloc(4096u));
        std::vector<tp2::RegisteredBufDesc> bufs;
        CHECK(sa::build_mode_b_registered_buffers(*slabs, staging, pad, w.slot_bytes, bufs));
        CHECK(bufs.size() == w.staging_buf + 2u);
        CHECK(bufs[0].base == pad.data());
        CHECK(bufs[w.staging_buf - 1u].base == (*slabs)[39][w.slabs - 1u].data());
        CHECK(bufs[w.staging_buf].base == staging.data() && bufs[w.staging_buf + 1u].base == pad.data());

        // The staging ring and a prefill bank are one registered buffer each, so 1 GiB limits them too.
        CHECK(sa::resolve_tp2_prefill_bank_slots("9999", 8u, w.slot_bytes) == w.split);
        CHECK(sa::resolve_tp2_staging_slots_for_mode(
                  tp2::PoolBackingMode::HybridCudaMallocHostNuma, "9999", w.world) == w.staging_max);
        CHECK(static_cast<uint64_t>(w.staging_max) * w.slot_bytes < (1ULL << 30));
        // Mode B: the promotion records allow 100 slots, one slab of 18 MiB slots only 56.
        for (const uint32_t asked : {1u, 56u, 57u, 100u, 9999u}) {
            const uint32_t got = sa::resolve_tp2_staging_slots_for_mode(
                tp2::PoolBackingMode::DirectHostNumaVmm, std::to_string(asked).c_str(), w.world);
            CHECK(got == std::min({asked, w.split, tp2::kMaxInlinePromotions}));
            CHECK(got * w.slot_bytes <= tp2::kMaxRegisteredBufBytes);
        }
    }
    std::printf("[PASS] test_mode_b_slabs_and_registered_buffers\n");
}

static void test_residency_agreement_geometry_and_tp2_digests() {
    namespace tp2 = ds41::tp2;
    namespace sa  = ds41::runtime::tp2_stage_a;

    tp2::Tp2ExpertCacheConfig one{};
    one.world_size        = 1u;
    one.avg_cap           = 130u;
    one.min_layer_floor   = 72u;
    one.expert_slot_bytes = 18874368ULL;
    tp2::Tp2ExpertCacheDir dir1;
    CHECK(dir1.init(one));
    const auto& a1 = dir1.residency_agreement();
    CHECK(a1.world_size == 1u && a1.expert_slot_bytes == 18874368ULL && a1.slab_split_slots == 56u);

    tp2::Tp2ExpertCacheConfig four{};
    four.world_size = 4u; // no NVMe offload at W >= 3
    tp2::Tp2ExpertCacheDir dir4;
    CHECK(!dir4.init(four));

    // The two TP=2 ranks compare these values at startup, so both nodes need builds that agree. A deliberate change of
    // the caps or of the agreement moves them; the last one was version 2, which added the staging capacities.
    tp2::Tp2ExpertCacheDir def;
    CHECK(def.init(tp2::Tp2ExpertCacheConfig{}));
    CHECK(def.startup_digest_u64() == 0xf77202a85efe4b1dULL);
    CHECK(def.residency_agreement().world_size == 2u && def.residency_agreement().slab_split_slots == 112u);

    struct Golden {
        tp2::PoolBackingMode mode;
        uint32_t             avg_cap;
        uint64_t             digest;
    };
    constexpr auto kA = tp2::PoolBackingMode::HybridCudaMallocHostNuma;
    constexpr auto kB = tp2::PoolBackingMode::DirectHostNumaVmm;
    for (const Golden& g : {Golden{kA, 252u, 0x3cf858c4be1d2861ULL}, Golden{kA, 265u, 0x74668ee08d04e5adULL},
                            Golden{kA, 267u, 0xbe313db675d2199eULL}, Golden{kB, 252u, 0xa50eedcc3bf19accULL},
                            Golden{kB, 265u, 0xec17bc70f65d4114ULL}, Golden{kB, 267u, 0x08f041fa097e59f7ULL}}) {
        tp2::Tp2ExpertCacheConfig c{};
        uint32_t lo = 0u, hi = 0u;
        CHECK(sa::compute_stage_a_layer_caps(g.avg_cap, c.explicit_layer_caps, lo, hi));
        c.has_explicit_layer_caps = true;
        c.backing_mode            = g.mode;
        c.boot_meta_digest        = 0x1122334455667788ULL;
        tp2::Tp2ExpertCacheDir d;
        CHECK(d.init(c));
        CHECK(d.startup_digest_u64() == g.digest);
    }
    std::printf("[PASS] test_residency_agreement_geometry_and_tp2_digests\n");
}

// Host builds skip the __CUDACC__ sections, so a duplicated block or a stray namespace brace there stays hidden until
// nvcc runs. `make cuda-check-offload` compiles them; this check needs no CUDA.
static void test_split_moe_header_braces() {
    std::ifstream f("include/ds41_tp2_split_moe.cuh");
    CHECK(f.good());
    const std::string t((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    CHECK(t.find("__CUDACC__") != std::string::npos);
    std::string open;
    int line = 1;
    for (size_t i = 0; i < t.size(); ++i) {
        const char c = t[i];
        if (c == '\n') ++line;
        if (c == '/' && i + 1 < t.size() && t[i + 1] == '/') {
            i = std::min(t.find('\n', i), t.size()) - 1;
        } else if (c == '/' && i + 1 < t.size() && t[i + 1] == '*') {
            const size_t e = t.find("*/", i + 2);
            CHECK(e != std::string::npos);
            for (; i < e + 1; ++i) line += t[i] == '\n';
        } else if (c == '"' || (c == '\'' && !(i > 0 && std::isalnum(static_cast<unsigned char>(t[i - 1]))))) {
            for (++i; i < t.size() && t[i] != c; ++i) i += t[i] == '\\';
        } else if (c == '{' || c == '(' || c == '[') {
            open.push_back(c == '{' ? '}' : c == '(' ? ')' : ']');
        } else if (c == '}' || c == ')' || c == ']') {
            if (open.empty() || open.back() != c) std::fprintf(stderr, "unmatched '%c' at line %d\n", c, line);
            CHECK(!open.empty() && open.back() == c);
            open.pop_back();
        }
    }
    CHECK(open.empty());
    std::printf("[PASS] test_split_moe_header_braces\n");
}

} // namespace

int main() {
    test_offload_blob_offsets();
    test_geom_smem_and_routing();
    test_split_moe_2304_zero_ulp();
    test_pack_tp1_dry_run_and_roundtrip();
    test_cluster_start_tp1_dry_run();
    test_mode_b_slabs_and_registered_buffers();
    test_residency_agreement_geometry_and_tp2_digests();
    test_split_moe_header_braces();
    std::printf("[PASS] test_tp1_kernels_and_pack_host: %d checks ALL PASSED\n", g_checks);
    return 0;
}
