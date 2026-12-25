#include "ds41_config.h"
#include "ds41_engram_dedup.hpp"
#include "ds41_longctx_decode.hpp"
#include "ds41_scratch_arena.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace sa = ds41::scratch_arena;

struct Bf16Stub {
    uint16_t raw;
};
static_assert(sizeof(Bf16Stub) == 2u);
static_assert(sizeof(ds41::longctx::PackedIndexQuery) == 2176u);

struct Span {
    const char* name;
    uintptr_t   lo;
    uintptr_t   hi;
};

static bool spans_disjoint(const Span& a, const Span& b) {
    return a.hi <= b.lo || b.hi <= a.lo;
}

static void assert_all_disjoint(const std::vector<Span>& spans, const char* phase_tag) {
    for (size_t i = 0; i < spans.size(); ++i) {
        assert(spans[i].lo < spans[i].hi);
        for (size_t j = i + 1; j < spans.size(); ++j) {
            if (!spans_disjoint(spans[i], spans[j])) {
                std::fprintf(stderr,
                             "FAIL [%s]: overlap between %s [%zu, %zu) and %s [%zu, %zu)\n",
                             phase_tag,
                             spans[i].name, static_cast<size_t>(spans[i].lo), static_cast<size_t>(spans[i].hi),
                             spans[j].name, static_cast<size_t>(spans[j].lo), static_cast<size_t>(spans[j].hi));
                std::abort();
            }
        }
    }
}

static sa::RuntimeScratchDims make_dims(
    size_t max_batch,
    size_t max_slots = 64u,
    size_t max_model_len = ds41::kMaxCtx,
    size_t inter_rank = static_cast<size_t>(ds41::kMoeInterPerRank),
    size_t shared_inter = static_cast<size_t>(ds41::kMoeInterSize),
    size_t hidden = ds41::kHiddenSize
) {
    return sa::make_tp4_scratch_dims(max_batch, max_slots, max_model_len, inter_rank, shared_inter, hidden);
}

static void verify_layout(const sa::RuntimeScratchDims& d, const char* tag,
                          double* out_peak_mib = nullptr, double* out_saved_mib = nullptr) {
    auto never_alloc = [](auto**, size_t, const char*) -> bool {
        std::abort();
        return false;
    };

    sa::ScratchArena arena{};
    sa::RuntimeScratchPtrs<Bf16Stub, ds41::longctx::PackedIndexQuery> p{};
    assert(sa::bind_runtime_scratch_arena(arena, d, p, never_alloc));
    assert(!arena.failed);
    assert(arena.peak > 0u);
    assert(arena.separate >= arena.peak);
    assert((arena.peak % sa::kAlign) == 0u);

    // Use a synthetic 256B-aligned base address (we only inspect address arithmetic, never deref).
    constexpr uintptr_t kFakeBase = 0x100000000ULL;
    auto* base_ptr = reinterpret_cast<uint8_t*>(kFakeBase);
    assert(arena.begin_bind(base_ptr));
    assert(sa::bind_runtime_scratch_arena(arena, d, p, never_alloc));
    assert(!arena.failed);

    auto make_span = [&](const char* name, const auto* ptr, size_t elems) -> Span {
        assert(ptr != nullptr);
        const uintptr_t lo = reinterpret_cast<uintptr_t>(ptr);
        const size_t bytes = elems * sizeof(*ptr);
        const uintptr_t hi = lo + bytes;
        assert((lo % sa::kAlign) == 0u);
        assert(lo >= kFakeBase);
        assert(hi <= kFakeBase + arena.peak);
        return Span{name, lo, hi};
    };

    // Build exact spans for all 22 arena members (d_moe_act_fp8_ and d_moe_act_sc_ live outside
    // the arena so paired-32K 28b can transactionally swap them to 2x slabs via cudaFree).
    const Span q_local        = make_span("q_local", p.q_local, d.max_m_pad4 * d.heads_local * d.head_dim);
    const Span o_local        = make_span("o_local", p.o_local, d.o_local_rows * d.heads_local * d.head_dim);
    const Span o_mid_local    = make_span("o_mid_local", p.o_mid_local, d.max_m_pad4 * d.o_mid_local_dim);
    const Span qr             = make_span("qr", p.qr, d.max_m_pad4 * d.q_lora_rank);
    const Span kv_win_cur     = make_span("kv_win_cur", p.kv_win_cur, d.max_m_pad4 * d.head_dim);

    const Span comp_ckv       = make_span("comp_ckv", p.comp_ckv, d.max_m_pad4 * d.head_dim);
    const Span comp_cscore    = make_span("comp_cscore", p.comp_cscore, d.max_m_pad4 * d.head_dim);
    const Span comp_latent    = make_span("comp_latent", p.comp_latent, d.max_m_pad4 * d.head_dim);

    const Span iq             = make_span("iq", p.iq, d.max_m_pad4 * d.idx_heads * d.idx_head_dim);
    const Span iq_packed      = make_span("iq_packed", p.iq_packed, d.max_m);
    const Span iw             = make_span("iw", p.iw, d.max_m * d.idx_heads);
    const Span lctx_ord       = make_span("lctx_ord", p.lctx_ord, d.lctx_max_m * d.lctx_max_c_len);
    const Span lctx_blk_max   = make_span("lctx_blk_max", p.lctx_blk_max, d.lctx_max_m * (d.lctx_max_c_len / d.cand_block_size));

    const Span flash_split_o  = make_span("flash_split_o", p.flash_split_o, d.flash_split_rows * d.heads_local * d.head_dim);
    const Span flash_split_ml = make_span("flash_split_ml", p.flash_split_ml, d.flash_split_rows * d.heads_local * 2u);

    const Span engram_kv      = make_span("engram_kv", p.engram_kv, d.eng_chunk * d.eng_kv_out_dim);

    const Span shared_gate    = make_span("shared_gate", p.shared_gate, d.max_m * d.shared_inter_max);
    const Span shared_act     = make_span("shared_act", p.shared_act, d.max_m * d.shared_inter_max);
    const Span shared_out     = make_span("shared_out", p.shared_out, d.max_m_pad4 * d.hidden_size);
    const Span shared_up      = make_span("shared_up", p.shared_up, d.max_m * d.shared_inter_max);
    const Span moe_pair_out   = make_span("moe_pair_out", p.moe_pair_out, d.moe_pair_out_rows * d.hidden_size);
    const Span moe_out_band   = make_span("moe_out_band", p.moe_out_band, d.max_m * 1024u);

    // Every simultaneously-live phase combination MUST be pairwise disjoint:
    assert_all_disjoint({q_local, o_local, o_mid_local, qr, kv_win_cur, comp_ckv, comp_cscore, comp_latent}, tag);
    assert_all_disjoint({q_local, o_local, o_mid_local, qr, kv_win_cur, iq, iq_packed, iw, lctx_ord, lctx_blk_max}, tag);
    assert_all_disjoint({q_local, o_local, o_mid_local, qr, kv_win_cur, flash_split_o, flash_split_ml}, tag);
    assert_all_disjoint({engram_kv}, tag);
    // MoE: s_aux_ shared (pre-w2 or w2) concurrent with routed (decode or prefill):
    assert_all_disjoint({shared_gate, shared_act, shared_up, moe_pair_out}, tag);
    assert_all_disjoint({shared_gate, shared_act, shared_up, moe_out_band}, tag);
    assert_all_disjoint({shared_gate, shared_act, shared_out, moe_pair_out}, tag);
    assert_all_disjoint({shared_gate, shared_act, shared_out, moe_out_band}, tag);

    // Disabled fallback mode: must invoke fallback exactly 22 times with exact unaligned byte sizes.
    sa::ScratchArena fb{};
    sa::RuntimeScratchPtrs<Bf16Stub, ds41::longctx::PackedIndexQuery> p_fb{};
    size_t fb_calls = 0u;
    size_t fb_total_bytes = 0u;
    uintptr_t fake_alloc_cursor = 0x200000000ULL;
    auto fake_alloc = [&](auto** out_ptr, size_t bytes, const char*) -> bool {
        ++fb_calls;
        fb_total_bytes += bytes;
        *out_ptr = reinterpret_cast<std::remove_reference_t<decltype(*out_ptr)>>(fake_alloc_cursor);
        fake_alloc_cursor += ((bytes + 255u) & ~size_t(255u));
        return true;
    };
    assert(fb.begin_bind(nullptr));
    assert(sa::bind_runtime_scratch_arena(fb, d, p_fb, fake_alloc));
    assert(fb_calls == 22u);
    assert(fb_total_bytes > 0u);
    assert(fb_total_bytes <= arena.separate);

    if (out_peak_mib)  *out_peak_mib  = static_cast<double>(arena.peak) / (1024.0 * 1024.0);
    if (out_saved_mib) *out_saved_mib = static_cast<double>(arena.saved_bytes()) / (1024.0 * 1024.0);
}

static void test_env_and_digest() {
    assert(sa::pf_scratch_value_recognised(nullptr));
    assert(sa::pf_scratch_value_recognised(""));
    assert(sa::pf_scratch_value_recognised("0"));
    assert(sa::pf_scratch_value_recognised("1"));
    assert(sa::pf_scratch_value_recognised("true"));
    assert(sa::pf_scratch_value_recognised("false"));
    assert(sa::pf_scratch_value_recognised("on"));
    assert(sa::pf_scratch_value_recognised("off"));
    assert(!sa::pf_scratch_value_recognised("2"));
    assert(!sa::pf_scratch_value_recognised("-1"));

    assert(!sa::parse_pf_scratch_env(nullptr, false));
    assert(!sa::parse_pf_scratch_env("", false));
    assert(sa::parse_pf_scratch_env(nullptr, true));
    assert(sa::parse_pf_scratch_env("", true));
    assert(!sa::parse_pf_scratch_env("0", true));
    assert(!sa::parse_pf_scratch_env("false", true));
    assert(sa::parse_pf_scratch_env("1", false));
    assert(sa::parse_pf_scratch_env("true", false));
    assert(!sa::parse_pf_scratch_env("2", true));

    for (uint64_t seed = 0; seed < 1000u; ++seed) {
        const uint64_t h0 = 0xD541121400000100ULL ^ (seed * 0x9E3779B97F4A7C15ULL);
        assert(sa::mix_startup_digest(h0, false) == h0);
        assert(sa::mix_startup_digest(h0, true) != h0);
    }

    // Verify arena layout invariants across TP1..TP4 geometries.
    for (size_t W : {size_t(1), size_t(2), size_t(3), size_t(4)}) {
        verify_layout(sa::make_runtime_scratch_dims(4096u, 16u, ds41::kMaxCtx, W), "world_size_4k");
        verify_layout(sa::make_runtime_scratch_dims(16384u, 16u, ds41::kMaxCtx, W), "world_size_16k");
        if (W != 3u) {
            const sa::RuntimeScratchDims d = sa::make_runtime_scratch_dims(16384u, 16u, ds41::kMaxCtx, W);
            assert(d.heads_local == ds41::kNumHeads / W && d.inter_rank == ds41::kMoeInterSize / W);
            assert(d.o_mid_local_dim == (ds41::kOGroups / W) * ds41::kOLoraRank);
        }
    }
    // world_size 3: buffers fit 24 heads (64 / 3 = 21 would overflow on ranks 0 and 1), and the pair
    // rows are capped at width 768 like they are at 576.
    for (size_t batch : {size_t(1024), size_t(4096), size_t(16384)}) {
        const sa::RuntimeScratchDims d3 = sa::make_runtime_scratch_dims(batch, 16u, ds41::kMaxCtx, 3u);
        const sa::RuntimeScratchDims d4 = sa::make_runtime_scratch_dims(batch, 16u, ds41::kMaxCtx, 4u);
        assert(d3.heads_local == 24u && d3.o_mid_local_dim == 3072u && d3.inter_rank == 768u);
        for (const auto* d : {&d3, &d4}) {
            const auto rows = static_cast<size_t>(ds41::tp::sp_alloc_rows(static_cast<int64_t>(batch), d == &d3 ? 3 : 4));
            assert(d->max_m == rows && d->max_m_pad4 == rows && d->max_pairs == rows * ds41::kTopK);
        }
        for (int r = 0; r < 3; ++r) {
            const ds41::tp::AttnShard s = ds41::tp::attn_shard(r, 3);
            assert(static_cast<size_t>(s.heads) <= d3.heads_local && static_cast<size_t>(s.o_mid) <= d3.o_mid_local_dim);
        }
        assert(d3.moe_pair_out_rows == d4.moe_pair_out_rows && d3.moe_pair_out_rows < d3.max_pairs);
    }
}

// A 192-row verify pass writes one pair row per token and expert, with any slot count.
static void test_verify_pair_rows() {
    const size_t need = static_cast<size_t>(ds41::kMaxVerifyRows) * ds41::kTopK;
    assert(need == 1152u);
    for (const size_t W : {size_t(3), size_t(4)}) {
        for (const size_t slots : {size_t(8), size_t(16), size_t(35), size_t(36), size_t(64)}) {
            for (const size_t batch : {size_t(192), size_t(4096), size_t(16384)}) {
                const sa::RuntimeScratchDims d = sa::make_runtime_scratch_dims(batch, slots, ds41::kMaxCtx, W);
                assert(d.moe_pair_out_rows >= need);
                assert(d.moe_pair_out_rows >= slots * ds41::kv_layout::kMaxSpecK * 4u);
                verify_layout(d, W == 3u ? "verify_rows_tp3" : "verify_rows_tp4");
            }
        }
    }
}

static void test_cqsp64_cross_layer_topk_regression() {
    // P0 regression: TP4, 4,096-token chunks, prompt 20,736, CQSP-64, L20->L21.
    // Phase 4 MoE (`d_shared_out_`) intentionally aliases Phase 1 (`d_o_local_`) in the arena,
    // so cross-layer retained Cyclic-4 local top-k CANNOT live in `d_o_local_` tail and must
    // use dedicated persistent `d_c4_local_topk_` / `d_c4_local_topk_n_` outside the arena.
    const sa::RuntimeScratchDims d = make_dims(4096u, 16u, ds41::kMaxCtx);
    sa::ScratchArena ar{};
    sa::RuntimeScratchPtrs<Bf16Stub, ds41::longctx::PackedIndexQuery> p{};
    auto never_alloc = [](auto**, size_t, const char*) -> bool { std::abort(); return false; };
    assert(sa::bind_runtime_scratch_arena(ar, d, p, never_alloc));
    uint8_t* const arena_base = reinterpret_cast<uint8_t*>(0x400000000ULL);
    assert(ar.begin_bind(arena_base));
    assert(sa::bind_runtime_scratch_arena(ar, d, p, never_alloc));

    const uintptr_t o_lo = reinterpret_cast<uintptr_t>(p.o_local);
    const Span o_local{"d_o_local", o_lo, o_lo + d.o_local_rows * d.heads_local * d.head_dim * sizeof(Bf16Stub)};
    const uintptr_t s_lo = reinterpret_cast<uintptr_t>(p.shared_out);
    const Span sh_out{"d_shared_out", s_lo, s_lo + d.max_m_pad4 * d.hidden_size * sizeof(float)};
    // Confirm d_o_local_ and d_shared_out_ DO overlap (this is the aliasing that broke L20->L21
    // when c4_local_topk lived in d_o_local_ tail).
    assert(!spans_disjoint(o_local, sh_out));

    // Dedicated c4_local_topk capacity covers any M_sp_q <= (max_M + 3) / 4 rows and lives
    // strictly outside [arena_base, arena_base + ar.peak).
    const size_t c4_sp_cap = (d.max_m + 3u) / 4u;
    const size_t m_sp_q = (4096u + 3u) / 4u; // 1024 rows on TP4 for 4096-token chunk
    assert(m_sp_q <= c4_sp_cap);
    const size_t ded_bytes = sa::c4_local_topk_bytes(d.max_m);
    assert(ded_bytes == c4_sp_cap * (static_cast<size_t>(ds41::kIndexTopK) + 1u) * sizeof(int32_t));
    assert(ded_bytes < 3u * 1024u * 1024u); // ~2.01 MiB at 4K
    // Two and three ranks: sp_stride(max_m, W) rounded up to an even count. One rank keeps the four-rank size.
    const size_t c4_sp_cap2 = static_cast<size_t>(ds41::tp::sp_stride(static_cast<int64_t>(d.max_m), 2));
    assert(c4_sp_cap2 * 2u >= d.max_m && c4_sp_cap2 > c4_sp_cap);
    assert(sa::c4_local_topk_bytes(d.max_m, 2) == c4_sp_cap2 * (static_cast<size_t>(ds41::kIndexTopK) + 1u) * sizeof(int32_t));
    const size_t c4_sp_cap3 = static_cast<size_t>(ds41::tp::sp_stride(static_cast<int64_t>(d.max_m), 3));
    assert(c4_sp_cap3 * 3u >= d.max_m && c4_sp_cap3 > c4_sp_cap);
    assert(sa::c4_local_topk_bytes(d.max_m, 3) == c4_sp_cap3 * (static_cast<size_t>(ds41::kIndexTopK) + 1u) * sizeof(int32_t));
    assert(sa::c4_local_topk_bytes(d.max_m, 1) == ded_bytes);
    assert(ar.saved_bytes() > ded_bytes);
}

static void test_fail_closed_guards() {
    auto never_alloc = [](auto**, size_t, const char*) -> bool { return false; };

    // Misaligned backing pointer rejected.
    sa::ScratchArena a{};
    float* p = nullptr;
    assert(a.bind(p, 64u, "p", never_alloc));
    alignas(256) uint8_t buf[512] = {};
    assert(!a.begin_bind(buf + 16));
    assert(a.failed);

    // Reset/advance past peak rejected.
    sa::ScratchArena b{};
    assert(b.bind(p, 64u, "p", never_alloc));
    assert(!b.reset(b.peak + 256u));
    assert(b.failed);

    // Multiplication overflow rejected.
    sa::ScratchArena c{};
    uint64_t* q = nullptr;
    assert(!c.bind(q, std::numeric_limits<size_t>::max() / 4u, "overflow", never_alloc));
    assert(c.failed);

    // Zero cand_block_size rejected.
    sa::ScratchArena d_ar{};
    sa::RuntimeScratchDims bad = make_dims(64u);
    bad.cand_block_size = 0u;
    sa::RuntimeScratchPtrs<Bf16Stub, ds41::longctx::PackedIndexQuery> sp{};
    assert(!sa::bind_runtime_scratch_arena(d_ar, bad, sp, never_alloc));
    assert(d_ar.failed);

    // Fallback allocation failure propagates cleanly.
    sa::ScratchArena e{};
    int calls = 0;
    auto fail_on_5 = [&](auto** out_ptr, size_t, const char*) -> bool {
        if (++calls == 5) return false;
        *out_ptr = reinterpret_cast<std::remove_reference_t<decltype(*out_ptr)>>(0x300000000ULL);
        return true;
    };
    assert(e.begin_bind(nullptr));
    sa::RuntimeScratchDims good = make_dims(64u);
    assert(!sa::bind_runtime_scratch_arena(e, good, sp, fail_on_5));
    assert(calls == 5);
    assert(e.failed);
}

static sa::ScratchArena measure_arena(const sa::RuntimeScratchDims& d) {
    sa::ScratchArena arena{};
    sa::RuntimeScratchPtrs<Bf16Stub, ds41::longctx::PackedIndexQuery> p{};
    auto never_alloc = [](auto**, size_t, const char*) -> bool { std::abort(); return false; };
    assert(sa::bind_runtime_scratch_arena(arena, d, p, never_alloc));
    return arena;
}

static void test_engram_block_capacity() {
    // d_engram_kv_ (arena) and the Engram rows and dedup buffers (outside) are sized from two constants.
    static_assert(sa::kEngramChunkCap == static_cast<size_t>(ds41::engram_dedup_p24d::kMaxEngramDedupChunk));
    static_assert(sa::kEngramChunkCap == 2304u);
    static_assert(sa::kEngramKvOutDim == 25600u);
    for (const size_t M : {size_t(64), size_t(2048), size_t(2304), size_t(4096), size_t(16384)}) {
        const sa::RuntimeScratchDims d = make_dims(M);
        assert(d.eng_chunk == std::min(d.max_m, sa::kEngramChunkCap));
        assert(d.eng_chunk >= std::min(M, sa::kEngramChunkCap)); // the block cap of run_engram_layer
    }
    // Raising the cap from 2,048 rows adds 12.5 MiB to d_engram_kv_. With the arena that is free: the
    // buffer is alone in its phase, and the attention and MoE phases are larger.
    const size_t kv_added = (sa::kEngramChunkCap - 2048u) * sa::kEngramKvOutDim * sizeof(Bf16Stub);
    assert(kv_added == 13107200u);
    for (const size_t slots : {size_t(16), size_t(64)}) {
        for (const size_t M : {size_t(4096), size_t(8192), size_t(12288), size_t(16384)}) {
            const sa::RuntimeScratchDims now = make_dims(M, slots);
            sa::RuntimeScratchDims before = now;
            before.eng_chunk = 2048u;
            const sa::ScratchArena a = measure_arena(now), b = measure_arena(before);
            assert(a.peak == b.peak);
            assert(a.separate == b.separate + kv_added);
        }
    }
}

// One rank: d_o_local_ and the pair rows only as large as its passes need them. Two to four ranks keep a whole chunk.
static void test_scratch_fit() {
    constexpr double kMiB = 1024.0 * 1024.0;
    const auto peak = [](size_t world, bool fit) {
        sa::ScratchArena a{};
        sa::RuntimeScratchPtrs<Bf16Stub, ds41::longctx::PackedIndexQuery> p{};
        const auto d = sa::make_runtime_scratch_dims(16384u, 16u, 327680u, world, 0u, ds41::kMoeInterSize, ds41::kHiddenSize, fit);
        const bool ok = sa::bind_runtime_scratch_arena(a, d, p, [](auto**, size_t, const char*) { return false; });
        assert(ok && !a.failed);
        (void)ok;
        return static_cast<double>(a.peak);
    };
    const double saved = (peak(1u, false) - peak(1u, true)) / kMiB;
    std::printf("DS41_SCRATCH_FIT: one rank %.2f MiB -> %.2f MiB\n", peak(1u, false) / kMiB, peak(1u, true) / kMiB);
    assert(saved > 1000.0 && saved < 1010.0);
    for (size_t world : {size_t{2}, size_t{3}, size_t{4}}) assert(peak(world, false) == peak(world, true));

    for (const size_t max_m : {size_t{68}, size_t{4100}, size_t{16388}}) {
        for (const size_t slots : {size_t{1}, size_t{16}, size_t{64}}) {
            const size_t rows = sa::o_local_rows(max_m, slots, 1, true);
            assert(rows <= max_m && sa::o_local_rows(max_m, slots, 1, false) == max_m);
            for (int world : {2, 3, 4}) assert(sa::o_local_rows(max_m, slots, world, true) == max_m);
            if (rows == max_m) continue;
            // The widest draft, and the input of an mHC kernel with two CTAs of 16 rows on each of 48 SMs.
            assert(rows >= slots * static_cast<size_t>(ds41::kv_layout::kMaxSpecK + 1));
            const size_t bytes = rows * ds41::kNumHeads * ds41::kHeadDim * 2u;
            assert(bytes >= size_t{96} * 16u * ds41::kHiddenSize * 2u);
        }
    }
}

int main() {
    assert(make_dims(192u, 1u).moe_pair_out_rows >= 192u * ds41::kTopK);
    test_env_and_digest();
    test_verify_pair_rows();
    test_engram_block_capacity();
    test_cqsp64_cross_layer_topk_regression();
    test_fail_closed_guards();
    test_scratch_fit();

    double peak16 = 0.0, saved16 = 0.0;
    double peak12 = 0.0, saved12 = 0.0;
    double peak8  = 0.0, saved8  = 0.0;
    // Production TP4 geometry (`max_slots=64`, `kMaxSpecK=8`) + `max_slots=16` (`prod.conf`).
    verify_layout(make_dims(16384u, 64u), "M=16384_s64", &peak16, &saved16);
    verify_layout(make_dims(12288u, 64u), "M=12288_s64", &peak12, &saved12);
    verify_layout(make_dims(8192u,  64u), "M=8192_s64",  &peak8,  &saved8);
    double peak16_s16 = 0.0, saved16_s16 = 0.0;
    verify_layout(make_dims(16384u, 16u), "M=16384_s16", &peak16_s16, &saved16_s16);
    verify_layout(make_dims(4096u,  16u), "M=4096_s16");
    verify_layout(make_dims(512u,   16u), "M=512_s16");
    verify_layout(make_dims(64u,    16u), "M=64_s16");

    // Edge cases: shared_up > shared_out, inter_rank != 576, 64K ctx (lctx_max_m=32), max_slots=128.
    verify_layout(make_dims(1024u, 128u, ds41::kMaxCtx, 576u, 8192u, 5120u), "shared_up>shared_out");
    verify_layout(make_dims(1024u, 64u, 65536u, 512u, 2304u, 5120u), "inter512_64k");

    const double c4_16 = static_cast<double>(sa::c4_local_topk_bytes(make_dims(16384u, 64u).max_m)) / (1024.0 * 1024.0);
    const double c4_12 = static_cast<double>(sa::c4_local_topk_bytes(make_dims(12288u, 64u).max_m)) / (1024.0 * 1024.0);
    const double c4_8  = static_cast<double>(sa::c4_local_topk_bytes(make_dims(8192u,  64u).max_m)) / (1024.0 * 1024.0);
    const double net16_s64 = saved16 - c4_16;
    const double net16_s16 = saved16_s16 - c4_16;
    const double net12_s64 = saved12 - c4_12;
    const double net8_s64  = saved8  - c4_8;

    std::printf(
        "test_scratch_arena_host: M=16384 peak=%.2f MiB net_saved=%.2f MiB (s16=%.2f) | "
        "M=12288 peak=%.2f MiB net_saved=%.2f MiB | M=8192 peak=%.2f MiB net_saved=%.2f MiB\n",
        peak16, net16_s64, net16_s16, peak12, net12_s64, peak8, net8_s64);

    // 22-buffer layout (d_moe_act_fp8_/sc_ kept independent for paired-32K 2x swaps): ~992 MiB/rank at 16K/64-slot.
    assert(net16_s16 >= 880.0 && net16_s16 <= 1050.0);
    assert(net16_s64 >= 900.0 && net16_s64 <= 1070.0);
    assert(net12_s64 >= 700.0 && net12_s64 <= 870.0);
    assert(net8_s64  >= 500.0 && net8_s64  <= 670.0);
    std::printf("test_scratch_arena_host PASS\n");
    return 0;
}
