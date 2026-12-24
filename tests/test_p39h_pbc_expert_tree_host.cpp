#include "ds41_c1_dinkelbach.hpp"
#include "ds41_cert_head_tc.hpp"
#include "ds41_cpu_ref.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_inline_w2_scales.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void test_scales() {
    using namespace ds41::inline_w2;
    uint32_t word = 0;
    uint8_t decoded[kScales]{};
    // Every legal (base, mask), including noncanonical all-ones and 255.
    for (unsigned base = 0; base <= 255; ++base) {
        for (uint32_t mask = 0; mask <= kMask; ++mask) {
            const bool valid = pack(static_cast<uint8_t>(base), mask, word);
            assert(valid == (base != 255 || mask == 0));
            if (!valid) continue;
            assert(word == (base << 18 | mask));
            assert(is_inline(word) && decode(word, decoded));
            for (unsigned j = 0; j < kScales; ++j)
                assert(decoded[j] == base + ((mask >> j) & 1u));
            if (base == 127) {
                uint32_t canonical = 0;
                assert(encode(decoded, 0, canonical));
                assert(canonical == (mask == kMask ? 128u << 18 : word));
            }
        }
    }
    assert(!pack(0, kMask + 1, word));
    assert(!decode(kReserved, decoded));
    assert(!decode((255u << 18) | 1, decoded));

    // Verify offsets against the production host encoder for mixed hybrid rows.
    constexpr int n = 5120;
    std::vector<uint8_t> raw(n * kScales);
    for (int i = 0; i < n; ++i) {
        const int span = i % 3 == 0 ? 1 : (i % 3 == 1 ? 3 : 255);
        for (unsigned j = 0; j < kScales; ++j)
            raw[i * kScales + j] = static_cast<uint8_t>(i % (256 - span) +
                (j == 0 ? 0 : j == 1 ? span : int(j * 17 + i) % (span + 1)));
    }
    const auto hybrid = ds41::ref::encode_ue8m0_scales_hybrid(raw.data(), n, kScales);
    const auto* bytes = hybrid.bytes.data();
    size_t off = 0;
    for (int i = 0; i < n; ++i) {
        const uint8_t* row = raw.data() + i * kScales;
        const unsigned mode = bytes[off];
        const size_t len = mode == 1 ? 5 : mode == 2 ? 7 : 19;
        assert(encode(row, off, word));
        assert(is_inline(word) == (mode == 1));
        if (mode != 1) assert(word == (kFallback | off));
        assert(decode(word, decoded, bytes, hybrid.bytes.size()));
        assert(std::memcmp(row, decoded, kScales) == 0);
        assert(decode(kFallback | off, decoded, bytes, off + len));
        assert(std::memcmp(row, decoded, kScales) == 0);
        assert(!decode(kFallback | off, decoded, bytes, off + len - 1));
        off += len;
    }
    assert(off == hybrid.bytes.size());
    assert(!encode(raw.data() + kScales, kFallback, word));
    assert(encode(raw.data() + kScales, kFallback - 1, word) && word == UINT32_MAX);
    assert(!decode(word, decoded, bytes, off));
}

struct Slot {
    int slot_id = 1, verify_row_offset = 0, draft_row_offset = 4, k_slot = 3;
    int fork_sib_row = 6, fork_depth = 1, fork_alt_tok = 24;
    uint64_t seed = UINT64_MAX - 100, base_pos = 1ull << 40;
    float target_temp = 0.75f;
    double draft_temp = 0.812345678901;
    int draft_tokens[8]{12, 13, 14}, sam_tok[8]{-1, 23, 14};
    uint8_t sam_kind[8]{0, 1, 2};
    double sam_alpha[8]{0., 0.23, 1.};
};

void test_metadata() {
    using Slab = ds41::cert_p17c::BlockVerifyMetaSlab;
    Slab h{}, d{};
    Slot slots[2];
    slots[1].verify_row_offset = 4;
    slots[1].k_slot = 1;
    slots[1].sam_kind[0] = 2;
    slots[1].draft_temp = 0.;
    slots[1].fork_sib_row = -1;
    slots[1].seed = 33;
    h.any_uncert = 1;
    h.uncert_row_mask[6] = 1;
    assert(h.pack(slots, 2, 7, 4, 7));
    assert(Slab::pack_hfd(h.hfd, slots, 2, 4, 6, 6));
    auto copy = [](Slab& to, const Slab& from, size_t offset, size_t bytes) {
        assert(offset <= sizeof(to) && bytes <= sizeof(to) - offset);
        std::memcpy(reinterpret_cast<char*>(&to) + offset,
                    reinterpret_cast<const char*>(&from) + offset, bytes);
    };
    copy(d, h, Slab::upload_offset(), sizeof(h) - Slab::upload_offset());
    assert(!d.any_uncert && !d.uncert_row_mask[6]);
    assert(d.hfd.slot_ids[0] == 1 && d.hfd.k_neural[0] == 2 && d.hfd.d_off[0] == 4);
    assert(d.hfd.inv_tq[0] == 1. / slots[0].draft_temp && d.hfd.slot_ids[1] == -1);
    assert(d.slot_item_off[1] == 4 && d.slot_draft_off[1] == 3 && d.slot_k[1] == 1);
    assert(d.slot_fork_item_idx[0] == 6 && d.slot_fork_item_idx[1] == -1);
    assert(d.slot_fork_depth[0] == 1 && d.slot_fork_alt_tok[0] == 24);
    assert(d.tok_ids[2] == 14 && d.d_row[2] == -2 && d.row_draft_tok[3] == -1);
    assert(d.sam_alpha[1] == 0.23 && d.row_sam_tok[1] == 23 && d.r2_sam_kind[1] == 1);
    assert(d.r2_d_row[3] == -1 && d.r2_d_row[4] == -2 && d.r2_d_row[6] == -1);
    assert(d.r2_inv_tq[4] == d.r2_inv_tp[4] && d.r2_inv_tp[6] == 1. / slots[0].target_temp);
    assert(d.pos[6] == slots[0].base_pos + 2 && d.seeds[6] == slots[0].seed && d.seeds[5] == 33);
    for (int n = 1; n <= Slab::rows; ++n) {
        d.r1[Slab::rows - n].w_hi[8] = n;
        d.results[n - 1].emitted_token = 100 + n;
        d.any_uncert = n;
        copy(h, d, Slab::download_offset(n), Slab::download_bytes(n));
        assert(h.any_uncert == n && h.results[n - 1].emitted_token == 100 + n);
        assert(h.r1[Slab::rows - n].w_hi[8] == n);
    }
    assert(!h.pack(slots, 2, 6, 4, 7));
    assert(!h.pack(slots, 2, 7, 4, 6));
    assert(!h.pack(slots, 2, 7, 4, Slab::items + 1));
    assert(!Slab::pack_hfd(h.hfd, slots, 2, 4, 5, 6));
    assert(h.pack(slots, 2, 7, 4, 7) && !h.any_uncert);
}

void test_tree() {
    using namespace ds41::c1_dink;
    unsetenv("DS41_C1_DINKELBACH");
    unsetenv("DS41_C1_EXPERT_AWARE_TREE");
    assert(!C1DinkelbachConfig::from_env().enabled);
    setenv("DS41_C1_EXPERT_AWARE_TREE", "1", 1);
    setenv("DS41_SPEC_K_MAX", "7", 1);
    auto ctrl = C1DinkelbachController::from_env(true);
    assert(ctrl.cfg.enabled && ctrl.cfg.expert_aware);
    const float easy[8]{.95f,.95f,.95f,.95f,.95f,.95f,.95f,.95f};
    const float hard[7]{.97f,.92f,.89f,.15f,.99f,.99f,.99f};
    assert(ctrl.plan(8, easy).k_star == 7 && ctrl.plan(6, easy).k_star == 6);
    const auto short_plan = ctrl.plan(7, hard);
    assert(short_plan.k_star == 3 && short_plan.m_eff == 4);
    // Six rows anchor at 18.25 experts per layer; four rows: 6 + (17.5 - 6) * 12.25 / 17.
    assert(std::abs(short_plan.expected_experts_per_layer - 14.287) < .001);
    assert(std::abs(ctrl.plan(5, easy).expected_experts_per_layer - 18.25) < 1e-8);
    const float steady[5]{.66f, .52f, .37f, .35f, .31f};
    const auto full = ctrl.plan(5, steady);
    assert(full.k_star == 5 && full.survival[4] == steady[4]);
    assert(short_plan.survival[4] == short_plan.survival[3]);
    const float last_weak[7]{.9f, .9f, .9f, .9f, .9f, .9f, .01f};
    assert(ctrl.plan(7, last_weak).k_star == 6);
    assert(ctrl.plan(8, nullptr).used_fallback && ctrl.plan(8, nullptr).k_star == 7);
    setenv("DS41_SPEC_K_MAX", "4", 1);
    assert(C1DinkelbachController::from_env().plan(8, easy).k_star == 4);
    unsetenv("DS41_SPEC_K_MAX");
    unsetenv("DS41_C1_EXPERT_AWARE_TREE");

    const float conf[7]{.52f,.95f,.9f,.04f,.6f,.6f,.6f};
    const double p1[7]{.51}, p2[7]{.44};
    const int32_t alt[7]{1};
    const auto fork = ctrl.plan(7, conf, p1, p2, alt);
    assert(fork.use_fork && fork.fork_depth == 0 && fork.fork_alt_tok == 1 && fork.m_eff <= 8);
    assert(fork.fork_dt_ms == 1.46 * .735);

    // Check the actual shared-Gumbel verifier against target-only sampling
    // through every acceptance length and a forced sibling hit.
    constexpr int v = 11;
    constexpr uint64_t pos = (1ull << 37) + 77;
    for (float temp : {0.f, 1.f}) {
        for (uint64_t seed = 0; seed < 100; ++seed) {
            ds41::SampleParams sp{seed, temp, 1.f, 0};
            float logits[8][v]{};
            logits[0][1] = 100.f;
            for (const auto& plan : {short_plan, ctrl.plan(7, easy), fork}) {
                int32_t target[8]{}, draft[7]{};
                for (int j = 0; j <= plan.k_star; ++j)
                    target[j] = ds41::sample_token_exact(logits[j], v, pos + j, sp);
                for (int a = 0; a <= plan.k_star; ++a) {
                    for (int j = 0; j < plan.k_star; ++j)
                        draft[j] = j == a ? (target[j] + 1) % v : target[j];
                    const auto result = ds41::gumbel_top8::verify_shared_gumbel_exact_with_fork(
                        &logits[0][0], draft, plan.k_star, v, pos, sp, plan.fork_depth,
                        plan.fork_alt_tok, logits[1], 4);
                    assert(result.accepted_drafts == a && result.fork_hit == (plan.use_fork && a == 0));
                    assert(result.emitted_count == a + 1 + int(result.fork_hit));
                    for (int j = 0; j < result.emitted_count; ++j)
                        assert(result.emitted_tokens[j] == target[j]);
                }
            }
        }
    }
}
} // namespace

int main() {
    test_metadata();
    test_tree();
    test_scales();
    std::puts("PASS P39H PB-Cert/HFD, expert-aware C1, exhaustive W2 descriptors");
}
