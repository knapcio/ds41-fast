// Host verification for extended 4-rank W2 grouping geometry (`ds41::w2_group::quarters`
// and `swap_span`):
//   1. Exhaustively sweeps all 8,192 second-chunk lengths (8,193..16,384 paired with 16,384)
//      through `select_pingpong_mode`, `plan_w2_direct_mr_bands`, and `quarters`, proving
//      geometric coverage rises from 4 to 1,760 (default bands) and 2,048 (10-band preference),
//      including decimal 32,000 and the final pair of 128,000.
//   2. Models the exact bounded two-pass reverse-pick algorithm of `rt_w2_group_free_first_kernel`
//      using `swap_span(l) = max(F1, A2)` and verifies 100% bit-exact agreement with unrestricted
//      `w2_group_reference::make_quarters` across 11 pair lengths (24,580..32,768), all 4 self
//      ranks, natural topic mixtures, and worst-case adversarial A1-sorts-last routings (forcing
//      512 earlier-than-A2 picks at 32,000 and 4,100 at 24,580).
//   3. Verifies bit-identical exchanges on the legacy 4 sizes (32,756..32,768), fail-closed
//      rejection of out-of-bounds layouts, and `kMapRevision == 2` agreement tag bump.
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_group.hpp"
#include "w2_group_reference.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace wg  = ds41::w2_group;
namespace pp  = ds41::pingpong;
namespace p16 = ds41::prefill_p16b;
namespace ref = w2_group_reference;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)

namespace {

ref::HostCsr csr_of(const std::vector<std::array<int, 6>>& rows) {
    ref::HostCsr c;
    std::array<std::vector<std::pair<int32_t, uint8_t>>, ds41::kNumRoutedExperts> by_e;
    for (size_t r = 0; r < rows.size(); ++r) {
        auto six = rows[r];
        std::sort(six.begin(), six.end());
        for (uint8_t s = 0; s < 6; ++s) {
            by_e[static_cast<size_t>(six[s])].push_back({static_cast<int32_t>(r), s});
        }
    }
    c.offs.push_back(0);
    for (int e = 0; e < ds41::kNumRoutedExperts; ++e) {
        if (by_e[static_cast<size_t>(e)].empty()) continue;
        c.eids.push_back(e);
        for (const auto& [row, sl] : by_e[static_cast<size_t>(e)]) {
            c.rows.push_back(row);
            c.rw.push_back(0.125f + 0.05f * static_cast<float>(sl));
            c.slot.push_back(sl);
        }
        c.offs.push_back(static_cast<int32_t>(c.rows.size()));
    }
    return c;
}

// Exact host mirror of `rt_w2_group_free_first_kernel`'s bounded two-pass exchange using `swap_span(l)`.
struct BoundedResult {
    ref::HostMap map;
    int          saved          = 0;
    int          total_swaps    = 0;
    int          earlier_than_a2 = 0;
    bool         spare_underflow = false;
};

BoundedResult make_quarters_bounded(const wg::Layout& l, const ref::HostCsr& c, int self, int least) {
    BoundedResult out;
    out.map = ref::sort_rows(l, c, self);
    const int last = l.to[3].stride;
    const int span = wg::swap_span(l);
    const int a2_start = l.own - last - l.to[2].stride;

    for (int r = 0; r < l.world; ++r) {
        std::vector<int> pick0, pick1;
        pick0.reserve(static_cast<size_t>(last));
        pick1.reserve(static_cast<size_t>(span));
        for (int k = 0; k < last; ++k) {
            const int place = l.own - 1 - k;
            if (out.map.old_of[static_cast<size_t>(l.new_row(r, place))] < l.from[1].first) {
                pick0.push_back(place);
            }
        }
        for (int k = 0; k < span; ++k) {
            const int place = l.own - 1 - last - k;
            if (out.map.old_of[static_cast<size_t>(l.new_row(r, place))] >= l.from[1].first) {
                pick1.push_back(place);
            }
        }
        if (pick1.size() < pick0.size()) out.spare_underflow = true;
        const size_t swaps = std::min(pick0.size(), pick1.size());
        out.total_swaps += static_cast<int>(swaps);
        for (size_t k = 0; k < swaps; ++k) {
            const int a = pick0[k];
            const int b = pick1[k];
            if (b < a2_start) ++out.earlier_than_a2;
            const int na = l.new_row(r, a);
            const int nb = l.new_row(r, b);
            std::swap(out.map.old_of[static_cast<size_t>(na)], out.map.old_of[static_cast<size_t>(nb)]);
            out.map.new_of[static_cast<size_t>(out.map.old_of[static_cast<size_t>(na)])] = na;
            out.map.new_of[static_cast<size_t>(out.map.old_of[static_cast<size_t>(nb)])] = nb;
            if (r == self) std::swap(out.map.own[static_cast<size_t>(a)], out.map.own[static_cast<size_t>(b)]);
        }
    }
    out.saved = ref::saved_visits(l, c, out.map);
    if (out.spare_underflow || out.saved < least) {
        std::iota(out.map.new_of.begin(), out.map.new_of.end(), 0);
        std::iota(out.map.old_of.begin(), out.map.old_of.end(), 0);
        std::iota(out.map.own.begin(), out.map.own.end(), 0);
    }
    ref::place_pairs(l, c, out.map);
    return out;
}

std::array<int, 4> pair_parts_for(int m1, int m2) {
    auto split_chunk = [](int m) -> std::pair<int, int> {
        pp::PingPongConfig cfg{};
        cfg.total_tokens            = m;
        cfg.world_size              = 4;
        cfg.sp_active               = true;
        cfg.worst_rank_free_mib     = 64000;
        cfg.hard_ram_floor_mib      = 3072;
        cfg.runtime_checks_scratch  = true;
        cfg.h16_asym_split          = true;
        const auto sel = pp::select_pingpong_mode(cfg);
        CHECK(sel.split.valid);
        return {sel.split.a_tokens, sel.split.b_tokens};
    };
    const auto [a1, b1] = split_chunk(m1);
    const auto [a2, b2] = split_chunk(m2);
    return {a1, b1, a2, b2};
}

void test_geometry_sweep_8192() {
    constexpr size_t kCap12M = 12u << 20;
    constexpr int    kH      = ds41::kHiddenSize;

    const auto run_sweep = [&](int pref_bands) {
        int band_ok = 0, old_ok = 0, new_ok = 0;
        bool saw_32000 = false, saw_128000_tail = false;
        for (int m2 = 8193; m2 <= 16384; ++m2) {
            const auto parts = pair_parts_for(16384, m2);
            bool all_512_nopad = true;
            for (int n : parts) {
                const auto p = p16::plan_w2_direct_mr_bands(n, kH, kCap12M, 0, 0, pref_bands, -1, 4);
                if (!p.valid || p.band_cols != wg::kBandTiles * 256 || p.pad_zero_count != 0) {
                    all_512_nopad = false;
                    break;
                }
            }
            if (!all_512_nopad) continue;
            ++band_ok;
            const int s0 = parts[0] / 4, s2 = parts[2] / 4, s3 = parts[3] / 4;
            const bool old_guard = (parts[0] % 4 == 0 && parts[1] % 4 == 0 && parts[2] % 4 == 0 && parts[3] % 4 == 0) &&
                                   (s2 >= s0) && (s2 + s3 <= wg::kMaxTail);
            if (old_guard) ++old_ok;
            const auto lay = wg::quarters(parts, 4);
            if (lay.world == 4) {
                ++new_ok;
                if (16384 + m2 == 32000) saw_32000 = true;
                if (m2 == 13312) saw_128000_tail = true; // 128000 = 3 * 32768 + 16384 + 13312
            }
        }
        CHECK(old_ok == 4);
        CHECK(new_ok == band_ok);
        CHECK(saw_32000);
        CHECK(saw_128000_tail);
        return new_ok;
    };

    const int auto_cov = run_sweep(0);
    const int b10_cov  = run_sweep(10);
    CHECK(auto_cov == 1760);
    CHECK(b10_cov == 2048);
}

void test_bounded_equivalence_and_adversarial() {
    const std::array<int, 11> totals = {
        24580, 25600, 26624, 28672, 29696, 32000, 32752, 32756, 32760, 32764, 32768};

    // 1. Natural 4-topic distribution across all 11 pair sizes and all 4 ranks.
    for (int tot : totals) {
        const auto parts = pair_parts_for(16384, tot - 16384);
        const auto l = wg::quarters(parts, 4);
        CHECK(l.world == 4 && l.rows == tot);

        std::mt19937 rng(static_cast<uint32_t>(90 + tot));
        std::vector<std::array<int, 6>> rows(static_cast<size_t>(tot));
        for (int r = 0; r < tot; ++r) {
            const unsigned topic = std::array<unsigned, 10>{0, 1, 1, 2, 2, 2, 3, 3, 3, 3}[rng() % 10u];
            const unsigned from = topic * 96u;
            for (int s = 0; s < 6; ++s) {
                do {
                    rows[static_cast<size_t>(r)][static_cast<size_t>(s)] = static_cast<int>(from + rng() % 96u);
                } while (std::find(rows[static_cast<size_t>(r)].begin(),
                                   rows[static_cast<size_t>(r)].begin() + s,
                                   rows[static_cast<size_t>(r)][static_cast<size_t>(s)]) !=
                         rows[static_cast<size_t>(r)].begin() + s);
            }
        }
        const auto c = csr_of(rows);
        for (int self = 0; self < 4; ++self) {
            int want_saved = 0;
            const auto want = ref::make_quarters(l, c, self, wg::kMinSavedVisits, &want_saved);
            const auto got  = make_quarters_bounded(l, c, self, wg::kMinSavedVisits);
            CHECK(!got.spare_underflow);
            CHECK(got.saved == want_saved);
            CHECK(got.saved >= wg::kMinSavedVisits);
            CHECK(ref::check_map(l, c, got.map, self).empty());
            CHECK(!ref::first_part_in_last_set(l, got.map));
            CHECK(got.map.new_of == want.new_of && got.map.old_of == want.old_of &&
                  got.map.own == want.own && got.map.bounds == want.bounds &&
                  got.map.row13 == want.row13 && got.map.row2 == want.row2 &&
                  got.map.rw == want.rw && got.map.slot == want.slot);
        }
    }

    // 2. Adversarial A1-sorts-last stress test: A1 rows get experts {0..5} (most frequent),
    //    every remaining row t gets 6 + (6*t + j) % 378 so A1 sorts into the very last places (B2).
    //    Forces earlier-than-A2 picks whenever A2 < F1!
    for (int tot : totals) {
        const auto parts = pair_parts_for(16384, tot - 16384);
        const auto l = wg::quarters(parts, 4);
        CHECK(l.world == 4 && l.rows == tot);

        std::vector<std::array<int, 6>> rows(static_cast<size_t>(tot));
        for (int r = 0; r < tot; ++r) {
            if (r < parts[0]) {
                rows[static_cast<size_t>(r)] = {0, 1, 2, 3, 4, 5};
            } else {
                const int t = r - parts[0];
                for (int j = 0; j < 6; ++j) {
                    rows[static_cast<size_t>(r)][static_cast<size_t>(j)] = 6 + (6 * t + j) % 378;
                }
            }
        }
        const auto c = csr_of(rows);
        for (int self = 0; self < 4; ++self) {
            int want_saved = 0;
            const auto want = ref::make_quarters(l, c, self, 1, &want_saved);
            const auto got  = make_quarters_bounded(l, c, self, 1);
            CHECK(!got.spare_underflow);
            CHECK(got.saved == want_saved);
            CHECK(ref::check_map(l, c, got.map, self).empty());
            CHECK(!ref::first_part_in_last_set(l, got.map));
            CHECK(got.map.new_of == want.new_of && got.map.old_of == want.old_of &&
                  got.map.own == want.own && got.map.bounds == want.bounds &&
                  got.map.row13 == want.row13 && got.map.row2 == want.row2 &&
                  got.map.rw == want.rw && got.map.slot == want.slot);
            if (tot == 32000 && self == 0) CHECK(got.earlier_than_a2 == 512 && got.saved >= wg::kMinSavedVisits);
            if (tot == 24580 && self == 0) CHECK(got.earlier_than_a2 == 4100 && got.total_swaps == 4100);
            if (tot >= 32756 && self == 0) CHECK(got.earlier_than_a2 == 0); // legacy layouts unchanged!
        }
    }
}

void test_revision_and_bounds() {
    CHECK(wg::kMapRevision == 2);
    // Agreement tag must differ from kMapRevision == 1 so mismatched cluster binaries fail startup cleanly.
    uint64_t rev1_tag = 14695981039346656037ull;
    for (const uint64_t v : {uint64_t(1), uint64_t(wg::kPairGain), uint64_t(wg::kVisitCost),
                             uint64_t(wg::kFixedCost), uint64_t(wg::kMinSavedVisits), uint64_t(wg::kMaxTail)}) {
        rev1_tag = (rev1_tag ^ v) * 1099511628211ull;
    }
    CHECK(wg::agreement_tag() != rev1_tag);

    // Reject world != 4, non-positive, non-divisible, last > kMaxTail, span > kMaxTail, own > 65536.
    CHECK(wg::quarters({9216, 7168, 8704, 6912}, 2).world == 0);
    CHECK(wg::quarters({9216, 7168, 8704, 6912}, 3).world == 0);
    CHECK(wg::quarters({9216, 7168, -4, 6912}, 4).world == 0);
    CHECK(wg::quarters({9216, 7168, 8702, 6912}, 4).world == 0);
    CHECK(wg::quarters({9216, 7168, 8704, 4 * (wg::kMaxTail + 1)}, 4).world == 0);
    CHECK(wg::quarters({4 * (wg::kMaxTail + 1), 7168, 8704, 6912}, 4).world == 0);
    CHECK(wg::quarters({9216, 7168, 4 * (wg::kMaxTail + 1), 6912}, 4).world == 0);
    CHECK(wg::quarters({9216, 4 * 60000, 8704, 6912}, 4).world == 0);
    // Exact boundary acceptance: last == kMaxTail and span == kMaxTail, plus own == 65,536 accept / 65,537 reject.
    const auto bnd = wg::quarters({4 * wg::kMaxTail, 4, 4, 4 * wg::kMaxTail}, 4);
    CHECK(bnd.world == 4 && wg::swap_span(bnd) == wg::kMaxTail && bnd.to[3].stride == wg::kMaxTail);
    const auto own_max = wg::quarters({16384, 212992, 16384, 16384}, 4);
    CHECK(own_max.world == 4 && own_max.own == 65536 && own_max.rows == 262144);
    CHECK(wg::quarters({16384, 212996, 16384, 16384}, 4).world == 0);
}

} // namespace

int main() {
    test_geometry_sweep_8192();
    test_bounded_equivalence_and_adversarial();
    test_revision_and_bounds();
    std::printf("PASS: test_w2_quarters_host (8192-width sweep 4->1760/2048 + bounded swap_span exact parity)\n");
    return 0;
}
