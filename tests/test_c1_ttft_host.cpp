#include "ds41_decode_stage_telemetry.hpp"
#include "ds41_decode_moe_lpt.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>

using namespace ds41;
namespace lpt = ds41::decode_moe_lpt;

static void profile() {
    using namespace p36a;
    assert(profile_enabled("1", 0));
    for (auto v : {static_cast<const char*>(nullptr), "", "0", "10", "off"})
        assert(!profile_enabled(v, 0));
    for (int r = 1; r < kWorldSize; ++r) assert(!profile_enabled("1", r));
    // DS41_PROFILE_RANK moves the profile to one rank or all of them. It never turns it on.
    for (const auto& [value, want] : {std::pair{"-1", -1}, {"0", 0}, {"1", 1}, {"2", 2}, {"3", 3},
                                      {"", 0}, {"4", 0}, {"-2", 0}, {"12", 0}, {"all", 0}}) {
        assert(profile_rank(value) == want);
        setenv("DS41_PROFILE_RANK", value, 1);
        for (int r = 0; r < kWorldSize; ++r) {
            assert(profile_enabled("1", r) == (want < 0 || r == want));
            assert(!profile_enabled("0", r) && !profile_enabled(nullptr, r));
        }
    }
    unsetenv("DS41_PROFILE_RANK");
    assert(profile_rank(nullptr) == 0 && profile_requested("1") && !profile_requested("0") && !profile_requested(nullptr));
    uint64_t stamps[StampCount]{};
    assert(!summarize(stamps, 0, kNumLayers).valid);
    for (int replay = 1; replay <= 3; ++replay) {
        uint64_t now = (1ULL << 57) + replay * 1000000000ULL;
        for (int l = 0; l < kNumLayers; ++l) {
            if (l == 1 || l == 14) now += 9000000; // staging outside segments
            auto* p = stamps + offset(l, AttnMhc);
            p[0] = now;
            for (int i = 1; i <= LayerEnd; ++i) {
                now += replay * i * 1000;
                p[i] = now;
            }
        }
        stamps[Head] = now;
        stamps[Head + 1] = now + 12345;
        for (int first : {0, 1, 14, 39}) {
            const auto t = summarize(stamps, first, kNumLayers);
            assert(t.valid && t.head_ns == 12345);
            for (int i = 0; i < LayerEnd; ++i)
                assert(t.us(static_cast<Edge>(i)) == (kNumLayers - first) * (i + 1) * replay);
        }
        stamps[offset(13, MoeAr)] = 0;
        assert(!summarize(stamps, 0, kNumLayers).valid);
    }
    assert(!summarize(nullptr, 0, kNumLayers).valid);
    assert(!summarize(stamps, 1, 1).valid);
    assert(!summarize(stamps, -1, 1).valid);
    assert(!summarize(stamps, 0, kNumLayers + 1).valid);
}

static void profile_dispatch() {
    // M=31 is the tail of a 16415-token request after a 16K chunk.
    // Reproduce rank 0 profiling and the optional rank 0 shared expert.
    static_assert(lpt::profile_lpt_separately(true, 1));
    static_assert(!lpt::profile_lpt_separately(false, 1));
    for (bool replicated : {false, true}) for (bool profiling : {false, true}) {
        for (int rank = 0; rank < kWorldSize; ++rank) {
            const bool separate = lpt::profile_lpt_separately(profiling && rank == 0, kWorldSize);
            const bool shared = !replicated || rank == 0;
            for (int m = 1; m <= 96; ++m) {
                const bool extended = lpt::extend_prompt_lpt(true, m, 576, lpt::LptGateMode::Auto, separate);
                const bool enabled = extended || lpt::decode_moe_lpt_enabled(m, 2);
                const bool c1_short = m < lpt::kLptMinM && c1::supports(m, kHiddenSize, 576, shared, 0, 0);
                const lpt::LptDispatch route{m, enabled, extended, replicated, separate};
                for (bool asym : {false, true}) {
                    const bool two = route.allow_two_wave(lpt::lpt_wormhole_w0_cols(m, true, asym));
                    assert(two == (m >= (asym ? 6 : 9) && m <= 32));
                    const bool four = m > 8 && !two;
                    assert(route.use_pair(c1_short, four) == (m <= 32 && (m >= 4 || !replicated)));
                    assert(route.use_pair(c1_short, false) == (m >= 4 || !replicated));
                }
            }
        }
    }
}

static void dispatch() {
    using Gate = lpt::LptGateMode;
    static_assert(lpt::detail::kLptThreeCtaBytes<true> <= 32768);
    static_assert(lpt::detail::LptComputeUnionT<false,true>::W2_STRIDE == 36);
    static_assert(lpt::lpt_fused_grid(96, kHiddenSize, 48, 4) == 144);
    for (int m = 1; m <= 129; ++m) {
        const bool ok = m >= 33 && m <= 96;
        assert(p36a::prompt_lpt(m, true, true, true, m, m - 1) == ok);
        assert(!p36a::prompt_lpt(m, false, true, true, m, m - 1));
        assert(!p36a::prompt_lpt(m, true, false, true, m, m - 1));
        assert(!p36a::prompt_lpt(m, true, true, false, m, m - 1));
        assert(!p36a::prompt_lpt(m, true, true, true, m + 1, m - 1));
        assert(!p36a::prompt_lpt(m, true, true, true, 0, -1));
        const bool extended = lpt::extend_prompt_lpt(true, m, 576, Gate::Auto, false);
        assert(extended == ok);
        assert(p36a::prefer_prompt_lpt_pair(extended, true, c1::opt_in("1")) == ok);
        assert(!p36a::prefer_prompt_lpt_pair(extended, false, true));
        for (auto v : {static_cast<const char*>(nullptr), "", "0", "10", "true"})
            assert(!p36a::prefer_prompt_lpt_pair(extended, true, c1::opt_in(v)));
        assert(!lpt::extend_prompt_lpt(false, m, 576, Gate::Auto, false));
        assert(!lpt::extend_prompt_lpt(true, m, 576, Gate::Auto, true));
        assert(!lpt::extend_prompt_lpt(true, m, 576, Gate::Off, false));
        assert(!lpt::extend_prompt_lpt(true, m, 512, Gate::Auto, false));
        assert(lpt::decode_moe_lpt_enabled(m, 2) == (m >= 4 && m <= 32));
        assert(lpt::prompt_mode(ok, -1) == (ok ? 4 : -1));
        for (int i = 0; i <= 5; ++i) assert(lpt::prompt_mode(ok, i) == -1);
    }
    for (int batch = 1; batch <= 16; ++batch) {
        assert(!p36a::compact_mtp2(false, batch));
        for (int k = 1; k < kDsparkBlockSize; ++k)
            for (int i = 0; i < batch * k; ++i)
                if (!p36a::compact_mtp2(true, batch))
                    assert((i / k) * kDsparkBlockSize + i % k == i);
        assert(p36a::compact_mtp2(true, batch) == (batch > 1));
    }
}

template<int K, int Sink>
static void compact_dispatch() {
    for (int m = 0; m <= 96; ++m) for (int h : {4096, kHiddenSize}) {
        const bool eligible = m >= 1 && m <= 8 && h == 5120 && K == 576 && Sink < 2;
        for (bool w13 : {false, true}) for (bool w2 : {false, true}) {
            int calls = 0;
            lpt::dispatch_compact_lpt<K, Sink>(m, h, {w13, w2}, [&](auto a, auto b) {
                ++calls;
                assert(a.value == (eligible && w13));
                assert(b.value == (eligible && w2));
            });
            assert(calls == 1);
        }
    }
}

static void warp_order() {
    std::mt19937 rng(39);
    for (int m = 1; m <= 8; ++m) for (int n = kTopK; n <= m * kTopK; ++n) {
        // Vary the position of hot experts, including across lanes 31/32.
        std::vector<int> counts(n, 1);
        for (int extra = 0; extra < m * kTopK - n; ++extra)
            ++counts[extra / (m - 1)];
        for (int trial = 0; trial < 64; ++trial) {
            std::shuffle(counts.begin(), counts.end(), rng);
            lpt::detail::C1LptMasks masks[2]{};
            std::vector<int32_t> offsets(n + 1), expected;
            for (int i = 0; i < n; ++i) {
                const int c = counts[i];
                offsets[i + 1] = offsets[i] + c;
                auto& group = masks[i >> 5];
                const uint32_t bit = 1u << (i & 31);
                if (c >= 8) group.ge8 |= bit;
                if (c >= 4) group.ge4 |= bit;
                if (c >= 2) group.ge2 |= bit;
                group.live |= bit;
            }
            int buckets[lpt::kLptNumBuckets + 1];
            lpt::build_lpt_order_host(offsets.data(), n, expected, buckets);
            for (int i = 0; i < n; ++i) {
                const auto before = p36a::earlier_mask(i);
                const int rank =
                    __builtin_popcount(masks[0].predecessors(counts[i], i < 32 ? before : ~0u)) +
                    __builtin_popcount(masks[1].predecessors(counts[i], i < 32 ? 0u : before));
                assert(rank < n && expected[rank] == i);
            }
        }
    }
}

static void csr() {
    std::mt19937 rng(36);
    for (int m = 1; m <= 128; ++m) {
        uint32_t bits[4][kNumRoutedExperts]{};
        int ids[128 * kTopK];
        for (int row = 0; row < m; ++row) {
            auto* p = ids + row * kTopK;
            p[0] = 0; // hot expert spanning every word
            for (int j = 1; j < kTopK; ++j) {
                do { p[j] = int(rng() % kNumRoutedExperts); }
                while (std::find(p, p + j, p[j]) != p + j);
            }
            std::sort(p, p + kTopK);
            for (int j = 0; j < kTopK; ++j)
                bits[row >> 5][p[j]] |= 1u << (row & 31);
        }
        int seen[kNumRoutedExperts]{};
        for (int i = 0; i < m * kTopK; ++i) {
            const int row = i / kTopK, e = ids[i];
            int rank = 0;
            for (int w = 0; w <= (row >> 5); ++w)
                rank += __builtin_popcount(bits[w][e] & (w < (row >> 5) ? ~0u : p36a::earlier_mask(row)));
            assert(rank == seen[e]++);
        }
    }
}

static void argmax() {
    struct Candidate { double score; int token_id; };
    const double values[] = {-INFINITY, -0.0, 0.0, 1.0, INFINITY, std::numeric_limits<double>::quiet_NaN()};
    for (double a : values) for (double b : values) for (double c : values) for (double d : values) {
        const Candidate input[] = {{a, 4}, {b, 3}, {c, 1}, {d, 2}};
        std::array<Candidate, 4> ranks;
        for (int r = 0; r < 4; ++r) ranks[r] = ds41::numeric_guard::sanitize_argmax_cand(input[r]);
        for (int hop : {1, 2}) {
            auto before = ranks;
            for (int r = 0; r < 4; ++r) {
                ranks[r] = ds41::numeric_guard::merge_argmax_cand(ranks[r], before[r ^ hop]);
            }
        }
        const bool any_nan = std::isnan(a) || std::isnan(b) || std::isnan(c) || std::isnan(d);
        for (int r = 0; r < 4; ++r) {
            auto got = p36a::prompt_winner(input, r);
            assert(got.token_id == ranks[r].token_id);
            assert(!std::memcmp(&got.score, &ranks[r].score, sizeof(double)));
            if (any_nan) {
                assert(std::isinf(got.score) && got.score > 0.0);
                assert(got.token_id == 0);
            }
        }
        // Three ranks: every rank finds the same winner, including fail-closed NaN, and nobody reads a fourth candidate.
        const Candidate poisoned[] = {input[0], input[1], input[2], {INFINITY, -1}};
        Candidate want = ds41::numeric_guard::sanitize_argmax_cand(input[0]);
        for (int r = 1; r < 3; ++r)
            want = ds41::numeric_guard::merge_argmax_cand(want, input[r]);
        for (int r = 0; r < 3; ++r) {
            const auto got = p36a::prompt_winner(poisoned, r, 3);
            assert(got.token_id == want.token_id && !std::memcmp(&got.score, &want.score, sizeof(double)));
        }
    }
}

int main() {
    profile();
    profile_dispatch();
    dispatch();
    compact_dispatch<576, 0>();
    compact_dispatch<576, 1>();
    compact_dispatch<576, 2>();
    compact_dispatch<512, 0>();
    warp_order();
    csr();
    argmax();
    std::printf("PASS P36A stages, prompt pair policy, C1 warp order, CSR, argmax, DSpark prefix, compact SMEM %zu/%zu bytes\n",
                lpt::detail::kLptThreeCtaBytes<false>, lpt::detail::kLptThreeCtaBytes<true>);
}
