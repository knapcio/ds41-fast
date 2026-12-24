// ============================================================================
// tests/test_tp2_cold_shield_host.cpp — DS41_TP2_COLD_SHIELD on the CPU
//
//   1. Settings, survival of the rows, threshold per layer
//   2. The live prefix against its definition: only falls, never below 1, row 0 never cut
//   3. The host twin of the split kernel against sets of experts per row: cut rows cost nothing, live rows lose nothing
//   4. A small causal MoE model that decodes with and without the shield, greedy and at T=1, on one and two ranks: live
//      rows have the same bits, and the output is that of a model that decodes one token at a time
//   5. TVD = 0 for greedy and shared-Gumbel verification over all outcomes, and the proof that exact verification has to
//      stay without the shield
// ============================================================================

#include "ds41_decode_attn_swa.hpp"
#include "ds41_kv_layout.hpp"
#include "ds41_nvme_router_pred.hpp"
#include "ds41_sampler.hpp"
#include "ds41_tp2_cold_shield.hpp"
#include "ds41_tp2_split_moe.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

namespace cs = ds41::cold_shield;
namespace sp = ds41::tp2_split_moe;

constexpr int kE = ds41::kNumRoutedExperts;
constexpr int kL = ds41::kNumLayers;

long g_checks = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

std::string read_text(const char* path) {
    std::string out;
    if (FILE* f = std::fopen(path, "rb")) {
        char buf[65536];
        for (size_t n; (n = std::fread(buf, 1u, sizeof(buf), f)) > 0u;) out.append(buf, n);
        std::fclose(f);
    }
    return out;
}

// ---------------------------------------------------------------------------
// 1. Settings and survival
// ---------------------------------------------------------------------------
void test_config() {
    CHECK(!cs::resolve_config(1, nullptr, nullptr).enabled);
    CHECK(!cs::resolve_config(2, nullptr, nullptr).enabled);
    CHECK(!cs::resolve_config(1, "0", nullptr).enabled);
    CHECK(cs::resolve_config(2, "1", nullptr).enabled);
    CHECK(!cs::resolve_config(1, "", nullptr).enabled);
    CHECK(cs::resolve_config(1, "1", nullptr).enabled);
    for (int w : {3, 4}) {
        CHECK(!cs::resolve_config(w, nullptr, nullptr).enabled);
        CHECK(!cs::resolve_config(w, "1", "0.5").enabled);
    }
    CHECK(cs::resolve_config(1, nullptr, nullptr).tau == 0.32f);
    CHECK(cs::resolve_config(1, nullptr, "0.5").tau == 0.5f);
    CHECK(cs::resolve_config(1, nullptr, "0").tau == 0.0f);
    for (const char* bad : {"", "x", "-1", "nan", "inf", "0.2x"}) CHECK(cs::resolve_config(1, nullptr, bad).tau == 0.32f);

    // The two nodes agree on what they cut.
    const uint64_t tag = cs::resolve_config(2, "1", nullptr).startup_tag();
    CHECK(tag != 0ULL && tag != cs::resolve_config(2, "1", "0.3").startup_tag());
    CHECK(cs::resolve_config(2, nullptr, "0.3").startup_tag() == 0ULL);

    const cs::Config c = cs::resolve_config(1, nullptr, nullptr);
    for (int l = 0; l < kL; ++l) {
        CHECK(std::fabs(c.tau_at(l) - 0.32f * (0.4f + 0.6f * static_cast<float>(40 - l) / 40.0f)) < 1e-7f);
        if (l > 0) CHECK(c.tau_at(l) < c.tau_at(l - 1));
    }
}

void test_arm() {
    const float conf[8] = {0.9f, 0.5f, 1.0f, 0.25f, 0.8f, 0.7f, 0.6f, 0.5f};
    const cs::Rows s = cs::arm(6, conf, 5);
    CHECK(s.armed() && s.valid(6) && s.valid(9) && !s.valid(5));
    CHECK(s.rows == 6 && s.live == 6 && s.surv[0] == 1.0f);
    float want = 1.0f;
    for (int r = 1; r < 6; ++r) {
        want *= conf[r - 1];
        CHECK(s.surv[r] == want);
    }
    const cs::Rows tail = cs::arm(5, conf, 2); // two neural drafts, two copied ones
    CHECK(tail.surv[2] == 0.45f && tail.surv[3] == 0.45f && tail.surv[4] == 0.45f);
    const float high[2] = {1.5f, 0.5f};
    CHECK(cs::arm(3, high, 2).surv[1] == 1.0f);

    const float sentinel[2] = {-1.0f, 0.5f}, nan[2] = {0.5f, std::nanf("")};
    CHECK(!cs::arm(3, sentinel, 2).armed() && !cs::arm(3, nan, 2).armed());
    CHECK(!cs::arm(1, conf, 1).armed() && !cs::arm(cs::kMaxRows + 1, conf, 8).armed());
    CHECK(!cs::arm(3, nullptr, 2).armed() && !cs::arm(3, conf, 0).armed());
    CHECK(!cs::Rows{}.armed() && !cs::Rows{}.valid(4));
    static_assert(cs::kMaxRows >= ds41::kv_layout::kMaxSpecK + 1, "the longest draft must fit");

    // It travels in the metadata upload of the pass, for every row count.
    using Slab = ds41::p17g::DecodeMetaSlab;
    for (int m = 1; m <= Slab::kMaxM; ++m) {
        CHECK(ds41::p17g::decode_meta_slab_copy_bytes(m) >= offsetof(Slab, cold_shield) + sizeof(cs::Rows));
    }
}

// ---------------------------------------------------------------------------
// 2. The live prefix
// ---------------------------------------------------------------------------
void test_live_prefix() {
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    int cuts = 0;
    for (int it = 0; it < 20000; ++it) {
        const int rows = 2 + static_cast<int>(rng() % (cs::kMaxRows - 1));
        float conf[cs::kMaxRows];
        for (float& c : conf) c = u01(rng);
        cs::Rows s = cs::arm(rows, conf, rows - 1);
        for (int r = 1; r < rows; ++r) CHECK(s.surv[r] <= s.surv[r - 1]);
        const cs::Config cfg{true, 0.6f * u01(rng)};
        for (int l = 0; l < kL; ++l) {
            uint32_t c_new[cs::kMaxRows];
            for (uint32_t& c : c_new) c = rng() % 8u == 0u ? rng() % 7u : 0u;
            c_new[0] = 1000u; // nothing that row 0 needs can end the pass
            const int before = s.live;
            int want = before;
            for (int r = before - 1; r >= 1; --r) {
                if (c_new[r] > 0u && s.surv[r] < cfg.tau_at(l) * static_cast<float>(c_new[r])) want = r;
            }
            s.live = cs::live_prefix(s.live, s.surv, c_new, cfg.tau_at(l));
            CHECK(s.live == want);
            CHECK(s.live >= 1 && s.live <= before);
            cuts += s.live < before;
        }
        CHECK(!cs::is_cut(0, s.rows, s.live));
        uint32_t all[cs::kMaxRows];
        std::fill(std::begin(all), std::end(all), 6u);
        CHECK(cs::live_prefix(rows, s.surv, all, 0.0f) == rows);      // tau 0 never cuts
        CHECK(cs::live_prefix(0, cs::Rows{}.surv, all, 1.0f) == 0);   // neither does a pass without a shield
    }
    CHECK(cuts > 1000);
    for (int row = 0; row < 40; ++row) CHECK(!cs::is_cut(row, 0, 0) && cs::deciding_row(row, 0) == 0);
}

void test_walk() {
    std::mt19937 rng(2);
    for (int it = 0; it < 20000; ++it) {
        const int drafts = static_cast<int>(rng() % 9u);
        const int live   = rng() % 4u == 0u ? INT32_MAX : 1 + static_cast<int>(rng() % static_cast<uint32_t>(drafts + 1));
        bool match[9];
        for (bool& m : match) m = rng() % 4u != 0u;
        int full = 0;
        while (full < drafts && match[full]) ++full;
        const cs::Accept a = cs::walk(drafts, live, [&](int32_t j) {
            CHECK(j < live && j < drafts); // reads no sample of a cut row
            return match[j];
        });
        CHECK(a.accepted == std::min(full, live - 1)); // so the token behind them comes from a live row
        CHECK(a.checked == std::min(drafts, live));
        CHECK(a.hits == std::min(full, a.checked));
        CHECK(a.hits - a.accepted == (full >= live ? 1 : 0));
        if (live > drafts) CHECK(a.accepted == full && a.hits == full && a.checked == drafts);
    }
}

// ---------------------------------------------------------------------------
// 3. The split schedule
// ---------------------------------------------------------------------------
struct Csr {
    std::vector<int32_t> active, offs{0}, rows;
    std::vector<uint8_t> slot;
    int n() const { return static_cast<int>(active.size()); }
};

// `picks[m]` = the six experts of row m, ascending.
Csr make_csr(const std::vector<std::array<int, 6>>& picks) {
    Csr c;
    for (int e = 0; e < kE; ++e) {
        const size_t before = c.rows.size();
        for (size_t m = 0; m < picks.size(); ++m) {
            for (int s = 0; s < 6; ++s) {
                if (picks[m][static_cast<size_t>(s)] != e) continue;
                c.rows.push_back(static_cast<int32_t>(m));
                c.slot.push_back(static_cast<uint8_t>(s));
            }
        }
        if (c.rows.size() == before) continue;
        c.active.push_back(e);
        c.offs.push_back(static_cast<int32_t>(c.rows.size()));
    }
    return c;
}

sp::Tp2SplitScheduleHost schedule(const Csr& c, int m, const bool* hot, cs::Rows* s, float tau) {
    return sp::split_hot_cold_schedule_host(m, c.n(), c.active.data(), c.offs.data(), c.rows.data(), c.slot.data(), hot,
                                            nullptr, s, tau);
}

void test_schedule() {
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    long cut_layers = 0, saved = 0;
    for (int it = 0; it < 1500; ++it) {
        const int rows = 2 + static_cast<int>(rng() % 8u);
        const int forks = static_cast<int>(rng() % 5u); // rows of other slots behind the stream
        const int m = rows + forks;
        float conf[8];
        for (float& c : conf) c = u01(rng);
        cs::Rows s = cs::arm(rows, conf, rows - 1);
        const cs::Config cfg{true, 0.32f};
        const uint32_t pool = 20u + rng() % 300u;
        for (int l = 0; l < kL; ++l) {
            std::vector<std::array<int, 6>> picks(static_cast<size_t>(m));
            for (auto& p : picks) {
                std::set<int> six;
                while (six.size() < 6u) six.insert(static_cast<int>(rng() % pool));
                std::copy(six.begin(), six.end(), p.begin());
            }
            bool hot[kE];
            for (bool& h : hot) h = rng() % 100u < 85u;
            const Csr c = make_csr(picks);

            // By definition: what row r adds to rows 0..r-1. Fork siblings belong to row 0.
            std::set<int> seen;
            for (int r = 0; r < m; ++r) {
                if (r == 0 || r >= rows) seen.insert(picks[static_cast<size_t>(r)].begin(), picks[static_cast<size_t>(r)].end());
            }
            const int before = s.live;
            int want = before;
            for (int r = 1; r < before; ++r) {
                uint32_t c_new = 0u;
                for (int e : picks[static_cast<size_t>(r)]) c_new += seen.insert(e).second && !hot[e];
                if (c_new > 0u && s.surv[r] < cfg.tau_at(l) * static_cast<float>(c_new)) {
                    want = r;
                    break;
                }
            }
            const auto full = schedule(c, m, hot, nullptr, 0.0f);
            const auto got  = schedule(c, m, hot, &s, cfg.tau_at(l));
            CHECK(s.live == want && s.live >= 1 && s.live <= before);

            std::set<int> need;
            for (int r = 0; r < m; ++r) {
                if (!cs::is_cut(r, rows, s.live)) need.insert(picks[static_cast<size_t>(r)].begin(), picks[static_cast<size_t>(r)].end());
            }
            std::set<int> have;
            for (int32_t ei : got.hot_ei_map) {
                CHECK(hot[c.active[static_cast<size_t>(ei)]]);
                have.insert(c.active[static_cast<size_t>(ei)]);
            }
            for (int32_t e : got.cold_eids) {
                CHECK(!hot[e]);
                have.insert(e);
            }
            CHECK(have == need); // nothing more, nothing less
            CHECK(std::is_sorted(got.hot_ei_map.begin(), got.hot_ei_map.end()));
            CHECK(std::is_sorted(got.cold_ei_map.begin(), got.cold_ei_map.end()));
            for (int e = 0; e < kE; ++e) {
                const uint64_t bit = 1ull << (e & 63);
                CHECK(((got.hot_bm[static_cast<size_t>(e >> 6)] & bit) != 0ull) == (need.count(e) != 0u && hot[e]));
                CHECK(((got.cold_bm[static_cast<size_t>(e >> 6)] & bit) != 0ull) == (need.count(e) != 0u && !hot[e]));
            }
            CHECK(got.num_nvme_misses <= full.num_nvme_misses);
            saved += full.num_nvme_misses - got.num_nvme_misses;
            cut_layers += s.live < rows;

            // Zero rows behind the pointer = no shield.
            cs::Rows off{};
            const auto same = schedule(c, m, hot, &off, cfg.tau_at(l));
            CHECK(same.hot_ei_map == full.hot_ei_map && same.cold_ei_map == full.cold_ei_map && same.hot_bm == full.hot_bm &&
                  same.cold_bm == full.cold_bm && same.cold_eids == full.cold_eids && off.live == 0);
        }
    }
    CHECK(cut_layers > 1000 && saved > 1000);
}

// The guess for the next layer follows the rows that are still live.
void test_router_pred() {
    std::mt19937 rng(4);
    std::normal_distribution<float> g(0.0f, 1.0f);
    for (int it = 0; it < 300; ++it) {
        const int rows = 2 + static_cast<int>(rng() % 8u), forks = static_cast<int>(rng() % 4u), m = rows + forks;
        std::vector<float> raw(static_cast<size_t>(m) * kE);
        for (float& v : raw) v = g(rng);
        cs::Rows s{};
        s.rows = rows;
        s.live = 1 + static_cast<int>(rng() % static_cast<uint32_t>(rows));
        std::vector<float> kept;
        for (int r = 0; r < m; ++r) {
            if (r < s.live || r >= rows) kept.insert(kept.end(), raw.begin() + r * kE, raw.begin() + (r + 1) * kE);
        }
        const auto cold = [](uint16_t e) { return e % 3u != 0u; };
        const auto got  = ds41::router_pred::predict_host(raw.data(), nullptr, m, 6u, cold, s);
        const auto want = ds41::router_pred::predict_host(kept.data(), nullptr, s.live + forks, 6u, cold);
        CHECK(got.count == want.count && std::equal(got.eids, got.eids + got.count, want.eids));
    }
}

// ---------------------------------------------------------------------------
// 4. A small causal MoE model
// ---------------------------------------------------------------------------
constexpr int kH = 8, kV = 24, kMaxPos = 96;

struct Model {
    float embed[kV][kH], head[kV][kH], gate[kE][kH], expert[kE][kH];

    explicit Model(uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> g(0.0f, 1.0f);
        for (auto* t : {&embed[0][0], &head[0][0]}) std::generate(t, t + kV * kH, [&] { return g(rng); });
        for (auto* t : {&gate[0][0], &expert[0][0]}) std::generate(t, t + kE * kH, [&] { return g(rng); });
    }
};

struct Kv {
    std::vector<float> v = std::vector<float>(static_cast<size_t>(kL) * kMaxPos * kH);
    float* at(int l, int pos) { return v.data() + (static_cast<size_t>(l) * kMaxPos + static_cast<size_t>(pos)) * kH; }
};

// Which experts every rank has in RAM. A cold expert that is used moves in for another one, as in the real cache.
struct Ram {
    std::vector<std::array<bool, kE>> hot; // [ranks * layers]
    std::mt19937 rng;

    Ram(int ranks, uint32_t seed) : hot(static_cast<size_t>(ranks) * kL), rng(seed) {
        for (auto& l : hot) {
            for (bool& h : l) h = rng() % 100u < 60u;
        }
    }
    void use(size_t i, const std::vector<int32_t>& cold) {
        for (int32_t e : cold) {
            int victim = static_cast<int>(rng() % kE);
            while (!hot[i][static_cast<size_t>(victim)]) victim = (victim + 1) % kE;
            hot[i][static_cast<size_t>(victim)] = false;
            hot[i][static_cast<size_t>(e)] = true;
        }
    }
};

struct Pass {
    std::vector<float> logits; // [rows, V]
    int  live = 0;             // smallest one of all ranks
    long reads = 0;
};

// Rows `tokens` at positions pos0, pos0+1, ... `shield` null: the pass runs as it did before the shield existed.
Pass forward(const Model& md, Kv& kv, Ram& ram, int ranks, const std::vector<int32_t>& tokens, int pos0,
             const cs::Rows* shield, const cs::Config& cfg) {
    const int m = static_cast<int>(tokens.size());
    const size_t n = static_cast<size_t>(m) * kH;
    std::vector<float> x(n), y(n), sum(n), out(n), shared(n), part(n * 6u);
    std::vector<cs::Rows> own(static_cast<size_t>(ranks), shield ? *shield : cs::Rows{});
    Pass p;
    for (int r = 0; r < m; ++r) std::copy_n(md.embed[tokens[static_cast<size_t>(r)]], kH, &x[static_cast<size_t>(r) * kH]);
    for (int l = 0; l < kL; ++l) {
        for (int r = 0; r < m; ++r) std::copy_n(&x[static_cast<size_t>(r) * kH], kH, kv.at(l, pos0 + r));
        std::vector<std::array<int, 6>> picks(static_cast<size_t>(m));
        std::vector<std::array<float, 6>> weight(static_cast<size_t>(m));
        for (int r = 0; r < m; ++r) {
            float* yr = &y[static_cast<size_t>(r) * kH];
            for (int h = 0; h < kH; ++h) {
                float a = 0.0f;
                for (int q = 0; q <= pos0 + r; ++q) a += kv.at(l, q)[h] / static_cast<float>(1 + pos0 + r - q);
                yr[h] = x[static_cast<size_t>(r) * kH + static_cast<size_t>(h)] + 0.5f * std::tanh(a);
            }
            std::vector<std::pair<float, int>> score(kE);
            for (int e = 0; e < kE; ++e) {
                float d = 0.0f;
                for (int h = 0; h < kH; ++h) d += md.gate[(e * 7 + l * 31) % kE][h] * yr[h];
                score[static_cast<size_t>(e)] = {-d, e};
            }
            std::partial_sort(score.begin(), score.begin() + 6, score.end());
            std::sort(score.begin(), score.begin() + 6, [](auto& a, auto& b) { return a.second < b.second; });
            for (size_t s = 0; s < 6u; ++s) {
                picks[static_cast<size_t>(r)][s]  = score[s].second;
                weight[static_cast<size_t>(r)][s] = 1.0f / (1.0f + std::exp(score[s].first));
            }
        }
        const Csr c = make_csr(picks);
        std::fill(sum.begin(), sum.end(), 0.0f);
        for (int k = 0; k < ranks; ++k) {
            const size_t ram_i = static_cast<size_t>(k) * kL + static_cast<size_t>(l);
            cs::Rows* own_k = shield ? &own[static_cast<size_t>(k)] : nullptr;
            const auto sch = schedule(c, m, ram.hot[ram_i].data(), own_k, cfg.tau_at(l));
            // Whatever is not computed is poison: a kernel that read it would spoil the bits.
            std::fill(part.begin(), part.end(), std::nanf(""));
            for (const auto* map : {&sch.hot_ei_map, &sch.cold_ei_map}) {
                for (int32_t ei : *map) {
                    const int e = c.active[static_cast<size_t>(ei)];
                    for (int32_t q = c.offs[static_cast<size_t>(ei)]; q < c.offs[static_cast<size_t>(ei) + 1u]; ++q) {
                        const size_t r = static_cast<size_t>(c.rows[static_cast<size_t>(q)]), s = c.slot[static_cast<size_t>(q)];
                        for (size_t h = 0; h < kH; ++h) {
                            part[(r * 6u + s) * kH + h] =
                                weight[r][s] * std::tanh(md.expert[e][h] * y[r * kH + h]) * (k == 0 ? 0.7f : 0.3f);
                        }
                    }
                }
            }
            for (size_t i = 0; i < n; ++i) shared[i] = 0.1f * y[i];
            sp::canonical_combine_f32_host(shared.data(), part.data(), out.data(), m, kH, sp::kTp2FaultNone, 0, 0, own_k);
            for (size_t i = 0; i < n; ++i) sum[i] += out[i];
            p.reads += static_cast<long>(sch.cold_eids.size());
            ram.use(ram_i, sch.cold_eids);
        }
        for (size_t i = 0; i < n; ++i) {
            CHECK(std::isfinite(sum[i])); // cut rows as well, or the numeric checks would end the request
            x[i] = y[i] + 0.5f * std::tanh(sum[i]);
        }
    }
    p.logits.resize(static_cast<size_t>(m) * kV);
    for (int r = 0; r < m; ++r) {
        for (int t = 0; t < kV; ++t) {
            float d = 0.0f;
            for (int h = 0; h < kH; ++h) d += md.head[t][h] * x[static_cast<size_t>(r) * kH + static_cast<size_t>(h)];
            p.logits[static_cast<size_t>(r) * kV + static_cast<size_t>(t)] = d;
        }
    }
    p.live = m;
    for (const cs::Rows& o : own) {
        if (o.armed()) p.live = std::min(p.live, o.live);
    }
    return p;
}

void test_model() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    const std::vector<int32_t> prompt = {3, 17, 5, 9};
    constexpr int kNew = 40;
    long passes = 0, cut = 0, reads_on = 0, reads_off = 0, disagree = 0;
    for (int it = 0; it < 24; ++it) {
        const Model md(100u + static_cast<uint32_t>(it));
        const int ranks = 1 + it % 2;
        const ds41::SampleParams smp{static_cast<uint64_t>(it) * 977u + 1u, it % 4 < 2 ? 0.0f : 1.0f, 1.0f, 0};
        const cs::Config cfg{true, it % 3 == 0 ? 0.32f : it % 3 == 1 ? 0.1f : 1.0f};

        // One token at a time.
        std::vector<int32_t> ref = prompt;
        std::vector<std::vector<float>> ref_logits(kMaxPos);
        {
            Kv kv;
            Ram ram(ranks, 7u);
            for (int pos = 0; pos + 1 < static_cast<int>(prompt.size()) + kNew; ++pos) {
                const Pass p = forward(md, kv, ram, ranks, {ref[static_cast<size_t>(pos)]}, pos, nullptr, cfg);
                ref_logits[static_cast<size_t>(pos)] = p.logits;
                if (pos + 1 >= static_cast<int>(prompt.size())) {
                    ref.push_back(ds41::sample_token_exact(p.logits.data(), kV, static_cast<uint64_t>(pos), smp));
                }
            }
        }

        Kv kv;
        Ram ram(ranks, 11u + static_cast<uint32_t>(it));
        std::vector<int32_t> seq = prompt;
        for (int pos = 0; pos + 1 < static_cast<int>(prompt.size()); ++pos) {
            (void)forward(md, kv, ram, ranks, {seq[static_cast<size_t>(pos)]}, pos, nullptr, cfg);
        }
        while (static_cast<int>(seq.size()) < static_cast<int>(ref.size())) {
            const int pos0 = static_cast<int>(seq.size()) - 1;
            const int k = std::min<int>(1 + static_cast<int>(rng() % 8u), static_cast<int>(ref.size() - seq.size()) - 1);
            std::vector<int32_t> tokens = {seq.back()};
            std::vector<float> conf;
            for (int j = 0; j < k; ++j) {
                const bool good = rng() % 100u < 80u;
                tokens.push_back(good ? ref[seq.size() + static_cast<size_t>(j)] : static_cast<int32_t>(rng() % kV));
                conf.push_back(good ? 0.6f + 0.4f * u01(rng) : u01(rng)); // may be wrong: that costs time, not bits
            }
            const int rows = static_cast<int>(tokens.size());
            const cs::Rows shield = cs::arm(rows, conf.data(), k);
            CHECK(shield.armed() == (k > 0));

            Kv kv_off = kv;
            Ram ram_off = ram;
            const Pass off = forward(md, kv_off, ram_off, ranks, tokens, pos0, nullptr, cfg);
            const Pass on  = forward(md, kv, ram, ranks, tokens, pos0, &shield, cfg);
            CHECK(on.live >= 1 && on.live <= rows && on.reads <= off.reads);
            CHECK(same_bits(on.logits.data(), off.logits.data(), static_cast<size_t>(on.live) * kV));
            for (int l = 0; l < kL; ++l) CHECK(same_bits(kv.at(l, 0), kv_off.at(l, 0), static_cast<size_t>(pos0 + on.live) * kH));

            const auto token_of = [&](const Pass& p, int32_t j) {
                return ds41::sample_token_exact(p.logits.data() + static_cast<size_t>(j) * kV, kV,
                                                static_cast<uint64_t>(pos0 + j), smp);
            };
            const auto a_off = cs::walk(k, INT32_MAX, [&](int32_t j) { return token_of(off, j) == tokens[static_cast<size_t>(j) + 1u]; });
            const auto a     = cs::walk(k, on.live, [&](int32_t j) { return token_of(on, j) == tokens[static_cast<size_t>(j) + 1u]; });
            CHECK(a.accepted == std::min(a_off.accepted, on.live - 1));
            for (int j = 0; j <= a.accepted; ++j) {
                CHECK(same_bits(on.logits.data() + static_cast<size_t>(j) * kV, ref_logits[static_cast<size_t>(pos0 + j)].data(), kV));
                seq.push_back(token_of(on, j));
                CHECK(seq.back() == ref[seq.size() - 1u]);
            }
            ++passes;
            cut += on.live < rows;
            disagree += a.accepted < a_off.accepted;
            reads_on += on.reads;
            reads_off += off.reads;
        }
        CHECK(seq == ref);
    }
    std::printf("  model: %ld passes, %ld cut, %ld of them before an accepted draft, cold reads %ld -> %ld\n",
                passes, cut, disagree, reads_off, reads_on);
    CHECK(cut > 50 && disagree > 5 && reads_on < reads_off);
}

// ---------------------------------------------------------------------------
// 5. The distribution of the output
// ---------------------------------------------------------------------------
// Greedy and shared-Gumbel verification draw the target token of every context before they look at the drafts. Take all
// draws of a binary vocabulary over four positions, all drafts of two tokens and every live prefix, so also those that
// depend on the drafts and on the draw in the worst way. Each case emits what the target alone emits. The two outputs are
// equal case by case, so they have the same distribution whatever the probabilities are: TVD = 0.
void test_tvd_shared_noise() {
    constexpr int kLen = 4;
    for (uint32_t draw = 0; draw < (1u << 15); ++draw) { // one bit per context: 1 + 2 + 4 + 8 nodes of a binary tree
        const auto target = [draw](const std::vector<int>& ctx) {
            uint32_t node = 1u;
            for (int t : ctx) node = node * 2u + static_cast<uint32_t>(t);
            return static_cast<int>((draw >> (node - 1u)) & 1u);
        };
        std::vector<int> want;
        while (static_cast<int>(want.size()) < kLen) want.push_back(target(want));
        for (int d = 0; d < 4; ++d) {
            const int draft[2] = {d & 1, d >> 1};
            for (int live = 1; live <= 3; ++live) {
                const auto sample = [&](int row) { return target(std::vector<int>(draft, draft + row)); };
                const auto a = cs::walk(2, live, [&](int32_t j) { return sample(j) == draft[j]; });
                std::vector<int> got;
                for (int j = 0; j <= a.accepted; ++j) got.push_back(sample(j));
                while (static_cast<int>(got.size()) < kLen) got.push_back(target(got));
                if (got != want) CHECK(got == want);
            }
        }
    }
    ++g_checks;
}

// Exact `token` verification accepts draft x with min(1, p/q) and draws from the residual otherwise. If the pass ends
// before the draft because of what the draft reads, the token comes from p instead, and the mixture is not p any more.
void test_exact_verify_needs_no_shield() {
    const double p[2] = {0.5, 0.5}, q[2] = {0.9, 0.1};
    const auto p_out0 = [&](bool cut_on_0) {
        double out0 = 0.0;
        for (int x = 0; x < 2; ++x) {
            const double acc = std::min(1.0, p[x] / q[x]);
            const double res0 = std::max(0.0, p[0] - q[0]) / (std::max(0.0, p[0] - q[0]) + std::max(0.0, p[1] - q[1]));
            out0 += q[x] * (cut_on_0 && x == 0 ? p[0] : acc * (x == 0 ? 1.0 : 0.0) + (1.0 - acc) * res0);
        }
        return out0;
    };
    CHECK(std::fabs(p_out0(false) - 0.5) < 1e-12);
    CHECK(std::fabs(p_out0(true) - 0.45) < 1e-12); // TVD = 0.05

    const std::string step = read_text("src/engine/12_step_tp4.cuh");
    const size_t arm = step.find("shield = ds41::cold_shield::arm(");
    CHECK(arm != std::string::npos);
    const size_t gate = step.rfind("if (engine->tp4_runtime.cold_shield_enabled()", arm);
    CHECK(gate != std::string::npos);
    const std::string cond = step.substr(gate, arm - gate);
    for (const char* need : {"dec_slots.size() == 1u", "!keep_logits_eff", "pipe_cmd == 0u", "!dec_slots[0].use_block_verify",
                             "!dec_slots[0].used_copy_draft"}) {
        CHECK(cond.find(need) != std::string::npos);
    }
}

} // namespace

int main() {
    std::printf("test_tp2_cold_shield_host\n");
    test_config();
    test_arm();
    test_live_prefix();
    test_walk();
    test_schedule();
    test_router_pred();
    test_model();
    test_tvd_shared_noise();
    test_exact_verify_needs_no_shield();
    std::printf("[ALL PASS] test_tp2_cold_shield_host (%ld checks passed, 0 failures)\n", g_checks);
    return 0;
}
