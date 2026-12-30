#pragma once

// ============================================================================
// include/ds41_page_sort.hpp: which 2 MiB pages of a Spark are fast together? (kernel: ds41_page_sort.cuh)
//
// The 2 MiB pages of a GB10 are of two kinds, probably the two ranks of its LPDDR5X chips. A kernel
// that reads pages of one kind only gets about 258 GB/s, one that reads a mix about 234. Nothing tells
// us the kind: the driver hands pages out in an order where neighbours are equal 50 to 58 % of the
// time. So every page is read once next to a page of a known kind, and equal pairs are faster.
//
//   1. One kernel reads thousands of such pairs back to back. Its warps take rows of 2 KiB from one
//      counter, so there is no gap between two tests, and every warp adds its own clock at each border
//      between them. The mean over all warps gives the time of a test to a few ns; cudaEvent counts in
//      steps of 1 us, half of the difference that we look for.
//   2. Start without a known page: kSeedA pages against kSeedB others, all pairs. The table has two
//      rows of signs if there are two kinds, and nothing but noise if all pages are equal.
//   3. Every page next to a page of kind 1, in random order: the driver may hand out pages that are sorted already, and then a
//      long row of equal tests looks like drift. Two humps, and the border between them comes from the data.
//   4. Noise only makes a test slower, so a fast one is nearly a proof and a slow one only a hint. Pages that are not certain
//      are read again next to the kind that they probably are, each time with another reference, until every page was fast twice
//      or the time is up. A page that was never fast stays unknown.
//   5. Proof without knowing the truth: sets of 128 pages of one kind have to be faster than mixed ones.
//
// If the pages hold practically one kind only, there is nothing to sort: random sets of them read at full speed. That is an answer
// of its own (one_kind, all pages are kind 1), and safe, because a disturbance only makes sets slower.
//
// A wrong answer costs speed, never correctness: the kinds only decide where weights lie. If two kinds
// cannot be shown, every page is kUnknown and sort_pages returns false. The numbers 1 and 2 mean nothing
// outside one call: they can swap from start to start and differ between nodes, so every node sorts for
// itself. No root rights, no files, no table of a certain machine.
//
// With `known` pages of an earlier call there is no step 2, and the kinds get the same numbers as there.
//
// PageSorter has no CUDA in it, `make test-page-sort-host` runs it on simulated memory.
// `make bench-page-sort-gpu` compares it with a slow measurement and the independent `read_units`
// bandwidth check (`tests/page_sort_bench.cuh`) on a GB10.
// ============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

namespace ds41::page_sort {

inline constexpr size_t  kPageBytes = 2ull << 20;
inline constexpr uint8_t kUnknown   = 0;

inline constexpr int kSeedA      = 32;    // 32 x 64 pairs, about 35 ms
inline constexpr int kSeedB      = 64;
inline constexpr int kPauses     = 2;     // looks for the first references after a pause
inline constexpr double kPauseMs = 300.0; // that long, for a disturbance to pass
inline constexpr int kMinPages   = 1024;  // below that sorting is not worth it
inline constexpr int kMinRefs    = 8;     // of a kind. 8 pairs of pages are 32 MiB, more than the L2 holds
inline constexpr int kMinKnown   = 16;    // of a kind, known pages of an earlier call
inline constexpr int kPassTests  = 4096;  // tests per launch, the clock is looked at in between
inline constexpr int kSetPages   = 128;
inline constexpr int kRounds     = 12;    // of the final check, three sets each
inline constexpr int kMinRounds  = 10;    // with the mixed set as the slowest one
inline constexpr double kCheckMs = 80.0;  // of the limit are kept for that check
inline constexpr int kMaxPasses  = 24;
inline constexpr double kMinHumps  = 1.8;   // distance of the humps in standard deviations
inline constexpr double kUsable    = 0.12;  // a test further away from the median was disturbed, kinds make 3 %
inline constexpr double kOneKind   = 248.0; // GB/s of random sets: one kind reads at 254 to 259, with 7 % of the other kind at 248, a mix at 235
inline constexpr double kMinGain   = 1.03;  // one kind against a mix, 1.10 measured
inline constexpr double kSure      = 0.9998; // a page above this and with kFastReads fast readings is not read again
inline constexpr int kFastReads    = 2;
inline constexpr double kFastOdds  = 2.0;   // log odds of a reading that counts as fast
inline constexpr double kAccept    = 0.95;  // below this it stays kUnknown
inline constexpr double kProbable  = 3.0;   // log odds of a page that may be a control before enough pages are certain
inline constexpr int kControls     = 128;   // pages of each kind, certain or probable, read again with every later pass

// Pages of kind 1 and of kind 2 from an earlier call, mapped anywhere on a 2 MiB border, 64 of each are good. At least
// kMinKnown of each, all different.
struct Known { std::vector<const uint8_t*> page[2]; };

struct Report {
    int         pages[3]  = {0, 0, 0};    // unknown, kind 1, kind 2
    double      humps     = 0.0;          // distance of the two humps in standard deviations, first pass
    double      us[2]     = {0.0, 0.0};   // time of an equal and of a different pair
    double      gbps[3]   = {0.0, 0.0, 0.0}; // sets of kind 1, of kind 2, half and half
    double      wrong     = 0.0;          // expected share of wrong kinds among the known ones
    double      ms        = 0.0;
    int         tests     = 0;
    int         again     = 0;            // tests after the first pass
    int         pauses    = 0;            // before the first references were found, or not
    bool        one_kind  = false;        // practically all pages are of one kind, nothing to sort
    bool        broken    = false;        // the GPU did not say that it is done with the pages, or did not take memory back: end the process, do not unmap or free the pages
    const char* why       = "";           // why there are no kinds, empty if there are
    bool        call_failed = false;      // and it is a CUDA call that failed, not the measurement that cannot tell
};

// One line for the log, so that it shows on every machine whether the sorting worked.
inline int print_line(char* out, size_t size, const Report& r, bool ok) {
    const int n = r.pages[0] + r.pages[1] + r.pages[2];
    if (ok && r.one_kind) return std::snprintf(out, size, "%d pages of 2 MiB looked at in %.2f s: practically one kind, nothing to sort | random sets %.0f GB/s",
                                               n, r.ms * 1e-3, r.gbps[0]);
    return ok ? std::snprintf(out, size, "%d pages of 2 MiB sorted in %.2f s: %d of kind 1, %d of kind 2, %d unknown, about %.1f %% wrong | "
                                         "humps %.1f sd apart (%.2f and %.2f us) | one kind %.0f and %.0f GB/s, mixed %.0f",
                              n, r.ms * 1e-3, r.pages[1], r.pages[2], r.pages[0], 100.0 * r.wrong, r.humps, r.us[0], r.us[1],
                              r.gbps[0], r.gbps[1], r.gbps[2])
              : std::snprintf(out, size, "%d pages of 2 MiB not sorted after %.2f s: %s | humps %.1f sd apart (%.2f and %.2f us) | "
                                         "one kind %.0f and %.0f GB/s, mixed %.0f",
                              n, r.ms * 1e-3, r.why, r.humps, r.us[0], r.us[1], r.gbps[0], r.gbps[1], r.gbps[2]);
}

// Two normal distributions with one width, mean[0] < mean[1]. About 7 % of the fast tests lie anywhere above their hump, because
// something else used the memory for a moment, and few of the slow ones lie below theirs. Values outside `lo` to `hi` took far
// longer, say nothing and do not count.
struct TwoHumps {
    static constexpr double kTail[2] = {0.10, 0.003};
    double mean[2] = {0.0, 0.0}, sd = 1.0, share = 0.5; // share of hump 0
    double lo = -1e30, hi = 1e30;
    bool   usable(double x) const noexcept { return x >= lo && x <= hi; }
    double apart() const noexcept { return (mean[1] - mean[0]) / sd; }
    double hump(int k, double x) const noexcept { const double a = (x - mean[k]) / sd; return (1.0 - kTail[k]) * 0.398942 / sd * std::exp(-0.5 * a * a); }
    double tail(int k) const noexcept { return kTail[k] / (hi - lo); }
    // log of (fast : slow). Slower than the slow hump is never a sign of a fast pair.
    double log_odds(double x) const noexcept {
        if (!usable(x)) return 0.0;
        x = std::min(x, mean[1]);
        return std::log((hump(0, x) + tail(0)) / (hump(1, x) + tail(1)));
    }
};

// The times with NaN for those that are too far from the median.
inline std::vector<float> undisturbed(std::vector<float> us) {
    if (us.empty()) return us;
    std::vector<float> s = us;
    std::nth_element(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(s.size() / 2), s.end());
    const float mid = s[s.size() / 2];
    for (float& f : us) if (!(std::fabs(f - mid) < static_cast<float>(kUsable) * mid)) f = std::numeric_limits<float>::quiet_NaN();
    return us;
}

inline TwoHumps fit_two_humps(const std::vector<float>& x) {
    TwoHumps h;
    std::vector<float> s;
    s.reserve(x.size());
    for (const float f : x) if (std::isfinite(f)) s.push_back(f);
    if (s.size() < 8) return h;
    const auto at = [&s](double q) {
        const size_t i = static_cast<size_t>(q * static_cast<double>(s.size() - 1));
        std::nth_element(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(i), s.end());
        return static_cast<double>(s[i]);
    };
    h.mean[0] = at(0.10);
    h.mean[1] = at(0.90);
    h.lo = h.mean[0] - 0.8 * (h.mean[1] - h.mean[0]);
    h.hi = h.mean[1] + 0.8 * (h.mean[1] - h.mean[0]);
    h.sd = std::max(1e-6, 0.25 * (h.mean[1] - h.mean[0]));
    for (int turn = 0; turn < 60; ++turn) {
        double w[2] = {0.0, 0.0}, fast = 0.0, n = 0.0, m[2] = {0.0, 0.0}, v = 0.0;
        for (const float f : x) {
            const double y = f;
            if (!h.usable(y)) continue;
            const double g0 = h.share * h.hump(0, y), t0 = h.share * h.tail(0), g1 = (1.0 - h.share) * h.hump(1, y), t1 = (1.0 - h.share) * h.tail(1);
            const double all = g0 + t0 + g1 + t1, p0 = g0 / all, p1 = g1 / all;
            w[0] += p0; w[1] += p1; fast += (g0 + t0) / all; n += 1.0;
            m[0] += p0 * y; m[1] += p1 * y;
            v += p0 * (y - h.mean[0]) * (y - h.mean[0]) + p1 * (y - h.mean[1]) * (y - h.mean[1]);
        }
        if (!(w[0] > 0.0 && w[1] > 0.0)) break;
        TwoHumps next = h;
        next.share   = std::clamp(fast / n, 0.001, 0.999);
        next.mean[0] = m[0] / w[0];
        next.mean[1] = m[1] / w[1];
        next.sd      = std::max(1e-6, std::sqrt(v / (w[0] + w[1])));
        const double moved = std::fabs(next.mean[0] - h.mean[0]) + std::fabs(next.mean[1] - h.mean[1]);
        h = next;
        if (moved < 1e-5) break;
    }
    if (h.mean[0] > h.mean[1]) { std::swap(h.mean[0], h.mean[1]); h.share = 1.0 - h.share; }
    return h;
}

// `measure(pages, tests, pages_per_test, us)`: reads the pages of each test together, writes its time and
// returns false after an error. `elapsed_ms()`: time since the start. The limit is looked at between launches of 4,096
// tests, about 70 ms each, so a call can end that much later. `pause(ms)` waits, tests put their own clock there.
template <class Measure, class Elapsed>
class PageSorter {
public:
    // known[k]: numbers of pages of kind k + 1. A known page that is one of the n_pages has the number that it has there, others
    // have numbers from n_pages on, and only `measure` knows where they are.
    PageSorter(Measure& measure, Elapsed& elapsed_ms, size_t n_pages, double limit_ms, const std::vector<uint32_t>* known = nullptr, uint64_t seed = 0,
               std::function<void(double)> pause = [](double ms) { std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms)); })
        : measure_(measure), elapsed_(elapsed_ms), pause_(std::move(pause)), n_(n_pages), limit_(limit_ms - kCheckMs), known_(known != nullptr) {
        state_ += seed * 2; // stays odd
        if (known) for (int k = 0; k < 2; ++k) ref_[k] = known[k];
    }

    bool run(uint8_t* kinds, Report& r) {
        bool ok = sort(kinds, r);
        if (!ok) {
            std::fill(kinds, kinds + n_, kUnknown);
            if (r.one_kind || (!error_ && !known_ && elapsed_() < limit_ + kCheckMs && one_kind(r))) { std::fill(kinds, kinds + n_, uint8_t(1)); ok = true; }
        }
        r.pages[0] = r.pages[1] = r.pages[2] = 0;
        for (size_t i = 0; i < n_; ++i) ++r.pages[kinds[i]];
        r.ms = elapsed_();
        return ok;
    }

private:
    bool fail(Report& r, const char* why) const { r.why = why; return false; }

    uint32_t random(uint32_t below) noexcept {
        state_ = state_ * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(((state_ >> 33) * below) >> 31);
    }

    bool read(const std::vector<uint32_t>& pages, int per_test, std::vector<float>& us, Report& r) {
        const int tests = static_cast<int>(pages.size()) / per_test;
        us.resize(static_cast<size_t>(tests));
        r.tests += tests;
        error_ = !measure_(pages.data(), tests, per_test, us.data());
        return !error_;
    }

    // References of kind 1 and 2, or a reason why there are none.
    const char* find_references(Report& r) {
        std::vector<uint32_t> page;
        while (page.size() < static_cast<size_t>(kSeedA + kSeedB)) {
            const uint32_t p = random(static_cast<uint32_t>(n_));
            if (std::find(page.begin(), page.end(), p) == page.end()) page.push_back(p);
        }
        // Each page comes back after kSeedA tests at the earliest: by then it has left the L2.
        std::vector<uint32_t> list;
        std::vector<int> row, col;
        for (int k = 0; k < kSeedA * kSeedB; ++k) {
            const int a = k % kSeedA, b = (k + k / kSeedB) % kSeedB;
            row.push_back(a); col.push_back(b);
            list.push_back(page[static_cast<size_t>(a)]);
            list.push_back(page[static_cast<size_t>(kSeedA + b)]);
        }
        std::vector<float> us;
        if (!read(list, 2, us, r)) return "a kernel failed";
        std::vector<float> sorted = us;
        std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() / 2), sorted.end());
        const double mid = sorted[sorted.size() / 2];
        std::vector<double> m(static_cast<size_t>(kSeedA * kSeedB));
        for (size_t k = 0; k < us.size(); ++k) { // a disturbed test counts as a mean one
            const double q = us[k] / mid - 1.0;
            m[static_cast<size_t>(row[k] * kSeedB + col[k])] = std::fabs(q) < kUsable ? q : 0.0;
        }
        // Without the means of rows and columns the table is -c * (sign of a) * (sign of b) and noise.
        for (int pass = 0; pass < 2; ++pass) {
            for (int a = 0; a < kSeedA; ++a) {
                double q = 0.0;
                for (int b = 0; b < kSeedB; ++b) q += m[static_cast<size_t>(a * kSeedB + b)] / kSeedB;
                for (int b = 0; b < kSeedB; ++b) m[static_cast<size_t>(a * kSeedB + b)] -= q;
            }
            for (int b = 0; b < kSeedB; ++b) {
                double q = 0.0;
                for (int a = 0; a < kSeedA; ++a) q += m[static_cast<size_t>(a * kSeedB + b)] / kSeedA;
                for (int a = 0; a < kSeedA; ++a) m[static_cast<size_t>(a * kSeedB + b)] -= q;
            }
        }
        double best = 0.0;
        std::vector<double> u(kSeedA), v(kSeedB);
        for (int start = 0; start < 4; ++start) {
            std::vector<double> x(kSeedA), y(kSeedB);
            for (int b = 0; b < kSeedB; ++b) y[static_cast<size_t>(b)] = m[static_cast<size_t>(start * kSeedB + b)];
            double norm = 0.0;
            for (int turn = 0; turn < 40; ++turn) {
                norm = 0.0;
                for (int a = 0; a < kSeedA; ++a) {
                    double q = 0.0;
                    for (int b = 0; b < kSeedB; ++b) q += m[static_cast<size_t>(a * kSeedB + b)] * y[static_cast<size_t>(b)];
                    x[static_cast<size_t>(a)] = q; norm += q * q;
                }
                if (!(norm > 0.0)) break;
                for (double& q : x) q /= std::sqrt(norm);
                norm = 0.0;
                for (int b = 0; b < kSeedB; ++b) {
                    double q = 0.0;
                    for (int a = 0; a < kSeedA; ++a) q += m[static_cast<size_t>(a * kSeedB + b)] * x[static_cast<size_t>(a)];
                    y[static_cast<size_t>(b)] = q; norm += q * q;
                }
                if (!(norm > 0.0)) break;
                for (double& q : y) q /= std::sqrt(norm);
            }
            if (norm > best) { best = norm; u = x; v = y; }
        }
        double all = 0.0;
        for (const double q : m) all += q * q;
        const double strength = std::sqrt(best), rest = std::max(0.0, all - best);
        const double noise = std::sqrt(rest / (kSeedA * kSeedB)); // of one test
        // A table of noise alone has a strongest part of noise * (sqrt(rows) + sqrt(columns)).
        if (!(strength > 2.0 * noise * (std::sqrt(double(kSeedA)) + std::sqrt(double(kSeedB))))) return "all pages look alike";
        // The two values of each side: halfway between the ends. Equal signs of both sides are a SLOW pair.
        const auto split = [](const std::vector<double>& x) {
            const auto e = std::minmax_element(x.begin(), x.end());
            return 0.5 * (*e.first + *e.second);
        };
        const double cu = split(u), cv = split(v);
        ref_[0].clear(); ref_[1].clear();
        std::vector<int> side;
        for (int a = 0; a < kSeedA; ++a) side.push_back(u[static_cast<size_t>(a)] > cu ? 0 : 1);
        for (int b = 0; b < kSeedB; ++b) side.push_back(v[static_cast<size_t>(b)] > cv ? 1 : 0);
        for (size_t i = 0; i < page.size(); ++i) ref_[side[i]].push_back(page[i]);
        if (ref_[0].size() < static_cast<size_t>(kMinRefs) || ref_[1].size() < static_cast<size_t>(kMinRefs)) return "too few pages of one kind";
        double sum[2] = {0.0, 0.0}; int count[2] = {0, 0};
        for (size_t k = 0; k < us.size(); ++k) {
            const int different = side[static_cast<size_t>(row[k])] != side[static_cast<size_t>(kSeedA + col[k])];
            if (std::fabs(us[k] / mid - 1.0) < kUsable) { sum[different] += us[k]; ++count[different]; }
        }
        for (int i = 0; i < 2; ++i) r.us[i] = count[i] ? sum[i] / count[i] : 0.0;
        if (!(r.us[0] < r.us[1])) return "equal pages are not faster together";
        return nullptr;
    }

    // Every known page 16 times beside others of both kinds. Those that do not fit to their number are dropped.
    const char* check_known(Report& r) {
        std::vector<uint32_t> all;
        std::vector<double> sign;
        for (int k = 0; k < 2; ++k) for (const uint32_t p : ref_[k]) { all.push_back(p); sign.push_back(k ? -1.0 : 1.0); }
        const char* const few = "too few known pages";
        if (ref_[0].size() < static_cast<size_t>(kMinKnown) || ref_[1].size() < static_cast<size_t>(kMinKnown) || all.size() < 48) return few;
        constexpr size_t kFar = 7; // tests, 28 MiB: more than the L2
        const size_t n = all.size();
        std::vector<size_t> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = i;
        std::vector<uint32_t> list;
        std::vector<size_t> a, b;
        for (int turn = 0; turn < 8; ++turn) { // other partners every time, and a page comes back after n / 3 tests: it has left the L2
            for (size_t i = n - 1; i > 0; --i) std::swap(order[i], order[random(static_cast<uint32_t>(i + 1))]);
            // The first kFar tests of a turn take no page of the last kFar tests of the turn before.
            const auto recent = [&](size_t p) { for (size_t i = a.size() - std::min(a.size(), kFar); i < a.size(); ++i) if (a[i] == p || b[i] == p) return true; return false; };
            const auto early = [&](size_t i) { return i < kFar || (i >= n / 3 && i < n / 3 + kFar); };
            for (size_t i = 0, free = 0; i < n; ++i) {
                if (!early(i) || !recent(order[i])) continue;
                while (early(free) || recent(order[free])) ++free; // there are n - 4 * kFar or more of them
                std::swap(order[i], order[free++]);
            }
            for (size_t i = 0; i < n; ++i) {
                a.push_back(order[i]); b.push_back(order[(i + n / 3) % n]);
                list.push_back(all[a.back()]); list.push_back(all[b.back()]);
            }
        }
        std::vector<float> us;
        if (!read(list, 2, us, r)) return "a kernel failed";
        std::vector<float> sorted = us;
        std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() / 2), sorted.end());
        const double mid = sorted[sorted.size() / 2];
        double sum[2] = {0.0, 0.0}, square = 0.0; int count[2] = {0, 0};
        const auto usable = [&](size_t i) { return std::fabs(us[i] - mid) < kUsable * mid; };
        for (size_t i = 0; i < us.size(); ++i) if (usable(i)) { const int d = sign[a[i]] != sign[b[i]]; sum[d] += us[i]; square += (us[i] - mid) * (us[i] - mid); ++count[d]; }
        if (count[0] < 32 || count[1] < 32) return few;
        const double equal = sum[0] / count[0], other = sum[1] / count[1], middle = 0.5 * (equal + other), gap = other - equal;
        const double sd = std::sqrt(square / (count[0] + count[1]));
        r.us[0] = equal; r.us[1] = other;
        if (!(gap > 6.0 * sd * std::sqrt(1.0 / count[0] + 1.0 / count[1]) && gap > 0.015 * equal)) return "the known pages look alike";
        std::vector<double> fits(n, 0.0); // about +gap / 2 for a page with the right number, -gap / 2 for a wrong one
        std::vector<int> tests(n, 0);
        for (size_t i = 0; i < us.size(); ++i) {
            if (!usable(i)) continue;
            const double q = (middle - us[i]) * sign[a[i]] * sign[b[i]];
            fits[a[i]] += q; ++tests[a[i]]; fits[b[i]] += q; ++tests[b[i]];
        }
        ref_[0].clear(); ref_[1].clear();
        for (size_t i = 0; i < n; ++i) if (tests[i] >= 8 && fits[i] / tests[i] > 0.2 * gap) ref_[sign[i] > 0.0 ? 0 : 1].push_back(all[i]);
        return ref_[0].size() < static_cast<size_t>(kMinRefs) || ref_[1].size() < static_cast<size_t>(kMinRefs) ? few : nullptr;
    }

    struct Test {
        uint32_t page;
        char     with;          // kind of the reference, 0 or 1
        char     control;       // 0: a page to sort. 1: certain, has to be fast. 2: certain, has to be slow
        double   prior;         // log of (fast : slow) from the passes before
    };

    // One launch after the other: every page next to a reference. x: us without drift, without the share of the reference page
    // and without what leaks in from the tests before and after. NaN for a disturbed test: it does not count anywhere.
    bool pass(const std::vector<Test>& todo, std::vector<float>& x, size_t& done, Report& r) {
        const size_t refs = ref_[0].size() + ref_[1].size();
        x.clear(); done = 0;
        std::vector<int> used;
        while (done < todo.size() && elapsed_() < limit_) {
            const size_t take = std::min(todo.size() - done, static_cast<size_t>(kPassTests));
            std::vector<uint32_t> list;
            list.reserve(2 * take);
            for (size_t i = 0; i < take; ++i) {
                const int kind = todo[done + i].with;
                const std::vector<uint32_t>& ref = ref_[kind];
                size_t k = next_ref_[kind]++ % ref.size();
                if (ref[k] == todo[done + i].page) k = next_ref_[kind]++ % ref.size();
                used.push_back(static_cast<int>(k + (kind ? ref_[0].size() : 0)));
                list.push_back(todo[done + i].page);
                list.push_back(ref[k]);
            }
            std::vector<float> us;
            if (!read(list, 2, us, r)) return false;
            x.insert(x.end(), us.begin(), us.end());
            done += take;
            if (r.humps == 0.0 && done == take && fit_two_humps(undisturbed(x)).apart() < 0.6 * kMinHumps) break; // all alike: do not read the rest
        }
        if (done == 0) return true;
        // Reads are in flight when the counter passes a border, so a part of every test falls into its neighbours, up to a
        // third of the difference. Every round knows the kinds better: fit the leak of the kLeak tests on both sides and
        // take it out. Drift (clock, heat) and the reference page are means of what is left, not medians: the median of two
        // humps jumps from one to the other.
        const std::vector<float> raw = x;
        std::vector<float> sorted = raw;
        std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(done / 2), sorted.end());
        const double middle = middle_ = sorted[done / 2];
        const auto n = static_cast<std::ptrdiff_t>(done);
        std::vector<double> y(done), slow(done, 0.0), known(done, 0.0), per_ref(refs, 0.0), sum(done + 1, 0.0);
        std::vector<int> goods(done + 1, 0);
        std::vector<char> good(done);
        for (size_t i = 0; i < done; ++i) { y[i] = raw[i] - middle; good[i] = std::fabs(y[i]) < kUsable * middle; }
        const auto side = [&](std::ptrdiff_t i, std::ptrdiff_t lag) { // +1 slow pair, -1 fast pair, 0 not known
            const std::ptrdiff_t k = i + lag;
            return k < 0 || k >= n || k / kPassTests != i / kPassTests ? 0.0 : slow[static_cast<size_t>(k)];
        };
        for (int round = 0; round < 6 && (round < 2 || elapsed_() < limit_); ++round) {
            if (round > 0 && done >= 32 * refs) { // not before the humps are known: the slow controls of one kind share their references
                std::vector<int> count(refs, 0);
                std::fill(per_ref.begin(), per_ref.end(), 0.0);
                for (size_t i = 0; i < done; ++i) if (good[i]) { per_ref[static_cast<size_t>(used[i])] += y[i] - known[i]; ++count[static_cast<size_t>(used[i])]; }
                double mean = 0.0;
                for (size_t k = 0; k < refs; ++k) { per_ref[k] /= count[k] + 8.0; mean += per_ref[k] / static_cast<double>(refs); }
                for (double& q : per_ref) q -= mean;
            }
            for (size_t i = 0; i < done; ++i) {
                sum[i + 1]   = sum[i] + (good[i] ? y[i] - known[i] - per_ref[static_cast<size_t>(used[i])] : 0.0);
                goods[i + 1] = goods[i] + good[i];
            }
            std::vector<double> flat(done);
            for (size_t i = 0; i < done; ++i) {
                const size_t a = i > 512 ? i - 512 : 0, b = std::min(done, i + 513);
                flat[i] = y[i] - per_ref[static_cast<size_t>(used[i])] - (sum[b] - sum[a]) / std::max(1, goods[b] - goods[a]);
            }
            const std::array<double, kTerms> leak = round > 0 ? fit_leak(flat, good, side) : std::array<double, kTerms>{};
            for (std::ptrdiff_t i = 0; i < n; ++i) {
                double q = flat[static_cast<size_t>(i)];
                for (int l = 1; l <= kLeak; ++l) q -= leak[static_cast<size_t>(2 * l)] * side(i, -l) + leak[static_cast<size_t>(2 * l + 1)] * side(i, l);
                x[static_cast<size_t>(i)] = good[static_cast<size_t>(i)] ? static_cast<float>(q) : std::numeric_limits<float>::quiet_NaN();
            }
            const TwoHumps h = fit_two_humps(x);
            if (h.apart() < 1.2) break;
            std::vector<double> next(done);
            for (size_t i = 0; i < done; ++i) next[i] = -std::tanh(0.5 * (h.log_odds(x[i]) + todo[i].prior));
            slow.swap(next);
            for (std::ptrdiff_t i = 0; i < n; ++i) { // what the kinds explain, the rest is drift and reference
                double q = 0.5 * (h.mean[0] + h.mean[1]) + 0.5 * (h.mean[1] - h.mean[0]) * side(i, 0);
                for (int l = 1; l <= kLeak; ++l) q += leak[static_cast<size_t>(2 * l)] * side(i, -l) + leak[static_cast<size_t>(2 * l + 1)] * side(i, l);
                known[static_cast<size_t>(i)] = q;
            }
        }
        return true;
    }

    static constexpr int kLeak  = 2;                 // tests on both sides
    static constexpr int kTerms = 2 + 2 * kLeak;     // constant, own kind, then before and after

    // Least squares: time = constant + own kind + kinds of the neighbours.
    template <class Side>
    static std::array<double, kTerms> fit_leak(const std::vector<double>& time, const std::vector<char>& good, const Side& side) {
        double a[kTerms][kTerms + 1] = {};
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(time.size()); ++i) {
            if (!good[static_cast<size_t>(i)]) continue;
            double v[kTerms] = {1.0, side(i, 0)};
            for (int l = 1; l <= kLeak; ++l) { v[2 * l] = side(i, -l); v[2 * l + 1] = side(i, l); }
            for (int p = 0; p < kTerms; ++p) {
                for (int q = 0; q < kTerms; ++q) a[p][q] += v[p] * v[q];
                a[p][kTerms] += v[p] * time[static_cast<size_t>(i)];
            }
        }
        std::array<double, kTerms> out{};
        for (int p = 0; p < kTerms; ++p) a[p][p] += 1e-3 * static_cast<double>(time.size()) + 1e-9; // few tests: rather no leak than a wild one
        for (int p = 0; p < kTerms; ++p)
            for (int q = 0; q < kTerms; ++q) {
                if (q == p) continue;
                const double f = a[q][p] / a[p][p];
                for (int k = p; k <= kTerms; ++k) a[q][k] -= f * a[p][k];
            }
        for (int p = 0; p < kTerms; ++p) out[static_cast<size_t>(p)] = a[p][kTerms] / a[p][p];
        return out;
    }

    bool sort(uint8_t* kinds, Report& r) {
        if (n_ < static_cast<size_t>(kMinPages)) return fail(r, "too few pages");
        if (elapsed_() >= limit_) return fail(r, "no time left");
        if (known_) {
            if (const char* why = check_known(r)) return fail(r, why);
        } else {
            const char* why = find_references(r);
            if (why && !error_ && elapsed_() < limit_) why = find_references(r); // once more with other pages, the first ones may have been read at a bad moment
            // Twice nothing: one kind only, or something disturbs the memory for longer than two looks take (0.1 s). Seen in 2 of 58 starts.
            while (why && !error_ && r.pauses < kPauses && elapsed_() + kPauseMs < limit_) {
                if (one_kind(r)) return false; // run() takes that answer
                if (error_) break;
                pause_(kPauseMs);
                ++r.pauses;
                why = find_references(r);
            }
            if (why) return fail(r, error_ ? "a kernel failed" : why);
            if (ref_[0].size() < ref_[1].size()) std::swap(ref_[0], ref_[1]); // kind 1 is the one with more references
        }
        std::vector<double> odds(n_, 0.0);                                             // log of (kind 1 : kind 2)
        std::vector<uint8_t> fast[2] = {std::vector<uint8_t>(n_, 0), std::vector<uint8_t>(n_, 0)}; // fast readings beside each kind
        const double sure = std::log(kSure / (1.0 - kSure));
        const auto certain = [&](size_t p) { return std::fabs(odds[p]) >= sure && fast[odds[p] < 0.0][p] >= kFastReads; };
        std::vector<uint32_t> todo(n_);
        for (size_t i = 0; i < n_; ++i) todo[i] = static_cast<uint32_t>(i);
        std::vector<int> last_read(n_, -2); // the pass that read the page last
        std::vector<char> is_ref(n_, 0); // read all the time: never a control
        for (const auto& v : ref_) for (const uint32_t p : v) if (p < n_) is_ref[p] = 1;
        // Random order, and nearly the same one in every pass: so all pages were last read about one pass ago. New neighbours come
        // from the shaking.
        std::vector<uint32_t> place(n_);
        for (uint32_t& p : place) p = random(1u << 30);
        std::vector<std::pair<uint32_t, size_t>> order;
        std::vector<float> x;
        int lost = 0; // passes in a row that taught nothing
        for (int turn = 0; turn < kMaxPasses && lost < 3 && !todo.empty() && elapsed_() < limit_; ++turn) {
            std::vector<Test> list;
            std::vector<char> is_control(n_, 0);
            bool apart = true; // no page twice in this pass
            // Controls: pages of known kind, so that a pass has both humps even if all others are equal tests by now, and a
            // disturbed pass is noticed.
            if (turn > 0 || known_) {
                // Some machines read a page 1 us faster if it was read within the last 6,000 tests. That is as much as the kinds make.
                // So controls are pages that were last read as long ago as the pages to sort, in the pass before, and none comes twice
                // in a pass as long as there are enough. The references come back every 100 tests: beside each other a slow pair of them looks fast there.
                const size_t slow_ones = (turn == 0 ? todo.size() / 5 : todo.size() / 8) + kControls, need = slow_ones / 2 + kControls;
                std::vector<uint32_t> sample[2];
                bool few[2];
                for (int k = 0; k < 2; ++k) {
                    const auto add = [&](bool sure_ones, bool lately) {
                        if (sample[k].size() >= need) return;
                        for (size_t p = 0; p < n_; ++p) {
                            if (is_ref[p]) continue;
                            const bool is_sure = certain(p) && (odds[p] < 0.0) == (k == 1), once = !is_sure && fast[k][p] > 0 && (k ? -odds[p] : odds[p]) >= kProbable;
                            if ((sure_ones ? is_sure : once) && (last_read[p] == turn - 1) == lately) sample[k].push_back(static_cast<uint32_t>(p));
                        }
                    };
                    add(true, true); add(false, true); add(true, false); // in the first passes no page is certain: once fast beside its own kind has to do
                    few[k] = sample[k].size() < static_cast<size_t>(kControls);
                }
                // A kind without pages: only the other one. Both without: the references.
                for (int k = 0; k < 2; ++k) if (few[k]) sample[k] = few[1 - k] ? ref_[k] : std::vector<uint32_t>();
                apart = !(few[0] && few[1]);
                size_t next[2] = {0, 0};
                const auto draw = [&](int k) {
                    std::vector<uint32_t>& s = sample[k];
                    const size_t i = next[k]++ % s.size();
                    std::swap(s[i], s[i + random(static_cast<uint32_t>(s.size() - i))]);
                    if (apart) is_control[s[i]] = 1;
                    return s[i];
                };
                for (const char what : {char(1), char(2)})
                    for (size_t i = 0; i < (what == 2 || turn == 0 ? slow_ones : static_cast<size_t>(kControls)); ++i) {
                        const int k = sample[0].empty() ? 1 : sample[1].empty() ? 0 : static_cast<int>(i & 1);
                        list.push_back({draw(k), static_cast<char>(what == 1 ? k : 1 - k), what, what == 1 ? sure : -sure});
                    }
            }
            for (const uint32_t p : todo) {
                if (is_control[p]) continue; // its turn comes with the next pass
                const char with = turn > 0 && odds[p] < 0.0;
                list.push_back({p, with, 0, (with ? -1.0 : 1.0) * odds[p]});
            }
            order.clear();
            for (size_t i = 0; i < list.size(); ++i) order.emplace_back((list[i].page < n_ && (apart || !list[i].control) ? place[list[i].page] : random(1u << 30)) + random(1u << 27), i);
            std::sort(order.begin(), order.end());
            { std::vector<Test> shaken; shaken.reserve(list.size()); for (const auto& o : order) shaken.push_back(list[o.second]); list.swap(shaken); }
            size_t done = 0;
            if (!pass(list, x, done, r)) return fail(r, "a kernel failed");
            if (done == 0) break; // the time ran out in between
            for (size_t i = 0; i < done; ++i) if (list[i].page < n_) last_read[list[i].page] = turn;
            const TwoHumps h = fit_two_humps(x);
            if (turn == 0) {
                r.humps = h.apart();
                r.us[0] = middle_ + h.mean[0]; r.us[1] = middle_ + h.mean[1];
                if (!(r.humps >= kMinHumps)) return fail(r, "no two humps");
            }
            if (turn > 0 || known_) {
                if (turn > 0) r.again += static_cast<int>(done);
                int seen[2] = {0, 0}, as_expected[2] = {0, 0};
                for (size_t i = 0; i < done; ++i) {
                    if (!list[i].control || !h.usable(x[i])) continue;
                    const int slow = list[i].control == 2;
                    ++seen[slow]; as_expected[slow] += (h.log_odds(x[i]) < 0.0) == (slow == 1);
                }
                const double slow_share = std::min(0.95, 0.55 + 0.1 * h.apart()); // humps that overlap answer less often right
                const bool good = h.apart() >= kMinHumps && seen[0] > 0 && seen[1] > 0 && as_expected[0] >= 0.7 * seen[0] &&
                                  as_expected[1] >= slow_share * seen[1];
                lost = good ? 0 : lost + 1;
                if (!good) continue;
            }
            for (size_t i = 0; i < done; ++i) {
                if (list[i].control || !h.usable(x[i])) continue;
                const uint32_t p = list[i].page;
                const double q = h.log_odds(x[i]);
                odds[p] += (list[i].with ? -1.0 : 1.0) * q;
                if (q >= kFastOdds && fast[static_cast<int>(list[i].with)][p] < 255) ++fast[static_cast<int>(list[i].with)][p];
            }
            std::vector<uint32_t> again;
            for (const uint32_t p : todo) if (!certain(p)) again.push_back(p);
            todo.swap(again);
        }
        size_t clear = 0; for (size_t i = 0; i < n_; ++i) clear += certain(i);
        if (clear * 2 < n_) return fail(r, "too few pages are certain"); // known pages from outside must not make the proof alone
        const double accept = std::log(kAccept / (1.0 - kAccept));
        double wrong = 0.0; size_t known = 0;
        for (size_t i = 0; i < n_; ++i) {
            const double o = std::fabs(odds[i]);
            kinds[i] = o < accept || fast[odds[i] < 0.0][i] == 0 ? kUnknown : odds[i] > 0.0 ? uint8_t(1) : uint8_t(2);
            if (kinds[i] != kUnknown) { wrong += 1.0 / (1.0 + std::exp(o)); ++known; }
        }
        r.wrong = known ? wrong / static_cast<double>(known) : 0.0;
        if (elapsed_() >= limit_ + kCheckMs) return fail(r, "no time left for the proof");
        return check(kinds, r);
    }

    // Do random sets of all pages read as fast as pages of one kind do?
    bool one_kind(Report& r) {
        if (n_ < static_cast<size_t>(kMinPages)) return false;
        std::vector<uint32_t> list;
        for (size_t i = 0; i < static_cast<size_t>(kRounds * kSetPages); ++i) { // one page of every 128th part, so that none comes twice in a set
            const size_t k = i % kSetPages, from = k * n_ / kSetPages, to = (k + 1) * n_ / kSetPages;
            list.push_back(static_cast<uint32_t>(from + random(static_cast<uint32_t>(to - from))));
        }
        std::vector<float> us;
        if (!read(list, kSetPages, us, r)) return false;
        double all = 0.0; // the whole launch, not a median: a warp that was held up misses borders and makes single sets look shorter
        for (const float f : us) all += f;
        const double gbps = static_cast<double>(kSetPages * kPageBytes) * kRounds / std::max(1e-9, all) * 1e-3;
        if (!(gbps >= kOneKind)) return false;
        r.one_kind = true; r.why = ""; r.wrong = 0.0;
        r.gbps[0] = gbps; r.gbps[1] = r.gbps[2] = 0.0;
        return true;
    }

    // Rounds of three sets of kSetPages pages: kind 1, kind 2, mixed. The mixed one comes first, second and third equally
    // often and the rounds are in random order, so that a disturbance of the machine cannot follow them. The mixed set has to
    // be the slowest of its round nearly always, by 3 % in the median. If all pages are alike, the first condition alone holds
    // once in 1,800 times.
    bool check(const uint8_t* kinds, Report& r) {
        std::vector<uint32_t> of[2];
        for (size_t i = 0; i < n_; ++i) if (kinds[i] != kUnknown) of[kinds[i] - 1].push_back(static_cast<uint32_t>(i));
        for (int k = 0; k < 2; ++k) for (const uint32_t p : ref_[k]) if (p >= n_) of[k].push_back(p); // known pages from outside
        // A quarter of a set is enough for the mixed sets, 25 % of the other kind already cost most of the speed. A kind with
        // less than a whole set has none of its own.
        if (std::min(of[0].size(), of[1].size()) < static_cast<size_t>(kSetPages / 4) || std::max(of[0].size(), of[1].size()) < static_cast<size_t>(kSetPages)) return fail(r, "too few pages of one kind");
        const int minor = of[0].size() < of[1].size() ? 0 : 1, few = static_cast<int>(std::min(of[minor].size(), static_cast<size_t>(kSetPages / 2)));
        const int pure[2] = {of[0].size() < static_cast<size_t>(kSetPages) ? 1 : 0, of[1].size() < static_cast<size_t>(kSetPages) ? 0 : 1};
        for (auto& v : of) {
            for (size_t i = v.size() - 1; i > 0; --i) std::swap(v[i], v[random(static_cast<uint32_t>(i + 1))]);
        }
        size_t at[2] = {0, 0};
        std::vector<uint32_t> list;
        std::vector<int> sort_of;
        std::vector<int> place(kRounds); // of the mixed set in its round: each of the three equally often
        for (int s = 0; s < kRounds; ++s) place[static_cast<size_t>(s)] = s % 3;
        for (int s = kRounds - 1; s > 0; --s) std::swap(place[static_cast<size_t>(s)], place[random(static_cast<uint32_t>(s + 1))]);
        for (int s = 0; s < kRounds; ++s) {
            int order[3] = {0, 1, 2};
            if (random(2)) std::swap(order[0], order[1]);
            std::rotate(order, order + 2 - place[static_cast<size_t>(s)], order + 3); // 2 is at `place` now
            for (const int o : order) {
                sort_of.push_back(o);
                for (int k = 0; k < kSetPages; ++k) {
                    const int kind = o < 2 ? pure[o] : (k + 1) * few / kSetPages > k * few / kSetPages ? minor : 1 - minor;
                    list.push_back(of[kind][at[kind]++ % of[kind].size()]);
                }
            }
        }
        std::vector<float> us;
        if (!read(list, kSetPages, us, r)) return fail(r, "a kernel failed");
        std::vector<double> time[3], gain;
        int slowest = 0;
        for (int s = 0; s < kRounds; ++s) {
            double t[3] = {0.0, 0.0, 0.0};
            for (int k = 0; k < 3; ++k) t[sort_of[static_cast<size_t>(3 * s + k)]] = us[static_cast<size_t>(3 * s + k)];
            for (int k = 0; k < 3; ++k) time[k].push_back(t[k]);
            gain.push_back(t[2] / std::max(1e-9, std::max(t[0], t[1])));
            slowest += gain.back() > 1.0;
        }
        const auto median = [](std::vector<double>& v) { std::nth_element(v.begin(), v.begin() + kRounds / 2, v.end()); return v[kRounds / 2]; };
        for (int k = 0; k < 3; ++k) r.gbps[k] = static_cast<double>(kSetPages * kPageBytes) / std::max(1e-9, median(time[k])) * 1e-3;
        if (slowest < kMinRounds || !(median(gain) >= kMinGain)) return fail(r, "sets of one kind are not faster");
        return true;
    }

    Measure& measure_;
    Elapsed& elapsed_;
    std::function<void(double)> pause_;
    size_t   n_;
    double   limit_;
    bool     known_;
    bool     error_    = false;
    uint64_t state_    = 0x9E3779B97F4A7C15ull;
    size_t   next_ref_[2] = {0, 0};
    double   middle_   = 0.0; // us of a median test of the last pass
    std::vector<uint32_t> ref_[2];
};

} // namespace ds41::page_sort
