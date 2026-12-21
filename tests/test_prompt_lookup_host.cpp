#include "ds41_prompt_lookup.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <vector>

#if defined(__SANITIZE_ADDRESS__)
#define DS41_HAS_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define DS41_HAS_ASAN 1
#else
#define DS41_HAS_ASAN 0
#endif
#else
#define DS41_HAS_ASAN 0
#endif

#if !DS41_HAS_ASAN
namespace {
std::atomic<uint64_t> g_heap_allocs{0u};
std::atomic<bool>     g_count_allocs{false};
} // namespace

void* operator new(std::size_t sz) {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_heap_allocs.fetch_add(1u, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t sz) {
    return ::operator new(sz);
}
void operator delete(void* p) noexcept {
    std::free(p);
}
void operator delete[](void* p) noexcept {
    std::free(p);
}
void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}
void operator delete[](void* p, std::size_t) noexcept {
    std::free(p);
}
#endif

namespace {

using ds41::pld::PldResult;
using ds41::pld::PromptLookup;

struct Lcg {
    uint64_t s;
    uint32_t next() noexcept {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(s >> 32);
    }
};

// Brute-force reference oracle modeling the EXACT bounded window W=65536,
// 16 newest hash-bucket candidates (using the same bucket hash), backward
// extend up to 64, longest match with latest-occurrence tie-break, and up to
// min(cap, 8) existing continuation tokens strictly before history.size().
PldResult brute_force_reference(const std::vector<int32_t>& history, int cap) {
    PldResult out{};
    const size_t end = history.size();
    if (cap <= 0 || end <= PromptLookup::kGram) return out;
    const int eff_cap = std::min(cap, PromptLookup::kMaxDraft);

    const size_t tail_end = end - 1u;
    const size_t window_lo = (end > PromptLookup::W) ? (end - PromptLookup::W) : 0u;
    const size_t min_cand = window_lo + (PromptLookup::kGram - 1u);

    const int32_t t0 = history[tail_end];
    const int32_t t1 = history[tail_end - 1u];
    const int32_t t2 = history[tail_end - 2u];
    const int32_t t3 = history[tail_end - 3u];
    const uint32_t target_bucket = PromptLookup::hash4(t3, t2, t1, t0);

    size_t best_cand = SIZE_MAX;
    int best_len = 0;
    int walked = 0;

    // Scan newest-first (exact same order as the hash chain).
    for (size_t cand = tail_end; cand-- > min_cand; ) {
        const uint32_t b = PromptLookup::hash4(
            history[cand - 3u], history[cand - 2u], history[cand - 1u], history[cand]);
        if (b != target_bucket) continue;
        ++walked;
        if (history[cand] == t0 && history[cand - 1u] == t1 &&
            history[cand - 2u] == t2 && history[cand - 3u] == t3) {
            const size_t max_back = std::min<size_t>(
                static_cast<size_t>(PromptLookup::kMaxBackward), cand - window_lo + 1u);
            int matched = static_cast<int>(PromptLookup::kGram);
            while (static_cast<size_t>(matched) < max_back &&
                   history[cand - static_cast<size_t>(matched)] ==
                   history[tail_end - static_cast<size_t>(matched)]) {
                ++matched;
            }
            if (matched > best_len) {
                best_len = matched;
                best_cand = cand;
                if (best_len >= PromptLookup::kMaxBackward) break;
            }
        }
        if (walked >= PromptLookup::kMaxChainWalk) break;
    }
    // Check cand == min_cand as well (for-loop above stops when cand == min_cand).
    if (best_len < PromptLookup::kMaxBackward && walked < PromptLookup::kMaxChainWalk &&
        min_cand < tail_end) {
        const size_t cand = min_cand;
        const uint32_t b = PromptLookup::hash4(
            history[cand - 3u], history[cand - 2u], history[cand - 1u], history[cand]);
        if (b == target_bucket &&
            history[cand] == t0 && history[cand - 1u] == t1 &&
            history[cand - 2u] == t2 && history[cand - 3u] == t3) {
            const int matched = static_cast<int>(PromptLookup::kGram);
            if (matched > best_len) {
                best_len = matched;
                best_cand = cand;
            }
        }
    }

    if (best_cand == SIZE_MAX) return out;
    const size_t cont_start = best_cand + 1u;
    const size_t avail = end - cont_start;
    const size_t take = std::min<size_t>(static_cast<size_t>(eff_cap), avail);
    for (size_t j = 0u; j < take; ++j) {
        out.tokens[j] = history[cont_start + j];
    }
    out.count = static_cast<uint8_t>(take);
    out.match_len = static_cast<uint8_t>(best_len);
    out.distance = static_cast<uint32_t>(tail_end - best_cand);
    return out;
}

void assert_eq(const PldResult& a, const PldResult& b) {
    assert(a.count == b.count);
    assert(a.match_len == b.match_len);
    assert(a.distance == b.distance);
    for (uint8_t j = 0; j < a.count; ++j) {
        assert(a.tokens[j] == b.tokens[j]);
    }
}

void test_basic_and_edge_cases() {
    static_assert(sizeof(PromptLookup) <= 700000u, "PromptLookup must stay ~640 KiB fixed memory");
    auto idx = std::make_unique<PromptLookup>();
    assert(idx->size() == 0u);
    assert(idx->propose(8).count == 0u);

    // Fewer than 5 tokens: no prior occurrence possible.
    for (int i = 0; i < 4; ++i) {
        idx->append(100 + i);
        assert(idx->propose(8).count == 0u);
    }

    // Unique 4-gram at tail -> self-match rejected cleanly.
    idx->append(200);
    assert(idx->propose(8).count == 0u);

    // Repeat 4-gram [100,101,102,103] -> should propose [200, 100, 101, 102, 103] (up to cap).
    const int32_t rep[4] = {100, 101, 102, 103};
    idx->append_batch(rep, 4);
    const PldResult r = idx->propose(8);
    assert(r.count == 5u);
    assert(r.match_len == 4u);
    assert(r.distance == 5u);
    assert(r.tokens[0] == 200);
    assert(r.tokens[1] == 100);
    assert(r.tokens[2] == 101);
    assert(r.tokens[3] == 102);
    assert(r.tokens[4] == 103);

    // Cap clamping: cap=0 -> 0, cap=2 -> 2, cap=99 -> clamped to 8.
    assert(idx->propose(0).count == 0u);
    const PldResult r2 = idx->propose(2);
    assert(r2.count == 2u && r2.tokens[0] == 200 && r2.tokens[1] == 100);
    assert(idx->propose(99).count == 5u);

    // Single repeated token: [7,7,7,7,7] -> cand=3, continuation is tokens[4]=7 (count=1, no extrapolation!).
    idx->reset();
    for (int i = 0; i < 5; ++i) idx->append(7);
    const PldResult rr = idx->propose(8);
    assert(rr.count == 1u);
    assert(rr.match_len == 4u);
    assert(rr.distance == 1u);
    assert(rr.tokens[0] == 7);

    // Extreme int32_t values.
    idx->reset();
    const int32_t ext[] = {INT32_MIN, -1, 0, INT32_MAX, 42, INT32_MIN, -1, 0, INT32_MAX};
    idx->append_batch(ext, sizeof(ext) / sizeof(ext[0]));
    const PldResult re = idx->propose(4);
    assert(re.count == 4u && re.match_len == 4u && re.tokens[0] == 42);
}

void test_longest_and_latest_tie_break() {
    auto idx = std::make_unique<PromptLookup>();
    // Occurrence 1 (oldest): [10,11,12,13,14,15] followed by [901,902]
    // Occurrence 2 (middle): [99,99,12,13,14,15] followed by [801,802] (match_len=4 vs 6)
    // Occurrence 3 (newest): [10,11,12,13,14,15] followed by [701,702] (tie at match_len=6 -> MUST win!)
    // Tail:                  [10,11,12,13,14,15]
    const int32_t seq[] = {
        10, 11, 12, 13, 14, 15, 901, 902,
        99, 99, 12, 13, 14, 15, 801, 802,
        10, 11, 12, 13, 14, 15, 701, 702,
        10, 11, 12, 13, 14, 15
    };
    idx->append_batch(seq, sizeof(seq) / sizeof(seq[0]));
    const PldResult r = idx->propose(4);
    assert(r.match_len == 6u);
    assert(r.count == 4u);
    assert(r.tokens[0] == 701 && r.tokens[1] == 702);

    // Now make occurrence 1 strictly longer (8 tokens) than occurrence 3 (6 tokens):
    // Occurrence 1 must win because longest match beats recency!
    idx->reset();
    const int32_t seq2[] = {
        8, 9, 10, 11, 12, 13, 14, 15, 901, 902, 903, 904,
        1, 2, 10, 11, 12, 13, 14, 15, 701, 702, 703, 704,
        8, 9, 10, 11, 12, 13, 14, 15
    };
    idx->append_batch(seq2, sizeof(seq2) / sizeof(seq2[0]));
    const PldResult r2 = idx->propose(4);
    assert(r2.match_len == 8u);
    assert(r2.tokens[0] == 901 && r2.tokens[1] == 902);

    // Verify kMaxBackward = 64 cap.
    idx->reset();
    std::vector<int32_t> long_pat;
    for (int i = 0; i < 80; ++i) long_pat.push_back(1000 + i);
    long_pat.push_back(55555);
    for (int i = 0; i < 80; ++i) long_pat.push_back(1000 + i);
    idx->append_batch(long_pat.data(), long_pat.size());
    const PldResult r3 = idx->propose(8);
    assert(r3.match_len == 64u);
    assert(r3.tokens[0] == 55555);
}

void test_hash_collisions() {
    // Find two distinct 4-grams that hash to the exact same bucket.
    const int32_t a0 = 11, a1 = 22, a2 = 33, a3 = 44;
    const uint32_t target_b = PromptLookup::hash4(a0, a1, a2, a3);
    int32_t c0 = 1000, c1 = 2000, c2 = 3000, c3 = 0;
    bool found = false;
    for (int32_t x = 0; x < 500000; ++x) {
        if (PromptLookup::hash4(c0, c1, c2, x) == target_b) {
            c3 = x;
            found = true;
            break;
        }
    }
    assert(found);

    auto idx = std::make_unique<PromptLookup>();
    const int32_t g1[4] = {a0, a1, a2, a3};
    const int32_t g2[4] = {c0, c1, c2, c3};
    idx->append_batch(g1, 4);
    idx->append(777);
    idx->append(778);
    // Insert 5 colliding non-matching 4-grams after g1.
    for (int i = 0; i < 5; ++i) {
        idx->append_batch(g2, 4);
        idx->append(900 + i);
    }
    // Query g1: must skip the 5 collisions and still find g1 -> [777, 778]!
    idx->append_batch(g1, 4);
    const PldResult r = idx->propose(8);
    assert(r.count >= 2u);
    assert(r.match_len == 4u);
    assert(r.tokens[0] == 777 && r.tokens[1] == 778);

    // Query colliding g3 that was NEVER inserted -> must return miss (count=0)!
    int32_t d3 = 0;
    for (int32_t x = c3 + 1; x < 1000000; ++x) {
        if (PromptLookup::hash4(c0, c1, c2, x) == target_b) {
            d3 = x;
            break;
        }
    }
    const int32_t g3[4] = {c0, c1, c2, d3};
    idx->append_batch(g3, 4);
    assert(idx->propose(8).count == 0u);
}

void test_ring_wraparound_and_expiration() {
    auto idx = std::make_unique<PromptLookup>();
    std::vector<int32_t> hist;
    hist.reserve(72000u);

    // Put a unique 4-gram at positions [0..3], continuation [50001..50008].
    const int32_t early[12] = {90001, 90002, 90003, 90004, 50001, 50002, 50003, 50004, 50005, 50006, 50007, 50008};
    for (int32_t t : early) {
        idx->append(t);
        hist.push_back(t);
    }

    // Fill up to 65532 tokens (early is still inside window [0..65535]).
    for (int i = 12; i < 65532; ++i) {
        const int32_t tok = 100000 + i;
        idx->append(tok);
        hist.push_back(tok);
    }
    // Append early 4-gram at positions [65532..65535] -> end=65536 (W): window_lo=0, early STILL valid!
    for (int i = 0; i < 4; ++i) {
        idx->append(early[i]);
        hist.push_back(early[i]);
    }
    assert(idx->size() == PromptLookup::W);
    const PldResult before_exp = idx->propose(8);
    assert(before_exp.count == 8u);
    assert(before_exp.tokens[0] == 50001 && before_exp.tokens[7] == 50008);
    assert_eq(before_exp, brute_force_reference(hist, 8));

    // Push 10 more unique tokens so pos 0..9 are evicted past window_lo!
    for (int i = 0; i < 10; ++i) {
        const int32_t tok = 200000 + i;
        idx->append(tok);
        hist.push_back(tok);
    }
    // Now append early[0..3] again: pos 3 is EXPIRED (< window_lo + 3), so only pos 65535 matches!
    for (int i = 0; i < 4; ++i) {
        idx->append(early[i]);
        hist.push_back(early[i]);
    }
    const PldResult after_exp = idx->propose(8);
    assert_eq(after_exp, brute_force_reference(hist, 8));
    // Continuation must be [200000..200007] (from pos 65535), NOT stale [50001..50008]!
    assert(after_exp.count == 8u);
    assert(after_exp.tokens[0] == 200000 && after_exp.tokens[7] == 200007);

    // Pattern straddling the exact 65535 -> 0 ring boundary!
    idx->reset();
    hist.clear();
    for (int i = 0; i < 65534; ++i) {
        const int32_t tok = 300000 + i;
        idx->append(tok);
        hist.push_back(tok);
    }
    const int32_t wrap_pat[12] = {8801, 8802, 8803, 8804, 8805, 8806, 8807, 8808, 8809, 8810, 8811, 8812};
    for (int32_t t : wrap_pat) {
        idx->append(t);
        hist.push_back(t);
    }
    for (int i = 0; i < 20; ++i) {
        idx->append(400000 + i);
        hist.push_back(400000 + i);
    }
    for (int i = 0; i < 4; ++i) {
        idx->append(wrap_pat[i]);
        hist.push_back(wrap_pat[i]);
    }
    const PldResult r_wrap = idx->propose(8);
    assert_eq(r_wrap, brute_force_reference(hist, 8));
    assert(r_wrap.count == 8u);
    assert(r_wrap.tokens[0] == 8805 && r_wrap.tokens[7] == 8812);

    // Oversized append_batch (> 65536 tokens) on both fresh and non-empty indexes.
    std::vector<int32_t> big(100000u);
    for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<int32_t>(500000 + i);
    // Repeat a pattern near the end of the 100k prompt.
    for (int i = 0; i < 10; ++i) big[90000u + static_cast<size_t>(i)] = 7700 + i;
    for (int i = 0; i < 4; ++i)  big[99996u + static_cast<size_t>(i)] = 7700 + i;
    idx->reset();
    idx->append_batch(big.data(), big.size());
    const PldResult r_big = idx->propose(6);
    assert(r_big.count == 6u && r_big.tokens[0] == 7704 && r_big.tokens[5] == 7709);
}

void test_differential_oracle() {
    auto idx = std::make_unique<PromptLookup>();
    Lcg rng{0xDEADBEEFCAFEBABEULL};

    // Test 1: small alphabet (dense repeats + chain walking + overlapping matches).
    std::vector<int32_t> hist;
    for (int step = 0; step < 3000; ++step) {
        const int32_t tok = static_cast<int32_t>(rng.next() % 5u);
        idx->append(tok);
        hist.push_back(tok);
        if (step % 3 == 0) {
            const int cap = 1 + static_cast<int>(rng.next() % 8u);
            const PldResult got = idx->propose(cap);
            const PldResult ref = brute_force_reference(hist, cap);
            assert_eq(got, ref);
        }
    }

    // Test 2: code-like template snippets crossing W=65536 wraparound.
    idx->reset();
    hist.clear();
    const int32_t snippet[16] = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160};
    for (int step = 0; step < 68000; ++step) {
        int32_t tok;
        if ((step % 500) < 16) {
            tok = snippet[step % 500];
        } else {
            tok = static_cast<int32_t>(1000u + (rng.next() % 64u));
        }
        idx->append(tok);
        hist.push_back(tok);
        if (step > 65450 && step < 65650) {
            const PldResult got = idx->propose(8);
            const PldResult ref = brute_force_reference(hist, 8);
            assert_eq(got, ref);
        } else if (step % 97 == 0) {
            const PldResult got = idx->propose(8);
            const PldResult ref = brute_force_reference(hist, 8);
            assert_eq(got, ref);
        }
    }
}

void test_request_isolation_and_tail_compat() {
    auto req_a = std::make_unique<PromptLookup>();
    auto req_b = std::make_unique<PromptLookup>();
    const int32_t pat_a[10] = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2};
    const int32_t pat_b[10] = {11, 12, 13, 14, 15, 16, 17, 18, 1, 2};
    req_a->append_batch(pat_a, 10);
    req_b->append_batch(pat_b, 10);
    req_a->append(3); req_a->append(4);
    req_b->append(3); req_b->append(4);

    assert(req_a->propose(4).count == 4u);
    assert(req_b->propose(4).count == 0u);

    // propose_for_tail queries committed history without mutating index.
    const uint32_t end_before = req_a->size();
    const int32_t q[4] = {1, 2, 3, 4};
    const PldResult rt = req_a->propose_for_tail(q, 4, 4);
    assert(req_a->size() == end_before);
    assert(rt.count == 4u && rt.tokens[0] == 5 && rt.tokens[3] == 8);
}

void test_zero_alloc_and_latency_bench() {
    auto idx = std::make_unique<PromptLookup>();
    Lcg rng{0x1122334455667788ULL};
    for (int i = 0; i < 65536; ++i) {
        if ((i % 256) < 20) {
            idx->append(1000 + (i % 256));
        } else {
            idx->append(static_cast<int32_t>(rng.next() % 4096u));
        }
    }
    // Seed a live hit at the tail.
    for (int i = 0; i < 12; ++i) idx->append(1000 + i);

#if !DS41_HAS_ASAN
    g_heap_allocs.store(0u, std::memory_order_relaxed);
    g_count_allocs.store(true, std::memory_order_relaxed);
#endif
    volatile uint32_t sink = 0u;
    constexpr int kIters = 10000;
    double times_us[kIters];
    for (int it = 0; it < kIters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        const PldResult r = idx->propose(8);
        const auto t1 = std::chrono::steady_clock::now();
        sink += r.count + static_cast<uint32_t>(r.tokens[0]);
        times_us[it] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    // Also verify append() + propose_for_tail() perform zero heap allocations.
    const int32_t qtail[4] = {1008, 1009, 1010, 1011};
    for (int it = 0; it < 64; ++it) {
        idx->append(1012 + (it & 7));
        const PldResult r2 = idx->propose_for_tail(qtail, 4, 8);
        sink += r2.count;
    }
#if !DS41_HAS_ASAN
    g_count_allocs.store(false, std::memory_order_relaxed);
    const uint64_t allocs = g_heap_allocs.load(std::memory_order_relaxed);
    assert(allocs == 0u);
#endif
    (void)sink;

    std::sort(times_us, times_us + kIters);
    const double p50 = times_us[kIters / 2];
    const double p99 = times_us[(kIters * 99) / 100];
    std::printf("test_prompt_lookup_host: propose(8) latency p50=%.3f us, p99=%.3f us (W=%u, H=%u, bytes=%zu)\n",
                p50, p99, PromptLookup::W, PromptLookup::H, sizeof(PromptLookup));
#if !DS41_HAS_ASAN
    assert(p99 < 10.0);
#endif
}

} // namespace

int main() {
    test_basic_and_edge_cases();
    test_longest_and_latest_tie_break();
    test_hash_collisions();
    test_ring_wraparound_and_expiration();
    test_differential_oracle();
    test_request_isolation_and_tail_compat();
    test_zero_alloc_and_latency_bench();
    std::puts("test_prompt_lookup_host: ALL PASSED");
    return 0;
}
