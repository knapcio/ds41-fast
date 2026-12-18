// tests/test_prefix_image_host.cpp — prefix reuse across image and text prompts
// (include/ds41_prefix_image.hpp): image matching, the two caps, the checkpoint gate with images
// and a chain fuzz against a row-level model of what a cold prefill computes.
#include "ds41_glp.hpp"
#include "ds41_prefix_image.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define REQUIRE(cond)                                                                \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

namespace pr = ds41::prefix_resume;
namespace pi = ds41::prefix_image;
using G = pr::CkptGate;

static constexpr int32_t C = 16384;

static pi::ImageMark img(int32_t start, int32_t len, uint8_t id, uint32_t h = 39, uint32_t w = 39) {
    pi::ImageMark m;
    m.start = start; m.len = len; m.n_vit_h = h; m.n_vit_w = w;
    if (id) { m.id.fill(0x5A); m.id[31] = id; }
    return m;
}

static pr::Provenance cold_prov(int32_t P) {
    pr::Provenance pv;
    for (int32_t pos = 0; pos < P; pos += C) pv.observe_prefill_chunk(pos, std::min(C, P - pos), P, C);
    return pv;
}

static void test_image_match() {
    const pi::Marks none, a{img(1000, 184, 1)}, b{img(1000, 184, 2)};
    const pi::Marks ab{img(1000, 184, 1), img(5000, 184, 2)}, ac{img(1000, 184, 1), img(5000, 184, 3)};
    REQUIRE(pi::image_match_cap(none, none, 9000) == 9000);
    REQUIRE(pi::image_match_cap(a, a, 9000) == 9000);
    REQUIRE(pi::image_match_cap(none, a, 9000) == 1000);   // screenshot added
    REQUIRE(pi::image_match_cap(a, none, 9000) == 1000);   // screenshot removed
    REQUIRE(pi::image_match_cap(a, b, 9000) == 1000);      // same placeholder, other bytes
    REQUIRE(pi::image_match_cap(ab, ac, 9000) == 5000);    // last image replaced
    REQUIRE(pi::image_match_cap(ab, a, 9000) == 5000);
    REQUIRE(pi::image_match_cap(a, ab, 4000) == 4000);     // differs only after the common prefix
    REQUIRE(pi::image_match_cap({img(1000, 184, 1)}, {img(1200, 184, 1)}, 9000) == 1000); // moved
    REQUIRE(pi::image_match_cap({img(1000, 184, 1)}, {img(1000, 200, 1)}, 9000) == 1000); // length
    REQUIRE(pi::image_match_cap({img(1000, 184, 1, 39, 39)}, {img(1000, 184, 1, 38, 39)}, 9000) == 1000); // grid
    REQUIRE(pi::image_match_cap({img(1000, 184, 0)}, {img(1000, 184, 0)}, 9000) == 1000); // unknown source
    REQUIRE(pi::image_match_cap(b, a, 500) == 500);
    REQUIRE(pi::image_match_cap(a, a, 0) == 0);
}

static void test_reuse_cap() {
    const pi::Marks none;
    const int32_t L = 5 * C + 3000;
    // Text parent, screenshot added in chunk 5. Image rule: reuse up to the image.
    const pi::Marks shot{img(5 * C + 2000, 184, 7)};
    auto r = pi::reuse_cap(none, shot, L, C, false);
    REQUIRE(r.cap == 5 * C + 2000 && r.reason == pi::Cap::kImage);
    // With the class rule, the text rows of chunk 5 ran in a text chunk in the parent.
    r = pi::reuse_cap(none, shot, L, C, true);
    REQUIRE(r.cap == 5 * C && r.reason == pi::Cap::kVisionClass);
    r = pi::reuse_cap(shot, none, L, C, true); // removed again
    REQUIRE(r.cap == 5 * C && r.reason == pi::Cap::kVisionClass);
    // The new image lies after the common prefix but in its last cold chunk: still another class.
    r = pi::reuse_cap(none, {img(5 * C + 9000, 184, 7)}, L, C, true);
    REQUIRE(r.cap == 5 * C && r.reason == pi::Cap::kVisionClass);
    REQUIRE(pi::reuse_cap(none, {img(5 * C + 9000, 184, 7)}, L, C, false).cap == L);
    // Image in a later chunk: no cap.
    REQUIRE(pi::reuse_cap(none, {img(6 * C + 1, 184, 7)}, L, C, true).cap == L);
    // Replaced screenshot: both sides are vision chunks, so reuse reaches the image.
    r = pi::reuse_cap(shot, {img(5 * C + 2000, 184, 8)}, L, C, true);
    REQUIRE(r.cap == 5 * C + 2000 && r.reason == pi::Cap::kImage);
    // Second screenshot in the same chunk: the first already made it a vision chunk.
    r = pi::reuse_cap(shot, {img(5 * C + 2000, 184, 7), img(5 * C + 2900, 184, 8)}, L, C, true);
    REQUIRE(r.cap == 5 * C + 2900);
    // An image that spans a chunk boundary makes both chunks vision chunks.
    r = pi::reuse_cap(none, {img(5 * C - 10, 184, 7)}, L, C, true);
    REQUIRE(r.cap == 4 * C);
    // Text prompts: unchanged.
    r = pi::reuse_cap(none, none, L, C, true);
    REQUIRE(r.cap == L && r.reason == pi::Cap::kNone);
}

static void test_gate() {
    // No images: identical to the text gate.
    std::mt19937 rng(7u);
    for (int i = 0; i < 20000; ++i) {
        const int32_t hit = 300 + static_cast<int32_t>(rng() % 120000u);
        const int32_t P = hit + static_cast<int32_t>(rng() % 40000u);
        const auto a = pr::checkpoint_gate(0, hit, P, C, cold_prov(hit));
        const auto b = pi::checkpoint_gate(0, hit, P, C, cold_prov(hit), {}, {});
        REQUIRE(a.verdict == b.verdict && a.first_chunk == b.first_chunk);
    }
    // hit = 2C + 5000, P = 3C + 5500. Text: balanced 8442 + 8442. With an image in chunk 3 only,
    // a balanced chunk would mix a text and a vision chunk: split on the boundary instead.
    const int32_t hit = 2 * C + 5000, P = 3 * C + 5500;
    REQUIRE(pi::checkpoint_gate(0, hit, P, C, cold_prov(hit), {}, {}).first_chunk == 8442);
    auto g = pi::checkpoint_gate(0, hit, P, C, cold_prov(hit), {}, {img(3 * C + 100, 184, 1)});
    REQUIRE(g.allowed() && g.first_chunk == C - 5000);
    // Images in both chunks: uniform again.
    g = pi::checkpoint_gate(0, hit, P, C, cold_prov(hit), {}, {img(2 * C + 9000, 184, 1), img(3 * C + 100, 184, 2)});
    REQUIRE(g.allowed() && g.first_chunk == 8442);
    // Only 2000 rows left in the cold chunk of the hit and the classes differ: no valid split.
    const int32_t h2 = 3 * C - 2000;
    g = pi::checkpoint_gate(0, h2, 3 * C + 9000, C, cold_prov(h2), {}, {img(3 * C + 100, 184, 1)});
    REQUIRE(g.verdict == G::kContinuationClass && g.first_chunk == 0);
    REQUIRE(pi::checkpoint_gate(0, h2, 3 * C + 9000, C, cold_prov(h2), {}, {}).allowed());
    // Exact hit with images needs no split; the other refusals stay.
    REQUIRE(pi::checkpoint_gate(0, hit, hit, C, cold_prov(hit), {}, {img(100, 184, 1)}).allowed());
    REQUIRE(pi::checkpoint_gate(1, hit, hit, C, cold_prov(hit), {}, {img(100, 184, 1)}).verdict == G::kNotPromptEnd);
    REQUIRE(pi::checkpoint_gate(0, hit, 3 * C + 500, C, cold_prov(hit), {}, {img(100, 184, 1)}).verdict == G::kColdFinalClass);
}

static void test_replay_class() {
    const pi::Marks m{img(2 * C + 100, 184, 1)};
    REQUIRE(pi::chunk_vision_class(m, 2 * C, 3 * C, C, false));
    REQUIRE(!pi::chunk_vision_class(m, 2 * C + 5000, 3 * C, C, false)); // a cold run never asks this
    REQUIRE(pi::chunk_vision_class(m, 2 * C + 5000, 3 * C, C, true));   // image in the reused prefix
    REQUIRE(!pi::chunk_vision_class(m, 3 * C, 4 * C, C, true));
    REQUIRE(!pi::chunk_vision_class(m, C, 2 * C, C, true));
    REQUIRE(!pi::chunk_vision_class(m, 2 * C + 5000, 2 * C + 5500, C, true)); // small-M regime untouched
    REQUIRE(!pi::chunk_vision_class({}, 0, C, C, true));
}

// ---------------------------------------------------------------------------
// Row model. A row's bytes are a function of its input (token, or image id and offset), of every
// earlier row, and of the dispatch of its chunk: dispatch class of M and, if class_matters, the
// vision class. The CED tail (last 2,541 rows) always depends on the vision class.
// ---------------------------------------------------------------------------
struct Prompt { std::vector<int32_t> tok; pi::Marks images; };

static uint64_t mix(uint64_t h, uint64_t v) { h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2); return h * 0xBF58476D1CE4E5B9ULL; }

static uint64_t row_input(const Prompt& p, int32_t i) {
    for (const auto& m : p.images) if (i >= m.start && i < m.end()) return 1000000007ULL * m.id[31] + static_cast<uint64_t>(i - m.start);
    return static_cast<uint64_t>(p.tok[static_cast<size_t>(i)]) << 32;
}
static uint64_t row_class(int32_t m, bool v, bool tail, bool class_matters) {
    return pr::dispatch_class(m, {}) * 4u + ((v && (class_matters || tail)) ? 1u : 0u);
}
// Local value of a row (its history is compared by comparing all earlier rows).
static uint64_t row_value(const Prompt& p, int32_t i, int32_t m, bool v, bool class_matters) {
    const bool tail = i >= static_cast<int32_t>(p.tok.size()) - pr::kCedExactTrapRows;
    return mix(mix(0, row_input(p, i)), row_class(m, v, tail, class_matters));
}
static std::vector<uint64_t> cold_rows(const Prompt& p, bool cm) {
    const int32_t P = static_cast<int32_t>(p.tok.size());
    std::vector<uint64_t> out(static_cast<size_t>(P));
    for (int32_t lo = 0; lo < P; lo += C) {
        const int32_t hi = std::min(P, lo + C);
        const bool v = pi::overlaps(p.images, lo, hi);
        for (int32_t i = lo; i < hi; ++i) out[static_cast<size_t>(i)] = row_value(p, i, hi - lo, v, cm);
    }
    return out;
}

struct Slot { Prompt p; std::vector<uint64_t> rows; pr::Provenance prov; };

// Encoder rows do not depend on the CED tail: compare below-cap donor rows without that bit.
static bool same_encoder_row(uint64_t donor, const Prompt& q, int32_t i, int32_t m, bool v, bool cm, const Prompt& d) {
    const bool dt = i >= static_cast<int32_t>(d.tok.size()) - pr::kCedExactTrapRows;
    // Rebuild the donor row under q's cold class with the donor's own tail flag.
    return donor == mix(mix(0, row_input(q, i)), row_class(m, v, dt, cm)) ||
           donor == mix(mix(0, row_input(q, i)), row_class(m, v, false, cm)) ||
           (!cm && dt && donor == mix(mix(0, row_input(q, i)), row_class(m, !v, dt, cm)));
}

static int g_resume = 0, g_ckpt = 0, g_cold = 0, g_forced = 0;

static Slot serve(const Prompt& q, const std::vector<Slot>& parked, bool cm) {
    const int32_t P = static_cast<int32_t>(q.tok.size());
    const std::vector<uint64_t> cold = cold_rows(q, cm);
    Slot out; out.p = q; out.rows.assign(static_cast<size_t>(P), 0u);
    int32_t start = 0, keep = 0, first = 0;
    const Slot* donor = nullptr;
    bool ckpt = false;
    for (const Slot& s : parked) {
        const int32_t dP = static_cast<int32_t>(s.p.tok.size());
        const int32_t lcp = pr::common_prefix_len(s.p.tok.data(), s.p.tok.size(), q.tok.data(), q.tok.size());
        if (lcp <= 0) continue;
        const auto cap = pi::reuse_cap(s.p.images, q.images, lcp, C, cm);
        if (lcp == dP && dP < P && cap.cap >= dP) {
            const auto g = pi::checkpoint_gate(0, dP, P, C, s.prov, {}, q.images);
            if (g.allowed() && dP > start) { donor = &s; start = keep = dP; first = g.first_chunk; ckpt = true; }
        }
        pr::Inputs in;
        in.lcp = cap.cap; in.prompt_len = P; in.donor_len = dP; in.chunk = C; in.prov = s.prov;
        const pr::Plan pl = pr::plan_best(pr::kLevelCone, in);
        if (pl.found && pl.replay_start > start) {
            donor = &s; start = pl.replay_start; keep = pl.keep_len; first = pl.first_chunk; ckpt = false;
        }
    }
    if (donor) {
        ++(ckpt ? g_ckpt : g_resume);
        for (int32_t i = 0; i < keep; ++i) {
            const int32_t lo = i / C * C, hi = std::min(P, lo + C);
            REQUIRE(same_encoder_row(donor->rows[static_cast<size_t>(i)], q, i, hi - lo,
                                     pi::overlaps(q.images, lo, hi), cm, donor->p));
            out.rows[static_cast<size_t>(i)] = cold[static_cast<size_t>(i)];
        }
        out.prov = donor->prov;
        if (ckpt) out.prov.adopt_checkpoint(start);
        else { out.prov.relaxed_end = std::min(out.prov.relaxed_end, keep); out.prov.strict_frozen = true; }
    } else {
        ++g_cold;
    }
    for (int32_t pos = start; pos < P;) {
        const int32_t m = std::min({C, P - pos, first > 0 ? first : C});
        first = 0;
        const bool v = pi::chunk_vision_class(q.images, pos, pos + m, C, start > 0);
        g_forced += v && !pi::overlaps(q.images, pos, pos + m);
        for (int32_t i = pos; i < pos + m; ++i) {
            const uint64_t val = row_value(q, i, m, v, cm);
            // Every row at or above the kept window must equal the cold run.
            if (i >= keep) { REQUIRE(val == cold[static_cast<size_t>(i)]); out.rows[static_cast<size_t>(i)] = val; }
        }
        out.prov.observe_prefill_chunk(pos, m, P, C);
        pos += m;
    }
    return out;
}

static constexpr int32_t kPad = 129264;
static void put_image(Prompt& p, int32_t at, uint8_t id) {
    const int32_t len = 184;
    p.tok.insert(p.tok.begin() + at, static_cast<size_t>(len), kPad);
    for (auto& m : p.images) if (m.start >= at) m.start += len;
    p.images.push_back(img(at, len, id));
    std::sort(p.images.begin(), p.images.end(), [](const auto& a, const auto& b) { return a.start < b.start; });
}

static void test_chain_fuzz(bool class_matters, uint32_t seed) {
    std::mt19937 rng(seed);
    g_resume = g_ckpt = g_cold = g_forced = 0;
    for (int conv = 0; conv < 40; ++conv) {
        Prompt p;
        const int32_t base = 8000 + static_cast<int32_t>(rng() % 60000u);
        for (int32_t i = 0; i < base; ++i) p.tok.push_back(static_cast<int32_t>(rng() % 120000u));
        std::vector<Slot> parked;
        for (int turn = 0; turn < 12; ++turn) {
            parked.push_back(serve(p, parked, class_matters));
            if (parked.size() > 4u) parked.erase(parked.begin());
            const uint32_t op = rng() % 6u;
            if (op == 0 && !p.images.empty()) {              // replace: same placeholders, other bytes
                p.images[rng() % p.images.size()].id[31] = static_cast<uint8_t>(1u + rng() % 250u);
            } else if (op == 1 && !p.images.empty()) {       // remove
                const size_t k = rng() % p.images.size();
                const auto m = p.images[k];
                p.tok.erase(p.tok.begin() + m.start, p.tok.begin() + m.end());
                p.images.erase(p.images.begin() + static_cast<std::ptrdiff_t>(k));
                for (auto& i : p.images) if (i.start > m.start) i.start -= m.len;
            } else {                                          // append text, often with a screenshot
                const int32_t add = 20 + static_cast<int32_t>(rng() % (rng() % 4u ? 900u : 24000u));
                for (int32_t i = 0; i < add; ++i) p.tok.push_back(static_cast<int32_t>(rng() % 120000u));
                if (op >= 3 && p.images.size() < 16u) {
                    put_image(p, static_cast<int32_t>(p.tok.size()) - static_cast<int32_t>(rng() % static_cast<uint32_t>(add)),
                              static_cast<uint8_t>(1u + rng() % 250u));
                }
            }
        }
    }
    std::printf("  chain fuzz class_matters=%d: resume=%d ckpt=%d cold=%d forced_vision_chunks=%d\n",
                class_matters ? 1 : 0, g_resume, g_ckpt, g_cold, g_forced);
    REQUIRE(g_resume > 100 && g_ckpt > 5 && g_forced > 10);
}

// The class rule must follow the ping-pong selection, GLP included: with DS41_PP_GLP=1 (default) a steered
// text chunk runs ping-pong and a vision chunk does not.
void test_class_rule_with_glp() {
    using ds41::GlpHookPoint;
    for (bool on : {false, true}) {
        for (auto hook : {GlpHookPoint::HcFoldPreEngram, GlpHookPoint::PostLayerResidual}) {
            for (bool alpha : {false, true}) { // alpha 0 steers no layer
                const bool rule = ds41::prefix_image::vision_changes_dispatch(0, 20, [&](int L) {
                    return ds41::glp::glp_layer_blocks_pingpong(alpha && L >= 1 && L <= 30, hook, on);
                });
                REQUIRE(rule == (!alpha || (on && hook == GlpHookPoint::HcFoldPreEngram)));
            }
        }
    }
}

int main() {
    test_class_rule_with_glp();
    test_image_match();
    test_reuse_cap();
    test_gate();
    test_replay_class();
    for (uint32_t s = 1; s <= 3; ++s) { test_chain_fuzz(true, s); test_chain_fuzz(false, 100u + s); }
    std::printf("test_prefix_image_host: OK\n");
    return 0;
}
