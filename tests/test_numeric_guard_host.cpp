// Numerical quarantine: the fault score, its path through every host-side argmax reduction, and
// the "no exact draw left" flags of the fork verifiers.
#include "c1_pipeline_cases.hpp"
#include "ds41_decode_stage_telemetry.hpp"
#include "ds41_numeric_guard.hpp"
#include "ds41_ot_fork_exact.hpp"

#include <cstdio>
#include <limits>

#undef NDEBUG
#include <cassert>

using namespace ds41;
using numeric_guard::score_faulted;

struct Cand { double score; int32_t token_id; int32_t pad; };

static void test_scores() {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (double s : {inf, -inf, nan, -1e300, numeric_guard::fault_score()}) assert(score_faulted(s));
    // Every reachable healthy score: FP32 logit / T + Gumbel, down to the smallest positive T.
    const double tiny_t = std::numeric_limits<float>::denorm_min();
    for (double s : {0.0, -40.0, 3.4e38, -3.4e38, 3.4e38 / tiny_t, -3.4e38 / tiny_t}) assert(!score_faulted(s));

    const float finf = std::numeric_limits<float>::infinity();
    for (float n : {finf, -finf, std::numeric_limits<float>::quiet_NaN(), 0.0f, std::nextafterf(0.0f, 1.0f)})
        assert(!numeric_guard::row_norm_ok(n));
    for (float n : {1e-3f, 71.5f, 1e30f}) assert(numeric_guard::row_norm_ok(n));
}

// The 2-hop hypercube / full exchange comparison used by every host reduction.
static Cand pick(Cand a, Cand b) {
    return (b.score > a.score || (b.score == a.score && b.token_id < a.token_id)) ? b : a;
}

static void test_reductions() {
    const double f = numeric_guard::fault_score();
    for (unsigned mask = 0; mask < 16; ++mask) {
        Cand g[4];
        for (int r = 0; r < 4; ++r) g[r] = {(mask >> r & 1) ? f : 10.0 - r, 100 * r + 7, 0};
        for (int self = 0; self < 4; ++self) {
            const Cand w = p36a::prompt_winner(g, self);
            assert(score_faulted(w.score) == (mask != 0));
            if (!mask) assert(w.token_id == 7);
            Cand c = g[self];
            for (int r = 0; r < 4; ++r) if (r != self) c = pick(c, g[r]);
            assert(score_faulted(c.score) == (mask != 0) && c.token_id == w.token_id);
        }
    }
}

// The C1 packet forwards the score of every row, so the host can reject a consumed one.
static void test_c1_packet() {
    c1_pipe::Plan p{};
    p.slot = 0; p.base = 100; p.remaining = 9; p.rows = p.primary = p.span = 4;
    const int in[4] = {1, 2, 3, 4};
    for (int i = 0; i < 4; ++i) p.input[i] = in[i];
    Cand w[4] = {{1.0, 2, 0}, {numeric_guard::fault_score(), 3, 0}, {1.0, 99, 0}, {1.0, 5, 0}};
    const auto r = c1_pipe::verify(p, w);
    assert(r.accepted_primary == 2);
    int bad = -1;
    for (int j = 0; j <= r.accepted_primary; ++j) if (score_faulted(r.scores[j])) bad = j;
    assert(bad == 1);
    w[1].score = 1.0; w[3].score = numeric_guard::fault_score(); // row 3 is never consumed
    const auto q = c1_pipe::verify(p, w);
    for (int j = 0; j <= q.accepted_primary; ++j) assert(!score_faulted(q.scores[j]));
}

// g over-covers the residual, so a rejected sibling leaves nothing to draw from. With exact
// arithmetic that has probability 0; the token must be flagged, not published.
static void test_sparse_fork_residual_lost() {
    ot_fork::SparseForkSupport sup;
    sup.num_L = 2; sup.fork_depth = 1; sup.primary_tok = 50; sup.num_sibs = 1;
    sup.sib_tok[0] = 10; sup.sib_idx_in_L[0] = 0;
    sup.tok_L[0] = 10; sup.tok_L[1] = 11;
    sup.g_prob[0][0] = 1.0; sup.g_prob[0][1] = 0.5;
    ot_fork::MergedSparseForkR2State m;
    m.r1_in[0] = m.r1_in[1] = 0.5; m.s_total = 1.0; m.valid = 1;
    const int32_t bonus[2] = {77, -1};
    int lost = 0, taken = 0;
    for (uint64_t seed = 0; seed < 400; ++seed) {
        const auto d = ot_fork::resolve_sparse_ot_fork_r2_f64(1, 60, bonus, sup, m, seed, 5);
        if (d.took_sib_idx == 0) { ++taken; assert(!d.residual_lost()); }
        else { ++lost; assert(d.residual_lost() && d.needs_fallback == 0); }
    }
    assert(lost > 100 && taken > 100);
    // Nothing was rejected yet: the primary residual winner is the exact draw.
    m.r1_in[0] = m.r1_in[1] = 0.0;
    assert(!ot_fork::resolve_sparse_ot_fork_r2_f64(1, 60, bonus, sup, m, 1, 5).residual_lost());
    // A proper residual outside L stays exact after a rejection.
    m.r1_in[0] = m.r1_in[1] = 0.25; m.s_out = 0.5; m.out_tok = 900; m.out_score = -0.3;
    for (uint64_t seed = 0; seed < 100; ++seed)
        assert(!ot_fork::resolve_sparse_ot_fork_r2_f64(1, 60, bonus, sup, m, seed, 5).residual_lost());
}

int main() {
    test_scores();
    test_reductions();
    test_c1_packet();
    test_sparse_fork_residual_lost();
    std::puts("numeric guard host: OK");
}
