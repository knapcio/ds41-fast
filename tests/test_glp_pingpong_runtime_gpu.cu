// tests/test_glp_pingpong_runtime_gpu.cu: GLP `hc_fold_pre_engram` through the real prefill path.
//
// Uses the four-rank rig of test_prefill_m_invariance_gpu.cu (all 40 layers, production runtime,
// host-emulated collectives and Engram rows) and compares the slot state after a prefill: SWA rings
// of all layers, every compressed KV and index entry, the sampled token and its score.
//
//   1. alpha 0 == no GLP, through ping-pong.
//   2. GLP on (layers 1-30): ping-pong is the path taken, steering has an effect, a cold prefill
//      repeats, and resumed and continued prompts (chunks of the full-chunk class) equal the cold one.
//   3. Reported only: ping-pong against single-batch prefill, with and without GLP. They round
//      differently by design; the size of the GLP difference should match the one without GLP.
//
//   4. DS41_PREFILL_SLICE: the same prompts suspended before every encoder layer, with every dead
//      buffer overwritten and the live state checksummed at each cut (DS41_PREFILL_SLICE_TEST=3).
//      Covers the GLP state that lives across a layer boundary in ping-pong.
//
// GLPPP_ALPHA sets the alpha (default 1). MINV_PACK and MINV_TOKENS as in the base test.
#define MINV_RIG_ONLY
#include "test_prefill_m_invariance_gpu.cu"

namespace {

ds41::GlpFile synthetic_glp(float alpha, ds41::GlpHookPoint hook) {
    ds41::GlpFile g;
    g.enabled = true;
    g.effective_alpha = g.file_alpha = alpha;
    g.hook_point = hook;
    g.cache_namespace_id = 1;
    for (int L = 1; L <= 30; ++L) {
        ds41::GlpLayerDirection d;
        d.layer_index = L;
        d.direction.resize(ds41::kHiddenSize);
        double n = 0;
        for (int i = 0; i < ds41::kHiddenSize; ++i) {
            uint32_t h = (uint32_t(i) + 7919u * uint32_t(L)) * 2654435761u;
            h = (h ^ (h >> 15)) * 2246822519u;
            h ^= h >> 13;
            d.direction[i] = float(int(h >> 16) - 32768) / 32768.f;
            n += double(d.direction[i]) * d.direction[i];
        }
        for (float& v : d.direction) v = float(v / std::sqrt(n));
        g.layers.push_back(std::move(d));
    }
    return g;
}

void set_glp(Rig& rig, const ds41::GlpFile* g) {
    for (auto& rt : rig.rts) {
        std::string err;
        if (g) CHECK_TRUE(rt.set_glp(*g, &err), err.c_str());
        else rt.clear_glp();
    }
}

struct Diff { size_t ring = 0, comp = 0; bool head = true; bool same() const { return !ring && !comp && head; } };
Diff diff(const EndState& a, const EndState& b) {
    Diff d;
    for (int r = 0; r < 4; ++r) {
        CHECK_TRUE(a.ring[r].size() == b.ring[r].size(), "ring size");
        for (size_t i = 0; i < a.ring[r].size(); ++i) d.ring += a.ring[r][i] != b.ring[r][i];
        for (int s = 0; s < ds41::kNumKvSources; ++s) {
            const auto &x = a.comp[r][s], &y = b.comp[r][s];
            CHECK_TRUE(x.size() == y.size(), "compressed length");
            bool bytes = true;
            for (size_t e = 0; e < x.size(); e += 288) d.comp += !same_entry(&x[e], &y[e], &bytes);
        }
    }
    d.head = a.tok == b.tok && a.score == b.score;
    return d;
}

int failures = 0;
void report(const char* what, const Diff& d, const EndState& a, const EndState& b, int expect /* 1 same, 0 differ, -1 report */) {
    const bool ok = expect < 0 || d.same() == (expect == 1);
    failures += !ok;
    std::printf("%-4s %-52s ring %zu  kv entries %zu  token %d/%d  score %.9g/%.9g\n",
                expect < 0 ? "info" : ok ? "ok" : "FAIL", what, d.ring, d.comp, a.tok[0], b.tok[0], a.score[0], b.score[0]);
    std::fflush(stdout);
}
EndState run(Rig& rig, std::vector<int> ends, const char* what) {
    std::string diag;
    EndState e = run_turns(rig, ends, &diag);
    std::printf("     %s:%s\n", what, diag.c_str());
    return e;
}
void require_path(Rig& rig, bool pingpong, const char* what) {
    for (auto& rt : rig.rts) if ((rt.last_prefill_diag().pp_mode != 0) != pingpong) {
        std::printf("FAIL %s: wrong prefill path\n", what);
        ++failures;
        return;
    }
}

// Like run(), with the chunk suspended before every encoder layer it can be suspended at.
EndState run_sliced(Rig& rig, int P, const char* what) {
    static const uint32_t cuts = ds41::prefill_slice::kCutMaskAll;
    std::array<int, 4> yields{};
    for (int r = 0; r < 4; ++r) {
        rig.rts[r].set_prefill_slice(&cuts, [&yields, r](int) { ++yields[r]; return true; });
    }
    EndState e = run(rig, {P}, what);
    for (auto& rt : rig.rts) rt.set_prefill_slice(nullptr, nullptr);
    std::printf("     %d suspensions per rank\n", yields[0]);
    const bool equal = yields[0] > 0 && yields[0] == yields[1] && yields[0] == yields[2] && yields[0] == yields[3];
    if (!equal) { std::printf("FAIL %s: not suspended, or ranks disagree\n", what); ++failures; }
    return e;
}

} // namespace

int main(int argc, char** argv) {
    setenv("DS41_BATCH_INVARIANT_EXACT", "1", 0);
    setenv("DS41_SKIP_BOOT_SHA256", "1", 0);
    setenv("DS41_PREFILL_SLICE_TEST", "3", 1); // only acts at a cut
    setenv("DS41_PP_GLP", "1", 1);             // off by default
    if (const char* f = std::getenv("MINV_TOKENS")) {
        std::ifstream in(f, std::ios::binary | std::ios::ate);
        CHECK_TRUE(in.good(), "MINV_TOKENS");
        g_tokens.resize(size_t(in.tellg()) / 4);
        in.seekg(0);
        in.read(reinterpret_cast<char*>(g_tokens.data()), std::streamsize(g_tokens.size() * 4));
    }
    const char* ae = std::getenv("GLPPP_ALPHA");
    const float alpha = ae ? float(std::atof(ae)) : 1.0f;
    const int P = argc > 1 ? std::atoi(argv[1]) : 30242; // 16,384 + 13,858
    Rig rig(65536);
    const auto hc = ds41::GlpHookPoint::HcFoldPreEngram;
    const ds41::GlpFile on = synthetic_glp(alpha, hc), zero = synthetic_glp(0.0f, hc);

    set_glp(rig, nullptr);
    const EndState stock = run(rig, {P}, "no GLP");
    require_path(rig, true, "no GLP");
    set_glp(rig, &zero);
    const EndState a0 = run(rig, {P}, "alpha 0");
    require_path(rig, true, "alpha 0");
    report("alpha 0 vs no GLP", diff(stock, a0), stock, a0, 1);
    const EndState stock_cut = run_sliced(rig, P, "no GLP, sliced");
    require_path(rig, true, "no GLP, sliced");
    report("sliced vs whole, no GLP", diff(stock, stock_cut), stock, stock_cut, 1);

    set_glp(rig, &on);
    const EndState cold = run(rig, {P}, "GLP cold");
    require_path(rig, true, "GLP");
    report("GLP vs no GLP (steering must act)", diff(stock, cold), stock, cold, 0);
    const EndState again = run(rig, {P}, "GLP cold repeat");
    report("GLP cold repeat", diff(cold, again), cold, again, 1);
    const EndState cut = run_sliced(rig, P, "GLP, sliced");
    require_path(rig, true, "GLP, sliced");
    report("sliced vs whole, GLP ping-pong", diff(cold, cut), cold, cut, 1);
    // Chunks below all have at least kKernelClassMinRows rows.
    const int mid = P - 6146, tail = P - 4096; // continuation in Mode 1; smallest admitted chunk
    for (const auto& ends : {std::vector<int>{mid, P}, std::vector<int>{tail, P}, std::vector<int>{mid, -(mid / 128 * 128 - 3200), P},
                             std::vector<int>{tail, -(tail / 128 * 128 - 4096), P}}) {
        const EndState t = run(rig, ends, "GLP turns");
        require_path(rig, true, "GLP turns");
        report(ends.size() == 3 ? "GLP resume vs cold" : "GLP continuation vs cold", diff(cold, t), cold, t, 1);
    }

    setenv("DS41_PREFILL_PINGPONG", "0", 1);
    const EndState sb = run(rig, {P}, "GLP single-batch");
    require_path(rig, false, "GLP single-batch");
    report("GLP ping-pong vs single-batch", diff(cold, sb), cold, sb, -1);
    const EndState sb_cut = run_sliced(rig, P, "GLP single-batch, sliced");
    report("sliced vs whole, GLP single-batch", diff(sb, sb_cut), sb, sb_cut, 1);
    set_glp(rig, nullptr);
    const EndState sb0 = run(rig, {P}, "no GLP single-batch");
    report("no GLP ping-pong vs single-batch", diff(stock, sb0), stock, sb0, -1);
    unsetenv("DS41_PREFILL_PINGPONG");

    const ds41::GlpFile post = synthetic_glp(alpha, ds41::GlpHookPoint::PostLayerResidual);
    set_glp(rig, &post);
    (void)run(rig, {P}, "residual_stream_post_layer");
    require_path(rig, false, "residual_stream_post_layer");

    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
