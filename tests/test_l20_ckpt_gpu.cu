// tests/test_l20_ckpt_gpu.cu: DS41_L20_CKPT against a cold prefill, byte for byte.
//
// Uses the four-rank rig of test_prefill_m_invariance_gpu.cu: all 40 layers, the production runtime,
// synthetic weights, collectives emulated inside one GPU. Needs a GB10 with about 95 GB of free memory.
//
//   test_l20_ckpt_gpu 20000:100,280 chain:20000:300,300,300 p32k:30000:280 replay:26000:280
//
// "P0:n1,n2,...": a prompt of P0 tokens is prefilled cold. For each n, a prompt of P0 + n tokens that
//    differs from it in token P0 - 1 (as a thinking chat does) resumes from the Layer-20 checkpoint, and
//    must equal its own cold prefill. "P0@back:n": it differs `back` tokens before the end instead.
// "chain:P0:n1,n2,...": every prompt continues the one before, so checkpoints are inherited.
// "p32k:": the first prompt runs through paired-32K prefill. "replay:": the first prompt is itself a
//    DS41_PREFIX_RESUME replay, whose first rows are not exact and must not be captured.
// "sliced:": the first prompt is suspended before every encoder layer (DS41_PREFILL_SLICE), and another slot
//    prefills 40 rows in each gap.
// "broken:": the decoder layers are not run on the frontier rows. The test passes only if it sees that.
// "bench:P0:n,...": wall time of the resume, of today's DS41_PREFIX_RESUME replay, of a cold prefill, and of
//    a prompt that only adds n tokens to the cached one (DS41_PREFIX_MICRO_CONT; no Layer-20 checkpoint).
//    The four ranks share one GPU and the network is emulated: compare the times only with each other.
//
// Compared on every rank: SWA rings of all 40 layers, compressed KV, index keys, pending 2:1 rows, last
// hidden state, logits, token and score. One differing byte fails the test. MINV_GLP=1 turns GLP on.
// MINV_REQUIRE_CUBLASLT=1 fails unless some recomputed row was compared with one from a cold chunk that used
// cuBLASLt.
#define MINV_RIG_ONLY
#include "test_prefill_m_invariance_gpu.cu"
#include "ds41_l20_ckpt.hpp"

namespace {

namespace l20 = ds41::l20_ckpt;
namespace pr = ds41::prefix_resume;
constexpr int C = 16384;

struct State {
    EndState es;
    std::array<ds41::runtime::SlotStateCheckpoint, 4> snap;
};

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// Prompt i has the base text up to its last `back` tokens, which are its own.
int base_token(int p) {
    uint32_t h = uint32_t(p) * 2654435761u;
    h = (h ^ (h >> 13)) * 2246822519u;
    const int col = p % 21;
    return col < 9 ? 40 + col + (p / 21) % 7 : 100 + int((h >> 12) % 26u);
}
void set_prompt(int P, int back) {
    g_tokens.resize(size_t(P));
    for (int p = 0; p < P; ++p) g_tokens[size_t(p)] = p < P - back ? base_token(p) : 200 + (p * 7 + P) % 50;
}

template <class F>
void on_ranks(F&& f) {
    std::array<std::thread, 4> th;
    for (int r = 0; r < 4; ++r) th[r] = std::thread([&, r]() { f(r); });
    for (auto& t : th) t.join();
}

// Chunks of the last prefill() that used cuBLASLt on some rank: [start, end).
std::vector<std::pair<int, int>> g_clt_chunks;
int g_vs_cublaslt = 0; // compared runs with a recomputed row whose cold chunk used it

// Prefill [at, P) of the current prompt. `first`: rows of the first chunk, 0 for a full one.
void prefill(Rig& rig, int slot, int at, int P, int first, bool forced, bool pair, EndState& es, pr::Provenance& prov) {
    const auto th = pr::with_class_min(rig.rts[0].prefix_resume_dispatch_thresholds(), pr::class_min_override_from_env());
    for (int r = 0; r < 4; ++r) es.last_logits[r].assign(size_t(rig.ws[r].head_weight().rows), 0.f);
    g_clt_chunks.clear();
    while (at < P) {
        int M = first > 0 ? first : std::min(C, P - at);
        const bool paired = pair && first == 0 && M == C && at % C == 0 && P - at >= C + ds41::paired_32k::kMinSecondChunkTokens;
        const int M2 = paired ? std::min(C, P - at - C) : 0, n = M + M2;
        rig.chunk_start = at;
        rig.chunk_rows = n;
        rig.paired_engram_mode = paired;
        std::vector<int32_t> s(size_t(n), slot), tok(s.size()), pos(s.size());
        for (int i = 0; i < n; ++i) { pos[size_t(i)] = at + i; tok[size_t(i)] = token_at(at + i); }
        on_ranks([&](int r) {
            ds41::runtime::ForwardOutput fo{};
            fo.lm_head_last_row_only = true;
            fo.skip_lm_head = at + n < P;
            if (!fo.skip_lm_head) { fo.h_local_logits_out = es.last_logits[r].data(); fo.h_local_logits_rows = 1; }
            std::string err;
            bool ok = false;
            if (paired) {
                ok = rig.rts[r].forward_tokens_paired_32k(s.data(), tok.data(), pos.data(), C, M2, nullptr, &fo, &err, uint32_t(P));
            } else {
                rig.rts[r].set_next_force_prefill_class(forced);
                ok = rig.rts[r].forward_tokens(s.data(), tok.data(), pos.data(), M, nullptr, &fo, nullptr, nullptr, &err, uint32_t(P));
            }
            CHECK_TRUE(ok, err.c_str());
            if (at + n == P) { const auto& o = fo.sampled[size_t((paired ? M2 : M) - 1)]; es.score[r] = o.best_score; es.tok[r] = o.token_id; }
        });
        if (paired) {
            CHECK_TRUE(rig.rts[0].paired_32k_diag().last_l20_disp == ds41::paired_32k::L20Disposition::kChunk1Handoff ||
                       rig.rts[0].paired_32k_diag().last_l20_disp == ds41::paired_32k::L20Disposition::kBothEarlyExit,
                       "paired-32K fell back to two chunks");
            prov.observe_prefill_chunk(at, C, P, C, th, true);
            prov.observe_prefill_chunk(at + C, M2, P, C, th, true);
        } else {
            prov.observe_prefill_chunk(at, M, P, C, th, true);
        }
        int clt = 0;
        for (auto& rt : rig.rts) clt += rt.last_prefill_diag().cublaslt_gemms;
        if (clt > 0) g_clt_chunks.push_back({at, at + n});
        rig.paired_engram_mode = false;
        at += n;
        first = 0;
        forced = false;
    }
}

void reset(Rig& rig, int slot) {
    for (auto& rt : rig.rts) {
        CHECK_TRUE(rt.kv_pool().reset_slot(slot), "reset_slot");
        rt.clear_slot_state_fault(slot);
    }
}

void save(Rig& rig, int slot, State& st) {
    capture_slot(rig, slot, st.es);
    for (int r = 0; r < 4; ++r) {
        std::string err;
        CHECK_TRUE(rig.rts[r].checkpoint_slot_state(slot, st.snap[r], &err), err.c_str());
    }
}

template <class T>
size_t diffs(const std::vector<T>& a, const std::vector<T>& b) {
    CHECK_TRUE(a.size() == b.size() && !a.empty(), "compared states have the same size");
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return n;
}

// Bytes or values that differ, over all ranks. The first line names the layers.
bool same(const State& a, const State& b, std::string* what) {
    size_t ring = 0, comp = 0, idx = 0, carry = 0, hidden = 0, logits = 0;
    std::map<int, size_t> layers;
    for (int r = 0; r < 4; ++r) {
        ring += diffs(a.es.ring[r], b.es.ring[r]);
        const size_t per_layer = size_t(ds41::kSwaWindow) * ds41::kHeadDim;
        for (size_t i = 0; i < a.es.ring[r].size(); ++i) if (a.es.ring[r][i] != b.es.ring[r][i]) ++layers[int(i / per_layer)];
        for (int s = 0; s < ds41::kNumKvSources; ++s) {
            comp += diffs(a.es.comp[r][s], b.es.comp[r][s]);
            idx += diffs(a.es.idx_k[r][s], b.es.idx_k[r][s]);
        }
        for (int s = 0; s < 3; ++s) {
            CHECK_TRUE(a.snap[r].carry_pos[s] == b.snap[r].carry_pos[s], "pending 2:1 row at the same position");
            if (a.snap[r].carry_pos[s] < 0) continue; // no pending row: its buffer has no meaning
            const auto at = [&](const std::vector<float>& v) { return v.data() + size_t(s) * ds41::kHeadDim; };
            carry += std::memcmp(at(a.snap[r].carry_ckv), at(b.snap[r].carry_ckv), ds41::kHeadDim * 4u) != 0;
            carry += std::memcmp(at(a.snap[r].carry_cscore), at(b.snap[r].carry_cscore), ds41::kHeadDim * 4u) != 0;
        }
        hidden += diffs(a.snap[r].last_hidden_bf16, b.snap[r].last_hidden_bf16);
        logits += diffs(a.es.last_logits[r], b.es.last_logits[r]);
    }
    const bool head = std::memcmp(a.es.score.data(), b.es.score.data(), sizeof(a.es.score)) == 0 && a.es.tok == b.es.tok;
    char t[256];
    std::snprintf(t, sizeof t, "ring=%zu comp=%zu idxk=%zu carry=%zu hidden=%zu logits=%zu token %d/%d", ring, comp, idx, carry, hidden, logits,
                  a.es.tok[0], b.es.tok[0]);
    *what = t;
    for (const auto& [L, n] : layers) *what += " L" + std::to_string(L) + ":" + std::to_string(n);
    return !ring && !comp && !idx && !carry && !hidden && !logits && head;
}

struct Turn { double resume_ms = 0, prefill_ms = 0; l20::Plan plan; };

// `child` continues the prompt in `donor`, sharing `lcp` tokens, as the engine does it.
Turn resume(Rig& rig, int donor, int child, int lcp, int P, EndState& es, pr::Provenance& prov, bool broken = false) {
    const auto th = pr::with_class_min(rig.rts[0].prefix_resume_dispatch_thresholds(), pr::class_min_override_from_env());
    Turn t;
    const auto meta = rig.rts[0].l20_ckpt_meta(donor);
    for (auto& rt : rig.rts) {
        const auto m = rt.l20_ckpt_meta(donor);
        CHECK_TRUE(m.size() == meta.size() && std::equal(m.begin(), m.end(), meta.begin(), [](const auto& x, const auto& y) {
            return x.c == y.c && x.frontier_lo == y.frontier_lo; }), "all ranks have the same checkpoints");
    }
    t.plan = l20::plan(meta, lcp, P, C, prov, th);
    if (!t.plan.found) {
        std::fprintf(stderr, "no plan: donor boundaries:");
        for (const auto& b : meta) std::fprintf(stderr, " %d(from %d)", b.c, b.frontier_lo);
        std::fprintf(stderr, ", lcp=%d P=%d\n", lcp, P);
        CHECK_TRUE(false, "a Layer-20 checkpoint fits this prompt");
    }
    reset(rig, child);
    const int c = t.plan.boundary;
    const auto t0 = std::chrono::steady_clock::now();
    on_ranks([&](int r) {
        std::string err;
        auto& rt = rig.rts[r];
        CHECK_TRUE(rt.kv_pool().share_prefix_pages(child, donor, c), "share_prefix_pages");
        CHECK_TRUE(rt.prepare_l20_resume(child, donor, c, P, &err), err.c_str());
        if (!broken) CHECK_TRUE(rt.run_l20_resume(child, &err), err.c_str());
    });
    t.resume_ms = ms_since(t0);
    prov.adopt_checkpoint(c);
    const auto t1 = std::chrono::steady_clock::now();
    prefill(rig, child, c, P, t.plan.gate.first_chunk, t.plan.gate.force_prefill_class, false, es, prov);
    t.prefill_ms = ms_since(t1);
    return t;
}

// Today's path for such a prompt.
double replay(Rig& rig, int donor, int child, int lcp, int donor_len, int P, EndState& es, pr::Provenance prov, int* rows) {
    pr::Inputs in{};
    in.lcp = lcp; in.prompt_len = P; in.donor_len = donor_len; in.chunk = C; in.prov = prov;
    in.disp = pr::with_class_min(rig.rts[0].prefix_resume_dispatch_thresholds(), pr::class_min_override_from_env());
    const auto p = pr::plan_best(pr::kLevelCone, in);
    *rows = p.found ? p.replay_rows() : P;
    reset(rig, child);
    const auto t0 = std::chrono::steady_clock::now();
    if (p.found) {
        on_ranks([&](int r) {
            std::string err;
            CHECK_TRUE(rig.rts[r].kv_pool().share_prefix_pages(child, donor, p.keep_len), "share_prefix_pages");
            CHECK_TRUE(rig.rts[r].arm_prefix_resume(child, p.replay_start, p.keep_len, &err), err.c_str());
        });
    }
    prefill(rig, child, p.found ? p.replay_start : 0, P, p.found ? p.first_chunk : 0, false, false, es, prov);
    return ms_since(t0);
}

// The four rank threads meet here; the last one runs `last`.
struct Gate {
    std::mutex m;
    std::condition_variable cv;
    int n = 0;
    uint64_t round = 0;
    template <class F>
    void meet(F&& last) {
        std::unique_lock<std::mutex> l(m);
        const uint64_t mine = round;
        if (++n == 4) { last(); n = 0; ++round; cv.notify_all(); } else cv.wait(l, [&] { return round != mine; });
    }
};
void prefill_sliced(Rig& rig, int slot, int P, int other_slot, EndState& es, pr::Provenance& prov) {
    static const uint32_t cuts = ds41::prefill_slice::kCutMaskAll;
    constexpr int kRows = 40, kOtherPrompt = 2200;
    Gate gate;
    std::array<int, 4> at{};
    int start = 0, rows = 0;
    for (int k = 0; k < 4; ++k) {
        rig.rts[k].set_prefill_slice(&cuts, [&, k](int) {
            const int from = at[k];
            gate.meet([&] { start = rig.chunk_start; rows = rig.chunk_rows; rig.chunk_start = from; rig.chunk_rows = kRows; });
            std::vector<int32_t> s(size_t(kRows), other_slot), tok(s.size()), pos(s.size());
            for (int i = 0; i < kRows; ++i) { pos[size_t(i)] = from + i; tok[size_t(i)] = token_at(from + i); }
            ds41::runtime::ForwardOutput fo{};
            fo.skip_lm_head = true;
            std::string err;
            CHECK_TRUE(rig.rts[k].forward_tokens(s.data(), tok.data(), pos.data(), kRows, nullptr, &fo, nullptr, nullptr, &err, uint32_t(kOtherPrompt)), err.c_str());
            at[k] += kRows;
            gate.meet([&] { rig.chunk_start = start; rig.chunk_rows = rows; });
            return true;
        });
    }
    prefill(rig, slot, 0, P, 0, false, false, es, prov);
    for (auto& rt : rig.rts) rt.set_prefill_slice(nullptr, nullptr);
    CHECK_TRUE(at[0] >= 10 * kRows && at[0] <= kOtherPrompt, "suspended in every chunk");
    std::printf("suspended %d times\n", at[0] / kRows);
}

// A prompt that only adds to the donor's: DS41_PREFIX_MICRO_CONT or a longer checkpoint continuation.
double append(Rig& rig, const State& end, int donor, int child, int from, int P, EndState& es, pr::Provenance prov) {
    const auto th = pr::with_class_min(rig.rts[0].prefix_resume_dispatch_thresholds(), pr::class_min_override_from_env());
    const auto g = pr::checkpoint_gate(0, from, P, C, prov, th, true);
    if (!g.allowed()) return 1e30;
    reset(rig, child);
    const auto t0 = std::chrono::steady_clock::now();
    on_ranks([&](int r) {
        std::string err;
        CHECK_TRUE(rig.rts[r].kv_pool().clone_prefix_pages(child, donor, from, end.snap[r].comp_len.data()), "clone_prefix_pages");
        CHECK_TRUE(rig.rts[r].restore_slot_state(child, end.snap[r], &err), err.c_str());
    });
    prefill(rig, child, from, P, g.first_chunk, g.force_prefill_class, false, es, prov);
    return ms_since(t0);
}

struct Spec { std::string mode; int P0 = 0, back = 1; std::vector<int> adds; };
Spec parse(const char* a) {
    Spec s;
    std::string t = a;
    for (const char* m : {"chain:", "p32k:", "replay:", "bench:", "broken:", "sliced:"}) {
        if (t.rfind(m, 0) == 0) { s.mode = std::string(m, std::strlen(m) - 1); t = t.substr(std::strlen(m)); }
    }
    const size_t colon = t.find(':'), at = t.find('@');
    CHECK_TRUE(colon != std::string::npos, "usage: [mode:]P0[@back]:n1,n2,...");
    s.P0 = std::atoi(t.c_str());
    if (at < colon) s.back = std::atoi(t.c_str() + at + 1);
    for (size_t p = colon + 1; p < t.size();) {
        s.adds.push_back(std::atoi(t.c_str() + p));
        const size_t n = t.find(',', p);
        p = n == std::string::npos ? t.size() : n + 1;
    }
    CHECK_TRUE(s.P0 > 256 && s.back >= 1 && !s.adds.empty(), "bad argument");
    return s;
}

int run(Rig& rig, const Spec& s) {
    int bad = 0;
    pr::Provenance donor_prov;
    State scratch;
    set_prompt(s.P0, s.back);
    reset(rig, 0); reset(rig, 1); reset(rig, 2);
    if (s.mode == "replay") { // slot 1 is prefilled cold, slot 0 replays most of it
        pr::Provenance p1;
        prefill(rig, 1, 0, s.P0, 0, false, false, scratch.es, p1);
        int rows = 0;
        EndState e0;
        (void)replay(rig, 1, 0, s.P0 - 700, s.P0, s.P0, e0, p1, &rows);
        CHECK_TRUE(rows < s.P0, "the first prompt must be a replay");
        donor_prov = p1;
        reset(rig, 1); // drops what slot 1 captured
    } else if (s.mode == "sliced") {
        prefill_sliced(rig, 0, s.P0, 2, scratch.es, donor_prov);
    } else {
        prefill(rig, 0, 0, s.P0, 0, false, s.mode == "p32k", scratch.es, donor_prov);
    }
    const auto& store = rig.rts[0].l20_ckpt_store();
    std::printf("%s P0=%d:", s.mode.empty() ? "single" : s.mode.c_str(), s.P0);
    for (const auto& b : rig.rts[0].l20_ckpt_meta(0)) std::printf(" boundary %d (rows from %d)", b.c, b.frontier_lo);
    std::printf(", %.1f MiB in use on every rank\n", double(store.used()) / (1 << 20));

    State end; // slot 0 at its prompt end, only for the benchmark
    if (s.mode == "bench") save(rig, 0, end);
    int donor = 0, P = s.P0;
    pr::Provenance prov = donor_prov;
    for (const int n : s.adds) {
        const bool chain = s.mode == "chain";
        const int from_P = P, lcp = from_P - s.back;
        const int next = from_P + n, child = donor == 0 ? 1 : 0;
        set_prompt(next, s.back);
        // The new prompt keeps the base text past `lcp`, where the old one had its own tokens.
        State got, cold;
        pr::Provenance pv = prov;
        const bool broken = s.mode == "broken";
        const Turn t = resume(rig, donor, child, lcp, next, got.es, pv, broken);
        if (s.mode == "bench") {
            Turn best = t;
            double rep = 1e30, cold_ms = 1e30, app = 1e30;
            int rows = 0;
            for (int i = 0; i < 3; ++i) {
                EndState e;
                pr::Provenance q = prov;
                const Turn u = resume(rig, donor, child, lcp, next, e, q);
                if (u.resume_ms + u.prefill_ms < best.resume_ms + best.prefill_ms) best = u;
                rep = std::min(rep, replay(rig, donor, child, lcp, from_P, next, e, prov, &rows));
                app = std::min(app, append(rig, end, donor, child, from_P, next, e, prov));
            }
            if (next <= 40000) {
                reset(rig, 2);
                EndState e;
                pr::Provenance q;
                const auto t0 = std::chrono::steady_clock::now();
                prefill(rig, 2, 0, next, 0, false, false, e, q);
                cold_ms = ms_since(t0);
            }
            const double l = best.resume_ms + best.prefill_ms;
            std::printf("BENCH P0=%d +%d: l20 %.1f ms (restore + %d decoder rows %.1f, %d new rows %.1f) | replay of %d rows %.1f ms | %.2fx",
                        from_P, n, l, t.plan.frontier_rows(), best.resume_ms, t.plan.new_rows(), best.prefill_ms, rows, rep, rep / l);
            if (app < 1e29) std::printf(" | append only %.1f ms", app);
            if (cold_ms < 1e29) std::printf(" | cold %.1f ms", cold_ms);
            std::printf("\n");
            std::fflush(stdout);
            continue;
        }
        save(rig, child, got);
        pr::Provenance pc;
        reset(rig, 2);
        prefill(rig, 2, 0, next, 0, false, false, cold.es, pc);
        save(rig, 2, cold);
        const bool clt = std::any_of(g_clt_chunks.begin(), g_clt_chunks.end(), [&](const auto& k) { return k.second > t.plan.frontier_from; });
        g_vs_cublaslt += clt && !broken;
        std::string what;
        const bool ok = same(got, cold, &what);
        bad += ok == broken;
        std::printf("  %s +%d back=%d: boundary %d, %d decoder rows, %d new rows (first chunk %d%s)%s: %s\n", ok ? "SAME" : (broken ? "DIFF (expected)" : "DIFF"), n, s.back,
                    t.plan.boundary, t.plan.frontier_rows(), t.plan.new_rows(), t.plan.gate.first_chunk,
                    t.plan.gate.force_prefill_class ? " forced" : "", clt ? ", cold rows with cuBLASLt" : "", what.c_str());
        std::fflush(stdout);
        if (chain) { donor = child; P = next; prov = pv; }
    }
    return bad;
}

} // namespace

int main(int argc, char** argv) {
    setenv("DS41_BATCH_INVARIANT_EXACT", "1", 1);
    setenv("DS41_SKIP_BOOT_SHA256", "1", 0);
    setenv("DS41_L20_CKPT", "1", 1);
    setenv("DS41_L20_CKPT_MIB", "256", 0);
    if (argc < 2) { std::fprintf(stderr, "usage: %s [mode:]P0[@back]:n1,n2,... ...\n", argv[0]); return 2; }
    std::vector<Spec> specs;
    size_t longest = 0;
    for (int a = 1; a < argc; ++a) {
        specs.push_back(parse(argv[a]));
        size_t P = size_t(specs.back().P0);
        for (int n : specs.back().adds) P += size_t(n);
        longest = std::max(longest, P);
        if (specs.back().mode == "p32k") {
            setenv("DS41_PREFILL_CQSP64_ALL_CHUNKS", "1", 0);
            setenv("DS41_PREFILL_PAIRED_32K_W1W3", "1", 0);
        }
    }
    g_rig_slots = 3;
    Rig rig(int((longest / 64 + 2) * 64 * 3));
    for (auto& rt : rig.rts) CHECK_TRUE(rt.l20_ckpt_active() && rt.l20_ckpt_startup_tag() == rig.rts[0].l20_ckpt_startup_tag(), "DS41_L20_CKPT=1 is active");
    int bad = 0;
    for (const auto& s : specs) bad += run(rig, s);
    const char* need = std::getenv("MINV_REQUIRE_CUBLASLT");
    if (need && std::atoi(need) != 0) {
        std::printf("%d runs compared with cold rows that used cuBLASLt\n", g_vs_cublaslt);
        if (g_vs_cublaslt == 0) { std::printf("FAILED: no such run, is the library missing?\n"); return 1; }
    }
    std::printf("%s\n", bad ? "FAILED: a Layer-20 resume differs from a cold prefill" : "PASSED");
    return bad ? 1 : 0;
}
