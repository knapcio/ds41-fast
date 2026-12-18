// tests/test_quarantine_poison_gpu.cu: no numerical-fault check may read a row that this forward did not write.
//
// Uses the four-rank rig of test_prefill_m_invariance_gpu.cu: all 40 layers, the production runtime,
// host-emulated collectives. The runtime is built with -DDS41_TEST_POISON, which fills every buffer a
// fault check reads with NaN before each forward, and the latent buffers again before each KV write.
//
// Every scenario runs
//   1. clean,
//   2. poisoned: same tokens, scores and slot state as the clean run, and no report of any check;
//   3. poisoned with one NaN row at a chosen (slot, position, layer): that slot is marked, no other slot
//      is, its sample is a fault on all ranks, and the other requests keep their tokens and scores;
//   4. poisoned again: no fault is left over.
//
// Scenarios: ping-pong and single-batch prefill, odd chunk ends and starts, small chunks, prefix resume
// on shared pages, grouped prompts (sharded and not, odd starts), encoder row drop, GLP, a prefill
// suspended between layers with decode of another request in the gaps, and decode batches of several
// requests with and without a speculative snapshot.
// Not covered here (see docs/running.md): captured decode graphs, forks, the drafter and images.
#define MINV_RIG_ONLY
#include "test_prefill_m_invariance_gpu.cu"

namespace {

struct Row { int slot, pos; };
struct Inject { int layer, slot, pos; };
struct Sample { int rank, slot, pos, tok; double score; bool fault; };
struct Result {
    std::vector<Sample> samples;
    std::map<int, std::array<std::array<uint64_t, 3>, 4>> state; // slot -> rank -> digest
    std::array<uint64_t, 4> marked{};                             // rank -> slots marked as faulted
    int hits = 0, head = 0, router = 0;
};

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
    std::fflush(stdout);
}

struct Run {
    Rig& rig;
    Result res;
    std::map<int, bool> finished; // slot -> its last chunk is done

    explicit Run(Rig& r, bool poison, const Inject* inj) : rig(r) {
        for (auto& rt : rig.rts) {
            auto& kv = rt.kv_pool();
            for (int s = 0; s < g_rig_slots; ++s) {
                CHECK_TRUE(kv.reset_slot(s), "reset_slot");
                rt.clear_slot_state_fault(s);
            }
            CHECK_CUDA(cudaMemset(kv.d_win_ring(), 0, size_t(g_rig_slots) * kv.num_layers() * ds41::kSwaWindow * ds41::kHeadDim * 2));
            rt.test_poison = {};
            rt.test_poison.on = poison;
            if (inj) { rt.test_poison.layer = inj->layer; rt.test_poison.slot = inj->slot; rt.test_poison.pos = inj->pos; }
        }
        rig.comm.reset_counters();
    }

    static void one_rank(Rig& rig, int r, const std::vector<Row>& rows, uint32_t prompt_len, bool last, bool tails, bool skip,
                         std::vector<Sample>* out) {
        const int M = int(rows.size());
        std::vector<int32_t> s(M), tok(M), pos(M);
        for (int i = 0; i < M; ++i) { s[i] = rows[i].slot; pos[i] = rows[i].pos; tok[i] = token_at(rows[i].pos + 1000 * rows[i].slot); }
        ds41::runtime::ForwardOutput fo{};
        fo.lm_head_last_row_only = last;
        fo.lm_head_slice_tails_only = tails;
        fo.skip_lm_head = skip;
        std::string err;
        CHECK_TRUE(rig.rts[r].forward_tokens(s.data(), tok.data(), pos.data(), M, nullptr, &fo, nullptr, nullptr, &err, prompt_len), err.c_str());
        if (skip) return;
        for (int i = 0; i < M; ++i) {
            if (last ? i != M - 1 : (tails && i != M - 1 && rows[i + 1].slot == rows[i].slot)) continue;
            out->push_back({r, rows[i].slot, rows[i].pos, fo.sampled[i].token_id, fo.sampled[i].best_score, fo.sampled[i].faulted()});
        }
    }
    void all_ranks(const std::function<void(int)>& f) {
        std::array<std::thread, 4> th;
        for (int r = 0; r < 4; ++r) th[r] = std::thread([&, r]() { f(r); });
        for (auto& t : th) t.join();
    }
    // One chunk per entry {slot, from, to, is the prompt's last chunk}.
    struct Part { int slot, from, to; bool final; };
    void prefill(const std::vector<Part>& parts) {
        std::vector<Row> rows;
        bool any_final = false;
        uint32_t len = 0;
        for (const auto& p : parts) {
            for (int i = p.from; i < p.to; ++i) rows.push_back({p.slot, i});
            any_final |= p.final;
            len = std::max(len, uint32_t(p.final ? p.to : p.to + 1));
            finished[p.slot] = p.final;
        }
        rig.chunk_start = parts[0].from;
        rig.chunk_rows = int(rows.size());
        std::array<std::vector<Sample>, 4> got;
        all_ranks([&](int r) { one_rank(rig, r, rows, len, parts.size() == 1, parts.size() > 1, !any_final, &got[r]); });
        for (auto& g : got) for (auto& x : g) if (finished[x.slot]) res.samples.push_back(x); // other tails have no meaning
    }
    void decode(const std::vector<Row>& rows) {
        rig.chunk_rows = int(rows.size());
        std::array<std::vector<Sample>, 4> got;
        all_ranks([&](int r) { one_rank(rig, r, rows, 0, false, false, false, &got[r]); });
        for (auto& g : got) res.samples.insert(res.samples.end(), g.begin(), g.end());
    }
    Result finish() {
        for (int r = 0; r < 4; ++r) {
            auto& rt = rig.rts[r];
            CHECK_CUDA(cudaDeviceSynchronize());
            rt.log_new_faults();
            for (int s = 0; s < g_rig_slots; ++s) if (rt.slot_state_faulted(s)) res.marked[r] |= 1ull << s;
            res.hits += rt.test_poison.hits;
            res.head += rt.test_poison.head_reports;
            res.router += rt.test_poison.router_reports;
            for (const auto& [slot, fin] : finished) {
                std::string err;
                CHECK_TRUE(rt.slot_state_digest(slot, fin, res.state[slot][r].data(), &err), err.c_str());
            }
            rt.test_poison = {};
        }
        return std::move(res);
    }
};

using Scenario = std::function<void(Run&)>;

bool same_samples(const Result& a, const Result& b, int skip_slot) {
    if (a.samples.size() != b.samples.size()) return false;
    for (size_t i = 0; i < a.samples.size(); ++i) {
        const auto &x = a.samples[i], &y = b.samples[i];
        if (x.slot != skip_slot && (x.slot != y.slot || x.pos != y.pos || x.tok != y.tok || x.score != y.score)) return false;
    }
    return true;
}

void healthy(const std::string& name, const Result& clean, const Result& p) {
    for (int r = 0; r < 4; ++r) expect(p.marked[r] == 0, name + ": rank " + std::to_string(r) + " marked a healthy slot");
    expect(p.head == 0, name + ": the head reported an unwritten row");
    expect(p.router == 0, name + ": the router reported an unwritten row");
    for (const auto& x : p.samples) expect(!x.fault, name + ": healthy sample is a fault, slot " + std::to_string(x.slot));
    expect(same_samples(clean, p, -1), name + ": tokens or scores changed");
    expect(clean.state == p.state, name + ": slot state changed");
}

void scenario(Rig& rig, const std::string& name, const Scenario& f, const std::vector<Inject>& injections) {
    const int before = failures;
    auto run = [&](bool poison, const Inject* inj) { Run r(rig, poison, inj); f(r); return r.finish(); };
    const Result clean = run(false, nullptr);
    healthy(name + " (clean)", clean, clean);
    healthy(name + " (poisoned)", clean, run(true, nullptr));
    for (const auto& inj : injections) {
        const std::string what = name + " (NaN at layer " + std::to_string(inj.layer) + " slot " + std::to_string(inj.slot) +
                                 " pos " + std::to_string(inj.pos) + ")";
        const Result x = run(true, &inj);
        uint64_t any = 0;
        for (uint64_t m : x.marked) any |= m;
        expect(x.hits > 0, what + ": the row was not written by any rank");
        expect(any == 1ull << inj.slot, what + ": marked slots " + std::to_string(any));
        int sampled = 0;
        for (const auto& s : x.samples) {
            if (s.slot != inj.slot) { expect(!s.fault, what + ": slot " + std::to_string(s.slot) + " got the blame"); continue; }
            // Samples of a decode step check the row itself, not the slot's prefill state.
            if (s.pos >= inj.pos) { ++sampled; expect(s.fault, what + ": sample not stopped on rank " + std::to_string(s.rank)); }
        }
        (void)sampled;
        expect(same_samples(clean, x, inj.slot), what + ": another request changed");
        for (const auto& [slot, st] : clean.state) if (slot != inj.slot)
            expect(x.state.at(slot) == st, what + ": state of slot " + std::to_string(slot) + " changed");
    }
    if (!injections.empty()) healthy(name + " (after the faults)", clean, run(true, nullptr));
    std::printf("%-4s %s: %zu samples, %zu injected faults\n", failures == before ? "ok" : "FAIL", name.c_str(),
                clean.samples.size(), injections.size());
    std::fflush(stdout);
}

std::vector<Inject> at_layers(int slot, std::initializer_list<int> positions) {
    std::vector<Inject> v;
    int i = 0;
    constexpr int src[4] = {2, 8, 14, 20};
    for (int p : positions) v.push_back({src[i++ % 4], slot, p});
    return v;
}

} // namespace

int main(int argc, char** argv) {
    setenv("DS41_BATCH_INVARIANT_EXACT", "1", 0);
    setenv("DS41_SKIP_BOOT_SHA256", "1", 0);
    const std::string only = argc > 1 ? argv[1] : "";
    g_rig_slots = 4;
    Rig rig(65536);
    std::printf("certified head: %s\n", rig.ws[0].cert_int8_head().w_int8 ? "yes" : "no (BF16 argmax)");
    auto go = [&](const std::string& name, const Scenario& f, const std::vector<Inject>& inj) {
        if (only.empty() || name.find(only) != std::string::npos) scenario(rig, name, f, inj);
    };
    auto chunks = [](std::vector<int> ends) {
        return [ends](Run& r) { int at = 0; for (int e : ends) { r.prefill({{0, at, e, e == ends.back()}}); at = e; } };
    };

    // One prompt. Every pooling path: even pairs, odd row counts, odd strides (pairs across ranks), and
    // the general path after an odd start. 16160 is the carried row of a chunk that ends at 16161.
    go("ping-pong, one chunk", chunks({16384}), at_layers(0, {1, 5001, 12001, 16383}));
    go("ping-pong, odd rows", chunks({16161}), at_layers(0, {4040, 8081, 16159, 16160}));
    go("ping-pong, odd stride", chunks({14342}), at_layers(0, {3585, 3586, 10757, 14341}));
    go("ping-pong, odd start", chunks({16161, 30243}), {{2, 0, 16160}, {8, 0, 16161}, {14, 0, 23001}, {20, 0, 16162}, {2, 0, 30241}});
    go("ping-pong, odd start, then odd", chunks({8001, 16002, 21115}), at_layers(0, {8001, 16001, 8000, 21113}));
    go("small chunks", chunks({1001, 1802, 1819, 1820, 2000}), at_layers(0, {1000, 1001, 1818, 1999}));
    setenv("DS41_PREFILL_PINGPONG", "0", 1);
    go("single batch, odd start", chunks({16161, 30243}), {{2, 0, 16160}, {8, 0, 16161}, {14, 0, 23001}, {20, 0, 16162}, {2, 0, 30241}});
    go("single batch, odd rows", chunks({5003}), at_layers(0, {1251, 2502, 5001, 5002}));
    unsetenv("DS41_PREFILL_PINGPONG");

    // Resume on shared pages: slot 1 replays rows whose KV writes are redirected, then continues.
    go("prefix resume", [](Run& r) {
        r.prefill({{0, 0, 16384, false}});
        r.prefill({{0, 16384, 24097, true}});
        for (auto& rt : r.rig.rts) {
            std::string err;
            CHECK_TRUE(rt.kv_pool().share_prefix_pages(1, 0, 24064), "share_prefix_pages");
            CHECK_TRUE(rt.arm_prefix_resume(1, 19968, 24064, &err), err.c_str());
        }
        r.prefill({{1, 19968, 26015, false}});
        r.prefill({{1, 26015, 30243, true}});
    }, {{2, 1, 24065}, {8, 1, 26015}, {14, 1, 26014}, {20, 1, 30001}});

    // Several prompts in one forward: sharded (over 1,024 rows) and replicated, then odd starts.
    for (const bool big : {true, false}) {
        const int f = big ? 1 : 4;
        const std::vector<Run::Part> a = {{0, 0, 1401 / f, false}, {1, 0, 2601 / f, false}, {2, 0, 701 / f, true}};
        const std::vector<Run::Part> b = {{0, 1401 / f, 2802 / f, true}, {1, 2601 / f, 3600 / f, true}, {3, 0, 333 / f, true}};
        go(big ? "grouped prompts, sharded" : "grouped prompts, small", [a, b](Run& r) { r.prefill(a); r.prefill(b); },
           {{2, 1, (2601 / f) | 1}, {8, 1, 2601 / f + 2}, {14, 0, (2000 / f) | 1}, {20, 1, 3599 / f}, {2, 3, 101 / f}, {8, 0, 1401 / f - 1}, {20, 2, 701 / f - 1}});
    }

    const auto glp = random_glp();
    for (auto& rt : rig.rts) { std::string err; CHECK_TRUE(rt.set_glp(glp, &err), err.c_str()); }
    go("GLP, odd start", chunks({16161, 30243}), at_layers(0, {16161, 23001, 30241, 16160}));
    for (auto& rt : rig.rts) rt.clear_glp();

    // Decode of three requests: one row each, then speculative rows, then a full batch.
    auto seed3 = [](Run& r) { r.prefill({{0, 0, 1401, true}, {1, 0, 2600, true}, {2, 0, 701, true}}); };
    auto rows3 = [](int a, int b, int c, int off) {
        std::vector<Row> v;
        for (int i = 0; i < a; ++i) v.push_back({0, 1401 + off + i});
        for (int i = 0; i < b; ++i) v.push_back({1, 2600 + off + i});
        for (int i = 0; i < c; ++i) v.push_back({2, 701 + off + i});
        return v;
    };
    go("decode", [&](Run& r) {
        seed3(r);
        r.decode(rows3(1, 1, 1, 0));
        r.decode(rows3(6, 1, 0, 1));
        r.decode({{2, 702}, {2, 703}, {2, 704}});
        r.decode({{1, 2602}});
    }, {});
    go("decode, 48 rows", [&](Run& r) { seed3(r); r.decode(rows3(16, 16, 16, 0)); r.decode(rows3(7, 5, 1, 16)); }, {});
    go("decode, speculative snapshot", [&](Run& r) {
        seed3(r);
        for (auto& rt : r.rig.rts) for (int s : {0, 1, 2}) CHECK_TRUE(rt.kv_pool().snapshot_slot_for_spec(s, 5, rt.stream()), "snapshot");
        r.decode(rows3(6, 6, 6, 0));
        const int keep[3] = {1403, 2603, 702};
        for (auto& rt : r.rig.rts) for (int s : {0, 1, 2}) CHECK_TRUE(rt.kv_pool().truncate_slot(s, keep[s], rt.stream()), "truncate");
        r.decode({{0, 1403}, {0, 1404}, {1, 2603}, {2, 702}, {2, 703}, {2, 704}});
    }, {});

    // NaN written straight into one request's sliding window, past every check: the other requests
    // keep their tokens and scores, and no other slot is blamed or marked.
    // The checks look at KV latents when they are stored and at sampled rows, not at stored state
    // when it is read. The FP8 epilogue of decode attention clamps with fminf/fmaxf, which turns NaN
    // into +448, so this request gets finite wrong tokens and no report (see docs/running.md). The
    // test only demands that its samples are either all faults or all changed (the window was read).
    if (only.empty() || only == "decode") {
        const int before = failures;
        Run c(rig, true, nullptr);
        seed3(c); c.decode(rows3(2, 3, 2, 0));
        const Result clean = c.finish();
        Run x(rig, true, nullptr);
        seed3(x);
        CHECK_CUDA(cudaDeviceSynchronize());
        for (auto& rt : rig.rts) {
            auto& kv = rt.kv_pool();
            const size_t ring = size_t(kv.num_layers()) * ds41::kSwaWindow * ds41::kHeadDim;
            CHECK_CUDA(cudaMemset(kv.d_win_ring() + ring, 0xFF, ring * 2));
        }
        CHECK_CUDA(cudaDeviceSynchronize()); // the runtime streams do not wait for the legacy stream
        x.decode(rows3(2, 3, 2, 0));
        const Result bad = x.finish();
        int slot1 = 0, faults = 0, changed = 0;
        for (size_t i = 0; i < bad.samples.size() && i < clean.samples.size(); ++i) {
            const auto &s = bad.samples[i], &k = clean.samples[i];
            if (s.pos < 701 || s.pos == 1400 || s.pos == 2599) continue; // prefill samples
            if (s.slot != 1) { expect(!s.fault, "NaN window of slot 1: slot " + std::to_string(s.slot) + " got the blame"); continue; }
            ++slot1;
            faults += s.fault;
            changed += !s.fault && (s.tok != k.tok || s.score != k.score);
        }
        expect(slot1 == 12, "NaN window of slot 1: " + std::to_string(slot1) + " decode samples of slot 1, expected 12");
        expect(faults == slot1 || changed == slot1, "NaN window of slot 1: of " + std::to_string(slot1) + " samples " +
               std::to_string(faults) + " are faults and " + std::to_string(changed) + " changed");
        for (int r = 0; r < 4; ++r) expect((bad.marked[r] & ~(1ull << 1)) == 0, "NaN window of slot 1: rank " + std::to_string(r) + " marked another slot");
        expect(same_samples(clean, bad, 1), "NaN window of slot 1: another request changed");
        for (const auto& [slot, st] : clean.state) if (slot != 1)
            expect(bad.state.at(slot) == st, "NaN window of slot 1: state of slot " + std::to_string(slot) + " changed");
        std::printf("info NaN window of slot 1: %d samples, %d faults, %d changed, %d head reports, marked %llx/%llx/%llx/%llx\n",
                    slot1, faults, changed, bad.head, (unsigned long long)bad.marked[0], (unsigned long long)bad.marked[1],
                    (unsigned long long)bad.marked[2], (unsigned long long)bad.marked[3]);
        std::printf("%-4s decode, NaN window of one request\n", failures == before ? "ok" : "FAIL");
        std::fflush(stdout);
    }

    // A prefill suspended before every encoder layer, with decode of slot 1 in each gap.
    {
        static const uint32_t cuts = ds41::prefill_slice::kCutMaskAll;
        go("sliced prefill with decode", [](Run& r) {
            r.prefill({{1, 0, 1701, true}});
            std::array<int, 4> at{};
            std::array<std::vector<Sample>, 4> got;
            for (int k = 0; k < 4; ++k) {
                CHECK_TRUE(r.rig.rts[k].prefill_slice_supported(16384), "prefill_slice_supported");
                r.rig.rts[k].set_prefill_slice(&cuts, [&, k](int) {
                    Run::one_rank(r.rig, k, {{1, 1701 + at[k]}}, 0, false, false, false, &got[k]);
                    ++at[k];
                    return true;
                });
            }
            r.prefill({{0, 0, 16161, false}});
            for (auto& rt : r.rig.rts) rt.set_prefill_slice(nullptr, nullptr);
            CHECK_TRUE(at[0] > 0, "not suspended");
            for (auto& g : got) r.res.samples.insert(r.res.samples.end(), g.begin(), g.end());
            r.prefill({{0, 16161, 20000, true}});
        }, {{2, 0, 5001}, {14, 0, 16159}, {20, 0, 16161}});
    }

    // A report that arrives after the slot was reset must not hit the slot's next user.
    if (only.empty()) {
        Inject inj{2, 0, 5001};
        Run x(rig, true, &inj);
        x.prefill({{0, 0, 16384, false}});
        for (auto& rt : rig.rts) { CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset_slot"); rt.clear_slot_state_fault(0); rt.test_poison.layer = -1; }
        CHECK_CUDA(cudaDeviceSynchronize());
        for (auto& rt : rig.rts) expect(!rt.slot_state_faulted(0), "fault outlived the slot reset");
        x.prefill({{0, 0, 1000, true}});
        for (auto& rt : rig.rts) expect(!rt.slot_state_faulted(0), "fault of the previous request");
        for (const auto& s : x.res.samples) expect(!s.fault, "fault of the previous request in the sample");
    }
    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
