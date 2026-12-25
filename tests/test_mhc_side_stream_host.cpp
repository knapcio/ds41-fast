// tests/test_mhc_side_stream_host.cpp - DS41_MHC_SIDE_STREAM host suite.
//
// Models streams and events as a dependency graph and runs every AR path of
// the Pass 17B mock mesh (1-hop, RSAG, PDL and its fallbacks, Wormhole low/high
// M, non-ring, error exit) with the deferred projection armed both ways.
// The fork is issued at arm (mode 3, FFN in mode 1), at the attention-core hook
// (modes 1/2), or never when the hook is not reached (inline, as flag off).
// Checks, for each path:
//   1. the projection runs exactly once, on the side stream when forked and on
//      the main stream otherwise;
//   2. the side stream starts after all main-stream work issued before arm;
//   3. every consumer (fused epilogue, unpack, fallback post-update) depends
//      on the projection;
//   4. the side stream is joined back before the layer returns, also on the
//      error path, so stream capture never ends unjoined;
//   5. the main-stream collective sequence is identical with the flag on/off.
// Plus env parsing (unset/empty -> mode 1, "0" off, "1".."3" select a mode,
// anything else off) and the 40-layer schedule.

#include "ds41_config.h"
#include "ds41_mhc_behind_ar.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

namespace mhc = ds41::mhc_behind_ar;
using Stream = int;
using Cb = std::function<bool(Stream)>;
constexpr Stream kMain = 7;
constexpr Stream kSide = 9;

// Ops are nodes. Each node depends on the previous node of its stream and on
// every event waited on by that stream since. An event captures the last node
// of the stream it was recorded on.
struct Timeline {
    struct Node {
        std::string name;
        Stream stream;
        std::vector<int> deps;
    };
    std::vector<Node> nodes;
    std::vector<int> last_on_stream = std::vector<int>(16, -1);
    std::vector<std::vector<int>> pending_waits = std::vector<std::vector<int>>(16);

    int op(Stream s, const std::string& name) {
        Node n{name, s, {}};
        if (last_on_stream[s] >= 0) n.deps.push_back(last_on_stream[s]);
        for (int w : pending_waits[s]) n.deps.push_back(w);
        pending_waits[s].clear();
        nodes.push_back(n);
        last_on_stream[s] = static_cast<int>(nodes.size()) - 1;
        return last_on_stream[s];
    }
    int record(Stream s) const { return last_on_stream[s]; }
    void wait(Stream s, int ev) {
        if (ev >= 0) pending_waits[s].push_back(ev);
    }
    bool reaches(int from, int to) const {  // `to` depends (transitively) on `from`
        if (from < 0 || to < 0) return false;
        std::vector<int> stack{to};
        std::vector<char> seen(nodes.size(), 0);
        while (!stack.empty()) {
            const int n = stack.back();
            stack.pop_back();
            if (n == from) return true;
            if (seen[static_cast<size_t>(n)]) continue;
            seen[static_cast<size_t>(n)] = 1;
            for (int d : nodes[static_cast<size_t>(n)].deps) stack.push_back(d);
        }
        return false;
    }
    int find(const std::string& name) const {
        for (size_t i = 0; i < nodes.size(); ++i)
            if (nodes[i].name == name) return static_cast<int>(i);
        return -1;
    }
    int count(const std::string& name) const {
        int c = 0;
        for (const auto& n : nodes) c += (n.name == name);
        return c;
    }
    std::vector<std::string> main_comm_sequence() const {
        std::vector<std::string> seq;
        for (const auto& n : nodes)
            if (n.stream == kMain && n.name != "mhc_proj" && n.name.rfind("pre_", 0) != 0) seq.push_back(n.name);
        return seq;
    }
};

struct MockMesh {
    Timeline* tl;
    Cb next_overlap_fn{};

    std::function<void(Cb)> make_setter() {
        return [this](Cb fn) { next_overlap_fn = std::move(fn); };
    }
    bool fused_epilogue(Stream s, bool execute, bool rsag, bool* out_executed) {
        *out_executed = false;
        if (!execute) return true;  // must not consume the callback
        *out_executed = true;
        Cb fn = std::move(next_overlap_fn);
        next_overlap_fn = nullptr;
        tl->op(s, rsag ? "ring_signal_rsag" : "ring_signal_1hop");
        if (fn && !fn(s)) return false;
        tl->op(s, "ring_wait_l2pf");
        tl->op(s, "consumer_fused_epilogue");
        return true;
    }
    bool fallback_allreduce(Stream s, bool use_ring, bool rsag) {
        if (!use_ring) {
            next_overlap_fn = nullptr;
            tl->op(s, "hypercube_ar");
            return true;
        }
        Cb fn = std::move(next_overlap_fn);
        next_overlap_fn = nullptr;
        tl->op(s, rsag ? "ring_signal_rsag" : "ring_signal_1hop");
        if (fn && !fn(s)) return false;
        tl->op(s, "ring_wait_l2pf");
        tl->op(s, rsag ? "ring_unpack_bf16ag" : "ring_reduce4");
        return true;
    }
    bool wormhole_finish(Stream s, bool fused, bool high_m, bool inject_error) {
        if (inject_error) {
            tl->op(s, "wh_error");
            return false;
        }
        Cb fn = std::move(next_overlap_fn);
        next_overlap_fn = nullptr;
        if (fn && !fn(s)) return false;
        tl->op(s, high_m ? "wh_wait_high_m_l2pf" : "wh_wait_low_m_l2pf");
        tl->op(s, fused ? "consumer_fused_epilogue" : "wh_unpack");
        return true;
    }
};

enum class Scenario {
    kPdl1Hop, kPdlRsag, kPdlFallbackRing1Hop, kPdlFallbackRingRsag, kPdlFallbackHypercube,
    kWormholeFusedLowM, kWormholeFusedHighM, kWormholeNonFusedM64, kRingNonFused1Hop,
    kRingNonFusedRsag, kNonRingEagerFallback, kWormholeErrorNoLeak,
};
constexpr Scenario kScenarios[] = {
    Scenario::kPdl1Hop, Scenario::kPdlRsag, Scenario::kPdlFallbackRing1Hop,
    Scenario::kPdlFallbackRingRsag, Scenario::kPdlFallbackHypercube, Scenario::kWormholeFusedLowM,
    Scenario::kWormholeFusedHighM, Scenario::kWormholeNonFusedM64, Scenario::kRingNonFused1Hop,
    Scenario::kRingNonFusedRsag, Scenario::kNonRingEagerFallback, Scenario::kWormholeErrorNoLeak,
};

bool run_ar(MockMesh& mesh, Scenario sc, bool* pdl_done) {
    bool ok = true;
    switch (sc) {
        case Scenario::kPdl1Hop: ok = mesh.fused_epilogue(kMain, true, false, pdl_done); break;
        case Scenario::kPdlRsag: ok = mesh.fused_epilogue(kMain, true, true, pdl_done); break;
        case Scenario::kPdlFallbackRing1Hop:
            ok = mesh.fused_epilogue(kMain, false, false, pdl_done);
            if (ok && !*pdl_done) ok = mesh.fallback_allreduce(kMain, true, false);
            break;
        case Scenario::kPdlFallbackRingRsag:
            ok = mesh.fused_epilogue(kMain, false, true, pdl_done);
            if (ok && !*pdl_done) ok = mesh.fallback_allreduce(kMain, true, true);
            break;
        case Scenario::kPdlFallbackHypercube:
            ok = mesh.fused_epilogue(kMain, false, false, pdl_done);
            if (ok && !*pdl_done) ok = mesh.fallback_allreduce(kMain, false, false);
            break;
        case Scenario::kWormholeFusedLowM: ok = *pdl_done = mesh.wormhole_finish(kMain, true, false, false); break;
        case Scenario::kWormholeFusedHighM: ok = *pdl_done = mesh.wormhole_finish(kMain, true, true, false); break;
        case Scenario::kWormholeNonFusedM64: ok = mesh.wormhole_finish(kMain, false, true, false); break;
        case Scenario::kRingNonFused1Hop: ok = mesh.fallback_allreduce(kMain, true, false); break;
        case Scenario::kRingNonFusedRsag: ok = mesh.fallback_allreduce(kMain, true, true); break;
        case Scenario::kNonRingEagerFallback: ok = mesh.fallback_allreduce(kMain, false, false); break;
        case Scenario::kWormholeErrorNoLeak: ok = mesh.wormhole_finish(kMain, true, false, true); break;
    }
    return ok;
}

// One sublayer, structured like `forward_single_layer_impl`: producer work,
// arm, sublayer GEMVs, AR (callback inside), ensure_ran, fallback consumer,
// fork-join guard at scope exit.
struct SublayerResult {
    Timeline tl;
    bool ok = false;
    int runs = 0;
    bool forked = false;
};

enum class Fork { Off, Entry, Core, CoreNeverReached };

SublayerResult run_sublayer(Scenario sc, Fork mode) {
    const bool side = mode != Fork::Off;
    SublayerResult r{};
    Timeline& tl = r.tl;
    MockMesh mesh{&tl};
    auto setter = mesh.make_setter();
    mhc::SideStreamOps<Stream> ops{};
    int ev_fork = -1, ev_join = -1;
    ops.side = kSide;
    ops.fork = [&](Stream m, Stream s) { ev_fork = tl.record(m); tl.wait(s, ev_fork); return true; };
    ops.record_join = [&](Stream s) { ev_join = tl.record(s); return true; };
    ops.wait_join = [&](Stream c) { tl.wait(c, ev_join); tl.op(c, "join_wait"); return true; };
    const std::function<void(Stream)> proj = [&](Stream s) { ++r.runs; tl.op(s, "mhc_proj"); };

    tl.op(kMain, "pre_producer");  // writes h4 / rsqrt: the projection's inputs
    {
        mhc::DeferredMhcTask<Stream> task{};
        struct Guard {
            mhc::DeferredMhcTask<Stream>& t;
            ~Guard() { t.join_if_forked(kMain); }
        } guard{task};
        if (mode == Fork::Entry) task.arm_forked(proj, kMain, ops);
        else if (side) task.arm_side(proj, ops);
        else task.arm(proj);
        tl.op(kMain, "pre_sublayer_gemv");  // q path
        if (mode == Fork::Core) {  // run_attention_sublayer hook
            CHECK(task.fork_pending(), "core mode: fork pending until the hook");
            CHECK(task.fork_now(kMain), "core hook forks");
            CHECK(!task.fork_now(kMain), "second hook call is a no-op");
        }
        r.forked = task.is_forked();
        tl.op(kMain, "pre_core_gemv");  // attention core, wo_a, wo_b
        bool pdl_done = false;
        {
            mhc::ArOverlapArmGuard<Stream> ar_guard(&setter, task.make_callback());
            r.ok = run_ar(mesh, sc, &pdl_done);
        }
        CHECK(!mesh.next_overlap_fn, "arm guard must not leak the callback");
        if (r.ok) {
            task.ensure_ran(kMain);
            if (!pdl_done) tl.op(kMain, "consumer_fallback_post_update");
            CHECK(task.run_count() == 1, "projection or join must run exactly once");
        }
    }
    tl.op(kMain, "layer_return");
    return r;
}

void test_all_paths() {
    for (Scenario sc : kScenarios) {
        const bool err = sc == Scenario::kWormholeErrorNoLeak;
        SublayerResult off = run_sublayer(sc, Fork::Off);
        CHECK(off.ok == !err && !off.forked, "flag off: same result, no fork");
        CHECK(off.runs == (err ? 0 : 1), "flag-off path keeps its lazy exactly-once projection");
        const Timeline& u = off.tl;
        if (!err) CHECK(u.nodes[static_cast<size_t>(u.find("mhc_proj"))].stream == kMain, "flag off: main stream");

        for (Fork mode : {Fork::Entry, Fork::Core, Fork::CoreNeverReached}) {
            SublayerResult on = run_sublayer(sc, mode);
            const Timeline& t = on.tl;
            CHECK(on.ok == !err, "same success/error result with the flag on");
            const int proj = t.find("mhc_proj");
            if (mode == Fork::CoreNeverReached) {
                // No hook: identical to flag off (inline in the window, main stream).
                CHECK(!on.forked && on.runs == (err ? 0 : 1), "unforked side task runs inline exactly once");
                CHECK(t.count("join_wait") == 0, "no join without a fork");
                if (!err) CHECK(t.nodes[static_cast<size_t>(proj)].stream == kMain, "inline on the main stream");
                CHECK(t.main_comm_sequence() == u.main_comm_sequence(), "identical op sequence to flag off");
                continue;
            }
            CHECK(on.forked && on.runs == 1, "side-stream projection is issued exactly once, at the fork");
            CHECK(proj >= 0 && t.nodes[static_cast<size_t>(proj)].stream == kSide, "projection runs on the side stream");
            CHECK(t.reaches(t.find("pre_producer"), proj), "projection is ordered after its producers");
            CHECK(t.reaches(t.find("pre_sublayer_gemv"), proj) == (mode == Fork::Core),
                  "entry fork skips the q path; core fork follows it");
            CHECK(!t.reaches(t.find("pre_core_gemv"), proj), "projection never waits for the core/wo GEMVs");
            CHECK(t.count("join_wait") == 1, "exactly one join per armed task");
            CHECK(t.reaches(proj, t.find("layer_return")), "side stream is joined before the layer returns");
            for (const char* c : {"consumer_fused_epilogue", "consumer_fallback_post_update", "ring_unpack_bf16ag",
                                  "ring_reduce4", "wh_unpack"}) {
                const int n = t.find(c);
                if (n >= 0) CHECK(t.reaches(proj, n), "every consumer depends on the projection");
            }
            const int sig = std::max(t.find("ring_signal_1hop"), t.find("ring_signal_rsag"));
            if (sig >= 0) CHECK(!t.reaches(proj, sig), "the NIC signal never waits for the projection");
            // Collective order on the main stream is unchanged (the join is not a collective).
            std::vector<std::string> b2;
            for (auto& x : t.main_comm_sequence()) if (x != "join_wait") b2.push_back(x);
            CHECK(u.main_comm_sequence() == b2, "main-stream op sequence identical apart from the join");
        }
    }
}

// Two tasks per layer and 40 layers: forks and joins strictly alternate, so
// one shared fork event and per-task join events are never reused while live.
void test_40_layer_alternation() {
    Timeline tl;
    std::vector<int> joins_waited;
    int ev_fork = -1;
    int live = 0, max_live = 0;
    for (int L = 0; L < ds41::kNumLayers; ++L) {
        for (int sub = 0; sub < 2; ++sub) {
            int ev_join = -1;
            mhc::SideStreamOps<Stream> ops{};
            ops.side = kSide;
            ops.fork = [&](Stream m, Stream s) { ev_fork = tl.record(m); tl.wait(s, ev_fork); ++live; return true; };
            ops.record_join = [&](Stream s) { ev_join = tl.record(s); return true; };
            ops.wait_join = [&](Stream c) { tl.wait(c, ev_join); tl.op(c, "join"); --live; return true; };
            max_live = std::max(max_live, live + 1);
            tl.op(kMain, "input");
            mhc::DeferredMhcTask<Stream> task{};
            task.arm_forked([&](Stream s) { tl.op(s, "proj"); }, kMain, ops);
            tl.op(kMain, "gemv");
            task.make_callback()(kMain);
            task.ensure_ran(kMain);
            task.join_if_forked(kMain);
            const int consumer = tl.op(kMain, "epilogue");
            CHECK(tl.reaches(tl.last_on_stream[kSide], consumer), "epilogue after this sublayer's projection");
        }
    }
    CHECK(live == 0 && max_live == 1, "at most one fork in flight; every fork joined");
    CHECK(tl.count("proj") == 80 && tl.count("join") == 80, "80 projections and 80 joins per step");
}

void test_invalid_ops_fall_back() {
    mhc::DeferredMhcTask<Stream> task{};
    mhc::SideStreamOps<Stream> ops{};  // no callbacks bound
    int runs = 0;
    task.arm_forked([&](Stream) { ++runs; }, kMain, ops);
    CHECK(!task.is_forked() && !task.fork_pending() && runs == 0, "invalid ops: plain lazy task");
    task.ensure_ran(kMain);
    CHECK(runs == 1, "invalid ops: still runs exactly once");
    task.arm([&](Stream) { ++runs; });
    CHECK(!task.is_forked() && !task.fork_pending(), "re-arm clears the side state");
    task.join_if_forked(kMain);
    CHECK(runs == 1, "join_if_forked never runs a non-forked task");
    // A late hook after the inline run must not issue a second projection.
    int forks = 0;
    ops.side = kSide;
    ops.fork = [&](Stream, Stream) { ++forks; return true; };
    ops.record_join = [](Stream) { return true; };
    ops.wait_join = [](Stream) { return true; };
    task.arm_side([&](Stream) { ++runs; }, ops);
    task.ensure_ran(kMain);
    CHECK(!task.fork_now(kMain) && forks == 0 && runs == 2, "hook after the inline run is a no-op");
}

void test_env() {
    using M = mhc::MhcSideStreamMode;
    CHECK(mhc::parse_mhc_side_stream(nullptr) == M::kCoreAndFfn, "unset -> mode 1");
    CHECK(mhc::parse_mhc_side_stream("") == M::kCoreAndFfn, "empty -> mode 1");
    for (const char* v : {"0", "4", "10", "true", "on", "off", "1 ", " 1", "-1", "01"})
        CHECK(mhc::parse_mhc_side_stream(v) == M::kOff, "0 and malformed values -> off");
    for (const char* v : {static_cast<const char*>(nullptr), "", "0", "1", "2", "3"})
        CHECK(mhc::mhc_side_stream_value_recognised(v), "recognised values: no warning");
    for (const char* v : {"4", "10", "true", "on", "off", "1 ", " 1", "-1", "01"})
        CHECK(!mhc::mhc_side_stream_value_recognised(v), "malformed values: init warns");
    CHECK(mhc::parse_mhc_side_stream("1") == M::kCoreAndFfn, "1");
    CHECK(mhc::parse_mhc_side_stream("2") == M::kCoreOnly, "2");
    CHECK(mhc::parse_mhc_side_stream("3") == M::kEntry, "3");
    CHECK(!mhc::side_stream_attn(M::kOff) && !mhc::side_stream_ffn(M::kOff), "off: nothing");
    CHECK(mhc::side_stream_attn_at_core(M::kCoreAndFfn) && mhc::side_stream_ffn(M::kCoreAndFfn), "1: core + ffn");
    CHECK(mhc::side_stream_attn_at_core(M::kCoreOnly) && !mhc::side_stream_ffn(M::kCoreOnly), "2: core only");
    CHECK(mhc::side_stream_attn(M::kEntry) && !mhc::side_stream_attn_at_core(M::kEntry) &&
              mhc::side_stream_ffn(M::kEntry), "3: both at entry");
    unsetenv("DS41_TP1_MHC_SIDE");
    CHECK(!mhc::env_tp1_mhc_side(), "one node: off by default");
    for (const char* v : {"", "0", "11", "on", " 1"}) {
        setenv("DS41_TP1_MHC_SIDE", v, 1);
        CHECK(!mhc::env_tp1_mhc_side(), "one node: only literal 1");
    }
    setenv("DS41_TP1_MHC_SIDE", "1", 1);
    CHECK(mhc::env_tp1_mhc_side(), "one node: 1");
    unsetenv("DS41_TP1_MHC_SIDE");
    for (M m : {M::kOff, M::kCoreAndFfn, M::kCoreOnly, M::kEntry})
        for (bool ffn : {false, true}) {
            CHECK(!mhc::one_node_side_stream(false, true, m, ffn) && !mhc::one_node_side_stream(true, false, m, ffn),
                  "one node: needs the switch and a decode segment");
            CHECK(mhc::one_node_side_stream(true, true, m, ffn) == (m != M::kOff && !(ffn && m == M::kCoreOnly)),
                  "one node: a sublayer is deferred only if the mode forks it");
        }
    unsetenv("DS41_MHC_SIDE_STREAM");
    CHECK(mhc::env_mhc_side_stream() == M::kCoreAndFfn, "default mode 1");
    setenv("DS41_MHC_SIDE_STREAM", "0", 1);
    CHECK(mhc::env_mhc_side_stream() == M::kOff, "env 0 -> off");
    setenv("DS41_MHC_SIDE_STREAM", "3", 1);
    CHECK(mhc::env_mhc_side_stream() == M::kEntry, "env 3");
    unsetenv("DS41_MHC_SIDE_STREAM");
    CHECK(!mhc::parse_mhc_side_stream_prefill(nullptr) && !mhc::parse_mhc_side_stream_prefill("0") &&
              !mhc::parse_mhc_side_stream_prefill("11") && mhc::parse_mhc_side_stream_prefill("1"),
          "prefill opt-in: only literal 1");
    CHECK(!mhc::parse_mhc_side_stream_low_prio(nullptr) && !mhc::parse_mhc_side_stream_low_prio("high") &&
              mhc::parse_mhc_side_stream_low_prio("low"),
          "priority: high unless 'low'");
}

}  // namespace

int main() {
    test_all_paths();
    test_40_layer_alternation();
    test_invalid_ops_fall_back();
    test_env();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_mhc_side_stream_host: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_mhc_side_stream_host: ALL PASS (12 AR paths x off/entry/core/no-hook, 40-layer fork/join alternation)\n");
    return 0;
}
