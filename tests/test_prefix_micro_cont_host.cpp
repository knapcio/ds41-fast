// tests/test_prefix_micro_cont_host.cpp: DS41_PREFIX_MICRO_CONT, continuations of 1..1,024 rows from
// a prompt-end checkpoint (ds41::prefix_resume::micro_continuation_gate).
//
// The rule: every row, kept or recomputed, has the kernel class of the cold chunk that covers it.
// A text chunk of <= 1,024 rows has the class of a full chunk (one prefill class since v0.12.0), a
// vision chunk that small has not. The fuzz checks the rule with a model that remembers the class of
// each row. Everything runs with the compiled 4,096-row class and
// with the shipped DS41_PREFIX_CLASS_MIN_M=1025. Bit-exactness of the forced kernels themselves needs
// a GPU: make test-prefix-micro-cont-gpu test-prefix-micro-cont-cublaslt-gpu.
#include "ds41_prefix_image.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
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
using G = pr::CkptGate;

static constexpr int32_t C = 16384;
static const pr::DispatchThresholds kTh{};                                    // class from 4,096 rows
static const pr::DispatchThresholds kTh1025 = pr::with_class_min({}, 1025);   // DS41_PREFIX_CLASS_MIN_M=1025
static pr::DispatchThresholds g_th{}; // main() runs the tests for each class
static bool shipped_class() { return g_th.kernel_min_m == pr::kDefaultClassMinRows; }

// text = false: a last chunk of <= 1,024 rows did not run the prefill kernels, or the toggle is off.
static pr::Provenance cold_prov(int32_t P, const pr::DispatchThresholds& th = g_th, bool text = true) {
    pr::Provenance pv;
    for (int32_t pos = 0; pos < P; pos += C) pv.observe_prefill_chunk(pos, std::min(C, P - pos), P, C, th, text);
    return pv;
}
static pr::CkptGateResult gate(int32_t hit, int32_t P, const pr::Provenance& pv, bool on = true, int32_t ckpt = 0,
                               const pr::DispatchThresholds& th = g_th) {
    return pr::checkpoint_gate(ckpt, hit, P, C, pv, th, on);
}
static pr::CkptGateResult gate_at(int32_t hit, int32_t P, const pr::DispatchThresholds& th) {
    return gate(hit, P, cold_prov(hit, th), true, 0, th);
}
// Runs the admitted continuation as the engine does and returns its first-chunk decision.
static pr::CkptGateResult take(pr::Provenance& pv, int32_t hit, int32_t P, const pr::DispatchThresholds& th = g_th) {
    pv.adopt_checkpoint(hit);
    const auto g = gate(hit, P, pv, true, 0, th);
    REQUIRE(g.allowed() && g.micro && g.first_chunk >= 1 && g.first_chunk <= pr::kBinvSmallMaxM);
    pv.observe_prefill_chunk(hit, g.first_chunk, P, C, th, true);
    for (int32_t at = hit + g.first_chunk; at < P; at += C) pv.observe_prefill_chunk(at, std::min(C, P - at), P, C, th, true);
    return g;
}

static void test_class_rule() {
    // The class follows the cold run's last chunk, not the rows of the continuation.
    const auto a = gate(16384 + 500, 16384 + 770, cold_prov(16384 + 500));
    REQUIRE(a.allowed() && a.micro && a.force_prefill_class && a.first_chunk == 270);
    const auto b = gate(20480, 20480 + 270, cold_prov(20480));
    REQUIRE(b.allowed() && b.micro && b.force_prefill_class && b.first_chunk == 270);
    for (int32_t n : {1, 16, 64, 270, 512, 1024}) {
        for (int32_t hit : {20480, 24097}) {
            const auto g = gate(hit, hit + n, cold_prov(hit));
            REQUIRE(g.allowed() && g.force_prefill_class && g.first_chunk == n);
        }
        // Exact chunk boundary: the continuation is the cold run's own last chunk.
        const auto e = gate(C, C + n, cold_prov(C));
        REQUIRE(e.allowed() && e.micro && !e.force_prefill_class && e.first_chunk == n);
        // 17,000 = 16,384 + 616: the cold final chunk has 617..1,640 rows. Only the 4,096-row class
        // refuses it, above 1,024 rows.
        const auto s = gate(17000, 17000 + n, cold_prov(17000));
        if (shipped_class() || n <= 408) REQUIRE(s.allowed() && s.force_prefill_class && s.first_chunk == n);
        else                             REQUIRE(s.verdict == G::kColdFinalClass);
    }
    for (int32_t f : {1025, 1295, 2600, 4000}) { // rows of the parked prompt's last chunk
        const auto x = gate(C + f, C + f + 90, cold_prov(C + f));
        if (shipped_class()) REQUIRE(x.allowed() && x.force_prefill_class && x.first_chunk == 90);
        else                 REQUIRE(x.verdict == G::kColdFinalClass); // up to 4,095 rows are refused
    }
    REQUIRE(gate(C + 4000, C + 4095, cold_prov(C + 4000)).verdict == (shipped_class() ? G::kAllow : G::kColdFinalClass));
    // The cold final chunk grew into the full class. Were the kept rows written in it too?
    REQUIRE(gate(C + 4000, C + 4096, cold_prov(C + 4000)).verdict == (shipped_class() ? G::kAllow : G::kProvenance));
    REQUIRE(gate(C + 1024, C + 1025, cold_prov(C + 1024)).verdict == (shipped_class() ? G::kAllow : G::kColdFinalClass));
    REQUIRE(gate(C + 4096, C + 4097, cold_prov(C + 4096)).force_prefill_class);
    // 1,025 rows are not a micro-continuation: the ordinary rule decides, by the class.
    const auto over = gate(24097, 24097 + 1025, cold_prov(24097));
    REQUIRE(!over.micro && !over.force_prefill_class && over.allowed() == shipped_class());
    // Prompts shorter than one chunk follow the same rule with B = 0.
    REQUIRE(gate(500, 770, cold_prov(500)).force_prefill_class);
    REQUIRE(gate(8000, 8270, cold_prov(8000)).force_prefill_class);
}

// A cold final chunk of F <= 1,024 rows: admitted from every row of it, if its kept rows ran the
// prefill kernels. With the decode-style kernels of v0.11 such turns differed on one GB10 (17,000 ->
// 17,016 / 17,064 / 17,270 and 17,100 -> 17,270).
static void test_small_final_chunk() {
    for (const auto& th : {kTh, kTh1025}) {
        for (const int32_t b : {0, C, 3 * C}) {
            for (int32_t F = 2; F <= pr::kBinvSmallMaxM; F += (F < 40 || F > 1000) ? 1 : 37) {
                for (int32_t kept = 1; kept < F; kept += (kept < 20 || kept > F - 20) ? 1 : 41) {
                    const auto k = gate_at(b + kept, b + F, th);
                    REQUIRE(k.allowed() && k.micro && k.force_prefill_class && k.first_chunk == F - kept);
                    REQUIRE(gate(b + kept, b + F, cold_prov(b + kept, th, false), true, 0, th).verdict == G::kProvenance);
                }
                if (b == 0) continue;
                const auto g = gate_at(b, b + F, th);
                REQUIRE(g.allowed() && g.micro && !g.force_prefill_class && g.first_chunk == F);
            }
        }
        for (int32_t P : {17016, 17064, 17270, 17408}) REQUIRE(gate_at(17000, P, th).force_prefill_class);
        REQUIRE(gate_at(17100, 17270, th).allowed() && gate_at(32810, 33080, th).allowed());
    }
}

// DS41_PREFIX_CLASS_MIN_M reaches the gate: with 1,025 no text turn of 1..1,024 rows is refused.
static void test_class_min_m() {
    setenv("DS41_PREFIX_CLASS_MIN_M", "1025", 1);
    const auto env = pr::with_class_min({}, pr::class_min_override_from_env());
    unsetenv("DS41_PREFIX_CLASS_MIN_M");
    REQUIRE(env.kernel_min_m == 1025 && env.pp_min_m == 1025 && env.sp_min_m == pr::kSpMinRows);
    REQUIRE(kTh1025.kernel_min_m == 1025 && kTh1025.pp_min_m == 1025);
    const auto none = pr::with_class_min({}, 0);
    REQUIRE(none.kernel_min_m == pr::kKernelClassMinRows && none.pp_min_m == pr::DispatchThresholds{}.pp_min_m);

    for (const int32_t b : {0, C, 2 * C}) {
        for (int32_t F = 1026; F <= 4200; ++F) {
            const int32_t hit = b + std::max(1025, F - 270); // kept rows of the chunk: also >= 1,025
            const auto g = gate_at(hit, b + F, kTh1025);
            REQUIRE(g.allowed() && g.micro && g.force_prefill_class && g.first_chunk == b + F - hit);
            if (F < 4096) REQUIRE(gate_at(hit, b + F, kTh).verdict == G::kColdFinalClass);
        }
    }
    REQUIRE(gate_at(18000, 18270, kTh1025).force_prefill_class);
    // The kept rows came from a chunk of <= 1,024 rows: fine for text only.
    for (const int32_t hit : {17000, C + 1024}) {
        const int32_t P = std::max(hit + 1, 18000);
        REQUIRE(gate_at(hit, P, kTh1025).force_prefill_class);
        REQUIRE(gate(hit, P, cold_prov(hit, kTh1025, false), true, 0, kTh1025).verdict == G::kProvenance);
    }
    REQUIRE(gate_at(C + 1025, C + 1026, kTh1025).allowed());
    // A longer turn on top of them follows the ordinary rule.
    const auto longer = gate_at(17000, 19000, kTh1025);
    REQUIRE(longer.allowed() && !longer.micro && !longer.force_prefill_class && longer.first_chunk == 2000);
    // Any other minimum works the same way.
    const auto th = pr::with_class_min({}, 2048);
    REQUIRE(gate_at(C + 2048, C + 2049, th).allowed() && !gate_at(C + 1900, C + 2047, th).allowed());

    // Share of 270-row turns refused, over every position of the parked prompt end in a chunk.
    int32_t refused_1025 = 0, refused_4096 = 0;
    for (int32_t hit = 2 * C + 1; hit <= 3 * C; ++hit) {
        refused_1025 += !gate_at(hit, hit + 270, kTh1025).allowed();
        refused_4096 += !gate_at(hit, hit + 270, kTh).allowed();
    }
    REQUIRE(refused_1025 == 0 && refused_4096 == 4095 - 754); // 100% and about 80% admitted

    // Turns from the first full-class prompt end of a chunk up to and across the next boundary.
    pr::Provenance pv = cold_prov(C + 1025, kTh1025);
    int32_t hit = C + 1025;
    for (; hit + 270 <= 2 * C; hit += 270) {
        REQUIRE(take(pv, hit, hit + 270, kTh1025).force_prefill_class && pv.relaxed_end == hit + 270);
    }
    REQUIRE(hit < 2 * C && take(pv, hit, hit + 270, kTh1025).first_chunk == 2 * C - hit && pv.relaxed_end == hit + 270);
}

static void test_boundary_crossing() {
    // 32,000 -> 32,868 crosses 32,768: 768 forced rows, then the cold run's own 100-row chunk.
    pr::Provenance pv = cold_prov(32000);
    const auto g = take(pv, 32000, 32868);
    REQUIRE(g.force_prefill_class && g.first_chunk == 768);
    REQUIRE(pv.relaxed_end == 32868);
    // The next turn starts inside that small chunk, and so does the one after it.
    REQUIRE(take(pv, 32868, 33138).force_prefill_class && take(pv, 33138, 33408).force_prefill_class);
    REQUIRE(pv.relaxed_end == 33408);
    // A prompt that ends on the boundary does not cross it, and the next turn starts a chunk.
    pv = cold_prov(32498);
    const auto on = take(pv, 32498, 2 * C);
    REQUIRE(on.force_prefill_class && on.first_chunk == 270 && pv.relaxed_end == 2 * C);
    const auto next = take(pv, 2 * C, 33038);
    REQUIRE(!next.force_prefill_class && next.first_chunk == 270);
}

static void test_multi_turn() {
    // Agent loop: every turn adds 270 rows. relaxed_end must follow, or turn 3 would be refused.
    pr::Provenance pv = cold_prov(24097);
    int32_t hit = 24097;
    for (int t = 0; t < 30; ++t) {
        const auto g = take(pv, hit, hit + 270);
        REQUIRE(g.force_prefill_class && g.first_chunk == 270);
        hit += 270;
        REQUIRE(pv.relaxed_end == hit);
    }
    // A long continuation from the last checkpoint keeps the old rule and its provenance.
    pv.adopt_checkpoint(hit);
    REQUIRE(gate(hit, hit + 5000, pv).allowed() && !gate(hit, hit + 5000, pv).micro);
}

// Only with the 1,025-row class: a prompt whose last chunk has 1,025..4,095 rows takes micro turns, and
// a long turn after them still finds its provenance.
static void test_band_multi_turn() {
    if (!shipped_class()) return;
    pr::Provenance pv = cold_prov(C + 1295);
    int32_t hit = C + 1295;
    for (int32_t n : {1, 270, 1024, 64, 270}) {
        const auto g = take(pv, hit, hit + n);
        REQUIRE(g.force_prefill_class && g.first_chunk == n);
        hit += n;
        REQUIRE(pv.relaxed_end == hit);
    }
    pv.adopt_checkpoint(hit);
    const auto g = gate(hit, hit + 1500, pv);
    REQUIRE(g.allowed() && !g.micro && !g.force_prefill_class && g.first_chunk == 1500);
}

static void test_provenance_guards() {
    // An unknown chunk history (NVMe restore, batched prefill) admits nothing.
    pr::Provenance none;
    REQUIRE(gate(24097, 24367, none).verdict == G::kProvenance);
    REQUIRE(gate(C, C + 270, none).verdict == G::kProvenance && gate(8000, 8270, none).verdict == G::kProvenance);
    REQUIRE(cold_prov(17000).relaxed_end == 17000 && cold_prov(17000, g_th, false).relaxed_end == C);
    // Without the flag a small chunk never extends relaxed_end; above 1,024 rows the flag is moot.
    pr::Provenance pv = cold_prov(24097);
    pv.observe_prefill_chunk(24097, 270, 24367, C, g_th, false);
    REQUIRE(pv.relaxed_end == 24097);
    pv.observe_prefill_chunk(24097, 270, 24367, C, g_th, true);
    REQUIRE(pv.relaxed_end == 24367);
    const int32_t end = shipped_class() ? 26367 : 24367; // 2,000 rows are in the full class with 1,025
    pv.observe_prefill_chunk(24367, 2000, 26367, C, g_th, true);
    REQUIRE(pv.relaxed_end == end);
    // A gap is never bridged.
    pv.observe_prefill_chunk(end + 33, 270, end + 303, C, g_th, true);
    REQUIRE(pv.relaxed_end == end);
    // The finish-end checkpoint holds decode-written rows.
    REQUIRE(gate(24097, 24367, cold_prov(24097), true, 1).verdict == G::kNotPromptEnd);
}

static void test_toggle_and_images() {
    // DS41_PREFIX_MICRO_CONT=0: the same answers as before, and the old signature stays valid.
    for (int32_t hit : {500, 16384, 17000, 20480, 24097, 32000}) {
        for (int32_t n : {1, 16, 64, 270, 512, 1024}) {
            const auto off = gate(hit, hit + n, cold_prov(hit, g_th, false), false);
            const auto old = pr::checkpoint_gate(0, hit, hit + n, C, cold_prov(hit, g_th, false), g_th);
            REQUIRE(!off.allowed() && off.verdict == old.verdict && !off.micro && !off.force_prefill_class);
        }
    }
    // On: exact hits and continuations above 1,024 rows are unchanged.
    for (int32_t hit : {17000, 20480, 24097}) {
        for (int32_t n : {0, 1025, 4096, 6146, 20000}) {
            const auto x = gate(hit, hit + n, cold_prov(hit), true), y = gate(hit, hit + n, cold_prov(hit), false);
            REQUIRE(x.verdict == y.verdict && x.first_chunk == y.first_chunk && !x.micro && !x.force_prefill_class);
        }
    }
    const ds41::prefix_image::Marks none;
    REQUIRE(ds41::prefix_image::checkpoint_gate(0, 24097, 24367, C, cold_prov(24097), g_th, none, true).micro);
    REQUIRE(!ds41::prefix_image::checkpoint_gate(0, 24097, 24367, C, cold_prov(24097), g_th, none).allowed());
    // A prompt with an image never takes a micro-continuation, whatever the size of its last chunk.
    ds41::prefix_image::ImageMark mark{};
    mark.start = 17100;
    mark.len = 100;
    const ds41::prefix_image::Marks image{mark};
    for (int32_t hit : {17000, 24097}) {
        const auto v = ds41::prefix_image::checkpoint_gate(0, hit, hit + 270, C, cold_prov(hit), g_th, image, true);
        REQUIRE(!v.allowed() && !v.micro && !v.force_prefill_class);
    }

    // On by default; only "0" turns it off. Only an explicit request is worth a warning when the
    // configuration cannot run it.
    unsetenv("DS41_PREFIX_MICRO_CONT");
    REQUIRE(pr::micro_cont_enabled_from_env() && !pr::micro_cont_requested_in_env());
    setenv("DS41_PREFIX_MICRO_CONT", "", 1);
    REQUIRE(pr::micro_cont_enabled_from_env() && !pr::micro_cont_requested_in_env());
    setenv("DS41_PREFIX_MICRO_CONT", "1", 1);
    REQUIRE(pr::micro_cont_enabled_from_env() && pr::micro_cont_requested_in_env());
    setenv("DS41_PREFIX_MICRO_CONT", "0", 1);
    REQUIRE(!pr::micro_cont_enabled_from_env() && !pr::micro_cont_requested_in_env());
    unsetenv("DS41_PREFIX_MICRO_CONT");
    // Parking, BINV exact math and the exact CED trim are needed. DS41_PREFILL_CUBLASLT is not asked.
    REQUIRE(pr::micro_cont_supported(true, true, true));
    REQUIRE(!pr::micro_cont_supported(false, true, true) && !pr::micro_cont_supported(true, false, true));
    REQUIRE(!pr::micro_cont_supported(true, true, false));
    // Four ranks follow DS41_CED_CYCLIC4_SP, as before. Three crop the tail in blocks and wait for a request.
    for (const bool requested : {false, true}) {
        REQUIRE(pr::micro_cont_tail_ok(true, true, requested) && !pr::micro_cont_tail_ok(true, false, requested));
        REQUIRE(pr::micro_cont_tail_ok(false, false, requested) == requested);
    }
    // One rank needs neither sequence-parallel prefill nor a tail rule. Several need both.
    for (const bool sp : {false, true}) for (const bool tail : {false, true}) {
        REQUIRE(pr::micro_cont_ranks_ok(1, sp, tail));
        for (int world = 2; world <= 4; ++world) REQUIRE(pr::micro_cont_ranks_ok(world, sp, tail) == (sp && tail));
    }
}

static void test_wire_flag_and_startup() {
    constexpr uint32_t F = pr::kForwardFlagForcePrefillClass, X = (1u << 20) | (1u << 23);
    REQUIRE(F == (1u << 24));
    REQUIRE(pr::force_prefill_wire_ok(F | 2u, X, 270, 24367) && pr::force_prefill_wire_ok(F | 4u, X, 1024, 40000));
    REQUIRE(pr::force_prefill_wire_ok(F, X, 1, 1));
    REQUIRE(!pr::force_prefill_wire_ok(F, X, 1025, 40000)); // too many rows
    REQUIRE(!pr::force_prefill_wire_ok(F, X, 270, 0));      // not a prefill
    REQUIRE(!pr::force_prefill_wire_ok(F, X, 270, 269));    // more rows than the prompt has
    REQUIRE(!pr::force_prefill_wire_ok(F, X, 0, 100));
    REQUIRE(!pr::force_prefill_wire_ok(F | (1u << 20), X, 270, 24367));
    REQUIRE(!pr::force_prefill_wire_ok(F | (1u << 23), X, 270, 24367));
    // Frames without the bit are never judged.
    REQUIRE(pr::force_prefill_wire_ok(X, X, 16384, 0));
    REQUIRE(pr::force_prefill_rows_ok(270, 24097, 24367) && !pr::force_prefill_rows_ok(271, 24097, 24367));
    REQUIRE(!pr::force_prefill_rows_ok(1, -1, 10));

    // A rank that disagrees about the toggle gets another digest and the boot fails.
    const uint64_t off = pr::startup_proto_tag(2, true, true, true), on = pr::startup_proto_tag(2, true, true, true, true);
    REQUIRE(on != off && off == pr::startup_proto_tag(2, true, true, true, false));
    REQUIRE(((on >> 8) & 0xFFULL) == pr::kResumeProtoVersion && pr::kResumeProtoVersion >= 8ULL);
    REQUIRE(pr::startup_proto_tag(0) == 0ULL);
    // Every combination of resume level and share/park/inflight/micro has its own tag. In-flight
    // sharing needs a resume level: at level 0 it changes nothing and so does its bit.
    std::set<uint64_t> tags;
    for (int32_t level : {0, 1, 2}) {
        for (uint32_t m = 0; m < 16u; ++m) {
            const bool inflight = (m & 4u) != 0u;
            if (level == 0 && inflight) continue;
            tags.insert(pr::startup_proto_tag(level, (m & 1u) != 0u, (m & 2u) != 0u, inflight, (m & 8u) != 0u));
        }
    }
    REQUIRE(tags.size() == 8u + 16u + 16u);
    ds41::StartupAgreement r[4];
    for (int i = 0; i < 4; ++i) {
        r[i] = ds41::StartupAgreement{};
        r[i].world_size = 4;
        r[i].binary_digest_u64 = on;
    }
    const uint64_t agreed = ds41::startup_agreement_digest_u64(r[0]);
    REQUIRE(ds41::startup_agreement_digest_u64(r[3]) == agreed);
    r[3].binary_digest_u64 = off;
    REQUIRE(ds41::startup_agreement_digest_u64(r[3]) != agreed);
    std::string err;
    REQUIRE(!ds41::verify_cluster_agreement(r, 4, &err) && err.find("binary_digest_u64") != std::string::npos);
}

// Row model for text. A chunk of m > 1,024 rows writes rows of its dispatch class, a smaller one rows
// of a full chunk's class (that these kernels agree is what the GPU tests show).
static void write_rows(std::vector<uint32_t>& rows, int32_t at, int32_t m, const pr::DispatchThresholds& th) {
    rows.resize(static_cast<size_t>(at + m));
    std::fill(rows.begin() + at, rows.end(), pr::dispatch_class(m <= pr::kBinvSmallMaxM ? C : m, th));
}
static std::vector<uint32_t> cold_rows(int32_t P, const pr::DispatchThresholds& th) {
    std::vector<uint32_t> rows;
    for (int32_t at = 0; at < P; at += C) write_rows(rows, at, std::min(C, P - at), th);
    return rows;
}

static void test_fuzz(const pr::DispatchThresholds& th) {
    std::mt19937 rng(20261221u);
    int forced = 0, boundary = 0, crossing = 0, inside = 0, refused = 0, long_refused = 0, long_ok = 0;
    for (int it = 0; it < 4000; ++it) {
        int32_t hit = 1 + static_cast<int32_t>(rng() % 70000);
        if (rng() % 3 == 0) hit = C * (1 + static_cast<int32_t>(rng() % 3)) + static_cast<int32_t>(rng() % 1100);
        if (rng() % 8 == 0) hit = C * (1 + static_cast<int32_t>(rng() % 3));
        pr::Provenance pv = cold_prov(hit, th);
        std::vector<uint32_t> rows = cold_rows(hit, th);
        for (int turn = 0; turn < 12; ++turn) {
            const int32_t n = (rng() % 8 == 0) ? 1025 + static_cast<int32_t>(rng() % 20000)
                                               : 1 + static_cast<int32_t>(rng() % 1024);
            // Now and then a retry from inside the parked rows (an earlier prompt end).
            if (rng() % 10 == 0 && hit > 2000) {
                hit -= static_cast<int32_t>(rng() % 900);
                rows.resize(static_cast<size_t>(hit));
            }
            const int32_t P = hit + n;
            const std::vector<uint32_t> cold = cold_rows(P, th);
            pv.adopt_checkpoint(hit);
            const auto g = gate(hit, P, pv, true, 0, th);
            if (!g.allowed()) {
                ++(n <= pr::kBinvSmallMaxM ? refused : long_refused);
                if (n <= pr::kBinvSmallMaxM) { // the refusal was needed: the rows would differ from the cold ones
                    const int32_t b = ((P - 1) / C) * C;
                    std::vector<uint32_t> x = rows;
                    write_rows(x, hit, hit < b ? b - hit : n, th);
                    if (hit < b) write_rows(x, b, P - b, th);
                    REQUIRE(x != cold);
                }
                pv = cold_prov(P, th);
                rows = cold;
                hit = P;
                continue;
            }
            REQUIRE(g.micro == (n <= pr::kBinvSmallMaxM));
            REQUIRE(!g.force_prefill_class || (g.micro && pr::force_prefill_rows_ok(g.first_chunk, hit, static_cast<uint64_t>(P))));
            int32_t at = hit, m = g.first_chunk;
            if (g.micro && at + m < P) ++crossing;
            if (g.force_prefill_class && P - (P - 1) / C * C <= pr::kBinvSmallMaxM && at + m == P) ++inside;
            if (g.micro) ++(g.force_prefill_class ? forced : boundary); else ++long_ok;
            while (at < P) {
                write_rows(rows, at, m, th);
                pv.observe_prefill_chunk(at, m, P, C, th, true);
                at += m;
                m = std::min(C, P - at);
            }
            REQUIRE(rows == cold);
            hit = P;
        }
    }
    REQUIRE(forced > 1000 && boundary > 100 && crossing > 100 && inside > 100 && long_ok > 100 && long_refused > 100);
    REQUIRE(th.kernel_min_m == pr::kDefaultClassMinRows ? refused == 0 : refused > 1000);
    std::printf("  micro fuzz, class from %d rows: %d forced (%d inside a small last chunk), %d at a boundary, %d crossing, "
                "%d refused; long: %d taken, %d refused\n",
                th.kernel_min_m, forced, inside, boundary, crossing, refused, long_ok, long_refused);
}

// Waiting for a live donor uses a prediction that knows forced chunks only: low by at most one small
// last chunk, never high.
static void test_prediction_is_never_high() {
    std::mt19937 rng(7u);
    int low = 0;
    for (int it = 0; it < 4000; ++it) {
        const int32_t P = 1 + static_cast<int32_t>(rng() % ((it & 1) ? 70000 : 1500)) + ((it & 1) ? 0 : 2 * C - 200);
        const pr::Provenance real = cold_prov(P, kTh1025);
        const int32_t predicted = pr::predict_prompt_provenance({}, 0, 0, P, C, kTh1025).relaxed_end;
        REQUIRE(predicted <= real.relaxed_end && real.relaxed_end == P && P - predicted <= pr::kBinvSmallMaxM);
        low += predicted < P;
    }
    REQUIRE(low > 100);
}

int main() {
    test_wire_flag_and_startup();
    unsetenv("DS41_PREFIX_CLASS_MIN_M");
    REQUIRE(pr::with_class_min({}, pr::class_min_override_from_env()).kernel_min_m == kTh1025.kernel_min_m);
    test_small_final_chunk();
    test_class_min_m();
    test_prediction_is_never_high();
    for (const pr::DispatchThresholds& th : {kTh, kTh1025}) {
        g_th = th;
        test_class_rule();
        test_boundary_crossing();
        test_multi_turn();
        test_band_multi_turn();
        test_provenance_guards();
        test_toggle_and_images();
        test_fuzz(th);
    }
    REQUIRE(shipped_class());
    std::printf("test_prefix_micro_cont_host: OK\n");
    return 0;
}
