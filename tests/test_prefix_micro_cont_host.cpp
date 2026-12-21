// tests/test_prefix_micro_cont_host.cpp: DS41_PREFIX_MICRO_CONT, continuations of 1..1,024 rows from
// a prompt-end checkpoint (ds41::prefix_resume::micro_continuation_gate).
//
// The rule: every row, kept or recomputed, has the kernel class of the cold chunk that covers it.
// The fuzz checks it with a model that remembers the class of each row. Everything runs with the
// compiled 4,096-row class and with the shipped DS41_PREFIX_CLASS_MIN_M=1025. Bit-exactness of the
// forced kernels themselves needs a GPU: make test-prefix-micro-cont-gpu.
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
static pr::DispatchThresholds g_th{}; // main() runs the tests for each class
static bool shipped_class() { return g_th.kernel_min_m == pr::kDefaultClassMinRows; }

static pr::Provenance cold_prov(int32_t P) {
    pr::Provenance pv;
    for (int32_t pos = 0; pos < P; pos += C) pv.observe_prefill_chunk(pos, std::min(C, P - pos), P, C, g_th);
    return pv;
}
static pr::CkptGateResult gate(int32_t hit, int32_t P, const pr::Provenance& pv, bool on = true, int32_t ckpt = 0) {
    return pr::checkpoint_gate(ckpt, hit, P, C, pv, g_th, on);
}
// Runs the admitted continuation as the engine does and returns its first-chunk decision.
static pr::CkptGateResult take(pr::Provenance& pv, int32_t hit, int32_t P) {
    pv.adopt_checkpoint(hit);
    const auto g = gate(hit, P, pv);
    REQUIRE(g.allowed() && g.micro && g.first_chunk >= 1 && g.first_chunk <= pr::kBinvSmallMaxM);
    pv.observe_prefill_chunk(hit, g.first_chunk, P, C, g_th, g.force_prefill_class);
    for (int32_t at = hit + g.first_chunk; at < P; at += C) pv.observe_prefill_chunk(at, std::min(C, P - at), P, C, g_th);
    return g;
}

static void test_class_rule() {
    // The class follows the cold run's last chunk, not the rows of the continuation.
    const auto a = gate(16384 + 500, 16384 + 770, cold_prov(16384 + 500));
    REQUIRE(a.allowed() && a.micro && !a.force_prefill_class && a.first_chunk == 270);
    const auto b = gate(20480, 20480 + 270, cold_prov(20480));
    REQUIRE(b.allowed() && b.micro && b.force_prefill_class && b.first_chunk == 270);
    for (int32_t n : {1, 16, 64, 270, 512, 1024}) {
        for (int32_t hit : {20480, 24097}) {
            const auto g = gate(hit, hit + n, cold_prov(hit));
            REQUIRE(g.allowed() && g.force_prefill_class && g.first_chunk == n);
        }
        // Exact chunk boundary: the continuation is the cold run's own last chunk.
        const auto e = gate(C, C + n, cold_prov(C));
        REQUIRE(e.allowed() && !e.force_prefill_class && e.first_chunk == n);
        // 17,000 = 16,384 + 616: small class up to 408 more rows, then a cold final chunk of
        // 1,025..1,640 rows. That is neither class with 4,096. With 1,025 it is the full class, but
        // the 616 kept rows are not.
        const auto s = gate(17000, 17000 + n, cold_prov(17000));
        if (n <= 408) REQUIRE(s.allowed() && !s.force_prefill_class && s.first_chunk == n);
        else          REQUIRE(s.verdict == (shipped_class() ? G::kProvenance : G::kColdFinalClass));
    }
    REQUIRE(gate(17000, 17408, cold_prov(17000)).allowed());
    REQUIRE(!gate(17000, 17409, cold_prov(17000)).allowed());
    for (int32_t f : {1025, 1295, 2600, 4000}) { // rows of the parked prompt's last chunk
        const auto x = gate(C + f, C + f + 90, cold_prov(C + f));
        if (shipped_class()) {
            REQUIRE(x.allowed() && x.force_prefill_class && x.first_chunk == 90);
        } else { // cold final chunks of 1,025..4,095 rows are refused
            REQUIRE(x.verdict == G::kColdFinalClass);
        }
    }
    // The cold final chunk grew into the full class. Were the kept rows written in it too?
    REQUIRE(gate(C + 4000, C + 4096, cold_prov(C + 4000)).verdict == (shipped_class() ? G::kAllow : G::kProvenance));
    REQUIRE(gate(C + 1024, C + 1025, cold_prov(C + 1024)).verdict == (shipped_class() ? G::kProvenance : G::kColdFinalClass));
    REQUIRE(gate(C + 4096, C + 4097, cold_prov(C + 4096)).force_prefill_class);
    // 1,025 rows are not a micro-continuation: the ordinary rule decides, by the class.
    const auto over = gate(24097, 24097 + 1025, cold_prov(24097));
    REQUIRE(!over.micro && !over.force_prefill_class && over.allowed() == shipped_class());
    // Prompts shorter than one chunk follow the same rule with B = 0.
    REQUIRE(gate(500, 770, cold_prov(500)).allowed() && !gate(500, 770, cold_prov(500)).force_prefill_class);
    REQUIRE(gate(8000, 8270, cold_prov(8000)).force_prefill_class);
}

static void test_boundary_crossing() {
    // 32,000 -> 32,868 crosses 32,768: 768 forced rows, then the cold run's own 100-row chunk.
    pr::Provenance pv = cold_prov(32000);
    const auto g = take(pv, 32000, 32868);
    REQUIRE(g.force_prefill_class && g.first_chunk == 768);
    REQUIRE(pv.relaxed_end == 2 * C && pv.small_start == 2 * C && pv.small_end == 32868);
    const auto g2 = take(pv, 32868, 33138);
    REQUIRE(!g2.force_prefill_class && g2.first_chunk == 270 && pv.small_end == 33138);
    // A prompt that ends on the boundary does not cross it.
    const auto on = gate(32498, 2 * C, cold_prov(32498));
    REQUIRE(on.allowed() && on.force_prefill_class && on.first_chunk == 270);
}

static void test_multi_turn() {
    // Agent loop: every turn adds 270 rows. relaxed_end must follow, or turn 3 would be refused.
    pr::Provenance pv = cold_prov(24097);
    int32_t hit = 24097;
    for (int t = 0; t < 30; ++t) {
        const auto g = take(pv, hit, hit + 270);
        REQUIRE(g.force_prefill_class && g.first_chunk == 270);
        hit += 270;
        REQUIRE(pv.relaxed_end == hit && pv.small_end == 0);
    }
    // A long continuation from the last checkpoint keeps the old rule and its provenance.
    pv.adopt_checkpoint(hit);
    REQUIRE(gate(hit, hit + 5000, pv).allowed() && !gate(hit, hit + 5000, pv).micro);
    // Small class: turns extend the recorded rows until the cold chunk would exceed 1,024 rows.
    pr::Provenance s = cold_prov(17000);
    REQUIRE(s.relaxed_end == C && s.small_start == C && s.small_end == 17000);
    REQUIRE(!take(s, 17000, 17100).force_prefill_class);
    REQUIRE(!take(s, 17100, 17408).force_prefill_class && s.small_end == 17408 && s.relaxed_end == C);
    REQUIRE(!gate(17408, 17409, s).allowed());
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
        REQUIRE(pv.relaxed_end == hit && pv.small_end == 0);
    }
    pv.adopt_checkpoint(hit);
    const auto g = gate(hit, hit + 1500, pv);
    REQUIRE(g.allowed() && !g.micro && !g.force_prefill_class && g.first_chunk == 1500);
}

static void test_provenance_guards() {
    // An unknown chunk history (NVMe restore, batched prefill) admits nothing but a chunk boundary.
    pr::Provenance none;
    REQUIRE(gate(24097, 24367, none).verdict == G::kProvenance);
    REQUIRE(gate(500, 770, none).verdict == G::kProvenance);
    pr::Provenance nvme = cold_prov(17000);
    nvme.clear_small();
    REQUIRE(gate(17000, 17270, nvme).verdict == G::kProvenance);
    // Without the force flag a small chunk never extends relaxed_end; above 1,024 rows the flag is moot.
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
    // Adoption at a shorter checkpoint truncates the small range; at or below its start it is gone.
    pr::Provenance s = cold_prov(17000);
    s.adopt_checkpoint(16900);
    REQUIRE(s.small_start == C && s.small_end == 16900);
    s.adopt_checkpoint(C);
    REQUIRE(s.small_start == 0 && s.small_end == 0);
    // A large or forced chunk over small rows drops them.
    s = cold_prov(17000);
    s.observe_prefill_chunk(C, 5000, C + 5000, C, g_th);
    REQUIRE(s.small_end == 0 && s.relaxed_end == C + 5000);
    // The finish-end checkpoint holds decode-written rows.
    REQUIRE(gate(24097, 24367, cold_prov(24097), true, 1).verdict == G::kNotPromptEnd);
}

static void test_toggle_and_images() {
    // Off (the default): the same answers as before, and the old signature stays valid.
    for (int32_t hit : {500, 16384, 17000, 20480, 24097, 32000}) {
        for (int32_t n : {1, 16, 64, 270, 512, 1024}) {
            const auto off = gate(hit, hit + n, cold_prov(hit), false);
            const auto old = pr::checkpoint_gate(0, hit, hit + n, C, cold_prov(hit), g_th);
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

    unsetenv("DS41_PREFIX_MICRO_CONT");
    REQUIRE(!pr::micro_cont_enabled_from_env());
    for (const char* v : {"0", "", "yes", "10"}) {
        setenv("DS41_PREFIX_MICRO_CONT", v, 1);
        REQUIRE(!pr::micro_cont_enabled_from_env());
    }
    setenv("DS41_PREFIX_MICRO_CONT", "1", 1);
    REQUIRE(pr::micro_cont_enabled_from_env());
    unsetenv("DS41_PREFIX_MICRO_CONT");
    REQUIRE(pr::micro_cont_supported(true, true, true, false));
    REQUIRE(!pr::micro_cont_supported(false, true, true, false) && !pr::micro_cont_supported(true, false, true, false));
    REQUIRE(!pr::micro_cont_supported(true, true, false, false) && !pr::micro_cont_supported(true, true, true, true));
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

// Row model. A chunk of m rows writes rows of class kSmall (<= 1,024), of the class of dispatch_class
// otherwise, or of the full class when forced.
static uint32_t chunk_class(int32_t m, bool forced) {
    constexpr uint32_t kSmall = 1000u;
    if (forced) return pr::dispatch_class(C, g_th);
    return m <= pr::kBinvSmallMaxM ? kSmall : pr::dispatch_class(m, g_th);
}
static void write_rows(std::vector<uint32_t>& rows, int32_t at, int32_t m, bool forced) {
    rows.resize(static_cast<size_t>(at + m));
    std::fill(rows.begin() + at, rows.end(), chunk_class(m, forced));
}
static std::vector<uint32_t> cold_rows(int32_t P) {
    std::vector<uint32_t> rows;
    for (int32_t at = 0; at < P; at += C) write_rows(rows, at, std::min(C, P - at), false);
    return rows;
}

static void test_fuzz() {
    std::mt19937 rng(20261221u);
    int forced = 0, small = 0, crossing = 0, refused = 0, long_ok = 0;
    for (int it = 0; it < 4000; ++it) {
        int32_t hit = 1 + static_cast<int32_t>(rng() % 70000);
        if (rng() % 3 == 0) hit = C * (1 + static_cast<int32_t>(rng() % 3)) + static_cast<int32_t>(rng() % 1100);
        pr::Provenance pv = cold_prov(hit);
        std::vector<uint32_t> rows = cold_rows(hit);
        for (int turn = 0; turn < 12; ++turn) {
            const int32_t n = (rng() % 8 == 0) ? 1025 + static_cast<int32_t>(rng() % 20000)
                                               : 1 + static_cast<int32_t>(rng() % 1024);
            // Now and then a retry from inside the parked rows (an earlier prompt end).
            if (rng() % 10 == 0 && hit > 2000) {
                hit -= static_cast<int32_t>(rng() % 900);
                rows.resize(static_cast<size_t>(hit));
            }
            const int32_t P = hit + n;
            pv.adopt_checkpoint(hit);
            const auto g = gate(hit, P, pv);
            if (!g.allowed()) {
                ++refused;
                pv = cold_prov(P);
                rows = cold_rows(P);
                hit = P;
                continue;
            }
            REQUIRE(g.micro == (n <= pr::kBinvSmallMaxM));
            REQUIRE(!g.force_prefill_class || (g.micro && pr::force_prefill_rows_ok(g.first_chunk, hit, static_cast<uint64_t>(P))));
            int32_t at = hit, m = g.first_chunk;
            bool f = g.force_prefill_class;
            if (g.micro && at + m < P) ++crossing;
            if (g.micro) ++(f ? forced : small); else ++long_ok;
            while (at < P) {
                write_rows(rows, at, m, f);
                pv.observe_prefill_chunk(at, m, P, C, g_th, f);
                at += m;
                m = std::min(C, P - at);
                f = false;
            }
            REQUIRE(rows == cold_rows(P));
            hit = P;
        }
    }
    REQUIRE(forced > 1000 && small > 1000 && crossing > 100 && refused > 100 && long_ok > 100);
    std::printf("  micro fuzz: %d forced, %d small, %d crossing, %d long, %d refused\n", forced, small, crossing, long_ok, refused);
}

int main() {
    test_wire_flag_and_startup();
    unsetenv("DS41_PREFIX_CLASS_MIN_M");
    for (const pr::DispatchThresholds& th : {pr::DispatchThresholds{}, pr::with_class_min({}, pr::class_min_override_from_env())}) {
        g_th = th;
        test_class_rule();
        test_boundary_crossing();
        test_multi_turn();
        test_band_multi_turn();
        test_provenance_guards();
        test_toggle_and_images();
        test_fuzz();
    }
    REQUIRE(shipped_class());
    std::printf("test_prefix_micro_cont_host: OK\n");
    return 0;
}
