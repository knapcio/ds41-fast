// ============================================================================
// tests/test_p17e_binv_roush_host.cpp — Pass 17E Host Unit Tests
//   Verifies host-safe compilation (-Wall -Wextra -Werror) of:
//     1. DS41_BINV_COSCHED_ROUTER_SHARED gate & 192-CTA grid spec (M = 1..16)
//     2. DS41_DECODE_MOE_LPT_EARLY_W2 gate & bounded early W2 policy
//     3. CPU state-machine simulation of non-blocking early W2 admission for
//        both Lock-Free (INPLACE_TICKET=false) and In-Place Ticket (=true)
// ============================================================================

#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_lpt.cuh"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

namespace {

void test_binv_cosched_policy_and_grid() {
    using namespace ds41::decode_fused;

    assert(kBinvCoschedMaxM == 48);
    assert(kBinvCoschedRouterCtas == 48);

    // Env parser checks (default ON)
    assert(parse_binv_cosched_router_shared(nullptr) == true);
    assert(parse_binv_cosched_router_shared("") == true);
    assert(parse_binv_cosched_router_shared("1") == true);
    assert(parse_binv_cosched_router_shared("on") == true);
    assert(parse_binv_cosched_router_shared("true") == true);
    assert(parse_binv_cosched_router_shared("0") == false);
    assert(parse_binv_cosched_router_shared("off") == false);
    assert(parse_binv_cosched_router_shared("OFF") == false);
    assert(parse_binv_cosched_router_shared("false") == false);
    assert(parse_binv_cosched_router_shared("no") == false);

    assert(binv_cosched_router_shared_enabled(1) == true);
    assert(binv_cosched_router_shared_enabled(0) == false);

    // Grid spec checks across M = 0..64
    for (int m = 0; m <= 64; ++m) {
        const auto s = compute_binv_cosched_grid(m, 576, 5120);
        if (m >= 1 && m <= kBinvCoschedMaxM) {
            assert(s.valid);
            assert(s.router_ctas == 48);
            assert(s.shared_ctas == 144);
            assert(s.total_ctas == 192);
            const int exp_msmem = (m <= 8) ? 8 : ((m <= 16) ? 16 : ((m <= 32) ? 32 : 48));
            assert(s.m_smem == exp_msmem);
        } else {
            assert(!s.valid);
            assert(s.total_ctas == 0);
        }
    }

    // Invalid shapes fail closed
    assert(!compute_binv_cosched_grid(6, 0, 5120).valid);
    assert(!compute_binv_cosched_grid(6, 560, 5120).valid);  // not multiple of 32
    assert(!compute_binv_cosched_grid(6, 576, 256).valid);   // K not multiple of 512
    assert(!compute_binv_cosched_grid(6, 576, 5120, 256).valid);
    // Valid alternate multiple-of-32 I_shared
    const auto s512 = compute_binv_cosched_grid(8, 512, 5120);
    assert(s512.valid && s512.router_ctas == 48 && s512.shared_ctas == 128 && s512.total_ctas == 176 && s512.m_smem == 8);
}

// DS41_TP3_ROUTER_ONE_WAVE: width 768 gets a grid that fits on 48 SMs at once, width 576 never changes.
void test_one_wave_grid() {
    using namespace ds41::decode_fused;

    assert(parse_router_one_wave(nullptr) == 3u && parse_router_one_wave("") == 3u);
    for (unsigned v = 0; v <= 3u; ++v) {
        const char text[] = {static_cast<char>('0' + v), '\0'};
        assert(parse_router_one_wave(text) == v);
    }
    for (const char* bad : {"4", "9", "-1", "01", "10", "on", " 1"}) assert(parse_router_one_wave(bad) == 0u);

    // Shared memory of one CTA as the kernel declares it: two or three stages of A and B rows with their scales.
    const auto smem = [](int stages, int rows, int cols, int step) {
        return (stages * ((rows + cols) * step * 32 + (rows + 1) * step) + 15) / 16 * 16 + 4;
    };
    constexpr int kSms = 48, kSmemPerSm = 100 * 1024;
    for (int m = 0; m <= 64; ++m) {
        for (unsigned mask = 0; mask <= 3u; ++mask) {
            for (int width : {512, 576, 1152, 2304})
                assert(binv_cosched_grid_for(compute_binv_cosched_grid(m, width, 5120), mask) == CoschedGrid::Base);
            const auto s576 = compute_binv_cosched_grid(m, 576, 5120);
            assert(binv_cosched_ctas(s576, CoschedGrid::Base) == s576.total_ctas);

            const auto s = compute_binv_cosched_grid(m, 768, 5120);
            const CoschedGrid g = binv_cosched_grid_for(s, mask);
            const int ctas = binv_cosched_ctas(s, g);
            if (m >= 1 && m <= 16 && (mask & 1u)) {
                assert(g == CoschedGrid::Five && ctas == 240 && ctas == 5 * kSms);
                assert(5 * (m <= 8 ? smem(2, 8, 8, 16) : smem(3, 16, 8, 8)) <= kSmemPerSm);
            } else if (m >= 17 && m <= 32 && (mask & 2u)) {
                assert(g == CoschedGrid::Wide16 && ctas == 144 && ctas == 3 * kSms);
                assert(3 * smem(2, 32, 16, 8) <= kSmemPerSm && 5 * smem(2, 32, 8, 8) > kSmemPerSm);
            } else {
                assert(g == CoschedGrid::Base && ctas == s.total_ctas);
            }
        }
    }
    // As ptxas reports them.
    assert(smem(2, 8, 8, 16) == 16676 && smem(3, 16, 8, 8) == 18852 && smem(2, 32, 8, 8) == 21012 && smem(2, 32, 16, 8) == 25108);
}

std::string read_source(const char* path) {
    std::ifstream f(path);
    std::stringstream b;
    b << f.rdbuf();
    assert(!b.str().empty());
    return b.str();
}

size_t count_of(const std::string& s, const std::string& what) {
    size_t n = 0;
    for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + 1)) ++n;
    return n;
}

// DS41_ROUTER_SHARED_M32_PDL: only 17..32 rows, only what its bits say, and nothing while it is off.
void test_router_m32_pdl() {
    using namespace ds41::decode_fused;
    namespace m32 = ds41::m32_fast;

    unsigned mask = 99u;
    assert(m32::parse_router_pdl_into(nullptr, mask) && mask == 0u);
    mask = 99u;
    assert(m32::parse_router_pdl_into("", mask) && mask == 0u);
    for (unsigned v = 0; v <= 9u; ++v) {
        const char text[] = {static_cast<char>('0' + v), '\0'};
        const bool good = v <= 7u && v != 4u && v != 6u; // the early trigger alone has no kernel to start
        assert(m32::parse_router_pdl_into(text, mask) == good && mask == (good ? v : 0u));
    }
    for (const char* bad : {"-1", "01", "10", "17", "on", " 1", "1 ", "+1", "0x1"}) {
        mask = 99u;
        assert(!m32::parse_router_pdl_into(bad, mask) && mask == 0u);
    }
    assert(m32::router_pdl_snapshot().known && m32::router_pdl_mask() == 0u); // unset in this process

    for (int m = -1; m <= 200; ++m) {
        for (int over : {-1, 0, 1}) {
            for (unsigned bit : {1u, 2u}) {
                for (unsigned on = 0; on <= 7u; ++on) {
                    const bool got = router_pdl_enabled(m, over, bit, on);
                    const bool in_range = m >= 17 && m <= 32;
                    if (!in_range) assert(got == decode_pdl_enabled(m, over)); // no other row count moves
                    else assert(got == ((on & bit) != 0u && over != 0));       // DS41_DECODE_PDL is unset, so on
                }
                assert(router_pdl_enabled(m, over, bit, 0u) == decode_pdl_enabled(m, over));
            }
        }
        for (unsigned on = 0; on <= 7u; ++on) assert(router_pre_start(m, on) == (m >= 17 && m <= 32 && (on & 5u) == 5u));
        assert(!router_pre_start(m)); // the default
    }

    // DS41_DECODE_PDL=0 wins. It is read once, so ask a process of its own.
    std::fflush(nullptr);
    const pid_t child = fork();
    assert(child >= 0);
    if (child == 0) {
        setenv("DS41_DECODE_PDL", "0", 1);
        const char* const self = std::getenv("TEST_P17E_SELF");
        execl(self, self, "--pdl-off", static_cast<char*>(nullptr));
        _exit(9);
    }
    int status = 0;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);

    // The kernel may touch activations only after the wait. Its two roles have two forms of the start each.
    const std::string fused = read_source("include/ds41_decode_fused.cuh");
    const size_t from = fused.find("void rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel(");
    const size_t to = fused.find("inline cudaError_t launch_binv_cosched_shared_w1w3_plus_router_gemv_p17e(");
    assert(from != std::string::npos && to != std::string::npos && from < to);
    const auto waits_first = [](const std::string& k) {
        size_t starts = 0;
        for (const char* first : {"issue_a_rtr(0, 0);", "issue_a(0, 0);"}) {
            for (size_t at = k.find(first); at != std::string::npos; at = k.find(first, at + 1)) {
                const size_t wait = k.rfind("detail::pdl_wait<USE_PDL>();", at);
                if (wait == std::string::npos) return false;
                const size_t gap = wait + std::strlen("detail::pdl_wait<USE_PDL>();");
                if (k.substr(gap, at - gap).find_first_not_of(" \n") != std::string::npos) return false;
                ++starts;
            }
        }
        return starts == 6; // three stages with one or two tiles, and two stages, in each role
    };
    std::string kernel = fused.substr(from, to - from);
    assert(waits_first(kernel));
    assert(kernel.find("static_assert(!USE_PDL || M_SMEM <= 32") != std::string::npos);
    const size_t wait = kernel.find("detail::pdl_wait<USE_PDL>();\n                issue_a_rtr(0, 0);");
    assert(wait != std::string::npos);
    kernel.erase(wait, std::strlen("detail::pdl_wait<USE_PDL>();")); // this check must see a missing wait
    assert(!waits_first(kernel));

    // The launchers decide with it, the runtime does not override it, and only the attention AllReduce triggers early.
    assert(count_of(fused, "use_pdl = router_pdl_enabled(M, pdl_override, m32_fast::kRouterGridPdl, m32_pdl);") == 1);
    assert(count_of(fused, "use_pdl = router_pdl_enabled(M, pdl_override, m32_fast::kRouterCsrPdl, m32_pdl);") == 1);
    const std::string mesh = read_source("src/engine/06_cluster_mesh.cuh");
    assert(count_of(mesh, "router_pre_start(") == 1);
    const size_t finish = mesh.find("    bool ring_wormhole_finish_fused_mhc_epilogue("), use = mesh.find("router_pre_start(M)");
    const size_t next = mesh.find("\n    bool ", finish + 1);
    assert(finish != std::string::npos && finish < use && use < next);
    const std::string epilogue = read_source("include/ds41_pdl_fused_epilogue.cuh");
    assert(count_of(epilogue, "if (pre_start || (allow_pdl && pdl_enabled_for_m(M))) {") == 1);
    assert(epilogue.find("bool pre_start = false") != std::string::npos);
    // Same bits, same exchanges: not in the startup digest.
    assert(read_source("src/engine/14_c_api.cuh").find("router_pdl") == std::string::npos);
}

int pdl_off_process() {
    using namespace ds41::decode_fused;
    for (int m = 1; m <= 64; ++m) {
        if (router_pdl_enabled(m, -1, 1u, 7u) || router_pdl_enabled(m, -1, 2u, 7u) || router_pre_start(m, 7u)) return 1;
        if (router_pdl_enabled(m, 1, 1u, 7u) != (m <= 32)) return 2; // an explicit request still counts, as up to 16 rows
    }
    return 0;
}

void test_early_w2_policy() {
    using namespace ds41::decode_moe_lpt;

    assert(parse_lpt_early_w2_enabled(nullptr) == true);
    assert(parse_lpt_early_w2_enabled("") == true);
    assert(parse_lpt_early_w2_enabled("1") == true);
    assert(parse_lpt_early_w2_enabled("yes") == true);
    assert(parse_lpt_early_w2_enabled("0") == false);
    assert(parse_lpt_early_w2_enabled("off") == false);
    assert(parse_lpt_early_w2_enabled("false") == false);
    assert(parse_lpt_early_w2_enabled("no") == false);

    // Disabled via override or too-small M/grid
    assert(!compute_lpt_early_w2_policy(8, 144, 0).enabled);
    assert(compute_lpt_early_w2_policy(8, 144, 0).steal_ctas == 0);
    assert(!compute_lpt_early_w2_policy(3, 144, 1).enabled);
    assert(!compute_lpt_early_w2_policy(8, 4, 1).enabled);

    // Enabled: bounded fraction strictly <= grid / 2 (guarantees >= 50% W1W3 progress!)
    for (int grid : {12, 48, 96, 138, 144}) {
        for (int fd : {2, 3, 4, 6}) {
            const auto pol = compute_lpt_early_w2_policy(8, grid, 1, 10, fd);
            assert(pol.enabled);
            assert(pol.k_ready == 10);
            assert(pol.steal_ctas >= 1);
            assert(pol.steal_ctas <= grid / 2);
            assert(pol.steal_ctas < grid);
        }
    }
}

void simulate_early_w2_state_machine(bool inplace_ticket, int n_act, int n_w1_tiles, int n_w2_tiles,
                                     int grid, int k_ready, int steal_ctas) {
    const int total_w1 = n_act * n_w1_tiles;
    const int total_w2 = n_act * n_w2_tiles;
    std::vector<int> w1_seen(static_cast<size_t>(total_w1), 0);
    std::vector<int> w2_seen(static_cast<size_t>(total_w2), 0);
    std::vector<int> exp_done(static_cast<size_t>(n_act), 0);
    std::vector<int> ready_exp(static_cast<size_t>(n_act), 0);
    int ready_tail = 0;
    int w1_ctr = 0;
    int w2_ctr = 0;

    // Interleaved round-robin across simulated CTAs (non-blocking early W2 steals!)
    std::vector<bool> first_w1(static_cast<size_t>(grid), true);
    std::vector<bool> exhausted(static_cast<size_t>(grid), false);
    std::vector<bool> done(static_cast<size_t>(grid), false);
    int active_ctas = grid;
    int early_w2_claims = 0;

    // Reverse LPT order to stress inplace_ticket (ei = n_act - 1 finishes first, ei = 0 finishes last!)
    std::vector<int> lpt_ei(static_cast<size_t>(n_act));
    for (int i = 0; i < n_act; ++i) lpt_ei[static_cast<size_t>(i)] = n_act - 1 - i;

    int safety_steps = 0;
    while (active_ctas > 0) {
        ++safety_steps;
        assert(safety_steps < (total_w1 + total_w2) * 4 + 1000);
        for (int bid = 0; bid < grid; ++bid) {
            if (done[static_cast<size_t>(bid)]) continue;
            const bool can_steal = (steal_ctas > 0 && k_ready > 0 && bid >= grid - steal_ctas);
            const int eff_kr = (k_ready < n_act) ? k_ready : n_act;

            int kind = 0;
            int task = 0;
            int ei_val = 0;
            if (!exhausted[static_cast<size_t>(bid)]) {
                if (first_w1[static_cast<size_t>(bid)]) {
                    task = bid;
                    if (task < total_w1) kind = 1;
                } else {
                    if (can_steal && ready_tail >= eff_kr && w2_ctr < total_w2) {
                        const int slot = w2_ctr / n_w2_tiles;
                        const int enc = inplace_ticket
                            ? (ready_exp[static_cast<size_t>(slot)] ? (slot + 1) : 0)
                            : ready_exp[static_cast<size_t>(slot)];
                        if (enc != 0) {
                            kind = 2;
                            task = w2_ctr++;
                            ei_val = enc - 1;
                            ++early_w2_claims;
                        }
                    }
                    if (kind == 0) {
                        task = grid + (w1_ctr++);
                        if (task < total_w1) kind = 1;
                    }
                }
            }
            if (kind == 0) {
                exhausted[static_cast<size_t>(bid)] = true;
                if (w2_ctr < total_w2) {
                    const int slot = w2_ctr / n_w2_tiles;
                    const int enc = inplace_ticket
                        ? (ready_exp[static_cast<size_t>(slot)] ? (slot + 1) : 0)
                        : ready_exp[static_cast<size_t>(slot)];
                    if (enc != 0) {
                        kind = 3;
                        task = w2_ctr++;
                        ei_val = enc - 1;
                    } else {
                        // Phase-2 wait on not-yet-ready expert: yield to remaining W1W3 CTAs
                        first_w1[static_cast<size_t>(bid)] = false;
                        continue;
                    }
                }
            }

            first_w1[static_cast<size_t>(bid)] = false;
            if (kind == 0) {
                done[static_cast<size_t>(bid)] = true;
                --active_ctas;
            } else if (kind == 1) {
                ++w1_seen[static_cast<size_t>(task)];
                const int lpt_idx = task / n_w1_tiles;
                const int ei = lpt_ei[static_cast<size_t>(lpt_idx)];
                if (++exp_done[static_cast<size_t>(ei)] == n_w1_tiles) {
                    if (inplace_ticket) {
                        ready_exp[static_cast<size_t>(ei)] = 1;
                        ++ready_tail;
                    } else {
                        ready_exp[static_cast<size_t>(ready_tail++)] = ei + 1;
                    }
                }
            } else {
                const int nt = task % n_w2_tiles;
                const int canonical_task = ei_val * n_w2_tiles + nt;
                assert(exp_done[static_cast<size_t>(ei_val)] == n_w1_tiles);
                ++w2_seen[static_cast<size_t>(canonical_task)];
            }
        }
    }

    for (int t = 0; t < total_w1; ++t) assert(w1_seen[static_cast<size_t>(t)] == 1);
    for (int t = 0; t < total_w2; ++t) assert(w2_seen[static_cast<size_t>(t)] == 1);
    if (!inplace_ticket && steal_ctas > 0 && n_act > k_ready && total_w1 > grid * 2) {
        assert(early_w2_claims > 0);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--pdl-off") == 0) return pdl_off_process();
    for (const char* v : {"DS41_DECODE_PDL", "DS41_ROUTER_SHARED_M32_PDL"}) unsetenv(v);
    setenv("TEST_P17E_SELF", argv[0], 1);
    test_binv_cosched_policy_and_grid();
    test_one_wave_grid();
    test_router_m32_pdl();
    test_early_w2_policy();

    // Stress both Lock-Free (INPLACE_TICKET=false) and In-Place Ticket (=true)
    for (bool inp : {false, true}) {
        simulate_early_w2_state_machine(inp, 1,  18, 80, 80,  8, 20);
        simulate_early_w2_state_machine(inp, 6,  18, 80, 144, 4, 36);
        simulate_early_w2_state_machine(inp, 24, 18, 80, 144, 8, 36);
        simulate_early_w2_state_machine(inp, 48, 18, 80, 144, 8, 48);
        simulate_early_w2_state_machine(inp, 96, 18, 80, 144, 12, 36);
        simulate_early_w2_state_machine(inp, 48, 18, 80, 144, 0, 0);
    }

    std::printf("[PASS] test_p17e_binv_roush_host (BINV=1 192-CTA grid spec, env gates, and early W2 state-machine coverage)\n");
    return 0;
}
