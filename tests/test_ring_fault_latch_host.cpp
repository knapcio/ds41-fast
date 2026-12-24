// The fault word of the GPU ring keeps the first cause when the mesh is poisoned (issue #61).
//
// A send-credit wait that times out on the GPU latches kRingStatusTimeout. The next Direct-MR call on the host sees it
// and poisons the mesh. That used to OR kRingStatusTransportFailed into the word: 5 became 7, which is no code, and 1
// or 2 became 3, which blames the network. The log then said only that the call had failed.
//
// Runs the methods of ClusterMesh that ship (tests/cut_ctrl_mesh.awk cuts them out), no GPU.
#include "ds41_config.h"
#include "ds41_gpu_direct_ring.hpp"

#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace ds41::comm;

static int g_checks = 0;
static int g_failures = 0;
#define CHECK(cond, ...)                                             \
    do {                                                             \
        ++g_checks;                                                  \
        if (!(cond)) {                                               \
            ++g_failures;                                            \
            std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__);       \
            std::printf(__VA_ARGS__);                                \
            std::printf("\n");                                       \
        }                                                            \
    } while (0)

namespace {

struct FakeAlloc {
    GpuDirectRingControl ctrl{};
    bool allocated = true;
    bool is_allocated() const noexcept { return allocated; }
    GpuDirectRingControl* control_host() noexcept { return allocated ? &ctrl : nullptr; }
};
struct FakeProxy {
    std::atomic<int> stops{0};
    void stop() noexcept { ++stops; }
};
struct FakeLink {
    bool poisoned = false;
    bool is_poisoned() const noexcept { return poisoned; }
};

struct Mesh {
#include "prefill_ctrl_fault.inc"

    int rank_ = 1;
    int world_size_ = 4;
    std::atomic<bool> poisoned_{false};
    std::atomic<bool> ring_fault_logged_{false};
    bool ring_direct_enabled_ = true;
    bool ring_ops_pending_ = true;
    int rank0_ctrl_fd_ = -1;
    std::array<int, ds41::kWorldSize> worker_ctrl_fds_{-1, -1, -1, -1};
    std::array<std::unique_ptr<FakeLink>, ds41::kWorldSize> peer_links_{};
    FakeAlloc ring_alloc_{};
    FakeProxy ring_proxy_{};
};

// stderr of `fn`
template <typename Fn>
std::string logged(Fn&& fn) {
    std::fflush(stderr);
    std::FILE* tmp = std::tmpfile();
    const int saved = ::dup(STDERR_FILENO);
    if (!tmp || saved < 0 || ::dup2(::fileno(tmp), STDERR_FILENO) < 0) return "no capture";
    fn();
    std::fflush(stderr);
    (void)::dup2(saved, STDERR_FILENO);
    ::close(saved);
    std::string out;
    std::rewind(tmp);
    for (int c = std::fgetc(tmp); c != EOF; c = std::fgetc(tmp)) out.push_back(static_cast<char>(c));
    std::fclose(tmp);
    return out;
}

int count(const std::string& s, const std::string& what) {
    int n = 0;
    for (size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + what.size())) ++n;
    return n;
}

const char* const kNames[6] = {"none (0)", "invalid op (1)", "invalid bounds (2)", "transport failed (3)", "shutdown (4)", "timeout (5)"};

// Every way to poison the mesh, after every possible first fault.
void test_first_cause_stays() {
    for (uint32_t code = 0u; code <= kRingStatusTimeout; ++code) {
        for (int way = 0; way < 3; ++way) {
            auto m = std::make_unique<Mesh>();
            m->ring_alloc_.ctrl.fault = code;
            m->ring_alloc_.ctrl.gpu_seq_counter = 4711u;
            const std::string log = logged([&] {
                if (way == 0) m->quiesce_and_poison_ring();
                if (way == 1) m->abort_after_vision_fault();
                if (way == 2) {
                    // the call that finds the fault, then the teardown that follows it
                    m->quiesce_and_poison_ring();
                    m->abort_after_vision_fault();
                    m->quiesce_and_poison_ring();
                }
            });
            const uint32_t want = code != 0u ? code : kRingStatusTransportFailed;
            const uint32_t got = m->ring_alloc_.ctrl.fault;
            CHECK(got == want, "code=%u way=%d: fault word is %u, want %u", code, way, got, want);
            CHECK(m->poisoned_.load(), "code=%u way=%d: mesh must be poisoned", code, way);
            CHECK(count(log, "ring poisoned") == 1, "code=%u way=%d: want one report, log: %s", code, way, log.c_str());
            CHECK(count(log, std::string("first fault: ") + kNames[code]) == 1, "code=%u way=%d: log: %s", code, way, log.c_str());
            CHECK(count(log, "rank=1") == 1 && count(log, "4711") == 1, "code=%u way=%d: log: %s", code, way, log.c_str());
            if (way != 1) CHECK(m->ring_proxy_.stops.load() > 0 && !m->ring_direct_enabled_, "way=%d: proxy must stop", way);
        }
    }
}

void test_check_ring_fault() {
    auto healthy = std::make_unique<Mesh>();
    const std::string quiet = logged([&] {
        CHECK(healthy->check_ring_fault(), "a healthy ring must pass");
        CHECK(healthy->check_ring_fault(/*from_bg_thread=*/true), "a healthy ring must pass");
    });
    CHECK(quiet.empty() && healthy->ring_alloc_.ctrl.fault == 0u && !healthy->poisoned_.load(), "healthy: log: %s", quiet.c_str());

    auto m = std::make_unique<Mesh>();
    m->ring_alloc_.ctrl.fault = kRingStatusTimeout;
    (void)logged([&] {
        CHECK(!m->check_ring_fault(/*from_bg_thread=*/true), "a fault must be reported");
        CHECK(!m->check_ring_fault(), "a fault must be reported");
    });
    CHECK(m->ring_alloc_.ctrl.fault == kRingStatusTimeout, "fault word is %u, want 5", m->ring_alloc_.ctrl.fault);
}

void test_without_ring_and_closed_sockets() {
    auto m = std::make_unique<Mesh>();
    m->ring_alloc_.allocated = false;
    int sv[2] = {-1, -1};
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
    m->rank0_ctrl_fd_ = sv[0];
    (void)logged([&] { m->abort_after_vision_fault(); });
    char c = 0;
    CHECK(m->poisoned_.load() && m->rank0_ctrl_fd_ == -1, "the control socket must be closed");
    CHECK(::read(sv[1], &c, 1) == 0, "the peer must see the end of the stream");
    ::close(sv[1]);
}

// The engine thread and an Engram thread can find the fault at the same time.
void test_two_threads() {
    for (int trial = 0; trial < 200; ++trial) {
        auto m = std::make_unique<Mesh>();
        const std::string log = logged([&] {
            std::vector<std::thread> ts;
            for (int i = 0; i < 4; ++i) ts.emplace_back([&] { m->abort_after_vision_fault(); });
            for (auto& t : ts) t.join();
        });
        CHECK(m->ring_alloc_.ctrl.fault == kRingStatusTransportFailed && count(log, "ring poisoned") == 1,
              "trial %d: fault=%u log: %s", trial, m->ring_alloc_.ctrl.fault, log.c_str());
    }
}

} // namespace

int main() {
    test_first_cause_stays();
    test_check_ring_fault();
    test_without_ring_and_closed_sockets();
    test_two_threads();
    std::printf("%s test_ring_fault_latch_host (%d checks, %d failures)\n", g_failures ? "[FAIL]" : "[PASS]", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
