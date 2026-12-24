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
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace ds41::comm;

// Compiles the SparkNet branch of check_ring_fault() in, against FakeSparknet.
#undef DS41_HAS_SPARKNET
#define DS41_HAS_SPARKNET 1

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
struct FakeSparknet {
    bool on = false;
    bool ok = true;
    bool active() const noexcept { return on; }
    bool healthy() const noexcept { return ok; }
};

struct Mesh {
#include "prefill_ctrl_fault.inc"

    int rank_ = 1;
    int world_size_ = 4;
    std::atomic<bool> poisoned_{false};
    std::mutex ring_fault_mu_;
    bool ring_fault_logged_ = false;
    bool ring_direct_enabled_ = true;
    bool ring_ops_pending_ = true;
    int rank0_ctrl_fd_ = -1;
    std::array<int, ds41::kWorldSize> worker_ctrl_fds_{-1, -1, -1, -1};
    std::array<std::unique_ptr<FakeLink>, ds41::kWorldSize> peer_links_{};
    FakeAlloc ring_alloc_{};
    FakeProxy ring_proxy_{};
    FakeSparknet sparknet_{};
    int wakes = 0;
    void roce_wake_all() noexcept { ++wakes; }
};

[[noreturn]] void die(const char* what) {
    std::printf("[FAIL] %s\n", what);
    std::fflush(stdout);
    std::exit(1);
}

// stderr of `fn`
template <typename Fn>
std::string logged(Fn&& fn) {
    std::fflush(stderr);
    std::FILE* tmp = std::tmpfile();
    const int saved = ::dup(STDERR_FILENO);
    if (!tmp || saved < 0 || ::dup2(::fileno(tmp), STDERR_FILENO) < 0) die("cannot capture stderr");
    fn();
    std::fflush(stderr);
    if (::dup2(saved, STDERR_FILENO) < 0) die("cannot restore stderr");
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

// The state after the GPU has published the ops up to `newest` and is in the middle of signalling the next one.
void publish(GpuDirectRingControl& ctrl, uint64_t initial, uint64_t newest) {
    ctrl.initial_seq = initial;
    for (GpuDirectRingSlot& slot : ctrl.slots) slot.gpu_ready_seq = initial;
    for (uint64_t back = kGpuDirectRingSlots; back-- > 0u;) {
        if (newest - initial > back) ctrl.slots[ring_slot_index(newest - back, initial)].gpu_ready_seq = newest - back;
    }
    ctrl.gpu_seq_counter = newest + 1u;
}

// Every way to poison the mesh, after every possible first fault.
void test_first_cause_stays() {
    for (uint32_t code = 0u; code <= kRingStatusTimeout; ++code) {
        for (int way = 0; way < 3; ++way) {
            auto m = std::make_unique<Mesh>();
            m->ring_alloc_.ctrl.fault = code;
            publish(m->ring_alloc_.ctrl, 0u, 4711u);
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
            CHECK(count(log, "rank=1") == 1, "code=%u way=%d: log: %s", code, way, log.c_str());
            CHECK(count(log, "last op signalled: 4711\n") == 1, "code=%u way=%d: log: %s", code, way, log.c_str());
            if (way != 1) CHECK(m->ring_proxy_.stops.load() > 0 && !m->ring_direct_enabled_, "way=%d: proxy must stop", way);
        }
    }
}

// The report names the newest op that was published, also before the first op and across the wrap of the sequence.
void test_last_op_signalled() {
    const uint64_t cases[][2] = {{0u, 0u}, {0u, 1u}, {0u, 4712u}, {0u, 4713u}, {1000u, 1000u}, {1000u, 1002u}, {~0ull - 1u, ~0ull}, {~0ull - 1u, 2u}};
    for (const auto& c : cases) {
        auto m = std::make_unique<Mesh>();
        publish(m->ring_alloc_.ctrl, c[0], c[1]);
        const std::string log = logged([&] { m->abort_after_vision_fault(); });
        CHECK(count(log, "last op signalled: " + std::to_string(c[1]) + "\n") == 1, "initial=%llu newest=%llu: log: %s",
              static_cast<unsigned long long>(c[0]), static_cast<unsigned long long>(c[1]), log.c_str());
    }
}

// The kernels that still OR write 2, 3 or 5.
void test_names_of_mixed_codes() {
    for (uint32_t first = 0u; first <= kRingStatusTimeout; ++first) {
        for (uint32_t code : {kRingStatusInvalidBounds, kRingStatusTransportFailed, kRingStatusTimeout}) {
            const std::string name = ring_status_name(first | code);
            CHECK(name != "unknown" && name != "none", "%u|%u has no name", first, code);
            CHECK((name.rfind("mixed: ", 0) == 0) == ((first | code) > kRingStatusTimeout), "%u|%u: %s", first, code, name.c_str());
        }
    }
    CHECK(std::string(ring_status_name(8u)) == "unknown", "8 is no code");
}

// The background Engram thread finds SparkNet down: it latches the fault, and leaves the proxy to the engine thread.
void test_sparknet_background() {
    for (uint32_t code = 0u; code <= kRingStatusTimeout; ++code) {
        auto m = std::make_unique<Mesh>();
        m->ring_alloc_.ctrl.fault = code;
        m->sparknet_ = {/*on=*/true, /*ok=*/false};
        const std::string log = logged([&] {
            CHECK(!m->check_ring_fault(/*from_bg_thread=*/true), "a dead SparkNet must be reported");
            CHECK(!m->check_ring_fault(/*from_bg_thread=*/true), "a dead SparkNet must be reported");
        });
        const uint32_t want = code != 0u ? code : kRingStatusTransportFailed;
        CHECK(m->ring_alloc_.ctrl.fault == want, "code=%u: fault word is %u, want %u", code, m->ring_alloc_.ctrl.fault, want);
        CHECK(m->poisoned_.load() && m->ring_proxy_.stops.load() == 0, "code=%u: poisoned, proxy not stopped", code);
        CHECK(count(log, "ring poisoned") == 1 && count(log, std::string("first fault: ") + kNames[code]) == 1, "code=%u: log: %s", code, log.c_str());
    }
    auto m = std::make_unique<Mesh>();
    m->sparknet_ = {/*on=*/true, /*ok=*/true};
    const std::string quiet = logged([&] { CHECK(m->check_ring_fault(/*from_bg_thread=*/true), "a healthy SparkNet must pass"); });
    CHECK(quiet.empty() && m->wakes == 1 && m->ring_alloc_.ctrl.fault == 0u && !m->poisoned_.load(), "healthy: log: %s", quiet.c_str());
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
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) die("socketpair");
    m->rank0_ctrl_fd_ = sv[0];
    (void)logged([&] { m->abort_after_vision_fault(); });
    char c = 0;
    CHECK(m->poisoned_.load() && m->rank0_ctrl_fd_ == -1, "the control socket must be closed");
    CHECK(::recv(sv[1], &c, 1, MSG_DONTWAIT) == 0, "the peer must see the end of the stream");
    ::close(sv[1]);
}

// The engine thread and an Engram thread can find the fault at the same time. The report must not name the code that
// one of them has just written.
void test_two_threads() {
    for (int trial = 0; trial < 2000; ++trial) {
        auto m = std::make_unique<Mesh>();
        m->sparknet_ = {/*on=*/true, /*ok=*/false};
        const std::string log = logged([&] {
            std::atomic<int> waiting{4};
            std::vector<std::thread> ts;
            for (int i = 0; i < 4; ++i) {
                ts.emplace_back([&, i] {
                    waiting.fetch_sub(1);
                    while (waiting.load() > 0) std::this_thread::yield();
                    if (i % 2 == 0) m->abort_after_vision_fault();
                    else (void)m->check_ring_fault(/*from_bg_thread=*/true);
                });
            }
            for (auto& t : ts) t.join();
        });
        CHECK(m->ring_alloc_.ctrl.fault == kRingStatusTransportFailed && count(log, "ring poisoned") == 1 &&
                  count(log, "first fault: none (0)") == 1,
              "trial %d: fault=%u log: %s", trial, m->ring_alloc_.ctrl.fault, log.c_str());
    }
}

} // namespace

int main() {
    test_first_cause_stays();
    test_last_op_signalled();
    test_names_of_mixed_codes();
    test_check_ring_fault();
    test_sparknet_background();
    test_without_ring_and_closed_sockets();
    test_two_threads();
    std::printf("%s test_ring_fault_latch_host (%d checks, %d failures)\n", g_failures ? "[FAIL]" : "[PASS]", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
