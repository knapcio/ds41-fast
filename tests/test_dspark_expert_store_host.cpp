// DS41_TP1_DSPARK_EXPERT_CACHE on the host: the real pack loader, the real store and a CPU stand-in for the wait kernel.
//
//   1. The setting: only one node with NVMe offload, only sizes that hold every expert of one layer.
//   2. The loader gives each tensor to the sink that wants it. The directory keeps all entries, scales stay in memory.
//   3. Thousands of calls with a pool that evicts all the time: every expert a call uses has the bytes of the pack, none of
//      them loses its slot during the call, and the replacement is least recently used.
//   4. A short read, a changed byte, a stop during a wait, a stop during a read, a GPU that gave up, a request that makes no
//      sense: the waiter always comes back, with a fault, and no credit of the arbiter is lost.
//   5. Reads of the main model go first, and one that never ends gives a fault instead of an endless wait.
//   6. A drive that does not answer: the request, stop() and the store end in time, and the late bytes land in memory that
//      still exists. After any fault the experts of all later calls are zeros.

#include "ds41_dspark_expert_store.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

namespace dx = ds41::dspark_expert_cache;
namespace eo = ds41::embed_offload;
using namespace ds41::pack;
using Clock = std::chrono::steady_clock;

std::atomic<int> g_checks{0};
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

constexpr dx::Geometry kSmall{/*inter=*/64, /*hidden=*/320}; // 10,240 bytes per tensor
constexpr eo::Geometry kEmbed{/*vocab=*/64, /*cols=*/160, /*hot_rows=*/16};
constexpr const char*  kPartName[dx::kParts] = {"w1", "w3", "w2"};

struct TempFile {
    std::string path;
    TempFile() {
        const char* dir = std::getenv("TMPDIR");
        std::string t = std::string(dir && *dir ? dir : "/tmp") + "/ds41_dexp_XXXXXX";
        const int fd = ::mkstemp(t.data());
        CHECK(fd >= 0);
        ::close(fd);
        path = t;
    }
    ~TempFile() { (void)::unlink(path.c_str()); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

uint8_t byte_of(uint64_t tensor, uint64_t i) noexcept {
    uint64_t v = (tensor + 1u) * 0x9E3779B97F4A7C15ull + i / 8u;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
    return static_cast<uint8_t>((v ^ (v >> 31)) >> (8u * (i % 8u)));
}

struct Spec {
    int  layers  = dx::kLayers;
    int  experts = dx::kExperts;
    bool odd_shape = false; // one tensor of another shape: it stays in memory
};

// embed.weight, then per expert the order of the packer: a weight, its scale, the next weight. Tensors start at multiples of
// 256 bytes that are mostly no page boundary.
void write_pack(const std::string& path, const Spec& s) {
    std::vector<TensorEntry> es;
    std::vector<uint8_t> payload;
    const auto add = [&](const std::string& name, uint32_t sec, uint32_t dtype, uint64_t rows, uint64_t cols, uint64_t bytes, uint64_t id) {
        payload.resize((payload.size() + 255u) / 256u * 256u, 0u);
        TensorEntry e{};
        std::strncpy(e.name, name.c_str(), sizeof(e.name) - 1u);
        e.section = sec;
        e.dtype = dtype;
        e.ndim = 2u;
        e.shape[0] = rows;
        e.shape[1] = cols;
        e.data_offset = kPackAlign * 16u + payload.size();
        e.data_nbytes = e.logical_nbytes = bytes;
        const size_t at = payload.size();
        payload.resize(at + bytes);
        for (uint64_t i = 0; i < bytes; ++i) payload[at + i] = byte_of(id, i);
        ds41::tp2::expb_detail::Sha256 sha;
        sha.update(payload.data() + at, bytes);
        sha.finish(e.sha256);
        es.push_back(e);
    };
    add("embed.weight", SEC_EMBED_HEAD, DTYPE_BF16, kEmbed.vocab, kEmbed.cols, kEmbed.table_bytes(), 1u << 20);
    const uint64_t I = kSmall.inter, H = kSmall.hidden;
    for (int m = 0; m < s.layers; ++m) {
        for (int x = 0; x < s.experts; ++x) {
            for (int k = 0; k < dx::kParts; ++k) {
                const std::string n = "mtp." + std::to_string(m) + ".ffn.experts." + std::to_string(x) + "." + kPartName[k];
                const uint64_t id = static_cast<uint64_t>((m * dx::kExperts + x) * dx::kParts + k);
                const bool odd = s.odd_shape && id == 7u;
                add(n + ".weight", SEC_DSPARK_MTP, DTYPE_MXFP4_I8, (k == 2 ? H : I) / (odd ? 2u : 1u), (k == 2 ? I : H) / 2u,
                    kSmall.part_bytes() / (odd ? 2u : 1u), id);
                add(n + ".scale", SEC_DSPARK_MTP, DTYPE_F8_E8M0, k == 2 ? H : I, (k == 2 ? I : H) / 32u, I * H / 32u, id + 5000u);
            }
        }
    }
    PackHeader h{};
    std::memcpy(h.magic, kPackMagic, sizeof(h.magic));
    h.version = kPackVersion;
    h.world_size = 1u;
    h.num_tensors = es.size();
    h.table_offset = sizeof(PackHeader);
    h.data_offset = kPackAlign * 16u;
    payload.resize((payload.size() + kPackAlign - 1u) / kPackAlign * kPackAlign, 0u);
    h.total_file_bytes = h.data_offset + payload.size();
    CHECK(h.table_offset + es.size() * sizeof(TensorEntry) <= h.data_offset);
    std::FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f && std::fwrite(&h, sizeof(h), 1, f) == 1u && std::fwrite(es.data(), sizeof(TensorEntry), es.size(), f) == es.size());
    CHECK(std::fseek(f, static_cast<long>(h.data_offset), SEEK_SET) == 0);
    CHECK(std::fwrite(payload.data(), 1, payload.size(), f) == payload.size() && std::fclose(f) == 0);
}

const std::vector<uint8_t>& contents() { // of all expert tensors, in the order of their numbers
    static const std::vector<uint8_t> all = [] {
        std::vector<uint8_t> v;
        for (uint64_t id = 0; id < static_cast<uint64_t>(dx::kAllExperts * dx::kParts); ++id)
            for (uint64_t i = 0; i < kSmall.part_bytes(); ++i) v.push_back(byte_of(id, i));
        return v;
    }();
    return all;
}

// A drive under the control of the test. A read is done when the test lets it, and only then its bytes arrive.
class TestReads final : public dx::ExpertReads {
public:
    struct Drive {
        std::mutex mu;
        int  hold_after = 1 << 30; // reads from this number on stay on their way until release()
        int  submitted = 0;
        bool refuse = false;       // submit() fails
        std::vector<std::function<void()>> late;
        void release() {
            std::lock_guard<std::mutex> lk(mu);
            for (auto& f : late) f();
            late.clear();
        }
    };
    explicit TestReads(std::shared_ptr<Drive> d = std::make_shared<Drive>()) : d_(std::move(d)) {}
    ~TestReads() override { if (fd_ >= 0) ::close(fd_); }
    bool open(const std::string& path) override {
        fd_ = ::open(path.c_str(), O_RDONLY);
        struct stat st{};
        if (fd_ < 0 || ::fstat(fd_, &st) != 0) return false;
        size_ = static_cast<uint64_t>(st.st_size);
        return true;
    }
    uint64_t file_size() const override { return size_; }
    bool submit(int slot, uint64_t offset, void* dst, uint32_t bytes) override {
        CHECK(slot >= 0 && slot < kSlots && state_[slot] == nullptr);
        CHECK(offset % 4096u == 0u && reinterpret_cast<uintptr_t>(dst) % 4096u == 0u && bytes % 4096u == 0u);
        std::lock_guard<std::mutex> lk(d_->mu);
        if (d_->refuse) return false;
        auto st = std::make_shared<std::atomic<State>>(State::Pending);
        state_[slot] = st;
        const int fd = fd_;
        const auto go = [st, fd, offset, dst, bytes] {
            *st = ::pread(fd, dst, bytes, static_cast<off_t>(offset)) == static_cast<ssize_t>(bytes) ? State::Done : State::Failed;
        };
        if (d_->submitted++ >= d_->hold_after) d_->late.push_back(go); else go();
        return true;
    }
    State poll(int slot) override {
        CHECK(state_[slot] != nullptr);
        const State st = *state_[slot];
        if (st != State::Pending) state_[slot] = nullptr;
        return st;
    }
    bool settled() const override { return true; }

private:
    std::shared_ptr<Drive> d_;
    std::shared_ptr<std::atomic<State>> state_[kSlots];
    int      fd_ = -1;
    uint64_t size_ = 0u;
};

// What the GPU has: the three pointer tables and the two counters. use() does what dspark_expert_wait_kernel does.
struct Gpu {
    dx::DsparkExpertPage* page;
    const uint8_t*        pool;
    const uint8_t*        weight[dx::kParts][dx::kLayers][dx::kExperts]{};
    uint64_t              calls = 0u, reqs = 0u;
    uint64_t              limit_ms = 20000u;
    uint32_t              dead = 0u;
    std::vector<uint8_t>  zero = std::vector<uint8_t>(kSmall.part_bytes());

    explicit Gpu(const dx::DsparkExpertStore& s) : page(s.page()), pool(s.pool()) {
        for (int k = 0; k < dx::kParts; ++k)
            for (int l = 0; l < dx::kLayers; ++l)
                for (int x = 0; x < dx::kExperts; ++x) weight[k][l][x] = s.resident(l, x, k);
    }
    uint32_t end(int layer, const std::vector<int>& active, uint32_t fault) {
        for (int x : active) for (auto& part : weight) part[layer][x] = zero.data();
        return dead = fault;
    }
    uint32_t use(int layer, const std::vector<int>& active) {
        if (dead) return end(layer, active, dead);
        const uint32_t call = static_cast<uint32_t>(++calls);
        uint64_t miss[dx::kWords]{};
        bool any = false;
        for (int x : active) {
            __atomic_store_n(&page->last_call[layer][x], call, __ATOMIC_RELAXED);
            if (weight[0][layer][x] != nullptr) continue;
            miss[x / 64] |= 1ull << (x % 64);
            any = true;
        }
        __atomic_store_n(&page->live, call, __ATOMIC_RELAXED);
        if (!any) return dx::kFaultNone;
        if (const uint32_t f = __atomic_load_n(&page->fault, __ATOMIC_ACQUIRE)) {
            __atomic_store_n(&page->gpu_fault, f, __ATOMIC_RELEASE);
            return end(layer, active, f);
        }
        const uint64_t seq = ++reqs;
        std::memcpy(page->miss, miss, sizeof(miss));
        page->call = call;
        page->layer = static_cast<uint32_t>(layer);
        __atomic_store_n(&page->req_seq, seq, __ATOMIC_RELEASE);
        uint32_t fault = dx::kFaultNone;
        const auto until = Clock::now() + std::chrono::milliseconds(limit_ms);
        while (fault == dx::kFaultNone && __atomic_load_n(&page->done_seq, __ATOMIC_ACQUIRE) < seq) {
            fault = __atomic_load_n(&page->fault, __ATOMIC_ACQUIRE);
            if (fault == dx::kFaultNone && Clock::now() > until) fault = dx::kFaultTimeout;
            std::this_thread::yield();
        }
        if (fault == dx::kFaultNone) fault = __atomic_load_n(&page->fault, __ATOMIC_ACQUIRE);
        if (fault != dx::kFaultNone) {
            __atomic_store_n(&page->gpu_fault, fault, __ATOMIC_RELEASE);
            return end(layer, active, fault);
        }
        for (int l = 0; l < dx::kLayers; ++l)
            for (int x = 0; x < dx::kExperts; ++x)
                if ((page->evict[l][x / 64] >> (x % 64)) & 1u) weight[0][l][x] = nullptr;
        for (int x = 0; x < dx::kExperts; ++x)
            if ((miss[x / 64] >> (x % 64)) & 1u)
                for (int k = 0; k < dx::kParts; ++k) weight[k][layer][x] = pool + page->at[k][x] * dx::kUnit;
        return dx::kFaultNone;
    }
    bool right(int layer, int x) const {
        for (int k = 0; k < dx::kParts; ++k) {
            const uint8_t* const p = weight[k][layer][x];
            if (!p) return false;
            const uint64_t id = static_cast<uint64_t>((layer * dx::kExperts + x) * dx::kParts + k);
            if (std::memcmp(p, contents().data() + id * kSmall.part_bytes(), kSmall.part_bytes()) != 0) return false;
        }
        return true;
    }
    int residents() const {
        int n = 0;
        for (const auto& l : weight[0]) for (const uint8_t* p : l) n += p != nullptr;
        return n;
    }
};

struct Rig { // wired the way create_engine() does it
    PackVmmLoader ldr;
    eo::EmbedNvmeCache embed{kEmbed};
    std::shared_ptr<TestReads::Drive> drive = std::make_shared<TestReads::Drive>();
    dx::DsparkExpertStore store{kSmall, std::make_unique<TestReads>(drive)};
    bool load(const std::string& path, int slots, bool with_embed, uint32_t limit_ms = 3000u) {
        ExternalTensorSinks sinks;
        if (with_embed) sinks.add(&embed);
        if (slots > 0) {
            CHECK(store.configure(path, slots, limit_ms));
            sinks.add(&store);
        }
        PackLoadOptions o{};
        if (!sinks.empty()) o.external_sink = &sinks;
        return ldr.load_file(path, o);
    }
};

std::vector<int> pick(std::mt19937& rng, int n) {
    std::vector<int> all(dx::kExperts);
    for (int i = 0; i < dx::kExperts; ++i) all[static_cast<size_t>(i)] = i;
    std::shuffle(all.begin(), all.end(), rng);
    all.resize(static_cast<size_t>(n));
    std::sort(all.begin(), all.end());
    return all;
}

void test_policy() {
    for (int w : {1, 2, 3, 4}) {
        for (const char* off : {"0", "100"}) {
            const auto d = dx::decide(w, w <= 2, off);
            CHECK(d.slots == 0 && !d.fatal && !d.note);
        }
        for (const char* bad : {"-1", "101", "x", "50%", "5 0", "20"}) { // an error only where the switch applies
            const auto d = dx::decide(w, w <= 2, bad);
            CHECK(d.slots == 0 && d.fatal == (w == 1) && d.note != nullptr);
        }
    }
    for (const char* unset : {static_cast<const char*>(nullptr), ""}) { // on where it applies, silent elsewhere
        CHECK(dx::decide(1, true, unset).slots == 192 && !dx::decide(1, true, unset).fatal && !dx::decide(1, true, unset).note);
        CHECK(dx::decide(1, false, unset).slots == 0 && !dx::decide(1, false, unset).note);
        for (int w : {2, 3, 4}) CHECK(dx::decide(w, w == 2, unset).slots == 0 && !dx::decide(w, w == 2, unset).note);
    }
    CHECK(dx::decide(1, true, "50").slots == 192 && dx::decide(1, true, "34").slots == 131 && dx::decide(1, true, "99").slots == 381);
    CHECK(dx::decide(1, true, "33").fatal && dx::decide(1, true, "1").fatal);
    CHECK(dx::decide(1, false, "50").slots == 0 && dx::decide(1, false, "50").note && !dx::decide(1, false, "50").fatal);
    for (int w : {2, 3, 4}) CHECK(dx::decide(w, w == 2, "50").slots == 0 && dx::decide(w, w == 2, "50").note);
    // The real sizes: 17.69 MB of weights per expert, at most three pages more per slot.
    constexpr dx::Geometry g{};
    CHECK(g.part_bytes() * 3u == 17694720u && g.slot_bytes() == 17694720u + 3u * 4096u);
    CHECK(g.slot_bytes() * dx::kAllExperts / dx::kUnit < (1ull << 32));
}

void test_sinks(const std::string& path) {
    for (bool with_embed : {false, true}) {
        for (int slots : {0, 192}) {
            Rig r;
            std::string err;
            CHECK(r.load(path, slots, with_embed));
            const uint64_t weights = kSmall.part_bytes() * dx::kAllExperts * dx::kParts;
            CHECK(r.ldr.external_payload_bytes() == (with_embed ? kEmbed.table_bytes() : 0u) + (slots ? weights : 0u));
            const TensorEntry* const e = r.ldr.find("embed.weight");
            CHECK(e && r.ldr.is_tensor_skipped(e) == with_embed);
            CHECK(!with_embed || r.embed.open(path, *e, &err));
            const TensorEntry* const w = r.ldr.find("mtp.2.ffn.experts.127.w2.weight");
            const TensorEntry* const c = r.ldr.find("mtp.2.ffn.experts.127.w2.scale");
            CHECK(w && c && r.ldr.is_tensor_skipped(w) == (slots != 0) && !r.ldr.is_tensor_skipped(c));
            CHECK(r.ldr.tensor_data(c)[0] == byte_of(5000u + (2u * 128u + 127u) * 3u + 2u, 0u));
            CHECK(r.store.empty() == (slots == 0));
            CHECK(r.store.absorbed_bytes() == (slots ? weights : 0u));
            CHECK(slots != 0 || (!r.store.page() && !r.store.pool() && r.store.pool_bytes() == 0u)); // off costs no memory
            if (slots == 0) continue;
            CHECK(r.store.open(&err) && r.store.ready() && !r.store.open());
            Gpu g(r.store);
            CHECK(g.residents() == slots);
            for (int l = 0; l < dx::kLayers; ++l)
                for (int x = 0; x < dx::kExperts; ++x) CHECK((x < slots / 3) == (g.weight[0][l][x] != nullptr) && (x >= slots / 3 || g.right(l, x)));
        }
    }
    for (Spec s : {Spec{2, dx::kExperts}, Spec{3, 127}, Spec{3, dx::kExperts, true}}) { // not the draft model the store knows
        TempFile f;
        write_pack(f.path, s);
        Rig r;
        std::string err;
        CHECK(r.load(f.path, 192, false) && !r.store.open(&err) && err.find("tensors") != std::string::npos);
    }
    TempFile f;
    write_pack(f.path, Spec{0, 0}); // no draft model: nothing to serve
    Rig r;
    CHECK(r.load(f.path, 192, false) && r.store.empty() && r.ldr.external_payload_bytes() == 0u && r.store.fault() == 0u);
}

void test_eviction(const std::string& path) {
    for (int slots : {dx::kMinSlots, 192, 381}) {
        Rig r;
        ds41::tp2::NvmeArbiter arb;
        CHECK(r.load(path, slots, true) && r.store.open());
        CHECK(r.store.start(&arb) && !r.store.start(&arb));
        Gpu g(r.store);
        std::mt19937 rng(static_cast<uint32_t>(slots));
        std::vector<uint64_t> last(dx::kAllExperts, 0u); // a second LRU, kept by the test
        uint64_t misses = 0u;
        for (int step = 0; step < 300; ++step) {
            for (int l = 0; l < dx::kLayers; ++l) {
                const int n = step % 10 == 9 ? dx::kExperts : 1 + static_cast<int>(rng() % 40u);
                const auto active = pick(rng, n);
                std::vector<bool> before(dx::kAllExperts);
                for (int x = 0; x < dx::kAllExperts; ++x) before[static_cast<size_t>(x)] = g.weight[0][x / 128][x % 128] != nullptr;
                CHECK(g.use(l, active) == dx::kFaultNone);
                CHECK(g.residents() == slots);
                for (int x : active) {
                    CHECK(g.weight[0][l][x] != nullptr);
                    misses += !before[static_cast<size_t>(l * 128 + x)];
                    last[static_cast<size_t>(l * 128 + x)] = g.calls;
                }
                for (int x : active) CHECK(g.right(l, x));
                // Least recently used: nobody who stayed is older than somebody who left.
                uint64_t oldest_kept = ~0ull, newest_gone = 0u;
                for (size_t x = 0; x < last.size(); ++x) {
                    const bool now = g.weight[0][x / 128][x % 128] != nullptr;
                    if (now) oldest_kept = std::min(oldest_kept, last[x]);
                    else if (before[x]) newest_gone = std::max(newest_gone, last[x]);
                }
                CHECK(newest_gone <= oldest_kept);
            }
        }
        for (int x = 0; x < dx::kAllExperts; ++x) CHECK(!g.weight[0][x / 128][x % 128] || g.right(x / 128, x % 128));
        r.store.stop();
        CHECK(r.store.stats().experts == misses && r.store.stats().requests == g.reqs && misses > 300u);
        CHECK(arb.total_inflight_bytes() == 0u);
        CHECK(r.store.fault() == dx::kFaultStopped && g.use(0, pick(rng, dx::kExperts)) == dx::kFaultStopped);
        r.store.stop(); // twice is fine
        CHECK(!r.store.start(&arb)); // a stop is final
    }
}

std::vector<int> missing(const Gpu& g, int layer) {
    std::vector<int> v;
    for (int x = 0; x < dx::kExperts; ++x) if (!g.weight[0][layer][x]) v.push_back(x);
    return v;
}

void patch(const std::string& path, uint64_t off, uint8_t flip) {
    const int fd = ::open(path.c_str(), O_RDWR);
    uint8_t b = 0u;
    CHECK(fd >= 0 && ::pread(fd, &b, 1, static_cast<off_t>(off)) == 1);
    b ^= flip;
    CHECK(::pwrite(fd, &b, 1, static_cast<off_t>(off)) == 1 && ::fsync(fd) == 0);
    ::close(fd);
}

void test_faults() {
    const auto run = [](const std::function<void(Rig&, Gpu&, const std::string&, ds41::tp2::NvmeArbiter&)>& body, uint32_t limit_ms = 3000u) {
        TempFile f;
        write_pack(f.path, {});
        auto r = std::make_unique<Rig>();
        ds41::tp2::NvmeArbiter arb;
        CHECK(r->load(f.path, 192, false, limit_ms) && r->store.open());
        Gpu g(r->store);
        body(*r, g, f.path, arb);
        r.reset();
        CHECK(arb.total_inflight_bytes() == 0u);
    };
    // A file that got shorter: one read of several fails, the others are drained, later calls do not wait.
    run([](Rig& r, Gpu& g, const std::string& path, auto& arb) {
        const TensorEntry* e = r.ldr.find("mtp.1.ffn.experts.100.w3.weight");
        CHECK(::truncate(path.c_str(), static_cast<off_t>(e->data_offset + 5000u)) == 0);
        r.store.start(&arb);
        CHECK(g.use(1, {70, 80, 90}) == dx::kFaultNone && g.right(1, 80));
        CHECK(g.use(1, {99, 100, 101, 102}) == dx::kFaultRead && r.store.fault() == dx::kFaultRead);
        const auto t0 = Clock::now();
        const uint64_t asked = g.page->req_seq;
        for (int l = 0; l < dx::kLayers; ++l) { // resident or not, the experts of all later calls are zeros
            CHECK(g.use(l, {1, 60, 100}) == dx::kFaultRead);
            for (int x : {1, 60, 100}) for (const auto& part : g.weight) CHECK(part[l][x] == g.zero.data());
        }
        CHECK(g.page->req_seq == asked);
        CHECK(Clock::now() - t0 < std::chrono::seconds(1));
    });
    // One changed bit in the last byte of a tensor.
    run([](Rig& r, Gpu& g, const std::string& path, auto& arb) {
        const TensorEntry* e = r.ldr.find("mtp.0.ffn.experts.77.w2.weight");
        patch(path, e->data_offset + e->data_nbytes - 1u, 0x10u);
        r.store.start(&arb);
        CHECK(g.use(0, {76, 78}) == dx::kFaultNone && g.use(0, {77}) == dx::kFaultRead);
    });
    // Nobody serves: the GPU gives up, and a store that starts afterwards does not answer any more.
    run([](Rig& r, Gpu& g, const std::string&, auto& arb) {
        g.limit_ms = 50u;
        CHECK(g.use(0, {100}) == dx::kFaultTimeout && r.store.fault() == dx::kFaultTimeout);
        r.store.start(&arb);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        CHECK(r.store.stats().requests == 0u && r.store.page()->done_seq == 0u);
    });
    // Stopped or aborted while the GPU waits.
    for (bool hard : {false, true}) {
        run([hard](Rig& r, Gpu& g, const std::string&, auto& arb) {
            arb.enter_p0_w13(); // holds the read back
            r.store.start(&arb);
            std::thread t([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                if (hard) r.store.abort(false);
                r.store.stop();
            });
            CHECK(g.use(0, {100, 101}) == dx::kFaultStopped);
            t.join();
            arb.exit_p0_w13();
        });
    }
    // Stopped at any moment of a series of reads.
    for (int us = 0; us < 4000; us += 250) {
        run([us](Rig& r, Gpu& g, const std::string&, auto& arb) {
            r.store.start(&arb);
            std::thread t([&] {
                std::this_thread::sleep_for(std::chrono::microseconds(us));
                r.store.stop();
            });
            std::mt19937 rng(static_cast<uint32_t>(us));
            for (int i = 0; i < 100000; ++i) {
                const auto a = pick(rng, 30);
                const uint32_t f = g.use(i % 3, a);
                if (f == dx::kFaultNone) {
                    CHECK(g.right(i % 3, a[0]));
                    continue;
                }
                CHECK(f == dx::kFaultStopped);
                break;
            }
            t.join();
        });
    }
    // The main model reads first. The request is answered as soon as it is done.
    run([](Rig& r, Gpu& g, const std::string&, auto& arb) {
        arb.enter_p0_w13();
        r.store.start(&arb);
        std::atomic<bool> released{false};
        std::thread t([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            released = true;
            arb.exit_p0_w13();
        });
        CHECK(g.use(2, missing(g, 2)) == dx::kFaultNone && released.load() && g.right(2, 127));
        t.join();
    });
    run([](Rig& r, Gpu& g, const std::string&, auto& arb) { // it never ends
        arb.enter_p0_w13();
        r.store.start(&arb);
        CHECK(g.use(2, {90}) == dx::kFaultRead);
        arb.exit_p0_w13();
    }, 60u);
    // Requests that no kernel makes: a layer that does not exist, an expert that is resident, none at all.
    for (int kind : {0, 1, 2}) {
        run([kind](Rig& r, Gpu& g, const std::string&, auto& arb) {
            r.store.start(&arb);
            g.page->layer = kind == 0 ? 7u : 0u;
            g.page->miss[0] = kind == 2 ? 0u : 1u;
            __atomic_store_n(&g.page->req_seq, uint64_t{1}, __ATOMIC_RELEASE);
            const auto t0 = Clock::now();
            while (r.store.fault() == dx::kFaultNone && Clock::now() - t0 < std::chrono::seconds(5)) std::this_thread::yield();
            CHECK(r.store.fault() == dx::kFaultRead);
        });
    }
    // The drive does not answer, for the first read or for a later one of several. The request ends at its time limit, so does
    // stop(), and the bytes arrive when the store is gone. A new store on the same file then works.
    for (int first : {0, 2, 7}) {
        TempFile f;
        write_pack(f.path, {});
        ds41::tp2::NvmeArbiter arb;
        auto r = std::make_unique<Rig>();
        const auto drive = r->drive;
        CHECK(r->load(f.path, 192, false, 80u) && r->store.open());
        Gpu g(r->store);
        drive->hold_after = first;
        CHECK(r->store.start(&arb));
        const auto t0 = Clock::now();
        CHECK(g.use(0, {100, 101, 102}) == dx::kFaultRead);
        r->store.stop();
        CHECK(Clock::now() - t0 >= std::chrono::milliseconds(80) && Clock::now() - t0 < std::chrono::seconds(2));
        CHECK(arb.total_inflight_bytes() == 0u && !drive->late.empty());
        r.reset();
        drive->release(); // writes into memory that the store has kept
        Rig again;
        CHECK(again.load(f.path, 192, false) && again.store.open() && again.store.start(&arb));
        Gpu g2(again.store);
        CHECK(g2.use(0, {100, 101, 102}) == dx::kFaultNone && g2.right(0, 100) && g2.right(0, 102));
    }
    // Late, but in time.
    run([](Rig& r, Gpu& g, const std::string&, auto& arb) {
        r.drive->hold_after = 1;
        CHECK(r.store.start(&arb));
        std::atomic<bool> over{false};
        std::thread t([&] {
            while (!over) {
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                r.drive->release();
            }
        });
        CHECK(g.use(0, {100, 101, 102}) == dx::kFaultNone && g.right(0, 100) && g.right(0, 101) && g.right(0, 102));
        over = true;
        t.join();
    });
    run([](Rig& r, Gpu& g, const std::string&, auto& arb) { // the kernel takes no more reads
        r.drive->refuse = true;
        CHECK(r.store.start(&arb) && g.use(0, {100}) == dx::kFaultRead);
    });
    // Never started, never opened, never filled.
    run([](Rig&, Gpu&, const std::string&, auto&) {});
    dx::DsparkExpertStore bare;
    bare.abort(true);
    bare.stop();
    CHECK(bare.fault() == dx::kFaultNone && !bare.open() && !bare.start(nullptr) && !bare.configure("/nonexistent", 192));
    CHECK(bare.slots() == 0 && bare.absorbed_bytes() == 0u);
}

// The reads that the engine uses. Without io_uring the store says so before the pack is loaded.
void test_uring(const std::string& path) {
    dx::DsparkExpertStore probe{kSmall};
    if (!probe.configure(path, 192)) {
        std::printf("no io_uring here: the store stays off, as it should\n");
        CHECK(probe.slots() == 0 && !probe.open());
        return;
    }
    dx::DsparkExpertStore store{kSmall};
    PackVmmLoader ldr;
    PackLoadOptions o{};
    o.external_sink = &store;
    ds41::tp2::NvmeArbiter arb;
    CHECK(store.configure(path, dx::kMinSlots, 3000u) && ldr.load_file(path, o) && store.open() && store.start(&arb));
    Gpu g(store);
    std::mt19937 rng(7);
    for (int i = 0; i < 600; ++i) {
        const auto a = pick(rng, 1 + static_cast<int>(rng() % 60u));
        CHECK(g.use(i % 3, a) == dx::kFaultNone);
        for (int x : a) CHECK(g.right(i % 3, x));
    }
    store.stop();
    CHECK(store.fault() == dx::kFaultStopped && arb.total_inflight_bytes() == 0u);
}

} // namespace

int main() {
    test_policy();
    TempFile f;
    write_pack(f.path, {});
    test_sinks(f.path);
    test_eviction(f.path);
    test_uring(f.path);
    test_faults();
    std::printf("PASS test_dspark_expert_store_host (%d checks)\n", g_checks.load());
    return 0;
}
