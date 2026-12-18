// tests/bench_nvme_kv_interference.cpp — local NVMe microbenchmark for the KV disk tier.
//
//   1. Sequential O_DIRECT throughput of 1 MiB blocks (write QD1; read with 1/2/4/8 threads).
//   2. Engram interference: the engine's own RawUringEngramReader issues a burst of 4 KiB random
//      reads every `period` ms (a decode step) with the 7 ms APST keepalive running, while a writer
//      thread writes `chunk` KiB pieces at a fixed rate
//      with an fdatasync every 90 MiB. Prints burst latency percentiles.
//
// Usage: bench_nvme_kv_interference DIR [file_mib=2048] [secs=6] [burst=32] [period_ms=12] [ab]
// `ab`: only the busy setting (128 KiB, 64 MB/s), with and without the fdatasync, interleaved.
// Creates two files in DIR and removes them on exit. No GPU, no network.
#include "ds41_engram_uring.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using Clock = std::chrono::steady_clock;
static double secs_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
static constexpr size_t kMiB = 1u << 20;

static void sync_data(int fd) {
#ifdef __linux__
    (void)::fdatasync(fd);
#else
    (void)::fsync(fd);
#endif
}
static uint8_t* aligned(size_t n) {
    void* p = nullptr;
    if (posix_memalign(&p, 65536, n) != 0) std::abort();
    return static_cast<uint8_t*>(p);
}
static int open_direct(const std::string& p, int flags) {
#ifdef O_DIRECT
    flags |= O_DIRECT;
#endif
    const int fd = ::open(p.c_str(), flags | O_CLOEXEC, 0600);
    if (fd < 0) { std::perror(p.c_str()); std::exit(1); }
    return fd;
}
static void io(bool wr, int fd, uint8_t* b, size_t n, size_t off) {
    while (n) {
        const ssize_t r = wr ? ::pwrite(fd, b, n, static_cast<off_t>(off)) : ::pread(fd, b, n, static_cast<off_t>(off));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) { std::perror("io"); std::exit(1); }
        b += r; off += static_cast<size_t>(r); n -= static_cast<size_t>(r);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s DIR [file_mib] [secs] [burst] [period_ms]\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    const size_t mib = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 2048;
    const double secs = argc > 3 ? std::atof(argv[3]) : 6.0;
    const uint32_t burst = argc > 4 ? static_cast<uint32_t>(std::atoi(argv[4])) : 32u;
    const double period_ms = argc > 5 ? std::atof(argv[5]) : 12.0;
    const std::string rpath = dir + "/bench_engram.bin", wpath = dir + "/bench_kv.bin";

    uint8_t* buf = aligned(kMiB);
    std::mt19937_64 rng(1);
    for (size_t i = 0; i < kMiB; i += 8) { const uint64_t v = rng(); std::memcpy(buf + i, &v, 8); }

    const int rfd = open_direct(rpath, O_RDWR | O_CREAT | O_TRUNC);
    const int wfd = open_direct(wpath, O_RDWR | O_CREAT | O_TRUNC);
#ifdef __linux__
    if (posix_fallocate(wfd, 0, static_cast<off_t>(mib * kMiB)) != 0) { std::perror("fallocate"); return 1; }
#endif
    for (size_t i = 0; i < mib; ++i) io(true, rfd, buf, kMiB, i * kMiB);
    ::fsync(rfd);
    for (const char* what : {"first write into fallocated extents", "rewrite"}) {
        auto t = Clock::now();
        for (size_t i = 0; i < mib; ++i) io(true, wfd, buf, kMiB, i * kMiB);
        const double w = secs_since(t);
        sync_data(wfd);
        std::printf("seq write 1MiB QD1 (%s): %.2f GB/s, with fdatasync %.2f GB/s\n", what,
                    mib * 1.048576e-3 / w, mib * 1.048576e-3 / secs_since(t));
    }
    for (int nt : {1, 2, 4, 8}) {
        std::atomic<size_t> next{0};
        auto t = Clock::now();
        std::vector<std::thread> th;
        for (int k = 0; k < nt; ++k) th.emplace_back([&] {
            uint8_t* b = aligned(kMiB);
            for (size_t i; (i = next.fetch_add(1)) < mib;) io(false, wfd, b, kMiB, i * kMiB);
            std::free(b);
        });
        for (auto& x : th) x.join();
        std::printf("seq read 1MiB %d threads: %.2f GB/s\n", nt, mib * 1.048576e-3 / secs_since(t));
    }

    ds41::engram::ReaderOptions ro{};
    ro.ring_depth = 512u;
    ro.slab_bytes = 16u * kMiB;
    ds41::engram::RawUringEngramReader rd;
    if (!rd.open(rpath, ro)) { std::fprintf(stderr, "engram reader open failed\n"); return 1; }
    ds41::engram::EngramApstKeepalive ka;
    (void)ka.start(rpath, 7, true, -1);
    std::printf("engram victim: %u x 4 KiB every %.0f ms, uring=%d fixed=%d o_direct=%d\n", burst, period_ms,
                rd.using_io_uring() ? 1 : 0, rd.buffers_registered() ? 1 : 0, rd.is_o_direct() ? 1 : 0);

    struct Cfg { int chunk_kib; double mbps; bool flush = true; };
    const bool ab = argc > 6 && std::strcmp(argv[6], "ab") == 0;
    // The tier writes 128 KiB pieces while busy and 1 MiB while idle. Baselines are interleaved.
    const std::vector<Cfg> sweep = {{0, 0}, {128, 64}, {0, 0}, {128, 128}, {0, 0}, {128, 256}, {0, 0}, {1024, 1000}, {0, 0}, {1024, 1e9}, {0, 0}};
    std::printf("%9s %9s | %8s %8s %8s %8s %8s | %s\n", "chunk", "rate", "p50 us", "p90", "p99", "p99.9", "max", "written MB/s");
    const std::vector<Cfg> pair = {{0, 0}, {128, 64, false}, {128, 64}, {0, 0}, {128, 64, false}, {128, 64}, {0, 0}, {128, 64, false}, {128, 64}};
    for (const Cfg& c : ab ? pair : sweep) {
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> written{0};
        std::thread wt([&] {
            if (c.chunk_kib == 0) return;
            const size_t n = static_cast<size_t>(c.chunk_kib) << 10;
            const double gap = static_cast<double>(n) / (c.mbps * 1e6);
            auto due = Clock::now();
            size_t unsynced = 0;
            for (size_t off = 0; !stop.load(); off = (off + n) % (mib * kMiB)) {
                io(true, wfd, buf, n, off);
                written += n;
                if (c.flush && (unsynced += n) >= 90u * kMiB) { sync_data(wfd); unsynced = 0; } // one 100K-token record
                due += std::chrono::nanoseconds(static_cast<int64_t>(gap * 1e9));
                if (due > Clock::now()) std::this_thread::sleep_until(due); else due = Clock::now();
            }
        });
        std::vector<double> lat;
        std::vector<ds41::engram::ReadRequest> rq(burst);
        auto t0 = Clock::now();
        auto tick = t0;
        while (secs_since(t0) < secs) {
            for (uint32_t i = 0; i < burst; ++i)
                rq[i] = {(rng() % (mib * 256u)) * 4096u, rd.slab_slice(i * 4096u, 4096u), 4096u};
            const auto a = Clock::now();
            if (!rd.read_batch(rq.data(), burst)) { std::fprintf(stderr, "read_batch failed\n"); return 1; }
            lat.push_back(secs_since(a) * 1e6);
            tick += std::chrono::microseconds(static_cast<int64_t>(period_ms * 1000));
            std::this_thread::sleep_until(tick);
        }
        const double el = secs_since(t0);
        stop = true;
        wt.join();
        std::sort(lat.begin(), lat.end());
        auto q = [&](double p) { return lat[std::min(lat.size() - 1, static_cast<size_t>(p * lat.size()))]; };
        const auto over = std::count_if(lat.begin(), lat.end(), [](double v) { return v > 2000.0; });
        std::printf("%s>2ms: %3ld of %zu | %6d KiB %9.0f | %8.0f %8.0f %8.0f %8.0f %8.0f | %.0f\n", c.chunk_kib == 0 ? "idle     " : (c.flush ? "flush    " : "no flush "), static_cast<long>(over), lat.size(), c.chunk_kib, c.mbps, q(.5), q(.9), q(.99), q(.999),
                    lat.back(), written.load() / el / 1e6);
        std::fflush(stdout);
    }
    ka.stop();
    ::close(rfd); ::close(wfd);
    ::unlink(rpath.c_str()); ::unlink(wpath.c_str());
    return 0;
}
