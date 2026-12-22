// ============================================================================
// tests/bench_engram_uring_apst.cpp — Live spark-01 NVMe Engram io_uring
//                                     READ_FIXED & bg-APST=7ms Benchmark
//
// Benchmarks on spark-01's real NVMe SSD (Samsung MZALC4T0HBL1-00B07) against
// the real 95 GB DeepSeek-V4.1-Flash-1214 shard:
//   /path/to/models/DeepSeek-V4.1-Flash-1214/model-00047-of-00048.safetensors
//
// 1. Bit-exactness + latency/BW comparison:
//    pread vs io_uring READ vs io_uring READ_FIXED on:
//      - QD=12 x 16 KiB (C1 Engram lookup: 6 draft tokens x layers 1 & 14)
//      - QD=48 x 16 KiB (C16 Engram lookup)
//    + MDTS (128 KiB) auto-split verification on 512 KiB read (4 x 128 KiB SQEs).
// 2. Controlled idle-gap APST probe (0 ms to 2 s idle sleep before QD=12 x 16 KiB READ_FIXED):
//      no keepalive, EngramApstKeepalive on page 0 (interval_ms = 7), and the same keepalive on a
//      different page every tick (DS41_ENGRAM_KEEPALIVE_ROTATE). If the page 0 arm is slower than the
//      rotating one after a long gap, the drive answered the keepalive from its cache.
//
// Build on spark-01 (ZERO liburing-dev dependency):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -Iinclude tests/bench_engram_uring_apst.cpp -o build/bench_engram_uring_apst
// ============================================================================

#include "ds41_engram_uring.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ds41::engram;

inline uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

struct BenchStats {
    double p50_us  = 0.0;
    double p95_us  = 0.0;
    double p99_us  = 0.0;
    double max_us  = 0.0;
    double mean_us = 0.0;
    double bw_gbs  = 0.0;
};

BenchStats summarize(std::vector<double> samples, size_t bytes_per_iter) {
    BenchStats s{};
    if (samples.empty()) return s;
    std::sort(samples.begin(), samples.end());
    auto pct = [&](double p) {
        const size_t idx = static_cast<size_t>(p * static_cast<double>(samples.size() - 1));
        return samples[idx];
    };
    s.p50_us  = pct(0.50);
    s.p95_us  = pct(0.95);
    s.p99_us  = pct(0.99);
    s.max_us  = samples.back();
    s.mean_us = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());
    s.bw_gbs  = static_cast<double>(bytes_per_iter) / (s.mean_us * 1000.0);
    return s;
}

} // namespace

int main(int argc, char** argv) {
    const std::string path =
        (argc >= 2) ? argv[1]
                    : "/path/to/models/DeepSeek-V4.1-Flash-1214/model-00047-of-00048.safetensors";

    // Pin benchmark thread to Cortex-X925 core 5 (SCHED_FIFO prio 45 if permitted)
    const bool pinned = pin_thread_x925(5, kDefaultX925SchedPrio);

    ReaderOptions opts;
    opts.use_o_direct            = true;
    opts.allow_o_direct_fallback = false; // Require real O_DIRECT on NVMe!
    opts.enable_io_uring         = true;
    opts.register_staging_slab   = true;
    opts.single_issuer           = true;
    opts.ring_depth              = 256u;
    opts.max_sqe_bytes           = kDefaultMdtsBytes; // 128 KiB MDTS
    opts.slab_bytes              = 4u * 1024u * 1024u; // 4 MiB 64K-aligned registered slab

    RawUringEngramReader reader;
    if (!reader.open(path, opts)) {
        std::fprintf(stderr, "ERROR: Failed to open %s with O_DIRECT\n", path.c_str());
        return 1;
    }

    const uint64_t file_size = reader.file_size();
    constexpr uint32_t kRowBytes = 16u * 1024u; // 16 KiB Engram row
    if (file_size < 64ULL * 1024 * 1024) {
        std::fprintf(stderr, "ERROR: Target file too small (%llu bytes)\n",
                     static_cast<unsigned long long>(file_size));
        return 1;
    }

    const uint64_t num_rows = (file_size - 1024ULL * 1024) / kRowBytes;

    std::printf("=== DS4.1-Fast v0.5.0 Live NVMe Engram io_uring + APST Benchmark ===\n");
    std::printf("Target:      %s (%.2f GiB)\n", path.c_str(),
                static_cast<double>(file_size) / (1024.0 * 1024.0 * 1024.0));
    std::printf("Config:      O_DIRECT=%s | io_uring=%s (SQ=%u) | READ_FIXED=%s | slab=%zu KiB (align=%zu) | MDTS=%u KiB | X925_pin=%s\n\n",
                reader.is_o_direct() ? "YES" : "NO",
                reader.using_io_uring() ? "YES" : "NO",
                reader.sq_entries(),
                reader.buffers_registered() ? "YES" : "NO",
                reader.slab_bytes() / 1024u,
                static_cast<size_t>(reinterpret_cast<uintptr_t>(reader.slab_data()) % kSlabAlignBytes == 0 ? kSlabAlignBytes : 0),
                reader.max_sqe_bytes() / 1024u,
                pinned ? "CPU5" : "NO");

    if (!reader.using_io_uring() || !reader.buffers_registered()) {
        std::fprintf(stderr, "ERROR: io_uring or IORING_REGISTER_BUFFERS unavailable on this host\n");
        return 1;
    }

    std::mt19937_64 rng(20261214ULL);
    auto rand_row_offset = [&]() -> uint64_t {
        return (rng() % num_rows) * static_cast<uint64_t>(kRowBytes);
    };

    // ------------------------------------------------------------------------
    // 1. Bit-exactness verification: pread vs io_uring READ vs io_uring READ_FIXED
    //    on QD=12 x 16 KiB, QD=48 x 16 KiB, and 512 KiB MDTS auto-split (4 x 128 KiB)
    // ------------------------------------------------------------------------
    auto verify_bit_exact_qd = [&](uint32_t qd, const char* label) -> bool {
        const size_t total_bytes = static_cast<size_t>(qd) * kRowBytes;
        std::vector<ReadRequest> reqs(qd);
        for (uint32_t i = 0; i < qd; ++i) {
            reqs[i] = ReadRequest{rand_row_offset(),
                                  reader.slab_slice(static_cast<size_t>(i) * kRowBytes, kRowBytes),
                                  kRowBytes};
        }

        std::vector<uint8_t> ref_pread(total_bytes, 0);
        std::vector<uint8_t> got_read(total_bytes, 0);
        std::vector<uint8_t> got_fixed(total_bytes, 0);

        std::memset(reader.slab_data(), 0x11, total_bytes);
        if (!reader.read_batch(reqs.data(), qd, ReadMode::Pread)) return false;
        std::memcpy(ref_pread.data(), reader.slab_data(), total_bytes);

        std::memset(reader.slab_data(), 0x22, total_bytes);
        if (!reader.read_batch(reqs.data(), qd, ReadMode::UringRead)) return false;
        std::memcpy(got_read.data(), reader.slab_data(), total_bytes);

        std::memset(reader.slab_data(), 0x33, total_bytes);
        if (!reader.read_batch(reqs.data(), qd, ReadMode::UringReadFixed)) return false;
        std::memcpy(got_fixed.data(), reader.slab_data(), total_bytes);

        const bool read_eq  = (std::memcmp(ref_pread.data(), got_read.data(), total_bytes) == 0);
        const bool fixed_eq = (std::memcmp(ref_pread.data(), got_fixed.data(), total_bytes) == 0);

        // Quick non-trivial checksum so we know we read real tensor bytes
        uint64_t fnv = 14695981039346656037ULL;
        for (size_t i = 0; i < total_bytes; i += 64) {
            fnv ^= ref_pread[i];
            fnv *= 1099511628211ULL;
        }
        std::printf("[VERIFY] %-22s (%zu KiB): READ==pread=%s | READ_FIXED==pread=%s | sample_hash=0x%016llx\n",
                    label,
                    total_bytes / 1024u,
                    read_eq ? "PASS" : "FAIL",
                    fixed_eq ? "PASS" : "FAIL",
                    static_cast<unsigned long long>(fnv));
        return read_eq && fixed_eq;
    };

    if (!verify_bit_exact_qd(12u, "C1  QD=12 x 16 KiB") ||
        !verify_bit_exact_qd(48u, "C16 QD=48 x 16 KiB")) {
        std::fprintf(stderr, "ERROR: Bit-exact verification FAILED!\n");
        return 1;
    }

    // MDTS auto-split verification (512 KiB -> 4 x 128 KiB SQEs)
    {
        constexpr uint32_t kBigLen = 512u * 1024u;
        const uint64_t off = rand_row_offset();
        std::vector<uint8_t> ref_big(kBigLen, 0);
        std::memset(reader.slab_data(), 0x44, kBigLen);
        if (!reader.read_one(off, reader.slab_data(), kBigLen, ReadMode::Pread)) return 1;
        std::memcpy(ref_big.data(), reader.slab_data(), kBigLen);

        reader.reset_stats();
        std::memset(reader.slab_data(), 0x55, kBigLen);
        if (!reader.read_one(off, reader.slab_data(), kBigLen, ReadMode::UringReadFixed)) return 1;
        const ReaderStats st = reader.stats();
        const bool eq = (std::memcmp(ref_big.data(), reader.slab_data(), kBigLen) == 0);
        std::printf("[VERIFY] MDTS split 512 KiB    (512 KiB): segments=%llu (mdts_splits=%llu) | READ_FIXED==pread=%s\n\n",
                    static_cast<unsigned long long>(st.last_batch_segments),
                    static_cast<unsigned long long>(st.mdts_splits),
                    eq ? "PASS" : "FAIL");
        if (!eq || st.last_batch_segments != 4u) return 1;
    }

    // ------------------------------------------------------------------------
    // 2. Throughput & Latency Benchmark: pread vs io_uring READ vs READ_FIXED
    // ------------------------------------------------------------------------
    // Warm up drive into PS0
    {
        std::vector<ReadRequest> warm(12);
        for (int w = 0; w < 32; ++w) {
            for (uint32_t i = 0; i < 12; ++i) {
                warm[i] = ReadRequest{rand_row_offset(),
                                      reader.slab_slice(static_cast<size_t>(i) * kRowBytes, kRowBytes),
                                      kRowBytes};
            }
            if (!reader.read_batch(warm.data(), 12u, ReadMode::UringReadFixed)) return 1;
        }
    }

    auto run_qd_bench = [&](const char* name, uint32_t qd, ReadMode mode, int iters) -> BenchStats {
        const size_t total_bytes = static_cast<size_t>(qd) * kRowBytes;
        std::vector<ReadRequest> reqs(qd);
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(iters));

        // Pre-generate deterministic offset schedule outside timing window
        std::mt19937_64 local_rng(20261214ULL ^ (static_cast<uint64_t>(qd) << 16));
        std::vector<uint64_t> offsets(static_cast<size_t>(iters) * qd);
        for (auto& o : offsets) {
            o = (local_rng() % num_rows) * static_cast<uint64_t>(kRowBytes);
        }

        // 10-iter untimed warmup per mode
        for (int w = 0; w < 10; ++w) {
            for (uint32_t i = 0; i < qd; ++i) {
                reqs[i] = ReadRequest{offsets[static_cast<size_t>(w) * qd + i],
                                      reader.slab_slice(static_cast<size_t>(i) * kRowBytes, kRowBytes),
                                      kRowBytes};
            }
            if (!reader.read_batch(reqs.data(), qd, mode)) {
                std::fprintf(stderr, "Warmup read failed for %s\n", name);
                std::exit(1);
            }
        }

        for (int it = 0; it < iters; ++it) {
            for (uint32_t i = 0; i < qd; ++i) {
                reqs[i] = ReadRequest{offsets[static_cast<size_t>(it) * qd + i],
                                      reader.slab_slice(static_cast<size_t>(i) * kRowBytes, kRowBytes),
                                      kRowBytes};
            }
            const uint64_t t0 = now_ns();
            if (!reader.read_batch(reqs.data(), qd, mode)) {
                std::fprintf(stderr, "Benchmark read failed for %s\n", name);
                std::exit(1);
            }
            const uint64_t t1 = now_ns();
            samples.push_back(static_cast<double>(t1 - t0) / 1000.0);
        }

        const BenchStats st = summarize(samples, total_bytes);
        std::printf("%-34s | %8.1f | %8.1f | %8.1f | %8.1f | %7.2f\n",
                    name, st.p50_us, st.p95_us, st.p99_us, st.mean_us, st.bw_gbs);
        return st;
    };

    std::printf("=== Benchmark 1: Engram Lookup Latency (O_DIRECT randread, 95 GB shard) ===\n");
    std::printf("%-34s | %8s | %8s | %8s | %8s | %7s\n",
                "Mode & Workload", "p50 us", "p95 us", "p99 us", "mean us", "BW GB/s");
    std::printf("---------------------------------------------------------------------------------------\n");

    const BenchStats c1_pread = run_qd_bench("C1  QD=12 x 16K  pread (sync)",      12u, ReadMode::Pread,          300);
    const BenchStats c1_read  = run_qd_bench("C1  QD=12 x 16K  io_uring READ",      12u, ReadMode::UringRead,      300);
    const BenchStats c1_fixed = run_qd_bench("C1  QD=12 x 16K  io_uring READ_FIXED", 12u, ReadMode::UringReadFixed, 300);
    std::printf("  -> C1  speedup vs pread: READ=%.2fx (p50) | READ_FIXED=%.2fx (p50), %.2fx (mean)\n",
                c1_pread.p50_us / std::max(1e-6, c1_read.p50_us),
                c1_pread.p50_us / std::max(1e-6, c1_fixed.p50_us),
                c1_pread.mean_us / std::max(1e-6, c1_fixed.mean_us));

    std::printf("---------------------------------------------------------------------------------------\n");
    const BenchStats c16_pread = run_qd_bench("C16 QD=48 x 16K  pread (sync)",      48u, ReadMode::Pread,          200);
    const BenchStats c16_read  = run_qd_bench("C16 QD=48 x 16K  io_uring READ",      48u, ReadMode::UringRead,      200);
    const BenchStats c16_fixed = run_qd_bench("C16 QD=48 x 16K  io_uring READ_FIXED", 48u, ReadMode::UringReadFixed, 200);
    std::printf("  -> C16 speedup vs pread: READ=%.2fx (p50) | READ_FIXED=%.2fx (p50), %.2fx (mean)\n\n",
                c16_pread.p50_us / std::max(1e-6, c16_read.p50_us),
                c16_pread.p50_us / std::max(1e-6, c16_fixed.p50_us),
                c16_pread.mean_us / std::max(1e-6, c16_fixed.mean_us));

    // ------------------------------------------------------------------------
    // 3. Controlled Idle-Gap APST Probe: no keepalive, page 0 every 7 ms, another page every 7 ms
    // ------------------------------------------------------------------------
    const int idle_gaps_ms[] = {0, 5, 25, 120, 500, 2000};
    constexpr int kProbeReps = 15;

    auto run_apst_probe = [&](const char* phase_label, std::vector<BenchStats>& out_stats) {
        out_stats.clear();
        std::vector<ReadRequest> reqs(12);
        std::printf("=== Benchmark 2 (%s): Idle-Gap Probe -> QD=12 x 16 KiB READ_FIXED ===\n", phase_label);
        std::printf("  %-10s | %9s | %9s | %9s | %9s\n", "idle_gap", "p50 us", "p95 us", "max us", "mean us");
        std::printf("  ----------------------------------------------------------\n");

        // Equalize starting controller thermal/PS0 state before each phase
        for (int w = 0; w < 16; ++w) {
            for (uint32_t i = 0; i < 12u; ++i) {
                reqs[i] = ReadRequest{rand_row_offset(),
                                      reader.slab_slice(static_cast<size_t>(i) * kRowBytes, kRowBytes),
                                      kRowBytes};
            }
            if (!reader.read_batch(reqs.data(), 12u, ReadMode::UringReadFixed)) {
                std::fprintf(stderr, "APST probe warmup failed\n");
                std::exit(1);
            }
        }

        for (int gap_ms : idle_gaps_ms) {
            std::vector<double> samples;
            samples.reserve(kProbeReps);
            for (int rep = 0; rep < kProbeReps; ++rep) {
                for (uint32_t i = 0; i < 12u; ++i) {
                    reqs[i] = ReadRequest{rand_row_offset(),
                                          reader.slab_slice(static_cast<size_t>(i) * kRowBytes, kRowBytes),
                                          kRowBytes};
                }
                if (gap_ms > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms));
                }
                const uint64_t t0 = now_ns();
                if (!reader.read_batch(reqs.data(), 12u, ReadMode::UringReadFixed)) {
                    std::fprintf(stderr, "APST probe read failed\n");
                    std::exit(1);
                }
                const uint64_t t1 = now_ns();
                samples.push_back(static_cast<double>(t1 - t0) / 1000.0);
            }
            const BenchStats st = summarize(samples, 12u * kRowBytes);
            out_stats.push_back(st);
            std::printf("  %4d ms    | %9.1f | %9.1f | %9.1f | %9.1f\n",
                        gap_ms, st.p50_us, st.p95_us, st.max_us, st.mean_us);
        }
        std::printf("\n");
    };

    std::vector<BenchStats> without_ka;
    std::vector<BenchStats> with_ka[2]; // page 0, rotating
    uint64_t ka_errs = 0u;

    run_apst_probe("WITHOUT keepalive", without_ka);

    for (int rotate = 0; rotate < 2; ++rotate) {
        EngramApstKeepalive keepalive;
        if (!keepalive.start(path, kDefaultApstIntervalMs, false, -1, rotate != 0, /*record=*/true)) {
            std::fprintf(stderr, "ERROR: Failed to start EngramApstKeepalive(7ms) with O_DIRECT\n");
            return 1;
        }
        // Allow 2 ticks to confirm PS0 lock before probing
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        run_apst_probe(rotate ? "keepalive every 7 ms, ROTATING page" : "keepalive every 7 ms, page 0",
                       with_ka[rotate]);
        const auto     window  = keepalive.clock().take(now_ns());
        const uint64_t stop_t0 = now_ns();
        keepalive.stop();
        ka_errs += keepalive.read_errors();
        std::printf("  keepalive: ticks=%llu errors=%llu worst_late=%.0f us slowest_read=%.0f us stop=%.3f ms\n\n",
                    static_cast<unsigned long long>(keepalive.ticks_completed()),
                    static_cast<unsigned long long>(keepalive.read_errors()),
                    static_cast<double>(window.late_ns) / 1000.0,
                    static_cast<double>(window.read_ns) / 1000.0,
                    static_cast<double>(now_ns() - stop_t0) / 1e6);
    }

    std::printf("=== APST Keepalive Summary (p50 / max us) ===\n");
    std::printf("  %-10s | %19s | %19s | %19s\n", "idle_gap", "no keepalive", "page 0", "rotating");
    std::printf("  -----------------------------------------------------------------------------\n");
    for (size_t i = 0; i < without_ka.size(); ++i) {
        std::printf("  %4d ms    | %8.1f / %8.1f | %8.1f / %8.1f | %8.1f / %8.1f\n", idle_gaps_ms[i],
                    without_ka[i].p50_us, without_ka[i].max_us, with_ka[0][i].p50_us, with_ka[0][i].max_us,
                    with_ka[1][i].p50_us, with_ka[1][i].max_us);
    }

    const ReaderStats final_st = reader.stats();
    std::printf("\nFinal ReaderStats: batches=%llu, sqes=%llu, cqes=%llu, fixed_sqes=%llu, non_fixed_sqes=%llu, pread_ops=%llu, last_user_data=%llu\n",
                static_cast<unsigned long long>(final_st.batches_completed),
                static_cast<unsigned long long>(final_st.sqes_submitted),
                static_cast<unsigned long long>(final_st.cqes_reaped),
                static_cast<unsigned long long>(final_st.fixed_sqes),
                static_cast<unsigned long long>(final_st.non_fixed_sqes),
                static_cast<unsigned long long>(final_st.pread_ops),
                static_cast<unsigned long long>(final_st.last_user_data));

    return (ka_errs == 0u) ? 0 : 1;
}
