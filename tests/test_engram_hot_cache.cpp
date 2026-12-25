// ============================================================================
// tests/test_engram_hot_cache.cpp — Portable Mac + Linux Unit & Simulation
//                                   Test Suite for ds41_engram_hot_cache.hpp
//
// Build & run on macOS:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -DNDEBUG -Iinclude tests/test_engram_hot_cache.cpp -o build/test_engram_hot_cache && ./build/test_engram_hot_cache
//
// Build & run on Linux (spark-01):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DNDEBUG -pthread -Iinclude tests/test_engram_hot_cache.cpp -o build/test_engram_hot_cache && ./build/test_engram_hot_cache
// ============================================================================

#include "ds41_engram_hot_cache.hpp"
#include "ds41_host_worker_pool.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unordered_set>
#include <unistd.h>
#include <vector>

// The n-th allocation of at least 32 KiB from now on fails, -1: none.
std::atomic<long> g_fail_large_alloc{-1};
void* operator new(std::size_t n) {
    if (n >= 32768u && g_fail_large_alloc.load() >= 0 && g_fail_large_alloc.fetch_sub(1) == 0) throw std::bad_alloc();
    if (void* p = std::malloc(n ? n : 1u)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_failures;                                                                  \
            return;                                                                        \
        }                                                                                  \
    } while (0)

// Deterministic 64-bit PRNG (SplitMix64)
struct DetRng {
    uint64_t state;
    explicit DetRng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double next_unit() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

// Deterministic 264-byte physical Engram row generator (256 FP8 bytes + 8 UE8M0 scales)
void fill_deterministic_row(uint64_t row_id, uint8_t* dst, size_t len) {
    uint64_t x = row_id * 0x9E3779B97F4A7C15ULL ^ 0xD1B54A32D192ED03ULL;
    for (size_t i = 0u; i < len; ++i) {
        x = ds41::engram::detail::splitmix64(x ^ static_cast<uint64_t>(i));
        dst[i] = static_cast<uint8_t>(x & 0xFFu);
    }
}

// Deterministic reference FP32 reduction over 264-byte physical rows (256 FP8 + 8 UE8M0)
// to verify strict 0-ULP bit-identical numerical equivalence.
float dequant_reduce_rows_fp32(const uint8_t* rows, size_t num_rows) {
    float acc = 0.0f;
    for (size_t r = 0u; r < num_rows; ++r) {
        const uint8_t* row    = rows + r * ds41::engram::kPhysicalRowBytes;
        const uint8_t* scales = row + ds41::engram::kPhysicalFp8Bytes;
        for (size_t g = 0u; g < ds41::engram::kPhysicalScaleBytes; ++g) {
            // UE8M0 scale exponent centered around 127, clamped to safe finite range
            const int exp = static_cast<int>(scales[g] & 0x1Fu) - 16;
            const float s = std::ldexp(1.0f, exp);
            float group_sum = 0.0f;
            for (size_t j = 0u; j < 32u; ++j) {
                const uint8_t b = row[g * 32u + j];
                const float v = static_cast<float>(static_cast<int>(b) - 128) * 0.0625f;
                group_sum += v * s;
            }
            acc += group_sum;
        }
    }
    return acc;
}

uint32_t float_to_bits(float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

std::string create_temp_file_from_buffer(const std::string& tag, const std::vector<uint8_t>& data) {
    std::string path = "/tmp/ds41_test_engram_hot_" + tag + "_" + std::to_string(::getpid()) + ".bin";
    int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0) return {};
    size_t written = 0u;
    while (written < data.size()) {
        ssize_t w = ::write(fd, data.data() + written, data.size() - written);
        if (w <= 0) {
            ::close(fd);
            ::unlink(path.c_str());
            return {};
        }
        written += static_cast<size_t>(w);
    }
    (void)::fsync(fd);
    ::close(fd);
    return path;
}

// ============================================================================
// Test 1: Physical Lookup Accounting & 4 KiB Page Packing (§E14, §E18)
// ============================================================================
void test_physical_accounting_and_packing() {
    using namespace ds41::engram;
    CHECK(kPhysicalRowBytes == 264u, "physical row must be 264 B (256 FP8 + 8 UE8M0)");
    CHECK(kBytesPerTokenAllLayers == 12672u, "all orders & both layers must be 12,672 B/token");
    CHECK(kBytesPerTokenTp4Rank == 3168u, "balanced TP4 share must be 3,168 B/token/rank");
    CHECK(kRowsPerPackedPage == 15u, "4 KiB page holds exactly 15 rows");
    CHECK(kPackedPagePayloadBytes == 3960u, "15 * 264 = 3,960 B payload");
    CHECK(kPackedPagePaddingBytes == 136u, "136 B per-page padding");

    for (uint64_t row_id = 0u; row_id < 50000u; ++row_id) {
        const uint64_t page_off = packed_page_file_offset(row_id);
        const uint32_t in_page  = packed_row_offset_in_page(row_id);
        CHECK((page_off % kPageBytes) == 0u, "page offset must be 4 KiB aligned");
        CHECK(in_page + kPhysicalRowBytes <= kPageBytes, "row must never straddle 4 KiB page");
        CHECK(packed_row_file_offset(row_id) == page_off + in_page, "row file offset exact");
    }

    std::printf("[PASS] test_physical_accounting_and_packing (row=264B, tok=12672B, tp4=3168B, 15 rows/4KiB)\n");
}

// ============================================================================
// Test 2: 0-ULP Bit-Exactness (Direct & 4 KiB Packed Page Paths via Reader)
// ============================================================================
void test_zero_ulp_bit_exactness() {
    using namespace ds41::engram;

    constexpr uint64_t kNumShardRows = 4096u;

    // --- Part A: Direct contiguous 264 B shard file (2,048 mixed lookups) ---
    std::vector<uint8_t> contig_file(kNumShardRows * kPhysicalRowBytes);
    for (uint64_t r = 0u; r < kNumShardRows; ++r) {
        fill_deterministic_row(r, contig_file.data() + r * kPhysicalRowBytes, kPhysicalRowBytes);
    }
    const std::string contig_path = create_temp_file_from_buffer("contig", contig_file);
    CHECK(!contig_path.empty(), "create contiguous temp shard file");

    RawUringEngramReader reader;
    ReaderOptions ropts;
    ropts.use_o_direct            = false; // Non-4KiB-aligned 264 B direct reads
    ropts.allow_o_direct_fallback = true;
    ropts.enable_io_uring         = true;
    ropts.slab_bytes              = 2u * 1024u * 1024u;
    CHECK(reader.open(contig_path, ropts), "open contiguous shard with RawUringEngramReader");

    HotCacheConfig cfg;
    cfg.entry_bytes           = kPhysicalRowBytes;
    cfg.tier1_budget_bytes    = 512u * 1024u;  // Fits ~1,600 rows
    cfg.tier2_budget_bytes    = 256u * 1024u;  // Fits ~800 rows -> forces real evictions
    cfg.combined_budget_bytes = 768u * 1024u;
    cfg.verify_integrity      = true;

    EngramHotCache cache;
    CHECK(cache.init(cfg), "init EngramHotCache");

    // Pin top 512 rows in Tier 1 (checkpoint_gen = 7)
    constexpr uint32_t kCkptGen = 7u;
    std::vector<StaticZipfHotTable::EntryInput> hot_entries;
    hot_entries.reserve(512u);
    for (uint64_t r = 0u; r < 512u; ++r) {
        EngramKey key{};
        key.layer_id       = static_cast<uint16_t>((r & 1u) ? 14u : 1u);
        key.table_id       = static_cast<uint16_t>(r % 24u);
        key.checkpoint_gen = kCkptGen;
        key.ngram_hash     = r;
        hot_entries.push_back(StaticZipfHotTable::EntryInput{
            key, contig_file.data() + r * kPhysicalRowBytes
        });
    }
    CHECK(cache.build_tier1(hot_entries), "build Tier 1 hot table");
    CHECK(cache.tier1().size() == 512u, "Tier 1 holds 512 entries");

    // Run 32 batches x 64 lookups = 2,048 lookups (mix of Tier 1, Tier 2, misses, evictions)
    constexpr uint32_t kNumBatches   = 32u;
    constexpr uint32_t kBatchSize    = 64u;
    constexpr uint32_t kTotalLookups = kNumBatches * kBatchSize;

    std::vector<uint8_t> cached_out(kTotalLookups * kPhysicalRowBytes, 0xCCu);
    std::vector<uint8_t> cold_out(kTotalLookups * kPhysicalRowBytes, 0x33u);

    DetRng rng(0x123456789ABCDEF0ULL);
    ResolveBatchResult res;

    for (uint32_t b = 0u; b < kNumBatches; ++b) {
        std::vector<EngramLookup> lookups(kBatchSize);
        std::vector<ReadRequest>  cold_reqs(kBatchSize);
        for (uint32_t i = 0u; i < kBatchSize; ++i) {
            const uint32_t global_idx = b * kBatchSize + i;
            uint64_t r = 0u;
            const uint64_t sel = rng.next_u64() % 100u;
            if (sel < 35u) {
                r = rng.next_u64() % 512u;                 // Tier 1 hot set
            } else if (sel < 75u) {
                r = 512u + (rng.next_u64() % 600u);        // Tier 2 warm working set
            } else {
                r = 1112u + (rng.next_u64() % (kNumShardRows - 1112u)); // Cold + eviction pressure
            }

            EngramKey key{};
            key.layer_id       = static_cast<uint16_t>((r & 1u) ? 14u : 1u);
            key.table_id       = static_cast<uint16_t>(r % 24u);
            key.checkpoint_gen = kCkptGen;
            key.ngram_hash     = r;

            const uint64_t off = r * kPhysicalRowBytes;
            uint8_t* dst_cached = cached_out.data() + static_cast<size_t>(global_idx) * kPhysicalRowBytes;
            uint8_t* dst_cold   = cold_out.data() + static_cast<size_t>(global_idx) * kPhysicalRowBytes;

            lookups[i] = EngramLookup{key, off, dst_cached, static_cast<uint32_t>(kPhysicalRowBytes), global_idx};
            cold_reqs[i] = ReadRequest{off, dst_cold, static_cast<uint32_t>(kPhysicalRowBytes)};
        }

        // Cold reference read (all 64 from reader)
        CHECK(reader.read_batch(cold_reqs.data(), kBatchSize), "cold reference read_batch");
        // Cache-assisted read (hits from RAM + compacted misses from reader + Tier 2 admit)
        CHECK(cache.resolve_and_fetch_batch(lookups.data(), kBatchSize, reader, res),
              "cache resolve_and_fetch_batch");
    }

    // Strict byte-by-byte + 0-ULP FP32 reduction check
    CHECK(std::memcmp(cached_out.data(), cold_out.data(), cached_out.size()) == 0,
          "cached path must be 100% byte-identical to cold NVMe read across all 2,048 lookups");

    const float red_cached = dequant_reduce_rows_fp32(cached_out.data(), kTotalLookups);
    const float red_cold   = dequant_reduce_rows_fp32(cold_out.data(), kTotalLookups);
    CHECK(float_to_bits(red_cached) == float_to_bits(red_cold),
          "dequantized FP32 reduction must be 0-ULP bit-identical");

    const CacheStats st = cache.stats();
    CHECK(st.total_lookups == kTotalLookups, "exact lookup count");
    CHECK(st.tier1_hits > 0u && st.tier2_hits > 0u && st.nvme_misses > 0u,
          "must exercise Tier 1 hits, Tier 2 hits, and NVMe misses");
    CHECK(st.tier1_hits + st.tier2_hits + st.nvme_misses == kTotalLookups, "accounting exact");
    CHECK(st.bytes_saved_nvme == (st.tier1_hits + st.tier2_hits) * kPhysicalRowBytes, "bytes saved exact");

    reader.close();
    ::unlink(contig_path.c_str());

    // --- Part B: 4 KiB-packed (15 x 264 B/page) O_DIRECT page-dedup path (§E18) ---
    constexpr uint64_t kPackedRows  = 1500u; // Exactly 100 pages of 4 KiB
    constexpr uint64_t kPackedPages = kPackedRows / kRowsPerPackedPage;
    std::vector<uint8_t> packed_file(kPackedPages * kPageBytes, 0u);
    for (uint64_t r = 0u; r < kPackedRows; ++r) {
        fill_deterministic_row(r + 100000u, packed_file.data() + packed_row_file_offset(r), kPhysicalRowBytes);
    }
    const std::string packed_path = create_temp_file_from_buffer("packed", packed_file);
    CHECK(!packed_path.empty(), "create 4 KiB-packed temp shard file");

    ReaderOptions popts;
    popts.use_o_direct            = true;
    popts.allow_o_direct_fallback = true;
    popts.enable_io_uring         = true;
    popts.register_staging_slab   = true;
    popts.slab_bytes              = 2u * 1024u * 1024u;
    CHECK(reader.open(packed_path, popts), "open 4 KiB-packed shard with O_DIRECT/io_uring");

    EngramHotCache pcache;
    HotCacheConfig pcfg;
    pcfg.entry_bytes           = kPhysicalRowBytes;
    pcfg.tier1_budget_bytes    = 128u * 1024u;
    pcfg.tier2_budget_bytes    = 512u * 1024u;
    pcfg.combined_budget_bytes = 640u * 1024u;
    CHECK(pcache.init(pcfg), "init packed cache");

    // Lookup 1,024 rows (multiple rows land on the same 4 KiB page -> coalesced!)
    constexpr uint32_t kPackedLookups = 1024u;
    std::vector<uint8_t> p_cached(kPackedLookups * kPhysicalRowBytes, 0u);
    std::vector<uint8_t> p_ref(kPackedLookups * kPhysicalRowBytes, 0u);
    std::vector<EngramLookup> plookups(kPackedLookups);

    for (uint32_t i = 0u; i < kPackedLookups; ++i) {
        const uint64_t r = (i * 7u) % 300u; // Repeatedly hits 20 pages across 1,024 lookups
        EngramKey key{1u, 0u, 1u, r};
        plookups[i] = EngramLookup{
            key,
            packed_row_file_offset(r),
            p_cached.data() + static_cast<size_t>(i) * kPhysicalRowBytes,
            static_cast<uint32_t>(kPhysicalRowBytes),
            i
        };
        std::memcpy(p_ref.data() + static_cast<size_t>(i) * kPhysicalRowBytes,
                    packed_file.data() + packed_row_file_offset(r),
                    kPhysicalRowBytes);
    }

    ResolveBatchResult pres;
    CHECK(pcache.resolve_batch(plookups.data(), kPackedLookups, pres), "packed resolve_batch");
    PackedPagePlan plan;
    CHECK(pcache.build_packed_page_plan(pres.misses, reader.slab_data(), reader.slab_bytes(), plan),
          "build 4 KiB packed page plan");
    CHECK(plan.unique_pages <= 20u && plan.coalesced_misses > 900u,
          "page deduplication must coalesce 1,024 misses into <= 20 unique 4 KiB reads");
    CHECK(reader.read_batch(plan.page_reads.data(), static_cast<uint32_t>(plan.page_reads.size())),
          "read deduplicated 4 KiB pages via RawUringEngramReader");
    CHECK(pcache.scatter_packed_page_misses(pres.misses, plan, reader.slab_data()),
          "scatter packed pages into canonical outputs & commit to Tier 2");
    CHECK(std::memcmp(p_cached.data(), p_ref.data(), p_cached.size()) == 0,
          "4 KiB packed page path must be 100% byte-identical");

    // Re-running the same 1,024 lookups must now hit 100% in Tier 2 (0 NVMe misses!)
    std::fill(p_cached.begin(), p_cached.end(), 0u);
    CHECK(pcache.resolve_batch(plookups.data(), kPackedLookups, pres), "second packed resolve_batch");
    CHECK(pres.nvme_misses == 0u && pres.tier2_hits == kPackedLookups,
          "second packed batch must be 100% Tier-2 RAM hits");
    CHECK(std::memcmp(p_cached.data(), p_ref.data(), p_cached.size()) == 0,
          "second packed batch must remain 100% byte-identical");

    reader.close();
    ::unlink(packed_path.c_str());

    std::printf(
        "[PASS] test_zero_ulp_bit_exactness (2048 direct lookups: 0-ULP exact, T1=%llu T2=%llu miss=%llu, "
        "saved=%llu B; packed 4KiB dedup: 1024->%u pages, 2nd pass 100%% T2 hit)\n",
        static_cast<unsigned long long>(st.tier1_hits),
        static_cast<unsigned long long>(st.tier2_hits),
        static_cast<unsigned long long>(st.nvme_misses),
        static_cast<unsigned long long>(st.bytes_saved_nvme),
        plan.unique_pages);
}

// ============================================================================
// Test 3: Zipf (s = 1.07) C1 & C16 Hit Rate on 2-gram/3-gram Workload (§E16)
// ============================================================================
void test_zipf_c1_c16_hit_rate() {
    using namespace ds41::engram;

    // Exact inverse-CDF Zipf(s=1.07) over N = 500,000 distinct 2-gram/3-gram keys
    constexpr uint32_t kVocabN = 500000u;
    constexpr uint32_t kHotK   = 50000u;
    constexpr double   kZipfS  = 1.07;

    std::vector<double> cdf(kVocabN);
    double sum = 0.0;
    for (uint32_t i = 0u; i < kVocabN; ++i) {
        sum += std::pow(static_cast<double>(i + 1u), -kZipfS);
        cdf[i] = sum;
    }
    const double inv_total = 1.0 / sum;
    for (uint32_t i = 0u; i < kVocabN; ++i) {
        cdf[i] *= inv_total;
    }
    const double theoretical_top_k = cdf[kHotK - 1u];

    auto sample_zipf_rank = [&](DetRng& rng) -> uint32_t {
        const double u = rng.next_unit();
        auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        if (it == cdf.end()) return kVocabN - 1u;
        return static_cast<uint32_t>(it - cdf.begin());
    };

    // Build Tier 1 with top 50,000 hottest Zipf 2-gram/3-gram entries (~15 MiB)
    std::vector<uint8_t> hot_payloads(static_cast<size_t>(kHotK) * kPhysicalRowBytes);
    std::vector<StaticZipfHotTable::EntryInput> hot_entries;
    hot_entries.reserve(kHotK);
    for (uint32_t rank = 0u; rank < kHotK; ++rank) {
        uint8_t* ptr = hot_payloads.data() + static_cast<size_t>(rank) * kPhysicalRowBytes;
        fill_deterministic_row(rank, ptr, kPhysicalRowBytes);
        EngramKey key{1u, static_cast<uint16_t>((rank & 1u) ? 3u : 2u), 1u, static_cast<uint64_t>(rank)};
        hot_entries.push_back(StaticZipfHotTable::EntryInput{key, ptr});
    }

    auto run_stream = [&](uint32_t batch_size, uint32_t total_lookups, uint64_t seed, CacheStats& out_stats) -> bool {
        HotCacheConfig cfg;
        cfg.entry_bytes           = kPhysicalRowBytes;
        cfg.tier1_budget_bytes    = 64ull * 1024ull * 1024ull; // <= 256 MiB
        cfg.tier2_budget_bytes    = 32ull * 1024ull * 1024ull; // <= 192 MiB (~105K rows)
        cfg.combined_budget_bytes = kDefaultCombinedBudgetBytes;

        EngramHotCache cache;
        if (!cache.init(cfg)) return false;
        if (!cache.build_tier1(hot_entries)) return false;

        DetRng rng(seed);
        std::vector<uint8_t> out_buf(static_cast<size_t>(batch_size) * kPhysicalRowBytes);
        std::vector<EngramLookup> batch(batch_size);
        ResolveBatchResult res;

        const uint32_t steps = total_lookups / batch_size;
        for (uint32_t s = 0u; s < steps; ++s) {
            for (uint32_t i = 0u; i < batch_size; ++i) {
                const uint32_t rank = sample_zipf_rank(rng);
                EngramKey key{1u, static_cast<uint16_t>((rank & 1u) ? 3u : 2u), 1u, static_cast<uint64_t>(rank)};
                batch[i] = EngramLookup{
                    key,
                    static_cast<uint64_t>(rank) * kPhysicalRowBytes,
                    out_buf.data() + static_cast<size_t>(i) * kPhysicalRowBytes,
                    static_cast<uint32_t>(kPhysicalRowBytes),
                    s * batch_size + i
                };
            }
            if (!cache.resolve_batch(batch.data(), batch_size, res)) return false;
            // Simulate NVMe miss fill + Tier 2 admission
            for (const auto& m : res.misses) {
                fill_deterministic_row(m.key.ngram_hash, static_cast<uint8_t*>(m.dst_buf), kPhysicalRowBytes);
            }
            cache.commit_misses(res.misses);
        }
        out_stats = cache.stats();
        return true;
    };

    CacheStats c1_stats{};
    CacheStats c16_stats{};
    CHECK(run_stream(1u,  20000u, 0xC1000001ULL, c1_stats),  "C1 Zipf stream");
    CHECK(run_stream(16u, 32000u, 0xC1600016ULL, c16_stats), "C16 Zipf stream");

    CHECK(c1_stats.tier1_hit_rate() > 0.80,  "C1 Tier-1 Zipf(s=1.07, K=50K/500K) hit rate must exceed 80%");
    CHECK(c1_stats.hit_rate() > c1_stats.tier1_hit_rate(), "C1 Tier-2 must improve upon Tier-1 alone");
    CHECK(c16_stats.tier1_hit_rate() > 0.80, "C16 Tier-1 Zipf(s=1.07, K=50K/500K) hit rate must exceed 80%");
    CHECK(c16_stats.hit_rate() > c16_stats.tier1_hit_rate(), "C16 Tier-2 must improve upon Tier-1 alone");

    std::printf(
        "[PASS] test_zipf_c1_c16_hit_rate (s=%.2f, N=%u, K=%u, theory_T1=%.2f%% | "
        "C1: T1=%.2f%% T2=%.2f%% total=%.2f%% | C16: T1=%.2f%% T2=%.2f%% total=%.2f%%)\n",
        kZipfS, kVocabN, kHotK, theoretical_top_k * 100.0,
        c1_stats.tier1_hit_rate() * 100.0, c1_stats.tier2_hit_rate() * 100.0, c1_stats.hit_rate() * 100.0,
        c16_stats.tier1_hit_rate() * 100.0, c16_stats.tier2_hit_rate() * 100.0, c16_stats.hit_rate() * 100.0);
}

// ============================================================================
// Test 4: Agentic 20-Line Edit Inside 50K-Token File (Turn 1 -> Turn 2, §E17)
// Proves > 98% Tier-2 replay hit rate on Turn 2 including shifted tokens AFTER
// the edit!
// ============================================================================
void test_agentic_50k_file_20line_edit_replay() {
    using namespace ds41::engram;

    constexpr size_t kFileTokens      = 50000u;
    constexpr size_t kEditStart       = 25000u; // Middle of the 50K-token file
    constexpr size_t kOldEditTokens   = 400u;   // ~20 lines x 20 tokens/line
    constexpr size_t kNewEditTokens   = 457u;   // Replaced with 23 lines -> shifts entire suffix by +57!
    constexpr uint32_t kCkptGen       = 1214u;

    // Generate a 50,000-token source file where every token is high-entropy/unique-ish
    // (simulating realistic repository code with unique identifiers/literals so replay hits
    // genuinely come from Turn 1 -> Turn 2 unchanged n-grams, NOT tiny-vocab luck).
    DetRng rng(0x50F11E2026ULL);
    std::vector<int32_t> turn1_tokens(kFileTokens);
    for (size_t i = 0u; i < kFileTokens; ++i) {
        turn1_tokens[i] = static_cast<int32_t>(100u + (rng.next_u64() % 120000u));
    }

    // Construct Turn 2: unchanged prefix [0..24999], 457 brand-new tokens (outside Turn 1 range),
    // unchanged suffix [25400..49999] shifted by +57 positions!
    std::vector<int32_t> turn2_tokens;
    turn2_tokens.reserve(kFileTokens - kOldEditTokens + kNewEditTokens);
    turn2_tokens.insert(turn2_tokens.end(), turn1_tokens.begin(), turn1_tokens.begin() + kEditStart);
    for (size_t i = 0u; i < kNewEditTokens; ++i) {
        turn2_tokens.push_back(static_cast<int32_t>(125000u + i)); // Guaranteed unseen in Turn 1
    }
    turn2_tokens.insert(turn2_tokens.end(),
                        turn1_tokens.begin() + kEditStart + kOldEditTokens,
                        turn1_tokens.end());

    const size_t t2_suffix_start = kEditStart + kNewEditTokens; // 25,457

    // Use default 192 MiB Tier-2 budget (holds > 640,000 264-byte physical rows ->
    // full 50K tokens x 2 layers x 3 orders (2/3/4-gram) x 2 heads/rank = 600,000 rows,
    // or here 2 layers x {2-gram, 3-gram} = 200,000 rows = ~61 MiB comfortably inside 192 MiB!).
    HotCacheConfig cfg;
    cfg.entry_bytes           = kPhysicalRowBytes;
    cfg.tier1_budget_bytes    = 0u; // Isolate Tier 2 replay cache strictly!
    cfg.tier2_budget_bytes    = kDefaultTier2BudgetBytes; // 192 MiB
    cfg.combined_budget_bytes = kDefaultCombinedBudgetBytes; // 448 MiB
    cfg.verify_integrity      = true;

    EngramHotCache cache;
    CHECK(cache.init(cfg), "init Tier-2 replay cache for 50K-token file");
    CHECK(cache.total_memory_bytes() <= kDefaultCombinedBudgetBytes, "within 448 MiB combined cap");

    // Helper to execute a full prefill turn over 2-gram, 3-gram, and 4-gram across layers 1 & 14
    // (6 physical lookups/token -> 300,000 rows for 50K tokens; fits completely in 192 MiB Tier 2!)
    constexpr uint16_t kLayers[2] = {1u, 14u};
    constexpr uint32_t kOrders[3] = {2u, 3u, 4u};
    constexpr size_t   kLookupsPerToken = 6u; // 2 layers x 3 orders (2/3/4-gram)
    constexpr size_t   kChunkTokens     = 512u;

    std::vector<uint8_t> chunk_buf(kChunkTokens * kLookupsPerToken * kPhysicalRowBytes);
    std::vector<EngramLookup> chunk_lookups;
    chunk_lookups.reserve(kChunkTokens * kLookupsPerToken);
    ResolveBatchResult res;

    auto run_turn = [&](const std::vector<int32_t>& tokens,
                        bool verify_payload_bytes,
                        uint64_t& prefix_hits, uint64_t& prefix_total,
                        uint64_t& edit_hits,   uint64_t& edit_total,
                        uint64_t& suffix_hits, uint64_t& suffix_total) -> bool {
        prefix_hits = prefix_total = edit_hits = edit_total = suffix_hits = suffix_total = 0u;
        std::vector<uint8_t> expected_row(kPhysicalRowBytes);

        for (size_t base = 0u; base < tokens.size(); base += kChunkTokens) {
            const size_t ntok = std::min(kChunkTokens, tokens.size() - base);
            chunk_lookups.clear();

            for (size_t j = 0u; j < ntok; ++j) {
                const size_t pos = base + j;
                int32_t local[4] = {
                    tokens[pos],
                    (pos >= 1u) ? tokens[pos - 1u] : ds41::kEngramPadTokenId,
                    (pos >= 2u) ? tokens[pos - 2u] : ds41::kEngramPadTokenId,
                    (pos >= 3u) ? tokens[pos - 3u] : ds41::kEngramPadTokenId
                };

                for (uint16_t layer : kLayers) {
                    for (uint32_t order : kOrders) {
                        const uint16_t table_id = static_cast<uint16_t>(order);
                        // Position-independent key!
                        const EngramKey key = make_ngram_key(layer, table_id, kCkptGen, local, order);
                        const size_t slot_idx = chunk_lookups.size();
                        chunk_lookups.push_back(EngramLookup{
                            key,
                            (key.ngram_hash & 0xFFFFFu) * kPhysicalRowBytes,
                            chunk_buf.data() + slot_idx * kPhysicalRowBytes,
                            static_cast<uint32_t>(kPhysicalRowBytes),
                            static_cast<uint32_t>(pos)
                        });
                    }
                }
            }

            if (!cache.resolve_batch(chunk_lookups.data(),
                                     static_cast<uint32_t>(chunk_lookups.size()),
                                     res)) {
                return false;
            }

            // Track per-region hit accounting using misses bitmap
            std::vector<uint8_t> is_miss(chunk_lookups.size(), 0u);
            for (const auto& m : res.misses) {
                is_miss[m.lookup_index] = 1u;
                fill_deterministic_row(m.key.ngram_hash, static_cast<uint8_t*>(m.dst_buf), kPhysicalRowBytes);
            }

            for (size_t idx = 0u; idx < chunk_lookups.size(); ++idx) {
                const size_t pos = chunk_lookups[idx].token_pos;
                const bool hit = (is_miss[idx] == 0u);
                if (pos < kEditStart) {
                    ++prefix_total;
                    if (hit) ++prefix_hits;
                } else if (pos < t2_suffix_start) {
                    ++edit_total;
                    if (hit) ++edit_hits;
                } else {
                    ++suffix_total;
                    if (hit) ++suffix_hits;
                }

                if (verify_payload_bytes && hit) {
                    fill_deterministic_row(chunk_lookups[idx].key.ngram_hash,
                                           expected_row.data(),
                                           kPhysicalRowBytes);
                    if (std::memcmp(chunk_lookups[idx].dst_buf, expected_row.data(), kPhysicalRowBytes) != 0) {
                        return false;
                    }
                }
            }

            cache.commit_misses(res.misses);
        }
        return true;
    };

    // Turn 1: cold populate
    uint64_t t1_ph = 0, t1_pt = 0, t1_eh = 0, t1_et = 0, t1_sh = 0, t1_st = 0;
    CHECK(run_turn(turn1_tokens, false, t1_ph, t1_pt, t1_eh, t1_et, t1_sh, t1_st), "Turn 1 prefill");
    const uint64_t turn1_evictions = cache.tier2().eviction_count();
    CHECK(turn1_evictions == 0u, "50K-token 2/3/4-gram footprint must fit in 192 MiB Tier 2 with zero evictions");

    // Reset telemetry to measure Turn 2 strictly
    cache.reset_stats();

    // Turn 2: 20-line edit in middle of 50K-token file (+57 position shift on suffix!)
    uint64_t t2_ph = 0, t2_pt = 0, t2_eh = 0, t2_et = 0, t2_sh = 0, t2_st = 0;
    CHECK(run_turn(turn2_tokens, true, t2_ph, t2_pt, t2_eh, t2_et, t2_sh, t2_st), "Turn 2 replay + byte verify");

    const CacheStats t2_stats = cache.stats();
    const double overall_hit_pct = t2_stats.tier2_hit_rate() * 100.0;
    const double prefix_hit_pct  = 100.0 * static_cast<double>(t2_ph) / static_cast<double>(t2_pt);
    const double suffix_hit_pct  = 100.0 * static_cast<double>(t2_sh) / static_cast<double>(t2_st);

    CHECK(t2_stats.tier1_hits == 0u, "Tier 1 intentionally empty for pure Tier 2 replay test");
    CHECK(overall_hit_pct > 98.0, "Turn 2 overall Tier-2 replay hit rate must exceed 98%");
    CHECK(prefix_hit_pct == 100.0, "Pre-edit prefix must achieve 100.00% Tier-2 replay hit rate");
    CHECK(suffix_hit_pct > 99.9, "Post-edit shifted suffix (+57 pos) must achieve > 99.9% Tier-2 replay hit rate");

    std::printf(
        "[PASS] test_agentic_50k_file_20line_edit_replay (Turn 2 overall T2 hit=%.2f%% [>98%%], "
        "prefix=%.2f%%, post-edit shifted +57 suffix=%.4f%%, misses=%llu/%llu, saved=%.2f MiB, "
        "T2_mem=%.2f MiB)\n",
        overall_hit_pct, prefix_hit_pct, suffix_hit_pct,
        static_cast<unsigned long long>(t2_stats.nvme_misses),
        static_cast<unsigned long long>(t2_stats.total_lookups),
        static_cast<double>(t2_stats.bytes_saved_nvme) / (1024.0 * 1024.0),
        static_cast<double>(cache.tier2_memory_bytes()) / (1024.0 * 1024.0));
}

// ============================================================================
// Test 5: Memory Budget Hard Cap Enforcement, LRU Eviction, Checkpoint Gen
// ============================================================================
void test_memory_budget_hard_cap_and_lru_eviction() {
    using namespace ds41::engram;

    // 1. Default 448 MiB combined cap math check (strictly <= 448 MiB < 500 MiB/rank)
    {
        const size_t t1_cap = StaticZipfHotTable::max_entries_for_budget(kDefaultTier1BudgetBytes, kPhysicalRowBytes);
        const size_t t2_cap = SessionEngramReplayCache::max_capacity_for_budget(kDefaultTier2BudgetBytes, kPhysicalRowBytes);
        const size_t t1_req = StaticZipfHotTable::required_bytes_for_entries(t1_cap, kPhysicalRowBytes);
        const size_t t2_req = SessionEngramReplayCache::required_bytes_for_capacity(t2_cap, kPhysicalRowBytes);
        CHECK(t1_req <= kDefaultTier1BudgetBytes, "default Tier 1 footprint <= 256 MiB");
        CHECK(t2_req <= kDefaultTier2BudgetBytes, "default Tier 2 footprint <= 192 MiB");
        CHECK(t1_req + t2_req <= kDefaultCombinedBudgetBytes, "combined footprint <= 448 MiB");
        CHECK(t2_cap >= 600000u, "192 MiB Tier 2 must hold >= 600K 264B rows (full 50K-tok TP4 replay)");
    }

    // 2. Reject invalid config where tier1 + tier2 > combined cap
    {
        HotCacheConfig bad;
        bad.tier1_budget_bytes    = 300ull * 1024ull * 1024ull;
        bad.tier2_budget_bytes    = 200ull * 1024ull * 1024ull;
        bad.combined_budget_bytes = kDefaultCombinedBudgetBytes; // 448 MiB
        EngramHotCache bad_cache;
        CHECK(!bad_cache.init(bad), "init must reject tier1 + tier2 > combined_budget_bytes");
    }

    // 3. Hard cap enforcement under tight 64 KiB + 64 KiB <= 128 KiB budget with 10x overload
    {
        constexpr size_t kTightCap = 64u * 1024u;
        HotCacheConfig cfg;
        cfg.entry_bytes           = kPhysicalRowBytes;
        cfg.tier1_budget_bytes    = kTightCap;
        cfg.tier2_budget_bytes    = kTightCap;
        cfg.combined_budget_bytes = 2u * kTightCap;

        EngramHotCache tight;
        CHECK(tight.init(cfg), "init tight-cap cache");

        // Feed 2,000 entries (>10x what fits in 64 KiB) into Tier 1
        std::vector<uint8_t> raw(2000u * kPhysicalRowBytes);
        std::vector<StaticZipfHotTable::EntryInput> inputs;
        inputs.reserve(2000u);
        for (uint64_t i = 0u; i < 2000u; ++i) {
            fill_deterministic_row(i, raw.data() + i * kPhysicalRowBytes, kPhysicalRowBytes);
            inputs.push_back(StaticZipfHotTable::EntryInput{EngramKey{1u, 0u, 1u, i}, raw.data() + i * kPhysicalRowBytes});
        }
        CHECK(tight.build_tier1(inputs), "build Tier 1 under tight 64 KiB cap");
        CHECK(tight.tier1_memory_bytes() <= kTightCap, "Tier 1 actual allocated bytes <= 64 KiB hard cap");
        CHECK(tight.tier1().size() > 0u && tight.tier1().size() < 2000u, "Tier 1 truncated cleanly to cap");

        // Insert 2,000 entries (>10x capacity) into Tier 2
        for (uint64_t i = 2000u; i < 4000u; ++i) {
            uint8_t buf[kPhysicalRowBytes];
            fill_deterministic_row(i, buf, kPhysicalRowBytes);
            CHECK(tight.tier2().insert(EngramKey{14u, 0u, 1u, i}, buf, kPhysicalRowBytes), "Tier 2 insert");
        }
        CHECK(tight.tier2_memory_bytes() <= kTightCap, "Tier 2 actual allocated bytes <= 64 KiB hard cap");
        CHECK(tight.total_memory_bytes() <= 2u * kTightCap, "combined actual bytes <= 128 KiB hard cap");
        CHECK(tight.tier2().size() == tight.tier2().capacity(), "Tier 2 saturated exactly at capacity");
        CHECK(tight.tier2().eviction_count() == (2000u - tight.tier2().capacity()), "exact eviction count");
    }

    // 4. Exact LRU eviction order verification (capacity = 4)
    {
        SessionEngramReplayCache lru;
        CHECK(lru.init(kPhysicalRowBytes, 64u * 1024u, true, 4u), "init LRU with capacity 4");
        CHECK(lru.capacity() == 4u, "capacity override == 4");

        auto make_key = [](uint64_t id) { return EngramKey{1u, 2u, 10u, id}; };
        uint8_t payload[6][kPhysicalRowBytes];
        for (uint64_t i = 0u; i < 6u; ++i) {
            fill_deterministic_row(i + 500u, payload[i], kPhysicalRowBytes);
        }
        uint8_t out[kPhysicalRowBytes];
        bool evicted = false;

        // Insert A(0), B(1), C(2), D(3) -> MRU [D, C, B, A] LRU
        for (uint64_t i = 0u; i < 4u; ++i) {
            CHECK(lru.insert(make_key(i), payload[i], kPhysicalRowBytes, &evicted), "insert initial 4");
            CHECK(!evicted, "no eviction while filling");
        }

        // Touch A(0) -> MRU [A, D, C, B] LRU
        CHECK(lru.lookup(make_key(0u), out, kPhysicalRowBytes), "touch A");
        CHECK(std::memcmp(out, payload[0], kPhysicalRowBytes) == 0, "A exact bytes");

        // Insert E(4) -> must evict B(1)! MRU [E, A, D, C] LRU
        CHECK(lru.insert(make_key(4u), payload[4], kPhysicalRowBytes, &evicted), "insert E");
        CHECK(evicted && lru.eviction_count() == 1u, "E evicts 1 entry");
        CHECK(!lru.contains(make_key(1u)), "B must be evicted");
        CHECK(lru.contains(make_key(0u)) && lru.contains(make_key(2u)) &&
              lru.contains(make_key(3u)) && lru.contains(make_key(4u)), "A,C,D,E remain resident");

        // Touch C(2) -> MRU [C, E, A, D] LRU
        CHECK(lru.lookup(make_key(2u), out, kPhysicalRowBytes), "touch C");

        // Insert F(5) -> must evict D(3)! MRU [F, C, E, A] LRU
        CHECK(lru.insert(make_key(5u), payload[5], kPhysicalRowBytes, &evicted), "insert F");
        CHECK(evicted && lru.eviction_count() == 2u, "F evicts 1 entry");
        CHECK(!lru.contains(make_key(3u)), "D must be evicted");

        // Updating existing key E(4) must NOT trigger eviction
        CHECK(lru.insert(make_key(4u), payload[4], kPhysicalRowBytes, &evicted), "re-insert E");
        CHECK(!evicted && lru.eviction_count() == 2u, "updating existing key causes 0 evictions");

        // Checkpoint generation isolation: same (layer, table, hash) with ckpt_gen = 11 must MISS
        const EngramKey diff_ckpt{1u, 2u, 11u, 0u};
        CHECK(!lru.lookup(diff_ckpt, out, kPhysicalRowBytes), "different checkpoint_gen must not alias");
    }

    // 5. Capacity == 1 edge case
    {
        SessionEngramReplayCache lru1;
        CHECK(lru1.init(kPhysicalRowBytes, 64u * 1024u, true, 1u), "init LRU capacity 1");
        uint8_t a[kPhysicalRowBytes], b[kPhysicalRowBytes], out[kPhysicalRowBytes];
        fill_deterministic_row(1u, a, kPhysicalRowBytes);
        fill_deterministic_row(2u, b, kPhysicalRowBytes);
        CHECK(lru1.insert(EngramKey{1u, 0u, 0u, 1u}, a, kPhysicalRowBytes), "cap=1 insert A");
        CHECK(lru1.lookup(EngramKey{1u, 0u, 0u, 1u}, out, kPhysicalRowBytes), "cap=1 hit A");
        CHECK(std::memcmp(out, a, kPhysicalRowBytes) == 0, "cap=1 A exact");
        bool ev = false;
        CHECK(lru1.insert(EngramKey{1u, 0u, 0u, 2u}, b, kPhysicalRowBytes, &ev), "cap=1 insert B");
        CHECK(ev && !lru1.contains(EngramKey{1u, 0u, 0u, 1u}) && lru1.contains(EngramKey{1u, 0u, 0u, 2u}),
              "cap=1 B evicts A cleanly");
    }

    std::printf(
        "[PASS] test_memory_budget_hard_cap_and_lru_eviction (448 MiB default cap verified, "
        "64KiB+64KiB hard cap enforced under 10x overload, exact LRU eviction & ckpt isolation passed)\n");
}

// ============================================================================
// Test 6: Corrupted Integrity Tag Rejection & Clean NVMe Recovery
// ============================================================================
void test_corrupted_tag_rejection_and_recovery() {
    using namespace ds41::engram;

    constexpr uint64_t kRows = 64u;
    std::vector<uint8_t> shard(kRows * kPhysicalRowBytes);
    for (uint64_t r = 0u; r < kRows; ++r) {
        fill_deterministic_row(r + 7777u, shard.data() + r * kPhysicalRowBytes, kPhysicalRowBytes);
    }
    const std::string path = create_temp_file_from_buffer("corrupt", shard);
    CHECK(!path.empty(), "create temp shard for corruption test");

    RawUringEngramReader reader;
    ReaderOptions ropts;
    ropts.use_o_direct = false;
    CHECK(reader.open(path, ropts), "open shard for corruption test");

    HotCacheConfig cfg;
    cfg.entry_bytes           = kPhysicalRowBytes;
    cfg.tier1_budget_bytes    = 64u * 1024u;
    cfg.tier2_budget_bytes    = 64u * 1024u;
    cfg.combined_budget_bytes = 128u * 1024u;
    cfg.verify_integrity      = true;

    EngramHotCache cache;
    CHECK(cache.init(cfg), "init cache for corruption test");

    // Put row 0 in Tier 1, row 10 in Tier 2
    const EngramKey k_t1{1u, 2u, 1u, 0u};
    const EngramKey k_t2{14u, 3u, 1u, 10u};
    std::vector<StaticZipfHotTable::EntryInput> t1_in = {{k_t1, shard.data() + 0u * kPhysicalRowBytes}};
    CHECK(cache.build_tier1(t1_in), "build Tier 1 with row 0");
    CHECK(cache.tier2().insert(k_t2, shard.data() + 10u * kPhysicalRowBytes, kPhysicalRowBytes),
          "insert row 10 into Tier 2");

    // Inject 1-bit silent corruption into BOTH Tier 1 (byte 137) and Tier 2 (byte 260, in UE8M0 scale!)
    CHECK(cache.tier1().inject_bitflip_for_test(k_t1, 137u, 0x04u), "inject bitflip in Tier 1");
    CHECK(cache.tier2().inject_bitflip_for_test(k_t2, 260u, 0x80u), "inject bitflip in Tier 2");

    uint8_t out_t1[kPhysicalRowBytes]{};
    uint8_t out_t2[kPhysicalRowBytes]{};
    EngramLookup lookups[2] = {
        {k_t1,  0u * kPhysicalRowBytes, out_t1, static_cast<uint32_t>(kPhysicalRowBytes), 0u},
        {k_t2, 10u * kPhysicalRowBytes, out_t2, static_cast<uint32_t>(kPhysicalRowBytes), 1u}
    };

    ResolveBatchResult res;
    CHECK(cache.resolve_and_fetch_batch(lookups, 2u, reader, res), "resolve_and_fetch_batch with corrupt entries");

    // Both MUST be rejected by integrity guard, routed to NVMe misses, and recovered bit-identically!
    CHECK(res.integrity_rejections == 2u, "both corrupted entries must be rejected");
    CHECK(res.nvme_misses == 2u, "both corrupted entries must fall back to NVMe");
    CHECK(res.tier1_hits == 0u && res.tier2_hits == 0u, "corrupted entries must NEVER register as hits");
    CHECK(std::memcmp(out_t1, shard.data() + 0u * kPhysicalRowBytes, kPhysicalRowBytes) == 0,
          "Tier 1 corrupted row recovered 0-ULP bit-identically from NVMe");
    CHECK(std::memcmp(out_t2, shard.data() + 10u * kPhysicalRowBytes, kPhysicalRowBytes) == 0,
          "Tier 2 corrupted row recovered 0-ULP bit-identically from NVMe");

    // Verify Tier 2 auto-repaired row 10: next lookup of row 10 hits Tier 2 cleanly with 0 rejections!
    std::memset(out_t2, 0, sizeof(out_t2));
    CHECK(cache.resolve_batch(&lookups[1], 1u, res), "re-lookup repaired Tier 2 row");
    CHECK(res.tier2_hits == 1u && res.nvme_misses == 0u && res.integrity_rejections == 0u,
          "repaired Tier 2 row must hit cleanly");
    CHECK(std::memcmp(out_t2, shard.data() + 10u * kPhysicalRowBytes, kPhysicalRowBytes) == 0,
          "repaired Tier 2 row returns exact uncorrupted bytes");

    // Verify corrupted Tier 1 row was also hot-patched into Tier 2 fallback!
    std::memset(out_t1, 0, sizeof(out_t1));
    CHECK(cache.resolve_batch(&lookups[0], 1u, res), "re-lookup hot-patched Tier 1 row");
    CHECK(res.tier1_hits == 0u && res.tier2_hits == 1u && res.nvme_misses == 0u && res.integrity_rejections == 1u,
          "corrupted Tier 1 entry is still rejected in T1 but cleanly served by auto-healed T2 fallback");
    CHECK(std::memcmp(out_t1, shard.data() + 0u * kPhysicalRowBytes, kPhysicalRowBytes) == 0,
          "hot-patched T2 fallback returns exact uncorrupted bytes");

    reader.close();
    ::unlink(path.c_str());

    std::printf(
        "[PASS] test_corrupted_tag_rejection_and_recovery (T1+T2 1-bit flips detected & rejected, "
        "0-ULP clean NVMe recovery & Tier-2 auto-repair verified)\n");
}

// ============================================================================
// Test 7: Pass 9D 4 GiB / 8 GiB Capacity Math (64-bit, zero 32-bit overflow)
//         + /proc/meminfo MemAvailable Safety Clamping
// ============================================================================
void test_4gib_capacity_math_and_meminfo_clamp() {
    using namespace ds41::engram;

    // 4 GiB budget math (no 32-bit overflow!)
    const size_t budget_4g = 4096ull * 1024ull * 1024ull;
    const size_t cap_4g = SessionEngramReplayCache::max_capacity_for_budget(budget_4g, kPhysicalRowBytes);
    const size_t req_4g = SessionEngramReplayCache::required_bytes_for_capacity(cap_4g, kPhysicalRowBytes);
    CHECK(cap_4g > 13000000u && cap_4g < 15000000u, "4 GiB Tier-2 capacity must be ~13.9M rows");
    CHECK(req_4g <= budget_4g, "4 GiB required bytes must fit strictly within 4 GiB budget");
    CHECK(SessionEngramReplayCache::required_bytes_for_capacity(cap_4g + 1u, kPhysicalRowBytes) > budget_4g,
          "4 GiB capacity must be tight max within budget");

    // 8 GiB budget math (payload > 4 GiB -> verifies 64-bit size_t math!)
    const size_t budget_8g = 8192ull * 1024ull * 1024ull;
    const size_t cap_8g = SessionEngramReplayCache::max_capacity_for_budget(budget_8g, kPhysicalRowBytes);
    const size_t req_8g = SessionEngramReplayCache::required_bytes_for_capacity(cap_8g, kPhysicalRowBytes);
    CHECK(cap_8g > 27000000u && cap_8g < 30000000u, "8 GiB Tier-2 capacity must be ~27.8M rows");
    CHECK(cap_8g * kPhysicalRowBytes > (4096ull * 1024ull * 1024ull), "8 GiB payload slab exceeds 32-bit range cleanly");
    CHECK(req_8g <= budget_8g, "8 GiB required bytes must fit strictly within 8 GiB budget");

    // MemAvailable clamping rules
    CHECK(clamp_engram_cache_mib(0u, 35000u, true) == 0u, "0 MiB stays disabled");
    CHECK(clamp_engram_cache_mib(kDefaultEngineCacheMiB, 35000u, true) == 4096u,
          "35 GiB MemAvailable allows full 4096 MiB default");
    CHECK(clamp_engram_cache_mib(kDefaultEngineCacheMiB, 24000u, true) == ((24000u - 16384u) / 4u),
          "24 GiB MemAvailable clamps cleanly to (24000-16384)/4 = 1904 MiB");
    CHECK(clamp_engram_cache_mib(kDefaultEngineCacheMiB, 16000u, true) == 256u,
          "16 GiB MemAvailable clamps cleanly to 256 MiB safe minimum");
    CHECK(clamp_engram_cache_mib(128u, 16000u, true) == 128u,
          "explicit small request 128 MiB is preserved");
    CHECK(clamp_engram_cache_mib(4096u, 0u, false) == 4096u,
          "when MemAvailable unavailable, requested MiB is preserved up to kMaxEngineCacheMiB");

    std::printf(
        "[PASS] test_4gib_capacity_math_and_meminfo_clamp (4GiB=%zu rows/%.2f MiB, 8GiB=%zu rows/%.2f MiB, MemAvailable clamp exact)\n",
        cap_4g, static_cast<double>(req_4g) / (1024.0 * 1024.0),
        cap_8g, static_cast<double>(req_8g) / (1024.0 * 1024.0));
}

using namespace ds41::engram;

// ---- commit_misses_lanes(): a batch of a prefill goes into the 4-way cache on several threads ----

struct LaneBatch { // rows of one layer; every id may come up several times
    std::vector<uint8_t>                        bytes;
    std::vector<EngramMiss> misses;
};

EngramKey lane_key(uint16_t layer, uint64_t id) { return EngramKey{layer, 0u, 1u, id}; }

LaneBatch make_lane_batch(uint16_t layer, uint64_t seed, size_t n, uint64_t ids) {
    LaneBatch b;
    DetRng    rng(seed);
    b.bytes.resize(n * kPhysicalRowBytes);
    b.misses.resize(n);
    for (size_t i = 0u; i < n; ++i) {
        const uint64_t id = rng.next_u64() % ids;
        uint8_t* const p  = b.bytes.data() + i * kPhysicalRowBytes;
        fill_deterministic_row(id, p, kPhysicalRowBytes);
        b.misses[i].key      = lane_key(layer, id);
        b.misses[i].dst_buf  = i % 97u == 5u ? nullptr : p; // nothing was read for it
        b.misses[i].byte_len = static_cast<uint32_t>(kPhysicalRowBytes);
    }
    return b;
}

HotCacheConfig lane_cache_config(size_t budget) {
    HotCacheConfig cfg{};
    cfg.tier1_budget_bytes    = 0u;
    cfg.tier2_budget_bytes    = budget;
    cfg.combined_budget_bytes = budget;
    cfg.verify_integrity      = false;
    cfg.use_rowcache_4way     = true;
    return cfg;
}

// Every row that the cache has, and its bytes. Asks each id once, so two equal caches stay equal.
std::vector<uint8_t> lane_cache_content(EngramHotCache& c, uint16_t layer, uint64_t ids, bool& exact) {
    std::vector<uint8_t> has(ids), row(kPhysicalRowBytes), want(kPhysicalRowBytes);
    for (uint64_t id = 0u; id < ids; ++id) {
        EngramLookup l{lane_key(layer, id), 0u, row.data(), static_cast<uint32_t>(kPhysicalRowBytes), 0u};
        ResolveBatchResult r;
        if (!c.resolve_batch(&l, 1u, r)) exact = false;
        has[id] = r.misses.empty() ? 1u : 0u;
        if (has[id]) {
            fill_deterministic_row(id, want.data(), kPhysicalRowBytes);
            exact = exact && row == want;
        }
    }
    return has;
}

void test_seen_rows() {
    SeenRows seen;
    DetRng rng(7u);
    bool   ok = true;
    for (const size_t n : {1u, 100u, 5000u, 300u}) for (const size_t lanes : {1u, 8u}) {
        seen.begin(n);
        std::unordered_set<uint64_t> want;
        for (size_t i = 0u; i < n; ++i) {
            const uint64_t id = rng.next_u64() % (n * 2u / 3u + 1u);
            const bool first = want.insert(id).second;
            ok = ok && seen.first(id, static_cast<size_t>(id) & (lanes - 1u), lanes) == first;
        }
    }
    CHECK(ok, "SeenRows says true once per row and batch");
    seen.begin(1u); // 256 places, 32 per lane: a full lane says true and does not hang
    size_t yes = 0u;
    for (uint64_t id = 0u; id < 100u; ++id) yes += seen.first(id, 3u, 8u) ? 1u : 0u;
    CHECK(yes == 100u && !seen.first(0u, 3u, 8u) && seen.first(1000u, 4u, 8u), "a full lane of SeenRows");
}

void test_commit_lanes_same_for_any_threads() {
    ds41::HostWorkerPool eight(8), three(3);
    const auto in_order = [](size_t n, size_t, auto&& fn) { fn(size_t{0}, n); };
    const auto reversed = [](size_t n, size_t, auto&& fn) { for (size_t i = n; i-- > 0u;) fn(i, i + 1u); };
    const auto by_eight = [&](size_t n, size_t min, auto&& fn) { eight.parallel_for(n, min, fn); };
    const auto by_three = [&](size_t n, size_t min, auto&& fn) { three.parallel_for(n, min, fn); };
    constexpr size_t kCaches = 4u;
    for (const size_t budget : {size_t{2} << 20, size_t{64} << 20}) { // many rows compete for a set; nearly all of them fit
        std::array<EngramHotCache, kCaches>              caches;
        std::array<EngramHotCache::CommitLanes, kCaches> lanes;
        for (auto& c : caches) CHECK(c.init(lane_cache_config(budget)) && c.using_rowcache_4way(), "4-way cache");
        constexpr uint64_t kIds = 30000u;
        std::unordered_set<uint64_t> read;
        for (uint64_t round = 0u; round < 8u; ++round) {
            const LaneBatch b = make_lane_batch(14u, 100u + round, 20000u, round % 2u ? kIds / 6u : kIds);
            CHECK(caches[0].commit_misses_lanes(b.misses, lanes[0], in_order) && caches[1].commit_misses_lanes(b.misses, lanes[1], reversed) &&
                  caches[2].commit_misses_lanes(b.misses, lanes[2], by_eight) && caches[3].commit_misses_lanes(b.misses, lanes[3], by_three), "lanes");
            std::unordered_set<uint64_t> batch;
            for (const auto& m : b.misses) if (batch.insert(m.key.ngram_hash).second && m.dst_buf) read.insert(m.key.ngram_hash);
            std::array<std::vector<uint8_t>, kCaches> has;
            bool exact = true;
            for (size_t i = 0u; i < kCaches; ++i) has[i] = lane_cache_content(caches[i], 14u, kIds, exact);
            CHECK(exact, "every row has its own bytes");
            CHECK(has[1] == has[0] && has[2] == has[0] && has[3] == has[0], "the same rows for any number of threads in any order");
            if (budget > (size_t{32} << 20)) { // more than four rows of one set are rare then
                size_t there = 0u, wrong = 0u;
                for (uint64_t id = 0u; id < kIds; ++id) if (has[0][id]) ++(read.count(id) ? there : wrong);
                CHECK(wrong == 0u && there * 100u > read.size() * 99u && there <= read.size(), "with room, the rows that were read are there and no others");
            }
        }
        const auto want = caches[0].rowcache_4way().stats();
        for (const auto& c : caches) {
            const auto s = c.rowcache_4way().stats();
            CHECK(s.inserts == want.inserts && s.evictions == want.evictions && s.cms_rejections == want.cms_rejections &&
                  s.cms_halvings == want.cms_halvings, "the same counts");
        }
        if (budget < (size_t{32} << 20)) CHECK(want.evictions > 0u && want.cms_rejections > 0u && want.cms_halvings > 0u, "the small cache was full and halved its counters");
    }
    HotCacheConfig cfg = lane_cache_config(size_t{4} << 20);
    cfg.use_rowcache_4way = false;
    EngramHotCache lru;
    EngramHotCache::CommitLanes l;
    CHECK(lru.init(cfg) && !lru.commit_misses_lanes(make_lane_batch(1u, 1u, 100u, 50u).misses, l, in_order), "no lanes without the 4-way cache");
    std::printf("[PASS] test_commit_lanes_same_for_any_threads\n");
}

// Every allocation of a commit fails once. The cache keeps what it had, and the next batch works with the same lists.
void test_commit_lanes_without_memory() {
    const auto in_order = [](size_t n, size_t, auto&& fn) { fn(size_t{0}, n); };
    constexpr uint64_t kIds = 60000u;
    const LaneBatch small = make_lane_batch(14u, 1u, 3000u, kIds), large = make_lane_batch(14u, 2u, 80000u, kIds);
    int failed = 0;
    for (long k = 0; k < 40; ++k) {
        EngramHotCache cache, same;
        EngramHotCache::CommitLanes lanes, fresh;
        CHECK(cache.init(lane_cache_config(size_t{4} << 20)) && same.init(lane_cache_config(size_t{4} << 20)), "init");
        CHECK(cache.commit_misses_lanes(small.misses, lanes, in_order) && same.commit_misses_lanes(small.misses, fresh, in_order), "small batch");
        bool thrown = false;
        g_fail_large_alloc = k;
        try {
            (void)cache.commit_misses_lanes(large.misses, lanes, in_order);
        } catch (const std::bad_alloc&) {
            thrown = true;
        }
        g_fail_large_alloc = -1;
        if (!thrown) break; // no allocation is left that could fail
        ++failed;
        bool exact = true;
        CHECK(lane_cache_content(cache, 14u, kIds, exact) == lane_cache_content(same, 14u, kIds, exact) && exact, "the cache is as before");
        CHECK(cache.commit_misses_lanes(large.misses, lanes, in_order) && same.commit_misses_lanes(large.misses, fresh, in_order), "large batch");
        CHECK(lane_cache_content(cache, 14u, kIds, exact) == lane_cache_content(same, 14u, kIds, exact) && exact, "the lists still work");
    }
    CHECK(failed == 10, "two arrays of the table and eight lists were tried");
    std::printf("[PASS] test_commit_lanes_without_memory (%d allocations failed)\n", failed);
}

// Both layers commit at once while other threads look the same rows up, as decode steps do. Run it under -fsanitize=thread.
void test_commit_lanes_beside_lookups() {
    EngramHotCache cache;
    CHECK(cache.init(lane_cache_config(size_t{4} << 20)), "init");
    constexpr uint64_t kIds = 20000u;
    std::atomic<bool>     stop{false}, exact{true};
    std::atomic<uint64_t> hits{0u};
    std::vector<std::thread> threads;
    for (int t = 0; t < 3; ++t) threads.emplace_back([&, t] {
        DetRng rng(900u + static_cast<uint64_t>(t));
        std::vector<uint8_t> rows(64u * kPhysicalRowBytes), want(kPhysicalRowBytes);
        std::vector<EngramLookup> q(64u);
        ResolveBatchResult r;
        while (!stop.load()) {
            std::vector<uint8_t> miss(64u, 0u);
            for (uint32_t i = 0u; i < 64u; ++i) q[i] = {lane_key(rng.next_u64() & 1u ? 1u : 14u, rng.next_u64() % kIds), 0u, rows.data() + i * kPhysicalRowBytes, static_cast<uint32_t>(kPhysicalRowBytes), i};
            if (!cache.resolve_batch(q.data(), 64u, r)) exact = false;
            for (const auto& m : r.misses) miss[m.lookup_index] = 1u;
            for (uint32_t i = 0u; i < 64u; ++i) if (!miss[i]) {
                fill_deterministic_row(q[i].key.ngram_hash, want.data(), kPhysicalRowBytes);
                if (std::memcmp(want.data(), q[i].dst_buf, kPhysicalRowBytes) != 0) exact = false;
                hits.fetch_add(1u);
            }
        }
    });
    std::vector<std::thread> layers;
    for (const uint16_t layer : {uint16_t{1}, uint16_t{14}}) layers.emplace_back([&, layer] {
        ds41::HostWorkerPool pool(8);
        EngramHotCache::CommitLanes lanes;
        for (uint64_t round = 0u; round < 12u; ++round) {
            const LaneBatch b = make_lane_batch(layer, 50u * layer + round, 20000u, kIds);
            if (!cache.commit_misses_lanes(b.misses, lanes, [&](size_t n, size_t min, auto&& fn) { pool.parallel_for(n, min, fn); })) exact = false;
        }
    });
    for (auto& t : layers) t.join();
    stop = true;
    for (auto& t : threads) t.join();
    CHECK(exact.load() && hits.load() > 0u, "look-ups beside the commit of both layers get exact rows");
    std::printf("[PASS] test_commit_lanes_beside_lookups (%llu hits)\n", static_cast<unsigned long long>(hits.load()));
}

} // namespace

int main() {
    test_physical_accounting_and_packing();
    test_zero_ulp_bit_exactness();
    test_zipf_c1_c16_hit_rate();
    test_agentic_50k_file_20line_edit_replay();
    test_memory_budget_hard_cap_and_lru_eviction();
    test_corrupted_tag_rejection_and_recovery();
    test_4gib_capacity_math_and_meminfo_clamp();
    test_seen_rows();
    test_commit_lanes_same_for_any_threads();
    test_commit_lanes_without_memory();
    test_commit_lanes_beside_lookups();

    if (g_failures == 0) {
        std::printf("ALL ENGRAM HOT CACHE TESTS PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "ENGRAM HOT CACHE TESTS FAILED (%d failures)\n", g_failures);
    return 1;
}
