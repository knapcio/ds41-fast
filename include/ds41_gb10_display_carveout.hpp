#pragma once

// ============================================================================
// include/ds41_gb10_display_carveout.hpp — GB10 RM Display Scanout Carve-Out
//   Reclamation (`+1,968 MiB` Physical LPDDR5X Outside Linux MemTotal)
//
// Attribution / Credit:
//   Technique originated by Christopher Owen (`spark-ds41f`
//   `display_carveout.py`, Apache-2.0). Adapted cleanly to fail-closed C++17
//   with selectable `GPU_CACHEABLE_NO` and deterministic host mock backend.
//
// Mechanism on NVIDIA GB10 (DGX Spark, headless `multi-user.target`):
//   1. Firmware reserves `2,032 MiB` of physical LPDDR5X for `DISPLAY_FRM`
//      outside Linux's `121.60 GiB` usable RAM; `64 MiB` stays for `/dev/fb0`,
//      leaving `1,968 MiB` reclaimable in 2 MiB hugepages.
//   2. Open `/dev/nvidiactl`, invoke `NV_ESC_RM_ALLOC` (`NV01_MEMORY_SYSTEM` /
//      `NVOS32_ATTR2_ISO_YES | NVOS32_ATTR2_PAGE_SIZE_HUGE_2MB`, optional
//      `NVOS32_ATTR2_GPU_CACHEABLE_NO` for single-pass decode weights such as
//      DSpark routed slabs), export to POSIX FD, import via dynamically loaded
//      `libcuda.so.1` CUDA Driver VMM (`cuMemImportFromShareableHandle`,
//      `cuMemAddressReserve`, `cuMemMap`, `cuMemSetAccess`), then close FDs.
//   3. Strict fail-closed fallback: if `DS41_GB10_DISPLAY_CARVEOUT=0` or the
//      carve-out / `/dev/nvidiactl` / `libcuda.so.1` is unavailable, returns
//      `0` bytes cleanly without crashing or failing boot!
// ============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace ds41::gb10_carveout {

inline constexpr uint64_t kMiB                      = 1024ULL * 1024ULL;
inline constexpr uint64_t kTotalFirmwareCarveoutMiB = 2032ULL;
inline constexpr uint64_t kFb0SafetyReserveMiB      = 64ULL;
inline constexpr uint64_t kDefaultCarveoutMiB       = kTotalFirmwareCarveoutMiB - kFb0SafetyReserveMiB; // 1968 MiB
inline constexpr uint64_t kCarveoutGranuleBytes     = 2ULL * kMiB;   // 2 MiB NVOS32 hugepage / VMM granule
inline constexpr uint64_t kCarveoutDefaultSubAlign  = 65536ULL;      // 64 KiB TMA / pack alignment

enum class CarveoutCachePolicy : uint8_t {
    // Default GPU L2 cacheable (recommended for reused lm_head / embed_tokens).
    GpuCacheableYes = 0u,
    // NVOS32_ATTR2_GPU_CACHEABLE_NO (prevents L2 pollution for single-pass DSpark slabs).
    GpuCacheableNo  = 1u,
};

struct DisplayCarveoutConfig {
    uint64_t            requested_bytes = kDefaultCarveoutMiB * kMiB;
    CarveoutCachePolicy cache_policy    = CarveoutCachePolicy::GpuCacheableYes;
    int                 cuda_device     = 0;
    bool                allow_partial   = true; // Step down in 2 MiB granules if full size unavailable
};

struct DisplayCarveoutRegion {
    void*               device_ptr    = nullptr;
    uint64_t            size_bytes    = 0ULL;
    uint64_t            va_base       = 0ULL;
    uint64_t            vmm_handle    = 0ULL;
    CarveoutCachePolicy cache_policy  = CarveoutCachePolicy::GpuCacheableYes;
    int                 cuda_device   = 0;
    bool                is_mock       = false;

    bool valid() const noexcept { return device_ptr != nullptr && size_bytes > 0ULL; }
};

struct DisplayCarveoutSlice {
    void*               ptr          = nullptr;
    uint64_t            offset_bytes = 0ULL;
    uint64_t            size_bytes   = 0ULL;
    CarveoutCachePolicy cache_policy = CarveoutCachePolicy::GpuCacheableYes;
    bool                is_mock      = false;

    bool valid() const noexcept { return ptr != nullptr && size_bytes > 0ULL; }
};

constexpr uint64_t align_down_granule(uint64_t bytes) noexcept {
    return (bytes / kCarveoutGranuleBytes) * kCarveoutGranuleBytes;
}

constexpr uint64_t align_up_pow2(uint64_t v, uint64_t align) noexcept {
    if (align <= 1ULL || (align & (align - 1ULL)) != 0ULL) return v;
    if (v > UINT64_MAX - (align - 1ULL)) return 0ULL;
    return (v + (align - 1ULL)) & ~(align - 1ULL);
}

// Resolves DS41_GB10_DISPLAY_CARVEOUT env override.
// Default: enabled (true) on Linux aarch64 (GB10 probe still fails closed to 0 bytes safely);
// explicit "0" / "false" / "off" / "no" disables unconditionally.
inline bool resolve_carveout_enabled(const char* env_override) noexcept {
    if (!env_override || env_override[0] == '\0') {
#if defined(__linux__)
        return true;
#else
        return false;
#endif
    }
    if (std::strcmp(env_override, "0") == 0 ||
        std::strcmp(env_override, "false") == 0 ||
        std::strcmp(env_override, "FALSE") == 0 ||
        std::strcmp(env_override, "off") == 0 ||
        std::strcmp(env_override, "OFF") == 0 ||
        std::strcmp(env_override, "no") == 0 ||
        std::strcmp(env_override, "NO") == 0) {
        return false;
    }
    return true;
}

inline bool env_carveout_enabled() noexcept {
    return resolve_carveout_enabled(std::getenv("DS41_GB10_DISPLAY_CARVEOUT"));
}

inline uint64_t resolve_carveout_mib(const char* env_override, uint64_t default_mib = kDefaultCarveoutMiB) noexcept {
    uint64_t mib = default_mib;
    if (env_override && env_override[0] != '\0') {
        char* end = nullptr;
        unsigned long long parsed = std::strtoull(env_override, &end, 10);
        if (end != env_override && (!end || *end == '\0')) {
            mib = static_cast<uint64_t>(parsed);
        }
    }
    if (mib > kDefaultCarveoutMiB) mib = kDefaultCarveoutMiB;
    // Enforce exact 2 MiB granule multiple.
    return (mib / 2ULL) * 2ULL;
}

inline uint64_t env_carveout_mib() noexcept {
    return resolve_carveout_mib(std::getenv("DS41_GB10_DISPLAY_CARVEOUT_MIB"));
}

// Abstract backend enabling deterministic unit testing without /dev/nvidiactl or CUDA.
class DisplayCarveoutBackend {
public:
    virtual ~DisplayCarveoutBackend() = default;

    virtual bool is_available() const noexcept = 0;

    // Allocates a 2 MiB-granule-aligned carve-out region.
    // On failure or unavailability, MUST leave `out_region` invalid (`size_bytes == 0`),
    // record a concise diagnostic in `reason_out`, and return false (never throw/crash).
    virtual bool allocate_region(
        const DisplayCarveoutConfig& cfg,
        DisplayCarveoutRegion& out_region,
        std::string* reason_out
    ) noexcept = 0;

    virtual void free_region(DisplayCarveoutRegion& region) noexcept = 0;

    virtual bool copy_htod(
        const DisplayCarveoutRegion& region,
        uint64_t dst_offset,
        const void* src_host,
        size_t nbytes
    ) noexcept = 0;

    virtual bool copy_dtoh(
        void* dst_host,
        const DisplayCarveoutRegion& region,
        uint64_t src_offset,
        size_t nbytes
    ) noexcept = 0;
};

// Fault injection knobs for deterministic host mock testing.
struct MockCarveoutOptions {
    uint64_t total_capacity_bytes = 32ULL * kMiB;
    bool     simulate_unavailable = false;
    bool     fail_rm_alloc        = false;
    bool     fail_vmm_import      = false;
    bool     fail_vmm_map         = false;
    bool     fail_set_access      = false;
};

// Deterministic host mock backend backed by 2 MiB-aligned host allocations.
class MockDisplayCarveoutBackend final : public DisplayCarveoutBackend {
public:
    explicit MockDisplayCarveoutBackend(MockCarveoutOptions opts = {}) noexcept;
    ~MockDisplayCarveoutBackend() override;

    MockDisplayCarveoutBackend(const MockDisplayCarveoutBackend&) = delete;
    MockDisplayCarveoutBackend& operator=(const MockDisplayCarveoutBackend&) = delete;

    bool is_available() const noexcept override;
    bool allocate_region(
        const DisplayCarveoutConfig& cfg,
        DisplayCarveoutRegion& out_region,
        std::string* reason_out
    ) noexcept override;
    void free_region(DisplayCarveoutRegion& region) noexcept override;
    bool copy_htod(
        const DisplayCarveoutRegion& region,
        uint64_t dst_offset,
        const void* src_host,
        size_t nbytes
    ) noexcept override;
    bool copy_dtoh(
        void* dst_host,
        const DisplayCarveoutRegion& region,
        uint64_t src_offset,
        size_t nbytes
    ) noexcept override;

    uint64_t active_bytes() const noexcept { return active_bytes_; }
    uint32_t active_region_count() const noexcept { return active_regions_; }
    uint32_t alloc_calls() const noexcept { return alloc_calls_; }
    uint32_t free_calls() const noexcept { return free_calls_; }
    uint32_t cacheable_no_allocs() const noexcept { return cacheable_no_allocs_; }

private:
    struct LiveAlloc {
        void*    ptr        = nullptr;
        uint64_t size_bytes = 0ULL;
        uint64_t handle     = 0ULL;
    };

    MockCarveoutOptions    opts_{};
    uint64_t               active_bytes_        = 0ULL;
    uint32_t               active_regions_      = 0u;
    uint32_t               alloc_calls_         = 0u;
    uint32_t               free_calls_          = 0u;
    uint32_t               cacheable_no_allocs_ = 0u;
    uint64_t               next_handle_         = 1ULL;
    std::vector<LiveAlloc> live_;
};

// Creates the production Linux GB10 `/dev/nvidiactl` RM + `libcuda.so.1` VMM backend
// (fails closed cleanly on non-Linux hosts or systems without GB10 display carve-out).
std::unique_ptr<DisplayCarveoutBackend> create_linux_gb10_carveout_backend();

// High-level fail-closed Display Carve-Out pool with bump sub-allocation and optional
// split cacheable (`lm_head`/`embed`) + `GPU_CACHEABLE_NO` (`DSpark`) regions.
class Gb10DisplayCarveoutPool {
public:
    Gb10DisplayCarveoutPool() = default;
    explicit Gb10DisplayCarveoutPool(std::unique_ptr<DisplayCarveoutBackend> backend) noexcept;
    ~Gb10DisplayCarveoutPool();

    Gb10DisplayCarveoutPool(const Gb10DisplayCarveoutPool&) = delete;
    Gb10DisplayCarveoutPool& operator=(const Gb10DisplayCarveoutPool&) = delete;

    // Initializes carve-out pool.
    // Returns true if > 0 bytes were acquired; returns false with `total_bytes() == 0`
    // gracefully on disabled env or unavailable hardware (never crashes or aborts boot!).
    bool init(
        uint64_t cacheable_bytes,
        uint64_t uncacheable_bytes = 0ULL,
        int cuda_device = 0,
        bool allow_partial = true,
        const char* env_override = nullptr
    ) noexcept;

    void release() noexcept;
    void detach_for_quarantine() noexcept;

    // Sub-allocates `size_bytes` aligned to `alignment` (power of 2, default 64 KiB)
    // from the matching cacheability region. Returns false if insufficient capacity.
    bool suballocate(
        uint64_t size_bytes,
        CarveoutCachePolicy policy,
        DisplayCarveoutSlice& out_slice,
        uint64_t alignment = kCarveoutDefaultSubAlign
    ) noexcept;

    bool write_slice(const DisplayCarveoutSlice& slice, const void* src_host, size_t nbytes) noexcept;
    bool read_slice(void* dst_host, const DisplayCarveoutSlice& slice, size_t nbytes) noexcept;

    uint64_t total_bytes() const noexcept { return cacheable_.size_bytes + uncacheable_.size_bytes; }
    uint64_t cacheable_total_bytes() const noexcept { return cacheable_.size_bytes; }
    uint64_t uncacheable_total_bytes() const noexcept { return uncacheable_.size_bytes; }
    uint64_t cacheable_used_bytes() const noexcept { return cacheable_cursor_; }
    uint64_t uncacheable_used_bytes() const noexcept { return uncacheable_cursor_; }
    uint64_t used_bytes() const noexcept { return cacheable_cursor_ + uncacheable_cursor_; }
    uint64_t remaining_bytes() const noexcept { return total_bytes() - used_bytes(); }
    bool     active() const noexcept { return total_bytes() > 0ULL; }
    const std::string& status_reason() const noexcept { return status_reason_; }

private:
    std::unique_ptr<DisplayCarveoutBackend> backend_;
    DisplayCarveoutRegion                   cacheable_{};
    DisplayCarveoutRegion                   uncacheable_{};
    uint64_t                                cacheable_cursor_   = 0ULL;
    uint64_t                                uncacheable_cursor_ = 0ULL;
    std::string                             status_reason_      = "uninitialized";
};

// Lightweight link-optional runtime hook so `pack_vmm_loader.cpp` and `20_weights.cuh`
// can probe/allocate carve-out memory when `gb10_display_carveout.o` is linked, while
// standalone host tests that do not link `gb10_display_carveout.o` keep 0 link errors.
struct CarveoutRuntimeOps {
    bool (*try_alloc_slab)(
        uint64_t bytes,
        CarveoutCachePolicy policy,
        int cuda_device,
        DisplayCarveoutRegion& out_region
    ) noexcept = nullptr;
    void (*free_slab)(DisplayCarveoutRegion& region) noexcept = nullptr;
    bool (*copy_htod)(
        const DisplayCarveoutRegion& region,
        uint64_t dst_offset,
        const void* src_host,
        size_t nbytes
    ) noexcept = nullptr;
};

inline std::atomic<const CarveoutRuntimeOps*>& runtime_ops_slot() noexcept {
    static std::atomic<const CarveoutRuntimeOps*> ops{nullptr};
    return ops;
}

inline void register_runtime_ops(const CarveoutRuntimeOps* ops) noexcept {
    runtime_ops_slot().store(ops, std::memory_order_release);
}

inline const CarveoutRuntimeOps* get_runtime_ops() noexcept {
    return runtime_ops_slot().load(std::memory_order_acquire);
}

} // namespace ds41::gb10_carveout
