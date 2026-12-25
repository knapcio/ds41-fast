#pragma once

// ============================================================================
// include/ds41_vision_nvme_offload.hpp — On-Demand NVMe Vision Offload
//   (`DS41VIS1` Contiguous 4 KiB-Aligned Spill File + Pack Slice Reader)
//
// Attribution / Credit:
//   - Christopher Owen (`spark-ds41f` `vision_offload.py`, Apache-2.0):
//     contiguous 4 KiB-aligned NVMe vision offload + fast O_DIRECT reload
//     (`~35 ms`) with `0 MiB` resident on text-only workloads.
//   - MiaAI-Lab (`@JesstLe`, `@NguyenPhan2810`):
//     configurable idle-unload timer (`DS41_VISION_IDLE_UNLOAD_SEC`, default
//     `60 s`) + `malloc_trim(0)` heap reclamation on unload.
//
// Guarantees:
//   - Auto-enabled by default on `W=2` split offload packs (unless explicitly
//     disabled via `DS41_TP2_VISION_OFFLOAD=0`); strictly OFF on `W=3`/`W=4`.
//   - `0 MiB` resident during text-only workloads.
//   - 100% bit-exact (`0-ULP`) Vision weight reconstruction verified via
//     per-file & per-tensor SHA-256 on every reload (fail-closed on mismatch).
//   - RAII `ScopedVisionPin` prevents idle auto-unload while a vision job runs.
// ============================================================================

#include "ds41_nvme_offload_spec.hpp"
#include "ds41_pack.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ds41::vision_offload {

inline constexpr char     kVis1Magic[8]           = {'D','S','4','1','V','I','S','1'};
inline constexpr uint32_t kVis1Version            = 1u;
inline constexpr uint64_t kVis1Align              = 4096ULL; // 4 KiB O_DIRECT alignment
inline constexpr uint32_t kDefaultIdleUnloadSec   = 60u;     // DS41_VISION_IDLE_UNLOAD_SEC
inline constexpr uint64_t kMaxVis1TableBytes      = 16ULL << 20;

inline constexpr uint32_t kVis1FlagReplicated     = 1u << 0;
inline constexpr uint32_t kVis1FlagShardedTp2     = 1u << 1;

// Exact TP=2 vision savings reference constants (MiB/Spark)
inline constexpr uint64_t kVisionReplicatedWeightMiB    = 926ULL; // 925.58 MiB BF16
inline constexpr uint64_t kVisionReplicatedWorkspaceMiB = 215ULL; // ~211-215 MiB workspace
inline constexpr uint64_t kVisionShardedTp2WeightMiB    = 486ULL; // ~463-486 MiB/rank
inline constexpr uint64_t kVisionShardedTp2WorkspaceMiB = 133ULL;

#pragma pack(push, 1)
struct Ds41Vis1Header {
    char     magic[8];
    uint32_t version;
    uint32_t rank;
    uint32_t world_size;
    uint32_t num_tensors;
    uint32_t flags;
    uint32_t reserved0;
    uint64_t table_offset;
    uint64_t data_offset;      // 4 KiB aligned start of contiguous payload
    uint64_t payload_bytes;    // Exact padded payload bytes (4 KiB multiple)
    uint64_t total_file_bytes; // 4 KiB aligned total file length
    uint8_t  payload_sha256[32];
    uint8_t  checkpoint_sha256[32];
};
static_assert(sizeof(Ds41Vis1Header) == 128, "Ds41Vis1Header must be 128 bytes");

struct Ds41Vis1TensorDesc {
    char     name[128];
    uint32_t dtype;
    uint32_t ndim;
    uint64_t shape[4];
    uint64_t rel_offset; // Offset inside payload region (64B aligned)
    uint64_t nbytes;
    uint8_t  sha256[32];
    uint8_t  reserved[8];
};
static_assert(sizeof(Ds41Vis1TensorDesc) == 224, "Ds41Vis1TensorDesc must be 224 bytes");
#pragma pack(pop)

// Policy resolvers for `DS41_TP2_VISION_OFFLOAD` and `DS41_VISION_IDLE_UNLOAD_SEC`.
inline bool resolve_tp2_vision_offload_enabled(
    int world_size,
    bool budget_requests_offload,
    const char* env_override
) noexcept {
    if (env_override && env_override[0] != '\0') {
        if (std::strcmp(env_override, "0") == 0 ||
            std::strcmp(env_override, "false") == 0 ||
            std::strcmp(env_override, "FALSE") == 0 ||
            std::strcmp(env_override, "off") == 0) {
            return false;
        }
        return std::strcmp(env_override, "1") == 0 ||
               std::strcmp(env_override, "true") == 0 ||
               std::strcmp(env_override, "TRUE") == 0 ||
               std::strcmp(env_override, "on") == 0;
    }
    // Auto-enabled on NVMe-offload worlds (W <= 2) when budget selects ExternalOnDemand; strictly OFF on W=3/4.
    return ds41::tp::uses_nvme_offload(world_size) && budget_requests_offload;
}

inline bool env_tp2_vision_offload_enabled(int world_size, bool budget_requests_offload = true) noexcept {
    return resolve_tp2_vision_offload_enabled(
        world_size, budget_requests_offload, std::getenv("DS41_TP2_VISION_OFFLOAD"));
}

inline uint32_t resolve_vision_idle_unload_sec(const char* env_override) noexcept {
    if (!env_override || env_override[0] == '\0') return kDefaultIdleUnloadSec;
    char* end = nullptr;
    unsigned long long v = std::strtoull(env_override, &end, 10);
    if (end == env_override || (end && *end != '\0')) return kDefaultIdleUnloadSec;
    if (v > 86400ULL) v = 86400ULL;
    return static_cast<uint32_t>(v);
}

inline uint32_t env_vision_idle_unload_sec() noexcept {
    return resolve_vision_idle_unload_sec(std::getenv("DS41_VISION_IDLE_UNLOAD_SEC"));
}

struct VisionSourceTensor {
    std::string    name;
    uint32_t       dtype    = ds41::pack::DTYPE_BF16;
    uint32_t       ndim     = 0u;
    uint64_t       shape[4] = {};
    const uint8_t* data     = nullptr;
    uint64_t       nbytes   = 0ULL;
};

struct VisionTensorView {
    const uint8_t* data     = nullptr;
    uint32_t       dtype    = 0u;
    uint32_t       ndim     = 0u;
    uint64_t       shape[4] = {};
    uint64_t       nbytes   = 0ULL;

    bool valid() const noexcept { return data != nullptr; }
};

struct VisionOffloadStats {
    uint64_t spill_bytes      = 0ULL;
    uint64_t resident_bytes   = 0ULL;
    uint64_t reload_count     = 0ULL;
    uint64_t unload_count     = 0ULL;
    uint64_t trim_calls       = 0ULL;
    double   last_reload_ms   = 0.0;
    bool     loaded           = false;
    bool     from_pack_slices = false;
};

// Calls `malloc_trim(0)` on glibc Linux to return freed vision slabs promptly to the OS.
void trim_host_heap_after_unload() noexcept;

// Writes an atomic 4 KiB-aligned `DS41VIS1` spill file via `mkstemp` + `fsync` + `rename`.
bool write_vis1_spill_file(
    const std::string& dst_path,
    uint32_t rank,
    uint32_t world_size,
    uint32_t flags,
    const uint8_t checkpoint_sha256[32],
    const std::vector<VisionSourceTensor>& tensors,
    std::string* err_out = nullptr
);

// Manages on-demand NVMe Vision weight loading (`0 MiB` resident during text-only workloads,
// fast `O_DIRECT` reload with full SHA-256 verification on image request, and automatic
// idle-unload + `malloc_trim(0)` after `idle_unload_sec`).
class VisionNvmeOffloadManager {
public:
    using Clock     = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    VisionNvmeOffloadManager() = default;
    ~VisionNvmeOffloadManager();

    VisionNvmeOffloadManager(const VisionNvmeOffloadManager&) = delete;
    VisionNvmeOffloadManager& operator=(const VisionNvmeOffloadManager&) = delete;

    // Option 1: Attach to an existing `DS41VIS1` contiguous aligned spill file (stays unloaded = 0 MiB!).
    bool init_from_vis1(
        const std::string& vis1_path,
        const uint8_t* expected_checkpoint_sha256 = nullptr,
        uint32_t idle_unload_sec = kDefaultIdleUnloadSec,
        bool use_o_direct = true,
        std::string* err_out = nullptr
    );

    // Option 2: Attach directly to `SEC_VISION_VIT` slices inside a `rank{r}.ds41` pack file
    // (zero extra disk duplication, stays unloaded = 0 MiB until first image request!).
    bool init_from_pack_slices(
        const std::string& pack_path,
        const uint8_t* expected_checkpoint_sha256 = nullptr,
        uint32_t idle_unload_sec = kDefaultIdleUnloadSec,
        bool use_o_direct = true,
        std::string* err_out = nullptr
    );

    // Releases backing and resets manager.
    void reset() noexcept;

    // Ensures vision weights are resident in aligned memory; reloads via O_DIRECT + verifies
    // SHA-256 if currently unloaded. Fails closed on corruption/I/O error.
    bool ensure_loaded(
        TimePoint now = Clock::now(),
        std::string* err_out = nullptr
    );

    // Immediately unloads resident weights if `active_pins_ == 0` and invokes `malloc_trim(0)`.
    // Returns true if unloaded (or already unloaded), false if currently pinned by an active job.
    bool unload_now() noexcept;

    // Checks idle timer (`now - last_used_ >= idle_unload_sec_`) and unloads + trims if idle
    // and unpinned. Returns true iff an unload occurred.
    bool maybe_unload_if_idle(TimePoint now = Clock::now()) noexcept;

    // RAII pin keeping vision weights resident across an active vision job / quantum.
    class ScopedPin {
    public:
        ScopedPin() = default;
        explicit ScopedPin(VisionNvmeOffloadManager* mgr) noexcept : mgr_(mgr) {
            if (mgr_) mgr_->add_pin();
        }
        ~ScopedPin() { release(); }
        ScopedPin(const ScopedPin&) = delete;
        ScopedPin& operator=(const ScopedPin&) = delete;
        ScopedPin(ScopedPin&& o) noexcept : mgr_(o.mgr_) { o.mgr_ = nullptr; }
        ScopedPin& operator=(ScopedPin&& o) noexcept {
            if (this != &o) {
                release();
                mgr_   = o.mgr_;
                o.mgr_ = nullptr;
            }
            return *this;
        }
        void release() noexcept {
            if (mgr_) {
                mgr_->release_pin();
                mgr_ = nullptr;
            }
        }
        bool pinned() const noexcept { return mgr_ != nullptr; }

    private:
        VisionNvmeOffloadManager* mgr_ = nullptr;
    };

    ScopedPin acquire_pin() noexcept { return ScopedPin(this); }
    void touch(TimePoint now = Clock::now()) noexcept;

    // Callback invoked with bounded (<= 16 MiB) O_DIRECT-read chunks inside `stream_verified_slices`.
    // In `DS41VIS1` mode, full `payload_sha256` is verified BEFORE the first sink call; in both
    // modes, per-tensor SHA-256 is verified fail-closed before `stream_verified_slices` returns true.
    using TensorChunkSinkFn = bool (*)(
        void* ctx,
        const Ds41Vis1TensorDesc& desc,
        uint64_t tensor_byte_off,
        const uint8_t* host_ptr,
        size_t chunk_bytes,
        std::string* err_out
    ) noexcept;

    // Streams tensors directly through a bounded 16 MiB O_DIRECT bounce buffer without retaining
    // `slab_` (zero 2x host/VRAM spike when copying into a `cudaMalloc` slab). Callers MUST discard
    // any sink output if this returns false.
    bool stream_verified_slices(
        uint64_t* out_total_bytes,
        TensorChunkSinkFn sink,
        void* ctx,
        TimePoint now = Clock::now(),
        std::string* err_out = nullptr
    );

    // Records an unload performed by an external owner (e.g. `VisionEncoder1214::release()`),
    // clears `has_last_used_`, increments `unload_count_`, and runs `malloc_trim(0)`.
    void mark_external_unloaded() noexcept;

    // Returns true iff idle_unload_sec_ > 0, last-used is recorded, active_pins_ == 0,
    // and elapsed seconds >= idle_unload_sec_.
    bool is_expired(TimePoint now = Clock::now()) const noexcept;

    VisionTensorView find_tensor(const std::string& name) const noexcept;
    size_t           num_tensors() const noexcept { return descs_.size(); }
    const std::vector<Ds41Vis1TensorDesc>& descs() const noexcept { return descs_; }
    const std::vector<uint64_t>& pack_file_offsets() const noexcept { return pack_file_offsets_; }
    const std::string& source_path() const noexcept { return source_path_; }
    bool             from_pack_slices() const noexcept { return from_pack_slices_; }
    uint64_t         spill_bytes() const noexcept { return spill_bytes_; }
    bool             is_initialized() const noexcept { return initialized_; }
    bool             is_loaded() const noexcept { return slab_ != nullptr; }
    uint64_t         resident_bytes() const noexcept { return resident_bytes_; }
    uint32_t         idle_unload_sec() const noexcept { return idle_unload_sec_; }
    void             set_idle_unload_sec(uint32_t sec) noexcept { idle_unload_sec_ = sec; }
    uint32_t         active_pins() const noexcept { return active_pins_.load(std::memory_order_acquire); }
    VisionOffloadStats stats() const noexcept;

private:
    void add_pin() noexcept { active_pins_.fetch_add(1u, std::memory_order_acq_rel); }
    void release_pin() noexcept {
        uint32_t prev = active_pins_.load(std::memory_order_acquire);
        while (prev > 0u && !active_pins_.compare_exchange_weak(prev, prev - 1u, std::memory_order_acq_rel)) {}
    }

    bool reload_vis1_locked(std::string* err_out);
    bool reload_pack_slices_locked(std::string* err_out);
    void free_slab_locked() noexcept;

    mutable std::mutex                      mu_;
    bool                                    initialized_      = false;
    bool                                    from_pack_slices_ = false;
    bool                                    use_o_direct_     = true;
    uint32_t                                idle_unload_sec_  = kDefaultIdleUnloadSec;
    std::string                             source_path_;
    Ds41Vis1Header                          vis1_hdr_{};
    std::vector<Ds41Vis1TensorDesc>         descs_;
    std::vector<uint64_t>                   pack_file_offsets_; // Used only in pack-slice mode
    std::unordered_map<std::string, size_t> name_map_;

    uint8_t*                                slab_             = nullptr;
    uint64_t                                spill_bytes_      = 0ULL;
    uint64_t                                resident_bytes_   = 0ULL;
    uint64_t                                reload_count_     = 0ULL;
    uint64_t                                unload_count_     = 0ULL;
    uint64_t                                trim_calls_       = 0ULL;
    double                                  last_reload_ms_   = 0.0;
    TimePoint                               last_used_{};
    bool                                    has_last_used_    = false;
    std::atomic<uint32_t>                   active_pins_{0u};
};

// Link-optional engine callback hook so `10c_vision_async.cuh` and `20_weights.cuh`
// can drive idle unload & on-demand reload cleanly with zero link errors in host-only targets.
struct VisionOffloadEngineHooks {
    bool (*ensure_loaded_for_owner)(const void* owner, std::string* err_out) noexcept = nullptr;
    bool (*service_idle_for_owner)(const void* owner) noexcept                        = nullptr;
    void (*detach_owner)(const void* owner) noexcept                                  = nullptr;
    bool (*attach_pack_slices_for_owner)(
        const void* owner, const char* pack_path, const uint8_t* expected_checkpoint_sha256,
        uint32_t idle_unload_sec, std::string* err_out) noexcept                      = nullptr;
    VisionNvmeOffloadManager* (*get_manager_for_owner)(const void* owner) noexcept    = nullptr;
};

inline std::atomic<const VisionOffloadEngineHooks*>& engine_hooks_slot() noexcept {
    static std::atomic<const VisionOffloadEngineHooks*> hooks{nullptr};
    return hooks;
}

inline void register_engine_hooks(const VisionOffloadEngineHooks* hooks) noexcept {
    engine_hooks_slot().store(hooks, std::memory_order_release);
}

inline const VisionOffloadEngineHooks* get_engine_hooks() noexcept {
    return engine_hooks_slot().load(std::memory_order_acquire);
}

// Attaches/detaches a VisionNvmeOffloadManager to an opaque engine/weights owner pointer
// (implemented in `src/vision_nvme_offload.cpp`).
void attach_manager_to_owner(const void* owner, VisionNvmeOffloadManager* mgr) noexcept;
void detach_manager_from_owner(const void* owner) noexcept;

} // namespace ds41::vision_offload
