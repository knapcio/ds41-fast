// ============================================================================
// src/gb10_display_carveout.cpp — GB10 RM Display Scanout Carve-Out Backend
//
// Attribution / Credit:
//   Technique originated by Christopher Owen (`spark-ds41f`
//   `display_carveout.py`, Apache-2.0).
// ============================================================================

#include "ds41_gb10_display_carveout.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <unistd.h>

#if defined(__linux__)
#include <dlfcn.h>
#include <sys/ioctl.h>
#endif

namespace ds41::gb10_carveout {

// ============================================================================
// Deterministic Host Mock Backend
// ============================================================================

MockDisplayCarveoutBackend::MockDisplayCarveoutBackend(MockCarveoutOptions opts) noexcept
    : opts_(opts) {}

MockDisplayCarveoutBackend::~MockDisplayCarveoutBackend() {
    for (auto& a : live_) {
        if (a.ptr) std::free(a.ptr);
    }
    live_.clear();
    active_bytes_   = 0ULL;
    active_regions_ = 0u;
}

bool MockDisplayCarveoutBackend::is_available() const noexcept {
    return !opts_.simulate_unavailable && opts_.total_capacity_bytes >= kCarveoutGranuleBytes;
}

bool MockDisplayCarveoutBackend::allocate_region(
    const DisplayCarveoutConfig& cfg,
    DisplayCarveoutRegion& out_region,
    std::string* reason_out
) noexcept {
    out_region = DisplayCarveoutRegion{};
    ++alloc_calls_;

    if (opts_.simulate_unavailable) {
        if (reason_out) *reason_out = "mock_carveout_unavailable";
        return false;
    }
    if (opts_.fail_rm_alloc) {
        if (reason_out) *reason_out = "mock_rm_alloc_failed";
        return false;
    }
    if (opts_.fail_vmm_import) {
        if (reason_out) *reason_out = "mock_vmm_import_failed";
        return false;
    }
    if (opts_.fail_vmm_map) {
        if (reason_out) *reason_out = "mock_vmm_map_failed";
        return false;
    }
    if (opts_.fail_set_access) {
        if (reason_out) *reason_out = "mock_vmm_set_access_failed";
        return false;
    }

    uint64_t req = align_down_granule(cfg.requested_bytes);
    if (req == 0ULL) {
        if (reason_out) *reason_out = "requested_below_2mib_granule";
        return false;
    }
    const uint64_t avail = (opts_.total_capacity_bytes > active_bytes_)
        ? align_down_granule(opts_.total_capacity_bytes - active_bytes_)
        : 0ULL;
    if (avail == 0ULL) {
        if (reason_out) *reason_out = "mock_carveout_exhausted";
        return false;
    }
    if (req > avail) {
        if (!cfg.allow_partial) {
            if (reason_out) *reason_out = "mock_carveout_insufficient_capacity";
            return false;
        }
        req = avail;
    }

    void* ptr = nullptr;
    if (::posix_memalign(&ptr, static_cast<size_t>(kCarveoutGranuleBytes), static_cast<size_t>(req)) != 0 || !ptr) {
        if (reason_out) *reason_out = "mock_posix_memalign_failed";
        return false;
    }
    std::memset(ptr, 0, static_cast<size_t>(req));

    const uint64_t h = next_handle_++;
    try {
        live_.push_back(LiveAlloc{ptr, req, h});
    } catch (...) {
        std::free(ptr);
        if (reason_out) *reason_out = "mock_oom_tracking";
        return false;
    }

    active_bytes_ += req;
    ++active_regions_;
    if (cfg.cache_policy == CarveoutCachePolicy::GpuCacheableNo) {
        ++cacheable_no_allocs_;
    }

    out_region.device_ptr   = ptr;
    out_region.size_bytes   = req;
    out_region.va_base      = reinterpret_cast<uint64_t>(ptr);
    out_region.vmm_handle   = h;
    out_region.cache_policy = cfg.cache_policy;
    out_region.cuda_device  = cfg.cuda_device;
    out_region.is_mock      = true;
    if (reason_out) *reason_out = "ok_mock";
    return true;
}

void MockDisplayCarveoutBackend::free_region(DisplayCarveoutRegion& region) noexcept {
    if (!region.valid()) {
        region = DisplayCarveoutRegion{};
        return;
    }
    ++free_calls_;
    for (auto it = live_.begin(); it != live_.end(); ++it) {
        if (it->ptr == region.device_ptr && it->handle == region.vmm_handle) {
            if (active_bytes_ >= it->size_bytes) active_bytes_ -= it->size_bytes;
            if (active_regions_ > 0u) --active_regions_;
            std::free(it->ptr);
            live_.erase(it);
            break;
        }
    }
    region = DisplayCarveoutRegion{};
}

bool MockDisplayCarveoutBackend::copy_htod(
    const DisplayCarveoutRegion& region,
    uint64_t dst_offset,
    const void* src_host,
    size_t nbytes
) noexcept {
    if (!region.valid() || !src_host) return false;
    if (dst_offset > region.size_bytes || nbytes > region.size_bytes - dst_offset) return false;
    if (nbytes > 0u) {
        std::memcpy(static_cast<uint8_t*>(region.device_ptr) + dst_offset, src_host, nbytes);
    }
    return true;
}

bool MockDisplayCarveoutBackend::copy_dtoh(
    void* dst_host,
    const DisplayCarveoutRegion& region,
    uint64_t src_offset,
    size_t nbytes
) noexcept {
    if (!region.valid() || !dst_host) return false;
    if (src_offset > region.size_bytes || nbytes > region.size_bytes - src_offset) return false;
    if (nbytes > 0u) {
        std::memcpy(dst_host, static_cast<const uint8_t*>(region.device_ptr) + src_offset, nbytes);
    }
    return true;
}

// ============================================================================
// Production Linux GB10 RM (`/dev/nvidiactl`) + CUDA Driver VMM Backend
// ============================================================================

namespace {

#if defined(__linux__)

// NVIDIA Open-GPU-Kernel-Modules RM ioctl ABI definitions (nv_escape.h / cl0000.h / cl0080.h / cl003e.h / nvos.h)
inline constexpr uint32_t kNvIoctlMagic                = 'F';
inline constexpr uint32_t kNvEscRmFree                 = 0x29u;
inline constexpr uint32_t kNvEscRmControl              = 0x2Au;
inline constexpr uint32_t kNvEscRmAlloc                = 0x2Bu;

inline constexpr uint32_t kNv01Root                    = 0x00000000u;
inline constexpr uint32_t kNv01Device0                 = 0x00000080u;
inline constexpr uint32_t kNv01MemorySystem            = 0x0000003Eu;

inline constexpr uint32_t kNv0000CtrlGpuGetAttachedIds   = 0x00000201u;
inline constexpr uint32_t kNv0000CtrlGpuGetIdInfoV2      = 0x00000205u;
inline constexpr uint32_t kNv0000CtrlGpuAttachIds        = 0x00000215u;
inline constexpr uint32_t kNv0000CtrlGpuGetUuidFromId    = 0x00000275u;
inline constexpr uint32_t kNv0000CtrlOsUnixExportObjFd   = 0x00003D05u;

inline constexpr uint32_t kNv0000CtrlGpuAttachAllProbed  = 0x0000FFFFu;
inline constexpr uint32_t kNv0000CtrlGpuInvalidId        = 0xFFFFFFFFu;
inline constexpr uint32_t kNv0000CtrlGpuUuidBinSha1      = 0x00000002u;
inline constexpr uint32_t kNv0000CtrlOsUnixExportTypeRm  = 1u;
inline constexpr uint32_t kNv0000GpuMaxGidLength         = 256u;
inline constexpr uint32_t kNvMaxDevices                  = 32u;

// NVOS32 contiguous 2 MiB ISO scanout attributes (nvos.h)
inline constexpr uint32_t kNvos32TypeImage               = 0u;
inline constexpr uint32_t kNvos32AllocFlagsAlignForce    = 0x00000100u;
inline constexpr uint32_t kNvos32AttrScanout =
    (3u << 23) | // NVOS32_ATTR_PAGE_SIZE_HUGE
    (1u << 25) | // NVOS32_ATTR_LOCATION_PCI
    (2u << 27) | // NVOS32_ATTR_PHYSICALITY_CONTIGUOUS
    (2u << 29);  // NVOS32_ATTR_COHERENCY_CACHED
inline constexpr uint32_t kNvos32Attr2ScanoutBase =
    (1u << 18) | // NVOS32_ATTR2_ISO_YES
    (1u << 20);  // NVOS32_ATTR2_PAGE_SIZE_HUGE_2MB
inline constexpr uint32_t kNvos32Attr2GpuCacheableYes    = (1u << 2);
inline constexpr uint32_t kNvos32Attr2GpuCacheableNo     = (2u << 2);

struct Nvos21Parameters {
    uint32_t hRoot;
    uint32_t hObjectParent;
    uint32_t hObjectNew;
    uint32_t hClass;
    uint64_t pAllocParms;
    uint32_t paramsSize;
    uint32_t status;
};

struct Nvos00Parameters {
    uint32_t hRoot;
    uint32_t hObjectParent;
    uint32_t hObjectOld;
    uint32_t status;
};

struct Nvos54Parameters {
    uint32_t hClient;
    uint32_t hObject;
    uint32_t cmd;
    uint32_t flags;
    uint64_t params;
    uint32_t paramsSize;
    uint32_t status;
};

struct Nv0000AllocParams {
    uint32_t hClient;
    uint32_t processID;
    char     processName[100];
    uint64_t pOsPidInfo;
};

struct Nv0080AllocParameters {
    uint32_t deviceId;
    uint32_t hClientShare;
    uint32_t hTargetClient;
    uint32_t hTargetDevice;
    uint32_t flags;
    uint64_t vaSpaceSize;
    uint64_t vaStartInternal;
    uint64_t vaLimitInternal;
    uint32_t vaMode;
};

struct NvMemoryAllocParams {
    uint32_t owner;
    uint32_t type;
    uint32_t flags;
    uint32_t width;
    uint32_t height;
    int32_t  pitch;
    uint32_t attr;
    uint32_t attr2;
    uint32_t format;
    uint32_t comprCovg;
    uint32_t zcullCovg;
    uint64_t rangeLo;
    uint64_t rangeHi;
    uint64_t size;
    uint64_t alignment;
    uint64_t offset;
    uint64_t limit;
    uint64_t address;
    uint32_t ctagOffset;
    uint32_t hVASpace;
    uint32_t internalflags;
    uint32_t tag;
    int32_t  numaNode;
};

struct Nv0000AttachIdsParams {
    uint32_t gpuIds[kNvMaxDevices];
    uint32_t failedId;
};

struct Nv0000AttachedIdsParams {
    uint32_t gpuIds[kNvMaxDevices];
};

struct Nv0000GpuIdInfoV2Params {
    uint32_t gpuId;
    uint32_t gpuFlags;
    uint32_t deviceInstance;
    uint32_t subDeviceInstance;
    uint32_t sliStatus;
    uint32_t boardId;
    uint32_t gpuInstance;
    int32_t  numaId;
};

struct Nv0000UuidFromGpuIdParams {
    uint32_t gpuId;
    uint32_t flags;
    uint8_t  gpuUuid[kNv0000GpuMaxGidLength];
    uint32_t uuidStrLen;
};

struct Nv0000OsUnixExportObjectToFdParams {
    uint32_t type;
    uint32_t hDevice;
    uint32_t hParent;
    uint32_t hObject;
    int32_t  fd;
    uint32_t flags;
};

// CUDA Driver API subset dynamically loaded from `libcuda.so.1`
using CuResult                  = int;
using CuDevicePtr               = uint64_t;
using CuMemGenericAllocHandle   = uint64_t;

inline constexpr CuResult kCudaSuccess                        = 0;
inline constexpr int      kCuMemHandleTypePosixFileDescriptor = 1;
inline constexpr int      kCuMemLocationTypeDevice            = 1;
inline constexpr int      kCuMemAccessFlagsProtReadWrite      = 3;

struct CuMemLocation {
    int type;
    int id;
};

struct CuMemAccessDesc {
    CuMemLocation location;
    int           flags;
};

struct CudaDriverVmmApi {
    void* lib = nullptr;
    CuResult (*cuDeviceGet)(int*, int) = nullptr;
    CuResult (*cuDeviceGetUuid)(void*, int) = nullptr;
    CuResult (*cuMemImportFromShareableHandle)(CuMemGenericAllocHandle*, void*, int) = nullptr;
    CuResult (*cuMemAddressReserve)(CuDevicePtr*, size_t, size_t, CuDevicePtr, uint64_t) = nullptr;
    CuResult (*cuMemMap)(CuDevicePtr, size_t, size_t, CuMemGenericAllocHandle, uint64_t) = nullptr;
    CuResult (*cuMemSetAccess)(CuDevicePtr, size_t, const CuMemAccessDesc*, size_t) = nullptr;
    CuResult (*cuMemUnmap)(CuDevicePtr, size_t) = nullptr;
    CuResult (*cuMemRelease)(CuMemGenericAllocHandle) = nullptr;
    CuResult (*cuMemAddressFree)(CuDevicePtr, size_t) = nullptr;
    CuResult (*cuMemcpyHtoD)(CuDevicePtr, const void*, size_t) = nullptr;
    CuResult (*cuMemcpyDtoH)(void*, CuDevicePtr, size_t) = nullptr;

    bool load() noexcept {
        if (lib) return valid();
        lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return false;
        auto sym = [&](const char* name) noexcept -> void* { return ::dlsym(lib, name); };
        cuDeviceGet     = reinterpret_cast<decltype(cuDeviceGet)>(sym("cuDeviceGet"));
        cuDeviceGetUuid = reinterpret_cast<decltype(cuDeviceGetUuid)>(sym("cuDeviceGetUuid_v2"));
        if (!cuDeviceGetUuid) cuDeviceGetUuid = reinterpret_cast<decltype(cuDeviceGetUuid)>(sym("cuDeviceGetUuid"));
        cuMemImportFromShareableHandle = reinterpret_cast<decltype(cuMemImportFromShareableHandle)>(
            sym("cuMemImportFromShareableHandle"));
        cuMemAddressReserve = reinterpret_cast<decltype(cuMemAddressReserve)>(sym("cuMemAddressReserve"));
        cuMemMap            = reinterpret_cast<decltype(cuMemMap)>(sym("cuMemMap"));
        cuMemSetAccess      = reinterpret_cast<decltype(cuMemSetAccess)>(sym("cuMemSetAccess"));
        cuMemUnmap          = reinterpret_cast<decltype(cuMemUnmap)>(sym("cuMemUnmap"));
        cuMemRelease        = reinterpret_cast<decltype(cuMemRelease)>(sym("cuMemRelease"));
        cuMemAddressFree    = reinterpret_cast<decltype(cuMemAddressFree)>(sym("cuMemAddressFree"));
        cuMemcpyHtoD        = reinterpret_cast<decltype(cuMemcpyHtoD)>(sym("cuMemcpyHtoD_v2"));
        cuMemcpyDtoH        = reinterpret_cast<decltype(cuMemcpyDtoH)>(sym("cuMemcpyDtoH_v2"));
        if (!cuMemcpyHtoD) cuMemcpyHtoD = reinterpret_cast<decltype(cuMemcpyHtoD)>(sym("cuMemcpyHtoD"));
        if (!cuMemcpyDtoH) cuMemcpyDtoH = reinterpret_cast<decltype(cuMemcpyDtoH)>(sym("cuMemcpyDtoH"));
        return valid();
    }

    bool valid() const noexcept {
        return lib != nullptr &&
               cuMemImportFromShareableHandle != nullptr &&
               cuMemAddressReserve != nullptr &&
               cuMemMap != nullptr &&
               cuMemSetAccess != nullptr &&
               cuMemUnmap != nullptr &&
               cuMemRelease != nullptr &&
               cuMemAddressFree != nullptr;
    }
};

class LinuxGb10CarveoutBackend final : public DisplayCarveoutBackend {
public:
    LinuxGb10CarveoutBackend() = default;
    ~LinuxGb10CarveoutBackend() override = default;

    bool is_available() const noexcept override {
        if (::access("/dev/nvidiactl", R_OK | W_OK) != 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        return vmm_.load();
    }

    bool allocate_region(
        const DisplayCarveoutConfig& cfg,
        DisplayCarveoutRegion& out_region,
        std::string* reason_out
    ) noexcept override {
        out_region = DisplayCarveoutRegion{};
        uint64_t req = align_down_granule(cfg.requested_bytes);
        if (req == 0ULL) {
            if (reason_out) *reason_out = "requested_below_2mib_granule";
            return false;
        }

        std::lock_guard<std::mutex> lk(mu_);
        if (!vmm_.load()) {
            if (reason_out) *reason_out = "libcuda_vmm_unavailable";
            return false;
        }

        int ctl_fd = ::open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
        if (ctl_fd < 0) {
            if (reason_out) *reason_out = "dev_nvidiactl_unavailable";
            return false;
        }

        uint32_t h_client = 0u;
        uint32_t h_device = 0x00010001u;
        uint32_t h_mem    = 0x00020001u;
        bool     has_dev  = false;
        bool     has_mem  = false;

        auto rm_free_obj = [&](uint32_t parent, uint32_t obj) noexcept {
            if (ctl_fd < 0 || h_client == 0u || obj == 0u) return;
            Nvos00Parameters fp{};
            fp.hRoot         = h_client;
            fp.hObjectParent = parent;
            fp.hObjectOld    = obj;
            (void)::ioctl(ctl_fd, _IOWR(kNvIoctlMagic, kNvEscRmFree, Nvos00Parameters), &fp);
        };

        auto rm_ctrl = [&](uint32_t obj, uint32_t cmd, void* params, uint32_t params_sz) noexcept -> bool {
            Nvos54Parameters cp{};
            cp.hClient    = h_client;
            cp.hObject    = obj;
            cp.cmd        = cmd;
            cp.flags      = 0u;
            cp.params     = reinterpret_cast<uint64_t>(params);
            cp.paramsSize = params_sz;
            return (::ioctl(ctl_fd, _IOWR(kNvIoctlMagic, kNvEscRmControl, Nvos54Parameters), &cp) == 0 &&
                    cp.status == 0u);
        };

        auto cleanup_rm = [&]() noexcept {
            if (has_mem) { rm_free_obj(h_device, h_mem); has_mem = false; }
            if (has_dev) { rm_free_obj(h_client, h_device); has_dev = false; }
            if (h_client != 0u) { rm_free_obj(h_client, h_client); h_client = 0u; }
            if (ctl_fd >= 0) {
                ::close(ctl_fd);
                ctl_fd = -1;
            }
        };

        // 1. Allocate RM root client (NV01_ROOT = 0x0)
        {
            Nv0000AllocParams rp{};
            Nvos21Parameters ap{};
            ap.hClass      = kNv01Root;
            ap.pAllocParms = reinterpret_cast<uint64_t>(&rp);
            ap.paramsSize  = sizeof(rp);
            if (::ioctl(ctl_fd, _IOWR(kNvIoctlMagic, kNvEscRmAlloc, Nvos21Parameters), &ap) != 0 ||
                ap.status != 0u || ap.hObjectNew == 0u) {
                cleanup_rm();
                if (reason_out) *reason_out = "rm_root_client_alloc_failed";
                return false;
            }
            h_client = ap.hObjectNew;
        }

        // 2. Attach all probed RM GPUs and resolve deviceInstance matching CUDA device UUID
        {
            Nv0000AttachIdsParams attach{};
            attach.gpuIds[0] = kNv0000CtrlGpuAttachAllProbed;
            attach.gpuIds[1] = kNv0000CtrlGpuInvalidId;
            if (!rm_ctrl(h_client, kNv0000CtrlGpuAttachIds, &attach, sizeof(attach))) {
                cleanup_rm();
                if (reason_out) *reason_out = "rm_gpu_attach_failed";
                return false;
            }
        }

        uint32_t device_instance = static_cast<uint32_t>(std::max(0, cfg.cuda_device));
        if (vmm_.cuDeviceGet != nullptr && vmm_.cuDeviceGetUuid != nullptr) {
            int cu_dev = 0;
            uint8_t target_uuid[16]{};
            if (vmm_.cuDeviceGet(&cu_dev, std::max(0, cfg.cuda_device)) == kCudaSuccess &&
                vmm_.cuDeviceGetUuid(target_uuid, cu_dev) == kCudaSuccess) {
                Nv0000AttachedIdsParams attached{};
                if (rm_ctrl(h_client, kNv0000CtrlGpuGetAttachedIds, &attached, sizeof(attached))) {
                    for (uint32_t i = 0u; i < kNvMaxDevices; ++i) {
                        const uint32_t gid = attached.gpuIds[i];
                        if (gid == 0u || gid == kNv0000CtrlGpuInvalidId) continue;
                        Nv0000UuidFromGpuIdParams ureq{};
                        ureq.gpuId = gid;
                        ureq.flags = kNv0000CtrlGpuUuidBinSha1;
                        if (rm_ctrl(h_client, kNv0000CtrlGpuGetUuidFromId, &ureq, sizeof(ureq)) &&
                            std::memcmp(ureq.gpuUuid, target_uuid, 16u) == 0) {
                            Nv0000GpuIdInfoV2Params info{};
                            info.gpuId = gid;
                            if (rm_ctrl(h_client, kNv0000CtrlGpuGetIdInfoV2, &info, sizeof(info))) {
                                device_instance = info.deviceInstance;
                                break;
                            }
                        }
                    }
                }
            }
        }

        // 3. Allocate RM device handle (NV01_DEVICE_0)
        {
            Nv0080AllocParameters dp{};
            dp.deviceId     = device_instance;
            dp.hClientShare = h_client;
            Nvos21Parameters ap{};
            ap.hRoot         = h_client;
            ap.hObjectParent = h_client;
            ap.hObjectNew    = h_device;
            ap.hClass        = kNv01Device0;
            ap.pAllocParms   = reinterpret_cast<uint64_t>(&dp);
            ap.paramsSize    = sizeof(dp);
            if (::ioctl(ctl_fd, _IOWR(kNvIoctlMagic, kNvEscRmAlloc, Nvos21Parameters), &ap) != 0 ||
                ap.status != 0u) {
                cleanup_rm();
                if (reason_out) *reason_out = "rm_device_alloc_failed";
                return false;
            }
            has_dev = true;
        }

        // 4. Allocate GB10 scanout carve-out in 2 MiB hugepages via NV_ESC_RM_ALLOC(NV01_MEMORY_SYSTEM)
        uint64_t granted = 0ULL;
        const uint32_t cache_attr2 = (cfg.cache_policy == CarveoutCachePolicy::GpuCacheableNo)
            ? kNvos32Attr2GpuCacheableNo
            : kNvos32Attr2GpuCacheableYes;

        for (uint64_t try_bytes = req; try_bytes >= kCarveoutGranuleBytes; ) {
            NvMemoryAllocParams mp{};
            mp.owner     = 0x44533431u; // "DS41"
            mp.type      = kNvos32TypeImage;
            mp.flags     = kNvos32AllocFlagsAlignForce;
            mp.attr      = kNvos32AttrScanout;
            mp.attr2     = kNvos32Attr2ScanoutBase | cache_attr2;
            mp.size      = try_bytes;
            mp.alignment = kCarveoutGranuleBytes;

            Nvos21Parameters ap{};
            ap.hRoot         = h_client;
            ap.hObjectParent = h_device;
            ap.hObjectNew    = h_mem;
            ap.hClass        = kNv01MemorySystem;
            ap.pAllocParms   = reinterpret_cast<uint64_t>(&mp);
            ap.paramsSize    = sizeof(mp);

            if (::ioctl(ctl_fd, _IOWR(kNvIoctlMagic, kNvEscRmAlloc, Nvos21Parameters), &ap) == 0 &&
                ap.status == 0u) {
                granted = try_bytes;
                has_mem = true;
                break;
            }
            if (!cfg.allow_partial) break;
            if (try_bytes <= 64ULL * kMiB) break;
            try_bytes = align_down_granule(try_bytes - 64ULL * kMiB);
        }

        if (granted == 0ULL) {
            cleanup_rm();
            if (reason_out) *reason_out = "rm_display_carveout_alloc_unavailable";
            return false;
        }

        // 5. Export RM memory object to shareable POSIX FD (`NV0000_CTRL_CMD_OS_UNIX_EXPORT_OBJECT_TO_FD`)
        int share_fd = ::open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
        if (share_fd < 0) {
            cleanup_rm();
            if (reason_out) *reason_out = "rm_export_fd_open_failed";
            return false;
        }
        {
            Nv0000OsUnixExportObjectToFdParams ep{};
            ep.type    = kNv0000CtrlOsUnixExportTypeRm;
            ep.hDevice = h_device;
            ep.hParent = h_device;
            ep.hObject = h_mem;
            ep.fd      = share_fd;
            ep.flags   = 0u;

            if (!rm_ctrl(h_client, kNv0000CtrlOsUnixExportObjFd, &ep, sizeof(ep))) {
                ::close(share_fd);
                cleanup_rm();
                if (reason_out) *reason_out = "rm_export_fd_failed";
                return false;
            }
        }

        // 6. Import into CUDA Driver VMM, reserve 2 MiB-aligned VA, map, and grant device RW access
        CuMemGenericAllocHandle vmm_handle = 0ULL;
        CuDevicePtr va = 0ULL;
        const CuResult r_imp = vmm_.cuMemImportFromShareableHandle(
            &vmm_handle,
            reinterpret_cast<void*>(static_cast<uintptr_t>(share_fd)),
            kCuMemHandleTypePosixFileDescriptor);

        // Always close POSIX FD and RM client FD immediately after import!
        ::close(share_fd);
        cleanup_rm();

        if (r_imp != kCudaSuccess || vmm_handle == 0ULL) {
            if (reason_out) *reason_out = "cuMemImportFromShareableHandle_failed";
            return false;
        }

        if (vmm_.cuMemAddressReserve(&va, static_cast<size_t>(granted),
                                     static_cast<size_t>(kCarveoutGranuleBytes), 0ULL, 0ULL) != kCudaSuccess ||
            va == 0ULL) {
            (void)vmm_.cuMemRelease(vmm_handle);
            if (reason_out) *reason_out = "cuMemAddressReserve_failed";
            return false;
        }

        if (vmm_.cuMemMap(va, static_cast<size_t>(granted), 0u, vmm_handle, 0ULL) != kCudaSuccess) {
            (void)vmm_.cuMemAddressFree(va, static_cast<size_t>(granted));
            (void)vmm_.cuMemRelease(vmm_handle);
            if (reason_out) *reason_out = "cuMemMap_failed";
            return false;
        }

        CuMemAccessDesc desc{};
        desc.location.type = kCuMemLocationTypeDevice;
        desc.location.id   = cfg.cuda_device;
        desc.flags         = kCuMemAccessFlagsProtReadWrite;
        if (vmm_.cuMemSetAccess(va, static_cast<size_t>(granted), &desc, 1u) != kCudaSuccess) {
            (void)vmm_.cuMemUnmap(va, static_cast<size_t>(granted));
            (void)vmm_.cuMemAddressFree(va, static_cast<size_t>(granted));
            (void)vmm_.cuMemRelease(vmm_handle);
            if (reason_out) *reason_out = "cuMemSetAccess_failed";
            return false;
        }

        out_region.device_ptr   = reinterpret_cast<void*>(static_cast<uintptr_t>(va));
        out_region.size_bytes   = granted;
        out_region.va_base      = va;
        out_region.vmm_handle   = vmm_handle;
        out_region.cache_policy = cfg.cache_policy;
        out_region.cuda_device  = cfg.cuda_device;
        out_region.is_mock      = false;
        if (reason_out) *reason_out = "ok_gb10_rm_vmm";
        return true;
    }

    void free_region(DisplayCarveoutRegion& region) noexcept override {
        if (!region.valid()) {
            region = DisplayCarveoutRegion{};
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (vmm_.valid()) {
            if (region.va_base != 0ULL) {
                (void)vmm_.cuMemUnmap(region.va_base, static_cast<size_t>(region.size_bytes));
                (void)vmm_.cuMemAddressFree(region.va_base, static_cast<size_t>(region.size_bytes));
            }
            if (region.vmm_handle != 0ULL) {
                (void)vmm_.cuMemRelease(region.vmm_handle);
            }
        }
        region = DisplayCarveoutRegion{};
    }

    bool copy_htod(
        const DisplayCarveoutRegion& region,
        uint64_t dst_offset,
        const void* src_host,
        size_t nbytes
    ) noexcept override {
        if (!region.valid() || !src_host) return false;
        if (dst_offset > region.size_bytes || nbytes > region.size_bytes - dst_offset) return false;
        if (nbytes == 0u) return true;
        std::lock_guard<std::mutex> lk(mu_);
        if (!vmm_.valid() || !vmm_.cuMemcpyHtoD) return false;
        return vmm_.cuMemcpyHtoD(region.va_base + dst_offset, src_host, nbytes) == kCudaSuccess;
    }

    bool copy_dtoh(
        void* dst_host,
        const DisplayCarveoutRegion& region,
        uint64_t src_offset,
        size_t nbytes
    ) noexcept override {
        if (!region.valid() || !dst_host) return false;
        if (src_offset > region.size_bytes || nbytes > region.size_bytes - src_offset) return false;
        if (nbytes == 0u) return true;
        std::lock_guard<std::mutex> lk(mu_);
        if (!vmm_.valid() || !vmm_.cuMemcpyDtoH) return false;
        return vmm_.cuMemcpyDtoH(dst_host, region.va_base + src_offset, nbytes) == kCudaSuccess;
    }

private:
    mutable std::mutex     mu_;
    mutable CudaDriverVmmApi vmm_{};
};

#else

class UnavailableCarveoutBackend final : public DisplayCarveoutBackend {
public:
    bool is_available() const noexcept override { return false; }
    bool allocate_region(
        const DisplayCarveoutConfig&,
        DisplayCarveoutRegion& out_region,
        std::string* reason_out
    ) noexcept override {
        out_region = DisplayCarveoutRegion{};
        if (reason_out) *reason_out = "platform_not_linux_gb10";
        return false;
    }
    void free_region(DisplayCarveoutRegion& region) noexcept override {
        region = DisplayCarveoutRegion{};
    }
    bool copy_htod(const DisplayCarveoutRegion&, uint64_t, const void*, size_t) noexcept override {
        return false;
    }
    bool copy_dtoh(void*, const DisplayCarveoutRegion&, uint64_t, size_t) noexcept override {
        return false;
    }
};

#endif

DisplayCarveoutBackend& global_linux_backend() noexcept {
#if defined(__linux__)
    static LinuxGb10CarveoutBackend b;
#else
    static UnavailableCarveoutBackend b;
#endif
    return b;
}

bool ops_try_alloc_slab(
    uint64_t bytes,
    CarveoutCachePolicy policy,
    int cuda_device,
    DisplayCarveoutRegion& out_region
) noexcept {
    if (!env_carveout_enabled()) {
        out_region = DisplayCarveoutRegion{};
        return false;
    }
    DisplayCarveoutConfig cfg{};
    cfg.requested_bytes = std::min(bytes, env_carveout_mib() * kMiB);
    cfg.cache_policy    = policy;
    cfg.cuda_device     = cuda_device;
    cfg.allow_partial   = false;
    std::string reason;
    return global_linux_backend().allocate_region(cfg, out_region, &reason);
}

void ops_free_slab(DisplayCarveoutRegion& region) noexcept {
    global_linux_backend().free_region(region);
}

bool ops_copy_htod(
    const DisplayCarveoutRegion& region,
    uint64_t dst_offset,
    const void* src_host,
    size_t nbytes
) noexcept {
    return global_linux_backend().copy_htod(region, dst_offset, src_host, nbytes);
}

const CarveoutRuntimeOps kDefaultRuntimeOps = {
    &ops_try_alloc_slab,
    &ops_free_slab,
    &ops_copy_htod,
};

struct CarveoutOpsRegistrar {
    CarveoutOpsRegistrar() noexcept {
        register_runtime_ops(&kDefaultRuntimeOps);
    }
};

static CarveoutOpsRegistrar g_carveout_ops_registrar{};

} // namespace

std::unique_ptr<DisplayCarveoutBackend> create_linux_gb10_carveout_backend() {
#if defined(__linux__)
    return std::make_unique<LinuxGb10CarveoutBackend>();
#else
    return std::make_unique<UnavailableCarveoutBackend>();
#endif
}

// ============================================================================
// Gb10DisplayCarveoutPool Implementation
// ============================================================================

Gb10DisplayCarveoutPool::Gb10DisplayCarveoutPool(std::unique_ptr<DisplayCarveoutBackend> backend) noexcept
    : backend_(std::move(backend)) {}

Gb10DisplayCarveoutPool::~Gb10DisplayCarveoutPool() {
    release();
}

bool Gb10DisplayCarveoutPool::init(
    uint64_t cacheable_bytes,
    uint64_t uncacheable_bytes,
    int cuda_device,
    bool allow_partial,
    const char* env_override
) noexcept {
    release();

    const char* effective_env = env_override ? env_override : std::getenv("DS41_GB10_DISPLAY_CARVEOUT");
    if (effective_env && !resolve_carveout_enabled(effective_env)) {
        status_reason_ = "disabled_by_env";
        return false;
    }

    if (!backend_) {
        try {
            backend_ = create_linux_gb10_carveout_backend();
        } catch (...) {
            status_reason_ = "backend_alloc_failed";
            return false;
        }
    }
    if (!backend_ || !backend_->is_available()) {
        status_reason_ = "carveout_backend_unavailable";
        return false;
    }

    const uint64_t c_req = align_down_granule(cacheable_bytes);
    const uint64_t u_req = align_down_granule(uncacheable_bytes);
    if (c_req == 0ULL && u_req == 0ULL) {
        status_reason_ = "zero_bytes_requested";
        return false;
    }

    std::string r_c, r_u;
    if (c_req > 0ULL) {
        DisplayCarveoutConfig cfg{};
        cfg.requested_bytes = c_req;
        cfg.cache_policy    = CarveoutCachePolicy::GpuCacheableYes;
        cfg.cuda_device     = cuda_device;
        cfg.allow_partial   = allow_partial;
        (void)backend_->allocate_region(cfg, cacheable_, &r_c);
    }
    if (u_req > 0ULL) {
        DisplayCarveoutConfig cfg{};
        cfg.requested_bytes = u_req;
        cfg.cache_policy    = CarveoutCachePolicy::GpuCacheableNo;
        cfg.cuda_device     = cuda_device;
        cfg.allow_partial   = allow_partial;
        (void)backend_->allocate_region(cfg, uncacheable_, &r_u);
    }

    if (total_bytes() == 0ULL) {
        status_reason_ = !r_c.empty() ? r_c : (!r_u.empty() ? r_u : "carveout_alloc_failed");
        return false;
    }

    status_reason_ = "active";
    return true;
}

void Gb10DisplayCarveoutPool::release() noexcept {
    if (backend_) {
        if (cacheable_.valid()) backend_->free_region(cacheable_);
        if (uncacheable_.valid()) backend_->free_region(uncacheable_);
    }
    cacheable_          = DisplayCarveoutRegion{};
    uncacheable_        = DisplayCarveoutRegion{};
    cacheable_cursor_   = 0ULL;
    uncacheable_cursor_ = 0ULL;
    status_reason_      = "released";
}

void Gb10DisplayCarveoutPool::detach_for_quarantine() noexcept {
    // Quarantined teardown: GPU DMA may still reference mapped VMM pages.
    // Drop handles without unmapping so ~Gb10DisplayCarveoutPool() never faults the GPU.
    cacheable_          = DisplayCarveoutRegion{};
    uncacheable_        = DisplayCarveoutRegion{};
    cacheable_cursor_   = 0ULL;
    uncacheable_cursor_ = 0ULL;
    status_reason_      = "quarantined";
}

bool Gb10DisplayCarveoutPool::suballocate(
    uint64_t size_bytes,
    CarveoutCachePolicy policy,
    DisplayCarveoutSlice& out_slice,
    uint64_t alignment
) noexcept {
    out_slice = DisplayCarveoutSlice{};
    if (size_bytes == 0ULL) return false;
    if (alignment == 0ULL || (alignment & (alignment - 1ULL)) != 0ULL) return false;

    DisplayCarveoutRegion* reg = (policy == CarveoutCachePolicy::GpuCacheableNo) ? &uncacheable_ : &cacheable_;
    uint64_t* cursor = (policy == CarveoutCachePolicy::GpuCacheableNo) ? &uncacheable_cursor_ : &cacheable_cursor_;
    if (!reg->valid()) return false;

    const uint64_t aligned_off = align_up_pow2(*cursor, alignment);
    if (aligned_off < *cursor) return false; // overflow
    if (aligned_off > reg->size_bytes || size_bytes > reg->size_bytes - aligned_off) return false;

    *cursor                = aligned_off + size_bytes;
    out_slice.ptr          = static_cast<uint8_t*>(reg->device_ptr) + aligned_off;
    out_slice.offset_bytes = aligned_off;
    out_slice.size_bytes   = size_bytes;
    out_slice.cache_policy = policy;
    out_slice.is_mock      = reg->is_mock;
    return true;
}

bool Gb10DisplayCarveoutPool::write_slice(
    const DisplayCarveoutSlice& slice,
    const void* src_host,
    size_t nbytes
) noexcept {
    if (!backend_ || !slice.valid() || nbytes > slice.size_bytes) return false;
    const DisplayCarveoutRegion& reg =
        (slice.cache_policy == CarveoutCachePolicy::GpuCacheableNo) ? uncacheable_ : cacheable_;
    return backend_->copy_htod(reg, slice.offset_bytes, src_host, nbytes);
}

bool Gb10DisplayCarveoutPool::read_slice(
    void* dst_host,
    const DisplayCarveoutSlice& slice,
    size_t nbytes
) noexcept {
    if (!backend_ || !slice.valid() || nbytes > slice.size_bytes) return false;
    const DisplayCarveoutRegion& reg =
        (slice.cache_policy == CarveoutCachePolicy::GpuCacheableNo) ? uncacheable_ : cacheable_;
    return backend_->copy_dtoh(dst_host, reg, slice.offset_bytes, nbytes);
}

} // namespace ds41::gb10_carveout
