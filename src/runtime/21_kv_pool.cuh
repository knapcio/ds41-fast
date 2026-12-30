// src/runtime/21_kv_pool.cuh — Ds41KvPool allocation, snapshot, rollback, and fork slot management
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/21_kv_pool.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// Ds41KvPool::CudaVmmState — Dynamic libcuda.so.1 CUDA VMM granule backend
// ============================================================================
struct Ds41KvPool::CudaVmmState final : public ds41::kv_vmm::VmmBackend {
#if defined(__linux__)
    using FnCtxGetDevice = CUresult (*)(CUdevice*);
    using FnDevGetAttr   = CUresult (*)(int*, CUdevice_attribute, CUdevice);
    using FnGetGran      = CUresult (*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
    using FnAddrReserve  = CUresult (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
    using FnAddrFree     = CUresult (*)(CUdeviceptr, size_t);
    using FnCreate       = CUresult (*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
    using FnMap          = CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    using FnSetAccess    = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
    using FnUnmap        = CUresult (*)(CUdeviceptr, size_t);
    using FnRelease      = CUresult (*)(CUmemGenericAllocationHandle);

    struct DriverApi {
        void*          lib       = nullptr;
        FnCtxGetDevice ctx_dev   = nullptr;
        FnDevGetAttr   dev_attr  = nullptr;
        FnGetGran      get_gran  = nullptr;
        FnAddrReserve  addr_res  = nullptr;
        FnAddrFree     addr_free = nullptr;
        FnCreate       create    = nullptr;
        FnMap          map       = nullptr;
        FnSetAccess    set_acc   = nullptr;
        FnUnmap        unmap     = nullptr;
        FnRelease      release   = nullptr;
        bool           ready     = false;

        static const DriverApi& get() noexcept {
            static DriverApi api = []() {
                DriverApi a{};
                a.lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
                if (!a.lib) return a;
                a.ctx_dev   = reinterpret_cast<FnCtxGetDevice>(::dlsym(a.lib, "cuCtxGetDevice"));
                a.dev_attr  = reinterpret_cast<FnDevGetAttr>(::dlsym(a.lib, "cuDeviceGetAttribute"));
                a.get_gran  = reinterpret_cast<FnGetGran>(::dlsym(a.lib, "cuMemGetAllocationGranularity"));
                a.addr_res  = reinterpret_cast<FnAddrReserve>(::dlsym(a.lib, "cuMemAddressReserve"));
                a.addr_free = reinterpret_cast<FnAddrFree>(::dlsym(a.lib, "cuMemAddressFree"));
                a.create    = reinterpret_cast<FnCreate>(::dlsym(a.lib, "cuMemCreate"));
                a.map       = reinterpret_cast<FnMap>(::dlsym(a.lib, "cuMemMap"));
                a.set_acc   = reinterpret_cast<FnSetAccess>(::dlsym(a.lib, "cuMemSetAccess"));
                a.unmap     = reinterpret_cast<FnUnmap>(::dlsym(a.lib, "cuMemUnmap"));
                a.release   = reinterpret_cast<FnRelease>(::dlsym(a.lib, "cuMemRelease"));
                a.ready = a.ctx_dev && a.dev_attr && a.get_gran && a.addr_res && a.addr_free &&
                          a.create && a.map && a.set_acc && a.unmap && a.release;
                return a;
            }();
            return api;
        }
    };

    struct GranuleSlot {
        CUmemGenericAllocationHandle handle = 0;
        bool mapped = false;
    };

    CUdevice           dev           = 0;
    size_t             gran          = 0u;
    int                num_bufs      = 0;
    CUmemAllocationProp prop{};
    CUmemAccessDesc    access{};
    cudaStream_t       zero_stream   = nullptr;
    bool               gpu_sync_lost = false;
    bool               quarantined   = false;
    std::array<CUdeviceptr, ds41::kv_vmm::kMaxVmmBufs> va{};
    std::array<size_t, ds41::kv_vmm::kMaxVmmBufs>      va_bytes{};
    std::array<std::vector<GranuleSlot>, ds41::kv_vmm::kMaxVmmBufs> slots{};

    bool init_driver_and_query(size_t& gran_out) noexcept {
        const auto& api = DriverApi::get();
        if (!api.ready) return false;
        // Ensure the CUDA runtime primary context is active on this thread.
        (void)cudaFree(0);
        if (api.ctx_dev(&dev) != CUDA_SUCCESS) return false;
        int supported = 0;
        if (api.dev_attr(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS ||
            supported == 0) {
            return false;
        }
        prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
        access = {};
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        size_t g = 0u;
        if (api.get_gran(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0u) {
            return false;
        }
        gran = g;
        gran_out = g;
        return true;
    }

    // Physical pages that belong to no buffer. map_granule takes these first. They come from vmm_hold_pages at the start,
    // which is optional: it stops at the first failure and after 3 s, when the kernel already has to compact memory for
    // each page. While keep_released is set, unmap_granule puts its pages here.
    std::vector<CUmemGenericAllocationHandle> held;
    bool keep_released = false;
    size_t hold_pages(size_t bytes) noexcept {
        const auto& api = DriverApi::get();
        if (!api.ready || quarantined || gpu_sync_lost || gran == 0u) return 0u;
        try { held.reserve(held.size() + bytes / gran); } catch (...) { return 0u; }
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        size_t got = 0u;
        for (CUmemGenericAllocationHandle h = 0; got + gran <= bytes && std::chrono::steady_clock::now() < until &&
             api.create(&h, gran, &prop, 0ULL) == CUDA_SUCCESS; got += gran) {
            held.push_back(h);
        }
        return got;
    }
    bool drop_held_pages() noexcept { // a page that the driver does not take back stays here for release_all
        held.erase(std::remove_if(held.begin(), held.end(), [](CUmemGenericAllocationHandle h) {
            return DriverApi::get().release(h) == CUDA_SUCCESS;
        }), held.end());
        return held.empty();
    }

    bool reserve_buffers(const ds41::kv_vmm::ElasticKvVmm& st) {
        const auto& api = DriverApi::get();
        if (!api.ready || gran == 0u) return false;
        num_bufs = st.num_bufs();
        held.reserve(st.reserved_va_bytes() / gran + 1u); // unmap_granule must not allocate
        for (int b = 0; b < num_bufs; ++b) {
            const size_t bytes = st.buf_va_bytes(b);
            const size_t ng = st.buf_num_granules(b);
            CUdeviceptr ptr = 0;
            if (api.addr_res(&ptr, bytes, gran, 0, 0ULL) != CUDA_SUCCESS || ptr == 0) {
                release_all();
                return false;
            }
            va[static_cast<size_t>(b)] = ptr;
            va_bytes[static_cast<size_t>(b)] = bytes;
            slots[static_cast<size_t>(b)].assign(ng, GranuleSlot{});
        }
        return true;
    }

    // Phase 1: Physical mapping ONLY (no async CUDA writes queued here!).
    ds41::kv_vmm::GranuleOpResult map_granule(int buf_idx, size_t g, size_t gran_bytes) override {
        using ds41::kv_vmm::GranuleOpResult;
        auto classify_clean_cu_err = [](CUresult rc) noexcept -> GranuleOpResult {
            return (rc == CUDA_ERROR_OUT_OF_MEMORY)
                ? GranuleOpResult::kFailedClean
                : GranuleOpResult::kFailedFatalClean;
        };
        const auto& api = DriverApi::get();
        if (!api.ready || quarantined || gpu_sync_lost ||
            buf_idx < 0 || buf_idx >= num_bufs || gran_bytes != gran) {
            return GranuleOpResult::kFailedFatalClean;
        }
        auto& gs = slots[static_cast<size_t>(buf_idx)];
        if (g >= gs.size() || gs[g].mapped || gs[g].handle != 0) return GranuleOpResult::kFailedFatalClean;
        const CUdeviceptr addr = va[static_cast<size_t>(buf_idx)] + g * gran_bytes;
        CUmemGenericAllocationHandle h = 0;
        if (!held.empty()) {
            h = held.back();
            held.pop_back();
        } else if (const CUresult rc_create = api.create(&h, gran_bytes, &prop, 0ULL); rc_create != CUDA_SUCCESS) {
            return classify_clean_cu_err(rc_create);
        }
        const CUresult rc_map = api.map(addr, gran_bytes, 0u, h, 0ULL);
        if (rc_map != CUDA_SUCCESS) {
            if (api.release(h) == CUDA_SUCCESS) {
                return classify_clean_cu_err(rc_map);
            }
            // Handle release failed: retain handle ownership and escalate to terminal kFailedDirty!
            gs[g].handle = h;
            gs[g].mapped = false;
            quarantined = true;
            return GranuleOpResult::kFailedDirty;
        }
        gs[g].handle = h;
        gs[g].mapped = true;
        const CUresult rc_acc = api.set_acc(addr, gran_bytes, &access, 1u);
        if (rc_acc != CUDA_SUCCESS) {
            if (api.unmap(addr, gran_bytes) == CUDA_SUCCESS) {
                gs[g].mapped = false;
                if (api.release(h) == CUDA_SUCCESS) {
                    gs[g].handle = 0;
                    return classify_clean_cu_err(rc_acc);
                }
            }
            // Partial cleanup failure: preserve ownership evidence and mark terminal dirty!
            quarantined = true;
            return GranuleOpResult::kFailedDirty;
        }
        return GranuleOpResult::kOk;
    }

    // Phase 2: Queue async zero-fill on the engine stream (only after all Phase 1 maps succeed).
    bool zero_granule(int buf_idx, size_t g, size_t gran_bytes) override {
        if (quarantined || gpu_sync_lost || buf_idx < 0 || buf_idx >= num_bufs || gran_bytes != gran) return false;
        const auto& gs = slots[static_cast<size_t>(buf_idx)];
        if (g >= gs.size() || !gs[g].mapped) return false;
        const CUdeviceptr addr = va[static_cast<size_t>(buf_idx)] + g * gran_bytes;
        return cudaMemsetAsync(reinterpret_cast<void*>(addr), 0, gran_bytes, zero_stream) == cudaSuccess;
    }

    bool sync_stream() override {
        if (gpu_sync_lost) return false;
        if (cudaStreamSynchronize(zero_stream) != cudaSuccess) {
            gpu_sync_lost = true;
            quarantined = true;
            return false;
        }
        return true;
    }

    // Preserves `slot.mapped` / `slot.handle` on any partial failure so destroy/recovery never loses handles.
    bool unmap_granule(int buf_idx, size_t g, size_t gran_bytes) override {
        const auto& api = DriverApi::get();
        if (!api.ready || gpu_sync_lost || buf_idx < 0 || buf_idx >= num_bufs || gran_bytes != gran) return false;
        auto& gs = slots[static_cast<size_t>(buf_idx)];
        if (g >= gs.size()) return false;
        auto& sl = gs[g];
        if (!sl.mapped && sl.handle == 0) return false;
        const CUdeviceptr addr = va[static_cast<size_t>(buf_idx)] + g * gran_bytes;
        if (sl.mapped) {
            if (api.unmap(addr, gran_bytes) != CUDA_SUCCESS) {
                quarantined = true;
                return false;
            }
            sl.mapped = false;
        }
        if (sl.handle != 0) {
            if (keep_released && held.size() < held.capacity()) {
                held.push_back(sl.handle);
            } else if (api.release(sl.handle) != CUDA_SUCCESS) {
                quarantined = true;
                return false;
            }
            sl.handle = 0;
        }
        return true;
    }

    // Returns true ONLY if EVERY granule and EVERY VA reservation released cleanly.
    // If GPU synchronization was lost or any unmap/release/addr_free fails, retains all
    // unresolved ownership records intact and returns false for terminal quarantine.
    bool release_all() noexcept {
        if (gpu_sync_lost) {
            quarantined = true;
            return false;
        }
        const auto& api = DriverApi::get();
        bool all_clean = drop_held_pages();
        for (int b = 0; b < ds41::kv_vmm::kMaxVmmBufs; ++b) {
            const size_t ub = static_cast<size_t>(b);
            if (va[ub] == 0) {
                slots[ub].clear();
                va_bytes[ub] = 0u;
                continue;
            }
            if (!api.ready) {
                quarantined = true;
                all_clean = false;
                continue;
            }
            bool buf_granules_clean = true;
            for (size_t g = 0u; g < slots[ub].size(); ++g) {
                auto& sl = slots[ub][g];
                if (sl.mapped) {
                    if (api.unmap(va[ub] + g * gran, gran) == CUDA_SUCCESS) {
                        sl.mapped = false;
                    } else {
                        buf_granules_clean = false;
                    }
                }
                if (!sl.mapped && sl.handle != 0) {
                    if (api.release(sl.handle) == CUDA_SUCCESS) {
                        sl.handle = 0;
                    } else {
                        buf_granules_clean = false;
                    }
                }
            }
            if (!buf_granules_clean) {
                quarantined = true;
                all_clean = false;
                continue;
            }
            if (api.addr_free(va[ub], va_bytes[ub]) != CUDA_SUCCESS) {
                quarantined = true;
                all_clean = false;
                continue;
            }
            slots[ub].clear();
            va[ub] = 0;
            va_bytes[ub] = 0u;
        }
        if (all_clean) {
            num_bufs = 0;
            gran = 0u;
        }
        return all_clean;
    }

    ~CudaVmmState() override {
        if (!gpu_sync_lost && !quarantined) {
            (void)release_all();
        }
    }
#else
    bool gpu_sync_lost = false;
    bool quarantined = false;
    bool init_driver_and_query(size_t&) noexcept { return false; }
    bool reserve_buffers(const ds41::kv_vmm::ElasticKvVmm&) { return false; }
    ds41::kv_vmm::GranuleOpResult map_granule(int, size_t, size_t) override {
        return ds41::kv_vmm::GranuleOpResult::kFailedClean;
    }
    bool zero_granule(int, size_t, size_t) override { return false; }
    bool sync_stream() override { return false; }
    bool unmap_granule(int, size_t, size_t) override { return false; }
    std::vector<int> held;
    bool keep_released = false;
    size_t hold_pages(size_t) noexcept { return 0u; }
    bool drop_held_pages() noexcept { return true; }
    bool release_all() noexcept { return !gpu_sync_lost && !quarantined; }
    ~CudaVmmState() override = default;
#endif
};

// Process-lifetime quarantine for any CudaVmmState whose GPU stream sync failed or whose
// cuMemUnmap/cuMemRelease/cuMemAddressFree did not complete cleanly, preventing destructor
// cleanup from unmapping unresolved GPU writes or dropping ownership records.
void Ds41KvPool::quarantine_vmm_state_(std::unique_ptr<CudaVmmState> st) noexcept {
    if (!st) return;
    st->quarantined = true;
    try {
        static std::mutex q_mu;
        static std::vector<std::unique_ptr<CudaVmmState>> q_states;
        std::lock_guard<std::mutex> lk(q_mu);
        q_states.push_back(std::move(st));
    } catch (...) {
        // Intentional leak on OOM during quarantine: CUDA context / process teardown reclaims safely.
        (void)st.release();
    }
}

static bool kv_vmm_read_proc_memavailable_mib(uint64_t& out_mib) noexcept {
    return ds41::kv_vmm::read_proc_memavailable_mib_noalloc(out_mib);
}

// ============================================================================
// Ds41KvPool Implementation
// ============================================================================

Ds41KvPool::Ds41KvPool() = default;

Ds41KvPool::~Ds41KvPool() {
    destroy();
}

void Ds41KvPool::set_vmm_gpu_sync_lost() noexcept {
    gpu_sync_lost_ = true;
    vmm_faulted_ = true;
    vmm_state_.set_gpu_sync_lost();
    if (vmm_cuda_) {
        vmm_cuda_->gpu_sync_lost = true;
        vmm_cuda_->quarantined = true;
    }
}

bool Ds41KvPool::vmm_destroy_(bool force_preserve) noexcept {
    const bool prior_sync_lost =
        force_preserve || gpu_sync_lost_ || vmm_state_.gpu_sync_lost() ||
        (vmm_cuda_ && vmm_cuda_->gpu_sync_lost);
    const bool has_vmm_cuda = static_cast<bool>(vmm_cuda_);
    const bool need_sync = has_vmm_cuda || vmm_enabled_;
    const auto td = ds41::kv_vmm::resolve_vmm_teardown(
        has_vmm_cuda,
        prior_sync_lost,
        [&]() noexcept -> bool {
            if (!need_sync) return true;
            // Synchronize stream_ (including nullptr, which is CUDA's valid default stream).
            return cudaStreamSynchronize(stream_) == cudaSuccess;
        },
        [&]() noexcept -> bool {
            return !vmm_cuda_ || vmm_cuda_->release_all();
        });
    if (vmm_cuda_) {
        if (td.preserve_transfer_buffers) {
            vmm_cuda_->gpu_sync_lost = true;
            vmm_cuda_->quarantined = true;
        }
        if (td.quarantine_vmm) {
            quarantine_vmm_state_(std::move(vmm_cuda_));
        } else {
            vmm_cuda_.reset();
        }
    }
    if (vmm_enabled_) {
        // VMM-backed pointers were freed via cuMemAddressFree (or quarantined) — never pass to cudaFree!
        d_comp_kv_fp4_pool_  = nullptr;
        d_idx_k_packed_pool_ = nullptr;
        d_comp_kv_pool_      = nullptr;
        d_idx_k_pool_        = nullptr;
    }
    vmm_state_.clear();
    vmm_enabled_ = false;
    vmm_faulted_ = false;
    gpu_sync_lost_ = td.preserve_transfer_buffers || prior_sync_lost;
    fixed_bytes_ = 0u;
    vmm_cfg_ = {};
    return gpu_sync_lost_;
}

bool Ds41KvPool::init(int max_slots, int kv_pool_tokens, int num_layers, int max_model_len, cudaStream_t stream) {
    destroy();
    if (gpu_sync_lost_) return false;
    if (max_slots <= 0 || kv_pool_tokens <= 0 || num_layers <= 0 || max_model_len <= 0) return false;

    max_slots_ = max_slots;
    num_layers_ = num_layers;
    kv_pool_tokens_ = kv_pool_tokens;
    stream_ = stream;
    const bool packed_only = kv_layout::kv_packed_only_from_env();
    const auto layout = kv_layout::kv_pool_layout(
        max_slots, kv_pool_tokens, num_layers, max_model_len, packed_only);
    total_pages_ = layout.pages;
    max_pages_per_slot_ = layout.pages_per_slot;

    const auto vcfg = ds41::kv_vmm::Config::from_env();

    auto alloc_z = [&](auto** ptr, size_t bytes) -> bool {
        if (cudaMalloc(reinterpret_cast<void**>(ptr), bytes) != cudaSuccess) return false;
        if (cudaMemset(*ptr, 0, bytes) != cudaSuccess) return false;
        allocated_bytes_ += bytes;
        return true;
    };

    static_assert(sizeof(__nv_bfloat16) == sizeof(uint16_t));
    if (vcfg.enabled) {
        auto vcuda = std::make_unique<CudaVmmState>();
        size_t gran = 0u;
        if (!vcuda->init_driver_and_query(gran)) {
            std::fprintf(stderr, "[ds41_kv_vmm] FATAL: DS41_KV_VMM=1 requested but CUDA VMM is unavailable on this device/driver (set DS41_KV_VMM=0 to disable VMM)\n");
            destroy();
            return false;
        }
        std::array<size_t, ds41::kv_vmm::kMaxVmmBufs> pbytes{};
        int nbufs = 2;
        pbytes[0] = static_cast<size_t>(kKvPageTokens) * kKvEntryBytes;
        pbytes[1] = sizeof(ds41::longctx::PackedIndexPage);
        if (!packed_only) {
            pbytes[2] = static_cast<size_t>(kKvPageTokens) * kHeadDim * sizeof(uint16_t);
            pbytes[3] = static_cast<size_t>(kKvPageTokens) * kIndexHeadDim * sizeof(uint16_t);
            nbufs = 4;
        }
        // Attach vmm_cuda_ BEFORE reserve_buffers so any partial VA reservation failure
        // whose cleanup fails is routed through vmm_destroy_() -> quarantine_vmm_state_().
        vmm_cuda_ = std::move(vcuda);
        if (!vmm_state_.init(total_pages_, vcfg.slab_pages, gran, nbufs, pbytes.data()) ||
            !vmm_cuda_->reserve_buffers(vmm_state_)) {
            std::fprintf(stderr, "[ds41_kv_vmm] FATAL: failed to reserve contiguous VMM VA space (pages=%d, gran=%zu)\n",
                         total_pages_, gran);
            destroy();
            return false;
        }
        vmm_cfg_ = vcfg;
        vmm_enabled_ = true;
#if defined(__linux__)
        d_comp_kv_fp4_pool_  = reinterpret_cast<uint8_t*>(vmm_cuda_->va[0]);
        d_idx_k_packed_pool_ = reinterpret_cast<ds41::longctx::PackedIndexPage*>(vmm_cuda_->va[1]);
        if (!packed_only) {
            d_comp_kv_pool_  = reinterpret_cast<__nv_bfloat16*>(vmm_cuda_->va[2]);
            d_idx_k_pool_    = reinterpret_cast<__nv_bfloat16*>(vmm_cuda_->va[3]);
        }
#endif
        // Fixed (non-paged) buffers stay regular cudaMalloc (~383 MiB total at 64 slots)
        if (!alloc_z(&d_win_ring_, layout.win) ||
            !alloc_z(&d_page_tables_, layout.tables) ||
            !alloc_z(&d_carry_ckv_, layout.carry) ||
            !alloc_z(&d_carry_cscore_, layout.carry) ||
            !alloc_z(&d_carry_pos_, layout.carry_pos) ||
            !alloc_z(&d_snap_win_ring_, layout.snap_win) ||
            !alloc_z(&d_snap_carry_ckv_, layout.carry) ||
            !alloc_z(&d_snap_carry_cscore_, layout.carry) ||
            !alloc_z(&d_snap_carry_pos_, layout.carry_pos) ||
            !alloc_z(&d_slot_snap_base_, layout.slot_int) ||
            !alloc_z(&d_slot_swa_src_, layout.slot_int) ||
            !alloc_z(&d_spec_even_ckv_, layout.spec_even) ||
            !alloc_z(&d_spec_even_cscore_, layout.spec_even) ||
            !alloc_z(&d_spec_even_pos_, layout.spec_even_pos)) {
            destroy();
            return false;
        }
        fixed_bytes_ = allocated_bytes_;

        // Map initial warm boot slabs (e.g. 4 slabs = 8192 pages = ~178 MiB packed).
        const int init_n = std::max(1, std::min(vmm_cfg_.init_slabs, vmm_state_.num_slabs()));
        std::vector<int32_t> init_slabs;
        init_slabs.reserve(static_cast<size_t>(init_n));
        for (int s = 0; s < init_n; ++s) init_slabs.push_back(s);
        if (vmm_map_slabs(init_slabs, vmm_min_free_ram_mib_, stream_) != ds41::kv_vmm::MapResult::kOk) {
            uint64_t avail_mib = 0ULL;
            (void)kv_vmm_read_proc_memavailable_mib(avail_mib);
            std::fprintf(stderr, "[ds41_kv_vmm] FATAL: failed to map initial %d VMM slabs (MemAvailable=%llu MiB, floor=%llu MiB)\n",
                         init_n, static_cast<unsigned long long>(avail_mib),
                         static_cast<unsigned long long>(vmm_min_free_ram_mib_));
            destroy();
            return false;
        }
    } else {
        // Without VMM nothing counts this memory, so no sorted pages wait for the packed weights beside it.
        if (!ds41::page_kinds::give_back_rest()) {
            destroy();
            return false;
        }
        if (!alloc_z(&d_win_ring_, layout.win) ||
            (layout.comp && !alloc_z(&d_comp_kv_pool_, layout.comp)) ||
            !alloc_z(&d_comp_kv_fp4_pool_, layout.comp_fp4) ||
            (layout.idx && !alloc_z(&d_idx_k_pool_, layout.idx)) ||
            !alloc_z(&d_idx_k_packed_pool_, layout.idx_packed) ||
            !alloc_z(&d_page_tables_, layout.tables) ||
            !alloc_z(&d_carry_ckv_, layout.carry) ||
            !alloc_z(&d_carry_cscore_, layout.carry) ||
            !alloc_z(&d_carry_pos_, layout.carry_pos) ||
            !alloc_z(&d_snap_win_ring_, layout.snap_win) ||
            !alloc_z(&d_snap_carry_ckv_, layout.carry) ||
            !alloc_z(&d_snap_carry_cscore_, layout.carry) ||
            !alloc_z(&d_snap_carry_pos_, layout.carry_pos) ||
            !alloc_z(&d_slot_snap_base_, layout.slot_int) ||
            !alloc_z(&d_slot_swa_src_, layout.slot_int) ||
            !alloc_z(&d_spec_even_ckv_, layout.spec_even) ||
            !alloc_z(&d_spec_even_cscore_, layout.spec_even) ||
            !alloc_z(&d_spec_even_pos_, layout.spec_even_pos) ||
            allocated_bytes_ != layout.bytes()) {
            destroy();
            return false;
        }
    }
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_slot_swa_src_), layout.slot_int, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void**>(&h_page_tables_), layout.tables, cudaHostAllocDefault) != cudaSuccess) {
        destroy();
        return false;
    }
    std::memset(h_page_tables_, 0xFF, layout.tables);
    ds41::p17g::init_slot_swa_src(h_slot_swa_src_, max_slots_);
    if (cudaMemcpy(d_slot_swa_src_, h_slot_swa_src_, layout.slot_int, cudaMemcpyHostToDevice) != cudaSuccess) {
        destroy();
        return false;
    }

    (void)cudaMemset(d_page_tables_, 0xFF, layout.tables);  // -1 sentinel
    (void)cudaMemset(d_carry_pos_, 0xFF, layout.carry_pos);  // -1 sentinel
    (void)cudaMemset(d_snap_carry_pos_, 0xFF, layout.carry_pos);
    (void)cudaMemset(d_slot_snap_base_, 0xFF, layout.slot_int);
    (void)cudaMemset(d_spec_even_pos_, 0xFF, layout.spec_even_pos);

    slot_seq_len_.assign(static_cast<size_t>(max_slots_), 0);
    slot_reset_epoch_.assign(static_cast<size_t>(max_slots_), 0ULL);
    slot_comp_len_.assign(static_cast<size_t>(max_slots_), {0, 0, 0, 0});
    slot_snap_valid_.assign(static_cast<size_t>(max_slots_), 0u);
    slot_snap_base_pos_.assign(static_cast<size_t>(max_slots_), -1);
    slot_snap_k_.assign(static_cast<size_t>(max_slots_), 0);
    slot_h2d_pending_.assign(static_cast<size_t>(max_slots_), 0u);
    slot_staged_active_.assign(static_cast<size_t>(max_slots_), 0u);
    slot_staged_span_.assign(static_cast<size_t>(max_slots_), ds41::staged_swa::StagedSlotSpan{});
    staged_spec_active_ = false;
    active_staged_slots_ = 0;
    active_spec_snapshots_ = 0;
    batched_snapshot_calls_ = 0;
    batched_snapshot_slots_ = 0;
    legacy_snapshot_calls_ = 0;
    host_page_tables_.resize(static_cast<size_t>(max_slots_));
    for (int s = 0; s < max_slots_; ++s) {
        for (int src = 0; src < kNumKvSources; ++src) {
            host_page_tables_[s][src].clear();
            if (vmm_enabled_) {
                // Pre-reserve bounded host page-table capacity once at init (<= layout.tables, ~8 MiB at 64 slots)
                // so post-dispatch demand allocation NEVER throws std::bad_alloc mid-step!
                host_page_tables_[s][src].reserve(static_cast<size_t>(max_pages_per_slot_));
            }
        }
    }
    if (!vmm_enabled_) {
        free_pages_.resize(static_cast<size_t>(total_pages_));
        for (int p = 0; p < total_pages_; ++p) {
            free_pages_[static_cast<size_t>(p)] = total_pages_ - 1 - p; // pop_back allocates 0, 1, 2...
        }
    }
    return true;
}

ds41::kv_vmm::MapResult Ds41KvPool::vmm_map_slabs(
    const std::vector<int32_t>& slabs,
    uint64_t floor_mib,
    cudaStream_t stream,
    std::chrono::steady_clock::time_point until
) {
    if (!vmm_enabled_ || !vmm_cuda_ || vmm_faulted_) {
        vmm_last_map_diag_ = ds41::kv_vmm::MapDiag{};
        vmm_last_map_diag_.floor_mib = floor_mib;
        vmm_last_map_diag_.reason = ds41::kv_vmm::MapRejectReason::kFaulted;
        return ds41::kv_vmm::MapResult::kFatal;
    }

    const cudaStream_t s = (stream != nullptr) ? stream : stream_;
#if defined(__linux__)
    vmm_cuda_->zero_stream = s;
#endif
    vmm_cuda_->keep_released = true;
    const size_t held_bytes = vmm_cuda_->held.size() * vmm_state_.gran_bytes();
    const ds41::kv_vmm::MapResult mr = ds41::kv_vmm::map_slabs_with_diag(
        vmm_state_,
        *vmm_cuda_,
        slabs,
        held_bytes,
        floor_mib,
        until,
        [](uint64_t& mib) { return kv_vmm_read_proc_memavailable_mib(mib); },
        [&]() {
            vmm_cuda_->keep_released = false;
            return vmm_cuda_->drop_held_pages();
        },
        [&]() { return vmm_unmap_slabs(slabs, s); },
        vmm_last_map_diag_
    );
    vmm_cuda_->keep_released = false;
    if (mr == ds41::kv_vmm::MapResult::kFatal) vmm_faulted_ = true;
    return mr;
}

size_t Ds41KvPool::vmm_hold_pages(size_t bytes) noexcept {
    return vmm_enabled_ && vmm_cuda_ && !vmm_faulted_ ? vmm_cuda_->hold_pages(bytes) : 0u;
}

bool Ds41KvPool::vmm_drop_held_pages() noexcept {
    if (vmm_cuda_ && !vmm_cuda_->drop_held_pages()) vmm_faulted_ = true;
    return !vmm_faulted_;
}

size_t Ds41KvPool::vmm_held_pages() const noexcept { return vmm_cuda_ ? vmm_cuda_->held.size() : 0u; }

bool Ds41KvPool::vmm_validate_shrink_slabs(const std::vector<int32_t>& slabs) const noexcept {
    if (!vmm_enabled_ || !vmm_cuda_ || vmm_faulted_ || has_active_fork()) return false;
    return vmm_state_.validate_shrink_slabs(slabs);
}

bool Ds41KvPool::vmm_unmap_slabs(const std::vector<int32_t>& slabs, cudaStream_t stream) {
    if (!vmm_enabled_ || !vmm_cuda_ || vmm_faulted_) return false;
    if (slabs.empty()) return true;
    const cudaStream_t s = (stream != nullptr) ? stream : stream_;
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        set_vmm_gpu_sync_lost();
        return false;
    }
    if (stream_ != nullptr && stream_ != s && cudaStreamSynchronize(stream_) != cudaSuccess) {
        set_vmm_gpu_sync_lost();
        return false;
    }
    if (!vmm_state_.unmap_slabs(slabs, *vmm_cuda_) || !vmm_cuda_->drop_held_pages()) {
        vmm_faulted_ = true;
        return false;
    }
    return true;
}

bool Ds41KvPool::ensure_vmm_local_free_pages_(int need_free, cudaStream_t stream) {
    if (!vmm_enabled_) return free_mapped_pages_() >= need_free;
    if (vmm_faulted_) return false;
    if (free_mapped_pages_() >= need_free) return true;
    if (!vmm_auto_grow_) return false; // TP4 mode grows strictly via lockstep CMD_KV_VMM_SYNC + vote!
    std::vector<int32_t> to_map;
    vmm_state_.select_slabs_to_map(need_free, vmm_cfg_.headroom_slabs, to_map);
    if (!to_map.empty()) {
        const auto mr = vmm_map_slabs(to_map, vmm_min_free_ram_mib_, stream);
        if (mr == ds41::kv_vmm::MapResult::kOk) return free_mapped_pages_() >= need_free;
        if (mr == ds41::kv_vmm::MapResult::kFatal) return false;
    }
    // Retry without extra headroom (fresh MemAvailable read happens inside vmm_map_slabs!).
    vmm_state_.select_slabs_to_map(need_free, 0, to_map);
    if (!to_map.empty()) {
        const auto mr = vmm_map_slabs(to_map, vmm_min_free_ram_mib_, stream);
        if (mr == ds41::kv_vmm::MapResult::kOk) return free_mapped_pages_() >= need_free;
    }
    return false;
}

void Ds41KvPool::destroy(bool force_preserve) {
    csa2_certs_.reset();
    const bool preserve_transfer_buffers = vmm_destroy_(force_preserve);
    auto freep = [preserve_transfer_buffers](auto*& p) {
        if (p) {
            if (!preserve_transfer_buffers) cudaFree(p);
            p = nullptr;
        }
    };
    freep(d_win_ring_);
    freep(d_comp_kv_pool_);
    freep(d_comp_kv_fp4_pool_);
    freep(d_idx_k_pool_);
    freep(d_idx_k_packed_pool_);
    freep(d_page_tables_);
    freep(d_carry_ckv_);
    freep(d_carry_cscore_);
    freep(d_carry_pos_);
    freep(d_snap_win_ring_);
    freep(d_snap_carry_ckv_);
    freep(d_snap_carry_cscore_);
    freep(d_snap_carry_pos_);
    freep(d_slot_snap_base_);
    freep(d_slot_swa_src_);
    if (h_slot_swa_src_) {
        if (!preserve_transfer_buffers) cudaFreeHost(h_slot_swa_src_);
        h_slot_swa_src_ = nullptr;
    }
    if (h_page_tables_) {
        if (!preserve_transfer_buffers) cudaFreeHost(h_page_tables_);
        h_page_tables_ = nullptr;
    }
    stream_ = nullptr;
    freep(d_spec_even_ckv_);
    freep(d_spec_even_cscore_);
    freep(d_spec_even_pos_);
    freep(d_staged_win_);
    freep(d_staged_even_ckv_);
    freep(d_staged_even_cscore_);
    freep(d_staged_even_pos_);
    freep(d_staged_even_slot_);
    staged_allocated_bytes_ = 0;
    staged_spec_active_ = false;
    active_staged_slots_ = 0;
    slot_staged_active_.clear();
    slot_staged_span_.clear();
    for (auto& r : rr_) freep(r.d_ids);
    rr_.clear();
    rr_armed_ = 0;
    page_shares_.clear();
    slot_seq_len_.clear();
    slot_reset_epoch_.clear();
    slot_comp_len_.clear();
    slot_snap_valid_.clear();
    slot_snap_base_pos_.clear();
    slot_snap_k_.clear();
    slot_h2d_pending_.clear();
    host_page_tables_.clear();
    free_pages_.clear();
    max_slots_ = num_layers_ = kv_pool_tokens_ = total_pages_ = max_pages_per_slot_ = active_spec_snapshots_ = 0;
    allocated_bytes_ = 0;
    batched_snapshot_calls_ = 0;
    batched_snapshot_slots_ = 0;
    legacy_snapshot_calls_ = 0;
    num_active_forks_ = 0;
    for (auto& fk : forks_) {
        fk = ForkSlotEntry{};
        fk.shared_pages.fill(0);
        fk.cow_page_idx.fill(-1);
    }
}

bool Ds41KvPool::reset_slot(int slot_id, cudaStream_t stream) {
    if (slot_id < 0 || slot_id >= max_slots_) return false;
    csa2_certs_.invalidate_slot(slot_id);
    if (gpu_sync_lost_ || (vmm_enabled_ && vmm_faulted_)) return false;
    const cudaStream_t s = (stream != nullptr) ? stream : stream_;
    const bool touches_forks =
        (num_active_forks_ > 0) &&
        (slot_id == forks_[0].src_slot || find_fork_index_by_dst(slot_id) >= 0);
    // Establish GPU fence BEFORE any fork cleanup, page release, or pinned H2D overwrite!
    bool need_sync = (h_page_tables_ != nullptr && slot_h2d_pending_[slot_id]) || touches_forks;
    bool ok = true;
    if (need_sync) {
        if (cudaStreamSynchronize(s) != cudaSuccess) {
            // Unresolved GPU fence across BOTH VMM and legacy backends: quarantine BEFORE fork
            // cleanup, clearing pending flags, recycling physical pages, or mutating pinned storage!
            set_vmm_gpu_sync_lost();
            return false;
        }
        std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u);
    }
    if (touches_forks) {
        if (!finish_fork_slots(forks_[0].src_slot, -1, s)) {
            set_vmm_gpu_sync_lost();
            return false;
        }
    }
    disarm_resume_redirect(slot_id);
    slot_seq_len_[slot_id] = 0;
    slot_reset_epoch_[slot_id] += 1ULL;
    const size_t row_bytes = static_cast<size_t>(max_pages_per_slot_) * sizeof(int32_t);
    for (int src = 0; src < kNumKvSources; ++src) {
        slot_comp_len_[slot_id][src] = 0;
        for (int32_t pg : host_page_tables_[slot_id][src]) {
            if (pg >= 0) release_page_(pg);
        }
        host_page_tables_[slot_id][src].clear();
        const size_t row_off = static_cast<size_t>(slot_id * kNumKvSources + src) * max_pages_per_slot_;
        if (h_page_tables_ != nullptr) {
            std::memset(h_page_tables_ + row_off, 0xFF, row_bytes);
        }
        int32_t* d_row = d_page_tables_ + row_off;
        if (cudaMemsetAsync(d_row, 0xFF, row_bytes, s) != cudaSuccess) ok = false;
    }
    if (cudaMemsetAsync(d_carry_pos_ + slot_id * 3, 0xFF, 3 * sizeof(int32_t), s) != cudaSuccess) ok = false;
    if (cudaMemsetAsync(d_snap_carry_pos_ + slot_id * 3, 0xFF, 3 * sizeof(int32_t), s) != cudaSuccess) ok = false;
    if (cudaMemsetAsync(d_slot_snap_base_ + slot_id, 0xFF, sizeof(int32_t), s) != cudaSuccess) ok = false;
    if (h_slot_swa_src_ != nullptr && d_slot_swa_src_ != nullptr) {
        h_slot_swa_src_[slot_id] = static_cast<int32_t>(slot_id);
        if (cudaMemcpyAsync(d_slot_swa_src_ + slot_id, h_slot_swa_src_ + slot_id,
                            sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess) {
            ok = false;
        }
    }
    if (cudaMemsetAsync(d_spec_even_pos_ + static_cast<size_t>(slot_id) * 3 * kMaxSpecEvenSlots,
                        0xFF, 3 * kMaxSpecEvenSlots * sizeof(int32_t), s) != cudaSuccess) {
        ok = false;
    }
    if (slot_snap_valid_[slot_id]) {
        slot_snap_valid_[slot_id] = 0u;
        if (active_spec_snapshots_ > 0) --active_spec_snapshots_;
    }
    if (static_cast<size_t>(slot_id) < slot_staged_active_.size() && slot_staged_active_[slot_id]) {
        slot_staged_active_[slot_id] = 0u;
        slot_staged_span_[slot_id] = ds41::staged_swa::StagedSlotSpan{};
        if (active_staged_slots_ > 0) --active_staged_slots_;
        if (active_staged_slots_ == 0) staged_spec_active_ = false;
    }
    slot_snap_base_pos_[slot_id] = -1;
    slot_snap_k_[slot_id] = 0;
    return ok;
}

bool Ds41KvPool::ensure_staged_spec_buffers() {
    if (d_staged_win_ && d_staged_even_ckv_ && d_staged_even_cscore_ &&
        d_staged_even_pos_ && d_staged_even_slot_) {
        return true;
    }
    if (num_layers_ <= 0) return false;
    const size_t win_b  = ds41::staged_swa::staged_win_bytes(num_layers_);
    const size_t vec_b  = ds41::staged_swa::staged_even_vec_bytes();
    const size_t meta_b = ds41::staged_swa::staged_even_meta_bytes();
    __nv_bfloat16* win = nullptr;
    float* e_ckv = nullptr;
    float* e_csc = nullptr;
    int32_t* e_pos = nullptr;
    int32_t* e_sl  = nullptr;
    auto fail = [&]() -> bool {
        if (win) cudaFree(win);
        if (e_ckv) cudaFree(e_ckv);
        if (e_csc) cudaFree(e_csc);
        if (e_pos) cudaFree(e_pos);
        if (e_sl) cudaFree(e_sl);
        return false;
    };
    if (cudaMalloc(reinterpret_cast<void**>(&win), win_b) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&e_ckv), vec_b) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&e_csc), vec_b) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&e_pos), meta_b) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&e_sl), meta_b) != cudaSuccess) {
        return fail();
    }
    if (cudaMemset(win, 0, win_b) != cudaSuccess ||
        cudaMemset(e_ckv, 0, vec_b) != cudaSuccess ||
        cudaMemset(e_csc, 0, vec_b) != cudaSuccess ||
        cudaMemset(e_pos, 0xFF, meta_b) != cudaSuccess ||
        cudaMemset(e_sl, 0xFF, meta_b) != cudaSuccess) {
        return fail();
    }
    d_staged_win_         = win;
    d_staged_even_ckv_    = e_ckv;
    d_staged_even_cscore_ = e_csc;
    d_staged_even_pos_    = e_pos;
    d_staged_even_slot_   = e_sl;
    staged_allocated_bytes_ = ds41::staged_swa::staged_total_bytes(num_layers_);
    return true;
}

bool Ds41KvPool::begin_staged_spec_pass(
    const int32_t* batch_slot_ids,
    const int32_t* batch_positions,
    int M,
    const int32_t* snap_slot_ids,
    const int32_t* snap_ks,
    int B_snap,
    cudaStream_t stream
) {
    if (staged_spec_active_ || active_staged_slots_ != 0 || has_active_fork() ||
        gpu_sync_lost_ || (vmm_enabled_ && vmm_faulted_)) {
        return false;
    }
    if (num_layers_ <= 0 || max_slots_ <= 0 ||
        !d_win_ring_ || !d_carry_ckv_ || !d_carry_cscore_ || !d_carry_pos_ ||
        !d_snap_carry_ckv_ || !d_snap_carry_cscore_ || !d_snap_carry_pos_) {
        return false;
    }
    std::vector<ds41::staged_swa::StagedSlotSpan> spans;
    if (!ds41::staged_swa::validate_and_plan_staged_pass(
            batch_slot_ids, batch_positions, M, snap_slot_ids, snap_ks, B_snap,
            max_slots_, slot_seq_len_.data(), has_active_fork(), spans)) {
        return false;
    }
    if (!ensure_staged_spec_buffers()) return false;

    // Snapshot pre-pass 2:1 odd-token carry state for all slots with row_count > 1 (or snap_ks).
    // Live SWA ring is untouched during forward, so no ring snapshot kernel is needed.
    std::vector<int32_t> carry_slots;
    carry_slots.reserve(spans.size());
    for (const auto& sp : spans) {
        if (sp.has_spec_snap || sp.row_count > 1) carry_slots.push_back(sp.slot_id);
    }
    for (size_t off = 0; off < carry_slots.size(); off += ds41::multislot_sync::kMaxBatchSnapSlots) {
        ds41::multislot_sync::SpecSnapshotBatchMeta meta{};
        const int cnt = static_cast<int>(std::min<size_t>(
            carry_slots.size() - off, static_cast<size_t>(ds41::multislot_sync::kMaxBatchSnapSlots)));
        meta.count = cnt;
        for (int i = 0; i < cnt; ++i) {
            meta.items[i].slot_id = carry_slots[off + static_cast<size_t>(i)];
        }
        rt_kv_staged_snapshot_carry_kernel<<<cnt, 256, 0, stream>>>(
            d_carry_ckv_, d_carry_cscore_, d_carry_pos_,
            d_snap_carry_ckv_, d_snap_carry_cscore_, d_snap_carry_pos_,
            meta);
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    for (const auto& sp : spans) {
        slot_staged_active_[static_cast<size_t>(sp.slot_id)] = 1u;
        slot_staged_span_[static_cast<size_t>(sp.slot_id)] = sp;
        ++active_staged_slots_;
        if (sp.has_spec_snap || sp.row_count > 1) {
            if (!slot_snap_valid_[static_cast<size_t>(sp.slot_id)]) {
                slot_snap_valid_[static_cast<size_t>(sp.slot_id)] = 1u;
                ++active_spec_snapshots_;
            }
            slot_snap_base_pos_[static_cast<size_t>(sp.slot_id)] = sp.base_pos;
            slot_snap_k_[static_cast<size_t>(sp.slot_id)] = sp.row_count - 1;
        }
    }
    staged_spec_active_ = true;
    ++batched_snapshot_calls_;
    batched_snapshot_slots_ += static_cast<uint64_t>(spans.size());
    return true;
}

bool Ds41KvPool::snapshot_slot_for_spec(int slot_id, int max_draft_k, cudaStream_t stream) {
    if (staged_spec_active_ || slot_id < 0 || slot_id >= max_slots_ || max_draft_k < 0 || max_draft_k > kv_layout::kMaxCopyK) return false;
    const int base_pos = slot_seq_len_[slot_id];
    const int snap_cnt = std::min(kMaxSpecSnapRing, max_draft_k + 1);

    // 1. Snapshot SWA ring slots `(base_pos + 0 .. base_pos + max_draft_k) & 127` across all layers
    rt_kv_win_ring_snapshot_kernel<<<dim3((kHeadDim + 255) / 256, num_layers_, snap_cnt), 256, 0, stream>>>(
        d_win_ring_, d_snap_win_ring_, slot_id, base_pos, snap_cnt, num_layers_);

    // 2. Snapshot pre-verify 2:1 odd-token carry state (sources 0, 1, 2)
    const size_t carry_slot_elems = 3u * kHeadDim;
    const size_t carry_off = static_cast<size_t>(slot_id) * carry_slot_elems;
    if (cudaMemcpyAsync(d_snap_carry_ckv_ + carry_off, d_carry_ckv_ + carry_off,
                        carry_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_snap_carry_cscore_ + carry_off, d_carry_cscore_ + carry_off,
                        carry_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_snap_carry_pos_ + slot_id * 3, d_carry_pos_ + slot_id * 3,
                        3 * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return false;
    }

    // 3. Arm verify-batch even-token recording for this slot
    const int32_t base_i32 = static_cast<int32_t>(base_pos);
    if (cudaMemcpyAsync(d_slot_snap_base_ + slot_id, &base_i32, sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemsetAsync(d_spec_even_pos_ + static_cast<size_t>(slot_id) * 3 * kMaxSpecEvenSlots,
                        0xFF, 3 * kMaxSpecEvenSlots * sizeof(int32_t), stream) != cudaSuccess) {
        return false;
    }

    if (!slot_snap_valid_[slot_id]) {
        slot_snap_valid_[slot_id] = 1u;
        ++active_spec_snapshots_;
    }
    slot_snap_base_pos_[slot_id] = base_pos;
    slot_snap_k_[slot_id] = max_draft_k;
    ++legacy_snapshot_calls_;
    return cudaGetLastError() == cudaSuccess;
}

bool Ds41KvPool::snapshot_slots_for_spec_batch(
    const int32_t* slot_ids,
    const int32_t* max_draft_ks,
    int count,
    cudaStream_t stream
) {
    if (count == 0) return true;
    if (staged_spec_active_ || count < 0 || !slot_ids || !max_draft_ks || num_layers_ <= 0 || max_slots_ <= 0 ||
        !d_win_ring_ || !d_snap_win_ring_ ||
        !d_carry_ckv_ || !d_carry_cscore_ || !d_carry_pos_ ||
        !d_snap_carry_ckv_ || !d_snap_carry_cscore_ || !d_snap_carry_pos_ ||
        !d_slot_snap_base_ || !d_spec_even_pos_) {
        return false;
    }

    ds41::multislot_sync::SpecSnapshotSlotPlan fixed_plan[128];
    std::vector<ds41::multislot_sync::SpecSnapshotSlotPlan> dyn_plan;
    const ds41::multislot_sync::SpecSnapshotSlotPlan* plan_ptr = nullptr;
    int plan_count = 0;

    if (max_slots_ <= 128) {
        if (!ds41::multislot_sync::pack_spec_snapshot_plan_fixed(
                slot_ids, max_draft_ks, count, max_slots_, slot_seq_len_.data(),
                fixed_plan, 128, plan_count)) {
            return false;
        }
        plan_ptr = fixed_plan;
    } else {
        if (!ds41::multislot_sync::build_spec_snapshot_plan(
                slot_ids, max_draft_ks, count, max_slots_, slot_seq_len_.data(), dyn_plan)) {
            return false;
        }
        plan_ptr = dyn_plan.data();
        plan_count = static_cast<int>(dyn_plan.size());
    }
    if (plan_count <= 0) return true;

    uint64_t submitted_slots = 0;
    for (int off = 0; off < plan_count; off += ds41::multislot_sync::kMaxBatchSnapSlots) {
        const auto meta = ds41::multislot_sync::pack_spec_snapshot_chunk(plan_ptr, off, plan_count);
        if (meta.count <= 0) continue;
        rt_kv_spec_snapshot_batch_kernel<<<dim3(num_layers_ + 1, meta.count, 1), 256, 0, stream>>>(
            d_win_ring_, d_snap_win_ring_,
            d_carry_ckv_, d_carry_cscore_, d_carry_pos_,
            d_snap_carry_ckv_, d_snap_carry_cscore_, d_snap_carry_pos_,
            d_slot_snap_base_, d_spec_even_pos_,
            meta, num_layers_);
        if (cudaGetLastError() != cudaSuccess) {
            if (submitted_slots > 0) {
                ++batched_snapshot_calls_;
                batched_snapshot_slots_ += submitted_slots;
            }
            return false;
        }
        // Commit host snapshot metadata per successfully submitted chunk so host state
        // stays consistent with submitted device snapshots even on multi-chunk failure.
        for (int i = 0; i < meta.count; ++i) {
            const auto& p = plan_ptr[off + i];
            if (!slot_snap_valid_[p.slot_id]) {
                slot_snap_valid_[p.slot_id] = 1u;
                ++active_spec_snapshots_;
            }
            slot_snap_base_pos_[p.slot_id] = p.base_pos;
            slot_snap_k_[p.slot_id] = p.last_k;
        }
        submitted_slots += static_cast<uint64_t>(meta.count);
    }
    ++batched_snapshot_calls_;
    batched_snapshot_slots_ += submitted_slots;
    return true;
}

bool Ds41KvPool::queue_c1_rollback(const c1_pipe::Plan& p, c1_pipe::Device* dev, cudaStream_t stream) {
    if (staged_spec_active_ || !dev || p.slot < 0 || p.slot >= max_slots_ || !slot_snap_valid_[p.slot] || slot_snap_base_pos_[p.slot] != p.base ||
        slot_snap_k_[p.slot] < p.primary - 1 || slot_seq_len_[p.slot] != p.base + p.primary ||
        num_active_forks_ != p.forks) return false;
    csa2_certs_.rewind_slot(p.slot, p.base);
    for (int i = 0; i < num_active_forks_; ++i) {
        if (fork_src_slot(i) != p.slot || fork_dst_slot(i) != p.fork_slot[i] ||
            fork_j_star(i) != p.depth[i] || fork_base_pos(i) != p.base || fork_len(i) != p.fork_len[i]) return false;
    }
    // A continuation may cross a page boundary beyond the last primary row.
    // The engine preflights this growth before preparing the private pages.
    if (p.span > p.primary) {
        int need_comp[kNumKvSources];
        for (int src = 0; src < kNumKvSources; ++src)
            need_comp[src] = (p.base + p.span) / kKvCompressRatios[src];
        if (!ensure_compressed_capacity_all_sources(p.slot, need_comp, stream))
            return false;
    }
    const c1_pipe::KvView<__nv_bfloat16> kv{
        d_win_ring_, d_snap_win_ring_, num_layers_, d_carry_ckv_, d_carry_cscore_,
        d_spec_even_ckv_, d_spec_even_cscore_, d_carry_pos_, d_spec_even_pos_,
        d_page_tables_, max_pages_per_slot_, d_comp_kv_pool_, d_idx_k_pool_,
        d_comp_kv_fp4_pool_, d_idx_k_packed_pool_};
    c1_pipe::rollback<<<p.span * num_layers_ + 3 + kNumKvSources, 256, 0, stream>>>(p, dev, kv);
    return cudaGetLastError() == cudaSuccess;
}

bool Ds41KvPool::truncate_slot(int slot_id, int new_len, cudaStream_t stream, bool device_committed) {
    if (slot_id < 0 || slot_id >= max_slots_ || new_len < 0) return false;
    if (gpu_sync_lost_ || (vmm_enabled_ && vmm_faulted_)) return false;
    const int old_len = slot_seq_len_[slot_id];
    if (new_len > old_len) return false;
    csa2_certs_.rewind_slot(slot_id, new_len);

    const bool had_snap = (slot_snap_valid_[slot_id] != 0u);
    const bool had_staged =
        (static_cast<size_t>(slot_id) < slot_staged_active_.size() && slot_staged_active_[slot_id] != 0u);
    const ds41::staged_swa::StagedSlotSpan staged_span =
        had_staged ? slot_staged_span_[slot_id] : ds41::staged_swa::StagedSlotSpan{};
    const int base_pos = had_staged ? staged_span.base_pos : slot_snap_base_pos_[slot_id];
    const int snap_k = slot_snap_k_[slot_id];

    // Staged SWA commit: live d_win_ring_ was never touched during forward, so we MUST
    // scatter the final min(e, 128) kept rows to d_win_ring_ EVEN when new_len == old_len!
    if (!device_committed && had_staged) {
        int first_j = 0;
        int keep_cnt = 0;
        if (!ds41::staged_swa::compute_staged_swa_commit_range(
                staged_span.base_pos, staged_span.batch_start_row, staged_span.row_count,
                new_len, first_j, keep_cnt)) {
            set_vmm_gpu_sync_lost();
            return false;
        }
        if (keep_cnt > 0) {
            rt_kv_win_stage_commit_kernel<<<num_layers_, 256, 0, stream>>>(
                d_staged_win_, d_win_ring_, slot_id, staged_span.base_pos,
                staged_span.batch_start_row, first_j, keep_cnt,
                num_layers_, ds41::staged_swa::kMaxStagedRows);
        }
    }

    if (new_len < old_len) {
        // 1. Restore overwritten SWA ring slots for rejected positions `[new_len .. old_len - 1]`
        //    (legacy in-place path only; staged path left live d_win_ring_ untouched!).
        if (!device_committed && !had_staged && had_snap && new_len >= base_pos) {
            const int end_pos = std::min(old_len, base_pos + snap_k + 1);
            const int restore_cnt = end_pos - new_len;
            if (restore_cnt > 0) {
                rt_kv_win_ring_restore_kernel<<<dim3((kHeadDim + 255) / 256, num_layers_, restore_cnt), 256, 0, stream>>>(
                    d_snap_win_ring_, d_win_ring_, slot_id, base_pos, new_len, restore_cnt, num_layers_);
            }
        }

        // 2. Restore exact 2:1 odd-token carry state for sources 0, 1, 2
        if (!device_committed) {
            if (had_staged) {
                rt_kv_restore_staged_carry_kernel<<<3, 256, 0, stream>>>(
                    d_snap_carry_ckv_, d_snap_carry_cscore_, d_snap_carry_pos_,
                    d_staged_even_ckv_, d_staged_even_cscore_, d_staged_even_pos_, d_staged_even_slot_,
                    d_carry_ckv_, d_carry_cscore_, d_carry_pos_,
                    slot_id, staged_span.base_pos, staged_span.batch_start_row, staged_span.row_count,
                    new_len, ds41::staged_swa::kMaxStagedRows);
            } else {
                rt_kv_restore_carry_kernel<<<3, 256, 0, stream>>>(
                    d_snap_carry_ckv_, d_snap_carry_cscore_, d_snap_carry_pos_,
                    d_spec_even_ckv_, d_spec_even_cscore_, d_spec_even_pos_,
                    d_carry_ckv_, d_carry_cscore_, d_carry_pos_,
                    slot_id, new_len);
            }
        }

        // 3. Establish GPU fence BEFORE releasing trailing pages when pending H2D uploads exist.
        bool any_page_shrunk = false;
        for (int src = 0; src < kNumKvSources; ++src) {
            const int new_comp = new_len / kKvCompressRatios[src];
            const int need_pages = kv_layout::kv_pages_for_entries(new_comp);
            if (static_cast<int>(host_page_tables_[slot_id][src].size()) > need_pages) {
                any_page_shrunk = true;
                break;
            }
        }
        if (any_page_shrunk && h_page_tables_ != nullptr && slot_h2d_pending_[slot_id]) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                set_vmm_gpu_sync_lost();
                return false;
            }
            std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u);
        }

        // 4. Truncate compressed KV lengths and return freed trailing pages to `free_pages_`
        for (int src = 0; src < kNumKvSources; ++src) {
            const int ratio = kKvCompressRatios[src];
            const int new_comp = new_len / ratio;
            slot_comp_len_[slot_id][src] = new_comp;
            const int need_pages = kv_layout::kv_pages_for_entries(new_comp);
            auto& tbl = host_page_tables_[slot_id][src];
            const int old_pages = static_cast<int>(tbl.size());
            if (old_pages > need_pages) {
                while (static_cast<int>(tbl.size()) > need_pages) {
                    if (tbl.back() >= 0) release_page_(tbl.back());
                    tbl.pop_back();
                }
                int32_t* d_freed = d_page_tables_ + (slot_id * kNumKvSources + src) * max_pages_per_slot_ + need_pages;
                (void)cudaMemsetAsync(d_freed, 0xFF,
                                      static_cast<size_t>(old_pages - need_pages) * sizeof(int32_t), stream);
            }
        }

        slot_seq_len_[slot_id] = new_len;
        // Shared prefix pages (DS41_PREFIX_RESUME / DS41_PREFIX_SHARE) are read-only for every
        // holder: if the truncation left this slot's next append inside a page another slot
        // still holds, give this slot a private copy first.
        if (page_shares_.active() && !cow_shared_tail_pages_(slot_id, stream)) return false;
    }

    // Disarm snapshot & staged tracking after commit/rollback
    if (had_staged) {
        slot_staged_active_[slot_id] = 0u;
        slot_staged_span_[slot_id] = ds41::staged_swa::StagedSlotSpan{};
        if (active_staged_slots_ > 0) --active_staged_slots_;
        if (active_staged_slots_ == 0) staged_spec_active_ = false;
    }
    if (had_snap) {
        if (!had_staged) {
            (void)cudaMemsetAsync(d_slot_snap_base_ + slot_id, 0xFF, sizeof(int32_t), stream);
        }
        slot_snap_valid_[slot_id] = 0u;
        slot_snap_base_pos_[slot_id] = -1;
        slot_snap_k_[slot_id] = 0;
        if (active_spec_snapshots_ > 0) --active_spec_snapshots_;
    }

    if (stream == nullptr) {
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
            set_vmm_gpu_sync_lost();
            return false;
        }
        return true;
    }
    if (cudaGetLastError() != cudaSuccess) {
        set_vmm_gpu_sync_lost();
        return false;
    }
    return true;
}

bool Ds41KvPool::ensure_compressed_capacity(int slot_id, int src_idx, int min_comp_len, cudaStream_t stream) {
    if (slot_id < 0 || slot_id >= max_slots_ || src_idx < 0 || src_idx >= kNumKvSources) return false;
    if (gpu_sync_lost_ || (vmm_enabled_ && vmm_faulted_)) return false;
    const int need_pages = (min_comp_len + kKvPageTokens - 1) / kKvPageTokens;
    if (need_pages > max_pages_per_slot_) return false;
    auto& tbl = host_page_tables_[slot_id][src_idx];
    const int old_pages = static_cast<int>(tbl.size());
    if (need_pages <= old_pages) return true;
    const int add = need_pages - old_pages;
    if (free_mapped_pages_() < add && !ensure_vmm_local_free_pages_(add, stream)) return false;

    // Pre-reserve destination capacity BEFORE popping any page in both VMM and fixed-pool modes
    // so std::bad_alloc can never leak a live page while avoiding O(N^2) exact-fit reallocs.
    if (vmm_enabled_) {
        reserve_page_table_vmm_(tbl, static_cast<size_t>(need_pages));
    } else if (tbl.capacity() < static_cast<size_t>(need_pages)) {
        tbl.reserve(static_cast<size_t>(need_pages));
    }
    const size_t entry_off = static_cast<size_t>(slot_id * kNumKvSources + src_idx) * max_pages_per_slot_ + old_pages;
    int32_t* h_dst = (h_page_tables_ != nullptr) ? (h_page_tables_ + entry_off) : nullptr;
    for (int i = 0; i < add; ++i) {
        const int32_t pg = pop_free_page_();
        if (pg < 0) {
            for (int j = i - 1; j >= 0; --j) {
                push_free_page_(tbl.back());
                tbl.pop_back();
                if (h_dst != nullptr) h_dst[j] = -1;
            }
            return false;
        }
        tbl.push_back(pg);
        if (h_dst != nullptr) h_dst[i] = pg;
    }
    int32_t* d_dst = d_page_tables_ + entry_off;
    const size_t bytes = static_cast<size_t>(add) * sizeof(int32_t);
    cudaError_t err = cudaSuccess;
    bool sync_lost = false;
    if (h_dst != nullptr) {
        err = cudaMemcpyAsync(d_dst, h_dst, bytes, cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess) {
            slot_h2d_pending_[slot_id] = 1u;
        }
    } else {
        err = cudaMemcpyAsync(d_dst, tbl.data() + old_pages, bytes, cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess) {
            err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) sync_lost = true;
        }
    }
    if (err != cudaSuccess) {
        if (sync_lost) {
            set_vmm_gpu_sync_lost();
            return false;
        }
        for (int i = add - 1; i >= 0; --i) {
            push_free_page_(tbl.back());
            tbl.pop_back();
            if (h_dst != nullptr) h_dst[i] = -1;
        }
        return false;
    }
    return true;
}

int Ds41KvPool::slot_page_count(int slot_id, int src_idx) const noexcept {
    if (slot_id < 0 || slot_id >= max_slots_ || src_idx < 0 || src_idx >= kNumKvSources) return 0;
    return static_cast<int>(host_page_tables_[slot_id][src_idx].size());
}

void Ds41KvPool::rollback_compressed_capacity(
    int slot_id, int src_idx, int old_pages, int old_comp_len, cudaStream_t stream
) {
    if (slot_id < 0 || slot_id >= max_slots_ || src_idx < 0 || src_idx >= kNumKvSources) return;
    if (gpu_sync_lost_ || (vmm_enabled_ && vmm_faulted_)) return;
    auto& tbl = host_page_tables_[slot_id][src_idx];
    const int cur_pages = static_cast<int>(tbl.size());
    if (cur_pages > old_pages) {
        if (h_page_tables_ != nullptr && slot_h2d_pending_[slot_id]) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                set_vmm_gpu_sync_lost();
                return;
            }
            std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u);
        }
        const size_t entry_off =
            static_cast<size_t>(slot_id * kNumKvSources + src_idx) * max_pages_per_slot_ + old_pages;
        int32_t* d_dst = d_page_tables_ + entry_off;
        if (cudaMemsetAsync(d_dst, 0xFF,
                            static_cast<size_t>(cur_pages - old_pages) * sizeof(int32_t), stream) != cudaSuccess) {
            set_vmm_gpu_sync_lost();
            return;
        }
        int32_t* h_dst = (h_page_tables_ != nullptr) ? (h_page_tables_ + entry_off) : nullptr;
        for (int i = cur_pages - old_pages - 1; i >= 0; --i) {
            push_free_page_(tbl.back());
            tbl.pop_back();
            if (h_dst != nullptr) h_dst[i] = -1;
        }
    }
    slot_comp_len_[slot_id][src_idx] = old_comp_len;
}

bool Ds41KvPool::ensure_compressed_capacity_all_sources(
    int slot_id, const int min_comp_len[kNumKvSources], cudaStream_t stream, bool update_comp_len
) {
    if (slot_id < 0 || slot_id >= max_slots_) return false;
    int old_pages[kNumKvSources];
    int old_comp_len[kNumKvSources];
    for (int src = 0; src < kNumKvSources; ++src) {
        old_pages[src] = static_cast<int>(host_page_tables_[slot_id][src].size());
        old_comp_len[src] = slot_comp_len_[slot_id][src];
    }
    for (int src = 0; src < kNumKvSources; ++src) {
        if (min_comp_len[src] > 0 && !ensure_compressed_capacity(slot_id, src, min_comp_len[src], stream)) {
            for (int r = src - 1; r >= 0; --r) {
                rollback_compressed_capacity(slot_id, r, old_pages[r], old_comp_len[r], stream);
            }
            return false;
        }
    }
    if (update_comp_len) {
        for (int src = 0; src < kNumKvSources; ++src) {
            if (min_comp_len[src] > slot_comp_len_[slot_id][src]) {
                slot_comp_len_[slot_id][src] = min_comp_len[src];
            }
        }
    }
    return true;
}

bool Ds41KvPool::prepare_fork_slots(
    int src_slot,
    int num_forks,
    const int* fork_slots,
    int base_pos,
    const int* j_stars,
    cudaStream_t stream,
    const int* fork_lens,
    bool solo_prep
) {
    if (gpu_sync_lost_ || (vmm_enabled_ && vmm_faulted_)) return false;
    if (num_active_forks_ > 0 || num_forks < 1 || num_forks > kMaxForkBranches ||
        !fork_slots || !j_stars ||
        src_slot < 0 || src_slot >= max_slots_ || base_pos < 0) {
        return false;
    }
    int resolved_lens[kMaxForkBranches]{};
    for (int f = 0; f < num_forks; ++f) {
        if (fork_slots[f] < 0 || fork_slots[f] >= max_slots_ ||
            fork_slots[f] == src_slot ||
            j_stars[f] < 0 || j_stars[f] >= kMaxSpecK) {
            return false;
        }
        const int flen = (fork_lens != nullptr) ? fork_lens[f] : 1;
        if (flen < 1 || flen > ds41::ytree_p28a::kMaxForkLen || (f && flen != 1)) {
            return false;
        }
        csa2_certs_.invalidate_slot(fork_slots[f]);
        resolved_lens[f] = flen;
        for (int g = 0; g < f; ++g) {
            if (fork_slots[f] == fork_slots[g]) return false;
        }
    }
    for (int f = 0; f < num_forks; ++f) {
        if (slot_seq_len_[fork_slots[f]] > 0) {
            if (!reset_slot(fork_slots[f], stream)) {
                set_vmm_gpu_sync_lost();
                return false;
            }
        }
    }

    // Atomic page-budget precheck across ALL branches before mutating pool state!
    int total_new_pages = 0;
    std::array<std::array<kv_layout::KvForkPages, kNumKvSources>, kMaxForkBranches> plans{};
    for (int f = 0; f < num_forks; ++f) {
        const int pos_s = base_pos + j_stars[f] + 1;
        const int flen  = resolved_lens[f];
        for (int src = 0; src < kNumKvSources; ++src) {
            auto& plan = plans[f][src];
            plan = kv_layout::kv_fork_pages(base_pos, pos_s + flen, kKvCompressRatios[src],
                static_cast<int>(host_page_tables_[src_slot][src].size()));
            if (plan.needed > max_pages_per_slot_) return false;
            total_new_pages += plan.needed - plan.shared;
        }
    }
    if (free_mapped_pages_() < total_new_pages && !ensure_vmm_local_free_pages_(total_new_pages, stream)) {
        return false;
    }
    // Preflight every fork destination table allocation in BOTH legacy and VMM modes
    // BEFORE mutating num_active_forks_ or GPU state so push_back() can never throw mid-fork!
    for (int f = 0; f < num_forks; ++f) {
        for (int src = 0; src < kNumKvSources; ++src) {
            reserve_page_table_exact_or_vmm_(host_page_tables_[fork_slots[f]][src],
                                             static_cast<size_t>(plans[f][src].needed));
        }
    }

    if (h_page_tables_ != nullptr) {
        bool need_sync = false;
        for (int f = 0; f < num_forks; ++f) {
            if (slot_h2d_pending_[fork_slots[f]]) {
                need_sync = true;
                break;
            }
        }
        if (need_sync) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                set_vmm_gpu_sync_lost();
                return false;
            }
            std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u);
        }
    }

    const size_t carry_slot_elems = 3u * kHeadDim;
    auto rollback_forks = [&]() {
        if (num_active_forks_ > 0) {
            // Async copies/memsets may already be queued on `stream`: fence before recycling
            // any COW page or overwriting pinned `h_slot_swa_src_` across BOTH backends!
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                set_vmm_gpu_sync_lost();
                return;
            }
            std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u);
            if (!finish_fork_slots(src_slot, -1, stream)) {
                set_vmm_gpu_sync_lost();
            }
        }
    };
    auto fail_cuda_fork = [&]() -> bool {
        // Do not recycle COW pages or mutate pinned SWA storage after a CUDA error.
        set_vmm_gpu_sync_lost();
        return false;
    };

    for (int f = 0; f < num_forks; ++f) {
        const int fork_slot = fork_slots[f];
        const int j_star    = j_stars[f];
        const int flen      = resolved_lens[f];
        const int pos_s     = base_pos + j_star + 1;

        auto& fk = forks_[static_cast<size_t>(f)];
        fk = ForkSlotEntry{};
        fk.src_slot = src_slot;
        fk.dst_slot = fork_slot;
        fk.base_pos = base_pos;
        fk.j_star   = j_star;
        fk.fork_len = flen;
        fk.shared_pages.fill(0);
        fk.cow_page_idx.fill(-1);

        // Part 2: ZERO-COPY Historical SWA Ring!
        // Eliminates the 2 x 5 MiB = 10 MiB D2D SWA ring copy: historical reads (< base_pos)
        // read directly from `src_slot`'s ring via `d_slot_swa_src_[fork_slot] = src_slot`,
        // while `rt_kv_win_ring_commit_kernel` writes ONLY the sibling's new token(s) to
        // `fork_slot`'s ring (and `finish_fork_slots` copies the winning entries!).

        const bool fuse = solo_prep && num_forks == 1;
        multislot_sync::ForkCopies copies;
        auto copy = [&](void* dst, const void* src, size_t bytes) {
            if (fuse) return copies.add(dst, src, bytes);
            return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
        };
        const size_t dst_off = static_cast<size_t>(fork_slot) * carry_slot_elems;
        const size_t src_off = static_cast<size_t>(src_slot) * carry_slot_elems;
        if (!copy(d_carry_ckv_ + dst_off, d_carry_ckv_ + src_off, carry_slot_elems * sizeof(float)) ||
            !copy(d_carry_cscore_ + dst_off, d_carry_cscore_ + src_off, carry_slot_elems * sizeof(float)) ||
            !copy(d_carry_pos_ + fork_slot * 3, d_carry_pos_ + src_slot * 3, 3 * sizeof(int32_t))) {
            return fail_cuda_fork();
        }
            // When evaluating multi-token continuation (`flen > 1`), arm `d_slot_snap_base_[fork_slot]`
            // so the already-running `rt_csa2_record_spec_even_kernel` captures every even position in
            // `[pos_s .. pos_s + flen - 1]` for exact 0-ULP partial-continuation 2:1 carry commit!
            if (!fuse && flen > 1 && d_slot_snap_base_ != nullptr && d_spec_even_pos_ != nullptr) {
                const int32_t ps_i32 = static_cast<int32_t>(pos_s);
                if (cudaMemcpyAsync(d_slot_snap_base_ + fork_slot, &ps_i32, sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    cudaMemsetAsync(d_spec_even_pos_ + static_cast<size_t>(fork_slot) * 3 * kMaxSpecEvenSlots,
                                    0xFF, 3 * kMaxSpecEvenSlots * sizeof(int32_t), stream) != cudaSuccess) {
                    return fail_cuda_fork();
                }
            }

            // 3. Build COW page tables: share read-only committed pages [0..sh), allocate fresh tail COW pages
            //    Register branch active before popping pages so any mid-loop failure cleanly releases ALL COW pages.
            num_active_forks_ = f + 1;
            for (int src = 0; src < kNumKvSources; ++src) {
                const auto& src_tbl = host_page_tables_[src_slot][src];
                auto& dst_tbl       = host_page_tables_[fork_slot][src];
                const int sh = plans[f][src].shared;
                const int nd = plans[f][src].needed;
                if (!kv_layout::kv_build_fork_table(dst_tbl, src_tbl, plans[f][src], fk.shared_pages[src],
                                                    [this] { return pop_free_page_(); })) {
                    rollback_forks();
                    return false;
                }
                fk.cow_page_idx[src] = (sh < nd) ? sh : -1;

                // If `src_slot` already has committed entries inside tail page `sh`, COW-copy that single 64-tok page!
                if (plans[f][src].copy_tail) {
                    const int32_t s_pg = src_tbl[static_cast<size_t>(sh)];
                    const int32_t d_pg = dst_tbl[static_cast<size_t>(sh)];
                    if (s_pg >= 0 && d_pg >= 0 && s_pg != d_pg) {
                        if (!kv_layout::kv_copy_page(d_comp_kv_pool_, d_comp_kv_fp4_pool_, d_idx_k_pool_,
                                                     d_idx_k_packed_pool_, d_pg, s_pg, copy)) {
                            return fail_cuda_fork();
                        }
                    }
                }

                const size_t row_off = static_cast<size_t>(fork_slot * kNumKvSources + src) * max_pages_per_slot_;
                int32_t* d_row = d_page_tables_ + row_off;
                if (nd > 0) {
                    const size_t bytes = static_cast<size_t>(nd) * sizeof(int32_t);
                    cudaError_t cpy_err = cudaSuccess;
                    if (h_page_tables_ != nullptr) {
                        int32_t* h_row = h_page_tables_ + row_off;
                        std::memcpy(h_row, dst_tbl.data(), bytes);
                        cpy_err = cudaMemcpyAsync(d_row, h_row, bytes, cudaMemcpyHostToDevice, stream);
                        if (cpy_err == cudaSuccess) {
                            slot_h2d_pending_[fork_slot] = 1u;
                        }
                    } else {
                        cpy_err = cudaMemcpyAsync(d_row, dst_tbl.data(), bytes, cudaMemcpyHostToDevice, stream);
                        if (cpy_err == cudaSuccess) cpy_err = cudaStreamSynchronize(stream);
                    }
                    if (cpy_err != cudaSuccess) {
                        return fail_cuda_fork();
                    }
                }
                slot_comp_len_[fork_slot][src] = base_pos / kKvCompressRatios[src];
            }
            if (fuse) {
                const bool arm = flen > 1 && d_slot_snap_base_ != nullptr && d_spec_even_pos_ != nullptr;
                rt_kv_fork_copy_kernel<<<dim3(4, copies.count), 256, 0, stream>>>(
                    copies, d_slot_snap_base_, d_spec_even_pos_, fork_slot, arm ? pos_s : -1);
                if (cudaGetLastError() != cudaSuccess) return fail_cuda_fork();
            }
            slot_seq_len_[fork_slot] = pos_s;
        }

    // Part 2: Publish 1-int per-slot SWA read-source mapping (e.g. 64 B async H2D vs 10 MiB D2D!)
    if (h_slot_swa_src_ != nullptr && d_slot_swa_src_ != nullptr) {
        ds41::p17g::apply_fork_slot_swa_src(h_slot_swa_src_, max_slots_, src_slot, num_forks, fork_slots);
        if (cudaMemcpyAsync(d_slot_swa_src_, h_slot_swa_src_,
                            static_cast<size_t>(max_slots_) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return fail_cuda_fork();
        }
    }

    if (cudaGetLastError() != cudaSuccess) {
        return fail_cuda_fork();
    }
    return true;
}

bool Ds41KvPool::prepare_fork_slot(int src_slot, int fork_slot, int base_pos, int j_star, cudaStream_t stream) {
    return prepare_fork_slots(src_slot, 1, &fork_slot, base_pos, &j_star, stream);
}

bool Ds41KvPool::finish_fork_slots(int src_slot, int winner_idx, cudaStream_t stream, int win_fork_kv_len, bool device_committed) {
    if (num_active_forks_ <= 0 || forks_[0].src_slot != src_slot) {
        return false;
    }
    if (gpu_sync_lost_ || (vmm_enabled_ && vmm_faulted_)) {
        return false;
    }
    bool ok = true;

    // A queued C1 winner is already copied into the primary's writable pages.
    // Only the fork page releases below remain.
    if (!device_committed && winner_idx >= 0 && winner_idx < num_active_forks_) {
        const auto& win       = forks_[static_cast<size_t>(winner_idx)];
        const int   fork_slot = win.dst_slot;
        const int   pos_s     = win.base_pos + win.j_star + 1;
        const int   kv_len    = (win_fork_kv_len >= 1) ? std::min(win_fork_kv_len, win.fork_len) : 1;
        const int   new_len   = pos_s + kv_len;

        // 1. Roll src_slot back to `pos_s` (committing primary prefix [0..j_star] cleanly!)
        if (!truncate_slot(src_slot, pos_s, stream)) {
            if (gpu_sync_lost_ || (vmm_enabled_ && vmm_faulted_)) return false;
            ok = false;
        } else {
            // 2. Ensure src_slot has compressed capacity for `new_len = pos_s + kv_len`
            int need_comp[kNumKvSources];
            for (int src = 0; src < kNumKvSources; ++src) {
                need_comp[src] = new_len / kKvCompressRatios[src];
            }
            if (!ensure_compressed_capacity_all_sources(src_slot, need_comp, stream)) {
                if (gpu_sync_lost_ || (vmm_enabled_ && vmm_faulted_)) return false;
                ok = false;
            }
        }
        if (ok) {
            // 3. Copy winning sibling's SWA ring entries `(pos_s + 0 .. pos_s + kv_len - 1) & 127` across all layers -> src_slot
            rt_fork_commit_win_ring_kernel<<<num_layers_, 256, 0, stream>>>(
                d_win_ring_, fork_slot, src_slot, pos_s, num_layers_, kv_len);

            // 4. Copy ALL winning sibling's compressed KV entries `[pos_s / ratio .. new_len / ratio)` -> src_slot
            for (int src = 0; src < kNumKvSources; ++src) {
                const int ratio   = kKvCompressRatios[src];
                const int c_start = pos_s / ratio;
                const int c_new   = new_len / ratio;
                for (int c_idx = c_start; c_idx < c_new; ++c_idx) {
                    rt_fork_copy_single_comp_entry_kernel<<<1, 256, 0, stream>>>(
                        d_page_tables_, d_comp_kv_pool_, d_comp_kv_fp4_pool_,
                        d_idx_k_pool_, d_idx_k_packed_pool_,
                        fork_slot, src_slot, c_idx, src, max_pages_per_slot_);
                }
                slot_comp_len_[src_slot][src] = c_new;
            }

            // 5. Commit exact 2:1 odd-token carry state for `new_len = pos_s + kv_len`
            if ((new_len & 1) == 1) {
                if (kv_len == win.fork_len) {
                    const size_t carry_slot_elems = 3u * kHeadDim;
                    if (cudaMemcpyAsync(
                            d_carry_ckv_ + static_cast<size_t>(src_slot) * carry_slot_elems,
                            d_carry_ckv_ + static_cast<size_t>(fork_slot) * carry_slot_elems,
                            carry_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                        cudaMemcpyAsync(
                            d_carry_cscore_ + static_cast<size_t>(src_slot) * carry_slot_elems,
                            d_carry_cscore_ + static_cast<size_t>(fork_slot) * carry_slot_elems,
                            carry_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                        cudaMemcpyAsync(
                            d_carry_pos_ + src_slot * 3,
                            d_carry_pos_ + fork_slot * 3,
                            3 * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                        set_vmm_gpu_sync_lost();
                        return false;
                    }
                } else {
                    rt_fork_commit_carry_from_spec_even_kernel<<<3, 256, 0, stream>>>(
                        d_spec_even_ckv_, d_spec_even_cscore_, d_spec_even_pos_,
                        d_carry_ckv_, d_carry_cscore_, d_carry_pos_,
                        fork_slot, src_slot, new_len - 1);
                }
            } else {
                if (cudaMemsetAsync(d_carry_pos_ + src_slot * 3, 0xFF, 3 * sizeof(int32_t), stream) != cudaSuccess) {
                    set_vmm_gpu_sync_lost();
                    return false;
                }
            }

            if (ok) {
                slot_seq_len_[src_slot] = new_len;
            }
        }
        if (gpu_sync_lost_ || (vmm_enabled_ && vmm_faulted_)) return false;
    }

    // Submit and validate ALL GPU cleanup operations BEFORE releasing private COW pages or
    // clearing fork ownership metadata so any CUDA failure under VMM quarantines intact state!
    int clear_fork_slots[kMaxForkBranches]{};
    const int clear_nf = num_active_forks_;
    bool cleanup_cuda_ok = true;
    for (int f = num_active_forks_ - 1; f >= 0; --f) {
        const auto& fk        = forks_[static_cast<size_t>(f)];
        const int   fork_slot = fk.dst_slot;
        clear_fork_slots[f]   = fork_slot;
        if (fork_slot < 0 || fork_slot >= max_slots_) continue;
        for (int src = 0; src < kNumKvSources; ++src) {
            const int old_n = static_cast<int>(host_page_tables_[fork_slot][src].size());
            if (old_n > 0) {
                int32_t* d_row = d_page_tables_ + (fork_slot * kNumKvSources + src) * max_pages_per_slot_;
                if (cudaMemsetAsync(d_row, 0xFF, static_cast<size_t>(old_n) * sizeof(int32_t), stream) != cudaSuccess) {
                    cleanup_cuda_ok = false;
                }
            }
        }
        if (cudaMemsetAsync(d_carry_pos_ + fork_slot * 3, 0xFF, 3 * sizeof(int32_t), stream) != cudaSuccess) {
            cleanup_cuda_ok = false;
        }
        if (fk.fork_len > 1 && d_slot_snap_base_ != nullptr) {
            if (cudaMemsetAsync(d_slot_snap_base_ + fork_slot, 0xFF, sizeof(int32_t), stream) != cudaSuccess) {
                cleanup_cuda_ok = false;
            }
        }
    }

    if (h_slot_swa_src_ != nullptr && d_slot_swa_src_ != nullptr && clear_nf > 0) {
        if (cleanup_cuda_ok) {
            ds41::p17g::clear_fork_slot_swa_src(h_slot_swa_src_, max_slots_, clear_nf, clear_fork_slots);
            if (cudaMemcpyAsync(d_slot_swa_src_, h_slot_swa_src_,
                                static_cast<size_t>(max_slots_) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                cleanup_cuda_ok = false;
            }
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        cleanup_cuda_ok = false;
    }
    if (!cleanup_cuda_ok) {
        // Quarantine fork ownership & private COW pages untouched on CUDA cleanup failure across BOTH backends!
        set_vmm_gpu_sync_lost();
        return false;
    }

    // Now commit host ownership release: return ONLY each fork_slot's non-shared COW pages!
    for (int f = num_active_forks_ - 1; f >= 0; --f) {
        const auto& fk        = forks_[static_cast<size_t>(f)];
        const int   fork_slot = fk.dst_slot;
        if (fork_slot < 0 || fork_slot >= max_slots_) continue;
        for (int src = 0; src < kNumKvSources; ++src) {
            auto& tbl = host_page_tables_[fork_slot][src];
            kv_layout::kv_release_fork_table(tbl, fk.shared_pages[src], [this](int32_t pg) { push_free_page_(pg); });
            slot_comp_len_[fork_slot][src] = 0;
        }
        slot_seq_len_[fork_slot] = 0;
        slot_reset_epoch_[fork_slot] += 1ULL;
    }

    num_active_forks_ = 0;
    for (auto& fk : forks_) {
        fk = ForkSlotEntry{};
        fk.shared_pages.fill(0);
        fk.cow_page_idx.fill(-1);
    }
    return ok;
}

bool Ds41KvPool::finish_fork_slot(int src_slot, int fork_slot, bool took_sibling, int base_pos, int j_star, cudaStream_t stream) {
    (void)base_pos;
    (void)j_star;
    if (num_active_forks_ != 1 || forks_[0].src_slot != src_slot || forks_[0].dst_slot != fork_slot) {
        return false;
    }
    return finish_fork_slots(src_slot, took_sibling ? 0 : -1, stream);
}

void Ds41KvPool::set_slot_seq_len(int slot_id, int new_seq_len) {
    if (slot_id >= 0 && slot_id < max_slots_) {
        if (new_seq_len < slot_seq_len_[slot_id]) csa2_certs_.rewind_slot(slot_id, new_seq_len);
        slot_seq_len_[slot_id] = new_seq_len;
    }
}

int Ds41KvPool::slot_seq_len(int slot_id) const noexcept {
    return (slot_id >= 0 && slot_id < max_slots_) ? slot_seq_len_[slot_id] : 0;
}

int Ds41KvPool::slot_comp_len(int slot_id, int src_idx) const noexcept {
    if (slot_id < 0 || slot_id >= max_slots_ || src_idx < 0 || src_idx >= kNumKvSources) return 0;
    return slot_comp_len_[slot_id][src_idx];
}

void Ds41KvPool::set_slot_comp_len(int slot_id, int src_idx, int new_comp_len) {
    if (slot_id >= 0 && slot_id < max_slots_ && src_idx >= 0 && src_idx < kNumKvSources) {
        if (new_comp_len < slot_comp_len_[slot_id][src_idx]) csa2_certs_.note_write(slot_id, src_idx, new_comp_len);
        slot_comp_len_[slot_id][src_idx] = new_comp_len;
    }
}

uint64_t Ds41KvPool::slot_reset_epoch(int slot_id) const noexcept {
    return (slot_id >= 0 && slot_id < max_slots_) ? slot_reset_epoch_[slot_id] : 0ULL;
}


// ============================================================================
// DS41_PREFIX_RESUME: shared prefix pages + per-slot compressed-write redirect
// ============================================================================
void Ds41KvPool::release_page_(int32_t page) {
    if (page_shares_.release(page)) push_free_page_(page); // else another holder keeps it
}

bool Ds41KvPool::share_prefix_pages(int dst_slot, int src_slot, int len) {
    csa2_certs_.invalidate_slot(dst_slot);
    if (gpu_sync_lost_ || (vmm_enabled_ && vmm_faulted_)) return false;
    if (dst_slot < 0 || dst_slot >= max_slots_ || src_slot < 0 || src_slot >= max_slots_ ||
        dst_slot == src_slot || len <= 0 || (len % (2 * kKvPageTokens)) != 0 ||
        len > slot_seq_len_[src_slot] || slot_seq_len_[dst_slot] != 0 || num_active_forks_ > 0 ||
        slot_snap_valid_[dst_slot] || slot_snap_valid_[src_slot] || resume_redirect_armed(dst_slot)) {
        return false;
    }
    std::array<int, kNumKvSources> n{};
    for (int src = 0; src < kNumKvSources; ++src) {
        const int entries = len / kKvCompressRatios[src];
        n[src] = entries / kKvPageTokens;
        const auto& stbl = host_page_tables_[src_slot][src];
        if (!host_page_tables_[dst_slot][src].empty() || slot_comp_len_[src_slot][src] < entries ||
            n[src] > static_cast<int>(stbl.size()) || n[src] > max_pages_per_slot_) {
            return false;
        }
        for (int i = 0; i < n[src]; ++i) {
            const int32_t pg = stbl[static_cast<size_t>(i)];
            if (pg < 0 || pg >= total_pages_) return false;
            if (page_shares_.active() && !page_shares_.can_add(pg)) return false;
        }
    }
    page_shares_.init(total_pages_);
    // Pending async table uploads of this pool must land before the synchronous copies below.
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        set_vmm_gpu_sync_lost();
        return false;
    }
    std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u);
    for (int src = 0; src < kNumKvSources; ++src) {
        const auto& stbl = host_page_tables_[src_slot][src];
        auto& dtbl = host_page_tables_[dst_slot][src];
        dtbl.assign(stbl.begin(), stbl.begin() + n[src]);
        for (int32_t pg : dtbl) page_shares_.add(pg);
        const size_t row_off = static_cast<size_t>(dst_slot * kNumKvSources + src) * max_pages_per_slot_;
        if (h_page_tables_ != nullptr && n[src] > 0) {
            std::memcpy(h_page_tables_ + row_off, dtbl.data(), static_cast<size_t>(n[src]) * sizeof(int32_t));
        }
        if (n[src] > 0 &&
            cudaMemcpy(d_page_tables_ + row_off, dtbl.data(), static_cast<size_t>(n[src]) * sizeof(int32_t),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            set_vmm_gpu_sync_lost();
            return false; // caller resets dst (quarantined due to gpu_sync_lost_)
        }
        slot_comp_len_[dst_slot][src] = len / kKvCompressRatios[src];
    }
    slot_seq_len_[dst_slot] = len;
    return true;
}

bool Ds41KvPool::cow_shared_tail_pages_(int slot_id, cudaStream_t stream) {
    if (gpu_sync_lost_ || (vmm_enabled_ && vmm_faulted_)) return false;
    const cudaStream_t s = (stream != nullptr) ? stream : stream_;
    for (int src = 0; src < kNumKvSources; ++src) {
        const int comp = slot_comp_len_[slot_id][src];
        if (comp % kKvPageTokens == 0) continue; // next append starts a fresh page
        auto& tbl = host_page_tables_[slot_id][src];
        const int idx = comp / kKvPageTokens;
        if (idx >= static_cast<int>(tbl.size())) continue;
        const int32_t old_pg = tbl[static_cast<size_t>(idx)];
        if (old_pg < 0 || page_shares_.refs(old_pg) <= 0) continue;
        if (free_mapped_pages_() < 1 && !ensure_vmm_local_free_pages_(1, s)) return false;
        const int32_t new_pg = pop_free_page_();
        if (new_pg < 0) return false;
        auto copy = [s](void* dst, const void* src_ptr, size_t bytes) {
            return cudaMemcpyAsync(dst, src_ptr, bytes, cudaMemcpyDeviceToDevice, s) == cudaSuccess;
        };
        if (!kv_layout::kv_copy_page(d_comp_kv_pool_, d_comp_kv_fp4_pool_, d_idx_k_pool_,
                                     d_idx_k_packed_pool_, new_pg, old_pg, copy)) {
            // Earlier buffers of kv_copy_page may already have queued async D2D into new_pg.
            set_vmm_gpu_sync_lost();
            return false;
        }
        tbl[static_cast<size_t>(idx)] = new_pg;
        (void)page_shares_.release(old_pg); // refs > 0: the other holder keeps it
        const size_t row_off = static_cast<size_t>(slot_id * kNumKvSources + src) * max_pages_per_slot_ + idx;
        // Synchronous table update (rare: only after a truncation into a shared page).
        if (cudaStreamSynchronize(s) != cudaSuccess) {
            set_vmm_gpu_sync_lost();
            return false;
        }
        std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u);
        if (h_page_tables_ != nullptr) h_page_tables_[row_off] = new_pg;
        if (cudaMemcpy(d_page_tables_ + row_off, &new_pg, sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            set_vmm_gpu_sync_lost();
            return false;
        }
    }
    return true;
}

bool Ds41KvPool::clone_prefix_pages(int dst_slot, int src_slot, int len, const int32_t* comp_lens, bool sync_stream) {
    csa2_certs_.invalidate_slot(dst_slot);
    if (gpu_sync_lost_ || (vmm_enabled_ && vmm_faulted_)) return false;
    if (dst_slot < 0 || dst_slot >= max_slots_ || src_slot < 0 || src_slot >= max_slots_ ||
        dst_slot == src_slot || len <= 0 || comp_lens == nullptr ||
        len > slot_seq_len_[src_slot] || slot_seq_len_[dst_slot] != 0 || num_active_forks_ > 0 ||
        slot_snap_valid_[dst_slot] || slot_snap_valid_[src_slot] || resume_redirect_armed(dst_slot)) {
        return false;
    }
    std::array<int, kNumKvSources> full{}, part{};
    int new_pages = 0;
    for (int src = 0; src < kNumKvSources; ++src) {
        const int entries = comp_lens[src];
        const auto& stbl = host_page_tables_[src_slot][src];
        if (entries != len / kKvCompressRatios[src] || entries > slot_comp_len_[src_slot][src] ||
            !host_page_tables_[dst_slot][src].empty()) {
            return false;
        }
        full[src] = entries / kKvPageTokens;
        part[src] = entries % kKvPageTokens;
        const int pages = full[src] + (part[src] ? 1 : 0);
        if (pages > static_cast<int>(stbl.size()) || pages > max_pages_per_slot_) return false;
        for (int i = 0; i < pages; ++i) {
            const int32_t pg = stbl[static_cast<size_t>(i)];
            if (pg < 0 || pg >= total_pages_) return false;
            if (i < full[src] && page_shares_.active() && !page_shares_.can_add(pg)) return false;
        }
        new_pages += part[src] ? 1 : 0;
    }
    if (free_mapped_pages_() < new_pages && !ensure_vmm_local_free_pages_(new_pages, stream_)) return false;
    page_shares_.init(total_pages_);
    // Only synchronize stream_ before touching h_page_tables_[dst_slot] if an earlier async H2D
    // for dst_slot is still pending (or if pinned h_page_tables_ is unavailable and we fall back
    // to synchronous default-stream cudaMemcpy below).
    if (h_page_tables_ == nullptr || slot_h2d_pending_[dst_slot] != 0u) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            set_vmm_gpu_sync_lost();
            return false;
        }
        std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u);
    }
    auto copy = [this](void* dst, const void* src_ptr, size_t bytes) {
        return cudaMemcpyAsync(dst, src_ptr, bytes, cudaMemcpyDeviceToDevice, stream_) == cudaSuccess;
    };
    for (int src = 0; src < kNumKvSources; ++src) {
        const auto& stbl = host_page_tables_[src_slot][src];
        auto& dtbl = host_page_tables_[dst_slot][src];
        // Pre-reserve destination capacity in BOTH modes BEFORE popping any private tail page.
        reserve_page_table_exact_or_vmm_(dtbl, static_cast<size_t>(full[src] + (part[src] ? 1 : 0)));
        dtbl.assign(stbl.begin(), stbl.begin() + full[src]);
        for (int32_t pg : dtbl) page_shares_.add(pg);
        if (part[src]) {
            const int32_t s_pg = stbl[static_cast<size_t>(full[src])];
            const int32_t d_pg = pop_free_page_();
            if (d_pg < 0) return false;
            dtbl.push_back(d_pg); // owned by dst from here on (reset releases it)
            if (!kv_layout::kv_copy_page(d_comp_kv_pool_, d_comp_kv_fp4_pool_, d_idx_k_pool_,
                                         d_idx_k_packed_pool_, d_pg, s_pg, copy)) {
                set_vmm_gpu_sync_lost();
                return false;
            }
        }
        const int n = static_cast<int>(dtbl.size());
        const size_t row_off = static_cast<size_t>(dst_slot * kNumKvSources + src) * max_pages_per_slot_;
        if (n > 0) {
            const size_t bytes = static_cast<size_t>(n) * sizeof(int32_t);
            if (h_page_tables_ != nullptr) {
                int32_t* h_dst = h_page_tables_ + row_off;
                std::memcpy(h_dst, dtbl.data(), bytes);
                if (cudaMemcpyAsync(d_page_tables_ + row_off, h_dst, bytes,
                                    cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                    set_vmm_gpu_sync_lost();
                    return false;
                }
                slot_h2d_pending_[dst_slot] = 1u;
            } else if (cudaMemcpy(d_page_tables_ + row_off, dtbl.data(), bytes,
                                  cudaMemcpyHostToDevice) != cudaSuccess) {
                set_vmm_gpu_sync_lost();
                return false;
            }
        }
        slot_comp_len_[dst_slot][src] = comp_lens[src];
    }
    slot_seq_len_[dst_slot] = len;
    if (sync_stream) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            set_vmm_gpu_sync_lost();
            return false;
        }
        std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u);
    }
    return true;
}

bool Ds41KvPool::arm_resume_redirect(int slot_id, int replay_start, int keep_len) {
    if (gpu_sync_lost_ || (vmm_enabled_ && vmm_faulted_)) return false;
    if (slot_id < 0 || slot_id >= max_slots_) return false;
    if (rr_.size() != static_cast<size_t>(max_slots_)) rr_.resize(static_cast<size_t>(max_slots_));
    disarm_resume_redirect(slot_id);
    if (replay_start <= 0 || keep_len <= replay_start ||
        (replay_start % (2 * kKvPageTokens)) != 0 || (keep_len % (2 * kKvPageTokens)) != 0) {
        return false;
    }
    auto& r = rr_[static_cast<size_t>(slot_id)];
    std::array<int, kNumKvSources> pi0{}, pi1{};
    int need_cap = 0;
    for (int src = 0; src < kNumKvSources; ++src) {
        const int ratio = kKvCompressRatios[src];
        pi0[src] = (replay_start / ratio) / kKvPageTokens;
        pi1[src] = (keep_len / ratio) / kKvPageTokens;
        const auto& tbl = host_page_tables_[slot_id][src];
        if (pi1[src] > static_cast<int>(tbl.size()) || pi1[src] > max_pages_per_slot_ ||
            slot_comp_len_[slot_id][src] < keep_len / ratio) {
            return false;
        }
        for (int i = pi0[src]; i < pi1[src]; ++i) {
            if (tbl[static_cast<size_t>(i)] < 0) return false;
        }
        need_cap = std::max(need_cap, pi1[src] - pi0[src]);
    }
    // Buffers are kept per slot and only grow (never freed while serving: no cudaFree mid-forward).
    if (r.cap_per_src < need_cap) {
        if (r.d_ids != nullptr) {
            if (cudaFree(r.d_ids) != cudaSuccess) {
                set_vmm_gpu_sync_lost();
                return false;
            }
            r.d_ids = nullptr;
            r.cap_per_src = 0;
        }
        const cudaError_t merr = cudaMalloc(
            reinterpret_cast<void**>(&r.d_ids),
            static_cast<size_t>(kNumKvSources) * 2u * static_cast<size_t>(need_cap) * sizeof(int32_t));
        if (merr != cudaSuccess) {
            if (merr == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
            } else {
                set_vmm_gpu_sync_lost();
            }
            r.d_ids = nullptr;
            return false;
        }
        r.cap_per_src = need_cap;
    }
    const size_t per_src = 2u * static_cast<size_t>(r.cap_per_src);
    std::vector<int32_t> h(static_cast<size_t>(kNumKvSources) * per_src, -1); // sentinel half stays -1
    for (int src = 0; src < kNumKvSources; ++src) {
        const auto& tbl = host_page_tables_[slot_id][src];
        int32_t* orig = h.data() + static_cast<size_t>(src) * per_src;
        for (int i = pi0[src]; i < pi1[src]; ++i) orig[i - pi0[src]] = tbl[static_cast<size_t>(i)];
    }
    // Synchronous: arming happens at admission, never inside a forward.
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        set_vmm_gpu_sync_lost();
        return false;
    }
    if (cudaMemcpy(r.d_ids, h.data(), h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        set_vmm_gpu_sync_lost();
        return false;
    }
    r.start = replay_start;
    r.keep = keep_len;
    r.pi0 = pi0;
    r.pi1 = pi1;
    r.armed = true;
    ++rr_armed_;
    return true;
}

bool Ds41KvPool::apply_resume_redirect(int slot_id, int src_idx, bool suppress, cudaStream_t stream) {
    if (!resume_redirect_armed(slot_id) || src_idx < 0 || src_idx >= kNumKvSources) return true;
    const auto& r = rr_[static_cast<size_t>(slot_id)];
    const int n = r.pi1[src_idx] - r.pi0[src_idx];
    if (n <= 0 || r.d_ids == nullptr) return true;
    const size_t per_src = 2u * static_cast<size_t>(r.cap_per_src);
    // suppress: copy the -1 sentinels (writers skip negative pages); otherwise restore the ids.
    const int32_t* from = r.d_ids + static_cast<size_t>(src_idx) * per_src + (suppress ? r.cap_per_src : 0);
    int32_t* dst = d_page_tables_ +
        static_cast<size_t>(slot_id * kNumKvSources + src_idx) * max_pages_per_slot_ + r.pi0[src_idx];
    return cudaMemcpyAsync(dst, from, static_cast<size_t>(n) * sizeof(int32_t),
                           cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
}

void Ds41KvPool::disarm_resume_redirect(int slot_id) noexcept {
    if (!resume_redirect_armed(slot_id)) return;
    // Host state only: page-table rows are restored after each redirected write on stream_.
    auto& r = rr_[static_cast<size_t>(slot_id)];
    r.start = r.keep = 0;
    r.pi0.fill(0);
    r.pi1.fill(0);
    r.armed = false;
    if (rr_armed_ > 0) --rr_armed_;
}

void Ds41KvPool::disarm_completed_resume_redirects() noexcept {
    if (rr_armed_ <= 0) return;
    for (int sl = 0; sl < max_slots_ && rr_armed_ > 0; ++sl) {
        if (resume_redirect_armed(sl) && slot_seq_len_[static_cast<size_t>(sl)] >= rr_[static_cast<size_t>(sl)].keep) {
            disarm_resume_redirect(sl);
        }
    }
}
