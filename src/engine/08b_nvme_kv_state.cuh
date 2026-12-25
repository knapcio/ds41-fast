// src/engine/08b_nvme_kv_state.cuh — per-rank state of the NVMe prefix-cache tier (DS41_NVME_KV)
#ifndef DS41_ENGINE_TU
#error "src/engine/08b_nvme_kv_state.cuh must only be included from src/ds41_engine.cu"
#endif
// Pin libds41_fast.so permanently resident (RTLD_NODELETE + extra loader ref) so
// dlclose() NEVER unmaps .text while quarantined GPU/Sparknet/NVMe threads may still run!
inline bool pin_self_shared_library_for_quarantine() noexcept {
#if defined(__linux__)
    static std::atomic<bool> s_pinned{false};
    if (s_pinned.load(std::memory_order_acquire)) return true;
    Dl_info dli{};
    if (::dladdr(reinterpret_cast<const void*>(&pin_self_shared_library_for_quarantine), &dli) != 0 &&
        dli.dli_fname != nullptr && dli.dli_fname[0] != '\0') {
        if (::dlopen(dli.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE) != nullptr) {
            s_pinned.store(true, std::memory_order_release);
            return true;
        }
    }
    return false;
#else
    return true;
#endif
}

// Null unless the tier is on. Policy and file format: include/ds41_nvme_kv_{tier,store}.hpp.
struct NvmeKvState {
    ds41::nvme_kv::TierConfig cfg;
    std::shared_ptr<ds41::nvme_kv::Store> store;
    ds41::nvme_kv::Writer writer;
    ds41::nvme_kv::Reader reader;
    uint8_t* staging = nullptr;      // pinned: Reader::kStagingBytes + one block for the writer
    cudaStream_t spill_stream = nullptr;
    cudaStream_t restore_stream = nullptr;
    cudaEvent_t half_ev[2] = {nullptr, nullptr};
    // Unified atomic terminal GPU fence-loss flag covering BOTH spill_stream (D2H) and
    // restore_stream (H2D/D2H): prevents recycling pages, unmapping VMM slabs, reusing
    // staging in the writer thread, or freeing pinned staging/streams under unresolved DMA!
    std::shared_ptr<std::atomic<bool>> gpu_sync_lost = std::make_shared<std::atomic<bool>>(false);
    std::chrono::steady_clock::time_point next_maint{}, next_tick{}, next_retain{};

    // Rank 0 only.
    struct Seen {
        uint64_t serial = 0, lru = 0;
        std::chrono::steady_clock::time_point since{};
        bool done = false; // stored, covered, too short, or came from the disk
    };
    ds41::nvme_kv::Index index;
    std::vector<Seen> seen;
    std::unordered_map<uint64_t, std::pair<ds41::nvme_kv::RecordMeta, std::vector<uint64_t>>> announced;
    uint64_t restores = 0, restore_failures = 0;
    bool restores_off = false; // the reader of some rank is dead(): every further restore would fail and drop its record

    bool has_gpu_sync_lost() const noexcept {
        return gpu_sync_lost && gpu_sync_lost->load(std::memory_order_acquire);
    }
    bool detached_threads = false;
    bool has_detached_threads() const noexcept { return detached_threads; }

    ~NvmeKvState() { (void)shutdown(); }
    // Returns true if both worker threads exited cleanly without detaching; false if any
    // thread was detached (caller must pin libds41_fast.so resident across dlclose!).
    bool shutdown() noexcept {
        if (!store) return !detached_threads;
        const bool w = writer.stop();
        const bool r = reader.stop();
        if (!w || !r) {
            detached_threads = true;
            (void)pin_self_shared_library_for_quarantine();
        }
        const bool gpu_ok = !has_gpu_sync_lost();
        if (spill_stream && w && gpu_ok) cudaStreamDestroy(spill_stream);
        if (restore_stream && gpu_ok) cudaStreamDestroy(restore_stream);
        for (auto& e : half_ev) if (e) { cudaEventDestroy(e); e = nullptr; }
        // Quarantine pinned staging if a disk call hung OR spill/restore GPU stream sync failed!
        if (staging && w && r && gpu_ok) cudaFreeHost(staging);
        staging = nullptr;
        spill_stream = restore_stream = nullptr;
        if (w && r) store->close();
        store.reset();
        return !detached_threads;
    }
};

// Call before a slot's pages, snapshot or token history are freed or rewritten: no spill copy
// from the slot is running or will run afterwards.
inline void nvme_kv_cancel_slot(std::unique_ptr<NvmeKvState>& tier, int32_t slot) noexcept {
    if (tier) tier->writer.cancel_slot(slot);
}

inline bool nvme_kv_gpu_sync_lost(const std::unique_ptr<NvmeKvState>& tier) noexcept {
    return tier && tier->has_gpu_sync_lost();
}
