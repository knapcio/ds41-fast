// src/engine/08b_nvme_kv_state.cuh — per-rank state of the NVMe prefix-cache tier (DS41_NVME_KV)
#ifndef DS41_ENGINE_TU
#error "src/engine/08b_nvme_kv_state.cuh must only be included from src/ds41_engine.cu"
#endif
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
    std::chrono::steady_clock::time_point next_maint{}, next_tick{}, next_expiry{};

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

    ~NvmeKvState() { shutdown(); }
    void shutdown() noexcept {
        if (!store) return;
        const bool w = writer.stop();
        const bool r = reader.stop();
        if (spill_stream && w) cudaStreamDestroy(spill_stream);
        if (restore_stream) cudaStreamDestroy(restore_stream);
        for (auto& e : half_ev) if (e) { cudaEventDestroy(e); e = nullptr; }
        if (staging && w && r) cudaFreeHost(staging); // a stuck disk call keeps its buffer
        staging = nullptr;
        spill_stream = restore_stream = nullptr;
        if (w && r) store->close();
        store.reset();
    }
};

// Call before a slot's pages, snapshot or token history are freed or rewritten: no spill copy
// from the slot is running or will run afterwards.
inline void nvme_kv_cancel_slot(std::unique_ptr<NvmeKvState>& tier, int32_t slot) {
    if (tier) tier->writer.cancel_slot(slot);
}
