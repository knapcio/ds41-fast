// src/runtime/26d_tp2_idle_load.cuh — experts that short prompts usually need, read while idle (ds41_tp2_idle_load.hpp)
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/26d_tp2_idle_load.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

// Called again and again while no request runs, under the lock of the engine: a pass starts after the piece that runs.
// Reads one piece into the slots of the prefill stream, which only a prefill uses, and copies it into resident slots.
// Nothing is open when it returns: no read, no copy, no decode request.
//
// Nobody asked for these experts. If a read or a copy fails, the slots of the piece are empty, the idle load is off until
// the next start and requests run as before. False only if the last pass does not end, the GPU does not answer or a read
// does not come back: then nobody knows what a slot holds.
bool Ds41Tp4Runtime::tp2_idle_load(uint32_t* next_ms, std::string* err_out) {
    *next_ms = 0u;
    if (!tp2_idle_.on() || !nvme_offload_active_) return true;
    const auto off = [&](const char* why) {
        std::fprintf(stderr, "[ds41_tp2] rank=%d idle load is off until the next start: %s\n", weights_->rank(), why);
        tp2_idle_.init(0u);
        *next_ms = 0u;
        return true;
    };
    if (nvme_offload_is_faulted()) return off("the offload has a fault"); // the next request reports it
    *next_ms = tp2_idle_.wait_ms(fault_seq_, ds41::tp2::steady_now_ns());
    if (*next_ms > 0u || prefill_parked_) {
        *next_ms = std::max(*next_ms, 1u);
        return true;
    }

    struct PoisonGuard {
        Ds41Tp4Runtime* rt;
        ~PoisonGuard() { if (rt) rt->poison_nvme_offload(); }
    } guard{this};
    const auto fail = [&](const char* what) {
        if (err_out && err_out->empty()) *err_out = std::string("DS41_TP2_IDLE_LOAD: ") + what;
        return false;
    };
    if (!tp2_quiesce_decode(err_out) || !sync_all_streams_for_vmm_unmap()) return fail("the last pass has not ended");

    std::vector<ds41::tp2::PrefillAdmitEntry> plan;
    uint32_t layer = 0u;
    for (; plan.empty() && !tp2_idle_.done(); tp2_idle_.loaded(static_cast<uint32_t>(plan.size()))) {
        layer = tp2_idle_.layer();
        tp2_proxy_.plan_idle_load(layer, tp2_idle_.values(layer), tp2_idle_.worst(), tp2_idle_.piece(), plan);
    }
    if (!plan.empty()) {
        std::sort(plan.begin(), plan.end(), [](const auto& a, const auto& b) noexcept { return a.expert_id < b.expert_id; });
        std::vector<uint16_t> need;
        for (const auto& p : plan) need.push_back(p.expert_id);
        const auto n = static_cast<uint32_t>(need.size());
        const char* const test = std::getenv("DS41_TEST_IDLE_LOAD_FAULT"); // read, copy
        if (test && std::strcmp(test, "read") == 0) tp2_pf_stream_.fail_next_read();

        // Nothing goes into a resident slot before the whole piece is here.
        tp2_pf_stream_.begin_layer(static_cast<int>(layer), need);
        const bool read = tp2_pf_stream_.next_wave(0u, {n, n}) == n;
        bool     copied = read;
        tp2_idle_bad_   = 0u;
        if (read) {
            const uint64_t  id   = tp2_pf_stream_.next_id();
            const int       bank = static_cast<int>(id & 1u);
            uint32_t* const ctrs = d_tp2_work_ctrs_ + 4 * (1 + bank); // every launch clears what it uses
            std::string why;
            copied = check_cuda(cudaMemsetAsync(ctrs + 1, 0, sizeof(uint32_t), stream_), "tp2 idle load", &why);
            for (size_t i = 0u; copied && i < n; ++i) {
                const uint8_t* const src = tp2_pf_stream_.slot_ref(static_cast<int>(layer), need[i]);
                copied = src != nullptr && tp2_proxy_.admit_prefill_expert(plan[i], [&](uint8_t* dst_ref) {
                    return check_cuda(ds41::tp2_split_moe::launch_tp2_fill_resident_slot(
                                          dst_ref, src, static_cast<size_t>(tp2_pool_backing_.slot_bytes), ctrs, ctrs + 1,
                                          sm_count_, stream_), "tp2 idle load", &why);
                }, /*used=*/false);
            }
            copied = copied && tp2_pf_stream_.launched(id, 0u, n, {}, [&] {
                return check_cuda(cudaEventRecord(tp2_pf_bank_ev_[bank], stream_), "tp2 idle load", &why);
            });
            copied = copied && check_cuda(cudaMemcpyAsync(&tp2_idle_bad_, ctrs + 1, sizeof(tp2_idle_bad_),
                                                          cudaMemcpyDeviceToHost, stream_),
                                          "tp2 idle load", &why);
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("the GPU does not answer");
        if (test && std::strcmp(test, "copy") == 0) tp2_idle_bad_ = 1u;
        const bool ok = copied && tp2_idle_bad_ == 0u;
        if (!ok) {
            (void)cudaGetLastError(); // the stream is fine, so the next launch must not report this one
            tp2_proxy_.drop_idle_experts(plan);
        }
        if (!tp2_pf_stream_.reset()) return fail("a read does not come back");
        if (!ok) {
            guard.rt = nullptr;
            return off(read ? "a copy failed" : "a read failed");
        }
        tp2_idle_loaded_ += n;
    }
    guard.rt = nullptr;
    if (tp2_idle_.done()) {
        const uint64_t n = ++tp2_idle_pauses_;
        if ((n & (n - 1ULL)) == 0ULL) {
            std::fprintf(stderr, "[ds41_tp2] rank=%d idle load %llu: %llu experts since the start\n", weights_->rank(),
                         static_cast<unsigned long long>(n), static_cast<unsigned long long>(tp2_idle_loaded_));
        }
    }
    *next_ms = 1u;
    return true;
}
