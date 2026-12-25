// src/runtime/26d_tp2_idle_load.cuh — experts that short prompts usually need, read while idle (ds41_tp2_idle_load.hpp)
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/26d_tp2_idle_load.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

// Called again and again while no request runs, under the lock of the engine: a pass starts after the piece that runs.
// Reads one piece into the slots of the prefill stream, which only a prefill uses, and copies it into resident slots.
// Nothing is open when it returns: no read, no copy, no decode request.
bool Ds41Tp4Runtime::tp2_idle_load(uint32_t* next_ms, std::string* err_out) {
    *next_ms = 0u;
    if (!tp2_idle_.on() || !nvme_offload_active_) return true;
    *next_ms = tp2_idle_.wait_ms(fault_seq_, ds41::tp2::steady_now_ns());
    if (*next_ms > 0u || prefill_parked_) {
        *next_ms = std::max(*next_ms, 1u);
        return true;
    }

    // A slot is undefined after a failure below, also after an exception, so no later pass may use the experts.
    struct PoisonGuard {
        Ds41Tp4Runtime* rt;
        ~PoisonGuard() { if (rt) rt->poison_nvme_offload(); }
    } guard{this};
    const auto fail = [&](const char* what) {
        if (err_out && err_out->empty()) *err_out = std::string("DS41_TP2_IDLE_LOAD: ") + what;
        return false;
    };
    if (nvme_offload_is_faulted() || !tp2_quiesce_decode(err_out) || !sync_all_streams_for_vmm_unmap()) {
        return fail("the last pass has not ended");
    }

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
        const auto n_all = static_cast<uint32_t>(need.size());
        tp2_pf_stream_.begin_layer(static_cast<int>(layer), need);
        for (size_t at = 0u; at < need.size();) {
            const size_t n = tp2_pf_stream_.next_wave(at, {n_all, n_all});
            if (n == 0u) return fail("a read failed");
            const uint64_t id   = tp2_pf_stream_.next_id();
            const int      bank = static_cast<int>(id & 1u);
            for (size_t i = at; i < at + n; ++i) {
                if (!tp2_admit_seed(plan[i], tp2_pf_stream_.slot_ref(static_cast<int>(layer), need[i]), bank, err_out,
                                    /*used=*/false)) {
                    return fail("a copy failed");
                }
            }
            if (!tp2_pf_stream_.launched(id, at, n, {}, [&] {
                    return check_cuda(cudaEventRecord(tp2_pf_bank_ev_[bank], stream_), "tp2 idle load record", err_out);
                })) {
                return fail("a copy failed");
            }
            at += n;
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !drain_tp2_pf_prestream(err_out)) return fail("a copy failed");
        tp2_idle_loaded_ += n_all;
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
