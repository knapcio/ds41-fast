#pragma once
#include "ds41_tp2_doorbell_abi.hpp"
#include <chrono>
#include <string>

// The runtime's two waits on the real doorbell, with a clock we can stop between loads.
namespace quiesce {
namespace ds41 { using ::ds41::arm64_dsb_sy; }
namespace ds41::tp2 {
using ::ds41::tp2::abi_host_load_acquire_u64;
using ::ds41::tp2::kTp2FaultTimeout;
inline uint64_t (*clock_ns)() = nullptr;
inline uint64_t steady_now_ns() {
    if (clock_ns) return clock_ns();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void cpu_relax() {}
}

struct Ds41Tp4Runtime {
    ::ds41::tp2::Tp2DoorbellAbi* tp2_doorbell_host_;
    uint32_t* tp2_gpu_fault_host_;
    bool link_guard_;
    bool poisoned = false;
    struct Proxy { bool residents_in_place() const { return true; } } tp2_proxy_{};
    bool tp2_finish_broken_pass(std::string*) { return true; }
    bool tp2_rotate_idle_ = false; // DS41_TP1_ROTATE_IDLE
    void* stream_ = nullptr;
    int cudaStreamSynchronize(void*) { return 0; }
    bool check_cuda(int rc, const char*, std::string*) { return rc == 0; }
    bool nvme_offload_is_faulted() const {
        return tp2_doorbell_host_->load_fault_acquire() || __atomic_load_n(tp2_gpu_fault_host_, __ATOMIC_ACQUIRE);
    }
    void poison_nvme_offload() { poisoned = true; }
    bool tp2_quiesce_decode(std::string*);
};

#include "tp2_quiesce.inc"
} // namespace quiesce
