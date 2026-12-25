// src/runtime/26c_tp2_ws_loan.cuh — the prefill workspace as expert slots during decode (ds41_tp2_ws_loan.hpp)
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/26c_tp2_ws_loan.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

// Work that does not claim the workspace (drafts, slot copies) stays in the rows that a sliced prefill leaves to it. The
// heads are never shorter.
static_assert(ds41::tp2_ws::kHeadRows == ds41::prefill_slice::kForeignRows);

// One number per slot that changes with any of its words (DS41_TP2_WS_LOAN=2).
static __global__ void rt_tp2_slot_sum_kernel(uint8_t* const* slots, uint64_t bytes, uint64_t* out) {
    const uint4* const p = reinterpret_cast<const uint4*>(slots[blockIdx.x]);
    uint64_t sum = 0ULL;
    for (uint64_t i = threadIdx.x; i < bytes / sizeof(uint4); i += blockDim.x) {
        const uint4 v = p[i];
        const uint64_t a = (static_cast<uint64_t>(v.y) << 32) | v.x, b = (static_cast<uint64_t>(v.w) << 32) | v.z;
        sum += (a ^ (a >> 29)) * (2ULL * i + 0x9E3779B97F4A7C15ULL) + (b ^ (b >> 31)) * (2ULL * i + 0xC2B2AE3D27D4EB4FULL);
    }
    atomicAdd(reinterpret_cast<unsigned long long*>(out + blockIdx.x), static_cast<unsigned long long>(sum));
}

// Moves whole slots, `pairs` holds the target and the source of each. One block copies kSlotMoveBlock bytes, which is about
// twice as fast as one cudaMemcpyAsync per slot.
constexpr uint64_t kSlotMoveBlock = 128ULL << 10;
static __global__ void rt_tp2_slot_move_kernel(uint8_t* const* pairs, uint64_t bytes, unsigned int blocks_per_slot) {
    const unsigned int slot = blockIdx.x / blocks_per_slot;
    const uint64_t     at   = (blockIdx.x % blocks_per_slot) * kSlotMoveBlock;
    uint4* const       dst  = reinterpret_cast<uint4*>(pairs[2u * slot] + at);
    const uint4* const src  = reinterpret_cast<const uint4*>(pairs[2u * slot + 1u] + at);
    const uint64_t     n    = min(kSlotMoveBlock, bytes - at) / sizeof(uint4);
    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

// Cuts the workspace into slots and shares `loan` of them, which all ranks agreed on, among the layers.
bool Ds41Tp4Runtime::plan_tp2_ws_loan(const std::array<uint32_t, kNumLayers>& caps, uint32_t total_slots, uint32_t loan,
                                      ds41::tp2_budget::CapProfile profile, uint64_t stride, std::string* err_out) {
    namespace ws = ds41::tp2_ws;
    tp2_ws_slots_.clear();
    tp2_ws_regions_.clear();
    tp2_pool_backing_.loan_count.fill(0u);
    if (tp2_ws_mode_ == ws::Mode::Off) return true;
    loan = std::min(loan, kNumLayers * kNumRoutedExperts - total_slots);
    if (loan == 0u) {
        std::fprintf(stderr, "[ds41_tp2] rank=%d WARNING: DS41_TP2_WS_LOAN has no effect, a rank has no slots to lend\n",
                     weights_->rank());
        return true;
    }
    tp2_ws_regions_ = ws::cut_slots(tp2_ws_tails_, stride);
    for (const ws::Region& r : tp2_ws_regions_) {
        for (uint32_t i = 0u; i < r.slots && tp2_ws_slots_.size() < loan; ++i) {
            tp2_ws_slots_.push_back(reinterpret_cast<uint8_t*>(r.first + i * stride));
        }
    }
    if (tp2_ws_slots_.size() != loan) {
        if (err_out) *err_out = "DS41_TP2_WS_LOAN: the workspace has fewer slots than this rank has offered";
        return false;
    }

    // The layers get what a budget with that many more slots would give them.
    std::array<uint32_t, kNumLayers> target = caps;
    uint32_t lo = 0u, hi = 0u;
    if (!tp2_stage_a::compute_stage_a_layer_caps_for_total(total_slots + loan, target, lo, hi, nvme_spec().min_layer_cap, profile)) {
        target = caps;
    }
    tp2_pool_backing_.loan_begin = caps;
    tp2_pool_backing_.loan_count = ws::split_loan(caps, target, loan, static_cast<uint32_t>(kNumRoutedExperts));
    size_t at = 0u;
    for (size_t l = 0; l < caps.size(); ++l) {
        tp2_pool_backing_.loan_slots[l] = tp2_ws_slots_.data() + at;
        at += tp2_pool_backing_.loan_count[l];
    }
    if (!check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_tp2_ws_ptrs_), loan * 4u * sizeof(uint8_t*), cudaHostAllocMapped),
                    "tp2 workspace loan slots", err_out)) {
        return false;
    }
    std::fprintf(stderr, "[ds41_tp2] rank=%d workspace loan on: %u more expert slots (%llu MiB) in the scratch buffers, for passes "
                 "with up to %d rows%s\n", weights_->rank(), loan, static_cast<unsigned long long>((loan * stride) >> 20),
                 tp2_ws_owner_.head_rows, tp2_ws_mode_ == ws::Mode::Check ? " (checked before every pass)" : "");
    return true;
}

// Called first in every forward pass, on all ranks with the same rows. Work outside of one that needs more than the heads
// of the scratch buffers calls it too.
bool Ds41Tp4Runtime::tp2_ws_claim(int rows, std::string* err_out) {
    namespace ws = ds41::tp2_ws;
    if (tp2_ws_slots_.empty() || !nvme_offload_active_) return true;
    const bool     check = tp2_ws_mode_ == ws::Mode::Check;
    const bool     lent  = tp2_ws_owner_.lent;
    const ws::Step step  = tp2_ws_owner_.next(rows, prefill_parked_);
    if (step == ws::Step::Keep && !(check && lent)) return true;

    // The new owner is set. After a failure below, also an exception, no later pass may rely on it.
    struct PoisonGuard {
        Ds41Tp4Runtime* rt;
        ~PoisonGuard() { if (rt) rt->poison_nvme_offload(); }
    } guard{this};
    // Behind this the proxy has answered every request, and no stream uses the buffers or the slots.
    const uint64_t t0 = ds41::tp2::steady_now_ns();
    if (!tp2_quiesce_decode(err_out)) return false;
    if (!sync_all_streams_for_vmm_unmap() || (check && lent && !tp2_ws_check()) ||
        (step == ws::Step::Lend && !tp2_proxy_.open_loan()) || (step == ws::Step::TakeBack && !tp2_ws_take_back(t0))) {
        if (err_out) *err_out = "The prefill workspace could not change hands (DS41_TP2_WS_LOAN)";
        return false;
    }
    if (check && step != ws::Step::Keep) tp2_ws_seen_.assign(tp2_ws_slots_.size(), {});
    guard.rt = nullptr;
    return true;
}

bool Ds41Tp4Runtime::tp2_ws_take_back(uint64_t t0) {
    const uint64_t bytes  = tp2_pool_backing_.resident_slot_stride();
    const auto     blocks = static_cast<unsigned int>((bytes + kSlotMoveBlock - 1ULL) / kSlotMoveBlock);
    uint8_t**      d_ptrs = nullptr;
    uint32_t       moved = 0u, evicted = 0u;
    if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ptrs), h_tp2_ws_ptrs_, 0) != cudaSuccess ||
        !tp2_proxy_.close_loan([&](uint8_t* dst, uint8_t* src) {
            h_tp2_ws_ptrs_[2u * moved]      = dst;
            h_tp2_ws_ptrs_[2u * moved + 1u] = src;
            ++moved;
        }, &evicted)) {
        return false;
    }
    if (moved > 0u) {
        rt_tp2_slot_move_kernel<<<moved * blocks, 256, 0, stream_>>>(d_ptrs, bytes, blocks);
        if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        if (tp2_ws_mode_ == ds41::tp2_ws::Mode::Check) {
            bool same = tp2_ws_sums(2u * moved);
            for (uint32_t i = 0u; same && i < moved; ++i) same = tp2_ws_sum(2u * i) == tp2_ws_sum(2u * i + 1u);
            if (!same) {
                std::fprintf(stderr, "[ds41_tp2] rank=%d workspace loan: a moved expert differs\n", weights_->rank());
                return false;
            }
        }
    }
    const uint64_t n = ++tp2_ws_returns_;
    if ((n & (n - 1ULL)) == 0ULL) {
        std::fprintf(stderr, "[ds41_tp2] rank=%d workspace loan %llu given back: %u experts evicted, %u moved, %.1f ms\n",
                     weights_->rank(), static_cast<unsigned long long>(n), evicted, moved,
                     static_cast<double>(ds41::tp2::steady_now_ns() - t0) * 1e-6);
    }
    return true;
}

// Test mode: the sums of the first `n` slots in h_tp2_ws_ptrs_.
bool Ds41Tp4Runtime::tp2_ws_sums(uint32_t n) {
    const size_t at = 2u * tp2_ws_slots_.size();
    uint8_t** d_ptrs = nullptr;
    std::fill(h_tp2_ws_ptrs_ + at, h_tp2_ws_ptrs_ + at + n, nullptr);
    if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ptrs), h_tp2_ws_ptrs_, 0) != cudaSuccess) return false;
    rt_tp2_slot_sum_kernel<<<n, 256, 0, stream_>>>(d_ptrs, tp2_pool_backing_.resident_slot_stride(),
                                                   reinterpret_cast<uint64_t*>(d_ptrs + at));
    return cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(stream_) == cudaSuccess;
}

// Test mode: a loan slot with the same expert as at the last call must hold the same bytes.
bool Ds41Tp4Runtime::tp2_ws_check() {
    std::copy(tp2_ws_slots_.begin(), tp2_ws_slots_.end(), h_tp2_ws_ptrs_);
    if (!tp2_ws_sums(static_cast<uint32_t>(tp2_ws_slots_.size()))) return false;
    bool ok = true;
    size_t k = 0;
    for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
        for (uint32_t i = 0u; i < tp2_pool_backing_.loan_count[l]; ++i, ++k) {
            const uint32_t slot = tp2_pool_backing_.loan_begin[l] + i;
            const std::pair<uint16_t, uint64_t> now{tp2_cache_dir_.layer(l).eid_of_slot(slot), tp2_ws_sum(k)};
            const auto before = std::exchange(tp2_ws_seen_[k], now);
            if (now.first == ds41::tp2::kInvalidExpert || before.second == 0ULL || before.first != now.first ||
                before.second == now.second) {
                continue;
            }
            std::fprintf(stderr, "[ds41_tp2] rank=%d workspace loan: expert %u of layer %u changed in slot %u (%p)\n",
                         weights_->rank(), static_cast<unsigned>(now.first), l, slot, static_cast<void*>(tp2_ws_slots_[k]));
            ok = false;
        }
    }
    ++tp2_ws_checks_;
    if ((tp2_ws_checks_ & (tp2_ws_checks_ - 1ULL)) == 0ULL) {
        std::fprintf(stderr, "[ds41_tp2] rank=%d workspace loan: check %llu, %s\n", weights_->rank(),
                     static_cast<unsigned long long>(tp2_ws_checks_), ok ? "no change" : "FAILED");
    }
    return ok;
}
