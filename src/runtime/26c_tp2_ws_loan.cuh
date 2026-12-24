// src/runtime/26c_tp2_ws_loan.cuh — the prefill workspace as expert slots during decode (ds41_tp2_ws_loan.hpp)
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/26c_tp2_ws_loan.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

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

// Cuts the workspace into slots and shares them among the layers. All ranks use the same number of slots per level.
bool Ds41Tp4Runtime::plan_tp2_ws_loan(const std::array<uint32_t, kNumLayers>& caps, uint32_t total_slots,
                                      ds41::tp2_budget::CapProfile profile, uint64_t stride, std::string* err_out) {
    namespace ws = ds41::tp2_ws;
    tp2_ws_slots_.clear();
    tp2_ws_regions_.clear();
    tp2_ws_layer_slots_ = {};
    tp2_pool_backing_.loan_count.fill(0u);
    const auto slots = ws::cut_slots(tp2_ws_plan_, stride, tp2_ws_regions_);
    struct Offer {
        ws::LevelCounts slots;
        int32_t         keep_rows;
    };
    const Offer own{ws::count_levels(slots), tp2_ws_keep_rows_};
    std::array<Offer, kWorldSize> offers{};
    offers[0] = own;
    int ranks = 1;
    if (weights_->world_size() > 1 && comm_.allgather_host_small) {
        ranks = weights_->world_size();
        if (!comm_.allgather_host_small(&own, offers.data(), sizeof(own), comm_seq_++)) {
            if (err_out) *err_out = "DS41_TP2_WS_LOAN agreement failed";
            return false;
        }
    }
    ws::LevelCounts use{};
    for (size_t k = 0; k < ws::kLevels; ++k) {
        use[k] = kNumLayers * kNumRoutedExperts - total_slots;
        for (int r = 0; r < ranks; ++r) {
            const Offer& o = offers[static_cast<size_t>(r)];
            use[k] = o.keep_rows == own.keep_rows ? std::min(use[k], o.slots[k]) : 0u;
        }
    }
    if (use[0] == 0u) {
        if (tp2_ws_mode_ != ws::Mode::Off) {
            std::fprintf(stderr, "[ds41_tp2] rank=%d WARNING: DS41_TP2_WS_LOAN has no effect, this rank lends %u slots\n",
                         weights_->rank(), own.slots[0]);
        }
        return true;
    }

    // From the level that stays longest to the first: each time the layers get what a budget of that size would give.
    std::array<uint32_t, kNumLayers> have = caps;
    std::array<std::vector<uint8_t*>, kNumLayers> of_layer;
    uint32_t given = 0u;
    for (size_t k = ws::kLevels; k-- > 0;) {
        std::array<uint32_t, kNumLayers> target = have;
        uint32_t lo = 0u, hi = 0u;
        if (!tp2_stage_a::compute_stage_a_layer_caps_for_total(total_slots + use[k], target, lo, hi, nvme_spec().min_layer_cap, profile)) {
            target = have;
        }
        const auto more = ws::split_loan(have, target, use[k] - given, static_cast<uint32_t>(kNumRoutedExperts));
        for (size_t l = 0; l < more.size(); ++l) {
            for (uint32_t i = 0u; i < more[l]; ++i) of_layer[l].push_back(reinterpret_cast<uint8_t*>(slots[given++].at));
            have[l] += more[l];
            tp2_ws_layer_slots_[k][l] = static_cast<uint32_t>(of_layer[l].size());
        }
    }
    for (const auto& s : of_layer) tp2_ws_slots_.insert(tp2_ws_slots_.end(), s.begin(), s.end());
    size_t at = 0u;
    for (size_t l = 0; l < of_layer.size(); ++l) {
        tp2_pool_backing_.loan_begin[l] = caps[l];
        tp2_pool_backing_.loan_count[l] = static_cast<uint32_t>(of_layer[l].size());
        tp2_pool_backing_.loan_slots[l] = tp2_ws_slots_.data() + at;
        at += of_layer[l].size();
    }
    if (!check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_tp2_ws_ptrs_), at * 4u * sizeof(uint8_t*), cudaHostAllocMapped),
                    "tp2 workspace loan slots", err_out)) {
        return false;
    }
    std::string stay;
    for (size_t k = 1; k < ws::kLevels && ws::kLevelRows[k] <= tp2_ws_keep_rows_; ++k) {
        stay += (k > 1 ? ", " : ". Left at ") + std::to_string(ws::kLevelRows[k]) + ": " + std::to_string(use[k]);
    }
    std::fprintf(stderr, "[ds41_tp2] rank=%d workspace loan on: %u more expert slots (%llu MiB) in the scratch buffers, for passes "
                 "with up to %d rows%s%s\n", weights_->rank(), use[0], static_cast<unsigned long long>((use[0] * stride) >> 20),
                 ws::kLevelRows[0], stay.c_str(), tp2_ws_mode_ == ws::Mode::Check ? " (checked before every pass)" : "");
    return true;
}

// Called first in every forward pass, on all ranks with the same rows.
bool Ds41Tp4Runtime::tp2_ws_claim(int rows, std::string* err_out) {
    namespace ws = ds41::tp2_ws;
    if (tp2_ws_slots_.empty() || !nvme_offload_active_) return true;
    const bool     check = tp2_ws_mode_ == ws::Mode::Check;
    const bool     lent  = tp2_ws_owner_.lent();
    const ws::Step step  = tp2_ws_owner_.next(ws::level_of(rows, tp2_ws_keep_rows_), prefill_parked_);
    if (step == ws::Step::Keep && !(check && lent)) return true;

    // The proxy has answered every request, and no stream uses the buffers or the slots.
    const uint64_t t0 = ds41::tp2::steady_now_ns();
    if (!tp2_quiesce_decode(err_out)) return false;
    if (!sync_all_streams_for_vmm_unmap()) {
        if (err_out) *err_out = "GPU synchronization failed before the workspace changed hands";
        return false;
    }
    bool ok = !(check && lent) || tp2_ws_check();
    if (ok && step == ws::Step::Lend) ok = tp2_proxy_.open_loan();
    if (ok && step == ws::Step::TakeBack) ok = tp2_ws_take_back(rows, t0);
    if (ok && check && step != ws::Step::Keep) {
        tp2_ws_seen_.assign(tp2_ws_slots_.size(), {});
        ok = !tp2_ws_owner_.lent() || tp2_ws_check();
    }
    if (ok) return true;
    poison_nvme_offload();
    if (err_out) *err_out = "The prefill workspace could not change hands (DS41_TP2_WS_LOAN)";
    return false;
}

bool Ds41Tp4Runtime::tp2_ws_take_back(int rows, uint64_t t0) {
    const uint64_t bytes  = tp2_pool_backing_.resident_slot_stride();
    const auto     blocks = static_cast<unsigned int>((bytes + kSlotMoveBlock - 1ULL) / kSlotMoveBlock);
    uint8_t**      d_ptrs = nullptr;
    uint32_t       moved = 0u, evicted = 0u;
    if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ptrs), h_tp2_ws_ptrs_, 0) != cudaSuccess ||
        !tp2_proxy_.close_loan(tp2_ws_layer_slots_[tp2_ws_owner_.held], [&](uint8_t* dst, uint8_t* src) {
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
        uint32_t left = 0u;
        for (uint32_t s : tp2_ws_layer_slots_[tp2_ws_owner_.held]) left += s;
        std::fprintf(stderr, "[ds41_tp2] rank=%d workspace loan %llu: %u slots left for a pass with %d rows, %u experts evicted, %u "
                     "moved, %.1f ms\n", weights_->rank(), static_cast<unsigned long long>(n), left, rows, evicted, moved,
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
