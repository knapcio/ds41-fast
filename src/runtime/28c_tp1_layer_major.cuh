// src/runtime/28c_tp1_layer_major.cuh — several prefill chunks per pass over the encoder experts
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/28c_tp1_layer_major.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// Plan and order are in ds41_tp1_layer_major.hpp. This file launches the work of forward_tokens() in that order:
//   - Engram, attention, mHC, router and shared expert of a chunk are one call of forward_single_layer_impl(). With
//     tp1_lm_frame_ set it stops in front of the routed experts and leaves their input in the frame;
//   - the routed experts of all chunks are one run_tp2_prefill_wave_sweep();
//   - the step behind the experts, which forward_single_layer_impl() would run next, comes first in the next layer;
//   - layers 20..39 are forward_tokens() for one chunk after the other, handed over at the entry of layer 20.
// A group whose last chunk is short runs in forward_tokens_shared() instead, see Group::two_tails().
// No kernel is new and no chunk sees another row count than alone, so all bits are those of the run chunk by chunk.
//
// With two ranks a chunk is sequence-parallel as in forward_tokens(): each rank computes the attention and mHC of its
// block of rows, and the experts of all rows with its half of their width. The reduce-scatter that ends the experts
// comes first in finish_ffn().

// Makes the runtime work on the buffers of one frame.
struct Ds41Tp4Runtime::Tp1LmBind {
    Ds41Tp4Runtime& rt;
    Tp1LmFrame      own;
    float*          own_sub_out;

    Tp1LmBind(Ds41Tp4Runtime& r, Tp1LmFrame f) noexcept : rt(r), own_sub_out(r.d_sub_out_) {
        own.h4_b      = r.d_h4_b_;
        own.moe_out   = r.d_shared_out_;
        own.topk      = r.d_comp_topk_;
        own.topk_n    = r.d_comp_topk_n_;
        own.eids      = r.d_router_eids_;
        own.rw        = r.d_router_rw_;
        own.hc_post   = r.d_hc_post_;
        own.hc_comb   = r.d_hc_comb_;
        own.slot_ids  = r.d_slot_ids_;
        own.positions = r.d_positions_;
        if (r.tp1_lm_one_pass_) { // the frame still has the coefficients of the experts
            f.hc_post = own.hc_post;
            f.hc_comb = own.hc_comb;
        }
        set(f);
    }
    ~Tp1LmBind() {
        set(own);
        rt.d_sub_out_ = own_sub_out;
    }
    Tp1LmBind(const Tp1LmBind&) = delete;
    Tp1LmBind& operator=(const Tp1LmBind&) = delete;

private:
    void set(const Tp1LmFrame& f) noexcept {
        rt.d_h4_b_        = f.h4_b;
        rt.d_shared_out_  = f.moe_out; // the sweep adds the routed experts to the shared one in place
        rt.d_comp_topk_   = f.topk;
        rt.d_comp_topk_n_ = f.topk_n;
        rt.d_router_eids_ = f.eids;
        rt.d_router_rw_   = f.rw;
        rt.d_hc_post_     = f.hc_post;
        rt.d_hc_comb_     = f.hc_comb;
        rt.d_slot_ids_    = f.slot_ids;
        rt.d_positions_   = f.positions;
    }
};

// Whether this rank adds the shared expert of `layer`. If every rank has all of it, only the first one does.
bool Ds41Tp4Runtime::tp1_lm_has_shared(int layer) const noexcept {
    return !weights_->layer(layer).shared_replicated || weights_->rank() == 0;
}

// One pass over h4 per layer. Engram writes to h4 in front of its layers and layer 0 has no experts before it.
bool Ds41Tp4Runtime::tp1_lm_one_pass(int layer, int rows) const noexcept {
    namespace p21b = ds41::prefill_p21b;
    if (layer < 1 || layer >= kNumEncoderLayers || is_engram_layer(layer) || !mhc_w1(p21b::kMhcW1P21b, rows) ||
        !mhc_w1(p21b::kMhcW1OnePass, rows) || !mhc_onthefly_fp32_) {
        return false;
    }
    const LayerWeights& w = weights_->layer(layer);
    const auto fp32 = [](const DenseTensorView& t) { return t.valid() && t.dtype == ds41::pack::DTYPE_F32; };
    return fp32(w.hc_attn_fn) && fp32(w.hc_ffn_fn) && w.attn_norm.dtype == ds41::pack::DTYPE_BF16 &&
           w.ffn_norm.dtype == ds41::pack::DTYPE_BF16;
}

// Called by run_nvme_offload_moe_routed() behind the shared expert. d_act_fp8_ is scratch of the next attention.
bool Ds41Tp4Runtime::tp1_lm_keep_expert_input(const uint8_t* d_act_fp8, const uint8_t* d_act_scale, int M,
                                              bool run_shared, std::string* err_out) {
    if (run_shared != tp1_lm_has_shared(tp1_lm_layer_)) {
        if (err_out) *err_out = "layer-major prefill: another rank has the shared expert than expected";
        return false;
    }
    if (d_act_fp8 == tp1_lm_frame_->act_fp8 && d_act_scale == tp1_lm_frame_->act_scale) return true; // kMhcW1Frame
    const size_t bytes = static_cast<size_t>(M) * kHiddenSize;
    return check_cuda(cudaMemcpyAsync(tp1_lm_frame_->act_fp8, d_act_fp8, bytes, cudaMemcpyDeviceToDevice, stream_),
                      "tp1 layer-major act_fp8", err_out) &&
           check_cuda(cudaMemcpyAsync(tp1_lm_frame_->act_scale, d_act_scale, bytes / 32u, cudaMemcpyDeviceToDevice,
                                      stream_), "tp1 layer-major act_scale", err_out);
}

// Slots that each layer may lend now. Only contiguous cudaMalloc slabs lend: the display carve-out has its own memory
// attributes, and mode B slots are registered host memory.
std::array<uint32_t, kNumLayers> Ds41Tp4Runtime::tp1_lm_lendable(int first_lender) const noexcept {
    std::array<uint32_t, kNumLayers> n{};
    if (!nvme_offload_active_ || tp2_pool_backing_.mode != ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma) return n;
    for (int l = first_lender; l < kNumLayers; ++l) {
        const auto i = static_cast<size_t>(l);
        if (tp2_resident_cuda_ptrs_[i] == nullptr || tp2_resident_from_carveout_[i]) continue;
        const auto& dir = tp2_cache_dir_.layer(static_cast<uint32_t>(l));
        n[i] = ds41::tp1_lm::lendable_slots(dir.base_cap(), dir.pin_count());
    }
    return n;
}

int Ds41Tp4Runtime::tp1_layer_major_subchunks(int chunk_rows) const {
    if (tp1_lm_subs_ < 2 || chunk_rows <= 0 || chunk_rows > cfg_.max_batch_tokens) return 0;
    return ds41::tp1_lm::plan_largest_loan(tp1_lm_subs_, chunk_rows, tp2_pool_backing_.resident_slot_stride(),
                                           tp1_lm_lendable(), weights_->world_size(),
                                           engram_.start_prefetch_series != nullptr).frames;
}

// Why these chunks have to run one by one, null if they can share the sweeps.
const char* Ds41Tp4Runtime::tp1_lm_reject_reason(const int32_t* slot_ids, const int32_t* positions,
                                                 const ds41::tp1_lm::Group& group, const ForwardOutput* out,
                                                 uint32_t prompt_total_len) const {
    namespace lm = ds41::tp1_lm;
    const int M = group.rows();
    if (tp1_lm_subs_ < group.count || !nvme_offload_active_) return "switched off"; // always so with three or four ranks
    if (group.last_rows <= lm::kDecoderTailRows) return "last chunk too short";
    if (!ds41::tp2_wave_lm::env_tp2_prefill_eid_wave() || tp2_prefill_bank_slots_ == 0u) return "no wave sweep";
    if (!env_flag_default_on("DS41_CED_PREFILL") || !env_flag_default_on("DS41_CED_EXACT_TRIM")) return "no exact CED";
    if (tp1_lm_split()) {
        // Both chunk sizes take the split path of forward_tokens(), and nothing is left that it would gather first.
        if (!sp_prefill_eligible_for_rows(std::min(group.chunk_rows, group.last_rows))) return "no split prefill";
        if (!tp2_lm_cqsp64_on() || !tp2_lm_layers_ready() || enc_cqsp64_needs_lazy_gather_) return "no split attention";
        if (!d_sub_out_bf16_ || !d_mhc_rsqrt_) return "missing scratch";
    } else if (sp_world_ok()) {
        return "split prefill";
    }
    if (!ds41::cyclic4_ced::env_inline_win_prev()) return "no inline window";
    if (!cfg_.run_embed || cfg_.start_layer != 0 || cfg_.end_layer != kNumLayers) return "partial model";
    if (op_prof_ != nullptr) return "operator profile";
    if (prefill_slice_cuts_ != nullptr) return "prefill slices";
    if (vision_enabled_ && (pending_vision_inject_.num_embeds > 0u || pending_vision_class_)) return "image rows";
    if (pending_force_prefill_class_) return "forced prefill class";
    if (kv_pool_.has_active_fork() || kv_pool_.resume_redirects_armed() > 0) return "fork or resume";
    for (int l = 0; l < kNumLayers; ++l) {
        if (glp_post_layer_active(l) || glp_hc_fold_layer_active(l)) return "GLP";
    }
    for (int m = 1; m < M; ++m) {
        if (slot_ids[m] != slot_ids[0] || positions[m] != positions[0] + m) return "not one run of rows";
    }
    if (positions[M - 1] >= static_cast<int32_t>(prompt_total_len)) return "no prompt length";
    if (out != nullptr && (out->keep_full_logits || out->h_local_logits_out != nullptr ||
                           out->h_streams4_bf16_out != nullptr || out->h_final_hidden_bf16_out != nullptr ||
                           (!out->skip_lm_head && !out->lm_head_last_row_only))) {
        return "diagnostic output";
    }
    if (M > tp2_sweep_max_rows()) return "too many rows";
    if (!d_h4_a_ || !d_h4_b_ || !d_sub_out_ || !d_shared_out_ || !d_pre_mix_a_ || !d_moe_out_band_ || !d_comp_topk_ ||
        !d_comp_topk_n_) {
        return "missing scratch";
    }
    return nullptr;
}

struct Ds41Tp4Runtime::Tp1LmOps {
    using Carry = ds41::mhc_behind_ar::MhcLayerCarryState;

    Ds41Tp4Runtime&                                       rt;
    const int32_t*                                        slot_ids;
    const int32_t*                                        token_ids;
    const int32_t*                                        positions;
    ds41::tp1_lm::Group                                   group;
    const ds41::SampleParams*                             sample_params;
    ForwardOutput*                                        out;
    uint32_t                                              prompt_total_len;
    std::string*                                          err_out;
    std::array<Tp1LmFrame, ds41::tp1_lm::kMaxSubchunks>   frames{};
    bool                                                  lent = false;
    bool                                                  engram = false; // this pass has to end the Engram prefetch
    bool                                                  engram_series = false; // it reads the rows of all chunks
    Carry                                                 carry = Carry::none(); // what finish_ffn() left for attention()

    ~Tp1LmOps() { (void)give_back(nullptr); }

    int  rows(int s) const noexcept { return group.size(s); }
    bool split() const noexcept { return rt.tp1_lm_split(); }
    // The rows of chunk s whose attention and mHC streams this rank computes.
    int own_first(int s) const noexcept { return split() ? rt.sp_first(rows(s)) : 0; }
    int own_rows(int s) const noexcept { return split() ? rt.sp_count(rows(s)) : rows(s); }

    // Reads the rows of Engram layer kEngramLayers[li] for chunk s, or of the next Engram layer if s is behind the
    // last chunk. One layer of one chunk at a time, so the prefetch buffers of a single chunk are enough.
    void prefetch_engram(int li, int s) {
        if (s == group.count) {
            ++li;
            s = 0;
        }
        if (li >= kNumEngramLayers || !rt.engram_.start_prefetch_layer) return;
        const int first = group.first(s);
        engram |= rt.engram_.start_prefetch_layer(kEngramLayers[li], slot_ids + first, token_ids + first,
                                                  positions + first, rows(s));
        // The ranks exchange these rows behind the compute, as forward_tokens() has it.
        if (split() && rt.engram_.arm_async_prefill_roce) rt.engram_.arm_async_prefill_roce(true, li == 0, li == 1);
    }

    // Reads the rows of both Engram layers for all chunks. False: one layer of one chunk at a time, as above.
    bool prefetch_engram_series() {
        if (!rt.engram_.start_prefetch_series) return false;
        std::array<EngramSeriesChunk, ds41::tp1_lm::kMaxSubchunks> chunks{};
        for (int s = 0; s < group.count; ++s) {
            const int first = group.first(s);
            chunks[static_cast<size_t>(s)] = {slot_ids + first, token_ids + first, positions + first, rows(s),
                                              s + 1 < group.count ? frames[static_cast<size_t>(s) + 1u].engram : nullptr};
        }
        engram_series = rt.engram_.start_prefetch_series(chunks.data(), group.count);
        engram |= engram_series;
        return engram_series;
    }

    // Takes the slots and lays out the frames. False: nothing has changed and the chunks can run one by one.
    bool borrow(const ds41::tp1_lm::Loan& loan) {
        if (loan.frames != group.count || !rt.tp2_proxy_.lend_resident_slots(loan.slots)) return false;
        lent = true;
        for (int s = 0; s < group.count; ++s) {
            const auto at = [&](auto*& ptr, ds41::tp1_lm::Buffer b) {
                const auto& p = loan.at[static_cast<size_t>(s)][static_cast<size_t>(b)];
                if (p.layer < 0) return; // stays the one of the runtime
                const auto l = static_cast<uint32_t>(p.layer);
                const uint32_t first = rt.tp2_cache_dir_.layer(l).base_cap(); // without the loan
                ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(
                    rt.tp2_pool_backing_.fixed_slot_address(l, first) + p.offset);
            };
            Tp1LmFrame& f = frames[static_cast<size_t>(s)];
            f.h4_b   = rt.d_h4_b_;
            f.topk   = rt.d_comp_topk_;
            f.topk_n = rt.d_comp_topk_n_;
            at(f.h4_b, ds41::tp1_lm::kH4b);
            // The kernels count from the first row of the chunk, a frame has the rows of this rank alone.
            if (f.h4_b != rt.d_h4_b_) f.h4_b -= static_cast<size_t>(own_first(s)) * kHcMult * kHiddenSize;
            at(f.moe_out, ds41::tp1_lm::kMoeOut);
            at(f.act_fp8, ds41::tp1_lm::kActFp8);
            at(f.act_scale, ds41::tp1_lm::kActScale);
            at(f.topk, ds41::tp1_lm::kTopk);
            at(f.topk_n, ds41::tp1_lm::kTopkN);
            at(f.eids, ds41::tp1_lm::kRoutedEids);
            at(f.rw, ds41::tp1_lm::kRoutedWeights);
            at(f.hc_post, ds41::tp1_lm::kHcPost);
            at(f.hc_comb, ds41::tp1_lm::kHcComb);
            at(f.pre_mix, ds41::tp1_lm::kPreMix);
            at(f.slot_ids, ds41::tp1_lm::kSlotIds);
            at(f.positions, ds41::tp1_lm::kPositions);
            at(f.engram, ds41::tp1_lm::kEngramRaw);
        }
        for (int l = 0; l < kNumLayers; ++l) {
            const auto i = static_cast<size_t>(l);
            const uint32_t end = rt.tp2_cache_dir_.layer(static_cast<uint32_t>(l)).base_cap() + loan.slots[i];
            for (uint32_t k = end - loan.whole[i]; k < end; ++k) {
                rt.tp2_copy_refs_.push_back(rt.tp2_pool_backing_.resident_slot_ptr(static_cast<uint32_t>(l), k));
            }
        }
        if (!std::exchange(rt.tp1_lm_logged_, true)) {
            int lowest = kNumLayers - 1;
            while (lowest > ds41::tp1_lm::kLowestLender && loan.slots[static_cast<size_t>(lowest) - 1u] != 0u) --lowest;
            std::fprintf(stderr, "[ds41_tp1_lm] layer-major prefill: %d chunks of %d rows per encoder sweep, %u slots "
                         "(%llu MiB) borrowed from L%d..L%d until layer 20, %zu of them for copies of cold experts\n",
                         group.count, group.chunk_rows, loan.total_slots(),
                         static_cast<unsigned long long>(
                             (loan.total_slots() * rt.tp2_pool_backing_.resident_slot_stride()) >> 20),
                         lowest, kNumLayers - 1, rt.tp2_copy_refs_.size());
        }
        return true;
    }

    // Waits for the GPU, then gives the slots back. They stay out of the cache if the wait fails.
    bool give_back(std::string* err) {
        if (!lent) return true;
        rt.tp2_copy_refs_.clear(); // no later sweep may use them, whatever happens below
        if (std::exchange(engram_series, false)) rt.engram_.finish_prefetch(); // it writes into the slots
        if (!rt.rejoin_aux_stream_checked(err, "tp1 layer-major aux join") ||
            !check_cuda(cudaStreamSynchronize(rt.stream_), "tp1 layer-major release", err)) {
            rt.poison_nvme_offload();
            rt.mark_teardown_quarantined();
            return false;
        }
        rt.tp2_proxy_.return_resident_slots();
        lent = false;
        return true;
    }

    bool release() {
        if (!give_back(err_out)) return false;
        if (!rt.nvme_offload_is_faulted()) return true;
        if (err_out) *err_out = "NVMe fault during layer-major prefill";
        return false;
    }

    bool embed(int s) {
        const int first = group.first(s), M = rows(s);
        const size_t bytes = static_cast<size_t>(M) * sizeof(int32_t);
        const Tp1LmFrame& f = frames[static_cast<size_t>(s)];
        carry = Carry::none();
        rt.cqsp64_inv_rope_cache_.bump_epoch();
        // The host arrays outlive the forward pass, so nothing goes through the one pinned staging buffer.
        return check_cuda(cudaMemcpyAsync(f.slot_ids, slot_ids + first, bytes, cudaMemcpyHostToDevice, rt.stream_),
                             "tp1 layer-major slots", err_out) &&
               check_cuda(cudaMemcpyAsync(f.positions, positions + first, bytes, cudaMemcpyHostToDevice, rt.stream_),
                             "tp1 layer-major positions", err_out) &&
               check_cuda(cudaMemcpyAsync(rt.d_token_ids_, token_ids + first, bytes, cudaMemcpyHostToDevice, rt.stream_),
                             "tp1 layer-major tokens", err_out) &&
               rt.launch_embed_mhc_init(token_ids + first, rt.d_token_ids_, rt.d_h4_a_, f.pre_mix, M, f.topk_n,
                                        rt.d_cand_count_, err_out);
    }

    // Step 3 of forward_single_layer_impl() for a layer above 1,024 rows, with the fusion rule of forward_tokens().
    bool finish_ffn(int s, int layer) {
        const int M = rows(s), H = kHiddenSize, n = own_rows(s);
        const auto at = static_cast<size_t>(own_first(s));
        const Tp1LmFrame& f = frames[static_cast<size_t>(s)];
        const LayerWeights& next_lw = rt.weights_->layer(layer + 1);
        const bool fused = layer != kNumEncoderLayers - 1 && !is_engram_layer(layer + 1) &&
                           next_lw.hc_attn_fn.dtype == ds41::pack::DTYPE_F32 &&
                           next_lw.attn_norm.dtype == ds41::pack::DTYPE_BF16;
        // DS41_PREFILL_MHC_W1. In one pass the update of h4 waits for the output of the next attention, whose own
        // coefficients then must not take the place of those of the experts.
        const bool p21b     = fused && rt.mhc_w1(ds41::prefill_p21b::kMhcW1P21b, M);
        const bool one_pass = p21b && rt.tp1_lm_one_pass(layer + 1, M);
        const FfnToNextRows v{
            f.h4_b + at * kHcMult * H, f.hc_post + at * kHcMult, f.hc_comb + at * 16u, f.pre_mix + at * kHcMult,
            one_pass ? nullptr : rt.d_h4_a_ + at * kHcMult * H, rt.d_hc_mixes_ + at * 24u, rt.d_x_norm_ + at * H, rt.d_mhc_rsqrt_ + at,
            rt.d_act_fp8_ + at * H, rt.d_act_scale_ + at * (H / 32), n, split() ? rt.sp_stride(M) : M,
            p21b ? rt.d_pre_mix_b_ : nullptr, one_pass ? rt.d_hc_post_ : f.hc_post, one_pass ? rt.d_hc_comb_ : f.hc_comb};
        bool sinkhorn = false;
        const auto launch = [&](const auto* d_sub) {
            constexpr bool kSp = std::is_same<decltype(d_sub), const __nv_bfloat16*>::value;
            if (fused) {
                sinkhorn = rt.launch_ffn_to_next(layer, next_lw, d_sub, v);
            } else if (n > 0) {
                rt_mhc_post_update_kernel<kSp><<<dim3((H / 8 + 255) / 256, n), 256, 0, rt.stream_>>>(
                    v.h4_b, d_sub, v.post, v.comb, v.h4_out, n, H);
            }
        };
        if (split()) {
            if (!rt.run_sp_block_moe_reducescatter(f.moe_out, rt.d_sub_out_bf16_, M, err_out)) return false;
            launch(static_cast<const __nv_bfloat16*>(rt.d_sub_out_bf16_));
        } else {
            launch(static_cast<const float*>(f.moe_out));
            if (one_pass && !sinkhorn) {
                if (err_out) *err_out = "layer-major prefill: h4 was not updated";
                return false;
            }
            if (fused && !one_pass && env_prefill_discard_l2()) {
                ds41::prefill_p15o::launch_p15o_discard_l2_range(
                    f.moe_out, static_cast<size_t>(M) * H * sizeof(float), rt.stream_);
            }
        }
        carry = fused ? Carry::fully_precomputed() : Carry::none();
        carry.attn_mhc_sinkhorn_done = sinkhorn;
        // Layer 20 reads the pre-mix from the buffer of the runtime. The frame may be gone by then.
        return check_cuda(cudaGetLastError(), "tp1 layer-major ffn", err_out) &&
               (layer != kNumEncoderLayers - 1 ||
                check_cuda(cudaMemcpyAsync(rt.d_pre_mix_a_, f.pre_mix, static_cast<size_t>(M) * kHcMult * sizeof(float),
                                              cudaMemcpyDeviceToDevice, rt.stream_), "tp1 layer-major pre_mix", err_out));
    }

    bool attention(int s, int layer) {
        const int first = group.first(s), M = rows(s);
        const Tp1LmFrame& f = frames[static_cast<size_t>(s)];
        // These caches hold what the last indexer resolved, and that was for another chunk.
        rt.topk_phys_resolved_src_   = -1;
        rt.cqsp64_phys_resolved_src_ = -1;
        rt.p15k_phys_topk_ptr_       = nullptr;
        rt.p15k_phys_resolved_src_   = -1;
        struct Scope {
            Ds41Tp4Runtime& rt;
            ~Scope() {
                rt.tp1_lm_frame_             = nullptr;
                rt.tp1_lm_one_pass_          = false;
                rt.inline_win_p0_            = -1;
                rt.topk_phys_resolved_src_   = -1;
                rt.cqsp64_phys_resolved_src_ = -1;
                rt.p15k_phys_topk_ptr_       = nullptr;
                rt.p15k_phys_resolved_src_   = -1;
            }
        } scope{rt};
        rt.tp1_lm_one_pass_ = rt.tp1_lm_one_pass(layer, M);
        Tp1LmBind bind(rt, f);
        rt.tp1_lm_frame_  = &f;
        rt.tp1_lm_layer_  = layer;
        rt.inline_win_p0_ = positions[first];
        if (!rt.forward_single_layer_impl(layer, slot_ids + first, token_ids + first, positions + first, M,
                                          rt.d_h4_a_, f.pre_mix, carry, /*next_lw_for_fusion=*/nullptr,
                                          /*next_attn_carry_out=*/nullptr, err_out,
                                          /*kv_source_already_written=*/false, /*sp_active=*/split())) {
            return false;
        }
        // All rows of this chunk are on their way to the GPU. The next read hides behind the attention.
        if (is_engram_layer(layer) && !engram_series) prefetch_engram(layer == kEngramLayers[0] ? 0 : 1, s + 1);
        return true;
    }

    // The CSR that the router pass of a chunk leaves on the device, from the ids and weights in its frame.
    bool bind_csr(int s) {
        const Tp1LmFrame& f = frames[static_cast<size_t>(s)];
        const int pairs = rows(s) * kTopK;
        auto* const blocks = reinterpret_cast<int32_t*>(rt.d_moe_out_band_);
        rt_moe_pack_csr_hist_kernel<<<kCsrParallelBlocks, 256, 0, rt.stream_>>>(f.eids, pairs, blocks);
        rt_moe_pack_csr_scan_kernel<<<1, kNumRoutedExperts, 0, rt.stream_>>>(
            blocks, rt.d_active_exp_, rt.d_expert_offs_, rt.d_num_active_, 0, nullptr, nullptr, nullptr);
        rt_moe_pack_csr_scatter_kernel<<<kCsrParallelBlocks, 256, 0, rt.stream_>>>(
            f.eids, f.rw, pairs, blocks, rt.d_expert_rows_, rt.d_pair_rw_, rt.d_tok_to_pairs_, rt.d_pair_slot_);
        return check_cuda(cudaGetLastError(), "tp1 layer-major csr", err_out);
    }

    bool moe(int layer) {
        const int total = group.rows();
        std::array<Tp2PrefillChunk, ds41::tp1_lm::kMaxSubchunks> chunks{};
        rt.tp2_trace('A', layer, 0, 0, total, true);
        for (int s = 0; s < group.count; ++s) {
            const Tp1LmFrame& f = frames[static_cast<size_t>(s)];
            Tp2PrefillChunk& c = chunks[static_cast<size_t>(s)];
            c.act_fp8   = f.act_fp8;
            c.act_scale = f.act_scale;
            c.shared    = rt.tp1_lm_has_shared(layer) ? f.moe_out : nullptr;
            c.out       = f.moe_out;
            c.M         = rows(s);
            if (!bind_csr(s) || !rt.tp2_read_chunk_csr(rt.d_num_active_, c, err_out)) return false;
        }
        if (!rt.run_tp2_prefill_wave_sweep(layer, rt.tp2_prestream_after(layer, total), rt.tp2_bulk_cold(layer, total),
                                           chunks.data(), group.count, [this](int s) { return bind_csr(s); }, err_out)) {
            return false;
        }
        if (layer + 1 >= rt.tp2_pf_end_layer_) rt.tp2_trace_flush();
        return true;
    }

    bool decoder(int s) {
        const int first = group.first(s);
        const bool last = s + 1 == group.count;
        ForwardOutput skip{};
        skip.skip_lm_head = true;
        // The first cold experts of layer 20 load behind its KV write, as if the sweep of layer 19 had asked for them.
        const int tail = static_cast<int>(prompt_total_len) - ced_exact_win_tail_for_layer(kNumEncoderLayers);
        if (last && positions[first + rows(s) - 1] >= tail) {
            rt.tp2_pf_end_layer_ = rt.cfg_.end_layer;
            if (!rt.tp2_start_prestream(rt.tp2_prestream_after(kNumEncoderLayers - 1, rows(s)), /*bank=*/0, err_out)) {
                return false;
            }
        }
        rt.tp2_lm_handoff_l20_active_ = true;
        return rt.forward_tokens(slot_ids + first, token_ids + first, positions + first, rows(s),
                                 last && sample_params ? sample_params + first : nullptr, last ? out : &skip,
                                 nullptr, nullptr, err_out, prompt_total_len);
    }
};

bool Ds41Tp4Runtime::forward_tokens_tp1_layer_major(
    const int32_t* slot_ids,
    const int32_t* token_ids,
    const int32_t* positions,
    const ds41::tp1_lm::Group& group,
    const ds41::SampleParams* sample_params,
    ForwardOutput* out,
    std::string* err_out,
    uint32_t prompt_total_len
) {
    if (!initialized_ || !slot_ids || !token_ids || !positions || group.count < 2 ||
        group.count > ds41::tp1_lm::kMaxSubchunks || group.chunk_rows <= 0 || group.chunk_rows > cfg_.max_batch_tokens ||
        group.last_rows <= 0 || group.last_rows > group.chunk_rows) {
        if (err_out) *err_out = "Invalid forward_tokens_tp1_layer_major arguments";
        return false;
    }
    if (group.two_tails()) {
        // The short last chunk leaves decoder rows to the chunk before it, so both need the experts of layers 20..39.
        std::vector<ForwardOutput> skip(static_cast<size_t>(group.count - 1));
        std::vector<SharedPrefillPart> parts;
        for (int s = 0; s < group.count; ++s) {
            const int first = group.first(s);
            const bool last = s + 1 == group.count;
            if (!last) skip[static_cast<size_t>(s)].skip_lm_head = true;
            parts.push_back({slot_ids + first, token_ids + first, positions + first, group.size(s),
                             last && sample_params ? sample_params + first : nullptr,
                             last ? out : &skip[static_cast<size_t>(s)], prompt_total_len});
        }
        return forward_tokens_shared(parts, err_out);
    }
    const int M = group.rows();
    for (int m = 0; m < M; ++m) {
        if (slot_ids[m] < 0 || slot_ids[m] >= cfg_.max_slots || positions[m] < 0 || positions[m] >= cfg_.max_model_len) {
            if (err_out) *err_out = "Out-of-range slot_id or position in forward_tokens_tp1_layer_major";
            return false;
        }
    }

    // From the first KV row on, a failure leaves a slot that no later pass may read.
    const auto fail = [&]() {
        (void)drain_tp2_pf_prestream();
        for (cudaStream_t s : {s_mhc_, s_early_, s_aux_, s_promo_, s_w2_, comm_stream_, stream_}) {
            if (s != nullptr && cudaStreamSynchronize(s) != cudaSuccess) mark_teardown_quarantined();
        }
        record_host_slot_fault(slot_ids[0]);
        (void)kv_pool_.reset_slot(slot_ids[0]);
        return false;
    };
    const auto one_by_one = [&](const char* reason) {
        if (weights_->world_size() > 1) tp2_alone_ = false; // the command of a group does not tell the other rank
        const uint64_t n = ++tp1_lm_fallbacks_;
        if (n <= 3ULL || (n & (n - 1ULL)) == 0ULL) {
            std::fprintf(stderr, "[ds41_tp1_lm] %d chunks of %d rows run one by one: %s (count=%llu)\n",
                         group.count, group.chunk_rows, reason, static_cast<unsigned long long>(n));
        }
        for (int s = 0; s < group.count; ++s) {
            const int first = group.first(s);
            const bool last = s + 1 == group.count;
            ForwardOutput skip{};
            skip.skip_lm_head = true;
            if (!forward_tokens(slot_ids + first, token_ids + first, positions + first, group.size(s),
                                last && sample_params ? sample_params + first : nullptr, last ? out : &skip,
                                nullptr, nullptr, err_out, prompt_total_len)) {
                return s == 0 ? false : fail();
            }
        }
        return true;
    };

    // The checks of forward_tokens() before the first launch.
    if (c1_moe_pdl_redasync_fatal_ || mhc_recovery_fatal_ || teardown_quarantined() || nvme_offload_is_faulted()) {
        if (err_out) *err_out = "Runtime faulted before layer-major prefill (fail-closed)";
        return false;
    }
    if (pre_think_ckpt_enabled_) {
        arm_pre_think_capture(slot_ids, token_ids, positions, M, prompt_total_len, out);
    }
    const char* reason = tp1_lm_reject_reason(slot_ids, positions, group, out, prompt_total_len);
    ds41::tp1_lm::Loan loan{};
    if (reason == nullptr) {
        loan = ds41::tp1_lm::plan_loan(group.count, group.chunk_rows, tp2_pool_backing_.resident_slot_stride(),
                                       tp1_lm_lendable(), weights_->world_size(), engram_.start_prefetch_series != nullptr);
        if (loan.frames != group.count) reason = "no slots to borrow";
        else if (tp2_join_on_ && tp2_copy_slots_ > 0) { // only joined launches read copies
            (void)ds41::tp1_lm::add_whole_slots(loan, static_cast<uint32_t>(tp2_copy_slots_), tp1_lm_lendable());
        }
    }
    if (tp1_lm_split()) {
        // The ranks must take the same way, and lend the same slots so that their caches stay equal.
        const auto vote = cluster_vote_ranks(reason == nullptr, ds41::tp1_lm::agreement_tag(group, positions[0], loan));
        if (!vote.transport_ok) {
            if (err_out) *err_out = "layer-major prefill: the vote of the ranks failed";
            return false;
        }
        if (reason == nullptr && !vote.accepted) reason = "another rank declined";
    }
    if (reason != nullptr) return one_by_one(reason);
    if (aux_stream_drain_failed_ && !rejoin_aux_stream_checked(err_out, "layer-major prefill entry")) return false;
    if ((async_ckpt_faulted_ || async_ckpt_fsm_.active) && !finish_pending_async_checkpoint(err_out)) return false;
    if (!tp2_ws_claim(ds41::tp2_ws::kAllRows, err_out)) return false;
    const Tp2WsPass ws_pass(*this, M);
    TcDecodeGemvScopeGuard tc_gemv_guard(freeze_tc_decode_gemv(), tc_decode_gemv_, batch_invariant_exact_);
    if (has_pending_dspark_seed() && !flush_pending_dspark_seed(err_out)) return false;
    if (hfd_upd_pending_ && ev_hfd_upd_done_ != nullptr) {
        if (!check_cuda(cudaStreamWaitEvent(stream_, ev_hfd_upd_done_, 0), "wait HFD before layer-major prefill", err_out)) {
            return false;
        }
        hfd_upd_pending_ = false;
    }
    log_new_faults();
    ++fault_seq_;
    if (h_fault_sink_ != nullptr) {
        __atomic_store_n(&h_fault_sink_->current_fault_seq, fault_seq_, __ATOMIC_RELEASE);
        ds41::arm64_dsb_sy();
    }

    // Nothing may read or fill a resident slot while the slots change hands.
    if (!drain_tp2_pf_prestream(err_out) || !tp2_quiesce_decode(err_out)) return false;
    for (cudaStream_t s : {s_mhc_, s_early_, s_aux_, s_promo_, stream_}) {
        if (s != nullptr && !check_cuda(cudaStreamSynchronize(s), "idle before layer-major prefill", err_out)) return false;
    }
    Tp1LmOps ops{*this, slot_ids, token_ids, positions, group, sample_params, out, prompt_total_len, err_out};
    if (!ops.borrow(loan)) {
        if (!tp1_lm_split()) return one_by_one("no slots to borrow");
        if (err_out) *err_out = "layer-major prefill: this rank cannot lend the slots it has agreed to lend";
        return false;
    }

    struct PrefillScope {
        Tp1LmOps& ops;
        bool      prev;
        ~PrefillScope() {
            ops.rt.forward_is_prefill_ = prev;
            if (ops.engram && ops.rt.engram_.finish_prefetch) ops.rt.engram_.finish_prefetch();
        }
    } scope{ops, forward_is_prefill_};
    forward_is_prefill_ = true;
    if (engram_.stall_pass) engram_.stall_pass(slot_ids, M, /*prefill=*/true);
    if (!ops.prefetch_engram_series()) ops.prefetch_engram(0, 0); // loads behind layer 0
    tp2_begin_seed_chunk(slot_ids, positions, M);
    tp2_pf_end_layer_ = kNumEncoderLayers;

    if (!ds41::tp1_lm::run_layer_major(ops, group.count)) return fail();
    tp2_trace_flush();
    return drain_tp2_pf_prestream(err_out) || fail();
}
