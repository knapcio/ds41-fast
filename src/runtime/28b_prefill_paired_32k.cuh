// src/runtime/28b_prefill_paired_32k.cuh — TP4 Paired 32K W1/W3 Prefill Pipeline
//   (DS41_PREFILL_PAIRED_32K_W1W3=1, opt-in 0-ULP bit-exact paired encoder)
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/28b_prefill_paired_32k.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

// ============================================================================
// 1. Boot-Time Atomic Fail-Closed Scratch Allocation & Cluster Vote
// ============================================================================

void Ds41Tp4Runtime::release_paired_32k_scratch(bool preserve_gpu_bufs) noexcept {
    auto freep = [preserve_gpu_bufs](auto*& p) {
        if (p) {
            if (!preserve_gpu_bufs) cudaFree(p);
            p = nullptr;
        }
    };
    freep(d_p32k_moe_ag_);
    freep(d_p32k_shared_act_fp8_);
    freep(d_p32k_shared_act_sc_);
    freep(d_p32k_pre_mix_a_);
    freep(d_p32k_pre_mix_b_);
    freep(d_p32k_hc_post_);
    freep(d_p32k_hc_comb_);
    freep(d_p32k_comp_topk_);
    freep(d_p32k_comp_topk_n_);
    freep(d_p32k_cqsp64_topk_phys_);
    freep(d_p32k_slot_ids_);
    freep(d_p32k_token_ids_);
    freep(d_p32k_positions_);
    freep(d_p32k_expert_b1_);
    freep(d_p32k_expert_a2_);
    freep(d_p32k_expert_b2_);
    release_p32k_groups(preserve_gpu_bufs);
    p32k_scratch_ready_ = false;
}

namespace {
struct Paired32kTxn {
    uint8_t* moe_ag        = nullptr;
    uint8_t* sh_fp8        = nullptr;
    uint8_t* sh_sc         = nullptr;
    float*   pm_a          = nullptr;
    float*   pm_b          = nullptr;
    float*   hc_post       = nullptr;
    float*   hc_comb       = nullptr;
    int32_t* comp_topk     = nullptr;
    int32_t* comp_topk_n   = nullptr;
    int32_t* cqsp_phys     = nullptr;
    int32_t* slot_ids      = nullptr;
    int32_t* token_ids     = nullptr;
    int32_t* positions     = nullptr;
    int32_t* exp_b1        = nullptr;
    int32_t* exp_a2        = nullptr;
    int32_t* exp_b2        = nullptr;
    // Transactional 2x replacements (originals retained until unanimous cluster vote commits!).
    uint8_t* act_fp8_2x    = nullptr;
    uint8_t* act_sc_2x     = nullptr;
    int32_t* exp_rows_2x   = nullptr;
    float*   pair_rw_2x    = nullptr;
    uint8_t* pair_slot_2x  = nullptr;

    void rollback() noexcept {
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(moe_ag); freep(sh_fp8); freep(sh_sc);
        freep(pm_a); freep(pm_b); freep(hc_post); freep(hc_comb);
        freep(comp_topk); freep(comp_topk_n); freep(cqsp_phys);
        freep(slot_ids); freep(token_ids); freep(positions);
        freep(exp_b1); freep(exp_a2); freep(exp_b2);
        freep(act_fp8_2x); freep(act_sc_2x); freep(exp_rows_2x);
        freep(pair_rw_2x); freep(pair_slot_2x);
    }
};
} // namespace

bool Ds41Tp4Runtime::ensure_paired_32k_scratch(uint64_t agreed_min_free_mib, std::string* err_out) {
    // Non-collective entry point retained for API compatibility; boot admission always runs
    // through the transactional init_paired_32k_cluster_agreed() below.
    if (p32k_scratch_ready_) return true;
    (void)agreed_min_free_mib;
    if (err_out) *err_out = "paired_32k scratch requires cluster-agreed transactional boot admission";
    return false;
}

bool Ds41Tp4Runtime::tp2_lm_cqsp64_on() const noexcept {
    return enc_cqsp64_enabled_ && env_enc_cqsp64() && ds41::prefill_cqsp64::env_cqsp64_all_chunks() &&
           ds41::prefill_cqsp64::env_prefill_cqsp64_qtiled_mode() > 0 && ds41::cyclic4_ced::env_inline_win_prev();
}

bool Ds41Tp4Runtime::tp2_lm_layers_ready() const noexcept {
    for (int L = 0; L < kNumEncoderLayers; ++L) {
        if (!weights_->has_layer(L) || !enc_cqsp64_layer_ready(L) ||
            (is_index_source_layer(L) && !enc_cqsp64_index_group_ready(L)) ||
            (kv_pool_.d_comp_kv_fp4_pool() == nullptr && compress_ratio_for_layer(L) != 0)) {
            return false;
        }
        const LayerWeights& lw = weights_->layer(L);
        if (lw.hc_attn_fn.dtype != ds41::pack::DTYPE_F32 || lw.hc_ffn_fn.dtype != ds41::pack::DTYPE_F32 ||
            lw.attn_norm.dtype != ds41::pack::DTYPE_BF16 || lw.ffn_norm.dtype != ds41::pack::DTYPE_BF16 ||
            lw.experts.inter_per_rank != nvme_spec().inter_per_rank ||
            (!mhc_onthefly_fp32_ && (d_hc_attn_hilo_[L] == nullptr || d_hc_ffn_hilo_[L] == nullptr))) {
            return false;
        }
    }
    return true;
}

ds41::tp2_wave_lm::LayerMajorGate Ds41Tp4Runtime::tp2_layer_major_gate() const noexcept {
    ds41::tp2_wave_lm::LayerMajorGate g{};
    g.pair_enabled = paired_32k_enabled_;
    g.switches_on  = ds41::tp2_wave_lm::env_tp2_prefill_layer_major() && ds41::tp2_wave_lm::env_tp2_prefill_eid_wave();
    g.full_chunks  = cfg_.max_batch_tokens == ds41::paired_32k::kFullChunkTokens && cfg_.run_embed &&
                     cfg_.start_layer == 0 && cfg_.end_layer == kNumLayers;
    g.cqsp64       = tp2_lm_cqsp64_on();
    g.layers_ready = g.cqsp64 && tp2_lm_layers_ready();
    g.comm_ready   = sp_prefill_eligible_for_rows(cfg_.max_batch_tokens) && env_sp_wo_a2a() && comm_stream_ != nullptr &&
                     static_cast<bool>(comm_.alltoall_bytes) && static_cast<bool>(comm_.allgather_host_small);
    return g;
}

bool Ds41Tp4Runtime::init_paired_32k_cluster_agreed(std::string* err_out, bool* fatal_out) {
    if (fatal_out) *fatal_out = false;
    if (!initialized_ || !weights_ || !paired_32k_enabled_) return false;
    if (nvme_offload_active_) {
        // Both ranks always vote here, whatever their switches say, so a difference cannot leave one of them waiting.
        const char* reason = tp2_layer_major_gate().reject_reason();
        const auto vote = cluster_vote_ranks(reason == nullptr, ds41::paired_32k::kBootAgreeTag);
        tp2_lm_ready_ = vote.transport_ok && reason == nullptr && vote.accepted;
        if (fatal_out) *fatal_out = !vote.transport_ok;
        if (err_out && !tp2_lm_ready_) {
            *err_out = std::string("layer-major 32K encoder is off: ") +
                       (!vote.transport_ok ? "the startup vote failed" : reason ? reason : "the other rank declined");
        }
        return tp2_lm_ready_;
    }
    if (!split_prefill_ok()) {
        if (err_out && sp_world_ok()) {
            *err_out = "paired_32k on three ranks needs CQSP-64 on every encoder layer and 768-column MoE tile kernels";
        }
        return false;
    }
    if (p32k_scratch_ready_) return true;

    const bool shape_ok =
        (cfg_.max_batch_tokens == ds41::paired_32k::kFullChunkTokens) &&
        (p32k_inter_rank_ > 0) && (p32k_shared_inter_max_ > 0) &&
        p32k_w2_smem_ready_ &&
        static_cast<bool>(comm_.allgather_host_small);

    const auto sb = ds41::paired_32k::compute_scratch_bytes(
        cfg_.max_batch_tokens, p32k_inter_rank_, p32k_shared_inter_max_, sp_ranks());
    // P1-2: Never fall back to local MemAvailable when cluster_min_host_mem_available_mib() returns 0!
    const uint64_t agreed_min_free = cluster_min_host_mem_available_mib();
    const bool budget_ok = shape_ok && sb.within_hard_cap() &&
        sb.fits_ram_floor(agreed_min_free, min_free_ram_mib_, /*include_transient_swap=*/true);

    Paired32kTxn txn{};
    bool local_ok = budget_ok;
    if (local_ok) {
        auto alloc_z = [&](auto** ptr, size_t bytes, const char* tag) -> bool {
            if (cudaMalloc(reinterpret_cast<void**>(ptr), bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                if (err_out) *err_out = std::string("paired_32k cudaMalloc failed: ") + tag;
                return false;
            }
            if (cudaMemset(*ptr, 0, bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                if (err_out) *err_out = std::string("paired_32k cudaMemset failed: ") + tag;
                return false;
            }
            return true;
        };

        const size_t max_m      = static_cast<size_t>(cfg_.max_batch_tokens);
        const size_t pm_a_rows  = ds41::paired_32k::pre_mix_a_alloc_rows(cfg_.max_batch_tokens, sp_ranks());
        const size_t max_m_sp   = static_cast<size_t>(sp_stride(cfg_.max_batch_tokens));
        const size_t pairs_2x   = 2u * max_m * static_cast<size_t>(kTopK);
        const size_t i_rank     = static_cast<size_t>(p32k_inter_rank_);
        const size_t i_sh       = static_cast<size_t>(p32k_shared_inter_max_);

        // P1-1: Allocate ALL new + 2x replacement buffers into txn while keeping original 1x pointers intact.
        local_ok =
            alloc_z(&txn.moe_ag, sb.moe_ag_bytes, "d_p32k_moe_ag") &&
            alloc_z(&txn.sh_fp8, max_m * i_sh, "d_p32k_shared_act_fp8") &&
            alloc_z(&txn.sh_sc, max_m * (i_sh / 32u), "d_p32k_shared_act_sc") &&
            alloc_z(&txn.pm_a, pm_a_rows * kHcMult * sizeof(float), "d_p32k_pre_mix_a") &&
            alloc_z(&txn.pm_b, max_m * kHcMult * sizeof(float), "d_p32k_pre_mix_b") &&
            alloc_z(&txn.hc_post, max_m * kHcMult * sizeof(float), "d_p32k_hc_post") &&
            alloc_z(&txn.hc_comb, max_m * 16u * sizeof(float), "d_p32k_hc_comb") &&
            alloc_z(&txn.comp_topk, max_m_sp * kIndexTopK * sizeof(int32_t), "d_p32k_comp_topk") &&
            alloc_z(&txn.comp_topk_n, max_m_sp * sizeof(int32_t), "d_p32k_comp_topk_n") &&
            alloc_z(&txn.cqsp_phys, max_m_sp * kIndexTopK * sizeof(int32_t), "d_p32k_cqsp64_topk_phys") &&
            alloc_z(&txn.slot_ids, max_m * sizeof(int32_t), "d_p32k_slot_ids") &&
            alloc_z(&txn.token_ids, max_m * sizeof(int32_t), "d_p32k_token_ids") &&
            alloc_z(&txn.positions, max_m * sizeof(int32_t), "d_p32k_positions") &&
            alloc_z(&txn.exp_b1, (kNumRoutedExperts + 1u) * sizeof(int32_t), "d_p32k_expert_b1") &&
            alloc_z(&txn.exp_a2, (kNumRoutedExperts + 1u) * sizeof(int32_t), "d_p32k_expert_a2") &&
            alloc_z(&txn.exp_b2, (kNumRoutedExperts + 1u) * sizeof(int32_t), "d_p32k_expert_b2") &&
            alloc_z(&txn.act_fp8_2x, pairs_2x * i_rank, "d_moe_act_fp8_2x") &&
            alloc_z(&txn.act_sc_2x, pairs_2x * (i_rank / 32u), "d_moe_act_sc_2x") &&
            alloc_z(&txn.exp_rows_2x, pairs_2x * sizeof(int32_t), "d_expert_rows_2x") &&
            alloc_z(&txn.pair_rw_2x, pairs_2x * sizeof(float), "d_pair_rw_2x") &&
            alloc_z(&txn.pair_slot_2x, pairs_2x * sizeof(uint8_t), "d_pair_slot_2x");
        if (!local_ok) {
            txn.rollback();
        }
    } else if (err_out) {
        if (!p32k_w2_smem_ready_) {
            *err_out = "paired_32k W2 64 KiB dynamic SMEM registration failed";
        } else if (agreed_min_free == 0ULL) {
            *err_out = "paired_32k declined: cluster_min_host_mem_available_mib returned 0 (transport/probe failure)";
        } else if (!sb.within_hard_cap()) {
            *err_out = "paired_32k declined: extra scratch " + std::to_string(sb.total_mib()) +
                       " MiB exceeds hard cap " + std::to_string(ds41::paired_32k::kMaxExtraScratchBudgetMiB) + " MiB";
        } else {
            const uint64_t eff_floor = std::max<uint64_t>(ds41::paired_32k::kHardMinFreeRamMiB, min_free_ram_mib_);
            *err_out = "paired_32k declined: MemAvailable=" + std::to_string(agreed_min_free) +
                       " MiB < floor(" + std::to_string(eff_floor) + ")+boot_peak(" +
                       std::to_string(sb.boot_peak_mib()) + ") MiB";
        }
    }

    // Pre-vote ownership validation: verify none of the 5 swappable buffers lie inside
    // d_pf_scratch_arena_ BEFORE voting so any ownership bug rejects cleanly across all ranks.
    const uintptr_t arena_lo = reinterpret_cast<uintptr_t>(d_pf_scratch_arena_);
    const uintptr_t arena_hi = (d_pf_scratch_arena_ != nullptr) ? (arena_lo + pf_scratch_arena_bytes_) : 0u;
    auto is_interior_arena = [&](const void* ptr) noexcept -> bool {
        if (!ptr || arena_hi <= arena_lo) return false;
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        return p >= arena_lo && p < arena_hi;
    };
    if (local_ok &&
        (is_interior_arena(d_moe_act_fp8_) || is_interior_arena(d_moe_act_sc_) ||
         is_interior_arena(d_expert_rows_) || is_interior_arena(d_pair_rw_) ||
         is_interior_arena(d_pair_slot_))) {
        local_ok = false;
        if (err_out) *err_out = "paired_32k declined: swappable MoE buffer aliases ScratchArena";
    }

    const auto boot_vote = cluster_vote_ranks(local_ok, ds41::paired_32k::kBootAgreeTag);
    if (!boot_vote.transport_ok) {
        txn.rollback();
        p32k_scratch_ready_ = false;
        if (fatal_out) *fatal_out = true;
        if (err_out) *err_out = "paired_32k boot cluster vote transport failed";
        return false;
    }
    if (!local_ok || !boot_vote.accepted) {
        txn.rollback();
        p32k_scratch_ready_ = false;
        if (err_out && err_out->empty()) *err_out = "paired_32k cluster boot vote rejected";
        return false;
    }

    // Unanimous agreement: atomically commit pointer swaps and free old 1x buffers!
    // Defense-in-depth: never cudaFree a pointer inside d_pf_scratch_arena_, and check status.
    bool swap_free_ok = true;
    auto swap_old = [&](auto*& dst, auto*& src, const char* tag) {
        if (dst) {
            if (is_interior_arena(dst)) {
                std::fprintf(stderr, "[ds41_tp4] ERROR: paired_32k swap_old(%s) refused interior ScratchArena pointer\n", tag);
                swap_free_ok = false;
            } else {
                const cudaError_t ferr = cudaFree(dst);
                if (ferr != cudaSuccess) {
                    std::fprintf(stderr, "[ds41_tp4] ERROR: paired_32k cudaFree(%s) failed: %s\n", tag, cudaGetErrorString(ferr));
                    swap_free_ok = false;
                }
            }
        }
        dst = src;
        src = nullptr;
    };
    d_p32k_moe_ag_           = txn.moe_ag;       txn.moe_ag      = nullptr;
    d_p32k_shared_act_fp8_   = txn.sh_fp8;       txn.sh_fp8      = nullptr;
    d_p32k_shared_act_sc_    = txn.sh_sc;        txn.sh_sc       = nullptr;
    d_p32k_pre_mix_a_        = txn.pm_a;         txn.pm_a        = nullptr;
    d_p32k_pre_mix_b_        = txn.pm_b;         txn.pm_b        = nullptr;
    d_p32k_hc_post_          = txn.hc_post;      txn.hc_post     = nullptr;
    d_p32k_hc_comb_          = txn.hc_comb;      txn.hc_comb     = nullptr;
    d_p32k_comp_topk_        = txn.comp_topk;    txn.comp_topk   = nullptr;
    d_p32k_comp_topk_n_      = txn.comp_topk_n;  txn.comp_topk_n = nullptr;
    d_p32k_cqsp64_topk_phys_ = txn.cqsp_phys;    txn.cqsp_phys   = nullptr;
    d_p32k_slot_ids_         = txn.slot_ids;     txn.slot_ids    = nullptr;
    d_p32k_token_ids_        = txn.token_ids;    txn.token_ids   = nullptr;
    d_p32k_positions_        = txn.positions;    txn.positions   = nullptr;
    d_p32k_expert_b1_        = txn.exp_b1;       txn.exp_b1      = nullptr;
    d_p32k_expert_a2_        = txn.exp_a2;       txn.exp_a2      = nullptr;
    d_p32k_expert_b2_        = txn.exp_b2;       txn.exp_b2      = nullptr;
    swap_old(d_moe_act_fp8_, txn.act_fp8_2x, "d_moe_act_fp8_");
    swap_old(d_moe_act_sc_,  txn.act_sc_2x,  "d_moe_act_sc_");
    swap_old(d_expert_rows_, txn.exp_rows_2x, "d_expert_rows_");
    swap_old(d_pair_rw_,     txn.pair_rw_2x,  "d_pair_rw_");
    swap_old(d_pair_slot_,   txn.pair_slot_2x, "d_pair_slot_");
    // Second unanimous commit vote: if any rank experienced a post-admission cudaFree
    // error, every rank fails engine init collectively rather than diverging readiness.
    // DS41_PREFILL_W2_GROUP=1 is part of the tag: only then the ranks vote once more, in init_p32k_groups().
    const uint64_t group_tag = ds41::w2_group::env_switch(tp_policy_.w2_groups) && ds41::w2_group::pair_world_ok(weights_->world_size())
                                   ? ds41::w2_group::agreement_tag() : 0ULL;
    const bool commit_all_ok = cluster_all_ranks_ok(
        swap_free_ok, ds41::paired_32k::kBootAgreeTag ^ 0x5A5A5A5A5A5A5A5AULL ^ group_tag);
    if (!swap_free_ok || !commit_all_ok) {
        p32k_scratch_ready_ = false;
        if (fatal_out) *fatal_out = true;
        if (err_out) *err_out = "paired_32k post-admission commit failed across cluster (or DS41_PREFILL_W2_GROUP differs between the ranks)";
        return false;
    }
    p32k_scratch_ready_ = true;
    if (group_tag != 0ULL) init_p32k_groups();

    std::fprintf(stderr,
                 "[ds41_tp4] rank=%d DS41_PREFILL_PAIRED_32K_W1W3=1 READY "
                 "(extra_dev=%.2f MiB, steady_total=%.2f MiB, boot_peak=%llu MiB, enc_sh=%d, agreed_min_free=%llu MiB, floor=%llu MiB, unblocked_c1=%d)\n",
                 weights_->rank(),
                 static_cast<double>(sb.total_device_bytes) / (1024.0 * 1024.0),
                 static_cast<double>(sb.total_with_host_bytes) / (1024.0 * 1024.0),
                 static_cast<unsigned long long>(sb.boot_peak_mib()),
                 p32k_shared_inter_max_,
                 static_cast<unsigned long long>(agreed_min_free),
                 static_cast<unsigned long long>(
                     std::max<uint64_t>(ds41::paired_32k::kHardMinFreeRamMiB, min_free_ram_mib_)),
                 paired_32k_unblocked_c1_ ? 1 : 0);
    return true;
}

void Ds41Tp4Runtime::release_p32k_groups(bool preserve_gpu_bufs) noexcept {
    p32k_group_ready_ = false;
    p32k_group_tab_   = {};
    ds41::w2_group::drop(d_p32k_group_mem_, preserve_gpu_bufs, [](void* p) { (void)cudaFree(p); });
    ds41::w2_group::drop(h_p32k_group_saved_, preserve_gpu_bufs, [](void* p) { (void)cudaFreeHost(p); });
}

// DS41_PREFILL_W2_GROUP=1 on four ranks. All of them have the switch on, see the vote before this call. Without the tables
// everything runs as before.
void Ds41Tp4Runtime::init_p32k_groups() {
    namespace wg = ds41::w2_group;
    const size_t places = 2u * static_cast<size_t>(cfg_.max_batch_tokens);
    const char* why = nullptr;
    if (!comm_.w2_direct_mr_wait_reduce_to_rows) why = "the ring cannot store rows in another order";
    else if (ds41::prefill_p16b::env_h16_hoist_shared_w2_a()) why = "DS41_H16_HOIST_SHARED_W2_A computes rows of the shared expert in the old order";
    else if (cudaMalloc(&d_p32k_group_mem_, wg::Tables::bytes(places)) != cudaSuccess ||
             cudaHostAlloc(reinterpret_cast<void**>(&h_p32k_group_saved_), kNumEncoderLayers * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        (void)cudaGetLastError();
        why = "its tables could not be allocated";
    }
    p32k_group_ready_ = cluster_vote_ranks(why == nullptr, wg::agreement_tag()).accepted;
    if (p32k_group_ready_) p32k_group_tab_ = wg::Tables::in(d_p32k_group_mem_, places);
    else release_p32k_groups(/*preserve_gpu_bufs=*/false);
    std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_PREFILL_W2_GROUP=1: %s%s\n", weights_->rank(),
                 p32k_group_ready_ ? "W2 of eligible paired chunks in four groups of rows" : "off, ",
                 p32k_group_ready_ ? "" : why ? why : "another rank cannot");
}

// The groups of this pair of chunks, or none. All ranks have to find the same, see the vote of the step.
ds41::w2_group::Layout Ds41Tp4Runtime::p32k_groups_for(
    const ds41::paired_32k::Paired32kChunkTransportPlan& c0, const ds41::paired_32k::Paired32kChunkTransportPlan& c1,
    const std::array<int, 4>& rows, bool disjoint_local_q) const noexcept {
    namespace wg = ds41::w2_group;
    if (!p32k_group_ready_ || !disjoint_local_q || c0.resw2 || c1.resw2) return {};
    // Three quarters of d_sub_out_ hold what a rank keeps of W2 and the shared activations in the new order.
    const size_t kept = static_cast<size_t>(rows[0] + rows[1] + rows[2] + rows[3]) / 4u, row_bytes = kHiddenSize * sizeof(float);
    if (kept * row_bytes + 4u * kept * static_cast<size_t>(p32k_shared_inter_max_ + p32k_shared_inter_max_ / 32) >
        static_cast<size_t>(cfg_.max_batch_tokens) * row_bytes) {
        return {};
    }
    for (const auto* w : {&c0.wire_a, &c0.wire_b, &c1.wire_a, &c1.wire_b}) {
        if (!w->valid || w->band_cols != wg::kBandTiles * 256 || w->pad_zero_count != 0) return {};
    }
    return wg::quarters(rows, sp_ranks());
}

// ============================================================================
// 2. Paired 32K Encoder Range (L0..L19):
//    - Causal Attention + KV/index/SWA commits in order A1 -> B1 -> A2 -> B2
//    - ONE Joint 4-Way CSR + ONE Joint 32K P24D W1/W3 pass (1x cold weights!)
//    - Existing Mode-4 W2 per chunk (Chunk 0, then Chunk 1)
// ============================================================================

bool Ds41Tp4Runtime::forward_prefill_pingpong_paired_32k_range(
    int start_layer,
    int end_layer,
    const int32_t* slot_ids,
    const int32_t* token_ids,
    const int32_t* positions,
    int M1,
    int M2,
    const ds41::pingpong::MicrobatchSplit& split1,
    const ds41::pingpong::MicrobatchSplit& split2,
    const ds41::prefill_dual_mb::Plan& reuse1,
    const ds41::prefill_dual_mb::Plan& reuse2,
    bool glp_fold_at_exit,
    std::string* err_out,
    const ds41::prefill_swa_boundary::MicrobatchPlan& swa_bnd_plan_a1,
    const ds41::prefill_swa_boundary::MicrobatchPlan& swa_bnd_plan_b1,
    const ds41::prefill_swa_boundary::MicrobatchPlan& swa_bnd_plan_a2,
    const ds41::prefill_swa_boundary::MicrobatchPlan& swa_bnd_plan_b2,
    const ds41::paired_32k::Paired32kChunkTransportPlan& c0_transport_plan,
    const ds41::paired_32k::Paired32kChunkTransportPlan& c1_transport_plan
) {
    if (nvme_offload_active_) {
        if (err_out) *err_out = "forward_prefill_pingpong_paired_32k_range is disabled under NVMe offload";
        return false;
    }
    const int W = weights_->world_size();
    const int R = weights_->rank();
    const int H = kHiddenSize;
    const int H_local = ds41::tp::attn_shard(R, W).heads;
    const int M_pair = M1 + M2;

    const int Ma1 = split1.a_tokens, Mb1 = split1.b_tokens;
    const int Ma2 = split2.a_tokens, Mb2 = split2.b_tokens;
    const int Ma1_sp_stride = sp_stride(Ma1);
    const int Mb1_sp_stride = sp_stride(Mb1);
    const int Ma2_sp_stride = sp_stride(Ma2);
    const int Mb2_sp_stride = sp_stride(Mb2);
    const int Ma1_sp = std::max(0, std::min(Ma1_sp_stride, Ma1 - R * Ma1_sp_stride));
    const int Mb1_sp = std::max(0, std::min(Mb1_sp_stride, Mb1 - R * Mb1_sp_stride));
    const int Ma2_sp = std::max(0, std::min(Ma2_sp_stride, Ma2 - R * Ma2_sp_stride));
    const int Mb2_sp = std::max(0, std::min(Mb2_sp_stride, Mb2 - R * Mb2_sp_stride));
    const int Ma2_pad = sp_pad(Ma2);

    const bool p13d_on = env_prefill_attn_opt();
    const bool use_w2_p13e = env_prefill_opt_enabled() && env_prefill_w2_p13e();
    const bool w2_one_fence = ds41::prefill_p24a::env_w2_one_fence();
    const bool prime_tma = env_flag_with_alias("DS41_PP_P41H_PRIME_TMA", nullptr, false);
    const bool fresh_w2 = env_flag_with_alias("DS41_PP_P41H_W2_FRESH", nullptr, false);
    const bool p39e_encoder = (end_layer <= kNumEncoderLayers) && (env_batch_invariant_exact() > 0);
    const bool p39e_overlap = p39e_encoder && env_flag_with_alias("DS41_PP_P39E_OVERLAP", nullptr, false);
    const bool p39e_tx_stage = p39e_encoder && env_flag_with_alias("DS41_PP_P39E_TX_STAGE", nullptr, false);
    const int sm_count = sm_count_;
    const size_t alt_q = (R == 0) ? 1u : 0u;

    // X-ray markers (DS41_PROFILE_PREFILL / DS41_PP_PROFILE). At level 0 every guard is one host
    // branch: no event is created or recorded and the streams see the same work.
    using PpStage = ds41::pp_prof::Stage;
    using PpScope = ds41::pp_prof::ScopeGuard;
    ds41::pp_prof::RangeProfiler pp_prof(ds41::pp_prof::env_pp_profile_level());
    if (pp_prof.active()) {
        auto& g = pp_prof.gates();
        g.rank                = R;
        g.start_layer         = start_layer;
        g.end_layer           = end_layer;
        g.M                   = M_pair;
        g.Ma                  = Ma1;
        g.Mb                  = Mb1;
        g.M1                  = M1;
        g.Ma2                 = Ma2;
        g.Mb2                 = Mb2;
        g.mode_id             = static_cast<int>(ds41::pingpong::PingPongMode::kHybrid16kW1W3);
        g.is_hybrid_16k       = true;
        g.use_mhc_p13e        = true;
        g.use_skip_h4b        = true;
        g.use_direct_moe_ag   = true;
        g.use_w2_p13e         = use_w2_p13e;
        g.w2_dmr_enabled      = comm_.w2_direct_mr_enabled && ds41::prefill_p16b::env_w2_direct_mr_tx();
        g.w2_decoupled_chunks = int(c0_transport_plan.use_decoupled_tx) + int(c1_transport_plan.use_decoupled_tx);
        g.cqsp64_phys_cache   = env_cqsp64_phys_cache();
        g.wob_p2_mode         = env_prefill_wob_persist2cta_mode();
    }

    // Every prefill W2 kernel but P24A is built for 576.
    auto w2_width_ok = [&](int inter, bool p24a) {
        if (ds41::prefill_p24a::prefill_w2_width_ok(inter, p24a)) return true;
        if (err_out) *err_out = "p32k: this routed W2 path has no kernel for expert width " + std::to_string(inter);
        return false;
    };

    struct PairedMbView {
        int            chunk_idx;   // 0 or 1
        int            idx;         // 0 = A, 1 = B within chunk
        int            mb4;         // 0=A1, 1=B1, 2=A2, 3=B2
        int            off;         // 0 or Ma within chunk
        int            global_off;  // 0, Ma1, M1, M1 + Ma2 in [0, M1+M2)
        int            m;           // Ma or Mb
        int            m_chunk;     // M1 or M2
        int            m_sp_stride;
        int            m_sp;
        int            m_pad;
        size_t         ro_local;
        size_t         ro_global;   // off + R * m_sp_stride (within chunk)
        int            max_position;
        int            inline_p0;
        __nv_bfloat16* h4_a;
        float*         pm_a;
        float*         pm_b;
        float*         mix;
        float*         post;
        float*         comb;
        float*         ffn_post;
        float*         ffn_comb;
        float*         rsqrt;
        __nv_bfloat16* x_norm_full;
        __nv_bfloat16* x_norm_sp;
        uint8_t*       act_fp8;
        uint8_t*       act_sc;
        __nv_bfloat16* qr_sp;
        __nv_bfloat16* kv_win_cur;
        float*         sub_out_f32;
        __nv_bfloat16* sub_out_bf16;
        __nv_bfloat16* ffn_sub_out_bf16;
        int32_t*       topk_full;      // non-null only for chunk 0 small_ctx fallback
        int32_t*       topk_n_full;
        int32_t*       topk_sp;        // rank-local shard [m_sp_stride, 512]
        int32_t*       topk_n_sp;      // rank-local shard [m_sp_stride]
        int32_t*       phys_topk_dst;  // rank-local physical page cache [m_sp_stride, 512]
        int32_t*       cblk;
        int32_t*       ccnt;
        int32_t*       eids;
        float*         rw;
        uint8_t*       qkv_ag_buf;
        uint8_t*       moe_ag_buf;
        cudaEvent_t    ev_ready;
        cudaEvent_t    ev_comm;
        cudaEvent_t    ev_w2_rs;
    };

    auto make_mb = [&](int chunk_idx, int idx) -> PairedMbView {
        PairedMbView v{};
        const int M_c = (chunk_idx == 0) ? M1 : M2;
        const int Ma  = (chunk_idx == 0) ? Ma1 : Ma2;
        const int Mb  = (chunk_idx == 0) ? Mb1 : Mb2;
        const int Ma_ss = (chunk_idx == 0) ? Ma1_sp_stride : Ma2_sp_stride;
        const int Mb_ss = (chunk_idx == 0) ? Mb1_sp_stride : Mb2_sp_stride;
        const int chunk_base = (chunk_idx == 0) ? 0 : M1;

        v.chunk_idx   = chunk_idx;
        v.idx         = idx;
        v.mb4         = chunk_idx * 2 + idx;
        v.off         = (idx == 0) ? 0 : Ma;
        v.global_off  = chunk_base + v.off;
        v.m           = (idx == 0) ? Ma : Mb;
        v.m_chunk     = M_c;
        v.m_sp_stride = (idx == 0) ? Ma_ss : Mb_ss;
        v.m_sp        = std::max(0, std::min(v.m_sp_stride, v.m - R * v.m_sp_stride));
        v.m_pad       = W * v.m_sp_stride;
        v.ro_local    = static_cast<size_t>(R) * static_cast<size_t>(v.m_sp_stride);
        v.ro_global   = static_cast<size_t>(v.off) + v.ro_local;
        v.max_position = 0;
        for (int i = 0; i < v.m; ++i) {
            v.max_position = std::max(v.max_position, positions[v.global_off + i]);
        }
        v.inline_p0   = positions[v.global_off];

        const size_t alt_ro_global = static_cast<size_t>(v.off) + alt_q * static_cast<size_t>(v.m_sp_stride);
        if (chunk_idx == 0) {
            v.h4_a             = d_h4_a_ + v.ro_global * kHcMult * H;
            v.pm_a             = d_pre_mix_a_ + v.ro_global * kHcMult;
            v.pm_b             = d_pre_mix_b_ + v.ro_global * kHcMult;
            v.post             = d_hc_post_ + v.ro_global * kHcMult;
            v.comb             = d_hc_comb_ + v.ro_global * 16u;
            v.ffn_post         = d_hc_post_ + alt_ro_global * kHcMult;
            v.ffn_comb         = d_hc_comb_ + alt_ro_global * 16u;
            v.sub_out_bf16     = d_sub_out_bf16_ + ((idx == 0) ? 0u : static_cast<size_t>(Ma_ss) * H);
            v.ffn_sub_out_bf16 = d_sub_out_band_bf16_ + ((idx == 0) ? 0u : static_cast<size_t>(Ma_ss) * H);
            v.topk_full        = d_comp_topk_ + static_cast<size_t>(v.off) * kIndexTopK;
            v.topk_n_full      = d_comp_topk_n_ + v.off;
            v.topk_sp          = v.topk_full + v.ro_local * kIndexTopK;
            v.topk_n_sp        = v.topk_n_full + v.ro_local;
            v.phys_topk_dst    = (d_cqsp64_topk_phys_ != nullptr && cqsp64_topk_phys_cap_ >= (Ma_ss + Mb_ss))
                ? (d_cqsp64_topk_phys_ + ((idx == 0) ? 0u : static_cast<size_t>(Ma_ss) * kIndexTopK))
                : nullptr;
            v.moe_ag_buf       = d_pp_moe_ag_[idx];
            v.ev_ready         = (idx == 0) ? pp_ev_a_ready_ : pp_ev_b_ready_;
            v.ev_comm          = (idx == 0) ? pp_ev_a_comm_  : pp_ev_b_comm_;
            v.ev_w2_rs         = (idx == 0) ? pp_ev_a_w2_rs_ : pp_ev_b_w2_rs_;
        } else {
            // Chunk 1 lives in d_h4_b_ (0 extra VRAM! Unused during L0..L19 under use_skip_h4b=true).
            // Rank R owns shard R for h4_a; disjoint shard alt_q holds sub_out_bf16 & ffn_sub_out_bf16
            // inside streams 0..1 of alt_q's 4-stream slice (2*m_sp_stride*H <= 4*m_sp_stride*H).
            v.h4_a             = d_h4_b_ + v.ro_global * kHcMult * H;
            v.pm_a             = d_p32k_pre_mix_a_ + v.ro_global * kHcMult;
            v.pm_b             = d_p32k_pre_mix_b_ + v.ro_global * kHcMult;
            v.post             = d_p32k_hc_post_ + v.ro_global * kHcMult;
            v.comb             = d_p32k_hc_comb_ + v.ro_global * 16u;
            v.ffn_post         = d_p32k_hc_post_ + alt_ro_global * kHcMult;
            v.ffn_comb         = d_p32k_hc_comb_ + alt_ro_global * 16u;
            __nv_bfloat16* alt_slice = d_h4_b_ + alt_ro_global * kHcMult * H;
            v.sub_out_bf16     = alt_slice;
            v.ffn_sub_out_bf16 = alt_slice + static_cast<size_t>(v.m_sp_stride) * H;
            v.topk_full        = nullptr;
            v.topk_n_full      = nullptr;
            v.topk_sp          = d_p32k_comp_topk_ + ((idx == 0) ? 0u : static_cast<size_t>(Ma_ss) * kIndexTopK);
            v.topk_n_sp        = d_p32k_comp_topk_n_ + ((idx == 0) ? 0u : static_cast<size_t>(Ma_ss));
            v.phys_topk_dst    = d_p32k_cqsp64_topk_phys_ + ((idx == 0) ? 0u : static_cast<size_t>(Ma_ss) * kIndexTopK);
            v.moe_ag_buf       = d_p32k_moe_ag_ + ((idx == 0) ? 0u : static_cast<size_t>(Ma2_pad) * kPpMoeAgRowBytes);
            v.ev_ready         = (idx == 0) ? p32k_ev_a2_ready_ : p32k_ev_b2_ready_;
            v.ev_comm          = (idx == 0) ? p32k_ev_a2_comm_  : p32k_ev_b2_comm_;
            v.ev_w2_rs         = (idx == 0) ? p32k_ev_a2_w2_rs_ : p32k_ev_b2_w2_rs_;
        }

        // Ephemeral per-attention-phase scratch (disjoint across Chunk 0 -> Chunk 1 in stream order).
        v.mix         = d_hc_mixes_ + v.ro_global * 24u;
        v.rsqrt       = d_mhc_rsqrt_ + v.ro_global;
        v.x_norm_full = d_x_norm_ + static_cast<size_t>(v.off) * H;
        v.x_norm_sp   = d_x_norm_ + v.ro_global * H;
        v.act_fp8     = d_act_fp8_ + ((idx == 0) ? 0u : static_cast<size_t>(Ma) * act_row_bytes());
        v.act_sc      = d_act_scale_ + ((idx == 0) ? 0u : static_cast<size_t>(Ma) * (act_row_bytes() / 32u));
        v.qr_sp       = d_qr_ + v.ro_global * kQLoraRank;
        v.kv_win_cur  = d_kv_win_cur_ + static_cast<size_t>(v.off) * kHeadDim;
        v.sub_out_f32 = d_sub_out_ + static_cast<size_t>(v.off) * H;
        v.cblk        = d_cand_blocks_ + static_cast<size_t>(v.off) * kCandidateTopKBlocks;
        v.ccnt        = d_cand_count_ + v.off;
        v.eids        = d_router_eids_ + static_cast<size_t>(v.off) * kTopK;
        v.rw          = d_router_rw_ + static_cast<size_t>(v.off) * kTopK;
        v.qkv_ag_buf  = d_pp_qkv_ag_[idx];
        return v;
    };

    const PairedMbView mbA1 = make_mb(0, 0);
    const PairedMbView mbB1 = make_mb(0, 1);
    const PairedMbView mbA2 = make_mb(1, 0);
    const PairedMbView mbB2 = make_mb(1, 1);
    const std::array<const PairedMbView*, 4> all_mbs = {&mbA1, &mbB1, &mbA2, &mbB2};

    // DS41_PREFILL_W2_GROUP: W2 and the ring take the rows of the pair in another order, W1/W3 the pairs of each expert.
    // The reduce brings every row back to its place, so nothing behind it changes, except when a part is complete: the
    // last set has rows of every part but the first one.
    namespace wg = ds41::w2_group;
    const bool grouped = p32k_group_.world != 0;
    const wg::Tables& group_tab = p32k_group_tab_;
    uint8_t* const group_sh_fp8 = reinterpret_cast<uint8_t*>(d_sub_out_ + static_cast<size_t>(p32k_group_.own) * H);
    auto rows_ready = [&](const PairedMbView& mb) -> cudaEvent_t {
        return !grouped ? mb.ev_w2_rs : mb.mb4 == 0 ? mbA2.ev_w2_rs : mbB2.ev_w2_rs;
    };
    // `slot` < 0: the reduce behind a send on comm_stream_, `lag` packets back.
    auto wait_reduce = [&](int mb4, const float* own_q, uint16_t* dst, size_t q_elems, int cols, int col0, uint64_t lag, int slot) -> bool {
        if (grouped) {
            wg::RowTable rows{group_tab.own, {}, {}};
            for (size_t i = 0; i < 4u; ++i) {
                rows.part[i] = reinterpret_cast<uint16_t*>(all_mbs[i]->ffn_sub_out_bf16);
                rows.first[i] = i == 0 ? 0 : rows.first[i - 1] + p32k_group_.from[i - 1].stride;
            }
            rows.to += rows.first[static_cast<size_t>(mb4)]; // the sets are as large as the parts
            return comm_.w2_direct_mr_wait_reduce_to_rows(own_q, rows.part[0], rows, q_elems, H, cols, col0, comm_stream_, lag, slot);
        }
        return slot < 0 ? comm_.w2_direct_mr_wait_reduce(own_q, dst, nullptr, q_elems, H, cols, col0, 0, comm_stream_, lag)
                        : comm_.w2_direct_mr_wait_reduce_band(own_q, dst, nullptr, q_elems, H, cols, col0, 0, comm_stream_, static_cast<uint32_t>(slot));
    };

    const bool p21b_mhc_on = env_prefill_mhc_p13e() && ds41::prefill_p21b::env_prefill_mhc_p21b() && (H == kHiddenSize);
    const size_t p21b_q_local_bytes =
        static_cast<size_t>(cfg_.max_batch_tokens) * H_local * kHeadDim * sizeof(__nv_bfloat16);
    const void* p21b_hilo_cached_src = nullptr;
    auto get_p21b_hilo = [&](const auto& hc_fn, const __nv_bfloat16* pre_hilo) -> const uint4* {
        if (!p21b_mhc_on) return nullptr;
        if (!mhc_onthefly_fp32_ && pre_hilo != nullptr) {
            return reinterpret_cast<const uint4*>(pre_hilo);
        }
        if (mhc_onthefly_fp32_ && d_hc_fn_hilo_scratch_ != nullptr &&
            hc_fn.valid() && hc_fn.dtype == ds41::pack::DTYPE_F32) {
            if (p21b_hilo_cached_src != hc_fn.data) {
                rt_mhc_presplit_hc_fn_f32_p21b_kernel<<<H / 64, 256, 0, stream_>>>(
                    static_cast<const float*>(hc_fn.data),
                    reinterpret_cast<uint4*>(d_hc_fn_hilo_scratch_), H);
                p21b_hilo_cached_src = hc_fn.data;
            }
            return reinterpret_cast<const uint4*>(d_hc_fn_hilo_scratch_);
        }
        return nullptr;
    };
    auto get_p21b_x_scratch = [&](int grid, bool q_local_dead) -> __nv_bfloat16* {
        if (!q_local_dead || d_q_local_ == nullptr) return nullptr;
        if (p21b_q_local_bytes < ds41::prefill_p21b::mhc_p21b_x_scratch_bytes(grid, H)) return nullptr;
        return d_q_local_;
    };

    auto use_p13d_gemm = [&](int m_cur, int m_full) noexcept -> bool {
        if (!p13d_on) return false;
        if (env_batch_invariant_exact() > 0 && m_full <= 1024) return false;
        return (m_cur > 128);
    };

    auto launch_shared_w1w3 = [&](const LayerWeights& lw, const uint8_t* x_fp8, const uint8_t* x_sc,
                                  uint8_t* out_fp8, uint8_t* out_sc, int m_cur,
                                  int a_row_stride, int a_sc_row_stride) {
        const int I_sh = lw.shared_w1.rows;
        ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
            x_fp8, x_sc,
            lw.shared_w1.weight, lw.shared_w1.scale,
            lw.shared_w3.weight, lw.shared_w3.scale,
            out_fp8, out_sc, m_cur, I_sh, H, stream_,
            /*allow_tma=*/true, a_row_stride, a_sc_row_stride);
    };

    auto launch_shared_w2_band = [&](const LayerWeights& lw, const uint8_t* sh_fp8, const uint8_t* sh_sc,
                                     float* dst_f32, int m_cur, int n_cols, int w_row_off, int c_stride) -> bool {
        const int I_sh = lw.shared_w1.rows;
        return check_cuda(launch_linear_fp8_prequant(
                              sh_fp8, sh_sc, lw.shared_w2, dst_f32, false,
                              m_cur, n_cols, I_sh, w_row_off, 0, stream_,
                              1, 0, 0, c_stride, 0, 0, nullptr, nullptr, /*c_evict_last=*/true, false),
                          "p32k shared_w2_band", err_out);
    };

    // GLP hooks (identical bit-for-bit to 28_prefill_pingpong.cuh)
    auto glp_fold_rows = [&](const PairedMbView& mb, int dir_layer) -> bool {
        return mb.m_sp <= 0 || check_cuda(
            ds41::cuda::launch_ds41_glp_project_mhc4_mean_bf16(
                mb.h4_a, glp_layer_dir(dir_layer), mb.m_sp, H, glp_alpha_, stream_), "p32k glp_hc_fold", err_out);
    };
    auto glp_oproj_rows = [&](const PairedMbView& mb, int L) -> bool {
        if (mb.m_sp <= 0 || !glp_hc_fold_layer_active(L)) return true;
        return check_cuda(
            ds41::cuda::launch_ds41_glp_project_rows_bf16(
                mb.sub_out_bf16, glp_layer_dir(L), mb.m_sp, H, glp_alpha_, stream_), "p32k glp_oproj", err_out);
    };
    auto glp_post_fold_skip_h4b = [&](const PairedMbView& mb, int dir_layer) -> bool {
        if (mb.m_sp <= 0) return true;
        rt_glp_pp_post_update_fold_kernel<<<mb.m_sp, 256, 0, stream_>>>(
            mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb, mb.ffn_sub_out_bf16, mb.ffn_post, mb.ffn_comb,
            glp_layer_dir(dir_layer), glp_alpha_, mb.m_sp, 0, mb.m_sp_stride);
        return check_cuda(cudaGetLastError(), "p32k glp_post_fold", err_out);
    };

    auto run_mb_prev_ffn_post_and_attn_pre = [&](const PairedMbView& mb, int L, bool has_prev,
                                                 bool prev_already_closed, bool next_is_engram) -> bool {
        const LayerWeights& lw = weights_->layer(L);
        uint8_t* fp8_sp = mb.act_fp8 + mb.ro_local * H;
        uint8_t* sc_sp  = mb.act_sc + mb.ro_local * (H / 32);
        const bool glp_fold_prev = has_prev && glp_hc_fold_layer_active(L - 1);
        const bool split_boundary = next_is_engram || glp_fold_prev;

        if (has_prev && !prev_already_closed) {
            {
                PpScope sg_w(pp_prof, L, PpStage::kWaitPrevW2, stream_, mb.mb4);
                if (!check_cuda(cudaStreamWaitEvent(stream_, rows_ready(mb), 0), "p32k wait prev w2_rs", err_out)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    return false;
                }
            }
            if (mb.m_sp <= 0) return true;
            PpScope sg_post(pp_prof, L, PpStage::kMhcPre, stream_, mb.mb4);
            if (!split_boundary) {
                const int need_x_norm = (is_kv_source_layer(L) || is_index_source_layer(L)) ? 1 : 0;
                const void* attn_w_ptr = mhc_onthefly_fp32_ ? lw.hc_attn_fn.data : static_cast<const void*>(d_hc_attn_hilo_[L]);
                const int g = ds41_mhc_p13e_grid(mb.m_sp, sm_count, need_x_norm);
                const uint4* p21b_hilo = get_p21b_hilo(lw.hc_attn_fn, d_hc_attn_hilo_[L]);
                if (ds41::prefill_p21b::should_use_mhc_p21b(
                        p21b_mhc_on, mb.m_sp, H, p21b_hilo != nullptr,
                        lw.attn_norm.dtype == ds41::pack::DTYPE_BF16)) {
                    launch_mhc_p21b<1>(g, stream_,
                        mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                        mb.ffn_sub_out_bf16, mb.ffn_post, mb.ffn_comb,
                        mb.pm_a, p21b_hilo,
                        lw.hc_attn_scale.data, lw.hc_attn_scale.dtype,
                        lw.hc_attn_base.data, lw.hc_attn_base.dtype,
                        static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                        nullptr, mb.pm_b, mb.post, mb.comb,
                        get_p21b_x_scratch(g, /*q_local_dead=*/true),
                        mb.x_norm_sp, fp8_sp, sc_sp, nullptr,
                        mb.m_sp, H, kRmsNormEps, need_x_norm, /*x_norm_evict_last=*/false,
                        0, mb.m_sp_stride);
                    return true;
                }
                if (mhc_onthefly_fp32_) {
                    rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel<true><<<g, 128, 0, stream_>>>(
                        mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                        mb.ffn_sub_out_bf16, mb.ffn_post, mb.ffn_comb,
                        mb.pm_a, attn_w_ptr,
                        static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                        mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                        mb.m_sp, H, kRmsNormEps, need_x_norm, 0, mb.m_sp_stride);
                } else {
                    rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel<false><<<g, 128, 0, stream_>>>(
                        mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                        mb.ffn_sub_out_bf16, mb.ffn_post, mb.ffn_comb,
                        mb.pm_a, attn_w_ptr,
                        static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                        mb.mix, mb.x_norm_sp, fp8_sp, sc_sp,
                        mb.m_sp, H, kRmsNormEps, need_x_norm, 0, mb.m_sp_stride);
                }
                rt_mhc_split_sinkhorn_kernel<<<mb.m_sp, 16, 0, stream_>>>(
                    mb.mix, lw.hc_attn_scale.data, lw.hc_attn_scale.dtype,
                    lw.hc_attn_base.data, lw.hc_attn_base.dtype,
                    mb.pm_b, mb.post, mb.comb, mb.m_sp);
                return true;
            }
            if (glp_fold_prev) {
                if (!glp_post_fold_skip_h4b(mb, L - 1)) return false;
            } else {
                rt_mhc_post_update_skip_h4b_kernel<<<dim3((H / 8 + 255) / 256, mb.m_sp), 256, 0, stream_>>>(
                    mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                    mb.ffn_sub_out_bf16, mb.ffn_post, mb.ffn_comb, mb.m_sp, H, 0, mb.m_sp_stride);
            }
            if (next_is_engram) return true;
        }
        if (mb.m_sp <= 0) return true;
        PpScope sg_mhc(pp_prof, L, PpStage::kMhcPre, stream_, mb.mb4);
        const int need_x_norm = (is_kv_source_layer(L) || is_index_source_layer(L)) ? 1 : 0;
        const uint4* p21b_hilo_st = get_p21b_hilo(lw.hc_attn_fn, d_hc_attn_hilo_[L]);
        if (ds41::prefill_p21b::should_use_mhc_p21b(
                p21b_mhc_on, mb.m_sp, H, p21b_hilo_st != nullptr,
                lw.attn_norm.dtype == ds41::pack::DTYPE_BF16)) {
            const int g = ds41_mhc_p13e_grid(mb.m_sp, sm_count, need_x_norm);
            launch_mhc_p21b<2>(g, stream_,
                mb.h4_a, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                mb.pm_a, p21b_hilo_st,
                lw.hc_attn_scale.data, lw.hc_attn_scale.dtype,
                lw.hc_attn_base.data, lw.hc_attn_base.dtype,
                static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                nullptr, mb.pm_b, mb.post, mb.comb,
                get_p21b_x_scratch(g, /*q_local_dead=*/true),
                mb.x_norm_sp, fp8_sp, sc_sp, nullptr,
                mb.m_sp, H, kRmsNormEps, need_x_norm, /*x_norm_evict_last=*/false, 0, 0);
            return true;
        }
        if (mhc_onthefly_fp32_) {
            rt_mhc_project_and_pre_mix_fused_hilo_kernel<true><<<(mb.m_sp + 15) / 16, 128, 0, stream_>>>(
                mb.h4_a, mb.pm_a, lw.hc_attn_fn.data,
                static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                mb.mix, mb.x_norm_sp, fp8_sp, sc_sp, mb.m_sp, H, kRmsNormEps, need_x_norm);
        } else {
            rt_mhc_project_and_pre_mix_fused_hilo_kernel<false><<<(mb.m_sp + 15) / 16, 128, 0, stream_>>>(
                mb.h4_a, mb.pm_a, d_hc_attn_hilo_[L],
                static_cast<const __nv_bfloat16*>(lw.attn_norm.data),
                mb.mix, mb.x_norm_sp, fp8_sp, sc_sp, mb.m_sp, H, kRmsNormEps, need_x_norm);
        }
        rt_mhc_split_sinkhorn_kernel<<<mb.m_sp, 16, 0, stream_>>>(
            mb.mix, lw.hc_attn_scale.data, lw.hc_attn_scale.dtype,
            lw.hc_attn_base.data, lw.hc_attn_base.dtype,
            mb.pm_b, mb.post, mb.comb, mb.m_sp);
        return true;
    };

    const bool fuse_index_scale = env_flag_with_alias("DS41_PP_P41H_INDEX_SCALE", nullptr, false);
    auto project_index_weights = [&](const PairedMbView& mb, const LayerWeights& lw) -> bool {
        const auto& w = lw.idx_weights_proj;
        static_assert(kIndexHeads == 32 && kHiddenSize % 32 == 0);
        if (fuse_index_scale && mb.m_sp > 128 && w.dtype == ds41::pack::DTYPE_BF16 &&
            (reinterpret_cast<uintptr_t>(w.data) & 15u) == 0u) {
            rt_linear_bf16_mma_large_kernel<false, 3, 32, 32, 2, 4>
                <<<dim3(1, (mb.m_sp + 31) / 32), 256, 0, stream_>>>(
                    mb.x_norm_sp, static_cast<const __nv_bfloat16*>(w.data), d_iw_,
                    mb.m_sp, kIndexHeads, H, 1.0f, nullptr);
            return check_cuda(cudaPeekAtLastError(), "p32k index weights fused", err_out);
        } else {
            if (!check_cuda(launch_linear_dense<false, 0>(mb.x_norm_sp, w.data, w.dtype, d_iw_,
                                mb.m_sp, kIndexHeads, H, 1.0f, nullptr, stream_),
                            "p32k index weights dense", err_out)) {
                return false;
            }
            ds41::longctx::launch_scale_index_weights(d_iw_, mb.m_sp, stream_);
            return check_cuda(cudaPeekAtLastError(), "p32k scale index weights", err_out);
        }
    };

    int cq_phys_resolved_src[4] = {-1, -1, -1, -1};
    const bool overlap_kv = env_flag_with_alias("DS41_PP_P41H_KV_OVERLAP", nullptr, false);

    // Persistent projections (DS41_PREFILL_DENSE_PERSIST). stream_ runs one of them at a time, so they
    // share one counter buffer.
    namespace dense_p = ds41::prefill_dense_p;
    const dense_p::Ctx dense = dense_p::make_ctx(d_pp_dense_ctr_, sm_count_, W);

    auto run_mb_qkv_pack_cqsp64 = [&](const PairedMbView& mb, int L, const int32_t* dev_pos) -> bool {
        if (mb.m_sp <= 0) return true;
        PpScope sg_qkv(pp_prof, L, PpStage::kQkvPack, stream_, mb.mb4);
        const LayerWeights& lw = weights_->layer(L);
        const int ratio = compress_ratio_for_layer(L);
        const float* freqs32 = d_rope_freqs_ + ((ratio > 0) ? 32 : 0);
        uint8_t* fp8_sp = mb.act_fp8 + mb.ro_local * H;
        uint8_t* sc_sp  = mb.act_sc + mb.ro_local * (H / 32);
        __nv_bfloat16* kv_sp = mb.kv_win_cur + mb.ro_local * kHeadDim;
        const bool p13d_qkv_ok =
            use_p13d_gemm(mb.m_sp, mb.m) && (mb.m_sp > 0) &&
            ((kQLoraRank & 127) == 0) && ((kHeadDim & 127) == 0) && ((H & 63) == 0) &&
            (lw.wq_a.cols == H) && (lw.wkv.cols == H) &&
            (((ds41::dense_one::bits(lw.wq_a.weight) | ds41::dense_one::bits(lw.wkv.weight)) & 15u) == 0u) &&
            (((reinterpret_cast<uintptr_t>(sc_sp) | reinterpret_cast<uintptr_t>(lw.wq_a.scale) |
               reinterpret_cast<uintptr_t>(lw.wkv.scale)) & 1u) == 0u);
        if (p13d_qkv_ok &&
            dense_p::try_wq_a_wkv(
                dense, fp8_sp, sc_sp, lw.wq_a.weight, lw.wq_a.scale, mb.qr_sp, kQLoraRank,
                lw.wkv.weight, lw.wkv.scale, kv_sp, kHeadDim, mb.m_sp, H, stream_)) {
        } else if (p13d_qkv_ok) {
            ds41::prefill_attn_opt::launch_prefill_wq_a_wkv_fused(
                fp8_sp, sc_sp,
                lw.wq_a.weight, lw.wq_a.scale, mb.qr_sp, kQLoraRank,
                lw.wkv.weight, lw.wkv.scale, kv_sp, kHeadDim,
                mb.m_sp, H, stream_);
        } else {
            if (!check_cuda(launch_linear_fp8_prequant(fp8_sp, sc_sp, lw.wq_a, mb.qr_sp, true,
                                                       mb.m_sp, kQLoraRank, H, 0, 0, stream_),
                            "p32k wq_a", err_out) ||
                !check_cuda(launch_linear_fp8_prequant(fp8_sp, sc_sp, lw.wkv, kv_sp, true,
                                                       mb.m_sp, kHeadDim, H, 0, 0, stream_),
                            "p32k wkv", err_out)) {
                return false;
            }
        }
        uint8_t* qr_fp8_sp = mb.act_fp8 + mb.ro_local * kQLoraRank;
        uint8_t* qr_sc_sp  = mb.act_sc + mb.ro_local * (kQLoraRank / 32);
        const bool dense_norms = dense_p::norms_ok(dense, mb.m_sp, {mb.qr_sp, kv_sp, lw.q_norm.data, lw.kv_norm.data});
        if (dense_norms) {
            dense_p::launch_q_norm(mb.qr_sp, lw.q_norm.data, lw.q_norm.dtype, qr_fp8_sp, qr_sc_sp, mb.m_sp, kRmsNormEps, stream_);
        } else {
            rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<false><<<mb.m_sp, 256, 0, stream_>>>(
                mb.qr_sp, lw.q_norm.data, lw.q_norm.dtype, qr_fp8_sp, qr_sc_sp, mb.m_sp, kQLoraRank, kRmsNormEps);
        }
        const size_t kv_q_bytes = static_cast<size_t>(mb.m_sp_stride) * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes;
        uint8_t* kv_q_ptr = mb.qkv_ag_buf + static_cast<size_t>(R) * kv_q_bytes;
        if (dense_norms) {
            dense_p::launch_kv_norm(kv_sp, lw.kv_norm.data, lw.kv_norm.dtype, dev_pos + mb.ro_global, freqs32,
                                    kv_q_ptr, mb.m_sp, kRmsNormEps, stream_);
        } else {
            ds41::prefill_cqsp64::rt_kv_win_norm_rope_mxfp8_emit_kernel<<<mb.m_sp, 256, 0, stream_>>>(
                kv_sp, lw.kv_norm.data, lw.kv_norm.dtype, dev_pos + mb.ro_global, freqs32,
                kv_q_ptr, nullptr, mb.m_sp, kRmsNormEps);
        }
        return check_cuda(cudaPeekAtLastError(), "p32k qkv_pack_cqsp64", err_out);
    };

    auto run_mb_cqsp64_attn_mhc_router_pack = [&](const PairedMbView& mb, int L,
                                                  int32_t* dev_slots, int32_t* dev_pos,
                                                  bool p39e_router) -> bool {
        const LayerWeights& lw = weights_->layer(L);
        const EncCqsp64LayerWeights& enc_lw = enc_cqsp64_layers_[static_cast<size_t>(L)];
        const int ratio = compress_ratio_for_layer(L);
        const int src_idx = kv_source_index_for_layer(L);
        const float* freqs32 = d_rope_freqs_ + ((ratio > 0) ? 32 : 0);

        auto wait_for_kv = [&]() {
            PpScope sg_w(pp_prof, L, PpStage::kWaitKvAg, stream_, mb.mb4);
            return check_cuda(cudaStreamWaitEvent(stream_, mb.ev_comm, 0), "p32k cq wait kv", err_out);
        };
        if (!overlap_kv && !wait_for_kv()) return false;

        const uint8_t* qr_fp8_sp = mb.act_fp8 + mb.ro_local * kQLoraRank;
        const uint8_t* qr_sc_sp  = mb.act_sc + mb.ro_local * (kQLoraRank / 32);
        constexpr int wqb_n = ds41::prefill_cqsp64::kCqsp64OFlatAllDim;
        bool rope_in_flash = false;   // q left wq_b without its RoPE
        if (mb.m_sp > 0) {
            PpScope sg_wqb(pp_prof, L, PpStage::kWqb, stream_, mb.mb4);
            const bool p13d_wqb_ok =
                use_p13d_gemm(mb.m_sp, mb.m) && ((wqb_n & 127) == 0) && ((kQLoraRank & 63) == 0) &&
                (kHeadDim == 512) && (enc_lw.wq_b.cols == kQLoraRank) &&
                ((ds41::dense_one::bits(enc_lw.wq_b.weight) & 15u) == 0u) &&
                (((reinterpret_cast<uintptr_t>(qr_sc_sp) | reinterpret_cast<uintptr_t>(enc_lw.wq_b.scale)) & 1u) == 0u);
            rope_in_flash = p13d_wqb_ok &&
                dense_p::try_wq_b_no_rope(dense, qr_fp8_sp, qr_sc_sp, enc_lw.wq_b.weight, enc_lw.wq_b.scale, d_q_local_,
                                          mb.m_sp, wqb_n, kQLoraRank, 0, stream_);
            if (rope_in_flash) {
            } else if (p13d_wqb_ok) {
                ds41::prefill_attn_opt::launch_prefill_wq_b_rope_fused(
                    qr_fp8_sp, qr_sc_sp, enc_lw.wq_b.weight, enc_lw.wq_b.scale, d_q_local_,
                    dev_pos + mb.ro_global, freqs32, mb.m_sp, wqb_n, kQLoraRank, 0, stream_);
            } else {
                if (!check_cuda(launch_linear_fp8_prequant(qr_fp8_sp, qr_sc_sp, enc_lw.wq_b, d_q_local_, true,
                                                           mb.m_sp, wqb_n, kQLoraRank, 0, 0, stream_),
                                "p32k wq_b", err_out)) {
                    return false;
                }
                if (mb.m_sp >= 129 && env_prefill_opt_enabled()) {
                    rt_prefill_rope_tail64_bf16_kernel<<<(mb.m_sp + 7) / 8, dim3(32, 8), 0, stream_>>>(
                        d_q_local_, dev_pos + mb.ro_global, freqs32, mb.m_sp, kNumHeads, kHeadDim, false);
                } else {
                    rt_rope_tail64_bf16_kernel<<<dim3(kNumHeads / 8, mb.m_sp), dim3(32, 8), 0, stream_>>>(
                        d_q_local_, dev_pos + mb.ro_global, freqs32, mb.m_sp, kNumHeads, kHeadDim, false);
                }
            }
        }
        if (overlap_kv && !wait_for_kv()) return false;

        if (ratio > 0 && src_idx >= 0) {
            if (is_kv_source_layer(L)) {
                PpScope sg_ckv(pp_prof, L, PpStage::kCompKv, stream_, mb.mb4);
                int32_t* saved_slots = d_slot_ids_;
                int32_t* saved_pos   = d_positions_;
                d_slot_ids_  = dev_slots + mb.off;
                d_positions_ = dev_pos + mb.off;
                const bool kv_ok = run_kv_source_write(
                    L, slot_ids + mb.global_off, positions + mb.global_off, mb.m, mb.x_norm_full, err_out,
                    /*sp_active=*/true, /*comm_s=*/comm_stream_);
                d_slot_ids_  = saved_slots;
                d_positions_ = saved_pos;
                if (!kv_ok) return false;
            }
            if (is_index_source_layer(L)) {
                PpScope sg_idx(pp_prof, L, PpStage::kIndexer, stream_, mb.mb4);
                const int max_pos_idx = mb.max_position;
                const int max_c_len = (max_pos_idx + 1) / ratio;
                if (max_c_len <= kIndexTopK) {
                    if (mb.m_sp > 0) {
                        rt_csa2_indexer_fast_small_ctx_kernel<<<mb.m_sp, 256, 0, stream_>>>(
                            dev_pos + mb.ro_global, mb.topk_sp, mb.topk_n_sp, mb.ccnt + mb.ro_local, mb.m_sp, L, ratio);
                    }
                } else {
                    const bool use_longctx = env_longctx_opt() && (kv_pool_.d_idx_k_packed_pool() != nullptr) && (d_iq_packed_ != nullptr);
                    if (mb.m_sp > 0) {
                        if (!check_cuda(launch_linear_fp8_prequant(qr_fp8_sp, qr_sc_sp, lw.idx_wq_b, d_iq_, true,
                                                                   mb.m_sp, kIndexHeads * kIndexHeadDim, kQLoraRank, 0, 0, stream_),
                                        "p32k idx_wq_b", err_out)) {
                            return false;
                        }
                        if (mb.m_sp >= 129 && env_prefill_opt_enabled()) {
                            rt_prefill_rope_tail64_bf16_kernel<<<(mb.m_sp + 7) / 8, dim3(32, 8), 0, stream_>>>(
                                d_iq_, dev_pos + mb.ro_global, freqs32, mb.m_sp, kIndexHeads, kIndexHeadDim, false);
                        } else {
                            rt_rope_tail64_bf16_kernel<<<dim3(kIndexHeads, mb.m_sp), 32, 0, stream_>>>(
                                d_iq_, dev_pos + mb.ro_global, freqs32, mb.m_sp, kIndexHeads, kIndexHeadDim, false);
                        }
                        if (use_longctx) {
                            ds41::longctx::lctx_pack_iq_bf16_to_mxf4_kernel<<<mb.m_sp, 128, 0, stream_>>>(
                                d_iq_, d_iq_packed_, nullptr, mb.m_sp);
                        } else {
                            const int iq_blks = mb.m_sp * kIndexHeads * (kIndexHeadDim / 32);
                            rt_fp4_quant_dequant_ue8m0_inplace_kernel<<<(iq_blks + 3) / 4, 128, 0, stream_>>>(
                                d_iq_, mb.m_sp * kIndexHeads, kIndexHeadDim);
                        }
                        if (!project_index_weights(mb, lw)) return false;
                    }
                    const bool pp_cq_strided_idx =
                        ds41::csa2_prune::should_use_strided_enc_indexer(
                            env_strided_enc_indexer_mode(),
                            comm_.ring_direct_a2a_active,
                            /*is_pingpong=*/true,
                            /*cq_local_only=*/true,
                            mb.m, max_c_len, env_strided_enc_indexer_min_clen()) &&
                        (env_batch_invariant_exact() == 0 || mb.m > 1024) &&
                        tp_policy_.prefill_indexer && tp_policy_.even_sp_a2a && use_longctx && (L < kCandidateSourceLayer) &&
                        ((mb.m & 15) == 0) && ((mb.m_sp_stride & 3) == 0) && (mb.m_sp_stride >= 4) &&
                        (static_cast<bool>(comm_.alltoall_idx_q) || static_cast<bool>(comm_.alltoall_bytes)) &&
                        (d_c4_pos_sp_ != nullptr) && (d_c4_slot_sp_ != nullptr);
                    if (pp_cq_strided_idx) {
                        if (pp_prof.active()) ++pp_prof.gates().strided_idx_calls;
                        const int m_local = ds41::prefill_p15o::p15o_strided_local_count(mb.m, R, W);
                        uint8_t* const scr_base = reinterpret_cast<uint8_t*>(mb.sub_out_f32);
                        if (!run_sp_strided_idx_q_a2a(
                                d_iq_packed_, d_iw_, d_iq_packed_, d_iw_, scr_base,
                                mb.m_sp, stream_, comm_stream_, err_out)) {
                            return false;
                        }
                        ds41::prefill_p15o::launch_p15o_idx_strided_gather_meta(
                            dev_pos + mb.off, dev_slots + mb.off, d_c4_pos_sp_, d_c4_slot_sp_, mb.m, R, W, stream_);
                        int32_t* const topk_str   = reinterpret_cast<int32_t*>(scr_base);
                        int32_t* const topk_n_str = topk_str + static_cast<size_t>(mb.m_sp) * kIndexTopK;
                        uint8_t* const post_scr   = reinterpret_cast<uint8_t*>(
                            (reinterpret_cast<uintptr_t>(topk_n_str + mb.m_sp) + 15u) & ~static_cast<uintptr_t>(15u));
                        int32_t* const cblk_sp    = mb.cblk + mb.ro_local * kCandidateTopKBlocks;
                        int32_t* const ccnt_sp    = mb.ccnt + mb.ro_local;
                        launch_prefill_mxf4_full_indexer(
                            d_iq_packed_, d_iw_, d_c4_slot_sp_, d_c4_pos_sp_,
                            topk_str, topk_n_str, cblk_sp, ccnt_sp,
                            m_local, slot_ids[mb.global_off], max_c_len, max_pos_idx + 1,
                            L, src_idx, ratio, stream_);
                        if (!run_sp_strided_idx_topk_a2a(
                                topk_str, topk_n_str, mb.topk_sp, mb.topk_n_sp,
                                post_scr, mb.m_sp, stream_, comm_stream_, err_out)) {
                            return false;
                        }
                    } else if (mb.m_sp > 0) {
                        int32_t* const cblk_sp = mb.cblk + mb.ro_local * kCandidateTopKBlocks;
                        int32_t* const ccnt_sp = mb.ccnt + mb.ro_local;
                        if (use_longctx) {
                            launch_prefill_mxf4_full_indexer(
                                d_iq_packed_, d_iw_, dev_slots + mb.ro_global, dev_pos + mb.ro_global,
                                mb.topk_sp, mb.topk_n_sp, cblk_sp, ccnt_sp,
                                mb.m_sp, slot_ids[mb.global_off], max_c_len, max_pos_idx + 1,
                                L, src_idx, ratio, stream_);
                        } else {
                            rt_csa2_indexer_q4_tc_kernel<<<(mb.m_sp + 3) / 4, 256, 49664, stream_>>>(
                                d_iq_, d_iw_, dev_slots + mb.ro_global, dev_pos + mb.ro_global,
                                kv_pool_.d_page_tables(), kv_pool_.d_idx_k_pool(),
                                kv_pool_.d_idx_k_packed_pool(), mb.topk_sp, mb.topk_n_sp,
                                cblk_sp, ccnt_sp, mb.m_sp, L, src_idx, ratio, kv_pool_.max_pages_per_slot());
                        }
                    }
                }
            }
        }

        if (mb.m_sp > 0) {
            PpScope sg_fa(pp_prof, L, PpStage::kFlash, stream_, mb.mb4);
            const int32_t* cq_phys_ptr = nullptr;
            if (env_cqsp64_phys_cache() && ratio > 0 && src_idx >= 0 &&
                kv_pool_.d_comp_kv_fp4_pool() != nullptr && mb.phys_topk_dst != nullptr) {
                if (is_index_source_layer(L)) {
                    ds41::longctx::lctx_resolve_topk_phys_rows_kernel<<<mb.m_sp, 256, 0, stream_>>>(
                        mb.topk_sp, mb.topk_n_sp,
                        dev_slots + mb.ro_global, kv_pool_.d_page_tables(),
                        mb.phys_topk_dst, mb.m_sp, src_idx, kv_pool_.max_pages_per_slot());
                    cq_phys_resolved_src[mb.mb4] = src_idx;
                }
                if (cq_phys_resolved_src[mb.mb4] == src_idx) {
                    cq_phys_ptr = mb.phys_topk_dst;
                }
            }
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
            const bool reuse_swa = ds41::prefill_cqsp64::env_cqsp64_swa_bf16_reuse();
            const bool contiguous = reuse_swa && mb.m > kSwaWindow && mb.inline_p0 >= 0 &&
                mb.ro_local + mb.m_sp <= static_cast<size_t>(mb.m);
            if (contiguous) {
                ds41::prefill_cqsp64::prepare_swa_bf16(
                    mb.qkv_ag_buf, mb.kv_win_cur, static_cast<int>(mb.ro_local), mb.m_sp, stream_);
            }
            const float2* inv_rope_tab = get_or_build_cqsp64_inv_rope_tab(
                dev_pos + mb.ro_global, mb.m_sp, freqs32);
            if (!check_cuda(ds41::prefill_cqsp64::launch_prefill_csa2_flash_attn_cqsp64(
                d_q_local_, mb.qkv_ag_buf, nullptr, kv_pool_.d_win_ring(), nullptr,
                kv_pool_.d_comp_kv_fp4_pool(), kv_pool_.d_page_tables(),
                mb.topk_sp, mb.topk_n_sp,
                dev_slots + mb.ro_global, dev_pos + mb.ro_global,
                enc_lw.attn_sink.data, enc_lw.attn_sink.dtype, freqs32,
                nullptr, mb.act_fp8, mb.act_sc, attn_scale,
                mb.m_sp, L, kv_pool_.num_layers(), src_idx, ratio,
                kv_pool_.max_pages_per_slot(), stream_, 0, mb.inline_p0, cq_phys_ptr,
                -999, contiguous ? mb.kv_win_cur : nullptr, rope_in_flash, -1, inv_rope_tab), "p32k CQSP64 flash", err_out)) return false;
        }

        l20_tap_window(L, slot_ids + mb.global_off, positions + mb.global_off, mb.m, mb.qkv_ag_buf, nullptr);
        PpScope sg_wc(pp_prof, L, PpStage::kWinCommit, stream_, mb.mb4);
        if (mb.m > kSwaWindow && env_prefill_opt_enabled()) {
            ds41::prefill_cqsp64::rt_prefill_kv_win_ring_commit_mxfp8_contig_kernel<<<dim3(1, kSwaWindow), 32, 0, stream_>>>(
                mb.qkv_ag_buf, dev_slots + mb.off, dev_pos + mb.off, kv_pool_.d_win_ring(),
                mb.m, L, kv_pool_.num_layers());
        } else {
            ds41::prefill_cqsp64::rt_kv_win_mxfp8_dequant_to_bf16_kernel<<<(mb.m + 7) / 8, 256, 0, stream_>>>(
                mb.qkv_ag_buf, mb.kv_win_cur, mb.m);
            rt_kv_win_ring_commit_kernel<<<dim3((kHeadDim + 255) / 256, mb.m), 256, 0, stream_>>>(
                mb.kv_win_cur, dev_slots + mb.off, dev_pos + mb.off, kv_pool_.d_win_ring(),
                mb.m, L, kv_pool_.num_layers(), /*win_commit_contig=*/(mb.m > 1) ? 1 : 0);
        }
        sg_wc.stop();
        if (mb.m_sp <= 0) return true;

        constexpr int o_groups_all = ds41::prefill_cqsp64::kCqsp64OGroupsAll;
        constexpr int o_mid_all    = ds41::prefill_cqsp64::kCqsp64OMidAllDim;
        constexpr int o_flat_all   = ds41::prefill_cqsp64::kCqsp64OFlatAllDim;
        uint8_t* mid_fp8 = reinterpret_cast<uint8_t*>(d_o_mid_local_);
        uint8_t* mid_sc  = mid_fp8 + static_cast<size_t>(mb.m_sp) * o_mid_all;
        PpScope sg_woa(pp_prof, L, PpStage::kWoa, stream_, mb.mb4);
        const bool p13d_woa_ok =
            use_p13d_gemm(mb.m_sp, mb.m) && ((kOLoraRank & 127) == 0) && (enc_lw.wo_a.cols == 4096) &&
            (((reinterpret_cast<uintptr_t>(mb.act_sc) | reinterpret_cast<uintptr_t>(enc_lw.wo_a.scale)) & 1u) == 0u);
        if (p13d_woa_ok &&
            dense_p::try_wo_a(dense, mb.act_fp8, mb.act_sc, enc_lw.wo_a.weight, enc_lw.wo_a.scale, mid_fp8, mid_sc,
                              mb.m_sp, kOLoraRank, 4096, o_groups_all, 0, o_mid_all, o_mid_all / 32, stream_)) {
        } else if (p13d_woa_ok) {
            ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
                mb.act_fp8, mb.act_sc, enc_lw.wo_a.weight, enc_lw.wo_a.scale,
                mid_fp8, mid_sc, mb.m_sp, kOLoraRank, 4096, o_groups_all,
                o_flat_all, 4096, o_mid_all, kOLoraRank, 0, kOLoraRank, stream_);
        } else {
            if (!check_cuda(launch_linear_fp8_prequant(
                                mb.act_fp8, mb.act_sc, enc_lw.wo_a, nullptr, true,
                                mb.m_sp, kOLoraRank, 4096, 0, 0, stream_,
                                o_groups_all, o_flat_all, 4096, o_mid_all, kOLoraRank, kOLoraRank,
                                mid_fp8, mid_sc, false, false),
                            "p32k wo_a", err_out)) {
                return false;
            }
        }

        sg_woa.stop();

        PpScope sg_wob(pp_prof, L, PpStage::kWob, stream_, mb.mb4); // includes the GLP o_proj, if any
        const bool wob_c4_pp_ok =
            (mb.m_sp >= 16) && (H == 5120) && (lw.wo_b.cols == 8192) &&
            ((ds41::dense_one::bits(lw.wo_b.weight) & 15u) == 0u) &&
            (env_batch_invariant_exact() == 0 || mb.m > 1024);
        if (wob_c4_pp_ok && pp_prof.active()) pp_prof.gates().wob_c4_used = true;
        if (wob_c4_pp_ok &&
            dense_p::try_wo_b(dense, W, mid_fp8, mid_sc, lw.wo_b.weight, lw.wo_b.scale, mb.sub_out_bf16,
                              mb.m_sp, H, stream_)) {
        } else if (wob_c4_pp_ok) {
            const size_t q_local_bytes =
                static_cast<size_t>(cfg_.max_batch_tokens) * H_local * kHeadDim * sizeof(__nv_bfloat16);
            const int p2_mode = env_prefill_wob_persist2cta_mode();
            const bool scratch_ok = (q_local_bytes >= ds41::prefill_wob_canon4::kPersistScratchBytes);
            float* wob_scratch = (p2_mode != 0 && scratch_ok) ? reinterpret_cast<float*>(d_q_local_) : nullptr;
            const auto wob_var = (p2_mode == 1 && wob_scratch != nullptr)
                ? ds41::prefill_wob_canon4::TileVariant::T128x128_Persist2CTA
                : ((p2_mode == 0) ? ds41::prefill_wob_canon4::TileVariant::T128x128_Smem2S
                                  : ds41::prefill_wob_canon4::TileVariant::Auto);
            ds41::prefill_wob_canon4::launch_prefill_wob_contig_for_world(
                W, mid_fp8, mid_sc, lw.wo_b.weight, lw.wo_b.scale, mb.sub_out_bf16,
                mb.m_sp, H, wob_scratch, stream_, wob_var);
        } else {
            const size_t y_q_elems = static_cast<size_t>(mb.m_sp) * H;
            for (int k = 0; k < W; ++k) { // the columns each rank owns outside CQSP-64
                const auto cols = ds41::tp::o_mid_range(k, W);
                if (!check_cuda(launch_linear_fp8_prequant(
                                    mid_fp8 + cols.first, mid_sc + cols.first / 32,
                                    lw.wo_b, mb.sub_out_f32 + static_cast<size_t>(k) * y_q_elems, false,
                                    mb.m_sp, H, static_cast<int>(cols.size()), 0, static_cast<int>(cols.first), stream_,
                                    1, o_mid_all, 0, 0, 0, 0, nullptr, nullptr, false, (mb.m_sp <= 8)),
                                "p32k wo_b", err_out)) {
                    return false;
                }
            }
            const unsigned int rb = static_cast<unsigned int>(
                std::min<size_t>(96u, ((y_q_elems >> 2) + 255u) / 256u));
            launch_sp_wob_reduce(W, rb, mb.sub_out_f32, mb.sub_out_bf16, y_q_elems, stream_);
        }

        if (!glp_oproj_rows(mb, L)) return false;
        sg_wob.stop();

        PpScope sg_mr(pp_prof, L, PpStage::kMhcRouter, stream_, mb.mb4);
        const size_t moe_q_bytes = static_cast<size_t>(mb.m_sp_stride) * kPpMoeAgRowBytes;
        uint8_t* packed_q = mb.moe_ag_buf + static_cast<size_t>(R) * moe_q_bytes;
        bool router_ready = false;
        bool sinkhorn_fused2 = false;
        const void* ffn_w_ptr2 = mhc_onthefly_fp32_ ? lw.hc_ffn_fn.data : static_cast<const void*>(d_hc_ffn_hilo_[L]);
        const int g = ds41_mhc_p13e_grid(mb.m_sp, sm_count, /*write_x_norm=*/1);
        const uint4* p21b_hilo2 = get_p21b_hilo(lw.hc_ffn_fn, d_hc_ffn_hilo_[L]);
        if (ds41::prefill_p21b::should_use_mhc_p21b(
                p21b_mhc_on, mb.m_sp, H, p21b_hilo2 != nullptr,
                lw.ffn_norm.dtype == ds41::pack::DTYPE_BF16)) {
            router_ready = launch_ffn_mhc_p21b(
                lw, g, mb.m_sp, mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                mb.pm_b, p21b_hilo2, nullptr, mb.pm_a,
                mb.ffn_post, mb.ffn_comb,
                get_p21b_x_scratch(g, true), mb.x_norm_sp,
                nullptr, nullptr, packed_q, kPpMoeAgRowBytes,
                mb.rsqrt, d_router_raw_, stream_, mb.m_chunk >= 4096 && mb.m > 1024);
            sinkhorn_fused2 = true;
        } else if (mhc_onthefly_fp32_) {
            rt_mhc_post_update_next_fused_p13e_kernel<true, true><<<g, 128, 0, stream_>>>(
                mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                mb.pm_b, ffn_w_ptr2, static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                nullptr, mb.mix, mb.x_norm_sp, nullptr, nullptr,
                mb.m_sp, H, kRmsNormEps, 1, 0, packed_q, kPpMoeAgRowBytes);
        } else {
            rt_mhc_post_update_next_fused_p13e_kernel<true, false><<<g, 128, 0, stream_>>>(
                mb.h4_a, mb.sub_out_bf16, mb.post, mb.comb,
                mb.pm_b, ffn_w_ptr2, static_cast<const __nv_bfloat16*>(lw.ffn_norm.data),
                nullptr, mb.mix, mb.x_norm_sp, nullptr, nullptr,
                mb.m_sp, H, kRmsNormEps, 1, 0, packed_q, kPpMoeAgRowBytes);
        }
        if (!sinkhorn_fused2) {
            rt_mhc_split_sinkhorn_kernel<<<mb.m_sp, 16, 0, stream_>>>(
                mb.mix, lw.hc_ffn_scale.data, lw.hc_ffn_scale.dtype,
                lw.hc_ffn_base.data, lw.hc_ffn_base.dtype,
                mb.pm_a, mb.ffn_post, mb.ffn_comb, mb.m_sp);
        }

        const bool p13d_router_ok =
            p13d_on && (mb.m_sp > 128) &&
            (env_batch_invariant_exact() == 0 || mb.m > 384) &&
            (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16) &&
            ((H & 63) == 0) && ((kNumRoutedExperts & 1) == 0) &&
            (((reinterpret_cast<uintptr_t>(mb.x_norm_sp) | reinterpret_cast<uintptr_t>(lw.ffn_gate_weight.data)) & 15u) == 0u);
        if (!router_ready && p13d_router_ok) {
            ds41::prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(
                mb.x_norm_sp, static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data),
                d_router_raw_, mb.m_sp, kNumRoutedExperts, H, 1.0f, nullptr, stream_);
        } else if (!router_ready) {
            if (!check_cuda(launch_linear_dense<false, 2>(
                                mb.x_norm_sp, lw.ffn_gate_weight.data, lw.ffn_gate_weight.dtype, d_router_raw_,
                                mb.m_sp, kNumRoutedExperts, H, 1.0f, nullptr, stream_, false),
                            "p32k router dense", err_out)) {
                return false;
            }
        }
        int32_t* eids_sp = mb.eids + mb.ro_local * kTopK;
        float*   rw_sp   = mb.rw + mb.ro_local * kTopK;
        if (p39e_router) {
            rt_prefill_p39e_router_packed_kernel<<<(mb.m_sp + 3) / 4, 128, 0, stream_>>>(
                d_router_raw_, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype, eids_sp, rw_sp, mb.m_sp, packed_q);
            return true;
        }
        rt_router_topk6_canonical_kernel<<<mb.m_sp, 32, 0, stream_>>>(
            d_router_raw_, lw.ffn_gate_bias.data, lw.ffn_gate_bias.dtype, eids_sp, rw_sp, mb.m_sp,
            packed_q, kPpMoeAgRowBytes);
        return true;
    };

    if (start_layer > 0 && glp_hc_fold_layer_active(start_layer - 1)) {
        for (const PairedMbView* mb : all_mbs) {
            if (!glp_fold_rows(*mb, start_layer - 1)) return false;
        }
    }

    for (int L = start_layer; L < end_layer; ++L) {
        const LayerWeights& lw = weights_->layer(L);
        const bool has_prev = (L > start_layer);
        const bool is_last  = (L + 1 == end_layer);
        const bool eng_layer = is_engram_layer(L) && lw.engram.valid() && static_cast<bool>(engram_.fetch_rows);
        const bool run_shared = (!lw.shared_replicated) || (R == 0);
        const int I_rank = lw.experts.inter_per_rank;
        const int I_sh   = lw.shared_w1.rows;
        PpScope sg_layer(pp_prof, L, PpStage::kLayerWall, stream_);
        if (pp_prof.active()) ++pp_prof.gates().cqsp64_layers;
        auto run_engram_mb = [&](const PairedMbView& mb, __nv_bfloat16* h4_chunk) -> bool {
            PpScope sg_eng(pp_prof, L, PpStage::kEngram, stream_, mb.mb4);
            return run_engram_layer(L, slot_ids + mb.global_off, token_ids + mb.global_off,
                                    positions + mb.global_off, mb.m,
                                    h4_chunk + static_cast<size_t>(mb.off) * kHcMult * H, err_out,
                                    true, static_cast<int>(mb.ro_local), mb.m_sp,
                                    static_cast<int>(mb.off));
        };
        // stream_ blocked on the microbatch's MoE AllGather, then its shared W1/W3.
        auto wait_moe_ag = [&](const PairedMbView& mb, const char* tag) -> bool {
            PpScope sg_w(pp_prof, L, mb.idx == 0 ? PpStage::kWaitMoeAgA : PpStage::kWaitMoeAgB, stream_, mb.mb4);
            return check_cuda(cudaStreamWaitEvent(stream_, mb.ev_comm, 0), tag, err_out);
        };
        auto run_shared_w1w3 = [&](const PairedMbView& mb, uint8_t* out_fp8, uint8_t* out_sc) {
            PpScope sg_sh13(pp_prof, L, PpStage::kSharedW1W3, stream_, mb.mb4);
            launch_shared_w1w3(
                lw, mb.moe_ag_buf, mb.moe_ag_buf + ds41::prefill_p21b::kMoeAgScaleOffset,
                out_fp8, out_sc, mb.m,
                ds41::prefill_p21b::kMoeAgRowBytes, ds41::prefill_p21b::kMoeAgRowBytes);
        };

        bool prev_closed_c0 = false;
        bool prev_closed_c1 = false;
        if (eng_layer) {
            if (has_prev) {
                if (!run_mb_prev_ffn_post_and_attn_pre(mbA1, L, true, false, /*next_is_engram=*/true) ||
                    !run_mb_prev_ffn_post_and_attn_pre(mbB1, L, true, false, /*next_is_engram=*/true)) {
                    return false;
                }
                prev_closed_c0 = true;
            }
            // Run Chunk 0 (A1, B1) Engram before Chunk 0 attention so B1 H2D immediately
            // triggers Chunk 1's background Engram worker (`p32k_c1_phase_[li] = 1`).
            // Chunk 1 (A2, B2) Engram is deferred until after Chunk 0 attention so C1 NVMe
            // misses and sparse-A2A RoCE overlap Chunk 0's full attention + AG window.
            if (!run_engram_mb(mbA1, d_h4_a_) || !run_engram_mb(mbB1, d_h4_a_)) return false;
        }

        // ---- STAGE 1: Chunk 0 (A1, B1) Attention + KV/SWA commits + MoE AG ----
        const bool p39e_r0 = !reuse1.valid && end_layer <= kNumEncoderLayers &&
                             env_batch_invariant_exact() > 0 &&
                             env_flag_with_alias("DS41_PP_P39E_ROUTER", nullptr, true);
        const bool p39e_r1 = !reuse2.valid && end_layer <= kNumEncoderLayers &&
                             env_batch_invariant_exact() > 0 &&
                             env_flag_with_alias("DS41_PP_P39E_ROUTER", nullptr, true);

        auto run_chunk_attn_and_ag = [&](const PairedMbView& mbA, const PairedMbView& mbB,
                                         const ds41::prefill_swa_boundary::MicrobatchPlan& swa_plan_a,
                                         const ds41::prefill_swa_boundary::MicrobatchPlan& swa_plan_b,
                                         int32_t* dev_slots, int32_t* dev_pos,
                                         bool p39e_r, uint8_t* sh_fp8_dst, uint8_t* sh_sc_dst,
                                         bool prev_closed) -> bool {
            if (!run_mb_prev_ffn_post_and_attn_pre(mbA, L, has_prev, prev_closed, false)) return false;
            if (!run_mb_qkv_pack_cqsp64(mbA, L, dev_pos)) return false;
            if (!check_cuda(cudaEventRecord(mbA.ev_ready, stream_), "p32k A kv ready", err_out) ||
                !check_cuda(cudaStreamWaitEvent(comm_stream_, mbA.ev_ready, 0), "p32k comm wait A kv", err_out)) return false;
            {
                PpScope sg_c(pp_prof, L, PpStage::kCommKvAg, comm_stream_, mbA.mb4);
                if (swa_plan_a.valid) {
                    const uint8_t* tx_tail = mbA.qkv_ag_buf +
                        static_cast<size_t>(swa_plan_a.rank_tail0[R]) * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes;
                    uint8_t* rx_bnd = mbA.qkv_ag_buf + swa_plan_a.scratch_off;
                    if (!run_sp_swa_boundary_exchange(tx_tail, rx_bnd, swa_plan_a.quarter_bytes, comm_stream_, err_out) ||
                        !check_cuda(ds41::prefill_cqsp64::launch_swa_boundary_scatter_mxfp8(
                                        rx_bnd, mbA.qkv_ag_buf, R, mbA.m, mbA.m_sp_stride, comm_stream_, W),
                                    "p32k A swa bnd scatter", err_out)) {
                        return false;
                    }
                    ++last_prefill_diag_.swa_boundary_ag_calls;
                    if (pp_prof.active()) ++pp_prof.gates().swa_boundary_ag_calls;
                } else {
                    const size_t kv_q = static_cast<size_t>(mbA.m_sp_stride) * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes;
                    if (!run_sp_allgather_bytes(mbA.qkv_ag_buf + static_cast<size_t>(R) * kv_q,
                                                mbA.qkv_ag_buf, kv_q, comm_stream_, err_out)) return false;
                }
                if (!check_cuda(cudaEventRecord(mbA.ev_comm, comm_stream_), "p32k A kv done", err_out)) return false;
            }

            if (!run_mb_prev_ffn_post_and_attn_pre(mbB, L, has_prev, prev_closed, false)) return false;
            if (!run_mb_qkv_pack_cqsp64(mbB, L, dev_pos)) return false;
            if (!check_cuda(cudaEventRecord(mbB.ev_ready, stream_), "p32k B kv ready", err_out) ||
                !check_cuda(cudaStreamWaitEvent(comm_stream_, mbB.ev_ready, 0), "p32k comm wait B kv", err_out)) return false;
            {
                PpScope sg_c(pp_prof, L, PpStage::kCommKvAg, comm_stream_, mbB.mb4);
                if (swa_plan_b.valid) {
                    const uint8_t* tx_tail = mbB.qkv_ag_buf +
                        static_cast<size_t>(swa_plan_b.rank_tail0[R]) * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes;
                    uint8_t* rx_bnd = mbB.qkv_ag_buf + swa_plan_b.scratch_off;
                    if (!run_sp_swa_boundary_exchange(tx_tail, rx_bnd, swa_plan_b.quarter_bytes, comm_stream_, err_out) ||
                        !check_cuda(ds41::prefill_cqsp64::launch_swa_boundary_scatter_mxfp8(
                                        rx_bnd, mbB.qkv_ag_buf, R, mbB.m, mbB.m_sp_stride, comm_stream_, W),
                                    "p32k B swa bnd scatter", err_out)) {
                        return false;
                    }
                    ++last_prefill_diag_.swa_boundary_ag_calls;
                    if (pp_prof.active()) ++pp_prof.gates().swa_boundary_ag_calls;
                } else {
                    const size_t kv_q = static_cast<size_t>(mbB.m_sp_stride) * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes;
                    if (!run_sp_allgather_bytes(mbB.qkv_ag_buf + static_cast<size_t>(R) * kv_q,
                                                mbB.qkv_ag_buf, kv_q, comm_stream_, err_out)) return false;
                }
                if (!check_cuda(cudaEventRecord(mbB.ev_comm, comm_stream_), "p32k B kv done", err_out)) return false;
            }

            if (!run_mb_cqsp64_attn_mhc_router_pack(mbA, L, dev_slots, dev_pos, p39e_r)) return false;
            if (!check_cuda(cudaEventRecord(mbA.ev_ready, stream_), "p32k A moe_ag ready", err_out) ||
                !check_cuda(cudaStreamWaitEvent(comm_stream_, mbA.ev_ready, 0), "p32k comm wait A moe_ag", err_out)) return false;
            {
                PpScope sg_c(pp_prof, L, PpStage::kCommMoeAg, comm_stream_, mbA.mb4);
                const size_t moe_q = static_cast<size_t>(mbA.m_sp_stride) * kPpMoeAgRowBytes;
                if (!run_sp_allgather_bytes(mbA.moe_ag_buf + static_cast<size_t>(R) * moe_q,
                                            mbA.moe_ag_buf, moe_q, comm_stream_, err_out) ||
                    !check_cuda(cudaEventRecord(mbA.ev_comm, comm_stream_), "p32k A moe_ag done", err_out)) return false;
            }

            if (!run_mb_cqsp64_attn_mhc_router_pack(mbB, L, dev_slots, dev_pos, p39e_r)) return false;
            if (!check_cuda(cudaEventRecord(mbB.ev_ready, stream_), "p32k B moe_ag ready", err_out) ||
                !check_cuda(cudaStreamWaitEvent(comm_stream_, mbB.ev_ready, 0), "p32k comm wait B moe_ag", err_out)) return false;
            {
                PpScope sg_c(pp_prof, L, PpStage::kCommMoeAg, comm_stream_, mbB.mb4);
                const size_t moe_q = static_cast<size_t>(mbB.m_sp_stride) * kPpMoeAgRowBytes;
                if (!run_sp_allgather_bytes(mbB.moe_ag_buf + static_cast<size_t>(R) * moe_q,
                                            mbB.moe_ag_buf, moe_q, comm_stream_, err_out) ||
                    !check_cuda(cudaEventRecord(mbB.ev_comm, comm_stream_), "p32k B moe_ag done", err_out)) return false;
            }

            // Overlapped on stream_ with B moe_ag: A shared_w1w3!
            if (!wait_moe_ag(mbA, "p32k wait A moe_ag")) return false;
            if (run_shared) run_shared_w1w3(mbA, sh_fp8_dst, sh_sc_dst);
            return true;
        };

        if (!run_chunk_attn_and_ag(mbA1, mbB1, swa_bnd_plan_a1, swa_bnd_plan_b1,
                                   d_slot_ids_, d_positions_, p39e_r0,
                                   d_shared_act_fp8_, d_shared_act_sc_, prev_closed_c0)) {
            return false;
        }
        if (eng_layer) {
            if (has_prev) {
                if (!run_mb_prev_ffn_post_and_attn_pre(mbA2, L, true, false, /*next_is_engram=*/true) ||
                    !run_mb_prev_ffn_post_and_attn_pre(mbB2, L, true, false, /*next_is_engram=*/true)) {
                    return false;
                }
                prev_closed_c1 = true;
            }
            // Flush queued Chunk 0 GPU/Ring4 work to hardware before the host thread may wait on C1 Engram.
            auto flush_stream = [&](cudaStream_t st, const char* tag) -> bool {
                const cudaError_t q = cudaStreamQuery(st);
                return (q == cudaSuccess || q == cudaErrorNotReady) ? true : check_cuda(q, tag, err_out);
            };
            if (!flush_stream(stream_, "p32k flush stream before C1 engram") ||
                !flush_stream(comm_stream_, "p32k flush comm_stream before C1 engram")) {
                return false;
            }
            if (!run_engram_mb(mbA2, d_h4_b_) || !run_engram_mb(mbB2, d_h4_b_)) return false;
        }
        // Notice: B1's moe_ag is in flight on comm_stream_ while Chunk 1 (A2, B2) runs Engram + Attention!
        if (!run_chunk_attn_and_ag(mbA2, mbB2, swa_bnd_plan_a2, swa_bnd_plan_b2,
                                   d_p32k_slot_ids_, d_p32k_positions_, p39e_r1,
                                   d_p32k_shared_act_fp8_, d_p32k_shared_act_sc_, prev_closed_c1)) {
            return false;
        }

        // Wait for B1 moe_ag (already complete during A2/B2 attn!) -> shared_w1w3(B1)
        // AND hoist shared_w2(A1) into d_shared_out_[0..Ma1*H) while B2 moe_ag is in flight on comm_stream_!
        const bool h16_sh_a1_precomputed =
            run_shared && (d_shared_out_ != nullptr) &&
            ds41::prefill_p16b::env_h16_hoist_shared_w2_a();
        if (!wait_moe_ag(mbB1, "p32k wait B1 moe_ag")) return false;
        if (run_shared) {
            run_shared_w1w3(mbB1, d_shared_act_fp8_ + static_cast<size_t>(Ma1) * I_sh,
                            d_shared_act_sc_ + static_cast<size_t>(Ma1) * (I_sh / 32));
            if (h16_sh_a1_precomputed) {
                PpScope sg_hoist(pp_prof, L, PpStage::kHoistSharedW2, stream_, mbA1.mb4);
                if (pp_prof.active()) ++pp_prof.gates().hoist_shared_layers;
                if (!check_cuda(launch_linear_fp8_prequant(
                                    d_shared_act_fp8_, d_shared_act_sc_, lw.shared_w2, d_shared_out_, false,
                                    Ma1, H, I_sh, 0, 0, stream_),
                                "p32k hoist shared_w2 A1", err_out)) {
                    return false;
                }
            }
        }
        // Wait for B2 moe_ag -> shared_w1w3(B2)
        if (!wait_moe_ag(mbB2, "p32k wait B2 moe_ag")) return false;
        if (run_shared) {
            run_shared_w1w3(mbB2, d_p32k_shared_act_fp8_ + static_cast<size_t>(Ma2) * I_sh,
                            d_p32k_shared_act_sc_ + static_cast<size_t>(Ma2) * (I_sh / 32));
        }

        // ---- STAGE 2: ONE Joint 4-Way CSR + ONE Joint 32K Routed W1/W3 Pass ----
        namespace p24d = ds41::prefill_w1w3_p24d;
        const bool p43a_32k = p24d::env_w1w3_p43a() &&
            p24d::use_p43a(M_pair, H, I_rank, p24d::env_p24d_mtile_reuse(), p24d::env_w1w3_p24d_grp(), -1);
        const bool sized_32k = p24d::use_sized_queues(
            M_pair, I_rank, p16a_work_cap_, p24d::env_p24d_mtile_reuse(),
            ds41::p41h::request_encoder_sized(M_pair, false));
        const bool pipe_32k = p24d::use_w1w3_pipe(
            M_pair, p43a_32k, sized_32k, w1w3_pipe_ready_, lw.experts.d_w1_pipe_tmaps && lw.experts.d_w3_pipe_tmaps,
            p16a_work_cap_, sm_count_, I_rank);
        {
            int32_t* d_csr_blk_a1 = reinterpret_cast<int32_t*>(d_moe_out_band_);
            const size_t blk_stride = static_cast<size_t>(kP16aCsrBlocks) * kNumRoutedExperts;
            int32_t* d_csr_blk_b1 = d_csr_blk_a1 + blk_stride;
            int32_t* d_csr_blk_a2 = d_csr_blk_b1 + blk_stride;
            int32_t* d_csr_blk_b2 = d_csr_blk_a2 + blk_stride;

            PpScope sg_hist(pp_prof, L, PpStage::kCsrHist, stream_);
            rt_moe_pack_csr_hist_ab4_packed_kernel<<<kP16aCsrBlocks, 256, 0, stream_>>>(
                mbA1.moe_ag_buf, Ma1 * kTopK,
                mbB1.moe_ag_buf, Mb1 * kTopK,
                mbA2.moe_ag_buf, Ma2 * kTopK,
                mbB2.moe_ag_buf, Mb2 * kTopK,
                ds41::prefill_p21b::kMoeAgRowBytes, ds41::prefill_p21b::kMoeAgEidsOffset,
                d_csr_blk_a1, d_csr_blk_b1, d_csr_blk_a2, d_csr_blk_b2);
            if (!check_cuda(cudaGetLastError(), "p32k csr hist ab4", err_out)) return false;
            sg_hist.stop();

            PpScope sg_scan(pp_prof, L, PpStage::kCsrScan, stream_);
            ds41::prefill_moe::with_tile_width(I_rank, [&](auto inter_w) {
                const p24d::CsrWork96T<decltype(inter_w)::value> work{
                    static_cast<p24d::P24dWorkItem*>(d_p16a_work_items_),
                    d_p16a_num_work_, p24d::compute_n_tiles_192(I_rank), p16a_work_cap_,
                    p24d::env_p24d_mtile_reuse(), sized_32k, -1, p24d::env_w1w3_p24d_grp(), p43a_32k};
                rt_moe_pack_csr_scan_ab4_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                    d_csr_blk_a1, d_csr_blk_b1, d_csr_blk_a2, d_csr_blk_b2,
                    d_active_exp_, d_expert_offs_, d_p32k_expert_b1_, d_p32k_expert_a2_, d_p32k_expert_b2_,
                    d_num_active_, d_moe_work_ctr_, work);
            });
            if (!check_cuda(cudaGetLastError(), "p32k csr scan ab4", err_out)) return false;
            sg_scan.stop();

            PpScope sg_scat(pp_prof, L, PpStage::kCsrScatter, stream_);
            rt_moe_pack_csr_scatter_ab4_packed_kernel<<<kP16aCsrBlocks, 256, 0, stream_>>>(
                mbA1.moe_ag_buf, Ma1 * kTopK, 0,
                mbB1.moe_ag_buf, Mb1 * kTopK, Ma1,
                mbA2.moe_ag_buf, Ma2 * kTopK, M1,
                mbB2.moe_ag_buf, Mb2 * kTopK, M1 + Ma2,
                ds41::prefill_p21b::kMoeAgRowBytes, ds41::prefill_p21b::kMoeAgEidsOffset,
                ds41::prefill_p21b::kMoeAgRwOffset,
                d_csr_blk_a1, d_csr_blk_b1, d_csr_blk_a2, d_csr_blk_b2,
                d_expert_rows_, d_pair_rw_, d_pair_slot_);
            if (!check_cuda(cudaGetLastError(), "p32k csr scatter ab4", err_out)) return false;
            sg_scat.stop();

            if (grouped) {
                const wg::Csr csr{d_expert_offs_, d_active_exp_, d_num_active_, d_expert_rows_, d_pair_rw_, d_pair_slot_};
                if (!check_cuda(wg::launch_map(csr, p32k_group_, group_tab, R, stream_, wg::kMinSavedVisits), "p32k W2 group map", err_out)) {
                    return false;
                }
                if (pp_prof.active() && h_p32k_group_saved_ &&
                    !check_cuda(cudaMemcpyAsync(h_p32k_group_saved_ + L, group_tab.saved, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_),
                                "p32k W2 group count", err_out)) {
                    return false;
                }
            }
            const int32_t* const w13_rows = grouped ? group_tab.row13 : d_expert_rows_;
            const float* const   w13_rw   = grouped ? group_tab.rw : d_pair_rw_;

            const ds41::paired_32k::AgSplit4 ag4{
                {mbA1.moe_ag_buf, mbB1.moe_ag_buf, mbA2.moe_ag_buf, mbB2.moe_ag_buf},
                {Ma1, M1, M1 + Ma2},
                kPpMoeAgRowBytes};
            PpScope sg_w13(pp_prof, L, PpStage::kW1W3, stream_);
            if (pp_prof.active()) {
                auto& g = pp_prof.gates();
                ++g.p24d_layers;
                ++g.p24d_scan_layers;
                g.p24d_sized_layers += sized_32k;
                g.p24d_stack_layers += lw.experts.w1w3_stack_valid;
                g.w1w3_pipe_layers += pipe_32k;
            }
            const cudaError_t w1w3_err = pipe_32k ? p24d::launch_prefill_moe_w1w3_pipe(
                ag4, w13_rows, w13_rw, d_expert_offs_, d_active_exp_,
                d_p16a_work_items_, d_p16a_num_work_, p16a_work_cap_,
                lw.experts.d_w1_ptrs, lw.experts.d_w3_ptrs,
                lw.experts.d_s1_ptrs, lw.experts.d_s1_offs, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                lw.experts.d_w1_pipe_tmaps, lw.experts.d_w3_pipe_tmaps,
                d_moe_act_fp8_, d_moe_act_sc_, I_rank, sm_count_, stream_)
            : p24d::launch_prefill_moe_w1w3_p24d_4way(
                ag4, w13_rows, w13_rw, d_expert_offs_, d_active_exp_,
                d_num_active_, d_p16a_work_items_, d_p16a_num_work_, p16a_work_cap_, M_pair,
                lw.experts.d_w1_tmaps, lw.experts.d_s1_ptrs, lw.experts.d_s1_offs,
                lw.experts.d_w3_tmaps, lw.experts.d_s3_ptrs, lw.experts.d_s3_offs,
                lw.experts.w1_stack_tmap, lw.experts.w3_stack_tmap, lw.experts.w1w3_stack_valid,
                d_moe_act_fp8_, d_moe_act_sc_, H, I_rank, stream_,
                -2, /*work_ready=*/true, sized_32k, prime_tma, p43a_32k);
            if (!check_cuda(w1w3_err, "p32k joint w1w3 4way", err_out)) return false;
            ++paired_32k_diag_.joint_w1w3_passes;
        }

        // What W2 reads: with groups set s of all experts begins at bounds[s * experts].
        const int32_t* const w2_rows = grouped ? group_tab.row2 : d_expert_rows_;
        const uint8_t* const w2_slot = grouped ? group_tab.slot : d_pair_slot_;
        const std::array<const int32_t*, 5> w2_starts = grouped
            ? std::array<const int32_t*, 5>{group_tab.bounds, group_tab.bounds + kNumRoutedExperts, group_tab.bounds + 2 * kNumRoutedExperts,
                                            group_tab.bounds + 3 * kNumRoutedExperts, group_tab.bounds + 4 * kNumRoutedExperts}
            : std::array<const int32_t*, 5>{d_expert_offs_, d_p32k_expert_b1_, d_p32k_expert_a2_, d_p32k_expert_b2_, d_expert_offs_ + 1};
        // Rows of the shared expert behind W1/W3, of both chunks.
        std::array<const uint8_t*, 2> sh_fp8_of{d_shared_act_fp8_, d_p32k_shared_act_fp8_}, sh_sc_of{d_shared_act_sc_, d_p32k_shared_act_sc_};
        if (grouped && run_shared) {
            uint8_t* const to_sc = group_sh_fp8 + static_cast<size_t>(M_pair) * I_sh;
            if (!check_cuda(wg::launch_shared_rows(p32k_group_, group_tab, sh_fp8_of[0], sh_sc_of[0], group_sh_fp8, to_sc, I_sh, stream_,
                                                   sh_fp8_of[1], sh_sc_of[1], M1), "p32k W2 group shared rows", err_out)) {
                return false;
            }
            sh_fp8_of = {group_sh_fp8, group_sh_fp8 + static_cast<size_t>(M1) * I_sh};
            sh_sc_of  = {to_sc, to_sc + static_cast<size_t>(M1) * (I_sh / 32)};
        }

        // ---- STAGE 3: Production Stock Split W2 Per Chunk (Chunk 0, then Chunk 1) ----
        // Dual-MB W2 (`run_p24a`) is unsafe inside Paired-32K; always use production Split W2 here.
        // Restores full production Split W2 overlap: per-half StreamL2PolicyGuard, hoisted
        // shared_w2(A1), early TX credit reservation, and deferred A-reduction drain into B0!
        const bool h16_use_discard = env_prefill_opt_enabled() && env_prefill_discard_l2();
        const bool band_sh_inline = run_shared && ((I_sh & 31) == 0) &&
                                    ((ds41::dense_one::bits(lw.shared_w2.weight) & 15u) == 0u);

        struct PendingH16DmrDrain {
            bool active = false;
            bool lag1_pending = false;
            float* d_local_q_last = nullptr;
            uint16_t* dst_bf16 = nullptr;
            size_t q_el = 0u;
            int bcols = 0;
            int col_base = 0;
            cudaEvent_t ev_w2_rs = nullptr;
            int mb4 = -1;
        };
        auto drain_h16_pending = [&](PendingH16DmrDrain& pd) -> bool {
            if (!pd.active) return true;
            PpScope sg_cw2(pp_prof, L, PpStage::kCommW2Rs, comm_stream_, pd.mb4);
            if (pd.lag1_pending && !wait_reduce(pd.mb4, pd.d_local_q_last - pd.q_el, pd.dst_bf16,
                                                pd.q_el, pd.bcols, pd.col_base - pd.bcols, 1ull, -1)) {
                if (comm_.poison_ring) comm_.poison_ring();
                if (err_out) *err_out = "p32k Direct-MR deferred lag1 failed";
                return false;
            }
            if (!wait_reduce(pd.mb4, pd.d_local_q_last, pd.dst_bf16, pd.q_el, pd.bcols, pd.col_base, 0ull, -1)) {
                if (comm_.poison_ring) comm_.poison_ring();
                if (err_out) *err_out = "p32k Direct-MR wait_reduce(drain) failed";
                return false;
            }
            if (!check_cuda(cudaEventRecord(pd.ev_w2_rs, comm_stream_), "p32k dmr w2_rs done", err_out)) {
                if (comm_.poison_ring) comm_.poison_ring();
                return false;
            }
            pd.active = false;
            pd.lag1_pending = false;
            return true;
        };

        // Part A (`DS41_PREFILL_28B_UNBLOCKED_C1`): Eliminate the 20 per-layer C0->C1 Mode-2 RoCE drains
        // using immutable cluster-agreed chunk transport plans + disjoint quarter-packed local-Q slices
        // inside d_sub_out_ (0 extra VRAM!).
        const auto p32k_lq_layout = ds41::paired_32k::plan_disjoint_local_q_layout(
            Ma1, Mb1, Ma2, Mb2, cfg_.max_batch_tokens, W);
        const bool c0_dmr_ok = ds41::paired_32k::chunk_dmr_eligible(
            c0_transport_plan.wire_a.valid, c0_transport_plan.wire_b.valid);
        const bool c1_dmr_ok = ds41::paired_32k::chunk_dmr_eligible(
            c1_transport_plan.wire_a.valid, c1_transport_plan.wire_b.valid);
        const bool p32k_disjoint_lq = ds41::paired_32k::can_use_disjoint_local_q(
            paired_32k_unblocked_c1_, p32k_lq_layout.valid, c0_dmr_ok, c1_dmr_ok);
        const int c0_dec_bands = c0_transport_plan.use_decoupled_tx
            ? (c0_transport_plan.wire_a.num_bands + c0_transport_plan.wire_b.num_bands) : 0;
        const int c1_dec_bands = c1_transport_plan.use_decoupled_tx
            ? (c1_transport_plan.wire_a.num_bands + c1_transport_plan.wire_b.num_bands) : 0;
        const bool pair_unblocked_decoupled =
            paired_32k_unblocked_c1_ && p32k_disjoint_lq &&
            c0_transport_plan.use_decoupled_tx && c1_transport_plan.use_decoupled_tx;
        const bool c0_coupled_can_defer =
            (c0_transport_plan.wire_b.num_bands >= 2) &&
            (c0_transport_plan.wire_b.q_elems * sizeof(float) > comm_.w2_direct_mr_pairwise_min_bytes);
        const bool pair_unblocked_coupled =
            paired_32k_unblocked_c1_ && p32k_disjoint_lq &&
            !c0_transport_plan.use_decoupled_tx && !c1_transport_plan.use_decoupled_tx &&
            c0_coupled_can_defer;
        if (pair_unblocked_decoupled || pair_unblocked_coupled) {
            ++paired_32k_diag_.unblocked_c1_layers;
            if (pp_prof.active()) ++pp_prof.gates().unblocked_c1_layers;
        }
        int pair_decoupled_global_bd = 0;
        PendingH16DmrDrain pending_c0_drain{};

        auto run_chunk_w2 = [&](int chunk_idx, const PairedMbView& mbA, const PairedMbView& mbB,
                                int M_c, int Ma, int Mb,
                                const int32_t* c_starts, const int32_t* c_mids, const int32_t* c_ends,
                                int tok_sub,
                                const uint8_t* sh_act_fp8, const uint8_t* sh_act_sc,
                                bool sh_a_precomputed,
                                const ds41::prefill_dual_mb::Plan& /*unused_reuse*/) -> bool {
            // Consume the immutable cluster-agreed per-chunk transport plan computed during
            // the step vote (zero live env re-reading or local recomputation).
            const ds41::paired_32k::Paired32kChunkTransportPlan& cplan =
                (chunk_idx == 0) ? c0_transport_plan : c1_transport_plan;
            const bool resw2 = cplan.resw2;
            auto launch_resw2 = [&](int blocks, prefill_p42a::Band band, prefill_p42a::Output out,
                                    const int32_t* starts, const int32_t* ends, int token_base) {
                const prefill_p42a::Inputs in{
                    d_moe_act_fp8_, d_moe_act_sc_, w2_rows, w2_slot,
                    starts, ends, d_active_exp_, token_base,
                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs};
                return check_cuda(prefill_p42a::launch(in, out, band, blocks, stream_), "p32k resident W2", err_out);
            };

            auto set_w2_diag = [&](ds41::paired_32k::W2Variant v) {
                if (chunk_idx == 0) paired_32k_diag_.last_w2_variant_c0 = v;
                else                paired_32k_diag_.last_w2_variant_c1 = v;
            };

            const auto& wire_a = cplan.wire_a;
            const auto& wire_b = cplan.wire_b;
            const int p32k_decoupled_mode = cplan.decoupled_mode;
            const uint32_t p32k_ring_slots = cplan.ring_slots;
            const bool chunk_use_decoupled_tx = cplan.use_decoupled_tx;
            const bool chunk_decoupled_late_rx = chunk_use_decoupled_tx && (p32k_decoupled_mode >= 2);
            const int chunk_decoupled_total_bands = chunk_use_decoupled_tx
                ? (wire_a.num_bands + wire_b.num_bands) : 0;
            const int active_dec_total_bands = pair_unblocked_decoupled
                ? (c0_dec_bands + c1_dec_bands)
                : chunk_decoupled_total_bands;
            if (chunk_idx == 1 && !pair_unblocked_decoupled &&
                (c0_transport_plan.use_decoupled_tx || chunk_use_decoupled_tx)) {
                // Drain C0 whenever Part A is OFF OR C0/C1 took mixed coupled vs decoupled modes!
                if (pending_c0_drain.active && !drain_h16_pending(pending_c0_drain)) return false;
                PpScope sg_w(pp_prof, L, PpStage::kW2WaitPrevRs, stream_, mbA.mb4);
                if (!check_cuda(cudaStreamWaitEvent(stream_, mbA1.ev_w2_rs, 0), "p32k c1 wait A1 dec w2_rs", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(stream_, mbB1.ev_w2_rs, 0), "p32k c1 wait B1 dec w2_rs", err_out)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    return false;
                }
            }
            int chunk_decoupled_global_bd = 0;
            int* dec_global_bd_ptr = chunk_use_decoupled_tx
                ? (pair_unblocked_decoupled ? &pair_decoupled_global_bd : &chunk_decoupled_global_bd)
                : nullptr;

            auto run_half = [&](const PairedMbView& mb, const int32_t* h_starts, const int32_t* h_ends,
                                int h_tok_sub, int sh_tok_off, bool sh_precomputed,
                                float* local_q_base,
                                const ds41::prefill_p16b::W2DirectMrBandPlan& dmr_plan,
                                PendingH16DmrDrain* prev_drain,
                                PendingH16DmrDrain* defer_out,
                                int* decoupled_global_bd) -> bool {
                PpScope sg_tiles(pp_prof, L, PpStage::kW2Tiles, stream_, mb.mb4);
                rt_moe_build_tiles_seq_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
                    h_starts, d_num_active_, 128, 4096,
                    d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, d_moe_work_ctr_, h_ends);
                if (!check_cuda(cudaGetLastError(), "p32k build tiles seq", err_out)) {
                    if (comm_.poison_ring) comm_.poison_ring();
                    return false;
                }
                sg_tiles.stop();
                const uint8_t* sh_fp8 = sh_act_fp8 + static_cast<size_t>(sh_tok_off) * I_sh;
                const uint8_t* sh_sc  = sh_act_sc  + static_cast<size_t>(sh_tok_off) * (I_sh / 32);
                const bool half_sh_inline = band_sh_inline && !sh_precomputed;
                if (!w2_width_ok(I_rank, dmr_plan.valid && !resw2 && ds41::prefill_p24a::env_w2_p24a_enabled())) return false;

                if (dmr_plan.valid) {
                    const int dmr_bands  = dmr_plan.num_bands;
                    const int dmr_tpb    = dmr_plan.tiles_per_band;
                    const int dmr_bcols  = dmr_plan.band_cols;
                    const int dmr_sub_nt = dmr_plan.sub_nt;
                    const int dmr_q_rows = dmr_plan.q_rows;
                    const size_t dmr_q_el = dmr_plan.q_elems;
                    const int dmr_sm_res = ds41::prefill_p16b::env_w2_overlap_sm_reserve(true);
                    const int dmr_ovl_sm = std::max(1, sm_count - dmr_sm_res);
                    const bool h16_discard = ds41::prefill_p16b::env_w2_band_discard_l2();
                    const auto* ring_ds = static_cast<const ds41::comm::GpuRingDevState*>(comm_.w2_direct_mr_ring_ds);
                    const float* sh_ptr = nullptr;
                    if (run_shared && sh_precomputed) {
                        sh_ptr = d_shared_out_;
                    } else if (run_shared && !half_sh_inline) {
                        PpScope sg_sh(pp_prof, L, PpStage::kW2Shared, stream_, mb.mb4);
                        if (!check_cuda(launch_linear_fp8_prequant(sh_fp8, sh_sc, lw.shared_w2, d_shared_out_, false,
                                                                   mb.m, H, I_sh, 0, 0, stream_),
                                        "p32k dmr shared_w2", err_out)) {
                            return false;
                        }
                        sh_ptr = d_shared_out_;
                    }
                    const bool dmr_lag1 = (dmr_bands >= 2) &&
                        (dmr_q_el * sizeof(float) > comm_.w2_direct_mr_pairwise_min_bytes);
                    const bool had_prev_drain = (prev_drain != nullptr && prev_drain->active);
                    const bool use_decoupled_tx =
                        chunk_use_decoupled_tx && (decoupled_global_bd != nullptr) && !had_prev_drain;
                    const bool use_p24a = !resw2 && ds41::prefill_p24a::env_w2_p24a_enabled() &&
                        !ds41::prefill_moe_tma::can_use_moe_tma_w2(
                            mb.m, H, I_rank, 128, lw.experts.tma_w2_valid,
                            ds41::prefill_moe_tma::env_moe_tma_w2_mode(),
                            reinterpret_cast<uintptr_t>(d_moe_act_fp8_));
                    const bool use_p24a_fused_sh = ds41::prefill_p24a::can_use_w2_p24a_fused_shared(
                        use_p24a, ds41::prefill_p24a::env_w2_p24a_fused_shared(),
                        run_shared, half_sh_inline, (sh_ptr != nullptr), 0,
                        mb.m, H, I_sh, lw.shared_w2.rows, lw.shared_w2.cols,
                        reinterpret_cast<uintptr_t>(sh_fp8), reinterpret_cast<uintptr_t>(sh_sc),
                        ds41::dense_one::bits(lw.shared_w2.weight),
                        reinterpret_cast<uintptr_t>(lw.shared_w2.scale), I_rank);
                    const bool use_p24a_early_res = ds41::prefill_p24a::can_use_p24a_early_reserve(
                        ds41::prefill_p24a::env_w2_p24a_enabled(),
                        ds41::prefill_p24a::env_w2_p24a_early_reserve(),
                        static_cast<bool>(comm_.w2_direct_mr_reserve_tx_ahead), dmr_bands);
                    const size_t p24a_acc_bytes =
                        static_cast<size_t>(mb.m) * static_cast<size_t>(std::min(dmr_tpb, dmr_sub_nt)) * 256u * sizeof(float);
                    const auto p24a_l2 = (use_p24a || resw2)
                        ? ds41::prefill_p24a::plan_p24a_l2_pin(
                              p24a_acc_bytes, l2_persist_cur_bytes_, l2_policy_max_win_bytes_,
                              ds41::prefill_p24a::env_w2_p24a_l2pin_mb())
                        : ds41::prefill_p24a::P24aL2PinPlan{};

                    set_w2_diag(resw2 ? ds41::paired_32k::W2Variant::kResW2
                                      : (use_p24a ? ds41::paired_32k::W2Variant::kSplitP24aDmr
                                                  : ds41::paired_32k::W2Variant::kSplitP16bDmr));
                    if (pp_prof.active()) {
                        auto& g = pp_prof.gates();
                        g.w2_dmr_used    = true;
                        g.w2_dmr_bands   = dmr_bands;
                        g.w2_dmr_sub_nt  = dmr_sub_nt;
                        g.w2_dmr_sm_res  = dmr_sm_res;
                        g.w2_dmr_discard = h16_discard;
                        if (mb.mb4 == 3) {
                            g.resw2_layers      += resw2;
                            g.p24a_layers       += use_p24a;
                            g.p24a_fused_layers += use_p24a_fused_sh;
                        }
                    }
                    if (!use_decoupled_tx) {
                        // Reserve band 0 BEFORE draining previous half's final reduction(s) so B0 compute
                        // starts immediately on the free 3rd slot while A's final reduction(s) drain!
                        {
                            PpScope sg_cw2(pp_prof, L, PpStage::kCommW2Rs, comm_stream_, mb.mb4);
                            if (!comm_.w2_direct_mr_reserve_tx(
                                    0u, dmr_q_el, dmr_plan.pad_zero_start_elem, dmr_plan.pad_zero_count,
                                    local_q_base, comm_stream_, dmr_plan.pad_rank_mask) ||
                                !check_cuda(cudaEventRecord(sp_w2_tx_ev_[0], comm_stream_), "p32k tx_ev[0]", err_out)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                return false;
                            }
                        }
                        if (had_prev_drain) {
                            if (!drain_h16_pending(*prev_drain)) return false;
                        }
                        if (use_p24a_early_res) {
                            PpScope sg_cw2(pp_prof, L, PpStage::kCommW2Rs, comm_stream_, mb.mb4);
                            float* d_local_q_1 = local_q_base + dmr_q_el;
                            if (!comm_.w2_direct_mr_reserve_tx_ahead(
                                    1u, dmr_q_el, dmr_plan.pad_zero_start_elem, dmr_plan.pad_zero_count,
                                    d_local_q_1, comm_stream_, dmr_plan.pad_rank_mask, 2ull) ||
                                !check_cuda(cudaEventRecord(sp_w2_tx_ev_[1], comm_stream_), "p32k tx_ev[1] ahead", err_out)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                return false;
                            }
                        }
                    }
                    int ctr_idx = 0;
                    {
                    StreamL2PolicyGuard p24a_l2_guard(
                        stream_,
                        p24a_l2.active ? static_cast<void*>(d_moe_out_band_) : nullptr,
                        p24a_l2.win_bytes, p24a_l2.pin_bytes, l2_policy_max_win_bytes_);
                    for (int bd = 0; bd < dmr_bands; ++bd) {
                        const int gbd = use_decoupled_tx ? ((*decoupled_global_bd)++) : bd;
                        const uint32_t bslot = use_decoupled_tx
                            ? (static_cast<uint32_t>(gbd) % p32k_ring_slots)
                            : static_cast<uint32_t>(bd);
                        const bool fuse_band = use_decoupled_tx
                            ? use_p24a_fused_sh
                            : (use_p24a_fused_sh && !p39e::stage_before_credit(
                                  p39e_tx_stage, bd, had_prev_drain, dmr_lag1, use_p24a_early_res));
                        const int band_sm = use_decoupled_tx
                            ? ((gbd == 0) ? sm_count : dmr_ovl_sm)
                            : ((bd == 0 && !had_prev_drain) ? sm_count : dmr_ovl_sm);
                        float* d_local_q_b = local_q_base + static_cast<size_t>(bd) * dmr_q_el;
                        const int nt_begin = bd * dmr_tpb;
                        const int nt_end   = nt_begin + dmr_tpb;
                        const uint32_t desc_idx = use_decoupled_tx ? 0u : static_cast<uint32_t>(bd);
                        for (int nt0 = nt_begin; nt0 < nt_end; nt0 += dmr_sub_nt) {
                            const int cur_nt = std::min(dmr_sub_nt, nt_end - nt0);
                            if (half_sh_inline && !fuse_band) {
                                PpScope sg_sh(pp_prof, L, PpStage::kW2Shared, stream_, mb.mb4);
                                if (!launch_shared_w2_band(lw, sh_fp8, sh_sc, d_moe_out_band_,
                                                           mb.m, cur_nt * 256, nt0 * 256, cur_nt * 256)) {
                                    return false;
                                }
                            }
                            if (nt0 == nt_begin) {
                                if (use_decoupled_tx) {
                                    if (!chunk_decoupled_late_rx && gbd >= static_cast<int>(p32k_ring_slots)) {
                                        PpScope sg_rx(pp_prof, L, PpStage::kW2WaitTxN, stream_, mb.mb4);
                                        if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[bslot], 0),
                                                        "p32k wait rx_reuse_ev", err_out)) {
                                            if (comm_.poison_ring) comm_.poison_ring();
                                            return false;
                                        }
                                        ++paired_32k_diag_.decoupled_early_rx_waits;
                                    }
                                    PpScope sg_crd(pp_prof, L, PpStage::kW2WaitCredit, stream_, mb.mb4);
                                    if (!comm_.w2_direct_mr_reserve_tx(
                                            0u, dmr_q_el, dmr_plan.pad_zero_start_elem,
                                            dmr_plan.pad_zero_count, d_local_q_b, stream_,
                                            dmr_plan.pad_rank_mask)) {
                                        if (comm_.poison_ring) comm_.poison_ring();
                                        if (err_out && err_out->empty()) *err_out = "p32k Decoupled reserve_tx failed";
                                        return false;
                                    }
                                } else {
                                    PpScope sg_txw(pp_prof, L, bd == 0 ? PpStage::kW2WaitTx0 : PpStage::kW2WaitTxN,
                                                   stream_, mb.mb4);
                                    if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[bd], 0), "p32k wait tx_ev", err_out)) {
                                        if (comm_.poison_ring) comm_.poison_ring();
                                        return false;
                                    }
                                }
                            }
                            PpScope sg_rw2(pp_prof, L, PpStage::kW2Routed, stream_, mb.mb4);
                            uint32_t* ctr_ptr = d_moe_work_ctr_ + (ctr_idx++);
                            if (resw2) {
                                if (!launch_resw2(band_sm,
                                        {nt0, cur_nt, dmr_bcols, bd * dmr_bcols, half_sh_inline, h16_discard},
                                        {sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                         ring_ds, bd, dmr_q_rows}, h_starts, h_ends, h_tok_sub)) {
                                    if (comm_.poison_ring) comm_.poison_ring();
                                    return false;
                                }
                            } else if (use_p24a) {
                                if (pp_prof.active()) pp_prof.gates().w2_one_fence_bands += w2_one_fence && !fresh_w2;
                                auto launch_fence = [&](auto discard, auto fused, auto fresh, auto one_fence, auto inter_w) {
                                    rt_prefill_moe_w2_p24a_kernel<decltype(discard)::value, decltype(fused)::value,
                                                                 false, false, P24aRawTx, decltype(fresh)::value,
                                                                 decltype(one_fence)::value, false, decltype(inter_w)::value>
                                        <<<band_sm, 512, 65536, stream_>>>(
                                            d_moe_act_fp8_, d_moe_act_sc_, w2_rows, w2_slot,
                                            h_starts, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                            lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                            sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                            H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, half_sh_inline && !fused, cur_nt,
                                            ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, h_ends, h_tok_sub, mb.m, -1, 0,
                                            sh_fp8, sh_sc, lw.shared_w2.weight, lw.shared_w2.scale, mb.m, 0,
                                            ds41::p37b::reuse_w2_weights());
                                };
                                auto launch = [&](auto discard, auto fused, auto fresh, auto inter_w) {
                                    if constexpr (!decltype(fresh)::value) {
                                        if (w2_one_fence) return launch_fence(discard, fused, fresh, std::true_type{}, inter_w);
                                    }
                                    launch_fence(discard, fused, fresh, std::false_type{}, inter_w);
                                };
                                ds41::prefill_p24a::dispatch_p24a_band(h16_discard, fuse_band, fresh_w2, I_rank, launch);
                            } else if (h16_discard) {
                                rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<band_sm, 512, 65536, stream_>>>(
                                    d_moe_act_fp8_, d_moe_act_sc_, w2_rows, w2_slot,
                                    h_starts, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                    H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, half_sh_inline, cur_nt,
                                    ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, h_ends, h_tok_sub, mb.m);
                            } else {
                                rt_prefill_moe_w2_p16b_kernel<128, false, true, false><<<band_sm, 512, 65536, stream_>>>(
                                    d_moe_act_fp8_, d_moe_act_sc_, w2_rows, w2_slot,
                                    h_starts, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                                    sh_ptr, d_moe_out_band_, d_moe_ticket_, d_local_q_b, ctr_ptr,
                                    H, nt0, cur_nt, dmr_bcols, bd * dmr_bcols, half_sh_inline, cur_nt,
                                    ring_ds, desc_idx, dmr_q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, h_ends, h_tok_sub, mb.m);
                            }
                        }
                        // Verify W2 producer launch succeeded before publishing ANY TX doorbell.
                        if (!check_cuda(cudaGetLastError(), "p32k W2 producer launch", err_out)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            return false;
                        }
                        if (use_decoupled_tx) {
                            if (chunk_decoupled_late_rx && gbd >= static_cast<int>(p32k_ring_slots)) {
                                PpScope sg_lrx(pp_prof, L, PpStage::kW2WaitTxN, stream_, mb.mb4);
                                if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[bslot], 0),
                                                "p32k wait late rx_reuse_ev", err_out)) {
                                    if (comm_.poison_ring) comm_.poison_ring();
                                    return false;
                                }
                                ++paired_32k_diag_.decoupled_late_rx_waits;
                            }
                            if (gbd + 1 == active_dec_total_bands &&
                                active_dec_total_bands >= static_cast<int>(p32k_ring_slots)) {
                                PpScope sg_tail(pp_prof, L, PpStage::kW2WaitTxN, stream_, mb.mb4);
                                const uint32_t next_bslot = (bslot + 1u) % p32k_ring_slots;
                                if (!check_cuda(cudaStreamWaitEvent(stream_, sp_w2_tx_ev_[next_bslot], 0),
                                                "p32k wait tail rx_reuse_ev", err_out)) {
                                    if (comm_.poison_ring) comm_.poison_ring();
                                    return false;
                                }
                            }
                            ++comm_seq_;
                            {
                                PpScope sg_sig(pp_prof, L, PpStage::kW2Signal, stream_, mb.mb4);
                                if (!comm_.w2_direct_mr_signal_tx_decoupled(dmr_q_el, stream_, 0u, bslot)) {
                                    if (comm_.poison_ring) comm_.poison_ring();
                                    if (err_out) *err_out = "p32k Decoupled signal_tx failed";
                                    return false;
                                }
                            }
                            if (chunk_idx == 0) ++paired_32k_diag_.decoupled_tx_bands_c0;
                            else                ++paired_32k_diag_.decoupled_tx_bands_c1;
                            if (!check_cuda(cudaEventRecord(sp_w2_ev_[bslot], stream_), "p32k dec w2_ev", err_out) ||
                                !check_cuda(cudaStreamWaitEvent(comm_stream_, sp_w2_ev_[bslot], 0), "p32k comm wait dec w2_ev", err_out)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                return false;
                            }
                            PpScope sg_cw2(pp_prof, L, PpStage::kCommW2Rs, comm_stream_, mb.mb4);
                            if (!wait_reduce(mb.mb4, d_local_q_b, reinterpret_cast<uint16_t*>(mb.ffn_sub_out_bf16),
                                             dmr_q_el, dmr_bcols, bd * dmr_bcols, 0ull, static_cast<int>(bslot))) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                if (err_out) *err_out = "p32k Decoupled wait_reduce_band failed";
                                return false;
                            }
                            if (!check_cuda(cudaEventRecord(sp_w2_tx_ev_[bslot], comm_stream_), "p32k dec rx_reuse_ev", err_out)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                return false;
                            }
                            continue;
                        }
                        if (!check_cuda(cudaEventRecord(sp_w2_ev_[bd], stream_), "p32k w2_ev", err_out) ||
                            !check_cuda(cudaStreamWaitEvent(comm_stream_, sp_w2_ev_[bd], 0), "p32k comm wait w2_ev", err_out)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            return false;
                        }
                        ++comm_seq_;
                        PpScope sg_cw2(pp_prof, L, PpStage::kCommW2Rs, comm_stream_, mb.mb4);
                        if (!comm_.w2_direct_mr_signal_tx(dmr_q_el, comm_stream_, desc_idx)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            return false;
                        }
                        if (use_p24a_early_res) {
                            if (bd + 2 < dmr_bands) {
                                float* d_local_q_ahead = local_q_base + static_cast<size_t>(bd + 2) * dmr_q_el;
                                if (!comm_.w2_direct_mr_reserve_tx_ahead(
                                        static_cast<uint32_t>(bd + 2), dmr_q_el,
                                        dmr_plan.pad_zero_start_elem, dmr_plan.pad_zero_count,
                                        d_local_q_ahead, comm_stream_, dmr_plan.pad_rank_mask, 2ull) ||
                                    !check_cuda(cudaEventRecord(sp_w2_tx_ev_[bd + 2], comm_stream_), "p32k tx_ev ahead", err_out)) {
                                    if (comm_.poison_ring) comm_.poison_ring();
                                    return false;
                                }
                            }
                        } else if (bd + 1 < dmr_bands) {
                            float* d_local_q_next = local_q_base + static_cast<size_t>(bd + 1) * dmr_q_el;
                            if (!comm_.w2_direct_mr_reserve_tx(
                                    static_cast<uint32_t>(bd + 1), dmr_q_el,
                                    dmr_plan.pad_zero_start_elem, dmr_plan.pad_zero_count,
                                    d_local_q_next, comm_stream_, dmr_plan.pad_rank_mask) ||
                                !check_cuda(cudaEventRecord(sp_w2_tx_ev_[bd + 1], comm_stream_), "p32k tx_ev", err_out)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                return false;
                            }
                        }
                        if (!dmr_lag1) {
                            if (!wait_reduce(mb.mb4, d_local_q_b, reinterpret_cast<uint16_t*>(mb.ffn_sub_out_bf16),
                                             dmr_q_el, dmr_bcols, bd * dmr_bcols, 0ull, -1)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                return false;
                            }
                        } else if (defer_out && bd + 1 == dmr_bands &&
                                   env_flag_with_alias("DS41_PP_B0_OVERLAP", nullptr, p39e_overlap)) {
                            defer_out->lag1_pending = true;
                        } else if (bd > 0) {
                            float* d_local_q_prev = local_q_base + static_cast<size_t>(bd - 1) * dmr_q_el;
                            if (!wait_reduce(mb.mb4, d_local_q_prev, reinterpret_cast<uint16_t*>(mb.ffn_sub_out_bf16),
                                             dmr_q_el, dmr_bcols, (bd - 1) * dmr_bcols, 1ull, -1)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                return false;
                            }
                        }
                    }
                    }
                    if (use_decoupled_tx) {
                        if (!check_cuda(cudaEventRecord(mb.ev_w2_rs, comm_stream_), "p32k dec w2_rs done", err_out)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            return false;
                        }
                        return true;
                    }
                    if (dmr_lag1) {
                        const int last_bd = dmr_bands - 1;
                        float* d_local_q_last = local_q_base + static_cast<size_t>(last_bd) * dmr_q_el;
                        uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(mb.ffn_sub_out_bf16);
                        if (defer_out != nullptr) {
                            defer_out->active         = true;
                            defer_out->d_local_q_last = d_local_q_last;
                            defer_out->dst_bf16       = dst_bf16;
                            defer_out->q_el           = dmr_q_el;
                            defer_out->bcols          = dmr_bcols;
                            defer_out->col_base       = last_bd * dmr_bcols;
                            defer_out->ev_w2_rs       = mb.ev_w2_rs;
                            defer_out->mb4            = mb.mb4;
                        } else {
                            PpScope sg_cw2(pp_prof, L, PpStage::kCommW2Rs, comm_stream_, mb.mb4);
                            if (!wait_reduce(mb.mb4, d_local_q_last, dst_bf16, dmr_q_el, dmr_bcols, last_bd * dmr_bcols, 0ull, -1)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                return false;
                            }
                            if (!check_cuda(cudaEventRecord(mb.ev_w2_rs, comm_stream_), "p32k dmr w2_rs done", err_out)) {
                                if (comm_.poison_ring) comm_.poison_ring();
                                return false;
                            }
                        }
                    } else {
                        if (!check_cuda(cudaEventRecord(mb.ev_w2_rs, comm_stream_), "p32k dmr w2_rs done", err_out)) {
                            if (comm_.poison_ring) comm_.poison_ring();
                            return false;
                        }
                    }
                    return true;
                }
                if (prev_drain != nullptr && prev_drain->active) {
                    if (!drain_h16_pending(*prev_drain)) return false;
                }

                // Non-Direct-MR staged RS fallback (ensure all prior RS reading d_sub_out_ finished on stream_)
                set_w2_diag(ds41::paired_32k::W2Variant::kStagedRs);
                if (pp_prof.active()) ++pp_prof.gates().fallback_w2_calls;
                PpScope sg_prs(pp_prof, L, PpStage::kW2WaitPrevRs, stream_, mb.mb4);
                if (chunk_idx > 0) {
                    if (!check_cuda(cudaStreamWaitEvent(stream_, mbA1.ev_w2_rs, 0), "p32k wait A1 rs", err_out) ||
                        !check_cuda(cudaStreamWaitEvent(stream_, mbB1.ev_w2_rs, 0), "p32k wait B1 rs", err_out)) {
                        return false;
                    }
                }
                if (mb.idx == 1) {
                    if (!check_cuda(cudaStreamWaitEvent(stream_, mbA.ev_w2_rs, 0), "p32k wait A rs", err_out)) {
                        return false;
                    }
                }
                sg_prs.stop();
                const float* sh_ptr = nullptr;
                if (run_shared && sh_precomputed) {
                    sh_ptr = d_shared_out_;
                } else if (run_shared) {
                    PpScope sg_sh(pp_prof, L, PpStage::kW2Shared, stream_, mb.mb4);
                    if (!check_cuda(launch_linear_fp8_prequant(sh_fp8, sh_sc, lw.shared_w2, d_shared_out_, false,
                                                               mb.m, H, I_sh, 0, 0, stream_),
                                    "p32k staged shared_w2", err_out)) {
                        return false;
                    }
                    sh_ptr = d_shared_out_;
                }
                PpScope sg_st(pp_prof, L, PpStage::kW2Staged, stream_, mb.mb4);
                const int step = ds41::prefill_p16b::w2_accumulator_tiles(mb.m);
                int ctr_idx = 0;
                for (int nt0 = 0; nt0 < H / 256; nt0 += step) {
                    const int cur_nt = std::min(step, H / 256 - nt0);
                    rt_prefill_moe_w2_p16b_kernel<128, false, false, false><<<sm_count, 512, 65536, stream_>>>(
                        d_moe_act_fp8_, d_moe_act_sc_, w2_rows, w2_slot,
                        h_starts, d_active_exp_, d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_,
                        lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_s2_offs,
                        sh_ptr, d_moe_out_band_, d_moe_ticket_, mb.sub_out_f32, d_moe_work_ctr_ + (ctr_idx++),
                        H, nt0, cur_nt, H, 0, false, cur_nt,
                        nullptr, 0u, 0, 0, 0, 0, 0u, 0u, nullptr, nullptr, h_ends, h_tok_sub, mb.m);
                }
                if (!check_cuda(cudaGetLastError(), "p32k staged W2 producer launch", err_out)) {
                    return false;
                }
                if (mb.m_pad > mb.m) {
                    if (!check_cuda(cudaMemsetAsync(
                            mb.sub_out_f32 + static_cast<size_t>(mb.m) * H, 0,
                            static_cast<size_t>(mb.m_pad - mb.m) * H * sizeof(float), stream_),
                            "p32k staged w2 pad memset", err_out)) {
                        return false;
                    }
                }
                sg_st.stop();
                if (!check_cuda(cudaEventRecord(mb.ev_ready, stream_), "p32k staged w2 ready", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(comm_stream_, mb.ev_ready, 0), "p32k staged w2 wait", err_out)) {
                    return false;
                }
                PpScope sg_rs(pp_prof, L, PpStage::kCommW2Rs, comm_stream_, mb.mb4);
                if (!run_sp_reducescatter_f32_to_bf16(
                        mb.sub_out_f32, mb.ffn_sub_out_bf16,
                        static_cast<size_t>(mb.m_pad) * H, comm_stream_, err_out)) {
                    return false;
                }
                return check_cuda(cudaEventRecord(mb.ev_w2_rs, comm_stream_), "p32k staged w2_rs done", err_out);
            };

            const size_t a_lq_row_off = (chunk_idx == 0) ? p32k_lq_layout.a1_row_off : p32k_lq_layout.a2_row_off;
            const size_t b_lq_row_off = (chunk_idx == 0) ? p32k_lq_layout.b1_row_off : p32k_lq_layout.b2_row_off;
            float* a_local_q = p32k_disjoint_lq ? (d_sub_out_ + a_lq_row_off * H) : mbA.sub_out_f32;
            float* b_local_q = p32k_disjoint_lq ? (d_sub_out_ + b_lq_row_off * H) : mbB.sub_out_f32;

            PendingH16DmrDrain pending_a_drain{};
            PendingH16DmrDrain* prev_a_drain = (chunk_idx == 1 && pair_unblocked_coupled) ? &pending_c0_drain : nullptr;
            PendingH16DmrDrain* defer_b_out  = (chunk_idx == 0 && pair_unblocked_coupled) ? &pending_c0_drain : nullptr;
            if (!run_half(mbA, c_starts, c_mids, tok_sub, 0, sh_a_precomputed, a_local_q, wire_a,
                          prev_a_drain,
                          chunk_use_decoupled_tx ? nullptr : &pending_a_drain,
                          dec_global_bd_ptr)) {
                return false;
            }
            if (!run_half(mbB, c_mids, c_ends, tok_sub + Ma, Ma, false, b_local_q, wire_b,
                          chunk_use_decoupled_tx ? nullptr : &pending_a_drain, defer_b_out,
                          dec_global_bd_ptr)) {
                return false;
            }
            if (pending_a_drain.active && !drain_h16_pending(pending_a_drain)) return false;
            return true;
        };

        if (!run_chunk_w2(0, mbA1, mbB1, M1, Ma1, Mb1,
                          w2_starts[0], w2_starts[1], w2_starts[2], 0,
                          sh_fp8_of[0], sh_sc_of[0], h16_sh_a1_precomputed, reuse1)) {
            return false;
        }
        if (!run_chunk_w2(1, mbA2, mbB2, M2, Ma2, Mb2,
                          w2_starts[2], w2_starts[3], w2_starts[4], M1,
                          sh_fp8_of[1], sh_sc_of[1], false, reuse2)) {
            return false;
        }
        if (pending_c0_drain.active && !drain_h16_pending(pending_c0_drain)) return false;
        if (h16_use_discard) {
            PpScope sg_dis(pp_prof, L, PpStage::kDiscard, stream_);
            ds41::prefill_p15o::launch_p15o_discard_dead_moe_buffers(
                nullptr, 0u, nullptr, 0u, d_moe_act_fp8_,
                static_cast<size_t>(M_pair) * static_cast<size_t>(kTopK) * static_cast<size_t>(I_rank), stream_);
        }

        if (is_last) {
            for (const PairedMbView* mb : all_mbs) {
                {
                    PpScope sg_w(pp_prof, L, PpStage::kWaitPrevW2, stream_, mb->mb4);
                    if (!check_cuda(cudaStreamWaitEvent(stream_, rows_ready(*mb), 0), "p32k fin wait w2_rs", err_out)) {
                        if (comm_.poison_ring) comm_.poison_ring();
                        return false;
                    }
                }
                if (mb->m_sp <= 0) continue;
                PpScope sg_fin(pp_prof, L, PpStage::kFinalPost, stream_, mb->mb4);
                if (glp_fold_at_exit) {
                    if (!glp_post_fold_skip_h4b(*mb, L)) return false;
                } else {
                    rt_mhc_post_update_skip_h4b_kernel<<<dim3((H / 8 + 255) / 256, mb->m_sp), 256, 0, stream_>>>(
                        mb->h4_a, mb->sub_out_bf16, mb->post, mb->comb,
                        mb->ffn_sub_out_bf16, mb->ffn_post, mb->ffn_comb, mb->m_sp, H, 0, mb->m_sp_stride);
                }
            }
        }
        if (!check_cuda(cudaGetLastError(), "forward_prefill_pingpong_paired_32k_layer", err_out)) return false;
    }

    if (pp_prof.active()) pp_prof.finalize_and_report(stream_, comm_stream_);
    if (pp_prof.active() && grouped && h_p32k_group_saved_ && cudaStreamSynchronize(stream_) == cudaSuccess) {
        std::string s;
        for (int L = start_layer; L < end_layer; ++L) s += " " + std::to_string(h_p32k_group_saved_[L]);
        std::fprintf(stderr, "[ds41_tp4] rank=%d W2 groups of a 32K pair, visits saved per layer from L%d (grouped from %d):%s\n",
                     R, start_layer, wg::kMinSavedVisits, s.c_str());
    }

    last_prefill_diag_.pp_mode      = static_cast<int>(ds41::pingpong::PingPongMode::kHybrid16kW1W3);
    last_prefill_diag_.use_skip_h4b = 1;
    last_prefill_diag_.ma           = Ma2;
    last_prefill_diag_.mb           = Mb2;
    last_prefill_diag_.pad_rows     = sp_pad(Mb2) - Mb2;
    return true;
}
