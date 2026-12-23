// src/runtime/33_verify.cuh — Distributed exact speculative block verification
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/33_verify.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// Pass 8C: Distributed Exact Token/Block Verification (Sun et al. 2024)
//   ZERO full-vocab AllGather across TP4!
//
// Stage B W3 Additions (100% Native Lossless 0-ULP, BINV=1, TVD=0):
//   - Pre-L0 Dead Verification Row Commit Clamp (`rt_verify_clamp_dead_rows_kernel`):
//       Stamps `sampled[r] = 0xFFFFFFFFu` on every pruned tail row so no pruned row can
//       EVER be committed or alter any earlier live row's distribution.
//       Credits: Christopher Owen (`spark-ds41f` `adaptive_verification.py`, Apache-2.0)
//                & Robert Hattala (`spark-1000gbs-moe`, Apache-2.0).
//   - Decode-Graph Forced Suffix Replay (`rt_decode_suffix_replay_commit_last_kernel`):
//       Replays tiny 1..8-token uncached prefix suffixes through the fast captured decode
//       graph, emitting ONLY the final suffix row's exact target token (< 20 ms TTFT).
//       Credit: Robert Hattala (`TF_DS_DECODE_SUFFIX`, Apache-2.0).
// ============================================================================

inline constexpr uint32_t kVerifyDeadRowSentinel = 0xFFFFFFFFu;

__global__ void rt_verify_clamp_dead_rows_kernel(
    uint32_t* __restrict__ sampled_tokens,     // [M]
    const uint8_t* __restrict__ row_dead_mask, // [M] (0 = live, != 0 = pruned)
    int M
) {
    if (sampled_tokens == nullptr || row_dead_mask == nullptr) return;
    const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r < M && row_dead_mask[r] != 0u) {
        sampled_tokens[r] = kVerifyDeadRowSentinel;
    }
}

__global__ void rt_decode_suffix_replay_commit_last_kernel(
    const int32_t* __restrict__ sampled_tokens, // [suffix_len]
    int suffix_len,
    int32_t* __restrict__ out_first_token       // [1]
) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && sampled_tokens != nullptr &&
        out_first_token != nullptr && suffix_len > 0) {
        out_first_token[0] = sampled_tokens[suffix_len - 1];
    }
}

bool Ds41Tp4Runtime::ensure_block_verify_scratch(
    int need_draft_rows,
    int need_items,
    int V_local,
    std::string* err_out,
    int need_slots
) {
    // Resize each scratch group transactionally. Only the DSpark full
    // graph captures d_draft_logits_local_. Verifier-only buffers are used
    // outside both graph families and cannot invalidate a target replay.
    auto alloc_tmp_z = [&](auto** out_ptr, size_t bytes, const char* tag) -> bool {
        *out_ptr = nullptr;
        if (bytes == 0) return true;
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(out_ptr), bytes), tag, err_out)) {
            *out_ptr = nullptr;
            return false;
        }
        if (!check_cuda(cudaMemset(*out_ptr, 0, bytes), tag, err_out)) {
            cudaFree(*out_ptr);
            *out_ptr = nullptr;
            return false;
        }
        return true;
    };
    auto free_if = [](auto*& p) noexcept {
        if (p) { cudaFree(p); p = nullptr; }
    };

    if (need_draft_rows > 0 && (need_draft_rows > bv_draft_rows_cap_ || V_local != bv_draft_v_local_ || !d_draft_logits_local_)) {
        const int prealloc_min = std::min(std::max(cfg_.max_slots * kMaxSpecK, 32), 96);
        const int cap = std::max(need_draft_rows, std::max(bv_draft_rows_cap_, prealloc_min));
        const size_t bytes = static_cast<size_t>(cap) * static_cast<size_t>(V_local) * sizeof(float);
        float* n_draft_logits = nullptr;
        if (!alloc_tmp_z(&n_draft_logits, bytes, "d_draft_logits_local")) {
            (void)cudaGetLastError();
            return false;
        }
        if (stream_) (void)cudaStreamSynchronize(stream_);
        invalidate_dspark_full_graphs();
        free_if(d_draft_logits_local_);
        d_draft_logits_local_ = n_draft_logits;
        bv_draft_rows_cap_ = cap;
        bv_draft_v_local_ = V_local;
    }

    if (need_items > 0 && (need_items > bv_items_cap_ || !d_bv_t_row_)) {
        const int cap = std::max(need_items, std::max(bv_items_cap_, 192));
        int32_t* n_t_row = nullptr;
        int32_t* n_d_row = nullptr;
        int32_t* n_tok_ids = nullptr;
        uint8_t* n_sam_kind = nullptr;
        int32_t* n_sam_tok = nullptr;
        double*  n_sam_alpha = nullptr;
        double*  n_inv_tp = nullptr;
        double*  n_inv_tq = nullptr;
        int32_t* n_r2_t_row = nullptr;
        int32_t* n_r2_d_row = nullptr;
        uint8_t* n_r2_sam_kind = nullptr;
        int32_t* n_r2_sam_tok = nullptr;
        double*  n_r2_sam_alpha = nullptr;
        double*  n_r2_inv_tp = nullptr;
        double*  n_r2_inv_tq = nullptr;
        double*  n_log_w = nullptr;
        double*  n_logz_p = nullptr;
        double*  n_logz_q = nullptr;
        uint64_t* n_seeds = nullptr;
        uint64_t* n_pos = nullptr;
        ds41::bverify::ShardLogSumExpTok* n_lse_part = nullptr;
        ds41::bverify::ShardLogSumExpTok* n_lse_out = nullptr;
        ds41::bverify::ShardLogSumExpTok* n_all_lse = nullptr;
        ds41::bverify::ShardResidualCand* n_res_part = nullptr;
        ds41::bverify::ShardResidualCand* n_res_out = nullptr;
        ds41::bverify::ShardResidualCand* n_all_res = nullptr;
        uint32_t* n_r2_bonus_dom = nullptr;

        const bool ok_items =
            alloc_tmp_z(&n_t_row,        static_cast<size_t>(cap) * sizeof(int32_t),  "d_bv_t_row") &&
            alloc_tmp_z(&n_d_row,        static_cast<size_t>(cap) * sizeof(int32_t),  "d_bv_d_row") &&
            alloc_tmp_z(&n_tok_ids,      static_cast<size_t>(cap) * sizeof(int32_t),  "d_bv_tok_ids") &&
            alloc_tmp_z(&n_sam_kind,     static_cast<size_t>(cap) * sizeof(uint8_t),  "d_bv_sam_kind") &&
            alloc_tmp_z(&n_sam_tok,      static_cast<size_t>(cap) * sizeof(int32_t),  "d_bv_sam_tok") &&
            alloc_tmp_z(&n_sam_alpha,    static_cast<size_t>(cap) * sizeof(double),   "d_bv_sam_alpha") &&
            alloc_tmp_z(&n_inv_tp,       static_cast<size_t>(cap) * sizeof(double),   "d_bv_inv_tp") &&
            alloc_tmp_z(&n_inv_tq,       static_cast<size_t>(cap) * sizeof(double),   "d_bv_inv_tq") &&
            alloc_tmp_z(&n_r2_t_row,     static_cast<size_t>(cap) * sizeof(int32_t),  "d_bv_r2_t_row") &&
            alloc_tmp_z(&n_r2_d_row,     static_cast<size_t>(cap) * sizeof(int32_t),  "d_bv_r2_d_row") &&
            alloc_tmp_z(&n_r2_sam_kind,  static_cast<size_t>(cap) * sizeof(uint8_t),  "d_bv_r2_sam_kind") &&
            alloc_tmp_z(&n_r2_sam_tok,   static_cast<size_t>(cap) * sizeof(int32_t),  "d_bv_r2_sam_tok") &&
            alloc_tmp_z(&n_r2_sam_alpha, static_cast<size_t>(cap) * sizeof(double),   "d_bv_r2_sam_alpha") &&
            alloc_tmp_z(&n_r2_inv_tp,    static_cast<size_t>(cap) * sizeof(double),   "d_bv_r2_inv_tp") &&
            alloc_tmp_z(&n_r2_inv_tq,    static_cast<size_t>(cap) * sizeof(double),   "d_bv_r2_inv_tq") &&
            alloc_tmp_z(&n_log_w,        static_cast<size_t>(cap) * sizeof(double),   "d_bv_log_w") &&
            alloc_tmp_z(&n_logz_p,       static_cast<size_t>(cap) * sizeof(double),   "d_bv_logz_p") &&
            alloc_tmp_z(&n_logz_q,       static_cast<size_t>(cap) * sizeof(double),   "d_bv_logz_q") &&
            alloc_tmp_z(&n_seeds,        static_cast<size_t>(cap) * sizeof(uint64_t), "d_bv_seeds") &&
            alloc_tmp_z(&n_pos,          static_cast<size_t>(cap) * sizeof(uint64_t), "d_bv_pos") &&
            alloc_tmp_z(&n_lse_part,     static_cast<size_t>(cap) * ds41::bverify::kBvSplitParts * sizeof(ds41::bverify::ShardLogSumExpTok), "d_bv_lse_part") &&
            alloc_tmp_z(&n_lse_out,      static_cast<size_t>(cap) * sizeof(ds41::bverify::ShardLogSumExpTok), "d_bv_lse_out") &&
            alloc_tmp_z(&n_all_lse,      static_cast<size_t>(kWorldSize) * static_cast<size_t>(cap) * sizeof(ds41::bverify::ShardLogSumExpTok), "d_bv_all_lse") &&
            alloc_tmp_z(&n_res_part,     static_cast<size_t>(cap) * ds41::bverify::kBvSplitParts * sizeof(ds41::bverify::ShardResidualCand), "d_bv_res_part") &&
            alloc_tmp_z(&n_res_out,      static_cast<size_t>(cap) * sizeof(ds41::bverify::ShardResidualCand), "d_bv_res_out") &&
            alloc_tmp_z(&n_all_res,      static_cast<size_t>(kWorldSize) * static_cast<size_t>(cap) * sizeof(ds41::bverify::ShardResidualCand), "d_bv_all_res") &&
            alloc_tmp_z(&n_r2_bonus_dom, static_cast<size_t>(cap) * sizeof(uint32_t), "d_bv_r2_bonus_dom");
        if (!ok_items) {
            free_if(n_t_row); free_if(n_d_row); free_if(n_tok_ids);
            free_if(n_sam_kind); free_if(n_sam_tok); free_if(n_sam_alpha);
            free_if(n_inv_tp); free_if(n_inv_tq);
            free_if(n_r2_t_row); free_if(n_r2_d_row);
            free_if(n_r2_sam_kind); free_if(n_r2_sam_tok); free_if(n_r2_sam_alpha);
            free_if(n_r2_inv_tp); free_if(n_r2_inv_tq);
            free_if(n_log_w); free_if(n_logz_p); free_if(n_logz_q);
            free_if(n_seeds); free_if(n_pos);
            free_if(n_lse_part); free_if(n_lse_out); free_if(n_all_lse);
            free_if(n_res_part); free_if(n_res_out); free_if(n_all_res);
            free_if(n_r2_bonus_dom);
            (void)cudaGetLastError();
            return false;
        }
        if (stream_) (void)cudaStreamSynchronize(stream_);
        free_if(d_bv_t_row_);        d_bv_t_row_        = n_t_row;
        free_if(d_bv_d_row_);        d_bv_d_row_        = n_d_row;
        free_if(d_bv_tok_ids_);      d_bv_tok_ids_      = n_tok_ids;
        free_if(d_bv_sam_kind_);     d_bv_sam_kind_     = n_sam_kind;
        free_if(d_bv_sam_tok_);      d_bv_sam_tok_      = n_sam_tok;
        free_if(d_bv_sam_alpha_);    d_bv_sam_alpha_    = n_sam_alpha;
        free_if(d_bv_inv_tp_);       d_bv_inv_tp_       = n_inv_tp;
        free_if(d_bv_inv_tq_);       d_bv_inv_tq_       = n_inv_tq;
        free_if(d_bv_r2_t_row_);     d_bv_r2_t_row_     = n_r2_t_row;
        free_if(d_bv_r2_d_row_);     d_bv_r2_d_row_     = n_r2_d_row;
        free_if(d_bv_r2_sam_kind_);  d_bv_r2_sam_kind_  = n_r2_sam_kind;
        free_if(d_bv_r2_sam_tok_);   d_bv_r2_sam_tok_   = n_r2_sam_tok;
        free_if(d_bv_r2_sam_alpha_); d_bv_r2_sam_alpha_ = n_r2_sam_alpha;
        free_if(d_bv_r2_inv_tp_); d_bv_r2_inv_tp_ = n_r2_inv_tp;
        free_if(d_bv_r2_inv_tq_); d_bv_r2_inv_tq_ = n_r2_inv_tq;
        free_if(d_bv_log_w_);     d_bv_log_w_     = n_log_w;
        free_if(d_bv_logz_p_);    d_bv_logz_p_    = n_logz_p;
        free_if(d_bv_logz_q_);    d_bv_logz_q_    = n_logz_q;
        free_if(d_bv_seeds_);     d_bv_seeds_     = n_seeds;
        free_if(d_bv_pos_);       d_bv_pos_       = n_pos;
        free_if(d_bv_lse_part_);  d_bv_lse_part_  = n_lse_part;
        free_if(d_bv_lse_out_);   d_bv_lse_out_   = n_lse_out;
        free_if(d_bv_all_lse_);   d_bv_all_lse_   = n_all_lse;
        free_if(d_bv_res_part_);  d_bv_res_part_  = n_res_part;
        free_if(d_bv_res_out_);   d_bv_res_out_   = n_res_out;
        free_if(d_bv_all_res_);   d_bv_all_res_   = n_all_res;
        free_if(d_bv_r2_bonus_dom_); d_bv_r2_bonus_dom_ = n_r2_bonus_dom;
        bv_items_cap_ = cap;
    }

    // Pass 19D: Lazy 1-time allocation of tiny Sparse-Support OT-ForkVerify scratch (< 3 KB)
    if (need_items > 0 && (!d_bv_sparse_sup_ || !d_bv_sparse_part_ || !d_bv_sparse_dec_ || !h_bv_sparse_dec_)) {
        ds41::ot_fork::SparseForkSupport*        n_sp_sup  = nullptr;
        ds41::ot_fork::ShardSparseForkR2Payload* n_sp_part = nullptr;
        ds41::ot_fork::SparseOtForkDecision*     n_sp_dec  = nullptr;
        ds41::ot_fork::SparseOtForkDecision*     n_h_dec   = nullptr;
        bool ok_sp =
            alloc_tmp_z(&n_sp_sup,  sizeof(ds41::ot_fork::SparseForkSupport), "d_bv_sparse_sup") &&
            alloc_tmp_z(&n_sp_part, static_cast<size_t>(ds41::bverify::kBvSplitParts) * sizeof(ds41::ot_fork::ShardSparseForkR2Payload), "d_bv_sparse_part") &&
            alloc_tmp_z(&n_sp_dec,  sizeof(ds41::ot_fork::SparseOtForkDecision), "d_bv_sparse_dec");
        if (ok_sp) {
            if (!check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&n_h_dec),
                                          sizeof(ds41::ot_fork::SparseOtForkDecision),
                                          cudaHostAllocDefault),
                            "h_bv_sparse_dec", err_out)) {
                n_h_dec = nullptr;
                ok_sp = false;
            }
        }
        if (!ok_sp) {
            free_if(n_sp_sup); free_if(n_sp_part); free_if(n_sp_dec);
            if (n_h_dec) cudaFreeHost(n_h_dec);
            (void)cudaGetLastError();
            return false;
        }
        free_if(d_bv_sparse_sup_);  d_bv_sparse_sup_  = n_sp_sup;
        free_if(d_bv_sparse_part_); d_bv_sparse_part_ = n_sp_part;
        free_if(d_bv_sparse_dec_);  d_bv_sparse_dec_  = n_sp_dec;
        if (h_bv_sparse_dec_) cudaFreeHost(h_bv_sparse_dec_);
        h_bv_sparse_dec_ = n_h_dec;
    }

    if (need_slots > 0 && (need_slots > bv_slots_cap_ || !d_bv_r1_slots_ || !d_bv_slot_fork_item_idx_)) {
        const int scap = std::max(need_slots, std::max(bv_slots_cap_, std::max(cfg_.max_slots, 32)));
        uint64_t* n_slot_seeds = nullptr;
        uint64_t* n_slot_base_pos = nullptr;
        int32_t*  n_slot_k = nullptr;
        int32_t*  n_slot_draft_off = nullptr;
        int32_t*  n_slot_item_off = nullptr;
        int32_t*  n_slot_fork_idx = nullptr;
        ds41::bverify::DeviceBlockVerifyR1Slot* n_r1_slots = nullptr;
        ds41::bverify::DeviceBlockVerifyResult* n_results = nullptr;
        ds41::bverify::DeviceBlockVerifyResult* n_h_results = nullptr;

        bool ok_slots =
            alloc_tmp_z(&n_slot_seeds,     static_cast<size_t>(scap) * sizeof(uint64_t), "d_bv_slot_seeds") &&
            alloc_tmp_z(&n_slot_base_pos,  static_cast<size_t>(scap) * sizeof(uint64_t), "d_bv_slot_base_pos") &&
            alloc_tmp_z(&n_slot_k,         static_cast<size_t>(scap) * sizeof(int32_t),  "d_bv_slot_k") &&
            alloc_tmp_z(&n_slot_draft_off, static_cast<size_t>(scap) * sizeof(int32_t),  "d_bv_slot_draft_off") &&
            alloc_tmp_z(&n_slot_item_off,  static_cast<size_t>(scap) * sizeof(int32_t),  "d_bv_slot_item_off") &&
            alloc_tmp_z(&n_slot_fork_idx,  static_cast<size_t>(scap) * sizeof(int32_t),  "d_bv_slot_fork_item_idx") &&
            alloc_tmp_z(&n_r1_slots,       static_cast<size_t>(scap) * sizeof(ds41::bverify::DeviceBlockVerifyR1Slot), "d_bv_r1_slots") &&
            alloc_tmp_z(&n_results,        static_cast<size_t>(scap) * sizeof(ds41::bverify::DeviceBlockVerifyResult), "d_bv_results");
        if (ok_slots) {
            if (!check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&n_h_results),
                                          static_cast<size_t>(scap) * sizeof(ds41::bverify::DeviceBlockVerifyResult),
                                          cudaHostAllocDefault),
                            "h_bv_results", err_out)) {
                n_h_results = nullptr;
                ok_slots = false;
            }
        }
        if (!ok_slots) {
            free_if(n_slot_seeds); free_if(n_slot_base_pos); free_if(n_slot_k);
            free_if(n_slot_draft_off); free_if(n_slot_item_off); free_if(n_slot_fork_idx);
            free_if(n_r1_slots); free_if(n_results);
            if (n_h_results) cudaFreeHost(n_h_results);
            (void)cudaGetLastError();
            return false;
        }
        if (stream_) (void)cudaStreamSynchronize(stream_);
        free_if(d_bv_slot_seeds_);         d_bv_slot_seeds_         = n_slot_seeds;
        free_if(d_bv_slot_base_pos_);      d_bv_slot_base_pos_      = n_slot_base_pos;
        free_if(d_bv_slot_k_);             d_bv_slot_k_             = n_slot_k;
        free_if(d_bv_slot_draft_off_);     d_bv_slot_draft_off_     = n_slot_draft_off;
        free_if(d_bv_slot_item_off_);      d_bv_slot_item_off_      = n_slot_item_off;
        free_if(d_bv_slot_fork_item_idx_); d_bv_slot_fork_item_idx_ = n_slot_fork_idx;
        free_if(d_bv_r1_slots_);           d_bv_r1_slots_           = n_r1_slots;
        free_if(d_bv_results_);            d_bv_results_            = n_results;
        if (h_bv_results_) { cudaFreeHost(h_bv_results_); }
        h_bv_results_ = n_h_results;
        bv_slots_cap_ = scap;
    }

    return true;
}

bool Ds41Tp4Runtime::set_proposal_scales(
    float base_scale,
    float mk_scale,
    bool dynamic_device,
    std::string* err_out
) {
    proposal_scales_dynamic_ = dynamic_device;
    proposal_base_scale_     = base_scale;
    proposal_mk_scale_       = mk_scale;
    if (!dynamic_device || d_proposal_scales_ == nullptr) {
        return true;
    }
    ds41::spec_fork::DeviceProposalScales pod{};
    pod.base_scale = base_scale;
    pod.mk_scale   = mk_scale;
    const uint64_t packed = ds41::spec_fork::pack_scales_u64(pod);
    if (!proposal_scales_staged_once_ || packed != proposal_scales_staged_u64_) {
        if (!check_cuda(cudaMemcpyAsync(d_proposal_scales_, &pod, sizeof(pod),
                                        cudaMemcpyHostToDevice, stream_),
                        "H2D proposal_scales", err_out)) {
            return false;
        }
        proposal_scales_staged_u64_  = packed;
        proposal_scales_staged_once_ = true;
    }
    return true;
}

bool Ds41Tp4Runtime::ensure_p19c_draft_scratch(
    int need_slots,
    int need_draft_rows,
    int V_local,
    bool need_bm_snap,
    std::string* err_out
) {
    auto alloc_tmp_z = [&](auto** ptr, size_t bytes, const char* tag) -> bool {
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(ptr), bytes), tag, err_out)) return false;
        if (!check_cuda(cudaMemset(*ptr, 0, bytes), tag, err_out)) {
            (void)cudaFree(*ptr);
            *ptr = nullptr;
            return false;
        }
        return true;
    };
    auto free_if = [](auto*& p) {
        if (p) { (void)cudaFree(p); p = nullptr; }
    };

    bool any_realloc = false;
    if (need_slots > 0 && (need_slots > p19c_slots_cap_ || !d_p19c_tables_)) {
        const int scap = std::max(need_slots, std::max(p19c_slots_cap_, std::max(cfg_.max_slots, 16)));
        const int rk   = scap * kMaxSpecK;
        ds41::propcal_p19c::DevicePropCalTable5x4* n_tbl  = nullptr;
        ds41::propcal_p19c::DeviceSlotSuffixTable* n_stbl = nullptr;
        int32_t* n_ctx = nullptr; int32_t* n_clen = nullptr;
        int32_t* n_stok = nullptr; float* n_sphat = nullptr; int32_t* n_sord = nullptr;
        ds41::propcal_p19c::ShardEntropyStats* n_el = nullptr;
        ds41::propcal_p19c::ShardEntropyStats* n_ea = nullptr;
        uint8_t* n_hb = nullptr; float* n_cb = nullptr; float* n_cm = nullptr;
        ds41::propcal_p19c::DsparkP19cStepOut* n_so = nullptr;
        ds41::propcal_p19c::DsparkP19cStepOut* n_hso = nullptr;
        uint8_t* n_hhb = nullptr;

        bool ok =
            alloc_tmp_z(&n_tbl,  static_cast<size_t>(scap) * sizeof(ds41::propcal_p19c::DevicePropCalTable5x4), "d_p19c_tables") &&
            alloc_tmp_z(&n_stbl, static_cast<size_t>(scap) * sizeof(ds41::propcal_p19c::DeviceSlotSuffixTable), "d_p19c_suffix_tbls") &&
            alloc_tmp_z(&n_ctx,  static_cast<size_t>(scap * ds41::propcal_p19c::kSuffixCtxLen) * sizeof(int32_t), "d_p19c_ctx") &&
            alloc_tmp_z(&n_clen, static_cast<size_t>(scap) * sizeof(int32_t), "d_p19c_ctx_len") &&
            alloc_tmp_z(&n_stok, static_cast<size_t>(scap) * sizeof(int32_t), "d_p19c_sam_tok") &&
            alloc_tmp_z(&n_sphat,static_cast<size_t>(scap) * sizeof(float),   "d_p19c_sam_phat") &&
            alloc_tmp_z(&n_sord, static_cast<size_t>(scap) * sizeof(int32_t), "d_p19c_sam_order") &&
            alloc_tmp_z(&n_el,   static_cast<size_t>(rk) * sizeof(ds41::propcal_p19c::ShardEntropyStats), "d_p19c_ent_local") &&
            alloc_tmp_z(&n_ea,   static_cast<size_t>(kWorldSize * rk) * sizeof(ds41::propcal_p19c::ShardEntropyStats), "d_p19c_ent_all") &&
            alloc_tmp_z(&n_hb,   static_cast<size_t>(rk) * sizeof(uint8_t), "d_p19c_h_buckets") &&
            alloc_tmp_z(&n_cb,   static_cast<size_t>(rk) * sizeof(float),   "d_p19c_row_cB") &&
            alloc_tmp_z(&n_cm,   static_cast<size_t>(rk) * sizeof(float),   "d_p19c_row_cM") &&
            alloc_tmp_z(&n_so,   static_cast<size_t>(rk) * sizeof(ds41::propcal_p19c::DsparkP19cStepOut), "d_p19c_step_out");
        if (ok) {
            ok = check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&n_hso),
                                          static_cast<size_t>(rk) * sizeof(ds41::propcal_p19c::DsparkP19cStepOut),
                                          cudaHostAllocDefault), "h_p19c_step_out", err_out) &&
                 check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&n_hhb),
                                          static_cast<size_t>(rk) * sizeof(uint8_t),
                                          cudaHostAllocDefault), "h_p19c_h_buckets", err_out);
        }
        if (!ok) {
            free_if(n_tbl); free_if(n_stbl); free_if(n_ctx); free_if(n_clen);
            free_if(n_stok); free_if(n_sphat); free_if(n_sord);
            free_if(n_el); free_if(n_ea); free_if(n_hb); free_if(n_cb); free_if(n_cm); free_if(n_so);
            if (n_hso) cudaFreeHost(n_hso);
            if (n_hhb) cudaFreeHost(n_hhb);
            return false;
        }
        if (stream_) (void)cudaStreamSynchronize(stream_);
        free_if(d_p19c_tables_);      d_p19c_tables_      = n_tbl;
        free_if(d_p19c_suffix_tbls_); d_p19c_suffix_tbls_ = n_stbl;
        free_if(d_p19c_ctx_);         d_p19c_ctx_         = n_ctx;
        free_if(d_p19c_ctx_len_);     d_p19c_ctx_len_     = n_clen;
        free_if(d_p19c_sam_tok_);     d_p19c_sam_tok_     = n_stok;
        free_if(d_p19c_sam_phat_);    d_p19c_sam_phat_    = n_sphat;
        free_if(d_p19c_sam_order_);   d_p19c_sam_order_   = n_sord;
        free_if(d_p19c_ent_local_);   d_p19c_ent_local_   = n_el;
        free_if(d_p19c_ent_all_);     d_p19c_ent_all_     = n_ea;
        free_if(d_p19c_h_buckets_);   d_p19c_h_buckets_   = n_hb;
        free_if(d_p19c_row_cB_);      d_p19c_row_cB_      = n_cb;
        free_if(d_p19c_row_cM_);      d_p19c_row_cM_      = n_cm;
        free_if(d_p19c_step_out_);    d_p19c_step_out_    = n_so;
        if (h_p19c_step_out_)  cudaFreeHost(h_p19c_step_out_);
        if (h_p19c_h_buckets_) cudaFreeHost(h_p19c_h_buckets_);
        h_p19c_step_out_  = n_hso;
        h_p19c_h_buckets_ = n_hhb;
        p19c_slots_cap_   = scap;
        any_realloc = true;
    }

    if (need_bm_snap && need_draft_rows > 0 && V_local > 0 &&
        (need_draft_rows > p19c_bm_rows_cap_ || V_local != p19c_bm_v_local_ || !d_p19c_base_b_)) {
        const int rcap = std::max(need_draft_rows, std::max(p19c_bm_rows_cap_, 64));
        const size_t bytes = static_cast<size_t>(rcap) * static_cast<size_t>(V_local) * sizeof(__nv_bfloat16);
        __nv_bfloat16* n_b = nullptr;
        __nv_bfloat16* n_m = nullptr;
        if (!alloc_tmp_z(&n_b, bytes, "d_p19c_base_b") ||
            !alloc_tmp_z(&n_m, bytes, "d_p19c_mk_m")) {
            free_if(n_b); free_if(n_m);
            return false;
        }
        if (stream_) (void)cudaStreamSynchronize(stream_);
        free_if(d_p19c_base_b_); d_p19c_base_b_ = n_b;
        free_if(d_p19c_mk_m_);   d_p19c_mk_m_   = n_m;
        p19c_bm_rows_cap_ = rcap;
        p19c_bm_v_local_  = V_local;
        any_realloc = true;
    }

    if (any_realloc) {
        invalidate_dspark_full_graphs();
    }
    return true;
}

bool Ds41Tp4Runtime::ensure_p19c_r2_scratch(int need_items, std::string* err_out) {
    if (need_items <= 0 || (need_items <= p19c_r2_items_cap_ && d_p19c_r2_piggy_out_)) {
        return true;
    }
    auto alloc_tmp_z = [&](auto** ptr, size_t bytes, const char* tag) -> bool {
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(ptr), bytes), tag, err_out)) return false;
        if (!check_cuda(cudaMemset(*ptr, 0, bytes), tag, err_out)) {
            (void)cudaFree(*ptr);
            *ptr = nullptr;
            return false;
        }
        return true;
    };
    auto free_if = [](auto*& p) {
        if (p) { (void)cudaFree(p); p = nullptr; }
    };
    const int cap = std::max(need_items, std::max(p19c_r2_items_cap_, 128));
    ds41::propcal_p19c::PropCalMomentsShard* n_mp = nullptr;
    double* n_pp = nullptr;
    ds41::propcal_p19c::R2PiggybackPacket* n_po = nullptr;
    ds41::propcal_p19c::R2PiggybackPacket* n_pa = nullptr;
    ds41::propcal_p19c::PropCalMomentsShard* n_mm = nullptr;
    double* n_mps = nullptr;
    ds41::propcal_p19c::PropCalMomentsShard* n_hmm = nullptr;
    double* n_hmps = nullptr;

    bool ok =
        alloc_tmp_z(&n_mp,  static_cast<size_t>(cap) * ds41::bverify::kBvSplitParts * sizeof(ds41::propcal_p19c::PropCalMomentsShard), "d_p19c_mom_part") &&
        alloc_tmp_z(&n_pp,  static_cast<size_t>(cap) * ds41::bverify::kBvSplitParts * sizeof(double), "d_p19c_psam_part") &&
        alloc_tmp_z(&n_po,  static_cast<size_t>(cap) * sizeof(ds41::propcal_p19c::R2PiggybackPacket), "d_p19c_r2_piggy_out") &&
        alloc_tmp_z(&n_pa,  static_cast<size_t>(kWorldSize * cap) * sizeof(ds41::propcal_p19c::R2PiggybackPacket), "d_p19c_r2_piggy_all") &&
        alloc_tmp_z(&n_mm,  static_cast<size_t>(cap) * sizeof(ds41::propcal_p19c::PropCalMomentsShard), "d_p19c_merged_mom") &&
        alloc_tmp_z(&n_mps, static_cast<size_t>(cap) * sizeof(double), "d_p19c_merged_psam");
    if (ok) {
        ok = check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&n_hmm),
                                      static_cast<size_t>(cap) * sizeof(ds41::propcal_p19c::PropCalMomentsShard),
                                      cudaHostAllocDefault), "h_p19c_merged_mom", err_out) &&
             check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&n_hmps),
                                      static_cast<size_t>(cap) * sizeof(double),
                                      cudaHostAllocDefault), "h_p19c_merged_psam", err_out);
    }
    if (!ok) {
        free_if(n_mp); free_if(n_pp); free_if(n_po); free_if(n_pa); free_if(n_mm); free_if(n_mps);
        if (n_hmm)  cudaFreeHost(n_hmm);
        if (n_hmps) cudaFreeHost(n_hmps);
        return false;
    }
    if (stream_) (void)cudaStreamSynchronize(stream_);
    free_if(d_p19c_mom_part_);     d_p19c_mom_part_     = n_mp;
    free_if(d_p19c_psam_part_);    d_p19c_psam_part_    = n_pp;
    free_if(d_p19c_r2_piggy_out_); d_p19c_r2_piggy_out_ = n_po;
    free_if(d_p19c_r2_piggy_all_); d_p19c_r2_piggy_all_ = n_pa;
    free_if(d_p19c_merged_mom_);   d_p19c_merged_mom_   = n_mm;
    free_if(d_p19c_merged_psam_);  d_p19c_merged_psam_  = n_mps;
    if (h_p19c_merged_mom_)  cudaFreeHost(h_p19c_merged_mom_);
    if (h_p19c_merged_psam_) cudaFreeHost(h_p19c_merged_psam_);
    h_p19c_merged_mom_  = n_hmm;
    h_p19c_merged_psam_ = n_hmps;
    p19c_r2_items_cap_  = cap;
    return true;
}

bool Ds41Tp4Runtime::set_p19c_draft_state(
    const ds41::propcal_p19c::DevicePropCalTable5x4* tables,
    const ds41::propcal_p19c::DeviceSlotSuffixTable* suffix_tables,
    int B,
    bool enable_5x4,
    bool enable_online_moments,
    bool enable_qmix_all_depths,
    std::string* err_out
) {
    p19c_5x4_active_      = enable_5x4 && (tables != nullptr) && (B > 0);
    p19c_online_moments_  = p19c_5x4_active_ && enable_online_moments;
    p19c_qmix_all_depths_ = enable_qmix_all_depths && (suffix_tables != nullptr) && (B > 0);
    if (!p19c_5x4_active_ && !p19c_qmix_all_depths_) {
        return true;
    }
    if (!ensure_p19c_draft_scratch(B, 0, 0, false, err_out)) {
        p19c_5x4_active_ = false;
        p19c_online_moments_ = false;
        p19c_qmix_all_depths_ = false;
        return false;
    }
    if (p19c_5x4_active_) {
        if (!check_cuda(cudaMemcpyAsync(d_p19c_tables_, tables,
                                        static_cast<size_t>(B) * sizeof(ds41::propcal_p19c::DevicePropCalTable5x4),
                                        cudaMemcpyHostToDevice, stream_),
                        "H2D p19c tables", err_out)) {
            return false;
        }
    }
    if (p19c_qmix_all_depths_) {
        if (!check_cuda(cudaMemcpyAsync(d_p19c_suffix_tbls_, suffix_tables,
                                        static_cast<size_t>(B) * sizeof(ds41::propcal_p19c::DeviceSlotSuffixTable),
                                        cudaMemcpyHostToDevice, stream_),
                        "H2D p19c suffix_tbls", err_out)) {
            return false;
        }
    }
    return true;
}

bool Ds41Tp4Runtime::ensure_p25b_draft_scratch(int need_slots, std::string* err_out) {
    if (need_slots <= 0) return true;
    if (need_slots <= p25b_slots_cap_ &&
        d_p25b_oco_inv_tau_ && d_p25b_eff_cB_ && d_p25b_eff_cM_ &&
        d_p25b_sp_tbls_ && d_p25b_sp_ctx_ && d_p25b_sp_ctx_len_ && d_p25b_hfd_slot_ids_) {
        return true;
    }
    const int scap = std::max(need_slots, std::max(p25b_slots_cap_, std::max(cfg_.max_slots, 16)));
    auto free_if = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    float* n_it = nullptr;
    float* n_cb = nullptr;
    float* n_cm = nullptr;
    ds41::p25b::DeviceSamSoftPriorTable* n_sp = nullptr;
    int32_t* n_ctx = nullptr;
    int32_t* n_clen = nullptr;
    int32_t* n_hsid = nullptr;
    const bool ok =
        (cudaMalloc(&n_it,   static_cast<size_t>(scap) * sizeof(float)) == cudaSuccess) &&
        (cudaMalloc(&n_cb,   static_cast<size_t>(scap) * sizeof(float)) == cudaSuccess) &&
        (cudaMalloc(&n_cm,   static_cast<size_t>(scap) * sizeof(float)) == cudaSuccess) &&
        (cudaMalloc(&n_sp,   static_cast<size_t>(scap) * sizeof(ds41::p25b::DeviceSamSoftPriorTable)) == cudaSuccess) &&
        (cudaMalloc(&n_ctx,  static_cast<size_t>(scap) * static_cast<size_t>(ds41::p25b::kSoftPriorCtxLen) * sizeof(int32_t)) == cudaSuccess) &&
        (cudaMalloc(&n_clen, static_cast<size_t>(scap) * sizeof(int32_t)) == cudaSuccess) &&
        (cudaMalloc(&n_hsid, static_cast<size_t>(scap) * sizeof(int32_t)) == cudaSuccess);
    if (!ok) {
        free_if(n_it); free_if(n_cb); free_if(n_cm); free_if(n_sp);
        free_if(n_ctx); free_if(n_clen); free_if(n_hsid);
        if (err_out) *err_out = "cudaMalloc failed for Pass 25B draft scratch";
        return false;
    }
    free_if(d_p25b_oco_inv_tau_); d_p25b_oco_inv_tau_ = n_it;
    free_if(d_p25b_eff_cB_);      d_p25b_eff_cB_      = n_cb;
    free_if(d_p25b_eff_cM_);      d_p25b_eff_cM_      = n_cm;
    free_if(d_p25b_sp_tbls_);     d_p25b_sp_tbls_     = n_sp;
    free_if(d_p25b_sp_ctx_);      d_p25b_sp_ctx_      = n_ctx;
    free_if(d_p25b_sp_ctx_len_);  d_p25b_sp_ctx_len_  = n_clen;
    free_if(d_p25b_hfd_slot_ids_);d_p25b_hfd_slot_ids_= n_hsid;
    p25b_slots_cap_ = scap;
    return true;
}

bool Ds41Tp4Runtime::set_p25b_draft_state(
    const float* oco_inv_tau,
    const ds41::p25b::DeviceSamSoftPriorTable* sp_tables,
    const int32_t* hfd_masked_slot_ids,
    int B,
    bool enable_oco_scales,
    bool enable_sam_soft_prior,
    bool enable_hfd_gate,
    bool hfd_any_allowed,
    bool hfd_all_allowed,
    std::string* err_out
) {
    p25b_oco_scale_active_ = enable_oco_scales && (oco_inv_tau != nullptr) && (B > 0);
    p25b_sp_active_        = enable_sam_soft_prior && (sp_tables != nullptr) && (B > 0);
    p25b_hfd_gate_active_  = enable_hfd_gate && (B > 0);
    p25b_hfd_any_allowed_  = p25b_hfd_gate_active_ ? hfd_any_allowed : true;
    p25b_hfd_all_allowed_  = p25b_hfd_gate_active_ ? hfd_all_allowed : true;
    const bool need_hfd_mask_h2d =
        p25b_hfd_gate_active_ && p25b_hfd_any_allowed_ && !p25b_hfd_all_allowed_ &&
        (hfd_masked_slot_ids != nullptr);
    if (!p25b_oco_scale_active_ && !p25b_sp_active_ && !need_hfd_mask_h2d) {
        return true;
    }
    if (!ensure_p25b_draft_scratch(B, err_out)) {
        p25b_oco_scale_active_ = false;
        p25b_sp_active_        = false;
        return false;
    }
    if (p25b_oco_scale_active_) {
        if (!check_cuda(cudaMemcpyAsync(d_p25b_oco_inv_tau_, oco_inv_tau,
                                        static_cast<size_t>(B) * sizeof(float),
                                        cudaMemcpyHostToDevice, stream_),
                        "H2D p25b oco_inv_tau", err_out)) {
            return false;
        }
    }
    if (p25b_sp_active_) {
        if (!check_cuda(cudaMemcpyAsync(d_p25b_sp_tbls_, sp_tables,
                                        static_cast<size_t>(B) * sizeof(ds41::p25b::DeviceSamSoftPriorTable),
                                        cudaMemcpyHostToDevice, stream_),
                        "H2D p25b sp_tbls", err_out)) {
            return false;
        }
    }
    if (need_hfd_mask_h2d) {
        if (!check_cuda(cudaMemcpyAsync(d_p25b_hfd_slot_ids_, hfd_masked_slot_ids,
                                        static_cast<size_t>(B) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_),
                        "H2D p25b hfd_slot_ids", err_out)) {
            return false;
        }
    }
    return true;
}

bool Ds41Tp4Runtime::get_last_p19c_step_out(
    int B,
    int K,
    ds41::propcal_p19c::DsparkP19cStepOut* out_steps
) const noexcept {
    if (!p19c_last_step_valid_ || !h_p19c_step_out_ || !out_steps ||
        B != p19c_last_B_ || K != p19c_last_K_ || B <= 0 || K <= 0) {
        return false;
    }
    // Convert depth-major `[K, B]` in h_p19c_step_out_ -> slot-major `[B, K]`
    for (int j = 0; j < K; ++j) {
        for (int bi = 0; bi < B; ++bi) {
            out_steps[static_cast<size_t>(bi) * static_cast<size_t>(K) + static_cast<size_t>(j)] =
                h_p19c_step_out_[j * B + bi];
        }
    }
    return true;
}

bool Ds41Tp4Runtime::get_last_draft_top8_fork(
    int K,
    int32_t* out_primary_tok,
    int32_t* out_sibling_tok,
    double* out_p1,
    double* out_p2,
    bool* out_is_gumbel_posterior,
    int32_t* out_sibling2_tok,
    double* out_p3
) const noexcept {
    if (!last_draft_top8_valid_ || K <= 0 || K > last_draft_top8_K_ || K > kMaxSpecK ||
        !out_primary_tok || !out_sibling_tok || !out_p1 || !out_p2) {
        return false;
    }
    for (int j = 0; j < K; ++j) {
        out_primary_tok[j] = last_draft_top8_prim_[j];
        out_sibling_tok[j] = last_draft_top8_alt_[j];
        out_p1[j]          = last_draft_top8_p1_[j];
        out_p2[j]          = last_draft_top8_p2_[j];
        if (out_sibling2_tok) out_sibling2_tok[j] = last_draft_top8_alt2_[j];
        if (out_p3)           out_p3[j]           = last_draft_top8_p3_[j];
    }
    if (out_is_gumbel_posterior) {
        *out_is_gumbel_posterior = last_draft_top8_is_pi_;
    }
    return true;
}

bool Ds41Tp4Runtime::get_last_draft_top16_pi1(
    int b,
    int K,
    float* out_pi1,
    bool* out_is_gumbel_pi
) const noexcept {
    if (!last_draft_top8_valid_ || b < 0 || b >= last_draft_top8_B_ ||
        K <= 0 || K > last_draft_top8_K_ || !out_pi1) {
        return false;
    }
    const size_t base = static_cast<size_t>(b) * static_cast<size_t>(last_draft_top8_K_);
    if (base + static_cast<size_t>(K) > last_draft_top16_pi1_.size()) {
        return false;
    }
    for (int j = 0; j < K; ++j) {
        out_pi1[j] = last_draft_top16_pi1_[base + static_cast<size_t>(j)];
    }
    if (out_is_gumbel_pi) {
        *out_is_gumbel_pi = (static_cast<size_t>(b) < last_draft_top16_is_pi_.size()) &&
                            (last_draft_top16_is_pi_[static_cast<size_t>(b)] != 0u);
    }
    return true;
}

bool Ds41Tp4Runtime::get_last_draft_sparse_support(
    int K,
    DraftSparseSupportRow* out_rows
) const noexcept {
    if (!last_draft_sparse_valid_ || K <= 0 || K > last_draft_sparse_K_ || K > kMaxSpecK || !out_rows) {
        return false;
    }
    for (int j = 0; j < K; ++j) {
        out_rows[j] = last_draft_sparse_rows_[j];
    }
    return true;
}

bool Ds41Tp4Runtime::capture_last_dspark_x_norm(
    int num_rows,
    std::vector<uint16_t>& out_bf16
) const {
    if (!initialized_ || !d_x_norm_ || num_rows <= 0 || num_rows > cfg_.max_batch_tokens) {
        return false;
    }
    const size_t n_elems = static_cast<size_t>(num_rows) * static_cast<size_t>(kHiddenSize);
    out_bf16.resize(n_elems);
    if (cudaMemcpyAsync(out_bf16.data(), d_x_norm_, n_elems * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess) {
        return false;
    }
    return true;
}

bool Ds41Tp4Runtime::eval_dspark_token_probs_distributed(
    const int32_t* draft_rows,
    const int32_t* tok_ids,
    const double* draft_temps,
    int N,
    double* out_probs,
    std::string* err_out
) {
    using namespace ds41::bverify;
    TcDecodeGemvScopeGuard tc_gemv_guard(freeze_tc_decode_gemv(), tc_decode_gemv_, batch_invariant_exact_);
    if (!initialized_ || !weights_ || N <= 0 || !draft_rows || !tok_ids || !draft_temps || !out_probs) {
        if (err_out) *err_out = "eval_dspark_token_probs_distributed: invalid arguments";
        return false;
    }
    const int V_local = weights_->head_weight().rows;
    const int vocab_off = weights_->head_vocab_offset();
    const int W = weights_->world_size();
    if (!d_draft_logits_local_ || bv_draft_v_local_ != V_local || V_local <= 0) {
        if (err_out) *err_out = "eval_dspark_token_probs_distributed: draft logits not saved";
        return false;
    }
    std::vector<double> inv_tq(static_cast<size_t>(N), 1.0);
    for (int i = 0; i < N; ++i) {
        out_probs[i] = 0.0;
        if (draft_rows[i] < 0 || draft_rows[i] >= bv_draft_rows_cap_ ||
            !std::isfinite(draft_temps[i]) || draft_temps[i] <= 0.0) {
            if (err_out) *err_out = "eval_dspark_token_probs_distributed: out-of-range row or temp";
            return false;
        }
        inv_tq[static_cast<size_t>(i)] = 1.0 / draft_temps[i];
    }
    if (!ensure_block_verify_scratch(0, std::max(N, 8), V_local, err_out)) {
        return false;
    }
    if (!check_cuda(cudaMemcpyAsync(d_bv_d_row_, draft_rows, static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D eval_prob d_row", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_bv_tok_ids_, tok_ids, static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D eval_prob tok_ids", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_bv_inv_tq_, inv_tq.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice, stream_), "H2D eval_prob inv_tq", err_out)) {
        return false;
    }
    launch_sharded_logsumexp_and_tok(
        d_draft_logits_local_, d_bv_d_row_, d_bv_tok_ids_, d_bv_inv_tq_,
        d_bv_lse_part_, d_bv_lse_out_, N, V_local, vocab_off, stream_);

    std::vector<ShardLogSumExpTok> h_local(static_cast<size_t>(N));
    if (!check_cuda(cudaMemcpyAsync(h_local.data(), d_bv_lse_out_,
                                    static_cast<size_t>(N) * sizeof(ShardLogSumExpTok),
                                    cudaMemcpyDeviceToHost, stream_), "D2H eval_prob lse", err_out) ||
        !check_cuda(cudaStreamSynchronize(stream_), "sync eval_prob", err_out)) {
        return false;
    }
    if (comm_.check_fault && !comm_.check_fault()) {
        if (err_out) *err_out = "TP4 comm fault detected in eval_dspark_token_probs_distributed";
        return false;
    }
    std::vector<ShardLogSumExpTok> h_all(static_cast<size_t>(W) * static_cast<size_t>(N));
    if (W <= 1) {
        std::memcpy(h_all.data(), h_local.data(), static_cast<size_t>(N) * sizeof(ShardLogSumExpTok));
    } else if (comm_.allgather_host_small) {
        if (!comm_.allgather_host_small(h_local.data(), h_all.data(),
                                        static_cast<size_t>(N) * sizeof(ShardLogSumExpTok), comm_seq_++)) {
            if (err_out) *err_out = "TP4 allgather_host_small failed in eval_dspark_token_probs_distributed";
            return false;
        }
    } else {
        if (err_out) *err_out = "TP4 allgather_host_small unavailable in eval_dspark_token_probs_distributed";
        return false;
    }
    std::vector<ShardLogSumExpTok> sh(static_cast<size_t>(W));
    for (int i = 0; i < N; ++i) {
        for (int r = 0; r < W; ++r) {
            sh[static_cast<size_t>(r)] = h_all[static_cast<size_t>(r) * N + i];
        }
        const auto mq = merge_logsumexp_shards(sh.data(), W, inv_tq[static_cast<size_t>(i)]);
        if (mq.valid && std::isfinite(mq.log_prob_tok) && mq.log_prob_tok > -745.0) {
            out_probs[i] = bv_clamp01(std::exp(mq.log_prob_tok));
        } else {
            out_probs[i] = 0.0;
        }
    }
    return true;
}

bool Ds41Tp4Runtime::compute_chunk_prompt_logprobs(
    int32_t slot_id,
    const int32_t* target_ids,
    int M,
    float* out_logprobs,
    bool sample_last,
    bool score_last_row,
    int32_t* out_last_token_id,
    float* out_last_logprob,
    bool* out_numerical_fault,
    std::string* err_out
) {
    using namespace ds41::bverify;
    if (out_numerical_fault) *out_numerical_fault = false;
    if (!initialized_ || !weights_ || M <= 0 || M > cfg_.max_batch_tokens || !target_ids) {
        if (err_out) *err_out = "compute_chunk_prompt_logprobs: invalid arguments";
        return false;
    }
    const auto& fnw = weights_->final_norm();
    const auto& hw  = weights_->head_weight();
    const int V_local   = hw.valid() ? hw.rows : 0;
    const int vocab_off = weights_->head_vocab_offset();
    const int W         = weights_->world_size();
    const int step_rows = std::min(logits_buf_rows_, 128);

    // 1. Pre-collective readiness check & final hidden-state norm + row-fault scan on every rank.
    //    Any rank-local allocation or CUDA setup failure is voted across all ranks BEFORE entering
    //    tile collectives so no peer can hang waiting in allreduce_argmax / allgather_host_small.
    //    All host buffers participating in async H2D/D2H transfers use releasable native storage so
    //    lost GPU stream fences quarantine them in-process instead of freeing active DMA targets.
    std::unique_ptr<int32_t[]>          dma_row_idx;
    std::unique_ptr<int32_t[]>          dma_tok_ids;
    std::unique_ptr<double[]>           dma_inv_t;
    std::unique_ptr<ShardLogSumExpTok[]> dma_local;
    std::unique_ptr<double>             dma_score;
    std::unique_ptr<int32_t>            dma_id;
    std::vector<ShardLogSumExpTok>      h_all;
    std::vector<ShardLogSumExpTok>      sh;

    auto quarantine_prompt_lp_dma = [&]() noexcept {
        mark_teardown_quarantined();
        (void)dma_row_idx.release();
        (void)dma_tok_ids.release();
        (void)dma_inv_t.release();
        (void)dma_local.release();
        (void)dma_score.release();
        (void)dma_id.release();
    };

    const char* setup_err = nullptr;
    bool local_ready =
        !teardown_quarantined() &&
        has_full_model_for_exact_logprobs() &&
        d_h4_a_ && d_pre_mix_a_ && d_x_norm_ &&
        d_logits_local_ && h_row_fault_ && V_local > 0 && step_rows > 0 &&
        (!sample_last || (d_arg_scores_ && d_arg_ids_)) &&
        (W <= 1 || (comm_.allgather_host_small != nullptr && (!sample_last || comm_.allreduce_argmax != nullptr)));
    if (local_ready) {
        try {
            dma_row_idx = std::make_unique<int32_t[]>(static_cast<size_t>(step_rows));
            dma_tok_ids = std::make_unique<int32_t[]>(static_cast<size_t>(step_rows));
            dma_inv_t   = std::make_unique<double[]>(static_cast<size_t>(step_rows));
            for (int i = 0; i < step_rows; ++i) dma_inv_t[static_cast<size_t>(i)] = 1.0;
            dma_local   = std::make_unique<ShardLogSumExpTok[]>(static_cast<size_t>(step_rows));
            dma_score   = std::make_unique<double>(0.0);
            dma_id      = std::make_unique<int32_t>(0);
            h_all.resize(static_cast<size_t>(W) * static_cast<size_t>(step_rows));
            sh.resize(static_cast<size_t>(W));
            if (!ensure_block_verify_scratch(0, std::max(step_rows, 8), V_local, err_out)) {
                local_ready = false;
            }
        } catch (...) {
            // Must remain noexcept before vote_all_ranks so peers never hang waiting for our vote.
            local_ready = false;
            setup_err = "compute_chunk_prompt_logprobs: host buffer allocation failed";
        }
    }
    if (local_ready) {
        rt_mhc_pre_mix_rmsnorm_kernel<<<M, 256, 0, stream_>>>(
            d_h4_a_, d_pre_mix_a_, fnw.data, fnw.dtype, d_x_norm_, M, kHiddenSize, kRmsNormEps);
        if (cudaGetLastError() != cudaSuccess) {
            local_ready = false;
            setup_err = "compute_chunk_prompt_logprobs: final_norm launch failed";
        }
    }
    if (local_ready) {
        rt_row_fault_kernel<<<M, 256, 0, stream_>>>(d_x_norm_, h_row_fault_, M, kHiddenSize);
        if (cudaGetLastError() != cudaSuccess) {
            local_ready = false;
            setup_err = "compute_chunk_prompt_logprobs: row_fault launch failed";
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            local_ready = false;
            setup_err = "compute_chunk_prompt_logprobs: row_fault sync failed";
            quarantine_prompt_lp_dma();
        }
    }

    bool all_ready = local_ready;
    if (W > 1 && !vote_all_ranks(local_ready, &all_ready)) {
        try { if (err_out) *err_out = "TP4 readiness vote failed in compute_chunk_prompt_logprobs"; } catch (...) {}
        return false;
    }
    if (!all_ready) {
        try {
            if (err_out && err_out->empty()) {
                *err_out = setup_err ? setup_err : "compute_chunk_prompt_logprobs: rank-local setup failed";
            }
        } catch (...) {}
        return false;
    }

    // 2. Rank-wide pre-head numerical quarantine check (slot fault or non-finite/zero hidden row).
    bool local_fault = (slot_id >= 0 && slot_state_faulted(slot_id));
    for (int m = 0; m < M && !local_fault; ++m) {
        if (h_row_fault_[m] != 0u) local_fault = true;
    }
    bool all_hidden_clean = !local_fault;
    if (W > 1 && !vote_all_ranks(!local_fault, &all_hidden_clean)) {
        if (err_out) *err_out = "TP4 hidden fault vote failed in compute_chunk_prompt_logprobs";
        return false;
    }
    if (!all_hidden_clean) {
        if (out_numerical_fault) *out_numerical_fault = true;
        return true;
    }

    // 3. Chunk dense BF16 LM head + exact distributed FP64 log-softmax (<=128 rows/tile = <=4 KiB allgather).
    //    All CUDA error checks before `vote_all_ranks` remain strictly noexcept (no std::string/sstream
    //    allocations) so a rank-local error or OOM can never bypass a collective vote.
    bool any_fault = false;
    for (int m0 = 0; m0 < M; m0 += step_rows) {
        const int mc = std::min(step_rows, M - m0);
        const bool is_last_tile = sample_last && (m0 + mc == M);

        bool tile_ok = true;
        const char* tile_err = nullptr;
        launch_linear_dense<false, 0>(
            d_x_norm_ + static_cast<size_t>(m0) * kHiddenSize,
            hw.data, hw.dtype, d_logits_local_, mc, V_local, kHiddenSize, 1.0f, nullptr, stream_);
        if (cudaGetLastError() != cudaSuccess) {
            tile_ok = false;
            tile_err = "compute_chunk_prompt_logprobs: lm_head launch failed";
        }
        if (tile_ok) {
            rt_logits_nonfinite_kernel<<<mc, 256, 0, stream_>>>(d_logits_local_, h_row_fault_, mc, V_local);
            if (cudaGetLastError() != cudaSuccess) {
                tile_ok = false;
                tile_err = "compute_chunk_prompt_logprobs: logits_nonfinite launch failed";
            }
        }

        *dma_score = 0.0;
        *dma_id = 0;
        if (tile_ok && is_last_tile) {
            rt_lm_head_local_argmax_kernel<<<1, 256, 0, stream_>>>(
                d_logits_local_ + static_cast<size_t>(mc - 1) * static_cast<size_t>(V_local),
                nullptr, nullptr, nullptr, d_arg_scores_, d_arg_ids_, 1, V_local, vocab_off);
            if (cudaGetLastError() != cudaSuccess ||
                cudaMemcpyAsync(dma_score.get(), d_arg_scores_, sizeof(double),
                                cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
                cudaMemcpyAsync(dma_id.get(), d_arg_ids_, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
                tile_ok = false;
                tile_err = "compute_chunk_prompt_logprobs: argmax launch/D2H failed";
            }
        }
        // Always synchronize after any partial tile submission so unresolved D2H DMA is fenced or quarantined!
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            tile_ok = false;
            if (!tile_err) tile_err = "compute_chunk_prompt_logprobs: tile sync failed";
            quarantine_prompt_lp_dma();
        }
        bool all_tile_ok = tile_ok;
        if (W > 1 && !vote_all_ranks(tile_ok, &all_tile_ok)) {
            try { if (err_out) *err_out = "TP4 tile readiness vote failed in compute_chunk_prompt_logprobs"; } catch (...) {}
            return false;
        }
        if (!all_tile_ok) {
            try {
                if (err_out && err_out->empty()) {
                    *err_out = tile_err ? tile_err : "compute_chunk_prompt_logprobs: tile CUDA failure";
                }
            } catch (...) {}
            return false;
        }

        for (int i = 0; i < mc; ++i) {
            if (h_row_fault_[i] != 0u) local_fault = true;
        }

        int32_t sampled_last_tok = 0;
        if (is_last_tile) {
            double h_score = *dma_score;
            const int32_t h_id = *dma_id;
            if (local_fault || !std::isfinite(h_score)) {
                h_score = ds41::numeric_guard::fault_score();
            }
            DistributedArgmaxCandidate cand{h_score, h_id, 0};
            if (W > 1) {
                const uint32_t seq = comm_seq_++;
                if (!comm_.allreduce_argmax(&cand, 1, seq)) {
                    try { if (err_out) *err_out = "TP4 allreduce_argmax failed in compute_chunk_prompt_logprobs"; } catch (...) {}
                    return false;
                }
            }
            if (!std::isfinite(cand.score) ||
                ds41::numeric_guard::score_faulted(cand.score) ||
                cand.token_id < 0 || cand.token_id >= kVocabSize) {
                any_fault = true;
                sampled_last_tok = 0;
            } else {
                sampled_last_tok = cand.token_id;
                if (out_last_token_id) *out_last_token_id = sampled_last_tok;
            }
        }

        for (int i = 0; i < mc; ++i) {
            dma_row_idx[static_cast<size_t>(i)] = i;
            const int32_t tid = (is_last_tile && i == mc - 1)
                ? sampled_last_tok
                : target_ids[m0 + i];
            dma_tok_ids[static_cast<size_t>(i)] = (tid >= 0 && tid < kVocabSize) ? tid : 0;
        }
        const char* lse_err = nullptr;
        bool lse_submitted = false;
        bool lse_ok = true;
        if (cudaMemcpyAsync(d_bv_d_row_, dma_row_idx.get(),
                            static_cast<size_t>(mc) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_) == cudaSuccess) {
            lse_submitted = true;
        } else {
            lse_ok = false;
        }
        if (lse_ok) {
            if (cudaMemcpyAsync(d_bv_tok_ids_, dma_tok_ids.get(),
                                static_cast<size_t>(mc) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_) == cudaSuccess) {
                lse_submitted = true;
            } else {
                lse_ok = false;
            }
        }
        if (lse_ok) {
            if (cudaMemcpyAsync(d_bv_inv_tq_, dma_inv_t.get(),
                                static_cast<size_t>(mc) * sizeof(double),
                                cudaMemcpyHostToDevice, stream_) == cudaSuccess) {
                lse_submitted = true;
            } else {
                lse_ok = false;
            }
        }
        if (!lse_ok) {
            lse_err = "compute_chunk_prompt_logprobs: LSE H2D failed";
        }
        if (lse_ok) {
            launch_sharded_logsumexp_and_tok(
                d_logits_local_, d_bv_d_row_, d_bv_tok_ids_, d_bv_inv_tq_,
                d_bv_lse_part_, d_bv_lse_out_, mc, V_local, vocab_off, stream_);
            if (cudaGetLastError() != cudaSuccess ||
                cudaMemcpyAsync(dma_local.get(), d_bv_lse_out_,
                                static_cast<size_t>(mc) * sizeof(ShardLogSumExpTok),
                                cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
                lse_ok = false;
                lse_err = "compute_chunk_prompt_logprobs: LSE kernel/D2H failed";
            } else {
                lse_submitted = true;
            }
        }
        if (lse_submitted && cudaStreamSynchronize(stream_) != cudaSuccess) {
            lse_ok = false;
            if (!lse_err) lse_err = "compute_chunk_prompt_logprobs: LSE sync failed";
            quarantine_prompt_lp_dma();
        }
        if (lse_ok && comm_.check_fault && !comm_.check_fault()) {
            lse_ok = false;
            lse_err = "TP4 comm fault detected in compute_chunk_prompt_logprobs";
        }
        bool all_lse_ok = lse_ok;
        if (W > 1 && !vote_all_ranks(lse_ok, &all_lse_ok)) {
            try { if (err_out) *err_out = "TP4 lse readiness vote failed in compute_chunk_prompt_logprobs"; } catch (...) {}
            return false;
        }
        if (!all_lse_ok) {
            try {
                if (err_out && err_out->empty()) {
                    *err_out = lse_err ? lse_err : "compute_chunk_prompt_logprobs: LSE CUDA/comm failure";
                }
            } catch (...) {}
            return false;
        }
        if (W <= 1) {
            std::memcpy(h_all.data(), dma_local.get(), static_cast<size_t>(mc) * sizeof(ShardLogSumExpTok));
        } else {
            if (!comm_.allgather_host_small(dma_local.get(), h_all.data(),
                                            static_cast<size_t>(mc) * sizeof(ShardLogSumExpTok), comm_seq_++)) {
                try { if (err_out) *err_out = "TP4 allgather_host_small failed in compute_chunk_prompt_logprobs"; } catch (...) {}
                return false;
            }
        }

        for (int i = 0; i < mc; ++i) {
            for (int r = 0; r < W; ++r) {
                sh[static_cast<size_t>(r)] = h_all[static_cast<size_t>(r) * static_cast<size_t>(mc) + static_cast<size_t>(i)];
            }
            const auto mq = merge_logsumexp_shards_exact_shifted(sh.data(), W, 1.0);
            const bool is_scored_row = (m0 + i < M - 1) || score_last_row || sample_last;
            const float lp_f = (mq.valid && std::isfinite(mq.log_prob_tok))
                ? static_cast<float>(mq.log_prob_tok)
                : std::numeric_limits<float>::quiet_NaN();
            const bool finite_lp = std::isfinite(lp_f);
            if (is_scored_row && !finite_lp) {
                any_fault = true;
            }
            const float lp = finite_lp ? lp_f : std::numeric_limits<float>::quiet_NaN();
            if (out_logprobs) out_logprobs[m0 + i] = lp;
            if (is_last_tile && i == mc - 1 && out_last_logprob) {
                *out_last_logprob = lp;
            }
        }
    }

    // 4. Final rank-wide numerical fault agreement (covers local_fault on any rank's LM-head logits).
    const bool local_clean = !local_fault && !any_fault && !(slot_id >= 0 && slot_state_faulted(slot_id));
    bool all_clean = local_clean;
    if (W > 1 && !vote_all_ranks(local_clean, &all_clean)) {
        if (err_out) *err_out = "TP4 final fault vote failed in compute_chunk_prompt_logprobs";
        return false;
    }
    if (!all_clean) {
        if (out_numerical_fault) *out_numerical_fault = true;
    }
    return true;
}

bool Ds41Tp4Runtime::extract_local_top32_logits(
    bool from_draft,
    int row_idx,
    int32_t out_ids[ds41::res16::kTraceTopK],
    float out_logits[ds41::res16::kTraceTopK]
) const {
    if (!initialized_ || !weights_ || row_idx < 0) return false;
    const int V_local = weights_->head_weight().valid()
        ? weights_->head_weight().rows
        : static_cast<int>(ds41::tp::vocab_range(weights_->rank(), std::max(1, weights_->world_size())).size());
    const int vocab_off = weights_->head_vocab_offset();
    const float* d_src = from_draft ? d_draft_logits_local_ : d_logits_local_;
    const int row_cap  = from_draft ? bv_draft_rows_cap_    : logits_buf_rows_;
    if (!d_src || row_idx >= row_cap || V_local <= 0) return false;

    std::vector<float> h_row(static_cast<size_t>(V_local));
    if (cudaMemcpyAsync(h_row.data(),
                        d_src + static_cast<size_t>(row_idx) * static_cast<size_t>(V_local),
                        static_cast<size_t>(V_local) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess) {
        return false;
    }
    constexpr int K = ds41::res16::kTraceTopK;
    for (int k = 0; k < K; ++k) {
        out_ids[k] = -1;
        out_logits[k] = -1e30f;
    }
    for (int v = 0; v < V_local; ++v) {
        const float lv = h_row[static_cast<size_t>(v)];
        if (!std::isfinite(lv) || lv <= out_logits[K - 1]) continue;
        int pos = K - 1;
        while (pos > 0 && lv > out_logits[pos - 1]) {
            out_logits[pos] = out_logits[pos - 1];
            out_ids[pos]    = out_ids[pos - 1];
            --pos;
        }
        out_logits[pos] = lv;
        out_ids[pos]    = vocab_off + v;
    }
    return true;
}

bool Ds41Tp4Runtime::extract_global_top32_lse_distributed(
    const TraceTop32Query* queries,
    int num_queries,
    ds41::res16::TraceGlobalTop32Merged* out_merged,
    std::string* err_out
) {
    if (!initialized_ || !weights_ || !queries || num_queries <= 0) {
        if (err_out) *err_out = "extract_global_top32_lse_distributed: invalid arguments";
        return false;
    }
    const int W = std::max(1, weights_->world_size());
    const int V_local = weights_->head_weight().valid()
        ? weights_->head_weight().rows
        : static_cast<int>(ds41::tp::vocab_range(weights_->rank(), W).size());
    const int vocab_off = weights_->head_vocab_offset();
    if (!d_draft_logits_local_ || !d_logits_local_ || V_local <= 0) {
        if (err_out) *err_out = "extract_global_top32_lse_distributed: logit buffers unavailable";
        return false;
    }

    std::vector<float> h_row(static_cast<size_t>(V_local));
    std::vector<ds41::res16::TraceShardTop32Packet> local_pkts(static_cast<size_t>(num_queries));
    for (int qi = 0; qi < num_queries; ++qi) {
        auto& pkt = local_pkts[static_cast<size_t>(qi)];
        const auto& q = queries[qi];
        if (q.draft_row < 0 || q.draft_row >= bv_draft_rows_cap_ ||
            q.target_row < 0 || q.target_row >= logits_buf_rows_) {
            if (err_out) *err_out = "extract_global_top32_lse_distributed: row index out of range";
            return false;
        }
        if (!check_cuda(cudaMemcpyAsync(
                h_row.data(),
                d_draft_logits_local_ + static_cast<size_t>(q.draft_row) * static_cast<size_t>(V_local),
                static_cast<size_t>(V_local) * sizeof(float),
                cudaMemcpyDeviceToHost, stream_), "D2H trace draft logits", err_out) ||
            !check_cuda(cudaStreamSynchronize(stream_), "sync trace draft logits", err_out)) {
            return false;
        }
        ds41::res16::extract_shard_top32_lse_host(
            h_row.data(), V_local, vocab_off, q.target_tok,
            pkt.draft_ids, pkt.draft_logits, pkt.draft_lse, pkt.draft_y_logit);

        if (!check_cuda(cudaMemcpyAsync(
                h_row.data(),
                d_logits_local_ + static_cast<size_t>(q.target_row) * static_cast<size_t>(V_local),
                static_cast<size_t>(V_local) * sizeof(float),
                cudaMemcpyDeviceToHost, stream_), "D2H trace target logits", err_out) ||
            !check_cuda(cudaStreamSynchronize(stream_), "sync trace target logits", err_out)) {
            return false;
        }
        ds41::res16::extract_shard_top32_lse_host(
            h_row.data(), V_local, vocab_off, q.target_tok,
            pkt.target_ids, pkt.target_logits, pkt.target_lse, pkt.target_y_logit);
    }

    if (comm_.check_fault && !comm_.check_fault()) {
        if (err_out) *err_out = "TP4 comm fault detected in extract_global_top32_lse_distributed";
        return false;
    }

    const size_t pkt_bytes = static_cast<size_t>(num_queries) * sizeof(ds41::res16::TraceShardTop32Packet);
    std::vector<ds41::res16::TraceShardTop32Packet> all_pkts(static_cast<size_t>(W) * static_cast<size_t>(num_queries));
    if (W <= 1) {
        std::memcpy(all_pkts.data(), local_pkts.data(), pkt_bytes);
    } else if (comm_.allgather_host_small) {
        if (!comm_.allgather_host_small(local_pkts.data(), all_pkts.data(), pkt_bytes, comm_seq_++)) {
            if (err_out) *err_out = "TP4 allgather_host_small failed in extract_global_top32_lse_distributed";
            return false;
        }
    } else {
        if (err_out) *err_out = "TP4 allgather_host_small unavailable in extract_global_top32_lse_distributed";
        return false;
    }

    if (out_merged != nullptr) {
        std::vector<ds41::res16::TraceShardTop32Packet> sh(static_cast<size_t>(W));
        for (int qi = 0; qi < num_queries; ++qi) {
            for (int r = 0; r < W; ++r) {
                sh[static_cast<size_t>(r)] = all_pkts[static_cast<size_t>(r) * static_cast<size_t>(num_queries) + qi];
            }
            out_merged[qi] = ds41::res16::merge_global_top32_shards(sh.data(), W);
        }
    }
    return true;
}

bool Ds41Tp4Runtime::extract_dspark_top2_for_fork(
    int K,
    uint64_t base_pos,
    const ds41::SampleParams& sp,
    double gcouple,
    int32_t* out_primary_tok,
    int32_t* out_sibling_tok,
    double* out_p1,
    double* out_p2,
    std::string* err_out
) {
    if (!initialized_ || !weights_ || K <= 0 || K > kMaxSpecK ||
        !out_primary_tok || !out_sibling_tok || !out_p1 || !out_p2) {
        if (err_out) *err_out = "extract_dspark_top2_for_fork: invalid arguments";
        return false;
    }
    const int V_local = weights_->head_weight().rows;
    const int vocab_off = weights_->head_vocab_offset();
    if (!d_draft_logits_local_ || bv_draft_rows_cap_ < K || bv_draft_v_local_ != V_local) {
        if (err_out) *err_out = "extract_dspark_top2_for_fork: draft logits not saved";
        return false;
    }
    const size_t local_bytes = static_cast<size_t>(K) * sizeof(ForkLocalTop2);
    // Reuse d_shared_out_ (always >= 20 KB, completely idle post-draft!).
    if (!d_shared_out_) {
        if (err_out) *err_out = "extract_dspark_top2_for_fork: scratch unavailable";
        return false;
    }
    auto* d_local = reinterpret_cast<ForkLocalTop2*>(d_shared_out_);
    rt_dspark_local_top2_lse_kernel<<<K, 256, 0, stream_>>>(
        d_draft_logits_local_, K, V_local, vocab_off,
        sp.seed, base_pos, static_cast<double>(sp.temperature), gcouple, d_local);

    std::vector<ForkLocalTop2> h_local(static_cast<size_t>(K));
    if (!check_cuda(cudaMemcpyAsync(h_local.data(), d_local, local_bytes,
                                    cudaMemcpyDeviceToHost, stream_), "D2H fork top2", err_out) ||
        !check_cuda(cudaStreamSynchronize(stream_), "sync fork top2", err_out)) {
        return false;
    }
    if (comm_.check_fault && !comm_.check_fault()) {
        if (err_out) *err_out = "TP4 comm/ring fault detected during fork top2 extract";
        return false;
    }

    const int W = weights_->world_size();
    std::vector<ForkLocalTop2> h_all(static_cast<size_t>(W) * static_cast<size_t>(K));
    if (W <= 1) {
        std::memcpy(h_all.data(), h_local.data(), local_bytes);
    } else if (comm_.allgather_host_small) {
        if (!comm_.allgather_host_small(h_local.data(), h_all.data(), local_bytes, comm_seq_++)) {
            if (err_out) *err_out = "TP4 allgather_host_small failed during fork top2 extract";
            return false;
        }
    } else {
        if (err_out) *err_out = "TP4 allgather_host_small unavailable for fork top2 extract";
        return false;
    }

    auto push_pair = [](double val, int32_t gid,
                        double& b1, int32_t& bi1, double& b2, int32_t& bi2) {
        if (gid < 0) return;
        if (bi1 < 0 || val > b1 || (val == b1 && gid < bi1)) {
            b2 = b1; bi2 = bi1;
            b1 = val; bi1 = gid;
        } else if (bi2 < 0 || val > b2 || (val == b2 && gid < bi2)) {
            b2 = val; bi2 = gid;
        }
    };

    for (int j = 0; j < K; ++j) {
        double gsc1 = -1e300, gsc2 = -1e300;
        int32_t gid1 = -1, gid2 = -1;
        double gx1 = -1e300, gx2 = -1e300;
        int32_t grid1 = -1, grid2 = -1;
        double gmax = -1e300;
        for (int r = 0; r < W; ++r) {
            const ForkLocalTop2& c = h_all[static_cast<size_t>(r) * K + j];
            push_pair(c.sc1, c.id1, gsc1, gid1, gsc2, gid2);
            push_pair(c.sc2, c.id2, gsc1, gid1, gsc2, gid2);
            push_pair(c.x1, c.raw_id1, gx1, grid1, gx2, grid2);
            push_pair(c.x2, c.raw_id2, gx1, grid1, gx2, grid2);
            if (std::isfinite(c.max_x) && c.max_x > gmax) gmax = c.max_x;
        }
        double gsum = 0.0;
        if (std::isfinite(gmax) && gmax > -1e299) {
            for (int r = 0; r < W; ++r) {
                const ForkLocalTop2& c = h_all[static_cast<size_t>(r) * K + j];
                if (std::isfinite(c.max_x) && c.sum_exp > 0.0) {
                    const double dx = c.max_x - gmax;
                    if (dx > -745.0) gsum += c.sum_exp * std::exp(dx);
                }
            }
        }
        const double log_z = (gsum > 0.0 && std::isfinite(gsum)) ? (gmax + std::log(gsum)) : -1e300;
        out_primary_tok[j] = gid1;
        out_sibling_tok[j] = gid2;
        if (std::isfinite(log_z) && log_z > -1e299) {
            out_p1[j] = (grid1 >= 0) ? ds41::bverify::bv_clamp01(std::exp(gx1 - log_z)) : 0.0;
            out_p2[j] = (grid2 >= 0) ? ds41::bverify::bv_clamp01(std::exp(gx2 - log_z)) : 0.0;
        } else {
            out_p1[j] = 0.0;
            out_p2[j] = 0.0;
        }
    }
    return true;
}

bool Ds41Tp4Runtime::copy_fork_logits_to_host_w1(
    int K,
    int extra_rows,
    std::vector<float>& out_target_logits,
    std::vector<float>& out_draft_logits,
    int32_t& out_vocab_size,
    std::string* err_out
) {
    if (!initialized_ || !weights_ || weights_->world_size() != 1 || K <= 0 || extra_rows < 0) {
        if (err_out) *err_out = "copy_fork_logits_to_host_w1: requires W == 1 and valid K";
        return false;
    }
    const int V = weights_->head_weight().rows;
    const int t_rows = K + 1 + extra_rows;
    if (!d_logits_local_ || logits_buf_rows_ < t_rows ||
        !d_draft_logits_local_ || bv_draft_rows_cap_ < K || bv_draft_v_local_ != V ||
        !d_x_norm_ || !h_row_fault_ || t_rows > cfg_.max_batch_tokens) {
        if (err_out) *err_out = "copy_fork_logits_to_host_w1: logits or fault buffers missing or too small";
        return false;
    }
    if (pb_cert_zhat_active_ && pb_cert_zhat_M_ > 0 &&
        weights_->head_weight().dtype == ds41::pack::DTYPE_BF16) {
        const int M_mat = std::max(t_rows, pb_cert_zhat_M_);
        ds41::pb_cert::cuda::launch_pb_cert_fallback_bf16_rows(
            d_x_norm_,
            static_cast<const __nv_bfloat16*>(weights_->head_weight().data),
            nullptr, nullptr, d_logits_local_, nullptr,
            M_mat, V, kHiddenSize, stream_);
        pb_cert_zhat_active_ = false;
        pb_cert_zhat_M_ = 0;
    }
    rt_row_fault_kernel<<<t_rows, 256, 0, stream_>>>(d_x_norm_, h_row_fault_, t_rows, kHiddenSize);
    out_vocab_size = V;
    out_target_logits.resize(static_cast<size_t>(t_rows) * static_cast<size_t>(V));
    out_draft_logits.resize(static_cast<size_t>(K) * static_cast<size_t>(V));
    if (!check_cuda(cudaMemcpyAsync(out_target_logits.data(), d_logits_local_,
                                    out_target_logits.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream_), "D2H fork target logits", err_out) ||
        !check_cuda(cudaMemcpyAsync(out_draft_logits.data(), d_draft_logits_local_,
                                    out_draft_logits.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream_), "D2H fork draft logits", err_out) ||
        !check_cuda(cudaStreamSynchronize(stream_), "sync fork logits", err_out)) {
        return false;
    }
    return true;
}

// A NaN/Inf row reads as "p == 0 everywhere" in the sharded sums, and the empty-residual repair
// would then accept the draft. Flag such slots on every rank before using the verifier's answer.
bool Ds41Tp4Runtime::verify_dspark_block_distributed(
    ds41::bverify::SpecVerifyMode mode,
    const BlockVerifySlotReq* slots,
    int num_slots,
    BlockVerifySlotOut* out_slots,
    std::string* err_out,
    const ds41::ot_fork::SparseForkSupport* sparse_fork
) {
    using ds41::numeric_guard::Fault;
    if (!initialized_ || !weights_ || !slots || !out_slots || num_slots <= 0 ||
        !d_x_norm_ || !d_logits_local_ || !h_row_fault_) {
        if (err_out) *err_out = "Invalid arguments to verify_dspark_block_distributed";
        return false;
    }
    int rows = 0;
    for (int s = 0; s < num_slots; ++s) {
        out_slots[s].fault = Fault::kNone;
        rows = std::max({rows, slots[s].verify_row_offset + slots[s].k_slot + 1,
                         slots[s].fork_sib_row + 1, slots[s].fork_sib_row2 + 1});
    }
    if (rows <= 0 || rows > cfg_.max_batch_tokens || rows > logits_buf_rows_) {
        if (err_out) *err_out = "Out-of-range verify rows";
        return false;
    }
    if (!verify_dspark_block_impl(mode, slots, num_slots, out_slots, err_out, sparse_fork)) return false;

    // Validate final hidden rows, finalized target logits (including PB-Cert active/zhat and
    // BF16 fallback rows), and neural draft logits across all ranks on this stream.
    const int V_local = weights_->head_weight().rows;
    rt_row_fault_kernel<<<rows, 256, 0, stream_>>>(d_x_norm_, h_row_fault_, rows, kHiddenSize);
    rt_logits_fault_or_kernel<<<rows, 256, 0, stream_>>>(d_logits_local_, h_row_fault_, rows, V_local);
    if (d_draft_logits_local_ != nullptr && V_local == bv_draft_v_local_) {
        for (int s = 0; s < num_slots; ++s) {
            const auto& req = slots[s];
            uint32_t neural_mask = 0u;
            int max_neural_len = 0;
            for (int j = 0; j < req.k_slot && j < 32; ++j) {
                if (req.sam_kind[j] != 2u) {
                    neural_mask |= (1u << j);
                    max_neural_len = j + 1;
                }
            }
            if (neural_mask != 0u && max_neural_len > 0 && req.draft_row_offset >= 0 &&
                req.draft_row_offset + max_neural_len <= bv_draft_rows_cap_) {
                rt_logits_fault_or_slot_kernel<<<max_neural_len, 256, 0, stream_>>>(
                    d_draft_logits_local_, h_row_fault_,
                    req.draft_row_offset, req.verify_row_offset,
                    max_neural_len, neural_mask, V_local);
            }
        }
    }
    if (!check_cuda(cudaStreamSynchronize(stream_), "sync verify row/logit check", err_out)) return false;

    const bool has_fork_fault =
        (num_slots > 0 &&
         (slots[0].fork_sib_row >= 0 || slots[0].fork_sib_row2 >= 0 ||
          slots[0].fork_sib_slot >= 0 || slots[0].fork_sib_slot2 >= 0));
    const int n_fault = num_slots + (has_fork_fault ? 2 : 0);
    std::vector<DistributedArgmaxCandidate> fault(static_cast<size_t>(n_fault), {0.0, 0x7FFFFFFF, 0});
    for (int s = 0; s < num_slots; ++s) {
        const auto& req = slots[s];
        const int kv_slot = (req.kv_slot_id >= 0) ? req.kv_slot_id : req.slot_id;
        // Track the EARLIEST bad primary position across hidden rows, target/draft logits, and
        // compressed-KV latents so unconsumed suffix/bonus rows never cause false quarantine.
        uint64_t min_bad_pos = UINT64_MAX;
        for (int j = 0; j <= req.k_slot; ++j) {
            const int row = req.verify_row_offset + j;
            if (row >= 0 && h_row_fault_[row] != 0u) {
                min_bad_pos = std::min<uint64_t>(min_bad_pos, req.base_pos + static_cast<uint64_t>(j));
                break;
            }
        }
        if (slot_state_faulted(kv_slot)) {
            const uint32_t fpos = __atomic_load_n(h_fault_sink_->slot_fault_pos + kv_slot, __ATOMIC_ACQUIRE);
            min_bad_pos = std::min<uint64_t>(min_bad_pos, static_cast<uint64_t>(fpos));
        }
        if (min_bad_pos != UINT64_MAX) {
            const uint32_t clamped = static_cast<uint32_t>(std::min<uint64_t>(min_bad_pos, 0x7FFFFFFFULL));
            const double prio = 1.0 + static_cast<double>(0x7FFFFFFFu - clamped) * 1e-10;
            fault[static_cast<size_t>(s)] = {prio, static_cast<int32_t>(clamped), 0};
        }
    }
    if (has_fork_fault) {
        // Keep sibling hidden/logit AND sibling KV faults isolated per sibling so a discarded sibling
        // never poisons a healthy primary or other winning sibling!
        const bool sib0_bad =
            (slots[0].fork_sib_row >= 0 && h_row_fault_[slots[0].fork_sib_row] != 0u) ||
            (slots[0].fork_sib_slot >= 0 && slot_state_faulted(slots[0].fork_sib_slot));
        const bool sib1_bad =
            (slots[0].fork_sib_row2 >= 0 && h_row_fault_[slots[0].fork_sib_row2] != 0u) ||
            (slots[0].fork_sib_slot2 >= 0 && slot_state_faulted(slots[0].fork_sib_slot2));
        if (sib0_bad) fault[static_cast<size_t>(num_slots + 0)] = {2.0, 0, 0};
        if (sib1_bad) fault[static_cast<size_t>(num_slots + 1)] = {2.0, 0, 0};
    }
    if (weights_->world_size() > 1) {
        if (!comm_.allreduce_argmax || !comm_.allreduce_argmax(fault.data(), n_fault, comm_seq_++)) {
            if (err_out) *err_out = "verify row check all-reduce failed";
            return false;
        }
    }
    const bool use_sparse_winner = (sparse_fork != nullptr && sparse_fork->valid());
    for (int s = 0; s < num_slots; ++s) {
        auto& o = out_slots[s];
        const auto& req = slots[s];
        // Block verification evaluates distributions 0..K-1 to decide stopping depth, and samples
        // bonus row K ONLY when all K drafts are accepted AND no earlier accepted draft hit EOS.
        // Sequential Token verification consumes only up to the earliest EOS draft or accepted_drafts.
        // Stage B W3 (`dead_rows_tau` strict prefix commit clamp):
        // Pruned speculative tail rows are strictly excluded BEFORE verification (k_slot <= last_live_k)
        // and any sentinel-stamped row (`0xFFFFFFFFu`) clamps accepted_drafts to the live prefix so
        // no pruned row can EVER be committed or influence any earlier row (0-ULP & TVD=0 exact!).
        int32_t live_prefix_k = req.k_slot;
        for (int32_t j = 0; j < req.k_slot; ++j) {
            if (static_cast<uint32_t>(req.draft_tokens[j]) == kVerifyDeadRowSentinel) {
                live_prefix_k = j;
                break;
            }
        }
        if (o.accepted_drafts > live_prefix_k) {
            o.accepted_drafts = live_prefix_k;
        }
        int32_t eos_draft_idx = -1;
        const int32_t acc_clamped = std::min<int32_t>(std::max<int32_t>(0, o.accepted_drafts), live_prefix_k);
        if (req.ignore_eos == 0u) {
            for (int32_t j = 0; j < acc_clamped; ++j) {
                if (req.draft_tokens[j] == ds41::kEosTokenId) {
                    eos_draft_idx = j;
                    break;
                }
            }
        }
        const bool bonus_consumed = (o.accepted_drafts >= req.k_slot) && (eos_draft_idx < 0);
        const int32_t max_consumed_rel =
            (mode == ds41::bverify::SpecVerifyMode::Block)
                ? (bonus_consumed
                       ? std::max<int32_t>(0, req.k_slot)
                       : std::max<int32_t>(0, req.k_slot - 1))
                : ((eos_draft_idx >= 0) ? eos_draft_idx : std::max<int32_t>(0, o.accepted_drafts));
        const uint64_t max_consumed_pos = req.base_pos + static_cast<uint64_t>(max_consumed_rel);
        bool sib_bad = false;
        const bool final_is_eos = (req.ignore_eos == 0u) && (o.final_token == ds41::kEosTokenId);
        if (s == 0 && has_fork_fault && eos_draft_idx < 0 && !final_is_eos) {
            const int32_t win_sib = use_sparse_winner
                ? o.fork_took_sib_idx
                : ((req.fork_sib_row >= 0 && req.fork_depth >= 0 &&
                    o.accepted_drafts == req.fork_depth && o.final_token == req.fork_alt_tok &&
                    o.fork_sib_bonus_tok >= 0) ? 0 : -1);
            if (win_sib == 0 && fault[static_cast<size_t>(num_slots + 0)].score > 0.5) sib_bad = true;
            if (win_sib == 1 && fault[static_cast<size_t>(num_slots + 1)].score > 0.5) sib_bad = true;
        }
        if (fault[static_cast<size_t>(s)].score > 1.5 || sib_bad) {
            o.fault = Fault::kNonFinite;
        } else if (fault[static_cast<size_t>(s)].score > 0.5 &&
                   static_cast<uint64_t>(std::max<int32_t>(0, fault[static_cast<size_t>(s)].token_id)) <= max_consumed_pos) {
            o.fault = Fault::kNonFinite;
        } else if (o.final_token < 0) o.fault = Fault::kUncertified;
        else if (o.fault == Fault::kUncertified) {
            // Rounding alone can cause this in a healthy request, so it must not end the request.
            std::fprintf(stderr, "[ds41_tp4] numerical fault rank=%d slot=%d check=uncertified log-only: no exact residual\n",
                         weights_->rank(), slots[s].slot_id);
            o.fault = Fault::kNone;
        }
        if (o.fault != Fault::kNone && o.final_token < 0) o.final_token = 0; // a valid id for bookkeeping
    }
    return true;
}

bool Ds41Tp4Runtime::verify_dspark_block_impl(
    ds41::bverify::SpecVerifyMode mode,
    const BlockVerifySlotReq* slots,
    int num_slots,
    BlockVerifySlotOut* out_slots,
    std::string* err_out,
    const ds41::ot_fork::SparseForkSupport* sparse_fork
) {
    using namespace ds41::bverify;
    TcDecodeGemvScopeGuard tc_gemv_guard(freeze_tc_decode_gemv(), tc_decode_gemv_, batch_invariant_exact_);
    if (!initialized_ || !weights_ || !d_logits_local_) {
        if (err_out) *err_out = "verify_dspark_block_distributed requires initialized runtime and saved logits";
        return false;
    }
    if (num_slots <= 0 || !slots || !out_slots || mode == SpecVerifyMode::Gumbel) {
        if (err_out) *err_out = "Invalid arguments to verify_dspark_block_distributed";
        return false;
    }
    const auto& hw = weights_->head_weight();
    const int V_local = hw.rows;
    const int vocab_off = weights_->head_vocab_offset();
    const int W = weights_->world_size();
    if (V_local <= 0) {
        if (err_out) *err_out = "Invalid vocab shard in verify_dspark_block_distributed";
        return false;
    }

    const bool sparse_ot_active =
        (sparse_fork != nullptr) &&
        sparse_fork->valid() &&
        (num_slots == 1) &&
        (slots[0].fork_sib_row >= 0) &&
        (sparse_fork->fork_depth >= 0) &&
        (sparse_fork->fork_depth < slots[0].k_slot);
    const bool sparse_ot_f2 =
        sparse_ot_active &&
        (sparse_fork->num_sibs >= 2) &&
        (slots[0].fork_sib_row2 >= 0) &&
        (slots[0].fork_sib_row2 < logits_buf_rows_);

    int total_drafts = 0;
    int num_fork_items = 0;
    bool need_draft_logits = false;
    bool any_sam_proposal = false;
    std::vector<int32_t> slot_draft_off(static_cast<size_t>(num_slots), 0);
    std::vector<int32_t> slot_item_off(static_cast<size_t>(num_slots), 0);
    std::vector<int32_t> slot_fork_item_idx(static_cast<size_t>(num_slots), -1);
    int32_t slot0_fork_item_idx2 = -1;
    for (int s = 0; s < num_slots; ++s) {
        const auto& req = slots[s];
        out_slots[s].fork_sib_bonus_tok  = -1;
        out_slots[s].fork_sib_bonus_tok2 = -1;
        out_slots[s].fork_took_sib_idx   = -1;
        if (req.k_slot <= 0 || req.k_slot > kMaxSpecK ||
            req.verify_row_offset < 0 || req.verify_row_offset + req.k_slot + 1 > logits_buf_rows_ ||
            !std::isfinite(req.target_temp) || req.target_temp <= 0.0f) {
            if (err_out) *err_out = "Out-of-range slot request in verify_dspark_block_distributed";
            return false;
        }
        for (int j = 0; j < req.k_slot; ++j) {
            const uint8_t sk = req.sam_kind[j];
            if (sk != 0u) any_sam_proposal = true;
            if (sk != 2u) {
                need_draft_logits = true;
                if (req.draft_row_offset < 0 || req.draft_row_offset + j >= bv_draft_rows_cap_ ||
                    !std::isfinite(req.draft_temp) || req.draft_temp <= 0.0) {
                    if (err_out) *err_out = "Out-of-range neural draft row in verify_dspark_block_distributed";
                    return false;
                }
            }
        }
        if (req.fork_sib_row >= 0) {
            if (req.fork_sib_row >= logits_buf_rows_ ||
                req.fork_depth < 0 || req.fork_depth >= req.k_slot) {
                if (err_out) *err_out = "Out-of-range fork sibling request in verify_dspark_block_distributed";
                return false;
            }
            ++num_fork_items;
            if (s == 0 && sparse_ot_f2) {
                ++num_fork_items;
            }
        }
        slot_draft_off[static_cast<size_t>(s)] = total_drafts;
        slot_item_off[static_cast<size_t>(s)] = total_drafts + s;
        total_drafts += req.k_slot;
    }
    if (need_draft_logits && (!d_draft_logits_local_ || V_local != bv_draft_v_local_)) {
        if (err_out) *err_out = "Draft logits vocab shard mismatch in verify_dspark_block_distributed";
        return false;
    }
    const int total_block_items = total_drafts + num_slots;
    const int total_r2_items    = total_block_items + num_fork_items;
    constexpr int kSparseR2CandSlots = static_cast<int>(
        sizeof(ds41::ot_fork::ShardSparseForkR2Payload) / sizeof(ShardResidualCand));
    static_assert(kSparseR2CandSlots == 12, "ShardSparseForkR2Payload must be exactly 12 ShardResidualCand slots");
    const int r2_stride_cands = total_r2_items + (sparse_ot_active ? kSparseR2CandSlots : 0);

    const size_t r1_bytes_per_rank = static_cast<size_t>(2 * total_drafts) * sizeof(ShardLogSumExpTok);
    const size_t r2_bytes_per_rank = static_cast<size_t>(r2_stride_cands) * sizeof(ShardResidualCand);
    const bool can_comm_gpu_merge =
        gpu_merge_comm_ready(W, static_cast<bool>(comm_.allgather_decode_bytes),
                             comm_.allgather_decode_bytes_graph_capturable);
    const bool use_gpu_merge =
        (mode == SpecVerifyMode::Block) &&
        env_bv_gpu_merge() &&
        can_comm_gpu_merge &&
        (total_drafts <= 96) &&
        (W == 1 || (r1_bytes_per_rank <= 6144u && r2_bytes_per_rank <= 4096u));

    if (W > 1 && !comm_.allgather_host_small && !use_gpu_merge) {
        if (err_out) *err_out = "TP4 world_size > 1 requires comm_.allgather_host_small for block verification";
        return false;
    }
    if (!ensure_block_verify_scratch(0, std::max(total_drafts * 2, r2_stride_cands), V_local, err_out,
                                     use_gpu_merge ? num_slots : 0)) {
        return false;
    }

    // Pass 15P / 19A: Outer-scope staging vectors for async HFD update (guaranteed alive past stream sync!)
    std::vector<int32_t> hfd_u_sid, hfd_u_voff, hfd_u_doff, hfd_u_kn;
    std::vector<double>  hfd_u_itp, hfd_u_itq;
    using Slab = ds41::cert_p17c::BlockVerifyMetaSlab;
    const bool can_hfd = hfd_enabled() && s_aux_ && ev_hfd_bv_ready_ && ev_hfd_upd_done_ &&
        d_hfd_keys_ && d_hfd_bv_slot_ids_ && d_hfd_bv_v_off_ && d_hfd_bv_d_off_ &&
        d_hfd_bv_k_neural_ && d_hfd_bv_inv_tp_ && d_hfd_bv_inv_tq_ &&
        d_draft_logits_local_ && d_bv_r1_slots_ && d_bv_results_ &&
        num_slots <= cfg_.max_slots && V_local == hfd_bank_->view().V_local;
    auto prepare_hfd = [&](auto& meta) {
        return can_hfd && Slab::pack_hfd(meta, slots, num_slots, hfd_bank_->view().max_slots,
                                         hfd_keys_rows_cap_, bv_draft_rows_cap_);
    };
    struct HfdView {
        int32_t *slot_ids, *v_off, *d_off, *k_neural;
        double *inv_tp, *inv_tq;
    };
    auto schedule_hfd_async_update = [&](HfdView dev) {
        if (!check_cuda(cudaEventRecord(ev_hfd_bv_ready_, stream_), "record HFD ready", err_out) ||
            !check_cuda(cudaStreamWaitEvent(s_aux_, ev_hfd_bv_ready_, 0), "wait HFD ready", err_out))
            return false;
        const auto status = ds41::hfd::launch_hfd_update_from_block_verify_device(
            hfd_bank_->view(), dev.slot_ids, dev.v_off, dev.d_off, dev.inv_tp, dev.inv_tq,
            d_logits_local_, d_draft_logits_local_, d_bv_r1_slots_, d_bv_results_, d_hfd_keys_,
            num_slots, hfd_cfg_, s_aux_, dev.k_neural);
        if (!check_cuda(status, "launch HFD update", err_out) ||
            !check_cuda(cudaEventRecord(ev_hfd_upd_done_, s_aux_), "record HFD done", err_out)) {
            (void)cudaStreamSynchronize(s_aux_);
            return false;
        }
        hfd_upd_pending_ = true;
        return true;
    };
    auto schedule_unpacked_hfd = [&]() {
        if (!can_hfd) return true;
        hfd_u_sid.assign(static_cast<size_t>(num_slots), -1);
        hfd_u_voff.assign(static_cast<size_t>(num_slots), 0);
        hfd_u_doff.assign(static_cast<size_t>(num_slots), 0);
        hfd_u_kn.assign(static_cast<size_t>(num_slots), 0);
        hfd_u_itp.assign(static_cast<size_t>(num_slots), 1.0);
        hfd_u_itq.assign(static_cast<size_t>(num_slots), 1.0);
        HfdView host{hfd_u_sid.data(), hfd_u_voff.data(), hfd_u_doff.data(), hfd_u_kn.data(),
                     hfd_u_itp.data(), hfd_u_itq.data()};
        if (!prepare_hfd(host)) return true;
        const size_t n32 = static_cast<size_t>(num_slots) * sizeof(int32_t);
        const size_t n64 = static_cast<size_t>(num_slots) * sizeof(double);
        if (cudaMemcpyAsync(d_hfd_bv_slot_ids_, hfd_u_sid.data(), n32, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(d_hfd_bv_v_off_, hfd_u_voff.data(), n32, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(d_hfd_bv_d_off_, hfd_u_doff.data(), n32, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(d_hfd_bv_k_neural_, hfd_u_kn.data(), n32, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(d_hfd_bv_inv_tp_, hfd_u_itp.data(), n64, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(d_hfd_bv_inv_tq_, hfd_u_itq.data(), n64, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            if (err_out) *err_out = "H2D HFD slot metadata failed";
            return false;
        }
        return schedule_hfd_async_update({d_hfd_bv_slot_ids_, d_hfd_bv_v_off_, d_hfd_bv_d_off_,
                                          d_hfd_bv_k_neural_, d_hfd_bv_inv_tp_, d_hfd_bv_inv_tq_});
    };

    // Helper to execute a batch of residual/bonus items on GPU + tiny allgather (host-merge fallback & ultra-rare fallback)
    auto run_res_batch = [&](
        const std::vector<int32_t>& t_rows,
        const std::vector<int32_t>& d_rows,
        const std::vector<double>& inv_tp_v,
        const std::vector<double>& inv_tq_v,
        const std::vector<double>& log_w_v,
        const std::vector<double>& lzp_v,
        const std::vector<double>& lzq_v,
        const std::vector<uint64_t>& seeds_v,
        const std::vector<uint64_t>& pos_v,
        uint32_t bonus_dom,
        std::vector<double>& out_S,
        std::vector<int32_t>& out_tok,
        const std::vector<uint8_t>* sam_kind_v = nullptr,
        const std::vector<int32_t>* sam_tok_v = nullptr,
        const std::vector<double>* sam_alpha_v = nullptr,
        const std::vector<uint32_t>* bonus_dom_v = nullptr,
        const ds41::ot_fork::SparseForkSupport* sp_fork = nullptr,
        int sp_fork_item_idx = -1,
        ds41::ot_fork::MergedSparseForkR2State* out_sp_merged = nullptr
    ) -> bool {
        const int N = static_cast<int>(t_rows.size());
        if (N <= 0) return true;
        const bool pass_sam = (sam_kind_v && sam_tok_v && sam_alpha_v &&
                               static_cast<int>(sam_kind_v->size()) == N);
        const bool pass_bdom = (bonus_dom_v && static_cast<int>(bonus_dom_v->size()) == N);
        const bool do_sp = (sp_fork != nullptr && sp_fork->valid() &&
                            sp_fork_item_idx >= 0 && sp_fork_item_idx < N && out_sp_merged != nullptr);
        const int stride_cands = N + (do_sp ? kSparseR2CandSlots : 0);
        if (!check_cuda(cudaMemcpyAsync(d_bv_t_row_, t_rows.data(), static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D bv r2 t_row", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_d_row_, d_rows.data(), static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D bv r2 d_row", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_inv_tp_, inv_tp_v.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice, stream_), "H2D bv r2 inv_tp", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_inv_tq_, inv_tq_v.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice, stream_), "H2D bv r2 inv_tq", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_log_w_, log_w_v.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice, stream_), "H2D bv r2 log_w", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_logz_p_, lzp_v.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice, stream_), "H2D bv r2 logz_p", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_logz_q_, lzq_v.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice, stream_), "H2D bv r2 logz_q", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_seeds_, seeds_v.data(), static_cast<size_t>(N) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D bv r2 seeds", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_pos_, pos_v.data(), static_cast<size_t>(N) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D bv r2 pos", err_out)) {
            return false;
        }
        if (pass_sam) {
            if (!check_cuda(cudaMemcpyAsync(d_bv_r2_sam_kind_, sam_kind_v->data(), static_cast<size_t>(N) * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_), "H2D bv r2 sam_kind", err_out) ||
                !check_cuda(cudaMemcpyAsync(d_bv_r2_sam_tok_, sam_tok_v->data(), static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D bv r2 sam_tok", err_out) ||
                !check_cuda(cudaMemcpyAsync(d_bv_r2_sam_alpha_, sam_alpha_v->data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice, stream_), "H2D bv r2 sam_alpha", err_out)) {
                return false;
            }
        }
        if (pass_bdom) {
            if (!check_cuda(cudaMemcpyAsync(d_bv_r2_bonus_dom_, bonus_dom_v->data(), static_cast<size_t>(N) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_), "H2D bv r2 bonus_dom", err_out)) {
                return false;
            }
        }
        if (do_sp) {
            if (!check_cuda(cudaMemcpyAsync(d_bv_sparse_sup_, sp_fork, sizeof(ds41::ot_fork::SparseForkSupport), cudaMemcpyHostToDevice, stream_), "H2D bv r2 sparse_sup", err_out)) {
                return false;
            }
        }
        launch_sharded_residual_gumbel_argmax(
            d_logits_local_, d_draft_logits_local_,
            d_bv_t_row_, d_bv_d_row_,
            d_bv_inv_tp_, d_bv_inv_tq_, d_bv_log_w_, d_bv_logz_p_, d_bv_logz_q_,
            d_bv_seeds_, d_bv_pos_,
            d_bv_res_part_, d_bv_res_out_,
            N, V_local, vocab_off, stream_, bonus_dom, 8,
            pass_sam ? d_bv_r2_sam_kind_ : nullptr,
            pass_sam ? d_bv_r2_sam_tok_ : nullptr,
            pass_sam ? d_bv_r2_sam_alpha_ : nullptr,
            pass_bdom ? d_bv_r2_bonus_dom_ : nullptr);
        if (do_sp) {
            const uint8_t sk_f = pass_sam ? (*sam_kind_v)[static_cast<size_t>(sp_fork_item_idx)] : 0u;
            const int32_t st_f = pass_sam ? (*sam_tok_v)[static_cast<size_t>(sp_fork_item_idx)] : -1;
            const double  sa_f = pass_sam ? (*sam_alpha_v)[static_cast<size_t>(sp_fork_item_idx)] : 0.0;
            launch_sharded_sparse_fork_r2(
                d_logits_local_, d_draft_logits_local_,
                t_rows[static_cast<size_t>(sp_fork_item_idx)],
                d_rows[static_cast<size_t>(sp_fork_item_idx)],
                inv_tp_v[static_cast<size_t>(sp_fork_item_idx)],
                inv_tq_v[static_cast<size_t>(sp_fork_item_idx)],
                d_bv_log_w_ + sp_fork_item_idx,
                d_bv_logz_p_ + sp_fork_item_idx,
                d_bv_logz_q_ + sp_fork_item_idx,
                d_bv_sparse_sup_, sp_fork->num_L,
                seeds_v[static_cast<size_t>(sp_fork_item_idx)],
                pos_v[static_cast<size_t>(sp_fork_item_idx)],
                sk_f, st_f, sa_f,
                d_bv_sparse_part_,
                reinterpret_cast<ds41::ot_fork::ShardSparseForkR2Payload*>(d_bv_res_out_ + N),
                V_local, vocab_off, stream_, 8);
        }

        std::vector<ShardResidualCand> h_all(static_cast<size_t>(W) * static_cast<size_t>(stride_cands));
        if (tp_policy_.gpu_merge && !comm_.allgather_host_small && comm_.allgather_decode_bytes) {
            if (!comm_.allgather_decode_bytes(d_bv_res_out_, d_bv_all_res_,
                                              static_cast<size_t>(stride_cands) * sizeof(ShardResidualCand), stream_)) {
                if (err_out) *err_out = "TP4 allgather_decode_bytes failed in block verify fallback";
                return false;
            }
            if (!check_cuda(cudaMemcpyAsync(h_all.data(), d_bv_all_res_,
                                            static_cast<size_t>(W) * static_cast<size_t>(stride_cands) * sizeof(ShardResidualCand),
                                            cudaMemcpyDeviceToHost, stream_), "D2H bv fb all_res", err_out) ||
                !check_cuda(cudaStreamSynchronize(stream_), "sync bv fb", err_out)) {
                return false;
            }
            if (comm_.check_fault && !comm_.check_fault()) {
                if (err_out) *err_out = "TP4 comm fault detected in block verify fallback";
                return false;
            }
        } else {
            std::vector<ShardResidualCand> h_loc(static_cast<size_t>(stride_cands));
            if (!check_cuda(cudaMemcpyAsync(h_loc.data(), d_bv_res_out_,
                                            static_cast<size_t>(stride_cands) * sizeof(ShardResidualCand),
                                            cudaMemcpyDeviceToHost, stream_), "D2H bv res", err_out) ||
                !check_cuda(cudaStreamSynchronize(stream_), "sync bv round2", err_out)) {
                return false;
            }
            if (comm_.check_fault && !comm_.check_fault()) {
                if (err_out) *err_out = "TP4 comm fault detected in block verify round 2";
                return false;
            }
            if (W > 1) {
                const uint32_t seq = comm_seq_++;
                if (!comm_.allgather_host_small(h_loc.data(), h_all.data(),
                                                static_cast<size_t>(stride_cands) * sizeof(ShardResidualCand), seq)) {
                    if (err_out) *err_out = "TP4 allgather_host_small failed in block verify round 2";
                    return false;
                }
            } else {
                std::memcpy(h_all.data(), h_loc.data(), static_cast<size_t>(stride_cands) * sizeof(ShardResidualCand));
            }
        }

        out_S.assign(static_cast<size_t>(N), 0.0);
        out_tok.assign(static_cast<size_t>(N), -1);
        std::vector<ShardResidualCand> rsh(static_cast<size_t>(W));
        for (int i = 0; i < N; ++i) {
            for (int r = 0; r < W; ++r) {
                rsh[static_cast<size_t>(r)] = h_all[static_cast<size_t>(r) * stride_cands + i];
            }
            merge_residual_shards(rsh.data(), W, &out_S[static_cast<size_t>(i)], &out_tok[static_cast<size_t>(i)]);
        }
        if (do_sp) {
            std::vector<ds41::ot_fork::ShardSparseForkR2Payload> sp_sh(static_cast<size_t>(W));
            for (int r = 0; r < W; ++r) {
                const ShardResidualCand* p = &h_all[static_cast<size_t>(r) * stride_cands + N];
                std::memcpy(&sp_sh[static_cast<size_t>(r)], p, sizeof(ds41::ot_fork::ShardSparseForkR2Payload));
            }
            *out_sp_merged = ds41::ot_fork::merge_sparse_fork_r2_shards(sp_sh.data(), W, sp_fork->num_L);
        }
        return true;
    };

    // -------------------------------------------------------------------------
    // Pass 15P / 19A: Per-Slot `PB-Cert-BV` Stage 2 (SAM Mixture/PointMass + Fork Compatible!)
    //   Runs when Stage 1 (`launch_pb_cert_int8_o64_gemv`) populated `d_logits_local_` with `z_hat`!
    //   Fail-closed: any uncertified row/slot runs exact BF16 `mma.m16n8k16` fallback -> 0 / N bit diffs!
    // -------------------------------------------------------------------------
    if (!pb_cert_zhat_active_) {
        last_pb_cert_tel_.pb_cert_rows     = 0u;
        last_pb_cert_tel_.pb_fallback_rows = static_cast<uint64_t>(total_r2_items);
        if (!pb_cert_ready_) {
            last_pb_cert_tel_.pb_skip_reason = static_cast<uint32_t>(ds41::pb_cert::PbCertSkipReason::NotReady);
        } else if (mode != SpecVerifyMode::Block) {
            last_pb_cert_tel_.pb_skip_reason = static_cast<uint32_t>(ds41::pb_cert::PbCertSkipReason::ModeNotBlock);
        } else if (total_r2_items > ds41::pb_cert::kMaxSupportedM) {
            last_pb_cert_tel_.pb_skip_reason = static_cast<uint32_t>(ds41::pb_cert::PbCertSkipReason::MExceedsCap);
        } else {
            last_pb_cert_tel_.pb_skip_reason = static_cast<uint32_t>(ds41::pb_cert::PbCertSkipReason::UncertFallback);
        }
    }
    if (pb_cert_zhat_active_) {
        const int M_pbc = pb_cert_zhat_M_;
        const bool can_run_pbc_bv =
            pb_cert_ready_ &&
            use_gpu_merge &&
            (hw.dtype == ds41::pack::DTYPE_BF16) &&
            (V_local == pb_cert_head_.layout.V_local) &&
            (M_pbc > 0 && M_pbc <= ds41::pb_cert::kMaxSupportedM) &&
            (total_drafts > 0 && total_drafts <= ds41::pb_cert::kMaxSupportedM) &&
            (total_r2_items > 0 && total_r2_items <= Slab::items) &&
            (num_slots > 0 && num_slots <= ds41::pb_cert::kMaxSupportedM) &&
            // Stage 2 has one sibling per slot. Route sparse F=2 to the full verifier.
            !sparse_ot_f2 && d_pbc_r1_slots_ && h_pbc_r1_slots_;

        if (!can_run_pbc_bv) {
            last_pb_cert_tel_.pb_cert_rows     = 0u;
            last_pb_cert_tel_.pb_fallback_rows = static_cast<uint64_t>(total_r2_items);
            if (!pb_cert_ready_) {
                last_pb_cert_tel_.pb_skip_reason = static_cast<uint32_t>(ds41::pb_cert::PbCertSkipReason::NotReady);
            } else if (!use_gpu_merge || sparse_ot_f2) {
                last_pb_cert_tel_.pb_skip_reason = static_cast<uint32_t>(ds41::pb_cert::PbCertSkipReason::NoGpuMerge);
            } else if (M_pbc > ds41::pb_cert::kMaxSupportedM || total_drafts > ds41::pb_cert::kMaxSupportedM ||
                       total_r2_items > Slab::items) {
                last_pb_cert_tel_.pb_skip_reason = static_cast<uint32_t>(ds41::pb_cert::PbCertSkipReason::MExceedsCap);
            } else {
                last_pb_cert_tel_.pb_skip_reason = static_cast<uint32_t>(ds41::pb_cert::PbCertSkipReason::ScratchMissing);
            }
            if (M_pbc > 0 && hw.dtype == ds41::pack::DTYPE_BF16) {
                ds41::pb_cert::cuda::launch_pb_cert_fallback_bf16_rows(
                    d_x_norm_, static_cast<const __nv_bfloat16*>(hw.data),
                    nullptr, nullptr, d_logits_local_, nullptr,
                    M_pbc, V_local, kHiddenSize, stream_);
            }
            pb_cert_zhat_active_ = false;
            pb_cert_zhat_M_ = 0;
        } else {
            // Stage 2a. Stage directly in persistent pinned memory, including HFD.
            auto* host = reinterpret_cast<Slab*>(h_pbc_r1_slots_);
            auto* dev = reinterpret_cast<Slab*>(d_pbc_r1_slots_);
            auto* r1 = dev->r1 + (Slab::rows - num_slots);
            const auto* host_r1 = host->r1 + (Slab::rows - num_slots);
            if (!host->pack(slots, num_slots, M_pbc, total_drafts, total_r2_items)) {
                if (err_out) *err_out = "Invalid PB-Cert verification metadata";
                pb_cert_zhat_active_ = false;
                pb_cert_zhat_M_ = 0;
                return false;
            }
            const bool update_hfd = prepare_hfd(host->hfd);
            ds41::cert_p17c::cuda::VerifyMetaTransfer transfer(host, dev, stream_);
            if (!check_cuda(transfer.upload(), "H2D PB-Cert metadata", err_out)) {
                pb_cert_zhat_active_ = false;
                pb_cert_zhat_M_ = 0;
                return false;
            }

            // Stage 2b: Deduplicated Active-Set Exact BF16 Rescore (`mma.m16n8k16`, ascending-K `BINV=1`!)
            ds41::pb_cert::cuda::launch_pb_cert_rescore_active(
                d_x_norm_, static_cast<const __nv_bfloat16*>(hw.data), pb_cert_head_,
                d_pbc_x_rem_norm_, d_pbc_x_full_norm_, d_pbc_max_ub_ord_,
                dev->row_inv_tp, dev->row_draft_tok,
                d_logits_local_, d_pbc_exact_bitmap_,
                d_pbc_row_cut_hi_, d_pbc_row_cut_tie_, d_pbc_row_tie_budget_, d_pbc_row_tie_taken_,
                d_pbc_active_ids_, d_pbc_active_masks_, d_pbc_n_active_,
                M_pbc, vocab_off, ds41::pb_cert::kDefaultActiveCap, stream_,
                any_sam_proposal ? dev->row_sam_tok : nullptr,
                /*deterministic_active=*/(env_batch_invariant_exact() > 0));

            // Stage 2c: Round 1 Sharded Interval LSE(p) + Exact LSE(q) -> optional W=4 Ring AG -> R1 Merge
            ds41::pb_cert::cuda::launch_pb_cert_interval_lse(
                d_logits_local_, d_pbc_exact_bitmap_, pb_cert_head_,
                d_pbc_x_rem_norm_, d_pbc_x_full_norm_,
                dev->t_row, dev->tok_ids, dev->inv_tp,
                d_pbc_lse_part_, d_pbc_lse_out_, total_drafts, vocab_off, stream_);
            if (need_draft_logits) {
                launch_sharded_logsumexp_and_tok(
                    d_draft_logits_local_, dev->d_row, dev->tok_ids, dev->inv_tq,
                    d_bv_lse_part_, d_bv_lse_out_, total_drafts, V_local, vocab_off, stream_);
            }

            const ds41::pb_cert::ShardIntervalLseTok* d_p_lse_all = d_pbc_lse_out_;
            const ShardLogSumExpTok* d_q_lse_all = d_bv_lse_out_;
            if (tp_policy_.gpu_merge) {
                const size_t p_bytes = static_cast<size_t>(total_drafts) * sizeof(ds41::pb_cert::ShardIntervalLseTok);
                if (!comm_.allgather_decode_bytes(d_pbc_lse_out_, d_pbc_all_lse_, p_bytes, stream_)) {
                    pb_cert_zhat_active_ = false;
                    pb_cert_zhat_M_ = 0;
                    if (err_out) *err_out = "TP4 allgather_decode_bytes failed in PB-Cert-BV round 1 (p)";
                    return false;
                }
                d_p_lse_all = d_pbc_all_lse_;
                if (need_draft_logits) {
                    const size_t q_bytes = static_cast<size_t>(total_drafts) * sizeof(ShardLogSumExpTok);
                    if (!comm_.allgather_decode_bytes(d_bv_lse_out_, d_bv_all_lse_, q_bytes, stream_)) {
                        pb_cert_zhat_active_ = false;
                        pb_cert_zhat_M_ = 0;
                        if (err_out) *err_out = "TP4 allgather_decode_bytes failed in PB-Cert-BV round 1 (q)";
                        return false;
                    }
                    d_q_lse_all = d_bv_all_lse_;
                }
            }
            ds41::pb_cert::cuda::pb_cert_bv_merge_r1_kernel<<<num_slots, 32, 0, stream_>>>(
                d_p_lse_all, d_q_lse_all, dev->inv_tp, dev->inv_tq,
                dev->slot_seeds, dev->slot_base_pos,
                dev->slot_k, dev->slot_draft_off, dev->slot_item_off,
                r1,
                d_pbc_r2_log_w_lo_, d_pbc_r2_log_w_hi_,
                d_pbc_r2_logz_p_lo_, d_pbc_r2_logz_p_hi_, d_bv_logz_q_,
                num_slots, 0, total_drafts, W,
                any_sam_proposal ? dev->sam_kind : nullptr,
                any_sam_proposal ? dev->sam_tok : nullptr,
                any_sam_proposal ? dev->sam_alpha : nullptr,
                any_sam_proposal ? dev->tok_ids : nullptr);

            // Stage 2e: Round 2 Sharded Interval Residual + Bonus (+ Fork) Gumbel-Max -> optional W=4 Ring AG -> Certify
            ds41::pb_cert::cuda::launch_pb_cert_interval_residual_gumbel(
                d_logits_local_, d_pbc_exact_bitmap_, pb_cert_head_,
                d_pbc_x_rem_norm_, d_pbc_x_full_norm_, d_draft_logits_local_,
                dev->r2_t_row, dev->r2_d_row,
                dev->r2_inv_tp, dev->r2_inv_tq,
                d_pbc_r2_log_w_lo_, d_pbc_r2_log_w_hi_,
                d_pbc_r2_logz_p_lo_, d_pbc_r2_logz_p_hi_, d_bv_logz_q_,
                dev->seeds, dev->pos,
                d_pbc_cand_part_, d_pbc_cand_out_,
                total_r2_items, vocab_off, stream_, kDomainVerifyBonus, 0,
                any_sam_proposal ? dev->r2_sam_kind : nullptr,
                any_sam_proposal ? dev->r2_sam_tok : nullptr,
                any_sam_proposal ? dev->r2_sam_alpha : nullptr);

            const ds41::pb_cert::ShardIntervalCand* d_cand_all = d_pbc_cand_out_;
            if (tp_policy_.gpu_merge) {
                const size_t c_bytes = static_cast<size_t>(total_r2_items) * sizeof(ds41::pb_cert::ShardIntervalCand);
                if (!comm_.allgather_decode_bytes(d_pbc_cand_out_, d_pbc_all_cands_, c_bytes, stream_)) {
                    pb_cert_zhat_active_ = false;
                    pb_cert_zhat_M_ = 0;
                    if (err_out) *err_out = "TP4 allgather_decode_bytes failed in PB-Cert-BV round 2";
                    return false;
                }
                d_cand_all = d_pbc_all_cands_;
            }
            ds41::pb_cert::cuda::pb_cert_bv_merge_r2_certify_kernel<<<num_slots, 32, 0, stream_>>>(
                r1, d_cand_all, dev->slot_item_off, dev->r2_t_row,
                dev->results, dev->uncert_row_mask, &dev->any_uncert,
                num_slots, 0, total_r2_items, W,
                (num_fork_items > 0) ? dev->slot_fork_item_idx : nullptr,
                (num_fork_items > 0) ? dev->slot_fork_depth : nullptr,
                (num_fork_items > 0) ? dev->slot_fork_alt_tok : nullptr);

            // Bridge certified (and bonus-only uncert!) PB-Cert-BV outputs -> HFD async update on s_aux_ BEFORE D2H + sync!
            if (update_hfd) {
                rt_pbc_to_hfd_bv_bridge_kernel<<<num_slots, 32, 0, stream_>>>(
                    r1, dev->results, d_bv_r1_slots_, d_bv_results_, num_slots);
                if (!check_cuda(cudaPeekAtLastError(), "PB-Cert HFD bridge", err_out) ||
                    !schedule_hfd_async_update({dev->hfd.slot_ids, dev->hfd.v_off, dev->hfd.d_off,
                                                dev->hfd.k_neural, dev->hfd.inv_tp, dev->hfd.inv_tq})) {
                    pb_cert_zhat_active_ = false;
                    pb_cert_zhat_M_ = 0;
                    return false;
                }
            }

            if (!check_cuda(transfer.download(num_slots), "D2H PB-Cert results", err_out) ||
                !check_cuda(transfer.finish(), "sync pbc stage2", err_out)) {
                pb_cert_zhat_active_ = false;
                pb_cert_zhat_M_ = 0;
                return false;
            }
            if (comm_.check_fault && !comm_.check_fault()) {
                pb_cert_zhat_active_ = false;
                pb_cert_zhat_M_ = 0;
                if (err_out) *err_out = "TP4 comm/ring fault detected after PB-Cert-BV sync";
                return false;
            }

            auto fill_pbc_slot_meta = [&](int s) {
                const auto& r1  = host_r1[s];
                const int k_b   = slots[s].k_slot;
                for (int j = 0; j <= kMaxSpecK; ++j) {
                    out_slots[s].w[j] = (j <= k_b) ? (0.5 * (r1.w_lo[j] + r1.w_hi[j])) : 0.0;
                }
                for (int j = 0; j < kMaxSpecK; ++j) {
                    const double wn = (j < k_b) ? (0.5 * (r1.w_lo[j + 1] + r1.w_hi[j + 1])) : 1.0;
                    out_slots[s].residual_mass[j] = (j < k_b) ? std::max(0.0, std::min(1.0, 1.0 - wn)) : 0.0;
                }
            };

            if (host->any_uncert == 0) {
                for (int s = 0; s < num_slots; ++s) {
                    out_slots[s].accepted_drafts    = host->results[s].accepted_count;
                    out_slots[s].final_token        = host->results[s].emitted_token;
                    out_slots[s].fork_sib_bonus_tok = host->results[s].fork_sib_bonus_tok;
                    fill_pbc_slot_meta(s);
                }
                last_pb_cert_tel_.pb_cert_rows     = static_cast<uint64_t>(total_r2_items);
                last_pb_cert_tel_.pb_fallback_rows = 0u;
                last_pb_cert_tel_.pb_skip_reason   = static_cast<uint32_t>(ds41::pb_cert::PbCertSkipReason::None);
                pb_cert_zhat_active_ = false;
                pb_cert_zhat_M_ = 0;
                return true;
            }

            // Stage 3: Rare (~4%-7%) Per-Row Fail-Closed Exact BF16 Fallback on Uncertified Rows ONLY!
            if (hfd_upd_pending_ && ev_hfd_upd_done_ != nullptr) {
                if (!check_cuda(cudaStreamWaitEvent(stream_, ev_hfd_upd_done_, 0),
                                "wait HFD before PB-Cert fallback", err_out)) return false;
                hfd_upd_pending_ = false;
            }
            ds41::pb_cert::cuda::launch_pb_cert_fallback_bf16_rows(
                d_x_norm_, static_cast<const __nv_bfloat16*>(hw.data),
                dev->uncert_row_mask, &dev->any_uncert,
                d_logits_local_, d_pbc_exact_bitmap_,
                M_pbc, V_local, kHiddenSize, stream_);
            pb_cert_zhat_active_ = false;
            pb_cert_zhat_M_ = 0;

            std::vector<int> bonus_fb_slots;
            std::vector<int> fork_bonus_fb_slots;
            std::vector<int> full_fb_slots;
            std::vector<BlockVerifySlotReq> full_fb_reqs;
            uint64_t cert_rows_step = 0u;
            uint64_t fb_rows_step   = 0u;
            for (int s = 0; s < num_slots; ++s) {
                const auto& res = host->results[s];
                const uint64_t slot_rows = static_cast<uint64_t>(slots[s].k_slot + 1 + ((slots[s].fork_sib_row >= 0) ? 1 : 0));
                if (res.certified != 0 && res.emitted_token >= 0) {
                    out_slots[s].accepted_drafts    = res.accepted_count;
                    out_slots[s].final_token        = res.emitted_token;
                    out_slots[s].fork_sib_bonus_tok = res.fork_sib_bonus_tok;
                    fill_pbc_slot_meta(s);
                    cert_rows_step += slot_rows;
                } else if (res.bonus_only_uncert == 2) {
                    // Primary certified; ONLY hit fork sibling bonus row needs BF16 fallback!
                    out_slots[s].accepted_drafts    = res.accepted_count;
                    out_slots[s].final_token        = res.emitted_token;
                    out_slots[s].fork_sib_bonus_tok = -1;
                    fill_pbc_slot_meta(s);
                    fork_bonus_fb_slots.push_back(s);
                    cert_rows_step += (slot_rows > 1u) ? (slot_rows - 1u) : 0u;
                    fb_rows_step   += 1u;
                } else if (res.bonus_only_uncert == 1) {
                    out_slots[s].accepted_drafts    = slots[s].k_slot;
                    out_slots[s].final_token        = -1;
                    out_slots[s].fork_sib_bonus_tok = -1;
                    fill_pbc_slot_meta(s);
                    bonus_fb_slots.push_back(s);
                    cert_rows_step += (slot_rows > 1u) ? (slot_rows - 1u) : 0u;
                    fb_rows_step   += 1u;
                } else {
                    full_fb_slots.push_back(s);
                    full_fb_reqs.push_back(slots[s]);
                    fb_rows_step += slot_rows;
                }
            }

            if (!bonus_fb_slots.empty()) {
                const size_t nb = bonus_fb_slots.size();
                std::vector<int32_t>  bt(nb), bd(nb, -1);
                std::vector<double>   bitp(nb), bitq(nb, 1.0), blw(nb, 0.0), blzp(nb, 0.0), blzq(nb, 0.0);
                std::vector<uint64_t> bsd(nb), bps(nb);
                for (size_t i = 0; i < nb; ++i) {
                    const int s = bonus_fb_slots[i];
                    const int k_b = slots[s].k_slot;
                    bt[i]   = slots[s].verify_row_offset + k_b;
                    bitp[i] = 1.0 / static_cast<double>(slots[s].target_temp);
                    bsd[i]  = slots[s].seed;
                    bps[i]  = slots[s].base_pos + static_cast<uint64_t>(k_b);
                }
                std::vector<double> bS;
                std::vector<int32_t> btok;
                if (!run_res_batch(bt, bd, bitp, bitq, blw, blzp, blzq, bsd, bps,
                                   kDomainVerifyBonus, bS, btok)) {
                    return false;
                }
                for (size_t i = 0; i < nb; ++i) {
                    out_slots[bonus_fb_slots[i]].final_token = btok[i];
                }
            }

            if (!fork_bonus_fb_slots.empty()) {
                const size_t nf = fork_bonus_fb_slots.size();
                std::vector<int32_t>  ft(nf), fd(nf, -1);
                std::vector<double>   fitp(nf), fitq(nf, 1.0), flw(nf, 0.0), flzp(nf, 0.0), flzq(nf, 0.0);
                std::vector<uint64_t> fsd(nf), fps(nf);
                for (size_t i = 0; i < nf; ++i) {
                    const int s = fork_bonus_fb_slots[i];
                    ft[i]   = slots[s].fork_sib_row;
                    fitp[i] = 1.0 / static_cast<double>(slots[s].target_temp);
                    fsd[i]  = slots[s].seed;
                    fps[i]  = slots[s].base_pos + static_cast<uint64_t>(slots[s].fork_depth + 1);
                }
                std::vector<double> fS;
                std::vector<int32_t> ftok;
                if (!run_res_batch(ft, fd, fitp, fitq, flw, flzp, flzq, fsd, fps,
                                   kDomainVerifyBonus, fS, ftok)) {
                    return false;
                }
                for (size_t i = 0; i < nf; ++i) {
                    out_slots[fork_bonus_fb_slots[i]].fork_sib_bonus_tok = ftok[i];
                }
            }

            if (!full_fb_reqs.empty()) {
                std::vector<BlockVerifySlotOut> full_fb_outs(full_fb_reqs.size());
                if (!verify_dspark_block_impl(
                        mode, full_fb_reqs.data(), static_cast<int>(full_fb_reqs.size()),
                        full_fb_outs.data(), err_out, nullptr)) {
                    return false;
                }
                for (size_t i = 0; i < full_fb_slots.size(); ++i) {
                    out_slots[full_fb_slots[i]] = full_fb_outs[i];
                }
            }
            // Restore exact Stage 2+3 per-row counts after any recursive full_fb call
            last_pb_cert_tel_.pb_cert_rows     = cert_rows_step;
            last_pb_cert_tel_.pb_fallback_rows = fb_rows_step;
            last_pb_cert_tel_.pb_skip_reason   = static_cast<uint32_t>(
                (fb_rows_step > 0u) ? ds41::pb_cert::PbCertSkipReason::UncertFallback
                                    : ds41::pb_cert::PbCertSkipReason::None);
            return true;
        }
    }

    // -------------------------------------------------------------------------
    // Round 1 input preparation (shared by GPU-resident & host-merge paths)
    // -------------------------------------------------------------------------
    std::vector<int32_t> h_t_row(static_cast<size_t>(total_drafts));
    std::vector<int32_t> h_d_row(static_cast<size_t>(total_drafts));
    std::vector<int32_t> h_tok_ids(static_cast<size_t>(total_drafts));
    std::vector<uint8_t> h_sam_kind(static_cast<size_t>(total_drafts), 0u);
    std::vector<int32_t> h_sam_tok(static_cast<size_t>(total_drafts), -1);
    std::vector<double>  h_sam_alpha(static_cast<size_t>(total_drafts), 0.0);
    std::vector<double>  h_inv_tp(static_cast<size_t>(total_drafts));
    std::vector<double>  h_inv_tq(static_cast<size_t>(total_drafts));

    int idx = 0;
    for (int s = 0; s < num_slots; ++s) {
        const auto& req = slots[s];
        const double inv_tp = 1.0 / static_cast<double>(req.target_temp);
        const double inv_tq = (std::isfinite(req.draft_temp) && req.draft_temp > 0.0)
            ? (1.0 / static_cast<double>(req.draft_temp))
            : inv_tp;
        for (int j = 0; j < req.k_slot; ++j, ++idx) {
            const uint8_t sk = req.sam_kind[j];
            h_t_row[static_cast<size_t>(idx)] = req.verify_row_offset + j;
            h_d_row[static_cast<size_t>(idx)] = (sk == 2u) ? -2 : (req.draft_row_offset + j);
            h_tok_ids[static_cast<size_t>(idx)] = req.draft_tokens[j];
            h_sam_kind[static_cast<size_t>(idx)] = sk;
            h_sam_tok[static_cast<size_t>(idx)] = req.sam_tok[j];
            h_sam_alpha[static_cast<size_t>(idx)] = req.sam_alpha[j];
            h_inv_tp[static_cast<size_t>(idx)] = inv_tp;
            h_inv_tq[static_cast<size_t>(idx)] = inv_tq;
        }
    }

    if (!check_cuda(cudaMemcpyAsync(d_bv_t_row_, h_t_row.data(), static_cast<size_t>(total_drafts) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D bv t_row", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_bv_d_row_, h_d_row.data(), static_cast<size_t>(total_drafts) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D bv d_row", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_bv_tok_ids_, h_tok_ids.data(), static_cast<size_t>(total_drafts) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D bv tok_ids", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_bv_inv_tp_, h_inv_tp.data(), static_cast<size_t>(total_drafts) * sizeof(double), cudaMemcpyHostToDevice, stream_), "H2D bv inv_tp", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_bv_inv_tq_, h_inv_tq.data(), static_cast<size_t>(total_drafts) * sizeof(double), cudaMemcpyHostToDevice, stream_), "H2D bv inv_tq", err_out)) {
        return false;
    }
    if (any_sam_proposal) {
        if (!check_cuda(cudaMemcpyAsync(d_bv_sam_kind_, h_sam_kind.data(), static_cast<size_t>(total_drafts) * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_), "H2D bv sam_kind", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_sam_tok_, h_sam_tok.data(), static_cast<size_t>(total_drafts) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D bv sam_tok", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_sam_alpha_, h_sam_alpha.data(), static_cast<size_t>(total_drafts) * sizeof(double), cudaMemcpyHostToDevice, stream_), "H2D bv sam_alpha", err_out)) {
            return false;
        }
    }

    std::vector<int> fallback_slots;

    // -------------------------------------------------------------------------
    // Pass 12H: GPU-Resident 2-Round Distributed Block Verify (`DS41_BV_GPU_MERGE=1`)
    //   ZERO host round-trips between Round 1 & Round 2!
    //   Round 1 LSE -> comm_.allgather_decode_bytes -> bv_merge4_lse_compute_w ->
    //   Round 2 Residual+Bonus -> comm_.allgather_decode_bytes -> bv_merge4_choose_depth_and_token ->
    //   ONE single tiny pinned D2H of `[num_slots]` DeviceBlockVerifyResult + ONE stream sync!
    // -------------------------------------------------------------------------
    if (use_gpu_merge) {
        std::vector<uint64_t> h_slot_seeds(static_cast<size_t>(num_slots));
        std::vector<uint64_t> h_slot_base_pos(static_cast<size_t>(num_slots));
        std::vector<int32_t>  h_slot_k(static_cast<size_t>(num_slots));

        std::vector<int32_t>  r2_t;     r2_t.reserve(static_cast<size_t>(total_r2_items));
        std::vector<int32_t>  r2_d;     r2_d.reserve(static_cast<size_t>(total_r2_items));
        std::vector<uint8_t>  r2_sk;    r2_sk.reserve(static_cast<size_t>(total_r2_items));
        std::vector<int32_t>  r2_st;    r2_st.reserve(static_cast<size_t>(total_r2_items));
        std::vector<double>   r2_sa;    r2_sa.reserve(static_cast<size_t>(total_r2_items));
        std::vector<double>   r2_itp;   r2_itp.reserve(static_cast<size_t>(total_r2_items));
        std::vector<double>   r2_itq;   r2_itq.reserve(static_cast<size_t>(total_r2_items));
        std::vector<uint64_t> r2_sd;    r2_sd.reserve(static_cast<size_t>(total_r2_items));
        std::vector<uint64_t> r2_ps;    r2_ps.reserve(static_cast<size_t>(total_r2_items));
        std::vector<uint32_t> r2_bdom;  r2_bdom.reserve(static_cast<size_t>(total_r2_items));

        for (int s = 0; s < num_slots; ++s) {
            const auto& req = slots[s];
            h_slot_seeds[static_cast<size_t>(s)]    = req.seed;
            h_slot_base_pos[static_cast<size_t>(s)] = req.base_pos;
            h_slot_k[static_cast<size_t>(s)]        = req.k_slot;
            const double inv_tp = 1.0 / static_cast<double>(req.target_temp);
            const double inv_tq = (std::isfinite(req.draft_temp) && req.draft_temp > 0.0)
                ? (1.0 / static_cast<double>(req.draft_temp))
                : inv_tp;
            for (int j = 0; j < req.k_slot; ++j) {
                const uint8_t sk = req.sam_kind[j];
                r2_t.push_back(req.verify_row_offset + j);
                r2_d.push_back((sk == 2u) ? -2 : (req.draft_row_offset + j));
                r2_sk.push_back(sk);
                r2_st.push_back(req.sam_tok[j]);
                r2_sa.push_back(req.sam_alpha[j]);
                r2_itp.push_back(inv_tp);
                r2_itq.push_back(inv_tq);
                r2_sd.push_back(req.seed);
                r2_ps.push_back(req.base_pos + static_cast<uint64_t>(j));
                r2_bdom.push_back(kDomainVerifyBonus);
            }
            // Bonus row j = k_slot
            r2_t.push_back(req.verify_row_offset + req.k_slot);
            r2_d.push_back(-1);
            r2_sk.push_back(0u);
            r2_st.push_back(-1);
            r2_sa.push_back(0.0);
            r2_itp.push_back(inv_tp);
            r2_itq.push_back(inv_tq);
            r2_sd.push_back(req.seed);
            r2_ps.push_back(req.base_pos + static_cast<uint64_t>(req.k_slot));
            r2_bdom.push_back(kDomainVerifyBonus);
        }
        // Pass 15J / 19D: Append sibling bonus item(s) (F = 1 or F = 2) with disjoint Philox domains
        // in the EXACT SAME Round-2 kernel & AllGather (ZERO extra RoCE hops!).
        for (int s = 0; s < num_slots; ++s) {
            const auto& req = slots[s];
            if (req.fork_sib_row >= 0) {
                const double inv_tp_f = 1.0 / static_cast<double>(req.target_temp);
                const double inv_tq_f = (std::isfinite(req.draft_temp) && req.draft_temp > 0.0)
                    ? (1.0 / static_cast<double>(req.draft_temp)) : inv_tp_f;
                slot_fork_item_idx[static_cast<size_t>(s)] = static_cast<int32_t>(r2_t.size());
                r2_t.push_back(req.fork_sib_row);
                r2_d.push_back(-1);
                r2_sk.push_back(0u);
                r2_st.push_back(-1);
                r2_sa.push_back(0.0);
                r2_itp.push_back(inv_tp_f);
                r2_itq.push_back(inv_tq_f);
                r2_sd.push_back(req.seed);
                r2_ps.push_back(req.base_pos + static_cast<uint64_t>(req.fork_depth + 1));
                r2_bdom.push_back(sparse_ot_active ? ds41::ot_fork::kDomainSparseSib1B : kDomainVerifyBonus);
                if (s == 0 && sparse_ot_f2) {
                    slot0_fork_item_idx2 = static_cast<int32_t>(r2_t.size());
                    r2_t.push_back(req.fork_sib_row2);
                    r2_d.push_back(-1);
                    r2_sk.push_back(0u);
                    r2_st.push_back(-1);
                    r2_sa.push_back(0.0);
                    r2_itp.push_back(inv_tp_f);
                    r2_itq.push_back(inv_tq_f);
                    r2_sd.push_back(req.seed);
                    r2_ps.push_back(req.base_pos + static_cast<uint64_t>(req.fork_depth + 1));
                    r2_bdom.push_back(ds41::ot_fork::kDomainSparseSib2B);
                }
            }
        }

        if (!check_cuda(cudaMemcpyAsync(d_bv_slot_seeds_, h_slot_seeds.data(), static_cast<size_t>(num_slots) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D bv slot_seeds", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_slot_base_pos_, h_slot_base_pos.data(), static_cast<size_t>(num_slots) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D bv slot_base_pos", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_slot_k_, h_slot_k.data(), static_cast<size_t>(num_slots) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D bv slot_k", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_slot_draft_off_, slot_draft_off.data(), static_cast<size_t>(num_slots) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D bv slot_draft_off", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_slot_item_off_, slot_item_off.data(), static_cast<size_t>(num_slots) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D bv slot_item_off", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_slot_fork_item_idx_, slot_fork_item_idx.data(), static_cast<size_t>(num_slots) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D bv slot_fork_item_idx", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_r2_t_row_, r2_t.data(), static_cast<size_t>(total_r2_items) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D bv gpu r2 t_row", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_r2_d_row_, r2_d.data(), static_cast<size_t>(total_r2_items) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D bv gpu r2 d_row", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_r2_inv_tp_, r2_itp.data(), static_cast<size_t>(total_r2_items) * sizeof(double), cudaMemcpyHostToDevice, stream_), "H2D bv gpu r2 inv_tp", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_r2_inv_tq_, r2_itq.data(), static_cast<size_t>(total_r2_items) * sizeof(double), cudaMemcpyHostToDevice, stream_), "H2D bv gpu r2 inv_tq", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_seeds_, r2_sd.data(), static_cast<size_t>(total_r2_items) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D bv gpu r2 seeds", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_bv_pos_, r2_ps.data(), static_cast<size_t>(total_r2_items) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D bv gpu r2 pos", err_out)) {
            return false;
        }
        if (any_sam_proposal) {
            if (!check_cuda(cudaMemcpyAsync(d_bv_r2_sam_kind_, r2_sk.data(), static_cast<size_t>(total_r2_items) * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_), "H2D bv gpu r2 sam_kind", err_out) ||
                !check_cuda(cudaMemcpyAsync(d_bv_r2_sam_tok_, r2_st.data(), static_cast<size_t>(total_r2_items) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D bv gpu r2 sam_tok", err_out) ||
                !check_cuda(cudaMemcpyAsync(d_bv_r2_sam_alpha_, r2_sa.data(), static_cast<size_t>(total_r2_items) * sizeof(double), cudaMemcpyHostToDevice, stream_), "H2D bv gpu r2 sam_alpha", err_out)) {
                return false;
            }
        }
        if (sparse_ot_active) {
            if (!check_cuda(cudaMemcpyAsync(d_bv_r2_bonus_dom_, r2_bdom.data(), static_cast<size_t>(total_r2_items) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_), "H2D bv gpu r2 bonus_dom", err_out) ||
                !check_cuda(cudaMemcpyAsync(d_bv_sparse_sup_, sparse_fork, sizeof(ds41::ot_fork::SparseForkSupport), cudaMemcpyHostToDevice, stream_), "H2D bv gpu sparse_sup", err_out)) {
                return false;
            }
        }

        // Round 1 (100% GPU-resident): Sharded LSE(p, q) -> 1-CTA Ring AG -> GPU FP64 merge & w[0..K]
        launch_sharded_logsumexp_pair(
            d_logits_local_, d_draft_logits_local_,
            d_bv_t_row_, d_bv_d_row_, d_bv_tok_ids_, d_bv_inv_tp_, d_bv_inv_tq_,
            d_bv_lse_part_, d_bv_lse_out_, total_drafts, V_local, vocab_off, stream_);
        const ShardLogSumExpTok* d_lse_merged = d_bv_lse_out_;
        if (tp_policy_.gpu_merge) {
            if (!comm_.allgather_decode_bytes(d_bv_lse_out_, d_bv_all_lse_, r1_bytes_per_rank, stream_)) {
                if (err_out) *err_out = "TP4 allgather_decode_bytes failed in GPU block verify round 1";
                return false;
            }
            d_lse_merged = d_bv_all_lse_;
        }
        launch_bv_merge4_lse_compute_w(
            d_lse_merged, d_bv_inv_tp_, d_bv_inv_tq_,
            d_bv_slot_seeds_, d_bv_slot_base_pos_,
            d_bv_slot_k_, d_bv_slot_draft_off_, d_bv_slot_item_off_,
            d_bv_r1_slots_, d_bv_log_w_, d_bv_logz_p_, d_bv_logz_q_,
            num_slots, 0, total_drafts, W, stream_,
            any_sam_proposal ? d_bv_sam_kind_ : nullptr,
            any_sam_proposal ? d_bv_sam_tok_ : nullptr,
            any_sam_proposal ? d_bv_sam_alpha_ : nullptr,
            any_sam_proposal ? d_bv_tok_ids_ : nullptr);

        // Round 2 (100% GPU-resident, ZERO host sync, ZERO Round-3 RoCE!):
        //   When sparse_ot_active, Pass 19D piggybacks 288 B ShardSparseForkR2Payload on d_bv_res_out_.
        //   Otherwise, Pass 19C piggybacks 10 FP64 analytical moments + exact p_target(s_j) on R2 AG!
        const size_t r2_piggy_bytes =
            static_cast<size_t>(total_r2_items) * sizeof(ds41::propcal_p19c::R2PiggybackPacket);
        bool collect_p19c_r2 =
            (!sparse_ot_active) &&
            p19c_5x4_active_ && p19c_online_moments_ &&
            (d_p19c_base_b_ != nullptr) && (d_p19c_mk_m_ != nullptr) &&
            (p19c_bm_v_local_ == V_local) &&
            (W == 1 || r2_piggy_bytes <= 6144u);
        if (collect_p19c_r2) {
            if (!ensure_p19c_r2_scratch(total_r2_items, err_out)) {
                collect_p19c_r2 = false;
            }
        }
        launch_sharded_residual_gumbel_argmax(
            d_logits_local_, d_draft_logits_local_,
            d_bv_r2_t_row_, d_bv_r2_d_row_,
            d_bv_r2_inv_tp_, d_bv_r2_inv_tq_,
            d_bv_log_w_, d_bv_logz_p_, d_bv_logz_q_,
            d_bv_seeds_, d_bv_pos_,
            d_bv_res_part_, d_bv_res_out_,
            total_r2_items, V_local, vocab_off, stream_, kDomainVerifyBonus, 8,
            any_sam_proposal ? d_bv_r2_sam_kind_ : nullptr,
            any_sam_proposal ? d_bv_r2_sam_tok_ : nullptr,
            any_sam_proposal ? d_bv_r2_sam_alpha_ : nullptr,
            sparse_ot_active ? d_bv_r2_bonus_dom_ : nullptr,
            collect_p19c_r2 ? d_p19c_base_b_ : nullptr,
            collect_p19c_r2 ? d_p19c_mk_m_ : nullptr,
            collect_p19c_r2 ? d_p19c_mom_part_ : nullptr,
            collect_p19c_r2 ? d_p19c_psam_part_ : nullptr,
            collect_p19c_r2 ? d_p19c_r2_piggy_out_ : nullptr);
        if (sparse_ot_active) {
            const int jf = sparse_fork->fork_depth;
            const int sp_item_idx = slot_item_off[0] + jf;
            const uint8_t sk_f = slots[0].sam_kind[jf];
            const double inv_tp_0 = 1.0 / static_cast<double>(slots[0].target_temp);
            const double inv_tq_0 = (std::isfinite(slots[0].draft_temp) && slots[0].draft_temp > 0.0)
                ? (1.0 / static_cast<double>(slots[0].draft_temp)) : inv_tp_0;
            launch_sharded_sparse_fork_r2(
                d_logits_local_, d_draft_logits_local_,
                slots[0].verify_row_offset + jf,
                (sk_f == 2u) ? -2 : (slots[0].draft_row_offset + jf),
                inv_tp_0, inv_tq_0,
                d_bv_log_w_ + sp_item_idx,
                d_bv_logz_p_ + sp_item_idx,
                d_bv_logz_q_ + sp_item_idx,
                d_bv_sparse_sup_, sparse_fork->num_L,
                slots[0].seed, slots[0].base_pos + static_cast<uint64_t>(jf),
                sk_f, slots[0].sam_tok[jf], slots[0].sam_alpha[jf],
                d_bv_sparse_part_,
                reinterpret_cast<ds41::ot_fork::ShardSparseForkR2Payload*>(d_bv_res_out_ + total_r2_items),
                V_local, vocab_off, stream_, 8);
        }
        const ShardResidualCand* d_res_merged = d_bv_res_out_;
        if (collect_p19c_r2) {
            const ds41::propcal_p19c::R2PiggybackPacket* d_piggy_src = d_p19c_r2_piggy_out_;
            if (tp_policy_.gpu_merge) {
                if (!comm_.allgather_decode_bytes(d_p19c_r2_piggy_out_, d_p19c_r2_piggy_all_, r2_piggy_bytes, stream_)) {
                    if (err_out) *err_out = "TP4 allgather_decode_bytes failed in GPU block verify round 2 (Pass 19C piggyback)";
                    return false;
                }
                d_piggy_src = d_p19c_r2_piggy_all_;
            }
            const int ub = (total_r2_items + 63) / 64;
            bv_unpack_r2_piggyback_kernel<<<ub, 64, 0, stream_>>>(
                d_piggy_src,
                tp_policy_.gpu_merge ? d_bv_all_res_ : nullptr,
                d_p19c_merged_mom_, d_p19c_merged_psam_,
                total_r2_items, W);
            if (tp_policy_.gpu_merge) {
                d_res_merged = d_bv_all_res_;
            }
        } else if (tp_policy_.gpu_merge) {
            if (!comm_.allgather_decode_bytes(d_bv_res_out_, d_bv_all_res_, r2_bytes_per_rank, stream_)) {
                if (err_out) *err_out = "TP4 allgather_decode_bytes failed in GPU block verify round 2";
                return false;
            }
            d_res_merged = d_bv_all_res_;
        }
        launch_bv_merge4_choose_depth_and_token(
            d_bv_r1_slots_, d_res_merged, d_bv_slot_item_off_,
            d_bv_results_, num_slots, 0, r2_stride_cands, W, stream_, d_bv_slot_fork_item_idx_);
        if (sparse_ot_active) {
            launch_bv_merge4_sparse_ot_fork_decision(
                d_bv_results_, d_res_merged, d_bv_sparse_sup_, d_bv_sparse_dec_,
                slots[0].seed, slots[0].base_pos,
                slot_fork_item_idx[0], slot0_fork_item_idx2,
                total_r2_items, r2_stride_cands, W, stream_);
        }

        // Pass 15P: Async HFD-1214 update on s_aux_ right after BlockVerify GPU decision BEFORE D2H + sync!
        if (!schedule_unpacked_hfd()) return false;

        // ONE single tiny pinned D2H + ONE stream sync for BOTH rounds (and Sparse-OT decision)!
        if (!check_cuda(cudaMemcpyAsync(h_bv_results_, d_bv_results_,
                                        static_cast<size_t>(num_slots) * sizeof(DeviceBlockVerifyResult),
                                        cudaMemcpyDeviceToHost, stream_), "D2H bv gpu results", err_out)) {
            return false;
        }
        if (sparse_ot_active) {
            if (!check_cuda(cudaMemcpyAsync(h_bv_sparse_dec_, d_bv_sparse_dec_,
                                            sizeof(ds41::ot_fork::SparseOtForkDecision),
                                            cudaMemcpyDeviceToHost, stream_), "D2H bv gpu sparse_dec", err_out)) {
                return false;
            }
        }
        if ((collect_p19c_r2 &&
             (!check_cuda(cudaMemcpyAsync(h_p19c_merged_mom_, d_p19c_merged_mom_,
                                          static_cast<size_t>(total_r2_items) * sizeof(ds41::propcal_p19c::PropCalMomentsShard),
                                          cudaMemcpyDeviceToHost, stream_), "D2H p19c merged moments", err_out) ||
              !check_cuda(cudaMemcpyAsync(h_p19c_merged_psam_, d_p19c_merged_psam_,
                                          static_cast<size_t>(total_r2_items) * sizeof(double),
                                          cudaMemcpyDeviceToHost, stream_), "D2H p19c merged psam", err_out))) ||
            !check_cuda(cudaStreamSynchronize(stream_), "sync bv gpu 2-round", err_out)) {
            return false;
        }
        if (comm_.check_fault && !comm_.check_fault()) {
            if (err_out) *err_out = "TP4 comm/ring fault detected after GPU block verify sync";
            return false;
        }

        for (int s = 0; s < num_slots; ++s) {
            const auto& res = h_bv_results_[s];
            const int k_b = slots[s].k_slot;
            out_slots[s].accepted_drafts    = res.accepted_count;
            out_slots[s].final_token        = res.correction_or_bonus_tok;
            out_slots[s].fork_sib_bonus_tok = res.fork_sib_bonus_tok;
            for (int j = 0; j <= kMaxSpecK; ++j) {
                out_slots[s].w[j] = (j <= k_b) ? res.w[j] : 0.0;
            }
            for (int j = 0; j < kMaxSpecK; ++j) {
                out_slots[s].residual_mass[j] = (j < k_b) ? res.residual_mass[j] : 0.0;
                out_slots[s].has_propcal_moments[j] = 0u;
                out_slots[s].sam_target_prob[j] = -1.0;
            }
            if (collect_p19c_r2) {
                const int ioff = slot_item_off[static_cast<size_t>(s)];
                for (int j = 0; j < k_b && j < kMaxSpecK; ++j) {
                    if (slots[s].sam_kind[j] != 2u && slots[s].draft_row_offset >= 0 &&
                        (ioff + j) < total_r2_items) {
                        out_slots[s].propcal_moments[j]     = h_p19c_merged_mom_[ioff + j];
                        out_slots[s].sam_target_prob[j]     = h_p19c_merged_psam_[ioff + j];
                        out_slots[s].has_propcal_moments[j] = 1u;
                    }
                }
            }
            if (sparse_ot_active && s == 0) {
                const auto& sdec = *h_bv_sparse_dec_;
                out_slots[0].accepted_drafts   = sdec.accepted_primary;
                out_slots[0].final_token       = sdec.emitted_at_tau;
                out_slots[0].fork_took_sib_idx = sdec.took_sib_idx;
                if (sdec.took_sib_idx == 0) {
                    out_slots[0].fork_sib_bonus_tok = sdec.sib_bonus_tok;
                } else if (sdec.took_sib_idx == 1) {
                    out_slots[0].fork_sib_bonus_tok2 = sdec.sib_bonus_tok;
                }
                if (sdec.residual_lost()) out_slots[0].fault = ds41::numeric_guard::Fault::kUncertified;
                if (sdec.needs_fallback != 0 || out_slots[0].final_token < 0) {
                    fallback_slots.push_back(0);
                }
            } else if (res.needs_fallback != 0 || out_slots[s].final_token < 0) {
                fallback_slots.push_back(s);
            }
        }
    } else {
        // ---------------------------------------------------------------------
        // Host-Merge Fallback Path (`DS41_RING_DIRECT=0`, `DS41_BV_GPU_MERGE=0`,
        // `SpecVerifyMode::Token`, or `total_drafts > 96`)
        // ---------------------------------------------------------------------
        launch_sharded_logsumexp_pair(
            d_logits_local_, d_draft_logits_local_,
            d_bv_t_row_, d_bv_d_row_, d_bv_tok_ids_, d_bv_inv_tp_, d_bv_inv_tq_,
            d_bv_lse_part_, d_bv_lse_out_, total_drafts, V_local, vocab_off, stream_);

        const int n_lse_pair = 2 * total_drafts;
        std::vector<ShardLogSumExpTok> h_local_lse(static_cast<size_t>(n_lse_pair));
        if (!check_cuda(cudaMemcpyAsync(h_local_lse.data(), d_bv_lse_out_,
                                        static_cast<size_t>(n_lse_pair) * sizeof(ShardLogSumExpTok),
                                        cudaMemcpyDeviceToHost, stream_), "D2H bv lse", err_out) ||
            !check_cuda(cudaStreamSynchronize(stream_), "sync bv round1", err_out)) {
            return false;
        }
        if (comm_.check_fault && !comm_.check_fault()) {
            if (err_out) *err_out = "TP4 comm fault detected in block verify round 1";
            return false;
        }

        std::vector<ShardLogSumExpTok> h_all_lse(static_cast<size_t>(W) * static_cast<size_t>(n_lse_pair));
        if (W > 1) {
            const uint32_t seq = comm_seq_++;
            if (!comm_.allgather_host_small(h_local_lse.data(), h_all_lse.data(),
                                            static_cast<size_t>(n_lse_pair) * sizeof(ShardLogSumExpTok), seq)) {
                if (err_out) *err_out = "TP4 allgather_host_small failed in block verify round 1";
                return false;
            }
        } else {
            std::memcpy(h_all_lse.data(), h_local_lse.data(),
                        static_cast<size_t>(n_lse_pair) * sizeof(ShardLogSumExpTok));
        }

        std::vector<double> log_z_p(static_cast<size_t>(total_drafts), 0.0);
        std::vector<double> log_z_q(static_cast<size_t>(total_drafts), 0.0);
        std::vector<double> log_p_x(static_cast<size_t>(total_drafts), -1e300);
        std::vector<double> log_q_x(static_cast<size_t>(total_drafts), -1e300);
        std::vector<ShardLogSumExpTok> tmp_sh(static_cast<size_t>(W));

        for (int i = 0; i < total_drafts; ++i) {
            for (int r = 0; r < W; ++r) {
                tmp_sh[static_cast<size_t>(r)] = h_all_lse[static_cast<size_t>(r) * n_lse_pair + i];
            }
            const auto mp = merge_logsumexp_shards(tmp_sh.data(), W, h_inv_tp[static_cast<size_t>(i)]);
            log_z_p[static_cast<size_t>(i)] = mp.log_z;
            log_p_x[static_cast<size_t>(i)] = mp.log_prob_tok;

            const uint8_t sk = h_sam_kind[static_cast<size_t>(i)];
            if (sk == 2u) {
                log_z_q[static_cast<size_t>(i)] = 0.0;
                log_q_x[static_cast<size_t>(i)] = ds41::stoch_sam::log_q_point_mass(
                    h_tok_ids[static_cast<size_t>(i)], h_sam_tok[static_cast<size_t>(i)]);
            } else {
                for (int r = 0; r < W; ++r) {
                    tmp_sh[static_cast<size_t>(r)] = h_all_lse[static_cast<size_t>(r) * n_lse_pair + total_drafts + i];
                }
                const auto mq = merge_logsumexp_shards(tmp_sh.data(), W, h_inv_tq[static_cast<size_t>(i)]);
                log_z_q[static_cast<size_t>(i)] = mq.log_z;
                if (sk == 1u) {
                    log_q_x[static_cast<size_t>(i)] = ds41::stoch_sam::log_q_mix(
                        mq.log_prob_tok, h_sam_alpha[static_cast<size_t>(i)],
                        h_tok_ids[static_cast<size_t>(i)], h_sam_tok[static_cast<size_t>(i)]);
                } else {
                    log_q_x[static_cast<size_t>(i)] = mq.log_prob_tok;
                }
            }
        }

        // Round 2: Token Mode (Leviathan) OR Block Mode (Sun et al. 2024)
        if (mode == SpecVerifyMode::Token) {
            std::vector<int32_t> r2_t(static_cast<size_t>(num_slots));
            std::vector<int32_t> r2_d(static_cast<size_t>(num_slots));
            std::vector<uint8_t> r2_sk(static_cast<size_t>(num_slots), 0u);
            std::vector<int32_t> r2_st(static_cast<size_t>(num_slots), -1);
            std::vector<double>  r2_sa(static_cast<size_t>(num_slots), 0.0);
            std::vector<double>  r2_itp(static_cast<size_t>(num_slots));
            std::vector<double>  r2_itq(static_cast<size_t>(num_slots));
            std::vector<double>  r2_lw(static_cast<size_t>(num_slots), 0.0);
            std::vector<double>  r2_lzp(static_cast<size_t>(num_slots), 0.0);
            std::vector<double>  r2_lzq(static_cast<size_t>(num_slots), 0.0);
            std::vector<uint64_t> r2_sd(static_cast<size_t>(num_slots));
            std::vector<uint64_t> r2_ps(static_cast<size_t>(num_slots));
            std::vector<uint32_t> r2_bdom(static_cast<size_t>(num_slots), kDomainVerifyBonus);

            for (int s = 0; s < num_slots; ++s) {
                const auto& req = slots[s];
                const int off = slot_draft_off[static_cast<size_t>(s)];
                const int32_t a = decide_token_accept_depth(
                    log_p_x.data() + off, log_q_x.data() + off, req.k_slot, req.seed, req.base_pos);
                out_slots[s].accepted_drafts = a;
                r2_t[static_cast<size_t>(s)] = req.verify_row_offset + a;
                if (a < req.k_slot) {
                    const uint8_t sk = req.sam_kind[a];
                    r2_d[static_cast<size_t>(s)]  = (sk == 2u) ? -2 : (req.draft_row_offset + a);
                    r2_sk[static_cast<size_t>(s)] = sk;
                    r2_st[static_cast<size_t>(s)] = req.sam_tok[a];
                    r2_sa[static_cast<size_t>(s)] = req.sam_alpha[a];
                    r2_lzp[static_cast<size_t>(s)] = log_z_p[static_cast<size_t>(off + a)];
                    r2_lzq[static_cast<size_t>(s)] = log_z_q[static_cast<size_t>(off + a)];
                } else {
                    r2_d[static_cast<size_t>(s)] = -1;
                }
                const double inv_tp = 1.0 / static_cast<double>(req.target_temp);
                r2_itp[static_cast<size_t>(s)] = inv_tp;
                r2_itq[static_cast<size_t>(s)] = (std::isfinite(req.draft_temp) && req.draft_temp > 0.0)
                    ? (1.0 / static_cast<double>(req.draft_temp)) : inv_tp;
                r2_sd[static_cast<size_t>(s)] = req.seed;
                r2_ps[static_cast<size_t>(s)] = req.base_pos + static_cast<uint64_t>(a);
            }
            // Pass 15J/19D: Piggyback fork sibling bonus item(s) + sparse-OT payload into the EXACT SAME Round-2 batch!
            for (int s = 0; s < num_slots; ++s) {
                const auto& req = slots[s];
                if (req.fork_sib_row >= 0) {
                    const double inv_tp = 1.0 / static_cast<double>(req.target_temp);
                    const double inv_tq = (std::isfinite(req.draft_temp) && req.draft_temp > 0.0)
                        ? (1.0 / static_cast<double>(req.draft_temp)) : inv_tp;
                    slot_fork_item_idx[static_cast<size_t>(s)] = static_cast<int32_t>(r2_t.size());
                    r2_t.push_back(req.fork_sib_row);
                    r2_d.push_back(-1);
                    r2_sk.push_back(0u);
                    r2_st.push_back(-1);
                    r2_sa.push_back(0.0);
                    r2_itp.push_back(inv_tp);
                    r2_itq.push_back(inv_tq);
                    r2_lw.push_back(0.0);
                    r2_lzp.push_back(0.0);
                    r2_lzq.push_back(0.0);
                    r2_sd.push_back(req.seed);
                    r2_ps.push_back(req.base_pos + static_cast<uint64_t>(req.fork_depth + 1));
                    r2_bdom.push_back(sparse_ot_active ? ds41::ot_fork::kDomainSparseSib1B : kDomainVerifyBonus);
                    if (s == 0 && sparse_ot_f2) {
                        slot0_fork_item_idx2 = static_cast<int32_t>(r2_t.size());
                        r2_t.push_back(req.fork_sib_row2);
                        r2_d.push_back(-1);
                        r2_sk.push_back(0u);
                        r2_st.push_back(-1);
                        r2_sa.push_back(0.0);
                        r2_itp.push_back(inv_tp);
                        r2_itq.push_back(inv_tq);
                        r2_lw.push_back(0.0);
                        r2_lzp.push_back(0.0);
                        r2_lzq.push_back(0.0);
                        r2_sd.push_back(req.seed);
                        r2_ps.push_back(req.base_pos + static_cast<uint64_t>(req.fork_depth + 1));
                        r2_bdom.push_back(ds41::ot_fork::kDomainSparseSib2B);
                    }
                }
            }

            const bool tok_sp_hit = sparse_ot_active && (out_slots[0].accepted_drafts == sparse_fork->fork_depth);
            ds41::ot_fork::MergedSparseForkR2State sp_merged{};
            std::vector<double> S_out;
            std::vector<int32_t> tok_out;
            if (!run_res_batch(r2_t, r2_d, r2_itp, r2_itq, r2_lw, r2_lzp, r2_lzq, r2_sd, r2_ps,
                               kDomainVerifyBonus, S_out, tok_out,
                               any_sam_proposal ? &r2_sk : nullptr,
                               any_sam_proposal ? &r2_st : nullptr,
                               any_sam_proposal ? &r2_sa : nullptr,
                               sparse_ot_active ? &r2_bdom : nullptr,
                               tok_sp_hit ? sparse_fork : nullptr,
                               tok_sp_hit ? 0 : -1,
                               tok_sp_hit ? &sp_merged : nullptr)) {
                return false;
            }
            for (int s = 0; s < num_slots; ++s) {
                out_slots[s].final_token = tok_out[static_cast<size_t>(s)];
                if (slot_fork_item_idx[static_cast<size_t>(s)] >= 0) {
                    out_slots[s].fork_sib_bonus_tok = tok_out[static_cast<size_t>(slot_fork_item_idx[static_cast<size_t>(s)])];
                }
                if (s == 0 && slot0_fork_item_idx2 >= 0) {
                    out_slots[0].fork_sib_bonus_tok2 = tok_out[static_cast<size_t>(slot0_fork_item_idx2)];
                }
                if (s == 0 && tok_sp_hit) {
                    const int32_t sib_bon[2] = {out_slots[0].fork_sib_bonus_tok, out_slots[0].fork_sib_bonus_tok2};
                    const auto sdec = ds41::ot_fork::resolve_sparse_ot_fork_r2_f64(
                        out_slots[0].accepted_drafts, out_slots[0].final_token,
                        sib_bon, *sparse_fork, sp_merged, slots[0].seed, slots[0].base_pos);
                    out_slots[0].final_token       = sdec.emitted_at_tau;
                    out_slots[0].fork_took_sib_idx = sdec.took_sib_idx;
                    if (sdec.residual_lost()) out_slots[0].fault = ds41::numeric_guard::Fault::kUncertified;
                    if (sdec.needs_fallback != 0 || out_slots[0].final_token < 0) fallback_slots.push_back(0);
                } else if (out_slots[s].final_token < 0) {
                    fallback_slots.push_back(s);
                }
            }
        } else {
            // Block Verification (Sun et al. 2024): compute S_j + residual winners for j=0..K-1 AND bonus j=K (+fork) in 1 pass!
            std::vector<std::array<double, kMaxSpecK + 1>> all_w(static_cast<size_t>(num_slots));
            std::vector<std::array<double, kMaxSpecK + 1>> all_log_w(static_cast<size_t>(num_slots));

            std::vector<int32_t> r2_t;   r2_t.reserve(static_cast<size_t>(total_r2_items));
            std::vector<int32_t> r2_d;   r2_d.reserve(static_cast<size_t>(total_r2_items));
            std::vector<uint8_t> r2_sk;  r2_sk.reserve(static_cast<size_t>(total_r2_items));
            std::vector<int32_t> r2_st;  r2_st.reserve(static_cast<size_t>(total_r2_items));
            std::vector<double>  r2_sa;  r2_sa.reserve(static_cast<size_t>(total_r2_items));
            std::vector<double>  r2_itp; r2_itp.reserve(static_cast<size_t>(total_r2_items));
            std::vector<double>  r2_itq; r2_itq.reserve(static_cast<size_t>(total_r2_items));
            std::vector<double>  r2_lw;  r2_lw.reserve(static_cast<size_t>(total_r2_items));
            std::vector<double>  r2_lzp; r2_lzp.reserve(static_cast<size_t>(total_r2_items));
            std::vector<double>  r2_lzq; r2_lzq.reserve(static_cast<size_t>(total_r2_items));
            std::vector<uint64_t> r2_sd; r2_sd.reserve(static_cast<size_t>(total_r2_items));
            std::vector<uint64_t> r2_ps; r2_ps.reserve(static_cast<size_t>(total_r2_items));
            std::vector<uint32_t> r2_bdom; r2_bdom.reserve(static_cast<size_t>(total_r2_items));

            for (int s = 0; s < num_slots; ++s) {
                const auto& req = slots[s];
                const int off = slot_draft_off[static_cast<size_t>(s)];
                compute_block_weights(
                    log_p_x.data() + off, log_q_x.data() + off, req.k_slot,
                    all_w[static_cast<size_t>(s)].data(), all_log_w[static_cast<size_t>(s)].data());
                const double inv_tp = 1.0 / static_cast<double>(req.target_temp);
                const double inv_tq = (std::isfinite(req.draft_temp) && req.draft_temp > 0.0)
                    ? (1.0 / static_cast<double>(req.draft_temp)) : inv_tp;
                for (int j = 0; j < req.k_slot; ++j) {
                    const uint8_t sk = req.sam_kind[j];
                    r2_t.push_back(req.verify_row_offset + j);
                    r2_d.push_back((sk == 2u) ? -2 : (req.draft_row_offset + j));
                    r2_sk.push_back(sk);
                    r2_st.push_back(req.sam_tok[j]);
                    r2_sa.push_back(req.sam_alpha[j]);
                    r2_itp.push_back(inv_tp);
                    r2_itq.push_back(inv_tq);
                    r2_lw.push_back(all_log_w[static_cast<size_t>(s)][static_cast<size_t>(j)]);
                    r2_lzp.push_back(log_z_p[static_cast<size_t>(off + j)]);
                    r2_lzq.push_back(log_z_q[static_cast<size_t>(off + j)]);
                    r2_sd.push_back(req.seed);
                    r2_ps.push_back(req.base_pos + static_cast<uint64_t>(j));
                    r2_bdom.push_back(kDomainVerifyBonus);
                }
                // Bonus row j = k_slot
                r2_t.push_back(req.verify_row_offset + req.k_slot);
                r2_d.push_back(-1);
                r2_sk.push_back(0u);
                r2_st.push_back(-1);
                r2_sa.push_back(0.0);
                r2_itp.push_back(inv_tp);
                r2_itq.push_back(inv_tq);
                r2_lw.push_back(0.0);
                r2_lzp.push_back(0.0);
                r2_lzq.push_back(0.0);
                r2_sd.push_back(req.seed);
                r2_ps.push_back(req.base_pos + static_cast<uint64_t>(req.k_slot));
                r2_bdom.push_back(kDomainVerifyBonus);
            }
            for (int s = 0; s < num_slots; ++s) {
                const auto& req = slots[s];
                if (req.fork_sib_row >= 0) {
                    const double inv_tp = 1.0 / static_cast<double>(req.target_temp);
                    const double inv_tq = (std::isfinite(req.draft_temp) && req.draft_temp > 0.0)
                        ? (1.0 / static_cast<double>(req.draft_temp)) : inv_tp;
                    slot_fork_item_idx[static_cast<size_t>(s)] = static_cast<int32_t>(r2_t.size());
                    r2_t.push_back(req.fork_sib_row);
                    r2_d.push_back(-1);
                    r2_sk.push_back(0u);
                    r2_st.push_back(-1);
                    r2_sa.push_back(0.0);
                    r2_itp.push_back(inv_tp);
                    r2_itq.push_back(inv_tq);
                    r2_lw.push_back(0.0);
                    r2_lzp.push_back(0.0);
                    r2_lzq.push_back(0.0);
                    r2_sd.push_back(req.seed);
                    r2_ps.push_back(req.base_pos + static_cast<uint64_t>(req.fork_depth + 1));
                    r2_bdom.push_back(sparse_ot_active ? ds41::ot_fork::kDomainSparseSib1B : kDomainVerifyBonus);
                    if (s == 0 && sparse_ot_f2) {
                        slot0_fork_item_idx2 = static_cast<int32_t>(r2_t.size());
                        r2_t.push_back(req.fork_sib_row2);
                        r2_d.push_back(-1);
                        r2_sk.push_back(0u);
                        r2_st.push_back(-1);
                        r2_sa.push_back(0.0);
                        r2_itp.push_back(inv_tp);
                        r2_itq.push_back(inv_tq);
                        r2_lw.push_back(0.0);
                        r2_lzp.push_back(0.0);
                        r2_lzq.push_back(0.0);
                        r2_sd.push_back(req.seed);
                        r2_ps.push_back(req.base_pos + static_cast<uint64_t>(req.fork_depth + 1));
                        r2_bdom.push_back(ds41::ot_fork::kDomainSparseSib2B);
                    }
                }
            }

            ds41::ot_fork::MergedSparseForkR2State sp_merged{};
            std::vector<double> S_out;
            std::vector<int32_t> tok_out;
            if (!run_res_batch(r2_t, r2_d, r2_itp, r2_itq, r2_lw, r2_lzp, r2_lzq, r2_sd, r2_ps,
                               kDomainVerifyBonus, S_out, tok_out,
                               any_sam_proposal ? &r2_sk : nullptr,
                               any_sam_proposal ? &r2_st : nullptr,
                               any_sam_proposal ? &r2_sa : nullptr,
                               sparse_ot_active ? &r2_bdom : nullptr,
                               sparse_ot_active ? sparse_fork : nullptr,
                               sparse_ot_active ? (slot_item_off[0] + sparse_fork->fork_depth) : -1,
                               sparse_ot_active ? &sp_merged : nullptr)) {
                return false;
            }

            for (int s = 0; s < num_slots; ++s) {
                const auto& req = slots[s];
                const int ioff = slot_item_off[static_cast<size_t>(s)];
                const int32_t a = decide_block_accept_depth(
                    all_w[static_cast<size_t>(s)].data(),
                    S_out.data() + ioff,
                    req.k_slot, req.seed, req.base_pos,
                    all_log_w[static_cast<size_t>(s)].data());
                out_slots[s].accepted_drafts = a;
                out_slots[s].final_token = tok_out[static_cast<size_t>(ioff + a)];
                if (slot_fork_item_idx[static_cast<size_t>(s)] >= 0) {
                    out_slots[s].fork_sib_bonus_tok = tok_out[static_cast<size_t>(slot_fork_item_idx[static_cast<size_t>(s)])];
                }
                if (s == 0 && slot0_fork_item_idx2 >= 0) {
                    out_slots[0].fork_sib_bonus_tok2 = tok_out[static_cast<size_t>(slot0_fork_item_idx2)];
                }
                for (int j = 0; j <= kMaxSpecK; ++j) {
                    out_slots[s].w[j] = (j <= req.k_slot) ? all_w[static_cast<size_t>(s)][static_cast<size_t>(j)] : 0.0;
                }
                for (int j = 0; j < kMaxSpecK; ++j) {
                    out_slots[s].residual_mass[j] = (j < req.k_slot) ? S_out[static_cast<size_t>(ioff + j)] : 0.0;
                }
                if (s == 0 && sparse_ot_active) {
                    const int32_t sib_bon[2] = {out_slots[0].fork_sib_bonus_tok, out_slots[0].fork_sib_bonus_tok2};
                    const auto sdec = ds41::ot_fork::resolve_sparse_ot_fork_r2_f64(
                        a, out_slots[0].final_token,
                        sib_bon, *sparse_fork, sp_merged, req.seed, req.base_pos);
                    out_slots[0].final_token       = sdec.emitted_at_tau;
                    out_slots[0].fork_took_sib_idx = sdec.took_sib_idx;
                    if (sdec.residual_lost()) out_slots[0].fault = ds41::numeric_guard::Fault::kUncertified;
                    if (sdec.needs_fallback != 0 || out_slots[0].final_token < 0) fallback_slots.push_back(0);
                } else if (out_slots[s].final_token < 0) {
                    fallback_slots.push_back(s);
                }
            }
        }
    }

    // Pass 19A (Fix 2b): Exact 106-bit Double-Double Empty-Residual Repair (`TVD = 0.0`)!
    // NEVER substitute an unconditional target `p_a` draw when `a < k_slot` had zero positive
    // FP64 residual entries due to ~1e-16 logZ/exp cancellation: recompute exact 106-bit sharded
    // residual `(w_a * p_a - q_a)_+` across all W ranks, and advance `a` only if `p_a == q_a`
    // identically to 106-bit precision!
    if (!fallback_slots.empty()) {
        std::vector<int> bonus_only_fb;
        std::vector<int> res_repair_fb;
        for (int s : fallback_slots) {
            if (out_slots[s].accepted_drafts >= slots[s].k_slot) {
                bonus_only_fb.push_back(s);
            } else {
                res_repair_fb.push_back(s);
            }
        }

        // (a) Exact 106-bit double-double sharded residual repair for `a < k_slot`
        std::vector<float> h_p_row(static_cast<size_t>(V_local));
        std::vector<float> h_q_row(static_cast<size_t>(V_local));
        for (int s : res_repair_fb) {
            const auto& req = slots[s];
            const double inv_tp = 1.0 / static_cast<double>(req.target_temp);
            const double inv_tq = (std::isfinite(req.draft_temp) && req.draft_temp > 0.0)
                ? (1.0 / static_cast<double>(req.draft_temp)) : inv_tp;
            int32_t cur_a = out_slots[s].accepted_drafts;
            int32_t repaired_tok = -1;

            while (cur_a < req.k_slot && repaired_tok < 0) {
                const uint8_t sk = req.sam_kind[cur_a];
                const bool is_pm = (sk == 2u);
                const int trow = req.verify_row_offset + cur_a;
                const int drow = req.draft_row_offset + cur_a;
                if (!check_cuda(cudaMemcpyAsync(
                        h_p_row.data(),
                        d_logits_local_ + static_cast<size_t>(trow) * static_cast<size_t>(V_local),
                        static_cast<size_t>(V_local) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_), "D2H dd_repair p_row", err_out)) {
                    return false;
                }
                if (!is_pm && d_draft_logits_local_ && drow >= 0 && drow < bv_draft_rows_cap_) {
                    if (!check_cuda(cudaMemcpyAsync(
                            h_q_row.data(),
                            d_draft_logits_local_ + static_cast<size_t>(drow) * static_cast<size_t>(V_local),
                            static_cast<size_t>(V_local) * sizeof(float),
                            cudaMemcpyDeviceToHost, stream_), "D2H dd_repair q_row", err_out)) {
                        return false;
                    }
                }
                if (!check_cuda(cudaStreamSynchronize(stream_), "sync dd_repair", err_out)) {
                    return false;
                }

                ShardDdSumExp loc_dd[2]{};
                loc_dd[0] = compute_shard_dd_sum_exp_cpu(h_p_row.data(), V_local, inv_tp);
                if (!is_pm) {
                    loc_dd[1] = compute_shard_dd_sum_exp_cpu(h_q_row.data(), V_local, inv_tq);
                }
                std::vector<ShardDdSumExp> all_dd(static_cast<size_t>(W) * 2u);
                if (W <= 1) {
                    std::memcpy(all_dd.data(), loc_dd, 2u * sizeof(ShardDdSumExp));
                } else if (comm_.allgather_host_small) {
                    if (!comm_.allgather_host_small(loc_dd, all_dd.data(), 2u * sizeof(ShardDdSumExp), comm_seq_++)) {
                        if (err_out) *err_out = "TP4 allgather_host_small failed in exact double-double residual repair (sum_exp)";
                        return false;
                    }
                } else {
                    if (err_out) *err_out = "TP4 allgather_host_small unavailable for exact double-double residual repair";
                    return false;
                }

                ShardDdSumExp sh_p[4]{}, sh_q[4]{};
                for (int r = 0; r < W; ++r) {
                    sh_p[r] = all_dd[static_cast<size_t>(r) * 2u + 0u];
                    sh_q[r] = all_dd[static_cast<size_t>(r) * 2u + 1u];
                }
                double gmax_p = -1e300, gmax_q = -1e300;
                DoubleDouble Zp{}, Zq{};
                merge_dd_sum_exp_shards(sh_p, W, gmax_p, Zp);
                if (!is_pm) merge_dd_sum_exp_shards(sh_q, W, gmax_q, Zq);

                const double w_eff = (mode == SpecVerifyMode::Block && cur_a <= req.k_slot)
                    ? out_slots[s].w[cur_a] : 1.0;
                const DoubleDouble w_dd = {bv_isfinite(w_eff) ? bv_clamp01(w_eff) : 1.0, 0.0};
                const ShardResidualCand loc_rc = compute_shard_dd_residual_cpu(
                    h_p_row.data(), is_pm ? nullptr : h_q_row.data(),
                    V_local, vocab_off, inv_tp, inv_tq,
                    w_dd, gmax_p, Zp, gmax_q, Zq,
                    sk, req.sam_tok[cur_a], req.sam_alpha[cur_a],
                    req.seed, req.base_pos + static_cast<uint64_t>(cur_a));

                std::vector<ShardResidualCand> all_rc(static_cast<size_t>(W));
                if (W <= 1) {
                    all_rc[0] = loc_rc;
                } else {
                    if (!comm_.allgather_host_small(&loc_rc, all_rc.data(), sizeof(ShardResidualCand), comm_seq_++)) {
                        if (err_out) *err_out = "TP4 allgather_host_small failed in exact double-double residual repair (cand)";
                        return false;
                    }
                }
                double dd_S = 0.0;
                int32_t dd_tok = -1;
                merge_residual_shards(all_rc.data(), W, &dd_S, &dd_tok);
                if (dd_tok >= 0 && dd_S > 0.0) {
                    // Reached past a depth whose residual is empty even at 106 bits: that depth had
                    // rejected, so this draw is not the verifier's distribution.
                    if (cur_a != out_slots[s].accepted_drafts)
                        out_slots[s].fault = ds41::numeric_guard::Fault::kUncertified;
                    out_slots[s].accepted_drafts = cur_a;
                    out_slots[s].final_token     = dd_tok;
                    repaired_tok = dd_tok;
                    break;
                }
                // Exact identity `p_{cur_a} == q_{cur_a}` to 106-bit precision -> draft accepted with prob 1!
                ++cur_a;
            }
            if (repaired_tok < 0) {
                // Every depth cur_a..k_slot-1 was mathematically identical (p == q) -> bonus row K.
                // Same reasoning as above: the rejection that led here has no exact continuation.
                out_slots[s].fault = ds41::numeric_guard::Fault::kUncertified;
                out_slots[s].accepted_drafts = req.k_slot;
                bonus_only_fb.push_back(s);
            }
        }

        // (b) Exact bonus-row sampling for `a == k_slot`
        if (!bonus_only_fb.empty()) {
            const size_t nf = bonus_only_fb.size();
            std::vector<int32_t> fb_t(nf), fb_d(nf, -1);
            std::vector<double> fb_itp(nf), fb_itq(nf, 1.0), fb_lw(nf, 0.0), fb_lzp(nf, 0.0), fb_lzq(nf, 0.0);
            std::vector<uint64_t> fb_sd(nf), fb_ps(nf);
            for (size_t i = 0; i < nf; ++i) {
                const int s = bonus_only_fb[i];
                const int k_b = slots[s].k_slot;
                fb_t[i]   = slots[s].verify_row_offset + k_b;
                fb_itp[i] = 1.0 / static_cast<double>(slots[s].target_temp);
                fb_sd[i]  = slots[s].seed;
                fb_ps[i]  = slots[s].base_pos + static_cast<uint64_t>(k_b);
            }
            std::vector<double> fb_S;
            std::vector<int32_t> fb_tok;
            if (!run_res_batch(fb_t, fb_d, fb_itp, fb_itq, fb_lw, fb_lzp, fb_lzq, fb_sd, fb_ps,
                               kDomainVerifyBonus, fb_S, fb_tok)) {
                return false;
            }
            for (size_t i = 0; i < nf; ++i) {
                out_slots[bonus_only_fb[i]].final_token = fb_tok[i];
            }
        }
    }
    return true;
}

