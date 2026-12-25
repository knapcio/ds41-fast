// src/runtime/24_engram_kv_write.cuh — Engram layer projection and CSA2 KV-source write dispatch
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/24_engram_kv_write.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
bool Ds41Tp4Runtime::run_engram_layer(
    int layer_id,
    const int32_t* h_slot_ids,
    const int32_t* h_token_ids,
    const int32_t* h_positions,
    int M,
    __nv_bfloat16* d_h4,
    std::string* err_out,
    bool sp_active,
    int sp_row_off,
    int sp_rows,
    int sp_batch_row_off
) {
    const LayerWeights& lw = weights_->layer(layer_id);
    if (!lw.engram.valid() || !engram_.fetch_rows) return true; // clean skip when external Engram absent

    const bool q_is_4 = (lw.engram.q_weight.rows == kHcMult && lw.engram.q_weight.cols == kHiddenSize) ||
                        (lw.engram.q_weight.rows == kHcMult * kHiddenSize);
    const bool k_is_4 = (lw.engram.k_weight.rows == kHcMult && lw.engram.k_weight.cols == kHiddenSize) ||
                        (lw.engram.k_weight.rows == kHcMult * kHiddenSize);

    auto launch_gate = [&](__nv_bfloat16* h4, const __nv_bfloat16* kv, int rows,
                           const int32_t* row_map, const uint8_t* image_mask) {
        if (!env_engram_gate_fast()) {
            rt_engram_gate_add_kernel<<<dim3(kHcMult, rows), 256, 0, stream_>>>(
                h4, kv,
                lw.engram.q_weight.data, lw.engram.q_weight.dtype, q_is_4,
                lw.engram.k_weight.data, lw.engram.k_weight.dtype, k_is_4,
                rows, kHiddenSize, kRmsNormEps, row_map, image_mask);
            return;
        }
        const auto gate = lw.engram.qk_prod ? rt_engram_gate_add_fast_kernel<true> : rt_engram_gate_add_fast_kernel<false>;
        gate<<<dim3(kHcMult, rows), 256, 0, stream_>>>(
            h4, kv, lw.engram.qk_prod, q_is_4 || k_is_4,
            lw.engram.q_weight.data, lw.engram.q_weight.dtype, q_is_4,
            lw.engram.k_weight.data, lw.engram.k_weight.dtype, k_is_4,
            rows, kHiddenSize, kRmsNormEps, row_map, image_mask);
    };

    // Pass 6A: CUDA-Graph-safe pre-staged Engram path (rows fetched & H2D copied BEFORE graph launch!)
    if ((prestaged_engram_mask_ & 0x80u) != 0u) {
        const uint8_t bit = (layer_id == ds41::kEngramLayers[0])
            ? 1u
            : ((layer_id == ds41::kEngramLayers[1]) ? 2u : 0u);
        if ((prestaged_engram_mask_ & bit) == 0u) return true;
        __nv_bfloat16* d_rows_src = (layer_id == ds41::kEngramLayers[1]) ? d_engram_rows_l14_ : d_engram_rows_;
        // Bit 0x40: layer 14 was projected ahead on the side stream (joined before this segment).
        const bool ahead = layer_id == ds41::kEngramLayers[1] && (prestaged_engram_mask_ & 0x40u) != 0u;
        if (!ahead && !run_engram_wkv_proj(d_rows_src, lw.engram.wkv, M, /*sp_active=*/false, err_out)) {
            return false;
        }
        launch_gate(d_h4, ahead ? d_engram_kv_l14_ : d_engram_kv_, M, nullptr, nullptr);
        return check_cuda(cudaGetLastError(), "run_engram_layer_prestaged", err_out);
    }

    // Rows, KV and dedup scratch hold block_cap rows.
    const int block_cap = std::min(cfg_.max_batch_tokens, ds41::engram_dedup_p24d::kMaxEngramDedupChunk);
    const bool rank_aligned = sp_active && env_engram_sp_grid();

    for (int m0 = 0, mc = 0; m0 < M; m0 += mc) {
        mc = engram_block_rows(m0, M, block_cap, rank_aligned, sp_ranks());
        // Always call fetch_rows in full-batch lockstep so TP4 prefetch + RoCE gather stay synchronized!
        // Pass 6A P1-2: Distinguish ABSENT (clean skip) vs READY vs ERROR (fail-closed abort!).
        const int caller_sp_off  = sp_active ? (sp_batch_row_off + sp_row_off) : -1;
        const int caller_sp_rows = sp_active ? sp_rows : -1;
        const EngramFetchStatus est = engram_.fetch_rows_sp
            ? engram_.fetch_rows_sp(
                  layer_id, h_slot_ids + m0, h_token_ids + m0, h_positions + m0,
                  mc, d_engram_rows_, stream_, caller_sp_off, caller_sp_rows)
            : engram_.fetch_rows(
                  layer_id, h_slot_ids + m0, h_token_ids + m0, h_positions + m0,
                  mc, d_engram_rows_, stream_);
        if (est == EngramFetchStatus::ABSENT) {
            return true;
        }
        if (est != EngramFetchStatus::READY) {
            if (err_out) {
                *err_out = "Engram fetch failed on layer " + std::to_string(layer_id);
            }
            return false;
        }
        // Pass 6B P1-1: When a >8-row chunk intersects this rank's SP slice in <=8 rows,
        // project the full `mc` chunk on MMA to preserve exact 0-ULP K32 accumulation order!
        const SpEngramChunkPlan plan = plan_sp_engram_chunk(m0, mc, sp_active, sp_row_off, sp_rows);
        if (plan.skip) continue; // Outside this rank's SP quarter -> skip GPU GEMM + gate!

        // Pass 24D: Exact 4-Gram `engram.wkv` Row Deduplication (0-ULP bit-exact, BINV=1).
        ds41::engram_dedup_p24d::EngramDedupPlan dedup;
        if (plan.dedup_sources_owned() && d_engram_dedup_src_ != nullptr && d_engram_dedup_map_ != nullptr) {
            const bool preserve_binv_cublas =
                (env_batch_invariant_exact() == 1) && prefill_cublaslt_allowed();
            ds41::engram_dedup_p24d::build_exact_4gram_dedup_plan(
                h_slot_ids, h_token_ids, h_positions, M,
                m0 + plan.proj_row_off, plan.proj_m,
                ds41::engram_dedup_p24d::env_engram_dedup_p24d_mode(),
                preserve_binv_cublas, dedup,
                ds41::engram_dedup_p24d::EngramDedupConfig{},
                vision_enabled_);
        }

        if (dedup.active) {
            if (!check_cuda(cudaMemcpyAsync(
                    d_engram_dedup_src_, dedup.unique_src,
                    static_cast<size_t>(dedup.unique_m) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream_), "engram_dedup_src H2D", err_out) ||
                !check_cuda(cudaMemcpyAsync(
                    d_engram_dedup_map_, dedup.row_to_unique,
                    static_cast<size_t>(plan.proj_m) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream_), "engram_dedup_map H2D", err_out)) {
                return false;
            }
            if (!run_engram_wkv_proj(
                    d_engram_rows_ + static_cast<size_t>(plan.proj_row_off) * kEngramFlatDim,
                    lw.engram.wkv, dedup.unique_m, sp_active, err_out, d_engram_dedup_src_)) {
                return false;
            }
            // Note: plan.run_lo is already the global batch row index in [0, M) (includes m0).
            const uint8_t* engram_vis_mask =
                (vis_chunk_active_ && d_vis_row_mask_ != nullptr) ? (d_vis_row_mask_ + plan.run_lo) : nullptr;
            if (env_engram_gate_prefill()) {
                launch_engram_gate_add(
                    d_h4 + static_cast<size_t>(plan.run_lo) * kHcMult * kHiddenSize,
                    d_engram_kv_,
                    lw.engram.q_weight.data, lw.engram.q_weight.dtype, q_is_4,
                    lw.engram.k_weight.data, lw.engram.k_weight.dtype, k_is_4,
                    plan.run_mc, d_engram_dedup_map_ + plan.kv_gate_off, engram_vis_mask, stream_);
            } else {
                launch_gate(d_h4 + static_cast<size_t>(plan.run_lo) * kHcMult * kHiddenSize, d_engram_kv_,
                            plan.run_mc, d_engram_dedup_map_ + plan.kv_gate_off, engram_vis_mask);
            }
        } else {
            if (!run_engram_wkv_proj(
                    d_engram_rows_ + static_cast<size_t>(plan.proj_row_off) * kEngramFlatDim,
                    lw.engram.wkv, plan.proj_m, sp_active, err_out)) {
                return false;
            }

            const uint8_t* engram_vis_mask =
                (vis_chunk_active_ && d_vis_row_mask_ != nullptr) ? (d_vis_row_mask_ + plan.run_lo) : nullptr;
            if (env_engram_gate_prefill()) {
                launch_engram_gate_add(
                    d_h4 + static_cast<size_t>(plan.run_lo) * kHcMult * kHiddenSize,
                    d_engram_kv_ + static_cast<size_t>(plan.kv_gate_off) * kEngramKvOutDim,
                    lw.engram.q_weight.data, lw.engram.q_weight.dtype, q_is_4,
                    lw.engram.k_weight.data, lw.engram.k_weight.dtype, k_is_4,
                    plan.run_mc, nullptr, engram_vis_mask, stream_);
            } else {
                launch_gate(d_h4 + static_cast<size_t>(plan.run_lo) * kHcMult * kHiddenSize,
                            d_engram_kv_ + static_cast<size_t>(plan.kv_gate_off) * kEngramKvOutDim,
                            plan.run_mc, nullptr, engram_vis_mask);
            }
        }
    }
    return check_cuda(cudaGetLastError(), "run_engram_layer", err_out);
}

// DS41_PREFIX_RESUME wrapper: for every slot with an armed resume redirect that this batch
// writes below its keep_len, set that slot's page-table entries for [replay_start, keep_len)
// to the -1 sentinel around the write (all writers below address pages through
// d_page_tables() on stream_ and skip negative pages), then restore them before any reader
// runs. Redirects disarm right after the replay chunk commits seq_len (forward_tokens).
// Zero work when nothing is armed (the default and DS41_PREFIX_RESUME=0).
bool Ds41Tp4Runtime::run_kv_source_write(
    int layer_id,
    const int32_t* h_slot_ids,
    const int32_t* h_positions,
    int M,
    const __nv_bfloat16* d_x_in,
    std::string* err_out,
    bool sp_active,
    cudaStream_t comm_s,
    cudaStream_t exec_s
) {
    if (kv_pool_.resume_redirects_armed() <= 0) {
        return run_kv_source_write_impl(layer_id, h_slot_ids, h_positions, M, d_x_in, err_out, sp_active, comm_s, exec_s);
    }
    kv_pool_.disarm_completed_resume_redirects(); // idempotent safety net
    const int src_idx = kv_source_index_for_layer(layer_id);
    int touched[4] = {-1, -1, -1, -1};
    int n_touched = 0;
    if (kv_pool_.resume_redirects_armed() > 0 && compress_ratio_for_layer(layer_id) > 0 && src_idx >= 0 &&
        is_kv_source_layer(layer_id)) {
        for (int m = 0; m < M; ++m) {
            const int sl = h_slot_ids[m];
            if (!kv_pool_.resume_redirect_armed(sl) ||
                h_positions[m] < kv_pool_.resume_redirect_start(sl) ||
                h_positions[m] >= kv_pool_.resume_redirect_keep(sl)) {
                continue;
            }
            bool seen = false;
            for (int t = 0; t < n_touched; ++t) seen = seen || (touched[t] == sl);
            if (seen) continue;
            if (n_touched == 4) {
                if (err_out) *err_out = "prefix resume: more than 4 redirected slots in one batch";
                return false;
            }
            touched[n_touched++] = sl;
        }
    }
    for (int t = 0; t < n_touched; ++t) {
        if (!kv_pool_.apply_resume_redirect(touched[t], src_idx, /*suppress=*/true, stream_)) {
            if (err_out) *err_out = "prefix resume: redirect suppress failed";
            return false;
        }
    }
    const bool ok = run_kv_source_write_impl(layer_id, h_slot_ids, h_positions, M, d_x_in, err_out, sp_active, comm_s, exec_s);
    for (int t = 0; t < n_touched; ++t) {
        if (!kv_pool_.apply_resume_redirect(touched[t], src_idx, /*suppress=*/false, stream_)) {
            if (err_out) *err_out = "prefix resume: redirect restore failed";
            return false;
        }
    }
    return ok;
}

bool Ds41Tp4Runtime::run_kv_source_write_impl(
    int layer_id,
    const int32_t* h_slot_ids,
    const int32_t* h_positions,
    int M,
    const __nv_bfloat16* d_x_in,
    std::string* err_out,
    bool sp_active,
    cudaStream_t comm_s,
    cudaStream_t exec_s
) {
    const int ratio = compress_ratio_for_layer(layer_id);
    const int src_idx = kv_source_index_for_layer(layer_id);
    if (ratio <= 0 || src_idx < 0 || !is_kv_source_layer(layer_id)) return true;

    const cudaStream_t s = (exec_s != nullptr) ? exec_s : stream_;
    const LayerWeights& lw = weights_->layer(layer_id);
    const float* freqs32 = d_rope_freqs_ + ((ratio > 0) ? 32 : 0);

    if (op_prof_) cudaEventRecord(prof_ev0_, s);
    // Ensure paged compressed pool capacity for all slots in this batch
    // (skipped inside CUDA Graph capture/replay when already pre-checked before launch!)
    if (!kv_cap_prechecked_) {
        std::unordered_map<int32_t, int> max_c_per_slot;
        for (int m = 0; m < M; ++m) {
            const int c_need = (h_positions[m] + 1) / ratio;
            auto& mx = max_c_per_slot[h_slot_ids[m]];
            if (c_need > mx) mx = c_need;
            kv_pool_.csa2_certs().note_write(h_slot_ids[m], src_idx, h_positions[m] / ratio);
        }
        struct KvCapUndo { int slot; int old_pages; int old_comp_len; int new_comp_len; };
        std::vector<KvCapUndo> kv_undos;
        kv_undos.reserve(max_c_per_slot.size());
        for (const auto& [slot, c_need] : max_c_per_slot) {
            if (c_need > 0) {
                const int old_pages = kv_pool_.slot_page_count(slot, src_idx);
                const int old_comp  = kv_pool_.slot_comp_len(slot, src_idx);
                if (!kv_pool_.ensure_compressed_capacity(slot, src_idx, c_need, s)) {
                    for (auto it = kv_undos.rbegin(); it != kv_undos.rend(); ++it) {
                        kv_pool_.rollback_compressed_capacity(it->slot, src_idx, it->old_pages, it->old_comp_len, s);
                    }
                    if (err_out) *err_out = "Ds41KvPool compressed page pool exhausted";
                    return false;
                }
                kv_undos.push_back(KvCapUndo{slot, old_pages, old_comp, c_need});
            }
        }
        for (const auto& u : kv_undos) {
            if (u.new_comp_len > kv_pool_.slot_comp_len(u.slot, src_idx)) {
                kv_pool_.set_slot_comp_len(u.slot, src_idx, u.new_comp_len);
            }
        }
    }

    const bool shard_kv = sp_active && static_cast<bool>(comm_.allgather_bytes) && sp_world_ok();
    const int M_sp_stride = shard_kv ? sp_stride(M) : M;
    const int R = weights_->rank();
    const int M_sp = shard_kv ? std::max(0, std::min(M_sp_stride, M - R * M_sp_stride)) : M;
    const size_t sp_ro = shard_kv ? (static_cast<size_t>(R) * static_cast<size_t>(M_sp_stride)) : 0u;
    const __nv_bfloat16* x_sp = d_x_in + sp_ro * kHiddenSize;

    // Numerical quarantine: the FP4 and index writers below turn a NaN latent into ordinary
    // nibbles and the indexer skips NaN scores, so a bad row must be caught at its norm.
    // Even on prestaged / CUDA-graph-captured decode segments (`kv_cap_prechecked_`), keep fault
    // collection active via replay-safe device `d_slot_ids_`, `d_positions_`, and host-mapped
    // `&h_fault_sink_->current_fault_seq` so both eager prestaged and graph-replayed decode steps
    // report exact per-slot, per-position KV faults with zero overhead on healthy rows!
    uint32_t* const kv_fault     = h_fault_sink_ ? h_fault_sink_->slot_fault : nullptr;
    uint32_t* const kv_fault_pos = h_fault_sink_ ? h_fault_sink_->slot_fault_pos : nullptr;
    const uint32_t* const kv_fault_seq_ptr =
        (kv_cap_prechecked_ && h_fault_sink_) ? &h_fault_sink_->current_fault_seq : nullptr;
    bool one_slot = !kv_cap_prechecked_;
    for (int m = 1; m < M && one_slot; ++m) one_slot = (h_slot_ids[m] == h_slot_ids[0]);
    const int fault_slot = one_slot ? h_slot_ids[0] : -1;
    // Batch row -> slot, only where latent row m is batch row sp_ro + m.
    const int32_t* const fault_rows = one_slot ? nullptr : d_slot_ids_ + sp_ro;
#ifdef DS41_TEST_POISON
    if (test_poison.on) poison_checked_buffers(/*latents_only=*/true);
    if (test_poison.layer == layer_id) {
        for (int m = static_cast<int>(sp_ro); m < static_cast<int>(sp_ro) + M_sp; ++m) {
            if (h_slot_ids[m] != test_poison.slot || h_positions[m] != test_poison.pos) continue;
            ++test_poison.hits;
            (void)cudaMemsetAsync(const_cast<__nv_bfloat16*>(d_x_in) + static_cast<size_t>(m) * kHiddenSize, 0xFF,
                                  kHiddenSize * sizeof(__nv_bfloat16), stream_);
        }
    }
#endif

    if (ratio == 1) {
        // L=20: latent = rms_norm(linear(x, comp_wkv), comp_norm)
        // Pass 16H: Local-1:1 356 B/row comp_kv + idx_k (2.88x smaller wire than 1024 B BF16 AG,
        // 4x less idx_wk/RoPE/FP4 compute, and deletes rt_lctx_pack_idx_k_slot_pages_kernel, 0-ULP exact!)
        const bool use_local_r1_356b =
            env_prefill_opt_enabled() &&
            (lw.idx_wk.dtype == ds41::pack::DTYPE_BF16) &&
            ds41::prefill_cqsp64::can_use_local_r1_comp_kv(
                shard_kv, weights_->world_size(), ratio, M, M_sp_stride,
                h_slot_ids, h_positions,
                kv_pool_.has_any_spec_snapshot(), kv_pool_.has_active_fork());
        if (use_local_r1_356b) {
            const int c_start_all = h_positions[0];
            const int c_idx_base  = c_start_all + R * M_sp_stride;
            __nv_bfloat16* lat_sp = d_comp_latent_ + sp_ro * kHeadDim;
            uint8_t* pack_all = reinterpret_cast<uint8_t*>(d_comp_ckv_); // M_pad*2048 B >> M_pad*356 B
            uint8_t* pack_q   = pack_all + static_cast<size_t>(R) * M_sp_stride * ds41::prefill_cqsp64::kCompKvPairWireBytes;
            if (M_sp > 0) {
                if (!check_cuda(launch_linear_dense<true, 0>(
                                    x_sp, lw.comp_wkv.data, lw.comp_wkv.dtype, lat_sp,
                                    M_sp, kHeadDim, kHiddenSize, 1.0f, nullptr, stream_),
                                "kv_source r1 local comp_wkv", err_out)) {
                    return false;
                }
                rt_rmsnorm_bf16_inplace_kernel<<<M_sp, 256, 0, stream_>>>(
                    lat_sp, lw.comp_norm.data, lw.comp_norm.dtype, M_sp, kHeadDim, kRmsNormEps,
                    kv_fault, fault_rows, fault_slot, nullptr, fault_seq_, kv_fault_pos, d_positions_ + sp_ro);
                ds41::prefill_cqsp64::rt_prefill_csa2_pack_356b_local_kernel<<<
                    (M_sp + 7) / 8, 128, 0, stream_>>>(
                    lat_sp,
                    static_cast<const __nv_bfloat16*>(lw.idx_wk.data),
                    lw.idx_k_norm.data, lw.idx_k_norm.dtype,
                    freqs32, pack_q, M_sp, c_idx_base, kRmsNormEps, /*ratio=*/1);
            }
            const cudaStream_t ag_s = (comm_s != nullptr) ? comm_s : stream_;
            if (ag_s != stream_) {
                if (!check_cuda(cudaEventRecord(pp_ev_kv_ready_, stream_), "kv_r1_ag356 ready", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(ag_s, pp_ev_kv_ready_, 0), "kv_r1_ag356 wait", err_out)) {
                    return false;
                }
            }
            if (!run_sp_allgather_bytes(
                    pack_q, pack_all,
                    static_cast<size_t>(M_sp_stride) * ds41::prefill_cqsp64::kCompKvPairWireBytes,
                    ag_s, err_out)) {
                return false;
            }
            if (ag_s != stream_) {
                if (!check_cuda(cudaEventRecord(pp_ev_kv_done_, ag_s), "kv_r1_ag356 done", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(stream_, pp_ev_kv_done_, 0), "kv_r1_ag356 stream wait", err_out)) {
                    return false;
                }
            }
            if (M > 0) {
                ds41::prefill_cqsp64::rt_prefill_csa2_scatter_356b_to_pools_kernel<<<
                    (M + 7) / 8, 256, 0, stream_>>>(
                    pack_all, kv_pool_.d_page_tables(),
                    kv_pool_.d_comp_kv_pool(), kv_pool_.d_comp_kv_fp4_pool(),
                    kv_pool_.d_idx_k_pool(), kv_pool_.d_idx_k_packed_pool(),
                    h_slot_ids[0], src_idx, c_start_all, M, kv_pool_.max_pages_per_slot());
            }
            if (op_prof_) {
                cudaEventRecord(prof_ev1_, stream_);
                cudaEventSynchronize(prof_ev1_);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, prof_ev0_, prof_ev1_);
                op_prof_->attn_comp_ms += static_cast<double>(ms);
            }
            return check_cuda(cudaGetLastError(), "run_kv_source_write(local_r1_356b)", err_out);
        }
        // Pass 11B fallback: In SP mode, compute [M/4, 512] BF16 + comp_norm locally and AllGather d_comp_latent_!
        if (shard_kv) {
            __nv_bfloat16* lat_sp = d_comp_latent_ + sp_ro * kHeadDim;
            if (M_sp > 0) {
                if (!check_cuda(launch_linear_dense<true, 0>(
                                    x_sp, lw.comp_wkv.data, lw.comp_wkv.dtype, lat_sp,
                                    M_sp, kHeadDim, kHiddenSize, 1.0f, nullptr, stream_),
                                "kv_source r1 shard comp_wkv", err_out)) {
                    return false;
                }
                rt_rmsnorm_bf16_inplace_kernel<<<M_sp, 256, 0, stream_>>>(
                    lat_sp, lw.comp_norm.data, lw.comp_norm.dtype, M_sp, kHeadDim, kRmsNormEps,
                    kv_fault, fault_rows, fault_slot, nullptr, fault_seq_, kv_fault_pos, d_positions_ + sp_ro);
            }
            const cudaStream_t ag_s = (comm_s != nullptr) ? comm_s : stream_;
            if (ag_s != stream_) {
                if (!check_cuda(cudaEventRecord(pp_ev_kv_ready_, stream_), "kv_ag ready", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(ag_s, pp_ev_kv_ready_, 0), "kv_ag wait", err_out)) {
                    return false;
                }
            }
            if (!run_sp_allgather_bytes(
                    lat_sp, d_comp_latent_,
                    static_cast<size_t>(M_sp_stride) * kHeadDim * sizeof(__nv_bfloat16),
                    ag_s, err_out)) {
                return false;
            }
            if (ag_s != stream_) {
                if (!check_cuda(cudaEventRecord(pp_ev_kv_done_, ag_s), "kv_ag done", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(stream_, pp_ev_kv_done_, 0), "kv_ag stream wait", err_out)) {
                    return false;
                }
            }
        } else {
            if (!check_cuda(launch_linear_dense<true, 0>(
                                d_x_in, lw.comp_wkv.data, lw.comp_wkv.dtype, d_comp_latent_,
                                M, kHeadDim, kHiddenSize, 1.0f, nullptr, s, force_prefill_class_active_),
                            "kv_source r1 comp_wkv", err_out)) {
                return false;
            }
            rt_rmsnorm_bf16_inplace_kernel<<<M, 256, 0, s>>>(
                d_comp_latent_, lw.comp_norm.data, lw.comp_norm.dtype, M, kHeadDim, kRmsNormEps,
                kv_fault, fault_rows, fault_slot, nullptr, fault_seq_, kv_fault_pos, d_positions_, kv_fault_seq_ptr);
        }
    } else {
        // L in {2, 8, 14}: 2:1 softmax-pooled compression with exact odd-token carry!
        const int wg_rows = lw.comp_wgate.rows;
        const bool use_local_pair_356b =
            enc_cqsp64_enabled_ &&
            env_enc_cqsp64() &&
            lw.comp_wgate.valid() && wg_rows > 0 &&
            (lw.idx_wk.dtype == ds41::pack::DTYPE_BF16) &&
            ds41::prefill_cqsp64::can_use_local_pair_comp_kv(
                shard_kv, weights_->world_size(), ratio, M, M_sp_stride,
                h_slot_ids, h_positions,
                kv_pool_.has_any_spec_snapshot(), kv_pool_.has_active_fork());
        if (use_local_pair_356b) {
            // Pass 15M Pillar 4: Local-Pair 2:1 comp_kv (11.5x smaller wire: 356 B / 2 tok = 178 B/row!)
            // Because M_sp_stride & p0 are even, every pair (2k, 2k+1) lives on the same rank!
            // Run ckv+cscore -> pool_2to1 -> comp_norm -> idx_wk -> RoPE -> FP4 quant locally on M/4
            // rows, AllGather ONLY 356 B/pair, then scatter directly into all paged pools (0-ULP!).
            const int pairs_stride = M_sp_stride / 2;
            const int pairs_local  = M_sp / 2;
            const int pairs_total  = M / 2;
            const int c_start_all  = h_positions[0] / 2;
            const int c_idx_base   = c_start_all + R * pairs_stride;
            float* ckv_sp = d_comp_ckv_ + sp_ro * kHeadDim;
            float* csc_sp = d_comp_cscore_ + sp_ro * static_cast<size_t>(wg_rows);
            __nv_bfloat16* lat_pairs_sp = d_comp_latent_ + static_cast<size_t>(R) * pairs_stride * kHeadDim;
            uint8_t* pack_all = reinterpret_cast<uint8_t*>(d_comp_ckv_); // M_pad*2048 B >> M_pad*178 B
            uint8_t* pack_q   = pack_all + static_cast<size_t>(R) * pairs_stride * ds41::prefill_cqsp64::kCompKvPairWireBytes;
            if (pairs_local > 0) {
                if (!check_cuda(launch_linear_dense<false, 0>(
                                    x_sp, lw.comp_wkv.data, lw.comp_wkv.dtype, ckv_sp,
                                    M_sp, kHeadDim, kHiddenSize, 1.0f, nullptr, stream_),
                                "kv_source local_pair comp_wkv", err_out) ||
                    !check_cuda(launch_linear_dense<false, 0>(
                                    x_sp, lw.comp_wgate.data, lw.comp_wgate.dtype, csc_sp,
                                    M_sp, wg_rows, kHiddenSize, 1.0f, nullptr, stream_),
                                "kv_source local_pair comp_wgate", err_out)) {
                    return false;
                }
                ds41::prefill_cqsp64::rt_prefill_csa2_local_pool_2to1_kernel<<<
                    dim3((kHeadDim + 255) / 256, pairs_local), 256, 0, stream_>>>(
                    ckv_sp, csc_sp, lat_pairs_sp, pairs_local, wg_rows);
                rt_rmsnorm_bf16_inplace_kernel<<<pairs_local, 256, 0, stream_>>>(
                    lat_pairs_sp, lw.comp_norm.data, lw.comp_norm.dtype, pairs_local, kHeadDim, kRmsNormEps,
                    kv_fault, nullptr, fault_slot, nullptr, fault_seq_, kv_fault_pos, nullptr);
                ds41::prefill_cqsp64::rt_prefill_csa2_pack_356b_local_kernel<<<
                    (pairs_local + 7) / 8, 128, 0, stream_>>>(
                    lat_pairs_sp,
                    static_cast<const __nv_bfloat16*>(lw.idx_wk.data),
                    lw.idx_k_norm.data, lw.idx_k_norm.dtype,
                    freqs32, pack_q, pairs_local, c_idx_base, kRmsNormEps);
            }
            const cudaStream_t ag_s = (comm_s != nullptr) ? comm_s : stream_;
            if (ag_s != stream_) {
                if (!check_cuda(cudaEventRecord(pp_ev_kv_ready_, stream_), "kv_ag356 ready", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(ag_s, pp_ev_kv_ready_, 0), "kv_ag356 wait", err_out)) {
                    return false;
                }
            }
            if (!run_sp_allgather_bytes(
                    pack_q, pack_all,
                    static_cast<size_t>(pairs_stride) * ds41::prefill_cqsp64::kCompKvPairWireBytes,
                    ag_s, err_out)) {
                return false;
            }
            if (ag_s != stream_) {
                if (!check_cuda(cudaEventRecord(pp_ev_kv_done_, ag_s), "kv_ag356 done", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(stream_, pp_ev_kv_done_, 0), "kv_ag356 stream wait", err_out)) {
                    return false;
                }
            }
            if (pairs_total > 0) {
                ds41::prefill_cqsp64::rt_prefill_csa2_scatter_356b_to_pools_kernel<<<
                    (pairs_total + 7) / 8, 256, 0, stream_>>>(
                    pack_all, kv_pool_.d_page_tables(),
                    kv_pool_.d_comp_kv_pool(), kv_pool_.d_comp_kv_fp4_pool(),
                    kv_pool_.d_idx_k_pool(), kv_pool_.d_idx_k_packed_pool(),
                    h_slot_ids[0], src_idx, c_start_all, pairs_total, kv_pool_.max_pages_per_slot());
            }
            if (op_prof_) {
                cudaEventRecord(prof_ev1_, stream_);
                cudaEventSynchronize(prof_ev1_);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, prof_ev0_, prof_ev1_);
                op_prof_->attn_comp_ms += static_cast<double>(ms);
            }
            return check_cuda(cudaGetLastError(), "run_kv_source_write(local_pair_356b)", err_out);
        }
        // Pass 18E: Generalized Local-Pair 2:1 356B comp_kv for ANY M >= 16 (odd M and/or odd M_sp_stride)!
        // Fixes the +3 collectives & +50 MB FP32 RoCE regression on M=16250, M=16161, and PF_4K (M=4111)
        // with 100% 0-ULP bit-exactness (env kill-switch: DS41_LOCAL_PAIR_KV_ANY_M=0).
        const bool any_m_elig =
            env_enc_cqsp64() &&
            ds41::prefill_cqsp64::env_local_pair_kv_any_m() &&
            lw.comp_wgate.valid() && wg_rows > 0 &&
            (lw.idx_wk.dtype == ds41::pack::DTYPE_BF16) &&
            ds41::prefill_cqsp64::can_use_local_pair_comp_kv_any_m(
                shard_kv, weights_->world_size(), ratio, M, M_sp_stride,
                h_slot_ids, h_positions,
                kv_pool_.has_any_spec_snapshot(), kv_pool_.has_active_fork());
        const size_t ckv_cap_b = static_cast<size_t>(M_sp_stride) * 4u * kHeadDim * sizeof(float);
        const size_t lat_cap_b = static_cast<size_t>(M_sp_stride) * 4u * kHeadDim * sizeof(__nv_bfloat16);
        const auto any_plan = any_m_elig
            ? ds41::prefill_cqsp64::LocalPairAnyMPlan::build(M, M_sp_stride, wg_rows, ckv_cap_b, lat_cap_b)
            : ds41::prefill_cqsp64::LocalPairAnyMPlan{};
        if (any_plan.valid) {
            const int c_start_all = h_positions[0] / 2;
            const int pairs_loc   = any_plan.pairs_local[R];
            const int row_off_loc = any_plan.loc_pair_row0[R];
            const int c_idx_base  = c_start_all + any_plan.g_pair0[R];
            float* ckv_sp = d_comp_ckv_ + sp_ro * kHeadDim;
            float* csc_sp = d_comp_cscore_ + sp_ro * static_cast<size_t>(wg_rows);
            __nv_bfloat16* lat_pairs_sp =
                d_comp_latent_ + static_cast<size_t>(R) * any_plan.pairs_stride * kHeadDim;
            // Disjoint second half of d_comp_latent_ holds <= 2 raw FP32 trailer rows before pack_q overwrites d_comp_ckv_!
            uint8_t* raw_tmp_base = reinterpret_cast<uint8_t*>(
                d_comp_latent_ + static_cast<size_t>(4) * any_plan.pairs_stride * kHeadDim);
            uint8_t* pack_all = reinterpret_cast<uint8_t*>(d_comp_ckv_);
            uint8_t* pack_q   = pack_all + static_cast<size_t>(R) * any_plan.q_bytes;

            if (M_sp > 0) {
                if (!check_cuda(launch_linear_dense<false, 0>(
                                    x_sp, lw.comp_wkv.data, lw.comp_wkv.dtype, ckv_sp,
                                    M_sp, kHeadDim, kHiddenSize, 1.0f, nullptr, stream_),
                                "kv_source any_m comp_wkv", err_out) ||
                    !check_cuda(launch_linear_dense<false, 0>(
                                    x_sp, lw.comp_wgate.data, lw.comp_wgate.dtype, csc_sp,
                                    M_sp, wg_rows, kHiddenSize, 1.0f, nullptr, stream_),
                                "kv_source any_m comp_wgate", err_out)) {
                    return false;
                }
                if (pairs_loc > 0) {
                    ds41::prefill_cqsp64::rt_prefill_csa2_local_pool_2to1_off_kernel<<<
                        dim3((kHeadDim + 255) / 256, pairs_loc), 256, 0, stream_>>>(
                        ckv_sp, csc_sp, lat_pairs_sp, row_off_loc, pairs_loc, wg_rows);
                }
            }
            // Stage the <= 2 boundary/carry raw FP32 rows into disjoint raw_tmp_base BEFORE writing pack_q!
            const int raw_elems = kHeadDim + wg_rows;
            const int raw_blks  = (raw_elems + 255) / 256;
            int tr_slot = 0;
            if (any_plan.s_odd) {
                float* tr_dst = reinterpret_cast<float*>(raw_tmp_base + static_cast<size_t>(tr_slot) * any_plan.raw_row_bytes);
                ds41::prefill_cqsp64::rt_prefill_csa2_pack_raw_row_kernel<<<raw_blks, 256, 0, stream_>>>(
                    ckv_sp, csc_sp, tr_dst, any_plan.bdy_local_row[R], wg_rows);
                ++tr_slot;
            }
            if (any_plan.m_odd) {
                float* tr_dst = reinterpret_cast<float*>(raw_tmp_base + static_cast<size_t>(tr_slot) * any_plan.raw_row_bytes);
                const int carry_row = (R == 3) ? any_plan.carry_local_row : -1;
                ds41::prefill_cqsp64::rt_prefill_csa2_pack_raw_row_kernel<<<raw_blks, 256, 0, stream_>>>(
                    ckv_sp, csc_sp, tr_dst, carry_row, wg_rows);
                ++tr_slot;
            }
            if (pairs_loc > 0) {
                rt_rmsnorm_bf16_inplace_kernel<<<pairs_loc, 256, 0, stream_>>>(
                    lat_pairs_sp, lw.comp_norm.data, lw.comp_norm.dtype, pairs_loc, kHeadDim, kRmsNormEps,
                    kv_fault, nullptr, fault_slot, nullptr, fault_seq_, kv_fault_pos, nullptr);
                ds41::prefill_cqsp64::rt_prefill_csa2_pack_356b_local_kernel<<<
                    (pairs_loc + 7) / 8, 128, 0, stream_>>>(
                    lat_pairs_sp,
                    static_cast<const __nv_bfloat16*>(lw.idx_wk.data),
                    lw.idx_k_norm.data, lw.idx_k_norm.dtype,
                    freqs32, pack_q, pairs_loc, c_idx_base, kRmsNormEps);
            }
            if (any_plan.extra_raw_rows > 0) {
                if (!check_cuda(cudaMemcpyAsync(
                        pack_q + any_plan.trailer_off, raw_tmp_base,
                        static_cast<size_t>(any_plan.extra_raw_rows) * any_plan.raw_row_bytes,
                        cudaMemcpyDeviceToDevice, stream_), "kv_any_m trailer d2d", err_out)) {
                    return false;
                }
            }
            const cudaStream_t ag_s = (comm_s != nullptr) ? comm_s : stream_;
            if (ag_s != stream_) {
                if (!check_cuda(cudaEventRecord(pp_ev_kv_ready_, stream_), "kv_any_m ready", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(ag_s, pp_ev_kv_ready_, 0), "kv_any_m wait", err_out)) {
                    return false;
                }
            }
            if (!run_sp_allgather_bytes(pack_q, pack_all, any_plan.q_bytes, ag_s, err_out)) {
                return false;
            }
            if (ag_s != stream_) {
                if (!check_cuda(cudaEventRecord(pp_ev_kv_done_, ag_s), "kv_any_m done", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(stream_, pp_ev_kv_done_, 0), "kv_any_m stream wait", err_out)) {
                    return false;
                }
            }
            const int complete_pairs = any_plan.pairs_local[0] + any_plan.pairs_local[1] +
                                       any_plan.pairs_local[2] + any_plan.pairs_local[3];
            if (complete_pairs > 0) {
                ds41::prefill_cqsp64::rt_prefill_csa2_scatter_356b_any_m_kernel<<<
                    (complete_pairs + 7) / 8, 256, 0, stream_>>>(
                    pack_all, kv_pool_.d_page_tables(),
                    kv_pool_.d_comp_kv_pool(), kv_pool_.d_comp_kv_fp4_pool(),
                    kv_pool_.d_idx_k_pool(), kv_pool_.d_idx_k_packed_pool(),
                    h_slot_ids[0], src_idx, c_start_all, kv_pool_.max_pages_per_slot(),
                    any_plan.q_bytes,
                    any_plan.pairs_local[0], any_plan.pairs_local[1],
                    any_plan.pairs_local[2], any_plan.pairs_local[3],
                    any_plan.g_pair0[0], any_plan.g_pair0[1],
                    any_plan.g_pair0[2], any_plan.g_pair0[3]);
            }
            if (any_plan.s_odd) {
                // Pool, norm, pack & scatter the 2 straddling pairs (R0/R1 and R2/R3) using idle d_comp_latent_!
                __nv_bfloat16* lat_str2 = d_comp_latent_;
                uint8_t* str2_356 = reinterpret_cast<uint8_t*>(d_comp_latent_ + 2 * kHeadDim);
                ds41::prefill_cqsp64::rt_prefill_csa2_pool_straddle2_kernel<<<
                    dim3((kHeadDim + 255) / 256, 2), 256, 0, stream_>>>(
                    pack_all, any_plan.q_bytes, any_plan.trailer_off, lat_str2, wg_rows);
                rt_rmsnorm_bf16_inplace_kernel<<<2, 256, 0, stream_>>>(
                    lat_str2, lw.comp_norm.data, lw.comp_norm.dtype, 2, kHeadDim, kRmsNormEps,
                    kv_fault, nullptr, fault_slot, nullptr, fault_seq_, kv_fault_pos, nullptr);
                const int sp_idx[2] = {any_plan.straddle_pair0, any_plan.straddle_pair1};
                for (int si = 0; si < 2; ++si) {
                    uint8_t* p356 = str2_356 + static_cast<size_t>(si) * ds41::prefill_cqsp64::kCompKvPairWireBytes;
                    ds41::prefill_cqsp64::rt_prefill_csa2_pack_356b_local_kernel<<<1, 128, 0, stream_>>>(
                        lat_str2 + static_cast<size_t>(si) * kHeadDim,
                        static_cast<const __nv_bfloat16*>(lw.idx_wk.data),
                        lw.idx_k_norm.data, lw.idx_k_norm.dtype,
                        freqs32, p356, /*pairs_local=*/1, c_start_all + sp_idx[si], kRmsNormEps);
                    ds41::prefill_cqsp64::rt_prefill_csa2_scatter_356b_to_pools_kernel<<<1, 256, 0, stream_>>>(
                        p356, kv_pool_.d_page_tables(),
                        kv_pool_.d_comp_kv_pool(), kv_pool_.d_comp_kv_fp4_pool(),
                        kv_pool_.d_idx_k_pool(), kv_pool_.d_idx_k_packed_pool(),
                        h_slot_ids[0], src_idx, c_start_all + sp_idx[si], /*n_pairs_total=*/1,
                        kv_pool_.max_pages_per_slot());
                }
            }
            if (any_plan.m_odd) {
                const size_t carry_off =
                    static_cast<size_t>(3) * any_plan.q_bytes + any_plan.trailer_off +
                    (any_plan.s_odd ? any_plan.raw_row_bytes : 0u);
                const float* carry_raw = reinterpret_cast<const float*>(pack_all + carry_off);
                if (kv_fault != nullptr) {
                    rt_csa2_check_even_carry_kernel<<<1, 256, 0, stream_>>>(
                        carry_raw, (wg_rows > 0) ? (carry_raw + kHeadDim) : nullptr,
                        nullptr, nullptr, 1, wg_rows,
                        kv_fault, kv_fault_pos, kv_fault_seq_ptr, fault_seq_,
                        h_slot_ids[0], h_positions[M - 1]);
                }
                ds41::prefill_cqsp64::rt_prefill_csa2_save_trailer_carry_kernel<<<
                    (kHeadDim + 255) / 256, 256, 0, stream_>>>(
                    carry_raw,
                    kv_pool_.d_carry_ckv(), kv_pool_.d_carry_cscore(), kv_pool_.d_carry_pos(),
                    h_slot_ids[0], src_idx, wg_rows, h_positions[M - 1]);
            }
            if (op_prof_) {
                cudaEventRecord(prof_ev1_, stream_);
                cudaEventSynchronize(prof_ev1_);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, prof_ev0_, prof_ev1_);
                op_prof_->attn_comp_ms += static_cast<double>(ms);
            }
            return check_cuda(cudaGetLastError(), "run_kv_source_write(local_pair_356b_any_m)", err_out);
        }
        // Pass 11B fallback: In SP mode, compute [M/4, 512] FP32 ckv + [M/4, wg_rows] FP32 cscore locally
        // and AllGather ONLY compact ckv + cscore (eliminates 20 MiB d_x_norm_ AG -> 0-ULP exact!).
        if (shard_kv) {
            float* ckv_sp = d_comp_ckv_ + sp_ro * kHeadDim;
            float* csc_sp = d_comp_cscore_ + sp_ro * static_cast<size_t>(wg_rows);
            if (M_sp > 0) {
                if (!check_cuda(launch_linear_dense<false, 0>(
                                    x_sp, lw.comp_wkv.data, lw.comp_wkv.dtype, ckv_sp,
                                    M_sp, kHeadDim, kHiddenSize, 1.0f, nullptr, stream_),
                                "run_kv_source_write sp comp_wkv", err_out)) {
                    return false;
                }
                if (lw.comp_wgate.valid() && wg_rows > 0) {
                    if (!check_cuda(launch_linear_dense<false, 0>(
                                        x_sp, lw.comp_wgate.data, lw.comp_wgate.dtype, csc_sp,
                                        M_sp, wg_rows, kHiddenSize, 1.0f, nullptr, stream_),
                                    "run_kv_source_write sp comp_wgate", err_out)) {
                        return false;
                    }
                }
            }
            const cudaStream_t ag_s = (comm_s != nullptr) ? comm_s : stream_;
            if (ag_s != stream_) {
                if (!check_cuda(cudaEventRecord(pp_ev_kv_ready_, stream_), "kv_ag2 ready", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(ag_s, pp_ev_kv_ready_, 0), "kv_ag2 wait", err_out)) {
                    return false;
                }
            }
            if (!run_sp_allgather_bytes(
                    ckv_sp, d_comp_ckv_,
                    static_cast<size_t>(M_sp_stride) * kHeadDim * sizeof(float),
                    ag_s, err_out)) {
                return false;
            }
            if (lw.comp_wgate.valid() && wg_rows > 0) {
                if (!run_sp_allgather_bytes(
                        csc_sp, d_comp_cscore_,
                        static_cast<size_t>(M_sp_stride) * static_cast<size_t>(wg_rows) * sizeof(float),
                        ag_s, err_out)) {
                    return false;
                }
            }
            if (ag_s != stream_) {
                if (!check_cuda(cudaEventRecord(pp_ev_kv_done_, ag_s), "kv_ag2 done", err_out) ||
                    !check_cuda(cudaStreamWaitEvent(stream_, pp_ev_kv_done_, 0), "kv_ag2 stream wait", err_out)) {
                    return false;
                }
            }
        } else {
            if (!check_cuda(launch_linear_dense<false, 0>(
                                d_x_in, lw.comp_wkv.data, lw.comp_wkv.dtype, d_comp_ckv_,
                                M, kHeadDim, kHiddenSize, 1.0f, nullptr, s, force_prefill_class_active_),
                            "kv_source comp_wkv", err_out) ||
                !check_cuda(launch_linear_dense<false, 0>(
                                d_x_in, lw.comp_wgate.data, lw.comp_wgate.dtype, d_comp_cscore_,
                                M, wg_rows, kHiddenSize, 1.0f, nullptr, s, force_prefill_class_active_),
                            "kv_source comp_wgate", err_out)) {
                return false;
            }
        }

        int32_t* d_pair_even = d_comp_pair_even_;
        int32_t* d_save_even = d_comp_save_even_;
        if (!comp_pair_preloaded_) {
            rt_csa2_build_pairs_kernel<<<(M + 255) / 256, 256, 0, s>>>(
                d_slot_ids_, d_positions_, d_pair_even, d_save_even, M);
            if (kv_pool_.has_active_fork() && d_fork_meta_ != nullptr && M <= 32) {
                rt_fork_fix_pair_kernel<<<1, 32, 0, s>>>(
                    static_cast<const ForkMetaDev*>(d_fork_meta_), d_slot_ids_, d_positions_, d_pair_even, M);
            }
        }
        rt_csa2_pool_2to1_kernel<<<dim3((kHeadDim + 255) / 256, M), 256, 0, s>>>(
            d_comp_ckv_, d_comp_cscore_, d_slot_ids_, d_positions_, d_pair_even,
            kv_pool_.d_carry_ckv(), kv_pool_.d_carry_cscore(), kv_pool_.d_carry_pos(),
            d_comp_latent_, M, src_idx, wg_rows);
        if (kv_fault != nullptr) {
            rt_csa2_check_even_carry_kernel<<<M, 256, 0, s>>>(
                d_comp_ckv_, d_comp_cscore_, d_slot_ids_, d_positions_,
                M, wg_rows, kv_fault, kv_fault_pos, kv_fault_seq_ptr, fault_seq_);
        }
        rt_csa2_save_even_carry_kernel<<<dim3((kHeadDim + 255) / 256, M), 256, 0, s>>>(
            d_comp_ckv_, d_comp_cscore_, d_slot_ids_, d_positions_, d_save_even,
            kv_pool_.d_carry_ckv(), kv_pool_.d_carry_cscore(), kv_pool_.d_carry_pos(),
            M, src_idx, wg_rows);
        if (kv_pool_.has_any_spec_snapshot()) {
            rt_csa2_record_spec_even_kernel<<<dim3((kHeadDim + 255) / 256, M), 256, 0, s>>>(
                d_comp_ckv_, d_comp_cscore_, d_slot_ids_, d_positions_,
                kv_pool_.d_slot_snap_base(),
                kv_pool_.d_spec_even_ckv(), kv_pool_.d_spec_even_cscore(), kv_pool_.d_spec_even_pos(),
                M, src_idx, wg_rows);
        }
        rt_rmsnorm_bf16_inplace_kernel<<<M, 256, 0, s>>>(
            d_comp_latent_, lw.comp_norm.data, lw.comp_norm.dtype, M, kHeadDim, kRmsNormEps,
            kv_fault, one_slot ? nullptr : d_slot_ids_, fault_slot, d_positions_, fault_seq_,
            kv_fault_pos, d_positions_, kv_fault_seq_ptr); // row m is batch row m here
    }

    // Write packed MLA and index keys, plus optional BF16 shadows.
    // Three writers store equal values in different bytes:
    //   - rt_prefill_csa2_pack_356b_local_kernel (sharded chunk, above): keeps nibble 8 (-0) in the
    //     comp entry and encodes the index key once;
    //   - rt_csa2_write_compressed_pool_kernel: nibble 8 becomes 0, index key encoded once;
    //   - rt_prefill_csa2_write_compressed_pool_opt_kernel (M >= 129): nibble 8 becomes 0, and the
    //     index key is encoded a second time with a new scale. It also re-encodes the rows of the
    //     first page that earlier chunks wrote.
    // kv_write_form picks the bytes. On two to four nodes, chunks of the prefill class (BINV=1 prefill of
    // up to 2,048 rows, or DS41_PREFIX_MICRO_CONT) must write the bytes of the first writer and leave the
    // kept rows alone, at every M: a batch of short prompts and a continuation equal the sharded chunk or
    // the single prompt they stand for. One node has no sharded chunk: there all rows, those of decode
    // steps too, get the bytes of the third writer.
    const auto form = kv_layout::kv_write_form(weights_->world_size(), M, force_prefill_class_active_,
                                               kv_pool_.has_active_fork());
    bool comp_contig = form.eight_rows && env_prefill_opt_enabled() &&
                       (lw.idx_wk.dtype == ds41::pack::DTYPE_BF16) &&
                       (ratio == 1 || ratio == 2);
    if (comp_contig) {
        const int s0 = h_slot_ids[0], p0 = h_positions[0];
        for (int i = 1; i < M; ++i) {
            if (h_slot_ids[i] != s0 || h_positions[i] != p0 + i) {
                comp_contig = false;
                break;
            }
        }
    }
    if (comp_contig) {
        const int n_emit = (ratio == 2) ? ((M + (h_positions[0] & 1)) / 2) : M;
        if (n_emit > 0) {
            const PrefillIndexWriter writer{kv_pool_.d_idx_k_packed_pool()};
            const int first = h_positions[0] / ratio;
            const int prefix = first % kKvPageTokens;
            if (prefix) {
                const size_t table = (static_cast<size_t>(h_slot_ids[0]) * kNumKvSources + src_idx) *
                                     kv_pool_.max_pages_per_slot();
                rt_repack_index_prefix_kernel<<<prefix, kIndexHeadDim, 0, s>>>(
                    kv_pool_.d_page_tables() + table + first / kKvPageTokens, writer);
            }
            rt_prefill_csa2_write_compressed_pool_opt_kernel<<<(n_emit + 7) / 8, 128, 0, s>>>(
                d_comp_latent_,
                static_cast<const __nv_bfloat16*>(lw.idx_wk.data),
                lw.idx_k_norm.data, lw.idx_k_norm.dtype,
                d_slot_ids_, d_positions_,
                kv_pool_.d_page_tables(), freqs32,
                kv_pool_.d_comp_kv_pool(), kv_pool_.d_comp_kv_fp4_pool(), kv_pool_.d_idx_k_pool(), writer,
                M, src_idx, ratio, kv_pool_.max_pages_per_slot(), kRmsNormEps);
        }
    } else {
        const auto write_rows = form.rescale_index ? rt_csa2_write_compressed_pool_kernel<true>
                                                   : rt_csa2_write_compressed_pool_kernel<false>;
        write_rows<<<M, 256, 0, s>>>(
            d_comp_latent_,
            lw.idx_wk.data, lw.idx_wk.dtype,
            lw.idx_k_norm.data, lw.idx_k_norm.dtype,
            d_slot_ids_, d_positions_,
            kv_pool_.d_page_tables(), freqs32,
            kv_pool_.d_comp_kv_pool(), kv_pool_.d_comp_kv_fp4_pool(), kv_pool_.d_idx_k_pool(),
            M, src_idx, ratio, kv_pool_.max_pages_per_slot(), kRmsNormEps,
            kv_pool_.d_idx_k_packed_pool(), form.keep_neg_zero);
        if (kv_pool_.has_active_fork() && d_fork_meta_ != nullptr) {
            rt_fork_sync_prefix_comp_kv_kernel<<<8, 256, 0, s>>>(
                static_cast<const ForkMetaDev*>(d_fork_meta_),
                kv_pool_.d_page_tables(),
                kv_pool_.d_comp_kv_pool(),
                kv_pool_.d_comp_kv_fp4_pool(),
                kv_pool_.d_idx_k_pool(),
                kv_pool_.d_idx_k_packed_pool(),
                src_idx, ratio, kv_pool_.max_pages_per_slot());
        }
    }
    if (op_prof_) {
        cudaEventRecord(prof_ev1_, s);
        cudaEventSynchronize(prof_ev1_);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, prof_ev0_, prof_ev1_);
        op_prof_->attn_comp_ms += static_cast<double>(ms);
    }
    return check_cuda(cudaGetLastError(), "run_kv_source_write", err_out);
}

