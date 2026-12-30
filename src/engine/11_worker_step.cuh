// src/engine/11_worker_step.cuh — Worker rank (rank > 0) lockstep step loop
#ifndef DS41_ENGINE_TU
#error "src/engine/11_worker_step.cuh must only be included from src/ds41_engine.cu"
#endif
// ============================================================================
// Worker Rank (rank > 0) Lockstep Step Loop
// ============================================================================
// Shared worker truncate helper used by standalone `CmdTruncateSlot` AND by
// coalesced inline truncate at the top of `CmdDraftDspark`/`CmdForward`!
inline bool exec_worker_truncate_locked(
    ds41_engine_t* engine,
    const std::vector<WireTruncateItem>& trunc_items,
    const WireForkCmd* finish_fork_cmd,
    bool prof
) {
    if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) {
        return false;
    }
    if (!flush_pending_async_checkpoint_locked(engine)) {
        return false;
    }
    auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (finish_fork_cmd != nullptr) {
        if (!exec_finish_fork_locked(engine, *finish_fork_cmd, "worker")) {
            abort_cluster_fatal_locked(engine);
            return false;
        }
    }
    auto& win_slots = engine->worker_scratch.win_slots;
    auto& win_rows  = engine->worker_scratch.win_rows;
    auto& win_pos   = engine->worker_scratch.win_pos;
    win_slots.clear();
    win_rows.clear();
    win_pos.clear();
    for (const auto& item : trunc_items) {
        if (item.tap_batch_row >= 0) {
            std::string terr;
            if (!engine->tp4_runtime.commit_slot_tap_from_batch(
                    item.slot_id, item.tap_batch_row, &terr)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u commit_slot_tap failed: %s\n",
                             engine->cfg.rank, terr.c_str());
                abort_cluster_fatal_locked(engine);
                return false;
            }
        }
        if (!engine->tp4_runtime.kv_pool().truncate_slot(
                item.slot_id, item.new_len, engine->tp4_runtime.stream())) {
            abort_cluster_fatal_locked(engine);
            return false;
        }
        engine->tp4_runtime.clear_rolled_back_slot_fault(item.slot_id, item.new_len);
        engine->tp4_runtime.truncate_dspark_window_slot(item.slot_id, item.new_len);
        if (item.batch_start_row >= 0 && item.base_pos >= 0 && item.new_len > item.base_pos) {
            const int n_valid = item.new_len - item.base_pos;
            for (int r = 0; r < n_valid; ++r) {
                win_slots.push_back(item.slot_id);
                win_rows.push_back(item.batch_start_row + r);
                win_pos.push_back(item.base_pos + r);
            }
        }
        truncate_slot_history_locked(engine, item.slot_id, item.new_len);
    }
    if (!win_slots.empty() && engine->tp4_runtime.has_dspark()) {
        std::string werr;
        if (!engine->tp4_runtime.commit_dspark_window_from_batch(
                win_slots.data(), win_rows.data(), win_pos.data(),
                static_cast<int>(win_slots.size()), &werr,
                engine->tp4_runtime.dspark_fast_p17f_enabled())) {
            std::fprintf(stderr, "[ds41_engine] worker rank=%u commit_dspark_window failed: %s\n",
                         engine->cfg.rank, werr.c_str());
            abort_cluster_fatal_locked(engine);
            return false;
        }
    }
    if (prof) {
        const double ms = StepProfileStats::ms_since(t0);
        engine->decode_prof.spec_truncate_ms += ms;
        engine->decode_prof.step_total_ms += ms;
    }
    return true;
}

// DS41_PREFILL_SLICE: run the worker's chunk to its next cut or its end.
inline ds41_status_t worker_advance_prefill_slice_locked(ds41_engine_t* engine, bool start) {
    auto& s = engine->slice;
    const SliceStep st = drive_prefill_slice_locked(engine, start);
    if (st == SliceStep::Failed) {
        if (s.has_vision_roce_tx) {
            engine->cluster.abort_after_vision_fault();
            s.has_vision_roce_tx = false;
            s.vision_tx_is_roce = false;
        }
        return DS41_ERR_INTERNAL;
    }
    if (st == SliceStep::Suspended) {
        if (s.has_vision_roce_tx) s.vision_tx_tp = std::chrono::steady_clock::now();
        return DS41_OK;
    }
    if (!finish_sliced_engram_locked(engine)) {
        if (s.has_vision_roce_tx) {
            engine->cluster.abort_after_vision_fault();
            s.has_vision_roce_tx = false;
            s.vision_tx_is_roce = false;
        }
        return DS41_ERR_INTERNAL;
    }
    s.has_vision_roce_tx = false;
    s.vision_tx_is_roce = false;
    for (const auto& p : s.parts) {
        const int32_t* const slot = s.slot_ids.data() + p.first;
        const int32_t* const pos = s.positions.data() + p.first;
        prime_hfd_after_prefill_forward_locked(engine, slot, pos, p.rows, p.prompt_total_len, p.fout);
        log_prefill_digest_locked(engine, *slot, *pos, p.rows, p.prompt_total_len);
    }
    engine->metrics.steps_total++;
    return DS41_OK;
}

// A fault while a picture waits for its forward: says whether this rank got the command late (the other ranks waited, see
// late_command_vote_locked), and whether it was busy or stopped before that. "ms ago" counts from the end of that vote and the copy.
inline void log_staged_picture(const ds41_engine_t* engine) noexcept {
    std::fprintf(stderr,
        "[ds41_engine] worker rank=%u: got the picture command %lld ms ago over %s; the look for commands that found it took %lld ms and came %lld ms after the one before\n",
        engine->cfg.rank, static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - engine->worker_staged_vis_tp).count()),
        engine->worker_vis_tcp ? "TCP" : "the cables",
        static_cast<long long>(engine->worker_vis_poll_ms), static_cast<long long>(engine->worker_vis_away_ms));
}

inline ds41_status_t step_worker_dispatch_locked(ds41_engine_t* engine, ds41::phase_stats::Timer& timer) {
    int32_t reset_slot_id = -1;
    int32_t spec_k_cmd = 0;
    auto& ws = engine->worker_scratch;
    auto& slot_ids = ws.slot_ids;
    auto& token_ids = ws.token_ids;
    auto& positions = ws.positions;
    auto& sample_params = ws.sample_params;
    auto& trunc_items = ws.trunc_items;
    auto& bv_reqs = ws.bv_reqs;
    auto& inline_snap_slots = ws.inline_snap_slots;
    auto& inline_snap_ks = ws.inline_snap_ks;
    auto& inline_la_tokens = ws.inline_la_tokens;
    auto& worker_p19c_tables = ws.p19c_tables;
    auto& worker_p19c_suffix_tbls = ws.p19c_suffix_tbls;
    auto& worker_p25b_oco_inv_tau = ws.p25b_oco_inv_tau;
    auto& worker_p25b_sp_tbls = ws.p25b_sp_tbls;
    auto& worker_p25b_hfd_masked_slots = ws.p25b_hfd_masked_slots;
    slot_ids.clear();
    token_ids.clear();
    positions.clear();
    sample_params.clear();
    trunc_items.clear();
    bv_reqs.clear();
    inline_snap_slots.clear();
    inline_snap_ks.clear();
    inline_la_tokens.clear();
    worker_p19c_tables.clear();
    worker_p19c_suffix_tbls.clear();
    worker_p25b_oco_inv_tau.clear();
    worker_p25b_sp_tbls.clear();
    worker_p25b_hfd_masked_slots.clear();
    bool has_sp = false;
    uint32_t fwd_flags = 0u;
    uint32_t prompt_total_len = 0u;
    uint64_t proposal_scales_u64 = 0ULL;
    WireForkCmd fork_cmd{};
    WireEngramLookaheadHdr inline_la_hdr{};
    ds41::ot_fork::SparseForkSupport worker_sparse_fork{};
    bool worker_has_sparse_fork = false;
    bool has_inline_trunc = false;
    bool has_inline_trunc_fork = false;
    WireForkCmd inline_trunc_fork_cmd{};

    int32_t draft_k[ds41::kMaxActiveRequests]{};
    int staged_vis_rem_ms = 0;
    const bool staged_vis_active = (engine->worker_staged_vis_seq != 0u);
    // Bound ONLY genuinely incomplete transfers (unconsumed staged CMD_VISION_CHUNK waiting
    // for CMD_FORWARD, or an orphaned vision flag without a parked slice). Once a sliced vision
    // prefill has synchronized and parked (slice.active()), its vision payload is already
    // consumed at layer 0, so decode interleaving or healthy shutdown flushes (up to 60s) must
    // not trip the staged-transfer watchdog; unexpected EOF still fails closed below.
    const bool incomplete_vis_tx =
        staged_vis_active || (engine->slice.has_vision_roce_tx && !engine->slice.active());
    const bool active_vis_is_roce = staged_vis_active
        ? engine->worker_staged_vis_is_roce
        : engine->slice.vision_tx_is_roce;
    const uint32_t active_vis_deadline_ms = active_vis_is_roce
        ? ds41::vision_roce::kVisionStagedForwardDeadlineMs
        : ds41::vision_roce::kVisionLegacyStagedForwardDeadlineMs;
    int poll_ms = 50;
    if (incomplete_vis_tx) {
        const auto anchor_tp = staged_vis_active
            ? engine->worker_staged_vis_tp
            : engine->slice.vision_tx_tp;
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - anchor_tp).count();
        const long long rem = static_cast<long long>(active_vis_deadline_ms) - elapsed_ms;
        // Poll before firing the watchdog so an already-arrived forward/resume command is
        // consumed even if the deadline elapsed while the worker was busy; when rem <= 0,
        // poll_ms = 0 performs one nonblocking check (keeping full command-body deadlines if a
        // command is ready) and WorkerPollStatus::Timeout below enforces the watchdog.
        staged_vis_rem_ms = (rem > 0LL) ? static_cast<int>(rem) : 0;
        poll_ms = (rem > 0LL) ? std::min<int>(50, staged_vis_rem_ms) : 0;
    }
    const auto poll_t0 = std::chrono::steady_clock::now();
    const auto last_poll = std::exchange(engine->worker_poll_tp, poll_t0);
    const WorkerPollStatus ps = engine->cluster.worker_poll_cmd(
        poll_ms, reset_slot_id, spec_k_cmd, slot_ids, token_ids, positions, sample_params, trunc_items,
        has_sp, fwd_flags, prompt_total_len, &bv_reqs, &proposal_scales_u64, &fork_cmd,
        &inline_snap_slots, &inline_snap_ks, &inline_la_hdr, &inline_la_tokens,
        &worker_sparse_fork, &worker_has_sparse_fork,
        &worker_p19c_tables, &worker_p19c_suffix_tbls,
        &worker_p25b_oco_inv_tau, &worker_p25b_sp_tbls, &worker_p25b_hfd_masked_slots,
        &has_inline_trunc, &has_inline_trunc_fork, &inline_trunc_fork_cmd, draft_k,
        staged_vis_rem_ms);

    if (ps == WorkerPollStatus::CmdVisionChunk) {
        using std::chrono::milliseconds;
        engine->worker_vis_away_ms = std::chrono::duration_cast<milliseconds>(poll_t0 - last_poll).count();
        engine->worker_vis_poll_ms = std::chrono::duration_cast<milliseconds>(std::chrono::steady_clock::now() - poll_t0).count();
        engine->worker_vis_tcp = engine->cluster.last_worker_cmd_tcp();
    }
    if (engine->nvme_kv && ps != WorkerPollStatus::Timeout) engine->nvme_kv->writer.note_activity();
    if (engine->phase_stats.active) {
        namespace phase = ds41::phase_stats;
        auto kind = phase::Other;
        if (ps == WorkerPollStatus::Timeout || ps == WorkerPollStatus::Error) kind = phase::Idle;
        else if (ps == WorkerPollStatus::CmdDraftDspark || ps == WorkerPollStatus::CmdDsparkForkCont) kind = phase::Draft;
        else if (ps == WorkerPollStatus::CmdForward) {
            const bool prefill = ds41::worker_is_prefill(prompt_total_len,
                (fwd_flags & (2u | 4u | kFwdFlagLmHeadSliceTails)) != 0u);
            kind = prefill ? phase::Prefill : phase::Forward;
        } else if (ps == WorkerPollStatus::CmdPrefillResume) kind = phase::Prefill;
        else if (ps == WorkerPollStatus::CmdVisionChunk || ps == WorkerPollStatus::CmdVisionEncode ||
                 ps == WorkerPollStatus::CmdVisionEncodeDp) kind = phase::Vision;
        timer.begin(kind);
    }
    switch (ps) {
        case WorkerPollStatus::Timeout:
            if (!flush_pending_async_checkpoint_locked(engine)) return DS41_ERR_INTERNAL;
            // P1-1/P1-4/P2-10-R: Bounded transport-specific deadline on incomplete vision transfer.
            if (incomplete_vis_tx) {
                const auto anchor_tp = staged_vis_active
                    ? engine->worker_staged_vis_tp
                    : engine->slice.vision_tx_tp;
                const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - anchor_tp).count();
                if (elapsed_ms >= static_cast<long long>(active_vis_deadline_ms)) {
                    if (staged_vis_active) log_staged_picture(engine);
                    std::fprintf(stderr,
                        "[ds41_engine] worker rank=%u FATAL: timed out (%lld ms / limit=%u ms) waiting for %s vision progress (seq=%u sliced=%d)\n",
                        engine->cfg.rank, static_cast<long long>(elapsed_ms), active_vis_deadline_ms,
                        active_vis_is_roce ? "RoCE" : "TCP", engine->worker_staged_vis_seq,
                        engine->slice.has_vision_roce_tx ? 1 : 0);
                    engine->cluster.abort_after_vision_fault();
                    engine->worker_staged_vis_seq = 0u;
                    engine->worker_staged_vis_is_roce = false;
                    engine->slice.has_vision_roce_tx = false;
                    engine->slice.vision_tx_is_roce = false;
                    engine->tp4_runtime.set_next_vision_inject(nullptr);
                    return DS41_ERR_INTERNAL;
                }
            }
            if (nvme_offload_active_locked(engine)) {
                engine->tp2_decode_active = false;
                engine->tp4_runtime.tp2_set_decode_active(false);
                nvme_kv_sync_offload_decode_pause_locked(engine, /*in_decode_step=*/false);
            }
            if (engine->nvme_kv) nvme_kv_maintain_locked(engine);
            return DS41_OK;
        case WorkerPollStatus::CmdShutdown: {
            const bool ckpt_ok = flush_pending_async_checkpoint_locked(engine);
            const bool ckpt_faulted =
                !ckpt_ok || (engine->use_tp4_runtime && engine->tp4_runtime.async_ckpt_faulted());
            const bool clean_shutdown = engine->cluster.is_clean_worker_shutdown();
            // An explicit CMD_SHUTDOWN while a synchronized, already-parked vision slice is
            // suspended (with no unconsumed staged CMD_VISION_CHUNK waiting for CMD_FORWARD)
            // retires the suspended slice cleanly without poisoning the mesh. Unexpected EOF or
            // any unconsumed staged vision transfer remains fatal!
            if (clean_shutdown && engine->worker_staged_vis_seq == 0u &&
                engine->slice.has_vision_roce_tx && engine->slice.active()) {
                abandon_prefill_slice_locked(engine);
                if (engine->use_tp4_runtime) {
                    engine->tp4_runtime.set_next_vision_inject(nullptr);
                    if (ckpt_faulted || engine->tp4_runtime.teardown_quarantined()) {
                        return DS41_ERR_INTERNAL;
                    }
                }
                return ckpt_faulted ? DS41_ERR_INTERNAL : DS41_ERR_NOT_FOUND;
            }
            if (engine->worker_staged_vis_seq != 0u || engine->slice.has_vision_roce_tx) {
                if (engine->worker_staged_vis_seq != 0u) log_staged_picture(engine);
                std::fprintf(stderr,
                    "[ds41_engine] worker rank=%u FATAL: unexpected control EOF with staged/active vision transfer (seq=%u)\n",
                    engine->cfg.rank, engine->worker_staged_vis_seq);
                engine->cluster.abort_after_vision_fault();
                engine->worker_staged_vis_seq = 0u;
                engine->worker_staged_vis_is_roce = false;
                engine->slice.has_vision_roce_tx = false;
                engine->slice.vision_tx_is_roce = false;
                if (engine->use_tp4_runtime) engine->tp4_runtime.set_next_vision_inject(nullptr);
                return DS41_ERR_INTERNAL;
            }
            engine->worker_staged_vis_seq = 0u;
            engine->worker_staged_vis_is_roce = false;
            if (engine->use_tp4_runtime) engine->tp4_runtime.set_next_vision_inject(nullptr);
            return ckpt_faulted ? DS41_ERR_INTERNAL : DS41_ERR_NOT_FOUND;
        }
        case WorkerPollStatus::Error:
            if (engine->use_tp4_runtime) engine->tp4_runtime.cancel_pending_async_checkpoint(-1);
            if (engine->worker_staged_vis_seq != 0u) {
                log_staged_picture(engine);
                engine->cluster.abort_after_vision_fault();
            }
            engine->worker_staged_vis_seq = 0u;
            engine->worker_staged_vis_is_roce = false;
            if (engine->use_tp4_runtime) engine->tp4_runtime.set_next_vision_inject(nullptr);
            if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "worker poll error");
            return DS41_ERR_INTERNAL;
        case WorkerPollStatus::CmdVisionChunk: {
            if (!engine->vision_enabled) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u FATAL: received CmdVisionChunk while --vision is disabled\n",
                             engine->cfg.rank);
                engine->cluster.abort_after_vision_fault();
                return DS41_ERR_INTERNAL;
            }
            const auto& vpos = engine->cluster.last_worker_vis_positions();
            const uint32_t vis_seq = engine->cluster.last_worker_vis_chunk_seq();
            const bool is_roce_vis = engine->cluster.last_worker_vis_roce_mode();
            // Establish RAII vision transaction ownership before any throwing copy or RoCE launch,
            // transferring it to `worker_staged_vis_seq` only once staging commits cleanly.
            struct WorkerVisTxGuard {
                ds41_engine_t* eng = nullptr;
                bool active = true;
                ~WorkerVisTxGuard() noexcept {
                    if (active && eng) {
                        eng->cluster.abort_after_vision_fault();
                        eng->worker_staged_vis_seq = 0u;
                        eng->worker_staged_vis_is_roce = false;
                        if (eng->use_tp4_runtime) eng->tp4_runtime.set_next_vision_inject(nullptr);
                    }
                }
            } vis_tx_guard{engine, true};
            if (is_roce_vis) {
                const ds41::vision_roce::WireVisionRoceHeader whdr = engine->cluster.last_worker_vis_roce_hdr();
                const size_t nbytes = static_cast<size_t>(whdr.total_bytes);
                if (vis_seq == 0u || vpos.empty() || nbytes == 0u || !engine->use_tp4_runtime ||
                    engine->cluster.vision_roce_transport_state() != ds41::vision_roce::VisionTransportState::Ready ||
                    nbytes != vpos.size() * ds41::vision_roce::kVisionRowBytesBf16) {
                    std::fprintf(stderr, "[ds41_engine] worker rank=%u FATAL: invalid RoCE CmdVisionChunk (seq=%u rows=%zu bytes=%zu)\n",
                                 engine->cfg.rank, vis_seq, vpos.size(), nbytes);
                    return DS41_ERR_INTERNAL;
                }
                engine->worker_vis_positions = vpos;
                if (!engine->worker_vis_slab.alloc(nbytes) ||
                    !engine->worker_vis_rx_comp.ensure_alloc() ||
                    !late_command_vote_locked(engine) ||
                    !engine->cluster.ring_bcast_root0_bytes(
                        nullptr, engine->worker_vis_slab.ptr, nbytes,
                        static_cast<size_t>(whdr.chunk_cap_bytes), engine->tp4_runtime.stream(),
                        vis_seq, engine->worker_vis_rx_comp.ptr)) {
                    std::fprintf(stderr, "[ds41_engine] worker rank=%u RoCE CmdVisionChunk receive failed\n", engine->cfg.rank);
                    return DS41_ERR_INTERNAL;
                }
            } else {
                const auto& vemb = engine->cluster.last_worker_vis_embeds();
                const size_t nbytes = vemb.size() * sizeof(uint16_t);
                if (vis_seq == 0u || vpos.empty() || nbytes == 0u || !engine->use_tp4_runtime) {
                    std::fprintf(stderr, "[ds41_engine] worker rank=%u FATAL: invalid CmdVisionChunk (seq=%u rows=%zu)\n",
                                 engine->cfg.rank, vis_seq, vpos.size());
                    return DS41_ERR_INTERNAL;
                }
                engine->worker_vis_positions = vpos;
                // One buffer for all requests. The copy waits for the default stream_; if that ever becomes a non-blocking stream, wait for it here.
                if (!engine->worker_vis_slab.alloc(nbytes) ||
                    cudaMemcpy(engine->worker_vis_slab.ptr, vemb.data(), nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    std::fprintf(stderr, "[ds41_engine] worker rank=%u CmdVisionChunk H2D failed\n", engine->cfg.rank);
                    return DS41_ERR_INTERNAL;
                }
            }
            ds41::vision::VisionInjectDesc desc{};
            desc.d_embeds_bf16   = engine->worker_vis_slab.ptr;
            desc.h_positions     = engine->worker_vis_positions.data();
            desc.num_embeds      = static_cast<uint32_t>(engine->worker_vis_positions.size());
            desc.placeholder_id  = ds41::vision::kVisionPlaceholderId;
            desc.d_rx_completion = is_roce_vis ? engine->worker_vis_rx_comp.ptr : nullptr;
            desc.rx_expected_seq = is_roce_vis ? vis_seq : 0u;
            engine->tp4_runtime.set_next_vision_inject(&desc);
            engine->worker_staged_vis_seq = vis_seq;
            engine->worker_staged_vis_is_roce = is_roce_vis;
            engine->worker_staged_vis_tp  = std::chrono::steady_clock::now();
            vis_tx_guard.active = false;
            return DS41_OK;
        }
        case WorkerPollStatus::CmdVisionEncode: {
            if (!engine->vision_enabled || !engine->vision_tp_enabled ||
                !engine->use_tp4_runtime || !engine->vision_encoder.is_ready()) {
                std::fprintf(stderr,
                    "[ds41_engine] worker rank=%u FATAL: received CmdVisionEncode while TP vision is inactive\n",
                    engine->cfg.rank);
                engine->cluster.abort_after_vision_fault();
                return DS41_ERR_INTERNAL;
            }
            const ds41::vision_tp::WireVisionEncodeHeader ehdr = engine->cluster.last_worker_vis_encode_hdr();
            struct WorkerVisEncGuard {
                ds41_engine_t* eng = nullptr;
                const ds41::vision_tp::WireVisionEncodeHeader& hdr;
                bool active = true;
                ~WorkerVisEncGuard() noexcept {
                    if (!active || !eng) return;
                    (void)eng->cluster.send_vision_encode_ack(hdr, /*ok=*/false);
                    eng->cluster.abort_after_vision_fault();
                }
            } vis_enc_guard{engine, ehdr, true};

            const ds41::vision::VisionGrid1214 grid{ehdr.n_vit_h, ehdr.n_vit_w};
            std::string enc_err;
            __nv_bfloat16* d_patches = engine->vision_encoder.ensure_bf16_patch_stage(grid, &enc_err);
            if (!d_patches) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u CmdVisionEncode patch stage failed: %s\n",
                             engine->cfg.rank, enc_err.c_str());
                return DS41_ERR_INTERNAL;
            }
            cudaStream_t vs = engine->tp4_runtime.stream();
            const bool is_roce_patches = (ehdr.flags & ds41::vision_tp::kVisionEncodeFlagRoce) != 0u;
            if (!late_command_vote_locked(engine, /*tcp_picture=*/!is_roce_patches)) return DS41_ERR_INTERNAL;
            if (is_roce_patches) {
                const ds41::vision_roce::WireVisionRoceHeader whdr = engine->cluster.last_worker_vis_encode_roce_hdr();
                if (!engine->cluster.ring_bcast_root0_bytes(
                        nullptr, d_patches, static_cast<size_t>(ehdr.patch_bytes),
                        static_cast<size_t>(whdr.chunk_cap_bytes), vs, ehdr.encode_seq, nullptr)) {
                    std::fprintf(stderr, "[ds41_engine] worker rank=%u CmdVisionEncode RoCE patch rx failed\n",
                                 engine->cfg.rank);
                    return DS41_ERR_INTERNAL;
                }
            } else {
                const auto& hp = engine->cluster.last_worker_vis_encode_patches();
                if (hp.size() * sizeof(uint16_t) != static_cast<size_t>(ehdr.patch_bytes) ||
                    cudaMemcpyAsync(d_patches, hp.data(), ehdr.patch_bytes, cudaMemcpyHostToDevice, vs) != cudaSuccess) {
                    std::fprintf(stderr, "[ds41_engine] worker rank=%u CmdVisionEncode H2D patch copy failed\n",
                                 engine->cfg.rank);
                    return DS41_ERR_INTERNAL;
                }
            }
            const ds41::vision::VisionAllReduceF32Fn ar_cb =
                [engine](float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq) -> bool {
                    return engine->cluster.vision_allreduce_f32(d_buf, num_elems, stream, seq);
                };
            const uint32_t seq_base = ehdr.encode_seq * 128u;
            if (!engine->vision_encoder.encode_and_assemble_span_tp(
                    d_patches, grid, /*d_span_out_bf16=*/nullptr, ar_cb, seq_base, vs,
                    ds41::vision::VisionConfig1214{}, &enc_err)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u CmdVisionEncode TP4 encode failed: %s\n",
                             engine->cfg.rank, enc_err.c_str());
                return DS41_ERR_INTERNAL;
            }
            if (cudaStreamSynchronize(vs) != cudaSuccess) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u CmdVisionEncode stream sync failed\n",
                             engine->cfg.rank);
                engine->tp4_runtime.mark_teardown_quarantined();
                return DS41_ERR_INTERNAL;
            }
            // A timed-out GPU ring wait only sets the ring fault; the stream still completes.
            if (!engine->cluster.probe_ring_pending_nonpoisoning()) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u CmdVisionEncode ring fault during encode\n",
                             engine->cfg.rank);
                return DS41_ERR_INTERNAL;
            }
            if (!engine->cluster.send_vision_encode_ack(ehdr, /*ok=*/true)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u CmdVisionEncode acknowledgment not sent\n",
                             engine->cfg.rank);
                return DS41_ERR_INTERNAL;
            }
            vis_enc_guard.active = false;
            return DS41_OK;
        }
        case WorkerPollStatus::CmdVisionEncodeDp: {
            if (!engine->vision_enabled || !engine->vision_dp_enabled ||
                !engine->use_tp4_runtime ||
                (!engine->vision_encoder.is_ready() && !engine->vision_offload_lazy)) {
                std::fprintf(stderr,
                    "[ds41_engine] worker rank=%u FATAL: received CmdVisionEncodeDp while data-parallel vision is inactive\n",
                    engine->cfg.rank);
                engine->cluster.abort_after_vision_fault();
                return DS41_ERR_INTERNAL;
            }
            // Rank 0 reads the reports in batch order, so the first failure ends the exchange for all ranks.
            struct WorkerVisDpGuard {
                ds41_engine_t* eng = nullptr;
                ds41::vision_dp::WireVisionEncodeHeader hdr{};
                bool active = true;
                ~WorkerVisDpGuard() noexcept {
                    if (!active) return;
                    (void)eng->cluster.send_vision_dp_report(hdr, /*span=*/nullptr);
                    eng->cluster.abort_after_vision_fault();
                }
            } vis_dp_guard{engine};
            const auto fail = [&](const char* what, const std::string& why = {}) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u CmdVisionEncodeDp %s failed%s%s\n",
                             engine->cfg.rank, what, why.empty() ? "" : ": ", why.c_str());
                return DS41_ERR_INTERNAL;
            };
            const auto& batch   = engine->cluster.last_worker_vis_dp_batch();
            const auto& patches = engine->cluster.last_worker_vis_encode_patches();
            const ds41::vision_dp::Plan plan{engine->cfg.world_size, static_cast<uint32_t>(batch.size())};
            cudaStream_t vs = engine->tp4_runtime.stream();
            VisionOffloadPinGuard vis_offload_pin;
            std::vector<uint16_t> span;
            size_t patch_off = 0u;
            for (uint32_t k = 0u; k < plan.count; ++k) {
                if (plan.owner(k) != engine->cfg.rank) continue;
                const auto& ehdr = vis_dp_guard.hdr = batch[k];
                const ds41::vision::VisionGrid1214 grid{ehdr.n_vit_h, ehdr.n_vit_w};
                const size_t nbytes = ds41::vision_dp::span_bytes(ehdr.n_vit_h, ehdr.n_vit_w);
                span.resize(nbytes / sizeof(uint16_t));
                std::string enc_err;
                ds41_status_t vst = DS41_OK;
                if (!acquire_vision_offload_locked(
                        engine, vis_offload_pin, vision_grid_extra_need_mib(grid), &vst, &enc_err)) {
                    return fail("offload reload", enc_err);
                }
                __nv_bfloat16* d_patches = nullptr;
                __nv_bfloat16* d_span = nullptr;
                if (!engine->vision_encoder.ensure_bf16_patch_and_span_stage(grid, d_patches, d_span, &enc_err)) {
                    return fail("patch stage", enc_err);
                }
                if (cudaMemcpyAsync(d_patches, patches.data() + patch_off, ehdr.patch_bytes,
                                    cudaMemcpyHostToDevice, vs) != cudaSuccess) {
                    return fail("H2D patch copy");
                }
                patch_off += ehdr.patch_bytes / sizeof(uint16_t);
                if (!engine->vision_encoder.encode_and_assemble_span_bf16(
                        d_patches, grid, d_span, vs, ds41::vision::VisionConfig1214{}, &enc_err)) {
                    return fail("encode", enc_err);
                }
                if (cudaStreamSynchronize(vs) != cudaSuccess) {
                    vis_offload_pin.disarm_for_quarantine();
                    engine->tp4_runtime.mark_teardown_quarantined();
                    return fail("stream sync");
                }
                if (cudaMemcpy(span.data(), d_span, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    return fail("D2H feature copy");
                }
                if (!engine->cluster.send_vision_dp_report(ehdr, span.data())) return fail("feature send");
            }
            vis_dp_guard.active = false;
            engine->cluster.release_worker_vis_encode_patches();
            return DS41_OK;
        }
        case WorkerPollStatus::CmdGrammarMask: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) return DS41_ERR_INTERNAL;
            const auto& rows  = engine->cluster.last_worker_masked_rows();
            const auto& masks = engine->cluster.last_worker_masks();
            ds41::runtime::TokenSampleOutput drawn[ds41::grammar::kMaxMaskedRows];
            std::string err;
            if (!(masks.empty()
                      ? engine->tp4_runtime.gather_row_logits(rows.data(), static_cast<int>(rows.size()), nullptr, &err)
                      : engine->tp4_runtime.sample_rows_masked(rows.data(), static_cast<int>(rows.size()), masks.data(), drawn, &err))) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u %s\n", engine->cfg.rank, err.c_str());
                return DS41_ERR_INTERNAL;
            }
            return DS41_OK;
        }
        case WorkerPollStatus::CmdPrefillResume: {
            auto& s = engine->slice;
            const WirePrefillSlice wire = engine->cluster.last_worker_prefill_slice();
            if (!s.active() || wire.generation != s.generation) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u FATAL: prefill resume gen=%u but suspended=%d gen=%u\n",
                             engine->cfg.rank, wire.generation, s.active() ? 1 : 0, s.generation);
                return DS41_ERR_INTERNAL;
            }
            s.cuts = wire.cuts;
            return worker_advance_prefill_slice_locked(engine, /*start=*/false);
        }
        case WorkerPollStatus::CmdResetSlot:
            if (fwd_flags == 2u) {
                bool exact_ok = false;
                return verify_exact_model_lockstep_locked(engine, &exact_ok) ? DS41_OK : DS41_ERR_INTERNAL;
            }
            if (reset_slot_id < 0 || static_cast<size_t>(reset_slot_id) >= engine->slot_history.size())
                return DS41_ERR_INTERNAL;
            if (fwd_flags == 1u) {
                return reset_slot_verified_lockstep_locked(engine, reset_slot_id) ? DS41_OK : DS41_ERR_INTERNAL;
            }
            if (fwd_flags != 0u) return DS41_ERR_INTERNAL;
            return reset_slot_lockstep_locked(engine, reset_slot_id) ? DS41_OK : DS41_ERR_INTERNAL;
        case WorkerPollStatus::CmdEvictParked: {
            const uint32_t evict_tx_id = engine->cluster.last_worker_evict_vmm_tx_id();
            const auto evict_mode = ds41::ctrl::validate_evict_parked_wire(
                fwd_flags, evict_tx_id, /*last_vmm_tx_id=*/0u, /*check_monotonic=*/false);
            if (evict_mode == ds41::ctrl::EvictParkedMode::Invalid) {
                return DS41_ERR_INTERNAL;
            }
            const bool valid_slot = (reset_slot_id >= 0 && static_cast<size_t>(reset_slot_id) < engine->slot_history.size());
            if (evict_mode == ds41::ctrl::EvictParkedMode::VerifiedVote) {
                if (!valid_slot) return DS41_ERR_INTERNAL;
                return evict_parked_slot_verified_lockstep_locked(engine, reset_slot_id) ? DS41_OK : DS41_ERR_INTERNAL;
            }
            if (evict_mode == ds41::ctrl::EvictParkedMode::Ordinary) {
                if (!valid_slot) return DS41_ERR_INTERNAL;
                return reset_slot_lockstep_locked(engine, reset_slot_id) ? DS41_OK : DS41_ERR_INTERNAL;
            }
            bool local_ok = false;
            if (valid_slot) {
                try {
                    local_ok = reset_slot_lockstep_locked(engine, reset_slot_id);
                } catch (...) {
                    local_ok = false;
                }
            }
            return kv_vmm_evict_vote_locked(engine, local_ok) ? DS41_OK : DS41_ERR_INTERNAL;
        }
        case WorkerPollStatus::CmdNvmeKv: {
            const WireNvmeKvCmd cmd = engine->cluster.last_worker_nvme_kv();
            if (cmd.kind == kNvmeKvSpill) {
                nvme_kv_begin_spill_locked(engine, cmd);
                return DS41_OK;
            }
            if (cmd.kind == kNvmeKvRetain) {
                const auto& live = engine->cluster.last_worker_nvme_kv_live();
                if (engine->nvme_kv) {
                    (void)engine->nvme_kv->store->retain(live.data(), live.size());
                    engine->nvme_kv->writer.kick(); // erase what was dropped, write the new times
                }
                return DS41_OK;
            }
            bool committed = false; // a failed restore is not an error, a failed vote is
            return nvme_kv_restore_and_vote_locked(engine, cmd, &committed) ? DS41_OK : DS41_ERR_INTERNAL;
        }
        case WorkerPollStatus::CmdKvVmmSync: {
            const WireKvVmmCmd cmd = engine->cluster.last_worker_kv_vmm();
            const auto& slabs = engine->cluster.last_worker_kv_vmm_slabs();
            return kv_vmm_apply_sync_locked(engine, cmd, slabs) ? DS41_OK : DS41_ERR_INTERNAL;
        }
        case WorkerPollStatus::CmdCheckpointSlot: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) {
                return DS41_ERR_INTERNAL;
            }
            const int32_t ckpt_id = spec_k_cmd;
            if (reset_slot_id < 0 || static_cast<size_t>(reset_slot_id) >= engine->slot_checkpoints.size() ||
                ckpt_id < 0 || ckpt_id >= ds41::ParkedSlotPrefixManager::kMaxStoredCheckpoints) {
                return DS41_ERR_INTERNAL;
            }
            return checkpoint_slot_apply_and_vote_locked(engine, reset_slot_id, ckpt_id)
                ? DS41_OK
                : DS41_ERR_INTERNAL;
        }
        case WorkerPollStatus::CmdAdoptParked: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) {
                return DS41_ERR_INTERNAL;
            }
            if ((static_cast<uint32_t>(spec_k_cmd) & ds41::prefix_resume::kAdoptFlagShare) != 0u) {
                // DS41_PREFIX_SHARE: child = reset_slot_id, positions = {hit_len, hit_len, donor},
                // ckpt_id in the low byte. Always votes; a failed vote rolls the child back locally.
                const bool well_formed = positions.size() >= 3u;
                bool committed = false;
                if (!prefix_share_apply_and_vote_locked(
                        engine, reset_slot_id,
                        well_formed ? positions[2] : -1,
                        static_cast<int32_t>(static_cast<uint32_t>(spec_k_cmd) & 0xFFu),
                        well_formed ? positions[0] : 0,
                        &committed)) {
                    return DS41_ERR_INTERNAL;
                }
                return DS41_OK;
            }
            if ((static_cast<uint32_t>(spec_k_cmd) &
                 (ds41::prefix_resume::kAdoptFlagResume | ds41::prefix_resume::kAdoptFlagL20)) != 0u) {
                // DS41_PREFIX_RESUME: child slot = reset_slot_id, positions = {replay_start, keep_len, donor}.
                // DS41_L20_CKPT: positions = {boundary, prompt_len, donor}.
                // Always takes part in the all-rank vote (a malformed command votes "no"); a failed
                // vote rolls the child back locally and is not an error.
                const bool well_formed = positions.size() >= 3u;
                const bool l20 = (static_cast<uint32_t>(spec_k_cmd) & ds41::prefix_resume::kAdoptFlagL20) != 0u;
                bool committed = false;
                if (!prefix_resume_apply_and_vote_locked(
                        engine, reset_slot_id,
                        well_formed ? positions[2] : -1,
                        well_formed ? positions[0] : 0,
                        well_formed ? positions[l20 ? 0 : 1] : 0,
                        // Never 0 with the flag: a rejected command must roll back the store here too.
                        &committed, l20 ? std::max(1, well_formed ? positions[1] : 0) : 0)) {
                    return DS41_ERR_INTERNAL;
                }
                return DS41_OK;
            }
            // Consuming adoption: apply + all-rank vote; a failed vote resets the slot on every
            // rank (rank 0 then prefills cold). Never a worker-only error.
            const int32_t ckpt_id = spec_k_cmd;
            const int32_t new_len = positions.empty() ? 0 : positions[0];
            bool committed = false;
            if (!consuming_adopt_apply_and_vote_locked(engine, reset_slot_id, ckpt_id, new_len, &committed)) {
                return DS41_ERR_INTERNAL;
            }
            return DS41_OK;
        }
        case WorkerPollStatus::CmdSampleFromHidden: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized() ||
                positions.empty() || sample_params.empty()) {
                return DS41_ERR_INTERNAL;
            }
            ds41::runtime::TokenSampleOutput tok_out{};
            std::string serr;
            if (!engine->tp4_runtime.sample_from_slot_last_hidden(
                    reset_slot_id, positions[0], &sample_params[0], &tok_out, &serr)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u sample_from_slot_last_hidden failed: %s\n",
                             engine->cfg.rank, serr.c_str());
                return DS41_ERR_INTERNAL;
            }
            engine->metrics.steps_total++;
            return DS41_OK;
        }
        case WorkerPollStatus::CmdSampleFromHiddenBatch: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized() ||
                slot_ids.empty() || slot_ids.size() > engine->slot_history.size() ||
                slot_ids.size() != positions.size() ||
                slot_ids.size() != sample_params.size()) {
                return DS41_ERR_INTERNAL;
            }
            const int B = static_cast<int>(slot_ids.size());
            std::vector<ds41::runtime::TokenSampleOutput> tok_outs(static_cast<size_t>(B));
            std::string serr;
            if (!engine->tp4_runtime.sample_from_slots_last_hidden_batch(
                    slot_ids.data(), positions.data(), sample_params.data(), B, tok_outs.data(), &serr)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u sample_from_slots_last_hidden_batch failed: %s\n",
                             engine->cfg.rank, serr.c_str());
                return DS41_ERR_INTERNAL;
            }
            engine->metrics.steps_total += static_cast<uint64_t>(B);
            return DS41_OK;
        }
        case WorkerPollStatus::CmdDraftDspark: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.has_dspark()) {
                return DS41_ERR_INTERNAL;
            }
            const bool prof = engine->decode_prof.enabled;
            if (prof) {
                engine->cluster.set_profiler(&engine->decode_prof);
                engine->engram_store.set_profiler(&engine->decode_prof);
            }
            // Apply piggybacked prior-step truncate (+ finish_fork) FIRST in exact canonical order
            // BEFORE any DSpark draft state / window / tap access!
            if (has_inline_trunc) {
                if (!exec_worker_truncate_locked(
                        engine, trunc_items,
                        has_inline_trunc_fork ? &inline_trunc_fork_cmd : nullptr,
                        prof)) {
                    return DS41_ERR_INTERNAL;
                }
            }
            auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const int B = static_cast<int>(slot_ids.size());
            ws.draft_out.assign(static_cast<size_t>(B) * static_cast<size_t>(spec_k_cmd), 0);
            auto& draft_out = ws.draft_out;
            // ConfHead feeds Top-16 and the next Markov token on every rank.
            // Passing nullptr here also changed collective eligibility (1-AG).
            ws.draft_conf.resize(draft_out.size());
            std::string derr;
            const bool save_draft_logits = (fwd_flags & 0x20000u) != 0u;
            const bool has_prop_scales   = (fwd_flags & 0x40000u) != 0u;
            const bool extract_top2      = (fwd_flags & 0x80000u) != 0u;
            const bool has_p19c_5x4      = (fwd_flags & 0x100000u) != 0u &&
                                           (static_cast<int>(worker_p19c_tables.size()) == B);
            const bool has_p19c_online   = (fwd_flags & 0x200000u) != 0u && has_p19c_5x4;
            const bool has_p19c_qmix     = (fwd_flags & 0x400000u) != 0u &&
                                           (static_cast<int>(worker_p19c_suffix_tbls.size()) == B);
            const bool capture_trace_draft = (fwd_flags & 0x800000u) != 0u;
            const bool has_p25b_oco        = (fwd_flags & 0x01000000u) != 0u &&
                                             (static_cast<int>(worker_p25b_oco_inv_tau.size()) == B);
            const bool has_p25b_sp         = (fwd_flags & 0x02000000u) != 0u &&
                                             (static_cast<int>(worker_p25b_sp_tbls.size()) == B);
            const bool p25b_hfd_gate       = (fwd_flags & 0x04000000u) != 0u;
            const bool p25b_hfd_any        = (fwd_flags & 0x08000000u) != 0u;
            const bool p25b_hfd_all        = (fwd_flags & 0x10000000u) != 0u;
            const bool has_p25b_hmask      = p25b_hfd_gate && p25b_hfd_any && !p25b_hfd_all &&
                                             (static_cast<int>(worker_p25b_hfd_masked_slots.size()) == B);
            if (!engine->tp4_runtime.set_p19c_draft_state(
                    has_p19c_5x4 ? worker_p19c_tables.data() : nullptr,
                    has_p19c_qmix ? worker_p19c_suffix_tbls.data() : nullptr,
                    B, has_p19c_5x4, has_p19c_online, has_p19c_qmix, &derr)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u set_p19c_draft_state failed: %s\n",
                             engine->cfg.rank, derr.c_str());
                return DS41_ERR_INTERNAL;
            }
            if (!engine->tp4_runtime.set_p25b_draft_state(
                    has_p25b_oco ? worker_p25b_oco_inv_tau.data() : nullptr,
                    has_p25b_sp ? worker_p25b_sp_tbls.data() : nullptr,
                    has_p25b_hmask ? worker_p25b_hfd_masked_slots.data() : nullptr,
                    B, has_p25b_oco, has_p25b_sp, p25b_hfd_gate, p25b_hfd_any, p25b_hfd_all, &derr)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u set_p25b_draft_state failed: %s\n",
                             engine->cfg.rank, derr.c_str());
                return DS41_ERR_INTERNAL;
            }
            if (has_prop_scales) {
                const uint64_t sid = ++engine->proposal_step_id;
                const auto& sc = engine->proposal_scale_ctrl.apply_broadcast_scales(proposal_scales_u64, sid);
                if (!engine->tp4_runtime.set_proposal_scales(sc.base_scale, sc.mk_scale, true, &derr)) {
                    std::fprintf(stderr, "[ds41_engine] worker rank=%u set_proposal_scales failed: %s\n",
                                 engine->cfg.rank, derr.c_str());
                    return DS41_ERR_INTERNAL;
                }
            } else {
                (void)engine->tp4_runtime.set_proposal_scales(1.0f, 1.0f, false);
            }
            // An explicit draft is always a miss. Stop a discarded C1 reader
            // before rearming the shared mailbox for ordinary GPU publication.
            if (engine->tp4_runtime.c1_pipeline()) engine->engram_store.finish_draft_prefetch();
            const auto* mailbox = engine->tp4_runtime.prepare_dspark_stream_mailbox(B, spec_k_cmd);
            engine->engram_store.start_draft_prefetch(
                slot_ids.data(), token_ids.data(), positions.data(), B, spec_k_cmd, mailbox);
            ExternalEngramStore::DraftPrefetchScopeGuard dpf_guard{&engine->engram_store};
            if (!engine->tp4_runtime.draft_dspark_block(
                    slot_ids.data(),
                    token_ids.data(),
                    positions.data(),
                    B,
                    spec_k_cmd,
                    has_sp ? sample_params.data() : nullptr,
                    engine->spec_gcouple,
                    draft_out.data(),
                    &derr,
                    ws.draft_conf.data(),
                    save_draft_logits,
                    capture_trace_draft, (fwd_flags & kDraftFlagSlotDepth) ? draft_k : nullptr,
                    (fwd_flags & kDraftFlagWideStep) != 0u)) {
                if (has_prop_scales) (void)engine->proposal_scale_ctrl.end_follower_step(engine->proposal_step_id);
                std::fprintf(stderr, "[ds41_engine] worker rank=%u draft_dspark_block failed: %s\n",
                             engine->cfg.rank, derr.c_str());
                abort_cluster_fatal_locked(engine);
                return DS41_ERR_INTERNAL;
            }
            if (has_prop_scales) {
                (void)engine->proposal_scale_ctrl.end_follower_step(engine->proposal_step_id);
            }
            if (extract_top2 && B == 1) {
                int32_t p_tok[ds41::runtime::kMaxSpecK]{};
                int32_t s_tok[ds41::runtime::kMaxSpecK]{};
                double p1[ds41::runtime::kMaxSpecK]{};
                double p2[ds41::runtime::kMaxSpecK]{};
                const ds41::SampleParams sp0 = has_sp ? sample_params[0] : ds41::SampleParams{};
                if (!engine->tp4_runtime.extract_dspark_top2_for_fork(
                        spec_k_cmd, static_cast<uint64_t>(positions[0] + 1), sp0, engine->spec_gcouple,
                        p_tok, s_tok, p1, p2, &derr)) {
                    std::fprintf(stderr, "[ds41_engine] worker rank=%u extract_dspark_top2_for_fork failed: %s\n",
                                 engine->cfg.rank, derr.c_str());
                    return DS41_ERR_INTERNAL;
                }
            }
            if (prof) {
                const double ms = StepProfileStats::ms_since(t0);
                engine->decode_prof.dspark_draft_ms += ms;
                engine->decode_prof.draft_profile.add(engine->tp4_runtime.last_dspark_profile());
                engine->decode_prof.step_total_ms += ms;
            }
            dpf_guard.keep_running_until_forward();
            return DS41_OK;
        }
        case WorkerPollStatus::CmdPrepareFork: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) {
                return DS41_ERR_INTERNAL;
            }
            if (!exec_prepare_fork_locked(engine, fork_cmd)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u prepare_fork_slots failed\n", engine->cfg.rank);
                return DS41_ERR_INTERNAL;
            }
            return DS41_OK;
        }
        case WorkerPollStatus::CmdFinishFork: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) {
                return DS41_ERR_INTERNAL;
            }
            if (!exec_finish_fork_locked(engine, fork_cmd, "worker")) {
                return DS41_ERR_INTERNAL;
            }
            return DS41_OK;
        }
        case WorkerPollStatus::CmdSnapshotSpec: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) {
                return DS41_ERR_INTERNAL;
            }
            const bool prof = engine->decode_prof.enabled;
            auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const int B = static_cast<int>(slot_ids.size());
            if (engine->tp4_runtime.kv_batch_snapshot_enabled() && B > 1) {
                if (!engine->tp4_runtime.kv_pool().snapshot_slots_for_spec_batch(
                        slot_ids.data(), token_ids.data(), B, engine->tp4_runtime.stream())) {
                    std::fprintf(stderr, "[ds41_engine] worker rank=%u CmdSnapshotSpec batch snapshot failed: tearing down mesh\n",
                                 engine->cfg.rank);
                    abort_cluster_fatal_locked(engine);
                    return DS41_ERR_INTERNAL;
                }
            } else {
                for (int b = 0; b < B; ++b) {
                    if (!engine->tp4_runtime.kv_pool().snapshot_slot_for_spec(
                            slot_ids[static_cast<size_t>(b)],
                            token_ids[static_cast<size_t>(b)],
                            engine->tp4_runtime.stream())) {
                        std::fprintf(stderr, "[ds41_engine] worker rank=%u CmdSnapshotSpec snapshot failed: tearing down mesh\n",
                                     engine->cfg.rank);
                        abort_cluster_fatal_locked(engine);
                        return DS41_ERR_INTERNAL;
                    }
                }
            }
            if (prof) {
                const double ms = StepProfileStats::ms_since(t0);
                engine->decode_prof.spec_snapshot_ms += ms;
                engine->decode_prof.step_total_ms += ms;
            }
            return DS41_OK;
        }
        case WorkerPollStatus::CmdTruncateSlot: {
            const bool prof = engine->decode_prof.enabled;
            if (!exec_worker_truncate_locked(
                    engine, trunc_items,
                    ((fwd_flags & 1u) != 0u) ? &fork_cmd : nullptr,
                    prof)) {
                return DS41_ERR_INTERNAL;
            }
            return DS41_OK;
        }
        case WorkerPollStatus::CmdForward: {
            const int M = static_cast<int>(slot_ids.size());
            const bool prof_enabled = engine->prefill_prof.enabled;
            const bool is_prefill = ds41::worker_is_prefill(prompt_total_len,
                (fwd_flags & (2u | 4u | kFwdFlagLmHeadSliceTails)) != 0u);
            StepProfileStats* active_prof = prof_enabled
                ? (is_prefill ? &engine->prefill_prof : &engine->decode_prof)
                : nullptr;
            if (active_prof) {
                if (is_prefill) active_prof->reset_window();
                engine->cluster.set_profiler(active_prof);
                engine->engram_store.set_profiler(active_prof);
            }
            // Apply piggybacked prior-step truncate (+ finish_fork) FIRST in exact canonical order
            // BEFORE prepare_fork, slot_history, Engram prefetch, snapshot_slot_for_spec, or forward_tokens!
            if (has_inline_trunc) {
                if (!exec_worker_truncate_locked(
                        engine, trunc_items,
                        has_inline_trunc_fork ? &inline_trunc_fork_cmd : nullptr,
                        engine->decode_prof.enabled)) {
                    return DS41_ERR_INTERNAL;
                }
            }
            auto t0 = active_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

            // Handle fused inline prepare_fork_slots (`kFwdFlagInlinePrepareFork`) before history & prefetch!
            const bool inline_fork = (fwd_flags & kFwdFlagInlinePrepareFork) != 0u;
            const bool solo_prep = engine->kv_solo_prep && inline_snap_slots.size() == 1u && ds41::multislot_sync::solo_prep(
                true, static_cast<int>(engine->cfg.world_size), engine->tp4_runtime.kv_batch_snapshot_enabled(), 1u,
                ds41::multislot_sync::rows_of_one_chat(slot_ids.data(), slot_ids.size(), inline_snap_slots[0],
                    fork_cmd.fork_slot, inline_fork ? std::clamp<int>(fork_cmd.num_forks, 0, kMaxWireForkBranches) : 0));
            if (inline_fork && engine->use_tp4_runtime) {
                if (!exec_prepare_fork_locked(engine, fork_cmd, solo_prep)) {
                    std::fprintf(stderr, "[ds41_engine] worker rank=%u inline prepare_fork_slots failed\n", engine->cfg.rank);
                    return DS41_ERR_INTERNAL;
                }
            }

            // v0.7 Native Vision: verify staged CMD_VISION_CHUNK sequence ID matches CMD_FORWARD
            // before entering any collective forward (fail-closed against reordering or dropped staging!).
            const uint32_t expected_vis_seq = engine->cluster.last_worker_fwd_vis_seq();
            struct WorkerVisionTxAbortGuard {
                ClusterMesh* cluster = nullptr;
                ds41_engine_t* eng = nullptr;
                bool armed = false;
                ~WorkerVisionTxAbortGuard() noexcept {
                    if (armed) {
                        if (cluster) cluster->abort_after_vision_fault();
                        if (eng && eng->use_tp4_runtime) eng->tp4_runtime.set_next_vision_inject(nullptr);
                    }
                }
            } vis_tx_guard{&engine->cluster, engine, false};
            bool expected_vis_is_roce = false;
            if (expected_vis_seq != 0u) {
                if (!engine->vision_enabled ||
                    engine->worker_staged_vis_seq != expected_vis_seq ||
                    !engine->tp4_runtime.has_pending_vision_inject()) {
                    std::fprintf(stderr,
                        "[ds41_engine] worker rank=%u FATAL: vision_chunk_seq mismatch before CMD_FORWARD (expected=%u staged=%u pending=%d)\n",
                        engine->cfg.rank, expected_vis_seq, engine->worker_staged_vis_seq,
                        engine->tp4_runtime.has_pending_vision_inject() ? 1 : 0);
                    engine->cluster.abort_after_vision_fault();
                    engine->worker_staged_vis_seq = 0u;
                    engine->worker_staged_vis_is_roce = false;
                    engine->tp4_runtime.set_next_vision_inject(nullptr);
                    return DS41_ERR_INTERNAL;
                }
                expected_vis_is_roce = engine->worker_staged_vis_is_roce;
                engine->worker_staged_vis_seq = 0u;
                engine->worker_staged_vis_is_roce = false;
                vis_tx_guard.armed = true;
                if (!late_command_vote_locked(engine)) return DS41_ERR_INTERNAL;
            } else if (engine->worker_staged_vis_seq != 0u) {
                std::fprintf(stderr,
                    "[ds41_engine] worker rank=%u FATAL: stale staged vision_chunk_seq=%u on non-vision CMD_FORWARD\n",
                    engine->cfg.rank, engine->worker_staged_vis_seq);
                engine->cluster.abort_after_vision_fault();
                engine->worker_staged_vis_seq = 0u;
                engine->worker_staged_vis_is_roce = false;
                engine->tp4_runtime.set_next_vision_inject(nullptr);
                return DS41_ERR_INTERNAL;
            }
            const bool vision_class = expected_vis_seq != 0u || (fwd_flags & kFwdFlagVisionClass) != 0u;
            if ((fwd_flags & kFwdFlagVisionClass) != 0u) {
                if (!engine->vision_enabled || expected_vis_seq != 0u) {
                    std::fprintf(stderr, "[ds41_engine] worker rank=%u FATAL: invalid vision-class CMD_FORWARD\n",
                                 engine->cfg.rank);
                    return DS41_ERR_INTERNAL;
                }
                engine->tp4_runtime.set_next_vision_class(true);
            }
            const bool force_prefill_class = (fwd_flags & kFwdFlagForcePrefillClass) != 0u;
            if (force_prefill_class && !engine->prefix_micro_cont_enabled) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u FATAL: forced prefill class without DS41_PREFIX_MICRO_CONT\n",
                             engine->cfg.rank);
                return DS41_ERR_INTERNAL;
            }
            engine->tp4_runtime.set_next_force_prefill_class(force_prefill_class);

            record_slot_history_locked(engine, slot_ids.data(), token_ids.data(), positions.data(), M);
            if (engine->use_tp4_runtime) {
                const bool step_glp_active =
                    engine->tp4_runtime.glp_loaded_active() && ((fwd_flags & kFwdFlagGlpDisable) == 0u);
                ds41::runtime::Ds41Tp4Runtime::StepGlpGuard step_glp_guard(&engine->tp4_runtime, step_glp_active);
                if (const bool more = (fwd_flags & kFwdFlagSharedPrefill) != 0u; more || engine->slice.collecting) {
                    // DS41_PREFILL_SHARED: one command per prompt. The last one starts the pass.
                    auto& s = engine->slice;
                    if (s.active() || active_prof != nullptr || !has_sp || !is_prefill || vision_class || force_prefill_class) {
                        std::fprintf(stderr, "[ds41_engine] worker rank=%u cannot run this shared prefill\n", engine->cfg.rank);
                        return DS41_ERR_INTERNAL;
                    }
                    if (!s.collecting) s.begin_pass();
                    PrefillSliceRun::Part part{};
                    part.rows = M;
                    part.prompt_total_len = prompt_total_len;
                    part.final_chunk = (fwd_flags & 2u) != 0u;
                    s.add_part(std::move(part), slot_ids.data(), token_ids.data(), positions.data(), sample_params.data());
                    s.collecting = more;
                    if (more) return DS41_OK;
                    const WirePrefillSlice wire = engine->cluster.last_worker_prefill_slice(); // zero without a stop
                    s.glp_active = step_glp_active;
                    s.generation = wire.generation;
                    s.cuts = wire.cuts;
                    const auto& p0 = s.parts[0];
                    if (!engine->engram_store.resume_parked_lookahead(s.slot_ids[0], s.positions[0], p0.rows)) {
                        return DS41_ERR_INTERNAL;
                    }
                    return worker_advance_prefill_slice_locked(engine, /*start=*/true);
                }
                const bool is_paired_32k = (fwd_flags & kFwdFlagPaired32k) != 0u;
                const WirePaired32k wire_p32k = is_paired_32k ? engine->cluster.last_worker_paired_32k() : WirePaired32k{};
                const ds41::tp1_lm::Group lm_group = engine->cluster.last_worker_layer_major().group;
                if (lm_group.count > 0) {
                    // The runtime starts all Engram reads of the group.
                    if (!engine->engram_store.resume_parked_lookahead(slot_ids[0], positions[0], lm_group.chunk_rows)) {
                        return DS41_ERR_INTERNAL;
                    }
                } else if (is_paired_32k) {
                    if (!engine->paired_32k_ready || !engine->tp4_runtime.paired_32k_scratch_ready() ||
                        !wire_p32k.valid(M)) {
                        std::fprintf(stderr,
                            "[ds41_engine] worker rank=%u FATAL: paired 32K forward rejected (ready=%d/%d M=%d)\n",
                            engine->cfg.rank, engine->paired_32k_ready ? 1 : 0,
                            engine->tp4_runtime.paired_32k_scratch_ready() ? 1 : 0, M);
                        return DS41_ERR_INTERNAL;
                    }
                    const int pp_ma1 = ExternalEngramStore::prefetch_split(
                        wire_p32k.chunk0_tokens, false, static_cast<int>(engine->cfg.world_size));
                    const int pp_ma2 = ExternalEngramStore::prefetch_split(
                        wire_p32k.chunk1_tokens, false, static_cast<int>(engine->cfg.world_size));
                    const ds41::paired_32k::Paired32kEngramSplit p4{
                        wire_p32k.chunk0_tokens, pp_ma1, wire_p32k.chunk1_tokens, pp_ma2,
                        static_cast<int>(engine->cfg.world_size)};
                    if (!engine->engram_store.resume_parked_lookahead(
                            slot_ids[0], positions[0], wire_p32k.chunk0_tokens)) {
                        return DS41_ERR_INTERNAL;
                    }
                    if (engine->tp4_runtime.tp2_layer_major_ready()) {
                        // It fetches the rows of each chunk itself.
                    } else if (p4.valid()) {
                        engine->engram_store.start_prefetch_paired(
                            slot_ids.data(), token_ids.data(), positions.data(),
                            wire_p32k.chunk0_tokens, wire_p32k.chunk1_tokens, pp_ma1, pp_ma2);
                    } else {
                        std::fprintf(stderr,
                            "[ds41_engine] worker rank=%u WARNING: skipping paired 32K Engram prefetch "
                            "(m1=%d ma1=%d m2=%d ma2=%d); deferring to collective fallback vote\n",
                            engine->cfg.rank, p4.m1, p4.ma1, p4.m2, p4.ma2);
                    }
                } else {
                    // Start worker Engram L1 NVMe prefetch IMMEDIATELY (even BEFORE inline snapshot_slot_for_spec)!
                    int pp_ma = 0;
                    if (engine->tp4_runtime.split_prefill_ok() && engine->cluster.is_active() &&
                        engine->cluster.sp_prefill_enabled() && M >= 64) {
                        bool contig = (M > 1);
                        for (int i = 1; i < M && contig; ++i) {
                            if (slot_ids[i] != slot_ids[0] || positions[i] != positions[0] + i) contig = false;
                        }
                        if (contig) {
                            const int32_t pp_min = (prompt_total_len == 0u)
                                ? engine->tp4_runtime.pingpong_min_rows_noced()
                                : engine->tp4_runtime.pingpong_min_rows();
                            pp_ma = ExternalEngramStore::prefetch_split(
                                M, M < pp_min || vision_class, static_cast<int>(engine->cfg.world_size));
                        }
                    }
                    if (is_prefill && !engine->engram_store.resume_parked_lookahead(slot_ids[0], positions[0], M)) {
                        return DS41_ERR_INTERNAL;
                    }
                    engine->engram_store.start_prefetch_for_batch(
                        slot_ids.data(), token_ids.data(), positions.data(), M, pp_ma > 0, pp_ma);
                }
                ExternalEngramStore::PrefetchScopeGuard pf_guard{&engine->engram_store};
                if (engine->cluster.is_active()) {
                    pf_guard.enable_nonblocking_abort();
                }
                if ((fwd_flags & kFwdFlagInlineEngramLookahead) != 0u &&
                    inline_la_hdr.next_m > 0 &&
                    static_cast<int>(inline_la_tokens.size()) == inline_la_hdr.next_m) {
                    engine->engram_store.arm_next_chunk_lookahead(
                        inline_la_hdr.slot_id,
                        inline_la_hdr.pos0,
                        inline_la_tokens.data(),
                        inline_la_hdr.next_m,
                        inline_la_hdr.next_pp_ab != 0u,
                        inline_la_hdr.next_pp_ma,
                        /*other_prompt=*/inline_la_hdr.slot_id != slot_ids[0]);
                }
                if (!inline_snap_slots.empty() && inline_snap_slots.size() == inline_snap_ks.size()) {
                    auto tsnap = active_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    const int B_snap = static_cast<int>(inline_snap_slots.size());
                    const bool worker_staged_swa =
                        ds41::staged_swa::needs_staged_swa_pass(inline_snap_ks.data(), B_snap);
                    if (worker_staged_swa) {
                        if (!engine->tp4_runtime.kv_pool().begin_staged_spec_pass(
                                slot_ids.data(), positions.data(), M,
                                inline_snap_slots.data(), inline_snap_ks.data(), B_snap, engine->tp4_runtime.stream())) {
                            std::fprintf(stderr, "[ds41_engine] worker rank=%u inline staged spec snapshot failed: tearing down mesh\n",
                                         engine->cfg.rank);
                            if (vis_tx_guard.armed) {
                                engine->cluster.abort_after_vision_fault();
                                vis_tx_guard.armed = false;
                            } else if (engine->cluster.is_active()) {
                                engine->cluster.mark_poisoned();
                            }
                            abort_cluster_fatal_locked(engine);
                            if (engine->cluster.is_active()) {
                                engine->engram_store.request_cancel_nonblocking();
                            } else {
                                engine->engram_store.finish_batch(false);
                            }
                            pf_guard.release_outer_owner();
                            return DS41_ERR_INTERNAL;
                        }
                    } else {
                        if (solo_prep) ++engine->kv_solo_preps;
                        if (solo_prep || (engine->tp4_runtime.kv_batch_snapshot_enabled() && B_snap > 1)) {
                            if (!engine->tp4_runtime.kv_pool().snapshot_slots_for_spec_batch(
                                    inline_snap_slots.data(), inline_snap_ks.data(), B_snap, engine->tp4_runtime.stream())) {
                                std::fprintf(stderr, "[ds41_engine] worker rank=%u inline batch spec snapshot failed: tearing down mesh\n",
                                             engine->cfg.rank);
                                if (vis_tx_guard.armed) {
                                    engine->cluster.abort_after_vision_fault();
                                    vis_tx_guard.armed = false;
                                } else if (engine->cluster.is_active()) {
                                    engine->cluster.mark_poisoned();
                                }
                                abort_cluster_fatal_locked(engine);
                                if (engine->cluster.is_active()) {
                                    engine->engram_store.request_cancel_nonblocking();
                                } else {
                                    engine->engram_store.finish_batch(false);
                                }
                                pf_guard.release_outer_owner();
                                return DS41_ERR_INTERNAL;
                            }
                        } else {
                            for (int sb = 0; sb < B_snap; ++sb) {
                                if (!engine->tp4_runtime.kv_pool().snapshot_slot_for_spec(
                                        inline_snap_slots[static_cast<size_t>(sb)],
                                        inline_snap_ks[static_cast<size_t>(sb)],
                                        engine->tp4_runtime.stream())) {
                                    std::fprintf(stderr, "[ds41_engine] worker rank=%u inline spec snapshot failed: tearing down mesh\n",
                                                 engine->cfg.rank);
                                    if (vis_tx_guard.armed) {
                                        engine->cluster.abort_after_vision_fault();
                                        vis_tx_guard.armed = false;
                                    } else if (engine->cluster.is_active()) {
                                        engine->cluster.mark_poisoned();
                                    }
                                    abort_cluster_fatal_locked(engine);
                                    if (engine->cluster.is_active()) {
                                        engine->engram_store.request_cancel_nonblocking();
                                    } else {
                                        engine->engram_store.finish_batch(false);
                                    }
                                    pf_guard.release_outer_owner();
                                    return DS41_ERR_INTERNAL;
                                }
                            }
                        }
                    }
                    if (active_prof) active_prof->spec_snapshot_ms += StepProfileStats::ms_since(tsnap);
                }
                ds41::runtime::ForwardOutput fout{};
                fout.lm_head_last_row_only = (fwd_flags & 2u) != 0u;
                fout.lm_head_slice_tails_only = (fwd_flags & kFwdFlagLmHeadSliceTails) != 0u;
                fout.allow_compact_sp_gather  = fout.lm_head_slice_tails_only;
                fout.engine_owns_packed_dspark_seed = (fwd_flags & kFwdFlagSeedPrefillDsparkWin) != 0u;
                fout.skip_lm_head = (fwd_flags & 4u) != 0u;
                fout.keep_full_logits = (fwd_flags & 8u) != 0u;
                fout.skip_target_sample = (fwd_flags & 16u) != 0u;
                fout.disable_pb_cert = (fwd_flags & kFwdFlagDisablePbCert) != 0u;
                fout.lone_request = !is_prefill && (fwd_flags & kFwdFlagLoneRequest) != 0u;
                fout.cold_shield = engine->cluster.last_worker_cold_shield();
                if ((fwd_flags & kFwdFlagPrefillSlice) != 0u) {
                    // DS41_PREFILL_SLICE: rank 0 chose the cuts. Stop exactly there and go back to
                    // serving commands; CMD_PREFILL_RESUME continues this chunk.
                    auto& s = engine->slice;
                    const WirePrefillSlice wire = engine->cluster.last_worker_prefill_slice();
                    if (s.active() || active_prof != nullptr || !engine->tp4_runtime.prefill_slice_supported(M)) {
                        std::fprintf(stderr, "[ds41_engine] worker rank=%u cannot slice this prefill (active=%d)\n",
                                     engine->cfg.rank, s.active() ? 1 : 0);
                        return DS41_ERR_INTERNAL;
                    }
                    PrefillSliceRun::Part part{};
                    part.rows = M;
                    part.prompt_total_len = prompt_total_len;
                    part.final_chunk = static_cast<uint32_t>(positions[0] + M) >= prompt_total_len;
                    part.fout = fout;
                    s.parts.assign(1u, part);
                    s.shared = false;
                    s.slot_ids.swap(slot_ids);
                    s.token_ids.swap(token_ids);
                    s.positions.swap(positions);
                    s.sample_params.swap(sample_params);
                    if (!has_sp) s.sample_params.clear();
                    s.glp_active = step_glp_active;
                    s.generation = wire.generation;
                    s.cuts = wire.cuts;
                    s.has_vision_roce_tx = (expected_vis_seq != 0u);
                    s.vision_tx_is_roce = (expected_vis_seq != 0u) && expected_vis_is_roce;
                    if (s.has_vision_roce_tx) s.vision_tx_tp = std::chrono::steady_clock::now();
                    pf_guard.release_outer_owner(); // owned by the suspended chunk
                    vis_tx_guard.armed = false; // ownership transferred to s.has_vision_roce_tx
                    return worker_advance_prefill_slice_locked(engine, /*start=*/true);
                }
                ds41::c1_pipe::arm(engine->tp4_runtime.c1_pipeline(), fwd_flags, engine->spec_gcouple);
                if (is_prefill) {
                    engine->tp4_runtime.tp2_set_lone_request((fwd_flags & kFwdFlagLoneRequest) != 0u, 0u);
                    nvme_kv_sync_offload_decode_pause_locked(engine, /*in_decode_step=*/false);
                }
                const bool pre_fwd_has_spec_snap = engine->tp4_runtime.has_any_spec_snapshot();
                std::string ferr;
                bool fwd_ok = false;
                {
                    Tp2DecodeActiveScopeGuard tp2_dec_guard(engine, !is_prefill);
                    fwd_ok = lm_group.count > 0
                        ? engine->tp4_runtime.forward_tokens_tp1_layer_major(
                              slot_ids.data(),
                              token_ids.data(),
                              positions.data(),
                              lm_group,
                              has_sp ? sample_params.data() : nullptr,
                              &fout,
                              &ferr,
                              prompt_total_len)
                        : is_paired_32k
                        ? engine->tp4_runtime.forward_tokens_paired_32k(
                              slot_ids.data(),
                              token_ids.data(),
                              positions.data(),
                              wire_p32k.chunk0_tokens,
                              wire_p32k.chunk1_tokens,
                              has_sp ? sample_params.data() : nullptr,
                              &fout,
                              &ferr,
                              prompt_total_len)
                        : engine->tp4_runtime.forward_tokens(
                              slot_ids.data(),
                              token_ids.data(),
                              positions.data(),
                              M,
                              has_sp ? sample_params.data() : nullptr,
                              &fout,
                              nullptr,
                              nullptr,
                              &ferr,
                              prompt_total_len);
                }
                engine->tp4_runtime.tp2_clear_lone_request();
                const bool tp2_vote_ok = nvme_offload_fault_vote_locked(engine, fwd_ok, /*advance_step_counter=*/true, /*decode_step=*/!is_prefill);
                if (!tp2_vote_ok || !fwd_ok) {
                    if (!fwd_ok) {
                        std::fprintf(stderr, "[ds41_engine] worker rank=%u %s failed: %s\n",
                                     engine->cfg.rank,
                                     lm_group.count > 0 ? "forward_tokens_tp1_layer_major"
                                     : is_paired_32k    ? "forward_tokens_paired_32k" : "forward_tokens",
                                     ferr.c_str());
                    }
                    if (auto* ps = engine->tp4_runtime.c1_pipeline(); ps && ps->prefetch_started) {
                        engine->engram_store.request_cancel_nonblocking();
                        pf_guard.release_outer_owner();
                    }
                    return DS41_ERR_INTERNAL;
                }
                if (!engine->tp4_runtime.agree_cold_shield(fout.cold_shield)) return DS41_ERR_INTERNAL;
                vis_tx_guard.armed = false;
                if (auto* ps = engine->tp4_runtime.c1_pipeline(); ps && ps->prefetch_started) {
                    pf_guard.release_outer_owner(); // The next draft already owns the caches.
                } else {
                    pf_guard.mark_success_preserve_lookahead();
                }
                if (lm_group.count > 0) {
                    const int last = lm_group.first(lm_group.count - 1);
                    prime_hfd_after_prefill_forward_locked(engine, slot_ids.data() + last, positions.data() + last,
                                                           lm_group.last_rows, prompt_total_len, fout);
                } else if (is_paired_32k) {
                    prime_hfd_after_prefill_forward_locked(
                        engine, slot_ids.data() + wire_p32k.chunk0_tokens,
                        positions.data() + wire_p32k.chunk0_tokens,
                        wire_p32k.chunk1_tokens, prompt_total_len, fout);
                    if (is_prefill && prompt_total_len > 1u) {
                        log_prefill_digest_locked(engine, slot_ids[0], positions[0], wire_p32k.chunk0_tokens, prompt_total_len);
                        log_prefill_digest_locked(engine, slot_ids[0], positions[0] + wire_p32k.chunk0_tokens,
                                                  wire_p32k.chunk1_tokens, prompt_total_len);
                    }
                } else {
                    prime_hfd_after_prefill_forward_locked(
                        engine, slot_ids.data(), positions.data(), M, prompt_total_len, fout);
                    if (is_prefill && prompt_total_len > 1u) {
                        log_prefill_digest_locked(engine, slot_ids[0], positions[0], M, prompt_total_len);
                    } else if (is_prefill) { // a batch: the command has no lengths, and every prompt in it ends here
                        ds41::runtime::compute_lctx_slot_runs(slot_ids.data(), M, [&](int first, int rows) {
                            log_prefill_digest_locked(engine, slot_ids[static_cast<size_t>(first)], positions[static_cast<size_t>(first)],
                                                      rows, static_cast<uint32_t>(positions[static_cast<size_t>(first + rows - 1)] + 1));
                        });
                    }
                }
                if ((fwd_flags & kFwdFlagSeedPrefillDsparkWin) != 0u && engine->tp4_runtime.has_dspark()) {
                    const int auto_seeded_start_row = compute_forward_auto_seeded_start_row(
                        engine->tp4_runtime.has_dspark(),
                        fout.lm_head_last_row_only,
                        fout.skip_lm_head,
                        prompt_total_len,
                        slot_ids.data(),
                        positions.data(),
                        M,
                        engine->tp4_runtime.effective_dspark_win_kv(),
                        pre_fwd_has_spec_snap,
                        fout.engine_owns_packed_dspark_seed);
                    std::string werr;
                    const bool allow_defer = !fout.skip_lm_head && fout.lm_head_slice_tails_only;
                    if (!commit_batched_prefill_dspark_window_locked(
                            engine, slot_ids.data(), positions.data(), M, auto_seeded_start_row, &werr, allow_defer)) {
                        std::fprintf(stderr,
                                     "[ds41_engine] worker rank=%u batched prefill commit_dspark_window failed: %s\n",
                                     engine->cfg.rank, werr.c_str());
                        abort_cluster_fatal_locked(engine);
                        return DS41_ERR_INTERNAL;
                    }
                }
            } else {
                // Bringup mesh mode without pack: participate in a real RoCE AllReduce + argmax exchange!
                if (!engine->gpu.run_gpu_step_kernels(std::min(M, 64))) return DS41_ERR_INTERNAL;
                auto hooks = engine->cluster.make_comm_hooks();
                if (hooks.allreduce_f32 &&
                    !hooks.allreduce_f32(engine->gpu.d_out,
                                         static_cast<size_t>(std::min(M, 64)) * ds41::kHiddenSize,
                                         engine->gpu.stream,
                                         static_cast<uint32_t>(engine->metrics.steps_total + 1))) {
                    return DS41_ERR_INTERNAL;
                }
                std::vector<ds41::runtime::DistributedArgmaxCandidate> cands(static_cast<size_t>(M));
                for (int m = 0; m < M; ++m) {
                    cands[static_cast<size_t>(m)].score = -1.0;
                    cands[static_cast<size_t>(m)].token_id = 32 + ((positions[static_cast<size_t>(m)] + m) % 90);
                }
                if (hooks.allreduce_argmax &&
                    !hooks.allreduce_argmax(cands.data(), M,
                                            static_cast<uint32_t>(engine->metrics.steps_total + 1))) {
                    return DS41_ERR_INTERNAL;
                }
            }
            if (active_prof) {
                const double ms = StepProfileStats::ms_since(t0);
                active_prof->target_forward_ms += ms;
                if (is_prefill) {
                    active_prof->flush_prefill(
                        M, ms, engine->use_tp4_runtime ? &engine->tp4_runtime.last_prefill_diag() : nullptr);
                } else {
                    active_prof->step_total_ms += ms;
                    active_prof->decode_steps++;
                    active_prof->decode_m_sum += static_cast<uint64_t>(M);
                    const auto gstats = engine->use_tp4_runtime
                        ? engine->tp4_runtime.decode_graph_stats()
                        : ds41::runtime::DecodeGraphCacheStats{};
                    active_prof->maybe_flush_decode(engine->use_tp4_runtime ? &gstats : nullptr);
                }
            }
            engine->metrics.steps_total++;
            return DS41_OK;
        }
        case WorkerPollStatus::CmdEvalDsparkProbs: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized() || slot_ids.empty()) {
                return DS41_ERR_INTERNAL;
            }
            const int N = static_cast<int>(slot_ids.size());
            std::vector<double> draft_temps(static_cast<size_t>(N), 1.0);
            for (int i = 0; i < N; ++i) {
                std::memcpy(&draft_temps[static_cast<size_t>(i)],
                            &sample_params[static_cast<size_t>(i)].seed, sizeof(double));
            }
            std::vector<double> probs(static_cast<size_t>(N), 0.0);
            std::string perr;
            if (!engine->tp4_runtime.eval_dspark_token_probs_distributed(
                    slot_ids.data(), token_ids.data(), draft_temps.data(), N, probs.data(), &perr)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u eval_dspark_token_probs_distributed failed: %s\n",
                             engine->cfg.rank, perr.c_str());
                return DS41_ERR_INTERNAL;
            }
            return DS41_OK;
        }
        case WorkerPollStatus::CmdTraceGatherTop32: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized() ||
                slot_ids.empty() || positions.size() != slot_ids.size() || token_ids.size() != slot_ids.size()) {
                return DS41_ERR_INTERNAL;
            }
            const int N = static_cast<int>(slot_ids.size());
            std::vector<ds41::runtime::Ds41Tp4Runtime::TraceTop32Query> queries(static_cast<size_t>(N));
            for (int i = 0; i < N; ++i) {
                queries[static_cast<size_t>(i)].draft_row  = slot_ids[static_cast<size_t>(i)];
                queries[static_cast<size_t>(i)].target_row = positions[static_cast<size_t>(i)];
                queries[static_cast<size_t>(i)].target_tok = token_ids[static_cast<size_t>(i)];
            }
            std::string terr;
            if (!engine->tp4_runtime.extract_global_top32_lse_distributed(
                    queries.data(), N, nullptr, &terr)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u extract_global_top32_lse_distributed failed: %s\n",
                             engine->cfg.rank, terr.c_str());
                return DS41_ERR_INTERNAL;
            }
            return DS41_OK;
        }
        case WorkerPollStatus::CmdPromptLogprobs: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized() || token_ids.empty()) {
                return DS41_ERR_INTERNAL;
            }
            const int M = static_cast<int>(token_ids.size());
            const bool sample_last = (fwd_flags & 1u) != 0u;
            const bool score_last_row = (fwd_flags & 2u) != 0u;
            if (!late_command_vote_locked(engine)) return DS41_ERR_INTERNAL;
            bool numerical_fault = false;
            std::string lperr;
            if (!engine->tp4_runtime.compute_chunk_prompt_logprobs(
                    reset_slot_id, token_ids.data(), M, nullptr, sample_last, score_last_row,
                    nullptr, nullptr, &numerical_fault, &lperr)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u compute_chunk_prompt_logprobs failed: %s\n",
                             engine->cfg.rank, lperr.c_str());
                return DS41_ERR_INTERNAL;
            }
            return DS41_OK;
        }
        case WorkerPollStatus::CmdDsparkForkCont: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized() ||
                token_ids.empty() || positions.empty() || sample_params.empty()) {
                return DS41_ERR_INTERNAL;
            }
            int32_t cont_toks[ds41::ytree_p28a::kMaxContSteps] = {-1, -1};
            double  cont_probs[ds41::ytree_p28a::kMaxContSteps] = {0.0, 0.0};
            std::string cerr;
            if (!engine->tp4_runtime.draft_dspark_fork_continuation(
                    reset_slot_id /* fork_depth */,
                    token_ids[0]  /* alt_tok */,
                    spec_k_cmd    /* num_cont */,
                    positions[0]  /* base_pos */,
                    sample_params[0],
                    engine->spec_gcouple,
                    cont_toks,
                    cont_probs,
                    &cerr)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u draft_dspark_fork_continuation failed: %s\n",
                             engine->cfg.rank, cerr.c_str());
                return DS41_ERR_INTERNAL;
            }
            return DS41_OK;
        }
        case WorkerPollStatus::CmdBlockVerify: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized() || bv_reqs.empty()) {
                return DS41_ERR_INTERNAL;
            }
            const auto mode = static_cast<ds41::bverify::SpecVerifyMode>(fwd_flags);
            std::vector<ds41::runtime::Ds41Tp4Runtime::BlockVerifySlotOut> bv_outs(bv_reqs.size());
            std::string bverr;
            if (!engine->tp4_runtime.verify_dspark_block_distributed(
                    mode, bv_reqs.data(), static_cast<int>(bv_reqs.size()), bv_outs.data(), &bverr,
                    worker_has_sparse_fork ? &worker_sparse_fork : nullptr)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u verify_dspark_block_distributed failed: %s\n",
                             engine->cfg.rank, bverr.c_str());
                return DS41_ERR_INTERNAL;
            }
            return DS41_OK;
        }
    }
    return DS41_ERR_INTERNAL;
}

ds41_status_t step_worker_locked(ds41_engine_t* engine) {
    struct WorkerStepFailGuard {
        ds41_engine_t* eng = nullptr;
        bool ok = false;
        ~WorkerStepFailGuard() noexcept {
            if (!ok && eng) {
                if (eng->use_tp4_runtime) {
                    if (eng->tp4_runtime.has_pending_async_checkpoint()) {
                        (void)eng->tp4_runtime.cancel_pending_async_checkpoint(-1);
                    }
                }
                if (eng->worker_staged_vis_seq != 0u || eng->slice.has_vision_roce_tx) {
                    eng->cluster.abort_after_vision_fault();
                    eng->worker_staged_vis_seq = 0u;
                    eng->worker_staged_vis_is_roce = false;
                    eng->slice.has_vision_roce_tx = false;
                    eng->slice.vision_tx_is_roce = false;
                    if (eng->use_tp4_runtime) eng->tp4_runtime.set_next_vision_inject(nullptr);
                }
            }
        }
    } fail_guard{engine, false};
    ds41::phase_stats::Timer timer;
    const ds41_status_t st = step_worker_dispatch_locked(engine, timer);
    timer.finish(engine->phase_stats, engine->cfg.rank, st == DS41_OK);
    if (st == DS41_OK || (st == DS41_ERR_NOT_FOUND && engine->cluster.is_clean_worker_shutdown())) {
        fail_guard.ok = true;
    }
    return st;
}

