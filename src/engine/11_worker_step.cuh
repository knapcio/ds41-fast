// src/engine/11_worker_step.cuh — Worker rank (rank > 0) lockstep step loop
#ifndef DS41_ENGINE_TU
#error "src/engine/11_worker_step.cuh must only be included from src/ds41_engine.cu"
#endif
// ============================================================================
// Worker Rank (rank > 0) Lockstep Step Loop
// ============================================================================
// Shared worker truncate helper used by standalone `CmdTruncateSlot` AND by
// Pass 27D coalesced inline truncate at the top of `CmdDraftDspark`/`CmdForward`!
inline bool exec_worker_truncate_locked(
    ds41_engine_t* engine,
    const std::vector<WireTruncateItem>& trunc_items,
    const WireForkCmd* finish_fork_cmd,
    bool prof
) {
    if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) {
        return false;
    }
    auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (finish_fork_cmd != nullptr) {
        if (!exec_finish_fork_locked(engine, *finish_fork_cmd, "worker")) {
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
                return false;
            }
        }
        if (!engine->tp4_runtime.kv_pool().truncate_slot(
                item.slot_id, item.new_len, engine->tp4_runtime.stream())) {
            return false;
        }
        engine->tp4_runtime.truncate_dspark_window_slot(item.slot_id, item.new_len);
        if (item.batch_start_row >= 0 && item.base_pos >= 0 && item.new_len > item.base_pos) {
            const int n_valid = item.new_len - item.base_pos;
            for (int r = 0; r < n_valid; ++r) {
                win_slots.push_back(item.slot_id);
                win_rows.push_back(item.batch_start_row + r);
                win_pos.push_back(item.base_pos + r);
            }
        }
        if (item.slot_id >= 0 && static_cast<size_t>(item.slot_id) < engine->slot_history.size() &&
            item.new_len >= 0 &&
            engine->slot_history[static_cast<size_t>(item.slot_id)].size() > static_cast<size_t>(item.new_len)) {
            engine->slot_history[static_cast<size_t>(item.slot_id)].resize(static_cast<size_t>(item.new_len));
        }
    }
    if (!win_slots.empty() && engine->tp4_runtime.has_dspark()) {
        std::string werr;
        if (!engine->tp4_runtime.commit_dspark_window_from_batch(
                win_slots.data(), win_rows.data(), win_pos.data(),
                static_cast<int>(win_slots.size()), &werr,
                ds41::dspark_p17f::env_dspark_fast_p17f())) {
            std::fprintf(stderr, "[ds41_engine] worker rank=%u commit_dspark_window failed: %s\n",
                         engine->cfg.rank, werr.c_str());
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
    if (st == SliceStep::Failed) return DS41_ERR_INTERNAL;
    if (st == SliceStep::Suspended) return DS41_OK;
    const int M = s.rows();
    const bool final_chunk = static_cast<uint32_t>(s.positions[0] + M) >= s.prompt_total_len;
    if (!finish_sliced_engram_locked(engine, final_chunk)) return DS41_ERR_INTERNAL;
    prime_hfd_after_prefill_forward_locked(
        engine, s.slot_ids.data(), s.positions.data(), M, s.prompt_total_len, s.fout);
    log_prefill_digest_locked(engine, s.slot_ids[0], s.positions[0], M, s.prompt_total_len);
    engine->metrics.steps_total++;
    return DS41_OK;
}

ds41_status_t step_worker_locked(ds41_engine_t* engine) {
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

    int32_t draft_k[ds41::kMaxSlots]{};
    const WorkerPollStatus ps = engine->cluster.worker_poll_cmd(
        50 /* ms */, reset_slot_id, spec_k_cmd, slot_ids, token_ids, positions, sample_params, trunc_items,
        has_sp, fwd_flags, prompt_total_len, &bv_reqs, &proposal_scales_u64, &fork_cmd,
        &inline_snap_slots, &inline_snap_ks, &inline_la_hdr, &inline_la_tokens,
        &worker_sparse_fork, &worker_has_sparse_fork,
        &worker_p19c_tables, &worker_p19c_suffix_tbls,
        &worker_p25b_oco_inv_tau, &worker_p25b_sp_tbls, &worker_p25b_hfd_masked_slots,
        &has_inline_trunc, &has_inline_trunc_fork, &inline_trunc_fork_cmd, draft_k);

    if (engine->nvme_kv && ps != WorkerPollStatus::Timeout) engine->nvme_kv->writer.note_activity();
    switch (ps) {
        case WorkerPollStatus::Timeout:
            if (engine->nvme_kv) nvme_kv_maintain_locked(engine);
            return DS41_OK;
        case WorkerPollStatus::CmdShutdown:
            return DS41_ERR_NOT_FOUND;
        case WorkerPollStatus::Error:
            return DS41_ERR_INTERNAL;
        case WorkerPollStatus::CmdVisionChunk: {
            if (!engine->vision_enabled) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u FATAL: received CmdVisionChunk while --vision is disabled\n",
                             engine->cfg.rank);
                return DS41_ERR_INTERNAL;
            }
            const auto& vpos = engine->cluster.last_worker_vis_positions();
            const auto& vemb = engine->cluster.last_worker_vis_embeds();
            const uint32_t vis_seq = engine->cluster.last_worker_vis_chunk_seq();
            const size_t nbytes = vemb.size() * sizeof(uint16_t);
            if (vis_seq == 0u || vpos.empty() || nbytes == 0u || !engine->use_tp4_runtime) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u FATAL: invalid CmdVisionChunk (seq=%u rows=%zu)\n",
                             engine->cfg.rank, vis_seq, vpos.size());
                return DS41_ERR_INTERNAL;
            }
            if (!engine->worker_vis_slab.alloc(nbytes) ||
                cudaMemcpy(engine->worker_vis_slab.ptr, vemb.data(), nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u CmdVisionChunk H2D failed\n", engine->cfg.rank);
                engine->worker_staged_vis_seq = 0u;
                engine->tp4_runtime.set_next_vision_inject(nullptr);
                return DS41_ERR_INTERNAL;
            }
            engine->worker_vis_positions = vpos;
            ds41::vision::VisionInjectDesc desc{};
            desc.d_embeds_bf16  = engine->worker_vis_slab.ptr;
            desc.h_positions    = engine->worker_vis_positions.data();
            desc.num_embeds     = static_cast<uint32_t>(engine->worker_vis_positions.size());
            desc.placeholder_id = ds41::vision::kVisionPlaceholderId;
            engine->tp4_runtime.set_next_vision_inject(&desc);
            engine->worker_staged_vis_seq = vis_seq;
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
        case WorkerPollStatus::CmdEvictParked:
            if (reset_slot_id < 0 || static_cast<size_t>(reset_slot_id) >= engine->slot_history.size())
                return DS41_ERR_INTERNAL;
            return reset_slot_lockstep_locked(engine, reset_slot_id) ? DS41_OK : DS41_ERR_INTERNAL;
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
        case WorkerPollStatus::CmdCheckpointSlot: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.is_initialized()) {
                return DS41_ERR_INTERNAL;
            }
            const int32_t ckpt_id = spec_k_cmd;
            if (reset_slot_id < 0 || static_cast<size_t>(reset_slot_id) >= engine->slot_checkpoints.size() ||
                ckpt_id < 0 || ckpt_id >= ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot) {
                return DS41_ERR_INTERNAL;
            }
            trim_idle_ckpt_buffers_locked(engine);
            std::string cerr;
            const bool use_resident =
                (ckpt_id == 1) && ds41::runtime::ResidentSlotCheckpointMeta::env_enabled();
            if (!engine->tp4_runtime.checkpoint_slot_state(
                    reset_slot_id,
                    engine->slot_checkpoints[static_cast<size_t>(reset_slot_id)][static_cast<size_t>(ckpt_id)],
                    &cerr,
                    use_resident)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%u checkpoint_slot_state failed: %s\n",
                             engine->cfg.rank, cerr.c_str());
                return DS41_ERR_INTERNAL;
            }
            if (ckpt_id == 0 && prefix_digest_enabled()) {
                log_prefix_digest(engine, reset_slot_id, engine->slot_checkpoints[static_cast<size_t>(reset_slot_id)][0]);
            }
            return DS41_OK;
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
            if ((static_cast<uint32_t>(spec_k_cmd) & ds41::prefix_resume::kAdoptFlagResume) != 0u) {
                // DS41_PREFIX_RESUME: child slot = reset_slot_id, positions = {replay_start, keep_len, donor}.
                // Always takes part in the all-rank vote (a malformed command votes "no"); a failed
                // vote rolls the child back locally and is not an error.
                const bool well_formed = positions.size() >= 3u;
                bool committed = false;
                if (!prefix_resume_apply_and_vote_locked(
                        engine, reset_slot_id,
                        well_formed ? positions[2] : -1,
                        well_formed ? positions[0] : 0,
                        well_formed ? positions[1] : 0,
                        &committed)) {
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
        case WorkerPollStatus::CmdDraftDspark: {
            if (!engine->use_tp4_runtime || !engine->tp4_runtime.has_dspark()) {
                return DS41_ERR_INTERNAL;
            }
            const bool prof = engine->decode_prof.enabled;
            if (prof) {
                engine->cluster.set_profiler(&engine->decode_prof);
                engine->engram_store.set_profiler(&engine->decode_prof);
            }
            // Pass 27D: Apply piggybacked prior-step truncate (+ finish_fork) FIRST in exact canonical order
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
            engine->tp4_runtime.prepare_dspark_stream_mailbox(B, spec_k_cmd);
            engine->engram_store.start_draft_prefetch(
                slot_ids.data(), token_ids.data(), positions.data(), B, spec_k_cmd,
                engine->tp4_runtime.dspark_stream_mailbox());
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
                    capture_trace_draft, (fwd_flags & kDraftFlagSlotDepth) ? draft_k : nullptr)) {
                if (has_prop_scales) (void)engine->proposal_scale_ctrl.end_follower_step(engine->proposal_step_id);
                std::fprintf(stderr, "[ds41_engine] worker rank=%u draft_dspark_block failed: %s\n",
                             engine->cfg.rank, derr.c_str());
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
            for (int b = 0; b < B; ++b) {
                if (!engine->tp4_runtime.kv_pool().snapshot_slot_for_spec(
                        slot_ids[static_cast<size_t>(b)],
                        token_ids[static_cast<size_t>(b)],
                        engine->tp4_runtime.stream())) {
                    return DS41_ERR_INTERNAL;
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
            const bool is_prefill = prompt_total_len != 0u || M >= 128 ||
                (fwd_flags & (2u | 4u | kFwdFlagLmHeadSliceTails)) != 0u;
            StepProfileStats* active_prof = prof_enabled
                ? (is_prefill ? &engine->prefill_prof : &engine->decode_prof)
                : nullptr;
            if (active_prof) {
                if (is_prefill) active_prof->reset_window();
                engine->cluster.set_profiler(active_prof);
                engine->engram_store.set_profiler(active_prof);
            }
            // Pass 27D: Apply piggybacked prior-step truncate (+ finish_fork) FIRST in exact canonical order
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

            // Pass 16J + 16N: Handle fused inline prepare_fork_slots (`kFwdFlagInlinePrepareFork`) before history & prefetch!
            if ((fwd_flags & kFwdFlagInlinePrepareFork) != 0u && engine->use_tp4_runtime) {
                if (!exec_prepare_fork_locked(engine, fork_cmd)) {
                    std::fprintf(stderr, "[ds41_engine] worker rank=%u inline prepare_fork_slots failed\n", engine->cfg.rank);
                    return DS41_ERR_INTERNAL;
                }
            }

            // v0.7 Native Vision: verify staged CMD_VISION_CHUNK sequence ID matches CMD_FORWARD
            // before entering any collective forward (fail-closed against reordering or dropped staging!).
            const uint32_t expected_vis_seq = engine->cluster.last_worker_fwd_vis_seq();
            if (expected_vis_seq != 0u) {
                if (!engine->vision_enabled ||
                    engine->worker_staged_vis_seq != expected_vis_seq ||
                    !engine->tp4_runtime.has_pending_vision_inject()) {
                    std::fprintf(stderr,
                        "[ds41_engine] worker rank=%u FATAL: vision_chunk_seq mismatch before CMD_FORWARD (expected=%u staged=%u pending=%d)\n",
                        engine->cfg.rank, expected_vis_seq, engine->worker_staged_vis_seq,
                        engine->tp4_runtime.has_pending_vision_inject() ? 1 : 0);
                    engine->worker_staged_vis_seq = 0u;
                    engine->tp4_runtime.set_next_vision_inject(nullptr);
                    return DS41_ERR_INTERNAL;
                }
                engine->worker_staged_vis_seq = 0u;
            } else if (engine->worker_staged_vis_seq != 0u) {
                std::fprintf(stderr,
                    "[ds41_engine] worker rank=%u FATAL: stale staged vision_chunk_seq=%u on non-vision CMD_FORWARD\n",
                    engine->cfg.rank, engine->worker_staged_vis_seq);
                engine->worker_staged_vis_seq = 0u;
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

            record_slot_history_locked(engine, slot_ids.data(), token_ids.data(), positions.data(), M);
            if (engine->use_tp4_runtime) {
                const bool is_paired_32k = (fwd_flags & kFwdFlagPaired32k) != 0u;
                const WirePaired32k wire_p32k = is_paired_32k ? engine->cluster.last_worker_paired_32k() : WirePaired32k{};
                if (is_paired_32k) {
                    if (!engine->paired_32k_ready || !engine->tp4_runtime.paired_32k_scratch_ready() ||
                        !wire_p32k.valid(M)) {
                        std::fprintf(stderr,
                            "[ds41_engine] worker rank=%u FATAL: paired 32K forward rejected (ready=%d/%d M=%d)\n",
                            engine->cfg.rank, engine->paired_32k_ready ? 1 : 0,
                            engine->tp4_runtime.paired_32k_scratch_ready() ? 1 : 0, M);
                        return DS41_ERR_INTERNAL;
                    }
                    const int pp_ma1 = ExternalEngramStore::prefetch_split(wire_p32k.chunk0_tokens, false);
                    const int pp_ma2 = ExternalEngramStore::prefetch_split(wire_p32k.chunk1_tokens, false);
                    const ds41::paired_32k::Paired32kEngramSplit p4{
                        wire_p32k.chunk0_tokens, pp_ma1, wire_p32k.chunk1_tokens, pp_ma2};
                    if (!engine->engram_store.resume_parked_lookahead(
                            slot_ids[0], positions[0], wire_p32k.chunk0_tokens)) {
                        return DS41_ERR_INTERNAL;
                    }
                    if (p4.valid()) {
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
                    // Pass 15M: Start worker Engram L1 NVMe prefetch IMMEDIATELY (even BEFORE inline snapshot_slot_for_spec)!
                    int pp_ma = 0;
                    if (engine->cfg.world_size == 4 && engine->cluster.is_active() &&
                        engine->cluster.sp_prefill_enabled() && M >= 64) {
                        bool contig = (M > 1);
                        for (int i = 1; i < M && contig; ++i) {
                            if (slot_ids[i] != slot_ids[0] || positions[i] != positions[0] + i) contig = false;
                        }
                        if (contig) {
                            pp_ma = ExternalEngramStore::prefetch_split(
                                M, M < engine->tp4_runtime.pingpong_min_rows() || vision_class);
                        }
                    }
                    if (is_prefill && !engine->engram_store.resume_parked_lookahead(slot_ids[0], positions[0], M)) {
                        return DS41_ERR_INTERNAL;
                    }
                    engine->engram_store.start_prefetch_for_batch(
                        slot_ids.data(), token_ids.data(), positions.data(), M, pp_ma > 0, pp_ma);
                }
                ExternalEngramStore::PrefetchScopeGuard pf_guard{&engine->engram_store};
                if ((fwd_flags & kFwdFlagInlineEngramLookahead) != 0u &&
                    inline_la_hdr.next_m > 0 &&
                    static_cast<int>(inline_la_tokens.size()) == inline_la_hdr.next_m) {
                    engine->engram_store.arm_next_chunk_lookahead(
                        inline_la_hdr.slot_id,
                        inline_la_hdr.pos0,
                        inline_la_tokens.data(),
                        inline_la_hdr.next_m,
                        inline_la_hdr.next_pp_ab != 0u,
                        inline_la_hdr.next_pp_ma);
                }
                if (!inline_snap_slots.empty() && inline_snap_slots.size() == inline_snap_ks.size()) {
                    auto tsnap = active_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    for (size_t sb = 0; sb < inline_snap_slots.size(); ++sb) {
                        if (!engine->tp4_runtime.kv_pool().snapshot_slot_for_spec(
                                inline_snap_slots[sb], inline_snap_ks[sb], engine->tp4_runtime.stream())) {
                            return DS41_ERR_INTERNAL;
                        }
                    }
                    if (active_prof) active_prof->spec_snapshot_ms += StepProfileStats::ms_since(tsnap);
                }
                ds41::runtime::ForwardOutput fout{};
                fout.lm_head_last_row_only = (fwd_flags & 2u) != 0u;
                fout.lm_head_slice_tails_only = (fwd_flags & kFwdFlagLmHeadSliceTails) != 0u;
                fout.skip_lm_head = (fwd_flags & 4u) != 0u;
                fout.keep_full_logits = (fwd_flags & 8u) != 0u;
                fout.skip_target_sample = (fwd_flags & 16u) != 0u;
                fout.disable_pb_cert = (fwd_flags & kFwdFlagDisablePbCert) != 0u;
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
                    s.slot_ids.swap(slot_ids);
                    s.token_ids.swap(token_ids);
                    s.positions.swap(positions);
                    s.sample_params.swap(sample_params);
                    if (!has_sp) s.sample_params.clear();
                    s.fout = fout;
                    s.prompt_total_len = prompt_total_len;
                    s.generation = wire.generation;
                    s.cuts = wire.cuts;
                    pf_guard.store = nullptr; // owned by the suspended chunk
                    return worker_advance_prefill_slice_locked(engine, /*start=*/true);
                }
                ds41::c1_pipe::arm(engine->tp4_runtime.c1_pipeline(), fwd_flags, engine->spec_gcouple);
                std::string ferr;
                const bool fwd_ok = is_paired_32k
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
                if (!fwd_ok) {
                    std::fprintf(stderr, "[ds41_engine] worker rank=%u %s failed: %s\n",
                                 engine->cfg.rank,
                                 is_paired_32k ? "forward_tokens_paired_32k" : "forward_tokens",
                                 ferr.c_str());
                    return DS41_ERR_INTERNAL;
                }
                if (auto* ps = engine->tp4_runtime.c1_pipeline(); ps && ps->prefetch_started)
                    pf_guard.store = nullptr; // The next draft already owns the caches.
                pf_guard.mark_success_preserve_lookahead();
                if (is_paired_32k) {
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
                        M);
                    std::string werr;
                    const bool allow_defer = !fout.skip_lm_head && fout.lm_head_slice_tails_only;
                    if (!commit_batched_prefill_dspark_window_locked(
                            engine, slot_ids.data(), positions.data(), M, auto_seeded_start_row, &werr, allow_defer)) {
                        std::fprintf(stderr,
                                     "[ds41_engine] worker rank=%u batched prefill commit_dspark_window failed: %s\n",
                                     engine->cfg.rank, werr.c_str());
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

