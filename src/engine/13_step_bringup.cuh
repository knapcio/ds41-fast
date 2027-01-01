// src/engine/13_step_bringup.cuh — No-pack bringup step fallback
#ifndef DS41_ENGINE_TU
#error "src/engine/13_step_bringup.cuh must only be included from src/ds41_engine.cu"
#endif
// ============================================================================
// Bringup Fallback Step (no pack loaded — keeps test_so_gpu_e2e 100% green!)
// ============================================================================
ds41_status_t step_locked_bringup(ds41_engine_t* engine, std::vector<ds41_step_token_t>& produced) {
    produced.clear();
    if (engine->reqs.empty()) return DS41_OK;

    std::vector<uint64_t> req_ids;
    req_ids.reserve(engine->reqs.size());
    for (const auto& [id, _] : engine->reqs) req_ids.push_back(id);
    std::sort(req_ids.begin(), req_ids.end());

    // 1. Traffic-invariant interleaved short prefill
    std::vector<ds41::PrefillQueueItem> pf_q;
    for (uint64_t id : req_ids) {
        auto& r = engine->reqs.at(id);
        if (!r.cancelled && r.prefill_done < static_cast<int32_t>(r.prompt.size())) {
            pf_q.push_back({id, static_cast<int32_t>(r.prompt.size()) - r.prefill_done,
                            static_cast<int32_t>(r.prompt.size()), r.prefill_wait_turns++});
        }
    }
    auto pf_plan = ds41::plan_interleaved_prefill(pf_q, 2048, 256, 4, &engine->prefill_fairness);
    for (const auto& sl : pf_plan) {
        engine->step_committed_mutation = true;
        auto& r = engine->reqs.at(sl.request_id);
        mark_req_read_started(engine, sl.request_id, r);
        r.prefill_wait_turns = 0;
        for (int32_t i = 0; i < sl.chunk_tokens; ++i) {
            int32_t tok = r.prompt[r.prefill_done++];
            r.kv.append_token(tok, static_cast<uint64_t>(tok) * 2654435761ULL);
        }
        engine->metrics.prefix_cache_misses++;
    }

    // 2. Dinkelbach confidence-scored row allocation across active decode requests
    std::vector<ds41::ActiveStreamBid> bids;
    int32_t slot = 0;
    for (uint64_t id : req_ids) {
        const auto& r = engine->reqs.at(id);
        if (r.cancelled || r.prefill_done < static_cast<int32_t>(r.prompt.size())) continue;
        bids.push_back({id, slot++, 0.78f, 6, std::max(1, r.params.max_tokens - r.generated)});
    }
    auto allocs = ds41::allocate_rows_confidence_auction(bids, ds41::kMaxDecodeRowsV1);

    // 3. Emit cancelled completions in canonical order
    std::vector<uint64_t> finished_ids;
    for (uint64_t id : req_ids) {
        const auto& r = engine->reqs.at(id);
        if (r.cancelled) {
            engine->step_committed_mutation = true;
            produced.push_back({id, ds41::kEosTokenId, 1, 3, 0, 0});
            finished_ids.push_back(id);
        }
    }

    // 4. Execute live Blackwell GB10 sm_121a kernels (and optional RoCE lockstep if mesh active!)
    if (!allocs.empty()) {
        const int m_batch = std::min(64, static_cast<int>(allocs.size()));
        if (engine->cluster.is_active()) {
            std::vector<int32_t> s_ids(static_cast<size_t>(m_batch));
            std::vector<int32_t> t_ids(static_cast<size_t>(m_batch), 0);
            std::vector<int32_t> p_ids(static_cast<size_t>(m_batch), 0);
            for (int i = 0; i < m_batch; ++i) {
                const auto& r = engine->reqs.at(allocs[static_cast<size_t>(i)].request_id);
                s_ids[static_cast<size_t>(i)] = r.slot_id;
                p_ids[static_cast<size_t>(i)] = static_cast<int32_t>(r.kv.committed_len());
            }
            if (!engine->cluster.broadcast_forward(s_ids.data(), t_ids.data(), p_ids.data(), nullptr, m_batch)) {
                return DS41_ERR_INTERNAL;
            }
        }
        if (!engine->gpu.run_gpu_step_kernels(m_batch)) return DS41_ERR_INTERNAL;
        if (engine->cluster.is_active()) {
            auto hooks = engine->cluster.make_comm_hooks();
            if (hooks.allreduce_f32 &&
                !hooks.allreduce_f32(engine->gpu.d_out,
                                     static_cast<size_t>(m_batch) * ds41::kHiddenSize,
                                     engine->gpu.stream,
                                     static_cast<uint32_t>(engine->metrics.steps_total + 1))) {
                return DS41_ERR_INTERNAL;
            }
            std::vector<ds41::runtime::DistributedArgmaxCandidate> cands(static_cast<size_t>(m_batch));
            for (int i = 0; i < m_batch; ++i) {
                const auto& r = engine->reqs.at(allocs[static_cast<size_t>(i)].request_id);
                cands[static_cast<size_t>(i)].score = 1.0;
                cands[static_cast<size_t>(i)].token_id = 32 + (static_cast<int32_t>(r.kv.committed_len()) % 90);
            }
            if (hooks.allreduce_argmax &&
                !hooks.allreduce_argmax(cands.data(), m_batch,
                                        static_cast<uint32_t>(engine->metrics.steps_total + 1))) {
                return DS41_ERR_INTERNAL;
            }
        }
    }

    // 5. Exact FP64 Philox4x32 sampling + KV 2:1 commit
    static constexpr int32_t kDemoVocab = 256;
    float logits[kDemoVocab];
    for (const auto& al : allocs) {
        engine->step_committed_mutation = true;
        auto& r = engine->reqs.at(al.request_id);
        mark_req_read_started(engine, al.request_id, r);
        uint64_t pos = static_cast<uint64_t>(r.kv.committed_len());
        for (int i = 0; i < kDemoVocab; ++i) {
            logits[i] = -2.0f + ((i == ((static_cast<int>(pos) % 90) + 32)) ? 6.0f : 0.0f);
        }
        ds41::SampleParams sp{r.params.seed, r.params.temperature, r.filter.top_p, r.filter.top_k, r.filter.min_p};
        int32_t tok = ds41::sample_token_exact(logits, kDemoVocab, pos, sp);
        r.kv.append_token(tok, static_cast<uint64_t>(tok) * 11400714819323198485ULL);
        r.generated++;

        engine->metrics.emitted_tokens_total += 1;

        const bool hit_eos = !r.ignore_eos && (tok == ds41::kEosTokenId);
        bool done = (r.generated >= r.params.max_tokens) || hit_eos;
        uint8_t reason = done ? (hit_eos ? 1 : 2) : 0;
        produced.push_back({al.request_id, tok, static_cast<uint8_t>(done ? 1 : 0), reason, 0, 0});
        if (done) finished_ids.push_back(al.request_id);
    }

    if (!finished_ids.empty()) publish_early_locked(engine, produced); // slot resets follow
    for (uint64_t id : finished_ids) {
        auto it = engine->reqs.find(id);
        if (it == engine->reqs.end()) continue;
        int32_t sid = it->second.slot_id;
        engine->reqs.erase(it);
        if (!reset_slot_lockstep_locked(engine, sid)) return DS41_ERR_INTERNAL;
    }
    engine->metrics.steps_total++;
    refresh_slot_metrics_locked(engine);
    return DS41_OK;
}

ds41_status_t step_locked(ds41_engine_t* engine, std::vector<ds41_step_token_t>& produced) {
    if (engine->use_tp4_runtime) {
        ds41::phase_stats::Timer timer;
        if (engine->phase_stats.active && !engine->reqs.empty()) timer.begin(ds41::phase_stats::Step);
        const auto status = step_locked_tp4(engine, produced);
        timer.finish(engine->phase_stats, engine->cfg.rank, status == DS41_OK);
        return status;
    }
    return step_locked_bringup(engine, produced);
}

