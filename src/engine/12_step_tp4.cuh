// src/engine/12_step_tp4.cuh — Rank-0 production 40-layer TP4 step orchestration
#ifndef DS41_ENGINE_TU
#error "src/engine/12_step_tp4.cuh must only be included from src/ds41_engine.cu"
#endif
// ============================================================================
// Production 40-Layer TP4 Runtime Step (Rank 0)
// ============================================================================
ds41_status_t finish_request_tp4_locked(ds41_engine_t* engine, uint64_t id) {
    auto it = engine->reqs.find(id);
    if (it == engine->reqs.end()) return DS41_OK;
    if (!flush_pending_async_checkpoint_locked(engine)) return DS41_ERR_INTERNAL;
    StepProfileStats* fp = engine->decode_prof.enabled ? &engine->decode_prof : nullptr;
    const auto t_fin0 = fp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const int32_t slot = it->second.slot_id;
    const bool was_cancelled = it->second.cancelled;
    int32_t prompt_ckpt_len = it->second.prompt_ckpt_len;
    // DS41_PREFIX_SPLIT: a shared beginning is as recent as the last conversation that came from it.
    if (const auto& l = it->second.share_link; engine->parked_mgr.split_key(l.donor_slot) != 0ULL &&
        engine->parked_mgr.parked_serial(l.donor_slot) == l.donor_serial) {
        engine->parked_mgr.touch(l.donor_slot);
    }

    bool parked_ok = false;
    // DS41_PREFIX_CANCEL_PARK: a cancelled request keeps only checkpoints that predate it or its
    // own prompt-end checkpoint, or else parks as a resume-only donor (prefill provenance);
    // never a new decode-written ckpt 1 (include/ds41_prefix_cancel_park.hpp).
    const bool cancel_park = was_cancelled && engine->prefix_cancel_park_enabled;
    if (!it->second.vision_no_park && !it->second.resume_no_park && engine->prefix_park_enabled &&
        !it->second.faulted() &&
        (!was_cancelled || cancel_park) && slot >= 0 &&
        static_cast<size_t>(slot) < engine->slot_history.size()) {
        const int32_t cur_seq = engine->tp4_runtime.kv_pool().slot_seq_len(slot);
        // Pass 16J/17H.2: If request finished right after prefill (e.g. max_tokens=1),
        // skip expensive copied ckpt 0 when zero-copy resident ckpt 1 is enabled (or prompt_sz < 512)
        // so ckpt 1 parks the exact slot state with 0 bytes D2H & 0 sync!
        if (it->second.pending_prompt_ckpt) {
            it->second.pending_prompt_ckpt = false;
            const int32_t prompt_sz = static_cast<int32_t>(it->second.prompt.size());
            // A cancelled request never parks a ckpt 1, so it always copies its prompt-end ckpt 0.
            // Pre-<think> checkpoints also need copied ckpt 0 even when resident ckpt 1 is enabled.
            if ((was_cancelled || !ds41::runtime::ResidentSlotCheckpointMeta::env_enabled() ||
                 need_ckpt0_for_pre_think_locked(engine, it->second) ||
                 engine->tp4_runtime.kept_end_waits(slot, prompt_sz)) &&
                cur_seq == prompt_sz &&
                ds41::runtime::ResidentSlotCheckpointMeta::should_copy_prompt_ckpt0(
                    prompt_sz, engine->parked_mgr.min_prefix_tokens()) &&
                prompt_ckpt_len != prompt_sz) {
                bool ckpt_fatal = false;
                if (checkpoint_slot_lockstep_locked(engine, slot, 0, &ckpt_fatal)) {
                    if (!flush_pending_async_checkpoint_locked(engine)) return DS41_ERR_INTERNAL;
                    prompt_ckpt_len = prompt_sz;
                    it->second.prompt_ckpt_len = prompt_sz;
                } else if (ckpt_fatal || engine->cluster.is_active() ||
                           engine->tp4_runtime.a7_async_ckpt_enabled() ||
                           engine->tp4_runtime.async_ckpt_faulted()) {
                    return DS41_ERR_INTERNAL;
                }
            }
        }
        if (was_cancelled) {
            namespace cp = ds41::prefix_cancel_park;
            const auto& r = it->second;
            const auto& hist = engine->slot_history[static_cast<size_t>(slot)];
            cp::Inputs in{};
            in.park_enabled = engine->prefix_park_enabled;
            in.vision_no_park = r.vision_no_park;
            in.resume_no_park = r.resume_no_park;
            in.resume_enabled = engine->prefix_resume_level > 0 && engine->batch_invariant_exact;
            in.redirect_armed = engine->tp4_runtime.kv_pool().resume_redirect_armed(slot);
            in.cur_seq = cur_seq;
            in.history_len = static_cast<int32_t>(std::min<size_t>(hist.size(), static_cast<size_t>(INT32_MAX)));
            in.min_prefix = engine->parked_mgr.min_prefix_tokens();
            in.prompt_ckpt_len = prompt_ckpt_len;
            for (int c = 0; c < 2; ++c) {
                const auto& ck = engine->slot_checkpoints[static_cast<size_t>(slot)][static_cast<size_t>(c)];
                in.adopted_len[c] = r.adopted_ckpt_len[c];
                in.snap[c].valid = ck.valid();
                in.snap[c].resident = ck.resident_in_place;
                in.snap[c].seq_len = ck.seq_len;
            }
            if (static_cast<size_t>(slot) < engine->slot_resume_prov.size()) {
                in.prov = engine->slot_resume_prov[static_cast<size_t>(slot)];
            }
            cp::Decision dec = cp::decide(in);
            if (dec.park()) {
                maybe_append_pre_think_ckpt_locked(engine, slot, cur_seq, dec.ckpts);
                std::vector<int32_t> toks(hist.begin(), hist.begin() + cur_seq);
                parked_ok = engine->parked_mgr.park_slot_in_namespace(
                    slot, std::move(toks), dec.ckpts, r.cache_ns_id, r.cache_salt_id,
                    dec.mode == cp::Mode::kResumeOnly, r.share_link, dec.resume_horizon);
                if (parked_ok && r.split_key != 0ULL) {
                    if (dec.mode == cp::Mode::kCheckpoints && cur_seq == static_cast<int32_t>(r.prompt.size())) {
                        engine->parked_mgr.set_split_key(slot, r.split_key);
                    }
                } else if (parked_ok) {
                    if (dec.mode == cp::Mode::kResumeOnly) engine->prefix_stats.cancel_parks_resume_only++;
                    else engine->prefix_stats.cancel_parks++;
                }
            }
            if (engine->cfg.rank == 0) {
                int32_t c0 = 0, c1 = 0;
                for (const auto& e : dec.ckpts) {
                    if (e.ckpt_id == 0) c0 = e.seq_len;
                    else if (e.ckpt_id == 1) c1 = e.seq_len;
                }
                std::fprintf(stderr,
                    "[ds41_engine] prefix_cancel_park req=%llu slot=%d seq=%d prefill_done=%d parked=%d mode=%s ckpt0=%d ckpt1=%d resume_end=%d\n",
                    static_cast<unsigned long long>(id), slot, cur_seq, r.prefill_done, parked_ok ? 1 : 0,
                    dec.reason, c0, c1, dec.resume_horizon);
            }
        } else {
        std::vector<ds41::ParkedSlotPrefixManager::CheckpointEntry> ckpts;
        if (prompt_ckpt_len >= engine->parked_mgr.min_prefix_tokens() &&
            prompt_ckpt_len <= cur_seq &&
            engine->slot_checkpoints[static_cast<size_t>(slot)][0].valid()) {
            ckpts.push_back({0, prompt_ckpt_len});
            maybe_append_pre_think_ckpt_locked(engine, slot, cur_seq, ckpts);
        }
        if (cur_seq >= engine->parked_mgr.min_prefix_tokens() &&
            cur_seq > prompt_ckpt_len &&
            static_cast<int32_t>(engine->slot_history[static_cast<size_t>(slot)].size()) >= cur_seq) {
            const int32_t prompt_sz = static_cast<int32_t>(it->second.prompt.size());
            const bool untouched_prompt_end =
                ds41::runtime::ResidentSlotCheckpointMeta::certify_resident_prompt_end(
                    was_cancelled, it->second.faulted(), it->second.vision_no_park, it->second.resume_no_park,
                    prompt_sz, cur_seq, it->second.prefill_done, it->second.generated,
                    engine->tp4_runtime.kv_pool().resume_redirect_armed(slot),
                    engine->tp4_runtime.slot_state_faulted(slot));
            bool ckpt_fatal = false;
            if (checkpoint_slot_lockstep_locked(engine, slot, 1, &ckpt_fatal)) {
                auto& snap1 = engine->slot_checkpoints[static_cast<size_t>(slot)][1];
                if (untouched_prompt_end && snap1.valid() && snap1.resident_in_place && snap1.seq_len == prompt_sz) {
                    snap1.resident_meta.prompt_end_untouched = true;
                }
                ckpts.push_back({1, cur_seq});
            } else if (ckpt_fatal || engine->cluster.is_active() ||
                       engine->tp4_runtime.a7_async_ckpt_enabled() ||
                       engine->tp4_runtime.async_ckpt_faulted()) {
                return DS41_ERR_INTERNAL;
            }
        }
        if (!ckpts.empty() &&
            static_cast<int32_t>(engine->slot_history[static_cast<size_t>(slot)].size()) >= cur_seq) {
            std::vector<int32_t> toks(
                engine->slot_history[static_cast<size_t>(slot)].begin(),
                engine->slot_history[static_cast<size_t>(slot)].begin() + cur_seq);
            parked_ok = engine->parked_mgr.park_slot_in_namespace(
                slot, std::move(toks), std::move(ckpts), it->second.cache_ns_id,
                it->second.cache_salt_id, false, it->second.share_link);
        }
        } // !was_cancelled
    }

    // Numerical faults may come from state adopted from a parked donor; drop the donor and every parked
    // slot that shares pages with it, so a retry prefills cold. Grammar callback errors/dead-ends never implicate cached numerical KV state.
    const bool numerical_fault = has_numerical_fault(it->second);
    const int32_t suspect_donor =
        (numerical_fault && it->second.share_link.donor_slot >= 0 &&
         engine->parked_mgr.is_parked(it->second.share_link.donor_slot) &&
         engine->parked_mgr.parked_serial(it->second.share_link.donor_slot) == it->second.share_link.donor_serial)
            ? it->second.share_link.donor_slot : -1;
    if (parked_ok) engine->parked_mgr.set_begun(slot, it->second.begun_serial);
    // DS41_PREFIX_INFLIGHT_SHARE: the same for a donor that was running when this request attached.
    // Still running: it serves nobody else and never parks. Parked since then: evict it.
    int32_t suspect_live_donor = -1;
    if (numerical_fault && it->second.live_donor_serial != 0ULL) {
        for (auto& [other_id, q] : engine->reqs) {
            if (other_id != id && q.admit_serial == it->second.live_donor_serial) q.resume_no_park = true;
        }
        const auto& dl = it->second.live_donor_parked;
        if (dl.donor_slot >= 0 && dl.donor_slot != suspect_donor && engine->parked_mgr.is_parked(dl.donor_slot) &&
            engine->parked_mgr.parked_serial(dl.donor_slot) == dl.donor_serial) {
            suspect_live_donor = dl.donor_slot;
        }
    }
    if (parked_ok && it->second.admit_serial != 0ULL) {
        const uint64_t serial = it->second.admit_serial;
        for (auto& [_, q] : engine->reqs) {
            if (q.live_donor_serial == serial) q.live_donor_parked = {slot, engine->parked_mgr.parked_serial(slot), 0};
        }
    }
    // The donor's lineage is not everyone who may have read a suspect page: another request from the same donor can still
    // run, conversations with one shared beginning (DS41_PREFIX_SPLIT) are not one lineage, and a next turn that took over
    // its slot has no link at all. The page tables know them. Parked ones go. Running ones serve nobody else and never park.
    std::vector<int32_t> page_sharers;
    if (numerical_fault) {
        const auto& pool = engine->tp4_runtime.kv_pool();
        for (int32_t s = 0; s < static_cast<int32_t>(engine->slot_history.size()); ++s) {
            if (s != slot && engine->parked_mgr.is_parked(s) && pool.slots_share_pages(slot, s)) page_sharers.push_back(s);
        }
        for (auto& [other_id, q] : engine->reqs) {
            if (other_id != id && pool.slots_share_pages(slot, q.slot_id)) q.resume_no_park = true;
        }
    }
    if (it->second.inflight_hold.active()) note_prefix_outcome_locked(engine, it->second); // cancelled while held
    engine->step_committed_mutation = true; // from here a failure leaves a suspect donor behind that nobody would evict
    engine->reqs.erase(it);
    for (const int32_t donor : {suspect_donor, suspect_live_donor}) {
        for (const int32_t s : engine->parked_mgr.lineage(donor)) { // empty if the first donor's walk got it
            if (!evict_parked_slot_lockstep_locked(engine, s)) return DS41_ERR_INTERNAL;
        }
    }
    for (const int32_t s : page_sharers) {
        if (engine->parked_mgr.is_parked(s) && !evict_parked_slot_lockstep_locked(engine, s)) return DS41_ERR_INTERNAL;
    }
    if (parked_ok && !enforce_parked_limits_locked(engine, slot)) {
        if (fp) {
            fp->finish_req_ms += StepProfileStats::ms_since(t_fin0);
            fp->finish_req_calls++;
        }
        return DS41_ERR_INTERNAL;
    }
    if (!parked_ok) {
        if (!reset_slot_lockstep_locked(engine, slot)) {
            if (fp) {
                fp->finish_req_ms += StepProfileStats::ms_since(t_fin0);
                fp->finish_req_calls++;
            }
            return DS41_ERR_INTERNAL;
        }
    }
    engine->end_early_releases++;
    if (fp) {
        fp->finish_req_ms += StepProfileStats::ms_since(t_fin0);
        fp->finish_req_calls++;
    }
    return DS41_OK;
}

// Marks `r` when the sampled row has no exact distribution. Returns true if it is healthy.
inline bool check_sampled_row(ActiveReq& r, uint64_t id, const ds41::runtime::TokenSampleOutput& row) {
    // Test hook: a request with this seed faults after 16 tokens. Unset = off.
    static const char* const inject_env = std::getenv("DS41_TEST_FAULT_SEED");
    static const bool inject = inject_env != nullptr && inject_env[0] != '\0';
    static const uint64_t inject_seed = inject ? std::strtoull(inject_env, nullptr, 10) : 0u;
    const bool injected = inject && r.params.seed == inject_seed && r.generated >= 16;
    if (!r.faulted() && (row.faulted() || injected)) {
        // After cross-rank reduction, +inf/NaN from any rank wins over -1e300; a finite score <= -1e299
        // occurs only when an active grammar mask excluded every token across all ranks without any
        // numerical NaN/Inf, so classify it as kGrammar and preserve healthy parked prefix donors.
        const bool empty_grammar_mask =
            !injected && r.grammar.active() && std::isfinite(row.best_score) && row.best_score <= -1e299;
        r.fault = empty_grammar_mask
            ? ds41::numeric_guard::Fault::kGrammar
            : ds41::numeric_guard::Fault::kNonFinite;
        std::fprintf(stderr, "[ds41_engine] %s fault rank=0 req=%llu slot=%d pos=%d: request quarantined\n",
                     empty_grammar_mask ? "grammar" : "numerical",
                     static_cast<unsigned long long>(id), r.slot_id, r.next_pos);
    }
    return !r.faulted();
}

// Draws up to kMaxMaskedRows rows of the last pass again on every rank, each with its mask.
inline bool draw_masked_locked(ds41_engine_t* engine, const ds41::grammar::MaskedRow* rows, int n, const uint32_t* masks,
                               ds41::runtime::TokenSampleOutput* out, bool* fault_witness = nullptr) {
    std::string err;
    if (!engine->cluster.broadcast_masked_rows(rows, n, masks, ds41::grammar::vocab_words(ds41::kVocabSize)) ||
        !engine->tp4_runtime.sample_rows_masked(rows, n, masks, out, &err, fault_witness)) {
        std::fprintf(stderr, "[ds41_engine] rank=0 masked draw failed: %s\n", err.empty() ? "command not sent" : err.c_str());
        return false;
    }
    engine->cluster.note_collective_sync();
    return true;
}

// All logits of up to kMaxMaskedRows rows of the last pass, on rank 0. nullptr: failed.
inline const float* gather_logits_locked(ds41_engine_t* engine, const ds41::grammar::MaskedRow* rows, int n) {
    std::string err;
    const float* logits = nullptr;
    if (!engine->cluster.broadcast_masked_rows(rows, n, nullptr, 0u) ||
        !engine->tp4_runtime.gather_row_logits(rows, n, &logits, &err) || !logits) {
        std::fprintf(stderr, "[ds41_engine] rank=0 logits not gathered: %s\n", err.empty() ? "command not sent" : err.c_str());
        return nullptr;
    }
    engine->cluster.note_collective_sync();
    return logits;
}

// The sampling inputs of a row of `r` in the target pass. With DS41_FILTER_PASS_LIST a request with filters also asks for the best
// tokens of the row.
inline ds41::SampleParams row_params(const ds41_engine_t* engine, const ActiveReq& r, uint64_t seed) {
    ds41::SampleParams sp{seed, r.params.temperature, r.params.top_p, r.params.top_k};
    if (engine->pass_lists && (r.filter.on() || engine->redraw_test)) sp.top_k = ds41::token_list::kWanted;
    return sp;
}

inline void log_redraw_test(const ds41_engine_t* engine) {
    const auto& dsc = engine->decode_scratch;
    std::fprintf(stderr, "[ds41_engine] redraw test: %llu rows the same as in the pass, %llu more the same on GPU and CPU\n",
                 static_cast<unsigned long long>(dsc.test_equal), static_cast<unsigned long long>(dsc.test_apart));
    for (size_t k = 0; k < std::size(ds41::grammar::kRedrawTestFilters); ++k) {
        const auto& f = ds41::grammar::kRedrawTestFilters[k];
        std::fprintf(stderr, "[ds41_engine] redraw test: top_p %g top_k %d min_p %g: both ways of the filter the same, the short list settled %llu of %llu rows\n",
                     static_cast<double>(f.top_p), f.top_k, static_cast<double>(f.min_p), static_cast<unsigned long long>(dsc.test_short[k]),
                     static_cast<unsigned long long>(dsc.test_filtered));
        if (dsc.test_lists == 0u) continue;
        std::fprintf(stderr, "[ds41_engine] redraw test: top_p %g top_k %d min_p %g: the lists of the pass the same, they settled %llu of %llu rows\n",
                     static_cast<double>(f.top_p), f.top_k, static_cast<double>(f.min_p), static_cast<unsigned long long>(dsc.test_pass[k]),
                     static_cast<unsigned long long>(dsc.test_lists));
    }
}

// The lists that the pass left for the row, against all of its logits: each token has the bits of its logit and its place in the
// order, no token ahead of the winner is missing, and what they settle is what the full filter draws.
inline bool list_test_locked(ds41_engine_t* engine, const float* logits, const ds41::grammar::MaskedRow& row, const ds41::FilteredDraw& drawn) {
    static const std::vector<uint32_t> half(ds41::grammar::vocab_words(ds41::kVocabSize), 0x55555555u);
    auto& dsc = engine->decode_scratch;
    const auto view = engine->tp4_runtime.token_lists(row.batch_row);
    if (view.first == nullptr) return true;
    const auto bad = [&](const char* what, int rank, int token) {
        std::fprintf(stderr, "[ds41_engine] FATAL redraw test: slot=%d pos=%d row=%d T=%g, lists of the pass: %s (rank %d, token %d)\n",
                     row.slot, row.position, row.batch_row, row.temperature, what, rank, token);
        return false;
    };
    const ds41::TokenRace race{row.seed, static_cast<uint64_t>(row.position), 1.0 / static_cast<double>(row.temperature)};
    for (int k = 0; k < view.ranks; ++k) {
        const auto& l = view.first[k * view.stride];
        const auto cut = ds41::tp::vocab_range(k, view.ranks);
        if (l.ok != 1) continue;
        if (l.n < 0 || l.n > ds41::token_list::kSize) return bad("wrong length", k, l.n);
        for (int i = 0; i < l.n; ++i) {
            if (l.id[i] < cut.first || l.id[i] >= cut.first + cut.size()) return bad("a token of another rank", k, l.id[i]);
            if (std::memcmp(&l.logit[i], &logits[l.id[i]], sizeof(float)) != 0) return bad("another logit", k, l.id[i]);
            if (i > 0 && !ds41::ranks_ahead({l.logit[i - 1], l.id[i - 1], 0u}, {l.logit[i], l.id[i], 0u})) return bad("wrong order", k, l.id[i]);
        }
    }
    const ds41::token_list::Merged lists(view, nullptr, race, drawn);
    if (lists.n > 0) {
        int ahead = 0;
        const ds41::RankedToken winner{logits[drawn.token], drawn.token, 0u};
        for (int v = 0; v < ds41::kVocabSize; ++v) ahead += ds41::ranks_ahead({logits[v], v, 0u}, winner);
        if (lists.sure != ahead + 1 || lists.top[ahead].id != drawn.token) return bad("tokens ahead of the winner are missing", lists.sure, drawn.token);
    }
    ++dsc.test_lists;
    std::vector<ds41::RankedToken> kept;
    for (size_t k = 0; k < std::size(ds41::grammar::kRedrawTestFilters); ++k) {
        const auto& f = ds41::grammar::kRedrawTestFilters[k];
        for (const uint32_t* allowed : {half.data(), static_cast<const uint32_t*>(nullptr)}) {
            const auto quick = ds41::token_list::settle(view, allowed, race, f, drawn, kept);
            if (quick.token < 0) continue;
            const auto full = ds41::draw_filtered(logits, ds41::kVocabSize, allowed, race, f, drawn, kept);
            if (quick.token != full.token || quick.bad != full.bad || std::memcmp(&quick.score, &full.score, sizeof(double)) != 0)
                return bad(allowed ? "another draw, half of the tokens" : "another draw", static_cast<int>(k), quick.token);
            if (!allowed) ++dsc.test_pass[k];
        }
    }
    return true;
}

// The full filter and the one with the short list in front give the same token and score, for the filters of the test and with
// every second token refused. `drawn`: what the pass drew.
inline bool filter_test_locked(ds41_engine_t* engine, const float* logits, const ds41::grammar::MaskedRow& row,
                               const ds41::FilteredDraw& drawn) {
    static const std::vector<uint32_t> half(ds41::grammar::vocab_words(ds41::kVocabSize), 0x55555555u);
    auto& dsc = engine->decode_scratch;
    const ds41::TokenRace race{row.seed, static_cast<uint64_t>(row.position), 1.0 / static_cast<double>(row.temperature)};
    std::vector<ds41::RankedToken> kept;
    for (size_t k = 0; k < std::size(ds41::grammar::kRedrawTestFilters); ++k) {
        const auto& f = ds41::grammar::kRedrawTestFilters[k];
        for (const uint32_t* allowed : {half.data(), static_cast<const uint32_t*>(nullptr)}) {
            int settled = 0;
            const auto full  = ds41::draw_filtered(logits, ds41::kVocabSize, allowed, race, f, drawn, kept);
            const auto quick = ds41::draw_filtered_short(logits, ds41::kVocabSize, allowed, race, f, drawn, kept, settled);
            if (quick.token != full.token || quick.bad != full.bad || std::memcmp(&quick.score, &full.score, sizeof(double)) != 0) {
                std::fprintf(stderr, "[ds41_engine] FATAL redraw test: slot=%d pos=%d T=%g top_p %g top_k %d min_p %g%s: token %d score %.17g, with the short list %d %.17g\n",
                             row.slot, row.position, row.temperature, static_cast<double>(f.top_p), f.top_k, static_cast<double>(f.min_p),
                             allowed ? ", half of the tokens" : "", full.token, full.score, quick.token, quick.score);
                return false;
            }
            if (!allowed) dsc.test_short[k] += static_cast<uint64_t>(settled);
        }
    }
    ++dsc.test_filtered;
    return true;
}

// DS41_REDRAW_TEST=1: every row of the pass, drawn again with a mask that allows all tokens, gives the same token and score. So
// does the CPU with the gathered logits. Its logarithm may differ in the last bits of the score.
inline bool redraw_test_locked(ds41_engine_t* engine) {
    constexpr int kRows = ds41::grammar::kMaxMaskedRows;
    static const auto all = [] {
        std::array<uint32_t, size_t{kRows} * ds41::grammar::vocab_words(ds41::kVocabSize)> mask;
        mask.fill(~0u);
        return mask;
    }();
    auto& dsc = engine->decode_scratch;
    for (size_t off = 0; off < dsc.test_rows.size(); off += kRows) {
        const int n = static_cast<int>(std::min<size_t>(kRows, dsc.test_rows.size() - off));
        ds41::runtime::TokenSampleOutput got[kRows];
        bool fault_witness[kRows]{};
        if (!draw_masked_locked(engine, dsc.test_rows.data() + off, n, all.data(), got, fault_witness)) return false;
        const float* logits = gather_logits_locked(engine, dsc.test_rows.data() + off, n);
        if (!logits) return false;
        for (int i = 0; i < n; ++i) {
            const auto* pass = dsc.test_want[off + static_cast<size_t>(i)];
            const auto* want = pass ? pass : &got[i];
            const auto& row = dsc.test_rows[off + static_cast<size_t>(i)];
            const auto cpu = ds41::grammar::sample_masked_token_exact(
                logits + static_cast<size_t>(i) * ds41::kVocabSize, ds41::kVocabSize, static_cast<uint64_t>(row.position),
                ds41::SampleParams{row.seed, row.temperature, 1.0f, 0}, nullptr, ds41::grammar::vocab_words(ds41::kVocabSize));
            // Only a pass without samples has the verifier's row check. Zero hidden rows and
            // KV faults give finite logits, so the CPU alone cannot confirm them.
            if (got[i].faulted() && (pass ? pass->faulted() : cpu.faulted || fault_witness[i])) continue;
            if (cpu.faulted || !cpu.has_valid || !std::isfinite(cpu.score) || cpu.token_id != want->token_id ||
                !(std::fabs(cpu.score - want->best_score) <= 1e-12 * std::max(1.0, std::fabs(cpu.score)))) {
                std::fprintf(stderr, "[ds41_engine] FATAL redraw test: slot=%d pos=%d row=%d T=%g: token %d score %.17g, on the CPU %d %.17g\n",
                             row.slot, row.position, row.batch_row, row.temperature, want->token_id, want->best_score, cpu.token_id, cpu.score);
                return false;
            }
            if (want->token_id != got[i].token_id || std::memcmp(&want->best_score, &got[i].best_score, sizeof(double)) != 0) {
                std::fprintf(stderr, "[ds41_engine] FATAL redraw test: slot=%d pos=%d row=%d T=%g: token %d score %.17g, drawn again %d %.17g\n",
                             row.slot, row.position, row.batch_row, row.temperature, want->token_id, want->best_score, got[i].token_id, got[i].best_score);
                return false;
            }
            if (row.temperature > 0.0f && !filter_test_locked(engine, logits + static_cast<size_t>(i) * ds41::kVocabSize, row,
                                                              {want->token_id, want->best_score, false})) return false;
            if (row.temperature > 0.0f && !list_test_locked(engine, logits + static_cast<size_t>(i) * ds41::kVocabSize, row,
                                                            {want->token_id, want->best_score, false})) return false;
            if (++(pass ? dsc.test_equal : dsc.test_apart) % 1000u == 0u) log_redraw_test(engine);
        }
    }
    dsc.test_rows.clear();
    dsc.test_want.clear();
    return true;
}

// Makes the sampled tokens of the paths final. A token that a grammar refuses gives way to the masked draw of the same row, and
// a request with top_p, top_k or min_p gets the winner among the tokens these leave. Without such a request this does nothing.
// Must be the last collective of the pass: the workers draw when the command reaches them, after everything else that belongs
// to the pass.
inline bool check_tokens_locked(ds41_engine_t* engine) {
    if (engine->redraw_test && !redraw_test_locked(engine)) return false;
    constexpr uint32_t words = ds41::grammar::vocab_words(ds41::kVocabSize);
    const auto t0 = std::chrono::steady_clock::now();
    auto& dsc     = engine->decode_scratch;
    dsc.redrawn   = 0;
    const bool ok = dsc.grammar_redraw.run(dsc.grammar_paths, words, [&](
            const ds41::grammar::MaskedRow* rows, int n, const uint32_t* masks, ds41::runtime::TokenSampleOutput* out) {
        return draw_masked_locked(engine, rows, n, masks, out);
    }, &dsc.redrawn) && dsc.filter_redraw.run(dsc.filter_paths, ds41::kVocabSize, [&](const ds41::grammar::MaskedRow* rows, int n) {
        return gather_logits_locked(engine, rows, n);
    }, [&](const ds41::grammar::MaskedRow& row) { return engine->tp4_runtime.token_lists(row.batch_row); }, &dsc.redrawn);
    dsc.redraw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (const auto* paths : {&dsc.grammar_paths, &dsc.filter_paths}) for (const auto& p : *paths) {
        if (!p.failed) continue;
        auto& r = engine->reqs.at(p.request);
        r.fault = ds41::numeric_guard::Fault::kGrammar;
        std::fprintf(stderr, "[ds41_engine] grammar gave no mask rank=0 req=%llu slot=%d pos=%d: request quarantined\n",
                     static_cast<unsigned long long>(p.request), r.slot_id, r.next_pos);
    }
    return ok;
}

inline ds41::spec_trace::Redraw last_redraw(const ds41_engine_t* engine) { // of the last check_tokens_locked(), for DS41_SPEC_TRACE
    const auto& dsc = engine->decode_scratch;
    return {dsc.redrawn, dsc.redraw_ms, dsc.filter_redraw.cpu_ms, dsc.filter_redraw.settled, dsc.filter_redraw.from_pass};
}

inline void clear_checked_paths(ds41_engine_t* engine) {
    engine->decode_scratch.grammar_paths.clear();
    engine->decode_scratch.filter_paths.clear();
}

// `rows`: the samples of `r`, the first one in row `batch_row` of the pass (-1: the last token of the slot) at `position`.
inline void add_checked_path(ds41_engine_t* engine, uint64_t id, const ActiveReq& r, uint64_t seed, int32_t batch_row, int32_t position,
                             ds41::runtime::TokenSampleOutput* rows, int32_t num_rows, const int32_t* drafts) {
    auto& dsc = engine->decode_scratch;
    for (int32_t j = 0; engine->redraw_test && j < num_rows; ++j) {
        dsc.test_rows.push_back({seed, batch_row < 0 ? -1 : batch_row + j, r.slot_id, position + j, r.params.temperature});
        dsc.test_want.push_back(rows ? rows + j : nullptr);
    }
    if (!r.checks_tokens() || r.faulted()) return;
    auto& p    = (r.filter.on() ? dsc.filter_paths : dsc.grammar_paths).emplace_back();
    p.request  = id;
    p.grammar  = r.grammar.at(r.generated);
    p.filter   = &r.filter;
    p.rows     = rows;
    p.drafts   = drafts;
    p.num_rows = num_rows;
    p.first    = {seed, batch_row, r.slot_id, position, r.params.temperature};
}

// After check_tokens_locked() has settled the primary chain of a single-slot step,
// settles the winning fork branch (if any) for a filtered, non-grammar request.
// Strictly 0-ULP / TVD=0: never modifies non-winning branches or rows past max_tokens/EOS,
// and does nothing when !r0.filter.on() or r0.grammar.checks(r0.generated).
inline bool check_winning_fork_locked(
    ds41_engine_t* engine,
    uint64_t req_id,
    int32_t base_pos,
    int32_t primary_batch_offset,
    int32_t primary_k_slot,
    int32_t slot_live,
    uint64_t eff_seed,
    const int32_t* v_tokens,
    size_t v_tokens_size,
    int32_t fork_active_count,
    const int32_t* fork_slots,
    const int32_t* fork_depths,
    const int32_t* fork_alt_toks,
    const int32_t* fork_lens,
    const int32_t* fork_sib_batch_rows,
    ds41::runtime::TokenSampleOutput* sampled,
    size_t sampled_size,
    bool* out_fork_checked = nullptr
) {
    if (out_fork_checked) *out_fork_checked = false;
    if (!engine || fork_active_count <= 0 || !v_tokens || !sampled ||
        !fork_slots || !fork_depths || !fork_alt_toks || !fork_lens || !fork_sib_batch_rows) {
        return true;
    }
    const auto& r0 = engine->reqs.at(req_id);
    if (!r0.filter.on() || r0.grammar.checks(r0.generated) || r0.faulted()) return true;

    const int32_t token_budget = r0.params.max_tokens - r0.generated;
    if (token_budget <= 1 || primary_k_slot <= 0 || slot_live <= 0 || primary_batch_offset < 0) return true;

    // Walk already-settled primary rows to find exact primary acceptance depth `a`.
    // Matches the primary walk in step_tp4 verbatim (including cold_shield live prefix).
    // Note: slot_live bounds primary rows only; fork rows are never cut by cold_shield.
    const int32_t k_check = std::min<int32_t>(primary_k_slot, slot_live);
    int32_t a = 0;
    while (a < k_check) {
        const size_t row_idx = static_cast<size_t>(primary_batch_offset + a);
        const size_t draft_idx = static_cast<size_t>(primary_batch_offset + 1 + a);
        if (row_idx >= sampled_size || draft_idx >= v_tokens_size || sampled[row_idx].faulted()) return true;
        const int32_t y_a = sampled[row_idx].token_id;
        if (!r0.ignore_eos && y_a == ds41::kEosTokenId) return true; // stopped on EOS before any fork
        if (a + 1 >= token_budget) return true; // no token budget left for any fork behind row `a`
        const int32_t d_a = v_tokens[draft_idx];
        if (y_a != d_a) break;
        ++a;
    }
    // If all checked primary drafts matched (no rejection at a < k_check), no fork can hit.
    if (a >= k_check) return true;

    const int32_t y_rej = sampled[static_cast<size_t>(primary_batch_offset + a)].token_id;
    const int32_t fork_budget = token_budget - (a + 1);
    if (fork_budget <= 0) return true;

    // Find the unique fork branch matching (a, y_rej).
    int32_t win_fi = -1;
    for (int32_t fi = 0; fi < fork_active_count; ++fi) {
        if (fork_depths[fi] == a && fork_alt_toks[fi] == y_rej) {
            win_fi = fi;
            break;
        }
    }
    if (win_fi < 0) return true;

    // If grammar has free leading tokens (first_checked > generated) and its room already ends
    // at or before `a + 1` (without last_token ending the hooks early on prim_toks[0..a]),
    // AcceptedStep::cut() will discard the entire fork, so no fork row needs settlement.
    // When g_room > a + 1, do NOT cap fork_budget by g_room because a fork token before
    // first_checked could equal last_token and lift the cut for subsequent continuation rows.
    if (r0.grammar.active()) {
        constexpr int32_t kStackToks = 32;
        int32_t stack_toks[kStackToks];
        std::vector<int32_t> heap_toks;
        int32_t* prim_toks = stack_toks;
        if (a + 1 > kStackToks) {
            heap_toks.resize(static_cast<size_t>(a + 1));
            prim_toks = heap_toks.data();
        }
        for (int32_t j = 0; j <= a; ++j) {
            prim_toks[j] = sampled[static_cast<size_t>(primary_batch_offset + j)].token_id;
        }
        const int32_t g_room = r0.grammar.room(r0.generated, prim_toks, a + 1);
        if (g_room <= a + 1) return true;
    }

    const int32_t flen = (win_fi == 0 && fork_lens[0] >= 1) ? fork_lens[0] : 1;
    const int32_t sib_row = fork_sib_batch_rows[win_fi];
    if (sib_row < 0 ||
        static_cast<size_t>(sib_row + flen) > sampled_size ||
        static_cast<size_t>(sib_row + flen) > v_tokens_size) {
        return true;
    }
    const int32_t num_fork_rows = std::min<int32_t>(flen, fork_budget);
    if (num_fork_rows <= 0) return true;

    clear_checked_paths(engine);
    auto& p    = engine->decode_scratch.filter_paths.emplace_back();
    p.request  = req_id;
    p.grammar  = nullptr; // guarded by !r0.grammar.checks(r0.generated) above
    p.filter   = &r0.filter;
    p.rows     = sampled + sib_row;
    p.drafts   = (num_fork_rows > 1) ? (v_tokens + sib_row + 1) : nullptr;
    p.num_rows = num_fork_rows;
    p.first    = {eff_seed, sib_row, fork_slots[win_fi], base_pos + a + 1, r0.params.temperature};

    if (!check_tokens_locked(engine)) return false;
    if (out_fork_checked) *out_fork_checked = true;
    return true;
}

// The token behind a prompt.
inline bool check_first_token_locked(ds41_engine_t* engine, uint64_t id, const ActiveReq& r,
                                      ds41::runtime::TokenSampleOutput& row) {
    clear_checked_paths(engine);
    add_checked_path(engine, id, r, r.params.seed, /*batch_row=*/-1, static_cast<int32_t>(r.prompt.size()) - 1, &row, 1, nullptr);
    const int32_t drawn = row.token_id;
    if (!check_tokens_locked(engine)) return false;
    const auto& dsc = engine->decode_scratch;
    const bool lost = r.faulted() || row.faulted();
    if (r.checks_tokens()) engine->spec_trace.first_token(id, drawn, lost ? -1 : row.token_id, dsc.redrawn, dsc.redraw_ms);
    return true;
}

// Advances a request's committed grammar state on one emitted token (including EOS so unarmed
// reasoning or incomplete JSON cannot finish cleanly via EOS, while valid top-level numbers can).
// Sets `out_complete = true` if the JSON document reached completion, or quarantines `r` on violation.
inline bool advance_req_grammar_locked(
    ActiveReq& r,
    uint64_t id,
    int32_t tok,
    bool& out_complete
) {
    out_complete = false;
    if (!r.grammar.active()) return true;
    const int32_t rc = r.grammar.commit(tok);
    if (rc == ds41::grammar::kAdvanceContinue) {
        return true;
    }
    if (rc == ds41::grammar::kAdvanceComplete) {
        out_complete = true;
        return true;
    }
    r.fault = ds41::numeric_guard::Fault::kGrammar;
    std::fprintf(stderr, "[ds41_engine] grammar dead-end rank=0 req=%llu slot=%d pos=%d tok=%d rc=%d: request quarantined\n",
                 static_cast<unsigned long long>(id), r.slot_id, r.next_pos, tok, rc);
    return false;
}

// Commits the token that ends a prompt (cold, batched or exact prefix hit) and reports it.
// `shared_predictor_primed`: the shared predictor (BINV=0) learned the prompt when the slot was shared or adopted.
// DS41_FIRST_TOKEN_FIRST: the token leaves at once, and the request's own draft state learns the
// prompt in learn_first_tokens_locked (include/ds41_first_token.hpp). May erase `r`.
inline bool has_pending_prefill_locked(const ds41_engine_t* engine) noexcept {
    if (!engine) return false;
    for (const auto& kv : engine->reqs) {
        const auto& rq = kv.second;
        if (!rq.cancelled && !rq.faulted() && rq.prefill_done < static_cast<int32_t>(rq.prompt.size())) {
            return true;
        }
    }
    return false;
}

inline void post_commit_edit_copy_catchup_locked(ds41_engine_t* engine, ActiveReq& r, bool defer_prompt_work = false) noexcept {
    if (!engine || !r.edit_copy || r.grammar.checks(r.generated)) return;
    if (!ds41::c1::is_pld_sampler_eligible(
            engine->batch_invariant_exact, engine->spec_verify_policy,
            engine->c1_adapt_cfg.pld_stochastic,
            r.params.temperature, r.params.top_p, r.params.top_k)) {
        return;
    }
    const int n_reqs = static_cast<int>(engine->reqs.size());
    const bool explicit_multi =
        engine->edit_copy_cfg.several(n_reqs) &&
        (engine->edit_copy_cfg.long_enabled() ||
         (engine->plan_before_draft_enabled && engine->profiled_budget_cfg.cost.allow_wide_rows));
    const bool ordinary_multi =
        engine->edit_copy_cfg.max_k >= ds41::edit_copy::kMinCopyK &&
        n_reqs >= 2;
    if (explicit_multi) {
        if (defer_prompt_work && ds41::edit_copy::has_pending_prompt(r.edit_copy)) return;
        ds41::edit_copy::catch_up_bounded(r.edit_copy, ds41::edit_copy::kChatsLearnMost);
    } else if (ordinary_multi) {
        if (defer_prompt_work) {
            size_t zero_prompt_budget = 0u;
            ds41::edit_copy::catch_up_budgeted(
                r.edit_copy,
                zero_prompt_budget,
                ds41::edit_copy::kChatsLearnMost,
                ds41::edit_copy::Config::kOrdinaryPreviewMaxPromptToks);
        } else {
            ds41::edit_copy::catch_up_budgeted(
                r.edit_copy,
                engine->step_edit_copy_prompt_budget,
                ds41::edit_copy::kChatsLearnMost,
                ds41::edit_copy::Config::kOrdinaryPreviewMaxPromptToks);
        }
    }
}

inline ds41_status_t emit_first_token_locked(
    ds41_engine_t* engine, uint64_t id, ActiveReq& r, int32_t tok, bool grammar_done, bool shared_predictor_primed,
    std::vector<ds41_step_token_t>& produced, std::vector<uint64_t>& finished_ids
) {
    r.last_token = tok;
    r.generated++;
    if (!engine->use_tp4_runtime) {
        r.kv.append_token(tok, static_cast<uint64_t>(tok) * 11400714819323198485ULL);
    }
    engine->metrics.emitted_tokens_total += 1;

    const bool hit_eos = !r.ignore_eos && (tok == ds41::kEosTokenId);
    const bool done = (r.generated >= r.params.max_tokens) || hit_eos || grammar_done;
    const uint8_t reason = done ? ((hit_eos || grammar_done) ? 1u : 2u) : 0u;
    produced.push_back({id, tok, static_cast<uint8_t>(done ? 1 : 0), reason, 0, 0});
    if (!engine->first_token_first) {
        r.learn_first_token(tok);
        if (!done) post_commit_edit_copy_catchup_locked(engine, r);
    } else if (!done) { // otherwise its draft state dies with it, unread
        publish_early_locked(engine, produced);
        r.unlearned_first_token = tok;
    }
    // Other requests read the shared predictor too, so it learns here, in the order of the commits.
    if (!r.spec_state.local_tage_ras && engine->tage_ras) {
        if (!shared_predictor_primed) {
            engine->tage_ras->reset_slot(r.slot_id);
            engine->tage_ras->on_tokens_committed(r.slot_id, r.prompt.data(), r.prompt.size());
        }
        engine->tage_ras->on_tokens_committed(r.slot_id, &tok, 1u);
    }

    if (done) {
        if (engine->end_early_enabled) {
            if (finish_request_tp4_locked(engine, id) != DS41_OK) return DS41_ERR_INTERNAL;
            refresh_slot_metrics_locked(engine);
        } else {
            finished_ids.push_back(id);
        }
    }
    return DS41_OK;
}

// Runs in every step after its prefills and before its decode pass. A request never decodes in the
// step that samples its first token, so its draft state is complete before anything reads it.
inline void learn_first_tokens_locked(ds41_engine_t* engine, const std::vector<uint64_t>& req_ids) {
    // When more prefills are still queued in a multi-wave burst (e.g. C=64 TTFT), defer EditCopy
    // prompt indexing so pending prefill waves are never delayed behind CPU prompt indexing.
    const bool prefills_pending = has_pending_prefill_locked(engine);
    for (uint64_t id : req_ids) {
        const auto it = engine->reqs.find(id);
        if (it == engine->reqs.end() || it->second.unlearned_first_token < 0) continue;
        it->second.learn_first_token(std::exchange(it->second.unlearned_first_token, -1));
        post_commit_edit_copy_catchup_locked(engine, it->second, prefills_pending);
    }
}

ds41_status_t step_locked_tp4(ds41_engine_t* engine, std::vector<ds41_step_token_t>& produced) {
    produced.clear();
    engine->step_edit_copy_prompt_budget = ds41::edit_copy::Config::kOrdinaryPreviewStepPromptWork;
    struct StepFailGuard {
        ds41_engine_t* eng = nullptr;
        bool ok = false;
        ~StepFailGuard() noexcept {
            if (!ok && eng) {
                if (eng->use_tp4_runtime) {
                    if (eng->tp4_runtime.has_pending_async_checkpoint()) {
                        (void)eng->tp4_runtime.cancel_pending_async_checkpoint(-1);
                    }
                }
                if (eng->slice.has_vision_roce_tx) {
                    eng->cluster.abort_after_vision_fault();
                    eng->slice.has_vision_roce_tx = false;
                    eng->slice.vision_tx_is_roce = false;
                    if (eng->use_tp4_runtime) eng->tp4_runtime.set_next_vision_inject(nullptr);
                }
            }
        }
    } step_fail_guard{engine, false};
    if (engine->reqs.empty()) {
        if (engine->cluster.has_pending_truncate() && !engine->cluster.flush_pending_truncate()) {
            return DS41_ERR_INTERNAL;
        }
        step_fail_guard.ok = true;
        return DS41_OK;
    }

    auto& dsc = engine->decode_scratch;
    auto& req_ids = dsc.req_ids;
    req_ids.clear();
    for (const auto& [id, _] : engine->reqs) req_ids.push_back(id);
    std::sort(req_ids.begin(), req_ids.end());

    auto& finished_ids = dsc.finished_ids;
    finished_ids.clear();
    std::unordered_set<uint64_t> just_prefilled;

    // Ends a request that was cancelled or has faulted: its last message, and its slot goes to the cache or is free.
    const auto reap_ended_request = [&](uint64_t id) -> ds41_status_t {
        const auto it = engine->reqs.find(id);
        if (it == engine->reqs.end()) return DS41_OK;
        if (it->second.cancelled || it->second.faulted()) {
            if (engine->cluster.has_pending_truncate() && !engine->cluster.flush_pending_truncate()) {
                return DS41_ERR_INTERNAL;
            }
            if (it->second.split_key != 0ULL) {
                // No client knows it.
            } else if (it->second.faulted()) {
                produced.push_back({id, ds41::kEosTokenId, 1, ds41::numeric_guard::kFinishReasonFault, 0,
                                    static_cast<uint8_t>(it->second.fault)});
            } else {
                produced.push_back({id, ds41::kEosTokenId, 1, 3, 0, 0});
            }
            // A numerical fault ends now, also with DS41_END_EARLY=0: until its donor has left the cache nobody may
            // reuse anything, and a request that waits for another one stays held (fault_cleanup_pending_locked).
            if (engine->end_early_enabled || has_numerical_fault(it->second)) {
                if (finish_request_tp4_locked(engine, id) != DS41_OK) return DS41_ERR_INTERNAL;
                refresh_slot_metrics_locked(engine);
            } else {
                finished_ids.push_back(id);
            }
        }
        return DS41_OK;
    };

    // 1. Emit cancelled completions first in canonical order (fail-closed flush pending trunc first!)
    auto& slice = engine->slice;
    for (uint64_t id : req_ids) {
        auto it = engine->reqs.find(id);
        if (it == engine->reqs.end()) continue;
        // DS41_PREFILL_SLICE: a suspended chunk still owns its slot. It first runs to its end below
        // (at most one chunk, as without slicing) and is reaped at the end of that step or by the next one.
        if (slice.suspended_part(id) != nullptr) continue;
        if (engine->prefix_split_enabled) {
            namespace ps = ds41::prefix_split;
            const auto self = split_party(engine, id, it->second);
            const auto awaited = [&](uint64_t serial) { return split_awaited_locked(engine, serial); };
            const auto give_up = [&](ActiveReq& internal) {
                engine->split_ledger.forget(internal.split_key);
                internal.cancelled = true;
            };
            if (ps::given_up(self, awaited)) give_up(it->second);
            const auto lead = self.leader != 0u ? engine->reqs.find(it->second.inflight_hold.leader_id) : engine->reqs.end();
            if (lead != engine->reqs.end() && ps::stays_with_leader(self, split_party(engine, lead->first, lead->second), awaited)) {
                give_up(lead->second);
                continue;
            }
        }
        if (reap_ended_request(id) != DS41_OK) return DS41_ERR_INTERNAL;
    }

    // 1b. Task D / A8: Exact full-prompt parked-slot hits skip ALL 40 layers
    //     and run final norm + LM head + Philox4x32 Gumbel-Max directly from `d_slot_last_hidden_`!
    auto apply_exact_prefix_hit_token = [&](uint64_t id, ds41::runtime::TokenSampleOutput& tok_out) -> ds41_status_t {
        auto it = engine->reqs.find(id);
        if (it == engine->reqs.end()) return DS41_OK;
        auto& r = it->second;
        just_prefilled.insert(id);
        if (!check_first_token_locked(engine, id, r, tok_out)) return DS41_ERR_INTERNAL;
        if (!check_sampled_row(r, id, tok_out)) return DS41_OK;
        if (r.split_key != 0ULL) { r.cancelled = true; return DS41_OK; } // as in complete_chunk
        const int32_t tok = tok_out.token_id;
        bool grammar_done = false;
        if (!advance_req_grammar_locked(r, id, tok, grammar_done)) return DS41_OK;
        return emit_first_token_locked(
            engine, id, r, tok, grammar_done, /*shared_predictor_primed=*/true, produced, finished_ids);
    };

    int exact_hits = 0;
    for (uint64_t id : req_ids) {
        auto it = engine->reqs.find(id);
        if (it == engine->reqs.end() || it->second.cancelled || !it->second.exact_prefix_hit_pending_sample) continue;
        ++exact_hits;
    }
    if (ds41::sync_opt::use_batch_prefix_sample(engine->batch_prefix_sample, exact_hits)) {
        std::vector<uint64_t> hit_ids;
        std::vector<int32_t> hit_slots;
        std::vector<int32_t> hit_positions;
        std::vector<ds41::SampleParams> hit_sps;
        for (uint64_t id : req_ids) {
            auto it = engine->reqs.find(id);
            if (it == engine->reqs.end()) continue;
            const auto& r = it->second;
            if (r.cancelled || !r.exact_prefix_hit_pending_sample) continue;
            hit_ids.push_back(id);
            hit_slots.push_back(r.slot_id);
            hit_positions.push_back(static_cast<int32_t>(r.prompt.size()) - 1);
            hit_sps.push_back({r.params.seed, r.params.temperature, r.params.top_p, r.params.top_k});
        }
        if (!hit_ids.empty()) {
            const int total_hits = static_cast<int>(hit_ids.size());
            std::vector<ds41::runtime::TokenSampleOutput> tok_outs(static_cast<size_t>(total_hits));
            const int max_slots = static_cast<int>(engine->slot_history.size());
            for (int off = 0; off < total_hits; ) {
                const int B = ds41::sync_opt::batch_prefix_sample_chunk_size(
                    total_hits - off, max_slots,
                    engine->tp4_runtime.logits_buf_rows(),
                    ds41::runtime::kDecodeGraphMaxM);
                if (B <= 0) return DS41_ERR_INTERNAL;
                for (int j = 0; j < B; ++j) {
                    const uint64_t hit_id = hit_ids[static_cast<size_t>(off + j)];
                    auto it = engine->reqs.find(hit_id);
                    if (it != engine->reqs.end()) mark_req_read_started(engine, hit_id, it->second);
                }
                if (engine->cluster.is_active()) {
                    if (!engine->cluster.broadcast_sample_from_hidden_batch(
                            hit_slots.data() + off, hit_positions.data() + off, hit_sps.data() + off, B)) {
                        return DS41_ERR_INTERNAL;
                    }
                }
                std::string serr;
                if (!engine->tp4_runtime.sample_from_slots_last_hidden_batch(
                        hit_slots.data() + off, hit_positions.data() + off, hit_sps.data() + off,
                        B, tok_outs.data() + off, &serr)) {
                    std::fprintf(stderr, "[ds41_engine] rank=0 exact prefix sample_from_slots_last_hidden_batch failed: %s\n",
                                 serr.c_str());
                    return DS41_ERR_INTERNAL;
                }
                engine->cluster.note_collective_sync();
                off += B;
            }
            // Pre-reserve bookkeeping containers before mutating any request state, and escalate
            // any unexpected post-commit exception to terminal fault so retries never see partial state.
            just_prefilled.reserve(just_prefilled.size() + static_cast<size_t>(total_hits));
            produced.reserve(produced.size() + static_cast<size_t>(total_hits));
            finished_ids.reserve(finished_ids.size() + static_cast<size_t>(total_hits));
            try {
                for (int i = 0; i < total_hits; ++i) {
                    engine->step_committed_mutation = true;
                    const uint64_t hit_id = hit_ids[static_cast<size_t>(i)];
                    auto it = engine->reqs.find(hit_id);
                    if (it != engine->reqs.end()) {
                        it->second.exact_prefix_hit_pending_sample = false;
                        it->second.stepped = true;
                    }
                    if (apply_exact_prefix_hit_token(hit_ids[static_cast<size_t>(i)], tok_outs[static_cast<size_t>(i)]) != DS41_OK) {
                        return DS41_ERR_INTERNAL;
                    }
                }
            } catch (...) {
                engine->fatal_faulted = true;
                engine->terminal_fault = true;
                throw;
            }
        }
    } else {
        bool any_exact_hit_committed = false;
        try {
            for (uint64_t id : req_ids) {
                auto it = engine->reqs.find(id);
                if (it == engine->reqs.end()) continue;
                auto& r = it->second;
                if (r.cancelled || !r.exact_prefix_hit_pending_sample) continue;

                const int32_t last_prompt_pos = static_cast<int32_t>(r.prompt.size()) - 1;
                const ds41::SampleParams sp{r.params.seed, r.params.temperature, r.params.top_p, r.params.top_k};
                mark_req_read_started(engine, id, r);
                if (engine->cluster.is_active()) {
                    if (!engine->cluster.broadcast_sample_from_hidden(r.slot_id, last_prompt_pos, sp)) {
                        return DS41_ERR_INTERNAL;
                    }
                }
                ds41::runtime::TokenSampleOutput tok_out{};
                std::string serr;
                if (!engine->tp4_runtime.sample_from_slot_last_hidden(r.slot_id, last_prompt_pos, &sp, &tok_out, &serr)) {
                    std::fprintf(stderr, "[ds41_engine] rank=0 exact prefix sample_from_slot_last_hidden failed: %s\n",
                                 serr.c_str());
                    return DS41_ERR_INTERNAL;
                }
                engine->cluster.note_collective_sync();
                just_prefilled.reserve(just_prefilled.size() + 1u);
                produced.reserve(produced.size() + 1u);
                finished_ids.reserve(finished_ids.size() + 1u);
                any_exact_hit_committed = true;
                engine->step_committed_mutation = true;
                r.exact_prefix_hit_pending_sample = false;
                r.stepped = true;
                if (apply_exact_prefix_hit_token(id, tok_out) != DS41_OK) return DS41_ERR_INTERNAL;
            }
        } catch (...) {
            if (any_exact_hit_committed) {
                engine->fatal_faulted = true;
                engine->terminal_fault = true;
            }
            throw;
        }
    }

    // 1c. DS41_PREFIX_INFLIGHT_SHARE: requests held for a prefix another one is prefilling. Runs
    //     before the prefill queue is built, so whoever leaves the hold is scheduled in this step.
    if (!resolve_inflight_holds_locked(engine, req_ids)) return DS41_ERR_INTERNAL;

    // 2. Interleaved chunked prefill (chunk <= max_prefill_chunk)
    //    When multiple short prefill slices are pending in the same step
    //    (`DS41_BATCH_PREFILL=1`, each slice <= 512 tokens, packed sum <= min(max_prefill_chunk, 2048)),
    //    pack them into ONE single `broadcast_forward` + `forward_tokens` call!
    //    Single-slot and >512-token long prompts stay on the exact unchanged single-slot CED path.
    //
    //    DS41_PREFILL_SLICE: while other streams decode, a long chunk is suspended between encoder
    //    layers so that their pause stays near the target. Chunk sizes and boundaries are the ones
    //    planned below in every case; only the moment at which layers run changes.
    //    The streams' reserve of committed tokens decides: prefill runs until the decode step that
    //    keeps the first stream from running dry has to start.
    namespace psl = ds41::prefill_slice;
    using SliceClock = std::chrono::steady_clock;
    auto req_is_terminal = [&](uint64_t id, const auto& req) noexcept -> bool {
        if (req.generated >= req.params.max_tokens) return true;
        if (!req.ignore_eos && req.last_token == ds41::kEosTokenId) return true;
        return std::find(finished_ids.begin(), finished_ids.end(), id) != finished_ids.end();
    };
    // DS41_TP2_NEW_CHAT. Again before each prefill group: the one before can have ended its request. The serial, because
    // request ids can come back.
    auto note_lone_request = [&]() {
        uint64_t serial = 0u;
        int live = 0;
        for (const auto& [id, req] : engine->reqs) {
            if (req.cancelled || req.faulted() || req_is_terminal(id, req)) continue;
            serial = req.admit_serial;
            ++live;
        }
        engine->tp4_runtime.tp2_set_lone_request(live == 1, live == 1 ? serial : 0u);
    };
    struct LoneRequestScope {
        ds41::runtime::Ds41Tp4Runtime& rt;
        ~LoneRequestScope() { rt.tp2_clear_lone_request(); }
    } lone_request_scope{engine->tp4_runtime};
    note_lone_request();
    const bool slice_policy = slice.cfg.enabled && engine->cluster.is_active();
    const bool slice_bookkeeping = slice_policy || slice.cfg.force_mask != 0u || slice.active();
    // DS41_DECODE_SHARE: on one rank the only reason to look at the running answers here.
    const bool share_on = slice.share.on() && slice.cfg.force_mask == 0u;
    ds41::PrefillOrder pf_order = prefill_order_of(engine);
    const bool policy_counts = (slice_bookkeeping && (slice_policy || !share_on)) ||
        (engine->paired_32k_ready && engine->tp4_runtime.paired_32k_enabled());
    auto count_decoders = [&]() {
        psl::DecoderCounts counts{};
        for (const auto& [id, r] : engine->reqs) {
            const bool prefill_done = r.prefill_done >= static_cast<int32_t>(r.prompt.size());
            psl::classify_stream(
                counts, r.cancelled, r.faulted(), prefill_done,
                just_prefilled.count(id) != 0u, req_is_terminal(id, r));
        }
        return counts;
    };
    const psl::DecoderCounts dec_counts = step_counts_answers(engine) ? count_decoders() : psl::DecoderCounts{};
    const int resident_decoders = dec_counts.live_streams;
    // Count eligible decoders whenever >256K work or ultra-long decode debt exists, even when
    // decode_share / slicing / pairing are disabled (without altering non->256K geometry gates).
    const bool has_any_ultralong =
        engine->ultralong_cadence.pending_decode_steps > 0 ||
        std::any_of(engine->reqs.begin(), engine->reqs.end(), [](const auto& kv) {
            const auto& r = kv.second;
            return !r.cancelled && !r.faulted() &&
                   ds41::ultralong::is_ultralong(static_cast<int32_t>(r.prompt.size()));
        });
    const int ul_step_eligible =
        step_counts_answers(engine) ? dec_counts.step_eligible
                                    : (has_any_ultralong ? count_decoders().step_eligible : 0);
    // Zero-flag ultra-long (>256K) decode cadence: when an unsliced >256K pass ran beside eligible
    // decoders, hold ONLY >256K prefills on this step so decoders (and <=256K chats) progress.
    const bool ul_hold_for_decode = engine->ultralong_cadence.hold_ultralong_for_decode(ul_step_eligible);
    // The most rows of a chunk beside an answer. Decoders that are counted for DS41_DECODE_SHARE only must not change the chunks,
    // and DS41_PREFIX_RESUME=1 can only reuse full ones.
    const int32_t cap_beside_answer =
        policy_counts && slice.cfg.dual_regime.enabled && resident_decoders > 0 &&
                engine->prefix_resume_level != ds41::prefix_resume::kLevelStrict
            ? psl::plan_dual_regime_prefill(slice.cfg.dual_regime, resident_decoders, engine->max_prefill_chunk, /*next_layer=*/0,
                                            engine->max_prefill_chunk, /*has_tail=*/true, slice.cfg.min_rows).chunk_cap
            : INT32_MAX;
    const bool pass_was_suspended = slice.active();
    bool slice_owner_cancelled = slice.active(); // with several prompts: all of them
    if (slice.active()) {
        for (const auto& p : slice.parts) {
            const auto owner = engine->reqs.find(p.request_id);
            if (owner == engine->reqs.end()) return DS41_ERR_INTERNAL;
            slice_owner_cancelled = slice_owner_cancelled && owner->second.cancelled;
        }
    }
    const bool has_slack = slice.slack_set;
    const auto stream_deadline = has_slack
        ? slice.deadline
        : std::max(slice.last_decode, SliceClock::now() - std::chrono::milliseconds(slice.cfg.gap_ms)) +
              std::chrono::milliseconds(slice.cfg.gap_ms);
    slice.slack_set = false;
    auto slack_ms = [&]() {
        return std::chrono::duration<double, std::milli>(stream_deadline - SliceClock::now()).count();
    };
    bool slice_ced_loaded = false;
    bool slice_ced_active = true;
    bool slice_ced_exact_trim = true;
    auto ensure_slice_ced = [&]() noexcept {
        if (slice_ced_loaded) return;
        slice_ced_active = engine->tp4_runtime.ced_prefill_enabled();
        slice_ced_exact_trim = engine->tp4_runtime.ced_exact_trim_enabled();
        slice_ced_loaded = true;
    };
    auto decoder_window = [&]() noexcept {
        ensure_slice_ced();
        return ds41::prefill_slice::decoder_window(slice_ced_active, slice_ced_exact_trim);
    };
    const int32_t pf_short_thresh = ds41::prefill_short_prompt_threshold(engine->batch_prefill_enabled);
    const int32_t pf_max_short = max_short_prompts(engine);
    auto prefill_unfinished = [](const ActiveReq& r) noexcept {
        return !r.cancelled && !r.faulted() && !r.exact_prefix_hit_pending_sample &&
               r.prefill_done < static_cast<int32_t>(r.prompt.size());
    };
    // In the prefill queue: a request held for its leader's prefix (DS41_PREFIX_INFLIGHT_SHARE) is not.
    auto prefill_waiting = [](const ActiveReq& r) noexcept { return waits_for_prefill(r); };
    const int waiting_non_ul_start = [&]() noexcept {
        int n = 0;
        for (const auto& [_, r] : engine->reqs) {
            if (prefill_waiting(r) && !ds41::ultralong::is_ultralong(static_cast<int32_t>(r.prompt.size()))) ++n;
        }
        return n;
    }();
    // Preserve layer slicing for trickle prompts (>= slice.cfg.min_rows) beside live decoders:
    // on non-NVMe TP4, keep prompts at/above min_rows in the solo sliced long queue when
    // < kBurstMinWaiting non-ultralong prompts wait.
    const bool trickle_preserve_slicing =
        !nvme_offload_active_locked(engine) && slice_policy &&
        dec_counts.step_eligible > 0 && waiting_non_ul_start < psl::kBurstMinWaiting;
    int32_t eff_pf_short_thresh = short_prompt_rows(engine);
    if (trickle_preserve_slicing) {
        eff_pf_short_thresh = std::min<int32_t>(
            eff_pf_short_thresh, std::max<int32_t>(pf_short_thresh, slice.cfg.min_rows - 1));
    }
    // Queue entry of a waiting prompt, with the rows until the nearest request held for it can resume.
    // The kernels of an image chunk depend on its borders, so a prompt with images keeps full chunks.
    auto chunks_of = [&](const ActiveReq& r) noexcept -> ds41::ChunkRule {
        return r.has_vision ? ds41::ChunkRule{} : text_chunks(engine);
    };
    auto prefill_queue_item = [&](uint64_t id, const ActiveReq& r) -> ds41::PrefillQueueItem {
        const int32_t total = static_cast<int32_t>(r.prompt.size());
        const int32_t rem = total - r.prefill_done;
        ds41::PrefillQueueItem item{id, rem, total, r.prefill_wait_turns, 0, r.admit_serial,
                                    chunks_of(r)};
        // Opt-in short-remaining tail packing (`DS41_PREFILL_BATCH_CAP > 0`):
        // Default (`prefill_batch_cap == 0`) keeps every continuation/tail on the legacy solo path
        // (zero provenance or kernel change). Even when opt-in is enabled, keep tails whose context
        // reaches the compressed indexer (`total > 2 * kIndexTopK` = 1,024) on solo or
        // `DS41_FOLLOWUP_SHARED`, so solo indexer parity and prompt-end provenance stay bit-exact.
        item.short_tail_ok = (engine->prefill_batch_cap > 0 &&
                              r.prefill_done > 0 &&
                              total <= 2 * ds41::kIndexTopK &&
                              r.resume_first_chunk == 0 && !r.micro_cont &&
                              !r.has_vision && r.images.empty() && r.split_key == 0ULL &&
                              rem > 0 && rem <= eff_pf_short_thresh);
        if (engine->prefix_inflight_share_enabled || engine->prefix_split_enabled) {
            for (const auto& [_, held] : engine->reqs) {
                const auto& h = held.inflight_hold;
                if (!h.active() || h.leader_id != id || h.leader_serial != r.admit_serial || !prefill_unfinished(held)) continue;
                if (h.split) {
                    ds41::prefix_split::take_place(item, static_cast<int32_t>(held.prompt.size()) - r.prefill_done,
                                                   held.prefill_wait_turns, held.admit_serial);
                    continue;
                }
                const int32_t left = h.rows_left(r.prefill_done);
                if (item.unblock_tokens == 0 || left < item.unblock_tokens) item.unblock_tokens = left;
            }
        }
        item.can_pack_long = (r.prefill_done == 0 &&
                              rem == total &&
                              item.unblock_tokens == 0 &&
                              item.chunks.even_rows == 0 && item.chunks.long_rows == 0 &&
                              r.resume_first_chunk == 0 && !r.resume_force_class && !r.micro_cont &&
                              !r.has_vision && r.images.empty() && r.split_key == 0ULL);
        return item;
    };
    // The long prefill chunk that would run next: the suspended one, else the planner's choice
    // (round-robin: the longest waiting prompt's), excluding >256K prompts while held for decode.
    // rows = 0 when none is waiting, or when a short prompt goes first.
    auto next_chunk = [&]() -> psl::Chunk {
        if (slice.active()) {
            ensure_slice_ced();
            return {slice.rows(), slice.positions[0] == 0, slice.final_parts() > 0, slice.next_rows,
                    slice_ced_active, slice_ced_exact_trim};
        }
        if (pf_order.srtf) {
            std::vector<ds41::PrefillQueueItem> q;
            for (const auto& [id, r] : engine->reqs) {
                if (!prefill_waiting(r)) continue;
                if (ul_hold_for_decode && ds41::ultralong::is_ultralong(static_cast<int32_t>(r.prompt.size()))) continue;
                q.push_back(prefill_queue_item(id, r));
            }
            ds41::PrefillFairness fairness = engine->prefill_fairness; // a look ahead, not a turn
            const auto plan = ds41::plan_interleaved_prefill(
                q, engine->max_prefill_chunk, eff_pf_short_thresh, pf_max_short, &fairness, pf_order);
            if (plan.empty() || plan[0].is_short) return {};
            ensure_slice_ced();
            const auto& r = engine->reqs.at(plan[0].request_id);
            const int left = static_cast<int>(r.prompt.size()) - r.prefill_done;
            const int rows = r.resume_first_chunk > 0 ? std::min(plan[0].chunk_tokens, r.resume_first_chunk)
                                                      : plan[0].chunk_tokens;
            return {rows, r.prefill_done == 0, rows == left, left - rows, slice_ced_active, slice_ced_exact_trim};
        }
        int longest = 0;
        bool first = false;
        for (const auto& [id, r] : engine->reqs) {
            const int left = static_cast<int>(r.prompt.size()) - r.prefill_done;
            if (r.cancelled || r.faulted() || r.exact_prefix_hit_pending_sample || left <= 0) continue;
            if (r.inflight_hold.active()) continue; // not in the prefill queue
            if (ul_hold_for_decode && ds41::ultralong::is_ultralong(static_cast<int32_t>(r.prompt.size()))) continue;
            if (static_cast<int>(r.prompt.size()) < slice.cfg.min_rows) return {};
            if (left > longest) { longest = left; first = r.prefill_done == 0; }
        }
        if (longest <= 0) return {};
        ensure_slice_ced();
        const int rows = std::min(longest, engine->max_prefill_chunk);
        return {rows, first, rows == longest, longest - rows, slice_ced_active, slice_ced_exact_trim};
    };
    auto prompt_ms = [&](uint64_t id) {
        return slice.prompt_id == id
            ? std::chrono::duration<double, std::milli>(SliceClock::now() - slice.prompt_t0).count() : 0.0;
    };
    auto next_chunk_is_ultralong = [&]() -> bool {
        if (slice.active()) {
            return std::any_of(slice.parts.begin(), slice.parts.end(), [](const auto& p) noexcept {
                return ds41::ultralong::is_ultralong(static_cast<int32_t>(p.prompt_total_len));
            });
        }
        std::vector<ds41::PrefillQueueItem> q;
        for (const auto& [id, r] : engine->reqs) {
            if (!prefill_waiting(r)) continue;
            if (ul_hold_for_decode && ds41::ultralong::is_ultralong(static_cast<int32_t>(r.prompt.size()))) continue;
            q.push_back(prefill_queue_item(id, r));
        }
        if (q.empty()) return false;
        ds41::PrefillFairness fairness = engine->prefill_fairness;
        const auto plan = ds41::plan_interleaved_prefill(
            q, engine->max_prefill_chunk, eff_pf_short_thresh, pf_max_short, &fairness, pf_order);
        if (plan.empty() || plan[0].is_short) return false;
        return ds41::ultralong::is_ultralong(static_cast<int32_t>(engine->reqs.at(plan[0].request_id).prompt.size()));
    };
    // DS41_DECODE_SHARE: the answers first get the time that the last prefill owes them.
    const bool share_hold = share_on && slice.share.hold(dec_counts.step_eligible);
    bool hold_prefill = share_hold; // this step only decodes
    if (!share_hold && slice_policy && slice.cfg.force_mask == 0u && dec_counts.step_eligible > 0 && !slice_owner_cancelled) {
        const psl::Chunk k = next_chunk();
        const int layer = slice.active() ? std::min(slice.layer, psl::kMaxCutLayer) : 0;
        const uint64_t slice_id = slice.active() ? slice.parts[0].request_id : 0u;
        const bool grace = !next_chunk_is_ultralong() && psl::in_grace(
            slice.cfg, slice.cost, slice.active() ? slice.grace : psl::GraceHold{}, slice_id, layer, k,
            slice.active() ? prompt_ms(slice_id) : 0.0);
        hold_prefill = k.rows >= slice.cfg.min_rows && !grace &&
            psl::hold_for_decode(slice.cfg, slice.cost, layer, k, slack_ms(), slice.held, has_slack);
    }
    // DS41_VISION_ASYNC: a step runs an image slice or prefill, never both; while both wait they take turns. A
    // cancelled prompt first finishes its suspended chunk, which frees its slot.
    bool vision_step = false;
    if (engine->vision_async_enabled) {
        const bool prefill_waits = slice.active() ||
            std::any_of(engine->reqs.begin(), engine->reqs.end(), [&](const auto& kv) { return prefill_waiting(kv.second); });
        vision_step = !share_hold && !slice_owner_cancelled && engine->vision_turn.vision_next(engine->vision_jobs.waits(), prefill_waits);
        if (vision_step) engine->vision_turn.note_vision();
        else if (prefill_waits && !hold_prefill) engine->vision_turn.note_prefill();
    }
    const auto prefill_t0 = SliceClock::now();
    if (vision_step) {
        hold_prefill = true; // and slice.held stays: this is not one of the decode-only steps it counts
        pf_order.no_turn = true;
        // First tokens of exact prefix hits must not wait for the slice.
        publish_early_locked(engine, produced);
        // Rank 0 only: the workers wait for the next command, as between any two steps.
        if (!run_vision_quantum_locked(engine)) return DS41_ERR_INTERNAL;
    } else {
        ds41::note_prefill_hold(hold_prefill, slice.active(), slice.held, pf_order);
    }
    std::vector<ds41::PrefillQueueItem> pf_q;
    for (uint64_t id : req_ids) {
        if (hold_prefill || slice.active()) break;
        auto it = engine->reqs.find(id);
        if (it == engine->reqs.end()) continue;
        auto& r = it->second;
        if (prefill_waiting(r)) {
            if (ul_hold_for_decode && ds41::ultralong::is_ultralong(static_cast<int32_t>(r.prompt.size()))) {
                continue;
            }
            pf_q.push_back(prefill_queue_item(id, r));
            r.prefill_wait_turns = ds41::ultralong::saturating_add_u32(r.prefill_wait_turns, 1u);
        }
    }
    // Stage B W3: Packed Multi-Request Short Prefill (`B = 2..8`, total <= 4096 tokens -> 1 MoE sweep!).
    // Credits: NVIDIA/Flare (`packed-prefill-design.md`, PR #153) & Robert Hattala (`TF_DS_PACK_PREFILL`).
    const ds41::packed_prefill::PackedShortPrefillPlanner tp2_packed_planner(slice.cfg.packed_short);
    const bool tp2_packed_short_active = packed_short_prefill(engine);
    const bool tp4_burst_policy =
        ds41::tp::tp_feature_policy(static_cast<int>(engine->cfg.world_size)).default_packed_short;
    const bool tp4_packed_active = tp4_burst_policy && tp2_packed_short_active;
    const bool burst_drain_enabled = !share_on && tp4_packed_active;
    const int waiting_non_ul_q = static_cast<int>(std::count_if(
        pf_q.begin(), pf_q.end(),
        [](const ds41::PrefillQueueItem& it) noexcept { return !ds41::ultralong::is_ultralong(it.total_tokens); }));
    const int eff_pf_batch_cap =
        ds41::decode_share::batch_rows(short_batch_rows(engine), resident_decoders > 0 && passes_beside_answers(engine));
    const int binv_batch_cap = (engine->use_tp4_runtime && tp4_burst_policy)
        ? std::min(eff_pf_batch_cap, engine->tp4_runtime.prefill_batch_max_tokens())
        : ((engine->prefill_batch_cap > 0) ? eff_pf_batch_cap : ds41::kPrefillBatchMaxRows);
    // Multi-slot cold long packing requires `engine->followup_shared` so prompts > 512 tokens always
    // use the per-slot exact indexer path (`compute_lctx_slot_runs`), bounded to `prefill_batch_cap::kMaxRows`
    // (8,192 on TP4 when packed bursts are active), and disabled during `< 4`-waiting trickle arrivals
    // beside live decoders to preserve layer slicing.
    const int32_t long_pack_cap =
        (engine->batch_prefill_enabled && engine->followup_shared && tp4_packed_active && !trickle_preserve_slicing)
            ? std::min({eff_pf_batch_cap, binv_batch_cap, ds41::prefill_batch_cap::kMaxRows})
            : 0;
    auto pf_plan = ds41::plan_interleaved_prefill(
        pf_q, engine->max_prefill_chunk, eff_pf_short_thresh, pf_max_short, &engine->prefill_fairness,
        pf_order, long_pack_cap);
    const int followup_decoders = engine->followup_shared
        ? (step_counts_answers(engine) ? resident_decoders : count_decoders().live_streams)
        : 0;
    const int followup_hw_cap = [&]() noexcept {
        int cap = engine->max_prefill_chunk;
        if (engine->prefill_batch_cap > 0) cap = std::min(cap, engine->prefill_batch_cap);
        if (engine->use_tp4_runtime) {
            cap = std::min(cap, engine->tp4_runtime.prefill_batch_max_tokens());
            if (engine->tp4_runtime.has_dspark() && engine->tp4_runtime.batch_tap_capacity() > 0) {
                cap = std::min(cap, engine->tp4_runtime.batch_tap_capacity());
            }
        }
        return std::max(1, cap);
    }();
    const bool followup_burst_active =
        engine->followup_shared && burst_drain_enabled &&
        waiting_non_ul_q >= psl::kBurstMinWaiting;
    const bool followup_high_slack = engine->followup_shared &&
        (followup_burst_active ||
         ds41::followup_pass::has_high_prefill_slack(
             static_cast<int>(engine->cfg.world_size),
             has_slack,
             psl::prefill_budget_ms(slice.cost, slack_ms())));
    const int followup_beside_cap = std::min(
        ds41::decode_share::batch_rows(followup_hw_cap, passes_beside_answers(engine)),
        ds41::followup_pass::effective_max_rows(
            engine->followup_max_rows, static_cast<int>(engine->cfg.world_size),
            /*has_active_decoders=*/true, /*high_prefill_slack=*/false));
    const int followup_cap = std::min(
        ds41::decode_share::batch_rows(followup_hw_cap, resident_decoders > 0 && passes_beside_answers(engine)),
        ds41::followup_pass::effective_max_rows(
            engine->followup_max_rows, static_cast<int>(engine->cfg.world_size),
            followup_decoders > 0, followup_high_slack));
    const auto followup_rows = [&](uint64_t id) { return followup_rows_to_share(engine->reqs.at(id)); };
    const auto same_glp = [&](uint64_t a, uint64_t b) { return engine->reqs.at(a).glp_active == engine->reqs.at(b).glp_active; };
    if (engine->followup_shared && !pf_plan.empty()) {
        const uint64_t leader = pf_plan[0].request_id;
        ds41::followup_pass::add_chats(
            pf_plan, pf_q, engine->max_prefill_chunk, eff_pf_short_thresh, engine->prefill_fairness, pf_order, followup_cap,
            [&](uint64_t id) { return same_glp(leader, id) ? followup_rows(id) : 0; });
    }
    // Dual-model GLP isolation: never pack stock (glp=0) and steered (glp=1) prefill slices into one batch.
    std::vector<uint8_t> pf_glp_class;
    ds41::dual_glp::partition_prefill_plan_by_glp(
        pf_plan,
        [&](uint64_t req_id) noexcept { return engine->reqs.at(req_id).glp_active; },
        pf_glp_class);
    const int eff_pf_slice_cap = tp2_packed_short_active
        ? std::max<int>(tp2_packed_planner.effective_slice_cap(512), long_pack_cap)
        : 512;
    bool any_vl_prefill = false;
    if (engine->vision_enabled) {
        for (const auto& sl : pf_plan) {
            const auto& r = engine->reqs.at(sl.request_id);
            if (r.has_vision && !r.vis_positions.empty()) {
                any_vl_prefill = true;
                break;
            }
        }
    }
    // A micro-continuation or forced-class lead-in chunk needs the single-slot path: forced kernels and provenance.
    // DS41_FOLLOWUP_SHARED joins eligible micro-continuations below.
    std::vector<uint8_t> pf_solo;
    if (engine->prefix_micro_cont_enabled) {
        for (const auto& sl : pf_plan) {
            const auto& q = engine->reqs.at(sl.request_id);
            pf_solo.push_back(q.micro_cont || q.resume_force_class || q.split_key != 0ULL ? uint8_t{1} : uint8_t{0});
        }
    }
    auto pf_groups = group_prefill_slices(
        pf_plan, engine->max_prefill_chunk, engine->batch_prefill_enabled && !any_vl_prefill,
        /*max_batch_tokens=*/eff_pf_batch_cap, /*max_slice_tokens=*/eff_pf_slice_cap,
        &pf_solo, engine->batch_invariant_exact, &pf_glp_class, binv_batch_cap);
    if (engine->followup_shared) {
        ds41::followup_pass::join_groups(pf_groups, pf_plan, followup_cap, followup_rows, same_glp);
    }

    if (!pf_groups.empty() && engine->cluster.has_pending_truncate()) {
        if (!engine->cluster.flush_pending_truncate()) return DS41_ERR_INTERNAL;
    }

    // Rank 0's own share of a chunk; other ranks' faults arrive with the prompt sample.
    const auto note_state_fault = [&](uint64_t request_id, ActiveReq& r) {
        if (r.faulted() || !engine->tp4_runtime.slot_state_faulted(r.slot_id)) return;
        r.fault = ds41::numeric_guard::Fault::kNonFinite;
        std::fprintf(stderr, "[ds41_engine] numerical fault rank=0 req=%llu slot=%d prefill_end=%d: request quarantined\n",
                     static_cast<unsigned long long>(request_id), r.slot_id, r.prefill_done);
    };
    // Bookkeeping after a single-slot prefill chunk whose forward has finished, sliced or not.
    auto complete_chunk = [&](uint64_t request_id, const int32_t* token_ids, int chunk,
                              uint32_t prompt_total_len, bool is_cold_first_chunk,
                              const ds41::runtime::ForwardOutput& fout,
                              bool forced_prefill_class = false) -> ds41_status_t {
        auto& r = engine->reqs.at(request_id);
        log_prefill_digest_locked(engine, r.slot_id, r.prefill_done, chunk, prompt_total_len);
        if (!engine->use_tp4_runtime) {
            for (int i = 0; i < chunk; ++i) {
                const int32_t tok = token_ids[i];
                r.kv.append_token(tok, static_cast<uint64_t>(tok) * 2654435761ULL);
            }
        }
        note_chunk_provenance_locked(engine, r, chunk, static_cast<int32_t>(prompt_total_len), forced_prefill_class);
        // Pre-reserve completion containers before advancing request prefill state and mark
        // irreversible step mutation so any post-commit OOM escalates to terminal fault!
        if (r.prefill_done + chunk >= static_cast<int32_t>(r.prompt.size())) {
            just_prefilled.reserve(just_prefilled.size() + 1u);
            produced.reserve(produced.size() + 1u);
            finished_ids.reserve(finished_ids.size() + 1u);
        }
        engine->step_committed_mutation = true;
        note_prefix_outcome_locked(engine, r);
        r.prefill_done += chunk;
        r.next_pos = r.prefill_done;
        note_state_fault(request_id, r);
        // Release per-request vision embedding slab immediately once prefill passes last image token!
        if (r.has_vision && !r.vis_positions.empty() &&
            static_cast<uint32_t>(r.prefill_done) > r.vis_positions.back()) {
            r.vis_embeds.reset();
            r.vis_positions.clear();
        }
        if (is_cold_first_chunk) {
            engine->metrics.prefix_cache_misses++;
        }

        // Final prefill chunk defers 45 MB prompt-end checkpoint off the TTFT critical path
        // (materialized right before step-1 decode or on finish) & emits first token immediately!
        if (r.prefill_done >= static_cast<int32_t>(r.prompt.size())) {
            just_prefilled.insert(request_id);
            const int32_t prompt_sz = static_cast<int32_t>(r.prompt.size());
            if (!r.vision_no_park && (engine->prefix_park_enabled || prefix_digest_enabled()) &&
                ds41::runtime::ResidentSlotCheckpointMeta::should_copy_prompt_ckpt0(
                    prompt_sz, engine->parked_mgr.min_prefix_tokens()) &&
                r.prompt_ckpt_len != prompt_sz) {
                r.pending_prompt_ckpt = true;
            }
            if (static_cast<int>(fout.sampled.size()) < chunk) {
                std::fprintf(stderr, "[ds41_engine] rank=0 missing sampled output on prefill completion\n");
                return DS41_ERR_INTERNAL;
            }
            auto last_row = fout.sampled[static_cast<size_t>(chunk - 1)];
            if (!r.cancelled && !check_first_token_locked(engine, request_id, r, last_row)) return DS41_ERR_INTERNAL;
            // Always, also if nobody wants the token: this is how rank 0 hears of a fault on another rank.
            if (!check_sampled_row(r, request_id, last_row)) return DS41_OK;
            if (r.cancelled) return DS41_OK; // while suspended: reaped at the end of this step
            if (r.split_key != 0ULL) { // no token: the next step parks it with the checkpoint of its prompt end
                r.cancelled = true;
                return DS41_OK;
            }
            const int32_t tok = last_row.token_id;
            bool grammar_done = false;
            if (!advance_req_grammar_locked(r, request_id, tok, grammar_done)) return DS41_OK;
            return emit_first_token_locked(
                engine, request_id, r, tok, grammar_done, /*shared_predictor_primed=*/false, produced, finished_ids);
        }
        return DS41_OK;
    };

    // Before the forward: an allocation that fails behind it would lose the tokens.
    auto reserve_first_tokens = [&](int n) {
        just_prefilled.reserve(just_prefilled.size() + static_cast<size_t>(n));
        produced.reserve(produced.size() + static_cast<size_t>(n));
        finished_ids.reserve(finished_ids.size() + static_cast<size_t>(n));
    };
    // Runs the chunk in engine->slice up to its next cut or its end.
    auto advance_slice = [&](bool start) -> ds41_status_t {
        const int from = start ? 0 : slice.layer;
        const auto t0 = SliceClock::now();
        const SliceStep st = drive_prefill_slice_locked(engine, start);
        const double ms = StepProfileStats::ms_since(t0);
        if (st == SliceStep::Failed) {
            if (slice.has_vision_roce_tx) {
                engine->cluster.abort_after_vision_fault();
                slice.has_vision_roce_tx = false;
                slice.vision_tx_is_roce = false;
            }
            return DS41_ERR_INTERNAL;
        }
        const int rows = slice.rows();
        const int to = st == SliceStep::Suspended ? slice.layer : psl::kMaxCutLayer;
        slice.slices++;
        slice.sum_slice_ms += ms;
        slice.max_slice_ms = std::max(slice.max_slice_ms, ms);
        // Charge each suspension segment to the slice interval that actually executed it:
        //   - cur_resume ran at the start of this resumed call (Engram unpark + GPU drain/restore)
        //   - cur_save ran at the end of this call if it suspended (GPU park + Engram park)
        const double cur_resume = start
            ? 0.0
            : (engine->tp4_runtime.consume_prefill_resume_ms() + std::exchange(slice.engram_resume_ms, 0.0));
        const double cur_save = (st == SliceStep::Suspended)
            ? (engine->tp4_runtime.consume_prefill_save_ms() + std::exchange(slice.engram_save_ms, 0.0))
            : 0.0;
        if (!start) {
            const double cut_overhead = slice.pending_save_ms + cur_resume;
            slice.park_ms += cut_overhead;
            slice.cost.note_overhead(cut_overhead);
        }
        slice.pending_save_ms = cur_save;
        // Train compute costs without suspension overhead (subtracted separately by prefill_budget_ms),
        // while keeping sum_slice_ms / max_slice_ms inclusive for wall-clock telemetry.
        const double compute_ms = std::max(0.0, ms - (cur_resume + cur_save));
        ensure_slice_ced();
        const bool final_chunk = slice.final_parts() > 0;
        const bool chunk_has_tail = psl::has_decoder_tail(
            {rows, slice.positions[0] == 0, final_chunk, slice.next_rows,
             slice_ced_active, slice_ced_exact_trim});
        if (slice.shared) {
            // The costs below are per chunk, and here several may share the expert reads.
            const auto pass = slice.pass_rows(decoder_window());
            const int stop = st == SliceStep::Suspended ? slice.layer : pass.tails > 0 ? ds41::kNumLayers : ds41::kNumEncoderLayers;
            if (stop <= ds41::kNumEncoderLayers) slice.layer_clock.note(pass.all, /*tail=*/false, stop - from, ms);
            else if (from >= ds41::kNumEncoderLayers) slice.layer_clock.note(pass.tail, /*tail=*/true, stop - from, ms);
        } else if (st == SliceStep::Done && chunk_has_tail) {
            if (!slice_ced_active) {
                // CED disabled: L20..L39 run full-width, so [from, kNumLayers) has known layer count.
                if (start && slice.positions[0] == 0) {
                    slice.cost.note_start(compute_ms - double(ds41::kNumLayers) * slice.cost.layer_ms(rows));
                } else {
                    slice.cost.note_slice(rows, ds41::kNumLayers - from, compute_ms);
                }
            } else if (final_chunk && from >= psl::kMaxCutLayer) {
                // Only final chunks run the full CED trapezoid + LM head; partial non-final CED
                // tails must not bias `tail_ms` downward.
                slice.cost.note_tail(compute_ms);
            } else if (final_chunk && slice.cfg.max_gap_ms > 0 && !start) {
                slice.cost.note_rest(rows, psl::kMaxCutLayer - from, compute_ms);
            }
        } else if (start && slice.positions[0] == 0) {
            slice.cost.note_start(compute_ms - to * slice.cost.layer_ms(rows));
        } else {
            slice.cost.note_slice(rows, to - from, compute_ms);
        }
        engine->cluster.note_collective_sync();
        if (st == SliceStep::Suspended) return DS41_OK;

        if (!finish_sliced_engram_locked(engine)) {
            if (slice.has_vision_roce_tx) {
                engine->cluster.abort_after_vision_fault();
                slice.has_vision_roce_tx = false;
                slice.vision_tx_is_roce = false;
            }
            return DS41_ERR_INTERNAL;
        }
        slice.has_vision_roce_tx = false;
        slice.vision_tx_is_roce = false;
        engine->cluster.note_collective_sync();
        for (const auto& p : slice.parts) {
            prime_hfd_after_prefill_forward_locked(engine, slice.slot_ids.data() + p.first, slice.positions.data() + p.first,
                                                   p.rows, p.prompt_total_len, p.fout);
        }
        if (slice.cfg.log) {
            std::fprintf(stderr,
                "[ds41_slice] req=%llu chunks=%zu pos=%d rows=%d final=%d adaptive=%d slices=%d decode_steps=%d max_slice_ms=%.1f "
                "sum_slice_ms=%.1f park_ms=%.2f decoders=%d layer_ms_16k=%.1f start_ms=%.1f tail_ms=%.1f "
                "decode_ms=%.1f overhead_ms=%.2f\n",
                static_cast<unsigned long long>(slice.parts[0].request_id), slice.parts.size(), slice.positions[0], rows,
                final_chunk ? 1 : 0,
                slice.cfg.adaptive ? 1 : 0, slice.slices, slice.decode_steps, slice.max_slice_ms, slice.sum_slice_ms,
                slice.park_ms, resident_decoders, slice.cost.layer_ms_16k, slice.cost.start_ms, slice.cost.tail_ms,
                slice.cost.decode_ms, slice.cost.overhead_ms);
        }
        for (const auto& p : slice.parts) {
            if (start) {
                engine->ultralong_cadence.note_unsliced_ultralong_chunk(
                    static_cast<int32_t>(p.prompt_total_len), ul_step_eligible);
            }
            const ds41_status_t cst = complete_chunk(p.request_id, slice.token_ids.data() + p.first, p.rows,
                                                     p.prompt_total_len, p.cold_chunk, p.fout);
            if (cst != DS41_OK) return cst;
        }
        return DS41_OK;
    };
    auto next_cuts = [&](uint64_t id, int layer, const psl::Chunk& k) -> uint32_t {
        // A newly sampled exact-prefix hit is not reflected in the frontend's reported slack yet.
        const double slack = dec_counts.newly_active > 0
            ? std::min(slack_ms(), double(slice.cfg.gap_ms))
            : slack_ms();
        // Shortest-first: every cut here also delays the prompts queued behind this one, and the
        // requests held for a running prefill.
        const bool queued = pf_order.srtf &&
            std::any_of(engine->reqs.begin(), engine->reqs.end(), [&](const auto& kv) {
                return kv.first != id && prefill_unfinished(kv.second) &&
                       static_cast<int>(kv.second.prompt.size()) - kv.second.prefill_done >= slice.cfg.min_rows;
            });
        const bool is_ul_chunk =
            ds41::ultralong::is_ultralong(static_cast<int32_t>(engine->reqs.at(id).prompt.size()));
        uint32_t cut_mask = 0u;
        if (is_ul_chunk) {
            if (slice.cfg.force_mask == 0u && slice.cfg.max_gap_ms > 0) slice.grace = {id, false};
            cut_mask = psl::plan_cut(slice.cfg, slice.cost, layer, k, resident_decoders, slack, queued);
        } else {
            cut_mask = psl::next_cut(slice.cfg, slice.cost, slice.grace, id, layer, k, prompt_ms(id),
                                     resident_decoders, slack, queued);
        }
        // Stage B W3 Dual-Regime Prefill Slicing:
        //   - active_decoders == 0 -> SoloMaxThroughput (0 cuts, full 16K/Paired-32K -> 8.6-9.2K cold!)
        //   - active_decoders >  0 -> ActiveDecodeInterleave ([2,5,8,11,14,17,20] Engram-safe yields -> C4 gap < 0.5 s!)
        // Credits: Christopher Owen (`prefill_layer_segments`), Carsen Klock (`RAD_PREFILL_INTERLEAVE`), MiaAI-Lab.
        if (slice.cfg.dual_regime.enabled && slice.cfg.force_mask == 0u && resident_decoders > 0) {
            const auto dr = psl::plan_dual_regime_prefill(
                slice.cfg.dual_regime, resident_decoders, engine->max_prefill_chunk,
                layer, k.rows, psl::has_decoder_tail(k), slice.cfg.min_rows);
            if (dr.next_cut_mask != 0u && (cut_mask == 0u || dr.next_cut_mask < cut_mask)) {
                cut_mask = dr.next_cut_mask;
            }
        }
        return cut_mask;
    };
    // The next stop of the pass in `slice`, which stands in front of `layer`.
    auto slice_cuts = [&](int layer) -> uint32_t {
        if (!slice.shared) return next_cuts(slice.parts[0].request_id, layer, next_chunk());
        if (count_decoders().live_streams == 0) return 0u;
        if (share_on && !engine->cluster.is_active()) {
            return ds41::decode_share::next_cut(layer, slice.pass_rows(decoder_window()), slice.layer_clock);
        }
        return ds41::shared_prefill::next_cut(layer, slice.rows(), slice.final_parts(), engine->max_prefill_chunk,
                                              slice_policy ? psl::kMinCutLayer : psl::kMaxCutLayer);
    };

    if (slice.active() && !hold_prefill) {
        // First tokens of exact prefix hits must not wait for the next piece of the chunk.
        publish_early_locked(engine, produced);
        note_lone_request();
        // Re-planned at every suspension: with no resident stream left the chunk runs to its end.
        slice.cuts = slice_owner_cancelled && !(slice.shared && share_on) ? 0u : slice_cuts(slice.layer);
        if (engine->cluster.has_pending_truncate() && !engine->cluster.flush_pending_truncate()) {
            if (slice.has_vision_roce_tx) {
                engine->cluster.abort_after_vision_fault();
                slice.has_vision_roce_tx = false;
                slice.vision_tx_is_roce = false;
            }
            return DS41_ERR_INTERNAL;
        }
        reserve_first_tokens(slice.final_parts());
        if (!engine->cluster.broadcast_prefill_resume(slice.generation, slice.cuts)) {
            if (slice.has_vision_roce_tx) {
                engine->cluster.abort_after_vision_fault();
                slice.has_vision_roce_tx = false;
                slice.vision_tx_is_roce = false;
            }
            return DS41_ERR_INTERNAL;
        }
        engine->step_committed_mutation = true;
        const ds41_status_t sst = advance_slice(/*start=*/false);
        if (sst != DS41_OK) return sst;
    }

    // Starts a pass of forward_tokens_shared() over these chunks. Chunks of one prompt follow each other.
    struct PassChunk { uint64_t request_id; int first; int rows; };
    auto start_pass = [&](const std::vector<PassChunk>& chunks) -> ds41_status_t {
        slice.begin_pass();
        for (const auto& c : chunks) {
            auto& q = engine->reqs.at(c.request_id);
            mark_req_read_started(engine, c.request_id, q);
            PrefillSliceRun::Part p{};
            p.request_id = c.request_id;
            p.rows = c.rows;
            p.prompt_total_len = static_cast<uint32_t>(q.prompt.size());
            p.final_chunk = c.first + c.rows >= static_cast<int32_t>(q.prompt.size());
            p.cold_chunk = c.first == 0;
            const size_t n = static_cast<size_t>(c.rows);
            const std::vector<int32_t> slot_ids(n, q.slot_id);
            std::vector<int32_t> positions(n);
            std::iota(positions.begin(), positions.end(), c.first);
            const std::vector<ds41::SampleParams> sps(
                n, ds41::SampleParams{q.params.seed, q.params.temperature, q.params.top_p, q.params.top_k});
            const int32_t* const tokens = q.prompt.data() + c.first;
            record_slot_history_locked(engine, slot_ids.data(), tokens, positions.data(), c.rows);
            slice.add_part(std::move(p), slot_ids.data(), tokens, positions.data(), sps.data());
            q.prefill_wait_turns = 0;
            q.stepped = true;
        }
        for (const auto& q : pf_q) { // the others wait for all of them
            if (std::none_of(chunks.begin(), chunks.end(), [&](const auto& c) { return c.request_id == q.request_id; })) {
                auto& w = engine->reqs.at(q.request_id).prefill_wait_turns;
                w = ds41::ultralong::saturating_add_u32(w, static_cast<uint32_t>(chunks.size() - 1u));
            }
        }
        slice.prompt_id = chunks[0].request_id;
        slice.prompt_t0 = SliceClock::now();
        slice.next_rows = 0;
        slice.glp_active = false;
        slice.reset_counters();
        reserve_first_tokens(slice.final_parts());
        if (++slice.generation == 0u) ++slice.generation;
        slice.cuts = slice_cuts(0);
        const WirePrefillSlice wire_slice{slice.generation, slice.cuts};
        for (const auto& p : slice.parts) {
            const bool last = &p == &slice.parts.back();
            if (!engine->cluster.broadcast_forward(
                    slice.slot_ids.data() + p.first, slice.token_ids.data() + p.first, slice.positions.data() + p.first,
                    slice.sample_params.data() + p.first, p.rows,
                    (p.final_chunk ? 2u : 4u) | (last ? 0u : kFwdFlagSharedPrefill), p.prompt_total_len,
                    nullptr, nullptr, 0, nullptr, nullptr, nullptr, /*vision_chunk_seq=*/0u,
                    last && slice.cuts != 0u ? &wire_slice : nullptr)) {
                return DS41_ERR_INTERNAL;
            }
        }
        if (!engine->engram_store.resume_parked_lookahead(slice.slot_ids[0], slice.positions[0], slice.parts[0].rows)) {
            return DS41_ERR_INTERNAL;
        }
        engine->step_committed_mutation = true;
        // Only now: a start that failed is tried again, and with the same rows. Set only for a chunk alone.
        for (const auto& c : chunks) engine->reqs.at(c.request_id).resume_first_chunk = 0;
        return advance_slice(/*start=*/true);
    };

    bool ran_followup_group = false;
    int ran_prefill_passes = 0;
    int newly_active_wait_passes = 0; // passes executed AFTER a stream in this step emitted its first token
    const bool burst_group_active =
        burst_drain_enabled && waiting_non_ul_q >= psl::kBurstMinWaiting;
    for (const auto& grp : pf_groups) {
        if (!ds41::prefill_group_may_start(slice.active())) break;
        // DS41_DECODE_SHARE / DS41_FOLLOWUP_SHARED / bounded TP4 burst pass budget: beside live
        // decoders yield once the unified pass budget (`kBurstMaxPasses = 3`) is spent (or after
        // group 0 outside a burst), so resident or newly active decoders never stall behind a long
        // queue of cold packed groups. Gated strictly to TP4 (`tp4_packed_active`) so TP1/TP2 NVMe
        // offload behavior is unchanged.
        const bool is_first_group = (&grp == pf_groups.data());
        const bool grp_is_followup =
            engine->followup_shared && followup_rows(pf_plan[grp.start_idx].request_id) > 0;
        const bool has_live_decoders_now =
            (!is_first_group && (share_on || engine->followup_shared || tp4_packed_active))
                ? (count_decoders().live_streams > 0)
                : false;
        const int cumulative_burst_passes = slice.prefill_burst_passes + ran_prefill_passes;
        const bool cold_burst_budget_open =
            burst_group_active && (cumulative_burst_passes < psl::kBurstMaxPasses);
        if (ds41::followup_pass::should_yield_before_group(
                share_on,
                engine->followup_shared,
                is_first_group,
                /*planned_for_active_decoders=*/followup_decoders > 0,
                has_live_decoders_now,
                ran_followup_group,
                grp_is_followup,
                grp.total_tokens,
                followup_beside_cap,
                cold_burst_budget_open)) {
            break;
        }
        if (!is_first_group && tp4_packed_active &&
            psl::should_yield_cold_group_for_decode(
                has_live_decoders_now, burst_group_active, cumulative_burst_passes)) {
            break;
        }
        const bool had_just_prefilled_before_grp = !just_prefilled.empty();
        // Tokens ready before this group runs (exact prefix hits, earlier groups' first tokens).
        publish_early_locked(engine, produced);
        note_lone_request();
        if (!grp.is_batched) {
            const auto& sl = pf_plan[grp.start_idx];
            auto& r = engine->reqs.at(sl.request_id);
            mark_req_read_started(engine, sl.request_id, r);
            const bool req_step_glp = r.glp_active;
            const uint32_t req_glp_fwd_flag =
                (engine->tp4_runtime.glp_loaded_active() && !req_step_glp) ? kFwdFlagGlpDisable : 0u;
            ds41::runtime::Ds41Tp4Runtime::StepGlpGuard pf_glp_guard(&engine->tp4_runtime, req_step_glp);
            const bool was_resume_first = (r.resume_first_chunk > 0);
            // A chunk of the long rule (next_long_chunk) has more rows than a full one.
            int chunk_sel = std::min(sl.chunk_tokens, std::max(engine->max_prefill_chunk, sl.is_short ? 0 : chunks_of(r).long_rows));
            if (!was_resume_first && !sl.is_short) chunk_sel = std::min(chunk_sel, cap_beside_answer);
            if (r.resume_first_chunk > 0) {
                // DS41_PREFIX_RESUME: the first replay chunk stops on the cold chunk boundary so all
                // later chunks are identical to a cold prefill's (see plan_cone). Retain
                // r.resume_first_chunk until dispatch commits so a recoverable staging OOM never
                // discards the cold-chunk replay boundary.
                chunk_sel = std::min(chunk_sel, r.resume_first_chunk);
            }
            const int chunk = chunk_sel;
            if (chunk <= 0) continue;
            r.prefill_wait_turns = 0;
            if (grp_is_followup) ran_followup_group = true;
            ++ran_prefill_passes;
            if (had_just_prefilled_before_grp) ++newly_active_wait_passes;
            const bool is_cold_first_chunk = (r.prefill_done == 0);
            // DS41_PREFIX_MICRO_CONT: the rows before resume_first_chunk ends need the prefill kernels.
            const bool force_prefill_class = was_resume_first && r.resume_force_class;
            const int32_t resume_rows_left = force_prefill_class ? r.resume_first_chunk - chunk : 0;

            auto vis_class = [&](int32_t lo, int32_t hi) noexcept -> bool { return is_vision_chunk(engine, r, lo, hi); };
            // Takes back what this chunk has armed for its images, also when an exception ends the step: the pointers belong to
            // the request and must not reach the next forward.
            struct Rank0VisTxGuard {
                ds41_engine_t* eng = nullptr;
                bool active = false;
                bool local_inject_armed = false;
                void disarm_all() noexcept {
                    active = false;
                    local_inject_armed = false;
                }
                ~Rank0VisTxGuard() noexcept {
                    if (eng) {
                        if (active) {
                            eng->cluster.abort_after_vision_fault();
                        }
                        if (active || local_inject_armed) {
                            eng->tp4_runtime.set_next_vision_inject(nullptr);
                            eng->tp4_runtime.set_next_vision_class(false);
                        }
                    }
                }
            };
            // The image rows of this prompt in [lo, hi), num_embeds = 0 if there are none.
            auto vis_rows = [&](int32_t lo, int32_t hi) noexcept {
                ds41::vision::VisionInjectDesc d{};
                if (!engine->vision_enabled || !r.has_vision || r.vis_positions.empty() || r.vis_embeds.ptr == nullptr) return d;
                const auto from = std::lower_bound(r.vis_positions.begin(), r.vis_positions.end(), static_cast<uint32_t>(lo));
                const auto to   = std::lower_bound(from, r.vis_positions.end(), static_cast<uint32_t>(hi));
                if (from == to) return d;
                const size_t first = static_cast<size_t>(from - r.vis_positions.begin());
                d.d_embeds_bf16  = static_cast<const uint8_t*>(r.vis_embeds.ptr) + first * ds41::kHiddenSize * sizeof(uint16_t);
                d.h_positions    = r.vis_positions.data() + first;
                d.num_embeds     = static_cast<uint32_t>(to - from);
                d.placeholder_id = ds41::vision::kVisionPlaceholderId;
                return d;
            };

            // DS41_PREFILL_SHARED: the next chunks of this prompt and of others that wait share the expert reads, on one
            // or two offloading ranks. Not if this prompt alone has as many chunks for one pass.
            std::vector<uint64_t> shared;
            auto next_rows = [&](const ActiveReq& q) {
                return std::min(static_cast<int>(q.prompt.size()) - q.prefill_done, engine->max_prefill_chunk);
            };
            if (prompts_share_passes(engine) && !slice.active() && chunk == next_rows(r)) {
                shared = ds41::shared_prefill::pick_prompts(
                    pf_q, sl.request_id, engine->tp4_runtime.shared_prefill_max_parts(), engine->max_prefill_chunk,
                    eff_pf_short_thresh, engine->prefill_fairness, pf_order, [&](uint64_t id) {
                        const auto& q = engine->reqs.at(id);
                        return can_share_pass(engine, q, 0u, cap_beside_answer);
                    });
                std::vector<int> rows;
                for (const uint64_t id : shared) rows.push_back(next_rows(engine->reqs.at(id)));
                shared.resize(static_cast<size_t>(engine->tp4_runtime.shared_prefill_fit(rows)));
                const int own_chunks = (static_cast<int>(r.prompt.size()) - r.prefill_done + chunk - 1) / chunk;
                const int own_pass = engine->paired_32k_ready ? 2 : engine->tp4_runtime.tp1_layer_major_subchunks(chunk);
                if (static_cast<int>(shared.size()) <= std::max(1, std::min(own_chunks, own_pass))) shared.clear();
            }
            if (!shared.empty()) {
                std::vector<PassChunk> chunks;
                for (const uint64_t id : shared) {
                    const auto& q = engine->reqs.at(id);
                    chunks.push_back({id, q.prefill_done, next_rows(q)});
                }
                const ds41_status_t sst = start_pass(chunks);
                if (sst != DS41_OK) return sst;
                continue;
            }

            // Opt-in TP4 Paired 32K W1/W3 (DS41_PREFILL_PAIRED_32K_W1W3=1, default OFF):
            // Zero overhead on single-chunk <=16K prompts; pairs two 16K-class chunks of an idle
            // cold prefill request so W1/W3 MXFP4 weights are read ONCE across both chunks (0-ULP!).
            const bool p32k_ced_on = []() noexcept -> bool {
                const char* e = std::getenv("DS41_CED_PREFILL");
                return (!e || e[0] == '\0' || std::atoi(e) != 0);
            }();
            const bool p32k_mode4_allowed = []() noexcept -> bool {
                const auto cfg_pp = ds41::pingpong::PingPongConfig::from_env();
                return cfg_pp.requested_mode == ds41::pingpong::PingPongMode::kAuto ||
                       cfg_pp.requested_mode == ds41::pingpong::PingPongMode::kHybrid16kW1W3;
            }();
            const int32_t rem_prompt_tokens = static_cast<int32_t>(r.prompt.size()) - r.prefill_done;
            const int32_t p32k_max_batch = engine->use_tp4_runtime
                ? engine->tp4_runtime.max_batch_tokens()
                : engine->max_prefill_chunk;
            const int32_t p32k_max_c1 = ds41::paired_32k::max_chunk1_tokens(
                p32k_max_batch, static_cast<int>(engine->cfg.world_size));
            const int32_t cand_c1_len = ds41::paired_32k::candidate_chunk1_tokens(
                rem_prompt_tokens - engine->max_prefill_chunk,
                p32k_max_batch,
                static_cast<int>(engine->cfg.world_size));
            const int32_t cand_c1_hi = std::min<int32_t>(
                static_cast<int32_t>(r.prompt.size()),
                r.prefill_done + engine->max_prefill_chunk + cand_c1_len);
            ds41::paired_32k::Paired32kPlanInput p32k_in{};
            p32k_in.feature_enabled       = engine->tp4_runtime.paired_32k_enabled();
            p32k_in.cluster_agreed_ready  = engine->paired_32k_ready && engine->use_tp4_runtime &&
                                            engine->cluster.is_active();
            p32k_in.world_size            = static_cast<int>(engine->cfg.world_size);
            p32k_in.sp_prefill_enabled    = engine->cluster.sp_prefill_enabled();
            p32k_in.max_prefill_chunk     = engine->max_prefill_chunk;
            p32k_in.max_batch_tokens      = p32k_max_batch;
            p32k_in.resident_decoders     = resident_decoders;
            p32k_in.slice_active          = slice.active() || (slice.cfg.force_mask != 0u);
            p32k_in.has_vision_chunk0     = vis_class(r.prefill_done, r.prefill_done + chunk);
            p32k_in.has_vision_chunk1     = (rem_prompt_tokens > chunk) &&
                                            vis_class(r.prefill_done + chunk, cand_c1_hi);
            p32k_in.is_resume_first_chunk = was_resume_first;
            p32k_in.prefill_done          = r.prefill_done;
            p32k_in.prompt_len            = static_cast<int32_t>(r.prompt.size());
            p32k_in.first_chunk_planned   = chunk;
            p32k_in.pingpong_min_rows     = engine->tp4_runtime.pingpong_min_rows();
            p32k_in.ced_prefill_enabled   = p32k_ced_on;
            p32k_in.cdfp16_enabled        = ds41::prefill_p16l::env_w2_direct_mr_cdfp16();
            p32k_in.mode4_allowed         = p32k_mode4_allowed;
            p32k_in.batch_prefill_multi   = false;
            p32k_in.other_prefill_queued  = ds41::prefill_must_yield_after_chunk(
                pf_q, sl.request_id, eff_pf_short_thresh, pf_order, chunk);
            const ds41::paired_32k::Paired32kPlan p32k_plan = ds41::paired_32k::plan_paired_32k(p32k_in);
            const int pf_pp_ma1 = (p32k_plan.eligible && chunk == p32k_plan.chunk0_tokens)
                ? ExternalEngramStore::prefetch_split(
                    p32k_plan.chunk0_tokens, false, static_cast<int>(engine->cfg.world_size), true)
                : 0;
            const int pf_pp_ma2 = (p32k_plan.eligible && chunk == p32k_plan.chunk0_tokens)
                ? ExternalEngramStore::prefetch_split(
                    p32k_plan.chunk1_tokens, false, static_cast<int>(engine->cfg.world_size), true)
                : 0;
            const ds41::paired_32k::Paired32kEngramSplit p32k_engram_split{
                p32k_plan.chunk0_tokens, pf_pp_ma1, p32k_plan.chunk1_tokens, pf_pp_ma2,
                static_cast<int>(engine->cfg.world_size)};

            // Mark stepped before entering either paired-32K or ordinary prefill so late grammar
            // attachment/replacement is uniformly rejected.
            r.stepped = true;
            if (p32k_plan.eligible && chunk == p32k_plan.chunk0_tokens && p32k_engram_split.valid(p32k_max_c1)) {
                const int M1 = p32k_plan.chunk0_tokens;
                const int M2 = p32k_plan.chunk1_tokens;
                const int M_pair = M1 + M2;
                // Two chunks ran while the others waited: count both towards their wait bound.
                for (const auto& q : pf_q) {
                    if (q.request_id != sl.request_id) {
                        auto& w = engine->reqs.at(q.request_id).prefill_wait_turns;
                        w = ds41::ultralong::saturating_add_u32(w, 1u);
                    }
                }

                std::vector<int32_t> slot_ids(static_cast<size_t>(M_pair), r.slot_id);
                std::vector<int32_t> token_ids(static_cast<size_t>(M_pair));
                std::vector<int32_t> positions(static_cast<size_t>(M_pair));
                std::vector<ds41::SampleParams> sps(
                    static_cast<size_t>(M_pair),
                    ds41::SampleParams{r.params.seed, r.params.temperature, r.params.top_p, r.params.top_k});
                for (int i = 0; i < M_pair; ++i) {
                    const int32_t pos = r.prefill_done + i;
                    token_ids[static_cast<size_t>(i)] = r.prompt[static_cast<size_t>(pos)];
                    positions[static_cast<size_t>(i)] = pos;
                }

                const bool prof_pf = engine->prefill_prof.enabled;
                StepProfileStats* pf_prof = prof_pf ? &engine->prefill_prof : nullptr;
                if (pf_prof) {
                    pf_prof->reset_window();
                    engine->cluster.set_profiler(pf_prof);
                    engine->engram_store.set_profiler(pf_prof);
                }
                auto t_chunk0 = pf_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

                const bool is_final_pair = (r.prefill_done + M_pair >= static_cast<int32_t>(r.prompt.size()));
                const uint32_t prefill_fwd_flags = (is_final_pair ? 2u : 4u) | req_glp_fwd_flag;
                const uint32_t prompt_total_len = static_cast<uint32_t>(r.prompt.size());

                record_slot_history_locked(engine, slot_ids.data(), token_ids.data(), positions.data(), M_pair);
                // Streamed 2x16K Engram: Chunk 0 hits stock <=16K lookahead (0 extra pinned slab bytes!).
                if (!engine->engram_store.resume_parked_lookahead(r.slot_id, r.prefill_done, M1)) {
                    return DS41_ERR_INTERNAL;
                }
                if (!engine->tp4_runtime.tp2_layer_major_ready()) {
                    engine->engram_store.start_prefetch_paired(
                        slot_ids.data(), token_ids.data(), positions.data(), M1, M2, pf_pp_ma1, pf_pp_ma2);
                }
                ExternalEngramStore::InferenceActiveGuard engram_apst_guard{&engine->engram_store};
                ExternalEngramStore::PrefetchScopeGuard pf_guard{&engine->engram_store};
                if (engine->cluster.is_active()) pf_guard.enable_nonblocking_abort();

                // Lookahead always prefetches the next single <=16K chunk (Chunk 2 of 64K/128K or odd tail)
                // with stock WireEngramLookaheadHdr (reserved == 0, next_m <= 16384)!
                WireEngramLookaheadHdr la_hdr{};
                const int32_t* la_tok_ptr = nullptr;
                if (!is_final_pair && engine->engram_store.any_active() &&
                    ds41::engram::engram_lookahead_enabled_from_env()) {
                    const int32_t next_pos0 = r.prefill_done + M_pair;
                    const int32_t rem_after = static_cast<int32_t>(r.prompt.size()) - next_pos0;
                    const int32_t aligned_max_chunk =
                        ds41::effective_prefill_chunk_cap(engine->max_prefill_chunk, /*is_short=*/false);
                    const int32_t nc0 = std::min(rem_after, aligned_max_chunk);
                    if (nc0 >= ds41::engram_queue_lookahead::next_chunk_lookahead_min_rows(/*other_prompt=*/false)) {
                        const bool next_vis = vis_class(next_pos0, next_pos0 + nc0);
                        const int next_pp_ma = ExternalEngramStore::prefetch_split(
                            nc0, nc0 < engine->tp4_runtime.pingpong_min_rows() || next_vis,
                            static_cast<int>(engine->cfg.world_size));
                        la_hdr.slot_id    = r.slot_id;
                        la_hdr.pos0       = next_pos0;
                        la_hdr.next_m     = nc0;
                        la_hdr.next_pp_ab = (next_pp_ma > 0) ? 1u : 0u;
                        la_hdr.next_pp_ma = next_pp_ma;
                        la_hdr.reserved   = 0u;
                        la_tok_ptr = r.prompt.data() + static_cast<size_t>(next_pos0);
                        engine->engram_store.arm_next_chunk_lookahead(
                            la_hdr.slot_id, la_hdr.pos0, la_tok_ptr, la_hdr.next_m,
                            la_hdr.next_pp_ab != 0u, next_pp_ma);
                    }
                }

                if (is_final_pair) {
                    just_prefilled.reserve(just_prefilled.size() + 1u);
                    produced.reserve(produced.size() + 1u);
                    finished_ids.reserve(finished_ids.size() + 1u);
                }
                const WirePaired32k wire_p32k{M1, M2};
                const ds41::prefill_run::Source run_prompt{r.admit_serial, r.prompt.data(), static_cast<int32_t>(r.prompt.size())};
                {
                    auto tb = pf_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (!engine->cluster.broadcast_forward(
                            slot_ids.data(), token_ids.data(), positions.data(), sps.data(), M_pair,
                            prefill_fwd_flags, prompt_total_len,
                            nullptr, nullptr, 0, nullptr,
                            la_tok_ptr ? &la_hdr : nullptr,
                            la_tok_ptr,
                            0u,
                            nullptr,
                            &wire_p32k,
                            &run_prompt)) {
                        return DS41_ERR_INTERNAL;
                    }
                    if (pf_prof) pf_prof->ctrl_bcast_ms += StepProfileStats::ms_since(tb);
                }

                ds41::runtime::ForwardOutput fout{};
                fout.lm_head_last_row_only = is_final_pair;
                fout.skip_lm_head = !is_final_pair;
                std::string ferr;
                auto tf = pf_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                engine->step_committed_mutation = true;
                r.resume_first_chunk = 0;
                nvme_kv_sync_offload_decode_pause_locked(engine, /*in_decode_step=*/false);
                const bool pf_p32k_ok = engine->tp4_runtime.forward_tokens_paired_32k(
                        slot_ids.data(), token_ids.data(), positions.data(), M1, M2,
                        sps.data(), &fout, &ferr, prompt_total_len);
                const bool pf_p32k_tp2_ok = nvme_offload_fault_vote_locked(engine, pf_p32k_ok);
                if (!pf_p32k_tp2_ok || !pf_p32k_ok) {
                    if (!pf_p32k_ok) {
                        std::fprintf(stderr, "[ds41_engine] rank=0 prefill forward_tokens_paired_32k failed: %s\n",
                                     ferr.c_str());
                    }
                    produced.clear();
                    return DS41_ERR_INTERNAL;
                }
                pf_guard.mark_success_preserve_lookahead();
                engine->cluster.note_collective_sync();
                prime_hfd_after_prefill_forward_locked(
                    engine, slot_ids.data() + M1, positions.data() + M1, M2, prompt_total_len, fout);
                if (pf_prof) {
                    pf_prof->target_forward_ms += StepProfileStats::ms_since(tf);
                    pf_prof->flush_prefill(M_pair, StepProfileStats::ms_since(t_chunk0),
                                           &engine->tp4_runtime.last_prefill_diag());
                }

                ds41::runtime::ForwardOutput fout_c0{};
                fout_c0.skip_lm_head = true;
                std::vector<int32_t> tok0(token_ids.begin(), token_ids.begin() + M1);
                std::vector<int32_t> tok1(token_ids.begin() + M1, token_ids.end());
                const ds41_status_t cst0 = complete_chunk(
                    sl.request_id, tok0.data(), M1, prompt_total_len, is_cold_first_chunk, fout_c0);
                if (cst0 != DS41_OK) return cst0;
                const ds41_status_t cst1 = complete_chunk(
                    sl.request_id, tok1.data(), M2, prompt_total_len, /*is_cold_first_chunk=*/false, fout);
                if (cst1 != DS41_OK) return cst1;
                continue;
            }

            // DS41_TP1_LAYER_MAJOR, DS41_TP2_LAYER_MAJOR: the next chunks of a long prompt share the encoder expert reads.
            // The other requests wait for all chunks at once, so they run this way only while nothing decodes (one rank with
            // DS41_DECODE_SHARE=0 does not count its decoders and always takes them). The rest, and a prompt that has no
            // second chunk, runs below as before. So does DS41_PREFILL_DIGEST=1, which hashes the state behind every chunk.
            // With 2 only the hash behind the last chunk of a prompt means something.
            ds41::tp1_lm::Group lm_group{};
            bool other_live_req = false;
            for (const auto& [oid, oq] : engine->reqs) {
                if (oid != sl.request_id && !oq.cancelled && !oq.faulted()) {
                    other_live_req = true;
                    break;
                }
            }
            const bool solo_lm = ds41::tp1_lm::is_solo_prefill(resident_decoders, pf_q.size(), other_live_req);
            const int lm_subs = // 0 with three or four ranks
                engine->use_tp4_runtime
                    ? engine->tp4_runtime.tp1_layer_major_subchunks(
                          chunk, static_cast<int>(r.prompt.size()), solo_lm)
                    : 0;
            const bool group_ok = lm_subs >= 2 && chunk == engine->max_prefill_chunk && !slice.active() &&
                slice.digest != 1 && !was_resume_first && !engine->profile_ops_enabled &&
                !ds41::prefill_must_yield_after_chunk(pf_q, sl.request_id, pf_short_thresh, pf_order, chunk);
            // forward_tokens_shared() takes chunks of one prompt only if they start on a KV page.
            const bool on_page = (r.prefill_done + chunk) % ds41::prefix_resume::kGranule == 0;
            const bool tail = engine->tp4_runtime.tp1_layer_major_tail() && on_page;

            // DS41_DECODE_SHARE on one rank, next to an answer: the chunks go through forward_tokens_shared(), which can stop
            // in front of any layer. Same rows per chunk, so same bits. A chunk with images and the first one behind a cached
            // prefix go alone. What runs whole below: GLP and up to kWholeRows tokens (1,024
            // with images or behind a prefix, where the kernels depend on the row count).
            const bool image_chunk = vis_class(r.prefill_done, r.prefill_done + chunk);
            if (resident_decoders > 0 && passes_beside_answers(engine) && !slice.active() &&
                chunk > (image_chunk || was_resume_first ? ds41::shared_prefill::kMinRows - 1 : ds41::decode_share::kWholeRows) &&
                !force_prefill_class && !r.micro_cont) {
                const ds41::tp1_lm::Group g =
                    group_ok && on_page ? ds41::tp1_lm::plan_group(rem_prompt_tokens, chunk, lm_subs, tail) : ds41::tp1_lm::Group{};
                std::vector<PassChunk> chunks{{sl.request_id, r.prefill_done, chunk}};
                std::vector<int> rows{chunk};
                for (int s = 1; s < g.count && !vis_class(r.prefill_done, r.prefill_done + g.first(s) + g.size(s)); ++s) {
                    chunks.push_back({sl.request_id, r.prefill_done + g.first(s), g.size(s)});
                    rows.push_back(g.size(s));
                }
                chunks.resize(static_cast<size_t>(engine->tp4_runtime.shared_prefill_fit(rows)));
                ds41::decode_share::PassRows pass;
                for (const auto& c : chunks) pass.add(c.rows, static_cast<int>(r.prompt.size()) - c.first - c.rows, decoder_window());
                if (chunks.size() > 1u ||
                    (!chunks.empty() && ds41::decode_share::next_cut(0, pass, slice.layer_clock) != 0u)) {
                    const auto images = vis_rows(r.prefill_done, r.prefill_done + chunk);
                    Rank0VisTxGuard pass_guard{engine, false, true}; // the pass has taken both over when start_pass() returns
                    engine->tp4_runtime.set_next_vision_inject(&images);
                    engine->tp4_runtime.set_next_vision_class(image_chunk && images.num_embeds == 0u);
                    const ds41_status_t sst = start_pass(chunks);
                    if (sst != DS41_OK) return sst;
                    continue;
                }
            }

            if (group_ok && resident_decoders == 0 &&
                !(ds41::ultralong::is_ultralong(static_cast<int32_t>(r.prompt.size())) && ul_step_eligible > 0)) {
                lm_group = ds41::tp1_lm::plan_group(rem_prompt_tokens, chunk, lm_subs, tail);
                if (lm_group.two_tails()) {
                    std::vector<int> rows(static_cast<size_t>(lm_group.count), chunk);
                    rows[0]  = lm_group.last_rows;
                    lm_group = ds41::tp1_lm::leave_last(lm_group, engine->tp4_runtime.shared_prefill_fit(rows));
                }
                if (vis_class(r.prefill_done, r.prefill_done + lm_group.rows())) lm_group = {};
            }
            if (lm_group.count > 0) {
                const int M = lm_group.rows();
                for (const auto& q : pf_q) {
                    if (q.request_id != sl.request_id) {
                        auto& w = engine->reqs.at(q.request_id).prefill_wait_turns;
                        w = ds41::ultralong::saturating_add_u32(w, static_cast<uint32_t>(lm_group.count - 1));
                    }
                }
                const std::vector<int32_t> slot_ids(static_cast<size_t>(M), r.slot_id);
                const std::vector<int32_t> token_ids(r.prompt.begin() + r.prefill_done, r.prompt.begin() + r.prefill_done + M);
                std::vector<int32_t> positions(static_cast<size_t>(M));
                std::iota(positions.begin(), positions.end(), r.prefill_done);
                const std::vector<ds41::SampleParams> sps(
                    static_cast<size_t>(M),
                    ds41::SampleParams{r.params.seed, r.params.temperature, r.params.top_p, r.params.top_k});

                StepProfileStats* const pf_prof = engine->prefill_prof.enabled ? &engine->prefill_prof : nullptr;
                if (pf_prof) {
                    pf_prof->reset_window();
                    engine->cluster.set_profiler(pf_prof);
                    engine->engram_store.set_profiler(pf_prof);
                }
                const auto t0 = std::chrono::steady_clock::now();
                const bool is_final = r.prefill_done + M >= static_cast<int32_t>(r.prompt.size());
                const uint32_t prompt_total_len = static_cast<uint32_t>(r.prompt.size());

                record_slot_history_locked(engine, slot_ids.data(), token_ids.data(), positions.data(), M);
                if (!engine->engram_store.resume_parked_lookahead(r.slot_id, r.prefill_done, chunk)) return DS41_ERR_INTERNAL;
                // The runtime starts all Engram reads of the group. No lookahead for the chunk behind it: that would start
                // inside the group and hold up its reads.
                ExternalEngramStore::InferenceActiveGuard engram_apst_guard{&engine->engram_store};
                ExternalEngramStore::PrefetchScopeGuard pf_guard{&engine->engram_store};
                if (engine->cluster.is_active()) pf_guard.enable_nonblocking_abort();
                if (is_final) {
                    just_prefilled.reserve(just_prefilled.size() + 1u);
                    produced.reserve(produced.size() + 1u);
                    finished_ids.reserve(finished_ids.size() + 1u);
                }

                const WireLayerMajor wire_lm{lm_group};
                if (!engine->cluster.broadcast_forward(
                        slot_ids.data(), token_ids.data(), positions.data(), sps.data(), M,
                        (is_final ? 2u : 4u) | req_glp_fwd_flag, prompt_total_len, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                        0u, nullptr, nullptr, nullptr, nullptr, &wire_lm)) {
                    return DS41_ERR_INTERNAL;
                }

                ds41::runtime::ForwardOutput fout{};
                fout.lm_head_last_row_only = is_final;
                fout.skip_lm_head = !is_final;
                std::string ferr;
                engine->step_committed_mutation = true;
                r.resume_first_chunk = 0;
                nvme_kv_sync_offload_decode_pause_locked(engine, /*in_decode_step=*/false);
                const bool ok = engine->tp4_runtime.forward_tokens_tp1_layer_major(
                    slot_ids.data(), token_ids.data(), positions.data(), lm_group, sps.data(), &fout, &ferr, prompt_total_len);
                if (!nvme_offload_fault_vote_locked(engine, ok) || !ok) {
                    if (!ok) std::fprintf(stderr, "[ds41_engine] rank=0 layer-major prefill failed: %s\n", ferr.c_str());
                    produced.clear();
                    return DS41_ERR_INTERNAL;
                }
                pf_guard.mark_success_preserve_lookahead();
                engine->cluster.note_collective_sync();
                const int last = lm_group.first(lm_group.count - 1);
                prime_hfd_after_prefill_forward_locked(
                    engine, slot_ids.data() + last, positions.data() + last, lm_group.last_rows, prompt_total_len, fout);
                if (pf_prof) {
                    const double ms = StepProfileStats::ms_since(t0);
                    pf_prof->target_forward_ms += ms;
                    pf_prof->flush_prefill(M, ms, &engine->tp4_runtime.last_prefill_diag());
                }

                ds41::runtime::ForwardOutput no_head{};
                no_head.skip_lm_head = true;
                for (int s = 0; s < lm_group.count; ++s) {
                    const ds41_status_t cst = complete_chunk(
                        sl.request_id, token_ids.data() + lm_group.first(s), lm_group.size(s),
                        prompt_total_len, is_cold_first_chunk && s == 0, s + 1 == lm_group.count ? fout : no_head);
                    if (cst != DS41_OK) return cst;
                }
                continue;
            }

            std::vector<int32_t> slot_ids(static_cast<size_t>(chunk), r.slot_id);
            std::vector<int32_t> token_ids(static_cast<size_t>(chunk));
            std::vector<int32_t> positions(static_cast<size_t>(chunk));
            std::vector<ds41::SampleParams> sps(
                static_cast<size_t>(chunk),
                ds41::SampleParams{r.params.seed, r.params.temperature, r.params.top_p, r.params.top_k});

            for (int i = 0; i < chunk; ++i) {
                const int32_t pos = r.prefill_done + i;
                const int32_t tok = r.prompt[static_cast<size_t>(pos)];
                token_ids[static_cast<size_t>(i)] = tok;
                positions[static_cast<size_t>(i)] = pos;
            }

            const bool prof_pf = engine->prefill_prof.enabled;
            StepProfileStats* pf_prof = prof_pf ? &engine->prefill_prof : nullptr;
            if (pf_prof) {
                pf_prof->reset_window();
                engine->cluster.set_profiler(pf_prof);
                engine->engram_store.set_profiler(pf_prof);
            }
            auto t_chunk0 = pf_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

            const bool is_final_prefill_chunk =
                (r.prefill_done + chunk >= static_cast<int32_t>(r.prompt.size()));
            // Stage B W3: Decode-Graph Forced Suffix Replay (`DS41_DECODE_SUFFIX_REPLAY`, < 20 ms replay TTFT!).
            // Credit: Robert Hattala (`TF_DS_DECODE_SUFFIX`, Apache-2.0).
            // Gated off whenever `batch_invariant_exact` requires the prefill kernel class;
            // when active (including chunk = 2..8), clears `last_only_head` (`prefill_fwd_flags = 0u`)
            // so `is_prefill_for_win == false` hits the captured CUDA decode graph, and `complete_chunk`
            // commits only `fout.sampled[chunk - 1]`.
            const bool cur_vis_class_pre = vis_class(r.prefill_done, r.prefill_done + chunk);
            const ds41::packed_prefill::DecodeSuffixReplayPlan suffix_replay_plan =
                ds41::packed_prefill::plan_decode_suffix_replay(
                    ds41::packed_prefill::DecodeSuffixReplayInput{
                        r.prefix_reused,
                        chunk,
                        is_final_prefill_chunk,
                        cur_vis_class_pre,
                        // A replay has no prefill end on the other nodes, so their draft tables would not be primed.
                        force_prefill_class || engine->tp4_runtime.hfd_enabled(),
                        slice.active(),
                        engine->batch_invariant_exact
                    },
                    slice.cfg.suffix_replay);
            const uint32_t prefill_fwd_flags =
                (is_final_prefill_chunk ? (suffix_replay_plan.eligible ? 0u : 2u) : 4u) | req_glp_fwd_flag;
            const uint32_t prompt_total_len = suffix_replay_plan.eligible
                ? suffix_replay_plan.prompt_total_len_override
                : static_cast<uint32_t>(r.prompt.size());

            // (#5C): Start async Grace-CPU Engram L1 & L14 prefetch at t=0
            // BEFORE broadcast_forward so NVMe/cache lookup overlaps RoCE broadcast + embed + L0!
            record_slot_history_locked(engine, slot_ids.data(), token_ids.data(), positions.data(), chunk);
            const bool cur_vis_class = vis_class(r.prefill_done, r.prefill_done + chunk);
            const int pf_pp_ma = (engine->tp4_runtime.split_prefill_ok() && engine->cluster.is_active() &&
                engine->cluster.sp_prefill_enabled() && chunk >= 64)
                ? ExternalEngramStore::prefetch_split(
                    chunk, chunk < engine->tp4_runtime.pingpong_min_rows() || cur_vis_class,
                    static_cast<int>(engine->cfg.world_size)) : 0;
            if (!engine->engram_store.resume_parked_lookahead(r.slot_id, r.prefill_done, chunk)) return DS41_ERR_INTERNAL;
            // With pictures the ranks vote before the forward. These reads may use the same links, so they start behind the vote.
            const bool reads_behind_vote = cur_vis_class && engine->cluster.is_active();
            const auto start_reads = [&] {
                engine->engram_store.start_prefetch_for_batch(
                    slot_ids.data(), token_ids.data(), positions.data(), chunk, pf_pp_ma > 0, pf_pp_ma);
            };
            if (!reads_behind_vote) start_reads();
            ExternalEngramStore::PrefetchScopeGuard pf_guard{&engine->engram_store};
            if (engine->cluster.is_active()) pf_guard.enable_nonblocking_abort();

            // Arm multi-chunk Engram lookahead for Chunk c+1 (32K-128K prefill)!
            // Piggybacked onto Chunk c's CmdForward so ALL ranks fire Chunk c+1's L1+L14 NVMe
            // prefetch as soon as Chunk c finishes L14 H2D (hiding behind L15..L39 = 250-500 ms!).
            WireEngramLookaheadHdr la_hdr{};
            const int32_t* la_tok_ptr = nullptr;
            if (!is_final_prefill_chunk && engine->engram_store.any_active() &&
                ds41::engram::engram_lookahead_enabled_from_env()) {
                const int32_t next_pos0 = r.prefill_done + chunk;
                const int32_t rem_after = static_cast<int32_t>(r.prompt.size()) - next_pos0;
                const int32_t next_max_chunk =
                    ds41::effective_prefill_chunk_cap(engine->max_prefill_chunk, sl.is_short);
                const int next_chunk = ds41::next_long_chunk(rem_after, next_max_chunk, sl.is_short ? ds41::ChunkRule{} : chunks_of(r));
                if (next_chunk >= ds41::engram_queue_lookahead::next_chunk_lookahead_min_rows(/*other_prompt=*/false)) {
                    const bool next_vis_class = vis_class(next_pos0, next_pos0 + next_chunk);
                    const int next_pp_ma = (engine->tp4_runtime.split_prefill_ok() && engine->cluster.is_active() &&
                        engine->cluster.sp_prefill_enabled())
                        ? ExternalEngramStore::prefetch_split(
                            next_chunk, next_chunk < engine->tp4_runtime.pingpong_min_rows() || next_vis_class,
                            static_cast<int>(engine->cfg.world_size)) : 0;
                    const bool next_pp_ab = next_pp_ma > 0;
                    la_hdr.slot_id = r.slot_id;
                    la_hdr.pos0 = next_pos0;
                    la_hdr.next_m = next_chunk;
                    la_hdr.next_pp_ab = next_pp_ab ? 1u : 0u;
                    la_hdr.next_pp_ma = next_pp_ma;
                    la_tok_ptr = r.prompt.data() + static_cast<size_t>(next_pos0);
                    engine->engram_store.arm_next_chunk_lookahead(
                        la_hdr.slot_id, la_hdr.pos0, la_tok_ptr, la_hdr.next_m,
                        next_pp_ab, next_pp_ma);
                }
            } else if (is_final_prefill_chunk && &grp == &pf_groups.back() && engine->engram_queue_lookahead && engine->engram_store.any_active() &&
                       ds41::engram::engram_lookahead_enabled_from_env()) {
                // DS41_ENGRAM_QUEUE_LOOKAHEAD: no next chunk here, so read for the prompt that runs next. A request has
                // its slot from admission on, and one that is held for a prefix is not in the queue. Behind a group that is not
                // the last one of this turn comes the next group, not the next turn.
                namespace qla = ds41::engram_queue_lookahead;
                qla::Turn now{r.slot_id, chunk, engine->max_prefill_chunk, eff_pf_short_thresh, pf_max_short,
                              /*others_decode=*/false, engine->engram_store.hot_cache_enabled()};
                std::vector<qla::Prompt> waiting;
                for (const auto& [id, q] : engine->reqs) {
                    if (id == sl.request_id) continue;
                    if (prefill_waiting(q)) {
                        waiting.push_back({prefill_queue_item(id, q), q.slot_id,
                                           q.prefill_done == 0 && q.resume_first_chunk == 0 && !q.micro_cont});
                    } else if (!q.cancelled && !q.faulted() && !prefill_unfinished(q) && !req_is_terminal(id, q)) {
                        now.others_decode = true;
                    }
                }
                const qla::Next next = qla::pick(waiting, now, engine->prefill_fairness, pf_order);
                if (next.rows > 0) {
                    const auto& q = engine->reqs.at(next.request_id);
                    const int next_pp_ma = (engine->tp4_runtime.split_prefill_ok() && engine->cluster.is_active() &&
                        engine->cluster.sp_prefill_enabled())
                        ? ExternalEngramStore::prefetch_split(
                            next.rows, next.rows < engine->tp4_runtime.pingpong_min_rows_for_glp(q.glp_active) || is_vision_chunk(engine, q, 0, next.rows),
                            static_cast<int>(engine->cfg.world_size)) : 0;
                    la_hdr.slot_id = q.slot_id;
                    la_hdr.pos0 = 0;
                    la_hdr.next_m = next.rows;
                    la_hdr.next_pp_ab = next_pp_ma > 0 ? 1u : 0u;
                    la_hdr.next_pp_ma = next_pp_ma;
                    la_tok_ptr = q.prompt.data();
                    engine->engram_store.arm_next_chunk_lookahead(
                        la_hdr.slot_id, la_hdr.pos0, la_tok_ptr, la_hdr.next_m,
                        next_pp_ma > 0, next_pp_ma, /*other_prompt=*/true);
                }
            }

            // Rank-0 RAII vision transaction & local descriptor guard:
            //   - `active` owns distributed transport abort (armed immediately before wire publish)
            //   - `local_inject_armed` owns local one-shot descriptor/class cleanup independently
            //     of cluster activity (so single-rank OOM in grammar staging never leaves stale ptrs!)
            Rank0VisTxGuard vis_tx_guard{engine, false, false};

            // v0.7 Native Vision: if this chunk overlaps the request's image spans, broadcast
            // only this chunk's BF16 rows to workers over RoCE Direct-MR or TCP FIFO with a
            // monotonic sequence ID and arm rank-0 vision injection. Bypassed when --vision is OFF!
            const ds41::vision::VisionInjectDesc chunk_vis_desc = vis_rows(r.prefill_done, r.prefill_done + chunk);
            uint32_t chunk_vis_seq = 0u;
            bool chunk_vis_is_roce = false;
            {
                const uint32_t cnt = chunk_vis_desc.num_embeds;
                if (cnt > 0u) {
                    const size_t row_bytes = static_cast<size_t>(ds41::kHiddenSize) * sizeof(uint16_t);
                    const uint32_t* const h_pos = chunk_vis_desc.h_positions;
                    const uint8_t* const d_sub = static_cast<const uint8_t*>(chunk_vis_desc.d_embeds_bf16);
                    if (engine->cluster.is_active()) {
                        chunk_vis_seq = engine->alloc_vision_chunk_seq();
                        const ds41::vision_roce::VisionBcastPlan vplan =
                            ds41::vision_roce::plan_vision_roce_bcast_rows_state(
                                cnt, row_bytes,
                                engine->cluster.vision_roce_chunk_cap_bytes(),
                                engine->cluster.vision_roce_transport_state());
                        if (vplan.is_fatal()) {
                            std::fprintf(stderr, "[ds41_engine] rank=0 FATAL: vision transport faulted; refusing TCP fallback\n");
                            vis_tx_guard.active = true;
                            return DS41_ERR_INTERNAL;
                        }
                        if (vplan.use_roce()) {
                            chunk_vis_is_roce = true;
                            vis_tx_guard.active = true;
                            if (!engine->cluster.broadcast_vision_chunk_roce_meta(h_pos, cnt, chunk_vis_seq, vplan) ||
                                !late_command_vote_locked(engine) ||
                                !engine->cluster.ring_bcast_root0_bytes(
                                    d_sub, nullptr, vplan.total_bytes, vplan.chunk_cap_bytes,
                                    engine->tp4_runtime.stream(), chunk_vis_seq, nullptr)) {
                                // Point of no return after metadata publication: coordinated abort, NEVER retry over TCP!
                                std::fprintf(stderr, "[ds41_engine] rank=0 broadcast_vision_chunk (RoCE) failed; aborting cluster transfer\n");
                                return DS41_ERR_INTERNAL;
                            }
                        } else {
                            engine->rank0_vis_bcast_host.resize(static_cast<size_t>(cnt) * static_cast<size_t>(ds41::kHiddenSize));
                            if (cudaMemcpy(engine->rank0_vis_bcast_host.data(), d_sub,
                                           static_cast<size_t>(cnt) * row_bytes,
                                           cudaMemcpyDeviceToHost) != cudaSuccess) {
                                std::fprintf(stderr, "[ds41_engine] rank=0 broadcast_vision_chunk D2H failed\n");
                                vis_tx_guard.active = true;
                                return DS41_ERR_INTERNAL;
                            }
                            vis_tx_guard.active = true;
                            if (!engine->cluster.broadcast_vision_chunk(
                                    h_pos, engine->rank0_vis_bcast_host.data(), cnt, chunk_vis_seq)) {
                                std::fprintf(stderr, "[ds41_engine] rank=0 broadcast_vision_chunk failed\n");
                                return DS41_ERR_INTERNAL;
                            }
                        }
                    }
                    engine->tp4_runtime.set_next_vision_inject(&chunk_vis_desc);
                    vis_tx_guard.local_inject_armed = true;
                }
            }
            const bool force_vis_class = cur_vis_class && chunk_vis_desc.num_embeds == 0u;
            engine->tp4_runtime.set_next_vision_class(force_vis_class);
            if (force_vis_class) vis_tx_guard.local_inject_armed = true;
            const uint32_t class_flags = (force_vis_class ? kFwdFlagVisionClass : 0u) |
                                         (force_prefill_class ? kFwdFlagForcePrefillClass : 0u) |
                                         (engine->tp4_runtime.tp2_tell_lone_request() ? kFwdFlagLoneRequest : 0u);

            // DS41_PREFILL_SLICE: no resident stream means no cuts, and then nothing below changes.
            r.stepped = true;
            WirePrefillSlice wire_slice{};
            if (!force_prefill_class && engine->cluster.is_active() && pf_prof == nullptr && !engine->profile_ops_enabled &&
                (resident_decoders > 0 || slice.cfg.force_mask != 0u) &&
                engine->cluster.sp_prefill_enabled() && engine->tp4_runtime.prefill_slice_supported(chunk)) {
                if (slice.prompt_id != sl.request_id || r.prefill_done == 0) {
                    slice.prompt_id = sl.request_id;
                    slice.prompt_t0 = SliceClock::now();
                }
                ensure_slice_ced();
                wire_slice.cuts = next_cuts(sl.request_id, 0,
                    {chunk, r.prefill_done == 0, is_final_prefill_chunk,
                     static_cast<int>(r.prompt.size()) - r.prefill_done - chunk,
                     slice_ced_active, slice_ced_exact_trim});
            }
            if (wire_slice.cuts != 0u) {
                if (++slice.generation == 0u) ++slice.generation;
                wire_slice.generation = slice.generation;
            }
            if (is_final_prefill_chunk) {
                just_prefilled.reserve(just_prefilled.size() + 1u);
                produced.reserve(produced.size() + 1u);
                finished_ids.reserve(finished_ids.size() + 1u);
            }

            if (engine->cluster.is_active()) {
                auto tb = pf_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (!engine->cluster.broadcast_forward(
                        slot_ids.data(), token_ids.data(), positions.data(), sps.data(), chunk,
                        prefill_fwd_flags | class_flags, prompt_total_len,
                        nullptr, nullptr, 0, nullptr,
                        la_tok_ptr ? &la_hdr : nullptr,
                        la_tok_ptr,
                        chunk_vis_seq,
                        wire_slice.cuts != 0u ? &wire_slice : nullptr)) {
                    if (chunk_vis_seq != 0u) {
                        engine->cluster.abort_after_vision_fault();
                    }
                    engine->tp4_runtime.set_next_vision_inject(nullptr);
                    engine->tp4_runtime.set_next_vision_class(false);
                    return DS41_ERR_INTERNAL;
                }
                if (pf_prof) pf_prof->ctrl_bcast_ms += StepProfileStats::ms_since(tb);
                if (chunk_vis_seq != 0u && !late_command_vote_locked(engine)) {
                    engine->cluster.abort_after_vision_fault();
                    engine->tp4_runtime.set_next_vision_inject(nullptr);
                    engine->tp4_runtime.set_next_vision_class(false);
                    return DS41_ERR_INTERNAL;
                }
            }
            if (reads_behind_vote) start_reads();

            ds41::runtime::ForwardOutput fout{};
            fout.lm_head_last_row_only = is_final_prefill_chunk && !suffix_replay_plan.eligible;
            fout.skip_lm_head = !is_final_prefill_chunk;
            if (wire_slice.cuts != 0u) {
                slice.cuts = wire_slice.cuts;
                slice.has_vision_roce_tx = (chunk_vis_seq != 0u);
                slice.vision_tx_is_roce = (chunk_vis_seq != 0u) && chunk_vis_is_roce;
                vis_tx_guard.disarm_all(); // noexcept handoff to suspended slice (guarded by StepFailGuard/PublicStepFailGuard)
                slice.parts.assign(1u, {sl.request_id, 0, chunk, prompt_total_len, is_final_prefill_chunk,
                                        is_cold_first_chunk, fout});
                slice.shared = false;
                slice.glp_active = req_step_glp;
                slice.slot_ids.swap(slot_ids);
                slice.token_ids.swap(token_ids);
                slice.positions.swap(positions);
                slice.sample_params.swap(sps);
                slice.next_rows = static_cast<int>(r.prompt.size()) - r.prefill_done - chunk;
                slice.reset_counters();
                pf_guard.release_outer_owner(); // owned by the suspended chunk
                engine->step_committed_mutation = true;
                r.resume_first_chunk = 0;
                const ds41_status_t sst = advance_slice(/*start=*/true);
                if (sst != DS41_OK) {
                    return sst;
                }
                continue;
            }
            std::string ferr;
            auto tf = pf_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (engine->profile_ops_enabled) {
                engine->runtime_op_prof.reset();
                engine->tp4_runtime.set_op_profiler(&engine->runtime_op_prof);
            }
            engine->step_committed_mutation = true;
            r.resume_first_chunk = resume_rows_left;
            r.resume_force_class = resume_rows_left > 0;
            engine->tp4_runtime.set_next_force_prefill_class(force_prefill_class);
            nvme_kv_sync_offload_decode_pause_locked(engine, /*in_decode_step=*/false);
            ExternalEngramStore::InferenceActiveGuard engram_apst_guard{&engine->engram_store};
            const bool pf_fwd_ok = engine->tp4_runtime.forward_tokens(
                    slot_ids.data(), token_ids.data(), positions.data(), chunk,
                    sps.data(), &fout, nullptr, nullptr, &ferr, prompt_total_len);
            const bool pf_tp2_ok = nvme_offload_fault_vote_locked(engine, pf_fwd_ok);
            if (!pf_tp2_ok || !pf_fwd_ok) {
                if (engine->profile_ops_enabled) engine->tp4_runtime.set_op_profiler(nullptr);
                if (!pf_fwd_ok) {
                    std::fprintf(stderr, "[ds41_engine] rank=0 prefill forward_tokens failed: %s\n", ferr.c_str());
                }
                produced.clear();
                return DS41_ERR_INTERNAL;
            }
            vis_tx_guard.disarm_all();
            pf_guard.mark_success_preserve_lookahead();
            engine->cluster.note_collective_sync();
            engine->ultralong_cadence.note_unsliced_ultralong_chunk(
                static_cast<int32_t>(r.prompt.size()), ul_step_eligible);
            prime_hfd_after_prefill_forward_locked(
                engine, slot_ids.data(), positions.data(), chunk,
                static_cast<uint32_t>(r.prompt.size()), fout);
            if (engine->profile_ops_enabled) {
                engine->tp4_runtime.set_op_profiler(nullptr);
                const auto& op = engine->runtime_op_prof;
                const double avg_exp = (op.layers_profiled > 0)
                    ? (static_cast<double>(op.active_experts_sum) / static_cast<double>(op.layers_profiled))
                    : 0.0;
                const auto& pd = engine->tp4_runtime.last_prefill_diag();
                std::fprintf(stderr,
                    "[ds41_ops] rank=%u PREFILL M=%d L=%d | meta=%.1f mhc=%.1f/%.1f qkv=%.1f comp=%.1f idx=%.1f flash=%.1f wo=%.1f | "
                    "router=%.1f shared=%.1f w1w3=%.1f w2=%.1f comb=%.1f head=%.1f+%.1f | sp_ag=%.1f sp_rs=%.1f avg_exp=%.1f | "
                    "pp: mode=%d m1_dmr_valid=%d use_skip_h4b=%d Ma=%d Mb=%d pad_rows=%d cdfp16_bands=%d\n",
                    engine->cfg.rank, chunk, op.layers_profiled,
                    op.host_meta_ms, op.mhc_attn_ms, op.mhc_ffn_ms,
                    op.attn_qkv_ms, op.attn_comp_ms, op.attn_idx_ms, op.attn_flash_ms, op.attn_wo_ms,
                    op.moe_router_csr_ms, op.moe_shared_ms, op.moe_routed_w1w3_ms, op.moe_routed_w2_ms,
                    op.moe_combine_ms, op.lm_head_gemm_ms, op.lm_head_argmax_ms,
                    op.sp_ag_ms, op.sp_rs_ms, avg_exp,
                    pd.pp_mode, pd.m1_dmr_valid, pd.use_skip_h4b, pd.ma, pd.mb, pd.pad_rows, pd.cdfp16_bands);
            }
            if (pf_prof) {
                pf_prof->target_forward_ms += StepProfileStats::ms_since(tf);
                pf_prof->flush_prefill(chunk, StepProfileStats::ms_since(t_chunk0), &engine->tp4_runtime.last_prefill_diag());
            }

            const ds41_status_t cst = complete_chunk(
                sl.request_id, token_ids.data(), chunk, prompt_total_len, is_cold_first_chunk, fout,
                force_prefill_class);
            if (cst != DS41_OK) return cst;
            publish_early_locked(engine, produced);
            continue;
        }

        // Batched multi-request prefill path (grp.count > 1):
        // Packs all slices in `grp` into ONE `broadcast_forward` + `forward_tokens` call!
        struct PackedPrefillSlice {
            uint64_t request_id = 0;
            int      offset     = 0;
            int      chunk      = 0;
            bool     is_cold    = false;
        };
        std::vector<PackedPrefillSlice> packed;
        packed.reserve(grp.count);

        std::vector<int32_t> slot_ids;
        std::vector<int32_t> token_ids;
        std::vector<int32_t> positions;
        std::vector<ds41::SampleParams> sps;
        slot_ids.reserve(static_cast<size_t>(grp.total_tokens));
        token_ids.reserve(static_cast<size_t>(grp.total_tokens));
        positions.reserve(static_cast<size_t>(grp.total_tokens));
        sps.reserve(static_cast<size_t>(grp.total_tokens));

        bool any_final = false;
        for (size_t k = 0u; k < grp.count; ++k) {
            const auto& sl = pf_plan[grp.start_idx + k];
            auto& r = engine->reqs.at(sl.request_id);
            mark_req_read_started(engine, sl.request_id, r);
            const int chunk = std::min(sl.chunk_tokens, engine->max_prefill_chunk);
            if (chunk <= 0) continue;
            const int off = static_cast<int>(token_ids.size());
            const bool is_cold = (r.prefill_done == 0);
            if (r.prefill_done + chunk >= static_cast<int32_t>(r.prompt.size())) {
                any_final = true;
            }
            r.stepped = true;
            packed.push_back({sl.request_id, off, chunk, is_cold});
            const ds41::SampleParams sp{r.params.seed, r.params.temperature, r.params.top_p, r.params.top_k};
            for (int i = 0; i < chunk; ++i) {
                const int32_t pos = r.prefill_done + i;
                const int32_t tok = r.prompt[static_cast<size_t>(pos)];
                slot_ids.push_back(r.slot_id);
                token_ids.push_back(tok);
                positions.push_back(pos);
                sps.push_back(sp);
            }
        }
        const int total_M = static_cast<int>(token_ids.size());
        if (total_M <= 0) continue;
        for (const auto& pm : packed) engine->reqs.at(pm.request_id).prefill_wait_turns = 0;
        if (grp_is_followup) ran_followup_group = true;
        ++ran_prefill_passes;
        if (had_just_prefilled_before_grp) ++newly_active_wait_passes;

        const bool batch_step_glp = engine->reqs.at(packed[0].request_id).glp_active;
        const uint32_t batch_glp_fwd_flag =
            (engine->tp4_runtime.glp_loaded_active() && !batch_step_glp) ? kFwdFlagGlpDisable : 0u;
        ds41::runtime::Ds41Tp4Runtime::StepGlpGuard batch_pf_glp_guard(&engine->tp4_runtime, batch_step_glp);

        const bool prof_pf = engine->prefill_prof.enabled;
        StepProfileStats* pf_prof = prof_pf ? &engine->prefill_prof : nullptr;
        if (pf_prof) {
            pf_prof->reset_window();
            engine->cluster.set_profiler(pf_prof);
            engine->engram_store.set_profiler(pf_prof);
        }
        auto t_chunk0 = pf_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        // Mixed-slot batched prefill:
        //   - lm_head_last_row_only = false (extract each completing slice's tail row!)
        //   - skip_lm_head = !any_final
        //   - prompt_total_len = (total_M <= kDecodeGraphMaxM) ? 1u : 0u:
        //       * Single-slot CED is NEVER triggered (multi-slot => single_slot_contig == false)
        //       * For small M <= 64, prompt_total_len=1u keeps DecodeGraphGate from capturing
        //         one-off prefill graphs & evicting hot decode graphs!
        //   - Pass 12J + audit P1-5: set `kFwdFlagSeedPrefillDsparkWin` (bit 32) ONLY
        //     when `has_dspark()` AND `forward_tokens()` will NOT already auto-seed every row!
        const uint32_t prompt_total_len =
            (total_M <= ds41::runtime::kDecodeGraphMaxM) ? 1u : 0u;
        const bool engine_owns_packed_seed = engine->tp4_runtime.has_dspark();
        const int auto_seeded_start_row = compute_forward_auto_seeded_start_row(
            engine->tp4_runtime.has_dspark(),
            /*lm_head_last_row_only=*/false,
            /*skip_lm_head=*/!any_final,
            prompt_total_len,
            slot_ids.data(),
            positions.data(),
            total_M,
            engine->tp4_runtime.effective_dspark_win_kv(),
            engine->tp4_runtime.has_any_spec_snapshot(),
            engine_owns_packed_seed);
        const bool seed_prefill_dspark_win =
            engine->tp4_runtime.has_dspark() && (auto_seeded_start_row > 0);
        const bool use_slice_tails_head =
            any_final && (total_M > static_cast<int>(packed.size()));
        const uint32_t prefill_fwd_flags =
            (any_final ? 0u : 4u) |
            (seed_prefill_dspark_win ? kFwdFlagSeedPrefillDsparkWin : 0u) |
            (use_slice_tails_head ? kFwdFlagLmHeadSliceTails : 0u) |
            batch_glp_fwd_flag;

        // Pre-reserve completion containers BEFORE starting prefetch or forward so post-forward
        // OOM can never trigger a recoverable retry after KV pages have committed!
        just_prefilled.reserve(just_prefilled.size() + packed.size());
        produced.reserve(produced.size() + packed.size());
        finished_ids.reserve(finished_ids.size() + packed.size());

        // (#5C): Start async Grace-CPU Engram L1 & L14 prefetch at t=0
        // BEFORE broadcast_forward so NVMe/cache lookup overlaps RoCE broadcast + embed + L0!
        record_slot_history_locked(engine, slot_ids.data(), token_ids.data(), positions.data(), total_M);
        if (!engine->engram_store.resume_parked_lookahead(slot_ids[0], positions[0], total_M)) return DS41_ERR_INTERNAL;
        engine->engram_store.start_prefetch_for_batch(
            slot_ids.data(), token_ids.data(), positions.data(), total_M);
        ExternalEngramStore::PrefetchScopeGuard pf_guard{&engine->engram_store};
        if (engine->cluster.is_active()) pf_guard.enable_nonblocking_abort();

        if (engine->cluster.is_active()) {
            auto tb = pf_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (!engine->cluster.broadcast_forward(
                    slot_ids.data(), token_ids.data(), positions.data(), sps.data(), total_M,
                    prefill_fwd_flags, prompt_total_len)) {
                return DS41_ERR_INTERNAL;
            }
            if (pf_prof) pf_prof->ctrl_bcast_ms += StepProfileStats::ms_since(tb);
        }

        ds41::runtime::ForwardOutput fout{};
        fout.lm_head_last_row_only = false;
        fout.lm_head_slice_tails_only = use_slice_tails_head;
        fout.allow_compact_sp_gather  = use_slice_tails_head;
        fout.engine_owns_packed_dspark_seed = seed_prefill_dspark_win;
        fout.skip_lm_head = !any_final;
        std::string ferr;
        auto tf = pf_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        engine->step_committed_mutation = true;
        for (const auto& pm : packed) {
            auto& r = engine->reqs.at(pm.request_id);
            if (!r.micro_cont) continue;
            r.resume_first_chunk = 0; // DS41_FOLLOWUP_SHARED: the whole continuation runs here
            r.resume_force_class = false;
        }
        nvme_kv_sync_offload_decode_pause_locked(engine, /*in_decode_step=*/false);
        ExternalEngramStore::InferenceActiveGuard engram_apst_guard{&engine->engram_store};
        const bool bpf_fwd_ok = engine->tp4_runtime.forward_tokens(
                slot_ids.data(), token_ids.data(), positions.data(), total_M,
                sps.data(), &fout, nullptr, nullptr, &ferr, prompt_total_len);
        const bool bpf_tp2_ok = nvme_offload_fault_vote_locked(engine, bpf_fwd_ok);
        if (!bpf_tp2_ok || !bpf_fwd_ok) {
            if (!bpf_fwd_ok) {
                std::fprintf(stderr, "[ds41_engine] rank=0 batched prefill (slices=%zu, M=%d) forward_tokens failed: %s\n",
                             packed.size(), total_M, ferr.c_str());
            }
            produced.clear();
            return DS41_ERR_INTERNAL;
        }
        pf_guard.abort_nonblocking = false;
        engine->cluster.note_collective_sync();
        prime_hfd_after_prefill_forward_locked(
            engine, slot_ids.data(), positions.data(), total_M, prompt_total_len, fout);
        if (seed_prefill_dspark_win) {
            std::string werr;
            const bool allow_defer = !fout.skip_lm_head && fout.lm_head_slice_tails_only;
            if (!commit_batched_prefill_dspark_window_locked(
                    engine, slot_ids.data(), positions.data(), total_M, auto_seeded_start_row, &werr, allow_defer)) {
                std::fprintf(stderr,
                             "[ds41_engine] rank=0 batched prefill commit_dspark_window failed: %s\n",
                             werr.c_str());
                abort_cluster_fatal_locked(engine);
                return DS41_ERR_INTERNAL;
            }
        }
        if (pf_prof) {
            pf_prof->target_forward_ms += StepProfileStats::ms_since(tf);
            pf_prof->flush_prefill(total_M, StepProfileStats::ms_since(t_chunk0), &engine->tp4_runtime.last_prefill_diag());
        }

        if (any_final && static_cast<int>(fout.sampled.size()) < total_M) {
            std::fprintf(stderr, "[ds41_engine] rank=0 missing sampled output on batched prefill completion (got %zu, need %d)\n",
                         fout.sampled.size(), total_M);
            return DS41_ERR_INTERNAL;
        }

        just_prefilled.reserve(just_prefilled.size() + packed.size());
        produced.reserve(produced.size() + packed.size());
        finished_ids.reserve(finished_ids.size() + packed.size());
        for (const auto& pm : packed) {
            auto& r = engine->reqs.at(pm.request_id);
            engine->step_committed_mutation = true;
            if (!engine->use_tp4_runtime) {
                for (int i = 0; i < pm.chunk; ++i) {
                    const int32_t tok = token_ids[static_cast<size_t>(pm.offset + i)];
                    r.kv.append_token(tok, static_cast<uint64_t>(tok) * 2654435761ULL);
                }
            }
            log_prefill_digest_locked(engine, r.slot_id, r.prefill_done, pm.chunk, static_cast<uint32_t>(r.prompt.size()));
            if (ds41::prefix_resume::packed_batch_records_provenance(
                    engine->batch_invariant_exact, total_M, !r.has_vision && r.images.empty(),
                    grp_is_followup ? std::min(followup_hw_cap, ds41::followup_pass::kRecordRows) : binv_batch_cap)) {
                note_chunk_provenance_locked(engine, r, pm.chunk, static_cast<int32_t>(r.prompt.size()));
            }
            note_prefix_outcome_locked(engine, r);
            engine->ultralong_cadence.note_unsliced_ultralong_chunk(
                static_cast<int32_t>(r.prompt.size()), ul_step_eligible);
            r.prefill_done += pm.chunk;
            r.next_pos = r.prefill_done;
            note_state_fault(pm.request_id, r); // as for a chunk alone
            if (pm.is_cold) {
                engine->metrics.prefix_cache_misses++;
            }

            if (r.prefill_done >= static_cast<int32_t>(r.prompt.size())) {
                just_prefilled.insert(pm.request_id);
                const int32_t prompt_sz = static_cast<int32_t>(r.prompt.size());
                if (!r.vision_no_park && (engine->prefix_park_enabled || prefix_digest_enabled()) &&
                    ds41::runtime::ResidentSlotCheckpointMeta::should_copy_prompt_ckpt0(
                        prompt_sz, engine->parked_mgr.min_prefix_tokens()) &&
                    r.prompt_ckpt_len != prompt_sz) {
                    r.pending_prompt_ckpt = true;
                }
                auto last_row = fout.sampled[static_cast<size_t>(pm.offset + pm.chunk - 1)];
                if (!check_first_token_locked(engine, pm.request_id, r, last_row)) return DS41_ERR_INTERNAL;
                if (!check_sampled_row(r, pm.request_id, last_row)) continue;
                const int32_t tok = last_row.token_id;
                bool grammar_done = false;
                if (!advance_req_grammar_locked(r, pm.request_id, tok, grammar_done)) continue;
                if (emit_first_token_locked(
                        engine, pm.request_id, r, tok, grammar_done, /*shared_predictor_primed=*/false,
                        produced, finished_ids) != DS41_OK) {
                    return DS41_ERR_INTERNAL;
                }
            }
        }
        // Emit completed first tokens of this prefill group immediately before later groups or post-prefill work.
        publish_early_locked(engine, produced);
    }

    if (share_on && !share_hold && dec_counts.step_eligible > 0) slice.share.note_prefill(StepProfileStats::ms_since(prefill_t0));

    // Flush any remaining publishable first tokens before draft-state learning, deferred checkpoints, or decode.
    publish_early_locked(engine, produced);
    learn_first_tokens_locked(engine, req_ids);

    // 3. Batched Decode across all active decode slots that finished prefill on a prior step
    // Materialize any deferred prompt-end prefix checkpoints NOW (after token #1 was
    // already streamed to SSE and BEFORE decode advances the slot beyond `prompt_sz`!).
    if (engine->prefix_park_enabled || prefix_digest_enabled()) {
        for (uint64_t id : req_ids) {
            auto it = engine->reqs.find(id);
            if (it == engine->reqs.end()) continue;
            auto& r = it->second;
            if (r.vision_no_park) {
                r.pending_prompt_ckpt = false;
                continue;
            }
            if (!r.pending_prompt_ckpt) continue;
            if (r.cancelled || r.faulted() || just_prefilled.count(id)) continue;
            r.pending_prompt_ckpt = false;
            const int32_t prompt_sz = static_cast<int32_t>(r.prompt.size());
            if (ds41::runtime::ResidentSlotCheckpointMeta::should_copy_prompt_ckpt0(
                    prompt_sz, engine->parked_mgr.min_prefix_tokens()) &&
                r.prompt_ckpt_len != prompt_sz) {
                bool ckpt_fatal = false;
                if (checkpoint_slot_lockstep_locked(engine, r.slot_id, 0, &ckpt_fatal)) {
                    r.prompt_ckpt_len = prompt_sz;
                } else if (ckpt_fatal || engine->cluster.is_active() ||
                           engine->tp4_runtime.a7_async_ckpt_enabled() ||
                           engine->tp4_runtime.async_ckpt_faulted()) {
                    return DS41_ERR_INTERNAL;
                }
            }
        }
    }
    auto& elig_ids = dsc.elig_ids;
    elig_ids.clear();
    for (uint64_t id : req_ids) {
        auto it = engine->reqs.find(id);
        if (it == engine->reqs.end()) continue;
        const auto& r = it->second;
        if (r.cancelled || r.faulted() || r.exact_prefix_hit_pending_sample) continue;
        if (r.prefill_done < static_cast<int32_t>(r.prompt.size())) continue;
        if (just_prefilled.count(id)) continue;
        if (static_cast<int>(elig_ids.size()) >= static_cast<int>(max_active_requests(engine))) break;
        elig_ids.push_back(id);
    }

    // DS41_PREFILL_SLICE: prefill work remains and every stream still has a reserve. Go straight to the
    // next piece; the decode step waits until a stream needs it.
    if (slice_policy && slice.cfg.force_mask == 0u && !elig_ids.empty() && !hold_prefill) {
        const psl::Chunk k = next_chunk();
        const int layer = slice.active() ? std::min(slice.layer, psl::kMaxCutLayer) : 0;
        // Only non-terminal streams newly prefilled this step lack a reported slack entry yet.
        bool any_newly_active = false;
        for (uint64_t id : just_prefilled) {
            const auto it = engine->reqs.find(id);
            if (it == engine->reqs.end()) continue;
            const auto& r = it->second;
            if (!r.cancelled && !r.faulted() && !req_is_terminal(id, r)) {
                any_newly_active = true;
                break;
            }
        }
        const double slack = any_newly_active ? std::min(slack_ms(), double(slice.cfg.gap_ms)) : slack_ms();
        if (!next_chunk_is_ultralong() &&
            engine->ultralong_cadence.pending_decode_steps == 0 &&
            k.rows >= slice.cfg.min_rows && psl::defer_decode(slice.cfg, slice.cost, layer, k, slack)) {
            elig_ids.clear();
        }
    }

    // Bounded burst prefill drain (TP4, rank 0 only): unified pass budget shared with the
    // `pf_groups` loop above (`kBurstMaxPasses = 3`). During simultaneous multi-agent arrival
    // bursts (>= 4 non-ultralong prompts waiting), defer decode only while cumulative prefill
    // passes since the last decode step remain strictly below kBurstMaxPasses and this step
    // actually executed prefill work. When a decode step runs while streams finished in this
    // same step (excluded from `elig_ids`), carry `newly_active_wait_passes` into the next step
    // so newly active streams ALSO never wait more than kBurstMaxPasses passes!
    {
        if (ran_prefill_passes > 0) {
            slice.prefill_burst_passes = elig_ids.empty()
                ? newly_active_wait_passes
                : (slice.prefill_burst_passes + ran_prefill_passes);
        }
        int waiting_non_ul_prefills = 0;
        for (const auto& [_, r] : engine->reqs) {
            if (prefill_waiting(r) && !ds41::ultralong::is_ultralong(static_cast<int32_t>(r.prompt.size()))) {
                ++waiting_non_ul_prefills;
            }
        }
        const bool any_live_stream = !elig_ids.empty() || !just_prefilled.empty();
        if (!elig_ids.empty() &&
            psl::should_defer_decode_for_burst(
                burst_drain_enabled,
                slice.active(),
                hold_prefill,
                next_chunk_is_ultralong(),
                engine->ultralong_cadence.pending_decode_steps,
                ran_prefill_passes,
                waiting_non_ul_prefills,
                slice.prefill_burst_passes)) {
            elig_ids.clear();
        } else if (!any_live_stream && waiting_non_ul_prefills < psl::kBurstMinWaiting) {
            slice.prefill_burst_passes = 0;
        }
    }

    const int pre_partition_elig_count = static_cast<int>(elig_ids.size());
    bool glp_decode_mixed = false;
    // Dual-model GLP decode class partitioning: keep every decode step 100% homogeneous in GLP
    // class (`glp=0` stock OR `glp=1` steered) with fair round-robin alternation when both classes
    // have runnable streams. Homogeneous batches incur zero overhead; stock steps execute 0 GLP hooks.
    const bool step_decode_glp = ds41::dual_glp::partition_homogeneous_glp_batch(
        elig_ids,
        [&](uint64_t req_id) noexcept { return engine->reqs.at(req_id).glp_active; },
        engine->glp_rr_prefer_steered,
        &glp_decode_mixed);
    const uint32_t decode_glp_fwd_flag =
        (engine->tp4_runtime.glp_loaded_active() && !step_decode_glp) ? kFwdFlagGlpDisable : 0u;
    ds41::runtime::Ds41Tp4Runtime::StepGlpGuard decode_glp_guard(&engine->tp4_runtime, step_decode_glp);

    // DS41_KV_VMM decode-time lockstep top-up: because submit() reserves physical slabs only for
    // prompt + bounded cushion (4,096 tokens), verify mapped free pages cover all active prefill
    // prompts + this decode batch before committing any mutation. Fast path is a single comparison;
    // when crossing into unmapped slabs, grows lockstep (or evicts parked slots), and if physical
    // RAM truly reaches the MemAvailable floor mid-decode, escalates cleanly (no-wide -> K=0 ->
    // finish_reason=length with lockstep slot release) so no rank ever OOMs or desyncs.
    bool vmm_tight_no_wide = false;
    bool vmm_tight_force_k0 = false;
    int  decode_vmm_prefill_reserved = 0;
    if (engine->kv_vmm_enabled && engine->use_tp4_runtime && !elig_ids.empty()) {
        const auto& vmm_pool = engine->tp4_runtime.kv_pool();
        const int vmm_max_model_len = engine->cfg.max_model_len
            ? static_cast<int>(engine->cfg.max_model_len) : ds41::kMaxCtx;
        const int ord_rows_cap = engine->edit_copy_cfg.long_enabled()
            ? std::max(ds41::kv_vmm::kDecodeVmmOrdinaryStepRows,
                       std::min(ds41::staged_swa::kMaxCopyKLong + 1,
                                std::min(engine->decode_max_m, engine->max_prefill_chunk)))
            : ds41::kv_vmm::kDecodeVmmOrdinaryStepRows;
        const bool wide_may_run =
            engine->wide_verify_cfg.enabled() && engine->tp4_runtime.wide_verify_ready() &&
            engine->batch_invariant_exact && engine->spec_k > 0 && !nvme_offload_active_locked(engine);
        const int init_rows_cap = wide_may_run
            ? std::max(ord_rows_cap, std::min<int>({
                  engine->wide_verify_cfg.max_m,
                  engine->tp4_runtime.wide_row_cap(),
                  ds41::wide_verify::kWideMaxRows}))
            : ord_rows_cap;

        struct DecodeVmmOps {
            ds41_engine_t* eng;
            const ds41::runtime::Ds41KvPool& pool;
            std::vector<uint64_t>& elig;
            std::vector<ds41_step_token_t>& produced_out;
            int max_model_len;

            int free_mapped() const noexcept { return pool.free_mapped_pages(); }
            int prefill_reserved() const noexcept {
                int pages = 0;
                for (const auto& [_, q] : eng->reqs) {
                    if (!q.cancelled && !q.faulted() &&
                        q.prefill_done < static_cast<int32_t>(q.prompt.size())) {
                        pages += ds41::kv_growth_pages(pool, q.slot_id, static_cast<int>(q.prompt.size()));
                    }
                }
                const auto& s = eng->slice;
                if (s.active()) {
                    for (const auto& p : s.parts) {
                        const size_t first = static_cast<size_t>(p.first), behind = first + static_cast<size_t>(p.rows);
                        const int32_t slot = s.slot_ids[first];
                        if (std::any_of(eng->reqs.begin(), eng->reqs.end(), [slot](const auto& kv) {
                                return !kv.second.cancelled && !kv.second.faulted() &&
                                       kv.second.slot_id == slot &&
                                       kv.second.prefill_done < static_cast<int32_t>(kv.second.prompt.size());
                            })) continue;
                        if (behind < s.slot_ids.size() && s.slot_ids[behind] == slot) continue;
                        pages += ds41::kv_growth_pages(pool, slot, s.positions[first] + p.rows);
                    }
                }
                return pages;
            }
            int decode_step_pages(int rows_cap) const noexcept {
                int pages = 0;
                for (uint64_t id : elig) {
                    const auto& r = eng->reqs.at(id);
                    const int max_end = static_cast<int>(std::min<uint64_t>(
                        static_cast<uint64_t>(max_model_len),
                        static_cast<uint64_t>(r.prompt.size()) +
                            static_cast<uint64_t>(std::max<int32_t>(0, r.params.max_tokens))));
                    pages += ds41::kv_growth_pages(pool, r.slot_id, std::min(max_end, r.next_pos + rows_cap));
                }
                return pages;
            }
            int cushion_pages() const noexcept {
                ds41::KvAdmissionBudget active_b;
                reserve_active_kv_budget_locked(eng, &pool, active_b);
                return active_b.vmm_pages;
            }
            bool flush_before_sync() {
                if (!flush_pending_async_checkpoint_locked(eng)) return false;
                if (eng->cluster.has_pending_truncate() && !eng->cluster.flush_pending_truncate()) return false;
                return true;
            }
            ds41::kv_vmm::Ensure grow(int hard_need, int extra_reserve) {
                bool vmm_fatal = false;
                const bool ok = ensure_kv_vmm_pages_lockstep_locked(
                    eng, hard_need, extra_reserve, /*keep_slot=*/-1, /*allow_evict=*/true, &vmm_fatal);
                if (vmm_fatal) return ds41::kv_vmm::Ensure::kFatal;
                return ok ? ds41::kv_vmm::Ensure::kOk : ds41::kv_vmm::Ensure::kShort;
            }
            int finish_one_victim() {
                size_t best_idx = elig.size();
                int32_t best_gen = -1;
                uint64_t best_id = 0ULL;
                for (size_t i = 0; i < elig.size(); ++i) {
                    const uint64_t id = elig[i];
                    const auto& r = eng->reqs.at(id);
                    const int max_end = static_cast<int>(std::min<uint64_t>(
                        static_cast<uint64_t>(max_model_len),
                        static_cast<uint64_t>(r.prompt.size()) +
                            static_cast<uint64_t>(std::max<int32_t>(0, r.params.max_tokens))));
                    const int need1 = ds41::kv_growth_pages(pool, r.slot_id, std::min(max_end, r.next_pos + 1));
                    if (need1 <= 0) continue;
                    if (best_idx == elig.size() || r.generated > best_gen ||
                        (r.generated == best_gen && id > best_id)) {
                        best_idx = i;
                        best_gen = r.generated;
                        best_id  = id;
                    }
                }
                if (best_idx == elig.size()) return 0;
                auto& vr = eng->reqs.at(best_id);
                const int32_t gen = vr.generated;
                const int32_t pos = vr.next_pos;
                vr.resume_no_park = true; // release physical pages immediately under OOM floor
                produced_out.push_back({best_id, ds41::kEosTokenId, 1, 2, 0, 0});
                std::fprintf(stderr,
                    "[ds41_kv_vmm] req=%llu reached MemAvailable floor mid-decode (pos=%d, generated=%d); "
                    "ending cleanly with finish_reason=length\n",
                    static_cast<unsigned long long>(best_id), pos, gen);
                if (finish_request_tp4_locked(eng, best_id) != DS41_OK) return -1;
                elig.erase(elig.begin() + static_cast<std::ptrdiff_t>(best_idx));
                refresh_slot_metrics_locked(eng);
                return 1;
            }
        } vmm_ops{engine, vmm_pool, elig_ids, produced, vmm_max_model_len};

        const auto vmm_plan = ds41::kv_vmm::ensure_decode_vmm_pages(vmm_ops, init_rows_cap, ord_rows_cap);
        if (vmm_plan.outcome == ds41::kv_vmm::DecodeVmmOutcome::kFatal) {
            return DS41_ERR_INTERNAL;
        }
        vmm_tight_no_wide = vmm_plan.no_wide();
        vmm_tight_force_k0 = vmm_plan.force_k0();
        decode_vmm_prefill_reserved = vmm_ops.prefill_reserved();
    }

    const auto trace_t0 = std::chrono::steady_clock::now(); // DS41_SPEC_TRACE
    using RowBudget = ds41::GlobalScoredPrefixBudget;
    static_assert(RowBudget::kVerifyRows == ds41::runtime::kDecodeGraphMaxM);
    int active_decode = static_cast<int>(elig_ids.size());
    // Capture live concurrency BEFORE microbatch partitioning for C=1 adaptive depth & PLD gating.
    int live_request_count = 0;
    for (const auto& kv : engine->reqs) {
        if (!kv.second.cancelled && !kv.second.faulted()) ++live_request_count;
    }
    struct DecodeCostNote { // feeds the slice planner; timing never reaches a worker
        PrefillSliceRun* run;
        int carry_burst_passes = 0; // passes waited by newly active streams excluded from this decode step
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ds41::decode_turns::Turns* turns = nullptr;
        const bool* committed = nullptr; // false: the step failed before it changed anything and is tried again
        ~DecodeCostNote() {
            if (!run) return;
            run->last_decode = std::chrono::steady_clock::now();
            run->decode_steps++;
            run->prefill_burst_passes = carry_burst_passes;
            const double ms = std::chrono::duration<double, std::milli>(run->last_decode - t0).count();
            run->cost.note_decode(ms);
            run->share.note_decode(ms);
            if (turns && *committed) turns->note_step(ms);
        }
    } decode_cost_note{active_decode > 0 ? &slice : nullptr, newly_active_wait_passes};
    const bool use_spec_eagle3 = (engine->spec_k > 0) && engine->tp4_runtime.has_eagle3();
    const bool dspark_ready = (engine->spec_k > 0) && !use_spec_eagle3 && engine->tp4_runtime.has_dspark();
    const bool use_spec_copy_only =
        (engine->spec_k > 0) && !use_spec_eagle3 && !dspark_ready && engine->copy_draft_enabled;
    // Pass 19A + Concurrent Unification: resolve verify mode and BINV exact-BV guard BEFORE K=0 crossover
    // so stochastic exact Block/Token requests never switch RNG trajectories across batch sizes.
    const auto step_verify_mode = ds41::bverify::resolve_step_verify_mode(
        engine->spec_verify_policy, static_cast<int32_t>(elig_ids.size()));
    const bool binv_exact = engine->batch_invariant_exact;
    const bool binv_exact_bv_step =
        binv_exact && (step_verify_mode != ds41::bverify::SpecVerifyMode::Gumbel);
    const bool exact_bv_engine_ok =
        binv_exact_bv_step && dspark_ready && (engine->spec_gcouple > 0.0);
    bool any_exact_bv_elig = false;
    if (exact_bv_engine_ok) {
        for (uint64_t id : elig_ids) {
            const auto& r = engine->reqs.at(id);
            const ds41::SampleParams sp_req{r.params.seed, r.params.temperature, r.params.top_p, r.params.top_k};
            if (!r.checks_tokens() && ds41::bverify::can_use_exact_verify(step_verify_mode, sp_req, engine->spec_gcouple)) {
                any_exact_bv_elig = true;
                break;
            }
        }
    }
    // Stage A3 / Stage B / RC2-3 selective multi-slot linear wide speculative verification
    // (DS41_WIDE_VERIFY_MAX_M > 0, default 2048 on W=4, 0 on W=1..3; B = 1..max_slots, M = 193..2,048).
    // Uses `plan_selective_wide_admission` so ineligible slots (grammar/vision/non-Gumbel) do not
    // veto eligible copy winners, and weak single matches do not hijack mixed waves away from
    // DSpark neural drafting; any remaining ordinary slots run in the same step (zero starvation).
    bool wide_step_handled = false;
    if (!vmm_tight_no_wide && engine->wide_verify_cfg.enabled() && engine->tp4_runtime.wide_verify_ready() &&
        engine->batch_invariant_exact && engine->spec_k > 0 && !any_exact_bv_elig &&
        !nvme_offload_active_locked(engine) && !elig_ids.empty()) {
        const int max_model_len = engine->cfg.max_model_len
            ? static_cast<int>(engine->cfg.max_model_len)
            : ds41::kMaxCtx;
        const size_t B = elig_ids.size();
        const int32_t wide_batch_cap = std::max(engine->max_prefill_chunk, engine->tp4_runtime.wide_row_cap());
        const int32_t slice_row_cap = engine->slice.active()
            ? ds41::prefill_slice::kForeignRows
            : ds41::wide_verify::kWideMaxRows;
        const int32_t dspark_tap_cap =
            (engine->tp4_runtime.has_dspark() && engine->tp4_runtime.batch_tap_capacity() > 0)
                ? engine->tp4_runtime.batch_tap_capacity()
                : ds41::wide_verify::kWideMaxRows;
        const int32_t wide_max_m = std::min({
            engine->wide_verify_cfg.max_m,
            engine->tp4_runtime.wide_row_cap(),
            wide_batch_cap,
            slice_row_cap,
            dspark_tap_cap,
            ds41::wide_verify::kWideMaxRows,
        });
        bool any_prefill_pending = false;
        for (const auto& kv : engine->reqs) {
            const auto& rq = kv.second;
            if (!rq.cancelled && !rq.faulted() &&
                (rq.exact_prefix_hit_pending_sample || rq.prefill_done < static_cast<int32_t>(rq.prompt.size()))) {
                any_prefill_pending = true;
                break;
            }
        }
        if (wide_max_m >= ds41::wide_verify::kWideMinProdRows && !any_prefill_pending) {
            ds41::wide_verify::WideAdmissionInput wadmit{};
            wadmit.wide_max_m           = wide_max_m;
            wadmit.wide_run_cap         = engine->tp4_runtime.wide_run_cap();
            wadmit.ordinary_row_cap     = std::min(engine->decode_max_m, engine->max_prefill_chunk);
            wadmit.ordinary_graph_max_m = engine->active_graph_max_m;
            const bool ordinary_copy_active =
                B >= 2u &&
                (engine->edit_copy_cfg.several(static_cast<int>(B)) ||
                 engine->edit_copy_cfg.ordinary_preview_eligible(static_cast<int>(B)));
            wadmit.ordinary_copy_cap    = ordinary_copy_active
                ? std::min(engine->edit_copy_cfg.max_k, ds41::wide_verify::kWideOrdinarySlotDraftCap)
                : 0;
            wadmit.eligible.assign(B, 0u);
            wadmit.room_k.assign(B, 0);
            wadmit.raw_k.assign(B, 0);
            wadmit.expected_k.assign(B, 0.0);
            std::vector<size_t>  prop_offs(B + 1u, 0u);
            std::vector<int32_t> all_prop_toks;
            uint8_t slot_from_edit_copy[ds41::kMaxSlots]{};
            const int32_t max_draft_per_slot = std::min(
                wide_max_m - 1,
                ds41::edit_copy::EditCopy::kWideMaxCap);
            dsc.wide_prop_toks.resize(static_cast<size_t>(max_draft_per_slot));
            dsc.wide_prop_probs.resize(static_cast<size_t>(max_draft_per_slot));
            dsc.wide_prop_whys.resize(static_cast<size_t>(max_draft_per_slot));
            std::vector<int32_t> pld_tmp_toks;

            const ds41::c1::C1EligibilityInput wide_c1_elig_in{
                /*c1_enabled=*/true,
                binv_exact,
                live_request_count,
                static_cast<int>(elig_ids.size()),
                dspark_ready,
                use_spec_eagle3,
                engine->spec_verify_policy
            };
            const bool wide_c1_copy_sampler_ok = (B == 1u) && [&]() {
                const auto& r0 = engine->reqs.at(elig_ids[0]);
                return ds41::c1::is_pld_sampler_eligible(
                    binv_exact, engine->spec_verify_policy, engine->c1_adapt_cfg.pld_stochastic,
                    r0.params.temperature, r0.params.top_p, r0.params.top_k);
            }();
            const bool wide_c1_long_copy_eligible =
                engine->edit_copy_cfg.long_enabled() &&
                (pre_partition_elig_count == 1) &&
                wide_c1_copy_sampler_ok &&
                ds41::c1::is_c1_controller_eligible(wide_c1_elig_in);
            int32_t reachable_ordinary_k = ds41::kv_layout::kMaxCopyK;
            if (wide_c1_long_copy_eligible) {
                const int32_t raw_ord_cap = std::min(
                    engine->edit_copy_cfg.max_k,
                    std::min(engine->decode_max_m, engine->max_prefill_chunk) - 1);
                reachable_ordinary_k = ds41::staged_swa::snap_long_copy_k(raw_ord_cap, raw_ord_cap);
            }

            const auto& wide_kv_pool = engine->tp4_runtime.kv_pool();
            const int32_t avail_kv_pages = std::max<int32_t>(0, wide_kv_pool.free_mapped_pages());

            for (size_t i = 0; i < B; ++i) {
                auto& r = engine->reqs.at(elig_ids[i]);
                const bool sampler_ok =
                    !r.checks_tokens() &&
                    (r.params.temperature <= 0.0f || step_verify_mode == ds41::bverify::SpecVerifyMode::Gumbel);
                const int32_t room = std::min(max_model_len - r.next_pos, r.params.max_tokens - r.generated);
                bool slot_ok =
                    !r.cancelled && !r.faulted() && sampler_ok && !r.has_vision && r.images.empty() &&
                    r.slot_id >= 0 && wide_kv_pool.slot_wide_eligible(r.slot_id) &&
                    room >= 1;
                int32_t kv_room_k = -1;
                if (slot_ok) {
                    int32_t cur_pages[ds41::wide_verify::kWideNumKvSources];
                    for (int src = 0; src < ds41::wide_verify::kWideNumKvSources; ++src) {
                        cur_pages[src] = wide_kv_pool.slot_page_count(r.slot_id, src);
                    }
                    const int32_t cow_pages = wide_kv_pool.slot_cow_tail_pages(r.slot_id);
                    const int32_t slot_kv_budget = avail_kv_pages - cow_pages;
                    kv_room_k = (slot_kv_budget >= 0)
                        ? ds41::wide_verify::max_wide_k_for_free_kv_pages(
                              r.next_pos, std::min(room - 1, max_draft_per_slot), cur_pages, slot_kv_budget)
                        : -1;
                    if (kv_room_k < 0) slot_ok = false;
                }
                if (slot_ok) {
                    wadmit.eligible[i] = 1u;
                    int32_t rk = kv_room_k;
                    bool direct_probe = false;
                    bool reenter_probe = false;
                    bool strong_anchor = false;
                    const int32_t base_solo_cap = (B == 1u)
                        ? r.wide_solo_streak.effective_solo_cap(
                              wide_max_m, reachable_ordinary_k, any_prefill_pending, false)
                        : 0;
                    const bool can_try_direct = (B == 1u && base_solo_cap == 0) &&
                        r.wide_solo_streak.may_try_direct(
                            wide_max_m, any_prefill_pending, false, reachable_ordinary_k);
                    const bool can_try_reenter = (B == 1u && base_solo_cap == 0 && !can_try_direct) &&
                        r.wide_solo_streak.may_reenter_after_edit(
                            wide_max_m, any_prefill_pending, false);
                    if (B == 1u && base_solo_cap == 0 && r.edit_copy &&
                        (can_try_direct || can_try_reenter)) {
                        // Catch up freshly committed tokens (bounded cost) before checking
                        // active transforms and probing direct/re-entry deep solo.
                        ds41::edit_copy::catch_up_bounded(
                            r.edit_copy, ds41::edit_copy::kChatsLearnMost);
                    }
                    const bool ec_xform_pre = ds41::edit_copy::has_active_transform(r.edit_copy);
                    if (B == 1u) {
                        if (base_solo_cap > 0) {
                            rk = std::min(rk, base_solo_cap);
                        } else if (r.wide_solo_streak.may_try_direct(
                                       wide_max_m, any_prefill_pending, ec_xform_pre, reachable_ordinary_k) &&
                                   (r.edit_copy != nullptr || r.pld_index != nullptr)) {
                            direct_probe = true;
                            rk = std::min(rk, r.wide_solo_streak.effective_solo_cap(
                                wide_max_m, reachable_ordinary_k, any_prefill_pending, true));
                        } else if (r.wide_solo_streak.may_reenter_after_edit(
                                       wide_max_m, any_prefill_pending, ec_xform_pre) &&
                                   (r.edit_copy != nullptr || r.pld_index != nullptr)) {
                            reenter_probe = true;
                            rk = std::min(rk, r.wide_solo_streak.effective_solo_cap(
                                wide_max_m, reachable_ordinary_k, any_prefill_pending, false, true));
                        } else {
                            rk = 0;
                        }
                    } else if (B >= 2u && r.wide_multi_backoff.consume_cooldown_on_multi_step()) {
                        rk = 0;
                    }
                    wadmit.room_k[i] = rk;
                    const bool multi_prior_phase_only = (B >= 2u);
                    int pld_k = 0;
                    int pld_mlen = 0;
                    if (rk > 0 && r.pld_index) {
                        pld_tmp_toks.resize(static_cast<size_t>(rk));
                        pld_k = multi_prior_phase_only
                            ? r.pld_index->propose_long_before(
                                  pld_tmp_toks.data(), rk, pld_mlen, r.pld_index->phase_boundary())
                            : r.pld_index->propose_long(pld_tmp_toks.data(), rk, pld_mlen);
                        if (multi_prior_phase_only && pld_mlen < 40) {
                            pld_k = 0;
                            pld_mlen = 0;
                        }
                        if ((direct_probe || reenter_probe) && !r.edit_copy && pld_mlen >= 16) strong_anchor = true;
                    }
                    int raw_edit_k = 0;
                    bool edit_confirmed = false;
                    bool edit_had_confirmed = false;
                    bool edit_transformed = ec_xform_pre;
                    if (rk > 0 && r.edit_copy) {
                        raw_edit_k = ds41::edit_copy::draft_wide(
                            r.edit_copy, dsc.wide_prop_toks.data(), dsc.wide_prop_probs.data(), rk,
                            dsc.wide_prop_whys.data(), nullptr, 0, multi_prior_phase_only);
                        edit_confirmed     = ds41::edit_copy::has_confirmed_wide_copy(r.edit_copy);
                        edit_had_confirmed = ds41::edit_copy::has_prior_confirmed_copy(r.edit_copy);
                        edit_transformed   = ds41::edit_copy::has_active_transform(r.edit_copy);
                        if ((direct_probe || reenter_probe) && edit_confirmed) strong_anchor = true;
                    }
                    auto choice = ds41::wide_verify::select_wide_proposal(
                        dsc.wide_prop_probs.data(), dsc.wide_prop_whys.data(),
                        raw_edit_k, edit_confirmed, edit_transformed, pld_k, pld_mlen,
                        0.05f, edit_had_confirmed);
                    if ((direct_probe || reenter_probe) &&
                        (!strong_anchor || edit_transformed ||
                         choice.prop_k < ds41::wide_verify::WideSoloStreak::kDirectMinPropK ||
                         choice.expected_useful < ds41::wide_verify::WideSoloStreak::kDirectMinExpectedUseful)) {
                        choice = {};
                    }
                    const int32_t prop_k = choice.prop_k;
                    if (r.slot_id >= 0 && r.slot_id < ds41::kMaxSlots) {
                        slot_from_edit_copy[r.slot_id] =
                            (choice.source == ds41::wide_verify::WideProposalSource::kEditCopy) ? 1u : 0u;
                    }
                    const int32_t* prop_ptr =
                        (choice.source == ds41::wide_verify::WideProposalSource::kPld)
                            ? pld_tmp_toks.data()
                            : dsc.wide_prop_toks.data();
                    wadmit.raw_k[i]      = prop_k;
                    wadmit.expected_k[i] = choice.expected_useful;
                    if (prop_k > 0) {
                        all_prop_toks.insert(all_prop_toks.end(), prop_ptr, prop_ptr + prop_k);
                    }
                }
                prop_offs[i + 1u] = all_prop_toks.size();
            }

            const auto wadm_plan = ds41::wide_verify::plan_selective_wide_admission(wadmit);
            if (wadm_plan.use_wide) {
                const size_t W = wadm_plan.wide_indices.size();
                std::vector<uint64_t> raw_wide_ids(W);
                std::vector<int32_t>  raw_wide_slots(W);
                std::vector<ds41::wide_verify::WidePlanCandidate> cands(W);
                for (size_t k = 0; k < W; ++k) {
                    const size_t orig_i = wadm_plan.wide_indices[k];
                    raw_wide_ids[k] = elig_ids[orig_i];
                    const auto& r = engine->reqs.at(raw_wide_ids[k]);
                    raw_wide_slots[k] = r.slot_id;
                    const ds41::SampleParams sp_req = row_params(engine, r, r.params.seed);
                    auto& cand = cands[k];
                    cand.slot          = r.slot_id;
                    cand.base          = r.next_pos;
                    cand.last_token    = r.last_token;
                    cand.model_len     = max_model_len;
                    cand.max_tokens    = r.params.max_tokens;
                    cand.generated     = r.generated;
                    cand.reset_epoch   = engine->tp4_runtime.kv_pool().slot_reset_epoch(r.slot_id);
                    cand.proposals     = (wadm_plan.alloc_k[k] > 0) ? (all_prop_toks.data() + prop_offs[orig_i]) : nullptr;
                    cand.proposed_k    = wadm_plan.alloc_k[k];
                    cand.sample_params = {sp_req.seed, sp_req.temperature, sp_req.top_p, sp_req.top_k, 0};
                    cand.ignore_eos    = r.ignore_eos;
                    cand.eos_token     = ds41::kEosTokenId;
                }

                ds41::wide_verify::WidePlanLimits wlim{};
                wlim.wide_cap         = wide_max_m;
                wlim.max_batch_tokens = wide_batch_cap;
                wlim.max_runs         = engine->tp4_runtime.wide_run_cap();
                wlim.max_slots        = static_cast<int32_t>(engine->cfg.max_slots);
                wlim.vocab_size       = ds41::kVocabSize;
                wlim.model_len        = max_model_len;
                wlim.min_rows         = ds41::wide_verify::kWideMinProdRows;

                ds41::wide_verify::WidePlan wplan{};
                std::vector<uint64_t> wide_ids;
                std::string perr;
                const bool wplan_ok =
                    ds41::wide_verify::build_wide_plan(cands, wlim, wplan, &perr, /*sort_slot_major=*/true) &&
                    wplan.runs.size() == W;
                const bool walign_ok = wplan_ok &&
                    ds41::wide_verify::align_wide_req_ids_to_plan(raw_wide_ids, raw_wide_slots, wplan, wide_ids);
                if (wplan_ok && !walign_ok) {
                    std::fprintf(stderr,
                                 "[ds41_engine] wide_verify req/slot alignment failed for %zu runs; falling back to ordinary decode\n",
                                 W);
                }
                bool wkv_ok = walign_ok;
                if (wkv_ok) {
                    std::vector<int32_t> plan_cur_pages(W * static_cast<size_t>(ds41::wide_verify::kWideNumKvSources), 0);
                    std::vector<int32_t> plan_cow_pages(W, 0);
                    for (size_t k = 0; k < W; ++k) {
                        const int32_t sl = wplan.runs[k].slot;
                        plan_cow_pages[k] = wide_kv_pool.slot_cow_tail_pages(sl);
                        for (int src = 0; src < ds41::wide_verify::kWideNumKvSources; ++src) {
                            plan_cur_pages[k * static_cast<size_t>(ds41::wide_verify::kWideNumKvSources) + static_cast<size_t>(src)] =
                                wide_kv_pool.slot_page_count(sl, src);
                        }
                    }
                    int32_t needed_kv_pages = 0;
                    wkv_ok = ds41::wide_verify::wide_plan_fits_free_kv_pages(
                        wplan, plan_cur_pages.data(), avail_kv_pages,
                        0, &needed_kv_pages, plan_cow_pages.data());
                    if (!wkv_ok) {
                        static uint64_t s_wide_kv_defer_logs = 0u;
                        ++s_wide_kv_defer_logs;
                        if (s_wide_kv_defer_logs <= 4u || (s_wide_kv_defer_logs & 63u) == 0u) {
                            std::fprintf(stderr,
                                         "[ds41_engine] wide_verify deferred (#%llu): runs=%zu rows=%d needs %d mapped KV pages (%d free)\n",
                                         static_cast<unsigned long long>(s_wide_kv_defer_logs),
                                         W, wplan.total_rows, needed_kv_pages, avail_kv_pages);
                        }
                    }
                }
                if (wkv_ok) {
                    StepProfileStats* dp = engine->decode_prof.enabled ? &engine->decode_prof : nullptr;
                    if (dp) {
                        engine->cluster.set_profiler(dp);
                        engine->engram_store.set_profiler(dp);
                    }
                    auto t_w0 = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    const uint64_t tx_seq = ++engine->wide_verify_seq;
                    const uint32_t wire_flags =
                        ds41::wide_verify::kWideFwdFlagHasSampleParams |
                        (engine->tp4_runtime.has_dspark() ? ds41::wide_verify::kWideFwdFlagCaptureTaps : 0u) |
                        (decode_glp_fwd_flag ? ds41::wide_verify::kWideFwdFlagGlpDisable : 0u);

                    produced.reserve(produced.size() + static_cast<size_t>(wplan.total_rows));
                    finished_ids.reserve(finished_ids.size() + W);

                    if (engine->cluster.is_active()) {
                        auto tb = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (!engine->cluster.broadcast_wide_forward(wplan, tx_seq, wire_flags)) {
                            abort_cluster_fatal_locked(engine);
                            return DS41_ERR_INTERNAL;
                        }
                        if (dp) dp->ctrl_bcast_ms += StepProfileStats::ms_since(tb);
                    }
                    record_slot_history_locked(
                        engine, wplan.row_slots.data(), wplan.row_tokens.data(),
                        wplan.row_positions.data(), wplan.total_rows);
                    start_wide_engram_prefetch_locked(engine, wplan);
                    ExternalEngramStore::PrefetchScopeGuard pf_guard{&engine->engram_store};
                    if (engine->cluster.is_active()) pf_guard.enable_nonblocking_abort();

                    engine->step_committed_mutation = true;
                    for (uint64_t req_id : wide_ids) {
                        engine->reqs.at(req_id).stepped = true;
                    }
                    ds41::runtime::ForwardOutput fout{};
                    std::string ferr;
                    auto tf = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (!engine->tp4_runtime.wide_begin_and_forward(wplan, tx_seq, wire_flags, &fout, &ferr)) {
                        std::fprintf(stderr, "[ds41_engine] rank=0 wide_begin_and_forward failed: %s\n", ferr.c_str());
                        abort_cluster_fatal_locked(engine);
                        produced.clear();
                        return DS41_ERR_INTERNAL;
                    }
                    pf_guard.abort_nonblocking = false;
                    engine->cluster.note_collective_sync();
                    if (dp) dp->target_forward_ms += StepProfileStats::ms_since(tf);
                    if (static_cast<int32_t>(fout.sampled.size()) < wplan.total_rows) {
                        abort_cluster_fatal_locked(engine);
                        produced.clear();
                        return DS41_ERR_INTERNAL;
                    }

                    dsc.wide_draws.resize(static_cast<size_t>(wplan.total_rows));
                    dsc.wide_faults.resize(static_cast<size_t>(wplan.total_rows));
                    for (int32_t j = 0; j < wplan.total_rows; ++j) {
                        const auto& s = fout.sampled[static_cast<size_t>(j)];
                        dsc.wide_draws[static_cast<size_t>(j)]  = s.token_id;
                        dsc.wide_faults[static_cast<size_t>(j)] = s.faulted() ? 1u : 0u;
                    }

                    std::vector<ds41::wide_verify::WideBatchSlotMeta> slot_meta(W);
                    for (size_t k = 0; k < W; ++k) {
                        const auto& r = engine->reqs.at(wide_ids[k]);
                        slot_meta[k] = {
                            r.generated, r.params.max_tokens, max_model_len,
                            ds41::kVocabSize, ds41::kEosTokenId, r.ignore_eos, r.cancelled,
                        };
                    }
                    const auto bacc = ds41::wide_verify::evaluate_wide_batch_acceptance(
                        wplan, slot_meta, dsc.wide_draws.data(), dsc.wide_faults.data());

                    const bool is_abort = bacc.batch_all_abort;
                    const uint32_t fin_flags = is_abort ? ds41::wide_verify::kWideFinishFlagAbort : 0u;
                    if (engine->cluster.is_active()) {
                        auto tb = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (!engine->cluster.broadcast_wide_finish(
                                tx_seq, fin_flags, bacc.finish_items.data(), bacc.finish_items.size())) {
                            abort_cluster_fatal_locked(engine);
                            produced.clear();
                            return DS41_ERR_INTERNAL;
                        }
                        if (dp) dp->ctrl_bcast_ms += StepProfileStats::ms_since(tb);
                    }
                    if (!engine->tp4_runtime.wide_finish_transaction(
                            tx_seq, is_abort, bacc.finish_items.data(), bacc.finish_items.size(), &ferr)) {
                        std::fprintf(stderr, "[ds41_engine] rank=0 wide_finish_transaction failed: %s\n", ferr.c_str());
                        abort_cluster_fatal_locked(engine);
                        produced.clear();
                        return DS41_ERR_INTERNAL;
                    }

                    for (size_t k = 0; k < W; ++k) {
                        const uint64_t req_id = wide_ids[k];
                        auto& r = engine->reqs.at(req_id);
                        const auto& acc = bacc.results[k];
                        truncate_slot_history_locked(engine, r.slot_id, acc.next_seq_len);

                        if (acc.stop_reason == ds41::wide_verify::WideStopReason::kFault) {
                            r.fault = ds41::numeric_guard::Fault::kNonFinite;
                            std::fprintf(stderr, "[ds41_engine] numerical fault rank=0 req=%llu slot=%d row=%d: wide request quarantined\n",
                                         static_cast<unsigned long long>(req_id), r.slot_id, acc.fault_row);
                            continue;
                        }
                        for (size_t j = 0; j < acc.emitted.size(); ++j) {
                            const int32_t tok = acc.emitted[j];
                            r.generated++;
                            r.on_committed_token(tok);
                            if (r.spec_state.local_tage_ras) {
                                r.spec_state.local_tage_ras->on_tokens_committed(0, &tok, 1u);
                            } else if (engine->tage_ras) {
                                engine->tage_ras->on_tokens_committed(r.slot_id, &tok, 1u);
                            }
                            const bool is_last = (j + 1u == acc.emitted.size());
                            const bool done = is_last && acc.stopped;
                            const uint8_t reason = done
                                ? (acc.stop_reason == ds41::wide_verify::WideStopReason::kEos ? 1u : 2u)
                                : 0u;
                            const uint8_t from_copy =
                                (static_cast<int32_t>(j) < acc.matched_proposals) ? 1u : 0u;
                            produced.push_back({req_id, tok, static_cast<uint8_t>(done ? 1 : 0), reason, from_copy, 0});
                        }
                        if (!acc.emitted.empty()) {
                            r.emit_rate.observe(static_cast<int>(acc.emitted.size()));
                            if (!acc.stopped) post_commit_edit_copy_catchup_locked(engine, r);
                        }
                        if (acc.keep > 0) {
                            r.next_pos           = acc.next_seq_len;
                            r.last_token         = acc.next_root;
                            r.last_accepted_drafts = acc.matched_proposals;
                            r.last_prefix_hits   = acc.matched_proposals;
                            const int32_t proposed_k = std::max<int32_t>(0, wplan.runs[k].count - 1);
                            r.wide_solo_streak.observe_wide_outcome(proposed_k, acc.matched_proposals);
                            if (B >= 2u) {
                                const bool from_ec =
                                    (r.slot_id >= 0 && r.slot_id < ds41::kMaxSlots) &&
                                    (slot_from_edit_copy[r.slot_id] != 0u);
                                r.wide_multi_backoff.record_multi_outcome(
                                    proposed_k, acc.matched_proposals, from_ec);
                            }
                        }
                        if (acc.stopped && acc.stop_reason != ds41::wide_verify::WideStopReason::kCancelled) {
                            if (engine->end_early_enabled) {
                                if (finish_request_tp4_locked(engine, req_id) != DS41_OK) return DS41_ERR_INTERNAL;
                            } else {
                                finished_ids.push_back(req_id);
                            }
                        }
                    }

                    if (bacc.total_emitted > 0) {
                        engine->metrics.emitted_tokens_total += static_cast<uint64_t>(bacc.total_emitted);
                    }
                    if (dp) {
                        dp->step_total_ms += StepProfileStats::ms_since(t_w0);
                        dp->decode_steps++;
                        dp->decode_m_sum += static_cast<uint64_t>(wplan.total_rows);
                        dp->decode_out_sum += static_cast<uint64_t>(bacc.total_emitted);
                        const auto gstats = engine->tp4_runtime.decode_graph_stats();
                        dp->maybe_flush_decode(&gstats);
                    }
                    wide_step_handled = true;
                    if (wadm_plan.ordinary_indices.empty()) {
                        elig_ids.clear();
                        active_decode = 0;
                    } else {
                        // Stream committed wide tokens immediately before running the ordinary subwave.
                        publish_early_locked(engine, produced);
                        std::vector<uint64_t> rem_ids;
                        rem_ids.reserve(wadm_plan.ordinary_indices.size());
                        for (size_t orig_i : wadm_plan.ordinary_indices) {
                            rem_ids.push_back(elig_ids[orig_i]);
                        }
                        elig_ids = std::move(rem_ids);
                        active_decode = static_cast<int>(elig_ids.size());
                        live_request_count = 0;
                        for (const auto& kv : engine->reqs) {
                            if (!kv.second.cancelled && !kv.second.faulted()) ++live_request_count;
                        }
                    }
                }
            }
        }
    }

    // Under BINV=1 + exact Block/Token verification with eligible stochastic requests, partition
    // oversized batches (at ANY concurrency, including C<=16 under small max_prefill_chunk!) via
    // fair round-robin microbatching so every admitted request keeps its full independent proposal
    // depth (neural + dynamic K + wide-copy/stoch-SAM) and full blk>=5 DSpark context.
    if (any_exact_bv_elig) {
        int bv_vlim = std::min(
            engine->max_prefill_chunk,
            std::min(engine->decode_max_m, engine->tp4_runtime.logits_buf_rows()));
        if (nvme_offload_active_locked(engine)) { // the rows of the split decode path (the governor below is off)
            bv_vlim = std::min(bv_vlim, std::max(1, static_cast<int>(engine->tp4_runtime.tp2_split_decode_row_limit())));
        }
        int bv_neural_k = std::min(engine->spec_k, ds41::runtime::kMaxSpecK);
        if (engine->draft_dyn_enabled && engine->spec_k >= 5 && engine->draft_max_k > bv_neural_k) {
            bv_neural_k = std::min(engine->draft_max_k, ds41::runtime::kMaxSpecK);
        }
        int bv_proposal_k = bv_neural_k;
        if (engine->stoch_sam_cfg.enabled &&
            (engine->copy_draft_enabled || engine->sam_chain_enabled)) {
            bv_proposal_k = std::max(bv_proposal_k, ds41::runtime::kMaxSpecK);
        }
        const int bv_dspark_blk = std::max(ds41::predraft_p27d::kStandardDsparkBlk, bv_neural_k);
        const int bv_cap = ds41::conc_unify::exact_bv_microbatch_cap(
            bv_vlim, bv_proposal_k, engine->max_prefill_chunk, bv_dspark_blk);
        // Under legacy single-scale-per-batch proposal calibration (`proposal_calibrate_enabled && !enabled_5x4`),
        // partition microbatches by compatible upcoming frozen proposal scales so heterogeneous warmup
        // progress across slots never triggers a fallback to uncalibrated default scales!
        const bool need_prop_scale_partition =
            engine->proposal_calibrate_enabled && !engine->propcal_p19c_cfg.enabled_5x4;
        uint64_t prop_keys[ds41::kMaxSlots]{};
        bool scales_heterogeneous = false;
        if (need_prop_scale_partition && active_decode > 1) {
            for (int i = 0; i < active_decode; ++i) {
                const auto& r = engine->reqs.at(elig_ids[static_cast<size_t>(i)]);
                auto ctrl_peek = r.spec_state.proposal_scale_ctrl;
                (void)ctrl_peek.begin_step(r.spec_state.proposal_step_id + 1u);
                prop_keys[i] = ctrl_peek.broadcast_u64();
                if (i > 0 && prop_keys[i] != prop_keys[0]) scales_heterogeneous = true;
            }
        }
        if (active_decode > bv_cap || scales_heterogeneous) {
            uint64_t bv_window[ds41::kMaxSlots]{};
            const size_t chosen = ds41::conc_unify::select_exact_bv_microbatch(
                elig_ids.data(),
                scales_heterogeneous ? prop_keys : nullptr,
                elig_ids.size(),
                static_cast<size_t>(bv_cap),
                engine->exact_bv_rr_cursor[step_decode_glp ? 1 : 0],
                bv_window);
            elig_ids.assign(bv_window, bv_window + chosen);
            active_decode = static_cast<int>(chosen);
        }
    }
    // TP=2 Stage A Dynamic-K Governor: deterministically caps draft depth K and enforces
    // single-pass cache capacity (M * 6 <= min_layer_cap) via round-robin sub-pass slicing.
    // Not for exact Block/Token verification (opt-in): there the text of a seed depends on the draft depth, so neither the
    // other requests nor the cache misses may change it.
    const bool tp2_gov_step = nvme_offload_active_locked(engine) && engine->tp2_dynamic_k_active && !any_exact_bv_elig;
    ds41::tp2::DynamicKDecision tp2_k_dec{};
    bool tp2_force_k0 = false;
    // DS41_DECODE_TURNS: more chats than the split decode path has rows for take turns.
    if (auto& turns = engine->decode_turns[step_decode_glp ? 1 : 0]; turns.on() && tp2_gov_step && active_decode > 0) {
        const bool prompts_wait = std::any_of(engine->reqs.begin(), engine->reqs.end(), [](const auto& kv) {
            const auto& r = kv.second;
            return !r.cancelled && !r.faulted() && r.prefill_done < static_cast<int32_t>(r.prompt.size());
        });
        turns.pick(elig_ids, engine->tp4_runtime.tp2_split_decode_row_limit(), prompts_wait,
                   [&](uint64_t id) { return engine->reqs.at(id).admit_serial; });
        active_decode = static_cast<int>(elig_ids.size());
        decode_cost_note.turns = &turns;
        decode_cost_note.committed = &engine->step_committed_mutation;
    }
    if (tp2_gov_step && active_decode > 0) {
        const uint32_t tp2_req_max_k = static_cast<uint32_t>(
            std::max(0, std::min(engine->spec_k, ds41::runtime::kMaxSpecK)));
        const float tp2_miss_rate = engine->tp4_runtime.tp2_ewma_cold_miss_rate();
        const uint32_t tp2_min_cap = engine->tp4_runtime.tp2_min_layer_cap();
        const uint32_t tp2_split_rows = ds41::offload_price::planned_row_limit(
            static_cast<int>(engine->cfg.world_size), engine->tp2_dynamic_k.row_plan(),
            static_cast<uint32_t>(active_decode), engine->tp4_runtime.tp2_split_decode_row_limit());
        tp2_k_dec = plan_nvme_offload_dynamic_k_step(
            engine->tp2_dynamic_k,
            static_cast<uint32_t>(active_decode),
            tp2_req_max_k,
            tp2_miss_rate,
            tp2_min_cap,
            tp2_split_rows);
        if (tp2_k_dec.needs_scratch_subpass && tp2_k_dec.max_reqs_per_pass > 0u &&
            static_cast<uint32_t>(active_decode) > tp2_k_dec.max_reqs_per_pass) {
            slice_nvme_offload_subpass_batch(elig_ids, tp2_k_dec.max_reqs_per_pass, engine->tp2_subpass_rr_cursor[step_decode_glp ? 1 : 0]);
            active_decode = static_cast<int>(elig_ids.size());
            tp2_k_dec = plan_nvme_offload_dynamic_k_step(
                engine->tp2_dynamic_k,
                static_cast<uint32_t>(active_decode),
                tp2_req_max_k,
                tp2_miss_rate,
                tp2_min_cap,
                tp2_split_rows);
        }
        // Do not let uniform K=0 preempt per-stream KnapsackKAllocator when concurrent
        // streams still have single-pass row room (M = C < max_reqs_per_pass).
        const bool tp2_knapsack_will_plan =
            (active_decode >= 2) &&
            engine->tp2_dynamic_k.knapsack_enabled() &&
            (tp2_k_dec.max_reqs_per_pass == 0u ||
             static_cast<uint32_t>(active_decode) < tp2_k_dec.max_reqs_per_pass);
        tp2_force_k0 = (tp2_k_dec.chosen_k == 0u) && !tp2_knapsack_will_plan &&
                       !(engine->spec_trace.on() && active_decode == 1 && engine->spec_trace.root_depth(engine->reqs.at(elig_ids[0]).admit_serial) > 0);
    }
    // One config for the plan, the dead-row limit and the feedback of this step.
    const ds41::c1::TreeCostV2Config step_tree_cost_v2 = engine->c1_tree_cost_v2.for_step(
        (tp2_gov_step && engine->tp3_cost.on()) ? engine->tp2_dynamic_k.p_cold_ewma() : -1.0,
        live_request_count, pre_partition_elig_count,
        elig_ids.size() == 1u && engine->reqs.at(elig_ids[0]).params.temperature <= 0.0f);
    const double step_expert_cost_scale =
        (tp2_gov_step && engine->tp3_cost.on())
            ? ds41::tp3_cost::offload_scale_for_p_cold(static_cast<int>(engine->cfg.world_size),
                                                       engine->tp2_dynamic_k.p_cold_ewma()).expert
            : engine->tp3_cost.expert;

    const bool k0_crossover =
        ds41::conc_unify::allow_k0_target_only_crossover(exact_bv_engine_ok, any_exact_bv_elig) &&
        RowBudget::target_only(active_decode, engine->c64_k0_min_slots);
    // DS41_C64_COPY_ONLY, only reachable with an explicit DS41_C64_K0_MIN_SLOTS > 0 (default 0 keeps
    // neural and copy drafts at every concurrency). The crossover turns DSpark off, but a
    // prompt-lookup draft costs only its verify row, so requests in the middle of a long repeat use
    // the rows that the K=0 step leaves free below DS41_DECODE_MAX_M. Greedy and Shared-Gumbel
    // requests only: each row's token is the target's own sample with or without drafts.
    int copy_only_k[ds41::kMaxSlots]{};
    bool copy_only_step = false;
    static_assert(ds41::runtime::kMaxDecodeBatch <= ds41::kMaxActiveRequests);
    if (k0_crossover && engine->c64_copy_only && engine->copy_draft_enabled && (dspark_ready || use_spec_copy_only)) {
        const int ctx_cap = engine->cfg.max_model_len ? static_cast<int>(engine->cfg.max_model_len) : ds41::kMaxCtx;
        ds41::conc_unify::CopyOnlySlot cand[ds41::kMaxSlots]{};
        for (int i = 0; i < active_decode; ++i) {
            const auto& r = engine->reqs.at(elig_ids[static_cast<size_t>(i)]);
            const int room = std::min({ctx_cap - 1 - r.next_pos, r.params.max_tokens - r.generated - 1,
                                       ds41::runtime::kMaxSpecK, ds41::pld::PldResult::kMaxDraft});
            if (!r.pld_index || room <= 0 ||
                !(r.params.temperature <= 0.0f || step_verify_mode == ds41::bverify::SpecVerifyMode::Gumbel)) continue;
            const auto hit = r.pld_index->propose(room);
            cand[i] = {static_cast<int>(hit.match_len), static_cast<int>(hit.count)};
        }
        // Same bound as `verify_limit` below, which keeps one root row per request.
        const int row_cap = std::min({engine->decode_max_m, engine->max_prefill_chunk,
                                      std::max(active_decode, engine->adaptive_max_rows)});
        copy_only_step = ds41::conc_unify::plan_copy_only_drafts(cand, active_decode, row_cap, copy_only_k) > 0;
    }
    // Off in a copy-only step: everything below then runs as in an engine without a neural drafter.
    // Commits of the DSpark context window follow has_dspark() and are not affected.
    const bool use_spec_dspark = dspark_ready && !copy_only_step && !tp2_force_k0 && !vmm_tight_force_k0;
    const bool use_spec = !tp2_force_k0 && !vmm_tight_force_k0 && (use_spec_eagle3 || dspark_ready || use_spec_copy_only) && (!k0_crossover || copy_only_step);

    if (elig_ids.empty()) {
        // Wide speculative pass already executed all decode slots (or VMM floor ended them cleanly).
    } else if (!use_spec) {
        // K=0 enters the ordinary target forward before any draft planning,
        // snapshots, neural allocation, or draft-prefetch mailbox work.
        const auto& decode_ids = elig_ids;
        auto& d_slots = dsc.v_slots;
        auto& d_tokens = dsc.v_tokens;
        auto& d_positions = dsc.v_positions;
        auto& d_sps = dsc.v_sps;
        d_slots.clear();
        d_tokens.clear();
        d_positions.clear();
        d_sps.clear();

        for (uint64_t id : decode_ids) {
            auto& r = engine->reqs.at(id);
            r.stepped = true;
            d_slots.push_back(r.slot_id);
            d_tokens.push_back(r.last_token);
            d_positions.push_back(r.next_pos);
            d_sps.push_back(row_params(engine, r, r.params.seed));
        }

        if (!decode_ids.empty()) {
            const int M = static_cast<int>(decode_ids.size());
            StepProfileStats* dp = engine->decode_prof.enabled ? &engine->decode_prof : nullptr;
            if (dp) {
                engine->cluster.set_profiler(dp);
                engine->engram_store.set_profiler(dp);
            }
            auto t_dec0 = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            produced.reserve(produced.size() + static_cast<size_t>(M));
            finished_ids.reserve(finished_ids.size() + static_cast<size_t>(M));
            if (engine->cluster.is_active()) {
                auto tb = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (!engine->cluster.broadcast_forward(
                        d_slots.data(), d_tokens.data(), d_positions.data(), d_sps.data(), M,
                        decode_glp_fwd_flag)) {
                    return DS41_ERR_INTERNAL;
                }
                if (dp) dp->ctrl_bcast_ms += StepProfileStats::ms_since(tb);
            }
            record_slot_history_locked(engine, d_slots.data(), d_tokens.data(), d_positions.data(), M);
            const bool k0_wide_decode = (M > ds41::kMaxVerifyRows) &&
                (engine->max_active_reqs > static_cast<uint32_t>(ds41::kMaxActiveRequests));
            engine->engram_store.start_prefetch_for_batch(
                d_slots.data(), d_tokens.data(), d_positions.data(), M,
                /*pingpong_ab_split=*/false, /*ma_tokens=*/0, /*only_li=*/-1,
                /*force_replicated=*/k0_wide_decode);
            ExternalEngramStore::PrefetchScopeGuard pf_guard{&engine->engram_store};
            if (engine->cluster.is_active()) pf_guard.enable_nonblocking_abort();

            ds41::runtime::ForwardOutput fout{};
            fout.wide_decode = k0_wide_decode;
            std::string ferr;
            auto tf = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const auto trace_fwd0 = std::chrono::steady_clock::now();
            engine->step_committed_mutation = true;
            bool dec_fwd_ok = false;
            {
                Tp2DecodeActiveScopeGuard tp2_dec_guard(engine, /*is_decode=*/true);
                dec_fwd_ok = engine->tp4_runtime.forward_tokens(
                        d_slots.data(), d_tokens.data(), d_positions.data(), M,
                        d_sps.data(), &fout, nullptr, nullptr, &ferr);
            }
            const bool dec_tp2_ok = nvme_offload_fault_vote_locked(engine, dec_fwd_ok, /*advance_step_counter=*/true, /*decode_step=*/true);
            if (!dec_tp2_ok || !dec_fwd_ok) {
                if (!dec_fwd_ok) {
                    std::fprintf(stderr, "[ds41_engine] rank=0 decode forward_tokens failed: %s\n", ferr.c_str());
                }
                produced.clear();
                return DS41_ERR_INTERNAL;
            }
            if (tp2_gov_step) {
                engine->tp2_dynamic_k.observe_step(0ULL, 0ULL, 0u, 0u);
            }
            pf_guard.abort_nonblocking = false;
            engine->cluster.note_collective_sync();
            if (dp) dp->target_forward_ms += StepProfileStats::ms_since(tf);
            if (static_cast<int>(fout.sampled.size()) < M) {
                return DS41_ERR_INTERNAL;
            }
            const auto trace_fwd1 = std::chrono::steady_clock::now();
            clear_checked_paths(engine);
            for (int i = 0; i < M; ++i) {
                const uint64_t id = decode_ids[static_cast<size_t>(i)];
                const auto& r = engine->reqs.at(id);
                add_checked_path(engine, id, r, r.params.seed, i, r.next_pos, &fout.sampled[static_cast<size_t>(i)], 1, nullptr);
            }
            if (!check_tokens_locked(engine)) return DS41_ERR_INTERNAL;
            if (dp) {
                dp->step_total_ms += StepProfileStats::ms_since(t_dec0);
                dp->decode_steps++;
                dp->decode_m_sum += static_cast<uint64_t>(M);
                dp->decode_out_sum += static_cast<uint64_t>(M);
                const auto gstats = engine->tp4_runtime.decode_graph_stats();
                dp->maybe_flush_decode(&gstats);
            }
            if (engine->spec_trace.on() && M == 1) { // a step without drafts, test only
                const auto& rq = engine->reqs.at(decode_ids[0]);
                engine->spec_trace.begin_request(rq.admit_serial, decode_ids[0], rq.prompt, rq.params.temperature, rq.params.seed);
                ds41::spec_trace::Step trace{};
                trace.req    = decode_ids[0];
                trace.pos    = rq.next_pos;
                trace.p_cold = tp2_gov_step ? engine->tp2_dynamic_k.p_cold_ewma() : 0.0;
                trace.begin  = trace_t0;
                trace.draft0 = trace.draft1 = trace.fwd0 = trace_fwd0;
                trace.fwd1   = trace_fwd1;
                trace.redraw = last_redraw(engine);
                if (!rq.faulted() && !fout.sampled[0].faulted()) trace.emitted.assign(1u, fout.sampled[0].token_id);
                const auto st = engine->tp4_runtime.nvme_offload_stats();
                engine->spec_trace.write(trace, st.total_lookups, st.total_cold_misses, st.total_nvme_wait_ns);
            } else if (engine->spec_trace.on()) {
                ds41::spec_trace::BatchStep trace{};
                trace.rows   = M;
                trace.p_cold = tp2_gov_step ? engine->tp2_dynamic_k.p_cold_ewma() : 0.0;
                trace.begin  = trace_t0;
                trace.fwd0   = trace_fwd0;
                trace.fwd1   = trace_fwd1;
                trace.redraw = last_redraw(engine);
                trace.requests.resize(static_cast<size_t>(M));
                for (int i = 0; i < M; ++i) {
                    trace.requests[static_cast<size_t>(i)].req     = decode_ids[static_cast<size_t>(i)];
                    trace.requests[static_cast<size_t>(i)].emitted =
                        engine->reqs.at(decode_ids[static_cast<size_t>(i)]).faulted() || fout.sampled[static_cast<size_t>(i)].faulted() ? 0 : 1;
                }
                const auto st = engine->tp4_runtime.nvme_offload_stats();
                engine->spec_trace.write(trace, st.total_lookups, st.total_cold_misses, st.total_nvme_wait_ns);
            }

            for (int i = 0; i < M; ++i) {
                const uint64_t id = decode_ids[static_cast<size_t>(i)];
                auto& r = engine->reqs.at(id);
                if (!check_sampled_row(r, id, fout.sampled[static_cast<size_t>(i)])) continue;
                const int32_t tok = fout.sampled[static_cast<size_t>(i)].token_id;
                bool grammar_done = false;
                if (!advance_req_grammar_locked(r, id, tok, grammar_done)) continue;
                r.next_pos++;
                r.last_token = tok;
                r.last_accepted_drafts = 0;
                r.last_prefix_hits = 0;
                r.generated++;
                r.emit_rate.observe(1);
                if (!engine->use_tp4_runtime) {
                    r.kv.append_token(tok, static_cast<uint64_t>(tok) * 11400714819323198485ULL);
                }
                r.on_committed_token(tok);
                if (r.spec_state.local_tage_ras) {
                    r.spec_state.local_tage_ras->on_tokens_committed(0, &tok, 1u);
                } else if (engine->tage_ras) {
                    engine->tage_ras->on_tokens_committed(r.slot_id, &tok, 1u);
                }

                engine->metrics.emitted_tokens_total += 1;

                const bool hit_eos = !r.ignore_eos && (tok == ds41::kEosTokenId);
                const bool done = (r.generated >= r.params.max_tokens) || hit_eos || grammar_done;
                const uint8_t reason = done ? ((hit_eos || grammar_done) ? 1u : 2u) : 0u;
                produced.push_back({id, tok, static_cast<uint8_t>(done ? 1 : 0), reason, 0, 0});
                if (done) {
                    if (engine->end_early_enabled) {
                        if (finish_request_tp4_locked(engine, id) != DS41_OK) return DS41_ERR_INTERNAL;
                    } else {
                        finished_ids.push_back(id);
                    }
                } else {
                    post_commit_edit_copy_catchup_locked(engine, r);
                }
            }
        }
    } else {
        // Strictly Lossless Speculative Decode:
        //   Task C2: Adaptive-K via CensoredAcceptanceTracker + MeasuredStepCurve (DS41_ADAPTIVE_K=1)
        //   Task C1: Zero-cost CopyPredictionDrafter before neural EAGLE-3 / 3L DSpark (DS41_COPY_DRAFT=1)
        const int max_model_len = engine->cfg.max_model_len
            ? static_cast<int>(engine->cfg.max_model_len)
            : ds41::kMaxCtx;
        const int base_spec_k_cap = std::min(engine->spec_k, ds41::runtime::kMaxSpecK);

        struct SpecDecodeSlot {
            uint64_t req_id = 0;
            int32_t  slot_id = -1;
            int32_t  base_pos = 0;
            int32_t  k_slot = 0;
            int32_t  k_neural = 0;     // neural draft count before optional SAM suffix chain
            int32_t  neural_idx = -1;  // index into neural drafter batch, or -1 if copy-drafted / k==0
            float    oco_pi1[ds41::runtime::kMaxSpecK]{};
            bool     oco_pi1_valid = false;
            int32_t  batch_offset = 0; // starting row inside target verify batch
            bool     used_copy_draft = false;
            ds41::c1::DraftSource draft_source = ds41::c1::DraftSource::Neural;
            bool     offer_copy = false;      // the row budget may give it a copy with changes (DS41_EDIT_COPY_CHATS)
            ds41::pld::PldResult  pld_result{};
            bool     c1_k8_linear_selected = false;
            bool     used_spec_mem = false;    // PersistentSpecMemory hit
            bool     used_tage_ras = false;    // Grace L3 TAGE + Structural-RAS Mode A bypass
            bool     use_block_verify = false; // exact Token/Block verify active for this slot
            int32_t  bv_idx = -1;              // index into bv_reqs/bv_outs if active
            uint64_t verify_seed = 0;          // per-step independent Philox seed when use_block_verify
            int32_t  sam_mix_depth = -1;       // depth where Exact-Convex-SAM q_mix ran (-1 if none)
            int32_t  sam_mix_order = 0;        // matched order for BetaSamCalibrator update
            bool     sam_mix_cross = false;    // cross-session flag for BetaSamCalibrator update
            std::vector<int32_t> copy_tokens;
            std::vector<float>   copy_survival;    // cumulative survival for front-of-step multi-slot copy bypass
            std::vector<int32_t> sam_chain_tokens; // read-only SAM suffix chained after DSpark
            ds41::spec_mem::ProposalResult spec_mem_prop{}; // for post-verify feedback
            // Exact per-depth Stochastic SAM proposal spec (TVD = 0 at T > 0!)
            ds41::stoch_sam::SamProposalSpec sam_specs[ds41::runtime::kMaxSpecK]{};
            // Per-depth causal entropy bucket + multi-depth q_mix metadata
            uint8_t  p19c_h_bucket[ds41::runtime::kMaxSpecK]{};
            int32_t  p19c_sam_order[ds41::runtime::kMaxSpecK]{};
            uint8_t  p19c_sam_cross[ds41::runtime::kMaxSpecK]{};
            bool     p19c_qmix_applied = false;
            bool     p19c_5x4_frozen   = false;
            // Adaptive draft depth: planner survival of every drafted token, kept past the row budget.
            float    draft_survival[ds41::runtime::kMaxSpecK]{};
            int32_t  draft_survival_n = 0;
            // Per-depth calibrated greedy conditional probabilities kept for right-censored DepthCalibrator update.
            float    draft_q_cal[ds41::runtime::kMaxSpecK]{};
            int32_t  draft_q_cal_n = 0;
            int32_t  copy_match_len   = 0;

            int32_t draft_token_at(int j, const std::vector<int32_t>& draft_toks, int max_k_n) const noexcept {
                if (draft_source == ds41::c1::DraftSource::PLD && copy_tokens.empty()) {
                    return pld_result.tokens[j];
                }
                if (used_copy_draft) {
                    return copy_tokens[static_cast<size_t>(j)];
                }
                if (j < k_neural) {
                    return draft_toks[static_cast<size_t>(neural_idx) * static_cast<size_t>(max_k_n) + j];
                }
                return sam_chain_tokens[static_cast<size_t>(j - k_neural)];
            }

            // Where draft_token_at takes it from.
            int32_t& draft_slot_at(int j, std::vector<int32_t>& draft_toks, int max_k_n) noexcept {
                if (draft_source == ds41::c1::DraftSource::PLD && copy_tokens.empty()) return pld_result.tokens[j];
                if (used_copy_draft) return copy_tokens[static_cast<size_t>(j)];
                if (j < k_neural) return draft_toks[static_cast<size_t>(neural_idx) * static_cast<size_t>(max_k_n) + j];
                return sam_chain_tokens[static_cast<size_t>(j - k_neural)];
            }

            // The last draft is the end of the answer. The row in front of it checks it, and it gets no row of its own.
            bool end_draft = false;
            int32_t rows() const { return k_slot + (end_draft ? 0 : 1); }

            // The drafter's own tokens among the drafts, without a copy behind them.
            int32_t neural_drafts() const {
                return used_copy_draft || neural_idx < 0 ? 0 : k_slot - static_cast<int32_t>(sam_chain_tokens.size());
            }

            // The pass checks at most the first `k` drafts.
            void keep_drafts(int32_t k) {
                k_slot   = std::min(k_slot, k);
                k_neural = std::min(k_neural, k_slot);
                if (static_cast<int32_t>(sam_chain_tokens.size()) > k_slot - k_neural) {
                    sam_chain_tokens.resize(static_cast<size_t>(k_slot - k_neural));
                }
                if (!used_copy_draft) return;
                if (draft_source == ds41::c1::DraftSource::PLD && copy_tokens.empty()) {
                    pld_result.count = static_cast<uint8_t>(std::min<int32_t>(pld_result.count, k_slot));
                } else if (static_cast<int32_t>(copy_tokens.size()) > k_slot) {
                    copy_tokens.resize(static_cast<size_t>(k_slot));
                }
                if (static_cast<int32_t>(copy_survival.size()) > k_slot) {
                    copy_survival.resize(static_cast<size_t>(k_slot));
                }
                if (k_slot == 0) {
                    draft_source     = ds41::c1::DraftSource::Neural;
                    used_copy_draft  = false;
                    used_spec_mem    = false;
                    used_tage_ras    = false;
                    use_block_verify = false;
                }
            }
        };

        StepProfileStats* dp_pre = engine->decode_prof.enabled ? &engine->decode_prof : nullptr;
        const auto t_plan0 = dp_pre ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        // Profiled verify budget at 2..max_batch requests. It ranks rows by their full draft survival, which is
        // only safe when the target draw ignores the row choice: shared-Gumbel or greedy verify.
        const bool profiled_budget_step =
            engine->profiled_budget_cfg.applies(static_cast<int>(elig_ids.size())) &&
            use_spec_dspark && !use_spec_eagle3 && !engine->smdp_rls_enabled &&
            step_verify_mode == ds41::bverify::SpecVerifyMode::Gumbel &&
            engine->b18_policy == ds41::GlobalScoredPrefixBudget::kPolicyScored;

        // v0.11.0 Pillar 1: Request-local C=1 adaptive depth (K=5..8) and allocation-free indexed PLD.
        // Strictly opt-in (default OFF) and strictly gated on pre-partition live_request_count == 1.
        const ds41::c1::C1EligibilityInput c1_elig_in{
            /*c1_enabled=*/true,
            binv_exact,
            live_request_count,
            static_cast<int>(elig_ids.size()),
            use_spec_dspark,
            use_spec_eagle3,
            engine->spec_verify_policy
        };
        const bool c1_adapt_depth_step =
            engine->c1_adapt_cfg.adapt_depth &&
            (pre_partition_elig_count == 1) &&
            ds41::c1::is_c1_controller_eligible(c1_elig_in);
        const bool c1_pld_step =
            engine->c1_adapt_cfg.pld_enabled &&
            (pre_partition_elig_count == 1) &&
            ds41::c1::is_c1_controller_eligible(c1_elig_in);
        const bool c1_edit_copy_step =
            engine->edit_copy_cfg.max_k > 0 &&
            (pre_partition_elig_count == 1) &&
            ds41::c1::is_c1_controller_eligible(c1_elig_in);
        // The same copies with a few chats at once: their rows compete with those of the other chats in the row budget.
        const bool edit_copy_chats_step =
            profiled_budget_step && engine->edit_copy_cfg.several(pre_partition_elig_count);
        // Ordinary <=15 request-local read-only copy previews for multi-slot / wide profiled decode
        // (B=2..128), separate from DS41_EDIT_COPY_LONG (>15 staged-SWA) and post-draft offer().
        const bool ordinary_copy_preview_step =
            profiled_budget_step &&
            engine->edit_copy_cfg.ordinary_preview_eligible(pre_partition_elig_count) &&
            !copy_only_step && !binv_exact_bv_step && !tp2_gov_step &&
            !engine->profiled_budget_cfg.sweep;
        double c1_kv_delta_ms = 0.0;
        if ((c1_adapt_depth_step || c1_pld_step || c1_edit_copy_step) && elig_ids.size() == 1u) {
            const auto& r0_c1 = engine->reqs.at(elig_ids[0]);
            const int64_t f0 = r0_c1.spec_state.static_cost.floor_us(0);
            const int64_t fp = r0_c1.spec_state.static_cost.floor_us(r0_c1.next_pos);
            if (fp > f0) c1_kv_delta_ms = static_cast<double>(fp - f0) * 0.001;
        }

        // Strictly-causal Dynamic K=5 -> 7 escalation on high-accept steps.
        // In BINV=1 + Block/Token verify, do NOT condition on `elig_ids.size() <= 2u` so C1 == C8!
        const bool draft_dyn_active =
            !c1_adapt_depth_step &&
            engine->draft_dyn_enabled && use_spec_dspark && !use_spec_eagle3 &&
            (engine->spec_k >= 5) && (engine->draft_max_k > base_spec_k_cap) &&
            (binv_exact_bv_step || elig_ids.size() <= 2u);
        // Draft limit of the governor. One sampled request with confidence-pruned drafts may go deeper than its plan.
        // At T=0 it keeps the plan: deeper drafts measured 17 % slower there on structured text.
        const bool lone_sampled = elig_ids.size() == 1u && engine->reqs.at(elig_ids[0]).params.temperature > 0.0f;
        const int tp2_k_cap = ds41::tp2::lone_request_depth_cap(
            tp2_k_dec, engine->tp2_dynamic_k.split_row_limit(),
            tp2_gov_step && c1_adapt_depth_step && lone_sampled &&
                engine->tp2_dynamic_k.c1_planner_depth(engine->reqs.at(elig_ids[0]).last_prefix_hits) &&
                engine->adaptive_k_enabled && engine->c1_bayes_dynamic_tree_enabled &&
                engine->tp4_runtime.gumbel_top8_active());
        // DS41_SPEC_TRACE (test only): one line per step of a lone request. In root mode every step drafts
        // `trace_root` tokens and verifies none of them.
        const bool trace_step = engine->spec_trace.on() && elig_ids.size() == 1u;
        const int trace_root = trace_step && !any_exact_bv_elig ? engine->spec_trace.root_depth(engine->reqs.at(elig_ids[0]).admit_serial) : 0;
        ds41::spec_trace::Step trace{};
        if (trace_step) {
            const auto& rq = engine->reqs.at(elig_ids[0]);
            engine->spec_trace.begin_request(rq.admit_serial, elig_ids[0], rq.prompt, rq.params.temperature, rq.params.seed);
            trace.req   = elig_ids[0];
            trace.pos   = rq.next_pos;
            trace.p_cold = tp2_gov_step ? engine->tp2_dynamic_k.p_cold_ewma() : 0.0;
            trace.begin = trace_t0;
            if (rq.pld_index) {
                const auto hit = rq.pld_index->propose(ds41::spec_trace::kMaxK);
                trace.copy_match = hit.match_len;
                trace.copy_n     = hit.count;
                std::copy_n(hit.tokens, trace.copy_n, trace.copy);
            }
        }
        const bool trace_batch = engine->spec_trace.on() && elig_ids.size() > 1u;
        ds41::spec_trace::BatchStep trace_b{};
        auto& slot_k_caps = dsc.slot_k_caps;
        slot_k_caps.assign(elig_ids.size(), base_spec_k_cap);
        int max_spec_k_cap = base_spec_k_cap;
        if (c1_adapt_depth_step && elig_ids.size() == 1u) {
            const auto& req = engine->reqs.at(elig_ids[0]);
            const int eff_adapt_max_k = engine->c1_adapt_cfg.effective_max_k(req.next_pos);
            const int max_k_pos0 = std::max<int>(0, (max_model_len - 1) - req.next_pos);
            const int max_k_gen0 = std::max<int>(0, req.params.max_tokens - req.generated - 1);
            const int hard_cap0 = std::min<int>({
                eff_adapt_max_k,
                ds41::runtime::kMaxSpecK,
                max_k_pos0,
                max_k_gen0,
                std::max<int>(0, engine->max_prefill_chunk - 1),
                std::max<int>(0, engine->tp4_runtime.logits_buf_rows())
            });
            const double* pt_stage_a = (step_tree_cost_v2.enabled && step_tree_cost_v2.plant_id && !binv_exact)
                ? engine->c1_tree_plant_id.t_ms : nullptr;
            const bool m9_sharded_c1 = engine->tp4_runtime.mhc_shard_m9_active();
            const int adapt_k = req.c1_adapt_state.select_neural_width(
                engine->c1_adapt_cfg, step_tree_cost_v2,
                base_spec_k_cap, hard_cap0, c1_kv_delta_ms,
                req.spec_state.static_cost.draft_per_k_ms, m9_sharded_c1, pt_stage_a,
                req.next_pos);
            slot_k_caps[0] = trace_root > 0 ? std::min(trace_root, hard_cap0) : adapt_k;
            max_spec_k_cap = std::max(max_spec_k_cap, slot_k_caps[0]);
        } else if (draft_dyn_active) {
            const int dyn_cap = std::min(engine->draft_max_k, ds41::runtime::kMaxSpecK);
            for (size_t idx = 0; idx < elig_ids.size(); ++idx) {
                const auto& req = engine->reqs.at(elig_ids[idx]);
                if (req.last_accepted_drafts >= engine->spec_k) {
                    slot_k_caps[idx] = dyn_cap;
                    if (dyn_cap > max_spec_k_cap) max_spec_k_cap = dyn_cap;
                }
            }
        }

        // For B >= 2 with DS41_B18_POLICY != 0, cap per-slot draft depth at
        // `GlobalScoredPrefixBudget::max_proposals_per_slot(B, policy)`.
        // Under Block/Token verify + BINV=1, NEVER let co-batched `elig_ids.size()` alter a request's K!
        const bool smdp_rls_multi_pre =
            !binv_exact_bv_step &&
            engine->smdp_rls_enabled && use_spec_dspark && !use_spec_eagle3 && (elig_ids.size() >= 2u);
        const int verify_rows_cap = std::max(RowBudget::kVerifyRows, engine->decode_max_m);
        int b18_k_cap = 0;
        if (!binv_exact_bv_step && elig_ids.size() >= 2u && !smdp_rls_multi_pre &&
            engine->b18_policy != ds41::GlobalScoredPrefixBudget::kPolicyDisabled) {
            b18_k_cap = ds41::GlobalScoredPrefixBudget::max_proposals_per_slot(
                static_cast<int>(elig_ids.size()), engine->b18_policy, verify_rows_cap);
            max_spec_k_cap = 0;
            for (size_t idx = 0; idx < elig_ids.size(); ++idx) {
                if (slot_k_caps[idx] > b18_k_cap) slot_k_caps[idx] = b18_k_cap;
                if (slot_k_caps[idx] > max_spec_k_cap) max_spec_k_cap = slot_k_caps[idx];
            }
        } else if (smdp_rls_multi_pre) {
            const int smdp_k_cap = std::min(base_spec_k_cap, (elig_ids.size() >= 8u) ? 4 : 6);
            max_spec_k_cap = 0;
            for (size_t idx = 0; idx < elig_ids.size(); ++idx) {
                if (slot_k_caps[idx] > smdp_k_cap) slot_k_caps[idx] = smdp_k_cap;
                if (slot_k_caps[idx] > max_spec_k_cap) max_spec_k_cap = slot_k_caps[idx];
            }
        }

        // Above C16 reserve one root per slot before any draft is produced.
        // Include exact verification and policy-disabled runs in this bound.
        int verify_limit = std::min(engine->decode_max_m, engine->max_prefill_chunk);

        // Stage B W3: TP=2 NVMe-Aware Multi-User Knapsack K-Allocator (`KnapsackKAllocator`).
        // Credit: Carsen Klock / metaspartan (`RAD` `crates/rad-dsv41/src/multi.rs`, MIT).
        // Replaces uniform K across concurrent TP=2 streams with per-request marginal-gain
        // knapsack optimization using deterministic `ver_ms_at(M, ewma_cold_miss)` while strictly
        // enforcing `M * 6 <= min_layer_cap`. 100% deterministic on rank 0 -> broadcast via `slot_k_caps`.
        bool knapsack_applied = false;
        uint32_t tp2_planned_rows = tp2_k_dec.verify_rows_m;
        std::vector<ds41::tp2::KnapsackStreamInput> ks_in;
        if (tp2_gov_step && active_decode >= 2 && engine->tp2_dynamic_k.knapsack_enabled() &&
            !binv_exact_bv_step && !copy_only_step) {
            ks_in.resize(elig_ids.size());
            for (size_t idx = 0u; idx < elig_ids.size(); ++idx) {
                const auto& r = engine->reqs.at(elig_ids[idx]);
                ks_in[idx].request_id       = elig_ids[idx];
                ks_in[idx].slot_id          = r.slot_id;
                ks_in[idx].ewma_accept_prob = static_cast<double>(r.accept_tracker.p_token());
                ks_in[idx].max_k            = static_cast<uint32_t>(std::max(0, slot_k_caps[idx]));
            }
            const auto k_alloc = engine->tp2_dynamic_k.choose_knapsack_k(
                ks_in.data(), ks_in.size(), static_cast<uint32_t>(std::max(1, verify_limit)));
            if (k_alloc.slot_k.size() == slot_k_caps.size()) {
                max_spec_k_cap = 0;
                for (size_t idx = 0u; idx < slot_k_caps.size(); ++idx) {
                    slot_k_caps[idx] = static_cast<int>(k_alloc.slot_k[idx]);
                    if (slot_k_caps[idx] > max_spec_k_cap) max_spec_k_cap = slot_k_caps[idx];
                }
                knapsack_applied = true;
                tp2_planned_rows = k_alloc.total_verify_rows_m;
            }
        }

        // Draft depth from recent acceptance (ds41_dspark_adapt_blk.hpp). Only on steps planned by the
        // profiled budget: shared-Gumbel or greedy verify, never exact Block/Token verify under BINV=1.
        // An explicit DS41_SPEC_K, DS41_B18_MAX_K_C* or DS41_B18_BUDGET_C* below 5 stays in force.
        // Without the confidence gate nothing prunes the drafted rows, so the depth stays fixed.
        const char* cg_env_pre = std::getenv("DS41_CONF_GATE");
        const int cg_mode_pre = (!cg_env_pre || !*cg_env_pre) ? 1 : std::atoi(cg_env_pre);
        const bool conf_gate_on_step = (cg_mode_pre >= 2) || (cg_mode_pre == 1 && !use_spec_eagle3);
        namespace adapt = ds41::adapt_blk;
        static_assert(adapt::kLongBlk <= ds41::runtime::kMaxSpecK && adapt::kMaxCopy <= ds41::runtime::kMaxSpecK);
        const auto& adapt_cfg = engine->conc_unify_cfg;
        const bool adapt_step =
            (adapt_cfg.dspark_c8_adapt_blk || adapt_cfg.dspark_c2_adapt_k7) &&
            profiled_budget_step && conf_gate_on_step && engine->adaptive_k_enabled &&
            !binv_exact_bv_step && !copy_only_step && !engine->tp4_runtime.has_causal_refiner();
        // Each switch acts only in its own range. `adapt_step` alone just keeps the scores current.
        const bool adapt_wide_step =
            adapt_step && adapt_cfg.dspark_c8_adapt_blk && active_decode >= adapt::kWideMinBatch;
        const bool adapt_narrow_step =
            adapt_step && adapt_cfg.dspark_c2_adapt_k7 && active_decode < adapt::kWideMinBatch;
        const bool adapt_depth_step = adapt_wide_step || adapt_narrow_step;
        bool plan_before_draft_step = false;
        bool wide_phys_blk_step = false;
        int step_c16_blk = engine->dspark_c16_blk;
        int step_physical_blk_override = 0;
        std::vector<ds41::staged_swa::FrontCopyDecision> front_copy_decisions;
        if (engine->plan_before_draft_enabled && profiled_budget_step && conf_gate_on_step &&
            engine->adaptive_k_enabled && !binv_exact_bv_step && !copy_only_step &&
            !knapsack_applied && !tp2_gov_step && active_decode >= 2 && trace_root == 0 &&
            !engine->profiled_budget_cfg.sweep) {
            // Opt-in pre-draft subset & block planner (DS41_PLAN_BEFORE_DRAFT=1):
            // ranks slots by right-censored survival prior over root/copy alternatives,
            // enumerates N in {0, 8, 16, 24, 32, 48, 64} (all N for B<=16) and legal
            // body blocks b in {2, 3, 5, 7}, replaces the hard B=17..31 -> 64 clamp
            // with measured-cost bucket evaluation up to max_verify_rows, and applies
            // 2% margin + 2-step hysteresis before paying for DSpark launch.
            namespace pbd = ds41::plan_before_draft;
            std::vector<pbd::SlotInput> pbd_in(static_cast<size_t>(active_decode));
            std::vector<ds41::staged_swa::FrontCopyCandidate> pbd_copy_previews(static_cast<size_t>(active_decode));
            double ctx_sum = 0.0;
            std::vector<float> finish_w;
            if (engine->profiled_budget_cfg.finish_weight > 0.0f) {
                std::vector<int32_t> rem_toks(static_cast<size_t>(active_decode));
                std::vector<ds41::profiled_budget::EmitRate> rates(static_cast<size_t>(active_decode));
                for (int i = 0; i < active_decode; ++i) {
                    const auto& rq = engine->reqs.at(elig_ids[static_cast<size_t>(i)]);
                    rem_toks[static_cast<size_t>(i)] = std::max<int32_t>(0, rq.params.max_tokens - rq.generated);
                    rates[static_cast<size_t>(i)] = rq.emit_rate;
                }
                finish_w = ds41::profiled_budget::finish_weights(rem_toks, rates, engine->profiled_budget_cfg.finish_weight);
            }
            // Resolve legal verify cap before probing free copies so planner & execution agree
            // (up to verify_rows_cap = 512 for Active-128; 192 for legacy 64-active).
            int eff_verify_cap = std::min({
                verify_limit,
                std::min(verify_rows_cap, std::max(active_decode, engine->adaptive_max_rows)),
                engine->profiled_budget_cfg.max_rows
            });
            if (step_verify_mode != ds41::bverify::SpecVerifyMode::Gumbel && use_spec_dspark) {
                eff_verify_cap = std::min(eff_verify_cap, engine->tp4_runtime.logits_buf_rows());
            }
            verify_limit = std::max(active_decode, eff_verify_cap);

            const int explicit_b18_max_k = pbd::explicit_b18_max_k_from_env(active_decode);
            const int explicit_b18_budget = pbd::explicit_b18_budget_from_env(active_decode, verify_rows_cap);
            if (explicit_b18_budget >= 0) {
                verify_limit = std::max(active_decode, std::min(verify_limit, explicit_b18_budget));
            }
            const int hard_k_max = pbd::resolve_operator_k_cap(
                active_decode, base_spec_k_cap, engine->draft_max_k,
                explicit_b18_max_k, explicit_b18_budget);
            // Ordinary M > 192 decode and ordinary <=15 copy preview require every K <= 15
            // (staged-SWA >15 is strictly opt-in via DS41_EDIT_COPY_LONG + DS41_EDIT_COPY_CHATS and <=192 rows).
            const bool pbd_long_copy = edit_copy_chats_step && engine->edit_copy_cfg.long_enabled();
            const bool pbd_copy_preview_on = ordinary_copy_preview_step || edit_copy_chats_step;
            const int pbd_copy_k_cap = (pbd_long_copy && verify_limit <= ds41::staged_swa::kMaxStagedRows)
                ? engine->edit_copy_cfg.max_k
                : engine->edit_copy_cfg.ordinary_preview_max_k();
            const int pbd_copy_share = std::max(0, verify_limit - active_decode);
            bool any_pbd_copy_preview = false;
            for (int i = 0; i < active_decode; ++i) {
                const auto& rq = engine->reqs.at(elig_ids[static_cast<size_t>(i)]);
                ctx_sum += static_cast<double>(rq.next_pos);
                auto& si = pbd_in[static_cast<size_t>(i)];
                const int k_pos = std::max(0, (max_model_len - 1) - rq.next_pos);
                const int k_gen = std::max(0, rq.params.max_tokens - rq.generated - 1);
                si.max_k = std::min({hard_k_max, k_pos, k_gen});
                si.allow_neural = (rq.next_pos > 0 && si.max_k > 0);
                si.finish_weight = finish_w.empty() ? 1.0f : finish_w[static_cast<size_t>(i)];
                si.fairness_bonus = rq.pbd_prior.fairness_bonus();
                si.skipped_steps = rq.pbd_prior.skipped_steps;
                rq.pbd_prior.fill_joint_survival(si.joint_surv, engine->pbd_pooled_prior);
                // Pure const EditCopy preview (both ordinary B=2..16 and wide B=17..128):
                // NEVER mutates EditCopy or resets the index before step_committed_mutation,
                // and captures the exact candidate for unselected-slot materialization below.
                if (pbd_copy_preview_on && pbd_copy_k_cap >= ds41::edit_copy::kMinCopyK &&
                    rq.edit_copy && !rq.grammar.checks(rq.generated) &&
                    ds41::c1::is_pld_sampler_eligible(
                        binv_exact, engine->spec_verify_policy, engine->c1_adapt_cfg.pld_stochastic,
                        rq.params.temperature, rq.params.top_p, rq.params.top_k)) {
                    const int fc_room = std::min({
                        pbd_copy_k_cap, k_pos, k_gen, pbd_copy_share,
                        rq.filter.on() ? std::max(0, ds41::token_list::kMaxRows - active_decode) : pbd_copy_k_cap});
                    if (fc_room >= ds41::edit_copy::kMinCopyK) {
                        const auto d = ds41::edit_copy::preview_front_draft(rq.edit_copy.get(), fc_room, /*prior_phase_only=*/active_decode >= 2);
                        const auto pv = ds41::edit_copy::evaluate_zero_neural_copy(
                            d, pbd_long_copy);
                        if (pv.eligible) {
                            si.free_copy_k = pv.good_k;
                            si.free_copy_expected = pv.useful_exp;
                            auto& fc = pbd_copy_previews[static_cast<size_t>(i)];
                            fc.eligible = true;
                            fc.room = pv.good_k;
                            fc.tokens.assign(d.token, d.token + pv.good_k);
                            fc.cum_survival.resize(static_cast<size_t>(pv.good_k));
                            float cum = 1.0f;
                            for (int j = 0; j < pv.good_k; ++j) {
                                cum *= d.p[j];
                                fc.cum_survival[static_cast<size_t>(j)] = cum;
                            }
                            any_pbd_copy_preview = true;
                        }
                    }
                }
            }

            pbd::PlanLimits pbd_lim{};
            pbd_lim.max_verify_rows    = verify_limit;
            pbd_lim.max_body_rows      = std::min(
                engine->max_prefill_chunk,
                static_cast<int>(engine->max_active_reqs) * ds41::runtime::kMaxSpecK);
            pbd_lim.max_draft_k        = hard_k_max;
            pbd_lim.configured_c16_blk = engine->dspark_c16_blk;
            pbd_lim.use_causal_refiner = engine->tp4_runtime.has_causal_refiner();
            pbd_lim.wide_step_by_chats = engine->dspark_blk_by_chats;
            pbd_lim.allow_b2           = (engine->dspark_c16_blk == 2 ||
                                          (ds41::tp::tp_feature_policy(static_cast<int>(engine->cfg.world_size)).dspark_wide_phys_blk && active_decode > 16 &&
                                           !pbd_lim.use_causal_refiner));
            pbd_lim.allow_b3           = (engine->dspark_c16_blk == 3);
            pbd_lim.allow_b5           = true;
            pbd_lim.allow_b7           = (hard_k_max >= 7 && !pbd_lim.use_causal_refiner);
            pbd_lim.mean_ctx           = static_cast<float>(ctx_sum / static_cast<double>(active_decode));

            const auto pbd_plan = pbd::plan(
                pbd_in.data(), active_decode, pbd_lim,
                engine->profiled_budget_cfg.cost, engine->pbd_hyst, engine->metrics.steps_total);
            if (static_cast<int>(pbd_plan.slot_k.size()) == active_decode) {
                if (any_pbd_copy_preview) {
                    const int pbd_row_cap = std::max(
                        active_decode,
                        std::min(verify_limit,
                                 engine->profiled_budget_cfg.cost.allow_wide_rows
                                     ? ds41::profiled_budget::kWideMaxRows
                                     : ds41::profiled_budget::kExtMaxRows));
                    (void)ds41::staged_swa::materialize_unselected_copy_previews(
                        pbd_copy_previews, pbd_plan.slot_k, pbd_row_cap,
                        ds41::edit_copy::kMinCopyK, ds41::edit_copy::kRowWorth,
                        engine->b18_epoch, front_copy_decisions);
                }
                max_spec_k_cap = 0;
                for (int i = 0; i < active_decode; ++i) {
                    const int k_chosen = pbd_plan.slot_k[static_cast<size_t>(i)];
                    slot_k_caps[static_cast<size_t>(i)] = k_chosen;
                    if (k_chosen > max_spec_k_cap) max_spec_k_cap = k_chosen;
                    auto& rq = engine->reqs.at(elig_ids[static_cast<size_t>(i)]);
                    const bool got_copy =
                        static_cast<size_t>(i) < front_copy_decisions.size() &&
                        front_copy_decisions[static_cast<size_t>(i)].bypass_neural;
                    if (k_chosen > 0) rq.pbd_prior.note_drafted();
                    else if (pbd_in[static_cast<size_t>(i)].allow_neural && !got_copy) rq.pbd_prior.note_skipped();
                }
                step_c16_blk = pbd_plan.step_c16_blk;
                step_physical_blk_override = pbd_plan.physical_blk_override;
                plan_before_draft_step = true;
            }
        }
        if (!plan_before_draft_step) {
        if (adapt_depth_step && !knapsack_applied) {
            const adapt::StepLimits limits{
                active_decode, std::min(base_spec_k_cap, b18_k_cap), engine->draft_max_k, engine->dspark_c16_blk,
                verify_limit, std::min(engine->max_prefill_chunk, engine->tp4_runtime.logits_buf_rows())};
            step_c16_blk = adapt::plan_depths(limits, [&](int i) {
                return engine->reqs.at(elig_ids[static_cast<size_t>(i)]).run_score.value;
            }, slot_k_caps.data());
            max_spec_k_cap = *std::max_element(slot_k_caps.begin(), slot_k_caps.end());
        }
        if (active_decode > 16) {
            verify_limit = std::min(verify_limit, std::min(verify_rows_cap,
                std::max(active_decode, engine->adaptive_max_rows)));
            if (step_verify_mode != ds41::bverify::SpecVerifyMode::Gumbel && use_spec_dspark) {
                verify_limit = std::min(verify_limit, engine->tp4_runtime.logits_buf_rows());
            }
            // Cost-aware physical DSpark block selection (b=2/3 + selective K=5/7 <= 192 rows/tile)
            // for wide ordinary TP4 decode (B > 16, Shared-Gumbel/greedy, no causal refiner).
            if (adapt_wide_step && profiled_budget_step && conf_gate_on_step &&
                !binv_exact_bv_step && !copy_only_step && !knapsack_applied && !tp2_gov_step &&
                step_verify_mode == ds41::bverify::SpecVerifyMode::Gumbel &&
                (!binv_exact || engine->spec_verify_policy == ds41::bverify::SpecVerifyPolicy::Gumbel) &&
                ds41::tp::tp_feature_policy(static_cast<int>(engine->cfg.world_size)).dspark_wide_phys_blk &&
                !engine->tp4_runtime.has_causal_refiner() &&
                use_spec_dspark && !use_spec_eagle3 && trace_root == 0 &&
                !engine->profiled_budget_cfg.sweep) {
                namespace pbd = ds41::plan_before_draft;
                const int explicit_b18_max_k = pbd::explicit_b18_max_k_from_env(active_decode);
                const int explicit_b18_budget = pbd::explicit_b18_budget_from_env(active_decode, verify_rows_cap);
                int wide_vlim = std::min(verify_limit, engine->profiled_budget_cfg.max_rows);
                if (explicit_b18_budget >= 0) {
                    wide_vlim = std::max(active_decode, std::min(wide_vlim, explicit_b18_budget));
                }
                const int hard_k_max = pbd::resolve_operator_k_cap(
                    active_decode, base_spec_k_cap, engine->draft_max_k,
                    explicit_b18_max_k, explicit_b18_budget);
                std::vector<pbd::SlotInput> w_in(static_cast<size_t>(active_decode));
                std::vector<float> finish_w;
                if (engine->profiled_budget_cfg.finish_weight > 0.0f) {
                    std::vector<int32_t> rem_toks(static_cast<size_t>(active_decode));
                    std::vector<ds41::profiled_budget::EmitRate> rates(static_cast<size_t>(active_decode));
                    for (int i = 0; i < active_decode; ++i) {
                        const auto& rq = engine->reqs.at(elig_ids[static_cast<size_t>(i)]);
                        rem_toks[static_cast<size_t>(i)] = std::max<int32_t>(0, rq.params.max_tokens - rq.generated);
                        rates[static_cast<size_t>(i)] = rq.emit_rate;
                    }
                    finish_w = ds41::profiled_budget::finish_weights(
                        rem_toks, rates, engine->profiled_budget_cfg.finish_weight);
                }
                double ctx_sum = 0.0;
                for (int i = 0; i < active_decode; ++i) {
                    const auto& rq = engine->reqs.at(elig_ids[static_cast<size_t>(i)]);
                    ctx_sum += static_cast<double>(rq.next_pos);
                    auto& si = w_in[static_cast<size_t>(i)];
                    const int k_pos = std::max(0, (max_model_len - 1) - rq.next_pos);
                    const int k_gen = std::max(0, rq.params.max_tokens - rq.generated - 1);
                    si.max_k = std::min({hard_k_max, k_pos, k_gen});
                    si.allow_neural = (rq.next_pos > 0 && si.max_k > 0);
                    si.finish_weight = finish_w.empty() ? 1.0f : finish_w[static_cast<size_t>(i)];
                    si.fairness_bonus = rq.pbd_prior.fairness_bonus();
                    si.skipped_steps = rq.pbd_prior.skipped_steps;
                    rq.pbd_prior.fill_joint_survival(si.joint_surv, engine->pbd_pooled_prior);
                }
                adapt::WidePhysicalBlockLimits wlim{};
                wlim.world_size         = static_cast<int>(engine->cfg.world_size);
                wlim.batch              = active_decode;
                wlim.depth_cap          = hard_k_max;
                wlim.max_depth          = std::min(engine->draft_max_k, hard_k_max);
                wlim.configured_blk     = engine->dspark_c16_blk;
                wlim.verify_limit       = wide_vlim;
                wlim.max_body_rows      = std::min(
                    engine->max_prefill_chunk,
                    static_cast<int>(engine->max_active_reqs) * ds41::runtime::kMaxSpecK);
                wlim.use_causal_refiner = false;
                wlim.wide_step_by_chats = engine->dspark_blk_by_chats;
                wlim.mean_ctx           = static_cast<float>(ctx_sum / static_cast<double>(active_decode));
                const auto wplan = adapt::plan_wide_physical_blocks(
                    w_in.data(), wlim, engine->profiled_budget_cfg.cost,
                    engine->pbd_hyst, engine->metrics.steps_total);
                if (wplan.active && static_cast<int>(wplan.slot_k.size()) == active_decode) {
                    max_spec_k_cap = 0;
                    for (int i = 0; i < active_decode; ++i) {
                        const int kc = wplan.slot_k[static_cast<size_t>(i)];
                        slot_k_caps[static_cast<size_t>(i)] = kc;
                        if (kc > max_spec_k_cap) max_spec_k_cap = kc;
                        auto& rq = engine->reqs.at(elig_ids[static_cast<size_t>(i)]);
                        if (kc > 0) rq.pbd_prior.note_drafted();
                        else if (w_in[static_cast<size_t>(i)].allow_neural) rq.pbd_prior.note_skipped();
                    }
                    step_c16_blk = wplan.step_c16_blk;
                    step_physical_blk_override = wplan.physical_blk_override;
                    wide_phys_blk_step = true;
                }
            }
            if (!wide_phys_blk_step) {
                int draft_limit = verify_limit;
                if (!binv_exact_bv_step && !smdp_rls_multi_pre && engine->b18_policy > 0) {
                    // C1Block can switch random streams when the batch drains.
                    const bool wide = binv_exact && adapt_wide_step && !tp2_gov_step && !knapsack_applied &&
                        engine->spec_verify_policy == ds41::bverify::SpecVerifyPolicy::Gumbel;
                    const int b18_rows = engine->draft_policy.predraft_b18_rows(
                        active_decode, adapt_cfg.conc_unify,
                        RowBudget::row_budget(active_decode, engine->b18_policy, verify_rows_cap),
                        engine->cfg.world_size, wide, step_c16_blk,
                        std::min({verify_limit, engine->profiled_budget_cfg.max_rows, engine->tp4_runtime.logits_buf_rows()}));
                    draft_limit = std::min(draft_limit, b18_rows);
                }
                max_spec_k_cap = 0;
                for (int i = 0; i < active_decode; ++i) {
                    auto& cap = slot_k_caps[static_cast<size_t>(i)];
                    cap = RowBudget::predraft_slot_cap(
                        active_decode, i, cap, draft_limit, engine->metrics.steps_total, verify_rows_cap);
                    max_spec_k_cap = std::max(max_spec_k_cap, cap);
                }
            }
        }
        } // !plan_before_draft_step
        if (copy_only_step) { // the plan above already holds the row budget
            slot_k_caps.assign(copy_only_k, copy_only_k + active_decode);
            max_spec_k_cap = *std::max_element(slot_k_caps.begin(), slot_k_caps.end());
        }
        if (tp2_gov_step && !slot_k_caps.empty()) {
            if (tp2_k_dec.max_reqs_per_pass > 0u) {
                verify_limit = std::min<int>(verify_limit, static_cast<int>(tp2_k_dec.max_reqs_per_pass));
            }
            verify_limit = ds41::tp2::keep_inside_split_limit(
                verify_limit, tp2_planned_rows, ds41::offload_price::step_row_limit(
                    static_cast<uint32_t>(active_decode), engine->tp2_dynamic_k.split_row_limit(),
                    engine->tp4_runtime.tp2_split_decode_row_limit()));
            const int trace_cap = trace_root > 0 ? slot_k_caps[0] : 0;
            if (!knapsack_applied) {
                max_spec_k_cap = 0;
                for (int& cap : slot_k_caps) {
                    if (cap > tp2_k_cap) cap = tp2_k_cap;
                    if (cap > max_spec_k_cap) max_spec_k_cap = cap;
                }
                if (trace_cap > 0) slot_k_caps[0] = max_spec_k_cap = trace_cap; // DS41_SPEC_TRACE_ROOT
            } else {
                // Preserve per-stream KnapsackKAllocator caps; enforce ONLY the hard
                // single-pass cache capacity guard sum(slot_k_caps[i] + 1) <= max_reqs_per_pass.
                if (tp2_k_dec.max_reqs_per_pass > 0u) {
                    const int max_pass_rows = static_cast<int>(tp2_k_dec.max_reqs_per_pass);
                    int sum_rows = 0;
                    for (int cap : slot_k_caps) sum_rows += (std::max(0, cap) + 1);
                    while (sum_rows > max_pass_rows) {
                        int best_i = -1;
                        int best_k = 0;
                        for (int i = 0; i < static_cast<int>(slot_k_caps.size()); ++i) {
                            if (slot_k_caps[static_cast<size_t>(i)] > best_k) {
                                best_k = slot_k_caps[static_cast<size_t>(i)];
                                best_i = i;
                            }
                        }
                        if (best_i < 0) break;
                        slot_k_caps[static_cast<size_t>(best_i)] -= 1;
                        sum_rows -= 1;
                    }
                }
                max_spec_k_cap = 0;
                for (int cap : slot_k_caps) {
                    if (cap > max_spec_k_cap) max_spec_k_cap = cap;
                }
            }
        }

        // The knapsack and the row limits above are final here. A probe takes one more row inside `verify_limit`.
        int tp2_probe_idx = -1;
        if (knapsack_applied) {
            for (size_t idx = 0u; idx < ks_in.size(); ++idx) {
                const auto& r = engine->reqs.at(elig_ids[idx]);
                const int room = std::min(max_model_len - 1 - r.next_pos, r.params.max_tokens - r.generated - 1);
                ks_in[idx].max_k = std::min(ks_in[idx].max_k, static_cast<uint32_t>(std::max(0, room)));
            }
            tp2_probe_idx = engine->tp2_dynamic_k.reserve_probe_row(
                ks_in.data(), slot_k_caps.data(), slot_k_caps.size(), verify_limit);
            if (tp2_probe_idx >= 0) max_spec_k_cap = 1;
        }
        // A pass of the drafter costs about the same at any depth, and only its confidences tell which drafts will hold.
        // So once the plan drafts at all, every request drafts deep and the row budget below picks the best rows. The
        // drafts may then outnumber the rows of `verify_limit`, the verified rows may not.
        int draft_row_limit = verify_limit;
        const bool offload_budget_prices_on =
            tp2_gov_step &&
            active_decode >= 2 &&
            !engine->profiled_budget_cfg.has_explicit_table &&
            engine->tp3_cost.on() &&
            (engine->tp2_dynamic_k.row_plan() & ds41::offload_price::kBudgetPrices) != 0u;
        const bool draft_deep =
            knapsack_applied && tp2_probe_idx < 0 && max_spec_k_cap > 0 &&
            (engine->tp2_dynamic_k.row_plan() & ds41::offload_price::kDraftDeep) != 0u &&
            profiled_budget_step && conf_gate_on_step && engine->adaptive_k_enabled;
        if (draft_deep) {
            const int free_rows = verify_limit - static_cast<int>(slot_k_caps.size());
            draft_row_limit = std::max(verify_limit, std::min(engine->decode_max_m, engine->max_prefill_chunk));
            max_spec_k_cap  = 0;
            for (size_t idx = 0u; idx < slot_k_caps.size(); ++idx) {
                slot_k_caps[idx] = std::min(static_cast<int>(ks_in[idx].max_k), free_rows);
                max_spec_k_cap   = std::max(max_spec_k_cap, slot_k_caps[idx]);
            }
        } else if (knapsack_applied && tp2_probe_idx < 0 && max_spec_k_cap > 0 &&
                   offload_budget_prices_on &&
                   profiled_budget_step && conf_gate_on_step && engine->adaptive_k_enabled) {
            // Option-aware pre-draft widening: DSpark is RAM-pinned and Stage 2 will prune low-survival
            // rows at live-p_cold calibrated RowCost before target verify (capped strictly by verify_limit).
            const int cand_draft_limit =
                std::max(verify_limit, std::min(engine->decode_max_m, engine->max_prefill_chunk));
            if (engine->tp2_dynamic_k.widen_knapsack_for_budget(
                    ks_in.data(), slot_k_caps.data(), slot_k_caps.size(), verify_limit, cand_draft_limit)) {
                draft_row_limit = cand_draft_limit;
                max_spec_k_cap  = 0;
                for (int cap : slot_k_caps) max_spec_k_cap = std::max(max_spec_k_cap, cap);
            }
        }
        // The probe costs exactly one row: no pass below may drop its token or add another one.
        const auto is_tp2_probe = [&](const auto& sds) {
            if (tp2_probe_idx >= 0) return sds.req_id == elig_ids[static_cast<size_t>(tp2_probe_idx)];
            return tp2_k_dec.k0_probe && !knapsack_applied && elig_ids.size() == 1u; // the probe of a lone request
        };

        // Per-slot pre-draft Adaptive-K planning
        const bool conf_gate_c1_step = ds41::GlobalScoredPrefixBudget::parse_env_conf_gate_c1();
        const bool pb_b18_handles_multi =
            smdp_rls_multi_pre ||
            (!binv_exact_bv_step &&
             (elig_ids.size() >= 2u) &&
             (engine->b18_policy != ds41::GlobalScoredPrefixBudget::kPolicyDisabled) &&
             conf_gate_on_step);
        auto& target_ks = dsc.target_ks;
        target_ks = slot_k_caps;
        if (!binv_exact_bv_step && !copy_only_step && !knapsack_applied && engine->adaptive_k_enabled && !elig_ids.empty() &&
            ds41::GlobalScoredPrefixBudget::should_prune_batch(
                static_cast<int>(elig_ids.size()), conf_gate_c1_step) &&
            !pb_b18_handles_multi) {
            std::vector<ds41::BlockVerifySurvivalEstimator> estimators;
            estimators.reserve(elig_ids.size());
            for (uint64_t id : elig_ids) {
                estimators.push_back(engine->reqs.at(id).ew_estimator);
            }
            const int max_rows_cap = std::min(verify_limit, std::max(engine->adaptive_max_rows, active_decode));
            ds41::MeasuredStepCurve eff_curve = engine->step_curve;
            if (!use_spec_eagle3 && use_spec_dspark) {
                eff_curve.draft_ms = ds41::draft_ms_for_batch(
                    static_cast<int>(elig_ids.size()), std::max(1, max_spec_k_cap));
            }
            target_ks = ds41::BytePricedRowMarket::allocate_global_c16_ew(
                estimators,
                max_spec_k_cap,
                max_rows_cap,
                eff_curve,
                /*drafter_survival_probs=*/nullptr,
                /*use_expert_union=*/true,
                /*strictly_causal=*/true);
            // Keep a minimum probe on single-stream cold start so C1 never stalls at K=0
            if (elig_ids.size() == 1u && target_ks[0] == 0 && estimators[0].total_steps() == 0u) {
                target_ks[0] = std::min(slot_k_caps[0], 4);
            }
        }

        // Level-1 Exact Whole-Slot DSpark Compaction (`DS41_DSPARK_SLOT_COMPACT=1`)
        // & Level-3 Opt-In Short-Block Multi-User Proposal (`DS41_DSPARK_C16_BLK=0|2|3`).
        // Computes strictly-causal pre-draft eligibility BEFORE assigning `neural_idx` so slots
        // with StragglerSync `k_lead_cap == 0` or zero remaining draft budget skip DSpark cleanly
        // while keeping their mandatory verification root (`BINV=1`, `TVD=0.0`, 0.00 accept loss!).
        const bool b18_round_robin_policy =
            (engine->b18_policy == ds41::GlobalScoredPrefixBudget::kPolicyUniformK2 ||
             engine->b18_policy == ds41::GlobalScoredPrefixBudget::kPolicyUniformK3 ||
             engine->b18_policy == ds41::GlobalScoredPrefixBudget::kPolicyRoundRobin);
        const bool predraft_straggler_active =
            (!binv_exact_bv_step) &&
            (!copy_only_step) &&
            (elig_ids.size() >= 2u) &&
            (!smdp_rls_multi_pre) &&
            (engine->b18_policy != ds41::GlobalScoredPrefixBudget::kPolicyDisabled) &&
            (!b18_round_robin_policy) &&
            (!profiled_budget_step) && // every request may draft; the planner prices the rows
            conf_gate_on_step &&
            engine->adaptive_k_enabled;
        dsc.predraft_in.clear();
        dsc.predraft_in.reserve(elig_ids.size());
        for (size_t idx = 0; idx < elig_ids.size(); ++idx) {
            const auto& r = engine->reqs.at(elig_ids[idx]);
            ds41::predraft_p27d::PreDraftSlotInput pin{};
            pin.next_pos         = r.next_pos;
            pin.max_model_len    = max_model_len;
            pin.remaining_tokens = std::max<int32_t>(0, r.params.max_tokens - r.generated);
            pin.max_tokens       = std::max<int32_t>(0, r.params.max_tokens);
            pin.base_k_cap       = std::min(target_ks[idx], slot_k_caps[idx]);
            dsc.predraft_in.push_back(pin);
        }
        ds41::predraft_p27d::compute_predraft_compaction_plan(
            dsc.predraft_in.empty() ? nullptr : dsc.predraft_in.data(),
            static_cast<int>(dsc.predraft_in.size()),
            max_spec_k_cap,
            engine->dspark_slot_compact_enabled && use_spec_dspark && !use_spec_eagle3,
            predraft_straggler_active,
            binv_exact_bv_step,
            (use_spec_dspark && !use_spec_eagle3) ? step_c16_blk : 0,
            engine->predraft_straggler_params,
            dsc.predraft_plan);
        if (dp_pre && dsc.predraft_plan.compacted_slots > 0) {
            dp_pre->dspark_slots_compacted += static_cast<uint64_t>(dsc.predraft_plan.compacted_slots);
        }

        std::vector<SpecDecodeSlot> dec_slots;
        dec_slots.reserve(elig_ids.size());
        auto& neural_slot_ids   = dsc.neural_slot_ids;
        auto& neural_in_tokens  = dsc.neural_in_tokens;
        auto& neural_anchor_pos = dsc.neural_anchor_pos;
        auto& neural_sps        = dsc.neural_sps;
        auto& snap_slot_ids     = dsc.snap_slot_ids;
        auto& snap_ks           = dsc.snap_ks;
        neural_slot_ids.clear();
        neural_in_tokens.clear();
        neural_anchor_pos.clear();
        neural_sps.clear();
        snap_slot_ids.clear();
        snap_ks.clear();

        int total_verify_rows = 0;
        int max_k_neural = 0;
        int rows_reserved = 0; // roots and depth caps of the slots not visited yet
        if (adapt_wide_step) {
            for (int32_t k : dsc.predraft_plan.effective_k_cap) rows_reserved += k + 1;
        }
        bool any_block_verify_draft = false;
        bool any_checked_verify = false; // a request whose tokens rank 0 checks after the pass

        // Front-of-step multi-slot read-only copy planning BEFORE step_committed_mutation:
        // - Active for ordinary <=15 copy previews across B=2..128 whenever DS41_EDIT_COPY != 0
        //   (ordinary_copy_preview_step), AND for explicit long-copy multi-slot mode
        //   (DS41_EDIT_COPY_LONG + DS41_EDIT_COPY_CHATS > 1).
        // - Pure const preview_front_draft(): NEVER mutates EditCopy cursors before commit!
        // - When plan_before_draft_step already materialized unselected copy previews above,
        //   keeps that exact coherent neural/copy split.
        const bool front_long_copy_step = edit_copy_chats_step && engine->edit_copy_cfg.long_enabled();
        if (!plan_before_draft_step && (front_long_copy_step || ordinary_copy_preview_step) &&
            !copy_only_step && trace_root == 0 && !binv_exact_bv_step && elig_ids.size() >= 2u) {
            int front_verify_limit = std::min({
                verify_limit,
                std::max(active_decode, engine->adaptive_max_rows),
                engine->profiled_budget_cfg.max_rows
            });
            if (step_verify_mode != ds41::bverify::SpecVerifyMode::Gumbel && use_spec_dspark) {
                front_verify_limit = std::min(front_verify_limit, engine->tp4_runtime.logits_buf_rows());
            }
            front_verify_limit = std::max(active_decode, front_verify_limit);

            std::vector<ds41::staged_swa::FrontCopyCandidate> front_cands(elig_ids.size());
            const int max_share = std::max(0, front_verify_limit - static_cast<int>(elig_ids.size()));
            // Ordinary M > 192 decode and ordinary preview mode require every K <= 15
            // (staged-SWA >15 is limited to 192 total rows and explicit DS41_EDIT_COPY_LONG).
            const int front_copy_k_cap =
                (front_long_copy_step && front_verify_limit <= ds41::staged_swa::kMaxStagedRows)
                    ? engine->edit_copy_cfg.max_k
                    : engine->edit_copy_cfg.ordinary_preview_max_k();
            for (size_t fi = 0; fi < elig_ids.size(); ++fi) {
                const auto& rf = engine->reqs.at(elig_ids[fi]);
                auto& fc = front_cands[fi];
                const int planned_k = (fi < dsc.predraft_plan.effective_k_cap.size())
                    ? static_cast<int>(dsc.predraft_plan.effective_k_cap[fi])
                    : 0;
                fc.planned_neural_k = planned_k;
                fc.expected_neural_acc = rf.run_score.value;
                const bool sampler_ok = ds41::c1::is_pld_sampler_eligible(
                    binv_exact, engine->spec_verify_policy, engine->c1_adapt_cfg.pld_stochastic,
                    rf.params.temperature, rf.params.top_p, rf.params.top_k);
                const bool probe_slot = (tp2_probe_idx >= 0 && static_cast<size_t>(tp2_probe_idx) == fi);
                if (!rf.edit_copy || !sampler_ok || probe_slot || rf.grammar.checks(rf.generated) ||
                    front_copy_k_cap < ds41::edit_copy::kMinCopyK ||
                    (planned_k <= 0 && tp2_gov_step)) {
                    continue;
                }
                const int room_f = std::min<int>({
                    front_copy_k_cap,
                    std::max(0, (max_model_len - 1) - rf.next_pos),
                    std::max(0, rf.params.max_tokens - rf.generated - 1),
                    max_share,
                    rf.filter.on() ? std::max(0, ds41::token_list::kMaxRows - static_cast<int>(elig_ids.size())) : front_copy_k_cap
                });
                fc.room = room_f;
                if (room_f < ds41::edit_copy::kMinCopyK) continue;
                const auto d = ds41::edit_copy::preview_front_draft(
                    rf.edit_copy.get(), room_f, /*prior_phase_only=*/elig_ids.size() >= 2u);
                const auto pv = ds41::edit_copy::evaluate_zero_neural_copy(d, front_long_copy_step);
                if (pv.eligible) {
                    fc.tokens.assign(d.token, d.token + pv.good_k);
                    fc.cum_survival.resize(static_cast<size_t>(pv.good_k));
                    float cum = 1.0f;
                    for (int j = 0; j < pv.good_k; ++j) {
                        cum *= d.p[j];
                        fc.cum_survival[static_cast<size_t>(j)] = cum;
                    }
                    fc.eligible = true;
                }
            }
            (void)ds41::staged_swa::plan_front_multislot_copies(
                front_cands, front_verify_limit, ds41::edit_copy::kMinCopyK,
                ds41::edit_copy::kRowWorth, ds41::edit_copy::kFrontMargin,
                engine->b18_epoch, front_copy_decisions);
        }

        // Keep `rows_reserved` coherent with finalized front_copy_decisions so earlier slots'
        // legacy copy fallback cannot eat rows already reserved for later copy-bypass slots.
        if (adapt_wide_step && !front_copy_decisions.empty()) {
            rows_reserved = 0;
            for (size_t ri = 0; ri < elig_ids.size(); ++ri) {
                const int rk_i = (ri < front_copy_decisions.size() && front_copy_decisions[ri].bypass_neural)
                    ? front_copy_decisions[ri].chosen_k
                    : ((ri < dsc.predraft_plan.effective_k_cap.size())
                           ? static_cast<int>(dsc.predraft_plan.effective_k_cap[ri])
                           : 0);
                rows_reserved += rk_i + 1;
            }
        }

        // Every error from here on is final, on one node too. The loop advances the draws of the requests, and then the GPU
        // and the Engram reader work for this step: a second try would draw other tokens and prepare the draft mailbox under them.
        engine->step_committed_mutation = true;
        for (size_t idx = 0; idx < elig_ids.size(); ++idx) {
            const uint64_t id = elig_ids[idx];
            auto& r = engine->reqs.at(id);
            if (r.checks_tokens()) any_checked_verify = true;
            const int max_k_pos = std::max(0, (max_model_len - 1) - r.next_pos);
            const int max_k_gen = std::max(0, r.params.max_tokens - r.generated - 1);
            int k_slot = (idx < dsc.predraft_plan.effective_k_cap.size())
                ? static_cast<int>(dsc.predraft_plan.effective_k_cap[idx])
                : 0;
            // Reserve all remaining roots before allocating neural, copy or PLD rows.
            const int root_rows = static_cast<int>(elig_ids.size() - idx);
            const int draft_room = draft_row_limit - total_verify_rows - root_rows;
            if (draft_room < 0) return DS41_ERR_INTERNAL;
            if (adapt_wide_step) {
                const int reserved_i = (idx < front_copy_decisions.size() && front_copy_decisions[idx].bypass_neural)
                    ? front_copy_decisions[idx].chosen_k
                    : k_slot;
                rows_reserved -= reserved_i + 1;
            }
            k_slot = std::min(k_slot, draft_room);

            SpecDecodeSlot sds{};
            sds.req_id = id;
            sds.slot_id = r.slot_id;
            sds.base_pos = r.next_pos;
            sds.k_slot = k_slot;

            const ds41::SampleParams sp_req_base{r.params.seed, r.params.temperature, r.params.top_p, r.params.top_k};
            r.stepped = true;
            // Grammar-constrained and filtered lanes use exact Shared-Gumbel verification (0-ULP pointwise
            // identical to M=1 for both T=0 and T>0 with per-row grammar masks!).
            const bool can_exact_bv_slot =
                !r.checks_tokens() &&
                !use_spec_eagle3 && use_spec_dspark &&
                ds41::bverify::can_use_exact_verify(step_verify_mode, sp_req_base, engine->spec_gcouple);
            const bool allow_stoch_sam_slot =
                (r.params.temperature > 0.0f) && engine->stoch_sam_cfg.enabled && can_exact_bv_slot;
            const bool allow_copy_slot =
                (r.params.temperature <= 0.0f) || allow_stoch_sam_slot ||
                (!can_exact_bv_slot && step_verify_mode == ds41::bverify::SpecVerifyMode::Gumbel);
            // (BINV=1): Disable cross-session engine->spec_memory on exact Block/Token verify slots
            // so concurrent/prior sessions NEVER alter a request's T > 0 trajectory!
            const bool allow_spec_mem_slot =
                engine->spec_mem_enabled && !(binv_exact && can_exact_bv_slot);
            ds41::tage_ras::TageRasPredictor* slot_tage_ras =
                r.spec_state.local_tage_ras ? r.spec_state.local_tage_ras.get() : engine->tage_ras.get();
            const int32_t slot_tage_id = r.spec_state.local_tage_ras ? 0 : sds.slot_id;

            if (trace_root > 0) k_slot = 0; // the drafter only
            if (copy_only_step) {
                if (k_slot > 0) {
                    sds.pld_result = r.pld_index->propose(k_slot); // same committed tokens as planned above
                    sds.k_slot = static_cast<int32_t>(sds.pld_result.count);
                    sds.used_copy_draft = sds.k_slot > 0;
                    if (sds.used_copy_draft) sds.draft_source = ds41::c1::DraftSource::PLD;
                }
                k_slot = 0; // no other drafter in this step
            }

            const bool copy_sampler_ok = ds41::c1::is_pld_sampler_eligible(
                binv_exact, engine->spec_verify_policy, engine->c1_adapt_cfg.pld_stochastic,
                r.params.temperature, r.params.top_p, r.params.top_k);
            // With experts on NVMe a chat without drafts is one whose rows would cost more than they bring.
            sds.offer_copy = edit_copy_chats_step && r.edit_copy && copy_sampler_ok && !is_tp2_probe(sds) &&
                             (k_slot > 0 || !tp2_gov_step);
            if (idx < front_copy_decisions.size() && front_copy_decisions[idx].bypass_neural) {
                const auto& fd = front_copy_decisions[idx];
                const int take_k = std::min<int>(fd.chosen_k, std::max(0, draft_room));
                if (take_k >= ds41::edit_copy::kMinCopyK) {
                    sds.draft_source     = ds41::c1::DraftSource::EditCopy;
                    sds.used_copy_draft  = true;
                    sds.offer_copy       = false;
                    sds.k_slot           = take_k;
                    sds.k_neural         = 0;
                    sds.neural_idx       = -1;
                    sds.use_block_verify = false;
                    sds.copy_tokens.assign(fd.tokens.begin(), fd.tokens.begin() + take_k);
                    sds.copy_survival.assign(fd.cum_survival.begin(), fd.cum_survival.begin() + take_k);
                }
            }
            if (engine->copy_compete_enabled && !copy_only_step && trace_root == 0 && !sds.used_copy_draft && k_slot > 0) {
                // Opt-in pure front-of-step candidate competition (DS41_COPY_COMPETE=1):
                // collect read-only candidates from EditCopy, PLD, LegacyCopy, SpecMemory, and TAGE
                // without mutating slot/sampler state, deduplicate identical prefixes, and pick the
                // winner maximizing expected net token surplus vs neural (incumbent wins ties).
                namespace cc = ds41::copy_compete;
                cc::Candidate cc_cands[cc::kMaxCandidates];
                int cc_n = 0;

                const bool use_long_cost = engine->edit_copy_cfg.long_enabled();
                const double drafter_saved = ds41::edit_copy::drafter_ms(static_cast<int>(engine->cfg.world_size), k_slot);
                const double other_ms = c1_kv_delta_ms - drafter_saved;
                const double neural_rate = r.c1_adapt_state.neural_rate(k_slot, step_tree_cost_v2, c1_kv_delta_ms);

                ds41::pld::PldResult cc_pld_res{};
                double cc_pld_us = 0.0;
                bool cc_pld_queried = false;
                int cc_pld_cap_ref = 0;
                int32_t cc_legacy_match_len = 0;
                ds41::spec_mem::ProposalResult cc_sm_prop{};
                ds41::tage_ras::TageRasDraftProposal cc_tage_prop{};
                int cc_long_snap_cap = 0;

                // 1. EditCopy candidate (incumbent_rank = 1)
                if (c1_edit_copy_step && r.edit_copy && copy_sampler_ok && !is_tp2_probe(sds) && cc_n < cc::kMaxCandidates) {
                    const int ec_cap = std::min({
                        engine->edit_copy_cfg.max_k, max_k_pos, max_k_gen,
                        std::max<int>(0, verify_limit - total_verify_rows - root_rows),
                        r.filter.on() ? (ds41::token_list::kMaxRows - 1) : engine->edit_copy_cfg.max_k});
                    if (use_long_cost) cc_long_snap_cap = std::max(cc_long_snap_cap, ec_cap);
                    const auto ec_draft = ds41::edit_copy::draft(r.edit_copy, ec_cap);
                    cc::populate_edit_copy(cc_cands[cc_n], ec_draft, ec_cap, use_long_cost,
                                           ds41::edit_copy::kFrontMargin, 1u);
                    if (cc_cands[cc_n].eligible) ++cc_n;
                }

                // 2. Indexed PLD candidate (incumbent_rank = 2), preserving all C1 PLD sampler & cooldown gates
                if (c1_pld_step && idx == 0u && r.pld_index && copy_sampler_ok && cc_n < cc::kMaxCandidates) {
                    const int pld_room = std::min<int>({
                        max_k_pos, max_k_gen, ds41::pld::PldResult::kMaxDraft,
                        is_tp2_probe(sds) ? k_slot : std::max<int>(0, draft_room)});
                    int pld_cap = std::min(k_slot, pld_room);
                    if (pld_cap > 0) {
                        const auto t_pld0 = engine->c1_adapt_cfg.spec_stats
                            ? std::chrono::steady_clock::now()
                            : std::chrono::steady_clock::time_point{};
                        cc_pld_res = r.pld_index->propose(
                            std::min(pld_room, std::max(pld_cap, engine->c1_adapt_cfg.pld_max_k)));
                        pld_cap = r.c1_adapt_state.long_copy_target(cc_pld_res, pld_cap, engine->c1_adapt_cfg);
                        cc_pld_res.count = static_cast<uint8_t>(std::min<int>(cc_pld_res.count, pld_cap));
                        cc_pld_us = engine->c1_adapt_cfg.spec_stats
                            ? std::chrono::duration<double, std::micro>(
                                  std::chrono::steady_clock::now() - t_pld0).count()
                            : 0.0;
                        cc_pld_queried = true;
                        cc_pld_cap_ref = pld_cap;

                        const int min_match = std::clamp(engine->c1_adapt_cfg.pld_min_match,
                            static_cast<int>(ds41::pld::PromptLookup::kGram),
                            ds41::pld::PromptLookup::kMaxBackward);
                        const int min_tokens = std::clamp(engine->c1_adapt_cfg.pld_min_tokens,
                            1, ds41::pld::PldResult::kMaxDraft);
                        const int m_len = static_cast<int>(cc_pld_res.match_len);
                        const bool cooldown_ok =
                            (r.c1_adapt_state.pld_cooldown <= 0) ||
                            (m_len >= ds41::c1::C1AdaptiveDepthState::kStrongMatchBypass);
                        const int pld_avail = static_cast<int>(cc_pld_res.count);
                        const bool full_hit = (pld_avail >= pld_cap) && (m_len >= min_match);
                        const bool partial_hit = (pld_avail >= min_tokens) && (m_len >= std::max(min_match + 2, 8));
                        if (cooldown_ok && (full_hit || partial_hit)) {
                            const int32_t* toks_ptr = cc_pld_res.tokens;
                            int toks_n = pld_avail;
                            int match_for_prior = m_len;
                            int32_t long_buf[ds41::staged_swa::kMaxCopyKLong];
                            if (use_long_cost && !is_tp2_probe(sds) &&
                                r.c1_adapt_state.last_pld_full &&
                                m_len >= ds41::c1::C1AdaptiveDepthState::kStrongMatchBypass) {
                                const int long_pld_cap = std::min<int>({
                                    engine->edit_copy_cfg.long_max_k, max_k_pos, max_k_gen,
                                    std::max<int>(0, verify_limit - total_verify_rows - root_rows)});
                                if (long_pld_cap > toks_n) {
                                    int long_match = 0;
                                    const int long_n = r.pld_index->propose_long(long_buf, long_pld_cap, long_match);
                                    if (long_n > toks_n &&
                                        long_match >= ds41::c1::C1AdaptiveDepthState::kStrongMatchBypass) {
                                        toks_ptr = long_buf;
                                        toks_n = long_n;
                                        match_for_prior = long_match;
                                        cc_long_snap_cap = std::max(cc_long_snap_cap, long_pld_cap);
                                    }
                                }
                            }
                            const int eff_min = full_hit ? std::max(ds41::edit_copy::kMinCopyK, min_tokens) : min_tokens;
                            cc::populate_pld(cc_cands[cc_n], toks_ptr, toks_n, match_for_prior,
                                             r.c1_adapt_state.pld_surv, r.params.temperature,
                                             eff_min, use_long_cost, ds41::edit_copy::kFrontMargin, 2u);
                            if (cc_cands[cc_n].eligible) ++cc_n;
                        }
                    }
                }

                // 3. Legacy wide-copy candidate (incumbent_rank = 3); NEVER suppressed by a PLD miss!
                const bool lookup_step_cc = engine->copy_draft_enabled &&
                    ds41::edit_copy::lookup_runs(engine->copy_draft_max_chats, pre_partition_elig_count);
                if (!sds.offer_copy && lookup_step_cc && allow_copy_slot && cc_n < cc::kMaxCandidates) {
                    const int wide_query_cap = is_tp2_probe(sds) ? k_slot
                        : (active_decode == 1 || (active_decode <= 16 && binv_exact && can_exact_bv_slot))
                        ? std::min(std::min(max_k_pos, max_k_gen),
                                   std::min(ds41::runtime::kMaxSpecK, draft_room))
                        : (adapt_wide_step
                            ? std::min(std::min(max_k_pos, max_k_gen),
                                       adapt::copy_cap(k_slot, draft_row_limit, total_verify_rows, rows_reserved))
                            : k_slot);
                    const int qcap = std::max(k_slot, wide_query_cap);
                    if (r.pld_index) {
                        const auto w_res = r.pld_index->propose(qcap);
                        const int avail = static_cast<int>(w_res.count);
                        if (avail >= engine->copy_draft_min_len) {
                            cc_legacy_match_len = static_cast<int32_t>(w_res.match_len);
                            cc::populate_from_survival_fn(
                                cc_cands[cc_n], cc::Source::LegacyCopy, w_res.tokens, avail,
                                static_cast<int>(w_res.match_len), engine->copy_draft_min_len,
                                ds41::edit_copy::kFrontMargin, 3u, allow_stoch_sam_slot,
                                [&](int d) { return r.wide_copy_policy.blended_survival(d, r.next_pos); });
                            if (cc_cands[cc_n].eligible) ++cc_n;
                        }
                    } else {
                        const auto copy_toks = r.copy_drafter.propose_from_source_tail(qcap);
                        const int avail = static_cast<int>(copy_toks.size());
                        if (avail >= engine->copy_draft_min_len) {
                            cc_legacy_match_len = 8;
                            cc::populate_from_survival_fn(
                                cc_cands[cc_n], cc::Source::LegacyCopy, copy_toks.data(), avail,
                                8, engine->copy_draft_min_len,
                                ds41::edit_copy::kFrontMargin, 3u, allow_stoch_sam_slot,
                                [&](int d) { return r.wide_copy_policy.blended_survival(d, r.next_pos); });
                            if (cc_cands[cc_n].eligible) ++cc_n;
                        }
                    }
                }

                // 4. PersistentSpecMemory candidate (incumbent_rank = 4; disabled on exact BV in BINV=1)
                if (allow_spec_mem_slot && (r.params.temperature <= 0.0f || allow_stoch_sam_slot) &&
                    cc_n < cc::kMaxCandidates) {
                    int32_t sm_tail[ds41::spec_mem::kMaxOrder]{};
                    size_t sm_tail_len = 0u;
                    if (sds.slot_id >= 0 && static_cast<size_t>(sds.slot_id) < engine->slot_history.size()) {
                        const auto& sh = engine->slot_history[static_cast<size_t>(sds.slot_id)];
                        const size_t valid_len = std::min<size_t>(sh.size(), static_cast<size_t>(std::max(0, sds.base_pos)));
                        const size_t take = std::min<size_t>(valid_len, static_cast<size_t>(ds41::spec_mem::kMaxOrder - 1));
                        for (size_t ti = 0u; ti < take; ++ti) sm_tail[sm_tail_len++] = sh[valid_len - take + ti];
                    }
                    sm_tail[sm_tail_len++] = r.last_token;
                    cc_sm_prop = engine->spec_memory.propose_continuation_tracked(sm_tail, sm_tail_len, k_slot);
                    const bool pm_order_ok =
                        (r.params.temperature <= 0.0f) ||
                        cc_sm_prop.exact_point_mass_eligible ||
                        (cc_sm_prop.length > 0 &&
                         static_cast<int32_t>(cc_sm_prop.matched_order[0]) >= engine->stoch_sam_cfg.point_mass_min_order);
                    if (cc_sm_prop.length >= engine->copy_draft_min_len && cc_sm_prop.confidence >= 0.65f && pm_order_ok) {
                        cc::populate_constant_prob(
                            cc_cands[cc_n], cc::Source::SpecMemory, cc_sm_prop.tokens, cc_sm_prop.length,
                            std::clamp(cc_sm_prop.confidence, 0.50f, 0.95f),
                            static_cast<int>(cc_sm_prop.matched_order[0]),
                            engine->copy_draft_min_len, ds41::edit_copy::kFrontMargin, 4u, allow_stoch_sam_slot);
                        if (cc_cands[cc_n].eligible) ++cc_n;
                    }
                }

                // 5. Grace L3 TAGE + Structural-RAS Mode A candidate (incumbent_rank = 5; per-request isolated in BINV=1)
                if (slot_tage_ras && (r.params.temperature <= 0.0f || allow_stoch_sam_slot) &&
                    cc_n < cc::kMaxCandidates) {
                    cc_tage_prop = slot_tage_ras->query_draft(slot_tage_id, k_slot, r.params.temperature);
                    const int min_bypass = std::max(2, engine->copy_draft_min_len);
                    if (cc_tage_prop.bypass_dspark && cc_tage_prop.length >= min_bypass) {
                        cc::populate_per_pos_prob(
                            cc_cands[cc_n], cc::Source::TageRas, cc_tage_prop.tokens, cc_tage_prop.estimated_conf,
                            cc_tage_prop.length, static_cast<int>(cc_tage_prop.provider_len[0]),
                            min_bypass, ds41::edit_copy::kFrontMargin, 5u, allow_stoch_sam_slot);
                        if (cc_cands[cc_n].eligible) ++cc_n;
                    }
                }

                const auto front_dec = cc::plan_front_competition(
                    cc_cands, cc_n, neural_rate,
                    [&](int n) {
                        return use_long_cost
                            ? ds41::staged_swa::long_copy_step_ms(
                                  step_tree_cost_v2, n, c1_kv_delta_ms, drafter_saved)
                            : std::max(5.0, step_tree_cost_v2.primary_ms(n) + other_ms);
                    },
                    cc_long_snap_cap);

                if (cc_pld_queried && engine->c1_adapt_cfg.spec_stats) {
                    ds41::c1::PldSelection stat_sel{};
                    if (front_dec.winner_idx >= 0 && front_dec.winner_source == cc::Source::PLD) {
                        stat_sel.kind     = (front_dec.chosen_k >= cc_pld_cap_ref)
                            ? ds41::c1::PldDecisionKind::FullHit
                            : ds41::c1::PldDecisionKind::PartialHit;
                        stat_sel.use_pld  = true;
                        stat_sel.chosen_k = front_dec.chosen_k;
                    } else {
                        stat_sel.kind = (cc_pld_res.count == 0u)
                            ? ds41::c1::PldDecisionKind::Miss
                            : ds41::c1::PldDecisionKind::FullRejected;
                    }
                    engine->c1_spec_stats.record_pld_lookup(stat_sel, cc_pld_us);
                }

                if (front_dec.winner_idx >= 0 && front_dec.chosen_k > 0) {
                    const auto& w = cc_cands[front_dec.winner_idx];
                    const int wk = front_dec.chosen_k;
                    sds.used_copy_draft = true;
                    sds.k_slot          = wk;
                    sds.k_neural        = 0;
                    sds.neural_idx      = -1;
                    sds.use_block_verify = false;
                    if (w.source == cc::Source::EditCopy) {
                        sds.draft_source = ds41::c1::DraftSource::EditCopy;
                        sds.copy_tokens.assign(w.tokens, w.tokens + wk);
                    } else if (w.source == cc::Source::PLD) {
                        sds.draft_source     = ds41::c1::DraftSource::PLD;
                        sds.pld_result       = cc_pld_res;
                        sds.pld_result.count = static_cast<uint8_t>(std::min(wk, ds41::pld::PldResult::kMaxDraft));
                        for (int j = 0; j < static_cast<int>(sds.pld_result.count); ++j) {
                            sds.pld_result.tokens[j] = w.tokens[j];
                        }
                        if (wk > ds41::pld::PldResult::kMaxDraft) {
                            sds.copy_tokens.assign(w.tokens, w.tokens + wk);
                        }
                    } else if (w.source == cc::Source::LegacyCopy) {
                        if (r.pld_index && wk <= ds41::pld::PldResult::kMaxDraft) {
                            sds.draft_source         = ds41::c1::DraftSource::PLD;
                            sds.pld_result.count     = static_cast<uint8_t>(wk);
                            sds.pld_result.match_len = static_cast<uint8_t>(std::min(cc_legacy_match_len, 255));
                            for (int j = 0; j < wk; ++j) sds.pld_result.tokens[j] = w.tokens[j];
                            sds.copy_match_len       = cc_legacy_match_len;
                        } else {
                            sds.draft_source = ds41::c1::DraftSource::LegacyCopy;
                            sds.copy_tokens.assign(w.tokens, w.tokens + wk);
                        }
                        if (w.needs_pointmass) {
                            sds.use_block_verify = true;
                            const auto snap_f = r.spec_state.freeze_for_draft(
                                r.params.seed, /*use_exact_verify=*/true, /*proposal_cal_enabled=*/false);
                            r.spec_verify_step = snap_f.verify_step;
                            sds.verify_seed    = snap_f.step_seed;
                            any_block_verify_draft = true;
                            for (int j = 0; j < wk; ++j) {
                                sds.sam_specs[j] = ds41::stoch_sam::SamProposalSpec::point_mass(
                                    w.tokens[j], engine->stoch_sam_cfg.point_mass_min_order);
                            }
                        }
                    } else if (w.source == cc::Source::SpecMemory) {
                        sds.draft_source  = ds41::c1::DraftSource::LegacyCopy;
                        sds.used_spec_mem = true;
                        sds.spec_mem_prop = cc_sm_prop;
                        sds.spec_mem_prop.length = wk;
                        sds.copy_tokens.assign(w.tokens, w.tokens + wk);
                        if (w.needs_pointmass) {
                            sds.use_block_verify = true;
                            const auto snap_f = r.spec_state.freeze_for_draft(
                                r.params.seed, /*use_exact_verify=*/true, /*proposal_cal_enabled=*/false);
                            r.spec_verify_step = snap_f.verify_step;
                            sds.verify_seed    = snap_f.step_seed;
                            any_block_verify_draft = true;
                            for (int j = 0; j < wk; ++j) {
                                sds.sam_specs[j] = ds41::stoch_sam::SamProposalSpec::point_mass(
                                    w.tokens[j], static_cast<int32_t>(cc_sm_prop.matched_order[j]));
                            }
                        }
                    } else if (w.source == cc::Source::TageRas) {
                        sds.draft_source  = ds41::c1::DraftSource::LegacyCopy;
                        sds.used_tage_ras = true;
                        sds.copy_tokens.assign(w.tokens, w.tokens + wk);
                        if (w.needs_pointmass) {
                            sds.use_block_verify = true;
                            const auto snap_f = r.spec_state.freeze_for_draft(
                                r.params.seed, /*use_exact_verify=*/true, /*proposal_cal_enabled=*/false);
                            r.spec_verify_step = snap_f.verify_step;
                            sds.verify_seed    = snap_f.step_seed;
                            any_block_verify_draft = true;
                            for (int j = 0; j < wk; ++j) {
                                if (cc_tage_prop.specs[j].kind == ds41::stoch_sam::SamProposalKind::PointMass) {
                                    sds.sam_specs[j] = cc_tage_prop.specs[j];
                                } else {
                                    sds.sam_specs[j] = ds41::stoch_sam::SamProposalSpec::point_mass(
                                        w.tokens[j],
                                        std::max<int32_t>(engine->stoch_sam_cfg.point_mass_min_order,
                                                          static_cast<int32_t>(cc_tage_prop.provider_len[j])));
                                }
                            }
                        }
                    }
                }
            } else {
            // Legacy cascade (DS41_COPY_COMPETE=0, shipped default — 100% unchanged):
            // DS41_EDIT_COPY: earlier text with the changes the answer makes to it. Longer than what the drafter gives.
            if (c1_edit_copy_step && r.edit_copy && k_slot > 0 && copy_sampler_ok && !is_tp2_probe(sds)) {
                const int ec_cap = std::min({
                    engine->edit_copy_cfg.max_k, max_k_pos, max_k_gen, verify_limit - total_verify_rows - root_rows,
                    r.filter.on() ? (ds41::token_list::kMaxRows - 1) : engine->edit_copy_cfg.max_k});
                const auto draft = ds41::edit_copy::draft(r.edit_copy, ec_cap);
                const double drafter_saved = ds41::edit_copy::drafter_ms(static_cast<int>(engine->cfg.world_size), k_slot);
                const double other_ms = c1_kv_delta_ms - drafter_saved;
                const bool use_long_cost = engine->edit_copy_cfg.long_enabled();
                int k = ds41::edit_copy::best_length(
                    draft, r.c1_adapt_state.neural_rate(k_slot, step_tree_cost_v2, c1_kv_delta_ms), 1.0,
                    1.0 - ds41::edit_copy::kFrontMargin, 0.0,
                    [&](int n) {
                        return use_long_cost
                            ? ds41::staged_swa::long_copy_step_ms(
                                  step_tree_cost_v2, n, c1_kv_delta_ms, drafter_saved)
                            : (step_tree_cost_v2.primary_ms(n) + other_ms);
                    });
                if (use_long_cost && k > ds41::kv_layout::kMaxCopyK) {
                    k = ds41::staged_swa::snap_long_copy_k(k, ec_cap);
                }
                if (k > 0 && ds41::edit_copy::take(draft, k, sds.copy_tokens)) {
                    sds.draft_source    = ds41::c1::DraftSource::EditCopy;
                    sds.used_copy_draft = true;
                    sds.k_slot          = k;
                }
            }

            // v0.11.0 Pillar 1: Request-local allocation-free indexed PLD (DS41_C1_PLD=1, strictly C=1).
            // Preserves Shared-Gumbel verification (TVD=0, BINV=1) at T=0 and qualified T>0 without
            // advancing exact-BV RNG counters. Full/partial hits skip DSpark entirely.
            bool pld_c1_attempted = false;
            if (c1_pld_step && idx == 0u && k_slot > 0 && r.pld_index && !sds.used_copy_draft) {
                if (copy_sampler_ok) {
                    pld_c1_attempted = true;
                    const int pld_room = std::min<int>({
                        max_k_pos,
                        max_k_gen,
                        ds41::pld::PldResult::kMaxDraft,
                        is_tp2_probe(sds) ? k_slot : std::max<int>(0, draft_room)
                    });
                    int pld_cap = std::min(k_slot, pld_room);
                    if (pld_cap > 0) {
                        const auto t_pld0 = engine->c1_adapt_cfg.spec_stats
                            ? std::chrono::steady_clock::now()
                            : std::chrono::steady_clock::time_point{};
                        ds41::pld::PldResult pld_res =
                            r.pld_index->propose(std::min(pld_room, std::max(pld_cap, engine->c1_adapt_cfg.pld_max_k)));
                        pld_cap = r.c1_adapt_state.long_copy_target(pld_res, pld_cap, engine->c1_adapt_cfg);
                        pld_res.count = static_cast<uint8_t>(std::min<int>(pld_res.count, pld_cap));
                        const double pld_us = engine->c1_adapt_cfg.spec_stats
                            ? std::chrono::duration<double, std::micro>(
                                  std::chrono::steady_clock::now() - t_pld0).count()
                            : 0.0;
                        const auto pld_sel = r.c1_adapt_state.select_pld_draft(
                            pld_res, pld_cap, engine->c1_adapt_cfg, step_tree_cost_v2,
                            c1_kv_delta_ms, r.spec_state.static_cost.draft_ms(pld_cap));
                        if (engine->c1_adapt_cfg.spec_stats) {
                            engine->c1_spec_stats.record_pld_lookup(pld_sel, pld_us);
                        }
                        if (pld_sel.use_pld && pld_sel.chosen_k > 0) {
                            sds.draft_source     = ds41::c1::DraftSource::PLD;
                            sds.used_copy_draft  = true;
                            sds.k_slot           = pld_sel.chosen_k;
                            sds.k_neural         = 0;
                            sds.neural_idx       = -1;
                            sds.use_block_verify = false;
                            sds.pld_result       = pld_res;
                            sds.pld_result.count = static_cast<uint8_t>(pld_sel.chosen_k);
                            // Opt-in long PLD extension when DS41_EDIT_COPY_LONG is active and match is strong.
                            if (engine->edit_copy_cfg.long_enabled() && !is_tp2_probe(sds) &&
                                r.c1_adapt_state.last_pld_full &&
                                static_cast<int>(pld_res.match_len) >= ds41::c1::C1AdaptiveDepthState::kStrongMatchBypass) {
                                const int long_pld_cap = std::min<int>({
                                    engine->edit_copy_cfg.long_max_k,
                                    max_k_pos,
                                    max_k_gen,
                                    std::max<int>(0, verify_limit - total_verify_rows - root_rows)
                                });
                                if (long_pld_cap > pld_sel.chosen_k) {
                                    int32_t long_buf[ds41::staged_swa::kMaxCopyKLong];
                                    int long_match = 0;
                                    const int long_n = r.pld_index->propose_long(long_buf, long_pld_cap, long_match);
                                    if (long_n > pld_sel.chosen_k &&
                                        long_match >= ds41::c1::C1AdaptiveDepthState::kStrongMatchBypass) {
                                        const int snapped_k = ds41::staged_swa::snap_long_copy_k(long_n, long_pld_cap);
                                        if (snapped_k > pld_sel.chosen_k) {
                                            sds.copy_tokens.assign(long_buf, long_buf + snapped_k);
                                            sds.k_slot = snapped_k;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Task C1 + AdaptiveWideCopyPolicy: Query zero-cost CopyPredictionDrafter BEFORE neural drafter!
            const bool lookup_step = engine->copy_draft_enabled &&
                ds41::edit_copy::lookup_runs(engine->copy_draft_max_chats, pre_partition_elig_count);
            if (!pld_c1_attempted && !sds.used_copy_draft && !sds.offer_copy && k_slot > 0 && lookup_step && allow_copy_slot) {
                const int wide_query_cap = is_tp2_probe(sds) ? k_slot
                    : (active_decode == 1 || (active_decode <= 16 && binv_exact && can_exact_bv_slot))
                    ? std::min(std::min(max_k_pos, max_k_gen),
                               std::min(ds41::runtime::kMaxSpecK, draft_room))
                    : (adapt_wide_step
                        ? std::min(std::min(max_k_pos, max_k_gen),
                                   adapt::copy_cap(k_slot, draft_row_limit, total_verify_rows, rows_reserved))
                        : k_slot);
                if (r.pld_index) {
                    // Compatibility path when DS41_C1_PLD=1 is active on C>=2: zero-alloc lookup from pld_index.
                    const auto pld_res = r.pld_index->propose(std::max(k_slot, wide_query_cap));
                    const int avail = static_cast<int>(pld_res.count);
                    if (avail >= engine->copy_draft_min_len) {
                        const auto wdec = r.wide_copy_policy.choose(
                            avail, r.next_pos, static_cast<int>(pld_res.match_len), std::max(k_slot, wide_query_cap));
                        if (wdec.copy_len >= engine->copy_draft_min_len) {
                            const int take = std::min(avail, wdec.copy_len);
                            sds.draft_source     = ds41::c1::DraftSource::PLD;
                            sds.used_copy_draft  = true;
                            sds.k_slot           = take;
                            sds.pld_result       = pld_res;
                            sds.pld_result.count = static_cast<uint8_t>(take);
                            sds.copy_match_len   = static_cast<int32_t>(pld_res.match_len);
                            if (allow_stoch_sam_slot) {
                                sds.use_block_verify = true;
                                const auto snap_f = r.spec_state.freeze_for_draft(
                                    r.params.seed, /*use_exact_verify=*/true, /*proposal_cal_enabled=*/false);
                                r.spec_verify_step = snap_f.verify_step;
                                sds.verify_seed    = snap_f.step_seed;
                                any_block_verify_draft = true;
                                for (int j = 0; j < sds.k_slot; ++j) {
                                    sds.sam_specs[j] = ds41::stoch_sam::SamProposalSpec::point_mass(
                                        sds.pld_result.tokens[j],
                                        engine->stoch_sam_cfg.point_mass_min_order);
                                }
                            }
                        }
                    }
                } else {
                    auto copy_toks = r.copy_drafter.propose_from_source_tail(std::max(k_slot, wide_query_cap));
                    const int avail = static_cast<int>(copy_toks.size());
                    if (avail >= engine->copy_draft_min_len) {
                        const auto wdec = r.wide_copy_policy.choose(
                            avail, r.next_pos, /*match_context_len=*/8, std::max(k_slot, wide_query_cap));
                        if (wdec.copy_len >= engine->copy_draft_min_len) {
                            copy_toks.resize(static_cast<size_t>(std::min(avail, wdec.copy_len)));
                            sds.draft_source    = ds41::c1::DraftSource::LegacyCopy;
                            sds.used_copy_draft = true;
                            sds.k_slot = static_cast<int32_t>(copy_toks.size());
                            sds.copy_tokens = std::move(copy_toks);
                            if (allow_stoch_sam_slot) {
                                sds.use_block_verify = true;
                                const auto snap_f = r.spec_state.freeze_for_draft(
                                    r.params.seed, /*use_exact_verify=*/true, /*proposal_cal_enabled=*/false);
                                r.spec_verify_step = snap_f.verify_step;
                                sds.verify_seed    = snap_f.step_seed;
                                any_block_verify_draft = true;
                                for (int j = 0; j < sds.k_slot; ++j) {
                                    sds.sam_specs[j] = ds41::stoch_sam::SamProposalSpec::point_mass(
                                        sds.copy_tokens[static_cast<size_t>(j)],
                                        engine->stoch_sam_cfg.point_mass_min_order);
                                }
                            }
                        }
                    }
                }
            }

            // Query PersistentSpecMemory BEFORE neural drafter (disabled on exact BV in BINV=1!)
            if (k_slot > 0 && !sds.used_copy_draft && allow_spec_mem_slot &&
                (r.params.temperature <= 0.0f || allow_stoch_sam_slot)) {
                int32_t sm_tail[ds41::spec_mem::kMaxOrder]{};
                size_t sm_tail_len = 0u;
                if (sds.slot_id >= 0 && static_cast<size_t>(sds.slot_id) < engine->slot_history.size()) {
                    const auto& sh = engine->slot_history[static_cast<size_t>(sds.slot_id)];
                    const size_t valid_len = std::min<size_t>(sh.size(), static_cast<size_t>(std::max(0, sds.base_pos)));
                    const size_t take = std::min<size_t>(valid_len, static_cast<size_t>(ds41::spec_mem::kMaxOrder - 1));
                    for (size_t ti = 0u; ti < take; ++ti) {
                        sm_tail[sm_tail_len++] = sh[valid_len - take + ti];
                    }
                }
                sm_tail[sm_tail_len++] = r.last_token;
                const auto prop = engine->spec_memory.propose_continuation_tracked(sm_tail, sm_tail_len, k_slot);
                const bool pm_order_ok =
                    (r.params.temperature <= 0.0f) ||
                    prop.exact_point_mass_eligible ||
                    (prop.length > 0 && static_cast<int32_t>(prop.matched_order[0]) >= engine->stoch_sam_cfg.point_mass_min_order);
                if (prop.length >= engine->copy_draft_min_len && prop.confidence >= 0.65f && pm_order_ok) {
                    sds.draft_source    = ds41::c1::DraftSource::LegacyCopy;
                    sds.used_copy_draft = true;
                    sds.used_spec_mem   = true;
                    sds.spec_mem_prop   = prop;
                    sds.k_slot          = prop.length;
                    sds.copy_tokens.assign(prop.tokens, prop.tokens + prop.length);
                    if (allow_stoch_sam_slot) {
                        sds.use_block_verify = true;
                        const auto snap_f = r.spec_state.freeze_for_draft(
                            r.params.seed, /*use_exact_verify=*/true, /*proposal_cal_enabled=*/false);
                        r.spec_verify_step = snap_f.verify_step;
                        sds.verify_seed    = snap_f.step_seed;
                        any_block_verify_draft = true;
                        for (int j = 0; j < sds.k_slot; ++j) {
                            sds.sam_specs[j] = ds41::stoch_sam::SamProposalSpec::point_mass(
                                prop.tokens[j], static_cast<int32_t>(prop.matched_order[j]));
                        }
                    }
                }
            }

            // Grace L3 TAGE + Structural-RAS Mode A (per-request isolated in BINV=1!)
            if (k_slot > 0 && !sds.used_copy_draft && slot_tage_ras &&
                (r.params.temperature <= 0.0f || allow_stoch_sam_slot)) {
                const auto tprop = slot_tage_ras->query_draft(slot_tage_id, k_slot, r.params.temperature);
                const int min_bypass = std::max(2, engine->copy_draft_min_len);
                if (tprop.bypass_dspark && tprop.length >= min_bypass) {
                    sds.draft_source    = ds41::c1::DraftSource::LegacyCopy;
                    sds.used_copy_draft = true;
                    sds.used_tage_ras   = true;
                    sds.k_slot          = tprop.length;
                    sds.copy_tokens.assign(tprop.tokens, tprop.tokens + tprop.length);
                    if (allow_stoch_sam_slot) {
                        sds.use_block_verify = true;
                        const auto snap_f = r.spec_state.freeze_for_draft(
                            r.params.seed, /*use_exact_verify=*/true, /*proposal_cal_enabled=*/false);
                        r.spec_verify_step = snap_f.verify_step;
                        sds.verify_seed    = snap_f.step_seed;
                        any_block_verify_draft = true;
                        for (int j = 0; j < sds.k_slot; ++j) {
                            if (tprop.specs[j].kind == ds41::stoch_sam::SamProposalKind::PointMass) {
                                sds.sam_specs[j] = tprop.specs[j];
                            } else {
                                sds.sam_specs[j] = ds41::stoch_sam::SamProposalSpec::point_mass(
                                    tprop.tokens[j],
                                    std::max<int32_t>(engine->stoch_sam_cfg.point_mass_min_order,
                                                      static_cast<int32_t>(tprop.provider_len[j])));
                            }
                        }
                    }
                }
            }
            } // end DS41_COPY_COMPETE front-of-step branch

            // Grace-CPU Read-Only Global Corpus Suffix Tree Mode B
            // (Cold-start / unseen-phrase complement when per-request SAM < 4; strictly immutable -> 100% BINV=1!)
            if (k_slot > 0 && !sds.used_copy_draft && allow_copy_slot &&
                engine->corpus_suffix_cfg.enabled &&
                engine->corpus_suffix_cfg.mode_b_enabled &&
                engine->corpus_suffix_tree.active()) {
                constexpr size_t kCsHistCap = 256u;
                int32_t cs_hist[kCsHistCap + 1u]{};
                size_t cs_hist_len = 0u;
                if (sds.slot_id >= 0 && static_cast<size_t>(sds.slot_id) < engine->slot_history.size()) {
                    const auto& sh = engine->slot_history[static_cast<size_t>(sds.slot_id)];
                    const size_t valid_len = std::min<size_t>(sh.size(), static_cast<size_t>(std::max(0, sds.base_pos)));
                    const size_t take = std::min<size_t>(valid_len, kCsHistCap);
                    for (size_t ti = 0u; ti < take; ++ti) {
                        cs_hist[cs_hist_len++] = sh[valid_len - take + ti];
                    }
                }
                cs_hist[cs_hist_len++] = r.last_token;
                const int32_t per_req_sam_l = ds41::corpus_suffix::compute_per_request_sam_match_len(
                    cs_hist, cs_hist_len, 8, kCsHistCap);
                const auto cprop = engine->corpus_suffix_tree.propose_cold_start_complement(
                    cs_hist, cs_hist_len, k_slot, per_req_sam_l,
                    engine->corpus_suffix_cfg, engine->static_spec_cost);
                const int min_cb = std::max(engine->copy_draft_min_len, engine->corpus_suffix_cfg.mode_b_min_chain_len);
                if (cprop.profitable && cprop.length >= min_cb) {
                    sds.draft_source    = ds41::c1::DraftSource::LegacyCopy;
                    sds.used_copy_draft = true;
                    sds.k_slot          = cprop.length;
                    sds.copy_tokens.assign(cprop.tokens, cprop.tokens + cprop.length);
                    if (allow_stoch_sam_slot) {
                        sds.use_block_verify = true;
                        const auto snap_f = r.spec_state.freeze_for_draft(
                            r.params.seed, /*use_exact_verify=*/true, /*proposal_cal_enabled=*/false);
                        r.spec_verify_step = snap_f.verify_step;
                        sds.verify_seed    = snap_f.step_seed;
                        any_block_verify_draft = true;
                        for (int j = 0; j < sds.k_slot; ++j) {
                            sds.sam_specs[j] = ds41::stoch_sam::SamProposalSpec::point_mass(
                                cprop.tokens[j],
                                std::max<int32_t>(engine->stoch_sam_cfg.point_mass_min_order,
                                                  cprop.match_len[j]));
                        }
                    }
                }
            }

            if (sds.k_slot > 0 && !sds.used_copy_draft) {
                if (use_spec_eagle3 || use_spec_dspark) {
                    ds41::SampleParams sp_req = sp_req_base;
                    if (r.filter.on()) {
                        sp_req.top_p = r.filter.top_p;
                    }
                    if (can_exact_bv_slot) {
                        sds.use_block_verify = true;
                        const auto snap_f = r.spec_state.freeze_for_draft(
                            r.params.seed, /*use_exact_verify=*/true, engine->proposal_calibrate_enabled);
                        r.spec_verify_step = snap_f.verify_step;
                        sds.verify_seed    = snap_f.step_seed;
                        sp_req.seed        = sds.verify_seed;
                        any_block_verify_draft = true;
                    } else {
                        (void)r.spec_state.freeze_for_draft(
                            r.params.seed, /*use_exact_verify=*/false, engine->proposal_calibrate_enabled);
                    }
                    sds.neural_idx = static_cast<int32_t>(neural_slot_ids.size());
                    neural_slot_ids.push_back(r.slot_id);
                    neural_in_tokens.push_back(r.last_token);
                    neural_anchor_pos.push_back(r.next_pos - 1);
                    neural_sps.push_back(sp_req);
                    if (sds.k_slot > max_k_neural) max_k_neural = sds.k_slot;
                    // DS41_GREEDY_LONG_DRAFTS (W<=2) or DS41_GREEDY_TREE_V2 (W=4):
                    // draft past a whole block only when the last step's primary prefix nearly all held
                    // (branch tokens are never counted in last_prefix_hits).
                    // The plan still covers `k_slot` drafts; extend_full_draft() decides about the rest.
                    const bool allow_greedy_long_draft =
                        (engine->c1_opt_tree_cfg.long_drafts && tp2_gov_step) ||
                        engine->c1_opt_tree_cfg.w4_long_drafts;
                    if (allow_greedy_long_draft && c1_adapt_depth_step &&
                        elig_ids.size() == 1u && r.params.temperature <= 0.0f && trace_root == 0 &&
                        sds.k_slot >= ds41::kDsparkBlockSize &&
                        r.last_prefix_hits >= ds41::kDsparkBlockSize - 1) {
                        max_k_neural = std::max(max_k_neural, std::min({
                            engine->c1_adapt_cfg.effective_max_k(r.next_pos),
                            ds41::runtime::kMaxSpecK, max_k_pos, max_k_gen, verify_limit - 1}));
                    }
                } else {
                    sds.k_slot = 0; // copy-only mode missed -> single target token
                }
            }

            total_verify_rows += (sds.k_slot + 1);
            if (adapt_wide_step) max_spec_k_cap = std::max(max_spec_k_cap, static_cast<int>(sds.k_slot));
            dec_slots.push_back(std::move(sds));
        }

        // audit P1-6: Budget rectangular neural draft capacity `B_sp * max_k_neural`
        // in addition to verification rows `sum(K_i + 1)` BEFORE broadcasting!
        // Ensures heterogeneous-K batches (e.g., B=16 with mixed K=5 and K=1 on a 64-row config)
        // never overflow `draft_dspark_block` (`M_d = B * max_k_neural <= max_batch_tokens`) or
        // `kMaxDecodeBatch * kMaxSpecK` / `logits_buf_rows`.
        if (!neural_slot_ids.empty()) {
            const int B_sp = static_cast<int>(neural_slot_ids.size());
            const int max_draft_rows = std::min(
                engine->max_prefill_chunk,
                static_cast<int>(max_active_requests(engine)) * ds41::runtime::kMaxSpecK);
            const int logits_cap = std::max(1, engine->tp4_runtime.logits_buf_rows());
            const int rect_k_cap = std::min(
                std::min(ds41::runtime::kMaxSpecK, logits_cap),
                max_draft_rows / B_sp);
            if (rect_k_cap <= 0) {
                neural_slot_ids.clear();
                neural_in_tokens.clear();
                neural_anchor_pos.clear();
                neural_sps.clear();
                max_k_neural = 0;
                any_block_verify_draft = false;
                total_verify_rows = 0;
                for (auto& sds : dec_slots) {
                    if (!sds.used_copy_draft && sds.neural_idx >= 0) {
                        sds.k_slot = 0;
                        sds.neural_idx = -1;
                        sds.use_block_verify = false;
                    }
                    total_verify_rows += (sds.k_slot + 1);
                }
            } else if (max_k_neural > rect_k_cap) {
                max_k_neural = 0;
                total_verify_rows = 0;
                for (auto& sds : dec_slots) {
                    if (!sds.used_copy_draft && sds.neural_idx >= 0) {
                        if (sds.k_slot > rect_k_cap) sds.k_slot = rect_k_cap;
                        if (sds.k_slot > max_k_neural) max_k_neural = sds.k_slot;
                    }
                    total_verify_rows += (sds.k_slot + 1);
                }
            }
        }

        if (!dec_slots.empty()) {
            StepProfileStats* dp = engine->decode_prof.enabled ? &engine->decode_prof : nullptr;
            if (dp) {
                engine->cluster.set_profiler(dp);
                engine->engram_store.set_profiler(dp);
            }
            auto t_dec0 = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            // Match the pre-draft guard. Peer-dependent post-draft K changes
            // the exact verifier's random stream just as pre-draft pruning does.
            const bool smdp_rls_step =
                !binv_exact_bv_step && engine->smdp_rls_enabled && use_spec_dspark && !use_spec_eagle3;
            const bool use_gumbel_top8_step =
                use_spec_dspark && !use_spec_eagle3 &&
                engine->tp4_runtime.gumbel_top8_active() &&
                !any_block_verify_draft;
            const auto policy_ranks = ds41::tp::tp_feature_policy(static_cast<int>(engine->cfg.world_size));
            const bool routing_step = ds41::routing::eligible(engine->c1_routing_tree, binv_exact, step_verify_mode) &&
                policy_ranks.sampled_tree && use_gumbel_top8_step && engine->c1_bayes_dynamic_tree_enabled &&
                dec_slots.size() == 1u && !dec_slots[0].use_block_verify && !smdp_rls_step;
            const bool c1_dink_active =
                !routing_step && !binv_exact_bv_step && (!smdp_rls_step) &&
                (dec_slots.size() == 1u) && engine->c1_dink_ctrl.cfg.enabled &&
                use_spec_dspark && !use_spec_eagle3;
            const bool c1_bayes_tree_active =
                (!smdp_rls_step) && (!c1_dink_active) &&
                (dec_slots.size() == 1u) && engine->c1_bayes_dynamic_tree_enabled &&
                use_gumbel_top8_step;
            const auto& policy = engine->tree_policy;
            const bool c1_t1 = c1_bayes_tree_active && policy_ranks.c1_t1 &&
                step_verify_mode == ds41::bverify::SpecVerifyMode::Gumbel &&
                engine->reqs.at(dec_slots[0].req_id).params.temperature == 1.f;
            const bool prose_step = c1_t1 && policy.prose && engine->c1_tree_ratio_plan &&
                dec_slots[0].base_pos <= ds41::StaticSpecCostTable::kPositions[0];
            const bool b2_step = c1_t1 && engine->tp4_runtime.b2_adapter_active() &&
                !engine->tp4_runtime.has_causal_refiner();
            const bool budget_step = policy.use_budget(b2_step, engine->c1_tree_min_k);
            int b2_k_limit = budget_step ? engine->reqs.at(dec_slots[0].req_id).b2_budget.limit()
                                         : ds41::runtime::kMaxSpecK;
            const bool tree_v2_plant_obs =
                engine->c1_tree_cost_v2.enabled && engine->c1_tree_cost_v2.plant_id &&
                !binv_exact && (dec_slots.size() == 1u);
            const auto t_c1_step0 = (c1_dink_active || smdp_rls_step || tree_v2_plant_obs ||
                                     (c1_bayes_tree_active && !engine->c1_tree_ratio_plan))
                ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            ds41::c1_dink::C1DinkelbachPlan c1_dink_plan{};
            bool c1_dink_planned = false;
            bool wpr_applied_this_step = false;
            ds41::p23b::WprV2StepProvenance wpr_step_prov{};
            bool tree_v2_step_planned = false;
            bool tree_v2_step_sampled = false;
            int32_t tree_v2_planned_k = 0;
            int32_t tree_v2_planned_f = 0;
            int32_t tree_v2_planned_fork_rows = 0;
            double tree_v2_pred_emit = 1.0;
            double tree_v2_planned_ms = 0.0;
            int64_t tree_v2_kv_delta_us = 0;
            ds41::c1::LongDraft long_draft{}; // DS41_GREEDY_LONG_DRAFTS: rows to add behind a full plan

            // Match the requested C1 fork budget; defer parked prefix donor eviction until
            // the tree planner actually commits to needing more fork slots than truly free ones.
            const int32_t scratch_limit = c1_bayes_tree_active && use_gumbel_top8_step
                ? std::clamp<int32_t>(engine->c1_tree_max_forks, 1, kMaxWireForkBranches) : 2;
            ds41::fork_tail::ForkSlotBudget fork_slot_budget{};
            int32_t num_free_fork_slots = 0;
            bool fork_evict_fatal = false;
            const auto is_active_req_slot = [&](int32_t slot) -> bool {
                for (const auto& kv : engine->reqs) {
                    if (kv.second.slot_id == slot) return true;
                }
                return false;
            };
            const bool can_try_spec_fork = [&]() -> bool {
                if (!engine->spec_fork_enabled || !use_spec_dspark || use_spec_eagle3) return false;
                if (dec_slots.size() != 1u || neural_slot_ids.size() != 1u) return false;
                if (is_tp2_probe(dec_slots[0])) return false; // a fork adds rows
                const int min_fork_k = routing_step ? 1 : 2;
                if (dec_slots[0].k_slot < min_fork_k || max_k_neural < min_fork_k) return false;
                if (engine->cfg.max_slots < 2u) return false;
                if (total_verify_rows + 1 > verify_limit) return false;
                const auto& r0 = engine->reqs.at(dec_slots[0].req_id);
                if (r0.grammar.checks(r0.generated)) return false;
                if (r0.filter.on() && dec_slots[0].use_block_verify) return false;
                // (BINV=1): Under Block/Token verify, B==1-only fork depends on co-batching &
                // `num_free_fork_slots` -> disable in BINV=1 unless opted in via `DS41_SPEC_FORK_IN_BINV=1`
                // so C1 solo == C8 concurrent == 8/8 at T=1.0! (Shared-Gumbel fork remains 100% ON!)
                if (binv_exact && dec_slots[0].use_block_verify && !engine->spec_fork_in_binv) {
                    return false;
                }
                // Greedy T<=0 is 0-ULP on W=1 and W=4; stochastic T>0 fork uses:
                //   - Shared-Gumbel Top-16 (`use_gumbel_top8_step`): 0-ULP pointwise exact (F<=4) on W=1 & W=4
                //     with ZERO `save_draft_logits`, ZERO `keep_full_logits`, and ZERO extra RoCE hops!
                //   - W==1 non-Top8, Block/Token verify: exact FP64 Stage-1+Stage-2 residual fork
                //     (`verify_selective_fork_exact_fp64`, F<=1). With Gumbel verify the target's draws decide (F<=1).
                //   - W>1 (TP4) Block/Token verify: exact GPU-native zero-extra-hop BlockVerify 1-row fork (F<=1)
                if (r0.params.temperature > 0.0f) {
                    if (!std::isfinite(r0.params.top_p) || r0.params.top_p < 1.0f || r0.params.top_k > 0) {
                        return false;
                    }
                    if (!use_gumbel_top8_step) {
                        if (engine->cfg.world_size > 1u && !dec_slots[0].use_block_verify) {
                            return false;
                        }
                        if (total_verify_rows + 1 > engine->tp4_runtime.logits_buf_rows()) {
                            return false;
                        }
                    }
                }
                // On tail drain (active_reqs <= 2, e.g. C16 last 1-2 requests),
                // count reclaimable parked prefix donors without evicting any yet;
                // actual eviction is deferred until the planner commits to fc.num_forks > num_truly_free.
                const bool allow_parked_evict =
                    (engine->reqs.size() <= 2u) && (engine->parked_mgr.parked_count() > 0u);
                const int32_t src_slot_id = dec_slots[0].slot_id;
                const int32_t evictable_parked = allow_parked_evict
                    ? engine->parked_mgr.count_evictable_slots_if(
                          scratch_limit,
                          [&](int32_t s) { return s != src_slot_id && !is_active_req_slot(s); })
                    : 0;
                fork_slot_budget = ds41::fork_tail::plan_fork_slot_budget(
                    engine->slot_in_use, src_slot_id, scratch_limit, allow_parked_evict, evictable_parked);
                num_free_fork_slots = fork_slot_budget.total_available();
                return num_free_fork_slots > 0;
            }();
            if (fork_evict_fatal || engine->fatal_faulted || engine->terminal_fault ||
                kv_vmm_is_faulted(engine)) {
                return DS41_ERR_INTERNAL;
            }

            auto& draft_toks  = dsc.draft_toks;
            auto& draft_confs = dsc.draft_confs;
            draft_toks.clear();
            draft_confs.clear();
            if (dp) dp->host_plan_ms += StepProfileStats::ms_since(t_plan0);
            int32_t fork_prim_toks[ds41::runtime::kMaxSpecK]{};
            int32_t fork_sib_toks[ds41::runtime::kMaxSpecK]{};
            int32_t fork_sib2_toks[ds41::runtime::kMaxSpecK]{};
            double  fork_p1[ds41::runtime::kMaxSpecK]{};
            double  fork_p2[ds41::runtime::kMaxSpecK]{};
            double  fork_p3[ds41::runtime::kMaxSpecK]{};
            for (int j = 0; j < ds41::runtime::kMaxSpecK; ++j) {
                fork_prim_toks[j] = -1;
                fork_sib_toks[j]  = -1;
                fork_sib2_toks[j] = -1;
            }
            bool    fork_top2_ready = false;
            bool    fork_is_gumbel_posterior = false;
            bool    bv_sparse_support_ready = false;
            ds41::runtime::Ds41Tp4Runtime::DraftSparseSupportRow bv_sparse_rows[ds41::runtime::kMaxSpecK]{};
            double  bv_sparse_entropy_q[ds41::runtime::kMaxSpecK]{};
            ds41::ot_fork::SparseForkSupport bv_sparse_fork_sup{};
            bool    bv_sparse_fork_active = false;
            const bool use_bv_sparse_ot_fork_step =
                can_try_spec_fork && !use_gumbel_top8_step &&
                dec_slots[0].use_block_verify &&
                engine->sparse_ot_fork_cfg.enabled &&
                (engine->sparse_ot_fork_cfg.max_f > 0);
            struct PlannedForkBranch {
                int32_t depth    = -1;
                int32_t alt_tok  = -1;
                int32_t fork_len = 1;
            };
            int32_t           planned_num_forks = 0;
            PlannedForkBranch planned_forks[kMaxWireForkBranches]{};
            int32_t           planned_fork0_cont_depth = -1;
            int32_t           planned_fork0_cont_alt   = -1;
            int32_t           planned_fork0_cont_toks[ds41::ctrl::kMaxWireForkCont] = {
                -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
            };
            bool              planned_fork0_is_union = false;
            bool              planned_fork0_union_extended_alt0 = false;
            bool              c1_union_probs_ready = false;
            int32_t           c1_union_k_orig = 0;
            double            c1_union_q[ds41::runtime::kMaxSpecK]{};
            double            c1_union_s1[ds41::runtime::kMaxSpecK]{};
            double            c1_union_s2[ds41::runtime::kMaxSpecK]{};
            double            c1_union_fork0_cont_ev = 0.0;

            int actual_dspark_body_rows = 0;
            ds41::seam_overlap::DsparkSeamPrewarm seam_prewarm;
            seam_prewarm.reset();
            if (trace_step) trace.draft0 = trace.draft1 = std::chrono::steady_clock::now();
            if (!neural_slot_ids.empty()) {
                const int B_sp = static_cast<int>(neural_slot_ids.size());
                draft_toks.assign(static_cast<size_t>(B_sp) * static_cast<size_t>(max_k_neural), 0);
                draft_confs.assign(static_cast<size_t>(B_sp) * static_cast<size_t>(max_k_neural), -1.0f);

                if (use_spec_eagle3) {
                    if (!flush_pending_async_checkpoint_locked(engine)) return DS41_ERR_INTERNAL;
                    auto tdraft = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    std::string derr;
                    if (!engine->tp4_runtime.draft_eagle3_block(
                            neural_slot_ids.data(), neural_in_tokens.data(), neural_anchor_pos.data(),
                            B_sp, max_k_neural, neural_sps.data(), engine->spec_gcouple,
                            draft_toks.data(), &derr, draft_confs.data())) {
                        std::fprintf(stderr, "[ds41_engine] rank=0 draft_eagle3_block failed: %s\n", derr.c_str());
                        return DS41_ERR_INTERNAL;
                    }
                    if (dp) dp->dspark_draft_ms += StepProfileStats::ms_since(tdraft);
                } else {
                    // Dynamic K is per request. A deeper peer must not enlarge its
                    // bidirectional attention context, even on a graph replay.
                    int32_t slot_depth[ds41::kMaxSlots]{};
                    const int32_t* exact_slot_k = nullptr;
                    if ((binv_exact_bv_step || adapt_depth_step || plan_before_draft_step) && B_sp > 1 && max_k_neural > ds41::kDsparkBlockSize) {
                        for (const auto& s : dec_slots) {
                            if (s.neural_idx >= 0) slot_depth[s.neural_idx] = s.k_slot;
                        }
                        exact_slot_k = slot_depth;
                    }
                    const bool wide_step = ds41::predraft_p27d::wide_step_mark(
                        engine->dspark_blk_by_chats, active_decode, B_sp, max_k_neural, step_c16_blk, binv_exact_bv_step);
                    const int eff_physical_blk_override =
                        (step_physical_blk_override == 2 && max_k_neural > 0 && max_k_neural <= 2 &&
                         !binv_exact_bv_step && !engine->tp4_runtime.has_causal_refiner())
                        ? 2 : 0;
                    const int dispatch_tile_cap = engine->tp4_runtime.dspark_dispatch_tile_cap(
                        B_sp, max_k_neural, wide_step, eff_physical_blk_override);
                    const bool need_extract_top2_fork =
                        can_try_spec_fork && !use_gumbel_top8_step && !use_bv_sparse_ot_fork_step;
                    // (P0-A fix): Keep `capture_trace_draft_eff` separate from `save_draft_logits_eff`
                    // so `DS41_TRACE_DUMP_PATH` NEVER disables `GSAMPLE_TOP8 + BAYES_TOP16`!
                    const bool save_draft_logits_eff   = any_block_verify_draft || need_extract_top2_fork;
                    const bool capture_trace_draft_eff = engine->trace_dump_enabled;
                    bool has_prop_scales = false;
                    uint64_t prop_scales_u64 = 0ULL;
                    // Per-request causal 5x4 (c_B, c_M)[j][H] + Multi-Depth q_mix (j = 0..K-1)
                    const bool p19c_5x4_step =
                        any_block_verify_draft && !use_gumbel_top8_step &&
                        engine->propcal_p19c_cfg.enabled_5x4;
                    const bool p19c_online_step =
                        p19c_5x4_step && engine->propcal_p19c_cfg.online_enabled;
                    const bool skip_p19c_qmix_for_w1_fork =
                        (engine->cfg.world_size == 1u && can_try_spec_fork);
                    const bool p19c_qmix_step =
                        any_block_verify_draft && !use_gumbel_top8_step &&
                        engine->stoch_sam_cfg.enabled &&
                        engine->propcal_p19c_cfg.qmix_all_depths &&
                        !skip_p19c_qmix_for_w1_fork;
                    std::vector<ds41::propcal_p19c::DevicePropCalTable5x4> p19c_tables;
                    std::vector<ds41::propcal_p19c::DeviceSlotSuffixTable> p19c_suffix_tbls;
                    if (p19c_5x4_step) {
                        p19c_tables.resize(static_cast<size_t>(B_sp),
                                           ds41::propcal_p19c::DevicePropCalTable5x4::identity());
                        for (auto& sds : dec_slots) {
                            if (sds.used_copy_draft || sds.neural_idx < 0 || sds.neural_idx >= B_sp) continue;
                            auto& req_mut = engine->reqs.at(sds.req_id);
                            if (sds.use_block_verify && req_mut.params.temperature > 0.0f) {
                                p19c_tables[static_cast<size_t>(sds.neural_idx)] =
                                    req_mut.propcal_p19c.freeze_for_step();
                                sds.p19c_5x4_frozen = true;
                            }
                        }
                    }
                    if (p19c_qmix_step) {
                        p19c_suffix_tbls.resize(static_cast<size_t>(B_sp));
                        for (auto& tbl : p19c_suffix_tbls) {
                            ds41::propcal_p19c::suffix_table_clear(tbl);
                        }
                        for (auto& sds : dec_slots) {
                            if (sds.used_copy_draft || sds.neural_idx < 0 || sds.neural_idx >= B_sp) continue;
                            const auto& req_ref = engine->reqs.at(sds.req_id);
                            if (!sds.use_block_verify || req_ref.params.temperature <= 0.0f) continue;
                            auto& tbl = p19c_suffix_tbls[static_cast<size_t>(sds.neural_idx)];
                            const int32_t* hptr = nullptr;
                            size_t hlen = 0u;
                            if (sds.slot_id >= 0 && static_cast<size_t>(sds.slot_id) < engine->slot_history.size()) {
                                const auto& sh = engine->slot_history[static_cast<size_t>(sds.slot_id)];
                                hlen = std::min<size_t>(sh.size(), static_cast<size_t>(std::max(0, sds.base_pos)));
                                hptr = sh.data();
                            }
                            ds41::propcal_p19c::build_slot_suffix_table_from_history(
                                tbl, hptr, hlen, req_ref.last_token, req_ref.sam_cal_p19c,
                                static_cast<float>(std::min(engine->propcal_p19c_cfg.qmix_alpha_max,
                                                            engine->stoch_sam_cfg.alpha_order5_plus)),
                                static_cast<float>(engine->propcal_p19c_cfg.qmix_min_alpha));
                            // Also populate chain_sam_tok[0..K-1] from SpecMemory when NOT isolated by BINV=1!
                            if (engine->spec_mem_enabled && !(binv_exact && sds.use_block_verify) &&
                                tbl.init_ctx_len >= ds41::propcal_p19c::kSuffixMinOrder) {
                                const auto cprop = engine->spec_memory.propose_continuation(
                                    tbl.init_ctx, static_cast<size_t>(tbl.init_ctx_len), max_k_neural);
                                if (cprop.length >= 1 && cprop.confidence >= 0.50f) {
                                    int32_t exp_prev = req_ref.last_token;
                                    for (int j = 0; j < cprop.length && j < max_k_neural && j < ds41::bverify::kBvMaxK; ++j) {
                                        const int32_t ord = static_cast<int32_t>(cprop.matched_order[j]);
                                        if (cprop.tokens[j] >= 0 && ord >= ds41::propcal_p19c::kSuffixMinOrder) {
                                            tbl.chain_expected_prev[j] = exp_prev;
                                            tbl.chain_sam_tok[j]       = cprop.tokens[j];
                                            tbl.chain_order[j]         = ord;
                                            tbl.chain_p_hat[j]         = static_cast<float>(
                                                req_ref.sam_cal_p19c.predict_p_hat(ord, /*cross_session=*/true));
                                            tbl.active = 1u;
                                            exp_prev = cprop.tokens[j];
                                        } else {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (B_sp <= dispatch_tile_cap) {
                        std::string p19err;
                        if (!engine->tp4_runtime.set_p19c_draft_state(
                                p19c_5x4_step ? p19c_tables.data() : nullptr,
                                p19c_qmix_step ? p19c_suffix_tbls.data() : nullptr,
                                B_sp, p19c_5x4_step, p19c_online_step, p19c_qmix_step, &p19err)) {
                            std::fprintf(stderr, "[ds41_engine] rank=0 set_p19c_draft_state failed: %s\n", p19err.c_str());
                            return DS41_ERR_INTERNAL;
                        }
                    }
                    if (!p19c_5x4_step && engine->proposal_calibrate_enabled) {
                        // Read frozen per-request RequestSpecState scales (never engine-global!).
                        float batch_bs = 1.0f;
                        float batch_ms = 1.0f;
                        bool scales_set = false;
                        bool scales_uniform = true;
                        for (const auto& sds : dec_slots) {
                            if (sds.neural_idx < 0) continue;
                            const auto& rq = engine->reqs.at(sds.req_id);
                            if (!rq.spec_state.frozen_snap.prop_step_active) continue;
                            if (!scales_set) {
                                batch_bs = rq.spec_state.frozen_snap.base_scale;
                                batch_ms = rq.spec_state.frozen_snap.mk_scale;
                                prop_scales_u64 = rq.spec_state.frozen_snap.prop_scales_u64;
                                scales_set = true;
                            } else if (rq.spec_state.frozen_snap.prop_scales_u64 != prop_scales_u64) {
                                scales_uniform = false;
                            }
                        }
                        if (scales_set && (!binv_exact || scales_uniform)) {
                            has_prop_scales = true;
                            std::string serr;
                            if (!engine->tp4_runtime.set_proposal_scales(batch_bs, batch_ms, true, &serr)) {
                                std::fprintf(stderr, "[ds41_engine] rank=0 set_proposal_scales failed: %s\n", serr.c_str());
                                return DS41_ERR_INTERNAL;
                            }
                        } else {
                            (void)engine->tp4_runtime.set_proposal_scales(1.0f, 1.0f, false);
                        }
                    } else {
                        (void)engine->tp4_runtime.set_proposal_scales(1.0f, 1.0f, false);
                    }
                    // Stage strictly per-request (`BINV=1`) OCO logit inverse temperatures,
                    // continuous `SAM/TAGE` soft-prior tables, and per-slot `HfdThinkGuard` masks!
                    std::vector<float> p25b_oco_inv_tau;
                    bool p25b_oco_step = false;
                    if (!p19c_5x4_step && engine->oco_gumbel_cfg.enabled &&
                        engine->oco_gumbel_cfg.logit_temp_enabled) {
                        p25b_oco_inv_tau.assign(static_cast<size_t>(B_sp), 1.0f);
                        for (const auto& sds : dec_slots) {
                            if (sds.used_copy_draft || sds.neural_idx < 0 || sds.neural_idx >= B_sp) continue;
                            const auto& rq = engine->reqs.at(sds.req_id);
                            const float itau = rq.spec_state.frozen_snap.oco_inv_tau;
                            p25b_oco_inv_tau[static_cast<size_t>(sds.neural_idx)] = itau;
                            if (std::fabs(itau - 1.0f) > 1e-4f) {
                                p25b_oco_step = true;
                            }
                        }
                    }
                    std::vector<ds41::p25b::DeviceSamSoftPriorTable> p25b_sp_tbls;
                    bool p25b_sp_step = false;
                    if (!p19c_qmix_step && engine->sam_soft_prior_cfg.enabled) {
                        p25b_sp_tbls.resize(static_cast<size_t>(B_sp));
                        for (auto& tbl : p25b_sp_tbls) {
                            ds41::p25b::soft_prior_table_clear(tbl);
                        }
                        for (const auto& sds : dec_slots) {
                            if (sds.used_copy_draft || sds.neural_idx < 0 || sds.neural_idx >= B_sp) continue;
                            const auto& rq = engine->reqs.at(sds.req_id);
                            auto& tbl = p25b_sp_tbls[static_cast<size_t>(sds.neural_idx)];
                            const int32_t* hptr = nullptr;
                            size_t hlen = 0u;
                            if (sds.slot_id >= 0 && static_cast<size_t>(sds.slot_id) < engine->slot_history.size()) {
                                const auto& sh = engine->slot_history[static_cast<size_t>(sds.slot_id)];
                                hlen = std::min<size_t>(sh.size(), static_cast<size_t>(std::max(0, sds.base_pos)));
                                hptr = sh.data();
                            }
                            int32_t tage_tok0  = -1;
                            int32_t tage_provider_len0 = 0;
                            float   tage_conf0 = 0.0f;
                            ds41::tage_ras::TageRasPredictor* slot_tr =
                                rq.spec_state.local_tage_ras ? rq.spec_state.local_tage_ras.get() : engine->tage_ras.get();
                            const int32_t slot_tr_id = rq.spec_state.local_tage_ras ? 0 : sds.slot_id;
                            if (slot_tr) {
                                const auto tq = slot_tr->query_draft(slot_tr_id, 1, rq.params.temperature);
                                if (tq.length >= 1 && tq.tokens[0] >= 0) {
                                    tage_tok0  = tq.tokens[0];
                                    tage_provider_len0 = (tq.from_ras[0] != 0u)
                                        ? 8 : static_cast<int32_t>(tq.provider_len[0]);
                                    tage_conf0 = tq.estimated_conf[0];
                                }
                            }
                            ds41::p25b::build_sam_soft_prior_table_from_history(
                                tbl, hptr, hlen, rq.last_token, engine->sam_soft_prior_cfg,
                                tage_tok0, tage_provider_len0, tage_conf0);
                            if (tbl.active != 0u) {
                                p25b_sp_step = true;
                            }
                        }
                    }
                    const bool p25b_hfd_gate_step =
                        engine->hfd_think_guard_cfg.enabled && engine->tp4_runtime.hfd_enabled();
                    bool p25b_hfd_any_allowed = true;
                    bool p25b_hfd_all_allowed = true;
                    std::vector<int32_t> p25b_hfd_masked_slots;
                    if (p25b_hfd_gate_step) {
                        p25b_hfd_any_allowed = false;
                        p25b_hfd_all_allowed = true;
                        p25b_hfd_masked_slots.assign(static_cast<size_t>(B_sp), -1);
                        for (const auto& sds : dec_slots) {
                            if (sds.used_copy_draft || sds.neural_idx < 0 || sds.neural_idx >= B_sp) continue;
                            const auto& rq = engine->reqs.at(sds.req_id);
                            const bool allow = rq.spec_state.frozen_snap.hfd_allow;
                            if (allow) {
                                p25b_hfd_any_allowed = true;
                                p25b_hfd_masked_slots[static_cast<size_t>(sds.neural_idx)] = sds.slot_id;
                            } else {
                                p25b_hfd_all_allowed = false;
                            }
                        }
                    }
                    if (B_sp <= dispatch_tile_cap) {
                        std::string p25err;
                        const bool pass_hmask = p25b_hfd_gate_step && p25b_hfd_any_allowed && !p25b_hfd_all_allowed;
                        if (!engine->tp4_runtime.set_p25b_draft_state(
                                p25b_oco_step ? p25b_oco_inv_tau.data() : nullptr,
                                p25b_sp_step ? p25b_sp_tbls.data() : nullptr,
                                pass_hmask ? p25b_hfd_masked_slots.data() : nullptr,
                                B_sp, p25b_oco_step, p25b_sp_step,
                                p25b_hfd_gate_step, p25b_hfd_any_allowed, p25b_hfd_all_allowed, &p25err)) {
                            std::fprintf(stderr, "[ds41_engine] rank=0 set_p25b_draft_state failed: %s\n", p25err.c_str());
                            return DS41_ERR_INTERNAL;
                        }
                    }
                    std::string derr;
                    ExternalEngramStore::DraftPrefetchScopeGuard dpf_guard{&engine->engram_store};
                    const auto* mailbox = (B_sp <= dispatch_tile_cap)
                        ? engine->tp4_runtime.prepare_dspark_stream_mailbox(B_sp, max_k_neural)
                        : nullptr;
                    engine->engram_store.start_draft_prefetch(
                        neural_slot_ids.data(), neural_in_tokens.data(), neural_anchor_pos.data(),
                        B_sp, max_k_neural, mailbox);
                    if (engine->cluster.is_active()) {
                        auto tb = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        const bool pass_hmask = p25b_hfd_gate_step && p25b_hfd_any_allowed && !p25b_hfd_all_allowed;
                        if (!engine->cluster.broadcast_draft_dspark(
                                neural_slot_ids.data(), neural_in_tokens.data(), neural_anchor_pos.data(),
                                neural_sps.data(), B_sp, max_k_neural, save_draft_logits_eff,
                                has_prop_scales, prop_scales_u64, need_extract_top2_fork,
                                p19c_5x4_step ? p19c_tables.data() : nullptr,
                                p19c_online_step,
                                p19c_qmix_step ? p19c_suffix_tbls.data() : nullptr,
                                capture_trace_draft_eff,
                                p25b_oco_step ? p25b_oco_inv_tau.data() : nullptr,
                                p25b_sp_step ? p25b_sp_tbls.data() : nullptr,
                                p25b_hfd_gate_step,
                                p25b_hfd_any_allowed,
                                p25b_hfd_all_allowed,
                                pass_hmask ? p25b_hfd_masked_slots.data() : nullptr, exact_slot_k, wide_step,
                                eff_physical_blk_override)) {
                            return DS41_ERR_INTERNAL;
                        }
                        if (dp) dp->ctrl_bcast_ms += StepProfileStats::ms_since(tb);
                    }
                    auto tdraft = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    const bool pass_hmask_tile = p25b_hfd_gate_step && p25b_hfd_any_allowed && !p25b_hfd_all_allowed;
                    // Rank-0 zero-spin host/GPU seam overlap while DSpark executes on GPU (B == 1 only):
                    // overlaps eligible EditCopy catch-up and root route_history pre-warm with the GPU
                    // rollout tail, then returns immediately into sync_decode_output_stream. Strictly 0-ULP.
                    struct C1DsparkSeamCtx {
                        ds41::seam_overlap::DsparkSeamPrewarm* prewarm = nullptr;
                        const ds41::routing::History*          history = nullptr;
                        int32_t                                last_token = -1;
                        std::unique_ptr<ds41::edit_copy::EditCopy>* edit_copy = nullptr;
                    } seam_overlap_ctx{};
                    ds41::runtime::Ds41Tp4Runtime::DsparkHostOverlapFn seam_overlap_fn = nullptr;
                    if (B_sp == 1 && B_sp <= dispatch_tile_cap && dec_slots.size() == 1u &&
                        !dec_slots[0].used_copy_draft) {
                        auto& r0_ov = engine->reqs.at(dec_slots[0].req_id);
                        seam_overlap_ctx.prewarm    = &seam_prewarm;
                        seam_overlap_ctx.history    = r0_ov.route_history.get();
                        seam_overlap_ctx.last_token = r0_ov.last_token;
                        const bool ec_sampler_ok = ds41::c1::is_pld_sampler_eligible(
                            binv_exact, engine->spec_verify_policy, engine->c1_adapt_cfg.pld_stochastic,
                            r0_ov.params.temperature, r0_ov.params.top_p, r0_ov.params.top_k);
                        if (c1_edit_copy_step && r0_ov.edit_copy && !r0_ov.checks_tokens() &&
                            ec_sampler_ok && !is_tp2_probe(dec_slots[0]) &&
                            (r0_ov.params.temperature <= 0.0f || engine->c1_adapt_cfg.pld_stochastic)) {
                            seam_overlap_ctx.edit_copy = &r0_ov.edit_copy;
                        }
                        if (seam_overlap_ctx.history != nullptr || seam_overlap_ctx.edit_copy != nullptr) {
                            seam_overlap_fn = [](
                                void* raw_ctx,
                                const ds41::engram_dpf::DsparkStreamMailbox*,
                                int,
                                int,
                                bool,
                                bool (*)(void*) noexcept,
                                void*
                            ) noexcept {
                                auto* c = static_cast<C1DsparkSeamCtx*>(raw_ctx);
                                if (!c) return;
                                if (c->edit_copy) {
                                    ds41::edit_copy::catch_up_all(*c->edit_copy);
                                }
                                if (c->prewarm && c->history) {
                                    c->prewarm->prewarm_root(c->last_token, c->history);
                                }
                            };
                        }
                    }
                    const bool draft_ok = (B_sp <= dispatch_tile_cap)
                        ? engine->tp4_runtime.draft_dspark_block(
                              neural_slot_ids.data(), neural_in_tokens.data(), neural_anchor_pos.data(),
                              B_sp, max_k_neural, neural_sps.data(), engine->spec_gcouple,
                              draft_toks.data(), &derr, draft_confs.data(), save_draft_logits_eff,
                              capture_trace_draft_eff, exact_slot_k, wide_step,
                              /*draft_slot_offset=*/0, eff_physical_blk_override,
                              seam_overlap_fn, seam_overlap_fn ? &seam_overlap_ctx : nullptr)
                        : exec_draft_dspark_tiled_locked(
                              engine,
                              neural_slot_ids.data(), neural_in_tokens.data(), neural_anchor_pos.data(),
                              B_sp, max_k_neural, neural_sps.data(), engine->spec_gcouple,
                              draft_toks.data(), &derr, draft_confs.data(), save_draft_logits_eff,
                              capture_trace_draft_eff, exact_slot_k, wide_step,
                              p19c_5x4_step ? p19c_tables.data() : nullptr,
                              p19c_qmix_step ? p19c_suffix_tbls.data() : nullptr,
                              p19c_5x4_step, p19c_online_step, p19c_qmix_step,
                              p25b_oco_step ? p25b_oco_inv_tau.data() : nullptr,
                              p25b_sp_step ? p25b_sp_tbls.data() : nullptr,
                              pass_hmask_tile ? p25b_hfd_masked_slots.data() : nullptr,
                              p25b_oco_step, p25b_sp_step,
                              p25b_hfd_gate_step, p25b_hfd_any_allowed, p25b_hfd_all_allowed,
                              &actual_dspark_body_rows,
                              eff_physical_blk_override,
                              dispatch_tile_cap);
                    if (!draft_ok) {
                        std::fprintf(stderr, "[ds41_engine] rank=0 draft_dspark_block failed: %s\n", derr.c_str());
                        abort_cluster_fatal_locked(engine);
                        return DS41_ERR_INTERNAL;
                    }
                    if (B_sp <= dispatch_tile_cap) {
                        actual_dspark_body_rows = B_sp * std::max(0, engine->tp4_runtime.last_dspark_body_blk());
                    }
                    engine->cluster.note_collective_sync();
                    if (p19c_5x4_step || p19c_qmix_step) {
                        std::vector<ds41::propcal_p19c::DsparkP19cStepOut> p19c_steps(
                            static_cast<size_t>(B_sp) * static_cast<size_t>(max_k_neural));
                        if (engine->tp4_runtime.get_last_p19c_step_out(B_sp, max_k_neural, p19c_steps.data())) {
                            for (auto& sds : dec_slots) {
                                if (sds.used_copy_draft || sds.neural_idx < 0 || sds.neural_idx >= B_sp) continue;
                                const size_t base = static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural);
                                for (int j = 0; j < sds.k_slot && j < max_k_neural && j < ds41::runtime::kMaxSpecK; ++j) {
                                    const auto& po = p19c_steps[base + static_cast<size_t>(j)];
                                    sds.p19c_h_bucket[j] = po.h_bucket;
                                    if (p19c_qmix_step && po.sam_kind != 0u && po.sam_tok >= 0) {
                                        sds.sam_specs[j] = (po.sam_kind == 2u)
                                            ? ds41::stoch_sam::SamProposalSpec::point_mass(po.sam_tok, po.sam_order)
                                            : ds41::stoch_sam::SamProposalSpec::mixture(po.sam_tok, po.sam_alpha, po.sam_order);
                                        sds.p19c_sam_order[j] = po.sam_order;
                                        sds.p19c_sam_cross[j] = 0u;
                                    }
                                }
                                if (p19c_qmix_step) sds.p19c_qmix_applied = true;
                            }
                        }
                    }
                    if (can_try_spec_fork || (c1_bayes_tree_active && use_gumbel_top8_step)) {
                        if (use_gumbel_top8_step) {
                            fork_top2_ready = engine->tp4_runtime.get_last_draft_top8_fork(
                                max_k_neural, fork_prim_toks, fork_sib_toks, fork_p1, fork_p2,
                                &fork_is_gumbel_posterior, fork_sib2_toks, fork_p3);
                        } else if (use_bv_sparse_ot_fork_step) {
                            // ZERO `extract_dspark_top2_for_fork` host sync!
                            // Top-16/32 support was already gathered inside `draft_dspark_block`'s single sync!
                            bv_sparse_support_ready = engine->tp4_runtime.get_last_draft_sparse_support(
                                max_k_neural, bv_sparse_rows);
                            if (bv_sparse_support_ready) {
                                for (int j = 0; j < max_k_neural; ++j) {
                                    fork_prim_toks[j]      = draft_toks[static_cast<size_t>(j)];
                                    fork_p1[j]             = bv_sparse_rows[j].p_top1;
                                    fork_p2[j]             = bv_sparse_rows[j].p_top2;
                                    fork_p3[j]             = bv_sparse_rows[j].p_top3;
                                    bv_sparse_entropy_q[j] = bv_sparse_rows[j].entropy_q;
                                    // Populate runner-up preview IDs (actual causal x_1, x_2 drawn via fresh Philox!)
                                    int32_t s1 = -1, s2 = -1;
                                    for (int ci = 0; ci < bv_sparse_rows[j].num_cands; ++ci) {
                                        const int32_t tid = bv_sparse_rows[j].tok_id[ci];
                                        if (tid < 0 || tid == fork_prim_toks[j]) continue;
                                        if (s1 < 0) s1 = tid;
                                        else if (s2 < 0) { s2 = tid; break; }
                                    }
                                    fork_sib_toks[j]  = s1;
                                    fork_sib2_toks[j] = s2;
                                }
                                fork_top2_ready = true;
                                fork_is_gumbel_posterior = false;
                            }
                        } else if (can_try_spec_fork) {
                            if (!engine->tp4_runtime.extract_dspark_top2_for_fork(
                                    max_k_neural, static_cast<uint64_t>(neural_anchor_pos[0] + 1),
                                    neural_sps[0], engine->spec_gcouple,
                                    fork_prim_toks, fork_sib_toks, fork_p1, fork_p2, &derr)) {
                                std::fprintf(stderr, "[ds41_engine] rank=0 extract_dspark_top2_for_fork failed: %s\n", derr.c_str());
                                return DS41_ERR_INTERNAL;
                            }
                            fork_top2_ready = true;
                            fork_is_gumbel_posterior = false;
                        }
                    }
                    if (dp) {
                        dp->dspark_draft_ms += StepProfileStats::ms_since(tdraft);
                        dp->draft_profile.add(engine->tp4_runtime.last_dspark_profile());
                    }
                    dpf_guard.keep_running_until_forward();
                }
            }

            // Snapshot per-slot pre-pruning neural draft count before planners shorten k_slot.
            std::vector<int32_t> slot_neural_drafted_k(dec_slots.size(), 0);
            for (size_t i = 0; i < dec_slots.size(); ++i) {
                if (dec_slots[i].neural_idx >= 0 && !dec_slots[i].used_copy_draft) {
                    slot_neural_drafted_k[i] = std::min(dec_slots[i].k_slot, max_k_neural);
                }
            }

            if (trace_step) {
                trace.draft1 = std::chrono::steady_clock::now();
                const auto& s0 = dec_slots[0];
                const bool neural = s0.neural_idx >= 0;
                trace.source = neural ? 'n'
                    : !s0.used_copy_draft ? '-' : ds41::c1::copy_letter(s0.draft_source);
                trace.drafted = std::min(neural ? max_k_neural : s0.k_slot, ds41::spec_trace::kMaxK);
                trace.vocab   = neural ? engine->tp4_runtime.last_draft_vocab_rows() : 0;
                for (int j = 0; j < trace.drafted; ++j) {
                    // `draft_token_at` needs `k_neural`, which is set further down.
                    trace.draft[j] = neural ? draft_toks[static_cast<size_t>(j)] : s0.draft_token_at(j, draft_toks, max_k_neural);
                    trace.conf[j]  = neural ? draft_confs[static_cast<size_t>(j)] : -1.0f;
                }
                trace.has_top = neural && fork_top2_ready;
                if (trace.has_top) {
                    std::copy_n(fork_prim_toks, trace.drafted, trace.prim);
                    std::copy_n(fork_sib_toks, trace.drafted, trace.sib);
                    std::copy_n(fork_sib2_toks, trace.drafted, trace.sib2);
                    std::copy_n(fork_p1, trace.drafted, trace.p1);
                    std::copy_n(fork_p2, trace.drafted, trace.p2);
                    std::copy_n(fork_p3, trace.drafted, trace.p3);
                }
            }

            // 3a.5 Live per-depth Confidence Gate & Progress-Balanced PB-B18!
            //   - `B == 1` (C1): T=0.0 greedy adaptive-K (`DS41_GREEDY_ADAPT_K`, default on when
            //     `adaptive_k_enabled && !DS41_CONF_GATE_C1`) or confidence gate when `DS41_CONF_GATE_C1=1`;
            //     T>0 C1 is never pruned unless `DS41_CONF_GATE_C1=1` (preserves 100% full K=5..7 + Fork-Verify!)
            //   - `B >= 2` (C2..C16): `GlobalScoredPrefixBudget::allocate` with causal `remaining_tokens`
            //     straggler weighting + ConfHead (`ECE 1.98%, AUROC 0.888`) and clean fallback to
            //     `ew_estimator` when `draft_confs` is unavailable.
            const bool conf_gate_on = conf_gate_on_step && !binv_exact_bv_step && !copy_only_step;
            const bool allow_prune_this_batch = ds41::GlobalScoredPrefixBudget::should_prune_batch(
                static_cast<int>(dec_slots.size()), conf_gate_c1_step);
            const bool use_b18_multi =
                !binv_exact_bv_step &&
                (dec_slots.size() >= 2u) &&
                (engine->b18_policy != ds41::GlobalScoredPrefixBudget::kPolicyDisabled);
            const bool have_live_confs = !draft_confs.empty() && draft_confs[0] >= 0.0f;
            bool budget_prices = false; // the row budget used the prices of the offload planners
            std::vector<int32_t> c1_corpus_tail_planned; // Mode A: renewal-priced K=5->6..7 tail ext
            if (smdp_rls_step && dec_slots.size() == 1u && have_live_confs &&
                dec_slots[0].neural_idx >= 0 && dec_slots[0].k_slot > 0) {
                // SMDP-RLS C1 Renewal Bellman joint K* + Fork planner (DS41_SMDP_RLS=1)
                const size_t base_off =
                    static_cast<size_t>(dec_slots[0].neural_idx) * static_cast<size_t>(max_k_neural);
                if (base_off + static_cast<size_t>(dec_slots[0].k_slot) <= draft_confs.size() &&
                    draft_confs[base_off] >= 0.0f) {
                    const float* c0 = draft_confs.data() + base_off;
                    // Strictly causal (audit #3 P0-01) and keep C1 at or above min_k=2 after DSpark sunk cost.
                    const auto splan = engine->c1_smdp_ctrl.plan_causal(
                        dec_slots[0].k_slot, c0, /*min_k=*/std::min<int32_t>(dec_slots[0].k_slot, 2));
                    c1_dink_plan.k_star       = splan.k_star;
                    c1_dink_plan.use_fork     = false;
                    c1_dink_plan.fork_depth   = -1;
                    c1_dink_plan.fork_alt_tok = -1;
                    c1_dink_planned = true;
                    dec_slots[0].k_slot = std::min(dec_slots[0].k_slot, splan.k_star);
                }
            } else if (smdp_rls_step && dec_slots.size() >= 2u &&
                       dec_slots.size() <= static_cast<size_t>(ds41::smdp_ctrl::kMaxBatchB)) {
                // SMDP-RLS C2..C16 Global O(BK log(BK)) Polymatroid + HJB Makespan Allocator
                const int32_t B_smdp = static_cast<int32_t>(dec_slots.size());
                const int32_t max_rows_cap = std::min<int32_t>(
                    ds41::smdp_ctrl::kMaxStepM,
                    std::min<int32_t>(
                        engine->max_prefill_chunk,
                        std::max<int32_t>(engine->adaptive_max_rows, B_smdp)));
                if (B_smdp != engine->batch_smdp_last_b) {
                    engine->batch_smdp_ctrl.cfg.max_total_rows = max_rows_cap;
                    engine->batch_smdp_ctrl.dual =
                        ds41::smdp_ctrl::RenewalBellmanDual::for_batch(B_smdp, 0.085);
                    engine->batch_smdp_last_b = B_smdp;
                } else {
                    engine->batch_smdp_ctrl.cfg.max_total_rows = max_rows_cap;
                }
                double surv_d[ds41::smdp_ctrl::kMaxBatchB][ds41::runtime::kMaxSpecK]{};
                const double* surv_ptrs[ds41::smdp_ctrl::kMaxBatchB]{};
                int32_t k_avail[ds41::smdp_ctrl::kMaxBatchB]{};
                ds41::smdp_ctrl::HjbSlotState hjb_slots[ds41::smdp_ctrl::kMaxBatchB]{};
                for (int32_t i = 0; i < B_smdp; ++i) {
                    const auto& sds = dec_slots[static_cast<size_t>(i)];
                    const auto& req_ref = engine->reqs.at(sds.req_id);
                    k_avail[i] = sds.k_slot;
                    surv_ptrs[i] = surv_d[i];
                    hjb_slots[i].remaining_tokens =
                        std::max<int32_t>(1, req_ref.params.max_tokens - req_ref.generated);
                    hjb_slots[i].mean_emit = req_ref.smdp_mean_emit;
                    hjb_slots[i].var_emit  = req_ref.smdp_var_emit;
                    if (sds.neural_idx >= 0 && sds.k_slot > 0) {
                        const size_t base_off =
                            static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural);
                        const bool slot_has_conf =
                            (base_off + static_cast<size_t>(sds.k_slot) <= draft_confs.size()) &&
                            (draft_confs[base_off] >= 0.0f);
                        float pi1_buf[ds41::runtime::kMaxSpecK]{};
                        bool slot_is_pi = false;
                        const bool use_clairvoyant_slot =
                            use_gumbel_top8_step && engine->clairvoyant_b18_enabled &&
                            engine->tp4_runtime.get_last_draft_top16_pi1(
                                sds.neural_idx, sds.k_slot, pi1_buf, &slot_is_pi) &&
                            slot_is_pi;
                        if (use_clairvoyant_slot) {
                            float surv_f[ds41::runtime::kMaxSpecK]{};
                            const float b18_pi_w =
                                (!engine->clairvoyant_b18_weight_explicit && engine->gumbel_top8_cfg.bayes_top16)
                                    ? 1.0f
                                    : engine->clairvoyant_b18_weight;
                            ds41::gumbel_top8::compute_clairvoyant_b18_survival(
                                pi1_buf,
                                slot_has_conf ? (draft_confs.data() + base_off) : nullptr,
                                sds.k_slot,
                                b18_pi_w,
                                surv_f);
                            for (int j = 0; j < sds.k_slot; ++j) {
                                surv_d[i][j] = static_cast<double>(surv_f[j]);
                            }
                        } else if (slot_has_conf) {
                            double cum = 1.0;
                            for (int j = 0; j < sds.k_slot; ++j) {
                                const float p_step = draft_confs[base_off + static_cast<size_t>(j)];
                                const double pc = std::isfinite(p_step)
                                    ? std::max(0.0, std::min(1.0, static_cast<double>(p_step)))
                                    : 0.0;
                                cum *= pc;
                                surv_d[i][j] = cum;
                            }
                        } else {
                            const auto ew_s = req_ref.ew_estimator.survival_curve(sds.k_slot);
                            for (int j = 0; j < sds.k_slot && j < static_cast<int>(ew_s.size()); ++j) {
                                surv_d[i][j] = static_cast<double>(ew_s[static_cast<size_t>(j)]);
                            }
                        }
                    } else if (sds.used_copy_draft && sds.k_slot > 0) {
                        double cum = 1.0;
                        for (int j = 0; j < sds.k_slot; ++j) {
                            cum *= 0.99;
                            surv_d[i][j] = cum;
                        }
                    }
                }
                // Audit #3 P0-01: Enforce causal_frontier_only=true so allocation cannot condition on future Markov confs.
                // Pass per-request 384-bit MoE-TETRIS affinities when DS41_MOE_TETRIS=1.
                ds41::moe_tetris::BatchTetrisContext smdp_tetris_ctx{};
                const ds41::moe_tetris::BatchTetrisContext* smdp_tetris_ptr = nullptr;
                if (engine->moe_tetris_cfg.enabled && B_smdp <= ds41::moe_tetris::kMaxBatchB) {
                    smdp_tetris_ctx.enabled          = true;
                    smdp_tetris_ctx.cfg              = engine->moe_tetris_cfg;
                    smdp_tetris_ctx.num_slots        = B_smdp;
                    smdp_tetris_ctx.draft_ms         = ds41::MeasuredStepCurve::draft_ms_for_batch(B_smdp, max_k_neural);
                    smdp_tetris_ctx.allow_early_stop = true;
                    for (int32_t i = 0; i < B_smdp; ++i) {
                        smdp_tetris_ctx.slot_affinities[i] =
                            &engine->reqs.at(dec_slots[static_cast<size_t>(i)].req_id).spec_state.expert_affinity;
                    }
                    smdp_tetris_ptr = &smdp_tetris_ctx;
                }
                const auto bplan = engine->batch_smdp_ctrl.allocate(
                    B_smdp, surv_ptrs, k_avail, hjb_slots, /*causal_frontier_only=*/true, smdp_tetris_ptr);
                for (int32_t i = 0; i < B_smdp; ++i) {
                    if (dec_slots[static_cast<size_t>(i)].neural_idx >= 0 &&
                        dec_slots[static_cast<size_t>(i)].k_slot > 0) {
                        dec_slots[static_cast<size_t>(i)].k_slot =
                            std::min(dec_slots[static_cast<size_t>(i)].k_slot, bplan.k_alloc[i]);
                    }
                }
            } else if (c1_bayes_tree_active && fork_top2_ready && fork_is_gumbel_posterior &&
                dec_slots[0].neural_idx >= 0 && dec_slots[0].k_slot >= 1) {
                // Exact Economic Causal Dinkelbach Dynamic Renewal Tree (`K in [min_k..7], F in [0..4], M = 1+K+F <= 8`)
                // supporting K=0/1 on dead <think> steps, full DRAFT_MAX=7 (pi[0..6]), Topology 2A & 2B (100% TVD = 0.0!).
                auto& r0_mut = engine->reqs.at(dec_slots[0].req_id);
                // Calibrate the three original B2 ranks together. Neither the
                // proposal tokens nor the runtime's cached scores are modified.
                if (b2_step && policy.calibrate) {
                    for (int j = 0; j < dec_slots[0].k_slot; ++j) {
                        const auto v = ds41::b2::tree_probs(j, draft_confs[j], fork_p1[j], fork_p2[j], fork_p3[j]);
                        fork_p1[j] = v.primary;
                        fork_p2[j] = v.second;
                        fork_p3[j] = v.third;
                    }
                }
                const int32_t f_max = (can_try_spec_fork && !dec_slots[0].use_block_verify)
                    ? std::min<int32_t>(engine->c1_tree_max_forks, num_free_fork_slots)
                    : 0;
                // The cheaper sibling can be rank three even with only one free slot.
                const bool use_third = f_max >= 2 || (routing_step && f_max == 1);
                bool    wpr_had_match    = false;
                uint8_t wpr_changed_mask = 0u;
                if (engine->wrong_path_reuse_enabled && !dec_slots[0].use_block_verify &&
                    !r0_mut.grammar.checks(r0_mut.generated)) {
                    const float wpr_top_p = r0_mut.filter.on() ? r0_mut.filter.top_p : r0_mut.params.top_p;
                    const int32_t wpr_top_k = r0_mut.filter.on() ? r0_mut.filter.top_k : r0_mut.params.top_k;
                    const int32_t wpr_k_check = std::min<int32_t>(dec_slots[0].k_slot, ds41::runtime::kMaxSpecK);
                    double  pre_wpr_p1[ds41::runtime::kMaxSpecK]{};
                    double  pre_wpr_p2[ds41::runtime::kMaxSpecK]{};
                    double  pre_wpr_p3[ds41::runtime::kMaxSpecK]{};
                    int32_t pre_wpr_sib[ds41::runtime::kMaxSpecK]{};
                    int32_t pre_wpr_sib2[ds41::runtime::kMaxSpecK]{};
                    for (int j = 0; j < wpr_k_check; ++j) {
                        pre_wpr_p1[j]   = fork_p1[j];
                        pre_wpr_p2[j]   = fork_p2[j];
                        pre_wpr_p3[j]   = fork_p3[j];
                        pre_wpr_sib[j]  = fork_sib_toks[j];
                        pre_wpr_sib2[j] = fork_sib2_toks[j];
                    }
                    wpr_had_match = r0_mut.wpr_state.matches(
                        dec_slots[0].base_pos, r0_mut.params.seed, r0_mut.params.temperature,
                        wpr_top_p, wpr_top_k);
                    if (engine->wpr_v2_enabled) {
                        (void)ds41::p23b::apply_wpr_v2_multi_depth(
                            r0_mut.wpr_state, dec_slots[0].base_pos, dec_slots[0].k_slot,
                            r0_mut.params.seed, r0_mut.params.temperature, wpr_top_p, wpr_top_k,
                            fork_prim_toks, fork_sib_toks, use_third ? fork_sib2_toks : nullptr,
                            fork_p1, fork_p2, use_third ? fork_p3 : nullptr,
                            fork_is_gumbel_posterior, use_third,
                            engine->wpr_no_stale_promo,
                            engine->w4_prune_stats ? &wpr_step_prov : nullptr);
                        if (engine->w4_prune_stats) {
                            engine->wpr_agree_primary    += static_cast<uint64_t>(wpr_step_prov.agree_primary);
                            engine->wpr_agree_fork       += static_cast<uint64_t>(wpr_step_prov.agree_fork);
                            engine->wpr_promo_inserted   += static_cast<uint64_t>(wpr_step_prov.promo_inserted);
                            engine->wpr_promo_suppressed += static_cast<uint64_t>(wpr_step_prov.promo_suppressed);
                        }
                    } else if (wpr_had_match) {
                        if (use_third) {
                            (void)ds41::gumbel_top8::apply_wrong_path_reuse_to_fork_depth0_f2(
                                r0_mut.wpr_state.stale_tok, fork_prim_toks[0],
                                fork_sib_toks[0], fork_sib2_toks[0],
                                fork_p1[0], fork_p2[0], fork_p3[0], fork_is_gumbel_posterior,
                                engine->wpr_no_stale_promo);
                        } else {
                            (void)ds41::gumbel_top8::apply_wrong_path_reuse_to_fork_depth0(
                                r0_mut.wpr_state.stale_tok, fork_prim_toks[0],
                                fork_sib_toks[0], fork_p1[0], fork_p2[0], fork_is_gumbel_posterior,
                                engine->wpr_no_stale_promo);
                        }
                    }
                    for (int j = 0; j < wpr_k_check && j < 8; ++j) {
                        if (fork_p1[j] != pre_wpr_p1[j] || fork_p2[j] != pre_wpr_p2[j] ||
                            fork_p3[j] != pre_wpr_p3[j] || fork_sib_toks[j] != pre_wpr_sib[j] ||
                            fork_sib2_toks[j] != pre_wpr_sib2[j]) {
                            wpr_changed_mask |= static_cast<uint8_t>(1u << j);
                        }
                    }
                    if (wpr_changed_mask != 0u) wpr_had_match = true;
                    r0_mut.wpr_state.clear();
                    wpr_applied_this_step = true;
                }
                // Sanitize candidate distinctness before renewal tree planning
                for (int j = 0; j < dec_slots[0].k_slot && j < ds41::runtime::kMaxSpecK; ++j) {
                    if (fork_sib_toks[j] < 0 || fork_sib_toks[j] == fork_prim_toks[j]) {
                        fork_p2[j] = 0.0;
                    }
                    if (fork_sib2_toks[j] < 0 || fork_sib2_toks[j] == fork_prim_toks[j] ||
                        fork_sib2_toks[j] == fork_sib_toks[j]) {
                        fork_p3[j] = 0.0;
                    }
                }
                // Pass 29A. Freeze the denominator at the committed draft-start
                // position. Only the non-BINV opt-out reads the online controller.
                const auto& static_cost = prose_step ? policy.cost : r0_mut.spec_state.static_cost;
                const float fork_row_ms_eff = engine->c1_tree_ratio_plan
                    ? static_cast<float>(static_cost.fork_row_ms)
                    : engine->c1_bayes_tree_ctrl.fork_row_ms;
                const float fork_cont_row_ms_eff =
                    engine->ytree_fork_cont_cfg.effective_cont_row_ms(fork_row_ms_eff);
                const auto prices = static_cost.renewal_cost_us(dec_slots[0].base_pos, fork_cont_row_ms_eff);
                const auto* ratio_cost = engine->c1_tree_ratio_plan ? &prices : nullptr;
                const int32_t m_max = std::min<int32_t>(8, engine->max_prefill_chunk);
                // DS41_SAMPLED_STREAM_PLAN: one sampled stream plans from the better estimate below, with offload at the
                // prices of one stream. The prices weigh every row, so neither a least depth nor the cuts by confidence
                // apply. The probe of the depth governor still checks its draft.
                const bool sampled_plan = routing_step && step_tree_cost_v2.enabled &&
                                          step_tree_cost_v2.plans_sampled(r0_mut.params.temperature, r0_mut.thinks());
                const int32_t k_min_eff = std::min<int32_t>(dec_slots[0].k_slot,
                    !sampled_plan ? engine->c1_tree_min_k : is_tp2_probe(dec_slots[0]) ? 1 : 0);
                // Feed frozen per-request OCO calibrated survival probabilities into renewal tree!
                double oco_p1[ds41::runtime::kMaxSpecK]{};
                double oco_p2[ds41::runtime::kMaxSpecK]{};
                double oco_p3[ds41::runtime::kMaxSpecK]{};
                const int32_t k_neural_c1 = dec_slots[0].k_slot;
                r0_mut.spec_state.oco_cal.calibrate_tree_probs(
                    k_neural_c1, fork_p1, fork_p2,
                    use_third ? fork_p3 : nullptr,
                    oco_p1, oco_p2, use_third ? oco_p3 : nullptr);
                // Wave 4 opt-in (`DS41_C1_DUAL_CONF_CUTOFF`, default 0):
                // Dual-confidence speculative prefix cutoff (TVD=0 under Shared-Gumbel BINV=1).
                // Optional request-local temperature gate (`DS41_C1_DUAL_CONF_MAX_TEMP`, default 0.70, 1.0 on one rank; 0 = off).
                // Limits primary, sibling, continuation, corpus-tail, and SAM-chain rows to
                // the surviving depth while preserving the first draft token (j=0).
                const size_t conf_off =
                    static_cast<size_t>(dec_slots[0].neural_idx) * static_cast<size_t>(max_k_neural);
                const float* c1_confs =
                    (k_neural_c1 <= max_k_neural &&
                     conf_off + static_cast<size_t>(k_neural_c1) <= draft_confs.size())
                        ? (draft_confs.data() + conf_off)
                        : nullptr;
                int32_t k_dual_conf_limit = k_neural_c1;
                if (sampled_plan) {
                    ds41::profiled_budget::blend_tree_probs(k_neural_c1, r0_mut.params.temperature, c1_confs,
                                                            oco_p1, oco_p2, use_third ? oco_p3 : nullptr,
                                                            step_tree_cost_v2.corrects_sibling(r0_mut.params.temperature));
                } else if (engine->c1_dual_conf_cfg.temp_eligible(r0_mut.params.temperature) && k_neural_c1 >= 2) {
                    bool dcc_invalid = false;
                    k_dual_conf_limit = ds41::routing::dual_conf_prefix_limit(
                        k_neural_c1, c1_confs, oco_p1, engine->c1_dual_conf_cfg,
                        engine->w4_prune_stats ? &dcc_invalid : nullptr);
                    if (engine->w4_prune_stats) {
                        ++engine->dual_conf_eligible;
                        if (dcc_invalid) {
                            ++engine->dual_conf_invalid;
                        } else if (k_dual_conf_limit < k_neural_c1) {
                            ++engine->dual_conf_cut;
                            if (k_dual_conf_limit >= 1 && k_dual_conf_limit < 8) {
                                ++engine->dual_conf_cut_depth[k_dual_conf_limit];
                            }
                        }
                    }
                    if (k_dual_conf_limit < k_neural_c1) {
                        b2_k_limit = std::min(b2_k_limit, k_dual_conf_limit);
                    }
                }
                // Opt-in 30-parameter C2T logistic calibrator (`DS41_C1_C2T_CALIB`, default 0):
                // Runs orthogonally after DualConf on raw oco_p1 and strictly for T > 0
                // (greedy T=0 untouched; 0 GPU FLOPs, TVD=0, BINV=1).
                // Preserve pre-C2T oco_p1 so w_cont consumes the exact primary-depth j0+1
                // feature it was trained on when calibrating the first continuation (c == 0).
                double c2t_pre_p1[ds41::runtime::kMaxSpecK]{};
                bool c2t_applied_step = false;
                if (!sampled_plan && engine->c1_c2t_calib_cfg.temp_eligible(r0_mut.params.temperature) && k_neural_c1 >= 1) {
                    const int k_save = std::min<int>(k_neural_c1, ds41::runtime::kMaxSpecK);
                    for (int j = 0; j < k_save; ++j) c2t_pre_p1[j] = oco_p1[j];
                    c2t_applied_step = ds41::routing::c2t_calibrate_chain(
                        k_neural_c1, r0_mut.params.temperature, c1_confs,
                        oco_p1, oco_p2, use_third ? oco_p3 : fork_p3,
                        oco_p1, oco_p2, use_third ? oco_p3 : nullptr);
                }
                // Frozen host-only log(p1/p2) margin + overlapping step-to-step forecast calibration
                // for uncalibrated sampled (T > 0) paths (0-ULP / TVD=0 / BINV=1).
                // Skipped when sampled_plan, C2T, or B2 already calibrated probabilities, and skips
                // only the exact depths WPR / WPR v2 actually modified (plus target-agreement when
                // WPR matched this step).
                if (!sampled_plan && !c2t_applied_step && !(b2_step && policy.calibrate) &&
                    !r0_mut.checks_tokens() && k_neural_c1 >= 1) {
                    ds41::c1::ForecastMarginInput fm_t{};
                    fm_t.prim_toks        = fork_prim_toks;
                    fm_t.sib1_toks        = fork_sib_toks;
                    fm_t.prev             = &r0_mut.frozen_step_forecast();
                    fm_t.base_pos         = dec_slots[0].base_pos;
                    fm_t.seed             = r0_mut.params.seed;
                    fm_t.temperature      = r0_mut.params.temperature;
                    fm_t.top_p            = r0_mut.params.top_p;
                    fm_t.top_k            = r0_mut.params.top_k;
                    fm_t.use_target_agree = !wpr_had_match;
                    fm_t.skip_depth_mask  = wpr_changed_mask;
                    fm_t.weights          = ds41::c1::kDefaultTposForecastMarginWeights;
                    ds41::c1::apply_forecast_margin_to_sampled_probs(
                        k_neural_c1, oco_p1, oco_p2, use_third ? oco_p3 : nullptr, fm_t);
                }
                // Mode A: Free read-only corpus suffix tail extension (K=5 -> 6..7 inside M <= 8),
                // priced honestly inside `plan_ytree` against F=1..4 neural forks & Y-continuations!
                int32_t k_tree_avail = k_neural_c1;
                double tree_p1[ds41::runtime::kMaxSpecK]{};
                double tree_p2[ds41::runtime::kMaxSpecK]{};
                double tree_p3[ds41::runtime::kMaxSpecK]{};
                ds41::corpus_suffix::TailExtensionProposal c1_tail_prop{};
                if (engine->corpus_suffix_cfg.enabled &&
                    engine->corpus_suffix_cfg.mode_a_enabled &&
                    engine->corpus_suffix_tree.active() &&
                    engine->sam_chain_enabled && engine->sam_chain_max > 0 &&
                    k_dual_conf_limit == k_neural_c1 &&
                    k_neural_c1 >= 1 && k_neural_c1 < std::min<int32_t>(7, m_max - 1)) {
                    const int32_t max_k_pos_c1 = std::max(0, (max_model_len - 1) - r0_mut.next_pos);
                    const int32_t max_k_gen_c1 = std::max(0, r0_mut.params.max_tokens - r0_mut.generated - 1);
                    const int32_t k_hard_cap   = std::min<int32_t>(std::min<int32_t>(7, m_max - 1),
                                                                   std::min<int32_t>(max_k_pos_c1, max_k_gen_c1));
                    const int32_t tail_room    = std::max<int32_t>(0, k_hard_cap - k_neural_c1);
                    if (tail_room > 0) {
                        int32_t cs_ctx[ds41::corpus_suffix::kMaxDepth + ds41::runtime::kMaxSpecK + 2]{};
                        size_t cs_len = 0u;
                        if (dec_slots[0].slot_id >= 0 &&
                            static_cast<size_t>(dec_slots[0].slot_id) < engine->slot_history.size()) {
                            const auto& hist = engine->slot_history[static_cast<size_t>(dec_slots[0].slot_id)];
                            const size_t valid_len = std::min<size_t>(
                                hist.size(), static_cast<size_t>(std::max(0, dec_slots[0].base_pos)));
                            const size_t take = std::min<size_t>(valid_len, static_cast<size_t>(ds41::corpus_suffix::kMaxDepth));
                            for (size_t ti = 0u; ti < take; ++ti) {
                                cs_ctx[cs_len++] = hist[valid_len - take + ti];
                            }
                        }
                        cs_ctx[cs_len++] = r0_mut.last_token;
                        for (int32_t j = 0; j < k_neural_c1; ++j) {
                            cs_ctx[cs_len++] = draft_toks[
                                static_cast<size_t>(dec_slots[0].neural_idx) * static_cast<size_t>(max_k_neural) +
                                static_cast<size_t>(j)];
                        }
                        c1_tail_prop = engine->corpus_suffix_tree.propose_tail_extension(
                            cs_ctx, cs_len, tail_room, engine->corpus_suffix_cfg);
                        if (c1_tail_prop.length > 0) {
                            k_tree_avail = ds41::corpus_suffix::ReadOnlyCorpusSuffixTree::augment_renewal_tree_arrays(
                                k_neural_c1, oco_p1, oco_p2, use_third ? oco_p3 : nullptr,
                                c1_tail_prop, tree_p1, tree_p2, use_third ? tree_p3 : nullptr,
                                k_hard_cap);
                        }
                    }
                }
                // Apply the bound before joint K/F enumeration, including corpus rows.
                k_tree_avail = std::min(k_tree_avail, b2_k_limit);
                const double* plan_p1 = (k_tree_avail > k_neural_c1) ? tree_p1 : oco_p1;
                const double* plan_p2 = (k_tree_avail > k_neural_c1) ? tree_p2 : oco_p2;
                const double* plan_p3 = use_third ? ((k_tree_avail > k_neural_c1) ? tree_p3 : oco_p3) : nullptr;

                ds41::routing::Planner routing{};
                uint8_t depth_pure_neural[ds41::runtime::kMaxSpecK]{};
                for (int j = 0; j < k_neural_c1 && j < ds41::runtime::kMaxSpecK; ++j)
                    depth_pure_neural[j] = dec_slots[0].sam_specs[j].kind == ds41::stoch_sam::SamProposalKind::PureNeural;
                const auto* history = r0_mut.route_history.get();
                if (routing_step) {
                    routing.prepare(k_tree_avail, plan_p1, plan_p2, plan_p3, engine->c1_bayes_tree_ctrl.joint);
                    routing.budget = {m_max, f_max, k_min_eff};
                    routing.prices = prices;
                    routing.us_per_expert *= step_expert_cost_scale;
                    if (step_tree_cost_v2.enabled) {
                        routing.cost_v2 = step_tree_cost_v2;
                        const int64_t f0 = static_cost.floor_us(0);
                        const int64_t fp = static_cost.floor_us(dec_slots[0].base_pos);
                        tree_v2_kv_delta_us = (fp > f0) ? (fp - f0) : 0;
                        routing.kv_delta_us = tree_v2_kv_delta_us;
                        if (step_tree_cost_v2.plant_id && !binv_exact) {
                            routing.plant_t_ms = engine->c1_tree_plant_id.t_ms;
                        }
                        // A sampled request starts with the prices of one stream. Next to other requests it plans without them.
                        auto& renewal = r0_mut.spec_state.tree_v2_state;
                        if (step_tree_cost_v2.sampled_stream && !step_tree_cost_v2.stream_prices && renewal.steps == 0u &&
                            r0_mut.params.temperature > 0.0f) {
                            renewal.reset(step_tree_cost_v2);
                        }
                        routing.hurdle = renewal.effective_hurdle(step_tree_cost_v2, routing.hurdle);
                    }
                    if (history) routing.chain[0] = seam_prewarm.resolve_root(r0_mut.last_token, history);
                    for (int j = 0; j < routing.available; ++j) {
                        if (j >= k_neural_c1 || !depth_pure_neural[j])
                            routing.second[j] = routing.third[j] = 0.f;
                        if (!history) continue;
                        routing.chain[j+1] = history->find(j < k_neural_c1
                            ? draft_toks[j] : c1_tail_prop.tokens[j-k_neural_c1]);
                        if (j < k_neural_c1) {
                            routing.alt[2*j] = history->find(fork_sib_toks[j]);
                            routing.alt[2*j+1] = history->find(fork_sib2_toks[j]);
                        }
                    }
                }

                // Zero-extra-layer Markov-head Y-Tree Fork Continuation (`L_fork = 1..3`, `M <= 8`)!
                // When DS41_YTREE_FORK_CONT=0 or trigger bound fails, got_cont == 0 -> bit-exact legacy L_fork=1!
                int32_t cont_fork_depth = -1;
                int32_t cont_alt_tok    = -1;
                int32_t got_cont        = 0;
                bool used_graph_y = false;
                int32_t cont_toks[ds41::ytree_p28a::kMaxContSteps] = {-1, -1};
                double  oco_p_cont[ds41::ytree_p28a::kMaxContSteps] = {0.0, 0.0};
                if (engine->ytree_fork_cont_cfg.enabled && f_max >= 1 &&
                    !dec_slots[0].use_block_verify && !binv_exact_bv_step &&
                    !neural_sps.empty() && k_neural_c1 >= 2 && k_tree_avail >= 2 &&
                    engine->tp4_runtime.can_draft_dspark_fork_continuation()) {
                    ds41::top16_bayes::RenewalRate baseline{};
                    if (ratio_cost && !routing_step) {
                        const auto base = engine->c1_bayes_tree_ctrl.plan(
                            k_tree_avail, plan_p1, plan_p2, plan_p3, nullptr,
                            f_max, m_max, k_min_eff, fork_row_ms_eff, ratio_cost);
                        baseline = ds41::top16_bayes::RenewalRate::from(
                            base.expected_emit, prices.step_us(base.K, base.F));
                    }
                    const auto trig = routing_step
                        ? routing.preflight(k_neural_c1, depth_pure_neural, fork_sib_toks, engine->ytree_fork_cont_cfg,
                                            engine->tp4_runtime.ingraph_ycount(fork_sib_toks[0]))
                        : ds41::ytree_p28a::check_ytree_cont_trigger(
                            std::min(k_neural_c1, b2_k_limit), oco_p1, oco_p2, fork_prim_toks, fork_sib_toks,
                            ratio_cost ? 0.0f : engine->c1_bayes_tree_ctrl.lambda_ema(), fork_cont_row_ms_eff,
                            m_max, engine->ytree_fork_cont_cfg, depth_pure_neural, baseline, prices.continuation_us,
                            engine->tp4_runtime.ingraph_ycount(fork_sib_toks[0]));
                    if (trig.should_run && trig.num_cont >= 1) {
                        double raw_p_cont[ds41::ytree_p28a::kMaxContSteps] = {0.0, 0.0};
                        used_graph_y = engine->tp4_runtime.get_ingraph_ycont(
                            trig.fork_depth, trig.alt_tok, trig.num_cont, cont_toks, raw_p_cont);
                        if (!used_graph_y) {
                            if (engine->cluster.is_active()) {
                                auto tb = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                                if (!engine->cluster.broadcast_dspark_fork_cont(
                                        trig.fork_depth, trig.alt_tok, trig.num_cont,
                                        dec_slots[0].base_pos, neural_sps[0])) {
                                    return DS41_ERR_INTERNAL;
                                }
                                if (dp) dp->ctrl_bcast_ms += StepProfileStats::ms_since(tb);
                            }
                            auto tcont = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                            std::string cerr;
                            if (!engine->tp4_runtime.draft_dspark_fork_continuation(
                                    trig.fork_depth, trig.alt_tok, trig.num_cont,
                                    dec_slots[0].base_pos, neural_sps[0], engine->spec_gcouple,
                                    cont_toks, raw_p_cont, &cerr)) {
                                std::fprintf(stderr, "[ds41_engine] rank=0 draft_dspark_fork_continuation failed: %s\n",
                                             cerr.c_str());
                                return DS41_ERR_INTERNAL;
                            }
                            engine->cluster.note_collective_sync();
                            if (dp) {
                                const double ms = StepProfileStats::ms_since(tcont);
                                dp->dspark_draft_ms += ms;
                                dp->dspark_cont_ms += ms;
                            }
                        }
                        cont_fork_depth = trig.fork_depth;
                        cont_alt_tok    = trig.alt_tok;
                        got_cont        = trig.num_cont;
                        for (int c = 0; c < got_cont; ++c) {
                            const int32_t cj = cont_fork_depth + 1 + c;
                            const double raw_markov_p_cont = raw_p_cont[c];
                            // The continuation interface exports only the primary score.
                            if (b2_step && policy.calibrate) {
                                raw_p_cont[c] = ds41::b2::continuation_prob(cj, raw_p_cont[c]);
                            }
                            oco_p_cont[c] = static_cast<double>(
                                r0_mut.spec_state.oco_cal.calibrate_prob(cj, static_cast<float>(raw_p_cont[c])));
                            // First continuation (c == 0) only: evaluate w_cont on the exact
                            // archived primary-depth proxy c2t_pre_p1[cont_fork_depth + 1],
                            // capped against both raw_markov_p_cont and pre-C2T oco_p_cont[0].
                            // Second continuation (c >= 1) is left unchanged.
                            if (c == 0 && c2t_applied_step &&
                                cont_fork_depth >= 0 &&
                                cont_fork_depth + 1 < k_neural_c1 &&
                                cont_fork_depth + 1 < ds41::runtime::kMaxSpecK &&
                                oco_p_cont[0] > 0.0) {
                                oco_p_cont[0] = ds41::routing::c2t_calibrate_cont_guarded(
                                    cont_fork_depth, c2t_pre_p1[cont_fork_depth + 1],
                                    raw_markov_p_cont, oco_p_cont[0]);
                            }
                        }
                    }
                }

                if (routing_step && history) {
                    for (int c = 0; c < got_cont; ++c) routing.continuation[c] = history->find(cont_toks[c]);
                }
                const auto btree = routing_step
                    ? routing.plan({cont_fork_depth, got_cont, {float(oco_p_cont[0]), float(oco_p_cont[1])},
                                    engine->c1_bayes_tree_ctrl.markov.setup_us}, nullptr, used_graph_y)
                    : engine->c1_bayes_tree_ctrl.plan_ytree(
                        k_tree_avail, plan_p1, plan_p2, plan_p3,
                        cont_fork_depth, got_cont, (got_cont > 0) ? oco_p_cont : nullptr,
                        nullptr, f_max, m_max, k_min_eff,
                        fork_row_ms_eff, fork_cont_row_ms_eff, ratio_cost, used_graph_y);
                if (routing_step && engine->c1_tree_cost_v2.enabled) {
                    tree_v2_step_planned      = true;
                    tree_v2_step_sampled      = true;
                    tree_v2_planned_k         = btree.K;
                    tree_v2_planned_f         = btree.F;
                    tree_v2_planned_fork_rows = btree.total_fork_rows;
                    tree_v2_pred_emit         = static_cast<double>(btree.expected_emit);
                    tree_v2_planned_ms        = static_cast<double>(btree.expected_ms);
                }
                const int b2_k_limit_pre_tree = b2_k_limit;
                if (routing_step) {
                    // Default: do not refill with unpriced SAM rows on prose chains.
                    // Opt-in DS41_C1_ROUTING_SAM_CHAIN=1 unlocks free SAM rows only when
                    // no neural pruning occurred and tail reach >= 0.22 break-even.
                    double tail_reach = 1.0;
                    for (int j = 0; j < btree.K && j < k_neural_c1; ++j) {
                        const double pj = std::isfinite(plan_p1[j]) ? std::clamp(plan_p1[j], 0.0, 1.0) : 0.0;
                        tail_reach *= pj;
                    }
                    b2_k_limit = std::min(b2_k_limit, ds41::routing::sam_chain_k_limit(
                        btree.K, k_neural_c1, m_max, btree.total_fork_rows,
                        ds41::routing::routing_sam_chain_enabled(), tail_reach));
                } else if (budget_step) {
                    // Reserve selected siblings/continuations against later SAM growth.
                    b2_k_limit = std::min(b2_k_limit, m_max - 1 - btree.total_fork_rows);
                }
                if (btree.K > k_neural_c1 && c1_tail_prop.length > 0) {
                    const int32_t add_ext = std::min<int32_t>(btree.K - k_neural_c1, c1_tail_prop.length);
                    c1_corpus_tail_planned.assign(c1_tail_prop.tokens, c1_tail_prop.tokens + add_ext);
                }
                dec_slots[0].k_slot = std::min(k_neural_c1, btree.K);
                c1_dink_plan.k_star = dec_slots[0].k_slot;
                planned_num_forks = 0;
                const int32_t b_f = std::min<int32_t>(btree.F, std::min<int32_t>(f_max, kMaxWireForkBranches));
                for (int32_t fi = 0; fi < b_f; ++fi) {
                    const int32_t fd = btree.fork_depth[fi];
                    const int32_t fr = btree.fork_rank[fi];
                    if (fd < 0 || fd >= dec_slots[0].k_slot) continue;
                    const int32_t alt = (fr == 2) ? fork_sib2_toks[fd] : fork_sib_toks[fd];
                    if (alt < 0 || alt == fork_prim_toks[fd]) continue;
                    bool dup = false;
                    for (int32_t g = 0; g < planned_num_forks; ++g) {
                        if (planned_forks[g].depth == fd && planned_forks[g].alt_tok == alt) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        int32_t flen = 1;
                        if (planned_num_forks == 0 && btree.fork_len[0] >= 2 &&
                            got_cont >= (btree.fork_len[0] - 1) &&
                            fd == cont_fork_depth && alt == cont_alt_tok) {
                            flen = btree.fork_len[0];
                            planned_fork0_cont_depth   = fd;
                            planned_fork0_cont_alt     = alt;
                            planned_fork0_cont_toks[0] = cont_toks[0];
                            planned_fork0_cont_toks[1] = (got_cont >= 2) ? cont_toks[1] : -1;
                            // Estimate existing Y-tree continuation EV so union planner compares honestly.
                            double reach_f0 = 1.0;
                            for (int rj = 0; rj < fd && rj < k_neural_c1; ++rj) {
                                reach_f0 *= std::clamp(oco_p1[rj], 0.0, 1.0);
                            }
                            const double p_sib0 = (fr == 2 && use_third) ? oco_p3[fd] : oco_p2[fd];
                            double cm = 1.0;
                            double cev = 0.0;
                            for (int cc = 0; cc < flen - 1 && cc < ds41::ytree_p28a::kMaxContSteps; ++cc) {
                                cm *= std::clamp(oco_p_cont[cc], 0.0, 1.0);
                                cev += cm;
                            }
                            c1_union_fork0_cont_ev = reach_f0 * std::clamp(p_sib0, 0.0, 1.0) * cev;
                        }
                        planned_forks[planned_num_forks++] = {fd, alt, flen};
                    }
                }
                if (engine->w4_prune_stats) {
                    ++engine->w4_stats_steps;
                    if ((engine->w4_stats_steps & 511u) == 0u) {
                        engine->log_w4_prune_stats("periodic");
                    }
                }
                c1_dink_plan.use_fork     = (planned_num_forks > 0);
                c1_dink_plan.fork_depth   = (planned_num_forks > 0) ? planned_forks[0].depth : -1;
                c1_dink_plan.fork_alt_tok = (planned_num_forks > 0) ? planned_forks[0].alt_tok : -1;
                // Stage B (T>0): Independently evaluate linear K=8 (M=9, F=0) against the M<=8 routing tree.
                if (c1_adapt_depth_step &&
                    engine->c1_adapt_cfg.effective_max_k(dec_slots[0].base_pos) >= 8 &&
                    k_neural_c1 >= 8 && b2_k_limit_pre_tree >= 8 && k_dual_conf_limit >= 8 &&
                    engine->max_prefill_chunk >= 9) {
                    const double* pt8 = (step_tree_cost_v2.enabled && step_tree_cost_v2.plant_id && !binv_exact)
                        ? engine->c1_tree_plant_id.t_ms : nullptr;
                    double k8_emit = 0.0, k8_ms = 0.0;
                    if (ds41::c1::should_choose_linear_k8(
                            oco_p1, k_neural_c1,
                            static_cast<double>(btree.expected_emit),
                            static_cast<double>(btree.expected_ms),
                            step_tree_cost_v2, c1_kv_delta_ms, pt8,
                            r0_mut.c1_adapt_state.m9_tested, &k8_emit, &k8_ms,
                            engine->tp4_runtime.mhc_shard_m9_active())) {
                        dec_slots[0].k_slot = 8;
                        dec_slots[0].c1_k8_linear_selected = true;
                        b2_k_limit = std::max(b2_k_limit, 8);
                        c1_corpus_tail_planned.clear();
                        planned_num_forks = 0;
                        c1_dink_plan.k_star = 8;
                        c1_dink_plan.use_fork = false;
                        c1_dink_plan.fork_depth = -1;
                        c1_dink_plan.fork_alt_tok = -1;
                        if (tree_v2_step_planned) {
                            tree_v2_planned_k         = 8;
                            tree_v2_planned_f         = 0;
                            tree_v2_planned_fork_rows = 0;
                            tree_v2_pred_emit         = k8_emit;
                            tree_v2_planned_ms        = k8_ms;
                        }
                    }
                }
                c1_dink_planned = true;
                c1_union_probs_ready = true;
                c1_union_k_orig = std::min<int32_t>(k_neural_c1, ds41::runtime::kMaxSpecK);
                for (int j = 0; j < c1_union_k_orig; ++j) {
                    c1_union_q[j]  = oco_p1[j];
                    c1_union_s1[j] = oco_p2[j];
                    c1_union_s2[j] = use_third ? oco_p3[j] : 0.0;
                }
            } else if (c1_dink_active && have_live_confs &&
                dec_slots[0].neural_idx >= 0 && dec_slots[0].k_slot > 0) {
                const size_t base_off =
                    static_cast<size_t>(dec_slots[0].neural_idx) * static_cast<size_t>(max_k_neural);
                if (base_off + static_cast<size_t>(dec_slots[0].k_slot) <= draft_confs.size() &&
                    draft_confs[base_off] >= 0.0f) {
                    const float* c0 = draft_confs.data() + base_off;
                    float oco_c0[ds41::runtime::kMaxSpecK]{};
                    const auto& r0_dink = engine->reqs.at(dec_slots[0].req_id);
                    for (int j = 0; j < dec_slots[0].k_slot && j < ds41::runtime::kMaxSpecK; ++j) {
                        oco_c0[j] = r0_dink.spec_state.oco_cal.calibrate_prob(j, c0[j]);
                    }
                    c1_dink_plan = engine->c1_dink_ctrl.plan(
                        dec_slots[0].k_slot, oco_c0,
                        fork_top2_ready ? fork_p1 : nullptr,
                        fork_top2_ready ? fork_p2 : nullptr,
                        fork_top2_ready ? fork_sib_toks : nullptr);
                    c1_dink_planned = true;
                    dec_slots[0].k_slot = std::min(dec_slots[0].k_slot, c1_dink_plan.k_star);
                }
            } else if (dec_slots.size() == 1u && engine->adaptive_k_enabled && !conf_gate_c1_step &&
                !fork_is_gumbel_posterior && have_live_confs &&
                !binv_exact_bv_step && dec_slots[0].neural_idx >= 0 && dec_slots[0].k_slot > 0 &&
                engine->reqs.at(dec_slots[0].req_id).params.temperature <= 0.0f &&
                ds41::routing::greedy_adapt_k_enabled()) {
                // T=0.0 greedy C1 adaptive-K survival ratio pruner (100% 0-ULP greedy exact).
                const size_t base_off =
                    static_cast<size_t>(dec_slots[0].neural_idx) * static_cast<size_t>(max_k_neural);
                if (base_off + static_cast<size_t>(dec_slots[0].k_slot) <= draft_confs.size() &&
                    draft_confs[base_off] >= 0.0f) {
                    const int k_orig = dec_slots[0].k_slot;
                    int k_star = 0;
                    // DS41_C1_OPT_TREE: choose the depth and its siblings together (ds41_c1_opt_tree.hpp).
                    ds41::c1::OptTreePlan opt_tree{};
                    ds41::c1::OptTreeYContInput ycont_in{};
                    int32_t greedy_cont_toks[ds41::c1::OptTreePlan::kMaxContSteps] = {-1, -1};
                    if (engine->c1_opt_tree_cfg.enabled && step_tree_cost_v2.enabled &&
                        step_tree_cost_v2.closed_loop && use_gumbel_top8_step && fork_top2_ready &&
                        !dec_slots[0].use_block_verify && k_orig <= ds41::c1::OptTreePlan::kMaxK) {
                        const auto& r0_o = engine->reqs.at(dec_slots[0].req_id);
                        const auto& cost = step_tree_cost_v2;
                        const double* pt = (cost.plant_id && !binv_exact) ? engine->c1_tree_plant_id.t_ms : nullptr;
                        const auto& st_cost = r0_o.spec_state.static_cost;
                        const int64_t f0 = st_cost.floor_us(0);
                        const int64_t fp = st_cost.floor_us(dec_slots[0].base_pos);
                        tree_v2_kv_delta_us = (fp > f0) ? (fp - f0) : 0;
                        const double kv_ms = static_cast<double>(tree_v2_kv_delta_us) * 0.001;
                        bool same_draft = true;
                        bool sibling_ok[ds41::c1::OptTreePlan::kMaxK]{};
                        bool alt2_ok[ds41::c1::OptTreePlan::kMaxK]{};
                        for (int j = 0; j < k_orig; ++j) {
                            const int32_t prim = draft_toks[base_off + static_cast<size_t>(j)];
                            same_draft = same_draft && fork_prim_toks[j] == prim;
                            const bool pure_neural =
                                dec_slots[0].sam_specs[j].kind == ds41::stoch_sam::SamProposalKind::PureNeural;
                            sibling_ok[j] = fork_sib_toks[j] >= 0 && fork_sib_toks[j] != prim && pure_neural;
                            alt2_ok[j] = fork_sib2_toks[j] >= 0 && fork_sib2_toks[j] != prim &&
                                fork_sib2_toks[j] != fork_sib_toks[j] && pure_neural;
                        }
                        const int f_max = can_try_spec_fork
                            ? std::min<int>(engine->c1_tree_max_forks, num_free_fork_slots) : 0;
                        if (same_draft) {
                            if (engine->ytree_fork_cont_cfg.enabled &&
                                ds41::tp::tp_feature_policy(static_cast<int>(engine->cfg.world_size)).greedy_ingraph_ycont &&
                                f_max >= 1 && sibling_ok[0] && k_orig >= 2) {
                                const int rem_cont = std::max(0, std::min(
                                    r0_o.params.max_tokens - r0_o.generated - 2,
                                    (max_model_len - 1) - r0_o.next_pos - 1));
                                const int y_req = std::min<int>({
                                    engine->tp4_runtime.ingraph_ycount(fork_sib_toks[0]),
                                    engine->ytree_fork_cont_cfg.max_fork_len - 1,
                                    ds41::c1::OptTreePlan::kMaxContSteps,
                                    rem_cont
                                });
                                if (y_req >= 1) {
                                    double y_p1[ds41::c1::OptTreePlan::kMaxContSteps]{};
                                    float  y_conf[ds41::c1::OptTreePlan::kMaxContSteps]{};
                                    if (engine->tp4_runtime.get_ingraph_ycont(
                                            0, fork_sib_toks[0], y_req, greedy_cont_toks, y_p1, y_conf)) {
                                        ycont_in.count = y_req;
                                        for (int c = 0; c < y_req; ++c) {
                                            ycont_in.conf[c] = y_conf[c];
                                            ycont_in.p1[c]   = y_p1[c];
                                        }
                                    }
                                }
                            }
                            const bool m9_sharded_o = engine->tp4_runtime.mhc_shard_m9_active();
                            const int eff_adapt_max_k_o = engine->c1_adapt_cfg.effective_max_k(dec_slots[0].base_pos);
                            // Same call as the fallback below: a confident long chain keeps the shipped plan.
                            const int shipped_k = c1_adapt_depth_step
                                ? ds41::c1::select_verify_k_linear(
                                      k_orig, draft_confs.data() + base_off, cost, c1_kv_delta_ms, pt,
                                      r0_o.c1_adapt_state.m9_tested, eff_adapt_max_k_o,
                                      m9_sharded_o)
                                : ds41::routing::plan_greedy_adapt_k_v2(
                                      k_orig, draft_confs.data() + base_off, cost, kv_ms, pt);
                            if (engine->c1_opt_tree_cfg.greedy_tree_v2) {
                                const ds41::routing::Routes* chain_r[ds41::c1::OptTreePlan::kMaxK + 1]{};
                                const ds41::routing::Routes* alt1_r[ds41::c1::OptTreePlan::kMaxK]{};
                                const ds41::routing::Routes* alt2_r[ds41::c1::OptTreePlan::kMaxK]{};
                                const auto* rh = r0_o.route_history.get();
                                if (rh) {
                                    chain_r[0] = seam_prewarm.resolve_root(r0_o.last_token, rh);
                                    for (int j = 0; j < k_orig; ++j) {
                                        chain_r[j + 1] = rh->find(draft_toks[base_off + static_cast<size_t>(j)]);
                                        alt1_r[j] = sibling_ok[j] ? rh->find(fork_sib_toks[j]) : nullptr;
                                        alt2_r[j] = alt2_ok[j] ? rh->find(fork_sib2_toks[j]) : nullptr;
                                    }
                                    for (int c = 0; c < ycont_in.count; ++c) {
                                        ycont_in.routes[c] = rh->find(greedy_cont_toks[c]);
                                    }
                                }
                                ds41::c1::OptTreeV2Options v2_opt{};
                                v2_opt.p3            = fork_p3;
                                v2_opt.alt2_ok       = alt2_ok;
                                v2_opt.chain_routes  = rh ? chain_r : nullptr;
                                v2_opt.alt1_routes   = rh ? alt1_r : nullptr;
                                v2_opt.alt2_routes   = rh ? alt2_r : nullptr;
                                v2_opt.ycont         = (ycont_in.count > 0) ? &ycont_in : nullptr;
                                v2_opt.us_per_expert = ds41::routing::expert_us * step_expert_cost_scale;
                                opt_tree = ds41::c1::plan_opt_tree_v2(
                                    k_orig, draft_confs.data() + base_off, fork_p1, fork_p2, sibling_ok,
                                    f_max, verify_limit, r0_o.spec_state.tree_v2_state.current_hurdle_tps(cost),
                                    cost, kv_ms, pt, ds41::c1::kOptTreeWeights, shipped_k, v2_opt);
                            } else {
                                opt_tree = ds41::c1::plan_opt_tree(
                                    k_orig, draft_confs.data() + base_off, fork_p1, fork_p2, sibling_ok,
                                    f_max, verify_limit, r0_o.spec_state.tree_v2_state.current_hurdle_tps(cost),
                                    cost, kv_ms, pt, ds41::c1::kOptTreeWeights, shipped_k,
                                    (ycont_in.count > 0) ? &ycont_in : nullptr);
                            }
                            if (opt_tree.probs_valid) {
                                c1_union_probs_ready = true;
                                c1_union_k_orig = std::min<int32_t>(k_orig, ds41::runtime::kMaxSpecK);
                                for (int j = 0; j < c1_union_k_orig; ++j) {
                                    c1_union_q[j]  = opt_tree.q[j];
                                    c1_union_s1[j] = opt_tree.s[j];
                                    c1_union_s2[j] = opt_tree.s2[j];
                                }
                            }
                        }
                        // K=8 (M=9) stays a separate linear candidate, as for T > 0.
                        double k8_emit = 0.0, k8_ms = 0.0;
                        if (opt_tree.valid && c1_adapt_depth_step &&
                            engine->c1_adapt_cfg.effective_max_k(dec_slots[0].base_pos) >= 8 &&
                            k_orig >= 8 && verify_limit >= 9 && engine->max_prefill_chunk >= 9 &&
                            ds41::c1::should_choose_linear_k8(
                                opt_tree.q, k_orig, opt_tree.expected_emit, opt_tree.expected_ms, cost, kv_ms, pt,
                                r0_o.c1_adapt_state.m9_tested, &k8_emit, &k8_ms,
                                engine->tp4_runtime.mhc_shard_m9_active())) {
                            opt_tree.k = 8;
                            opt_tree.num_forks = 0;
                            opt_tree.total_fork_rows = 0;
                            opt_tree.fork_len[0] = 0;
                            opt_tree.expected_emit = k8_emit;
                            opt_tree.expected_ms = k8_ms;
                            dec_slots[0].c1_k8_linear_selected = true;
                        }
                    }
                    if (opt_tree.valid) {
                        k_star = opt_tree.k;
                        int32_t total_frows = 0;
                        for (int f = 0; f < opt_tree.num_forks; ++f) {
                            const int32_t d = opt_tree.fork_depth[f];
                            const int32_t alt_tok = (opt_tree.fork_rank[f] == 2) ? fork_sib2_toks[d] : fork_sib_toks[d];
                            int32_t flen = 1;
                            if (f == 0 && opt_tree.fork_len[0] >= 2 &&
                                d == 0 && opt_tree.fork_rank[0] == 1 &&
                                opt_tree.fork_len[0] <= ds41::ytree_p28a::kMaxForkLen &&
                                ycont_in.count >= (opt_tree.fork_len[0] - 1) &&
                                greedy_cont_toks[0] >= 0) {
                                flen = opt_tree.fork_len[0];
                                planned_fork0_cont_depth   = 0;
                                planned_fork0_cont_alt     = alt_tok;
                                planned_fork0_cont_toks[0] = greedy_cont_toks[0];
                                planned_fork0_cont_toks[1] = (flen >= 3 && ycont_in.count >= 2) ? greedy_cont_toks[1] : -1;
                                double cm = 1.0;
                                double cev = 0.0;
                                for (int cc = 0; cc < flen - 1 && cc < ds41::c1::OptTreePlan::kMaxContSteps; ++cc) {
                                    cm *= std::clamp(opt_tree.q_cont[cc], 0.0, 1.0);
                                    cev += cm;
                                }
                                c1_union_fork0_cont_ev = std::clamp(opt_tree.s[0], 0.0, 1.0) * cev;
                            }
                            planned_forks[planned_num_forks++] = {d, alt_tok, flen};
                            total_frows += flen;
                        }
                        c1_dink_planned = true; // the fork step takes planned_forks, not the fixed gate
                        // Siblings/continuations were priced at this depth: later SAM rows must not take their place.
                        if (planned_num_forks > 0) b2_k_limit = std::min(b2_k_limit, k_star);
                        tree_v2_step_planned      = true;
                        tree_v2_step_sampled      = false;
                        tree_v2_planned_k         = k_star;
                        tree_v2_planned_f         = planned_num_forks;
                        tree_v2_planned_fork_rows = total_frows;
                        tree_v2_pred_emit         = opt_tree.expected_emit;
                        tree_v2_planned_ms        = opt_tree.expected_ms;
                    } else if (c1_adapt_depth_step) {
                        const auto& r0_g = engine->reqs.at(dec_slots[0].req_id);
                        const double* pt = (step_tree_cost_v2.enabled && step_tree_cost_v2.plant_id && !binv_exact)
                            ? engine->c1_tree_plant_id.t_ms : nullptr;
                        k_star = ds41::c1::select_verify_k_linear(
                            k_orig, draft_confs.data() + base_off, step_tree_cost_v2,
                            c1_kv_delta_ms, pt, r0_g.c1_adapt_state.m9_tested,
                            engine->c1_adapt_cfg.effective_max_k(dec_slots[0].base_pos),
                            engine->tp4_runtime.mhc_shard_m9_active());
                        if (k_star == 8) dec_slots[0].c1_k8_linear_selected = true;
                        if (step_tree_cost_v2.enabled) {
                            const auto& st_cost = r0_g.spec_state.static_cost;
                            const int64_t f0 = st_cost.floor_us(0);
                            const int64_t fp = st_cost.floor_us(dec_slots[0].base_pos);
                            tree_v2_kv_delta_us = (fp > f0) ? (fp - f0) : 0;
                            tree_v2_step_planned      = true;
                            tree_v2_step_sampled      = false;
                            tree_v2_planned_k         = std::min(k_orig, k_star);
                            tree_v2_planned_f         = 0;
                            tree_v2_planned_fork_rows = 0;
                            tree_v2_pred_emit         = 1.0;
                            tree_v2_planned_ms        = static_cast<double>(
                                step_tree_cost_v2.step_us(tree_v2_planned_k, 0, 0, tree_v2_kv_delta_us, 0, pt)) * 0.001;
                        }
                    } else if (step_tree_cost_v2.enabled) {
                        const auto& st_cost = engine->reqs.at(dec_slots[0].req_id).spec_state.static_cost;
                        const int64_t f0 = st_cost.floor_us(0);
                        const int64_t fp = st_cost.floor_us(dec_slots[0].base_pos);
                        tree_v2_kv_delta_us = (fp > f0) ? (fp - f0) : 0;
                        const double* pt = (step_tree_cost_v2.plant_id && !binv_exact)
                            ? engine->c1_tree_plant_id.t_ms : nullptr;
                        k_star = ds41::routing::plan_greedy_adapt_k_v2(
                            k_orig, draft_confs.data() + base_off, step_tree_cost_v2,
                            static_cast<double>(tree_v2_kv_delta_us) * 0.001, pt);
                        tree_v2_step_planned      = true;
                        tree_v2_step_sampled      = false;
                        tree_v2_planned_k         = std::min(k_orig, k_star);
                        tree_v2_planned_f         = 0;
                        tree_v2_planned_fork_rows = 0;
                        tree_v2_pred_emit         = 1.0;
                        tree_v2_planned_ms        = static_cast<double>(
                            step_tree_cost_v2.step_us(tree_v2_planned_k, 0, 0, tree_v2_kv_delta_us, 0, pt)) * 0.001;
                    } else {
                        k_star = ds41::routing::plan_greedy_adapt_k(
                            k_orig, draft_confs.data() + base_off);
                    }
                    if (is_tp2_probe(dec_slots[0])) k_star = std::max(k_star, 1);
                    dec_slots[0].k_slot = std::min(k_orig, k_star);
                    if (max_k_neural > k_orig && k_star == k_orig && planned_num_forks == 0) {
                        double reach = 1.0; // 0 when the tree planner did not run
                        for (int j = 0; j < k_orig; ++j) reach *= opt_tree.q[j];
                        const int ext_cap = c1_adapt_depth_step
                            ? std::min(max_k_neural, engine->c1_adapt_cfg.effective_max_k(dec_slots[0].base_pos))
                            : max_k_neural;
                        const int ext_room = std::min(verify_limit, engine->max_prefill_chunk) - 1 - k_orig;
                        if (ext_cap > k_orig) {
                            long_draft = ds41::c1::extend_full_draft(
                                k_orig, ext_cap, ext_room, draft_confs.data() + base_off, reach,
                                engine->reqs.at(dec_slots[0].req_id).spec_state.tree_v2_state.current_hurdle_tps(step_tree_cost_v2),
                                step_tree_cost_v2, (step_tree_cost_v2.plant_id && !binv_exact) ? engine->c1_tree_plant_id.t_ms : nullptr);
                        }
                    }
                    if (k_star < k_orig) {
                        b2_k_limit = std::min(b2_k_limit, k_star);
                    }
                }
            } else if (conf_gate_on && engine->adaptive_k_enabled && allow_prune_this_batch &&
                (use_b18_multi || have_live_confs)) {
                const bool profiled_budget_multi =
                    profiled_budget_step && use_b18_multi && !any_block_verify_draft &&
                    engine->profiled_budget_cfg.applies(static_cast<int>(dec_slots.size()));
                const bool tail_price = profiled_budget_multi && tp2_gov_step && binv_exact &&
                    engine->tp2_dynamic_k.tail_price(live_request_count, static_cast<int>(dec_slots.size())) &&
                    engine->spec_verify_policy == ds41::bverify::SpecVerifyPolicy::Gumbel &&
                    !engine->profiled_budget_cfg.sweep && !edit_copy_chats_step;
                const char* irls_env = std::getenv("DS41_MARGIN_IRLS");
                const bool irls_opt_in = (irls_env && irls_env[0] != '\0' && std::atoi(irls_env) != 0);
                std::vector<ds41::BlockVerifySurvivalEstimator> cg_estimators;
                std::vector<std::vector<float>> cg_surv_probs;
                int longest_copy = 0;
                std::vector<int32_t> cg_remaining_tokens;
                std::vector<int32_t> cg_max_tokens;
                cg_estimators.reserve(dec_slots.size());
                cg_surv_probs.reserve(dec_slots.size());
                cg_remaining_tokens.reserve(dec_slots.size());
                cg_max_tokens.reserve(dec_slots.size());
                for (auto& sds : dec_slots) {
                    const auto& req_ref = engine->reqs.at(sds.req_id);
                    cg_estimators.push_back(req_ref.ew_estimator);
                    cg_remaining_tokens.push_back(
                        std::max<int32_t>(0, req_ref.params.max_tokens - req_ref.generated));
                    cg_max_tokens.push_back(
                        std::max<int32_t>(0, req_ref.params.max_tokens));
                    std::vector<float> surv;
                    if (sds.neural_idx >= 0 && sds.k_slot > 0) {
                        const size_t base_off =
                            static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural);
                        const bool slot_has_conf =
                            (base_off + static_cast<size_t>(sds.k_slot) <= draft_confs.size()) &&
                            (draft_confs[base_off] >= 0.0f);
                        float pi1_buf[ds41::runtime::kMaxSpecK]{};
                        bool slot_is_pi = false;
                        const bool pi1_valid =
                            use_gumbel_top8_step && (dec_slots.size() >= 2u) &&
                            engine->tp4_runtime.get_last_draft_top16_pi1(
                                sds.neural_idx, sds.k_slot, pi1_buf, &slot_is_pi);
                        const bool use_clairvoyant_slot =
                            engine->clairvoyant_b18_enabled && pi1_valid && slot_is_pi;
                        if (profiled_budget_multi && (slot_has_conf || pi1_valid)) {
                            const float temp = req_ref.params.temperature;
                            const bool pi_usable = pi1_valid && (slot_is_pi || temp <= 0.0f);
                            surv.resize(static_cast<size_t>(sds.k_slot));
                            float cum = 1.0f;
                            const int n_cal = std::min<int>(sds.k_slot, ds41::runtime::kMaxSpecK);
                            sds.draft_q_cal_n = (temp <= 0.0f) ? n_cal : 0;
                            for (int j = 0; j < sds.k_slot; ++j) {
                                const float q_j = ds41::profiled_budget::calibrated_accept_probability(
                                    pi_usable ? pi1_buf[j] : -1.0f,
                                    slot_has_conf ? draft_confs[base_off + static_cast<size_t>(j)] : -1.0f,
                                    temp, j, &req_ref.greedy_cal);
                                if (temp <= 0.0f && j < n_cal) {
                                    sds.draft_q_cal[j] = q_j;
                                }
                                cum *= q_j;
                                surv[static_cast<size_t>(j)] = cum;
                            }
                        } else if (use_clairvoyant_slot) {
                            surv.resize(static_cast<size_t>(sds.k_slot));
                            const float b18_pi_w =
                                (!engine->clairvoyant_b18_weight_explicit && engine->gumbel_top8_cfg.bayes_top16)
                                    ? 1.0f
                                    : engine->clairvoyant_b18_weight;
                            ds41::gumbel_top8::compute_clairvoyant_b18_survival(
                                pi1_buf,
                                slot_has_conf ? (draft_confs.data() + base_off) : nullptr,
                                sds.k_slot,
                                b18_pi_w,
                                surv.data());
                        } else if (slot_has_conf) {
                            surv.resize(static_cast<size_t>(sds.k_slot));
                            float cum = 1.0f;
                            const bool use_irls = irls_opt_in && (req_ref.margin_irls.refits() > 0u);
                            for (int j = 0; j < sds.k_slot; ++j) {
                                const float p_step = draft_confs[base_off + static_cast<size_t>(j)];
                                const float pc_raw = std::isfinite(p_step)
                                    ? std::max(0.0f, std::min(1.0f, p_step))
                                    : 0.0f;
                                const float pc = use_irls
                                    ? req_ref.margin_irls.predict(0.0f, j, req_ref.params.temperature, -1.0f, pc_raw)
                                    : pc_raw;
                                cum *= pc;
                                surv[static_cast<size_t>(j)] = cum;
                            }
                        } else {
                            // Clean causal fallback to per-stream E[w_j] survival curve when ConfHead absent
                            surv = req_ref.ew_estimator.survival_curve(sds.k_slot);
                        }
                    } else if (sds.used_copy_draft && sds.k_slot > 0) {
                        if (static_cast<int>(sds.copy_survival.size()) >= sds.k_slot) {
                            surv.assign(sds.copy_survival.begin(), sds.copy_survival.begin() + sds.k_slot);
                            longest_copy = std::max(longest_copy, static_cast<int>(sds.k_slot));
                        } else {
                            surv.resize(static_cast<size_t>(sds.k_slot));
                            float cum = 1.0f;
                            for (int j = 0; j < sds.k_slot; ++j) {
                                // Longer copies are priced by how often this request's copies hold.
                                cum = adapt_wide_step
                                    ? std::min(cum, adapt::copy_survival(
                                          j + 1, sds.copy_match_len, req_ref.wide_copy_policy.km_survival(j + 1),
                                          req_ref.wide_copy_policy.history_size()))
                                    : cum * 0.99f;
                                surv[static_cast<size_t>(j)] = cum;
                            }
                        }
                    }
                    if (adapt_step && profiled_budget_multi && sds.neural_idx >= 0) {
                        sds.draft_survival_n = static_cast<int32_t>(
                            std::min(surv.size(), static_cast<size_t>(ds41::runtime::kMaxSpecK)));
                        std::copy_n(surv.data(), sds.draft_survival_n, sds.draft_survival);
                    }
                    if (sds.offer_copy && profiled_budget_multi && !sds.used_copy_draft &&
                        static_cast<int32_t>(surv.size()) == sds.k_slot) {
                        auto& r = engine->reqs.at(sds.req_id);
                        std::vector<int32_t> copy;
                        const int offer_k_cap = (verify_limit > ds41::staged_swa::kMaxStagedRows)
                            ? std::min(engine->edit_copy_cfg.max_k, ds41::kv_layout::kMaxCopyK)
                            : engine->edit_copy_cfg.max_k;
                        const auto offer = ds41::edit_copy::offer(
                            r.edit_copy, std::min({offer_k_cap, (max_model_len - 1) - r.next_pos,
                                                   r.params.max_tokens - r.generated - 1}),
                            sds.k_slot > 0 ? draft_toks.data() + static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural)
                                           : nullptr,
                            surv, copy);
                        if (offer == ds41::edit_copy::Offer::kInstead) {
                            sds.draft_source    = ds41::c1::DraftSource::EditCopy;
                            sds.used_copy_draft = true;
                            sds.neural_idx      = -1;
                            sds.copy_tokens     = std::move(copy);
                        } else if (offer == ds41::edit_copy::Offer::kBehind) {
                            sds.k_neural         = sds.k_slot;
                            sds.sam_chain_tokens = std::move(copy);
                        }
                        if (offer != ds41::edit_copy::Offer::kNoCopy) {
                            sds.k_slot   = static_cast<int32_t>(surv.size());
                            longest_copy = std::max(longest_copy, static_cast<int>(sds.k_slot));
                        }
                    }
                    cg_surv_probs.push_back(std::move(surv));
                }
                const int max_rows_cap = std::min(
                    verify_limit, std::max(engine->adaptive_max_rows, static_cast<int>(dec_slots.size())));
                std::vector<int> pruned_ks;
                if (profiled_budget_multi) {
                    const auto& pcfg = engine->profiled_budget_cfg;
                    double ctx_sum = 0.0;
                    int drafting = 0;
                    for (const auto& sds : dec_slots) {
                        ctx_sum += static_cast<double>(engine->reqs.at(sds.req_id).next_pos);
                        drafting += sds.k_slot > 0;
                    }
                    const float mean_ctx = static_cast<float>(ctx_sum / static_cast<double>(dec_slots.size()));
                    const int neural_b = static_cast<int>(neural_slot_ids.size());
                    const ds41::profiled_budget::CostTable eff_cost =
                        pcfg.cost.with_sunk_draft_body_rows(actual_dspark_body_rows);
                    std::vector<float> finish_w;
                    if (pcfg.finish_weight > 0.0f) {
                        std::vector<ds41::profiled_budget::EmitRate> rates;
                        rates.reserve(dec_slots.size());
                        for (const auto& sds : dec_slots) rates.push_back(engine->reqs.at(sds.req_id).emit_rate);
                        finish_w = ds41::profiled_budget::finish_weights(cg_remaining_tokens, rates, pcfg.finish_weight);
                    }
                    budget_prices =
                        tp2_gov_step &&
                        dec_slots.size() >= 2u &&
                        !pcfg.has_explicit_table &&
                        engine->tp3_cost.on() &&
                        (engine->tp2_dynamic_k.row_plan() & ds41::offload_price::kBudgetPrices) != 0u;
                    const bool c16_intermediate_step =
                        ds41::profiled_budget::c16_intermediate_eligible(
                            static_cast<int>(dec_slots.size()),
                            live_request_count,
                            pre_partition_elig_count,
                            policy_ranks.c16_intermediate_buckets,
                            pcfg.sweep,
                            budget_prices,
                            engine->tp4_runtime.decode_graph_strict_buckets());
                    const auto plan_rows = [&](const auto& cost, bool c16_intermediate = false) {
                        return ds41::profiled_budget::plan(
                            cg_surv_probs, std::max(max_spec_k_cap, longest_copy), std::min(max_rows_cap, pcfg.max_rows), mean_ctx,
                            ++engine->b18_epoch, cost, pcfg.sweep, finish_w.empty() ? nullptr : &finish_w,
                            std::max(ds41::profiled_budget::kExtMaxRows, pcfg.max_rows),
                            c16_intermediate);
                    };
                    auto budget = budget_prices
                        ? plan_rows(engine->tp2_dynamic_k.row_cost(
                              static_cast<uint32_t>(neural_b), static_cast<uint32_t>(max_k_neural),
                              pcfg.cost.ctx_ms_per_1k, pcfg.cost.ctx_max_tokens), false)
                        : plan_rows(eff_cost, c16_intermediate_step);
                    if (pcfg.sweep) {
                        engine->budget_sweep.next(static_cast<int>(dec_slots.size()), budget.rows, drafting, mean_ctx);
                    }
                    pruned_ks = std::move(budget.drafts);
                    // Multi-split pure-const EditCopy prefix splicing + exact fixed-M multiple-choice DP
                    // over remaining pure-neural slots (B=2..16, cap<=15, 0-ULP lossless, O(1) prose fast-path).
                    if ((ordinary_copy_preview_step || edit_copy_chats_step) &&
                        !pcfg.sweep && !tail_price && !copy_only_step && !binv_exact_bv_step && !tp2_gov_step &&
                        engine->edit_copy_cfg.max_k >= ds41::edit_copy::kMinCopyK &&
                        !draft_toks.empty() && max_k_neural > 0 &&
                        dec_slots.size() >= 2u &&
                        dec_slots.size() <= static_cast<size_t>(ds41::edit_copy_ms::kMaxDpSlots)) {
                        namespace ecms = ds41::edit_copy_ms;
                        const size_t B_dp = dec_slots.size();
                        // O(B) pre-scan before touching the DP stack tables: on pure prose (no live
                        // caught-up cursor on any unlocked pure-neural slot), skip immediately.
                        bool any_live_ec = false;
                        for (size_t i = 0; i < B_dp; ++i) {
                            const auto& sds = dec_slots[i];
                            if (sds.used_copy_draft || sds.neural_idx < 0 || sds.k_slot <= 0 ||
                                !sds.sam_chain_tokens.empty() || sds.use_block_verify || is_tp2_probe(sds)) {
                                continue;
                            }
                            const auto& rq = engine->reqs.at(sds.req_id);
                            if (!rq.grammar.checks(rq.generated) && ds41::edit_copy::has_multi_confirmed_copy(rq.edit_copy)) {
                                any_live_ec = true;
                                break;
                            }
                        }
                        if (any_live_ec) {
                            const int ord_copy_cap = engine->tp4_runtime.cold_shield_enabled()
                                ? std::min(engine->edit_copy_cfg.ordinary_preview_max_k(), ds41::cold_shield::kMaxRows - 1)
                                : engine->edit_copy_cfg.ordinary_preview_max_k();
                            int32_t unlocked_slot_idx[ecms::kMaxDpSlots]{};
                            ecms::SlotCandidateTable dp_tables[ecms::kMaxDpSlots]{};
                            int U = 0;
                            int R_free = 0;
                            bool any_splice_hit = false;

                            for (size_t i = 0; i < B_dp; ++i) {
                                const auto& sds = dec_slots[i];
                                const auto& rq  = engine->reqs.at(sds.req_id);
                                const bool sampler_ok = ds41::c1::is_pld_sampler_eligible(
                                    binv_exact, engine->spec_verify_policy, engine->c1_adapt_cfg.pld_stochastic,
                                    rq.params.temperature, rq.params.top_p, rq.params.top_k);
                                const bool pure_neural_unlocked =
                                    !sds.used_copy_draft &&
                                    sds.neural_idx >= 0 &&
                                    sds.k_slot > 0 &&
                                    sds.k_slot <= max_k_neural &&
                                    sds.k_slot <= ecms::kMaxTotalK &&
                                    sds.sam_chain_tokens.empty() &&
                                    !sds.use_block_verify &&
                                    !is_tp2_probe(sds) &&
                                    !rq.grammar.checks(rq.generated) &&
                                    sampler_ok &&
                                    (static_cast<size_t>(sds.neural_idx) + 1u) * static_cast<size_t>(max_k_neural) <= draft_toks.size() &&
                                    pruned_ks[i] >= 0 &&
                                    pruned_ks[i] <= sds.k_slot &&
                                    static_cast<int>(cg_surv_probs[i].size()) >= sds.k_slot;
                                if (!pure_neural_unlocked) continue;

                                const int slot_copy_cap = std::min({
                                    ord_copy_cap,
                                    ecms::kMaxTotalK,
                                    (max_model_len - 1) - rq.next_pos,
                                    rq.params.max_tokens - rq.generated - 1
                                });
                                const double w_i = finish_w.empty() ? 1.0 : static_cast<double>(finish_w[i]);
                                const int32_t* n_toks =
                                    draft_toks.data() + static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural);
                                ecms::probe_slot_options(
                                    rq.edit_copy.get(),
                                    slot_copy_cap,
                                    sds.k_slot,
                                    pruned_ks[i],
                                    w_i,
                                    n_toks,
                                    cg_surv_probs[i].data(),
                                    static_cast<int>(cg_surv_probs[i].size()),
                                    /*require_right_ratio=*/true,
                                    dp_tables[U],
                                    /*prior_phase_only=*/true);
                                any_splice_hit |= dp_tables[U].has_splice;
                                unlocked_slot_idx[U] = static_cast<int32_t>(i);
                                R_free += pruned_ks[i];
                                ++U;
                            }

                            if (any_splice_hit && U > 0 && R_free > 0 && R_free <= ecms::kMaxDpExtra) {
                                const auto dp_res = ecms::solve_fixed_budget_dp(dp_tables, U, R_free);
                                if (dp_res.improved) {
                                    // Atomically stage all splice token vectors and validate invariants
                                    // inside try/catch before mutating any dec_slots entry or pruned_ks.
                                    bool stage_ok = true;
                                    std::vector<std::vector<int32_t>> staged_chains;
                                    int sum_len = 0;
                                    try {
                                        staged_chains.resize(static_cast<size_t>(U));
                                        for (int u = 0; u < U; ++u) {
                                            const int32_t L = dp_res.chosen_len[u];
                                            const int32_t kn = dp_res.chosen_k_neural[u];
                                            const int8_t  pr = dp_res.chosen_probe[u];
                                            sum_len += L;
                                            if (L < 0 || L > dp_tables[u].cap_k || kn < 0 || kn > dp_tables[u].k_avail || kn > L) {
                                                stage_ok = false;
                                                break;
                                            }
                                            if (pr >= 0) {
                                                const int32_t copy_len = L - kn;
                                                if (pr >= dp_tables[u].num_probed ||
                                                    copy_len < ds41::edit_copy::kMinCopyK ||
                                                    copy_len > dp_tables[u].probed_draft[pr].n) {
                                                    stage_ok = false;
                                                    break;
                                                }
                                                const auto& d = dp_tables[u].probed_draft[pr];
                                                staged_chains[static_cast<size_t>(u)].assign(d.token, d.token + copy_len);
                                            } else if (kn != L) {
                                                stage_ok = false;
                                                break;
                                            }
                                        }
                                        if (sum_len != R_free) stage_ok = false;
                                    } catch (...) {
                                        stage_ok = false;
                                    }
                                    if (stage_ok) {
                                        for (int u = 0; u < U; ++u) {
                                            const size_t si = static_cast<size_t>(unlocked_slot_idx[u]);
                                            auto& sds = dec_slots[si];
                                            const int32_t L = dp_res.chosen_len[u];
                                            if (dp_res.chosen_probe[u] >= 0) {
                                                sds.k_neural         = dp_res.chosen_k_neural[u];
                                                sds.sam_chain_tokens = std::move(staged_chains[static_cast<size_t>(u)]);
                                                sds.k_slot           = L;
                                            }
                                            pruned_ks[si] = L;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (tail_price) {
                        for (size_t i = 0; i < dec_slots.size(); ++i) {
                            const auto& sds = dec_slots[i];
                            const bool copy = sds.draft_source == ds41::c1::DraftSource::PLD;
                            if (!copy && sds.neural_idx < 0) continue;
                            pruned_ks[i] = ds41::offload_price::tail_depth(
                                pruned_ks[i], engine->tp2_dynamic_k.p_cold_ewma(), copy, [&](int d) {
                                    if (!copy) return cg_surv_probs[i][d - 1];
                                    const auto& h = engine->reqs.at(sds.req_id).wide_copy_policy;
                                    return adapt::copy_survival(d, sds.copy_match_len, h.km_survival(d), h.history_size());
                                });
                        }
                    }
                } else if (use_b18_multi) {
                    const float thr = engine->conf_sched.threshold_for(static_cast<int>(dec_slots.size()));
                    ds41::moe_tetris::BatchTetrisContext b18_tetris_ctx{};
                    const ds41::moe_tetris::BatchTetrisContext* b18_tetris_ptr = nullptr;
                    const int n_b18 = static_cast<int>(dec_slots.size());
                    if (engine->moe_tetris_cfg.enabled && n_b18 <= ds41::moe_tetris::kMaxBatchB) {
                        b18_tetris_ctx.enabled          = true;
                        b18_tetris_ctx.cfg              = engine->moe_tetris_cfg;
                        b18_tetris_ctx.num_slots        = n_b18;
                        b18_tetris_ctx.draft_ms         = ds41::MeasuredStepCurve::draft_ms_for_batch(n_b18, max_spec_k_cap);
                        b18_tetris_ctx.allow_early_stop = true;
                        for (int bi = 0; bi < n_b18; ++bi) {
                            b18_tetris_ctx.slot_affinities[bi] =
                                &engine->reqs.at(dec_slots[static_cast<size_t>(bi)].req_id).spec_state.expert_affinity;
                        }
                        b18_tetris_ptr = &b18_tetris_ctx;
                    }
                    pruned_ks = ds41::GlobalScoredPrefixBudget::allocate(
                        cg_surv_probs,
                        engine->b18_policy,
                        thr,
                        max_spec_k_cap,
                        max_rows_cap,
                        ++engine->b18_epoch,
                        nullptr,
                        &engine->step_curve,
                        &cg_remaining_tokens,
                        &cg_max_tokens,
                        engine->b18_snap_canonical_m,
                        b18_tetris_ptr);
                } else {
                    // Explicit `DS41_CONF_GATE_C1=1` or `DS41_B18_POLICY=0`: Expert-Union auction
                    pruned_ks = ds41::BytePricedRowMarket::allocate_global_c16_ew(
                        cg_estimators,
                        max_spec_k_cap,
                        max_rows_cap,
                        engine->step_curve,
                        &cg_surv_probs,
                        /*use_expert_union=*/true,
                        /*strictly_causal=*/any_block_verify_draft,
                        /*out_root_admitted=*/nullptr,
                        /*draft_already_paid=*/true);
                }
                // Enforce pruned_ks / k_lead_cap on BOTH neural AND copy-draft slots
                // so copy-draft front-runners cannot leapfrog stragglers or blow row budget!
                // The K=0 probe keeps its one row, whatever the token: it is there to measure the acceptance.
                for (size_t i = 0; i < dec_slots.size(); ++i) {
                    if (is_tp2_probe(dec_slots[i])) pruned_ks[i] = std::max(pruned_ks[i], 1);
                    if (dec_slots[i].k_slot > 0 &&
                        (dec_slots[i].neural_idx >= 0 || dec_slots[i].used_copy_draft)) {
                        dec_slots[i].keep_drafts(pruned_ks[i]);
                    }
                }
            }

            // C1 copy-only and missing-posterior fallbacks bypass the tree.
            // Apply the same primary budget there, before snapshot/verify.
            if (budget_step && dec_slots[0].k_slot > b2_k_limit) {
                dec_slots[0].k_slot = b2_k_limit;
                if (dec_slots[0].draft_source == ds41::c1::DraftSource::PLD) {
                    dec_slots[0].pld_result.count = static_cast<uint8_t>(std::max(0, b2_k_limit));
                } else if (dec_slots[0].used_copy_draft) {
                    dec_slots[0].copy_tokens.resize(b2_k_limit);
                }
            }

            // 3a.6 Exact Lossless DSpark -> SAM Chaining + Mixture q_mix (T == 0 AND T > 0!)
            //   - T <= 0.0f: 0-ULP exact greedy chaining.
            //   - T > 0.0f (DS41_STOCHASTIC_SAM=1 & Block/Token verify):
            //     (1) Exact O(1) Mixture q_mix at the final neural depth j_last = k_neural - 1 for order 3..4
            //         SpecMemory hits (strictly causal: no subsequent neural depth depends on X_{j_last} -> TVD = 0!).
            //     (2) Exact Point-Mass Post-DSpark Stochastic SAM Chaining (j = k_neural .. K-1, q = 1.0)
            //         breaking DSpark's block=5 ceiling at T > 0 with exact TVD = 0!
            //   - Automatically concurrency-gated (`active_reqs <= DS41_SAM_CHAIN_MAX_B`, default 2)
            //     AND lead-capped + row-budget-capped for B >= 2 so C1/C2 keep full SAM wins while C4/C8/C16
            //     never suffer graph shape thrashing or budget blowout!
            // Stage B W3: Pre-L0 Dead Verification Rows (`dead_rows_tau`) strict prefix clamp.
            // Credits: Christopher Owen (`spark-ds41f` `adaptive_verification.py`, Apache-2.0)
            //          & Robert Hattala (`spark-1000gbs-moe`, Apache-2.0).
            // Strictly causal before Layer 0: prunes doomed tail draft rows (`surv < tau`) so
            // MoE & cold NVMe expert reads are skipped completely and commit strictly clamps
            // at `last_live_k` (100% 0-ULP & TVD=0 lossless!).
            if (tp2_gov_step && engine->tp2_dynamic_k.dead_rows_cfg().enabled &&
                !draft_confs.empty() && max_k_neural > 0) {
                for (auto& sds : dec_slots) {
                    if (sds.used_copy_draft || sds.neural_idx < 0 || sds.k_slot <= 0) continue;
                    const size_t base_off =
                        static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural);
                    // A copy behind the drafter's tokens stays as long as all of these do.
                    const int32_t neural = sds.neural_drafts();
                    if (base_off + static_cast<size_t>(neural) > draft_confs.size()) continue;
                    auto dr_cfg = engine->tp2_dynamic_k.dead_rows_cfg();
                    if (budget_prices && !dr_cfg.from_user) continue; // the budget has weighed these rows at the same prices
                    if (is_tp2_probe(sds)) dr_cfg.min_live_drafts = std::max(dr_cfg.min_live_drafts, 1u);
                    const auto live = static_cast<int32_t>(ds41::tp2::live_draft_depth(
                        static_cast<uint32_t>(neural),
                        draft_confs.data() + base_off,
                        dr_cfg,
                        engine->tp2_dynamic_k.p_cold_ewma(),
                        tree_v2_step_planned && step_tree_cost_v2.stream_prices));
                    if (live < neural) sds.keep_drafts(live);
                }
            }

            int cur_batch_rows = 0;
            for (auto& sds : dec_slots) {
                sds.k_neural = sds.neural_drafts();
                cur_batch_rows += (sds.k_slot + 1);
            }
            if (use_spec_dspark && !use_spec_eagle3 && !draft_toks.empty()) {
                int batch_row_limit = any_block_verify_draft
                    ? std::min(verify_limit, engine->tp4_runtime.logits_buf_rows())
                    : verify_limit;
                const bool sam_chain_conc_ok =
                    ds41::GlobalScoredPrefixBudget::should_allow_post_dspark_sam_chain(
                        static_cast<int>(engine->reqs.size()), engine->sam_chain_max_b);
                std::vector<int> sam_slot_lead_caps(dec_slots.size(), ds41::runtime::kMaxSpecK);
                if (dec_slots.size() >= 2u && engine->b18_policy > 0) {
                    const int b18_cap = ds41::conc_unify::resolve_conc_b18_row_cap(
                        static_cast<int>(dec_slots.size()), engine->conc_unify_cfg.conc_unify,
                        ds41::GlobalScoredPrefixBudget::row_budget(
                            static_cast<int>(dec_slots.size()), engine->b18_policy, verify_rows_cap));
                    if (b18_cap > 0) {
                        batch_row_limit = std::min(batch_row_limit, b18_cap);
                    }
                    std::vector<int32_t> sam_rem;
                    std::vector<int32_t> sam_max;
                    sam_rem.reserve(dec_slots.size());
                    sam_max.reserve(dec_slots.size());
                    for (const auto& sds_cap : dec_slots) {
                        const auto& rq = engine->reqs.at(sds_cap.req_id);
                        sam_rem.push_back(std::max<int32_t>(0, rq.params.max_tokens - rq.generated));
                        sam_max.push_back(std::max<int32_t>(0, rq.params.max_tokens));
                    }
                    const auto scfg = ds41::GlobalScoredPrefixBudget::parse_env_straggler_config();
                    if (!profiled_budget_step) {
                        ds41::GlobalScoredPrefixBudget::compute_straggler_slot_caps(
                            sam_rem, &sam_max, static_cast<int>(dec_slots.size()),
                            ds41::runtime::kMaxSpecK, scfg, nullptr, &sam_slot_lead_caps, nullptr);
                    }
                }
                constexpr size_t kQueryHistTail = 64u;
                std::vector<int32_t> query_tail;
                // (Fix 2a): Gather all causal SAM mixture candidates first so we evaluate
                // exact FP64 DSpark probability `r(s)` across all W ranks in ONE tiny collective
                // (ZERO hardcoded `q_dspark_s = 0.0`, 100% BINV=1 identical between C1 and C8!).
                struct PendingSamMixCand {
                    size_t  sds_idx    = 0u;
                    int     j_last     = 0;
                    int32_t draft_row  = -1;
                    int32_t mix_tok    = -1;
                    int32_t mix_ord    = 0;
                    bool    mix_cross  = false;
                    double  draft_temp = 1.0;
                };
                std::vector<PendingSamMixCand> pending_mix_cands;
                for (size_t sds_idx = 0; sds_idx < dec_slots.size(); ++sds_idx) {
                    auto& sds = dec_slots[sds_idx];
                    if (sds.used_copy_draft || sds.neural_idx < 0 || sds.k_neural < 1) {
                        continue;
                    }
                    const auto& r = engine->reqs.at(sds.req_id);
                    const bool is_greedy = (r.params.temperature <= 0.0f);
                    const bool is_stoch_sam = (!is_greedy) && engine->stoch_sam_cfg.enabled && sds.use_block_verify;
                    const bool allow_sm_slot = engine->spec_mem_enabled && !(binv_exact && sds.use_block_verify);
                    ds41::tage_ras::TageRasPredictor* slot_tr =
                        r.spec_state.local_tage_ras ? r.spec_state.local_tage_ras.get() : engine->tage_ras.get();
                    const int32_t slot_tr_id = r.spec_state.local_tage_ras ? 0 : sds.slot_id;
                    const bool skip_mix_for_w1_fork =
                        (engine->cfg.world_size == 1u && can_try_spec_fork && &sds == &dec_slots[0]);
                    if (!(is_stoch_sam && !sds.p19c_qmix_applied && (allow_sm_slot || slot_tr) && !skip_mix_for_w1_fork)) continue;

                    const int j_last = sds.k_neural - 1;
                    int32_t mix_tok = -1;
                    int32_t mix_ord = 0;
                    bool mix_cross = false;
                    if (allow_sm_slot) {
                        int32_t mix_tail[ds41::spec_mem::kMaxOrder]{};
                        size_t mix_tail_len = 0u;
                        std::vector<int32_t> pre_buf;
                        pre_buf.reserve(static_cast<size_t>(ds41::spec_mem::kMaxOrder) + static_cast<size_t>(j_last));
                        if (sds.slot_id >= 0 && static_cast<size_t>(sds.slot_id) < engine->slot_history.size()) {
                            const auto& hist = engine->slot_history[static_cast<size_t>(sds.slot_id)];
                            const size_t valid_len = std::min<size_t>(
                                hist.size(), static_cast<size_t>(std::max(0, sds.base_pos)));
                            const size_t take = std::min<size_t>(valid_len, static_cast<size_t>(ds41::spec_mem::kMaxOrder));
                            for (size_t ti = 0u; ti < take; ++ti) {
                                pre_buf.push_back(hist[valid_len - take + ti]);
                            }
                        }
                        pre_buf.push_back(r.last_token);
                        for (int j = 0; j < j_last; ++j) {
                            pre_buf.push_back(
                                draft_toks[static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural) + j]);
                        }
                        const size_t m_take = std::min<size_t>(pre_buf.size(), static_cast<size_t>(ds41::spec_mem::kMaxOrder));
                        for (size_t ti = 0u; ti < m_take; ++ti) {
                            mix_tail[mix_tail_len++] = pre_buf[pre_buf.size() - m_take + ti];
                        }
                        const auto mprop = engine->spec_memory.propose_continuation(mix_tail, mix_tail_len, 1);
                        if (mprop.length >= 1 && mprop.confidence >= 0.50f && mprop.tokens[0] >= 0 &&
                            static_cast<int32_t>(mprop.matched_order[0]) >= 3) {
                            mix_tok   = mprop.tokens[0];
                            mix_ord   = static_cast<int32_t>(mprop.matched_order[0]);
                            mix_cross = true;
                        }
                    }
                    if (mix_tok < 0 && slot_tr) {
                        const int32_t* d_ptr =
                            draft_toks.data() + static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural);
                        const auto oprop = slot_tr->query_overlay_for_dspark(
                            slot_tr_id, d_ptr, sds.k_neural, r.params.temperature);
                        if (j_last < oprop.length && oprop.tokens[j_last] >= 0) {
                            const int32_t tord = (oprop.from_ras[j_last] != 0u)
                                ? 8 : static_cast<int32_t>(oprop.provider_len[j_last]);
                            if (tord >= 3 && oprop.estimated_conf[j_last] >= 0.50f) {
                                mix_tok   = oprop.tokens[j_last];
                                mix_ord   = tord;
                                mix_cross = false;
                            }
                        }
                    }
                    if (mix_tok >= 0 && mix_ord >= 3) {
                        const double dt = static_cast<double>(r.params.temperature) * engine->spec_gcouple;
                        pending_mix_cands.push_back({
                            sds_idx,
                            j_last,
                            sds.neural_idx * max_k_neural + j_last,
                            mix_tok,
                            mix_ord,
                            mix_cross,
                            (dt > 0.0) ? dt : static_cast<double>(r.params.temperature),
                        });
                    }
                }
                if (!pending_mix_cands.empty()) {
                    const int n_mc = static_cast<int>(pending_mix_cands.size());
                    std::vector<int32_t> mc_rows(static_cast<size_t>(n_mc));
                    std::vector<int32_t> mc_toks(static_cast<size_t>(n_mc));
                    std::vector<double>  mc_temps(static_cast<size_t>(n_mc));
                    std::vector<double>  mc_r_probs(static_cast<size_t>(n_mc), 0.0);
                    for (int ci = 0; ci < n_mc; ++ci) {
                        mc_rows[static_cast<size_t>(ci)]  = pending_mix_cands[static_cast<size_t>(ci)].draft_row;
                        mc_toks[static_cast<size_t>(ci)]  = pending_mix_cands[static_cast<size_t>(ci)].mix_tok;
                        mc_temps[static_cast<size_t>(ci)] = pending_mix_cands[static_cast<size_t>(ci)].draft_temp;
                    }
                    if (engine->cluster.is_active()) {
                        auto tb = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (!engine->cluster.broadcast_eval_dspark_probs(
                                mc_rows.data(), mc_toks.data(), mc_temps.data(), n_mc)) {
                            return DS41_ERR_INTERNAL;
                        }
                        if (dp) dp->ctrl_bcast_ms += StepProfileStats::ms_since(tb);
                    }
                    std::string perr;
                    if (!engine->tp4_runtime.eval_dspark_token_probs_distributed(
                            mc_rows.data(), mc_toks.data(), mc_temps.data(), n_mc, mc_r_probs.data(), &perr)) {
                        std::fprintf(stderr, "[ds41_engine] rank=0 eval_dspark_token_probs_distributed failed: %s\n",
                                     perr.c_str());
                        return DS41_ERR_INTERNAL;
                    }
                    engine->cluster.note_collective_sync();
                    for (int ci = 0; ci < n_mc; ++ci) {
                        const auto& cand = pending_mix_cands[static_cast<size_t>(ci)];
                        auto& sds = dec_slots[cand.sds_idx];
                        const auto& r = engine->reqs.at(sds.req_id);
                        const double r_dspark_s = mc_r_probs[static_cast<size_t>(ci)];
                        const double alpha = r.spec_state.compute_sam_mix_alpha(
                            cand.mix_ord, r_dspark_s, cand.mix_cross, engine->stoch_sam_cfg.alpha_order5_plus);
                        const auto mspec = ds41::stoch_sam::SamProposalSpec::mixture(cand.mix_tok, alpha, cand.mix_ord);
                        if (mspec.kind == ds41::stoch_sam::SamProposalKind::Mixture) {
                            const size_t d_idx =
                                static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural) +
                                static_cast<size_t>(cand.j_last);
                            const int32_t mixed_tok = ds41::stoch_sam::sample_mixture_draft_token_o1(
                                mspec, draft_toks[d_idx], sds.verify_seed,
                                static_cast<uint64_t>(sds.base_pos + cand.j_last),
                                static_cast<uint32_t>(cand.j_last));
                            draft_toks[d_idx] = mixed_tok;
                            sds.sam_specs[cand.j_last] = mspec;
                            sds.sam_mix_depth = cand.j_last;
                            sds.sam_mix_order = cand.mix_ord;
                            sds.sam_mix_cross = cand.mix_cross;
                        }
                    }
                }

                // Multi-Source Parallel Union Tree (`DSpark + EditCopy/PLD` co-verification in 1 pass, M <= 16):
                // Strictly 0-ULP lossless for BOTH T=0 greedy and T>0 Shared-Gumbel (`!use_block_verify`),
                // zero new env flags, O(1) prose fast-skip when `!ec->has_live_cursor()` and PLD misses.
                if (dec_slots.size() == 1u &&
                    !dec_slots[0].used_copy_draft && dec_slots[0].neural_idx >= 0 && dec_slots[0].k_neural >= 1 &&
                    !is_tp2_probe(dec_slots[0]) && dec_slots[0].sam_chain_tokens.empty() &&
                    can_try_spec_fork && num_free_fork_slots >= 1 &&
                    !dec_slots[0].use_block_verify && long_draft.add == 0 &&
                    !engine->tp4_runtime.cold_shield_enabled() &&
                    !(profiled_budget_step && engine->profiled_budget_cfg.sweep)) {
                    auto& sds = dec_slots[0];
                    auto& r = engine->reqs.at(sds.req_id);
                    const bool is_greedy_u = (r.params.temperature <= 0.0f);
                    const bool is_gumbel_u =
                        (!is_greedy_u) && (!sds.use_block_verify) &&
                        (step_verify_mode == ds41::bverify::SpecVerifyMode::Gumbel);
                    if ((is_greedy_u || is_gumbel_u) && !r.grammar.checks(r.generated) &&
                        ds41::c1::is_pld_sampler_eligible(
                            binv_exact, engine->spec_verify_policy, engine->c1_adapt_cfg.pld_stochastic,
                            r.params.temperature, r.params.top_p, r.params.top_k)) {
                        auto& edit_copy = r.edit_copy;
                        const bool ec_union_avail  = c1_edit_copy_step && (edit_copy != nullptr);
                        const bool pld_union_avail = c1_pld_step && (r.pld_index != nullptr);
                        if (ec_union_avail) {
                            ds41::edit_copy::catch_up_all(edit_copy);
                        }
                        const ds41::edit_copy::EditCopy* ec_const =
                            (ec_union_avail && ds41::edit_copy::has_live_caught_up_cursor(edit_copy))
                                ? edit_copy.get()
                                : nullptr;
                        const ds41::pld::PromptLookup* pld_const = pld_union_avail ? r.pld_index.get() : nullptr;
                        if (ec_const || pld_const) {
                            const size_t off_u =
                                static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural);
                            const int32_t max_pos_u = std::max<int32_t>(0, (max_model_len - 1) - r.next_pos);
                            const int32_t max_gen_u = std::max<int32_t>(0, r.params.max_tokens - r.generated);
                            const int32_t u_max_m = std::min<int32_t>({
                                ds41::c1_union::kMaxUnionM,
                                verify_limit,
                                engine->max_prefill_chunk,
                                engine->decode_max_m,
                                budget_step ? std::max<int32_t>(0, b2_k_limit + 1) : ds41::c1_union::kMaxUnionM
                            });
                            const int32_t u_k_orig = std::min<int32_t>({
                                c1_union_probs_ready ? c1_union_k_orig : max_k_neural,
                                max_k_neural,
                                ds41::c1_union::kMaxPrimaryK,
                                budget_step ? b2_k_limit : ds41::c1_union::kMaxPrimaryK,
                                max_pos_u,
                                std::max<int32_t>(0, max_gen_u - 1)
                            });
                            if (u_k_orig >= 1 && u_max_m >= 3 &&
                                off_u + static_cast<size_t>(u_k_orig) <= draft_toks.size()) {
                                double u_q_buf[ds41::c1_union::kMaxPrimaryK]{};
                                uint8_t u_pure[ds41::c1_union::kMaxPrimaryK]{};
                                const bool has_u_confs =
                                    (off_u + static_cast<size_t>(u_k_orig) <= draft_confs.size()) &&
                                    (draft_confs[off_u] >= 0.0f);
                                for (int32_t j = 0; j < u_k_orig; ++j) {
                                    u_q_buf[j] = c1_union_probs_ready
                                        ? c1_union_q[j]
                                        : (has_u_confs ? static_cast<double>(draft_confs[off_u + static_cast<size_t>(j)]) : 0.70);
                                    u_pure[j] = (sds.sam_specs[j].kind == ds41::stoch_sam::SamProposalKind::PureNeural) ? 1u : 0u;
                                }
                                const int32_t* hist_ptr = nullptr;
                                size_t hist_len = 0u;
                                if (pld_const && sds.slot_id >= 0 &&
                                    static_cast<size_t>(sds.slot_id) < engine->slot_history.size()) {
                                    const auto& sh = engine->slot_history[static_cast<size_t>(sds.slot_id)];
                                    hist_len = std::min<size_t>(sh.size(), static_cast<size_t>(std::max(0, sds.base_pos)));
                                    hist_ptr = sh.data();
                                }
                                const int32_t alt0_probe =
                                    (planned_num_forks >= 1 && planned_forks[0].depth == 0)
                                        ? planned_forks[0].alt_tok
                                        : ((fork_top2_ready && fork_sib_toks[0] >= 0 &&
                                            fork_sib_toks[0] != draft_toks[off_u])
                                               ? fork_sib_toks[0]
                                               : -1);
                                ds41::c1_union::CopyProbe u_probes[ds41::c1_union::kMaxRawCandidates]{};
                                const int u_nprobes = ds41::c1_union::collect_copy_probes(
                                    ec_const, pld_const, hist_ptr, hist_len, r.last_token,
                                    &r.c1_adapt_state.pld_surv, r.params.temperature,
                                    u_k_orig, draft_toks.data() + off_u, u_q_buf, alt0_probe,
                                    std::min<int32_t>(ds41::c1_union::kMaxBranchLen, std::max<int32_t>(0, u_max_m - 2)),
                                    u_probes);
                                if (u_nprobes > 0) {
                                    ds41::c1_union::UnionTreeInput u_in{};
                                    u_in.k_orig        = u_k_orig;
                                    u_in.k_inc         = std::min<int32_t>(sds.k_neural, u_k_orig);
                                    u_in.max_m         = u_max_m;
                                    u_in.max_forks     = std::min<int32_t>({
                                        num_free_fork_slots,
                                        use_gumbel_top8_step ? std::max<int32_t>(1, engine->c1_tree_max_forks) : 1,
                                        ds41::c1_union::kMaxUnionForks
                                    });
                                    u_in.max_gen_rem   = max_gen_u;
                                    u_in.max_pos_rem   = max_pos_u;
                                    u_in.prim_toks     = draft_toks.data() + off_u;
                                    u_in.q             = u_q_buf;
                                    u_in.sib1_toks     = fork_top2_ready ? fork_sib_toks : nullptr;
                                    u_in.s1            = c1_union_probs_ready ? c1_union_s1 : (fork_top2_ready ? fork_p2 : nullptr);
                                    u_in.sib2_toks     = fork_top2_ready ? fork_sib2_toks : nullptr;
                                    u_in.s2            = c1_union_probs_ready ? c1_union_s2 : (fork_top2_ready ? fork_p3 : nullptr);
                                    u_in.pure_neural   = u_pure;
                                    u_in.num_inc_forks = std::min<int32_t>(planned_num_forks, ds41::c1_union::kMaxUnionForks);
                                    for (int32_t fi = 0; fi < u_in.num_inc_forks; ++fi) {
                                        const int32_t fd  = planned_forks[fi].depth;
                                        const int32_t alt = planned_forks[fi].alt_tok;
                                        double ph = 0.0;
                                        if (fd >= 0 && fd < u_k_orig) {
                                            if (fork_top2_ready && alt == fork_sib_toks[fd]) {
                                                ph = c1_union_probs_ready ? c1_union_s1[fd] : fork_p2[fd];
                                            } else if (fork_top2_ready && alt == fork_sib2_toks[fd]) {
                                                ph = c1_union_probs_ready ? c1_union_s2[fd] : fork_p3[fd];
                                            }
                                        }
                                        u_in.inc_forks[fi] = {
                                            fd, alt, planned_forks[fi].fork_len, ph,
                                            (fi == 0 && planned_forks[0].fork_len > 1) ? c1_union_fork0_cont_ev : 0.0
                                        };
                                    }
                                    if (tree_v2_step_planned && tree_v2_pred_emit > 1.0 && tree_v2_planned_ms > 0.0) {
                                        u_in.inc_expected_emit = tree_v2_pred_emit;
                                        u_in.inc_expected_ms   = tree_v2_planned_ms;
                                    }
                                    u_in.hurdle_tps = step_tree_cost_v2.enabled
                                        ? r.spec_state.tree_v2_state.current_hurdle_tps(step_tree_cost_v2)
                                        : (1000.0 * r.c1_adapt_state.neural_rate(
                                              sds.k_neural, step_tree_cost_v2, c1_kv_delta_ms));
                                    u_in.kv_ms = (tree_v2_kv_delta_us > 0)
                                        ? (static_cast<double>(tree_v2_kv_delta_us) * 0.001)
                                        : c1_kv_delta_ms;
                                    u_in.plant_t_ms = (step_tree_cost_v2.enabled && step_tree_cost_v2.plant_id && !binv_exact)
                                        ? engine->c1_tree_plant_id.t_ms
                                        : nullptr;
                                    u_in.cost       = step_tree_cost_v2;
                                    u_in.ignore_eos = r.ignore_eos;

                                    // Price uncapped behind-all EditCopy tail (including >15 LONG copies when
                                    // DS41_EDIT_COPY_LONG is active and prefix reach >= kMinLongTailPrefixReach)
                                    // into best_linear_alt_val so a union tree never displaces a superior
                                    // reachable behind-all or >15 linear copy tail.
                                    if (ec_const && planned_num_forks == 0) {
                                        const bool use_long_u = engine->edit_copy_cfg.long_enabled();
                                        double reach_u = 1.0, prim_e = 1.0;
                                        for (int32_t j = 0; j < sds.k_neural && j < u_k_orig; ++j) {
                                            reach_u *= std::clamp(u_q_buf[j], 0.0, 1.0);
                                            prim_e += reach_u;
                                        }
                                        int32_t ec_hi = std::min<int32_t>({
                                            engine->edit_copy_cfg.max_k,
                                            max_pos_u,
                                            std::max<int32_t>(0, max_gen_u - 1),
                                            std::max<int32_t>(0, verify_limit - 1),
                                            budget_step ? b2_k_limit : engine->edit_copy_cfg.max_k
                                        });
                                        if (use_long_u && reach_u < ds41::edit_copy_ms::kMinLongTailPrefixReach) {
                                            ec_hi = std::min<int32_t>(ec_hi, ds41::kv_layout::kMaxCopyK);
                                        }
                                        const int32_t tail_cap_u = ec_hi - sds.k_neural;
                                        if (tail_cap_u >= ds41::edit_copy::kMinCopyK) {
                                            ds41::edit_copy::Draft tail_d{};
                                            try {
                                                tail_d = ec_const->propose(tail_cap_u, draft_toks.data() + off_u, sds.k_neural);
                                            } catch (...) {
                                                tail_d = {};
                                            }
                                            if (tail_d.n >= ds41::edit_copy::kMinCopyK) {
                                                const double lam_u = u_in.hurdle_tps * 0.001;
                                                double c_u = 1.0, add_e = 0.0;
                                                const int32_t tn_lim = std::min<int32_t>(tail_d.n, tail_cap_u);
                                                for (int32_t tl = 1; tl <= tn_lim; ++tl) {
                                                    const float rp = tail_d.p[tl - 1];
                                                    c_u *= std::isfinite(rp) ? std::clamp(static_cast<double>(rp), 0.0, 1.0) : 0.0;
                                                    add_e += c_u;
                                                    if (tl < ds41::edit_copy::kMinCopyK) continue;
                                                    const int32_t tot_k = sds.k_neural + tl;
                                                    const double ms_t = use_long_u
                                                        ? ds41::staged_swa::long_copy_step_ms(
                                                              step_tree_cost_v2, tot_k, u_in.kv_ms, 0.0)
                                                        : (step_tree_cost_v2.primary_ms(tot_k, u_in.plant_t_ms) + u_in.kv_ms);
                                                    const double tv = (prim_e + reach_u * add_e) - lam_u * std::max(1.0, ms_t);
                                                    if (tv > u_in.best_linear_alt_val) u_in.best_linear_alt_val = tv;
                                                }
                                            }
                                        }
                                    }

                                    const auto uplan = ds41::c1_union::plan_c1_union_tree(u_in, u_probes, u_nprobes);
                                    if (uplan.use_union && uplan.num_forks >= 1) {
                                        const int32_t old_k = sds.k_slot;
                                        sds.k_neural   = uplan.k_primary;
                                        sds.k_slot     = uplan.k_primary;
                                        cur_batch_rows += (sds.k_slot - old_k);
                                        if (uplan.k_primary != 8) sds.c1_k8_linear_selected = false;

                                        planned_num_forks = uplan.num_forks;
                                        for (int32_t fi = 0; fi < uplan.num_forks; ++fi) {
                                            planned_forks[fi] = {
                                                uplan.fork_depth[fi], uplan.fork_alt[fi], uplan.fork_len[fi]
                                            };
                                        }
                                        planned_fork0_cont_depth = uplan.fork_depth[0];
                                        planned_fork0_cont_alt   = uplan.fork_alt[0];
                                        for (int32_t c = 0; c < ds41::ctrl::kMaxWireForkCont; ++c) {
                                            planned_fork0_cont_toks[c] = uplan.fork0_cont[c];
                                        }
                                        planned_fork0_is_union = true;
                                        planned_fork0_union_extended_alt0 = uplan.extended_alt0;
                                        c1_corpus_tail_planned.clear();

                                        c1_dink_planned           = true;
                                        c1_dink_plan.k_star       = uplan.k_primary;
                                        c1_dink_plan.use_fork     = true;
                                        c1_dink_plan.fork_depth   = uplan.fork_depth[0];
                                        c1_dink_plan.fork_alt_tok = uplan.fork_alt[0];

                                        if (step_tree_cost_v2.enabled) {
                                            tree_v2_step_planned      = true;
                                            tree_v2_step_sampled      = !is_greedy_u;
                                            tree_v2_planned_k         = uplan.k_primary;
                                            tree_v2_planned_f         = uplan.num_forks;
                                            tree_v2_planned_fork_rows = uplan.total_m - (1 + uplan.k_primary);
                                            tree_v2_pred_emit         = uplan.expected_emit;
                                            tree_v2_planned_ms        = uplan.expected_ms;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if (!planned_fork0_is_union)
                for (size_t sds_idx = 0; sds_idx < dec_slots.size(); ++sds_idx) {
                    auto& sds = dec_slots[sds_idx];
                    if (sds.used_copy_draft || sds.neural_idx < 0 || sds.k_neural < 1) continue;
                    const auto& r = engine->reqs.at(sds.req_id);
                    const bool is_greedy = (r.params.temperature <= 0.0f);
                    const bool is_stoch_sam = (!is_greedy) && engine->stoch_sam_cfg.enabled && sds.use_block_verify;
                    const bool is_gumbel_sam =
                        (!is_greedy) && (!sds.use_block_verify) &&
                        (step_verify_mode == ds41::bverify::SpecVerifyMode::Gumbel);
                    if (!is_greedy && !is_stoch_sam && !is_gumbel_sam) continue;

                    if (is_tp2_probe(sds)) continue; // no suffix after the token of the K=0 probe
                    if (!sds.sam_chain_tokens.empty()) continue; // a copy has come through the row budget
                    auto& edit_copy = engine->reqs.at(sds.req_id).edit_copy;
                    if (engine->copy_compete_enabled) {
                        // Opt-in post-neural incremental tail competition (DS41_COPY_COMPETE=1):
                        // compares incremental expected tokens conditional on reaching the tail against
                        // incremental target verify cost ONLY (never double-counting draft time!).
                        namespace cc = ds41::copy_compete;
                        cc::Candidate tail_cands[cc::kMaxCandidates];
                        int tail_n = 0;

                        const size_t off = static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural);
                        const bool use_long_tail = engine->edit_copy_cfg.long_enabled();
                        double holds = 1.0;
                        const bool has_dc = (off + static_cast<size_t>(sds.k_neural) <= draft_confs.size()) &&
                                            (draft_confs[off] >= 0.0f);
                        for (int j = 0; j < sds.k_neural; ++j) {
                            const double cj = has_dc ? static_cast<double>(draft_confs[off + static_cast<size_t>(j)]) : 0.70;
                            holds *= std::clamp(cj, 0.0, 1.0);
                        }
                        const double tail_rate = r.c1_adapt_state.neural_rate(sds.k_neural, step_tree_cost_v2, c1_kv_delta_ms);
                        const double base_tail_ms = use_long_tail
                            ? ds41::staged_swa::long_copy_step_ms(step_tree_cost_v2, sds.k_neural, c1_kv_delta_ms, 0.0)
                            : step_tree_cost_v2.primary_ms(sds.k_neural);
                        int tail_long_snap_cap = 0;

                        // 1. EditCopy tail (incumbent_rank = 1, no-fork guard preserved)
                        if (c1_edit_copy_step && planned_num_forks == 0 && edit_copy &&
                            (is_greedy || engine->c1_adapt_cfg.pld_stochastic) && tail_n < cc::kMaxCandidates) {
                            int ec_cap_max = engine->tp4_runtime.cold_shield_enabled()
                                ? std::min(engine->edit_copy_cfg.max_k, ds41::cold_shield::kMaxRows - 1)
                                : engine->edit_copy_cfg.max_k;
                            if (r.filter.on()) ec_cap_max = std::min(ec_cap_max, ds41::token_list::kMaxRows - 1);
                            if (budget_step) ec_cap_max = std::min(ec_cap_max, b2_k_limit);
                            const bool allow_long_ec_tail =
                                use_long_tail && (holds >= ds41::edit_copy_ms::kMinLongTailPrefixReach);
                            if (use_long_tail && !allow_long_ec_tail) {
                                ec_cap_max = std::min(ec_cap_max, ds41::kv_layout::kMaxCopyK);
                            }
                            const int ec_tail_cap = std::min({
                                ec_cap_max - sds.k_neural, (max_model_len - 1) - r.next_pos - sds.k_neural,
                                r.params.max_tokens - r.generated - 1 - sds.k_neural, verify_limit - cur_batch_rows});
                            if (ec_tail_cap >= ds41::edit_copy::kMinCopyK) {
                                if (allow_long_ec_tail) {
                                    tail_long_snap_cap = std::max(tail_long_snap_cap, sds.k_neural + ec_tail_cap);
                                }
                                const auto ec_td = ds41::edit_copy::draft(edit_copy, ec_tail_cap,
                                    draft_toks.data() + off, sds.k_neural);
                                cc::populate_edit_copy(tail_cands[tail_n], ec_td, ec_tail_cap,
                                                       allow_long_ec_tail, /*front_margin=*/0.0, 1u);
                                if (tail_cands[tail_n].eligible) ++tail_n;
                            }
                        }

                        // 2..6. PLD/Legacy, SAM, SpecMemory, TAGE Mode B, CorpusSuffix Mode A
                        const bool sweep_skip = (profiled_budget_step && engine->profiled_budget_cfg.sweep);
                        const bool conc_ok_slot = (is_stoch_sam && binv_exact) ? true : sam_chain_conc_ok;
                        if (!sweep_skip && engine->sam_chain_enabled && engine->sam_chain_max > 0 && conc_ok_slot) {
                            const int max_k_pos = std::max(0, (max_model_len - 1) - r.next_pos);
                            const int max_k_gen = std::max(0, r.params.max_tokens - r.generated - 1);
                            const int lead_cap = (is_stoch_sam && binv_exact)
                                ? ds41::runtime::kMaxSpecK
                                : sam_slot_lead_caps[sds_idx];
                            const int slot_k_limit = std::min(
                                lead_cap, std::min(ds41::runtime::kMaxSpecK, std::min(max_k_pos, max_k_gen)));
                            const int slot_room = std::max(0, std::min(slot_k_limit, b2_k_limit) - sds.k_neural);
                            const int eff_batch_limit = (is_stoch_sam && binv_exact)
                                ? std::min(verify_limit, engine->tp4_runtime.logits_buf_rows())
                                : batch_row_limit;
                            const int batch_room = std::max(0, eff_batch_limit - cur_batch_rows);
                            const int room = std::min(engine->sam_chain_max, std::min(slot_room, batch_room));
                            const bool has_c1_corpus_tail = (sds_idx == 0u && !c1_corpus_tail_planned.empty());
                            const bool corpus_mode_a_avail =
                                engine->corpus_suffix_cfg.enabled &&
                                engine->corpus_suffix_cfg.mode_a_enabled &&
                                engine->corpus_suffix_tree.active() &&
                                (has_c1_corpus_tail || !c1_bayes_tree_active);
                            const int eff_min_chain = corpus_mode_a_avail ? 1 : engine->copy_draft_min_len;
                            if (room >= eff_min_chain) {
                                query_tail.clear();
                                query_tail.reserve(kQueryHistTail + 1u + static_cast<size_t>(sds.k_neural));
                                if (sds.slot_id >= 0 && static_cast<size_t>(sds.slot_id) < engine->slot_history.size()) {
                                    const auto& hist = engine->slot_history[static_cast<size_t>(sds.slot_id)];
                                    const size_t valid_len = std::min<size_t>(
                                        hist.size(), static_cast<size_t>(std::max(0, sds.base_pos)));
                                    const size_t start = (valid_len > kQueryHistTail) ? (valid_len - kQueryHistTail) : 0u;
                                    query_tail.insert(
                                        query_tail.end(),
                                        hist.begin() + static_cast<ptrdiff_t>(start),
                                        hist.begin() + static_cast<ptrdiff_t>(valid_len));
                                }
                                query_tail.push_back(r.last_token);
                                for (int j = 0; j < sds.k_neural; ++j) {
                                    query_tail.push_back(draft_toks[off + static_cast<size_t>(j)]);
                                }

                                const bool allow_sm_chain = engine->spec_mem_enabled && !(binv_exact && sds.use_block_verify);
                                ds41::tage_ras::TageRasPredictor* slot_tr =
                                    r.spec_state.local_tage_ras ? r.spec_state.local_tage_ras.get() : engine->tage_ras.get();
                                const int32_t slot_tr_id = r.spec_state.local_tage_ras ? 0 : sds.slot_id;

                                if (room >= engine->copy_draft_min_len && !(routing_step && has_c1_corpus_tail)) {
                                    if (r.pld_index && tail_n < cc::kMaxCandidates) {
                                        const auto tail_pld = r.pld_index->propose_for_tail(
                                            query_tail.data(), query_tail.size(), room);
                                        if (static_cast<int>(tail_pld.count) >= engine->copy_draft_min_len) {
                                            cc::populate_pld(
                                                tail_cands[tail_n], tail_pld.tokens, static_cast<int>(tail_pld.count),
                                                static_cast<int>(tail_pld.match_len), r.c1_adapt_state.pld_surv,
                                                r.params.temperature, engine->copy_draft_min_len,
                                                false, 0.0, 2u);
                                            if (tail_cands[tail_n].eligible) ++tail_n;
                                        }
                                    } else if (!r.pld_index && tail_n < cc::kMaxCandidates) {
                                        const auto leg_toks = r.copy_drafter.propose_copy(query_tail, room);
                                        if (static_cast<int>(leg_toks.size()) >= engine->copy_draft_min_len) {
                                            cc::populate_from_survival_fn(
                                                tail_cands[tail_n], cc::Source::LegacyCopy,
                                                leg_toks.data(), static_cast<int>(leg_toks.size()),
                                                8, engine->copy_draft_min_len, 0.0, 2u, is_stoch_sam,
                                                [&](int d) { return r.wide_copy_policy.blended_survival(d, r.next_pos); });
                                            if (tail_cands[tail_n].eligible) ++tail_n;
                                        }
                                    }
                                    if (r.sam && tail_n < cc::kMaxCandidates) {
                                        const auto sam_toks = r.sam->extend_chain(query_tail, room);
                                        if (static_cast<int>(sam_toks.size()) >= engine->copy_draft_min_len) {
                                            cc::populate_constant_prob(
                                                tail_cands[tail_n], cc::Source::SAM,
                                                sam_toks.data(), static_cast<int>(sam_toks.size()),
                                                0.84f, 6, engine->copy_draft_min_len, 0.0, 3u, is_stoch_sam);
                                            if (tail_cands[tail_n].eligible) ++tail_n;
                                        }
                                    }
                                    if (allow_sm_chain && tail_n < cc::kMaxCandidates) {
                                        const size_t sm_take = std::min<size_t>(
                                            query_tail.size(), static_cast<size_t>(ds41::spec_mem::kMaxOrder));
                                        const auto cprop = engine->spec_memory.propose_continuation(
                                            query_tail.data() + (query_tail.size() - sm_take), sm_take, room);
                                        const bool cpm_ok =
                                            is_greedy || is_gumbel_sam || cprop.exact_point_mass_eligible ||
                                            (cprop.length > 0 &&
                                             static_cast<int32_t>(cprop.matched_order[0]) >= engine->stoch_sam_cfg.point_mass_min_order);
                                        if (cprop.length >= engine->copy_draft_min_len && cprop.confidence >= 0.65f && cpm_ok) {
                                            cc::populate_constant_prob(
                                                tail_cands[tail_n], cc::Source::SpecMemory,
                                                cprop.tokens, cprop.length,
                                                std::clamp(cprop.confidence, 0.50f, 0.95f),
                                                static_cast<int>(cprop.matched_order[0]),
                                                engine->copy_draft_min_len, 0.0, 4u, is_stoch_sam);
                                            if (tail_cands[tail_n].eligible) ++tail_n;
                                        }
                                    }
                                    if (slot_tr && tail_n < cc::kMaxCandidates) {
                                        const auto tr_chain = slot_tr->query_post_dspark_chain(
                                            slot_tr_id, draft_toks.data() + off, sds.k_neural, room, r.params.temperature);
                                        if (tr_chain.length >= engine->copy_draft_min_len) {
                                            cc::populate_per_pos_prob(
                                                tail_cands[tail_n], cc::Source::TageRas,
                                                tr_chain.tokens, tr_chain.estimated_conf, tr_chain.length,
                                                static_cast<int>(tr_chain.provider_len[0]),
                                                engine->copy_draft_min_len, 0.0, 5u, is_stoch_sam);
                                            if (tail_cands[tail_n].eligible) ++tail_n;
                                        }
                                    }
                                }
                                if (corpus_mode_a_avail && tail_n < cc::kMaxCandidates) {
                                    if (has_c1_corpus_tail) {
                                        const int cn = std::min<int>(static_cast<int>(c1_corpus_tail_planned.size()), room);
                                        if (cn >= 1) {
                                            cc::populate_constant_prob(
                                                tail_cands[tail_n], cc::Source::CorpusSuffix,
                                                c1_corpus_tail_planned.data(), cn,
                                                0.82f, 4, 1, 0.0, 6u, is_stoch_sam);
                                            if (tail_cands[tail_n].eligible) ++tail_n;
                                        }
                                    } else if (!c1_bayes_tree_active) {
                                        const int32_t max_add = std::min<int32_t>(room, ds41::corpus_suffix::kMaxTailExt);
                                        const auto tprop = engine->corpus_suffix_tree.propose_tail_extension(
                                            query_tail.data(), query_tail.size(), max_add, engine->corpus_suffix_cfg);
                                        if (tprop.length > 0) {
                                            cc::populate_constant_prob(
                                                tail_cands[tail_n], cc::Source::CorpusSuffix,
                                                tprop.tokens, std::min<int>(tprop.length, room),
                                                0.82f, 4, 1, 0.0, 6u, is_stoch_sam);
                                            if (tail_cands[tail_n].eligible) ++tail_n;
                                        }
                                    }
                                }
                            }
                        }

                        const int32_t req_first_tok =
                            (long_draft.add > 0 && off + static_cast<size_t>(sds.k_neural) < draft_toks.size())
                            ? draft_toks[off + static_cast<size_t>(sds.k_neural)]
                            : -1;
                        const auto tail_dec = cc::plan_tail_competition(
                            tail_cands, tail_n, sds.k_neural, holds, tail_rate, base_tail_ms,
                            [&](int added) {
                                return use_long_tail
                                    ? ds41::staged_swa::long_copy_step_ms(
                                          step_tree_cost_v2, sds.k_neural + added, c1_kv_delta_ms, 0.0)
                                    : step_tree_cost_v2.primary_ms(sds.k_neural + added);
                            },
                            /*displaced_value=*/0.0, long_draft.add, req_first_tok, tail_long_snap_cap);
                        if (tail_dec.winner_idx >= 0 && tail_dec.added_k > 0) {
                            const auto& tw = tail_cands[tail_dec.winner_idx];
                            const int32_t added = static_cast<int32_t>(tail_dec.added_k);
                            if (is_stoch_sam && tw.source != cc::Source::EditCopy) {
                                for (int32_t c = 0; c < added; ++c) {
                                    sds.sam_specs[sds.k_neural + c] = ds41::stoch_sam::SamProposalSpec::point_mass(
                                        tw.tokens[c], engine->stoch_sam_cfg.point_mass_min_order);
                                }
                            }
                            sds.sam_chain_tokens.assign(tw.tokens, tw.tokens + added);
                            sds.k_slot = sds.k_neural + added;
                            cur_batch_rows += added;
                        }
                        continue;
                    }
                    // Legacy post-neural cascade (DS41_COPY_COMPETE=0, shipped default):
                    // DS41_EDIT_COPY: catch up once, then probe behind ALL k_neural AND up to 1 best
                    // intermediate high-reach split on pure const EditCopy (at most 2 probes total).
                    if (c1_edit_copy_step && planned_num_forks == 0 && edit_copy &&
                        (is_greedy || engine->c1_adapt_cfg.pld_stochastic)) {
                        int most = engine->tp4_runtime.cold_shield_enabled()
                            ? std::min(engine->edit_copy_cfg.max_k, ds41::cold_shield::kMaxRows - 1)
                            : engine->edit_copy_cfg.max_k;
                        if (r.filter.on()) most = std::min(most, ds41::token_list::kMaxRows - 1);
                        if (budget_step) most = std::min(most, b2_k_limit); // these rows count in b2_budget too
                        const size_t off = static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural);
                        const bool use_long_tail = engine->edit_copy_cfg.long_enabled();
                        const int k_orig = sds.k_neural;
                        const int tail_cap = std::min({
                            most - sds.k_neural, (max_model_len - 1) - r.next_pos - sds.k_neural,
                            r.params.max_tokens - r.generated - 1 - sds.k_neural, verify_limit - cur_batch_rows});
                        const int total_cap = k_orig + tail_cap;
                        ds41::edit_copy::catch_up_all(edit_copy);
                        if (edit_copy && total_cap >= 1 + ds41::edit_copy::kMinCopyK &&
                            off + static_cast<size_t>(k_orig) <= draft_confs.size()) {
                            const double base_tail_ms = use_long_tail
                                ? ds41::staged_swa::long_copy_step_ms(
                                      step_tree_cost_v2, k_orig, c1_kv_delta_ms, 0.0)
                                : step_tree_cost_v2.primary_ms(k_orig);
                            const auto chosen = ds41::edit_copy_ms::choose_c1_multisplit(
                                edit_copy.get(),
                                k_orig,
                                total_cap,
                                draft_toks.data() + off,
                                draft_confs.data() + off,
                                r.c1_adapt_state.neural_rate(k_orig, step_tree_cost_v2, c1_kv_delta_ms),
                                base_tail_ms,
                                long_draft.add,
                                /*allow_intermediate=*/!sds.use_block_verify && (is_greedy || is_gumbel_sam),
                                use_long_tail,
                                [&](int total_k) {
                                    return use_long_tail
                                        ? ds41::staged_swa::long_copy_step_ms(
                                              step_tree_cost_v2, total_k, c1_kv_delta_ms, 0.0)
                                        : step_tree_cost_v2.primary_ms(total_k);
                                },
                                [&](int raw_total_k, int cap_total_k) {
                                    return ds41::staged_swa::snap_long_copy_k(raw_total_k, cap_total_k);
                                });
                            const auto& draft = chosen.draft;
                            const int n = chosen.copy_len;
                            if (chosen.use_copy && n >= ds41::edit_copy::kMinCopyK &&
                                ds41::edit_copy::take(draft, n, sds.sam_chain_tokens)) {
                                sds.k_neural         = chosen.k_neural;
                                sds.k_slot           = chosen.k_neural + n;
                                cur_batch_rows += (sds.k_slot - k_orig);
                                continue;
                            }
                        }
                    }
                    // (2) Post-DSpark SAM Chaining (j = k_neural .. K-1): greedy (T<=0) AND exact PointMass (T>0)!
                    // Keep calibration sweep verify M exact by skipping post-budget SAM expansion during sweep.
                    if (profiled_budget_step && engine->profiled_budget_cfg.sweep) continue;
                    const bool conc_ok_slot = (is_stoch_sam && binv_exact) ? true : sam_chain_conc_ok;
                    if (!engine->sam_chain_enabled || engine->sam_chain_max <= 0 || !conc_ok_slot) continue;
                    const int max_k_pos = std::max(0, (max_model_len - 1) - r.next_pos);
                    const int max_k_gen = std::max(0, r.params.max_tokens - r.generated - 1);
                    const int lead_cap = (is_stoch_sam && binv_exact)
                        ? ds41::runtime::kMaxSpecK
                        : sam_slot_lead_caps[sds_idx];
                    const int slot_k_limit = std::min(
                        lead_cap,
                        std::min(ds41::runtime::kMaxSpecK, std::min(max_k_pos, max_k_gen)));
                    const int slot_room = std::max(0, std::min(slot_k_limit, b2_k_limit) - sds.k_neural);
                    const int eff_batch_limit = (is_stoch_sam && binv_exact)
                        ? std::min(verify_limit, engine->tp4_runtime.logits_buf_rows())
                        : batch_row_limit;
                    const int batch_room = std::max(0, eff_batch_limit - cur_batch_rows);
                    const int room = std::min(engine->sam_chain_max, std::min(slot_room, batch_room));
                    const bool has_c1_corpus_tail = (sds_idx == 0u && !c1_corpus_tail_planned.empty());
                    const bool corpus_mode_a_avail =
                        engine->corpus_suffix_cfg.enabled &&
                        engine->corpus_suffix_cfg.mode_a_enabled &&
                        engine->corpus_suffix_tree.active() &&
                        (has_c1_corpus_tail || !c1_bayes_tree_active);
                    const int eff_min_chain = corpus_mode_a_avail ? 1 : engine->copy_draft_min_len;
                    if (room < eff_min_chain) continue;

                    query_tail.clear();
                    query_tail.reserve(kQueryHistTail + 1u + static_cast<size_t>(sds.k_neural));
                    if (sds.slot_id >= 0 && static_cast<size_t>(sds.slot_id) < engine->slot_history.size()) {
                        const auto& hist = engine->slot_history[static_cast<size_t>(sds.slot_id)];
                        const size_t valid_len = std::min<size_t>(
                            hist.size(), static_cast<size_t>(std::max(0, sds.base_pos)));
                        const size_t start = (valid_len > kQueryHistTail) ? (valid_len - kQueryHistTail) : 0u;
                        query_tail.insert(
                            query_tail.end(),
                            hist.begin() + static_cast<ptrdiff_t>(start),
                            hist.begin() + static_cast<ptrdiff_t>(valid_len));
                    }
                    query_tail.push_back(r.last_token);
                    for (int j = 0; j < sds.k_neural; ++j) {
                        query_tail.push_back(
                            draft_toks[static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural) + j]);
                    }

                    // 100% read-only queries against immutable committed indices
                    const bool allow_sm_chain = engine->spec_mem_enabled && !(binv_exact && sds.use_block_verify);
                    ds41::tage_ras::TageRasPredictor* slot_tr =
                        r.spec_state.local_tage_ras ? r.spec_state.local_tage_ras.get() : engine->tage_ras.get();
                    const int32_t slot_tr_id = r.spec_state.local_tage_ras ? 0 : sds.slot_id;
                    std::vector<int32_t> chain_toks;
                    bool used_corpus_tail = false;
                    if (room >= engine->copy_draft_min_len && !(routing_step && has_c1_corpus_tail)) {
                        if (r.pld_index) {
                            const auto tail_pld = r.pld_index->propose_for_tail(
                                query_tail.data(), query_tail.size(), room);
                            if (static_cast<int>(tail_pld.count) >= engine->copy_draft_min_len) {
                                chain_toks.assign(tail_pld.tokens, tail_pld.tokens + tail_pld.count);
                            }
                        } else {
                            chain_toks = r.copy_drafter.propose_copy(query_tail, room);
                        }
                        if (r.sam && static_cast<int>(chain_toks.size()) < engine->copy_draft_min_len) {
                            chain_toks = r.sam->extend_chain(query_tail, room);
                        }
                        if (static_cast<int>(chain_toks.size()) < engine->copy_draft_min_len && allow_sm_chain) {
                            const size_t sm_take = std::min<size_t>(query_tail.size(), static_cast<size_t>(ds41::spec_mem::kMaxOrder));
                            const auto cprop = engine->spec_memory.propose_continuation(
                                query_tail.data() + (query_tail.size() - sm_take), sm_take, room);
                            const bool cpm_ok =
                                is_greedy || is_gumbel_sam || cprop.exact_point_mass_eligible ||
                                (cprop.length > 0 && static_cast<int32_t>(cprop.matched_order[0]) >= engine->stoch_sam_cfg.point_mass_min_order);
                            if (cprop.length >= engine->copy_draft_min_len && cprop.confidence >= 0.65f && cpm_ok) {
                                chain_toks.assign(cprop.tokens, cprop.tokens + cprop.length);
                            }
                        }
                        // Grace L3 TAGE + Structural-RAS Mode B (per-request isolated in BINV=1!)
                        if (static_cast<int>(chain_toks.size()) < engine->copy_draft_min_len && slot_tr) {
                            const int32_t* d_ptr =
                                draft_toks.data() + static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural);
                            const auto tr_chain = slot_tr->query_post_dspark_chain(
                                slot_tr_id, d_ptr, sds.k_neural, room, r.params.temperature);
                            if (tr_chain.length >= engine->copy_draft_min_len) {
                                chain_toks.assign(tr_chain.tokens, tr_chain.tokens + tr_chain.length);
                            }
                        }
                    }
                    // Mode A: Renewal-priced read-only corpus suffix tail extension (1..2 free tokens inside M <= 8!)
                    if (static_cast<int>(chain_toks.size()) < engine->copy_draft_min_len && corpus_mode_a_avail) {
                        if (has_c1_corpus_tail) {
                            chain_toks = c1_corpus_tail_planned;
                            used_corpus_tail = true;
                        } else if (!c1_bayes_tree_active) {
                            const int32_t max_add = std::min<int32_t>(room, ds41::corpus_suffix::kMaxTailExt);
                            const auto tprop = engine->corpus_suffix_tree.propose_tail_extension(
                                query_tail.data(), query_tail.size(), max_add, engine->corpus_suffix_cfg);
                            if (tprop.length > 0) {
                                double step_p[ds41::runtime::kMaxSpecK]{};
                                const size_t base_off =
                                    static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural);
                                const bool has_dc =
                                    (base_off + static_cast<size_t>(sds.k_neural) <= draft_confs.size()) &&
                                    (draft_confs[base_off] >= 0.0f);
                                for (int j = 0; j < sds.k_neural && j < ds41::runtime::kMaxSpecK; ++j) {
                                    step_p[j] = has_dc
                                        ? static_cast<double>(draft_confs[base_off + static_cast<size_t>(j)])
                                        : 0.70;
                                }
                                const int32_t max_m_slot = std::min<int32_t>(8, 1 + sds.k_neural + room);
                                const auto tplan = ds41::corpus_suffix::ReadOnlyCorpusSuffixTree::plan_tail_extension_with_cost(
                                    sds.k_neural, step_p, 0, tprop, engine->static_spec_cost, max_m_slot);
                                if (tplan.add_tokens > 0) {
                                    chain_toks.assign(tplan.tokens, tplan.tokens + tplan.add_tokens);
                                    used_corpus_tail = true;
                                }
                            }
                        }
                    }
                    // A copy that starts with another token than the drafter's next one is wrong more often than that one.
                    if (long_draft.add > 0 && !chain_toks.empty() &&
                        chain_toks[0] != draft_toks[static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural) +
                                                    static_cast<size_t>(sds.k_neural)]) {
                        continue;
                    }
                    const int req_min_len = used_corpus_tail ? 1 : engine->copy_draft_min_len;
                    if (static_cast<int>(chain_toks.size()) >= req_min_len) {
                        if (static_cast<int>(chain_toks.size()) > room) {
                            chain_toks.resize(static_cast<size_t>(room));
                        }
                        const int32_t added = static_cast<int32_t>(chain_toks.size());
                        if (is_stoch_sam) {
                            for (int32_t c = 0; c < added; ++c) {
                                sds.sam_specs[sds.k_neural + c] = ds41::stoch_sam::SamProposalSpec::point_mass(
                                    chain_toks[static_cast<size_t>(c)],
                                    engine->stoch_sam_cfg.point_mass_min_order);
                            }
                        }
                        sds.sam_chain_tokens = std::move(chain_toks);
                        sds.k_slot = sds.k_neural + added;
                        cur_batch_rows += added;
                    }
                }
            }

            if (long_draft.add > 0 && dec_slots[0].sam_chain_tokens.empty() &&
                dec_slots[0].k_neural == tree_v2_planned_k && dec_slots[0].k_slot == tree_v2_planned_k) {
                dec_slots[0].k_slot = dec_slots[0].k_neural = tree_v2_planned_k += long_draft.add;
                tree_v2_pred_emit  += long_draft.emit;
                tree_v2_planned_ms += long_draft.ms;
            }
            if (trace_root > 0) {
                dec_slots[0].k_slot = dec_slots[0].k_neural = 0;
                dec_slots[0].sam_chain_tokens.clear();
            }

            // No row reads a drafted end of the answer (ds41_draft_end.hpp). Only with experts on NVMe: otherwise a row
            // costs 2 to 3 ms, and with many requests the pass would leave the row counts that have a graph.
            const bool end_rows_cut = nvme_offload_active_locked(engine) && binv_exact &&
                                      engine->spec_verify_policy == ds41::bverify::SpecVerifyPolicy::Gumbel &&
                                      !(profiled_budget_step && engine->profiled_budget_cfg.sweep);
            for (auto& sds : dec_slots) {
                if (!end_rows_cut || sds.use_block_verify || engine->reqs.at(sds.req_id).ignore_eos) continue;
                const int32_t n = ds41::draft_end::before_end(
                    sds.k_slot, [&](int32_t j) { return sds.draft_token_at(j, draft_toks, max_k_neural); });
                sds.end_draft = n < sds.k_slot;
                if (sds.end_draft) sds.keep_drafts(n + 1);
            }

            // Build final KV snapshot lists & verify batch offsets from confidence-gated + SAM-chained k_slot!
            snap_slot_ids.clear();
            snap_ks.clear();
            total_verify_rows = 0;
            int num_bv_active = 0;
            for (auto& sds : dec_slots) {
                sds.batch_offset = total_verify_rows;
                if (sds.rows() > 1) {
                    snap_slot_ids.push_back(sds.slot_id);
                    snap_ks.push_back(sds.rows() - 1);
                    if (sds.use_block_verify) ++num_bv_active;
                } else {
                    sds.use_block_verify = false;
                }
                total_verify_rows += sds.rows();
            }
            const bool any_block_verify_exec =
                any_block_verify_draft && (num_bv_active > 0) &&
                (total_verify_rows <= engine->tp4_runtime.logits_buf_rows());

            // 3a.7 Selective F <= 4 Renewal Tree Fork-Verify (`B == 1`, `M <= 8`)!
            //
            //   - Supports BOTH Topology 2A (two-depth fork j1 != j2) AND Topology 2B (width-3 at single
            //     depth j1 with distinct alt1 != alt2) under Shared-Gumbel (`use_gumbel_top8_step`, TVD = 0.0!).
            //   - Hard-guarded to F <= 1 for BlockVerify / TokenVerify / W=1 FP64 residual fork!
            //   - Wrong-Path Reuse (`DS41_WRONG_PATH_REUSE=1`): exposes recycled `y_stale` at depth `j = 0`!
            int32_t fork_active_count = 0;
            int32_t fork_total_rows   = 0;
            int32_t fork_slots[kMaxWireForkBranches]          = {-1, -1, -1, -1};
            int32_t fork_depths[kMaxWireForkBranches]         = {-1, -1, -1, -1};
            int32_t fork_alt_toks[kMaxWireForkBranches]       = {-1, -1, -1, -1};
            int32_t fork_lens[kMaxWireForkBranches]           = {1, 1, 1, 1};
            int32_t fork_sib_batch_rows[kMaxWireForkBranches] = {-1, -1, -1, -1};
            bool    fork_is_wpr_promo[kMaxWireForkBranches]   = {false, false, false, false};
            int32_t fork_cont_toks[ds41::ctrl::kMaxWireForkCont] = {
                -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
            };
            bool    fork0_is_union_copy = false;
            bool    fork0_union_extended_alt0 = false;
            bool    fork_stochastic_w1 = false;
            const bool step_staged_swa =
                ds41::staged_swa::needs_staged_swa_pass(snap_ks.data(), static_cast<int>(snap_ks.size()));
            const bool solo_prep = !step_staged_swa && ds41::multislot_sync::solo_prep(
                engine->kv_solo_prep, static_cast<int>(engine->cfg.world_size),
                engine->tp4_runtime.kv_batch_snapshot_enabled(), snap_slot_ids.size(), dec_slots.size() == 1u);
            WireForkCmd pending_prepare_fork_cmd{};
            const bool sam_fork_compatible =
                dec_slots.empty() ? false :
                (dec_slots[0].sam_chain_tokens.empty() ||
                 use_gumbel_top8_step ||
                 (engine->reqs.at(dec_slots[0].req_id).params.temperature <= 0.0f));
            if (!step_staged_swa && (fork_top2_ready || planned_fork0_is_union) && num_free_fork_slots > 0 && dec_slots.size() == 1u &&
                !engine->reqs.at(dec_slots[0].req_id).grammar.checks(engine->reqs.at(dec_slots[0].req_id).generated) &&
                !(engine->reqs.at(dec_slots[0].req_id).filter.on() && dec_slots[0].use_block_verify) &&
                dec_slots[0].k_neural >= (c1_dink_planned ? 1 : 2) && sam_fork_compatible &&
                (total_verify_rows + 1 <= verify_limit)) {
                auto& r0_mut = engine->reqs.at(dec_slots[0].req_id);
                if (!wpr_applied_this_step) {
                    if (engine->wrong_path_reuse_enabled && !dec_slots[0].use_block_verify &&
                        !r0_mut.grammar.checks(r0_mut.generated)) {
                        const float wpr_top_p = r0_mut.filter.on() ? r0_mut.filter.top_p : r0_mut.params.top_p;
                        const int32_t wpr_top_k = r0_mut.filter.on() ? r0_mut.filter.top_k : r0_mut.params.top_k;
                        if (engine->wpr_v2_enabled) {
                            wpr_step_prov = ds41::p23b::WprV2StepProvenance{};
                            (void)ds41::p23b::apply_wpr_v2_multi_depth(
                                r0_mut.wpr_state, dec_slots[0].base_pos, dec_slots[0].k_slot,
                                r0_mut.params.seed, r0_mut.params.temperature, wpr_top_p, wpr_top_k,
                                fork_prim_toks, fork_sib_toks, nullptr,
                                fork_p1, fork_p2, nullptr,
                                fork_is_gumbel_posterior, false,
                                engine->wpr_no_stale_promo,
                                engine->w4_prune_stats ? &wpr_step_prov : nullptr);
                            if (engine->w4_prune_stats) {
                                engine->wpr_agree_primary    += static_cast<uint64_t>(wpr_step_prov.agree_primary);
                                engine->wpr_agree_fork       += static_cast<uint64_t>(wpr_step_prov.agree_fork);
                                engine->wpr_promo_inserted   += static_cast<uint64_t>(wpr_step_prov.promo_inserted);
                                engine->wpr_promo_suppressed += static_cast<uint64_t>(wpr_step_prov.promo_suppressed);
                            }
                        } else if (r0_mut.wpr_state.matches(
                                dec_slots[0].base_pos, r0_mut.params.seed, r0_mut.params.temperature,
                                wpr_top_p, wpr_top_k)) {
                            (void)ds41::gumbel_top8::apply_wrong_path_reuse_to_fork_depth0(
                                r0_mut.wpr_state.stale_tok, fork_prim_toks[0],
                                fork_sib_toks[0], fork_p1[0], fork_p2[0], fork_is_gumbel_posterior,
                                engine->wpr_no_stale_promo);
                        }
                    }
                    r0_mut.wpr_state.clear();
                }

                // Collect candidate fork branches (up to 2 Sparse-OT, 4 Bayes renewal tree, or 1 legacy)
                int32_t cand_n = 0;
                PlannedForkBranch cand_branches[kMaxWireForkBranches]{};
                if (use_bv_sparse_ot_fork_step && bv_sparse_support_ready) {
                    const auto& r0_sp = engine->reqs.at(dec_slots[0].req_id);
                    const double base_ms = static_cast<double>(engine->step_curve.total_step_ms_for_batch(
                        total_verify_rows, 1, dec_slots[0].k_neural));
                    const double curve_d = static_cast<double>(
                        engine->step_curve.marginal_row_ms(total_verify_rows));
                    const double dt_f1_ms = std::max(0.75, std::min(2.20, curve_d * 0.72));
                    const double dt_f2_ms = dt_f1_ms;
                    const double est_r_toks = std::max(60.0, std::min(200.0,
                        1000.0 * std::max(1.5, r0_sp.smdp_mean_emit) / std::max(10.0, base_ms)));
                    const auto splan = ds41::ot_fork::plan_sparse_ot_fork_economic(
                        dec_slots[0].k_neural, fork_p1, fork_p2, fork_p3, bv_sparse_entropy_q,
                        est_r_toks, dt_f1_ms, dt_f2_ms, engine->sparse_ot_fork_cfg);
                    if (splan.should_fork && splan.fork_depth >= 0 && splan.fork_depth < dec_slots[0].k_neural) {
                        const int32_t jd = splan.fork_depth;
                        const int32_t n_cands_eff = std::min<int32_t>(
                            bv_sparse_rows[jd].num_cands, engine->sparse_ot_fork_cfg.support_L);
                        const double eff_tq = static_cast<double>(r0_sp.params.temperature) *
                            ((std::isfinite(engine->spec_gcouple) && engine->spec_gcouple > 0.0) ? engine->spec_gcouple : 1.0);
                        const double inv_tq_sib = engine->sparse_ot_fork_cfg.gamma_sib / std::max(1e-6, eff_tq);
                        const int32_t des_f = std::min<int32_t>(splan.num_sibs, num_free_fork_slots);
                        bv_sparse_fork_sup = ds41::ot_fork::build_sparse_fork_support(
                            bv_sparse_rows[jd].tok_id,
                            bv_sparse_rows[jd].logit,
                            n_cands_eff,
                            jd,
                            draft_toks[static_cast<size_t>(jd)],
                            inv_tq_sib,
                            des_f,
                            dec_slots[0].verify_seed,
                            static_cast<uint64_t>(dec_slots[0].base_pos + jd));
                        if (bv_sparse_fork_sup.valid()) {
                            for (int32_t f = 0; f < bv_sparse_fork_sup.num_sibs && cand_n < kMaxWireForkBranches; ++f) {
                                cand_branches[cand_n++] = {jd, bv_sparse_fork_sup.sib_tok[f], 1};
                            }
                        }
                    }
                } else if (c1_dink_planned) {
                    if (planned_num_forks > 0) {
                        cand_n = std::min<int32_t>(planned_num_forks, kMaxWireForkBranches);
                        for (int32_t f = 0; f < cand_n; ++f) cand_branches[f] = planned_forks[f];
                    } else if (c1_dink_plan.use_fork) {
                        cand_branches[cand_n++] = {c1_dink_plan.fork_depth, c1_dink_plan.fork_alt_tok, 1};
                    }
                } else {
                    ds41::spec_fork::SelectiveForkConfig fcfg = engine->spec_fork_cfg;
                    fcfg.max_extra_rows = 1; // 1-row fork (M = K + 2, sibling + bonus)
                    fcfg.base_step_ms = static_cast<double>(engine->step_curve.total_step_ms_for_batch(
                        total_verify_rows, 1, dec_slots[0].k_neural));
                    if (!fcfg.has_explicit_row1_ms) {
                        const double curve_d = static_cast<double>(
                            engine->step_curve.marginal_row_ms(total_verify_rows));
                        // Sibling fork shares prefix KV & ~72% of active experts -> ~0.72x marginal row cost
                        fcfg.extra_row1_ms = std::max(0.80, std::min(2.20, curve_d * 0.72));
                    }
                    fcfg.use_gumbel_posterior = fork_is_gumbel_posterior && use_gumbel_top8_step;
                    const auto fplan = ds41::spec_fork::plan_selective_fork(
                        dec_slots[0].k_neural, fork_p1, fork_p2, fork_sib_toks, fcfg);
                    if (fplan.should_fork) {
                        cand_branches[cand_n++] = {fplan.fork_depth, fplan.alt_tok, 1};
                    }
                }
                const auto& r0 = engine->reqs.at(dec_slots[0].req_id);
                // (BINV=1): Under Block/Token verify, B==1-only fork depends on co-batching &
                // `num_free_fork_slots` -> disable in BINV=1 unless opted in via `DS41_SPEC_FORK_IN_BINV=1`
                // so C1 solo == C8 concurrent == 8/8 at T=1.0! (Shared-Gumbel fork remains 100% ON!)
                if (binv_exact && dec_slots[0].use_block_verify && !engine->spec_fork_in_binv) {
                    cand_n = 0;
                }
                const bool bv_sparse_plan_ready =
                    use_bv_sparse_ot_fork_step && bv_sparse_fork_sup.valid() && (cand_n > 0);
                const bool want_stoch_w1 =
                    (!bv_sparse_plan_ready) &&
                    ds41::spec_fork::residual_verify_decides(static_cast<int>(engine->cfg.world_size),
                                                             r0.params.temperature, use_gumbel_top8_step,
                                                             dec_slots[0].use_block_verify);
                const bool need_logits_row = want_stoch_w1 || any_block_verify_exec;
                // Only shared-Gumbel trees support four branches. Sparse OT
                // has two bonus rows and the residual verifier has one.
                const int32_t verifier_cap = bv_sparse_plan_ready ? 2 :
                    (use_gumbel_top8_step && !dec_slots[0].use_block_verify && !want_stoch_w1
                        ? std::max(1, engine->c1_tree_max_forks) : 1);
                const int32_t max_exec_forks = std::min<int32_t>(
                    verifier_cap,
                    std::min<int32_t>(num_free_fork_slots,
                                      std::max<int32_t>(0, verify_limit - total_verify_rows)));
                const int32_t max_logits_forks = need_logits_row
                    ? std::max<int32_t>(0, engine->tp4_runtime.logits_buf_rows() - total_verify_rows)
                    : kMaxWireForkBranches;
                const int32_t exec_cap = std::min<int32_t>(max_exec_forks, max_logits_forks);

                const int32_t fork_m_cap = planned_fork0_is_union
                    ? ds41::c1_union::kMaxUnionM
                    : ds41::ytree_p28a::kMaxVerifyM;
                const int32_t max_row_budget = std::min<int32_t>(
                    std::max<int32_t>(0, std::min<int32_t>(fork_m_cap, verify_limit) - total_verify_rows),
                    need_logits_row
                        ? std::max<int32_t>(0, engine->tp4_runtime.logits_buf_rows() - total_verify_rows)
                        : fork_m_cap);
                const bool allow_ytree_cont_exec =
                    engine->ytree_fork_cont_cfg.enabled &&
                    use_gumbel_top8_step &&
                    !dec_slots[0].use_block_verify &&
                    !want_stoch_w1;
                const bool allow_fork0_cont_exec =
                    (planned_fork0_is_union && !dec_slots[0].use_block_verify && !want_stoch_w1) ||
                    allow_ytree_cont_exec;
                const int32_t fork0_len_cap = planned_fork0_is_union
                    ? ds41::ctrl::kMaxWireForkLen
                    : ds41::ytree_p28a::kMaxForkLen;

                WireForkCmd fc{};
                fc.src_slot = dec_slots[0].slot_id;
                fc.base_pos = dec_slots[0].base_pos;
                int32_t used_fork_rows = 0;
                for (int32_t ci = 0; ci < cand_n && fc.num_forks < exec_cap; ++ci) {
                    const int32_t fd  = cand_branches[ci].depth;
                    const int32_t alt = cand_branches[ci].alt_tok;
                    if (fd < 0 || fd >= dec_slots[0].rows() - 1 || fd >= dec_slots[0].k_neural ||
                        fd >= ds41::kv_layout::kMaxSpecK) continue;
                    if (dec_slots[0].sam_specs[fd].kind != ds41::stoch_sam::SamProposalKind::PureNeural) continue;
                    if (alt < 0 || alt == draft_toks[static_cast<size_t>(fd)]) continue;
                    bool dup = false;
                    for (int32_t g = 0; g < fc.num_forks; ++g) {
                        if (fc.j_star[g] == fd && fc.alt_tok[g] == alt) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    const int32_t rem_rows = max_row_budget - used_fork_rows;
                    if (rem_rows < 1) break;
                    int32_t flen = 1;
                    if (fc.num_forks == 0 && allow_fork0_cont_exec &&
                        cand_branches[ci].fork_len >= 2 &&
                        fd == planned_fork0_cont_depth && alt == planned_fork0_cont_alt) {
                        flen = std::min<int32_t>(
                            std::min<int32_t>(cand_branches[ci].fork_len, fork0_len_cap),
                            rem_rows);
                        int32_t valid_flen = 1;
                        for (int32_t c = 0; c < flen - 1 && c < ds41::ctrl::kMaxWireForkCont; ++c) {
                            if (planned_fork0_cont_toks[c] < 0) break;
                            ++valid_flen;
                        }
                        flen = valid_flen;
                    }
                    // A continuation can extend past the primary branch; enforce both max_tokens and max_model_len.
                    flen = std::min(flen, r0.params.max_tokens - r0.generated - fd - 1);
                    flen = std::min(flen, (max_model_len - 1) - r0.next_pos - fd);
                    if (flen <= 0) continue;
                    const int32_t fi = fc.num_forks++;
                    fc.fork_slot[fi] = (fi < fork_slot_budget.num_truly_free) ? fork_slot_budget.truly_free[fi] : -1;
                    fc.j_star[fi]    = fd;
                    fc.alt_tok[fi]   = alt;
                    fc.fork_len[fi]  = flen;
                    if (fi == 0 && flen >= 2) {
                        for (int32_t c = 0; c < ds41::ctrl::kMaxWireForkCont; ++c) {
                            fc.cont_tok[c] = (c < flen - 1) ? planned_fork0_cont_toks[c] : -1;
                        }
                    }
                    used_fork_rows += flen;
                }

                // Materialize physical fork slots only now that the tree plan committed to fc.num_forks > 0.
                // Truly free slots are used first; parked prefix donors are evicted ONLY for the exact
                // shortfall `max(0, fc.num_forks - num_truly_free)`.
                if (fc.num_forks > 0) {
                    const int32_t src_slot_id = fc.src_slot;
                    int32_t mat_slots[kMaxWireForkBranches] = {-1, -1, -1, -1};
                    const int32_t got_slots = ds41::fork_tail::materialize_fork_slots(
                        fork_slot_budget,
                        fc.num_forks,
                        mat_slots,
                        [&]() -> int32_t {
                            if (engine->parked_mgr.parked_count() == 0u) return -1;
                            const int32_t victim = engine->parked_mgr.select_lru_evict_slot_if(
                                [&](int32_t s) { return s != src_slot_id && !is_active_req_slot(s); });
                            return (victim >= 0 && victim != src_slot_id) ? victim : -1;
                        },
                        [&](int32_t victim, bool more_follow) -> bool {
                            const bool batch_more = more_follow && engine->parked_mgr.parked_count() > 1u;
                            if (!evict_parked_slot_lockstep_locked(engine, victim, batch_more)) {
                                if (engine->kv_vmm_enabled || kv_vmm_is_faulted(engine)) {
                                    latch_kv_vmm_fatal_locked(engine, "fork slot eviction failed");
                                }
                                return false;
                            }
                            return true;
                        },
                        &fork_evict_fatal);
                    if (fork_evict_fatal || engine->fatal_faulted || engine->terminal_fault ||
                        kv_vmm_is_faulted(engine)) {
                        return DS41_ERR_INTERNAL;
                    }
                    fc.num_forks = got_slots;
                    for (int32_t fi = 0; fi < fc.num_forks; ++fi) {
                        fc.fork_slot[fi] = mat_slots[fi];
                    }
                }

                if (fc.num_forks > 0) {
                    // Zero-copy COW F <= 4 (`L_fork0 in 1..3`) prepare_fork_slots inline in broadcast_forward!
                    // The runtime's fork precheck covers only the private tails.
                    // Leave room for the primary verify and any winning continuation
                    // before allocating even one page or broadcasting the fork.
                    const auto& pool = engine->tp4_runtime.kv_pool();
                    int main_end = fc.base_pos + total_verify_rows;
                    int private_pages = 0;
                    for (int f = 0; f < fc.num_forks; ++f) {
                        const int end = fc.base_pos + fc.j_star[f] + 1 + fc.fork_len[f];
                        main_end = std::max(main_end, end);
                        private_pages += ds41::kv_private_fork_pages(pool, fc.src_slot, fc.base_pos, end);
                    }
                    const int growth = ds41::kv_growth_pages(pool, fc.src_slot, main_end);
                    const bool fork_pages_ok = (growth + private_pages >= 0) &&
                        (decode_vmm_prefill_reserved + growth + private_pages <= pool.free_mapped_pages());
                    if (fork_pages_ok &&
                        exec_prepare_fork_locked(engine, fc, solo_prep)) {
                        engine->step_committed_mutation = true;
                        pending_prepare_fork_cmd = fc;
                        fork_active_count = fc.num_forks;
                        int32_t row_cursor = total_verify_rows;
                        for (int32_t fi = 0; fi < fc.num_forks; ++fi) {
                            fork_slots[fi]          = fc.fork_slot[fi];
                            fork_depths[fi]         = fc.j_star[fi];
                            fork_alt_toks[fi]       = fc.alt_tok[fi];
                            fork_lens[fi]           = fc.fork_len[fi];
                            fork_sib_batch_rows[fi] = row_cursor;
                            row_cursor             += fc.fork_len[fi];
                            if (engine->w4_prune_stats) {
                                ++engine->w4_exec_forks;
                                const int32_t fd = fc.j_star[fi];
                                const int32_t alt = fc.alt_tok[fi];
                                if (fd >= 0 && fd < ds41::gumbel_top8::kWprV2MaxEntries) {
                                    const auto out = static_cast<ds41::p23b::WprV2Outcome>(wpr_step_prov.outcome[fd]);
                                    if ((out == ds41::p23b::WprV2Outcome::kPromoteFork2 && alt == fork_sib_toks[fd]) ||
                                        (out == ds41::p23b::WprV2Outcome::kPromoteFork3 && alt == fork_sib2_toks[fd])) {
                                        fork_is_wpr_promo[fi] = true;
                                        ++engine->w4_exec_promo_forks;
                                    }
                                }
                            }
                        }
                        for (int32_t c = 0; c < ds41::ctrl::kMaxWireForkCont; ++c) {
                            fork_cont_toks[c] = fc.cont_tok[c];
                        }
                        fork0_is_union_copy = planned_fork0_is_union && (fc.num_forks > 0) &&
                            (fc.j_star[0] == planned_fork0_cont_depth) &&
                            (fc.alt_tok[0] == planned_fork0_cont_alt);
                        fork0_union_extended_alt0 = fork0_is_union_copy && planned_fork0_union_extended_alt0;
                        if (bv_sparse_plan_ready) {
                            bv_sparse_fork_sup.num_sibs = std::min<int32_t>(bv_sparse_fork_sup.num_sibs, fc.num_forks);
                            bv_sparse_fork_active = (bv_sparse_fork_sup.num_sibs > 0);
                        }
                        fork_stochastic_w1  = want_stoch_w1;
                        fork_total_rows     = row_cursor - total_verify_rows;
                        total_verify_rows   = row_cursor;
                    } else if (kv_vmm_is_faulted(engine)) {
                        return DS41_ERR_INTERNAL;
                    }
                }
            }
            const bool fork_active_this_step = (fork_active_count > 0);

            // 3b + 3c. Build Batched Target Verification Pass + Fused Inline Snapshot Spec!
            // Eliminates 1 serial control TCP broadcast to Ranks 1..3 and starts ALL 4 ranks' Engram L1
            // NVMe prefetch BEFORE `snapshot_slot_for_spec` (-0.25 ms/step)!
            auto& v_slots     = dsc.v_slots;
            auto& v_tokens    = dsc.v_tokens;
            auto& v_positions = dsc.v_positions;
            auto& v_sps       = dsc.v_sps;
            v_slots.clear();
            v_tokens.clear();
            v_positions.clear();
            v_sps.clear();

            for (const auto& sds : dec_slots) {
                const auto& r = engine->reqs.at(sds.req_id);
                const uint64_t eff_seed = sds.use_block_verify ? sds.verify_seed : r.params.seed;
                const ds41::SampleParams sp = row_params(engine, r, eff_seed);
                v_slots.push_back(sds.slot_id);
                v_tokens.push_back(r.last_token);
                v_positions.push_back(sds.base_pos);
                v_sps.push_back(sp);
                for (int j = 0; j < sds.rows() - 1; ++j) {
                    const int32_t d_tok = sds.draft_token_at(j, draft_toks, max_k_neural);
                    v_slots.push_back(sds.slot_id);
                    v_tokens.push_back(d_tok);
                    v_positions.push_back(sds.base_pos + 1 + j);
                    v_sps.push_back(sp);
                }
            }
            if (fork_active_this_step) {
                const auto& sds0 = dec_slots[0];
                const auto& r0 = engine->reqs.at(sds0.req_id);
                const uint64_t eff_seed = sds0.use_block_verify ? sds0.verify_seed : r0.params.seed;
                const ds41::SampleParams sp = row_params(engine, r0, eff_seed);
                for (int32_t fi = 0; fi < fork_active_count; ++fi) {
                    const int32_t flen = (fi == 0 && fork_lens[0] >= 1) ? fork_lens[0] : 1;
                    for (int32_t fj = 0; fj < flen; ++fj) {
                        const int32_t ftok = (fj == 0) ? fork_alt_toks[fi] : fork_cont_toks[fj - 1];
                        v_slots.push_back(fork_slots[fi]);
                        v_tokens.push_back(ftok);
                        v_positions.push_back(sds0.base_pos + fork_depths[fi] + 1 + fj);
                        v_sps.push_back(sp);
                    }
                }
            }

            // Here all rows of the step stand together, whatever drafted them, and no other rank has seen them. A token that does
            // not exist would stop the engine in the pass. Its request ends with the next step and shows nothing of this one.
            // Until then token 0 takes the place, also where the check of the drafts reads it, so the shape of the step stays.
            if (!ds41::numeric_guard::all_in_vocab(v_tokens.data(), total_verify_rows, ds41::kVocabSize)) {
                const auto outside = [](int32_t tok) { return tok < 0 || tok >= ds41::kVocabSize; };
                const auto quarantine = [&](const SpecDecodeSlot& sds, int32_t& tok, const char* what, int j) {
                    engine->reqs.at(sds.req_id).fault = ds41::numeric_guard::Fault::kUncertified;
                    std::fprintf(stderr, "[ds41_engine] numerical fault rank=0 req=%llu slot=%d pos=%d: %s %d is token %d, outside the vocabulary: request quarantined\n",
                                 static_cast<unsigned long long>(sds.req_id), sds.slot_id, sds.base_pos, what, j, tok);
                    tok = 0;
                };
                for (auto& sds : dec_slots) {
                    int32_t* const rows = v_tokens.data() + sds.batch_offset;
                    if (outside(rows[0])) quarantine(sds, rows[0], "row", 0);
                    for (int j = 0; j < sds.rows() - 1; ++j) {
                        if (!outside(rows[j + 1])) continue;
                        quarantine(sds, rows[j + 1], "draft", j);
                        sds.draft_slot_at(j, draft_toks, max_k_neural) = 0;
                        // A copy may be longer than the drafter's own drafts. Only these have an entry here.
                        if (j < ds41::runtime::kMaxSpecK && outside(sds.sam_specs[j].sam_tok)) sds.sam_specs[j] = {};
                    }
                }
                for (int32_t fi = 0; fi < fork_active_count; ++fi) { // forks belong to the only chat of the step
                    const int32_t flen = (fi == 0 && fork_lens[0] >= 1) ? fork_lens[0] : 1;
                    for (int32_t fj = 0; fj < flen; ++fj) {
                        int32_t& tok = v_tokens[static_cast<size_t>(fork_sib_batch_rows[fi] + fj)];
                        if (!outside(tok)) continue;
                        quarantine(dec_slots[0], tok, "fork", fi);
                        (fj == 0 ? fork_alt_toks[fi] : fork_cont_toks[fj - 1]) = 0;
                        (fj == 0 ? pending_prepare_fork_cmd.alt_tok[fi] : pending_prepare_fork_cmd.cont_tok[fj - 1]) = 0;
                    }
                }
            }

            // Signal Rank-0 draft prefetch to stop immediately (non-blocking!),
            // send ONE fused `CmdForward` (+ inline `snapshot_spec`) FIRST so Ranks 1..3 stop their draft
            // prefetch and start L1 batch prefetch in lockstep (eliminating the +0.66-0.88 ms Rank-0 skew!),
            // and IMMEDIATELY launch Rank-0's `start_prefetch_for_batch()`!
            record_slot_history_locked(engine, v_slots.data(), v_tokens.data(), v_positions.data(), total_verify_rows);
            engine->engram_store.signal_stop_draft_prefetch();

            // Opt-in Rank-0 snapshot of DSpark x_norm before target forward overwrites d_x_norm_!
            std::vector<uint16_t> trace_dspark_x_norm;
            if (engine->trace_dump_enabled && !neural_slot_ids.empty() && max_k_neural > 0) {
                const int blk_cap = engine->tp4_runtime.last_dspark_x_stride();
                (void)engine->tp4_runtime.capture_last_dspark_x_norm(
                    static_cast<int>(neural_slot_ids.size()) * blk_cap, trace_dspark_x_norm);
            }

            const bool keep_logits_eff = any_block_verify_exec || fork_stochastic_w1 || engine->trace_dump_enabled;
            const bool all_block_verify_exec =
                (any_block_verify_exec && (num_bv_active == static_cast<int>(dec_slots.size()))) ||
                fork_stochastic_w1;
            // Kill batch-wide `disable_pb_cert_step` regression!
            // PB-Cert-BV now supports SAM (Mixture & PointMass) AND Fork sibling rows natively per-slot!
            // Only disable when W==1 host FP64 fork needs full host logits OR verify mode != Block.
            const bool disable_pb_cert_step =
                keep_logits_eff &&
                (fork_stochastic_w1 || engine->trace_dump_enabled ||
                 step_verify_mode != ds41::bverify::SpecVerifyMode::Block);
            const int B_snap = static_cast<int>(snap_slot_ids.size());
            // DS41_TP2_COLD_SHIELD: let the GPU end this pass early once a draft row costs more cold experts than its
            // chance is worth. Greedy and shared-Gumbel verification only (see ds41_tp2_cold_shield.hpp).
            ds41::cold_shield::Rows shield{};
            if (engine->tp4_runtime.cold_shield_enabled() && dec_slots.size() == 1u && !keep_logits_eff &&
                !dec_slots[0].use_block_verify && !dec_slots[0].used_copy_draft &&
                dec_slots[0].neural_idx >= 0) {
                const size_t off = static_cast<size_t>(dec_slots[0].neural_idx) * static_cast<size_t>(max_k_neural);
                if (off + static_cast<size_t>(dec_slots[0].k_neural) <= draft_confs.size()) {
                    shield = ds41::cold_shield::arm(dec_slots[0].rows(), draft_confs.data() + off, dec_slots[0].k_neural);
                }
            }
            produced.reserve(produced.size() + static_cast<size_t>(total_verify_rows) + dec_slots.size());
            finished_ids.reserve(finished_ids.size() + dec_slots.size());
            const bool lone_decode = engine->tp4_runtime.tp2_lone_decode();
            if (engine->cluster.is_active()) {
                auto tb = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const uint32_t fwd_extra_flags =
                    (keep_logits_eff ? 8u : 0u) |
                    (all_block_verify_exec ? 16u : 0u) |
                    (disable_pb_cert_step ? kFwdFlagDisablePbCert : 0u) |
                    (lone_decode ? kFwdFlagLoneRequest : 0u) |
                    decode_glp_fwd_flag;
                if (!engine->cluster.broadcast_forward(
                        v_slots.data(), v_tokens.data(), v_positions.data(), v_sps.data(),
                        total_verify_rows, fwd_extra_flags, 0u,
                        (B_snap > 0) ? snap_slot_ids.data() : nullptr,
                        (B_snap > 0) ? snap_ks.data() : nullptr,
                        B_snap,
                        fork_active_this_step ? &pending_prepare_fork_cmd : nullptr,
                        nullptr, nullptr, 0u, nullptr, nullptr, nullptr, shield.armed() ? &shield : nullptr)) {
                    return DS41_ERR_INTERNAL;
                }
                if (dp) dp->ctrl_bcast_ms += StepProfileStats::ms_since(tb);
            }
            const bool step_wide_decode = (total_verify_rows > ds41::kMaxVerifyRows) &&
                (engine->max_active_reqs > static_cast<uint32_t>(ds41::kMaxActiveRequests));
            engine->engram_store.start_prefetch_for_batch(
                v_slots.data(), v_tokens.data(), v_positions.data(), total_verify_rows,
                /*pingpong_ab_split=*/false, /*ma_tokens=*/0, /*only_li=*/-1,
                /*force_replicated=*/step_wide_decode);
            ExternalEngramStore::PrefetchScopeGuard pf_guard{&engine->engram_store};
            if (engine->cluster.is_active()) pf_guard.enable_nonblocking_abort();
            engine->step_committed_mutation = true;
            if (B_snap > 0) {
                auto tsnap = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (step_staged_swa) {
                    if (!engine->tp4_runtime.kv_pool().begin_staged_spec_pass(
                            v_slots.data(), v_positions.data(), total_verify_rows,
                            snap_slot_ids.data(), snap_ks.data(), B_snap, engine->tp4_runtime.stream())) {
                        std::fprintf(stderr, "[ds41_engine] rank=0 staged spec snapshot failed: tearing down mesh\n");
                        if (engine->cluster.is_active()) {
                            engine->cluster.mark_poisoned();
                            abort_cluster_fatal_locked(engine);
                        } else {
                            engine->engram_store.finish_batch(false);
                            pf_guard.release_outer_owner();
                        }
                        return DS41_ERR_INTERNAL;
                    }
                } else {
                    if (solo_prep) ++engine->kv_solo_preps;
                    if (solo_prep || (engine->tp4_runtime.kv_batch_snapshot_enabled() && B_snap > 1)) {
                        if (!engine->tp4_runtime.kv_pool().snapshot_slots_for_spec_batch(
                                snap_slot_ids.data(), snap_ks.data(), B_snap, engine->tp4_runtime.stream())) {
                            std::fprintf(stderr, "[ds41_engine] rank=0 batch spec snapshot failed: tearing down mesh\n");
                            if (engine->cluster.is_active()) {
                                engine->cluster.mark_poisoned();
                                abort_cluster_fatal_locked(engine);
                            } else {
                                engine->engram_store.finish_batch(false);
                                pf_guard.release_outer_owner();
                            }
                            return DS41_ERR_INTERNAL;
                        }
                    } else {
                        for (int b = 0; b < B_snap; ++b) {
                            if (!engine->tp4_runtime.kv_pool().snapshot_slot_for_spec(
                                    snap_slot_ids[static_cast<size_t>(b)],
                                    snap_ks[static_cast<size_t>(b)],
                                    engine->tp4_runtime.stream())) {
                                std::fprintf(stderr, "[ds41_engine] rank=0 spec snapshot failed: tearing down mesh\n");
                                if (engine->cluster.is_active()) {
                                    engine->cluster.mark_poisoned();
                                    abort_cluster_fatal_locked(engine);
                                } else {
                                    engine->engram_store.finish_batch(false);
                                    pf_guard.release_outer_owner();
                                }
                                return DS41_ERR_INTERNAL;
                            }
                        }
                    }
                }
                if (dp) dp->spec_snapshot_ms += StepProfileStats::ms_since(tsnap);
            }

            ds41::runtime::ForwardOutput fout{};
            fout.keep_full_logits = keep_logits_eff;
            fout.skip_target_sample = all_block_verify_exec;
            fout.disable_pb_cert = disable_pb_cert_step;
            fout.lone_request = lone_decode;
            fout.wide_decode = step_wide_decode;
            fout.cold_shield = shield;
            // forward_tokens invalidates the draft posterior and may queue the next draft.
            if (use_spec_dspark && !use_spec_eagle3 && use_gumbel_top8_step) {
                for (auto& sds : dec_slots) {
                    if (sds.used_copy_draft || sds.neural_idx < 0 || sds.k_neural <= 0) continue;
                    bool is_pi = false;
                    sds.oco_pi1_valid = engine->tp4_runtime.get_last_draft_top16_pi1(
                        sds.neural_idx, sds.k_neural, sds.oco_pi1, &is_pi) && is_pi;
                }
            }
            std::string ferr;
            if (trace_step) trace.fwd0 = std::chrono::steady_clock::now();
            if (trace_batch) trace_b.fwd0 = std::chrono::steady_clock::now();
            auto tf = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            bool spec_fwd_ok = false;
            {
                Tp2DecodeActiveScopeGuard tp2_dec_guard(engine, /*is_decode=*/true);
                spec_fwd_ok = engine->tp4_runtime.forward_tokens(
                        v_slots.data(), v_tokens.data(), v_positions.data(), total_verify_rows,
                        v_sps.data(), &fout, nullptr, nullptr, &ferr);
            }
            const bool spec_tp2_ok = nvme_offload_fault_vote_locked(engine, spec_fwd_ok, /*advance_step_counter=*/true, /*decode_step=*/true);
            if (!spec_tp2_ok || !spec_fwd_ok) {
                if (!spec_fwd_ok) {
                    std::fprintf(stderr, "[ds41_engine] rank=0 spec verify forward_tokens failed: %s\n", ferr.c_str());
                }
                produced.clear();
                return DS41_ERR_INTERNAL;
            }
            pf_guard.abort_nonblocking = false;
            if (!engine->tp4_runtime.agree_cold_shield(fout.cold_shield)) {
                produced.clear();
                return DS41_ERR_INTERNAL;
            }
            engine->cluster.note_collective_sync();
            // Rows of the stream from here on hold garbage: no sample of theirs may be used, and their KV is rolled back.
            const int32_t live_rows = shield.armed() ? fout.cold_shield.live : std::numeric_limits<int32_t>::max();
            if (shield.armed()) {
                engine->cold_shield_stats.add(fout.cold_shield);
                if ((engine->cold_shield_stats.passes & 1023u) == 0u) engine->log_cold_shield_stats();
            }
            if (dp) dp->target_forward_ms += StepProfileStats::ms_since(tf);
            if (trace_step) trace.fwd1 = std::chrono::steady_clock::now();
            if (trace_batch) trace_b.fwd1 = std::chrono::steady_clock::now();
            if (!fout.skip_target_sample && static_cast<int>(fout.sampled.size()) < total_verify_rows) {
                return DS41_ERR_INTERNAL;
            }

            // 3c.5 Exact Block Verification OR W=1 Stochastic Selective Fork Verification!
            std::vector<ds41::runtime::Ds41Tp4Runtime::BlockVerifySlotReq> bv_reqs;
            std::vector<ds41::runtime::Ds41Tp4Runtime::BlockVerifySlotOut> bv_outs;
            ds41::spec_fork::SelectiveForkVerifyResult fork_vr{};
            bool used_fork_exact_fp64 = false;
            bool fork_rows_finite = true;
            if (fork_active_this_step && fork_stochastic_w1) {
                std::vector<float> h_t_logits, h_d_logits;
                int32_t V_full = 0;
                std::string fcopy_err;
                if (!engine->tp4_runtime.copy_fork_logits_to_host_w1(
                        dec_slots[0].k_slot, 1, h_t_logits, h_d_logits, V_full, &fcopy_err)) {
                    std::fprintf(stderr, "[ds41_engine] rank=0 copy_fork_logits_to_host_w1 failed: %s\n", fcopy_err.c_str());
                    return DS41_ERR_INTERNAL;
                }
                const auto& sds0 = dec_slots[0];
                const auto& r0 = engine->reqs.at(sds0.req_id);
                ds41::spec_fork::SelectiveForkVerifyInput fin{};
                fin.primary_target_logits = h_t_logits.data();
                fin.primary_draft_logits  = h_d_logits.data();
                fin.primary_draft_tokens  = draft_toks.data();
                fin.K                     = sds0.k_slot;
                fin.V                     = V_full;
                fin.fork_depth            = fork_depths[0];
                fin.extra_rows            = 1;
                fin.alt_tok               = fork_alt_toks[0];
                fin.sibling_target_logits = h_t_logits.data() + static_cast<size_t>(fork_sib_batch_rows[0]) * V_full;
                fin.temperature           = static_cast<double>(r0.params.temperature);
                fin.gcouple               = engine->spec_gcouple;
                fin.step_seed             = sds0.use_block_verify ? sds0.verify_seed : r0.params.seed;
                fin.base_pos              = static_cast<uint64_t>(sds0.base_pos);
                fin.primary_mode          = (step_verify_mode == ds41::bverify::SpecVerifyMode::Block)
                    ? ds41::spec_fork::ForkPrimaryMode::Block
                    : ds41::spec_fork::ForkPrimaryMode::Token;
                fork_vr = ds41::spec_fork::verify_selective_fork_exact_fp64(fin);
                used_fork_exact_fp64 = true;
                {
                    // Effective termination boundary (EOS / max_tokens) so an unused post-EOS bonus or
                    // sibling row cannot falsely quarantine an otherwise completed sequence.
                    int eff_emit_n = 0;
                    for (int j = 0; j < fork_vr.num_emitted; ++j) {
                        ++eff_emit_n;
                        const bool hit_eos = !r0.ignore_eos && (fork_vr.emitted_tokens[j] == ds41::kEosTokenId);
                        if (hit_eos || r0.generated + eff_emit_n >= r0.params.max_tokens) {
                            break;
                        }
                    }
                    const bool prim_bonus_used =
                        (fork_vr.accepted_primary >= sds0.k_slot) && (eff_emit_n > sds0.k_slot);
                    const bool sib_used =
                        fork_vr.took_sibling && (eff_emit_n > fork_vr.accepted_primary + 1);
                    const int max_prim_row = (step_verify_mode == ds41::bverify::SpecVerifyMode::Block)
                        ? (prim_bonus_used ? sds0.k_slot : std::max<int>(0, sds0.k_slot - 1))
                        : std::min<int>(sds0.k_slot, std::min<int>(fork_vr.accepted_primary, std::max<int>(0, eff_emit_n - 1)));
                    const int max_draft_row = (step_verify_mode == ds41::bverify::SpecVerifyMode::Block)
                        ? (sds0.k_slot - 1)
                        : std::min<int>(sds0.k_slot - 1, std::min<int>(fork_vr.accepted_primary, std::max<int>(0, eff_emit_n - 1)));
                    // Mirror verify_selective_fork_exact_fp64 temperature & gcouple normalization verbatim.
                    const double gc_chk = (!ds41::bverify::bv_isfinite(fin.gcouple) || fin.gcouple <= 0.0)
                        ? 1.0 : ((fin.gcouple > 1.0) ? 1.0 : fin.gcouple);
                    const double inv_tp_chk = (std::isfinite(fin.temperature) && fin.temperature > 0.0)
                        ? (1.0 / fin.temperature) : 0.0;
                    const double inv_tq_chk = (std::isfinite(fin.temperature) && fin.temperature > 0.0)
                        ? (1.0 / (fin.temperature * gc_chk)) : 0.0;
                    auto row_finite = [&](int row) -> bool {
                        if (row < 0) return true;
                        if (V_full <= 0 || !(inv_tp_chk > 0.0) || !std::isfinite(inv_tp_chk)) return false;
                        if (engine->tp4_runtime.last_row_faulted(row)) return false;
                        const size_t start = static_cast<size_t>(row) * static_cast<size_t>(V_full);
                        const size_t end   = start + static_cast<size_t>(V_full);
                        if (end > h_t_logits.size()) return false;
                        return std::all_of(
                            h_t_logits.begin() + static_cast<std::ptrdiff_t>(start),
                            h_t_logits.begin() + static_cast<std::ptrdiff_t>(end),
                            [&](float v) { return std::isfinite(v) && std::isfinite(static_cast<double>(v) * inv_tp_chk); });
                    };
                    auto draft_row_finite = [&](int j) -> bool {
                        if (j < 0 || V_full <= 0 || !(inv_tq_chk > 0.0) || !std::isfinite(inv_tq_chk)) return false;
                        const size_t start = static_cast<size_t>(j) * static_cast<size_t>(V_full);
                        const size_t end   = start + static_cast<size_t>(V_full);
                        if (end > h_d_logits.size()) return false;
                        const int32_t dj = fin.primary_draft_tokens[j];
                        if (dj < 0 || dj >= V_full) return false;
                        if (!std::all_of(
                                h_d_logits.begin() + static_cast<std::ptrdiff_t>(start),
                                h_d_logits.begin() + static_cast<std::ptrdiff_t>(end),
                                [&](float v) { return std::isfinite(v) && std::isfinite(static_cast<double>(v) * inv_tq_chk); })) {
                            return false;
                        }
                        const double lzq = ds41::spec_fork::sf_logsumexp_f64(
                            h_d_logits.data() + start, V_full, inv_tq_chk);
                        return std::isfinite(lzq) &&
                               std::isfinite(static_cast<double>(h_d_logits[start + static_cast<size_t>(dj)]) * inv_tq_chk - lzq);
                    };
                    bool prim_finite = true;
                    for (int rr = 0; rr <= max_prim_row && prim_finite; ++rr) {
                        prim_finite = row_finite(sds0.batch_offset + rr);
                    }
                    bool draft_finite = true;
                    for (int j = 0; j <= max_draft_row && draft_finite; ++j) {
                        draft_finite = draft_row_finite(j);
                    }
                    const bool sib_finite = !sib_used || row_finite(fork_sib_batch_rows[0]);
                    fork_rows_finite = prim_finite && draft_finite && sib_finite;
                }
                if (dp) {
                    dp->pb_fallback_rows += static_cast<uint64_t>(total_verify_rows);
                    dp->pb_skip_reason    = static_cast<uint32_t>(ds41::pb_cert::PbCertSkipReason::W1ForkHost);
                }
            } else if (any_block_verify_exec) {
                bv_reqs.reserve(static_cast<size_t>(num_bv_active));
                for (auto& sds : dec_slots) {
                    if (!sds.use_block_verify || sds.k_slot <= 0) continue;
                    const auto& r = engine->reqs.at(sds.req_id);
                    ds41::runtime::Ds41Tp4Runtime::BlockVerifySlotReq req{};
                    // Per-request HfdThinkGuard gates HFD-1214 BlockVerify distillation update cleanly;
                    // `kv_slot_id` always retains the physical slot ID for KV fault attribution!
                    req.slot_id = r.spec_state.hfd_guard.allow_hfd_this_step() ? sds.slot_id : -1;
                    req.kv_slot_id = sds.slot_id;
                    req.draft_row_offset = (sds.neural_idx >= 0) ? (sds.neural_idx * max_k_neural) : -1;
                    req.verify_row_offset = sds.batch_offset;
                    req.k_slot = sds.k_slot;
                    req.seed = sds.verify_seed;
                    req.base_pos = static_cast<uint64_t>(sds.base_pos);
                    req.ignore_eos = r.ignore_eos ? 1u : 0u;
                    set_block_verify_slot_temps(req, r.params.temperature, engine->spec_gcouple);
                    if (sds.k_slot > ds41::runtime::kMaxSpecK) { // the arrays below end there
                        std::fprintf(stderr, "[ds41_engine] rank=0 block verification: %d drafts are too many\n", sds.k_slot);
                        return DS41_ERR_INTERNAL;
                    }
                    for (int j = 0; j < sds.k_slot; ++j) {
                        req.draft_tokens[j] = sds.draft_token_at(j, draft_toks, max_k_neural);
                        req.sam_kind[j]     = static_cast<uint8_t>(sds.sam_specs[j].kind);
                        req.sam_tok[j]      = sds.sam_specs[j].sam_tok;
                        req.sam_alpha[j]    = sds.sam_specs[j].alpha;
                    }
                    if (fork_active_this_step && !fork_stochastic_w1 &&
                        &sds == &dec_slots[0] && fork_sib_batch_rows[0] >= 0 &&
                        fork_depths[0] >= 0 && fork_depths[0] < sds.k_slot && fork_alt_toks[0] >= 0) {
                        req.fork_sib_row   = fork_sib_batch_rows[0];
                        req.fork_sib_row2  = (fork_active_count >= 2) ? fork_sib_batch_rows[1] : -1;
                        req.fork_sib_slot  = fork_slots[0];
                        req.fork_sib_slot2 = (fork_active_count >= 2) ? fork_slots[1] : -1;
                        req.fork_depth     = fork_depths[0];
                        req.fork_alt_tok   = fork_alt_toks[0];
                    }
                    sds.bv_idx = static_cast<int32_t>(bv_reqs.size());
                    bv_reqs.push_back(req);
                }
                if (!bv_reqs.empty()) {
                    bv_outs.resize(bv_reqs.size());
                    const ds41::ot_fork::SparseForkSupport* sf_ptr =
                        (bv_sparse_fork_active && bv_reqs.size() == 1u) ? &bv_sparse_fork_sup : nullptr;
                    if (engine->cluster.is_active()) {
                        auto tb = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (!engine->cluster.broadcast_block_verify(
                                step_verify_mode, bv_reqs.data(), static_cast<int>(bv_reqs.size()), sf_ptr)) {
                            return DS41_ERR_INTERNAL;
                        }
                        if (dp) dp->ctrl_bcast_ms += StepProfileStats::ms_since(tb);
                    }
                    std::string bverr;
                    if (!engine->tp4_runtime.verify_dspark_block_distributed(
                            step_verify_mode, bv_reqs.data(), static_cast<int>(bv_reqs.size()),
                            bv_outs.data(), &bverr, sf_ptr)) {
                        std::fprintf(stderr, "[ds41_engine] rank=0 verify_dspark_block_distributed failed: %s\n",
                                     bverr.c_str());
                        return DS41_ERR_INTERNAL;
                    }
                    engine->cluster.note_collective_sync();
                    if (dp) {
                        const auto& pbt = engine->tp4_runtime.last_pb_cert_telemetry();
                        dp->pb_cert_rows     += pbt.pb_cert_rows;
                        dp->pb_fallback_rows += pbt.pb_fallback_rows;
                        if (pbt.pb_skip_reason != 0u || dp->pb_skip_reason == 0u) {
                            dp->pb_skip_reason = pbt.pb_skip_reason;
                        }
                    }
                }
            }

            if (any_checked_verify || engine->redraw_test) {
                clear_checked_paths(engine);
                for (const auto& sds : dec_slots) {
                    const auto& r = engine->reqs.at(sds.req_id);
                    // The pass already holds every draft with a row of its own, right behind the root.
                    const int32_t* first_draft = v_tokens.data() + sds.batch_offset + 1;
                    add_checked_path(engine, sds.req_id, r, sds.use_block_verify ? sds.verify_seed : r.params.seed, sds.batch_offset, sds.base_pos,
                                     all_block_verify_exec ? nullptr : fout.sampled.data() + sds.batch_offset, // no token per row then
                                     std::min({sds.rows(), live_rows, r.params.max_tokens - r.generated}), first_draft);
                }
                // The last rows of the pass belong to the forks, and the cold shield keeps them.
                // Stage 1 checks primary chains (and tests all unfiltered fork draws under DS41_REDRAW_TEST);
                // Stage 2 below settles only the winning fork branch for filtered non-grammar requests.
                for (size_t b = static_cast<size_t>(total_verify_rows - fork_total_rows);
                     engine->redraw_test && b < (all_block_verify_exec ? v_slots.size() : std::min(v_slots.size(), fout.sampled.size())); ++b) {
                    dsc.test_rows.push_back({v_sps[b].seed, static_cast<int32_t>(b), v_slots[b], v_positions[b], v_sps[b].temperature});
                    dsc.test_want.push_back(all_block_verify_exec ? nullptr : &fout.sampled[b]);
                }
                if (!check_tokens_locked(engine)) return DS41_ERR_INTERNAL;
                trace.redraw = trace_b.redraw = last_redraw(engine);
                if (fork_active_this_step && !all_block_verify_exec && !used_fork_exact_fp64 && dec_slots.size() == 1u) {
                    const auto& sds0 = dec_slots[0];
                    const auto& r0 = engine->reqs.at(sds0.req_id);
                    const uint64_t eff_seed = sds0.use_block_verify ? sds0.verify_seed : r0.params.seed;
                    bool fork_checked = false;
                    if (!check_winning_fork_locked(
                            engine, sds0.req_id, sds0.base_pos, sds0.batch_offset, sds0.k_slot,
                            std::min(sds0.rows(), live_rows), eff_seed, v_tokens.data(), v_tokens.size(),
                            fork_active_count, fork_slots, fork_depths, fork_alt_toks,
                            fork_lens, fork_sib_batch_rows,
                            fout.sampled.data(), fout.sampled.size(), &fork_checked)) {
                        return DS41_ERR_INTERNAL;
                    }
                    if (fork_checked) {
                        const auto r2 = last_redraw(engine);
                        trace.redraw.rows       += r2.rows;
                        trace.redraw.ms         += r2.ms;
                        trace.redraw.filter_ms  += r2.filter_ms;
                        trace.redraw.short_rows += r2.short_rows;
                        trace.redraw.pass_rows  += r2.pass_rows;
                        trace_b.redraw = trace.redraw;
                    }
                }
            }

            // 3d. Exact Lossless Prefix Verification + Fork Sibling Commit + Metrics + Lockstep KV Rollback
            const auto t_post0 = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            auto& trunc_items = dsc.trunc_items;
            trunc_items.clear();
            bool step_had_finish = false;
            uint64_t step_emitted_total = 0u;
            uint32_t tp2_step_prop_sum = 0u;
            uint32_t tp2_step_acc_sum = 0u;
            uint32_t tp2_step_spec_reqs = 0u;
            uint32_t tp2_step_reject_reqs = 0u;
            bool fork_took_sibling_this_step = false;
            int32_t fork_winner_idx_this_step = -1;
            int32_t fork_win_kv_len_this_step = 0;
            const double est_step_ms_narrow = static_cast<double>(engine->step_curve.total_step_ms_for_batch(
                total_verify_rows, static_cast<int>(dec_slots.size()), std::max(1, max_k_neural)));

            // Match the C1 planner's request-local KV floor and charge each
            // fork root once, even when the branch spans multiple rows.
            double fork_step_ms = 0.0;
            if (binv_exact && fork_active_this_step) {
                const auto& primary = dec_slots[0];
                const auto& cost = prose_step ? policy.cost : engine->reqs.at(primary.req_id).spec_state.static_cost;
                const auto prices = cost.renewal_cost_us(primary.base_pos,
                    engine->ytree_fork_cont_cfg.effective_cont_row_ms(static_cast<float>(cost.fork_row_ms)));
                fork_step_ms = prices.step_us(primary.rows() - 1, fork_active_count,
                                              fork_total_rows - fork_active_count) / 1000.0;
            }

            for (size_t s_i = 0; s_i < dec_slots.size(); ++s_i) {
                const auto& sds = dec_slots[s_i];
                auto& r = engine->reqs.at(sds.req_id);
                const bool is_fork_slot0 = (fork_active_this_step && s_i == 0u);
                auto narrow_step_ms = [&]() -> double {
                    if (!binv_exact) return est_step_ms_narrow;
                    if (is_fork_slot0) return fork_step_ms;
                    const auto& cost = prose_step ? policy.cost : r.spec_state.static_cost;
                    return cost.step_ms(sds.rows(), 0, sds.base_pos);
                };

                // Snapshot committed prefix tail BEFORE appending newly verified tokens (for SpecMemory!)
                int32_t sm_pre_tail[ds41::spec_mem::kMaxOrder]{};
                size_t sm_pre_tail_len = 0u;
                if (engine->spec_mem_enabled) {
                    if (sds.slot_id >= 0 && static_cast<size_t>(sds.slot_id) < engine->slot_history.size()) {
                        const auto& sh = engine->slot_history[static_cast<size_t>(sds.slot_id)];
                        const size_t valid_len = std::min<size_t>(sh.size(), static_cast<size_t>(std::max(0, sds.base_pos)));
                        const size_t take = std::min<size_t>(valid_len, static_cast<size_t>(ds41::spec_mem::kMaxOrder - 1));
                        for (size_t ti = 0u; ti < take; ++ti) {
                            sm_pre_tail[sm_pre_tail_len++] = sh[valid_len - take + ti];
                        }
                    }
                    sm_pre_tail[sm_pre_tail_len++] = r.last_token;
                }

                const bool used_bv = (!used_fork_exact_fp64 && sds.bv_idx >= 0 &&
                                      static_cast<size_t>(sds.bv_idx) < bv_outs.size());
                int32_t step_emit_toks[std::max(ds41::spec_fork::kMaxEmittedTokens, ds41::staged_swa::kMaxCopyKLong + 1)]{};
                int step_emit_n = 0;
                int accepted_primary = 0;
                bool took_sibling = false;
                int32_t hit_fork_idx = -1;
                // Drafts that a live row has checked. Acceptance statistics learn from these only: a row that the
                // cold shield cut says nothing about its draft.
                const int32_t slot_live        = std::min(sds.rows(), live_rows);
                const int32_t k_checked        = std::min(sds.k_slot, slot_live);
                const int32_t k_neural_checked = std::min(sds.k_neural, slot_live);
                int32_t cut_hit = 0; // 1 if the last of them holds as well, but the row behind it is cut
                int32_t end_hit = 0; // 1 if that is the drafted end: it is emitted in this step

                if (is_fork_slot0 && used_fork_exact_fp64) {
                    accepted_primary = fork_vr.accepted_primary;
                    took_sibling = fork_vr.took_sibling;
                    if (took_sibling) hit_fork_idx = 0;
                    step_emit_n = fork_vr.num_emitted;
                    for (int j = 0; j < step_emit_n; ++j) step_emit_toks[j] = fork_vr.emitted_tokens[j];
                } else {
                    int a = 0;
                    if (used_bv) {
                        a = bv_outs[static_cast<size_t>(sds.bv_idx)].accepted_drafts;
                    } else {
                        const auto walked = ds41::cold_shield::walk(sds.k_slot, slot_live, [&](int32_t j) {
                            return fout.sampled[static_cast<size_t>(sds.batch_offset + j)].token_id ==
                                   sds.draft_token_at(j, draft_toks, max_k_neural);
                        });
                        a       = walked.accepted;
                        cut_hit = walked.hits - walked.accepted;
                        end_hit = ds41::draft_end::end_hit(sds.end_draft, sds.rows(), live_rows, cut_hit);
                    }
                    accepted_primary = a;
                    for (int j = 0; j <= a; ++j) {
                        const int32_t tok = used_bv
                            ? ((j < a)
                                   ? sds.draft_token_at(j, draft_toks, max_k_neural)
                                   : bv_outs[static_cast<size_t>(sds.bv_idx)].final_token)
                            : fout.sampled[static_cast<size_t>(sds.batch_offset + j)].token_id;
                        step_emit_toks[step_emit_n++] = tok;
                    }
                    // Exact Lossless Fork Recovery (`F in 1..4`):
                    //   - Shared-Gumbel / Greedy (!used_bv): 0-ULP match across BOTH Topology 2A (j1 != j2)
                    //     and Topology 2B (width-3 at j1 with alt1 != alt2) -> harvest `fout.sampled[fork_sib_batch_rows[fi]]`!
                    //   - Sparse-Support Sequential OT-ForkVerify (used_bv, bv_sparse_fork_active, F<=2):
                    //     exact `fork_took_sib_idx` in {0, 1} from zero-Round-3 GPU merge -> harvest sibling bonus!
                    //   - Legacy Stochastic W=4 (T>0, used_bv, F<=1): 0-TVD exact match harvesting `fork_sib_bonus_tok`.
                    if (is_fork_slot0 && step_emit_n == a + 1) {
                        if (used_bv && bv_sparse_fork_active) {
                            const auto& bvo = bv_outs[static_cast<size_t>(sds.bv_idx)];
                            const int32_t fi = bvo.fork_took_sib_idx;
                            if (fi >= 0 && fi < fork_active_count && a == fork_depths[fi]) {
                                const int32_t sbon = (fi == 0) ? bvo.fork_sib_bonus_tok : bvo.fork_sib_bonus_tok2;
                                if (sbon >= 0) {
                                    took_sibling = true;
                                    hit_fork_idx = fi;
                                    step_emit_toks[step_emit_n++] = sbon;
                                }
                            }
                        } else {
                            for (int32_t fi = 0; fi < fork_active_count; ++fi) {
                                if (a == fork_depths[fi] && step_emit_toks[a] == fork_alt_toks[fi]) {
                                    const int32_t flen = (fi == 0 && fork_lens[0] >= 1) ? fork_lens[0] : 1;
                                    if (!used_bv &&
                                        fork_sib_batch_rows[fi] >= 0 &&
                                        fork_sib_batch_rows[fi] + flen <= static_cast<int32_t>(fout.sampled.size())) {
                                        took_sibling = true;
                                        hit_fork_idx = fi;
                                        for (int32_t fj = 0; fj < flen; ++fj) {
                                            const int32_t y_f =
                                                fout.sampled[static_cast<size_t>(fork_sib_batch_rows[fi] + fj)].token_id;
                                            step_emit_toks[step_emit_n++] = y_f;
                                            if (fj + 1 >= flen) break;
                                            if (y_f != fork_cont_toks[fj]) break;
                                        }
                                        break;
                                    } else if (used_bv && fi == 0 &&
                                               bv_outs[static_cast<size_t>(sds.bv_idx)].fork_sib_bonus_tok >= 0) {
                                        took_sibling = true;
                                        hit_fork_idx = 0;
                                        step_emit_toks[step_emit_n++] =
                                            bv_outs[static_cast<size_t>(sds.bv_idx)].fork_sib_bonus_tok;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                bool grammar_cut = false;
                { // hooks with free first tokens: stop where the next one needs a mask
                    const int32_t pre_cut_tokens = step_emit_n;
                    ds41::grammar::AcceptedStep step{step_emit_n, accepted_primary, took_sibling, hit_fork_idx, cut_hit, end_hit};
                    step.cut(r.grammar.room(r.generated, step_emit_toks, step_emit_n));
                    grammar_cut      = (step.tokens < pre_cut_tokens);
                    step_emit_n      = step.tokens;
                    accepted_primary = step.drafts;
                    took_sibling     = step.sibling;
                    hit_fork_idx     = step.fork;
                    cut_hit          = step.cut_hit;
                    end_hit          = step.end_hit;
                }
                // Opt-in unbiased global 4-rank `DS41TRC2` trace dump (`DS41_TRACE_DUMP_PATH`, strictly OFF by default!)
                // Not for a request with a schema or a filter: its token may come from a second draw, which these logits do not explain.
                if (engine->trace_dump_enabled && engine->trace_dump_file.is_open() && !r.checks_tokens() &&
                    !sds.used_copy_draft && sds.neural_idx >= 0 && sds.k_slot > 0 && !trace_dspark_x_norm.empty()) {
                    const uint64_t step_id = ++engine->trace_dump_step;
                    const int blk_cap = engine->tp4_runtime.last_dspark_x_stride();
                    const int k_act = std::min({sds.k_slot, blk_cap, max_k_neural});
                    std::vector<ds41::runtime::Ds41Tp4Runtime::TraceTop32Query> t_queries(static_cast<size_t>(k_act));
                    for (int j = 0; j < k_act; ++j) {
                        const int draft_row  = sds.neural_idx * max_k_neural + j;
                        const int target_row = sds.batch_offset + j;
                        int32_t y_tok = -1;
                        if (!used_bv && !used_fork_exact_fp64 &&
                            target_row >= 0 && target_row < static_cast<int>(fout.sampled.size())) {
                            y_tok = fout.sampled[static_cast<size_t>(target_row)].token_id;
                        } else if (j < accepted_primary) {
                            y_tok = sds.draft_token_at(j, draft_toks, max_k_neural);
                        } else if (j == accepted_primary && j < step_emit_n) {
                            y_tok = step_emit_toks[j];
                        }
                        t_queries[static_cast<size_t>(j)] = {draft_row, target_row, y_tok};
                    }
                    std::vector<ds41::res16::TraceGlobalTop32Merged> t_merged(static_cast<size_t>(k_act));
                    bool gather_ok = true;
                    if (engine->cluster.is_active()) {
                        gather_ok = engine->cluster.broadcast_trace_gather_top32(t_queries.data(), k_act);
                    }
                    std::string terr;
                    if (gather_ok) {
                        gather_ok = engine->tp4_runtime.extract_global_top32_lse_distributed(
                            t_queries.data(), k_act, t_merged.data(), &terr);
                        if (gather_ok && engine->cluster.is_active()) engine->cluster.note_collective_sync();
                    }
                    if (gather_ok) {
                        std::vector<uint16_t> h_fp16(static_cast<size_t>(ds41::kHiddenSize));
                        for (int j = 0; j < k_act; ++j) {
                            const size_t x_off = static_cast<size_t>(sds.neural_idx * blk_cap + j) *
                                                 static_cast<size_t>(ds41::kHiddenSize);
                            if (x_off + ds41::kHiddenSize > trace_dspark_x_norm.size()) continue;
                            ds41::res16::TraceRecordHeaderV2 rec{};
                            rec.step_id        = step_id;
                            rec.seq_pos        = static_cast<uint32_t>(sds.base_pos + j);
                            rec.slot_id        = sds.slot_id;
                            rec.depth_j        = j;
                            rec.k_actual       = k_act;
                            rec.prev_tok       = (j == 0) ? r.last_token : sds.draft_token_at(j - 1, draft_toks, max_k_neural);
                            rec.draft_tok      = sds.draft_token_at(j, draft_toks, max_k_neural);
                            rec.target_tok     = t_queries[static_cast<size_t>(j)].target_tok;
                            rec.accepted       = (j < accepted_primary + end_hit) ? 1 : 0;
                            rec.conf_raw       = (sds.neural_idx * max_k_neural + j < static_cast<int>(draft_confs.size()))
                                ? draft_confs[static_cast<size_t>(sds.neural_idx * max_k_neural + j)]
                                : 0.0f;
                            rec.temperature    = r.params.temperature;
                            const auto& mg     = t_merged[static_cast<size_t>(j)];
                            rec.draft_lse      = mg.draft_lse;
                            rec.target_lse     = mg.target_lse;
                            rec.draft_y_logit  = mg.draft_y_logit;
                            rec.target_y_logit = mg.target_y_logit;
                            std::memcpy(rec.draft_top_ids,     mg.draft_ids,     sizeof(rec.draft_top_ids));
                            std::memcpy(rec.draft_top_logits,  mg.draft_logits,  sizeof(rec.draft_top_logits));
                            std::memcpy(rec.target_top_ids,    mg.target_ids,    sizeof(rec.target_top_ids));
                            std::memcpy(rec.target_top_logits, mg.target_logits, sizeof(rec.target_top_logits));
                            const uint16_t* x_bf16 = trace_dspark_x_norm.data() + x_off;
                            for (int hi = 0; hi < ds41::kHiddenSize; ++hi) {
                                h_fp16[static_cast<size_t>(hi)] = ds41::res16::bf16_bits_to_f16_rn(x_bf16[hi]);
                            }
                            engine->trace_dump_file.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
                            engine->trace_dump_file.write(
                                reinterpret_cast<const char*>(h_fp16.data()),
                                static_cast<std::streamsize>(ds41::kHiddenSize * sizeof(uint16_t)));
                        }
                    }
                }
                // Every row the acceptance walk consumed must have an exact sample: the primary rows
                // 0..accepted_primary and, after a fork hit, the sibling rows. If one has not, the
                // step's tokens stay internal (they only keep the KV bookkeeping consistent) and the
                // request ends in the next step.
                const bool grammar_inc_check =
                    r.grammar.checks(r.generated) && !used_bv && !used_fork_exact_fp64;
                auto compute_eff_end = [&]() -> int {
                    int end_n = 0;
                    for (int j = 0; j < step_emit_n; ++j) {
                        ++end_n;
                        const bool hit_eos = !r.ignore_eos && (step_emit_toks[j] == ds41::kEosTokenId);
                        if (hit_eos || r.generated + end_n >= r.params.max_tokens) {
                            break;
                        }
                    }
                    return end_n;
                };
                if (used_fork_exact_fp64 && is_fork_slot0) {
                    const int eff_end = compute_eff_end();
                    const bool prim_bonus_used = (accepted_primary >= sds.k_slot) && (eff_end > sds.k_slot);
                    const bool sib_used = took_sibling && (eff_end > accepted_primary + 1);
                    const int max_consumed =
                        (step_verify_mode == ds41::bverify::SpecVerifyMode::Block)
                            ? (prim_bonus_used ? sds.k_slot : std::max<int>(0, sds.k_slot - 1))
                            : std::min<int>(accepted_primary, std::max<int>(0, eff_end - 1));
                    const bool prim_kv_bad = engine->tp4_runtime.slot_state_faulted_at(
                        sds.slot_id, sds.base_pos + max_consumed);
                    const bool sib_kv_bad =
                        sib_used && hit_fork_idx >= 0 && hit_fork_idx < fork_active_count &&
                        fork_slots[hit_fork_idx] >= 0 &&
                        engine->tp4_runtime.slot_state_faulted(fork_slots[hit_fork_idx]);
                    if (!fork_rows_finite || prim_kv_bad || sib_kv_bad) {
                        r.fault = ds41::numeric_guard::Fault::kNonFinite;
                    } else if (fork_vr.uncertified)
                        // Rounding alone can cause this in a healthy request, so it must not end the request.
                        std::fprintf(stderr, "[ds41_engine] numerical fault rank=0 slot=%d check=uncertified log-only: no exact residual\n",
                                     sds.slot_id);
                } else if (used_bv) {
                    if (!r.faulted()) r.fault = bv_outs[static_cast<size_t>(sds.bv_idx)].fault;
                    if (!r.faulted() && !all_block_verify_exec) {
                        const int eff_end = compute_eff_end();
                        const int prim_end = std::min<int>(accepted_primary + 1, eff_end);
                        if (prim_end > 0 &&
                            static_cast<size_t>(sds.batch_offset + prim_end - 1) < fout.sampled.size()) {
                            for (int j = 0; j < prim_end; ++j) {
                                (void)check_sampled_row(
                                    r, sds.req_id, fout.sampled[static_cast<size_t>(sds.batch_offset + j)]);
                            }
                        }
                    }
                } else if (!grammar_inc_check) {
                    const int eff_end = compute_eff_end();
                    const int prim_end = std::min<int>(accepted_primary + 1, eff_end);
                    for (int j = 0; j < prim_end; ++j)
                        (void)check_sampled_row(r, sds.req_id, fout.sampled[static_cast<size_t>(sds.batch_offset + j)]);
                    if (took_sibling && hit_fork_idx >= 0 && hit_fork_idx < fork_active_count) {
                        const int sib_end = std::max<int>(0, eff_end - (accepted_primary + 1));
                        for (int j = 0; j < sib_end; ++j)
                            (void)check_sampled_row(r, sds.req_id,
                                fout.sampled[static_cast<size_t>(fork_sib_batch_rows[hit_fork_idx] + j)]);
                    }
                }
                const bool quarantined = r.faulted();
                if (quarantined && (used_bv || used_fork_exact_fp64)) {
                    std::fprintf(stderr, "[ds41_engine] numerical fault rank=0 cause=%u req=%llu slot=%d pos=%d: request quarantined\n",
                                 static_cast<unsigned>(r.fault), static_cast<unsigned long long>(sds.req_id),
                                 sds.slot_id, sds.base_pos);
                }
                int emitted = 0;
                int accepted_drafts = 0;
                bool req_done = false;
                int32_t last_emitted_tok = r.last_token;
                const int stream_count = quarantined ? 0 : step_emit_n;
                for (int j = 0; j < stream_count; ++j) {
                    if (grammar_inc_check && !quarantined) {
                        // Validate sampled row incrementally BEFORE consuming it so an unreachable
                        // post-completion bonus row can never fault an already-completed document.
                        if (!check_sampled_row(r, sds.req_id, fout.sampled[static_cast<size_t>(sds.batch_offset + j)])) {
                            break;
                        }
                    }
                    const int32_t tok = step_emit_toks[j];
                    const bool is_accepted_draft =
                        (j < accepted_primary + end_hit) || (took_sibling && j < step_emit_n - 1);
                    bool grammar_done = false;
                    if (!quarantined && !advance_req_grammar_locked(r, sds.req_id, tok, grammar_done)) {
                        // Grammar dead-end/violation: quarantine immediately; next step reports fault.
                        break;
                    }
                    if (is_accepted_draft) ++accepted_drafts;
                    last_emitted_tok = tok;
                    r.generated++;
                    emitted++;
                    if (!engine->use_tp4_runtime) {
                        r.kv.append_token(tok, static_cast<uint64_t>(tok) * 11400714819323198485ULL);
                    }
                    if (!quarantined) {
                        r.on_committed_token(tok);
                    } else if (!r.pld_index) {
                        r.copy_drafter.add_source_tokens(&tok, 1);
                    }

                    const bool hit_eos = !r.ignore_eos && (tok == ds41::kEosTokenId);
                    const uint8_t reason = (hit_eos || grammar_done)
                        ? 1
                        : (r.generated >= r.params.max_tokens ? 2 : 0);
                    if (quarantined) continue;
                    const bool done = reason != 0;
                    const uint8_t from_copy =
                        (is_accepted_draft &&
                         (sds.used_copy_draft ||
                          (!took_sibling && j >= sds.k_neural) ||
                          (took_sibling && hit_fork_idx == 0 && fork0_is_union_copy &&
                           (fork0_union_extended_alt0 ? (j > accepted_primary) : (j >= accepted_primary))))) ? 1u : 0u;
                    produced.push_back({sds.req_id, tok, static_cast<uint8_t>(done ? 1 : 0), reason, from_copy, 0});
                    if (done) {
                        finished_ids.push_back(sds.req_id);
                        req_done = true;
                        break;
                    }
                }
                if (!quarantined && emitted > 0 && !req_done) {
                    post_commit_edit_copy_catchup_locked(engine, r);
                }
                if (grammar_inc_check && accepted_primary > accepted_drafts) {
                    accepted_primary = accepted_drafts;
                }
                // The draft of the cut row counts only if the request got as far as its token.
                if (emitted <= accepted_primary) cut_hit = end_hit = 0;
                const int32_t hits = accepted_primary + cut_hit;
                r.last_prefix_hits = hits;
                // Audit #3 P1-06 + Commit exact number of consumed fork KV rows
                // `win_fork_kv_len = emitted - (accepted_primary + 1)` (0 if EOS/max_tokens hit on or before alt_0!).
                int32_t win_fork_kv_len = 0;
                if (quarantined) {
                    // Quarantined forks (stream_count == 0) must NEVER commit sibling KV state!
                    took_sibling = false;
                    hit_fork_idx = -1;
                } else if (took_sibling) {
                    win_fork_kv_len = std::max<int32_t>(0, emitted - (accepted_primary + 1));
                    if (win_fork_kv_len <= 0) {
                        took_sibling = false;
                        hit_fork_idx = -1;
                    }
                }
                if (is_fork_slot0) {
                    fork_took_sibling_this_step = took_sibling;
                    fork_winner_idx_this_step   = took_sibling ? hit_fork_idx : -1;
                    fork_win_kv_len_this_step   = took_sibling ? win_fork_kv_len : 0;
                }
                step_emitted_total += static_cast<uint64_t>(emitted);

                // Strictly post-verify PersistentSpecMemory feedback + token ingestion
                // (disabled for exact Block/Token verify slots in BINV=1 so sessions stay 100% isolated!)
                if (engine->spec_mem_enabled && !quarantined && !(binv_exact && sds.use_block_verify) && emitted > 0) {
                    if (sds.used_spec_mem) {
                        engine->spec_memory.record_proposal_feedback(
                            sm_pre_tail, sm_pre_tail_len, sds.spec_mem_prop, accepted_drafts);
                    }
                    (void)engine->spec_memory.ingest_verified_with_prefix(
                        sm_pre_tail, sm_pre_tail_len, step_emit_toks, static_cast<size_t>(emitted));
                }
                // Strictly post-verify per-request TAGE-RAS + per-request BetaSamCalibrator!
                if (emitted > 0) {
                    if (r.spec_state.local_tage_ras) {
                        r.spec_state.local_tage_ras->on_tokens_committed(
                            0, step_emit_toks, static_cast<size_t>(emitted));
                    } else if (engine->tage_ras) {
                        engine->tage_ras->on_tokens_committed(
                            sds.slot_id, step_emit_toks, static_cast<size_t>(emitted));
                    }
                }
                if (sds.sam_mix_depth >= 0 && sds.sam_mix_depth < step_emit_n) {
                    const double verified_hit =
                        (step_emit_toks[sds.sam_mix_depth] == sds.sam_specs[sds.sam_mix_depth].sam_tok)
                            ? 1.0 : 0.0;
                    (void)r.spec_state.observe_sam_mix_outcome(
                        sds.sam_mix_order, sds.sam_mix_cross, verified_hit);
                }
                // Strictly post-verify per-request 5x4 analytical overlap/KL update & exact p(s_j) BetaCal!
                if (used_bv && sds.k_neural > 0 && static_cast<size_t>(sds.bv_idx) < bv_outs.size()) {
                    const auto& bv_o = bv_outs[static_cast<size_t>(sds.bv_idx)];
                    for (int j = 0; j < sds.k_neural && j < ds41::runtime::kMaxSpecK; ++j) {
                        if (sds.p19c_5x4_frozen && bv_o.has_propcal_moments[j] != 0u) {
                            const bool is_pm = (sds.sam_specs[j].kind == ds41::stoch_sam::SamProposalKind::PointMass);
                            (void)r.propcal_p19c.observe_verified_row(
                                j, static_cast<int>(sds.p19c_h_bucket[j]),
                                sds.sam_specs[j].alpha, bv_o.propcal_moments[j], is_pm);
                        }
                        if (sds.p19c_qmix_applied &&
                            sds.sam_specs[j].kind == ds41::stoch_sam::SamProposalKind::Mixture &&
                            sds.p19c_sam_order[j] >= ds41::propcal_p19c::kSuffixMinOrder) {
                            double p_obs = bv_o.sam_target_prob[j];
                            if (!(p_obs >= 0.0 && p_obs <= 1.0)) {
                                p_obs = (j < step_emit_n && step_emit_toks[j] == sds.sam_specs[j].sam_tok) ? 1.0 : 0.0;
                            }
                            r.sam_cal_p19c.observe_verified_prob(
                                sds.p19c_sam_order[j], sds.p19c_sam_cross[j] != 0u, p_obs);
                        }
                    }
                }
                if (sds.p19c_5x4_frozen) {
                    r.propcal_p19c.end_step();
                }
                if (emitted > 0) {
                    const double e_obs = static_cast<double>(emitted);
                    if (r.smdp_emit_steps == 0u) {
                        r.smdp_mean_emit = e_obs;
                        r.smdp_var_emit  = 1.0;
                    } else {
                        const double diff = e_obs - r.smdp_mean_emit;
                        r.smdp_mean_emit += 0.2 * diff;
                        r.smdp_var_emit   = 0.8 * r.smdp_var_emit + 0.2 * (diff * diff);
                    }
                    ++r.smdp_emit_steps;
                    r.emit_rate.observe(emitted);
                }

                r.next_pos = sds.base_pos + emitted;
                r.last_token = last_emitted_tok;
                if (trace_step) {
                    trace.verified = sds.k_slot;
                    trace.neural   = sds.k_neural;
                    trace.rows     = total_verify_rows;
                    trace.accepted = accepted_primary + end_hit;
                    trace.forks    = fork_active_count;
                    trace.fork_hit = took_sibling;
                    trace.emitted.assign(step_emit_toks, step_emit_toks + emitted);
                }
                if (trace_batch) {
                    ds41::spec_trace::BatchStep::Request q{};
                    q.req      = sds.req_id;
                    q.source   = sds.used_copy_draft
                        ? ds41::c1::copy_letter(sds.draft_source) : sds.neural_idx >= 0 ? 'n' : '-';
                    q.drafted  = std::min<int>(sds.draft_survival_n, ds41::spec_trace::kMaxK);
                    std::copy_n(sds.draft_survival, q.drafted, q.survival);
                    q.verified = sds.k_slot;
                    q.neural   = sds.k_neural;
                    q.accepted = accepted_primary + end_hit;
                    q.emitted  = emitted;
                    trace_b.requests.push_back(q);
                }
                // Wave 1: Wrong-Path Reuse (Stale-Row Target Recycling, 0.00 ms cost, TVD = 0.0!).
                // When step t rejects at depth j* = accepted_primary < k_slot (and did not take a fork hit),
                // row `j* + 1` ALREADY computed a valid target token at the exact same `next_pos` and exact
                // same Philox Gumbel noise! Save it for step t+1 depth j=0 fork candidate reuse.
                r.wpr_state.clear();
                if (engine->wrong_path_reuse_enabled &&
                    !r.grammar.checks(r.generated) &&
                    !used_bv && !used_fork_exact_fp64 && !took_sibling && !req_done &&
                    sds.k_slot > 0 && accepted_primary < std::min(sds.k_slot, slot_live - 1)) {
                    const float wpr_top_p = r.filter.on() ? r.filter.top_p : r.params.top_p;
                    const int32_t wpr_top_k = r.filter.on() ? r.filter.top_k : r.params.top_k;
                    const int stale_base_row = sds.batch_offset + accepted_primary + 1;
                    const int stale_base_pos = sds.base_pos + accepted_primary + 1;
                    if (engine->wpr_v2_enabled) {
                        int32_t stale_toks[ds41::gumbel_top8::kWprV2MaxEntries];
                        int32_t stale_n = 0;
                        const int max_d = std::min<int>(
                            ds41::gumbel_top8::kWprV2MaxEntries,
                            std::min(sds.k_slot, slot_live - 1) - accepted_primary);
                        for (int d = 0; d < max_d; ++d) {
                            const int srow = stale_base_row + d;
                            if (srow >= 0 && srow < static_cast<int>(fout.sampled.size()) &&
                                !fout.sampled[static_cast<size_t>(srow)].faulted()) {
                                stale_toks[stale_n++] = fout.sampled[static_cast<size_t>(srow)].token_id;
                            } else {
                                break;
                            }
                        }
                        if (stale_n > 0) {
                            r.wpr_state.record_multi(
                                stale_toks, nullptr, stale_n, stale_base_pos,
                                r.params.seed, r.params.temperature, wpr_top_p, wpr_top_k);
                        }
                    } else if (stale_base_row >= 0 && stale_base_row < static_cast<int>(fout.sampled.size()) &&
                               !fout.sampled[static_cast<size_t>(stale_base_row)].faulted()) {
                        r.wpr_state.record(
                            fout.sampled[static_cast<size_t>(stale_base_row)].token_id,
                            stale_base_pos,
                            r.params.seed, r.params.temperature, wpr_top_p, wpr_top_k);
                    }
                }
                // Strictly post-verify overlapping step-to-step forecast & target-winner recording
                // for step t+1 on sampled (T > 0) requests (request-local, zero clock, BINV=1 & 0-ULP).
                {
                    ds41::c1::PostVerifyForecastInput pv_in{};
                    const int32_t drafted_n = (s_i < slot_neural_drafted_k.size())
                        ? slot_neural_drafted_k[s_i] : 0;
                    const size_t base_d = (sds.neural_idx >= 0 && max_k_neural > 0)
                        ? (static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural))
                        : 0u;
                    const bool draft_bounds_ok =
                        (sds.neural_idx >= 0 && max_k_neural > 0 && drafted_n > 0 &&
                         base_d + static_cast<size_t>(drafted_n) <= draft_toks.size());
                    pv_in.eligible         = (r.params.temperature > 0.0f) && !r.checks_tokens() &&
                                             !used_bv && !used_fork_exact_fp64 && !took_sibling &&
                                             !req_done && !quarantined && !sds.used_copy_draft &&
                                             (sds.neural_idx >= 0) && !draft_toks.empty() && (max_k_neural > 0);
                    pv_in.emitted          = emitted;
                    pv_in.base_pos         = sds.base_pos;
                    pv_in.k_slot           = sds.k_slot;
                    pv_in.slot_live        = slot_live;
                    pv_in.accepted_primary = accepted_primary;
                    pv_in.sam_chain_empty  = sds.sam_chain_tokens.empty();
                    pv_in.draft_toks       = draft_bounds_ok ? (draft_toks.data() + base_d) : nullptr;
                    pv_in.drafted_n        = draft_bounds_ok ? drafted_n : 0;
                    pv_in.step_emit_toks   = step_emit_toks;
                    pv_in.step_emit_n      = step_emit_n;
                    pv_in.seed             = r.params.seed;
                    pv_in.temperature      = r.params.temperature;
                    pv_in.top_p            = r.params.top_p;
                    pv_in.top_k            = r.params.top_k;
                    ds41::c1::record_step_forecast_post_verify(
                        r.spec_state.step_forecast, pv_in,
                        [&](int32_t j) noexcept -> int32_t {
                            const int32_t srow = sds.batch_offset + j;
                            if (srow >= 0 && static_cast<size_t>(srow) < fout.sampled.size() &&
                                !fout.sampled[static_cast<size_t>(srow)].faulted()) {
                                return fout.sampled[static_cast<size_t>(srow)].token_id;
                            }
                            return -1;
                        });
                }
                if (sds.k_slot > 0) {
                    if (emitted > 0 && !quarantined) {
                        const uint32_t acc_s = static_cast<uint32_t>(std::clamp<int32_t>(accepted_drafts + cut_hit, 0, k_checked));
                        // A request that ends on an accepted draft has not rejected the ones behind it.
                        const bool ended_on_draft = req_done && emitted == accepted_drafts;
                        const uint32_t k_s = ended_on_draft ? acc_s : static_cast<uint32_t>(k_checked);
                        tp2_step_prop_sum += k_s;
                        tp2_step_acc_sum += acc_s;
                        ++tp2_step_spec_reqs;
                        if (acc_s < k_s) ++tp2_step_reject_reqs;
                    }
                    r.last_accepted_drafts = (!sds.sam_chain_tokens.empty())
                        ? std::min(accepted_drafts, sds.k_neural)
                        : accepted_drafts;
                } else {
                    r.last_accepted_drafts = 0;
                }
                const bool ended_on_draft_obs = (req_done && emitted == accepted_drafts) || grammar_cut;
                if (sds.draft_survival_n > 0 && emitted > 0 && !quarantined) {
                    // Also when the budget verified none of the drafts: their survival still informs the depth.
                    r.run_score.observe(sds.draft_survival, sds.draft_survival_n, k_neural_checked,
                                        std::min<int>(hits, k_neural_checked));
                }
                if (sds.draft_q_cal_n > 0 && k_neural_checked > 0 && emitted > 0 && !quarantined &&
                    r.params.temperature <= 0.0f) {
                    r.greedy_cal.observe(sds.draft_q_cal, sds.draft_q_cal_n, k_neural_checked,
                                         std::min<int>(hits, k_neural_checked), ended_on_draft_obs);
                }
                if ((engine->plan_before_draft_enabled ||
                     (engine->conc_unify_cfg.dspark_c8_adapt_blk &&
                      ds41::tp::tp_feature_policy(static_cast<int>(engine->cfg.world_size)).dspark_wide_phys_blk)) &&
                    k_neural_checked > 0 && emitted > 0 && !quarantined) {
                    const int neural_acc = std::min<int>(hits, k_neural_checked);
                    const int pbd_v = ended_on_draft_obs ? neural_acc : k_neural_checked;
                    r.pbd_prior.observe(pbd_v, neural_acc);
                    engine->pbd_pooled_prior.observe(pbd_v, neural_acc);
                }

                // Strictly post-verify per-committed-token 384-bit MoE-TETRIS affinity update
                // (100% trajectory-invariant for BINV=1 solo==C8, 0 GPU syncs via 3 KiB piggyback D2H!).
                if (engine->moe_tetris_cfg.enabled && emitted > 0) {
                    const int n_prim_rows = std::min<int>(emitted, accepted_primary + 1);
                    for (int j = 0; j < n_prim_rows; ++j) {
                        uint16_t row_eids[ds41::moe_tetris::kNumTapLayers][ds41::moe_tetris::kTopK];
                        uint8_t tap_mask = 0u;
                        if (engine->tp4_runtime.get_last_tetris_row_eids(
                                sds.batch_offset + j, row_eids, &tap_mask)) {
                            r.spec_state.expert_affinity.observe_committed_token(row_eids, tap_mask);
                            if (r.route_history)
                                r.route_history->commit(v_tokens[sds.batch_offset + j], row_eids, tap_mask);
                        }
                    }
                    if (is_fork_slot0 && took_sibling && hit_fork_idx >= 0 &&
                        win_fork_kv_len > 0 && fork_sib_batch_rows[hit_fork_idx] >= 0) {
                        for (int32_t fj = 0; fj < win_fork_kv_len; ++fj) {
                            uint16_t sib_eids[ds41::moe_tetris::kNumTapLayers][ds41::moe_tetris::kTopK];
                            uint8_t tap_mask = 0u;
                            if (engine->tp4_runtime.get_last_tetris_row_eids(
                                    fork_sib_batch_rows[hit_fork_idx] + fj, sib_eids, &tap_mask)) {
                                r.spec_state.expert_affinity.observe_committed_token(sib_eids, tap_mask);
                                if (r.route_history)
                                    r.route_history->commit(v_tokens[fork_sib_batch_rows[hit_fork_idx] + fj], sib_eids, tap_mask);
                            }
                        }
                    }
                }

                // Fix B: `accepted_tokens_total` tracks ONLY accepted draft tokens (excluding target bonus/correction token!),
                // while `emitted_tokens_total` tracks total emitted output tokens!
                engine->metrics.emitted_tokens_total += quarantined ? 0u : static_cast<uint64_t>(emitted);
                if (sds.k_slot > 0) {
                    if (emitted > 0) {
                        if (budget_step) r.b2_budget.commit(sds.k_slot);
                        engine->metrics.draft_tokens_total += static_cast<uint64_t>(sds.k_slot);
                        engine->metrics.accepted_tokens_total += static_cast<uint64_t>(accepted_drafts);
                        engine->metrics.spec_slot_steps_total += 1;
                    }
                    if (emitted == 0) {
                        // Zero-token grammar/numeric rejection on row 0: skip acceptance feedback
                        // and explicitly roll back slot KV without borrowing another slot's tap!
                    } else if (sds.used_copy_draft) {
                        engine->metrics.sam_accepted_total += static_cast<uint64_t>(accepted_drafts);
                        int32_t ord_reach_k = ds41::kv_layout::kMaxCopyK;
                        if (c1_edit_copy_step && engine->edit_copy_cfg.long_enabled()) {
                            const int32_t raw_cap = std::min(
                                engine->edit_copy_cfg.max_k,
                                std::min(engine->decode_max_m, engine->max_prefill_chunk) - 1);
                            ord_reach_k = ds41::staged_swa::snap_long_copy_k(raw_cap, raw_cap);
                        }
                        r.wide_solo_streak.observe_ordinary_copy(
                            sds.k_slot, accepted_drafts, ord_reach_k,
                            ds41::edit_copy::has_active_transform(r.edit_copy));
                        if (sds.draft_source == ds41::c1::DraftSource::PLD) {
                            r.wide_copy_policy.observe_wide(sds.k_slot, accepted_drafts);
                            if (s_i == 0u && (c1_adapt_depth_step || c1_pld_step)) {
                                r.c1_adapt_state.observe_pld_step(sds.k_slot, accepted_drafts);
                            }
                        } else if (!sds.used_spec_mem && !sds.used_tage_ras &&
                                   sds.draft_source != ds41::c1::DraftSource::EditCopy) {
                            r.copy_drafter.record_outcome(sds.k_slot, accepted_drafts);
                            r.wide_copy_policy.observe_wide(sds.k_slot, accepted_drafts);
                        }
                        r.accept_tracker.observe(sds.k_slot, accepted_drafts);
                        (void)r.ew_estimator.observe_accepted(sds.k_slot, accepted_drafts);
                    } else if (!sds.sam_chain_tokens.empty()) {
                        const int32_t sam_acc = std::max<int32_t>(0, accepted_primary + end_hit - sds.k_neural);
                        const int32_t neural_acc = std::min(hits, k_neural_checked);
                        engine->metrics.sam_accepted_total += static_cast<uint64_t>(sam_acc);
                        r.accept_tracker.observe(k_neural_checked, neural_acc);
                        (void)r.ew_estimator.observe_accepted(k_neural_checked, neural_acc);
                        r.wide_copy_policy.observe_narrow(emitted, narrow_step_ms());
                        if (use_spec_dspark && !use_spec_eagle3 && sds.neural_idx >= 0 && sds.k_neural > 0) {
                            const float* conf_ptr = (!draft_confs.empty() && draft_confs[0] >= 0.0f)
                                ? (draft_confs.data() + static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural))
                                : nullptr;
                            if (conf_ptr) {
                                float zero_m[ds41::runtime::kMaxSpecK]{};
                                (void)r.margin_irls.observe_step(zero_m, k_neural_checked, neural_acc, r.params.temperature, conf_ptr);
                            }
                            if (r.spec_state.frozen_snap.prop_step_active && r.params.temperature > 0.0f) {
                                const auto tel = build_block_verify_telemetry<ds41::runtime::Ds41Tp4Runtime::BlockVerifySlotOut>(
                                    nullptr, k_neural_checked, neural_acc, conf_ptr, k_neural_checked);
                                (void)r.spec_state.finish_step_proposal_cal(&tel, nullptr, 0);
                            }
                        }
                    } else {
                        r.accept_tracker.observe(k_checked, hits);
                        r.wide_copy_policy.observe_narrow(emitted, narrow_step_ms());
                        const ds41::runtime::Ds41Tp4Runtime::BlockVerifySlotOut* bv_out_ptr =
                            used_bv ? &bv_outs[static_cast<size_t>(sds.bv_idx)] : nullptr;
                        if (bv_out_ptr != nullptr) {
                            observe_block_verify_survival(r.ew_estimator, *bv_out_ptr, sds.k_slot, accepted_primary);
                        } else if (is_fork_slot0 && used_fork_exact_fp64) {
                            (void)r.ew_estimator.observe_weights(fork_vr.w, sds.k_slot, accepted_primary);
                        } else {
                            (void)r.ew_estimator.observe_accepted(k_checked, hits);
                        }
                        if (use_spec_dspark && !use_spec_eagle3 && sds.neural_idx >= 0) {
                            const float* conf_ptr = (!draft_confs.empty() && draft_confs[0] >= 0.0f)
                                ? (draft_confs.data() + static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural))
                                : nullptr;
                            if (conf_ptr) {
                                float zero_m[ds41::runtime::kMaxSpecK]{};
                                (void)r.margin_irls.observe_step(zero_m, k_checked, hits, r.params.temperature, conf_ptr);
                            }
                            if (r.spec_state.frozen_snap.prop_step_active &&
                                r.params.temperature > 0.0f && (used_bv || used_fork_exact_fp64)) {
                                if (is_fork_slot0 && used_fork_exact_fp64) {
                                    (void)r.spec_state.finish_step_proposal_cal(nullptr, &fork_vr, sds.k_slot);
                                } else {
                                    const auto tel = build_block_verify_telemetry(
                                        bv_out_ptr, sds.k_slot, accepted_primary, conf_ptr, sds.k_slot);
                                    (void)r.spec_state.finish_step_proposal_cal(&tel, nullptr, 0);
                                }
                            }
                        }
                    }

                    // Strictly post-verify per-request OCO & HfdThinkGuard updates (BINV=1 exact!).
                    if (emitted > 0 && use_spec_dspark && !use_spec_eagle3 && !sds.used_copy_draft &&
                        sds.neural_idx >= 0 && sds.k_neural > 0) {
                        const int32_t neural_acc_p25 = std::min<int32_t>(hits, k_neural_checked);
                        if (sds.oco_pi1_valid) {
                            r.spec_state.oco_cal.observe_step_outcomes(
                                k_neural_checked, neural_acc_p25, sds.oco_pi1);
                        } else if (!draft_confs.empty() && draft_confs[0] >= 0.0f) {
                            const float* cptr = draft_confs.data() +
                                static_cast<size_t>(sds.neural_idx) * static_cast<size_t>(max_k_neural);
                            r.spec_state.oco_cal.observe_step_outcomes(
                                k_neural_checked, neural_acc_p25, cptr);
                        }
                        const bool hfd_upd_step =
                            used_bv && engine->tp4_runtime.hfd_enabled() &&
                            r.spec_state.hfd_guard.allow_hfd_this_step();
                        r.spec_state.hfd_guard.observe_step(
                            k_neural_checked, neural_acc_p25, step_emit_toks, emitted, hfd_upd_step);
                    }

                    // v0.11.0 Pillar 1: Strictly post-verify request-local adaptive-depth feedback (neural steps).
                    if (s_i == 0u && emitted > 0 && !quarantined && (c1_adapt_depth_step || c1_pld_step) &&
                        sds.draft_source != ds41::c1::DraftSource::PLD && !sds.used_copy_draft) {
                        const int n_prop = (sds.k_neural > 0) ? k_neural_checked : k_checked;
                        const int n_acc  = std::min<int>(hits, n_prop);
                        // `emitted` holds the tokens of a copied tail as well, so its rows count too.
                        const double mod_ms = ds41::c1::C1AdaptiveDepthState::modeled_primary_ms(
                            step_tree_cost_v2, std::min(c1_edit_copy_step ? sds.k_slot : n_prop, sds.rows() - 1), c1_kv_delta_ms);
                        r.c1_adapt_state.observe_neural_step(
                            n_prop, n_acc, emitted, mod_ms, base_spec_k_cap, engine->c1_adapt_cfg, sds.base_pos);
                    }
                }
                if (sds.rows() > 1) {
                    // Truncate rejected suffix & commit anchor tap + ALL accepted DSpark window rows.
                    // Note: when `is_fork_slot0 && took_sibling`, `finish_fork_slot` handles KV commit + tap + DSpark window!
                    // When `emitted == 0` (fault/dead-end on row 0), `tap_batch_row = -1` so we NEVER read another slot's tap!
                    const bool commit_dspark_win = engine->tp4_runtime.has_dspark() && !use_spec_eagle3 && (emitted > 0);
                    if (!(is_fork_slot0 && took_sibling) &&
                        (!req_done || (engine->prefix_park_enabled && !r.cancelled))) {
                        trunc_items.push_back({
                            sds.slot_id,
                            sds.base_pos + emitted,
                            (emitted > 0) ? (sds.batch_offset + (emitted - 1)) : -1,
                            commit_dspark_win ? sds.batch_offset : -1,
                            commit_dspark_win ? sds.base_pos : -1,
                        });
                    }
                } else {
                    const bool k0_needs_dspark_commit =
                        !snap_slot_ids.empty() && engine->tp4_runtime.has_dspark() && !use_spec_eagle3;
                    const bool k0_needs_commit = k0_needs_dspark_commit || step_staged_swa;
                    if (k0_needs_commit && (emitted > 0 || step_staged_swa) &&
                        (!req_done || (engine->prefix_park_enabled && !r.cancelled))) {
                        // Mandatory Invariant 1: Mixed-K verify batch skipped auto-seeding because
                        // another slot had more than one row; commit DSpark window (and staged SWA
                        // rows when step_staged_swa) for BOTH active AND finishing parked slots
                        // BEFORE finish_request_tp4_locked marks ckpt 1 resident!
                        trunc_items.push_back({
                            sds.slot_id,
                            sds.base_pos + emitted,
                            -1,
                            (k0_needs_dspark_commit && emitted > 0) ? sds.batch_offset : -1,
                            (k0_needs_dspark_commit && emitted > 0) ? sds.base_pos : -1,
                        });
                    }
                    if (sds.k_slot == 0 && s_i == 0u && emitted > 0 && !quarantined && (c1_adapt_depth_step || c1_pld_step)) {
                        const double mod_ms0 = ds41::c1::C1AdaptiveDepthState::modeled_primary_ms(
                            step_tree_cost_v2, 0, c1_kv_delta_ms);
                        r.c1_adapt_state.observe_neural_step(
                            0, 0, emitted, mod_ms0, base_spec_k_cap, engine->c1_adapt_cfg, sds.base_pos);
                    }
                    if (req_done && engine->end_early_enabled && !is_fork_slot0 &&
                        (!engine->prefix_park_enabled || r.cancelled || !k0_needs_commit)) {
                        // Immediate slot release on same step (no truncate/DSpark-commit dependency!)
                        step_had_finish = true;
                        if (finish_request_tp4_locked(engine, sds.req_id) != DS41_OK) return DS41_ERR_INTERNAL;
                    }
                }
                if (s_i == 0u && dec_slots.size() == 1u && engine->c1_adapt_cfg.spec_stats) {
                    engine->c1_spec_stats.record_step(
                        sds.draft_source, sds.k_slot, accepted_drafts,
                        total_verify_rows, sds.c1_k8_linear_selected);
                    if ((engine->c1_spec_stats.steps_total & 511u) == 0u) {
                        engine->log_c1_spec_stats("periodic");
                    }
                }
                if (sds.rows() > 1 && req_done && engine->end_early_enabled && !is_fork_slot0 &&
                    (!engine->prefix_park_enabled || r.cancelled)) {
                    // Immediate slot release on same step (not parking!)
                    step_had_finish = true;
                    if (finish_request_tp4_locked(engine, sds.req_id) != DS41_OK) return DS41_ERR_INTERNAL;
                }
            }

            // Close any remaining frozen RequestSpecState steps cleanly (idempotent per request!)
            for (const auto& sds : dec_slots) {
                auto it_r = engine->reqs.find(sds.req_id);
                if (it_r != engine->reqs.end() && it_r->second.spec_state.step_frozen) {
                    (void)it_r->second.spec_state.finish_step_proposal_cal(nullptr, nullptr, 0);
                }
            }

            // Lockstep F <= 4 finish_fork_slots fused inline with truncate_slots!
            // Commits winning sibling branch KV/tap/window/history if a fork hit with full bonus,
            // ALWAYS releases ALL fork slots' non-shared COW pages, with ZERO extra control broadcast.
            WireForkCmd pending_finish_fork_cmd{};
            bool has_pending_finish_fork = false;
            if (fork_active_this_step) {
                const auto& sds0 = dec_slots[0];
                const int32_t win_fi = (fork_took_sibling_this_step &&
                                        fork_winner_idx_this_step >= 0 &&
                                        fork_winner_idx_this_step < fork_active_count)
                    ? fork_winner_idx_this_step
                    : -1;
                if (engine->w4_prune_stats && win_fi >= 0) {
                    ++engine->w4_sib_hits;
                    if (fork_is_wpr_promo[win_fi]) {
                        ++engine->w4_promo_sib_hits;
                    }
                }
                const int32_t win_kv_len = (win_fi >= 0) ? fork_win_kv_len_this_step : 0;
                const bool sib_commit_full =
                    (win_fi >= 0) &&
                    (win_kv_len >= 1) &&
                    (win_kv_len <= fork_lens[win_fi]) &&
                    (engine->reqs.count(sds0.req_id) > 0u) &&
                    (engine->reqs.at(sds0.req_id).next_pos == sds0.base_pos + fork_depths[win_fi] + 1 + win_kv_len);
                WireForkCmd fc{};
                fc.src_slot        = sds0.slot_id;
                fc.base_pos        = sds0.base_pos;
                fc.num_forks       = fork_active_count;
                fc.winner_idx      = sib_commit_full ? win_fi : -1;
                fc.win_fork_kv_len = sib_commit_full ? win_kv_len : 0;
                for (int32_t c = 0; c < ds41::ctrl::kMaxWireForkCont; ++c) {
                    fc.cont_tok[c] = fork_cont_toks[c];
                }
                for (int32_t fi = 0; fi < fork_active_count; ++fi) {
                    fc.fork_slot[fi]     = fork_slots[fi];
                    fc.j_star[fi]        = fork_depths[fi];
                    fc.sib_batch_row[fi] = fork_sib_batch_rows[fi];
                    fc.alt_tok[fi]       = fork_alt_toks[fi];
                    fc.fork_len[fi]      = fork_lens[fi];
                }
                pending_finish_fork_cmd = fc;
                has_pending_finish_fork = true;
                if (!sib_commit_full && win_fi >= 0) {
                    // Request hit EOS/max_tokens right on `alt_tok` (before consuming bonus token):
                    // truncate src_slot back to `base_pos + fork_depths[win_fi] + 1` cleanly.
                    trunc_items.push_back({
                        sds0.slot_id,
                        sds0.base_pos + fork_depths[win_fi] + 1,
                        sds0.batch_offset + fork_depths[win_fi],
                        engine->tp4_runtime.has_dspark() ? sds0.batch_offset : -1,
                        engine->tp4_runtime.has_dspark() ? sds0.base_pos : -1,
                    });
                }
            }

            if (dp) dp->host_post_ms += StepProfileStats::ms_since(t_post0);

            if (has_pending_finish_fork || !trunc_items.empty()) {
                if (engine->cluster.is_active()) {
                    // Control-Plane Coalescing (`DS41_CTRL_COALESCE_TRUNC=1`) with strict fail-closed flush!
                    bool any_cancelled_left = false;
                    bool any_prefill_left   = false;
                    bool any_exact_hit_left = false;
                    for (const auto& kv : engine->reqs) {
                        const auto& rq = kv.second;
                        if (rq.cancelled || rq.faulted()) any_cancelled_left = true;
                        if (rq.exact_prefix_hit_pending_sample) any_exact_hit_left = true;
                        if (rq.prefill_done < static_cast<int32_t>(rq.prompt.size())) any_prefill_left = true;
                    }
                    // Broadcast before local execution whenever a DSpark window commit (fork win or
                    // truncate batch) will execute synchronously instead of deferring to draft prologue.
                    int fork_dspark_rows = 0;
                    if (has_pending_finish_fork && engine->tp4_runtime.has_dspark() &&
                        pending_finish_fork_cmd.winner_idx >= 0 &&
                        pending_finish_fork_cmd.winner_idx < pending_finish_fork_cmd.num_forks) {
                        const int w_idx = pending_finish_fork_cmd.winner_idx;
                        fork_dspark_rows = pending_finish_fork_cmd.j_star[w_idx] + 1;
                        if (pending_finish_fork_cmd.sib_batch_row[w_idx] >= 0) {
                            fork_dspark_rows += pending_finish_fork_cmd.win_fork_kv_len;
                        }
                    }
                    int trunc_dspark_rows = 0;
                    if (engine->tp4_runtime.has_dspark()) {
                        for (const auto& item : trunc_items) {
                            if (item.batch_start_row >= 0 && item.base_pos >= 0 && item.new_len > item.base_pos) {
                                trunc_dspark_rows += (item.new_len - item.base_pos);
                            }
                        }
                    }
                    const bool fork_sync_commit =
                        fork_dspark_rows > 0 && !engine->tp4_runtime.can_defer_dspark_window_commit(fork_dspark_rows);
                    const bool trunc_sync_commit =
                        trunc_dspark_rows > 0 && !engine->tp4_runtime.can_defer_dspark_window_commit(trunc_dspark_rows);
                    const bool both_commits_flush = (fork_dspark_rows > 0 && trunc_dspark_rows > 0);
                    const bool any_dspark_sync_commit = fork_sync_commit || trunc_sync_commit || both_commits_flush;
                    const bool can_defer_trunc = !step_staged_swa && !any_dspark_sync_commit &&
                        ds41::ctrl::should_defer_truncate_broadcast(
                            engine->ctrl_coalesce_trunc_enabled,
                            static_cast<int>(engine->reqs.size()),
                            step_had_finish,
                            !finished_ids.empty(),
                            any_cancelled_left,
                            any_prefill_left,
                            any_exact_hit_left);
                    if (can_defer_trunc) {
                        if (!engine->cluster.stage_deferred_truncate(
                                trunc_items.empty() ? nullptr : trunc_items.data(),
                                static_cast<int>(trunc_items.size()),
                                has_pending_finish_fork ? &pending_finish_fork_cmd : nullptr)) {
                            abort_cluster_fatal_locked(engine);
                            return DS41_ERR_INTERNAL;
                        }
                    } else {
                        auto tb = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (!engine->cluster.broadcast_truncate_slots(
                                trunc_items.empty() ? nullptr : trunc_items.data(),
                                static_cast<int>(trunc_items.size()),
                                has_pending_finish_fork ? &pending_finish_fork_cmd : nullptr)) {
                            abort_cluster_fatal_locked(engine);
                            return DS41_ERR_INTERNAL;
                        }
                        if (dp) dp->ctrl_bcast_ms += StepProfileStats::ms_since(tb);
                    }
                }
            }
            if (has_pending_finish_fork) {
                if (!exec_finish_fork_locked(engine, pending_finish_fork_cmd, "rank0")) {
                    abort_cluster_fatal_locked(engine);
                    return DS41_ERR_INTERNAL;
                }
            }
            if (!trunc_items.empty()) {
                auto ttr = dp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                auto& win_slots = dsc.win_slots;
                auto& win_rows  = dsc.win_rows;
                auto& win_pos   = dsc.win_pos;
                win_slots.clear();
                win_rows.clear();
                win_pos.clear();
                for (const auto& item : trunc_items) {
                    if (item.tap_batch_row >= 0) {
                        std::string terr;
                        if (!engine->tp4_runtime.commit_slot_tap_from_batch(
                                item.slot_id, item.tap_batch_row, &terr)) {
                            std::fprintf(stderr, "[ds41_engine] rank=0 commit_slot_tap failed: %s\n", terr.c_str());
                            abort_cluster_fatal_locked(engine);
                            return DS41_ERR_INTERNAL;
                        }
                    }
                    if (!engine->tp4_runtime.kv_pool().truncate_slot(
                            item.slot_id, item.new_len, engine->tp4_runtime.stream())) {
                        abort_cluster_fatal_locked(engine);
                        return DS41_ERR_INTERNAL;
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
                        std::fprintf(stderr, "[ds41_engine] rank=0 commit_dspark_window failed: %s\n", werr.c_str());
                        abort_cluster_fatal_locked(engine);
                        return DS41_ERR_INTERNAL;
                    }
                }
                if (dp) dp->spec_truncate_ms += StepProfileStats::ms_since(ttr);
            }

            if (tree_v2_step_planned && step_tree_cost_v2.enabled && dec_slots.size() == 1u) {
                const int32_t exec_fork_rows = fork_total_rows;
                const int32_t exec_f         = fork_active_count;
                const int32_t primary_rows_m = std::max<int32_t>(1, total_verify_rows - exec_fork_rows);
                const int32_t exec_k         = std::max<int32_t>(0, primary_rows_m - 1);
                auto req_it = engine->reqs.find(dec_slots[0].req_id);
                const bool step_terminal_or_fault =
                    (req_it == engine->reqs.end()) ||
                    req_it->second.faulted() ||
                    req_it->second.cancelled ||
                    (std::find(finished_ids.begin(), finished_ids.end(), dec_slots[0].req_id) != finished_ids.end());
                // Only train on steps whose finalized verified topology matches the planned tree
                // (skip when KV caps drop forks, continuations are clipped, or SAM alters primary).
                const bool topology_matched =
                    (exec_k == tree_v2_planned_k) &&
                    (exec_f == tree_v2_planned_f) &&
                    (exec_fork_rows == tree_v2_planned_fork_rows) &&
                    dec_slots[0].sam_chain_tokens.empty() &&
                    c1_corpus_tail_planned.empty();
                double obs_ms = tree_v2_planned_ms;
                if (!(obs_ms > 0.0) || !std::isfinite(obs_ms)) {
                    const int32_t exec_c = std::max<int32_t>(0, exec_fork_rows - exec_f);
                    const double* pt = (step_tree_cost_v2.plant_id && !binv_exact)
                        ? engine->c1_tree_plant_id.t_ms : nullptr;
                    obs_ms = static_cast<double>(
                        step_tree_cost_v2.step_us(exec_k, exec_f, exec_c, tree_v2_kv_delta_us, 0, pt)) * 0.001;
                }
                if (tree_v2_plant_obs && topology_matched && !step_terminal_or_fault) {
                    const double wall_ms = StepProfileStats::ms_since(t_c1_step0);
                    if (std::isfinite(wall_ms) && wall_ms >= 5.0 && wall_ms <= 500.0) {
                        obs_ms = wall_ms;
                        if (exec_f == 0 && exec_fork_rows == 0 && tree_v2_kv_delta_us == 0) {
                            (void)engine->c1_tree_plant_id.observe_primary_step(
                                primary_rows_m, wall_ms, step_tree_cost_v2.plant_alpha);
                        }
                    }
                }
                if (topology_matched && !step_terminal_or_fault) {
                    req_it->second.spec_state.tree_v2_state.observe_step(
                        step_tree_cost_v2,
                        static_cast<int>(step_emitted_total),
                        tree_v2_pred_emit,
                        obs_ms,
                        tree_v2_step_sampled);
                }
            }
            if (smdp_rls_step) {
                const int32_t fork_rows_f = fork_total_rows;
                const int32_t primary_rows_m = std::max<int32_t>(1, total_verify_rows - fork_rows_f);
                const double step_ms_obs = binv_exact
                    ? (fork_active_this_step ? fork_step_ms
                                             : engine->static_spec_cost.step_ms(primary_rows_m, fork_rows_f))
                    : StepProfileStats::ms_since(t_c1_step0);
                if (dec_slots.size() == 1u) {
                    (void)engine->c1_smdp_ctrl.observe_step(
                        primary_rows_m, fork_rows_f, step_ms_obs, static_cast<int32_t>(step_emitted_total));
                } else {
                    (void)engine->batch_smdp_ctrl.observe_step(
                        primary_rows_m, fork_rows_f, step_ms_obs, static_cast<int32_t>(step_emitted_total));
                }
            } else if (c1_dink_active && !binv_exact) {
                // In BINV leave the configured curve frozen across requests.
                const double dink_ms_obs = StepProfileStats::ms_since(t_c1_step0);
                engine->c1_dink_ctrl.observe_step(
                    total_verify_rows,
                    dink_ms_obs,
                    static_cast<int32_t>(step_emitted_total));
            } else if (c1_bayes_tree_active && !engine->c1_tree_ratio_plan) {
                const int32_t primary_rows_m = std::max<int32_t>(1, total_verify_rows - fork_total_rows);
                const double bt_ms_obs = StepProfileStats::ms_since(t_c1_step0);
                engine->c1_bayes_tree_ctrl.observe_step(
                    static_cast<int32_t>(step_emitted_total),
                    bt_ms_obs,
                    primary_rows_m,
                    fork_total_rows);
            }
            if (tp2_gov_step) {
                engine->tp2_dynamic_k.observe_step(
                    0ULL, 0ULL,
                    tp2_step_acc_sum,
                    tp2_step_prop_sum,
                    std::max<uint32_t>(1u, tp2_step_spec_reqs),
                    tp2_step_reject_reqs);
            }
            if (trace_step) {
                const auto st = engine->tp4_runtime.nvme_offload_stats();
                engine->spec_trace.write(trace, st.total_lookups, st.total_cold_misses, st.total_nvme_wait_ns);
            }
            if (trace_batch) {
                trace_b.rows     = total_verify_rows;
                trace_b.drafters = static_cast<int>(neural_slot_ids.size());
                trace_b.depth    = max_k_neural;
                trace_b.p_cold   = tp2_gov_step ? engine->tp2_dynamic_k.p_cold_ewma() : 0.0;
                trace_b.begin    = trace_t0;
                const auto st = engine->tp4_runtime.nvme_offload_stats();
                engine->spec_trace.write(trace_b, st.total_lookups, st.total_cold_misses, st.total_nvme_wait_ns);
            }
            if (dp) {
                dp->step_total_ms += StepProfileStats::ms_since(t_dec0);
                dp->decode_steps++;
                dp->decode_m_sum += static_cast<uint64_t>(total_verify_rows);
                dp->decode_out_sum += step_emitted_total;
                const auto gstats = engine->tp4_runtime.decode_graph_stats();
                dp->maybe_flush_decode(&gstats);
            }
        }
    }

    // 4. Finish any remaining completed requests: Park for exact 0-ULP prefix reuse (Task D) or reset in lockstep!
    if (!flush_pending_async_checkpoint_locked(engine)) {
        return DS41_ERR_INTERNAL;
    }
    // Prompts that were cancelled while their pass was suspended, and the pass has ended in this step. A resend that came with
    // the cancel is admitted before the next step, so the rows must be in the cache by now.
    if (pass_was_suspended) {
        for (uint64_t id : cancelled_owners_to_end_locked(engine)) {
            if (reap_ended_request(id) != DS41_OK) return DS41_ERR_INTERNAL;
        }
    }
    for (uint64_t id : finished_ids) {
        if (finish_request_tp4_locked(engine, id) != DS41_OK) {
            return DS41_ERR_INTERNAL;
        }
    }

    if (active_decode > 0) {
        engine->ultralong_cadence.note_decode_step();
    }
    engine->metrics.steps_total++;
    refresh_slot_metrics_locked(engine);
    step_fail_guard.ok = true;
    return DS41_OK;
}

