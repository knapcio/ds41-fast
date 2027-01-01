// src/engine/01_request_state.cuh — DeviceVisionSlab and per-request engine state structures
#ifndef DS41_ENGINE_TU
#error "src/engine/01_request_state.cuh must only be included from src/ds41_engine.cu"
#endif

struct DeviceVisionSlab {
    void*  ptr    = nullptr;
    size_t nbytes = 0u;

    DeviceVisionSlab() = default;
    ~DeviceVisionSlab() { reset(); }
    DeviceVisionSlab(const DeviceVisionSlab&) = delete;
    DeviceVisionSlab& operator=(const DeviceVisionSlab&) = delete;
    DeviceVisionSlab(DeviceVisionSlab&& o) noexcept : ptr(o.ptr), nbytes(o.nbytes) {
        o.ptr = nullptr;
        o.nbytes = 0u;
    }
    DeviceVisionSlab& operator=(DeviceVisionSlab&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            nbytes = o.nbytes;
            o.ptr = nullptr;
            o.nbytes = 0u;
        }
        return *this;
    }
    void reset() noexcept {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            nbytes = 0u;
        }
    }
    void leak_for_quarantine() noexcept {
        ptr = nullptr;
        nbytes = 0u;
    }
    bool alloc(size_t bytes, bool* oom_out = nullptr) {
        if (oom_out) *oom_out = false;
        if (bytes == 0u) {
            reset();
            return true;
        }
        if (ptr && nbytes >= bytes) return true;
        reset();
        const cudaError_t cerr = cudaMalloc(&ptr, bytes);
        if (cerr != cudaSuccess) {
            if (cerr == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
                if (oom_out) *oom_out = true;
            }
            ptr = nullptr;
            nbytes = 0u;
            return false;
        }
        nbytes = bytes;
        return true;
    }
};

// Worker-local 16-byte device completion record for fail-closed RoCE Vision BF16 receives (P0-3).
// Lazily allocated once on the first worker RoCE vision chunk; zero overhead when off or text-only.
struct DeviceVisionRxCompletion {
    ds41::vision::VisionRxCompletion* ptr = nullptr;

    DeviceVisionRxCompletion() = default;
    ~DeviceVisionRxCompletion() { reset(); }
    DeviceVisionRxCompletion(const DeviceVisionRxCompletion&) = delete;
    DeviceVisionRxCompletion& operator=(const DeviceVisionRxCompletion&) = delete;

    void reset() noexcept {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
    }
    bool ensure_alloc() {
        if (ptr) return true;
        if (cudaMalloc(&ptr, sizeof(ds41::vision::VisionRxCompletion)) != cudaSuccess) {
            ptr = nullptr;
            return false;
        }
        if (cudaMemset(ptr, 0, sizeof(ds41::vision::VisionRxCompletion)) != cudaSuccess) {
            reset();
            return false;
        }
        return true;
    }
};

struct ActiveReq {
    ds41_req_params_t params{};
    std::vector<int32_t> prompt;
    int32_t slot_id = -1;
    int32_t prefill_done = 0;
    uint32_t prefill_wait_turns = 0;
    int32_t next_pos = 0;
    int32_t last_token = 0;
    int32_t generated = 0;
    ds41::profiled_budget::EmitRate emit_rate{}; // DS41_BUDGET_FINISH_WEIGHT
    int32_t prompt_ckpt_len = 0;
    // DS41_PREFIX_RESUME: rows of the first replay chunk (ends on a cold chunk boundary), 0 = none.
    int32_t resume_first_chunk = 0;
    // DS41_PREFIX_MICRO_CONT: this request continues a checkpoint by <= 1024 rows (its chunks are
    // never batched with other requests), and its first chunk runs with the prefill kernels.
    bool micro_cont = false;
    bool resume_force_class = false;
    // Never parks its slot and serves nobody else: it may have read a page of a request with a numerical fault. In
    // validation builds also a deliberately wrong (negative-control) resume.
    bool resume_no_park = false;
    // Per-request phase timing for the optional ds41_engine_request_timing symbol:
    // admission and the moment the engine began reading the prompt (or sampling an exact hit).
    std::chrono::steady_clock::time_point admitted_tp{};
    std::chrono::steady_clock::time_point read_start_tp{};
    // DS41_PREFIX_CANCEL_PARK: lengths of the copied checkpoint snapshots that were still valid
    // right after a checkpoint adoption (0 = none). A cancel may re-park exactly these.
    int32_t adopted_ckpt_len[2] = {0, 0};
    // Prefix-cache outcome at admission (ds41_engine_prefix_info): DS41_PREFIX_KIND_* and the
    // prompt positions that were not prefilled again.
    uint32_t prefix_kind = 0u;
    int32_t prefix_reused = 0;
    bool prefix_outcome_noted = false; // counted in the metrics, once per request
    // Pages shared with a parked donor (resume child or DS41_PREFIX_SHARE child): passed to
    // park_slot so the shared prefix is counted once in the parked-token budget.
    ds41::ParkedSlotPrefixManager::ShareLink share_link{};
    uint64_t begun_serial = 0ULL; // the newest park serial at admission (ParkedSlotPrefixManager::set_begun)
    // DS41_PREFIX_INFLIGHT_SHARE (rank 0). admit_serial identifies this admission (request ids and
    // slots are reused). While inflight_hold is active the request waits for its leader's prefill:
    // it owns its slot, which stays empty, and is left out of the prefill queue.
    uint64_t admit_serial = 0ULL;
    ds41::prefix_resume::InflightHold inflight_hold{};
    std::chrono::steady_clock::time_point inflight_hold_t0{};
    uint64_t split_key = 0ULL; // DS41_PREFIX_SPLIT: set on an internal request (include/ds41_prefix_split.hpp)
    // Donor of a request that attached to a running one: its admission serial and, once it parked,
    // its park serial. Used only to drop a suspect donor after a numerical fault.
    uint64_t live_donor_serial = 0ULL;
    ds41::ParkedSlotPrefixManager::ShareLink live_donor_parked{};
    bool live_donor_refused = false; // an attach to this request was voted down: not a donor again
    uint64_t cache_ns_id = 0ULL;     // model + GLP cache namespace at admission
    bool glp_active = false;         // effective per-request GLP state (false = 0-ULP stock)
    bool pending_prompt_ckpt = false; // Defer 45 MB prompt-end checkpoint off TTFT critical path
    bool cancelled = false;
    bool ignore_eos = false;
    uint64_t cache_salt_id = 0ULL;
    // Numerical quarantine: set when a row this request consumed has no exact sample. Nothing
    // more is published; the next step reports finish reason 4, resets the slot on every rank
    // and never parks it.
    ds41::numeric_guard::Fault fault = ds41::numeric_guard::Fault::kNone;
    bool faulted() const noexcept { return fault != ds41::numeric_guard::Fault::kNone; }
    bool exact_prefix_hit_pending_sample = false;
    uint64_t spec_verify_step = 0; // monotonic per-request counter for independent verify Philox seeds
    int32_t last_accepted_drafts = 0; // strictly-causal prior-step accepted count for DS41_DRAFT_DYN
    int32_t last_prefix_hits = 0; // drafts of the last step that held in a row, without a sibling (DS41_GREEDY_LONG_DRAFTS)
    ds41::adapt_blk::RunScore run_score{}; // DS41_DSPARK_C8_ADAPT_BLK / DS41_DSPARK_C2_ADAPT_K7
    ds41::plan_before_draft::SlotSurvivalPrior pbd_prior{}; // DS41_PLAN_BEFORE_DRAFT (opt-in, default 0)
    ds41::profiled_budget::DepthCalibrator greedy_cal{}; // Per-request right-censored T<=0 survival calibrator
    ds41::CedKvStateMachine kv;
    std::unique_ptr<ds41::SkeletonSamIndex> sam;      // only where TpFeaturePolicy::renamed_copies says so
    ds41::first_token::PendingPromptIndex sam_prompt; // DS41_FIRST_TOKEN_FIRST: the prompt goes into `sam` at the first commit
    bool pld_enabled = false;                         // true when DS41_C1_PLD owns this request's copy lookup
    ds41::first_token::PendingPldPromptIndex pld_prompt;   // DS41_FIRST_TOKEN_FIRST: lazy 640 KiB alloc + 65K-token seed
    ds41::first_token::PendingCopyPromptIndex copy_prompt; // DS41_FIRST_TOKEN_FIRST: lazy legacy copy_drafter seed
    ds41::CopyPredictionDrafter copy_drafter;
    std::unique_ptr<ds41::pld::PromptLookup> pld_index; // DS41_C1_PLD (default 1) allocation-free per-request 4-gram index
    std::unique_ptr<ds41::edit_copy::EditCopy> edit_copy; // DS41_EDIT_COPY
    ds41::c1::C1AdaptiveDepthState c1_adapt_state{};    // DS41_C1_ADAPT_DEPTH / DS41_C1_PLD (default 1) request-local state
    ds41::CensoredAcceptanceTracker accept_tracker{0.90f, 4.0f, 1.0f};

    // Between <think> (often the last token of the prompt) and </think>.
    int32_t think_mark = 0; // the last of the two that this request generated, 0 = none
    bool pld_think_end_marked = false; // mark </think> phase boundary only once per answer
    bool thinks() const {
        return (think_mark ? think_mark : prompt.empty() ? 0 : prompt.back()) == ds41::kThinkStartTokenId;
    }
    // Shared committed-token hook: feeds per-request PLD and, if there is one, SAM (or legacy copy_drafter when PLD is off).
    // Must ONLY be called on real committed tokens (never rejected drafts, discarded forks, or quarantined output).
    void on_committed_token(int32_t tok) {
        if (tok == ds41::kThinkStartTokenId || tok == ds41::kThinkEndTokenId) think_mark = tok;
        if (sam) {
            sam_prompt.flush(*sam, prompt);
            sam->append_tokens(&tok, 1);
        }
        ds41::edit_copy::commit(edit_copy, prompt, tok);
        if (pld_enabled) {
            pld_prompt.flush(pld_index, prompt);
            if (pld_index) {
                if (tok == ds41::kThinkEndTokenId && !pld_think_end_marked) {
                    pld_index->mark_phase_boundary();
                    pld_think_end_marked = true;
                }
                pld_index->append(tok);
            }
        } else {
            copy_prompt.flush(copy_drafter, prompt);
            copy_drafter.add_source_tokens(&tok, 1);
        }
    }
    // Own draft state after the token that ends the prompt: SAM, PLD and, with BINV=1, TAGE.
    void learn_first_token(int32_t tok) {
        on_committed_token(tok);
        if (auto* own = spec_state.local_tage_ras.get()) {
            own->reset_slot(0);
            own->on_tokens_committed(0, prompt.data(), prompt.size());
            own->on_tokens_committed(0, &tok, 1u);
        }
    }
    // DS41_FIRST_TOKEN_FIRST: first token that the request's own draft state has yet to learn, with the prompt (-1: none).
    int32_t unlearned_first_token = -1;
    ds41::BlockVerifySurvivalEstimator ew_estimator;
    ds41::DsparkMarginIrls margin_irls;             // 6-param online Newton-IRLS margin/conf calibrator
    ds41::AdaptiveWideCopyPolicy wide_copy_policy;  // Kaplan-Meier right-censored adaptive wide-copy policy
    ds41::wide_verify::WideSoloStreak wide_solo_streak{}; // Per-request isolated solo wide-verify ramp
    ds41::wide_verify::WideMultiBackoff wide_multi_backoff{}; // Per-request multi-slot (B>=2) wide-verify backoff
    double smdp_mean_emit = 2.5;                    // causal EWMA mean emitted tokens/step for HJB costates
    double smdp_var_emit  = 2.0;                    // causal EWMA variance of emitted tokens/step
    uint64_t smdp_emit_steps = 0;                   // count of observed decode steps for HJB stats
    ds41::gumbel_top8::WrongPathReuseState wpr_state{}; // Wave 1: stale-row target token recycling (TVD=0)
    ds41::p36c::PrimaryBudget b2_budget{};
    std::unique_ptr<ds41::routing::History> route_history;
    ds41::RequestSpecState spec_state{};            // Per-request isolated BINV=1 speculation state
    // Request-local frozen overlapping forecast accessor (strictly causal, zero cross-slot state).
    const ds41::c1::StepForecastState& frozen_step_forecast() const noexcept {
        return spec_state.frozen_step_forecast;
    }
    ds41::propcal_p19c::PerRequestPropCal5x4 propcal_p19c{};     // per-request causal 5x4 (c_B, c_M)[j][H] (BINV=1)
    ds41::propcal_p19c::PerRequestSamCalibrator sam_cal_p19c{};  // per-request causal Beta SAM calibrator (BINV=1)
    // v0.7 Native Vision: rank-0 encoded image span embeddings [vis_positions.size(), 5120] BF16.
    // Freed immediately once prefill passes vis_positions.back() (zero overhead on text-only!).
    DeviceVisionSlab      vis_embeds;
    std::vector<uint32_t> vis_positions;
    bool                  has_vision = false;
    // DS41_PREFIX_XMODAL: every image span of the prompt (also those inside a reused prefix).
    ds41::prefix_image::Marks images;
    bool                  vision_no_park = false; // image request with DS41_PREFIX_XMODAL=0
    // Per-request constrained JSON-schema grammar controller (inactive / zero overhead by default).
    ds41::grammar::GrammarController grammar;
    // top_p, top_k and min_p. `params` does not hold them: the pass and the drafter work as without them.
    ds41::TokenFilter     filter;
    // A token of the pass is not final before rank 0 has checked it, so nothing may commit or reuse it earlier.
    bool checks_tokens() const noexcept { return grammar.checks(generated) || filter.on(); }
    bool                  stepped = false;
};

