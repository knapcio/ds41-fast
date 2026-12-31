// src/runtime/28d_shared_prefill.cuh — prefill chunks of several prompts with one pass over the experts, NVMe offload
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/28d_shared_prefill.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// Plan and order are in ds41_shared_prefill.hpp. Every part is a plain forward_tokens() on its own stack. In front of the
// routed experts of a layer it calls share_wait_for_experts(), which gives the thread back to forward_tokens_shared().
// When all parts of a layer wait there, one run_tp2_prefill_wave_sweep() computes their experts. One rank also runs a
// single chunk this way if a running answer needs a stop between two layers (DS41_DECODE_SHARE).
//
// Exactness: a part issues the launches of a run on its own, with the same rows, on the same data.
//   - Buffers that are live while a part waits are its own (SharePart::visit). The runtime's pointers change with it.
//   - All other buffers are scratch between two waits. DS41_PREFILL_SLICE_TEST=2 fills them with junk at every turn.
//   - Members that steer the dispatch change with the part as well (ShareState).
//   - The sweep adds the experts of a row in ascending order for every split into waves.

static_assert(ds41::shared_prefill::kMinCut == ds41::prefill_slice::kMinCutLayer &&
              ds41::shared_prefill::kFirstLender == ds41::prefill_slice::kMaxCutLayer);

// Members that steer the dispatch of a chunk and that its forward_tokens() sets before its first layer or on the way.
struct Ds41Tp4Runtime::ShareState {
    static auto refs(Ds41Tp4Runtime& r) noexcept {
        return std::tie(r.inline_win_p0_, r.force_prefill_class_active_, r.forward_is_prefill_, r.vis_chunk_active_,
                        r.bos_chunk_active_, r.d_bos_row_mask_cur_,
                        r.l20_cap_, r.c4_local_topk_ptr_, r.c4_local_topk_n_ptr_, r.c4_local_topk_l0_, r.c4_local_topk_m_sp_,
                        r.c4_local_topk_src_layer_, r.c4_local_cand_blk_ptr_, r.c4_local_cand_cnt_ptr_,
                        r.c4_local_cand_l0_, r.c4_local_cand_m_sp_, r.c4_local_cand_valid_,
                        r.c4_dec_cqsp64_local_idx_mask_, r.c4_dec_cqsp64_local_cand_ok_);
    }
    template <class... T> static std::tuple<T...> values(const std::tuple<T&...>& t) { return std::tuple<T...>(t); }
};

struct Ds41Tp4Runtime::SharePart {
    static constexpr size_t kAlign = ds41::tp1_lm::kBufferAlign;

    SharedPrefillPart                       in;
    ds41::prefill_slice::Coroutine          co;
    Tp2PrefillChunk                         chunk{}; // input and output of the experts it waits for
    int                                     layer = INT_MAX;
    int                                     end_layer = 0;
    std::vector<void*>                      ptr;     // the other side of every pointer in visit()
    uint8_t*                                act_fp8   = nullptr;
    uint8_t*                                act_scale = nullptr;
    __nv_bfloat16*                          h4_b      = nullptr; // first rows of the shared d_h4_b_, if visit() leaves it out
    int                                     h4_b_rows = 0;
    std::string                             err;

    // Kernels may write whole tiles, so a buffer ends on one.
    static int padded_rows(const Ds41Tp4Runtime& r, int rows) noexcept {
        return std::min((rows + 127) / 128 * 128, (r.cfg_.max_batch_tokens + 3) / 4 * 4) + 8;
    }

    // f(pointer, bytes) for every buffer that belongs to a part. bytes = 0: the part uses the one of the runtime, but
    // forward_tokens() moves the pointer (CedRowView) or lets it point into another buffer.
    template <class Rt, class F>
    static void visit(Rt& r, int rows, F&& f) {
        const size_t n = static_cast<size_t>(padded_rows(r, rows)), i32 = sizeof(int32_t), f32 = sizeof(float);
        const size_t pairs = n * kTopK, h = kHiddenSize, bf16 = sizeof(__nv_bfloat16);
        const size_t sp = static_cast<size_t>(r.sp_stride(static_cast<int>(n))) + 8u; // rows of one rank
        const size_t all = static_cast<size_t>(r.cfg_.max_batch_tokens) + 8u; // the mHC banks of a cyclic tail
        for (auto* p : {&r.d_slot_ids_, &r.d_token_ids_, &r.d_positions_, &r.d_tap_slot_dst_, &r.d_cand_count_,
                        &r.d_comp_topk_n_, &r.d_comp_pair_even_, &r.d_comp_save_even_}) {
            f(*p, n * i32);
        }
        f(r.d_batch_win_prev_, n * kSwaWindow * i32);
        f(r.d_comp_topk_, n * kIndexTopK * i32);
        f(r.d_cand_blocks_, n * kCandidateTopKBlocks * i32);
        // mHC
        f(r.d_pre_mix_a_, n * kHcMult * f32);
        f(r.d_pre_mix_b_, n * kHcMult * f32);
        f(r.d_hc_mixes_, n * 24u * f32);
        f(r.d_hc_post_, all * kHcMult * f32);
        f(r.d_hc_comb_, all * 16u * f32);
        f(r.d_mhc_rsqrt_, n * f32);
        f(r.d_mhc_rsqrt_b_, n * f32);
        // Without a sharded prefill the streams wait in d_h4_b_ for the experts, with it in d_h4_a_.
        const bool h4b = r.share_owns_h4b(rows);
        f(r.d_h4_a_, h4b ? 0u : n * kHcMult * h * bf16);
        f(r.d_h4_b_, h4b ? n * kHcMult * h * bf16 : 0u); // always an entry: borrow() expects the same number for every part
        f(r.d_sub_out_bf16_, h4b ? 0u : sp * h * bf16);
        f(r.d_sub_out_, n * h * f32); // shared expert, then the sum of the routed ones
        f(r.d_shared_out_, 0u);
        f(r.d_x_norm_, 0u);
        f(r.d_act_fp8_, 0u);
        f(r.d_act_scale_, 0u);
        // Router and its CSR
        f(r.d_router_eids_, pairs * i32);
        f(r.d_router_rw_, pairs * f32);
        f(r.d_active_exp_, kNumRoutedExperts * i32);
        f(r.d_expert_offs_, (kNumRoutedExperts + 1) * i32);
        f(r.d_num_active_, i32);
        f(r.d_expert_rows_, pairs * i32);
        f(r.d_pair_rw_, pairs * f32);
        f(r.d_tok_to_pairs_, pairs * i32);
        f(r.d_pair_slot_, pairs);
        // Rows and candidates of a cyclic tail
        f(r.d_c4_slot_sp_, sp * i32);
        f(r.d_c4_pos_sp_, sp * i32);
        f(r.d_c4_local_topk_, sp * kIndexTopK * i32);
        f(r.d_c4_local_topk_n_, sp * i32);
        f(r.d_c4_cblk_sp_, sp * kCandidateTopKBlocks * i32);
        f(r.d_c4_ccnt_sp_, sp * i32);
        // Taps of the last rows for the drafter
        f(r.d_dspark_seed_taps_, static_cast<size_t>(kSwaWindow) * static_cast<size_t>(r.dspark_num_taps_) * h * bf16);
    }

    using State = decltype(ShareState::values(ShareState::refs(std::declval<Ds41Tp4Runtime&>())));
    State state; // the other side of ShareState

    SharePart(Ds41Tp4Runtime& r, const SharedPrefillPart& part) : in(part), state(ShareState::values(ShareState::refs(r))) {
        // What forward_tokens() finds when it starts.
        visit(r, in.M, [&](auto*& member, size_t) { ptr.push_back(member); });
        h4_b_rows = r.share_owns_h4b(in.M) ? 0 : std::min(in.M, ds41::tp1_lm::kDecoderTailRows);
    }

    // Changes the runtime over to this part, and back.
    void swap(Ds41Tp4Runtime& r) noexcept {
        size_t i = 0u;
        visit(r, in.M, [&](auto*& member, size_t) {
            void* const mine = ptr[i];
            ptr[i++] = const_cast<void*>(static_cast<const void*>(member));
            member = static_cast<std::remove_reference_t<decltype(member)>>(mine);
        });
        auto live = ShareState::refs(r);
        const State before = ShareState::values(live);
        live = state;
        state = before;
        // What the last indexer resolved is in buffers that all parts use. The kernels then resolve it themselves.
        r.topk_phys_resolved_src_   = -1;
        r.cqsp64_phys_resolved_src_ = -1;
        r.p15k_phys_topk_ptr_       = nullptr;
        r.p15k_phys_resolved_src_   = -1;
        r.c4_phys_src_layer_        = -1;
    }

    // Sizes of the memory that a part of `rows` rows borrows: act_fp8, act_scale, h4_b, then those of visit().
    static void append_bytes(const Ds41Tp4Runtime& r, int rows, std::vector<size_t>& bytes) {
        const auto add = [&](size_t b) { bytes.push_back((b + kAlign - 1u) / kAlign * kAlign); };
        const size_t n = static_cast<size_t>(padded_rows(r, rows));
        add(n * kHiddenSize);
        add(n * (kHiddenSize / 32));
        add(r.share_owns_h4b(rows) ? 0u : static_cast<size_t>(std::min(rows, ds41::tp1_lm::kDecoderTailRows)) *
                                              kHcMult * kHiddenSize * sizeof(__nv_bfloat16));
        visit(r, rows, [&](const auto* member, size_t b) { add(member != nullptr ? b : 0u); });
    }
    // `at[i]` is the address of bytes[i] of append_bytes(), null for an empty one.
    void take(uint8_t* const* at) noexcept {
        act_fp8   = at[0];
        act_scale = at[1];
        h4_b      = reinterpret_cast<__nv_bfloat16*>(at[2]);
        for (size_t i = 0u; i < ptr.size(); ++i) {
            if (at[3u + i] != nullptr) ptr[i] = at[3u + i];
        }
    }
};

bool Ds41Tp4Runtime::share_wait_for_experts(int layer, const uint8_t* d_act_fp8, const uint8_t* d_act_scale,
                                            bool run_shared, float* out, int M, std::string* err_out) {
    SharePart& p = *share_part_;
    const auto fail = [&](const char* what) {
        if (err_out) *err_out = std::string("shared prefill: ") + what + " at layer " + std::to_string(layer);
        return false;
    };
    if (M <= 0 || M > p.in.M || (run_shared && d_shared_out_ != out)) return fail("unexpected rows");
    // d_h4_b_ is scratch of the other parts unless this part has its own.
    const int h4b_rows = share_owns_h4b(p.in.M) ? 0 : share_h4b_rows_;
    if (h4b_rows < 0 || h4b_rows > p.h4_b_rows) return fail("no room for the mHC streams");
    const size_t h4b_bytes = static_cast<size_t>(h4b_rows) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16);
    const size_t act = static_cast<size_t>(M) * kHiddenSize;
    const auto copy = [&](void* to, const void* from, size_t bytes, const char* what) {
        return bytes == 0u || check_cuda(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, stream_), what, err_out);
    };
    // The next attention writes d_act_fp8_.
    if (!prefill_join_streams_to_main(err_out) ||
        !copy(p.act_fp8, d_act_fp8, act, "shared prefill act_fp8") ||
        !copy(p.act_scale, d_act_scale, act / 32u, "shared prefill act_scale") ||
        !copy(p.h4_b, d_h4_b_, h4b_bytes, "shared prefill save mHC")) {
        return false;
    }
    p.chunk           = Tp2PrefillChunk{};
    p.chunk.act_fp8   = p.act_fp8;
    p.chunk.act_scale = p.act_scale;
    p.chunk.shared    = run_shared ? out : nullptr;
    p.chunk.out       = out;
    p.chunk.M         = M;
    p.layer           = layer;
    {
        TcDecodeGemvSuspendGuard suspend_env_guard;
        if (!p.co.yield()) return fail("stopped");
    }
    return copy(d_h4_b_, p.h4_b, h4b_bytes, "shared prefill restore mHC");
}

// Why these chunks have to run one after the other, null if they can share the sweeps.
const char* Ds41Tp4Runtime::share_reject_reason(const std::vector<SharedPrefillPart>& parts) const {
    if (static_cast<int>(parts.size()) > share_most_parts() || !nvme_offload_active_) return "switched off";
    if (!ds41::tp2_wave_lm::env_tp2_prefill_eid_wave() || tp2_prefill_bank_slots_ == 0u) return "no wave sweep";
    if (!cfg_.run_embed || cfg_.start_layer != 0 || cfg_.end_layer != kNumLayers) return "partial model";
    if (op_prof_ != nullptr) return "operator profile";
    // A chunk alone may have image rows, or follow a cached prefix: forward_tokens() takes both over before it first waits.
    const bool alone  = parts.size() == 1u;
    const bool images = vision_enabled_ && (pending_vision_inject_.num_embeds > 0u || pending_vision_class_);
    if (images && !alone) return "image rows";
    if (pending_force_prefill_class_) return "forced class";
    if (kv_pool_.has_active_fork()) return "fork";
    for (int l = 0; l < kNumLayers; ++l) {
        if (glp_post_layer_active(l) || glp_hc_fold_layer_active(l)) return "GLP";
        if (!mhc_onthefly_fp32_ && d_hc_ffn_hilo_[l] == nullptr) return "no split mHC weights";
    }
    int rows = 0;
    std::vector<int32_t> slots;
    for (size_t s = 0u; s < parts.size(); ++s) {
        const SharedPrefillPart& p = parts[s];
        // The next chunk of the prompt before it. In every layer its rows come behind those of that chunk, as alone. It
        // starts on a new KV page, so the index keys that the chunk before it still reads in the decoder stay the same.
        const bool next_chunk = s > 0u && p.slot_ids[0] == parts[s - 1u].slot_ids[0];
        if (next_chunk && (p.positions[0] != parts[s - 1u].positions[parts[s - 1u].M - 1] + 1 ||
                           p.positions[0] % ds41::prefix_resume::kGranule != 0)) {
            return "chunks of one prompt that do not follow each other";
        }
        // Up to 1,024 rows forward_tokens() takes the prefill kernels only with BINV=1 and without an image.
        const bool short_tail = (next_chunk || alone) && !images && p.M >= 2 && env_batch_invariant_exact() > 0 &&
                                static_cast<uint32_t>(p.positions[p.M - 1]) + 1u == p.prompt_total_len;
        if ((p.M < ds41::shared_prefill::kMinRows && !short_tail) || p.M > cfg_.max_batch_tokens) return "rows of a chunk";
        rows += p.M;
        for (int m = 1; m < p.M; ++m) {
            if (p.slot_ids[m] != p.slot_ids[0] || p.positions[m] != p.positions[0] + m) return "not one run of rows";
        }
        if (!next_chunk && std::find(slots.begin(), slots.end(), p.slot_ids[0]) != slots.end()) return "two chunks of one slot";
        slots.push_back(p.slot_ids[0]);
        if (!alone && kv_pool_.resume_redirect_armed(p.slot_ids[0])) return "resume";
        const ForwardOutput* o = p.out;
        if (o == nullptr || o->keep_full_logits || o->h_local_logits_out != nullptr || o->h_streams4_bf16_out != nullptr ||
            o->h_final_hidden_bf16_out != nullptr || (!o->skip_lm_head && !o->lm_head_last_row_only)) {
            return "diagnostic output";
        }
        // A shard whose mHC streams wait in d_h4_b_ would need all of its rows there.
        if (!share_owns_h4b(p.M) &&
            (!env_prefill_mhc_skip_h4b() || !env_prefill_mhc_p13e() || env_prefill_mhc64() ||
             !comm_.w2_direct_mr_enabled || d_sub_out_band_bf16_ == nullptr || d_sub_out_bf16_ == nullptr)) {
            return "mHC path";
        }
        // The two halves of the mHC scratch need the padded rows, or a layer keeps its streams in d_h4_b_ after all.
        if (!share_owns_h4b(p.M) && sp_pad(p.M) > cfg_.max_batch_tokens) return "padded rows of a shard";
    }
    return rows > tp2_sweep_max_rows() ? "too many rows" : nullptr;
}

int Ds41Tp4Runtime::shared_prefill_fit(const std::vector<int>& rows) const {
    if (share_most_parts() < 2 || kv_pool_.has_active_fork()) return 0;
    const auto lendable = tp1_lm_lendable(ds41::shared_prefill::kFirstLender);
    for (size_t n = std::min(rows.size(), static_cast<size_t>(share_most_parts())); n >= 1u; --n) {
        std::vector<size_t> bytes;
        for (size_t s = 0u; s < n; ++s) SharePart::append_bytes(*this, rows[s], bytes);
        std::array<uint32_t, kNumLayers> slots{};
        std::vector<ds41::tp1_lm::Place> at;
        if (ds41::tp1_lm::place_ranges(bytes, tp2_pool_backing_.resident_slot_stride(), lendable,
                                       ds41::shared_prefill::kFirstLender, slots, at)) {
            return static_cast<int>(n);
        }
    }
    return 0;
}

struct Ds41Tp4Runtime::ShareOps {
    Ds41Tp4Runtime&                         rt;
    std::string*                            err_out;
    std::vector<std::unique_ptr<SharePart>> parts;
    int                                     max_rows = 0;
    int                                     bound    = -1;    // whose buffers the runtime uses, -1 = its own
    std::array<uint32_t, kNumLayers>        slots{};          // the loan, from plan()
    std::vector<size_t>                     bytes;
    std::vector<ds41::tp1_lm::Place>        at;
    bool                                    lent     = false;
    bool                                    engram   = false; // this pass has to end the Engram prefetch
    bool                                    tails    = false; // the cut mask counts from L20 (shared_prefill::next_cut)

    ~ShareOps() {
        stop();
        if (engram && rt.engram_.finish_prefetch) rt.engram_.finish_prefetch();
        (void)give_back(nullptr);
    }

    SharePart& part(int s) const noexcept { return *parts[static_cast<size_t>(s)]; }
    int        layer(int s) const noexcept { return part(s).layer; }

    void bind(int s) noexcept {
        if (s == bound) return;
        if (bound >= 0) part(bound).swap(rt);
        bound = s;
        if (bound >= 0) part(bound).swap(rt);
    }

    // Finds room for the buffers. Changes nothing outside of this struct. False: there is not enough.
    bool plan() {
        bytes.clear();
        for (const auto& p : parts) SharePart::append_bytes(rt, p->in.M, bytes);
        return ds41::tp1_lm::place_ranges(bytes, rt.tp2_pool_backing_.resident_slot_stride(),
                                          rt.tp1_lm_lendable(ds41::shared_prefill::kFirstLender),
                                          ds41::shared_prefill::kFirstLender, slots, at);
    }
    // What the ranks compare: the chunks and the slots of plan().
    uint64_t tag() const {
        std::vector<int> work{static_cast<int>(parts.size())};
        for (const auto& p : parts) work.insert(work.end(), {p->in.M, p->in.slot_ids[0], p->in.positions[0]});
        return ds41::tp1_lm::agreement_tag(work, slots);
    }

    // Takes the slots of plan() and hands out the buffers. False: nothing has changed.
    bool borrow() {
        if (!rt.tp2_proxy_.lend_resident_slots(slots)) return false;
        lent = true;
        const uint64_t stride = rt.tp2_pool_backing_.resident_slot_stride();
        std::vector<uint8_t*> ptr(bytes.size(), nullptr);
        for (size_t i = 0u; i < bytes.size(); ++i) {
            if (bytes[i] == 0u) continue;
            const auto l = static_cast<uint32_t>(at[i].layer);
            const uint32_t slot = rt.tp2_cache_dir_.layer(l).base_cap(); // without the loan
            ptr[i] = rt.tp2_pool_backing_.fixed_slot_address(l, slot) + at[i].offset;
        }
        const size_t each = bytes.size() / parts.size(); // append_bytes() adds the same number of entries for every part
        for (size_t s = 0u; s < parts.size(); ++s) parts[s]->take(ptr.data() + s * each);
        const uint64_t n = ++rt.share_passes_;
        if (n == 1ULL || (n & (n - 1ULL)) == 0ULL) {
            uint64_t total = 0ULL, rows = 0ULL;
            for (const uint32_t c : slots) total += c;
            for (const auto& p : parts) rows += static_cast<uint64_t>(p->in.M);
            std::fprintf(stderr, "[ds41_share] pass %llu: %zu chunks, %llu rows, %llu MiB borrowed from resident slots\n",
                         static_cast<unsigned long long>(n), parts.size(), static_cast<unsigned long long>(rows),
                         static_cast<unsigned long long>((total * stride) >> 20));
        }
        return true;
    }

    // Waits for the GPU, then gives the slots back. They stay out of the cache if the wait fails.
    bool give_back(std::string* err) {
        if (!lent) return true;
        if (!rt.rejoin_aux_stream_checked(err, "shared prefill aux join") ||
            !check_cuda(cudaStreamSynchronize(rt.stream_), "shared prefill release", err)) {
            rt.poison_nvme_offload();
            rt.mark_teardown_quarantined();
            return false;
        }
        rt.tp2_proxy_.return_resident_slots();
        lent = false;
        return true;
    }

    // Reads the rows of Engram layer kEngramLayers[li] for part s, or of the next Engram layer if s is behind the last
    // part. One layer of one part at a time, so the prefetch buffers of a single chunk are enough.
    void prefetch_engram(int li, int s) {
        if (s == static_cast<int>(parts.size())) {
            ++li;
            s = 0;
        }
        if (li >= kNumEngramLayers || !rt.engram_.start_prefetch_layer) return;
        const auto& in = part(s).in;
        engram |= rt.engram_.start_prefetch_layer(kEngramLayers[li], in.slot_ids, in.token_ids, in.positions, in.M);
    }

    // Part s up to the routed experts of its next layer, or to its end.
    bool run(int s) {
        using State = ds41::prefill_slice::Coroutine::State;
        SharePart& p = part(s);
        const bool start = !p.co.suspended();
        if ((rt.prefill_slice_test_ & ds41::prefill_slice::kTestPoison) != 0) {
            bind(-1);
            if (!rt.poison_prefill_dead_scratch(max_rows, err_out)) return false;
        }
        bind(s);
        rt.share_part_ = &p;
        if (!start) rt.tp2_pf_end_layer_ = p.end_layer; // the sweep has the largest one
        const State st = start ? p.co.start([this, &p]() {
            return rt.forward_tokens(p.in.slot_ids, p.in.token_ids, p.in.positions, p.in.M, p.in.sample_params, p.in.out,
                                     nullptr, nullptr, &p.err, p.in.prompt_total_len);
        }) : p.co.resume();
        rt.share_part_ = nullptr;
        if (start) p.end_layer = rt.tp2_pf_end_layer_;
        bind(-1);
        if (st == State::Done) {
            p.layer = INT_MAX;
            if (!p.co.result() && err_out) *err_out = p.err;
            return p.co.result();
        }
        // The row metadata went through the one pinned staging buffer of forward_tokens().
        if (start && !check_cuda(cudaStreamSynchronize(rt.stream_), "shared prefill row metadata", err_out)) return false;
        // All rows of this part are on their way to the GPU. The next read hides behind its attention.
        for (int li = 0; li < kNumEngramLayers; ++li) {
            if (p.layer == kEngramLayers[li]) prefetch_engram(li, s + 1);
        }
        return true;
    }

    bool sweep(int l, const std::vector<int>& ids) {
        TcDecodeGemvScopeGuard tc_gemv_guard(rt.freeze_tc_decode_gemv(), rt.tc_decode_gemv_, rt.batch_invariant_exact_);
        if (!rt.tp2_quiesce_decode(err_out)) return false;
        std::vector<Tp2PrefillChunk> chunks;
        int rows = 0;
        rt.tp2_pf_end_layer_ = 0;
        for (const int s : ids) {
            SharePart& p = part(s);
            bind(s);
            if (!rt.tp2_read_chunk_csr(rt.d_num_active_, p.chunk, err_out)) return false;
            chunks.push_back(p.chunk);
            rows += p.chunk.M;
            rt.tp2_pf_end_layer_ = std::max(rt.tp2_pf_end_layer_, p.end_layer);
        }
        const auto bind_part = [&](int k) {
            bind(ids[static_cast<size_t>(k)]);
            return true;
        };
        (void)bind_part(0);
        struct ClearCopies {
            std::vector<uint8_t*>* refs = nullptr;
            ~ClearCopies() { if (refs) refs->clear(); }
        } clear;
        if (rt.tp2_shared_copy_range_.begin && rt.tp2_join_on_ && rt.tp2_copy_refs_.empty()) {
            clear.refs = &rt.tp2_copy_refs_;
            ds41::tp2_prefill_tma::shared_copy_refs(l, rows, rt.tp2_ws_owner_, rt.tp2_shared_copy_range_,
                rt.tp2_ws_slots_, rt.tp2_pf_slot_index_, rt.tp2_pool_backing_.resident_slot_stride(), rt.tp2_copy_slots_, *clear.refs);
        }
        const bool ok = rt.run_tp2_prefill_wave_sweep(l, rt.tp2_prestream_after(l, rows), rt.tp2_bulk_cold(l, rows),
                                                      chunks.data(), static_cast<int>(chunks.size()), bind_part, err_out);
        bind(-1);
        return ok;
    }

    // A running reply gets its turn here. Everything the parts still need is in their own buffers.
    bool between(int l) {
        if (!rt.prefill_slice_due(tails ? l - kNumEncoderLayers : l)) return true;
        tails = l >= kNumEncoderLayers;
        return rt.prefill_slice_point(l, max_rows, {}, err_out);
    }

    // Ends the parts that still wait. They unwind without any launch that the other rank would have to match.
    void stop() noexcept {
        rt.share_part_ = nullptr;
        bind(-1);
        if (std::none_of(parts.begin(), parts.end(), [](const auto& p) { return p->co.suspended(); })) return;
        if (!rt.prefill_slice_abandoning_) {
            if (rt.comm_.abort_transport) rt.comm_.abort_transport();
            else if (rt.comm_.poison_ring) rt.comm_.poison_ring();
        }
        const bool abandoning = std::exchange(rt.prefill_slice_abandoning_, true);
        for (int s = 0; s < static_cast<int>(parts.size()); ++s) {
            if (!part(s).co.suspended()) continue;
            bind(s);
            rt.share_part_ = &part(s);
            part(s).co.abort();
            rt.share_part_ = nullptr;
        }
        bind(-1);
        rt.prefill_slice_abandoning_ = abandoning;
    }
};

bool Ds41Tp4Runtime::forward_tokens_shared(const std::vector<SharedPrefillPart>& in, std::string* err_out) {
    int max_rows = 0;
    for (const auto& p : in) {
        if (!initialized_ || !p.slot_ids || !p.token_ids || !p.positions || p.M <= 0 || p.M > cfg_.max_batch_tokens ||
            p.slot_ids[0] < 0 || p.slot_ids[0] >= cfg_.max_slots) {
            if (err_out) *err_out = "Invalid forward_tokens_shared arguments";
            return false;
        }
        max_rows = std::max(max_rows, p.M);
    }
    // From the first KV row on, a failure leaves slots that no later pass may read.
    const auto fail = [&]() {
        (void)drain_tp2_pf_prestream();
        for (cudaStream_t s : {s_mhc_, s_early_, s_aux_, s_promo_, s_w2_, comm_stream_, stream_}) {
            if (s != nullptr && cudaStreamSynchronize(s) != cudaSuccess) mark_teardown_quarantined();
        }
        for (const auto& p : in) {
            record_host_slot_fault(p.slot_ids[0]);
            (void)kv_pool_.reset_slot(p.slot_ids[0]);
        }
        return false;
    };
    const auto one_by_one = [&](const char* reason) {
        // The command of a shared pass does not tell the other rank. Only a guard: today two ranks share a pass only between
        // two requests, and then nobody is alone.
        if (weights_->world_size() > 1) tp2_alone_ = false;
        const uint64_t n = ++share_fallbacks_;
        if (n <= 3ULL || (n & (n - 1ULL)) == 0ULL) {
            std::fprintf(stderr, "[ds41_share] %zu chunks run one after the other: %s (count=%llu)\n",
                         in.size(), reason, static_cast<unsigned long long>(n));
        }
        const auto drop_events = [&] { destroy_prefill_slice_events(); }; // every stream is idle here
        return ds41::shared_prefill::one_by_one(prefill_slice_cuts_, static_cast<int>(in.size()), drop_events, [&](int s) {
            const auto& p = in[static_cast<size_t>(s)];
            return forward_tokens(p.slot_ids, p.token_ids, p.positions, p.M, p.sample_params, p.out, nullptr, nullptr,
                                  err_out, p.prompt_total_len) || (s == 0 ? false : fail());
        });
    };

    // The checks of forward_tokens() before the first launch.
    if (c1_moe_pdl_redasync_fatal_ || mhc_recovery_fatal_ || teardown_quarantined() || nvme_offload_is_faulted()) {
        if (err_out) *err_out = "Runtime faulted before a shared prefill (fail-closed)";
        return false;
    }
    if (aux_stream_drain_failed_ && !rejoin_aux_stream_checked(err_out, "shared prefill entry")) return false;
    if ((async_ckpt_faulted_ || async_ckpt_fsm_.active) && !finish_pending_async_checkpoint(err_out)) return false;
    // The parts use the whole workspace in turn, and a layer lends slots only without a loan of its own.
    if (!tp2_ws_claim(ds41::tp2_ws::kAllRows, err_out)) return false;
    const Tp2WsPass ws_pass(*this, ds41::tp2_ws::kAllRows);
    if (has_pending_dspark_seed()) {
        TcDecodeGemvScopeGuard tc_gemv_guard(freeze_tc_decode_gemv(), tc_decode_gemv_, batch_invariant_exact_);
        if (!flush_pending_dspark_seed(err_out)) return false;
    }
    // Nothing may read or fill a resident slot while the slots change hands.
    if (!drain_tp2_pf_prestream(err_out) || !tp2_quiesce_decode(err_out)) return false;
    for (cudaStream_t s : {s_mhc_, s_early_, s_aux_, s_promo_, comm_stream_, stream_}) {
        if (s != nullptr && !check_cuda(cudaStreamSynchronize(s), "idle before a shared prefill", err_out)) return false;
    }

    const char* reason = share_reject_reason(in);
    ShareOps ops{*this, err_out, {}, max_rows};
    if (reason == nullptr && !ensure_prefill_slice_events(err_out)) reason = "no events";
    if (reason == nullptr) {
        for (const auto& p : in) ops.parts.push_back(std::make_unique<SharePart>(*this, p));
        if (!ops.plan()) reason = "no slots to borrow";
    }
    // Both ranks have to go the same way, and lend the same slots.
    const auto loan = ds41::shared_prefill::take_loan(
        weights_->world_size(), reason == nullptr, reason == nullptr ? ops.tag() : 0ULL,
        [&](bool planned, uint64_t tag) { return cluster_vote_ranks(planned, tag); }, [&] { return ops.borrow(); });
    if (loan == ds41::shared_prefill::LoanResult::Failed) {
        if (err_out) *err_out = "shared prefill: the ranks could not agree on the slots to lend";
        return false;
    }
    if (loan == ds41::shared_prefill::LoanResult::Declined) return one_by_one(reason ? reason : "another rank declined");

    ops.prefetch_engram(0, 0); // loads behind layer 0
    if (!ds41::shared_prefill::run_pass(ops, static_cast<int>(in.size()))) {
        ops.stop();
        return fail();
    }
    if (!drain_tp2_pf_prestream(err_out) || !ops.give_back(err_out) || nvme_offload_is_faulted()) {
        if (err_out && err_out->empty()) *err_out = "NVMe fault during a shared prefill";
        return fail();
    }
    return true;
}
