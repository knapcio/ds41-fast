// src/runtime/26b_tp2_prefill_waves.cuh — prefill MoE of one layer in ascending expert waves, for W=1 and W=2
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/26b_tp2_prefill_waves.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// The waves run over the hot set and the two cold banks. Scalar and tensor-core kernels cover both expert widths.
//
// Used with one chunk by run_nvme_offload_moe_routed, with two by the 32K layer-major encoder of two ranks, with up to
// eight by the one of a single rank (28c_tp1_layer_major.cuh), and with up to eight chunks or decoder tails of different
// prompts by the shared pass (28d_shared_prefill.cuh). The routed W2 accumulates into the output in canonical slot order
// over all waves, see ds41_tp2_prefill_wave_lm.cuh.

// DS41_PREFILL_WAVE_TRACE=<file>: a timeline of every wave sweep, one JSON object per line. Measurement only, off with 0.
// h = host time, g = GPU time, both in microseconds since the first mark of the chunk.
struct Ds41Tp4Runtime::Tp2WaveTrace {
    struct Mark { char kind; int layer, wave, bank, count; double host_us; int ev; };
    static constexpr size_t kFlushAt = 32768u;
    ~Tp2WaveTrace() {
        if (file) std::fclose(file);
        for (cudaEvent_t e : events) (void)cudaEventDestroy(e);
    }
    FILE* file = nullptr;
    std::vector<cudaEvent_t> events;
    std::vector<Mark> marks;
    std::string text;
    int used = 0, last_layer = -1;
    uint64_t t0 = 0ULL;
};

void Ds41Tp4Runtime::tp2_trace(char kind, int layer, int wave, int bank, int count, bool gpu) noexcept {
    static const char* path = std::getenv("DS41_PREFILL_WAVE_TRACE");
    if (!path || !*path || std::strcmp(path, "0") == 0) return;
    if (!tp2_wave_trace_) {
        FILE* const f = std::fopen(path, "a");
        if (!f) {
            std::fprintf(stderr, "[ds41_tp2] rank=%d WARNING: DS41_PREFILL_WAVE_TRACE: cannot open %s\n", weights_->rank(), path);
            path = nullptr;
            return;
        }
        tp2_wave_trace_ = std::make_shared<Tp2WaveTrace>();
        tp2_wave_trace_->file = f;
    }
    Tp2WaveTrace& t = *tp2_wave_trace_;
    if (t.marks.size() >= Tp2WaveTrace::kFlushAt) tp2_trace_flush(); // whatever the caller forgets
    const auto next_event = [&]() {
        if (t.used == static_cast<int>(t.events.size())) {
            cudaEvent_t e = nullptr;
            (void)cudaEventCreate(&e);
            t.events.push_back(e);
        }
        return t.used++;
    };
    if (kind == 'A' && layer <= t.last_layer) tp2_trace_flush();
    if (kind == 'A') t.last_layer = layer;
    if (t.marks.empty() && t.used == 0) {
        const int e = next_event();
        (void)cudaEventRecord(t.events[static_cast<size_t>(e)], stream_);
        (void)cudaEventSynchronize(t.events[static_cast<size_t>(e)]);
        t.t0 = ds41::tp2::steady_now_ns();
    }
    Tp2WaveTrace::Mark m{kind, layer, wave, bank, count, static_cast<double>(ds41::tp2::steady_now_ns() - t.t0) * 1e-3, -1};
    if (gpu) {
        m.ev = next_event();
        (void)cudaEventRecord(t.events[static_cast<size_t>(m.ev)], stream_);
    }
    t.marks.push_back(m);
}

void Ds41Tp4Runtime::tp2_trace_forget_events() noexcept { tp2_wave_trace_->events.clear(); }

void Ds41Tp4Runtime::tp2_trace_flush() noexcept {
    if (!tp2_wave_trace_ || !tp2_wave_trace_->file || tp2_wave_trace_->marks.empty()) return;
    Tp2WaveTrace& t = *tp2_wave_trace_;
    (void)cudaStreamSynchronize(stream_);
    std::fprintf(t.file, "{\"chunk\":1}\n");
    for (const auto& m : t.marks) {
        float ms = -1.0f;
        if (m.ev >= 0) (void)cudaEventElapsedTime(&ms, t.events[0], t.events[static_cast<size_t>(m.ev)]);
        std::fprintf(t.file, "{\"k\":\"%c\",\"L\":%d,\"w\":%d,\"b\":%d,\"n\":%d,\"h\":%.1f,\"g\":%.1f}\n", m.kind, m.layer,
                     m.wave, m.bank, m.count, m.host_us, m.ev >= 0 ? static_cast<double>(ms) * 1e3 : -1.0);
    }
    std::fputs(t.text.c_str(), t.file);
    std::fflush(t.file);
    t.text.clear();
    t.marks.clear();
    t.used = 0;
}

// Ends a cross-layer read that nobody adopted. Must run before anything else writes to the banks, which
// includes the demand staging of decode, and before a decode graph is captured or replayed. No-op without a read.
// On false the read failed and the offload is poisoned.
bool Ds41Tp4Runtime::drain_tp2_pf_prestream(std::string* err_out) noexcept {
    if (tp2_pf_stream_.ready()) {
        if (tp2_pf_stream_.drain()) return true;
        poison_nvme_offload();
        if (err_out) *err_out = "NVMe offload: the expert stream of the prefill failed";
        return false;
    }
    if (!tp2_pf_prestream_valid_) return true;
    const bool ok = !tp2_pf_prestream_handle_.in_flight || tp2_prefill_ctrl_.finish_chunk_async(tp2_pf_prestream_handle_);
    tp2_pf_prestream_valid_  = false;
    tp2_pf_prestream_layer_  = -1;
    tp2_pf_prestream_bank_   = 0;
    tp2_pf_prestream_handle_ = ds41::tp2::PrefillBankHandle{};
    if (!ok) {
        poison_nvme_offload();
        if (err_out) *err_out = "NVMe offload: the read ahead of a prefill layer failed";
    }
    return ok;
}

// At the end of every prefill forward, also of one that stops early: no read of the stream is still open, and none of
// them has failed, the unused ones included.
bool Ds41Tp4Runtime::finish_tp2_prefill_reads(std::string* err_out) noexcept {
    if (!tp2_pf_stream_.ready() || tp2_pf_stream_.finish_reads()) return true;
    poison_nvme_offload();
    if (err_out) *err_out = "NVMe offload: a read ahead of the prefill failed";
    return false;
}

// Reads `eids` of `layer` into `bank` in disk order, after the GPU has finished with the bank.
bool Ds41Tp4Runtime::tp2_start_bank_read(int layer, std::vector<uint16_t> eids, int bank,
                                         ds41::tp2::PrefillBankHandle& handle, std::string* err_out) {
    if (eids.empty()) return true;
    const auto l = static_cast<uint32_t>(layer);
    std::sort(eids.begin(), eids.end(), [&](uint16_t a, uint16_t b) noexcept {
        const uint64_t oa = tp2_prefill_ctrl_.expert_file_offset(l, a);
        const uint64_t ob = tp2_prefill_ctrl_.expert_file_offset(l, b);
        return oa != ob ? oa < ob : a < b;
    });
    if (!check_cuda(cudaEventSynchronize(tp2_pf_bank_ev_[bank]), "tp2 wave wait bank", err_out)) return false;
    tp2_trace('q', layer, -1, bank, static_cast<int>(eids.size()), false);
    if (tp2_prefill_ctrl_.start_eids_async(l, eids.data(), static_cast<uint32_t>(eids.size()),
                                           static_cast<uint32_t>(bank), handle)) {
        tp2_trace('r', layer, -1, bank, static_cast<int>(eids.size()), false);
        return true;
    }
    poison_nvme_offload();
    if (err_out) *err_out = "TP=2 cold bank read failed to start at layer " + std::to_string(layer);
    return false;
}

// Reads every cold expert of `layer` in bulk for a sweep of `rows` rows? Then its reads are known before routing.
bool Ds41Tp4Runtime::tp2_bulk_cold(int layer, int rows) const noexcept {
    return !tp2_pf_stream_.ready() && ds41::tp2_wave_lm::env_tp2_prefill_bank0_prestream() && !tp2_expb_byte_offsets_.empty() &&
           ds41::tp2_wave_lm::use_bulk_cold(rows, layer);
}

// The layer whose first bank the sweep of `layer` may read ahead, -1 if none: this forward stops before it or it
// does not read in bulk.
int Ds41Tp4Runtime::tp2_prestream_after(int layer, int rows) const noexcept {
    const int next = layer + 1;
    return next < tp2_pf_end_layer_ && tp2_bulk_cold(next, rows) ? next : -1;
}

// Reads the first bank of `layer` ahead of its routing. The set depends on residency alone, so it is what the
// first bulk wave of that layer asks for. `layer` comes from tp2_prestream_after(), no-op for -1.
bool Ds41Tp4Runtime::tp2_start_prestream(int layer, int bank, std::string* err_out) {
    namespace wl = ds41::tp2_wave_lm;
    if (layer < 0) return true;
    const auto resident = tp2_resident_mask(layer);
    const auto plan = wl::plan_deterministic_bank0_prestream(
        layer, resident.data(), static_cast<int>(tp2_prefill_bank_slots_),
        tp2_expb_disk_slots_.data(), tp2_expb_byte_offsets_.data(),
        tp2_expb_index_.hdr.data_offset, tp2_expb_index_.hdr.blob_stride_bytes);
    if (!plan.valid || !plan.has_work) return true;
    ds41::tp2::PrefillBankHandle handle{};
    if (!tp2_start_bank_read(layer, plan.cold_eids_lba, bank, handle, err_out)) return false;
    tp2_pf_prestream_valid_  = true;
    tp2_pf_prestream_layer_  = layer;
    tp2_pf_prestream_bank_   = bank;
    tp2_pf_prestream_handle_ = std::move(handle);
    return true;
}

std::array<bool, kNumRoutedExperts> Ds41Tp4Runtime::tp2_resident_mask(int layer) const noexcept {
    std::array<bool, kNumRoutedExperts> mask{};
    for (int e = 0; e < kNumRoutedExperts; ++e) {
        mask[static_cast<size_t>(e)] = tp2_slot_table_host_->hot_slot_ptrs[layer][e] != nullptr;
    }
    return mask;
}

// Copies the active experts and the row offsets of the CSR on the device to the host.
bool Ds41Tp4Runtime::tp2_send_chunk_csr(const int32_t* d_num_active, std::string* err_out) {
    return check_cuda(cudaMemcpyAsync(h_tp2_pf_num_active_, d_num_active, sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream_), "tp2 wave copy num_active", err_out) &&
           check_cuda(cudaMemcpyAsync(h_tp2_pf_active_exp_, d_active_exp_, sizeof(Tp2PrefillChunk::active_exp),
                                      cudaMemcpyDeviceToHost, stream_), "tp2 wave copy active_exp", err_out) &&
           check_cuda(cudaMemcpyAsync(h_tp2_pf_expert_offs_, d_expert_offs_, sizeof(Tp2PrefillChunk::expert_offs),
                                      cudaMemcpyDeviceToHost, stream_), "tp2 wave copy expert_offs", err_out) &&
           check_cuda(cudaEventRecord(tp2_pf_csr_ev_, stream_), "tp2 wave record csr", err_out);
}

// Waits for the last tp2_send_chunk_csr(). The bank tables of the previous layer are idle afterwards. What `stream_` got
// behind the copy, such as the shared expert, may still run.
bool Ds41Tp4Runtime::tp2_receive_chunk_csr(Tp2PrefillChunk& chunk, std::string* err_out) {
    if (!check_cuda(cudaEventSynchronize(tp2_pf_csr_ev_), "tp2 wave sync csr", err_out)) return false;
    chunk.n_act = std::clamp(*h_tp2_pf_num_active_, 0, kNumRoutedExperts);
    std::copy_n(h_tp2_pf_active_exp_, kNumRoutedExperts, chunk.active_exp.begin());
    std::copy_n(h_tp2_pf_expert_offs_, kNumRoutedExperts + 1, chunk.expert_offs.begin());
    return true;
}

bool Ds41Tp4Runtime::tp2_read_chunk_csr(const int32_t* d_num_active, Tp2PrefillChunk& chunk, std::string* err_out) {
    return tp2_send_chunk_csr(d_num_active, err_out) && tp2_receive_chunk_csr(chunk, err_out);
}

// Both sides of DS41_TP2_PREFILL_TMA give the same bits, so ranks and chunks may differ.
// `rows` > 0: the launches have so many rows, those of this chunk and of others.
bool Ds41Tp4Runtime::tp2_wave_tma_ok(const Tp2PrefillChunk& c, int rows) const noexcept {
    namespace p24d = ds41::prefill_w1w3_p24d;
    const int I = nvme_spec().inter_per_rank, min_rows = ds41::tp2_prefill_tma::env_min_rows(I);
    const int M = rows > 0 ? rows : c.M;
    // Without a shared expert P24A stores slot 0 as it is, the scalar kernel adds it to +0.
    return tp2_pf_tma_ready_ && c.shared != nullptr && M <= cfg_.max_batch_tokens && p24d::env_w1w3_p43a() &&
           p24d::use_p43a(M, kHiddenSize, I, p24d::env_p24d_mtile_reuse(), p24d::env_w1w3_p24d_grp(), -1, min_rows) &&
           p24d::can_use_w1w3_p24d(M, kHiddenSize, I, true, false, p24d::env_w1w3_p24d_mode() == 0 ? 0 : 1,
                                   reinterpret_cast<uintptr_t>(c.act_fp8), reinterpret_cast<uintptr_t>(c.act_scale),
                                   d_p16a_work_items_ != nullptr && d_p16a_num_work_ != nullptr, p16a_work_cap_);
}

// Whether the chunks of a sweep may share the launches: the tensor-core kernels take the rows of all of them together.
bool Ds41Tp4Runtime::tp2_can_join(const Tp2PrefillChunk* chunks, int n_chunks, int rows) const noexcept {
    if (!tp2_join_on_ || n_chunks < 2) return false;
    const int most = std::min(ds41::tp2_prefill_tma::kJoinRows, cfg_.max_batch_tokens);
    return std::all_of(chunks, chunks + n_chunks, [&](const Tp2PrefillChunk& c) {
        return c.M <= most && tp2_wave_tma_ok(c, std::min(rows, cfg_.max_batch_tokens));
    });
}

// Builds the joined CSR of the chunks in tp2_join_ and in its buffers. tp2_join_.joined stays null if an expert has too
// many rows for one launch. `stream_` has been idle since the last sweep, so the pinned table is free.
bool Ds41Tp4Runtime::tp2_join_chunks(const Tp2PrefillChunk* chunks, int n_chunks, int rows,
                                     const std::function<bool(int)>& bind_csr, std::string* err_out) {
    namespace tma = ds41::tp2_prefill_tma;
    static_assert(kNumRoutedExperts == tma::kExperts && sizeof(tma::JoinFirst) == sizeof(int32_t) * tma::kExperts * tma::kJoinMaxChunks);
    constexpr size_t kOffs = kNumRoutedExperts, kFirst = 2u * kNumRoutedExperts + 1u;
    tma::JoinFirst first{};
    tp2_join_.joined = nullptr;
    if (!tma::plan_join(chunks, n_chunks, tp2_wave_pair_cap(), tp2_join_, first)) return true;
    std::copy_n(tp2_join_.active_exp.data(), kNumRoutedExperts, h_tp2_join_tab_);
    std::copy_n(tp2_join_.expert_offs.data(), kNumRoutedExperts + 1, h_tp2_join_tab_ + kOffs);
    std::memcpy(h_tp2_join_tab_ + kFirst, first.data(), sizeof(first));
    if (!check_cuda(cudaMemcpyAsync(d_tp2_join_tab_, h_tp2_join_tab_, kFirst * sizeof(int32_t) + sizeof(first),
                                    cudaMemcpyHostToDevice, stream_), "tp2 join tables", err_out)) {
        return false;
    }
    tp2_join_rows_ = {};
    for (int s = 0; s < n_chunks; ++s) {
        const Tp2PrefillChunk& c = chunks[s];
        const auto at = static_cast<size_t>(s);
        tp2_join_rows_.act[at]    = c.act_fp8;
        tp2_join_rows_.scale[at]  = c.act_scale;
        tp2_join_rows_.shared[at] = c.shared;
        tp2_join_rows_.out[at]    = c.out;
        tp2_join_rows_.ticket[at] = d_tp2_pf_ticket_ + tp2_ticket_words(c.first_row);
        if (c.n_act == 0) continue;
        if (!bind_csr(s)) return false;
        rt_tp2_join_csr_kernel<<<sm_count_, 512, 0, stream_>>>(
            d_expert_offs_, d_expert_rows_, d_pair_rw_, d_pair_slot_, c.n_act, c.expert_offs[static_cast<size_t>(c.n_act)], s,
            d_tp2_join_tab_ + kFirst + at * kNumRoutedExperts, d_tp2_join_expert_rows_, d_tp2_join_pair_rw_, d_tp2_join_pair_slot_);
        if (!check_cuda(cudaGetLastError(), "tp2 join csr", err_out)) return false;
    }
    tp2_join_.shared = chunks[0].shared;
    tp2_join_.M      = std::min(rows, ds41::prefill_w1w3_p24d::kP43aMaxM);
    tp2_join_.joined = &tp2_join_rows_;
    return true;
}

// Copies the cold experts of a joined wave that many rows use to the borrowed slots, and points `cold` at the copies. The
// reads of the wave are complete, and stream_ runs the copies in front of the kernels of this wave and behind those of
// the wave before, so all waves use the same slots. The bank slot stays taken until the wave is over, as without a copy.
bool Ds41Tp4Runtime::tp2_copy_cold(const std::vector<uint16_t>& cold_eids, int bank,
                                   std::array<const uint8_t*, kNumRoutedExperts>& cold, std::string* err_out) {
    std::array<int, kNumRoutedExperts> rows{};
    for (int i = 0; i < tp2_join_.n_act; ++i) {
        const auto at = static_cast<size_t>(i);
        rows[static_cast<size_t>(tp2_join_.active_exp[at])] = tp2_join_.expert_offs[at + 1] - tp2_join_.expert_offs[at];
    }
    uint16_t eids[kNumRoutedExperts];
    const int n = ds41::tp2_prefill_tma::plan_copies(cold_eids, rows, static_cast<int>(tp2_copy_refs_.size()), eids);
    uint32_t* const d_pool_used = d_tp2_work_ctrs_ + 4 * (1 + bank); // every launch of the wave clears it again
    for (int i = 0; i < n; ++i) {
        uint8_t* const to = tp2_copy_refs_[static_cast<size_t>(i)];
        if (!check_cuda(ds41::tp2_split_moe::launch_tp2_fill_resident_slot(
                            to, cold[eids[i]], static_cast<size_t>(tp2_pool_backing_.slot_bytes), d_pool_used,
                            tp2_gpu_fault_dev_, sm_count_, stream_), "tp2 wave copy cold", err_out)) {
            return false;
        }
        cold[eids[i]] = to;
    }
    return true;
}

// Uploads the tables of one wave. The event of the bank covers the last use of its pinned tables.
bool Ds41Tp4Runtime::tp2_bind_wave(const uint8_t* const* slot_bases, int bank, bool tma, bool scalar,
                                   std::string* err_out) {
    if (!check_cuda(cudaEventSynchronize(tp2_pf_bank_ev_[bank]), "tp2 wave wait tables", err_out)) return false;
    if (scalar) {
        const size_t at = static_cast<size_t>(bank) * kNumRoutedExperts;
        std::copy_n(slot_bases, kNumRoutedExperts, h_tp2_pf_slot_ptrs_ + at);
        if (!check_cuda(cudaMemcpyAsync(d_tp2_pf_slot_ptrs_ + at, h_tp2_pf_slot_ptrs_ + at,
                                        static_cast<size_t>(kNumRoutedExperts) * sizeof(const uint8_t*),
                                        cudaMemcpyHostToDevice, stream_), "tp2 wave slot table", err_out)) {
            return false;
        }
    }
    if (tma) {
        if (!ds41::tp2_prefill_tma::fill_wave_table(slot_bases, tp2_pf_slot_index_,
                                                    tp2_pf_pipe_ ? tp2_pf_pipe_maps_ : tp2_pf_slot_maps_, h_tp2_pf_tma_[bank])) {
            poison_nvme_offload();
            int bad = -1;
            for (int e = 0; e < kNumRoutedExperts && bad < 0; ++e) {
                if (slot_bases[e] && tp2_pf_slot_index_.find(slot_bases[e]) < 0) bad = e;
            }
            std::fprintf(stderr, "[ds41_tp2] rank=%d no tensor map: expert %d, slot %p, bank %d, %d slots, %zu maps\n",
                         weights_->rank(), bad, bad < 0 ? nullptr : static_cast<const void*>(slot_bases[bad]), bank,
                         tp2_pf_slot_index_.size(), tp2_pf_slot_maps_.size());
            if (err_out) *err_out = "TP=2 wave uses an expert slot without a tensor map";
            return false;
        }
        if (!check_cuda(cudaMemcpyAsync(d_tp2_pf_tma_ + bank, h_tp2_pf_tma_ + bank, sizeof(*d_tp2_pf_tma_),
                                        cudaMemcpyHostToDevice, stream_), "tp2 wave tensor maps", err_out)) {
            return false;
        }
    }
    return true;
}

// The experts [ei_begin, ei_begin + ei_count) of one chunk, or of the joined chunks: W1/W3, then W2 into the output if
// `with_w2`. `s` counts the launches of the wave. `only`: no other wave of this chunk exists.
bool Ds41Tp4Runtime::tp2_launch_wave(const Tp2PrefillChunk& c, int s, int ei_begin, int ei_count, int bank,
                                     bool cold, bool only, bool with_w2, std::string* err_out) {
    const int I_rank = nvme_spec().inter_per_rank;
    int32_t* const h_num = h_tp2_pf_num_sub_ + kTp2MaxWaveLaunches * bank + s;
    int32_t* const d_num = d_tp2_pf_num_sub_ + bank;
    uint32_t* const ctrs = d_tp2_work_ctrs_ + 4 * (1 + bank);
    const int32_t* const offs = (c.joined ? d_tp2_join_tab_ + kNumRoutedExperts : d_expert_offs_) + ei_begin;
    const int32_t* const act  = (c.joined ? d_tp2_join_tab_ : d_active_exp_) + ei_begin;
    *h_num = ei_count;
    if (!check_cuda(cudaMemsetAsync(ctrs, 0, 4u * sizeof(uint32_t), stream_), "tp2 wave work_ctrs", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_num, h_num, sizeof(int32_t), cudaMemcpyHostToDevice, stream_),
                    "tp2 wave num_sub", err_out)) {
        return false;
    }

    if (!c.joined && !tp2_wave_tma_ok(c)) {
        const uint8_t** const slots = d_tp2_pf_slot_ptrs_ + static_cast<size_t>(bank) * kNumRoutedExperts;
        return check_cuda(ds41::tp2_split_moe::launch_tp2_prefill_w1w3_slots(
                              c.act_fp8, c.act_scale, d_expert_rows_, d_pair_rw_, offs, act, /*d_ei_map=*/nullptr,
                              d_num, slots, d_moe_act_fp8_, d_moe_act_sc_, ctrs, c.M, kHiddenSize, I_rank, sm_count_, stream_,
                              /*dev_ptr_table=*/true, cold, tp2_gpu_fault_dev_), "tp2 wave w1w3", err_out) &&
               check_cuda(ds41::tp2_split_moe::launch_tp2_prefill_w2_wave_accum_slots(
                              d_moe_act_fp8_, d_moe_act_sc_, offs, act, ei_count, slots, d_expert_rows_, d_pair_slot_,
                              c.shared, c.out, c.M, kHiddenSize, I_rank, sm_count_, stream_,
                              /*dev_ptr_table=*/true, cold, tp2_gpu_fault_dev_), "tp2 wave w2 accum", err_out);
    }

    namespace tma = ds41::tp2_prefill_tma;
    // A cutoff of 0 rows leaves the sparse list empty: this is the M128 tile list of the wave.
    if (with_w2) {
        rt_moe_split_sparse_dense_w1w3_kernel<<<1, kNumRoutedExperts, 0, stream_>>>(
            offs, d_num, 0, tma::kTileRows, tma::kTileCap, d_moe_sparse_ei_, d_moe_num_sparse_,
            d_moe_tile_ei_, d_moe_tile_moff_, d_moe_num_tiles_, nullptr);
    }
    Tp2WaveLaunch w{};
    w.act_fp8     = c.act_fp8;
    w.act_scale   = c.act_scale;
    w.shared      = c.shared;
    w.out         = c.out;
    w.M           = c.M;
    w.inter       = I_rank;
    w.expert_rows = c.joined ? d_tp2_join_expert_rows_ : d_expert_rows_;
    w.pair_rw     = c.joined ? d_tp2_join_pair_rw_ : d_pair_rw_;
    w.pair_slot   = c.joined ? d_tp2_join_pair_slot_ : d_pair_slot_;
    w.expert_offs = offs;
    w.active_exp  = act;
    w.num_active  = d_num;
    w.experts     = ei_count;
    w.pairs       = c.expert_offs[static_cast<size_t>(ei_begin + ei_count)] - c.expert_offs[static_cast<size_t>(ei_begin)];
    w.only        = only;
    w.pipe        = tp2_pf_pipe_;
    w.table       = d_tp2_pf_tma_ + bank;
    w.tile_ei     = d_moe_tile_ei_;
    w.tile_moff   = d_moe_tile_moff_;
    w.num_tiles   = d_moe_num_tiles_;
    w.work_items  = d_p16a_work_items_;
    w.num_work    = d_p16a_num_work_;
    w.work_cap    = p16a_work_cap_;
    // The kernels index the activations by pair. All pairs of one chunk have room, of the joined ones those of a launch.
    // The address of pair 0 can lie in front of the buffer. It is a number here, and the kernels only use it with a pair.
    const size_t skip = c.joined ? static_cast<size_t>(c.expert_offs[static_cast<size_t>(ei_begin)]) * static_cast<size_t>(I_rank) : 0u;
    const auto back = [](uint8_t* p, size_t n) { return reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(p) - n); };
    w.inter_fp8   = back(d_moe_act_fp8_, skip);
    w.inter_scale = back(d_moe_act_sc_, skip / 32u);
    w.joined      = c.joined;
    w.band        = d_moe_out_band_;
    w.ticket      = d_tp2_pf_ticket_ + tp2_ticket_words(c.first_row);
    w.w2_ctr      = ctrs;
    w.sm_count    = sm_count_;
    w.one_fence   = tp2_w2_one_fence_;
    return check_cuda(with_w2 ? launch_tp2_prefill_wave_tma(w, stream_) : launch_tp2_wave_w1w3(w, stream_), "tp2 wave tma", err_out);
}

// DS41_TP2_PREFILL_SEED keeps the cold experts that the prompt uses most. DS41_TP2_PREFILL_SEED_ROWS sets how long the
// prompt has to be. A wide decode step takes the same path and never keeps any below kPrefillSeedMinRows.
bool Ds41Tp4Runtime::tp2_seeds_from(int rows) const noexcept {
    return tp2_prefill_seed_max_ > 0u && (rows >= ds41::tp2_wave_lm::kPrefillSeedMinRows ||
                                          (forward_is_prefill_ && rows >= tp2_prefill_seed_rows_));
}

// Makes a planned expert resident, from the slot `src` that a wave has just used. Runs behind the compute of that wave
// and before the event that frees the slot.
bool Ds41Tp4Runtime::tp2_admit_seed(const ds41::tp2::PrefillAdmitEntry& seed, const uint8_t* src, int bank,
                                    std::string* err_out) {
    uint32_t* const d_pool_used = d_tp2_work_ctrs_ + 4 * (1 + bank); // free again: every launch clears it first
    const bool ok = src != nullptr && tp2_proxy_.admit_prefill_expert(seed, [&](uint8_t* dst_ref) {
        return check_cuda(ds41::tp2_split_moe::launch_tp2_fill_resident_slot(
                              dst_ref, src, static_cast<size_t>(tp2_pool_backing_.slot_bytes), d_pool_used,
                              tp2_gpu_fault_dev_, sm_count_, stream_), "tp2 prefill seed copy", err_out);
    });
    if (ok) return true;
    poison_nvme_offload();
    if (err_out && err_out->empty()) *err_out = "DS41_TP2_PREFILL_SEED admission failed";
    return false;
}

// Before the first prefill chunk that could take the path: do both ranks, with the same settings, for every chunk and
// every layer from now on? It decides how a layer uses the ring. A layer without room for its copies keeps to that, see
// tp2_w2_has_room().
bool Ds41Tp4Runtime::agree_tp2_one_w2(std::string* err_out) {
    namespace ow = ds41::tp2_one_w2;
    if (tp2_one_w2_ != OneW2::Unknown) return true;
    const int min_rows = ow::env_min_rows(), max_rows = cfg_.max_batch_tokens;
    const auto waves_ok = [&](int rows) {
        const Tp2PrefillChunk c{d_act_fp8_, d_act_scale_, d_shared_out_, d_sub_out_, rows};
        return tp2_wave_tma_ok(c);
    };
    const int held = ow::hold_budget(static_cast<int>(tp2_pf_stream_.slot_count()));
    // The shared expert has to be part of the W2 bands on both ranks: its output buffer holds the copies.
    const auto shared_in_bands = [&] {
        for (int layer = cfg_.start_layer; layer < cfg_.end_layer; ++layer) {
            if (!weights_->has_layer(layer)) continue;
            const LayerWeights& w = weights_->layer(layer);
            if (!ds41::prefill_p24a::can_use_w2_p24a_fused_shared(
                    true, ds41::prefill_p24a::env_w2_p24a_fused_shared(), !w.shared_replicated,
                    ds41::prefill_p16b::env_prefill_inband_shared_w2(), false, 0, max_rows, kHiddenSize, w.shared_w1.rows,
                    w.shared_w2.rows, w.shared_w2.cols, reinterpret_cast<uintptr_t>(d_shared_act_fp8_),
                    reinterpret_cast<uintptr_t>(d_shared_act_sc_), reinterpret_cast<uintptr_t>(w.shared_w2.weight),
                    reinterpret_cast<uintptr_t>(w.shared_w2.scale), nvme_spec().inter_per_rank) ||
                ((reinterpret_cast<uintptr_t>(w.shared_w1.weight) | reinterpret_cast<uintptr_t>(w.shared_w3.weight)) & 15u) != 0u) {
                return false;
            }
        }
        return true;
    };
    const char* why = nullptr;
    if (min_rows <= 0 || min_rows > max_rows) why = "off";
    else if (!tp_policy_.one_w2 || !nvme_offload_active_) why = "not two nodes with NVMe offload";
    else if (!ds41::tp2_wave_lm::env_tp2_prefill_eid_wave() || !tp2_pf_stream_.ready()) why = "no expert stream";
    else if (!waves_ok(min_rows) || !waves_ok(max_rows)) why = "no tensor-core waves";
    else if (!ds41::prefill_p24a::env_w2_p24a_enabled() || !env_prefill_opt_enabled()) why = "no banded W2 kernel";
    else if (!shared_in_bands()) why = "the shared expert cannot be part of W2";
    else if (static_cast<int>(tp2_prefill_seed_max_) > held) why = "too few prefill slots";
    else if (!ow::room_for_all(tp2_w2_stash(max_rows).capacity(), tp2_min_residents_)) why = "too few resident experts";
    const uint64_t tag = 0x4f4e4557320000ULL ^ static_cast<uint64_t>(min_rows);
    const auto vote = cluster_vote_ranks(why == nullptr, tag);
    if (!vote.transport_ok) {
        if (err_out) *err_out = "DS41_TP2_PREFILL_ONE_W2: the vote of the ranks failed";
        return false;
    }
    tp2_one_w2_ = vote.accepted ? OneW2::On : OneW2::Off;
    if (min_rows > 0) {
        std::fprintf(stderr, "[ds41_tp2] rank=%d one W2 pass per prefill layer: %s, from %d rows, room for %d copies, %d experts keep their slot\n",
                     weights_->rank(), vote.accepted ? "on" : why ? why : "off, the other rank cannot", min_rows,
                     tp2_w2_stash(max_rows).capacity(), held);
    }
    return true;
}

bool Ds41Tp4Runtime::tp2_one_w2_for(int rows) const noexcept {
    return tp2_one_w2_ == OneW2::On && tp_policy_.one_w2 && nvme_offload_active_ && rows >= ds41::tp2_one_w2::env_min_rows() && rows <= cfg_.max_batch_tokens;
}

ds41::tp2_one_w2::Stash Ds41Tp4Runtime::tp2_w2_stash(int rows) const noexcept {
    namespace ow = ds41::tp2_one_w2;
    const auto part = ow::w2_part(nvme_spec().blob_offsets(), tp2_pool_backing_.blob_compact());
    return ow::plan_stash(reinterpret_cast<uint8_t*>(d_shared_out_), reinterpret_cast<uint8_t*>(d_sub_out_),
                          cfg_.max_batch_tokens, sp_stride(rows), part.stride);
}

// Can the W2 halves of all cold experts of the chunk be kept? A rank decides alone, from what is resident right now.
bool Ds41Tp4Runtime::tp2_w2_has_room(int layer, const Tp2PrefillChunk& chunk) {
    const auto resident = tp2_resident_mask(layer);
    const auto cold = std::count_if(chunk.active_exp.begin(), chunk.active_exp.begin() + chunk.n_act,
                                    [&](int32_t e) { return !resident[static_cast<size_t>(e)]; });
    const int room = ds41::tp2_one_w2::room(weights_->rank(), tp2_w2_stash(chunk.M).capacity());
    if (cold <= room) return true;
    if (!std::exchange(tp2_w2_short_, true)) {
        std::fprintf(stderr, "[ds41_tp2] rank=%d layer %d has %d cold experts and room for %d copies: its waves run W2 too\n",
                     weights_->rank(), layer, static_cast<int>(cold), room);
    }
    return false;
}

// The waves have run W2 with the shared expert in `d_out`. The bands take the rows from d_shared_out_, because they write
// this rank's half into `d_out` in another order.
bool Ds41Tp4Runtime::tp2_w2_from_rows(const float* d_out, int rows, std::string* err_out) {
    tp2_w2_layer_ = {};
    tp2_w2_layer_.in_rows = true;
    return check_cuda(cudaMemcpyAsync(d_shared_out_, d_out, static_cast<size_t>(rows) * kHiddenSize * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream_), "tp2 w2 rows", err_out);
}

// Behind W1/W3 of a wave and before its slots go back: where W2 finds the wave's cold experts `eids`.
bool Ds41Tp4Runtime::tp2_keep_w2(int layer, int rows, const std::vector<uint16_t>& eids, std::string* err_out) {
    namespace ow = ds41::tp2_one_w2;
    const auto raw = nvme_spec().blob_offsets();
    const ow::Stash stash = tp2_w2_stash(rows);
    Tp2W2Copies copies{};
    const auto flush = [&] {
        const bool ok = check_cuda(launch_tp2_copy_w2(copies, sm_count_, stream_), "tp2 copy w2", err_out);
        copies.n = 0;
        return ok;
    };
    for (const uint16_t e : eids) {
        const uint8_t* const slot = tp2_pf_stream_.slot_ref(layer, e);
        if (!slot) return false;
        ow::W2Refs at = ow::refs_in_slot(slot, raw);
        if (!tp2_w2_layer_.hold[e]) {
            uint8_t* const copy = stash.at(tp2_w2_layer_.copies++);
            if (!copy) return false;
            const auto part = ow::w2_part(raw, ds41::tp2::slot_ref_is_compact(slot));
            copies.src[copies.n] = ds41::tp2::slot_ref_address(slot) + part.from;
            copies.dst[copies.n] = copy;
            copies.bytes = part.bytes;
            if (++copies.n == Tp2W2Copies::kMax && !flush()) return false;
            at = ow::refs_in_copy(copy, slot, raw);
        }
        h_tp2_pf_slot_ptrs_[e] = at.w2;
        h_tp2_pf_slot_ptrs_[kNumRoutedExperts + e] = at.s2;
    }
    return flush();
}

// Behind the last band of W2: the seeds become resident, and the slots that W2 has read go back to the stream.
bool Ds41Tp4Runtime::finish_tp2_one_w2(int layer, int rows, std::string* err_out) {
    auto& l = tp2_w2_layer_;
    if (l.cold) {
        const uint64_t id = tp2_pf_stream_.next_id();
        const int bank = static_cast<int>(id & 1u);
        for (const auto& seed : l.seeds) {
            if (!tp2_admit_seed(seed, tp2_pf_stream_.slot_ref(layer, seed.expert_id), bank, err_out)) return false;
        }
        for (const uint16_t e : l.held) tp2_pf_stream_.release_hold(layer, e);
        if (!tp2_pf_stream_.launched(id, 0u, 0u, {}, [&] {
                return check_cuda(cudaEventRecord(tp2_pf_bank_ev_[bank], stream_), "tp2 record w2", err_out);
            })) {
            return false;
        }
    }
    const size_t pairs = static_cast<size_t>(rows) * kTopK, I = static_cast<size_t>(nvme_spec().inter_per_rank);
    if (!check_cuda(ds41::ptx_l2::launch_discard_dead_scratch_l2(d_moe_act_fp8_, pairs * I, stream_), "tp2 discard act_fp8", err_out) ||
        !check_cuda(ds41::ptx_l2::launch_discard_dead_scratch_l2(d_moe_act_sc_, pairs * (I / 32u), stream_), "tp2 discard act_sc", err_out)) {
        return false;
    }
    tp2_trace('Z', layer, 0, 0, l.copies, true);
    if (layer + 1 >= tp2_pf_end_layer_) tp2_trace_flush();
    return true;
}

namespace {
constexpr size_t kTp2GuessPairs    = static_cast<size_t>(ds41::tp2_wave_lm::kGuessRows) * kTopK;
constexpr size_t kTp2GuessBlkBytes = static_cast<size_t>(kCsrParallelBlocks) * kNumRoutedExperts * sizeof(int32_t);
} // namespace

// What init_tp2_prefill_stream() allocates: 840 KiB, nothing without guesses. The host keeps the counts of every chunk
// of a shared sweep.
uint64_t Ds41Tp4Runtime::tp2_guess_bytes() noexcept {
    if (ds41::tp2_wave_lm::env_stream_guess_min() == 0) return 0ULL;
    return kTp2GuessPairs * (sizeof(int32_t) + sizeof(float)) + (1u + kTp2MaxPrefillChunks) * kTp2GuessBlkBytes;
}

// DS41_PREFILL_STREAM (on): both banks become one pool of slots with its own reader thread.
bool Ds41Tp4Runtime::init_tp2_prefill_stream(const ds41::tp2::PrefillBankConfig& banks) {
    ds41::tp2::PrefillStream::Config c{};
    for (uint32_t i = 0u; i < banks.slots_per_bank; ++i) {
        for (uint32_t b = 0u; b < ds41::tp2::kPrefillScratchBanks; ++b) {
            const auto s = banks.slot(b, i);
            c.slots.push_back({s.ptr, s.buf_index});
        }
    }
    c.slot_bytes  = banks.slot_bytes;
    c.arbiter     = &tp2_arbiter_;
    c.file_offset = [this](uint32_t layer, uint16_t e) { return tp2_prefill_ctrl_.expert_file_offset(layer, e); };
    c.wave_done   = [this](uint64_t wave) { return cudaEventQuery(tp2_pf_bank_ev_[wave & 1u]) == cudaSuccess; };
    c.front_done  = [this] { return cudaEventQuery(tp2_pf_front_ev_) != cudaErrorNotReady; };
    if (ds41::tp2_wave_lm::env_stream_guess_min() > 0 && // counted by the memory plan, see tp2_guess_bytes()
        (cudaMalloc(&d_tp2_guess_eids_, kTp2GuessPairs * sizeof(int32_t)) != cudaSuccess ||
         cudaMalloc(&d_tp2_guess_rw_, kTp2GuessPairs * sizeof(float)) != cudaSuccess ||
         cudaMalloc(&d_tp2_guess_blk_, kTp2GuessBlkBytes) != cudaSuccess ||
         cudaHostAlloc(reinterpret_cast<void**>(&h_tp2_guess_blk_), kTp2GuessBlkBytes * kTp2MaxPrefillChunks,
                       cudaHostAllocDefault) != cudaSuccess)) {
        return false;
    }
    int device = 0;
    (void)cudaGetDevice(&device);
    const char* cpu = std::getenv("DS41_PREFILL_STREAM_CPU"); // a big core that nothing else pins to on one or two nodes
    const int pin = cpu && cpu[0] != '\0' ? std::atoi(cpu) : (std::thread::hardware_concurrency() == 20u ? 19 : -1);
    c.on_thread_start = [device, pin] {
        (void)cudaSetDevice(device);
        (void)ds41::tp2::pin_io_thread(pin, 0);
    };
    return tp2_pf_stream_.init(std::move(c), &tp2_prefill_uring_);
}

// The MXFP8 input of the experts back to BF16, each value rounded to FP8. Good enough for a guess.
__global__ void rt_mxfp8_rows_to_bf16_kernel(
    const uint8_t* __restrict__ fp8,    // [rows, H]
    const uint8_t* __restrict__ scale,  // [rows, H / 32]
    __nv_bfloat16* __restrict__ out,    // [rows, H]
    int rows
) {
    const size_t n      = static_cast<size_t>(rows) * (kHiddenSize / 16);
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint4 q = reinterpret_cast<const uint4*>(fp8)[i];
        const float s = dev_ue8m0_to_float(scale[i >> 1]);
        const uint32_t words[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint8_t b = static_cast<uint8_t>(words[k >> 2] >> (8 * (k & 3)));
            out[i * 16u + static_cast<size_t>(k)] = __float2bfloat16(dev_fp8_e4m3_to_float(b) * s);
        }
    }
}

// Counts on the GPU which experts `layer` will probably use: its router on `d_x`, the input of the experts one layer
// before. Behind the top-6 of that layer, whose scores nobody needs any more. The counts travel with the CSR. Several
// chunks that share the next sweep call this one after the other, and their counts add up.
bool Ds41Tp4Runtime::launch_tp2_stream_guess(int layer, const __nv_bfloat16* d_x, int rows,
                                             const __nv_bfloat16* d_norm, const float* d_inv_rms, std::string* err_out,
                                             const uint8_t* d_fp8, const uint8_t* d_scale, __nv_bfloat16* d_decoded) {
    namespace wl = ds41::tp2_wave_lm;
    if (tp2_guess_layer_ != layer) tp2_guess_chunks_ = 0;
    tp2_guess_layer_ = layer;
    if (tp2_guess_chunks_ >= kTp2MaxPrefillChunks || !tp2_pf_stream_.ready() || rows <= 0 || layer >= tp2_pf_end_layer_ ||
        !weights_->has_layer(layer) || wl::env_stream_guess_min() == 0) {
        return true;
    }
    const LayerWeights& w = weights_->layer(layer);
    if (w.ffn_gate_weight.dtype != ds41::pack::DTYPE_BF16 ||
        (d_norm != nullptr && (reinterpret_cast<uintptr_t>(w.ffn_gate_weight.data) & 15u) != 0u)) {
        return true;
    }
    int at = 0;
    for (const auto& s : wl::guess_slices(rows)) {
        if (s.rows == 0) continue;
        float* const raw = d_router_raw_ + static_cast<size_t>(at) * kNumRoutedExperts;
        if (d_norm != nullptr) {
            ds41::prefill_attn_opt::launch_ffn_router_p43b(
                d_x + static_cast<size_t>(s.first) * kHiddenSize, static_cast<const __nv_bfloat16*>(w.ffn_gate_weight.data),
                raw, s.rows, {d_norm, d_inv_rms + s.first, nullptr, nullptr, nullptr, 0}, stream_);
            at += s.rows;
            continue;
        }
        const size_t first = static_cast<size_t>(s.first);
        const __nv_bfloat16* x = d_fp8 ? nullptr : d_x + first * kHiddenSize;
        if (d_fp8) {
            __nv_bfloat16* const out = d_decoded + static_cast<size_t>(at) * kHiddenSize;
            rt_mxfp8_rows_to_bf16_kernel<<<std::min(96, s.rows), 256, 0, stream_>>>(
                d_fp8 + first * kHiddenSize, d_scale + first * (kHiddenSize / 32), out, s.rows);
            x = out;
        }
        if (!check_cuda(launch_linear_dense<false, 2>(x, w.ffn_gate_weight.data, w.ffn_gate_weight.dtype, raw, s.rows,
                                                      kNumRoutedExperts, kHiddenSize, 1.0f, nullptr, stream_),
                        "prefill router guess", err_out)) {
            return false;
        }
        at += s.rows;
    }
    rt_router_topk6_canonical_kernel<<<at, 32, 0, stream_>>>(
        d_router_raw_, w.ffn_gate_bias.data, w.ffn_gate_bias.dtype, d_tp2_guess_eids_, d_tp2_guess_rw_, at);
    rt_moe_pack_csr_hist_kernel<<<kCsrParallelBlocks, 256, 0, stream_>>>(d_tp2_guess_eids_, at * kTopK, d_tp2_guess_blk_);
    constexpr size_t kCounts = static_cast<size_t>(kCsrParallelBlocks) * kNumRoutedExperts;
    int32_t* const h_blk = h_tp2_guess_blk_ + static_cast<size_t>(tp2_guess_chunks_++) * kCounts;
    return check_cuda(cudaMemcpyAsync(h_blk, d_tp2_guess_blk_, kCounts * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_),
                      "prefill guess counts", err_out);
}

// Asks the stream for the experts that `layer` will probably use, before its routing is known. The host has waited for a
// CSR that left behind launch_tp2_stream_guess().
void Ds41Tp4Runtime::tp2_stream_guess(int layer) {
    const int blocks = tp2_guess_layer_ == layer ? tp2_guess_chunks_ * kCsrParallelBlocks : 0;
    tp2_guess_layer_ = -1;
    if (blocks == 0) return;
    const auto resident = tp2_resident_mask(layer);
    const int least = ds41::tp2_wave_lm::env_stream_guess_min();
    std::vector<uint16_t> eids;
    for (int e = 0; e < kNumRoutedExperts; ++e) {
        if (resident[static_cast<size_t>(e)]) continue;
        int n = 0;
        for (int b = 0; b < blocks; ++b) n += h_tp2_guess_blk_[b * kNumRoutedExperts + e];
        if (n >= least) eids.push_back(static_cast<uint16_t>(e));
    }
    tp2_pf_stream_.guess(layer, eids);
}

// `prestream_layer`: the layer whose first bank is read behind the last wave, -1 for none.
// `bulk_cold`: read every cold expert, also those without rows. Then the first wave is known before routing.
// `bind_csr(s)` rebuilds the CSR of chunk s on the device. It may be empty for a single chunk.
bool Ds41Tp4Runtime::run_tp2_prefill_wave_sweep(int layer, int prestream_layer, bool bulk_cold,
                                                Tp2PrefillChunk* chunks, int n_chunks,
                                                const std::function<bool(int)>& bind_csr, std::string* err_out, bool one_w2) {
    namespace wl = ds41::tp2_wave_lm;
    struct DrainOnFailure {
        Ds41Tp4Runtime* rt;
        ~DrainOnFailure() { if (rt) (void)rt->drain_tp2_pf_prestream(); }
    } drain_on_failure{this};
    auto fail = [&](const char* what) {
        poison_nvme_offload();
        if (err_out) *err_out = std::string(what) + " at layer " + std::to_string(layer);
        return false;
    };
    if (n_chunks < 1 || n_chunks > kTp2MaxPrefillChunks || (n_chunks > 1 && !bind_csr)) {
        return fail("TP=2 wave sweep: bad chunk count");
    }

    const auto resident = tp2_resident_mask(layer);
    std::array<bool, kNumRoutedExperts> active{};
    bool any_tma = false, any_scalar = false;
    int rows = 0;
    tp2_pf_pipe_ = true; // one table serves all chunks
    for (int s = 0; s < n_chunks; ++s) {
        Tp2PrefillChunk& c = chunks[s];
        tp2_pf_pipe_ = tp2_pf_pipe_ && c.M >= ds41::tp2_prefill_tma::pipe_min_rows(nvme_spec().inter_per_rank) &&
            ds41::prefill_w1w3_p24d::use_w1w3_pipe(c.M, true, false, w1w3_pipe_ready_, !tp2_pf_pipe_maps_.empty(),
                                                   p16a_work_cap_, sm_count_, nvme_spec().inter_per_rank);
        if (c.M <= 0 || c.M > tp2_sweep_max_rows() - rows) return fail("TP=2 wave sweep: too many rows");
        c.first_row = rows;
        rows += c.M;
        if (!wl::find_wave_csr_slice(c.active_exp.data(), c.n_act, 0, kNumRoutedExperts).valid) {
            return fail("TP=2 wave sweep: active experts are not ascending");
        }
        for (int i = 0; i < c.n_act; ++i) active[static_cast<size_t>(c.active_exp[static_cast<size_t>(i)])] = true;
        (tp2_wave_tma_ok(c) ? any_tma : any_scalar) = true;
    }
    if (one_w2 && (n_chunks != 1 || any_scalar || !tp2_pf_stream_.ready() || tp2_ws_owner_.lent)) { // lent: the stash holds experts
        return fail("TP=2 wave sweep: no single W2 pass");
    }
    const auto plan = wl::plan_ascending_eid_waves(resident, active, static_cast<int>(tp2_prefill_bank_slots_), bulk_cold);
    if (!plan.valid) return fail("TP=2 wave sweep: no plan");
    // A single wave of resident experts adds up in the L2 cache instead, one chunk after the other.
    const bool try_join = !plan.all_hot && tp2_can_join(chunks, n_chunks, rows);
    if (try_join && !tp2_join_chunks(chunks, n_chunks, rows, bind_csr, err_out)) return false;
    const bool joined = try_join && tp2_join_.joined != nullptr;
    if (joined && one_w2) return fail("TP=2 wave sweep: no single W2 pass over joined chunks");
    if (joined) {
        any_tma      = true;
        any_scalar   = false;
        tp2_pf_pipe_ = false; // reads the rows of one chunk only. The wave tables below take the maps of P43A.
    }
    tp2_trace('C', layer, static_cast<int>(plan.waves.size()), rows, plan.total_active_cold, false);
    if (tp2_wave_trace_) {
        std::string& t = tp2_wave_trace_->text;
        t += "{\"k\":\"X\",\"L\":" + std::to_string(layer) + ",\"M\":" + std::to_string(rows) + ",\"res\":\"";
        for (int e = 0; e < kNumRoutedExperts; ++e) t += resident[static_cast<size_t>(e)] ? '1' : '0';
        t += "\",\"pairs\":[";
        std::array<int, kNumRoutedExperts> pairs{};
        for (int s = 0; s < n_chunks; ++s) {
            for (int i = 0; i < chunks[s].n_act; ++i) {
                const auto at = static_cast<size_t>(i);
                pairs[static_cast<size_t>(chunks[s].active_exp[at])] += chunks[s].expert_offs[at + 1] - chunks[s].expert_offs[at];
            }
        }
        for (int e = 0; e < kNumRoutedExperts; ++e) t += (e ? "," : "") + std::to_string(pairs[static_cast<size_t>(e)]);
        t += "]}\n";
    }
    if (forward_is_prefill_) tp2_idle_.note_prompt(static_cast<uint32_t>(layer), active.data(), rows);
    std::vector<ds41::tp2::PrefillAdmitEntry> seeds;
    if (tp2_seeds_from(rows)) {
        const auto l = static_cast<uint32_t>(layer);
        for (int s = 0; s < n_chunks; ++s) {
            tp2_prefill_hist_.record_csr(l, chunks[s].active_exp.data(), chunks[s].expert_offs.data(), chunks[s].n_act);
        }
        const ds41::tp2::PrefillSweepOrder order{active.data(), plan.wave_of_eid.data()};
        tp2_proxy_.plan_prefill_seeds(l, tp2_prefill_hist_, tp2_prefill_seed_max_, order, seeds);
        // In the order of the planned waves, which is the same on both ranks, whatever waves run in the end.
        std::stable_sort(seeds.begin(), seeds.end(), [&](const auto& a, const auto& b) noexcept {
            return plan.wave_of_eid[a.expert_id] < plan.wave_of_eid[b.expert_id];
        });
    }
    if (one_w2) {
        // The host copy of this table is free: the CSR of this layer came behind the W2 of the last one.
        tp2_w2_layer_ = {};
        std::fill_n(h_tp2_pf_slot_ptrs_, 2 * kNumRoutedExperts, nullptr);
        for (size_t e = 0u; e < active.size(); ++e) {
            if (!active[e] || !resident[e]) continue;
            const auto at = ds41::tp2_one_w2::refs_in_slot(tp2_slot_table_host_->hot_slot_ptrs[layer][e], nvme_spec().blob_offsets());
            h_tp2_pf_slot_ptrs_[e] = at.w2;
            h_tp2_pf_slot_ptrs_[kNumRoutedExperts + e] = at.s2;
        }
        tp2_w2_layer_.seeds.swap(seeds); // they replace experts that W2 still reads, see finish_tp2_one_w2()
    }
    // Slot 5 of the last sweep returned every ticket to zero, unless that sweep failed halfway.
    if (any_tma && !one_w2 && !check_cuda(cudaMemsetAsync(d_tp2_pf_ticket_, 0,
                                               tp2_ticket_words(rows) * sizeof(uint32_t), stream_), "tp2 wave tickets", err_out)) {
        return false;
    }

    const bool stream = tp2_pf_stream_.ready();
    const auto test_fault = wl::test_prefill_read_fault(weights_->rank(), layer, layer + 1 >= tp2_pf_end_layer_, rows);
    if (test_fault != wl::TestReadFault::None) {
        std::fprintf(stderr, "[ds41_tp2] rank=%d DS41_TEST_PREFILL_READ_FAULT: %s read of layer %d fails now\n", weights_->rank(),
                     test_fault == wl::TestReadFault::Needed ? "a needed" : "an unused", layer);
        if (test_fault == wl::TestReadFault::Needed) {
            if (stream) tp2_pf_stream_.fail_next_read();
            else        tp2_prefill_uring_.force_fault(ds41::tp2::NvmeFaultCode::IoError);
        }
    }
    const auto cold_slot = [&](int bank, uint16_t e) -> const uint8_t* {
        return stream ? tp2_pf_stream_.slot_ref(layer, e) : tp2_prefill_ctrl_.bank_expert_ptr(static_cast<uint32_t>(bank), e);
    };
    size_t seeded = 0u;
    std::array<const uint8_t*, kNumRoutedExperts> cold{};
    wl::Tp2WaveEffectivePtrTables tables{};
    // `record` marks the end of the wave on the GPU.
    auto run_wave_then = [&](const wl::AscendingEidWave& wave, int bank, bool only, const auto& record) -> bool {
        tp2_trace('S', layer, wave.wave_idx, bank, wave.num_active(), true);
        if (!wave.active_eids.empty()) {
            cold.fill(nullptr);
            for (const uint16_t e : wave.active_cold_eids) {
                cold[e] = cold_slot(bank, e);
            }
            if (joined && !tp2_copy_refs_.empty() && !tp2_copy_cold(wave.active_cold_eids, bank, cold, err_out)) return false;
            if (!wl::build_wave_effective_ptrs(wave, nvme_spec().blob_offsets(), tp2_slot_table_host_->hot_slot_ptrs[layer],
                                               cold.data(), tables)) {
                return fail("TP=2 wave sweep: an active expert has no slot");
            }
            if (!tp2_bind_wave(tables.slot_bases.data(), bank, any_tma, any_scalar, err_out)) return false;
        }
        const bool cold_wave = !wave.active_cold_eids.empty();
        if (joined) {
            const auto part = wl::find_wave_csr_slice(tp2_join_.active_exp.data(), tp2_join_.n_act, wave.e_lo, wave.e_hi);
            for (int at = part.ei_begin, end = at + part.ei_count, k = 0; at < end; ++k) {
                const int n = ds41::tp2_prefill_tma::join_experts(tp2_join_.expert_offs.data(), at, end, tp2_wave_pair_cap());
                if (!tp2_launch_wave(tp2_join_, k, at, n, bank, cold_wave, /*only=*/false, /*with_w2=*/true, err_out)) return false;
                at += n;
            }
        }
        for (int s = 0; !joined && s < n_chunks; ++s) {
            const auto part = wl::find_wave_csr_slice(chunks[s].active_exp.data(), chunks[s].n_act, wave.e_lo, wave.e_hi);
            if (part.ei_count == 0) continue;
            if (bind_csr && !bind_csr(s)) return false;
            if (!tp2_launch_wave(chunks[s], s, part.ei_begin, part.ei_count, bank, cold_wave,
                                 only, /*with_w2=*/!one_w2, err_out)) {
                return false;
            }
        }
        if (one_w2 && !tp2_keep_w2(layer, rows, wave.active_cold_eids, err_out)) return fail("TP=2 wave sweep: W2 has no room");
        tp2_trace('E', layer, wave.wave_idx, bank, wave.num_active_cold(), true);
        // The expert that a seed replaces belongs to the same planned wave or to an earlier one, so that wave is over.
        for (; seeded < seeds.size(); ++seeded) {
            const auto& seed = seeds[seeded];
            if (plan.waves[static_cast<size_t>(plan.wave_of_eid[seed.expert_id])].e_hi > wave.e_hi) break;
            if (!tp2_admit_seed(seed, cold_slot(bank, seed.expert_id), bank, err_out)) return false;
            if (stream) tp2_pf_stream_.release_hold(layer, seed.expert_id);
        }
        return record();
    };
    auto run_wave = [&](const wl::AscendingEidWave& wave, int bank, bool only) -> bool {
        return run_wave_then(wave, bank, only, [&] {
            return check_cuda(cudaEventRecord(tp2_pf_bank_ev_[bank], stream_), "tp2 wave record bank", err_out);
        });
    };

    const auto upload_w2_table = [&] {
        return !one_w2 || check_cuda(cudaMemcpyAsync(d_tp2_pf_slot_ptrs_, h_tp2_pf_slot_ptrs_,
                                                     2u * static_cast<size_t>(kNumRoutedExperts) * sizeof(const uint8_t*),
                                                     cudaMemcpyHostToDevice, stream_), "tp2 w2 table", err_out);
    };

    if (stream) {
        std::vector<uint16_t> needed, held;
        for (const auto& wave : plan.waves) {
            needed.insert(needed.end(), wave.active_cold_eids.begin(), wave.active_cold_eids.end());
        }
        if (one_w2) {
            auto& l = tp2_w2_layer_;
            l.cold = !needed.empty();
            const auto hold = [&](uint16_t e) {
                if (!std::exchange(l.hold[e], true)) l.held.push_back(e);
            };
            for (const auto& s : l.seeds) hold(static_cast<uint16_t>(s.expert_id));
            const auto budget = static_cast<size_t>(ds41::tp2_one_w2::hold_budget(static_cast<int>(tp2_pf_stream_.slot_count())));
            for (size_t i = needed.size(); i > 0u && l.held.size() < budget; --i) hold(needed[i - 1u]);
        }
        tp2_pf_stream_.begin_layer(layer, needed);
        tp2_stream_guess(layer + 1);
        const ds41::tp2::StreamWaveRule rule = wl::stream_wave_rule(static_cast<int>(tp2_prefill_bank_slots_));
        int e_lo = 0, idx = 0;
        for (size_t at = 0u; at < needed.size(); ++idx) {
            tp2_trace('w', layer, idx, 0, 0, false);
            const size_t n = tp2_pf_stream_.next_wave(at, rule);
            if (n == 0u) return fail("TP=2 cold expert stream failed");
            tp2_trace('d', layer, idx, 0, static_cast<int>(n), false);
            const bool last = at + n == needed.size();
            const int e_hi = last ? kNumRoutedExperts : needed[at + n];
            const uint64_t id = tp2_pf_stream_.next_id();
            const int table = static_cast<int>(id & 1u);
            const bool ok = run_wave_then(wl::make_eid_wave(resident, active, idx, e_lo, e_hi), table, last && idx == 0, [&] {
                if (one_w2) held = tp2_w2_layer_.held;
                else held.clear();
                for (size_t i = seeded; i < seeds.size(); ++i) held.push_back(static_cast<uint16_t>(seeds[i].expert_id));
                return tp2_pf_stream_.launched(id, at, n, held, [&] {
                    return check_cuda(cudaEventRecord(tp2_pf_bank_ev_[table], stream_), "tp2 stream record wave", err_out);
                });
            });
            if (!ok) return false;
            at += n;
            e_lo = e_hi;
        }
        if (tp2_wave_trace_) {
            const auto t = tp2_pf_stream_.stats();
            tp2_wave_trace_->text += "{\"k\":\"T\",\"L\":" + std::to_string(layer) + ",\"read\":" + std::to_string(t.read) +
                ",\"guessed\":" + std::to_string(t.guessed) + ",\"used\":" + std::to_string(t.guess_used) +
                ",\"dropped\":" + std::to_string(t.dropped) + ",\"evicted\":" + std::to_string(t.evicted) +
                ",\"wait_ms\":" + std::to_string(static_cast<double>(t.wait_ns) * 1e-6) +
                ",\"busy_ms\":" + std::to_string(static_cast<double>(t.busy_ns) * 1e-6) +
                ",\"full_ms\":" + std::to_string(static_cast<double>(t.full_ns) * 1e-6) + "}\n";
        }
        if (test_fault == wl::TestReadFault::Unused) {
            uint16_t e = 0u;
            while (std::binary_search(needed.begin(), needed.end(), e)) ++e;
            std::fprintf(stderr, "[ds41_tp2] rank=%d the unused read of expert %d is %s\n", weights_->rank(), static_cast<int>(e),
                         tp2_pf_stream_.start_unused_read_that_fails(layer, e) ? "on the drive" : "NOT started");
        }
        if (!plan.all_hot) {
            if (!upload_w2_table()) return false;
            drain_on_failure.rt = nullptr;
            return true;
        }
    }

    if (plan.all_hot) {
        if (!stream && !drain_tp2_pf_prestream(err_out)) return false;
        // Before the launches: the read of the next layer hides behind the compute of this one.
        if (!tp2_start_prestream(prestream_layer, /*bank=*/0, err_out)) return false;
        for (const auto& wave : plan.waves) {
            if (!run_wave(wave, 0, true)) return false;
        }
        if (!upload_w2_table()) return false;
        for (int s = 0; s < n_chunks && !one_w2; ++s) {
            const Tp2PrefillChunk& c = chunks[s];
            if (c.n_act > 0 || !c.shared || c.shared == c.out) continue;
            if (!check_cuda(cudaMemcpyAsync(c.out, c.shared, static_cast<size_t>(c.M) * kHiddenSize * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream_), "tp2 wave shared copy", err_out)) {
                return false;
            }
        }
        drain_on_failure.rt = nullptr;
        return true;
    }

    std::array<ds41::tp2::PrefillBankHandle, 2> reads{};
    struct FinishReads {
        ds41::tp2::PrefillColdBankController& ctrl;
        std::array<ds41::tp2::PrefillBankHandle, 2>& reads;
        ~FinishReads() {
            for (auto& h : reads) {
                if (h.in_flight) (void)ctrl.finish_chunk_async(h);
            }
        }
    } finish_reads{tp2_prefill_ctrl_, reads};

    int first_bank = 0;
    if (tp2_pf_prestream_valid_ && tp2_pf_prestream_layer_ == layer &&
        wl::prestream_matches_cold_eids(tp2_pf_prestream_handle_.eids, plan.waves[0].cold_eids)) {
        first_bank = tp2_pf_prestream_bank_ & 1; // the banks alternate from here
        reads[static_cast<size_t>(first_bank)] = std::move(tp2_pf_prestream_handle_);
        tp2_pf_prestream_handle_ = ds41::tp2::PrefillBankHandle{};
        (void)drain_tp2_pf_prestream(); // only resets the state, the handle is ours now
    } else {
        if (!drain_tp2_pf_prestream(err_out) ||
            !tp2_start_bank_read(layer, plan.waves[0].cold_eids, 0, reads[0], err_out)) return false;
    }
    const int num_waves = static_cast<int>(plan.waves.size());
    for (int w = 0; w < num_waves; ++w) {
        const int bank = first_bank ^ (w & 1), next = bank ^ 1;
        tp2_trace('w', layer, w, bank, 0, false);
        if (!tp2_prefill_ctrl_.finish_chunk_async(reads[static_cast<size_t>(bank)])) {
            return fail("TP=2 cold bank read failed");
        }
        tp2_trace('d', layer, w, bank, 0, false);
        const bool started = w + 1 < num_waves
            ? tp2_start_bank_read(layer, plan.waves[static_cast<size_t>(w + 1)].cold_eids, next,
                                  reads[static_cast<size_t>(next)], err_out)
            : tp2_start_prestream(prestream_layer, next, err_out);
        if (!started || !run_wave(plan.waves[static_cast<size_t>(w)], bank, num_waves == 1)) return false;
    }
    drain_on_failure.rt = nullptr;
    return true;
}

// Tensor maps of every expert slot, encoded once. Another expert width or any failure leaves the scalar kernels in place.
bool Ds41Tp4Runtime::init_tp2_prefill_tma(const std::array<uint32_t, ds41::tp2::kNumLayers>& caps) {
    namespace tma = ds41::tp2_prefill_tma;
    using ds41::prefill_moe_tma::encode_tma_2d_u8_raw;
    static_assert(sizeof(tma::TensorMapBytes) == sizeof(CUtensorMap) && alignof(tma::TensorMapBytes) >= alignof(CUtensorMap));
    const int I = nvme_spec().inter_per_rank;
    if (!tma::enabled_for(I)) return false;
    const auto off = [&](const char* why) {
        std::fprintf(stderr, "[ds41_tp2] rank=%d WARNING: prefill uses the slower scalar kernels, %s\n", weights_->rank(), why);
        (void)cudaGetLastError();
        return false;
    };
    if (!p24d_smem_ok_) return off("the W1/W3 kernels have no shared memory");
    if (!p24a_smem_ok_) return off("the W2 kernels have no shared memory");
    if (!d_moe_out_band_ || !d_moe_sparse_ei_ || !d_moe_num_sparse_ || !d_moe_tile_ei_ || !d_moe_tile_moff_ || !d_moe_num_tiles_) {
        return off("a scratch buffer is missing");
    }
    const auto raw = nvme_spec().blob_offsets();
    if (init_tp2_wave_w2(I) != cudaSuccess) return off("the W2 wave kernels have no shared memory");
    tp2_w2_one_fence_ = ds41::prefill_p24a::env_w2_one_fence();
    tp2_w2_hints_ = ds41::tp2_one_w2::env_hints() && tp2_w2_one_fence_ && I == tma::kInter;
    if (tp2_w2_hints_ && init_tp2_w2_hints() != cudaSuccess) return off("the W2 kernel with hints has no shared memory");
    if (tp2_w2_hints_) std::fprintf(stderr, "[ds41_tp2] rank=%d the single W2 pass gives L2 hints\n", weights_->rank());
    tma::SlotIndex& index = tp2_pf_slot_index_;
    index.clear(raw);
    bool ok = true;
    const auto slots_of = [&](const ds41::tp2::Tp2HostNumaSlab& s) {
        return static_cast<uint32_t>(s.requested_bytes() / tp2_pool_backing_.slot_bytes);
    };
    const bool blob_compact = tp2_pool_backing_.blob_compact();
    const auto add = [&](const ds41::tp2::Tp2HostNumaSlab& s) {
        ok = ok && (!s || index.add_slab(s.bytes_ptr(), slots_of(s), blob_compact));
    };
    for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
        if (tp2_resident_cuda_ptrs_[l]) {
            ok = ok && index.add_slab(tp2_resident_cuda_ptrs_[l], caps[l], tp2_pool_backing_.resident_form_compact());
        }
        for (const auto& slab : tp2_resident_slabs_[l]) add(slab);
    }
    if (!tp2_ws_slots_.empty()) {
        for (const auto& r : tp2_ws_regions_) {
            ok = ok && index.add_slab(reinterpret_cast<const uint8_t*>(r.first), r.slots, tp2_pool_backing_.resident_form_compact());
        }
    }
    add(tp2_staging_slab_);
    for (const auto& slab : tp2_prefill_bank_slabs_) add(slab);
    if (!ok) return off("the expert slabs overlap or are misaligned");

    const auto encode_all = [&](std::vector<tma::TensorMapBytes>& maps, uint32_t box_bytes, auto swizzle) {
        maps.assign(2u * static_cast<size_t>(index.size()), tma::TensorMapBytes{});
        return index.for_each([&](int32_t i, const uint8_t* slot) {
            const auto encode = [&](size_t at, size_t off) {
                CUtensorMap map{};
                if (!encode_tma_2d_u8_raw(map, slot + off, kHiddenSize / 2, I, kHiddenSize / 2, box_bytes, tma::kW1w3Rows,
                                          swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
                    return false;
                }
                std::memcpy(maps[at].bytes, &map, sizeof(map));
                return true;
            };
            const size_t at = 2u * static_cast<size_t>(i);
            return encode(at, raw.off_w1) && encode(at + 1u, raw.off_w3);
        });
    };
    if (!encode_all(tp2_pf_slot_maps_, 64u, CU_TENSOR_MAP_SWIZZLE_64B)) return off("a tensor map could not be encoded");
    if (tma::env_pipe(I) && (!w1w3_pipe_ready_ || !encode_all(tp2_pf_pipe_maps_, 32u, CU_TENSOR_MAP_SWIZZLE_32B))) {
        tp2_pf_pipe_maps_.clear();
        std::fprintf(stderr, "[ds41_tp2] rank=%d DS41_TP2_PREFILL_PIPE=1: not active, needs DS41_PREFILL_W1W3_PIPE=1 and its kernel\n",
                     weights_->rank());
    }
    tp2_min_residents_ = static_cast<int>(*std::min_element(caps.begin(), caps.end()));
    const size_t ticket_bytes = tp2_ticket_words(tp2_sweep_max_rows()) * sizeof(uint32_t);
    ok = cudaHostAlloc(reinterpret_cast<void**>(&h_tp2_pf_tma_), 2u * sizeof(tma::WaveTable), cudaHostAllocDefault) == cudaSuccess &&
         cudaMalloc(reinterpret_cast<void**>(&d_tp2_pf_tma_), 2u * sizeof(tma::WaveTable)) == cudaSuccess &&
         cudaMalloc(reinterpret_cast<void**>(&d_tp2_pf_ticket_), ticket_bytes) == cudaSuccess;
    if (!ok) return off("its tables could not be allocated");
    tp2_join_on_ = tma::join_from_env(weights_->world_size()) && init_tp2_join();
    return true;
}

// The kernels and tables of DS41_PREFILL_JOIN_CHUNKS. After a failure every chunk has its own launches, same bits.
bool Ds41Tp4Runtime::init_tp2_join() {
    const size_t pairs = static_cast<size_t>(tp2_sweep_max_rows()) * kTopK;
    const size_t tab   = ds41::tp2_prefill_tma::kJoinTabWords * sizeof(int32_t);
    if (init_tp2_join_kernels(nvme_spec().inter_per_rank) == cudaSuccess &&
        cudaHostAlloc(reinterpret_cast<void**>(&h_tp2_join_tab_), tab, cudaHostAllocDefault) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&d_tp2_join_tab_), tab) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&d_tp2_join_expert_rows_), pairs * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&d_tp2_join_pair_rw_), pairs * sizeof(float)) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&d_tp2_join_pair_slot_), pairs) == cudaSuccess) {
        return true;
    }
    (void)cudaGetLastError();
    const auto drop = [](auto*& p, auto free) { if (p) (void)free(p); p = nullptr; };
    drop(h_tp2_join_tab_, cudaFreeHost);
    drop(d_tp2_join_tab_, cudaFree);
    drop(d_tp2_join_expert_rows_, cudaFree);
    drop(d_tp2_join_pair_rw_, cudaFree);
    drop(d_tp2_join_pair_slot_, cudaFree);
    std::fprintf(stderr, "[ds41_tp2] rank=%d WARNING: DS41_PREFILL_JOIN_CHUNKS is off, its kernels or tables failed\n",
                 weights_->rank());
    return false;
}
