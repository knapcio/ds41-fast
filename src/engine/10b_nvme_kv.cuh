// src/engine/10b_nvme_kv.cuh — NVMe tier of the prefix cache (DS41_NVME_KV): spill and restore of
// parked slots. Rank 0 decides and broadcasts CMD_NVME_KV; every rank uses its own file.
#ifndef DS41_ENGINE_TU
#error "src/engine/10b_nvme_kv.cuh must only be included from src/ds41_engine.cu"
#endif
namespace nvk = ds41::nvme_kv;

inline uint64_t nvme_kv_cmd_namespace(const ds41_engine_t* engine, const WireNvmeKvCmd& c) noexcept {
    return (c.reserved & kNvmeKvFlagStockNs) != 0u
        ? ds41::glp::kStockCacheNamespaceId
        : engine->cache_namespace_id;
}

// The stored byte stream of slot positions [0, len): hash chain, tokens, snapshot arrays, KV and
// index pages. Used in both directions; the snapshot vectors already have their final size.
inline bool nvme_kv_segments(ds41_engine_t* engine, int32_t slot, int32_t len, std::vector<uint64_t>& chain,
                             int32_t* tokens, ds41::runtime::SlotStateCheckpoint* snap, nvk::SegmentList* out) {
    auto& pool = engine->tp4_runtime.kv_pool();
    out->add(chain.data(), chain.size() * sizeof(uint64_t), false);
    out->add(tokens, static_cast<size_t>(len) * sizeof(int32_t), false);
    if (snap) {
        out->add(snap->win_ring_bf16.data(), snap->win_ring_bf16.size() * 2u, false);
        out->add(snap->carry_ckv.data(), snap->carry_ckv.size() * 4u, false);
        out->add(snap->carry_cscore.data(), snap->carry_cscore.size() * 4u, false);
        out->add(snap->taps_bf16.data(), snap->taps_bf16.size() * 2u, false);
        out->add(snap->last_hidden_bf16.data(), snap->last_hidden_bf16.size() * 2u, false);
        out->add(snap->dspark_win_kv_bf16.data(), snap->dspark_win_kv_bf16.size() * 2u, false);
    }
    constexpr size_t kv_page = static_cast<size_t>(ds41::kv_layout::kKvPageTokens) * ds41::kKvEntryBytes;
    constexpr size_t idx_page = sizeof(ds41::longctx::PackedIndexPage);
    for (int src = 0; src < ds41::kNumKvSources; ++src) {
        const int pages = ds41::kv_layout::kv_pages_for_entries(static_cast<size_t>(len / ds41::kKvCompressRatios[src]));
        const auto& tbl = pool.slot_page_table(slot, src);
        if (pages > static_cast<int>(tbl.size())) return false;
        for (int i = 0; i < pages; ++i) {
            const int32_t pg = tbl[static_cast<size_t>(i)];
            if (pg < 0 || pg >= pool.total_pages()) return false;
            out->add(pool.d_comp_kv_fp4_pool() + static_cast<size_t>(pg) * kv_page, kv_page, true);
        }
        for (int i = 0; i < pages; ++i) {
            out->add(pool.d_idx_k_packed_pool() + tbl[static_cast<size_t>(i)], idx_page, true);
        }
    }
    return true;
}

// A record holds token ids but no image identity, and a restored slot has no image spans. Slots whose
// prompt has images (DS41_PREFIX_XMODAL) are therefore never stored: all placeholders look alike.
inline bool nvme_kv_slot_has_images(const ds41_engine_t* engine, int32_t slot) {
    const size_t s = static_cast<size_t>(slot);
    return slot >= 0 && s < engine->slot_images.size() && !engine->slot_images[s].empty();
}

inline bool nvme_kv_sha256_file(const std::string& path, nvk::Digest* out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    ds41::kv_l2::Sha256 h;
    std::vector<uint8_t> buf(1u << 20);
    size_t n = 0, total = 0;
    while ((n = std::fread(buf.data(), 1u, buf.size(), f)) > 0u) { h.update(buf.data(), n); total += n; }
    const bool ok = std::ferror(f) == 0 && total > 0u;
    std::fclose(f);
    *out = h.finish();
    return ok;
}

// Everything that can change the stored bytes or their meaning. Strict on purpose: any other
// DS41_* setting than the tier's own (and the launch id) also empties the file.
inline bool nvme_kv_identity(ds41_engine_t* engine, nvk::Digest* out, std::string* err) {
    ds41::kv_l2::Sha256 h;
    auto str = [&](const std::string& s) { h.update_le64(s.size()); h.update(s.data(), s.size()); };
    auto u64 = [&](uint64_t v) { h.update_le64(v); };
    str("ds41 nvme kv identity v1");
    const auto& pool = engine->tp4_runtime.kv_pool();
    for (uint64_t v : {static_cast<uint64_t>(nvk::kFormatVersion), static_cast<uint64_t>(sizeof(nvk::RecordMeta)),
                       static_cast<uint64_t>(nvk::kBlockBytes), static_cast<uint64_t>(ds41::kv_layout::kKvPageTokens),
                       static_cast<uint64_t>(ds41::kKvEntryBytes), static_cast<uint64_t>(sizeof(ds41::longctx::PackedIndexPage)),
                       static_cast<uint64_t>(ds41::kNumKvSources), static_cast<uint64_t>(ds41::kSwaWindow),
                       static_cast<uint64_t>(ds41::kHeadDim), static_cast<uint64_t>(ds41::kHiddenSize),
                       static_cast<uint64_t>(pool.num_layers()), static_cast<uint64_t>(pool.packed_only() ? 1 : 0),
                       static_cast<uint64_t>(engine->cfg.rank), static_cast<uint64_t>(engine->cfg.world_size),
                       static_cast<uint64_t>(engine->max_prefill_chunk), static_cast<uint64_t>(engine->vision_enabled ? 1 : 0),
                       engine->startup_digest, engine->cache_namespace_id,
                       engine->tp4_runtime.dspark_override_digest_u64()}) u64(v);
    for (int r : ds41::kKvCompressRatios) u64(static_cast<uint64_t>(r));
    const auto th = engine->tp4_runtime.prefix_resume_dispatch_thresholds();
    u64(static_cast<uint64_t>(th.sp_min_m));
    u64(static_cast<uint64_t>(th.pp_min_m));
    if (engine->glp_file.enabled) h.update(engine->glp_file.effective_digest.data(), engine->glp_file.effective_digest.size());

    Dl_info di{};
    nvk::Digest lib{};
    if (::dladdr(reinterpret_cast<const void*>(&ds41_engine_create), &di) == 0 || !di.dli_fname ||
        !nvme_kv_sha256_file(di.dli_fname, &lib)) { *err = "cannot hash the engine library"; return false; }
    h.update(lib.data(), lib.size());
    const auto& hdr = engine->vmm_loader.header();
    h.update(hdr.checkpoint_sha256, sizeof(hdr.checkpoint_sha256));
    u64(engine->vmm_loader.num_tensors());
    u64(engine->vmm_loader.payload_bytes());
    struct stat st{};
    if (!engine->cfg.pack_path || ::stat(engine->cfg.pack_path, &st) != 0) { *err = "cannot stat the pack"; return false; }
    u64(static_cast<uint64_t>(st.st_size));
    u64(static_cast<uint64_t>(st.st_mtim.tv_sec));
    u64(static_cast<uint64_t>(st.st_mtim.tv_nsec));
    std::vector<std::string> env;
    for (char** e = ::environ; e && *e; ++e) {
        const std::string s(*e);
        if (s.rfind("DS41_", 0) == 0 && s.rfind("DS41_NVME_KV", 0) != 0 && s.rfind("DS41_LAUNCH_GEN_ID=", 0) != 0 &&
            (engine->kv_vmm_enabled || s.rfind("DS41_KV_VMM", 0) != 0)) env.push_back(s);
    }
    std::sort(env.begin(), env.end());
    for (const auto& s : env) str(s);
    *out = h.finish();
    return true;
}

// End of ds41_engine_create, on every rank when DS41_NVME_KV=1 (the setting is part of the startup
// agreement). Never fails the boot for a local problem: one vote turns the tier off on all ranks.
// Returns false only if the vote transport failed.
inline bool nvme_kv_open(ds41_engine_t* engine) {
    std::unique_ptr<NvmeKvState> tier;
    std::string err, fresh;
    char err_buf[256]{};
    const bool ok = [&]() noexcept { try {
        tier = std::make_unique<NvmeKvState>();
        tier->cfg = nvk::TierConfig::from_env();
        if (!engine->prefix_park_enabled) { err = "needs DS41_PREFIX_PARK=1"; return false; }
        if (!engine->tp4_runtime.kv_pool().packed_only()) { err = "needs DS41_KV_PACKED_ONLY=1"; return false; }
        if (tier->cfg.dir.empty()) { err = "no directory (DS41_NVME_KV_DIR or HOME)"; return false; }
        nvk::Digest id{};
        if (!nvme_kv_identity(engine, &id, &err)) return false;
        auto store = std::make_shared<nvk::Store>();
        nvk::StoreConfig sc;
        sc.dir = tier->cfg.dir;
        sc.rank = engine->cfg.rank;
        sc.file_bytes = tier->cfg.file_bytes;
        sc.min_free_bytes = tier->cfg.min_free_bytes;
        sc.ttl_s = tier->cfg.ttl_s;
        if (!store->open(sc, id, &err, &fresh)) return false;
        void* host = nullptr;
        if (cudaHostAlloc(&host, nvk::Reader::kStagingBytes + nvk::kBlockBytes, cudaHostAllocDefault) != cudaSuccess) {
            err = "no pinned memory";
            return false;
        }
        tier->staging = static_cast<uint8_t*>(host);
        tier->store = store;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaStreamCreate(&tier->spill_stream) != cudaSuccess ||
            cudaStreamCreate(&tier->restore_stream) != cudaSuccess ||
            cudaEventCreateWithFlags(&tier->half_ev[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&tier->half_ev[1], cudaEventDisableTiming) != cudaSuccess) {
            err = "CUDA stream or event creation failed";
            return false;
        }
        if (engine->cfg.rank == 0) {
            // Expired records are gone before anything can look them up. The other ranks learn it
            // from the first retain command, which precedes the first restore.
            if (!store->expire(static_cast<int64_t>(std::time(nullptr))).empty() &&
                !(store->flush_clears() && store->sync())) { err = "write error"; return false; }
            // Token hash chains of the kept records.
            std::vector<uint64_t> uids = store->uids();
            for (uint64_t uid : uids) {
                nvk::Record r;
                const bool good = store->find(uid, &r) && nvk::Reader::read_head(*store, r, tier->staging);
                const size_t n = good ? static_cast<size_t>(r.m.len / nvk::kChainStep) : 0u;
                if (!good || n * 8u > nvk::kQuarterBytes) { (void)store->drop(uid); continue; }
                std::vector<uint64_t> chain(n);
                std::memcpy(chain.data(), tier->staging, n * 8u);
                tier->index.put(r.m, std::move(chain));
            }
            tier->seen.resize(engine->cfg.max_slots);
        }
        tier->reader.start(store, tier->staging, tier->cfg.read_threads);
        tier->writer.start(store, tier->cfg, tier->staging + nvk::Reader::kStagingBytes,
                           [dev]() {
                               (void)cudaSetDevice(dev);
#ifdef __linux__
                               // Stay off the performance cores (5-9, 15-19) that decode and Engram use.
                               cpu_set_t cs;
                               CPU_ZERO(&cs);
                               for (int c : {0, 1, 2, 3, 4, 10, 11, 12, 13, 14}) CPU_SET(c, &cs);
                               if (std::thread::hardware_concurrency() == 20u) (void)sched_setaffinity(0, sizeof(cs), &cs);
#endif
                           },
                           {},
                           tier->gpu_sync_lost);
        tier->writer.kick(); // erase what an earlier run left unreferenced
        return true;
    } catch (const std::bad_alloc&) {
        // Fixed stack buffer: zero heap allocations and zero dangling pointers after catch exits!
        std::snprintf(err_buf, sizeof(err_buf), "out of memory during nvme_kv startup");
        return false;
    } catch (const std::exception& ex) {
        std::snprintf(err_buf, sizeof(err_buf), "%s", ex.what() ? ex.what() : "nvme_kv startup std::exception");
        return false;
    } catch (...) {
        std::snprintf(err_buf, sizeof(err_buf), "nvme_kv startup exception");
        return false;
    } }();
    bool all = false;
    if (!engine->tp4_runtime.vote_all_ranks(ok, &all)) return false;
    if (!all) {
        const char* why = ok ? "another rank cannot use it"
                             : (!err.empty() ? err.c_str() : (err_buf[0] != '\0' ? err_buf : "startup failed"));
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv OFF: %s\n", engine->cfg.rank, why);
        return true; // tier is destroyed here
    }
    std::fprintf(stderr,
        "[ds41_engine] rank=%u nvme_kv ON file=%s GiB=%.1f o_direct=%d records=%zu%s%s ttl_h=%.1f write=%.0f busy=%.0f MB/s "
        "(conversations are stored on this disk; wipe: scripts/nvme_kv_ctl.py wipe)\n",
        engine->cfg.rank, tier->store->path().c_str(), static_cast<double>(tier->cfg.file_bytes) / 1073741824.0,
        tier->store->direct() ? 1 : 0, tier->store->count(), fresh.empty() ? "" : " emptied: ", fresh.c_str(),
        static_cast<double>(tier->cfg.ttl_s) / 3600.0, tier->cfg.write_mbps, tier->cfg.busy_write_mbps);
    engine->nvme_kv = std::move(tier);
    return true;
}

// With the tier off: remind the operator of a file left from an earlier run.
inline void nvme_kv_note_leftover(const ds41_engine_t* engine) {
    const auto c = nvk::TierConfig::from_env();
    if (c.dir.empty()) return;
    const std::string p = nvk::Store::file_path(c.dir, engine->cfg.rank);
    if (::access(p.c_str(), F_OK) == 0) {
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv is off but %s still holds stored conversations "
                             "(scripts/nvme_kv_ctl.py wipe)\n", engine->cfg.rank, p.c_str());
    }
}

// TP=2 NVMe Co-Tenancy Gate & Write Pacer (`write_qd = 2`, atomic `expert_demand_active`):
// Credit: Christopher Owen (`_kv_uring.c`).
// Pauses background NVMe KV L2 spill writes during active TP=2 decode or live cold expert demand
// and bounds concurrent KV-L2 writes strictly to `kTp2NvmeKvWriteQd = 2`, resuming cleanly during
// idle and prefill gaps. Strictly no-op on world_size != 2.
inline constexpr uint32_t kTp2NvmeKvWriteQd = 2u;

struct Tp2NvmeKvPacer {
    std::atomic<uint32_t> expert_demand_active{0u};
    std::atomic<uint32_t> active_write_qd{0u};

    void enter_expert_demand() noexcept {
        expert_demand_active.fetch_add(1u, std::memory_order_acq_rel);
    }
    void exit_expert_demand() noexcept {
        uint32_t cur = expert_demand_active.load(std::memory_order_acquire);
        while (cur > 0u && !expert_demand_active.compare_exchange_weak(cur, cur - 1u, std::memory_order_acq_rel)) {}
    }
    bool is_expert_demand_active() const noexcept {
        return expert_demand_active.load(std::memory_order_acquire) != 0u;
    }

    bool try_acquire_write_slot() noexcept {
        if (is_expert_demand_active()) return false;
        uint32_t cur = active_write_qd.load(std::memory_order_acquire);
        while (true) {
            if (is_expert_demand_active() || cur >= kTp2NvmeKvWriteQd) return false;
            if (active_write_qd.compare_exchange_weak(cur, cur + 1u, std::memory_order_acq_rel)) {
                if (is_expert_demand_active()) {
                    release_write_slot();
                    return false;
                }
                return true;
            }
        }
    }

    void release_write_slot() noexcept {
        uint32_t cur = active_write_qd.load(std::memory_order_acquire);
        while (cur > 0u && !active_write_qd.compare_exchange_weak(cur, cur - 1u, std::memory_order_acq_rel)) {}
    }
};

inline Tp2NvmeKvPacer& tp2_nvme_kv_pacer() noexcept {
    static Tp2NvmeKvPacer pacer;
    return pacer;
}

inline bool nvme_kv_should_pause_for_tp2_decode_locked(
    const ds41_engine_t* engine,
    bool in_decode_step = false
) noexcept {
    if (!nvme_offload_active_locked(engine)) return false;
    if (in_decode_step || engine->tp2_decode_active || tp2_nvme_kv_pacer().is_expert_demand_active()) return true;
    if (engine->cfg.rank == 0u) {
        for (const auto& kv : engine->reqs) {
            if (kv.second.prefill_done > 0 && kv.second.prefill_done >= static_cast<int32_t>(kv.second.prompt.size())) {
                return true;
            }
        }
    }
    return false;
}

inline void nvme_kv_sync_offload_decode_pause_locked(
    ds41_engine_t* engine,
    bool in_decode_step
) noexcept {
    if (!engine) return;
    const bool want_pause = nvme_kv_should_pause_for_tp2_decode_locked(engine, in_decode_step);
    if (want_pause == engine->nvme_kv_tp2_decode_paused) return;
    engine->nvme_kv_tp2_decode_paused = want_pause;
    if (engine->nvme_kv) {
        engine->nvme_kv->writer.pause(want_pause);
    }
}

// RAII scope guard toggling TP=2 decode-active + atomic `expert_demand_active` state on BOTH
// the runtime (NVMe arbiter / proxy) and the background NVMe KV L2 writer across a decode step,
// and waking the active-inference-only Engram APST keepalive during active inference steps.
struct Tp2DecodeActiveScopeGuard {
    ds41_engine_t* eng = nullptr;
    bool active = false;
    bool engram_apst_active = false;

    Tp2DecodeActiveScopeGuard(ds41_engine_t* e, bool is_decode) noexcept : eng(e) {
        if (eng && eng->engram_store.any_active()) {
            eng->engram_store.set_inference_active(true);
            engram_apst_active = true;
        }
        if (!is_decode || !nvme_offload_active_locked(eng)) return;
        active = true;
        eng->tp2_decode_active = true;
        tp2_nvme_kv_pacer().enter_expert_demand();
        eng->tp4_runtime.tp2_set_decode_active(true);
        nvme_kv_sync_offload_decode_pause_locked(eng, /*in_decode_step=*/true);
    }

    ~Tp2DecodeActiveScopeGuard() noexcept {
        if (active && eng) {
            eng->tp2_decode_active = false;
            tp2_nvme_kv_pacer().exit_expert_demand();
            eng->tp4_runtime.tp2_set_decode_active(false);
            nvme_kv_sync_offload_decode_pause_locked(eng, /*in_decode_step=*/false);
        }
        if (engram_apst_active && eng) {
            eng->engram_store.set_inference_active(false);
            engram_apst_active = false;
        }
    }

    Tp2DecodeActiveScopeGuard(const Tp2DecodeActiveScopeGuard&) = delete;
    Tp2DecodeActiveScopeGuard& operator=(const Tp2DecodeActiveScopeGuard&) = delete;
};

// ---------------------------------------------------------------------------- spill
// Every rank: queue the copy of a parked slot. Local problems only mean that this rank will vote
// "no" when the record is wanted.
inline void nvme_kv_begin_spill_impl(ds41_engine_t* engine, const WireNvmeKvCmd& c,
                                     nvk::RecordMeta* meta_out, std::vector<uint64_t>* chain_out) {
    auto& t = engine->nvme_kv;
    const size_t s = static_cast<size_t>(c.slot);
    if (!t || c.slot < 0 || s >= engine->slot_history.size() || c.len <= 0) return;
    // Numerical quarantine: this rank saw NaN/Inf in the slot's KV. A fault word does not survive a
    // restore, so the state must not reach the disk; the missing record then votes "no".
    if (engine->tp4_runtime.slot_state_faulted(c.slot)) return;
    auto& hist = engine->slot_history[s];
    const auto& pool = engine->tp4_runtime.kv_pool();
    if (hist.size() < static_cast<size_t>(c.len) || pool.slot_seq_len(c.slot) < c.len) return;
    for (int src = 0; src < ds41::kNumKvSources; ++src) {
        if (pool.slot_comp_len(c.slot, src) < c.len / ds41::kKvCompressRatios[src]) return;
    }
    auto chain = std::make_shared<std::vector<uint64_t>>(nvk::token_chain(hist.data(), static_cast<size_t>(c.len)));
    if (nvk::prefix_hash(*chain, hist.data(), c.len) != c.token_digest) {
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv spill slot=%d: token history differs from rank 0\n",
                     engine->cfg.rank, c.slot);
        return;
    }
    ds41::runtime::SlotStateCheckpoint* snap = nullptr;
    nvk::RecordMeta m{};
    m.uid = c.uid;
    m.token_digest = c.token_digest;
    m.namespace_id = nvme_kv_cmd_namespace(engine, c);
    m.created_unix = c.now_unix;
    m.len = c.len;
    m.ckpt_len = c.ckpt_len;
    m.strict_end = c.strict_end;
    m.strict_chunk = c.strict_chunk;
    m.strict_frozen = c.strict_frozen;
    m.relaxed_end = c.relaxed_end;
    if (c.ckpt_len > 0) {
        if (!flush_pending_async_checkpoint_locked(engine)) return;
        snap = &engine->slot_checkpoints[s][0];
        if (!snap->valid() || snap->resident_in_place || snap->seq_len != c.ckpt_len) return;
        m.ckpt_hash = nvk::prefix_hash(*chain, hist.data(), c.ckpt_len);
        m.snap.num_layers = snap->num_layers;
        m.snap.num_taps = snap->num_taps;
        for (int i = 0; i < 4; ++i) m.snap.comp_len[i] = snap->comp_len[static_cast<size_t>(i)];
        for (int i = 0; i < 3; ++i) m.snap.carry_pos[i] = snap->carry_pos[static_cast<size_t>(i)];
        m.snap.dspark_num_layers = snap->dspark_num_layers;
        m.snap.dspark_win_last_pos = snap->dspark_win_last_pos;
        m.snap.dspark_win_valid_count = snap->dspark_win_valid_count;
    }
    auto segs = std::make_shared<nvk::SegmentList>();
    if (!nvme_kv_segments(engine, c.slot, c.len, *chain, hist.data(), snap, segs.get())) return;
    m.payload_bytes = segs->bytes();
    // The slot's last writes were queued on the engine stream.
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return;
    std::shared_ptr<void> ev_owner(static_cast<void*>(ev), [](void* p) { cudaEventDestroy(static_cast<cudaEvent_t>(p)); });
    if (cudaEventRecord(ev, engine->tp4_runtime.stream()) != cudaSuccess) return;
    if (t->has_gpu_sync_lost()) return;
    nvk::SpillJob job;
    if (!t->store->reserve(m, &job.rec)) return;
    // Release reserved directory entry & blocks if any setup step BEFORE writer.submit() throws!
    // Once submit() is entered, Writer::submit() owns release-on-throw of job.rec directly.
    struct ReserveGuard {
        std::shared_ptr<nvk::Store> store;
        const nvk::Record* rec = nullptr;
        ~ReserveGuard() noexcept {
            if (store && rec) {
                try { store->release(*rec); } catch (...) {}
            }
        }
        void disarm() noexcept { rec = nullptr; }
    } reserve_guard{t->store, &job.rec};
    job.slot = c.slot;
    for (uint32_t i = 0; i < c.n_supersede && i < kNvmeKvMaxSupersede; ++i) job.supersede.push_back(c.supersede[i]);
    const cudaStream_t st = t->spill_stream;
    const auto* rt = &engine->tp4_runtime;
    const int32_t spill_slot = c.slot;
    auto gpu_sync_lost = t->gpu_sync_lost;
    const bool is_tp2 = nvme_offload_active_locked(engine);
    job.read = [segs, chain, ev_owner, st, rt, spill_slot, gpu_sync_lost, is_tp2](uint64_t off, size_t n, uint8_t* dst) -> nvk::CopyResult {
        if (gpu_sync_lost && gpu_sync_lost->load(std::memory_order_acquire)) return false;
        // Stage B W2: Enforce write_qd <= 2 and atomic expert_demand_active yield on TP=2!
        struct WriteQdGuard {
            bool active = false;
            ~WriteQdGuard() noexcept { if (active) tp2_nvme_kv_pacer().release_write_slot(); }
        } qd_guard{};
        if (is_tp2) {
            // A decode step is running. The writer asks again: a failed copy would lose the conversation for good.
            if (!tp2_nvme_kv_pacer().try_acquire_write_slot()) return nvk::CopyResult::kBusy;
            qd_guard.active = true;
        }
        bool device = false;
        if (off == 0 && cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(ev_owner.get()), 0) != cudaSuccess) return false;
        const bool ok = segs->for_range(off, n, [&](uint8_t* p, size_t at, size_t bytes, bool dev) {
            if (!dev) { std::memcpy(dst + at, p, bytes); return true; }
            device = true;
            return cudaMemcpyAsync(dst + at, p, bytes, cudaMemcpyDeviceToHost, st) == cudaSuccess;
        });
        // Always wait, also after a failure: no copy may outlive this call.
        // If synchronization fails after queueing GPU D2H copies, publish terminal GPU fence loss
        // so the writer immediately halts staging reuse and pages/VMM slabs/staging are quarantined!
        bool copied = true;
        if (device && cudaStreamSynchronize(st) != cudaSuccess) {
            copied = false;
            if (gpu_sync_lost) gpu_sync_lost->store(true, std::memory_order_release);
        }
        // The engine stream has finished the slot's writes by now, so its fault word is final.
        return copied && ok && !rt->slot_state_faulted(spill_slot);
    };
    if (chain_out) *chain_out = *chain;
    if (meta_out) *meta_out = job.rec.m;
    reserve_guard.disarm();
    t->writer.submit(std::move(job));
}
// Storing is optional work: running out of host memory here must not end the engine step.
inline void nvme_kv_begin_spill_locked(ds41_engine_t* engine, const WireNvmeKvCmd& c,
                                       nvk::RecordMeta* meta_out = nullptr, std::vector<uint64_t>* chain_out = nullptr) {
    try {
        nvme_kv_begin_spill_impl(engine, c, meta_out, chain_out);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv spill slot=%d skipped: %s\n", engine->cfg.rank, c.slot, e.what());
    }
}

inline void nvme_kv_sync_index(NvmeKvState& t) {
    const bool idle = t.writer.pending() == 0u; // read first: then a missing record is final
    for (auto it = t.announced.begin(); it != t.announced.end();) {
        if (t.store->find(it->first, nullptr)) {
            t.index.put(it->second.first, std::move(it->second.second));
            it = t.announced.erase(it);
        } else if (idle) {
            it = t.announced.erase(it); // cancelled or failed
        } else {
            ++it;
        }
    }
    t.index.retain(t.store->uids());
}

// Rank 0: start at most one spill of a cold parked donor. `flush` ignores the idle delay.
// Returns false only if the broadcast failed.
inline bool nvme_kv_spill_one_locked(ds41_engine_t* engine, bool flush, bool* began = nullptr) {
    if (began) *began = false;
    auto& t = *engine->nvme_kv;
    if (!flush && nvme_kv_should_pause_for_tp2_decode_locked(engine, /*in_decode_step=*/false)) {
        nvme_kv_sync_offload_decode_pause_locked(engine, /*in_decode_step=*/true);
        return true;
    }
    const auto now = std::chrono::steady_clock::now();
    const auto delay = std::chrono::milliseconds(flush ? 0 : t.cfg.delay_ms);
    nvme_kv_sync_index(t);
    int32_t pick = -1;
    for (int32_t s = 0; s < static_cast<int32_t>(t.seen.size()); ++s) {
        auto& seen = t.seen[static_cast<size_t>(s)];
        const auto* ps = engine->parked_mgr.parked(s);
        if (!ps) { seen = NvmeKvState::Seen{}; continue; }
        if (ps->serial != seen.serial) seen = {ps->serial, ps->lru_tick, now, false};
        else if (ps->lru_tick != seen.lru) { seen.lru = ps->lru_tick; seen.since = now; }
        if (seen.done || now - seen.since < delay) continue;
        if (pick < 0 || seen.since < t.seen[static_cast<size_t>(pick)].since) pick = s;
    }
    if (pick < 0 || t.writer.pending() != 0u) return true;
    if (!flush_pending_async_checkpoint_locked(engine)) return false;

    const auto* ps = engine->parked_mgr.parked(pick);
    const auto& prov = engine->slot_resume_prov[static_cast<size_t>(pick)];
    int32_t ckpt = 0;
    const auto& snap = engine->slot_checkpoints[static_cast<size_t>(pick)][0];
    for (const auto& c : ps->checkpoints) {
        if (c.ckpt_id == 0 && snap.valid() && !snap.resident_in_place && snap.seq_len == c.seq_len) ckpt = c.seq_len;
    }
    const int32_t slot_len = std::min<int32_t>(ps->kv_tokens, engine->tp4_runtime.kv_pool().slot_seq_len(pick));
    const int32_t len = nvk::stored_len(prov, ckpt, slot_len);
    t.seen[static_cast<size_t>(pick)].done = true; // one attempt per parked state
    const uint64_t slot_ns = ps->namespace_id;
    const bool valid_ns = (slot_ns == engine->cache_namespace_id) ||
                          (slot_ns == ds41::glp::kStockCacheNamespaceId);
    if (!valid_ns || ps->salt_id != 0ULL) return true;
    if (nvme_kv_slot_has_images(engine, pick)) return true;
    if (len < t.cfg.min_tokens) return true;
    // A longer parked turn of the same conversation will be stored instead.
    for (int32_t s = 0; s < static_cast<int32_t>(t.seen.size()); ++s) {
        const auto* o = engine->parked_mgr.parked(s);
        if (s == pick || !o || o->namespace_id != ps->namespace_id || o->salt_id != ps->salt_id ||
            nvme_kv_slot_has_images(engine, s)) continue;
        const auto& op = engine->slot_resume_prov[static_cast<size_t>(s)];
        if (op.relaxed_end >= len && static_cast<int32_t>(o->tokens.size()) >= len &&
            (o->kv_tokens > ps->kv_tokens || o->serial > ps->serial) &&
            std::equal(ps->tokens.begin(), ps->tokens.begin() + len, o->tokens.begin())) return true;
    }
    const std::vector<uint64_t> chain = nvk::token_chain(ps->tokens.data(), static_cast<size_t>(len));
    if (t.index.covers(chain, len, prov.relaxed_end, ckpt, slot_ns)) return true;

    WireNvmeKvCmd c{};
    c.kind = kNvmeKvSpill;
    c.slot = pick;
    static_assert(sizeof(std::random_device::result_type) == 4u);
    std::random_device rd;
    c.uid = ((static_cast<uint64_t>(rd()) << 32) | rd()) | 1ULL;
    c.token_digest = nvk::prefix_hash(chain, ps->tokens.data(), len);
    c.now_unix = static_cast<int64_t>(std::time(nullptr));
    c.len = len;
    c.ckpt_len = ckpt;
    c.strict_end = prov.strict_end;
    c.strict_chunk = prov.strict_chunk;
    c.strict_frozen = prov.strict_frozen ? 1 : 0;
    c.relaxed_end = prov.relaxed_end;
    if (slot_ns == ds41::glp::kStockCacheNamespaceId &&
        engine->cache_namespace_id != ds41::glp::kStockCacheNamespaceId) {
        c.reserved |= kNvmeKvFlagStockNs;
    }
    for (uint64_t uid : t.index.covered_by(chain, len, prov.relaxed_end, slot_ns, kNvmeKvMaxSupersede)) {
        c.supersede[c.n_supersede++] = uid;
    }
    if (engine->cluster.is_active() && !engine->cluster.broadcast_nvme_kv(c)) {
        if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "nvme_kv spill broadcast failed");
        abort_cluster_fatal_locked(engine);
        return false;
    }
    nvk::RecordMeta m{};
    std::vector<uint64_t> kept;
    nvme_kv_begin_spill_locked(engine, c, &m, &kept);
    if (m.uid != 0) t.announced[m.uid] = {m, std::move(kept)};
    if (began) *began = true;
    return true;
}

// Rank 0: forget records past the TTL and tell every rank which records stay. Sent when something
// expired, once after the start (before any restore) and hourly, which also removes records that
// only some ranks still hold. Returns false only if the broadcast failed.
inline bool nvme_kv_expire_locked(ds41_engine_t* engine) {
    auto& t = *engine->nvme_kv;
    const int64_t wall = static_cast<int64_t>(std::time(nullptr));
    const auto expired = t.store->expire(wall);
    for (uint64_t uid : expired) t.index.erase(uid);
    const auto now = std::chrono::steady_clock::now();
    if (expired.empty() && now < t.next_retain) return true;
    t.next_retain = now + std::chrono::hours(1);
    t.writer.kick();
    if (!expired.empty()) {
        std::fprintf(stderr, "[ds41_engine] nvme_kv expired %zu record(s), %zu left\n", expired.size(), t.store->count());
    }
    if (!engine->cluster.is_active()) return true;
    const std::vector<WireNvmeKvLive> live = t.store->live(wall);
    WireNvmeKvCmd c{};
    c.kind = kNvmeKvRetain;
    c.slot = -1;
    c.now_unix = wall;
    c.n_supersede = static_cast<uint32_t>(live.size());
    if (!engine->cluster.broadcast_nvme_kv(c, &live)) {
        if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "nvme_kv retain broadcast failed");
        abort_cluster_fatal_locked(engine);
        return false;
    }
    if (engine->kv_vmm_enabled && engine->cfg.rank == 0) {
        // Confirm worker consumption of kNvmeKvRetain and advance ctrl_synced_epoch_ via
        // the existing bounded 0-slab kKvVmmOpProbe barrier so a subsequent request-local
        // OOM during admission stays cleanly recoverable (DS41_ERR_OOM_FLOOR)!
        WireKvVmmCmd probe{};
        probe.op = kKvVmmOpProbe;
        probe.n_slabs = 0u;
        probe.tx_id = engine->alloc_kv_vmm_tx_id();
        probe.flags = 0u;
        probe.floor_mib = ds41::resolve_min_free_ram_mib(engine->cfg.min_free_ram_mib);
        const auto dl = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs);
        const std::vector<int32_t> empty_slabs;
        if (!engine->cluster.broadcast_kv_vmm_sync(probe, empty_slabs, dl)) {
            latch_kv_vmm_fatal_locked(engine, "nvme_kv retain ack probe broadcast failed");
            abort_cluster_fatal_locked(engine);
            return false;
        }
        if (!kv_vmm_apply_sync_locked(engine, probe, empty_slabs, nullptr, dl)) {
            return false;
        }
    }
    return true;
}

// Rank 0: a request reused in-memory donor `slot`. Its stored record counts as used too.
inline void nvme_kv_note_hit_locked(ds41_engine_t* engine, int32_t slot, uint64_t req_ns_id) {
    auto& t = *engine->nvme_kv;
    const size_t s = static_cast<size_t>(slot);
    if (slot < 0 || s >= engine->slot_history.size() || t.index.size() == 0u) return;
    if (!flush_pending_async_checkpoint_locked(engine)) return;
    const auto& hist = engine->slot_history[s];
    const auto& ck = engine->slot_checkpoints[s][0];
    const int32_t len = nvk::stored_len(engine->slot_resume_prov[s], ck.valid() ? ck.seq_len : 0, static_cast<int32_t>(hist.size()));
    if (len < t.cfg.min_tokens) return;
    const auto chain = nvk::token_chain(hist.data(), static_cast<size_t>(len));
    const int64_t wall = static_cast<int64_t>(std::time(nullptr));
    for (uint64_t uid : t.index.same_line(chain, len, req_ns_id)) t.store->touch(uid, wall);
    t.writer.kick();
}

// Every rank, only while it has no work: operator wipe requests.
inline void nvme_kv_maintain_locked(ds41_engine_t* engine) {
    auto& t = *engine->nvme_kv;
    const auto now = std::chrono::steady_clock::now();
    if (now < t.next_maint) return;
    t.next_maint = now + std::chrono::seconds(1);
    const std::string marker = t.cfg.dir + "/rank" + std::to_string(engine->cfg.rank) + ".wipe";
    if (::access(marker.c_str(), F_OK) == 0) {
        t.writer.cancel_slot(-1);
        if (t.writer.halt_sweep(1000) && t.writer.drain(1000, false)) {
            const bool ok = t.store->wipe();
            t.index.clear();
            t.announced.clear();
            for (auto& s : t.seen) s.done = true; // do not store the same parked turns again
            std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv wipe %s\n", engine->cfg.rank, ok ? "done" : "FAILED");
            if (ok) (void)::unlink(marker.c_str());
        }
    }
}

// False: the next nvme_kv_tick_locked would only read the clock.
inline bool nvme_kv_tick_due(const ds41_engine_t* engine, std::chrono::steady_clock::time_point now) noexcept {
    return engine->nvme_kv &&
        (now >= engine->nvme_kv->next_tick || (engine->reqs.empty() && now >= engine->nvme_kv->next_maint));
}

// Rank 0: at most once per 250 ms. Returns false only if a broadcast failed.
inline bool nvme_kv_tick_locked(ds41_engine_t* engine) {
    auto& t = *engine->nvme_kv;
    nvme_kv_sync_offload_decode_pause_locked(engine, /*in_decode_step=*/false);
    if (engine->reqs.empty()) nvme_kv_maintain_locked(engine);
    const auto now = std::chrono::steady_clock::now();
    if (now < t.next_tick) return true;
    t.next_tick = now + std::chrono::milliseconds(250);
    if (!nvme_kv_expire_locked(engine)) return false;
    if (engine->nvme_kv_tp2_decode_paused) return true;
    return nvme_kv_spill_one_locked(engine, /*flush=*/false);
}

// DS41_FIRST_TOKEN_FIRST: true if the step should return its tokens first and leave the due NVMe and KV
// pool ticks to the next step or idle tick. Those can take a TCP round over all ranks or unmap slabs.
inline bool defer_step_maintenance_locked(ds41_engine_t* engine, const std::vector<ds41_step_token_t>& produced) {
    const auto now = std::chrono::steady_clock::now();
    auto& since = engine->maint_deferred_since;
    const bool waiting = since.time_since_epoch().count() != 0;
    ds41::first_token::MaintInput in{};
    in.enabled = engine->first_token_first;
    in.due = nvme_kv_tick_due(engine, now) || kv_vmm_shrink_tick_due(engine, now);
    in.carries_last_token = std::any_of(
        produced.begin(), produced.end(), [](const ds41_step_token_t& t) { return t.is_finished != 0u; });
    in.deferred_ms = waiting ? std::chrono::duration_cast<std::chrono::milliseconds>(now - since).count() : 0;
    const bool defer = ds41::first_token::defer_maintenance(in) && !engine_has_terminal_fault(engine);
    if (!defer) since = {};
    else if (!waiting) since = now;
    return defer;
}

// Clean shutdown. Rank 0 sends the remaining donors before CMD_SHUTDOWN; workers finish theirs.
inline void nvme_kv_close(ds41_engine_t* engine) {
    if (!engine->nvme_kv) return;
    auto& t = *engine->nvme_kv;
    // Release any TP=2 decode pause before draining shutdown spills.
    engine->nvme_kv_tp2_decode_paused = false;
    t.writer.pause(false);
    // Never schedule or drain spills if GPU stream synchronization was lost!
    if (t.has_gpu_sync_lost()) return;
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(t.cfg.flush_ms);
    auto left = [&]() { return std::chrono::duration_cast<std::chrono::milliseconds>(end - std::chrono::steady_clock::now()).count(); };
    bool done = t.writer.drain(std::max<int64_t>(0, left()), true);
    if (t.has_gpu_sync_lost()) return;
    const bool cluster_ok_for_spill = (engine->cfg.world_size <= 1u)
        ? true
        : (engine->cluster.is_active() && engine->cluster.is_healthy());
    if (engine->cfg.rank == 0 && !engine->terminal_fault && engine->reqs.empty() && cluster_ok_for_spill) {
        while (done && !t.has_gpu_sync_lost() && left() > 0) {
            bool began = false;
            if (!nvme_kv_spill_one_locked(engine, /*flush=*/true, &began)) break;
            if (!began) {
                bool more = false;
                for (size_t s = 0; s < t.seen.size(); ++s) {
                    more = more || (engine->parked_mgr.is_parked(static_cast<int32_t>(s)) && !t.seen[s].done);
                }
                if (!more) break;
                continue;
            }
            done = t.writer.drain(std::max<int64_t>(0, left()), true);
        }
    }
    if (done && !t.has_gpu_sync_lost() && t.writer.halt_sweep(500)) { // last-use times; an unfinished erase goes on at the next start
        (void)t.store->flush_clears();
        (void)t.store->flush_usage();
        (void)t.store->sync();
    }
    const auto st = t.writer.stats();
    std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv close: records=%zu spilled=%llu cancelled=%llu failed=%llu complete=%d\n",
                 engine->cfg.rank, t.store->count(), static_cast<unsigned long long>(st.spilled),
                 static_cast<unsigned long long>(st.cancelled), static_cast<unsigned long long>(st.failed), done ? 1 : 0);
}

// ---------------------------------------------------------------------------- restore
// Every rank: read, verify and place record `uid` into the empty slot. Nothing uses the slot
// before all ranks voted yes. On failure the caller resets the slot.
inline bool nvme_kv_apply_restore_locked(
    ds41_engine_t* engine,
    const WireNvmeKvCmd& c,
    bool* stream_sync_failed = nullptr
) {
    if (stream_sync_failed) *stream_sync_failed = false;
    if (!engine->nvme_kv) return false;
    auto& t = *engine->nvme_kv;
    if (t.has_gpu_sync_lost()) {
        // Unresolved prior NVMe DMA fence: refuse to reuse staging or touch destination pages!
        if (stream_sync_failed) *stream_sync_failed = true;
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto& pool = engine->tp4_runtime.kv_pool();
    auto fail = [&](const std::string& why) {
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv restore uid=%016llx slot=%d failed: %s\n", engine->cfg.rank,
                     static_cast<unsigned long long>(c.uid), c.slot, why.c_str());
        return false;
    };
    const size_t s = static_cast<size_t>(c.slot);
    if (c.slot < 0 || s >= engine->slot_history.size()) return fail("bad slot");
    nvk::Record r;
    if (!t.store->find(c.uid, &r)) return fail("not stored on this rank");
    const nvk::RecordMeta& m = r.m;
    if (m.len != c.len || m.ckpt_len != c.ckpt_len || m.token_digest != c.token_digest ||
        m.relaxed_end != c.relaxed_end || m.strict_end != c.strict_end ||
        m.strict_chunk != c.strict_chunk || m.strict_frozen != c.strict_frozen ||
        m.namespace_id != nvme_kv_cmd_namespace(engine, c)) {
        return fail("record does not match rank 0");
    }
    if (pool.slot_seq_len(c.slot) != 0 || pool.has_active_fork()) return fail("slot is not empty");

    std::vector<uint64_t> chain(static_cast<size_t>(m.len / nvk::kChainStep));
    std::vector<int32_t> tokens(static_cast<size_t>(m.len));
    ds41::runtime::SlotStateCheckpoint snap;
    if (m.ckpt_len > 0) {
        if (m.snap.num_layers != pool.num_layers() || m.snap.num_taps < 0 || m.snap.num_taps > 16 ||
            m.snap.dspark_num_layers < 0 || m.snap.dspark_num_layers > 16) return fail("snapshot geometry");
        const size_t ring = static_cast<size_t>(ds41::kSwaWindow) * ds41::kHeadDim;
        snap.seq_len = m.ckpt_len;
        snap.num_layers = m.snap.num_layers;
        snap.num_taps = m.snap.num_taps;
        for (int i = 0; i < 4; ++i) snap.comp_len[static_cast<size_t>(i)] = m.snap.comp_len[i];
        for (int i = 0; i < 3; ++i) snap.carry_pos[static_cast<size_t>(i)] = m.snap.carry_pos[i];
        snap.win_ring_bf16.resize(static_cast<size_t>(snap.num_layers) * ring);
        snap.carry_ckv.resize(3u * ds41::kHeadDim);
        snap.carry_cscore.resize(3u * ds41::kHeadDim);
        snap.taps_bf16.resize(static_cast<size_t>(snap.num_taps) * ds41::kHiddenSize);
        snap.last_hidden_bf16.resize(static_cast<size_t>(ds41::kHiddenSize));
        snap.dspark_num_layers = m.snap.dspark_num_layers;
        snap.dspark_win_last_pos = m.snap.dspark_win_last_pos;
        snap.dspark_win_valid_count = m.snap.dspark_win_valid_count;
        if (snap.dspark_win_valid_count > 0) snap.dspark_win_kv_bf16.resize(static_cast<size_t>(snap.dspark_num_layers) * ring);
    }
    const cudaStream_t es = engine->tp4_runtime.stream();
    int need_comp[ds41::kNumKvSources];
    for (int src = 0; src < ds41::kNumKvSources; ++src) {
        need_comp[src] = m.len / ds41::kKvCompressRatios[src];
    }
    if (!pool.ensure_compressed_capacity_all_sources(c.slot, need_comp, es)) return fail("no KV pages");
    auto mark_sync_failed = [&]() noexcept {
        if (stream_sync_failed) *stream_sync_failed = true;
        if (t.gpu_sync_lost) t.gpu_sync_lost->store(true, std::memory_order_release);
        t.writer.mark_gpu_faulted();
    };
    // Page-table uploads done, and no earlier work still reads the recycled pages.
    if (cudaStreamSynchronize(es) != cudaSuccess) {
        mark_sync_failed();
        return fail("stream sync");
    }
    nvk::SegmentList segs;
    if (!nvme_kv_segments(engine, c.slot, m.len, chain, tokens.data(), m.ckpt_len > 0 ? &snap : nullptr, &segs) ||
        segs.bytes() != m.payload_bytes) return fail("payload layout");

    const cudaStream_t rs = t.restore_stream;
    struct InFlight { // also on an exception: no copy may outlive this call
        nvk::Writer& w;
        cudaStream_t s;
        bool* sync_fail = nullptr;
        std::shared_ptr<std::atomic<bool>> gpu_lost;
        const bool* keep_paused = nullptr;
        InFlight(nvk::Writer& writer, cudaStream_t stream, bool* sf,
                 std::shared_ptr<std::atomic<bool>> gl, const bool* kp)
            : w(writer), s(stream), sync_fail(sf), gpu_lost(std::move(gl)), keep_paused(kp) { w.pause(true); }
        ~InFlight() noexcept {
            if (cudaStreamSynchronize(s) != cudaSuccess) {
                if (sync_fail) *sync_fail = true;
                if (gpu_lost) gpu_lost->store(true, std::memory_order_release);
                w.mark_gpu_faulted();
            }
            w.pause(keep_paused != nullptr && *keep_paused);
        }
    } in_flight(t.writer, rs, stream_sync_failed, t.gpu_sync_lost, &engine->nvme_kv_tp2_decode_paused);
    std::string err;
    bool ok = t.reader.read(
        r, t0 + std::chrono::milliseconds(t.cfg.deadline_ms),
        [&](int half, uint64_t off, size_t n, const uint8_t* p) {
            return segs.for_range(off, n, [&](uint8_t* dst, size_t at, size_t bytes, bool dev) {
                if (!dev) { std::memcpy(dst, p + at, bytes); return true; }
                return cudaMemcpyAsync(dst, p + at, bytes, cudaMemcpyHostToDevice, rs) == cudaSuccess;
            }) && cudaEventRecord(t.half_ev[half], rs) == cudaSuccess;
        },
        [&](int half) {
            if (cudaEventSynchronize(t.half_ev[half]) != cudaSuccess) {
                mark_sync_failed();
                return false;
            }
            return true;
        }, &err);
    if (t.reader.dead() && err != "reader is off") {
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv WARNING: a read did not end within DS41_NVME_KV_DEADLINE_MS=%lld: nothing is read from this file until the next start\n",
                     engine->cfg.rank, static_cast<long long>(t.cfg.deadline_ms));
    }
    const bool synced = cudaStreamSynchronize(rs) == cudaSuccess; // also before a rollback frees the pages
    if (!synced) mark_sync_failed();
    if (!ok || !synced) return fail(ok ? "device copy" : err);
    if (nvk::prefix_hash(chain, tokens.data(), m.len) != m.token_digest ||
        nvk::token_chain(tokens.data(), tokens.size()) != chain) return fail("token digest");
    const double read_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (t.cfg.verify_device) { // read the pages back and compare with the CRCs taken at spill time
        for (uint32_t b = 0; b < m.n_blocks; ++b) {
            const uint64_t off = static_cast<uint64_t>(b) * nvk::kBlockBytes;
            uint8_t* buf = t.staging;
            std::memset(buf, 0, nvk::kBlockBytes);
            ok = segs.for_range(off, nvk::kBlockBytes, [&](uint8_t* p, size_t at, size_t bytes, bool dev) {
                if (!dev) { std::memcpy(buf + at, p, bytes); return true; }
                return cudaMemcpyAsync(buf + at, p, bytes, cudaMemcpyDeviceToHost, rs) == cudaSuccess;
            });
            const bool verify_synced = (cudaStreamSynchronize(rs) == cudaSuccess);
            if (!verify_synced) mark_sync_failed();
            ok = verify_synced && ok;
            if (!ok || nvk::block_crc(buf) != r.crc[b]) return fail("device readback differs in block " + std::to_string(b));
        }
    }

    pool.csa2_certs().invalidate_slot(c.slot); // the index keys came from the file
    for (int src = 0; src < ds41::kNumKvSources; ++src) {
        pool.set_slot_comp_len(c.slot, src, m.len / ds41::kKvCompressRatios[src]);
    }
    pool.set_slot_seq_len(c.slot, m.len);
    engine->slot_history[s] = std::move(tokens);
    trim_idle_ckpt_buffers_locked(engine);
    clear_slot_checkpoints_locked(engine, c.slot);
    if (m.ckpt_len > 0) engine->slot_checkpoints[s][0] = std::move(snap);
    t.store->touch(c.uid, c.now_unix); // restarts the TTL, rank 0 clock
    // Explicit final restore-stream fence BEFORE returning true so InFlight::~InFlight() cannot
    // observe a fresh sync failure after apply_restore has already returned true!
    if (cudaStreamSynchronize(rs) != cudaSuccess) {
        mark_sync_failed();
        return fail("final stream fence");
    }
    std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv restore uid=%016llx slot=%d len=%d ckpt=%d MiB=%u copies=%zu read_ms=%.1f verified=%s\n",
                 engine->cfg.rank, static_cast<unsigned long long>(c.uid), c.slot, m.len, m.ckpt_len, m.n_blocks, segs.count(),
                 read_ms, t.cfg.verify_device ? "file+device" : "file");
    return true;
}

// Same two-vote protocol as a resume. Any "no" resets the slot and forgets the record on every
// rank. Returns false only when fatal on every rank.
inline bool nvme_kv_restore_and_vote_locked(ds41_engine_t* engine, const WireNvmeKvCmd& c, bool* committed) {
    if (committed) *committed = false;
    bool stream_sync_failed = false;
    const auto outcome = ds41::prefix_resume::run_resume_admission(
        [&]() {
            const bool applied = nvme_kv_apply_restore_locked(engine, c, &stream_sync_failed);
            if (stream_sync_failed && engine->nvme_kv && engine->nvme_kv->gpu_sync_lost) {
                // Persist unified GPU fence loss in NvmeKvState so shutdown quarantines the
                // shared pinned staging buffer & restore_stream and halts the writer immediately!
                engine->nvme_kv->gpu_sync_lost->store(true, std::memory_order_release);
                engine->nvme_kv->writer.mark_gpu_faulted();
            }
            // Incorporate final fence result directly into the vote so a failed fence NEVER votes YES!
            return applied && !stream_sync_failed;
        },
        [&](bool mine, bool* all_ok) {
            const bool ok = engine->tp4_runtime.vote_all_ranks(mine, all_ok);
            if (ok && engine->cluster.is_active() && engine->cfg.rank == 0) engine->cluster.note_collective_sync();
            return ok;
        },
        [&]() {
            if (stream_sync_failed) {
                // Restore stream/event completion could not be established (regardless of KV backend):
                // NEVER recycle pages with unresolved GPU/DMA writes! Quarantine runtime and escalate
                // to a terminal distributed fault across all ranks!
                if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
                    engine->tp4_runtime.mark_teardown_quarantined();
                }
                return false;
            }
            if (engine->nvme_kv) {
                (void)engine->nvme_kv->store->drop(c.uid);
                engine->nvme_kv->writer.kick();
            }
            return reset_slot_local_fenced_locked(engine, c.slot);
        });
    // One more vote after a failed restore. Rank 0 cannot see the reader of another rank, and each new attempt with a dead
    // one would cost a good record.
    bool readers_ok = true, reader_vote_ok = true;
    if (outcome == ds41::prefix_resume::ResumeAdmission::kRolledBack) { // the same on every rank
        reader_vote_ok = engine->tp4_runtime.vote_all_ranks(engine->nvme_kv && !engine->nvme_kv->reader.dead(), &readers_ok);
    }
    if (reader_vote_ok && !readers_ok && engine->nvme_kv && !engine->nvme_kv->restores_off) {
        engine->nvme_kv->restores_off = true;
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv WARNING: a rank cannot read its stored conversations any more: no restores until the next start\n",
                     engine->cfg.rank);
    }
    if (outcome == ds41::prefix_resume::ResumeAdmission::kFatal || stream_sync_failed || !reader_vote_ok) {
        if (stream_sync_failed && engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
            engine->tp4_runtime.mark_teardown_quarantined();
        }
        if (engine->kv_vmm_enabled || stream_sync_failed) {
            latch_kv_vmm_fatal_locked(engine, stream_sync_failed
                ? "nvme_kv restore stream sync failed"
                : "nvme_kv restore vote/rollback failed");
        }
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv restore FATAL (vote transport, stream fence, or rollback failed)\n", engine->cfg.rank);
        abort_cluster_fatal_locked(engine);
        return false;
    }
    if (committed) *committed = outcome == ds41::prefix_resume::ResumeAdmission::kCommitted;
    return true;
}

// Rank 0, at admission before the parked-slot lookup: if a stored record would leave clearly fewer
// rows to prefill than anything in memory, bring it back as an ordinary parked slot. The lookup
// that follows treats it like any other donor. Returns false only on a fatal error.
inline bool nvme_kv_maybe_restore_locked(ds41_engine_t* engine, const int32_t* prompt, size_t prompt_len,
                                         uint64_t req_ns_id, bool req_glp_active,
                                         uint64_t req_prompt, uint64_t req_max_tok, uint64_t kv_pool_tokens,
                                         ds41::kv_vmm::SlowGrows& grows) {
    auto& t = *engine->nvme_kv;
    t.writer.note_activity();
    if (t.reader.dead() || t.restores_off || static_cast<int64_t>(prompt_len) < t.cfg.min_tokens) return true;
    if (!nvme_kv_expire_locked(engine)) return false; // an expired record is never a candidate
    nvme_kv_sync_index(t);
    if (t.index.size() == 0u) return true;
    const int32_t P = static_cast<int32_t>(prompt_len);
    const auto th = prefix_dispatch_thresholds(engine, req_glp_active);
    const int32_t level = engine->batch_invariant_exact ? engine->prefix_resume_level : 0;
    const auto chain = nvk::token_chain(prompt, prompt_len);
    const auto best = t.index.best(
        prompt, P, chain, req_ns_id, level, engine->max_prefill_chunk, th, engine->prefix_micro_cont_enabled);
    if (best.uid == 0u || best.rows + t.cfg.min_save > P) return true;

    int32_t mem_rows = P, mem_slot = -1;
    for (const auto& cand : engine->parked_mgr.lcp_candidates_in_namespace(
             prompt, prompt_len, nvk::kChainStep, req_ns_id, 0ULL)) {
        const auto* ps = engine->parked_mgr.parked(cand.slot_id);
        std::array<std::pair<int32_t, int32_t>, ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot> ck{};
        size_t n = 0;
        for (const auto& e : ps->checkpoints) if (e.seq_len <= cand.lcp && n < ck.size()) ck[n++] = {e.ckpt_id, e.seq_len};
        const int32_t rows = nvk::rows_left(level, P, cand.lcp,
            std::min<int32_t>(cand.kv_tokens, engine->tp4_runtime.kv_pool().slot_seq_len(cand.slot_id)),
            ck.data(), n, engine->max_prefill_chunk, engine->slot_resume_prov[static_cast<size_t>(cand.slot_id)], th,
            engine->prefix_micro_cont_enabled);
        if (rows < mem_rows) { mem_rows = rows; mem_slot = cand.slot_id; }
    }
    if (best.rows + t.cfg.min_save > mem_rows) return true;

    nvk::Record r;
    if (!t.store->find(best.uid, &r)) return true;
    // Room for the record and for the whole request beside it (the shared prefix is counted twice
    // here, so the normal admission below always fits).
    const auto* pool = &engine->tp4_runtime.kv_pool();
    ds41::KvAdmissionBudget b;
    reserve_active_kv_budget_locked(engine, pool, b);
    b.reserve(pool, -1, req_prompt, req_max_tok);
    b.reserve(pool, -1, static_cast<uint64_t>(r.m.len), 0);
    if (b.tokens > kv_pool_tokens) return true;
    // Unified logical + VMM + free-slot loop: every slot-pressure eviction ALSO re-verifies
    // b.fits() and VMM mapped capacity so evicting a shared donor can never violate the budget!
    for (;;) {
        if (!b.fits(pool, kv_pool_tokens, engine->parked_mgr.total_parked_kv_tokens())) {
            const int32_t victim = engine->parked_mgr.select_lru_evict_slot(mem_slot);
            if (victim < 0) return true;
            if (!evict_parked_slot_lockstep_locked(engine, victim)) return false;
            continue;
        }
        if (engine->kv_vmm_enabled) {
            bool vmm_fatal = false;
            if (!ensure_kv_vmm_pages_lockstep_locked(
                    engine, b.pages, ds41::kv_vmm::kForkReservePages, mem_slot, /*allow_evict=*/false, grows, &vmm_fatal)) {
                if (vmm_fatal) return false;
                const int32_t victim = engine->parked_mgr.select_lru_evict_slot(mem_slot);
                if (victim < 0) return true; // skip NVMe restore cleanly above floor
                if (!evict_parked_slot_lockstep_locked(engine, victim)) return false;
                continue; // ALWAYS re-check logical b.fits() after any VMM-driven eviction!
            }
        }
        if (!has_free_slot_locked(engine)) {
            const int32_t victim = engine->parked_mgr.select_lru_evict_slot(mem_slot);
            if (victim < 0) return true;
            if (!evict_parked_slot_lockstep_locked(engine, victim)) return false;
            continue; // Re-verify b.fits() and VMM capacity after slot-pressure eviction!
        }
        break;
    }
    const int32_t slot = alloc_slot_locked(engine);
    if (slot < 0) return true;
    // RAII slot ownership guard: prevents orphaning a live restored slot if host OOM throws
    // between restore commit and park_slot() completion!
    struct NvmeRestoreSlotGuard {
        ds41_engine_t* eng = nullptr;
        int32_t s = -1;
        bool committed_on_cluster = false;
        ~NvmeRestoreSlotGuard() noexcept {
            if (!eng || s < 0) return;
            if (committed_on_cluster) {
                bool ok = false;
                try { ok = reset_slot_vmm_ack_or_lockstep_locked(eng, s); } catch (...) { ok = false; }
                if (!ok) {
                    latch_kv_vmm_fatal_locked(eng, "nvme_kv restore slot guard reset failed");
                    if (static_cast<size_t>(s) < eng->slot_in_use.size()) eng->slot_in_use[static_cast<size_t>(s)] = 0u;
                }
            } else if (static_cast<size_t>(s) < eng->slot_in_use.size()) {
                eng->slot_in_use[static_cast<size_t>(s)] = 0u;
            }
        }
        void disarm() noexcept { s = -1; }
    } restore_slot_guard{engine, slot, false};
    WireNvmeKvCmd c{};
    c.kind = kNvmeKvRestore;
    c.slot = slot;
    c.uid = r.m.uid;
    c.token_digest = r.m.token_digest;
    c.len = r.m.len;
    c.ckpt_len = r.m.ckpt_len;
    c.strict_end = r.m.strict_end;
    c.strict_chunk = r.m.strict_chunk;
    c.strict_frozen = r.m.strict_frozen;
    c.relaxed_end = r.m.relaxed_end;
    c.now_unix = static_cast<int64_t>(std::time(nullptr));
    if (req_ns_id == ds41::glp::kStockCacheNamespaceId &&
        engine->cache_namespace_id != ds41::glp::kStockCacheNamespaceId) {
        c.reserved |= kNvmeKvFlagStockNs;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (engine->cluster.is_active() && !engine->cluster.broadcast_nvme_kv(c)) {
        if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "nvme_kv restore broadcast failed");
        abort_cluster_fatal_locked(engine);
        return false;
    }
    bool committed = false;
    if (!nvme_kv_restore_and_vote_locked(engine, c, &committed)) return false;
    if (!committed) {
        restore_slot_guard.disarm(); // every rank already reset the slot & cleared slot_in_use
        ++t.restore_failures;
        t.index.erase(c.uid);
        return true; // every rank reset the slot; use memory or prefill cold
    }
    restore_slot_guard.committed_on_cluster = true;
    engine->slot_resume_prov[static_cast<size_t>(slot)] = nvk::provenance_of(r.m);
    std::vector<ds41::ParkedSlotPrefixManager::CheckpointEntry> ckpts;
    if (r.m.ckpt_len > 0) ckpts.push_back({0, r.m.ckpt_len});
    if (!engine->parked_mgr.park_slot_in_namespace(
            slot, engine->slot_history[static_cast<size_t>(slot)], std::move(ckpts),
            req_ns_id, 0ULL, /*allow_without_checkpoint=*/true)) {
        restore_slot_guard.disarm();
        const bool ok = reset_slot_vmm_ack_or_lockstep_locked(engine, slot);
        if (!ok) latch_kv_vmm_fatal_locked(engine, "nvme_kv park_slot fallback reset failed");
        return ok;
    }
    restore_slot_guard.disarm();
    const auto* ps = engine->parked_mgr.parked(slot);
    t.seen[static_cast<size_t>(slot)] = {ps->serial, ps->lru_tick, std::chrono::steady_clock::now(), true};
    ++t.restores;
    std::fprintf(stderr, "[ds41_engine] nvme_kv hit slot=%d len=%d ckpt=%d rows_left=%d instead_of=%d P=%d total_ms=%.1f\n",
                 slot, r.m.len, r.m.ckpt_len, best.rows, mem_rows, P,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return enforce_parked_limits_locked(engine, slot);
}
