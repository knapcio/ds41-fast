// src/engine/10c_vision_async.cuh: DS41_VISION_ASYNC, image slices on rank 0 between decode steps.
// The scheduler, its state machine and its limits are in include/ds41_vision_job.hpp.
#ifndef DS41_ENGINE_TU
#error "src/engine/10c_vision_async.cuh must only be included from src/ds41_engine.cu"
#endif

inline ds41::vision_job::MemoryView vision_memory_view(const ds41_engine_t* engine) noexcept {
    size_t avail_mib = 0u;
    const bool known = read_proc_memavailable_mib(avail_mib);
    return {known, avail_mib, ds41::resolve_min_free_ram_mib(engine->cfg.min_free_ram_mib)};
}

// ds41::vision_job::run_quantum on the encoder and the main stream.
struct VisionJobGpu {
    ds41_engine_t* engine;
    cudaStream_t stream;

    bool join() { return engine->tp4_runtime.join_early_work(); }
    // Checked here because only now it is sure which picture runs. Without lazy loading the buffers never grow.
    bool open(ds41::vision_job::Job& j, std::string* err) {
        const size_t grow = engine->vision_encoder.growth_bytes(
            ds41::vision::VisionEncoder1214::workspace_bytes(ds41::vision::VisionGrid1214{j.n_vit_h, j.n_vit_w}),
            ds41::vision_dp::stage_bytes(j.n_vit_h, j.n_vit_w));
        if (grow > 0u && !ds41::vision_job::growth_fits(vision_memory_view(engine), grow)) {
            ds41::vision_job::JobTable::fail(j, DS41_ERR_OOM_FLOOR);
            return false;
        }
        return engine->vision_encoder.begin_units(j.id, j.plan, err);
    }
    bool run(ds41::vision_job::Job& j, const ds41::vision_job::Ticket& t, std::string* err) {
        return engine->vision_encoder.run_unit(t, j.patches.get(), stream, ds41::vision::VisionConfig1214{}, err);
    }
    bool copy_rows(ds41::vision_job::Job& j, std::string* err) {
        return engine->vision_encoder.finish_units(j.id, j.rows.get(), stream, err);
    }
    bool sync() { return cudaStreamSynchronize(stream) == cudaSuccess; }
    void close() noexcept { engine->vision_encoder.drop_units(); }
    static ds41::vision_job::Clock::time_point now() noexcept { return ds41::vision_job::Clock::now(); }
};

// A GPU wait failed while a job used the GPU: keep every buffer it may still touch and stop the engine.
inline void quarantine_vision_jobs_locked(ds41_engine_t* engine, const char* why) noexcept {
    engine->vision_jobs.mark_gpu_lost();
    engine->fatal_faulted = true;
    engine->terminal_fault = true;
    engine->tp4_runtime.mark_teardown_quarantined();
    latch_kv_vmm_fatal_locked(engine, why);
}

// Wave B.2-2: Lazy VisionEncoder1214 GPU bind + RAII pin + 60s idle unload (Credit:
// Christopher Owen `spark-ds41f` `vision_offload.py` & MiaAI-Lab `@JesstLe` / `@NguyenPhan2810`).
// Zero overhead when vision offload is inactive; streams verified BF16 weights into a single
// `cudaMalloc` slab via a bounded 16 MiB O_DIRECT bounce buffer on first image request and
// releases weights + workspace + `malloc_trim(0)` after `vision_idle_unload_sec`.
struct VisionGridBytes { size_t workspace = 0u, patch_stage = 0u; };
inline VisionGridBytes vision_grid_bytes(ds41::vision::VisionGrid1214 grid) noexcept {
    using ds41::vision::VisionConfig1214;
    using ds41::vision::VisionEncoder1214;
    const size_t ws_bytes = grid.valid()
        ? VisionEncoder1214::workspace_bytes(grid)
        : VisionEncoder1214::max_workspace_bytes();
    const size_t patch_bytes = grid.valid()
        ? std::max(
              size_t(grid.num_patches()) * VisionConfig1214::kPatchDim * sizeof(float),
              ds41::vision_dp::stage_bytes(grid.n_vit_h, grid.n_vit_w))
        : std::max(
              VisionEncoder1214::max_patch_stage_bytes(),
              ds41::vision_dp::stage_bytes(3u, 3063u));
    return {ws_bytes, patch_bytes};
}

inline size_t vision_grid_extra_need_mib(ds41::vision::VisionGrid1214 grid) noexcept {
    const VisionGridBytes b = vision_grid_bytes(grid);
    return (b.workspace + b.patch_stage + 1048575u) / 1048576u;
}

// GPU memory that a picture still needs with lazy loading: the weights and the buffers, or, once the encoder is loaded,
// what its buffers have to grow. They have the size of the largest picture since the loading.
inline size_t vision_encoder_need_mib(
    const ds41_engine_t* engine,
    ds41::vision::VisionGrid1214 grid
) noexcept {
    if (!engine || !engine->vision_offload_lazy) return 0u;
    if (engine->vision_encoder.is_ready()) {
        const VisionGridBytes b = vision_grid_bytes(grid);
        return (engine->vision_encoder.growth_bytes(b.workspace, b.patch_stage) + 1048575u) / 1048576u;
    }
    const size_t weight_mib =
        (ds41::vision::VisionConfig1214::kExpectedBytes + 1048575u) / 1048576u;
    return weight_mib + vision_grid_extra_need_mib(grid) + 64u;
}

struct VisionOffloadPinGuard {
    ds41_engine_t* engine = nullptr;
    ds41::vision_offload::VisionNvmeOffloadManager::ScopedPin pin;
    bool active = false;

    VisionOffloadPinGuard() = default;
    VisionOffloadPinGuard(const VisionOffloadPinGuard&) = delete;
    VisionOffloadPinGuard& operator=(const VisionOffloadPinGuard&) = delete;

    void release() noexcept {
        if (!active) return;
        active = false;
        pin.release();
        if (engine) {
            if (engine->vision_active_pins > 0u) --engine->vision_active_pins;
            if (engine->vision_active_pins == 0u && engine->vision_encoder.is_ready()) {
                engine->vision_last_used_tp = std::chrono::steady_clock::now();
                engine->vision_has_last_used = true;
            }
            engine = nullptr;
        }
    }

    void disarm_for_quarantine() noexcept {
        // Leave `vision_active_pins` non-zero on quarantined engines so idle unload never touches CUDA.
        active = false;
        engine = nullptr;
    }

    ~VisionOffloadPinGuard() noexcept { release(); }
};

inline bool acquire_vision_offload_locked(
    ds41_engine_t* engine,
    VisionOffloadPinGuard& out_guard,
    size_t extra_need_mib,
    ds41_status_t* out_status,
    std::string* err_out
) noexcept {
    if (out_status) *out_status = DS41_OK;
    if (!engine || !engine->vision_offload_lazy) return true;

    const auto* vhooks = ::ds41::vision_offload::get_engine_hooks();
    auto* mgr = (vhooks && vhooks->get_manager_for_owner)
        ? vhooks->get_manager_for_owner(engine)
        : nullptr;
    if (!mgr) {
        if (err_out) *err_out = "lazy vision offload manager missing";
        if (out_status) *out_status = DS41_ERR_INTERNAL;
        return false;
    }

    const auto now = std::chrono::steady_clock::now();
    if (!out_guard.active) {
        out_guard.pin = mgr->acquire_pin();
        ++engine->vision_active_pins;
        out_guard.engine = engine;
        out_guard.active = true;
    }

    if (engine->vision_encoder.is_ready()) {
        mgr->touch(now);
        engine->vision_last_used_tp = now;
        engine->vision_has_last_used = true;
        return true;
    }

    // Check host/unified MemAvailable safety floor BEFORE allocating the ~926 MiB CUDA slab!
    size_t avail_mib = 0u;
    if (read_proc_memavailable_mib(avail_mib)) {
        const uint64_t floor_mib = ds41::resolve_min_free_ram_mib(engine->cfg.min_free_ram_mib);
        const size_t weight_mib =
            (ds41::vision::VisionConfig1214::kExpectedBytes + 1048575u) / 1048576u;
        const size_t need_mib = weight_mib + extra_need_mib + 64u;
        if (avail_mib < floor_mib + need_mib) {
            if (err_out) {
                *err_out = "MemAvailable " + std::to_string(avail_mib) +
                           " MiB < floor(" + std::to_string(floor_mib) +
                           ") + vision_reload(" + std::to_string(need_mib) + ") MiB";
            }
            if (out_status) *out_status = DS41_ERR_OOM_FLOOR;
            out_guard.release();
            return false;
        }
    }

    bool ok = false;
    try {
        ok = engine->vision_encoder.init_from_offload_manager(
            *mgr, engine->tp4_runtime.stream(), err_out, /*tp_rank=*/0u, /*tp_size=*/1u);
    } catch (...) {
        if (err_out) *err_out = "exception during lazy vision reload";
        ok = false;
    }
    if (!ok) {
        const bool was_oom = engine->vision_encoder.last_alloc_oom();
        engine->vision_encoder.release();
        engine->vision_resident_flag.store(false, std::memory_order_release);
        engine->vision_has_last_used = false;
        if (out_status) *out_status = was_oom ? DS41_ERR_OOM_FLOOR : DS41_ERR_INTERNAL;
        out_guard.release();
        return false;
    }

    const auto ready_tp = std::chrono::steady_clock::now();
    engine->vision_resident_flag.store(true, std::memory_order_release);
    engine->vision_last_used_tp = ready_tp;
    engine->vision_has_last_used = true;
    std::fprintf(stderr,
        "[ds41_engine] rank=%u lazy-reloaded native 1214 vision weights (%.2f MiB VRAM, %.1f ms)\n",
        engine->cfg.rank,
        static_cast<double>(engine->vision_encoder.weights().slab_bytes) / (1024.0 * 1024.0),
        mgr->stats().last_reload_ms);
    return true;
}

inline bool unload_vision_offload_locked(ds41_engine_t* engine) noexcept {
    if (!engine || !engine->vision_offload_lazy || !engine->vision_encoder.is_ready()) return false;
    if (engine->fatal_faulted || engine->terminal_fault ||
        engine->tp4_runtime.teardown_quarantined() ||
        engine->vision_active_pins > 0u ||
        engine->vision_encoder.open_job() != 0u ||
        engine->vision_jobs.waits()) {
        return false;
    }
    if (cudaStreamSynchronize(engine->tp4_runtime.stream()) != cudaSuccess) {
        quarantine_vision_jobs_locked(engine, "vision idle unload stream synchronization failed");
        return false;
    }
    engine->vision_encoder.release();
    if (const auto* vhooks = ::ds41::vision_offload::get_engine_hooks();
        vhooks && vhooks->get_manager_for_owner) {
        if (auto* mgr = vhooks->get_manager_for_owner(engine)) {
            mgr->mark_external_unloaded();
        }
    }
    engine->vision_resident_flag.store(false, std::memory_order_release);
    engine->vision_has_last_used = false;
    std::fprintf(stderr,
        "[ds41_engine] rank=%u idle-unloaded Vision weights+workspace after %us\n",
        engine->cfg.rank, engine->vision_idle_unload_sec);
    return true;
}

inline bool maybe_service_vision_offload_idle_locked(ds41_engine_t* engine) noexcept {
    if (!engine) return false;
    if (engine->vision_offload_lazy) {
        if (!engine->vision_resident_flag.load(std::memory_order_relaxed)) return false;
        if (engine->vision_idle_unload_sec == 0u || !engine->vision_has_last_used ||
            engine->vision_active_pins > 0u || engine->vision_encoder.open_job() != 0u ||
            engine->vision_jobs.waits()) {
            return false;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now < engine->vision_last_used_tp) return false;
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::seconds>(now - engine->vision_last_used_tp).count();
        if (elapsed < static_cast<long long>(engine->vision_idle_unload_sec)) {
            return false;
        }
        return unload_vision_offload_locked(engine);
    }
    if (engine->vision_jobs.waits()) return false;
    if (const auto* hooks = ::ds41::vision_offload::get_engine_hooks();
        hooks && hooks->service_idle_for_owner) {
        return hooks->service_idle_for_owner(engine);
    }
    return false;
}

// One slice of the oldest job. false = the engine is lost (see above). A job that fails alone is only reported
// to its owner, and decode goes on.
inline bool run_vision_quantum_locked(ds41_engine_t* engine) noexcept {
    namespace vj = ds41::vision_job;
    vj::Outcome out = vj::Outcome::Lost;
    std::string err;
    VisionOffloadPinGuard vis_pin;
    vj::Job* const next_job = engine->vision_offload_lazy ? engine->vision_jobs.peek(vj::Clock::now()) : nullptr;
    if (next_job != nullptr) {
        ds41_status_t ast = DS41_OK;
        const size_t extra_mib = vision_grid_extra_need_mib(ds41::vision::VisionGrid1214{next_job->n_vit_h, next_job->n_vit_w});
        if (!acquire_vision_offload_locked(engine, vis_pin, extra_mib, &ast, &err)) {
            std::fprintf(stderr, "[ds41_engine] vision offload reload failed: %s\n", err.c_str());
            if (cudaStreamSynchronize(engine->tp4_runtime.stream()) != cudaSuccess) { // it was not the file
                quarantine_vision_jobs_locked(engine, "vision reload stream synchronization failed");
                return false;
            }
            engine->vision_encoder.drop_units();
            // Too little memory is a matter of this picture. An unreadable file fails all of them.
            if (ast == DS41_ERR_OOM_FLOOR) vj::JobTable::fail(*next_job, DS41_ERR_OOM_FLOOR);
            else (void)engine->vision_jobs.fail_open(DS41_ERR_INTERNAL);
            engine->vision_jobs.take_results([&](const vj::Job& j) {
                const double wall_ms = std::chrono::duration<double, std::milli>(vj::Clock::now() - j.created).count();
                std::fprintf(stderr,
                             "[ds41_engine] vision job=%llu grid=%ux%u FAILED (offload reload): wall %.1f ms: %s\n",
                             static_cast<unsigned long long>(j.id), j.n_vit_h, j.n_vit_w, wall_ms, err.c_str());
            });
            return true;
        }
    }
    try {
        VisionJobGpu gpu{engine, engine->tp4_runtime.stream()};
        out = vj::run_quantum(engine->vision_jobs, engine->vision_job_cost, vision_memory_view(engine),
                              engine->vision_async_quantum_ms, gpu, &err);
    } catch (...) {
        // Thrown with work queued: nobody knows what the GPU still reads.
    }
    if (out == vj::Outcome::Lost) {
        vis_pin.disarm_for_quarantine();
        std::fprintf(stderr, "[ds41_engine] vision job: GPU wait failed, engine stopped %s\n", err.c_str());
        quarantine_vision_jobs_locked(engine, "vision job stream synchronization failed");
        return false;
    }
    engine->vision_jobs.take_results([&](const vj::Job& j) {
        const double wall_ms = std::chrono::duration<double, std::milli>(vj::Clock::now() - j.created).count();
        std::fprintf(stderr,
                     "[ds41_engine] vision job=%llu grid=%ux%u %s: %u/%u units in %u slices, gpu %.1f ms, wall %.1f ms%s%s\n",
                     static_cast<unsigned long long>(j.id), j.n_vit_h, j.n_vit_w,
                     j.state == vj::State::Done ? "done" : "FAILED", j.next_unit, j.plan.valid() ? j.plan.count() : 0u,
                     j.quanta, j.gpu_ms, wall_ms, j.state == vj::State::Done ? "" : ": ",
                     j.state == vj::State::Done ? "" : (j.error == DS41_ERR_OOM_FLOOR ? "not enough free memory"
                                                        : j.error == DS41_ERR_ADMISSION ? "deadline passed" : err.c_str()));
    });
    vis_pin.release();
    (void)maybe_service_vision_offload_idle_locked(engine);
    return !engine_has_terminal_fault(engine); // the unloading waits for the GPU too
}
