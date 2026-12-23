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
    bool open(ds41::vision_job::Job& j, std::string* err) { return engine->vision_encoder.begin_units(j.id, j.plan, err); }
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

// Stage B W1: On-Demand NVMe Vision Offload hooks (Credit: Christopher Owen
// `spark-ds41f` `vision_offload.py` & MiaAI-Lab `@JesstLe` / `@NguyenPhan2810`).
// Zero overhead when vision offload is inactive; reloads DS41VIS1 via O_DIRECT
// before image execution and auto-unloads + malloc_trim(0) after idle timeout.
inline bool ensure_vision_offload_ready_locked(ds41_engine_t* engine, std::string* err_out) noexcept {
    if (!engine) return true;
    if (const auto* hooks = ::ds41::vision_offload::get_engine_hooks();
        hooks && hooks->ensure_loaded_for_owner) {
        return hooks->ensure_loaded_for_owner(engine, err_out);
    }
    return true;
}

inline bool maybe_service_vision_offload_idle_locked(ds41_engine_t* engine) noexcept {
    if (!engine) return false;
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
    if (engine->vision_jobs.waits()) {
        if (!ensure_vision_offload_ready_locked(engine, &err)) {
            std::fprintf(stderr, "[ds41_engine] vision offload reload failed: %s\n", err.c_str());
            engine->vision_encoder.drop_units();
            (void)engine->vision_jobs.fail_open(DS41_ERR_INTERNAL);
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
    (void)maybe_service_vision_offload_idle_locked(engine);
    return true;
}
