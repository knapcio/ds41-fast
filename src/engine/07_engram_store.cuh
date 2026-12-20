// src/engine/07_engram_store.cuh — ExternalEngramStore io_uring NVMe provider and prefetch pipeline
#ifndef DS41_ENGINE_TU
#error "src/engine/07_engram_store.cuh must only be included from src/ds41_engine.cu"
#endif
// ============================================================================
// External NVMe Engram Provider (`RawUringEngramReader` + `bg-APST=7 ms`)
//
// Supports:
//   1. TP4 4 KiB packed shards `engram_L1_rank{r}.bin` / `engram_L14_rank{r}.bin`
//      (15 rows x 264 B/row + 136 B pad per 4 KiB page, matching export_aux_tables_1214.py)
//   2. Raw safetensors `model-00047-of-00048.safetensors` / `model-00048-of-00048.safetensors`
//      when `DS41_ENGRAM_DIR` is set.
// Cleanly degrades (returns empty provider) if files are absent.
// ============================================================================
inline float host_ue8m0_to_float(uint8_t s) noexcept {
    if (s == 255u) return 0.0f;
    if (s == 0u) {
        uint32_t b = 0x00400000u;
        float f = 0.0f;
        std::memcpy(&f, &b, sizeof(f));
        return f;
    }
    uint32_t b = static_cast<uint32_t>(s) << 23;
    float f = 0.0f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

inline float host_fp8_e4m3_to_float(uint8_t code) noexcept {
    __nv_fp8_e4m3 f8;
    std::memcpy(&f8, &code, 1);
    return static_cast<float>(f8);
}

bool parse_safetensors_tensor_offsets(
    const std::string& path,
    const std::string& tensor_name,
    uint64_t& out_abs_off,
    uint64_t& out_nbytes,
    uint64_t& out_rows
) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint64_t hdr_len = 0;
    if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0 || hdr_len > (64u * 1024u * 1024u)) {
        ::close(fd);
        return false;
    }
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    ssize_t got = ::pread(fd, hdr.data(), static_cast<size_t>(hdr_len), 8);
    ::close(fd);
    if (got != static_cast<ssize_t>(hdr_len)) return false;

    const std::string key = "\"" + tensor_name + "\"";
    size_t pos = hdr.find(key);
    if (pos == std::string::npos) return false;
    size_t obj_start = hdr.find('{', pos + key.size());
    if (obj_start == std::string::npos) return false;
    size_t obj_end = hdr.find('}', obj_start);
    if (obj_end == std::string::npos) return false;
    std::string obj = hdr.substr(obj_start, obj_end - obj_start + 1);

    // Parse "shape":[rows, cols]
    size_t sp = obj.find("\"shape\"");
    if (sp == std::string::npos) return false;
    size_t sb = obj.find('[', sp);
    if (sb == std::string::npos) return false;
    out_rows = std::strtoull(obj.c_str() + sb + 1, nullptr, 10);

    // Parse "data_offsets":[b0, b1]
    size_t dp = obj.find("\"data_offsets\"");
    if (dp == std::string::npos) return false;
    size_t db = obj.find('[', dp);
    if (db == std::string::npos) return false;
    char* end1 = nullptr;
    uint64_t b0 = std::strtoull(obj.c_str() + db + 1, &end1, 10);
    if (!end1) return false;
    size_t comma = obj.find(',', static_cast<size_t>(end1 - obj.c_str()));
    if (comma == std::string::npos) return false;
    uint64_t b1 = std::strtoull(obj.c_str() + comma + 1, nullptr, 10);
    if (b1 <= b0) return false;

    out_abs_off = 8u + hdr_len + b0;
    out_nbytes = b1 - b0;
    return true;
}

// Pass 18B: 0-ULP GPU 264B MXFP8+UE8M0 -> BF16 Engram Dequant Kernel (GB10 silicon-proven:
// 0/65,536 bit diffs vs CPU `dequant_lut_` across all finite + NaN (scale, fp8) pairs!).
// Eliminates synchronous CPU dequant inside `on_rx` between RoCE XOR phases, cuts H2D bytes
// by 1.94x (264B vs 512B/row), and cuts pinned host RAM by 1.94x!
__device__ __forceinline__ float dev_engram_ue8m0_to_float(uint8_t e) {
    if (e == 0xFFu) return __uint_as_float(0x7FC00000u);
    const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23u);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float dev_engram_fp8_e4m3_to_float(uint8_t x) {
    const uint32_t sign = static_cast<uint32_t>(x >> 7u) << 31u;
    const uint32_t exp  = (x >> 3u) & 0xFu;
    const uint32_t man  = x & 0x7u;
    if (exp == 15u && man == 7u) return __uint_as_float(0x7FC00000u);
    if (exp == 0u) {
        if (man == 0u) return __uint_as_float(sign);
        const float v = ldexpf(static_cast<float>(man), -9);
        return (sign != 0u) ? -v : v;
    }
    const uint32_t f32_exp = exp + 120u;
    return __uint_as_float(sign | (f32_exp << 23u) | (man << 20u));
}

__global__ void rt_engram_dequant_264b_to_bf16_kernel(
    const uint8_t* __restrict__ src_raw_264, // [num_rows, 264] (256 FP8 + 8 UE8M0)
    __nv_bfloat16* __restrict__ dst_bf16,    // [num_rows, 256]
    size_t num_rows
) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    if (row >= num_rows) return;
    const uint32_t tid = threadIdx.x; // 0..255
    const uint8_t* r264 = src_raw_264 + row * ds41::engram::kPhysicalRowBytes;
    const uint8_t w = __ldg(r264 + tid);
    const uint8_t s = __ldg(r264 + ds41::engram::kPhysicalFp8Bytes + (tid >> 5u));
    const float val = dev_engram_fp8_e4m3_to_float(w) * dev_engram_ue8m0_to_float(s);
    dst_bf16[row * ds41::kEngramHeadDim + tid] = __float2bfloat16(val);
}

class ExternalEngramStore {
public:
    ExternalEngramStore() {
        init_dequant_lut();
    }
    ~ExternalEngramStore() { close(); }

    ExternalEngramStore(const ExternalEngramStore&) = delete;
    ExternalEngramStore& operator=(const ExternalEngramStore&) = delete;

    void set_profiler(StepProfileStats* prof) noexcept {
        prof_ = prof;
        prof_active_.store(prof != nullptr && prof->enabled, std::memory_order_relaxed);
    }

    // Pass 15 Bug Fix #1 + Pass 19B P0 Fix: Exact same SP threshold as Ds41Tp4Runtime::forward_tokens
    // (DS41_SP_MIN_M default 640 clamped >= 256, raised to >= 1025 when DS41_BATCH_INVARIANT_EXACT > 0)
    // so ExternalEngramStore NEVER quarter-slices or runs SP Sparse A2A when runtime runs replicated M
    // (specifically M=640..1024 in BINV=1 C8/C16 batched prefill!).
    static int parse_sp_min_m() noexcept {
        const char* v = std::getenv("DS41_SP_MIN_M");
        const int base = (!v || !*v) ? 640 : std::max(256, std::atoi(v));
        const char* bi = std::getenv("DS41_BATCH_INVARIANT_EXACT");
        const int binv = (!bi || !*bi) ? 1 : std::atoi(bi);
        return (binv > 0) ? std::max(1025, base) : base;
    }

    uint64_t hash_digest() const noexcept {
        // Only an explicitly disabled provider can start without metadata.
        // config_digest_u64 also binds activation and both shard formats.
        if (!any_active_ && !hash_.exact() && !hash_.legacy()) return 0x4e4f454e4752414dULL; // NOENGRAM
        return hash_.digest_u64();
    }

    bool init(
        const std::string& pack_dir,
        std::string& hash_error,
        int rank,
        int world_size,
        ClusterMesh* cluster,
        const std::vector<std::vector<int32_t>>* slot_history,
        size_t kv_budget_mib = 0u,
        bool defer_hot_cache = false
    ) {
        close();
        rank_ = rank;
        world_size_ = world_size;
        cluster_ = cluster;
        slot_history_ = slot_history;

        const char* env_dir = std::getenv("DS41_ENGRAM_DIR");
        const std::string engram_dir = (env_dir && env_dir[0] != '\0') ? std::string(env_dir) : std::string();

        // Treat an empty, unreadable or corrupt file as an error. Only ENOENT
        // permits trying the next directory or the explicit legacy escape hatch.
        const char* override_path = std::getenv("DS41_ENGRAM_HASH_META");
        const bool explicit_path = override_path && *override_path;
        std::string path = explicit_path ? override_path : pack_dir + "/" + ds41::engram::ExactHash::kFilename;
        struct stat st{};
        bool absent = ::stat(path.c_str(), &st) != 0 && errno == ENOENT;
        if (!explicit_path && absent && !engram_dir.empty()) {
            path = engram_dir + "/" + ds41::engram::ExactHash::kFilename;
            absent = ::stat(path.c_str(), &st) != 0 && errno == ENOENT;
        }
        if (absent && !explicit_path && ds41::explicit_opt_in("DS41_ALLOW_NO_ENGRAM") &&
            !ds41::explicit_opt_in("DS41_ENGRAM_LEGACY_HASH")) return false;
        if (!hash_.load(path, hash_error)) return false;
        if (hash_.legacy()) init_hash_constants();

        prefetch_enabled_ = true;
        if (const char* pf = std::getenv("DS41_ENGRAM_PREFETCH")) {
            if (std::atoi(pf) == 0) prefetch_enabled_ = false;
        }
        coalesce_enabled_ = ds41::engram::engram_coalesce_enabled_from_env();
        coalesce_gap_pages_ = ds41::engram::engram_coalesce_gap_pages_from_env();
        prio_l1_mode_ = ds41::engram::engram_prio_l1_mode_from_env();
        prio_l1_enabled_ = (prio_l1_mode_ > 0);
        sparse_a2a_enabled_ = parse_sparse_a2a_enabled();
        gpu_dequant_enabled_ = ds41::engram::engram_gpu_dequant_enabled_from_env();
        lookahead_enabled_ = ds41::engram::engram_lookahead_enabled_from_env();
        ingraph_wait_enabled_ = ds41::engram_ingraph::enabled_from_env();
        sp_min_m_ = parse_sp_min_m();

        const int lids[2] = {ds41::kEngramLayers[0], ds41::kEngramLayers[1]};
        const uint64_t default_rows[2] = {
            static_cast<uint64_t>(ds41::kEngramTableSizeL1),
            static_cast<uint64_t>(ds41::kEngramTableSizeL14),
        };
        const char* raw_names[2] = {
            "model-00047-of-00048.safetensors",
            "model-00048-of-00048.safetensors",
        };

        std::string first_opened_path;
        for (int i = 0; i < 2; ++i) {
            const int lid = lids[i];
            LayerStore& ls = layers_[i];
            ls = LayerStore{};
            ls.layer_id = lid;

            // 1. Prefer TP4 4 KiB packed shard `engram_L{lid}_rank{r}.bin` in pack_dir or DS41_ENGRAM_DIR
            std::string split_name = "engram_L" + std::to_string(lid) + "_rank" + std::to_string(rank) + ".bin";
            std::string cand_path;
            if (!pack_dir.empty() && file_exists_regular(pack_dir + "/" + split_name)) {
                cand_path = pack_dir + "/" + split_name;
            } else if (!engram_dir.empty() && file_exists_regular(engram_dir + "/" + split_name)) {
                cand_path = engram_dir + "/" + split_name;
            }

            if (!cand_path.empty()) {
                ds41::engram::ReaderOptions ropts{};
                ropts.use_o_direct = true;
                ropts.allow_o_direct_fallback = true;
                ropts.enable_io_uring = true;
                ropts.register_staging_slab = true;
                ropts.ring_depth = 512u;
                ropts.slab_bytes = 16u * 1024u * 1024u; // 16 MiB registered slab (4096 x 4 KiB pages)

                auto rdr = std::make_unique<ds41::engram::RawUringEngramReader>();
                if (rdr->open(cand_path, ropts)) {
                    if (i == 0) ls.read_rings.open(cand_path, ropts, ds41::engram::read_rings_from_env());
                    // Pass 18B: Auto-detect Balanced Head-to-Rank V2 header (`DS41ENG2`) on page 0;
                    // falls back 100% transparently to existing headerless V1 contiguous sharding!
                    bool detected_v2 = false;
                    ds41::engram::BalancedShardHeaderV2 v2_hdr{};
                    if (rdr->file_size() >= 2u * ds41::engram::kPageBytes) {
                        uint8_t page0[ds41::engram::kBalancedShardHeaderBytes];
                        const int probe_fd = ::open(cand_path.c_str(), O_RDONLY);
                        if (probe_fd >= 0) {
                            const ssize_t nr = ::pread(probe_fd, page0, sizeof(page0), 0);
                            ::close(probe_fd);
                            if (nr != static_cast<ssize_t>(sizeof(page0))) return false;
                            if (std::memcmp(page0, ds41::engram::kBalancedShardMagicV2, 8) == 0) {
                                detected_v2 = ds41::engram::decode_balanced_shard_header_v2(page0, v2_hdr) &&
                                    ds41::engram::validate_balanced_shard_header_v2(
                                        v2_hdr, static_cast<uint32_t>(lid), static_cast<uint32_t>(rank),
                                        static_cast<uint32_t>(world_size), rdr->file_size());
                                if (!detected_v2 || v2_hdr.total_rows != default_rows[i]) return false;
                            }
                        } else {
                            return false;
                        }
                    }

                    if (detected_v2) {
                        ls.reader = std::move(rdr);
                        ls.is_packed4k = true;
                        ls.is_balanced_v2 = true;
                        ls.balanced_hdr = v2_hdr;
                        ls.data_byte_offset = v2_hdr.data_offset_bytes;
                        ls.total_rows = v2_hdr.total_rows;
                        ls.part_rows = v2_hdr.local_rows;
                        ls.start_row = 0;
                        ls.end_row = v2_hdr.total_rows;
                        ls.active = true;
                        if (first_opened_path.empty()) first_opened_path = cand_path;
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%d attached Engram L%d balanced-v2 '%s' (local=%llu/%llu rows, 2+2+2 heads, uring=%d, odirect=%d, slab=16MiB, qd=512)\n",
                            rank, lid, cand_path.c_str(),
                            static_cast<unsigned long long>(v2_hdr.local_rows),
                            static_cast<unsigned long long>(v2_hdr.total_rows),
                            ls.reader->using_io_uring() ? 1 : 0,
                            ls.reader->is_o_direct() ? 1 : 0);
                        continue;
                    }

                    const uint64_t file_pages = rdr->file_size() / ds41::engram::kPageBytes;
                    const uint64_t max_local_rows = file_pages * ds41::engram::kRowsPerPackedPage;
                    if (max_local_rows > 0) {
                        uint64_t tot = default_rows[i];
                        uint64_t part = (tot + static_cast<uint64_t>(world_size) - 1u) / static_cast<uint64_t>(world_size);
                        uint64_t start_r = std::min(static_cast<uint64_t>(rank) * part, tot);
                        uint64_t end_r = std::min(static_cast<uint64_t>(rank + 1) * part, tot);
                        if (max_local_rows < end_r - start_r) return false;
                        ls.reader = std::move(rdr);
                        ls.is_packed4k = true;
                        ls.is_balanced_v2 = false;
                        ls.data_byte_offset = 0u;
                        ls.total_rows = tot;
                        ls.part_rows = part;
                        ls.start_row = start_r;
                        ls.end_row = end_r;
                        ls.active = true;
                        if (first_opened_path.empty()) first_opened_path = cand_path;
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%d attached Engram L%d packed4k '%s' (rows=[%llu..%llu)/%llu, uring=%d, odirect=%d, slab=16MiB, qd=512)\n",
                            rank, lid, cand_path.c_str(),
                            static_cast<unsigned long long>(start_r),
                            static_cast<unsigned long long>(end_r),
                            static_cast<unsigned long long>(tot),
                            ls.reader->using_io_uring() ? 1 : 0,
                            ls.reader->is_o_direct() ? 1 : 0);
                        continue;
                    }
                }
            }

            // 2. Fallback: raw safetensors shard `model-00047/48-of-00048.safetensors` via DS41_ENGRAM_DIR
            if (!engram_dir.empty()) {
                std::string raw_path = engram_dir + "/" + raw_names[i];
                if (file_exists_regular(raw_path)) {
                    uint64_t w_off = 0, w_nb = 0, w_rows = 0;
                    uint64_t s_off = 0, s_nb = 0, s_rows = 0;
                    const std::string w_name = "layers." + std::to_string(lid) + ".engram.embed.weight";
                    const std::string s_name = "layers." + std::to_string(lid) + ".engram.embed.scale";
                    if (parse_safetensors_tensor_offsets(raw_path, w_name, w_off, w_nb, w_rows) &&
                        parse_safetensors_tensor_offsets(raw_path, s_name, s_off, s_nb, s_rows) &&
                        w_rows == default_rows[i] && w_rows == s_rows &&
                        w_nb == w_rows * ds41::engram::kPhysicalFp8Bytes &&
                        s_nb == s_rows * ds41::engram::kPhysicalScaleBytes) {
                        ds41::engram::ReaderOptions ropts{};
                        ropts.use_o_direct = true;
                        ropts.allow_o_direct_fallback = true;
                        ropts.enable_io_uring = true;
                        ropts.register_staging_slab = true;
                        ropts.ring_depth = 512u;
                        ropts.slab_bytes = 16u * 1024u * 1024u;
                        auto rdr = std::make_unique<ds41::engram::RawUringEngramReader>();
                        if (rdr->open(raw_path, ropts) &&
                            w_off <= rdr->file_size() && w_nb <= rdr->file_size() - w_off &&
                            s_off <= rdr->file_size() && s_nb <= rdr->file_size() - s_off) {
                            ls.reader = std::move(rdr);
                            ls.is_packed4k = false;
                            ls.total_rows = w_rows;
                            ls.part_rows = w_rows;
                            ls.start_row = 0;
                            ls.end_row = w_rows;
                            ls.w_file_off = w_off;
                            ls.s_file_off = s_off;
                            ls.active = true;
                            if (first_opened_path.empty()) first_opened_path = raw_path;
                            std::fprintf(stderr,
                                "[ds41_engine] rank=%d attached Engram L%d raw safetensors '%s' (rows=%llu, uring=%d, odirect=%d, slab=16MiB, qd=512)\n",
                                rank, lid, raw_path.c_str(),
                                static_cast<unsigned long long>(w_rows),
                                ls.reader->using_io_uring() ? 1 : 0,
                                ls.reader->is_o_direct() ? 1 : 0);
                        }
                    }
                }
            }
        }

        if (!layers_[0].active || !layers_[1].active) return false;
        if (!first_opened_path.empty()) {
            cache_enabled_ = false;

            // Create H2D completion events for zero-race pinned buffer reuse (Pass 13 audit P1-8:
            // fail closed if any CUDA event creation fails rather than silently disabling fencing!).
            for (int i = 0; i < 2; ++i) {
                const cudaError_t ev_err = cudaEventCreateWithFlags(&pf_h2d_ev_[i], cudaEventDisableTiming);
                if (ev_err != cudaSuccess) {
                    pf_h2d_ev_[i] = nullptr;
                    std::fprintf(stderr,
                        "[ds41_engine] rank=%d FATAL: Engram cudaEventCreateWithFlags(pf_h2d_ev_[%d]) failed: %s\n",
                        rank, i, cudaGetErrorString(ev_err));
                    close();
                    return false;
                }
                pf_h2d_ev_recorded_[i] = false;
                pf_h2d_stream_[i] = nullptr;
            }
            {
                const cudaError_t ev_err = cudaEventCreateWithFlags(&sync_h2d_ev_, cudaEventDisableTiming);
                if (ev_err != cudaSuccess) {
                    sync_h2d_ev_ = nullptr;
                    std::fprintf(stderr,
                        "[ds41_engine] rank=%d FATAL: Engram cudaEventCreateWithFlags(sync_h2d_ev_) failed: %s\n",
                        rank, cudaGetErrorString(ev_err));
                    close();
                    return false;
                }
                sync_h2d_ev_recorded_ = false;
                sync_h2d_stream_ = nullptr;
            }

            // Idea #2 (`DS41_ENGRAM_INGRAPH_WAIT=1`): Allocate fixed-address double-buffered
            // pinned+mapped 264B raw slots + control + telemetry (2.33 MiB total, only when opted in).
            if (ingraph_wait_enabled_) {
                auto alloc_mapped_raw = [&](void** hp, void** dp, size_t bytes, const char* tag) -> bool {
                    void* h = nullptr;
                    cudaError_t err = cudaHostAlloc(&h, bytes, cudaHostAllocMapped);
                    if (err != cudaSuccess) {
                        std::fprintf(stderr, "[ds41_engine] rank=%d FATAL: Engram %s cudaHostAlloc(%zu) failed: %s\n",
                                     rank, tag, bytes, cudaGetErrorString(err));
                        return false;
                    }
                    std::memset(h, 0, bytes);
                    void* d = nullptr;
                    err = cudaHostGetDevicePointer(&d, h, 0);
                    if (err != cudaSuccess) {
                        (void)cudaFreeHost(h);
                        std::fprintf(stderr, "[ds41_engine] rank=%d FATAL: Engram %s cudaHostGetDevicePointer failed: %s\n",
                                     rank, tag, cudaGetErrorString(err));
                        return false;
                    }
                    *hp = h;
                    *dp = d;
                    return true;
                };
                bool ig_ok = true;
                for (int i = 0; i < 2 && ig_ok; ++i) {
                    void* hc = nullptr; void* dc = nullptr;
                    void* hr = nullptr; void* dr = nullptr;
                    void* ht = nullptr; void* dt = nullptr;
                    ig_ok =
                        alloc_mapped_raw(&hc, &dc,
                                         static_cast<size_t>(ds41::engram_ingraph::kNumSlots) *
                                             sizeof(ds41::engram_ingraph::EngramMappedSlotCtrl),
                                         "ingraph_ctrl") &&
                        alloc_mapped_raw(&hr, &dr,
                                         static_cast<size_t>(ds41::engram_ingraph::kNumSlots) *
                                             ds41::engram_ingraph::kSlotStrideBytes,
                                         "ingraph_raw") &&
                        alloc_mapped_raw(&ht, &dt,
                                         sizeof(ds41::engram_ingraph::EngramWaitTelemetry),
                                         "ingraph_telem");
                    if (hc) { ingraph_ctrl_h_[i]  = static_cast<ds41::engram_ingraph::EngramMappedSlotCtrl*>(hc); ingraph_ctrl_d_[i]  = static_cast<ds41::engram_ingraph::EngramMappedSlotCtrl*>(dc); }
                    if (hr) { ingraph_raw_h_[i]   = static_cast<uint8_t*>(hr);                                   ingraph_raw_d_[i]   = static_cast<uint8_t*>(dr); }
                    if (ht) { ingraph_telem_h_[i] = static_cast<ds41::engram_ingraph::EngramWaitTelemetry*>(ht);  ingraph_telem_d_[i] = static_cast<ds41::engram_ingraph::EngramWaitTelemetry*>(dt); }
                }
                if (!ig_ok) {
                    close();
                    return false;
                }
                ingraph_slots_ready_ = true;
            }

            // Start persistent background prefetch thread (overlaps L1 with L0, L14 with L2..L13)
            if (prefetch_enabled_) {
                start_prefetch_thread();
            }

            // Start bg-APST = 7 ms keepalive thread to hold GB10 NVMe in PS0!
            (void)apst_keepalive_.start(first_opened_path, ds41::engram::kDefaultApstIntervalMs, true, -1);
            any_active_ = true;
            if (!defer_hot_cache) {
                (void)init_hot_cache(kv_budget_mib, ds41::engram_pw::kDefaultSafetyFloorMiB);
            }
            return true;
        }
        return false;
    }

    // Live MemAvailable already excludes the allocated KV pool. Only reserve
    // pending KV here, and report the resident allocation separately.
    bool init_hot_cache(
        size_t kv_budget_mib = 0u,
        size_t safety_floor_mib = ds41::engram_pw::kPostRuntimeSafetyFloorMiB,
        size_t resident_kv_mib = 0u
    ) {
        if (!any_active_) return false;
        wait_prefetch_idle();

        const size_t eff_safety_floor =
            std::max<size_t>(safety_floor_mib, ds41::engram_pw::kMinSafetyFloorMiB);
        size_t mem_avail_mib = 0u;
        const bool has_mem_avail = read_proc_memavailable_mib(mem_avail_mib);
        const auto cache_auto_res = ds41::engram_pw::resolve_engram_cache_mib_from_env(
            mem_avail_mib, has_mem_avail, kv_budget_mib, eff_safety_floor);
        const size_t cache_mb = cache_auto_res.cache_mib;
        std::fprintf(stderr,
            "[ds41_engram] rank=%d cache_mib=%zu (mode=%s, avail=%zu MiB, kv_est=%zu MiB, kv_pending=%zu MiB, safety_floor=%zu MiB, post_free=%zu MiB, hard_clamped=%d)\n",
            rank_, cache_mb, cache_auto_res.used_auto_mode ? "auto" : "explicit",
            mem_avail_mib, resident_kv_mib + kv_budget_mib, kv_budget_mib, eff_safety_floor,
            cache_auto_res.post_alloc_free_mib,
            cache_auto_res.clamped_by_hard_floor ? 1 : 0);

        cache_enabled_ = false;
        if (cache_mb > 0u) {
            ds41::engram::HotCacheConfig hcfg{};
            hcfg.entry_bytes = ds41::engram::kPhysicalRowBytes; // 264 B (256 FP8 + 8 UE8M0)
            hcfg.tier1_budget_bytes = 0u;
            hcfg.tier2_budget_bytes = cache_mb * 1024ull * 1024ull;
            hcfg.combined_budget_bytes = hcfg.tier2_budget_bytes;
            hcfg.verify_integrity = false; // Zero CRC overhead on hot DRAM lookups
            hcfg.admit_misses_to_tier2 = true;
            cache_enabled_ = hot_cache_.init(hcfg);
        }

        std::fprintf(stderr,
            "[ds41_engine] rank=%d Engram L1 read rings=%d\n", rank_, layers_[0].read_rings.size());
        std::fprintf(stderr,
            "[ds41_engine] rank=%d Engram runtime ready (cache=%zuMiB[auto=%d,avail=%zuMiB]/%zu rows, shards=%zu, bg_prefetch=%d, draft_pf=%d(l14_c1=%d,l14_multi=%d,forks=%d), prio_l1=%d, sparse_a2a=%d, compact_max_m=%d, gpu_deq=%d, lookahead=%d, v2=%d/%d, parallel_io=2, coalesce=%d(gap=%u))\n",
            rank_, cache_enabled_ ? cache_mb : 0u, cache_auto_res.used_auto_mode ? 1 : 0, mem_avail_mib,
            cache_enabled_ ? hot_cache_.tier2().capacity() : 0u,
            cache_enabled_ ? hot_cache_.tier2().num_shards() : 0u,
            prefetch_enabled_ ? 1 : 0,
            draft_pf_enabled_ ? 1 : 0,
            draft_pf_l14_c1_ ? 1 : 0,
            draft_pf_l14_multi_ ? 1 : 0,
            draft_pf_forks_ ? 1 : 0,
            prio_l1_mode_,
            sparse_a2a_enabled_ ? 1 : 0,
            decode_compact_roce_enabled_ ? ds41::engram_dpf::kCompactRoceMaxM : 0,
            gpu_dequant_enabled_ ? 1 : 0,
            lookahead_enabled_ ? 1 : 0,
            layers_[0].is_balanced_v2 ? 1 : 0,
            layers_[1].is_balanced_v2 ? 1 : 0,
            coalesce_enabled_ ? 1 : 0,
            coalesce_gap_pages_);
        return cache_enabled_;
    }

    static bool parse_prio_l1_enabled() noexcept {
        return ds41::engram::parse_engram_bool_env("DS41_ENGRAM_PRIO_L1", true);
    }

    static bool parse_sparse_a2a_enabled() noexcept {
        return ds41::engram::engram_sparse_a2a_enabled_from_env();
    }

    static bool parse_fuse_decode_allowed() noexcept {
        const char* fuse_env = std::getenv("DS41_ENGRAM_FUSE_DECODE");
        if (fuse_env && fuse_env[0] != '\0') return std::atoi(fuse_env) != 0;
        // Pass 12A: when 3-segment overlapped Engram CUDA Graph is active, keep L1 and L14
        // gathers independent so L1 never stalls on L14 NVMe (L14 hides behind L1..L13!).
        return !ds41::runtime::DecodeGraphGate::parse_engram_split_env();
    }

    uint64_t config_digest_u64() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        const uint8_t act = any_active_ ? 1u : 0u;
        const uint8_t pf  = (any_active_ && prefetch_enabled_) ? 1u : 0u;
        const uint8_t split_graph = ds41::runtime::DecodeGraphGate::parse_engram_split_env() ? 1u : 0u;
        const uint8_t fuse_elig =
            (pf != 0u && parse_fuse_decode_allowed() && layers_[0].active && layers_[1].active &&
             layers_[0].is_packed4k && layers_[1].is_packed4k) ? 1u : 0u;
        const uint8_t sparse_a2a = (pf != 0u && sparse_a2a_enabled_) ? 1u : 0u;
        const uint8_t async_roce = (pf != 0u && async_roce_enabled_) ? 1u : 0u;
        const uint8_t dec_compact =
            (pf != 0u && decode_compact_roce_enabled_ && gpu_dequant_enabled_ && !parse_fuse_decode_allowed()) ? 1u : 0u;
        const uint32_t compact_max_m =
            (dec_compact != 0u) ? static_cast<uint32_t>(ds41::engram_dpf::kCompactRoceMaxM) : 0u;
        h = fnv1a_update(h, &act, sizeof(act));
        h = fnv1a_update(h, &pf, sizeof(pf));
        h = fnv1a_update(h, &split_graph, sizeof(split_graph));
        h = fnv1a_update(h, &fuse_elig, sizeof(fuse_elig));
        h = fnv1a_update(h, &sparse_a2a, sizeof(sparse_a2a));
        h = fnv1a_update(h, &async_roce, sizeof(async_roce));
        const uint8_t async_prefill = sparse_a2a && async_roce_prefill_enabled_;
        h = fnv1a_update(h, &async_prefill, sizeof(async_prefill));
        h = fnv1a_update(h, &dec_compact, sizeof(dec_compact));
        h = fnv1a_update(h, &compact_max_m, sizeof(compact_max_m));
        if (c1_p43d_) {
            const uint32_t mode = 0x34334400u | (draft_pf_forks_ ? 1u : 0u) |
                                  (draft_pf_enabled_ ? 2u : 0u); // "43D"
            h = fnv1a_update(h, &mode, sizeof(mode));
        }
        if (ingraph_wait_enabled_) {
            const uint32_t ig_tag = ds41::engram_ingraph::kStartupDigestTag;
            h = fnv1a_update(h, &ig_tag, sizeof(ig_tag));
        }
        for (int i = 0; i < 2; ++i) {
            const uint8_t la = layers_[i].active ? 1u : 0u;
            const uint8_t pk = layers_[i].is_packed4k ? 1u : 0u;
            const uint8_t v2 = layers_[i].is_balanced_v2 ? 1u : 0u;
            const uint64_t tr = layers_[i].total_rows;
            h = fnv1a_update(h, &la, sizeof(la));
            h = fnv1a_update(h, &pk, sizeof(pk));
            h = fnv1a_update(h, &v2, sizeof(v2));
            h = fnv1a_update(h, &tr, sizeof(tr));
        }
        return h;
    }

    void set_vision_enabled(bool en) noexcept { vision_enabled_ = en; }

    // Same geometry as the runtime's Mode 4 candidate. The runtime checks
    // resident scratch and agrees across ranks before it starts Engram RoCE.
    static int prefetch_split(int tokens, bool block_pp = false) {
        const char* a2a = std::getenv("DS41_SP_WO_A2A");
        if (block_pp || tokens < parse_sp_min_m() || (a2a && *a2a && std::atoi(a2a) == 0)) return 0;
        auto cfg = ds41::pingpong::PingPongConfig::from_env();
        cfg.total_tokens = tokens;
        const auto plan = ds41::pingpong::select_pingpong_mode(cfg);
        return plan.selected_mode != ds41::pingpong::PingPongMode::kSingleBatch && plan.split.valid
            ? plan.split.a_tokens : 0;
    }

    // Pass 14B: Pre-allocate and page-touch pinned host Engram buffers, scratch vectors,
    // and worker thread pools once at startup so the first large prefill prompt pays
    // zero Linux/CUDA first-touch page faults or cudaHostAlloc stalls!
    size_t pretouch_for_max_batch(int max_prefill_chunk) {
        if (!any_active_ || max_prefill_chunk <= 0) return 0u;
        wait_prefetch_idle();

        size_t touched_bytes = 0u;
        auto touch_pinned = [&](PinnedHostBuf<__nv_bfloat16>& buf, size_t elems, HostWorkerPool& pool) {
            if (elems == 0u) return;
            if (!buf.ensure(elems)) return;
            auto* bytes_ptr = reinterpret_cast<uint8_t*>(buf.data());
            const size_t nbytes = elems * sizeof(__nv_bfloat16);
            if (nbytes >= 262144u) {
                pool.parallel_for(nbytes, 65536u, [&](size_t s, size_t e) {
                    std::memset(bytes_ptr + s, 0, e - s);
                });
            } else {
                std::memset(bytes_ptr, 0, nbytes);
            }
            touched_bytes += nbytes;
        };

        const int m_sp_stride = (max_prefill_chunk + 3) / 4;
        const size_t pad_M = (world_size_ == 4 && max_prefill_chunk >= sp_min_m_)
            ? (static_cast<size_t>(m_sp_stride) * 4u)
            : static_cast<size_t>(max_prefill_chunk);

        for (int li = 0; li < 2; ++li) {
            if (!layers_[li].active || !layers_[li].reader) continue;
            const bool sparse_elig = is_sp_sparse_a2a_eligible(li, max_prefill_chunk, /*fused_decode=*/false);
            const size_t pf_rows = sparse_elig ? static_cast<size_t>(m_sp_stride) : pad_M;
            const size_t compact_pretouch_m = static_cast<size_t>(
                std::min(max_prefill_chunk, ds41::engram_dpf::kCompactRoceMaxM));
            const size_t min_dec_raw_bytes =
                (gpu_dequant_enabled_ && decode_compact_roce_enabled_ && layers_[li].is_packed4k)
                    ? (compact_pretouch_m * ds41::runtime::kEngramRowsPerLayer * ds41::engram::kPhysicalRowBytes)
                    : 0u;
            if ((sparse_elig && gpu_dequant_enabled_) || min_dec_raw_bytes > 0u) {
                const size_t sparse_raw_bytes = (sparse_elig && gpu_dequant_enabled_)
                    ? (pf_rows * ds41::runtime::kEngramRowsPerLayer * ds41::engram::kPhysicalRowBytes)
                    : 0u;
                const size_t raw_bytes = std::max(sparse_raw_bytes, min_dec_raw_bytes);
                if (pf_raw_buf_[li].ensure(raw_bytes)) {
                    uint8_t* ptr = pf_raw_buf_[li].data();
                    if (raw_bytes >= 262144u) {
                        pool_for(li).parallel_for(raw_bytes, 65536u, [&](size_t s, size_t e) {
                            std::memset(ptr + s, 0, e - s);
                        });
                    } else {
                        std::memset(ptr, 0, raw_bytes);
                    }
                    touched_bytes += raw_bytes;
                }
                (void)ensure_device_raw_stage(raw_bytes);
            }
            if (!(sparse_elig && gpu_dequant_enabled_)) {
                touch_pinned(pf_buf_[li], pf_rows * ds41::runtime::kEngramFlatDim, pool_for(li));
            }

            // Pre-allocate and fault per-layer scratch vector pages to avoid first-prompt mmap/faults.
            auto touch_vec = [](auto& vec, size_t n) {
                if (n == 0u) return;
                vec.resize(n);
                auto* bytes = reinterpret_cast<uint8_t*>(vec.data());
                const size_t nbytes = n * sizeof(vec[0]);
                for (size_t off = 0u; off < nbytes; off += 4096u) {
                    bytes[off] = 0u;
                }
                if (nbytes > 0u) bytes[nbytes - 1u] = 0u;
                vec.clear();
            };
            auto& sc = pf_scratch_[li];
            const size_t total_req = static_cast<size_t>(max_prefill_chunk) * ds41::runtime::kEngramRowsPerLayer;
            const size_t est_k = total_req / static_cast<size_t>(std::max(1, world_size_)) + 256u;
            touch_vec(sc.row_ids, total_req);
            touch_vec(sc.owned_out_idx, est_k);
            touch_vec(sc.owned_gids, est_k);
            touch_vec(sc.raw_rows, est_k * ds41::engram::kPhysicalRowBytes);
            touch_vec(sc.miss_indices, est_k);
            if (cache_enabled_) sc.cache_lookups.reserve(est_k);
            if (sparse_elig) {
                const size_t est_per_peer = (est_k / 4u + 128u) * ds41::engram::kSparseA2aEntryBytes;
                for (int q = 0; q < 4; ++q) {
                    if (q != rank_) touch_vec(sc.sparse_tx[static_cast<size_t>(q)], est_per_peer);
                }
                touch_vec(sc.sparse_own_indices, est_k / 4u + 128u);
            }
        }

        // Decode fused buffer (2 x 96 rows) + synchronous fallback buffer (<= 256 rows)
        if (layers_[0].active && layers_[1].active && layers_[0].is_packed4k && layers_[1].is_packed4k) {
            touch_pinned(pf_fused_buf_, 2u * 96u * ds41::runtime::kEngramFlatDim, engram_pool_l1_);
        }
        const size_t sync_rows = static_cast<size_t>(std::min(max_prefill_chunk, 256));
        touch_pinned(h_bf16_rows_, sync_rows * ds41::runtime::kEngramFlatDim, engram_pool_l1_);
        return touched_bytes;
    }

    void close(bool free_ingraph_mapped = true) {
        cancel_pending_ingraph();
        stop_prefetch_thread();
        engram_pool_l1_.stop();
        engram_pool_l14_.stop();
        apst_keepalive_.stop();
        const bool can_free_ig = free_ingraph_mapped && !ingraph_quarantined_;
        for (int i = 0; i < 2; ++i) {
            if (pf_h2d_ev_[i]) {
                (void)wait_h2d_event_safe(pf_h2d_ev_[i], pf_h2d_ev_recorded_[i], pf_h2d_stream_[i], "close_pf");
                (void)cudaEventDestroy(pf_h2d_ev_[i]);
                pf_h2d_ev_[i] = nullptr;
            }
            pf_h2d_ev_recorded_[i] = false;
            pf_h2d_stream_[i] = nullptr;
            pf_buf_[i].free_buf();
            pf_raw_buf_[i].free_buf();
            parked_.buf[i].free_buf();
            parked_.raw_buf[i].free_buf();
            if (can_free_ig) {
                if (ingraph_ctrl_h_[i])  { (void)cudaFreeHost(ingraph_ctrl_h_[i]); }
                if (ingraph_raw_h_[i])   { (void)cudaFreeHost(ingraph_raw_h_[i]); }
                if (ingraph_telem_h_[i]) { (void)cudaFreeHost(ingraph_telem_h_[i]); }
            }
            ingraph_ctrl_h_[i]  = nullptr; ingraph_ctrl_d_[i]  = nullptr;
            ingraph_raw_h_[i]   = nullptr; ingraph_raw_d_[i]   = nullptr;
            ingraph_telem_h_[i] = nullptr; ingraph_telem_d_[i] = nullptr;
        }
        ingraph_slots_ready_ = false;
        ingraph_quarantined_ = false;
        pf_ingraph_seq_ = 0ULL;
        drop_parked_batch();
        if (d_engram_raw_stage_) {
            (void)cudaFree(d_engram_raw_stage_);
            d_engram_raw_stage_ = nullptr;
            d_engram_raw_stage_cap_ = 0u;
        }
        clear_lookahead_state();
        pf_fused_buf_.free_buf();
        pf_fused_decode_ = false;
        pf_fused_alloc_ok_ = false;
        if (sync_h2d_ev_) {
            (void)wait_h2d_event_safe(sync_h2d_ev_, sync_h2d_ev_recorded_, sync_h2d_stream_, "close_sync");
            (void)cudaEventDestroy(sync_h2d_ev_);
            sync_h2d_ev_ = nullptr;
        }
        sync_h2d_ev_recorded_ = false;
        sync_h2d_stream_ = nullptr;
        h_bf16_rows_.free_buf();
        for (auto& ls : layers_) {
            if (ls.reader) {
                ls.reader->close();
                ls.reader.reset();
            }
            ls = LayerStore{};
        }
        cache_enabled_ = false;
        any_active_ = false;
    }

    bool any_active() const noexcept { return any_active_; }

    // Pass 16J Target 1: Incremental Draft-Depth L1 Engram NVMe Prefetch!
    // Called at t=0 of speculative decode (BEFORE DSpark finishes!) on all 4 ranks:
    //   - Phase 0: Immediately submits io_uring READ_FIXED for all B root tokens `cur_tok` at `base_pos`.
    //   - Phase j=0..K-1: Polls GPU->CPU `DsparkStreamMailbox` and submits io_uring READ_FIXED for
    //     each newly sampled `draft_j` while GPU is still drafting `draft_{j+1}..draft_{K-1}` + L0!
    //   - Stores exact 264 B raw rows in O(1)-reset `step_pf_cache_` (100% 0-ULP, ZERO RoCE!).
    bool start_draft_prefetch(
        const int32_t* slot_ids,
        const int32_t* in_tokens,
        const int32_t* anchor_positions,
        int B,
        int K,
        const ds41::engram_dpf::DsparkStreamMailbox* mb,
        ds41::c1_pipe::DraftStream queued = {},
        const ds41::c1_pipe::Plan* plan = nullptr
    ) {
        if (!any_active_ || !prefetch_enabled_ || !pf_thread_started_ || !draft_pf_enabled_ ||
            !layers_[0].active || !layers_[0].reader ||
            !slot_ids || !in_tokens || !anchor_positions ||
            B <= 0 || B > ds41::engram_dpf::kMaxDraftBatch ||
            K <= 0 || K > ds41::engram_dpf::kMaxDraftDepth) {
            return false;
        }
        wait_prefetch_idle();
        step_pf_cache_.begin_step();
        step_pf_cache_l14_.begin_step();
        draft_pf_l1_done_phase_.store(-1, std::memory_order_release);

        for (int b = 0; b < B; ++b) {
            const int32_t slot = slot_ids[b];
            const int32_t base_pos = anchor_positions[b] + 1;
            draft_pf_in_toks_[static_cast<size_t>(b)] = in_tokens[b];
            for (int sh = 0; sh < 3; ++sh) {
                draft_pf_hist3_[static_cast<size_t>(b)][static_cast<size_t>(sh)] = ds41::kEngramPadTokenId;
            }
            for (int sh = 0; sh < 3; ++sh) {
                int64_t tv = ds41::kEngramPadTokenId;
                const int32_t p = base_pos - (sh + 1);
                if (slot_history_ && slot >= 0 && static_cast<size_t>(slot) < slot_history_->size()) {
                    const auto& hist = (*slot_history_)[static_cast<size_t>(slot)];
                    if (p >= 0 && static_cast<size_t>(p) < hist.size()) {
                        tv = static_cast<int64_t>(hist[static_cast<size_t>(p)]);
                    }
                }
                if (plan) tv = ds41::c1_pipe::history_token(*plan, queued.slot->packet, p, int32_t(tv));
                if (vision_enabled_ && tv == static_cast<int64_t>(ds41::kImageTokenId)) break; // never cross image boundary
                draft_pf_hist3_[static_cast<size_t>(b)][static_cast<size_t>(sh)] = tv;
            }
        }

        const bool run_l14_draft_pf =
            (B == 1 ? draft_pf_l14_c1_ : draft_pf_l14_multi_) && layers_[1].active && (layers_[1].reader != nullptr);
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_mode_ = PfJobMode::DraftIncremental;
            draft_pf_B_ = B;
            draft_pf_K_ = K;
            draft_pf_mb_ = mb;
            draft_pf_stream_ = queued;
            pf_M_ = 0;
            pf_layer_active_[0] = true;
            pf_layer_active_[1] = run_l14_draft_pf;
            draft_pf_stop_.store(false, std::memory_order_release);
            pf_cancel_.store(false, std::memory_order_release);
            ++pf_job_gen_;
        }
        pf_cv_.notify_all();
        return true;
    }

    // Pass 25A: Non-blocking stop signal for incremental draft prefetch.
    // Called on Rank 0 right BEFORE `broadcast_forward()` so Rank 0's draft prefetch halts
    // immediately without stalling `broadcast_forward()` to Ranks 1..3!
    void signal_stop_draft_prefetch() noexcept {
        if (!pf_thread_started_) return;
        draft_pf_stop_.store(true, std::memory_order_release);
    }

    // Stops incremental draft polling and joins any in-flight L1/L14 NVMe read while KEEPING
    // `step_pf_cache_` & `step_pf_cache_l14_` hot for the immediately following `start_prefetch_for_batch()`!
    void finish_draft_prefetch() noexcept {
        if (!pf_thread_started_) return;
        // A lookahead batch can occupy the same workers. If its layout
        // changes before RoCE is armed, disarm it before waiting for idle.
        signal_stop_draft_prefetch();
        wait_prefetch_idle();
    }

    struct DraftPrefetchScopeGuard {
        ExternalEngramStore* store = nullptr;
        // Pass 18E: Keep incremental draft prefetch running across the DSpark->forward gap
        // (so tail draft_{K-1} + L14 rows finish before `start_prefetch_for_batch()` joins!).
        void keep_running_until_forward() noexcept { store = nullptr; }
        ~DraftPrefetchScopeGuard() {
            if (store) store->finish_draft_prefetch();
        }
    };

    // Kick off async background NVMe + HotCache + dequant prefetch for BOTH L1 and L14
    // at t=0 (BEFORE broadcast_forward / embed / L0)! Strictly touches ONLY local NVMe/RAM
    // (zero RoCE calls -> zero race with hypercube_allreduce_f32!).
    // Idempotent: if an identical batch+split prefetch is already active, returns false without restarting.
    bool start_prefetch_for_batch(
        const int32_t* slot_ids,
        const int32_t* token_ids,
        const int32_t* positions,
        int M,
        bool pingpong_ab_split = false,
        int ma_tokens = 0
    ) {
        if (!any_active_ || !prefetch_enabled_ || !pf_thread_started_ || M <= 0 || !slot_ids || !positions) {
            return false;
        }
        const bool valid_pp = pingpong_ab_split && (ma_tokens > 0) && (ma_tokens < M) &&
                              ((ma_tokens & 3) == 0);
        const int eff_ma = valid_pp ? ma_tokens : 0;

        // Idempotent fast-path: outer caller (e.g. ds41_engine prefill before broadcast_forward)
        // may already have launched this exact batch+layout prefetch!
        if (pf_M_ == M && pf_pp_ab_split_ == valid_pp && pf_pp_ma_ == eff_ma &&
            static_cast<int>(batch_slots_.size()) == M &&
            static_cast<int>(batch_positions_.size()) == M &&
            std::memcmp(slot_ids, batch_slots_.data(), static_cast<size_t>(M) * sizeof(int32_t)) == 0 &&
            std::memcmp(positions, batch_positions_.data(), static_cast<size_t>(M) * sizeof(int32_t)) == 0 &&
            ((token_ids != nullptr) == batch_has_tokens_) &&
            (!token_ids ||
             (static_cast<int>(batch_tokens_.size()) == M &&
              std::memcmp(token_ids, batch_tokens_.data(), static_cast<size_t>(M) * sizeof(int32_t)) == 0))) {
            return false;
        }

        // Deterministic across all 4 ranks: fuse [L1 | L14] into ONE RoCE gather on decode (M <= 96)
        // ONLY when 3-segment Engram CUDA Graph is disabled; otherwise keep L1 & L14 decoupled so
        // L1 overlaps Graph A (embed+L0) and L14 overlaps Graph B (L1..L13)!
        const bool fuse_decode =
            parse_fuse_decode_allowed() &&
            (M <= 96) &&
            layers_[0].active && layers_[1].active &&
            layers_[0].reader && layers_[1].reader &&
            layers_[0].is_packed4k && layers_[1].is_packed4k;

        // Pass 26D: Zero-Wait Non-Blocking Draft->Batch Handoff!
        // `DraftIncremental` NEVER touches `batch_*`, `pf_scratch_*`, `pf_layer_*`, `pf_buf_*`, or
        // `pf_raw_buf_*` (it only writes `draft_pf_scratch_*` & single-thread `step_pf_cache_*`).
        // So when transitioning from `DraftIncremental` -> non-fused `Batch`, we signal
        // `draft_pf_stop_=true` and publish the new `Batch` job WITHOUT blocking the main engine
        // thread — GPU Segment A (`embed + L0`) launches immediately at t=0.002 ms while any
        // in-flight draft NVMe read finishes on `pf_threads_[li]`, commits to `step_pf_cache_`,
        // and immediately chains into the `Batch` job on the same thread (ZERO data race!).
        bool zero_wait_draft_handoff = false;
        if (!fuse_decode) {
            std::lock_guard<std::mutex> lk(pf_mu_);
            if (pf_mode_ == PfJobMode::DraftIncremental) {
                draft_pf_stop_.store(true, std::memory_order_release);
                zero_wait_draft_handoff = true;
            }
        }
        if (!zero_wait_draft_handoff) {
            finish_draft_prefetch();
        }

        batch_slots_.assign(slot_ids, slot_ids + M);
        if (token_ids) {
            batch_tokens_.assign(token_ids, token_ids + M);
            batch_has_tokens_ = true;
        } else {
            batch_tokens_.clear();
            batch_has_tokens_ = false;
        }
        batch_positions_.assign(positions, positions + M);
        snapshot_toks4(slot_ids, token_ids, positions, M, batch_toks4_);

        bool fused_alloc_ok = true;
        if (fuse_decode) {
            for (int li = 0; li < 2; ++li) {
                if (!wait_h2d_event_safe(
                        pf_h2d_ev_[li], pf_h2d_ev_recorded_[li], pf_h2d_stream_[li], "pf_fused_reuse")) {
                    fused_alloc_ok = false;
                    break;
                }
            }
            if (fused_alloc_ok) {
                const size_t full_elems = static_cast<size_t>(M) * ds41::runtime::kEngramFlatDim;
                fused_alloc_ok = pf_fused_buf_.ensure(2u * full_elems);
            }
        }

        const bool any_sparse =
            is_sp_sparse_a2a_eligible(0, M, fuse_decode) ||
            is_sp_sparse_a2a_eligible(1, M, fuse_decode);
        const bool compact_m_ok = ds41::engram_dpf::can_use_compact_roce_m(M, sp_min_m_);

        const bool async_roce =
            async_roce_enabled_ &&
            !fuse_decode &&
            !any_sparse &&
            compact_m_ok &&
            (cluster_ != nullptr) &&
            cluster_->can_async_engram_roce(M) &&
            (!layers_[0].active || layers_[0].is_packed4k) &&
            (!layers_[1].active || layers_[1].is_packed4k) &&
            (layers_[0].active || layers_[1].active);
        bool async_roce_ready = async_roce;
        if (async_roce_ready) {
            async_roce_ready = cluster_->prepare_for_async_engram_roce();
        }

        const bool decode_compact =
            decode_compact_roce_enabled_ &&
            gpu_dequant_enabled_ &&
            !fuse_decode &&
            !any_sparse &&
            compact_m_ok &&
            (world_size_ == 4) &&
            (cluster_ != nullptr) &&
            cluster_->can_compact_engram_roce(M) &&
            (!layers_[0].active || layers_[0].is_packed4k) &&
            (!layers_[1].active || layers_[1].is_packed4k) &&
            (layers_[0].active || layers_[1].active);

        const bool async_prefill_capable =
            async_roce_prefill_enabled_ &&
            !fuse_decode &&
            any_sparse &&
            (M > 96) &&
            (cluster_ != nullptr) &&
            cluster_->can_async_prefill_engram_roce();

        // Idea #2 (`DS41_ENGRAM_INGRAPH_WAIT=1`): Arm double-buffered mapped raw slot + monotonic seq.
        const bool ingraph_batch = ds41::engram_ingraph::can_arm_ingraph_batch(
            ingraph_wait_enabled_,
            decode_compact,
            async_roce_ready,
            M,
            layers_[0].active && layers_[0].is_packed4k,
            layers_[1].active && layers_[1].is_packed4k,
            ingraph_slots_ready_,
            ingraph_quarantined_);
        uint64_t next_ingraph_seq = 0ULL;
        if (ingraph_batch) {
            ingraph_seq_ = ds41::engram_ingraph::next_seq(ingraph_seq_);
            next_ingraph_seq = ingraph_seq_;
            const uint32_t sidx = ds41::engram_ingraph::slot_index_for_seq(next_ingraph_seq);
            const uint32_t exp_rows =
                static_cast<uint32_t>(M) * static_cast<uint32_t>(ds41::runtime::kEngramRowsPerLayer);
            for (int li = 0; li < 2; ++li) {
                ingraph_ctrl_h_[li][sidx].expected_rows = exp_rows;
                ingraph_ctrl_h_[li][sidx].host_pub_ns   = 0ULL;
                __atomic_store_n(
                    &ingraph_ctrl_h_[li][sidx].state_seq,
                    ds41::engram_ingraph::pack_state(next_ingraph_seq, ds41::engram_ingraph::SlotStatus::kPending),
                    __ATOMIC_RELEASE);
                __atomic_store_n(
                    &ingraph_telem_h_[li]->fault,
                    ds41::engram_ingraph::kFaultNone,
                    __ATOMIC_RELEASE);
            }
        }

            {
                std::lock_guard<std::mutex> lk(pf_mu_);
                pf_mode_ = PfJobMode::Batch;
                pf_M_ = M;
                pf_pp_ab_split_ = valid_pp;
                pf_pp_ma_ = eff_ma;
                pf_fused_decode_ = fuse_decode;
                pf_fused_alloc_ok_ = fused_alloc_ok;
                pf_async_roce_ = async_roce_ready;
                pf_decode_compact_ = decode_compact;
                pf_async_prefill_capable_ = async_prefill_capable;
                pf_ingraph_seq_ = next_ingraph_seq;
                pf_lookahead_job_ = false;
                pf_prefill_roce_mode_ = async_prefill_capable ? 0 : -1;
                pf_prefill_roce_layer_ = {{false, false}};
                pf_l1_nvme_submitted_ = false;
                pf_l1_nvme_done_ = false;
                pf_l1_roce_done_ = false;
                for (int li = 0; li < 2; ++li) {
                    pf_layer_[li] = PrefetchLayerState{};
                    pf_layer_active_[li] = true;
                }
                pf_cancel_.store(false, std::memory_order_release);
                ++pf_job_gen_;
            }
            pf_cv_.notify_all();
            return true;
    }

    // Pass 22A: Two-phase arm/disarm for background prefill Engram sparse-A2A RoCE.
    // Called inside `forward_tokens` ONLY AFTER all pre-layer `peer_links_` host collectives
    // (`cluster_all_ranks_ok`, lazy CQSP-64) finish, so L1 sparse A2A overlaps L0 (~18-57 ms)
    // and L14 sparse A2A overlaps L1..L13 (~250-700 ms) on isolated `peer_links_::qp`!
    void arm_async_prefill_roce(bool allow_async_roce, bool l1_needed, bool l14_needed) noexcept {
        if (!pf_thread_started_) return;
        bool enable = false;
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            if (pf_mode_ != PfJobMode::Batch || pf_prefill_roce_mode_ != 0) return;
            enable = allow_async_roce && pf_async_prefill_capable_;
        }
        if (enable && cluster_) {
            if (!cluster_->prepare_for_async_engram_roce()) {
                enable = false;
            }
        }
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            if (pf_mode_ != PfJobMode::Batch || pf_prefill_roce_mode_ != 0) return;
            pf_prefill_roce_layer_[0] = enable && l1_needed;
            pf_prefill_roce_layer_[1] = enable && l14_needed;
            pf_prefill_roce_mode_ = enable ? 1 : -1;
        }
        pf_cv_.notify_all();
    }

    // Pass 18B: Arm next-chunk Engram lookahead for multi-chunk 32K-128K prefill.
    // Armed on ALL 4 ranks right before `forward_tokens()` for Chunk `c`.
    // Triggered automatically once Chunk `c` finishes L14 H2D (while GPU runs L15..L39 = 250-500 ms!),
    // so Chunk `c+1`'s `start_prefetch_for_batch()` hits the idempotent fast-path with 0 ms NVMe wait!
    void arm_next_chunk_lookahead(
        int32_t slot_id,
        int32_t pos0,
        const int32_t* next_tokens,
        int next_M,
        bool next_pp_ab,
        int next_pp_ma
    ) {
        clear_lookahead_state();
        if (!any_active_ || !prefetch_enabled_ || !pf_thread_started_ || !lookahead_enabled_ ||
            slot_id < 0 || pos0 < 0 || !next_tokens || next_M < 128) {
            return;
        }
        const bool valid_pp = next_pp_ab && (next_pp_ma > 0) && (next_pp_ma < next_M) && ((next_pp_ma & 3) == 0);
        la_slots_.assign(static_cast<size_t>(next_M), slot_id);
        la_tokens_.assign(next_tokens, next_tokens + next_M);
        la_positions_.resize(static_cast<size_t>(next_M));
        for (int i = 0; i < next_M; ++i) {
            la_positions_[static_cast<size_t>(i)] = pos0 + i;
        }
        // Build exact 0-ULP 4-gram context using slot_history_ (which already holds Chunk c [0..pos0-1])
        // plus `next_tokens` for `i >= 1..3`!
        la_toks4_.resize(static_cast<size_t>(next_M) * 4u);
        const std::vector<int32_t>* hist =
            (slot_history_ && static_cast<size_t>(slot_id) < slot_history_->size())
                ? &(*slot_history_)[static_cast<size_t>(slot_id)]
                : nullptr;
        for (int m = 0; m < next_M; ++m) {
            int64_t* t4 = la_toks4_.data() + static_cast<size_t>(m) * 4u;
            ds41::vision::build_engram_toks4_with_image_boundary(
                static_cast<int64_t>(next_tokens[m]),
                [&](int sh) noexcept -> int64_t {
                    const int prev_local = m - sh;
                    if (prev_local >= 0) {
                        return static_cast<int64_t>(next_tokens[prev_local]);
                    }
                    const int32_t p = pos0 + m - sh;
                    if (hist && p >= 0 && static_cast<size_t>(p) < hist->size()) {
                        return static_cast<int64_t>((*hist)[static_cast<size_t>(p)]);
                    }
                    return ds41::kEngramPadTokenId;
                },
                t4,
                vision_enabled_);
        }
        la_M_ = next_M;
        la_pp_ab_ = valid_pp;
        la_pp_ma_ = valid_pp ? next_pp_ma : 0;
        la_armed_ = true;
        la_launched_ = false;
    }

    void clear_lookahead_state() noexcept {
        la_armed_ = false;
        la_launched_ = false;
        la_M_ = 0;
        la_pp_ab_ = false;
        la_pp_ma_ = 0;
        la_slots_.clear();
        la_tokens_.clear();
        la_positions_.clear();
        la_toks4_.clear();
    }

    // Immediately publish terminal kError sentinel for any still-pending in-graph Engram sequence
    // BEFORE waiting for GPU streams or worker idle (prevents teardown/cancel deadlocks).
    void cancel_pending_ingraph(uint64_t target_seq = 0ULL) noexcept {
        if (!ingraph_slots_ready_) return;
        uint64_t seq = target_seq;
        if (seq == 0ULL) {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_cancel_.store(true, std::memory_order_release);
            seq = pf_ingraph_seq_;
        } else {
            pf_cancel_.store(true, std::memory_order_release);
        }
        if (seq != 0ULL) {
            const uint32_t sidx = ds41::engram_ingraph::slot_index_for_seq(seq);
            for (int li = 0; li < 2; ++li) {
                if (ingraph_ctrl_h_[li] != nullptr) {
                    (void)ds41::engram_ingraph::cas_publish_state_host(
                        &ingraph_ctrl_h_[li][sidx].state_seq,
                        seq,
                        ds41::engram_ingraph::SlotStatus::kError);
                }
            }
        }
        pf_cv_.notify_all();
    }

    // Drains any remaining background prefetch work at the end of forward_tokens
    // (no-op in ~20 ns on normal completion since L14 finished 25+ layers earlier).
    void finish_batch(bool preserve_launched_lookahead = false) noexcept {
        if (!pf_thread_started_) {
            clear_lookahead_state();
            return;
        }
        if (preserve_launched_lookahead && la_launched_) {
            // Lookahead prefetch for Chunk c+1 is already running in `pf_M_`! Keep it hot!
            la_armed_ = false;
            la_launched_ = false;
            return;
        }
        clear_lookahead_state();
        uint64_t cancel_ig_seq = 0ULL;
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            draft_pf_stop_.store(true, std::memory_order_release);
            pf_cancel_.store(true, std::memory_order_release);
            cancel_ig_seq = pf_ingraph_seq_;
            pf_ingraph_seq_ = 0ULL;
        }
        // P0.3: Publish terminal kError sentinel BEFORE waiting for worker idle so a stalled
        // producer can never outlive the GPU timeout or deadlock GPU stream drain.
        if (cancel_ig_seq != 0ULL && ingraph_slots_ready_) {
            const uint32_t sidx = ds41::engram_ingraph::slot_index_for_seq(cancel_ig_seq);
            for (int li = 0; li < 2; ++li) {
                if (ingraph_ctrl_h_[li] != nullptr) {
                    (void)ds41::engram_ingraph::cas_publish_state_host(
                        &ingraph_ctrl_h_[li][sidx].state_seq,
                        cancel_ig_seq,
                        ds41::engram_ingraph::SlotStatus::kError);
                }
            }
        }
        pf_cv_.notify_all();
        if (ingraph_quarantined_) {
            bool idle = false;
            {
                std::unique_lock<std::mutex> lk(pf_mu_);
                idle = pf_cv_.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                    return !pf_layer_active_[0] && !pf_layer_active_[1];
                });
            }
            if (!idle) {
                // P1: Do NOT clear worker-owned caches or reset batch state while a stalled
                // worker may still be unwinding; leave quarantined until teardown aborts transport.
                if (world_size_ > 1 && cluster_) cluster_->mark_poisoned();
                return;
            }
        } else {
            wait_prefetch_idle();
        }
        step_pf_cache_.clear();
        step_pf_cache_l14_.clear();
        pf_M_ = 0;
        pf_pp_ab_split_ = false;
        pf_pp_ma_ = 0;
    }

    // DS41_PREFILL_SLICE: set the current batch aside so that decode can use the workers, buffers and
    // batch arrays, then put it back. Two states occur, identically on all four ranks:
    //   * the chunk's own batch, L14 not consumed yet. Its background exchange was armed before L0 on
    //     every rank, so it is allowed to complete here and is never repeated;
    //   * the next chunk's lookahead, local rows only. Its exchange is not armed, so it is parked
    //     before the exchange and continues from there once resumed.
    // Called on the engine thread with all GPU streams drained.
    bool park_batch() noexcept {
        drop_parked_batch();
        if (!pf_thread_started_) return true;
        auto& p = parked_;
        {
            std::unique_lock<std::mutex> lk(pf_mu_);
            p.unarmed = pf_mode_ == PfJobMode::Batch && pf_M_ > 0 && pf_prefill_roce_mode_ == 0;
            if (p.unarmed) {
                pf_prefill_roce_mode_ = -1;
                pf_cv_.notify_all();
            }
            pf_cv_.wait(lk, [&]() { return !pf_layer_active_[0] && !pf_layer_active_[1]; });
        }
        for (int li = 0; li < 2; ++li) {
            if (!wait_h2d_event_safe(pf_h2d_ev_[li], pf_h2d_ev_recorded_[li], pf_h2d_stream_[li], "pf_park")) return false;
        }
        swap_parked();
        p.held = true;
        pf_M_ = 0;
        pf_pp_ab_split_ = false;
        pf_pp_ma_ = 0;
        return true;
    }

    bool unpark_batch() noexcept {
        if (!parked_.held) return true;
        finish_batch(); // retire whatever decode left behind
        for (int li = 0; li < 2; ++li) {
            if (!wait_h2d_event_safe(pf_h2d_ev_[li], pf_h2d_ev_recorded_[li], pf_h2d_stream_[li], "pf_unpark")) return false;
        }
        auto& p = parked_;
        p.held = false;
        bool relaunch = false;
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            swap_parked();
            pf_mode_ = PfJobMode::Batch;
            pf_cancel_.store(false, std::memory_order_release);
            pf_rows_ready_ = {{false, false}};
            if (p.unarmed && pf_M_ > 0) {
                for (int li = 0; li < 2; ++li) {
                    if (!pf_layer_[li].ready || !pf_layer_[li].ok || pf_layer_[li].gathered ||
                        pf_layer_[li].consumed || !pf_layer_[li].sparse_a2a) continue;
                    pf_rows_ready_[li] = true;
                    relaunch = true;
                }
            }
            if (relaunch) {
                // Workers skip NVMe and cache, then wait for arm_async_prefill_roce() as before.
                for (int li = 0; li < 2; ++li) {
                    if (!pf_rows_ready_[li]) continue;
                    pf_layer_[li].ready = false;
                    pf_layer_active_[li] = true;
                }
                pf_l1_nvme_done_ = true;
                pf_l1_roce_done_ = !pf_rows_ready_[0];
                pf_prefill_roce_mode_ = 0;
                pf_prefill_roce_layer_ = {{false, false}};
                ++pf_job_gen_;
            }
            p.unarmed = false;
        }
        if (relaunch) pf_cv_.notify_all();
        return true;
    }

    // A new prefill chunk begins. Continue the lookahead parked at the previous chunk's end when it is
    // this chunk's; otherwise forget it. Depends on lockstep inputs only.
    bool resume_parked_lookahead(int32_t slot, int32_t pos0, int M) noexcept {
        const auto& p = parked_;
        if (p.held && p.M == M && M > 0 && static_cast<int>(p.slots.size()) == M &&
            p.slots[0] == slot && p.positions[0] == pos0) return unpark_batch();
        drop_parked_batch();
        return true;
    }

    // Forget a parked batch (its chunk failed or its request is gone).
    void drop_parked_batch() noexcept {
        parked_.held = false;
        parked_.unarmed = false;
    }

    struct PrefetchScopeGuard {
        ExternalEngramStore* store = nullptr;
        bool preserve_lookahead = false;
        void mark_success_preserve_lookahead() noexcept { preserve_lookahead = true; }
        ~PrefetchScopeGuard() {
            if (store) store->finish_batch(preserve_lookahead);
        }
    };

    ds41::runtime::EngramRuntimeProvider make_provider() {
        ds41::runtime::EngramRuntimeProvider prov{};
        prov.uring_readers[0] = layers_[0].active ? layers_[0].reader.get() : nullptr;
        prov.uring_readers[1] = layers_[1].active ? layers_[1].reader.get() : nullptr;
        if (!any_active_) return prov;

        prov.fetch_rows = [this](
            int layer_id,
            const int32_t* h_slot_ids,
            const int32_t* h_token_ids,
            const int32_t* h_positions,
            int M,
            __nv_bfloat16* d_engram_rows_bf16,
            cudaStream_t stream
        ) -> ds41::runtime::EngramFetchStatus {
            return this->fetch_rows_impl(
                layer_id, h_slot_ids, h_token_ids, h_positions, M, d_engram_rows_bf16, stream);
        };
        prov.start_prefetch = [this](
            const int32_t* h_slot_ids,
            const int32_t* h_token_ids,
            const int32_t* h_positions,
            int M,
            bool pingpong_ab_split,
            int ma_tokens
        ) -> bool {
            return this->start_prefetch_for_batch(
                h_slot_ids, h_token_ids, h_positions, M, pingpong_ab_split, ma_tokens);
        };
        prov.start_c1_prefetch = [this](ds41::c1_pipe::State& pipe, ds41::engram_dpf::DsparkStreamMailbox* mb) {
            // Snapshot history here, before host truncation or sibling promotion.
            const auto& slot = pipe.current();
            const auto& r = slot.packet;
            const int32_t anchor = r.kv_len - 1;
            return start_draft_prefetch(&pipe.plan.slot, &r.tokens[r.emitted - 1], &anchor,
                1, pipe.plan.draft_k, mb, {&slot, pipe.sequence, mb}, &pipe.plan);
        };
        prov.finish_prefetch = [this]() {
            this->finish_batch();
        };
        prov.arm_async_prefill_roce = [this](bool allow_async_roce, bool l1_needed, bool l14_needed) {
            this->arm_async_prefill_roce(allow_async_roce, l1_needed, l14_needed);
        };
        prov.is_ingraph_batch_expected = [this](int M) -> bool {
            const bool fuse_decode =
                parse_fuse_decode_allowed() &&
                (M > 0 && M <= 96) &&
                layers_[0].active && layers_[1].active &&
                layers_[0].is_packed4k && layers_[1].is_packed4k &&
                (world_size_ > 1) && (cluster_ != nullptr) && cluster_->is_active();
            const bool async_roce_ready =
                async_roce_enabled_ && !fuse_decode && (world_size_ > 1) && (cluster_ != nullptr) &&
                cluster_->is_active();
            const bool compact_m_ok =
                (M >= 1 && M <= ds41::engram_dpf::kCompactRoceMaxM);
            const bool decode_compact =
                decode_compact_roce_enabled_ && gpu_dequant_enabled_ && !fuse_decode &&
                compact_m_ok && (world_size_ == 4) && (cluster_ != nullptr) &&
                cluster_->can_compact_engram_roce(M) &&
                layers_[0].active && layers_[0].is_packed4k &&
                layers_[1].active && layers_[1].is_packed4k;
            return ds41::engram_ingraph::can_arm_ingraph_batch(
                ingraph_wait_enabled_, decode_compact, async_roce_ready, M,
                layers_[0].active && layers_[0].is_packed4k,
                layers_[1].active && layers_[1].is_packed4k,
                ingraph_slots_ready_, false);
        };
        prov.query_ingraph_step = [this](
            const int32_t* h_slot_ids,
            const int32_t* h_token_ids,
            const int32_t* h_positions,
            int M,
            ds41::engram_ingraph::EngramInGraphStepDesc* out_desc
        ) -> bool {
            return this->query_ingraph_step_impl(h_slot_ids, h_token_ids, h_positions, M, out_desc);
        };
        prov.wait_ingraph_layer = [this](int li, uint64_t seq, uint64_t timeout_ns) -> bool {
            return this->wait_ingraph_layer_impl(li, seq, timeout_ns);
        };
        prov.finish_ingraph_step = [this](
            uint64_t seq, uint64_t timeout_ns,
            bool* out_l1_ok, bool* out_l14_ok, bool* out_worker_timed_out
        ) -> bool {
            return this->finish_ingraph_step_impl(seq, timeout_ns, out_l1_ok, out_l14_ok, out_worker_timed_out);
        };
        prov.cancel_ingraph_step = [this](uint64_t seq) {
            this->cancel_pending_ingraph(seq);
        };
        return prov;
    }

private:
    struct LayerStore {
        int layer_id = 0;
        bool active = false;
        bool is_packed4k = true;
        bool is_balanced_v2 = false;
        ds41::engram::BalancedShardHeaderV2 balanced_hdr{};
        uint64_t data_byte_offset = 0;
        uint64_t total_rows = 0;
        uint64_t part_rows = 0;
        uint64_t start_row = 0;
        uint64_t end_row = 0;
        uint64_t w_file_off = 0;
        uint64_t s_file_off = 0;
        std::unique_ptr<ds41::engram::RawUringEngramReader> reader;
        ds41::engram::ReadRings read_rings; // extra readers of the same shard (L1 only)
    };

    struct PrefetchLayerState {
        bool ready = false;
        bool ok = false;
        bool gathered = false;
        bool consumed = false;
        bool sparse_a2a = false;
        bool raw_gpu_dequant = false;
        uint64_t gathered_ingraph_seq = 0ULL;
        int  next_m0 = 0;
        size_t sparse_local_own_count = 0u;
        uint64_t cache_hits = 0;
        uint64_t cache_misses = 0;
        uint64_t draft_hits = 0;
        double lock_ms = 0.0;
        double deq_ms  = 0.0;
    };

    struct LayerScratch {
        std::vector<uint64_t> row_ids;
        std::vector<uint32_t> owned_out_idx;
        std::vector<uint64_t> owned_gids;
        std::vector<uint64_t> owned_local_rows;
        std::vector<uint8_t>  raw_rows;
        std::vector<uint32_t> miss_indices;
        std::vector<ds41::engram::EngramLookup> cache_lookups;
        ds41::engram::ResolveBatchResult cache_res;
        std::vector<ds41::engram::EngramMiss> unique_admit_misses;
        std::vector<uint64_t> seen_gid_keys;
        std::vector<uint32_t> seen_gid_gen;
        uint32_t seen_gid_epoch = 0u;
        ds41::engram::EngramCoalescingPlan coalesce_plan;
        bool allow_read_rings = false; // set per job: only a first chunk's L1 read is exposed
        std::array<std::vector<uint8_t>, 4> sparse_tx{};
        std::vector<uint32_t> sparse_own_indices;
        std::vector<uint8_t>  decode_compact_tx;
        std::vector<uint32_t> hot_lookup_raw_idx;
        std::vector<uint8_t*> direct_dst_ptrs;
        uint64_t draft_hits = 0;
        double last_lock_ms = 0.0;
        double last_deq_ms  = 0.0;
    };

    bool is_sp_sparse_a2a_eligible(int li, int M, bool fused_decode) const noexcept {
        return sparse_a2a_enabled_ &&
               li >= 0 && li < 2 &&
               layers_[li].active &&
               layers_[li].is_packed4k &&
               world_size_ == 4 &&
               cluster_ != nullptr &&
               cluster_->is_active() &&
               cluster_->sp_prefill_enabled() &&
               !fused_decode &&
               M >= sp_min_m_;
    }

    static bool is_prime_u64(uint64_t n) noexcept {
        if (n < 2u) return false;
        if ((n & 1u) == 0u) return n == 2u;
        for (uint64_t d = 3u; d * d <= n; d += 2u) {
            if ((n % d) == 0u) return false;
        }
        return true;
    }

    void init_hash_constants() {
        uint64_t cur_seen_base = static_cast<uint64_t>(ds41::kEngramVocab) - 1u;
        std::unordered_set<uint64_t> seen;
        for (int li = 0; li < 2; ++li) {
            uint64_t offset_acc = 0;
            for (int ord = 0; ord < 3; ++ord) {
                uint64_t cand = cur_seen_base;
                for (int h = 0; h < ds41::kEngramHeads; ++h) {
                    ++cand;
                    while (!is_prime_u64(cand) || seen.count(cand)) ++cand;
                    seen.insert(cand);
                    const int idx = ord * ds41::kEngramHeads + h;
                    primes_[li][idx] = cand;
                    offsets_[li][idx] = offset_acc;
                    offset_acc += cand;
                }
            }
            // Deterministic odd multipliers per Engram layer
            uint64_t seed = 10007ULL * static_cast<uint64_t>(ds41::kEngramLayers[li]);
            for (int k = 0; k < ds41::kEngramMaxNgram; ++k) {
                seed = ds41::engram::detail::splitmix64(seed + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(k + 1));
                multipliers_[li][k] = (seed & ((1ULL << 45) - 1ULL)) | 1ULL;
            }
        }
    }

    // 128 KiB 0-ULP bit-exact LUT: dequant_lut_[s][w] == __float2bfloat16(fp8(w) * ue8m0(s))
    void init_dequant_lut() noexcept {
        for (int s = 0; s < 256; ++s) {
            const float sc = host_ue8m0_to_float(static_cast<uint8_t>(s));
            for (int w = 0; w < 256; ++w) {
                const __nv_bfloat16 bf = __float2bfloat16(
                    host_fp8_e4m3_to_float(static_cast<uint8_t>(w)) * sc);
                uint16_t bits = 0;
                std::memcpy(&bits, &bf, sizeof(bits));
                dequant_lut_[s][w] = bits;
            }
        }
    }

    // All paths hash raw snapshots (including pad) once per token/layer.
    // The global IDs are routed to shards only after hashing.
    bool compute_row_ids(int li, const int64_t* toks4, uint64_t* rows) const noexcept {
        if (hash_.exact()) return hash_.row_ids(li, toks4, rows);
        if (!hash_.legacy()) return false;
        uint64_t rolling = static_cast<uint64_t>(toks4[0]) * multipliers_[li][0];
        for (int n = 1; n < ds41::kEngramMaxNgram; ++n) {
            rolling ^= static_cast<uint64_t>(toks4[n]) * multipliers_[li][n];
            for (int h = 0; h < ds41::kEngramHeads; ++h) {
                const int r = (n - 1) * ds41::kEngramHeads + h;
                rows[r] = rolling % primes_[li][r] + offsets_[li][r];
            }
        }
        return true;
    }

    void dequant_row_to_bf16(const uint8_t* w256, const uint8_t* s8, __nv_bfloat16* dst256) const noexcept {
        auto* dst_u16 = reinterpret_cast<uint16_t*>(dst256);
        for (int blk = 0; blk < 8; ++blk) {
            const uint16_t* lut = dequant_lut_[s8[blk]];
            const uint8_t* w = w256 + blk * 32;
            uint16_t* d = dst_u16 + blk * 32;
            for (int j = 0; j < 32; ++j) {
                d[j] = lut[w[j]];
            }
        }
    }

    void snapshot_toks4(
        const int32_t* h_slot_ids,
        const int32_t* h_token_ids,
        const int32_t* h_positions,
        int M,
        std::vector<int64_t>& out_toks4
    ) const {
        out_toks4.resize(static_cast<size_t>(M) * 4u);
        for (int m = 0; m < M; ++m) {
            const int32_t slot = h_slot_ids[m];
            const int32_t pos = h_positions[m];
            int64_t* t4 = out_toks4.data() + static_cast<size_t>(m) * 4u;
            const int64_t t0 = h_token_ids
                ? static_cast<int64_t>(h_token_ids[m])
                : static_cast<int64_t>(ds41::kEngramPadTokenId);
            const std::vector<int32_t>* hist =
                (slot_history_ && slot >= 0 && static_cast<size_t>(slot) < slot_history_->size())
                    ? &(*slot_history_)[static_cast<size_t>(slot)]
                    : nullptr;
            ds41::vision::build_engram_toks4_with_image_boundary(
                t0,
                [&](int sh) noexcept -> int64_t {
                    const int p = pos - sh;
                    if (hist && p >= 0 && static_cast<size_t>(p) < hist->size()) {
                        return static_cast<int64_t>((*hist)[static_cast<size_t>(p)]);
                    }
                    return ds41::kEngramPadTokenId;
                },
                t4,
                vision_enabled_);
        }
    }

    // Pass 13B: Zero-allocation generation-stamped open-addressing miss deduplicator + Tier-2 LRU commit.
    // Replaces per-chunk `std::unordered_set<uint64_t>` (~49K malloc/free on 8K prefill) and can be
    // invoked off L1's critical path after `pf_layer_[li].ready = true`!
    void commit_scratch_misses_to_cache(LayerScratch& sc) {
        if (!cache_enabled_ || sc.cache_res.misses.empty()) return;
        const size_t n_misses = sc.cache_res.misses.size();
        if (n_misses <= 64u) {
            hot_cache_.commit_misses(sc.cache_res.misses);
            return;
        }
        size_t cap = 256u;
        const size_t min_cap = n_misses * 2u;
        while (cap < min_cap && cap <= (std::numeric_limits<size_t>::max() >> 1u)) {
            cap <<= 1u;
        }
        if (sc.seen_gid_keys.size() < cap) {
            sc.seen_gid_keys.assign(cap, 0u);
            sc.seen_gid_gen.assign(cap, 0u);
            sc.seen_gid_epoch = 0u;
        }
        const size_t mask = sc.seen_gid_keys.size() - 1u;
        if (++sc.seen_gid_epoch == 0u) {
            std::fill(sc.seen_gid_gen.begin(), sc.seen_gid_gen.end(), 0u);
            sc.seen_gid_epoch = 1u;
        }
        const uint32_t epoch = sc.seen_gid_epoch;
        sc.unique_admit_misses.clear();
        sc.unique_admit_misses.reserve(n_misses);
        for (const auto& m : sc.cache_res.misses) {
            const uint64_t gid = m.key.ngram_hash;
            size_t slot = static_cast<size_t>(ds41::engram::detail::splitmix64(gid)) & mask;
            bool dup = false;
            for (;;) {
                if (sc.seen_gid_gen[slot] != epoch) {
                    sc.seen_gid_gen[slot] = epoch;
                    sc.seen_gid_keys[slot] = gid;
                    break;
                }
                if (sc.seen_gid_keys[slot] == gid) {
                    dup = true;
                    break;
                }
                slot = (slot + 1u) & mask;
            }
            if (!dup) {
                sc.unique_admit_misses.push_back(m);
            }
        }
        hot_cache_.commit_misses(sc.unique_admit_misses);
    }

    // Helper: Map `(head_flat, global_row)` -> `local_row` for both V1 contiguous and V2 balanced shards.
    inline bool map_owned_packed4k_row(
        const LayerStore& ls,
        uint32_t head_flat,
        uint64_t gid,
        uint64_t& out_local_row
    ) const noexcept {
        if (!ls.is_packed4k) {
            out_local_row = gid;
            return true;
        }
        if (ls.is_balanced_v2) {
            return ds41::engram::balanced_shard_v2_map_row(ls.balanced_hdr, head_flat, gid, out_local_row);
        }
        if (gid < ls.start_row || gid >= ls.end_row) return false;
        out_local_row = gid - ls.start_row;
        return true;
    }

    bool ensure_device_raw_stage(size_t bytes) noexcept {
        if (bytes == 0u) return true;
        if (d_engram_raw_stage_ && d_engram_raw_stage_cap_ >= bytes) return true;
        if (d_engram_raw_stage_) {
            (void)cudaFree(d_engram_raw_stage_);
            d_engram_raw_stage_ = nullptr;
            d_engram_raw_stage_cap_ = 0u;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess || !p) return false;
        d_engram_raw_stage_ = static_cast<uint8_t*>(p);
        d_engram_raw_stage_cap_ = bytes;
        return true;
    }

    void notify_l1_nvme_submitted() noexcept {
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            if (pf_l1_nvme_submitted_) return;
            pf_l1_nvme_submitted_ = true;
        }
        pf_cv_.notify_all();
    }

    static void on_l1_nvme_submit_trampoline(void* ctx) noexcept {
        if (ctx) static_cast<ExternalEngramStore*>(ctx)->notify_l1_nvme_submitted();
    }

    // Shared Steps 1..2: Compute global row IDs and collect locally owned rows
    // (Pass 18E: 8-way parallel count + canonical-order scatter for M >= 512!).
    bool collect_owned_rows(
        int li,
        const int64_t* toks4_all,
        int M,
        LayerScratch& sc,
        HostWorkerPool& pool,
        size_t& out_K
    ) {
        out_K = 0u;
        sc.miss_indices.clear();
        sc.cache_res.clear();
        sc.draft_hits = 0;
        sc.last_lock_ms = 0.0;
        sc.last_deq_ms = 0.0;
        if (li < 0 || li >= 2 || !layers_[li].active || !layers_[li].reader || M <= 0) return false;
        LayerStore& ls = layers_[li];

        const size_t total_rows_req = static_cast<size_t>(M) * ds41::runtime::kEngramRowsPerLayer;
        constexpr uint32_t kHeads = static_cast<uint32_t>(ds41::runtime::kEngramRowsPerLayer);

        // 1. Compute all M * 24 global row IDs (parallelized for large prefill M)
        sc.row_ids.resize(total_rows_req);
        std::atomic<bool> valid{true};
        auto hash_range = [&](size_t begin, size_t end) {
            for (size_t m = begin; m < end; ++m) {
                if (!compute_row_ids(li, toks4_all + m * 4u, sc.row_ids.data() + m * kHeads)) {
                    valid.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        };
        if (M >= 128) pool.parallel_for(static_cast<size_t>(M), 32u, hash_range);
        else hash_range(0, static_cast<size_t>(M));
        if (!valid.load(std::memory_order_relaxed)) return false;

        // 2. Collect locally owned rows in canonical order (supports V1 contiguous & V2 head-balanced!)
        if (M >= 512) {
            const size_t n_chunks = std::min<size_t>(8u, (static_cast<size_t>(M) + 63u) / 64u);
            const size_t m_chunk = (static_cast<size_t>(M) + n_chunks - 1u) / n_chunks;
            std::array<size_t, 8> chunk_cnt{};
            pool.parallel_for(n_chunks, 1u, [&](size_t cs, size_t ce) {
                for (size_t c = cs; c < ce; ++c) {
                    const size_t m0 = c * m_chunk;
                    const size_t m1 = std::min<size_t>(static_cast<size_t>(M), m0 + m_chunk);
                    size_t loc = 0u;
                    for (size_t m = m0; m < m1; ++m) {
                        const size_t base = m * kHeads;
                        for (uint32_t r = 0u; r < kHeads; ++r) {
                            uint64_t local_row = 0u;
                            if (map_owned_packed4k_row(ls, r, sc.row_ids[base + r], local_row)) {
                                ++loc;
                            }
                        }
                    }
                    chunk_cnt[c] = loc;
                }
            });
            std::array<size_t, 8> chunk_off{};
            size_t total_k = 0u;
            for (size_t c = 0u; c < n_chunks; ++c) {
                chunk_off[c] = total_k;
                total_k += chunk_cnt[c];
            }
            sc.owned_out_idx.resize(total_k);
            sc.owned_gids.resize(total_k);
            sc.owned_local_rows.resize(total_k);
            if (total_k > 0u) {
                pool.parallel_for(n_chunks, 1u, [&](size_t cs, size_t ce) {
                    for (size_t c = cs; c < ce; ++c) {
                        const size_t m0 = c * m_chunk;
                        const size_t m1 = std::min<size_t>(static_cast<size_t>(M), m0 + m_chunk);
                        size_t dst_i = chunk_off[c];
                        for (size_t m = m0; m < m1; ++m) {
                            const size_t base = m * kHeads;
                            for (uint32_t r = 0u; r < kHeads; ++r) {
                                const uint64_t gid = sc.row_ids[base + r];
                                uint64_t local_row = 0u;
                                if (!map_owned_packed4k_row(ls, r, gid, local_row)) continue;
                                sc.owned_out_idx[dst_i] = static_cast<uint32_t>(base + r);
                                sc.owned_gids[dst_i] = gid;
                                sc.owned_local_rows[dst_i] = local_row;
                                ++dst_i;
                            }
                        }
                    }
                });
            }
            out_K = total_k;
            return true;
        }

        sc.owned_out_idx.clear();
        sc.owned_gids.clear();
        sc.owned_local_rows.clear();
        const size_t est_owned = total_rows_req / static_cast<size_t>(std::max(1, world_size_)) + 64u;
        sc.owned_out_idx.reserve(est_owned);
        sc.owned_gids.reserve(est_owned);
        sc.owned_local_rows.reserve(est_owned);
        for (size_t idx = 0; idx < total_rows_req; ++idx) {
            const uint64_t gid = sc.row_ids[idx];
            const uint32_t head_flat = static_cast<uint32_t>(idx % kHeads);
            uint64_t local_row = 0u;
            if (!map_owned_packed4k_row(ls, head_flat, gid, local_row)) continue;
            sc.owned_out_idx.push_back(static_cast<uint32_t>(idx));
            sc.owned_gids.push_back(gid);
            sc.owned_local_rows.push_back(local_row);
        }
        out_K = sc.owned_out_idx.size();
        return true;
    }

    // Shared Steps 3..4: Resolve locally owned rows against EngramHotCache (parallel sharded when K>=1024)
    // and fetch NVMe misses into either `sc.raw_rows` or direct destination pointers (`direct_dst_ptrs`).
    bool resolve_and_fetch_owned_rows(
        int li,
        LayerScratch& sc,
        HostWorkerPool& pool,
        uint64_t& out_hits,
        uint64_t& out_misses,
        bool defer_cache_commit,
        ds41::engram::RawUringEngramReader::SubmitNotifyFn on_nvme_submit = nullptr,
        void* on_nvme_submit_ctx = nullptr,
        uint8_t* const* direct_dst_ptrs = nullptr
    ) {
        out_hits = 0u;
        out_misses = 0u;
        const bool do_prof = prof_active_.load(std::memory_order_relaxed);
        if (li < 0 || li >= 2 || !layers_[li].active || !layers_[li].reader) return false;
        LayerStore& ls = layers_[li];
        const size_t K = sc.owned_out_idx.size();
        if (K == 0u) {
            if (on_nvme_submit) on_nvme_submit(on_nvme_submit_ctx);
            return true;
        }

        // 3. Resolve locally owned rows against EngramHotCache (exact 264 B raw FP8+UE8M0)
        if (!direct_dst_ptrs) {
            sc.raw_rows.resize(K * ds41::engram::kPhysicalRowBytes);
        }
        const uint16_t key_layer = static_cast<uint16_t>(ls.layer_id);
        const uint32_t key_gen = ls.is_packed4k ? 1u : 2u;
        auto dst_ptr_for = [&](size_t i) noexcept -> uint8_t* {
            return direct_dst_ptrs
                ? direct_dst_ptrs[i]
                : (sc.raw_rows.data() + i * ds41::engram::kPhysicalRowBytes);
        };

        // 3. Pass 25A: Resolve lock-free L2-resident `step_pf_cache_` / `step_pf_cache_l14_` FIRST
        //    (populated asynchronously during DSpark drafting -> ~10 ns, ZERO shard mutex locks!),
        //    then resolve only remaining rows against `hot_cache_`!
        //    Step-cache hits are still queued in `sc.cache_res.misses` so deferred Tier-2 LRU
        //    admission promotes them off the critical path.
        sc.miss_indices.clear();
        sc.cache_res.clear();
        ds41::engram_dpf::StepPrefetchCache& cur_step_pf_cache =
            (li == 0) ? step_pf_cache_ : step_pf_cache_l14_;
        const bool have_step_cache = cur_step_pf_cache.has_entries();
        uint64_t step_pf_hits = 0u;

        if (cache_enabled_) {
            if (have_step_cache) {
                sc.hot_lookup_raw_idx.clear();
                sc.hot_lookup_raw_idx.reserve(K);
                sc.cache_lookups.clear();
                sc.cache_lookups.reserve(K);
                for (size_t i = 0; i < K; ++i) {
                    uint8_t* dst = dst_ptr_for(i);
                    const uint64_t gid = sc.owned_gids[i];
                    if (cur_step_pf_cache.lookup(key_layer, gid, dst)) {
                        ++step_pf_hits;
                        ds41::engram::EngramMiss miss{};
                        miss.lookup_index = static_cast<uint32_t>(i);
                        miss.key = ds41::engram::EngramKey{key_layer, 0u, key_gen, gid};
                        miss.nvme_file_offset = 0u;
                        miss.dst_buf = dst;
                        miss.byte_len = static_cast<uint32_t>(ds41::engram::kPhysicalRowBytes);
                        sc.cache_res.misses.push_back(miss);
                    } else {
                        sc.hot_lookup_raw_idx.push_back(static_cast<uint32_t>(i));
                        ds41::engram::EngramLookup lk{};
                        lk.key = ds41::engram::EngramKey{key_layer, 0u, key_gen, gid};
                        lk.nvme_file_offset = 0u;
                        lk.dst_buf = dst;
                        lk.byte_len = static_cast<uint32_t>(ds41::engram::kPhysicalRowBytes);
                        lk.token_pos = 0u;
                        sc.cache_lookups.push_back(lk);
                    }
                }
                const size_t n_hot = sc.cache_lookups.size();
                if (n_hot > 0u) {
                    ds41::engram::ResolveBatchResult hot_res;
                    auto t_lk = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    const bool resolved_ok = (par_cache_enabled_ && n_hot >= 1024u)
                        ? hot_cache_.resolve_batch_parallel(
                              sc.cache_lookups.data(), static_cast<uint32_t>(n_hot), hot_res,
                              [&](size_t n, size_t min_chunk, auto&& fn) { pool.parallel_for(n, min_chunk, fn); })
                        : hot_cache_.resolve_batch(sc.cache_lookups.data(), static_cast<uint32_t>(n_hot), hot_res);
                    if (!resolved_ok) {
                        return false;
                    }
                    if (do_prof) sc.last_lock_ms += StepProfileStats::ms_since(t_lk);
                    out_hits = step_pf_hits + static_cast<uint64_t>(hot_res.tier1_hits) + static_cast<uint64_t>(hot_res.tier2_hits);
                    out_misses = static_cast<uint64_t>(hot_res.nvme_misses);
                    sc.miss_indices.reserve(hot_res.misses.size());
                    sc.cache_res.misses.reserve(sc.cache_res.misses.size() + hot_res.misses.size());
                    for (auto& m : hot_res.misses) {
                        const uint32_t raw_i = sc.hot_lookup_raw_idx[m.lookup_index];
                        sc.miss_indices.push_back(raw_i);
                        m.lookup_index = raw_i;
                        sc.cache_res.misses.push_back(m);
                    }
                } else {
                    out_hits = step_pf_hits;
                    out_misses = 0u;
                }
            } else {
                sc.cache_lookups.resize(K);
                auto fill_lookups = [&](size_t s, size_t e) {
                    for (size_t i = s; i < e; ++i) {
                        auto& lk = sc.cache_lookups[i];
                        lk.key = ds41::engram::EngramKey{key_layer, 0u, key_gen, sc.owned_gids[i]};
                        lk.nvme_file_offset = 0u;
                        lk.dst_buf = dst_ptr_for(i);
                        lk.byte_len = static_cast<uint32_t>(ds41::engram::kPhysicalRowBytes);
                        lk.token_pos = 0u;
                    }
                };
                if (K >= 4096u) {
                    pool.parallel_for(K, 512u, fill_lookups);
                } else {
                    fill_lookups(0u, K);
                }
                auto t_lk = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const bool resolved_ok = (par_cache_enabled_ && K >= 1024u)
                    ? hot_cache_.resolve_batch_parallel(
                          sc.cache_lookups.data(), static_cast<uint32_t>(K), sc.cache_res,
                          [&](size_t n, size_t min_chunk, auto&& fn) { pool.parallel_for(n, min_chunk, fn); })
                    : hot_cache_.resolve_batch(sc.cache_lookups.data(), static_cast<uint32_t>(K), sc.cache_res);
                if (!resolved_ok) {
                    return false;
                }
                if (do_prof) sc.last_lock_ms += StepProfileStats::ms_since(t_lk);
                out_hits = static_cast<uint64_t>(sc.cache_res.tier1_hits) + static_cast<uint64_t>(sc.cache_res.tier2_hits);
                out_misses = static_cast<uint64_t>(sc.cache_res.nvme_misses);
                sc.miss_indices.reserve(sc.cache_res.misses.size());
                for (const auto& m : sc.cache_res.misses) {
                    sc.miss_indices.push_back(m.lookup_index);
                }
            }
        } else {
            sc.miss_indices.reserve(K);
            for (size_t i = 0; i < K; ++i) {
                if (have_step_cache && cur_step_pf_cache.lookup(key_layer, sc.owned_gids[i], dst_ptr_for(i))) {
                    ++step_pf_hits;
                } else {
                    sc.miss_indices.push_back(static_cast<uint32_t>(i));
                }
            }
            out_hits = step_pf_hits;
            out_misses = static_cast<uint64_t>(sc.miss_indices.size());
        }

        sc.draft_hits = step_pf_hits;
        // 4. Fetch ONLY cache misses from NVMe via O(N) bucketed io_uring READ_FIXED!
        if (sc.miss_indices.empty()) {
            if (on_nvme_submit) on_nvme_submit(on_nvme_submit_ctx);
        } else {
            auto lease = ls.reader->acquire_slab_lease();
            if (!lease) return false;
            const size_t max_slab_pages = lease.bytes() / ds41::engram::kPageBytes;
            if (max_slab_pages == 0u) return false;

            if (ls.is_packed4k) {
                if (coalesce_enabled_) {
                    // Pass 12E/12G/18B/18E: Physical-offset LSD radix sort + contiguous/gap run coalescing
                    // + V2 data_byte_offset + submit-pipelined L1->L14 callback + direct-dst pointer scatter!
                    auto& tasks = sc.coalesce_plan.mutable_tasks();
                    tasks.clear();
                    tasks.reserve(sc.miss_indices.size());
                    for (uint32_t raw_i : sc.miss_indices) {
                        const uint64_t local_row = sc.owned_local_rows[raw_i];
                        const uint32_t tok_m =
                            sc.owned_out_idx[raw_i] / static_cast<uint32_t>(ds41::runtime::kEngramRowsPerLayer);
                        const uint16_t deadline = static_cast<uint16_t>(
                            std::min<uint32_t>(tok_m, static_cast<uint32_t>(std::numeric_limits<uint16_t>::max())));
                        tasks.push_back(ds41::engram::CoalescedPageTask{
                            ls.data_byte_offset + ds41::engram::packed_page_file_offset(local_row),
                            raw_i,
                            static_cast<uint16_t>(ds41::engram::packed_row_offset_in_page(local_row)),
                            deadline
                        });
                    }
                    const bool split_ok = sc.allow_read_rings && !on_nvme_submit &&
                        ls.read_rings.use_for(tasks.size()) &&
                        ls.read_rings.run(
                            *ls.reader, lease, tasks, direct_dst_ptrs,
                            direct_dst_ptrs ? nullptr : sc.raw_rows.data(), K,
                            static_cast<uint32_t>(ds41::engram::kPhysicalRowBytes), coalesce_gap_pages_, pool);
                    if (!split_ok &&
                        !sc.coalesce_plan.build_from_scratch(ls.reader->max_sqe_bytes(), coalesce_gap_pages_)) {
                        return false;
                    }
                    const bool scatter_ok = split_ok || (direct_dst_ptrs
                        ? sc.coalesce_plan.execute_and_scatter_ptrs(
                              *ls.reader,
                              lease,
                              direct_dst_ptrs,
                              static_cast<uint32_t>(ds41::engram::kPhysicalRowBytes),
                              ds41::engram::ReadMode::Auto,
                              K,
                              on_nvme_submit,
                              on_nvme_submit_ctx)
                        : sc.coalesce_plan.execute_and_scatter(
                              *ls.reader,
                              lease,
                              sc.raw_rows.data(),
                              ds41::engram::kPhysicalRowBytes,
                              static_cast<uint32_t>(ds41::engram::kPhysicalRowBytes),
                              ds41::engram::ReadMode::Auto,
                              K,
                              on_nvme_submit,
                              on_nvme_submit_ctx));
                    if (!scatter_ok) {
                        return false;
                    }
                } else {
                    struct MissTask {
                        uint32_t raw_idx;
                        uint32_t page_idx;
                        uint32_t in_page;
                    };
                    const size_t U = sc.miss_indices.size();
                    std::vector<MissTask> tasks;
                    tasks.reserve(U);
                    std::unordered_map<uint64_t, uint32_t> page_to_slot;
                    page_to_slot.reserve(U);
                    std::vector<uint64_t> unique_pages;
                    unique_pages.reserve(U);
                    std::vector<uint32_t> page_counts;
                    page_counts.reserve(U);

                    for (uint32_t raw_i : sc.miss_indices) {
                        const uint64_t local_row = sc.owned_local_rows[raw_i];
                        const uint64_t p_off = ls.data_byte_offset + ds41::engram::packed_page_file_offset(local_row);
                        const uint32_t in_p = ds41::engram::packed_row_offset_in_page(local_row);
                        uint32_t pidx = 0u;
                        auto it = page_to_slot.find(p_off);
                        if (it == page_to_slot.end()) {
                            pidx = static_cast<uint32_t>(unique_pages.size());
                            page_to_slot.emplace(p_off, pidx);
                            unique_pages.push_back(p_off);
                            page_counts.push_back(1u);
                        } else {
                            pidx = it->second;
                            ++page_counts[pidx];
                        }
                        tasks.push_back({raw_i, pidx, in_p});
                    }

                    // O(N) CSR page bucketing (ZERO hash lookups in slab scatter loop!)
                    const size_t num_pages = unique_pages.size();
                    std::vector<uint32_t> page_offs(num_pages + 1u, 0u);
                    for (size_t p = 0; p < num_pages; ++p) {
                        page_offs[p + 1u] = page_offs[p] + page_counts[p];
                    }
                    std::vector<uint32_t> write_cur = page_offs;
                    std::vector<MissTask> bucketed(U);
                    for (const auto& t : tasks) {
                        bucketed[write_cur[t.page_idx]++] = t;
                    }

                    std::vector<ds41::engram::ReadRequest> reqs;
                    for (size_t p0 = 0; p0 < num_pages; p0 += max_slab_pages) {
                        const size_t pn = std::min(max_slab_pages, num_pages - p0);
                        reqs.resize(pn);
                        for (size_t j = 0; j < pn; ++j) {
                            reqs[j].file_offset = unique_pages[p0 + j];
                            reqs[j].dst_buf = lease.slice(j * ds41::engram::kPageBytes, ds41::engram::kPageBytes);
                            reqs[j].byte_len = static_cast<uint32_t>(ds41::engram::kPageBytes);
                        }
                        if (!ls.reader->read_batch(
                                reqs.data(),
                                static_cast<uint32_t>(pn),
                                ds41::engram::ReadMode::Auto,
                                (p0 == 0u) ? on_nvme_submit : nullptr,
                                (p0 == 0u) ? on_nvme_submit_ctx : nullptr)) {
                            return false;
                        }
                        const uint32_t t_beg = page_offs[p0];
                        const uint32_t t_end = page_offs[p0 + pn];
                        const auto* slab_base = static_cast<const uint8_t*>(lease.data());
                        for (uint32_t ti = t_beg; ti < t_end; ++ti) {
                            const auto& t = bucketed[ti];
                            const uint8_t* src264 = slab_base +
                                static_cast<size_t>(t.page_idx - p0) * ds41::engram::kPageBytes + t.in_page;
                            std::memcpy(
                                sc.raw_rows.data() + static_cast<size_t>(t.raw_idx) * ds41::engram::kPhysicalRowBytes,
                                src264,
                                ds41::engram::kPhysicalRowBytes);
                        }
                    }
                }
            } else {
                // Raw safetensors shard (full table local on every rank, 4 KiB aligned page reads)
                std::unordered_map<uint64_t, uint32_t> page_to_slot;
                page_to_slot.reserve(sc.miss_indices.size() * 2u);
                std::vector<uint64_t> unique_pages;
                unique_pages.reserve(sc.miss_indices.size() * 2u);
                auto add_range_pages = [&](uint64_t abs_off, uint64_t nbytes) {
                    uint64_t p_first = abs_off & ~uint64_t(ds41::engram::kPageBytes - 1u);
                    uint64_t p_last = (abs_off + nbytes - 1u) & ~uint64_t(ds41::engram::kPageBytes - 1u);
                    for (uint64_t p = p_first; p <= p_last; p += ds41::engram::kPageBytes) {
                        if (page_to_slot.find(p) == page_to_slot.end()) {
                            page_to_slot.emplace(p, static_cast<uint32_t>(unique_pages.size()));
                            unique_pages.push_back(p);
                        }
                    }
                };
                for (uint32_t raw_i : sc.miss_indices) {
                    const uint64_t gid = sc.owned_gids[raw_i];
                    add_range_pages(ls.w_file_off + gid * ds41::engram::kPhysicalFp8Bytes, ds41::engram::kPhysicalFp8Bytes);
                    add_range_pages(ls.s_file_off + gid * ds41::engram::kPhysicalScaleBytes, ds41::engram::kPhysicalScaleBytes);
                }

                std::vector<uint8_t> page_cache(unique_pages.size() * ds41::engram::kPageBytes);
                std::vector<ds41::engram::ReadRequest> reqs;
                for (size_t p0 = 0; p0 < unique_pages.size(); p0 += max_slab_pages) {
                    const size_t pn = std::min(max_slab_pages, unique_pages.size() - p0);
                    reqs.resize(pn);
                    for (size_t j = 0; j < pn; ++j) {
                        reqs[j].file_offset = unique_pages[p0 + j];
                        reqs[j].dst_buf = lease.slice(j * ds41::engram::kPageBytes, ds41::engram::kPageBytes);
                        reqs[j].byte_len = static_cast<uint32_t>(ds41::engram::kPageBytes);
                    }
                    if (!ls.reader->read_batch(
                            reqs.data(),
                            static_cast<uint32_t>(pn),
                            ds41::engram::ReadMode::Auto,
                            (p0 == 0u) ? on_nvme_submit : nullptr,
                            (p0 == 0u) ? on_nvme_submit_ctx : nullptr)) {
                        return false;
                    }
                    std::memcpy(page_cache.data() + p0 * ds41::engram::kPageBytes,
                                lease.data(),
                                pn * ds41::engram::kPageBytes);
                }

                auto copy_from_pages = [&](uint64_t abs_off, uint8_t* dst, size_t nbytes) {
                    size_t done = 0;
                    while (done < nbytes) {
                        uint64_t cur = abs_off + done;
                        uint64_t p_off = cur & ~uint64_t(ds41::engram::kPageBytes - 1u);
                        size_t in_p = static_cast<size_t>(cur - p_off);
                        size_t take = std::min(nbytes - done, ds41::engram::kPageBytes - in_p);
                        size_t pidx = page_to_slot[p_off];
                        std::memcpy(dst + done, page_cache.data() + pidx * ds41::engram::kPageBytes + in_p, take);
                        done += take;
                    }
                };
                for (uint32_t raw_i : sc.miss_indices) {
                    const uint64_t gid = sc.owned_gids[raw_i];
                    uint8_t* dst264 = sc.raw_rows.data() + static_cast<size_t>(raw_i) * ds41::engram::kPhysicalRowBytes;
                    copy_from_pages(ls.w_file_off + gid * ds41::engram::kPhysicalFp8Bytes,
                                    dst264, ds41::engram::kPhysicalFp8Bytes);
                    copy_from_pages(ls.s_file_off + gid * ds41::engram::kPhysicalScaleBytes,
                                    dst264 + ds41::engram::kPhysicalFp8Bytes, ds41::engram::kPhysicalScaleBytes);
                }
            }
        }
        // Admit unique newly read (or draft-prefetched) rows into EngramHotCache Tier-2 LRU
        // (deferred until after `pf_layer_[li].ready = true` on prefill to keep L1 critical path minimal!)
        if (cache_enabled_ && !defer_cache_commit && !sc.cache_res.misses.empty()) {
            auto t_lk = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            commit_scratch_misses_to_cache(sc);
            if (do_prof) sc.last_lock_ms += StepProfileStats::ms_since(t_lk);
        }
        return true;
    }

    // Shared Steps 1..4 wrapper into `sc.raw_rows` (exact 264 B FP8+UE8M0 rows).
    bool fetch_local_raw_rows(
        int li,
        const int64_t* toks4_all,
        int M,
        LayerScratch& sc,
        HostWorkerPool& pool,
        uint64_t& out_hits,
        uint64_t& out_misses,
        size_t& out_K,
        bool defer_cache_commit,
        ds41::engram::RawUringEngramReader::SubmitNotifyFn on_nvme_submit = nullptr,
        void* on_nvme_submit_ctx = nullptr
    ) {
        out_hits = 0u;
        out_misses = 0u;
        out_K = 0u;
        if (!collect_owned_rows(li, toks4_all, M, sc, pool, out_K)) return false;
        return resolve_and_fetch_owned_rows(
            li, sc, pool, out_hits, out_misses, defer_cache_commit,
            on_nvme_submit, on_nvme_submit_ctx, nullptr);
    }

    // Local NVMe + HotCache + O(N) CSR page bucketing + parallel LUT dequant into caller's pinned `out_ptr`.
    // Thread-safe across L1 (li=0) and L14 (li=1) running concurrently on separate scratch & worker pools!
    bool prepare_local_rows_into_buf(
        int li,
        const int64_t* toks4_all,
        int M,
        __nv_bfloat16* out_ptr,
        LayerScratch& sc,
        HostWorkerPool& pool,
        uint64_t& out_hits,
        uint64_t& out_misses,
        bool defer_cache_commit = false,
        ds41::engram::RawUringEngramReader::SubmitNotifyFn on_nvme_submit = nullptr,
        void* on_nvme_submit_ctx = nullptr
    ) {
        if (li < 0 || li >= 2 || !layers_[li].active || !layers_[li].reader || M <= 0 || !out_ptr) return false;

        const size_t total_rows_req = static_cast<size_t>(M) * ds41::runtime::kEngramRowsPerLayer;
        const size_t total_elems = total_rows_req * ds41::kEngramHeadDim;

        // Zero-fill pinned output (non-owner ranks must hold exact 0x0000 BF16 for disjoint OR!)
        {
            auto* dst_bytes = reinterpret_cast<uint8_t*>(out_ptr);
            const size_t total_bytes = total_elems * sizeof(__nv_bfloat16);
            if (total_bytes >= 262144u) {
                pool.parallel_for(total_bytes, 65536u, [&](size_t s, size_t e) {
                    std::memset(dst_bytes + s, 0, e - s);
                });
            } else {
                std::memset(dst_bytes, 0, total_bytes);
            }
        }

        size_t K = 0u;
        if (!fetch_local_raw_rows(
                li, toks4_all, M, sc, pool, out_hits, out_misses, K, defer_cache_commit,
                on_nvme_submit, on_nvme_submit_ctx)) {
            return false;
        }
        if (K == 0u) return true;

        // 5. Parallel bit-exact LUT dequant into pinned BF16 output
        //    (stays 1-thread below K=512 to avoid futex wakeup overhead on small decode batches!)
        const bool do_prof = prof_active_.load(std::memory_order_relaxed);
        auto t_deq = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const uint8_t* raw_base = sc.raw_rows.data();
        __nv_bfloat16* bf16_base = out_ptr;
        const uint32_t* out_idx_ptr = sc.owned_out_idx.data();
        if (K >= 512u) {
            pool.parallel_for(K, 128u, [&](size_t s, size_t e) {
                for (size_t i = s; i < e; ++i) {
                    const uint8_t* r264 = raw_base + i * ds41::engram::kPhysicalRowBytes;
                    dequant_row_to_bf16(
                        r264,
                        r264 + ds41::engram::kPhysicalFp8Bytes,
                        bf16_base + static_cast<size_t>(out_idx_ptr[i]) * ds41::kEngramHeadDim);
                }
            });
        } else {
            for (size_t i = 0; i < K; ++i) {
                const uint8_t* r264 = raw_base + i * ds41::engram::kPhysicalRowBytes;
                dequant_row_to_bf16(
                    r264,
                    r264 + ds41::engram::kPhysicalFp8Bytes,
                    bf16_base + static_cast<size_t>(out_idx_ptr[i]) * ds41::kEngramHeadDim);
            }
        }
        if (do_prof) sc.last_deq_ms += StepProfileStats::ms_since(t_deq);
        return true;
    }

    // Pass 14B + 18B: Native 264 B MXFP8+UE8M0 Sparse Packed All-to-All preparation (SP Prefill W=4).
    //   - Parallelized 2-pass partition & 268 B per-peer TX packing across `pool` when `K >= 1024`.
    //   - When `out_raw_buf != nullptr` (`DS41_ENGRAM_GPU_DEQUANT=1` default), copies rank r's own-quarter
    //     264 B raw rows directly into pinned `out_raw_buf` (ZERO CPU dequant, 1.94x smaller H2D & RAM!).
    //   - Otherwise (`DS41_ENGRAM_GPU_DEQUANT=0`), falls back to CPU LUT dequant into `out_buf`.
    bool prepare_local_rows_sparse_a2a(
        int li,
        const int64_t* toks4_all,
        int M,
        int m_sp_stride,
        int sp_row_off,
        int sp_rows,
        bool pp_ab_split,
        int pp_ma,
        PinnedHostBuf<__nv_bfloat16>& out_buf,
        PinnedHostBuf<uint8_t>* out_raw_buf,
        LayerScratch& sc,
        HostWorkerPool& pool,
        uint64_t& out_hits,
        uint64_t& out_misses,
        size_t& out_local_own_count,
        bool defer_cache_commit,
        ds41::engram::RawUringEngramReader::SubmitNotifyFn on_nvme_submit = nullptr,
        void* on_nvme_submit_ctx = nullptr
    ) {
        out_local_own_count = 0u;
        for (int q = 0; q < 4; ++q) sc.sparse_tx[static_cast<size_t>(q)].clear();
        sc.sparse_own_indices.clear();
        if (M <= 0 || m_sp_stride <= 0 || sp_rows < 0 || sp_rows > m_sp_stride) return false;

        const bool use_raw = (out_raw_buf != nullptr);
        if (use_raw) {
            const size_t q_raw_bytes =
                static_cast<size_t>(m_sp_stride) * ds41::runtime::kEngramRowsPerLayer * ds41::engram::kPhysicalRowBytes;
            if (!out_raw_buf->ensure(q_raw_bytes)) return false;
            if (sp_rows < m_sp_stride) {
                const size_t tail_bytes =
                    static_cast<size_t>(m_sp_stride - sp_rows) *
                    ds41::runtime::kEngramRowsPerLayer * ds41::engram::kPhysicalRowBytes;
                std::memset(
                    out_raw_buf->data() +
                        static_cast<size_t>(sp_rows) * ds41::runtime::kEngramRowsPerLayer * ds41::engram::kPhysicalRowBytes,
                    0,
                    tail_bytes);
            }
        } else {
            const size_t q_elems = static_cast<size_t>(m_sp_stride) * ds41::runtime::kEngramFlatDim;
            if (!out_buf.ensure(q_elems)) return false;
            if (sp_rows < m_sp_stride) {
                const size_t tail_elems =
                    static_cast<size_t>(m_sp_stride - sp_rows) * ds41::runtime::kEngramFlatDim;
                std::memset(
                    out_buf.data() + static_cast<size_t>(sp_rows) * ds41::runtime::kEngramFlatDim,
                    0,
                    tail_elems * sizeof(__nv_bfloat16));
            }
        }

        const bool use_direct_dst =
            direct_dst_enabled_ && use_raw &&
            (li >= 0 && li < 2) && layers_[li].active && layers_[li].is_packed4k && coalesce_enabled_;

        constexpr uint32_t kHeads = static_cast<uint32_t>(ds41::runtime::kEngramRowsPerLayer);
        constexpr size_t kEntryBytes = ds41::engram::kSparseA2aEntryBytes;
        const uint32_t stride_u32 = static_cast<uint32_t>(m_sp_stride);
        const uint32_t ma_u32 = static_cast<uint32_t>(pp_ma);
        const uint32_t ma_sp_u32 = pp_ab_split ? static_cast<uint32_t>(pp_ma / 4) : 0u;
        const uint32_t mb_sp_stride_u32 = pp_ab_split ? static_cast<uint32_t>(((M - pp_ma) + 3) / 4) : 0u;
        const uint32_t my_rank_u32 = static_cast<uint32_t>(rank_);

        auto map_tok = [&](uint32_t tok_m, uint32_t& q_out, uint32_t& local_m_out) noexcept {
            if (!pp_ab_split) {
                q_out = tok_m / stride_u32;
                local_m_out = tok_m - q_out * stride_u32;
            } else if (tok_m < ma_u32) {
                q_out = tok_m / ma_sp_u32;
                local_m_out = tok_m - q_out * ma_sp_u32;
            } else {
                const uint32_t tb = tok_m - ma_u32;
                q_out = tb / mb_sp_stride_u32;
                local_m_out = ma_sp_u32 + (tb - q_out * mb_sp_stride_u32);
            }
        };

        size_t K = 0u;
        if (use_direct_dst) {
            if (!collect_owned_rows(li, toks4_all, M, sc, pool, K)) {
                return false;
            }
            if (K == 0u) {
                if (on_nvme_submit) on_nvme_submit(on_nvme_submit_ctx);
                return true;
            }
        } else {
            if (!fetch_local_raw_rows(
                    li, toks4_all, M, sc, pool, out_hits, out_misses, K, defer_cache_commit,
                    on_nvme_submit, on_nvme_submit_ctx)) {
                return false;
            }
            if (K == 0u) return true;
        }

        const uint32_t* out_idx_ptr = sc.owned_out_idx.data();
        (void)sp_row_off;

        // Pass 18B/18E: Parallel 2-pass count + prefix-sum + pack (or zero-copy header + direct-dst ptrs!)
        const size_t n_chunks = (K >= 1024u) ? std::min<size_t>(8u, (K + 511u) / 512u) : 1u;
        const size_t chunk_sz = (K + n_chunks - 1u) / n_chunks;
        std::array<std::array<size_t, 4>, 8> chunk_counts{};
        std::atomic<bool> bad_q{false};

        auto count_chunk = [&](size_t c) {
            const size_t s = c * chunk_sz;
            const size_t e = std::min(K, s + chunk_sz);
            std::array<size_t, 4> loc{{0u, 0u, 0u, 0u}};
            for (size_t i = s; i < e; ++i) {
                const uint32_t tok_m = out_idx_ptr[i] / kHeads;
                uint32_t q = 0u, local_m = 0u;
                map_tok(tok_m, q, local_m);
                if (q >= 4u) {
                    bad_q.store(true, std::memory_order_relaxed);
                    return;
                }
                ++loc[q];
            }
            chunk_counts[c] = loc;
        };
        if (n_chunks > 1u) {
            pool.parallel_for(n_chunks, 1u, [&](size_t cs, size_t ce) {
                for (size_t c = cs; c < ce; ++c) count_chunk(c);
            });
        } else {
            count_chunk(0u);
        }
        if (bad_q.load(std::memory_order_relaxed)) return false;

        std::array<std::array<size_t, 4>, 8> chunk_offs{};
        std::array<size_t, 4> q_totals{{0u, 0u, 0u, 0u}};
        for (size_t c = 0u; c < n_chunks; ++c) {
            for (int q = 0; q < 4; ++q) {
                chunk_offs[c][static_cast<size_t>(q)] = q_totals[static_cast<size_t>(q)];
                q_totals[static_cast<size_t>(q)] += chunk_counts[c][static_cast<size_t>(q)];
            }
        }
        for (int q = 0; q < 4; ++q) {
            if (q != rank_) {
                sc.sparse_tx[static_cast<size_t>(q)].resize(q_totals[static_cast<size_t>(q)] * kEntryBytes);
            }
        }

        uint8_t* raw_dst_base = use_raw ? out_raw_buf->data() : nullptr;
        __nv_bfloat16* bf16_base = use_raw ? nullptr : out_buf.data();
        std::atomic<bool> pack_err{false};

        if (use_direct_dst) {
            // Pass 18E: Write ONLY the 4B Sparse A2A headers + direct destination pointer table,
            // then resolve HotCache & NVMe misses DIRECTLY into `out_raw_buf` / `sparse_tx[q] + 4`!
            // Eliminates `sc.raw_rows` + entire 104 MB/step `pack_chunk` DRAM copy (0-ULP bit-exact!).
            sc.direct_dst_ptrs.resize(K);
            uint8_t** dst_ptrs = sc.direct_dst_ptrs.data();
            auto prep_direct_chunk = [&](size_t c) {
                const size_t s = c * chunk_sz;
                const size_t e = std::min(K, s + chunk_sz);
                std::array<size_t, 4> cur = chunk_offs[c];
                for (size_t i = s; i < e; ++i) {
                    const uint32_t idx = out_idx_ptr[i];
                    const uint32_t tok_m = idx / kHeads;
                    uint32_t q = 0u, local_m = 0u;
                    map_tok(tok_m, q, local_m);
                    const uint32_t head_idx = idx - tok_m * kHeads;
                    if (q == my_rank_u32) {
                        const size_t dst_row_idx = static_cast<size_t>(local_m) * kHeads + static_cast<size_t>(head_idx);
                        dst_ptrs[i] = raw_dst_base + dst_row_idx * ds41::engram::kPhysicalRowBytes;
                    } else {
                        uint8_t* dst268 = sc.sparse_tx[q].data() + (cur[q]++) * kEntryBytes;
                        uint32_t hdr = 0u;
                        if (!ds41::engram::pack_sparse_a2a_header(local_m, head_idx, hdr)) {
                            pack_err.store(true, std::memory_order_relaxed);
                            return;
                        }
                        std::memcpy(dst268, &hdr, sizeof(hdr));
                        dst_ptrs[i] = dst268 + ds41::engram::kSparseA2aHeaderBytes;
                    }
                }
            };
            const bool do_prof = prof_active_.load(std::memory_order_relaxed);
            auto t_deq = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (n_chunks > 1u) {
                pool.parallel_for(n_chunks, 1u, [&](size_t cs, size_t ce) {
                    for (size_t c = cs; c < ce; ++c) prep_direct_chunk(c);
                });
            } else {
                prep_direct_chunk(0u);
            }
            if (do_prof) sc.last_deq_ms += StepProfileStats::ms_since(t_deq);
            if (pack_err.load(std::memory_order_relaxed)) return false;

            if (!resolve_and_fetch_owned_rows(
                    li, sc, pool, out_hits, out_misses, defer_cache_commit,
                    on_nvme_submit, on_nvme_submit_ctx, dst_ptrs)) {
                return false;
            }
            out_local_own_count = q_totals[static_cast<size_t>(my_rank_u32)];
            return true;
        }

        const uint8_t* raw_base = sc.raw_rows.data();

        auto pack_chunk = [&](size_t c) {
            const size_t s = c * chunk_sz;
            const size_t e = std::min(K, s + chunk_sz);
            std::array<size_t, 4> cur = chunk_offs[c];
            for (size_t i = s; i < e; ++i) {
                const uint32_t idx = out_idx_ptr[i];
                const uint32_t tok_m = idx / kHeads;
                uint32_t q = 0u, local_m = 0u;
                map_tok(tok_m, q, local_m);
                const uint32_t head_idx = idx - tok_m * kHeads;
                const uint8_t* r264 = raw_base + i * ds41::engram::kPhysicalRowBytes;
                if (q == my_rank_u32) {
                    const size_t dst_row_idx = static_cast<size_t>(local_m) * kHeads + static_cast<size_t>(head_idx);
                    if (use_raw) {
                        std::memcpy(
                            raw_dst_base + dst_row_idx * ds41::engram::kPhysicalRowBytes,
                            r264,
                            ds41::engram::kPhysicalRowBytes);
                    } else {
                        dequant_row_to_bf16(
                            r264,
                            r264 + ds41::engram::kPhysicalFp8Bytes,
                            bf16_base + dst_row_idx * ds41::kEngramHeadDim);
                    }
                } else {
                    uint8_t* dst = sc.sparse_tx[q].data() + (cur[q]++) * kEntryBytes;
                    if (!ds41::engram::write_sparse_a2a_entry(dst, local_m, head_idx, r264)) {
                        pack_err.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        };
        const bool do_prof = prof_active_.load(std::memory_order_relaxed);
        auto t_deq = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (n_chunks > 1u) {
            pool.parallel_for(n_chunks, 1u, [&](size_t cs, size_t ce) {
                for (size_t c = cs; c < ce; ++c) pack_chunk(c);
            });
        } else {
            pack_chunk(0u);
        }
        if (do_prof) sc.last_deq_ms += StepProfileStats::ms_since(t_deq);
        if (pack_err.load(std::memory_order_relaxed)) return false;

        out_local_own_count = q_totals[static_cast<size_t>(my_rank_u32)];
        return true;
    }

    // Pass 25A: Compact 268 B Raw MXFP8+UE8M0 Decode Local Preparation (M <= 96, W = 4).
    // Fetches ONLY locally owned K_r raw rows into `sc.raw_rows` (with step-cache-first +
    // deferred LRU commit), ensures pinned `out_raw_buf` (`M * 24 * 264 B`), and packs
    // `K_r * 268 B` into `sc.decode_compact_tx` (zero 384 KiB memset, zero CPU dequant!).
    bool prepare_local_rows_decode_compact(
        int li,
        const int64_t* toks4_all,
        int M,
        PinnedHostBuf<uint8_t>& out_raw_buf,
        LayerScratch& sc,
        HostWorkerPool& pool,
        uint64_t& out_hits,
        uint64_t& out_misses,
        size_t& out_local_count,
        bool defer_cache_commit,
        ds41::engram::RawUringEngramReader::SubmitNotifyFn on_nvme_submit = nullptr,
        void* on_nvme_submit_ctx = nullptr
    ) {
        out_local_count = 0u;
        sc.decode_compact_tx.clear();
        if (M <= 0) return false;
        const size_t full_raw_bytes =
            static_cast<size_t>(M) * ds41::runtime::kEngramRowsPerLayer * ds41::engram::kPhysicalRowBytes;
        if (!out_raw_buf.ensure(full_raw_bytes)) return false;

        size_t K = 0u;
        if (!fetch_local_raw_rows(
                li, toks4_all, M, sc, pool, out_hits, out_misses, K, defer_cache_commit,
                on_nvme_submit, on_nvme_submit_ctx)) {
            return false;
        }
        out_local_count = K;
        if (K == 0u) return true;

        const bool do_prof = prof_active_.load(std::memory_order_relaxed);
        auto t_pk = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        sc.decode_compact_tx.resize(K * ds41::engram_dpf::kDecodeCompactEntryBytes);
        uint8_t* tx = sc.decode_compact_tx.data();
        const uint8_t* raw_base = sc.raw_rows.data();
        const uint32_t* idx_ptr = sc.owned_out_idx.data();
        if (K >= 512u) {
            pool.parallel_for(K, 128u, [&](size_t s, size_t e) {
                for (size_t i = s; i < e; ++i) {
                    (void)ds41::engram_dpf::write_decode_compact_entry(
                        tx + i * ds41::engram_dpf::kDecodeCompactEntryBytes,
                        idx_ptr[i],
                        raw_base + i * ds41::engram::kPhysicalRowBytes);
                }
            });
        } else {
            for (size_t i = 0u; i < K; ++i) {
                (void)ds41::engram_dpf::write_decode_compact_entry(
                    tx + i * ds41::engram_dpf::kDecodeCompactEntryBytes,
                    idx_ptr[i],
                    raw_base + i * ds41::engram::kPhysicalRowBytes);
            }
        }
        if (do_prof) sc.last_deq_ms += StepProfileStats::ms_since(t_pk);
        return true;
    }

    bool prepare_local_rows_from_toks4(
        int li,
        const int64_t* toks4_all,
        int M,
        PinnedHostBuf<__nv_bfloat16>& out_buf,
        LayerScratch& sc,
        HostWorkerPool& pool,
        uint64_t& out_hits,
        uint64_t& out_misses,
        bool defer_cache_commit = false,
        ds41::engram::RawUringEngramReader::SubmitNotifyFn on_nvme_submit = nullptr,
        void* on_nvme_submit_ctx = nullptr
    ) {
        if (M <= 0) return false;
        const size_t pad_M = (world_size_ == 4 && M >= sp_min_m_)
            ? (static_cast<size_t>((M + 3) / 4) * 4u)
            : static_cast<size_t>(M);
        const size_t alloc_elems = pad_M * ds41::runtime::kEngramFlatDim;
        if (!out_buf.ensure(alloc_elems)) return false;
        if (!prepare_local_rows_into_buf(
                li, toks4_all, M, out_buf.data(), sc, pool, out_hits, out_misses,
                defer_cache_commit, on_nvme_submit, on_nvme_submit_ctx)) {
            return false;
        }
        if (pad_M > static_cast<size_t>(M)) {
            const size_t tail_elems = (pad_M - static_cast<size_t>(M)) * ds41::runtime::kEngramFlatDim;
            std::memset(
                out_buf.data() + static_cast<size_t>(M) * ds41::runtime::kEngramFlatDim,
                0,
                tail_elems * sizeof(__nv_bfloat16));
        }
        return true;
    }

    HostWorkerPool& pool_for(int li) noexcept {
        return (li == 0) ? engram_pool_l1_ : engram_pool_l14_;
    }

    void start_prefetch_thread() {
        if (pf_thread_started_) return;
        pf_stopping_ = false;
        pf_layer_active_[0] = false;
        pf_layer_active_[1] = false;
        pf_job_gen_ = 0u;
        for (int li = 0; li < 2; ++li) {
            pf_threads_[li] = std::thread([this, li]() { prefetch_thread_loop(li); });
        }
        pf_thread_started_ = true;
    }

    void stop_prefetch_thread() {
        if (!pf_thread_started_) return;
        draft_pf_stop_.store(true, std::memory_order_release);
        pf_cancel_.store(true, std::memory_order_release);
        bool any_active = false;
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_stopping_ = true;
            any_active = pf_layer_active_[0] || pf_layer_active_[1];
            ++pf_job_gen_;
        }
        // P0.3: If any producer worker is still executing in-flight Engram transport during
        // teardown or after quarantine, poison transport BEFORE join() so peer_links_ aborts fast.
        if ((any_active || ingraph_quarantined_) && world_size_ > 1 && cluster_) {
            cluster_->mark_poisoned();
        }
        pf_cv_.notify_all();
        for (int li = 0; li < 2; ++li) {
            if (pf_threads_[li].joinable()) pf_threads_[li].join();
        }
        pf_thread_started_ = false;
        pf_stopping_ = false;
        pf_layer_active_[0] = false;
        pf_layer_active_[1] = false;
        pf_M_ = 0;
    }

    void wait_prefetch_idle() noexcept {
        if (!pf_thread_started_) return;
        std::unique_lock<std::mutex> lk(pf_mu_);
        if (pf_prefill_roce_mode_ == 0) {
            pf_prefill_roce_mode_ = -1;
            pf_cv_.notify_all();
        }
        pf_cv_.wait(lk, [&]() { return !pf_layer_active_[0] && !pf_layer_active_[1]; });
    }

    void prefetch_toks4_layer_into_step_cache(int li, const int64_t* toks4_buf, int n_toks) {
        if (li < 0 || li >= 2 || n_toks <= 0 || !toks4_buf || !layers_[li].active || !layers_[li].reader) return;
        LayerStore& ls = layers_[li];
        LayerScratch& sc = (li == 0) ? draft_pf_scratch_ : draft_pf_scratch_l14_;
        ds41::engram_dpf::StepPrefetchCache& scache = (li == 0) ? step_pf_cache_ : step_pf_cache_l14_;
        const uint16_t key_layer = static_cast<uint16_t>(ls.layer_id);
        const uint32_t key_gen = ls.is_packed4k ? 1u : 2u;

        sc.owned_gids.clear();
        sc.owned_out_idx.clear();
        sc.owned_local_rows.clear();
        sc.owned_gids.reserve(static_cast<size_t>(n_toks) * 8u);
        sc.owned_out_idx.reserve(static_cast<size_t>(n_toks) * 8u);
        sc.owned_local_rows.reserve(static_cast<size_t>(n_toks) * 8u);
        for (int m = 0; m < n_toks; ++m) {
            const int64_t* t4 = toks4_buf + static_cast<size_t>(m) * 4u;
            uint64_t rows[ds41::runtime::kEngramRowsPerLayer];
            if (!compute_row_ids(li, t4, rows)) return;
            for (int r = 0; r < ds41::runtime::kEngramRowsPerLayer; ++r) {
                const uint64_t gid = rows[r];
                uint64_t local_row = 0u;
                if (!map_owned_packed4k_row(ls, static_cast<uint32_t>(r), gid, local_row)) continue;
                if (scache.contains(key_layer, gid)) continue;
                bool dup = false;
                for (uint64_t prev_g : sc.owned_gids) {
                    if (prev_g == gid) { dup = true; break; }
                }
                if (dup) continue;
                sc.owned_gids.push_back(gid);
                sc.owned_out_idx.push_back(static_cast<uint32_t>(m * ds41::runtime::kEngramRowsPerLayer + r));
                sc.owned_local_rows.push_back(local_row);
            }
        }
        const size_t K = sc.owned_gids.size();
        if (K == 0u) return;

        sc.raw_rows.resize(K * ds41::engram::kPhysicalRowBytes);
        sc.miss_indices.clear();
        if (cache_enabled_) {
            sc.cache_lookups.resize(K);
            for (size_t i = 0; i < K; ++i) {
                auto& lk = sc.cache_lookups[i];
                lk.key = ds41::engram::EngramKey{key_layer, 0u, key_gen, sc.owned_gids[i]};
                lk.nvme_file_offset = 0u;
                lk.dst_buf = sc.raw_rows.data() + i * ds41::engram::kPhysicalRowBytes;
                lk.byte_len = static_cast<uint32_t>(ds41::engram::kPhysicalRowBytes);
                lk.token_pos = 0u;
            }
            sc.cache_res.clear();
            if (!hot_cache_.resolve_batch(sc.cache_lookups.data(), static_cast<uint32_t>(K), sc.cache_res)) {
                return;
            }
            for (const auto& m : sc.cache_res.misses) {
                sc.miss_indices.push_back(m.lookup_index);
            }
        } else {
            sc.miss_indices.resize(K);
            for (size_t i = 0; i < K; ++i) sc.miss_indices[i] = static_cast<uint32_t>(i);
        }
        if (sc.miss_indices.empty()) return;

        auto lease = ls.reader->acquire_slab_lease();
        if (!lease) return;
        const size_t max_slab_pages = lease.bytes() / ds41::engram::kPageBytes;
        if (max_slab_pages == 0u) return;

        if (ls.is_packed4k) {
            auto& tasks = sc.coalesce_plan.mutable_tasks();
            tasks.clear();
            tasks.reserve(sc.miss_indices.size());
            for (uint32_t raw_i : sc.miss_indices) {
                const uint64_t local_row = sc.owned_local_rows[raw_i];
                tasks.push_back(ds41::engram::CoalescedPageTask{
                    ls.data_byte_offset + ds41::engram::packed_page_file_offset(local_row),
                    raw_i,
                    static_cast<uint16_t>(ds41::engram::packed_row_offset_in_page(local_row)),
                    0u
                });
            }
            if (!sc.coalesce_plan.build_from_scratch(ls.reader->max_sqe_bytes(), coalesce_gap_pages_)) {
                return;
            }
            if (!sc.coalesce_plan.execute_and_scatter(
                    *ls.reader,
                    lease,
                    sc.raw_rows.data(),
                    ds41::engram::kPhysicalRowBytes,
                    static_cast<uint32_t>(ds41::engram::kPhysicalRowBytes),
                    ds41::engram::ReadMode::Auto,
                    K)) {
                return;
            }
        } else {
            std::vector<uint64_t> unique_pages;
            std::unordered_map<uint64_t, uint32_t> page_to_slot;
            auto add_range = [&](uint64_t abs_off, uint64_t nbytes) {
                uint64_t pf = abs_off & ~uint64_t(ds41::engram::kPageBytes - 1u);
                uint64_t pl = (abs_off + nbytes - 1u) & ~uint64_t(ds41::engram::kPageBytes - 1u);
                for (uint64_t p = pf; p <= pl; p += ds41::engram::kPageBytes) {
                    if (page_to_slot.find(p) == page_to_slot.end()) {
                        page_to_slot.emplace(p, static_cast<uint32_t>(unique_pages.size()));
                        unique_pages.push_back(p);
                    }
                }
            };
            for (uint32_t raw_i : sc.miss_indices) {
                const uint64_t gid = sc.owned_gids[raw_i];
                add_range(ls.w_file_off + gid * ds41::engram::kPhysicalFp8Bytes, ds41::engram::kPhysicalFp8Bytes);
                add_range(ls.s_file_off + gid * ds41::engram::kPhysicalScaleBytes, ds41::engram::kPhysicalScaleBytes);
            }
            if (unique_pages.size() > max_slab_pages) return;
            std::vector<ds41::engram::ReadRequest> reqs(unique_pages.size());
            for (size_t j = 0; j < unique_pages.size(); ++j) {
                reqs[j].file_offset = unique_pages[j];
                reqs[j].dst_buf = lease.slice(j * ds41::engram::kPageBytes, ds41::engram::kPageBytes);
                reqs[j].byte_len = static_cast<uint32_t>(ds41::engram::kPageBytes);
            }
            if (!ls.reader->read_batch(reqs.data(), static_cast<uint32_t>(reqs.size()))) return;
            const auto* slab_base = static_cast<const uint8_t*>(lease.data());
            auto copy_from = [&](uint64_t abs_off, uint8_t* dst, size_t nbytes) {
                size_t done = 0;
                while (done < nbytes) {
                    uint64_t cur = abs_off + done;
                    uint64_t poff = cur & ~uint64_t(ds41::engram::kPageBytes - 1u);
                    size_t inp = static_cast<size_t>(cur - poff);
                    size_t take = std::min(nbytes - done, ds41::engram::kPageBytes - inp);
                    size_t pidx = page_to_slot[poff];
                    std::memcpy(dst + done, slab_base + pidx * ds41::engram::kPageBytes + inp, take);
                    done += take;
                }
            };
            for (uint32_t raw_i : sc.miss_indices) {
                const uint64_t gid = sc.owned_gids[raw_i];
                uint8_t* dst264 = sc.raw_rows.data() + static_cast<size_t>(raw_i) * ds41::engram::kPhysicalRowBytes;
                copy_from(ls.w_file_off + gid * ds41::engram::kPhysicalFp8Bytes, dst264, ds41::engram::kPhysicalFp8Bytes);
                copy_from(ls.s_file_off + gid * ds41::engram::kPhysicalScaleBytes,
                          dst264 + ds41::engram::kPhysicalFp8Bytes, ds41::engram::kPhysicalScaleBytes);
            }
        }

        for (uint32_t raw_i : sc.miss_indices) {
            (void)scache.insert(key_layer, sc.owned_gids[raw_i],
                sc.raw_rows.data() + static_cast<size_t>(raw_i) * ds41::engram::kPhysicalRowBytes);
        }
    }

    // Pass 16J + 18E + 25A: Incremental Draft-Depth Engram NVMe Prefetch for BOTH L1 (li==0) and L14 (li==1).
    // Pass 25A upgrades:
    //   1. Checks `draft_pf_stop_` immediately for BOTH L1 & L14 before starting any new depth batch
    //      (eliminating the 0.88 ms Rank-0 finish_draft_prefetch stall on discarded B18 depths / forks!).
    //   2. Caps multi-user prefetch depth via `select_draft_pf_k_cap(cur_B, cur_K)` so C8/C16 never flood
    //      the NVMe SSD with discarded tail depths.
    //   3. Defer C1 fork candidates until after primary reads, except for
    //      P43D coalesced L1 reads on a queued C1 draft.
    //   4. L14 waits for the L1 root and follows its completed depths.
    //      Larger batches still yield until L1 catches up to publication.
    void run_incremental_draft_prefetch_layer(
        int li, int cur_B, int cur_K, const ds41::engram_dpf::DsparkStreamMailbox* mb
    ) {
        const int eff_K = ds41::engram_dpf::select_draft_pf_k_cap(cur_B, cur_K);
        if (cur_B <= 0 || eff_K <= 0) {
            if (li == 0) draft_pf_l1_done_phase_.store(cur_K + 1, std::memory_order_release);
            return;
        }
        if (li == 1) {
            while (draft_pf_l1_done_phase_.load(std::memory_order_acquire) < 0 &&
                   !draft_pf_stop_.load(std::memory_order_acquire) &&
                   !pf_cancel_.load(std::memory_order_acquire)) {
                cpu_pause_hint();
            }
            if (draft_pf_stop_.load(std::memory_order_acquire) || pf_cancel_.load(std::memory_order_acquire)) {
                return;
            }
        }
        std::vector<int64_t> toks4_buf;
        std::vector<int64_t> fork_toks4_buf;
        const bool c1_forks = cur_B == 1 && draft_pf_forks_;
        const bool coalesce_forks = c1_p43d_ && c1_forks && li == 0 && draft_pf_stream_.slot;
        if (coalesce_forks) toks4_buf.reserve(static_cast<size_t>(eff_K + 4) * 4u);
        toks4_buf.resize(static_cast<size_t>(cur_B) * 4u);

        // Phase 0 (t=0, BEFORE DSpark finishes 3L body!): Prefetch all B root tokens at base_pos!
        for (int b = 0; b < cur_B; ++b) {
            ds41::engram_dpf::build_incremental_toks4(
                draft_pf_hist3_[static_cast<size_t>(b)].data(),
                draft_pf_in_toks_[static_cast<size_t>(b)],
                nullptr, cur_B, b, /*depth=*/-1,
                toks4_buf.data() + static_cast<size_t>(b) * 4u,
                vision_enabled_);
        }
        if (!pf_cancel_.load(std::memory_order_acquire) &&
            !draft_pf_stop_.load(std::memory_order_acquire)) {
            prefetch_toks4_layer_into_step_cache(li, toks4_buf.data(), cur_B);
        }
        if (li == 0) {
            draft_pf_l1_done_phase_.store(0, std::memory_order_release);
        }

        // Phase j=0..eff_K-1: Observe each draft depth incrementally from GPU->CPU mailbox and submit io_uring!
        if (!mb) {
            if (li == 0) draft_pf_l1_done_phase_.store(cur_K + 1, std::memory_order_release);
            return;
        }
        std::vector<int32_t> local_draft(static_cast<size_t>(eff_K) * static_cast<size_t>(cur_B), 0);
        int fetched_j = 0;
        while (fetched_j < eff_K &&
               !pf_cancel_.load(std::memory_order_acquire) &&
               !draft_pf_stop_.load(std::memory_order_acquire)) {
            // L1 is the sole bridge to the ordinary mailbox, even while the
            // engine thread is committing taps or waiting for the next command.
            if (li == 0 && draft_pf_stream_.slot) draft_pf_stream_.pump();
            const uint32_t raw_pub = mb->load_published_acquire();
            uint32_t avail = std::min<uint32_t>(raw_pub, static_cast<uint32_t>(eff_K));
            if (li == 1) {
                const int l1_done = draft_pf_l1_done_phase_.load(std::memory_order_acquire);
                avail = static_cast<uint32_t>(ds41::engram_dpf::ready_l14_depths(
                    cur_B, static_cast<int>(avail), l1_done));
            }
            if (avail > static_cast<uint32_t>(fetched_j)) {
                const int up_to = std::min<int>(eff_K, static_cast<int>(avail));
                for (int d = fetched_j; d < up_to; ++d) {
                    for (int b = 0; b < cur_B; ++b) {
                        const size_t idx = static_cast<size_t>(d) * static_cast<size_t>(cur_B) + static_cast<size_t>(b);
                        local_draft[idx] = mb->tokens[idx];
                    }
                }
                const int n_prim = (up_to - fetched_j) * cur_B;
                toks4_buf.resize(static_cast<size_t>(n_prim) * 4u);
                int out_i = 0;
                for (int d = fetched_j; d < up_to; ++d) {
                    for (int b = 0; b < cur_B; ++b) {
                        int64_t* dst_t4 = toks4_buf.data() + static_cast<size_t>(out_i++) * 4u;
                        ds41::engram_dpf::build_incremental_toks4(
                            draft_pf_hist3_[static_cast<size_t>(b)].data(),
                            draft_pf_in_toks_[static_cast<size_t>(b)],
                            local_draft.data(), cur_B, b, d, dst_t4,
                            vision_enabled_);
                    }
                }
                // P43D: issue the two shallow sibling pairs with their L1
                // primary reads. Do not start a fork-only NVMe batch just
                // as the same worker is needed for verification.
                if (c1_forks) {
                    ds41::engram_dpf::stage_c1_forks(*mb, fetched_j, up_to,
                        toks4_buf, fork_toks4_buf, coalesce_forks);
                }
                prefetch_toks4_layer_into_step_cache(li, toks4_buf.data(), static_cast<int>(toks4_buf.size() / 4u));
                fetched_j = up_to;
                if (li == 0) {
                    draft_pf_l1_done_phase_.store(fetched_j, std::memory_order_release);
                }
            } else {
                cpu_pause_hint();
            }
        }
        // P43D leaves this deferred list empty on the queued L1 worker.
        if (!fork_toks4_buf.empty() &&
            !pf_cancel_.load(std::memory_order_acquire) &&
            !draft_pf_stop_.load(std::memory_order_acquire)) {
            prefetch_toks4_layer_into_step_cache(
                li, fork_toks4_buf.data(), static_cast<int>(fork_toks4_buf.size() / 4u));
        }
        if (li == 0) {
            draft_pf_l1_done_phase_.store(cur_K + 1, std::memory_order_release);
        }
    }

    // Pass 22A: Shared 0-ULP sparse-A2A 268B RoCE exchange + parallel scatter helper used identically
    // by both background async prefill threads (`from_bg_thread=true`) and main-thread fallback.
    bool run_sparse_a2a_exchange_and_scatter(
        int li,
        int sp_rows,
        bool layer_raw_gpu,
        size_t local_own_cnt,
        bool from_bg_thread,
        uint64_t* out_rx_deq_ns = nullptr
    ) {
        if (out_rx_deq_ns) *out_rx_deq_ns = 0u;
        uint8_t* q_raw_dst = layer_raw_gpu ? pf_raw_buf_[li].data() : nullptr;
        __nv_bfloat16* q_dst = layer_raw_gpu ? nullptr : pf_buf_[li].data();
        const uint32_t sp_rows_u32 = static_cast<uint32_t>(sp_rows);
        const size_t expected_own_rows =
            static_cast<size_t>(sp_rows) * ds41::runtime::kEngramRowsPerLayer;
        HostWorkerPool& deq_pool = pool_for(li);
        std::atomic<uint64_t> rx_deq_ns{0u};
        const bool track_deq = (out_rx_deq_ns != nullptr);
        size_t rx_entries_total = 0u;
        auto on_rx = [&](const uint8_t* entries_268b, size_t n_entries) -> bool {
            auto t_rx_deq = track_deq ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            std::atomic<bool> bad_hdr{false};
            auto work = [&](size_t s, size_t e) {
                for (size_t i = s; i < e; ++i) {
                    const uint8_t* ent =
                        entries_268b + i * ds41::engram::kSparseA2aEntryBytes;
                    uint32_t local_m = 0u, head_idx = 0u;
                    if (!ds41::engram::read_sparse_a2a_entry_header(
                            ent, sp_rows_u32, local_m, head_idx)) {
                        bad_hdr.store(true, std::memory_order_relaxed);
                        return;
                    }
                    const uint8_t* r264 = ent + ds41::engram::kSparseA2aHeaderBytes;
                    const size_t dst_row_idx =
                        static_cast<size_t>(local_m) * ds41::runtime::kEngramRowsPerLayer +
                        static_cast<size_t>(head_idx);
                    if (layer_raw_gpu) {
                        std::memcpy(
                            q_raw_dst + dst_row_idx * ds41::engram::kPhysicalRowBytes,
                            r264,
                            ds41::engram::kPhysicalRowBytes);
                    } else {
                        dequant_row_to_bf16(
                            r264,
                            r264 + ds41::engram::kPhysicalFp8Bytes,
                            q_dst + dst_row_idx * ds41::kEngramHeadDim);
                    }
                }
            };
            if (n_entries >= 512u) {
                deq_pool.parallel_for(n_entries, 128u, work);
            } else {
                work(0u, n_entries);
            }
            if (track_deq) {
                const uint64_t ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t_rx_deq).count());
                rx_deq_ns.fetch_add(ns, std::memory_order_relaxed);
            }
            return !bad_hdr.load(std::memory_order_relaxed);
        };
        const bool a2a_ok = cluster_->exchange_engram_sparse_a2a_268b(
            pf_scratch_[li].sparse_tx,
            expected_own_rows,
            on_rx,
            &rx_entries_total,
            from_bg_thread);
        if (out_rx_deq_ns) *out_rx_deq_ns = rx_deq_ns.load(std::memory_order_relaxed);
        if (!a2a_ok || (local_own_cnt + rx_entries_total != expected_own_rows)) {
            std::fprintf(stderr,
                "[ds41_engine] rank=%d FATAL: Engram sparse A2A failed/incomplete on L%d (bg=%d ok=%d local=%zu rx=%zu expected=%zu)\n",
                rank_, layers_[li].layer_id, from_bg_thread ? 1 : 0, a2a_ok ? 1 : 0,
                local_own_cnt, rx_entries_total, expected_own_rows);
            return false;
        }
        return true;
    }

    void prefetch_thread_loop(int li) {
        if (pf_pin_enabled_) {
            // Pin L1 & L14 prefetch threads to dedicated Cortex-X925 P-cores (7 & 8 on GB10),
            // staying off main engine core 5 and ring proxy core 6.
            (void)ds41::engram::pin_thread_x925(ds41::gb10::engram_prefetch_cpu(li), 0);
        }
        uint64_t seen_gen = 0u;
        for (;;) {
            PfJobMode cur_mode = PfJobMode::Batch;
            int cur_M = 0;
            bool cur_pp_ab = false;
            int cur_pp_ma = 0;
            bool cur_fused = false;
            bool cur_alloc_ok = false;
            bool cur_async_roce = false;
            bool cur_decode_compact = false;
            bool cur_async_prefill_capable = false;
            uint64_t cur_ingraph_seq = 0ULL;
            bool cur_rows_ready = false; // unpark_batch(): pf_buf_/pf_scratch_ already hold this layer
            PrefetchLayerState cur_ready_state{};
            bool cur_lookahead = false;
            bool cur_draft_active = false;
            int cur_draft_B = 0;
            int cur_draft_K = 0;
            const ds41::engram_dpf::DsparkStreamMailbox* cur_draft_mb = nullptr;
            {
                std::unique_lock<std::mutex> lk(pf_mu_);
                pf_cv_.wait(lk, [&]() { return pf_job_gen_ != seen_gen || pf_stopping_; });
                seen_gen = pf_job_gen_;
                if (pf_stopping_) return;
                cur_mode = pf_mode_;
                cur_M = pf_M_;
                cur_pp_ab = pf_pp_ab_split_;
                cur_pp_ma = pf_pp_ma_;
                cur_fused = pf_fused_decode_;
                cur_alloc_ok = pf_fused_alloc_ok_;
                cur_async_roce = pf_async_roce_;
                cur_decode_compact = pf_decode_compact_;
                cur_async_prefill_capable = pf_async_prefill_capable_;
                cur_ingraph_seq = pf_ingraph_seq_;
                cur_rows_ready = pf_mode_ == PfJobMode::Batch && pf_rows_ready_[li];
                if (cur_rows_ready) cur_ready_state = pf_layer_[li];
                pf_rows_ready_[li] = false;
                cur_lookahead = pf_lookahead_job_;
                cur_draft_active = pf_layer_active_[li];
                cur_draft_B = draft_pf_B_;
                cur_draft_K = draft_pf_K_;
                cur_draft_mb = draft_pf_mb_;
            }

            if (cur_mode == PfJobMode::DraftIncremental) {
                if (cur_draft_active) {
                    run_incremental_draft_prefetch_layer(li, cur_draft_B, cur_draft_K, cur_draft_mb);
                    {
                        std::lock_guard<std::mutex> lk(pf_mu_);
                        // Pass 26D: Preserve `pf_layer_active_[li]` if a zero-wait `Batch` handoff
                        // already bumped `pf_job_gen_` while our last draft NVMe read completed!
                        if (pf_job_gen_ == seen_gen) {
                            pf_layer_active_[li] = false;
                        }
                    }
                    pf_cv_.notify_all();
                }
                continue;
            }

            // A resumed batch can leave one layer finished: it has no work for that layer's worker.
            if (!cur_draft_active) continue;

            // Pass 13B/15J/18B/18E/20E/22A: Priority L1-before-L14 (`DS41_ENGRAM_PRIO_L1`):
            //   - Pass 22A: Wait for L1 local NVMe (`pf_l1_nvme_done_`) before launching L14 NVMe
            //     whenever `prio_l1_mode_ >= 1` or async RoCE is enabled! Eliminates L1/L14 SSD &
            //     Grace-CPU contention during the tight 18 ms L0 window on PF_4K while L14 NVMe
            //     still overlaps L1 RoCE + L1..L13 (250-700 ms)!
            bool skip_work = pf_cancel_.load(std::memory_order_acquire);
            if (!skip_work && li == 1 && !cur_fused && cur_M >= 1 &&
                (cur_async_roce || cur_async_prefill_capable ||
                 (prio_l1_mode_ > 0 && layers_[0].active && layers_[0].reader))) {
                const bool wait_strict_ready = (!cur_async_roce && !cur_async_prefill_capable && prio_l1_mode_ >= 2);
                std::unique_lock<std::mutex> lk(pf_mu_);
                pf_cv_.wait(lk, [&]() {
                    if (wait_strict_ready) {
                        return pf_layer_[0].ready ||
                               !pf_layer_active_[0] ||
                               pf_stopping_ ||
                               pf_cancel_.load(std::memory_order_acquire) ||
                               pf_job_gen_ != seen_gen;
                    }
                    return pf_l1_nvme_done_ ||
                           pf_l1_roce_done_ ||
                           pf_layer_[0].ready ||
                           !pf_layer_active_[0] ||
                           pf_stopping_ ||
                           pf_cancel_.load(std::memory_order_acquire) ||
                           pf_job_gen_ != seen_gen;
                });
                if (pf_stopping_) return;
                const bool l1_failed =
                    (cur_async_roce || cur_async_prefill_capable) &&
                    layers_[0].active && layers_[0].reader &&
                    pf_layer_[0].ready && !pf_layer_[0].ok;
                skip_work = l1_failed || pf_cancel_.load(std::memory_order_acquire) || (pf_job_gen_ != seen_gen);
            }

            bool ok = false;
            bool did_bg_roce = false;
            bool used_sparse = false;
            bool used_raw_gpu = false;
            bool need_deferred_commit = false;
            uint64_t gathered_ig_seq = 0ULL;
            size_t local_own_cnt = 0u;
            uint64_t hits = 0u, misses = 0u;
            const auto l1_submit_cb = (li == 0 && prio_l1_mode_ == 1 && !cur_fused && !cur_async_roce &&
                                       !cur_async_prefill_capable && cur_M > 96)
                ? &ExternalEngramStore::on_l1_nvme_submit_trampoline
                : nullptr;
            void* l1_submit_ctx = l1_submit_cb ? static_cast<void*>(this) : nullptr;
            if (!skip_work &&
                cur_M > 0 && layers_[li].active && layers_[li].reader) {
                if (cur_fused) {
                    if (cur_alloc_ok) {
                        const size_t full_elems = static_cast<size_t>(cur_M) * ds41::runtime::kEngramFlatDim;
                        __nv_bfloat16* dst = pf_fused_buf_.data() + static_cast<size_t>(li) * full_elems;
                        ok = prepare_local_rows_into_buf(
                            li, batch_toks4_.data(), cur_M, dst, pf_scratch_[li], pool_for(li),
                            hits, misses, /*defer_cache_commit=*/false);
                    }
                } else {
                    if (!wait_h2d_event_safe(
                            pf_h2d_ev_[li], pf_h2d_ev_recorded_[li], pf_h2d_stream_[li], "pf_buf_reuse")) {
                        ok = false;
                    } else {
                        // Pass 25A: Always defer Tier-2 LRU admission off the critical path (ALL M >= 1!)
                        // so L1/L14 RoCE & GPU Segment B never wait on shard locks / CRC32 / LRU writes!
                        const bool defer_commit = cache_enabled_;
                        used_sparse = is_sp_sparse_a2a_eligible(li, cur_M, cur_fused);
                        // A lookahead read hides behind the previous chunk's GPU work: leave the CPU cores alone.
                        pf_scratch_[li].allow_read_rings = !cur_lookahead;
                        if (used_sparse) {
                            const int m_sp_stride = (cur_M + 3) / 4;
                            const int sp_row_off  = rank_ * m_sp_stride;
                            const int mb_cur      = cur_M - cur_pp_ma;
                            const int mb_sp_stride = (mb_cur + 3) / 4;
                            const int mb_sp_cur   = std::max(0, std::min(mb_sp_stride, mb_cur - rank_ * mb_sp_stride));
                            const int sp_rows     = cur_pp_ab
                                ? (cur_pp_ma / 4 + mb_sp_cur)
                                : std::max(0, std::min(m_sp_stride, cur_M - sp_row_off));
                            used_raw_gpu = gpu_dequant_enabled_;
                            if (cur_rows_ready) {
                                ok = true;
                                local_own_cnt = cur_ready_state.sparse_local_own_count;
                                hits = cur_ready_state.cache_hits;
                                misses = cur_ready_state.cache_misses;
                            } else
                            ok = prepare_local_rows_sparse_a2a(
                                li, batch_toks4_.data(), cur_M, m_sp_stride, sp_row_off, sp_rows,
                                cur_pp_ab, cur_pp_ma,
                                pf_buf_[li], used_raw_gpu ? &pf_raw_buf_[li] : nullptr,
                                pf_scratch_[li], pool_for(li),
                                hits, misses, local_own_cnt, defer_commit,
                                l1_submit_cb, l1_submit_ctx);
                            if (li == 0) {
                                {
                                    std::lock_guard<std::mutex> lk(pf_mu_);
                                    pf_l1_nvme_done_ = true;
                                }
                                pf_cv_.notify_all();
                            }
                            // Pass 22A: Two-phase armed async background prefill sparse-A2A RoCE!
                            // Waits until `forward_tokens` finishes pre-layer `peer_links_` host collectives
                            // (`arm_async_prefill_roce`), then executes L1 sparse A2A behind L0 and L14 sparse A2A behind L1..L13!
                            if (ok && cur_async_prefill_capable && layers_[li].is_packed4k && world_size_ > 1 && cluster_) {
                                bool do_bg_sparse = false;
                                {
                                    std::unique_lock<std::mutex> lk(pf_mu_);
                                    pf_cv_.wait(lk, [&]() {
                                        if (pf_stopping_ || pf_cancel_.load(std::memory_order_acquire) || pf_job_gen_ != seen_gen) {
                                            return true;
                                        }
                                        if (pf_prefill_roce_mode_ == 0) return false;
                                        if (li == 1 && pf_prefill_roce_mode_ > 0 && pf_prefill_roce_layer_[1] &&
                                            layers_[0].active && layers_[0].reader &&
                                            !pf_l1_roce_done_ && pf_layer_active_[0]) {
                                            return false;
                                        }
                                        return true;
                                    });
                                    if (pf_stopping_) return;
                                    const bool cancelled =
                                        pf_cancel_.load(std::memory_order_acquire) || (pf_job_gen_ != seen_gen);
                                    const bool l1_bad =
                                        (li == 1) && layers_[0].active && layers_[0].reader &&
                                        pf_layer_[0].ready && !pf_layer_[0].ok;
                                    if (!cancelled && !l1_bad && pf_prefill_roce_mode_ > 0 && pf_prefill_roce_layer_[li]) {
                                        do_bg_sparse = true;
                                    } else if (l1_bad) {
                                        ok = false;
                                    }
                                }
                                if (do_bg_sparse) {
                                    ok = run_sparse_a2a_exchange_and_scatter(
                                        li, sp_rows, used_raw_gpu, local_own_cnt, /*from_bg_thread=*/true, nullptr);
                                    did_bg_roce = ok;
                                }
                            }
                        } else if (cur_decode_compact && layers_[li].is_packed4k && world_size_ == 4 && cluster_) {
                            // Pass 25A: Compact 268 B Raw MXFP8+UE8M0 Decode Hypercube AllGather + GPU Dequant!
                            used_raw_gpu = true;
                            ok = prepare_local_rows_decode_compact(
                                li, batch_toks4_.data(), cur_M, pf_raw_buf_[li], pf_scratch_[li], pool_for(li),
                                hits, misses, local_own_cnt, defer_commit, l1_submit_cb, l1_submit_ctx);
                            if (li == 0) {
                                {
                                    std::lock_guard<std::mutex> lk(pf_mu_);
                                    pf_l1_nvme_done_ = true;
                                }
                                pf_cv_.notify_all();
                            }
                            if (ok && cur_async_roce) {
                                if (li == 1 && layers_[0].active && layers_[0].reader) {
                                    std::unique_lock<std::mutex> lk(pf_mu_);
                                    pf_cv_.wait(lk, [&]() {
                                        return pf_l1_roce_done_ ||
                                               !pf_layer_active_[0] ||
                                               pf_stopping_ ||
                                               pf_cancel_.load(std::memory_order_acquire) ||
                                               pf_job_gen_ != seen_gen;
                                    });
                                    if (pf_stopping_) return;
                                    if (!pf_layer_[0].ready || !pf_layer_[0].ok ||
                                        pf_cancel_.load(std::memory_order_acquire) || pf_job_gen_ != seen_gen) {
                                        ok = false;
                                    }
                                }
                                if (ok) {
                                    const size_t total_expected =
                                        static_cast<size_t>(cur_M) * ds41::runtime::kEngramRowsPerLayer;
                                    const bool use_mapped_dst =
                                        (cur_ingraph_seq != 0ULL && ingraph_raw_h_[li] != nullptr);
                                    uint8_t* dst_raw =
                                        use_mapped_dst
                                            ? (ingraph_raw_h_[li] +
                                               static_cast<size_t>(
                                                   ds41::engram_ingraph::slot_index_for_seq(cur_ingraph_seq)) *
                                                   ds41::engram_ingraph::kSlotStrideBytes)
                                            : pf_raw_buf_[li].data();
                                    ok = cluster_->hypercube_allgather_compact_268b(
                                        pf_scratch_[li].decode_compact_tx.data(),
                                        local_own_cnt,
                                        total_expected,
                                        dst_raw,
                                        /*from_bg_thread=*/true);
                                    did_bg_roce = ok;
                                    if (ok && use_mapped_dst) {
                                        gathered_ig_seq = cur_ingraph_seq;
                                    }
                                }
                            }
                        } else {
                            ok = prepare_local_rows_from_toks4(
                                li, batch_toks4_.data(), cur_M, pf_buf_[li], pf_scratch_[li], pool_for(li),
                                hits, misses, defer_commit, l1_submit_cb, l1_submit_ctx);
                            if (li == 0) {
                                {
                                    std::lock_guard<std::mutex> lk(pf_mu_);
                                    pf_l1_nvme_done_ = true;
                                }
                                pf_cv_.notify_all();
                            }
                            if (ok && cur_async_roce && layers_[li].is_packed4k && world_size_ > 1 && cluster_) {
                                if (li == 1 && layers_[0].active && layers_[0].reader) {
                                    std::unique_lock<std::mutex> lk(pf_mu_);
                                    pf_cv_.wait(lk, [&]() {
                                        return pf_l1_roce_done_ ||
                                               !pf_layer_active_[0] ||
                                               pf_stopping_ ||
                                               pf_cancel_.load(std::memory_order_acquire) ||
                                               pf_job_gen_ != seen_gen;
                                    });
                                    if (pf_stopping_) return;
                                    if (!pf_layer_[0].ready || !pf_layer_[0].ok ||
                                        pf_cancel_.load(std::memory_order_acquire) || pf_job_gen_ != seen_gen) {
                                        ok = false;
                                    }
                                }
                                if (ok) {
                                    const size_t full_elems =
                                        static_cast<size_t>(cur_M) * ds41::runtime::kEngramFlatDim;
                                    ok = cluster_->hypercube_gather_disjoint_bf16(
                                        pf_buf_[li].data(), full_elems, /*from_bg_thread=*/true);
                                    did_bg_roce = ok;
                                }
                            }
                        }
                        need_deferred_commit =
                            ok && defer_commit && !cur_rows_ready && !pf_scratch_[li].cache_res.misses.empty();
                    }
                }
            }
            if (l1_submit_cb) notify_l1_nvme_submitted();

            // Idea #2: Publish release sequence (or explicit terminal kError sentinel!) directly
            // to pinned+mapped GPU-visible control word BEFORE acquiring `pf_mu_` so GPU wakes
            // with zero host mutex/futex latency! Uses atomic CAS from kPending so a late worker
            // finishing after cancellation/timeout can never overwrite kError back to kReady.
            if (cur_ingraph_seq != 0ULL && ingraph_ctrl_h_[li] != nullptr) {
                const uint32_t sidx = ds41::engram_ingraph::slot_index_for_seq(cur_ingraph_seq);
                const bool cancelled = pf_cancel_.load(std::memory_order_acquire);
                const ds41::engram_ingraph::SlotStatus st =
                    (ok && did_bg_roce && !cancelled) ? ds41::engram_ingraph::SlotStatus::kReady
                                                      : ds41::engram_ingraph::SlotStatus::kError;
                ingraph_ctrl_h_[li][sidx].host_pub_ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count());
                (void)ds41::engram_ingraph::cas_publish_state_host(
                    &ingraph_ctrl_h_[li][sidx].state_seq, cur_ingraph_seq, st);
            }

            {
                std::lock_guard<std::mutex> lk(pf_mu_);
                pf_layer_[li].ok = ok;
                pf_layer_[li].gathered = did_bg_roce;
                pf_layer_[li].sparse_a2a = used_sparse;
                pf_layer_[li].raw_gpu_dequant = used_raw_gpu;
                pf_layer_[li].gathered_ingraph_seq = gathered_ig_seq;
                pf_layer_[li].sparse_local_own_count = local_own_cnt;
                pf_layer_[li].draft_hits = ok ? pf_scratch_[li].draft_hits : 0;
                pf_layer_[li].cache_hits = hits;
                pf_layer_[li].cache_misses = misses;
                pf_layer_[li].lock_ms = pf_scratch_[li].last_lock_ms;
                pf_layer_[li].deq_ms = pf_scratch_[li].last_deq_ms;
                pf_layer_[li].ready = true;
                if (li == 0) {
                    pf_l1_nvme_done_ = true;
                    pf_l1_roce_done_ = true;
                }
                if (!need_deferred_commit) {
                    pf_layer_active_[li] = false;
                }
            }
            pf_cv_.notify_all();

            // Commit prefill NVMe misses into Tier-2 LRU completely off the GPU critical path!
            // `pf_layer_active_[li]` stays true until commit finishes so `wait_prefetch_idle()`
            // strictly protects `pf_scratch_[li]` from reuse on the next batch.
            if (need_deferred_commit) {
                if (!pf_cancel_.load(std::memory_order_acquire)) {
                    commit_scratch_misses_to_cache(pf_scratch_[li]);
                }
                {
                    std::lock_guard<std::mutex> lk(pf_mu_);
                    pf_layer_active_[li] = false;
                }
                pf_cv_.notify_all();
            }
        }
    }

    bool matches_prefetched_chunk(
        int li,
        const int32_t* h_slot_ids,
        const int32_t* h_token_ids,
        const int32_t* h_positions,
        int mc
    ) const noexcept {
        if (pf_M_ <= 0 || mc <= 0 || !h_slot_ids || !h_positions) return false;
        const int m0 = pf_layer_[li].next_m0;
        if (m0 < 0 || m0 + mc > pf_M_) return false;
        if (std::memcmp(h_slot_ids, batch_slots_.data() + m0, static_cast<size_t>(mc) * sizeof(int32_t)) != 0) {
            return false;
        }
        if (std::memcmp(h_positions, batch_positions_.data() + m0, static_cast<size_t>(mc) * sizeof(int32_t)) != 0) {
            return false;
        }
        if (h_token_ids) {
            if (!batch_has_tokens_) return false;
            if (std::memcmp(h_token_ids, batch_tokens_.data() + m0, static_cast<size_t>(mc) * sizeof(int32_t)) != 0) {
                return false;
            }
        } else if (batch_has_tokens_) {
            return false;
        }
        return true;
    }

    // Idea #2: Query whether the active background batch prefetch is armed for in-graph
    // device-polled readiness and return fixed CUDA-graph-invariant mapped pointers.
    bool query_ingraph_step_impl(
        const int32_t* h_slot_ids,
        const int32_t* h_token_ids,
        const int32_t* h_positions,
        int M,
        ds41::engram_ingraph::EngramInGraphStepDesc* out_desc
    ) noexcept {
        if (!out_desc || !ingraph_wait_enabled_ || !ingraph_slots_ready_ ||
            ingraph_quarantined_ || !pf_thread_started_) {
            return false;
        }
        if (M <= 0 || M > ds41::engram_ingraph::kMaxM || pf_M_ != M) {
            return false;
        }
        if (!matches_prefetched_chunk(0, h_slot_ids, h_token_ids, h_positions, M) ||
            !matches_prefetched_chunk(1, h_slot_ids, h_token_ids, h_positions, M)) {
            return false;
        }
        uint64_t seq = 0ULL;
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            if (pf_mode_ != PfJobMode::Batch || pf_ingraph_seq_ == 0ULL ||
                !pf_decode_compact_ || !pf_async_roce_ || pf_fused_decode_) {
                return false;
            }
            seq = pf_ingraph_seq_;
        }
        out_desc->seq = seq;
        for (int li = 0; li < 2; ++li) {
            out_desc->d_ctrl[li]  = ingraph_ctrl_d_[li];
            out_desc->d_raw[li]   = ingraph_raw_d_[li];
            out_desc->d_telem[li] = ingraph_telem_d_[li];
            out_desc->h_telem[li] = ingraph_telem_h_[li];
        }
        return true;
    }

    // Bounded wait on CPU for worker `li` (typically L14 for DS41_EARLY_WORK=15 L14 hoist) to finish
    // writing raw 264B rows for `seq` into its double-buffered mapped slot. Never hangs past `timeout_ns`.
    bool wait_ingraph_layer_impl(int li, uint64_t seq, uint64_t timeout_ns) noexcept {
        if (li < 0 || li >= 2 || seq == 0ULL || !pf_thread_started_ || ingraph_quarantined_) return false;
        const auto dur = std::chrono::nanoseconds(
            timeout_ns > 0ULL ? timeout_ns : (ds41::engram_ingraph::kDefaultTimeoutMs * 1000000ULL));
        bool done = false;
        bool ok = false;
        {
            std::unique_lock<std::mutex> lk(pf_mu_);
            done = pf_cv_.wait_for(lk, dur, [&]() {
                return pf_layer_[li].ready || !pf_layer_active_[li] || pf_ingraph_seq_ != seq || pf_stopping_;
            });
            ok = done && (pf_ingraph_seq_ == seq) && pf_layer_[li].ready && pf_layer_[li].ok && pf_layer_[li].gathered;
        }
        if (!done) {
            // Producer stalled past timeout budget -> cancel, quarantine mapped slots, poison cluster,
            // and CAS-publish kError so GPU wait exits cleanly.
            ingraph_quarantined_ = true;
            cancel_pending_ingraph(seq);
            if (world_size_ > 1 && cluster_) cluster_->mark_poisoned();
            return false;
        }
        return ok;
    }

    // Bounded post-sync completion check & telemetry harvest for an in-graph Engram step.
    bool finish_ingraph_step_impl(
        uint64_t seq,
        uint64_t timeout_ns,
        bool* out_l1_ok,
        bool* out_l14_ok,
        bool* out_worker_timed_out
    ) noexcept {
        bool ok[2] = {false, false};
        bool timed_out = false;
        uint64_t hits[2] = {0u, 0u};
        uint64_t misses[2] = {0u, 0u};
        uint64_t dhits[2] = {0u, 0u};
        double lock_ms = 0.0;
        double deq_ms = 0.0;
        const auto dur = std::chrono::nanoseconds(
            timeout_ns > 0ULL ? timeout_ns : (ds41::engram_ingraph::kDefaultTimeoutMs * 1000000ULL));
        {
            std::unique_lock<std::mutex> lk(pf_mu_);
            const bool done = pf_cv_.wait_for(lk, dur, [&]() {
                return ((pf_layer_[0].ready || !pf_layer_active_[0]) &&
                        (pf_layer_[1].ready || !pf_layer_active_[1])) ||
                       pf_ingraph_seq_ != seq || pf_stopping_;
            });
            if (!done) {
                timed_out = true;
            } else {
                for (int li = 0; li < 2; ++li) {
                    ok[li] = (pf_ingraph_seq_ == seq) && pf_layer_[li].ready && pf_layer_[li].ok && pf_layer_[li].gathered;
                    hits[li]   = pf_layer_[li].cache_hits;
                    misses[li] = pf_layer_[li].cache_misses;
                    dhits[li]  = pf_layer_[li].draft_hits;
                    lock_ms   += pf_layer_[li].lock_ms;
                    deq_ms    += pf_layer_[li].deq_ms;
                    pf_layer_[li].consumed = true;
                    pf_layer_[li].next_m0 = pf_M_;
                }
            }
        }
        if (out_l1_ok)  *out_l1_ok  = ok[0];
        if (out_l14_ok) *out_l14_ok = ok[1];
        if (out_worker_timed_out) *out_worker_timed_out = timed_out;
        if (timed_out) {
            ingraph_quarantined_ = true;
            cancel_pending_ingraph(seq);
            if (world_size_ > 1 && cluster_) cluster_->mark_poisoned();
            return false;
        }
        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) {
            prof->engram_draft_hits[0] += dhits[0];
            prof->engram_draft_hits[1] += dhits[1];
            prof->engram_cache_hits    += hits[0] + hits[1];
            prof->engram_cache_misses  += misses[0] + misses[1];
            prof->engram_lock_ms       += lock_ms;
            prof->engram_deq_ms        += deq_ms;
        }
        return ok[0] && ok[1];
    }

    ds41::runtime::EngramFetchStatus fetch_rows_impl(
        int layer_id,
        const int32_t* h_slot_ids,
        const int32_t* h_token_ids,
        const int32_t* h_positions,
        int mc,
        __nv_bfloat16* d_engram_rows_bf16,
        cudaStream_t stream
    ) {
        const int li = (layer_id == ds41::kEngramLayers[0]) ? 0
                     : (layer_id == ds41::kEngramLayers[1] ? 1 : -1);
        if (li < 0 || !layers_[li].active || !layers_[li].reader) {
            return ds41::runtime::EngramFetchStatus::ABSENT;
        }
        if (mc <= 0 || !d_engram_rows_bf16) {
            return ds41::runtime::EngramFetchStatus::ERROR;
        }
        LayerStore& ls = layers_[li];
        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;

        // Fast path: consume async parallel-prefetched full-batch buffer!
        // On decode (M <= 96, both layers active), L1 waits for BOTH L1 & L14 local NVMe and fuses
        // [L1 | L14] into ONE SINGLE `hypercube_gather_disjoint_bf16` call (halving RoCE round-trips
        // and cross-rank NVMe tail skew!). Prefill (M > 96) stays per-layer so L14 overlaps L2..L13.
        if (pf_thread_started_ && matches_prefetched_chunk(li, h_slot_ids, h_token_ids, h_positions, mc)) {
            const int m0 = pf_layer_[li].next_m0;
            const size_t full_elems = static_cast<size_t>(pf_M_) * ds41::runtime::kEngramFlatDim;
            const bool sp_quarter_active =
                ls.is_packed4k &&
                world_size_ == 4 &&
                cluster_ != nullptr &&
                cluster_->is_active() &&
                cluster_->sp_prefill_enabled() &&
                !pf_fused_decode_ &&
                pf_M_ >= sp_min_m_;
            const int m_sp_stride = sp_quarter_active ? ((pf_M_ + 3) / 4) : pf_M_;
            const int sp_row_off  = sp_quarter_active ? (rank_ * m_sp_stride) : 0;
            const int sp_rows     = sp_quarter_active
                ? (pf_pp_ab_split_
                      ? (pf_pp_ma_ / 4 +
                         std::max(0, std::min(((pf_M_ - pf_pp_ma_) + 3) / 4,
                                              (pf_M_ - pf_pp_ma_) - rank_ * (((pf_M_ - pf_pp_ma_) + 3) / 4))))
                      : std::max(0, std::min(m_sp_stride, pf_M_ - sp_row_off)))
                : pf_M_;

            if (!pf_layer_[li].consumed) {
                if (li == 0 && pf_fused_decode_ && !pf_layer_[1].consumed) {
                    auto tw = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    bool ok0 = false, ok1 = false;
                    uint64_t hits0 = 0u, misses0 = 0u, hits1 = 0u, misses1 = 0u;
                    double lock_ms_sum = 0.0, deq_ms_sum = 0.0;
                    {
                        std::unique_lock<std::mutex> lk(pf_mu_);
                        pf_cv_.wait(lk, [&]() {
                            return (pf_layer_[0].ready || !pf_layer_active_[0]) &&
                                   (pf_layer_[1].ready || !pf_layer_active_[1]);
                        });
                        ok0 = pf_layer_[0].ready && pf_layer_[0].ok;
                        ok1 = pf_layer_[1].ready && pf_layer_[1].ok;
                        if (prof) {
                            prof->engram_draft_hits[0] += pf_layer_[0].draft_hits;
                            prof->engram_draft_hits[1] += pf_layer_[1].draft_hits;
                        }
                        hits0 = pf_layer_[0].cache_hits;
                        misses0 = pf_layer_[0].cache_misses;
                        hits1 = pf_layer_[1].cache_hits;
                        misses1 = pf_layer_[1].cache_misses;
                        lock_ms_sum = pf_layer_[0].lock_ms + pf_layer_[1].lock_ms;
                        deq_ms_sum = pf_layer_[0].deq_ms + pf_layer_[1].deq_ms;
                    }
                    if (prof) {
                        const double nvme_ms = StepProfileStats::ms_since(tw);
                        prof->engram_nvme_ms += nvme_ms;
                        prof->engram_l1_nvme_ms += nvme_ms;
                        prof->engram_lock_ms += lock_ms_sum;
                        prof->engram_deq_ms += deq_ms_sum;
                        prof->engram_cache_hits += hits0 + hits1;
                        prof->engram_cache_misses += misses0 + misses1;
                    }
                    if (!ok0 || !ok1) {
                        if (world_size_ > 1 && cluster_) cluster_->mark_poisoned();
                        return ds41::runtime::EngramFetchStatus::ERROR;
                    }
                    if (world_size_ > 1 && cluster_ && cluster_->is_active()) {
                        auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (!cluster_->hypercube_gather_disjoint_bf16(pf_fused_buf_.data(), 2u * full_elems)) {
                            return ds41::runtime::EngramFetchStatus::ERROR;
                        }
                        if (prof) {
                            const double roce_ms = StepProfileStats::ms_since(tr);
                            prof->engram_roce_ms += roce_ms;
                            prof->engram_l1_roce_ms += roce_ms;
                        }
                    }
                    pf_layer_[0].gathered = true;
                    pf_layer_[1].gathered = true;
                    pf_layer_[0].consumed = true;
                    pf_layer_[1].consumed = true;
                } else {
                    auto tw = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    bool layer_ok = false;
                    bool already_gathered = false;
                    bool layer_sparse = false;
                    bool layer_raw_gpu = false;
                    size_t local_own_cnt = 0u;
                    uint64_t hits = 0u, misses = 0u;
                    double layer_lock_ms = 0.0, layer_deq_ms = 0.0;
                    {
                        std::unique_lock<std::mutex> lk(pf_mu_);
                        if (pf_prefill_roce_mode_ == 0) {
                            pf_prefill_roce_mode_ = -1;
                            pf_cv_.notify_all();
                        }
                        pf_cv_.wait(lk, [&]() { return pf_layer_[li].ready || !pf_layer_active_[li]; });
                        layer_ok = pf_layer_[li].ready && pf_layer_[li].ok;
                        already_gathered = pf_layer_[li].gathered;
                        layer_sparse = pf_layer_[li].sparse_a2a;
                        layer_raw_gpu = pf_layer_[li].raw_gpu_dequant;
                        local_own_cnt = pf_layer_[li].sparse_local_own_count;
                        if (prof) prof->engram_draft_hits[li] += pf_layer_[li].draft_hits;
                        hits = pf_layer_[li].cache_hits;
                        misses = pf_layer_[li].cache_misses;
                        layer_lock_ms = pf_layer_[li].lock_ms;
                        layer_deq_ms = pf_layer_[li].deq_ms;
                    }
                    if (prof) {
                        const double nvme_ms = StepProfileStats::ms_since(tw);
                        prof->engram_nvme_ms += nvme_ms;
                        if (li == 0) prof->engram_l1_nvme_ms += nvme_ms;
                        else         prof->engram_l14_nvme_ms += nvme_ms;
                        prof->engram_lock_ms += layer_lock_ms;
                        prof->engram_deq_ms += layer_deq_ms;
                        prof->engram_cache_hits += hits;
                        prof->engram_cache_misses += misses;
                    }
                    if (!layer_ok) {
                        if (ls.is_packed4k && world_size_ > 1 && cluster_) cluster_->mark_poisoned();
                        return ds41::runtime::EngramFetchStatus::ERROR;
                    }

                    // Single full-batch RoCE gather on the main thread when not already completed
                    // asynchronously on isolated legacy peer_links_::qp!
                    if (!already_gathered && ls.is_packed4k && world_size_ > 1 && cluster_ && cluster_->is_active()) {
                        auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        uint64_t rx_deq_ns = 0u;
                        if (layer_sparse) {
                            if (!run_sparse_a2a_exchange_and_scatter(
                                    li, sp_rows, layer_raw_gpu, local_own_cnt,
                                    /*from_bg_thread=*/false, prof ? &rx_deq_ns : nullptr)) {
                                cluster_->mark_poisoned();
                                return ds41::runtime::EngramFetchStatus::ERROR;
                            }
                        } else if (layer_raw_gpu) {
                            const size_t total_expected =
                                static_cast<size_t>(pf_M_) * ds41::runtime::kEngramRowsPerLayer;
                            if (!cluster_->hypercube_allgather_compact_268b(
                                    pf_scratch_[li].decode_compact_tx.data(),
                                    local_own_cnt,
                                    total_expected,
                                    pf_raw_buf_[li].data(),
                                    /*from_bg_thread=*/false)) {
                                return ds41::runtime::EngramFetchStatus::ERROR;
                            }
                        } else {
                            __nv_bfloat16* layer_base = pf_fused_decode_
                                ? (pf_fused_buf_.data() + static_cast<size_t>(li) * full_elems)
                                : pf_buf_[li].data();
                            const bool gather_ok = (sp_quarter_active && !pf_pp_ab_split_)
                                ? cluster_->hypercube_reducescatter_disjoint_bf16(
                                      layer_base,
                                      4u * static_cast<size_t>(m_sp_stride) * ds41::runtime::kEngramFlatDim)
                                : cluster_->hypercube_gather_disjoint_bf16(layer_base, full_elems);
                            if (!gather_ok) {
                                return ds41::runtime::EngramFetchStatus::ERROR;
                            }
                        }
                        if (prof) {
                            const double roce_ms = StepProfileStats::ms_since(tr);
                            prof->engram_roce_ms += roce_ms;
                            if (li == 0) prof->engram_l1_roce_ms += roce_ms;
                            else         prof->engram_l14_roce_ms += roce_ms;
                            prof->engram_deq_ms += static_cast<double>(rx_deq_ns) * 1e-6;
                        }
                    }
                    pf_layer_[li].gathered = true;
                    pf_layer_[li].consumed = true;
                }
            }

            // Pass 11A / 14B / 15M / 18B: 1-shot contiguous async H2D of ONLY needed rows!
            const bool layer_sparse = pf_layer_[li].sparse_a2a;
            const bool layer_raw_gpu = pf_layer_[li].raw_gpu_dequant;
            const __nv_bfloat16* layer_base = pf_fused_decode_
                ? (pf_fused_buf_.data() + static_cast<size_t>(li) * full_elems)
                : pf_buf_[li].data();
            int eff_sp_row_off = sp_row_off;
            int eff_sp_rows    = sp_rows;
            size_t sparse_buf_row_base = 0u;
            if (sp_quarter_active && pf_pp_ab_split_) {
                const int ma_sp = pf_pp_ma_ / 4;
                const int mb    = pf_M_ - pf_pp_ma_;
                const int mb_sp_stride = (mb + 3) / 4;
                const int mb_sp = std::max(0, std::min(mb_sp_stride, mb - rank_ * mb_sp_stride));
                if (m0 + mc <= pf_pp_ma_) {
                    eff_sp_row_off = rank_ * ma_sp;
                    eff_sp_rows    = ma_sp;
                    sparse_buf_row_base = 0u;
                } else if (m0 >= pf_pp_ma_) {
                    eff_sp_row_off = pf_pp_ma_ + rank_ * mb_sp_stride;
                    eff_sp_rows    = mb_sp;
                    sparse_buf_row_base = static_cast<size_t>(ma_sp);
                }
            }
            const ds41::runtime::SpEngramChunkPlan sp_plan =
                ds41::runtime::plan_sp_engram_chunk(m0, mc, sp_quarter_active, eff_sp_row_off, eff_sp_rows);
            if (!sp_plan.skip) {
                auto th = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (layer_sparse) {
                    if (sp_plan.project_full_chunk) {
                        const size_t full_chunk_bytes =
                            static_cast<size_t>(mc) * ds41::runtime::kEngramFlatDim * sizeof(__nv_bfloat16);
                        if (cudaMemsetAsync(d_engram_rows_bf16, 0, full_chunk_bytes, stream) != cudaSuccess) {
                            return ds41::runtime::EngramFetchStatus::ERROR;
                        }
                    }
                    const size_t local_q_row = sparse_buf_row_base + static_cast<size_t>(sp_plan.run_lo - eff_sp_row_off);
                    const size_t dst_row_off = static_cast<size_t>(sp_plan.local_off);
                    __nv_bfloat16* dst = d_engram_rows_bf16 + dst_row_off * ds41::runtime::kEngramFlatDim;
                    if (layer_raw_gpu) {
                        // Pass 18B: Transfer 264 B raw MXFP8+UE8M0 (1.94x less H2D!) + 0-ULP GPU dequant!
                        const size_t run_head_rows =
                            static_cast<size_t>(sp_plan.run_mc) * ds41::runtime::kEngramRowsPerLayer;
                        const size_t raw_bytes = run_head_rows * ds41::engram::kPhysicalRowBytes;
                        if (!ensure_device_raw_stage(raw_bytes)) {
                            return ds41::runtime::EngramFetchStatus::ERROR;
                        }
                        const uint8_t* src_raw =
                            pf_raw_buf_[li].data() +
                            local_q_row * ds41::runtime::kEngramRowsPerLayer * ds41::engram::kPhysicalRowBytes;
                        if (cudaMemcpyAsync(
                                d_engram_raw_stage_,
                                src_raw,
                                raw_bytes,
                                cudaMemcpyHostToDevice,
                                stream) != cudaSuccess) {
                            return ds41::runtime::EngramFetchStatus::ERROR;
                        }
                        if (!record_h2d_event_safe(
                                pf_h2d_ev_[li], pf_h2d_ev_recorded_[li], pf_h2d_stream_[li], stream, "pf_h2d_raw")) {
                            return ds41::runtime::EngramFetchStatus::ERROR;
                        }
                        if (run_head_rows > 0u) {
                            rt_engram_dequant_264b_to_bf16_kernel<<<
                                static_cast<unsigned int>(run_head_rows), 256, 0, stream>>>(
                                d_engram_raw_stage_, dst, run_head_rows);
                            if (cudaGetLastError() != cudaSuccess) {
                                return ds41::runtime::EngramFetchStatus::ERROR;
                            }
                        }
                    } else {
                        const size_t copy_elems = static_cast<size_t>(sp_plan.run_mc) * ds41::runtime::kEngramFlatDim;
                        const __nv_bfloat16* src = layer_base + local_q_row * ds41::runtime::kEngramFlatDim;
                        if (cudaMemcpyAsync(
                                dst,
                                src,
                                copy_elems * sizeof(__nv_bfloat16),
                                cudaMemcpyHostToDevice,
                                stream) != cudaSuccess) {
                            return ds41::runtime::EngramFetchStatus::ERROR;
                        }
                        if (!record_h2d_event_safe(
                                pf_h2d_ev_[li], pf_h2d_ev_recorded_[li], pf_h2d_stream_[li], stream, "pf_h2d")) {
                            return ds41::runtime::EngramFetchStatus::ERROR;
                        }
                    }
                } else if (layer_raw_gpu) {
                    // Pass 25A: Compact 264 B raw MXFP8+UE8M0 decode H2D (1.94x smaller!) + 0-ULP GPU dequant!
                    const size_t row_off = static_cast<size_t>(sp_plan.proj_row_off);
                    const size_t run_head_rows =
                        static_cast<size_t>(sp_plan.proj_m) * ds41::runtime::kEngramRowsPerLayer;
                    const size_t raw_bytes = run_head_rows * ds41::engram::kPhysicalRowBytes;
                    if (!ensure_device_raw_stage(raw_bytes)) {
                        return ds41::runtime::EngramFetchStatus::ERROR;
                    }
                    const uint8_t* raw_base = ds41::engram_ingraph::select_legacy_raw_base(
                        pf_layer_[li].gathered_ingraph_seq,
                        ingraph_raw_h_[li],
                        pf_raw_buf_[li].data());
                    const uint8_t* src_raw =
                        raw_base +
                        (static_cast<size_t>(m0) + row_off) * ds41::runtime::kEngramRowsPerLayer *
                            ds41::engram::kPhysicalRowBytes;
                    __nv_bfloat16* dst = d_engram_rows_bf16 + row_off * ds41::runtime::kEngramFlatDim;
                    if (cudaMemcpyAsync(
                            d_engram_raw_stage_,
                            src_raw,
                            raw_bytes,
                            cudaMemcpyHostToDevice,
                            stream) != cudaSuccess) {
                        return ds41::runtime::EngramFetchStatus::ERROR;
                    }
                    if (!record_h2d_event_safe(
                            pf_h2d_ev_[li], pf_h2d_ev_recorded_[li], pf_h2d_stream_[li], stream, "pf_h2d_dec_raw")) {
                        return ds41::runtime::EngramFetchStatus::ERROR;
                    }
                    if (run_head_rows > 0u) {
                        rt_engram_dequant_264b_to_bf16_kernel<<<
                            static_cast<unsigned int>(run_head_rows), 256, 0, stream>>>(
                            d_engram_raw_stage_, dst, run_head_rows);
                        if (cudaGetLastError() != cudaSuccess) {
                            return ds41::runtime::EngramFetchStatus::ERROR;
                        }
                    }
                } else {
                    const size_t row_off = static_cast<size_t>(sp_plan.proj_row_off);
                    const size_t copy_elems = static_cast<size_t>(sp_plan.proj_m) * ds41::runtime::kEngramFlatDim;
                    const __nv_bfloat16* src = layer_base + (static_cast<size_t>(m0) + row_off) * ds41::runtime::kEngramFlatDim;
                    __nv_bfloat16* dst = d_engram_rows_bf16 + row_off * ds41::runtime::kEngramFlatDim;
                    if (cudaMemcpyAsync(
                            dst,
                            src,
                            copy_elems * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice,
                            stream) != cudaSuccess) {
                        return ds41::runtime::EngramFetchStatus::ERROR;
                    }
                    if (!record_h2d_event_safe(
                            pf_h2d_ev_[li], pf_h2d_ev_recorded_[li], pf_h2d_stream_[li], stream, "pf_h2d")) {
                        return ds41::runtime::EngramFetchStatus::ERROR;
                    }
                }
                if (prof) {
                    prof->engram_h2d_ms += StepProfileStats::ms_since(th);
                }
            }
            pf_layer_[li].next_m0 = m0 + mc;

            // Pass 18B: Multi-Chunk Engram Lookahead Prefetch (32K-128K)!
            // Once Chunk `c` finishes Layer 14 H2D (`li == 1 && next_m0 == pf_M_`), kick off Chunk `c+1`'s
            // L1 & L14 NVMe prefetch asynchronously while GPU executes L15..L39 (~250-500 ms)!
            if (li == 1 && pf_layer_[1].next_m0 == pf_M_ && la_armed_ && !la_launched_ && la_M_ > 0) {
                launch_armed_lookahead_now();
            }
            return ds41::runtime::EngramFetchStatus::READY;
        }

        // Synchronous fallback path (e.g. direct call without start_prefetch_for_batch)
        wait_prefetch_idle();
        if (!wait_h2d_event_safe(sync_h2d_ev_, sync_h2d_ev_recorded_, sync_h2d_stream_, "sync_buf_reuse")) {
            return ds41::runtime::EngramFetchStatus::ERROR;
        }

        auto tn = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::vector<int64_t> toks4;
        snapshot_toks4(h_slot_ids, h_token_ids, h_positions, mc, toks4);
        uint64_t hits = 0u, misses = 0u;
        if (!prepare_local_rows_from_toks4(li, toks4.data(), mc, h_bf16_rows_, sync_scratch_, pool_for(li), hits, misses)) {
            if (ls.is_packed4k && world_size_ > 1 && cluster_) cluster_->mark_poisoned();
            return ds41::runtime::EngramFetchStatus::ERROR;
        }
        if (prof) {
            const double nvme_ms = StepProfileStats::ms_since(tn);
            prof->engram_nvme_ms += nvme_ms;
            if (li == 0) prof->engram_l1_nvme_ms += nvme_ms;
            else         prof->engram_l14_nvme_ms += nvme_ms;
            prof->engram_draft_hits[li] += sync_scratch_.draft_hits;
            prof->engram_lock_ms += sync_scratch_.last_lock_ms;
            prof->engram_deq_ms += sync_scratch_.last_deq_ms;
            prof->engram_cache_hits += hits;
            prof->engram_cache_misses += misses;
        }

        const size_t total_elems = static_cast<size_t>(mc) * ds41::runtime::kEngramFlatDim;
        if (ls.is_packed4k && world_size_ > 1 && cluster_ && cluster_->is_active()) {
            auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (!cluster_->hypercube_gather_disjoint_bf16(h_bf16_rows_.data(), total_elems)) {
                return ds41::runtime::EngramFetchStatus::ERROR;
            }
            if (prof) {
                const double roce_ms = StepProfileStats::ms_since(tr);
                prof->engram_roce_ms += roce_ms;
                if (li == 0) prof->engram_l1_roce_ms += roce_ms;
                else         prof->engram_l14_roce_ms += roce_ms;
            }
        }

        auto th = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (cudaMemcpyAsync(
                d_engram_rows_bf16,
                h_bf16_rows_.data(),
                total_elems * sizeof(__nv_bfloat16),
                cudaMemcpyHostToDevice,
                stream) != cudaSuccess) {
            return ds41::runtime::EngramFetchStatus::ERROR;
        }
        if (!record_h2d_event_safe(sync_h2d_ev_, sync_h2d_ev_recorded_, sync_h2d_stream_, stream, "sync_h2d")) {
            return ds41::runtime::EngramFetchStatus::ERROR;
        }
        if (prof) {
            prof->engram_h2d_ms += StepProfileStats::ms_since(th);
        }
        return ds41::runtime::EngramFetchStatus::READY;
    }

    // Pass 13 audit P1-8: Fail-closed H2D lifetime fencing helpers.
    // Never clear `recorded` on sync failure and never mark `recorded=true` on failed event record
    // without synchronous stream fallback proof!
    bool wait_h2d_event_safe(
        cudaEvent_t ev,
        bool& recorded,
        cudaStream_t& last_stream,
        const char* tag
    ) noexcept {
        if (!recorded) return true;
        cudaError_t err = cudaErrorInvalidValue;
        if (ev != nullptr) {
            err = cudaEventSynchronize(ev);
        }
        if (err != cudaSuccess && last_stream != nullptr) {
            const cudaError_t serr = cudaStreamSynchronize(last_stream);
            if (serr == cudaSuccess) {
                err = cudaSuccess;
            }
        }
        if (err != cudaSuccess) {
            std::fprintf(stderr,
                "[ds41_engine] rank=%d FATAL: Engram H2D wait failed (%s): %s\n",
                rank_, tag, cudaGetErrorString(err));
            // Audit #4 P1: Do NOT call cluster_->mark_poisoned() from prefetch worker threads;
            // caller on the engine owner thread checks `layer_ok == false` and poisons once safely.
            return false;
        }
        recorded = false;
        last_stream = nullptr;
        return true;
    }

    bool record_h2d_event_safe(
        cudaEvent_t ev,
        bool& recorded,
        cudaStream_t& last_stream,
        cudaStream_t stream,
        const char* tag
    ) noexcept {
        if (ev != nullptr) {
            const cudaError_t err = cudaEventRecord(ev, stream);
            if (err == cudaSuccess) {
                recorded = true;
                last_stream = stream;
                return true;
            }
            std::fprintf(stderr,
                "[ds41_engine] rank=%d WARNING: Engram cudaEventRecord failed (%s): %s; falling back to cudaStreamSynchronize\n",
                rank_, tag, cudaGetErrorString(err));
        }
        const cudaError_t serr = cudaStreamSynchronize(stream);
        if (serr != cudaSuccess) {
            recorded = true;
            last_stream = stream;
            std::fprintf(stderr,
                "[ds41_engine] rank=%d FATAL: Engram H2D fallback cudaStreamSynchronize failed (%s): %s\n",
                rank_, tag, cudaGetErrorString(serr));
            if (world_size_ > 1 && cluster_) cluster_->mark_poisoned();
            return false;
        }
        recorded = false;
        last_stream = nullptr;
        return true;
    }

    // Pass 18B: Launches armed next-chunk Engram lookahead prefetch immediately after L14 H2D!
    // Uses exact pre-built `la_toks4_` (safe against concurrent slot_history_ untouched until next chunk)
    // and relies on `wait_h2d_event_safe(pf_h2d_ev_[li])` inside `prefetch_thread_loop` before reusing
    // `pf_buf_[li]` / `pf_raw_buf_[li]`.
    void launch_armed_lookahead_now() noexcept {
        if (!la_armed_ || la_launched_ || la_M_ <= 0 || !pf_thread_started_) return;
        wait_prefetch_idle();
        batch_slots_ = la_slots_;
        batch_tokens_ = la_tokens_;
        batch_positions_ = la_positions_;
        batch_toks4_ = la_toks4_;
        batch_has_tokens_ = true;
        const bool la_any_sparse =
            is_sp_sparse_a2a_eligible(0, la_M_, false) || is_sp_sparse_a2a_eligible(1, la_M_, false);
        const bool la_decode_compact =
            decode_compact_roce_enabled_ &&
            gpu_dequant_enabled_ &&
            !la_any_sparse &&
            ds41::engram_dpf::can_use_compact_roce_m(la_M_, sp_min_m_) &&
            (world_size_ == 4) &&
            (cluster_ != nullptr) &&
            cluster_->can_compact_engram_roce(la_M_) &&
            (!layers_[0].active || layers_[0].is_packed4k) &&
            (!layers_[1].active || layers_[1].is_packed4k) &&
            (layers_[0].active || layers_[1].active);
        const bool la_async_prefill_capable =
            async_roce_prefill_enabled_ &&
            la_any_sparse &&
            (la_M_ > 96) &&
            (cluster_ != nullptr) &&
            cluster_->can_async_prefill_engram_roce();
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_mode_ = PfJobMode::Batch;
            pf_M_ = la_M_;
            pf_pp_ab_split_ = la_pp_ab_;
            pf_pp_ma_ = la_pp_ma_;
            pf_fused_decode_ = false;
            pf_fused_alloc_ok_ = false;
            pf_async_roce_ = false;
            pf_decode_compact_ = la_decode_compact;
            pf_async_prefill_capable_ = la_async_prefill_capable;
            pf_ingraph_seq_ = 0ULL;
            pf_lookahead_job_ = true;
            pf_prefill_roce_mode_ = la_async_prefill_capable ? 0 : -1;
            pf_prefill_roce_layer_ = {{false, false}};
            pf_l1_nvme_submitted_ = false;
            pf_l1_nvme_done_ = false;
            pf_l1_roce_done_ = false;
            for (int li = 0; li < 2; ++li) {
                pf_layer_[li] = PrefetchLayerState{};
                pf_layer_active_[li] = true;
            }
            pf_cancel_.store(false, std::memory_order_release);
            ++pf_job_gen_;
        }
        la_launched_ = true;
        pf_cv_.notify_all();
    }

    int rank_ = 0;
    int world_size_ = 1;
    bool any_active_ = false;
    bool vision_enabled_ = false;
    bool cache_enabled_ = false;
    bool prefetch_enabled_ = true;
    bool draft_pf_enabled_ = ds41::engram_dpf::engram_draft_prefetch_enabled_from_env();
    bool draft_pf_l14_c1_ = ds41::engram_dpf::engram_draft_prefetch_l14_enabled_from_env(1);
    bool draft_pf_l14_multi_ = ds41::engram_dpf::engram_draft_prefetch_l14_enabled_from_env(2);
    // A speculative batch of up to 2*K siblings can hold the same
    // worker needed for verify. Demand fetch still covers chosen forks.
    bool draft_pf_forks_ = ds41::engram_dpf::draft_forks_enabled(
        std::getenv("DS41_ENGRAM_DRAFT_PREFETCH_FORKS"));
    bool c1_p43d_ = ds41::c1::default_on(std::getenv("DS41_C1_P43D"));
    bool async_roce_enabled_ = ds41::engram_dpf::engram_async_roce_enabled_from_env();
    bool decode_compact_roce_enabled_ = ds41::engram_dpf::engram_decode_compact_roce_enabled_from_env();
    bool pf_pin_enabled_ = ds41::engram_dpf::engram_pf_pin_enabled_from_env();
    bool async_roce_prefill_enabled_ = ds41::engram::engram_async_roce_prefill_enabled_from_env();
    int  prio_l1_mode_ = ds41::engram::engram_prio_l1_mode_from_env();
    bool prio_l1_enabled_ = parse_prio_l1_enabled();
    bool sparse_a2a_enabled_ = parse_sparse_a2a_enabled();
    bool gpu_dequant_enabled_ = ds41::engram::engram_gpu_dequant_enabled_from_env();
    bool lookahead_enabled_ = ds41::engram::engram_lookahead_enabled_from_env();
    bool ingraph_wait_enabled_ = ds41::engram_ingraph::enabled_from_env();
    bool ingraph_slots_ready_ = false;
    bool ingraph_quarantined_ = false;
    uint64_t ingraph_seq_ = 0ULL;
    uint64_t pf_ingraph_seq_ = 0ULL;
    std::array<ds41::engram_ingraph::EngramMappedSlotCtrl*, 2> ingraph_ctrl_h_{{nullptr, nullptr}};
    std::array<ds41::engram_ingraph::EngramMappedSlotCtrl*, 2> ingraph_ctrl_d_{{nullptr, nullptr}};
    std::array<uint8_t*, 2> ingraph_raw_h_{{nullptr, nullptr}};
    std::array<uint8_t*, 2> ingraph_raw_d_{{nullptr, nullptr}};
    std::array<ds41::engram_ingraph::EngramWaitTelemetry*, 2> ingraph_telem_h_{{nullptr, nullptr}};
    std::array<ds41::engram_ingraph::EngramWaitTelemetry*, 2> ingraph_telem_d_{{nullptr, nullptr}};
    bool par_cache_enabled_ = ds41::engram::engram_par_cache_enabled_from_env();
    bool direct_dst_enabled_ = ds41::engram::engram_direct_dst_enabled_from_env();
    int  sp_min_m_ = parse_sp_min_m();
    bool coalesce_enabled_ = ds41::engram::engram_coalesce_enabled_from_env();
    uint32_t coalesce_gap_pages_ = ds41::engram::engram_coalesce_gap_pages_from_env();
    ClusterMesh* cluster_ = nullptr;
    const std::vector<std::vector<int32_t>>* slot_history_ = nullptr;
    StepProfileStats* prof_ = nullptr;
    std::atomic<bool> prof_active_{false};

    std::array<LayerStore, 2> layers_{};
    ds41::engram::EngramApstKeepalive apst_keepalive_;
    ds41::engram::EngramHotCache hot_cache_;
    HostWorkerPool engram_pool_l1_{8};
    HostWorkerPool engram_pool_l14_{8};

    ds41::engram::ExactHash hash_;
    uint64_t primes_[2][ds41::runtime::kEngramRowsPerLayer]{};
    uint64_t offsets_[2][ds41::runtime::kEngramRowsPerLayer]{};
    uint64_t multipliers_[2][ds41::kEngramMaxNgram]{};
    uint16_t dequant_lut_[256][256]{};

    // Per-layer reused scratch buffers (zero contention between parallel L1 & L14 prefetch threads!)
    std::array<LayerScratch, 2> pf_scratch_{};
    LayerScratch draft_pf_scratch_{};
    LayerScratch draft_pf_scratch_l14_{};
    LayerScratch sync_scratch_{};
    ds41::engram_dpf::StepPrefetchCache step_pf_cache_;
    ds41::engram_dpf::StepPrefetchCache step_pf_cache_l14_;

    // Pinned host buffers & H2D completion events
    PinnedHostBuf<__nv_bfloat16> h_bf16_rows_;
    cudaEvent_t sync_h2d_ev_ = nullptr;
    bool sync_h2d_ev_recorded_ = false;
    cudaStream_t sync_h2d_stream_ = nullptr;

    std::array<PinnedHostBuf<__nv_bfloat16>, 2> pf_buf_{};
    std::array<PinnedHostBuf<uint8_t>, 2> pf_raw_buf_{};
    uint8_t* d_engram_raw_stage_ = nullptr;
    size_t d_engram_raw_stage_cap_ = 0u;
    PinnedHostBuf<__nv_bfloat16> pf_fused_buf_;
    std::array<cudaEvent_t, 2> pf_h2d_ev_{};
    std::array<bool, 2> pf_h2d_ev_recorded_{};
    std::array<cudaStream_t, 2> pf_h2d_stream_{};

    // Async parallel background prefetch worker state (2 dedicated threads: L1 & L14!)
    std::vector<int32_t> batch_slots_;
    std::vector<int32_t> batch_tokens_;
    std::vector<int32_t> batch_positions_;
    std::vector<int64_t> batch_toks4_;
    bool batch_has_tokens_ = false;

    // Pass 18B: Next-chunk lookahead prefetch buffer (armed before Chunk c, fired after L14 H2D!)
    bool la_armed_ = false;
    bool la_launched_ = false;
    int  la_M_ = 0;
    bool la_pp_ab_ = false;
    int  la_pp_ma_ = 0;
    std::vector<int32_t> la_slots_;
    std::vector<int32_t> la_tokens_;
    std::vector<int32_t> la_positions_;
    std::vector<int64_t> la_toks4_;

    std::mutex pf_mu_;
    std::condition_variable pf_cv_;
    std::array<std::thread, 2> pf_threads_{};
    bool pf_thread_started_ = false;
    bool pf_stopping_ = false;
    std::array<bool, 2> pf_layer_active_{{false, false}};
    bool pf_l1_nvme_submitted_ = false;
    bool pf_l1_nvme_done_ = false;
    bool pf_l1_roce_done_ = false;
    bool pf_async_roce_ = false;
    bool pf_decode_compact_ = false;
    bool pf_async_prefill_capable_ = false;
    bool pf_lookahead_job_ = false;
    int  pf_prefill_roce_mode_ = -1; // 0 = pending arm, +1 = armed bg sparse A2A, -1 = main-thread sync
    std::array<bool, 2> pf_prefill_roce_layer_{{false, false}};
    bool pf_fused_decode_ = false;
    bool pf_fused_alloc_ok_ = false;
    std::atomic<bool> pf_cancel_{false};
    uint64_t pf_job_gen_ = 0u;
    int pf_M_ = 0;
    bool pf_pp_ab_split_ = false;
    int pf_pp_ma_ = 0;
    enum class PfJobMode { Batch = 0, DraftIncremental = 1 };
    PfJobMode pf_mode_ = PfJobMode::Batch;
    std::atomic<bool> draft_pf_stop_{false};
    std::atomic<int> draft_pf_l1_done_phase_{-1};
    int draft_pf_B_ = 0;
    int draft_pf_K_ = 0;
    std::array<int32_t, ds41::engram_dpf::kMaxDraftBatch> draft_pf_in_toks_{};
    std::array<std::array<int64_t, 3>, ds41::engram_dpf::kMaxDraftBatch> draft_pf_hist3_{};
    const ds41::engram_dpf::DsparkStreamMailbox* draft_pf_mb_ = nullptr;
    ds41::c1_pipe::DraftStream draft_pf_stream_{};
    std::array<PrefetchLayerState, 2> pf_layer_{};

    // DS41_PREFILL_SLICE: batch set aside by park_batch(). The buffers are swapped, never copied.
    struct ParkedBatch {
        bool held = false;
        bool unarmed = false;
        std::vector<int32_t> slots, tokens, positions;
        std::vector<int64_t> toks4;
        bool has_tokens = false;
        bool la_armed = false, la_launched = false, la_pp_ab = false;
        int  la_M = 0, la_pp_ma = 0;
        std::vector<int32_t> la_slots, la_tokens, la_positions;
        std::vector<int64_t> la_toks4;
        std::array<LayerScratch, 2> scratch{};
        std::array<PinnedHostBuf<__nv_bfloat16>, 2> buf{};
        std::array<PinnedHostBuf<uint8_t>, 2> raw_buf{};
        std::array<PrefetchLayerState, 2> layer{};
        int  M = 0, pp_ma = 0, roce_mode = -1;
        bool pp_ab = false, fused = false, fused_ok = false, async_roce = false;
        bool compact = false, async_prefill = false, lookahead_job = false, l1_nvme = false, l1_roce = false;
        uint64_t ingraph_seq = 0ULL;
        std::array<bool, 2> roce_layer{{false, false}};
    } parked_;
    std::array<bool, 2> pf_rows_ready_{{false, false}};

    // Exchanges the live batch with the parked one. Workers are idle.
    void swap_parked() noexcept {
        auto& p = parked_;
        std::swap(batch_slots_, p.slots);
        std::swap(batch_tokens_, p.tokens);
        std::swap(batch_positions_, p.positions);
        std::swap(batch_toks4_, p.toks4);
        std::swap(batch_has_tokens_, p.has_tokens);
        std::swap(la_armed_, p.la_armed);
        std::swap(la_launched_, p.la_launched);
        std::swap(la_pp_ab_, p.la_pp_ab);
        std::swap(la_M_, p.la_M);
        std::swap(la_pp_ma_, p.la_pp_ma);
        std::swap(la_slots_, p.la_slots);
        std::swap(la_tokens_, p.la_tokens);
        std::swap(la_positions_, p.la_positions);
        std::swap(la_toks4_, p.la_toks4);
        for (int li = 0; li < 2; ++li) {
            std::swap(pf_scratch_[li], p.scratch[li]);
            pf_buf_[li].swap(p.buf[li]);
            pf_raw_buf_[li].swap(p.raw_buf[li]);
        }
        std::swap(pf_layer_, p.layer);
        std::swap(pf_M_, p.M);
        std::swap(pf_pp_ma_, p.pp_ma);
        std::swap(pf_prefill_roce_mode_, p.roce_mode);
        std::swap(pf_pp_ab_split_, p.pp_ab);
        std::swap(pf_fused_decode_, p.fused);
        std::swap(pf_fused_alloc_ok_, p.fused_ok);
        std::swap(pf_async_roce_, p.async_roce);
        std::swap(pf_decode_compact_, p.compact);
        std::swap(pf_async_prefill_capable_, p.async_prefill);
        std::swap(pf_ingraph_seq_, p.ingraph_seq);
        std::swap(pf_lookahead_job_, p.lookahead_job);
        std::swap(pf_l1_nvme_done_, p.l1_nvme);
        std::swap(pf_l1_roce_done_, p.l1_roce);
        std::swap(pf_prefill_roce_layer_, p.roce_layer);
    }
};

