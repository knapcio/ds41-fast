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
// the same bits as the CPU's `dequant_lut_` for the 255 finite scales. For scale 255, a NaN by definition, the CPU
// gives 0 and this gives a NaN. The released tables hold no such scale, only 116 to 123).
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

    // The SP threshold of Ds41Tp4Runtime::forward_tokens, so the store never sends quarters (SP Sparse
    // A2A) of a chunk that the runtime runs replicated.
    static int parse_sp_min_m(int world) noexcept {
        const char* bi = std::getenv("DS41_BATCH_INVARIANT_EXACT");
        const int binv = (!bi || !*bi) ? 1 : std::atoi(bi);
        return ds41::prefix_resume::sp_min_rows_from_env(binv > 0, world);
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
        tp_policy_ = ds41::tp::tp_feature_policy(world_size);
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
        sp_min_m_ = parse_sp_min_m(world_size);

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
        std::string l1_shard_path; // packed shard only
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
                    if (i == 0) {
                        ls.read_rings.open(cand_path, ropts, ds41::engram::read_rings_from_env(), world_size);
                        l1_shard_path = cand_path;
                    } else {
                        l14_idle_readers_ = tp_policy_.uses_rdma ? 0 : ds41::engram::idle_readers_from_env();
                        if (l14_idle_readers_ > 1) ls.read_rings.open(cand_path, ropts, l14_idle_readers_, world_size);
                    }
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
                                // A rank sees only its own map. With another one, a row could have two owners or none.
                                if (world_size > 1 && !ds41::engram::balanced_owner_map_is_mod(v2_hdr)) {
                                    std::fprintf(stderr,
                                        "[ds41_engine] rank=%d FATAL: balanced Engram table %s does not give head h to rank h %% %d. Make the tables of "
                                        "all ranks again: python3 pack/export_aux_tables_1214.py --model-dir <model> --world-size %d --out-dir <pack> "
                                        "--split-engram, then python3 scripts/rebalance_engram_shards.py --input-dir <pack> --in-place --world-size %d "
                                        "--verify\n",
                                        rank, cand_path.c_str(), world_size, world_size, world_size);
                                    return false;
                                }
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
                            "[ds41_engine] rank=%d attached Engram L%d balanced-v2 '%s' (local=%llu/%llu rows, %s heads, uring=%d, odirect=%d, slab=16MiB, qd=512)\n",
                            rank, lid, cand_path.c_str(),
                            static_cast<unsigned long long>(v2_hdr.local_rows),
                            static_cast<unsigned long long>(v2_hdr.total_rows),
                            world_size == 3 ? "8 of 24" : (world_size == 2 ? "4+4+4" : "2+2+2"),
                            ls.reader->using_io_uring() ? 1 : 0,
                            ls.reader->is_o_direct() ? 1 : 0);
                        continue;
                    }

                    if (rdr->file_size() >= ds41::engram::kPageBytes) {
                        uint64_t tot = default_rows[i];
                        uint64_t part = (tot + static_cast<uint64_t>(world_size) - 1u) / static_cast<uint64_t>(world_size);
                        uint64_t start_r = std::min(static_cast<uint64_t>(rank) * part, tot);
                        uint64_t end_r = std::min(static_cast<uint64_t>(rank + 1) * part, tot);
                        // The file has no header. Only its size tells a part of two from a part of four, and the wrong one
                        // has other rows at the same offsets. Every release has written this size, the last page padded.
                        const uint64_t want_bytes = (end_r - start_r + ds41::engram::kRowsPerPackedPage - 1u) /
                            ds41::engram::kRowsPerPackedPage * ds41::engram::kPageBytes;
                        if (rdr->file_size() != want_bytes) {
                            std::fprintf(stderr,
                                "[ds41_engine] rank=%d FATAL: Engram table %s has %llu bytes, rank %d of %d nodes needs %llu. It was made for another "
                                "number of nodes or is incomplete. Make it again: python3 pack/export_aux_tables_1214.py --model-dir <model> "
                                "--world-size %d --out-dir <pack> --split-engram\n",
                                rank, cand_path.c_str(), static_cast<unsigned long long>(rdr->file_size()), rank, world_size,
                                static_cast<unsigned long long>(want_bytes), world_size);
                            return false;
                        }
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
                pf_h2d_ev_recorded_[i] = H2dFenceState::NONE;
                pf_h2d_stream_[i] = nullptr;
            }
            if (p32k_double_buf_enabled_) {
                for (int i = 0; i < 2; ++i) {
                    const cudaError_t ev_err = cudaEventCreateWithFlags(&pf_c1_h2d_ev_[i], cudaEventDisableTiming);
                    if (ev_err != cudaSuccess) {
                        pf_c1_h2d_ev_[i] = nullptr;
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%d FATAL: Engram cudaEventCreateWithFlags(pf_c1_h2d_ev_[%d]) failed: %s\n",
                            rank, i, cudaGetErrorString(ev_err));
                        close();
                        return false;
                    }
                    pf_c1_h2d_ev_recorded_[i] = H2dFenceState::NONE;
                    pf_c1_h2d_stream_[i] = nullptr;
                }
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
                sync_h2d_ev_recorded_ = H2dFenceState::NONE;
                sync_h2d_stream_ = nullptr;
            }

            // Start persistent background prefetch thread (overlaps L1 with L0, L14 with L2..L13)
            if (prefetch_enabled_) {
                open_draft_lanes(l1_shard_path);
                start_prefetch_thread();
            }

            // Start bg-APST = 7 ms keepalive thread to hold GB10 NVMe in PS0!
            // On TP=2, enable active-inference-only mode (Credit: MiaAI-Lab 0057) so the SSD
            // sleeps cleanly when idle and wakes on first inference step.
            const bool rotate = ds41::explicit_opt_in("DS41_ENGRAM_KEEPALIVE_ROTATE");
            const bool active_only_apst = ds41::tp::uses_nvme_offload(world_size) || ds41::explicit_opt_in("DS41_ENGRAM_APST_ACTIVE_ONLY");
            (void)apst_keepalive_.start(first_opened_path, ds41::engram::kDefaultApstIntervalMs, true, -1,
                                        rotate, stall_log_, active_only_apst);
            if (stall_log_) {
                layers_[0].reader->set_slowest_batch_sink(stall_.read_sink());
                layers_[0].read_rings.set_slowest_batch_sink(stall_.read_sink());
            }
            if (rotate || stall_log_) {
                std::fprintf(stderr, "[ds41_engram] rank=%d keepalive running=%d rotate=%d stall_log=%d\n",
                             rank, apst_keepalive_.is_running() ? 1 : 0, rotate ? 1 : 0, stall_log_ ? 1 : 0);
            }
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
        size_t resident_kv_mib = 0u,
        size_t min_hard_floor_mib = 0u,
        size_t hard_cap_mib = std::numeric_limits<size_t>::max(),
        bool vmm_enforce_floor = false,
        uint64_t vmm_hard_floor_mib = 0ULL
    ) {
        if (!any_active_) return false;
        wait_prefetch_idle();

        const size_t eff_safety_floor =
            std::max<size_t>(safety_floor_mib, ds41::engram_pw::kMinSafetyFloorMiB);
        size_t mem_avail_mib = 0u;
        const bool has_mem_avail = read_proc_memavailable_mib(mem_avail_mib);
        const auto cache_auto_res = ds41::engram_pw::resolve_engram_cache_mib_from_env(
            mem_avail_mib, has_mem_avail, kv_budget_mib, eff_safety_floor, min_hard_floor_mib);
        size_t eff_cap = hard_cap_mib;
        if (vmm_enforce_floor) {
            const size_t fresh_cap = ds41::kv_vmm::compute_vmm_engram_hard_cap_mib(
                mem_avail_mib, has_mem_avail, vmm_hard_floor_mib, kv_budget_mib);
            eff_cap = std::min(eff_cap, fresh_cap);
        }
        size_t cache_mb = std::min(cache_auto_res.cache_mib, eff_cap);
        const bool clamped_by_vmm = (cache_mb < cache_auto_res.cache_mib);
        bool use_rc4 = ds41::engram::engram_rowcache_4way_enabled_from_env(world_size_);
        if (use_rc4 && ds41::tp::uses_nvme_offload(world_size_)) {
            const size_t rc4_mb = ds41::engram_pw::rowcache_4way_mib(cache_mb, cache_auto_res.used_auto_mode);
            use_rc4 = rc4_mb > 0u;
            if (use_rc4) cache_mb = rc4_mb;
        }
        const size_t total_sub = cache_mb + kv_budget_mib;
        const size_t post_free_mib = (cache_mb < cache_auto_res.cache_mib)
            ? ((has_mem_avail && mem_avail_mib > total_sub) ? (mem_avail_mib - total_sub) : 0u)
            : cache_auto_res.post_alloc_free_mib;
        std::fprintf(stderr,
            "[ds41_engram] rank=%d cache_mib=%zu (mode=%s, avail=%zu MiB, kv_est=%zu MiB, kv_pending=%zu MiB, safety_floor=%zu MiB, post_free=%zu MiB, hard_clamped=%d)\n",
            rank_, cache_mb, cache_auto_res.used_auto_mode ? "auto" : "explicit",
            mem_avail_mib, resident_kv_mib + kv_budget_mib, kv_budget_mib, eff_safety_floor,
            post_free_mib,
            (cache_auto_res.clamped_by_hard_floor || clamped_by_vmm) ? 1 : 0);

        cache_enabled_ = false;
        if (cache_mb > 0u) {
            ds41::engram::HotCacheConfig hcfg{};
            hcfg.entry_bytes = ds41::engram::kPhysicalRowBytes; // 264 B (256 FP8 + 8 UE8M0)
            hcfg.tier1_budget_bytes = 0u;
            hcfg.tier2_budget_bytes = cache_mb * 1024ull * 1024ull;
            hcfg.combined_budget_bytes = hcfg.tier2_budget_bytes;
            hcfg.verify_integrity = false; // Zero CRC overhead on hot DRAM lookups
            hcfg.admit_misses_to_tier2 = true;
            hcfg.use_rowcache_4way = use_rc4;
            hcfg.rowcache_cms_admission = true;
            cache_enabled_ = hot_cache_.init(hcfg);
        }

        std::fprintf(stderr,
            "[ds41_engine] rank=%d Engram L1 read rings=%d\n", rank_, layers_[0].read_rings.size());
        std::fprintf(stderr,
            "[ds41_engine] rank=%d Engram runtime ready (cache=%zuMiB[auto=%d,avail=%zuMiB,rc4=%d]/%zu rows, shards=%zu, bg_prefetch=%d, draft_pf=%d(l14_c1=%d,l14_multi=%d,forks=%d), prio_l1=%d, sparse_a2a=%d, compact_max_m=%d, gpu_deq=%d, lookahead=%d, v2=%d/%d, parallel_io=2, coalesce=%d(gap=%u))\n",
            rank_, cache_enabled_ ? (hot_cache_.tier2_memory_bytes() / (1024ull * 1024ull)) : 0u,
            cache_auto_res.used_auto_mode ? 1 : 0, mem_avail_mib,
            hot_cache_.using_rowcache_4way() ? 1 : 0,
            cache_enabled_ ? (hot_cache_.using_rowcache_4way() ? hot_cache_.rowcache_4way().capacity_rows() : hot_cache_.tier2().capacity()) : 0u,
            cache_enabled_ ? (hot_cache_.using_rowcache_4way() ? ds41::engram::EngramRowCache4Way::kNumStripes : hot_cache_.tier2().num_shards()) : 0u,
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
            (pf != 0u && decode_compact_roce_enabled_ && gpu_dequant_enabled_) ? 1u : 0u; // also with fusion, which ends at 96 rows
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
        h = ds41::engram_p32k_dbuf::fold_startup_digest(h, p32k_double_buf_enabled_, pf != 0u);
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
    // `world` has no default: three ranks cut the chunk at other rows than four.
    static int prefetch_split(int tokens, bool block_pp, int world) {
        const char* a2a = std::getenv("DS41_SP_WO_A2A");
        if (block_pp || tokens < parse_sp_min_m(world) || (a2a && *a2a && std::atoi(a2a) == 0)) return 0;
        auto cfg = ds41::pingpong::PingPongConfig::from_env();
        cfg.total_tokens = tokens;
        cfg.world_size = world;
        const auto plan = ds41::pingpong::select_pingpong_mode(cfg);
        return plan.selected_mode != ds41::pingpong::PingPongMode::kSingleBatch && plan.split.valid
            ? plan.split.a_tokens : 0;
    }

    ds41::engram_p32k_dbuf::StartupBufsInput startup_bufs_input(int li, int max_prefill_chunk) const noexcept {
        ds41::engram_p32k_dbuf::StartupBufsInput in{};
        in.max_prefill_chunk = max_prefill_chunk;
        in.world_size   = world_size_;
        in.padded_rows  = padded_rows(max_prefill_chunk);
        in.compact_rows = gpu_dequant_enabled_ && decode_compact_roce_enabled_ && layers_[li].is_packed4k
            ? static_cast<size_t>(std::min(max_prefill_chunk, ds41::engram_dpf::kCompactRoceMaxM)) : 0u;
        in.sparse       = is_sp_sparse_a2a_eligible(li, max_prefill_chunk, /*fused_decode=*/false);
        in.own_rows     = own_raw_rows(max_prefill_chunk);
        in.gpu_dequant  = gpu_dequant_enabled_;
        in.direct       = direct_dst_enabled_ && coalesce_enabled_;
        in.double_buf   = p32k_double_buf_enabled_;
        in.fit          = tp_policy_.nvme_offload && ds41::scratch_arena::env_scratch_fit();
        return in;
    }

    // Host memory below the buffers that auto_headroom_mib() was measured with, for the automatic slot budget.
    size_t startup_spare_bytes(int max_prefill_chunk) const noexcept {
        size_t bytes = 0u;
        for (int li = 0; li < 2; ++li) {
            if (layers_[li].active && layers_[li].reader) {
                bytes += ds41::engram_p32k_dbuf::startup_spare_bytes(startup_bufs_input(li, max_prefill_chunk));
            }
        }
        return bytes;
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

        for (int li = 0; li < 2; ++li) {
            if (!layers_[li].active || !layers_[li].reader) continue;
            const auto buf_in = startup_bufs_input(li, max_prefill_chunk);
            const auto bufs   = ds41::engram_p32k_dbuf::startup_bufs(buf_in);
            const bool sparse_elig = buf_in.sparse;
            if (bufs.raw > 0u) {
                const size_t raw_bytes = bufs.raw;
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
                // One rank decodes one block of rows at a time.
                (void)ensure_device_raw_stage(own_raw_rows(max_prefill_chunk)
                    ? std::min<size_t>(raw_bytes, ds41::scratch_arena::kEngramChunkCap * kRawTokenBytes)
                    : raw_bytes);
            }
            touch_pinned(pf_buf_[li], bufs.bf16 / sizeof(__nv_bfloat16), pool_for(li));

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
            touch_vec(sc.raw_rows, bufs.raw_rows);
            touch_vec(sc.miss_indices, est_k);
            if (cache_enabled_) sc.cache_lookups.reserve(est_k);
            if (sparse_elig) {
                const size_t est_share = est_k / static_cast<size_t>(world_size_) + 128u;
                const size_t est_per_peer = est_share * ds41::engram::kSparseA2aEntryBytes;
                for (int q = 0; q < world_size_; ++q) {
                    if (q != rank_) touch_vec(sc.sparse_tx[static_cast<size_t>(q)], est_per_peer);
                }
                touch_vec(sc.sparse_own_indices, est_share);
            }
            if (bufs.c1_raw_rows > 0u) {
                if (bufs.c1_raw > 0u) {
                    const size_t c1_raw_bytes = bufs.c1_raw;
                    if (pf_c1_raw_buf_[li].ensure(c1_raw_bytes)) {
                        uint8_t* ptr = pf_c1_raw_buf_[li].data();
                        if (c1_raw_bytes >= 262144u) {
                            pool_for(li).parallel_for(c1_raw_bytes, 65536u, [&](size_t s, size_t e) {
                                std::memset(ptr + s, 0, e - s);
                            });
                        } else {
                            std::memset(ptr, 0, c1_raw_bytes);
                        }
                        touched_bytes += c1_raw_bytes;
                    }
                } else {
                    touch_pinned(pf_c1_buf_[li], bufs.c1_bf16 / sizeof(__nv_bfloat16), pool_for(li));
                }
                auto& sc1 = pf_c1_scratch_[li];
                touch_vec(sc1.row_ids, total_req);
                touch_vec(sc1.owned_out_idx, est_k);
                touch_vec(sc1.owned_gids, est_k);
                touch_vec(sc1.raw_rows, bufs.c1_raw_rows);
                touch_vec(sc1.miss_indices, est_k);
                if (cache_enabled_) sc1.cache_lookups.reserve(est_k);
                const size_t est_share = est_k / static_cast<size_t>(world_size_) + 128u;
                const size_t est_per_peer = est_share * ds41::engram::kSparseA2aEntryBytes;
                for (int q = 0; q < world_size_; ++q) {
                    if (q != rank_) touch_vec(sc1.sparse_tx[static_cast<size_t>(q)], est_per_peer);
                }
                touch_vec(sc1.sparse_own_indices, est_share);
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

    bool close(bool preserve_gpu_bufs = false) {
        stop_prefetch_thread();
        close_series(preserve_gpu_bufs);
        draft_lanes_.reset();
        engram_pool_l1_.stop();
        engram_pool_l14_.stop();
        engram_rx_pool_.stop();
        apst_keepalive_.stop();
        bool sync_lost = preserve_gpu_bufs;
        for (int i = 0; i < 2; ++i) {
            if (!sync_lost &&
                !wait_h2d_event_safe(pf_h2d_ev_[i], pf_h2d_ev_recorded_[i], pf_h2d_stream_[i], "close_pf")) {
                sync_lost = true;
            }
            if (pf_h2d_ev_[i]) {
                if (!sync_lost) (void)cudaEventDestroy(pf_h2d_ev_[i]);
                pf_h2d_ev_[i] = nullptr;
            }
            if (!sync_lost) {
                pf_h2d_ev_recorded_[i] = H2dFenceState::NONE;
                pf_h2d_stream_[i] = nullptr;
                pf_buf_[i].free_buf();
                pf_raw_buf_[i].free_buf();
                parked_.buf[i].free_buf();
                parked_.raw_buf[i].free_buf();
            }
            if (!sync_lost &&
                !wait_h2d_event_safe(pf_c1_h2d_ev_[i], pf_c1_h2d_ev_recorded_[i], pf_c1_h2d_stream_[i], "close_pf_c1")) {
                sync_lost = true;
            }
            if (pf_c1_h2d_ev_[i]) {
                if (!sync_lost) (void)cudaEventDestroy(pf_c1_h2d_ev_[i]);
                pf_c1_h2d_ev_[i] = nullptr;
            }
            if (!sync_lost) {
                pf_c1_h2d_ev_recorded_[i] = H2dFenceState::NONE;
                pf_c1_h2d_stream_[i] = nullptr;
                pf_c1_buf_[i].free_buf();
                pf_c1_raw_buf_[i].free_buf();
            }
        }
        if (!sync_lost &&
            !wait_h2d_event_safe(sync_h2d_ev_, sync_h2d_ev_recorded_, sync_h2d_stream_, "close_sync")) {
            sync_lost = true;
        }
        if (sync_h2d_ev_) {
            if (!sync_lost) (void)cudaEventDestroy(sync_h2d_ev_);
            sync_h2d_ev_ = nullptr;
        }
        if (!sync_lost) {
            sync_h2d_ev_recorded_ = H2dFenceState::NONE;
            sync_h2d_stream_ = nullptr;
        }
        if (!sync_lost) {
            drop_parked_batch();
            if (d_engram_raw_stage_) {
                (void)cudaFree(d_engram_raw_stage_);
                d_engram_raw_stage_ = nullptr;
                d_engram_raw_stage_cap_ = 0u;
            }
            clear_lookahead_state();
            pf_fused_buf_.free_buf();
            h_bf16_rows_.free_buf();
        } else {
            d_engram_raw_stage_ = nullptr;
            d_engram_raw_stage_cap_ = 0u;
        }
        pf_fused_decode_ = false;
        pf_fused_alloc_ok_ = false;
        for (auto& ls : layers_) {
            if (ls.reader) {
                ls.reader->close();
                ls.reader.reset();
            }
            ls = LayerStore{};
        }
        cache_enabled_ = false;
        any_active_ = false;
        return !sync_lost;
    }

    bool any_active() const noexcept { return any_active_; }
    bool hot_cache_enabled() const noexcept { return cache_enabled_; }

    // Stage B W2 / Wave A1: Attach unified TP=2 NvmeArbiter & active-inference APST keepalive gating.
    // Supports both per-instance attachment (`attach_tp2_nvme_arbiter` / `attach_nvme_arbiter`)
    // and process-wide binding (`set_global_tp2_nvme_arbiter`) so TP=2 runtime can bind
    // `tp2_uring_.arbiter()` without affecting TP=3/TP=4 (where arbiter stays nullptr -> zero overhead).
    void attach_tp2_nvme_arbiter(ds41::tp2::NvmeArbiter* arbiter) noexcept {
        tp2_arbiter_ = arbiter;
    }

    void attach_nvme_arbiter(ds41::tp2::NvmeArbiter* arbiter) noexcept {
        attach_tp2_nvme_arbiter(arbiter);
    }

    static void set_global_tp2_nvme_arbiter(ds41::tp2::NvmeArbiter* arbiter) noexcept {
        global_tp2_nvme_arbiter_.store(arbiter, std::memory_order_release);
    }

    static ds41::tp2::NvmeArbiter* global_tp2_nvme_arbiter() noexcept {
        return global_tp2_nvme_arbiter_.load(std::memory_order_acquire);
    }

    ds41::tp2::NvmeArbiter* active_tp2_nvme_arbiter() const noexcept {
        return tp2_arbiter_ ? tp2_arbiter_ : global_tp2_nvme_arbiter_.load(std::memory_order_acquire);
    }

    // RAII P0_W13 backpressure guard for ExternalEngramStore NVMe reads when a TP=2
    // NvmeArbiter is attached. Zero-overhead no-op when `arb == nullptr` (TP=3/4).
    //   - `speculative == true`: non-fatal preemption (`acquired == false` -> caller skips
    //     background prefetch cleanly without faulting or stalling `P0_W13`).
    //   - `speculative == false`: yields to active `P0_W13` up to `max_yield_ns` (default 5 ms)
    //     so critical MoE W13 misses get strict priority, while bounding wait so forward
    //     progress can never deadlock.
    struct EngramArbiterGuard {
        ds41::tp2::NvmeArbiter* arb      = nullptr;
        ds41::tp2::NvmePriority prio     = ds41::tp2::NvmePriority::P1_W2_L1Engram;
        uint64_t                bytes    = 0ULL;
        bool                    acquired = true;
        bool                    marked_critical = false;

        EngramArbiterGuard(
            ds41::tp2::NvmeArbiter* a,
            ds41::tp2::NvmePriority p,
            uint64_t req_bytes,
            bool speculative,
            uint64_t max_yield_ns = 5000000ULL
        ) noexcept : arb(a), prio(p) {
            if (!arb) return;
            const uint64_t clamped = std::clamp<uint64_t>(
                req_bytes,
                static_cast<uint64_t>(ds41::tp2::kPageBytes),
                (p == ds41::tp2::NvmePriority::P2_L14Engram_Lookahead)
                    ? ds41::tp2::NvmeArbiter::kP2LookaheadMaxBytes
                    : ds41::tp2::NvmeArbiter::kBlkMqMaxInflightBytes);
            if (!speculative) {
                arb->enter_engram_critical();
                marked_critical = true;
            }
            if (arb->try_acquire_bytes(prio, clamped)) {
                bytes = clamped;
                acquired = true;
                return;
            }
            if (speculative && ds41::tp2::is_background_preemptible(prio)) {
                acquired = false;
                return;
            }
            const uint64_t deadline = ds41::tp2::steady_now_ns() + max_yield_ns;
            uint32_t iter = 0u;
            while (ds41::tp2::steady_now_ns() < deadline) {
                if (arb->try_acquire_bytes(prio, clamped)) {
                    bytes = clamped;
                    acquired = true;
                    return;
                }
                if (iter < 128u) {
                    ds41::tp2::cpu_relax();
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
                ++iter;
            }
            // Speculative prefetch skips cleanly on sustained P0_W13 pressure; critical
            // demand reads proceed after bounded yield without leaking any arbiter credits.
            acquired = !speculative;
        }

        ~EngramArbiterGuard() noexcept {
            if (arb && bytes > 0ULL) {
                arb->release_bytes(prio, bytes);
                bytes = 0ULL;
            }
            if (arb && marked_critical) {
                arb->exit_engram_critical();
                marked_critical = false;
            }
        }

        EngramArbiterGuard(const EngramArbiterGuard&)            = delete;
        EngramArbiterGuard& operator=(const EngramArbiterGuard&) = delete;
    };

    void set_inference_active(bool active) noexcept {
        apst_keepalive_.set_inference_active(active);
    }

    // RAII scope guard waking active-inference-only Engram APST keepalive during forward/decode
    // steps and letting the NVMe sleep cleanly while idle (refcounted, leak-proof).
    struct InferenceActiveGuard {
        ExternalEngramStore* store = nullptr;
        bool active = false;

        explicit InferenceActiveGuard(ExternalEngramStore* s) noexcept : store(s) {
            if (store && store->any_active()) {
                store->set_inference_active(true);
                active = true;
            }
        }

        ~InferenceActiveGuard() noexcept {
            if (active && store) {
                store->set_inference_active(false);
            }
        }

        InferenceActiveGuard(const InferenceActiveGuard&) = delete;
        InferenceActiveGuard& operator=(const InferenceActiveGuard&) = delete;
    };

    // Stage B W2: 12-Layer (`L2..L13`) L14 Engram Lookahead drip into idle gaps of unified NvmeArbiter (`P2`).
    // Instantly preempted whenever `P0` MoE W13 or `P1` W2/L1 demand is active!
    size_t drip_tp2_l14_lookahead_gap(uint32_t current_layer, size_t max_pages_per_gap = 8u) {
        if (!any_active_ || !hot_cache_.using_rowcache_4way() || !layers_[1].active || !layers_[1].reader) {
            return 0u;
        }
        auto lease = layers_[1].reader->acquire_slab_lease();
        if (!lease || lease.bytes() < ds41::engram::kPageBytes) return 0u;
        return l14_lookahead_.drip_on_layer_gap(
            current_layer,
            active_tp2_nvme_arbiter(),
            hot_cache_.rowcache_4way(),
            [&](uint64_t page_off, uint8_t* dst_4k) -> bool {
                void* slab_dst = lease.slice(0u, ds41::engram::kPageBytes);
                if (!slab_dst) return false;
                ds41::engram::ReadRequest rr{page_off, slab_dst, static_cast<uint32_t>(ds41::engram::kPageBytes)};
                if (!layers_[1].reader->read_batch(&rr, 1u, ds41::engram::ReadMode::Auto)) {
                    return false;
                }
                apst_keepalive_.note_io_activity();
                std::memcpy(dst_4k, slab_dst, ds41::engram::kPageBytes);
                return true;
            },
            max_pages_per_gap);
    }

    ds41::engram::L14EngramLookaheadScheduler& l14_lookahead() noexcept { return l14_lookahead_; }
    // True iff BOTH Engram layers (L1 & L14) are attached AND exact teacher hashing is active
    // (rejects DS41_ALLOW_NO_ENGRAM=1 and non-teacher-exact legacy fallback hashing).
    bool is_exact_ready() const noexcept {
        return any_active_ && layers_[0].active && layers_[1].active && hash_.exact();
    }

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
        const uint64_t stall_t0 = stall_log_ ? ds41::engram_stall::now_ns() : 0u;
        wait_prefetch_idle();
        if (stall_log_) stall_.begin_draft(apst_keepalive_.clock(), stall_t0);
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
            p32k_c1_armed_ = false;
            p32k_c1_eager_mode_ = false;
            p32k_c1_phase_ = {{0, 0}};
            pf_paired_c1_active_ = false;
            pf_c1_pending_ = {{false, false}};
            pf_c1_l1_nvme_done_ = false;
            pf_c1_l1_roce_done_ = false;
            pf_l14_roce_done_ = false;
            (void)pf_gen_.publish_both();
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
    // `only_li` = 0 or 1 reads the rows of L1 or L14 alone. A fetch of the other layer then reads its rows itself.
    bool start_prefetch_for_batch(
        const int32_t* slot_ids,
        const int32_t* token_ids,
        const int32_t* positions,
        int M,
        bool pingpong_ab_split = false,
        int ma_tokens = 0,
        int only_li = -1
    ) {
        if (!any_active_ || !prefetch_enabled_ || !pf_thread_started_ || M <= 0 || !slot_ids || !positions) {
            return false;
        }
        const bool valid_pp = pingpong_ab_split && (ma_tokens > 0) && (ma_tokens < M) &&
                              (ma_tokens % ds41::tp::sp_half_align(world_size_)) == 0;
        const int eff_ma = valid_pp ? ma_tokens : 0;
        const auto wanted = [only_li](int li) noexcept { return only_li < 0 || only_li == li; };

        // Idempotent fast-path: outer caller (e.g. ds41_engine prefill before broadcast_forward)
        // may already have launched this exact batch+layout prefetch!
        if (pf_M_ == M && pf_pp_ab_split_ == valid_pp && pf_pp_ma_ == eff_ma &&
            (!wanted(0) || pf_layer_[0].next_m0 >= 0) && (!wanted(1) || pf_layer_[1].next_m0 >= 0) &&
            static_cast<int>(batch_slots_.size()) == M &&
            static_cast<int>(batch_positions_.size()) == M &&
            std::memcmp(slot_ids, batch_slots_.data(), static_cast<size_t>(M) * sizeof(int32_t)) == 0 &&
            std::memcmp(positions, batch_positions_.data(), static_cast<size_t>(M) * sizeof(int32_t)) == 0 &&
            ((token_ids != nullptr) == batch_has_tokens_) &&
            (!token_ids ||
             (static_cast<int>(batch_tokens_.size()) == M &&
              std::memcmp(token_ids, batch_tokens_.data(), static_cast<size_t>(M) * sizeof(int32_t)) == 0))) {
            // If a paired-32K prefetch was armed by the engine and runtime fell back to sequential
            // Chunk 0, disarm Chunk 1 while preserving Chunk 0's already-running L1/L14 NVMe work!
            if (p32k_c1_armed_ || pf_paired_c1_active_) {
                {
                    std::lock_guard<std::mutex> lk(pf_mu_);
                    p32k_c1_armed_ = false;
                    p32k_c1_eager_mode_ = false;
                    p32k_c1_phase_ = {{0, 0}};
                    pf_paired_c1_active_ = false;
                    pf_c1_pending_ = {{false, false}};
                    pf_c1_l1_nvme_done_ = true;
                    pf_c1_l1_roce_done_ = true;
                    pf_l14_roce_done_ = true;
                }
                pf_cv_.notify_all();
            }
            return false;
        }

        // Deterministic across all 4 ranks: fuse [L1 | L14] into ONE RoCE gather on decode (M <= 96)
        // ONLY when 3-segment Engram CUDA Graph is disabled; otherwise keep L1 & L14 decoupled so
        // L1 overlaps Graph A (embed+L0) and L14 overlaps Graph B (L1..L13)!
        const bool fuse_decode =
            parse_fuse_decode_allowed() &&
            (M <= 96) && only_li < 0 &&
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
        if (!fuse_decode && only_li < 0) { // a job for one layer leaves the worker of the other one with its draft
            std::lock_guard<std::mutex> lk(pf_mu_);
            if (pf_mode_ == PfJobMode::DraftIncremental) {
                draft_pf_stop_.store(true, std::memory_order_release);
                zero_wait_draft_handoff = true;
            }
        }
        if (!zero_wait_draft_handoff) {
            finish_draft_prefetch();
        }
        if (stall_log_) stall_.begin_batch(apst_keepalive_.clock(), ds41::engram_stall::now_ns());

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
            tp_policy_.compact_engram &&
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
                pf_lookahead_job_ = false;
                pf_commit_early_ = false;
                pf_prefill_roce_mode_ = async_prefill_capable ? 0 : -1;
                pf_prefill_roce_layer_ = {{false, false}};
                pf_l1_nvme_submitted_ = false;
                pf_l1_nvme_done_ = false;
                pf_l1_roce_done_ = false;
                for (int li = 0; li < 2; ++li) {
                    pf_layer_[li] = PrefetchLayerState{};
                    if (!wanted(li)) pf_layer_[li].next_m0 = -1; // matches_prefetched_chunk() says no
                    pf_layer_active_[li] = wanted(li);
                }
                pf_cancel_.store(false, std::memory_order_release);
                p32k_c1_armed_ = false;
                p32k_c1_eager_mode_ = false;
                p32k_c1_phase_ = {{0, 0}};
                pf_paired_c1_active_ = false;
                pf_c1_pending_ = {{false, false}};
                pf_c1_l1_nvme_done_ = false;
                pf_c1_l1_roce_done_ = false;
                pf_l14_roce_done_ = false;
                // A worker without a job must not wake up: nobody waits for it, and it would read the next job half written.
                (void)(only_li < 0 ? pf_gen_.publish_both() : pf_gen_.publish_layer(only_li));
            }
            pf_cv_.notify_all();
            return true;
    }

    // Streamed 2x16K Engram prefetch for TP4 Paired 32K W1/W3 (P0-5 fix: 0 extra pinned slab bytes!).
    // Chunk 0 (M1=16384) uses the stock buffers of one rank share x 24 heads (hitting stock <=16K lookahead!).
    // Chunk 1 (M2<=16384) is armed in a 0.69 MiB host metadata snapshot and streamed into the SAME
    // buffers per layer immediately after Chunk 0's B1 H2D finishes (strict RoCE order:
    // C0_L1 -> C1_L1 -> C0_L14 -> C1_L14 across all 4 ranks).
    bool start_prefetch_paired(
        const int32_t* slot_ids,
        const int32_t* token_ids,
        const int32_t* positions,
        int M1,
        int M2,
        int ma1_tokens,
        int ma2_tokens
    ) {
        if (!any_active_ || !prefetch_enabled_ || !pf_thread_started_ || !slot_ids || !positions) {
            return false;
        }
        const ds41::paired_32k::Paired32kEngramSplit sp{M1, ma1_tokens, M2, ma2_tokens, world_size_};
        if (!sp.valid()) return false;

        // Idempotent fast-path if outer engine already armed this exact pair.
        if (p32k_c1_armed_ && p32k_c1_phase_[0] == 0 && p32k_c1_phase_[1] == 0 &&
            pf_M_ == M1 && pf_pp_ab_split_ && pf_pp_ma_ == ma1_tokens &&
            p32k_c1_M_ == M2 && p32k_c1_ma_ == ma2_tokens &&
            static_cast<int>(batch_slots_.size()) == M1 &&
            static_cast<int>(p32k_c1_slots_.size()) == M2 &&
            std::memcmp(slot_ids, batch_slots_.data(), static_cast<size_t>(M1) * sizeof(int32_t)) == 0 &&
            std::memcmp(positions, batch_positions_.data(), static_cast<size_t>(M1) * sizeof(int32_t)) == 0 &&
            std::memcmp(slot_ids + M1, p32k_c1_slots_.data(), static_cast<size_t>(M2) * sizeof(int32_t)) == 0 &&
            std::memcmp(positions + M1, p32k_c1_positions_.data(), static_cast<size_t>(M2) * sizeof(int32_t)) == 0 &&
            ((token_ids != nullptr) == batch_has_tokens_) &&
            (!token_ids ||
             (static_cast<int>(batch_tokens_.size()) == M1 &&
              static_cast<int>(p32k_c1_tokens_.size()) == M2 &&
              std::memcmp(token_ids, batch_tokens_.data(), static_cast<size_t>(M1) * sizeof(int32_t)) == 0 &&
              std::memcmp(token_ids + M1, p32k_c1_tokens_.data(), static_cast<size_t>(M2) * sizeof(int32_t)) == 0))) {
            return false;
        }

        (void)start_prefetch_for_batch(slot_ids, token_ids, positions, M1, true, ma1_tokens);
        wait_c1_prefetch_idle();
        p32k_c1_slots_.assign(slot_ids + M1, slot_ids + M1 + M2);
        p32k_c1_positions_.assign(positions + M1, positions + M1 + M2);
        if (token_ids) {
            p32k_c1_tokens_.assign(token_ids + M1, token_ids + M1 + M2);
            p32k_c1_has_tokens_ = true;
        } else {
            p32k_c1_tokens_.clear();
            p32k_c1_has_tokens_ = false;
        }
        snapshot_toks4(slot_ids + M1, token_ids ? (token_ids + M1) : nullptr, positions + M1, M2, p32k_c1_toks4_);
        const bool eager_c1 = ds41::engram_p32k_dbuf::can_enable_eager_c1(
            p32k_double_buf_enabled_,
            (pf_c1_h2d_ev_[0] != nullptr && pf_c1_h2d_ev_[1] != nullptr),
            world_size_, M1, M2);
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            p32k_c1_M_ = M2;
            p32k_c1_ma_ = ma2_tokens;
            p32k_c1_phase_ = {{0, 0}};
            p32k_c1_armed_ = true;
            p32k_c1_eager_mode_ = eager_c1;
            pf_paired_c1_active_ = true;
            pf_c1_l1_nvme_done_ = false;
            pf_c1_l1_roce_done_ = false;
            pf_l14_roce_done_ = false;
            if (eager_c1) {
                for (int li = 0; li < 2; ++li) {
                    pf_c1_layer_[li] = PrefetchLayerState{};
                    pf_c1_layer_active_[li] = true;
                    pf_c1_pending_[li] = true;
                    ++pf_c1_gen_[li];
                }
            }
        }
        if (eager_c1) pf_cv_.notify_all();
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
    // `other_prompt` (DS41_ENGRAM_QUEUE_LOOKAHEAD): the rows are for the prompt behind this one. Decode steps can take
    // the buffers first, so the workers put the rows into the hot cache as soon as they are read.
    void arm_next_chunk_lookahead(
        int32_t slot_id,
        int32_t pos0,
        const int32_t* next_tokens,
        int next_M,
        bool next_pp_ab,
        int next_pp_ma,
        bool other_prompt = false
    ) {
        clear_lookahead_state();
        if (!any_active_ || !prefetch_enabled_ || !pf_thread_started_ || !lookahead_enabled_ ||
            slot_id < 0 || pos0 < 0 || !next_tokens || next_M < 128) {
            return;
        }
        const bool valid_pp = next_pp_ab && (next_pp_ma > 0) && (next_pp_ma < next_M) &&
                              (next_pp_ma % ds41::tp::sp_half_align(world_size_)) == 0;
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
        la_other_prompt_ = other_prompt;
        la_armed_ = true;
        la_launched_ = false;
    }

    void clear_lookahead_state() noexcept {
        la_armed_ = false;
        la_launched_ = false;
        la_M_ = 0;
        la_pp_ab_ = false;
        la_pp_ma_ = 0;
        la_other_prompt_ = false;
        la_slots_.clear();
        la_tokens_.clear();
        la_positions_.clear();
        la_toks4_.clear();
    }

    void set_outer_prefetch_owner(bool owned) noexcept {
        outer_prefetch_owner_ = owned;
    }

    // Non-blocking cancellation signal for fatal transport/scoring aborts: wakes any waiting
    // prefetch worker immediately without blocking in wait_prefetch_idle(), leaving prefetch
    // buffers owned by ExternalEngramStore until ordered teardown in close().
    void request_cancel_nonblocking() noexcept {
        clear_lookahead_state();
        if (!pf_thread_started_) return;
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            draft_pf_stop_.store(true, std::memory_order_release);
            pf_cancel_.store(true, std::memory_order_release);
            if (pf_prefill_roce_mode_ == 0) {
                pf_prefill_roce_mode_ = -1;
            }
        }
        pf_cv_.notify_all();
    }

    // Drains any remaining background prefetch work at the end of forward_tokens
    // (no-op in ~20 ns on normal completion since L14 finished 25+ layers earlier).
    void finish_batch(bool preserve_launched_lookahead = false) noexcept {
        finish_series();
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
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            draft_pf_stop_.store(true, std::memory_order_release);
            pf_cancel_.store(true, std::memory_order_release);
        }
        pf_cv_.notify_all();
        wait_prefetch_idle();
        step_pf_cache_.clear();
        step_pf_cache_l14_.clear();
        pf_M_ = 0;
        pf_pp_ab_split_ = false;
        pf_pp_ma_ = 0;
        p32k_c1_armed_ = false;
        p32k_c1_eager_mode_ = false;
        p32k_c1_phase_ = {{0, 0}};
        pf_paired_c1_active_ = false;
        pf_c1_pending_ = {{false, false}};
        pf_c1_l1_nvme_done_ = false;
        pf_c1_l1_roce_done_ = false;
        pf_l14_roce_done_ = false;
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
            pf_cv_.wait(lk, [&]() {
                return !pf_layer_active_[0] && !pf_layer_active_[1] &&
                       !pf_c1_layer_active_[0] && !pf_c1_layer_active_[1];
            });
        }
        for (int li = 0; li < 2; ++li) {
            if (!wait_h2d_event_safe(pf_h2d_ev_[li], pf_h2d_ev_recorded_[li], pf_h2d_stream_[li], "pf_park")) return false;
            if (!wait_h2d_event_safe(pf_c1_h2d_ev_[li], pf_c1_h2d_ev_recorded_[li], pf_c1_h2d_stream_[li], "pf_park_c1")) return false;
        }
        swap_parked();
        p.held = true;
        pf_M_ = 0;
        pf_pp_ab_split_ = false;
        pf_pp_ma_ = 0;
        p32k_c1_armed_ = false;
        p32k_c1_eager_mode_ = false;
        p32k_c1_phase_ = {{0, 0}};
        pf_paired_c1_active_ = false;
        pf_c1_pending_ = {{false, false}};
        pf_c1_l1_nvme_done_ = false;
        pf_c1_l1_roce_done_ = false;
        pf_l14_roce_done_ = false;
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
                (void)pf_gen_.publish_both();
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
        bool abort_nonblocking = false;
        bool owns_outer_scope = false;
        void enable_nonblocking_abort() noexcept {
            abort_nonblocking = true;
            if (store) {
                store->set_outer_prefetch_owner(true);
                owns_outer_scope = true;
            }
        }
        void mark_success_preserve_lookahead() noexcept {
            abort_nonblocking = false;
            preserve_lookahead = true;
        }
        void release_outer_owner() noexcept {
            if (owns_outer_scope && store) {
                store->set_outer_prefetch_owner(false);
            }
            owns_outer_scope = false;
            store = nullptr;
        }
        ~PrefetchScopeGuard() {
            if (!store) return;
            if (abort_nonblocking) {
                store->request_cancel_nonblocking();
            } else {
                store->finish_batch(preserve_lookahead);
            }
            if (owns_outer_scope) {
                store->set_outer_prefetch_owner(false);
            }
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
            const bool l1 = layer_id == ds41::kEngramLayers[0];
            // A decode pass prints here, while the GPU is busy with the layers before 14.
            if (this->stall_log_ && !l1) this->print_stall_line();
            const uint64_t t0 = this->stall_log_ ? ds41::engram_stall::now_ns() : 0u;
            const auto status = this->fetch_rows_impl(
                layer_id, h_slot_ids, h_token_ids, h_positions, M, d_engram_rows_bf16, stream);
            if (t0 != 0u) this->stall_waited(l1 ? 0 : 1, ds41::engram_stall::now_ns() - t0);
            return status;
        };
        prov.fetch_rows_sp = [this](
            int layer_id,
            const int32_t* h_slot_ids,
            const int32_t* h_token_ids,
            const int32_t* h_positions,
            int M,
            __nv_bfloat16* d_engram_rows_bf16,
            cudaStream_t stream,
            int caller_sp_row_off,
            int caller_sp_rows
        ) -> ds41::runtime::EngramFetchStatus {
            const bool l1 = layer_id == ds41::kEngramLayers[0];
            if (this->stall_log_ && !l1) this->print_stall_line();
            const uint64_t t0 = this->stall_log_ ? ds41::engram_stall::now_ns() : 0u;
            const auto status = this->fetch_rows_impl(
                layer_id, h_slot_ids, h_token_ids, h_positions, M, d_engram_rows_bf16, stream,
                caller_sp_row_off, caller_sp_rows);
            if (t0 != 0u) this->stall_waited(l1 ? 0 : 1, ds41::engram_stall::now_ns() - t0);
            return status;
        };
        if (stall_log_) {
            prov.stall_pass = [this](const int32_t* h_slot_ids, int M, bool prefill) {
                // Prompt log-probabilities run wide passes that are not marked as prefill.
                stall_.begin_pass(h_slot_ids, M, prefill || M > ds41::kMaxVerifyRows);
                ds41::engram_stall::PrefillLine line;
                if (prefill_waits_.begin_pass(M, prefill, line)) {
                    char text[384];
                    (void)ds41::engram_stall::format_prefill_line(text, sizeof(text), rank_, line);
                    std::fputs(text, stderr);
                }
            };
        }
        prov.start_prefetch = [this](
            const int32_t* h_slot_ids,
            const int32_t* h_token_ids,
            const int32_t* h_positions,
            int M,
            bool pingpong_ab_split,
            int ma_tokens
        ) -> bool {
            const bool started = this->start_prefetch_for_batch(
                h_slot_ids, h_token_ids, h_positions, M, pingpong_ab_split, ma_tokens);
            // When an outer engine scope (e.g. prompt_logprobs non-blocking abort guard) already
            // owns batch cleanup, keep ownership solely in the outer guard across layout fallbacks!
            return started && !this->outer_prefetch_owner_;
        };
        prov.start_prefetch_layer = [this](
            int layer_id,
            const int32_t* h_slot_ids,
            const int32_t* h_token_ids,
            const int32_t* h_positions,
            int M
        ) -> bool {
            const bool started = this->start_prefetch_for_batch(
                h_slot_ids, h_token_ids, h_positions, M, /*pingpong_ab_split=*/false, /*ma_tokens=*/0,
                layer_id == ds41::kEngramLayers[0] ? 0 : 1);
            return started && !this->outer_prefetch_owner_;
        };
        prov.start_prefetch_paired = [this](
            const int32_t* h_slot_ids,
            const int32_t* h_token_ids,
            const int32_t* h_positions,
            int M1,
            int M2,
            int ma1_tokens,
            int ma2_tokens
        ) -> bool {
            const bool started = this->start_prefetch_paired(
                h_slot_ids, h_token_ids, h_positions, M1, M2, ma1_tokens, ma2_tokens);
            return started && !this->outer_prefetch_owner_;
        };
        prov.start_c1_prefetch = [this](ds41::c1_pipe::State& pipe, ds41::engram_dpf::DsparkStreamMailbox* mb) {
            // Snapshot history here, before host truncation or sibling promotion.
            const auto& slot = pipe.current();
            const auto& r = slot.packet;
            const int32_t anchor = r.kv_len - 1;
            return start_draft_prefetch(&pipe.plan.slot, &r.tokens[r.emitted - 1], &anchor,
                1, pipe.plan.draft_k, mb, {&slot, pipe.sequence, mb}, &pipe.plan);
        };
        prov.startup_spare_bytes = [this](int max_prefill_chunk) { return startup_spare_bytes(max_prefill_chunk); };
        if (tp1_ahead_ == 2 && own_raw_rows(sp_min_m_)) {
            prov.start_prefetch_series = [this](const ds41::runtime::EngramSeriesChunk* chunks, int n) {
                return start_series(chunks, n);
            };
        }
        prov.finish_prefetch = [this]() {
            this->finish_batch();
        };
        prov.arm_async_prefill_roce = [this](bool allow_async_roce, bool l1_needed, bool l14_needed) {
            this->arm_async_prefill_roce(allow_async_roce, l1_needed, l14_needed);
        };
        return prov;
    }

private:
    // The rows of both Engram layers for all chunks of a pass that runs the encoder layer by layer (one rank). The
    // buffers of the store hold one chunk per layer, so every chunk but the last goes on to memory of the caller.
    static constexpr size_t kRawTokenBytes =
        static_cast<size_t>(ds41::runtime::kEngramRowsPerLayer) * ds41::engram::kPhysicalRowBytes;
    static_assert(kRawTokenBytes == ds41::tp1_lm::kEngramRawTokenBytes);
    struct SeriesItem {
        int         li = 0, slot = 0, pos0 = 0, M = 0;
        uint8_t*    d_raw = nullptr; // null: the rows stay in pf_raw_buf_[li]
        bool        ready = false, ok = false;
        bool        used  = false;   // the GPU has the last decode of these rows in its queue, in front of used_ev
        cudaEvent_t used_ev = nullptr;
    };
    struct Series {
        std::thread                       thread;
        std::mutex                        mu;
        std::condition_variable           cv;
        std::vector<SeriesItem>           items; // layer 1 for every chunk, then layer 14
        std::vector<std::vector<int64_t>> toks4; // per chunk
        bool                              cancel = false;
        cudaStream_t                      copy_stream = nullptr;
    };

    bool start_series(const ds41::runtime::EngramSeriesChunk* chunks, int n) {
        if (n < 2 || !prefetch_enabled_ || !pf_thread_started_) return false;
        for (int s = 0; s < n; ++s) {
            if (!is_sp_sparse_a2a_eligible(0, chunks[s].M, false) || !is_sp_sparse_a2a_eligible(1, chunks[s].M, false)) return false;
            if (s + 1 < n && !chunks[s].d_raw) return false;
        }
        finish_batch(); // the workers are idle and leave their buffers alone
        if (!series_.copy_stream && cudaStreamCreateWithFlags(&series_.copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
            series_.copy_stream = nullptr;
            return false;
        }
        series_.cancel = false;
        for (size_t i = 2u * static_cast<size_t>(n); i < series_.items.size(); ++i) {
            if (series_.items[i].used_ev) (void)cudaEventDestroy(series_.items[i].used_ev);
        }
        series_.items.resize(2u * static_cast<size_t>(n));
        series_.toks4.resize(static_cast<size_t>(n));
        for (int s = 0; s < n; ++s) {
            const auto& c = chunks[s];
            snapshot_toks4(c.slot_ids, c.token_ids, c.positions, c.M, series_.toks4[static_cast<size_t>(s)]);
            for (int li = 0; li < 2; ++li) {
                SeriesItem& it = series_.items[static_cast<size_t>(li * n + s)];
                const cudaEvent_t ev = it.used_ev;
                it = SeriesItem{li, c.slot_ids[0], c.positions[0], c.M, s + 1 < n ? c.d_raw : nullptr};
                it.used_ev = ev;
                if (!ev && cudaEventCreateWithFlags(&it.used_ev, cudaEventDisableTiming) != cudaSuccess) {
                    it.used_ev = nullptr;
                    return drop_series();
                }
            }
        }
        try {
            series_.thread = std::thread([this, n]() { series_loop(n); });
        } catch (const std::exception&) {
            return drop_series();
        }
        return true;
    }

    // Without a reader no fetch may find these rows, it would wait for them.
    bool drop_series() noexcept {
        for (auto& it : series_.items) it.M = 0;
        return false;
    }

    void series_loop(int n) noexcept {
        try {
            read_series(n);
        } catch (const std::exception& e) { // no memory for a buffer
            std::fprintf(stderr, "[ds41_engine] Engram read ahead of a prefill failed: %s\n", e.what());
        }
        {
            std::lock_guard<std::mutex> lk(series_.mu);
            for (auto& it : series_.items) it.ready = true; // ok stays false where nothing was read
        }
        series_.cv.notify_all();
    }

    // One read after the other. The first layer has only layer 0 in front of it, the second one twelve layers.
    void read_series(int n) {
        for (size_t i = 0u; i < series_.items.size(); ++i) {
            SeriesItem& it = series_.items[i];
            const size_t s = i % static_cast<size_t>(n);
            const auto cancelled = [this]() {
                std::lock_guard<std::mutex> lk(series_.mu);
                return series_.cancel;
            };
            bool ok = !cancelled() &&
                wait_h2d_event_safe(pf_h2d_ev_[it.li], pf_h2d_ev_recorded_[it.li], pf_h2d_stream_[it.li], "series_reuse");
            LayerScratch& sc = pf_scratch_[it.li];
            l14_part_ = {s, static_cast<size_t>(n)};
            if (ok) {
                uint64_t hits = 0u, misses = 0u;
                size_t own = 0u;
                sc.allow_read_rings = true;
                ok = prepare_local_rows_sparse_a2a(
                    it.li, series_.toks4[s].data(), ds41::runtime::SpEngramRows{it.M, 0, 1}, pf_buf_[it.li], &pf_raw_buf_[it.li],
                    sc, pool_for(it.li), hits, misses, own, /*defer_cache_commit=*/cache_enabled_);
            }
            if (ok && it.d_raw) {
                if (it.li == 1) { // layer 1 reads the same memory
                    SeriesItem& before = series_.items[s];
                    std::unique_lock<std::mutex> lk(series_.mu);
                    series_.cv.wait(lk, [&]() { return before.used || series_.cancel; });
                    ok = !series_.cancel;
                    lk.unlock();
                    ok = ok && cudaEventSynchronize(before.used_ev) == cudaSuccess;
                }
                ok = ok && cudaMemcpyAsync(it.d_raw, pf_raw_buf_[it.li].data(), static_cast<size_t>(it.M) * kRawTokenBytes,
                                           cudaMemcpyHostToDevice, series_.copy_stream) == cudaSuccess &&
                     cudaStreamSynchronize(series_.copy_stream) == cudaSuccess;
            }
            {
                std::lock_guard<std::mutex> lk(series_.mu);
                it.ok    = ok;
                it.ready = true;
            }
            series_.cv.notify_all();
            l14_part_ = {0u, 1u};
            // The next requests go on from the end of the prompt, so only these rows are worth a place in the cache.
            if (ok && !it.d_raw && cache_enabled_) commit_scratch_misses_to_cache(sc);
        }
    }

    // Joins the reads. Nothing copies into the memory of the caller afterwards.
    void finish_series() noexcept {
        if (!series_.thread.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(series_.mu);
            series_.cancel = true;
        }
        series_.cv.notify_all();
        series_.thread.join();
    }

    void close_series(bool preserve_gpu_bufs) noexcept {
        finish_series();
        for (auto& it : series_.items) if (it.used_ev && !preserve_gpu_bufs) (void)cudaEventDestroy(it.used_ev);
        series_.items.clear();
        if (series_.copy_stream && !preserve_gpu_bufs) (void)cudaStreamDestroy(series_.copy_stream);
        series_.copy_stream = nullptr;
    }

    // ABSENT: these rows are not part of the series.
    ds41::runtime::EngramFetchStatus fetch_series_rows(int li, int slot, int pos, int mc, __nv_bfloat16* d_out,
                                                       cudaStream_t stream, StepProfileStats* prof) {
        using Status = ds41::runtime::EngramFetchStatus;
        SeriesItem* it = nullptr;
        for (auto& x : series_.items) if (x.li == li && x.slot == slot && pos >= x.pos0 && pos - x.pos0 < x.M) it = &x;
        if (!it) return Status::ABSENT;
        const int m0 = pos - it->pos0;
        if (mc > it->M - m0) return Status::ERROR;
        {
            const auto t0 = std::chrono::steady_clock::now();
            std::unique_lock<std::mutex> lk(series_.mu);
            series_.cv.wait(lk, [&]() { return it->ready; });
            if (!it->ok) return Status::ERROR;
            if (prof) {
                const double ms = StepProfileStats::ms_since(t0);
                prof->engram_nvme_ms += ms;
                (li == 0 ? prof->engram_l1_nvme_ms : prof->engram_l14_nvme_ms) += ms;
            }
        }
        const size_t at = static_cast<size_t>(m0) * kRawTokenBytes, bytes = static_cast<size_t>(mc) * kRawTokenBytes;
        const uint8_t* d_src = it->d_raw ? it->d_raw + at : nullptr;
        if (!d_src) {
            if (!ensure_device_raw_stage(bytes) ||
                cudaMemcpyAsync(d_engram_raw_stage_, pf_raw_buf_[li].data() + at, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                !record_h2d_event_safe(pf_h2d_ev_[li], pf_h2d_ev_recorded_[li], pf_h2d_stream_[li], stream, "series_h2d")) {
                return Status::ERROR;
            }
            d_src = d_engram_raw_stage_;
        }
        const size_t head_rows = static_cast<size_t>(mc) * ds41::runtime::kEngramRowsPerLayer;
        rt_engram_dequant_264b_to_bf16_kernel<<<static_cast<unsigned int>(head_rows), 256, 0, stream>>>(d_src, d_out, head_rows);
        if (cudaGetLastError() != cudaSuccess) return Status::ERROR;
        if (m0 + mc == it->M) {
            if (cudaEventRecord(it->used_ev, stream) != cudaSuccess) return Status::ERROR;
            {
                std::lock_guard<std::mutex> lk(series_.mu);
                it->used = true;
            }
            series_.cv.notify_all();
        }
        return Status::READY;
    }

    Series series_{};

    void stall_waited(int li, uint64_t ns) noexcept {
        if (li == 0) stall_.waited(ns);
        prefill_waits_.waited(li, ns);
    }

    void print_stall_line() noexcept {
        ds41::engram_stall::Line line;
        if (!stall_.take(apst_keepalive_.clock(), ds41::engram_stall::now_ns(), line)) return;
        char text[384];
        (void)ds41::engram_stall::format_line(text, sizeof(text), rank_, line);
        std::fputs(text, stderr);
    }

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
        ds41::engram::ReadRings read_rings; // extra readers of the same shard (layer 14: DS41_TP1_ENGRAM_IDLE)
    };

    using DraftLanes = ds41::engram_dpf::DraftLanes<ds41::engram::RawUringEngramReader>;

    struct PrefetchLayerState {
        bool ready = false;
        bool ok = false;
        bool gathered = false;
        bool consumed = false;
        bool sparse_a2a = false;
        bool raw_gpu_dequant = false;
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

    // Rows of the gathered buffer: sharded prefill pads it to equal rank shares.
    size_t padded_rows(int M) const noexcept {
        return static_cast<size_t>(tp_policy_.sp_prefill && M >= sp_min_m_
            ? ds41::tp::sp_pad_rows(M, world_size_) : M);
    }

    // DS41_TP1_ENGRAM_AHEAD: a prefill chunk of one rank takes the path of the sparse exchange without an exchange. Its
    // rows go from the drive to their place in pf_raw_buf_ and the GPU decodes them, with the bits of the host decoder.
    bool own_raw_rows(int M) const noexcept {
        return ds41::tp1_lm::engram_own_rows(tp1_ahead_, !tp_policy_.uses_rdma, gpu_dequant_enabled_,
                                             direct_dst_enabled_ && coalesce_enabled_, M, sp_min_m_);
    }

    bool is_sp_sparse_a2a_eligible(int li, int M, bool fused_decode) const noexcept {
        if (own_raw_rows(M)) {
            return li >= 0 && li < 2 && layers_[li].active && layers_[li].is_packed4k && !fused_decode;
        }
        return sparse_a2a_enabled_ &&
               li >= 0 && li < 2 &&
               layers_[li].active &&
               layers_[li].is_packed4k &&
               tp_policy_.sparse_engram &&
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
            std::vector<uint64_t> keys(cap, 0u); // both or none: only the size of the first is checked above
            std::vector<uint32_t> gen(cap, 0u);
            sc.seen_gid_keys.swap(keys);
            sc.seen_gid_gen.swap(gen);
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
        // A draft that just ended may still be reading some of these rows.
        if (li == 0 && draft_lanes_ && draft_lanes_->busy() && K <= ds41::engram_dpf::kSettleMaxRows) {
            draft_lanes_->settle(sc.owned_gids.data(), K, [this](const auto& rows) { take_lane_rows(rows); });
        }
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
            // Respect TP=2 NvmeArbiter P0_W13 backpressure when attached (no-op on TP=3/4).
            const uint64_t est_engram_bytes =
                static_cast<uint64_t>(sc.miss_indices.size()) * static_cast<uint64_t>(ds41::engram::kPageBytes);
            EngramArbiterGuard arb_guard(
                active_tp2_nvme_arbiter(),
                ds41::tp2::NvmePriority::P1_W2_L1Engram,
                est_engram_bytes,
                /*speculative=*/false);
            auto lease = ls.reader->acquire_slab_lease();
            if (!lease) return false;
            const size_t max_slab_pages = lease.bytes() / ds41::engram::kPageBytes;
            if (max_slab_pages == 0u) return false;
            const uint64_t read_t0 = stall_log_ ? ds41::engram_stall::now_ns() : 0u;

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
                    ds41::engram::EngramCoalescingPlan::BatchGate gate;
                    if (li == 1 && l14_idle_readers_ > 0 && K >= ds41::engram::kReadRingsMinRows) {
                        gate = [this](size_t done, size_t total) { wait_for_expert_reads(done, total); };
                    }
                    sc.coalesce_plan.set_batch_gate(gate);
                    const bool split_ok = sc.allow_read_rings && !on_nvme_submit &&
                        ls.read_rings.use_for(tasks.size()) &&
                        ls.read_rings.run(
                            *ls.reader, lease, tasks, direct_dst_ptrs,
                            direct_dst_ptrs ? nullptr : sc.raw_rows.data(), K,
                            static_cast<uint32_t>(ds41::engram::kPhysicalRowBytes), coalesce_gap_pages_, pool, gate);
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
                    if (stall_log_ && K >= ds41::engram::kReadRingsMinRows) {
                        prefill_waits_.read(li, ds41::engram_stall::now_ns() - read_t0, sc.miss_indices.size(),
                                            split_ok ? ls.read_rings.last_pages() : sc.coalesce_plan.stats().unique_pages);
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
        if (stall_log_ && li == 0) stall_.rows_local(ds41::engram_stall::now_ns(), sc.miss_indices.size());
        // Admit unique newly read (or draft-prefetched) rows into EngramHotCache Tier-2 LRU
        // (deferred until after `pf_layer_[li].ready = true` on prefill to keep L1 critical path minimal!)
        if (cache_enabled_ && !defer_cache_commit && !sc.cache_res.misses.empty()) {
            auto t_lk = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            commit_scratch_misses_to_cache(sc);
            if (do_prof) sc.last_lock_ms += StepProfileStats::ms_since(t_lk);
        }
        return true;
    }

    // DS41_TP1_ENGRAM_IDLE: the next batch of layer 14 rows waits until the drive has no expert to read.
    void wait_for_expert_reads(size_t done, size_t total) noexcept {
        const ds41::tp2::NvmeArbiter* arb = active_tp2_nvme_arbiter();
        if (!arb) return;
        done += l14_part_.first * total;
        total *= l14_part_.second;
        const uint64_t until = ds41::tp2::steady_now_ns() + 300000000ULL; // whatever happens to the prefill
        while (arb->prefill_active() != 0u && !pf_cancel_.load(std::memory_order_acquire) &&
               ds41::engram::may_wait_for_experts(done, total, arb->prefill_layer()) && ds41::tp2::steady_now_ns() < until) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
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

    // Pass 14B + 18B: Native 264 B MXFP8+UE8M0 Sparse Packed All-to-All preparation (SP prefill).
    //   - Parallelized 2-pass partition & 268 B per-peer TX packing across `pool` when `K >= 1024`.
    //   - When `out_raw_buf != nullptr` (`DS41_ENGRAM_GPU_DEQUANT=1` default), copies rank r's own-quarter
    //     264 B raw rows directly into pinned `out_raw_buf` (ZERO CPU dequant, 1.94x smaller H2D & RAM!).
    //   - Otherwise (`DS41_ENGRAM_GPU_DEQUANT=0`), falls back to CPU LUT dequant into `out_buf`.
    bool prepare_local_rows_sparse_a2a(
        int li,
        const int64_t* toks4_all,
        const ds41::runtime::SpEngramRows& layout,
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
        for (auto& tx : sc.sparse_tx) tx.clear();
        sc.sparse_own_indices.clear();
        const int M           = layout.M;
        const int m_sp_stride = layout.stride();
        const int sp_rows     = layout.rows(rank_);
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
        const uint32_t my_rank_u32 = static_cast<uint32_t>(rank_);
        const uint32_t world_u32   = static_cast<uint32_t>(world_size_);
        const ds41::runtime::SpEngramRows::Locator map_tok = layout.locator();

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
                if (q >= world_u32) {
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
        for (int q = 0; q < world_size_; ++q) {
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
        const size_t pad_M = padded_rows(M);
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
        pf_c1_layer_active_[0] = false;
        pf_c1_layer_active_[1] = false;
        pf_c1_pending_[0] = false;
        pf_c1_pending_[1] = false;
        pf_c1_gen_[0] = 0u;
        pf_c1_gen_[1] = 0u;
        pf_gen_.reset();
        try {
            for (int li = 0; li < 2; ++li) {
                pf_threads_[li] = std::thread([this, li]() { prefetch_thread_loop(li); });
            }
        } catch (...) { // the first one may run already, and a thread nobody joins ends the process
            pf_thread_started_ = true;
            stop_prefetch_thread();
            throw;
        }
        pf_thread_started_ = true;
    }

    void stop_prefetch_thread() {
        finish_series();
        if (!pf_thread_started_) return;
        draft_pf_stop_.store(true, std::memory_order_release);
        pf_cancel_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_stopping_ = true;
            (void)pf_gen_.publish_both();
        }
        pf_cv_.notify_all();
        for (int li = 0; li < 2; ++li) {
            if (pf_threads_[li].joinable()) pf_threads_[li].join();
        }
        pf_thread_started_ = false;
        pf_stopping_ = false;
        pf_layer_active_[0] = false;
        pf_layer_active_[1] = false;
        pf_c1_layer_active_[0] = false;
        pf_c1_layer_active_[1] = false;
        pf_c1_pending_[0] = false;
        pf_c1_pending_[1] = false;
        pf_M_ = 0;
    }

    void wait_prefetch_idle() noexcept {
        if (!pf_thread_started_) return;
        struct Timer { // how long the engine thread stands here (DS41_ENGRAM_STALL_LOG)
            ds41::engram_stall::PrefillWaits* to;
            uint64_t t0;
            ~Timer() { if (to) to->handover(ds41::engram_stall::now_ns() - t0); }
        } timer{stall_log_ ? &prefill_waits_ : nullptr, stall_log_ ? ds41::engram_stall::now_ns() : 0u};
        std::unique_lock<std::mutex> lk(pf_mu_);
        if (pf_prefill_roce_mode_ == 0) {
            pf_prefill_roce_mode_ = -1;
            pf_cv_.notify_all();
        }
        pf_cv_.wait(lk, [&]() {
            return !pf_layer_active_[0] && !pf_layer_active_[1] &&
                   !pf_c1_layer_active_[0] && !pf_c1_layer_active_[1];
        });
    }

    void wait_c1_prefetch_idle() noexcept {
        if (!pf_thread_started_) return;
        std::unique_lock<std::mutex> lk(pf_mu_);
        pf_cv_.wait(lk, [&]() { return !pf_c1_layer_active_[0] && !pf_c1_layer_active_[1]; });
    }

    // Collects the rows of these tokens that this rank owns and must read from NVMe: sc.miss_indices points
    // into sc.owned_gids and sc.owned_local_rows. Rows of the step cache and of the hot cache are left out,
    // and so is every row for which `fresh(gid)` is false. False: nothing to read.
    template <class Fresh>
    bool collect_draft_misses(int li, const int64_t* toks4_buf, int n_toks, Fresh&& fresh) {
        if (li < 0 || li >= 2 || n_toks <= 0 || !toks4_buf || !layers_[li].active || !layers_[li].reader) return false;
        LayerStore& ls = layers_[li];
        LayerScratch& sc = (li == 0) ? draft_pf_scratch_ : draft_pf_scratch_l14_;
        const ds41::engram_dpf::StepPrefetchCache& scache = (li == 0) ? step_pf_cache_ : step_pf_cache_l14_;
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
            if (!compute_row_ids(li, t4, rows)) return false;
            for (int r = 0; r < ds41::runtime::kEngramRowsPerLayer; ++r) {
                const uint64_t gid = rows[r];
                uint64_t local_row = 0u;
                if (!map_owned_packed4k_row(ls, static_cast<uint32_t>(r), gid, local_row)) continue;
                if (scache.contains(key_layer, gid)) continue;
                if (!fresh(gid)) continue;
                sc.owned_gids.push_back(gid);
                sc.owned_out_idx.push_back(static_cast<uint32_t>(m * ds41::runtime::kEngramRowsPerLayer + r));
                sc.owned_local_rows.push_back(local_row);
            }
        }
        const size_t K = sc.owned_gids.size();
        if (K == 0u) return false;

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
                return false;
            }
            for (const auto& m : sc.cache_res.misses) {
                sc.miss_indices.push_back(m.lookup_index);
            }
        } else {
            sc.miss_indices.resize(K);
            for (size_t i = 0; i < K; ++i) sc.miss_indices[i] = static_cast<uint32_t>(i);
        }
        return !sc.miss_indices.empty();
    }

    // `drafted_ns`: a time at which the newest of these tokens was not drafted yet, or 0 (stall log only).
    void prefetch_toks4_layer_into_step_cache(int li, const int64_t* toks4_buf, int n_toks, uint64_t drafted_ns = 0u) {
        const auto fresh = [&](uint64_t gid) {
            const auto& have = (li == 0 ? draft_pf_scratch_ : draft_pf_scratch_l14_).owned_gids;
            return std::find(have.begin(), have.end(), gid) == have.end();
        };
        if (!collect_draft_misses(li, toks4_buf, n_toks, fresh)) return;
        LayerStore& ls = layers_[li];
        LayerScratch& sc = (li == 0) ? draft_pf_scratch_ : draft_pf_scratch_l14_;
        ds41::engram_dpf::StepPrefetchCache& scache = (li == 0) ? step_pf_cache_ : step_pf_cache_l14_;
        const uint16_t key_layer = static_cast<uint16_t>(ls.layer_id);
        const size_t K = sc.owned_gids.size();

        if (sc.miss_indices.empty()) return;

        // Respect TP=2 NvmeArbiter P0_W13 backpressure for speculative draft prefetch:
        // L14 uses P2 (instant non-fatal skip on P0/P1 pressure), L1 uses P1 (brief 1 ms yield
        // to P0_W13, non-fatal skip if still busy since demand lookup fetches any missed rows).
        const uint64_t est_pf_bytes =
            static_cast<uint64_t>(sc.miss_indices.size()) * static_cast<uint64_t>(ds41::engram::kPageBytes);
        EngramArbiterGuard pf_arb_guard(
            active_tp2_nvme_arbiter(),
            (li == 0) ? ds41::tp2::NvmePriority::P1_W2_L1Engram
                      : ds41::tp2::NvmePriority::P2_L14Engram_Lookahead,
            est_pf_bytes,
            /*speculative=*/true,
            /*max_yield_ns=*/1000000ULL);
        if (!pf_arb_guard.acquired) return;

        auto lease = ls.reader->acquire_slab_lease();
        if (!lease) return;
        const size_t max_slab_pages = lease.bytes() / ds41::engram::kPageBytes;
        if (max_slab_pages == 0u) return;
        // Stall log: the reader stamps the time at which the drive gets the first read. It counts only once
        // the rows are there; after a failed read the batch reads them again and counts them itself.
        const bool stall_timed = stall_log_ && li == 0;
        uint64_t submitted_ns = 0u;
        const ds41::engram::RawUringEngramReader::SubmitNotifyFn on_submit =
            stall_timed ? &ds41::engram_stall::stamp_now : nullptr;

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
                    K,
                    on_submit,
                    &submitted_ns)) {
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
            if (!ls.reader->read_batch(reqs.data(), static_cast<uint32_t>(reqs.size()),
                                       ds41::engram::ReadMode::Auto, on_submit, &submitted_ns)) return;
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

        if (stall_timed) stall_.draft_read(drafted_ns, submitted_ns, sc.miss_indices.size());

        for (uint32_t raw_i : sc.miss_indices) {
            (void)scache.insert(key_layer, sc.owned_gids[raw_i],
                sc.raw_rows.data() + static_cast<size_t>(raw_i) * ds41::engram::kPhysicalRowBytes);
        }
    }

    // DS41_ENGRAM_DRAFT_PF_INFLIGHT and DS41_ENGRAM_DRAFT_PF_DEPTH. Both concern this rank's disk only.
    void open_draft_lanes(const std::string& l1_shard) {
        namespace dpf = ds41::engram_dpf;
        draft_lanes_.reset();
        draft_pf_depth_ = dpf::parse_draft_pf_depth(std::getenv("DS41_ENGRAM_DRAFT_PF_DEPTH"));
        const int want = dpf::parse_draft_pf_inflight(std::getenv("DS41_ENGRAM_DRAFT_PF_INFLIGHT"));
        if (draft_pf_depth_ > 0) {
            // A deeper read-ahead fills the caches further than the default probe length was chosen for.
            step_pf_cache_.set_max_probe(dpf::kStepCacheDeepProbe);
            step_pf_cache_l14_.set_max_probe(dpf::kStepCacheDeepProbe);
        }
        if (want == 0 && draft_pf_depth_ == 0) return;
        if (want > 0 && draft_pf_enabled_ && layers_[0].active && layers_[0].is_packed4k && !l1_shard.empty()) {
            ds41::engram::ReaderOptions o{};
            o.ring_depth = static_cast<uint32_t>(want * dpf::kLanePages);
            o.slab_bytes = static_cast<size_t>(want) * dpf::kLanePages * ds41::engram::kPageBytes;
            // The main reader has already measured whether this drive wants padded batches.
            o.pad_mod8_mode = layers_[0].reader->pad_mod8_active() ? ds41::engram::UringPadMode::On
                                                                   : ds41::engram::UringPadMode::Off;
            auto reader = std::make_unique<ds41::engram::RawUringEngramReader>();
            auto lanes = std::make_unique<DraftLanes>();
            if (reader->open(l1_shard, o) && reader->supports_async() && lanes->open(std::move(reader), want)) {
                draft_lanes_ = std::move(lanes);
            }
        }
        std::fprintf(stderr, "[ds41_engram] rank=%d L1 draft reads in flight=%d (asked for %d), depth=%d\n",
                     rank_, draft_lanes_ ? draft_lanes_->size() : 0, want, draft_pf_depth_);
    }

    // Takes over the rows of a finished lane. Runs on the layer 1 worker, or on the engine thread while it is idle.
    void take_lane_rows(const DraftLanes::Rows& rows) noexcept {
        const uint16_t key_layer = static_cast<uint16_t>(layers_[0].layer_id);
        for (size_t i = 0; i < rows.size(); ++i) (void)step_pf_cache_.insert(key_layer, rows.gids[i], rows.row(i));
        if (!stall_log_) return;
        stall_.draft_read(rows.drafted_ns, rows.submitted_ns, rows.size());
        ds41::engram_stall::store_max(*stall_.read_sink(), ds41::engram_stall::now_ns() - rows.submitted_ns);
    }

    // Hooks of ds41::engram_dpf::run_draft_lanes(): what the layer 1 worker does for one draft.
    struct DraftLaneRun {
        ExternalEngramStore& st;
        const int B;
        const int K; // depths to read ahead, already capped
        const ds41::engram_dpf::DsparkStreamMailbox* const mb;
        const bool forks, coalesce_forks, wfet;
        uint64_t active_ticks;     // last time a read started
        uint64_t queued_seen = 0u; // the two words idle() can park on, as last read by published()
        uint32_t mailbox_seen = 0u;
        int known = 0; // depths published so far
        // Stall log: the last look at the mailbox, and for each depth a time at which it was not drafted yet.
        uint64_t poll_ns;
        std::array<uint64_t, ds41::engram_dpf::kMaxDraftDepth> missing_ns{};
        std::vector<int64_t> toks, fork_toks;

        DraftLaneRun(ExternalEngramStore& store, int batch, int depths, const ds41::engram_dpf::DsparkStreamMailbox* box)
            : st(store), B(batch), K(depths), mb(box),
              forks(batch == 1 && store.draft_pf_forks_),
              coalesce_forks(forks && store.c1_p43d_ && store.draft_pf_stream_.slot != nullptr),
              wfet(ds41::arm64_wfet::enabled(ds41::arm64_wfet::kBitEngram)),
              active_ticks(ds41::arm64_wfet::read_cntvct()),
              poll_ns(store.stall_log_ ? store.stall_.draft_start_ns() : 0u) {}

        bool stopped() const noexcept {
            return st.draft_pf_stop_.load(std::memory_order_acquire) || st.pf_cancel_.load(std::memory_order_acquire);
        }
        int published() noexcept {
            if (!mb) return 0;
            const auto& stream = st.draft_pf_stream_;
            // This worker is the only bridge from the queued draft to the mailbox.
            if (stream.slot) {
                queued_seen = __atomic_load_n(&stream.slot->drafted_steps, __ATOMIC_ACQUIRE);
                stream.pump();
            }
            mailbox_seen = mb->load_published_acquire();
            const int now_known = static_cast<int>(std::min<uint32_t>(mailbox_seen, static_cast<uint32_t>(K)));
            if (st.stall_log_) {
                for (int d = known; d < now_known; ++d) missing_ns[static_cast<size_t>(d)] = poll_ns;
                poll_ns = ds41::engram_stall::now_ns();
            }
            known = std::max(known, now_known);
            return known;
        }
        void poll() { st.draft_lanes_->poll([this](const auto& rows) { st.take_lane_rows(rows); }); }
        bool has_free() const noexcept { return st.draft_lanes_->has_free(); }
        bool waiting() const noexcept { return st.draft_lanes_->waiting(); }
        int  finished(int submitted) const noexcept { return st.draft_lanes_->finished_depths(submitted); }
        bool deferred() const noexcept { return !fork_toks.empty(); }
        void done(int depths) noexcept { st.draft_pf_l1_done_phase_.store(depths, std::memory_order_release); }

        void read(int from, int to) {
            uint64_t drafted_ns = 0u;
            if (from == K && to == K) {
                toks.swap(fork_toks);
            } else {
                toks.clear();
                for (int d = from; d < std::max(to, from + 1); ++d) {
                    for (int b = 0; b < B; ++b) {
                        int64_t t4[4];
                        ds41::engram_dpf::build_incremental_toks4(
                            st.draft_pf_hist3_[static_cast<size_t>(b)].data(), st.draft_pf_in_toks_[static_cast<size_t>(b)],
                            mb ? mb->tokens : nullptr, B, b, d, t4, st.vision_enabled_);
                        toks.insert(toks.end(), t4, t4 + 4);
                    }
                }
                if (from >= 0) {
                    if (forks) ds41::engram_dpf::stage_c1_forks(*mb, from, to, toks, fork_toks, coalesce_forks);
                    drafted_ns = missing_ns[static_cast<size_t>(from)];
                } else {
                    drafted_ns = st.stall_log_ ? st.stall_.draft_start_ns() : 0u;
                }
            }
            st.read_draft_rows_on_lane(toks, from, drafted_ns);
            active_ticks = ds41::arm64_wfet::read_cntvct();
        }
        void idle() noexcept {
            namespace wf = ds41::arm64_wfet;
            // Never park with a read in flight: its completion does not touch the parked word.
            if (!wfet || !mb || st.draft_lanes_->busy() || wf::read_cntvct() - active_ticks < wf::spin_ticks()) {
                cpu_pause_hint();
            } else if (st.draft_pf_stream_.slot) {
                wf::park_eq_u64_ticks(&st.draft_pf_stream_.slot->drafted_steps, queued_seen, wf::wfet_ticks());
            } else {
                wf::park_eq_u32_ticks(&mb->published_steps, mailbox_seen, wf::wfet_ticks());
            }
        }
    };

    void read_draft_rows_on_lane(const std::vector<int64_t>& toks4, int first_depth, uint64_t drafted_ns) {
        const int n_toks = static_cast<int>(toks4.size() / 4u);
        draft_lanes_->begin_claims();
        const auto fresh = [&](uint64_t gid) { return draft_lanes_->claim(gid); };
        if (!collect_draft_misses(0, toks4.data(), n_toks, fresh)) return;
        const LayerScratch& sc = draft_pf_scratch_;
        draft_lane_rows_.clear();
        for (uint32_t i : sc.miss_indices) {
            const uint64_t local_row = sc.owned_local_rows[i];
            draft_lane_rows_.push_back({sc.owned_gids[i],
                                        layers_[0].data_byte_offset + ds41::engram::packed_page_file_offset(local_row),
                                        static_cast<uint16_t>(ds41::engram::packed_row_offset_in_page(local_row))});
        }
        if (draft_lanes_->submit(draft_lane_rows_, first_depth, coalesce_gap_pages_, drafted_ns)) return;
        // Too many pages for a lane, or its ring gave up: read on the main reader and wait, as without lanes.
        prefetch_toks4_layer_into_step_cache(0, toks4.data(), n_toks, drafted_ns);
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
        const int eff_K = ds41::engram_dpf::select_draft_pf_k_cap(cur_B, cur_K, draft_pf_depth_, world_size_);
        if (cur_B <= 0 || eff_K <= 0) {
            if (li == 0) draft_pf_l1_done_phase_.store(cur_K + 1, std::memory_order_release);
            return;
        }
        if (li == 0 && draft_lanes_ && draft_lanes_->usable()) {
            draft_lanes_->begin_step();
            DraftLaneRun run(*this, cur_B, eff_K, mb);
            ds41::engram_dpf::run_draft_lanes(mb ? eff_K : 0, ds41::engram_dpf::lane_depths(cur_B, world_size_), run);
            draft_pf_l1_done_phase_.store(cur_K + 1, std::memory_order_release);
            return;
        }
        const bool wfet_on = ds41::arm64_wfet::enabled(ds41::arm64_wfet::kBitEngram);
        const uint64_t wfet_ticks = wfet_on ? ds41::arm64_wfet::wfet_ticks() : 0ull;
        const uint64_t wfet_spin_ticks = wfet_on ? ds41::arm64_wfet::spin_ticks() : 0ull;
        uint64_t last_active_ticks = wfet_on ? ds41::arm64_wfet::read_cntvct() : 0ull;
        if (li == 1) {
            for (;;) {
                const int cur_phase = draft_pf_l1_done_phase_.load(std::memory_order_acquire);
                if (cur_phase >= 0 ||
                    draft_pf_stop_.load(std::memory_order_acquire) ||
                    pf_cancel_.load(std::memory_order_acquire)) {
                    break;
                }
                if (wfet_on &&
                    (ds41::arm64_wfet::read_cntvct() - last_active_ticks) >= wfet_spin_ticks) {
                    ds41::arm64_wfet::park_eq_atomic_i32_ticks(&draft_pf_l1_done_phase_, cur_phase, wfet_ticks);
                } else {
                    cpu_pause_hint();
                }
            }
            if (draft_pf_stop_.load(std::memory_order_acquire) || pf_cancel_.load(std::memory_order_acquire)) {
                return;
            }
            if (wfet_on) last_active_ticks = ds41::arm64_wfet::read_cntvct();
        }
        // Stall log: every token this loop has not read yet was missing at this time, so the delay it
        // reports includes earlier reads that kept the worker busy.
        const bool stall_timed = stall_log_ && li == 0;
        uint64_t stall_prev_poll_ns = stall_timed ? stall_.draft_start_ns() : 0u;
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
            prefetch_toks4_layer_into_step_cache(li, toks4_buf.data(), cur_B, stall_prev_poll_ns);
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
        if (wfet_on) last_active_ticks = ds41::arm64_wfet::read_cntvct();
        while (fetched_j < eff_K &&
               !pf_cancel_.load(std::memory_order_acquire) &&
               !draft_pf_stop_.load(std::memory_order_acquire)) {
            const uint64_t stall_poll_ns = stall_timed ? ds41::engram_stall::now_ns() : 0u;
            // L1 is the sole bridge to the ordinary mailbox, even while the
            // engine thread is committing taps or waiting for the next command.
            uint64_t queued_steps_seen = 0ull;
            if (li == 0 && draft_pf_stream_.slot) {
                if (wfet_on) {
                    queued_steps_seen = __atomic_load_n(&draft_pf_stream_.slot->drafted_steps, __ATOMIC_ACQUIRE);
                }
                draft_pf_stream_.pump();
            }
            const uint32_t raw_pub = mb->load_published_acquire();
            uint32_t avail = std::min<uint32_t>(raw_pub, static_cast<uint32_t>(eff_K));
            int l1_done_seen = -1;
            if (li == 1) {
                l1_done_seen = draft_pf_l1_done_phase_.load(std::memory_order_acquire);
                avail = static_cast<uint32_t>(ds41::engram_dpf::ready_l14_depths(
                    cur_B, static_cast<int>(avail), l1_done_seen));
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
                if (pf_cancel_.load(std::memory_order_acquire) ||
                    draft_pf_stop_.load(std::memory_order_acquire)) {
                    break;
                }
                prefetch_toks4_layer_into_step_cache(li, toks4_buf.data(), static_cast<int>(toks4_buf.size() / 4u),
                                                     stall_prev_poll_ns);
                fetched_j = up_to;
                if (wfet_on) last_active_ticks = ds41::arm64_wfet::read_cntvct();
                if (li == 0) {
                    draft_pf_l1_done_phase_.store(fetched_j, std::memory_order_release);
                }
            } else {
                if (wfet_on &&
                    (ds41::arm64_wfet::read_cntvct() - last_active_ticks) >= wfet_spin_ticks) {
                    if (li == 0 && draft_pf_stream_.slot) {
                        ds41::arm64_wfet::park_eq_u64_ticks(
                            &draft_pf_stream_.slot->drafted_steps, queued_steps_seen, wfet_ticks);
                    } else if (li == 1 && raw_pub > avail) {
                        ds41::arm64_wfet::park_eq_atomic_i32_ticks(
                            &draft_pf_l1_done_phase_, l1_done_seen, wfet_ticks);
                    } else {
                        ds41::arm64_wfet::park_eq_u32_ticks(&mb->published_steps, raw_pub, wfet_ticks);
                    }
                } else {
                    cpu_pause_hint();
                }
            }
            stall_prev_poll_ns = stall_poll_ns;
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
        uint64_t* out_rx_deq_ns = nullptr,
        bool use_c1_buf = false
    ) {
        if (out_rx_deq_ns) *out_rx_deq_ns = 0u;
        uint8_t* q_raw_dst = layer_raw_gpu
            ? (use_c1_buf ? pf_c1_raw_buf_[li].data() : pf_raw_buf_[li].data())
            : nullptr;
        __nv_bfloat16* q_dst = layer_raw_gpu
            ? nullptr
            : (use_c1_buf ? pf_c1_buf_[li].data() : pf_buf_[li].data());
        const auto& tx_vec = use_c1_buf ? pf_c1_scratch_[li].sparse_tx : pf_scratch_[li].sparse_tx;
        const uint32_t sp_rows_u32 = static_cast<uint32_t>(sp_rows);
        const size_t expected_own_rows =
            static_cast<size_t>(sp_rows) * ds41::runtime::kEngramRowsPerLayer;
        // Disjoint pool on main-thread (bg=0) RoCE RX scatter so eager Chunk-1
        // L1 ReadRings NVMe on `engram_pool_l1_` can never block or contend with
        // Chunk-0 L1 RoCE RX scatter!
        HostWorkerPool& deq_pool = from_bg_thread ? pool_for(li) : engram_rx_pool_;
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
            tx_vec,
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
        uint64_t seen_c1_gen = 0u;
        bool c0_held_commit = false;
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
            bool cur_rows_ready = false; // unpark_batch(): pf_buf_/pf_scratch_ already hold this layer
            PrefetchLayerState cur_ready_state{};
            bool cur_lookahead = false;
            bool cur_commit_early = false;
            bool cur_is_c1 = false;
            bool cur_is_eager_c1 = false;
            bool cur_draft_active = false;
            int cur_draft_B = 0;
            int cur_draft_K = 0;
            const ds41::engram_dpf::DsparkStreamMailbox* cur_draft_mb = nullptr;
            {
                std::unique_lock<std::mutex> lk(pf_mu_);
                pf_cv_.wait(lk, [&]() {
                    return pf_gen_.layer[li] != seen_gen ||
                           pf_c1_gen_[li] != seen_c1_gen ||
                           pf_stopping_;
                });
                if (pf_stopping_) {
                    if (c0_held_commit) {
                        pf_layer_active_[li] = false;
                        c0_held_commit = false;
                        pf_cv_.notify_all();
                    }
                    return;
                }
                if (pf_gen_.layer[li] != seen_gen && !c0_held_commit) {
                    seen_gen = pf_gen_.layer[li];
                    cur_mode = pf_mode_;
                    cur_is_c1 = (cur_mode == PfJobMode::Batch) && p32k_c1_armed_ && !p32k_c1_eager_mode_ &&
                                (p32k_c1_phase_[li] == 1);
                    cur_M = cur_is_c1 ? p32k_c1_M_ : pf_M_;
                    cur_pp_ab = cur_is_c1 ? true : pf_pp_ab_split_;
                    cur_pp_ma = cur_is_c1 ? p32k_c1_ma_ : pf_pp_ma_;
                    cur_fused = cur_is_c1 ? false : pf_fused_decode_;
                    cur_alloc_ok = cur_is_c1 ? false : pf_fused_alloc_ok_;
                    cur_async_roce = cur_is_c1 ? false : pf_async_roce_;
                    cur_decode_compact = cur_is_c1 ? false : pf_decode_compact_;
                    cur_async_prefill_capable = pf_async_prefill_capable_;
                    cur_rows_ready = !cur_is_c1 && pf_mode_ == PfJobMode::Batch && pf_rows_ready_[li];
                    if (cur_rows_ready) cur_ready_state = pf_layer_[li];
                    pf_rows_ready_[li] = false;
                    cur_lookahead = cur_is_c1 ? false : pf_lookahead_job_;
                    cur_commit_early = cur_lookahead && pf_commit_early_;
                    cur_draft_active = pf_layer_active_[li];
                    cur_draft_B = draft_pf_B_;
                    cur_draft_K = draft_pf_K_;
                    cur_draft_mb = draft_pf_mb_;
                } else {
                    seen_c1_gen = pf_c1_gen_[li];
                    cur_is_eager_c1 = true;
                    cur_is_c1 = true;
                    cur_mode = PfJobMode::Batch;
                    cur_M = p32k_c1_M_;
                    cur_pp_ab = true;
                    cur_pp_ma = p32k_c1_ma_;
                    cur_async_prefill_capable = pf_async_prefill_capable_;
                    cur_draft_active = pf_c1_pending_[li] && p32k_c1_eager_mode_;
                }
            }

            if (cur_is_eager_c1) {
                bool c1_skip = !cur_draft_active || pf_cancel_.load(std::memory_order_acquire);
                if (!c1_skip && li == 1 && layers_[0].active && layers_[0].reader) {
                    std::unique_lock<std::mutex> lk(pf_mu_);
                    pf_cv_.wait(lk, [&]() {
                        return (pf_l1_nvme_done_ && (pf_c1_l1_nvme_done_ || !pf_c1_layer_active_[0])) ||
                               !pf_c1_pending_[li] ||
                               !p32k_c1_eager_mode_ ||
                               pf_stopping_ ||
                               pf_cancel_.load(std::memory_order_acquire) ||
                               pf_c1_gen_[li] != seen_c1_gen;
                    });
                    if (pf_stopping_) {
                        if (c0_held_commit) {
                            pf_layer_active_[li] = false;
                            c0_held_commit = false;
                        }
                        pf_c1_layer_active_[li] = false;
                        pf_cv_.notify_all();
                        return;
                    }
                    c1_skip = !pf_c1_pending_[li] || !p32k_c1_eager_mode_ ||
                              pf_cancel_.load(std::memory_order_acquire) || (pf_c1_gen_[li] != seen_c1_gen);
                }

                bool c1_ok = false;
                bool c1_bg_roce = false;
                bool c1_used_sparse = false;
                bool c1_used_raw_gpu = false;
                bool c1_need_commit = false;
                size_t c1_own_cnt = 0u;
                uint64_t c1_hits = 0u, c1_misses = 0u;
                if (!c1_skip && cur_M > 0 && layers_[li].active && layers_[li].reader) {
                    if (!wait_h2d_event_safe(
                            pf_c1_h2d_ev_[li], pf_c1_h2d_ev_recorded_[li], pf_c1_h2d_stream_[li], "pf_c1_buf_reuse")) {
                        c1_ok = false;
                    } else {
                        const bool defer_commit = cache_enabled_;
                        c1_used_sparse = is_sp_sparse_a2a_eligible(li, cur_M, /*fused_decode=*/false);
                        pf_c1_scratch_[li].allow_read_rings = true;
                        if (c1_used_sparse) {
                            const ds41::runtime::SpEngramRows layout{cur_M, cur_pp_ab ? cur_pp_ma : 0, world_size_};
                            const int sp_rows = layout.rows(rank_);
                            c1_used_raw_gpu = gpu_dequant_enabled_;
                            c1_ok = prepare_local_rows_sparse_a2a(
                                li, p32k_c1_toks4_.data(), layout,
                                pf_c1_buf_[li], c1_used_raw_gpu ? &pf_c1_raw_buf_[li] : nullptr,
                                pf_c1_scratch_[li], pool_for(li),
                                c1_hits, c1_misses, c1_own_cnt, defer_commit);
                            if (li == 0) {
                                {
                                    std::lock_guard<std::mutex> lk(pf_mu_);
                                    pf_c1_l1_nvme_done_ = true;
                                }
                                pf_cv_.notify_all();
                            }
                            if (c1_ok && cur_async_prefill_capable && layers_[li].is_packed4k && world_size_ > 1 && cluster_) {
                                bool do_bg_sparse = false;
                                {
                                    std::unique_lock<std::mutex> lk(pf_mu_);
                                    pf_cv_.wait(lk, [&]() {
                                        if (pf_stopping_ || pf_cancel_.load(std::memory_order_acquire) ||
                                            pf_c1_gen_[li] != seen_c1_gen || !p32k_c1_eager_mode_) {
                                            return true;
                                        }
                                        if (pf_prefill_roce_mode_ == 0) return false;
                                        if (pf_prefill_roce_mode_ > 0 && pf_prefill_roce_layer_[li]) {
                                            if (li == 0 && !pf_l1_roce_done_ && pf_layer_active_[0]) return false;
                                            if (li == 1 && !pf_l14_roce_done_ && pf_layer_active_[1]) return false;
                                        }
                                        return true;
                                    });
                                    if (pf_stopping_) {
                                        if (c0_held_commit) {
                                            pf_layer_active_[li] = false;
                                            c0_held_commit = false;
                                        }
                                        pf_c1_layer_active_[li] = false;
                                        pf_cv_.notify_all();
                                        return;
                                    }
                                    const bool cancelled = pf_cancel_.load(std::memory_order_acquire) ||
                                        (pf_c1_gen_[li] != seen_c1_gen) || !p32k_c1_eager_mode_;
                                    const bool prev_bad = (li == 0)
                                        ? (pf_layer_[0].ready && !pf_layer_[0].ok)
                                        : (pf_layer_[1].ready && !pf_layer_[1].ok);
                                    if (!cancelled && !prev_bad && pf_prefill_roce_mode_ > 0 && pf_prefill_roce_layer_[li]) {
                                        do_bg_sparse = true;
                                    } else if (prev_bad) {
                                        c1_ok = false;
                                    }
                                }
                                if (do_bg_sparse) {
                                    c1_ok = run_sparse_a2a_exchange_and_scatter(
                                        li, sp_rows, c1_used_raw_gpu, c1_own_cnt,
                                        /*from_bg_thread=*/true, nullptr, /*use_c1_buf=*/true);
                                    c1_bg_roce = c1_ok;
                                }
                            }
                        } else {
                            c1_ok = prepare_local_rows_from_toks4(
                                li, p32k_c1_toks4_.data(), cur_M, pf_c1_buf_[li], pf_c1_scratch_[li], pool_for(li),
                                c1_hits, c1_misses, defer_commit);
                            if (li == 0) {
                                {
                                    std::lock_guard<std::mutex> lk(pf_mu_);
                                    pf_c1_l1_nvme_done_ = true;
                                }
                                pf_cv_.notify_all();
                            }
                        }
                        c1_need_commit = c1_ok && defer_commit && !pf_c1_scratch_[li].cache_res.misses.empty();
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(pf_mu_);
                    pf_c1_layer_[li].ok = c1_ok;
                    pf_c1_layer_[li].gathered = c1_bg_roce;
                    pf_c1_layer_[li].sparse_a2a = c1_used_sparse;
                    pf_c1_layer_[li].raw_gpu_dequant = c1_used_raw_gpu;
                    pf_c1_layer_[li].sparse_local_own_count = c1_own_cnt;
                    pf_c1_layer_[li].draft_hits = c1_ok ? pf_c1_scratch_[li].draft_hits : 0;
                    pf_c1_layer_[li].cache_hits = c1_hits;
                    pf_c1_layer_[li].cache_misses = c1_misses;
                    pf_c1_layer_[li].lock_ms = pf_c1_scratch_[li].last_lock_ms;
                    pf_c1_layer_[li].deq_ms = pf_c1_scratch_[li].last_deq_ms;
                    pf_c1_layer_[li].ready = true;
                    pf_c1_pending_[li] = false;
                    if (li == 0) {
                        pf_c1_l1_nvme_done_ = true;
                        pf_c1_l1_roce_done_ = true;
                    }
                    if (!c1_need_commit && !c0_held_commit) {
                        pf_c1_layer_active_[li] = false;
                    }
                }
                pf_cv_.notify_all();

                if (c0_held_commit || c1_need_commit) {
                    if (!pf_cancel_.load(std::memory_order_acquire)) {
                        if (c0_held_commit) commit_scratch_misses_to_cache(pf_scratch_[li]);
                        if (c1_need_commit) commit_scratch_misses_to_cache(pf_c1_scratch_[li]);
                    }
                    {
                        std::lock_guard<std::mutex> lk(pf_mu_);
                        if (c0_held_commit) {
                            pf_layer_active_[li] = false;
                            c0_held_commit = false;
                        }
                        pf_c1_layer_active_[li] = false;
                    }
                    pf_cv_.notify_all();
                }
                continue;
            }

            if (cur_mode == PfJobMode::DraftIncremental) {
                if (cur_draft_active) {
                    run_incremental_draft_prefetch_layer(li, cur_draft_B, cur_draft_K, cur_draft_mb);
                    {
                        std::lock_guard<std::mutex> lk(pf_mu_);
                        // Pass 26D: Preserve `pf_layer_active_[li]` if a zero-wait `Batch` handoff
                        // already bumped `pf_gen_.layer[li]` while our last draft NVMe read completed!
                        if (pf_gen_.layer[li] == seen_gen) {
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
            if (!skip_work && li == 1 && !cur_is_c1 && !cur_fused && cur_M >= 1 &&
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
                               pf_gen_.layer[li] != seen_gen;
                    }
                    const bool c1_l1_ready =
                        !p32k_c1_eager_mode_ || pf_c1_l1_nvme_done_ || !pf_c1_layer_active_[0];
                    return ((pf_l1_nvme_done_ || pf_l1_roce_done_ || pf_layer_[0].ready || !pf_layer_active_[0]) &&
                            c1_l1_ready) ||
                           pf_stopping_ ||
                           pf_cancel_.load(std::memory_order_acquire) ||
                           pf_gen_.layer[li] != seen_gen;
                });
                if (pf_stopping_) return;
                const bool l1_failed =
                    (cur_async_roce || cur_async_prefill_capable) &&
                    layers_[0].active && layers_[0].reader &&
                    pf_layer_[0].ready && !pf_layer_[0].ok;
                skip_work = l1_failed || pf_cancel_.load(std::memory_order_acquire) || (pf_gen_.layer[li] != seen_gen);
            }

            bool ok = false;
            bool did_bg_roce = false;
            bool used_sparse = false;
            bool used_raw_gpu = false;
            bool need_deferred_commit = false;
            bool committed = false;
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
                            const ds41::runtime::SpEngramRows layout{cur_M, cur_pp_ab ? cur_pp_ma : 0, world_size_};
                            const int sp_rows = layout.rows(rank_);
                            used_raw_gpu = gpu_dequant_enabled_;
                            const int64_t* cur_toks4 = cur_is_c1 ? p32k_c1_toks4_.data() : batch_toks4_.data();
                            if (cur_rows_ready) {
                                ok = true;
                                local_own_cnt = cur_ready_state.sparse_local_own_count;
                                hits = cur_ready_state.cache_hits;
                                misses = cur_ready_state.cache_misses;
                            } else
                            ok = prepare_local_rows_sparse_a2a(
                                li, cur_toks4, layout,
                                pf_buf_[li], used_raw_gpu ? &pf_raw_buf_[li] : nullptr,
                                pf_scratch_[li], pool_for(li),
                                hits, misses, local_own_cnt, defer_commit,
                                l1_submit_cb, l1_submit_ctx);
                            if (li == 0 && !cur_is_c1) {
                                {
                                    std::lock_guard<std::mutex> lk(pf_mu_);
                                    pf_l1_nvme_done_ = true;
                                }
                                pf_cv_.notify_all();
                            }
                            // Not after the wait below: a decode step ends that wait and would then wait for the commit.
                            if (ok && cur_commit_early && defer_commit && !cur_rows_ready &&
                                !pf_cancel_.load(std::memory_order_acquire)) {
                                commit_scratch_misses_to_cache(pf_scratch_[li]);
                                committed = true;
                            }
                            // Pass 22A + Streamed Paired-32K deterministic RoCE order:
                            // C0_L1 -> (C1_L1 if paired) -> C0_L14 -> (C1_L14 if paired).
                            if (ok && cur_async_prefill_capable && layers_[li].is_packed4k && world_size_ > 1 && cluster_) {
                                bool do_bg_sparse = false;
                                {
                                    std::unique_lock<std::mutex> lk(pf_mu_);
                                    pf_cv_.wait(lk, [&]() {
                                        if (pf_stopping_ || pf_cancel_.load(std::memory_order_acquire) || pf_gen_.layer[li] != seen_gen) {
                                            return true;
                                        }
                                        if (pf_prefill_roce_mode_ == 0) return false;
                                        if (li == 1 && !cur_is_c1 && pf_prefill_roce_mode_ > 0 && pf_prefill_roce_layer_[1] &&
                                            layers_[0].active && layers_[0].reader) {
                                            if (!pf_l1_roce_done_ && pf_layer_active_[0]) return false;
                                            if (pf_paired_c1_active_ && !pf_c1_l1_roce_done_) return false;
                                        }
                                        return true;
                                    });
                                    if (pf_stopping_) return;
                                    const bool cancelled =
                                        pf_cancel_.load(std::memory_order_acquire) || (pf_gen_.layer[li] != seen_gen);
                                    const bool l1_bad =
                                        (li == 1 && !cur_is_c1) && layers_[0].active && layers_[0].reader &&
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
                        } else if (cur_decode_compact && layers_[li].is_packed4k && tp_policy_.compact_engram && cluster_) {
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
                                               pf_gen_.layer[li] != seen_gen;
                                    });
                                    if (pf_stopping_) return;
                                    if (!pf_layer_[0].ready || !pf_layer_[0].ok ||
                                        pf_cancel_.load(std::memory_order_acquire) || pf_gen_.layer[li] != seen_gen) {
                                        ok = false;
                                    }
                                }
                                if (ok) {
                                    const size_t total_expected =
                                        static_cast<size_t>(cur_M) * ds41::runtime::kEngramRowsPerLayer;
                                    ok = cluster_->hypercube_allgather_compact_268b(
                                        pf_scratch_[li].decode_compact_tx.data(),
                                        local_own_cnt,
                                        total_expected,
                                        pf_raw_buf_[li].data(),
                                        /*from_bg_thread=*/true);
                                    did_bg_roce = ok;
                                }
                            }
                        } else {
                            const int64_t* cur_toks4 = cur_is_c1 ? p32k_c1_toks4_.data() : batch_toks4_.data();
                            ok = prepare_local_rows_from_toks4(
                                li, cur_toks4, cur_M, pf_buf_[li], pf_scratch_[li], pool_for(li),
                                hits, misses, defer_commit, l1_submit_cb, l1_submit_ctx);
                            if (li == 0 && !cur_is_c1) {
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
                                               pf_gen_.layer[li] != seen_gen;
                                    });
                                    if (pf_stopping_) return;
                                    if (!pf_layer_[0].ready || !pf_layer_[0].ok ||
                                        pf_cancel_.load(std::memory_order_acquire) || pf_gen_.layer[li] != seen_gen) {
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
                            ok && defer_commit && !cur_rows_ready && !committed && !pf_scratch_[li].cache_res.misses.empty();
                    }
                }
            }
            if (l1_submit_cb) notify_l1_nvme_submitted();

            {
                std::lock_guard<std::mutex> lk(pf_mu_);
                pf_layer_[li].ok = ok;
                pf_layer_[li].gathered = did_bg_roce;
                pf_layer_[li].sparse_a2a = used_sparse;
                pf_layer_[li].raw_gpu_dequant = used_raw_gpu;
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
                    if (cur_is_c1) {
                        pf_c1_l1_roce_done_ = true;
                    }
                } else if (!cur_is_c1) {
                    pf_l14_roce_done_ = true;
                }
                if (need_deferred_commit && !cur_is_c1 && p32k_c1_eager_mode_ &&
                    pf_c1_pending_[li] && pf_c1_gen_[li] != seen_c1_gen) {
                    c0_held_commit = true;
                    need_deferred_commit = false;
                }
                if (!need_deferred_commit && !c0_held_commit) {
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
        const bool use_c1 = p32k_c1_armed_ && (p32k_c1_phase_[li] == 1);
        const bool use_c1_buf = use_c1 && p32k_c1_eager_mode_;
        const int cur_M = use_c1 ? p32k_c1_M_ : pf_M_;
        const auto& cur_slots = use_c1 ? p32k_c1_slots_ : batch_slots_;
        const auto& cur_pos   = use_c1 ? p32k_c1_positions_ : batch_positions_;
        const auto& cur_toks  = use_c1 ? p32k_c1_tokens_ : batch_tokens_;
        const bool cur_has_tok = use_c1 ? p32k_c1_has_tokens_ : batch_has_tokens_;
        if (cur_M <= 0 || mc <= 0 || !h_slot_ids || !h_positions) return false;
        const int m0 = (use_c1_buf ? pf_c1_layer_[li] : pf_layer_[li]).next_m0;
        if (m0 < 0 || m0 + mc > cur_M) return false;
        if (std::memcmp(h_slot_ids, cur_slots.data() + m0, static_cast<size_t>(mc) * sizeof(int32_t)) != 0) {
            return false;
        }
        if (std::memcmp(h_positions, cur_pos.data() + m0, static_cast<size_t>(mc) * sizeof(int32_t)) != 0) {
            return false;
        }
        if (h_token_ids) {
            if (!cur_has_tok) return false;
            if (std::memcmp(h_token_ids, cur_toks.data() + m0, static_cast<size_t>(mc) * sizeof(int32_t)) != 0) {
                return false;
            }
        } else if (cur_has_tok) {
            return false;
        }
        return true;
    }

    ds41::runtime::EngramFetchStatus fetch_rows_impl(
        int layer_id,
        const int32_t* h_slot_ids,
        const int32_t* h_token_ids,
        const int32_t* h_positions,
        int mc,
        __nv_bfloat16* d_engram_rows_bf16,
        cudaStream_t stream,
        int caller_sp_row_off = -1,
        int caller_sp_rows = -1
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

        if (series_.thread.joinable()) {
            const auto st = fetch_series_rows(li, h_slot_ids[0], h_positions[0], mc, d_engram_rows_bf16, stream, prof);
            if (st != ds41::runtime::EngramFetchStatus::ABSENT) return st;
            finish_series();
        }

        // Fast path: consume async parallel-prefetched full-batch buffer!
        // On decode (M <= 96, both layers active), L1 waits for BOTH L1 & L14 local NVMe and fuses
        // [L1 | L14] into ONE SINGLE `hypercube_gather_disjoint_bf16` call (halving RoCE round-trips
        // and cross-rank NVMe tail skew!). Prefill (M > 96) stays per-layer so L14 overlaps L2..L13.
        if (pf_thread_started_ && matches_prefetched_chunk(li, h_slot_ids, h_token_ids, h_positions, mc)) {
            const bool use_c1 = p32k_c1_armed_ && (p32k_c1_phase_[li] == 1);
            const bool use_c1_buf = use_c1 && p32k_c1_eager_mode_;
            PrefetchLayerState& layer_st = use_c1_buf ? pf_c1_layer_[li] : pf_layer_[li];
            bool& layer_active_flag = use_c1_buf ? pf_c1_layer_active_[li] : pf_layer_active_[li];
            PinnedHostBuf<uint8_t>& cur_raw_buf = use_c1_buf ? pf_c1_raw_buf_[li] : pf_raw_buf_[li];
            PinnedHostBuf<__nv_bfloat16>& cur_bf16_buf = use_c1_buf ? pf_c1_buf_[li] : pf_buf_[li];
            cudaEvent_t& cur_h2d_ev = use_c1_buf ? pf_c1_h2d_ev_[li] : pf_h2d_ev_[li];
            H2dFenceState& cur_h2d_rec = use_c1_buf ? pf_c1_h2d_ev_recorded_[li] : pf_h2d_ev_recorded_[li];
            cudaStream_t& cur_h2d_stream = use_c1_buf ? pf_c1_h2d_stream_[li] : pf_h2d_stream_[li];
            const int cur_M = use_c1 ? p32k_c1_M_ : pf_M_;
            const bool cur_pp_ab = use_c1 ? true : pf_pp_ab_split_;
            const int cur_pp_ma = use_c1 ? p32k_c1_ma_ : pf_pp_ma_;
            const int m0 = layer_st.next_m0;
            const size_t full_elems = static_cast<size_t>(cur_M) * ds41::runtime::kEngramFlatDim;
            const bool sp_quarter_active =
                ls.is_packed4k &&
                tp_policy_.sp_prefill &&
                cluster_ != nullptr &&
                cluster_->is_active() &&
                cluster_->sp_prefill_enabled() &&
                !pf_fused_decode_ &&
                cur_M >= sp_min_m_;
            const ds41::runtime::SpEngramRows layout{cur_M, cur_pp_ab ? cur_pp_ma : 0, world_size_};
            const int sp_rows = sp_quarter_active ? layout.rows(rank_) : cur_M;

            if (!layer_st.consumed) {
                if (li == 0 && !use_c1_buf && pf_fused_decode_ && !pf_layer_[1].consumed) {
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
                        pf_cv_.wait(lk, [&]() { return layer_st.ready || !layer_active_flag; });
                        layer_ok = layer_st.ready && layer_st.ok;
                        already_gathered = layer_st.gathered;
                        layer_sparse = layer_st.sparse_a2a;
                        layer_raw_gpu = layer_st.raw_gpu_dequant;
                        local_own_cnt = layer_st.sparse_local_own_count;
                        if (prof) prof->engram_draft_hits[li] += layer_st.draft_hits;
                        hits = layer_st.cache_hits;
                        misses = layer_st.cache_misses;
                        layer_lock_ms = layer_st.lock_ms;
                        layer_deq_ms = layer_st.deq_ms;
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
                                    /*from_bg_thread=*/false, prof ? &rx_deq_ns : nullptr, use_c1_buf)) {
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
                                    cur_raw_buf.data(),
                                    /*from_bg_thread=*/false)) {
                                return ds41::runtime::EngramFetchStatus::ERROR;
                            }
                        } else {
                            __nv_bfloat16* layer_base = pf_fused_decode_
                                ? (pf_fused_buf_.data() + static_cast<size_t>(li) * full_elems)
                                : cur_bf16_buf.data();
                            const bool gather_ok = (sp_quarter_active && !cur_pp_ab)
                                ? cluster_->hypercube_reducescatter_disjoint_bf16(
                                      layer_base,
                                      padded_rows(cur_M) * ds41::runtime::kEngramFlatDim)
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
                    layer_st.gathered = true;
                    layer_st.consumed = true;
                }
            }

            // Pass 11A / 14B / 15M / 18B: 1-shot contiguous async H2D of ONLY needed rows!
            const bool layer_sparse = layer_st.sparse_a2a;
            const bool layer_raw_gpu = layer_st.raw_gpu_dequant;
            const __nv_bfloat16* layer_base = pf_fused_decode_
                ? (pf_fused_buf_.data() + static_cast<size_t>(li) * full_elems)
                : cur_bf16_buf.data();
            int eff_sp_row_off = 0;
            int eff_sp_rows    = sp_rows;
            size_t sparse_buf_row_base = 0u;
            if (sp_quarter_active) {
                // Fail-closed A/B-split vs unsplit Block-SP ownership guard:
                // Under `layer_sparse == true`, the sparse A2A buffer holds ONLY the rank's A/B-split
                // half shares when `layout.ma > 0` (or unsplit shares when `layout.ma == 0`).
                // Never silently return READY with `sp_plan.skip == true` or partial/stale rows when
                // the caller's `(sp_row_off, sp_rows)` or block geometry contradicts `layout.window(m0, rank_)`.
                constexpr int kEngramDedupBlockCap = 2304;
                const bool caller_is_unsplit = ds41::runtime::engram_caller_is_unsplit(
                    layout, m0, mc, kEngramDedupBlockCap, ds41::runtime::env_engram_sp_grid());
                if (caller_is_unsplit && layer_sparse) {
                    std::fprintf(stderr,
                        "[ds41_engram] FAIL-CLOSED ownership desync rank=%d layer=%d M=%d ma=%d m0=%d mc=%d: "
                        "unsplit Block-SP caller contradicts sparse A/B-split layout\n",
                        rank_, layer_id, cur_M, layout.ma, m0, mc);
                    return ds41::runtime::EngramFetchStatus::ERROR;
                }
                const auto own = (caller_is_unsplit ? ds41::runtime::SpEngramRows{cur_M, 0, world_size_} : layout)
                                     .window(m0, rank_);
                eff_sp_row_off = own.first;
                eff_sp_rows    = own.rows;
                sparse_buf_row_base = static_cast<size_t>(own.buf_first);
                if (caller_sp_row_off >= 0 && caller_sp_rows >= 0 &&
                    (caller_sp_row_off != eff_sp_row_off || caller_sp_rows != eff_sp_rows)) {
                    if (layer_sparse) {
                        std::fprintf(stderr,
                            "[ds41_engram] FAIL-CLOSED ownership desync rank=%d layer=%d M=%d ma=%d m0=%d mc=%d: "
                            "caller=(%d,%d) != layout=(%d,%d)\n",
                            rank_, layer_id, cur_M, layout.ma, m0, mc,
                            caller_sp_row_off, caller_sp_rows, eff_sp_row_off, eff_sp_rows);
                        return ds41::runtime::EngramFetchStatus::ERROR;
                    }
                    eff_sp_row_off = caller_sp_row_off;
                    eff_sp_rows    = caller_sp_rows;
                }
            }
            const ds41::runtime::SpEngramChunkPlan sp_plan =
                ds41::runtime::plan_sp_engram_chunk(m0, mc, sp_quarter_active, eff_sp_row_off, eff_sp_rows);
            if (sp_quarter_active && layer_sparse) {
                if (caller_sp_row_off >= 0 && caller_sp_rows >= 0) {
                    const ds41::runtime::SpEngramChunkPlan caller_plan =
                        ds41::runtime::plan_sp_engram_chunk(m0, mc, true, caller_sp_row_off, caller_sp_rows);
                    if (sp_plan.skip && !caller_plan.skip) {
                        std::fprintf(stderr,
                            "[ds41_engram] FAIL-CLOSED silent skip desync rank=%d layer=%d m0=%d mc=%d\n",
                            rank_, layer_id, m0, mc);
                        return ds41::runtime::EngramFetchStatus::ERROR;
                    }
                }
                if (!sp_plan.skip) {
                    const size_t local_q_end =
                        sparse_buf_row_base + static_cast<size_t>(sp_plan.run_lo - eff_sp_row_off) +
                        static_cast<size_t>(sp_plan.run_mc);
                    if (sp_plan.run_lo < eff_sp_row_off || local_q_end > static_cast<size_t>(sp_rows)) {
                        std::fprintf(stderr,
                            "[ds41_engram] FAIL-CLOSED sparse bounds violation rank=%d layer=%d M=%d ma=%d "
                            "m0=%d mc=%d run=[%d,%d) eff=[%d,%d) sp_rows=%d\n",
                            rank_, layer_id, cur_M, layout.ma, m0, mc,
                            sp_plan.run_lo, sp_plan.run_hi, eff_sp_row_off, eff_sp_row_off + eff_sp_rows, sp_rows);
                        return ds41::runtime::EngramFetchStatus::ERROR;
                    }
                }
            }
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
                            cur_raw_buf.data() +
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
                                cur_h2d_ev, cur_h2d_rec, cur_h2d_stream, stream, "pf_h2d_raw")) {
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
                                cur_h2d_ev, cur_h2d_rec, cur_h2d_stream, stream, "pf_h2d")) {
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
                    const uint8_t* src_raw =
                        cur_raw_buf.data() +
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
                            cur_h2d_ev, cur_h2d_rec, cur_h2d_stream, stream, "pf_h2d_dec_raw")) {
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
                            cur_h2d_ev, cur_h2d_rec, cur_h2d_stream, stream, "pf_h2d")) {
                        return ds41::runtime::EngramFetchStatus::ERROR;
                    }
                }
                if (prof) {
                    prof->engram_h2d_ms += StepProfileStats::ms_since(th);
                }
            }
            layer_st.next_m0 = m0 + mc;

            // Streamed 2x16K Paired Engram: as soon as Chunk 0 finishes B1 H2D on layer `li`,
            // transition to Chunk 1! With DS41_ENGRAM_P32K_DOUBLE_BUF=1, Chunk 1 is ALREADY
            // running/ready in its disjoint `pf_c1_*` slab -> zero wait & zero relaunch!
            if (p32k_c1_armed_ && p32k_c1_phase_[li] == 0 && pf_layer_[li].next_m0 == pf_M_) {
                if (p32k_c1_eager_mode_) {
                    {
                        std::lock_guard<std::mutex> lk(pf_mu_);
                        p32k_c1_phase_[li] = 1;
                    }
                    return ds41::runtime::EngramFetchStatus::READY;
                }
                {
                    std::unique_lock<std::mutex> lk(pf_mu_);
                    pf_cv_.wait(lk, [&]() { return !pf_layer_active_[li] || pf_stopping_; });
                    if (!pf_stopping_) {
                        p32k_c1_phase_[li] = 1;
                        pf_layer_[li] = PrefetchLayerState{};
                        pf_layer_active_[li] = true;
                        // P0-5: Single strictly monotonic allocator prevents collision with next joint publication!
                        (void)pf_gen_.publish_layer(li);
                    }
                }
                pf_cv_.notify_all();
                return ds41::runtime::EngramFetchStatus::READY;
            }

            // Pass 18B: Multi-Chunk Engram Lookahead Prefetch (32K-128K)!
            // Once final chunk of this step finishes Layer 14 H2D, kick off next chunk's L1+L14 NVMe!
            if (li == 1 && layer_st.next_m0 == cur_M &&
                (!p32k_c1_armed_ || p32k_c1_phase_[1] == 1) &&
                la_armed_ && !la_launched_ && la_M_ > 0) {
                launch_armed_lookahead_now();
            }
            return ds41::runtime::EngramFetchStatus::READY;
        }

        // Synchronous fallback path (e.g. direct call without start_prefetch_for_batch)
        wait_prefetch_idle();
        if (stall_log_ && li == 0) stall_.begin_batch(apst_keepalive_.clock(), ds41::engram_stall::now_ns());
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
    // Track EVENT vs STREAM_ONLY explicitly: if cudaEventRecord fails, the event handle
    // may still hold completion of an *earlier* transfer, so wait_h2d_event_safe must
    // skip cudaEventSynchronize(ev) and require a successful cudaStreamSynchronize(last_stream).
    enum class H2dFenceState : uint8_t {
        NONE = 0,
        EVENT = 1,
        STREAM_ONLY = 2,
    };

    bool wait_h2d_event_safe(
        cudaEvent_t ev,
        H2dFenceState& fence_state,
        cudaStream_t& last_stream,
        const char* tag
    ) noexcept {
        if (fence_state == H2dFenceState::NONE) return true;
        cudaError_t err = cudaErrorInvalidValue;
        if (fence_state == H2dFenceState::EVENT && ev != nullptr) {
            err = cudaEventSynchronize(ev);
            if (err != cudaSuccess) {
                const cudaError_t serr = cudaStreamSynchronize(last_stream);
                if (serr == cudaSuccess) {
                    err = cudaSuccess;
                }
            }
        } else {
            // STREAM_ONLY (or missing event): never trust a potentially stale event completion.
            err = cudaStreamSynchronize(last_stream);
        }
        if (err != cudaSuccess) {
            std::fprintf(stderr,
                "[ds41_engine] rank=%d FATAL: Engram H2D wait failed (%s): %s\n",
                rank_, tag, cudaGetErrorString(err));
            // Audit #4 P1: Do NOT call cluster_->mark_poisoned() from prefetch worker threads;
            // caller on the engine owner thread checks `layer_ok == false` and poisons once safely.
            return false;
        }
        fence_state = H2dFenceState::NONE;
        last_stream = nullptr;
        return true;
    }

    bool record_h2d_event_safe(
        cudaEvent_t ev,
        H2dFenceState& fence_state,
        cudaStream_t& last_stream,
        cudaStream_t stream,
        const char* tag
    ) noexcept {
        if (fence_state == H2dFenceState::STREAM_ONLY && last_stream != stream) {
            // Unwaited stream-only fence on a different stream: do not overwrite it.
            std::fprintf(stderr,
                "[ds41_engine] rank=%d FATAL: Engram H2D record rejected while prior stream-only fence pending (%s)\n",
                rank_, tag);
            if (world_size_ > 1 && cluster_) cluster_->mark_poisoned();
            return false;
        }
        if (ev != nullptr) {
            const cudaError_t err = cudaEventRecord(ev, stream);
            if (err == cudaSuccess) {
                fence_state = H2dFenceState::EVENT;
                last_stream = stream;
                return true;
            }
            // Never call cudaStreamSynchronize(stream) here: callers inside distributed
            // forward/split-graph paths must unwind into ForwardStreamDrainGuard so
            // abort_transport() runs before draining the stream. Mark STREAM_ONLY so
            // wait_h2d_event_safe will never accept a stale earlier event completion.
            fence_state = H2dFenceState::STREAM_ONLY;
            last_stream = stream;
            std::fprintf(stderr,
                "[ds41_engine] rank=%d FATAL: Engram cudaEventRecord failed (%s): %s\n",
                rank_, tag, cudaGetErrorString(err));
            if (world_size_ > 1 && cluster_) cluster_->mark_poisoned();
            return false;
        }
        fence_state = H2dFenceState::STREAM_ONLY;
        last_stream = stream;
        std::fprintf(stderr,
            "[ds41_engine] rank=%d FATAL: Engram H2D event missing (%s)\n",
            rank_, tag);
        if (world_size_ > 1 && cluster_) cluster_->mark_poisoned();
        return false;
    }

    // Pass 18B: Launches armed next-chunk Engram lookahead prefetch immediately after L14 H2D!
    // Uses exact pre-built `la_toks4_` (safe against concurrent slot_history_ untouched until next chunk)
    // and relies on `wait_h2d_event_safe(pf_h2d_ev_[li])` inside `prefetch_thread_loop` before reusing
    // `pf_buf_[li]` / `pf_raw_buf_[li]`.
    void launch_armed_lookahead_now() noexcept {
        if (!la_armed_ || la_launched_ || la_M_ <= 0 || !pf_thread_started_) return;
        wait_prefetch_idle();
        batch_slots_.swap(la_slots_);
        batch_tokens_.swap(la_tokens_);
        batch_positions_.swap(la_positions_);
        batch_toks4_.swap(la_toks4_);
        batch_has_tokens_ = true;
        const bool la_any_sparse =
            is_sp_sparse_a2a_eligible(0, la_M_, false) || is_sp_sparse_a2a_eligible(1, la_M_, false);
        const bool la_decode_compact =
            decode_compact_roce_enabled_ &&
            gpu_dequant_enabled_ &&
            !la_any_sparse &&
            ds41::engram_dpf::can_use_compact_roce_m(la_M_, sp_min_m_) &&
            tp_policy_.compact_engram &&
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
            pf_lookahead_job_ = true;
            pf_commit_early_ = la_other_prompt_;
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
            p32k_c1_armed_ = false;
            p32k_c1_eager_mode_ = false;
            p32k_c1_phase_ = {{0, 0}};
            pf_paired_c1_active_ = false;
            pf_c1_pending_ = {{false, false}};
            pf_c1_l1_nvme_done_ = false;
            pf_c1_l1_roce_done_ = false;
            pf_l14_roce_done_ = false;
            (void)pf_gen_.publish_both();
        }
        la_launched_ = true;
        pf_cv_.notify_all();
    }

    int rank_ = 0;
    int world_size_ = 1;
    int tp1_ahead_ = ds41::tp1_lm::engram_ahead_from_env();
    int l14_idle_readers_ = 0; // DS41_TP1_ENGRAM_IDLE
    std::pair<size_t, size_t> l14_part_{0u, 1u}; // this read is number .first of .second that layer 14 waits for
    ds41::tp::TpFeaturePolicy tp_policy_{};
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
    bool p32k_double_buf_enabled_ = ds41::engram_p32k_dbuf::env_enabled();
    bool lookahead_enabled_ = ds41::engram::engram_lookahead_enabled_from_env();
    bool par_cache_enabled_ = ds41::engram::engram_par_cache_enabled_from_env();
    bool direct_dst_enabled_ = ds41::engram::engram_direct_dst_enabled_from_env();
    int  sp_min_m_ = ds41::prefix_resume::kSpMinRows; // init() reads the limit of its world size
    bool coalesce_enabled_ = ds41::engram::engram_coalesce_enabled_from_env();
    uint32_t coalesce_gap_pages_ = ds41::engram::engram_coalesce_gap_pages_from_env();
    ClusterMesh* cluster_ = nullptr;
    const std::vector<std::vector<int32_t>>* slot_history_ = nullptr;
    StepProfileStats* prof_ = nullptr;
    std::atomic<bool> prof_active_{false};

    std::array<LayerStore, 2> layers_{};
    ds41::engram::EngramApstKeepalive apst_keepalive_;
    const bool stall_log_ = ds41::explicit_opt_in("DS41_ENGRAM_STALL_LOG");
    ds41::engram_stall::PrefillWaits prefill_waits_;
    ds41::engram_stall::Recorder stall_;
    static_assert(ds41::engram_stall::kMaxSlotIds == ds41::kMaxSlots);
    ds41::engram::EngramHotCache hot_cache_;
    ds41::engram::L14EngramLookaheadScheduler l14_lookahead_;
    ds41::tp2::NvmeArbiter* tp2_arbiter_ = nullptr;
    inline static std::atomic<ds41::tp2::NvmeArbiter*> global_tp2_nvme_arbiter_{nullptr};
    HostWorkerPool engram_pool_l1_{8};
    HostWorkerPool engram_pool_l14_{8};
    HostWorkerPool engram_rx_pool_{4};

    ds41::engram::ExactHash hash_;
    uint64_t primes_[2][ds41::runtime::kEngramRowsPerLayer]{};
    uint64_t offsets_[2][ds41::runtime::kEngramRowsPerLayer]{};
    uint64_t multipliers_[2][ds41::kEngramMaxNgram]{};
    uint16_t dequant_lut_[256][256]{};

    // Per-layer reused scratch buffers (zero contention between parallel L1 & L14 prefetch threads!)
    std::array<LayerScratch, 2> pf_scratch_{};
    std::array<LayerScratch, 2> pf_c1_scratch_{};
    LayerScratch draft_pf_scratch_{};
    LayerScratch draft_pf_scratch_l14_{};
    LayerScratch sync_scratch_{};
    ds41::engram_dpf::StepPrefetchCache step_pf_cache_;
    ds41::engram_dpf::StepPrefetchCache step_pf_cache_l14_;
    // DS41_ENGRAM_DRAFT_PF_INFLIGHT. Null: each draft read is waited for. Used by the layer 1 worker, or by
    // the engine thread while that worker is idle.
    std::unique_ptr<DraftLanes> draft_lanes_;
    std::vector<ds41::engram_dpf::LaneRow> draft_lane_rows_;
    int draft_pf_depth_ = 0; // DS41_ENGRAM_DRAFT_PF_DEPTH, 0 = the shipped caps

    // Pinned host buffers & H2D completion events
    PinnedHostBuf<__nv_bfloat16> h_bf16_rows_;
    cudaEvent_t sync_h2d_ev_ = nullptr;
    H2dFenceState sync_h2d_ev_recorded_ = H2dFenceState::NONE;
    cudaStream_t sync_h2d_stream_ = nullptr;

    std::array<PinnedHostBuf<__nv_bfloat16>, 2> pf_buf_{};
    std::array<PinnedHostBuf<uint8_t>, 2> pf_raw_buf_{};
    std::array<PinnedHostBuf<__nv_bfloat16>, 2> pf_c1_buf_{};
    std::array<PinnedHostBuf<uint8_t>, 2> pf_c1_raw_buf_{};
    uint8_t* d_engram_raw_stage_ = nullptr;
    size_t d_engram_raw_stage_cap_ = 0u;
    PinnedHostBuf<__nv_bfloat16> pf_fused_buf_;
    std::array<cudaEvent_t, 2> pf_h2d_ev_{};
    std::array<H2dFenceState, 2> pf_h2d_ev_recorded_{H2dFenceState::NONE, H2dFenceState::NONE};
    std::array<cudaStream_t, 2> pf_h2d_stream_{};
    std::array<cudaEvent_t, 2> pf_c1_h2d_ev_{};
    std::array<H2dFenceState, 2> pf_c1_h2d_ev_recorded_{H2dFenceState::NONE, H2dFenceState::NONE};
    std::array<cudaStream_t, 2> pf_c1_h2d_stream_{};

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
    bool la_other_prompt_ = false; // armed for the prompt behind the current one
    std::vector<int32_t> la_slots_;
    std::vector<int32_t> la_tokens_;
    std::vector<int32_t> la_positions_;
    std::vector<int64_t> la_toks4_;

    std::mutex pf_mu_;
    std::condition_variable pf_cv_;
    std::array<std::thread, 2> pf_threads_{};
    bool pf_thread_started_ = false;
    bool outer_prefetch_owner_ = false;
    bool pf_stopping_ = false;
    std::array<bool, 2> pf_layer_active_{{false, false}};
    bool pf_l1_nvme_submitted_ = false;
    bool pf_l1_nvme_done_ = false;
    bool pf_l1_roce_done_ = false;
    bool pf_async_roce_ = false;
    bool pf_decode_compact_ = false;
    bool pf_async_prefill_capable_ = false;
    bool pf_lookahead_job_ = false;
    bool pf_commit_early_ = false; // the lookahead job is for another prompt
    int  pf_prefill_roce_mode_ = -1; // 0 = pending arm, +1 = armed bg sparse A2A, -1 = main-thread sync
    std::array<bool, 2> pf_prefill_roce_layer_{{false, false}};
    bool pf_fused_decode_ = false;
    bool pf_fused_alloc_ok_ = false;
    std::atomic<bool> pf_cancel_{false};
    ds41::paired_32k::MonotonicLayerGen pf_gen_{};
    int pf_M_ = 0;
    bool pf_pp_ab_split_ = false;
    int pf_pp_ma_ = 0;
    // Streamed 2x16K Paired Engram Chunk 1 metadata snapshot (<= 0.69 MiB; opt-in double-buffered via DS41_ENGRAM_P32K_DOUBLE_BUF=1).
    bool p32k_c1_armed_ = false;
    bool p32k_c1_eager_mode_ = false;
    bool pf_paired_c1_active_ = false;
    bool pf_c1_l1_nvme_done_ = false;
    bool pf_c1_l1_roce_done_ = false;
    bool pf_l14_roce_done_ = false;
    std::array<bool, 2> pf_c1_layer_active_{{false, false}};
    std::array<bool, 2> pf_c1_pending_{{false, false}};
    std::array<uint64_t, 2> pf_c1_gen_{{0u, 0u}};
    std::array<PrefetchLayerState, 2> pf_c1_layer_{};
    std::array<int, 2> p32k_c1_phase_{{0, 0}};
    int p32k_c1_M_ = 0;
    int p32k_c1_ma_ = 0;
    bool p32k_c1_has_tokens_ = false;
    std::vector<int32_t> p32k_c1_slots_;
    std::vector<int32_t> p32k_c1_tokens_;
    std::vector<int32_t> p32k_c1_positions_;
    std::vector<int64_t> p32k_c1_toks4_;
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
        bool la_armed = false, la_launched = false, la_pp_ab = false, la_other_prompt = false;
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
        std::swap(la_other_prompt_, p.la_other_prompt);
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
        std::swap(pf_lookahead_job_, p.lookahead_job);
        std::swap(pf_l1_nvme_done_, p.l1_nvme);
        std::swap(pf_l1_roce_done_, p.l1_roce);
        std::swap(pf_prefill_roce_layer_, p.roce_layer);
    }
};

