// src/engine/06_cluster_mesh.cuh — ClusterMesh dual-rail RoCE + TCP collective and control transport
#ifndef DS41_ENGINE_TU
#error "src/engine/06_cluster_mesh.cuh must only be included from src/ds41_engine.cu"
#endif
class ClusterMesh {
public:
    static constexpr size_t kRoceBufBytes = 16u * 1024u * 1024u; // 16 MiB MR per link (144 MiB across 3 peers; 1 burst for M<=819, 3 chunks for M=2048!)

    ClusterMesh() = default;
    ~ClusterMesh() { shutdown_and_close(false); }

    ClusterMesh(const ClusterMesh&) = delete;
    ClusterMesh& operator=(const ClusterMesh&) = delete;

    void set_profiler(StepProfileStats* prof) noexcept {
        prof_ = prof;
        prof_active_.store(prof != nullptr && prof->enabled, std::memory_order_relaxed);
    }

    bool init(
        int rank,
        int world_size,
        int num_bound_layers,
        const char* peers_csv,
        const char* verbs_csv
    ) {
        shutdown_and_close(false);
        worker_wire_sp_.reserve(static_cast<size_t>(ds41::runtime::kMaxPrefillBatch));
        rank_ = rank;
        world_size_ = world_size;
        tp_policy_ = ds41::tp::tp_feature_policy(world_size);
        poisoned_ = false;
        ring_fault_logged_ = false;
        worker_shutdown_ = false;
        tcp_barrier_needed_ = false;
        ring4_peers_wired_fabric_ = false;
        worker_evict_vmm_tx_id_ = 0u;
        worker_kv_vmm_last_tx_id_ = 0u;
        tcp_sync_deadline_ = {};
        worker_clean_shutdown_ = false;
        engram_seq_ = 0x70000000u;
        rabenseifner_enabled_ = true;
        if (const char* er = std::getenv("DS41_AR_RABENSEIFNER")) {
            rabenseifner_enabled_ = (std::atoi(er) != 0);
        }
        ar_bf16_ag_enabled_ = true;
        if (const char* eb = std::getenv("DS41_AR_BF16_AG")) {
            ar_bf16_ag_enabled_ = (std::atoi(eb) != 0);
        }
        decode_rsag_enabled_ = true;
        if (const char* ed = std::getenv("DS41_AR_DECODE_RSAG")) {
            decode_rsag_enabled_ = (std::atoi(ed) != 0);
        }
        rsbal_enabled_ = true;
        if (const char* erb = std::getenv("DS41_AR_RSBAL")) {
            rsbal_enabled_ = (std::atoi(erb) != 0);
        }
        decode_rsag_min_ = ds41::comm::decode_rsag_min_bytes(
            world_size, std::getenv("DS41_DECODE_RSAG_MIN_BYTES"), std::getenv("DS41_AR_DECODE_RSAG_MIN_BYTES"),
            std::getenv("DS41_DECODE_RSAG_MIN_BYTES_ATTN"));
        // When Direct 2-Round Decode RS+AG is enabled, Rabenseifner takes M >= 128 (prefill);
        // when DS41_AR_DECODE_RSAG=0, Rabenseifner drops all the way down to M >= 16 so C8 & C16 still get 1.125*S!
        rabenseifner_min_elems_ = (decode_rsag_enabled_ ? 128u : 16u) * 5120u;
        if (const char* erm = std::getenv("DS41_AR_RABENSEIFNER_MIN_M")) {
            long long parsed = std::atoll(erm);
            if (parsed >= 1LL) {
                rabenseifner_min_elems_ = static_cast<size_t>(parsed) * 5120u;
            }
        }
        ctrl_spin_enabled_ = true;
        if (const char* es = std::getenv("DS41_CTRL_SPIN")) {
            ctrl_spin_enabled_ = (std::atoi(es) != 0);
        }
        // 2000 us active-step spin keeps workers hot across host verify/scheduler gaps
        // while still sleeping in poll(50ms) at 0% CPU whenever the batch goes idle.
        ctrl_spin_us_ = 2000;
        if (const char* eu = std::getenv("DS41_CTRL_SPIN_US")) {
            int parsed = std::atoi(eu);
            if (parsed >= 0 && parsed <= 10000) ctrl_spin_us_ = parsed;
        }
        ctrl_spin_active_ = false;
        rdma_ctrl_enabled_ = tp_policy_.rdma_ctrl && ds41::ctrl::rdma_ctrl_enabled_from_env();
        rdma_tx_seq_ = 0u;
        unacked_rdma_ctrl_ = 0u;
        rdma_ctrl_sync_.reset();
        ctrl_rx_buf_.reset();
        roce_prefill_ctrl_ = ds41::prefill_ctrl::enabled_from_env();
        roce_prefill_burst_logged_ = false;
        multi_pair_cmd_ = ds41::prefill_run::enabled_from_env();
        multi_pair_logged_ = false;
        pair_run_tx_.reset();
        pair_run_rx_.reset();
        profile_skew_ = false;
        if (const char* ep = std::getenv("DS41_PROFILE_SKEW")) {
            profile_skew_ = (std::atoi(ep) != 0);
        }
        ring_direct_enabled_ = tp_policy_.gpu_ring;
        if (const char* erd = std::getenv("DS41_RING_DIRECT")) {
            ring_direct_enabled_ = (std::atoi(erd) != 0) && tp_policy_.gpu_ring;
        }
        ring_max_elems_ = 1024u * 5120u; // Default M <= 1024 (covers decode + BINV=1 C8/C16 batched prefill M<=1024 on Direct-MR Ring!)
        if (const char* erm = std::getenv("DS41_RING_DIRECT_MAX_M")) {
            long long parsed = std::atoll(erm);
            if (parsed >= 1LL) {
                ring_max_elems_ = static_cast<size_t>(parsed) * 5120u;
            }
        }
        // Three ranks run it over the host links when the GPU ring is off. That still sends a third of what
        // two all-reduces of every row per layer would.
        sp_prefill_enabled_ = tp_policy_.sp_prefill;
        if (const char* esp = std::getenv("DS41_SP_PREFILL")) {
            sp_prefill_enabled_ = (std::atoi(esp) != 0) && tp_policy_.sp_prefill;
        }
        sp_w2_overlap_enabled_ = sp_prefill_enabled_;
        if (const char* esw = std::getenv("DS41_SP_W2_OVERLAP")) {
            sp_w2_overlap_enabled_ = sp_prefill_enabled_ && (std::atoi(esw) != 0);
        }
        ring_zero_copy_enabled_ = ring_direct_enabled_;
        if (const char* ezc = std::getenv("DS41_RING_ZERO_COPY")) {
            ring_zero_copy_enabled_ = ring_direct_enabled_ && (std::atoi(ezc) != 0);
        }
        // Native 4-Wave Cut-Through Wormhole RoCE (default ON when Direct-MR Ring is active;
        // clean opt-out via DS41_WORMHOLE_ROCE=0!).
        wormhole_roce_enabled_ =
            ring_direct_enabled_ && ring_zero_copy_enabled_ &&
            tp_policy_.wormhole &&
            ds41::wormhole::wormhole_roce_default_on_from_str(std::getenv("DS41_WORMHOLE_ROCE"));
        // Pass 17D-A/B/C: Direct-MR 1-Wave (`wo_b`, `LPT-1K`) + Direct-MR QKV AG (`DS41_DECODE_DIRECT_MR`, default 1)
        // and Wave-Major LPT-1K + 2-Wave Wormhole (`DS41_LPT_WORMHOLE`, default 1 for M=9..32).
        decode_direct_mr_enabled_ =
            ring_direct_enabled_ && ring_zero_copy_enabled_ &&
            tp_policy_.direct_mr &&
            ds41::wormhole::wormhole_roce_default_on_from_str(std::getenv("DS41_DECODE_DIRECT_MR"));
        lpt_wormhole_2wave_enabled_ =
            wormhole_roce_enabled_ &&
            (ds41::wormhole::wormhole_roce_default_on_from_str(std::getenv("DS41_LPT_WORMHOLE")) ||
             ds41::wormhole::lpt_wormhole_asym_env() || ds41::wormhole::c1_rdma_stripe_env());
        // WH-10: Opt-in registered-buffer Direct-MR RoCE broadcast for Vision BF16 features
        // (default OFF for clean A/B; separates startup availability from runtime health).
        // The topology is not known yet: exchange_and_agree_capabilities() picks the switch that counts.
        vision_roce_bcast_requested_ = ds41::vision_roce::env_vision_roce_mesh(world_size_);
        ring4_vision_roce_requested_ = ds41::vision_roce::env_ring4_vision_roce();
        vision_roce_bcast_enabled_ =
            (vision_roce_bcast_requested_ || ring4_vision_roce_requested_) &&
            ring_direct_enabled_ && ring_zero_copy_enabled_ &&
            tp_policy_.vision_roce_bcast;
        ring_prefill_rs_enabled_ = ring_direct_enabled_ && sp_prefill_enabled_;
        if (const char* eprs = std::getenv("DS41_RING_PREFILL_RS")) {
            ring_prefill_rs_enabled_ = ring_direct_enabled_ && sp_prefill_enabled_ && (std::atoi(eprs) != 0);
        }
        ring4_paired_rs_enabled_ = false; // Decided once the transport is up and the ranks agree on it
        cdfp16_rs_enabled_ = false; // Opt-in via DS41_CDFP16_RS=1 (12MiB ring chunks add R2 sync overhead vs raw FP32 RS)
        if (const char* ecdf = std::getenv("DS41_CDFP16_RS"); ecdf && ecdf[0] != '\0') {
            cdfp16_rs_enabled_ = ring_prefill_rs_enabled_ && tp_policy_.joint_w2 && (std::atoi(ecdf) != 0);
        }
        // Fused Direct-MR Piggyback Certified 0-ULP CDFP-16 W2 (opt-in DS41_W2_DIRECT_MR_CDFP16=1).
        w2_direct_mr_cdfp16_enabled_ =
            ring_direct_enabled_ && ring_zero_copy_enabled_ && ring_prefill_rs_enabled_ &&
            !cdfp16_rs_enabled_ && tp_policy_.joint_w2 &&
            ds41::prefill_p16l::env_w2_direct_mr_cdfp16();
        cdfp16_rs_min_elems_ = ds41::cdfp16::kMinElemsPerRankDefault;
        if (const char* ecmin = std::getenv("DS41_CDFP16_RS_MIN_ELEMS"); ecmin && ecmin[0] != '\0') {
            char* end = nullptr;
            unsigned long long parsed = std::strtoull(ecmin, &end, 10);
            if (end != ecmin && *end == '\0' && parsed >= 32ull) {
                cdfp16_rs_min_elems_ = static_cast<size_t>(parsed);
            }
        }
        ring_decode_ag_enabled_ = ring_direct_enabled_;
        if (const char* erda = std::getenv("DS41_RING_DECODE_AG")) {
            ring_decode_ag_enabled_ = ring_direct_enabled_ && (std::atoi(erda) != 0);
        }
        dspark_ring_graph_enabled_ = ring_direct_enabled_;
        if (const char* edrg = std::getenv("DS41_DSPARK_RING_GRAPH")) {
            dspark_ring_graph_enabled_ = ring_direct_enabled_ && (std::atoi(edrg) != 0);
        }
        ring_prefill_ag_enabled_ = ring_direct_enabled_;
        if (const char* epag = std::getenv("DS41_RING_PREFILL_AG")) {
            ring_prefill_ag_enabled_ = ring_direct_enabled_ && (std::atoi(epag) != 0);
        }
        ring_wait_l2pf_enabled_ = ring_direct_enabled_;
        if (const char* ewl2 = std::getenv("DS41_RING_WAIT_L2PF")) {
            ring_wait_l2pf_enabled_ = ring_direct_enabled_ && (std::atoi(ewl2) != 0);
        }
        ring_wait_l2pf_after_r1_ = ring_wait_l2pf_enabled_ &&
            ds41::comm::ring_wait_l2pf_after_r1(world_size, std::getenv("DS41_RING_WAIT_L2PF_AFTER_R1"));
        if (ring_wait_l2pf_after_r1_) {
            std::fprintf(stderr, "[ds41_engine] rank=%d DS41_RING_WAIT_L2PF_AFTER_R1=1: the MoE wait prefetches after round 1\n", rank);
        }
        ring_rsbal_min_bytes_ = ds41::comm::GpuDirectRingProxy::parse_rsbal_min_bytes_env(world_size);
        ring_pairwise_min_bytes_ = ds41::comm::GpuDirectRingProxy::parse_pairwise_min_bytes_env();
        ring_1cta_policy_        = ds41::comm::ring_1cta_policy_from_env();
        roce_chunk_bytes_ = std::min<size_t>(12u * 1024u * 1024u, kRoceBufBytes); // 12 MiB 1-chunk ring slots!
        if (const char* eck = std::getenv("DS41_ROCE_CHUNK_KB"); eck && eck[0] != '\0') {
            char* end = nullptr;
            unsigned long long kb = std::strtoull(eck, &end, 10);
            if (end != eck && *end == '\0' && kb >= 64ull) {
                if (kb > 16384ull) kb = 16384ull;
                roce_chunk_bytes_ = std::min(static_cast<size_t>(kb) * 1024u, kRoceBufBytes);
            }
        }
        if (const char* ecb = std::getenv("DS41_RING_CHUNK_BYTES"); ecb && ecb[0] != '\0') {
            char* end = nullptr;
            unsigned long long bytes = std::strtoull(ecb, &end, 10);
            if (end != ecb && *end == '\0' && bytes >= 65536ull) {
                roce_chunk_bytes_ = std::min(static_cast<size_t>(bytes), kRoceBufBytes);
            }
        }
        ring4_ag_ = {}; // read once the transport has reported a ring4
        ring4_opt_ = {};
        tp3_ag_chunk_bytes_ = ds41::comm::tp3_ag_chunk_bytes(world_size, std::getenv("DS41_TP3_AG_CHUNK_KB"));
        if (tp3_ag_chunk_bytes_ != 0u) {
            std::fprintf(stderr, "[ds41_engine] rank=%d DS41_TP3_AG_CHUNK_KB=%zu: long prefill all-gathers run in equal rounds of at most this size\n",
                         rank, tp3_ag_chunk_bytes_ / 1024u);
        }
        w2_comm_blocks_ = 8; // (GB10 receipt): 8 comm_stream_ CTAs matching 8 reserved SMs -> 100% overlap!
        w2_comm_blocks_env_set_ = false;
        if (const char* ew2 = std::getenv("DS41_W2_COMM_BLOCKS"); ew2 && ew2[0] != '\0') {
            int parsed = std::atoi(ew2);
            if (parsed >= 1 && parsed <= 48) {
                w2_comm_blocks_ = parsed;
                w2_comm_blocks_env_set_ = true;
            }
        }
        skew_reset();

        if (world_size <= 1) {
            // LocalNoOpComm fast path (W=1): fail closed on invalid rank/world, 0 B RDMA slabs, 0 threads.
            if (world_size != 1 || rank != 0) return false;
            connected_ = true;
            return true;
        }
        if (world_size > ds41::kWorldSize || rank < 0 || rank >= world_size) {
            return false;
        }

        std::vector<PeerEndpoint> peers;
        if (!parse_peers_csv(peers_csv, peers) || static_cast<int>(peers.size()) != world_size) {
            std::fprintf(stderr, "[ds41_engine] rank=%d invalid peers list for world_size=%d\n", rank, world_size);
            return false;
        }
        if (!control_ports_fit(peers[0].port, world_size)) {
            std::fprintf(stderr, "[ds41_engine] rank=%d port %d of rank 0 is too high: ports up to %d above it are used\n",
                         rank, peers[0].port, 100 + world_size - 1);
            return false;
        }

        std::string rail0_dev, rail1_dev;
        int gid0_idx = ds41::comm::kRoceGidDefault;
        int gid1_idx = ds41::comm::kRoceGidDefault;
        bool gid0_explicit = false;
        bool gid1_explicit = false;
        std::string aux_rail0_dev, aux_rail1_dev;
        int aux_gid0_idx = ds41::comm::kRoceGidDefault;
        int aux_gid1_idx = ds41::comm::kRoceGidDefault;
        bool aux_gid0_explicit = false;
        bool aux_gid1_explicit = false;
        bool want_quad_rail = false;
        ds41::comm::Ring3Cabling ring3_cabling; // world_size 3: two devices (rails) per peer
        bool tp3_chain = false;
        bool tp3_switched = false;              // both peers behind one switched port
        if (world_size == 3) {
            std::string verbs_err;
            if (!ds41::comm::ring3_parse_switched(std::getenv(ds41::comm::kTp3SwitchedEnv), tp3_switched, verbs_err) ||
                !ds41::comm::ring3_parse_chain(std::getenv(ds41::comm::kTp3ChainEnv), world_size, tp3_switched,
                                               tp3_chain, verbs_err) ||
                !ds41::comm::ring3_parse_verbs(verbs_csv, tp3_switched, ring3_cabling, verbs_err)) {
                std::fprintf(stderr, "[ds41_engine] rank=%d invalid --verbs: %s\n", rank, verbs_err.c_str());
                return false;
            }
        } else {
            // Optional quad-rail 400G mode on W == 2: 4 comma-separated dev[:gid] tokens
            // ("dev0:gid,dev1:gid,dev2:gid,dev3:gid") split into primary + aux dual-rail links.
            std::vector<std::string> vtoks;
            if (world_size == 2 && verbs_csv && verbs_csv[0] != '\0') {
                std::string s(verbs_csv);
                size_t pos = 0u;
                while (pos <= s.size()) {
                    const size_t comma = s.find(',', pos);
                    std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
                    while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(tok.begin());
                    while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.pop_back();
                    if (!tok.empty()) vtoks.push_back(std::move(tok));
                    if (comma == std::string::npos) break;
                    pos = comma + 1u;
                }
            }
            std::string verbs_err;
            if (world_size == 2 && vtoks.size() == 4u) {
                const std::string primary_csv = vtoks[0] + "," + vtoks[1];
                const std::string aux_csv     = vtoks[2] + "," + vtoks[3];
                if (!parse_verbs_csv(primary_csv.c_str(), rail0_dev, rail1_dev, gid0_idx, gid1_idx,
                                     &gid0_explicit, &gid1_explicit, &verbs_err) ||
                    !parse_verbs_csv(aux_csv.c_str(), aux_rail0_dev, aux_rail1_dev, aux_gid0_idx, aux_gid1_idx,
                                     &aux_gid0_explicit, &aux_gid1_explicit, &verbs_err)) {
                    std::fprintf(stderr, "[ds41_engine] rank=%d invalid --verbs: %s\n", rank, verbs_err.c_str());
                    return false;
                }
                want_quad_rail = !aux_rail0_dev.empty() && !aux_rail1_dev.empty();
            } else {
                if (!parse_verbs_csv(verbs_csv, rail0_dev, rail1_dev, gid0_idx, gid1_idx,
                                     &gid0_explicit, &gid1_explicit, &verbs_err)) {
                    std::fprintf(stderr, "[ds41_engine] rank=%d invalid --verbs: %s\n", rank, verbs_err.c_str());
                    return false;
                }
            }
        }

        const int base_port = peers[0].port;

        const bool sparknet_requested = []() noexcept -> bool {
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
            return ds41::sparknet_bridge::SparknetTransport::requested_by_env();
#else
            const char* sn_map = std::getenv("DS41_SPARKNET_MAP");
            const char* tr_env = std::getenv("DS41_TRANSPORT");
            return (sn_map && sn_map[0] != '\0') ||
                   (tr_env && std::strcmp(tr_env, "sparknet") == 0);
#endif
        }();
        if (world_size == 3 && sparknet_requested) {
            std::fprintf(stderr,
                "[ds41_engine] rank=%d world_size=3 has its own ring transport: unset DS41_SPARKNET_MAP and "
                "DS41_TRANSPORT, and give --verbs one device pair per cable\n", rank);
            return false;
        }
        const CtrlTransport transport = sparknet_requested ? CtrlTransport::Sparknet
                                      : tp3_chain          ? CtrlTransport::Tp3Chain
                                      : tp3_switched       ? CtrlTransport::Tp3Switched : CtrlTransport::Roce;

        // Step 1: Establish Rank-0 <-> Workers TCP control sockets FIRST (with 180s skew tolerance
        // so 81 GiB O_DIRECT pack-load skew across 4 Sparks never trips DualRailRoceLink's 5s TCP retry!)
        // and verify all ranks agree on the transport before entering either backend.
        if (!connect_control_sockets(rank, world_size, peers, base_port, num_bound_layers, transport)) {
            shutdown_and_close(false);
            return false;
        }

#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_requested) {
            if (!ring_direct_enabled_ || !ring_zero_copy_enabled_ ||
                (sp_prefill_enabled_ && !ring_prefill_rs_enabled_) || !ring_prefill_ag_enabled_) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d FATAL: sparknet requires DS41_RING_DIRECT=1, Direct-MR "
                    "(DS41_RING_ZERO_COPY=1), DS41_RING_PREFILL_AG=1, and DS41_RING_PREFILL_RS=1 when SP prefill is on "
                    "(got ring_direct=%d zc=%d sp_pf=%d pf_rs=%d pf_ag=%d)\n",
                    rank_, ring_direct_enabled_ ? 1 : 0, ring_zero_copy_enabled_ ? 1 : 0,
                    sp_prefill_enabled_ ? 1 : 0, ring_prefill_rs_enabled_ ? 1 : 0, ring_prefill_ag_enabled_ ? 1 : 0);
                shutdown_and_close(false);
                return false;
            }
            // A finite deadline per exchange: a rank with another sparknet build must not block the others.
            auto tcp_allgather = [&](const void* local_in, void* out_all, size_t nbytes) -> bool {
                int peer = -1;
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kSparknetStartupExchangeSec);
                if (star_allgather_deadline(rank_, world_size_, rank0_ctrl_fd_, worker_ctrl_fds_.data(),
                                            local_in, out_all, nbytes, deadline, &peer)) {
                    return true;
                }
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d sparknet startup exchange (%zu bytes) with rank %d failed or exceeded %d s\n",
                    rank_, nbytes, peer, kSparknetStartupExchangeSec);
                return false;
            };

            ds41::comm::GpuDirectRingSlabConfig scfg{};
            scfg.rank = rank_;
            scfg.world_size = world_size_;
            scfg.slot_tx_bytes = kRingSlotTxBytes;
            scfg.slot_rx_bytes = kRingSlotRxBytes;
            scfg.slot_aux_bytes = kRingSlotAuxBytes;
            scfg.gpu_device_id = 0;
            scfg.host_numa_id = 0;
            scfg.prefer_cu_mem_host_numa = true;
            scfg.allow_cuda_mapped_fallback = true;
            scfg.allow_posix_fallback = false;

            int ring_pin_cpu = -1;
            if (const char* erp = std::getenv("DS41_RING_PIN_CPU"); erp && erp[0] != '\0') {
                char* end = nullptr;
                long val = std::strtol(erp, &end, 10);
                if (end != erp && *end == '\0' && val >= -1 && val <= 4096) {
                    ring_pin_cpu = static_cast<int>(val);
                }
            } else {
                const int main_pin = parse_pin_cpu_env();
                const long nprocs = ::sysconf(_SC_NPROCESSORS_ONLN);
                if (nprocs >= 10) {
                    ring_pin_cpu = ds41::gb10::default_proxy_cpu(main_pin);
                } else if (main_pin >= 0) {
                    ring_pin_cpu = (nprocs > 1) ? ((main_pin + 1 < nprocs) ? (main_pin + 1) : (main_pin - 1)) : main_pin;
                } else if (nprocs >= 2) {
                    ring_pin_cpu = 1;
                }
            }

            if (!ring_alloc_.allocate_ring_slab(scfg)) {
                std::fprintf(stderr, "[ds41_engine] rank=%d sparknet GpuDirectRingAllocator slab alloc FAILED\n", rank_);
                shutdown_and_close(false);
                return false;
            }

            std::string sn_err;
            if (!sparknet_.init(rank, world_size, ring_alloc_.slab_host_ptr(), ring_alloc_.slab_bytes(),
                                tcp_allgather, sn_err)) {
                std::fprintf(stderr, "[ds41_engine] rank=%d sparknet Direct-MR mesh init FAILED: %s\n",
                             rank, sn_err.c_str());
                shutdown_and_close(false);
                return false;
            }
            if (!control_ready_barrier()) {
                std::fprintf(stderr, "[ds41_engine] rank=%d sparknet ready barrier failed\n", rank);
                shutdown_and_close(false);
                return false;
            }
            if (sparknet_.ring4()) {
                const char* ersb = std::getenv("DS41_RING_RSBAL_MIN_BYTES");
                if (!ersb || ersb[0] == '\0') {
                    ring_rsbal_min_bytes_ = 4096u;
                }
                read_ring4_ag_env();
                ring4_opt_ = ds41::ring4_opt::from_env(true); // the only read of the environment

                // Fail-closed Linux route/NIC check for DS41_VISION_DP=auto on switchless ring4:
                // verify every connected control socket and every 2-hop relay stays on active
                // >=25 Gb/s RDMA-backed wired NICs across all four ranks.
                namespace r4f = ds41::vision_dp::ring4_fabric;
                int ctrl_fds[ds41::kWorldSize]{-1, -1, -1, -1};
                size_t n_ctrl_fds = 0u;
                if (rank_ == 0) {
                    for (int r = 1; r < world_size_; ++r) {
                        ctrl_fds[n_ctrl_fds++] = worker_ctrl_fds_[static_cast<size_t>(r)];
                    }
                } else {
                    ctrl_fds[n_ctrl_fds++] = rank0_ctrl_fd_;
                }
                std::string local_reason;
                const r4f::Ring4FabricRankMsg local_fab =
                    r4f::probe_local_ring4_fabric(ctrl_fds, n_ctrl_fds, &local_reason);
                r4f::Ring4FabricRankMsg all_fab[ds41::kWorldSize]{};
                if (!tcp_allgather(&local_fab, all_fab, sizeof(local_fab))) {
                    shutdown_and_close(false);
                    return false;
                }
                const uint32_t local_relay_mask =
                    r4f::verify_local_ring4_relay_hops(rank_, all_fab, world_size_);
                uint32_t all_relay_masks[ds41::kWorldSize]{};
                if (!tcp_allgather(&local_relay_mask, all_relay_masks, sizeof(local_relay_mask))) {
                    shutdown_and_close(false);
                    return false;
                }
                ring4_peers_wired_fabric_ =
                    r4f::evaluate_ring4_fabric_agreement(all_fab, all_relay_masks, world_size_);
                if (!local_fab.local_ok) {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=%d ring4 DS41_PEERS wired-fabric check: unverified (%s); "
                        "DS41_VISION_DP=auto stays off\n",
                        rank_, local_reason.c_str());
                } else if (rank_ == 0) {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=0 ring4 DS41_PEERS wired-fabric check: %s\n",
                        ring4_peers_wired_fabric_
                            ? "verified on all 4 ranks (wired RDMA netdevs)"
                            : "unverified on >=1 rank or relay hop; DS41_VISION_DP=auto stays off");
                }
            }
            if (!exchange_and_agree_wire_thresholds()) {
                std::fprintf(stderr, "[ds41_engine] rank=%d sparknet wire threshold agreement failed\n", rank);
                shutdown_and_close(false);
                return false;
            }

            ds41::comm::GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = rank_;
            pcfg.world_size = world_size_;
            pcfg.pin_cpu = ring_pin_cpu;
            pcfg.rsbal_enabled = rsbal_enabled_;
            pcfg.rsbal_min_bytes = ring_rsbal_min_bytes_;
            pcfg.inline_max_bytes = ds41::comm::kGpuDirectRingInlineMaxBytes;
            pcfg.pairwise_min_bytes = ring_pairwise_min_bytes_;
            pcfg.ring4_ag_min_bytes = ring4_ag_.min_bytes;
            pcfg.ring4_ag_wave_bytes = ring4_ag_.wave_bytes;
            const ds41::ring4_opt::Options& r4opt = ring4_options();
            pcfg.ring4_bf16_ag_min_bytes = r4opt.bf16_ag_min_bytes;
            pcfg.ring4_decode_ar_min_bytes = r4opt.decode_ar_min_bytes;
            pcfg.ring4_wormhole_paired_rs_min_bytes = r4opt.wormhole_paired_rs_min_bytes;
            if (r4opt.any()) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d ring4 options: DS41_RING4_BF16_AG_MIN_BYTES=%zu "
                    "DS41_RING4_SPARSE_SWA=%d DS41_RING4_DECODE_AR_MIN_BYTES=%zu DS41_RING4_WORMHOLE_PAIRED_RS=%zu\n",
                    rank_, r4opt.bf16_ag_min_bytes, r4opt.sparse_swa ? 1 : 0, r4opt.decode_ar_min_bytes,
                    r4opt.wormhole_paired_rs_min_bytes);
            }
            pcfg.idle_spin_ns = ds41::comm::kGpuDirectRingEngineIdleSpinNs;
            if (const char* eis = std::getenv("DS41_RING_IDLE_SPIN_MS"); eis && eis[0] != '\0') {
                long long ms = std::atoll(eis);
                if (ms >= 0LL && ms <= 5000LL) {
                    pcfg.idle_spin_ns = static_cast<uint64_t>(ms) * 1000000ull;
                }
            }
            pcfg.rsag_helper_spin_ns = ds41::comm::parse_rsag_helper_spin_ns_env();
            pcfg.op_timeout_ms = ds41::comm::ring_op_timeout_ms(link_guard_);
            pcfg.enable_direct_mr = true;
            if (!ring_proxy_.start(ring_alloc_.control_host(), sparknet_.ring_mesh(), pcfg) ||
                !ring_proxy_.direct_mr_active()) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d sparknet GpuDirectRingProxy Direct-MR start FAILED\n", rank_);
                shutdown_and_close(false);
                return false;
            }
            ring_slot_max_elems_ = std::min(kRingSlotTxBytes, kRingSlotRxBytes) / sizeof(float);

            if (cdfp16_rs_enabled_ && ring_direct_active() && ring_prefill_rs_enabled_ && sp_prefill_enabled_) {
                const size_t slot_cap = std::min(
                    roce_chunk_bytes_, std::min(kRingSlotTxBytes / 3u, kRingSlotRxBytes));
                const size_t chunk_cap = ds41::cdfp16::max_chunk_elems_for_slot_cap(slot_cap);
                if (chunk_cap < ds41::cdfp16::kBlockSize || !cdfp16_ws_.alloc(chunk_cap)) {
                    cdfp16_ws_.release();
                    cdfp16_rs_enabled_ = false;
                }
            } else {
                cdfp16_ws_.release();
                cdfp16_rs_enabled_ = false;
            }
            if (w2_direct_mr_cdfp16_enabled_ && ring_direct_active() && ring_proxy_.direct_mr_active() &&
                ring_prefill_rs_enabled_ && sp_prefill_enabled_ && !cdfp16_rs_enabled_) {
                const size_t slot_cap = std::min(
                    roce_chunk_bytes_, std::min(kRingSlotTxBytes / 3u, kRingSlotRxBytes));
                const size_t cap_q = ds41::prefill_p16l::workspace_q_elems(slot_cap);
                if (cap_q < 256u || !p16l_ws_.alloc(cap_q)) {
                    p16l_ws_.release();
                    w2_direct_mr_cdfp16_enabled_ = false;
                }
            } else {
                p16l_ws_.release();
                w2_direct_mr_cdfp16_enabled_ = false;
            }

            if (!exchange_and_agree_capabilities()) {
                std::fprintf(stderr, "[ds41_engine] rank=%d sparknet capability agreement failed\n", rank);
                shutdown_and_close(false);
                return false;
            }
            connected_ = true;
            // The startup digest carries this, so ranks that disagree refuse to start.
            ring4_paired_rs_enabled_ =
                ds41::comm::ring4_paired_rs_requested(std::getenv(ds41::comm::kRing4PairedRsEnv)) &&
                sparknet_ring4() && ring_direct_active() && ring_proxy_.direct_mr_active() &&
                ring_prefill_rs_enabled_ && ring_alloc_.control_dev() != nullptr && ring_alloc_.dev_state() != nullptr;
            if (ring4_paired_rs_enabled_) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d DS41_RING4_PAIRED_RS=1: prefill reduce-scatters above %zu bytes per quarter "
                    "use the two neighbour cables only\n",
                    rank, std::max(ring_pairwise_min_bytes_, ds41::comm::kRing4PairedMinBytes - 1u));
            }
            std::fprintf(stderr,
                "[ds41_engine] rank=%d/%d sparknet Direct-MR RoCE mesh (ring4=%d, n_hca=%d, n_stripes=%d, tc=%d, "
                "slab=%zuMiB/%s, ring_direct=%d, zc=%d, wh=%d, dmr=%d, lpt_wh=%d, vis_roce=%d, pf_rs=%d, pf_ag=%d, "
                "dec_ag=%d, rdma_ctrl=%d, ring_pin=%d, relay_cpu=%llu)\n",
                rank_, world_size_, sparknet_.ring4(), sparknet_.n_hca(), sparknet_.n_stripes(),
                sparknet_.traffic_class(),
                ring_alloc_.slab_bytes() / (1024u * 1024u),
                ds41::comm::GpuDirectRingAllocator::backend_name(ring_alloc_.backend()),
                ring_direct_active() ? 1 : 0,
                ring_proxy_.direct_mr_active() ? 1 : 0,
                (ring_direct_active() && ring_proxy_.direct_mr_active() && wormhole_roce_enabled_) ? 1 : 0,
                (ring_direct_active() && ring_proxy_.direct_mr_active() && decode_direct_mr_enabled_) ? 1 : 0,
                (ring_direct_active() && ring_proxy_.direct_mr_active() && lpt_wormhole_2wave_enabled_) ? 1 : 0,
                vision_roce_bcast_active() ? 1 : 0,
                (ring_direct_active() && ring_prefill_rs_enabled_) ? 1 : 0,
                (ring_direct_active() && ring_prefill_ag_enabled_) ? 1 : 0,
                (ring_direct_active() && ring_decode_ag_enabled_) ? 1 : 0,
                rdma_ctrl_active() ? 1 : 0,
                ring_pin_cpu,
                static_cast<unsigned long long>(sparknet_.relay_cpu_observed()));
            return true;
        }
#else
        if (sparknet_requested) {
            std::fprintf(stderr,
                "[ds41_engine] rank=%d FATAL: sparknet transport requested, but libds41_fast.so was built "
                "without SPARKNET_DIR (rebuild with make -B lib-cuda SPARKNET_DIR=/path/to/dgx-spark-networking)\n",
                rank_);
            shutdown_and_close(false);
            return false;
        }
#endif

        // Step 2: Connect pairwise DualRailRoceLink mesh for every pair (a < b) in canonical order:
        //   Rank a = server on base_port + a*4 + b
        //   Rank b = client connecting to peers[a].ip : base_port + a*4 + b
        // A chain opens 0-1 and 0-2 twice. The second pair (ports +9 and +10)
        // carries 1-2 traffic through rank 0. No QP tries to cross the gap.
        if (tp3_chain && rank == 0) chain_relay_ = std::make_unique<ds41::comm::Chain3Relay>();
        for (int a = 0; a < (tp3_chain ? 1 : world_size); ++a) {
            for (int edge = a + 1; edge < (tp3_chain ? 5 : world_size); ++edge) {
                const bool relay = tp3_chain && edge > 2;
                const int b = relay ? edge - 2 : edge;
                if (rank != a && rank != b) continue;
                const bool is_srv = (rank == a);
                const int peer_r = is_srv ? b : a;
                const int port = base_port + a * 4 + b + (relay ? 8 : 0);
                const int logical_peer = relay && !is_srv ? 3 - rank : peer_r;
                if (world_size == 3) {
                    const auto& cable = ds41::comm::ring3_cable(ring3_cabling, rank, peer_r);
                    rail0_dev = cable.rail0;
                    rail1_dev = cable.rail1;
                    gid0_idx = cable.gid;
                    gid1_idx = cable.gid;
                    const bool explicit_tp3 = (verbs_csv != nullptr && verbs_csv[0] != '\0');
                    gid0_explicit = explicit_tp3;
                    gid1_explicit = explicit_tp3;
                }

                ds41::comm::DualRailConfig rcfg{};
                rcfg.rail0_dev = rail0_dev;
                rcfg.rail1_dev = rail1_dev;
                rcfg.gid_idx = gid0_idx;
                rcfg.gid_idx_rail1 = gid1_idx;
                rcfg.gid_explicit_rail0 = gid0_explicit;
                rcfg.gid_explicit_rail1 = gid1_explicit;
                rcfg.local_ip = peers[static_cast<size_t>(rank)].ip;
                rcfg.peer_ip = peers[static_cast<size_t>(peer_r)].ip;
                rcfg.tcp_port = port;
                rcfg.is_server = is_srv;
                rcfg.buf_bytes = kRoceBufBytes;
                rcfg.stripe_threshold = ring_rsbal_min_bytes_;
                rcfg.alloc_fn = cuda_pinned_mapped_alloc;
                rcfg.free_fn = cuda_pinned_free;
                rcfg.world_size = world_size;
                rcfg.local_rank = rank;
                rcfg.peer_rank = logical_peer;
                if (relay) {
                    using Role = ds41::comm::chain3::Role;
                    rcfg.chain_role = is_srv ? Role::Relay : Role::Tip;
                    if (is_srv) {
                        rcfg.alloc_fn = nullptr;
                        rcfg.free_fn = nullptr;
                    }
                }

                auto link = std::make_unique<ds41::comm::DualRailRoceLink>();
                // A server takes its clients one after the other, each for at most the timeout of one attempt.
                const auto retry_until = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(ds41::comm::rdma_setup_timeout_ms()) * (world_size - 1);
                if (!connect_link(is_srv, rank0_ctrl_fd_, retry_until, [&] { return link->connect(rcfg); })) {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=%d DualRailRoceLink pair (%d,%d) port=%d (%s:%d, devs=%s:%d,%s:%d) FAILED\n",
                        rank, a, b, port, rcfg.peer_ip.c_str(), port,
                        rail0_dev.c_str(), gid0_idx, rail1_dev.c_str(), gid1_idx);
                    shutdown_and_close(false);
                    return false;
                }
                if (relay && is_srv) {
                    chain_relay_->legs[b - 1] = std::move(link);
                    continue;
                }
                if (link->using_custom_allocator()) {
                    void* d_tx = cuda_pinned_mapped_dev_ptr(link->direct_wire_send_ptr());
                    void* d_rx = cuda_pinned_mapped_dev_ptr(link->direct_wire_recv_base());
                    if (d_tx && d_rx) {
                        peer_tx_dev_[static_cast<size_t>(logical_peer)] = static_cast<float*>(d_tx);
                        peer_rx_base_dev_[static_cast<size_t>(logical_peer)] = static_cast<uint8_t*>(d_rx);
                    }
                }
                link->set_profile_skew(profile_skew_);
                peer_links_[static_cast<size_t>(logical_peer)] = std::move(link);
            }
        }

        // Optional quad-rail 400G second dual-rail link on W == 2 (rails 2 & 3).
        // Exchange and verify DS41_VERBS rail count (2 vs 4) over the already-connected TCP control channel
        // BEFORE entering accept() on base_port + 16 so asymmetric 4-token vs 2-token configs fail closed immediately.
        if (world_size == 2) {
            const uint8_t local_rails = want_quad_rail ? 4u : 2u;
            uint8_t all_rails[2]{0u, 0u};
            int fail_peer = -1;
            const auto rail_dl = std::chrono::steady_clock::now() + std::chrono::seconds(15);
            if (!star_allgather_deadline(rank_, world_size_, rank0_ctrl_fd_, worker_ctrl_fds_.data(),
                                         &local_rails, all_rails, sizeof(local_rails), rail_dl, &fail_peer)) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d world_size=2 DS41_VERBS rail-count exchange with rank %d failed\n",
                    rank, fail_peer);
                shutdown_and_close(false);
                return false;
            }
            if (all_rails[0] != all_rails[1]) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d FATAL: asymmetric world_size=2 DS41_VERBS rail count (rank0=%u rails, rank1=%u rails); "
                    "configure either 2 or 4 RoCE devices identically on both ranks\n",
                    rank, static_cast<unsigned>(all_rails[0]), static_cast<unsigned>(all_rails[1]));
                shutdown_and_close(false);
                return false;
            }
        }
        if (world_size == 2 && want_quad_rail) {
            const bool is_srv = (rank == 0);
            const int peer_r  = rank ^ 1;
            const int aux_port = base_port + 16;
            ds41::comm::DualRailConfig acfg{};
            acfg.rail0_dev = aux_rail0_dev;
            acfg.rail1_dev = aux_rail1_dev;
            acfg.gid_idx = aux_gid0_idx;
            acfg.gid_idx_rail1 = aux_gid1_idx;
            acfg.gid_explicit_rail0 = aux_gid0_explicit;
            acfg.gid_explicit_rail1 = aux_gid1_explicit;
            acfg.local_ip = peers[static_cast<size_t>(rank)].ip;
            acfg.peer_ip = peers[static_cast<size_t>(peer_r)].ip;
            acfg.tcp_port = aux_port;
            acfg.is_server = is_srv;
            acfg.buf_bytes = kRoceBufBytes;
            acfg.stripe_threshold = ring_rsbal_min_bytes_;
            acfg.alloc_fn = cuda_pinned_mapped_alloc;
            acfg.free_fn = cuda_pinned_free;
            acfg.world_size = world_size;
            acfg.local_rank = rank;
            acfg.peer_rank = peer_r;
            auto alink = std::make_unique<ds41::comm::DualRailRoceLink>();
            // Rank 0 is up, its first link works. Every attempt has a timeout of its own (180 s), so they must not add up.
            const auto retry_until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            if (!connect_link(is_srv, rank0_ctrl_fd_, retry_until, [&] { return alink->connect(acfg); })) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d quad-rail aux DualRailRoceLink port=%d (%s:%d, devs=%s:%d,%s:%d) FAILED\n",
                    rank, aux_port, acfg.peer_ip.c_str(), aux_port,
                    aux_rail0_dev.c_str(), aux_gid0_idx, aux_rail1_dev.c_str(), aux_gid1_idx);
                shutdown_and_close(false);
                return false;
            }
            alink->set_profile_skew(profile_skew_);
            aux_peer_link_ = std::move(alink);
        }

        if (world_size == 3) {
            std::fprintf(stderr, "[ds41_engine] rank=%d world_size=3 %s: next rank through %s,%s, previous rank through %s,%s\n",
                         rank, tp3_chain ? "on chain 1-0-2" : tp3_switched ? "behind a switch (one port)" : "on direct cables",
                         ring3_cabling.next.rail0.c_str(), ring3_cabling.next.rail1.c_str(),
                         ring3_cabling.prev.rail0.c_str(), ring3_cabling.prev.rail1.c_str());
        }

        // Dedicated non-blocking D2H stream & completion events for pipelined multi-chunk mapped AllReduce
        if (cudaStreamCreateWithFlags(&d2h_stream_, cudaStreamNonBlocking) != cudaSuccess) {
            d2h_stream_ = nullptr;
        }
        if (cudaEventCreateWithFlags(&hop1_done_ev_, cudaEventDisableTiming) != cudaSuccess) {
            hop1_done_ev_ = nullptr;
        }
        if (cudaEventCreateWithFlags(&chunk_rx_ev_, cudaEventDisableTiming) != cudaSuccess) {
            chunk_rx_ev_ = nullptr;
        }
        ar_gpu_read_pending_ = false;
        ar_gpu_read_unproven_ = false;
        ar_gpu_read_stream_ = nullptr;
        teardown_retained_gpu_buffers_ = false;

        // Step 3: Final TCP control barrier confirming all ranks completed RoCE mesh bringup!
        if (!control_ready_barrier()) {
            std::fprintf(stderr, "[ds41_engine] rank=%d RoCE mesh ready barrier failed\n", rank);
            shutdown_and_close(false);
            return false;
        }

        // Step 4: Zero-Copy GPU-Polled Direct-4 RoCE Ring Proxy (zero cudaStreamSynchronize!)
        int ring_pin_cpu = -1;
        bool ring_slab_ok = false;
        const bool ring_world_policy = tp_policy_.gpu_ring;
        if (ring_world_policy && ring_direct_enabled_) {
            ds41::comm::GpuDirectRingSlabConfig scfg{};
            scfg.rank = rank_;
            scfg.world_size = world_size_;
            scfg.slot_tx_bytes = kRingSlotTxBytes;
            scfg.slot_rx_bytes = kRingSlotRxBytes;
            scfg.slot_aux_bytes = kRingSlotAuxBytes;
            scfg.gpu_device_id = 0;
            scfg.host_numa_id = 0;
            scfg.prefer_cu_mem_host_numa = true;
            scfg.allow_cuda_mapped_fallback = true;
            scfg.allow_posix_fallback = false; // Must be GPU-visible!

            // Pick a dedicated fast Cortex-X925 CPU core (5..9 on GB10) for the RDMA proxy
            // without colliding with main DS41_PIN_CPU!
            if (const char* erp = std::getenv("DS41_RING_PIN_CPU"); erp && erp[0] != '\0') {
                char* end = nullptr;
                long val = std::strtol(erp, &end, 10);
                if (end != erp && *end == '\0' && val >= -1 && val <= 4096) {
                    ring_pin_cpu = static_cast<int>(val);
                }
            } else {
                const int main_pin = parse_pin_cpu_env();
                const long nprocs = ::sysconf(_SC_NPROCESSORS_ONLN);
                if (nprocs >= 10) {
                    ring_pin_cpu = ds41::gb10::default_proxy_cpu(main_pin);
                } else if (main_pin >= 0) {
                    if (nprocs > 1) {
                        ring_pin_cpu = (main_pin + 1 < nprocs) ? (main_pin + 1) : (main_pin - 1);
                    } else {
                        ring_pin_cpu = main_pin;
                    }
                } else if (nprocs >= 2) {
                    ring_pin_cpu = 1;
                }
            }

            if (ring_alloc_.allocate_ring_slab(scfg)) {
                ring_slab_ok = true;
            } else {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d WARNING: GpuDirectRingAllocator slab alloc failed; falling back to host-sync RoCE\n",
                    rank_);
            }
        }

        // Step 4b: Register ring slab as Direct-MR on every peer link and exchange
        // remote `(vaddr, rkey0, rkey1, layout_checksum)` across all ranks in strict TCP lockstep!
        bool direct_mr_bound = false;
        if (ring_world_policy) {
            if (!exchange_and_bind_direct_slabs(ring_slab_ok && ring_zero_copy_enabled_, direct_mr_bound)) {
                std::fprintf(stderr, "[ds41_engine] rank=%d direct slab MR exchange failed\n", rank_);
                shutdown_and_close(false);
                return false;
            }
        }

        // Step 4c (P1): Agree wire-critical thresholds across all ranks BEFORE starting proxy!
        if (!exchange_and_agree_wire_thresholds()) {
            std::fprintf(stderr, "[ds41_engine] rank=%d wire threshold agreement failed\n", rank_);
            shutdown_and_close(false);
            return false;
        }

        if (ring_slab_ok) {
            const auto link = [&](int k) -> ds41::comm::DualRailRoceLink* {
                if (k >= world_size_ - 1) return nullptr;
                return peer_links_[static_cast<size_t>(ds41::comm::ring_peer_rank(rank_, k, world_size_))].get();
            };
            const std::array links{link(0), link(1), world_size_ == 3 ? nullptr : link(2)};
            if (ring_mesh_.init(rank_, world_size_, links.data(), tp3_switched)) {
                ring_mesh_.set_direct_mr_enabled(direct_mr_bound);
                if (world_size_ == 2 && aux_peer_link_ && aux_peer_link_->direct_slab_ready()) {
                    ring_mesh_.set_aux_peer_link(aux_peer_link_.get());
                }
                ds41::comm::GpuDirectRingProxyConfig pcfg{};
                pcfg.rank = rank_;
                pcfg.world_size = world_size_;
                pcfg.pin_cpu = ring_pin_cpu;
                pcfg.rsbal_enabled = rsbal_enabled_;
                pcfg.rsbal_min_bytes = ring_rsbal_min_bytes_;
                pcfg.inline_max_bytes = ds41::comm::kGpuDirectRingInlineMaxBytes;
                pcfg.pairwise_min_bytes = ring_pairwise_min_bytes_;
                pcfg.idle_spin_ns = ds41::comm::kGpuDirectRingEngineIdleSpinNs;
                if (const char* eis = std::getenv("DS41_RING_IDLE_SPIN_MS"); eis && eis[0] != '\0') {
                    long long ms = std::atoll(eis);
                    if (ms >= 0LL && ms <= 5000LL) {
                        pcfg.idle_spin_ns = static_cast<uint64_t>(ms) * 1000000ull;
                    }
                }
                pcfg.rsag_helper_spin_ns = ds41::comm::parse_rsag_helper_spin_ns_env();
                pcfg.op_timeout_ms = ds41::comm::ring_op_timeout_ms(link_guard_);
                pcfg.enable_direct_mr = direct_mr_bound;
                if (ring_proxy_.start(ring_alloc_.control_host(), &ring_mesh_, pcfg)) {
                    ring_slot_max_elems_ = std::min(kRingSlotTxBytes, kRingSlotRxBytes) / sizeof(float);
                } else {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=%d WARNING: GpuDirectRingProxy start failed; falling back to host-sync RoCE\n",
                        rank_);
                    deregister_all_direct_slabs();
                    ring_alloc_.release();
                }
            } else {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d WARNING: RdmaDirect4Mesh init failed; falling back to host-sync RoCE\n",
                    rank_);
                deregister_all_direct_slabs();
                ring_alloc_.release();
            }
        }

        // Step 4d: Pre-allocate CDFP-16 GPU workspace BEFORE capability agreement so
        // prefill never stalls on runtime cudaMalloc and all 4 ranks agree fail-closed on OOM!
        if (cdfp16_rs_enabled_ && ring_direct_active() && ring_prefill_rs_enabled_ && sp_prefill_enabled_) {
            const size_t slot_cap = std::min(
                roce_chunk_bytes_, std::min(kRingSlotTxBytes / 3u, kRingSlotRxBytes));
            const size_t chunk_cap = ds41::cdfp16::max_chunk_elems_for_slot_cap(slot_cap);
            if (chunk_cap < ds41::cdfp16::kBlockSize || !cdfp16_ws_.alloc(chunk_cap)) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d WARNING: CDFP-16 RS workspace alloc (chunk=%zu) failed; falling back to FP32 RS\n",
                    rank_, chunk_cap);
                cdfp16_ws_.release();
                cdfp16_rs_enabled_ = false;
            }
        } else {
            cdfp16_ws_.release();
            cdfp16_rs_enabled_ = false;
        }

        // Step 4e: Pre-allocate Piggyback Direct-MR CDFP-16 GPU workspace
        // BEFORE capability agreement so all 4 ranks agree fail-closed on OOM!
        if (w2_direct_mr_cdfp16_enabled_ && ring_direct_active() && ring_proxy_.direct_mr_active() &&
            ring_prefill_rs_enabled_ && sp_prefill_enabled_ && !cdfp16_rs_enabled_) {
            const size_t slot_cap = std::min(
                roce_chunk_bytes_, std::min(kRingSlotTxBytes / 3u, kRingSlotRxBytes));
            const size_t cap_q = ds41::prefill_p16l::workspace_q_elems(slot_cap);
            if (cap_q < 256u || !p16l_ws_.alloc(cap_q)) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d WARNING: Pass 16L Direct-MR CDFP-16 workspace alloc (cap_q=%zu) failed; falling back to FP32 Direct-MR\n",
                    rank_, cap_q);
                p16l_ws_.release();
                w2_direct_mr_cdfp16_enabled_ = false;
            }
        } else {
            p16l_ws_.release();
            w2_direct_mr_cdfp16_enabled_ = false;
        }

        // Step 5 (P0-1): Cluster-wide capability exchange & agreement over TCP
        // AFTER proxy init and BEFORE setting connected_ = true! Guarantees all ranks agree
        // on ring_direct, ring_zero_copy, ring_prefill_rs, ring_max_elems, decode_rsag, bf16_ag,
        // rsbal, rabenseifner, sp_prefill, and sp_w2_overlap!
        if (!exchange_and_agree_capabilities()) {
            std::fprintf(stderr, "[ds41_engine] rank=%d cluster capability agreement failed\n", rank);
            shutdown_and_close(false);
            return false;
        }

        int mapped_links = 0;
        ds41::comm::RingAllocBackend link_mr_backend = ds41::comm::RingAllocBackend::NONE;
        for (int p = 0; p < world_size; ++p) {
            if (p != rank && peer_tx_dev_[static_cast<size_t>(p)] && peer_rx_base_dev_[static_cast<size_t>(p)]) {
                ++mapped_links;
                if (link_mr_backend == ds41::comm::RingAllocBackend::NONE && peer_links_[static_cast<size_t>(p)]) {
                    link_mr_backend = cuda_pinned_mapped_backend(peer_links_[static_cast<size_t>(p)]->direct_wire_send_ptr());
                }
            }
        }
        connected_ = true;
        int log_gid0 = gid0_idx;
        int log_gid1 = gid1_idx;
        for (int p = 0; p < world_size; ++p) {
            if (p != rank && peer_links_[static_cast<size_t>(p)]) {
                const int g0 = peer_links_[static_cast<size_t>(p)]->resolved_gid_idx(0u);
                const int g1 = peer_links_[static_cast<size_t>(p)]->resolved_gid_idx(1u);
                if (g0 >= 0) log_gid0 = g0;
                if (g1 >= 0) log_gid1 = g1;
                break;
            }
        }
        std::fprintf(stderr,
            "[ds41_engine] rank=%d/%d Dual-Rail RoCE mesh (%s:%d,%s:%d, mr=%zuMiB/%s, chunk=%zuKiB, qp_to=%u, tc=%u, gpu_mapped=%d/%d, "
            "ring_direct=%d(%s,zc=%d,wh=%d,vis_roce=%d,pf_rs=%d,cdfp16_rs=%d(>=%zu,chunk=%zu),p16l_dmr=%d(q=%zu),pf_ag=%d,dec_ag=%d,rsbal_min=%zu,pin=%d,max_M=%zu) rabenseifner=%d(>=%zuM) bf16_ag=%d decode_rsag=%d(>=%uB, attention >=%uB) "
            "rsbal=%d sp_prefill=%d sp_w2_overlap=%d ctrl_spin=%d(%dus) rdma_ctrl=%d skew=%d) + TCP ctrl ready (base_port=%d)\n",
            rank, world_size, rail0_dev.c_str(), log_gid0, rail1_dev.c_str(), log_gid1,
            kRoceBufBytes / (1024u * 1024u),
            ds41::comm::GpuDirectRingAllocator::backend_name(link_mr_backend),
            roce_chunk_bytes_ / 1024u,
            static_cast<unsigned>(ds41::comm::DualRailRoceLink::resolve_qp_timeout_env()),
            static_cast<unsigned>(ds41::comm::DualRailRoceLink::resolve_traffic_class_env()),
            mapped_links, world_size - 1,
            ring_direct_active() ? 1 : 0,
            ds41::comm::GpuDirectRingAllocator::backend_name(ring_alloc_.backend()),
            ring_proxy_.direct_mr_active() ? 1 : 0,
            (ring_direct_active() && ring_proxy_.direct_mr_active() && wormhole_roce_enabled_) ? 1 : 0,
            vision_roce_bcast_active() ? 1 : 0,
            (ring_direct_active() && ring_prefill_rs_enabled_) ? 1 : 0,
            (ring_direct_active() && ring_prefill_rs_enabled_ && cdfp16_rs_enabled_ && cdfp16_ws_.ready()) ? 1 : 0,
            cdfp16_rs_min_elems_,
            cdfp16_ws_.cap_elems,
            (ring_direct_active() && ring_proxy_.direct_mr_active() && w2_direct_mr_cdfp16_enabled_ && p16l_ws_.ready()) ? 1 : 0,
            p16l_ws_.cap_q_elems,
            (ring_direct_active() && ring_prefill_ag_enabled_) ? 1 : 0,
            (ring_direct_active() && ring_decode_ag_enabled_) ? 1 : 0,
            ring_rsbal_min_bytes_,
            ring_pin_cpu, ring_max_elems_ / 5120u,
            rabenseifner_enabled_ ? 1 : 0, rabenseifner_min_elems_ / 5120u,
            ar_bf16_ag_enabled_ ? 1 : 0,
            decode_rsag_enabled_ ? 1 : 0, decode_rsag_min_.shared, decode_rsag_min_.attn,
            rsbal_enabled_ ? 1 : 0,
            sp_prefill_enabled_ ? 1 : 0,
            sp_w2_overlap_enabled_ ? 1 : 0,
            ctrl_spin_enabled_ ? 1 : 0, ctrl_spin_us_,
            rdma_ctrl_active() ? 1 : 0,
            profile_skew_ ? 1 : 0, base_port);
        return true;
    }

    void mark_poisoned() noexcept {
        quiesce_and_poison_ring();
    }
    bool probe_ring_pending_nonpoisoning() noexcept {
        return drain_ring_pending(/*force_sync_main_stream=*/false, /*poison_on_fault=*/false);
    }

    bool is_active() const noexcept { return connected_ && world_size_ > 1; }
    // The link to the k-th peer in the order of ds41_tp_layout.hpp, nullptr if there is none.
    ds41::comm::DualRailRoceLink* peer_link(int k) const noexcept {
        const int peer = ds41::tp::peer_rank(rank_, k, world_size_);
        return peer < 0 ? nullptr : peer_links_[static_cast<size_t>(peer)].get();
    }
    bool rdma_ctrl_links_ready() const noexcept {
        if (world_size_ <= 1) return false;
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) {
            return sparknet_.ctrl_ready();
        }
#endif
        if (rank_ == 0) {
            for (int r = 1; r < world_size_; ++r) {
                if (!peer_links_[static_cast<size_t>(r)] ||
                    !peer_links_[static_cast<size_t>(r)]->ctrl_ready()) {
                    return false;
                }
            }
            return true;
        }
        return peer_links_[0] != nullptr && peer_links_[0]->ctrl_ready();
    }
    ds41::ctrl::RdmaCtrlState rdma_ctrl_state() const noexcept {
        return ds41::ctrl::rdma_ctrl_state(rdma_ctrl_enabled_ && world_size_ > 1, rdma_ctrl_links_ready());
    }
    bool rdma_ctrl_active() const noexcept {
        return rdma_ctrl_state() == ds41::ctrl::RdmaCtrlState::ActiveHealthy;
    }
    // The control channel was agreed at startup and has failed. TCP must not take over: see RdmaCtrlState.
    void abort_after_rdma_ctrl_fault(const char* where) noexcept {
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) (void)sparknet_.healthy(); // logs the reason
#endif
        std::fprintf(stderr,
            "[ds41_engine] rank=%d FATAL: the RDMA control channel failed %s, after %u commands; "
            "stopping the session instead of switching to TCP\n",
            rank_, where, rank_ == 0 ? rdma_tx_seq_ : rdma_ctrl_sync_.rdma_rx_seq);
        poison_and_abort_ctrl();
    }
    // Largest command that fits one RDMA control slot of the active transport. Larger ones use TCP.
    size_t rdma_ctrl_max_payload() const noexcept {
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) return ds41::sparknet_bridge::SparknetTransport::kCtrlMaxPayloadBytes;
#endif
        return ds41::ctrl::kRdmaCtrlMaxPayloadBytes;
    }
    // DS41_ROCE_PREFILL_CTRL: compact CMD_FORWARD rows, and RDMA bursts for control commands longer than one slot.
    bool roce_prefill_ctrl_enabled() const noexcept { return roce_prefill_ctrl_; }
    // DS41_PREFILL_MULTI_PAIR_CMD: the token ids of a long prompt reach the workers once, not with every 32K pair.
    bool multi_pair_cmd_enabled() const noexcept { return multi_pair_cmd_; }
    void log_ctrl_send_failure(const void* data, size_t len, int peer, const char* path) const noexcept {
        StepCmdHeader hdr{};
        if (data && len >= sizeof(hdr)) std::memcpy(&hdr, data, sizeof(hdr));
        std::fprintf(stderr,
            "[ds41_engine] rank=%d FATAL: control command op=%u count=%u (%zu bytes) to rank %d failed over %s\n",
            rank_, hdr.op, hdr.count, len, peer, path);
    }
    void note_collective_sync() noexcept {
        // Every synchronous 4-rank collective proves all workers have already consumed
        // every prior RDMA and TCP control command in strict FIFO order.
        note_commands_read();
        ctrl_synced_epoch_ = ctrl_broadcast_epoch_;
    }
    // All workers have read the commands so far, but may still work on the last one or owe an answer: only the room in the
    // control channel is free again. has_unsynced_broadcast() stays true, so a failed submit still ends the session.
    void note_commands_read() noexcept {
        unacked_rdma_ctrl_ = 0u;
        tcp_barrier_needed_ = false;
    }
    void poison_and_abort_ctrl() noexcept {
        poisoned_ = true;
        if (rank_ == 0) {
            for (int r = 1; r < world_size_; ++r) {
                const int fd = worker_ctrl_fds_[static_cast<size_t>(r)];
                if (fd >= 0) (void)::shutdown(fd, SHUT_RDWR);
            }
        } else if (rank0_ctrl_fd_ >= 0) {
            (void)::shutdown(rank0_ctrl_fd_, SHUT_RDWR);
        }
    }
    int num_workers() const noexcept {
        return (is_active() && world_size_ > 1) ? (world_size_ - 1) : 0;
    }
    bool vmm_send_worker(
        int worker_idx,
        const ds41::kv_vmm::WireVmmMsg& msg,
        std::chrono::steady_clock::time_point deadline
    ) noexcept {
        const int r = worker_idx + 1;
        if (rank_ != 0 || r <= 0 || r >= world_size_ || poisoned_) return false;
        const int fd = worker_ctrl_fds_[static_cast<size_t>(r)];
        if (fd < 0 || !send_all_deadline(fd, &msg, sizeof(msg), deadline)) {
            poison_and_abort_ctrl();
            return false;
        }
        return true;
    }
    bool vmm_recv_worker(
        int worker_idx,
        ds41::kv_vmm::WireVmmMsg& msg,
        std::chrono::steady_clock::time_point deadline
    ) noexcept {
        const int r = worker_idx + 1;
        if (rank_ != 0 || r <= 0 || r >= world_size_ || poisoned_) return false;
        const int fd = worker_ctrl_fds_[static_cast<size_t>(r)];
        if (fd < 0 || !recv_all_deadline(fd, &msg, sizeof(msg), deadline)) {
            poison_and_abort_ctrl();
            return false;
        }
        return true;
    }
    bool vmm_send_coord(
        const ds41::kv_vmm::WireVmmMsg& msg,
        std::chrono::steady_clock::time_point deadline
    ) noexcept {
        if (rank_ <= 0 || rank0_ctrl_fd_ < 0 || poisoned_) return false;
        if (!send_all_deadline(rank0_ctrl_fd_, &msg, sizeof(msg), deadline)) {
            poison_and_abort_ctrl();
            return false;
        }
        return true;
    }
    bool vmm_recv_coord(
        ds41::kv_vmm::WireVmmMsg& msg,
        std::chrono::steady_clock::time_point deadline
    ) noexcept {
        if (rank_ <= 0 || rank0_ctrl_fd_ < 0 || poisoned_) return false;
        if (!ctrl_rx_buf_.read_exact_until(rank0_ctrl_fd_, &msg, sizeof(msg), deadline)) {
            poison_and_abort_ctrl();
            return false;
        }
        return true;
    }
    // How long votes and other small host exchanges of this rank wait for a late rank. 0 = the default of each transport:
    // 5 s on the links, 10 s with SparkNet.
    void set_host_wait_ms(int64_t ms) noexcept {
        for (auto& link : peer_links_) {
            if (link) link->set_wait_ms(ms > 0 ? static_cast<int>(ms) : ds41::comm::DualRailRoceLink::kDefaultWaitMs);
        }
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        using Sparknet = ds41::sparknet_bridge::SparknetTransport;
        sparknet_.set_host_allgather_timeout_us(ms > 0 ? static_cast<uint64_t>(ms) * 1000ull : Sparknet::kDefaultTimeoutUs);
#endif
    }
    bool ring_direct_active() const noexcept {
        return ring_direct_enabled_ && ring_alloc_.is_allocated() && ring_proxy_.is_running();
    }
    bool quad_rail_active() const noexcept {
        return ring_direct_active() && ring_proxy_.quad_rail_active();
    }
    bool sparknet_active() const noexcept {
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        return sparknet_.active();
#else
        return false;
#endif
    }
    bool sparknet_ring4() const noexcept {
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        return sparknet_.active() && sparknet_.ring4();
#else
        return false;
#endif
    }
    bool ring4_peers_wired_fabric() const noexcept {
        return sparknet_ring4() && ring4_peers_wired_fabric_;
    }
    bool ring4_paired_rs_enabled() const noexcept { return ring4_paired_rs_enabled_; }
    // True if the reduce-scatter of `q_elems` per rank runs as two neighbour exchanges. Signal and reduce
    // of one op both ask here.
    bool ring4_paired_rs(size_t q_elems) const noexcept {
        return ring4_paired_rs_enabled_ && ds41::comm::ring4_paired_rs_eligible(q_elems, ring_pairwise_min_bytes_);
    }
    uint32_t prefill_rs_flags(size_t q_elems) const noexcept {
        return (rsbal_enabled_ ? ds41::comm::kRingFlagRsbalDualRail : ds41::comm::kRingFlagNone) |
               ds41::comm::kRingFlagInlineHint | ds41::comm::kRingFlagOutputBf16 |
               (ring4_paired_rs(q_elems) ? ds41::comm::kRingFlagRing4Paired : ds41::comm::kRingFlagNone);
    }
    // The pair sums of the op signaled last (`band_slot < 0`) or of a decoupled band. The proxy waits
    // for them inside that op, so nothing that waits for this op or a later one may be queued on
    // `stream` in between. The caller checks cudaGetLastError.
    void launch_ring4_paired_forward(size_t q_elems, int band_slot, int block_cap, cudaStream_t stream) {
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        const int blocks = std::min(block_cap, ar_grid_blocks(q_elems / ds41::comm::kRing4PairedSegments));
        for (uint32_t step = 0u; step <= ds41::comm::kRing4PairedSegments; ++step) {
            ds41::comm::ds41_ring4_paired_step_kernel<<<1, 32, 0, stream>>>(
                d_ctrl, static_cast<uint64_t>(q_elems), step, band_slot, 40000000u, d_ds);
            if (step == ds41::comm::kRing4PairedSegments) break;
            ds41::comm::ds41_ring4_paired_partial_kernel<<<blocks, 256, 0, stream>>>(
                static_cast<uint64_t>(q_elems), step, band_slot, d_ds);
        }
    }
    // The opt-in transfers of ds41_ring4_opt.hpp, as init() found them. All off unless this is a switchless
    // four-rank ring. The proxy, the SWA hook and the startup agreement must all use this one copy: a later
    // read of the environment could differ from what the running proxy does.
    const ds41::ring4_opt::Options& ring4_options() const noexcept { return ring4_opt_; }
    bool can_compact_engram_roce(int M) const noexcept {
        if (!tp_policy_.compact_engram || !connected_ || poisoned_ ||
            M < 1 || M > ds41::engram_dpf::kCompactRoceMaxM) {
            return false;
        }
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) {
            const size_t max_bytes =
                static_cast<size_t>(M) * ds41::runtime::kEngramRowsPerLayer *
                ds41::engram_dpf::kDecodeCompactEntryBytes;
            return sparknet_.healthy() && max_bytes <= sparknet_.host_slot_bytes();
        }
#endif
        const int hops = (world_size_ == 4) ? 2 : 1;
        auto* link0 = peer_links_[static_cast<size_t>(rank_ ^ 1)].get();
        auto* link1 = (hops == 2) ? peer_links_[static_cast<size_t>(rank_ ^ 2)].get() : nullptr;
        if (!link0 || (hops == 2 && !link1)) return false;
        const size_t link_cap = (hops == 2)
            ? std::min(link0->direct_wire_capacity_bytes(), link1->direct_wire_capacity_bytes())
            : link0->direct_wire_capacity_bytes();
        const size_t wire_cap = std::min<size_t>(kRoceBufBytes, link_cap);
        const size_t max_bytes =
            static_cast<size_t>(M) * ds41::runtime::kEngramRowsPerLayer *
            ds41::engram_dpf::kDecodeCompactEntryBytes;
        return max_bytes <= wire_cap && sizeof(uint64_t) <= wire_cap;
    }
    bool can_async_engram_roce(int M) const noexcept {
        return tp_policy_.compact_engram && connected_ && !poisoned_ &&
               ring_direct_enabled_ && ring_direct_active() &&
               ring_proxy_.direct_mr_active() &&
               (M >= 1 && M <= ds41::engram_dpf::kCompactRoceMaxM) &&
               (M <= 96 || ring_decode_ag_enabled_) &&
               // DS41_SHORT_PREFILL splits chunks of this size. With one of the ring exchanges off the split uses the links of the Engram thread.
               (M <= 96 || !sp_prefill_enabled_ || (ring_prefill_ag_enabled_ && ring_prefill_rs_enabled_)) &&
               (static_cast<size_t>(M) * ds41::kHiddenSize <= ring_max_elems_);
    }
    // True iff ALL prefill GPU collectives (AG/A2A/RS/Direct-MR) run on GPU-Direct Ring QPs,
    // leaving legacy `peer_links_::qp` 100% isolated for background prefill Engram sparse-A2A RoCE.
    bool can_async_prefill_engram_roce() const noexcept {
        return tp_policy_.compact_engram && connected_ && !poisoned_ &&
               ring_direct_enabled_ && ring_direct_active() &&
               ring_proxy_.direct_mr_active() &&
               ring_prefill_ag_enabled_ && ring_prefill_rs_enabled_;
    }
    bool prepare_for_async_engram_roce() noexcept {
        return drain_legacy_qp_gpu_reads();
    }
    bool ring_decode_ag_enabled() const noexcept { return ring_decode_ag_enabled_; }
    bool sp_prefill_enabled() const noexcept { return sp_prefill_enabled_; }
    void set_main_stream(cudaStream_t stream) noexcept { main_stream_ = stream; }

    // All ranks take the smallest value that one of them has. For sizes that each rank derives from its own free
    // memory: ranks that differ would not start. `smallest_rank` gets the first rank with that value.
    bool agree_on_smallest(int32_t& value, int& smallest_rank, const char* what, bool guard = false) {
        struct Msg { uint32_t magic; int32_t value; int32_t rank; };
        constexpr uint32_t kMagic = 0x4D494E31u; // "MIN1"
        // Old roots ignore the incoming rank and old workers send a plain rank. Either keeps the guard off.
        constexpr int32_t kGuard = 1 << 16;
        link_guard_ = guard;
        smallest_rank = rank_;
        if (world_size_ <= 1) return true;
        if (!connected_ || poisoned_) return false;
        const Msg mine{kMagic, value, rank_ | (guard ? kGuard : 0)};
        Msg agreed{kMagic, value, rank_};
        const auto recv = [&](int peer, Msg& m, int limit_sec) {
            const int fd = rank_ == 0 ? worker_ctrl_fds_[static_cast<size_t>(peer)] : rank0_ctrl_fd_;
            if (!recv_startup(rank_, peer, fd, &m, sizeof(m),
                              std::chrono::steady_clock::now() + std::chrono::seconds(limit_sec), what)) {
                return false;
            }
            if (m.magic == kMagic) return true;
            std::fprintf(stderr, "[ds41_engine] rank=%d %s: rank %d runs another build\n", rank_, what, peer);
            return false;
        };
        // The ranks open their Engram and expert files before this, so it may take a while.
        if (rank_ == 0) {
            for (int r = 1; r < world_size_; ++r) {
                Msg m{};
                if (!recv(r, m, kStartupAgreementSec)) return false;
                if ((m.rank & kGuard) == 0) link_guard_ = false;
                if (m.value < agreed.value) agreed = Msg{kMagic, m.value, r};
            }
            if (link_guard_) agreed.rank |= kGuard;
            for (int r = 1; r < world_size_; ++r) {
                if (!startup_send(r, agreed, what)) return false;
            }
        } else if (!startup_send(0, mine, what) || !recv(0, agreed, kStartupAgreementSec + kStartupExchangeSec)) {
            return false;
        }
        value = agreed.value;
        smallest_rank = agreed.rank & ~kGuard;
        link_guard_ = (agreed.rank & kGuard) != 0;
        return true;
    }

    // Fail-closed cross-rank StartupAgreement verification over TCP control channel.
    // All ranks verify identical ABI, capacity, shard/spec flags, pack/config/engram digests
    // before admitting any requests (audit P1).
    bool exchange_and_verify_startup_agreement(
        const ds41::StartupAgreement& local,
        std::string* err_out
    ) {
        if (err_out) err_out->clear();
        if (world_size_ <= 1) {
            return ds41::verify_cluster_agreement(&local, 1, err_out);
        }
        if (!connected_ || poisoned_) {
            if (err_out) *err_out = "startup agreement failed: cluster mesh not connected";
            return false;
        }
        constexpr const char* kWhat = "startup agreement";
        const auto now = std::chrono::steady_clock::now();
        if (rank_ == 0) {
            const auto deadline = now + std::chrono::seconds(kStartupAgreementSec);
            std::array<ds41::StartupAgreement, ds41::kWorldSize> all_agrees{};
            all_agrees[0] = local;
            bool ok = true;
            for (int r = 1; ok && r < world_size_; ++r) {
                ok = recv_startup(rank_, r, worker_ctrl_fds_[static_cast<size_t>(r)], &all_agrees[static_cast<size_t>(r)],
                                  sizeof(ds41::StartupAgreement), deadline, kWhat);
                if (!ok && err_out) *err_out = "startup agreement failed: no settings from rank " + std::to_string(r);
            }
            ok = ok && ds41::verify_cluster_agreement(all_agrees.data(), world_size_, err_out);
            for (int r = 1; ok && r < world_size_; ++r) { // before the first rank hears that all is well
                ok = !closed_by_peer(worker_ctrl_fds_[static_cast<size_t>(r)]);
                if (!ok && err_out) *err_out = "startup agreement failed: rank " + std::to_string(r) + " is gone";
            }
            uint32_t ack = ok ? 1u : 0u;
            const auto send_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kStartupGreetingSec);
            for (int r = 1; r < world_size_; ++r) {
                const int fd = worker_ctrl_fds_[static_cast<size_t>(r)];
                if (send_all_deadline(fd, &ack, sizeof(ack), send_deadline) || ack == 0u) continue;
                if (err_out) *err_out = "startup agreement failed: could not send the answer to rank " + std::to_string(r);
                ok = false;
                ack = 0u; // for the ranks after it; those before it see rank 0 close the connection
            }
            return ok;
        }
        // Rank 0 may be waiting for another rank until its own limit. It knows which one, so it gives up first.
        const auto deadline = now + std::chrono::seconds(kStartupAgreementSec + kStartupExchangeSec);
        if (!send_startup(rank_, 0, rank0_ctrl_fd_, &local, sizeof(local), deadline, kWhat)) {
            if (err_out) *err_out = "startup agreement failed: could not send the settings to rank 0";
            return false;
        }
        uint32_t ack = 0u;
        if (!recv_startup(rank_, 0, rank0_ctrl_fd_, &ack, sizeof(ack), deadline, kWhat)) {
            if (err_out) *err_out = "startup agreement failed: no answer from rank 0 (see its log)";
            return false;
        }
        if (ack != 1u) {
            if (err_out) *err_out = "startup agreement failed: rank 0 detected cross-rank config mismatch (see rank 0 log)";
            return false;
        }
        return true;
    }
    bool enable_link_guard() const noexcept {
        if (!link_guard_) return false;
        for (int r = 0; r < world_size_; ++r) {
            if (r == rank_ || (rank_ && r)) continue;
            if (!control_keepalive(rank_ ? rank0_ctrl_fd_ : worker_ctrl_fds_[r])) {
                std::fprintf(stderr, "[ds41_engine] rank=%d control keepalive unavailable for rank %d\n", rank_, r);
            }
        }
        return true;
    }

    void set_ring_op_timeout_for_link_guard(bool guarded) noexcept {
        ring_proxy_.set_op_timeout_ms(ds41::comm::ring_op_timeout_ms(guarded));
    }

    bool idle_control_ok(uint32_t* next_ms) const noexcept {
        if (!link_guard_ || world_size_ <= 1 || rank_ != 0) return true;
        for (int r = 1; r < world_size_; ++r) {
#ifdef POLLRDHUP
            pollfd p{worker_ctrl_fds_[r], POLLRDHUP, 0};
            if (p.fd < 0 || (::poll(&p, 1, 0) > 0 && (p.revents & (POLLERR | POLLHUP | POLLRDHUP | POLLNVAL)))) return false;
#else
            if (closed_by_peer(worker_ctrl_fds_[r])) return false;
#endif
        }
        if (*next_ms == 0u || *next_ms > 1000u) *next_ms = 1000u;
        return true;
    }

    bool is_clean_worker_shutdown() const noexcept {
        return worker_clean_shutdown_;
    }

    bool is_healthy() const noexcept {
        if (!connected_) return false;
        if (poisoned_) return false;
        if (world_size_ <= 1) return true;
        if (ring_direct_active() &&
            ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            return false;
        }
        if (rank_ == 0) {
            for (int r = 1; r < world_size_; ++r) {
                if (worker_ctrl_fds_[static_cast<size_t>(r)] < 0) return false;
            }
        } else {
            if (rank0_ctrl_fd_ < 0 || worker_shutdown_) return false;
        }
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) {
            return sparknet_.healthy();
        }
#endif
        for (int p = 0; p < world_size_; ++p) {
            if (p == rank_) continue;
            if (!peer_links_[static_cast<size_t>(p)] || peer_links_[static_cast<size_t>(p)]->is_poisoned()) {
                return false;
            }
        }
        return true;
    }

    // Builds Tp4CommHooks wired to our pairwise DualRailRoceLink mesh.
    // Uses exact 0-ULP rank-invariant 2-hop Direct-4 hypercube AllReduce (W=4) or
    // 1-hop (W=2) with chunking over `kRoceBufBytes` so arbitrary prefill M works!
    ds41::runtime::Tp4CommHooks make_comm_hooks() {
        std::array<ds41::comm::DualRailRoceLink*, ds41::kWorldSize> raw_ptrs{};
        for (int p = 0; p < ds41::kWorldSize; ++p) {
            raw_ptrs[static_cast<size_t>(p)] = peer_links_[static_cast<size_t>(p)].get();
        }
        ds41::runtime::Tp4CommHooks hooks =
            ds41::runtime::make_roce_comm_hooks(rank_, world_size_, raw_ptrs);
        hooks.graph_fold_short = graph_fold_short_;
        hooks.tp2_wave_reset = tp2_wave_reset_;
        if (!tp_policy_.uses_rdma) return hooks;

        if (ds41::tp::ring_world(world_size_)) {
            hooks.allreduce_f32 = [this](float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq) -> bool {
                return this->hypercube_allreduce_f32(d_buf, num_elems, stream, seq, /*bf16_ag_exact=*/false);
            };
            hooks.allreduce_f32_bf16ag = [this](float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq) -> bool {
                return this->hypercube_allreduce_f32(d_buf, num_elems, stream, seq, /*bf16_ag_exact=*/true);
            };
            hooks.allreduce_f32_bf16ag_attn = [this](float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq) -> bool {
                return this->hypercube_allreduce_f32(d_buf, num_elems, stream, seq, /*bf16_ag_exact=*/true,
                                                     ds41::comm::RingArSite::Attention);
            };
            hooks.allreduce_argmax = [this](ds41::runtime::DistributedArgmaxCandidate* cands, int M, uint32_t seq) -> bool {
                return this->hypercube_allreduce_argmax(cands, M, seq, /*enforce_shards=*/false);
            };
            hooks.allreduce_argmax_vocab = [this](ds41::runtime::DistributedArgmaxCandidate* cands, int M, uint32_t seq) -> bool {
                return this->hypercube_allreduce_argmax(cands, M, seq, /*enforce_shards=*/true);
            };
            hooks.allgather_host_small = [this](const void* local_in, void* out_all, size_t bytes_per_rank, uint32_t seq) -> bool {
                return this->hypercube_allgather_host_small(local_in, out_all, bytes_per_rank, seq, false, false);
            };
            hooks.vote_bool = [this](bool local_ok, bool* all_ok, uint32_t seq, bool work_queued) -> bool {
                return this->vote_bool_all_ranks(local_ok, all_ok, seq, work_queued);
            };
            if (ring_direct_active()) {
                hooks.is_graph_capturable = true;
                hooks.graph_max_allreduce_elems = ring_max_elems_;
                if (tp_policy_.fused_mhc_epilogue && pdl_epilogue_enabled_) {
                    hooks.allreduce_f32_fused_mhc_epilogue = [this](
                        const float* d_self_f32,
                        const __nv_bfloat16* d_h4_in,
                        const float* d_hc_post,
                        const float* d_hc_comb,
                        const float* d_next_pre_mix,
                        const __nv_bfloat16* d_next_norm_w,
                        __nv_bfloat16* d_h4_out,
                        float* d_out_rsqrt,
                        __nv_bfloat16* d_x_out,
                        uint8_t* d_act_fp8_out,
                        uint8_t* d_act_sc_out,
                        void* d_pdl_scratch,
                        int M, int H, float eps,
                        ds41::comm::RingArSite site,
                        cudaStream_t stream,
                        uint32_t seq,
                        bool* out_executed
                    ) -> bool {
                        return this->ring_allreduce_f32_fused_mhc_epilogue(
                            d_self_f32, d_h4_in, d_hc_post, d_hc_comb, d_next_pre_mix, d_next_norm_w,
                            d_h4_out, d_out_rsqrt, d_x_out, d_act_fp8_out, d_act_sc_out,
                            static_cast<ds41::pdl_epilogue::PdlEpilogueScratch*>(d_pdl_scratch),
                            M, H, eps, site, stream, seq, out_executed);
                    };
                }
                if (tp_policy_.mhc_behind_ar) {
                    hooks.allreduce_f32_dspark_fused_mhc = [this](
                        const ds41::runtime::Tp4CommHooks::DsparkFusedRingMhcParams& p,
                        cudaStream_t stream,
                        uint32_t seq,
                        bool* out_executed
                    ) -> bool {
                        return this->ring_allreduce_f32_dspark_fused_mhc(p, stream, seq, out_executed);
                    };
                }
                if (tp_policy_.wormhole && ring_proxy_.direct_mr_active() && wormhole_roce_enabled_ &&
                    ring_alloc_.control_dev() != nullptr && ring_alloc_.dev_state() != nullptr) {
                    hooks.wormhole_roce_enabled        = true;
                    hooks.wormhole_high_m_rsag_enabled = ar_bf16_ag_enabled_ && decode_rsag_enabled_;
                    hooks.wormhole_ring_ctrl_dev       = static_cast<void*>(ring_alloc_.control_dev());
                    hooks.wormhole_ring_dev_state      = static_cast<void*>(ring_alloc_.dev_state());
                    hooks.wormhole_begin_op = [this](int M, bool high_m_rsag, bool use_pdl, cudaStream_t stream) -> bool {
                        return this->ring_wormhole_begin_op(M, high_m_rsag, use_pdl, stream);
                    };
                    hooks.wormhole_finish_allreduce_f32 = [this](float* d_out_f32, int M, bool high_m_rsag, cudaStream_t stream) -> bool {
                        return this->ring_wormhole_finish_allreduce_f32(d_out_f32, M, high_m_rsag, stream);
                    };
                    if (pdl_epilogue_enabled_) {
                        hooks.wormhole_finish_fused_mhc_epilogue = [this](
                            const __nv_bfloat16* d_h4_in,
                            const float* d_hc_post,
                            const float* d_hc_comb,
                            const float* d_next_pre_mix,
                            const __nv_bfloat16* d_next_norm_w,
                            __nv_bfloat16* d_h4_out,
                            float* d_out_rsqrt,
                            __nv_bfloat16* d_x_out,
                            uint8_t* d_act_fp8_out,
                            uint8_t* d_act_sc_out,
                            void* d_pdl_scratch,
                            int M, int H, float eps,
                            bool high_m_rsag,
                            cudaStream_t stream
                        ) -> bool {
                            return this->ring_wormhole_finish_fused_mhc_epilogue(
                                d_h4_in, d_hc_post, d_hc_comb, d_next_pre_mix, d_next_norm_w,
                                d_h4_out, d_out_rsqrt, d_x_out, d_act_fp8_out, d_act_sc_out,
                                static_cast<ds41::pdl_epilogue::PdlEpilogueScratch*>(d_pdl_scratch),
                                M, H, eps, high_m_rsag, stream);
                        };
                    }
                }
#if defined(DS41_RING_HAS_DECODE_DIRECT_MR)
                if (decode_direct_mr_enabled_ && ring_proxy_.direct_mr_active() &&
                    ring_alloc_.control_dev() != nullptr && ring_alloc_.dev_state() != nullptr) {
                    hooks.decode_direct_mr_enabled   = true;
                    hooks.lpt_wormhole_2wave_enabled = wormhole_roce_enabled_ && lpt_wormhole_2wave_enabled_;
                    hooks.direct_mr_ring_flags =
                        (rsbal_enabled_ ? ds41::comm::kRingFlagRsbalDualRail : ds41::comm::kRingFlagNone) |
                        ds41::comm::kRingFlagInlineHint;
                    hooks.direct_mr_ring_ctrl_dev  = static_cast<void*>(ring_alloc_.control_dev());
                    hooks.direct_mr_ring_dev_state = static_cast<void*>(ring_alloc_.dev_state());
                    hooks.direct_mr_select_op = [this](
                        size_t num_elems, bool bf16_ag_exact, ds41::comm::RingArSite site,
                        uint32_t& out_op, uint32_t& out_flags
                    ) -> bool {
                        return this->ring_direct_mr_select_op(num_elems, bf16_ag_exact, site, out_op, out_flags);
                    };
                    hooks.direct_mr_finish_allreduce_f32 = [this](
                        float* d_out_f32, size_t num_elems, bool use_rsag, ds41::comm::RingArSite site,
                        cudaStream_t stream
                    ) -> bool {
                        return this->ring_direct_mr_finish_allreduce_f32(d_out_f32, num_elems, use_rsag, site, stream);
                    };
                    if (pdl_epilogue_enabled_) {
                        hooks.direct_mr_finish_fused_mhc_epilogue = [this](
                            const __nv_bfloat16* d_h4_in,
                            const float* d_hc_post,
                            const float* d_hc_comb,
                            const float* d_next_pre_mix,
                            const __nv_bfloat16* d_next_norm_w,
                            __nv_bfloat16* d_h4_out,
                            float* d_out_rsqrt,
                            __nv_bfloat16* d_x_out,
                            uint8_t* d_act_fp8_out,
                            uint8_t* d_act_sc_out,
                            void* d_pdl_scratch,
                            int M, int H, float eps,
                            bool use_rsag,
                            ds41::comm::RingArSite site,
                            cudaStream_t stream
                        ) -> bool {
                            return this->ring_direct_mr_finish_fused_mhc_epilogue(
                                d_h4_in, d_hc_post, d_hc_comb, d_next_pre_mix, d_next_norm_w,
                                d_h4_out, d_out_rsqrt, d_x_out, d_act_fp8_out, d_act_sc_out,
                                static_cast<ds41::pdl_epilogue::PdlEpilogueScratch*>(d_pdl_scratch),
                                M, H, eps, use_rsag, site, stream);
                        };
                    }
                    if (hooks.lpt_wormhole_2wave_enabled) {
                        hooks.wormhole_2wave_finish_allreduce_f32 = [this](
                            float* d_out_f32, int M, cudaStream_t stream
                        ) -> bool {
                            return this->ring_wormhole_2wave_finish_allreduce_f32(d_out_f32, M, stream);
                        };
                        if (pdl_epilogue_enabled_) {
                            hooks.wormhole_2wave_finish_fused_mhc_epilogue = [this](
                                const __nv_bfloat16* d_h4_in,
                                const float* d_hc_post,
                                const float* d_hc_comb,
                                const float* d_next_pre_mix,
                                const __nv_bfloat16* d_next_norm_w,
                                __nv_bfloat16* d_h4_out,
                                float* d_out_rsqrt,
                                __nv_bfloat16* d_x_out,
                                uint8_t* d_act_fp8_out,
                                uint8_t* d_act_sc_out,
                                void* d_pdl_scratch,
                                int M, int H, float eps,
                                cudaStream_t stream
                            ) -> bool {
                                return this->ring_wormhole_2wave_finish_fused_mhc_epilogue(
                                    d_h4_in, d_hc_post, d_hc_comb, d_next_pre_mix, d_next_norm_w,
                                    d_h4_out, d_out_rsqrt, d_x_out, d_act_fp8_out, d_act_sc_out,
                                    static_cast<ds41::pdl_epilogue::PdlEpilogueScratch*>(d_pdl_scratch),
                                    M, H, eps, stream);
                            };
                        }
                    }
                    // DS41_TP3_MOE_2WAVE_AR: both waves end in the one-hop wait, only the reduce reads another order.
                    // Behind a switch both peers share one port, so there is no free cable to send early on.
                    if (ds41::tp3_moe_2wave::enabled(world_size_) && !ring_mesh_.shared_port()) {
                        hooks.mesh3_2wave_enabled = true;
                        hooks.wormhole_2wave_finish_allreduce_f32 = [this](
                            float* d_out_f32, int M, cudaStream_t stream
                        ) -> bool {
                            return this->ring_direct_mr_finish_allreduce_f32(
                                d_out_f32, static_cast<size_t>(M) * ds41::kHiddenSize, /*use_rsag=*/false,
                                ds41::comm::RingArSite::Moe, stream, /*mesh3_2wave=*/true);
                        };
                        if (pdl_epilogue_enabled_) {
                            hooks.wormhole_2wave_finish_fused_mhc_epilogue = [this](
                                const __nv_bfloat16* d_h4_in,
                                const float* d_hc_post,
                                const float* d_hc_comb,
                                const float* d_next_pre_mix,
                                const __nv_bfloat16* d_next_norm_w,
                                __nv_bfloat16* d_h4_out,
                                float* d_out_rsqrt,
                                __nv_bfloat16* d_x_out,
                                uint8_t* d_act_fp8_out,
                                uint8_t* d_act_sc_out,
                                void* d_pdl_scratch,
                                int M, int H, float eps,
                                cudaStream_t stream
                            ) -> bool {
                                return this->ring_direct_mr_finish_fused_mhc_epilogue(
                                    d_h4_in, d_hc_post, d_hc_comb, d_next_pre_mix, d_next_norm_w,
                                    d_h4_out, d_out_rsqrt, d_x_out, d_act_fp8_out, d_act_sc_out,
                                    static_cast<ds41::pdl_epilogue::PdlEpilogueScratch*>(d_pdl_scratch),
                                    M, H, eps, /*use_rsag=*/false, ds41::comm::RingArSite::Moe, stream, /*mesh3_2wave=*/true);
                            };
                        }
                    }
                    hooks.direct_mr_wait_allgather_bf16 = [this](
                        size_t elems_per_rank, cudaStream_t stream, const void* pf_ptr, size_t pf_bytes
                    ) -> bool {
                        return this->ring_direct_mr_wait_allgather_bf16(elems_per_rank, stream, pf_ptr, pf_bytes);
                    };
                    hooks.direct_mr_finish_allgather_bf16 = [this](
                        __nv_bfloat16* d_out_all, size_t elems_per_rank, cudaStream_t stream
                    ) -> bool {
                        return this->ring_direct_mr_finish_allgather_bf16(d_out_all, elems_per_rank, stream);
                    };
                }
#endif
#if defined(DS41_RING_HAS_WAIT_L2_PREFETCH)
                if (ring_wait_l2pf_enabled_) {
                    hooks.set_next_l2_prefetch = [this](
                        const void* ptr0, size_t bytes0, const void* ptr1, size_t bytes1
                    ) {
                        this->next_l2_pf_ptr0_   = ptr0;
                        this->next_l2_pf_bytes0_ = bytes0;
                        this->next_l2_pf_ptr1_   = ptr1;
                        this->next_l2_pf_bytes1_ = bytes1;
                        this->next_l2_post_ns_   = 0u;
                        this->next_l2_pf_third_  = {};
                    };
                    if (ds41::l2pf_windows::w1_tail_enabled() ||
                        ds41::l2pf_windows::wqb_full(world_size_, ds41::l2pf_windows::kWqbFullMinM) ||
                        ds41::tp3_rank2::router_requested(world_size_)) {
                        hooks.set_next_l2_prefetch_third = [this](const ds41::early_work::PfSpan& span) {
                            this->next_l2_pf_third_ = span;
                        };
                    }
                    if (ds41::l2pf_windows::mask() & ds41::l2pf_windows::kW1Post) {
                        if (this->ensure_l2_post_resources()) {
                            hooks.set_next_l2_post = [this](uint32_t budget_ns) { this->next_l2_post_ns_ = budget_ns; };
                            hooks.join_l2_post = [this](cudaStream_t stream) { this->join_l2_post(stream); };
                        } else {
                            std::fprintf(stderr, "[ds41] rank=%d WARNING: DS41_L2PF_WINDOWS bit 16: stream, event or "
                                         "cursor setup failed; post-arrival prefetch off\n", rank_);
                        }
                    }
                }
#endif
                if (tp_policy_.mhc_behind_ar) {
                    hooks.ar_overlap_supported = true;
                    hooks.set_next_ar_overlap_fn = [this](std::function<bool(cudaStream_t)> fn) {
                        this->next_ar_overlap_fn_ = std::move(fn);
                    };
                }
                if (tp_policy_.fused_mhc_epilogue && pdl_epilogue_enabled_) {
                    hooks.set_next_fused_mhc_tap = [this](ds41::mhc_behind_ar::FusedMhcTapTarget target) {
                        this->next_fused_mhc_tap_ = target;
                    };
                }
            }
            hooks.check_queued_fault = [this]() { return this->check_ring_fault(); };
            hooks.wake_proxy = [this]() { this->ring_proxy_.wake_if_sleeping(); };
            hooks.check_fault = [this]() -> bool {
                return this->drain_ring_pending();
            };
            hooks.probe_fault = [this]() -> bool {
                return this->drain_ring_pending(/*force_sync_main_stream=*/false, /*poison_on_fault=*/false);
            };
            hooks.check_fault_joined = [this](cudaStream_t s0, cudaStream_t s1) -> bool {
                return this->drain_ring_pending_joined(s0, s1);
            };
        }
        hooks.sp_prefill_enabled        = sp_prefill_enabled_;
        hooks.sp_w2_overlap_enabled     = sp_w2_overlap_enabled_;
        hooks.ring_decode_ag_enabled    = ring_direct_active() && ring_decode_ag_enabled_;
        hooks.dspark_ring_graph_enabled = ring_direct_active() && dspark_ring_graph_enabled_;
        hooks.cluster_active            = is_active();
        hooks.vision_roce_bcast_enabled = vision_roce_bcast_active();
        hooks.vision_roce_is_ring4 = sparknet_ring4();
        hooks.poison_ring               = [this]() { this->mark_poisoned(); };
        hooks.abort_transport           = [this]() noexcept { this->abort_after_vision_fault(); };
        hooks.ring_healthy_probe        = [this]() noexcept { return this->ring_healthy_probe(); };
        if (ring_alloc_.is_allocated()) {
            if (auto* hc = ring_alloc_.control_host()) {
                hooks.ring_fault_host = &hc->fault;
            }
            if (auto* dc = ring_alloc_.control_dev()) {
                hooks.ring_fault_dev = &dc->fault;
            }
        }
        // Three ranks have no host-sync BF16 AllGather to fall back to, so they need the ring one.
        if (world_size_ == 4 || (tp_policy_.gpu_ring && ring_direct_active() && ring_decode_ag_enabled_)) {
            hooks.allgather_bf16 = [this](
                const __nv_bfloat16* d_in_local, __nv_bfloat16* d_out_all,
                size_t elems_per_rank, cudaStream_t stream, uint32_t seq
            ) -> bool {
                return this->allgather_bf16(d_in_local, d_out_all, elems_per_rank, stream, seq);
            };
        }
        if (ds41::comm::ring_world_supported(world_size_)) {
#if defined(DS41_RING_HAS_ALLGATHER_BYTES)
            // Always wire graph-capturable decode byte AllGather when GpuDirectRing is active
            // (NOT gated on sp_prefill_enabled_!).
            if (ring_direct_active()) {
                hooks.allgather_decode_bytes = [this](
                    const void* d_tx, void* d_rx, size_t bytes_per_rank, cudaStream_t stream
                ) -> bool {
                    return this->ring_allgather_bytes(d_tx, d_rx, bytes_per_rank, stream);
                };
                hooks.allgather_decode_bytes_graph_capturable = true;
            }
#endif
        }
        if (tp_policy_.sp_prefill && sp_prefill_enabled_) {
            hooks.reducescatter_f32_to_bf16 = [this](
                const float* d_in, uint16_t* d_out_bf16, size_t total_elems, cudaStream_t stream, uint32_t seq
            ) -> bool {
                return this->reducescatter_f32_to_bf16(d_in, d_out_bf16, total_elems, stream, seq);
            };
#if defined(DS41_RING_HAS_ALLGATHER_BYTES)
            hooks.allgather_skips_inplace_self = ring_direct_active() && ring_prefill_ag_enabled_;
#endif
            hooks.allgather_bytes = [this](
                const void* d_in_quarter, void* d_out_full, size_t quarter_bytes, cudaStream_t stream, uint32_t seq
            ) -> bool {
                return this->allgather_bytes(d_in_quarter, d_out_full, quarter_bytes, stream, seq);
            };
#if defined(DS41_RING_HAS_ALLGATHER_BYTES)
            if (ring_direct_active() && ring_prefill_ag_enabled_) {
                hooks.broadcast_bytes = [this](
                    int root, void* d_buf, size_t nbytes, cudaStream_t stream, uint32_t /*seq*/
                ) -> bool {
                    if (this->ring_broadcast_bytes(root, d_buf, nbytes, stream)) return true;
                    poison_and_abort_ctrl();
                    return false;
                };
            }
#endif
#if defined(DS41_RING_HAS_ALLGATHER_BYTES)
            if (ring4_options().sparse_swa && ring_direct_active() && ring_proxy_.direct_mr_active() && ring_prefill_ag_enabled_) {
                hooks.swa_boundary_exchange = [this](
                    const void* d_in_quarter, void* d_out_full, size_t quarter_bytes, cudaStream_t stream
                ) -> bool {
                    if (ring_allgather_bytes(d_in_quarter, d_out_full, quarter_bytes, stream, /*comm_blocks=*/0,
                                             ds41::comm::kRingFlagSwaBoundary)) return true;
                    poison_and_abort_ctrl();
                    return false;
                };
            }
#endif
#if defined(DS41_RING_HAS_ALLGATHER_BYTES)
            if (ring_direct_active() && ring_prefill_ag_enabled_) {
                hooks.allgather_bytes_behind = [this](
                    const void* d_in_quarter, void* d_out_full, size_t quarter_bytes, cudaStream_t stream,
                    const std::function<bool()>& on_wire
                ) -> bool {
                    if (ring_allgather_bytes(d_in_quarter, d_out_full, quarter_bytes, stream, /*comm_blocks=*/0,
                                             ds41::comm::kRingFlagNone, on_wire)) return true;
                    poison_and_abort_ctrl();
                    return false;
                };
            }
#endif
            hooks.alltoall_bytes = [this](
                const void* d_in_4q, void* d_out_4q, size_t quarter_bytes, cudaStream_t stream, uint32_t seq
            ) -> bool {
                return this->alltoall_bytes(d_in_4q, d_out_4q, quarter_bytes, stream, seq);
            };
#if defined(DS41_RING_HAS_W2_DIRECT_MR_TX)
            if (ds41::prefill_p16b::w2_direct_mr_world_ok(world_size_) &&
                ring_direct_active() && ring_proxy_.direct_mr_active() && ring_prefill_rs_enabled_ &&
                !cdfp16_rs_enabled_ && ring_alloc_.control_dev() != nullptr && ring_alloc_.dev_state() != nullptr) {
                const size_t tx_peers = static_cast<size_t>(world_size_ > 1 ? world_size_ - 1 : 1);
                const size_t max_q_bytes = std::min(
                    roce_chunk_bytes_, std::min(kRingSlotTxBytes / tx_peers, kRingSlotRxBytes));
                if (max_q_bytes >= 256u * sizeof(float)) {
                    hooks.w2_direct_mr_enabled            = true;
                    hooks.w2_direct_mr_ring_slots         = ds41::comm::kGpuDirectRingSlots;
                    hooks.w2_direct_mr_max_q_bytes        = max_q_bytes;
                    hooks.w2_direct_mr_pairwise_min_bytes = ring_proxy_.pairwise_min_bytes();
                    hooks.w2_direct_mr_ring_ds            = static_cast<void*>(ring_alloc_.dev_state());
                    hooks.w2_direct_mr_reserve_tx  = [this](
                        uint32_t desc_idx, size_t q_elems, size_t pad_zero_start, size_t pad_zero_count,
                        float* d_local_q_f32, cudaStream_t stream, uint32_t pad_rank_mask
                    ) -> bool {
                        return this->ring_w2_direct_mr_reserve_tx(
                            desc_idx, q_elems, pad_zero_start, pad_zero_count, d_local_q_f32, stream, pad_rank_mask, 1ull);
                    };
                    hooks.w2_direct_mr_reserve_tx_ahead = [this](
                        uint32_t desc_idx, size_t q_elems, size_t pad_zero_start, size_t pad_zero_count,
                        float* d_local_q_f32, cudaStream_t stream, uint32_t pad_rank_mask, uint64_t seq_offset
                    ) -> bool {
                        return this->ring_w2_direct_mr_reserve_tx(
                            desc_idx, q_elems, pad_zero_start, pad_zero_count, d_local_q_f32, stream, pad_rank_mask, seq_offset);
                    };
                    hooks.w2_direct_mr_signal_tx = [this](
                        size_t q_elems, cudaStream_t stream, uint32_t desc_idx
                    ) -> bool {
                        return this->ring_w2_direct_mr_signal_tx(q_elems, stream, desc_idx);
                    };
                    hooks.w2_direct_mr_wait_reduce = [this](
                        const float* d_local_q_f32, uint16_t* d_out_bf16, uint16_t* d_out_bf16_b,
                        size_t q_elems, int dst_row_stride, int band_cols, int band_col_base,
                        int split_ma_sp, cudaStream_t stream, uint64_t seq_lag
                    ) -> bool {
                        return this->ring_w2_direct_mr_wait_reduce(
                            d_local_q_f32, d_out_bf16, d_out_bf16_b, q_elems,
                            dst_row_stride, band_cols, band_col_base, split_ma_sp, stream, seq_lag);
                    };
                    hooks.w2_direct_mr_wait_reduce_to_rows = [this](
                        const float* d_local_q_f32, uint16_t* d_out_bf16, const ds41::w2_group::RowTable& rows,
                        size_t q_elems, int dst_row_stride, int band_cols, int band_col_base,
                        cudaStream_t stream, uint64_t seq_lag, int band_slot
                    ) -> bool {
                        if (!rows.to) return false;
                        if (band_slot < 0) {
                            return this->ring_w2_direct_mr_wait_reduce(d_local_q_f32, d_out_bf16, nullptr, q_elems,
                                dst_row_stride, band_cols, band_col_base, 0, stream, seq_lag, &rows);
                        }
#if defined(DS41_RING_HAS_W2_DECOUPLED_TX)
                        return this->ring_w2_direct_mr_wait_reduce_band(d_local_q_f32, d_out_bf16, nullptr, q_elems,
                            dst_row_stride, band_cols, band_col_base, 0, stream, static_cast<uint32_t>(band_slot), &rows);
#else
                        return false;
#endif
                    };
#if defined(DS41_RING_HAS_W2_DECOUPLED_TX)
                    hooks.w2_direct_mr_signal_tx_decoupled = [this](
                        size_t q_elems, cudaStream_t stream, uint32_t desc_idx, uint32_t band_slot
                    ) -> bool {
                        return this->ring_w2_direct_mr_signal_tx_decoupled(q_elems, stream, desc_idx, band_slot);
                    };
                    hooks.w2_direct_mr_wait_reduce_band = [this](
                        const float* d_local_q_f32, uint16_t* d_out_bf16, uint16_t* d_out_bf16_b,
                        size_t q_elems, int dst_row_stride, int band_cols, int band_col_base,
                        int split_ma_sp, cudaStream_t stream, uint32_t band_slot
                    ) -> bool {
                        return this->ring_w2_direct_mr_wait_reduce_band(
                            d_local_q_f32, d_out_bf16, d_out_bf16_b, q_elems,
                            dst_row_stride, band_cols, band_col_base, split_ma_sp, stream, band_slot);
                    };
#endif
                    if (w2_direct_mr_cdfp16_enabled_ && p16l_ws_.ready()) {
                        hooks.w2_direct_mr_cdfp16_enabled     = true;
                        hooks.w2_direct_mr_cdfp16_cap_q_elems = p16l_ws_.cap_q_elems;
                        for (int p = 0; p < ds41::prefill_p16l::kP16lCyclicPlanes; ++p) {
                            hooks.w2_direct_mr_cdfp16_res16[p]   = p16l_ws_.d_res16[p];
                            hooks.w2_direct_mr_cdfp16_extra16[p] = p16l_ws_.d_extra16[p];
                        }
                        hooks.w2_direct_mr_cdfp16_reserve_tx = [this](
                            int band_idx, int num_bands, size_t q_elems, size_t max_slice_bytes, size_t r1_codes_bytes,
                            size_t pad_zero_start, size_t pad_zero_count, float* d_local_q_f32, cudaStream_t stream
                        ) -> bool {
                            return this->ring_w2_direct_mr_cdfp16_reserve_tx(
                                band_idx, num_bands, q_elems, max_slice_bytes, r1_codes_bytes,
                                pad_zero_start, pad_zero_count, d_local_q_f32, stream);
                        };
                        hooks.w2_direct_mr_cdfp16_signal_tx = [this](
                            size_t max_slice_bytes, cudaStream_t stream, uint32_t desc_idx
                        ) -> bool {
                            return this->ring_w2_direct_mr_cdfp16_signal_tx(max_slice_bytes, stream, desc_idx);
                        };
                        hooks.w2_direct_mr_cdfp16_wait_process = [this](
                            int band_idx, int num_bands, const float* d_local_q_cur, const float* d_local_q_old,
                            uint16_t* d_out_bf16, uint16_t* d_out_bf16_b,
                            size_t q_elems, size_t r1_codes_bytes, size_t bmap_bytes, size_t max_slice_bytes,
                            int dst_row_stride, int band_cols, int split_ma_sp, cudaStream_t stream
                        ) -> bool {
                            return this->ring_w2_direct_mr_cdfp16_wait_process(
                                band_idx, num_bands, d_local_q_cur, d_local_q_old,
                                d_out_bf16, d_out_bf16_b, q_elems, r1_codes_bytes, bmap_bytes,
                                max_slice_bytes, dst_row_stride, band_cols, split_ma_sp, stream);
                        };
                    }
                }
            }
#endif
#if defined(DS41_RING_HAS_FUSED_IDX_A2A)
            if (ring_direct_active() && tp_policy_.prefill_indexer) {
                hooks.ring_direct_a2a_active = ring_proxy_.direct_mr_active();
                hooks.ring_direct_a2a_max_chunk_bytes = std::min(
                    roce_chunk_bytes_, std::min(kRingSlotTxBytes / 4u, kRingSlotRxBytes));
                hooks.alltoall_idx_q = [this](
                    const void* d_iq_in, const float* d_iw_in,
                    void* d_iq_out, float* d_iw_out,
                    int m_sp, cudaStream_t stream
                ) -> bool {
                    return this->ring_alltoall_idx_q(d_iq_in, d_iw_in, d_iq_out, d_iw_out, m_sp, stream);
                };
                hooks.alltoall_idx_topk = [this](
                    const int32_t* d_topk_in, const int32_t* d_topk_n_in,
                    int32_t* d_topk_out, int32_t* d_topk_n_out,
                    int m_sp, cudaStream_t stream
                ) -> bool {
                    return this->ring_alltoall_idx_topk(d_topk_in, d_topk_n_in, d_topk_out, d_topk_n_out, m_sp, stream);
                };
            }
#endif
        }
        return hooks;
    }

    // world_size 3: the links to rank + 1 and rank + 2. Null if a link is missing.
    std::pair<ds41::comm::DualRailRoceLink*, ds41::comm::DualRailRoceLink*> ring3_links() const noexcept {
        return {peer_link(0), peer_link(1)};
    }

    // Exchange step of the ds41_mesh3.hpp collectives. The time goes to allreduce_roce_ms, like every
    // four-rank hop of the same collectives.
    bool ring3_exchange(
        ds41::comm::DualRailRoceLink& next, ds41::comm::DualRailRoceLink& prev, size_t nbytes, uint32_t seq
    ) {
        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        const auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (!ds41::comm::Ring3Exchange{}(next, prev, nbytes, seq)) return false;
        if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
        return true;
    }

    // Disjoint-owner BF16 gather across ranks via hypercube RoCE (used by split TP4 Engram shards).
    // Uses up to 8 MiB wire chunks (4 MiB/rail dual-rail RSBAL, bounded fail-closed by
    // `roce_chunk_bytes_`, `kRoceBufBytes`, and `link->direct_wire_capacity_bytes()`)
    // + zero-copy hop0->hop1 chaining + 8-thread ARM NEON bitwise OR (0-ULP exact!).
    bool hypercube_gather_disjoint_bf16(__nv_bfloat16* h_buf, size_t num_elems, bool from_bg_thread = false) {
        if (world_size_ <= 1 || num_elems == 0) return true;
        if (poisoned_) return false;
        if (!from_bg_thread) {
            if (!drain_legacy_qp_gpu_reads()) return false;
        } else if (!check_ring_fault(/*from_bg_thread=*/true)) {
            return false;
        }
        auto fail_op = [&]() noexcept -> bool {
            if (!from_bg_thread) poisoned_ = true;
            return false;
        };
        if (world_size_ == 3) {
            // The host all-reduce uses the same two links, so only the engine thread may gather.
            const auto [next, prev] = ring3_links();
            if (from_bg_thread || !next || !prev) return fail_op();
            auto par = [this](size_t count, auto&& body) {
                if (count >= 524288u) ar_pool_.parallel_for(count, 65536u, body);
                else body(size_t(0), count);
            };
            const size_t max_chunk = std::min<size_t>(roce_chunk_bytes_, std::min<size_t>(kRoceBufBytes, 8u * 1024u * 1024u));
            return ds41::comm::ring3_host_gather_disjoint_u16(
                       rank_, *next, *prev, reinterpret_cast<uint16_t*>(h_buf), num_elems, max_chunk, engram_seq_, par)
                ? true : fail_op();
        }
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) {
            return sparknet_.host_gather_disjoint_bf16(h_buf, num_elems) ? true : fail_op();
        }
#endif

        const int hops = (world_size_ == 4) ? 2 : 1;
        const int peer0 = rank_ ^ 1;
        auto* link0 = peer_links_[static_cast<size_t>(peer0)].get();
        const int peer1 = (hops == 2) ? (rank_ ^ 2) : -1;
        auto* link1 = (hops == 2) ? peer_links_[static_cast<size_t>(peer1)].get() : nullptr;
        if (!link0 || (hops == 2 && !link1)) {
            return fail_op();
        }

        const size_t cap0 = link0->direct_wire_capacity_bytes();
        const size_t cap1 = (hops == 2) ? link1->direct_wire_capacity_bytes() : cap0;
        const size_t wire_cap = std::min<size_t>(kRoceBufBytes, std::min(cap0, cap1));
        const size_t chunk_bytes = std::min<size_t>(
            roce_chunk_bytes_, std::min<size_t>(wire_cap, 8u * 1024u * 1024u));
        if (chunk_bytes < sizeof(uint16_t)) {
            return fail_op();
        }
        const size_t max_elems = chunk_bytes / sizeof(uint16_t);
        // 1 MiB (512K BF16 elems) threshold keeps M<=64 decode 0-futex inline
        // while 4K/8K prefill and M=96 fused decode use all 8 ar_pool_ cores!
        constexpr size_t kEngramOrParallelMinElems = 524288u;
        const bool use_par_or = !from_bg_thread;
        auto* u16 = reinterpret_cast<uint16_t*>(h_buf);
        const uint32_t base_seq = engram_seq_++;

        for (size_t off = 0; off < num_elems; off += max_elems) {
            const size_t cnt = std::min(max_elems, num_elems - off);
            const size_t nbytes = cnt * sizeof(uint16_t);
            const bool rsbal = rsbal_enabled_ && (nbytes >= 16384u);

            if (nbytes > link0->direct_wire_capacity_bytes()) {
                return fail_op();
            }
            // Copy local slice into link0->tx (8-thread parallel >= 1048576 elems = 2 MiB!)
            auto* tx0 = reinterpret_cast<uint16_t*>(link0->direct_wire_send_ptr());
            if (use_par_or && cnt >= kEngramOrParallelMinElems) {
                ar_pool_.parallel_for(cnt, 65536u, [&](size_t s, size_t e) {
                    std::memcpy(tx0 + s, u16 + off + s, (e - s) * sizeof(uint16_t));
                });
            } else {
                std::memcpy(tx0, u16 + off, nbytes);
            }
            if (!link0->exchange_full_duplex(nbytes, base_seq, rsbal)) {
                return fail_op();
            }
            const auto* rem0 = reinterpret_cast<const uint16_t*>(link0->direct_wire_recv_ptr());

            if (hops == 1) {
                auto* dst = u16 + off;
                if (use_par_or && cnt >= kEngramOrParallelMinElems) {
                    ar_pool_.parallel_for(cnt, 65536u, [&](size_t s, size_t e) {
                        ds41::comm::ds41_or_u16_exact(tx0 + s, rem0 + s, dst + s, e - s);
                    });
                } else {
                    ds41::comm::ds41_or_u16_exact(tx0, rem0, dst, cnt);
                }
            } else {
                if (nbytes > link1->direct_wire_capacity_bytes()) {
                    return fail_op();
                }
                // Hop 0 OR directly into link1->tx (eliminates redundant memcpy before Hop 1!)
                auto* tx1 = reinterpret_cast<uint16_t*>(link1->direct_wire_send_ptr());
                if (use_par_or && cnt >= kEngramOrParallelMinElems) {
                    ar_pool_.parallel_for(cnt, 65536u, [&](size_t s, size_t e) {
                        ds41::comm::ds41_or_u16_exact(tx0 + s, rem0 + s, tx1 + s, e - s);
                    });
                } else {
                    ds41::comm::ds41_or_u16_exact(tx0, rem0, tx1, cnt);
                }
                if (!link1->exchange_full_duplex(nbytes, base_seq + 1u, rsbal)) {
                    return fail_op();
                }
                const auto* rem1 = reinterpret_cast<const uint16_t*>(link1->direct_wire_recv_ptr());
                auto* dst = u16 + off;
                if (use_par_or && cnt >= kEngramOrParallelMinElems) {
                    ar_pool_.parallel_for(cnt, 65536u, [&](size_t s, size_t e) {
                        ds41::comm::ds41_or_u16_exact(tx1 + s, rem1 + s, dst + s, e - s);
                    });
                } else {
                    ds41::comm::ds41_or_u16_exact(tx1, rem1, dst, cnt);
                }
            }
        }
        return true;
    }

    // SP-Quarter Direct Disjoint-Owner BF16 ReduceScatter (W=4, 0.75*S vs 2.0*S AllGather!):
    //   - Cuts prefill Engram RoCE wire volume AND host CPU memcpy/OR work by 2.67x (-62.5%)!
    //   - Raises chunk size from 1 MiB -> 8 MiB (4 MiB/rail dual-rail RSBAL, bounded fail-closed
    //     by `roce_chunk_bytes_`, `kRoceBufBytes`, and `direct_wire_capacity_bytes()`) AND fuses Pair-B
    //     Hop 0 OR directly into `link1->tx` (eliminating 100% of Hop-1 memcpy & intermediate DRAM write!).
    //   - Leaves rank `r`'s exact gathered quarter `(r0|r1)|(r2|r3)` in `h_buf + r * (total_elems/4)`.
    //   - 100% 0-ULP bit-identical to `hypercube_gather_disjoint_bf16` on every row in rank `r`'s quarter!
    bool hypercube_reducescatter_disjoint_bf16(__nv_bfloat16* h_buf, size_t total_elems) {
        if (world_size_ <= 1 || total_elems == 0u) return true;
        if (world_size_ != 4 || (total_elems % 4u) != 0u) {
            return hypercube_gather_disjoint_bf16(h_buf, total_elems);
        }
        if (poisoned_) return false;
        if (!drain_legacy_qp_gpu_reads()) return false;
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) {
            if (!sparknet_.host_reducescatter_disjoint_bf16(h_buf, total_elems)) {
                poisoned_ = true;
                return false;
            }
            return true;
        }
#endif

        const int peer0 = rank_ ^ 1;
        const int peer1 = rank_ ^ 2;
        auto* link0 = peer_links_[static_cast<size_t>(peer0)].get();
        auto* link1 = peer_links_[static_cast<size_t>(peer1)].get();
        if (!link0 || !link1) {
            poisoned_ = true;
            return false;
        }

        const size_t q_elems = total_elems / 4u;
        const size_t wire_cap = std::min<size_t>(
            kRoceBufBytes,
            std::min(link0->direct_wire_capacity_bytes(), link1->direct_wire_capacity_bytes()));
        const size_t chunk_bytes = std::min<size_t>(
            roce_chunk_bytes_, std::min<size_t>(wire_cap, 8u * 1024u * 1024u));
        if (chunk_bytes < sizeof(uint16_t)) {
            poisoned_ = true;
            return false;
        }
        const size_t max_elems = chunk_bytes / sizeof(uint16_t);
        constexpr size_t kEngramOrParallelMinElems = 524288u;
        auto* u16 = reinterpret_cast<uint16_t*>(h_buf);

        // Disjoint 4-quarter partition for rank r:
        //   my_q   = r      (final owned quarter for rank r)
        //   s_my   = r ^ 1  (peer0's my_q, sent to peer0 in Phase 1)
        //   peer_q = r ^ 2  (peer1's my_q, reduced from {r, r^1} in Phase 2 directly into link1->tx!)
        //   s_peer = r ^ 3  (peer0's peer_q, sent to peer0 in Phase 2)
        const size_t my_q   = static_cast<size_t>(rank_);
        const size_t s_my   = static_cast<size_t>(rank_ ^ 1);
        const size_t peer_q = static_cast<size_t>(rank_ ^ 2);
        const size_t s_peer = static_cast<size_t>(rank_ ^ 3);

        uint16_t* my_base     = u16 + my_q   * q_elems;
        uint16_t* s_my_base   = u16 + s_my   * q_elems;
        uint16_t* peer_base   = u16 + peer_q * q_elems;
        uint16_t* s_peer_base = u16 + s_peer * q_elems;

        // Phase 1 (0.25*S on link0): exchange `s_my` with `rank^1` -> `my_base = local_r[my_q] | local_{r^1}[my_q]`.
        for (size_t off = 0u; off < q_elems; off += max_elems) {
            const size_t cnt = std::min(max_elems, q_elems - off);
            const size_t nbytes = cnt * sizeof(uint16_t);
            const bool rsbal = rsbal_enabled_ && (nbytes >= 16384u);
            if (nbytes > link0->direct_wire_capacity_bytes()) {
                poisoned_ = true;
                return false;
            }
            auto* tx0 = reinterpret_cast<uint16_t*>(link0->direct_wire_send_ptr());
            if (cnt >= kEngramOrParallelMinElems) {
                ar_pool_.parallel_for(cnt, 65536u, [&](size_t s, size_t e) {
                    std::memcpy(tx0 + s, s_my_base + off + s, (e - s) * sizeof(uint16_t));
                });
            } else {
                std::memcpy(tx0, s_my_base + off, nbytes);
            }
            if (!link0->exchange_full_duplex(nbytes, engram_seq_++, rsbal)) {
                poisoned_ = true;
                return false;
            }
            const auto* rem0 = reinterpret_cast<const uint16_t*>(link0->direct_wire_recv_ptr());
            uint16_t* dst = my_base + off;
            if (cnt >= kEngramOrParallelMinElems) {
                ar_pool_.parallel_for(cnt, 65536u, [&](size_t s, size_t e) {
                    ds41::comm::ds41_or_u16_exact(dst + s, rem0 + s, dst + s, e - s);
                });
            } else {
                ds41::comm::ds41_or_u16_exact(dst, rem0, dst, cnt);
            }
        }

        // Phase 2 (0.50*S fused zero-copy: link0 -> link1->tx -> my_base):
        //   1. Exchange `s_peer` on link0 -> `rem0 = local_{r^1}[peer_q]`.
        //   2. OR `peer_base | rem0` directly into `link1->tx` (0 intermediate DRAM write, 0 Hop-1 memcpy!).
        //   3. Exchange `link1->tx` on link1 -> `rem1 = local_{r^2}[my_q] | local_{r^3}[my_q]`.
        //   4. OR `my_base | rem1` -> `my_base` holds exact `(r0|r1)|(r2|r3)` for quarter `rank_`!
        for (size_t off = 0u; off < q_elems; off += max_elems) {
            const size_t cnt = std::min(max_elems, q_elems - off);
            const size_t nbytes = cnt * sizeof(uint16_t);
            const bool rsbal = rsbal_enabled_ && (nbytes >= 16384u);
            if (nbytes > link0->direct_wire_capacity_bytes() ||
                nbytes > link1->direct_wire_capacity_bytes()) {
                poisoned_ = true;
                return false;
            }
            auto* tx0 = reinterpret_cast<uint16_t*>(link0->direct_wire_send_ptr());
            if (cnt >= kEngramOrParallelMinElems) {
                ar_pool_.parallel_for(cnt, 65536u, [&](size_t s, size_t e) {
                    std::memcpy(tx0 + s, s_peer_base + off + s, (e - s) * sizeof(uint16_t));
                });
            } else {
                std::memcpy(tx0, s_peer_base + off, nbytes);
            }
            if (!link0->exchange_full_duplex(nbytes, engram_seq_++, rsbal)) {
                poisoned_ = true;
                return false;
            }
            const auto* rem0 = reinterpret_cast<const uint16_t*>(link0->direct_wire_recv_ptr());
            auto* tx1 = reinterpret_cast<uint16_t*>(link1->direct_wire_send_ptr());
            const uint16_t* peer_src = peer_base + off;
            if (cnt >= kEngramOrParallelMinElems) {
                ar_pool_.parallel_for(cnt, 65536u, [&](size_t s, size_t e) {
                    ds41::comm::ds41_or_u16_exact(peer_src + s, rem0 + s, tx1 + s, e - s);
                });
            } else {
                ds41::comm::ds41_or_u16_exact(peer_src, rem0, tx1, cnt);
            }
            if (!link1->exchange_full_duplex(nbytes, engram_seq_++, rsbal)) {
                poisoned_ = true;
                return false;
            }
            const auto* rem1 = reinterpret_cast<const uint16_t*>(link1->direct_wire_recv_ptr());
            uint16_t* dst = my_base + off;
            if (cnt >= kEngramOrParallelMinElems) {
                ar_pool_.parallel_for(cnt, 65536u, [&](size_t s, size_t e) {
                    ds41::comm::ds41_or_u16_exact(dst + s, rem1 + s, dst + s, e - s);
                });
            } else {
                ds41::comm::ds41_or_u16_exact(dst, rem1, dst, cnt);
            }
        }
        return true;
    }

    // 1-Hop Pairwise 1-Factorization Sparse Packed MXFP8+UE8M0 All-to-All (W=4).
    // Exchanges ONLY rank r's locally-owned 268 B entries (4 B (local_m << 5 | head_idx) header
    // + 264 B raw FP8+UE8M0 row) destined for each peer q != r across 3 congestion-free phases
    // (r^1, r^2, r^3):
    //   - Cuts Engram SP-prefill RoCE traffic by ~7.64x (75.5 MB -> ~9.88 MB @ M=8192!).
    //   - Zero 2-hop forwarding, zero 100 MB BF16 zero-fill, zero bitwise-OR pass, zero RX copy!
    //   - Invokes `on_rx_entries(rx_ptr, valid_rx_entries)` directly on `link->direct_wire_recv_ptr()`
    //     so the caller dequantizes each peer's incoming 268 B rows straight into rank r's quarter.
    // Three ranks exchange with both peers at once (ring3_host_exchange_entries): 11.2 MiB per peer for the
    // 16,384 rows of a full chunk, where the dense gather sends 192 MiB.
    template <typename OnRxFn>
    bool exchange_engram_sparse_a2a_268b(
        const std::array<std::vector<uint8_t>, 4>& tx_by_dst,
        size_t max_rx_entries_per_peer,
        OnRxFn&& on_rx_entries,
        size_t* out_total_rx_entries = nullptr,
        bool from_bg_thread = false
    ) {
        if (out_total_rx_entries) *out_total_rx_entries = 0u;
        if (world_size_ <= 1) return true;
        auto fail_op = [&]() noexcept -> bool {
            if (!from_bg_thread) poisoned_ = true;
            return false;
        };
        if (!ds41::tp::ring_world(world_size_) || poisoned_) {
            return fail_op();
        }
        if (!from_bg_thread) {
            if (!drain_legacy_qp_gpu_reads()) return false;
        } else if (!check_ring_fault(/*from_bg_thread=*/true)) {
            return false;
        }
        if (world_size_ == 3) {
            // The host all-reduce uses the same two links, so only the engine thread may exchange rows.
            const size_t n = static_cast<size_t>(ds41::tp::peer_rank(rank_, 0, 3));
            const size_t p = static_cast<size_t>(ds41::tp::peer_rank(rank_, 1, 3));
            const auto [next, prev] = ring3_links();
            constexpr size_t kEntry = ds41::engram::kSparseA2aEntryBytes;
            if (from_bg_thread || !next || !prev || tx_by_dst[n].size() % kEntry != 0u || tx_by_dst[p].size() % kEntry != 0u) {
                return fail_op();
            }
            auto par = [this](size_t bytes, auto&& body) {
                if (bytes >= 1048576u) ar_pool_.parallel_for(bytes, 65536u, body);
                else body(size_t(0), bytes);
            };
            if (!ds41::comm::ring3_host_exchange_entries(
                    *next, *prev, {tx_by_dst[n].data(), tx_by_dst[n].size() / kEntry},
                    {tx_by_dst[p].data(), tx_by_dst[p].size() / kEntry}, kEntry, max_rx_entries_per_peer,
                    std::min<size_t>(roce_chunk_bytes_, kRoceBufBytes), engram_seq_, par, on_rx_entries,
                    out_total_rx_entries)) {
                std::fprintf(stderr, "[ds41_engine] rank=%d FATAL: sparse Engram exchange failed (at most %zu rows per peer)\n",
                             rank_, max_rx_entries_per_peer);
                return fail_op();
            }
            return true;
        }
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) {
            return sparknet_.host_exchange_engram_sparse_a2a_268b(
                tx_by_dst, max_rx_entries_per_peer, on_rx_entries, out_total_rx_entries)
                ? true : fail_op();
        }
#endif

        constexpr size_t kEntryBytes = ds41::engram::kSparseA2aEntryBytes; // 268 B
        constexpr size_t kCopyParallelMinBytes = 1048576u; // 1 MiB threshold

        size_t total_rx_entries = 0u;

        // 1-factorization over W=4 (or single 1-peer exchange at W=2):
        // phase k -> ring_peer_rank(rank_, k, world_size_).
        for (int phase = 0; phase < world_size_ - 1; ++phase) {
            const int peer = ds41::comm::ring_peer_rank(rank_, phase, world_size_);
            auto* link = peer_links_[static_cast<size_t>(peer)].get();
            if (!link) {
                return fail_op();
            }
            const auto& tx_vec = tx_by_dst[static_cast<size_t>(peer)];
            if ((tx_vec.size() % kEntryBytes) != 0u) {
                return fail_op();
            }
            const uint64_t tx_entries = static_cast<uint64_t>(tx_vec.size() / kEntryBytes);

            // Step A: Exact 8-byte entry-count header exchange (inline single-rail RDMA_WRITE_WITH_IMM)
            if (sizeof(uint64_t) > link->direct_wire_capacity_bytes()) {
                return fail_op();
            }
            std::memcpy(link->direct_wire_send_ptr(), &tx_entries, sizeof(uint64_t));
            if (!link->exchange_full_duplex(sizeof(uint64_t), engram_seq_++, /*force_dual_rail=*/false)) {
                return fail_op();
            }
            uint64_t rx_entries = 0u;
            std::memcpy(&rx_entries, link->direct_wire_recv_ptr(), sizeof(uint64_t));
            if (rx_entries > static_cast<uint64_t>(max_rx_entries_per_peer)) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d FATAL: Engram sparse A2A peer=%d sent rx_entries=%llu > max=%zu\n",
                    rank_, peer, static_cast<unsigned long long>(rx_entries), max_rx_entries_per_peer);
                return fail_op();
            }

            // Step B: Symmetric chunked 268 B payload exchange (1 chunk for M <= ~40K!)
            const uint64_t sym_entries = std::max(tx_entries, rx_entries);
            if (sym_entries == 0u) continue;

            const size_t wire_cap = std::min<size_t>(kRoceBufBytes, link->direct_wire_capacity_bytes());
            const size_t max_chunk_bytes = std::min<size_t>(roce_chunk_bytes_, wire_cap);
            const size_t max_chunk_entries = max_chunk_bytes / kEntryBytes;
            if (max_chunk_entries == 0u) {
                return fail_op();
            }

            for (uint64_t off_e = 0u; off_e < sym_entries; off_e += static_cast<uint64_t>(max_chunk_entries)) {
                const size_t chunk_e = static_cast<size_t>(
                    std::min<uint64_t>(static_cast<uint64_t>(max_chunk_entries), sym_entries - off_e));
                const size_t chunk_bytes = chunk_e * kEntryBytes;
                const bool rsbal = rsbal_enabled_ && (chunk_bytes >= 16384u);

                const size_t valid_tx_e = (off_e < tx_entries)
                    ? static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(chunk_e), tx_entries - off_e))
                    : 0u;
                uint8_t* tx_dst = link->direct_wire_send_ptr();
                if (valid_tx_e > 0u) {
                    const uint8_t* tx_src = tx_vec.data() + static_cast<size_t>(off_e) * kEntryBytes;
                    const size_t copy_bytes = valid_tx_e * kEntryBytes;
                    if (copy_bytes >= kCopyParallelMinBytes) {
                        ar_pool_.parallel_for(copy_bytes, 65536u, [&](size_t s, size_t e) {
                            std::memcpy(tx_dst + s, tx_src + s, e - s);
                        });
                    } else {
                        std::memcpy(tx_dst, tx_src, copy_bytes);
                    }
                }
                if (valid_tx_e < chunk_e) {
                    const size_t pad_off = valid_tx_e * kEntryBytes;
                    std::memset(tx_dst + pad_off, 0, chunk_bytes - pad_off);
                }

                if (!link->exchange_full_duplex(chunk_bytes, engram_seq_++, rsbal)) {
                    return fail_op();
                }

                const size_t valid_rx_e = (off_e < rx_entries)
                    ? static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(chunk_e), rx_entries - off_e))
                    : 0u;
                if (valid_rx_e > 0u) {
                    if (!on_rx_entries(link->direct_wire_recv_ptr(), valid_rx_e)) {
                        return fail_op();
                    }
                    total_rx_entries += valid_rx_e;
                }
            }
        }

        if (out_total_rx_entries) *out_total_rx_entries = total_rx_entries;
        return true;
    }

    // Compact 268 B Raw MXFP8+UE8M0 Decode Hypercube AllGather (W=4, M <= 96).
    // Exchanges ONLY locally owned 268 B entries ([uint32_t flat_row_idx, uint8_t raw264[264]])
    // across 2 hypercube hops (peer0 = rank^1, peer1 = rank^2), then scatters directly into
    // `dst_raw_buf` ([total_expected_rows, 264]):
    //   - Cuts decode RoCE wire volume by 5-7.5x (e.g. 51 KiB Hop 0 vs 384 KiB dense BF16 @ M=32!)
    //   - Eliminates 384 KiB zero-fill memset, 384 KiB CPU bitwise-OR, and CPU BF16 dequant!
    //   - Strictly fail-closed on count/bounds/transport errors; 0-ULP bit-exact!
    bool hypercube_allgather_compact_268b(
        const uint8_t* local_entries_268b,
        size_t local_count,
        size_t total_expected_rows,
        uint8_t* dst_raw_buf,
        bool from_bg_thread = false
    ) {
        if (total_expected_rows == 0u) return true;
        auto fail_op = [&]() noexcept -> bool {
            if (!from_bg_thread) poisoned_ = true;
            return false;
        };
        if ((local_count > 0u && !local_entries_268b) || !dst_raw_buf || local_count > total_expected_rows ||
            total_expected_rows > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            return fail_op();
        }
        if (world_size_ <= 1) {
            if (local_count != total_expected_rows) return fail_op();
            const uint32_t max_rows_u32 = static_cast<uint32_t>(total_expected_rows);
            for (size_t i = 0u; i < local_count; ++i) {
                const uint8_t* ent = local_entries_268b + i * ds41::engram_dpf::kDecodeCompactEntryBytes;
                uint32_t idx = 0u;
                if (!ds41::engram_dpf::read_decode_compact_entry_idx(ent, max_rows_u32, idx)) {
                    return fail_op();
                }
                std::memcpy(
                    dst_raw_buf + static_cast<size_t>(idx) * ds41::engram::kPhysicalRowBytes,
                    ent + ds41::engram_dpf::kDecodeCompactHdrBytes,
                    ds41::engram::kPhysicalRowBytes);
            }
            return true;
        }
        if (!tp_policy_.compact_engram || poisoned_ || rank_ < 0 || rank_ >= world_size_) {
            return fail_op();
        }
        if (!from_bg_thread) {
            if (!drain_legacy_qp_gpu_reads()) return false;
        } else if (!check_ring_fault(/*from_bg_thread=*/true)) {
            return false;
        }
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) {
            const uint32_t max_rows_u32 = static_cast<uint32_t>(total_expected_rows);
            auto scatter_fn = [&](const uint8_t* entries, size_t cnt) noexcept -> bool {
                for (size_t i = 0u; i < cnt; ++i) {
                    const uint8_t* ent = entries + i * ds41::engram_dpf::kDecodeCompactEntryBytes;
                    uint32_t idx = 0u;
                    if (!ds41::engram_dpf::read_decode_compact_entry_idx(ent, max_rows_u32, idx)) {
                        return false;
                    }
                    std::memcpy(
                        dst_raw_buf + static_cast<size_t>(idx) * ds41::engram::kPhysicalRowBytes,
                        ent + ds41::engram_dpf::kDecodeCompactHdrBytes,
                        ds41::engram::kPhysicalRowBytes);
                }
                return true;
            };
            return sparknet_.host_allgather_compact_268b(
                local_entries_268b, local_count, total_expected_rows, scatter_fn)
                ? true : fail_op();
        }
#endif

        const int hops = (world_size_ == 4) ? 2 : 1;
        auto* link0 = peer_links_[static_cast<size_t>(rank_ ^ 1)].get();
        auto* link1 = (hops == 2) ? peer_links_[static_cast<size_t>(rank_ ^ 2)].get() : nullptr;
        if (!link0 || (hops == 2 && !link1)) {
            return fail_op();
        }
        constexpr size_t kEntryBytes = ds41::engram_dpf::kDecodeCompactEntryBytes; // 268 B
        const size_t link_cap = (hops == 2)
            ? std::min(link0->direct_wire_capacity_bytes(), link1->direct_wire_capacity_bytes())
            : link0->direct_wire_capacity_bytes();
        const size_t wire_cap = std::min<size_t>(kRoceBufBytes, link_cap);
        if (total_expected_rows > wire_cap / kEntryBytes || sizeof(uint64_t) > wire_cap) {
            return fail_op();
        }
        const uint32_t max_rows_u32 = static_cast<uint32_t>(total_expected_rows);

        auto scatter_entries = [&](const uint8_t* entries, size_t cnt) noexcept -> bool {
            for (size_t i = 0u; i < cnt; ++i) {
                const uint8_t* ent = entries + i * kEntryBytes;
                uint32_t idx = 0u;
                if (!ds41::engram_dpf::read_decode_compact_entry_idx(ent, max_rows_u32, idx)) {
                    return false;
                }
                std::memcpy(
                    dst_raw_buf + static_cast<size_t>(idx) * ds41::engram::kPhysicalRowBytes,
                    ent + ds41::engram_dpf::kDecodeCompactHdrBytes,
                    ds41::engram::kPhysicalRowBytes);
            }
            return true;
        };

        // Pre-allocate sequence numbers unconditionally for active hops so `engram_seq_`
        // ALWAYS advances identically across all ranks (+2 on W=2, +4 on W=4) even when
        // a rank pair has `sym0 == 0` on small decode batches!
        const uint32_t seq_h0_cnt  = engram_seq_++;
        const uint32_t seq_h0_data = engram_seq_++;
        const uint32_t seq_h1_cnt  = (hops == 2) ? engram_seq_++ : 0u;
        const uint32_t seq_h1_data = (hops == 2) ? engram_seq_++ : 0u;

        // Hop 0 (rank ^ 1): 8B count exchange + compact payload exchange
        const uint64_t tx0_cnt = static_cast<uint64_t>(local_count);
        std::memcpy(link0->direct_wire_send_ptr(), &tx0_cnt, sizeof(uint64_t));
        if (!link0->exchange_full_duplex(sizeof(uint64_t), seq_h0_cnt, /*force_dual_rail=*/false)) {
            return fail_op();
        }
        uint64_t rx0_cnt = 0u;
        std::memcpy(&rx0_cnt, link0->direct_wire_recv_ptr(), sizeof(uint64_t));
        const uint64_t expected_u64 = static_cast<uint64_t>(total_expected_rows);
        if (tx0_cnt > expected_u64 ||
            (hops == 1 ? (rx0_cnt != expected_u64 - tx0_cnt) : (rx0_cnt > expected_u64 - tx0_cnt))) {
            return fail_op();
        }

        const uint64_t sym0 = std::max(tx0_cnt, rx0_cnt);
        if (sym0 > 0u) {
            const size_t nbytes0 = static_cast<size_t>(sym0) * kEntryBytes;
            const bool rsbal0 = rsbal_enabled_ && (nbytes0 >= 16384u);
            uint8_t* tx0 = link0->direct_wire_send_ptr();
            if (local_count > 0u) {
                std::memcpy(tx0, local_entries_268b, local_count * kEntryBytes);
            }
            if (local_count < static_cast<size_t>(sym0)) {
                std::memset(tx0 + local_count * kEntryBytes, 0, (static_cast<size_t>(sym0) - local_count) * kEntryBytes);
            }
            if (!link0->exchange_full_duplex(nbytes0, seq_h0_data, rsbal0)) {
                return fail_op();
            }
        }
        const uint8_t* rx0_ptr = link0->direct_wire_recv_ptr();

        // Scatter local + peer0 into dst_raw_buf (final on W=2; also pack pair [local | peer0] for Hop 1 on W=4).
        if (local_count > 0u && !scatter_entries(local_entries_268b, local_count)) {
            return fail_op();
        }
        if (rx0_cnt > 0u && !scatter_entries(rx0_ptr, static_cast<size_t>(rx0_cnt))) {
            return fail_op();
        }
        if (hops == 1) {
            return true;
        }

        // Hop 1 (rank ^ 2): 8B pair-count exchange + compact pair payload exchange
        const uint64_t pair_cnt = tx0_cnt + rx0_cnt;
        std::memcpy(link1->direct_wire_send_ptr(), &pair_cnt, sizeof(uint64_t));
        if (!link1->exchange_full_duplex(sizeof(uint64_t), seq_h1_cnt, /*force_dual_rail=*/false)) {
            return fail_op();
        }
        uint64_t rem_pair_cnt = 0u;
        std::memcpy(&rem_pair_cnt, link1->direct_wire_recv_ptr(), sizeof(uint64_t));
        if (pair_cnt > expected_u64 || rem_pair_cnt != expected_u64 - pair_cnt) {
            return fail_op();
        }

        const uint64_t sym1 = std::max(pair_cnt, rem_pair_cnt);
        if (sym1 > 0u) {
            const size_t nbytes1 = static_cast<size_t>(sym1) * kEntryBytes;
            const bool rsbal1 = rsbal_enabled_ && (nbytes1 >= 16384u);
            uint8_t* tx1 = link1->direct_wire_send_ptr();
            if (local_count > 0u) {
                std::memcpy(tx1, local_entries_268b, local_count * kEntryBytes);
            }
            if (rx0_cnt > 0u) {
                std::memcpy(tx1 + local_count * kEntryBytes, rx0_ptr, static_cast<size_t>(rx0_cnt) * kEntryBytes);
            }
            if (pair_cnt < sym1) {
                std::memset(tx1 + static_cast<size_t>(pair_cnt) * kEntryBytes, 0,
                            static_cast<size_t>(sym1 - pair_cnt) * kEntryBytes);
            }
            if (!link1->exchange_full_duplex(nbytes1, seq_h1_data, rsbal1)) {
                return fail_op();
            }
            if (rem_pair_cnt > 0u && !scatter_entries(link1->direct_wire_recv_ptr(), static_cast<size_t>(rem_pair_cnt))) {
                return fail_op();
            }
        }
        return true;
    }

    // Pre-warm `ar_pool_` worker threads at startup before step-thread pinning or prompt 1.
    void pretouch_host_buffers() noexcept {
        std::atomic<uint64_t> sink{0u};
        ar_pool_.parallel_for(8u, 1u, [&](size_t s, size_t e) {
            sink.fetch_add(static_cast<uint64_t>(e - s), std::memory_order_relaxed);
        });
    }

    // Target 2: Unified control broadcast over dedicated Rail-0 RDMA Control Channel
    // (one control slot, parallel IBV_SEND_INLINE for <= 256 B -> ~2 us) with strict-FIFO TCP fallback.
    bool broadcast_ctrl_packet(
        const void* data,
        size_t len,
        bool force_tcp = false,
        const std::chrono::steady_clock::time_point* deadline = nullptr,
        bool allow_burst = false
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (!data || len == 0u || poisoned_) return false;
        ++ctrl_broadcast_epoch_;
        if (prof_active_.load(std::memory_order_relaxed) && prof_) {
            prof_->ctrl_bcast_calls++;
        }

        const ds41::ctrl::RdmaCtrlState rdma_state = rdma_ctrl_state();
        if (rdma_state == ds41::ctrl::RdmaCtrlState::NegotiatedButFailed) {
            abort_after_rdma_ctrl_fault("before a command");
            return false;
        }
        if (const uint32_t frames = ds41::prefill_ctrl::plan_burst(
                roce_prefill_ctrl_ && allow_burst, rdma_state == ds41::ctrl::RdmaCtrlState::ActiveHealthy,
                force_tcp, tcp_barrier_needed_, len,
                rdma_ctrl_max_payload(), unacked_rdma_ctrl_);
            frames > 0u) {
            return broadcast_ctrl_burst(data, len, frames, deadline);
        }

        const ds41::ctrl::CtrlSendPlan plan = ds41::ctrl::plan_ctrl_send(
            rdma_state, len, unacked_rdma_ctrl_, force_tcp, rdma_ctrl_max_payload());
        if (plan.fail_closed) {
            abort_after_rdma_ctrl_fault("before a command");
            return false;
        }

        if (plan.use_rdma) {
            // Drain either a full RDMA credit window OR any prior unacknowledged TCP control
            // packet before returning to RDMA so RDMA can never overtake an earlier TCP command!
            if (plan.need_credit_sync_ack || tcp_barrier_needed_) {
                const auto default_sync_dl =
                    std::chrono::steady_clock::now() + std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs);
                const auto sync_deadline = (deadline && *deadline < default_sync_dl)
                    ? *deadline
                    : default_sync_dl;
                StepCmdHeader shdr{kCtrlMagic, CMD_CTRL_TCP_SYNC, rdma_tx_seq_, 1u, 0u};
                for (int r = 1; r < world_size_; ++r) {
                    int fd = worker_ctrl_fds_[static_cast<size_t>(r)];
                    const bool ok = (fd >= 0) && send_all_deadline(fd, &shdr, sizeof(shdr), sync_deadline);
                    if (!ok) {
                        poison_and_abort_ctrl();
                        return false;
                    }
                }
                for (int r = 1; r < world_size_; ++r) {
                    int fd = worker_ctrl_fds_[static_cast<size_t>(r)];
                    uint32_t ack = 0u;
                    const bool ok = (fd >= 0) && recv_all_deadline(fd, &ack, sizeof(ack), sync_deadline);
                    if (!ok || ack != ds41::ctrl::kCtrlSyncAckMagic) {
                        poison_and_abort_ctrl();
                        return false;
                    }
                }
                unacked_rdma_ctrl_ = 0u;
                tcp_barrier_needed_ = false;
            }
            return send_rdma_ctrl_message(data, len, data, len, deadline);
        }

        const uint8_t* send_ptr = static_cast<const uint8_t*>(data);
        size_t send_len = len;
        if (plan.prepend_tcp_sync) {
            StepCmdHeader shdr{kCtrlMagic, CMD_CTRL_TCP_SYNC, rdma_tx_seq_, 0u, 0u};
            tx_sync_buf_.resize(sizeof(shdr) + len);
            std::memcpy(tx_sync_buf_.data(), &shdr, sizeof(shdr));
            std::memcpy(tx_sync_buf_.data() + sizeof(shdr), data, len);
            send_ptr = tx_sync_buf_.data();
            send_len = tx_sync_buf_.size();
        }
        // Always enforce a finite deadline on TCP control transmission (default 15s, preserving
        // explicit caller deadlines such as 180s legacy vision fanout or 30s RoCE vision meta) so
        // automatic TCP fallback, prerequisite truncate flushes, and slice resumes can never hang!
        const auto eff_tx_dl = deadline
            ? *deadline
            : (std::chrono::steady_clock::now() +
               std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs));
        for (int r = 1; r < world_size_; ++r) {
            int fd = worker_ctrl_fds_[static_cast<size_t>(r)];
            const bool sent = (fd >= 0) && send_all_deadline(fd, send_ptr, send_len, eff_tx_dl);
            if (!sent) {
                log_ctrl_send_failure(data, len, r, "TCP");
                poison_and_abort_ctrl();
                return false;
            }
        }
        switch (rdma_ctrl_state()) {
            case ds41::ctrl::RdmaCtrlState::DisabledByConfig:
                break;
            case ds41::ctrl::RdmaCtrlState::ActiveHealthy:
                tcp_barrier_needed_ = true;
                break;
            case ds41::ctrl::RdmaCtrlState::NegotiatedButFailed:
                // Failed during the send. The marker keeps this command in order, but nothing may follow it.
                abort_after_rdma_ctrl_fault("during a TCP command");
                return false;
        }
        return true;
    }

    // An RDMA message would first ask every worker over TCP whether it has read the earlier commands.
    bool rdma_ctrl_would_wait() const noexcept {
        return tcp_barrier_needed_ || unacked_rdma_ctrl_ >= ds41::ctrl::kRdmaCtrlCreditWindow;
    }

    // The command in tx_cmd_buf_: a picture, the forward behind it, a shared encode or the log probabilities of a prompt.
    // All ranks vote behind it for a limited time, and DS41_PEERS may be a Wi-Fi network. So it takes the cables like every
    // other command, and TCP only without an RDMA control channel or if it would have to wait there.
    bool broadcast_late_ctrl_packet(int64_t tcp_limit_ms) {
        const auto tx_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(tcp_limit_ms);
        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(), /*force_tcp=*/rdma_ctrl_would_wait(), &tx_dl,
                                     /*allow_burst=*/true);
    }

    // How long a worker waits for the rest of a burst that begins with `cmd`, and at most rank 0 for the card to send one
    // message of it. A command of broadcast_late_ctrl_packet() gets the time of its caller, because the vote behind it waits
    // for a late rank, too.
    static int64_t burst_limit_ms(const StepCmdHeader& cmd) noexcept {
        if (cmd.op == CMD_VISION_CHUNK || cmd.op == CMD_VISION_ENCODE ||
            (cmd.op == CMD_FORWARD && (cmd.flags & kFwdFlagHasVisionChunk) != 0u)) {
            return ds41::vision_roce::kVisionStagedForwardDeadlineMs;
        }
        return cmd.op == CMD_PROMPT_LOGPROBS ? ds41::kv_vmm::kDefaultTxTimeoutMs : ds41::prefill_ctrl::kBurstTimeoutMs;
    }

    // One message in one control slot to every worker. Returns once all sends have completed, so `msg` can be
    // reused. `cmd` is the command it belongs to, for the log: `msg` itself or, in a burst, the whole command.
    bool send_rdma_ctrl_message(
        const void* msg,
        size_t msg_len,
        const void* cmd,
        size_t cmd_len,
        const std::chrono::steady_clock::time_point* deadline
    ) {
        // The card may report a message late, too: a command with more time than the usual 5 s has it here as well.
        StepCmdHeader head{};
        if (cmd_len >= sizeof(head)) std::memcpy(&head, cmd, sizeof(head));
        const long long limit_ms = burst_limit_ms(head);
        auto rdma_wait_ms = [&]() noexcept -> int {
            if (!deadline) return static_cast<int>(ds41::prefill_ctrl::kBurstTimeoutMs);
            const auto now = std::chrono::steady_clock::now();
            if (now >= *deadline) return 0;
            const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(*deadline - now).count();
            return static_cast<int>(std::min<long long>(limit_ms, std::max<long long>(1LL, rem)));
        };
        const uint32_t seq = rdma_tx_seq_;
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) {
            for (int r = 1; r < world_size_; ++r) {
                if (!sparknet_.post_ctrl_send(r, msg, msg_len, seq)) {
                    log_ctrl_send_failure(cmd, cmd_len, r, "sparknet RDMA (post)");
                    poison_and_abort_ctrl();
                    return false;
                }
            }
            for (int r = 1; r < world_size_; ++r) {
                const int wms = rdma_wait_ms();
                if (wms <= 0 || !sparknet_.wait_ctrl_send(r, seq, wms)) {
                    log_ctrl_send_failure(cmd, cmd_len, r, "sparknet RDMA (completion)");
                    poison_and_abort_ctrl();
                    return false;
                }
            }
            ++rdma_tx_seq_;
            ++unacked_rdma_ctrl_;
            return true;
        }
#endif
        for (int r = 1; r < world_size_; ++r) {
            auto* link = peer_links_[static_cast<size_t>(r)].get();
            if (!link || !link->post_ctrl_send(msg, msg_len, seq)) {
                log_ctrl_send_failure(cmd, cmd_len, r, "RDMA (post)");
                poison_and_abort_ctrl();
                return false;
            }
        }
        for (int r = 1; r < world_size_; ++r) {
            auto* link = peer_links_[static_cast<size_t>(r)].get();
            const int wms = rdma_wait_ms();
            if (!link || wms <= 0 || !link->wait_ctrl_send(seq, wms)) {
                log_ctrl_send_failure(cmd, cmd_len, r, "RDMA (completion)");
                poison_and_abort_ctrl();
                return false;
            }
        }
        ++rdma_tx_seq_;
        ++unacked_rdma_ctrl_;
        return true;
    }

    // A command longer than one control slot, as `frames` consecutive messages. plan_burst() has checked that
    // free slots for all of them are left, so nothing here waits for a worker.
    bool broadcast_ctrl_burst(
        const void* cmd,
        size_t len,
        uint32_t frames,
        const std::chrono::steady_clock::time_point* deadline
    ) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto burst_dl = deadline ? *deadline : t0 + std::chrono::milliseconds(ds41::prefill_ctrl::kBurstTimeoutMs);
        if (!ds41::prefill_ctrl::send_burst(
                cmd, len, rdma_ctrl_max_payload(), rdma_tx_seq_, tx_burst_frame_,
                [&](const void* frame, size_t frame_len) {
                    return send_rdma_ctrl_message(frame, frame_len, cmd, len, &burst_dl);
                })) {
            if (!poisoned_) poison_and_abort_ctrl(); // workers may hold a part of the command
            return false;
        }
        if (!roce_prefill_burst_logged_) {
            roce_prefill_burst_logged_ = true;
            std::fprintf(stderr,
                "[ds41_engine] rank=0 DS41_ROCE_PREFILL_CTRL: first command longer than a control slot went over RDMA "
                "(%zu bytes, %u frames, %.3f ms)\n",
                len, frames, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        return true;
    }

    // Control-Plane Coalescing (`DS41_CTRL_COALESCE_TRUNC=1`)
    // Stashes step t's pending truncate_slots (+ optional finish_fork) to piggyback onto
    // step t+1's `broadcast_draft_dspark` or `broadcast_forward`, with strict fail-closed
    // explicit flush before any other control command, finish/EOS, cancel, prefill, eviction,
    // idle wait, or shutdown!
    bool has_pending_truncate() const noexcept {
        return pending_trunc_.has_pending();
    }

    bool stage_deferred_truncate(
        const WireTruncateItem* items,
        int count,
        const WireForkCmd* inline_finish_fork = nullptr
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (count <= 0 && !inline_finish_fork) return true;
        if (pending_trunc_.has_pending()) {
            if (!flush_pending_truncate()) return false;
        }
        return pending_trunc_.stage(items, count, inline_finish_fork);
    }

    bool flush_pending_truncate(const std::chrono::steady_clock::time_point* deadline = nullptr) {
        if (!pending_trunc_.has_pending()) return true;
        if (!is_active() || rank_ != 0) {
            pending_trunc_.clear();
            return true;
        }
        // Snapshot & clear BEFORE broadcasting so `broadcast_truncate_slots_immediate` never recurses.
        const bool has_fork = pending_trunc_.has_fork;
        const WireForkCmd fc = pending_trunc_.fork_cmd;
        std::vector<WireTruncateItem> items;
        items.swap(pending_trunc_.items);
        pending_trunc_.clear();
        if (prof_active_.load(std::memory_order_relaxed) && prof_) {
            prof_->ctrl_trunc_flushed++;
        }
        return broadcast_truncate_slots_immediate(
            items.empty() ? nullptr : items.data(),
            static_cast<int>(items.size()),
            has_fork ? &fc : nullptr,
            deadline);
    }

    // Rank 0 -> Workers control commands
    // flags: 0 = unverified reset; 1 = verified all-rank reset; 2 = exact-model readiness vote only (no reset).
    bool broadcast_reset_slot(int32_t slot_id, uint32_t flags = 0u) {
        if (!is_active() || rank_ != 0) return true;
        if (flags > 2u) return false;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        StepCmdHeader hdr{
            kCtrlMagic,
            CMD_RESET_SLOT,
            static_cast<uint32_t>(slot_id),
            flags,
            0u,
        };
        return broadcast_ctrl_packet(&hdr, sizeof(hdr));
    }

    // DS41_PREFILL_SLICE: continue the suspended chunk up to the next cut in `cuts` (0 = to its end).
    bool broadcast_prefill_resume(uint32_t generation, uint32_t cuts) {
        if (!is_active() || rank_ != 0) return true;
        if (generation == 0u || !ds41::prefill_slice::valid_mask(cuts)) return false;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        StepCmdHeader hdr{kCtrlMagic, CMD_PREFILL_RESUME, generation, cuts, 0u};
        return broadcast_ctrl_packet(&hdr, sizeof(hdr));
    }

    bool broadcast_forward(
        const int32_t* slot_ids,
        const int32_t* token_ids,
        const int32_t* positions,
        const ds41::SampleParams* sample_params,
        int M,
        uint32_t extra_flags = 0u,
        uint32_t prompt_total_len = 0u,
        const int32_t* snap_slot_ids = nullptr,
        const int32_t* snap_ks = nullptr,
        int B_snap = 0,
        const WireForkCmd* inline_prepare_fork = nullptr,
        const WireEngramLookaheadHdr* inline_lookahead_hdr = nullptr,
        const int32_t* inline_lookahead_tokens = nullptr,
        uint32_t vision_chunk_seq = 0u,
        const WirePrefillSlice* prefill_slice = nullptr,
        const WirePaired32k* paired_32k = nullptr,
        const ds41::prefill_run::Source* prompt = nullptr,
        const ds41::cold_shield::Rows* cold_shield = nullptr,
        const WireLayerMajor* layer_major = nullptr
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (M <= 0 || !slot_ids || !token_ids || !positions) return false;
        if (layer_major != nullptr && !layer_major->valid(M)) return false;
        if (cold_shield != nullptr && !cold_shield->valid(M)) return false;
        if (prefill_slice != nullptr && !prefill_slice->valid()) return false;
        if (paired_32k != nullptr && !paired_32k->valid(M, max_paired_chunk1_)) return false;

        const bool has_sp = (sample_params != nullptr);
        const bool has_snap = (B_snap > 0 && snap_slot_ids != nullptr && snap_ks != nullptr);
        const bool has_fork = (inline_prepare_fork != nullptr);
        const bool has_la = (inline_lookahead_hdr != nullptr &&
                             inline_lookahead_hdr->next_m > 0 &&
                             inline_lookahead_tokens != nullptr);
        const bool has_inline_trunc = pending_trunc_.has_pending();
        const bool has_vis_seq = (vision_chunk_seq != 0u);
        const bool uniform = (roce_prefill_ctrl_ || multi_pair_cmd_) &&
            ds41::prefill_ctrl::rows_uniform<WireSampleParams>(slot_ids, positions, sample_params, M);
        const bool pair_run = multi_pair_cmd_ && uniform && paired_32k != nullptr && prompt != nullptr &&
            static_cast<int64_t>(prompt->prompt_len) == static_cast<int64_t>(prompt_total_len) &&
            ds41::prefill_run::matches_prompt(
                *prompt, positions[0], token_ids, M, has_la ? inline_lookahead_hdr->pos0 : 0,
                inline_lookahead_tokens, has_la ? inline_lookahead_hdr->next_m : 0);
        const bool compact = roce_prefill_ctrl_ && uniform && !pair_run;
        const uint32_t hdr_flags = (has_sp ? 1u : 0u) |
                                   (extra_flags & ~1u) |
                                   (has_snap ? kFwdFlagInlineSnapshotSpec : 0u) |
                                   (has_fork ? kFwdFlagInlinePrepareFork : 0u) |
                                   (has_la ? kFwdFlagInlineEngramLookahead : 0u) |
                                   (has_inline_trunc ? kFwdFlagInlineTruncate : 0u) |
                                   (has_vis_seq ? kFwdFlagHasVisionChunk : 0u) |
                                   (prefill_slice ? kFwdFlagPrefillSlice : 0u) |
                                   (paired_32k ? kFwdFlagPaired32k : 0u) |
                                   (compact ? kFwdFlagCompactPrefill : 0u) |
                                   (pair_run ? kFwdFlagPairRun : 0u) |
                                   (cold_shield ? kFwdFlagColdShield : 0u) |
                                   (layer_major ? kFwdFlagLayerMajor : 0u);
        StepCmdHeader hdr{kCtrlMagic, CMD_FORWARD, static_cast<uint32_t>(M),
                          hdr_flags, prompt_total_len};
        const size_t meta_bytes = static_cast<size_t>(M) * sizeof(int32_t);
        const size_t sp_bytes = has_sp ? static_cast<size_t>(M) * sizeof(WireSampleParams) : 0u;
        size_t row_bytes = compact
            ? ds41::prefill_ctrl::compact_rows_bytes<WireSampleParams>(M, has_sp)
            : 3u * meta_bytes + sp_bytes;
        if (pair_run) row_bytes = sizeof(ds41::prefill_run::RunHead) + (has_sp ? sizeof(WireSampleParams) : 0u); // + token ids
        const size_t snap_bytes = has_snap
            ? (sizeof(uint32_t) + 2u * static_cast<size_t>(B_snap) * sizeof(int32_t))
            : 0u;
        const size_t fork_bytes = has_fork ? sizeof(WireForkCmd) : 0u;
        const size_t la_bytes = has_la
            ? (sizeof(WireEngramLookaheadHdr) +
               (pair_run ? 0u : static_cast<size_t>(inline_lookahead_hdr->next_m) * sizeof(int32_t)))
            : 0u;
        const size_t trunc_bytes = has_inline_trunc ? pending_trunc_.inline_payload_bytes() : 0u;
        const size_t vis_seq_bytes = has_vis_seq ? sizeof(uint32_t) : 0u;
        size_t total = sizeof(hdr) + row_bytes + snap_bytes + fork_bytes + la_bytes + trunc_bytes + vis_seq_bytes +
                       (prefill_slice ? sizeof(WirePrefillSlice) : 0u) +
                       (paired_32k ? sizeof(WirePaired32k) : 0u) +
                       (cold_shield ? sizeof(*cold_shield) : 0u) +
                       (layer_major ? sizeof(*layer_major) : 0u);
        // Behind a picture that went over TCP and that no vote has confirmed yet, this command takes TCP, too.
        const bool force_tcp = has_vis_seq && rdma_ctrl_would_wait();
        ds41::prefill_run::TxPlan run{};
        if (pair_run) {
            const bool rdma = rdma_ctrl_state() == ds41::ctrl::RdmaCtrlState::ActiveHealthy;
            const ds41::prefill_run::PathLimits limits{
                total, rdma && !force_tcp ? rdma_ctrl_max_payload() : 0u,
                ds41::prefill_ctrl::burst_room(roce_prefill_ctrl_, rdma, force_tcp, tcp_barrier_needed_,
                                               rdma_ctrl_max_payload(), unacked_rdma_ctrl_)};
            run = pair_run_tx_.plan(*prompt, slot_ids[0], positions[0], M,
                                    has_la ? inline_lookahead_hdr->next_m : 0, limits);
            total += static_cast<size_t>(run.tok_count) * sizeof(int32_t);
        }

        tx_cmd_buf_.resize(total);
        uint8_t* p = tx_cmd_buf_.data();
        std::memcpy(p, &hdr, sizeof(hdr));
        p += sizeof(hdr);
        if (compact) {
            p = ds41::prefill_ctrl::write_compact_rows<WireSampleParams>(
                p, slot_ids, token_ids, positions, sample_params, M);
        } else if (pair_run) {
            const ds41::prefill_run::RunHead head{run.generation, slot_ids[0], positions[0], run.tok_from, run.tok_count};
            std::memcpy(p, &head, sizeof(head));
            p += sizeof(head);
            if (has_sp) {
                const WireSampleParams wsp = ds41::prefill_ctrl::to_wire<WireSampleParams>(sample_params[0]);
                std::memcpy(p, &wsp, sizeof(wsp));
                p += sizeof(wsp);
            }
            const size_t run_bytes = static_cast<size_t>(run.tok_count) * sizeof(int32_t);
            if (run_bytes != 0u) std::memcpy(p, prompt->prompt + run.tok_from, run_bytes);
            p += run_bytes;
        } else {
            std::memcpy(p, slot_ids, meta_bytes);
            p += meta_bytes;
            std::memcpy(p, token_ids, meta_bytes);
            p += meta_bytes;
            std::memcpy(p, positions, meta_bytes);
            p += meta_bytes;
        }
        if (has_sp && !compact && !pair_run) {
            for (int m = 0; m < M; ++m) {
                WireSampleParams wsp{
                    sample_params[m].seed,
                    sample_params[m].temperature,
                    sample_params[m].top_p,
                    sample_params[m].top_k,
                };
                std::memcpy(p, &wsp, sizeof(wsp));
                p += sizeof(wsp);
            }
        }
        if (has_snap) {
            const uint32_t b_snap_u32 = static_cast<uint32_t>(B_snap);
            const size_t sb = static_cast<size_t>(B_snap) * sizeof(int32_t);
            std::memcpy(p, &b_snap_u32, sizeof(uint32_t));
            p += sizeof(uint32_t);
            std::memcpy(p, snap_slot_ids, sb);
            p += sb;
            std::memcpy(p, snap_ks, sb);
            p += sb;
        }
        if (has_fork) {
            std::memcpy(p, inline_prepare_fork, sizeof(WireForkCmd));
            p += sizeof(WireForkCmd);
        }
        if (has_la) {
            std::memcpy(p, inline_lookahead_hdr, sizeof(WireEngramLookaheadHdr));
            p += sizeof(WireEngramLookaheadHdr);
            const size_t lb = la_bytes - sizeof(WireEngramLookaheadHdr);
            if (lb != 0u) std::memcpy(p, inline_lookahead_tokens, lb);
            p += lb;
        }
        if (has_inline_trunc) {
            p += pending_trunc_.write_inline_trailer(p);
            pending_trunc_.clear();
            if (prof_active_.load(std::memory_order_relaxed) && prof_) {
                prof_->ctrl_trunc_coalesced++;
            }
        }
        if (has_vis_seq) {
            std::memcpy(p, &vision_chunk_seq, sizeof(uint32_t));
            p += sizeof(uint32_t);
        }
        if (prefill_slice) {
            std::memcpy(p, prefill_slice, sizeof(WirePrefillSlice));
            p += sizeof(WirePrefillSlice);
        }
        if (paired_32k) {
            std::memcpy(p, paired_32k, sizeof(WirePaired32k));
            p += sizeof(WirePaired32k);
        }
        if (cold_shield) {
            std::memcpy(p, cold_shield, sizeof(*cold_shield));
            p += sizeof(*cold_shield);
        }
        if (layer_major) {
            std::memcpy(p, layer_major, sizeof(*layer_major));
            p += sizeof(*layer_major);
        }

        if (has_vis_seq) {
            if (!broadcast_late_ctrl_packet(ds41::vision_roce::kVisionStagedForwardDeadlineMs)) return false;
        } else if (!broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(), /*force_tcp=*/false,
                                          /*deadline=*/nullptr, /*allow_burst=*/true)) {
            return false;
        }
        if (pair_run) {
            pair_run_tx_.commit(*prompt, slot_ids[0], positions[0] + M, run);
            if (!multi_pair_logged_) {
                multi_pair_logged_ = true;
                std::fprintf(stderr,
                    "[ds41_engine] rank=0 DS41_PREFILL_MULTI_PAIR_CMD: first 32K pair sent with %d of %d prompt tokens "
                    "(%zu bytes); later pairs send only what the workers miss\n",
                    run.tok_count, prompt->prompt_len, tx_cmd_buf_.size());
            }
        }
        return true;
    }

    bool broadcast_draft_dspark(
        const int32_t* slot_ids,
        const int32_t* input_tokens,
        const int32_t* anchor_positions,
        const ds41::SampleParams* sample_params,
        int B,
        int K,
        bool save_draft_logits = false,
        bool has_proposal_scales = false,
        uint64_t proposal_scales_u64 = 0ULL,
        bool extract_top2_for_fork = false,
        const ds41::propcal_p19c::DevicePropCalTable5x4* p19c_tables = nullptr,
        bool p19c_online_moments = false,
        const ds41::propcal_p19c::DeviceSlotSuffixTable* p19c_suffix_tbls = nullptr,
        bool capture_trace_draft_logits = false,
        const float* p25b_oco_inv_tau = nullptr,
        const ds41::p25b::DeviceSamSoftPriorTable* p25b_sp_tbls = nullptr,
        bool p25b_hfd_gate_enabled = false,
        bool p25b_hfd_any_allowed = true,
        bool p25b_hfd_all_allowed = true,
        const int32_t* p25b_hfd_masked_slots = nullptr,
        const int32_t* exact_slot_k = nullptr,
        bool wide_step = false,
        int physical_blk_override = 0
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (B <= 0 || B > static_cast<int>(max_active_ctrl_b_) || K <= 0 || K > ds41::runtime::kMaxSpecK ||
            !slot_ids || !input_tokens || !anchor_positions) return false;
        if (physical_blk_override != 0 && (physical_blk_override != 2 || K > 2)) return false;

        const bool has_sp = (sample_params != nullptr);
        const bool has_p19c_tbls = (p19c_tables != nullptr);
        const bool has_p19c_suf  = (p19c_suffix_tbls != nullptr);
        const bool has_p25b_oco  = (p25b_oco_inv_tau != nullptr);
        const bool has_p25b_sp   = (p25b_sp_tbls != nullptr);
        if (p25b_hfd_gate_enabled && p25b_hfd_any_allowed && !p25b_hfd_all_allowed &&
            p25b_hfd_masked_slots == nullptr) {
            return false;
        }
        const bool has_p25b_hmask =
            p25b_hfd_gate_enabled && p25b_hfd_any_allowed && !p25b_hfd_all_allowed;
        const bool has_inline_trunc = pending_trunc_.has_pending();
        static_assert(ds41::runtime::kMaxSpecK <= static_cast<int>(kDraftDepthMask));
        const uint32_t flags = (static_cast<uint32_t>(K) & kDraftDepthMask) |
                               (wide_step ? kDraftFlagWideStep : 0u) |
                               (has_sp ? 0x10000u : 0u) |
                               (save_draft_logits ? 0x20000u : 0u) |
                               (has_proposal_scales ? 0x40000u : 0u) |
                               (extract_top2_for_fork ? 0x80000u : 0u) |
                               (has_p19c_tbls ? 0x100000u : 0u) |
                               ((has_p19c_tbls && p19c_online_moments) ? 0x200000u : 0u) |
                               (has_p19c_suf ? 0x400000u : 0u) |
                               (capture_trace_draft_logits ? 0x800000u : 0u) |
                               (has_p25b_oco ? 0x01000000u : 0u) |
                               (has_p25b_sp ? 0x02000000u : 0u) |
                               (p25b_hfd_gate_enabled ? 0x04000000u : 0u) |
                               (p25b_hfd_any_allowed ? 0x08000000u : 0u) |
                               (p25b_hfd_all_allowed ? 0x10000000u : 0u) |
                               (has_sp && exact_slot_k ? kDraftFlagSlotDepth : 0u) |
                               (has_inline_trunc ? kDraftFlagInlineTruncate : 0u) |
                               (physical_blk_override == 2 ? kDraftFlagBodyBlk2 : 0u);
        StepCmdHeader hdr{kCtrlMagic, CMD_DRAFT_DSPARK, static_cast<uint32_t>(B), flags, 0u};
        const size_t meta_bytes = static_cast<size_t>(B) * sizeof(int32_t);
        const size_t sp_bytes = has_sp ? static_cast<size_t>(B) * sizeof(WireSampleParams) : 0u;
        const size_t sc_bytes = has_proposal_scales ? sizeof(uint64_t) : 0u;
        const size_t p19c_t_bytes = has_p19c_tbls ? static_cast<size_t>(B) * sizeof(ds41::propcal_p19c::DevicePropCalTable5x4) : 0u;
        const size_t p19c_s_bytes = has_p19c_suf  ? static_cast<size_t>(B) * sizeof(ds41::propcal_p19c::DeviceSlotSuffixTable) : 0u;
        const size_t p25b_o_bytes = has_p25b_oco  ? static_cast<size_t>(B) * sizeof(float) : 0u;
        const size_t p25b_s_bytes = has_p25b_sp   ? static_cast<size_t>(B) * sizeof(ds41::p25b::DeviceSamSoftPriorTable) : 0u;
        const size_t p25b_h_bytes = has_p25b_hmask ? static_cast<size_t>(B) * sizeof(int32_t) : 0u;
        const size_t trunc_bytes  = has_inline_trunc ? pending_trunc_.inline_payload_bytes() : 0u;
        const size_t total = sizeof(hdr) + 3u * meta_bytes + sp_bytes + sc_bytes +
                             p19c_t_bytes + p19c_s_bytes +
                             p25b_o_bytes + p25b_s_bytes + p25b_h_bytes + trunc_bytes;

        tx_cmd_buf_.resize(total);
        uint8_t* p = tx_cmd_buf_.data();
        std::memcpy(p, &hdr, sizeof(hdr));
        p += sizeof(hdr);
        std::memcpy(p, slot_ids, meta_bytes);
        p += meta_bytes;
        std::memcpy(p, input_tokens, meta_bytes);
        p += meta_bytes;
        std::memcpy(p, anchor_positions, meta_bytes);
        p += meta_bytes;
        if (has_sp) {
            for (int b = 0; b < B; ++b) {
                WireSampleParams wsp{
                    sample_params[b].seed,
                    sample_params[b].temperature,
                    sample_params[b].top_p,
                    sample_params[b].top_k,
                };
                if (exact_slot_k) wsp.draft_k = exact_slot_k[b];
                std::memcpy(p, &wsp, sizeof(wsp));
                p += sizeof(wsp);
            }
        }
        if (has_proposal_scales) {
            std::memcpy(p, &proposal_scales_u64, sizeof(uint64_t));
            p += sizeof(uint64_t);
        }
        if (has_p19c_tbls) {
            std::memcpy(p, p19c_tables, p19c_t_bytes);
            p += p19c_t_bytes;
        }
        if (has_p19c_suf) {
            std::memcpy(p, p19c_suffix_tbls, p19c_s_bytes);
            p += p19c_s_bytes;
        }
        if (has_p25b_oco) {
            std::memcpy(p, p25b_oco_inv_tau, p25b_o_bytes);
            p += p25b_o_bytes;
        }
        if (has_p25b_sp) {
            std::memcpy(p, p25b_sp_tbls, p25b_s_bytes);
            p += p25b_s_bytes;
        }
        if (has_p25b_hmask) {
            std::memcpy(p, p25b_hfd_masked_slots, p25b_h_bytes);
            p += p25b_h_bytes;
        }
        if (has_inline_trunc) {
            p += pending_trunc_.write_inline_trailer(p);
        }
        bool sent_ok = false;
        if (!ds41::ctrl::needs_draft_part_v2(tx_cmd_buf_.size())) {
            sent_ok = broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(),
                                            /*force_tcp=*/false, /*deadline=*/nullptr, /*allow_burst=*/true);
        } else {
            const uint8_t* body_ptr = tx_cmd_buf_.data() + sizeof(StepCmdHeader);
            const size_t body_len = tx_cmd_buf_.size() - sizeof(StepCmdHeader);
            const uint64_t txn_seq = ++draft_part_v2_tx_seq_;
            sent_ok =
                ds41::ctrl::build_draft_part_v2_packet(
                    kCtrlMagic, hdr.count, hdr.flags, hdr.prompt_total_len,
                    txn_seq, body_ptr, body_len, 0u, tx_draft_part_buf_) &&
                broadcast_ctrl_packet(tx_draft_part_buf_.data(), tx_draft_part_buf_.size(),
                                      /*force_tcp=*/false, /*deadline=*/nullptr, /*allow_burst=*/true) &&
                ds41::ctrl::build_draft_part_v2_packet(
                    kCtrlMagic, hdr.count, hdr.flags, hdr.prompt_total_len,
                    txn_seq, body_ptr, body_len, 1u, tx_draft_part_buf_) &&
                broadcast_ctrl_packet(tx_draft_part_buf_.data(), tx_draft_part_buf_.size(),
                                      /*force_tcp=*/false, /*deadline=*/nullptr, /*allow_burst=*/true);
            if (!sent_ok) {
                poison_and_abort_ctrl();
            }
        }
        if (sent_ok && has_inline_trunc) {
            pending_trunc_.clear();
            if (prof_active_.load(std::memory_order_relaxed) && prof_) {
                prof_->ctrl_trunc_coalesced++;
            }
        }
        return sent_ok;
    }

    // (snapshot_spec & prepare_fork metadata are fused inline into broadcast_forward;
    //  finish_fork metadata is fused inline into broadcast_truncate_slots.)

    bool broadcast_truncate_slots(
        const WireTruncateItem* items,
        int count,
        const WireForkCmd* inline_finish_fork = nullptr
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        if (count <= 0 && !inline_finish_fork) return true;
        if (prof_active_.load(std::memory_order_relaxed) && prof_) {
            prof_->ctrl_trunc_flushed++;
        }
        return broadcast_truncate_slots_immediate(items, count, inline_finish_fork);
    }

    bool broadcast_truncate_slots_immediate(
        const WireTruncateItem* items,
        int count,
        const WireForkCmd* inline_finish_fork = nullptr,
        const std::chrono::steady_clock::time_point* deadline = nullptr
    ) {
        if (!is_active() || rank_ != 0) return true;
        const bool has_fork = (inline_finish_fork != nullptr);
        if (count <= 0 && !has_fork) return true;
        if (count > 0 && !items) return false;

        StepCmdHeader hdr{
            kCtrlMagic,
            CMD_TRUNCATE_SLOT,
            static_cast<uint32_t>(std::max(0, count)),
            has_fork ? 1u : 0u,
            0u,
        };
        const size_t fork_bytes = has_fork ? sizeof(WireForkCmd) : 0u;
        const size_t payload_bytes = static_cast<size_t>(std::max(0, count)) * sizeof(WireTruncateItem);
        tx_cmd_buf_.resize(sizeof(hdr) + fork_bytes + payload_bytes);
        uint8_t* p = tx_cmd_buf_.data();
        std::memcpy(p, &hdr, sizeof(hdr));
        p += sizeof(hdr);
        if (has_fork) {
            std::memcpy(p, inline_finish_fork, sizeof(WireForkCmd));
            p += sizeof(WireForkCmd);
        }
        if (payload_bytes > 0u) {
            std::memcpy(p, items, payload_bytes);
        }

        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(),
                                     /*force_tcp=*/false, deadline, /*allow_burst=*/true);
    }

    void set_max_paired_chunk1(int max_c1) noexcept {
        max_paired_chunk1_ = ds41::paired_32k::max_chunk1_tokens(max_c1, world_size_);
    }

    void set_wide_verify_limits(int max_m, int max_runs, int max_slots, int model_len) noexcept {
        wide_verify_limits_.wide_cap         = std::clamp(max_m, 0, ds41::wide_verify::kWideMaxRows);
        wide_verify_limits_.max_batch_tokens = std::clamp(max_m, 0, ds41::wide_verify::kWideMaxRows);
        wide_verify_limits_.max_runs         = std::clamp(max_runs, 1, ds41::wide_verify::kWideMaxRuns);
        wide_verify_limits_.max_slots        = std::clamp(max_slots, 1, ds41::wide_verify::kWideMaxRuns);
        wide_verify_limits_.vocab_size       = ds41::kVocabSize;
        wide_verify_limits_.model_len        = std::clamp(model_len, 1, ds41::kMaxCtx);
        wide_verify_limits_.min_rows         = 1;
    }

    const ds41::wide_verify::WideForwardHeader& last_worker_wide_fwd_hdr() const noexcept {
        return worker_wide_fwd_hdr_;
    }
    const ds41::wide_verify::WidePlan& last_worker_wide_plan() const noexcept {
        return worker_wide_plan_;
    }
    const ds41::wide_verify::WideFinishHeader& last_worker_wide_fin_hdr() const noexcept {
        return worker_wide_fin_hdr_;
    }
    const std::vector<ds41::wide_verify::WideFinishItem>& last_worker_wide_fin_items() const noexcept {
        return worker_wide_fin_items_;
    }

    bool broadcast_wide_forward(const ds41::wide_verify::WidePlan& plan, uint64_t seq, uint32_t flags) {
        if (!is_active() || rank_ != 0) return true;
        // Drain any prior deferred inline truncate on ALL ranks before entering a wide transaction.
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        if (!ds41::wide_verify::encode_wide_forward(plan, seq, flags, tx_cmd_buf_)) {
            return false;
        }
        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(),
                                     /*force_tcp=*/false, /*deadline=*/nullptr, /*allow_burst=*/true);
    }

    bool broadcast_wide_finish(uint64_t seq, uint32_t flags,
                               const ds41::wide_verify::WideFinishItem* items, size_t count) {
        if (!is_active() || rank_ != 0) return true;
        if (!ds41::wide_verify::encode_wide_finish(seq, flags, items, count, tx_cmd_buf_)) {
            return false;
        }
        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(),
                                     /*force_tcp=*/false, /*deadline=*/nullptr, /*allow_burst=*/true);
    }

    bool broadcast_checkpoint_slot(int32_t slot_id, int32_t ckpt_id) {
        if (!is_active() || rank_ != 0) return true;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        StepCmdHeader hdr{kCtrlMagic, CMD_CHECKPOINT_SLOT,
                          static_cast<uint32_t>(slot_id), static_cast<uint32_t>(ckpt_id), 0u};
        return broadcast_ctrl_packet(&hdr, sizeof(hdr));
    }

    // DS41_PREFIX_RESUME: `ckpt_id` carries ds41::prefix_resume::kAdoptFlagResume, `slot_id` is
    // the child slot and the payload is int32 {new_len = replay_start, keep_len, donor_slot}.
    bool broadcast_adopt_parked(int32_t slot_id, int32_t ckpt_id, int32_t new_len,
                                int32_t keep_len = -1, int32_t donor_slot = -1) {
        if (!is_active() || rank_ != 0) return true;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        const bool resume = ds41::prefix_resume::adopt_has_payload(static_cast<uint32_t>(ckpt_id));
        StepCmdHeader hdr{kCtrlMagic, CMD_ADOPT_PARKED,
                          static_cast<uint32_t>(slot_id), static_cast<uint32_t>(ckpt_id), 0u};
        const int32_t extra[2] = {keep_len, donor_slot};
        tx_cmd_buf_.resize(sizeof(hdr) + sizeof(int32_t) + (resume ? sizeof(extra) : 0u));
        std::memcpy(tx_cmd_buf_.data(), &hdr, sizeof(hdr));
        std::memcpy(tx_cmd_buf_.data() + sizeof(hdr), &new_len, sizeof(int32_t));
        if (resume) {
            std::memcpy(tx_cmd_buf_.data() + sizeof(hdr) + sizeof(int32_t), extra, sizeof(extra));
        }
        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size());
    }

    bool broadcast_nvme_kv(const WireNvmeKvCmd& cmd, const std::vector<WireNvmeKvLive>* live = nullptr) {
        if (!is_active() || rank_ != 0) return true;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        StepCmdHeader hdr{kCtrlMagic, CMD_NVME_KV, static_cast<uint32_t>(cmd.slot), cmd.kind, 0u};
        const size_t extra = live ? live->size() * sizeof(WireNvmeKvLive) : 0u;
        tx_cmd_buf_.resize(sizeof(hdr) + sizeof(cmd) + extra);
        std::memcpy(tx_cmd_buf_.data(), &hdr, sizeof(hdr));
        std::memcpy(tx_cmd_buf_.data() + sizeof(hdr), &cmd, sizeof(cmd));
        if (extra > 0u) std::memcpy(tx_cmd_buf_.data() + sizeof(hdr) + sizeof(cmd), live->data(), extra);
        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size());
    }
    const WireNvmeKvCmd& last_worker_nvme_kv() const noexcept { return worker_nvme_kv_; }
    const std::vector<WireNvmeKvLive>& last_worker_nvme_kv_live() const noexcept { return worker_nvme_kv_live_; }

    uint64_t ctrl_broadcast_epoch() const noexcept { return ctrl_broadcast_epoch_; }
    bool has_unsynced_broadcast() const noexcept { return ctrl_broadcast_epoch_ != ctrl_synced_epoch_; }
    void preallocate_kv_vmm_buffers() {
        kv_vmm_enabled_ = true;
        const size_t cmd_bytes = sizeof(StepCmdHeader) + sizeof(WireKvVmmCmd) +
                                 static_cast<size_t>(ds41::kv_vmm::kMaxWireSlabs) * sizeof(int32_t);
        worker_kv_vmm_slabs_.reserve(ds41::kv_vmm::kMaxWireSlabs);
        tx_cmd_buf_.reserve(cmd_bytes);
        tx_sync_buf_.reserve(sizeof(StepCmdHeader) + cmd_bytes);
    }

    bool broadcast_kv_vmm_sync(
        const WireKvVmmCmd& cmd,
        const std::vector<int32_t>& slabs,
        std::chrono::steady_clock::time_point deadline
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (cmd.tx_id == 0u || cmd.n_slabs != slabs.size() || cmd.n_slabs > ds41::kv_vmm::kMaxWireSlabs) return false;
        if (pending_trunc_.has_pending() && !flush_pending_truncate(&deadline)) return false;
        StepCmdHeader hdr{kCtrlMagic, CMD_KV_VMM_SYNC, cmd.n_slabs, cmd.op, cmd.tx_id};
        const size_t extra = slabs.size() * sizeof(int32_t);
        tx_cmd_buf_.resize(sizeof(hdr) + sizeof(cmd) + extra);
        std::memcpy(tx_cmd_buf_.data(), &hdr, sizeof(hdr));
        std::memcpy(tx_cmd_buf_.data() + sizeof(hdr), &cmd, sizeof(cmd));
        if (extra > 0u) std::memcpy(tx_cmd_buf_.data() + sizeof(hdr) + sizeof(cmd), slabs.data(), extra);
        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(), /*force_tcp=*/false, &deadline);
    }
    const WireKvVmmCmd& last_worker_kv_vmm() const noexcept { return worker_kv_vmm_cmd_; }
    const std::vector<int32_t>& last_worker_kv_vmm_slabs() const noexcept { return worker_kv_vmm_slabs_; }

    // Ban implicit bool -> uint32_t vmm_ack_tx_id conversion at compile time!
    bool broadcast_evict_parked(int32_t, bool) = delete;
    bool broadcast_evict_parked_verified(int32_t slot_id) {
        if (!is_active() || rank_ != 0) return true;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        StepCmdHeader hdr{
            kCtrlMagic,
            CMD_EVICT_PARKED,
            static_cast<uint32_t>(slot_id),
            kEvictFlagVerifiedVote,
            0u,
        };
        return broadcast_ctrl_packet(&hdr, sizeof(hdr));
    }
    // With a tx_id the ranks vote on the ring behind it (kv_vmm_evict_vote_locked).
    bool broadcast_evict_parked(
        int32_t slot_id,
        uint32_t vmm_ack_tx_id = 0u,
        const std::chrono::steady_clock::time_point* deadline = nullptr
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (pending_trunc_.has_pending() && !flush_pending_truncate(deadline)) return false;
        const bool want_ack = (vmm_ack_tx_id != 0u);
        StepCmdHeader hdr{kCtrlMagic, CMD_EVICT_PARKED, static_cast<uint32_t>(slot_id),
                          want_ack ? kEvictFlagVmmAck : 0u, vmm_ack_tx_id};
        return broadcast_ctrl_packet(&hdr, sizeof(hdr), /*force_tcp=*/false, deadline);
    }
    uint32_t last_worker_evict_vmm_tx_id() const noexcept { return worker_evict_vmm_tx_id_; }

    bool broadcast_sample_from_hidden(
        int32_t slot_id,
        int32_t position,
        const ds41::SampleParams& sp
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        StepCmdHeader hdr{kCtrlMagic, CMD_SAMPLE_FROM_HIDDEN, static_cast<uint32_t>(slot_id), 1u, 0u};
        WireSampleParams wsp{sp.seed, sp.temperature, sp.top_p, sp.top_k};
        tx_cmd_buf_.resize(sizeof(hdr) + sizeof(int32_t) + sizeof(WireSampleParams));
        uint8_t* p = tx_cmd_buf_.data();
        std::memcpy(p, &hdr, sizeof(hdr));
        p += sizeof(hdr);
        std::memcpy(p, &position, sizeof(int32_t));
        p += sizeof(int32_t);
        std::memcpy(p, &wsp, sizeof(wsp));
        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(), /*force_tcp=*/false);
    }

    bool broadcast_sample_from_hidden_batch(
        const int32_t* slot_ids,
        const int32_t* positions,
        const ds41::SampleParams* sps,
        int count
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (!slot_ids || !positions || !sps || count <= 0 ||
            !ds41::sync_opt::validate_batch_prefix_sample_count(static_cast<uint32_t>(count), static_cast<int>(max_active_ctrl_b_))) {
            return false;
        }
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        const uint32_t B = static_cast<uint32_t>(count);
        StepCmdHeader hdr{kCtrlMagic, CMD_SAMPLE_FROM_HIDDEN_BATCH, B, 0u, 0u};
        const size_t n_u = static_cast<size_t>(B);
        static_assert(sizeof(int32_t) + sizeof(int32_t) + sizeof(WireSampleParams) ==
                      ds41::sync_opt::kBatchPrefixSampleWireRowBytes);
        tx_cmd_buf_.resize(sizeof(hdr) + ds41::sync_opt::batch_prefix_sample_payload_bytes(B));
        uint8_t* p = tx_cmd_buf_.data();
        std::memcpy(p, &hdr, sizeof(hdr));
        p += sizeof(hdr);
        std::memcpy(p, slot_ids, n_u * sizeof(int32_t));
        p += n_u * sizeof(int32_t);
        std::memcpy(p, positions, n_u * sizeof(int32_t));
        p += n_u * sizeof(int32_t);
        for (size_t i = 0u; i < n_u; ++i) {
            WireSampleParams wsp{sps[i].seed, sps[i].temperature, sps[i].top_p, sps[i].top_k};
            std::memcpy(p, &wsp, sizeof(wsp));
            p += sizeof(wsp);
        }
        // Stay on RDMA control (2-frame burst on SparkNet when B > 126 exceeds the 4,080 B slot, up to
        // 4,116 B at B = 128) so management TCP never adds latency to cached first tokens.
        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(),
                                     /*force_tcp=*/false, /*deadline=*/nullptr, /*allow_burst=*/true);
    }

    static constexpr uint32_t kBvFlagHasSparseFork = 0x100u;

    bool broadcast_eval_dspark_probs(
        const int32_t* draft_rows,
        const int32_t* tok_ids,
        const double* draft_temps,
        int N
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        if (N <= 0 || !draft_rows || !tok_ids || !draft_temps) return false;
        StepCmdHeader hdr{
            kCtrlMagic,
            CMD_EVAL_DSPARK_PROBS,
            static_cast<uint32_t>(N),
            0u,
            0u,
        };
        const size_t n_u = static_cast<size_t>(N);
        const size_t payload_bytes = n_u * (2u * sizeof(int32_t) + sizeof(double));
        tx_cmd_buf_.resize(sizeof(hdr) + payload_bytes);
        uint8_t* p = tx_cmd_buf_.data();
        std::memcpy(p, &hdr, sizeof(hdr));
        p += sizeof(hdr);
        std::memcpy(p, draft_rows, n_u * sizeof(int32_t));
        p += n_u * sizeof(int32_t);
        std::memcpy(p, tok_ids, n_u * sizeof(int32_t));
        p += n_u * sizeof(int32_t);
        std::memcpy(p, draft_temps, n_u * sizeof(double));
        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(),
                                     /*force_tcp=*/false, /*deadline=*/nullptr, /*allow_burst=*/true);
    }

    bool broadcast_dspark_fork_cont(
        int32_t fork_depth,
        int32_t alt_tok,
        int32_t num_cont,
        int32_t base_pos,
        const ds41::SampleParams& sp
    ) {
        if (!is_active() || rank_ != 0) return true;
        // Zero-RPC reuse can leave the preceding commit staged until here.
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        if (fork_depth < 0 || alt_tok < 0 || num_cont < 1 ||
            num_cont > ds41::ytree_p28a::kMaxContSteps || base_pos < 0) {
            return false;
        }
        StepCmdHeader hdr{
            kCtrlMagic,
            CMD_DSPARK_FORK_CONT,
            static_cast<uint32_t>(num_cont),
            static_cast<uint32_t>(fork_depth),
            0u,
        };
        WireDsparkForkContCmd cmd{};
        cmd.sp         = {sp.seed, sp.temperature, sp.top_p, sp.top_k};
        cmd.base_pos   = base_pos;
        cmd.alt_tok    = alt_tok;
        cmd.fork_depth = fork_depth;
        cmd.num_cont   = num_cont;
        tx_cmd_buf_.resize(sizeof(hdr) + sizeof(cmd));
        std::memcpy(tx_cmd_buf_.data(), &hdr, sizeof(hdr));
        std::memcpy(tx_cmd_buf_.data() + sizeof(hdr), &cmd, sizeof(cmd));
        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size());
    }

    bool broadcast_trace_gather_top32(
        const ds41::runtime::Ds41Tp4Runtime::TraceTop32Query* queries,
        int num_queries
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        if (num_queries <= 0 || !queries) return false;
        StepCmdHeader hdr{
            kCtrlMagic,
            CMD_TRACE_GATHER_TOP32,
            static_cast<uint32_t>(num_queries),
            0u,
            0u,
        };
        const size_t n_u = static_cast<size_t>(num_queries);
        const size_t payload_bytes = n_u * 3u * sizeof(int32_t);
        tx_cmd_buf_.resize(sizeof(hdr) + payload_bytes);
        uint8_t* p = tx_cmd_buf_.data();
        std::memcpy(p, &hdr, sizeof(hdr));
        p += sizeof(hdr);
        for (size_t i = 0; i < n_u; ++i) {
            std::memcpy(p, &queries[i].draft_row, sizeof(int32_t)); p += sizeof(int32_t);
        }
        for (size_t i = 0; i < n_u; ++i) {
            std::memcpy(p, &queries[i].target_row, sizeof(int32_t)); p += sizeof(int32_t);
        }
        for (size_t i = 0; i < n_u; ++i) {
            std::memcpy(p, &queries[i].target_tok, sizeof(int32_t)); p += sizeof(int32_t);
        }
        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(),
                                     /*force_tcp=*/false, /*deadline=*/nullptr, /*allow_burst=*/true);
    }

    bool broadcast_prompt_logprobs(
        int32_t slot_id,
        const int32_t* target_ids,
        int M,
        bool sample_last,
        bool score_last_row
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        if (slot_id < 0 || slot_id >= ds41::kMaxSlots) return false;
        if (M <= 0 || M > ds41::runtime::kMaxPrefillBatch || !target_ids) return false;
        const uint32_t flags = (sample_last ? 1u : 0u) | (score_last_row ? 2u : 0u);
        StepCmdHeader hdr{
            kCtrlMagic,
            CMD_PROMPT_LOGPROBS,
            static_cast<uint32_t>(M),
            flags,
            static_cast<uint32_t>(slot_id),
        };
        const size_t payload_bytes = static_cast<size_t>(M) * sizeof(int32_t);
        tx_cmd_buf_.resize(sizeof(hdr) + payload_bytes);
        std::memcpy(tx_cmd_buf_.data(), &hdr, sizeof(hdr));
        std::memcpy(tx_cmd_buf_.data() + sizeof(hdr), target_ids, payload_bytes);
        return broadcast_late_ctrl_packet(ds41::kv_vmm::kDefaultTxTimeoutMs);
    }

    bool broadcast_block_verify(
        ds41::bverify::SpecVerifyMode mode,
        const ds41::runtime::Ds41Tp4Runtime::BlockVerifySlotReq* reqs,
        int num_slots,
        const ds41::ot_fork::SparseForkSupport* sparse_fork = nullptr
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        if (num_slots <= 0 || !reqs) return false;
        const bool has_sf = (sparse_fork != nullptr && sparse_fork->valid());
        StepCmdHeader hdr{
            kCtrlMagic,
            CMD_BLOCK_VERIFY,
            static_cast<uint32_t>(num_slots),
            static_cast<uint32_t>(mode) | (has_sf ? kBvFlagHasSparseFork : 0u),
            0u,
        };
        const size_t payload_bytes =
            static_cast<size_t>(num_slots) * sizeof(ds41::runtime::Ds41Tp4Runtime::BlockVerifySlotReq);
        const size_t sf_bytes = has_sf ? sizeof(ds41::ot_fork::SparseForkSupport) : 0u;
        tx_cmd_buf_.resize(sizeof(hdr) + payload_bytes + sf_bytes);
        std::memcpy(tx_cmd_buf_.data(), &hdr, sizeof(hdr));
        std::memcpy(tx_cmd_buf_.data() + sizeof(hdr), reqs, payload_bytes);
        if (has_sf) {
            std::memcpy(tx_cmd_buf_.data() + sizeof(hdr) + payload_bytes, sparse_fork, sf_bytes);
        }
        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(),
                                     /*force_tcp=*/false, /*deadline=*/nullptr, /*allow_burst=*/true);
    }

    // v0.7 Native Vision: broadcast VL chunk embeddings [num_rows, 5120] BF16 + positions to workers
    // over FIFO-ordered TCP ctrl right before CMD_FORWARD (never called on text-only requests!).
    bool broadcast_vision_chunk(
        const uint32_t* positions,
        const void* h_embeds_bf16,
        uint32_t num_rows,
        uint32_t vision_chunk_seq
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (num_rows == 0u) return true;
        if (!positions || !h_embeds_bf16 || vision_chunk_seq == 0u) return false;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        StepCmdHeader hdr{kCtrlMagic, CMD_VISION_CHUNK, num_rows, vision_chunk_seq, 0u};
        const size_t pos_bytes = static_cast<size_t>(num_rows) * sizeof(uint32_t);
        const size_t emb_bytes = static_cast<size_t>(num_rows) * static_cast<size_t>(ds41::kHiddenSize) * sizeof(uint16_t);
        tx_cmd_buf_.resize(sizeof(hdr) + pos_bytes + emb_bytes);
        uint8_t* p = tx_cmd_buf_.data();
        std::memcpy(p, &hdr, sizeof(hdr));
        p += sizeof(hdr);
        std::memcpy(p, positions, pos_bytes);
        p += pos_bytes;
        std::memcpy(p, h_embeds_bf16, emb_bytes);
        // Bound serialized 3-rank legacy TCP vision fanout to the shared transaction budget
        // (180s = 3 * 60s per-rank payload budget) so workers and rank 0 agree on the bound.
        const auto tx_dl = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(ds41::vision_roce::kVisionLegacyStagedForwardDeadlineMs);
        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(), /*force_tcp=*/true, &tx_dl);
    }

    // DS41_VISION_TP: broadcast BF16 patches [L, 588] over TCP ctrl to launch lockstep 4-rank TP4 encode.
    bool broadcast_vision_encode(
        uint32_t n_vit_h,
        uint32_t n_vit_w,
        uint32_t encode_seq,
        const void* h_patches_bf16,
        uint32_t patch_bytes
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (!h_patches_bf16 || encode_seq == 0u || patch_bytes == 0u) return false;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        ds41::vision_tp::WireVisionEncodeHeader ehdr{};
        ehdr.magic       = ds41::vision_tp::kVisionTpEncodeMagic;
        ehdr.encode_seq  = encode_seq;
        ehdr.n_vit_h     = n_vit_h;
        ehdr.n_vit_w     = n_vit_w;
        ehdr.patch_bytes = patch_bytes;
        ehdr.flags       = ds41::vision_tp::kVisionEncodeFlagNone;
        if (!ds41::vision_tp::validate_wire_vision_encode_header(ehdr)) return false;
        StepCmdHeader hdr{kCtrlMagic, CMD_VISION_ENCODE, encode_seq, ehdr.flags, patch_bytes};
        tx_cmd_buf_.resize(sizeof(hdr) + sizeof(ehdr) + static_cast<size_t>(patch_bytes));
        uint8_t* p = tx_cmd_buf_.data();
        std::memcpy(p, &hdr, sizeof(hdr));
        p += sizeof(hdr);
        std::memcpy(p, &ehdr, sizeof(ehdr));
        p += sizeof(ehdr);
        std::memcpy(p, h_patches_bf16, static_cast<size_t>(patch_bytes));
        const auto tx_dl = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(ds41::vision_roce::kVisionLegacyStagedForwardDeadlineMs);
        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(), /*force_tcp=*/true, &tx_dl);
    }

    // Before a command with `bytes` of data that the workers answer: takes the memory for it and a held-back truncate. So bad_alloc
    // comes while nobody owes an answer, and the session goes on.
    void reserve_answered_command(size_t bytes) {
        constexpr size_t kHeaders = 4096u;
        tx_cmd_buf_.reserve(kHeaders + bytes);
        tx_sync_buf_.reserve(sizeof(StepCmdHeader) + kHeaders + bytes);
    }

    // DS41_VISION_TP + DS41_VISION_ROCE_BCAST: control-plane metadata for Direct-MR RoCE patch broadcast.
    bool broadcast_vision_encode_roce_meta(
        uint32_t n_vit_h,
        uint32_t n_vit_w,
        uint32_t encode_seq,
        uint32_t patch_bytes,
        const ds41::vision_roce::VisionBcastPlan& plan
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (encode_seq == 0u || patch_bytes == 0u || !plan.use_roce()) return false;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        ds41::vision_tp::WireVisionEncodeHeader ehdr{};
        ehdr.magic       = ds41::vision_tp::kVisionTpEncodeMagic;
        ehdr.encode_seq  = encode_seq;
        ehdr.n_vit_h     = n_vit_h;
        ehdr.n_vit_w     = n_vit_w;
        ehdr.patch_bytes = patch_bytes;
        ehdr.flags       = ds41::vision_tp::kVisionEncodeFlagRoce;
        if (!ds41::vision_tp::validate_wire_vision_encode_header(ehdr)) return false;
        const ds41::vision_roce::WireVisionRoceHeader whdr = ds41::vision_roce::make_wire_roce_header(plan);
        StepCmdHeader hdr{kCtrlMagic, CMD_VISION_ENCODE, encode_seq, ehdr.flags, patch_bytes};
        tx_cmd_buf_.resize(sizeof(hdr) + sizeof(ehdr) + sizeof(whdr));
        uint8_t* p = tx_cmd_buf_.data();
        std::memcpy(p, &hdr, sizeof(hdr));
        p += sizeof(hdr);
        std::memcpy(p, &ehdr, sizeof(ehdr));
        p += sizeof(ehdr);
        std::memcpy(p, &whdr, sizeof(whdr));
        return broadcast_late_ctrl_packet(ds41::vision_roce::kVisionStagedForwardDeadlineMs);
    }

    // DS41_VISION_DP: announce the image batch to all workers, then send each worker the BF16 patches of its own
    // images. `patches(k)` returns those of image k. From here until every report is read, a failure must abort
    // the mesh: the control sockets carry features, not only acknowledgments.
    template <typename PatchesFn>
    bool scatter_vision_dp(const std::vector<ds41::vision_dp::WireVisionEncodeHeader>& batch, PatchesFn&& patches) {
        if (!is_active() || rank_ != 0 || !ds41::vision_dp::validate_batch(batch.data(), batch.size())) return false;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        const size_t table_bytes = batch.size() * sizeof(batch[0]);
        const StepCmdHeader hdr{kCtrlMagic, CMD_VISION_ENCODE_DP, static_cast<uint32_t>(batch.size()),
                                static_cast<uint32_t>(world_size_), 0u};
        tx_cmd_buf_.resize(sizeof(hdr) + table_bytes);
        std::memcpy(tx_cmd_buf_.data(), &hdr, sizeof(hdr));
        std::memcpy(tx_cmd_buf_.data() + sizeof(hdr), batch.data(), table_bytes);
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(ds41::vision_roce::kVisionLegacyStagedForwardDeadlineMs);
        return broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(), /*force_tcp=*/true, &deadline) &&
               ds41::vision_dp::scatter_patches(
                   static_cast<uint32_t>(world_size_), batch, patches,
                   [&](uint32_t r, const void* data, size_t bytes) noexcept {
                       return send_all_deadline(worker_ctrl_fds_[static_cast<size_t>(r)], data, bytes, deadline);
                   });
    }

    // DS41_VISION_DP, rank 0: the features of one image from the rank that encoded it.
    bool recv_vision_dp_report(
        const ds41::vision_dp::WireVisionEncodeHeader& ehdr,
        uint32_t owner,
        void* span,
        std::chrono::steady_clock::time_point deadline,
        std::string* err_out
    ) {
        if (!is_active() || rank_ != 0 || owner == 0u || owner >= static_cast<uint32_t>(world_size_) ||
            poisoned_.load(std::memory_order_acquire)) {
            if (err_out) *err_out = "cluster is not connected";
            return false;
        }
        return ds41::vision_dp::recv_report(ehdr, owner, span, [&](void* data, size_t bytes) noexcept {
            return recv_all_deadline(worker_ctrl_fds_[static_cast<size_t>(owner)], data, bytes, deadline);
        }, err_out);
    }

    // DS41_VISION_DP, worker: the features of one image, or with span == nullptr a failure (best effort).
    bool send_vision_dp_report(const ds41::vision_dp::WireVisionEncodeHeader& ehdr, const void* span) noexcept {
        if (rank_ <= 0 || rank0_ctrl_fd_ < 0) return false;
        if (span && poisoned_.load(std::memory_order_acquire)) return false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
            span ? static_cast<int64_t>(ds41::vision_roce::kVisionLegacyStagedForwardDeadlineMs)
                 : static_cast<int64_t>(ds41::kv_vmm::kDefaultTxTimeoutMs));
        return ds41::vision_dp::send_report(ehdr, static_cast<uint32_t>(rank_), span,
            [&](const void* data, size_t bytes) noexcept {
                return send_all_deadline(rank0_ctrl_fd_, data, bytes, deadline);
            });
    }

    // W2-1 Phase 2 (L5-Rebal, W=2): Rank 0 sends a lockstep CMD_VISION_QUANTUM to Rank 1 over TCP
    // (ordered behind any prior RDMA control commands via CMD_CTRL_TCP_SYNC) and awaits the tagged
    // WireVisionQuantumReply (+ BF16 features when state == Done) before issuing the next step CMD.
    bool send_vision_quantum(
        const ds41::vision_rank1::WireVisionQuantumCmd& cmd,
        const uint16_t* patches_bf16
    ) {
        if (!is_active() || rank_ != 0 ||
            !ds41::tp::tp_feature_policy(world_size_).vision_rank1_owner ||
            !ds41::vision_rank1::validate_cmd(cmd)) {
            return false;
        }
        if (cmd.patch_bytes > 0u && patches_bf16 == nullptr) return false;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        const StepCmdHeader hdr{kCtrlMagic, CMD_VISION_QUANTUM, cmd.seq, cmd.op, cmd.patch_bytes};
        tx_cmd_buf_.resize(sizeof(hdr) + sizeof(cmd));
        std::memcpy(tx_cmd_buf_.data(), &hdr, sizeof(hdr));
        std::memcpy(tx_cmd_buf_.data() + sizeof(hdr), &cmd, sizeof(cmd));
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(ds41::vision_roce::kVisionLegacyStagedForwardDeadlineMs);
        if (!broadcast_ctrl_packet(tx_cmd_buf_.data(), tx_cmd_buf_.size(), /*force_tcp=*/true, &deadline)) {
            return false;
        }
        if (cmd.patch_bytes > 0u) {
            const int fd = worker_ctrl_fds_[static_cast<size_t>(ds41::vision_rank1::kOwnerRank)];
            if (fd < 0 || !send_all_deadline(fd, patches_bf16, static_cast<size_t>(cmd.patch_bytes), deadline)) {
                poison_and_abort_ctrl();
                return false;
            }
        }
        return true;
    }

    bool recv_vision_quantum_reply(
        const ds41::vision_rank1::WireVisionQuantumCmd& expected_cmd,
        ds41::vision_rank1::WireVisionQuantumReply& out_reply,
        void* out_features_bf16,
        size_t out_features_bytes,
        std::chrono::steady_clock::time_point deadline,
        std::string* err_out
    ) {
        if (!is_active() || rank_ != 0 ||
            !ds41::tp::tp_feature_policy(world_size_).vision_rank1_owner ||
            poisoned_.load(std::memory_order_acquire)) {
            if (err_out) *err_out = "cluster is not connected";
            return false;
        }
        const int fd = worker_ctrl_fds_[static_cast<size_t>(ds41::vision_rank1::kOwnerRank)];
        if (fd < 0) {
            if (err_out) *err_out = "rank 1 control socket closed";
            return false;
        }
        return ds41::vision_rank1::recv_reply_and_features(
            expected_cmd, out_reply, out_features_bf16, out_features_bytes,
            [&](void* data, size_t bytes) noexcept {
                return recv_all_deadline(fd, data, bytes, deadline);
            }, err_out);
    }

    bool send_vision_quantum_reply(
        const ds41::vision_rank1::WireVisionQuantumReply& reply,
        const void* features_bf16
    ) noexcept {
        if (rank_ != static_cast<int>(ds41::vision_rank1::kOwnerRank) || rank0_ctrl_fd_ < 0) return false;
        const bool is_lost =
            static_cast<ds41::vision_rank1::ReplyState>(reply.state) == ds41::vision_rank1::ReplyState::Lost;
        if (!is_lost && poisoned_.load(std::memory_order_acquire)) return false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
            reply.feature_bytes > 0u
                ? static_cast<int64_t>(ds41::vision_roce::kVisionLegacyStagedForwardDeadlineMs)
                : static_cast<int64_t>(ds41::kv_vmm::kDefaultTxTimeoutMs));
        return ds41::vision_rank1::send_reply_and_features(
            reply, features_bf16,
            [&](const void* data, size_t bytes) noexcept {
                return send_all_deadline(rank0_ctrl_fd_, data, bytes, deadline);
            });
    }

    // Separates startup/config availability from runtime transport health (P1-2):
    //   - Disabled / Unavailable / Over-budget -> Legacy TCP fallback
    //   - Ready                                -> Direct-MR RoCE broadcast
    //   - Faulted                              -> Coordinated fatal error (never silent TCP fallback!)
    bool vision_roce_bcast_enabled() const noexcept { return vision_roce_bcast_enabled_; }

    ds41::vision_roce::VisionTransportState vision_roce_transport_state() const noexcept {
        if (poisoned_.load(std::memory_order_acquire)) {
            return ds41::vision_roce::VisionTransportState::Faulted;
        }
        if (ring_alloc_.is_allocated() && ring_alloc_.control_host() != nullptr &&
            ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            return ds41::vision_roce::VisionTransportState::Faulted;
        }
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active() && !sparknet_.healthy()) {
            return ds41::vision_roce::VisionTransportState::Faulted;
        }
#endif
        if (!vision_roce_bcast_requested_ && !(ring4_vision_roce_requested_ && sparknet_ring4())) {
            return ds41::vision_roce::VisionTransportState::Disabled;
        }
        if (!vision_roce_bcast_enabled_ ||
            !tp_policy_.vision_roce_bcast ||
            !ring_direct_active() || !ring_proxy_.direct_mr_active() ||
            ring_alloc_.control_dev() == nullptr || ring_alloc_.dev_state() == nullptr ||
            ring_alloc_.control_host() == nullptr) {
            return ds41::vision_roce::VisionTransportState::Unavailable;
        }
        return ds41::vision_roce::VisionTransportState::Ready;
    }

    bool vision_roce_bcast_active() const noexcept {
        return vision_roce_transport_state() == ds41::vision_roce::VisionTransportState::Ready;
    }

    size_t vision_roce_chunk_cap_bytes() const noexcept {
        return std::min(roce_chunk_bytes_, std::min(kRingSlotTxBytes, kRingSlotRxBytes));
    }

    // AllReduce for the TP4 vision encoder: canonical ((r0 + r1) + (r2 + r3)) FP32 sum, rounded to BF16.
    // Fails without a connected cluster, where the plain collective would return the partial sum as success.
    bool vision_allreduce_f32(float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq) {
        if (!is_active()) return false;
        return hypercube_allreduce_f32(d_buf, num_elems, stream, seq, /*bf16_ag_exact=*/true);
    }

    // Worker: report one finished CMD_VISION_ENCODE to rank 0. A failure report is best effort, because the
    // abort that follows it closes the socket and rank 0 treats that as a failure too.
    bool send_vision_encode_ack(const ds41::vision_tp::WireVisionEncodeHeader& ehdr, bool ok) noexcept {
        if (rank_ <= 0 || rank0_ctrl_fd_ < 0) return false;
        if (ok && poisoned_.load(std::memory_order_acquire)) return false;
        const ds41::vision_tp::WireVisionEncodeAck ack =
            ds41::vision_tp::make_wire_vision_encode_ack(ehdr, static_cast<uint32_t>(rank_), ok);
        return send_all_deadline(rank0_ctrl_fd_, &ack, sizeof(ack),
                                 std::chrono::steady_clock::now() +
                                     std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs));
    }

    // Rank 0: wait until all workers have reported this image as finished, at most the default control
    // deadline in total. The workers share every collective with rank 0, so a healthy one is at most the
    // epilogue of the last collective behind. The caller must abort the mesh on failure.
    bool wait_vision_encode_acks(
        uint32_t n_vit_h,
        uint32_t n_vit_w,
        uint32_t encode_seq,
        std::string* err_out
    ) {
        if (!is_active() || rank_ != 0 || poisoned_.load(std::memory_order_acquire)) {
            if (err_out) *err_out = "cluster is not connected";
            return false;
        }
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs);
        return ds41::vision_tp::collect_vision_encode_acks(
            static_cast<uint32_t>(world_size_), encode_seq, n_vit_h, n_vit_w,
            [&](uint32_t r, ds41::vision_tp::WireVisionEncodeAck& ack) noexcept {
                return recv_all_deadline(worker_ctrl_fds_[static_cast<size_t>(r)], &ack, sizeof(ack), deadline);
            },
            err_out);
    }

    // P1-1: Coordinated abort after Vision RoCE metadata publication or unrecoverable fault.
    // Poisons the local ring (unblocking GPU waits & proxy) and closes TCP control sockets
    // so peers observe immediate EOF/reset instead of stalling in poll()/recv_all().
    // Registered ring memory stays mapped until shutdown_and_close() quiesces GPU & NIC users.
    void abort_after_vision_fault() noexcept {
        latch_ring_fault();
        for (int r = 0; r < ds41::kWorldSize; ++r) {
            if (worker_ctrl_fds_[static_cast<size_t>(r)] >= 0) {
                (void)::shutdown(worker_ctrl_fds_[static_cast<size_t>(r)], SHUT_RDWR);
                ::close(worker_ctrl_fds_[static_cast<size_t>(r)]);
                worker_ctrl_fds_[static_cast<size_t>(r)] = -1;
            }
        }
        if (rank0_ctrl_fd_ >= 0) {
            (void)::shutdown(rank0_ctrl_fd_, SHUT_RDWR);
            ::close(rank0_ctrl_fd_);
            rank0_ctrl_fd_ = -1;
        }
        // rdma_ctrl_enabled_ stays: clearing it would turn a failed control channel into "never agreed",
        // which may use TCP. shutdown_and_close() resets it.
    }

    // WH-10: Control-plane metadata + positions packet for RoCE-backed CMD_VISION_CHUNK.
    // The BF16 payload goes over the registered Direct-MR RoCE ring, this command ahead of it over the RDMA
    // control channel (broadcast_late_ctrl_packet). The CMD_FORWARD behind it never overtakes it.
    bool broadcast_vision_chunk_roce_meta(
        const uint32_t* positions,
        uint32_t num_rows,
        uint32_t vision_chunk_seq,
        const ds41::vision_roce::VisionBcastPlan& plan
    ) {
        if (!is_active() || rank_ != 0) return true;
        if (num_rows == 0u) return true;
        if (!positions || vision_chunk_seq == 0u || !plan.use_roce()) return false;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        const ds41::vision_roce::WireVisionRoceHeader whdr = ds41::vision_roce::make_wire_roce_header(plan);
        StepCmdHeader hdr{
            kCtrlMagic,
            CMD_VISION_CHUNK,
            num_rows,
            vision_chunk_seq,
            ds41::vision_roce::kVisionRoceWireMagic,
        };
        const size_t pos_bytes = static_cast<size_t>(num_rows) * sizeof(uint32_t);
        tx_cmd_buf_.resize(sizeof(hdr) + sizeof(whdr) + pos_bytes);
        uint8_t* p = tx_cmd_buf_.data();
        std::memcpy(p, &hdr, sizeof(hdr));
        p += sizeof(hdr);
        std::memcpy(p, &whdr, sizeof(whdr));
        p += sizeof(whdr);
        std::memcpy(p, positions, pos_bytes);
        return broadcast_late_ctrl_packet(ds41::vision_roce::kVisionStagedForwardDeadlineMs);
    }

#if defined(DS41_RING_HAS_BCAST_ROOT0_BYTES)
    // WH-10: 100% Async GPU-Polled Registered-Buffer Direct-MR RoCE Root-0 -> all workers
    // Byte Broadcast (`BCAST_ROOT0_BYTES_1HOP`), chunked over `chunk_cap_bytes` (default 12 MiB).
    //   - ZERO `cudaStreamSynchronize`, ZERO CPU/TCP payload bounce!
    //   - Rank 0 stages `d_src_root0[0..total_bytes)` into the registered Direct-MR TX slab
    //     and RDMA-writes it to every worker over dual-rail RoCE (subject to RSBAL config).
    //   - The workers invalidate `d_rx_completion` before chunk 0, wait on the NIC-written
    //     `peer_rx_flag[index of rank 0][rail]`, unpack bit-exact bytes into `d_dst_worker`, and
    //     commit `d_rx_completion` after the final chunk ONLY if the ring remains healthy (P0-3).
    //   - On ring4 (DS41_RING4_VISION_ROCE=1) the proxies send the bytes around the ring in both directions,
    //     see GpuDirectRingProxy::run_direct_ring4_bcast. The kernels are the same.
    //   - With two or three ranks (DS41_TP2_VISION_ROCE, DS41_TP3_VISION_ROCE) every worker is one hop away. There a slot
    //     is used again only after its last reader has released it, and rank 0 has to do that itself: it receives nothing.
    bool ring_bcast_root0_bytes(
        const void* d_src_root0,
        void* d_dst_worker,
        size_t total_bytes,
        size_t chunk_cap_bytes,
        cudaStream_t stream,
        uint32_t vision_seq = 0u,
        ds41::vision::VisionRxCompletion* d_rx_completion = nullptr
    ) {
        if (total_bytes == 0u) return true;
        if (!ds41::comm::ring_world_supported(world_size_)) return false;
        if (rank_ == 0 && !d_src_root0) return false;
        if (rank_ != 0 && !d_dst_worker) return false;
        if (poisoned_.load(std::memory_order_acquire) || !ring_direct_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }

        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        const size_t slot_cap_bytes = vision_roce_chunk_cap_bytes();
        if (!d_ctrl || !d_ds || chunk_cap_bytes == 0u || chunk_cap_bytes > slot_cap_bytes) {
            poisoned_.store(true, std::memory_order_release);
            return false;
        }

        if (rank_ != 0 && d_rx_completion != nullptr) {
            ds41::vision_roce::ds41_vision_rx_begin_kernel<<<1, 1, 0, stream>>>(
                d_rx_completion, vision_seq);
        }

        const uint32_t flags =
            (rsbal_enabled_ ? ds41::comm::kRingFlagRsbalDualRail : ds41::comm::kRingFlagNone) |
            (sparknet_ring4() ? ds41::comm::kRingFlagRing4Split : ds41::comm::kRingFlagNone) |
            ds41::comm::kRingFlagInlineHint;
        const auto* d_src_u8 = static_cast<const uint8_t*>(d_src_root0);
        auto* d_dst_u8       = static_cast<uint8_t*>(d_dst_worker);
        const int pidx_from_root0 = (rank_ > 0) ? ds41::comm::ring_peer_index(rank_, 0, world_size_) : -1;

        for (size_t off = 0u; off < total_bytes; off += chunk_cap_bytes) {
            const size_t cnt = std::min(chunk_cap_bytes, total_bytes - off);
            ds41::comm::ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(
                d_ctrl, d_ds);
            if (rank_ == 0) {
                const size_t stage_work = ((cnt & 15u) == 0u) ? (cnt >> 4) : cnt;
                const unsigned int stage_blocks = static_cast<unsigned int>(
                    std::min<size_t>(48u, std::max<size_t>(1u, (stage_work + 255u) / 256u)));
                ds41::comm::ds41_ring_stage_tx_bytes_kernel<<<stage_blocks, 256, 0, stream>>>(
                    d_ctrl, d_src_u8 + off, static_cast<uint64_t>(cnt), d_ds);
                ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
                    d_ctrl, ds41::comm::GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP,
                    static_cast<uint64_t>(cnt), 1u, flags, d_ds);
                ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                    if constexpr (ds41::comm::ring_uses_rx_credit(decltype(w)::value)) {
                        ds41::comm::ds41_ring_root_release_kernel<decltype(w)::value><<<1, 1, 0, stream>>>(d_ctrl, d_ds);
                    }
                });
            } else {
                ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
                    d_ctrl, ds41::comm::GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP,
                    static_cast<uint64_t>(cnt), 1u, flags, d_ds);
                const size_t unpack_work = ((cnt & 15u) == 0u) ? (cnt >> 4) : cnt;
                const unsigned int unpack_blocks = static_cast<unsigned int>(
                    std::min<size_t>(48u, std::max<size_t>(1u, (unpack_work + 255u) / 256u)));
                ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                    ds41::comm::ds41_ring_wait_one_peer_kernel<decltype(w)::value><<<1, 32, 0, stream>>>(
                        d_ctrl, static_cast<uint64_t>(cnt), pidx_from_root0, 40000000u, 0ull, d_ds);
                    ds41::comm::ds41_ring_unpack_bcast_root0_bytes_kernel<decltype(w)::value><<<unpack_blocks, 256, 0, stream>>>(
                        d_ctrl, d_dst_u8, static_cast<uint64_t>(cnt), static_cast<uint64_t>(off), 0ull, d_ds);
                });
            }
        }

        if (rank_ != 0 && d_rx_completion != nullptr) {
            ds41::vision_roce::ds41_vision_rx_commit_kernel<<<1, 1, 0, stream>>>(
                d_ctrl, d_ds, d_rx_completion, vision_seq);
        }

        record_ring_pending_stream(stream);
        return cudaGetLastError() == cudaSuccess;
    }

    // Arbitrary-root 1-to-all device byte broadcast over GpuDirectRing (`BCAST_ROOT{0..3}_BYTES_1HOP`).
    // Used by compact L20 checkpoint gathers so only actual owning ranks transfer bytes (0 padding).
    bool ring_broadcast_bytes(
        int root,
        void* d_buf,
        size_t total_bytes,
        cudaStream_t stream
    ) {
        if (total_bytes == 0u) return true;
        if (!ds41::comm::ring_world_supported(world_size_) || root < 0 || root >= world_size_ || !d_buf) return false;
        if (poisoned_.load(std::memory_order_acquire) || !ring_direct_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }

        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        const size_t chunk_cap_bytes = std::min(roce_chunk_bytes_, std::min(kRingSlotTxBytes, kRingSlotRxBytes));
        const ds41::comm::GpuDirectRingOp op = ds41::comm::ring_bcast_root_op(root);
        if (!d_ctrl || !d_ds || chunk_cap_bytes == 0u || op == ds41::comm::GpuDirectRingOp::NONE) {
            poisoned_.store(true, std::memory_order_release);
            return false;
        }

        const uint32_t flags =
            (rsbal_enabled_ ? ds41::comm::kRingFlagRsbalDualRail : ds41::comm::kRingFlagNone) |
            (sparknet_ring4() ? ds41::comm::kRingFlagRing4Split : ds41::comm::kRingFlagNone) |
            ds41::comm::kRingFlagInlineHint;
        auto* d_u8 = static_cast<uint8_t*>(d_buf);
        const int pidx_from_root = (rank_ != root) ? ds41::comm::ring_peer_index(rank_, root, world_size_) : -1;

        for (size_t off = 0u; off < total_bytes; off += chunk_cap_bytes) {
            const size_t cnt = std::min(chunk_cap_bytes, total_bytes - off);
            ds41::comm::ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(
                d_ctrl, d_ds);
            if (rank_ == root) {
                const size_t stage_work = ((cnt & 15u) == 0u) ? (cnt >> 4) : cnt;
                const unsigned int stage_blocks = static_cast<unsigned int>(
                    std::min<size_t>(48u, std::max<size_t>(1u, (stage_work + 255u) / 256u)));
                ds41::comm::ds41_ring_stage_tx_bytes_kernel<<<stage_blocks, 256, 0, stream>>>(
                    d_ctrl, d_u8 + off, static_cast<uint64_t>(cnt), d_ds);
                ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
                    d_ctrl, op, static_cast<uint64_t>(cnt), 1u, flags, d_ds);
                ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                    if constexpr (ds41::comm::ring_uses_rx_credit(decltype(w)::value)) {
                        ds41::comm::ds41_ring_root_release_kernel<decltype(w)::value><<<1, 1, 0, stream>>>(d_ctrl, d_ds);
                    }
                });
            } else {
                ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
                    d_ctrl, op, static_cast<uint64_t>(cnt), 1u, flags, d_ds);
                const size_t unpack_work = ((cnt & 15u) == 0u) ? (cnt >> 4) : cnt;
                const unsigned int unpack_blocks = static_cast<unsigned int>(
                    std::min<size_t>(48u, std::max<size_t>(1u, (unpack_work + 255u) / 256u)));
                ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                    ds41::comm::ds41_ring_wait_one_peer_kernel<decltype(w)::value><<<1, 32, 0, stream>>>(
                        d_ctrl, static_cast<uint64_t>(cnt), pidx_from_root, 40000000u, 0ull, d_ds);
                    ds41::comm::ds41_ring_unpack_bcast_root_bytes_kernel<decltype(w)::value><<<unpack_blocks, 256, 0, stream>>>(
                        d_ctrl, d_u8, root, static_cast<uint64_t>(cnt), static_cast<uint64_t>(off), 0ull, d_ds);
                });
            }
        }

        record_ring_pending_stream(stream);
        return cudaGetLastError() == cudaSuccess;
    }
#endif

    // Rows whose token a JSON schema refused, each with its mask: every rank draws them again (sample_rows_masked).
    // Without masks (words = 0): rows whose logits rank 0 needs (gather_row_logits).
    bool broadcast_masked_rows(const ds41::grammar::MaskedRow* rows, int n, const uint32_t* masks, uint32_t words) {
        if (!is_active() || rank_ != 0) return true;
        if (!rows || (masks == nullptr) != (words == 0u) || n <= 0 || n > ds41::grammar::kMaxMaskedRows) return false;
        if (pending_trunc_.has_pending() && !flush_pending_truncate()) return false;
        const uint32_t count = static_cast<uint32_t>(n);
        const StepCmdHeader hdr{kCtrlMagic, CMD_GRAMMAR_MASK, count, words, 0u};
        const size_t row_bytes = static_cast<size_t>(count) * sizeof(*rows);
        const size_t payload   = ds41::grammar::masked_rows_bytes(count, words);
        tx_cmd_buf_.resize(sizeof(hdr) + payload);
        uint8_t* p = tx_cmd_buf_.data();
        std::memcpy(p, &hdr, sizeof(hdr));
        std::memcpy(p + sizeof(hdr), rows, row_bytes);
        if (words > 0u) std::memcpy(p + sizeof(hdr) + row_bytes, masks, payload - row_bytes);
        return broadcast_ctrl_packet(p, tx_cmd_buf_.size(), /*force_tcp=*/false, /*deadline=*/nullptr, /*allow_burst=*/true);
    }

    const std::vector<ds41::grammar::MaskedRow>& last_worker_masked_rows() const noexcept { return worker_masked_rows_; }
    const std::vector<uint32_t>& last_worker_masks() const noexcept { return worker_masks_; }
    void reserve_masked_rows(bool root) {
        constexpr auto n = ds41::grammar::kMaxMaskedRows;
        constexpr auto words = ds41::grammar::vocab_words(ds41::kVocabSize);
        constexpr size_t bytes = sizeof(StepCmdHeader) + ds41::grammar::masked_rows_bytes(n, words);
        if (root) {
            tx_cmd_buf_.reserve(bytes);
            tx_sync_buf_.reserve(sizeof(StepCmdHeader) + bytes);
            tx_burst_frame_.reserve(bytes);
        } else {
            rx_burst_.reserve(bytes);
            worker_masked_rows_.reserve(n);
            worker_masks_.reserve(size_t{n} * words);
        }
    }

    const std::vector<uint32_t>& last_worker_vis_positions() const noexcept { return worker_vis_positions_; }
    const std::vector<uint16_t>& last_worker_vis_embeds() const noexcept { return worker_vis_embeds_bf16_; }
    uint32_t last_worker_vis_chunk_seq() const noexcept { return worker_vis_chunk_seq_; }
    bool last_worker_vis_roce_mode() const noexcept { return worker_vis_roce_mode_; }
    ds41::vision_roce::WireVisionRoceHeader last_worker_vis_roce_hdr() const noexcept { return worker_vis_roce_hdr_; }
    ds41::vision_tp::WireVisionEncodeHeader last_worker_vis_encode_hdr() const noexcept { return worker_vis_encode_hdr_; }
    ds41::vision_roce::WireVisionRoceHeader last_worker_vis_encode_roce_hdr() const noexcept { return worker_vis_encode_roce_hdr_; }
    const std::vector<uint16_t>& last_worker_vis_encode_patches() const noexcept { return worker_vis_encode_patches_bf16_; }
    const std::vector<ds41::vision_dp::WireVisionEncodeHeader>& last_worker_vis_dp_batch() const noexcept { return worker_vis_dp_batch_; }
    const ds41::vision_rank1::WireVisionQuantumCmd& last_worker_vis_quantum_cmd() const noexcept { return worker_vis_quantum_cmd_; }
    std::vector<uint16_t> take_worker_vis_encode_patches() noexcept {
        std::vector<uint16_t> out;
        out.swap(worker_vis_encode_patches_bf16_);
        return out;
    }
    void release_worker_vis_encode_patches() noexcept { std::vector<uint16_t>().swap(worker_vis_encode_patches_bf16_); }
    bool last_worker_cmd_tcp() const noexcept { return last_cmd_tcp_; }
    uint32_t last_worker_fwd_vis_seq() const noexcept { return worker_fwd_vis_seq_; }
    WirePrefillSlice last_worker_prefill_slice() const noexcept { return worker_prefill_slice_; }
    WirePaired32k last_worker_paired_32k() const noexcept { return worker_paired_32k_; }
    WireLayerMajor last_worker_layer_major() const noexcept { return worker_layer_major_; } // count 0: one chunk
    const ds41::cold_shield::Rows& last_worker_cold_shield() const noexcept { return worker_cold_shield_; }
    void set_max_active_requests(uint32_t max_active) noexcept {
        // Wire framing floor stays at kMaxActiveRequests (64) because StartupAgreement only folds
        // active caps > 64; capping below 64 is enforced at admission on rank 0 without risking a
        // worker-side mesh poison on un-agreed 1..63 overrides.
        constexpr uint32_t kMinWireB = static_cast<uint32_t>(ds41::kMaxActiveRequests);
        constexpr uint32_t kMaxWireB = static_cast<uint32_t>(ds41::kMaxSlots);
        if (max_active <= kMinWireB) {
            max_active_ctrl_b_ = kMinWireB;
        } else if (max_active > kMaxWireB) {
            max_active_ctrl_b_ = kMaxWireB;
        } else {
            max_active_ctrl_b_ = max_active;
        }
    }
    uint32_t max_active_requests() const noexcept { return max_active_ctrl_b_; }

    static bool valid_ctrl_slot_id(int32_t s) noexcept {
        return s >= 0 && s < ds41::kMaxSlots;
    }
    static bool valid_ctrl_slot_id_or_none(int32_t s) noexcept {
        return s == -1 || valid_ctrl_slot_id(s);
    }
    static bool valid_ctrl_slots_vec(const std::vector<int32_t>& v) noexcept {
        for (int32_t s : v) {
            if (!valid_ctrl_slot_id(s)) return false;
        }
        return true;
    }
    bool valid_ctrl_draft_rows_vec(const std::vector<int32_t>& v) const noexcept {
        const int32_t max_draft_rows =
            static_cast<int32_t>(max_active_ctrl_b_) * ds41::runtime::kMaxSpecK;
        for (int32_t r : v) {
            if (r < 0 || r >= max_draft_rows) return false;
        }
        return true;
    }
    static bool valid_ctrl_trunc_items(const std::vector<WireTruncateItem>& items) noexcept {
        for (const auto& it : items) {
            if (!valid_ctrl_slot_id(it.slot_id)) return false;
        }
        return true;
    }
    static bool valid_ctrl_fork_cmd(const WireForkCmd& fc) noexcept {
        if (!valid_ctrl_slot_id(fc.src_slot)) return false;
        if (fc.num_forks < 0 || fc.num_forks > ds41::ctrl::kMaxWireForkBranches) return false;
        for (int32_t i = 0; i < fc.num_forks; ++i) {
            if (!valid_ctrl_slot_id(fc.fork_slot[i])) return false;
            if (i == 0) {
                if (fc.fork_len[0] < 1 || fc.fork_len[0] > ds41::ctrl::kMaxWireForkLen) return false;
            } else if (fc.fork_len[i] != 1) {
                return false;
            }
        }
        return true;
    }

    // Shared command deserializer used identically by BOTH Rail-0 RDMA ctrl and buffered TCP ctrl!
    template <typename ByteReader>
    WorkerPollStatus parse_ctrl_cmd_body(
        const StepCmdHeader& hdr,
        ByteReader& reader,
        int32_t& out_slot_id,
        int32_t& out_spec_k,
        std::vector<int32_t>& out_slots,
        std::vector<int32_t>& out_tokens,
        std::vector<int32_t>& out_positions,
        std::vector<ds41::SampleParams>& out_sample_params,
        std::vector<WireTruncateItem>& out_trunc_items,
        bool& out_has_sp,
        uint32_t& out_fwd_flags,
        uint32_t& out_prompt_total_len,
        std::vector<ds41::runtime::Ds41Tp4Runtime::BlockVerifySlotReq>* out_bv_reqs,
        uint64_t* out_proposal_scales_u64,
        WireForkCmd* out_fork_cmd,
        std::vector<int32_t>* out_snap_slots,
        std::vector<int32_t>* out_snap_ks,
        WireEngramLookaheadHdr* out_la_hdr = nullptr,
        std::vector<int32_t>* out_la_tokens = nullptr,
        ds41::ot_fork::SparseForkSupport* out_sparse_fork = nullptr,
        bool* out_has_sparse_fork = nullptr,
        std::vector<ds41::propcal_p19c::DevicePropCalTable5x4>* out_p19c_tables = nullptr,
        std::vector<ds41::propcal_p19c::DeviceSlotSuffixTable>* out_p19c_suffix_tbls = nullptr,
        std::vector<float>* out_p25b_oco_inv_tau = nullptr,
        std::vector<ds41::p25b::DeviceSamSoftPriorTable>* out_p25b_sp_tbls = nullptr,
        std::vector<int32_t>* out_p25b_hfd_masked_slots = nullptr,
        bool* out_has_inline_trunc = nullptr,
        bool* out_has_inline_trunc_fork = nullptr,
        WireForkCmd* out_inline_trunc_fork_cmd = nullptr,
        int32_t* out_draft_k = nullptr,
        int recv_deadline_ms = 0
    ) {
        if (hdr.op == CMD_SHUTDOWN) {
            worker_shutdown_ = true;
            worker_clean_shutdown_ = true;
            return WorkerPollStatus::CmdShutdown;
        }
        if (hdr.op == CMD_NOP) {
            ctrl_spin_active_ = false;
            return WorkerPollStatus::Timeout;
        }
        if (hdr.op == CMD_PREFILL_RESUME) {
            worker_prefill_slice_ = WirePrefillSlice{hdr.count, hdr.flags};
            if (hdr.count == 0u || !ds41::prefill_slice::valid_mask(hdr.flags)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            return WorkerPollStatus::CmdPrefillResume;
        }
        if (hdr.op == CMD_RESET_SLOT) {
            if (hdr.flags > 2u || hdr.count >= static_cast<uint32_t>(ds41::kMaxSlots)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_slot_id = static_cast<int32_t>(hdr.count);
            out_fwd_flags = hdr.flags;
            return WorkerPollStatus::CmdResetSlot;
        }
        if (hdr.op == CMD_CHECKPOINT_SLOT) {
            if (hdr.count >= static_cast<uint32_t>(ds41::kMaxSlots)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_slot_id = static_cast<int32_t>(hdr.count);
            out_spec_k = static_cast<int32_t>(hdr.flags); // carries ckpt_id
            return WorkerPollStatus::CmdCheckpointSlot;
        }
        if (hdr.op == CMD_ADOPT_PARKED) {
            if (hdr.count >= static_cast<uint32_t>(ds41::kMaxSlots)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_slot_id = static_cast<int32_t>(hdr.count);
            out_spec_k = static_cast<int32_t>(hdr.flags); // carries ckpt_id
            int32_t new_len = 0;
            if (!reader.read_exact(&new_len, sizeof(int32_t))) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_positions.assign(1u, new_len);
            if (ds41::prefix_resume::adopt_has_payload(hdr.flags)) {
                int32_t extra[2] = {0, -1}; // keep_len, donor_slot
                if (!reader.read_exact(extra, sizeof(extra)) ||
                    !valid_ctrl_slot_id_or_none(extra[1])) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                out_positions.push_back(extra[0]);
                out_positions.push_back(extra[1]);
            }
            return WorkerPollStatus::CmdAdoptParked;
        }
        if (hdr.op == CMD_NVME_KV) {
            if (!reader.read_exact(&worker_nvme_kv_, sizeof(worker_nvme_kv_))) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            worker_nvme_kv_live_.clear();
            if (worker_nvme_kv_.kind == kNvmeKvRetain && worker_nvme_kv_.n_supersede > 0u) {
                const uint32_t n = worker_nvme_kv_.n_supersede;
                if (n <= 2u * ds41::nvme_kv::kMaxRecords) worker_nvme_kv_live_.resize(n);
                if (worker_nvme_kv_live_.empty() ||
                    !reader.read_exact(worker_nvme_kv_live_.data(), n * sizeof(WireNvmeKvLive))) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
            }
            return WorkerPollStatus::CmdNvmeKv;
        }
        if (hdr.op == CMD_KV_VMM_SYNC) {
            if (!kv_vmm_enabled_) {
                poison_and_abort_ctrl();
                return WorkerPollStatus::Error;
            }
            if (!reader.read_exact_until(&worker_kv_vmm_cmd_, sizeof(worker_kv_vmm_cmd_), worker_cmd_deadline_) ||
                worker_kv_vmm_cmd_.n_slabs != hdr.count ||
                worker_kv_vmm_cmd_.op != hdr.flags ||
                worker_kv_vmm_cmd_.tx_id != hdr.prompt_total_len ||
                worker_kv_vmm_cmd_.tx_id == 0u ||
                (worker_kv_vmm_last_tx_id_ != 0u &&
                 !ds41::ctrl::seq_is_behind(worker_kv_vmm_last_tx_id_, worker_kv_vmm_cmd_.tx_id)) ||
                (worker_kv_vmm_cmd_.flags & ~kKvVmmFlagValidMask) != 0u ||
                worker_kv_vmm_cmd_.n_slabs > ds41::kv_vmm::kMaxWireSlabs) {
                poison_and_abort_ctrl();
                return WorkerPollStatus::Error;
            }
            worker_kv_vmm_last_tx_id_ = worker_kv_vmm_cmd_.tx_id;
            worker_kv_vmm_slabs_.clear();
            if (worker_kv_vmm_cmd_.n_slabs > 0u) {
                worker_kv_vmm_slabs_.resize(worker_kv_vmm_cmd_.n_slabs);
                if (!reader.read_exact_until(worker_kv_vmm_slabs_.data(),
                                             worker_kv_vmm_slabs_.size() * sizeof(int32_t),
                                             worker_cmd_deadline_)) {
                    poison_and_abort_ctrl();
                    return WorkerPollStatus::Error;
                }
            }
            return WorkerPollStatus::CmdKvVmmSync;
        }
        if (hdr.op == CMD_EVICT_PARKED) {
            if (hdr.count >= static_cast<uint32_t>(ds41::kMaxSlots)) {
                poison_and_abort_ctrl();
                return WorkerPollStatus::Error;
            }
            out_slot_id = static_cast<int32_t>(hdr.count);
            const auto evict_mode = ds41::ctrl::validate_evict_parked_wire(
                hdr.flags, hdr.prompt_total_len, worker_kv_vmm_last_tx_id_, /*check_monotonic=*/true);
            if (evict_mode == ds41::ctrl::EvictParkedMode::Invalid) {
                poison_and_abort_ctrl();
                return WorkerPollStatus::Error;
            }
            if (evict_mode == ds41::ctrl::EvictParkedMode::VmmAck) {
                worker_evict_vmm_tx_id_ = hdr.prompt_total_len;
                worker_kv_vmm_last_tx_id_ = hdr.prompt_total_len;
            } else {
                worker_evict_vmm_tx_id_ = 0u;
            }
            out_fwd_flags = hdr.flags;
            return WorkerPollStatus::CmdEvictParked;
        }
        if (hdr.op == CMD_SAMPLE_FROM_HIDDEN) {
            if (hdr.count >= static_cast<uint32_t>(ds41::kMaxSlots)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_slot_id = static_cast<int32_t>(hdr.count);
            int32_t pos = 0;
            WireSampleParams wsp{};
            if (!reader.read_exact(&pos, sizeof(int32_t)) ||
                !reader.read_exact(&wsp, sizeof(wsp))) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_positions.assign(1u, pos);
            out_sample_params.assign(1u, ds41::SampleParams{wsp.seed, wsp.temperature, wsp.top_p, wsp.top_k});
            out_has_sp = true;
            return WorkerPollStatus::CmdSampleFromHidden;
        }
        if (hdr.op == CMD_SAMPLE_FROM_HIDDEN_BATCH) {
            const uint32_t B = hdr.count;
            if (hdr.flags != 0u || hdr.prompt_total_len != 0u ||
                !ds41::sync_opt::validate_batch_prefix_sample_count(B, static_cast<int>(max_active_ctrl_b_))) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_slots.resize(B);
            out_positions.resize(B);
            std::vector<WireSampleParams> wsps(B);
            if (!reader.read_exact(out_slots.data(), static_cast<size_t>(B) * sizeof(int32_t)) ||
                !reader.read_exact(out_positions.data(), static_cast<size_t>(B) * sizeof(int32_t)) ||
                !reader.read_exact(wsps.data(), static_cast<size_t>(B) * sizeof(WireSampleParams)) ||
                !valid_ctrl_slots_vec(out_slots) ||
                !reader.exhausted()) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_sample_params.resize(B);
            for (uint32_t i = 0u; i < B; ++i) {
                out_sample_params[i] = ds41::SampleParams{
                    wsps[i].seed, wsps[i].temperature, wsps[i].top_p, wsps[i].top_k};
            }
            out_has_sp = true;
            return WorkerPollStatus::CmdSampleFromHiddenBatch;
        }
        if (hdr.op == CMD_DRAFT_DSPARK) {
            const uint32_t B = hdr.count;
            const uint32_t K = hdr.flags & kDraftDepthMask;
            if (B == 0 || B > max_active_ctrl_b_ ||
                K == 0 || K > static_cast<uint32_t>(ds41::runtime::kMaxSpecK) ||
                !wire_draft_body_blk_valid(hdr.flags, K)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_spec_k = static_cast<int32_t>(K);
            out_fwd_flags = hdr.flags;
            out_slots.resize(B);
            out_tokens.resize(B);
            out_positions.resize(B);
            out_has_sp = (hdr.flags & 0x10000u) != 0;
            if (!reader.read_exact(out_slots.data(), B * sizeof(int32_t)) ||
                !reader.read_exact(out_tokens.data(), B * sizeof(int32_t)) ||
                !reader.read_exact(out_positions.data(), B * sizeof(int32_t)) ||
                !valid_ctrl_slots_vec(out_slots)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_sample_params.clear();
            if (out_has_sp) {
                std::vector<WireSampleParams> wire_sp(B);
                if (!reader.read_exact(wire_sp.data(), B * sizeof(WireSampleParams))) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                out_sample_params.resize(B);
                for (uint32_t b = 0; b < B; ++b) {
                    if (out_draft_k && (hdr.flags & kDraftFlagSlotDepth)) {
                        out_draft_k[b] = wire_sp[b].draft_k;
                    }
                    out_sample_params[b] = ds41::SampleParams{
                        wire_sp[b].seed,
                        wire_sp[b].temperature,
                        wire_sp[b].top_p,
                        wire_sp[b].top_k,
                    };
                }
            }
            if ((hdr.flags & 0x40000u) != 0u) {
                uint64_t sc_u64 = 0ULL;
                if (!reader.read_exact(&sc_u64, sizeof(uint64_t))) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                if (out_proposal_scales_u64) *out_proposal_scales_u64 = sc_u64;
            }
            if (out_p19c_tables) out_p19c_tables->clear();
            if ((hdr.flags & 0x100000u) != 0u) {
                std::vector<ds41::propcal_p19c::DevicePropCalTable5x4> tmp_t(B);
                if (!reader.read_exact(tmp_t.data(), static_cast<size_t>(B) * sizeof(ds41::propcal_p19c::DevicePropCalTable5x4))) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                if (out_p19c_tables) *out_p19c_tables = std::move(tmp_t);
            }
            if (out_p19c_suffix_tbls) out_p19c_suffix_tbls->clear();
            if ((hdr.flags & 0x400000u) != 0u) {
                std::vector<ds41::propcal_p19c::DeviceSlotSuffixTable> tmp_s(B);
                if (!reader.read_exact(tmp_s.data(), static_cast<size_t>(B) * sizeof(ds41::propcal_p19c::DeviceSlotSuffixTable))) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                if (out_p19c_suffix_tbls) *out_p19c_suffix_tbls = std::move(tmp_s);
            }
            if (out_p25b_oco_inv_tau) out_p25b_oco_inv_tau->clear();
            if ((hdr.flags & 0x01000000u) != 0u) {
                std::vector<float> tmp_o(B);
                if (!reader.read_exact(tmp_o.data(), static_cast<size_t>(B) * sizeof(float))) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                if (out_p25b_oco_inv_tau) *out_p25b_oco_inv_tau = std::move(tmp_o);
            }
            if (out_p25b_sp_tbls) out_p25b_sp_tbls->clear();
            if ((hdr.flags & 0x02000000u) != 0u) {
                std::vector<ds41::p25b::DeviceSamSoftPriorTable> tmp_sp(B);
                if (!reader.read_exact(tmp_sp.data(), static_cast<size_t>(B) * sizeof(ds41::p25b::DeviceSamSoftPriorTable))) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                if (out_p25b_sp_tbls) *out_p25b_sp_tbls = std::move(tmp_sp);
            }
            if (out_p25b_hfd_masked_slots) out_p25b_hfd_masked_slots->clear();
            if ((hdr.flags & 0x04000000u) != 0u &&
                (hdr.flags & 0x08000000u) != 0u &&
                (hdr.flags & 0x10000000u) == 0u) {
                std::vector<int32_t> tmp_hm(B);
                if (!reader.read_exact(tmp_hm.data(), static_cast<size_t>(B) * sizeof(int32_t))) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                if (out_p25b_hfd_masked_slots) *out_p25b_hfd_masked_slots = std::move(tmp_hm);
            }
            if ((hdr.flags & kDraftFlagInlineTruncate) != 0u) {
                bool has_tf = false;
                WireForkCmd tf_cmd{};
                if (!ds41::ctrl::CoalescedTruncateState<WireTruncateItem, WireForkCmd>::read_inline_trailer(
                        reader, out_trunc_items, has_tf, tf_cmd, max_active_ctrl_b_) ||
                    !valid_ctrl_trunc_items(out_trunc_items) ||
                    (has_tf && !valid_ctrl_fork_cmd(tf_cmd))) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                if (out_has_inline_trunc) *out_has_inline_trunc = true;
                if (out_has_inline_trunc_fork) *out_has_inline_trunc_fork = has_tf;
                if (out_inline_trunc_fork_cmd && has_tf) *out_inline_trunc_fork_cmd = tf_cmd;
            }
            return WorkerPollStatus::CmdDraftDspark;
        }
        if (hdr.op == CMD_PREPARE_FORK || hdr.op == CMD_FINISH_FORK) {
            WireForkCmd fc{};
            if (!reader.read_exact(&fc, sizeof(WireForkCmd)) ||
                !valid_ctrl_fork_cmd(fc)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            if (out_fork_cmd) *out_fork_cmd = fc;
            return (hdr.op == CMD_PREPARE_FORK)
                ? WorkerPollStatus::CmdPrepareFork
                : WorkerPollStatus::CmdFinishFork;
        }
        if (hdr.op == CMD_SNAPSHOT_SPEC) {
            const uint32_t B = hdr.count;
            if (B == 0 || B > max_active_ctrl_b_) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_slots.resize(B);
            out_tokens.resize(B); // carries per-slot K
            if (!reader.read_exact(out_slots.data(), B * sizeof(int32_t)) ||
                !reader.read_exact(out_tokens.data(), B * sizeof(int32_t)) ||
                !valid_ctrl_slots_vec(out_slots)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            return WorkerPollStatus::CmdSnapshotSpec;
        }
        if (hdr.op == CMD_TRUNCATE_SLOT) {
            const uint32_t C = hdr.count;
            const bool has_inline_fork = (hdr.flags & 1u) != 0u;
            if ((C == 0u && !has_inline_fork) || C > max_active_ctrl_b_) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_fwd_flags = hdr.flags;
            if (has_inline_fork) {
                WireForkCmd fc{};
                if (!reader.read_exact(&fc, sizeof(WireForkCmd)) ||
                    !valid_ctrl_fork_cmd(fc)) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                if (out_fork_cmd) *out_fork_cmd = fc;
            }
            out_trunc_items.resize(C);
            if ((C > 0u && !reader.read_exact(out_trunc_items.data(), C * sizeof(WireTruncateItem))) ||
                !valid_ctrl_trunc_items(out_trunc_items)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            return WorkerPollStatus::CmdTruncateSlot;
        }
        if (hdr.op == CMD_FORWARD) {
            const uint32_t M = hdr.count;
            const bool is_paired_32k = (hdr.flags & kFwdFlagPaired32k) != 0u;
            const bool is_layer_major = (hdr.flags & kFwdFlagLayerMajor) != 0u;
            const uint32_t max_m = static_cast<uint32_t>(ds41::runtime::kMaxPrefillBatch) *
                                   (is_layer_major ? static_cast<uint32_t>(ds41::tp1_lm::kMaxSubchunks) : is_paired_32k ? 2u : 1u);
            if (M == 0 || M > max_m || (is_layer_major && (hdr.flags & ~kFwdLayerMajorAllows) != 0u)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            if (!ds41::prefix_resume::force_prefill_wire_ok(
                    hdr.flags, kFwdForcePrefillExcludes, M, hdr.prompt_total_len)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            const bool compact = (hdr.flags & kFwdFlagCompactPrefill) != 0u;
            const bool pair_run = (hdr.flags & kFwdFlagPairRun) != 0u;
            if ((compact && !roce_prefill_ctrl_) ||
                (pair_run && (!multi_pair_cmd_ || compact || !is_paired_32k))) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_slots.resize(M);
            out_tokens.resize(M);
            out_positions.resize(M);
            out_has_sp = (hdr.flags & 1u) != 0;
            out_fwd_flags = hdr.flags & ~(kFwdFlagCompactPrefill | kFwdFlagPairRun); // the rows are expanded right here
            out_prompt_total_len = hdr.prompt_total_len;
            out_sample_params.clear();
            const bool rows_ok = pair_run
                ? pair_run_rx_.read_rows<WireSampleParams>(
                      reader, M, out_has_sp, hdr.prompt_total_len, out_slots, out_tokens, out_positions, out_sample_params)
                : compact
                ? ds41::prefill_ctrl::read_compact_rows<WireSampleParams>(
                      reader, M, out_has_sp, out_slots, out_tokens, out_positions, out_sample_params)
                : (reader.read_exact(out_slots.data(), M * sizeof(int32_t)) &&
                   reader.read_exact(out_tokens.data(), M * sizeof(int32_t)) &&
                   reader.read_exact(out_positions.data(), M * sizeof(int32_t)));
            if (!rows_ok || !valid_ctrl_slots_vec(out_slots)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            if (out_has_sp && !compact && !pair_run) {
                worker_wire_sp_.resize(M);
                if (!reader.read_exact(worker_wire_sp_.data(), M * sizeof(WireSampleParams))) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                out_sample_params.resize(M);
                for (uint32_t m = 0; m < M; ++m) {
                    out_sample_params[m] = ds41::SampleParams{
                        worker_wire_sp_[m].seed,
                        worker_wire_sp_[m].temperature,
                        worker_wire_sp_[m].top_p,
                        worker_wire_sp_[m].top_k,
                    };
                }
            }
            if ((hdr.flags & kFwdFlagInlineSnapshotSpec) != 0u) {
                uint32_t B_snap = 0u;
                if (!reader.read_exact(&B_snap, sizeof(uint32_t)) ||
                    B_snap == 0u || B_snap > max_active_ctrl_b_) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                std::vector<int32_t> tmp_slots(B_snap);
                std::vector<int32_t> tmp_ks(B_snap);
                if (!reader.read_exact(tmp_slots.data(), B_snap * sizeof(int32_t)) ||
                    !reader.read_exact(tmp_ks.data(), B_snap * sizeof(int32_t)) ||
                    !valid_ctrl_slots_vec(tmp_slots)) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                if (out_snap_slots) *out_snap_slots = std::move(tmp_slots);
                if (out_snap_ks)    *out_snap_ks    = std::move(tmp_ks);
            }
            if ((hdr.flags & kFwdFlagInlinePrepareFork) != 0u) {
                WireForkCmd fc{};
                if (!reader.read_exact(&fc, sizeof(WireForkCmd)) ||
                    !valid_ctrl_fork_cmd(fc)) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                if (out_fork_cmd) *out_fork_cmd = fc;
            }
            if ((hdr.flags & kFwdFlagInlineEngramLookahead) != 0u) {
                WireEngramLookaheadHdr lah{};
                if (!reader.read_exact(&lah, sizeof(WireEngramLookaheadHdr)) ||
                    !ds41::paired_32k::validate_lookahead_hdr(
                        lah.slot_id, lah.pos0, lah.next_m,
                        lah.next_pp_ab, lah.next_pp_ma, lah.reserved,
                        ds41::kMaxSlots, ds41::runtime::kMaxPrefillBatch, ds41::kMaxCtx,
                        is_paired_32k, hdr.flags,
                        out_slots[0], out_positions[0], static_cast<int32_t>(M),
                        hdr.prompt_total_len, world_size_)) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                std::vector<int32_t> tmp_la(static_cast<size_t>(lah.next_m));
                if (pair_run ? !pair_run_rx_.copy(lah.pos0, lah.next_m, tmp_la)
                             : !reader.read_exact(tmp_la.data(), static_cast<size_t>(lah.next_m) * sizeof(int32_t))) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                if (out_la_hdr) *out_la_hdr = lah;
                if (out_la_tokens) *out_la_tokens = std::move(tmp_la);
            }
            if ((hdr.flags & kFwdFlagInlineTruncate) != 0u) {
                bool has_tf = false;
                WireForkCmd tf_cmd{};
                if (!ds41::ctrl::CoalescedTruncateState<WireTruncateItem, WireForkCmd>::read_inline_trailer(
                        reader, out_trunc_items, has_tf, tf_cmd, max_active_ctrl_b_) ||
                    !valid_ctrl_trunc_items(out_trunc_items) ||
                    (has_tf && !valid_ctrl_fork_cmd(tf_cmd))) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                if (out_has_inline_trunc) *out_has_inline_trunc = true;
                if (out_has_inline_trunc_fork) *out_has_inline_trunc_fork = has_tf;
                if (out_inline_trunc_fork_cmd && has_tf) *out_inline_trunc_fork_cmd = tf_cmd;
            }
            worker_fwd_vis_seq_ = 0u;
            if ((hdr.flags & kFwdFlagHasVisionChunk) != 0u) {
                uint32_t vseq = 0u;
                if (!reader.read_exact(&vseq, sizeof(uint32_t)) || vseq == 0u) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                worker_fwd_vis_seq_ = vseq;
            }
            worker_prefill_slice_ = WirePrefillSlice{};
            if ((hdr.flags & kFwdFlagPrefillSlice) != 0u &&
                (!reader.read_exact(&worker_prefill_slice_, sizeof(worker_prefill_slice_)) ||
                 !worker_prefill_slice_.valid())) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            worker_paired_32k_ = WirePaired32k{};
            if ((hdr.flags & kFwdFlagPaired32k) != 0u) {
                constexpr uint32_t kIncompatiblePairedFlags =
                    kFwdFlagSeedPrefillDsparkWin | kFwdFlagLmHeadSliceTails |
                    kFwdFlagInlineSnapshotSpec | kFwdFlagInlinePrepareFork |
                    kFwdFlagHasVisionChunk | kFwdFlagVisionClass |
                    kFwdFlagPrefillSlice | 8u | 16u;
                if ((hdr.flags & kIncompatiblePairedFlags) != 0u ||
                    !reader.read_exact(&worker_paired_32k_, sizeof(worker_paired_32k_)) ||
                    !worker_paired_32k_.valid(static_cast<int>(M), max_paired_chunk1_)) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                const bool p32k_tail_absorbed =
                    worker_paired_32k_.chunk1_tokens > ds41::paired_32k::kFullChunkTokens;
                const bool p32k_tail_final_ok = !p32k_tail_absorbed || (
                    ds41::tp::tp_feature_policy(world_size_).paired_32k_tail_absorb &&
                    (hdr.flags & 4u) == 0u &&
                    (hdr.flags & kFwdFlagInlineEngramLookahead) == 0u &&
                    hdr.prompt_total_len > 0u &&
                    out_positions[0] >= 0 &&
                    static_cast<uint64_t>(out_positions[0]) + static_cast<uint64_t>(M) ==
                        static_cast<uint64_t>(hdr.prompt_total_len));
                if (!p32k_tail_final_ok) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
            }
            // Behind all trailers: a chunk that more chunks follow is plain rows.
            if ((hdr.flags & kFwdFlagSharedPrefill) != 0u &&
                (hdr.flags & (kFwdForcePrefillExcludes | kFwdFlagForcePrefillClass | kFwdFlagInlineEngramLookahead)) != 0u) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            worker_cold_shield_ = ds41::cold_shield::Rows{};
            if ((hdr.flags & kFwdFlagColdShield) != 0u &&
                (!reader.read_exact(&worker_cold_shield_, sizeof(worker_cold_shield_)) ||
                 !worker_cold_shield_.valid(static_cast<int>(M)))) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            worker_layer_major_ = WireLayerMajor{};
            if (is_layer_major && (!reader.read_exact(&worker_layer_major_, sizeof(worker_layer_major_)) ||
                                   !worker_layer_major_.valid(static_cast<int>(M)))) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            return WorkerPollStatus::CmdForward;
        }
        if (hdr.op == CMD_BLOCK_VERIFY) {
            const uint32_t N = hdr.count;
            if (N == 0 || N > max_active_ctrl_b_ || !out_bv_reqs) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            const bool has_sf = (hdr.flags & kBvFlagHasSparseFork) != 0u;
            out_fwd_flags = (hdr.flags & 0xFFu); // encodes SpecVerifyMode
            out_bv_reqs->resize(N);
            const size_t payload_bytes =
                static_cast<size_t>(N) * sizeof(ds41::runtime::Ds41Tp4Runtime::BlockVerifySlotReq);
            if (!reader.read_exact(out_bv_reqs->data(), payload_bytes)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            for (const auto& req : *out_bv_reqs) {
                if (!valid_ctrl_slot_id_or_none(req.slot_id) ||
                    !valid_ctrl_slot_id_or_none(req.kv_slot_id) ||
                    !valid_ctrl_slot_id_or_none(req.fork_sib_slot) ||
                    !valid_ctrl_slot_id_or_none(req.fork_sib_slot2)) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
            }
            if (has_sf) {
                ds41::ot_fork::SparseForkSupport sf{};
                if (!reader.read_exact(&sf, sizeof(sf))) {
                    poisoned_ = true;
                    return WorkerPollStatus::Error;
                }
                if (out_sparse_fork) *out_sparse_fork = sf;
                if (out_has_sparse_fork) *out_has_sparse_fork = true;
            } else {
                if (out_has_sparse_fork) *out_has_sparse_fork = false;
            }
            return WorkerPollStatus::CmdBlockVerify;
        }
        if (hdr.op == CMD_EVAL_DSPARK_PROBS) {
            const uint32_t N = hdr.count;
            if (N == 0 || N > max_active_ctrl_b_) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_slots.resize(N);
            out_tokens.resize(N);
            std::vector<double> temps_d(N, 1.0);
            if (!reader.read_exact(out_slots.data(), static_cast<size_t>(N) * sizeof(int32_t)) ||
                !reader.read_exact(out_tokens.data(), static_cast<size_t>(N) * sizeof(int32_t)) ||
                !reader.read_exact(temps_d.data(), static_cast<size_t>(N) * sizeof(double)) ||
                !valid_ctrl_draft_rows_vec(out_slots)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_sample_params.resize(N);
            for (uint32_t i = 0; i < N; ++i) {
                uint64_t tbits = 0ULL;
                std::memcpy(&tbits, &temps_d[i], sizeof(double));
                out_sample_params[i].seed = tbits;
            }
            return WorkerPollStatus::CmdEvalDsparkProbs;
        }
        if (hdr.op == CMD_TRACE_GATHER_TOP32) {
            const uint32_t N = hdr.count;
            if (N == 0 || N > 256u) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_slots.resize(N);
            out_positions.resize(N);
            out_tokens.resize(N);
            if (!reader.read_exact(out_slots.data(), static_cast<size_t>(N) * sizeof(int32_t)) ||
                !reader.read_exact(out_positions.data(), static_cast<size_t>(N) * sizeof(int32_t)) ||
                !reader.read_exact(out_tokens.data(), static_cast<size_t>(N) * sizeof(int32_t)) ||
                !valid_ctrl_draft_rows_vec(out_slots)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            return WorkerPollStatus::CmdTraceGatherTop32;
        }
        if (hdr.op == CMD_PROMPT_LOGPROBS) {
            const uint32_t M = hdr.count;
            if (M == 0u || M > static_cast<uint32_t>(ds41::runtime::kMaxPrefillBatch) ||
                (hdr.flags & ~3u) != 0u ||
                hdr.prompt_total_len >= static_cast<uint32_t>(ds41::kMaxSlots)) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            reader.tighten_deadline(
                std::chrono::steady_clock::now() +
                std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs));
            out_slot_id = static_cast<int32_t>(hdr.prompt_total_len);
            out_fwd_flags = hdr.flags;
            out_tokens.resize(M);
            if (!reader.read_exact(out_tokens.data(), static_cast<size_t>(M) * sizeof(int32_t))) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            return WorkerPollStatus::CmdPromptLogprobs;
        }
        if (hdr.op == CMD_DSPARK_FORK_CONT) {
            WireDsparkForkContCmd cmd{};
            if (!reader.read_exact(&cmd, sizeof(cmd)) ||
                cmd.num_cont < 1 || cmd.num_cont > ds41::ytree_p28a::kMaxContSteps ||
                cmd.fork_depth < 0 || cmd.alt_tok < 0 || cmd.base_pos < 0) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            out_slot_id   = cmd.fork_depth;
            out_spec_k    = cmd.num_cont;
            out_tokens    = {cmd.alt_tok};
            out_positions = {cmd.base_pos};
            out_sample_params = {ds41::SampleParams{
                cmd.sp.seed, cmd.sp.temperature, cmd.sp.top_p, cmd.sp.top_k}};
            return WorkerPollStatus::CmdDsparkForkCont;
        }
        if (hdr.op == CMD_VISION_CHUNK) {
            // Establish exception-safe vision abort ownership before any allocating resize or read;
            // disarmed only once the parsed CmdVisionChunk transfers cleanly to WorkerVisTxGuard.
            struct ParseVisAbortGuard {
                ClusterMesh* self = nullptr;
                bool committed = false;
                ~ParseVisAbortGuard() noexcept {
                    if (!committed && self) self->abort_after_vision_fault();
                }
            } vis_parse_guard{this, false};
            const uint32_t num_rows = hdr.count;
            const uint32_t vis_seq  = hdr.flags;
            if (num_rows == 0u || num_rows > ds41::vision_roce::kVisionRoceMaxRows || vis_seq == 0u) {
                return WorkerPollStatus::Error;
            }
            if (hdr.prompt_total_len == ds41::vision_roce::kVisionRoceWireMagic) {
                reader.tighten_deadline(
                    std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(ds41::vision_roce::kVisionStagedForwardDeadlineMs));
                ds41::vision_roce::WireVisionRoceHeader whdr{};
                if (!reader.read_exact(&whdr, sizeof(whdr)) ||
                    vision_roce_transport_state() != ds41::vision_roce::VisionTransportState::Ready ||
                    !ds41::vision_roce::validate_wire_roce_header(
                        whdr, num_rows, ds41::vision_roce::kVisionRowBytesBf16,
                        vision_roce_chunk_cap_bytes())) {
                    return WorkerPollStatus::Error;
                }
                worker_vis_positions_.resize(num_rows);
                worker_vis_embeds_bf16_.clear();
                if (!reader.read_exact(worker_vis_positions_.data(),
                                       static_cast<size_t>(num_rows) * sizeof(uint32_t))) {
                    return WorkerPollStatus::Error;
                }
                worker_vis_roce_mode_ = true;
                worker_vis_roce_hdr_  = whdr;
                worker_vis_chunk_seq_ = vis_seq;
                vis_parse_guard.committed = true;
                return WorkerPollStatus::CmdVisionChunk;
            }
            if (hdr.prompt_total_len != 0u) {
                return WorkerPollStatus::Error;
            }
            reader.tighten_deadline(
                std::chrono::steady_clock::now() +
                std::chrono::milliseconds(ds41::vision_roce::kVisionLegacyPayloadDeadlineMs));
            worker_vis_roce_mode_ = false;
            worker_vis_roce_hdr_  = ds41::vision_roce::WireVisionRoceHeader{};
            worker_vis_positions_.resize(num_rows);
            worker_vis_embeds_bf16_.resize(static_cast<size_t>(num_rows) * static_cast<size_t>(ds41::kHiddenSize));
            if (!reader.read_exact(worker_vis_positions_.data(), static_cast<size_t>(num_rows) * sizeof(uint32_t)) ||
                !reader.read_exact(worker_vis_embeds_bf16_.data(), worker_vis_embeds_bf16_.size() * sizeof(uint16_t))) {
                return WorkerPollStatus::Error;
            }
            worker_vis_chunk_seq_ = vis_seq;
            vis_parse_guard.committed = true;
            return WorkerPollStatus::CmdVisionChunk;
        }
        if (hdr.op == CMD_VISION_ENCODE) {
            struct ParseVisEncAbortGuard {
                ClusterMesh* self = nullptr;
                bool committed = false;
                ~ParseVisEncAbortGuard() noexcept {
                    if (!committed && self) self->abort_after_vision_fault();
                }
            } vis_enc_guard{this, false};
            ds41::vision_tp::WireVisionEncodeHeader ehdr{};
            if (!reader.read_exact(&ehdr, sizeof(ehdr)) ||
                !ds41::vision_tp::validate_wire_vision_encode_header(ehdr) ||
                ehdr.encode_seq != hdr.count ||
                ehdr.flags != hdr.flags ||
                ehdr.patch_bytes != hdr.prompt_total_len) {
                return WorkerPollStatus::Error;
            }
            if ((ehdr.flags & ds41::vision_tp::kVisionEncodeFlagRoce) != 0u) {
                reader.tighten_deadline(
                    std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(ds41::vision_roce::kVisionStagedForwardDeadlineMs));
                ds41::vision_roce::WireVisionRoceHeader whdr{};
                const uint32_t num_patches = ehdr.n_vit_h * ehdr.n_vit_w;
                const size_t patch_row_bytes =
                    static_cast<size_t>(ds41::vision::kVisionPatchDim) * sizeof(uint16_t);
                if (!reader.read_exact(&whdr, sizeof(whdr)) ||
                    vision_roce_transport_state() != ds41::vision_roce::VisionTransportState::Ready ||
                    !ds41::vision_roce::validate_wire_roce_header(
                        whdr, num_patches, patch_row_bytes, vision_roce_chunk_cap_bytes())) {
                    return WorkerPollStatus::Error;
                }
                worker_vis_encode_hdr_      = ehdr;
                worker_vis_encode_roce_hdr_ = whdr;
                worker_vis_encode_patches_bf16_.clear();
                vis_enc_guard.committed = true;
                return WorkerPollStatus::CmdVisionEncode;
            }
            reader.tighten_deadline(
                std::chrono::steady_clock::now() +
                std::chrono::milliseconds(ds41::vision_roce::kVisionLegacyPayloadDeadlineMs));
            worker_vis_encode_hdr_      = ehdr;
            worker_vis_encode_roce_hdr_ = ds41::vision_roce::WireVisionRoceHeader{};
            worker_vis_encode_patches_bf16_.resize(static_cast<size_t>(ehdr.patch_bytes) / sizeof(uint16_t));
            if (!reader.read_exact(worker_vis_encode_patches_bf16_.data(), ehdr.patch_bytes)) {
                return WorkerPollStatus::Error;
            }
            vis_enc_guard.committed = true;
            return WorkerPollStatus::CmdVisionEncode;
        }
        if (hdr.op == CMD_VISION_ENCODE_DP) {
            struct ParseVisDpAbortGuard {
                ClusterMesh* self = nullptr;
                bool committed = false;
                ~ParseVisDpAbortGuard() noexcept {
                    if (!committed && self) self->abort_after_vision_fault();
                }
            } vis_dp_guard{this, false};
            if (hdr.flags != static_cast<uint32_t>(world_size_) || hdr.prompt_total_len != 0u ||
                !ds41::vision_dp::valid_batch_size(hdr.count)) {
                return WorkerPollStatus::Error;
            }
            worker_vis_dp_batch_.resize(hdr.count);
            if (!reader.read_exact(worker_vis_dp_batch_.data(), worker_vis_dp_batch_.size() * sizeof(worker_vis_dp_batch_[0])) ||
                !ds41::vision_dp::validate_batch(worker_vis_dp_batch_.data(), worker_vis_dp_batch_.size()) ||
                !ds41::vision_dp::read_own_patches(
                    static_cast<uint32_t>(rank_), static_cast<uint32_t>(world_size_), worker_vis_dp_batch_,
                    worker_vis_encode_patches_bf16_,
                    [&](void* data, size_t bytes) { return reader.read_exact(data, bytes); })) {
                return WorkerPollStatus::Error;
            }
            vis_dp_guard.committed = true;
            return WorkerPollStatus::CmdVisionEncodeDp;
        }
        if (hdr.op == CMD_VISION_QUANTUM) {
            struct VisQuantumGuard {
                ClusterMesh* self = nullptr;
                bool committed = false;
                ~VisQuantumGuard() noexcept {
                    if (!committed && self) self->abort_after_vision_fault();
                }
            } vis_q_guard{this, false};
            if (!ds41::tp::tp_feature_policy(world_size_).vision_rank1_owner ||
                rank_ != static_cast<int>(ds41::vision_rank1::kOwnerRank)) {
                return WorkerPollStatus::Error;
            }
            if (!reader.read_exact(&worker_vis_quantum_cmd_, sizeof(worker_vis_quantum_cmd_)) ||
                !ds41::vision_rank1::validate_cmd(worker_vis_quantum_cmd_) ||
                hdr.count != worker_vis_quantum_cmd_.seq ||
                hdr.flags != worker_vis_quantum_cmd_.op ||
                hdr.prompt_total_len != worker_vis_quantum_cmd_.patch_bytes) {
                return WorkerPollStatus::Error;
            }
            if (worker_vis_quantum_cmd_.patch_bytes > 0u) {
                worker_vis_encode_patches_bf16_.resize(
                    static_cast<size_t>(worker_vis_quantum_cmd_.patch_bytes) / sizeof(uint16_t));
                if (!reader.read_exact(
                        worker_vis_encode_patches_bf16_.data(),
                        static_cast<size_t>(worker_vis_quantum_cmd_.patch_bytes))) {
                    return WorkerPollStatus::Error;
                }
            } else {
                worker_vis_encode_patches_bf16_.clear();
            }
            vis_q_guard.committed = true;
            return WorkerPollStatus::CmdVisionQuantum;
        }
        if (hdr.op == CMD_WIDE_FORWARD) {
            if (wide_verify_limits_.wide_cap <= 0 || worker_wide_tx_pending_ ||
                hdr.count == 0u || hdr.count > static_cast<uint32_t>(wide_verify_limits_.wide_cap) ||
                hdr.prompt_total_len != 0u) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            const size_t total_bytes = ds41::wide_verify::wide_forward_wire_bytes(static_cast<size_t>(hdr.count));
            worker_wide_pkt_.resize(total_bytes);
            std::memcpy(worker_wide_pkt_.data(), &hdr, sizeof(StepCmdHeader));
            if (!reader.read_exact(worker_wide_pkt_.data() + sizeof(StepCmdHeader),
                                   total_bytes - sizeof(StepCmdHeader))) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            std::string werr;
            if (!ds41::wide_verify::decode_wide_forward(
                    worker_wide_pkt_.data(), worker_wide_pkt_.size(), wide_verify_limits_,
                    worker_wide_fwd_hdr_, worker_wide_plan_,
                    worker_wide_last_seq_, /*require_exact_seq=*/false, /*reject_stale_seq=*/true, &werr)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%d CMD_WIDE_FORWARD decode rejected: %s\n",
                             rank_, werr.c_str());
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            worker_wide_last_seq_   = worker_wide_fwd_hdr_.seq;
            worker_wide_tx_pending_ = true;
            return WorkerPollStatus::CmdWideForward;
        }
        if (hdr.op == CMD_WIDE_FINISH) {
            if (wide_verify_limits_.wide_cap <= 0 || !worker_wide_tx_pending_ ||
                hdr.count == 0u || hdr.count > static_cast<uint32_t>(wide_verify_limits_.max_runs) ||
                hdr.prompt_total_len != 0u) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            const size_t total_bytes = ds41::wide_verify::wide_finish_wire_bytes(static_cast<size_t>(hdr.count));
            worker_wide_pkt_.resize(total_bytes);
            std::memcpy(worker_wide_pkt_.data(), &hdr, sizeof(StepCmdHeader));
            if (!reader.read_exact(worker_wide_pkt_.data() + sizeof(StepCmdHeader),
                                   total_bytes - sizeof(StepCmdHeader))) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            std::string werr;
            if (!ds41::wide_verify::decode_wide_finish(
                    worker_wide_pkt_.data(), worker_wide_pkt_.size(),
                    worker_wide_fin_hdr_, worker_wide_fin_items_,
                    &worker_wide_plan_, worker_wide_last_seq_, /*require_exact_seq=*/true, &werr)) {
                std::fprintf(stderr, "[ds41_engine] worker rank=%d CMD_WIDE_FINISH decode rejected: %s\n",
                             rank_, werr.c_str());
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            worker_wide_tx_pending_ = false;
            return WorkerPollStatus::CmdWideFinish;
        }
        if (hdr.op == CMD_GRAMMAR_MASK) {
            if (hdr.count == 0u || hdr.count > static_cast<uint32_t>(ds41::grammar::kMaxMaskedRows) ||
                (hdr.flags != 0u && hdr.flags != ds41::grammar::vocab_words(ds41::kVocabSize)) || hdr.prompt_total_len != 0u) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            reader.tighten_deadline(
                std::chrono::steady_clock::now() +
                std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs));
            worker_masked_rows_.resize(hdr.count);
            worker_masks_.resize(static_cast<size_t>(hdr.count) * hdr.flags);
            if (!reader.read_exact(worker_masked_rows_.data(), worker_masked_rows_.size() * sizeof(worker_masked_rows_[0])) ||
                (!worker_masks_.empty() && !reader.read_exact(worker_masks_.data(), worker_masks_.size() * sizeof(worker_masks_[0])))) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            return WorkerPollStatus::CmdGrammarMask;
        }
        poisoned_ = true;
        return WorkerPollStatus::Error;
    }

    // Worker poll on Rail-0 RDMA Control Channel + buffered Rank-0 TCP control socket
    // (`timeout_ms = 50` so graceful shutdown never hangs, 0% CPU when idle!).
    WorkerPollStatus worker_poll_cmd(
        int timeout_ms,
        int32_t& out_slot_id,
        int32_t& out_spec_k,
        std::vector<int32_t>& out_slots,
        std::vector<int32_t>& out_tokens,
        std::vector<int32_t>& out_positions,
        std::vector<ds41::SampleParams>& out_sample_params,
        std::vector<WireTruncateItem>& out_trunc_items,
        bool& out_has_sp,
        uint32_t& out_fwd_flags,
        uint32_t& out_prompt_total_len,
        std::vector<ds41::runtime::Ds41Tp4Runtime::BlockVerifySlotReq>* out_bv_reqs = nullptr,
        uint64_t* out_proposal_scales_u64 = nullptr,
        WireForkCmd* out_fork_cmd = nullptr,
        std::vector<int32_t>* out_snap_slots = nullptr,
        std::vector<int32_t>* out_snap_ks = nullptr,
        WireEngramLookaheadHdr* out_la_hdr = nullptr,
        std::vector<int32_t>* out_la_tokens = nullptr,
        ds41::ot_fork::SparseForkSupport* out_sparse_fork = nullptr,
        bool* out_has_sparse_fork = nullptr,
        std::vector<ds41::propcal_p19c::DevicePropCalTable5x4>* out_p19c_tables = nullptr,
        std::vector<ds41::propcal_p19c::DeviceSlotSuffixTable>* out_p19c_suffix_tbls = nullptr,
        std::vector<float>* out_p25b_oco_inv_tau = nullptr,
        std::vector<ds41::p25b::DeviceSamSoftPriorTable>* out_p25b_sp_tbls = nullptr,
        std::vector<int32_t>* out_p25b_hfd_masked_slots = nullptr,
        bool* out_has_inline_trunc = nullptr,
        bool* out_has_inline_trunc_fork = nullptr,
        WireForkCmd* out_inline_trunc_fork_cmd = nullptr,
        int32_t* out_draft_k = nullptr,
        int recv_deadline_ms = 0
    ) {
        out_fwd_flags = 0u;
        out_prompt_total_len = 0u;
        out_trunc_items.clear();
        if (out_snap_slots) out_snap_slots->clear();
        if (out_snap_ks) out_snap_ks->clear();
        if (out_la_hdr) *out_la_hdr = WireEngramLookaheadHdr{};
        if (out_la_tokens) out_la_tokens->clear();
        if (out_has_sparse_fork) *out_has_sparse_fork = false;
        if (out_has_inline_trunc) *out_has_inline_trunc = false;
        if (out_has_inline_trunc_fork) *out_has_inline_trunc_fork = false;
        if (out_inline_trunc_fork_cmd) *out_inline_trunc_fork_cmd = WireForkCmd{};
        if (rank_ == 0 || !connected_) return WorkerPollStatus::Error;
        if (worker_shutdown_) return WorkerPollStatus::CmdShutdown;
        if (rank0_ctrl_fd_ < 0) return WorkerPollStatus::Error;

        const ds41::ctrl::RdmaCtrlState rdma_state = rdma_ctrl_state();
        if (rdma_state == ds41::ctrl::RdmaCtrlState::NegotiatedButFailed) {
            abort_after_rdma_ctrl_fault("while waiting for a command");
            return WorkerPollStatus::Error;
        }
        const bool use_rdma = rdma_state == ds41::ctrl::RdmaCtrlState::ActiveHealthy;
        bool sparknet_rdma_ctrl = false;
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        sparknet_rdma_ctrl = use_rdma && sparknet_.active();
#endif
        ds41::comm::DualRailRoceLink* r0_link = (use_rdma && !sparknet_rdma_ctrl) ? peer_links_[0].get() : nullptr;
        auto poll_rdma_ctrl = [&](const uint8_t** pkt_out, size_t* len_out) -> int {
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
            if (sparknet_rdma_ctrl) {
                return sparknet_.try_poll_ctrl_recv(rdma_ctrl_sync_.rdma_rx_seq, pkt_out, len_out);
            }
#endif
            return r0_link ? r0_link->try_poll_ctrl_recv(rdma_ctrl_sync_.rdma_rx_seq, pkt_out, len_out) : 0;
        };

        // Counts one RDMA message as read and answers a TCP sync that waited for it.
        auto rdma_msg_consumed = [&]() -> bool {
            bool send_ack = false;
            rdma_ctrl_sync_.on_rdma_consumed(&send_ack);
            if (send_ack) {
                const uint32_t ack = ds41::ctrl::kCtrlSyncAckMagic;
                const bool bounded = kv_vmm_enabled_ || (tcp_sync_deadline_.time_since_epoch().count() != 0);
                const auto ack_dl = (tcp_sync_deadline_.time_since_epoch().count() != 0)
                    ? tcp_sync_deadline_
                    : (std::chrono::steady_clock::now() +
                       std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs));
                tcp_sync_deadline_ = {};
                const bool sent_ack = bounded
                    ? send_all_deadline(rank0_ctrl_fd_, &ack, sizeof(ack), ack_dl)
                    : send_all(rank0_ctrl_fd_, &ack, sizeof(ack));
                if (!sent_ack) {
                    poison_and_abort_ctrl();
                    return false;
                }
            }
            return true;
        };

        const bool has_abs_deadline = (recv_deadline_ms > 0);
        const auto abs_deadline = has_abs_deadline
            ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(recv_deadline_ms))
            : std::chrono::steady_clock::time_point::max();

        bool draft_part_need_more = false;
        auto dispatch_cmd = [&](const StepCmdHeader& hdr, auto& reader, bool is_rdma) -> WorkerPollStatus {
            draft_part_need_more = false;
            if (hdr.op == CMD_DRAFT_PART_V2) {
                const auto pst = draft_part_rx_.accept_part(
                    hdr.count, hdr.flags, hdr.prompt_total_len, max_active_ctrl_b_,
                    static_cast<uint32_t>(ds41::runtime::kMaxSpecK), kDraftDepthMask,
                    reader, /*require_exact_end=*/is_rdma);
                if (pst == ds41::ctrl::DraftPartV2Reassembler::Status::Error) {
                    poison_and_abort_ctrl();
                    return WorkerPollStatus::Error;
                }
                if (pst == ds41::ctrl::DraftPartV2Reassembler::Status::NeedSecondPart) {
                    const auto part_dl = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs);
                    draft_part_rx_.set_deadline(
                        (has_abs_deadline && abs_deadline < part_dl) ? abs_deadline : part_dl);
                    draft_part_need_more = true;
                    return WorkerPollStatus::Timeout;
                }
                StepCmdHeader full_hdr{
                    kCtrlMagic, CMD_DRAFT_DSPARK,
                    draft_part_rx_.completed_count(), draft_part_rx_.completed_flags(), 0u};
                ds41::ctrl::SliceByteReader body_reader(
                    draft_part_rx_.completed_body().data(), draft_part_rx_.completed_body().size());
                const WorkerPollStatus st = parse_ctrl_cmd_body(
                    full_hdr, body_reader, out_slot_id, out_spec_k, out_slots, out_tokens, out_positions,
                    out_sample_params, out_trunc_items, out_has_sp, out_fwd_flags, out_prompt_total_len,
                    out_bv_reqs, out_proposal_scales_u64, out_fork_cmd, out_snap_slots, out_snap_ks,
                    out_la_hdr, out_la_tokens, out_sparse_fork, out_has_sparse_fork,
                    out_p19c_tables, out_p19c_suffix_tbls,
                    out_p25b_oco_inv_tau, out_p25b_sp_tbls, out_p25b_hfd_masked_slots,
                    out_has_inline_trunc, out_has_inline_trunc_fork, out_inline_trunc_fork_cmd, out_draft_k);
                if (st != WorkerPollStatus::CmdDraftDspark || !body_reader.exhausted()) {
                    poison_and_abort_ctrl();
                    return WorkerPollStatus::Error;
                }
                return st;
            }
            if (draft_part_rx_.reject_intervening()) {
                poison_and_abort_ctrl();
                return WorkerPollStatus::Error;
            }
            const WorkerPollStatus st = parse_ctrl_cmd_body(
                hdr, reader, out_slot_id, out_spec_k, out_slots, out_tokens, out_positions,
                out_sample_params, out_trunc_items, out_has_sp, out_fwd_flags, out_prompt_total_len,
                out_bv_reqs, out_proposal_scales_u64, out_fork_cmd, out_snap_slots, out_snap_ks,
                out_la_hdr, out_la_tokens, out_sparse_fork, out_has_sparse_fork,
                out_p19c_tables, out_p19c_suffix_tbls,
                out_p25b_oco_inv_tau, out_p25b_sp_tbls, out_p25b_hfd_masked_slots,
                out_has_inline_trunc, out_has_inline_trunc_fork, out_inline_trunc_fork_cmd, out_draft_k);
            if (is_rdma && st != WorkerPollStatus::Error && !reader.exhausted()) {
                poisoned_ = true;
                return WorkerPollStatus::Error;
            }
            return st;
        };

        auto consume_rdma_pkt = [&](const uint8_t* pkt, size_t pkt_len) -> WorkerPollStatus {
            ctrl_spin_active_ = true;
            last_cmd_tcp_ = false;
            if (roce_prefill_ctrl_ && ds41::prefill_ctrl::is_burst_frame(pkt, pkt_len)) {
                StepCmdHeader cmd{}; // the first frame begins with it
                if (pkt_len >= sizeof(ds41::prefill_ctrl::BurstFrameHdr) + sizeof(cmd)) {
                    std::memcpy(&cmd, pkt + sizeof(ds41::prefill_ctrl::BurstFrameHdr), sizeof(cmd));
                }
                const auto burst_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(burst_limit_ms(cmd));
                if (!ds41::prefill_ctrl::recv_burst(
                        rx_burst_, rdma_ctrl_sync_.rdma_rx_seq, pkt, pkt_len, rdma_ctrl_max_payload(),
                        poll_rdma_ctrl, rdma_msg_consumed,
                        [&]() { return std::chrono::steady_clock::now() >= burst_dl; })) {
                    std::fprintf(stderr, "[ds41_engine] worker rank=%d FATAL: broken RDMA control burst at message %u\n",
                                 rank_, rdma_ctrl_sync_.rdma_rx_seq);
                    poison_and_abort_ctrl();
                    return WorkerPollStatus::Error;
                }
                pkt = rx_burst_.data();
                pkt_len = rx_burst_.size();
            } else if (!rdma_msg_consumed()) {
                return WorkerPollStatus::Error;
            }
            ds41::ctrl::SliceByteReader reader(pkt, pkt_len);
            StepCmdHeader hdr{};
            if (!reader.read_exact(&hdr, sizeof(hdr)) || hdr.magic != kCtrlMagic) {
                poison_and_abort_ctrl();
                return WorkerPollStatus::Error;
            }
            return dispatch_cmd(hdr, reader, /*is_rdma=*/true);
        };

        bool zero_timeout_probed = false;
        for (;;) {
            const auto loop_now = std::chrono::steady_clock::now();
            if (draft_part_rx_.timed_out(loop_now)) {
                poison_and_abort_ctrl();
                return WorkerPollStatus::Error;
            }
            if (has_abs_deadline && loop_now >= abs_deadline) {
                if (draft_part_rx_.has_pending()) {
                    draft_part_rx_.reset();
                    poison_and_abort_ctrl();
                    return WorkerPollStatus::Error;
                }
                ctrl_spin_active_ = false;
                return WorkerPollStatus::Timeout;
            }
            // 1. Always check RDMA control channel first (zero-syscall userspace CQ poll!)
            if (use_rdma) {
                const uint8_t* pkt = nullptr;
                size_t pkt_len = 0u;
                const int rrc = poll_rdma_ctrl(&pkt, &pkt_len);
                if (rrc > 0) {
                    const WorkerPollStatus st = consume_rdma_pkt(pkt, pkt_len);
                    if (draft_part_need_more) continue;
                    return st;
                }
                if (rrc < 0) {
                    abort_after_rdma_ctrl_fault("while reading a command");
                    return WorkerPollStatus::Error;
                }
            }

            // 2. If not blocked on a TCP-sync RDMA barrier and TCP buffer already has bytes, parse immediately!
            // Under DS41_KV_VMM=1, enforce worker_cmd_deadline_ centrally across TCP frames so no VMM
            // transaction can hang unboundedly. Under DS41_KV_VMM=0, keep stock unbounded read_exact
            // parity for large payloads (e.g. 160 MiB vision frames).
            if (rdma_ctrl_sync_.can_read_tcp() && ctrl_rx_buf_.has_buffered()) {
                ctrl_spin_active_ = true;
                const auto vmm_dl = kv_vmm_enabled_
                    ? (std::chrono::steady_clock::now() +
                       std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs))
                    : std::chrono::steady_clock::time_point::max();
                worker_cmd_deadline_ = (has_abs_deadline && abs_deadline < vmm_dl) ? abs_deadline : vmm_dl;
                ds41::ctrl::TcpBufferedByteReader reader = kv_vmm_enabled_
                    ? ds41::ctrl::TcpBufferedByteReader(ctrl_rx_buf_, rank0_ctrl_fd_, worker_cmd_deadline_)
                    : ds41::ctrl::make_framed_tcp_reader(
                          ctrl_rx_buf_, rank0_ctrl_fd_, has_abs_deadline, abs_deadline,
                          ds41::vision_roce::kHeaderDeadlineMs,
                          sizeof(StepCmdHeader));
                StepCmdHeader hdr{};
                if (!reader.read_exact(&hdr, sizeof(hdr))) {
                    if (reader.timed_out() || kv_vmm_enabled_ || draft_part_rx_.has_pending()) {
                        draft_part_rx_.reset();
                        poison_and_abort_ctrl();
                        return WorkerPollStatus::Error;
                    }
                    worker_shutdown_ = true;
                    return WorkerPollStatus::CmdShutdown;
                }
                if (hdr.magic != kCtrlMagic) {
                    poison_and_abort_ctrl();
                    return WorkerPollStatus::Error;
                }
                // Once the 20-byte header is intact, select a bounded opcode-specific body deadline
                // (60s for legacy TCP vision payloads even when VMM is enabled, 30s for RoCE vision
                // metadata and the forward of a picture chunk, 15s for all other control commands) tightened against any genuinely
                // earlier active transaction deadline (`has_abs_deadline`). A DS41_VISION_DP worker
                // gets the full fanout budget: rank 0 sends the patches to one worker after another.
                const int64_t body_timeout_ms =
                    (hdr.op == CMD_VISION_ENCODE_DP || hdr.op == CMD_VISION_QUANTUM)
                        ? static_cast<int64_t>(ds41::vision_roce::kVisionLegacyStagedForwardDeadlineMs) :
                    ((hdr.op == CMD_VISION_CHUNK && hdr.prompt_total_len == 0u) ||
                     (hdr.op == CMD_VISION_ENCODE && hdr.flags == ds41::vision_tp::kVisionEncodeFlagNone))
                        ? static_cast<int64_t>(ds41::vision_roce::kVisionLegacyPayloadDeadlineMs)
                    : ((hdr.op == CMD_VISION_CHUNK && hdr.prompt_total_len == ds41::vision_roce::kVisionRoceWireMagic) ||
                       (hdr.op == CMD_VISION_ENCODE && (hdr.flags & ds41::vision_tp::kVisionEncodeFlagRoce) != 0u) ||
                       (hdr.op == CMD_FORWARD && (hdr.flags & kFwdFlagHasVisionChunk) != 0u))
                        ? static_cast<int64_t>(ds41::vision_roce::kVisionStagedForwardDeadlineMs)
                        : ds41::kv_vmm::kDefaultTxTimeoutMs;
                const auto cmd_body_dl =
                    std::chrono::steady_clock::now() + std::chrono::milliseconds(body_timeout_ms);
                const auto eff_body_dl = (has_abs_deadline && abs_deadline < cmd_body_dl)
                    ? abs_deadline : cmd_body_dl;
                reader.set_deadline(eff_body_dl);
                if (hdr.op == CMD_CTRL_TCP_SYNC) {
                    bool send_ack = false;
                    const bool ready_now = rdma_ctrl_sync_.on_tcp_sync_marker(hdr.count, (hdr.flags & 1u) != 0u, &send_ack);
                    const auto default_sync_dl =
                        std::chrono::steady_clock::now() + std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs);
                    const auto sync_dl = (worker_cmd_deadline_ < default_sync_dl)
                        ? worker_cmd_deadline_
                        : default_sync_dl;
                    if (!ready_now) {
                        tcp_sync_deadline_ = sync_dl;
                    }
                    if (send_ack) {
                        const uint32_t ack = ds41::ctrl::kCtrlSyncAckMagic;
                        const bool sent_ack = send_all_deadline(rank0_ctrl_fd_, &ack, sizeof(ack), sync_dl);
                        if (!sent_ack) {
                            poison_and_abort_ctrl();
                            return WorkerPollStatus::Error;
                        }
                    }
                    continue;
                }
                last_cmd_tcp_ = true;
                const WorkerPollStatus st = dispatch_cmd(hdr, reader, /*is_rdma=*/false);
                if (draft_part_need_more) continue;
                return st;
            }

            // 3. Active spin phase (userspace RDMA CQ poll + periodic non-blocking TCP fill)
            bool woke = false;
            if (ctrl_spin_enabled_ && ctrl_spin_active_ && ctrl_spin_us_ > 0) {
                const auto spin_deadline =
                    std::chrono::steady_clock::now() + std::chrono::microseconds(ctrl_spin_us_);
                const bool wfet_on = ds41::arm64_wfet::enabled(ds41::arm64_wfet::kBitCtrl);
                const uint64_t wfet_ticks = wfet_on ? ds41::arm64_wfet::wfet_ticks() : 0ull;
                const uint64_t wfet_spin_ticks = wfet_on ? ds41::arm64_wfet::spin_ticks() : 0ull;
                const uint64_t spin_start_ticks = wfet_on ? ds41::arm64_wfet::read_cntvct() : 0ull;
                const uint64_t spin_budget_ticks = wfet_on
                    ? ds41::arm64_wfet::ns_to_ticks(static_cast<uint64_t>(ctrl_spin_us_) * 1000ull)
                    : 0ull;
                bool wfet_napping = false;
                uint32_t iters = 0u;
                for (;;) {
                    if (use_rdma) {
                        const uint8_t* pkt = nullptr;
                        size_t pkt_len = 0u;
                        const int rrc = poll_rdma_ctrl(&pkt, &pkt_len);
                        if (rrc > 0) {
                            const WorkerPollStatus st = consume_rdma_pkt(pkt, pkt_len);
                            if (draft_part_need_more) {
                                woke = true;
                                break;
                            }
                            return st;
                        }
                        if (rrc < 0) {
                            abort_after_rdma_ctrl_fault("while reading a command");
                            return WorkerPollStatus::Error;
                        }
                    }
                    if (rdma_ctrl_sync_.can_read_tcp() &&
                        (!use_rdma || wfet_napping || (iters & 31u) == 0u)) {
                        const int tr = ctrl_rx_buf_.try_fill_nonblocking(rank0_ctrl_fd_);
                        if (tr > 0) {
                            woke = true;
                            break;
                        }
                        if (tr < 0) {
                            if (kv_vmm_enabled_ || draft_part_rx_.has_pending()) {
                                draft_part_rx_.reset();
                                poison_and_abort_ctrl();
                                return WorkerPollStatus::Error;
                            }
                            worker_shutdown_ = true;
                            return WorkerPollStatus::CmdShutdown;
                        }
                    }
                    if (wfet_on) {
                        const uint64_t now_ticks = ds41::arm64_wfet::read_cntvct();
                        const uint64_t elapsed_ticks = now_ticks - spin_start_ticks;
                        if (elapsed_ticks >= spin_budget_ticks) {
                            break;
                        }
                        if (wfet_napping || elapsed_ticks >= wfet_spin_ticks) {
                            wfet_napping = true;
                            const uint64_t rem_ticks = spin_budget_ticks - elapsed_ticks;
                            const uint64_t step_ticks = (rem_ticks < wfet_ticks) ? rem_ticks : wfet_ticks;
                            ds41::arm64_wfet::nap_until_ticks(now_ticks + step_ticks);
                            continue;
                        }
                    }
                    cpu_pause_hint();
                    if ((++iters & 31u) == 0u && std::chrono::steady_clock::now() >= spin_deadline) {
                        break;
                    }
                }
            }
            if (woke) continue;

            // Enforce bounded absolute timeout on any pending RDMA sequence barrier!
            if (!rdma_ctrl_sync_.can_read_tcp() &&
                tcp_sync_deadline_.time_since_epoch().count() != 0 &&
                std::chrono::steady_clock::now() >= tcp_sync_deadline_) {
                poison_and_abort_ctrl();
                return WorkerPollStatus::Error;
            }

            // 4. Idle sleep phase: race-free ibv_req_notify_cq + re-poll + poll(comp_fd, tcp_fd)
            // Always monitor rank0_ctrl_fd_ for disconnect/error (POLLRDHUP/POLLHUP/POLLERR) even
            // while draining an RDMA sequence barrier so poison_and_abort_ctrl() wakes us immediately!
            struct pollfd pfds[2]{};
            int nfds = 0;
            int tcp_idx = -1;
            int rdma_idx = -1;
            const bool can_read_tcp = rdma_ctrl_sync_.can_read_tcp();
            const bool monitor_tcp_disconnect =
                kv_vmm_enabled_ || draft_part_rx_.has_pending() ||
                (!can_read_tcp && tcp_sync_deadline_.time_since_epoch().count() != 0);
            if (rank0_ctrl_fd_ >= 0 && (can_read_tcp || monitor_tcp_disconnect)) {
                tcp_idx = nfds;
                pfds[nfds].fd = rank0_ctrl_fd_;
                if (monitor_tcp_disconnect) {
#ifdef POLLRDHUP
                    pfds[nfds].events = can_read_tcp ? (POLLIN | POLLRDHUP) : POLLRDHUP;
#else
                    pfds[nfds].events = can_read_tcp ? POLLIN : 0;
#endif
                } else {
                    pfds[nfds].events = POLLIN;
                }
                ++nfds;
            }
            if (r0_link) {
                (void)r0_link->arm_ctrl_recv_notify();
                // Standard IB race-free re-poll after arming CQ notification!
                const uint8_t* pkt = nullptr;
                size_t pkt_len = 0u;
                const int rrc = r0_link->try_poll_ctrl_recv(rdma_ctrl_sync_.rdma_rx_seq, &pkt, &pkt_len);
                if (rrc > 0) {
                    const WorkerPollStatus st = consume_rdma_pkt(pkt, pkt_len);
                    if (draft_part_need_more) continue;
                    return st;
                }
                if (rrc < 0) {
                    abort_after_rdma_ctrl_fault("while reading a command");
                    return WorkerPollStatus::Error;
                }
                const int cfd = r0_link->ctrl_comp_fd();
                if (cfd >= 0) {
                    rdma_idx = nfds;
                    pfds[nfds].fd = cfd;
                    pfds[nfds].events = POLLIN;
                    ++nfds;
                }
            }

            if (sparknet_rdma_ctrl) {
                auto idle_deadline =
                    (timeout_ms >= 0)
                        ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms))
                        : std::chrono::steady_clock::time_point::max();
                if (has_abs_deadline && abs_deadline < idle_deadline) {
                    idle_deadline = abs_deadline;
                }
                for (;;) {
                    const uint8_t* pkt = nullptr;
                    size_t pkt_len = 0u;
                    const int rrc = poll_rdma_ctrl(&pkt, &pkt_len);
                    if (rrc > 0) {
                        const WorkerPollStatus st = consume_rdma_pkt(pkt, pkt_len);
                        if (draft_part_need_more) break;
                        return st;
                    }
                    if (rrc < 0) {
                        abort_after_rdma_ctrl_fault("while reading a command");
                        return WorkerPollStatus::Error;
                    }
                    const bool has_idle_dl = (timeout_ms >= 0) || has_abs_deadline;
                    int pr = 0;
                    for (;;) {
                        const auto now = std::chrono::steady_clock::now();
                        if (!can_read_tcp && tcp_sync_deadline_.time_since_epoch().count() != 0 &&
                            now >= tcp_sync_deadline_) {
                            poison_and_abort_ctrl();
                            return WorkerPollStatus::Error;
                        }
                        if (draft_part_rx_.timed_out(now)) {
                            poison_and_abort_ctrl();
                            return WorkerPollStatus::Error;
                        }
                        int slice_ms = 1;
                        bool used_zero_probe = false;
                        if (has_idle_dl) {
                            if (now >= idle_deadline) {
                                if (!zero_timeout_probed && timeout_ms == 0) {
                                    used_zero_probe = true;
                                    slice_ms = 0;
                                } else {
                                    ctrl_spin_active_ = false;
                                    return WorkerPollStatus::Timeout;
                                }
                            } else {
                                const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(idle_deadline - now).count();
                                slice_ms = static_cast<int>(std::min<long long>(1LL, std::max<long long>(1LL, rem)));
                            }
                        }
                        pr = ::poll(pfds, static_cast<nfds_t>(nfds), slice_ms);
                        if (pr < 0 && errno == EINTR) continue;
                        if (used_zero_probe) zero_timeout_probed = true;
                        break;
                    }
                    if (pr < 0) return WorkerPollStatus::Error;
                    if (pr > 0) {
                        if (monitor_tcp_disconnect) {
#ifdef POLLRDHUP
                            const short tcp_err_mask = POLLERR | POLLNVAL | (!can_read_tcp ? (POLLHUP | POLLRDHUP) : 0);
#else
                            const short tcp_err_mask = POLLERR | POLLNVAL | (!can_read_tcp ? POLLHUP : 0);
#endif
                            if (tcp_idx >= 0 && (pfds[tcp_idx].revents & tcp_err_mask) != 0) {
                                poison_and_abort_ctrl();
                                return WorkerPollStatus::Error;
                            }
                        } else if (tcp_idx >= 0 && (pfds[tcp_idx].revents & (POLLERR | POLLNVAL)) != 0) {
                            return WorkerPollStatus::Error;
                        }
                        if (can_read_tcp && tcp_idx >= 0 && (pfds[tcp_idx].revents & (POLLIN | POLLHUP)) != 0) {
                            const int tr = ctrl_rx_buf_.try_fill_nonblocking(rank0_ctrl_fd_);
                            if (tr < 0) {
                                if (kv_vmm_enabled_ || draft_part_rx_.has_pending()) {
                                    draft_part_rx_.reset();
                                    poison_and_abort_ctrl();
                                    return WorkerPollStatus::Error;
                                }
                                worker_shutdown_ = true;
                                return WorkerPollStatus::CmdShutdown;
                            }
                            break;
                        }
                    }
                }
                continue;
            }

            const bool has_poll_deadline = (timeout_ms >= 0) || has_abs_deadline;
            auto poll_deadline = std::chrono::steady_clock::time_point::max();
            if (timeout_ms >= 0) {
                poll_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
            }
            if (has_abs_deadline && abs_deadline < poll_deadline) {
                poll_deadline = abs_deadline;
            }
            int pr = 0;
            const bool has_tcp_sync_dl = (!can_read_tcp && tcp_sync_deadline_.time_since_epoch().count() != 0);
            const bool has_draft_part_dl =
                draft_part_rx_.has_pending() && draft_part_rx_.deadline().time_since_epoch().count() != 0;
            for (;;) {
                const auto now = std::chrono::steady_clock::now();
                if (has_tcp_sync_dl && now >= tcp_sync_deadline_) {
                    poison_and_abort_ctrl();
                    return WorkerPollStatus::Error;
                }
                if (draft_part_rx_.timed_out(now)) {
                    poison_and_abort_ctrl();
                    return WorkerPollStatus::Error;
                }
                int poll_wait_ms = -1;
                bool used_zero_probe = false;
                if (has_poll_deadline || has_tcp_sync_dl || has_draft_part_dl) {
                    auto eff_dl = poll_deadline;
                    if (has_tcp_sync_dl && (!has_poll_deadline || tcp_sync_deadline_ < eff_dl)) {
                        eff_dl = tcp_sync_deadline_;
                    }
                    if (has_draft_part_dl && (eff_dl == std::chrono::steady_clock::time_point::max() ||
                                              draft_part_rx_.deadline() < eff_dl)) {
                        eff_dl = draft_part_rx_.deadline();
                    }
                    if (now >= eff_dl) {
                        if ((has_tcp_sync_dl && now >= tcp_sync_deadline_) || draft_part_rx_.timed_out(now)) {
                            poison_and_abort_ctrl();
                            return WorkerPollStatus::Error;
                        }
                        if (!zero_timeout_probed && timeout_ms == 0) {
                            used_zero_probe = true;
                            poll_wait_ms = 0;
                        } else {
                            pr = 0;
                            break;
                        }
                    } else {
                        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(eff_dl - now).count();
                        poll_wait_ms = static_cast<int>(std::max<long long>(1LL, std::min<long long>(rem, 60000LL)));
                    }
                }
                pr = ::poll(pfds, static_cast<nfds_t>(nfds), poll_wait_ms);
                if (pr < 0 && errno == EINTR) continue;
                if (used_zero_probe) zero_timeout_probed = true;
                break;
            }

            if (pr < 0) return WorkerPollStatus::Error;
            if (pr == 0) {
                ctrl_spin_active_ = false; // Batch idle: sleep in poll() with 0% CPU until next command!
                return WorkerPollStatus::Timeout;
            }
            if (rdma_idx >= 0 && (pfds[rdma_idx].revents & (POLLERR | POLLNVAL)) != 0) {
                return WorkerPollStatus::Error;
            }
            if (monitor_tcp_disconnect) {
#ifdef POLLRDHUP
                const short tcp_err_mask = POLLERR | POLLNVAL | (!can_read_tcp ? (POLLHUP | POLLRDHUP) : 0);
#else
                const short tcp_err_mask = POLLERR | POLLNVAL | (!can_read_tcp ? POLLHUP : 0);
#endif
                if (tcp_idx >= 0 && (pfds[tcp_idx].revents & tcp_err_mask) != 0) {
                    poison_and_abort_ctrl();
                    return WorkerPollStatus::Error;
                }
            } else if (tcp_idx >= 0 && (pfds[tcp_idx].revents & (POLLERR | POLLNVAL)) != 0) {
                return WorkerPollStatus::Error;
            }
            if (rdma_idx >= 0 && (pfds[rdma_idx].revents & POLLIN) != 0 && r0_link) {
                r0_link->ack_ctrl_recv_events();
            }
            if (can_read_tcp && tcp_idx >= 0 && (pfds[tcp_idx].revents & (POLLIN | POLLHUP)) != 0) {
                const int tr = ctrl_rx_buf_.try_fill_nonblocking(rank0_ctrl_fd_);
                if (tr < 0) {
                    if (kv_vmm_enabled_ || draft_part_rx_.has_pending()) {
                        draft_part_rx_.reset();
                        poison_and_abort_ctrl();
                        return WorkerPollStatus::Error;
                    }
                    worker_shutdown_ = true;
                    return WorkerPollStatus::CmdShutdown;
                }
            }
        }
    }

    bool shutdown_and_close(bool send_shutdown_cmd, bool preserve_gpu_bufs = false) {
        if (teardown_retained_gpu_buffers_) {
            connected_ = false;
            worker_shutdown_ = false;
            worker_clean_shutdown_ = false;
            tcp_barrier_needed_ = false;
            ring4_peers_wired_fabric_ = false;
            worker_evict_vmm_tx_id_ = 0u;
            worker_kv_vmm_last_tx_id_ = 0u;
            tcp_sync_deadline_ = {};
            return false;
        }
        if (send_shutdown_cmd && !preserve_gpu_bufs && connected_ && world_size_ > 1 && rank_ == 0) {
            const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
            bool ordered_ok = !poisoned_;
            if (ordered_ok && pending_trunc_.has_pending()) {
                ordered_ok = flush_pending_truncate(&dl);
            }
            if (ordered_ok) {
                StepCmdHeader hdr{kCtrlMagic, CMD_SHUTDOWN, 0u, 0u, 0u};
                ordered_ok = broadcast_ctrl_packet(&hdr, sizeof(hdr), /*force_tcp=*/true, &dl);
            }
            if (!ordered_ok) {
                poison_and_abort_ctrl();
            }
        }
        pending_trunc_.clear();
        draft_part_rx_.reset();
        draft_part_v2_tx_seq_ = 0ULL;
        for (int r = 0; r < ds41::kWorldSize; ++r) {
            if (worker_ctrl_fds_[static_cast<size_t>(r)] >= 0) {
                ::close(worker_ctrl_fds_[static_cast<size_t>(r)]);
                worker_ctrl_fds_[static_cast<size_t>(r)] = -1;
            }
        }
        if (rank0_ctrl_fd_ >= 0) {
            ::close(rank0_ctrl_fd_);
            rank0_ctrl_fd_ = -1;
        }
        rdma_ctrl_enabled_ = false;
        rdma_tx_seq_ = 0u;
        unacked_rdma_ctrl_ = 0u;
        rdma_ctrl_sync_.reset();
        ctrl_rx_buf_.reset();
        const bool transport_poisoned = poisoned_;
        const bool gpu_sync_lost = preserve_gpu_bufs || !drain_gpu_for_teardown();
        bool sync_lost = gpu_sync_lost;
        if (!sync_lost && !drain_ring_pending(/*force_sync_main_stream=*/true)) {
            sync_lost = true;
        }
        if (!sync_lost && !drain_pending_gpu_mr_reads()) {
            sync_lost = true;
        }
        ring_proxy_.stop();
        chain_relay_.reset();
        main_stream_ = nullptr; // Borrowed runtime stream: clear so repeated shutdown/~ClusterMesh() is idempotent.
        ring_pending_streams_[0] = nullptr;
        ring_pending_streams_[1] = nullptr;
        ring_pending_stream_count_ = 0u;
        ring_ops_pending_ = false;
        ar_pool_.stop();
        peer_tx_dev_.fill(nullptr);
        peer_rx_base_dev_.fill(nullptr);
        if (!release_l2_post_resources(sync_lost)) {
            sync_lost = true;
        }
        if (!sync_lost) {
            ar_gpu_read_pending_ = false;
            ar_gpu_read_unproven_ = false;
            ar_gpu_read_stream_ = nullptr;
            teardown_retained_gpu_buffers_ = false;
            // Destroy all RoCE QPs BEFORE deregistering MRs & releasing the ring slab (Verbs buffer lifetime rule)!
            for (auto& link : peer_links_) {
                if (link) {
                    link->disconnect();
                    link.reset();
                }
            }
            if (aux_peer_link_) {
                aux_peer_link_->disconnect();
                aux_peer_link_.reset();
            }
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
            sparknet_.shutdown();
#endif
            if (d2h_stream_) {
                (void)cudaStreamDestroy(d2h_stream_);
                d2h_stream_ = nullptr;
            }
            if (hop1_done_ev_) {
                (void)cudaEventDestroy(hop1_done_ev_);
                hop1_done_ev_ = nullptr;
            }
            if (chunk_rx_ev_) {
                (void)cudaEventDestroy(chunk_rx_ev_);
                chunk_rx_ev_ = nullptr;
            }
            if (d_rs_scratch_) {
                (void)cudaFree(d_rs_scratch_);
                d_rs_scratch_ = nullptr;
                d_rs_scratch_elems_ = 0u;
            }
            cdfp16_ws_.release();
            p16l_ws_.release();
            ring_alloc_.release();
            h_ar_buf_.free_buf();
            h_ar_pair_.free_buf();
            poisoned_ = false;
        } else {
            // Unprovable GPU completion (faulted CUDA context, active stream capture, or VMM quarantine):
            // retain mapped transport/GPU allocations until process/CUDA-context teardown.
            std::fprintf(stderr,
                "[ds41_engine] rank=%d FATAL teardown: %s; retaining mapped transport buffers until exit\n",
                rank_, (!gpu_sync_lost && transport_poisoned)
                    ? "cluster transport failed earlier (the GPU itself drained)"
                    : "GPU drain failed or quarantined");
            s_l2_post_ = nullptr;
            ev_l2_post_fork_ = nullptr;
            ev_l2_post_join_ = nullptr;
            d_l2_post_cursor_ = nullptr;
            l2_post_pending_ = false;
            d2h_stream_ = nullptr;
            hop1_done_ev_ = nullptr;
            chunk_rx_ev_ = nullptr;
            d_rs_scratch_ = nullptr;
            d_rs_scratch_elems_ = 0u;
            ar_gpu_read_pending_ = true;
            ar_gpu_read_unproven_ = true;
            ar_gpu_read_stream_ = nullptr;
            teardown_retained_gpu_buffers_ = true;
            for (auto& link : peer_links_) {
                if (link) {
                    (void)link.release();
                }
            }
            if (aux_peer_link_) {
                (void)aux_peer_link_.release();
            }
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
            sparknet_.abandon_mesh_on_gpu_fault();
#endif
            ring_alloc_.detach_without_release();
            h_ar_buf_.detach_without_free();
            h_ar_pair_.detach_without_free();
            poisoned_ = true;
        }
        connected_ = false;
        worker_shutdown_ = false;
        worker_clean_shutdown_ = false;
        tcp_barrier_needed_ = false;
        ring4_peers_wired_fabric_ = false;
        worker_evict_vmm_tx_id_ = 0u;
        worker_kv_vmm_last_tx_id_ = 0u;
        tcp_sync_deadline_ = {};
        return !sync_lost;
    }

    ds41::comm::DecodeRsagMinBytes decode_rsag_min_bytes() const noexcept { return decode_rsag_min_; }
    size_t tp3_ag_chunk_bytes() const noexcept { return tp3_ag_chunk_bytes_; }
    const ds41::comm::Ring4AgConfig& ring4_ag() const noexcept { return ring4_ag_; }

private:
    // DS41_RING4_AG_*: the native byte all-gather of the switchless four-rank ring. All off by default.
    void read_ring4_ag_env() {
        const char* min_bytes = std::getenv("DS41_RING4_AG_MIN_BYTES");
        const char* wave_kb   = std::getenv("DS41_RING4_AG_WAVE_KB");
        ring4_ag_ = ds41::comm::ring4_ag_config(true, min_bytes, wave_kb, std::getenv("DS41_RING4_AG_ARRIVAL_UNPACK"));
        const auto warn_ignored = [&](const char* name, const char* text, size_t value) {
            if (text && text[0] != '\0' && std::strcmp(text, "0") != 0 && value == 0u) {
                std::fprintf(stderr, "[ds41_engine] rank=%d WARNING: %s='%s' is not a positive number; ignored\n", rank_, name, text);
            }
        };
        warn_ignored("DS41_RING4_AG_MIN_BYTES", min_bytes, ring4_ag_.min_bytes);
        warn_ignored("DS41_RING4_AG_WAVE_KB", wave_kb, ring4_ag_.wave_bytes);
        if (ring4_ag_.min_bytes != 0u || ring4_ag_.wave_bytes != 0u || ring4_ag_.arrival_unpack) {
            std::fprintf(stderr,
                "[ds41_engine] rank=%d native ring4 all-gather: DS41_RING4_AG_MIN_BYTES=%zu DS41_RING4_AG_WAVE_KB=%zu "
                "DS41_RING4_AG_ARRIVAL_UNPACK=%d\n",
                rank_, ring4_ag_.min_bytes, ring4_ag_.wave_bytes / 1024u, ring4_ag_.arrival_unpack ? 1 : 0);
        }
    }

    bool connect_control_sockets(
        int rank,
        int world_size,
        const std::vector<PeerEndpoint>& peers,
        int base_port,
        int num_bound_layers,
        CtrlTransport transport
    ) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kStartupConnectSec);
        const uint32_t expected_magic = ctrl_handshake_magic(transport);
        const HandshakePacket local_hs{
            expected_magic,
            static_cast<uint32_t>(rank),
            static_cast<uint32_t>(world_size),
            static_cast<uint32_t>(num_bound_layers),
        };
        const auto same_settings = [&](const HandshakePacket& hs) {
            return hs.magic == local_hs.magic && hs.world_size == local_hs.world_size &&
                   hs.num_bound_layers == local_hs.num_bound_layers;
        };
        const auto log_mismatch = [&](int peer, const HandshakePacket& hs) {
            std::fprintf(stderr,
                "[ds41_engine] rank=%d handshake mismatch with rank %d (got magic=0x%08x rank=%u world=%u layers=%u, want magic=0x%08x rank=%d world=%d layers=%d)\n",
                rank, peer, hs.magic, hs.rank, hs.world_size, hs.num_bound_layers,
                expected_magic, peer, world_size, num_bound_layers);
            if (world_size == 3 && hs.magic != expected_magic) {
                std::fprintf(stderr, "[ds41_engine] rank=%d %s must be the same on every rank\n",
                             rank, ds41::comm::kTp3SwitchedEnv);
            }
        };

        if (rank == 0) {
            // Bind one listening socket per worker (base_port + 100 + peer_rank) BEFORE accepting
            // so workers can arrive in any order without failing or serializing on a single rank!
            std::array<int, ds41::kWorldSize> listen_fds{};
            listen_fds.fill(-1);
            auto close_listeners = [&]() {
                for (int r = 1; r < world_size; ++r) {
                    if (listen_fds[static_cast<size_t>(r)] >= 0) {
                        ::close(listen_fds[static_cast<size_t>(r)]);
                        listen_fds[static_cast<size_t>(r)] = -1;
                    }
                }
            };

            for (int r = 1; r < world_size; ++r) {
                int s = ::socket(AF_INET, SOCK_STREAM, 0);
                if (s < 0) { close_listeners(); return false; }
                int opt = 1;
                setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
                sockaddr_in addr{};
                addr.sin_family = AF_INET;
                if (peers.empty() || ::inet_pton(AF_INET, peers[0].ip.c_str(), &addr.sin_addr) != 1) {
                    ::close(s); close_listeners(); return false;
                }
                addr.sin_port = htons(static_cast<uint16_t>(base_port + 100 + r));
                if (::bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(s, 4) != 0) {
                    std::fprintf(stderr, "[ds41_engine] rank=0 bind/listen ctrl port %d failed: %s\n",
                                 base_port + 100 + r, std::strerror(errno));
                    ::close(s);
                    close_listeners();
                    return false;
                }
                listen_fds[static_cast<size_t>(r)] = s;
            }

            const auto judge = [&](int r, const HandshakePacket& hs) {
                if (hs.rank != static_cast<uint32_t>(r) || hs.world_size == 0u || hs.world_size > 64u) {
                    return Greeting::kStranger;
                }
                if (same_settings(hs)) return Greeting::kRank;
                log_mismatch(r, hs);
                return Greeting::kOtherSettings;
            };
            if (!accept_greetings<HandshakePacket>(world_size, listen_fds.data(), worker_ctrl_fds_.data(), deadline,
                                                   std::chrono::seconds(kStartupGreetingSec), judge)) {
                return false;
            }
            // Rank 0 answers once all have greeted.
            const auto reply_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kStartupGreetingSec);
            for (int r = 1; r < world_size; ++r) {
                if (!send_startup(rank, r, worker_ctrl_fds_[static_cast<size_t>(r)], &local_hs, sizeof(local_hs),
                                  reply_deadline, "greeting")) {
                    return false;
                }
            }
            return true;
        }

        // Worker rank > 0: connect to peers[0].ip : base_port + 100 + rank
        const int ctrl_port = base_port + 100 + rank;
        while (std::chrono::steady_clock::now() < deadline) {
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(ctrl_port));
            inet_pton(AF_INET, peers[0].ip.c_str(), &addr.sin_addr);
            const int s = connect_until(addr, deadline);
            if (s >= 0) {
                (void)set_tcp_nodelay(s);
#if defined(__linux__) && defined(SO_BUSY_POLL)
                if (ctrl_spin_enabled_ && ctrl_spin_us_ > 0) {
                    int bp_us = std::min(ctrl_spin_us_, 500);
                    (void)::setsockopt(s, SOL_SOCKET, SO_BUSY_POLL, &bp_us, sizeof(bp_us));
                }
#endif
                rank0_ctrl_fd_ = s;
                break;
            }
            usleep(100000);
        }
        if (rank0_ctrl_fd_ < 0) {
            std::fprintf(stderr, "[ds41_engine] rank=%d timed out connecting ctrl socket %s:%d\n",
                         rank, peers[0].ip.c_str(), ctrl_port);
            return false;
        }

        // The answer comes when the last rank has greeted. Rank 0 may have started later than this one.
        const auto reply_deadline = std::chrono::steady_clock::now() +
                                    std::chrono::seconds(kStartupConnectSec + kStartupGreetingSec);
        HandshakePacket r0_hs{};
        if (!send_startup(rank, 0, rank0_ctrl_fd_, &local_hs, sizeof(local_hs), reply_deadline, "greeting") ||
            !recv_startup(rank, 0, rank0_ctrl_fd_, &r0_hs, sizeof(r0_hs), reply_deadline, "greeting")) {
            return false;
        }
        if (r0_hs.rank != 0u || !same_settings(r0_hs)) {
            log_mismatch(0, r0_hs);
            return false;
        }
        return true;
    }

    bool control_ready_barrier() {
        constexpr const char* kWhat = "ready barrier";
        const uint32_t token = kCtrlMeshReadyMagic;
        const auto now = std::chrono::steady_clock::now();
        // Rank 0 has its own links by now, and the others may set up theirs one after another. A worker also has
        // to wait for those of rank 0.
        const auto limit = [](int links) {
            return std::chrono::seconds(kStartupLinksSec) +
                   std::chrono::milliseconds(ds41::comm::rdma_setup_timeout_ms()) * links;
        };
        if (rank_ == 0) {
            const auto deadline = now + limit(std::max(1, (world_size_ - 1) * (world_size_ - 2) / 2));
            for (int r = 1; r < world_size_; ++r) {
                uint32_t ack = 0;
                if (!recv_startup(rank_, r, worker_ctrl_fds_[static_cast<size_t>(r)], &ack, sizeof(ack), deadline, kWhat) ||
                    ack != kCtrlMeshReadyMagic) {
                    return false;
                }
            }
            for (int r = 1; r < world_size_; ++r) {
                if (!send_startup(rank_, r, worker_ctrl_fds_[static_cast<size_t>(r)], &token, sizeof(token), deadline, kWhat)) {
                    return false;
                }
            }
            return true;
        }
        // Rank 0 waits for all ranks and knows which one is missing, so it gives up first.
        const auto deadline = now + limit(world_size_ * (world_size_ - 1) / 2) + std::chrono::seconds(kStartupExchangeSec);
        uint32_t go = 0;
        return send_startup(rank_, 0, rank0_ctrl_fd_, &token, sizeof(token), deadline, kWhat) &&
               recv_startup(rank_, 0, rank0_ctrl_fd_, &go, sizeof(go), deadline, kWhat) &&
               go == kCtrlMeshReadyMagic;
    }

    // One step of a startup exchange with `peer`, with a time limit of its own.
    template <class T>
    bool startup_recv(int peer, T& msg, const char* what) const {
        const int fd = rank_ == 0 ? worker_ctrl_fds_[static_cast<size_t>(peer)] : rank0_ctrl_fd_;
        // As in the barrier: rank 0 gives up first.
        const int limit = rank_ == 0 ? kStartupExchangeSec : kStartupExchangeSec * 2;
        return recv_startup(rank_, peer, fd, &msg, sizeof(T),
                            std::chrono::steady_clock::now() + std::chrono::seconds(limit), what);
    }
    template <class T>
    bool startup_send(int peer, const T& msg, const char* what) const {
        const int fd = rank_ == 0 ? worker_ctrl_fds_[static_cast<size_t>(peer)] : rank0_ctrl_fd_;
        return send_startup(rank_, peer, fd, &msg, sizeof(T),
                            std::chrono::steady_clock::now() + std::chrono::seconds(kStartupExchangeSec), what);
    }

    void deregister_all_direct_slabs() noexcept {
        for (int p = 0; p < world_size_; ++p) {
            if (p != rank_ && peer_links_[static_cast<size_t>(p)]) {
                peer_links_[static_cast<size_t>(p)]->deregister_direct_slab();
            }
        }
        if (aux_peer_link_) {
            aux_peer_link_->deregister_direct_slab();
        }
    }

    // Register local ring slab on every peer link's PD and exchange per-peer
    // DirectSlabMrInfo across all ranks over TCP control sockets in strict lockstep.
    // Fails closed to `agreed_bound_out = false` (clean fallback) if ANY rank declines or fails.
    bool exchange_and_bind_direct_slabs(bool want_local_direct_mr, bool& agreed_bound_out) {
        agreed_bound_out = false;
        if (!ds41::comm::ring_world_supported(world_size_)) {
            return true;
        }
        struct SlabExchangeMsg {
            uint32_t magic = 0x534C4142u; // "SLAB"
            uint32_t ready = 0u;
            ds41::comm::DirectSlabMrInfo per_peer[4]{};
        };

        SlabExchangeMsg local_msg{};
        if (want_local_direct_mr && ring_alloc_.is_allocated() && ring_alloc_.slab_host_ptr() != nullptr) {
            bool reg_ok = true;
            for (int p = 0; p < world_size_; ++p) {
                if (p == rank_) continue;
                auto* link = peer_links_[static_cast<size_t>(p)].get();
                if (!link || !link->register_direct_slab(
                        ring_alloc_.slab_host_ptr(), ring_alloc_.slab_bytes(),
                        ring_alloc_.layout_checksum(), &local_msg.per_peer[p])) {
                    reg_ok = false;
                    break;
                }
            }
            if (reg_ok && world_size_ == 2 && aux_peer_link_) {
                if (!aux_peer_link_->register_direct_slab(
                        ring_alloc_.slab_host_ptr(), ring_alloc_.slab_bytes(),
                        ring_alloc_.layout_checksum(), &local_msg.per_peer[2])) {
                    aux_peer_link_->deregister_direct_slab();
                    local_msg.per_peer[2] = ds41::comm::DirectSlabMrInfo{};
                }
            }
            if (reg_ok) {
                local_msg.ready = 1u;
            } else {
                deregister_all_direct_slabs();
                local_msg = SlabExchangeMsg{};
            }
        }

        SlabExchangeMsg reply_msg{};
        if (rank_ == 0) {
            SlabExchangeMsg all_msgs[4]{};
            all_msgs[0] = local_msg;
            for (int r = 1; r < world_size_; ++r) {
                if (!startup_recv(r, all_msgs[r], "direct slab exchange")) {
                    deregister_all_direct_slabs();
                    return false;
                }
                if (all_msgs[r].magic != 0x534C4142u) {
                    deregister_all_direct_slabs();
                    return false;
                }
            }
            bool all_ok = true;
            uint64_t ref_bytes = 0u;
            uint64_t ref_cksum = 0u;
            for (int r = 0; r < world_size_; ++r) {
                if (all_msgs[r].ready == 0u) { all_ok = false; break; }
                const int sample_p = (r == 0) ? 1 : 0;
                const auto& m = all_msgs[r].per_peer[sample_p];
                if (m.slab_bytes == 0u || m.vaddr == 0u) { all_ok = false; break; }
                if (r == 0) {
                    ref_bytes = m.slab_bytes;
                    ref_cksum = m.layout_checksum;
                } else if (m.slab_bytes != ref_bytes || m.layout_checksum != ref_cksum) {
                    all_ok = false;
                    break;
                }
            }
            SlabExchangeMsg per_rank_reply[4]{};
            for (int r = 0; r < world_size_; ++r) {
                per_rank_reply[r].ready = all_ok ? 1u : 0u;
                if (all_ok) {
                    for (int p = 0; p < world_size_; ++p) {
                        if (p == r) continue;
                        // Rank r's link to peer p needs peer p's MR registered on peer p's link to rank r!
                        per_rank_reply[r].per_peer[p] = all_msgs[p].per_peer[r];
                    }
                    if (world_size_ == 2 &&
                        all_msgs[0].per_peer[2].vaddr != 0u && all_msgs[1].per_peer[2].vaddr != 0u) {
                        per_rank_reply[r].per_peer[2] = all_msgs[r ^ 1].per_peer[2];
                    }
                }
            }
            if (chain_relay_ && !chain_relay_->start(per_rank_reply[2].per_peer[1], per_rank_reply[1].per_peer[2])) {
                std::fprintf(stderr, "[ds41_engine] failed to start chain3 relay\n");
                return false;
            }
            reply_msg = per_rank_reply[0];
            for (int r = 1; r < world_size_; ++r) {
                if (!startup_send(r, per_rank_reply[r], "direct slab exchange")) {
                    deregister_all_direct_slabs();
                    return false;
                }
            }
        } else {
            if (!startup_send(0, local_msg, "direct slab exchange") ||
                !startup_recv(0, reply_msg, "direct slab exchange")) {
                deregister_all_direct_slabs();
                return false;
            }
            if (reply_msg.magic != 0x534C4142u) {
                deregister_all_direct_slabs();
                return false;
            }
        }

        uint32_t local_bind_ok = 0u;
        if (reply_msg.ready != 0u) {
            bool bind_ok = true;
            for (int p = 0; p < world_size_; ++p) {
                if (p == rank_) continue;
                auto* link = peer_links_[static_cast<size_t>(p)].get();
                if (!link || !link->bind_remote_direct_slab(reply_msg.per_peer[p])) {
                    bind_ok = false;
                    break;
                }
            }
            if (bind_ok && world_size_ == 2 && aux_peer_link_) {
                if (reply_msg.per_peer[2].vaddr != 0u) {
                    if (!aux_peer_link_->bind_remote_direct_slab(reply_msg.per_peer[2])) {
                        aux_peer_link_->deregister_direct_slab();
                    }
                } else {
                    aux_peer_link_->deregister_direct_slab();
                }
            }
            local_bind_ok = bind_ok ? 1u : 0u;
        }

        // Final 4-byte agreement so all ranks agree identically if any bind failed!
        uint32_t cluster_bind_ok = local_bind_ok;
        if (rank_ == 0) {
            for (int r = 1; r < world_size_; ++r) {
                uint32_t w_ok = 0u;
                if (!startup_recv(r, w_ok, "direct slab exchange")) {
                    deregister_all_direct_slabs();
                    return false;
                }
                cluster_bind_ok &= (w_ok != 0u) ? 1u : 0u;
            }
            for (int r = 1; r < world_size_; ++r) {
                if (!startup_send(r, cluster_bind_ok, "direct slab exchange")) {
                    deregister_all_direct_slabs();
                    return false;
                }
            }
        } else {
            if (!startup_send(0, local_bind_ok, "direct slab exchange") ||
                !startup_recv(0, cluster_bind_ok, "direct slab exchange")) {
                deregister_all_direct_slabs();
                return false;
            }
        }

        if (cluster_bind_ok != 0u) {
            agreed_bound_out = true;
        } else {
            deregister_all_direct_slabs();
            agreed_bound_out = false;
        }
        return true;
    }

    bool exchange_and_agree_wire_thresholds() {
        struct WireThresholds {
            uint64_t rsbal_min_bytes;
            uint64_t roce_chunk_bytes;
            uint64_t pairwise_min_bytes;
            uint64_t ring_prefill_ag_enabled;
            uint64_t cdfp16_rs_min_elems;
        };
        static_assert(sizeof(WireThresholds) == 40, "WireThresholds must be 40 bytes");
        WireThresholds local_t{
            static_cast<uint64_t>(ring_rsbal_min_bytes_),
            static_cast<uint64_t>(roce_chunk_bytes_),
            static_cast<uint64_t>(ring_pairwise_min_bytes_),
            ring_prefill_ag_enabled_ ? 1ull : 0ull,
            static_cast<uint64_t>(cdfp16_rs_min_elems_),
        };
        WireThresholds agreed = local_t;
        bool mismatch = false;
        if (rank_ == 0) {
            for (int r = 1; r < world_size_; ++r) {
                WireThresholds wt{};
                if (!startup_recv(r, wt, "wire threshold agreement")) {
                    return false;
                }
                if (wt.rsbal_min_bytes != local_t.rsbal_min_bytes ||
                    wt.roce_chunk_bytes != local_t.roce_chunk_bytes ||
                    wt.pairwise_min_bytes != local_t.pairwise_min_bytes ||
                    wt.ring_prefill_ag_enabled != local_t.ring_prefill_ag_enabled ||
                    wt.cdfp16_rs_min_elems != local_t.cdfp16_rs_min_elems) {
                    mismatch = true;
                }
                if (wt.rsbal_min_bytes > agreed.rsbal_min_bytes) agreed.rsbal_min_bytes = wt.rsbal_min_bytes;
                if (wt.roce_chunk_bytes < agreed.roce_chunk_bytes) agreed.roce_chunk_bytes = wt.roce_chunk_bytes;
                if (wt.pairwise_min_bytes > agreed.pairwise_min_bytes) agreed.pairwise_min_bytes = wt.pairwise_min_bytes;
                agreed.ring_prefill_ag_enabled &= (wt.ring_prefill_ag_enabled != 0ull ? 1ull : 0ull);
                if (wt.cdfp16_rs_min_elems > agreed.cdfp16_rs_min_elems) agreed.cdfp16_rs_min_elems = wt.cdfp16_rs_min_elems;
            }
            for (int r = 1; r < world_size_; ++r) {
                if (!startup_send(r, agreed, "wire threshold agreement")) {
                    return false;
                }
            }
        } else {
            if (!startup_send(0, local_t, "wire threshold agreement") ||
                !startup_recv(0, agreed, "wire threshold agreement")) {
                return false;
            }
            mismatch = (agreed.rsbal_min_bytes != local_t.rsbal_min_bytes ||
                        agreed.roce_chunk_bytes != local_t.roce_chunk_bytes ||
                        agreed.pairwise_min_bytes != local_t.pairwise_min_bytes ||
                        agreed.ring_prefill_ag_enabled != local_t.ring_prefill_ag_enabled ||
                        agreed.cdfp16_rs_min_elems != local_t.cdfp16_rs_min_elems);
        }
        ring_rsbal_min_bytes_    = static_cast<size_t>(agreed.rsbal_min_bytes);
        // (audit #4 P1): Propagate negotiated striping threshold to every connected RDMA link.
        for (auto& link : peer_links_) {
            if (link) link->set_stripe_threshold_bytes(ring_rsbal_min_bytes_);
        }
        if (aux_peer_link_) aux_peer_link_->set_stripe_threshold_bytes(ring_rsbal_min_bytes_);
        roce_chunk_bytes_        = std::max<size_t>(64u * 1024u, std::min(static_cast<size_t>(agreed.roce_chunk_bytes), kRoceBufBytes));
        ring_pairwise_min_bytes_ = static_cast<size_t>(agreed.pairwise_min_bytes);
        ring_prefill_ag_enabled_ = (agreed.ring_prefill_ag_enabled != 0ull);
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active() && !ring_prefill_ag_enabled_) {
            std::fprintf(stderr,
                "[ds41_engine] rank=%d FATAL: sparknet requires DS41_RING_PREFILL_AG=1 on all ranks\n",
                rank_);
            return false;
        }
#endif
        cdfp16_rs_min_elems_     = static_cast<size_t>(agreed.cdfp16_rs_min_elems);
        if (mismatch) {
            std::fprintf(stderr,
                "[ds41_engine] rank=%d NOTICE: agreed wire thresholds -> rsbal_min=%zuB roce_chunk=%zuKiB pairwise_min=%zuB ring_pf_ag=%d cdfp16_min=%zu\n",
                rank_, ring_rsbal_min_bytes_, roce_chunk_bytes_ / 1024u, ring_pairwise_min_bytes_,
                ring_prefill_ag_enabled_ ? 1 : 0, cdfp16_rs_min_elems_);
        }
        return true;
    }

    bool exchange_and_agree_capabilities() {
        ds41::comm::ClusterCollectiveCaps local_caps{};
        local_caps.magic = ds41::comm::kClusterCapsMagic;
        local_caps.flags = ds41::comm::kClusterCapNone;
        if (graph_fold_short_) local_caps.flags |= ds41::comm::kClusterCapGraphFoldShort;
        if (tp2_wave_reset_) local_caps.flags |= ds41::comm::kClusterCapTp2WaveReset;
        if (ring_direct_active()) {
            local_caps.flags |= ds41::comm::kClusterCapRingDirect;
            local_caps.ring_max_elems = static_cast<uint64_t>(ring_max_elems_);
            if (ring_proxy_.direct_mr_active()) {
                local_caps.flags |= ds41::comm::kClusterCapRingZeroCopy;
                if (wormhole_roce_enabled_ &&
                    ring_alloc_.control_dev() != nullptr && ring_alloc_.dev_state() != nullptr) {
                    local_caps.flags |= ds41::comm::kClusterCapWormholeRoce;
                    if (lpt_wormhole_2wave_enabled_) {
                        local_caps.flags |= ds41::comm::kClusterCapLptWormhole2W;
                    }
                }
                if (vision_roce_bcast_enabled_ &&
                    ds41::vision_roce::vision_roce_requested(
                        vision_roce_bcast_requested_, ring4_vision_roce_requested_, sparknet_ring4()) &&
                    ring_alloc_.control_dev() != nullptr && ring_alloc_.dev_state() != nullptr) {
                    local_caps.flags |= ds41::comm::kClusterCapVisionRoceBcast;
                }
            }
            if (ring_prefill_rs_enabled_ && sp_prefill_enabled_) {
                local_caps.flags |= ds41::comm::kClusterCapRingPrefillRs;
                if (cdfp16_rs_enabled_ && cdfp16_ws_.ready()) {
                    local_caps.flags |= ds41::comm::kClusterCapCdfp16Rs;
                } else if (w2_direct_mr_cdfp16_enabled_ && p16l_ws_.ready() && ring_proxy_.direct_mr_active()) {
                    local_caps.flags |= ds41::comm::kClusterCapW2DirectMrCdfp16;
                }
            }
            if (ring_decode_ag_enabled_) {
                local_caps.flags |= ds41::comm::kClusterCapRingDecodeAg;
            }
            if (dspark_ring_graph_enabled_) {
                local_caps.flags |= ds41::comm::kClusterCapDsparkRing;
            }
        }
        if (decode_rsag_enabled_)   local_caps.flags |= ds41::comm::kClusterCapDecodeRsag;
        if (ar_bf16_ag_enabled_)    local_caps.flags |= ds41::comm::kClusterCapBf16Ag;
        if (rsbal_enabled_)         local_caps.flags |= ds41::comm::kClusterCapRsbal;
        if (rabenseifner_enabled_)  local_caps.flags |= ds41::comm::kClusterCapRabenseifner;
        if (sp_prefill_enabled_)    local_caps.flags |= ds41::comm::kClusterCapSpPrefill;
        if (sp_w2_overlap_enabled_) local_caps.flags |= ds41::comm::kClusterCapSpW2Overlap;
        if (rdma_ctrl_enabled_ && rdma_ctrl_links_ready()) {
            local_caps.flags |= ds41::comm::kClusterCapRdmaCtrl;
        }
        local_caps.decode_rsag_min_bytes      = decode_rsag_min_.shared;
        local_caps.decode_rsag_min_bytes_attn = decode_rsag_min_.attn;
        local_caps.rabenseifner_min_elems = static_cast<uint64_t>(rabenseifner_min_elems_);

        ds41::comm::ClusterCollectiveCaps agreed{};
        bool any_mismatch = false;
        if (rank_ == 0) {
            std::array<ds41::comm::ClusterCollectiveCaps, ds41::kWorldSize> all_caps{};
            all_caps[0] = local_caps;
            for (int r = 1; r < world_size_; ++r) {
                if (!startup_recv(r, all_caps[static_cast<size_t>(r)], "capability agreement")) {
                    return false;
                }
            }
            if (!ds41::comm::agree_cluster_collective_caps(all_caps.data(), world_size_, &agreed, &any_mismatch)) {
                return false;
            }
            for (int r = 1; r < world_size_; ++r) {
                if (!startup_send(r, agreed, "capability agreement")) {
                    return false;
                }
            }
        } else {
            if (!startup_send(0, local_caps, "capability agreement") ||
                !startup_recv(0, agreed, "capability agreement")) {
                return false;
            }
            if (agreed.magic != ds41::comm::kClusterCapsMagic ||
                (agreed.flags & ~ds41::comm::kClusterCapValidMask) != 0u) {
                return false;
            }
            any_mismatch = (agreed != local_caps);
        }

        graph_fold_short_ = (agreed.flags & ds41::comm::kClusterCapGraphFoldShort) != 0u;
        tp2_wave_reset_ = (agreed.flags & ds41::comm::kClusterCapTp2WaveReset) != 0u;
        const bool agreed_ring = (agreed.flags & ds41::comm::kClusterCapRingDirect) != 0u;
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) {
            const bool agreed_zc = (agreed.flags & ds41::comm::kClusterCapRingZeroCopy) != 0u;
            const bool agreed_pf_rs = (agreed.flags & ds41::comm::kClusterCapRingPrefillRs) != 0u;
            const bool agreed_sp_pf = (agreed.flags & ds41::comm::kClusterCapSpPrefill) != 0u;
            if (!agreed_ring || !agreed_zc || (agreed_sp_pf && (!agreed_pf_rs || !ring_prefill_ag_enabled_))) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d FATAL: sparknet cluster capability agreement disabled required Direct-MR ring path "
                    "(ring=%d zc=%d sp_pf=%d pf_rs=%d pf_ag=%d)\n",
                    rank_, agreed_ring ? 1 : 0, agreed_zc ? 1 : 0, agreed_sp_pf ? 1 : 0,
                    agreed_pf_rs ? 1 : 0, ring_prefill_ag_enabled_ ? 1 : 0);
                return false;
            }
        }
#endif
        if (!agreed_ring) {
            if (ring_proxy_.is_running() || ring_alloc_.is_allocated()) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d WARNING: cluster capability agreement disabled ring_direct; "
                    "stopping local proxy and releasing ring slab for cluster-wide host-sync fallback\n",
                    rank_);
                ring_proxy_.stop();
                deregister_all_direct_slabs();
                ring_alloc_.release();
            }
            ring_direct_enabled_ = false;
            ring_max_elems_      = 0u;
        } else {
            ring_direct_enabled_ = true;
            ring_max_elems_      = static_cast<size_t>(agreed.ring_max_elems);
        }

        decode_rsag_enabled_     = (agreed.flags & ds41::comm::kClusterCapDecodeRsag) != 0u;
        ar_bf16_ag_enabled_      = (agreed.flags & ds41::comm::kClusterCapBf16Ag) != 0u;
        rsbal_enabled_           = (agreed.flags & ds41::comm::kClusterCapRsbal) != 0u;
        rabenseifner_enabled_    = (agreed.flags & ds41::comm::kClusterCapRabenseifner) != 0u;
        sp_prefill_enabled_      = (agreed.flags & ds41::comm::kClusterCapSpPrefill) != 0u;
        sp_w2_overlap_enabled_   = (agreed.flags & ds41::comm::kClusterCapSpW2Overlap) != 0u;
        ring_zero_copy_enabled_  = (agreed.flags & ds41::comm::kClusterCapRingZeroCopy) != 0u;
        wormhole_roce_enabled_   = (agreed.flags & ds41::comm::kClusterCapWormholeRoce) != 0u;
        lpt_wormhole_2wave_enabled_ = (agreed.flags & ds41::comm::kClusterCapLptWormhole2W) != 0u;
        vision_roce_bcast_enabled_  = (agreed.flags & ds41::comm::kClusterCapVisionRoceBcast) != 0u;
        if (!ring_zero_copy_enabled_) {
            decode_direct_mr_enabled_ = false;
        }
        ring_prefill_rs_enabled_ = (agreed.flags & ds41::comm::kClusterCapRingPrefillRs) != 0u;
        cdfp16_rs_enabled_       = (agreed.flags & ds41::comm::kClusterCapCdfp16Rs) != 0u;
        if (!cdfp16_rs_enabled_) {
            cdfp16_ws_.release();
        }
        w2_direct_mr_cdfp16_enabled_ = (agreed.flags & ds41::comm::kClusterCapW2DirectMrCdfp16) != 0u;
        if (!w2_direct_mr_cdfp16_enabled_) {
            p16l_ws_.release();
        }
        ring_decode_ag_enabled_    = (agreed.flags & ds41::comm::kClusterCapRingDecodeAg) != 0u;
        dspark_ring_graph_enabled_ = (agreed.flags & ds41::comm::kClusterCapDsparkRing) != 0u;
        rdma_ctrl_enabled_         = (agreed.flags & ds41::comm::kClusterCapRdmaCtrl) != 0u;
        if (!ring_direct_active()) {
            ring_prefill_ag_enabled_ = false;
        }
        decode_rsag_min_         = {agreed.decode_rsag_min_bytes, agreed.decode_rsag_min_bytes_attn};
        rabenseifner_min_elems_  = static_cast<size_t>(agreed.rabenseifner_min_elems);

        if (any_mismatch) {
            std::fprintf(stderr,
                "[ds41_engine] rank=%d NOTICE: cluster capability agreement resolved rank mismatch -> "
                "ring_direct=%d(max_M=%zu) ring_decode_ag=%d decode_rsag=%d(>=%uB, attention >=%uB) bf16_ag=%d rsbal=%d rabenseifner=%d(>=%zuM) "
                "sp_prefill=%d sp_w2_overlap=%d\n",
                rank_,
                ring_direct_active() ? 1 : 0, ring_max_elems_ / 5120u,
                ring_decode_ag_enabled_ ? 1 : 0,
                decode_rsag_enabled_ ? 1 : 0, decode_rsag_min_.shared, decode_rsag_min_.attn,
                ar_bf16_ag_enabled_ ? 1 : 0,
                rsbal_enabled_ ? 1 : 0,
                rabenseifner_enabled_ ? 1 : 0, rabenseifner_min_elems_ / 5120u,
                sp_prefill_enabled_ ? 1 : 0,
                sp_w2_overlap_enabled_ ? 1 : 0);
        }
        return true;
    }

    // DS41_L2PF_WINDOWS bit 16: own stream, so that nothing on the main, aux or mHC stream
    // queues behind the post-arrival hints.
    bool ensure_l2_post_resources() noexcept {
        if (s_l2_post_) return true;
        const bool ok =
            cudaStreamCreateWithFlags(&s_l2_post_, cudaStreamNonBlocking) == cudaSuccess &&
            cudaEventCreateWithFlags(&ev_l2_post_fork_, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&ev_l2_post_join_, cudaEventDisableTiming) == cudaSuccess &&
            cudaMalloc(&d_l2_post_cursor_, sizeof(ds41::l2pf_windows::PostCursor)) == cudaSuccess &&
            cudaMemset(d_l2_post_cursor_, 0, sizeof(ds41::l2pf_windows::PostCursor)) == cudaSuccess;
        if (!ok) {
            release_l2_post_resources();
            (void)cudaGetLastError();
        }
        return ok;
    }
    bool release_l2_post_resources(bool preserve_gpu_bufs = false) noexcept {
        bool sync_ok = !preserve_gpu_bufs;
        if (sync_ok && s_l2_post_) {
            if (cudaStreamSynchronize(s_l2_post_) != cudaSuccess) {
                sync_ok = false;
            }
        }
        if (sync_ok) {
            if (s_l2_post_)        (void)cudaStreamDestroy(s_l2_post_);
            if (ev_l2_post_fork_)  (void)cudaEventDestroy(ev_l2_post_fork_);
            if (ev_l2_post_join_)  (void)cudaEventDestroy(ev_l2_post_join_);
            if (d_l2_post_cursor_) (void)cudaFree(d_l2_post_cursor_);
        }
        s_l2_post_ = nullptr;
        ev_l2_post_fork_ = nullptr;
        ev_l2_post_join_ = nullptr;
        d_l2_post_cursor_ = nullptr;
        l2_post_pending_ = false;
        return sync_ok;
    }
    // Takes the one-shot budget. Empty spans mean: no post-arrival prefetch for this op.
    ds41::l2pf_windows::PostSpans take_l2_post(const void* p0, size_t b0, const void* p1, size_t b1,
                                               bool attach_pf, bool use_pdl, uint32_t& budget_ns) noexcept {
        budget_ns = next_l2_post_ns_;
        next_l2_post_ns_ = 0u;
        ds41::l2pf_windows::PostSpans s{};
        if (budget_ns == 0u || !attach_pf || use_pdl || !s_l2_post_) return s;
        // Same clamp as the wait kernel's own spans.
        s.ptr[0] = static_cast<const uint8_t*>(p0);
        s.bytes[0] = p0 ? std::min<size_t>(b0, ds41::comm::kGpuDirectRingWaitL2PfMaxBytes) : 0u;
        s.ptr[1] = static_cast<const uint8_t*>(p1);
        s.bytes[1] = p1 ? std::min<size_t>(b1, ds41::comm::kGpuDirectRingWaitL2PfMaxBytes) : 0u;
        return ds41::l2pf_windows::post_spans_ok(s) ? s : ds41::l2pf_windows::PostSpans{};
    }
    void fork_l2_post(const ds41::l2pf_windows::PostSpans& s, uint32_t budget_ns, cudaStream_t stream) noexcept {
        (void)cudaEventRecord(ev_l2_post_fork_, stream);
        (void)cudaStreamWaitEvent(s_l2_post_, ev_l2_post_fork_, 0);
        ds41::l2pf_windows::launch_l2pf_post(s, d_l2_post_cursor_, budget_ns, s_l2_post_);
        l2_post_pending_ = true;
    }
    // End of a decode segment (a capture must not end with an unjoined stream).
    void join_l2_post(cudaStream_t stream) noexcept {
        if (!l2_post_pending_) return;
        (void)cudaEventRecord(ev_l2_post_join_, s_l2_post_);
        (void)cudaStreamWaitEvent(stream, ev_l2_post_join_, 0);
        l2_post_pending_ = false;
    }

    void quiesce_and_poison_ring() noexcept {
        latch_ring_fault();
        ring_proxy_.stop();
        // Do NOT destroy sparknet_ here: background Engram prefetch threads may still be
        // finishing a host collective. Destroy sparknet_ only in shutdown_and_close()
        // after Engram threads are joined (matching legacy peer_links_ teardown).
        ring_direct_enabled_ = false;
        ring_ops_pending_ = false;
    }

    // Poisons the mesh and stops the waits of the GPU kernels. The first fault code stays, so that a timeout on this
    // rank does not look like a transport failure. Logged once: "none" means that no ring wait failed before this
    // call, and the rank with the lowest op stopped first.
    void latch_ring_fault() noexcept {
        poisoned_.store(true, std::memory_order_release);
        if (!ring_alloc_.is_allocated() || ring_alloc_.control_host() == nullptr) return;
        ds41::comm::GpuDirectRingControl* ctrl = ring_alloc_.control_host();
        uint32_t first = 0u;
        {
            // One step: between the two, another caller would report the code that this one has just written.
            std::lock_guard<std::mutex> lk(ring_fault_mu_);
            first = ds41::comm::ring_host_latch_fault_release_u32(&ctrl->fault, ds41::comm::kRingStatusTransportFailed);
            if (ring_fault_logged_) return;
            ring_fault_logged_ = true;
        }
        // Kernels may still run, so only the published doorbells count, not gpu_seq_counter.
        uint64_t op = ctrl->initial_seq;
        for (const ds41::comm::GpuDirectRingSlot& slot : ctrl->slots) {
            const uint64_t ready = ds41::comm::ring_host_load_acquire(&slot.gpu_ready_seq);
            if (ds41::comm::ring_seq_gt(ready, op)) op = ready;
        }
        std::fprintf(stderr, "[ds41_engine] rank=%d FATAL: ring poisoned, first fault: %s (%u), last op signalled: %llu\n",
                     rank_, ds41::comm::ring_status_name(first), first, static_cast<unsigned long long>(op));
    }

    bool check_ring_fault(bool from_bg_thread = false) noexcept {
        if (chain_relay_ && chain_relay_->failed()) latch_ring_fault();
        if (poisoned_.load(std::memory_order_acquire)) {
            if (!from_bg_thread) quiesce_and_poison_ring();
            return false;
        }
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) {
            if (!sparknet_.healthy()) {
                if (!from_bg_thread) {
                    quiesce_and_poison_ring();
                } else {
                    latch_ring_fault();
                }
                return false;
            }
            roce_wake_all();
        }
#endif
        if (ring_alloc_.is_allocated() && ring_alloc_.control_host() != nullptr) {
            const uint32_t fault =
                ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault);
            if (fault != 0u) {
                if (!from_bg_thread) {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=%d FATAL: GPU direct ring fault detected (fault=0x%x); "
                        "poisoning mesh and quiescing proxy\n",
                        rank_, fault);
                    quiesce_and_poison_ring();
                } else {
                    poisoned_.store(true, std::memory_order_release);
                }
                return false;
            }
        }
        for (int p = 0; p < world_size_; ++p) {
            if (p == rank_) continue;
            if (peer_links_[static_cast<size_t>(p)] && peer_links_[static_cast<size_t>(p)]->is_poisoned()) {
                if (!from_bg_thread) {
                    quiesce_and_poison_ring();
                } else {
                    poisoned_.store(true, std::memory_order_release);
                }
                return false;
            }
        }
        return true;
    }

    void record_ring_pending_stream(cudaStream_t stream) noexcept {
        ring_ops_pending_ = true;
        if (!stream) return;
        for (uint32_t i = 0u; i < ring_pending_stream_count_; ++i) {
            if (ring_pending_streams_[i] == stream) return;
        }
        if (ring_pending_stream_count_ < 2u) {
            ring_pending_streams_[ring_pending_stream_count_++] = stream;
        } else {
            ring_pending_streams_[1] = stream;
        }
    }

    // Non-poisoning health probe so coordinated pre-flush/checkpoint voters can still
    // transmit a failure vote on live host links before poisoning the mesh.
    bool ring_healthy_probe() const noexcept {
        if (chain_relay_ && chain_relay_->failed()) return false;
        if (poisoned_.load(std::memory_order_acquire)) return false;
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active() && !sparknet_.healthy()) return false;
#endif
        if (ring_alloc_.is_allocated() && ring_alloc_.control_host() != nullptr &&
            ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            return false;
        }
        for (int p = 0; p < world_size_; ++p) {
            if (p != rank_ && peer_links_[static_cast<size_t>(p)] &&
                peer_links_[static_cast<size_t>(p)]->is_poisoned()) {
                return false;
            }
        }
        return true;
    }

    bool drain_ring_pending(bool force_sync_main_stream = false, bool poison_on_fault = true) noexcept {
        return drain_ring_pending_impl(force_sync_main_stream, poison_on_fault, nullptr, nullptr);
    }

    // A13: retire pending-stream entries already proven completed by caller-side event join + sync
    // (`joined_s0`, `joined_s1`), conservatively syncing any other pending stream, and still
    // draining all Direct-MR send CQEs and checking ring faults before yielding.
    bool drain_ring_pending_joined(cudaStream_t joined_s0, cudaStream_t joined_s1) noexcept {
        return drain_ring_pending_impl(false, true, joined_s0, joined_s1);
    }

    bool drain_ring_pending_impl(
        bool force_sync_main_stream, bool poison_on_fault, cudaStream_t joined_s0, cudaStream_t joined_s1
    ) noexcept {
        if (poisoned_) {
            if (poison_on_fault) quiesce_and_poison_ring();
            return false;
        }
        const bool need_sync = ring_ops_pending_ || (force_sync_main_stream && ring_direct_active());
        if (need_sync) {
            auto already_joined = [&](cudaStream_t st) noexcept -> bool {
                return st != nullptr && (st == joined_s0 || st == joined_s1);
            };
            auto sync_one_stream = [&](cudaStream_t st) noexcept -> bool {
                if (!st || already_joined(st)) return true;
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                const cudaError_t cap_err = cudaStreamIsCapturing(st, &cap_st);
                if (cap_err != cudaSuccess) {
                    std::fprintf(stderr,
                        "[ds41_engine] rank=%d FATAL: cudaStreamIsCapturing failed in drain_ring_pending (%s)\n",
                        rank_, cudaGetErrorString(cap_err));
                    if (poison_on_fault) quiesce_and_poison_ring();
                    return false;
                }
                if (cap_st == cudaStreamCaptureStatusNone) {
                    const cudaError_t sync_err = cudaStreamSynchronize(st);
                    if (sync_err != cudaSuccess) {
                        std::fprintf(stderr,
                            "[ds41_engine] rank=%d FATAL: cudaStreamSynchronize failed in drain_ring_pending (%s)\n",
                            rank_, cudaGetErrorString(sync_err));
                        if (poison_on_fault) quiesce_and_poison_ring();
                        return false;
                    }
                }
                return true;
            };
            bool main_synced = false;
            for (uint32_t i = 0u; i < ring_pending_stream_count_; ++i) {
                cudaStream_t st = ring_pending_streams_[i];
                if (!sync_one_stream(st)) return false;
                if (st == main_stream_) main_synced = true;
            }
            if (force_sync_main_stream && main_stream_ != nullptr && !main_synced) {
                if (!sync_one_stream(main_stream_)) return false;
            }
            ring_pending_streams_[0] = nullptr;
            ring_pending_streams_[1] = nullptr;
            ring_pending_stream_count_ = 0u;
            ring_ops_pending_ = false;
        }
        if (ring_proxy_.is_running() && (need_sync || ring_proxy_.direct_mr_active())) {
            if (!ring_proxy_.wait_direct_sends_drained(ds41::comm::ring_op_timeout_ms(link_guard_))) {
                std::fprintf(stderr,
                    "[ds41_engine] rank=%d FATAL: timed out draining direct ring send CQEs\n", rank_);
                if (poison_on_fault) {
                    if (ring_proxy_.is_running() && ring_alloc_.control_host()) { // an earlier fault keeps its code
                        (void)ds41::comm::ring_host_latch_fault_release_u32(&ring_alloc_.control_host()->fault, ds41::comm::kRingStatusTimeout);
                    }
                    quiesce_and_poison_ring();
                }
                return false;
            }
        }
        return poison_on_fault ? check_ring_fault() : ring_healthy_probe();
    }

    // Zero-Stall Engram QP Separation + audit P0-4:
    // Drains ONLY legacy-QP (`peer_links_::qp`) GPU reads + checks ring fault.
    // When Direct-MR ring is active, ring collectives use completely separate hardware
    // QPs/CQs/MRs (`ring_qp` / `ring_cq` / `slab_mr`), so legacy-QP ops (Engram gather,
    // argmax, small host AllGather) NEVER force a GPU stream sync or wait on ring sends!
    // When Direct-MR is NOT active (legacy-QP fallback), warm CUDA graph replays execute
    // GPU-polled ring ops on `main_stream_` without re-running `record_ring_pending_stream()`,
    // so we MUST unconditionally sync `main_stream_` and drain the ring proxy before any
    // legacy-QP access!
    bool record_ar_gpu_read_event(cudaStream_t stream) noexcept {
        ar_gpu_read_pending_ = true;
        ar_gpu_read_stream_ = stream;
        if (hop1_done_ev_ && cudaEventRecord(hop1_done_ev_, stream) == cudaSuccess) {
            return true;
        }
        if (cudaStreamSynchronize(stream) == cudaSuccess) {
            ar_gpu_read_pending_ = false;
            ar_gpu_read_stream_ = nullptr;
            return true;
        }
        ar_gpu_read_unproven_ = true;
        ar_gpu_read_stream_ = nullptr;
        return false;
    }

    bool retire_ar_gpu_read() noexcept {
        if (!ar_gpu_read_pending_ && !ar_gpu_read_unproven_) return true;
        if (ar_gpu_read_unproven_ || !hop1_done_ev_) return false;
        if (cudaEventSynchronize(hop1_done_ev_) != cudaSuccess) {
            ar_gpu_read_unproven_ = true;
            return false;
        }
        ar_gpu_read_pending_ = false;
        ar_gpu_read_stream_ = nullptr;
        return true;
    }

    // Retire any pending legacy mapped-read event when the incoming consumer stream
    // differs from (or cannot be proved identical to) the producer stream.
    bool retire_ar_gpu_read_for_stream(cudaStream_t stream) noexcept {
        if (ar_gpu_read_unproven_) return false;
        if (!ar_gpu_read_pending_) return true;
        if (ar_gpu_read_stream_ != stream || stream == nullptr) {
            return retire_ar_gpu_read();
        }
        return true;
    }

    // Teardown-specific GPU drain independent of mesh/poison health.
    // Ensures all main/ring/d2h/l2-post streams and pending mapped-read events
    // have completed before mapped MRs or ring slabs can be released.
    bool drain_gpu_for_teardown() noexcept {
        const bool had_gpu_transport =
            connected_ || ring_alloc_.is_allocated() || ring_ops_pending_ ||
            ar_gpu_read_pending_ || ar_gpu_read_unproven_ || d_rs_scratch_ != nullptr;
        if (!had_gpu_transport && !main_stream_ && !d2h_stream_ && !s_l2_post_ &&
            ring_pending_stream_count_ == 0u) {
            return true;
        }
        bool all_synced = true;
        auto sync_stream_safe = [&](cudaStream_t st) noexcept {
            if (!st) return;
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(st, &cap_st) != cudaSuccess ||
                cap_st != cudaStreamCaptureStatusNone ||
                cudaStreamSynchronize(st) != cudaSuccess) {
                all_synced = false;
            }
        };
        sync_stream_safe(main_stream_);
        for (uint32_t i = 0u; i < ring_pending_stream_count_; ++i) {
            if (ring_pending_streams_[i] && ring_pending_streams_[i] != main_stream_) {
                sync_stream_safe(ring_pending_streams_[i]);
            }
        }
        sync_stream_safe(d2h_stream_);
        sync_stream_safe(s_l2_post_);
        if (ar_gpu_read_pending_ || ar_gpu_read_unproven_) {
            if (!retire_ar_gpu_read()) {
                all_synced = false;
            }
        }
        if (!all_synced || (had_gpu_transport && poisoned_)) {
            if (cudaDeviceSynchronize() == cudaSuccess) {
                all_synced = true;
                ar_gpu_read_pending_ = false;
                ar_gpu_read_unproven_ = false;
                ar_gpu_read_stream_ = nullptr;
            } else {
                all_synced = false;
            }
        }
        return all_synced;
    }

    bool drain_legacy_qp_gpu_reads() noexcept {
        if (poisoned_) {
            quiesce_and_poison_ring();
            return false;
        }
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) {
            return check_ring_fault();
        }
#endif
        if ((ring_ops_pending_ || ring_direct_active()) && !ring_proxy_.direct_mr_active()) {
            if (!drain_ring_pending(/*force_sync_main_stream=*/true)) {
                return false;
            }
        } else if (!check_ring_fault()) {
            return false;
        }
        if (!retire_ar_gpu_read()) {
            quiesce_and_poison_ring();
            return false;
        }
        return true;
    }

    bool drain_pending_gpu_mr_reads() noexcept {
        if (!drain_ring_pending()) {
            return false;
        }
        if (!retire_ar_gpu_read()) {
            quiesce_and_poison_ring();
            return false;
        }
        return true;
    }

    // The op of a decode AllReduce depends on these settings, the size and the site. Every rank agreed on them.
    ds41::comm::RingDispatchConfig ring_dispatch_config(ds41::comm::RingArSite site) const noexcept {
        return {
            ring_direct_enabled_,
            ring_direct_active(),
            world_size_,
            ring_max_elems_,
            decode_rsag_min_.min_elems(site),
            ar_bf16_ag_enabled_,
            decode_rsag_enabled_,
        };
    }

    // The wait of a two-round AllReduce. With `attach_pf` seven more warps load the next weights into L2 meanwhile.
    void launch_ring_wait_bf16ag(
        ds41::comm::GpuDirectRingControl* d_ctrl, ds41::comm::GpuRingDevState* d_ds, size_t num_elems,
        ds41::comm::RingArSite site, cudaStream_t stream, bool attach_pf,
        const void* pf_ptr0, size_t pf_bytes0, const void* pf_ptr1, size_t pf_bytes1,
        const ds41::early_work::PfSpan& pf2 = {}
    ) {
        const unsigned int wait_thr = attach_pf ? 256u : 32u;
        if (ring_wait_l2pf_after_r1_ && attach_pf && site == ds41::comm::RingArSite::Moe) {
            ds41::comm::ds41_ring_wait_bf16ag_1thread_kernel<3, /*L2pfAfterR1=*/true><<<1, wait_thr, 0, stream>>>(
                d_ctrl, static_cast<uint64_t>(num_elems), 40000000u, 0ull, d_ds,
                pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, pf2);
            return;
        }
        ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
            ds41::comm::ds41_ring_wait_bf16ag_1thread_kernel<decltype(w)::value><<<1, wait_thr, 0, stream>>>(
                d_ctrl, static_cast<uint64_t>(num_elems), 40000000u, 0ull, d_ds,
                pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, pf2);
        });
    }

    // 100% Async, CUDA-Graph-Capturable GPU-Polled Direct-4 RoCE AllReduce!
    //   - ZERO `cudaStreamSynchronize(stream)` calls!
    //   - M <= 8 (or !bf16_ag_exact): 1-hop `ALLREDUCE_F32_1HOP` + canonical GPU `((r0+r1)+(r2+r3))`
    //   - M = 9..96 (`bf16_ag_exact`): 2-round `1.125*S` `RS_F32_AG_BF16_2ROUND` + GPU BF16-AG unpack (0-ULP!)
    //   - Automatically chunks over `ring_slot_max_elems_` (4 MiB = 1,048,576 floats) if overridden for prefill!
    bool ring_allreduce_f32(
        float* d_buf, size_t num_elems, cudaStream_t stream, bool use_rsag_bf16,
        const void* pf_ptr0 = nullptr, size_t pf_bytes0 = 0u,
        const void* pf_ptr1 = nullptr, size_t pf_bytes1 = 0u,
        ds41::comm::RingArSite site = ds41::comm::RingArSite::Other
    ) {
        if (world_size_ <= 1 || num_elems == 0u) return true;
        if (poisoned_ || !ring_direct_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        const uint32_t flags =
            (rsbal_enabled_ ? ds41::comm::kRingFlagRsbalDualRail : ds41::comm::kRingFlagNone) |
            ds41::comm::kRingFlagInlineHint;
        const size_t slot_cap_elems = ring_slot_max_elems_;
        if (!d_ctrl || slot_cap_elems == 0u) {
            poisoned_ = true;
            return false;
        }
        const bool has_pf =
            ring_wait_l2pf_enabled_ &&
            ((pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u));
        std::function<bool(cudaStream_t)> ar_overlap_fn = std::move(next_ar_overlap_fn_);
        next_ar_overlap_fn_ = nullptr;

        for (size_t off = 0u; off < num_elems; off += slot_cap_elems) {
            const size_t cnt = std::min(slot_cap_elems, num_elems - off);
            const bool attach_pf = has_pf && (off + cnt >= num_elems);
            const void*  c_pf0 = attach_pf ? pf_ptr0   : nullptr;
            const size_t c_pb0 = attach_pf ? pf_bytes0 : 0u;
            const void*  c_pf1 = attach_pf ? pf_ptr1   : nullptr;
            const size_t c_pb1 = attach_pf ? pf_bytes1 : 0u;
            const bool chunk_rsag = use_rsag_bf16 && (cnt >= ds41::comm::ring_rsag_floor(world_size_));
            const ds41::comm::GpuDirectRingOp op = chunk_rsag
                ? ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND
                : ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP;

            if (cnt <= 15360u) {
                const unsigned int cta_threads = (cnt > 10240u) ? 1024u : 512u;
                ds41::comm::ds41_ring_stage_and_signal_f32_kernel<<<1, cta_threads, 0, stream>>>(
                    d_ctrl, d_buf + off, op, static_cast<uint64_t>(cnt), flags, d_ds);
                if (cudaGetLastError() != cudaSuccess) {
                    mark_poisoned();
                    return false;
                }
            } else {
                const int stage_blocks = std::min<int>(48, ar_grid_blocks(cnt));
                if (d_ds) {
                    ds41::comm::ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(
                        d_ctrl, d_ds);
                    if (cudaGetLastError() != cudaSuccess) {
                        mark_poisoned();
                        return false;
                    }
                }
                ds41::comm::ds41_ring_stage_tx_f32_kernel<<<stage_blocks, 256, 0, stream>>>(
                    d_ctrl, d_buf + off, static_cast<uint64_t>(cnt), d_ds);
                if (cudaGetLastError() != cudaSuccess) {
                    mark_poisoned();
                    return false;
                }
                ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
                    d_ctrl, op, static_cast<uint64_t>(cnt), static_cast<uint32_t>(sizeof(float)), flags, d_ds);
                if (cudaGetLastError() != cudaSuccess) {
                    mark_poisoned();
                    return false;
                }
            }

            // Run deferred mHC projection FIRST in the AR window (NIC TX is now in flight!),
            // then let the wait kernel use any remaining slack for L2 prefetch (Safety Spec #5).
            if (off == 0u && ar_overlap_fn) {
                const bool overlap_ok = ar_overlap_fn(stream);
                ar_overlap_fn = nullptr;
                if (!overlap_ok) {
                    mark_poisoned();
                    return false;
                }
            }

            if (chunk_rsag) {
                const unsigned int wait_blocks = static_cast<unsigned int>(
                    std::min<size_t>(48u, std::max<size_t>(1u, (((cnt + 7u) >> 3) + 255u) / 256u)));
#if defined(DS41_RING_HAS_1THREAD_WAIT)
                launch_ring_wait_bf16ag(d_ctrl, d_ds, cnt, site, stream, attach_pf, c_pf0, c_pb0, c_pf1, c_pb1);
                if (cudaGetLastError() != cudaSuccess) {
                    mark_poisoned();
                    return false;
                }
                ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                    ds41::comm::ds41_ring_unpack_bf16ag_vec_kernel<decltype(w)::value><<<wait_blocks, 256, 0, stream>>>(
                        d_ctrl, d_buf + off, nullptr, static_cast<uint64_t>(cnt), 0ull, d_ds);
                });
#else
                ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                    ds41::comm::ds41_ring_wait_and_unpack_bf16ag_kernel<decltype(w)::value><<<wait_blocks, 256, 0, stream>>>(
                        d_ctrl, d_buf + off, nullptr, static_cast<uint64_t>(cnt), 20000000u,
                        c_pf0, c_pb0, c_pf1, c_pb1);
                });
#endif
            } else {
#if defined(DS41_RING_HAS_1CTA_FASTPATH)
                if (ds41::comm::ring_use_1cta_f32_reduce(cnt, ring_1cta_policy_)) {
                    // Audit P1 fix: pass nullptr for self_f32 on in-place reduction to avoid __restrict__ aliasing UB.
                    ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                        ds41::comm::ds41_ring_wait_and_reduce4_f32_1cta_kernel<decltype(w)::value><<<1, 512, 0, stream>>>(
                            d_ctrl, d_buf + off, nullptr, static_cast<uint64_t>(cnt), 40000000u, 0ull, d_ds, nullptr,
                            c_pf0, c_pb0, c_pf1, c_pb1);
                    });
                } else
#endif
                {
                    const unsigned int wait_blocks = static_cast<unsigned int>(
                        std::min<size_t>(48u, std::max<size_t>(1u, (((cnt + 3u) >> 2) + 255u) / 256u)));
#if defined(DS41_RING_HAS_1THREAD_WAIT)
                    const unsigned int wait_thr = attach_pf ? 256u : 32u;
                    ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                        ds41::comm::ds41_ring_wait_peer_flags_1thread_kernel<decltype(w)::value><<<1, wait_thr, 0, stream>>>(
                            d_ctrl, static_cast<uint64_t>(cnt) * sizeof(float), 40000000u, 0ull, d_ds,
                            c_pf0, c_pb0, c_pf1, c_pb1);
                    });
                    if (cudaGetLastError() != cudaSuccess) {
                        mark_poisoned();
                        return false;
                    }
                    ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                        ds41::comm::ds41_ring_reduce4_f32_vec_kernel<decltype(w)::value><<<wait_blocks, 256, 0, stream>>>(
                            d_ctrl, d_buf + off, nullptr, static_cast<uint64_t>(cnt), 0ull, d_ds, nullptr);
                    });
#else
                    ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                        ds41::comm::ds41_ring_wait_and_reduce4_f32_kernel<decltype(w)::value><<<wait_blocks, 256, 0, stream>>>(
                            d_ctrl, d_buf + off, nullptr, static_cast<uint64_t>(cnt), 20000000u,
                            c_pf0, c_pb0, c_pf1, c_pb1);
                    });
#endif
                }
            }
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
        }

        record_ring_pending_stream(stream);
        return true;
    }

    // Blackwell sm_121a PDL + Fused GPU-Direct Ring AllReduce + mHC Post-Update +
    // Next Pre-Mix + RMSNorm + Block-32 MXFP8 Quant (`M <= 16`, 0-ULP, CUDA-Graph safe!).
    // Eliminates `[M, 5120]` `d_sub_out` DRAM round-trip + 1 kernel launch per sublayer!
    bool ring_allreduce_f32_fused_mhc_epilogue(
        const float* d_self_f32,
        const __nv_bfloat16* d_h4_in,
        const float* d_hc_post,
        const float* d_hc_comb,
        const float* d_next_pre_mix,
        const __nv_bfloat16* d_next_norm_w,
        __nv_bfloat16* d_h4_out,
        float* d_out_rsqrt,
        __nv_bfloat16* d_x_out,
        uint8_t* d_act_fp8_out,
        uint8_t* d_act_sc_out,
        ds41::pdl_epilogue::PdlEpilogueScratch* d_pdl_scratch,
        int M, int H, float eps,
        ds41::comm::RingArSite site,
        cudaStream_t stream,
        uint32_t /*seq*/,
        bool* out_executed
    ) {
        if (out_executed) *out_executed = false;
        const int fused_wide_cap = tp_policy_.wide_mhc_epilogue
            ? ds41::pdl_epilogue::kFusedEpilogueWideMaxM
            : ds41::pdl_epilogue::kFusedEpilogueMaxM;
        if (!pdl_epilogue_enabled_ || !ds41::comm::ring_world_supported(world_size_) ||
            !ds41::pdl_epilogue::fused_epilogue_enabled_for_m_wide(M, fused_wide_cap) ||
            H != ds41::kHiddenSize || !d_self_f32 || !ring_direct_active() || poisoned_) {
            return true;
        }
        const size_t num_elems = static_cast<size_t>(M) * static_cast<size_t>(H);
        if (num_elems > ring_slot_max_elems_) return true;

        const ds41::comm::RingDispatchConfig rcfg = ring_dispatch_config(site);
        const ds41::comm::RingDispatchMode rmode =
            ds41::comm::select_ring_direct_mode(rcfg, num_elems, /*bf16_ag_exact=*/true);
        if (rmode != ds41::comm::RingDispatchMode::RING_ALLREDUCE_F32 &&
            rmode != ds41::comm::RingDispatchMode::RING_RS_F32_AG_BF16) {
            return true;
        }

        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl) {
            poisoned_ = true;
            return false;
        }

        // Consume one-shot L2PF hint cleanly!
        const void*  pf_ptr0   = next_l2_pf_ptr0_;
        const size_t pf_bytes0 = next_l2_pf_bytes0_;
        const void*  pf_ptr1   = next_l2_pf_ptr1_;
        const size_t pf_bytes1 = next_l2_pf_bytes1_;
        next_l2_pf_ptr0_   = nullptr;
        next_l2_pf_bytes0_ = 0u;
        next_l2_pf_ptr1_   = nullptr;
        next_l2_pf_bytes1_ = 0u;

        const bool attach_pf =
            ring_wait_l2pf_enabled_ &&
            ((pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u));
        const void*  c_pf0 = attach_pf ? pf_ptr0   : nullptr;
        const size_t c_pb0 = attach_pf ? pf_bytes0 : 0u;
        const void*  c_pf1 = attach_pf ? pf_ptr1   : nullptr;
        const size_t c_pb1 = attach_pf ? pf_bytes1 : 0u;

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        const uint32_t flags =
            (rsbal_enabled_ ? ds41::comm::kRingFlagRsbalDualRail : ds41::comm::kRingFlagNone) |
            ds41::comm::kRingFlagInlineHint;
        const bool use_rsag = (rmode == ds41::comm::RingDispatchMode::RING_RS_F32_AG_BF16) && (num_elems >= ds41::comm::ring_rsag_floor(world_size_));
        const ds41::comm::GpuDirectRingOp op = use_rsag
            ? ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND
            : ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP;

        if (out_executed) *out_executed = true;
        std::function<bool(cudaStream_t)> ar_overlap_fn = std::move(next_ar_overlap_fn_);
        next_ar_overlap_fn_ = nullptr;

        // 1. Stage local partial FP32 output & signal GPU-Direct Ring proxy
        if (num_elems <= 15360u) {
            const unsigned int cta_threads = (num_elems > 10240u) ? 1024u : 512u;
            ds41::comm::ds41_ring_stage_and_signal_f32_kernel<<<1, cta_threads, 0, stream>>>(
                d_ctrl, d_self_f32, op, static_cast<uint64_t>(num_elems), flags, d_ds);
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
        } else {
            const int stage_blocks = std::min<int>(48, ar_grid_blocks(num_elems));
            if (d_ds) {
                ds41::comm::ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(
                    d_ctrl, d_ds);
                if (cudaGetLastError() != cudaSuccess) {
                    mark_poisoned();
                    return false;
                }
            }
            ds41::comm::ds41_ring_stage_tx_f32_kernel<<<stage_blocks, 256, 0, stream>>>(
                d_ctrl, d_self_f32, static_cast<uint64_t>(num_elems), d_ds);
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
                d_ctrl, op, static_cast<uint64_t>(num_elems), static_cast<uint32_t>(sizeof(float)), flags, d_ds);
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
        }

        // Run deferred mHC projection FIRST in the AR window (NIC TX is now in flight!),
        // producing fresh `d_hc_post_`/`d_hc_comb_`/`d_pre_mix_*` before wait + fused epilogue!
        if (ar_overlap_fn) {
            const bool overlap_ok = ar_overlap_fn(stream);
            ar_overlap_fn = nullptr;
            if (!overlap_ok) {
                mark_poisoned();
                return false;
            }
        }

        // 2. Wait + Fused Ring-mHC Epilogue (PDL strictly M<=16; USE_PDL=false for M=17..192; ZERO `[M, 5120]` `d_sub_out` round-trip!)
        const ds41::mhc_behind_ar::FusedMhcTapTarget fused_tap = next_fused_mhc_tap_;
        next_fused_mhc_tap_ = {};
        const ds41::mhc_behind_ar::FusedMhcTapTarget* tap_ptr = fused_tap.active() ? &fused_tap : nullptr;
        const bool allow_pdl = ds41::pdl_epilogue::pdl_enabled_for_m(M);
        cudaError_t ep_err = cudaSuccess;
        if (use_rsag) {
            launch_ring_wait_bf16ag(d_ctrl, d_ds, num_elems, site, stream, attach_pf, c_pf0, c_pb0, c_pf1, c_pb1);
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            ep_err = ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                allow_pdl, d_ctrl, d_ds, 0ull,
                d_h4_in, d_hc_post, d_hc_comb, d_next_pre_mix, d_next_norm_w,
                d_h4_out, d_out_rsqrt, d_x_out, d_act_fp8_out, d_act_sc_out,
                d_pdl_scratch, M, H, eps, stream, false, false, false, world_size_, false, tap_ptr);
        } else if (M == 1 && !attach_pf) {
            // Single-CTA fused wait + prefetch(h4_in, next_norm_w) + reduce4 + mHC + RMSNorm + MXFP8 Quant!
            const int32_t* tap_sd = tap_ptr ? tap_ptr->slot_dst : nullptr;
            auto* tap_bd = tap_ptr ? static_cast<__nv_bfloat16*>(tap_ptr->batch_taps) : nullptr;
            auto* tap_sb = tap_ptr ? static_cast<__nv_bfloat16*>(tap_ptr->slot_taps) : nullptr;
            const int tap_mr = tap_ptr ? tap_ptr->max_tap_rows : 0;
            const int tap_nt = tap_ptr ? tap_ptr->num_taps : 0;
            const int tap_ti = tap_ptr ? tap_ptr->tap_idx : 0;
            ep_err = ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                return ds41::pdl_epilogue::launch_pdl_kernel<true>(
                    dim3(1u), dim3(256u), 0u, stream,
                    ds41::pdl_epilogue::ds41_ring_wait_reduce4_f32_fused_mhc_1cta_kernel<true, false, decltype(w)::value>,
                    d_ctrl, d_ds, 0ull, static_cast<const float*>(nullptr),
                    d_h4_in, d_hc_post, d_hc_comb, d_next_pre_mix, d_next_norm_w,
                    d_h4_out, d_out_rsqrt, d_x_out, d_act_fp8_out, d_act_sc_out,
                    H, eps, 40000000u, tap_sd, tap_bd, tap_sb, tap_mr, tap_nt, tap_ti);
            });
        } else {
            const unsigned int wait_thr = attach_pf ? 256u : 32u;
            ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_wait_peer_flags_1thread_kernel<decltype(w)::value><<<1, wait_thr, 0, stream>>>(
                    d_ctrl, static_cast<uint64_t>(num_elems) * sizeof(float), 40000000u, 0ull, d_ds,
                    c_pf0, c_pb0, c_pf1, c_pb1);
            });
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            ep_err = ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                allow_pdl, d_ctrl, d_ds, 0ull, static_cast<const float*>(nullptr),
                d_h4_in, d_hc_post, d_hc_comb, d_next_pre_mix, d_next_norm_w,
                d_h4_out, d_out_rsqrt, d_x_out, d_act_fp8_out, d_act_sc_out,
                d_pdl_scratch, M, H, eps, stream, false, world_size_, tap_ptr);
        }
        if (ep_err != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        if (tap_ptr != nullptr && tap_ptr->consumed_out != nullptr) {
            *tap_ptr->consumed_out = true;
        }

        record_ring_pending_stream(stream);
        return true;
    }

    // DSpark 3L Body Fused Ring AllReduce + mHC-Behind-AR + Post-Update/Norm/Quant Epilogue.
    // Supports ALL M_d = 1..128, Layer-0 DEDUP_IN (`B+1 -> B*blk`), and Layer-2 `d_o_local_` confidence tap!
    // Eliminates ALL 6 `[M_d, 5120]` `d_sub_out` DRAM round-trips + hides ALL 6 mHC projections on `s_aux_`
    // behind the 6 body RoCE AllReduces with 0-ULP bit-exact parity!
    bool ring_allreduce_f32_dspark_fused_mhc(
        const ds41::runtime::Tp4CommHooks::DsparkFusedRingMhcParams& p,
        cudaStream_t stream,
        uint32_t /*seq*/,
        bool* out_executed
    ) {
        if (out_executed) *out_executed = false;
        if (!ds41::comm::ring_world_supported(world_size_) || p.M < 1 || p.M > ds41::dspark_p17f::kMaxMhcRingRows ||
            p.H != ds41::kHiddenSize || !p.d_self_f32 || !ring_direct_active() || poisoned_) {
            return true;
        }
        const size_t num_elems = static_cast<size_t>(p.M) * static_cast<size_t>(p.H);
        if (num_elems > ring_slot_max_elems_) return true;

        const ds41::comm::RingDispatchConfig rcfg = ring_dispatch_config(ds41::comm::RingArSite::Other);
        const ds41::comm::RingDispatchMode rmode =
            ds41::comm::select_ring_direct_mode(rcfg, num_elems, /*bf16_ag_exact=*/true);
        if (rmode != ds41::comm::RingDispatchMode::RING_ALLREDUCE_F32 &&
            rmode != ds41::comm::RingDispatchMode::RING_RS_F32_AG_BF16) {
            return true;
        }

        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl) {
            poisoned_ = true;
            return false;
        }

        const void*  pf_ptr0   = next_l2_pf_ptr0_;
        size_t       pf_bytes0 = next_l2_pf_bytes0_;
        const void*  pf_ptr1   = next_l2_pf_ptr1_;
        size_t       pf_bytes1 = next_l2_pf_bytes1_;
        next_l2_pf_ptr0_   = nullptr;
        next_l2_pf_bytes0_ = 0u;
        next_l2_pf_ptr1_   = nullptr;
        next_l2_pf_bytes1_ = 0u;
        if (p.l2pf.s0.valid() || p.l2pf.s1.valid()) { // DS41_DSPARK_WAIT_L2PF
            pf_ptr0   = p.l2pf.s0.ptr;
            pf_bytes0 = p.l2pf.s0.bytes;
            pf_ptr1   = p.l2pf.s1.ptr;
            pf_bytes1 = p.l2pf.s1.bytes;
        }

        const bool attach_pf =
            ring_wait_l2pf_enabled_ &&
            ((pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u));
        const void*  c_pf0 = attach_pf ? pf_ptr0   : nullptr;
        const size_t c_pb0 = attach_pf ? pf_bytes0 : 0u;
        const void*  c_pf1 = attach_pf ? pf_ptr1   : nullptr;
        const size_t c_pb1 = attach_pf ? pf_bytes1 : 0u;

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        const uint32_t flags =
            (rsbal_enabled_ ? ds41::comm::kRingFlagRsbalDualRail : ds41::comm::kRingFlagNone) |
            ds41::comm::kRingFlagInlineHint;
        const bool use_rsag = p.direct_mr_already_signaled
            ? p.direct_mr_use_rsag
            : ((rmode == ds41::comm::RingDispatchMode::RING_RS_F32_AG_BF16) && (num_elems >= ds41::comm::ring_rsag_floor(world_size_)));
        const ds41::comm::GpuDirectRingOp op = use_rsag
            ? ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND
            : ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP;

        if (out_executed) *out_executed = true;

        // 1. Stage local partial FP32 output & signal GPU-Direct Ring proxy
        //    (skipped when wo_b / MoE W2 already wrote directly to mapped TX MR & signaled NIC!)
        if (!p.direct_mr_already_signaled) {
            if (num_elems <= 15360u) {
                const unsigned int cta_threads = (num_elems > 10240u) ? 1024u : 512u;
                ds41::comm::ds41_ring_stage_and_signal_f32_kernel<<<1, cta_threads, 0, stream>>>(
                    d_ctrl, p.d_self_f32, op, static_cast<uint64_t>(num_elems), flags, d_ds);
                if (cudaGetLastError() != cudaSuccess) {
                    mark_poisoned();
                    return false;
                }
            } else {
                const int stage_blocks = std::min<int>(48, ar_grid_blocks(num_elems));
                if (d_ds) {
                    ds41::comm::ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(
                        d_ctrl, d_ds);
                    if (cudaGetLastError() != cudaSuccess) {
                        mark_poisoned();
                        return false;
                    }
                }
                ds41::comm::ds41_ring_stage_tx_f32_kernel<<<stage_blocks, 256, 0, stream>>>(
                    d_ctrl, p.d_self_f32, static_cast<uint64_t>(num_elems), d_ds);
                if (cudaGetLastError() != cudaSuccess) {
                    mark_poisoned();
                    return false;
                }
                ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
                    d_ctrl, op, static_cast<uint64_t>(num_elems), static_cast<uint32_t>(sizeof(float)), flags, d_ds);
                if (cudaGetLastError() != cudaSuccess) {
                    mark_poisoned();
                    return false;
                }
            }
        }

        // 2. Launch DSpark mHC projection on `s_aux_` RIGHT AFTER TX signal (100% hidden behind RoCE wire!)
        if (p.after_stage_cb) {
            if (!p.after_stage_cb(stream)) {
                mark_poisoned();
                return false;
            }
        }

        // 3. 1-CTA NIC wait on `stream` (leaves 47 SMs completely free for `s_aux_` mHC projection!)
        const unsigned int wait_thr = attach_pf ? 256u : 32u;
        if (use_rsag) {
            launch_ring_wait_bf16ag(d_ctrl, d_ds, num_elems, ds41::comm::RingArSite::Other, stream, attach_pf, c_pf0, c_pb0, c_pf1, c_pb1);
        } else {
            ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_wait_peer_flags_1thread_kernel<decltype(w)::value><<<1, wait_thr, 0, stream>>>(
                    d_ctrl, static_cast<uint64_t>(num_elems) * sizeof(float), 40000000u, 0ull, d_ds,
                    c_pf0, c_pb0, c_pf1, c_pb1);
            });
        }
        if (cudaGetLastError() != cudaSuccess) {
            mark_poisoned();
            return false;
        }

        // 4. Sync `s_aux_` mHC completion before consuming `d_hc_post / d_hc_comb / d_next_pre_mix`
        if (p.after_wait_cb) {
            if (!p.after_wait_cb(stream)) {
                mark_poisoned();
                return false;
            }
        }

        // 5. Fused Ring Reduce4 / BF16-AG Unpack + DSpark mHC Post-Update + RMSNorm + MXFP8 Quant!
        const cudaError_t ep_err = ds41::dspark_p17f::launch_dspark_ring_fused_mhc_epilogue(
            use_rsag,
            d_ctrl, d_ds, 0ull, static_cast<const float*>(nullptr),
            p.d_h4_in, p.d_hc_post, p.d_hc_comb, p.d_next_pre_mix,
            p.d_next_norm_w, p.next_norm_dtype,
            p.d_h4_out, p.d_out_rsqrt, p.d_x_out,
            p.d_act_fp8_out, p.d_act_sc_out, p.d_x_pre_out,
            p.M, p.B, p.blk, p.H, p.eps,
            p.dedup_in, p.write_fp8, p.write_x_pre, stream, world_size_);
        if (ep_err != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            mark_poisoned();
            return false;
        }

        record_ring_pending_stream(stream);
        return true;
    }

    // Native 4-Wave Cut-Through Wormhole RoCE Begin/Finish Hooks (0-ULP, CUDA-Graph safe!).
    bool ring_wormhole_begin_op(int M, bool high_m_rsag, bool use_pdl, cudaStream_t stream) {
        if (world_size_ != 4 || M <= 0 || M > ds41::wormhole::kWormholeHighMMaxM) return false;
        if (static_cast<size_t>(M) * ds41::wormhole::kWormholeHiddenSize > ring_max_elems_) return false;
        if (poisoned_ || !ring_direct_active() || !ring_proxy_.direct_mr_active() || !wormhole_roce_enabled_) {
            return false;
        }
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }
        const uint32_t flags =
            (rsbal_enabled_ ? ds41::comm::kRingFlagRsbalDualRail : ds41::comm::kRingFlagNone) |
            ds41::comm::kRingFlagInlineHint;
        const ds41::comm::GpuDirectRingOp op = high_m_rsag
            ? ds41::comm::GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16
            : ds41::comm::GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR;
        ds41::wormhole::launch_ring_wormhole_begin_op(d_ctrl, d_ds, op, M, flags, stream, use_pdl);
        record_ring_pending_stream(stream);
        if (cudaGetLastError() != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        return true;
    }

    bool ring_wormhole_finish_allreduce_f32(float* d_out_f32, int M, bool /*high_m_rsag*/, cudaStream_t stream) {
        if (world_size_ != 4 || M <= 0 || !d_out_f32) return false;
        if (poisoned_ || !ring_direct_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }
        const void*  pf_ptr0   = next_l2_pf_ptr0_;
        const size_t pf_bytes0 = next_l2_pf_bytes0_;
        const void*  pf_ptr1   = next_l2_pf_ptr1_;
        const size_t pf_bytes1 = next_l2_pf_bytes1_;
        next_l2_pf_ptr0_   = nullptr;
        next_l2_pf_bytes0_ = 0u;
        next_l2_pf_ptr1_   = nullptr;
        next_l2_pf_bytes1_ = 0u;

        const bool attach_pf =
            ring_wait_l2pf_enabled_ &&
            ((pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u));
        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        // All 4 Wormhole waves are already in flight on the NIC -> run deferred mHC FIRST!
        if (next_ar_overlap_fn_) {
            auto ar_overlap_fn = std::move(next_ar_overlap_fn_);
            next_ar_overlap_fn_ = nullptr;
            if (!ar_overlap_fn(stream)) {
                mark_poisoned();
                return false;
            }
        }

        const cudaError_t wh_err = ds41::wormhole::launch_ring_wormhole_wait_and_unpack(
            d_ctrl, d_ds, /*out_bf16=*/nullptr, d_out_f32, M, stream, 0ull,
            /*use_pdl=*/(M <= ds41::pdl_epilogue::kPdlMaxM),
            attach_pf ? pf_ptr0 : nullptr, attach_pf ? pf_bytes0 : 0u,
            attach_pf ? pf_ptr1 : nullptr, attach_pf ? pf_bytes1 : 0u);
        record_ring_pending_stream(stream);
        if (wh_err != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        return true;
    }

    bool ring_wormhole_finish_fused_mhc_epilogue(
        const __nv_bfloat16* d_h4_in,
        const float* d_hc_post,
        const float* d_hc_comb,
        const float* d_next_pre_mix,
        const __nv_bfloat16* d_next_norm_w,
        __nv_bfloat16* d_h4_out,
        float* d_out_rsqrt,
        __nv_bfloat16* d_x_out,
        uint8_t* d_act_fp8_out,
        uint8_t* d_act_sc_out,
        ds41::pdl_epilogue::PdlEpilogueScratch* d_pdl_scratch,
        int M, int H, float eps,
        bool high_m_rsag,
        cudaStream_t stream
    ) {
        if (!pdl_epilogue_enabled_ || world_size_ != 4 ||
            !ds41::pdl_epilogue::fused_epilogue_enabled_for_m_wide(M, ds41::pdl_epilogue::kFusedEpilogueWideMaxM) ||
            H != ds41::kHiddenSize || !ring_direct_active() || poisoned_) {
            return false;
        }
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }

        const void*  pf_ptr0   = next_l2_pf_ptr0_;
        const size_t pf_bytes0 = next_l2_pf_bytes0_;
        const void*  pf_ptr1   = next_l2_pf_ptr1_;
        const size_t pf_bytes1 = next_l2_pf_bytes1_;
        next_l2_pf_ptr0_   = nullptr;
        next_l2_pf_bytes0_ = 0u;
        next_l2_pf_ptr1_   = nullptr;
        next_l2_pf_bytes1_ = 0u;

        const bool attach_pf =
            ring_wait_l2pf_enabled_ &&
            ((pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u));
        const void*  c_pf0 = attach_pf ? pf_ptr0   : nullptr;
        const size_t c_pb0 = attach_pf ? pf_bytes0 : 0u;
        const void*  c_pf1 = attach_pf ? pf_ptr1   : nullptr;
        const size_t c_pb1 = attach_pf ? pf_bytes1 : 0u;

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        // All 4 Wormhole waves are already in flight on the NIC -> run deferred mHC FIRST,
        // before wait_waves (+ L2PF) + fused mHC epilogue read `d_hc_post_`/`d_hc_comb_`/`d_pre_mix_*`!
        if (next_ar_overlap_fn_) {
            auto ar_overlap_fn = std::move(next_ar_overlap_fn_);
            next_ar_overlap_fn_ = nullptr;
            if (!ar_overlap_fn(stream)) {
                mark_poisoned();
                return false;
            }
        }

        const ds41::mhc_behind_ar::FusedMhcTapTarget fused_tap = next_fused_mhc_tap_;
        next_fused_mhc_tap_ = {};
        const ds41::mhc_behind_ar::FusedMhcTapTarget* tap_ptr = fused_tap.active() ? &fused_tap : nullptr;
        const bool use_pdl = ds41::pdl_epilogue::pdl_enabled_for_m(M);
        cudaError_t ep_err = cudaSuccess;
        if (high_m_rsag) {
            const unsigned int wait_thr = attach_pf ? 256u : 32u;
            cudaError_t werr = cudaSuccess;
            if (use_pdl) {
                werr = ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
                    dim3(1u), dim3(wait_thr), 0u, stream,
                    ds41::wormhole::ds41_ring_wormhole_wait_waves_1warp_kernel<true>,
                    d_ctrl, d_ds, 0ull, 40000000u, c_pf0, c_pb0, c_pf1, c_pb1);
            } else {
                ds41::wormhole::ds41_ring_wormhole_wait_waves_1warp_kernel<false><<<1u, wait_thr, 0u, stream>>>(
                    d_ctrl, d_ds, 0ull, 40000000u, c_pf0, c_pb0, c_pf1, c_pb1);
            }
            if (werr != cudaSuccess || cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            // At 17..32 rows the wait above stays a full dependency. Only what follows the epilogue may start early.
            ep_err = ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                use_pdl, d_ctrl, d_ds, 0ull,
                d_h4_in, d_hc_post, d_hc_comb, d_next_pre_mix, d_next_norm_w,
                d_h4_out, d_out_rsqrt, d_x_out, d_act_fp8_out, d_act_sc_out,
                d_pdl_scratch, M, H, eps, stream, /*wormhole_subq=*/true, /*wormhole_2wave=*/false,
                /*stripe_tail=*/false, /*world=*/4, /*pre_start=*/ds41::decode_fused::router_pre_start(M), tap_ptr);
        } else if (M == 1 && !attach_pf) {
            // Single-CTA fused 4-wave wait + prefetch(h4_in, next_norm_w) + reduce4 + mHC + RMSNorm + MXFP8!
            const int32_t* tap_sd = tap_ptr ? tap_ptr->slot_dst : nullptr;
            auto* tap_bd = tap_ptr ? static_cast<__nv_bfloat16*>(tap_ptr->batch_taps) : nullptr;
            auto* tap_sb = tap_ptr ? static_cast<__nv_bfloat16*>(tap_ptr->slot_taps) : nullptr;
            const int tap_mr = tap_ptr ? tap_ptr->max_tap_rows : 0;
            const int tap_nt = tap_ptr ? tap_ptr->num_taps : 0;
            const int tap_ti = tap_ptr ? tap_ptr->tap_idx : 0;
            ep_err = ds41::pdl_epilogue::launch_pdl_kernel<true>(
                dim3(1u), dim3(256u), 0u, stream,
                ds41::pdl_epilogue::ds41_ring_wait_reduce4_f32_fused_mhc_1cta_kernel<true, true>,
                d_ctrl, d_ds, 0ull, static_cast<const float*>(nullptr),
                d_h4_in, d_hc_post, d_hc_comb, d_next_pre_mix, d_next_norm_w,
                d_h4_out, d_out_rsqrt, d_x_out, d_act_fp8_out, d_act_sc_out,
                H, eps, 40000000u, tap_sd, tap_bd, tap_sb, tap_mr, tap_nt, tap_ti);
        } else {
            const unsigned int wait_thr = attach_pf ? 256u : 32u;
            cudaError_t werr = cudaSuccess;
            if (use_pdl) {
                werr = ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
                    dim3(1u), dim3(wait_thr), 0u, stream,
                    ds41::wormhole::ds41_ring_wormhole_wait_waves_1warp_kernel<true>,
                    d_ctrl, d_ds, 0ull, 40000000u, c_pf0, c_pb0, c_pf1, c_pb1);
            } else {
                ds41::wormhole::ds41_ring_wormhole_wait_waves_1warp_kernel<false><<<1u, wait_thr, 0u, stream>>>(
                    d_ctrl, d_ds, 0ull, 40000000u, c_pf0, c_pb0, c_pf1, c_pb1);
            }
            if (werr != cudaSuccess || cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            ep_err = ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                use_pdl, d_ctrl, d_ds, 0ull, static_cast<const float*>(nullptr),
                d_h4_in, d_hc_post, d_hc_comb, d_next_pre_mix, d_next_norm_w,
                d_h4_out, d_out_rsqrt, d_x_out, d_act_fp8_out, d_act_sc_out,
                d_pdl_scratch, M, H, eps, stream, /*wormhole_wave_major=*/true, /*world=*/4, tap_ptr);
        }
        record_ring_pending_stream(stream);
        if ((ep_err != cudaSuccess) || (cudaGetLastError() != cudaSuccess)) {
            mark_poisoned();
            return false;
        }
        if (tap_ptr != nullptr && tap_ptr->consumed_out != nullptr) {
            *tap_ptr->consumed_out = true;
        }
        return true;
    }

#if defined(DS41_RING_HAS_DECODE_DIRECT_MR)
    // Pass 17D-A/B/C: Direct-MR 1-Wave (`wo_b`, `LPT-1K`), 2-Wave LPT-1K Wormhole, and Direct-MR QKV AG!
    bool ring_direct_mr_select_op(
        size_t num_elems,
        bool bf16_ag_exact,
        ds41::comm::RingArSite site,
        uint32_t& out_op,
        uint32_t& out_flags
    ) const noexcept {
        if (!ds41::comm::ring_world_supported(world_size_) || num_elems == 0u || num_elems > ring_slot_max_elems_) return false;
        if (poisoned_ || !ring_direct_active() || !ring_proxy_.direct_mr_active() ||
            !decode_direct_mr_enabled_) {
            return false;
        }
        const ds41::comm::RingDispatchConfig rcfg = ring_dispatch_config(site);
        const ds41::comm::RingDispatchMode rmode =
            ds41::comm::select_ring_direct_mode(rcfg, num_elems, bf16_ag_exact);
        if (rmode != ds41::comm::RingDispatchMode::RING_ALLREDUCE_F32 &&
            rmode != ds41::comm::RingDispatchMode::RING_RS_F32_AG_BF16) {
            return false;
        }
        const bool use_rsag = (rmode == ds41::comm::RingDispatchMode::RING_RS_F32_AG_BF16) && (num_elems >= ds41::comm::ring_rsag_floor(world_size_));
        out_op = static_cast<uint32_t>(
            use_rsag ? ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND
                     : ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP);
        out_flags =
            (rsbal_enabled_ ? ds41::comm::kRingFlagRsbalDualRail : ds41::comm::kRingFlagNone) |
            ds41::comm::kRingFlagInlineHint;
        return true;
    }

    bool ring_direct_mr_finish_allreduce_f32(
        float* d_out_f32,
        size_t num_elems,
        bool use_rsag,
        ds41::comm::RingArSite site,
        cudaStream_t stream,
        bool mesh3_2wave = false // the op was MESH3_2WAVE_F32_1HOP
    ) {
        if (!ds41::comm::ring_world_supported(world_size_) || num_elems == 0u || num_elems > ring_slot_max_elems_ || !d_out_f32) return false;
        if (poisoned_ || !ring_direct_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }

        const void*  pf_ptr0   = next_l2_pf_ptr0_;
        const size_t pf_bytes0 = next_l2_pf_bytes0_;
        const void*  pf_ptr1   = next_l2_pf_ptr1_;
        const size_t pf_bytes1 = next_l2_pf_bytes1_;
        next_l2_pf_ptr0_   = nullptr;
        next_l2_pf_bytes0_ = 0u;
        next_l2_pf_ptr1_   = nullptr;
        next_l2_pf_bytes1_ = 0u;
        const ds41::early_work::PfSpan pf_third = std::exchange(next_l2_pf_third_, {});

        const bool attach_pf =
            ring_wait_l2pf_enabled_ &&
            ((pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u));
        const void*  c_pf0 = attach_pf ? pf_ptr0   : nullptr;
        const size_t c_pb0 = attach_pf ? pf_bytes0 : 0u;
        const void*  c_pf1 = attach_pf ? pf_ptr1   : nullptr;
        const size_t c_pb1 = attach_pf ? pf_bytes1 : 0u;
        const ds41::early_work::PfSpan c_pf2 = attach_pf ? pf_third : ds41::early_work::PfSpan{};

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        // Run deferred mHC projection FIRST in the Direct-MR AR flight window!
        std::function<bool(cudaStream_t)> ar_overlap_fn = std::move(next_ar_overlap_fn_);
        next_ar_overlap_fn_ = nullptr;
        if (ar_overlap_fn) {
            const bool overlap_ok = ar_overlap_fn(stream);
            ar_overlap_fn = nullptr;
            if (!overlap_ok) {
                mark_poisoned();
                return false;
            }
        }

        if (use_rsag) {
            const unsigned int wait_blocks = static_cast<unsigned int>(
                std::min<size_t>(48u, std::max<size_t>(1u, (((num_elems + 7u) >> 3) + 255u) / 256u)));
            launch_ring_wait_bf16ag(d_ctrl, d_ds, num_elems, site, stream, attach_pf, c_pf0, c_pb0, c_pf1, c_pb1, c_pf2);
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_unpack_bf16ag_vec_kernel<decltype(w)::value><<<wait_blocks, 256, 0, stream>>>(
                    d_ctrl, d_out_f32, nullptr, static_cast<uint64_t>(num_elems), 0ull, d_ds);
            });
        } else if (ds41::comm::ring_use_1cta_f32_reduce(num_elems, ring_1cta_policy_) && !mesh3_2wave) {
            ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_wait_and_reduce4_f32_1cta_kernel<decltype(w)::value><<<1, 512, 0, stream>>>(
                    d_ctrl, d_out_f32, nullptr, static_cast<uint64_t>(num_elems), 40000000u, 0ull, d_ds, nullptr,
                    c_pf0, c_pb0, c_pf1, c_pb1);
            });
        } else {
            const unsigned int wait_blocks = static_cast<unsigned int>(
                std::min<size_t>(48u, std::max<size_t>(1u, (((num_elems + 3u) >> 2) + 255u) / 256u)));
            const unsigned int wait_thr = attach_pf ? 256u : 32u;
            ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_wait_peer_flags_1thread_kernel<decltype(w)::value><<<1, wait_thr, 0, stream>>>(
                    d_ctrl, static_cast<uint64_t>(num_elems) * sizeof(float), 40000000u, 0ull, d_ds,
                    c_pf0, c_pb0, c_pf1, c_pb1, c_pf2);
            });
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            if (mesh3_2wave) {
                if (ds41::tp3_moe_2wave::launch_reduce_f32(
                        d_ds, d_out_f32, static_cast<int>(num_elems / ds41::kHiddenSize), stream) != cudaSuccess) {
                    mark_poisoned();
                    return false;
                }
            } else ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_reduce4_f32_vec_kernel<decltype(w)::value><<<wait_blocks, 256, 0, stream>>>(
                    d_ctrl, d_out_f32, nullptr, static_cast<uint64_t>(num_elems), 0ull, d_ds, nullptr);
            });
        }
        if (cudaGetLastError() != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        record_ring_pending_stream(stream);
        return true;
    }

    bool ring_direct_mr_finish_fused_mhc_epilogue(
        const __nv_bfloat16* d_h4_in,
        const float* d_hc_post,
        const float* d_hc_comb,
        const float* d_next_pre_mix,
        const __nv_bfloat16* d_next_norm_w,
        __nv_bfloat16* d_h4_out,
        float* d_out_rsqrt,
        __nv_bfloat16* d_x_out,
        uint8_t* d_act_fp8_out,
        uint8_t* d_act_sc_out,
        ds41::pdl_epilogue::PdlEpilogueScratch* d_pdl_scratch,
        int M, int H, float eps,
        bool use_rsag,
        ds41::comm::RingArSite site,
        cudaStream_t stream,
        bool mesh3_2wave = false // the op was MESH3_2WAVE_F32_1HOP
    ) {
        const int fused_wide_cap = tp_policy_.wide_mhc_epilogue
            ? ds41::pdl_epilogue::kFusedEpilogueWideMaxM
            : ds41::pdl_epilogue::kFusedEpilogueMaxM;
        if (!pdl_epilogue_enabled_ || !ds41::comm::ring_world_supported(world_size_) ||
            !ds41::pdl_epilogue::fused_epilogue_enabled_for_m_wide(M, fused_wide_cap) ||
            H != ds41::kHiddenSize || !ring_direct_active() || poisoned_) {
            return false;
        }
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }

        const void*  pf_ptr0   = next_l2_pf_ptr0_;
        const size_t pf_bytes0 = next_l2_pf_bytes0_;
        const void*  pf_ptr1   = next_l2_pf_ptr1_;
        const size_t pf_bytes1 = next_l2_pf_bytes1_;
        next_l2_pf_ptr0_   = nullptr;
        next_l2_pf_bytes0_ = 0u;
        next_l2_pf_ptr1_   = nullptr;
        next_l2_pf_bytes1_ = 0u;
        const ds41::early_work::PfSpan pf_third = std::exchange(next_l2_pf_third_, {});

        const bool attach_pf =
            ring_wait_l2pf_enabled_ &&
            ((pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u));
        const void*  c_pf0 = attach_pf ? pf_ptr0   : nullptr;
        const size_t c_pb0 = attach_pf ? pf_bytes0 : 0u;
        const void*  c_pf1 = attach_pf ? pf_ptr1   : nullptr;
        const size_t c_pb1 = attach_pf ? pf_bytes1 : 0u;
        const ds41::early_work::PfSpan c_pf2 = attach_pf ? pf_third : ds41::early_work::PfSpan{};

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        // Run deferred mHC projection FIRST in the Direct-MR fused epilogue AR flight window!
        std::function<bool(cudaStream_t)> ar_overlap_fn = std::move(next_ar_overlap_fn_);
        next_ar_overlap_fn_ = nullptr;
        if (ar_overlap_fn) {
            const bool overlap_ok = ar_overlap_fn(stream);
            ar_overlap_fn = nullptr;
            if (!overlap_ok) {
                mark_poisoned();
                return false;
            }
        }

        const ds41::mhc_behind_ar::FusedMhcTapTarget fused_tap = next_fused_mhc_tap_;
        next_fused_mhc_tap_ = {};
        const ds41::mhc_behind_ar::FusedMhcTapTarget* tap_ptr = fused_tap.active() ? &fused_tap : nullptr;
        const size_t num_elems = static_cast<size_t>(M) * static_cast<size_t>(H);
        const bool allow_pdl = ds41::pdl_epilogue::pdl_enabled_for_m(M);
        cudaError_t ep_err = cudaSuccess;
        if (use_rsag) {
            launch_ring_wait_bf16ag(d_ctrl, d_ds, num_elems, site, stream, attach_pf, c_pf0, c_pb0, c_pf1, c_pb1, c_pf2);
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            ep_err = ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                allow_pdl, d_ctrl, d_ds, 0ull,
                d_h4_in, d_hc_post, d_hc_comb, d_next_pre_mix, d_next_norm_w,
                d_h4_out, d_out_rsqrt, d_x_out, d_act_fp8_out, d_act_sc_out,
                d_pdl_scratch, M, H, eps, stream, false, false, false, world_size_, false, tap_ptr);
        } else if (M == 1 && !attach_pf) {
            const int32_t* tap_sd = tap_ptr ? tap_ptr->slot_dst : nullptr;
            auto* tap_bd = tap_ptr ? static_cast<__nv_bfloat16*>(tap_ptr->batch_taps) : nullptr;
            auto* tap_sb = tap_ptr ? static_cast<__nv_bfloat16*>(tap_ptr->slot_taps) : nullptr;
            const int tap_mr = tap_ptr ? tap_ptr->max_tap_rows : 0;
            const int tap_nt = tap_ptr ? tap_ptr->num_taps : 0;
            const int tap_ti = tap_ptr ? tap_ptr->tap_idx : 0;
            ep_err = ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                return ds41::pdl_epilogue::launch_pdl_kernel<true>(
                    dim3(1u), dim3(256u), 0u, stream,
                    ds41::pdl_epilogue::ds41_ring_wait_reduce4_f32_fused_mhc_1cta_kernel<true, false, decltype(w)::value>,
                    d_ctrl, d_ds, 0ull, static_cast<const float*>(nullptr),
                    d_h4_in, d_hc_post, d_hc_comb, d_next_pre_mix, d_next_norm_w,
                    d_h4_out, d_out_rsqrt, d_x_out, d_act_fp8_out, d_act_sc_out,
                    H, eps, 40000000u, tap_sd, tap_bd, tap_sb, tap_mr, tap_nt, tap_ti);
            });
        } else {
            const unsigned int wait_thr = attach_pf ? 256u : 32u;
            ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_wait_peer_flags_1thread_kernel<decltype(w)::value><<<1, wait_thr, 0, stream>>>(
                    d_ctrl, static_cast<uint64_t>(num_elems) * sizeof(float), 40000000u, 0ull, d_ds,
                    c_pf0, c_pb0, c_pf1, c_pb1, c_pf2);
            });
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            ep_err = ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                allow_pdl, d_ctrl, d_ds, 0ull, static_cast<const float*>(nullptr),
                d_h4_in, d_hc_post, d_hc_comb, d_next_pre_mix, d_next_norm_w,
                d_h4_out, d_out_rsqrt, d_x_out, d_act_fp8_out, d_act_sc_out,
                d_pdl_scratch, M, H, eps, stream, /*wormhole_wave_major=*/mesh3_2wave, world_size_, tap_ptr);
        }
        if (ep_err != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        if (tap_ptr != nullptr && tap_ptr->consumed_out != nullptr) {
            *tap_ptr->consumed_out = true;
        }
        record_ring_pending_stream(stream);
        return true;
    }

    bool ring_wormhole_2wave_finish_allreduce_f32(float* d_out_f32, int M, cudaStream_t stream) {
        if (world_size_ != 4 || M <= 0 || !d_out_f32) return false;
        if (poisoned_ || !ring_direct_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }

        const void*  pf_ptr0   = next_l2_pf_ptr0_;
        const size_t pf_bytes0 = next_l2_pf_bytes0_;
        const void*  pf_ptr1   = next_l2_pf_ptr1_;
        const size_t pf_bytes1 = next_l2_pf_bytes1_;
        next_l2_pf_ptr0_   = nullptr;
        next_l2_pf_bytes0_ = 0u;
        next_l2_pf_ptr1_   = nullptr;
        next_l2_pf_bytes1_ = 0u;

        const bool attach_pf =
            ring_wait_l2pf_enabled_ &&
            ((pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u));
        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        // Run deferred mHC projection FIRST in the 2-Wave Wormhole AR flight window!
        std::function<bool(cudaStream_t)> ar_overlap_fn = std::move(next_ar_overlap_fn_);
        next_ar_overlap_fn_ = nullptr;
        if (ar_overlap_fn) {
            const bool overlap_ok = ar_overlap_fn(stream);
            ar_overlap_fn = nullptr;
            if (!overlap_ok) {
                mark_poisoned();
                return false;
            }
        }

        // The stripe follows RedAsync's join event: its wait takes a full stream dependency, like
        // the one-wave wait. Runtime uses w0_cols = 3840 for exactly these rows.
        // DS41_DECODE_M32_FAST bit 8 runs RedAsync at 9..32 rows, so the same holds there.
        const bool stripe  = ds41::wormhole::c1_rdma_stripe_rows(M, ds41::wormhole::c1_rdma_stripe_env());
        const bool pdl_row = M <= ds41::pdl_epilogue::kPdlMaxM;
        const bool use_pdl = !stripe && pdl_row && !ds41::m32_fast::moe_redasync_on(ds41::m32_fast::mask(), M);
        uint32_t post_ns = 0u;
        const auto post = take_l2_post(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, attach_pf, pdl_row || stripe, post_ns);
        cudaError_t wh_err = cudaSuccess;
        if (ds41::l2pf_windows::pf_total_iters(post) > 0u) {
            wh_err = ds41::wormhole::launch_ring_wormhole_2wave_wait_and_unpack(
                d_ctrl, d_ds, /*out_bf16=*/nullptr, d_out_f32, M, stream, 0ull, /*use_pdl=*/false,
                post.ptr[0], post.bytes[0], post.ptr[1], post.bytes[1], d_l2_post_cursor_,
                [&] { fork_l2_post(post, post_ns, stream); });
        } else {
            wh_err = ds41::wormhole::launch_ring_wormhole_2wave_wait_and_unpack(
                d_ctrl, d_ds, /*out_bf16=*/nullptr, d_out_f32, M, stream, 0ull, use_pdl,
                attach_pf ? pf_ptr0 : nullptr, attach_pf ? pf_bytes0 : 0u,
                attach_pf ? pf_ptr1 : nullptr, attach_pf ? pf_bytes1 : 0u,
                /*pf_cursor=*/nullptr, /*after_wait=*/nullptr, stripe);
        }
        record_ring_pending_stream(stream);
        if (wh_err != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        return true;
    }

    bool ring_wormhole_2wave_finish_fused_mhc_epilogue(
        const __nv_bfloat16* d_h4_in,
        const float* d_hc_post,
        const float* d_hc_comb,
        const float* d_next_pre_mix,
        const __nv_bfloat16* d_next_norm_w,
        __nv_bfloat16* d_h4_out,
        float* d_out_rsqrt,
        __nv_bfloat16* d_x_out,
        uint8_t* d_act_fp8_out,
        uint8_t* d_act_sc_out,
        ds41::pdl_epilogue::PdlEpilogueScratch* d_pdl_scratch,
        int M, int H, float eps,
        cudaStream_t stream
    ) {
        if (!pdl_epilogue_enabled_ || world_size_ != 4 ||
            !ds41::pdl_epilogue::fused_epilogue_enabled_for_m(M) ||
            H != ds41::kHiddenSize || !ring_direct_active() || poisoned_) {
            return false;
        }
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }

        const void*  pf_ptr0   = next_l2_pf_ptr0_;
        const size_t pf_bytes0 = next_l2_pf_bytes0_;
        const void*  pf_ptr1   = next_l2_pf_ptr1_;
        const size_t pf_bytes1 = next_l2_pf_bytes1_;
        next_l2_pf_ptr0_   = nullptr;
        next_l2_pf_bytes0_ = 0u;
        next_l2_pf_ptr1_   = nullptr;
        next_l2_pf_bytes1_ = 0u;

        const bool attach_pf =
            ring_wait_l2pf_enabled_ &&
            ((pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u));
        const void*  c_pf0 = attach_pf ? pf_ptr0   : nullptr;
        const size_t c_pb0 = attach_pf ? pf_bytes0 : 0u;
        const void*  c_pf1 = attach_pf ? pf_ptr1   : nullptr;
        const size_t c_pb1 = attach_pf ? pf_bytes1 : 0u;

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        // Run deferred mHC projection FIRST in the 2-Wave Wormhole fused epilogue AR flight window!
        std::function<bool(cudaStream_t)> ar_overlap_fn = std::move(next_ar_overlap_fn_);
        next_ar_overlap_fn_ = nullptr;
        if (ar_overlap_fn) {
            const bool overlap_ok = ar_overlap_fn(stream);
            ar_overlap_fn = nullptr;
            if (!overlap_ok) {
                mark_poisoned();
                return false;
            }
        }

        const bool use_pdl = ds41::pdl_epilogue::pdl_enabled_for_m(M);
        uint32_t post_ns = 0u;
        const auto post = take_l2_post(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, attach_pf, use_pdl, post_ns);
        const unsigned int wait_thr = attach_pf ? 256u : 32u;
        const bool stripe = ds41::wormhole::c1_rdma_stripe_rows(M, ds41::wormhole::c1_rdma_stripe_env());
        // After RedAsync at 9..32 rows (DS41_DECODE_M32_FAST bit 8) as well. The epilogue still
        // overlaps the wait, so that wait keeps its launch_dependents.
        const bool after_join = ds41::m32_fast::moe_redasync_on(ds41::m32_fast::mask(), M);
        cudaError_t werr = cudaSuccess;
        if (use_pdl && !stripe && after_join) {
            ds41::wormhole::ds41_ring_wormhole_2wave_wait_1warp_kernel<true><<<1u, wait_thr, 0u, stream>>>(
                d_ctrl, d_ds, 0ull, 40000000u, c_pf0, c_pb0, c_pf1, c_pb1);
        } else if (use_pdl && !stripe) { // the stripe's wait follows RedAsync's join event: full dependency
            werr = ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
                dim3(1u), dim3(wait_thr), 0u, stream,
                ds41::wormhole::ds41_ring_wormhole_2wave_wait_1warp_kernel<true>,
                d_ctrl, d_ds, 0ull, 40000000u, c_pf0, c_pb0, c_pf1, c_pb1,
                static_cast<ds41::l2pf_windows::PostCursor*>(nullptr));
        } else if (ds41::l2pf_windows::pf_total_iters(post) > 0u) {
            ds41::wormhole::ds41_ring_wormhole_2wave_wait_1warp_kernel<false><<<1u, 256u, 0u, stream>>>(
                d_ctrl, d_ds, 0ull, 40000000u, post.ptr[0], post.bytes[0], post.ptr[1], post.bytes[1],
                d_l2_post_cursor_);
            werr = cudaGetLastError();
            if (werr == cudaSuccess) {
                fork_l2_post(post, post_ns, stream);
            }
        } else {
            ds41::wormhole::ds41_ring_wormhole_2wave_wait_1warp_kernel<false><<<1u, wait_thr, 0u, stream>>>(
                d_ctrl, d_ds, 0ull, 40000000u, c_pf0, c_pb0, c_pf1, c_pb1);
        }
        if (werr != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        const ds41::mhc_behind_ar::FusedMhcTapTarget fused_tap = next_fused_mhc_tap_;
        next_fused_mhc_tap_ = {};
        const ds41::mhc_behind_ar::FusedMhcTapTarget* tap_ptr = fused_tap.active() ? &fused_tap : nullptr;
        const cudaError_t ep_err = ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
            use_pdl, d_ctrl, d_ds, 0ull,
            d_h4_in, d_hc_post, d_hc_comb, d_next_pre_mix, d_next_norm_w,
            d_h4_out, d_out_rsqrt, d_x_out, d_act_fp8_out, d_act_sc_out,
            d_pdl_scratch, M, H, eps, stream, /*wormhole_subq=*/false, /*wormhole_2wave=*/true, stripe,
            /*world=*/4, /*pre_start=*/false, tap_ptr);
        record_ring_pending_stream(stream);
        if (ep_err != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        if (tap_ptr != nullptr && tap_ptr->consumed_out != nullptr) {
            *tap_ptr->consumed_out = true;
        }
        return true;
    }

    bool ring_direct_mr_wait_allgather_bf16(size_t elems_per_rank, cudaStream_t stream,
                                            const void* pf_ptr = nullptr, size_t pf_bytes = 0u) {
        if (elems_per_rank == 0u) return true;
        if (!ds41::comm::ring_world_supported(world_size_) || poisoned_ || !ring_direct_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        const size_t slot_cap_bf16 = std::min(kRingSlotTxBytes, kRingSlotRxBytes) / sizeof(uint16_t);
        if (elems_per_rank > slot_cap_bf16) return false;
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }
        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        // DS41_L2PF_WINDOWS bit 1: warps 1..7 prefetch the span while warp 0 polls, and all
        // exit as soon as the gather lands (same multi-warp path as the AR waits). Hints only.
        const bool attach_pf = ring_wait_l2pf_enabled_ && pf_ptr != nullptr && pf_bytes > 0u;
        ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
            ds41::comm::ds41_ring_wait_peer_flags_1thread_kernel<decltype(w)::value><<<1, attach_pf ? 256u : 32u, 0, stream>>>(
                d_ctrl, static_cast<uint64_t>(elems_per_rank) * sizeof(uint16_t), 40000000u, 0ull, d_ds,
                attach_pf ? pf_ptr : nullptr, attach_pf ? pf_bytes : 0u);
        });
        record_ring_pending_stream(stream);
        if (cudaGetLastError() != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        return true;
    }

    bool ring_direct_mr_finish_allgather_bf16(
        __nv_bfloat16* d_out_all,
        size_t elems_per_rank,
        cudaStream_t stream
    ) {
        if (elems_per_rank == 0u) return true;
        if (!ds41::comm::ring_world_supported(world_size_) || !d_out_all || poisoned_ || !ring_direct_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        const size_t slot_cap_bf16 = std::min(kRingSlotTxBytes, kRingSlotRxBytes) / sizeof(uint16_t);
        if (elems_per_rank > slot_cap_bf16) return false;
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }
        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        if (ds41::comm::ring_use_1cta_bf16_ag(elems_per_rank, ring_1cta_policy_)) {
            ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernel<decltype(w)::value><<<1, 512, 0, stream>>>(
                    d_ctrl, d_out_all,
                    static_cast<uint64_t>(elems_per_rank),
                    static_cast<uint64_t>(elems_per_rank),
                    1ull, 0ull, 40000000u, 0ull, d_ds);
            });
        } else {
            const size_t W = static_cast<size_t>(world_size_);
            const size_t work = ((elems_per_rank & 7u) == 0u) ? ((W * elems_per_rank) >> 3) : (W * elems_per_rank);
            const unsigned int wait_blocks = static_cast<unsigned int>(
                std::min<size_t>(48u, std::max<size_t>(1u, (work + 255u) / 256u)));
            ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_wait_peer_flags_1thread_kernel<decltype(w)::value><<<1, 32, 0, stream>>>(
                    d_ctrl, static_cast<uint64_t>(elems_per_rank) * sizeof(uint16_t), 40000000u, 0ull, d_ds);
            });
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_unpack_allgather_bf16_vec_kernel<decltype(w)::value><<<wait_blocks, 256, 0, stream>>>(
                    d_ctrl, d_out_all,
                    static_cast<uint64_t>(elems_per_rank),
                    static_cast<uint64_t>(elems_per_rank),
                    1ull, 0ull, 0ull, d_ds);
            });
        }
        if (cudaGetLastError() != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        record_ring_pending_stream(stream);
        return true;
    }
#endif

    // 100% Async Non-Blocking GPU-Polled Prefill FP32 ReduceScatter -> RNE BF16!
    //   - ZERO `cudaStreamSynchronize(stream)` on the main CPU thread!
    //   - Automatically caps stage/reduce grid blocks to `DS41_W2_COMM_BLOCKS` (default 4) when
    //     invoked on a secondary stream (`stream != main_stream_`, i.e. 4-band W2 overlap ->
    //     100% overlap alongside 44-SM W2!), keeping full 32 blocks on `main_stream_`!
    //   - Uses 2-stage 3-slot software pipelining (`seq_lag=1`) across 8 MiB ring slots when
    //     `num_chunks >= 2` so GPU stages chunk `i+1` while NIC transfers chunk `i` and reduces
    //     chunk `i` while NIC transfers chunk `i+1`!
    bool ring_reducescatter_f32_to_bf16(
        const float* d_in, uint16_t* d_out_bf16, size_t total_elems, cudaStream_t stream,
        int comm_blocks = 0
    ) {
        if (total_elems == 0u) return true;
        const size_t world = static_cast<size_t>(world_size_);
        if (!ds41::tp::ring_world(world_size_) || (total_elems % world) != 0u || !d_in || !d_out_bf16) return false;
        if (poisoned_ || !ring_direct_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl) {
            poisoned_ = true;
            return false;
        }

        const size_t q_elems = total_elems / world;
        const size_t tx_peers = world > 1u ? world - 1u : 1u;
        const size_t max_ring_q_bytes = std::min(
            roce_chunk_bytes_, std::min(kRingSlotTxBytes / tx_peers, kRingSlotRxBytes));
        const size_t chunk_q_elems = std::max<size_t>(
            4u, (max_ring_q_bytes / sizeof(float)) & ~static_cast<size_t>(3u));

        const bool is_secondary_stream = (main_stream_ != nullptr && stream != main_stream_);
        const int block_cap = (comm_blocks > 0)
            ? comm_blocks
            : (is_secondary_stream ? w2_comm_blocks_ : 32);

        const size_t num_chunks = (q_elems + chunk_q_elems - 1u) / chunk_q_elems;
        const size_t first_chunk_q_bytes = std::min(chunk_q_elems, q_elems) * sizeof(float);
        const bool pipeline_2stage =
            (num_chunks >= 2u) &&
            (!ring_proxy_.direct_mr_active() || first_chunk_q_bytes > ring_pairwise_min_bytes_);

        auto launch_stage_signal = [&](size_t ci) -> bool {
            const size_t off = ci * chunk_q_elems;
            const size_t cnt = std::min(chunk_q_elems, q_elems - off);
            const int stage_blocks = std::min(block_cap, ar_grid_blocks((world - 1u) * cnt));
            if (d_ds) {
                ds41::comm::ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(
                    d_ctrl, d_ds);
                if (cudaGetLastError() != cudaSuccess) {
                    mark_poisoned();
                    return false;
                }
            }
            ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_stage_prefill_rs_f32_kernel<decltype(w)::value><<<stage_blocks, 256, 0, stream>>>(
                    d_ctrl, d_in, static_cast<uint64_t>(q_elems),
                    static_cast<uint64_t>(off), static_cast<uint64_t>(cnt), d_ds);
            });
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
                d_ctrl, ds41::comm::GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                static_cast<uint64_t>(cnt), static_cast<uint32_t>(sizeof(float)), prefill_rs_flags(cnt), d_ds);
            if (ring4_paired_rs(cnt)) launch_ring4_paired_forward(cnt, -1, block_cap, stream);
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            return true;
        };
        auto launch_wait_reduce = [&](size_t ci, uint64_t seq_lag) -> bool {
            const size_t off = ci * chunk_q_elems;
            const size_t cnt = std::min(chunk_q_elems, q_elems - off);
            const int red_blocks = std::min(block_cap, ar_grid_blocks(cnt));
            ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_wait_ready_1thread_kernel<decltype(w)::value><<<1, 32, 0, stream>>>(
                    d_ctrl, static_cast<uint64_t>(cnt), 40000000u, seq_lag, d_ds);
            });
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            if (ring4_paired_rs(cnt)) {
                ds41::comm::ds41_ring4_paired_reduce_kernel<<<red_blocks, 256, 0, stream>>>(
                    d_in + static_cast<size_t>(rank_) * q_elems + off,
                    reinterpret_cast<__nv_bfloat16*>(d_out_bf16) + off, nullptr,
                    static_cast<uint64_t>(cnt), 0, 0, 0, 0, seq_lag, -1, d_ds);
            } else {
                ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                    ds41::comm::ds41_ring_reduce_rs_f32_to_bf16_kernel<decltype(w)::value><<<red_blocks, 256, 0, stream>>>(
                        d_ctrl, d_in, reinterpret_cast<__nv_bfloat16*>(d_out_bf16),
                        static_cast<uint64_t>(q_elems),
                        static_cast<uint64_t>(off), static_cast<uint64_t>(cnt), seq_lag, d_ds);
                });
            }
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            return true;
        };

        if (pipeline_2stage) {
            // Prolog: stage(0) + signal(0)
            if (!launch_stage_signal(0u)) return false;
            // Steady-state: stage(i+1)+signal(i+1) while NIC transfers i; wait(i)+reduce(i) while NIC transfers i+1
            for (size_t ci = 0u; ci + 1u < num_chunks; ++ci) {
                if (!launch_stage_signal(ci + 1u)) return false;
                if (!launch_wait_reduce(ci, 1ull)) return false;
            }
            // Epilog: wait(N-1) + reduce(N-1)
            if (!launch_wait_reduce(num_chunks - 1u, 0ull)) return false;
        } else {
            for (size_t ci = 0u; ci < num_chunks; ++ci) {
                if (!launch_stage_signal(ci)) return false;
                if (!launch_wait_reduce(ci, 0ull)) return false;
            }
        }

        record_ring_pending_stream(stream);
        return cudaGetLastError() == cudaSuccess;
    }

#if defined(DS41_RING_HAS_W2_DIRECT_MR_TX)
    // Blocks of the kernels that read what the NIC wrote. GB10 silicon receipt: 2 comm blocks
    // throttled reduce_rs_f32_to_bf16_direct to 25.6 GB/s (14.73 ms/L at 0 RoCE -> +6.24 ms/L exposed
    // WAIT_w2_txN stall!). 16 comm blocks saturates LPDDR5X (-4.87 ms/L = -97.4 ms/20L) while respecting
    // explicit DS41_W2_COMM_BLOCKS!
    int prefill_rs_block_cap(cudaStream_t stream) const noexcept {
        const bool is_secondary_stream = (main_stream_ != nullptr && stream != main_stream_);
        return ds41::prefill_p16b::direct_mr_comm_blocks(is_secondary_stream, w2_comm_blocks_env_set_, w2_comm_blocks_);
    }

    // Producer-to-NIC Direct-MR W2 Slot-5 TX Ring Operations (0-ULP, ZERO stage copy!).
    //   1. `ring_w2_direct_mr_reserve_tx`: waits send-credit for next ring slot WITHOUT advancing
    //      `gpu_seq_counter`, publishes `tx_base / self_rank / ok` into GPU-HBM `ds->direct_tx_slot`,
    //      and zeroes the last rank's tail padding rows when the rows do not divide evenly.
    //   2. `ring_w2_direct_mr_signal_tx`: rings NIC doorbell immediately after W2 finishes writing
    //      remote quarters directly into `slot->tx_buf` (NO `ds41_ring_stage_prefill_rs_f32_kernel`!).
    //   3. `ring_w2_direct_mr_wait_reduce`: polls NIC RX flags + reduces compact `d_local_q_f32`
    //      with 3 peer RX quarters directly into strided `d_out_bf16` (deleting band-stitch too!).
    bool ring_w2_direct_mr_reserve_tx(
        uint32_t desc_idx, size_t q_elems, size_t pad_zero_start, size_t pad_zero_count,
        float* d_local_q_f32, cudaStream_t stream, uint32_t pad_rank_mask = 0xFFFFFFFFu,
        uint64_t seq_offset = 1ull
    ) {
        if (q_elems == 0u) return true;
        if (!ds41::tp::ring_world(world_size_) || poisoned_ || !ring_direct_active() || !ring_proxy_.direct_mr_active()) return false;
        const size_t tx_peers = static_cast<size_t>(world_size_ - 1);
        const size_t max_q_bytes = std::min(
            roce_chunk_bytes_, std::min(kRingSlotTxBytes / tx_peers, kRingSlotRxBytes));
        if (q_elems * sizeof(float) > max_q_bytes) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }
        const uint32_t eff_pad_rank_mask =
            (pad_rank_mask == 0xFFFFFFFFu) ? (1u << static_cast<uint32_t>(world_size_ - 1)) : pad_rank_mask;
        ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
            ds41::comm::ds41_ring_reserve_tx_slot_kernel<decltype(w)::value><<<1, 32, 0, stream>>>(
                d_ctrl, d_ds, desc_idx,
                static_cast<uint64_t>(q_elems),
                static_cast<uint64_t>(pad_zero_start),
                static_cast<uint64_t>(pad_zero_count),
                d_local_q_f32,
                ds41::comm::kGpuDirectRingDefaultSendCreditSpins,
                eff_pad_rank_mask,
                seq_offset);
        });
        record_ring_pending_stream(stream);
        if (cudaGetLastError() != cudaSuccess) {
            quiesce_and_poison_ring();
            return false;
        }
        return true;
    }

    bool ring_w2_direct_mr_signal_tx(size_t q_elems, cudaStream_t stream, uint32_t desc_idx) {
        if (q_elems == 0u) return true;
        if (!ds41::tp::ring_world(world_size_) || poisoned_ || !ring_direct_active() || !ring_proxy_.direct_mr_active()) return false;
        const size_t tx_peers = static_cast<size_t>(world_size_ - 1);
        const size_t max_q_bytes = std::min(
            roce_chunk_bytes_, std::min(kRingSlotTxBytes / tx_peers, kRingSlotRxBytes));
        if (q_elems * sizeof(float) > max_q_bytes) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }
        ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
            d_ctrl, ds41::comm::GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
            static_cast<uint64_t>(q_elems), static_cast<uint32_t>(sizeof(float)), prefill_rs_flags(q_elems), d_ds,
            static_cast<int>(desc_idx));
        // Not in the wait: the caller reserves the slot of band b + 2 before it reduces band b, and that
        // credit needs the stage 2 sends of band b - 1.
        if (ring4_paired_rs(q_elems)) {
            launch_ring4_paired_forward(q_elems, -1, prefill_rs_block_cap(stream), stream);
        }
        record_ring_pending_stream(stream);
        if (cudaGetLastError() != cudaSuccess) {
            quiesce_and_poison_ring();
            return false;
        }
        return true;
    }

    // The reduce that stores its rows by a table. Two ranks have one output, four ranks have four, and nobody asks for this
    // on three.
    template <class Launch>
    bool launch_direct_reduce_to_rows(Launch&& launch, const ds41::w2_group::RowTable& t, const uint16_t* d_out_bf16_b, int dst_row_stride, int band_cols) {
        using namespace ds41::comm;
        const bool parts = std::all_of(t.part.begin(), t.part.end(), [](const uint16_t* p) { return p != nullptr; });
        if (d_out_bf16_b != nullptr || dst_row_stride <= 0 || band_cols != RingRowsFromTable::kBandCols || !(parts ? tp_policy_.w2_row_parts : tp_policy_.w2_row_table)) {
            quiesce_and_poison_ring();
            return false;
        }
        if (parts) {
            RingRowsToParts rows{t.to, {}, {}};
            for (size_t i = 0; i < 4; ++i) {
                rows.out[i]   = reinterpret_cast<__nv_bfloat16*>(t.part[i]);
                rows.first[i] = t.first[i];
            }
            launch(std::integral_constant<int, 4>{}, rows);
        } else {
            launch(std::integral_constant<int, 2>{}, RingRowsFromTable{t.to});
        }
        return true;
    }

    bool ring_w2_direct_mr_wait_reduce(
        const float* d_local_q_f32, uint16_t* d_out_bf16, uint16_t* d_out_bf16_b,
        size_t q_elems, int dst_row_stride, int band_cols, int band_col_base,
        int split_ma_sp, cudaStream_t stream, uint64_t seq_lag = 0ull, const ds41::w2_group::RowTable* to_rows = nullptr
    ) {
        if (q_elems == 0u) return true;
        if (!ds41::tp::ring_world(world_size_) || !d_local_q_f32 || !d_out_bf16) return false;
        if (poisoned_ || !ring_direct_active() || !ring_proxy_.direct_mr_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }
        const int red_blocks = std::min(prefill_rs_block_cap(stream), ar_grid_blocks(q_elems));

        ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
            ds41::comm::ds41_ring_wait_ready_1thread_kernel<decltype(w)::value><<<1, 32, 0, stream>>>(
                d_ctrl, static_cast<uint64_t>(q_elems), 40000000u, seq_lag, d_ds);
        });
        record_ring_pending_stream(stream);
        if (cudaGetLastError() != cudaSuccess) {
            quiesce_and_poison_ring();
            return false;
        }
        if (to_rows != nullptr) {
            if (!launch_direct_reduce_to_rows([&](auto w, auto rows) {
                    if constexpr (decltype(w)::value == 4) {
                        if (ring4_paired_rs(q_elems)) {
                            ds41::comm::ds41_ring4_paired_reduce_kernel<<<red_blocks, 256, 0, stream>>>(
                                d_local_q_f32, reinterpret_cast<__nv_bfloat16*>(d_out_bf16), nullptr, static_cast<uint64_t>(q_elems),
                                dst_row_stride, band_cols, band_col_base, 0, seq_lag, -1, d_ds, rows);
                            return;
                        }
                    }
                    ds41::comm::ds41_ring_reduce_rs_f32_to_bf16_direct_kernel<decltype(w)::value, decltype(rows)><<<red_blocks, 256, 0, stream>>>(
                        d_ctrl, d_local_q_f32, reinterpret_cast<__nv_bfloat16*>(d_out_bf16), nullptr, static_cast<uint64_t>(q_elems),
                        dst_row_stride, band_cols, band_col_base, 0, seq_lag, d_ds, rows);
                }, *to_rows, d_out_bf16_b, dst_row_stride, band_cols)) {
                return false;
            }
        } else if (ring4_paired_rs(q_elems)) {
            ds41::comm::ds41_ring4_paired_reduce_kernel<<<red_blocks, 256, 0, stream>>>(
                d_local_q_f32,
                reinterpret_cast<__nv_bfloat16*>(d_out_bf16),
                reinterpret_cast<__nv_bfloat16*>(d_out_bf16_b),
                static_cast<uint64_t>(q_elems),
                dst_row_stride, band_cols, band_col_base, split_ma_sp, seq_lag, -1, d_ds);
        } else {
            ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_reduce_rs_f32_to_bf16_direct_kernel<decltype(w)::value><<<red_blocks, 256, 0, stream>>>(
                    d_ctrl, d_local_q_f32,
                    reinterpret_cast<__nv_bfloat16*>(d_out_bf16),
                    reinterpret_cast<__nv_bfloat16*>(d_out_bf16_b),
                    static_cast<uint64_t>(q_elems),
                    dst_row_stride, band_cols, band_col_base, split_ma_sp, seq_lag, d_ds);
            });
        }
        record_ring_pending_stream(stream);
        if (cudaGetLastError() != cudaSuccess) {
            quiesce_and_poison_ring();
            return false;
        }
        return true;
    }

#if defined(DS41_RING_HAS_W2_DECOUPLED_TX)
    bool ring_w2_direct_mr_signal_tx_decoupled(
        size_t q_elems, cudaStream_t stream, uint32_t desc_idx, uint32_t band_slot
    ) {
        if (q_elems == 0u) return true;
        if (!ds41::tp::ring_world(world_size_) || poisoned_ || !ring_direct_active() || !ring_proxy_.direct_mr_active()) return false;
        if (band_slot >= ds41::comm::kGpuDirectRingDecoupledBandSlots) return false;
        const size_t tx_peers = static_cast<size_t>(world_size_ - 1);
        const size_t max_q_bytes = std::min(
            roce_chunk_bytes_, std::min(kRingSlotTxBytes / tx_peers, kRingSlotRxBytes));
        if (q_elems * sizeof(float) > max_q_bytes) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }
        ds41::comm::ds41_ring_signal_ready_decoupled_kernel<<<1, 1, 0, stream>>>(
            d_ctrl, ds41::comm::GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
            static_cast<uint64_t>(q_elems), static_cast<uint32_t>(sizeof(float)), prefill_rs_flags(q_elems), d_ds,
            static_cast<int>(desc_idx), band_slot);
        record_ring_pending_stream(stream);
        if (cudaGetLastError() != cudaSuccess) {
            quiesce_and_poison_ring();
            return false;
        }
        return true;
    }

    bool ring_w2_direct_mr_wait_reduce_band(
        const float* d_local_q_f32, uint16_t* d_out_bf16, uint16_t* d_out_bf16_b,
        size_t q_elems, int dst_row_stride, int band_cols, int band_col_base,
        int split_ma_sp, cudaStream_t stream, uint32_t band_slot, const ds41::w2_group::RowTable* to_rows = nullptr
    ) {
        if (q_elems == 0u) return true;
        if (!ds41::tp::ring_world(world_size_) || !d_local_q_f32 || !d_out_bf16) return false;
        if (band_slot >= ds41::comm::kGpuDirectRingDecoupledBandSlots) return false;
        if (poisoned_ || !ring_direct_active() || !ring_proxy_.direct_mr_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }
        const int block_cap  = prefill_rs_block_cap(stream);
        const int red_blocks = std::min(block_cap, ar_grid_blocks(q_elems));

        // First on this stream after the signal of the band: the compute stream may already wait for
        // the send credit of this op.
        if (ring4_paired_rs(q_elems)) {
            launch_ring4_paired_forward(q_elems, static_cast<int>(band_slot), block_cap, stream);
        }
        ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
            ds41::comm::ds41_ring_wait_ready_band_kernel<decltype(w)::value><<<1, 32, 0, stream>>>(
                d_ctrl, static_cast<uint64_t>(q_elems), band_slot, 40000000u, d_ds);
        });
        record_ring_pending_stream(stream);
        if (cudaGetLastError() != cudaSuccess) {
            quiesce_and_poison_ring();
            return false;
        }
        if (to_rows != nullptr) {
            if (!launch_direct_reduce_to_rows([&](auto w, auto rows) {
                    if constexpr (decltype(w)::value == 4) {
                        if (ring4_paired_rs(q_elems)) {
                            ds41::comm::ds41_ring4_paired_reduce_kernel<<<red_blocks, 256, 0, stream>>>(
                                d_local_q_f32, reinterpret_cast<__nv_bfloat16*>(d_out_bf16), nullptr, static_cast<uint64_t>(q_elems),
                                dst_row_stride, band_cols, band_col_base, 0, 0ull, static_cast<int>(band_slot), d_ds, rows);
                            return;
                        }
                    }
                    ds41::comm::ds41_ring_reduce_rs_f32_to_bf16_direct_band_kernel<decltype(w)::value, decltype(rows)><<<red_blocks, 256, 0, stream>>>(
                        d_local_q_f32, reinterpret_cast<__nv_bfloat16*>(d_out_bf16), nullptr, static_cast<uint64_t>(q_elems),
                        dst_row_stride, band_cols, band_col_base, 0, d_ds, band_slot, rows);
                }, *to_rows, d_out_bf16_b, dst_row_stride, band_cols)) {
                return false;
            }
        } else if (ring4_paired_rs(q_elems)) {
            ds41::comm::ds41_ring4_paired_reduce_kernel<<<red_blocks, 256, 0, stream>>>(
                d_local_q_f32,
                reinterpret_cast<__nv_bfloat16*>(d_out_bf16),
                reinterpret_cast<__nv_bfloat16*>(d_out_bf16_b),
                static_cast<uint64_t>(q_elems),
                dst_row_stride, band_cols, band_col_base, split_ma_sp, 0ull, static_cast<int>(band_slot), d_ds);
        } else {
            ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_reduce_rs_f32_to_bf16_direct_band_kernel<decltype(w)::value><<<red_blocks, 256, 0, stream>>>(
                    d_local_q_f32,
                    reinterpret_cast<__nv_bfloat16*>(d_out_bf16),
                    reinterpret_cast<__nv_bfloat16*>(d_out_bf16_b),
                    static_cast<uint64_t>(q_elems),
                    dst_row_stride, band_cols, band_col_base, split_ma_sp, d_ds, band_slot);
            });
        }
        record_ring_pending_stream(stream);
        if (cudaGetLastError() != cudaSuccess) {
            quiesce_and_poison_ring();
            return false;
        }
        return true;
    }
#endif

    // Strict 0-ULP Piggyback Certified Direct-MR CDFP-16 W2 Ring Operations.
    bool ring_w2_direct_mr_cdfp16_reserve_tx(
        int band_idx, int num_bands, size_t q_elems, size_t max_slice_bytes, size_t r1_codes_bytes,
        size_t pad_zero_start, size_t pad_zero_count, float* d_local_q_f32, cudaStream_t stream
    ) {
        if (q_elems == 0u) return true;
        if (world_size_ != 4 || poisoned_ || !ring_direct_active() || !ring_proxy_.direct_mr_active() ||
            !p16l_ws_.ready() || q_elems > p16l_ws_.cap_q_elems) {
            return false;
        }
        const size_t max_q_bytes = std::min(
            roce_chunk_bytes_, std::min(kRingSlotTxBytes / 3u, kRingSlotRxBytes));
        if (max_slice_bytes > max_q_bytes) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }
        const cudaError_t err = ds41::prefill_p16l::cuda::launch_p16l_reserve_tx(
            d_ctrl, d_ds, p16l_ws_, band_idx, num_bands, q_elems, max_slice_bytes, r1_codes_bytes,
            pad_zero_start, pad_zero_count, d_local_q_f32, stream);
        record_ring_pending_stream(stream);
        if (err != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        return true;
    }

    bool ring_w2_direct_mr_cdfp16_signal_tx(size_t max_slice_bytes, cudaStream_t stream, uint32_t desc_idx) {
        if (max_slice_bytes == 0u) return true;
        if (world_size_ != 4 || poisoned_ || !ring_direct_active() || !ring_proxy_.direct_mr_active()) {
            return false;
        }
        const size_t max_q_bytes = std::min(
            roce_chunk_bytes_, std::min(kRingSlotTxBytes / 3u, kRingSlotRxBytes));
        if (max_slice_bytes > max_q_bytes) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }
        const cudaError_t err = ds41::prefill_p16l::cuda::launch_p16l_signal_tx(
            d_ctrl, d_ds, max_slice_bytes, rsbal_enabled_, stream, desc_idx);
        record_ring_pending_stream(stream);
        if (err != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        return true;
    }

    bool ring_w2_direct_mr_cdfp16_wait_process(
        int band_idx, int num_bands, const float* d_local_q_cur, const float* d_local_q_old,
        uint16_t* d_out_bf16, uint16_t* d_out_bf16_b,
        size_t q_elems, size_t r1_codes_bytes, size_t bmap_bytes, size_t max_slice_bytes,
        int dst_row_stride, int band_cols, int split_ma_sp, cudaStream_t stream
    ) {
        if (q_elems == 0u) return true;
        if (world_size_ != 4 || !d_local_q_cur || !d_out_bf16 || !p16l_ws_.ready()) return false;
        if (poisoned_ || !ring_direct_active() || !ring_proxy_.direct_mr_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl || !d_ds) {
            poisoned_ = true;
            return false;
        }
        const bool is_secondary_stream = (main_stream_ != nullptr && stream != main_stream_);
        const int block_cap = ds41::prefill_p16b::direct_mr_comm_blocks(
            is_secondary_stream, w2_comm_blocks_env_set_, w2_comm_blocks_);
        const cudaError_t err = ds41::prefill_p16l::cuda::launch_p16l_wait_process_band(
            d_ctrl, d_ds, p16l_ws_, band_idx, num_bands,
            d_local_q_cur, d_local_q_old, d_out_bf16, d_out_bf16_b,
            q_elems, r1_codes_bytes, bmap_bytes, max_slice_bytes,
            dst_row_stride, band_cols, split_ma_sp, block_cap, stream);
        record_ring_pending_stream(stream);
        if (err != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        return true;
    }
#endif

    // 100% Async GPU-Polled Certified 0-ULP CDFP-16 Prefill FP32 ReduceScatter -> RNE BF16!
    //   - Cuts W2 prefill ReduceScatter RoCE wire volume by ~1.78x (2.25 B/elem vs 4.00 B/elem FP32)
    //     with provably 0 / N bit diffs on EVERY IEEE-754 FP32 input (0%, 5%, 100% uncertified!).
    //   - Round 1: fixed `r1_wire_bytes(cnt)` 3-phase pairwise Direct-MR (`PREFILL_RS_F32_TO_BF16`)
    //   - Round 2a: fixed `bitmap_bytes(cnt)` broadcast (`ALLGATHER_BYTES_1HOP`)
    //   - Round 2b: variable `16 B .. r2_max_patch_wire_bytes(cnt)` 3-phase pairwise (`ALLTOALL_VAR_BYTES_1HOP`)
    //   - ZERO `cudaStreamSynchronize`, ZERO runtime `cudaMalloc`, 100% `comm_stream_` safe!
    bool ring_reducescatter_cdfp16_to_bf16(
        const float* d_in, uint16_t* d_out_bf16, size_t total_elems, cudaStream_t stream,
        int comm_blocks = 0
    ) {
        if (total_elems == 0u) return true;
        if (world_size_ != 4 || (total_elems % 4u) != 0u || !d_in || !d_out_bf16) return false;
        if (poisoned_ || !ring_direct_active() || !cdfp16_ws_.ready()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        if (!d_ctrl) {
            poisoned_ = true;
            return false;
        }

        const size_t slot_cap_bytes = std::min(
            roce_chunk_bytes_, std::min(kRingSlotTxBytes / 3u, kRingSlotRxBytes));
        const bool is_secondary_stream = (main_stream_ != nullptr && stream != main_stream_);
        const int block_cap = (comm_blocks > 0)
            ? comm_blocks
            : (is_secondary_stream ? w2_comm_blocks_ : 48);

        const cudaError_t err = ds41::cdfp16::cuda::launch_cdfp16_ring_reducescatter_f32_to_bf16(
            d_ctrl, d_ds, cdfp16_ws_, rank_, d_in, d_out_bf16, total_elems,
            slot_cap_bytes, rsbal_enabled_, block_cap, stream);
        if (err != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        record_ring_pending_stream(stream);
        return true;
    }

    // 100% Async, CUDA-Graph-Capturable GPU-Polled 1-Hop Direct-MR Ring BF16 AllGather!
    //   - ZERO `cudaStreamSynchronize(stream)` calls!
    //   - Assembles each rank's `d_in_local[0..elems_per_rank)` BF16 into rank-major
    //     `d_out_all[0..4*elems_per_rank)` BF16 (0 BIT DIFFS!).
    //   - Uses 1-CTA fused stage+signal for payloads <= 20480 BF16 (<= 40 KiB), and chunks
    //     automatically across `min(kRingSlotTxBytes, kRingSlotRxBytes) / 2` BF16 elements.
    bool ring_allgather_bf16(
        const __nv_bfloat16* d_in_local,
        __nv_bfloat16* d_out_all,
        size_t elems_per_rank,
        cudaStream_t stream
    ) {
        if (elems_per_rank == 0u) return true;
        if (!ds41::comm::ring_world_supported(world_size_) || !d_in_local || !d_out_all) return false;
        if (poisoned_ || !ring_direct_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        const size_t slot_cap_bf16 = std::min(kRingSlotTxBytes, kRingSlotRxBytes) / sizeof(uint16_t);
        if (!d_ctrl || slot_cap_bf16 == 0u) {
            poisoned_ = true;
            return false;
        }

        const uint32_t flags =
            (rsbal_enabled_ ? ds41::comm::kRingFlagRsbalDualRail : ds41::comm::kRingFlagNone) |
            ds41::comm::kRingFlagInlineHint;

        for (size_t off = 0u; off < elems_per_rank; off += slot_cap_bf16) {
            const size_t cnt = std::min(slot_cap_bf16, elems_per_rank - off);
            if (cnt <= 20480u) {
                ds41::comm::ds41_ring_stage_and_signal_bf16_kernel<<<1, 512, 0, stream>>>(
                    d_ctrl, d_in_local + off,
                    ds41::comm::GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                    static_cast<uint64_t>(cnt), flags, d_ds);
                if (cudaGetLastError() != cudaSuccess) {
                    mark_poisoned();
                    return false;
                }
            } else {
                const int stage_blocks = std::min<int>(48, ar_grid_blocks((cnt + 1u) >> 1));
                if (d_ds) {
                    ds41::comm::ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(
                        d_ctrl, d_ds);
                    if (cudaGetLastError() != cudaSuccess) {
                        mark_poisoned();
                        return false;
                    }
                }
                ds41::comm::ds41_ring_stage_tx_bf16_kernel<<<stage_blocks, 256, 0, stream>>>(
                    d_ctrl, d_in_local + off, static_cast<uint64_t>(cnt), d_ds);
                if (cudaGetLastError() != cudaSuccess) {
                    mark_poisoned();
                    return false;
                }
                ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
                    d_ctrl, ds41::comm::GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                    static_cast<uint64_t>(cnt), static_cast<uint32_t>(sizeof(uint16_t)), flags, d_ds);
                if (cudaGetLastError() != cudaSuccess) {
                    mark_poisoned();
                    return false;
                }
            }

#if defined(DS41_RING_HAS_1CTA_FASTPATH)
            if (ds41::comm::ring_use_1cta_bf16_ag(cnt, ring_1cta_policy_)) {
                ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                    ds41::comm::ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernel<decltype(w)::value><<<1, 512, 0, stream>>>(
                        d_ctrl, d_out_all + off,
                        static_cast<uint64_t>(cnt),
                        static_cast<uint64_t>(elems_per_rank),
                        1ull, 0ull, 40000000u, 0ull, d_ds);
                });
            } else
#endif
            {
                const size_t W = static_cast<size_t>(world_size_);
                const size_t work = ((cnt & 7u) == 0u) ? ((W * cnt) >> 3) : (W * cnt);
                const unsigned int wait_blocks = static_cast<unsigned int>(
                    std::min<size_t>(48u, std::max<size_t>(1u, (work + 255u) / 256u)));
#if defined(DS41_RING_HAS_1THREAD_WAIT)
                ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                    ds41::comm::ds41_ring_wait_peer_flags_1thread_kernel<decltype(w)::value><<<1, 32, 0, stream>>>(
                        d_ctrl, static_cast<uint64_t>(cnt) * sizeof(uint16_t), 40000000u, 0ull, d_ds);
                });
                if (cudaGetLastError() != cudaSuccess) {
                    mark_poisoned();
                    return false;
                }
                ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                    ds41::comm::ds41_ring_unpack_allgather_bf16_vec_kernel<decltype(w)::value><<<wait_blocks, 256, 0, stream>>>(
                        d_ctrl, d_out_all + off,
                        static_cast<uint64_t>(cnt),
                        static_cast<uint64_t>(elems_per_rank),
                        1ull, 0ull, 0ull, d_ds);
                });
#else
                ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                    ds41::comm::ds41_ring_wait_and_unpack_allgather_bf16_kernel<decltype(w)::value><<<wait_blocks, 256, 0, stream>>>(
                        d_ctrl, d_out_all + off,
                        static_cast<uint64_t>(cnt),
                        static_cast<uint64_t>(elems_per_rank),
                        1ull, 0ull);
                });
#endif
            }
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
        }

        record_ring_pending_stream(stream);
        return cudaGetLastError() == cudaSuccess;
    }

#if defined(DS41_RING_HAS_ALLGATHER_BYTES)
    // 100% Async GPU-Polled 1-Hop Direct-MR Ring Byte AllGather (`ALLGATHER_BYTES_1HOP`):
    //   - ZERO `cudaStreamSynchronize(stream)` calls!
    //   - Chunks over `min(roce_chunk_bytes_, min(kRingSlotTxBytes, kRingSlotRxBytes))` (default 12 MiB), with
    //     three ranks over at most `tp3_ag_chunk_bytes_` (default 4 MiB).
    //   - Uses 2-stage 3-slot software pipelining (`seq_lag=1`) when `num_chunks >= 2`.
    //   - Skips unpacking `self_rank`'s quarter when `d_in_quarter == d_out_full + self_rank * quarter_bytes`
    //     (-25% AG unpack DRAM traffic!).
    //   - `on_wire` launches work of the caller on `stream`, once, behind the first rounds and before the wait for
    //     them. The GPU computes while the cable is busy. The work must not touch `d_out_full` outside the part of this
    //     rank. The other ranks see the same rounds, sooner or later.
    bool ring_allgather_bytes(
        const void* d_in_quarter,
        void* d_out_full,
        size_t quarter_bytes,
        cudaStream_t stream,
        int comm_blocks = 0,
        uint32_t op_flags = ds41::comm::kRingFlagNone,
        const std::function<bool()>& on_wire = {}
    ) {
        if (quarter_bytes == 0u) return true;
        if (!ds41::comm::ring_world_supported(world_size_) || !d_in_quarter || !d_out_full) return false;
        if (poisoned_ || !ring_direct_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        // Three ranks cut a long part into equal shorter rounds (DS41_TP3_AG_CHUNK_KB), so that a round is on the
        // wire while the next one is staged and the last one unpacked. Four ranks have tp3_ag_chunk_bytes_ == 0.
        const size_t slot_cap_bytes = ds41::comm::ring_ag_round_bytes(quarter_bytes,
            std::min(roce_chunk_bytes_, std::min(kRingSlotTxBytes, kRingSlotRxBytes)), tp3_ag_chunk_bytes_);
        if (!d_ctrl || slot_cap_bytes == 0u) {
            poisoned_ = true;
            return false;
        }

        const uint32_t flags =
            (rsbal_enabled_ ? ds41::comm::kRingFlagRsbalDualRail : ds41::comm::kRingFlagNone) |
            ds41::comm::kRingFlagInlineHint | op_flags;
        const auto* d_in_u8 = static_cast<const uint8_t*>(d_in_quarter);
        auto* d_out_u8      = static_cast<uint8_t*>(d_out_full);
        const uint32_t skip_self =
            (d_in_u8 == d_out_u8 + static_cast<size_t>(rank_) * quarter_bytes) ? 1u : 0u;
        const size_t num_unpack_ranks = static_cast<size_t>(world_size_) - skip_self;

        const bool is_secondary_stream = (main_stream_ != nullptr && stream != main_stream_);
        const size_t block_cap = static_cast<size_t>(
            (comm_blocks > 0) ? comm_blocks : (is_secondary_stream ? w2_comm_blocks_ : 48));

        const size_t num_chunks = (quarter_bytes + slot_cap_bytes - 1u) / slot_cap_bytes;
#if defined(DS41_RING_HAS_1CTA_BYTES_FASTPATH)
        // Ultra-low-latency 1-CTA byte AllGather fast-path (<= 32 KiB/rank:
        // covers DSpark <= 256 B, BlockVerify 6 KiB, and TP4 Indexer 24 KiB!).
        if (num_chunks == 1u && !on_wire && ds41::comm::ring_use_1cta_bytes_fastpath(quarter_bytes, ring_1cta_policy_)) {
            const unsigned int thr = ds41::comm::ring_1cta_bytes_threads(quarter_bytes);
            ds41::comm::ds41_ring_stage_and_signal_bytes_1cta_kernel<<<1, thr, 0, stream>>>(
                d_ctrl, d_in_u8, static_cast<uint64_t>(quarter_bytes), flags, d_ds);
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_wait_and_unpack_allgather_bytes_1cta_kernel<decltype(w)::value><<<1, thr, 0, stream>>>(
                    d_ctrl, d_out_u8,
                    static_cast<uint64_t>(quarter_bytes),
                    static_cast<uint64_t>(quarter_bytes),
                    0ull, skip_self, 40000000u, 0ull, d_ds);
            });
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            record_ring_pending_stream(stream);
            return true;
        }
#endif
        const size_t first_chunk_bytes = std::min(slot_cap_bytes, quarter_bytes);
        const bool pipeline_2stage =
            (num_chunks >= 2u) &&
            (!ring_proxy_.direct_mr_active() || first_chunk_bytes > ring_pairwise_min_bytes_);

        // Several loads in flight per thread for bulk payloads. Copies the same bytes, so ranks
        // need not agree on it.
        auto wide_copy_ok = [&](size_t cnt) {
            return d_ds != nullptr && cnt >= 65536u && ((cnt | quarter_bytes | slot_cap_bytes |
                reinterpret_cast<uintptr_t>(d_in_u8) | reinterpret_cast<uintptr_t>(d_out_u8)) & 15u) == 0u &&
                ds41::comm::ring_wide_copy_mode() > 0;
        };
        auto launch_stage_signal = [&](size_t ci) -> bool {
            const size_t off = ci * slot_cap_bytes;
            const size_t cnt = std::min(slot_cap_bytes, quarter_bytes - off);
            const size_t stage_work = ((cnt & 15u) == 0u) ? (cnt >> 4) : cnt;
            const unsigned int stage_blocks = static_cast<unsigned int>(
                std::min<size_t>(block_cap, std::max<size_t>(1u, (stage_work + 255u) / 256u)));
            if (d_ds) {
                ds41::comm::ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(
                    d_ctrl, d_ds);
                if (cudaGetLastError() != cudaSuccess) {
                    mark_poisoned();
                    return false;
                }
            }
            if (wide_copy_ok(cnt)) {
                ds41::comm::ds41_ring_stage_tx_bytes_wide_kernel<<<stage_blocks, 256, 0, stream>>>(
                    d_in_u8 + off, static_cast<uint64_t>(cnt), d_ds);
            } else {
                ds41::comm::ds41_ring_stage_tx_bytes_kernel<<<stage_blocks, 256, 0, stream>>>(
                    d_ctrl, d_in_u8 + off, static_cast<uint64_t>(cnt), d_ds);
            }
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
                d_ctrl, ds41::comm::GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                static_cast<uint64_t>(cnt), 1u, flags, d_ds);
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            return true;
        };
        auto launch_wait_unpack = [&](size_t ci, uint64_t seq_lag) -> bool {
            const size_t off = ci * slot_cap_bytes;
            const size_t cnt = std::min(slot_cap_bytes, quarter_bytes - off);
            const bool wide = wide_copy_ok(cnt);
            auto unpack_wide = [&](int first, int last, unsigned int blocks) {
                ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                    ds41::comm::ds41_ring_unpack_allgather_bytes_wide_kernel<decltype(w)::value><<<blocks, 256, 0, stream>>>(
                        d_out_u8, static_cast<uint64_t>(cnt), static_cast<uint64_t>(quarter_bytes),
                        static_cast<uint64_t>(off), seq_lag, first, last, d_ds);
                });
            };
            // DS41_RING4_AG_ARRIVAL_UNPACK: on the native ring the opposite rank lands first, one hop before the neighbors.
            const bool opposite_first = ring4_ag_.arrival_unpack && ds41::comm::ring4_ag_native(
                sparknet_ring4(), cnt, ds41::comm::ring_use_dual_rail(cnt, flags, rsbal_enabled_, ring_rsbal_min_bytes_),
                ring_pairwise_min_bytes_, ring4_ag_.min_bytes);
            // Pairwise phases land one peer at a time (peer index k is phase k).
            if (wide && skip_self != 0u && ds41::comm::ring_wide_copy_mode() >= 2 &&
                ring_proxy_.direct_mr_active() && (cnt > ring_pairwise_min_bytes_ || opposite_first)) {
                const unsigned int blocks = static_cast<unsigned int>(
                    std::min<size_t>(block_cap, std::max<size_t>(1u, ((cnt >> 4) + 255u) / 256u)));
                for (int i = 0; i < world_size_ - 1; ++i) {
                    const int k = ds41::comm::ring4_ag_unpack_peer(i, opposite_first);
                    ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                        ds41::comm::ds41_ring_wait_one_peer_kernel<decltype(w)::value><<<1, 32, 0, stream>>>(
                            d_ctrl, static_cast<uint64_t>(cnt), k, 40000000u, seq_lag, d_ds);
                    });
                    if (cudaGetLastError() != cudaSuccess) {
                        mark_poisoned();
                        return false;
                    }
                    unpack_wide(k, k + 1, blocks);
                    if (cudaGetLastError() != cudaSuccess) {
                        mark_poisoned();
                        return false;
                    }
                }
                return true;
            }
            ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                ds41::comm::ds41_ring_wait_peer_flags_1thread_kernel<decltype(w)::value><<<1, 32, 0, stream>>>(
                    d_ctrl, static_cast<uint64_t>(cnt), 40000000u, seq_lag, d_ds);
            });
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            const size_t unpack_work =
                ((cnt & 15u) == 0u && (quarter_bytes & 15u) == 0u)
                    ? ((num_unpack_ranks * cnt) >> 4)
                    : (num_unpack_ranks * cnt);
            const unsigned int unpack_blocks = static_cast<unsigned int>(
                std::min<size_t>(block_cap, std::max<size_t>(1u, (unpack_work + 255u) / 256u)));
            if (wide) {
                unpack_wide(0, static_cast<int>(num_unpack_ranks), unpack_blocks);
            } else {
                ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                    ds41::comm::ds41_ring_unpack_allgather_bytes_kernel<decltype(w)::value><<<unpack_blocks, 256, 0, stream>>>(
                        d_ctrl, d_out_u8,
                        static_cast<uint64_t>(cnt),
                        static_cast<uint64_t>(quarter_bytes),
                        static_cast<uint64_t>(off),
                        seq_lag,
                        skip_self,
                        d_ds);
                });
            }
            if (cudaGetLastError() != cudaSuccess) {
                mark_poisoned();
                return false;
            }
            return true;
        };

        if (on_wire) {
            // The peers may fill the slot of the op `back` before our last signal now, not only at our next wait.
            auto release = [&](uint64_t back) -> bool {
                if (!d_ds) return true;
                ds41::comm::ring_dispatch_world(world_size_, [&](auto w) {
                    if constexpr (ds41::comm::ring_uses_rx_credit(decltype(w)::value)) {
                        ds41::comm::ds41_ring_root_release_kernel<decltype(w)::value><<<1, 1, 0, stream>>>(d_ctrl, d_ds, back);
                    }
                });
                if (cudaGetLastError() == cudaSuccess) return true;
                mark_poisoned();
                return false;
            };
            const size_t ahead = ds41::comm::ring_ag_rounds_ahead(
                num_chunks, pipeline_2stage, ds41::comm::ring_uses_rx_credit(world_size_), ds41::comm::kGpuDirectRingSlots);
            size_t staged = 1u;
            if (!launch_stage_signal(0u) || !release(1ull)) return false;
            for (; staged < ahead; ++staged) {
                if (!launch_stage_signal(staged)) return false;
            }
            if (!on_wire()) {
                mark_poisoned(); // the peers have our rounds, and theirs stay unread
                return false;
            }
            for (size_t ci = 0u; ci < num_chunks; ++ci) {
                const uint64_t lag = static_cast<uint64_t>(staged - 1u - ci);
                if (!launch_wait_unpack(ci, lag)) return false;
                if (staged == num_chunks) continue;
                if (!release(lag) || !launch_stage_signal(staged++)) return false;
            }
        } else if (pipeline_2stage) {
            if (!launch_stage_signal(0u)) return false;
            for (size_t ci = 0u; ci + 1u < num_chunks; ++ci) {
                if (!launch_stage_signal(ci + 1u)) return false;
                if (!launch_wait_unpack(ci, 1ull)) return false;
            }
            if (!launch_wait_unpack(num_chunks - 1u, 0ull)) return false;
        } else {
            for (size_t ci = 0u; ci < num_chunks; ++ci) {
                if (!launch_stage_signal(ci)) return false;
                if (!launch_wait_unpack(ci, 0ull)) return false;
            }
        }

        record_ring_pending_stream(stream);
        return cudaGetLastError() == cudaSuccess;
    }
#endif

#if defined(DS41_RING_HAS_ALLTOALL_DIRECT_MR)
    // 100% Async GPU-Polled 1-Factorization Pairwise Direct-MR Ring All-to-All (`ALLTOALL_FP8_1HOP`).
    // Cuts `wo_a -> wo_b` prefill wire by 9.70x (`12.375 MiB` vs `120 MiB` FP32 RS at M=8192) with 0-ULP parity!
    bool ring_alltoall_bytes(
        const void* d_in_4q,
        void* d_out_4q,
        size_t quarter_bytes,
        cudaStream_t stream,
        int comm_blocks = 0
    ) {
        if (quarter_bytes == 0u) return true;
        if ((world_size_ != 2 && world_size_ != 4) || !d_in_4q || !d_out_4q) return false;
        if (poisoned_ || !ring_direct_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        const size_t tx_part_cap = (world_size_ == 2) ? (kRingSlotTxBytes / 2u) : (kRingSlotTxBytes / 4u);
        const size_t max_chunk_bytes = std::min(
            roce_chunk_bytes_, std::min(tx_part_cap, kRingSlotRxBytes));
        if (!d_ctrl || max_chunk_bytes == 0u) {
            poisoned_ = true;
            return false;
        }

        const uint32_t flags =
            (rsbal_enabled_ ? ds41::comm::kRingFlagRsbalDualRail : ds41::comm::kRingFlagNone) |
            ds41::comm::kRingFlagInlineHint;
        const bool is_secondary_stream = (main_stream_ != nullptr && stream != main_stream_);
        const int block_cap = (comm_blocks > 0)
            ? comm_blocks
            : (is_secondary_stream ? w2_comm_blocks_ : 48);
        const size_t first_chunk = std::min(max_chunk_bytes, quarter_bytes);
        const bool pipeline_2stage =
            (!ring_proxy_.direct_mr_active() || first_chunk > ring_pairwise_min_bytes_);

        const cudaError_t err = ds41::comm::launch_gpu_direct_ring_alltoall_bytes(
            d_ctrl, d_ds, d_in_4q, d_out_4q, quarter_bytes, stream,
            max_chunk_bytes, flags, quarter_bytes, quarter_bytes,
            block_cap, pipeline_2stage,
            nullptr, 0u, nullptr, 0u, world_size_);
        if (err != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        record_ring_pending_stream(stream);
        return true;
    }
#endif

#if defined(DS41_RING_HAS_FUSED_IDX_A2A)
    // Zero-Copy Fused Direct-MR 1-Hop Strided Indexer Q+iw All-to-All.
    // Stages directly from (d_iq_in, d_iw_in) into Direct-MR tx_buf and unpacks directly into
    // (d_iq_out, d_iw_out) using full 48 SMs (0 host bounce, 0 intermediate HBM pack/unpack!).
    bool ring_alltoall_idx_q(
        const void* d_iq_in,
        const float* d_iw_in,
        void* d_iq_out,
        float* d_iw_out,
        int m_sp,
        cudaStream_t stream,
        int comm_blocks = 48
    ) {
        if (m_sp == 0) return true;
        if (world_size_ != 4 || !d_iq_in || !d_iw_in || !d_iq_out || !d_iw_out || m_sp < 0 || (m_sp & 3) != 0) {
            return false;
        }
        if (poisoned_ || !ring_direct_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        const size_t max_chunk_bytes = std::min(
            roce_chunk_bytes_, std::min(kRingSlotTxBytes / 4u, kRingSlotRxBytes));
        if (!d_ctrl || max_chunk_bytes < ds41::comm::kRingIdxQRowBytes) {
            poisoned_ = true;
            return false;
        }
        const uint32_t flags =
            (rsbal_enabled_ ? ds41::comm::kRingFlagRsbalDualRail : ds41::comm::kRingFlagNone) |
            ds41::comm::kRingFlagInlineHint;
        const bool pipeline_2stage = ds41::comm::ring_row_chunk_pipeline_2stage_allowed(
            static_cast<size_t>(m_sp >> 2), ds41::comm::kRingIdxQRowBytes,
            max_chunk_bytes, ring_proxy_.direct_mr_active(), ring_pairwise_min_bytes_);
        const cudaError_t err = ds41::comm::launch_gpu_direct_ring_alltoall_idx_q(
            d_ctrl, d_ds, d_iq_in, d_iw_in, d_iq_out, d_iw_out, m_sp, stream,
            max_chunk_bytes, flags, (comm_blocks > 0) ? comm_blocks : 48, pipeline_2stage);
        if (err != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        record_ring_pending_stream(stream);
        return true;
    }

    // Zero-Copy Fused Direct-MR 1-Hop Strided Indexer TopK+TopK_n Reverse All-to-All.
    bool ring_alltoall_idx_topk(
        const int32_t* d_topk_in,
        const int32_t* d_topk_n_in,
        int32_t* d_topk_out,
        int32_t* d_topk_n_out,
        int m_sp,
        cudaStream_t stream,
        int comm_blocks = 48
    ) {
        if (m_sp == 0) return true;
        if (world_size_ != 4 || !d_topk_in || !d_topk_n_in || !d_topk_out || !d_topk_n_out || m_sp < 0 || (m_sp & 3) != 0) {
            return false;
        }
        if (poisoned_ || !ring_direct_active()) return false;
        if (ds41::comm::ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) != 0u) {
            quiesce_and_poison_ring();
            return false;
        }
        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        ds41::comm::GpuDirectRingControl* d_ctrl = ring_alloc_.control_dev();
        ds41::comm::GpuRingDevState* d_ds        = ring_alloc_.dev_state();
        const size_t max_chunk_bytes = std::min(
            roce_chunk_bytes_, std::min(kRingSlotTxBytes / 4u, kRingSlotRxBytes));
        if (!d_ctrl || max_chunk_bytes < ds41::comm::kRingIdxTopkRowBytes) {
            poisoned_ = true;
            return false;
        }
        const uint32_t flags =
            (rsbal_enabled_ ? ds41::comm::kRingFlagRsbalDualRail : ds41::comm::kRingFlagNone) |
            ds41::comm::kRingFlagInlineHint;
        const bool pipeline_2stage = ds41::comm::ring_row_chunk_pipeline_2stage_allowed(
            static_cast<size_t>(m_sp >> 2), ds41::comm::kRingIdxTopkRowBytes,
            max_chunk_bytes, ring_proxy_.direct_mr_active(), ring_pairwise_min_bytes_);
        const cudaError_t err = ds41::comm::launch_gpu_direct_ring_alltoall_idx_topk(
            d_ctrl, d_ds, d_topk_in, d_topk_n_in, d_topk_out, d_topk_n_out, m_sp, stream,
            max_chunk_bytes, flags, (comm_blocks > 0) ? comm_blocks : 48, pipeline_2stage);
        if (err != cudaSuccess) {
            mark_poisoned();
            return false;
        }
        record_ring_pending_stream(stream);
        return true;
    }
#endif

    // Unified 4-Rank Byte All-to-All dispatcher (GPU-polled Direct-MR Ring fast path +
    // clean conflict-free 3-phase 1-factorization host-sync DualRailRoceLink fallback).
    bool alltoall_bytes(
        const void* d_in_4q,
        void* d_out_4q,
        size_t quarter_bytes,
        cudaStream_t stream,
        uint32_t seq
    ) {
        if (quarter_bytes == 0u) return true;
        if (!ds41::tp::ring_world(world_size_) || !d_in_4q || !d_out_4q) return false;
        if (poisoned_) return false;
#if defined(DS41_RING_HAS_ALLTOALL_DIRECT_MR)
        if (world_size_ == 2 && ring_direct_active()) {
            return ring_alltoall_bytes(d_in_4q, d_out_4q, quarter_bytes, stream);
        }
        // The ring all-to-all kernels support 2 and 4 ranks. Three ranks use this once per chunk, to crop the decoder tail.
        if (world_size_ == 4 && ring_direct_active()) {
            return ring_alltoall_bytes(d_in_4q, d_out_4q, quarter_bytes, stream);
        }
#endif
        if (!drain_pending_gpu_mr_reads()) return false;
        if (world_size_ == 3) return tp3_host_alltoall_bytes(d_in_4q, d_out_4q, quarter_bytes, stream, seq);

        const auto* d_in_u8 = static_cast<const uint8_t*>(d_in_4q);
        auto* d_out_u8      = static_cast<uint8_t*>(d_out_4q);
        const size_t self_off = static_cast<size_t>(rank_) * quarter_bytes;
        if (d_in_u8 != d_out_u8) {
            if (cudaMemcpyAsync(d_out_u8 + self_off, d_in_u8 + self_off, quarter_bytes,
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return false;
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

        uint32_t chunk_seq = seq * 64u;
        for (int k = 0; k < world_size_ - 1; ++k) {
            const int peer = ds41::comm::ring_peer_rank(rank_, k, world_size_);
            auto* link = peer_links_[static_cast<size_t>(peer)].get();
            if (!link) {
                poisoned_ = true;
                return false;
            }
            const size_t cap = std::min(roce_chunk_bytes_, link->direct_wire_capacity_bytes());
            const uint8_t* src_peer = d_in_u8 + static_cast<size_t>(peer) * quarter_bytes;
            uint8_t* dst_peer       = d_out_u8 + static_cast<size_t>(peer) * quarter_bytes;
            for (size_t off = 0u; off < quarter_bytes; off += cap) {
                const size_t nbytes = std::min(cap, quarter_bytes - off);
                if (cudaMemcpy(link->direct_wire_send_ptr(), src_peer + off, nbytes,
                               cudaMemcpyDeviceToHost) != cudaSuccess) {
                    return false;
                }
                const bool rsbal = rsbal_enabled_ && (nbytes >= 8192u);
                if (!link->exchange_full_duplex(nbytes, chunk_seq++, rsbal)) {
                    poisoned_ = true;
                    return false;
                }
                record_hop_skew(peer, link);
                if (cudaMemcpyAsync(dst_peer + off, link->direct_wire_recv_ptr(), nbytes,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    cudaStreamSynchronize(stream) != cudaSuccess) {
                    return false;
                }
            }
        }
        return true;
    }

    // Unified BF16 AllGather dispatcher — GPU-polled Direct-MR Ring when
    // cluster-agreed `ring_direct && ring_decode_ag`, else clean host-sync `allgather_bytes` fallback!
    bool allgather_bf16(
        const __nv_bfloat16* d_in_local,
        __nv_bfloat16* d_out_all,
        size_t elems_per_rank,
        cudaStream_t stream,
        uint32_t seq
    ) {
        if (elems_per_rank == 0u) return true;
        if (!ds41::comm::ring_world_supported(world_size_) || !d_in_local || !d_out_all) return false;
        if (ring_direct_active() && ring_decode_ag_enabled_) {
            return ring_allgather_bf16(d_in_local, d_out_all, elems_per_rank, stream);
        }
        return allgather_bytes(
            d_in_local, d_out_all, elems_per_rank * sizeof(uint16_t), stream, seq);
    }

    // Exact 0-ULP 4-Rank Rabenseifner FP32-ReduceScatter + (BF16/FP32)-AllGather AllReduce
    //   - Wire volume: 1.125*S with BF16-AG (vs 1.5*S FP32 Rabenseifner, 2.0*S naive hypercube!)
    //   - 0.75*S GPU add work, strictly canonical ((r0 + r1) + (r2 + r3)) FP32 reduction order!
    //   - Bit-for-bit identical after consumer's `__floats2bfloat162_rn` when `bf16_ag_exact == true`!
    //
    // Partition [0..num_elems) into 4 contiguous 16B-aligned quarters Q0, Q1, Q2, Q3 (exact scalar tail on Q3):
    //   Step 0 (RS hop0, peer=rank^1, 0.50*S FP32): 0/2 keep H0 & send H1; 1/3 keep H1 & send H0 -> r0+r1, r2+r3
    //   Step 1 (RS hop1, peer=rank^2, 0.25*S FP32): 0/1 keep Q0/Q2 & send Q1/Q3; 2/3 keep Q1/Q3 & send Q0/Q2 -> (r0+r1)+(r2+r3)
    //   Step 2 (AG hop0, peer=rank^2, 0.125*S BF16 / 0.25*S FP32): exchange reduced quarters -> 0/2 hold H0, 1/3 hold H1
    //   Step 3 (AG hop1, peer=rank^1, 0.25*S  BF16 / 0.50*S FP32): exchange reduced halves -> all 4 ranks hold full exact result!
    bool rabenseifner_allreduce_f32(
        float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq, bool bf16_ag_exact
    ) {
        if (world_size_ != 4 || num_elems < 16u) {
            return hypercube_allreduce_f32_impl(d_buf, num_elems, stream, seq);
        }
        if (poisoned_) return false;

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;
        const bool use_bf16_ag = bf16_ag_exact && ar_bf16_ag_enabled_;

        const int peer0 = rank_ ^ 1;
        const int peer1 = rank_ ^ 2;
        auto* link0 = peer_links_[static_cast<size_t>(peer0)].get();
        auto* link1 = peer_links_[static_cast<size_t>(peer1)].get();
        if (!link0 || !link1) {
            poisoned_ = true;
            return false;
        }

        // 16B-aligned quarter offsets so every float4 mapped kernel stays 16B aligned (exact scalar tail on Q3)
        const ds41::comm::QuarterPartition qp = ds41::comm::make_quarter_partition(num_elems);

        const int half_keep = rank_ & 1;                           // 0 for ranks 0,2; 1 for ranks 1,3
        const int half_send = half_keep ^ 1;
        const int q_keep    = half_keep * 2 + ((rank_ >> 1) & 1);  // r0->Q0, r1->Q2, r2->Q1, r3->Q3
        const int q_send    = q_keep ^ 1;                          // r0->Q1, r1->Q3, r2->Q0, r3->Q2

        uint32_t chunk_seq = seq * 64u;

        const bool d_aligned16 = ((reinterpret_cast<uintptr_t>(d_buf) & 15u) == 0u);
        const bool mapped_fast =
            d_aligned16 &&
            (peer_tx_dev_[static_cast<size_t>(peer0)] != nullptr) &&
            (peer_rx_base_dev_[static_cast<size_t>(peer0)] != nullptr) &&
            (peer_tx_dev_[static_cast<size_t>(peer1)] != nullptr) &&
            (peer_rx_base_dev_[static_cast<size_t>(peer1)] != nullptr);

        if (mapped_fast) {
            float* d_tx0 = peer_tx_dev_[static_cast<size_t>(peer0)];
            uint8_t* d_rx0_base = peer_rx_base_dev_[static_cast<size_t>(peer0)];
            float* d_tx1 = peer_tx_dev_[static_cast<size_t>(peer1)];
            uint8_t* d_rx1_base = peer_rx_base_dev_[static_cast<size_t>(peer1)];

            // Sync incoming compute stream once (also drains any prior async hop1 GPU reads)
            {
                if (!retire_ar_gpu_read_for_stream(stream)) return false;
                auto ts = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                ar_gpu_read_pending_ = false;
                ar_gpu_read_stream_ = nullptr;
                if (prof) prof->allreduce_sync_ms += StepProfileStats::ms_since(ts);
            }

            // Helper for symmetric chunked exchange (handles non-divisible edge Q3 + BF16-AG + chunk pipelining!)
            auto run_step = [&](
                int peer_rank,
                ds41::comm::DualRailRoceLink* link,
                float* d_tx, uint8_t* d_rx_base,
                size_t send_base, size_t send_tot,
                size_t recv_base, size_t recv_tot,
                bool do_reduce, bool local_first, bool async_last_copy
            ) -> bool {
                const bool use_bf16 = (!do_reduce) && use_bf16_ag;
                const size_t elem_bytes = use_bf16 ? sizeof(uint16_t) : sizeof(float);
                // Audit #4 P1: Match host fallback direct wire capacity (kRoceBufBytes - 64B header)
                // so mixed mapped/host ranks always exchange identical RDMA chunk lengths!
                const size_t max_step_elems = (kRoceBufBytes - 64u) / elem_bytes;
                const size_t step_chunk_cap = max_step_elems & ~static_cast<size_t>(3u);
                const size_t max_tot = std::max(send_tot, recv_tot);
                // Zero-risk chunk pipelining: send_base & recv_base are disjoint in all 4 Rabenseifner steps,
                // so chunk c's D2H on d2h_stream_ overlaps with chunk c-1's GPU reduce/unpack on stream!
                const bool pipeline_chunks =
                    (!prof) && (max_tot > step_chunk_cap) && (d2h_stream_ != nullptr) && (chunk_rx_ev_ != nullptr);
                bool prev_rx_pending = false;

                for (size_t off = 0u; off < max_tot; off += step_chunk_cap) {
                    const size_t s_cnt = (off < send_tot) ? std::min(step_chunk_cap, send_tot - off) : 0u;
                    const size_t r_cnt = (off < recv_tot) ? std::min(step_chunk_cap, recv_tot - off) : 0u;
                    const size_t exch_cnt = std::max(s_cnt, r_cnt);
                    const size_t exch_bytes = exch_cnt * elem_bytes;
                    if (exch_bytes > link->direct_wire_capacity_bytes()) {
                        poisoned_ = true;
                        return false;
                    }
                    const bool is_last = (off + step_chunk_cap >= max_tot);

                    // Copy (or exact F32->BF16 RNE convert) send slice from d_buf -> mapped link tx
                    if (s_cnt > 0u) {
                        cudaStream_t copy_st = (pipeline_chunks && off > 0u) ? d2h_stream_ : stream;
                        auto td = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (use_bf16) {
                            ds41_ar_f32_to_bf16_kernel<<<ar_grid_blocks(s_cnt), 256, 0, copy_st>>>(
                                reinterpret_cast<__nv_bfloat16*>(d_tx), d_buf + send_base + off, s_cnt);
                        } else {
                            ds41_ar_copy_f4_kernel<<<ar_grid_blocks(s_cnt), 256, 0, copy_st>>>(
                                d_tx, d_buf + send_base + off, s_cnt);
                        }
                        if (cudaStreamSynchronize(copy_st) != cudaSuccess) return false;
                        if (prof) prof->allreduce_d2h_ms += StepProfileStats::ms_since(td);
                    }

                    // Drain previous chunk's GPU read of the opposite RX slot BEFORE posting this chunk's RoCE,
                    // preventing any 2-slot wrap hazard while keeping D2H(c) 100% overlapped with RX(c-1)!
                    if (prev_rx_pending) {
                        if (cudaEventSynchronize(chunk_rx_ev_) != cudaSuccess) return false;
                        prev_rx_pending = false;
                    }

                    // Full-duplex RoCE exchange (50/50 dual-rail balanced when RSBAL=1 & >= 8 KiB)
                    {
                        auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        const bool rsbal_dual = rsbal_enabled_ && (exch_bytes >= 8192u);
                        if (!link->exchange_full_duplex(exch_bytes, chunk_seq++, rsbal_dual)) {
                            poisoned_ = true;
                            return false;
                        }
                        if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
                        record_hop_skew(peer_rank, link);
                    }

                    // Reduce (FP32) or unpack (BF16->FP32 / FP32 copy) received slice directly into d_buf on GPU
                    if (r_cnt > 0u) {
                        ds41::engram::host_to_gpu_dma_fence();
                        const uint8_t* d_rem_raw = d_rx_base + link->direct_wire_recv_offset();
                        float* d_dst = d_buf + recv_base + off;
                        const int blocks = ar_grid_blocks(r_cnt);
                        if (do_reduce) {
                            auto ta = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                            const float* d_rem = reinterpret_cast<const float*>(d_rem_raw);
                            const float* d_a = local_first ? d_dst : d_rem;
                            const float* d_b = local_first ? d_rem : d_dst;
                            ds41_ar_add_mapped_f32_kernel<<<blocks, 256, 0, stream>>>(d_dst, d_a, d_b, r_cnt);
                            if (pipeline_chunks && !is_last) {
                                if (cudaEventRecord(chunk_rx_ev_, stream) != cudaSuccess) return false;
                                prev_rx_pending = true;
                            } else {
                                if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                            }
                            if (prof) prof->allreduce_cpu_add_ms += StepProfileStats::ms_since(ta);
                        } else {
                            auto th = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                            if (use_bf16) {
                                ds41_ar_bf16_to_f32_kernel<<<blocks, 256, 0, stream>>>(
                                    d_dst, reinterpret_cast<const __nv_bfloat16*>(d_rem_raw), r_cnt);
                            } else {
                                ds41_ar_copy_f4_kernel<<<blocks, 256, 0, stream>>>(
                                    d_dst, reinterpret_cast<const float*>(d_rem_raw), r_cnt);
                            }
                            if (async_last_copy && is_last) {
                                if (!record_ar_gpu_read_event(stream)) return false;
                                if (prof) {
                                    if (cudaStreamSynchronize(stream) != cudaSuccess) {
                                        ar_gpu_read_unproven_ = true;
                                        return false;
                                    }
                                    ar_gpu_read_pending_ = false;
                                    ar_gpu_read_stream_ = nullptr;
                                    prof->allreduce_h2d_ms += StepProfileStats::ms_since(th);
                                }
                            } else if (pipeline_chunks && !is_last) {
                                if (cudaEventRecord(chunk_rx_ev_, stream) != cudaSuccess) return false;
                                prev_rx_pending = true;
                            } else {
                                if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                                if (prof) prof->allreduce_h2d_ms += StepProfileStats::ms_since(th);
                            }
                        }
                    }
                }
                if (prev_rx_pending) {
                    if (cudaEventSynchronize(chunk_rx_ev_) != cudaSuccess) return false;
                }
                return true;
            };

            // Step 0: ReduceScatter hop 0 on link0 (0.50 * S FP32) -> exact r0+r1 / r2+r3
            if (!run_step(peer0, link0, d_tx0, d_rx0_base,
                          qp.h_off[half_send], qp.h_len[half_send],
                          qp.h_off[half_keep], qp.h_len[half_keep],
                          true, rank_ < peer0, false)) return false;
            // Step 1: ReduceScatter hop 1 on link1 (0.25 * S FP32) -> exact (r0+r1)+(r2+r3)
            if (!run_step(peer1, link1, d_tx1, d_rx1_base,
                          qp.q_off[q_send], qp.q_len[q_send],
                          qp.q_off[q_keep], qp.q_len[q_keep],
                          true, rank_ < peer1, false)) return false;
            // Step 2: AllGather hop 0 on link1 (0.125 * S BF16 or 0.25 * S FP32)
            if (!run_step(peer1, link1, d_tx1, d_rx1_base,
                          qp.q_off[q_keep], qp.q_len[q_keep],
                          qp.q_off[q_send], qp.q_len[q_send],
                          false, false, false)) return false;
            // Step 3: AllGather hop 1 on link0 (0.25 * S BF16 or 0.50 * S FP32, async last GPU copy!)
            if (!run_step(peer0, link0, d_tx0, d_rx0_base,
                          qp.h_off[half_keep], qp.h_len[half_keep],
                          qp.h_off[half_send], qp.h_len[half_send],
                          false, false, true)) return false;

            maybe_flush_skew();
            return cudaGetLastError() == cudaSuccess;
        }

        // Fallback path (non-mapped MRs): CUDA-pinned h_ar_buf_ + 8-thread NEON exact add & BF16 RNE
        {
            if (!retire_ar_gpu_read_for_stream(stream)) return false;
            auto ts = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            ar_gpu_read_pending_ = false;
            ar_gpu_read_stream_ = nullptr;
            if (prof) prof->allreduce_sync_ms += StepProfileStats::ms_since(ts);
        }
        const size_t total_bytes = num_elems * sizeof(float);
        if (!h_ar_buf_.ensure(num_elems)) return false;
        {
            auto td = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (cudaMemcpyAsync(h_ar_buf_.data(), d_buf, total_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                return false;
            }
            if (prof) prof->allreduce_d2h_ms += StepProfileStats::ms_since(td);
        }

        auto run_host_step = [&](
            int peer_rank,
            ds41::comm::DualRailRoceLink* link,
            size_t send_base, size_t send_tot,
            size_t recv_base, size_t recv_tot,
            bool do_reduce, bool local_first
        ) -> bool {
            const bool use_bf16 = (!do_reduce) && use_bf16_ag;
            const size_t elem_bytes = use_bf16 ? sizeof(uint16_t) : sizeof(float);
            const size_t max_step_elems = kRoceBufBytes / elem_bytes;
            const size_t step_chunk_cap = (max_step_elems > 32u)
                ? ((max_step_elems - 16u) & ~static_cast<size_t>(3u))
                : max_step_elems;
            const size_t max_tot = std::max(send_tot, recv_tot);
            for (size_t off = 0u; off < max_tot; off += step_chunk_cap) {
                const size_t s_cnt = (off < send_tot) ? std::min(step_chunk_cap, send_tot - off) : 0u;
                const size_t r_cnt = (off < recv_tot) ? std::min(step_chunk_cap, recv_tot - off) : 0u;
                const size_t exch_cnt = std::max(s_cnt, r_cnt);
                const size_t exch_bytes = exch_cnt * elem_bytes;
                if (exch_bytes > link->direct_wire_capacity_bytes()) {
                    poisoned_ = true;
                    return false;
                }
                if (s_cnt > 0u) {
                    const float* src = h_ar_buf_.data() + send_base + off;
                    if (use_bf16) {
                        auto* tx_bf16 = reinterpret_cast<uint16_t*>(link->direct_wire_send_ptr());
                        if (s_cnt >= 65536u) {
                            ar_pool_.parallel_for(s_cnt, 16384u, [&](size_t s, size_t e) {
                                ds41::comm::ds41_f32_to_bf16_rn_vec(src + s, tx_bf16 + s, e - s);
                            });
                        } else {
                            ds41::comm::ds41_f32_to_bf16_rn_vec(src, tx_bf16, s_cnt);
                        }
                    } else {
                        std::memcpy(link->direct_wire_send_ptr(), src, s_cnt * sizeof(float));
                    }
                }
                {
                    auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    const bool rsbal_dual = rsbal_enabled_ && (exch_bytes >= 8192u);
                    if (!link->exchange_full_duplex(exch_bytes, chunk_seq++, rsbal_dual)) {
                        poisoned_ = true;
                        return false;
                    }
                    if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
                    record_hop_skew(peer_rank, link);
                }
                if (r_cnt > 0u) {
                    float* dst = h_ar_buf_.data() + recv_base + off;
                    if (do_reduce) {
                        auto ta = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        const float* rem = reinterpret_cast<const float*>(link->direct_wire_recv_ptr());
                        const float* a = local_first ? dst : rem;
                        const float* b = local_first ? rem : dst;
                        if (r_cnt >= 65536u) {
                            ar_pool_.parallel_for(r_cnt, 16384u, [&](size_t s, size_t e) {
                                ds41::comm::ds41_add_f32_exact(a + s, b + s, dst + s, e - s);
                            });
                        } else {
                            ds41::comm::ds41_add_f32_exact(a, b, dst, r_cnt);
                        }
                        if (prof) prof->allreduce_cpu_add_ms += StepProfileStats::ms_since(ta);
                    } else if (use_bf16) {
                        const auto* rem_bf16 = reinterpret_cast<const uint16_t*>(link->direct_wire_recv_ptr());
                        if (r_cnt >= 65536u) {
                            ar_pool_.parallel_for(r_cnt, 16384u, [&](size_t s, size_t e) {
                                ds41::comm::ds41_bf16_to_f32_vec(rem_bf16 + s, dst + s, e - s);
                            });
                        } else {
                            ds41::comm::ds41_bf16_to_f32_vec(rem_bf16, dst, r_cnt);
                        }
                    } else {
                        std::memcpy(dst, link->direct_wire_recv_ptr(), r_cnt * sizeof(float));
                    }
                }
            }
            return true;
        };

        if (!run_host_step(peer0, link0, qp.h_off[half_send], qp.h_len[half_send], qp.h_off[half_keep], qp.h_len[half_keep], true, rank_ < peer0)) return false;
        if (!run_host_step(peer1, link1, qp.q_off[q_send],    qp.q_len[q_send],    qp.q_off[q_keep],    qp.q_len[q_keep],    true, rank_ < peer1)) return false;
        if (!run_host_step(peer1, link1, qp.q_off[q_keep],    qp.q_len[q_keep],    qp.q_off[q_send],    qp.q_len[q_send],    false, false)) return false;
        if (!run_host_step(peer0, link0, qp.h_off[half_keep], qp.h_len[half_keep], qp.h_off[half_send], qp.h_len[half_send], false, false)) return false;

        maybe_flush_skew();
        auto th = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (cudaMemcpyAsync(d_buf, h_ar_buf_.data(), total_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        if (prof) prof->allreduce_h2d_ms += StepProfileStats::ms_since(th);
        return true;
    }

    // Exact 0-ULP Sequence-Parallel FP32 ReduceScatter -> RNE BF16 (W=4, 0.75*S wire!):
    //   - Natural quarter ownership: rank r receives contiguous Q_r = [r*(total_elems/4), (r+1)*(total_elems/4))
    //   - Exact canonical FP32 summation order: ((r0 + r1) + (r2 + r3)) -> RNE BF16 (`__floats2bfloat162_rn`)!
    //   - Step 0 (peer0 = rank^1, 0.50*S FP32): even ranks keep {Q0,Q2} & send {Q1,Q3}; odd ranks keep {Q1,Q3} & send {Q0,Q2}
    //   - Step 1 (peer1 = rank^2, 0.25*S FP32): r0/r1 keep Q0/Q1 & send Q2/Q3; r2/r3 keep Q2/Q3 & send Q0/Q1
    //     with fused canonical add + IEEE RNE BF16 pack straight into `d_out_bf16`!
    //   - 50/50 dual-rail RSBAL (`>= 8 KiB`), read-only `d_in`, zero-copy hop0->hop1 chaining when 2*Q*4B <= MR!
    // 1-hop host-sync ReduceScatter fallback for W == 2 (never touches peer1 = rank ^ 2!).
    // Sums canonical (r0 + r1) -> RNE BF16 on rank_'s half [rank_ * q_elems, (rank_ + 1) * q_elems).
    bool tp2_host_reducescatter_f32_to_bf16(
        const float* d_in, uint16_t* d_out_bf16, size_t q_elems, cudaStream_t stream, uint32_t seq
    ) {
        const int peer0 = rank_ ^ 1;
        auto* link0 = peer_links_[static_cast<size_t>(peer0)].get();
        if (!link0) { poisoned_ = true; return false; }

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        const size_t keep_off = static_cast<size_t>(rank_) * q_elems;
        const size_t send_off = static_cast<size_t>(peer0) * q_elems;
        const bool local_first = (rank_ < peer0);
        uint32_t chunk_seq = seq * 64u;
        const size_t chunk_cap = std::max<size_t>(4u, (roce_chunk_bytes_ / sizeof(float)) & ~static_cast<size_t>(3u));

        const bool aligned16 =
            ((reinterpret_cast<uintptr_t>(d_in) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(d_out_bf16) & 15u) == 0u) &&
            ((q_elems & 3u) == 0u);
        const bool mapped_fast =
            aligned16 &&
            (peer_tx_dev_[static_cast<size_t>(peer0)] != nullptr) &&
            (peer_rx_base_dev_[static_cast<size_t>(peer0)] != nullptr);

        if (mapped_fast) {
            float* d_tx0 = peer_tx_dev_[static_cast<size_t>(peer0)];
            uint8_t* d_rx0_base = peer_rx_base_dev_[static_cast<size_t>(peer0)];
            if (!retire_ar_gpu_read_for_stream(stream)) return false;
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            ar_gpu_read_pending_ = false;
            ar_gpu_read_stream_ = nullptr;
            for (size_t off = 0u; off < q_elems; off += chunk_cap) {
                const size_t cnt = std::min(chunk_cap, q_elems - off);
                const size_t nbytes = cnt * sizeof(float);
                if (nbytes > link0->direct_wire_capacity_bytes()) { poisoned_ = true; return false; }
                const bool is_last = (off + chunk_cap >= q_elems);
                const int blk = ar_grid_blocks(cnt);
                ds41_ar_copy_f4_kernel<<<blk, 256, 0, stream>>>(d_tx0, d_in + send_off + off, cnt);
                if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                const bool rsbal = rsbal_enabled_ && (nbytes >= ring_rsbal_min_bytes_);
                if (!link0->exchange_full_duplex(nbytes, chunk_seq++, rsbal)) { poisoned_ = true; return false; }
                record_hop_skew(peer0, link0);
                ds41::engram::host_to_gpu_dma_fence();
                const float* d_rx0 = reinterpret_cast<const float*>(d_rx0_base + link0->direct_wire_recv_offset());
                const float* d_loc = d_in + keep_off + off;
                ds41_ar_add_mapped_f32_to_bf16_kernel<<<blk, 256, 0, stream>>>(
                    d_out_bf16 + off,
                    local_first ? d_loc : d_rx0,
                    local_first ? d_rx0 : d_loc,
                    cnt);
                if (is_last && hop1_done_ev_) {
                    if (!record_ar_gpu_read_event(stream)) return false;
                } else {
                    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                }
            }
            maybe_flush_skew();
            return cudaGetLastError() == cudaSuccess;
        }

        if (!retire_ar_gpu_read_for_stream(stream)) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        ar_gpu_read_pending_ = false;
        ar_gpu_read_stream_ = nullptr;
        if (!h_ar_buf_.ensure(2u * q_elems) || !h_ar_pair_.ensure(q_elems)) return false;
        if (cudaMemcpyAsync(h_ar_buf_.data(), d_in, 2u * q_elems * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        auto* h_out_bf16 = reinterpret_cast<uint16_t*>(h_ar_pair_.data());
        for (size_t off = 0u; off < q_elems; off += chunk_cap) {
            const size_t cnt = std::min(chunk_cap, q_elems - off);
            const size_t nbytes = cnt * sizeof(float);
            if (nbytes > link0->direct_wire_capacity_bytes()) { poisoned_ = true; return false; }
            std::memcpy(link0->direct_wire_send_ptr(), h_ar_buf_.data() + send_off + off, nbytes);
            const bool rsbal = rsbal_enabled_ && (nbytes >= ring_rsbal_min_bytes_);
            if (!link0->exchange_full_duplex(nbytes, chunk_seq++, rsbal)) { poisoned_ = true; return false; }
            const float* rem = reinterpret_cast<const float*>(link0->direct_wire_recv_ptr());
            const float* loc = h_ar_buf_.data() + keep_off + off;
            const float* a = local_first ? loc : rem;
            const float* b = local_first ? rem : loc;
            const float* src_r[4]{a, b, nullptr, nullptr};
            if (cnt >= 65536u) {
                ar_pool_.parallel_for(cnt, 16384u, [&](size_t s, size_t e) {
                    ds41::comm::ds41_ring_add_ranks_f32_to_bf16_rn(src_r, 2, s, h_out_bf16 + off, e - s);
                });
            } else {
                ds41::comm::ds41_ring_add_ranks_f32_to_bf16_rn(src_r, 2, 0u, h_out_bf16 + off, cnt);
            }
        }
        return cudaMemcpyAsync(d_out_bf16, h_out_bf16, q_elems * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream) == cudaSuccess &&
               cudaStreamSynchronize(stream) == cudaSuccess;
    }

    // 1-hop host-sync Byte AllGather fallback for W == 2 (never touches peer1 = rank ^ 2!).
    bool tp2_host_allgather_bytes(
        const void* d_in_quarter, void* d_out_full, size_t quarter_bytes, cudaStream_t stream, uint32_t seq
    ) {
        const int peer0 = rank_ ^ 1;
        auto* link0 = peer_links_[static_cast<size_t>(peer0)].get();
        if (!link0) return false;
        auto* d_out_u8 = static_cast<uint8_t*>(d_out_full);
        const auto* d_in_u8 = static_cast<const uint8_t*>(d_in_quarter);
        uint8_t* d_self = d_out_u8 + static_cast<size_t>(rank_) * quarter_bytes;
        uint8_t* d_peer = d_out_u8 + static_cast<size_t>(peer0) * quarter_bytes;
        if (d_in_u8 != d_self) {
            if (cudaMemcpyAsync(d_self, d_in_u8, quarter_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return false;
            }
        }
        if (!retire_ar_gpu_read_for_stream(stream)) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        ar_gpu_read_pending_ = false;
        ar_gpu_read_stream_ = nullptr;

        uint32_t chunk_seq = seq * 64u;
        const size_t cap = std::min(roce_chunk_bytes_, link0->direct_wire_capacity_bytes());
        const bool mapped_fast =
            (peer_tx_dev_[static_cast<size_t>(peer0)] != nullptr) &&
            (peer_rx_base_dev_[static_cast<size_t>(peer0)] != nullptr);
        if (mapped_fast) {
            auto* d_tx_u8 = reinterpret_cast<uint8_t*>(peer_tx_dev_[static_cast<size_t>(peer0)]);
            uint8_t* d_rx_base = peer_rx_base_dev_[static_cast<size_t>(peer0)];
            for (size_t off = 0u; off < quarter_bytes; off += cap) {
                const size_t nbytes = std::min(cap, quarter_bytes - off);
                const bool is_last = (off + cap >= quarter_bytes);
                const int blk = ar_grid_blocks((nbytes + 3u) >> 2);
                ds41_ar_copy_bytes_kernel<<<blk, 256, 0, stream>>>(d_tx_u8, d_self + off, nbytes);
                if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                const bool rsbal = rsbal_enabled_ && (nbytes >= ring_rsbal_min_bytes_);
                if (!link0->exchange_full_duplex(nbytes, chunk_seq++, rsbal)) return false;
                record_hop_skew(peer0, link0);
                ds41::engram::host_to_gpu_dma_fence();
                const uint8_t* d_rx_u8 = d_rx_base + link0->direct_wire_recv_offset();
                ds41_ar_copy_bytes_kernel<<<blk, 256, 0, stream>>>(d_peer + off, d_rx_u8, nbytes);
                if (is_last && hop1_done_ev_) {
                    if (!record_ar_gpu_read_event(stream)) return false;
                } else {
                    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                }
            }
            maybe_flush_skew();
            return cudaGetLastError() == cudaSuccess;
        }
        for (size_t off = 0u; off < quarter_bytes; off += cap) {
            const size_t nbytes = std::min(cap, quarter_bytes - off);
            if (cudaMemcpyAsync(link0->direct_wire_send_ptr(), d_self + off, nbytes,
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                return false;
            }
            const bool rsbal = rsbal_enabled_ && (nbytes >= ring_rsbal_min_bytes_);
            if (!link0->exchange_full_duplex(nbytes, chunk_seq++, rsbal)) return false;
            if (cudaMemcpyAsync(d_peer + off, link0->direct_wire_recv_ptr(), nbytes,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                return false;
            }
        }
        return true;
    }

    bool reducescatter_f32_to_bf16(
        const float* d_in, uint16_t* d_out_bf16, size_t total_elems, cudaStream_t stream, uint32_t seq
    ) {
        if (total_elems == 0u) return true;
        if (!ds41::tp::ring_world(world_size_) || (total_elems % static_cast<size_t>(world_size_)) != 0u ||
            !d_in || !d_out_bf16) return false;
        if (poisoned_) return false;

        // Non-blocking async GPU-polled Direct-MR Ring ReduceScatter!
        // Eliminates ALL host cudaStreamSynchronize stalls and unlocks true W2 compute-comm overlap.
        // Uses 0-ULP ~1.78x CDFP-16 wire codec when cluster-agreed (`DS41_CDFP16_RS=1`,
        // W == 4, `elems_per_rank >= cdfp16_rs_min_elems_`), with instant fallback to FP32 RS!
        if (ring_direct_active() && ring_prefill_rs_enabled_) {
            const size_t q_elems_chk = total_elems / static_cast<size_t>(world_size_);
            if (cdfp16_rs_enabled_ && cdfp16_ws_.ready() && q_elems_chk >= cdfp16_rs_min_elems_) {
                return ring_reducescatter_cdfp16_to_bf16(d_in, d_out_bf16, total_elems, stream);
            }
            return ring_reducescatter_f32_to_bf16(d_in, d_out_bf16, total_elems, stream);
        }

        if (!drain_pending_gpu_mr_reads()) return false;
        if (world_size_ == 3) return tp3_host_reducescatter_f32_to_bf16(d_in, d_out_bf16, total_elems / 3u, stream, seq);
        if (world_size_ == 2) return tp2_host_reducescatter_f32_to_bf16(d_in, d_out_bf16, total_elems / 2u, stream, seq);

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        const int peer0 = rank_ ^ 1;
        const int peer1 = rank_ ^ 2;
        auto* link0 = peer_links_[static_cast<size_t>(peer0)].get();
        auto* link1 = peer_links_[static_cast<size_t>(peer1)].get();
        if (!link0 || !link1) {
            poisoned_ = true;
            return false;
        }

        const size_t q_elems = total_elems / 4u;
        const int parity = rank_ & 1;           // 0 for r0,r2; 1 for r1,r3
        const int hi_bit = (rank_ >> 1) & 1;    // 0 for r0,r1; 1 for r2,r3
        const size_t keep_q0_off = static_cast<size_t>(parity) * q_elems;
        const size_t keep_q1_off = static_cast<size_t>(parity + 2) * q_elems;
        const size_t send_q0_off = static_cast<size_t>(parity ^ 1) * q_elems;
        const size_t send_q1_off = static_cast<size_t>((parity ^ 1) + 2) * q_elems;
        const bool local_first0 = (rank_ < peer0);
        const bool local_first1 = (rank_ < peer1);

        uint32_t chunk_seq = seq * 64u;
        const bool aligned16 =
            ((reinterpret_cast<uintptr_t>(d_in) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(d_out_bf16) & 15u) == 0u) &&
            ((q_elems & 3u) == 0u);
        const bool mapped_fast =
            aligned16 &&
            (peer_tx_dev_[static_cast<size_t>(peer0)] != nullptr) &&
            (peer_rx_base_dev_[static_cast<size_t>(peer0)] != nullptr) &&
            (peer_tx_dev_[static_cast<size_t>(peer1)] != nullptr) &&
            (peer_rx_base_dev_[static_cast<size_t>(peer1)] != nullptr);

        if (mapped_fast) {
            // P0-3: Keep wire packetization 100% identical to host fallback across ALL
            // payload sizes (always 2x `run_step0_half()` XOR-1 exchanges + 1x XOR-2 exchange,
            // chunked by `chunk_cap`) so mixed mapped-MR and POSIX-fallback peers never mismatch!
            const size_t need_scratch = 2u * q_elems;
            if (d_rs_scratch_elems_ < need_scratch) {
                if (d_rs_scratch_) {
                    (void)cudaFree(d_rs_scratch_);
                    d_rs_scratch_ = nullptr;
                    d_rs_scratch_elems_ = 0u;
                }
                if (cudaMalloc(&d_rs_scratch_, need_scratch * sizeof(float)) != cudaSuccess) return false;
                d_rs_scratch_elems_ = need_scratch;
            }

            float* d_tx0 = peer_tx_dev_[static_cast<size_t>(peer0)];
            uint8_t* d_rx0_base = peer_rx_base_dev_[static_cast<size_t>(peer0)];
            float* d_tx1 = peer_tx_dev_[static_cast<size_t>(peer1)];
            uint8_t* d_rx1_base = peer_rx_base_dev_[static_cast<size_t>(peer1)];

            {
                if (!retire_ar_gpu_read_for_stream(stream)) return false;
                auto ts = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                ar_gpu_read_pending_ = false;
                ar_gpu_read_stream_ = nullptr;
                if (prof) prof->allreduce_sync_ms += StepProfileStats::ms_since(ts);
            }

            const size_t chunk_cap = std::max<size_t>(4u, (roce_chunk_bytes_ / sizeof(float)) & ~static_cast<size_t>(3u));
            auto run_step0_half = [&](size_t s_off, size_t k_off, float* dst_slot) -> bool {
                for (size_t off = 0u; off < q_elems; off += chunk_cap) {
                    const size_t cnt = std::min(chunk_cap, q_elems - off);
                    const size_t nbytes = cnt * sizeof(float);
                    if (nbytes > link0->direct_wire_capacity_bytes()) { poisoned_ = true; return false; }
                    const int blk = ar_grid_blocks(cnt);
                    {
                        auto td = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        ds41_ar_copy_f4_kernel<<<blk, 256, 0, stream>>>(d_tx0, d_in + s_off + off, cnt);
                        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                        if (prof) prof->allreduce_d2h_ms += StepProfileStats::ms_since(td);
                    }
                    {
                        auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        const bool rsbal = rsbal_enabled_ && (nbytes >= 8192u);
                        if (!link0->exchange_full_duplex(nbytes, chunk_seq++, rsbal)) { poisoned_ = true; return false; }
                        if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
                        record_hop_skew(peer0, link0);
                    }
                    ds41::engram::host_to_gpu_dma_fence();
                    const float* d_rx0 = reinterpret_cast<const float*>(d_rx0_base + link0->direct_wire_recv_offset());
                    const float* d_loc = d_in + k_off + off;
                    {
                        auto ta = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        ds41_ar_add_mapped_f32_kernel<<<blk, 256, 0, stream>>>(
                            dst_slot + off,
                            local_first0 ? d_loc : d_rx0,
                            local_first0 ? d_rx0 : d_loc,
                            cnt);
                        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                        if (prof) prof->allreduce_cpu_add_ms += StepProfileStats::ms_since(ta);
                    }
                }
                return true;
            };
            if (!run_step0_half(send_q0_off, keep_q0_off, d_rs_scratch_)) return false;
            if (!run_step0_half(send_q1_off, keep_q1_off, d_rs_scratch_ + q_elems)) return false;

            const float* d_keep1 = d_rs_scratch_ + static_cast<size_t>(hi_bit) * q_elems;
            const float* d_send1 = d_rs_scratch_ + static_cast<size_t>(hi_bit ^ 1) * q_elems;
            for (size_t off = 0u; off < q_elems; off += chunk_cap) {
                const size_t cnt = std::min(chunk_cap, q_elems - off);
                const size_t nbytes = cnt * sizeof(float);
                if (nbytes > link1->direct_wire_capacity_bytes()) { poisoned_ = true; return false; }
                const bool is_last = (off + chunk_cap >= q_elems);
                const int blk = ar_grid_blocks(cnt);
                {
                    auto td = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    ds41_ar_copy_f4_kernel<<<blk, 256, 0, stream>>>(d_tx1, d_send1 + off, cnt);
                    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                    if (prof) prof->allreduce_d2h_ms += StepProfileStats::ms_since(td);
                }
                {
                    auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    const bool rsbal = rsbal_enabled_ && (nbytes >= 8192u);
                    if (!link1->exchange_full_duplex(nbytes, chunk_seq++, rsbal)) { poisoned_ = true; return false; }
                    if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
                    record_hop_skew(peer1, link1);
                }
                ds41::engram::host_to_gpu_dma_fence();
                const float* d_rx1 = reinterpret_cast<const float*>(d_rx1_base + link1->direct_wire_recv_offset());
                const float* d_loc1 = d_keep1 + off;
                {
                    auto th = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    ds41_ar_add_mapped_f32_to_bf16_kernel<<<blk, 256, 0, stream>>>(
                        d_out_bf16 + off,
                        local_first1 ? d_loc1 : d_rx1,
                        local_first1 ? d_rx1 : d_loc1,
                        cnt);
                    if (is_last && hop1_done_ev_) {
                        if (!record_ar_gpu_read_event(stream)) return false;
                        if (prof) {
                            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                                ar_gpu_read_unproven_ = true;
                                return false;
                            }
                            ar_gpu_read_pending_ = false;
                            ar_gpu_read_stream_ = nullptr;
                            prof->allreduce_h2d_ms += StepProfileStats::ms_since(th);
                        }
                    } else {
                        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                        if (prof) prof->allreduce_h2d_ms += StepProfileStats::ms_since(th);
                    }
                }
            }
            maybe_flush_skew();
            return cudaGetLastError() == cudaSuccess;
        }

        // Non-mapped pinned-host fallback (0-ULP exact via ds41_add_f32_exact + ds41_f32_to_bf16_rn_vec!)
        if (!retire_ar_gpu_read_for_stream(stream)) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        ar_gpu_read_pending_ = false;
        ar_gpu_read_stream_ = nullptr;
        if (!h_ar_buf_.ensure(total_elems) || !h_ar_pair_.ensure(2u * q_elems)) return false;
        if (cudaMemcpyAsync(h_ar_buf_.data(), d_in, total_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        const size_t chunk_cap = std::max<size_t>(4u, (roce_chunk_bytes_ / sizeof(float)) & ~static_cast<size_t>(3u));
        auto run_host_step0 = [&](size_t s_off, size_t k_off, float* dst_slot) -> bool {
            for (size_t off = 0u; off < q_elems; off += chunk_cap) {
                const size_t cnt = std::min(chunk_cap, q_elems - off);
                const size_t nbytes = cnt * sizeof(float);
                if (nbytes > link0->direct_wire_capacity_bytes()) { poisoned_ = true; return false; }
                std::memcpy(link0->direct_wire_send_ptr(), h_ar_buf_.data() + s_off + off, nbytes);
                const bool rsbal = rsbal_enabled_ && (nbytes >= 8192u);
                if (!link0->exchange_full_duplex(nbytes, chunk_seq++, rsbal)) { poisoned_ = true; return false; }
                const float* rem = reinterpret_cast<const float*>(link0->direct_wire_recv_ptr());
                const float* loc = h_ar_buf_.data() + k_off + off;
                const float* a = local_first0 ? loc : rem;
                const float* b = local_first0 ? rem : loc;
                if (cnt >= 65536u) {
                    ar_pool_.parallel_for(cnt, 16384u, [&](size_t s, size_t e) {
                        ds41::comm::ds41_add_f32_exact(a + s, b + s, dst_slot + off + s, e - s);
                    });
                } else {
                    ds41::comm::ds41_add_f32_exact(a, b, dst_slot + off, cnt);
                }
            }
            return true;
        };
        if (!run_host_step0(send_q0_off, keep_q0_off, h_ar_pair_.data())) return false;
        if (!run_host_step0(send_q1_off, keep_q1_off, h_ar_pair_.data() + q_elems)) return false;

        float* h_keep1 = h_ar_pair_.data() + static_cast<size_t>(hi_bit) * q_elems;
        const float* h_send1 = h_ar_pair_.data() + static_cast<size_t>(hi_bit ^ 1) * q_elems;
        auto* h_out_bf16 = reinterpret_cast<uint16_t*>(h_ar_buf_.data());
        for (size_t off = 0u; off < q_elems; off += chunk_cap) {
            const size_t cnt = std::min(chunk_cap, q_elems - off);
            const size_t nbytes = cnt * sizeof(float);
            if (nbytes > link1->direct_wire_capacity_bytes()) { poisoned_ = true; return false; }
            std::memcpy(link1->direct_wire_send_ptr(), h_send1 + off, nbytes);
            const bool rsbal = rsbal_enabled_ && (nbytes >= 8192u);
            if (!link1->exchange_full_duplex(nbytes, chunk_seq++, rsbal)) { poisoned_ = true; return false; }
            const float* rem = reinterpret_cast<const float*>(link1->direct_wire_recv_ptr());
            const float* a = local_first1 ? (h_keep1 + off) : rem;
            const float* b = local_first1 ? rem : (h_keep1 + off);
            if (cnt >= 65536u) {
                ar_pool_.parallel_for(cnt, 16384u, [&](size_t s, size_t e) {
                    ds41::comm::ds41_add_f32_exact(a + s, b + s, h_keep1 + off + s, e - s);
                    ds41::comm::ds41_f32_to_bf16_rn_vec(h_keep1 + off + s, h_out_bf16 + off + s, e - s);
                });
            } else {
                ds41::comm::ds41_add_f32_exact(a, b, h_keep1 + off, cnt);
                ds41::comm::ds41_f32_to_bf16_rn_vec(h_keep1 + off, h_out_bf16 + off, cnt);
            }
        }
        return cudaMemcpyAsync(d_out_bf16, h_out_bf16, q_elems * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream) == cudaSuccess &&
               cudaStreamSynchronize(stream) == cudaSuccess;
    }

    // Exact 0-ULP 2-Step Rabenseifner Byte AllGather (W=4, 0.75*full wire!):
    //   - Assembles rank r's `d_in_quarter[0..quarter_bytes)` into `d_out_full[r*qb .. (r+1)*qb)`.
    //   - Zero local copy when `d_in_quarter == static_cast<uint8_t*>(d_out_full) + rank_ * quarter_bytes`.
    //   - Step 0 (peer0 = rank^1, 0.25*full): exchange single quarters -> r0/r1 hold [Q0,Q1], r2/r3 hold [Q2,Q3].
    //   - Step 1 (peer1 = rank^2, 0.50*full): exchange halves -> all 4 ranks hold [Q0,Q1,Q2,Q3].
    //   - 50/50 dual-rail RSBAL (`>= 8 KiB`), GPU-direct mapped-MR fast path + pinned host fallback!
    bool allgather_bytes(
        const void* d_in_quarter, void* d_out_full, size_t quarter_bytes, cudaStream_t stream, uint32_t seq
    ) {
        if (quarter_bytes == 0u) return true;
        auto fail_ag = [&]() noexcept -> bool {
            poison_and_abort_ctrl();
            return false;
        };
        if (!ds41::tp::ring_world(world_size_) || !d_in_quarter || !d_out_full) return fail_ag();
        if (poisoned_) return fail_ag();
#if defined(DS41_RING_HAS_ALLGATHER_BYTES)
        if (ring_direct_active() && ring_prefill_ag_enabled_) {
            if (!ring_allgather_bytes(d_in_quarter, d_out_full, quarter_bytes, stream)) {
                return fail_ag();
            }
            return true;
        }
#endif
        if (!drain_pending_gpu_mr_reads()) return fail_ag();
        if (world_size_ == 3) {
            return tp3_host_allgather_bytes(d_in_quarter, d_out_full, quarter_bytes, stream, seq) || fail_ag();
        }
        if (world_size_ == 2) {
            return tp2_host_allgather_bytes(d_in_quarter, d_out_full, quarter_bytes, stream, seq) || fail_ag();
        }

        const int peer0 = rank_ ^ 1;
        const int peer1 = rank_ ^ 2;
        auto* link0 = peer_links_[static_cast<size_t>(peer0)].get();
        auto* link1 = peer_links_[static_cast<size_t>(peer1)].get();
        if (!link0 || !link1) {
            return fail_ag();
        }

        auto* d_out_u8 = static_cast<uint8_t*>(d_out_full);
        const auto* d_in_u8 = static_cast<const uint8_t*>(d_in_quarter);
        uint8_t* d_self = d_out_u8 + static_cast<size_t>(rank_) * quarter_bytes;
        if (d_in_u8 != d_self) {
            if (cudaMemcpyAsync(d_self, d_in_u8, quarter_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return fail_ag();
            }
        }

        const int my_half = (rank_ >> 1) & 1;
        const int peer_half = my_half ^ 1;
        uint32_t chunk_seq = seq * 64u;

        const bool mapped_fast =
            (peer_tx_dev_[static_cast<size_t>(peer0)] != nullptr) &&
            (peer_rx_base_dev_[static_cast<size_t>(peer0)] != nullptr) &&
            (peer_tx_dev_[static_cast<size_t>(peer1)] != nullptr) &&
            (peer_rx_base_dev_[static_cast<size_t>(peer1)] != nullptr);

        if (mapped_fast) {
            if (!retire_ar_gpu_read_for_stream(stream)) return fail_ag();
            if (cudaStreamSynchronize(stream) != cudaSuccess) return fail_ag();
            ar_gpu_read_pending_ = false;
            ar_gpu_read_stream_ = nullptr;

            auto run_ag_step = [&](
                int peer_rank,
                ds41::comm::DualRailRoceLink* link,
                uint8_t* d_tx_u8, uint8_t* d_rx_base,
                const uint8_t* d_send, uint8_t* d_recv, size_t tot_bytes,
                bool async_last
            ) noexcept -> bool {
                const size_t cap = std::min(roce_chunk_bytes_, link->direct_wire_capacity_bytes());
                for (size_t off = 0u; off < tot_bytes; off += cap) {
                    const size_t nbytes = std::min(cap, tot_bytes - off);
                    const bool is_last = (off + cap >= tot_bytes);
                    const int blk = ar_grid_blocks((nbytes + 3u) >> 2);
                    ds41_ar_copy_bytes_kernel<<<blk, 256, 0, stream>>>(d_tx_u8, d_send + off, nbytes);
                    if (cudaStreamSynchronize(stream) != cudaSuccess) return fail_ag();

                    const bool rsbal = rsbal_enabled_ && (nbytes >= 8192u);
                    if (!link->exchange_full_duplex(nbytes, chunk_seq++, rsbal)) return fail_ag();
                    record_hop_skew(peer_rank, link);
                    ds41::engram::host_to_gpu_dma_fence();
                    const uint8_t* d_rx_u8 = d_rx_base + link->direct_wire_recv_offset();
                    ds41_ar_copy_bytes_kernel<<<blk, 256, 0, stream>>>(d_recv + off, d_rx_u8, nbytes);
                    if (async_last && is_last && hop1_done_ev_) {
                        if (!record_ar_gpu_read_event(stream)) return fail_ag();
                    } else {
                        if (cudaStreamSynchronize(stream) != cudaSuccess) return fail_ag();
                    }
                }
                return true;
            };

            // Step 0: peer0 = rank^1 (quarter_bytes = 0.25 * full)
            if (!run_ag_step(peer0, link0,
                             reinterpret_cast<uint8_t*>(peer_tx_dev_[static_cast<size_t>(peer0)]),
                             peer_rx_base_dev_[static_cast<size_t>(peer0)],
                             d_out_u8 + static_cast<size_t>(rank_) * quarter_bytes,
                             d_out_u8 + static_cast<size_t>(peer0) * quarter_bytes,
                             quarter_bytes, false)) return false;
            // Step 1: peer1 = rank^2 (2 * quarter_bytes = 0.50 * full)
            if (!run_ag_step(peer1, link1,
                             reinterpret_cast<uint8_t*>(peer_tx_dev_[static_cast<size_t>(peer1)]),
                             peer_rx_base_dev_[static_cast<size_t>(peer1)],
                             d_out_u8 + static_cast<size_t>(my_half) * 2u * quarter_bytes,
                             d_out_u8 + static_cast<size_t>(peer_half) * 2u * quarter_bytes,
                             2u * quarter_bytes, true)) return false;

            maybe_flush_skew();
            if (cudaGetLastError() != cudaSuccess) return fail_ag();
            return true;
        }

        // Non-mapped fallback via cudaMemcpyAsync D2H/H2D
        if (!retire_ar_gpu_read_for_stream(stream)) return fail_ag();
        if (cudaStreamSynchronize(stream) != cudaSuccess) return fail_ag();
        ar_gpu_read_pending_ = false;
        ar_gpu_read_stream_ = nullptr;
        auto run_ag_host_step = [&](
            ds41::comm::DualRailRoceLink* link,
            const uint8_t* d_send, uint8_t* d_recv, size_t tot_bytes
        ) noexcept -> bool {
            const size_t cap = std::min(roce_chunk_bytes_, link->direct_wire_capacity_bytes());
            for (size_t off = 0u; off < tot_bytes; off += cap) {
                const size_t nbytes = std::min(cap, tot_bytes - off);
                if (cudaMemcpyAsync(link->direct_wire_send_ptr(), d_send + off, nbytes,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaStreamSynchronize(stream) != cudaSuccess) {
                    return fail_ag();
                }
                const bool rsbal = rsbal_enabled_ && (nbytes >= 8192u);
                if (!link->exchange_full_duplex(nbytes, chunk_seq++, rsbal)) {
                    return fail_ag();
                }
                if (cudaMemcpyAsync(d_recv + off, link->direct_wire_recv_ptr(), nbytes,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    cudaStreamSynchronize(stream) != cudaSuccess) {
                    return fail_ag();
                }
            }
            return true;
        };
        if (!run_ag_host_step(link0,
                              d_out_u8 + static_cast<size_t>(rank_) * quarter_bytes,
                              d_out_u8 + static_cast<size_t>(peer0) * quarter_bytes,
                              quarter_bytes)) return false;
        if (!run_ag_host_step(link1,
                              d_out_u8 + static_cast<size_t>(my_half) * 2u * quarter_bytes,
                              d_out_u8 + static_cast<size_t>(peer_half) * 2u * quarter_bytes,
                              2u * quarter_bytes)) return false;
        return true;
    }

    // Exact 0-ULP Direct 2-Round 4-Rank Decode FP32-ReduceScatter + (BF16/FP32)-AllGather!
    //   - Uses all 3 direct peer QPs (`rank^1, rank^2, rank^3` — conflict-free 1-factorization of K4)
    //     posted concurrently in ONLY 2 network rounds (same 2 rounds as hypercube, HALF of Rabenseifner!)
    //   - Round 1 (FP32 RS, 0.75*S): each rank sends Q_p to peer p, receives Q_r from all 3 peers,
    //     sums in exact canonical ((r0 + r1) + (r2 + r3)) FP32 order!
    //   - Round 2 (BF16 AG, 0.375*S, or FP32 AG, 0.75*S): broadcasts finished Q_r to all 3 peers!
    //   - Total wire volume: 1.125*S (vs 2.0*S naive hypercube -> -43.75% at C16 M=89!)
    bool direct_2round_allreduce_f32(
        float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq, bool bf16_ag_exact
    ) {
        if (world_size_ != 4 || num_elems < 16u) {
            return hypercube_allreduce_f32_impl(d_buf, num_elems, stream, seq);
        }
        if (poisoned_) return false;

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;
        const bool use_bf16_ag = bf16_ag_exact && ar_bf16_ag_enabled_;

        // Conflict-free 1-factorization order across all 4 ranks: (rank^1), (rank^2), (rank^3)
        const int peers[3] = {rank_ ^ 1, rank_ ^ 2, rank_ ^ 3};
        ds41::comm::DualRailRoceLink* links[3] = {
            peer_links_[static_cast<size_t>(peers[0])].get(),
            peer_links_[static_cast<size_t>(peers[1])].get(),
            peer_links_[static_cast<size_t>(peers[2])].get(),
        };
        if (!links[0] || !links[1] || !links[2]) {
            poisoned_ = true;
            return false;
        }

        const ds41::comm::QuarterPartition qp = ds41::comm::make_quarter_partition(num_elems);
        const size_t max_q_len = qp.q_len[3]; // Q3 >= Q0 = Q1 = Q2
        const size_t max_elems_f32 = kRoceBufBytes / sizeof(float);
        const size_t chunk_cap = max_elems_f32 & ~static_cast<size_t>(3u);
        uint32_t chunk_seq = seq * 64u;

        const bool d_aligned16 = ((reinterpret_cast<uintptr_t>(d_buf) & 15u) == 0u);
        const bool mapped_fast =
            d_aligned16 &&
            (peer_tx_dev_[static_cast<size_t>(peers[0])] != nullptr) &&
            (peer_rx_base_dev_[static_cast<size_t>(peers[0])] != nullptr) &&
            (peer_tx_dev_[static_cast<size_t>(peers[1])] != nullptr) &&
            (peer_rx_base_dev_[static_cast<size_t>(peers[1])] != nullptr) &&
            (peer_tx_dev_[static_cast<size_t>(peers[2])] != nullptr) &&
            (peer_rx_base_dev_[static_cast<size_t>(peers[2])] != nullptr);

        if (mapped_fast) {
            float* d_tx[3] = {
                peer_tx_dev_[static_cast<size_t>(peers[0])],
                peer_tx_dev_[static_cast<size_t>(peers[1])],
                peer_tx_dev_[static_cast<size_t>(peers[2])],
            };
            uint8_t* d_rx_base[3] = {
                peer_rx_base_dev_[static_cast<size_t>(peers[0])],
                peer_rx_base_dev_[static_cast<size_t>(peers[1])],
                peer_rx_base_dev_[static_cast<size_t>(peers[2])],
            };

            for (size_t q_off_c = 0u; q_off_c < max_q_len; q_off_c += chunk_cap) {
                size_t qc_len[4];
                for (int q = 0; q < 4; ++q) {
                    qc_len[q] = (q_off_c < qp.q_len[q]) ? std::min(chunk_cap, qp.q_len[q] - q_off_c) : 0u;
                }
                const size_t exch_cnt[3] = {
                    std::max(qc_len[peers[0]], qc_len[rank_]),
                    std::max(qc_len[peers[1]], qc_len[rank_]),
                    std::max(qc_len[peers[2]], qc_len[rank_]),
                };
                const bool is_last = (q_off_c + chunk_cap >= max_q_len);

                // Round 1 D2H: copy all 3 outgoing FP32 quarters in ONE fused kernel launch!
                const size_t max_send = std::max({qc_len[peers[0]], qc_len[peers[1]], qc_len[peers[2]]});
                if (q_off_c == 0u) {
                    if (prof) {
                        if (!retire_ar_gpu_read_for_stream(stream)) return false;
                        auto ts = std::chrono::steady_clock::now();
                        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                        ar_gpu_read_pending_ = false;
                        ar_gpu_read_stream_ = nullptr;
                        prof->allreduce_sync_ms += StepProfileStats::ms_since(ts);

                        auto td = std::chrono::steady_clock::now();
                        if (max_send > 0u) {
                            ds41_ar_copy3_f4_kernel<<<dim3(ar_grid_blocks(max_send), 3), 256, 0, stream>>>(
                                d_tx[0], d_buf + qp.q_off[peers[0]], qc_len[peers[0]],
                                d_tx[1], d_buf + qp.q_off[peers[1]], qc_len[peers[1]],
                                d_tx[2], d_buf + qp.q_off[peers[2]], qc_len[peers[2]]);
                            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                        }
                        prof->allreduce_d2h_ms += StepProfileStats::ms_since(td);
                    } else {
                        if (ar_gpu_read_unproven_) return false;
                        if (ar_gpu_read_pending_ && hop1_done_ev_) {
                            if (cudaStreamWaitEvent(stream, hop1_done_ev_, 0) != cudaSuccess) {
                                ar_gpu_read_unproven_ = true;
                                return false;
                            }
                        }
                        if (max_send > 0u) {
                            ds41_ar_copy3_f4_kernel<<<dim3(ar_grid_blocks(max_send), 3), 256, 0, stream>>>(
                                d_tx[0], d_buf + qp.q_off[peers[0]], qc_len[peers[0]],
                                d_tx[1], d_buf + qp.q_off[peers[1]], qc_len[peers[1]],
                                d_tx[2], d_buf + qp.q_off[peers[2]], qc_len[peers[2]]);
                        }
                        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                        ar_gpu_read_pending_ = false;
                        ar_gpu_read_stream_ = nullptr;
                    }
                } else {
                    if (!retire_ar_gpu_read()) return false;
                    if (max_send > 0u) {
                        auto td = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        ds41_ar_copy3_f4_kernel<<<dim3(ar_grid_blocks(max_send), 3), 256, 0, stream>>>(
                            d_tx[0], d_buf + qp.q_off[peers[0]] + q_off_c, qc_len[peers[0]],
                            d_tx[1], d_buf + qp.q_off[peers[1]] + q_off_c, qc_len[peers[1]],
                            d_tx[2], d_buf + qp.q_off[peers[2]] + q_off_c, qc_len[peers[2]]);
                        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                        if (prof) prof->allreduce_d2h_ms += StepProfileStats::ms_since(td);
                    }
                }

                // Round 1 RoCE: simultaneous post across all 3 peer QPs (FP32 RS = 0.75*S, 50/50 dual-rail balanced!)
                {
                    auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    const uint32_t r1_seq = chunk_seq++;
                    for (int k = 0; k < 3; ++k) {
                        if (exch_cnt[k] == 0u) continue;
                        const size_t nbytes = exch_cnt[k] * sizeof(float);
                        const bool rsbal_dual = rsbal_enabled_ && (nbytes >= 8192u);
                        if (nbytes > links[k]->direct_wire_capacity_bytes() ||
                            !links[k]->post_exchange_full_duplex(nbytes, r1_seq, rsbal_dual)) {
                            poisoned_ = true;
                            return false;
                        }
                    }
                    for (int k = 0; k < 3; ++k) {
                        if (exch_cnt[k] == 0u) continue;
                        if (!links[k]->wait_exchange_full_duplex()) {
                            poisoned_ = true;
                            return false;
                        }
                        record_hop_skew(peers[k], links[k]);
                    }
                    if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
                }

                // Canonical ((r0+r1)+(r2+r3)) FP32 reduction + fused 3-way TX pack (BF16 or FP32)
                if (qc_len[rank_] > 0u) {
                    ds41::engram::host_to_gpu_dma_fence();
                    const float* r_ptrs[4]{};
                    r_ptrs[rank_] = d_buf + qp.q_off[rank_] + q_off_c;
                    for (int k = 0; k < 3; ++k) {
                        r_ptrs[peers[k]] = reinterpret_cast<const float*>(
                            d_rx_base[k] + links[k]->direct_wire_recv_offset());
                    }
                    auto ta = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    const int blocks = ar_grid_blocks(qc_len[rank_]);
                    if (use_bf16_ag) {
                        ds41_ar_add4_and_bcast3_kernel<true><<<blocks, 256, 0, stream>>>(
                            r_ptrs[0], r_ptrs[1], r_ptrs[2], r_ptrs[3],
                            d_buf + qp.q_off[rank_] + q_off_c,
                            d_tx[0], d_tx[1], d_tx[2], qc_len[rank_]);
                    } else {
                        ds41_ar_add4_and_bcast3_kernel<false><<<blocks, 256, 0, stream>>>(
                            r_ptrs[0], r_ptrs[1], r_ptrs[2], r_ptrs[3],
                            d_buf + qp.q_off[rank_] + q_off_c,
                            d_tx[0], d_tx[1], d_tx[2], qc_len[rank_]);
                    }
                    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                    if (prof) prof->allreduce_cpu_add_ms += StepProfileStats::ms_since(ta);
                }

                // Round 2 RoCE: simultaneous post across all 3 peer QPs (BF16 AG = 0.375*S, 50/50 dual-rail balanced!)
                const size_t ag_elem_bytes = use_bf16_ag ? sizeof(uint16_t) : sizeof(float);
                {
                    auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    const uint32_t r2_seq = chunk_seq++;
                    for (int k = 0; k < 3; ++k) {
                        if (exch_cnt[k] == 0u) continue;
                        const size_t nbytes = exch_cnt[k] * ag_elem_bytes;
                        const bool rsbal_dual = rsbal_enabled_ && (nbytes >= 8192u);
                        if (nbytes > links[k]->direct_wire_capacity_bytes() ||
                            !links[k]->post_exchange_full_duplex(nbytes, r2_seq, rsbal_dual)) {
                            poisoned_ = true;
                            return false;
                        }
                    }
                    for (int k = 0; k < 3; ++k) {
                        if (exch_cnt[k] == 0u) continue;
                        if (!links[k]->wait_exchange_full_duplex()) {
                            poisoned_ = true;
                            return false;
                        }
                        record_hop_skew(peers[k], links[k]);
                    }
                    if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
                }

                // Unpack all 3 received peer quarters directly into d_buf in ONE fused kernel launch!
                const size_t max_recv = std::max({qc_len[peers[0]], qc_len[peers[1]], qc_len[peers[2]]});
                if (max_recv > 0u) {
                    ds41::engram::host_to_gpu_dma_fence();
                    const void* rx_ptrs[3] = {
                        d_rx_base[0] + links[0]->direct_wire_recv_offset(),
                        d_rx_base[1] + links[1]->direct_wire_recv_offset(),
                        d_rx_base[2] + links[2]->direct_wire_recv_offset(),
                    };
                    auto th = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (use_bf16_ag) {
                        ds41_ar_unpack3_from_rx_kernel<true><<<dim3(ar_grid_blocks(max_recv), 3), 256, 0, stream>>>(
                            d_buf + qp.q_off[peers[0]] + q_off_c, rx_ptrs[0], qc_len[peers[0]],
                            d_buf + qp.q_off[peers[1]] + q_off_c, rx_ptrs[1], qc_len[peers[1]],
                            d_buf + qp.q_off[peers[2]] + q_off_c, rx_ptrs[2], qc_len[peers[2]]);
                    } else {
                        ds41_ar_unpack3_from_rx_kernel<false><<<dim3(ar_grid_blocks(max_recv), 3), 256, 0, stream>>>(
                            d_buf + qp.q_off[peers[0]] + q_off_c, rx_ptrs[0], qc_len[peers[0]],
                            d_buf + qp.q_off[peers[1]] + q_off_c, rx_ptrs[1], qc_len[peers[1]],
                            d_buf + qp.q_off[peers[2]] + q_off_c, rx_ptrs[2], qc_len[peers[2]]);
                    }
                    if (is_last) {
                        if (!record_ar_gpu_read_event(stream)) return false;
                        if (prof) {
                            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                                ar_gpu_read_unproven_ = true;
                                return false;
                            }
                            ar_gpu_read_pending_ = false;
                            ar_gpu_read_stream_ = nullptr;
                            prof->allreduce_h2d_ms += StepProfileStats::ms_since(th);
                        }
                    } else {
                        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                        if (prof) prof->allreduce_h2d_ms += StepProfileStats::ms_since(th);
                    }
                }
            }
            maybe_flush_skew();
            return cudaGetLastError() == cudaSuccess;
        }

        // Host fallback path (non-mapped MRs)
        {
            if (!retire_ar_gpu_read_for_stream(stream)) return false;
            auto ts = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            ar_gpu_read_pending_ = false;
            ar_gpu_read_stream_ = nullptr;
            if (prof) prof->allreduce_sync_ms += StepProfileStats::ms_since(ts);
        }
        const size_t total_bytes = num_elems * sizeof(float);
        if (!h_ar_buf_.ensure(num_elems)) return false;
        {
            auto td = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (cudaMemcpyAsync(h_ar_buf_.data(), d_buf, total_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                return false;
            }
            if (prof) prof->allreduce_d2h_ms += StepProfileStats::ms_since(td);
        }

        for (size_t q_off_c = 0u; q_off_c < max_q_len; q_off_c += chunk_cap) {
            size_t qc_len[4];
            for (int q = 0; q < 4; ++q) {
                qc_len[q] = (q_off_c < qp.q_len[q]) ? std::min(chunk_cap, qp.q_len[q] - q_off_c) : 0u;
            }
            const size_t exch_cnt[3] = {
                std::max(qc_len[peers[0]], qc_len[rank_]),
                std::max(qc_len[peers[1]], qc_len[rank_]),
                std::max(qc_len[peers[2]], qc_len[rank_]),
            };

            // Round 1 (FP32 RS)
            for (int k = 0; k < 3; ++k) {
                if (qc_len[peers[k]] > 0u) {
                    std::memcpy(links[k]->direct_wire_send_ptr(),
                                h_ar_buf_.data() + qp.q_off[peers[k]] + q_off_c,
                                qc_len[peers[k]] * sizeof(float));
                }
            }
            {
                auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const uint32_t r1_seq = chunk_seq++;
                for (int k = 0; k < 3; ++k) {
                    if (exch_cnt[k] == 0u) continue;
                    const size_t nbytes = exch_cnt[k] * sizeof(float);
                    const bool rsbal_dual = rsbal_enabled_ && (nbytes >= 8192u);
                    if (nbytes > links[k]->direct_wire_capacity_bytes() ||
                        !links[k]->post_exchange_full_duplex(nbytes, r1_seq, rsbal_dual)) {
                        poisoned_ = true;
                        return false;
                    }
                }
                for (int k = 0; k < 3; ++k) {
                    if (exch_cnt[k] == 0u) continue;
                    if (!links[k]->wait_exchange_full_duplex()) {
                        poisoned_ = true;
                        return false;
                    }
                    record_hop_skew(peers[k], links[k]);
                }
                if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
            }

            // Canonical ((r0+r1)+(r2+r3)) FP32 reduction + pack TX for Round 2
            if (qc_len[rank_] > 0u) {
                auto ta = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const float* r_ptrs[4]{};
                float* own_dst = h_ar_buf_.data() + qp.q_off[rank_] + q_off_c;
                r_ptrs[rank_] = own_dst;
                for (int k = 0; k < 3; ++k) {
                    r_ptrs[peers[k]] = reinterpret_cast<const float*>(links[k]->direct_wire_recv_ptr());
                }
                if (qc_len[rank_] >= 65536u) {
                    ar_pool_.parallel_for(qc_len[rank_], 16384u, [&](size_t s, size_t e) {
                        ds41::comm::ds41_add4_f32_exact(
                            r_ptrs[0] + s, r_ptrs[1] + s, r_ptrs[2] + s, r_ptrs[3] + s, own_dst + s, e - s);
                    });
                } else {
                    ds41::comm::ds41_add4_f32_exact(r_ptrs[0], r_ptrs[1], r_ptrs[2], r_ptrs[3], own_dst, qc_len[rank_]);
                }
                if (use_bf16_ag) {
                    auto* tx0 = reinterpret_cast<uint16_t*>(links[0]->direct_wire_send_ptr());
                    ds41::comm::ds41_f32_to_bf16_rn_vec(own_dst, tx0, qc_len[rank_]);
                    std::memcpy(links[1]->direct_wire_send_ptr(), tx0, qc_len[rank_] * sizeof(uint16_t));
                    std::memcpy(links[2]->direct_wire_send_ptr(), tx0, qc_len[rank_] * sizeof(uint16_t));
                } else {
                    for (int k = 0; k < 3; ++k) {
                        std::memcpy(links[k]->direct_wire_send_ptr(), own_dst, qc_len[rank_] * sizeof(float));
                    }
                }
                if (prof) prof->allreduce_cpu_add_ms += StepProfileStats::ms_since(ta);
            }

            // Round 2 (BF16 or FP32 AG)
            const size_t ag_elem_bytes = use_bf16_ag ? sizeof(uint16_t) : sizeof(float);
            {
                auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const uint32_t r2_seq = chunk_seq++;
                for (int k = 0; k < 3; ++k) {
                    if (exch_cnt[k] == 0u) continue;
                    const size_t nbytes = exch_cnt[k] * ag_elem_bytes;
                    const bool rsbal_dual = rsbal_enabled_ && (nbytes >= 8192u);
                    if (nbytes > links[k]->direct_wire_capacity_bytes() ||
                        !links[k]->post_exchange_full_duplex(nbytes, r2_seq, rsbal_dual)) {
                        poisoned_ = true;
                        return false;
                    }
                }
                for (int k = 0; k < 3; ++k) {
                    if (exch_cnt[k] == 0u) continue;
                    if (!links[k]->wait_exchange_full_duplex()) {
                        poisoned_ = true;
                        return false;
                    }
                    record_hop_skew(peers[k], links[k]);
                }
                if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
            }

            for (int k = 0; k < 3; ++k) {
                if (qc_len[peers[k]] == 0u) continue;
                float* dst = h_ar_buf_.data() + qp.q_off[peers[k]] + q_off_c;
                if (use_bf16_ag) {
                    ds41::comm::ds41_bf16_to_f32_vec(
                        reinterpret_cast<const uint16_t*>(links[k]->direct_wire_recv_ptr()), dst, qc_len[peers[k]]);
                } else {
                    std::memcpy(dst, links[k]->direct_wire_recv_ptr(), qc_len[peers[k]] * sizeof(float));
                }
            }
        }

        maybe_flush_skew();
        auto th = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (cudaMemcpyAsync(d_buf, h_ar_buf_.data(), total_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        if (prof) prof->allreduce_h2d_ms += StepProfileStats::ms_since(th);
        return true;
    }

    // 4-tier exact 0-ULP AllReduce dispatcher (canonical ((r0 + r1) + (r2 + r3)) on all tiers!):
    //   0. GPU-Polled Direct-4 RoCE Ring (W=4, DS41_RING_DIRECT=1, M <= 512 [or DS41_RING_DIRECT_MAX_M]):
    //      ZERO cudaStreamSynchronize, 100% CUDA-Graph-capturable (M <= 64)!
    //        - M <= 8   (or !bf16_ag_exact): 1-hop ALLREDUCE_F32_1HOP + GPU reduce4
    //        - M=9..512 (bf16_ag_exact):     2-round 1.125*S RS_F32_AG_BF16_2ROUND + GPU unpack (chunked @ 204 rows)
    //   1. Prefill (W=4, M >= 128 [or M >= 16 when DS41_AR_DECODE_RSAG=0], DS41_AR_RABENSEIFNER=1):
    //      Rabenseifner FP32-RS + BF16-AG (1.125*S wire, 50/50 dual-rail balanced!)
    //   2. Medium / C8 / C16 decode fallback (DS41_RING_DIRECT=0, DS41_AR_DECODE_RSAG=1):
    //      Direct 2-Round FP32-RS + BF16-AG across all 3 peer QPs (1.125*S wire, 2 rounds, 50/50 dual-rail!)
    //   3. Small decode fallback or W=2: 2-hop Direct-4 Hypercube (min QP doorbells!)
    bool hypercube_allreduce_f32(
        float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq, bool bf16_ag_exact = false,
        ds41::comm::RingArSite site = ds41::comm::RingArSite::Other
    ) {
        // Always consume & clear one-shot wait-warp L2 prefetch hints so they never leak across calls!
        const void*  pf_ptr0   = next_l2_pf_ptr0_;
        const size_t pf_bytes0 = next_l2_pf_bytes0_;
        const void*  pf_ptr1   = next_l2_pf_ptr1_;
        const size_t pf_bytes1 = next_l2_pf_bytes1_;
        next_l2_pf_ptr0_   = nullptr;
        next_l2_pf_bytes0_ = 0u;
        next_l2_pf_ptr1_   = nullptr;
        next_l2_pf_bytes1_ = 0u;

        const ds41::comm::RingDispatchConfig rcfg = ring_dispatch_config(site);
        const ds41::comm::RingDispatchMode rmode =
            ds41::comm::select_ring_direct_mode(rcfg, num_elems, bf16_ag_exact);
        if (rmode == ds41::comm::RingDispatchMode::RING_ALLREDUCE_F32) {
            return ring_allreduce_f32(d_buf, num_elems, stream, /*use_rsag_bf16=*/false,
                                      pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, site);
        }
        if (rmode == ds41::comm::RingDispatchMode::RING_RS_F32_AG_BF16) {
            return ring_allreduce_f32(d_buf, num_elems, stream, /*use_rsag_bf16=*/true,
                                      pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, site);
        }
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active() && ring_direct_active()) {
            const size_t chunk = std::min(ring_max_elems_, ring_slot_max_elems_) & ~3ull;
            const bool use_rsag = bf16_ag_exact && ar_bf16_ag_enabled_ && decode_rsag_enabled_;
            for (size_t off = 0u; off < num_elems; off += chunk) {
                const size_t cnt = std::min(chunk, num_elems - off);
                if (!ring_allreduce_f32(d_buf + off, cnt, stream, use_rsag,
                                        (off == 0u) ? pf_ptr0 : nullptr, (off == 0u) ? pf_bytes0 : 0u,
                                        (off == 0u) ? pf_ptr1 : nullptr, (off == 0u) ? pf_bytes1 : 0u)) {
                    return false;
                }
            }
            return true;
        }
#endif

        // Non-ring fallback does not run GPU overlap -> clear without invoking so
        // the caller's `ensure_ran()` executes deferred mHC cleanly before post-update.
        next_ar_overlap_fn_ = nullptr;
        next_fused_mhc_tap_ = {};

        // Before host-sync fallback paths touch peer_links_, ensure any prior async ring ops
        // (including warm CUDA graph replays on main_stream_) finished!
        if (!drain_ring_pending(/*force_sync_main_stream=*/ring_direct_active())) return false;
        if (world_size_ == 4 && num_elems >= 16u) {
            if (rabenseifner_enabled_ && num_elems >= rabenseifner_min_elems_) {
                return rabenseifner_allreduce_f32(d_buf, num_elems, stream, seq, bf16_ag_exact);
            }
            if (decode_rsag_enabled_ && (num_elems * sizeof(float)) >= decode_rsag_min_.at(site)) {
                return direct_2round_allreduce_f32(d_buf, num_elems, stream, seq, bf16_ag_exact);
            }
        }
        return hypercube_allreduce_f32_impl(d_buf, num_elems, stream, seq);
    }

    // world_size 3 without the GPU ring: both peers are one hop away. Host-synchronous (r0 + r1) + r2.
    bool ring3_allreduce_f32(float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq) {
        using Clock = std::chrono::steady_clock;
        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        const auto [next, prev] = ring3_links();
        if (!next || !prev) {
            poisoned_ = true;
            return false;
        }
        const size_t total_bytes = num_elems * sizeof(float);
        if (!retire_ar_gpu_read_for_stream(stream) || !h_ar_buf_.ensure(num_elems)) return false;
        if (prof) { // separate the wait for earlier GPU work from the copy; the copy syncs anyway
            const auto ts = Clock::now();
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            prof->allreduce_sync_ms += StepProfileStats::ms_since(ts);
        }
        const auto td = prof ? Clock::now() : Clock::time_point{};
        if (cudaMemcpyAsync(h_ar_buf_.data(), d_buf, total_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        ar_gpu_read_pending_ = false;
        ar_gpu_read_stream_ = nullptr;
        if (prof) prof->allreduce_d2h_ms += StepProfileStats::ms_since(td);

        // Same split as the four-rank host add.
        const auto par = [this](size_t count, auto&& body) {
            if (count >= 65536u) ar_pool_.parallel_for(count, 16384u, body);
            else body(size_t(0), count);
        };
        const auto exchange = [this](auto& to_next, auto& to_prev, size_t nbytes, uint32_t chunk_seq) {
            if (!ring3_exchange(to_next, to_prev, nbytes, chunk_seq)) return false;
            // `prev` is polled after `next` is done, so its receive time is an upper bound.
            record_hop_skew(ds41::tp::peer_rank(rank_, 0, 3), &to_next);
            record_hop_skew(ds41::tp::peer_rank(rank_, 1, 3), &to_prev);
            return true;
        };
        const auto ta = prof ? Clock::now() : Clock::time_point{};
        const double roce_before = prof ? prof->allreduce_roce_ms : 0.0;
        if (!ds41::comm::ring3_host_allreduce_f32(
                rank_, *next, *prev, h_ar_buf_.data(), num_elems, seq * 64u, par, exchange)) {
            poisoned_ = true;
            return false;
        }
        // Everything but the wire: staging into both send buffers and the sum.
        if (prof) prof->allreduce_cpu_add_ms += StepProfileStats::ms_since(ta) - (prof->allreduce_roce_ms - roce_before);
        maybe_flush_skew();

        const auto th = prof ? Clock::now() : Clock::time_point{};
        if (cudaMemcpyAsync(d_buf, h_ar_buf_.data(), total_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        if (prof) prof->allreduce_h2d_ms += StepProfileStats::ms_since(th);
        return true;
    }

    // world_size 3 sequence-parallel collectives over the host links (ds41_mesh3.hpp). All of them wait
    // for `stream`, and return after their result is in GPU memory.
    struct Tp3WireCopy {
        cudaStream_t stream;
        bool to_wire(void* wire, const void* src, size_t n) const {
            return cudaMemcpyAsync(wire, src, n, cudaMemcpyDefault, stream) == cudaSuccess;
        }
        bool from_wire(void* dst, const void* wire, size_t n) const {
            return cudaMemcpyAsync(dst, wire, n, cudaMemcpyDefault, stream) == cudaSuccess;
        }
        bool sync() const { return cudaStreamSynchronize(stream) == cudaSuccess; }
    };

    // Runs fn(next, prev, copy) with no GPU read of an older result pending. Any failure poisons the mesh:
    // the peers may be one chunk further.
    template <class Fn>
    bool tp3_host_collective(cudaStream_t stream, Fn&& fn) {
        const auto [next, prev] = ring3_links();
        Tp3WireCopy copy{stream};
        bool ok = next && prev && retire_ar_gpu_read_for_stream(stream) && copy.sync();
        if (ok) {
            ar_gpu_read_pending_ = false;
            ar_gpu_read_stream_ = nullptr;
            ok = fn(*next, *prev, copy);
        }
        if (!ok) poisoned_ = true;
        return ok;
    }

    bool tp3_host_allgather_bytes(const void* d_in, void* d_out, size_t bytes_per_rank, cudaStream_t stream, uint32_t seq) {
        return tp3_host_collective(stream, [&](auto& next, auto& prev, Tp3WireCopy& copy) {
            return ds41::comm::ring3_chunked_allgather(
                rank_, next, prev, static_cast<const uint8_t*>(d_in), static_cast<uint8_t*>(d_out), bytes_per_rank,
                roce_chunk_bytes_, seq * 64u, copy);
        });
    }

    bool tp3_host_alltoall_bytes(const void* d_in, void* d_out, size_t bytes_per_rank, cudaStream_t stream, uint32_t seq) {
        const size_t self = static_cast<size_t>(rank_) * bytes_per_rank;
        const auto* in = static_cast<const uint8_t*>(d_in);
        auto* out = static_cast<uint8_t*>(d_out);
        return tp3_host_collective(stream, [&](auto& next, auto& prev, Tp3WireCopy& copy) {
            return in != out && copy.from_wire(out + self, in + self, bytes_per_rank) &&
                   ds41::comm::ring3_chunked_alltoall(rank_, next, prev, in, out, bytes_per_rank, roce_chunk_bytes_,
                                                      seq * 64u, copy);
        });
    }

    bool tp3_host_reducescatter_f32_to_bf16(
        const float* d_in, uint16_t* d_out_bf16, size_t elems, cudaStream_t stream, uint32_t seq
    ) {
        return tp3_host_collective(stream, [&](auto& next, auto& prev, Tp3WireCopy& copy) {
            const size_t chunk = std::min(elems, roce_chunk_bytes_ / sizeof(float));
            if (!h_ar_buf_.ensure(chunk) || !h_ar_pair_.ensure(chunk)) return false;
            return ds41::comm::ring3_chunked_reducescatter(
                rank_, next, prev, d_in, d_out_bf16, elems, roce_chunk_bytes_, seq * 64u, copy,
                h_ar_buf_.data(), reinterpret_cast<uint16_t*>(h_ar_pair_.data()),
                [this](const float* x0, const float* x1, const float* x2, uint16_t* dst, size_t n) {
                    ar_pool_.parallel_for(n, 16384u, [&](size_t b, size_t e) {
                        float sum[1024];
                        for (size_t i = b; i < e; i += 1024u) {
                            const size_t m = std::min<size_t>(1024u, e - i);
                            ds41::comm::ds41_add_f32_exact(x0 + i, x1 + i, sum, m);
                            ds41::comm::ds41_add_f32_exact(sum, x2 + i, sum, m);
                            ds41::comm::ds41_f32_to_bf16_rn_vec(sum, dst + i, m);
                        }
                    });
                });
        });
    }

    bool hypercube_allreduce_f32_impl(float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq) {
        if (world_size_ <= 1 || num_elems == 0) return true;
        if (poisoned_) return false;
        if (world_size_ == 3) return ring3_allreduce_f32(d_buf, num_elems, stream, seq);

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        if (prof) ++prof->allreduce_calls;

        const int hops = (world_size_ == 4) ? 2 : 1;
        const size_t max_elems = kRoceBufBytes / sizeof(float);
        const int peer0 = rank_ ^ 1;
        auto* link0 = peer_links_[static_cast<size_t>(peer0)].get();
        const int peer1 = (hops == 2) ? (rank_ ^ 2) : -1;
        auto* link1 = (hops == 2) ? peer_links_[static_cast<size_t>(peer1)].get() : nullptr;

        if (!link0 || (hops == 2 && !link1)) {
            poisoned_ = true;
            return false;
        }

        const bool d_aligned16 = ((reinterpret_cast<uintptr_t>(d_buf) & 15u) == 0u);
        const bool mapped_fast =
            d_aligned16 &&
            (peer_tx_dev_[static_cast<size_t>(peer0)] != nullptr) &&
            (peer_rx_base_dev_[static_cast<size_t>(peer0)] != nullptr) &&
            (hops == 1 ||
             (peer_tx_dev_[static_cast<size_t>(peer1)] != nullptr &&
              peer_rx_base_dev_[static_cast<size_t>(peer1)] != nullptr));

        uint32_t chunk_seq = seq * 64u;

        if (mapped_fast) {
            const bool multi_chunk = (num_elems > max_elems);
            float* d_tx0 = peer_tx_dev_[static_cast<size_t>(peer0)];
            uint8_t* d_rx0_base = peer_rx_base_dev_[static_cast<size_t>(peer0)];
            float* d_tx1 = (hops == 2) ? peer_tx_dev_[static_cast<size_t>(peer1)] : nullptr;
            uint8_t* d_rx1_base = (hops == 2) ? peer_rx_base_dev_[static_cast<size_t>(peer1)] : nullptr;

            for (size_t off = 0; off < num_elems; off += max_elems) {
                const size_t cnt = std::min(max_elems, num_elems - off);
                const size_t nbytes = cnt * sizeof(float);
                if (nbytes > link0->direct_wire_capacity_bytes() ||
                    (hops == 2 && nbytes > link1->direct_wire_capacity_bytes())) {
                    poisoned_ = true;
                    return false;
                }
                const int blocks = ar_grid_blocks(cnt);

                // Step 1: D2H directly into link0->tx_buf via 180 GB/s mapped float4 kernel
                if (off == 0u) {
                    if (!retire_ar_gpu_read_for_stream(stream)) return false;
                    if (prof) {
                        auto ts = std::chrono::steady_clock::now();
                        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                        ar_gpu_read_pending_ = false;
                        ar_gpu_read_stream_ = nullptr;
                        prof->allreduce_sync_ms += StepProfileStats::ms_since(ts);

                        auto td = std::chrono::steady_clock::now();
                        ds41_ar_copy_f4_kernel<<<blocks, 256, 0, stream>>>(d_tx0, d_buf, cnt);
                        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                        prof->allreduce_d2h_ms += StepProfileStats::ms_since(td);
                    } else {
                        // Single fused stream sync: GPU starts copying to link0->tx immediately after last kernel!
                        ds41_ar_copy_f4_kernel<<<blocks, 256, 0, stream>>>(d_tx0, d_buf, cnt);
                        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                        ar_gpu_read_pending_ = false;
                        ar_gpu_read_stream_ = nullptr;
                    }
                } else {
                    // For W==2 multi-chunk, wait for previous chunk's GPU kernel reading d_tx0/d_rx0
                    if (hops == 1 && !retire_ar_gpu_read()) return false;
                    cudaStream_t copy_st = d2h_stream_ ? d2h_stream_ : stream;
                    auto td = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    ds41_ar_copy_f4_kernel<<<blocks, 256, 0, copy_st>>>(d_tx0, d_buf + off, cnt);
                    if (cudaStreamSynchronize(copy_st) != cudaSuccess) return false;
                    if (prof) prof->allreduce_d2h_ms += StepProfileStats::ms_since(td);
                }

                // Step 2: Hop 0 RoCE full-duplex exchange (pairs (0,1) and (2,3) in parallel)
                {
                    auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (!link0->exchange_full_duplex(nbytes, chunk_seq++)) {
                        poisoned_ = true;
                        return false;
                    }
                    if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
                    record_hop_skew(peer0, link0);
                }

                if (hops == 1) {
                    // W == 2: Fused GPU add + H2D directly from (d_tx0, d_rx0) -> d_buf + off
                    ds41::engram::host_to_gpu_dma_fence();
                    const float* d_rem0 = reinterpret_cast<const float*>(d_rx0_base + link0->direct_wire_recv_offset());
                    const float* d_a0 = (rank_ < peer0) ? d_tx0 : d_rem0;
                    const float* d_b0 = (rank_ < peer0) ? d_rem0 : d_tx0;
                    auto th = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    ds41_ar_add_mapped_f32_kernel<<<blocks, 256, 0, stream>>>(d_buf + off, d_a0, d_b0, cnt);
                    if (!record_ar_gpu_read_event(stream)) return false;
                    if (prof) {
                        if (cudaStreamSynchronize(stream) != cudaSuccess) {
                            ar_gpu_read_unproven_ = true;
                            return false;
                        }
                        ar_gpu_read_pending_ = false;
                        ar_gpu_read_stream_ = nullptr;
                        prof->allreduce_h2d_ms += StepProfileStats::ms_since(th);
                    }
                } else {
                    // W == 4: Ensure previous chunk's Hop-1 GPU kernel finished reading (d_tx1, d_rx1)
                    if (multi_chunk && !retire_ar_gpu_read()) return false;

                    // Step 3: Hop 0 canonical FP32 add directly into link1->tx_buf:
                    //   - cnt >= 65536 (M >= 13, prefill): GPU mapped float4 __fadd_rn (~240 GB/s, 0.20 ms/16MiB, zero CPU wakeups!)
                    //   - cnt <  65536 (M <= 12, decode):  1-thread ARM NEON vaddq_f32 (1.97 us for M=6, zero GPU sync!)
                    {
                        auto ta = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (cnt >= 65536u) {
                            ds41::engram::host_to_gpu_dma_fence();
                            const float* d_rem0 = reinterpret_cast<const float*>(d_rx0_base + link0->direct_wire_recv_offset());
                            const float* d_a0 = (rank_ < peer0) ? d_tx0 : d_rem0;
                            const float* d_b0 = (rank_ < peer0) ? d_rem0 : d_tx0;
                            cudaStream_t add_st = (multi_chunk && d2h_stream_) ? d2h_stream_ : stream;
                            ds41_ar_add_mapped_f32_kernel<<<blocks, 256, 0, add_st>>>(d_tx1, d_a0, d_b0, cnt);
                            if (cudaStreamSynchronize(add_st) != cudaSuccess) return false;
                        } else {
                            const float* loc0 = reinterpret_cast<const float*>(link0->direct_wire_send_ptr());
                            const float* rem0 = reinterpret_cast<const float*>(link0->direct_wire_recv_ptr());
                            const float* a0 = (rank_ < peer0) ? loc0 : rem0;
                            const float* b0 = (rank_ < peer0) ? rem0 : loc0;
                            float* dst0 = reinterpret_cast<float*>(link1->direct_wire_send_ptr());
                            ds41::comm::ds41_add_f32_exact(a0, b0, dst0, cnt);
                        }
                        if (prof) prof->allreduce_cpu_add_ms += StepProfileStats::ms_since(ta);
                    }

                    // Step 4: Hop 1 RoCE full-duplex exchange (pairs (0,2) and (1,3) in parallel)
                    {
                        auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (!link1->exchange_full_duplex(nbytes, chunk_seq++)) {
                            poisoned_ = true;
                            return false;
                        }
                        if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
                        record_hop_skew(peer1, link1);
                    }

                    // Step 5: Fused Hop 1 canonical FP32 add + H2D on GPU directly into d_buf + off!
                    // Exact (s01 + s23) via IEEE-754 __fadd_rn -> 0-ULP bit-exact, zero H2D copy!
                    ds41::engram::host_to_gpu_dma_fence();
                    const float* d_rem1 = reinterpret_cast<const float*>(d_rx1_base + link1->direct_wire_recv_offset());
                    const float* d_a1 = (rank_ < peer1) ? d_tx1 : d_rem1;
                    const float* d_b1 = (rank_ < peer1) ? d_rem1 : d_tx1;
                    auto th = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    ds41_ar_add_mapped_f32_kernel<<<blocks, 256, 0, stream>>>(d_buf + off, d_a1, d_b1, cnt);
                    if (!record_ar_gpu_read_event(stream)) return false;
                    if (prof) {
                        if (cudaStreamSynchronize(stream) != cudaSuccess) {
                            ar_gpu_read_unproven_ = true;
                            return false;
                        }
                        ar_gpu_read_pending_ = false;
                        ar_gpu_read_stream_ = nullptr;
                        prof->allreduce_h2d_ms += StepProfileStats::ms_since(th);
                    }
                }
            }
            maybe_flush_skew();
            return cudaGetLastError() == cudaSuccess;
        }

        // Fallback path (non-mapped MRs): CUDA-pinned h_ar_buf_ + 8-thread NEON exact add
        {
            if (!retire_ar_gpu_read_for_stream(stream)) return false;
            auto ts = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            ar_gpu_read_pending_ = false;
            ar_gpu_read_stream_ = nullptr;
            if (prof) prof->allreduce_sync_ms += StepProfileStats::ms_since(ts);
        }

        const size_t total_bytes = num_elems * sizeof(float);
        if (!h_ar_buf_.ensure(num_elems)) return false;
        {
            auto td = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (cudaMemcpyAsync(h_ar_buf_.data(), d_buf, total_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                return false;
            }
            if (prof) prof->allreduce_d2h_ms += StepProfileStats::ms_since(td);
        }

        for (size_t off = 0; off < num_elems; off += max_elems) {
            const size_t cnt = std::min(max_elems, num_elems - off);
            const size_t nbytes = cnt * sizeof(float);

            // Hop 0: peer = rank ^ 1 -> pairs (0,1) and (2,3) in parallel
            {
                if (nbytes > link0->direct_wire_capacity_bytes()) {
                    poisoned_ = true;
                    return false;
                }
                std::memcpy(link0->direct_wire_send_ptr(), h_ar_buf_.data() + off, nbytes);
                auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (!link0->exchange_full_duplex(nbytes, chunk_seq++)) {
                    poisoned_ = true;
                    return false;
                }
                if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
                record_hop_skew(peer0, link0);

                auto ta = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const float* rem0 = reinterpret_cast<const float*>(link0->direct_wire_recv_ptr());
                const float* loc0 = h_ar_buf_.data() + off;
                const float* a0 = (rank_ < peer0) ? loc0 : rem0;
                const float* b0 = (rank_ < peer0) ? rem0 : loc0;
                float* dst0 = (hops == 1)
                    ? (h_ar_buf_.data() + off)
                    : reinterpret_cast<float*>(link1->direct_wire_send_ptr());
                if (cnt >= 65536u) {
                    ar_pool_.parallel_for(cnt, 16384u, [&](size_t s, size_t e) {
                        ds41::comm::ds41_add_f32_exact(a0 + s, b0 + s, dst0 + s, e - s);
                    });
                } else {
                    ds41::comm::ds41_add_f32_exact(a0, b0, dst0, cnt);
                }
                if (prof) prof->allreduce_cpu_add_ms += StepProfileStats::ms_since(ta);
            }

            // Hop 1 (W=4): peer = rank ^ 2 -> pairs (0,2) and (1,3) in parallel -> exact (s01 + s23)!
            if (hops == 2) {
                if (nbytes > link1->direct_wire_capacity_bytes()) {
                    poisoned_ = true;
                    return false;
                }
                auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (!link1->exchange_full_duplex(nbytes, chunk_seq++)) {
                    poisoned_ = true;
                    return false;
                }
                if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
                record_hop_skew(peer1, link1);

                auto ta = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const float* rem1 = reinterpret_cast<const float*>(link1->direct_wire_recv_ptr());
                const float* loc1 = reinterpret_cast<const float*>(link1->direct_wire_send_ptr());
                const float* a1 = (rank_ < peer1) ? loc1 : rem1;
                const float* b1 = (rank_ < peer1) ? rem1 : loc1;
                float* dst1 = h_ar_buf_.data() + off;
                if (cnt >= 65536u) {
                    ar_pool_.parallel_for(cnt, 16384u, [&](size_t s, size_t e) {
                        ds41::comm::ds41_add_f32_exact(a1 + s, b1 + s, dst1 + s, e - s);
                    });
                } else {
                    ds41::comm::ds41_add_f32_exact(a1, b1, dst1, cnt);
                }
                if (prof) prof->allreduce_cpu_add_ms += StepProfileStats::ms_since(ta);
            }
        }

        maybe_flush_skew();
        auto th = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (cudaMemcpyAsync(d_buf, h_ar_buf_.data(), total_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        if (prof) prof->allreduce_h2d_ms += StepProfileStats::ms_since(th);
        return true;
    }

    bool hypercube_allreduce_argmax(
        ds41::runtime::DistributedArgmaxCandidate* cands,
        int M,
        uint32_t seq,
        bool enforce_shards = false
    ) {
        if (world_size_ <= 1 || M <= 0) return true;
        if (poisoned_) return false;
        if (!drain_legacy_qp_gpu_reads()) return false;
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) {
            if (!sparknet_.host_allreduce_argmax(cands, M, enforce_shards)) {
                poisoned_ = true;
                return false;
            }
            return true;
        }
#endif

        if (world_size_ == 3) {
            const auto [next, prev] = ring3_links();
            const auto exchange = [this](auto& a, auto& b, size_t n, uint32_t s) { return ring3_exchange(a, b, n, s); };
            if (!next || !prev ||
                !ds41::comm::ring3_host_argmax(*next, *prev, cands, M, seq * 4u, exchange, rank_, enforce_shards)) {
                poisoned_ = true;
                return false;
            }
            return true;
        }

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;
        const int hops = (world_size_ == 4) ? 2 : 1;
        const size_t nbytes = static_cast<size_t>(M) * sizeof(ds41::runtime::DistributedArgmaxCandidate);

        const ds41::tp::Range self_rng = enforce_shards
            ? ds41::tp::vocab_range(rank_, world_size_)
            : ds41::tp::Range{0, 0};
        for (int m = 0; m < M; ++m) {
            cands[m] = ds41::numeric_guard::sanitize_argmax_cand(
                cands[m], static_cast<int32_t>(self_rng.begin()), static_cast<int32_t>(self_rng.end()));
        }

        for (int hop = 0; hop < hops; ++hop) {
            const int peer = rank_ ^ (1 << hop);
            auto* link = peer_links_[static_cast<size_t>(peer)].get();
            if (!link || nbytes > link->direct_wire_capacity_bytes()) {
                poisoned_ = true;
                return false;
            }
            std::memcpy(link->direct_wire_send_ptr(), cands, nbytes);
            auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (!link->exchange_full_duplex(nbytes, seq * 4u + static_cast<uint32_t>(hop))) {
                poisoned_ = true;
                return false;
            }
            if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
            ds41::tp::Range peer_rng{0, 0};
            if (enforce_shards) {
                if (hop == 0) {
                    peer_rng = ds41::tp::vocab_range(peer, world_size_);
                } else {
                    const int r_lo = std::min(peer, peer ^ 1);
                    const int r_hi = std::max(peer, peer ^ 1);
                    peer_rng = ds41::tp::Range{
                        ds41::tp::vocab_range(r_lo, world_size_).begin(),
                        ds41::tp::vocab_range(r_hi, world_size_).end()
                    };
                }
            }
            const int32_t lo = static_cast<int32_t>(peer_rng.begin());
            const int32_t hi = static_cast<int32_t>(peer_rng.end());
            const auto* rem = reinterpret_cast<const ds41::runtime::DistributedArgmaxCandidate*>(
                link->direct_wire_recv_ptr());
            for (int m = 0; m < M; ++m) {
                const auto cand = ds41::numeric_guard::sanitize_argmax_cand(rem[m], lo, hi);
                cands[m] = ds41::numeric_guard::merge_argmax_cand(cands[m], cand);
            }
        }
        return true;
    }

    // 2-hop hypercube AllGather of tiny per-rank host buffers into canonical
    // rank order [0..world_size-1] (~120-320 B/rank, ZERO full-vocab AllGather!).
    // Coordinated all-rank boolean vote tolerant of GPU ring/mesh faults on live host links:
    // re-probes ring health immediately before transmission so a late GPU fault downgrades
    // local_ok to false and still transmits the failure vote over SparkNet's isolated host_ctx_
    // or live peer_links_ instead of letting healthy peers wait until timeout.
    bool vote_bool_all_ranks(bool local_ok, bool* all_ok, uint32_t seq, bool work_queued) {
        if (all_ok) *all_ok = false;
        if (world_size_ <= 1) {
            if (all_ok) *all_ok = local_ok;
            return true;
        }
        bool need_legacy_sync = !ring_proxy_.direct_mr_active() && ring_direct_active();
        bool using_sparknet = false;
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) {
            need_legacy_sync = false;
            using_sparknet = true;
        }
#endif
        const bool drain = ds41::sync_opt::vote_drains_ring(work_queued, using_sparknet, ring_proxy_.direct_mr_active());
        const bool ring_faulted = drain ? !drain_ring_pending(need_legacy_sync, /*poison_on_fault=*/false)
                                        : !ring_healthy_probe();
        bool transport_faulted = ring_faulted;
        if (ar_gpu_read_pending_ || ar_gpu_read_unproven_) {
            if (!retire_ar_gpu_read()) {
                if (!using_sparknet) {
                    // Legacy mapped peer_links_ wire buffers may still be read by the GPU;
                    // never clear ar_gpu_read_pending_ or reuse those buffers.
                    mark_poisoned();
                    return false;
                }
                transport_faulted = true;
            }
        }
        // 1ULL = ok, 2ULL = recoverable negative vote, 3ULL = fatal transport/ring fault.
        const uint64_t mine = transport_faulted ? 3ULL : (local_ok ? 1ULL : 2ULL);
        uint64_t all[ds41::kWorldSize] = {0ULL, 0ULL, 0ULL, 0ULL};
        if (!hypercube_allgather_host_small(
                &mine, all, sizeof(uint64_t), seq,
                /*allow_ring_fault=*/true,
                /*quiesce_legacy_ring=*/ring_faulted)) {
            return false;
        }
        bool ok = true;
        bool any_fatal = transport_faulted;
        for (int r = 0; r < world_size_ && r < ds41::kWorldSize; ++r) {
            if (all[r] != 1ULL && all[r] != 2ULL) {
                any_fatal = true;
            }
            ok = ok && (all[r] == 1ULL);
        }
        if (any_fatal) {
            mark_poisoned();
            return false;
        }
        if (all_ok) *all_ok = ok;
        return true;
    }

    bool hypercube_allgather_host_small(
        const void* local_in,
        void* out_all,
        size_t bytes_per_rank,
        uint32_t seq,
        bool allow_ring_fault = false,
        bool quiesce_legacy_ring = false
    ) {
        if (bytes_per_rank == 0) return true;
        auto* dst = static_cast<uint8_t*>(out_all);
        std::memcpy(dst + static_cast<size_t>(rank_) * bytes_per_rank, local_in, bytes_per_rank);
        if (world_size_ <= 1) return true;
        if (allow_ring_fault) {
            // Coordinated vote broadcast: allow transmission on healthy host links even
            // when the GPU ring/mesh faulted (or background detection already set poisoned_),
            // quiescing legacy-QP proxy when fatal.
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
            if (sparknet_.active()) {
                if (!sparknet_.host_healthy()) return false;
            } else
#endif
            {
                if ((quiesce_legacy_ring || poisoned_) && !ring_proxy_.direct_mr_active() && ring_proxy_.is_running()) {
                    ring_proxy_.stop();
                }
                if (!retire_ar_gpu_read()) return false;
                for (int p = 0; p < world_size_; ++p) {
                    if (p != rank_ && peer_links_[static_cast<size_t>(p)] &&
                        peer_links_[static_cast<size_t>(p)]->is_poisoned()) {
                        return false;
                    }
                }
            }
        } else {
            if (poisoned_) return false;
            if (!drain_legacy_qp_gpu_reads()) return false;
        }
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
        if (sparknet_.active()) {
            if (!sparknet_.host_allgather_bytes(local_in, out_all, bytes_per_rank, allow_ring_fault)) {
                poisoned_ = true;
                return false;
            }
            return true;
        }
#endif

        if (world_size_ == 3) {
            const auto [next, prev] = ring3_links();
            const auto exchange = [this](auto& a, auto& b, size_t n, uint32_t s) { return ring3_exchange(a, b, n, s); };
            if (!next || !prev ||
                !ds41::comm::ring3_host_allgather(
                    rank_, *next, *prev, local_in, out_all, bytes_per_rank, seq * 4u, exchange)) {
                poisoned_ = true;
                return false;
            }
            return true;
        }

        StepProfileStats* prof = (prof_ && prof_->enabled) ? prof_ : nullptr;

        // Hop 0: exchange with (rank ^ 1) -> pairs {0,1} and {2,3} complete
        {
            const int peer0 = rank_ ^ 1;
            auto* link0 = peer_links_[static_cast<size_t>(peer0)].get();
            if (!link0 || bytes_per_rank > link0->direct_wire_capacity_bytes()) {
                poisoned_ = true;
                return false;
            }
            std::memcpy(link0->direct_wire_send_ptr(), local_in, bytes_per_rank);
            auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (!link0->exchange_full_duplex(bytes_per_rank, seq * 4u + 0u)) {
                poisoned_ = true;
                return false;
            }
            if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
            std::memcpy(dst + static_cast<size_t>(peer0) * bytes_per_rank,
                        link0->direct_wire_recv_ptr(), bytes_per_rank);
        }

        // Hop 1 (W=4): exchange contiguous 2-rank slice with (rank ^ 2) -> all 4 ranks complete!
        if (world_size_ == 4) {
            const int peer1 = rank_ ^ 2;
            const int my_pair = rank_ & ~1;
            const int peer_pair = my_pair ^ 2;
            const size_t pair_bytes = 2u * bytes_per_rank;
            auto* link1 = peer_links_[static_cast<size_t>(peer1)].get();
            if (!link1 || pair_bytes > link1->direct_wire_capacity_bytes()) {
                poisoned_ = true;
                return false;
            }
            std::memcpy(link1->direct_wire_send_ptr(),
                        dst + static_cast<size_t>(my_pair) * bytes_per_rank, pair_bytes);
            auto tr = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (!link1->exchange_full_duplex(pair_bytes, seq * 4u + 1u)) {
                poisoned_ = true;
                return false;
            }
            if (prof) prof->allreduce_roce_ms += StepProfileStats::ms_since(tr);
            std::memcpy(dst + static_cast<size_t>(peer_pair) * bytes_per_rank,
                        link1->direct_wire_recv_ptr(), pair_bytes);
        }
        return true;
    }

    struct PeerSkewStats {
        static constexpr size_t kMaxSamples = 2048u;
        uint64_t hops = 0;
        uint64_t early_recv = 0;
        double sum_recv_us = 0.0;
        double max_recv_us = 0.0;
        double sum_send_us = 0.0;
        std::array<double, kMaxSamples> recv_samples{};
        size_t recv_sample_count = 0u;

        void reset() noexcept {
            hops = 0;
            early_recv = 0;
            sum_recv_us = 0.0;
            max_recv_us = 0.0;
            sum_send_us = 0.0;
            recv_sample_count = 0u;
        }
    };

    void skew_reset() noexcept {
        skew_ar_calls_ = 0;
        for (auto& st : skew_stats_) st.reset();
    }

    inline void record_hop_skew(int peer, const ds41::comm::DualRailRoceLink* link) noexcept {
        if (!profile_skew_ || !link || peer < 0 || peer >= ds41::kWorldSize) return;
        const ds41::comm::HopSkewSample s = link->last_hop_skew();
        if (!s.valid) return;
        auto& st = skew_stats_[static_cast<size_t>(peer)];
        st.hops++;
        if (s.early_recv) st.early_recv++;
        st.sum_recv_us += s.post_to_recv_us;
        if (s.post_to_recv_us > st.max_recv_us) st.max_recv_us = s.post_to_recv_us;
        st.sum_send_us += s.post_to_send_us;
        if (st.recv_sample_count < PeerSkewStats::kMaxSamples) {
            st.recv_samples[st.recv_sample_count++] = s.post_to_recv_us;
        }
    }

    void maybe_flush_skew() noexcept {
        if (!profile_skew_) return;
        if (++skew_ar_calls_ < 80u) return;
        std::fprintf(stderr, "[ds41_skew] rank=%d ar_calls=%llu", rank_, static_cast<unsigned long long>(skew_ar_calls_));
        for (int p = 0; p < world_size_; ++p) {
            if (p == rank_) continue;
            auto& st = skew_stats_[static_cast<size_t>(p)];
            if (st.hops == 0) continue;
            const double avg_r = st.sum_recv_us / static_cast<double>(st.hops);
            const double avg_s = st.sum_send_us / static_cast<double>(st.hops);
            double p50 = avg_r;
            double p95 = st.max_recv_us;
            if (st.recv_sample_count > 0u) {
                std::sort(st.recv_samples.begin(),
                          st.recv_samples.begin() + static_cast<ptrdiff_t>(st.recv_sample_count));
                p50 = st.recv_samples[st.recv_sample_count / 2u];
                const size_t i95 = (st.recv_sample_count * 95u) / 100u;
                p95 = st.recv_samples[std::min(i95, st.recv_sample_count - 1u)];
            }
            std::fprintf(stderr, " | p%d: recv_avg=%.1fus p50=%.1f p95=%.1f max=%.1f send_avg=%.1fus early=%llu/%llu",
                         p, avg_r, p50, p95, st.max_recv_us, avg_s,
                         static_cast<unsigned long long>(st.early_recv),
                         static_cast<unsigned long long>(st.hops));
        }
        std::fprintf(stderr, "\n");
        skew_reset();
    }

    int rank_ = 0;
    int world_size_ = 1;
    bool graph_fold_short_ = ds41::runtime::env_graph_fold_short();
    bool tp2_wave_reset_ = ds41::tp2_prefill_tma::env_wave_reset();
    ds41::tp::TpFeaturePolicy tp_policy_{};
    bool connected_ = false;
    std::atomic<bool> poisoned_{false};
    std::mutex ring_fault_mu_;
    bool ring_fault_logged_ = false; // latch_ring_fault() has reported the first fault of this session
    bool worker_shutdown_ = false;
    bool worker_clean_shutdown_ = false;
    uint32_t engram_seq_ = 0x70000000u;
    StepProfileStats* prof_ = nullptr;
    std::atomic<bool> prof_active_{false};

    std::array<int, ds41::kWorldSize> worker_ctrl_fds_{{-1, -1, -1, -1}};
    bool link_guard_ = false;
    int rank0_ctrl_fd_ = -1;
    std::unique_ptr<ds41::comm::Chain3Relay> chain_relay_;
    std::array<std::unique_ptr<ds41::comm::DualRailRoceLink>, ds41::kWorldSize> peer_links_{};
    std::unique_ptr<ds41::comm::DualRailRoceLink> aux_peer_link_{};
#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET
    ds41::sparknet_bridge::SparknetTransport sparknet_{};
#endif
    std::array<float*, ds41::kWorldSize> peer_tx_dev_{};
    std::array<uint8_t*, ds41::kWorldSize> peer_rx_base_dev_{};
    cudaStream_t d2h_stream_ = nullptr;
    cudaEvent_t hop1_done_ev_ = nullptr;
    cudaEvent_t chunk_rx_ev_ = nullptr;
    bool ar_gpu_read_pending_ = false;
    bool ar_gpu_read_unproven_ = false;
    cudaStream_t ar_gpu_read_stream_ = nullptr;
    bool teardown_retained_gpu_buffers_ = false;
    bool rabenseifner_enabled_ = true;
    size_t rabenseifner_min_elems_ = 128u * 5120u;
    bool ar_bf16_ag_enabled_ = true;
    bool decode_rsag_enabled_ = true;
    bool rsbal_enabled_ = true;
    ds41::comm::DecodeRsagMinBytes decode_rsag_min_{};
    bool ctrl_spin_enabled_ = true;
    int ctrl_spin_us_ = 2000;
    bool ctrl_spin_active_ = false;
    bool rdma_ctrl_enabled_ = false;
    uint32_t rdma_tx_seq_ = 0u;
    uint32_t unacked_rdma_ctrl_ = 0u;
    bool tcp_barrier_needed_ = false;
    bool last_cmd_tcp_ = false; // worker: how its last command came
    bool roce_prefill_ctrl_ = false;         // DS41_ROCE_PREFILL_CTRL, same on all ranks (startup agreement)
    bool roce_prefill_burst_logged_ = false;
    std::vector<uint8_t> tx_burst_frame_;    // rank 0: the frame being sent
    ds41::prefill_ctrl::BurstAssembler rx_burst_{}; // workers: the command being received
    bool multi_pair_cmd_ = false;            // DS41_PREFILL_MULTI_PAIR_CMD, same on all ranks (startup agreement)
    bool multi_pair_logged_ = false;
    ds41::prefill_run::Sender pair_run_tx_{};   // rank 0: what the workers have of the prompt
    ds41::prefill_run::Receiver pair_run_rx_{}; // workers: its token ids
    bool kv_vmm_enabled_ = false;
    uint64_t ctrl_broadcast_epoch_ = 0ULL;
    uint64_t ctrl_synced_epoch_ = 0ULL;
    uint32_t worker_evict_vmm_tx_id_ = 0u;
    uint32_t worker_kv_vmm_last_tx_id_ = 0u;
    std::chrono::steady_clock::time_point worker_cmd_deadline_{};
    std::chrono::steady_clock::time_point tcp_sync_deadline_{};
    ds41::ctrl::RdmaCtrlSyncState rdma_ctrl_sync_{};
    ds41::ctrl::CtrlRxBuffer ctrl_rx_buf_{};
    ds41::ctrl::CoalescedTruncateState<WireTruncateItem, WireForkCmd> pending_trunc_{};
    uint32_t max_active_ctrl_b_ = static_cast<uint32_t>(ds41::kMaxActiveRequests);
    uint64_t draft_part_v2_tx_seq_ = 0ULL;
    std::vector<uint8_t> tx_draft_part_buf_;
    ds41::ctrl::DraftPartV2Reassembler draft_part_rx_{};
    std::vector<uint8_t> tx_sync_buf_;
    bool profile_skew_ = false;
    uint64_t skew_ar_calls_ = 0;
    std::array<PeerSkewStats, ds41::kWorldSize> skew_stats_{};

    HostWorkerPool ar_pool_{8};
    std::vector<uint8_t> tx_cmd_buf_;
    std::vector<uint32_t> worker_vis_positions_;
    std::vector<uint16_t> worker_vis_embeds_bf16_;
    bool worker_vis_roce_mode_ = false;
    ds41::vision_roce::WireVisionRoceHeader worker_vis_roce_hdr_{};
    ds41::vision_tp::WireVisionEncodeHeader worker_vis_encode_hdr_{};
    ds41::vision_roce::WireVisionRoceHeader worker_vis_encode_roce_hdr_{};
    std::vector<uint16_t> worker_vis_encode_patches_bf16_;
    std::vector<ds41::vision_dp::WireVisionEncodeHeader> worker_vis_dp_batch_;
    ds41::vision_rank1::WireVisionQuantumCmd worker_vis_quantum_cmd_{};
    uint32_t worker_vis_chunk_seq_ = 0u;
    uint32_t worker_fwd_vis_seq_   = 0u;
    WireNvmeKvCmd worker_nvme_kv_{};
    std::vector<WireNvmeKvLive> worker_nvme_kv_live_;
    WireKvVmmCmd worker_kv_vmm_cmd_{};
    std::vector<int32_t> worker_kv_vmm_slabs_;
    WirePrefillSlice worker_prefill_slice_{};
    WirePaired32k worker_paired_32k_{};
    int max_paired_chunk1_ = ds41::paired_32k::kFullChunkTokens;
    WireLayerMajor worker_layer_major_{};
    ds41::cold_shield::Rows worker_cold_shield_{};
    std::vector<WireSampleParams> worker_wire_sp_;
    std::vector<ds41::grammar::MaskedRow> worker_masked_rows_;
    std::vector<uint32_t> worker_masks_;
    ds41::wide_verify::WidePlanLimits              wide_verify_limits_{};
    std::vector<uint8_t>                           worker_wide_pkt_;
    ds41::wide_verify::WideForwardHeader           worker_wide_fwd_hdr_{};
    ds41::wide_verify::WidePlan                    worker_wide_plan_{};
    ds41::wide_verify::WideFinishHeader            worker_wide_fin_hdr_{};
    std::vector<ds41::wide_verify::WideFinishItem> worker_wide_fin_items_;
    uint64_t                                       worker_wide_last_seq_   = 0u;
    bool                                           worker_wide_tx_pending_ = false;
    PinnedHostBuf<float> h_ar_buf_;
    PinnedHostBuf<float> h_ar_pair_;
    // Zero-Copy GPU-Polled Direct-4 RoCE Ring (36/12/3 MiB 1-chunk slots!)
    static constexpr size_t kRingSlotTxBytes  = ds41::comm::kRingSlotTxBytes;  // 36 MiB/slot
    static constexpr size_t kRingSlotRxBytes  = ds41::comm::kRingSlotRxBytes;  // 12 MiB/peer/slot
    static constexpr size_t kRingSlotAuxBytes = ds41::comm::kRingSlotAuxBytes; //  3 MiB own BF16 quarter aux
    bool                               ring_direct_enabled_     = true;
    bool                               ring_zero_copy_enabled_  = true;
    bool                               wormhole_roce_enabled_   = true;
    bool                               decode_direct_mr_enabled_   = true;
    bool                               lpt_wormhole_2wave_enabled_ = true;
    bool                               vision_roce_bcast_requested_ = false;
    bool                               ring4_vision_roce_requested_ = false;
    bool                               vision_roce_bcast_enabled_   = false;
    bool                               ring_prefill_rs_enabled_ = true;
    bool                               ring4_paired_rs_enabled_ = false; // switchless four-rank ring only
    bool                               ring4_peers_wired_fabric_ = false; // all 4 ring4 ranks verified wired RDMA DS41_PEERS routes
    bool                               cdfp16_rs_enabled_       = true;
    bool                               w2_direct_mr_cdfp16_enabled_ = false;
    size_t                             cdfp16_rs_min_elems_     = ds41::cdfp16::kMinElemsPerRankDefault;
    bool                               ring_prefill_ag_enabled_ = true;
    bool                               ring_decode_ag_enabled_  = true;
    bool                               ring_wait_l2pf_enabled_  = true;
    bool                               ring_wait_l2pf_after_r1_ = false; // three ranks only
    bool                               pdl_epilogue_enabled_    = []() noexcept -> bool {
        const char* e = std::getenv("DS41_PDL_FUSED_EPILOGUE");
        if (!e || e[0] == '\0') return true;
        return std::atoi(e) != 0;
    }();
    bool                               dspark_ring_graph_enabled_ = true;
    size_t                             ring_max_elems_          = 1024u * 5120u;
    size_t                             ring_slot_max_elems_     = kRingSlotRxBytes / sizeof(float);
    size_t                             ring_rsbal_min_bytes_    = ds41::comm::kGpuDirectRingRsbalMinBytes;
    size_t                             ring_pairwise_min_bytes_ = ds41::comm::kGpuDirectRingPairwiseMinBytes;
    ds41::comm::Ring1CtaPolicy         ring_1cta_policy_{};
    size_t                             roce_chunk_bytes_        = 12u * 1024u * 1024u;
    size_t                             tp3_ag_chunk_bytes_      = 0u;
    ds41::comm::Ring4AgConfig          ring4_ag_{};
    ds41::ring4_opt::Options           ring4_opt_{};
    int                                w2_comm_blocks_          = 8;
    bool                               w2_comm_blocks_env_set_  = false;
    const void*                        next_l2_pf_ptr0_         = nullptr;
    size_t                             next_l2_pf_bytes0_       = 0u;
    const void*                        next_l2_pf_ptr1_         = nullptr;
    size_t                             next_l2_pf_bytes1_       = 0u;
    uint32_t                           next_l2_post_ns_         = 0u;
    ds41::early_work::PfSpan           next_l2_pf_third_{};
    cudaStream_t                       s_l2_post_               = nullptr;
    cudaEvent_t                        ev_l2_post_fork_         = nullptr;
    cudaEvent_t                        ev_l2_post_join_         = nullptr;
    ds41::l2pf_windows::PostCursor*    d_l2_post_cursor_        = nullptr;
    bool                               l2_post_pending_         = false;
    std::function<bool(cudaStream_t)>         next_ar_overlap_fn_{};
    ds41::mhc_behind_ar::FusedMhcTapTarget    next_fused_mhc_tap_{};
    cudaStream_t                       main_stream_             = nullptr;
    bool                               sp_prefill_enabled_      = true;
    bool                               sp_w2_overlap_enabled_   = true;
    cudaStream_t                       ring_pending_streams_[2]{nullptr, nullptr};
    uint32_t                           ring_pending_stream_count_ = 0u;
    bool                               ring_ops_pending_        = false;
    ds41::comm::GpuDirectRingAllocator ring_alloc_{};
    ds41::comm::RdmaDirect4Mesh        ring_mesh_{};
    ds41::comm::GpuDirectRingProxy     ring_proxy_{};
    float* d_rs_scratch_ = nullptr;
    size_t d_rs_scratch_elems_ = 0u;
    ds41::cdfp16::cuda::Cdfp16RingWorkspace cdfp16_ws_{};
    ds41::prefill_p16l::cuda::P16lDirectMrWorkspace p16l_ws_{};
};

